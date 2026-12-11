// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "whisper_text.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <filesystem>
#include <utility>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

using json = nlohmann::json;

namespace onebit::audio {
namespace {

// GPT-2's byte -> character table, built the way the BPE was trained: the printable ranges keep their own
// code point, and every other byte is placed in U+0100.. upward in byte order.
const std::array<uint32_t, 256>& alphabet() {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        std::array<bool, 256> taken{};
        uint32_t n = 0;
        auto add = [&](int b) {
            t[b] = static_cast<uint32_t>(b);
            taken[b] = true;
        };
        for (int b = 0x21; b <= 0x7E; ++b) add(b);   // '!' .. '~'
        for (int b = 0xA1; b <= 0xAC; ++b) add(b);   // '¡' .. '¬'
        for (int b = 0xAE; b <= 0xFF; ++b) add(b);   // '®' .. 'ÿ'
        for (int b = 0; b < 256; ++b)
            if (!taken[b]) t[b] = 256 + n++;
        return t;
    }();
    return table;
}

// The inverse: code point -> byte, for the same 256 entries.
const std::unordered_map<uint32_t, unsigned char>& inverse() {
    static const std::unordered_map<uint32_t, unsigned char> table = [] {
        std::unordered_map<uint32_t, unsigned char> m;
        const std::array<uint32_t, 256>& a = alphabet();
        for (int b = 0; b < 256; ++b) m.emplace(a[b], static_cast<unsigned char>(b));
        return m;
    }();
    return table;
}

bool is_control_token(const std::string& t) {
    return t.size() >= 4 && t.compare(0, 2, "<|") == 0 && t.compare(t.size() - 2, 2, "|>") == 0;
}

// Decode one UTF-8 sequence at s[i]; returns the code point and advances i, or 0 when the bytes are not
// valid UTF-8 (in which case the caller copies the byte through).
uint32_t next_codepoint(const std::string& s, size_t* i) {
    const unsigned char c = static_cast<unsigned char>(s[*i]);
    int len = 0;
    uint32_t cp = 0;
    if (c < 0x80) {
        ++*i;
        return c;
    } else if ((c & 0xE0) == 0xC0) {
        len = 2;
        cp = c & 0x1F;
    } else if ((c & 0xF0) == 0xE0) {
        len = 3;
        cp = c & 0x0F;
    } else if ((c & 0xF8) == 0xF0) {
        len = 4;
        cp = c & 0x07;
    } else {
        ++*i;
        return 0;
    }
    if (*i + size_t(len) > s.size()) {
        ++*i;
        return 0;
    }
    for (int k = 1; k < len; ++k) {
        const unsigned char cc = static_cast<unsigned char>(s[*i + size_t(k)]);
        if ((cc & 0xC0) != 0x80) {
            ++*i;
            return 0;
        }
        cp = (cp << 6) | (cc & 0x3F);
    }
    *i += size_t(len);
    return cp;
}

}  // namespace

const uint32_t* byte_alphabet() { return alphabet().data(); }

std::string token_to_bytes(const std::string& token) {
    std::string out;
    out.reserve(token.size());
    for (size_t i = 0; i < token.size();) {
        const size_t start = i;
        const uint32_t cp = next_codepoint(token, &i);
        const auto it = cp == 0 ? inverse().end() : inverse().find(cp);
        if (it != inverse().end())
            out.push_back(static_cast<char>(it->second));
        else
            out.append(token, start, i - start);   // not in the alphabet: keep the characters as they are
    }
    return out;
}

bool WhisperText::load(const std::string& path, WhisperText* out, std::string* why) {
    std::ifstream f(path);
    if (!f) {
        *why = "cannot open the vocabulary " + path;
        return false;
    }
    json doc;
    try {
        f >> doc;
    } catch (const std::exception& e) {
        *why = "the vocabulary " + path + " is not JSON: " + e.what();
        return false;
    }
    const json* vocab = &doc;
    if (doc.is_object() && doc.contains("model") && doc["model"].is_object() && doc["model"].contains("vocab"))
        vocab = &doc["model"]["vocab"];   // a tokenizer.json rather than a vocab.json
    if (!vocab->is_object() || vocab->empty()) {
        *why = "the vocabulary " + path + " has no token table (expected {\"token\": id} at the top level or under model.vocab)";
        return false;
    }
    int64_t max_id = -1;
    for (auto it = vocab->begin(); it != vocab->end(); ++it) {
        if (!it.value().is_number_integer()) {
            *why = "the vocabulary " + path + " maps \"" + it.key() + "\" to a non-integer";
            return false;
        }
        max_id = std::max<int64_t>(max_id, it.value().get<int64_t>());
    }
    // Whisper's control tokens are NOT in vocab.json for the onnx-community exports -- they are in
    // `added_tokens.json` beside it ({"<|startoftranscript|>": 50257, ...}), and in `tokenizer.json`'s
    // `added_tokens` array as [{"id":..,"content":"<|...|>"}]. merged, so `id_of` can answer for them: the
    // special ids are offsets a family shift moves, and the file that ships them beats a table of widths.
    std::vector<std::pair<std::string, int64_t>> extra;
    {
        const std::filesystem::path dir = std::filesystem::path(path).parent_path();
        std::ifstream af(dir / "added_tokens.json");
        if (af) {
            try {
                const json a = json::parse(af);
                for (auto it = a.begin(); it != a.end(); ++it)
                    if (it.value().is_number_integer()) extra.emplace_back(it.key(), it.value().get<int64_t>());
            } catch (const std::exception&) {
                // a broken added_tokens.json costs the special ids, which the fallback table may still know
            }
        }
        if (doc.is_object() && doc.contains("added_tokens") && doc["added_tokens"].is_array()) {
            for (const auto& t : doc["added_tokens"])
                if (t.is_object() && t.contains("content") && t["content"].is_string() && t.contains("id") &&
                    t["id"].is_number_integer())
                    extra.emplace_back(t["content"].get<std::string>(), t["id"].get<int64_t>());
        }
        for (const auto& e : extra) max_id = std::max(max_id, e.second);
    }
    out->by_id_.assign(size_t(max_id) + 1, std::string());
    out->by_token_.clear();
    out->words_ = 0;
    for (auto it = vocab->begin(); it != vocab->end(); ++it) {
        const int64_t id = it.value().get<int64_t>();
        if (id < 0) {
            *why = "the vocabulary " + path + " has a negative id";
            return false;
        }
        out->by_id_[size_t(id)] = it.key();
        out->by_token_.emplace(it.key(), id);
        if (!is_control_token(it.key())) ++out->words_;
    }
    for (const auto& e : extra) {
        if (e.second < 0) continue;
        out->by_token_.emplace(e.first, e.second);
        if (out->by_id_[size_t(e.second)].empty()) out->by_id_[size_t(e.second)] = e.first;
    }
    return true;
}

bool WhisperText::id_of(const std::string& token, int64_t* id) const {
    const auto it = by_token_.find(token);
    if (it == by_token_.end()) return false;
    if (id != nullptr) *id = it->second;
    return true;
}

std::string WhisperText::text(const std::vector<int64_t>& ids) const {
    std::string out;
    for (int64_t id : ids) {
        if (id < 0 || size_t(id) >= by_id_.size()) continue;   // an id the vocabulary does not name
        const std::string& tok = by_id_[size_t(id)];
        if (tok.empty() || is_control_token(tok)) continue;
        out += token_to_bytes(tok);
    }
    return out;
}

}  // namespace onebit::audio
