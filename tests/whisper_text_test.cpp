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
//
// tests/whisper_text_test.cpp -- engine#3864: ids -> text, the step every harness in this tree stopped short of.
//
// A vocabulary fixture written here holds the four things that actually bite: the space marker `Ġ`, a
// multi-byte character that only becomes text once the bytes are put back together, a newline marker, and a
// `<|...|>` control token that must not appear in a transcript. The real vocabulary is loaded too when
// ONEBIT_WHISPER_VOCAB (or argv[1]) names one, because a fixture proves the algorithm and only the real
// table proves the alphabet.

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "whisper_text.h"

namespace fs = std::filesystem;
namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        std::printf("ok   %s\n", what.c_str());
    } else {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

void check_eq(const std::string& got, const std::string& want, const std::string& what) {
    if (got == want) {
        std::printf("ok   %s\n", what.c_str());
        return;
    }
    std::printf("FAIL %s: got \"%s\", want \"%s\"\n", what.c_str(), got.c_str(), want.c_str());
    ++failures;
}

// `Ġ` is U+0120 and `Ċ` is U+010A; both are written as escapes so the fixture cannot depend on the source
// file's encoding.
const char* kSpaceMarker = "\xC4\xA0";
const char* kNewlineMarker = "\xC4\x8A";

}  // namespace

int main(int argc, char** argv) {
    const fs::path root = fs::temp_directory_path() / "whisper-text-test";
    fs::remove_all(root);
    fs::create_directories(root);

    // 0, "hello"; 1, "Ġworld"; 2, "<|endoftext|>"; 3, "ĠfranÃ§ais" (ç as its two UTF-8 bytes); 4, "Ċ"
    const fs::path vocab = root / "vocab.json";
    {
        std::ofstream f(vocab);
        f << "{\"hello\":0,\"" << kSpaceMarker << "world\":1,\"<|endoftext|>\":2,\"" << kSpaceMarker
          << "fran\\u00c3\\u00a7ais\":3,\"" << kNewlineMarker << "\":4,\"<|0.00|>\":5}";
    }

    onebit::audio::WhisperText t;
    std::string why;
    if (!onebit::audio::WhisperText::load(vocab.string(), &t, &why)) {
        std::printf("FAIL load: %s\n", why.c_str());
        return 1;
    }
    check(t.words() == 4, "the table counts the ordinary tokens and not the two <|...|> ones");

    check_eq(t.text({0, 1}), "hello world", "the space marker becomes a space");
    check_eq(t.text({0, 2, 1}), "hello world", "a <|control|> token is dropped, not printed");
    // Adjacent literals: `\xA7a` would swallow the 'a' as a fifth hex digit and the comparison would be
    // against 0xA7A'is'.
    check_eq(t.text({3}), " fran\xC3\xA7" "ais", "a multi-byte character is put back together as bytes");
    check_eq(t.text({4}), "\n", "the newline marker becomes a newline");
    check_eq(t.text({0, 1, 5}), "hello world", "a timestamp token is dropped too");
    check_eq(t.text({0, 99, 1}), "hello world", "an id the table does not name is skipped, not a crash");
    check_eq(t.text({}), "", "no ids is an empty transcript");

    // The alphabet itself: every byte round-trips through its marker and back.
    {
        const uint32_t* a = onebit::audio::byte_alphabet();
        bool all = true;
        for (int b = 0; b < 256; ++b) {
            std::string marker;
            const uint32_t cp = a[b];
            if (cp < 0x80) {
                marker.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                marker.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                marker.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                marker.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                marker.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                marker.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            const std::string back = onebit::audio::token_to_bytes(marker);
            if (back.size() != 1 || static_cast<unsigned char>(back[0]) != static_cast<unsigned char>(b)) all = false;
        }
        check(all, "all 256 bytes round-trip through the byte-level alphabet");
    }

    // A tokenizer.json (model.vocab) is the same table in a coat.
    {
        const fs::path tj = root / "tokenizer.json";
        std::ofstream(tj) << "{\"model\":{\"vocab\":{\"hi\":0,\"" << kSpaceMarker << "there\":1}}}";
        onebit::audio::WhisperText t2;
        std::string why2;
        check(onebit::audio::WhisperText::load(tj.string(), &t2, &why2), "a tokenizer.json loads too");
        check_eq(t2.text({0, 1}), "hi there", "and decodes the same way");
    }

    // A file that is not a vocabulary says why rather than loading an empty table.
    {
        const fs::path bad = root / "bad.json";
        std::ofstream(bad) << "{\"hello\":\"zero\"}";
        onebit::audio::WhisperText t3;
        std::string why3;
        const bool ok = onebit::audio::WhisperText::load(bad.string(), &t3, &why3);
        check(!ok && why3.find("non-integer") != std::string::npos, "a bad table is refused with a reason");
    }

    // The special ids come from the vocabulary and its added_tokens.json, not from a table of widths: the
    // onnx-community exports keep `<|startoftranscript|>` and friends out of vocab.json.
    {
        const fs::path dir = root / "with-added";
        fs::create_directories(dir);
        std::ofstream(dir / "vocab.json") << "{\"hello\":0,\"<|endoftext|>\":1}";
        std::ofstream(dir / "added_tokens.json")
            << "{\"<|startoftranscript|>\":2,\"<|en|>\":3,\"<|transcribe|>\":4,\"<|notimestamps|>\":5}";
        onebit::audio::WhisperText t4;
        std::string why4;
        check(onebit::audio::WhisperText::load((dir / "vocab.json").string(), &t4, &why4),
              "a vocabulary with its added_tokens.json loads");
        int64_t sot = -1, tr = -1, nt = -1, eot = -1;
        check(t4.id_of("<|startoftranscript|>", &sot) && sot == 2, "<|startoftranscript|> resolves to its file id");
        check(t4.id_of("<|transcribe|>", &tr) && tr == 4, "<|transcribe|> too");
        check(t4.id_of("<|notimestamps|>", &nt) && nt == 5, "<|notimestamps|> too");
        check(t4.id_of("<|endoftext|>", &eot) && eot == 1, "and <|endoftext|> comes from the table itself");
        int64_t missing = -1;
        check(!t4.id_of("<|nosuchtoken|>", &missing), "a token the vocabulary does not hold is reported absent");
        check_eq(t4.text({0}), "hello", "and the text path is unaffected by the merged control ids");
    }

    // The real vocabulary, when one is named: the fixture proves the algorithm, this proves the alphabet
    // against 50k tokens of a published model.
    const char* real = argc > 1 ? argv[1] : std::getenv("ONEBIT_WHISPER_VOCAB");
    if (real == nullptr) {
        std::printf("note: set ONEBIT_WHISPER_VOCAB (or pass a vocab.json) to check a real table too\n");
    } else {
        onebit::audio::WhisperText tr;
        std::string whr;
        if (!onebit::audio::WhisperText::load(real, &tr, &whr)) {
            std::printf("FAIL real vocabulary: %s\n", whr.c_str());
            ++failures;
        } else {
            std::printf("real vocabulary: %zu ordinary tokens from %s\n", tr.words(), real);
            check(tr.words() > 50000, "a whisper vocabulary has more than 50k ordinary tokens");
            // 220 is "Ġt" in the published tables; check the mechanism on a real entry rather than a name.
            check(!tr.text({220}).empty(), "a mid-table id decodes to something");
        }
    }

    fs::remove_all(root);
    if (failures != 0) {
        std::printf("FAILED: %d\n", failures);
        return 1;
    }
    std::printf("whisper text: all cases ok\n");
    return 0;
}
