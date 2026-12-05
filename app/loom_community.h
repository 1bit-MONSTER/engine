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

// Untested community Loom cards, behind the user's opt-in (docs/loom-route.md "Community packages", engine#3840).
//
// registry/loom-community.json (tools/loom_community.py) lists every Loom package on Hugging Face that the pinned
// hrx-loom loads on gfx1151. config/loom-routes.json stays the default: a gated route is served without asking. An
// entry that is only `untested` is served on the Loom route ONLY when the user opts in (`1bit serve --allow-untested`
// for every entry, `--allow-untested=ID[,ID]` for named ones, or ONEBIT_LOOM_ALLOW_UNTESTED), and is labelled
// "untested" in the log, /v1/models and /props. Owner 12-05:
//   - every entry is servable behind that opt-in, whatever its licence;
//   - a non-permissive or unstated weights licence is shown by name and link, and the user accepts each distinct one
//     once (`1bit models accept-licence <licence-or-entry>`, stored locally) before first fetch or serve; non-commercial
//     terms say so on their own line;
//   - gated HF repos need the user's own HF login: the card is fetched by loom-fetch with the user's credentials and
//     the checkpoint is the user's own file; 1bit never proxies or mirrors weights.
// First use fetches the card at its pinned commit (loom-fetch huggingface:REPO:PRESET@REV, with the checkpoint origin
// pointed at the user's file, so no weights are downloaded for it), then verifies every file the card's lock names
// against the sha256 + size the registry recorded for that commit. A failure at any step is one line and the
// llama.cpp route.
//
// Pure functions of their inputs (plus the filesystem where named), so tests/loom_route_test.cpp checks them.

#pragma once

#include "loom_route.h"

#include <set>
#include <sstream>
#include <tuple>

namespace onebit::loom {

struct CommunityLockFile {
    std::string origin;  // "@checkpoint/x.gguf", "@drafter/d.gguf", "tokenizer.json"
    std::string sha256;
    uint64_t size = 0;
};

struct CommunityEntry {
    std::string id;        // the HF package repo, OWNER/NAME
    std::string revision;  // its pinned commit (40 hex)
    std::string preset;
    std::string sdk;
    std::string gate = "untested";  // untested | gate-pass | gate-fail
    std::string gate_link;
    // the checkpoint the card serves: the user's .gguf must be these bytes
    std::string ck_origin, ck_repo, ck_revision, ck_file, sha256;
    uint64_t size = 0;
    bool ck_gated = false;
    std::vector<CommunityLockFile> lock;
    // licences: card = the package's (the Loom programs); weights = the model's
    std::string licence_card, licence_weights, licence_link;
    bool licence_flag = false, noncommercial = false;
    uint64_t bytes = 0;
};

struct LoomCommunity {
    std::string sdk;
    std::vector<CommunityEntry> entries;

    bool parse(const std::string& text, std::string& err) {
        entries.clear();
        json j;
        try {
            j = json::parse(text);
        } catch (const std::exception& e) {
            err = std::string("not JSON: ") + e.what();
            return false;
        }
        if (!j.is_object() || !j.contains("entries") || !j["entries"].is_array()) {
            err = "expected an object with an \"entries\" array";
            return false;
        }
        sdk = j.value("sdk", "");
        auto hex = [](const std::string& s, size_t n) {
            return s.size() == n && s.find_first_not_of("0123456789abcdef") == std::string::npos;
        };
        for (size_t i = 0; i < j["entries"].size(); ++i) {
            const json& e = j["entries"][i];
            const std::string at = "entries[" + std::to_string(i) + "]";
            try {
                CommunityEntry c;
                c.id = e.at("id").get<std::string>();
                c.revision = e.at("revision").get<std::string>();
                c.preset = e.value("preset", "");
                c.sdk = e.value("sdk", "");
                const json& g = e.at("gate");
                c.gate = g.value("status", "untested");
                if (g.contains("link") && g["link"].is_string()) c.gate_link = g["link"].get<std::string>();
                const json& ck = e.at("checkpoint");
                c.ck_origin = ck.value("origin", "checkpoint");
                c.ck_repo = ck.value("repo", "");
                c.ck_revision = ck.value("revision", "");
                c.ck_file = ck.at("file").get<std::string>();
                c.sha256 = ck.at("sha256").get<std::string>();
                c.size = ck.at("size").get<uint64_t>();
                c.ck_gated = ck.contains("gated") && !ck["gated"].is_null() && ck["gated"] != false;
                for (const auto& f : e.at("lock"))
                    c.lock.push_back({f.at(0).get<std::string>(), f.at(1).get<std::string>(), f.at(2).get<uint64_t>()});
                const json& lic = e.value("licence", json::object());
                auto s = [&](const char* k) { return lic.contains(k) && lic[k].is_string() ? lic[k].get<std::string>() : ""; };
                c.licence_card = s("card");
                c.licence_weights = s("weights");
                c.licence_link = s("link");
                c.licence_flag = lic.contains("flag") && lic["flag"].is_string() && !lic["flag"].get<std::string>().empty();
                c.noncommercial = lic.value("noncommercial", false);
                c.bytes = e.value("bytes", uint64_t(0));
                if (!hex(c.revision, 40) || !hex(c.sha256, 64) || c.size == 0 || c.preset.empty() || c.lock.empty()) {
                    err = at + " (" + c.id + "): revision, checkpoint sha256/size, preset and lock are required";
                    return false;
                }
                entries.push_back(std::move(c));
            } catch (const std::exception& x) {
                err = at + ": " + x.what();
                return false;
            }
        }
        return true;
    }
};

// The user's opt-in. `--allow-untested` (or the env set to 1/all/yes) = every untested entry; `--allow-untested=A,B`
// = the entries whose id, checkpoint file or the served model's names are listed (a per-model setting).
struct UntestedOptIn {
    bool all = false;
    std::vector<std::string> only;
    bool any() const { return all || !only.empty(); }

    void add(const std::string& v) {  // one flag value or env value; "" = all
        if (v.empty() || v == "1" || v == "all" || v == "yes" || v == "true") { all = true; return; }
        if (v == "0" || v == "no" || v == "false") return;
        std::stringstream ss(v);
        std::string item;
        while (std::getline(ss, item, ','))
            if (!item.empty()) only.push_back(item);
    }
    bool allows(const CommunityEntry& e, const std::vector<std::string>& names) const {
        if (all) return true;
        for (const auto& o : only) {
            if (o == e.id || o == e.ck_file) return true;
            for (const auto& n : names)
                if (!n.empty() && o == n) return true;
        }
        return false;
    }
};

// The untested entry for this file, or none. Size first (no hash for a file of another size), `sha_of` at most once.
// gate-pass entries are served through config/loom-routes.json (the default), gate-fail ones never.
inline const CommunityEntry* match_community(const LoomCommunity& c, const std::string& model_path,
                                             const std::function<std::string(const std::string&)>& sha_of) {
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(model_path, ec);
    if (ec) return nullptr;
    std::optional<std::string> sha;
    for (const auto& e : c.entries) {
        if (e.gate != "untested" || e.size != size) continue;
        if (!sha) sha = sha_of(model_path);
        if (*sha == e.sha256) return &e;
    }
    return nullptr;
}

// Untested entries whose checkpoint has this file's size: the hint a user without the opt-in gets (no hash).
inline std::vector<const CommunityEntry*> community_size_candidates(const LoomCommunity& c, const std::string& model_path) {
    std::vector<const CommunityEntry*> out;
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(model_path, ec);
    if (ec) return out;
    for (const auto& e : c.entries)
        if (e.gate == "untested" && e.size == size) out.push_back(&e);
    return out;
}

// ---------------------------------------------------------------------------------------------------
// Licences

// The licence a user accepts for an entry, or "" when its licences are permissive (nothing to accept). An unstated
// weights licence is accepted under the name "unstated:<checkpoint repo>", since there is no licence text to agree to
// once for every model.
inline std::string licence_key(const CommunityEntry& e) {
    if (!e.licence_flag) return "";
    if (e.licence_weights.empty()) return "unstated:" + e.ck_repo;
    return e.licence_weights;
}

// What the CLI, the log and the API show for an entry's weights licence.
inline std::string licence_label(const CommunityEntry& e) {
    std::string s = e.licence_weights.empty() ? std::string("licence not stated by the publisher") : e.licence_weights;
    if (!e.licence_link.empty()) s += " (" + e.licence_link + ")";
    if (e.noncommercial) s += "; non-commercial use only";
    return s;
}

inline json licence_json(const CommunityEntry& e) {
    json j = {{"weights", e.licence_weights.empty() ? json(nullptr) : json(e.licence_weights)},
              {"card", e.licence_card},
              {"link", e.licence_link},
              {"label", licence_label(e)},
              {"noncommercial", e.noncommercial},
              {"needs_acceptance", e.licence_flag}};
    if (e.licence_weights.empty()) j["note"] = "licence not stated by the publisher";
    return j;
}

// ONEBIT_LICENCE_STORE > $XDG_CONFIG_HOME/1bit/accepted-licences.json > $HOME/.config/1bit/accepted-licences.json
inline std::string default_licence_store(const char* env, const char* xdg, const char* home) {
    if (env && *env) return env;
    if (xdg && *xdg) return std::string(xdg) + "/1bit/accepted-licences.json";
    if (home && *home) return std::string(home) + "/.config/1bit/accepted-licences.json";
    return "";
}

inline json read_licence_store(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return json{{"accepted", json::object()}};
    try {
        json j = json::parse(in);
        if (j.is_object() && j.contains("accepted") && j["accepted"].is_object()) return j;
    } catch (const std::exception&) {
    }
    return json{{"accepted", json::object()}};
}

inline bool licence_accepted(const std::string& store, const std::string& key) {
    if (key.empty()) return true;
    if (store.empty()) return false;
    return read_licence_store(store)["accepted"].contains(key);
}

// Records `key` as accepted (atomic write). false + why on failure.
inline bool accept_licence(const std::string& store, const std::string& key, const std::string& label, std::string& why) {
    namespace fs = std::filesystem;
    if (store.empty()) { why = "no licence store (set ONEBIT_LICENCE_STORE or HOME)"; return false; }
    std::error_code ec;
    fs::create_directories(fs::path(store).parent_path(), ec);
    json j = read_licence_store(store);
    char when[32] = "?";
    const time_t t = std::time(nullptr);
    if (struct tm tm {}; gmtime_r(&t, &tm)) std::strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%SZ", &tm);
    j["accepted"][key] = {{"at", when}, {"shown", label}};
    const std::string tmp = store + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) { why = "cannot write " + tmp; return false; }
        out << j.dump(1) << "\n";
        if (!out) { why = "cannot write " + tmp; return false; }
    }
    fs::rename(tmp, store, ec);
    if (ec) { why = "cannot rename onto " + store + ": " + ec.message(); fs::remove(tmp, ec); return false; }
    return true;
}

// ---------------------------------------------------------------------------------------------------
// Fetch on first use, and verification

// <cards>/community/<owner>__<name>@<rev12>; "" when the id is not a plain OWNER/NAME (no path tricks)
inline std::string community_card_dir(const std::string& cards_dir, const CommunityEntry& e) {
    const size_t slash = e.id.find('/');
    if (cards_dir.empty() || slash == std::string::npos || slash == 0 || slash + 1 >= e.id.size() ||
        e.id.find('/', slash + 1) != std::string::npos || e.id.find("..") != std::string::npos ||
        e.id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-/") != std::string::npos)
        return "";
    return cards_dir + "/community/" + e.id.substr(0, slash) + "__" + e.id.substr(slash + 1) + "@" + e.revision.substr(0, 12);
}

// The loom-fetch command that installs the card into `out`, reading the checkpoint origin from `origin_root` (a
// directory holding the user's file under the card's checkpoint name), so the checkpoint is never downloaded.
inline std::vector<std::string> community_fetch_argv(const std::string& loom_fetch, const CommunityEntry& e,
                                                     const std::string& out, const std::string& origin_root) {
    return {loom_fetch,
            "huggingface:" + e.id + ":" + e.preset + "@" + e.revision,
            "--output=" + out,
            "--origin=" + e.ck_origin + "=" + origin_root,
            "--materialize=auto",
            "--no-input",
            "--quiet"};
}

// Every file the card's lock names, checked against the registry's record of that lock: present, the recorded size
// and sha256. The checkpoint itself is skipped (it is the served file, already matched by sha256). `sha_of` hashes a
// path (serve passes the cached hasher). Files are found where model.json's parameters put them, or, for a plain
// origin (tokenizer.json), at that path in the card directory. Returns "" when every file verifies, else the reason.
inline std::string verify_community_card(const std::string& card_dir, const CommunityEntry& e,
                                         const std::function<std::string(const std::string&)>& sha_of) {
    namespace fs = std::filesystem;
    const fs::path dir(card_dir);
    std::ifstream in(dir / "model.json", std::ios::binary);
    if (!in) return "no model.json in " + card_dir;
    json mj;
    try { mj = json::parse(in); } catch (const std::exception& x) { return "model.json is not JSON: " + std::string(x.what()); }
    std::map<std::string, std::vector<std::string>> where;  // origin -> paths in the card directory
    if (mj.contains("variants") && mj["variants"].is_object())
        for (const auto& [vn, v] : mj["variants"].items()) {
            (void)vn;
            if (!v.is_object() || !v.contains("services") || !v["services"].is_object()) continue;
            for (const auto& [sn, s] : v["services"].items()) {
                (void)sn;
                if (!s.is_object() || !s.contains("parameters") || !s["parameters"].is_object()) continue;
                for (const auto& [pn, p] : s["parameters"].items()) {
                    (void)pn;
                    if (!p.is_object() || !p.contains("files") || !p["files"].is_array()) continue;
                    for (const auto& f : p["files"])
                        if (f.is_object() && f.contains("origin") && f.contains("path") && f["origin"].is_string() &&
                            f["path"].is_string())
                            where[f["origin"].get<std::string>()].push_back(f["path"].get<std::string>());
                }
            }
        }
    const std::string served = "@" + e.ck_origin + "/" + e.ck_file;
    int checked = 0;
    for (const auto& l : e.lock) {
        if (l.origin == served) continue;
        std::vector<std::string> paths = where[l.origin];
        if (l.origin.empty() || l.origin[0] != '@') paths.push_back(l.origin);
        if (paths.empty()) continue;  // a file of a variant this card does not install
        for (const auto& rel : paths) {
            const fs::path p = (dir / rel).lexically_normal();
            if (rel.find("..") != std::string::npos) return "lock path " + rel + " climbs out of the card";
            std::error_code ec;
            if (!fs::is_regular_file(p, ec)) return l.origin + ": " + p.string() + " is missing";
            if (fs::file_size(p, ec) != l.size) return l.origin + ": " + p.string() + " is not " + std::to_string(l.size) + " bytes";
            if (sha_of(p.string()) != l.sha256) return l.origin + ": " + p.string() + " does not have the registry's sha256";
            ++checked;
        }
    }
    (void)checked;
    return "";
}

// The label a served model carries in /v1/models and /props.
inline json community_route_json(const CommunityEntry& e) {
    return {{"route", "untested"},
            {"source", "community"},
            {"card", e.id},
            {"revision", e.revision},
            {"note", "not gated by 1bit; served because the user opted in (--allow-untested)"},
            {"licence", licence_json(e)}};
}

}  // namespace onebit::loom
