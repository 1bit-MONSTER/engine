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
// pointed at the user's file, so no weights are downloaded for it), then verifies the whole installed card directory
// against the registry's pin of that commit: model.json, model.json.lock, every program, data file, tokenizer and
// parameter, by sha256 + size, with no file extra or missing. Every start verifies it again. A failure at any step is
// one line and the llama.cpp route.
//
// engine#3877: a shipped route (config/loom-routes.json) whose card is a GATED community package (gate-pass for that
// route, unflagged) and is not installed under <cards>/<card> takes the same install path without any opt-in, at the
// entry's pinned (gated) commit, and is labelled gated (gated_community_for_route, community_gated_route_json).
//
// Pure functions of their inputs (plus the filesystem where named), so tests/loom_route_test.cpp checks them.

#pragma once

#include "hrx_runtime.h"  // sha256_hex
#include "loom_route.h"

#include <set>
#include <unistd.h>  // access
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
    // engine#3890: upstream's newer commit of a routed card, which is NOT gated ("routed at <revision>; current <this>
    // untested"); empty when the pinned commit is upstream's current one
    std::string current_revision;
    std::string gate_route;  // gate.route: the config/loom-routes.json entry this gate-pass was recorded for
    // the checkpoint the card serves: the user's .gguf must be these bytes
    std::string ck_origin, ck_repo, ck_revision, ck_file, sha256;
    uint64_t size = 0;
    bool ck_gated = false;
    std::vector<CommunityLockFile> lock;
    // every repo file the installed card holds (programs, their data, tokenizers) as [path, sha256, size], and the
    // canonical sha256 of model.json / model.json.lock as loom-fetch installs them for `preset` (engine#3843 review)
    std::vector<CommunityLockFile> card_files;
    std::string card_mj_sha, card_lock_sha;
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
                if (e.contains("current") && e["current"].is_object() && e["current"].contains("revision") &&
                    e["current"]["revision"].is_string())
                    c.current_revision = e["current"]["revision"].get<std::string>();
                if (g.contains("route") && g["route"].is_string()) c.gate_route = g["route"].get<std::string>();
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
                if (e.contains("card_files") && e["card_files"].is_array())
                    for (const auto& f : e["card_files"])
                        c.card_files.push_back({f.at(0).get<std::string>(), f.at(1).get<std::string>(), f.at(2).get<uint64_t>()});
                if (e.contains("card_json") && e["card_json"].is_object()) {
                    c.card_mj_sha = e["card_json"].value("model.json", "");
                    c.card_lock_sha = e["card_json"].value("model.json.lock", "");
                }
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
// A bare "other" (or "unknown") names no licence either: 10 entries from 6 publishers carry it, each with its own
// terms, so it is accepted per checkpoint repository, "other:<checkpoint repo>" (engine#3843 review). A named one,
// "other:lfm1.0", is one licence and is accepted once for every card under it.
inline std::string licence_key(const CommunityEntry& e) {
    if (!e.licence_flag) return "";
    if (e.licence_weights.empty()) return "unstated:" + e.ck_repo;
    std::string w = e.licence_weights;
    std::transform(w.begin(), w.end(), w.begin(), [](unsigned char ch) { return std::tolower(ch); });
    if (w == "other" || w == "unknown") return "other:" + e.ck_repo;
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

// The accepted keys, read once: a caller that checks many entries (a plan over 577 of them) must not open the store
// per entry. An empty key means "nothing to accept" and is the caller's business, not this set's.
inline std::set<std::string> licence_accepted_keys(const std::string& store) {
    std::set<std::string> keys;
    if (store.empty()) return keys;
    // Named, not inlined into the loop: `items()` keeps a reference into the object, and the object a temporary
    // `read_licence_store(store)` returns is destroyed at the end of the init statement - an empty set, silently.
    const json j = read_licence_store(store);
    for (const auto& [k, v] : j["accepted"].items()) {
        (void)v;
        keys.insert(k);
    }
    return keys;
}

inline bool licence_accepted(const std::string& store, const std::string& key) {
    if (key.empty()) return true;
    if (store.empty()) return false;
    return licence_accepted_keys(store).count(key) > 0;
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

// A relative path that stays inside its directory: not empty or absolute, no backslash, no "", "." or ".." component.
inline bool safe_rel_path(const std::string& p) {
    if (p.empty() || p[0] == '/' || p.find('\\') != std::string::npos) return false;
    size_t at = 0;
    while (true) {
        const size_t slash = p.find('/', at);
        const std::string c = p.substr(at, slash == std::string::npos ? std::string::npos : slash - at);
        if (c.empty() || c == "." || c == "..") return false;
        if (slash == std::string::npos) return true;
        at = slash + 1;
    }
}

// Where serve links the user's checkpoint for loom-fetch: <origin_root>/<checkpoint file>, or "" when the registry's
// file name would put the link anywhere else (engine#3843 review: "../../x" wrote a link outside the cards directory).
inline std::string community_origin_link(const std::string& origin_root, const CommunityEntry& e) {
    if (origin_root.empty() || !safe_rel_path(e.ck_file)) return "";
    return (std::filesystem::path(origin_root) / e.ck_file).lexically_normal().string();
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

// The HF_HOME loom-fetch gets, or "" to leave its environment alone. loom-fetch (huggingface_hub) caches under HF_HOME,
// else $XDG_CACHE_HOME/huggingface, else ~/.cache/huggingface. A default cache the user cannot write to (a root-owned
// ~/.cache/huggingface or its hub/, left by a sudo run) made a user-level loom-fetch die with PermissionError (route
// smoke, 6 Dec). So when HF_HOME is unset and that default is not writable, the fetch uses <cards>/community/.hf-home,
// which serve owns. An HF_HOME the user set is always kept.
// The default Hugging Face home huggingface_hub uses when HF_HOME is unset: $XDG_CACHE_HOME/huggingface, else
// ~/.cache/huggingface ("" when neither is known).
inline std::string default_hf_home(const char* xdg_cache, const char* home) {
    if (xdg_cache && *xdg_cache) return (std::filesystem::path(xdg_cache) / "huggingface").string();
    if (home && *home) return (std::filesystem::path(home) / ".cache" / "huggingface").string();
    return "";
}

inline std::string community_hf_home(const char* hf_home, const char* xdg_cache, const char* home,
                                     const std::string& cards_dir) {
    namespace fs = std::filesystem;
    if (hf_home && *hf_home) return "";
    const fs::path def = default_hf_home(xdg_cache, home);
    if (def.empty()) return cards_dir.empty() ? "" : cards_dir + "/community/.hf-home";
    // writable = every level that exists, from the cache down to hub/, is a directory this user can write into, and
    // the nearest existing parent of the first missing level is too
#if defined(_WIN32)
    // engine#3883 Windows: the CRT's _waccess takes 0/2/4/6 only (X_OK is an invalid mode there); 2 = write
    auto writable = [](const fs::path& p) { return ::_waccess(p.c_str(), 2) == 0; };
#else
    auto writable = [](const fs::path& p) { return ::access(p.c_str(), W_OK | X_OK) == 0; };
#endif
    std::error_code ec;
    bool ok = true;
    fs::path probe = def;
    while (!probe.empty() && !fs::exists(probe, ec)) probe = probe.parent_path();
    if (probe.empty() || !fs::is_directory(probe, ec) || !writable(probe)) ok = false;
    for (const fs::path& p : {def, def / "hub", def / "xet"})
        if (ok && fs::exists(p, ec) && (!fs::is_directory(p, ec) || !writable(p))) ok = false;
    if (ok || cards_dir.empty()) return "";
    return cards_dir + "/community/.hf-home";
}

// The environment serve gives loom-fetch for a community card (engine#3903 review): {} = inherit, else NAME=VALUE pairs
// for an `env` prefix. HF_HOME or HF_HUB_CACHE set by the user: nothing (their choice of cache is kept). Otherwise,
// when community_hf_home falls back, HF_HOME=<cards>/community/.hf-home, and, because huggingface_hub reads the login
// from HF_TOKEN_PATH (default $HF_HOME/token), HF_TOKEN_PATH=<default home>/token when that file exists and the user
// set no HF_TOKEN_PATH: it points at the user's own token file, nothing is copied into the fallback.
inline std::vector<std::string> community_fetch_env(const char* hf_home, const char* hf_hub_cache, const char* hf_token_path,
                                                    const char* xdg_cache, const char* home, const std::string& cards_dir) {
    namespace fs = std::filesystem;
    if (hf_hub_cache && *hf_hub_cache) return {};
    const std::string fb = community_hf_home(hf_home, xdg_cache, home, cards_dir);
    if (fb.empty()) return {};
    std::vector<std::string> env{"HF_HOME=" + fb};
    const std::string def = default_hf_home(xdg_cache, home);
    std::error_code ec;
    if (!(hf_token_path && *hf_token_path) && !def.empty() && fs::is_regular_file(fs::path(def) / "token", ec))
        env.push_back("HF_TOKEN_PATH=" + (fs::path(def) / "token").string());
    return env;
}

// sha256 of a JSON document in canonical form: sorted keys, no whitespace, UTF-8 (nlohmann's dump()). The importer
// computes the same (tools/loom_community.py canonical_sha, Python's sort_keys + compact separators).
inline std::string canonical_sha(const json& j) {
    const std::string s = j.dump();
    return sha256_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

// loom-fetch installs a card's own files through a "document" origin: a path P becomes {"path": P, "origin":
// "@document/P"}, and the origin itself is added. This undoes that, so the installed model.json compares with the
// repo's. Any other origin is kept as written.
inline json undo_document_origins(const json& x) {
    if (x.is_object()) {
        if (x.contains("path") && x["path"].is_string() && x.contains("origin") && x["origin"].is_string() &&
            x["origin"].get<std::string>() == "@document/" + x["path"].get<std::string>()) {
            if (x.size() == 2) return x["path"];
            json y = json::object();
            for (const auto& [k, v] : x.items())
                if (k != "origin") y[k] = undo_document_origins(v);
            return y;
        }
        json y = json::object();
        for (const auto& [k, v] : x.items()) y[k] = undo_document_origins(v);
        return y;
    }
    if (x.is_array()) {
        json y = json::array();
        for (const auto& v : x) y.push_back(undo_document_origins(v));
        return y;
    }
    return x;
}

// The installed card directory, checked against the registry's pin of that card commit (engine#3843 review: the
// package lock alone left model.json and the programs, which loom-serve executes, unverified):
//   - model.json and model.json.lock, with loom-fetch's document origin undone (it must name this repo at this
//     commit), have the canonical sha256 the registry recorded;
//   - every other file is one the registry pins: a card file (program, data, tokenizer) or a parameter the verified
//     model.json places from a locked origin, the served checkpoint included, at its size and sha256;
//   - every pinned card file and the checkpoint are present; no other file, and no link to a directory, is there
//     (loom-fetch's own empty .loom-fetch.lock excepted).
// `sha_of` hashes a path (serve passes the cached hasher). "" when it verifies, else the first reason.
inline std::string verify_community_card(const std::string& card_dir, const CommunityEntry& e,
                                         const std::function<std::string(const std::string&)>& sha_of) {
    namespace fs = std::filesystem;
    if (e.card_files.empty() || e.card_mj_sha.empty() || e.card_lock_sha.empty())
        return "the registry pins none of this card's files (card_files/card_json missing: rebuild the registry)";
    const fs::path dir(card_dir);
    const std::string doc_url = "https://huggingface.co/" + e.id + "/resolve/" + e.revision + "/";
    auto load = [&](const char* name, json& out) -> std::string {
        std::error_code ec;
        if (fs::is_symlink(dir / name, ec) || !fs::is_regular_file(dir / name, ec)) return std::string(name) + " is missing";
        std::ifstream in(dir / name, std::ios::binary);
        try { out = json::parse(in); } catch (const std::exception& x) { return std::string(name) + " is not JSON: " + x.what(); }
        return out.is_object() ? "" : std::string(name) + " is not a JSON object";
    };
    json mj, lk;
    if (std::string bad = load("model.json", mj); !bad.empty()) return bad;
    if (mj.contains("origins") && mj["origins"].is_object() && mj["origins"].contains("document")) {
        if (mj["origins"]["document"] != json{{"kind", "url"}, {"url", doc_url}})
            return "model.json: its document origin is not " + doc_url;
        mj["origins"].erase("document");
    }
    mj = undo_document_origins(mj);
    if (canonical_sha(mj) != e.card_mj_sha) return "model.json is not the one the registry pinned for this commit";
    if (std::string bad = load("model.json.lock", lk); !bad.empty()) return bad;
    if (lk.contains("origins") && lk["origins"].is_object() && lk["origins"].contains("document")) {
        if (lk["origins"]["document"] != json{{"requested", {{"kind", "url"}, {"url", doc_url}}}})
            return "model.json.lock: its document origin is not " + doc_url;
        lk["origins"].erase("document");
    }
    if (lk.contains("files") && lk["files"].is_array()) {
        for (auto& f : lk["files"])
            if (f.is_object() && f.contains("origin") && f["origin"].is_string() &&
                f["origin"].get<std::string>().rfind("@document/", 0) == 0)
                f["origin"] = f["origin"].get<std::string>().substr(10);
        std::stable_sort(lk["files"].begin(), lk["files"].end(), [](const json& a, const json& b) {
            return a.value("origin", "") < b.value("origin", "");
        });
    }
    if (canonical_sha(lk) != e.card_lock_sha) return "model.json.lock is not the one the registry pinned for this commit";

    struct Want { std::string sha; uint64_t size; bool required; };
    std::map<std::string, Want> want;
    for (const auto& f : e.card_files) {
        if (!safe_rel_path(f.origin)) return "card file " + f.origin + " is not a plain relative path";
        want[f.origin] = {f.sha256, f.size, true};
    }
    std::map<std::string, const CommunityLockFile*> locked;
    for (const auto& l : e.lock) locked[l.origin] = &l;
    const std::string served = "@" + e.ck_origin + "/" + e.ck_file;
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
                    for (const auto& f : p["files"]) {
                        if (!f.is_object() || !f.contains("origin") || !f.contains("path") || !f["origin"].is_string() ||
                            !f["path"].is_string())
                            continue;
                        const auto l = locked.find(f["origin"].get<std::string>());
                        if (l == locked.end()) continue;
                        const std::string rel = f["path"].get<std::string>();
                        if (!safe_rel_path(rel)) return "parameter path " + rel + " is not a plain relative path";
                        Want& w = want[rel];
                        w.sha = l->second->sha256;
                        w.size = l->second->size;
                        w.required = w.required || l->first == served;
                    }
                }
            }
        }
    std::set<std::string> seen;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(dir, ec); !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        const fs::path p = it->path();
        const std::string rel = p.lexically_relative(dir).generic_string();
        std::error_code e2;
        const bool link = it->is_symlink(e2);
        if (!link && it->is_directory(e2)) continue;
        if (link && fs::is_directory(p, e2)) return rel + " is a link to a directory";
        if (rel == "model.json" || rel == "model.json.lock") continue;
        if (rel == ".loom-fetch.lock") {
            if (link || fs::file_size(p, e2) != 0) return ".loom-fetch.lock is not loom-fetch's empty lock file";
            continue;
        }
        const auto w = want.find(rel);
        if (w == want.end()) return "unexpected file " + rel + ": the registry does not pin it for this card";
        if (!fs::is_regular_file(p, e2)) return rel + ": " + p.string() + " is missing";
        if (fs::file_size(p, e2) != w->second.size)
            return rel + ": " + p.string() + " is not " + std::to_string(w->second.size) + " bytes";
        if (sha_of(p.string()) != w->second.sha) return rel + ": " + p.string() + " does not have the registry's sha256";
        seen.insert(rel);
    }
    if (ec) return "cannot list " + card_dir + ": " + ec.message();
    for (const auto& [rel, w] : want)
        if (w.required && !seen.count(rel)) return rel + ": " + (dir / rel).string() + " is missing";
    return "";
}

// engine#3877: the registry entry a shipped route's card IS, when that card is a gated community package and no copy
// of it is installed under <cards>/<card>: gate-pass for THIS route (gate.route), the route's own checkpoint bytes
// (sha256 + size), the route's card name = the package's repo name, and an unflagged licence (a flagged one is never
// installed without the user's opt-in, owner rule 12-05). Serve then installs it like an untested card (fetch on first
// use at the entry's pinned, i.e. gated, commit; whole-card verification on fetch and on every start), into
// community_card_dir(). nullptr when the route has no such entry.
inline const CommunityEntry* gated_community_for_route(const LoomCommunity& c, const LoomRoute& r) {
    const std::string card = std::filesystem::path(r.card).lexically_normal().filename().string();
    if (card.empty() || r.sha256.empty() || r.size == 0) return nullptr;
    for (const auto& e : c.entries) {
        const size_t slash = e.id.find('/');
        if (e.gate != "gate-pass" || e.gate_route != r.id || e.licence_flag || slash == std::string::npos ||
            e.id.substr(slash + 1) != card || e.sha256 != r.sha256 || e.size != r.size)
            continue;
        return &e;
    }
    return nullptr;
}

// The checkpoint links loom-fetch reads its origin from, as [link under origin_root, target]: the served file is the
// user's .gguf; the other files of the same origin in the lock (a split GGUF's further shards) are the same names
// beside it, where present. Empty when a registry name would leave origin_root (see community_origin_link).
inline std::vector<std::pair<std::string, std::string>> community_origin_targets(const std::string& origin_root,
                                                                                 const CommunityEntry& e,
                                                                                 const std::string& model_path) {
    namespace fs = std::filesystem;
    std::vector<std::pair<std::string, std::string>> out;
    const std::string served = community_origin_link(origin_root, e);
    if (served.empty()) return out;
    std::error_code ec;
    out.push_back({served, fs::absolute(model_path, ec).string()});
    const std::string prefix = "@" + e.ck_origin + "/";
    for (const auto& l : e.lock) {
        if (l.origin.rfind(prefix, 0) != 0) continue;
        const std::string f = l.origin.substr(prefix.size());
        if (f == e.ck_file || !safe_rel_path(f) || f.find('/') != std::string::npos) continue;
        const fs::path beside = fs::absolute(model_path, ec).parent_path() / f;
        if (fs::is_regular_file(beside, ec)) out.push_back({(fs::path(origin_root) / f).string(), beside.string()});
    }
    return out;
}

// The label a gated community route carries in /v1/models and /props (engine#3877): gated, like any shipped route.
inline json community_gated_route_json(const CommunityEntry& e, const std::string& gate) {
    return {{"route", "gated"},
            {"gate", gate},
            {"source", "community"},
            {"card", e.id},
            {"revision", e.revision},
            {"licence", licence_json(e)}};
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
