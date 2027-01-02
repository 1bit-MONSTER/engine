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

// The Loom GPU route (docs/loom-route.md): `1bit serve` serves a .gguf on the GPU through `loom-serve`
// (AMD's Loom programs on the HRX runtime) when config/loom-routes.json has an entry for that model, and
// through the llama.cpp fork's llama-server (the frozen fallback) when it has none. A model gets an entry
// only after it passed the Loom-vs-fallback gate (speed and accuracy, docs/loom-route.md "Gate"). The shipped
// table is config/loom-routes.json, not empty: 21 entries at the time of writing, each naming its card and gate
// link; a GGUF with no entry, or any model under --no-loom / ONEBIT_NO_LOOM=1, takes the llama.cpp fallback.
//
// Everything here is a pure function of its inputs (the table text, a reply body, a byte stream), so
// tests/loom_route_test.cpp checks it without a GPU or a server:
//   - LoomRoutes::parse / match_loom_route: the table, and which entry (if any) a model file matches;
//   - loom_ready: what loom-serve's GET /v1/status says about the card serve registered;
//   - loom_request: a llama-server-shaped request made acceptable to loom-serve, which rejects every
//     field it does not implement (HTTP 400) instead of ignoring it;
//   - loom_reply / LoomSse: loom-serve's replies made to look like llama-server's where clients read
//     them (the `model` name, a `timings` object Lemonade's telemetry reads, usage in the final chunk).
#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <sys/mount.h>  // statfs (engine#3883: macOS has no sys/vfs.h)
#ifndef st_mtim
#define st_mtim st_mtimespec  // Darwin spelling of the POSIX.1-2008 members
#endif
#ifndef st_ctim
#define st_ctim st_ctimespec
#endif
#elif !defined(_WIN32)
#include <sys/vfs.h>
#endif
#include <unistd.h>

namespace onebit::loom {

using json = nlohmann::json;

// ---------------------------------------------------------------------------------------------------
// SHA-256 over a stream (a GGUF is gigabytes; app/hrx_runtime.h's helper reads its input whole).

class Sha256 {
public:
    void update(const uint8_t* p, size_t n) {
        len_ += n;
        while (n > 0) {
            const size_t take = std::min(n, size_t(64) - fill_);
            std::copy(p, p + take, buf_ + fill_);
            fill_ += take;
            p += take;
            n -= take;
            if (fill_ == 64) { block(buf_); fill_ = 0; }
        }
    }
    std::string hex() {
        const uint64_t bits = len_ * 8;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (fill_ != 56) update(&zero, 1);
        uint8_t tail[8];
        for (int i = 0; i < 8; i++) tail[i] = uint8_t(bits >> (8 * (7 - i)));
        update(tail, 8);
        char out[65];
        for (int i = 0; i < 8; i++) std::snprintf(out + 8 * i, 9, "%08x", h_[i]);
        return out;
    }

private:
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* m) {
        static const uint32_t K[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t w[64];
        for (int i = 0; i < 16; i++)
            w[i] = uint32_t(m[4 * i]) << 24 | uint32_t(m[4 * i + 1]) << 16 | uint32_t(m[4 * i + 2]) << 8 | m[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (int i = 0; i < 64; i++) {
            const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }
    uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t buf_[64] = {};
    size_t fill_ = 0;
    uint64_t len_ = 0;
};

// sha256 of a whole file, read in 4 MiB pieces; "" when it cannot be read.
inline std::string sha256_of_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    Sha256 s;
    std::vector<char> buf(size_t(4) << 20);
    while (f) {
        f.read(buf.data(), std::streamsize(buf.size()));
        const std::streamsize n = f.gcount();
        if (n > 0) s.update(reinterpret_cast<const uint8_t*>(buf.data()), size_t(n));
    }
    if (f.bad()) return "";
    return s.hex();
}

// engine#3619: the verified sha256 of a checkpoint, cached so that a second load of the same unchanged file does not
// hash it again (17.66 GB took 124-170 s on every load). One file per checkpoint in `dir`, named <st_dev>-<st_ino>,
// holding "2 <size> <mtime_ns> <ctime_ns> <sha256> <unix time of the hash>". A cached digest is used only when the
// file's device, inode, size, mtime_ns AND ctime_ns (of the file itself, after symlinks) all equal the record's.
// ctime is the field that matters (review of #3620): mtime is set from userspace (utimensat, touch -d, cp -p,
// rsync -t --inplace), so a same-size in-place rewrite with its mtime put back keeps (dev, ino, size, mtime), but the
// kernel moves ctime on every data or metadata change and no unprivileged call sets it back. A chmod/chown of the
// file therefore costs one re-hash, the safe direction. st_dev may change across a reboot (overlay, btrfs, removable
// media): that is a miss too, so keep it in the key. Records of format 1 (no ctime) are misses and are rewritten.
// The cache assumes nanosecond timestamps; on vfat/exfat (2 s / 10 ms ticks) it is not used (statfs, below).
// The cache must not become a way to skip the hash: a record is trusted only when it and its directory are owned by
// this process's user and neither is group/other-writable, and neither is a symlink; anything else is ignored (hashed
// as before, not written). Writes are atomic (a temp file in the same directory, fsync, rename) and only happen when
// the file's identity is the same after hashing as before. `dir` empty = no cache.
struct FileIdentity {
    uint64_t dev = 0, ino = 0, size = 0;
    int64_t mtime_ns = 0, ctime_ns = 0;
    bool operator==(const FileIdentity& o) const {
        return dev == o.dev && ino == o.ino && size == o.size && mtime_ns == o.mtime_ns && ctime_ns == o.ctime_ns;
    }
};
inline std::optional<FileIdentity> file_identity(const std::string& path) {
#if defined(_WIN32)
    // engine#3883 Windows: no inode, no nanosecond ctime and no POSIX owner to trust, so the identity the cache is keyed
    // on does not exist there -- no identity, no cache: every checkpoint is hashed (the "cannot tell" direction below).
    (void)path;
    return std::nullopt;
#else
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return std::nullopt;
    return FileIdentity{uint64_t(st.st_dev), uint64_t(st.st_ino), uint64_t(st.st_size),
                        int64_t(st.st_mtim.tv_sec) * 1000000000 + int64_t(st.st_mtim.tv_nsec),
                        int64_t(st.st_ctim.tv_sec) * 1000000000 + int64_t(st.st_ctim.tv_nsec)};
#endif
}
// owned by us, a directory (or a regular file), no group/other write, not a symlink
inline bool sha_cache_entry_trusted(const std::string& path, bool want_dir) {
#if defined(_WIN32)
    (void)path; (void)want_dir;
    return false;   // no POSIX owner or mode bits to check (file_identity above already keeps the cache off)
#else
    struct stat st {};
    if (::lstat(path.c_str(), &st) != 0) return false;
    if (want_dir ? !S_ISDIR(st.st_mode) : !S_ISREG(st.st_mode)) return false;
    return st.st_uid == ::geteuid() && (st.st_mode & (S_IWGRP | S_IWOTH)) == 0;
#endif
}
// vfat / exfat: 2 s / 10 ms timestamps, so a same-size rewrite inside one tick keeps mtime and ctime
inline bool coarse_timestamps(const std::string& path) {
#if defined(_WIN32)
    (void)path;
    return true;    // cannot tell (and FAT/exFAT volumes are common there): do not cache
#else
    struct statfs fs {};
    if (::statfs(path.c_str(), &fs) != 0) return true;   // cannot tell: do not cache
    return fs.f_type == 0x4d44 /* MSDOS_SUPER_MAGIC */ || fs.f_type == 0x2011BAB0 /* EXFAT_SUPER_MAGIC */;
#endif
}
// ONEBIT_LOOM_SHA_CACHE > $XDG_STATE_HOME/1bit/loom-route-sha > $HOME/.local/state/1bit/loom-route-sha > "" (no cache)
inline std::string default_sha_cache_dir(const char* env, const char* xdg_state, const char* home) {
    if (env) return env;   // set but empty = caching off
    if (xdg_state && *xdg_state) return (std::filesystem::path(xdg_state) / "1bit" / "loom-route-sha").string();
    if (home && *home) return (std::filesystem::path(home) / ".local" / "state" / "1bit" / "loom-route-sha").string();
    return "";
}
struct CachedSha {
    std::string sha;        // "" when the file cannot be read
    bool cached = false;    // true: from a trusted record that matches the file's identity
    int64_t verified = 0;   // unix time of the hash the record holds (cached only)
    std::string note;       // why the cache was not used or not written, when that is worth a log line
};
inline CachedSha sha256_of_file_cached(const std::string& path, const std::string& dir,
                                       const std::function<std::string(const std::string&)>& hash = sha256_of_file) {
    CachedSha out;
    const std::optional<FileIdentity> id = file_identity(path);
    if (!id || dir.empty()) { out.sha = hash(path); return out; }
    if (coarse_timestamps(path)) {
        out.sha = hash(path);
        out.note = "the checkpoint's filesystem has coarse timestamps (vfat/exfat): sha256 not cached";
        return out;
    }
    const std::string rec = (std::filesystem::path(dir) / (std::to_string(id->dev) + "-" + std::to_string(id->ino))).string();
    const bool dir_ok = sha_cache_entry_trusted(dir, true);
    if (dir_ok && sha_cache_entry_trusted(rec, false)) {
        std::ifstream in(rec, std::ios::binary);
        int ver = 0;
        uint64_t size = 0;
        int64_t mtime = 0, ctime = 0, when = 0;
        std::string sha;
        if (in >> ver && ver == 2 && in >> size >> mtime >> ctime >> sha >> when && size == id->size &&
            mtime == id->mtime_ns && ctime == id->ctime_ns &&
            sha.size() == 64 && sha.find_first_not_of("0123456789abcdef") == std::string::npos) {
            out.sha = sha;
            out.cached = true;
            out.verified = when;
            return out;
        }
    }
    out.sha = hash(path);
    if (out.sha.empty()) return out;
#if !defined(_WIN32)   // unreachable there: file_identity() has no identity on Windows, so the cache returned above
    if (!dir_ok) {
        std::error_code ec;
        if (!std::filesystem::exists(dir, ec)) {
            std::filesystem::create_directories(dir, ec);
            if (!ec) ::chmod(dir.c_str(), 0700);
        }
        if (!sha_cache_entry_trusted(dir, true)) {
            out.note = "sha256 cache " + dir + " is not a directory of this user without group/other write: not cached";
            return out;
        }
    }
    if (const std::optional<FileIdentity> after = file_identity(path); !after || !(*after == *id)) {
        out.note = "the file changed while it was hashed: not cached";
        return out;
    }
    std::string tmp = rec + ".XXXXXX";
    const int fd = ::mkstemp(tmp.data());
    if (fd < 0) { out.note = "cannot write the sha256 cache in " + dir; return out; }
    const std::string line = "2 " + std::to_string(id->size) + " " + std::to_string(id->mtime_ns) + " " +
                             std::to_string(id->ctime_ns) + " " + out.sha + " " +
                             std::to_string(int64_t(::time(nullptr))) + "\n";
    bool ok = ::fchmod(fd, 0600) == 0 && ::write(fd, line.data(), line.size()) == ssize_t(line.size()) && ::fsync(fd) == 0;
    ok = ::close(fd) == 0 && ok;
    if (!ok || ::rename(tmp.c_str(), rec.c_str()) != 0) {
        ::unlink(tmp.c_str());
        out.note = "cannot write the sha256 cache in " + dir;
    }
#endif
    return out;
}

// ---------------------------------------------------------------------------------------------------
// The table (config/loom-routes.json, compiled in; `serve --loom-routes FILE` replaces it).

struct LoomRoute {
    std::string id;                    // a name for logs ("qwen3-0.6b-q4_k_m")
    std::vector<std::string> models;   // match.model: served ids / file names (serve's model id or the file name)
    std::string sha256;                // match.gguf_sha256: the exact checkpoint the gate measured
    uint64_t size = 0;                 // match.gguf_size: its size in bytes (checked first, so a miss costs no hash)
    std::string card;                  // the fetched Loom package: a model.json, or the directory holding it
    std::string preset;                // --preset=NAME, for a card with several presets
    std::string device;                // loom-serve --device URI (default amdgpu://)
    std::vector<std::string> args;     // more loom-serve flags, as written (--memory_bytes=..., ...)
    std::vector<std::string> env;      // NAME=VALUE for loom-serve's environment (a value the user set wins)
    std::string gate;                  // where the gate's result is recorded (an issue link); required
};

struct LoomRoutes {
    std::vector<LoomRoute> routes;

    bool parse(const std::string& text, std::string& err) {
        routes.clear();
        json j;
        try {
            j = json::parse(text);
        } catch (const std::exception& e) {
            err = std::string("not JSON: ") + e.what();
            return false;
        }
        if (!j.is_object() || !j.contains("routes") || !j["routes"].is_array()) {
            err = "expected an object with a \"routes\" array";
            return false;
        }
        static const char* kKeys[] = {"id", "match", "card", "preset", "device", "args", "env", "gate", "why", "measured"};
        static const char* kMatch[] = {"model", "gguf_sha256", "gguf_size"};
        for (size_t i = 0; i < j["routes"].size(); ++i) {
            const json& r = j["routes"][i];
            const std::string at = "routes[" + std::to_string(i) + "]";
            if (!r.is_object()) { err = at + ": expected an object"; return false; }
            for (const auto& [k, v] : r.items()) {
                (void)v;
                if (std::find(std::begin(kKeys), std::end(kKeys), k) == std::end(kKeys)) {
                    err = at + ": unknown key \"" + k + "\"";
                    return false;
                }
            }
            LoomRoute out;
            auto str = [&](const char* key, std::string& dst, bool required) {
                if (!r.contains(key)) {
                    if (required) err = at + ": \"" + key + "\" is required";
                    return !required;
                }
                if (!r[key].is_string() || r[key].get<std::string>().empty()) {
                    err = at + ": \"" + key + "\" must be a non-empty string";
                    return false;
                }
                dst = r[key].get<std::string>();
                return true;
            };
            auto strings = [&](const json& v, const std::string& name, std::vector<std::string>& dst) {
                if (!v.is_array()) { err = at + ": \"" + name + "\" must be a list of strings"; return false; }
                for (const auto& s : v) {
                    if (!s.is_string()) { err = at + ": \"" + name + "\" must be a list of strings"; return false; }
                    dst.push_back(s.get<std::string>());
                }
                return true;
            };
            if (!str("id", out.id, true) || !str("card", out.card, true) || !str("gate", out.gate, true) ||
                !str("preset", out.preset, true) || !str("device", out.device, false))
                return false;
            if (r.contains("args") && !strings(r["args"], "args", out.args)) return false;
            if (r.contains("env")) {
                if (!r["env"].is_object()) { err = at + ": \"env\" must be an object of strings"; return false; }
                for (const auto& [k, v] : r["env"].items()) {
                    if (!v.is_string()) { err = at + ": \"env\" must be an object of strings"; return false; }
                    out.env.push_back(k + "=" + v.get<std::string>());
                }
            }
            if (!r.contains("match") || !r["match"].is_object()) { err = at + ": \"match\" is required (an object)"; return false; }
            const json& m = r["match"];
            for (const auto& [k, v] : m.items()) {
                (void)v;
                if (std::find(std::begin(kMatch), std::end(kMatch), k) == std::end(kMatch)) {
                    err = at + ".match: unknown key \"" + k + "\"";
                    return false;
                }
            }
            if (m.contains("model") && !strings(m["model"], "match.model", out.models)) return false;
            if (m.contains("gguf_sha256")) {
                if (!m["gguf_sha256"].is_string()) { err = at + ".match.gguf_sha256 must be a string"; return false; }
                out.sha256 = m["gguf_sha256"].get<std::string>();
                std::transform(out.sha256.begin(), out.sha256.end(), out.sha256.begin(),
                               [](unsigned char c) { return char(std::tolower(c)); });
                if (out.sha256.size() != 64 || out.sha256.find_first_not_of("0123456789abcdef") != std::string::npos) {
                    err = at + ".match.gguf_sha256 is not a sha256 (64 hex)";
                    return false;
                }
                if (!m.contains("gguf_size") || !m["gguf_size"].is_number_unsigned() || m["gguf_size"].get<uint64_t>() == 0) {
                    err = at + ".match.gguf_sha256 needs gguf_size (bytes): the size is compared first, so a "
                               "model that is not this checkpoint is never hashed";
                    return false;
                }
                out.size = m["gguf_size"].get<uint64_t>();
            } else if (m.contains("gguf_size")) {
                err = at + ".match.gguf_size without gguf_sha256: a size alone does not name a checkpoint";
                return false;
            }
            if (out.models.empty() && out.sha256.empty()) {
                err = at + ".match names nothing: give \"model\" and/or \"gguf_sha256\" + \"gguf_size\"";
                return false;
            }
            routes.push_back(std::move(out));
        }
        return true;
    }
};

// The names `1bit serve` matches a model by: its --alias (Lemonade passes its catalogue name), the file's stem and the
// file's name. A split GGUF is served by its first shard, so its stem ends in -00001-of-0000N (engine#3881 review).
inline std::vector<std::string> loom_route_names(const std::string& alias, const std::string& model_path) {
    const std::filesystem::path p(model_path);
    return {alias, p.stem().string(), p.filename().string()};
}

// The entry a model matches, or none. Every condition an entry names must hold: its model names (any
// one of them equals one of `names`) and its checkpoint (the file's size, then its sha256). `sha_of`
// is called at most once, and only for a file whose size equals an entry's, so an empty table or a
// table of other checkpoints never reads the model.
inline const LoomRoute* match_loom_route(const LoomRoutes& t, const std::string& model_path,
                                         const std::vector<std::string>& names,
                                         const std::function<std::string(const std::string&)>& sha_of,
                                         std::string* sha_out = nullptr) {
    std::optional<std::string> sha;
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(model_path, ec);
    for (const LoomRoute& r : t.routes) {
        if (!r.models.empty()) {
            bool named = false;
            for (const auto& m : r.models)
                for (const auto& n : names) named = named || (!n.empty() && m == n);
            if (!named) continue;
        }
        if (!r.sha256.empty()) {
            if (ec || size != r.size) continue;
            if (!sha) sha = sha_of(model_path);
            if (*sha != r.sha256) continue;
            if (sha_out) *sha_out = *sha;
        }
        return &r;
    }
    return nullptr;
}

// engine#3905: the entry a model would have matched by its checkpoint (size equal; the sha256 is not read here) but
// that names models none of `names` equals - a GGUF saved under another file name, served with no --alias. The
// matcher skips it (every key given must hold, so a renamed file never pays a multi-GB hash), and serve says so in
// one line instead of falling back in silence. nullptr when there is none.
inline const LoomRoute* name_skipped_loom_route(const LoomRoutes& t, const std::string& model_path,
                                                const std::vector<std::string>& names) {
    std::error_code ec;
    const uint64_t size = std::filesystem::file_size(model_path, ec);
    if (ec) return nullptr;
    // Size only, and that is the most this line can honestly say: it is what a renamed file DOES change (the sha),
    // so the sha is the one key it cannot use. Two different checkpoints of byte-identical size in one directory would
    // both fit it, and the note would name the wrong one -- it can make the sentence wrong, never the match, because
    // match_loom_route() still requires gguf_sha256.
    for (const LoomRoute& r : t.routes) {
        if (r.models.empty() || r.sha256.empty() || r.size != size) continue;
        bool named = false;
        for (const auto& m : r.models)
            for (const auto& n : names) named = named || (!n.empty() && m == n);
        if (!named) return &r;
    }
    return nullptr;
}

// The card file an entry names: absolute as written, else under `cards_dir`; a directory means its model.json.
// The card path is checked before anything opens it (CodeQL cpp/path-injection: the cards directory
// can come from ONEBIT_LOOM_CARDS): a relative card may not climb out of the cards directory with
// "..", and the result must be a regular file named model.json. "" when the path is refused.
inline std::string loom_card_path(const LoomRoute& r, const std::string& cards_dir) {
    namespace fs = std::filesystem;
    fs::path card = fs::path(r.card).lexically_normal();
    if (card.empty()) return "";
    if (card.is_relative())
        for (const auto& part : card)
            if (part == "..") return "";
    fs::path p = card;
    if (p.is_relative() && !cards_dir.empty()) p = (fs::path(cards_dir) / p).lexically_normal();
    std::error_code ec;
    if (fs::is_directory(p, ec)) p /= "model.json";
    if (p.filename() != "model.json" || !fs::is_regular_file(p, ec)) return "";
    return p.string();
}

// The model id a card registers under (model.id): what a request's `model` must name. "" when the
// card cannot be read; `why` then says what is wrong.
inline std::string loom_card_model_id(const std::string& card, std::string& why) {
    std::ifstream in(card, std::ios::binary);
    if (!in) { why = "cannot read " + card; return ""; }
    try {
        const json j = json::parse(in);
        if (j.contains("model") && j["model"].is_object() && j["model"].contains("id") && j["model"]["id"].is_string() &&
            !j["model"]["id"].get<std::string>().empty())
            return j["model"]["id"].get<std::string>();
        why = card + " has no model.id";
    } catch (const std::exception& e) {
        why = card + " is not JSON: " + e.what();
    }
    return "";
}

// True when the card is an embedding card and names the one preset loom-serve should run: a
// model.id, a service whose kind is "embedding", and exactly one preset for that service (or a
// preset literally named "embedding"). A card with several embedding presets is refused rather
// than guessed. |why| says what is missing.
inline bool loom_card_embedding(const std::string& card, std::string& model_id, std::string& preset, std::string& why) {
    std::ifstream in(card, std::ios::binary);
    if (!in) { why = "cannot read " + card; return false; }
    try {
        const json j = json::parse(in);
        if (!(j.contains("model") && j["model"].is_object() && j["model"].contains("id") &&
              j["model"]["id"].is_string() && !j["model"]["id"].get<std::string>().empty())) {
            why = card + " has no model.id";
            return false;
        }
        model_id = j["model"]["id"].get<std::string>();
        std::string service;
        if (j.contains("services") && j["services"].is_object()) {
            for (auto it = j["services"].begin(); it != j["services"].end(); ++it)
                if (it.value().is_object() && it.value().value("kind", "") == "embedding") { service = it.key(); break; }
        }
        if (service.empty()) { why = card + " has no embedding service"; return false; }
        std::vector<std::string> presets;
        if (j.contains("presets") && j["presets"].is_object()) {
            for (auto it = j["presets"].begin(); it != j["presets"].end(); ++it)
                if (it.value().is_object() && it.value().value("service", "") == service) presets.push_back(it.key());
        }
        if (presets.size() == 1) {
            preset = presets[0];
        } else if (j.contains("presets") && j["presets"].is_object() && j["presets"].contains("embedding")) {
            preset = "embedding";
        } else {
            why = card + " has no single embedding preset";
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        why = card + " is not JSON: " + e.what();
    }
    return false;
}

// engine#3350: a card assembled on the appliance's data partition (1bit-loom-cards) names its weights in model.json
// (`parameter/<file>`, origin `@checkpoint/<file>`) and links them into Lemonade's Hugging Face cache - but which
// snapshot revision a pull lands in is only known after the pull (the catalogue pulls the repo's head: the Inkling card's
// lock says ea0c79b2, the head moved to 800c946d with the same files). The model serve was given IS that checkpoint (the
// route matched its sha256), so each such parameter/ entry that is a link, or missing, is pointed at the file of the same
// name beside the model. A regular file (a card fetched with --materialize=copy) is never touched, and an entry whose
// sibling is not there is left as it is. Returns how many links were (re)made; `why` names a failure.
//
// A sibling whose size differs from the card's own model.json.lock entry for that origin is NOT linked, and `refused`
// is set: the checkpoint repo changed under the card. Measured 23 Nov: unsloth/Inkling-2-Mini-GGUF added
// dspark-Inkling-2-Mini-Q8_0_Old.gguf "a copy of the current DSpark drafter (padded-vocab layout)", i.e. the drafter at
// the card's name is about to be replaced, and a catalogue pull takes the repo's head. The route's sha256 match covers
// the main model only; loom-fetch would check the lock, but the appliance links instead of fetching. Size only (no
// hashing at serve start): a different layout is a different size.
// What a person does about a companion origin's missing weights (engine#3562 review): on 1bit OS no command pulls a
// companion repository - Lemonade's pull fetches only the checkpoint - and 1bit-loom-companions (engine#3561) fetches
// it, pinned and sha256-checked, within 5 minutes of the model's pull; elsewhere the repository is pulled by hand.
// Pure: the caller says whether that tool is on this machine.
inline std::string companion_fix_hint(const std::string& repo, bool fetcher_on_box) {
    if (repo.empty()) return std::string();       // nothing to name, nothing to say (either branch)
    if (fetcher_on_box)                           // review cl-pragent: say WHICH companion in both branches
        return ": " + repo + " is fetched by this box (1bit-loom-companions, every 5 minutes once the model is pulled) - "
               "`1bit-loom-companions --status` says where it is, `--once` fetches it now";
    return ": pull " + repo;
}

inline int loom_link_card_parameters(const std::string& card_model_json, const std::string& model_path, std::string& why,
                                     bool* refused = nullptr) {
    namespace fs = std::filesystem;
    std::ifstream in(card_model_json, std::ios::binary);
    if (!in) { why = "cannot read " + card_model_json; return 0; }
    json j;
    try { j = json::parse(in); } catch (const std::exception& e) { why = card_model_json + " is not JSON: " + e.what(); return 0; }
    // engine#3528: the model's directory is made ABSOLUTE first - a relative `-m models/x.gguf` used to write the link
    // target relative to the cards directory ("-> models/x.gguf"), which dangles there
    std::error_code abs_ec;
    const fs::path model_abs = fs::absolute(fs::path(model_path), abs_ec);
    const fs::path card_dir = fs::path(card_model_json).parent_path(),
                   model_dir = (abs_ec ? fs::path(model_path) : model_abs).parent_path();
    std::map<std::string, std::uintmax_t> lock_size;   // origin -> size, from the card's own lock (absent lock: no check)
    std::map<std::string, std::string> lock_sha;        // origin -> sha256, same lock
    std::map<std::string, std::string> lock_rev;        // origin NAME (e.g. "mxfp8") -> the revision the lock pinned
    {
        std::ifstream lin(card_dir / "model.json.lock", std::ios::binary);
        if (lin) {
            try {
                const json lk = json::parse(lin);
                if (lk.contains("origins") && lk["origins"].is_object())   // origin name -> the revision the lock pinned
                    for (const auto& ov : lk["origins"].items()) {
                        const json& o = ov.value();
                        const json* rv = nullptr;
                        if (o.is_object() && o.contains("resolved") && o["resolved"].is_object() && o["resolved"].contains("revision"))
                            rv = &o["resolved"]["revision"];
                        else if (o.is_object() && o.contains("requested") && o["requested"].is_object() && o["requested"].contains("revision"))
                            rv = &o["requested"]["revision"];
                        if (rv && rv->is_string()) lock_rev[ov.key()] = rv->get<std::string>();
                    }
                if (lk.contains("files") && lk["files"].is_array())
                    for (const auto& f : lk["files"])
                        if (f.is_object() && f.contains("origin") && f["origin"].is_string() && f.contains("size") &&
                            f["size"].is_number_unsigned())
                        {
                            lock_size[f["origin"].get<std::string>()] = f["size"].get<std::uintmax_t>();
                            if (f.contains("sha256") && f["sha256"].is_string())
                                lock_sha[f["origin"].get<std::string>()] = f["sha256"].get<std::string>();
                        }
            } catch (const std::exception&) {
            }
        }
    }
    int made = 0;
    std::vector<const json*> stack = {&j};
    while (!stack.empty()) {
        const json* o = stack.back();
        stack.pop_back();
        if (o->is_array()) { for (const auto& v : *o) stack.push_back(&v); continue; }
        if (!o->is_object()) continue;
        for (const auto& kv : o->items()) stack.push_back(&kv.value());
        if (!o->contains("path") || !o->contains("origin") || !(*o)["path"].is_string() || !(*o)["origin"].is_string()) continue;
        const std::string origin = (*o)["origin"].get<std::string>(), rel = (*o)["path"].get<std::string>();
        const std::string pre = "@checkpoint/";
        if (origin.compare(0, pre.size(), pre) != 0) continue;
        const fs::path name = fs::path(origin.substr(pre.size())).filename(), link = (card_dir / rel).lexically_normal();
        bool climbs = false;
        for (const auto& part : fs::path(rel)) climbs = climbs || part == "..";
        if (name.empty() || climbs) continue;
        // the link must stay inside the card: an ABSOLUTE path replaces card_dir in `card_dir / rel` (std::filesystem), and
        // serve runs as root, so a card naming "/etc/resolv.conf" would have it deleted and re-pointed; a symlinked
        // directory inside the card would lead out the same way. A card is downloaded content, so neither is trusted.
        const fs::path relp(rel);
        if (relp.is_absolute() || relp.has_root_name() || relp.has_root_directory()) continue;
        {
            std::error_code cec;
            const fs::path base = fs::weakly_canonical(card_dir, cec), parent = fs::weakly_canonical(link.parent_path(), cec);
            if (cec) continue;
            const fs::path inside = parent.lexically_relative(base);
            if (inside.empty() || *inside.begin() == "..") continue;
        }
        std::error_code ec;
        fs::path target = model_dir / name;
        if (const auto it = lock_size.find(origin); it != lock_size.end()) {
            const std::uintmax_t want = it->second;
            auto fits = [&](const fs::path& p) {
                std::error_code e;
                return fs::is_regular_file(p, e) && fs::file_size(p, e) == want && !e;
            };
            // a link that already resolves to a file of the lock's size is kept: a normal start hashes nothing
            if (fs::is_symlink(fs::symlink_status(link, ec)) && fits(fs::canonical(link, ec)) && !ec) continue;
            if (!fits(target)) {
                // engine#3394 + orchestrator 23 Nov (option b): the file under the card's name is missing or another size
                // (unsloth keeps the old DSpark drafter as dspark-Inkling-2-Mini-Q8_0_Old.gguf and the Lemonade entry
                // pulls that name), so the lock's sha256 picks the file: every same-size file beside the model is hashed
                // once, when the link is made
                fs::path found;
                if (const auto sh = lock_sha.find(origin); sh != lock_sha.end())
                    for (const auto& de : fs::directory_iterator(model_dir, ec))
                        if (fits(de.path()) && sha256_of_file(de.path().string()) == sh->second) { found = de.path(); break; }
                if (found.empty()) {
                    // refuse only when a file of the card's name IS there with other bytes (the checkpoint changed under
                    // the card). A file that is simply absent is left as before: a card may list variants its preset never
                    // loads (loom-fun's Inkling r9700 card also names a UD-Q8_K_XL file), and loom-serve reports a missing
                    // file of the selected variant itself, by name, at registration.
                    if (fs::exists(target, ec)) {
                        why += std::string(why.empty() ? "" : "; ") + "no file beside the model has the size (" +
                               std::to_string(want) + ") and sha256 the card's lock gives for " + origin +
                               ": the checkpoint changed under the card, not linked";
                        if (refused) *refused = true;
                    }
                    continue;
                }
                target = found;
            }
        } else if (!fs::is_regular_file(target, ec)) {
            continue;
        }
        const fs::file_status st = fs::symlink_status(link, ec);
        if (fs::exists(st) && !fs::is_symlink(st)) continue;
        if (fs::is_symlink(st) && fs::read_symlink(link, ec) == target) continue;
        ec.clear();
        fs::create_directories(link.parent_path(), ec);
        if (ec) {
            why += std::string(why.empty() ? "" : "; ") + "cannot create " + link.parent_path().string() + " (" +
                   ec.message() + "): the card needs a directory there to hold its weight links";
            if (refused) *refused = true;
            continue;
        }
        // One error_code per step, and the step named in the message. Sharing one `ec` across remove() and
        // create_symlink() reported the SECOND error: a root-owned cards directory makes remove() fail with EACCES,
        // leaves the old link in place, and create_symlink() then fails with EEXIST ("File exists") — which reads as
        // "the file is already right" when the truth is "the directory is not writable". Measured 12-12 on
        // /data/loom-cards, where that message cost a four-step diagnosis (engine#3847).
        ec.clear();
        fs::remove(link, ec);
        if (ec) {
            why += std::string(why.empty() ? "" : "; ") + "cannot replace " + link.string() + " (" + ec.message() +
                   "): the cards directory must be writable by the user running this server, or its " +
                   link.filename().string() + " must already point at " + target.string();
            if (refused) *refused = true;
            continue;
        }
        ec.clear();
        fs::create_symlink(target, link, ec);
        if (ec) {
            // a link the card needs and cannot get (a non-root shell and a root-owned cards dir, engine#3545 review): the
            // card is not usable as it stands, so serve takes the llama.cpp route instead of starting Loom on a stale link
            why += std::string(why.empty() ? "" : "; ") + "cannot link " + link.string() + " -> " + target.string() + ": " +
                   ec.message();
            if (refused) *refused = true;
            continue;
        }
        ++made;
    }
    // engine#3553 review: a card can bind weights from OTHER named origins than the checkpoint (the native Inkling card's
    // `@mxfp8/` experts, pulled from their own repo). serve does not relink those - boot or the catalogue pull links them -
    // but a missing one used to go unnoticed: Loom started and loom-serve failed at load, naming no file. In the variant(s)
    // that serve this model (a `@checkpoint/` file of the served file's name), every other named origin's parameter must
    // resolve to a regular file of the lock's size; otherwise the card is refused and the reason names the origin, the
    // size and the repository to pull. Unused variants are not checked (engine#3406), nor is a card no variant of which
    // names the served file.
    if (j.contains("variants") && j["variants"].is_object()) {
        const std::string served = fs::path(model_path).filename().string();
        auto files_of = [](const json& v, auto&& visit) {
            std::vector<const json*> st = {&v};
            while (!st.empty()) {
                const json* x = st.back();
                st.pop_back();
                if (x->is_array()) { for (const auto& e : *x) st.push_back(&e); continue; }
                if (!x->is_object()) continue;
                for (const auto& kv : x->items()) st.push_back(&kv.value());
                if (x->contains("path") && x->contains("origin") && (*x)["path"].is_string() && (*x)["origin"].is_string())
                    visit((*x)["path"].get<std::string>(), (*x)["origin"].get<std::string>());
            }
        };
        const std::string ck = "@checkpoint/";
        for (const auto& var : j["variants"].items()) {
            bool serves = false;
            files_of(var.value(), [&](const std::string&, const std::string& origin) {
                if (origin.compare(0, ck.size(), ck) == 0 && fs::path(origin.substr(ck.size())).filename().string() == served)
                    serves = true;
            });
            if (!serves) continue;
            files_of(var.value(), [&](const std::string& rel, const std::string& origin) {
                if (origin.empty() || origin[0] != '@' || origin.compare(0, ck.size(), ck) == 0) return;
                const auto slash = origin.find('/');
                if (slash == std::string::npos) return;
                std::error_code fec;
                const fs::path f = (card_dir / rel).lexically_normal();
                const auto want = lock_size.find(origin);
                auto sized_ok = [&](const fs::path& p) {
                    std::error_code e;
                    return fs::is_regular_file(p, e) && !e && (want == lock_size.end() || fs::file_size(p, e) == want->second) && !e;
                };
                const bool present = fs::is_regular_file(f, fec) && !fec;
                if (sized_ok(f)) return;
                std::string repo;
                const std::string oname = origin.substr(1, slash - 1);
                if (j.contains("origins") && j["origins"].is_object() && j["origins"].contains(oname) &&
                    j["origins"][oname].is_object() && j["origins"][oname].contains("repository") &&
                    j["origins"][oname]["repository"].is_string())
                    repo = j["origins"][oname]["repository"].get<std::string>();
                // engine#3553 review (cl-hf): boot links a named origin into the HF cache snapshot of the LOCK's revision, but
                // a pull by `main` lands in the snapshot of the repo's head (a README edit moves it). When the served model is
                // in an HF cache (<hub>/models--o--r/snapshots/<rev>/<file>), look for the origin's file in every snapshot of
                // its repo there: the lock's size picks it, its sha256 breaks a tie; the link is (re)made inside the card,
                // with the same containment rules as a checkpoint link.
                const fs::path name = fs::path(origin.substr(slash + 1)).filename(), relp(rel);
                bool contained = !name.empty() && !relp.is_absolute() && !relp.has_root_name() && !relp.has_root_directory();
                for (const auto& part : relp) contained = contained && part != "..";
                if (contained) {
                    std::error_code cec;
                    const fs::path base = fs::weakly_canonical(card_dir, cec), parent = fs::weakly_canonical(f.parent_path(), cec);
                    const fs::path inside = cec ? fs::path() : parent.lexically_relative(base);
                    contained = !cec && !inside.empty() && *inside.begin() != "..";
                }
                const fs::path snap_dir = model_dir.parent_path(), repo_dir = snap_dir.parent_path(), hub = repo_dir.parent_path();
                if (contained && !repo.empty() && snap_dir.filename() == "snapshots" &&
                    repo_dir.filename().string().rfind("models--", 0) == 0) {
                    std::string cache = repo;
                    for (std::string::size_type at = cache.find('/'); at != std::string::npos; at = cache.find('/', at + 2))
                        cache.replace(at, 1, "--");
                    // review (cl-release): size alone is a weak identity (a re-quantised companion keeps its shapes), so the
                    // lock's OWN revision snapshot is taken on its size; a file in ANY OTHER snapshot (a pull by `main`) only
                    // when its sha256 equals the lock's - one candidate or several - and never when the lock has no sha256
                    const fs::path snaps = hub / ("models--" + cache) / "snapshots";
                    fs::path pick;
                    // review of #3566 (cl-220): the lock's revision is joined into a path, so it must be ONE path component
                    // (an HF revision is a commit sha or a ref name): a revision such as "../../x" would link a same-size
                    // file from outside the HF cache. A revision that is not one component takes the sha256-only path below.
                    const auto one_component = [](const std::string& r) {
                        return !r.empty() && r != "." && r != ".." && r.find_first_of(std::string("/\\\0", 3)) == std::string::npos;
                    };
                    if (const auto rv = lock_rev.find(oname);
                        rv != lock_rev.end() && one_component(rv->second) && sized_ok(snaps / rv->second / name))
                        pick = snaps / rv->second / name;
                    else if (const auto sh = lock_sha.find(origin); sh != lock_sha.end()) {
                        std::error_code dec;
                        for (fs::directory_iterator it(snaps, dec), end; !dec && it != end; it.increment(dec))
                            if (sized_ok(it->path() / name) && sha256_of_file((it->path() / name).string()) == sh->second) {
                                pick = it->path() / name;
                                break;
                            }
                    }
                    if (!pick.empty()) {
                        std::error_code lec;
                        const fs::file_status st = fs::symlink_status(f, lec);
                        if (!(fs::exists(st) && !fs::is_symlink(st))) {   // a real file in parameter/ is never replaced
                            fs::create_directories(f.parent_path(), lec);
                            fs::remove(f, lec);
                            fs::create_symlink(fs::canonical(pick, lec), f, lec);
                            if (!lec) { ++made; return; }
                        }
                    }
                }
                why += std::string(why.empty() ? "" : "; ") + origin +
                       (want != lock_size.end() ? " (" + std::to_string(want->second) + " B)" : std::string()) +
                       (present ? " has another size than the card's lock" : " is not linked at " + f.string()) +
                       companion_fix_hint(repo, fs::exists("/usr/local/bin/1bit-loom-companions", fec));
                if (refused) *refused = true;
            });
        }
    }
    return made;
}

// ---------------------------------------------------------------------------------------------------
// Readiness: loom-serve answers /healthz and /v1/models as soon as it listens, with the card still
// preparing; GET /v1/status names every registration and its state (registered, preparing, ready,
// retiring, failed, release_failed). A failed card leaves the server running, so serve has to read
// the failure there instead of waiting out its load timeout.

enum class LoomReady { kWaiting, kReady, kFailed };

inline LoomReady loom_ready(const std::string& status_body, const std::string& model_id, std::string& why) {
    json j;
    try {
        j = json::parse(status_body);
    } catch (const std::exception&) {
        return LoomReady::kWaiting;
    }
    if (!j.is_object() || !j.contains("data") || !j["data"].is_array()) return LoomReady::kWaiting;
    for (const json& m : j["data"]) {
        if (!m.is_object() || m.value("id", "") != model_id || !m.contains("loom") || !m["loom"].is_object()) continue;
        const json& l = m["loom"];
        const std::string state = l.value("registration", "");
        if (state == "ready") return LoomReady::kReady;
        if (state == "failed" || state == "release_failed") {
            why = "loom-serve: " + model_id + " " + state;
            if (l.contains("error") && l["error"].is_object() && l["error"].contains("message") && l["error"]["message"].is_string())
                why += ": " + l["error"]["message"].get<std::string>().substr(0, 400);
            return LoomReady::kFailed;
        }
    }
    return LoomReady::kWaiting;
}

// ---------------------------------------------------------------------------------------------------
// Requests. What loom-serve does with a field it does not interpret changed between releases:
// hrx-loom 0.1.0 answers 400 for any field outside a fixed set (model, messages, stream, stream_options,
// max_tokens, max_completion_tokens, temperature, top_p, top_k, seed, tools, tool_choice, store,
// enable_thinking, reasoning_effort, preserve_thinking, chat_template_kwargs, model_options,
// media_io_kwargs); hrx-loom 0.2.0 accepts every field and hands it to the model program, which
// ignores what it does not consume -- `stop`, the penalties and `response_format` included. Under
// 0.1.0 an unknown field is an error, under 0.2.0 it is silently without effect; serve handles both
// the same way. A client written for llama-server sends three kinds of extra field:
//   - llama-server's own serving hints, which have no meaning on another server: dropped;
//   - llama-server's spelling of a field loom-serve has (n_predict): renamed;
//   - an OpenAI sampling/output field loom-serve does not implement: dropped when it holds the value
//     that means "off" (a client that sends every field with its default), refused with a 400 that
//     names it otherwise -- serving `stop` or a penalty as if it applied (0.2.0 accepts it, and a card
//     whose program does not consume it ignores it) would be a wrong answer.

inline const std::vector<std::string>& loom_dropped_hints() {
    static const std::vector<std::string> k = {"cache_prompt", "id_slot", "timings_per_token", "return_progress",
                                               "speculative.n_max", "speculative.n_min", "speculative.p_min"};
    return k;
}

struct LoomRequest {
    bool ok = true;
    std::string error;                // why serve refused it (HTTP 400), when !ok
    std::vector<std::string> dropped; // the fields removed, for the request line
    bool stream = false;
    bool client_usage = false;        // the client asked for stream_options.include_usage itself
};

inline LoomRequest loom_request(json& body, const std::string& loom_model) {
    LoomRequest r;
    if (!body.is_object()) {
        r.ok = false;
        r.error = "request body is not a JSON object";
        return r;
    }
    for (const auto& k : loom_dropped_hints())
        if (body.contains(k)) { body.erase(k); r.dropped.push_back(k); }
    if (body.contains("n_predict")) {
        const json v = body["n_predict"];
        body.erase("n_predict");
        if (!body.contains("max_tokens") && !body.contains("max_completion_tokens") && v.is_number_integer() &&
            v.get<long long>() > 0)
            body["max_tokens"] = v;
        r.dropped.push_back("n_predict");
    }
    // llama-server reads a negative output limit as "until the context is full"; loom-serve takes 1..16384 or its
    // deployment default, which is the nearest meaning
    for (const char* k : {"max_tokens", "max_completion_tokens"})
        if (body.contains(k) && body[k].is_number() && body[k].get<double>() < 0) { body.erase(k); r.dropped.push_back(k); }
    // OpenAI fields loom-serve does not implement, with the value that means "not used"
    auto neutral = [](const std::string& k, const json& v) {
        if (v.is_null()) return true;
        if (k == "n") return v.is_number() && v.get<double>() == 1;
        if (k == "presence_penalty" || k == "frequency_penalty" || k == "min_p")
            return v.is_number() && v.get<double>() == 0;
        if (k == "repeat_penalty" || k == "typical_p") return v.is_number() && v.get<double>() == 1;
        if (k == "logprobs") return v.is_boolean() && !v.get<bool>();
        if (k == "stop") return (v.is_array() && v.empty()) || (v.is_string() && v.get<std::string>().empty());
        if (k == "response_format") return v.is_object() && v.value("type", "") == "text";
        if (k == "user" || k == "parallel_tool_calls") return true;   // client metadata / a hint with no effect here
        return false;
    };
    for (const char* k : {"n", "presence_penalty", "frequency_penalty", "repeat_penalty", "min_p", "typical_p", "logprobs",
                          "top_logprobs", "stop", "response_format", "logit_bias", "grammar", "json_schema", "user",
                          "parallel_tool_calls"}) {
        if (!body.contains(k)) continue;
        if (neutral(k, body[k])) {
            body.erase(k);
            r.dropped.push_back(k);
            continue;
        }
        r.ok = false;
        r.error = std::string("\"") + k + "\" is not supported on the Loom route (loom-serve does not implement it); "
                  "drop it, or serve this model with --no-loom (docs/loom-route.md)";
        return r;
    }
    // The reasoning budget is the llama.cpp route's sampler: loom-serve has none (hrx-loom 0.1.0 answers 400 for
    // an unknown field, 0.2.0 accepts and ignores it). A real budget (0 or N > 0) is refused by name; -1/null asks
    // for nothing and is dropped like the other neutral defaults.
    for (const char* k : {"reasoning_budget_tokens", "thinking_budget_tokens"}) {
        if (!body.contains(k)) continue;
        const json& v = body[k];
        if (v.is_null() || (v.is_number_integer() && v.get<long long>() < 0)) {
            body.erase(k);
            r.dropped.push_back(k);
            continue;
        }
        r.ok = false;
        r.error = std::string("\"") + k + "\" is not supported on the Loom route (loom-serve has no reasoning budget); "
                  "drop it, or serve this model with --no-loom (docs/loom-route.md)";
        return r;
    }
    if (body.contains("reasoning_budget_message")) {
        const json& v = body["reasoning_budget_message"];
        if (v.is_null() || (v.is_string() && v.get<std::string>().empty())) {
            body.erase("reasoning_budget_message");
            r.dropped.push_back("reasoning_budget_message");
        } else {
            r.ok = false;
            r.error = "\"reasoning_budget_message\" is not supported on the Loom route (loom-serve has no reasoning "
                      "budget); drop it, or serve this model with --no-loom (docs/loom-route.md)";
            return r;
        }
    }
    body["model"] = loom_model;
    r.stream = body.contains("stream") && body["stream"].is_boolean() && body["stream"].get<bool>();
    if (r.stream) {
        // usage arrives in a final chunk only when asked for; serve always asks, so the reply can carry it
        // (and the timings) the way llama-server's last chunk does
        r.client_usage = body.contains("stream_options") && body["stream_options"].is_object() &&
                         body["stream_options"].value("include_usage", false);
        if (!body.contains("stream_options") || !body["stream_options"].is_object()) body["stream_options"] = json::object();
        body["stream_options"]["include_usage"] = true;
    }
    return r;
}

// ---------------------------------------------------------------------------------------------------
// Replies. loom-serve reports no `timings`; Lemonade's telemetry reads prompt_n, predicted_n,
// prompt_ms, predicted_per_second and cache_n from it (streaming_proxy.cpp). serve fills the object
// from the reply's usage and from its own clock, and says so in `measured_by`: prompt_ms is the time
// from serve sending the request to the first generated text (it includes the HTTP hop), predicted_ms
// the time from there to the last chunk. A non-streamed reply has no first-token time, so it carries
// the counts only.

constexpr const char* kLoomMeasuredBy = "1bit serve: counts from loom-serve usage, times from serve's own clock";

inline json loom_timings(const json& usage, double first_ms, double end_ms) {
    json t = json::object();
    if (!usage.is_object()) return t;
    const long long prompt = usage.value("prompt_tokens", 0LL), completion = usage.value("completion_tokens", 0LL);
    long long cached = 0;
    if (usage.contains("prompt_tokens_details") && usage["prompt_tokens_details"].is_object())
        cached = usage["prompt_tokens_details"].value("cached_tokens", 0LL);
    t["prompt_n"] = prompt - cached;
    t["cache_n"] = cached;
    t["predicted_n"] = completion;
    if (first_ms >= 0 && end_ms >= first_ms) {
        t["prompt_ms"] = first_ms;
        t["predicted_ms"] = end_ms - first_ms;
        if (first_ms > 0) t["prompt_per_second"] = double(prompt - cached) * 1000.0 / first_ms;
        // the first token comes out of the prompt pass; the rest are decode steps
        if (completion > 1 && end_ms > first_ms) t["predicted_per_second"] = double(completion - 1) * 1000.0 / (end_ms - first_ms);
    }
    t["measured_by"] = kLoomMeasuredBy;
    return t;
}

// A non-streamed reply: the served id in `model`, the timings beside usage.
inline void loom_reply(json& out, const std::string& our_id) {
    if (!out.is_object()) return;
    if (out.contains("model")) out["model"] = our_id;
    if (out.contains("usage") && out["usage"].is_object() && !out.contains("timings"))
        out["timings"] = loom_timings(out["usage"], -1, -1);
}

// A streamed reply, as bytes in and bytes out. Each SSE event is rewritten: `model` becomes the served
// id; the chunk that carries finish_reason is held until the usage chunk serve asked for arrives, and
// leaves with usage and timings in it (llama-server's shape: one final chunk with both). A client that
// asked for include_usage itself gets the usage chunk as OpenAI sends it, with timings added. A reply
// that is not SSE (loom-serve answered an error as plain JSON) becomes one SSE error event and [DONE].
class LoomSse {
public:
    LoomSse(std::string our_id, bool client_usage, std::function<double()> now_ms)
        : id_(std::move(our_id)), client_usage_(client_usage), now_(std::move(now_ms)) {}

    std::string feed(const char* data, size_t n) {
        buf_.append(data, n);
        std::string out;
        if (!decided_) {
            const size_t first = buf_.find_first_not_of(" \t\r\n");
            if (first == std::string::npos) return out;
            raw_ = buf_[first] == '{';
            decided_ = true;
        }
        if (raw_) return out;   // a plain JSON body: kept whole for finish()
        for (size_t end; (end = event_end()) != std::string::npos;) {
            const size_t sep = buf_.compare(end, 4, "\r\n\r\n") == 0 ? 4 : 2;
            std::string ev = buf_.substr(0, end);
            buf_.erase(0, end + sep);
            out += event(ev);
        }
        return out;
    }

    std::string finish() {
        std::string out;
        if (raw_) {
            json err;
            try {
                err = json::parse(buf_);
            } catch (const std::exception&) {
                err = json{{"error", {{"message", buf_.substr(0, 400)}, {"type", "loom_output_error"}}}};
            }
            buf_.clear();
            return "data: " + err.dump() + "\n\ndata: [DONE]\n\n";
        }
        if (!buf_.empty()) { out += event(buf_); buf_.clear(); }
        if (held_) { out += emit(*held_); held_.reset(); }
        return out;
    }

    bool saw_done() const { return done_; }

private:
    size_t event_end() const {
        const size_t a = buf_.find("\n\n"), b = buf_.find("\r\n\r\n");
        return std::min(a, b);
    }
    static std::string emit(const json& j) { return "data: " + j.dump() + "\n\n"; }

    std::string event(const std::string& ev) {
        // the data lines of one event (usually one); other fields (event:, id:, comments) pass through
        std::string data, rest;
        size_t pos = 0;
        while (pos <= ev.size()) {
            size_t nl = ev.find('\n', pos);
            if (nl == std::string::npos) nl = ev.size();
            std::string line = ev.substr(pos, nl - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.rfind("data:", 0) == 0) {
                std::string v = line.substr(5);
                if (!v.empty() && v[0] == ' ') v.erase(0, 1);
                data += (data.empty() ? "" : "\n") + v;
            } else if (!line.empty()) {
                rest += line + "\n";
            }
            pos = nl + 1;
        }
        if (data.empty()) return rest.empty() ? "" : rest + "\n";
        if (data == "[DONE]") {
            done_ = true;
            std::string out;
            if (held_) { out += emit(*held_); held_.reset(); }
            return out + rest + "data: [DONE]\n\n";
        }
        json j;
        try {
            j = json::parse(data);
        } catch (const std::exception&) {
            return rest + "data: " + data + "\n\n";
        }
        if (!j.is_object()) return rest + "data: " + data + "\n\n";
        if (j.contains("model")) j["model"] = id_;
        const bool has_choices = j.contains("choices") && j["choices"].is_array() && !j["choices"].empty();
        if (has_choices && first_ms_ < 0) {
            const json& c = j["choices"][0];
            if (c.contains("delta") && c["delta"].is_object()) {
                const json& d = c["delta"];
                for (const char* k : {"content", "reasoning_content"})
                    if (d.contains(k) && d[k].is_string() && !d[k].get<std::string>().empty()) first_ms_ = now_();
                if (d.contains("tool_calls")) first_ms_ = now_();
            }
        }
        const bool usage_only = j.contains("usage") && j["usage"].is_object() && !has_choices;
        if (usage_only) {
            const json t = loom_timings(j["usage"], first_ms_, now_());
            if (client_usage_) {
                j["timings"] = t;
                std::string out;
                if (held_) { out += emit(*held_); held_.reset(); }
                return out + rest + emit(j);
            }
            if (held_) {
                json h = *held_;
                held_.reset();
                h["usage"] = j["usage"];
                h["timings"] = t;
                return rest + emit(h);
            }
            return rest;   // a usage chunk the client did not ask for, with no final chunk to carry it
        }
        if (has_choices && !client_usage_ && j["choices"][0].contains("finish_reason") &&
            !j["choices"][0]["finish_reason"].is_null()) {
            std::string out;
            if (held_) out += emit(*held_);
            held_ = j;
            return out + rest;
        }
        return rest + emit(j);
    }

    std::string id_;
    bool client_usage_;
    std::function<double()> now_;
    std::string buf_;
    bool decided_ = false, raw_ = false, done_ = false;
    double first_ms_ = -1;
    std::optional<json> held_;
};

// What the FIRST BYTES of an upstream reply say about its shape, decided without guessing. loom-serve answers a
// refused request as one small JSON object and a streamed answer as SSE, whose first line is `data:` (possibly after
// `event:`/`id:`/`:` lines). Deciding from a PARTIAL line is how a fragmented read turns a stream into a "refusal":
// `"da"` is a prefix of `data:` but matches none of the markers, so a two-way classifier has to pick one and gets it
// wrong -- and the cost is the exact bug the status pass exists to fix, since the answer is then handed to the client
// as an unreadable non-stream body (engine#3254 review). `NeedMore` is the third answer: the bytes are a prefix of a
// marker and the caller must wait for the rest of the line.
enum class StreamShape { Sse, NotSse, NeedMore };

inline bool loom_is_sse_marker_prefix(const std::string& piece) {
    for (const char* marker : {"data:", "event:", "id:", ":"})
        if (std::string(marker).compare(0, piece.size(), piece) == 0) return true;
    return false;
}

inline StreamShape loom_stream_shape(const std::string& bytes) {
    size_t pos = bytes.find_first_not_of(" \t\r\n");
    while (pos != std::string::npos) {
        const size_t eol = bytes.find('\n', pos);
        const bool complete = eol != std::string::npos;
        const std::string line = bytes.substr(pos, complete ? eol - pos : std::string::npos);
        if (line.rfind("data:", 0) == 0) return StreamShape::Sse;
        const bool other = line.rfind("event:", 0) == 0 || line.rfind("id:", 0) == 0 || line.rfind(":", 0) == 0;
        if (!complete) return other || loom_is_sse_marker_prefix(line) ? StreamShape::NeedMore : StreamShape::NotSse;
        if (!other) return StreamShape::NotSse;
        pos = bytes.find_first_not_of(" \t\r\n", eol);
    }
    // whitespace only so far: nothing has been said yet, so nothing can be decided
    return StreamShape::NeedMore;
}

// engine#3528: where serve looks when no flag and no environment says. A shell on the 1bit OS appliance has neither
// (10lemonade exports them for lemond only), so `1bit serve -m <model>` from a shell took the llama.cpp route for a
// model that has a Loom route. Pure: the caller passes what exists.
//   cards:  --loom-cards > ONEBIT_LOOM_CARDS > /data/loom-cards when it is a directory (the appliance's, assembled at
//           boot by 1bit-loom-cards) > $XDG_CACHE_HOME/1bit/loom-cards > $HOME/.cache/1bit/loom-cards > "".
//           /opt/1bit-package/loom-cards is NOT used: it is the read-only payload copy, without the parameter/ links.
//   server: --loom-serve > ONEBIT_LOOM_SERVE > <dir of this binary>/loom/loom-serve when it exists (the release
//           tarball and the distro packages: <prefix>/1bit and <prefix>/loom/loom-serve) > <dir of this
//           binary>/../loom/loom-serve when it exists (the payload's layout: /opt/1bit-package/1bit/1bit and
//           /opt/1bit-package/loom/loom-serve) > "loom-serve" (PATH). loom-fetch: ONEBIT_LOOM_FETCH > the one beside
//           that loom-serve > "loom-fetch" (PATH).
// engine#3743: GET /props on the Loom route. llama-server answers /props; loom-serve has no such route, so serve
// answers from the card it launched loom-serve with: the preset's execution block, whose draft_depth is the drafter
// depth loom-serve loads (it has no flag that overrides it; --preset picks the block). `speculative.n_max` mirrors
// llama-server's name for the same number, so a reader of either backend finds it in one place; draft_depth 0 or
// a preset with none reports "none". An unreadable card answers what it can, with `error` saying why. serve calls it
// once, when it launches loom-serve, so /props keeps describing the card as it was loaded even if the file changes.
inline json loom_props(const std::string& card, const std::string& preset, const std::string& loom_model,
                       const std::string& model_path) {
    json loom = {{"card", card}, {"preset", preset}, {"model", loom_model}};
    json out = {{"model_path", model_path}, {"backend", "loom-serve"}, {"loom", loom}};
    json exec;
    std::ifstream in(card, std::ios::binary);
    if (!in) {
        out["error"] = "cannot read " + card;
    } else {
        try {
            const json j = json::parse(in);
            const json* p = nullptr;
            if (j.contains("presets") && j["presets"].is_object() && j["presets"].contains(preset))
                p = &j["presets"][preset];
            if (p && p->is_object() && p->contains("execution") && (*p)["execution"].is_object())
                exec = (*p)["execution"];
            else
                out["error"] = card + " has no presets." + preset + ".execution";
        } catch (const std::exception& e) {
            out["error"] = card + " is not JSON: " + e.what();
        }
    }
    bool have = exec.is_object() && exec.contains("draft_depth") && exec["draft_depth"].is_number_integer();
    long long depth = have ? exec["draft_depth"].get<long long>() : 0;
    if (have && depth < 0) {  // not a depth loom-serve can run; report it as unknown in both fields, with why
        out["error"] = card + " presets." + preset + ".execution.draft_depth is negative (" + std::to_string(depth) + ")";
        have  = false;
        depth = 0;
    }
    out["loom"]["execution"] = exec.is_object() ? exec : json(nullptr);
    out["loom"]["draft_depth"] = have ? json(depth) : json(nullptr);
    out["speculative"] = depth > 0 ? json{{"type", "loom-draft"}, {"n_max", depth}}
                                   : json{{"type", "none"}, {"n_max", 0}};
    return out;
}

inline std::string default_cards_dir(const std::string& flag, const char* env, bool data_cards_is_dir, const char* xdg,
                                     const char* home) {
    if (!flag.empty()) return flag;
    if (env && *env) return env;
    if (data_cards_is_dir) return "/data/loom-cards";
    if (xdg && *xdg) return (std::filesystem::path(xdg) / "1bit" / "loom-cards").string();
    if (home && *home) return (std::filesystem::path(home) / ".cache" / "1bit" / "loom-cards").string();
    return "";
}
// engine#3746: hrx-system's AMDGPU device gives a compute-code publication 60 s by default, and a first (cold) publish
// that runs past it fails the device: the request answers 503 "image component is unavailable", or loom-serve exits.
// loom-serve 0.3.0 keeps no compile cache across starts, so every start publishes cold. The deadline is a device URI
// parameter, so the device every Loom route launches with carries 600 s unless its URI already names a deadline.
// Measured on strixhalo (box ticket tv3746b, cold, Qwen3.5-4B card, image request): HTTP 200 in 31 s at the default
// and 20 s at 600 s - the longer deadline costs nothing when the publish is fast, and keeps a slow one alive.
inline constexpr const char* kLoomCodePublicationTimeoutMs = "600000";
// engine#3746, second half: the deadline is a wait, and on a box with amdgpu.cwsr_enable=0 (the shipped default,
// KNOWN-ISSUES #315) the publish can wait forever. hrx-system's AMDGPU device opens four compute queues by default
// plus an independent cold queue that publishes code (its driver README, "Executable loading"). Once another process
// has run GPU work while loom-serve was up (a llama.cpp/HIP server, another route), loom-serve's next cold publish
// never retires, even after that process has exited: no kernel message, the device fails at the deadline, and every
// image request after it answers 503 "image component is unavailable" (the vision program is published on the first
// image, so vision is what hits it). With queue_count=1 the same sequence publishes. Measured on strixhalo
// (kernel 7.4.0-rc4-1bit, cwsr_enable=0, loom-serve 0.3.0 e2c41a72, Qwen3.5-4B Loom package, llama.cpp b1374 ROCm
// alongside): box ticket tv3746r C1 default 0/6 images, C2 queue_count=1 6/6, C3 llama.cpp loaded but idle 6/6;
// tv3746s single-stream decode 89.0-89.5 tok/s default vs 87.8-90.0 queue_count=1, 15k-token prefill 5.6-5.7 s both.
// So on a CWSR-off host every Loom route's device gets queue_count=1 unless its URI names its own queue_count.
inline constexpr const char* kLoomQueueCountCwsrOff = "1";
namespace detail {
// true when the URI's query has NAME=... as a whole parameter (not a parameter whose name merely ends in NAME)
inline bool device_uri_has_param(const std::string& uri, const std::string& name) {
    const auto q = uri.find('?');
    if (q == std::string::npos) return false;
    return ("&" + uri.substr(q + 1)).find("&" + name + "=") != std::string::npos;
}
// appends NAME=VALUE to the URI's query, starting the query or adding '&' as needed (a trailing ? or & is reused)
inline std::string device_uri_add_param(std::string uri, const std::string& kv) {
    const auto q = uri.find('?');
    if (q == std::string::npos) uri += '?';
    else if (uri.back() != '?' && uri.back() != '&') uri += '&';
    return uri + kv;
}
}  // namespace detail
// cwsr_enable: read_cwsr_enable() (app/hrx_cwsr.h): 1, 0, or -1 when unknown. Only an explicit 0 adds queue_count.
inline std::string loom_device_uri(const std::string& device, int cwsr_enable = -1) {
    std::string uri = device.empty() ? std::string("amdgpu://") : device;
    if (uri.rfind("amdgpu://", 0) != 0) return uri;  // another device kind: leave it exactly as the route wrote it
    if (!detail::device_uri_has_param(uri, "code_publication_timeout_ms"))  // else the route chose its own
        uri = detail::device_uri_add_param(uri, std::string("code_publication_timeout_ms=") + kLoomCodePublicationTimeoutMs);
    if (cwsr_enable == 0 && !detail::device_uri_has_param(uri, "queue_count"))
        uri = detail::device_uri_add_param(uri, std::string("queue_count=") + kLoomQueueCountCwsrOff);
    return uri;
}
inline std::string default_loom_serve_path(const std::string& flag, const char* env, const std::string& beside) {
    if (!flag.empty()) return flag;
    if (env && *env) return env;
    if (!beside.empty()) return beside;
    return "loom-serve";
}

// Whether `exe` (default_loom_serve_path's answer) can be started: a name with a '/' is used as given, a bare name is
// looked up on `path_env` the way execvp does (an empty entry is the current directory). A matched route whose
// loom-serve is not there used to be launched anyway: the child exited 127 and serve never came up, so serve asks
// this first and keeps the llama.cpp route. `why` names what was looked for.
inline bool loom_serve_runnable(const std::string& exe, const char* path_env, std::string& why) {
    auto runnable = [](const std::string& p) {
        struct stat st {};
        return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(p.c_str(), X_OK) == 0;
    };
    if (exe.find('/') != std::string::npos) {
        if (runnable(exe)) return true;
        why = exe + " is not an executable file";
        return false;
    }
    if (path_env) {
        const std::string path = path_env;
        for (size_t b = 0;;) {   // every entry, the last one included; ends at the entry with no ':' after it
            const size_t e = path.find(':', b);
            const std::string dir = path.substr(b, e == std::string::npos ? std::string::npos : e - b);
            if (runnable((dir.empty() ? std::string(".") : dir) + "/" + exe)) return true;
            if (e == std::string::npos) break;
            b = e + 1;
        }
    }
    // both places default_loom_serve looks beside the binary: the package's loom/ and the 1bit OS payload's ../loom/
    why = exe + " is not installed (not beside this binary as loom/" + exe + " or ../loom/" + exe +
          ", not on PATH; --loom-serve or ONEBIT_LOOM_SERVE names one)";
    return false;
}

// engine#3875: loom-serve does not see a client that hung up until the prefill chunk or graph it is running
// finishes, so an abandoned full-context prompt keeps the GPU slot for minutes (9 community cards, 6 of them default
// routes, did not cancel within 60 s). Serve closes its own upstream connection, then gives loom-serve this many
// seconds to show that its slot is free, by answering a one-token probe. Past that, serve kills the loom-serve child
// and starts it again. ONEBIT_LOOM_CANCEL_SECS sets the deadline; 0 turns the restart off. The value must be a plain
// number of seconds; anything else keeps the default.
inline constexpr double kLoomCancelSecsDefault = 10.0;
inline double loom_cancel_secs(const char* env) {
    if (!env || !*env) return kLoomCancelSecsDefault;
    char* end = nullptr;
    const double v = std::strtod(env, &end);
    if (end == env || *end != '\0' || !(v >= 0.0) || v > 3600.0) return kLoomCancelSecsDefault;
    return v;
}
// The probe: the smallest request loom-serve answers (its strict field set; one token), for the card's model.
inline nlohmann::json loom_cancel_probe(const std::string& loom_model) {
    return {{"model", loom_model}, {"messages", nlohmann::json::array({{{"role", "user"}, {"content", "hi"}}})},
            {"max_tokens", 1}, {"stream", false}};
}

// Review of #3895: serve restarts loom-serve only when loom-serve can be shown to still be on the given-up request X.
// loom-serve (0.3.0) lists what it holds: GET /v1/requests with header X-Loom-Model answers
//   {"object":"list", ..., "data":[{"id":7,"phase":"queued"|"active"|..., "age_seconds":12.3, ...}], "next_offset":null}
// in arrival order. Serve cannot see loom-serve's ids, so X is found by its arrival: serve knows when X (and every other
// request it sent, the probes included) started, and loom-serve stamps a request when its body has arrived, a few ms
// later. Ages are seconds before the moment the page was read, on each side's own clock.
enum class LoomHold {
    kUnknown,   // cannot tell (no inventory, an unreadable page, a second page, or two requests that fit X): do not kill
    kGone,      // loom-serve no longer holds X: it moved on, do not kill
    kWait,      // X is queued, or another request is being served beside it: do not kill now, look again later
    kOnIt,      // X is the one request loom-serve is serving: the restart frees the slot
};
struct LoomHoldVerdict {
    LoomHold hold = LoomHold::kUnknown;
    std::string why;
};
inline constexpr double kLoomArrivalEarlySecs = 0.2;   // loom-serve's stamp may read this much before serve's start
inline constexpr double kLoomArrivalLateSecs = 1.0;    // ... or this much after it (body upload)
inline LoomHoldVerdict loom_hold(const nlohmann::json& page, double x_age, const std::vector<double>& other_ages) {
    LoomHoldVerdict v;
    if (!page.is_object() || !page.contains("data") || !page["data"].is_array()) {
        v.why = "loom-serve's /v1/requests page is not a request list";
        return v;
    }
    const bool more = page.contains("next_offset") && !page["next_offset"].is_null();
    const nlohmann::json* x = nullptr;
    double best = 1e18;
    for (const auto& e : page["data"]) {
        if (!e.is_object() || !e.contains("age_seconds") || !e["age_seconds"].is_number()) continue;
        const double a = e["age_seconds"].get<double>();
        // later arrival = smaller age: X's entry has an age in [x_age - late, x_age + early]
        if (a < x_age - kLoomArrivalLateSecs || a > x_age + kLoomArrivalEarlySecs) continue;
        const double d = std::abs(a - x_age);
        if (d < best) { best = d; x = &e; }
    }
    if (!x) {
        if (more) { v.why = "loom-serve holds more requests than one page lists"; return v; }
        v.hold = LoomHold::kGone;
        v.why = "loom-serve no longer holds it";
        return v;
    }
    const double xa = (*x)["age_seconds"].get<double>();
    for (const double o : other_ages)
        if (std::abs(xa - o) <= best) {
            v.why = "another request serve sent arrived as close to it; which one loom-serve is on is not knowable";
            return v;
        }
    const std::string phase = x->contains("phase") && (*x)["phase"].is_string() ? (*x)["phase"].get<std::string>() : "";
    if (phase.empty()) { v.why = "loom-serve's entry for it has no phase"; return v; }
    if (phase == "queued") {
        v.hold = LoomHold::kWait;
        v.why = "it is still queued in loom-serve behind other work";
        return v;
    }
    int others_active = 0;
    for (const auto& e : page["data"])
        if (&e != x && e.is_object() && e.contains("phase") && e["phase"].is_string() && e["phase"] != "queued") ++others_active;
    if (others_active > 0 || more) {
        v.hold = LoomHold::kWait;
        v.why = more ? "loom-serve holds more requests than one page lists"
                     : std::to_string(others_active) + " other request(s) are being served beside it";
        return v;
    }
    v.hold = LoomHold::kOnIt;
    v.why = "loom-serve is serving it (phase " + phase + ") and nothing else";
    return v;
}


// ---------------------------------------------------------------------------------------------------
// The one binary's route order (owner 12-12, briefs/ONE-BINARY-WHOLE-BOX.md; P1 "Loom first").
//
// One binary serves every model on the box: it picks the first route in the priority order that this box can
// actually run. The order is the owner's -- Loom, then HIP kernels through HRX, then Vulkan/llama.cpp, then
// the CPU -- and `--route-order` restates it so a lane can measure one route against another without a
// second binary. Availability is a fact of the box (a card installed, a build with the HRX server, a
// ggml-vulkan module), never an assumption of the order: a route the box cannot run is skipped with the
// reason on the same line that names the winner, which is what makes a fallback auditable.
//
// Pure by construction (order spec + facts in, decision out) so tests/loom_route_test.cpp pins the order and
// the skip reasons without a GPU.

enum class RouteKind { Loom, Hip, Vulkan, Cuda, Metal, Cpu };

inline const char* route_kind_name(RouteKind k) {
    switch (k) {
        case RouteKind::Loom:   return "loom";
        case RouteKind::Hip:    return "hip";
        case RouteKind::Vulkan: return "vulkan";
        case RouteKind::Cuda:   return "cuda";
        case RouteKind::Metal:  return "metal";
        case RouteKind::Cpu:    return "cpu";
    }
    return "?";
}

// The device name `1bit serve` launches a model on once pick_route() chose the route (app/serve.cpp
// route_device). It is the thing the route decision MEANS, so it lives beside route_kind_name and is
// unit-tested there: a route that prints `-> cuda` and then launches the CPU is the bug the ledger of
// engine#3883 found (`route_device()` had no Cuda case, so --route-order cuda,cpu printed `-> cuda` and
// ran `dev = "cpu"`).
//   Hip    -> "hrx"     our HRX child
//   Vulkan -> "vulkan"  the fork's in-process llama-serve surface (its module beside the binary)
//   Cuda   -> "cuda"    the same in-process surface for ggml-cuda (P4, engine#3883)
//   Cpu    -> "cpu"
//   Metal  -> "metal"   the same in-process llama-serve surface for ggml-metal on macOS (P5, engine#3883)
//   Loom   -> ""        the Loom route is its own backend, not a llama device
inline const char* route_device_name(RouteKind k) {
    switch (k) {
        case RouteKind::Hip:    return "hrx";
        case RouteKind::Vulkan: return "vulkan";
        case RouteKind::Cuda:   return "cuda";
        case RouteKind::Cpu:    return "cpu";
        case RouteKind::Metal:  return "metal";
        case RouteKind::Loom:   return "";
    }
    return "";
}

// What every build tries when --route-order is not given. Vulkan and CUDA are in the order although no build can
// run either yet (hrx.cmake forces GGML_VULKAN=OFF, P3, and no shipped build enables GGML_CUDA, P4): leaving a slot
// out would let a future module arrive unranked, and pick_route skips it with a reason today instead of silently
// pretending the order was shorter. CUDA sits after Vulkan and before Metal, the order the one-binary plan names
// (engine#3883 route 4).
inline const std::vector<RouteKind>& default_route_order() {
    static const std::vector<RouteKind> order = {RouteKind::Loom, RouteKind::Hip, RouteKind::Vulkan,
                                                RouteKind::Cuda, RouteKind::Metal, RouteKind::Cpu};
    return order;
}

inline bool route_kind_from_name(const std::string& name, RouteKind& out) {
    for (RouteKind k : default_route_order()) {
        if (name == route_kind_name(k)) { out = k; return true; }
    }
    return false;
}

// `--route-order loom,hip,vulkan,cpu` (whitespace around commas allowed; empty or "auto" = the default order).
// A repeated route, an unknown name, or a list without `cpu` is an error: CPU is the route that cannot fail,
// so an order that can exhaust itself is not an order, and a duplicate is a spec that cannot be read as intent.
inline bool parse_route_order(const std::string& spec, std::vector<RouteKind>& out, std::string& err) {
    out.clear();
    err.clear();
    std::string trimmed;
    for (char c : spec) if (!std::isspace(static_cast<unsigned char>(c))) trimmed += c;
    if (trimmed.empty() || trimmed == "auto") { out = default_route_order(); return true; }
    size_t pos = 0;
    while (pos <= trimmed.size()) {
        const size_t comma = trimmed.find(',', pos);
        const std::string one = trimmed.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        RouteKind k;
        if (one.empty()) { err = "--route-order: empty route in '" + spec + "'"; return false; }
        if (!route_kind_from_name(one, k)) { err = "--route-order: unknown route '" + one + "' (loom, hip, vulkan, cuda, metal, cpu)"; return false; }
        for (RouteKind seen : out) {
            if (seen == k) { err = "--route-order: '" + one + "' appears twice"; return false; }
        }
        out.push_back(k);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    bool has_cpu = false;
    for (RouteKind k : out) has_cpu = has_cpu || k == RouteKind::Cpu;
    if (!has_cpu) { err = "--route-order: the order ends without cpu, and cpu is the route that cannot fail"; return false; }
    return true;
}

// Did the operator NAME this route in --route-order? Only an explicit list does: an empty, whitespace-only or "auto"
// spec is the built-in order (parse_route_order above), which carries every route -- reading "it is in the parsed
// order" as "named" would let `--route-order " "` or `auto` earn every unearned route (review on #4993).
inline bool route_order_names(const std::string& spec, RouteKind k) {
    std::string trimmed;
    for (char c : spec) if (!std::isspace(static_cast<unsigned char>(c))) trimmed += c;
    if (trimmed.empty() || trimmed == "auto") return false;
    std::vector<RouteKind> order;
    std::string err;
    if (!parse_route_order(spec, order, err)) return false;
    for (RouteKind seen : order) if (seen == k) return true;
    return false;
}

// What this box can run, measured by the caller before the order is applied.
struct RouteFacts {
    bool loom   = false;  // a usable Loom route matches the model (its card is installed or fetchable)
    bool hip    = false;  // HRX server available and, for a colocated module, an HRX device registered
    bool vulkan_module = false;  // the module FILE is beside the binary (it may still map to nothing)
    bool vulkan = false;         // that module registered a Vulkan DEVICE, so the route CAN run (P3)
    // P4 (engine#3883): the same two facts for ggml-cuda. `cuda_module` is the file, `cuda` is a DEVICE it
    // registered. No shipped build sets either today; the slot exists so the route is ranked, and so a box that
    // does have an NVIDIA device reports "the route is not earned" rather than "no CUDA in this build".
    bool cuda_module = false;
    bool cuda = false;
    // P5 (engine#3883): the same two facts for ggml-metal. `metal_module` is the file beside the binary
    // (libggml-metal.dylib on Apple, libggml-metal.so elsewhere), `metal` is a DEVICE it registered --
    // measured in app/serve.cpp since #4472's review (the key was emitted, the value never written, so
    // `available.metal` answered false on every run). Nothing in a Linux build has the module: the fact
    // stays false there and the skip line says why the route is not used.
    bool metal_module = false;
    bool metal  = false;
    // Owner ruling 12-15 10:00, RFC #213: explicit selection of Vulkan is allowed again. The DEFAULT order still
    // sends no traffic to it until its measured tok/s + same-top-1 row lands -- "each route is earned" -- so being
    // runnable is not the same as being ranked. The caller sets this when the operator named vulkan explicitly.
    bool vulkan_earned = false;
    // The same "runnable is not ranked" rule for CUDA: explicit `--device cuda` is allowed when a device is
    // registered, while the default order sends nothing to it until a measured tok/s + same-top-1 row lands.
    bool cuda_earned = false;
    // ... and for Metal (P5): explicit `--device metal` (or naming metal in an explicit --route-order) selects it
    // when a device registered; for DEFAULT traffic it is earned per device family by a measured >= 95 % same-top-1
    // row (metal_earned_for_device below, docs/loom-route.md "Metal").
    bool metal_earned = false;
    bool cpu    = true;   // the fork's CPU path is always there
};

// engine#4980 (sliger, 12-29): the measured row that earns the Vulkan route for DEFAULT traffic, per device family.
// "Each route is earned" (owner ruling 12-15, RFC #213): runnable is not ranked until a tok/s + same-top-1 row lands,
// and that row exists for one family only so far -- an Intel Arc GPU on Mesa's ANV driver:
//   Arc B580 12 GB, Mesa 26.2.4, llama-bench -p 512 -n 128: Qwen3-8B Q4_K_M tg128 67.0 tok/s (OpenVINO GPU 39.4,
//   CPU 6.3), pp512 2169.6; same top-1 vs the CPU reference 96.40 % (KLD 0.0049), Qwen3-0.6B Q8_0 97.65 %.
// The match is the device's own description ("Intel(R) Arc(tm) B580 Graphics (BMG G21)"), so another vendor's
// Vulkan device -- the Radeon on an AMD box, whose GPU route is Loom/HRX -- stays unearned exactly as before. Intel
// iGPUs that Mesa also names "Arc" (Core Ultra) are in the family but were not on the measuring box.
//
// engine#3883 Windows: a row earns a route on the PLATFORM it was measured on, because the driver is part of what was
// measured -- the Arc rows are Linux with Mesa's ANV, and the same card on Windows runs Intel's own Vulkan driver. No
// Windows row has landed yet, so on Windows an Arc is runnable (explicit --device vulkan) but not ranked, and `auto`
// keeps the CPU. The Windows row (docs/loom-route.md "Windows") enables it there by changing this function only.
enum class Platform { Linux, MacOS, Windows, Other };
constexpr Platform host_platform() {
#if defined(_WIN32)
    return Platform::Windows;
#elif defined(__APPLE__)
    return Platform::MacOS;
#elif defined(__linux__)
    return Platform::Linux;
#else
    return Platform::Other;
#endif
}
inline bool vulkan_earned_for_device(const std::string& description, Platform platform = host_platform()) {
    if (platform == Platform::Windows) return false;   // no Windows row yet (engine#3883 Windows step 3)
    return description.find("Intel(R) Arc") != std::string::npos;
}

// engine#3883 P5 (12-29): the measured row that earns the Metal route for DEFAULT traffic. The same file as the Intel
// Arc row above, on an Apple M4 (macOS 27.3.1, ggml-metal from fork 16f800115), llama-perplexity 16 x 512 vs the CPU
// reference: Qwen3-8B Q4_K_M same top-1 95.44 % (KLD 0.0079), Qwen3-0.6B Q8_0 97.53 %; llama-bench tg128 on the 8B
// Metal vs CPU in docs/loom-route.md. ggml-metal names its device by the GPU ("Apple M4"), so the match is Apple's
// M-series family; only the M4 was on the measuring box.
inline bool metal_earned_for_device(const std::string& description) {
    return description.find("Apple M") != std::string::npos;
}

// engine#3883 P4 (12-29): the measured row that earns the CUDA route for DEFAULT traffic. The same Qwen3-8B Q4_K_M file
// and docs text as the Intel Arc and Apple M rows, on an NVIDIA RTX PRO 6000 Blackwell (sm_120, CUDA 13.2, ggml-cuda
// from fork 16f800115), llama-perplexity 16 x 512 vs the CPU reference: same top-1 95.96 +/- 0.31 % (KLD 0.0045, PPL
// ratio 0.9952), Qwen3-1.7B Q8_0 97.43 %; llama-bench tg128 232.3 tok/s vs 50.9 on the CPU (#3883 comment 8190805598).
// ggml-cuda names its device by the CUDA device name ("NVIDIA RTX PRO 6000 Blackwell Server Edition"), so the match
// is NVIDIA's family; only the Blackwell card was on the measuring box.
inline bool cuda_earned_for_device(const std::string& description, Platform platform = host_platform()) {
    if (platform == Platform::Windows) return false;   // the CUDA row is Linux; no Windows row yet (engine#3883 step 3)
    return description.find("NVIDIA") != std::string::npos;
}

inline bool route_available(RouteKind k, const RouteFacts& f) {
    switch (k) {
        case RouteKind::Loom:   return f.loom;
        case RouteKind::Hip:    return f.hip;
        case RouteKind::Vulkan: return f.vulkan && f.vulkan_earned;
        case RouteKind::Cuda:   return f.cuda && f.cuda_earned;
        case RouteKind::Metal:  return f.metal && f.metal_earned;
        case RouteKind::Cpu:    return f.cpu;
    }
    return false;
}

// The reason a route is not the one in use, in the words the operator needs to see: what the box lacks.
inline std::string route_unavailable_why(RouteKind k, const RouteFacts& f) {
    switch (k) {
        case RouteKind::Loom:   return f.loom   ? "" : "no usable Loom route matches this model";
        case RouteKind::Hip:    return f.hip    ? "" : "no HRX server or registered HRX device (ONEBIT_HRX, P2)";
        case RouteKind::Vulkan:
            if (!f.vulkan && !f.vulkan_module)
                return "no ggml-vulkan module beside the binary (build with -DONEBIT_LLAMA_VULKAN_DL=ON, P3)";
            if (!f.vulkan)
                // #4375 review: one bool made the route line say "no module" while the refusal right above it said
                // "there but did not load" -- the same wrong-reason failure #4369 fixed for HRX.
                return "the ggml-vulkan module is beside the binary but registered no device (truncated copy, or no "
                       "Vulkan ICD)";
            return f.vulkan_earned ? ""
                                   : "the Vulkan route is not earned for default traffic on this device (the measured "
                                     "row covers Intel Arc only, engine#4980; name it explicitly with --device vulkan "
                                     "to select it)";
        case RouteKind::Cuda:
            if (!f.cuda && !f.cuda_module)
                return "no ggml-cuda module beside the binary (build with -DONEBIT_LLAMA_CUDA_DL=ON, P4)";
            if (!f.cuda)
                return "the ggml-cuda module is beside the binary but registered no device (no NVIDIA driver, or a "
                       "truncated copy)";
            return f.cuda_earned ? ""
                                 : "the CUDA route is not earned for default traffic on this device (the measured "
                                   "row covers NVIDIA only, engine#3883; name it explicitly with --device cuda to "
                                   "select it)";
        case RouteKind::Metal:
            // #4497 review: the module-vs-device split the other two routes have -- with facts.metal now a
            // real measurement, "there but registered no device" is a different problem from "no module".
            if (!f.metal && !f.metal_module)
                return "no Metal backend on this box (macOS builds only; P5, OFF by default)";
            if (!f.metal)
                return "the ggml-metal module is beside the binary but registered no device (truncated copy, or "
                       "no Metal device on this box)";
            return f.metal_earned ? ""
                                  : "the Metal route is not earned for default traffic on this device (the measured "
                                    "row covers Apple M-series only, engine#3883; name it explicitly with --device "
                                    "metal or --route-order metal,cpu to select it)";
        case RouteKind::Cpu:    return "";
    }
    return "";
}

// The availability object both route bodies publish. Built in one place so a new route kind cannot be added to
// one shape and forgotten in the other (review, #4365).
inline json available_json(const RouteFacts& facts) {
    // vulkan_earned is reported next to vulkan rather than folded into it (owner ruling 12-15, RFC #213): a module
    // beside the binary means the route CAN run, `earned` means this invocation ranked it. One boolean for both would
    // let a client read "runnable" as "ranked for traffic", the distinction the default order exists to keep.
    // Every route the ORDER can carry has a key here (route-order review on #4414): a slot that appears in
    // `order` and in the skip line but not in this map reads to a consumer as unknown rather than false, which is
    // a different answer from the one the picker just gave.
    return json{{"loom", facts.loom},
                {"hip", facts.hip},
                {"vulkan", facts.vulkan},
                {"metal", facts.metal},
                {"metal_earned", facts.metal_earned},
                {"vulkan_earned", facts.vulkan_earned},
                {"cuda", facts.cuda},
                {"cuda_earned", facts.cuda_earned},
                {"cpu", facts.cpu}};
}

struct RouteDecision {
    RouteKind kind = RouteKind::Cpu;
    std::string why;   // the winner, then every route skipped before it and why -- one line, no omissions
    // The same facts as data, for a client that should not have to parse a sentence (GET /v1/route).
    std::vector<std::pair<RouteKind, std::string>> skipped;
};

inline RouteDecision pick_route(const std::vector<RouteKind>& order, const RouteFacts& facts) {
    RouteDecision d;
    std::string skipped;
    for (RouteKind k : order) {
        if (route_available(k, facts)) {
            d.kind = k;
            d.why  = std::string(route_kind_name(k)) + (skipped.empty() ? "" : " (skipped " + skipped + ")");
            return d;
        }
        const std::string why = route_unavailable_why(k, facts);
        d.skipped.emplace_back(k, why);
        skipped += (skipped.empty() ? "" : ", ") + std::string(route_kind_name(k)) + ": " + why;
    }
    // parse_route_order guarantees a cpu route, and cpu is always available, so this is unreachable for an order
    // this header produced. A caller that built one by hand still gets the route that cannot fail, not an empty
    // optional: "no route at all" is never a true statement about a box that can run the CPU.
    d.kind = RouteKind::Cpu;
    d.why  = std::string("cpu (skipped ") + skipped + ")";
    return d;
}

// GET /v1/route (owner 12-12, P1): which route serves this model, as data. The same facts the start-up line
// prints, for a client that should not have to read stderr: the winner, the order asked for, every route skipped
// before the winner with the reason, and whether the order was the built-in one or --route-order's.
inline json route_decision_json(const std::vector<RouteKind>& order, const RouteFacts& facts, const RouteDecision& d,
                                const std::string& requested) {
    json out;
    out["kind"]         = route_kind_name(d.kind);
    out["why"]          = d.why;
    out["order"]        = json::array();
    out["requested"]    = requested.empty() ? std::string("default") : requested;
    for (RouteKind k : order) out["order"].push_back(route_kind_name(k));
    out["skipped"] = json::array();
    for (const auto& [k, why] : d.skipped) out["skipped"].push_back({{"kind", route_kind_name(k)}, {"why", why}});
    out["available"] = available_json(facts);
    return out;
}

// GET /v1/route when --route-order was NOT given (review, #4365): serve then chose a device without ranking it
// (--device/--laya), so the endpoint must not name an order or a winner. One shape always -- kind is string|null,
// order and skipped are arrays, available is an object or null -- so a client parses it once. `available` is
// answered only when the caller actually computed the facts; otherwise it is null rather than four guesses.
inline json route_unranked_json(const RouteFacts* facts) {
    json out;
    out["requested"] = "default";
    out["kind"]      = nullptr;         // no route was ranked, so there is no winner to name
    out["order"]     = json::array();   // nothing was walked
    out["skipped"]   = json::array();
    if (facts == nullptr) {
        out["available"] = nullptr;
    } else {
        out["available"] = available_json(*facts);
    }
    out["note"] = "no --route-order was given: serve chose a device without ranking it (--device/--laya); the "
                  "ranked decision exists only when --route-order is passed";
    return out;
}



}  // namespace onebit::loom
