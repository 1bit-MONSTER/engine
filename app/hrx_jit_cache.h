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

// engine#3911: an HRX backend can stop publishing compute code, and the cache it reused is the difference.
//
// On the v2026.50 hardware run an HRX backend printed, during its warm-up request and NOT before /health:
//
//   code_queue.c:350: DEADLINE_EXCEEDED; [wait for compute code publication]
//   code_queue.c:371: DEADLINE_EXCEEDED; [compute code publisher is closed]
//
// after which its code queue was closed, every request answered 500, and the same starts passed 5/5 with the
// HRX JIT cache moved aside. The backend stays READY throughout, so a guard that only runs when a backend fails
// to come up never sees this: the lines can arrive at any time, including long after `ready`.
//
// What the engine can own here: notice the lines whenever they appear, move the cache's own entries out of the
// way (kept as evidence, never deleted, never touching a file or directory that is not the cache's), and restart
// that backend once with a cold cache. The publication stall itself lives in hrx-system (engine#3916).

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace onebit::jit_cache {

// The fork writes `<32 lowercase hex>.bin` for an entry and `<32 lowercase hex>.tmp.<n>` while writing one
// (third_party/llama.cpp ggml/src/ggml-hrx/runtime/loom-jit-disk-cache.cpp). Nothing else in that directory is
// ours, so nothing else is ever moved.
inline bool cache_entry_name(const std::string& name) {
    if (name.size() < 36) return false;
    for (size_t i = 0; i < 32; ++i) {
        const char c = name[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    if (name.compare(32, 4, ".bin") == 0) return name.size() == 36;
    if (name.compare(32, 5, ".tmp.") == 0) return name.size() > 37;
    return false;
}

// True when a backend line is HRX failing to publish compute code.
inline bool publication_failure_line(const std::string& line) {
    return line.find("wait for compute code publication") != std::string::npos ||
           line.find("compute code publisher is closed") != std::string::npos;
}

// The cache the backend actually used: GGML_HRX_JIT_CACHE_DIR, else $HOME/.cache/1bit/hrx-jit (the fork's own
// default), else empty. Resolved the same way as loom-jit-disk-cache.cpp.
inline std::string cache_dir() {
    // a trailing slash (or several) would put `<dir>.poisoned-<ts>` INSIDE the cache instead of beside it
    auto trimmed = [](std::string v) {
        while (v.size() > 1 && (v.back() == '/' || v.back() == '\\')) v.pop_back();
        return v;
    };
    if (const char* d = std::getenv("GGML_HRX_JIT_CACHE_DIR"); d != nullptr && d[0] != '\0') return trimmed(d);
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0')
        return trimmed((std::filesystem::path(home) / ".cache" / "1bit" / "hrx-jit").string());
    return std::string();
}

// GGML_HRX_JIT_CACHE=0/off: the cache was never read or written, so moving it would claim a cause that cannot be
// the real one.
inline bool disabled() {
    const char* v = std::getenv("GGML_HRX_JIT_CACHE");
    return v != nullptr && (std::string(v) == "0" || std::string(v) == "off");
}

struct Quarantine {
    std::string dir;      // the new directory holding the moved entries, "" when nothing was moved
    size_t      moved = 0;
    size_t        pruned = 0;
};

// Moves the cache's own entries out of `dir` into `<dir>.poisoned-<unix-seconds>/` and keeps at most `keep`
// quarantine directories (older ones are removed, newest kept as evidence). The directory itself is left in
// place: GGML_HRX_JIT_CACHE_DIR is a user's choice and may be $HOME. Returns moved == 0 when there was nothing
// of ours to move.
inline Quarantine quarantine(const std::string& dir, size_t keep = 3) {
    Quarantine q;
    if (dir.empty()) return q;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec) || ec) return q;

    std::vector<std::filesystem::path> entries;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) return q;
        if (e.is_regular_file(ec) && cache_entry_name(e.path().filename().string())) entries.push_back(e.path());
    }
    if (entries.empty()) return q;

    const auto now = std::chrono::system_clock::now();
    const long long secs = std::chrono::duration_cast<std::chrono::seconds>(now.time_since_epoch()).count();
    for (int i = 0; i < 100 && q.dir.empty(); ++i) {
        std::filesystem::path to = dir + ".poisoned-" + std::to_string(secs) + (i == 0 ? "" : "-" + std::to_string(i));
        std::error_code rec;
        if (!std::filesystem::create_directory(to, rec) || rec) continue;
        for (const auto& p : entries) {
            std::error_code mv;
            std::filesystem::rename(p, to / p.filename(), mv);
            if (!mv) ++q.moved;
            else std::fprintf(stderr, "1bit serve: could not move %s out of the HRX JIT cache: %s\n",
                              p.c_str(), mv.message().c_str());
        }
        if (q.moved > 0) q.dir = to.string();
        else std::filesystem::remove(to, rec);
    }
    if (q.moved == 0) return q;

    // keep the newest `keep` quarantine directories, drop the rest
    std::vector<std::filesystem::path> all;
    for (const auto& e : std::filesystem::directory_iterator(std::filesystem::path(dir).parent_path(), ec)) {
        const std::string n = e.path().filename().string();
        if (e.is_directory(ec) && n.rfind(std::filesystem::path(dir).filename().string() + ".poisoned-", 0) == 0)
            all.push_back(e.path());
    }
    // newest by mtime: a directory's name carries a timestamp, but a name sort is not a time sort
    std::error_code tec;
    std::sort(all.begin(), all.end(), [&tec](const std::filesystem::path& a, const std::filesystem::path& b) {
        std::error_code e1, e2;
        const auto ta = std::filesystem::last_write_time(a, e1);
        const auto tb = std::filesystem::last_write_time(b, e2);
        if (e1 || e2) return a < b;
        return ta < tb;
    });
    while (all.size() > keep) {
        std::error_code rec;
        std::filesystem::remove_all(all.front(), rec);
        if (!rec) ++q.pruned;
        all.erase(all.begin());
    }
    return q;
}

// The line serve prints when it moves entries and retries. Names the backend, the cause, what moved and what
// happens next, because a silent retry hides a release-blocking condition from whoever reads the log.
inline std::string message(size_t backend, const std::string& dir, const Quarantine& q, const std::string& why) {
    std::string s = "backend " + std::to_string(backend) + " could not publish compute code: the HRX code queue "
                    "was closed (engine#3911): " +
                    (why.empty() ? std::string("its log carried the code_queue line") : why.substr(0, 160)) + "\n" +
                    "1bit serve:   moved " + std::to_string(q.moved) + " entr" + (q.moved == 1 ? "y" : "ies") +
                    " from " + dir + " to " + q.dir + ", restarting that backend on a cold cache";
    if (q.pruned > 0) s += "\n1bit serve:   removed " + std::to_string(q.pruned) + " older quarantine director" +
                            (q.pruned == 1 ? "y" : "ies") + " (engine#3911 keeps the newest 3)";
    return s;
}

// Printed when the guard found the publication failure but had nothing to move: the user gets a reason instead
// of only "did not become ready" (or a ready backend that answers 500).
inline std::string no_quarantine_message(size_t backend, const std::string& dir) {
    return "backend " + std::to_string(backend) + " could not publish compute code: the HRX code queue was closed "
           "(engine#3911). Its HRX JIT cache (" +
           (dir.empty() ? std::string("no cache directory: HOME unset?") : dir) +
           ") holds no cache entry to move, so nothing is quarantined - restarting the backend anyway, because a "
           "closed code queue stays closed until the process is replaced";
}

// Printed when the one cold retry also fails, so the final word still points at #3911.
inline std::string retry_failed_message(size_t backend) {
    return "the cold retry of backend " + std::to_string(backend) +
           " also failed (engine#3911): the HRX JIT cache was not the only cause; see engine#3916";
}

}  // namespace onebit::jit_cache
