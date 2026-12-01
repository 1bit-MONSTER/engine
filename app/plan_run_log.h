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

// app/plan_run_log.h — a plan run's state, one JSON object per line, appended and never rewritten
// (docs/zaya-plan.md, "Running a plan"). The record shape follows RouteDecision (app/route_log.h): flat,
// the keys that exist are the ones that were measured, and nothing is estimated.
//
// Two jobs, and the second is why the file exists rather than a map in memory:
//   - a reader can see what a run did, subtask by subtask, without the engine's help;
//   - (run_id, subtask_id) is the idempotency key. A subtask's last `end` event that PASSED is not run
//     again, so resuming a run cannot re-apply a patch that already applied. That is the destructive
//     case: `git apply` of the same patch twice is a failure at best.
//
// One line is one write(2) to an O_APPEND descriptor, so two processes appending a run each produce
// whole lines rather than an interleaved one.
#pragma once

#include <nlohmann/json.hpp>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace onebit::pm {

// What one line says: a subtask started, or a subtask ended with its verdict. The engine writes both,
// so a run that dies mid-subtask is visible as a `start` with no `end`.
struct PlanEvent {
    std::string run;          // the run id (the client's, or one the engine made)
    std::string sub;          // the subtask id (s1..s8)
    std::string phase;        // "start" | "end"
    std::string kind;         // the roster class that ran it
    std::string model;        // the model the delegate named, the executor's argv[0], or "" for spawn
    std::string deliverable;  // where the subtask's output went ("" when it left none)
    std::string check;        // the acceptance check's kind
    std::string detail;       // what the check ran ("git apply --check build/rename.patch")
    std::string diagnostic;   // why it failed, for a repair step: the exit, the parser's message
    int exit = 0;             // process exit (-1: no process ran)
    bool has_exit = false;    // told apart from a real 0 through has_exit
    int acceptance = -1;      // -1 not run, 0 failed, 1 passed
    long tokens = -1;         // the reply's completion_tokens, -1 when the backend reported none
    long ms = -1;             // the subtask's wall time, -1 when it did not run
    bool resumed = false;     // a subtask the log already had passed: skipped, not re-run
    double t_unix = 0;        // when this line was written

    nlohmann::json to_json() const {
        nlohmann::json j = {{"t", t_unix}, {"run", run}, {"sub", sub}, {"phase", phase}, {"kind", kind}};
        if (!model.empty()) j["model"] = model;
        if (!deliverable.empty()) j["deliverable"] = deliverable;
        if (has_exit) j["exit"] = exit;
        if (!check.empty()) j["check"] = check;
        if (!detail.empty()) j["detail"] = detail;
        if (!diagnostic.empty()) j["diagnostic"] = diagnostic;
        if (acceptance >= 0) j["acceptance"] = acceptance;
        if (tokens >= 0) j["tokens"] = tokens;
        if (ms >= 0) j["ms"] = ms;
        if (resumed) j["resumed"] = true;
        return j;
    }
};

// One run's file: DIR/<run_id>.jsonl. `path()` is what a report quotes (pm.run.log).
//
// The path is a boundary, not a string join (cpp/path-injection, engine#3719's CodeQL alerts): DIR is
// resolved once, here, and the file is one name joined onto the resolved directory and then checked to
// still be its child. A run whose log cannot be named that way does not start, and says why.
class PlanRunLog {
public:
    // DIR/<run_id>.jsonl. DIR is created (one level of parents at a time, as mkdir -p) and then resolved
    // with weakly_canonical, so the string every later call opens is an absolute, symlink-free directory
    // plus one file name. `err` is set and `ok()` is false when there is no such file to open: a relative
    // DIR, a DIR that cannot be created, or a join that leaves the directory.
    PlanRunLog(const std::string& dir, const std::string& run_id, std::string& err) { resolve(dir, run_id, err); }

    bool ok() const { return !path_.empty(); }
    const std::string& path() const { return path_; }

    // Appends one whole line. False with the reason when the file cannot be written.
    bool append(const PlanEvent& e, std::string& err) {
        if (!ok()) {
            err = "no resolved run log path";
            return false;
        }
        const std::string line = e.to_json().dump() + "\n";
        std::lock_guard<std::mutex> lock(mu_);
        // O_NOFOLLOW: the name is one we resolved ourselves, so a symlink standing where the log should be
        // is someone else writing the run's state, not a log we may follow.
        const int fd = ::open(path_.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0644);
        if (fd < 0) {
            err = "cannot open " + path_ + ": " + std::strerror(errno);
            return false;
        }
        size_t off = 0;
        while (off < line.size()) {
            const ssize_t n = ::write(fd, line.data() + off, line.size() - off);
            if (n <= 0) {
                err = "cannot append to " + path_ + ": " + std::strerror(errno);
                ::close(fd);
                return false;
            }
            off += static_cast<size_t>(n);
        }
        ::close(fd);
        return true;
    }

    // Every line for `run`, oldest first. A line that is not JSON, or that belongs to another run, is
    // skipped: a shared log directory is not a reason to refuse a run.
    std::vector<PlanEvent> events(const std::string& run) const {
        std::vector<PlanEvent> out;
        if (!ok()) return out;
        std::ifstream in(path_);
        if (!in) return out;
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            const nlohmann::json j = nlohmann::json::parse(line, nullptr, false);
            if (j.is_discarded() || !j.is_object()) continue;
            PlanEvent e;
            e.run = j.value("run", std::string());
            if (e.run != run) continue;
            e.sub = j.value("sub", std::string());
            e.phase = j.value("phase", std::string());
            e.kind = j.value("kind", std::string());
            e.model = j.value("model", std::string());
            e.deliverable = j.value("deliverable", std::string());
            e.check = j.value("check", std::string());
            e.detail = j.value("detail", std::string());
            e.diagnostic = j.value("diagnostic", std::string());
            if (j.contains("exit") && j["exit"].is_number_integer()) {
                e.exit = j["exit"].get<int>();
                e.has_exit = true;
            }
            e.acceptance = j.value("acceptance", -1);
            e.tokens = j.value("tokens", -1L);
            e.ms = j.value("ms", -1L);
            e.resumed = j.value("resumed", false);
            e.t_unix = j.value("t", 0.0);
            out.push_back(std::move(e));
        }
        return out;
    }

    // (run_id, subtask_id) -> the last `end` event that PASSED. This is the idempotency key: a subtask in
    // this map is reported `passed` and its side effects are not repeated.
    std::map<std::string, PlanEvent> passed(const std::string& run) const {
        std::map<std::string, PlanEvent> out;
        for (const auto& e : events(run)) {
            if (e.phase != "end") continue;
            if (e.acceptance == 1) out[e.sub] = e;
            else out.erase(e.sub);  // a later failure supersedes an earlier pass
        }
        return out;
    }

private:
    // resolve(): the one place a run's log path is decided. Each step refuses rather than guesses, and the
    // last one is the check cpp/path-injection asks for: after the join, the file's own parent must still
    // be the directory that was resolved, so a name carrying a separator cannot name a file elsewhere.
    void resolve(const std::string& dir, const std::string& run_id, std::string& err) {
        namespace stdfs = std::filesystem;
        const stdfs::path given(dir);
        if (!given.is_absolute()) {
            err = "the run log directory \"" + dir + "\" is not an absolute path";
            return;
        }
        std::error_code ec;
        stdfs::create_directories(given, ec);
        if (ec) {
            err = "cannot create " + dir + ": " + ec.message();
            return;
        }
        const stdfs::path canonical = stdfs::weakly_canonical(given, ec);
        if (ec) {
            err = "cannot resolve " + dir + ": " + ec.message();
            return;
        }
        if (!canonical.is_absolute()) {
            err = "the run log directory \"" + dir + "\" did not resolve to an absolute path (got \"" +
                  canonical.string() + "\")";
            return;
        }
        const stdfs::path file = canonical / (run_id + ".jsonl");
        if (file.parent_path() != canonical) {
            err = "refusing to write \"" + file.string() + "\": it is not inside \"" + canonical.string() + "\"";
            return;
        }
        path_ = file.string();
    }

    std::string path_;
    static inline std::mutex mu_;  // one process-wide lock: O_APPEND already orders the writes, this orders the opens
};

}  // namespace onebit::pm
