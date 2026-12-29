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

// The plan executor (app/pm_plan.h, docs/zaya-plan.md "Running a plan"): one validated plan in, one
// subtask at a time out, the acceptance predicate run by the engine after each, and a JSONL line per
// start and end so a resumed run knows what it may not repeat.
#include "pm_plan.h"

#include "models.h"
#include "plan_run_log.h"
#include "pm_roster_default.h"
#include "zaya_plan.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#if !defined(_WIN32)
#include <poll.h>
#endif
#include <sstream>
#include <string>
#include <utility>

#include <fcntl.h>
#include <signal.h>
#include <sys/types.h>
#if !defined(_WIN32)
#include <sys/wait.h>
#endif
#include <unistd.h>

namespace onebit::pm::plan {

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;
namespace zp = onebit::plan;  // the plan contract (app/zaya_plan.h), not this namespace

constexpr size_t kInputBytes = 4096;     // one input's text, as the model receives it
constexpr size_t kInputsTotal = 16384;   // all of a subtask's inputs together
constexpr size_t kDiagnosticBytes = 2048;  // how much of a failure's output a report carries

long ms_since(const std::chrono::steady_clock::time_point& t0) {
    return long(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
}

double now_unix() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string tail(const std::string& s, size_t n) {
    if (s.size() <= n) return s;
    return "[... " + std::to_string(s.size() - n) + " bytes cut]\n" + s.substr(s.size() - n);
}

// A command's combined output, as much of it as a diagnostic should carry: the tail is what says why.
std::string output_of(const Exec& e, size_t n = kDiagnosticBytes) {
    std::string all = e.out;
    if (!e.err.empty()) all += (all.empty() ? "" : "\n") + e.err;
    if (all.empty()) return "(no output)";
    return tail(all, n);
}

// Reads at most `n` bytes of a file (never the whole of a 10 GB weight file to look at its header).
// `mark` appends a note when the file is longer than what was read, so a model given an input knows it
// got a prefix; a parser passes false, because a marker would become part of the document.
bool read_text(const fs::path& p, std::string& out, size_t n = kInputBytes, bool mark = false) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    out.resize(n);
    in.read(out.data(), static_cast<std::streamsize>(n));
    const size_t got = static_cast<size_t>(in.gcount());
    out.resize(got);
    if (mark && in.peek() != std::char_traits<char>::eof())
        out += "\n[" + std::to_string(got) + " byte prefix, the file is longer]";
    return true;
}

// Writes a deliverable, creating its parent directories.
bool write_deliverable(const fs::path& p, const std::string& body, std::string& why) {
    std::error_code ec;
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
        if (ec) {
            why = "cannot create " + p.parent_path().string() + ": " + ec.message();
            return false;
        }
    }
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    if (!out) {
        why = "cannot write " + p.string();
        return false;
    }
    out << body;
    out.close();
    if (!out) {
        why = "cannot write " + p.string();
        return false;
    }
    return true;
}

fs::path resolve(const std::string& path, const std::string& workdir) {
    const fs::path p(path);
    if (p.is_absolute()) return p;
    return fs::path(workdir) / p;
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

// A model's answer wrapped in one ``` fence is a formatting habit, not content: the fence is stripped,
// because a `code` subtask's deliverable is a patch and `git apply` refuses a file that starts with
// ```diff. Only a fence that wraps the WHOLE answer is removed.
std::string strip_fence(std::string s) {
    const size_t first_nl = s.find('\n');
    if (first_nl == std::string::npos) return s;
    if (s.rfind("```", 0) != 0) return s;
    size_t end = s.size();
    while (end > 0 && (s[end - 1] == '\n' || s[end - 1] == ' ')) --end;
    if (end < 3 || s.compare(end - 3, 3, "```") != 0) return s;
    return s.substr(first_nl + 1, end - 3 - (first_nl + 1));
}

std::string default_log_dir() {
    if (const char* x = std::getenv("XDG_STATE_HOME"); x && *x) return std::string(x) + "/1bit/plan-runs";
    if (const char* h = std::getenv("HOME"); h && *h) return std::string(h) + "/.local/state/1bit/plan-runs";
    // No state root at all: the run log still has to be an absolute path (PlanRunLog refuses anything
    // else), so the working directory is the only place left to name one from.
    std::error_code ec;
    const std::filesystem::path cwd = std::filesystem::current_path(ec);
    if (!ec) return (cwd / ".local/state/1bit/plan-runs").string();
    return "";
}

bool valid_run_id(const std::string& s) {
    if (s.empty() || s.size() > 64) return false;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
                        c == '_' || c == '.';
        if (!ok) return false;
    }
    return s != "." && s != "..";
}

std::string new_run_id() {
    static std::atomic<unsigned> n{0};
    return "run-" + std::to_string(long(now_unix())) + "-" + std::to_string(n++);
}

// One subtask's outcome, before it becomes JSON.
struct Step {
    std::string status;       // passed | failed | skipped | not_run
    std::string reason;       // why it is not passed
    std::string diagnostic;   // what a repair step would be given
    std::string model;        // the model that answered, or the program that ran
    std::string deliverable;  // where the output went ("" when it left none)
    bool has_exit = false;
    int exit = -1;
    long tokens = -1;
    long ms = 0;
    // The acceptance predicate, as the engine ran it.
    std::string check_detail, check_diagnostic;
    int acceptance = -1;  // -1 not run, 0 failed, 1 passed
    bool checked = true;  // false: the verdict is the executor's (a spawn), not a check
};

// ---- the checks ------------------------------------------------------------------------------------

// file_parses: the format is the extension's, and each parser is strict enough to catch a truncated
// answer. A format with no parser here is a FAILURE ("no parser for .xyz"), never a pass: an
// acceptance predicate the engine cannot run is a sentence, not a check.
CheckOutcome parse_file(const std::string& arg, const std::string& workdir) {
    CheckOutcome r;
    const fs::path p = resolve(arg, workdir);
    r.detail = "parse " + p.string();
    std::string text;
    if (!read_text(p, text, 8u << 20)) {
        r.diagnostic = "cannot read " + p.string();
        return r;
    }
    const std::string ext = lower(p.extension().string());
    if (ext == ".json") {
        const json j = json::parse(text, nullptr, false);
        r.ok = !j.is_discarded();
        if (!r.ok) {
            try {
                json::parse(text);  // the exception carries the byte offset and the reason
            } catch (const std::exception& e) {
                r.diagnostic = std::string("not JSON: ") + e.what();
            }
        }
        return r;
    }
    if (ext == ".jsonl" || ext == ".ndjson") {
        std::istringstream in(text);
        std::string line;
        int n = 0;
        while (std::getline(in, line)) {
            n++;
            if (line.empty()) continue;
            if (json::parse(line, nullptr, false).is_discarded()) {
                r.diagnostic = "line " + std::to_string(n) + " is not JSON";
                return r;
            }
        }
        r.ok = n > 0;
        if (!r.ok) r.diagnostic = "the file has no lines";
        return r;
    }
    if (ext == ".gguf") {
        r.ok = text.size() >= 8 && text.compare(0, 4, "GGUF") == 0;
        if (!r.ok) {
            r.diagnostic = text.size() < 8 ? "shorter than a GGUF header" : "magic is not GGUF";
            return r;
        }
        unsigned version = 0;
        for (int i = 0; i < 4; i++) version |= static_cast<unsigned char>(text[4 + i]) << (8 * i);
        r.ok = version >= 1 && version <= 4;
        if (!r.ok) r.diagnostic = "GGUF version " + std::to_string(version) + " is not 1..4";
        return r;
    }
    if (ext == ".patch" || ext == ".diff") {
        bool minus = false, plus = false, hunk = false;
        std::istringstream in(text);
        std::string line;
        while (std::getline(in, line)) {
            if (line.rfind("--- ", 0) == 0) minus = true;
            else if (line.rfind("+++ ", 0) == 0) plus = true;
            else if (line.rfind("@@ ", 0) == 0) hunk = true;
        }
        r.ok = minus && plus && hunk;
        if (!r.ok) {
            r.diagnostic = std::string("not a unified diff (") + (minus ? "" : "no --- line; ") +
                           (plus ? "" : "no +++ line; ") + (hunk ? "" : "no @@ hunk; ") + ")";
        }
        return r;
    }
    if (ext == ".toml") {
        std::istringstream in(text);
        std::string line;
        int n = 0;
        while (std::getline(in, line)) {
            n++;
            const size_t a = line.find_first_not_of(" \t\r");
            if (a == std::string::npos || line[a] == '#') continue;
            if (line[a] == '[') {
                if (line.find(']') == std::string::npos) {
                    r.diagnostic = "line " + std::to_string(n) + ": unterminated table header";
                    return r;
                }
                continue;
            }
            if (line.find('=') == std::string::npos) {
                r.diagnostic = "line " + std::to_string(n) + ": not a table header and no '='";
                return r;
            }
        }
        r.ok = true;
        return r;
    }
    if (ext == ".md" || ext == ".txt" || ext == ".log" || ext == ".out" || ext.empty()) {
        // Text with no structure to parse: the check it can still make is that it is text at all.
        r.ok = !text.empty();
        if (!r.ok) {
            r.diagnostic = "the file is empty";
            return r;
        }
        for (size_t i = 0; i < text.size();) {
            const unsigned char c = static_cast<unsigned char>(text[i]);
            const size_t len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
            if (len == 0 || i + len > text.size()) {
                r.ok = false;
                r.diagnostic = "not UTF-8 text at byte " + std::to_string(i);
                return r;
            }
            i += len;
        }
        return r;
    }
    r.ok = false;
    r.diagnostic = "no parser for \"" + ext + "\" (json, jsonl, gguf, toml, patch, md, txt, log)";
    return r;
}

CheckOutcome check_test(const std::string& arg, const Settings& s, long timeout_s) {
    CheckOutcome r;
    r.detail = arg;
    const Command c = split_command(arg);
    if (!c.ok) {
        r.diagnostic = "the acceptance command cannot run: " + c.why;
        return r;
    }
    if (!allowed(c.argv[0], s)) {
        r.diagnostic = "\"" + c.argv[0] + "\" is not on the plan allowlist (1bit serve --pm-plan-allow)";
        return r;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const Exec e = run_command(c.argv, s.workdir, timeout_s);
    r.ms = ms_since(t0);
    r.ok = e.started && !e.timed_out && e.exit == 0;
    if (!r.ok)
        r.diagnostic = !e.started ? e.why
                     : e.timed_out ? "killed at the " + std::to_string(timeout_s) + " s budget"
                                   : "exit " + std::to_string(e.exit) + ": " + output_of(e);
    return r;
}

CheckOutcome check_json_schema(const std::string& arg, const std::string& workdir) {
    CheckOutcome r;
    const size_t sep = arg.rfind("::");
    if (sep == std::string::npos) {
        r.detail = arg;
        r.diagnostic = "json_schema takes path::schema";
        return r;
    }
    const fs::path path = resolve(arg.substr(0, sep), workdir);
    const fs::path schema = resolve(arg.substr(sep + 2), workdir);
    r.detail = "validate " + path.string() + " against " + schema.string();
    std::string text, schema_text;
    if (!read_text(path, text, 8u << 20)) {
        r.diagnostic = "cannot read " + path.string();
        return r;
    }
    if (!read_text(schema, schema_text, 1u << 20)) {
        r.diagnostic = "cannot read " + schema.string();
        return r;
    }
    const json doc = json::parse(text, nullptr, false);
    if (doc.is_discarded()) {
        r.diagnostic = path.string() + " is not JSON";
        return r;
    }
    const json s = json::parse(schema_text, nullptr, false);
    if (s.is_discarded() || !s.is_object()) {
        r.diagnostic = schema.string() + " is not a JSON Schema object";
        return r;
    }
    const zp::Verdict v = zp::validate(doc, s, "$");
    r.ok = v.ok;
    r.diagnostic = v.ok ? "" : v.why;
    return r;
}

// The registry: one row per check kind in config/zaya-plan.schema.json and docs/zaya-plan.md. Adding a
// kind is adding a row here plus a name to the enum and the grammar, which is the coupling the test
// holds; a kind with no row is a failure with a reason, never a pass by omission.
using CheckFn = std::function<CheckOutcome(const std::string&, const Settings&, long)>;
const std::vector<std::pair<std::string, CheckFn>>& registry() {
    static const std::vector<std::pair<std::string, CheckFn>> rows = {
        {"test", [](const std::string& arg, const Settings& s, long t) { return check_test(arg, s, t); }},
        {"file_exists",
         [](const std::string& arg, const Settings& s, long) {
             CheckOutcome r;
             const fs::path p = resolve(arg, s.workdir);
             r.detail = "stat " + p.string();
             std::error_code ec;
             r.ok = fs::exists(p, ec) && !ec;
             if (!r.ok) r.diagnostic = "no such file or directory: " + p.string();
             return r;
         }},
        {"file_parses",
         [](const std::string& arg, const Settings& s, long) { return parse_file(arg, s.workdir); }},
        {"diff_applies",
         [](const std::string& arg, const Settings& s, long t) {
             CheckOutcome r;
             const fs::path p = resolve(arg, s.workdir);
             r.detail = "git apply --check " + p.string();
             if (!fs::exists(p)) {
                 r.diagnostic = "no such patch: " + p.string();
                 return r;
             }
             const Exec e = run_command({"git", "apply", "--check", "--whitespace=nowarn", p.string()}, s.workdir, t);
             r.ok = e.started && !e.timed_out && e.exit == 0;
             if (!r.ok)
                 r.diagnostic = !e.started ? e.why
                              : e.timed_out ? "git apply --check was killed at the budget"
                                            : "git apply --check refuses it: " + output_of(e);
             return r;
         }},
        {"json_schema", [](const std::string& arg, const Settings& s, long) { return check_json_schema(arg, s.workdir); }},
    };
    return rows;
}

// ---- one subtask's body ----------------------------------------------------------------------------

// A subtask that names a worker: `spawn_worker worker=<name> box=<box> class=<class> task=<text>`. The
// plan contract has no field for a worker (every subtask object is closed and the grammar fixes its
// keys), so the instruction is the only place a plan can say it, and it says it with the tool's own
// name. Parsed strictly: an unknown key, a missing key or a missing task is a refusal with the reason.
bool spawn_shape(const std::string& goal) { return goal.rfind("spawn_worker ", 0) == 0; }

bool parse_spawn(const std::string& goal, SpawnProposal& p, std::string& why) {
    const std::string rest = goal.substr(std::strlen("spawn_worker "));
    size_t i = 0;
    while (i < rest.size()) {
        while (i < rest.size() && rest[i] == ' ') i++;
        if (i >= rest.size()) break;
        const size_t eq = rest.find('=', i);
        const size_t sp = rest.find(' ', i);
        if (eq == std::string::npos || (sp != std::string::npos && sp < eq)) {
            why = "spawn_worker takes key=value pairs (worker= box= class= task=)";
            return false;
        }
        const std::string key = rest.substr(i, eq - i);
        const size_t j = eq + 1;
        size_t next = rest.find(' ', j);
        std::string value;
        if (key == "task") {  // task= runs to the end: it is a brief, and a brief has spaces
            value = rest.substr(j);
            next = rest.size();
        } else {
            value = rest.substr(j, next == std::string::npos ? std::string::npos : next - j);
        }
        if (key == "worker") p.worker = value;
        else if (key == "box") p.box = value;
        else if (key == "class") p.klass = value;
        else if (key == "task") p.task = value;
        else if (key == "model") p.model = value;
        else {
            why = "spawn_worker does not take \"" + key + "\" (worker, box, class, task, model)";
            return false;
        }
        i = next;
    }
    if (p.worker.empty() || p.box.empty() || p.klass.empty() || p.task.empty()) {
        why = "spawn_worker needs worker=, box=, class= and task=";
        return false;
    }
    return true;
}

// What the model sees: the goal, the deliverable it must fill, and its inputs RESOLVED — an input that
// names an earlier subtask becomes that subtask's deliverable's text, and a path becomes the file's
// text. A chat model cannot open a path, so handing it one is handing it a guess; the engine is the
// side that reads.
std::string brief(const zp::Plan& plan, const zp::Subtask& t, const std::string& workdir) {
    std::string b = t.goal;
    b += "\n\nDeliverable: the complete content of `" + t.deliverable +
         "`. Answer with that content and nothing else - no preamble, and no commentary about the plan.";
    if (t.inputs.empty()) return b;
    b += "\n\nInputs:";
    size_t used = 0;
    for (const auto& in : t.inputs) {
        std::string block;
        if (const zp::Subtask* earlier = plan.find(in); earlier && earlier != &t) {
            std::string body;
            if (read_text(resolve(earlier->deliverable, workdir), body, kInputBytes, true))
                block = "`" + in + "` is " + earlier->id + "'s deliverable (" + earlier->deliverable + "):\n" + body;
        }
        if (block.empty()) {
            std::string body;
            if (read_text(resolve(in, workdir), body, kInputBytes, true)) block = "the file `" + in + "`:\n" + body;
        }
        if (block.empty()) block = "the constraint `" + in + "`";  // "C99, no libc beyond string.h"
        if (used + block.size() > kInputsTotal)
            block = block.substr(0, kInputsTotal > used ? kInputsTotal - used : 0) + "\n[inputs cut at 16384 bytes]";
        used += block.size();
        b += "\n- " + block;
    }
    return b;
}

}  // namespace

// ---- the runner ------------------------------------------------------------------------------------

const std::vector<std::string>& default_allow() {
    static const std::vector<std::string> cmds = {"true", "false", "ctest", "git", "cmake", "ninja",
                                                  "python3", "pytest", "cat", "grep", "wc", "ls"};
    return cmds;
}

bool allowed(const std::string& program, const Settings& s) {
    // A path ("/usr/bin/git", "./run.sh") is not on a list of NAMES: the allowlist is about programs,
    // and letting a plan name a path would let it run anything it can write.
    if (program.empty() || program.find('/') != std::string::npos) return false;
    const auto& list = s.allow.empty() ? default_allow() : s.allow;
    return std::find(list.begin(), list.end(), program) != list.end();
}

Command split_command(const std::string& text) {
    Command c;
    std::string cur;
    bool have = false, in_single = false, in_double = false;
    for (size_t i = 0; i < text.size(); i++) {
        const char ch = text[i];
        if (in_single) {
            if (ch == '\'') in_single = false;
            else cur += ch;
            continue;
        }
        if (in_double) {
            if (ch == '"') in_double = false;
            else if (ch == '\\' && i + 1 < text.size()) cur += text[++i];
            else cur += ch;
            continue;
        }
        switch (ch) {
            case '\'': in_single = true; have = true; break;
            case '"': in_double = true; have = true; break;
            case '\\':
                if (i + 1 >= text.size()) {
                    c.why = "a trailing backslash";
                    return c;
                }
                cur += text[++i];
                have = true;
                break;
            case ' ':
            case '\t':
            case '\n':
                if (have) {
                    c.argv.push_back(cur);
                    cur.clear();
                    have = false;
                }
                break;
            case '&': case ';': case '|': case '<': case '>': case '$': case '`': case '(': case ')':
            case '*': case '?': case '{': case '}': case '[': case ']': case '~': case '#':
                c.why = std::string("the shell character '") + ch + "' (a plan command is exec'd, not shelled)";
                return c;
            default:
                cur += ch;
                have = true;
        }
    }
    if (in_single || in_double) {
        c.why = "an unterminated quote";
        return c;
    }
    if (have) c.argv.push_back(cur);
    if (c.argv.empty()) {
        c.why = "an empty command";
        return c;
    }
    c.ok = true;
    return c;
}

Exec run_command(const std::vector<std::string>& argv, const std::string& cwd, long timeout_s, size_t max_bytes) {
    Exec e;
    e.argv = argv;
    if (argv.empty()) {
        e.why = "empty command";
        return e;
    }
#if defined(_WIN32)
    // engine#3883 Windows: the plan runner is fork/exec with pipes and a process group to kill on timeout; it is not
    // ported (the Windows step serves models; --pm's tool loop stays Linux/macOS), so a plan step says so instead.
    (void)cwd; (void)timeout_s; (void)max_bytes;
    e.why = "running plan commands is not available on Windows yet (engine#3883)";
    return e;
#else
    int out_pipe[2] = {-1, -1}, err_pipe[2] = {-1, -1};
    if (pipe2(out_pipe, O_CLOEXEC) != 0) {
        e.why = std::string("pipe: ") + std::strerror(errno);
        return e;
    }
    if (pipe2(err_pipe, O_CLOEXEC) != 0) {
        e.why = std::string("pipe: ") + std::strerror(errno);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        return e;
    }
    std::vector<char*> args;
    args.reserve(argv.size() + 1);
    for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);

    const auto t0 = std::chrono::steady_clock::now();
    // Between fork() and exec() only async-signal-safe calls: this process has server threads, and an
    // allocation in the child can deadlock on a lock another thread held at fork time. argv is built above.
    const pid_t pid = ::fork();
    if (pid < 0) {
        e.why = std::string("fork: ") + std::strerror(errno);
        for (int fd : {out_pipe[0], out_pipe[1], err_pipe[0], err_pipe[1]}) ::close(fd);
        return e;
    }
    if (pid == 0) {
        const int devnull = ::open("/dev/null", O_RDONLY);
        if (devnull >= 0) ::dup2(devnull, 0);
        ::dup2(out_pipe[1], 1);
        ::dup2(err_pipe[1], 2);
        if (!cwd.empty() && ::chdir(cwd.c_str()) != 0) _exit(127);
        ::execvp(args[0], args.data());
        _exit(127);
    }
    e.started = true;
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    ::fcntl(out_pipe[0], F_SETFL, O_NONBLOCK);
    ::fcntl(err_pipe[0], F_SETFL, O_NONBLOCK);

    struct pollfd fds[2] = {{out_pipe[0], POLLIN, 0}, {err_pipe[0], POLLIN, 0}};
    bool open_out = true, open_err = true;
    const long deadline_ms = timeout_s > 0 ? timeout_s * 1000 : 0;
    char buf[8192];
    while (open_out || open_err) {
        long left = 0;
        if (deadline_ms > 0) {
            left = deadline_ms - ms_since(t0);
            if (left <= 0) {
                e.timed_out = true;
                ::kill(pid, SIGKILL);
                break;
            }
        }
        const int n = ::poll(fds, 2, deadline_ms > 0 ? int(std::min(left, 200L)) : 200);
        if (n < 0) {
            if (errno == EINTR) continue;
            e.why = std::string("poll: ") + std::strerror(errno);
            break;
        }
        for (int k = 0; k < 2; k++) {
            std::string* dst = k == 0 ? &e.out : &e.err;
            bool* open = k == 0 ? &open_out : &open_err;
            if (fds[k].fd < 0 || !(fds[k].revents & (POLLIN | POLLHUP | POLLERR))) continue;
            const ssize_t got = ::read(fds[k].fd, buf, sizeof buf);
            if (got > 0) {
                if (dst->size() < max_bytes) dst->append(buf, std::min<size_t>(size_t(got), max_bytes - dst->size()));
                continue;
            }
            if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) continue;
            ::close(fds[k].fd);
            fds[k].fd = -1;
            *open = false;
        }
    }
    if (fds[0].fd >= 0) ::close(fds[0].fd);
    if (fds[1].fd >= 0) ::close(fds[1].fd);

    int status = 0;
    for (;;) {
        const pid_t w = ::waitpid(pid, &status, 0);
        if (w == pid) break;
        if (w < 0 && errno == EINTR) continue;
        break;
    }
    e.ms = ms_since(t0);
    if (WIFEXITED(status)) e.exit = WEXITSTATUS(status);
    else if (WIFSIGNALED(status)) e.exit = 128 + WTERMSIG(status);
    if (e.timed_out) e.exit = -1;
    return e;
#endif
}

const std::vector<std::string>& checks() {
    static const std::vector<std::string> names = {"test", "file_exists", "file_parses", "diff_applies", "json_schema"};
    return names;
}

CheckOutcome run_acceptance(const std::string& check, const std::string& arg, const Settings& s, long timeout_s) {
    for (const auto& [name, fn] : registry())
        if (name == check) return fn(arg, s, timeout_s);
    CheckOutcome r;
    r.detail = check;
    r.diagnostic = "the engine has no \"" + check + "\" check (test, file_exists, file_parses, diff_applies, json_schema)";
    return r;
}

// ---- the run ---------------------------------------------------------------------------------------

Outcome execute(const Config& cfg, const json& plan_field, const std::string& run_id_in) {
    Outcome o;
    o.status = "failed";
    o.delegations = json::array();
    o.spawns = json::array();

    // 1. the document: the request's `plan` is the subtask array, as docs/zaya-plan.md writes it, or the
    //    plan document as text (a model's answer posted back). Anything else is refused, not guessed.
    json doc;
    if (plan_field.is_array()) {
        doc = json{{"plan", plan_field}};
    } else if (plan_field.is_object() && plan_field.contains("plan")) {
        doc = plan_field;
    } else if (plan_field.is_string()) {
        doc = json::parse(plan_field.get<std::string>(), nullptr, false);
        if (doc.is_array()) doc = json{{"plan", doc}};
        if (doc.is_discarded() || !doc.is_object() || !doc.contains("plan")) {
            o.refused = true;
            o.refusal = "plan: the plan field is a string that is not a plan document ({\"plan\": [...]})";
            return o;
        }
    } else {
        o.refused = true;
        o.refusal = std::string("plan: the plan field must be the subtask array ({\"plan\": [...]}), not ") +
                    plan_field.type_name();
        return o;
    }

    // 2. the contract: the same validator the test uses, against the shipped schema.
    zp::Plan plan;
    const zp::Verdict verdict = zp::load(doc, plan);
    if (!verdict.ok) {
        o.refused = true;
        o.refusal = "plan: " + verdict.why;
        return o;
    }

    // 3. the settings and the roster: which model executes each class.
    Settings settings;
    settings.roster = cfg.plan.roster;
    settings.log_dir = cfg.plan.log_dir.empty() ? default_log_dir() : cfg.plan.log_dir;
    settings.workdir = cfg.plan.workdir.empty() ? "." : cfg.plan.workdir;
    settings.allow = cfg.plan.allow;
    {
        std::error_code ec;
        if (!fs::is_directory(settings.workdir, ec) || ec) {
            o.refused = true;
            o.refusal = "plan: --pm-plan-workdir " + settings.workdir + " is not a directory";
            o.refusal_status = 500;
            return o;
        }
    }
    onebit::laya::ModelTable table;
    if (settings.roster.empty()) {
        std::string err;
        if (!table.parse(kDefaultPmRosterJson, "", err)) {
            o.refused = true;
            o.refusal = "plan: the built-in roster (config/laya-models-pm.json) does not parse: " + err;
            o.refusal_status = 500;
            return o;
        }
    } else {
        try {
            table = onebit::laya::load_model_table(settings.roster);
        } catch (const std::exception& e) {
            o.refused = true;
            o.refusal = std::string("plan: --pm-plan-roster: ") + e.what();
            o.refusal_status = 500;
            return o;
        }
    }

    // 4. the run id and its log. A log that cannot be written ends the run here: without it a retry
    //    cannot know what already happened, and re-applying a patch is the destructive case.
    std::string run = run_id_in;
    if (run.empty()) run = new_run_id();
    else if (!valid_run_id(run)) {
        o.refused = true;
        o.refusal = "plan_run: \"" + run + "\" is not a run id ([A-Za-z0-9._-], at most 64 characters)";
        return o;
    }
    o.run_id = run;
    // The log's path is decided once, inside PlanRunLog: an absolute directory resolved through symlinks,
    // one file name appended, and the join checked to still be inside that directory.
    std::string log_err;
    PlanRunLog log(settings.log_dir, run, log_err);
    if (!log.ok()) {
        o.refused = true;
        o.refusal = "plan: the run log is not writable: " + log_err;
        o.refusal_status = 500;
        return o;
    }
    const auto already = log.passed(run);
    if (!log.append(PlanEvent{.run = run, .sub = "*", .phase = "start", .kind = "plan", .t_unix = now_unix()},
                   log_err)) {
        o.refused = true;
        o.refusal = "plan: the run log is not writable: " + log_err;
        o.refusal_status = 500;
        return o;
    }

    // 5. the loop. One plan runs at a time in this process: two plans interleaving their tool commands
    //    in one working directory would make each one's acceptance depend on the other's side effects.
    static std::mutex run_mu;
    std::lock_guard<std::mutex> run_lock(run_mu);

    const auto run_t0 = std::chrono::steady_clock::now();
    json subtasks = json::array();
    std::vector<std::string> deliveries;  // in the order the subtasks produced them, no repeats
    long total_tokens = 0, reported_tokens = 0;
    std::string stopped_at, stop_reason;
    auto note_delivery = [&](const std::string& d) {
        if (!d.empty() && std::find(deliveries.begin(), deliveries.end(), d) == deliveries.end()) deliveries.push_back(d);
    };

    for (const auto& t : plan.tasks) {
        json row = {{"id", t.id}, {"kind", t.kind}, {"goal", t.goal}, {"deliverable", t.deliverable},
                    {"check", t.acceptance.check}};
        if (!stopped_at.empty()) {
            row["status"] = "not_run";
            row["reason"] = "the run stopped at " + stopped_at;
            subtasks.push_back(row);
            log.append(PlanEvent{.run = run, .sub = t.id, .phase = "end", .kind = t.kind,
                                 .deliverable = t.deliverable, .check = t.acceptance.check,
                                 .diagnostic = "not run: the run stopped at " + stopped_at, .t_unix = now_unix()},
                       log_err);
            continue;
        }
        if (const auto it = already.find(t.id); it != already.end()) {
            // (run_id, subtask_id) already passed: report it, do not repeat its side effects.
            row["status"] = "skipped";
            row["reason"] = "passed in an earlier run of this run id";
            row["model"] = it->second.model;
            row["acceptance"] = {{"check", it->second.check},
                                 {"ok", true},
                                 {"checked", true},
                                 {"detail", it->second.detail},
                                 {"diagnostic", ""}};
            row["resumed"] = true;
            if (it->second.tokens >= 0) row["tokens"] = it->second.tokens;
            if (it->second.ms >= 0) row["ms"] = it->second.ms;
            if (!it->second.deliverable.empty()) row["deliverable"] = it->second.deliverable;
            note_delivery(it->second.deliverable);
            if (it->second.tokens >= 0) {
                total_tokens += it->second.tokens;
                reported_tokens++;
            }
            subtasks.push_back(row);
            log.append(PlanEvent{.run = run, .sub = t.id, .phase = "end", .kind = t.kind, .model = it->second.model,
                                 .deliverable = it->second.deliverable, .check = it->second.check,
                                 .detail = it->second.detail, .acceptance = 1, .tokens = it->second.tokens,
                                 .ms = it->second.ms, .resumed = true, .t_unix = now_unix()},
                       log_err);
            std::fprintf(stderr, "1bit serve: pm: plan %s %s %s: skipped (passed in an earlier run)\n", run.c_str(),
                         t.id.c_str(), t.kind.c_str());
            continue;
        }

        const auto step_t0 = std::chrono::steady_clock::now();
        log.append(PlanEvent{.run = run, .sub = t.id, .phase = "start", .kind = t.kind,
                             .deliverable = t.deliverable, .check = t.acceptance.check, .t_unix = now_unix()},
                   log_err);
        Step step;
        const long budget_s = std::max(1L, long(t.budget.seconds));

        if (spawn_shape(t.goal)) {
            SpawnProposal p;
            std::string why;
            if (!parse_spawn(t.goal, p, why)) {
                step.status = "failed";
                step.reason = "the subtask names a worker but the instruction does not parse: " + why;
                step.diagnostic = why;
            } else {
                const SpawnResult r = propose_spawn(cfg, p);
                step.ms = r.ms;
                step.model = r.model.empty() ? ("worker " + p.worker) : r.model;
                o.spawns.push_back({{"worker", r.worker.empty() ? p.worker : r.worker}, {"box", p.box},
                                    {"class", p.klass}, {"model", r.model}, {"session", r.session}, {"ms", r.ms},
                                    {"ok", r.ok}, {"reason", r.reason}});
                if (!r.ok) {
                    step.status = "failed";
                    step.checked = false;  // no acceptance ran: the executor refused before there was a file
                    step.reason = "the executor refused the worker: " + r.reason;
                    step.diagnostic = r.reason + (r.detail.empty() ? "" : " (" + r.detail + ")");
                } else {
                    // The worker's work is asynchronous and the executor tracks it, so the verdict here is
                    // the executor's acceptance, not a check on a file that does not exist yet. `checked`
                    // is false so the report does not claim a file was verified.
                    step.status = "passed";
                    step.checked = false;
                    step.acceptance = 1;
                    step.check_detail = "the executor accepted the proposal; the worker reports on its own";
                    const std::string record = json{{"accepted", true}, {"worker", r.worker}, {"box", r.box},
                                                    {"class", r.klass}, {"model", r.model}, {"session", r.session},
                                                    {"brief_path", r.brief_path}}.dump(2) + "\n";
                    std::string werr;
                    if (write_deliverable(resolve(t.deliverable, settings.workdir), record, werr))
                        step.deliverable = t.deliverable;
                    else {
                        step.status = "failed";
                        step.acceptance = -1;  // nothing was delivered, so nothing was accepted
                        step.reason = werr;
                        step.diagnostic = werr;
                    }
                }
            }
        } else if (t.kind == "tool") {
            const Command c = split_command(t.goal);
            if (!c.ok) {
                step.status = "failed";
                step.reason = "the tool command cannot run: " + c.why;
                step.diagnostic = c.why;
            } else if (!allowed(c.argv[0], settings)) {
                step.status = "failed";
                step.reason = "\"" + c.argv[0] + "\" is not on the plan allowlist";
                step.diagnostic = "\"" + c.argv[0] +
                                  "\" is not on the plan allowlist (1bit serve --pm-plan-allow; the built-in list is "
                                  "true, false, ctest, git, cmake, ninja, python3, pytest, cat, grep, wc, ls)";
            } else {
                step.model = c.argv[0];
                const Exec e = run_command(c.argv, settings.workdir, budget_s);
                step.ms = e.ms;
                step.has_exit = e.started;
                step.exit = e.exit;
                // The deliverable is the record of what ran, whatever the exit: a command's log is the
                // thing the next step and the reader both need.
                std::string record = "$";
                for (const auto& a : c.argv) record += " " + a;
                record += "\nexit: " + (e.started ? std::to_string(e.exit) : std::string("did not start")) +
                          (e.timed_out ? " (killed at the " + std::to_string(budget_s) + " s budget)" : "") + "\n";
                record += "\n--- stdout ---\n" + e.out + "\n--- stderr ---\n" + e.err;
                std::string werr;
                if (write_deliverable(resolve(t.deliverable, settings.workdir), record, werr))
                    step.deliverable = t.deliverable;
                else {
                    step.status = "failed";
                    step.reason = werr;
                    step.diagnostic = werr;
                }
                if (step.status.empty()) {
                    if (!e.started) {
                        step.status = "failed";
                        step.reason = "the command did not start: " + e.why;
                        step.diagnostic = e.why;
                    } else if (e.timed_out) {
                        step.status = "failed";
                        step.reason = "killed at the " + std::to_string(budget_s) + " s budget";
                        step.diagnostic = "the command did not finish inside budget.seconds=" +
                                          std::to_string(budget_s);
                    } else if (e.exit != 0) {
                        step.status = "failed";
                        step.reason = "exit " + std::to_string(e.exit);
                        step.diagnostic = "exit " + std::to_string(e.exit) + ": " + output_of(e);
                    }
                }
            }
        } else {
            const onebit::laya::ModelRow* row_model = table.row_for(t.kind);
            if (!row_model) {
                step.status = "failed";
                step.reason = "the roster has no class \"" + t.kind + "\"";
                step.diagnostic = "the roster (" +
                                  (settings.roster.empty() ? std::string("config/laya-models-pm.json, built in")
                                                           : settings.roster) +
                                  ") has no row for \"" + t.kind + "\"";
            } else {
                std::string describe;
                for (const auto& [cls, desc] : table.classes)
                    if (cls == t.kind) describe = desc;
                DelegateRequest rq;
                rq.expert = t.id;
                rq.model = row_model->alias;  // one roster: the router's classes and the executor's models
                rq.system = "You are the `" + t.kind + "` step of a plan the engine executes" +
                            (describe.empty() ? "" : (": " + describe)) +
                            ". You get one subtask - a goal, its inputs and the path its answer is written to. "
                            "Answer with the deliverable's complete content and nothing else.";
                rq.task = brief(plan, t, settings.workdir);
                rq.max_tokens = long(t.budget.tokens);
                rq.timeout_s = int(budget_s);
                const DelegateResult r = delegate_to(cfg, rq);
                step.ms = r.ms;
                step.model = r.model;
                step.tokens = r.tokens;
                o.delegations.push_back({{"expert", t.id}, {"id", r.model}, {"ms", r.ms}, {"ok", r.ok}});
                if (!r.ok) {
                    step.status = "failed";
                    step.reason = r.reason;
                    step.diagnostic = r.reason;
                } else if (r.finish == "length" || (r.tokens >= 0 && r.tokens >= long(t.budget.tokens))) {
                    step.status = "failed";
                    step.reason = "the model hit budget.tokens (" + std::to_string(t.budget.tokens) + ")";
                    step.diagnostic = "finish_reason=" + r.finish + ", tokens=" +
                                      (r.tokens < 0 ? std::string("unreported") : std::to_string(r.tokens)) +
                                      " of budget.tokens=" + std::to_string(t.budget.tokens) +
                                      ": the answer is truncated, so the subtask is failed, not partly done";
                } else if (step.ms > budget_s * 1000) {
                    step.status = "failed";
                    step.reason = "over budget.seconds (" + std::to_string(budget_s) + " s)";
                    step.diagnostic = "the expert took " + std::to_string(step.ms) + " ms against budget.seconds=" +
                                      std::to_string(budget_s);
                } else {
                    std::string werr;
                    if (!write_deliverable(resolve(t.deliverable, settings.workdir), strip_fence(r.answer), werr)) {
                        step.status = "failed";
                        step.reason = werr;
                        step.diagnostic = werr;
                    } else {
                        step.deliverable = t.deliverable;
                    }
                }
            }
        }

        // The acceptance predicate: the engine runs it, never the model that produced the output.
        if (step.status.empty()) {
            const CheckOutcome c = run_acceptance(t.acceptance.check, t.acceptance.arg, settings, budget_s);
            step.acceptance = c.ok ? 1 : 0;
            step.check_detail = c.detail;
            step.check_diagnostic = c.diagnostic;
            if (!c.ok) {
                step.status = "failed";
                step.reason = "acceptance " + t.acceptance.check + " failed";
                step.diagnostic = c.diagnostic;
            } else {
                step.status = "passed";
            }
        }
        if (step.ms <= 0) step.ms = ms_since(step_t0);
        if (step.tokens >= 0) {
            total_tokens += step.tokens;
            reported_tokens++;
        }
        if (!step.deliverable.empty()) note_delivery(step.deliverable);

        row["status"] = step.status;
        if (!step.model.empty()) row["model"] = step.model;
        if (step.has_exit) row["exit"] = step.exit;
        if (step.tokens >= 0) row["tokens"] = step.tokens;
        row["ms"] = step.ms;
        if (!step.deliverable.empty()) row["deliverable"] = step.deliverable;
        row["acceptance"] = {{"check", t.acceptance.check},
                             {"arg", t.acceptance.arg},
                             {"ok", step.acceptance == 1},
                             // `checked` is false when no verdict was produced: a subtask that failed
                             // before its acceptance ran (a refused worker, a command off the allowlist,
                             // a failed write) did not have a check that then failed.
                             {"checked", step.checked && step.acceptance >= 0},
                             {"detail", step.check_detail},
                             {"diagnostic", step.check_diagnostic}};
        if (!step.reason.empty()) row["reason"] = step.reason;
        if (!step.diagnostic.empty() && step.diagnostic != step.check_diagnostic) row["diagnostic"] = step.diagnostic;
        subtasks.push_back(row);

        log.append(PlanEvent{.run = run, .sub = t.id, .phase = "end", .kind = t.kind, .model = step.model,
                             .deliverable = step.deliverable, .check = t.acceptance.check,
                             .detail = step.check_detail,
                             .diagnostic = step.diagnostic.empty() ? step.check_diagnostic : step.diagnostic,
                             .exit = step.exit, .has_exit = step.has_exit, .acceptance = step.acceptance,
                             .tokens = step.tokens, .ms = step.ms, .t_unix = now_unix()},
                   log_err);

        const std::string where = tail(step.diagnostic, 200);
        std::fprintf(stderr, "1bit serve: pm: plan %s %s %s -> %s%s, %s, %ld ms%s\n", run.c_str(), t.id.c_str(),
                     t.kind.c_str(), step.model.c_str(),
                     step.deliverable.empty() ? "" : (" (" + step.deliverable + ")").c_str(), step.status.c_str(),
                     step.ms, where.empty() ? "" : (", " + where).c_str());

        if (step.status == "failed") {
            // The schema has no on_failure field, so there is no "continue anyway" to honour: the run
            // stops and the report carries the diagnostic a repair step would be given.
            //
            // TODO(pm-plan-repair): on a failed acceptance, feed `step.diagnostic` and the deliverable
            // back to the SAME class for one bounded retry; if that fails, run a `code` subtask once on
            // the roster's heavier arm (config/pm-experts.json "code-heavy") instead; if that fails too,
            // ask the PM itself (kind "plan") to re-plan with the diagnostic as context. Each attempt
            // appends to this run's JSONL under the same (run_id, subtask_id) with an `attempt` field,
            // so the idempotency key stays one subtask and its history stays one file. Deliberately not
            // in this PR: an unbounded retry turns a failed plan into a running one, and the escalation
            // needs the acceptance diagnostic to be trusted first (it is, now that the engine runs it).
            stopped_at = t.id;
            stop_reason = step.reason;
        }
    }

    // 6. the report.
    o.status = stopped_at.empty() ? "passed" : "failed";
    json deliverable_json = json::array();
    for (const auto& d : deliveries) deliverable_json.push_back(d);
    o.report = {{"id", run},
                {"status", o.status},
                {"schema", "config/zaya-plan.schema.json"},
                {"log", log.path()},
                {"workdir", settings.workdir},
                {"subtasks", subtasks},
                {"deliverables", deliverable_json},
                {"tokens", total_tokens},
                {"tokens_reported", reported_tokens},
                {"ms", ms_since(run_t0)}};
    if (!stopped_at.empty()) o.report["stopped"] = {{"at", stopped_at}, {"reason", stop_reason}};

    // 7. one paragraph for a plain OpenAI client, which reads choices[0].message.content and nothing else.
    size_t passed = 0, skipped = 0, failed = 0, not_run = 0;
    for (const auto& s : subtasks) {
        const std::string st = s.value("status", std::string());
        if (st == "passed") passed++;
        else if (st == "skipped") skipped++;
        else if (st == "failed") failed++;
        else if (st == "not_run") not_run++;
    }
    std::string summary = "plan run " + run + ": " + o.status + ". " + std::to_string(passed) + " passed, " +
                          std::to_string(skipped) + " skipped, " + std::to_string(failed) + " failed, " +
                          std::to_string(not_run) + " not run";
    if (!deliveries.empty()) {
        summary += ". Deliverables: ";
        for (size_t i = 0; i < deliveries.size(); i++) summary += (i ? ", " : "") + deliveries[i];
    }
    if (!stopped_at.empty()) summary += ". Stopped at " + stopped_at + ": " + stop_reason;
    if (reported_tokens > 0) summary += ". Tokens: " + std::to_string(total_tokens);
    o.summary = summary + ".";
    return o;
}

}  // namespace onebit::pm::plan
