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

// app/pm_plan.h — the plan executor: the missing middle between a ZAYA plan (docs/zaya-plan.md, which
// says what and in what order) and the two doors out of the PM (app/pm.h: delegate for a model,
// spawn_worker for an executor). It takes a validated plan and runs it, in the engine, so nothing has
// to be remembered between subtasks:
//
//   tool        -> the allowlisted runner (below), stdout/stderr/exit written to the deliverable
//   code/plan/  -> delegate_to() for the model the roster (config/laya-models-pm.json) names for that
//   answer/        class, with `budget.tokens` as its max_tokens, and the answer written to the
//   retrieve      deliverable
//   spawn_worker -> propose_spawn() with --pm-spawn-url, or a refusal with the reason
//
// and then the engine — never the model — runs the subtask's acceptance predicate and records the
// verdict in an append-only JSONL run log (app/plan_run_log.h) keyed by (run_id, subtask_id), so a
// resumed run does not repeat work that already passed.
//
// The engine's own choices, all of them named here because a reviewer has to be able to disagree:
//   - a subtask's model class is the roster's class, and the model id is the roster row's `alias` (one
//     roster for the router and the executor, docs/laya-models-pm.md);
//   - a plan's `test` acceptance command goes through the same allowlist as a `tool` subtask, because
//     both are model-written strings and an engine that runs arbitrary argv on a model's word is not a
//     sandbox;
//   - commands run in --pm-plan-workdir (default: serve's own directory) with no shell: a command is
//     split into argv and exec'd, and a metacharacter that would need a shell is refused by name.
#pragma once

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

#include "pm.h"

namespace onebit::pm::plan {

// --pm-plan-roster / --pm-plan-log / --pm-plan-workdir / --pm-plan-allow (docs/serve.md, docs/pm.md).
struct Settings {
    std::string roster;              // "" : config/laya-models-pm.json, compiled in
    std::string log_dir;             // "" : $XDG_STATE_HOME/1bit/plan-runs (or ~/.local/state/1bit/plan-runs)
    std::string workdir = ".";       // where a tool command runs and a deliverable lands
    std::vector<std::string> allow;  // empty : default_allow()
};

// The commands a plan may run without --pm-plan-allow naming more. Small on purpose: every entry is a
// program whose damage a reviewer can bound ("git" can rewrite a tree, and that is what a plan is for;
// "sh" would make the allowlist meaningless, so it is not here).
const std::vector<std::string>& default_allow();
bool allowed(const std::string& program, const Settings& s);

// A plan command split into argv. No shell: single and double quotes group, a backslash escapes inside
// double quotes, and a metacharacter that only a shell would interpret (; | & < > $ ` ( ) * ? \n) is
// refused by name rather than passed to execvp(), where it would be an argument instead of a pipe.
struct Command {
    std::vector<std::string> argv;
    std::string why;
    bool ok = false;
};
Command split_command(const std::string& text);

// One process: fork/exec, both pipes drained with poll() so neither fills and blocks, and the whole
// thing killed at `timeout_s`. `exit` is -1 when it never started or was killed on the deadline.
struct Exec {
    std::vector<std::string> argv;
    bool started = false;
    bool timed_out = false;
    int exit = -1;
    long ms = 0;
    std::string out, err, why;
};
Exec run_command(const std::vector<std::string>& argv, const std::string& cwd, long timeout_s,
                 size_t max_bytes = 1u << 20);

// One acceptance verdict. `detail` is what the check ran (so a reader can reproduce it), `diagnostic`
// is what a repair step needs (the exit, the parser's message, the failing path).
struct CheckOutcome {
    bool ok = false;
    std::string detail;
    std::string diagnostic;
    long ms = 0;
};

// The registry: check kind -> its implementation. Every kind in config/zaya-plan.schema.json has a row,
// and a kind with no row is a FAILURE with a reason, never a pass by omission.
CheckOutcome run_acceptance(const std::string& check, const std::string& arg, const Settings& s,
                            long timeout_s);

// The acceptance checks the registry implements, in the schema's order (for the docs and the test).
const std::vector<std::string>& checks();

struct Outcome {
    bool refused = false;     // the plan did not validate: answer 400 with `refusal` and nothing ran
    std::string refusal;      // the validator's own message ("$.plan[1].kind: ...")
    int refusal_status = 400; // 400 for a bad plan, 500 for a serve misconfiguration (roster, run log)
    std::string run_id;       // the run the log and the report name
    std::string status;       // "passed" | "failed"
    nlohmann::json report;    // pm.run
    nlohmann::json delegations;  // pm.delegations, the same shape the tool loop reports
    nlohmann::json spawns;       // pm.spawns
    std::string summary;      // one paragraph for choices[0].message.content
};

// Runs `plan_field` (the request's `plan`: a subtask array, or a string holding the plan document) for
// `run_id`. A run id the log already has resumes: every subtask whose last recorded end passed is
// reported `passed` and its side effects are not repeated.
Outcome execute(const Config& cfg, const nlohmann::json& plan_field, const std::string& run_id);

}  // namespace onebit::pm::plan
