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

// app/zaya_plan.h — the ZAYA plan contract (config/zaya-plan.schema.json, docs/zaya-plan.md) as the
// engine reads it: one JSON Schema subset validator, and the `{"plan":[...]}` document as a struct.
//
// This used to live inside tests/zaya_plan_test.cpp, which meant the only thing that could validate a
// plan was a test binary. The plan executor (app/pm_plan.cpp) is the other reader, and it must refuse a
// plan with the SAME message the test asserts on, so both link this: one validator, one set of limits,
// read out of the shipped schema rather than restated here.
//
// The validator implements exactly the keywords config/zaya-plan.schema.json uses, because the build
// has no JSON Schema library and CI's python has no `jsonschema`. A keyword it does not implement is a
// refusal by name, never a silent pass: a constraint nobody checks is not in the contract (the rule
// app/npu_json_schema.h follows).
#pragma once

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace onebit::plan {

struct Verdict {
    bool ok = true;
    std::string why;  // the violation, pointing at the JSON path ("$.plan[2].kind: ...")
};

// The keywords this validator implements. A schema edit that adds any other is refused by name.
const std::vector<std::string>& schema_keywords();
bool schema_keyword_known(const std::string& key);

// Every place `schema` uses a keyword this validator does not implement, as "<json path>: <keyword>"
// (empty when the schema is one this validator can enforce). The test and the executor both call it.
std::vector<std::string> unknown_schema_keywords(const nlohmann::json& schema);

// Validates `value` against `schema`. `at` is the JSON path the message starts with.
Verdict validate(const nlohmann::json& value, const nlohmann::json& schema, const std::string& at = "$");

// One subtask of the executed plan (the schema's seven keys, in its fixed order).
struct Budget {
    long long tokens = 0;   // the model's output cap (`tool`: nominal, 1)
    long long seconds = 0;  // the subtask's wall-clock cap
};

struct Acceptance {
    std::string check;  // test | file_exists | file_parses | diff_applies | json_schema
    std::string arg;    // a command, a path, a patch, or path::schema
};

struct Subtask {
    std::string id;           // s1..s8
    std::string kind;         // the roster class: code | plan | tool | answer | retrieve
    std::string goal;         // one self-contained instruction
    std::vector<std::string> inputs;  // 0-4: paths, or the ids of earlier subtasks
    std::string deliverable;  // a path the subtask leaves behind
    Acceptance acceptance;
    Budget budget;
};

struct Plan {
    std::vector<Subtask> tasks;  // execution order
    const Subtask* find(const std::string& id) const;
};

// config/zaya-plan.schema.json, compiled into the binary (CMakeLists.txt) so the executor validates
// against the shipped contract even when it runs from another directory.
const char* default_schema_json();
nlohmann::json default_schema();

// Reads a plan document ({"plan":[...]}) into a Plan: the schema first, then the two rules the contract
// names as the executor's (docs/zaya-plan.md, "What the plan is not") — ids are unique, and an input
// that names a subtask id names one that runs EARLIER. `out` is filled only when the verdict is ok.
Verdict load(const nlohmann::json& document, const nlohmann::json& schema, Plan& out);

// Same, against the compiled-in schema.
Verdict load(const nlohmann::json& document, Plan& out);

}  // namespace onebit::plan
