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

// zaya_plan_test: the ZAYA planner contract (docs/zaya-plan.md) - one JSON Schema, one GBNF grammar
// (config/zaya-plan.{schema.json,gbnf}), the case corpus under tests/data/zaya_plans/, and the roster
// table whose classes the schema's `kind` enum names (config/laya-models-pm.json).
//
// argv[1] the schema, argv[2] the grammar, argv[3] the case directory, argv[4] the model table.
// No checkpoint, no device, no tokenizer: the grammar is the engine's own GBNF parser
// (app/npu_grammar.h), so this runs in every configure.
//
// What it proves, in the order the file runs it:
//   1. the schema is one this validator implements (a keyword it does not know is a FAIL, not a silent
//      pass: the schema is a contract, and a constraint nobody checks is not in it);
//   2. the grammar compiles, and it accepts the text a model actually emits - compact, and with
//      whitespace between the values;
//   3. every case in the corpus gets the answer its `expect` names: a good plan passes both, each bad
//      plan is refused by both, and the one case the schema allows and the grammar does not says which
//      of the two is the tighter one;
//   4. the bounds are the bounds: eight subtasks pass and nine do not, all five kinds and all five
//      checks pass and a sixth of either does not, 400 units of goal pass and 401 do not;
//   5. the roster and the schema cannot drift: the table's classes are exactly the `kind` enum, every
//      class has a row on a known device, and the classes that share a backend are the ones that should
//      (`tool` runs no model, so it shares the PM's row);
//   6. the one rule neither checker can express - a repeated id - is named as a rule the executor owes.
//
// The validator below implements exactly the JSON Schema keywords the shipped schema uses, because the
// build has no JSON Schema library and CI's python has no `jsonschema`. It reads its limits out of the
// schema file rather than restating them, and it refuses any keyword it does not implement, so a schema
// edit is either honoured or red - never quietly ignored (the rule app/npu_json_schema.h follows).
#include "models.h"
#include "npu_grammar.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ordered_json, not json: nlohmann's `json` is a std::map and re-sorts an object's keys on dump, which
// would feed the grammar an alphabetised plan. The contract's key order is fixed, so the test must keep
// the order the case files were written in - the same choice laya/models.cpp makes for the table.
using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

int failures = 0;
void check(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) failures++;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// ---- the JSON Schema subset the shipped plan schema uses -------------------------------------------

// Keywords a schema object may carry: the annotations, and the constraints. Anything else is refused
// by name, so a constraint added to config/zaya-plan.schema.json cannot be silently unenforced here.
const char* const kSchemaKeys[] = {"$schema",  "$id",      "title",   "description", "type",
                                   "enum",     "minLength", "maxLength", "minimum",    "maximum",
                                   "minItems", "maxItems", "items",   "properties",  "required",
                                   "additionalProperties"};

bool known_key(const std::string& key) {
    for (const char* k : kSchemaKeys)
        if (key == k) return true;
    return false;
}

struct Verdict {
    bool ok = true;
    std::string why;
};

Verdict fail(const std::string& why) { return {false, why}; }

Verdict validate(const json& v, const json& s, const std::string& at);

Verdict validate_object(const json& v, const json& s, const std::string& at) {
    const json props = s.value("properties", json::object());
    if (!props.is_object()) return fail(at + ": properties is not an object");
    std::vector<std::string> required;
    if (s.contains("required")) {
        if (!s["required"].is_array()) return fail(at + ": required is not an array");
        for (const auto& name : s["required"]) {
            if (!name.is_string()) return fail(at + ": required holds a non-string");
            required.push_back(name.get<std::string>());
            if (!props.contains(required.back()))
                return fail(at + ": required names \"" + required.back() + "\", which properties does not declare");
        }
    }
    for (const auto& name : required)
        if (!v.contains(name)) return fail(at + ": missing required \"" + name + "\"");
    const bool closed = s.contains("additionalProperties") && s["additionalProperties"] == false;
    for (const auto& item : v.items()) {
        if (!props.contains(item.key())) {
            if (closed) return fail(at + ": unexpected key \"" + item.key() + "\"");
            continue;
        }
        const Verdict sub = validate(item.value(), props.at(item.key()), at + "." + item.key());
        if (!sub.ok) return sub;
    }
    return {};
}

Verdict validate_array(const json& v, const json& s, const std::string& at) {
    const auto n = static_cast<long long>(v.size());
    if (s.contains("minItems") && n < s["minItems"].get<long long>())
        return fail(at + ": " + std::to_string(n) + " items, fewer than minItems " + s["minItems"].dump());
    if (s.contains("maxItems") && n > s["maxItems"].get<long long>())
        return fail(at + ": " + std::to_string(n) + " items, more than maxItems " + s["maxItems"].dump());
    if (s.contains("items"))
        for (size_t i = 0; i < v.size(); i++) {
            const Verdict sub = validate(v[i], s["items"], at + "[" + std::to_string(i) + "]");
            if (!sub.ok) return sub;
        }
    return {};
}

Verdict validate(const json& v, const json& s, const std::string& at) {
    if (!s.is_object()) return fail(at + ": the schema is not an object");
    for (const auto& item : s.items())
        if (!known_key(item.key()))
            return fail(at + ": the schema uses \"" + item.key() + "\", which this validator does not implement");
    if (s.contains("type")) {
        std::vector<std::string> types;
        if (s["type"].is_string()) types.push_back(s["type"].get<std::string>());
        else if (s["type"].is_array())
            for (const auto& t : s["type"]) types.push_back(t.get<std::string>());
        else
            return fail(at + ": type is neither a string nor a list");
        bool matched = false;
        for (const auto& t : types)
            matched = matched || (t == "object" && v.is_object()) || (t == "array" && v.is_array()) ||
                      (t == "string" && v.is_string()) || (t == "boolean" && v.is_boolean()) ||
                      (t == "null" && v.is_null()) || (t == "number" && v.is_number()) ||
                      (t == "integer" && v.is_number_integer());
        if (!matched) return fail(at + ": " + v.dump() + " is not " + s["type"].dump());
    }
    if (s.contains("enum")) {
        bool found = false;
        for (const auto& e : s["enum"]) found = found || e == v;
        if (!found) return fail(at + ": " + v.dump() + " is not one of " + s["enum"].dump());
    }
    if (v.is_string()) {
        const auto n = static_cast<long long>(v.get<std::string>().size());
        if (s.contains("minLength") && n < s["minLength"].get<long long>())
            return fail(at + ": " + std::to_string(n) + " characters, fewer than minLength");
        if (s.contains("maxLength") && n > s["maxLength"].get<long long>())
            return fail(at + ": " + std::to_string(n) + " characters, more than maxLength " + s["maxLength"].dump());
    }
    if (v.is_number()) {
        const double d = v.get<double>();
        if (s.contains("minimum") && d < s["minimum"].get<double>())
            return fail(at + ": " + v.dump() + " is below minimum " + s["minimum"].dump());
        if (s.contains("maximum") && d > s["maximum"].get<double>())
            return fail(at + ": " + v.dump() + " is above maximum " + s["maximum"].dump());
    }
    if (v.is_object()) return validate_object(v, s, at);
    if (v.is_array()) return validate_array(v, s, at);
    return {};
}

// ---- the GBNF -------------------------------------------------------------------------------------

struct Feed {
    bool alive = false;
    bool can_stop = false;
};
Feed feed(const onebit::npu::Grammar& g, const std::string& text) {
    onebit::npu::Grammar::State st = g.start();
    Feed r;
    r.alive = g.feed(st, text);
    r.can_stop = onebit::npu::Grammar::can_stop(st);
    return r;
}
bool accepts(const onebit::npu::Grammar& g, const std::string& text) {
    const Feed f = feed(g, text);
    return f.alive && f.can_stop;
}

// A subtask the inline checks below mutate, in the contract's key order. No ':' or ',' appears in its
// strings, so the whitespace check can rewrite the separators without touching a value.
json subtask(int i, const std::string& kind = "code", const std::string& goal = "change one thing") {
    return json{{"id", "s" + std::to_string(i)}, {"kind", kind}, {"goal", goal},
                {"inputs", json::array()},         {"deliverable", "build/out.txt"},
                {"acceptance", json{{"check", "test"}, {"arg", "true"}}},
                {"budget", json{{"tokens", 1000}, {"seconds", 60}}}};
}
std::string one(const json& sub) { return json{{"plan", json::array({sub})}}.dump(); }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::printf("usage: zaya_plan_test <zaya-plan.schema.json> <zaya-plan.gbnf> <cases-dir> <laya-models-pm.json>\n");
        return 2;
    }
    const std::string schema_path = argv[1], gbnf_path = argv[2], cases_dir = argv[3], table_path = argv[4];

    // 1. the schema parses, and uses no keyword this validator would ignore.
    json schema;
    try {
        schema = json::parse(read_file(schema_path));
    } catch (const std::exception& e) {
        check(std::string("the schema parses: ") + e.what(), false);
        return 1;
    }
    {
        std::vector<std::string> bad;
        std::function<void(const json&, const std::string&)> audit = [&](const json& s, const std::string& at) {
            if (!s.is_object()) return;
            for (const auto& item : s.items())
                if (!known_key(item.key())) bad.push_back(at + ": " + item.key());
            if (s.contains("properties"))
                for (const auto& p : s["properties"].items()) audit(p.value(), at + "." + p.key());
            if (s.contains("items")) audit(s["items"], at + "[]");
        };
        audit(schema, "$");
        check(bad.empty() ? "the schema uses only the keywords this validator implements"
                          : "the schema uses a keyword this validator does not implement: " + bad.front(),
              bad.empty());
    }
    const json plan_schema = schema.at("properties").at("plan");
    const json sub_schema = plan_schema.at("items");
    check("the schema bounds a plan at 8 subtasks", plan_schema.at("maxItems").get<long long>() == 8);
    check("the schema requires at least one subtask", plan_schema.at("minItems").get<long long>() == 1);
    check("the schema's kind enum is the 5-class roster",
          sub_schema.at("properties").at("kind").at("enum") ==
              json::array({"code", "plan", "tool", "answer", "retrieve"}));
    check("the schema's acceptance.check enum is the 5 checks an executor runs",
          sub_schema.at("properties").at("acceptance").at("properties").at("check").at("enum") ==
              json::array({"test", "file_exists", "file_parses", "diff_applies", "json_schema"}));

    // 2. the grammar compiles, and it accepts what a model writes.
    std::unique_ptr<onebit::npu::Grammar> grammar;
    try {
        grammar = std::make_unique<onebit::npu::Grammar>(read_file(gbnf_path));
        check("the grammar compiles", true);
    } catch (const std::exception& e) {
        check(std::string("the grammar compiles: ") + e.what(), false);
        return 1;
    }
    const onebit::npu::Grammar& g = *grammar;

    const std::string compact = one(subtask(1));
    check("the grammar accepts a compact plan", accepts(g, compact));
    {
        // The whitespace a model emits when it is not told otherwise: one space after each separator.
        std::string text;
        for (const char c : compact) {
            text += c;
            if (c == ':' || c == ',') text += ' ';
        }
        check("the grammar accepts a plan with one space after every separator", accepts(g, text));
        check("the grammar accepts a pretty-printed plan (indent 2)", accepts(g, json{{"plan", json::array({subtask(1)})}}.dump(2)));
    }
    check("the grammar refuses text after the object", !accepts(g, compact + " and that is the plan"));
    check("the grammar refuses text before the object", !accepts(g, "Here is the plan: " + compact));

    // 3. the corpus: every case gets the answer its `expect` field names.
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(cases_dir))
        if (e.path().extension() == ".json") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    check("the case corpus is not empty", !files.empty());
    int good = 0, bad = 0, grammar_only = 0;
    for (const auto& path : files) {
        const std::string name = path.filename().string();
        json doc;
        try {
            doc = json::parse(read_file(path.string()));
        } catch (const std::exception& e) {
            check(name + ": parses: " + e.what(), false);
            continue;
        }
        if (!doc.contains("why") || !doc.contains("expect") || !doc.contains("plan")) {
            check(name + ": has why/expect/plan", false);
            continue;
        }
        const std::string expect = doc["expect"];
        const json plan = doc["plan"];
        const std::string text = plan.dump();  // the compact text a model emits
        const Verdict v = validate(plan, schema, "$");
        const bool schema_ok = v.ok;
        const bool grammar_ok = accepts(g, text);
        if (expect == "accept") {
            check(name + ": both accept it" + (schema_ok ? "" : " (schema: " + v.why + ")"), schema_ok && grammar_ok);
            if (schema_ok && grammar_ok) good++;
        } else if (expect == "reject") {
            check(name + ": both refuse it (schema: " + (v.ok ? "accepted!" : v.why) + ")",
                  !schema_ok && !grammar_ok);
            if (!schema_ok && !grammar_ok) bad++;
        } else if (expect == "reject-grammar-only") {
            check(name + ": the schema allows it, the grammar refuses it (the tighter of the two)",
                  schema_ok && !grammar_ok);
            if (schema_ok && !grammar_ok) grammar_only++;
        } else {
            check(name + ": unknown expect \"" + expect + "\"", false);
        }
    }
    check("every good plan passed both: " + std::to_string(good), good == 3);
    check("every bad plan was refused by both: " + std::to_string(bad), bad == 8);
    check("one case is the grammar's own tighter bound: " + std::to_string(grammar_only), grammar_only == 1);

    // 4. the bounds themselves, so a widened grammar cannot pass by silence.
    {
        json eight = json::array();
        for (int i = 1; i <= 8; i++) eight.push_back(subtask(i));
        check("8 subtasks pass", accepts(g, json{{"plan", eight}}.dump()));
        eight.push_back(subtask(9));
        check("9 subtasks do not", !accepts(g, json{{"plan", eight}}.dump()));
        check("0 subtasks do not", !accepts(g, json{{"plan", json::array()}}.dump()));
    }
    for (const char* kind : {"code", "plan", "tool", "answer", "retrieve"})
        check(std::string("kind \"") + kind + "\" passes", accepts(g, one(subtask(1, kind))));
    check("a sixth kind does not", !accepts(g, one(subtask(1, "edit"))));
    for (const char* c : {"test", "file_exists", "file_parses", "diff_applies", "json_schema"}) {
        json s = subtask(1);
        s["acceptance"] = json{{"check", c}, {"arg", "docs/x.md"}};
        check(std::string("check \"") + c + "\" passes", accepts(g, one(s)));
    }
    {
        json s = subtask(1);
        s["acceptance"] = json{{"check", "compiles"}, {"arg", "docs/x.md"}};
        check("a sixth check does not", !accepts(g, one(s)));
    }
    check("a 400-character goal passes", accepts(g, one(subtask(1, "code", std::string(400, 'x')))));
    check("a 401-character goal does not", !accepts(g, one(subtask(1, "code", std::string(401, 'x')))));
    check("a goal with an escaped quote passes", accepts(g, one(subtask(1, "code", "run \"pytest -k laya\""))));
    {
        // A raw tab inside a string value: JSON forbids the byte, and so does the grammar's `plain` class.
        // json::dump() would escape it, so the text is built by hand - a model that emitted the byte raw is
        // exactly the case this refuses.
        std::string raw = compact;
        const std::string tab = "\t";
        raw.replace(raw.find("change one thing"), std::string("change one thing").size(), "change\tone thing");
        check("a raw control byte inside a string does not pass", !accepts(g, raw) && raw.find(tab) != std::string::npos);
    }
    {
        json s = subtask(1);
        s["inputs"] = json::array({"a", "b", "c", "d"});
        check("4 inputs pass", accepts(g, one(s)));
        s["inputs"] = json::array({"a", "b", "c", "d", "e"});
        check("5 inputs do not", !accepts(g, one(s)));
    }
    {
        json s = subtask(1);
        s["budget"] = json{{"tokens", 0}, {"seconds", 60}};
        check("a zero budget does not pass", !accepts(g, one(s)));
        s["budget"] = json{{"tokens", 999999}, {"seconds", 999999}};
        check("the largest budget passes", accepts(g, one(s)));
    }
    {
        json s = subtask(1);
        s["owner"] = "gpu-box";
        check("a key the contract does not name does not pass", !accepts(g, one(s)));
    }
    {
        json s = subtask(1);
        s["id"] = "t1";
        check("an id outside s1..s8 does not pass", !accepts(g, one(s)));
    }
    // 6. the rule neither checker can express: two subtasks with one id. Written down here so the
    // executor's uniqueness check has a reason, not a habit.
    {
        json plan = json{{"plan", json::array({subtask(1), subtask(1)})}};
        check("a repeated id passes both checkers, so the executor's uniqueness rule is not optional",
              validate(plan, schema, "$").ok && accepts(g, plan.dump()));
    }

    // 5. the roster: the table's classes are the schema's kinds, and the sharing is the sharing we mean.
    try {
        onebit::laya::ModelTable table = onebit::laya::load_model_table(table_path);
        json classes_json = json::array();
        for (const auto& [cls, desc] : table.classes) {
            (void)desc;
            classes_json.push_back(cls);
        }
        check("the table's classes are exactly the schema's kind enum",
              classes_json == sub_schema.at("properties").at("kind").at("enum"));
        check("the table has a row per class", table.rows.size() == table.classes.size());
        bool devices_ok = true;
        for (const auto& [cls, row] : table.rows) {
            (void)cls;
            devices_ok = devices_ok &&
                         (row.device == "npu" || row.device == "hrx" || row.device == "cpu" || row.device == "hybrid");
        }
        check("every row is on a known device", devices_ok);
        check("three backends for five classes", table.backends().size() == 3);
        check("plan and answer share the PM's backend",
              table.backend_index(table.pick("plan", 1.f)) == table.backend_index(table.pick("answer", 1.f)));
        check("tool shares it too: it runs no model, and the format has no null row",
              table.backend_index(table.pick("tool", 1.f)) == table.backend_index(table.pick("plan", 1.f)));
        check("code is its own backend (the coder model)",
              table.backend_index(table.pick("code", 1.f)) != table.backend_index(table.pick("plan", 1.f)));
        check("retrieve is its own backend (the long-text reader)",
              table.backend_index(table.pick("retrieve", 1.f)) != table.backend_index(table.pick("code", 1.f)) &&
                  table.backend_index(table.pick("retrieve", 1.f)) != table.backend_index(table.pick("plan", 1.f)));
        check("the table's default class is one of the roster", table.fallback == "answer");
        check("an empty class falls back to the PM answering", table.pick("", 1.f, nullptr).device == table.pick("answer", 1.f).device);
        check("the shipped table never falls back on confidence (min_confidence 0, as the game table)",
              table.min_confidence == 0.0f);
    } catch (const std::exception& e) {
        check(std::string("the model table loads: ") + e.what(), false);
    }

    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
