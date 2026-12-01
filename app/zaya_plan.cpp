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

// The ZAYA plan contract as the engine reads it (app/zaya_plan.h, docs/zaya-plan.md).
#include "zaya_plan.h"

#include "zaya_plan_schema_default.h"

#include <functional>

namespace onebit::plan {

namespace {

// Keywords a schema object may carry: the annotations, and the constraints. Anything else is refused
// by name, so a constraint added to config/zaya-plan.schema.json cannot be silently unenforced here.
const std::vector<std::string> kSchemaKeys = {
    "$schema",  "$id",      "title",    "description", "type",     "enum",
    "minLength", "maxLength", "minimum", "maximum",     "minItems", "maxItems",
    "items",    "properties", "required", "additionalProperties"};

Verdict fail(const std::string& why) { return {false, why}; }

Verdict validate_object(const nlohmann::json& v, const nlohmann::json& s, const std::string& at) {
    const nlohmann::json props = s.value("properties", nlohmann::json::object());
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

Verdict validate_array(const nlohmann::json& v, const nlohmann::json& s, const std::string& at) {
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

// An id is a subtask's name: the eight slots the grammar allows.
bool is_id(const std::string& s) {
    return s.size() == 2 && s[0] == 's' && s[1] >= '1' && s[1] <= '8';
}

}  // namespace

const std::vector<std::string>& schema_keywords() { return kSchemaKeys; }

bool schema_keyword_known(const std::string& key) {
    for (const auto& k : kSchemaKeys)
        if (k == key) return true;
    return false;
}

std::vector<std::string> unknown_schema_keywords(const nlohmann::json& schema) {
    std::vector<std::string> bad;
    std::function<void(const nlohmann::json&, const std::string&)> audit = [&](const nlohmann::json& s, const std::string& at) {
        if (!s.is_object()) return;
        for (const auto& item : s.items())
            if (!schema_keyword_known(item.key())) bad.push_back(at + ": " + item.key());
        if (s.contains("properties") && s["properties"].is_object())
            for (const auto& p : s["properties"].items()) audit(p.value(), at + "." + p.key());
        if (s.contains("items")) audit(s["items"], at + "[]");
    };
    audit(schema, "$");
    return bad;
}

Verdict validate(const nlohmann::json& v, const nlohmann::json& s, const std::string& at) {
    if (!s.is_object()) return fail(at + ": the schema is not an object");
    for (const auto& item : s.items())
        if (!schema_keyword_known(item.key()))
            return fail(at + ": the schema uses \"" + item.key() + "\", which this validator does not implement");
    if (s.contains("type")) {
        std::vector<std::string> types;
        if (s["type"].is_string()) types.push_back(s["type"].get<std::string>());
        else if (s["type"].is_array())
            for (const auto& t : s["type"]) {
                if (!t.is_string()) return fail(at + ": type holds a non-string");
                types.push_back(t.get<std::string>());
            }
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

const Subtask* Plan::find(const std::string& id) const {
    for (const auto& t : tasks)
        if (t.id == id) return &t;
    return nullptr;
}

const char* default_schema_json() { return kDefaultPlanSchemaJson; }

nlohmann::json default_schema() { return nlohmann::json::parse(default_schema_json()); }

Verdict load(const nlohmann::json& document, const nlohmann::json& schema, Plan& out) {
    const Verdict v = validate(document, schema, "$");
    if (!v.ok) return v;
    Plan plan;
    std::vector<std::string> seen;
    const nlohmann::json& list = document.at("plan");
    for (size_t i = 0; i < list.size(); i++) {
        const auto& s = list[i];
        Subtask t;
        t.id = s.at("id").get<std::string>();
        t.kind = s.at("kind").get<std::string>();
        t.goal = s.at("goal").get<std::string>();
        t.deliverable = s.at("deliverable").get<std::string>();
        for (const auto& in : s.at("inputs")) t.inputs.push_back(in.get<std::string>());
        t.acceptance.check = s.at("acceptance").at("check").get<std::string>();
        t.acceptance.arg = s.at("acceptance").at("arg").get<std::string>();
        t.budget.tokens = s.at("budget").at("tokens").get<long long>();
        t.budget.seconds = s.at("budget").at("seconds").get<long long>();
        const std::string at = "$.plan[" + std::to_string(i) + "]";
        // The two rules the contract names as the executor's, because neither checker can express
        // them: no grammar has memory, and JSON Schema has no uniqueItems for one field of objects.
        for (const auto& prior : seen)
            if (prior == t.id) return fail(at + ".id: \"" + t.id + "\" is used twice; a subtask id names one subtask");
        for (size_t j = 0; j < t.inputs.size(); j++) {
            if (!is_id(t.inputs[j])) continue;  // a path, not a reference
            bool earlier = false;
            for (const auto& prior : seen) earlier = earlier || prior == t.inputs[j];
            if (!earlier)
                return fail(at + ".inputs[" + std::to_string(j) + "]: \"" + t.inputs[j] +
                            "\" is a subtask id that does not run before this one (a plan runs top to bottom)");
        }
        seen.push_back(t.id);
        plan.tasks.push_back(std::move(t));
    }
    out = std::move(plan);
    return {};
}

Verdict load(const nlohmann::json& document, Plan& out) { return load(document, default_schema(), out); }

}  // namespace onebit::plan
