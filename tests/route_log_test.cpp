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

// The route decision record of `1bit serve --laya-models` (app/route_log.h) and the one field that
// makes a decision log usable as data: the classified state (engine#1313, docs/laya-models.md).
//
// A decision that carries `laya_class` but not the text Laya classified is a verdict with no
// evidence: it cannot become an `--eval` case and it cannot become fine-tune data, which is what
// item 3 of the issue asks for.  The state is therefore recorded, bounded, and its full length kept
// so a truncated state is visibly truncated rather than silently "the state".
// Header only: no model, no checkpoint, no device.
#include "route_log.h"

#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) failures++;
}

onebit::RouteDecision classified(const std::string& state) {
    onebit::RouteDecision d;
    d.id = 7;
    d.cls = d.laya_class = "reflex";
    d.confidence = 0.91f;
    d.model = "small-npu";
    d.device = "npu";
    d.router_ms = 12.5;
    d.state = onebit::bounded_state(state, d.state_len);
    return d;
}
}  // namespace

int main() {
    using nlohmann::json;

    // a step-sized state is kept whole, and the log says so
    {
        const std::string text = "A tree is in front of you. What do you do now?";
        const onebit::RouteDecision d = classified(text);
        check("a short state is kept verbatim", d.state == text);
        check("its full length is recorded", d.state_len == static_cast<long>(text.size()));
        const json j = d.to_json();
        check("to_json carries the state", j["state"] == text);
        check("to_json carries its length", j["state_len"] == static_cast<long>(text.size()));
        check("the verdict fields are unchanged next to it",
              j["class"] == "reflex" && j["laya_class"] == "reflex" && j["model"] == "small-npu" &&
                  j["device"] == "npu");
    }

    // a long prompt is bounded, and the reader can see that what it got is a prefix
    {
        const std::string text(onebit::kRouteStateMax + 1000, 'x');
        const onebit::RouteDecision d = classified(text);
        check("a long state is bounded to kRouteStateMax", d.state.size() == onebit::kRouteStateMax);
        check("the full length is still the full length", d.state_len == static_cast<long>(text.size()));
        const json j = d.to_json();
        check("to_json marks it as truncated (state_len > state.size())",
              j["state_len"].get<long>() > static_cast<long>(j["state"].get<std::string>().size()));
    }

    // exactly at the bound is not truncated -- an off-by-one here would silently clip real steps
    {
        const std::string text(onebit::kRouteStateMax, 'y');
        const onebit::RouteDecision d = classified(text);
        check("a state exactly at the bound is kept whole",
              d.state.size() == onebit::kRouteStateMax && d.state_len == static_cast<long>(text.size()));
    }

    // an empty state IS a decision (a request with no user message still gets classified): the fields
    // are present and say zero, which is different from "no state was recorded" below
    {
        const onebit::RouteDecision d = classified("");
        const json j = d.to_json();
        check("an empty classified state is recorded as empty, not as absent",
              j.contains("state") && j["state"] == "" && j["state_len"] == 0L);
    }

    // a pinned request was never a decision: no state, and no empty field pretending otherwise
    {
        onebit::RouteDecision d;
        d.id = 8;
        d.cls = "pinned";
        d.model = "small-npu";
        d.device = "npu";
        const json j = d.to_json();
        check("a pinned decision has no state field", !j.contains("state") && !j.contains("state_len"));
    }

    {   // engine#3743: the --laya-models /metrics carries each backend's loom-serve series (draft counters included)
        using onebit::backend_loom_series;
        // what a `1bit serve` child on the loom route answers: its own onebit_* series, then loom-serve's (hrx-system
        // e2c41a72 loom/src/loom/serve/server/http/metrics.c:118-149 shapes)
        const std::string loom_child =
            "# HELP onebit_up 1 while this 1bit serve runs; device names the route\n# TYPE onebit_up gauge\n"
            "onebit_up{device=\"loom\"} 1\n"
            "# HELP loom_serve_model_observation_total Source-defined cumulative work within this incarnation; unit "
            "identifies the value scale.\n"
            "# TYPE loom_serve_model_observation_total counter\n"
            "loom_serve_model_observation_total{model=\"Qwen/Qwen3.5-4B\",kind=\"text\",incarnation=\"1\",topic=\"text\","
            "schema=\"1\",field=\"draft_proposed_tokens\",unit=\"tokens\"} 300\n"
            "loom_serve_model_observation_total{model=\"Qwen/Qwen3.5-4B\",kind=\"text\",incarnation=\"1\",topic=\"text\","
            "schema=\"1\",field=\"draft_accepted_inputs\",unit=\"tokens\"} 210\n"
            "# HELP loom_serve_requests_total Requests.\r\n# TYPE loom_serve_requests_total counter\r\n"
            "loom_serve_requests_total 2\r\n";
        const std::string llama_child =
            "# HELP onebit_up x\n# TYPE onebit_up gauge\nonebit_up{device=\"hrx\"} 1\n"
            "# HELP llamacpp:prompt_tokens_total x\n# TYPE llamacpp:prompt_tokens_total counter\nllamacpp:prompt_tokens_total 9\n";
        const std::string out = backend_loom_series({{"qwen-small", loom_child}, {"coder", llama_child}});
        check("the draft counters come through, tagged with the backend",
              out.find("loom_serve_model_observation_total{backend=\"qwen-small\",model=\"Qwen/Qwen3.5-4B\"") != std::string::npos &&
              out.find("field=\"draft_proposed_tokens\",unit=\"tokens\"} 300\n") != std::string::npos &&
              out.find("field=\"draft_accepted_inputs\",unit=\"tokens\"} 210\n") != std::string::npos);
        check("a label-less sample gets a label set of its own (CR stripped)",
              out.find("loom_serve_requests_total{backend=\"qwen-small\"} 2\n") != std::string::npos &&
              out.find('\r') == std::string::npos);
        check("the children's own onebit_* and llama-server series are left out",
              out.find("onebit_up") == std::string::npos && out.find("llamacpp:") == std::string::npos);
        check("a llama-server-only body contributes nothing",
              backend_loom_series({{"coder", llama_child}}).empty() && backend_loom_series({}).empty());

        // two loom backends serving the same model id: one family group, HELP/TYPE once, two distinct samples
        const std::string two = backend_loom_series({{"a", loom_child}, {"b", loom_child}});
        auto count = [&](const std::string& needle) {
            size_t n = 0;
            for (size_t at = two.find(needle); at != std::string::npos; at = two.find(needle, at + 1)) ++n;
            return n;
        };
        check("HELP and TYPE once per family across backends",
              count("# HELP loom_serve_model_observation_total") == 1 && count("# TYPE loom_serve_model_observation_total") == 1);
        check("both backends' samples, kept apart by the backend label",
              count("draft_accepted_inputs") == 2 && count("{backend=\"a\"") == 3 && count("{backend=\"b\"") == 3);
        const size_t type_at = two.find("# TYPE loom_serve_model_observation_total");
        const size_t next_family = two.find("# HELP loom_serve_requests_total");
        check("a family's lines stay in one group (both backends' samples before the next family)",
              type_at < next_family && two.rfind("loom_serve_model_observation_total{", next_family) > type_at &&
              two.find("loom_serve_model_observation_total{", next_family) == std::string::npos);
        // the loom-benchmark parser (bench_common.draft_counters) keys on field="..." and reads the last token
        check("the bench's draft_counters() parse still finds both counters",
              [&] {
                  bool p = false, a = false;
                  size_t at = 0;
                  while (at < out.size()) {
                      size_t e = out.find('\n', at);
                      const std::string l = out.substr(at, e - at);
                      at = e + 1;
                      const std::string v = l.substr(l.rfind(' ') + 1);
                      if (l.find("field=\"draft_proposed_tokens\"") != std::string::npos) p = v == "300";
                      if (l.find("field=\"draft_accepted_inputs\"") != std::string::npos) a = v == "210";
                  }
                  return p && a;
              }());
        check("a quote in a backend alias is escaped", backend_loom_series({{"q\"x", loom_child}}).find("backend=\"q\\\"x\"") != std::string::npos);

        // loom-serve 0.3.0 also exports histograms (metrics.c:339-416: X_bucket{le}, X_sum, X_count under TYPE X
        // histogram). Their suffixed samples must stay under X, so the family keeps its HELP/TYPE and is one group.
        const std::string hist_child =
            "# HELP loom_serve_model_first_output_seconds Time to first output.\n"
            "# TYPE loom_serve_model_first_output_seconds histogram\n"
            "loom_serve_model_first_output_seconds_bucket{model=\"m\",le=\"0.5\"} 3\n"
            "loom_serve_model_first_output_seconds_bucket{model=\"m\",le=\"+Inf\"} 4\n"
            "loom_serve_model_first_output_seconds_sum{model=\"m\"} 1.75\n"
            "loom_serve_model_first_output_seconds_count{model=\"m\"} 4\n"
            "# HELP loom_serve_queue_count A gauge that merely ends in _count.\n"
            "# TYPE loom_serve_queue_count gauge\n"
            "loom_serve_queue_count 7\n";
        const std::string h = backend_loom_series({{"a", hist_child}, {"b", hist_child}});
        auto hcount = [&](const std::string& needle) {
            size_t n = 0;
            for (size_t at = h.find(needle); at != std::string::npos; at = h.find(needle, at + 1)) ++n;
            return n;
        };
        const size_t htype = h.find("# TYPE loom_serve_model_first_output_seconds histogram");
        const size_t hnext = h.find("# HELP loom_serve_queue_count");
        check("a histogram keeps its HELP/TYPE once across two backends",
              htype != std::string::npos && hcount("# TYPE loom_serve_model_first_output_seconds histogram") == 1 &&
              hcount("# HELP loom_serve_model_first_output_seconds ") == 1);
        check("all its _bucket/_sum/_count samples, both backends, sit in that one group",
              hcount("loom_serve_model_first_output_seconds_bucket{backend=") == 4 &&
              hcount("loom_serve_model_first_output_seconds_sum{backend=") == 2 &&
              hcount("loom_serve_model_first_output_seconds_count{backend=") == 2 && hnext != std::string::npos &&
              h.rfind("loom_serve_model_first_output_seconds_", hnext) > htype &&
              h.find("loom_serve_model_first_output_seconds_", hnext) == std::string::npos);
        check("no suffixed name becomes a family of its own (no TYPE-less group)",
              h.find("# TYPE loom_serve_model_first_output_seconds_bucket") == std::string::npos &&
              h.find("\nloom_serve_model_first_output_seconds_bucket{backend=\"a\",model=\"m\",le=\"+Inf\"} 4\n") != std::string::npos);
        check("a gauge whose name merely ends in _count keeps its own family",
              hcount("# TYPE loom_serve_queue_count gauge") == 1 && hcount("loom_serve_queue_count{backend=") == 2);
    }

    std::printf("%s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
