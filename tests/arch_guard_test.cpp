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

// arch_guard (app/arch_guard.h): nemochonk loads at pin 1c5a61d1 but HRX0 gave an intermittent wrong result (NMSE vs. CPU 6.34e-01 FAIL in run 50671227759, OK 6.18e-07 in rerun 50677050639,
// engine#3847/#3866); serve keeps it on the CPU route and labels the load line.

#include "arch_guard.h"
#include <cstdio>
#include <string>

static int failures = 0;
static void expect(const char * what, bool got, bool want) {
    if (got != want) { ++failures; std::printf("FAIL %s: got %d want %d\n", what, int(got), int(want)); }
    else std::printf("PASS %s\n", what);
}
static void expect_text(const char * what, const std::string & got, const char * needle, bool want) {
    const bool has = got.find(needle) != std::string::npos;
    expect(what, has, want);
}

int main() {
    expect("nemochonk is CPU-only under the HRX guard", onebit::hrx_arch_guard_cpu_only("nemochonk"), true);
    expect("llama is not guarded", onebit::hrx_arch_guard_cpu_only("llama"), false);
    expect("prefix is not a match", onebit::hrx_arch_guard_cpu_only("nemochonk2"), false);
    expect("hrx is an HRX vehicle", onebit::hrx_arch_guard_vehicle("hrx"), true);
    expect("hybrid is an HRX vehicle", onebit::hrx_arch_guard_vehicle("hybrid"), true);
    expect("an hrx role is an HRX vehicle", onebit::hrx_arch_guard_vehicle("hrx embedding"), true);
    expect("cpu is not an HRX vehicle", onebit::hrx_arch_guard_vehicle("cpu"), false);
    expect("hrx2 is not an HRX vehicle", onebit::hrx_arch_guard_vehicle("hrx2"), false);

    const std::string why = onebit::hrx_arch_guard_refusal("nemochonk", "/models/nemochonk.gguf");
    expect_text("refusal names the model", why, "/models/nemochonk.gguf", true);
    expect_text("refusal names the architecture", why, "nemochonk", true);
    expect_text("refusal says not placed on HRX", why, "not placed on HRX", true);
    expect_text("refusal names the measured NMSE", why, "NMSE vs. CPU 6.34e-01", true);
    expect_text("refusal points at the CPU route", why, "--device cpu", true);
    expect("no refusal for llama", onebit::hrx_arch_guard_refusal("llama", "/m.gguf").empty(), true);

    const std::string label = onebit::hrx_arch_guard_load_label("nemochonk");
    expect_text("load label says CPU route", label, "CPU route", true);
    expect_text("load label names nemochonk", label, "nemochonk", true);
    expect_text("load label says not placed on HRX", label, "not placed on HRX", true);
    expect_text("load label names engine#3847", label, "engine#3847/#3866", true);
    expect("no load label for llama", onebit::hrx_arch_guard_load_label("llama").empty(), true);
    return failures == 0 ? 0 : 1;
}
