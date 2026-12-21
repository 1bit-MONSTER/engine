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
#pragma once

// arch_guard.h -- GGUF architectures that load at the pin but must not be placed on HRX by serve.
//
// engine#3847 (#3866 row), 2026-12-20: fork #749 added the `nemochonk` architecture (upstream llama.cpp #35028).
// It loads at pin 1c5a61d1, but HRX0 gave an intermittent wrong result: hrx_build run 50671227759 measured NMSE
// vs. CPU 6.34e-01 (CPU OK 0.00e+00, Mixed batch OK 0.00e+00, Roundtrip SKIP), while a fresh rerun of the same pin
// (run 50677050639) measured OK 6.18e-07 (Roundtrip SKIP). A known-fail line only quiets CI; serving a flaky
// HRX0 result would return wrong tokens intermittently. Until st-migrate root-causes the kernel fault, serve
// puts nemochonk on the CPU route (--device auto resolves to cpu), says so in the load line, and refuses an
// explicit HRX/hybrid launch naming the CPU route.

#include <string>

namespace onebit {

// True for the architectures serve must keep off HRX until the kernel fault is fixed.
inline bool hrx_arch_guard_cpu_only(const std::string & arch) {
    return arch == "nemochonk";
}

// True for every device string that runs or decodes on HRX: "hrx", "hybrid", and a role suffix ("hrx embedding").
inline bool hrx_arch_guard_vehicle(const std::string & device) {
    return device == "hrx" || device == "hybrid" || device.rfind("hrx ", 0) == 0 ||
           device.rfind("hybrid ", 0) == 0;
}

// The refusal for an explicit HRX/hybrid launch, or "" when arch is not guarded.
inline std::string hrx_arch_guard_refusal(const std::string & arch, const std::string & model) {
    if (!hrx_arch_guard_cpu_only(arch)) return "";
    return model + ": " + arch + " is not placed on HRX (intermittent HRX0 NMSE vs. CPU 6.34e-01 in run 50671227759, OK 6.18e-07 in rerun 50677050639 at pin 1c5a61d1; fork #749, "
           "engine#3847/#3866): HRX0 returns wrong logits, so serve keeps it on the CPU route; use --device cpu";
}

// Suffix appended to serve's load line when the guard places an architecture on the CPU route.
inline std::string hrx_arch_guard_load_label(const std::string & arch) {
    if (!hrx_arch_guard_cpu_only(arch)) return "";
    return " [CPU route: " + arch + " is not placed on HRX (intermittent HRX0 NMSE vs. CPU 6.34e-01 / rerun OK 6.18e-07; engine#3847/#3866)]";
}

}  // namespace onebit
