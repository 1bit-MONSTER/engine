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

// serve_watchdog_test: the two "the device is gone" classifiers of app/serve_watchdog.h, which decide
// that a backend is killed, or a serve process leaves and is reloaded:
//   - device_lost_line: the backend's own stderr (the HRX/llama-server path, engine TSVCHRX),
//   - npu_run_failed: the NPU runtime's failed-runlist exception (the in-process `1bit unified` path,
//     measured on the c22 board 2026-11-04: code 614 + ERT state 8, and the same process then answered
//     every later request with 614 while a fresh process answered 200).
// Device-free and model-free: the inputs are the messages those two paths actually produce.
#include "serve_watchdog.h"

#include <cstdio>
#include <string>

static int failures = 0;

static void expect_npu(bool want, const std::string& what) {
    const bool got = onebit::npu_run_failed(what);
    if (got != want) {
        ++failures;
        std::printf("FAIL npu_run_failed(%s) -> %d, want %d\n", what.c_str(), int(got), int(want));
    }
}

static void expect_line(bool want, const std::string& line) {
    const bool got = onebit::device_lost_line(line);
    if (got != want) {
        ++failures;
        std::printf("FAIL device_lost_line(%s) -> %d, want %d\n", line.c_str(), int(got), int(want));
    }
}

int main() {
    // The c22 board's message, verbatim from the SSE error frame of the failing chat request.
    expect_npu(true, "npu runtime: invalid call (code 614): state 8, run 0 of 28");
    // The match's second arm: the ERT state named in words (should the runtime spell it that way), under the
    // same prefix.
    expect_npu(true, "npu runtime: ERT_CMD_STATE_TIMEOUT, run 0 of 28");
    // A bare state, a bare code, or the string without the runtime's prefix is not this signal: the
    // classifier must not fire on a message that merely mentions a number.
    expect_npu(false, "invalid call (code 614): state 8, run 0 of 28");
    expect_npu(false, "npu runtime: state 8");
    expect_npu(false, "npu runtime: invalid call (code 500)");
    expect_npu(false, "token id out of range");
    expect_npu(false, "the NPU is busy with another request");
    expect_npu(false, "");

    // The backend-stderr classifier, unchanged, for contrast: a device-lost line from a GPU backend.
    expect_line(true, "ggml_hrx: DATA_LOSS; AMDGPU hardware exception");
    expect_line(true, "ErrorDeviceLost");
    expect_line(true, "vk::Device::waitForFences: ErrorDeviceLost");
    expect_line(false, "npu runtime: invalid call (code 614): state 8, run 0 of 28");
    expect_line(false, "");
    // engine#3626: loom-serve (IREE) after a MODE2 reset, verbatim from strixhalo 2026-11-28 16:27Z
    expect_line(true, "IREE HAL device event: driver_failure status=DATA_LOSS(15) source=device message=\"gpu.event_wait\"");
    // not on a bare word: a checksum or a parser message that says DATA_LOSS, or an event that is not a failure
    expect_line(false, "gguf: DATA_LOSS in a tensor checksum");
    expect_line(false, "IREE HAL device event: driver_failure status=UNAVAILABLE(14)");

    // engine#3626: the kernel log's reset line, at or after serve's start on the boot clock
    const std::string klog =
        "<6>[ 100.000000] amdgpu 0000:c5:00.0: amdgpu: GPU reset begin! Source: 3\n"           // before serve started
        "<3>[ 250.500000] amdgpu 0000:c5:00.0: [gfxhub] page fault (src_id:0 ring:24 vmid:8)\n"
        "<3>[ 252.000000] amdgpu 0000:c5:00.0: amdgpu: MES failed to respond to msg=REMOVE_QUEUE\n"
        "<4>[ 252.100000] amdgpu 0000:c5:00.0: amdgpu: GPU reset begin! Source: 3\n";
    auto expect_reset = [&](double since, const std::string& want_sub) {
        const std::string got = onebit::gpu_reset_in_klog(klog, since);
        const bool ok = want_sub.empty() ? got.empty() : got.find(want_sub) != std::string::npos;
        if (!ok) { ++failures; std::printf("FAIL gpu_reset_in_klog(since %.1f) -> [%s], want [%s]\n", since, got.c_str(), want_sub.c_str()); }
    };
    expect_reset(200.0, "MES failed to respond");   // the first such line after the start
    expect_reset(50.0, "[ 100.000000]");           // an earlier start sees the earlier reset first
    expect_reset(300.0, "");                        // nothing after 300 s
    expect_reset(0.0, "[ 100.000000]");
    // engine#3626 follow-up: blame a reset only if it was logged since the backend's last progress (the fixture's reset
    // is at 252 s). Serve started at 200 s throughout.
    auto expect_since = [&](double now, double idle, double want) {
        const double got = onebit::reset_blame_since(now, idle, 200.0);
        if (got != want) { ++failures; std::printf("FAIL reset_blame_since(now %.0f, idle %.0f) = %.1f, want %.1f\n", now, idle, got, want); }
    };
    expect_since(400.0, 120.0, 275.0);   // last progress at 280 s: the window opens 5 s before it
    expect_since(300.0, 500.0, 200.0);   // idle longer than serve has run: never before serve's start
    // the reset at 252 s: blamed when the backend stalled after it (last progress 250 s) ...
    expect_reset(onebit::reset_blame_since(380.0, 130.0, 200.0), "MES failed to respond");
    // ... not when the backend kept making progress after it (last progress 280 s): another process's reset.
    // With serve's start as the bound (before this follow-up) the same stall blamed it.
    expect_reset(onebit::reset_blame_since(400.0, 120.0, 200.0), "");
    expect_reset(200.0, "MES failed to respond");
    if (!onebit::gpu_reset_in_klog("", 0).empty() || !onebit::gpu_reset_in_klog("no brackets GPU reset begin\n", 0).empty()) {
        ++failures; std::printf("FAIL gpu_reset_in_klog on an empty / unstamped log\n");
    }

    // LineTail: a backend's last line with no newline is still a line once its stderr ends (cl-review on #4817):
    // finish() hands it back, and once only
    {
        onebit::LineTail t;
        const char a[] = "first\nE graph_reserve: failed to allocate compute buffers";
        const auto got = t.feed(a, sizeof a - 1);
        if (got.size() != 1 || got[0] != "first") { ++failures; std::printf("FAIL LineTail.feed returns completed lines only\n"); }
        const auto tail = t.finish();
        if (tail.size() != 1 || tail[0] != "E graph_reserve: failed to allocate compute buffers") {
            ++failures; std::printf("FAIL LineTail.finish returns the unterminated last line\n");
        }
        const auto last = t.last(2);
        if (last.size() != 2 || last[1] != "E graph_reserve: failed to allocate compute buffers") {
            ++failures; std::printf("FAIL LineTail.finish keeps the line in last()\n");
        }
        if (!t.finish().empty()) { ++failures; std::printf("FAIL LineTail.finish twice returns nothing the second time\n"); }
        onebit::LineTail e;
        const char b[] = "done\r\n";
        e.feed(b, sizeof b - 1);
        if (!e.finish().empty()) { ++failures; std::printf("FAIL LineTail.finish after a newline adds no empty line\n"); }
    }

    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("serve_watchdog: ok\n");
    return 0;
}
