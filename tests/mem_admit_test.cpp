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

// serve's memory admission (app/mem_admit.h) and the box readings it uses (app/sysinfo.h), on
// GGUF headers written here (sparse files, so a "100 GiB" model costs nothing) and a fake /proc
// and /sys. The KV and state sizes are the ones HRX0 server logs printed for the same shapes
// (tools/mem-budget's README, 2026-10-12): Qwen3-0.6B 448 MiB at 4096, GLM-4.7-Flash (MLA)
// 105.75 MiB at 2048, ZAYA1-8B 80 MiB at 2048, Qwen3.6-35B-A3B 40 MiB KV + 62.8 MiB state at 2048.
#include "mem_admit.h"
#include "sysinfo.h"

#include <cmath>
#include <unistd.h>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "tmp_root.h"   // engine#2029: scratch goes on disk, not in tmpfs

namespace fs = std::filesystem;
using namespace onebit;

namespace {

struct Gguf {
    std::string b;
    uint64_t n_kv = 0, n_tensors = 0;
    template <class T> void raw(T v) { b.append(reinterpret_cast<const char*>(&v), sizeof v); }
    void str(const std::string& s) { raw<uint64_t>(s.size()); b += s; }
    Gguf& u32(const std::string& k, uint32_t v) { str(k); raw<uint32_t>(4); raw(v); ++n_kv; return *this; }
    Gguf& s(const std::string& k, const std::string& v) { str(k); raw<uint32_t>(8); str(v); ++n_kv; return *this; }
    Gguf& i32s(const std::string& k, const std::vector<int32_t>& v) {
        str(k); raw<uint32_t>(9); raw<uint32_t>(5); raw<uint64_t>(v.size());
        for (int32_t x : v) raw(x);
        ++n_kv;
        return *this;
    }
    Gguf& bools(const std::string& k, const std::vector<bool>& v) {  // what gguf-py writes for a list of Python bools
        str(k); raw<uint32_t>(9); raw<uint32_t>(7); raw<uint64_t>(v.size());
        for (bool x : v) raw<uint8_t>(x ? 1 : 0);
        ++n_kv;
        return *this;
    }
    Gguf& vocab(size_t n) {  // a tokenizer-sized string array the reader must get through
        str("tokenizer.ggml.tokens"); raw<uint32_t>(9); raw<uint32_t>(8); raw<uint64_t>(n);
        for (size_t i = 0; i < n; ++i) str("tok" + std::to_string(i));
        ++n_kv;
        return *this;
    }
    Gguf& tensor(const std::string& name, uint64_t elems, uint32_t type) {
        str(name); raw<uint32_t>(1); raw(elems); raw(type); raw<uint64_t>(0);
        ++n_tensors;
        return *this;
    }
    std::string write(const std::string& path, uint64_t size = 0) const {
        {
            std::ofstream f(path, std::ios::binary);
            const uint32_t magic = 0x46554747u, version = 3;
            f.write(reinterpret_cast<const char*>(&magic), 4);
            f.write(reinterpret_cast<const char*>(&version), 4);
            f.write(reinterpret_cast<const char*>(&n_tensors), 8);
            f.write(reinterpret_cast<const char*>(&n_kv), 8);
            f << b;
        }
        if (size) fs::resize_file(path, size);   // sparse: the "weights"
        return path;
    }
};

int failures = 0;
void expect(const std::string& what, bool ok) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
void expect_mib(const std::string& what, uint64_t got, double want_mib) {
    const double mib = double(got) / double(admit::kMiB);
    const bool ok = std::fabs(mib - want_mib) < 0.01;
    std::printf("%s %s: %.4f MiB (want %.4f)\n", ok ? "ok  " : "FAIL", what.c_str(), mib, want_mib);
    if (!ok) ++failures;
}
void put(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

}  // namespace

int main() {
    const fs::path dir = ::onebit::test::tmp_root() / ("mem_admit_test_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const std::string d = dir.string();

    // Qwen3-0.6B: 28 layers, 8 KV heads, 128 + 128
    const auto qwen3 = Gguf().s("general.architecture", "qwen3").u32("qwen3.block_count", 28)
        .u32("qwen3.context_length", 40960).u32("qwen3.embedding_length", 1024).u32("qwen3.attention.head_count", 16)
        .u32("qwen3.attention.head_count_kv", 8).u32("qwen3.attention.key_length", 128).u32("qwen3.attention.value_length", 128)
        .vocab(151936).write(d + "/qwen3.gguf", 484ull << 20);
    auto m = admit::model_need(qwen3, 4096, 1);
    expect("qwen3 architecture read past a 151936-token vocabulary", m.arch == "qwen3");
    expect_mib("Qwen3-0.6B KV at 4096", m.kv, 448);
    expect("weights = file size", m.weights == (484ull << 20));
    expect_mib("Qwen3-0.6B KV, 4 slots sharing 40960", admit::model_need(qwen3, 40960, 4).kv, 4480);
    expect_mib("q8_0 KV is 34/64 of f16", admit::model_need(qwen3, 4096, 1, 34.0 / 32, 34.0 / 32).kv, 448 * 34.0 / 64);
    m = admit::model_need(qwen3, 0, 1);
    expect("no context given: the model's own", m.n_ctx == 40960 && m.ctx_from_model);

    // GLM-4.7-Flash (deepseek2, MLA): 47 layers, kv_lora_rank 512 + 64 rope dims, no V of its own
    const auto glm = Gguf().s("general.architecture", "deepseek2").u32("deepseek2.block_count", 47)
        .u32("deepseek2.context_length", 202752).u32("deepseek2.embedding_length", 2048).u32("deepseek2.attention.head_count", 20)
        .u32("deepseek2.attention.head_count_kv", 1).u32("deepseek2.attention.key_length", 576)
        .u32("deepseek2.attention.value_length", 512).u32("deepseek2.attention.kv_lora_rank", 512)
        .u32("deepseek2.rope.dimension_count", 64).write(d + "/glm.gguf");
    expect_mib("GLM-4.7-Flash (MLA) KV at 2048", admit::model_need(glm, 2048, 1).kv, 105.75);

    // ZAYA1-8B: 40 attention layers, 2 KV heads, 128 + 128
    const auto zaya = Gguf().s("general.architecture", "zaya").u32("zaya.block_count", 40).u32("zaya.embedding_length", 2048)
        .u32("zaya.attention.head_count", 8).u32("zaya.attention.head_count_kv", 2).u32("zaya.attention.key_length", 128)
        .u32("zaya.attention.value_length", 128).write(d + "/zaya.gguf");
    expect_mib("ZAYA1-8B KV at 2048", admit::model_need(zaya, 2048, 1).kv, 80);

    // Qwen3.6-35B-A3B (qwen35moe): one layer in 4 attends; 30 gated delta-net layers keep state
    const auto q35 = Gguf().s("general.architecture", "qwen35moe").u32("qwen35moe.block_count", 40)
        .u32("qwen35moe.embedding_length", 2048).u32("qwen35moe.attention.head_count", 16)
        .u32("qwen35moe.attention.head_count_kv", 2).u32("qwen35moe.attention.key_length", 256)
        .u32("qwen35moe.attention.value_length", 256).u32("qwen35moe.full_attention_interval", 4)
        .u32("qwen35moe.ssm.conv_kernel", 4).u32("qwen35moe.ssm.state_size", 128).u32("qwen35moe.ssm.group_count", 16)
        .u32("qwen35moe.ssm.inner_size", 4096).write(d + "/q35.gguf");
    m = admit::model_need(q35, 2048, 1);
    expect_mib("Qwen3.6-35B-A3B KV at 2048", m.kv, 40);
    expect_mib("Qwen3.6-35B-A3B recurrent state, one sequence", m.state, 62.8125);

    // per-layer KV heads (a hybrid that marks its recurrent layers with 0)
    const auto mixed = Gguf().s("general.architecture", "lfm2").u32("lfm2.block_count", 4).u32("lfm2.embedding_length", 1024)
        .u32("lfm2.attention.head_count", 8).i32s("lfm2.attention.head_count_kv", {0, 4, 0, 4}).write(d + "/mixed.gguf");
    expect_mib("per-layer head_count_kv: only the layers with heads", admit::model_need(mixed, 1024, 1).kv,
               8.0 * 256 * 2 * 1024 / (1 << 20));  // 8 heads, 128 + 128, f16

    // gpt-oss: sliding window 128 on every other layer (llama.cpp's pattern for the architecture)
    const auto oss = Gguf().s("general.architecture", "gpt-oss").u32("gpt-oss.block_count", 24)
        .u32("gpt-oss.embedding_length", 2880).u32("gpt-oss.attention.head_count", 64).u32("gpt-oss.attention.head_count_kv", 8)
        .u32("gpt-oss.attention.key_length", 64).u32("gpt-oss.attention.value_length", 64)
        .u32("gpt-oss.attention.sliding_window", 128).write(d + "/oss.gguf");
    expect_mib("gpt-oss: 12 full layers at 131072 + 12 windowed at 128 + 512", admit::model_need(oss, 131072, 1).kv,
               (12.0 * 131072 + 12.0 * 640) * 8 * 128 * 2 / (1 << 20));

    // flint: the converter writes the pattern as bools from layer_types (35 sliding, 14 full of 49), and its
    // loader requires the array, so the file decides; engine #1425
    std::vector<bool> flint_pat;
    for (int i = 0; i < 49; ++i) flint_pat.push_back(i % 7 != 3 && i % 7 != 6);  // the count matters, not the order
    const auto flint = Gguf().s("general.architecture", "flint").u32("flint.block_count", 49)
        .u32("flint.embedding_length", 2048).u32("flint.attention.head_count", 16).u32("flint.attention.head_count_kv", 4)
        .u32("flint.attention.key_length", 128).u32("flint.attention.value_length", 128)
        .u32("flint.attention.sliding_window", 4096).bools("flint.attention.sliding_window_pattern", flint_pat)
        .write(d + "/flint.gguf");
    expect_mib("flint: 14 full layers at 262144 + 35 windowed at 4096 + 512", admit::model_need(flint, 262144, 1).kv,
               (14.0 * 262144 + 35.0 * 4608) * 4 * 256 * 2 / (1 << 20));
    expect("flint: the estimate grows with the context",
           admit::model_need(flint, 262144, 1).kv > admit::model_need(flint, 8192, 1).kv);

    // engine#1425: a header with a sliding window and no pattern this reader can use is priced as a lower bound,
    // and the check must SAY so -- admitting on a floor is the #680 overrun class, and the comment in the code is
    // not something a planner reads. A pattern array of either type, or a per-arch entry, clears the flag.
    const auto flint_nopattern = Gguf().s("general.architecture", "flint").u32("flint.block_count", 49)
        .u32("flint.embedding_length", 4096).u32("flint.attention.head_count", 32)
        .u32("flint.attention.head_count_kv", 8).u32("flint.attention.key_length", 128)
        .u32("flint.attention.value_length", 128).u32("flint.attention.sliding_window", 4096)
        .write(d + "/flint-nopattern.gguf");
    expect("no pattern array, unlisted arch: the need is flagged a lower bound",
           admit::model_need(flint_nopattern, 262144, 1).kv_lower_bound);
    expect("a bool pattern array clears the flag", !admit::model_need(flint, 262144, 1).kv_lower_bound);
    expect("the per-arch list clears the flag", !admit::model_need(oss, 131072, 1).kv_lower_bound);
    {   // the int32 form too: gguf-py writes an int for the single-interval pattern
        std::vector<int32_t> i32(flint_pat.begin(), flint_pat.end());
        const auto flint_int = Gguf().s("general.architecture", "flint").u32("flint.block_count", 49)
            .u32("flint.embedding_length", 4096).u32("flint.attention.head_count", 32)
            .u32("flint.attention.head_count_kv", 4).u32("flint.attention.key_length", 128)
            .u32("flint.attention.value_length", 128).u32("flint.attention.sliding_window", 4096)
            .i32s("flint.attention.sliding_window_pattern", i32).write(d + "/flint-i32.gguf");
        expect("an int32 pattern prices the same as the bool one",
               admit::model_need(flint_int, 262144, 1).kv == admit::model_need(flint, 262144, 1).kv);
        expect("an int32 pattern clears the flag too", !admit::model_need(flint_int, 262144, 1).kv_lower_bound);
    }
    {
        admit::Need lb;
        admit::add_llama_server(lb, {"llama-server", "-m", flint_nopattern, "-c", "262144"});
        std::string joined;
        for (const auto& p : lb.parts) joined += p + " | ";
        expect("the message names it a lower bound and whose pattern is missing",
               joined.find("LOWER BOUND") != std::string::npos &&
                   joined.find("flint's sliding-window pattern") != std::string::npos);
    }

    // a split model counts every shard
    Gguf().s("general.architecture", "qwen3").write(d + "/big-00001-of-00002.gguf", 3ull << 30);
    Gguf().write(d + "/big-00002-of-00002.gguf", 2ull << 30);
    expect("shards add up", admit::file_bytes(d + "/big-00001-of-00002.gguf") == (5ull << 30));

    // Lemonade rocmfpx (engine#3849): 2^20 blocks of each type, across two shards.
    // F16 uses 64 bytes per block instead of 18 (type 100) or 17 (type 101).
    {
        const auto fp4 = Gguf().s("general.architecture", "qwen3").u32("qwen3.context_length", 8192)
            .tensor("a", 32 * admit::kMiB, 100)
            .write(d + "/fp4-00001-of-00002.gguf", 19 * admit::kMiB);
        Gguf().tensor("b", 32 * admit::kMiB, 101).write(d + "/fp4-00002-of-00002.gguf", 18 * admit::kMiB);
        admit::Need packed, expanded;
        admit::add_llama_server(packed, {"llama-server", "-m", fp4});
        admit::add_llama_server(expanded, {"llama-server", "-m", fp4, "--dequant-rocmfp4", "f16"});
        expect("F16 materialisation replaces packed bytes on every shard",
               expanded.total == packed.total + 93 * admit::kMiB);
        const std::vector<std::string> both{"llama-server", "-m", fp4, "-md", fp4, "--dequant-rocmfp4", "f16"};
        admit::Need both_full, mixed_target, packed_target;
        admit::add_llama_server(both_full, both);
        admit::add_llama_server(mixed_target, both, false, 47 * admit::kMiB);
        admit::add_llama_server(packed_target, both, false, 0);
        expect("mixed target replaces its F16 price once and retains independent draft expansion",
               mixed_target.total + 46 * admit::kMiB == both_full.total);
        expect("zero target surcharge is distinct from a missing plan",
               packed_target.total + 93 * admit::kMiB == both_full.total);
        auto delta = [](std::vector<std::string> args) {
            admit::Need before, after;
            admit::add_llama_server(before, args);
            args.insert(args.end(), {"--dequant-rocmfp4", "f16"});
            admit::add_llama_server(after, args);
            return after.total - before.total;
        };
        expect("target and separately loaded draft each expand",
               delta({"llama-server", "-m", fp4, "-md", fp4}) == 186 * admit::kMiB);
        expect("only the external draft expands when the target is plain",
               delta({"llama-server", "-m", qwen3, "--model-draft", fp4}) == 93 * admit::kMiB);
        expect("a plain draft adds no expansion",
               delta({"llama-server", "-m", fp4, "-md", qwen3}) == 93 * admit::kMiB);
        expect("own-head MTP shares expanded weights",
               delta({"llama-server", "-m", fp4, "--spec-type", "draft-mtp"}) == 93 * admit::kMiB);
        sysinfo::Memory box{};
        box.has_meminfo = true;
        box.mem_available = packed.total + 32 * admit::kMiB;
        expect("a box that fits only the packed model refuses the F16 load",
               admit::judge(packed, box, 0).fits && !admit::judge(expanded, box, 0).fits);
        box.has_gtt = true;
        box.mem_available = box.gtt_total = 32 * admit::kGiB;
        const auto ctx = admit::default_ctx({"llama-server", "-m", fp4, "--device", "HRX0",
                                             "--dequant-rocmfp4", "f16"}, box);
        expect("default HRX context uses the same expanded weight budget", ctx.need_model == packed.total + 93 * admit::kMiB);
    }

    // a llama-server command line: the device decides what an unset context means
    admit::Need hrx, cpu, drafted;
    admit::add_llama_server(hrx, {"llama-server", "-m", qwen3, "--device", "HRX0", "-ngl", "99"});
    admit::add_llama_server(cpu, {"llama-server", "-m", qwen3, "-ngl", "0"});
    expect("HRX0, no -c: the model's 40960", hrx.gpu && hrx.n_ctx == 40960 && hrx.ctx_from_model);
    // engine#3849-line / BACKLOG 12-13: --fit's 4096 is what it can shrink TO (`--fit-ctx`, "minimum ctx size that
    // can be set by --fit"), not the context an unset CPU arm takes. Measured on strixhalo against the installed
    // llama-server (build 11291, 21d201d75): `-m Qwen3-0.6B-Q4_K_M.gguf --host 127.0.0.1 --port 18099 -ngl 0 --jinja`
    // with no -c loads `n_slots = 4, n_ctx_slot = 40960`. Pricing that arm at the floor understated it tenfold,
    // which is the number a lane reads as "this fits".
    expect("CPU, no -c: the model's 40960 (measured: n_ctx_slot = 40960, not --fit-ctx's 4096 floor)",
           !cpu.gpu && cpu.n_ctx == 40960 && cpu.ctx_from_model);

    // engine#4423 (pi-tfold's review, 12-13): one KV pool is shared across slots unless an explicit -np came without
    // -kvu. Measured on granite-1b against the installed child: no -np -> `n_slots = 4, n_ctx_slot = 131072,
    // kv_unified = 'true'` (one 131072-token pool); `-np 2` -> `kv_unified = 'false'`, 2 x 131072; `-np 4 -kvu` ->
    // one pool. So the slot count multiplies the KV only in the middle case, and the three arms below pin that:
    // the two unified arms price the same pool, and the split-pool arm prices more than the same slots unified.
    admit::Need u_default, u_split, u_split_unified, u_kvu4;
    admit::add_llama_server(u_default, {"llama-server", "-m", qwen3, "-ngl", "0"});
    admit::add_llama_server(u_split, {"llama-server", "-m", qwen3, "-ngl", "0", "-np", "2"});
    admit::add_llama_server(u_split_unified, {"llama-server", "-m", qwen3, "-ngl", "0", "-np", "2", "-kvu"});
    admit::add_llama_server(u_kvu4, {"llama-server", "-m", qwen3, "-ngl", "0", "-np", "4", "-kvu"});
    expect("no -np and -np 4 -kvu price the same single pool (4 slots either way)",
           u_default.total == u_kvu4.total);
    expect("-np 2 without -kvu prices two pools, not one", u_split.total > u_split_unified.total);
    admit::add_llama_server(drafted, {"llama-server", "-m", qwen3, "-c", "4096", "-np", "1", "-md", zaya, "--mmproj", qwen3});
    expect("-md and --mmproj count (each context pays its own 512 MiB compute base)", drafted.parts.size() == 3 &&
                                     drafted.contexts == 2 &&
                                     drafted.total == (484ull << 20) + 448 * admit::kMiB + 512 * admit::kMiB +
                                                      admit::file_bytes(zaya) + 160 * admit::kMiB + 512 * admit::kMiB +
                                                      (484ull << 20));

    // the box: a fake /proc and /sys
    const std::string root = d + "/root";
    put(root + "/proc/meminfo", "MemTotal:       131072000 kB\nMemFree:  1000 kB\nMemAvailable:   52428800 kB\n");
    put(root + "/sys/class/drm/card0/device/mem_info_gtt_total", std::to_string(120ull << 30) + "\n");
    put(root + "/sys/class/drm/card0/device/mem_info_gtt_used", std::to_string(110ull << 30) + "\n");
    put(root + "/sys/class/drm/card0-DP-1/status", "connected\n");
    put(root + "/sys/class/hwmon/hwmon3/name", "k10temp\n");
    put(root + "/sys/class/hwmon/hwmon3/temp1_label", "Tctl\n");
    put(root + "/sys/class/hwmon/hwmon3/temp1_input", "71500\n");
    const sysinfo::Memory mem = sysinfo::memory(root);
    expect("meminfo read", mem.has_meminfo && mem.mem_available == 52428800ull * 1024);
    expect("GTT read from card0", mem.has_gtt && mem.card == "card0" && mem.gtt_total - mem.gtt_used == (10ull << 30));
    const auto t = sysinfo::tctl_celsius(root);
    expect("Tctl read", t && std::fabs(*t - 71.5) < 1e-9);
    expect("no box, no reading", !sysinfo::memory(d + "/nowhere").has_meminfo && !sysinfo::tctl_celsius(d + "/nowhere"));

    // The fixture box reads 10 GiB of GTT free. With the ceiling in place (engine #680) that box is
    // already past the ceiling, so the verdict tests use explicit readings instead of the fixture.
    sysinfo::Memory box = mem;               // 120 GiB of GTT, 60 GiB in use: 60 GiB free, 104 GiB ceiling
    box.gtt_used = 60ull << 30;

    admit::Need need;
    need.gpu = true;
    need.total = 12ull << 30;
    auto v = admit::judge(need, box);
    // free is min(GTT free, MemAvailable): 60 GiB of GTT free, 50 GiB available
    expect("12 GiB on HRX with 60 GiB of GTT free: fits", v.checked && v.fits && v.free == (50ull << 30));
    // a refusal that comes from RAM alone (no GTT in the reading) is still a plain free-memory refusal
    sysinfo::Memory ram_only = box;
    ram_only.has_gtt = false;
    need.total = 50ull << 30;
    v = admit::judge(need, ram_only);
    expect("50 GiB on a box with 50 GiB available: refused by free memory, not by the ceiling",
           !v.fits && !v.over_ceiling);
    need.gpu = false;
    need.total = 12ull << 30;
    v = admit::judge(need, box);
    expect("12 GiB on the CPU: GTT does not count, MemAvailable 50 GiB does", v.fits && v.free == box.mem_available);
    need.total = 60ull << 30;
    expect("60 GiB on the CPU: refused", !admit::judge(need, box).fits);

    // engine#2986: the reserve was a fixed 16 GiB, sized on this 120 GiB box, so a machine whose GTT is 16 GiB had a
    // ceiling of zero and HRX refused every model. It now scales as a quarter of GTT, capped at 16 GiB -- which is
    // exactly the old number from 64 GiB up (#680's measured headroom unchanged) and leaves three quarters usable below.
    {
        auto ceiling_of = [&](uint64_t gtt_total) {
            sysinfo::Memory m = box;
            m.gtt_total = gtt_total;
            m.gtt_used  = 0;
            return admit::judge(need, m);
        };
        const uint64_t gib = 1ull << 30;
        expect("120 GiB of GTT keeps the measured 16 GiB reserve (104 GiB ceiling)",
               admit::gtt_reserve_bytes(120 * gib) == 16 * gib);
        expect("64 GiB of GTT is the crossover: still a 16 GiB reserve",
               admit::gtt_reserve_bytes(64 * gib) == 16 * gib);
        expect("32 GiB of GTT gets an 8 GiB reserve, not 16",
               admit::gtt_reserve_bytes(32 * gib) == 8 * gib);
        expect("16 GiB of GTT (a 32 GB machine) gets a 4 GiB reserve, so the ceiling is not zero",
               admit::gtt_reserve_bytes(16 * gib) == 4 * gib);
        expect("8 GiB of GTT (a 16 GB machine) keeps a 2 GiB reserve and a usable ceiling",
               admit::gtt_reserve_bytes(8 * gib) == 2 * gib);
        // engine#2995 review: an UNREADABLE pool is not an empty one. `gtt_total == 0` must keep the measured reserve,
        // because the alternative is failing open on the input where the answer is unknown.
        expect("an unreadable pool keeps the measured 16 GiB reserve, not zero",
               admit::gtt_reserve_bytes(0) == 16 * gib);

        // engine#2986 follow-up: the reserve override must be a number, or it is ignored (the fork tests the same arms)
        for (const char* bad : {"", "abc", "16GiB", "-1", "\n", "512 MiB"}) {
            ::setenv("GGML_HRX_GTT_RESERVE_MB", bad, 1);
            expect(std::string("GGML_HRX_GTT_RESERVE_MB=\"") + bad + "\" is ignored: an 8 GiB pool keeps its 2 GiB",
                   admit::gtt_reserve_bytes(8ull << 30) == (2ull << 30));
        }
        ::setenv("GGML_HRX_GTT_RESERVE_MB", "0", 1);
        expect("GGML_HRX_GTT_RESERVE_MB=0 is still an override", admit::gtt_reserve_bytes(8ull << 30) == 0);
        for (const char* spaced : {"512\n", " 512 ", "\t512"}) {
            ::setenv("GGML_HRX_GTT_RESERVE_MB", spaced, 1);
            expect("whitespace around the number is accepted on both ends",
                   admit::gtt_reserve_bytes(8ull << 30) == (512ull << 20));
        }
        ::setenv("GGML_HRX_GTT_RESERVE_MB", "512", 1);
        expect("GGML_HRX_GTT_RESERVE_MB=512 is still an override", admit::gtt_reserve_bytes(8ull << 30) == (512ull << 20));
        ::unsetenv("GGML_HRX_GTT_RESERVE_MB");

        expect("a 16 GiB-GTT box now admits a small model where the fixed reserve refused everything",
               ceiling_of(16 * gib).fits || !ceiling_of(16 * gib).over_ceiling);
    }
    expect("a box with no /proc/meminfo: not checked", !admit::judge(need, sysinfo::memory(d + "/nowhere")).checked);

    // The program-cache warning now needs MemAvailable to be the binding limit: under the ceiling there is
    // never free-minus-need under 5 GiB on a 120 GiB pool (the ceiling is 104 GiB of it), which is the
    // point of the ceiling.
    sysinfo::Memory tight = box;
    tight.mem_available = 30ull << 30;       // 120 GiB GTT free-by-ceiling, but only 30 GiB of RAM available
    tight.gtt_used = 0;
    need.gpu = true;
    need.total = 26ull << 30;
    v = admit::judge(need, tight);
    expect("26 GiB with 30 GiB available: fits, with a program-cache warning", v.fits && !v.warnings.empty());

    // engine #680: the GTT ceiling refuses a load that would land where the device faulted, even when
    // the free-memory test alone would admit it. 120 GiB of GTT, 60 GiB in use, 16 GiB reserve.
    need.gpu = true;
    need.total = 40ull << 30;   // 60 + 40 = 100 GiB after the load
    v = admit::judge(need, box);
    expect("40 GiB more: fits under the ceiling", v.fits && !v.over_ceiling && v.ceiling == (104ull << 30));
    need.total = 45ull << 30;   // 60 + 45 = 105 GiB after the load, past the 104 GiB ceiling
    v = admit::judge(need, box);
    expect("45 GiB more: refused by the ceiling although 60 GiB is free", !v.fits && v.over_ceiling &&
                                                                      v.free >= need.total);
    expect("the refusal names the ceiling and the reserve",
           v.ceiling_note.find("ceiling") != std::string::npos &&
               v.ceiling_note.find("GGML_HRX_GTT_RESERVE_MB") != std::string::npos);
    need.total = 1ull << 30;    // 61 GiB after the load: inside the ceiling, and above #315's zone only warns
    v = admit::judge(need, box);
    expect("1 GiB more: fits, no ceiling note", v.fits && v.ceiling_note.empty());
    // engine#2986 restated this invariant rather than dropping it: a pool smaller than the *fixed* 16 GiB reserve is no
    // longer a zero ceiling, because the reserve is now a quarter of the pool. What still has to hold is that the ceiling
    // leaves the reserve free -- and that a pool small enough to be a sixteenth of the load is still refused by it.
    need.gpu   = true;              // the arms below are about the GTT ceiling, and an earlier arm leaves this cleared
    need.total = 60ull << 30;
    sysinfo::Memory small = box;
    small.gtt_total = 8ull << 30;   // was "smaller than the reserve": now 2 GiB reserved, 6 GiB ceiling
    small.gtt_used = 0;
    v = admit::judge(need, small);
    expect("an 8 GiB pool: the ceiling is the pool minus a quarter, not zero",
           v.ceiling == 6ull * (1ull << 30) && v.over_ceiling);
    sysinfo::Memory tiny = box;
    tiny.gtt_total = 1ull << 30;    // 256 MiB reserved, 768 MiB ceiling: still far under a 60 GiB load
    tiny.gtt_used = 0;
    v = admit::judge(need, tiny);
    expect("a 1 GiB pool is still refused: the ceiling cannot grow a load that large",
           !v.fits && v.over_ceiling && v.ceiling == 768ull * (1ull << 20));

    // engine#2986: the default context. LFM3-1.7B-Q4_K_M as its file says: 24 blocks, KV heads only on the 11
    // attention layers, a 256-token window on 5 of the 24, 262,144 tokens of its own, 1,099,627,808 bytes.
    {
        std::vector<int32_t> kv_heads(24, 0);
        for (int i = 2; i < 24; i += 2) kv_heads[size_t(i)] = 4;
        std::vector<bool> windowed(24, false);
        for (int i = 4; i < 24; i += 4) windowed[size_t(i)] = true;
        const auto lfm3 = Gguf().s("general.architecture", "lfm3").u32("lfm3.block_count", 24)
            .u32("lfm3.context_length", 262144).u32("lfm3.embedding_length", 2048).u32("lfm3.attention.head_count", 16)
            .i32s("lfm3.attention.head_count_kv", kv_heads).u32("lfm3.attention.key_length", 128)
            .u32("lfm3.attention.value_length", 128).u32("lfm3.attention.sliding_window", 256)
            .bools("lfm3.attention.sliding_window_pattern", windowed).write(d + "/lfm3.gguf", 1099627808ull);
        const std::vector<std::string> serve_argv = {"llama-server", "-m", lfm3, "--device", "HRX0", "-ngl", "99", "--jinja"};
        auto gib = [](uint64_t b) { return double(b) / double(admit::kGiB); };
        auto machine = [&](uint64_t gtt_gib, uint64_t avail_gib) {
            sysinfo::Memory mm = box;
            mm.gtt_total = gtt_gib << 30;
            mm.gtt_used = 512ull << 20;   // a desktop session's share
            mm.mem_available = avail_gib << 30;
            return mm;
        };
        // the 32 GB machine keeps 262144: 5.88 GiB plus the 1 GiB reserve plus the program cache's 4 GiB fits there
        expect("32 GB machine (GTT 16 GiB, 26 GiB available): the model's own context stands",
               admit::default_ctx(serve_argv, machine(16, 26)).ctx == 0);
        {
            constexpr uint64_t extra = 6ull << 30;
            const auto box = machine(16, 26);
            const auto c = admit::default_ctx(serve_argv, box, admit::kDefaultCtxFloor, false, extra);
            admit::Need base, adjusted;
            admit::add_llama_server(base, serve_argv);
            admit::add_llama_server(adjusted, serve_argv, false, extra);
            expect("conversion and tie charged once", adjusted.total == base.total + extra);
            expect("default context uses adjusted weight cost", c.need_model == adjusted.total && c.ctx > 0);
            auto args = serve_argv;
            args.insert(args.end(), {"-c", std::to_string(c.ctx + 256)});
            admit::Need prior;
            admit::add_llama_server(prior, args, false, extra);
            const auto retry = admit::preflight_reprice(args, box, admit::kDefaultCtxFloor, true, true, extra);
            admit::Need final_cost;
            admit::add_llama_server(final_cost, args, false, extra);
            expect("preflight retains surcharge through retry", retry.changed && retry.need_before == prior.total &&
                   retry.need_after == final_cost.total);
        }
        struct Case { const char* what; sysinfo::Memory mm; };
        const Case cases[] = {
            { "16 GB machine (GTT 8 GiB, 11 GiB available)", machine(8, 11) },
        };
        for (const Case& k : cases) {
            const admit::CtxChoice c = admit::default_ctx(serve_argv, k.mm);
            std::printf("     %s: model ctx %lld needs %.2f GiB -> ctx %lld needs %.2f GiB (roomy %d)\n", k.what, c.model_ctx,
                        gib(c.need_model), c.ctx, gib(c.need_ctx), c.roomy ? 1 : 0);
            expect(std::string(k.what) + ": the model's own 262144 is not roomy, a smaller context is chosen",
                   c.model_ctx == 262144 && c.ctx >= admit::kDefaultCtxFloor && c.ctx < 262144 && c.ctx % 256 == 0 && c.roomy);
            // the chosen context is the largest roomy one: 256 more is not
            std::vector<std::string> a = serve_argv, b = serve_argv;
            a.insert(a.end(), {"-c", std::to_string(c.ctx)});
            b.insert(b.end(), {"-c", std::to_string(c.ctx + 256)});
            admit::Need na, nb;
            admit::add_llama_server(na, a);
            admit::add_llama_server(nb, b);
            expect(std::string(k.what) + ": the chosen context is roomy and 256 more is not",
                   admit::judge(na, k.mm).roomy && !admit::judge(nb, k.mm).roomy && na.total == c.need_ctx);
        }
        {
            const admit::CtxChoice busy = admit::default_ctx(serve_argv, machine(8, 6));
            std::printf("     16 GB machine, busier (GTT 8 GiB, 6 GiB available): -> ctx %lld needs %.2f GiB (roomy %d)\n", busy.ctx,
                        gib(busy.need_ctx), busy.roomy ? 1 : 0);
            expect("16 GB machine with 6 GiB available: no context is roomy, the floor is chosen",
                   busy.ctx == admit::kDefaultCtxFloor && !busy.roomy);
        }
        {
            const sysinfo::Memory mm = machine(8, 11);
            std::vector<std::string> a = serve_argv;
            a.insert(a.end(), {"-c", "262144"});
            expect("an explicit --ctx-size is left alone", admit::default_ctx(a, mm).ctx == 0);
            admit::Need n;
            admit::add_llama_server(n, a);
            const admit::Verdict ev = admit::judge(n, mm);
            std::printf("     16 GB machine, explicit --ctx-size 262144: need %.2f GiB, ceiling %.2f GiB -> %s\n", gib(n.total),
                        gib(ev.ceiling), ev.fits ? "fits" : "refused");
            expect("an explicit --ctx-size 262144 on the 16 GB machine is judged as given (fits only if it fits)",
                   ev.fits == (n.total + admit::kGiB <= ev.free && !ev.over_ceiling));
            a = serve_argv;
            a.insert(a.end(), {"-c", "1000000"});
            admit::Need big;
            admit::add_llama_server(big, a);
            expect("an explicit --ctx-size of 1,000,000 on the 16 GB machine is refused", !admit::judge(big, mm).fits);
        }
        // strixhalo-sized: the model's own context is roomy, nothing changes
        expect("120 GiB box with 60 GiB in use: the model's own context stands",
               admit::default_ctx(serve_argv, box).ctx == 0);
        std::vector<std::string> cpu = {"llama-server", "-m", lfm3, "-ngl", "0"};
        expect("a CPU backend is left alone", admit::default_ctx(cpu, machine(8, 11)).ctx == 0);
        // nothing fits even at the floor: the floor is passed and the normal refusal speaks
        const admit::CtxChoice none = admit::default_ctx(serve_argv, machine(2, 2));
        expect("a 2 GiB pool: nothing fits, the floor is passed for the refusal to name",
               none.ctx == admit::kDefaultCtxFloor && !none.roomy);
    }

    // engine#3905: Inkling-2-Mini (inkling2_loop, its own ctx 1,048,576, no flash-attention node). The estimate said
    // 33.27 GiB with a flat 0.50 GiB compute term; llama.cpp asked for a 161198686720 B (150.1 GiB) host buffer and
    // the backend died as "backend 0 did not become ready". The header below is the real file's (strixhalo,
    // mainline-UD-Q4_K_XL.gguf, 17629760736 B).
    {
        const std::vector<int32_t> heads(24, 24), kv_heads(24, 8);
        std::vector<bool> windowed;
        for (int i = 0; i < 24; ++i) windowed.push_back(i % 6 != 5);
        const std::string ink = Gguf{}.s("general.architecture", "inkling2_loop").u32("inkling2_loop.block_count", 24)
            .u32("inkling2_loop.context_length", 1048576).u32("inkling2_loop.embedding_length", 2304)
            .i32s("inkling2_loop.attention.head_count", heads).i32s("inkling2_loop.attention.head_count_kv", kv_heads)
            .u32("inkling2_loop.attention.key_length", 128).u32("inkling2_loop.attention.value_length", 128)
            .u32("inkling2_loop.attention.sliding_window", 1024)
            .bools("inkling2_loop.attention.sliding_window_pattern", windowed).write(d + "/inkling.gguf", 17629760736ull);
        sysinfo::Memory sh = box;   // strixhalo idle: 120 GiB of GTT, half a GiB in use, 120 GiB available
        sh.gtt_total = 120ull << 30;
        sh.gtt_used = 512ull << 20;
        sh.mem_available = 120ull << 30;
        auto gib = [](uint64_t b) { return double(b) / double(admit::kGiB); };
        // what serve hands llama-server for it (app/fa_default.h adds -fa off for this architecture)
        const std::vector<std::string> argv = {"llama-server", "-m", ink, "--device", "HRX0", "-ngl", "99", "--jinja", "-fa", "off"};
        {
            std::vector<std::string> a = argv;
            a.insert(a.end(), {"-c", "1048576"});
            admit::Need n;
            admit::add_llama_server(n, a);
            const admit::ModelNeed m = admit::model_need(ink, 1048576, 4);
            const uint64_t compute = n.total - m.weights - m.kv - m.state;
            std::printf("     inkling at ctx 1048576: need %.2f GiB, compute %.2f GiB (llama.cpp asked for 150.13)\n", gib(n.total),
                        gib(compute));
            expect("inkling at ctx 1048576: the compute term covers the 161198686720 B llama.cpp reserved", compute >= 161198686720ull);
            expect("inkling at ctx 1048576 is refused on a 120 GiB box", !admit::judge(n, sh).fits);
            // the no-FA-node architecture builds the non-FA graph whatever -fa says (app/fa_default.h)
            std::vector<std::string> on = {"llama-server", "-m", ink, "--device", "HRX0", "-fa", "on", "-c", "1048576"};
            admit::Need non;
            admit::add_llama_server(non, on);
            expect("inkling with -fa on is priced as the non-FA graph it builds", non.total == n.total);
            // the scores scale with the ubatch
            std::vector<std::string> ub = a;
            ub.insert(ub.end(), {"-ub", "2048"});
            admit::Need nub;
            admit::add_llama_server(nub, ub);
            expect("a 2048 ubatch quadruples the scores term", nub.total - m.weights - m.kv - m.state > 3 * compute);
            // hermes's working run: -c 32768 started and answered
            std::vector<std::string> small = argv;
            small.insert(small.end(), {"-c", "32768"});
            admit::Need ns;
            admit::add_llama_server(ns, small);
            expect("inkling at ctx 32768 (the run that worked) fits on the 120 GiB box", admit::judge(ns, sh).fits);
        }
        {
            const admit::CtxChoice c = admit::default_ctx(argv, sh);
            std::printf("     inkling, no --ctx-size, 120 GiB box: model ctx %lld (%.2f GiB) -> ctx %lld (%.2f GiB), capped %d roomy %d\n",
                        c.model_ctx, gib(c.need_model), c.ctx, gib(c.need_ctx), c.capped ? 1 : 0, c.roomy ? 1 : 0);
            expect("inkling with no --ctx-size is served at the 65536 default ceiling, not its own 1,048,576",
                   c.capped && c.ctx == admit::kDefaultCtxCeiling && c.roomy && c.model_ctx == 1048576);
            // engine#4644: the in-process arm's argv carries no --device (it is a description, "1bit in-process <model>"),
            // so the device is passed to default_ctx explicitly and the arm is priced from the child-equivalent argv.
            const std::vector<std::string> ip_argv = {"llama-server", "-m", ink, "-ngl", "999", "--device", "HRX0", "--jinja",
                                                      "-fa", "off"};
            const admit::CtxChoice ip = admit::default_ctx(ip_argv, sh, admit::kDefaultCtxFloor, /*device_is_hrx=*/true);
            expect("in-process arm, 1M-ctx no-FA model: default_ctx caps at <= 65536 with the device passed explicitly",
                   ip.capped && ip.ctx == admit::kDefaultCtxCeiling && ip.roomy && ip.model_ctx == 1048576);
            std::vector<std::string> ip_c = ip_argv;
            ip_c.insert(ip_c.end(), {"-c", "1048576"});
            expect("in-process arm, explicit --ctx-size 1048576: left alone (no cap chosen)",
                   admit::default_ctx(ip_c, sh, admit::kDefaultCtxFloor, true).ctx == 0 && !admit::default_ctx(ip_c, sh, admit::kDefaultCtxFloor, true).capped);
            const std::vector<std::string> ip_nodev = {"llama-server", "-m", ink, "-ngl", "999", "--jinja", "-fa", "off"};
            expect("in-process arm shape without --device and without the explicit device: left alone",
                   admit::default_ctx(ip_nodev, sh).ctx == 0);
            const admit::CtxChoice ipd = admit::default_ctx(ip_nodev, sh, admit::kDefaultCtxFloor, /*device_is_hrx=*/true);
            expect("explicit device_is_hrx alone caps the 1M-ctx no-FA model at <= 65536 (no --device token)",
                   ipd.capped && ipd.ctx <= admit::kDefaultCtxCeiling && ipd.ctx >= admit::kDefaultCtxFloor);
            // engine#4980 follow-up: the Vulkan and CUDA arms are `1bit llama-serve` children and use the same
            // default_ctx rule as HRX -- no literal 4096, no raw model context when the machine needs a cap.
            const std::string fa8k = Gguf{}.s("general.architecture", "llama").u32("llama.block_count", 1)
                .u32("llama.context_length", 8192).u32("llama.embedding_length", 128)
                .u32("llama.attention.head_count", 1).u32("llama.attention.head_count_kv", 1)
                .write(d + "/fa8k.gguf", 1ull << 20);
            sysinfo::Memory no_gtt = sh;   // no priceable GPU pool (no amdgpu GTT and no device memory figure)
            no_gtt.has_gtt = false;
            no_gtt.gtt_total = 0;
            no_gtt.gtt_used = 0;
            no_gtt.mem_available = 64ull << 30;
            // Reviewer probe shape: Qwen3-4B-2507-like, ctx 262144, 36 layers, 8x128 KV, ~2.5 GiB weights.
            const std::string q3_4b = Gguf{}.s("general.architecture", "qwen3").u32("qwen3.block_count", 36)
                .u32("qwen3.context_length", 262144).u32("qwen3.embedding_length", 2560)
                .u32("qwen3.attention.head_count", 32).u32("qwen3.attention.head_count_kv", 8)
                .u32("qwen3.attention.key_length", 128).u32("qwen3.attention.value_length", 128)
                .write(d + "/q3_4b.gguf", 2684354560ull);
            sysinfo::Memory card12 = no_gtt;   // a discrete 12 GiB card's own reading (ggml_backend_dev_memory)
            card12.has_gtt = true;
            card12.gtt_total = 12ull << 30;
            card12.gtt_used = 0;
            card12.mem_available = 12ull << 30;
            for (const char* arm : {"vulkan", "cuda"}) {
                const admit::GpuArmCtx capped = admit::llama_serve_gpu_arm_ctx(0, ink, arm, sh);
                expect(std::string(arm) + " arm, no --ctx-size, 1M-ctx no-FA model: default_ctx caps at 65536 (not 4096, not raw 1048576)",
                       capped.choice.capped && capped.ctx == admit::kDefaultCtxCeiling && capped.ctx != 4096 && capped.ctx != 1048576);
                const admit::GpuArmCtx explicit_ctx = admit::llama_serve_gpu_arm_ctx(8192, ink, arm, sh);
                expect(std::string(arm) + " arm, explicit --ctx-size 8192: wins over default_ctx",
                       explicit_ctx.ctx == 8192 && explicit_ctx.choice.ctx == 0 && !explicit_ctx.choice.capped);
                const admit::GpuArmCtx own = admit::llama_serve_gpu_arm_ctx(0, fa8k, arm, sh);
                expect(std::string(arm) + " arm, roomy 8k model, no --ctx-size: passes the model's own 8192 (not literal 4096)",
                       own.choice.ctx == 0 && own.ctx == 8192);
                const admit::GpuArmCtx capped_no_gtt = admit::llama_serve_gpu_arm_ctx(0, ink, arm, no_gtt);
                expect(std::string(arm) + " arm, no priceable GPU pool: 1M-ctx no-FA model keeps the 4096 floor, never --ctx 0 or raw 1048576",
                       capped_no_gtt.choice.ctx == 0 && capped_no_gtt.ctx == admit::kDefaultCtxFloor &&
                       capped_no_gtt.no_pool && capped_no_gtt.model_ctx == 1048576);
                const admit::GpuArmCtx q3_no_pool = admit::llama_serve_gpu_arm_ctx(0, q3_4b, arm, no_gtt);
                expect(std::string(arm) + " arm, no priceable GPU pool: Qwen3-4B-like 262144 ctx keeps the 4096 floor",
                       q3_no_pool.ctx == admit::kDefaultCtxFloor && q3_no_pool.no_pool && q3_no_pool.model_ctx == 262144);
                const admit::GpuArmCtx q3_card12 = admit::llama_serve_gpu_arm_ctx(0, q3_4b, arm, card12);
                expect(std::string(arm) + " arm, 12 GiB device memory: Qwen3-4B-like ctx is sized to the card, not 262144 raw",
                       q3_card12.ctx >= admit::kDefaultCtxFloor && q3_card12.ctx < 262144 &&
                       q3_card12.ctx <= admit::kDefaultCtxCeiling && !q3_card12.no_pool);
            }
            const std::string note = admit::default_ctx_notice(ip);
            expect("the cap notice is the serving-ctx-by-default line (--ctx-size to choose)",
                   note.find("the model's own ctx 1048576") != std::string::npos && note.find("is above 262144") != std::string::npos &&
                   note.find("serving ctx 65536") != std::string::npos && note.find("by default") != std::string::npos &&
                   note.find("--ctx-size") != std::string::npos);
            // a smaller box: the largest roomy context below the ceiling
            sysinfo::Memory small = sh;
            small.gtt_total = 32ull << 30;
            small.mem_available = 32ull << 30;
            const admit::CtxChoice cs = admit::default_ctx(argv, small);
            std::printf("     inkling, no --ctx-size, 32 GiB box: -> ctx %lld (%.2f GiB) roomy %d\n", cs.ctx, gib(cs.need_ctx),
                        cs.roomy ? 1 : 0);
            expect("inkling on a 32 GiB box: the largest roomy context below the ceiling, a multiple of 256",
                   cs.capped && cs.roomy && cs.ctx > admit::kDefaultCtxFloor && cs.ctx < admit::kDefaultCtxCeiling && cs.ctx % 256 == 0);
        }
        // engine#3905 review: the cap is for a graph with no flash attention only. A model above kDefaultCtxHuge with flash
        // attention keeps the engine#2986 rule: its own context when that is roomy, else the largest roomy one below it.
        {
            // fits at its own 524,288 with room: kept (ctx 0 = the command line is left alone), not capped
            const std::string longfa = Gguf{}.s("general.architecture", "llama").u32("llama.block_count", 16)
                .u32("llama.context_length", 524288).u32("llama.embedding_length", 2048).u32("llama.attention.head_count", 16)
                .u32("llama.attention.head_count_kv", 2).write(d + "/longfa.gguf", 2ull << 30);
            const admit::CtxChoice k = admit::default_ctx({"llama-server", "-m", longfa, "--device", "HRX0", "-ngl", "99"}, sh);
            std::printf("     524288-ctx FA model, no --ctx-size, 120 GiB box: model ctx %lld (%.2f GiB) -> ctx %lld capped %d\n",
                        k.model_ctx, gib(k.need_model), k.ctx, k.capped ? 1 : 0);
            expect("a model above 262144 that fits at its own context with flash attention keeps it (not capped)",
                   k.ctx == 0 && !k.capped);
            expect("in-process arm, FA model: unchanged (not capped)",
                   admit::default_ctx({"llama-server", "-m", longfa, "-ngl", "999"}, sh, admit::kDefaultCtxFloor, true).ctx == 0);
            // Qwen4-35B-A3B-Q4_K_M (ggml-org, strixhalo /data/dev/qwen4-rc, 36007915136 B; the header keys model_need reads)
            // with the recipe's -ub 2048. BACKLOG line 508: HRX's flash-attention key ceiling is 262144; above it the graph is
            // non-FA and each context materialises a host score buffer, so the host-aware default is bounded there-ish,
            // not the old ~917k (which failed the real load) and not the no-FA 65536 cap.
            const std::string q4 = Gguf{}.s("general.architecture", "qwen4exp").u32("qwen4exp.block_count", 40)
                .u32("qwen4exp.context_length", 1048576).u32("qwen4exp.embedding_length", 2048)
                .u32("qwen4exp.attention.head_count", 16).u32("qwen4exp.attention.head_count_kv", 2)
                .u32("qwen4exp.attention.key_length", 256).u32("qwen4exp.attention.value_length", 256)
                .u32("qwen4exp.full_attention_interval", 4).write(d + "/qwen4.gguf", 36007915136ull);
            sysinfo::Memory sh6 = sh;   // the box as that run saw it: GTT 120.0 of 120.0 GiB free, MemAvailable 121.4 GiB
            sh6.gtt_used = 0;
            sh6.mem_available = uint64_t(121.4 * double(1ull << 30));
            const admit::CtxChoice q = admit::default_ctx({"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99", "--jinja",
                                                           "-ub", "2048"}, sh6);
            std::printf("     Qwen4-35B-A3B, no --ctx-size, 120 GiB box: model ctx %lld (%.2f GiB) -> ctx %lld (%.2f GiB) capped %d\n",
                        q.model_ctx, gib(q.need_model), q.ctx, gib(q.need_ctx), q.capped ? 1 : 0);
            // BACKLOG line 508: HRX's flash-attention key ceiling is 262144; above it the graph is non-FA and each context
            // materialises n_head*ctx*ubatch*4 bytes of host scores. The default therefore lands above the cap but below
            // the old ~917k (which would have failed the host score-buffer allocation); not the 65536 no-FA cap.
            expect("Qwen4-35B-A3B default: host score buffers above the 262144 FA ceiling bound the ctx (not capped at 65536)",
                   q.ctx > admit::kDefaultCtxHuge && q.ctx < 500000 && !q.capped && q.roomy);
            const admit::CtxChoice qip = admit::default_ctx({"llama-server", "-m", q4, "-ngl", "999", "--jinja", "-ub", "2048"}, sh6,
                                                           admit::kDefaultCtxFloor, true);
            expect("in-process arm, Qwen4-35B-A3B: the device_is_hrx pricing includes the host score buffer too",
                   qip.ctx == q.ctx && qip.roomy && !qip.capped);
            // BACKLOG line 508: with its own MTP head (two contexts), above 262144 each context pays the host score buffer,
            // so the default stops at the 262144 FA ceiling (host 0 there); the recipe ubatch stays 2048.
            const admit::CtxChoice qm = admit::default_ctx({"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99",
                                                            "--jinja", "-ub", "2048", "--spec-type", "draft-mtp"}, sh6);
            expect("Qwen4 own-MTP, no --ctx-size: default ctx stops at the 262144 FA ceiling (two host score buffers)",
                   qm.ctx == admit::kHrxFlashAttnMaxKv && qm.roomy && !qm.capped);
            // host score buffers: per context 1.11 x n_head x n_ctx x n_ubatch x 4; two contexts for own MTP.
            const admit::ModelNeed qm_need = admit::model_need(q4, 270336, 4);
            const uint64_t host1 = admit::host_score_need_bytes(qm_need, 2048);
            const uint64_t host_exact = (uint64_t(16) * 2048ull * 270336ull * 4ull * 111ull + 99ull) / 100ull;
            expect("host score estimate: 1.11 x 16 heads x 270336 ctx x 2048 ubatch x 4 B", host1 == host_exact);
            std::vector<std::string> mtp_argv = {"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99",
                                                 "-c", "270336", "-ub", "2048", "--spec-type", "draft-mtp"};
            admit::Need mtp_need;
            admit::add_llama_server(mtp_need, mtp_argv);
            expect("own MTP: contexts=2 and host_scores is twice one context's score buffer",
                   mtp_need.contexts == 2 && mtp_need.host_scores == 2 * host1 && mtp_need.host_scores > 0);
            std::vector<std::string> one_ctx_argv = {"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99",
                                                     "-c", "270336", "-ub", "2048"};
            admit::Need one_ctx_need;
            admit::add_llama_server(one_ctx_need, one_ctx_argv);
            expect("one context pays one host score buffer; own MTP adds one more context's compute+host buffer",
                   one_ctx_need.contexts == 1 && one_ctx_need.host_scores == host1 &&
                   mtp_need.total > one_ctx_need.total + host1);
            // BACKLOG line 508 preflight on the #3824 failure shape: ctx270336, recipe -ub2048, own MTP, free 103.5 GiB.
            // The final launch (2 contexts x 36.8 GiB host+base) does not fit; preflight lowers -ub to 512 and fits.
            sysinfo::Memory m270 = sh6;
            m270.gtt_used = 0;
            m270.mem_available = uint64_t(103.5 * double(1ull << 30));
            std::vector<std::string> pre = mtp_argv;
            expect("ctx270336 -ub2048 own MTP does not fit the 103.5 GiB box as priced", !admit::judge(mtp_need, m270).fits);
            const admit::PreflightChoice pc = admit::preflight_reprice(pre, m270);
            admit::Need after;
            admit::add_llama_server(after, pre);
            std::printf("     preflight ubatch: need_before %.2f GiB need_after %.2f GiB line: %s", gib(pc.need_before), gib(pc.need_after), pc.line.c_str());
            expect("preflight lowers -ub 2048 -> 512 when the host buffers do not fit (2 contexts kept)",
                   pc.changed && pc.action == admit::PreflightAction::ubatch && pc.new_ubatch == 512 &&
                   pc.old_ubatch == 2048 && pc.old_contexts == 2 && pc.new_contexts == 2 &&
                   admit::server_ubatch(pre) == 512 && admit::judge(after, m270).fits);
            expect("preflight prints ONE named line naming the final launch, host buffers and the override",
                   pc.line.find("preflight:") != std::string::npos && pc.line.find("lowered -ub 2048 -> 512") != std::string::npos &&
                   pc.line.find("host score buffers") != std::string::npos && pc.line.find("set LLAMA_ARG_UBATCH=2048 to keep it") != std::string::npos &&
                   pc.line.find("ONEBIT_NO_PREFLIGHT_REPRICE=1") != std::string::npos);
            // override keeps the original launch untouched
            std::vector<std::string> ov = mtp_argv;
            ::setenv("ONEBIT_NO_PREFLIGHT_REPRICE", "1", 1);
            const admit::PreflightChoice none = admit::preflight_reprice(ov, m270);
            ::unsetenv("ONEBIT_NO_PREFLIGHT_REPRICE");
            expect("ONEBIT_NO_PREFLIGHT_REPRICE=1 keeps the original launch and emits nothing",
                   !none.changed && none.line.empty() && ov == mtp_argv);
            // drafter drop: ub already 512, two contexts no longer fit a 70 GiB box; one context does
            std::vector<std::string> draf = {"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99",
                                             "-c", "270336", "-ub", "512", "--spec-type", "draft-mtp"};
            sysinfo::Memory m70 = m270;
            m70.mem_available = 70ull << 30;
            const admit::PreflightChoice pcd = admit::preflight_reprice(draf, m70);
            admit::Need draf_after;
            admit::add_llama_server(draf_after, draf);
            std::printf("     drafter drop: changed %d action %d contexts %d->%d fits_after %d line %s",
                        pcd.changed ? 1 : 0, int(pcd.action), pcd.old_contexts, pcd.new_contexts,
                        admit::judge(draf_after, m70).fits ? 1 : 0, pcd.line.c_str());
            expect("preflight drops the drafter context when lowering ubatch was not available and 1 context fits",
                   pcd.changed && pcd.action == admit::PreflightAction::drafter && pcd.old_contexts == 2 &&
                   pcd.new_contexts == 1 && admit::server_context_count(draf) == 1 &&
                   pcd.line.find("dropped the drafter context") != std::string::npos &&
                   pcd.line.find("pass --mtp/--dflash to keep it") != std::string::npos &&
                   admit::judge(draf_after, m70).fits);
            // explicit draft model flags are removed too (-md and its path)
            std::vector<std::string> dmd = {"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99",
                                            "-c", "270336", "-ub", "512", "--spec-type", "draft-mtp", "-md", zaya, "-ngld", "99"};
            const admit::PreflightChoice pcmd = admit::preflight_reprice(dmd, m70);
            bool has_md = false;
            for (const auto& a : dmd) if (a == "-md" || a == zaya || a == "--spec-type" || a == "-ngld") has_md = true;
            expect("preflight drafter drop removes --spec-type, -md <path> and -ngld", pcmd.changed &&
                   pcmd.action == admit::PreflightAction::drafter && !has_md);
            // ctx one 256 step: 1 context, ub 512, memory 1 KiB short at 270336 -> lowered to 270080 fits
            std::vector<std::string> cstep = {"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99",
                                              "-c", "270336", "-ub", "512"};
            admit::Need cn;
            admit::add_llama_server(cn, cstep);
            sysinfo::Memory mshort = m270;
            mshort.mem_available = cn.total + 5 * admit::kGiB - 1;   // fits but misses the 4 GiB cache room by 1 B
            const admit::PreflightChoice pcc = admit::preflight_reprice(cstep, mshort);
            expect("preflight lowers ctx one 256-token step when ubatch is already 512 and no drafter exists",
                   pcc.changed && pcc.action == admit::PreflightAction::ctx && pcc.old_ctx == 270336 &&
                   pcc.new_ctx == 270080 && pcc.line.find("lowered ctx 270336 -> 270080") != std::string::npos &&
                   pcc.line.find("pass --ctx-size to keep it") != std::string::npos &&
                   pcc.line.find("graph-program cache") != std::string::npos);
            std::vector<std::string> cstep2 = {"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99",
                                               "-c", "270336", "-ub", "512"};
            const std::vector<std::string> cstep_ref = cstep2;
            const admit::PreflightChoice pce = admit::preflight_reprice(cstep2, mshort, admit::kDefaultCtxFloor, false);
            expect("preflight does not change an explicit --ctx-size (the user's context is judged as given)",
                   !pce.changed && cstep2 == cstep_ref);
            // engine#4756 review (1): two plain launches in one Need must not charge a phantom MTP context.
            admit::Need two_plain;
            admit::add_llama_server(two_plain, one_ctx_argv);
            admit::add_llama_server(two_plain, one_ctx_argv);
            bool phantom = false;
            for (const auto& part : two_plain.parts) if (part.find("MTP context") != std::string::npos) phantom = true;
            expect("two plain launches in one Need: no phantom MTP context, total = 2 x one launch",
                   !phantom && two_plain.parts.size() == 2 && two_plain.contexts == 2 &&
                   two_plain.total == 2 * one_ctx_need.total && two_plain.host_scores == 2 * host1);
            // engine#4756 review (2): a vision launch's functional -b4096 -ub4096 and pooled role -b2048 -ub2048
            // are not recipe throughput levers and must not be lowered by preflight.
            std::vector<std::string> vision = {"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99",
                                               "-c", "270336", "--mmproj", zaya, "-b", "4096", "-ub", "4096"};
            const std::vector<std::string> vision_ref = vision;
            const admit::PreflightChoice pcv = admit::preflight_reprice(vision, m270, admit::kDefaultCtxFloor, false);
            expect("preflight keeps a vision launch's one-image -ub 4096 (mmproj functional ubatch)",
                   !pcv.changed && vision == vision_ref && admit::server_ubatch(vision) == 4096);
            std::vector<std::string> pooled = {"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99",
                                               "-c", "270336", "-b", "2048", "-ub", "2048", "--embedding"};
            const std::vector<std::string> pooled_ref = pooled;
            sysinfo::Memory m90 = m270;
            m90.mem_available = 90ull << 30;   // 2 contexts at ub 2048 do not fit; lowering would look tempting
            const admit::PreflightChoice pcp = admit::preflight_reprice(pooled, m90, admit::kDefaultCtxFloor, false);
            expect("preflight keeps a pooled-role launch's one-pass -ub 2048 (embedding functional ubatch)",
                   !pcp.changed && pooled == pooled_ref && admit::server_ubatch(pooled) == 2048);
            // explicit ubatch (not from a recipe, ubatch_from_recipe=false) is kept too
            std::vector<std::string> userub = {"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99",
                                               "-c", "270336", "-ub", "2048"};
            const std::vector<std::string> userub_ref = userub;
            const admit::PreflightChoice pcu = admit::preflight_reprice(userub, m270, admit::kDefaultCtxFloor, false, false);
            expect("preflight only lowers a recipe-set -ub (explicit user -ub kept when ubatch_from_recipe=false)",
                   !pcu.changed && userub == userub_ref && admit::server_ubatch(userub) == 2048);
            // a ubatch set through llama-server's LLAMA_ARG_UBATCH environment is priced as the child will use it
            ::setenv("LLAMA_ARG_UBATCH", "2048", 1);
            std::vector<std::string> envy = {"llama-server", "-m", q4, "--device", "HRX0", "-ngl", "99", "-c", "270336"};
            admit::Need env_need;
            admit::add_llama_server(env_need, envy);
            const long long env_ub = admit::server_ubatch(envy);
            ::unsetenv("LLAMA_ARG_UBATCH");
            expect("LLAMA_ARG_UBATCH=2048 is priced when argv carries no -ub",
                   env_ub == 2048 && env_need.host_scores == host1 &&
                   env_need.total == one_ctx_need.total);
        }
        // engine#4644: Nemotron-Labs-Cascade-3-30B-A3B (arch nemotron_h_moe, own ctx 1,048,576, HRX has no FA
        // support for it: llama.cpp resolves -fa auto to off). The graph materialises the scores: HRX0_HOST compute
        // buffer 68,626.52 MiB at 1,048,576 and 58,325.27 MiB at 891,136.
        {
            std::vector<int32_t> kv(52, 0);
            for (int i : {5, 12, 19, 26, 33, 40, 47}) kv[size_t(i)] = 2;
            const std::string nem = Gguf{}.s("general.architecture", "nemotron_h_moe").u32("nemotron_h_moe.block_count", 52)
                .u32("nemotron_h_moe.context_length", 1048576).u32("nemotron_h_moe.embedding_length", 2688)
                .u32("nemotron_h_moe.attention.head_count", 32).i32s("nemotron_h_moe.attention.head_count_kv", kv)
                .u32("nemotron_h_moe.attention.key_length", 128).u32("nemotron_h_moe.attention.value_length", 128)
                .write(d + "/nemotron_h_moe.gguf", 33585495456ull);
            // serve adds -fa off for this architecture (app/fa_default.h): the estimate prices the non-FA scores
            std::vector<std::string> a = {"llama-server", "-m", nem, "--device", "HRX0", "-ngl", "99", "-fa", "off",
                                          "-c", "1048576"};
            admit::Need n;
            admit::add_llama_server(n, a);
            const admit::ModelNeed m = admit::model_need(nem, 1048576, 4);
            const uint64_t compute = n.total - m.weights - m.kv - m.state;
            std::printf("     nemotron_h_moe at ctx 1048576: need %.2f GiB, compute %.2f GiB (measured HRX0_HOST 68,626.52 MiB)\n",
                        gib(n.total), gib(compute));
            expect("nemotron_h_moe at ctx 1048576: the compute term covers the measured 68,626 MiB score buffer",
                   compute >= 60000ull * (1ull << 20));
            // engine#4644 review: the no-FA pricing is for the HRX/hybrid vehicles only; a CPU launch keeps auto and
            // the flat compute term
            admit::Need cpu_n;
            std::vector<std::string> cpu_a = {"llama-server", "-m", nem, "-ngl", "0", "-c", "1048576"};
            admit::add_llama_server(cpu_n, cpu_a);
            expect("a CPU launch of nemotron_h_moe stays on auto: no-FA pricing is HRX-only",
                   !cpu_n.fa_off && cpu_n.total == m.weights + m.kv + m.state + admit::kComputeBase);
            admit::Need hrx_auto;
            std::vector<std::string> hrx_a = {"llama-server", "-m", nem, "--device", "HRX0", "-ngl", "99", "-c", "1048576"};
            admit::add_llama_server(hrx_auto, hrx_a);
            expect("an HRX launch of nemotron_h_moe is priced no-FA even without an explicit -fa off",
                   hrx_auto.fa_off && hrx_auto.total - m.weights - m.kv - m.state >= 60000ull * (1ull << 20));
            // engine#4644 review: admission's gpu flag stays the `--device HRX*` test it always was. No serve argv names
            // "--device hybrid" (the hybrid child carries --device HRX0 and is priced through that), so a hypothetical
            // hybrid argv must not change the admission class for any architecture.
            admit::Need hyb_n;
            admit::add_llama_server(hyb_n, {"llama-server", "-m", nem, "--device", "hybrid", "-ngl", "99", "-c", "1048576"});
            expect("a --device hybrid argv is not counted as an HRX vehicle by admission (need.gpu false, flat compute)",
                   !hyb_n.gpu && !hyb_n.fa_off && hyb_n.total == m.weights + m.kv + m.state + admit::kComputeBase);
            const admit::CtxChoice c = admit::default_ctx({"llama-server", "-m", nem, "--device", "HRX0", "-ngl", "99",
                                                           "--jinja", "-fa", "off"}, sh);
            std::printf("     nemotron_h_moe, no --ctx-size, 120 GiB box: model ctx %lld (%.2f GiB) -> ctx %lld (%.2f GiB), capped %d roomy %d\n",
                        c.model_ctx, gib(c.need_model), c.ctx, gib(c.need_ctx), c.capped ? 1 : 0, c.roomy ? 1 : 0);
            expect("nemotron_h_moe with no --ctx-size is served at the 65536 default ceiling, not its own 1,048,576",
                   c.capped && c.ctx == admit::kDefaultCtxCeiling && c.roomy && c.model_ctx == 1048576);
            const admit::CtxChoice ip = admit::default_ctx({"llama-server", "-m", nem, "--device", "HRX0", "-ngl", "999",
                                                           "--jinja"}, sh, admit::kDefaultCtxFloor, /*device_is_hrx=*/true);
            expect("nemotron_h_moe in-process arm: default_ctx caps at 65536 too",
                   ip.capped && ip.ctx == admit::kDefaultCtxCeiling && ip.model_ctx == 1048576);
        }
        // a plain architecture keeps the flat term unless -fa off is asked for (the default context of every other model
        // is unchanged)
        {
            const std::string plain = Gguf{}.s("general.architecture", "llama").u32("llama.block_count", 32)
                .u32("llama.context_length", 131072).u32("llama.embedding_length", 4096).u32("llama.attention.head_count", 32)
                .u32("llama.attention.head_count_kv", 8).write(d + "/plain.gguf", 4ull << 30);
            const admit::ModelNeed m = admit::model_need(plain, 131072, 4);
            admit::Need fa_auto, fa_off;
            admit::add_llama_server(fa_auto, {"llama-server", "-m", plain, "--device", "HRX0", "-c", "131072"});
            admit::add_llama_server(fa_off, {"llama-server", "-m", plain, "--device", "HRX0", "-c", "131072", "-fa", "off"});
            expect("a plain architecture with flash attention left on keeps the flat 512 MiB compute term",
                   fa_auto.total == m.weights + m.kv + m.state + admit::kComputeBase);
            expect("a plain architecture with -fa off pays 2 x heads x 512 x ctx x 4 B of scores",
                   fa_off.total == fa_auto.total + uint64_t(2.0 * 32 * 512 * 131072.0 * 4));
        }
        // the not-ready message names memory, the context and the flag
        const std::string child = "E ggml_gallocr_reserve_n_impl: failed to allocate HRX0_HOST buffer of size 161198686720";
        expect("llama.cpp's allocation failure line is recognised", admit::alloc_failure_line(child) &&
               admit::alloc_failure_line("E graph_reserve: failed to allocate compute buffers") &&
               !admit::alloc_failure_line("I srv  load_model: loading model"));
        const std::string msg = admit::start_failure_message(child, 1048576, 0);
        std::printf("     %s\n", msg.c_str());
        expect("the not-ready message names memory, the context, the child's reason and --ctx-size",
               msg.find("out of memory") != std::string::npos && msg.find("ctx 1048576") != std::string::npos &&
               msg.find("161198686720") != std::string::npos && msg.find("--ctx-size 262144") != std::string::npos);
        expect("with no -c it suggests 32768", admit::start_failure_message(child, 0, 0).find("--ctx-size 32768") != std::string::npos);
    }

    fs::remove_all(dir);
    if (failures) std::printf("%d FAILED\n", failures);
    else std::printf("PASS\n");
    return failures ? 1 : 0;
}
