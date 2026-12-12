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

// moe_cache_prefetch_wait_test -- engine#4103 / the BACKLOG main-red: a712092c (#4186) made
// `1bit moe-cache --slots 512 --prefetch k` abort with `RuntimeError: no free expert slot`.
//
// The mechanism, reduced to one layer and two experts: with one slot, the trace's prefetch starts
// a read into the only slot (state Loading), and the demand that follows immediately has nowhere
// to go. Before the fix, ExpertCache::acquire() let start_load() throw; after it, the demand waits
// for the in-flight prefetch to land, evicts it, and takes the slot.
//
// The trigger is deterministic, not a race: `--compute-ms 0` removes the compute stand-in between
// the prefetch and the demand, so the demand always sees the Loading slot. The second arm pins the
// other half of the fix -- a demand that genuinely cannot fit (two experts, one slot, no prefetch)
// still refuses instead of waiting forever.
#include "cache_bench.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>
#include "tmp_root.h"

namespace fs = std::filesystem;
using onebit::moe::run_moe_cache;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

struct Gguf {
    std::string b;
    template <class T> Gguf& put(T v) { b.append(reinterpret_cast<const char*>(&v), sizeof v); return *this; }
    Gguf& str(const std::string& s) { put<uint64_t>(s.size()); b += s; return *this; }
};

// One F32 routed-expert tensor [32, 2, 4] for layer 0 (expert count is the last dim: 4 experts,
// 256 B each), data aligned at 4096, and a file long enough for the O_DIRECT window.
std::string tiny_gguf() {
    Gguf g;
    g.put<uint32_t>(0x46554747u).put<uint32_t>(3).put<uint64_t>(1).put<uint64_t>(1);
    g.str("general.alignment").put<uint32_t>(4).put<uint32_t>(4096);
    g.str("blk.0.ffn_up_exps.weight").put<uint32_t>(3)
        .put<uint64_t>(32).put<uint64_t>(2).put<uint64_t>(4);
    g.put<uint32_t>(0).put<uint64_t>(0);
    g.b.resize(8192, '\0');
    return g.b;
}

// run_moe_cache with stdout captured. Returns true when the call completed without throwing.
bool ran_capture(const fs::path& root, const std::vector<std::string>& args, std::string& why) {
    static int seq = 0;
    const fs::path out = root / ("stdout." + std::to_string(::getpid()) + "." + std::to_string(seq++));
    std::fflush(stdout);
    const int saved = ::dup(::fileno(stdout));
    if (saved < 0 || !std::freopen(out.c_str(), "w", stdout)) throw std::runtime_error("cannot capture stdout");
    auto restore = [&] {
        std::fflush(stdout);
        ::dup2(saved, ::fileno(stdout));
        ::close(saved);
    };
    bool ok = true;
    try {
        std::vector<char*> argv;
        argv.reserve(args.size());
        for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
        run_moe_cache((int) argv.size(), argv.data());
    } catch (const std::exception& e) {
        ok = false;
        why = e.what();
    } catch (...) {
        ok = false;
        why = "non-standard exception";
    }
    restore();
    return ok;
}

}  // namespace

int main() {
    const fs::path root = onebit::test::tmp_root() / ("moe_cache_prefetch_wait_test." + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    const fs::path model = root / "tiny.gguf", prefetch_trace = root / "prefetch.tsv", toobig_trace = root / "toobig.tsv";
    std::ofstream(model, std::ios::binary) << tiny_gguf();
    // layer 0: the demand routes to expert 0, and the same layer's prediction is expert 1. With one
    // slot the prefetch takes it and the demand must wait for the read instead of aborting.
    std::ofstream(prefetch_trace) << "0\t0\tD\t0\t1\n";
    // Two demanded experts, one slot and no prefetch: this demand cannot fit and must still refuse.
    std::ofstream(toobig_trace) << "0\t0\tD\t0,1\n";

    std::vector<std::string> base = {"--model", model.string(), "--slots", "1", "--no-pin",
                                     "--no-placement-probe", "--tokens", "1", "--compute-ms", "0"};

    // 1. The regression: the prefetch is in flight and the demand must wait for it (engine#4103).
    {
        auto args = base;
        args.push_back("--trace");
        args.push_back(prefetch_trace.string());
        args.push_back("--prefetch");
        args.push_back("k");
        std::string why;
        const bool ok = ran_capture(root, args, why);
        check(ok, "a demand acquire waits for an in-flight prefetch instead of throwing 'no free expert slot'");
        if (!ok) std::printf("  threw: %s\n", why.c_str());
    }

    // 2. The legitimate refusal is still a refusal: nothing is in flight, so waiting cannot help.
    {
        auto args = base;
        args.push_back("--trace");
        args.push_back(toobig_trace.string());
        args.push_back("--prefetch");
        args.push_back("none");
        std::string why;
        const bool ok = ran_capture(root, args, why);
        check(!ok, "a demand that cannot fit with nothing in flight still refuses (does not hang)");
        if (ok) std::printf("  expected a refusal, the run completed\n");
        else std::printf("  refused: %s\n", why.c_str());
    }

    fs::remove_all(root);
    return failures ? 1 : 0;
}
