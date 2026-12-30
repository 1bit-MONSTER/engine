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
// qwen4_hc_regression_test.cpp — regression pins for the opt-in Qwen4 HC lane (Q4NX_QWEN4_HC=1).
//
// Runs the four tokens 1,2,3,4 on host GEMM through qwen4_host_step_test and compares against
// the pinned reference numbers in tests/fixtures/qwen4_hc_regression.json, captured with
//   python3 tools/qwen4_ref_dump.py --gguf <model>.gguf --tokens 1,2,3,4 --out DIR
// (full 40-layer reference logits; per-layer cosines are against /tmp/ref_all, 1 token).
// The arrays themselves are not checked in; the numbers are the pin.  Skips (77) unless
// ONEBIT_TEST_Q4NX names a Q4NX dir and ONEBIT_TEST_QWEN4_HC_REGRESSION points at the binary.
//
// Checks, per the lane lead's list:
//   - argmax of the logits at each of the four positions
//   - cosine of the final logits at each position (floor per position)
//   - cosine of the stream-mean residual at the dumped reference layers (40 layers, token 0)
//   - the PLE signed-sqrt gate value of stream 1 at the PLE layer (layer 1) per position
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int failures = 0, checks = 0;
#define CHECK(cond, fmt, ...) do { checks++; if (cond) { std::printf("ok   "); } \
    else { std::printf("FAIL "); failures++; } std::printf(fmt "\n", ##__VA_ARGS__); } while (0)

static double cosine(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < a.size(); i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
}

// Load an .npy float32 (version 1.0, little-endian, C order) as a flat vector.
static bool load_npy(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[6];
    f.read(magic, 6);
    if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
    unsigned char vhdr[2];
    f.read(reinterpret_cast<char*>(vhdr), 2);
    const unsigned major = vhdr[0];
    unsigned hlen = 0;
    if (major == 1) {
        unsigned char b[2];
        f.read(reinterpret_cast<char*>(b), 2);
        hlen = (unsigned)b[0] | ((unsigned)b[1] << 8);
    } else {
        unsigned char b[4];
        f.read(reinterpret_cast<char*>(b), 4);
        hlen = (unsigned)b[0] | ((unsigned)b[1] << 8) | ((unsigned)b[2] << 16) | ((unsigned)b[3] << 24);
    }
    std::string header(hlen, '\0');
    f.read(header.data(), (std::streamsize)hlen);
    if (header.find("<f4") == std::string::npos) return false;
    const size_t data_start = 6 + 2 + (major == 1 ? 2 : 4) + hlen;
    f.seekg(0, std::ios::end);
    const std::streampos end = f.tellg();
    if (end <= (std::streampos)data_start) return false;
    const size_t bytes = (size_t)end - data_start;
    out.resize(bytes / 4);
    f.clear();
    f.seekg((std::streamoff)data_start);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * 4));
    return (bool)f;
}

static bool load_f32(const std::string& path, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streampos end = f.tellg();
    if (end <= 0) return false;
    size_t n = (size_t)end / 4;
    out.resize(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(n * 4));
    return (bool)f;
}

static std::vector<std::vector<float>> run_lane(const char* exe, const char* q4nx, const char* dump_dir,
                                                std::string& logits_out) {
    std::vector<std::vector<float>> logits(4);
    std::string gate_dir = std::string(dump_dir) + "/gates";
    std::string cmd = std::string("mkdir -p '") + dump_dir + "/gates' && ONEBIT_TEST_Q4NX='" + q4nx +
                      "' Q4NX_QWEN4_HC=1 NPU_INFER_DUMP_DIR='" + dump_dir + "' NPU_INFER_GATE_DIR='" +
                      gate_dir + "' '" + exe + "' 1,2,3,4 2>&1";
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) return logits;
    char buf[1024];
    while (std::fgets(buf, sizeof buf, p)) logits_out += buf;
    pclose(p);
    for (int t = 0; t < 4; t++) load_f32(std::string(dump_dir) + "/logits_t" + std::to_string(t) + ".f32", logits[t]);
    return logits;
}

// static helpers kept together with the main checks

int main() {
    const char* q4nx = std::getenv("ONEBIT_TEST_Q4NX");
    const char* exe = std::getenv("ONEBIT_TEST_QWEN4_HC_REGRESSION");
    const char* fixture = std::getenv("ONEBIT_TEST_QWEN4_HC_FIXTURE");
    if (!q4nx || !*q4nx || !exe || !*exe || !fixture || !*fixture) {
        std::printf("SKIP: set ONEBIT_TEST_Q4NX, ONEBIT_TEST_QWEN4_HC_REGRESSION (qwen4_host_step_test) and "
                    "ONEBIT_TEST_QWEN4_HC_FIXTURE (tests/fixtures/qwen4_hc_regression.json)\n");
        return 77;
    }
    // Tiny JSON reader for the pinned numbers this fixture holds (flat numbers + ints, one object).
    std::ifstream jf(fixture);
    if (!jf) {
        std::printf("SKIP: fixture not found: %s\n", fixture);
        return 77;
    }
    std::stringstream ss;
    ss << jf.rdbuf();
    const std::string js = ss.str();
    auto field = [&](const char* key, size_t idx = 0) -> double {
        std::string k = std::string("\"") + key + "\"";
        size_t pos = js.find(k);
        if (pos == std::string::npos) return std::nan("");
        pos = js.find('[', pos);
        if (pos == std::string::npos) pos = js.find(':', js.find(k, pos));
        for (size_t i = 0; i <= idx; i++) {
            while (pos < js.size() && (js[pos] == '[' || js[pos] == ' ' || js[pos] == ',' || js[pos] == '\n'))
                pos++;
            if (i == idx) break;
            while (pos < js.size() && js[pos] != ',' && js[pos] != ']') pos++;
        }
        return std::strtod(js.c_str() + pos, nullptr);
    };

    const std::string dump = std::string(q4nx) + "/regression_dump";
    std::string log;
    auto logits = run_lane(exe, q4nx, dump.c_str(), log);
    for (int t = 0; t < 4; t++) {
        CHECK(!logits[t].empty(), "token %d logits captured", t);
    }
    // argmax per position (Q4 lane pin: 198, 965, 4, 5; the GGUF reference's token-1 argmax is
    // 16, with 965/220 inside a 0.4% gap -- read the fixture note)
    static const int want_argmax[4] = {198, 965, 4, 5};
    for (int t = 0; t < 4; t++) {
        if (logits[t].empty()) continue;
        int am = (int)(std::max_element(logits[t].begin(), logits[t].end()) - logits[t].begin());
        CHECK(am == want_argmax[t], "argmax token %d: got %d want %d", t, am, want_argmax[t]);
    }
    // final logits cosine vs the reference dump (if the flat reference is present beside the fixture)
    const char* ref_logits = std::getenv("ONEBIT_TEST_QWEN4_HC_REF_LOGITS");
    if (ref_logits && *ref_logits) {
        std::vector<float> ref;
        if (load_npy(ref_logits, ref) && ref.size() % 4 == 0 && ref.size() > 0) {
            const size_t V = ref.size() / 4;
            for (int t = 0; t < 4; t++) {
                std::vector<float> rr(ref.begin() + t * V, ref.begin() + (t + 1) * V);
                double c = cosine(rr, logits[t]);
                double floor = field("logits_cos_min", (size_t)t);
                CHECK(c >= floor, "logits cosine token %d: %.4f (floor %.3f)", t, c, floor);
            }
        }
    }
    // per-layer stream-mean cosine at the dumped reference layers (1-token reference: the
    // reference array is [T, H] with T=1, so token 0 is row 0 of H floats, not the whole file).
    const char* ref_dir = std::getenv("ONEBIT_TEST_QWEN4_HC_REF_DIR");
    if (ref_dir && *ref_dir) {
        for (int l = 0; l < 40; l++) {
            std::vector<float> rr;
            if (!load_npy(std::string(ref_dir) + "/layer_" + std::to_string(l) + "_out.npy", rr) || rr.empty())
                continue;
            std::vector<float> eh;
            if (!load_f32(dump + "/layer_" + (l < 10 ? "0" : "") + std::to_string(l) + "_hc_t0.f32", eh)) continue;
            // Token 0 only: the reference dump is [T, H] (T=1 for the 1-token dump) and the lane's dump
            // is [hc, H]; the stream mean is over the hc rows.
            if (eh.size() % 2048 != 0) continue;
            const size_t H = 2048;
            if (rr.size() < H) continue;
            std::vector<float> row(rr.begin(), rr.begin() + H);  // token 0
            std::vector<float> em(H, 0.0f);
            for (size_t s = 0; s * H < eh.size(); s++)
                for (size_t k = 0; k < H; k++) em[k] += eh[s * H + k] / (float)(eh.size() / H);
            double c = cosine(row, em);
            double floor = field("layer_cos_min", (size_t)l);
            CHECK(c >= floor, "layer %d stream-mean cosine: %.4f (floor %.3f)", l, c, floor);
        }
    }
    // PLE gate of stream 1 at the PLE layer (layer 1), per token: pinned to the Q4 lane's own
    // numbers (the fixture also carries the reference values and the lane's measured values).
    auto gate_at = [&](int t) -> double {
        std::vector<float> g;
        if (!load_f32(dump + "/gates/ple_gate_t" + std::to_string(t) + ".f32", g) || g.size() < 2)
            return std::nan("");
        return g[1];  // stream 1
    };
    for (int t = 0; t < 4; t++) {
        double want = field("ple_gate_stream1", (size_t)t);
        double got = gate_at(t);
        if (std::isnan(got)) continue;  // no host step binary dumping gates in this run
        CHECK(std::fabs(got - want) <= 0.02 + 1e-6, "PLE stream-1 gate token %d: %.4f (pin %.4f, tol 0.02)", t, got, want);
    }
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
