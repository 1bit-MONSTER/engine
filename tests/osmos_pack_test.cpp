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
//
// engine#3855: app/osmos_pack.* on synthetic packs and GGUFs (no model, no device).

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "osmos_pack.h"

namespace fs = std::filesystem;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
void write_file(const fs::path& p, const std::string& bytes) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);  // file-create-ok: the test's own synthetic fixture in its temp dir
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string u32b(uint32_t v) { return std::string(reinterpret_cast<const char*>(&v), 4); }
std::string u64b(uint64_t v) { return std::string(reinterpret_cast<const char*>(&v), 8); }
std::string gstr(const std::string& s) { return u64b(s.size()) + s; }
std::string kv_str(const std::string& k, const std::string& v) { return gstr(k) + u32b(8) + gstr(v); }
std::string kv_u32(const std::string& k, uint32_t v) { return gstr(k) + u32b(4) + u32b(v); }

struct TItem {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type;
    std::string data;
};

std::string make_gguf(const std::string& arch, const std::vector<std::string>& extra_kv,
                      const std::vector<TItem>& tensors, uint32_t align = 32) {
    std::string kv = kv_str("general.architecture", arch) + kv_u32("general.alignment", align);
    for (const auto& k : extra_kv) kv += k;
    std::string header = "GGUF" + u32b(3) + u64b(tensors.size()) + u64b(2 + extra_kv.size()) + kv;
    std::vector<uint64_t> rel;
    uint64_t cur = 0;
    // align current offsets
    auto up = [](uint64_t v, uint64_t a) { return (v + a - 1) / a * a; };
    for (const auto& t : tensors) {
        cur = up(cur, align);
        rel.push_back(cur);
        cur += t.data.size();
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        header += gstr(t.name) + u32b(static_cast<uint32_t>(t.dims.size()));
        for (auto d : t.dims) header += u64b(d);
        header += u32b(t.type) + u64b(rel[i]);
    }
    uint64_t data0 = up(header.size(), align);
    std::string out = header;
    out.resize(data0, '\0');
    for (size_t i = 0; i < tensors.size(); ++i) {
        out.resize(data0 + rel[i], '\0');
        out += tensors[i].data;
    }
    return out;
}

struct Parsed {
    std::vector<std::pair<std::string, std::string>> kv;
    struct T { std::string name, data; uint32_t type; uint64_t rel; };
    std::vector<T> tensors;
    uint64_t data0 = 0;
};

Parsed parse(const fs::path& p) {
    std::string b;
    {
        std::ifstream f(p, std::ios::binary);
        b.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    Parsed out;
    size_t pos = 0;
    auto rd32 = [&]() { uint32_t v; std::memcpy(&v, b.data() + pos, 4); pos += 4; return v; };
    auto rd64 = [&]() { uint64_t v; std::memcpy(&v, b.data() + pos, 8); pos += 8; return v; };
    auto rstr = [&]() { uint64_t n = rd64(); std::string s = b.substr(pos, n); pos += n; return s; };
    if (b.substr(0, 4) != "GGUF") return out;
    pos = 4;
    (void)rd32();
    (void)rd64();
    const uint64_t nkv = rd64();
    uint32_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        const size_t start = pos;
        std::string k = rstr();
        uint32_t t = rd32();
        size_t vstart = pos;
        if (t == 8) { std::string v = rstr(); (void)v; }
        else if (t == 4) { uint32_t v = rd32(); if (k == "general.alignment") align = v; }
        else if (t == 0 || t == 1 || t == 7) pos += 1;
        else if (t == 2 || t == 3) pos += 2;
        else if (t == 5 || t == 6) pos += 4;
        else if (t == 10 || t == 11 || t == 12) pos += 8;
        else if (t == 9) {
            uint32_t et = rd32(); uint64_t n = rd64();
            if (et == 8) { for (uint64_t j = 0; j < n; ++j) (void)rstr(); }
            else { static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,8}; pos += n * sz[et]; }
        }
        out.kv.emplace_back(k, b.substr(start, pos - start));
        (void)vstart;
    }
    const uint64_t nt = [&] { uint64_t v; std::memcpy(&v, b.data() + 8, 8); return v; }();
    for (uint64_t i = 0; i < nt; ++i) {
        std::string name = rstr();
        uint32_t nd = rd32();
        uint64_t ne = 1;
        for (uint32_t d = 0; d < nd; ++d) ne *= rd64();
        uint32_t ty = rd32();
        uint64_t rel = rd64();
        static const int blk_e[] = {1,1,32,32,0,0,32,32,32,32,256,256,256,256,256,256,256,256,256,256,32,256,256,256,1,1,1,1,1,256,1,0,0,0,256,256,0,0,0,32,64,128,64};
        static const int blk_b[] = {4,2,18,20,0,0,22,24,34,36,84,110,144,176,210,292,66,74,98,50,18,110,82,136,1,2,4,8,8,56,2,0,0,0,54,66,0,0,0,17,36,18,18};
        uint64_t nbytes = (ty < 43 && blk_e[ty]) ? ne / blk_e[ty] * blk_b[ty] : 0;
        uint64_t data0 = (pos + align - 1) / align * align;  // pos at end of directory; data0 constant after loop
        (void)data0;
        out.tensors.push_back({name, "", ty, rel});
        (void)nbytes;
    }
    uint64_t hdr_end = pos;
    out.data0 = (hdr_end + align - 1) / align * align;
    static const int blk_e[] = {1,1,32,32,0,0,32,32,32,32,256,256,256,256,256,256,256,256,256,256,32,256,256,256,1,1,1,1,1,256,1,0,0,0,256,256,0,0,0,32,64,128,64};
    static const int blk_b[] = {4,2,18,20,0,0,22,24,34,36,84,110,144,176,210,292,66,74,98,50,18,110,82,136,1,2,4,8,8,56,2,0,0,0,54,66,0,0,0,17,36,18,18};
    // Recover ne from records by re-parsing dims not kept; use our known test tensors small: simpler store all bytes from rel to next rel / end?
    for (auto& t : out.tensors) {
        // find its size from next tensor rel or file end: we need dims; test tensors are known by type = F32/F16 and fixed
        // decode dims again by scanning is messy; instead use file end for last and compute from type/known dims in test.
    }
    return out;
}

std::string kv_value_str(const Parsed& p, const std::string& key, bool* found = nullptr) {
    for (const auto& [k, raw] : p.kv) {
        if (k != key) continue;
        if (found) *found = true;
        // raw: u64 klen, key, u32 type, u64 vlen, value
        const size_t ko = 8 + k.size() + 4;
        if (raw.size() < ko + 8) return {};
        uint64_t n;
        std::memcpy(&n, raw.data() + ko, 8);
        return raw.substr(ko + 8, static_cast<size_t>(n));
    }
    if (found) *found = false;
    return {};
}

std::string tensor_bytes(const fs::path& p, const std::string& name) {
    std::ifstream f(p, std::ios::binary);
    std::string b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t pos = 4;
    auto rd32 = [&]() { uint32_t v; std::memcpy(&v, b.data() + pos, 4); pos += 4; return v; };
    auto rd64 = [&]() { uint64_t v; std::memcpy(&v, b.data() + pos, 8); pos += 8; return v; };
    auto rstr = [&]() { uint64_t n = rd64(); std::string s = b.substr(pos, n); pos += n; return s; };
    uint32_t ver = rd32(); (void)ver;
    uint64_t nt = rd64(), nkv = rd64();
    uint32_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k = rstr(); uint32_t t = rd32();
        if (t == 8) (void)rstr();
        else if (t == 4) { uint32_t v = rd32(); if (k == "general.alignment") align = v; }
        else if (t == 0 || t == 1 || t == 7) pos += 1;
        else if (t == 2 || t == 3) pos += 2;
        else if (t == 5 || t == 6) pos += 4;
        else if (t == 10 || t == 11 || t == 12) pos += 8;
        else if (t == 9) {
            uint32_t et = rd32(); uint64_t n = rd64();
            if (et == 8) { for (uint64_t j = 0; j < n; ++j) (void)rstr(); }
            else { static const int sz[] = {1,1,2,2,4,4,4,1,0,0,8,8,13}; pos += n * sz[et]; }
        }
    }
    struct T { std::string name; std::vector<uint64_t> dims; uint32_t type; uint64_t rel; };
    std::vector<T> ts;
    for (uint64_t i = 0; i < nt; ++i) {
        T t;
        t.name = rstr();
        uint32_t nd = rd32();
        for (uint32_t d = 0; d < nd; ++d) t.dims.push_back(rd64());
        t.type = rd32(); t.rel = rd64();
        ts.push_back(t);
    }
    uint64_t data0 = (pos + align - 1) / align * align;
    static const int be[] = {1,1,32,32,0,0,32,32,32,32,256,256,256,256,256,256,256,256,256,256,32,256,256,256,1,1,1,1,1,256,1,0,0,0,256,256,0,0,0,32,64,128,64};
    static const int bb[] = {4,2,18,20,0,0,22,24,34,36,84,110,144,176,210,292,66,74,98,50,18,110,82,136,1,2,4,8,8,56,2,0,0,0,54,66,0,0,0,17,36,18,18};
    for (const auto& t : ts) {
        if (t.name != name) continue;
        uint64_t ne = 1; for (auto d : t.dims) ne *= d;
        uint64_t nb = ne / be[t.type] * bb[t.type];
        return b.substr(data0 + t.rel, static_cast<size_t>(nb));
    }
    return {};
}

}  // namespace

int main() {
    fs::path root = fs::temp_directory_path() / "osmos-pack-test";
    fs::remove_all(root);
    fs::create_directories(root);
    const std::string f32a(16, '\x01');
    const std::string f16b(8, '\x02');
    const std::string f32new(16, '\x09');
    const std::string f16new(8, '\x0a');

    // 1. detection
    {
        fs::create_directories(root / "plain");
        check(!onebit::osmos::is_pack((root / "plain").string()), "a plain directory is not an osmos pack");
        write_file(root / "pack0" / "osmos.json", R"({"pack":"p","model":"m.gguf"})");
        check(onebit::osmos::is_pack((root / "pack0").string()), "a folder with osmos.json is an osmos pack");
        check(onebit::osmos::is_pack((root / "pack0" / "osmos.json").string()), "an osmos.json path is a pack path");
        check(!onebit::osmos::is_pack((root / "pack0" / "other.json").string()), "another json is not");
    }

    // 2. stock pack: model + engram + picks + inline drafter
    {
        const fs::path pack = root / "stock";
        fs::create_directories(pack);
        std::vector<TItem> ts = {{"t.a", {2, 2}, 0, f32a}, {"t.b", {4}, 1, f16b}};
        write_file(pack / "base.gguf", make_gguf("qwen4exp", {}, ts));
        write_file(pack / "engram.gguf", "engram bytes");
        write_file(pack / "picks.bin", "picks bytes");
        write_file(pack / "osmos.json",
                   R"({"pack":"stock","model":"base.gguf","engram":"engram.gguf","picks":"picks.bin","drafter":"inline"})");
        onebit::osmos::Plan p = onebit::osmos::prepare(pack.string(), (root / "cache").string());
        check(p.model == (pack / "base.gguf").string(), "stock pack resolves its GGUF directly");
        check(!p.reconstructed, "a stock pack needs no assembly");
        check(p.ple.size() == 1 && p.ple[0] == (pack / "engram.gguf").string(), "engram maps to --ple");
        check(p.drafter_kind == "inline", "inline drafter is recognized");
        bool noted = false;
        for (const auto& n : p.notes) noted = noted || n.find("picks") != std::string::npos;
        check(noted, "a libosmos-only picks file is named, not silently dropped");
    }

    // 3. delta + patch assembly: metadata replacement/append, tensor bytes, layout, cache reuse
    {
        const fs::path pack = root / "delta";
        fs::create_directories(pack);
        std::vector<TItem> ts = {{"t.a", {2, 2}, 0, f32a}, {"t.b", {4}, 1, f16b}, {"t.c", {2, 2}, 0, f32a}};
        write_file(pack / "base.gguf", make_gguf("qwen4exp", {kv_str("base.key", "base"), kv_u32("old", 1)}, ts));
        std::vector<TItem> dt = {{"t.b", {4}, 1, f16new}};
        std::string delta = make_gguf("ignored", {kv_str("osmos.delta", "1"), kv_str("base.key", "delta"), kv_str("new.key", "added")}, dt);
        write_file(pack / "delta.gguf", delta);
        std::vector<TItem> pt = {{"t.a", {2, 2}, 0, f32new}};
        write_file(pack / "patch.gguf", make_gguf("qwen4exp", {}, pt));
        write_file(pack / "osmos.json",
                   R"({"pack":"delta","model":"base.gguf","delta":"delta.gguf","patch":"patch.gguf"})");
        setenv("ONEBIT_OSMOS_VERIFY", "1", 1);
        onebit::osmos::Plan p = onebit::osmos::prepare(pack.string(), (root / "cache").string());
        unsetenv("ONEBIT_OSMOS_VERIFY");
        check(p.reconstructed, "delta/patch assembles the pack");
        check(fs::exists(p.model), "assembled GGUF exists");
        check(p.model.find("osmos-packs") != std::string::npos, "assembled under cache/osmos-packs");
        check(tensor_bytes(p.model, "t.a") == f32new, "patch tensor bytes replace the base");
        check(tensor_bytes(p.model, "t.b") == f16new, "delta tensor bytes replace the base");
        check(tensor_bytes(p.model, "t.c") == f32a, "untouched tensor bytes are preserved");
        Parsed out = parse(p.model);
        bool basek = false, newk = false, nodelta = true, noarch = false;
        std::string v = kv_value_str(out, "base.key", &basek);
        check(basek && v == "delta", "delta metadata replaces an existing key");
        v = kv_value_str(out, "new.key", &newk);
        check(newk && v == "added", "delta metadata appends a new key");
        std::string d = kv_value_str(out, "osmos.delta", &nodelta);
        check(!nodelta && d.empty(), "osmos.delta itself is not copied into the shard");
        (void)noarch;
        const std::string h1 = p.hash;
        onebit::osmos::Plan p2 = onebit::osmos::prepare(pack.string(), (root / "cache").string());
        check(p2.hash == h1 && p2.model == p.model, "second prepare reuses the same cache entry");
        check(p2.reconstructed, "second prepare reports reconstructed");
    }

    // 4. split base shards: only the changed shard is rewritten; the other is linked
    {
        const fs::path pack = root / "split";
        fs::create_directories(pack);
        write_file(pack / "base-00001-of-00002.gguf",
                   make_gguf("qwen4exp", {}, {{"t.a", {2, 2}, 0, f32a}}));
        write_file(pack / "base-00002-of-00002.gguf",
                   make_gguf("qwen4exp", {}, {{"t.b", {4}, 1, f16b}}));
        write_file(pack / "delta.gguf", make_gguf("qwen4exp", {}, {{"t.b", {4}, 1, f16new}}));
        write_file(pack / "osmos.json",
                   R"({"pack":"split","model":"base-00001-of-00002.gguf","delta":"delta.gguf"})");
        onebit::osmos::Plan p = onebit::osmos::prepare(pack.string(), (root / "cache").string());
        check(p.model.find("base-00001-of-00002.gguf") != std::string::npos, "split pack serves its first shard name");
        const fs::path s1 = fs::path(p.model).parent_path() / "base-00001-of-00002.gguf";
        const fs::path s2 = fs::path(p.model).parent_path() / "base-00002-of-00002.gguf";
        check(fs::exists(s1) && fs::exists(s2), "both output shards are present");
        check(tensor_bytes(s1, "t.a") == f32a, "unchanged shard bytes are preserved");
        check(tensor_bytes(s2, "t.b") == f16new, "changed shard tensor bytes are updated");
    }

    // 5. invalid manifests and missing files throw, nothing cached
    {
        const fs::path bad = root / "bad";
        fs::create_directories(bad);
        write_file(bad / "osmos.json", R"({"pack":"bad"})");
        bool threw = false;
        try { (void)onebit::osmos::prepare(bad.string(), (root / "cache").string()); } catch (const std::exception&) { threw = true; }
        check(threw, "osmos.json without model is refused with a named error");
        const fs::path miss = root / "missing";
        fs::create_directories(miss);
        write_file(miss / "osmos.json", R"({"pack":"m","model":"absent.gguf"})");
        threw = false;
        try { (void)onebit::osmos::prepare(miss.string(), (root / "cache").string()); } catch (const std::exception&) { threw = true; }
        check(threw, "missing model GGUF is refused with a named error");
    }

    // 6. overlay is ignored without opt-in and applied with ONEBIT_OSMOS_OVERLAY=1
    {
        const fs::path pack = root / "overlay";
        fs::create_directories(pack);
        write_file(pack / "base.gguf", make_gguf("qwen4exp", {}, {{"t.a", {2, 2}, 0, f32a}, {"t.b", {4}, 1, f16b}}));
        write_file(pack / "overlay.gguf", make_gguf("qwen4exp", {}, {{"t.a", {2, 2}, 0, f32new}}));
        write_file(pack / "osmos.json", R"({"pack":"ov","model":"base.gguf","overlay":"overlay.gguf"})");
        unsetenv("ONEBIT_OSMOS_OVERLAY");
        onebit::osmos::Plan p0 = onebit::osmos::prepare(pack.string(), (root / "cache-ov0").string());
        check(!p0.overlay_applied && p0.model == (pack / "base.gguf").string(), "overlay is not applied without opt-in");
        bool note = false;
        for (const auto& n : p0.notes) note = note || n.find("ONEBIT_OSMOS_OVERLAY=1") != std::string::npos;
        check(note, "ignored overlay is named with the opt-in");
        setenv("ONEBIT_OSMOS_OVERLAY", "1", 1);
        onebit::osmos::Plan p1 = onebit::osmos::prepare(pack.string(), (root / "cache-ov1").string());
        unsetenv("ONEBIT_OSMOS_OVERLAY");
        check(p1.overlay_applied && p1.reconstructed, "overlay applies with opt-in");
        check(tensor_bytes(p1.model, "t.a") == f32new, "overlay tensor bytes replace base tensors");
        check(tensor_bytes(p1.model, "t.b") == f16b, "non-overlay tensor bytes are preserved");
    }

    // 7. dspark drafter directory validation
    {
        const fs::path pack = root / "dspark";
        fs::create_directories(pack / "dspark");
        write_file(pack / "base.gguf", make_gguf("qwen4exp", {}, {{"t.a", {2, 2}, 0, f32a}}));
        write_file(pack / "dspark" / "dspark.bin", std::string(1000, '\0'));
        write_file(pack / "dspark" / "dspark.json",
                   R"({"target_layers":[1,2],"tensors":[["w", "F32", 0, 16, [2,2]],["x", "F32", 32, 16, [2,2]]]})");
        write_file(pack / "osmos.json", R"({"pack":"ds","model":"base.gguf","drafter":"dspark"})");
        onebit::osmos::Plan p = onebit::osmos::prepare(pack.string(), (root / "cache").string());
        bool noted = false;
        for (const auto& n : p.notes) noted = noted || n.find("dspark drafter validated") != std::string::npos;
        check(p.drafter_kind == "dspark" && noted, "dspark drafter directory is validated and named");
        write_file(pack / "dspark" / "dspark.json",
                   R"({"target_layers":[1,2],"tensors":[["w", "F32", 0, 16, [2,2]],["x", "F32", 8, 16, [2,2]]]})");
        bool threw = false;
        try { (void)onebit::osmos::prepare(pack.string(), (root / "cache").string()); } catch (const std::exception&) { threw = true; }
        check(threw, "overlapping dspark tensor ranges are refused");
    }

    fs::remove_all(root);
    if (failures) {
        std::printf("osmos pack: %d failures\n", failures);
        return 1;
    }
    std::printf("osmos pack: all cases ok\n");
    return 0;
}
