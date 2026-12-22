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

#include "exl3_loader.h"

#include "exl3_graphs_default.h"  // generated from config/exl3-graphs.json by CMakeLists.txt
#include "hrx_runtime.h"          // sha256_hex

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace onebit::exl3 {
namespace {

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error("EXL3: " + msg); }

const char* const kParts[] = {"trellis", "suh", "svh", "su", "sv", "mcg", "mul1", "bias"};

bool is_part(const std::string& last) {
    for (const char* p : kParts)
        if (last == p) return true;
    return false;
}

bool is_quant_part(const std::string& last) {
    return last == "suh" || last == "svh" || last == "su" || last == "sv" || last == "mcg" || last == "mul1";
}

size_t dtype_bytes(const std::string& dtype) {
    static const std::map<std::string, size_t> m = {
        {"F64", 8}, {"F32", 4}, {"F16", 2}, {"BF16", 2}, {"I64", 8}, {"I32", 4}, {"I16", 2},
        {"I8", 1}, {"U64", 8}, {"U32", 4}, {"U16", 2}, {"U8", 1}, {"BOOL", 1},
        {"F8_E4M3", 1}, {"F8_E5M2", 1}};
    auto it = m.find(dtype);
    return it == m.end() ? 0 : it->second;
}

std::string read_text(const fs::path& p, const char* what) {
    std::ifstream f(p, std::ios::binary);
    if (!f) fail(std::string(what) + ": cannot read " + p.string());
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (!f.good() && !f.eof()) fail(std::string(what) + ": read error " + p.string());
    return s;
}

json read_json(const fs::path& p, const char* what) {
    const std::string s = read_text(p, what);
    try {
        return json::parse(s);
    } catch (const std::exception& e) {
        fail(std::string(what) + ": " + p.filename().string() + " is not valid JSON: " + e.what());
    }
}

std::string sha256_text(const std::string& s) {
    return onebit::sha256_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

uint64_t read_u64_le(const unsigned char* p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

struct RawTensor {
    std::string name, file, dtype;
    std::vector<uint64_t> shape;
    uint64_t offset = 0, bytes = 0;  // absolute file offset and payload bytes
};

uint64_t shape_product(const std::vector<uint64_t>& shape, const std::string& name) {
    uint64_t n = 1;
    for (uint64_t d : shape) {
        if (d != 0 && n > std::numeric_limits<uint64_t>::max() / d)
            fail(name + ": shape product overflows");
        n *= d;
    }
    return n;
}

// Parse one safetensors header and return its tensors with absolute file offsets. Never reads tensor payloads.
std::vector<RawTensor> read_safetensors_header(const fs::path& file, const std::string& shard_name,
                                               uint64_t& file_size, std::string& header_sha) {
    std::error_code ec;
    const uint64_t fsize = fs::file_size(file, ec);
    if (ec) fail("shard " + shard_name + ": cannot stat " + file.string());
    std::ifstream f(file, std::ios::binary);
    if (!f) fail("shard " + shard_name + ": cannot open " + file.string());
    unsigned char lenb[8];
    if (!f.read(reinterpret_cast<char*>(lenb), 8)) fail("shard " + shard_name + ": file is shorter than 8 bytes");
    const uint64_t hlen = read_u64_le(lenb);
    const uint64_t kHeaderMax = 1ull << 30;
    if (hlen == 0 || hlen > kHeaderMax || hlen > fsize - 8)
        fail("shard " + shard_name + ": header length " + std::to_string(hlen) + " is outside the file");
    std::string header(hlen, '\0');
    if (!f.read(header.data(), static_cast<std::streamsize>(hlen)))
        fail("shard " + shard_name + ": truncated header");
    header_sha = sha256_text(header);
    json j;
    try {
        j = json::parse(header);
    } catch (const std::exception& e) {
        fail("shard " + shard_name + ": header is not JSON: " + std::string(e.what()));
    }
    if (!j.is_object()) fail("shard " + shard_name + ": header is not a JSON object");
    const uint64_t data_at = 8 + hlen;
    std::vector<RawTensor> out;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto& [name, v] : j.items()) {
        if (name == "__metadata__") continue;
        if (!v.is_object()) fail("shard " + shard_name + ": tensor " + name + ": header entry is not an object");
        if (!v.contains("dtype") || !v["dtype"].is_string())
            fail("shard " + shard_name + ": tensor " + name + ": missing dtype");
        const std::string dtype = v["dtype"].get<std::string>();
        const size_t db = dtype_bytes(dtype);
        if (db == 0) fail("shard " + shard_name + ": tensor " + name + ": unknown dtype " + dtype);
        if (!v.contains("shape") || !v["shape"].is_array())
            fail("shard " + shard_name + ": tensor " + name + ": missing shape");
        std::vector<uint64_t> shape;
        for (const auto& d : v["shape"]) {
            if (!d.is_number_unsigned()) fail("shard " + shard_name + ": tensor " + name + ": shape is not unsigned integers");
            shape.push_back(d.get<uint64_t>());
        }
        if (!v.contains("data_offsets") || !v["data_offsets"].is_array() || v["data_offsets"].size() != 2 ||
            !v["data_offsets"][0].is_number_unsigned() || !v["data_offsets"][1].is_number_unsigned())
            fail("shard " + shard_name + ": tensor " + name + ": data_offsets must be [begin,end] unsigned");
        const uint64_t begin = v["data_offsets"][0].get<uint64_t>();
        const uint64_t end = v["data_offsets"][1].get<uint64_t>();
        if (begin > end) fail("shard " + shard_name + ": tensor " + name + ": data_offsets reversed");
        const uint64_t ne = shape_product(shape, name);
        if (ne > std::numeric_limits<uint64_t>::max() / db)
            fail("shard " + shard_name + ": tensor " + name + ": byte size overflows");
        const uint64_t want = ne * db;
        if (end - begin != want)
            fail("shard " + shard_name + ": tensor " + name + ": " + std::to_string(end - begin) +
                 " bytes, shape/dtype need " + std::to_string(want));
        if (data_at > fsize || end > fsize - data_at)
            fail("shard " + shard_name + ": tensor " + name + ": data range runs past the file");
        out.push_back({name, shard_name, dtype, shape, data_at + begin, want});
        ranges.emplace_back(begin, end);
    }
    std::sort(ranges.begin(), ranges.end());
    for (size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second)
            fail("shard " + shard_name + ": overlapping tensor data ranges");
    file_size = fsize;
    return out;
}

struct Pattern {
    std::string match, slot, kind, feature;
};

struct GraphEntry {
    std::string model_type, graph;
    bool text_config = false;
    std::vector<std::string> config_required, config_optional, supported_features, refused_features;
    std::vector<Pattern> patterns;
};

struct PatternMatch {
    std::string slot, feature;
};

PatternMatch match_pattern(const Pattern& p, const std::string& name) {
    std::map<std::string, std::string> caps;
    size_t pi = 0, ni = 0;
    while (pi < p.match.size()) {
        if (p.match[pi] == '{') {
            const size_t close = p.match.find('}', pi);
            if (close == std::string::npos) fail("config/exl3-graphs.json: bad pattern " + p.match);
            const std::string key = p.match.substr(pi + 1, close - pi - 1);
            if (key == "i") {
                const size_t start = ni;
                while (ni < name.size() && std::isdigit(static_cast<unsigned char>(name[ni]))) ++ni;
                if (ni == start) return {};
                caps["i"] = name.substr(start, ni - start);
            } else if (key == "rest") {
                if (ni >= name.size()) return {};
                caps["rest"] = name.substr(ni);
                ni = name.size();
            } else {
                fail("config/exl3-graphs.json: unknown placeholder {" + key + "}");
            }
            pi = close + 1;
        } else {
            if (ni >= name.size() || name[ni] != p.match[pi]) return {};
            ++pi;
            ++ni;
        }
    }
    if (ni != name.size()) return {};
    std::string slot = p.slot;
    for (const auto& [k, v] : caps) {
        const std::string ph = "{" + k + "}";
        size_t at = 0;
        while ((at = slot.find(ph, at)) != std::string::npos) {
            slot.replace(at, ph.size(), v);
            at += v.size();
        }
    }
    if (slot.find('{') != std::string::npos)
        fail("config/exl3-graphs.json: slot template " + p.slot + " has an unfilled placeholder for " + name);
    return {slot, p.feature};
}

PatternMatch map_name(const std::vector<Pattern>& patterns, const std::string& name, const std::string& kind,
                      const std::string& graph) {
    for (const Pattern& p : patterns) {
        if (p.kind != "any" && p.kind != kind) continue;
        PatternMatch m = match_pattern(p, name);
        if (!m.slot.empty()) return m;
    }
    fail("tensor " + name + " is not in the " + graph + " tensor map (config/exl3-graphs.json)");
}

GraphEntry load_graph_entry(const std::string& hf_class, const std::string& model_type) {
    json table;
    try {
        table = json::parse(kDefaultExl3GraphsJson);
    } catch (const std::exception& e) {
        fail("config/exl3-graphs.json: " + std::string(e.what()));
    }
    if (!table.contains("classes") || !table["classes"].is_object())
        fail("config/exl3-graphs.json: no classes table");
    const auto& classes = table["classes"];
    std::string known;
    for (const auto& [name, e] : classes.items()) {
        if (!known.empty()) known += ", ";
        known += name;
    }
    if (!classes.contains(hf_class)) {
        fail("architecture " + hf_class + " (model_type=" + model_type +
             ") is not mapped in config/exl3-graphs.json; mapped EXL3 classes: " + known);
    }
    const json& e = classes[hf_class];
    if (!e.is_object()) fail("config/exl3-graphs.json: class " + hf_class + " is not an object");
    GraphEntry out;
    out.model_type = e.value("model_type", "");
    out.graph = e.value("graph", "");
    out.text_config = e.value("text_config", false);
    if (out.graph.empty()) fail("config/exl3-graphs.json: class " + hf_class + " has no graph");
    if (out.model_type != model_type)
        fail("architecture " + hf_class + " expects model_type " + out.model_type + ", config.json says " + model_type);
    auto strings = [&](const char* key) {
        std::vector<std::string> v;
        if (e.contains(key)) {
            if (!e[key].is_array()) fail("config/exl3-graphs.json: " + hf_class + "." + key + " is not an array");
            for (const auto& x : e[key]) {
                if (!x.is_string()) fail("config/exl3-graphs.json: " + hf_class + "." + key + " has a non-string");
                v.push_back(x.get<std::string>());
            }
        }
        return v;
    };
    out.config_required = strings("config_required");
    out.config_optional = strings("config_optional");
    out.supported_features = strings("supported_features");
    out.refused_features = strings("refused_features");
    if (!e.contains("patterns") || !e["patterns"].is_array())
        fail("config/exl3-graphs.json: " + hf_class + " has no patterns");
    for (const auto& p : e["patterns"]) {
        if (!p.is_object() || !p.contains("match") || !p.contains("slot") || !p["match"].is_string() ||
            !p["slot"].is_string())
            fail("config/exl3-graphs.json: " + hf_class + " has a malformed pattern");
        Pattern q;
        q.match = p["match"].get<std::string>();
        q.slot = p["slot"].get<std::string>();
        q.kind = p.value("kind", "tensor");
        q.feature = p.value("feature", "");
        if (q.kind != "linear" && q.kind != "tensor" && q.kind != "any")
            fail("config/exl3-graphs.json: " + hf_class + " pattern " + q.match + " has unknown kind " + q.kind);
        out.patterns.push_back(q);
    }
    return out;
}

std::string join_known(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& x : v) {
        if (!s.empty()) s += ", ";
        s += x;
    }
    return s;
}

Part to_part(const RawTensor& r) { return Part{r.name, r.file, r.dtype, r.shape, r.offset, r.bytes}; }

Linear make_linear(const std::string& key, const std::string& slot, const std::map<std::string, RawTensor>& parts) {
    Linear L;
    L.key = key;
    L.slot = slot;
    auto has = [&](const char* p) { return parts.count(p) != 0; };
    if (!has("trellis")) fail(key + ": has a scale or codebook marker but no trellis");
    L.trellis = to_part(parts.at("trellis"));
    if (L.trellis.dtype != "I16")
        fail(key + ".trellis: dtype " + L.trellis.dtype + ", EXL3 stores the trellis as int16");
    if (L.trellis.shape.size() != 3)
        fail(key + ".trellis: " + std::to_string(L.trellis.shape.size()) +
             " dims, EXL3 stores 3 (tiles, tiles, 16*K words)");
    L.tiles_in = L.trellis.shape[0];
    L.tiles_out = L.trellis.shape[1];
    const uint64_t words = L.trellis.shape[2];
    if (words == 0 || words % 8 != 0)
        fail(key + ".trellis: last dim " + std::to_string(words) + " is not a whole number of 16*K words");
    if (L.tiles_in == 0 || L.tiles_out == 0) fail(key + ".trellis: zero tiles");
    L.K = static_cast<double>(words) / 16.0;
    const bool integer_k = std::floor(L.K) == L.K && L.K >= 1.0 && L.K <= 8.0;
    L.half = !integer_k;
    if (!integer_k) {
        const double twice = L.K * 2.0;
        if (std::floor(twice) != twice || L.K < 1.5 || L.K > 7.5)
            fail(key + ".trellis: " + std::to_string(words) + " words = bitrate " +
                 std::to_string(L.K) + ", outside 1..8 or half rates 1.5..7.5");
    }
    L.in_features = L.tiles_in * 16;
    L.out_features = L.tiles_out * 16;
    if (L.in_features == 0 || L.out_features == 0 || L.in_features % 128 != 0 || L.out_features % 128 != 0)
        fail(key + ": in/out " + std::to_string(L.in_features) + "/" + std::to_string(L.out_features) +
             " are not both multiples of 128");
    if (has("mcg") && has("mul1")) fail(key + ": both mcg and mul1 markers are present; they are exclusive");
    if (has("mcg")) {
        const RawTensor& m = parts.at("mcg");
        if ((m.dtype != "I32" && m.dtype != "U32") || !m.shape.empty())
            fail(key + ".mcg: must be one int32 scalar, got " + m.dtype);
        L.mcg = to_part(m);
        L.has_mcg = true;
    }
    if (has("mul1")) {
        const RawTensor& m = parts.at("mul1");
        if ((m.dtype != "I32" && m.dtype != "U32") || !m.shape.empty())
            fail(key + ".mul1: must be one int32 scalar, got " + m.dtype);
        L.mul1 = to_part(m);
        L.has_mul1 = true;
    }
    L.codebook = L.has_mul1 ? "mul1" : L.has_mcg ? "mcg" : "3inst";
    if (L.half && L.codebook != "mul1")
        fail(key + ": bitrate " + std::to_string(L.K) + " needs the mul1 codebook, got " + L.codebook);
    const bool fp16_scales = has("suh") || has("svh");
    const bool legacy_scales = has("su") || has("sv");
    if (fp16_scales && legacy_scales) fail(key + ": has both suh/svh and su/sv scales");
    if (!fp16_scales && !legacy_scales) fail(key + ": no suh/svh (or legacy su/sv) scales");
    if (fp16_scales) {
        if (!has("suh") || !has("svh")) fail(key + ": suh and svh must be present together");
        for (const char* which : {"suh", "svh"}) {
            const RawTensor& s = parts.at(which);
            if (s.dtype != "F16" || s.shape.size() != 1)
                fail(key + "." + which + ": must be 1-D float16");
        }
        if (parts.at("suh").shape[0] != L.in_features)
            fail(key + ".suh: " + std::to_string(parts.at("suh").shape[0]) + " values, trellis has in " +
                 std::to_string(L.in_features));
        if (parts.at("svh").shape[0] != L.out_features)
            fail(key + ".svh: " + std::to_string(parts.at("svh").shape[0]) + " values, trellis has out " +
                 std::to_string(L.out_features));
        L.suh = to_part(parts.at("suh"));
        L.svh = to_part(parts.at("svh"));
        L.has_suh = L.has_svh = true;
        L.scale_format = "suh+svh";
    } else {
        if (!has("su") || !has("sv")) fail(key + ": su and sv (legacy scales) must be present together");
        for (const char* which : {"su", "sv"}) {
            const RawTensor& s = parts.at(which);
            if (s.dtype != "I16" || s.shape.size() != 1)
                fail(key + "." + which + ": must be 1-D int16 (packed sign bits)");
        }
        if (parts.at("su").shape[0] * 16 != L.in_features)
            fail(key + ".su: " + std::to_string(parts.at("su").shape[0]) + " words do not cover in " +
                 std::to_string(L.in_features));
        if (parts.at("sv").shape[0] * 16 != L.out_features)
            fail(key + ".sv: " + std::to_string(parts.at("sv").shape[0]) + " words do not cover out " +
                 std::to_string(L.out_features));
        L.su = to_part(parts.at("su"));
        L.sv = to_part(parts.at("sv"));
        L.has_su = L.has_sv = true;
        L.scale_format = "su+sv";
    }
    if (has("bias")) {
        const RawTensor& b = parts.at("bias");
        if (b.dtype != "F16" && b.dtype != "BF16" && b.dtype != "F32")
            fail(key + ".bias: dtype " + b.dtype + ", expected F16/BF16/F32");
        if (b.shape.size() != 1 || b.shape[0] != L.out_features)
            fail(key + ".bias: shape does not match out " + std::to_string(L.out_features));
        L.bias = to_part(b);
        L.has_bias = true;
    }
    return L;
}

void record_geometry(Plan& plan, const json& cfg, const json& src, const GraphEntry& entry, const std::string& hf_class) {
    for (const auto& key : entry.config_required) {
        if (!src.contains(key) || src[key].is_null())
            fail("config.json: missing " + key + " for " + hf_class + (entry.text_config ? " (text_config)" : ""));
        plan.geometry[key] = src[key].dump();
    }
    for (const auto& key : entry.config_optional) {
        if (src.contains(key) && !src[key].is_null()) plan.geometry[key] = src[key].dump();
    }
    if (plan.geometry.count("num_hidden_layers")) {
        const auto& v = plan.geometry["num_hidden_layers"];
        const long long n = std::strtoll(v.c_str(), nullptr, 10);
        if (n <= 0) fail("config.json: num_hidden_layers is not a positive integer: " + v);
    }
    (void)cfg;
}

}  // namespace

bool is_exl3_dir(const std::string& path) {
    std::error_code ec;
    const fs::path root(path);
    if (!fs::is_directory(root, ec)) return false;
    const fs::path cfgp = root / "config.json";
    if (!fs::is_regular_file(cfgp, ec)) return false;
    auto says_exl3 = [](const json& j) {
        if (!j.is_object() || !j.contains("quantization_config")) return false;
        const json& q = j["quantization_config"];
        if (!q.is_object() || !q.contains("quant_method") || !q["quant_method"].is_string()) return false;
        return q["quant_method"].get<std::string>() == "exl3";
    };
    try {
        std::ifstream f(cfgp);
        json cfg = json::parse(f);
        if (says_exl3(cfg)) return true;
    } catch (...) {
        return false;
    }
    const fs::path qp = root / "quantization_config.json";
    if (fs::is_regular_file(qp, ec)) {
        try {
            std::ifstream f(qp);
            json q = json::parse(f);
            if (q.is_object() && q.contains("quant_method") && q["quant_method"].is_string() &&
                q["quant_method"].get<std::string>() == "exl3")
                return true;
        } catch (...) {
            return false;
        }
    }
    return false;
}

bool enabled(bool flag) {
    if (flag) return true;
    const char* e = std::getenv("ONEBIT_EXL3");
    return e && *e && std::string(e) != "0";
}

bool enabled() { return enabled(false); }

Plan prepare(const std::string& path) {
    std::error_code ec;
    const fs::path root(path);
    if (!fs::is_directory(root, ec)) fail(path + ": not a directory");
    const fs::path cfgp = root / "config.json";
    if (!fs::is_regular_file(cfgp, ec)) fail(path + ": config.json is missing");
    Plan plan;
    plan.path = root.string();
    json cfg = read_json(cfgp, "config.json");
    if (!cfg.is_object()) fail("config.json: not a JSON object");
    json qcfg;
    if (cfg.contains("quantization_config") && cfg["quantization_config"].is_object()) {
        qcfg = cfg["quantization_config"];
    } else if (fs::is_regular_file(root / "quantization_config.json", ec)) {
        qcfg = read_json(root / "quantization_config.json", "quantization_config.json");
    }
    if (!qcfg.is_object() || !qcfg.contains("quant_method") || !qcfg["quant_method"].is_string() ||
        qcfg["quant_method"].get<std::string>() != "exl3")
        fail("config.json: quantization_config.quant_method is not exl3");
    plan.config_sha256 = sha256_text(read_text(cfgp, "config.json"));
    if (!cfg.contains("architectures") || !cfg["architectures"].is_array() || cfg["architectures"].empty() ||
        !cfg["architectures"][0].is_string())
        fail("config.json: architectures[0] is missing or not a string");
    plan.hf_class = cfg["architectures"][0].get<std::string>();
    if (!cfg.contains("model_type") || !cfg["model_type"].is_string())
        fail("config.json: model_type is missing or not a string");
    plan.model_type = cfg["model_type"].get<std::string>();
    const GraphEntry entry = load_graph_entry(plan.hf_class, plan.model_type);
    plan.graph = entry.graph;
    json geom_src = cfg;
    if (entry.text_config) {
        if (!cfg.contains("text_config") || !cfg["text_config"].is_object())
            fail("config.json: " + plan.hf_class + " needs a text_config object");
        geom_src = cfg["text_config"];
    }
    record_geometry(plan, cfg, geom_src, entry, plan.hf_class);
    const long long n_layers = std::strtoll(plan.geometry.count("num_hidden_layers")
                                                ? plan.geometry["num_hidden_layers"].c_str() : "0", nullptr, 10);
    if (!fs::is_regular_file(root / "tokenizer.json", ec) || fs::file_size(root / "tokenizer.json", ec) == 0)
        fail("missing tokenizer.json beside the shards");
    if (!fs::is_regular_file(root / "tokenizer_config.json", ec) && !fs::is_regular_file(root / "chat_template.jinja", ec))
        fail("missing tokenizer_config.json or chat_template.jinja beside the shards");

    // Shard list from model.safetensors.index.json, else the single model.safetensors.
    const fs::path index_path = root / "model.safetensors.index.json";
    std::map<std::string, std::string> weight_map;
    const bool have_index = fs::is_regular_file(index_path, ec);
    std::vector<std::string> shard_names;
    if (have_index) {
        const json idx = read_json(index_path, "model.safetensors.index.json");
        if (!idx.is_object() || !idx.contains("weight_map") || !idx["weight_map"].is_object() ||
            idx["weight_map"].empty())
            fail("model.safetensors.index.json: no weight_map");
        plan.index_sha256 = sha256_text(read_text(index_path, "model.safetensors.index.json"));
        std::set<std::string> names;
        for (const auto& [name, shard] : idx["weight_map"].items()) {
            if (!shard.is_string()) fail("model.safetensors.index.json: " + name + " does not name a shard");
            const std::string s = shard.get<std::string>();
            if (s.empty() || s.find('/') != std::string::npos || s.find('\\') != std::string::npos || s == "." ||
                s == ".." || s.rfind("..", 0) == 0)
                fail("model.safetensors.index.json: " + name + " names " + s +
                     ", which is not a shard file beside the index");
            if (s.size() <= 12 || s.compare(s.size() - 12, 12, ".safetensors") != 0)
                fail("model.safetensors.index.json: " + name + " does not name a .safetensors shard");
            weight_map[name] = s;
            names.insert(s);
        }
        shard_names.assign(names.begin(), names.end());
    } else {
        if (!fs::is_regular_file(root / "model.safetensors", ec))
            fail("no model.safetensors.index.json or model.safetensors in the directory");
        shard_names.push_back("model.safetensors");
    }

    std::map<std::string, RawTensor> tensors;
    std::string inventory_for_hash;
    plan.shards = shard_names;
    for (const std::string& shard : shard_names) {
        const fs::path sp = root / shard;
        if (!fs::is_regular_file(sp, ec)) fail("shard " + shard + ": file is missing");
        uint64_t fsize = 0;
        std::string hsha;
        std::vector<RawTensor> rows = read_safetensors_header(sp, shard, fsize, hsha);
        plan.shard_bytes += fsize;
        if (!have_index) plan.index_sha256 = hsha;
        for (const auto& r : rows) {
            if (have_index) {
                auto it = weight_map.find(r.name);
                if (it == weight_map.end())
                    fail("shard " + shard + ": tensor " + r.name + " is not listed in model.safetensors.index.json");
                if (it->second != shard)
                    fail("model.safetensors.index.json: " + r.name + " is assigned to " + it->second +
                         " but present in " + shard);
            }
            if (tensors.count(r.name)) fail("tensor " + r.name + " appears in more than one shard");
            plan.payload_bytes += r.bytes;
            inventory_for_hash += r.name + "|" + r.file + "|" + r.dtype + "|";
            for (uint64_t d : r.shape) inventory_for_hash += std::to_string(d) + ",";
            inventory_for_hash += "|" + std::to_string(r.offset) + "|" + std::to_string(r.bytes) + "\n";
            tensors.emplace(r.name, r);
        }
    }
    if (have_index) {
        for (const auto& [name, shard] : weight_map)
            if (!tensors.count(name))
                fail("model.safetensors.index.json: " + name + " is assigned to " + shard +
                     " but absent from that shard");
    }
    plan.content_sha256 = sha256_text(plan.config_sha256 + "\n" + plan.index_sha256 + "\n" + inventory_for_hash);

    // Group EXL3 components by base key; everything else stays a plain tensor (a bias with no trellis is plain).
    std::map<std::string, std::map<std::string, RawTensor>> pending;
    std::vector<RawTensor> plain;
    for (const auto& [name, r] : tensors) {
        const size_t dot = name.rfind('.');
        const std::string last = dot == std::string::npos ? std::string() : name.substr(dot + 1);
        if (dot != std::string::npos && dot > 0 && is_part(last)) {
            pending[name.substr(0, dot)][last] = r;
        } else {
            plain.push_back(r);
        }
    }
    std::map<std::string, std::map<std::string, RawTensor>> groups;
    for (const auto& [base, parts] : pending) {
        bool quant = parts.count("trellis") != 0;
        for (const auto& [k, r] : parts)
            if (is_quant_part(k)) quant = true;
        if (quant) {
            for (const char* req : {"mcg", "mul1"})
                if (parts.count(req)) quant = true;
            groups[base] = parts;
        } else {
            for (const auto& [k, r] : parts) plain.push_back(r);
        }
    }
    std::sort(plain.begin(), plain.end(), [](const RawTensor& a, const RawTensor& b) { return a.name < b.name; });

    std::map<std::string, std::string> slot_owner;
    std::set<std::string> features;
    std::vector<bool> layer_seen(static_cast<size_t>(std::max(0LL, n_layers)), false);
    auto note_layer = [&](const std::string& slot, const std::string& source) {
        if (slot.rfind("layers.", 0) != 0) return;
        size_t at = 7;
        while (at < slot.size() && std::isdigit(static_cast<unsigned char>(slot[at]))) ++at;
        if (at == 7) return;
        const long long idx = std::strtoll(slot.substr(7, at - 7).c_str(), nullptr, 10);
        if (idx < 0 || idx >= n_layers)
            fail(source + ": layer index " + std::to_string(idx) + " is outside num_hidden_layers " +
                 std::to_string(n_layers));
        layer_seen[static_cast<size_t>(idx)] = true;
    };
    auto claim = [&](const std::string& slot, const std::string& source) {
        auto it = slot_owner.find(slot);
        if (it != slot_owner.end()) fail(source + ": graph slot " + slot + " is already mapped by " + it->second);
        slot_owner[slot] = source;
    };

    for (const auto& [key, parts] : groups) {
        const PatternMatch m = map_name(entry.patterns, key, "linear", plan.graph);
        claim(m.slot, key);
        note_layer(m.slot, key);
        if (!m.feature.empty()) features.insert(m.feature);
        plan.linears.push_back(make_linear(key, m.slot, parts));
    }
    for (const auto& r : plain) {
        const PatternMatch m = map_name(entry.patterns, r.name, "tensor", plan.graph);
        claim(m.slot, r.name);
        note_layer(m.slot, r.name);
        if (!m.feature.empty()) features.insert(m.feature);
        plan.tensors.push_back({r.name, m.slot, m.feature, to_part(r)});
    }
    std::sort(plan.linears.begin(), plan.linears.end(),
              [](const Linear& a, const Linear& b) { return a.key < b.key; });
    std::sort(plan.tensors.begin(), plan.tensors.end(),
              [](const Tensor& a, const Tensor& b) { return a.key < b.key; });
    for (const char* need : {"embed_tokens", "final_norm", "lm_head"})
        if (!slot_owner.count(need)) fail(std::string("missing required graph slot ") + need + " for " + plan.graph);
    if (n_layers > 0) {
        for (long long i = 0; i < n_layers; ++i)
            if (!layer_seen[static_cast<size_t>(i)])
                fail("missing tensors for layer " + std::to_string(i) + " of " + std::to_string(n_layers));
    }
    plan.features.assign(features.begin(), features.end());
    for (const auto& f : plan.features)
        if (std::find(entry.refused_features.begin(), entry.refused_features.end(), f) != entry.refused_features.end())
            plan.unsupported_features.push_back(f);
    plan.notes.push_back("mapped by config/exl3-graphs.json");
    return plan;
}

std::string summary(const Plan& plan) {
    std::map<std::string, size_t> by_k;
    for (const auto& l : plan.linears) {
        std::string k = std::to_string(static_cast<int>(std::floor(l.K)));
        if (l.half) {
            k = (l.K == 1.5 ? "1.5" : l.K == 2.5 ? "2.5" : l.K == 3.5 ? "3.5" : l.K == 4.5 ? "4.5"
                 : l.K == 5.5 ? "5.5" : l.K == 6.5 ? "6.5" : l.K == 7.5 ? "7.5" : k);
        }
        by_k[k]++;
    }
    std::string ks;
    for (const auto& [k, n] : by_k) {
        if (!ks.empty()) ks += "+";
        ks += k + ":" + std::to_string(n);
    }
    return "EXL3: " + plan.hf_class + " (model_type=" + plan.model_type + ") -> graph " + plan.graph + ": " +
           std::to_string(plan.linears.size()) + " linears (" + ks + "), " + std::to_string(plan.tensors.size()) +
           " plain tensors, " + std::to_string(plan.shards.size()) + " shards, " +
           std::to_string(plan.payload_bytes) + " payload bytes, " + std::to_string(plan.shard_bytes) +
           " shard bytes; features=[" + join_known(plan.features) + "]; unsupported=[" +
           join_known(plan.unsupported_features) + "]";
}

std::string plan_json(const Plan& plan) {
    auto part_json = [](const Part& p) {
        json j{{"tensor", p.tensor}, {"file", p.file}, {"dtype", p.dtype}, {"shape", p.shape},
               {"offset", p.offset}, {"bytes", p.bytes}};
        return j;
    };
    json j;
    j["schema"] = "exl3-loader-plan/1";
    j["path"] = plan.path;
    j["hf_class"] = plan.hf_class;
    j["model_type"] = plan.model_type;
    j["graph"] = plan.graph;
    j["config_sha256"] = plan.config_sha256;
    j["index_sha256"] = plan.index_sha256;
    j["content_sha256"] = plan.content_sha256;
    j["shards"] = plan.shards;
    j["shard_bytes"] = plan.shard_bytes;
    j["payload_bytes"] = plan.payload_bytes;
    j["geometry"] = plan.geometry;
    j["features"] = plan.features;
    j["unsupported_features"] = plan.unsupported_features;
    j["notes"] = plan.notes;
    json ls = json::array();
    for (const auto& l : plan.linears) {
        json x{{"key", l.key}, {"slot", l.slot}, {"K", l.K}, {"half", l.half}, {"codebook", l.codebook},
               {"scale_format", l.scale_format}, {"tiles_in", l.tiles_in}, {"tiles_out", l.tiles_out},
               {"in_features", l.in_features}, {"out_features", l.out_features},
               {"trellis", part_json(l.trellis)}};
        if (l.has_suh) x["suh"] = part_json(l.suh);
        if (l.has_svh) x["svh"] = part_json(l.svh);
        if (l.has_su) x["su"] = part_json(l.su);
        if (l.has_sv) x["sv"] = part_json(l.sv);
        if (l.has_mcg) x["mcg"] = part_json(l.mcg);
        if (l.has_mul1) x["mul1"] = part_json(l.mul1);
        if (l.has_bias) x["bias"] = part_json(l.bias);
        ls.push_back(x);
    }
    j["linears"] = ls;
    json ts = json::array();
    for (const auto& t : plan.tensors) {
        ts.push_back(json{{"key", t.key}, {"slot", t.slot}, {"feature", t.feature}, {"part", part_json(t.part)}});
    }
    j["tensors"] = ts;
    return j.dump(1);
}

}  // namespace onebit::exl3
