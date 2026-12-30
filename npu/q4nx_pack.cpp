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
// engine#3848 item 3, step 3d: the pipeline. No ggml, no python: gguf_kv.h reads the header, and the
// rest is the pieces item 3 built.
#include "q4nx_pack.h"

#include <cstdio>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <map>
#include <regex>
#include <vector>

#include "gguf_dequant.h"     // the type numbers and the block layout (bytes per element)
#include "gguf_kv.h"          // the header reader (kv pairs, tensor table, data_start)
#include "q4nx_blob.h"        // encode_tensor
#include "q4nx_blocks.h"     // f16_to_f32
#include "forward/include/file_create.h"   // 0600, never through a symlink: these hold weights and the serve's config
#include "q4nx_config.h"      // q4nx_config_from_gguf (item 3 step 2)
#include "q4nx_container.h"   // write_container
#include "q4nx_names.h"       // part_of/is_router (through q4nx_plan)
#include "q4nx_plan.h"        // plan/blob_shape/Kind

namespace onebit::npu {
namespace {

// The bytes a GGUF tensor occupies: its element count over the type's block size, times the block.
bool tensor_bytes(uint32_t type, uint64_t elements, uint64_t & bytes, std::string & err) {
    uint64_t block_elems = 0, block_bytes = 0;
    if (!q4nx::dequant_layout(type, block_elems, block_bytes, err)) {
        return false;
    }
    if (elements % block_elems != 0) {
        err = std::to_string(elements) + " elements is not a whole number of " + std::to_string(block_elems) +
              "-element blocks (ggml type " + std::to_string(type) + ")";
        return false;
    }
    bytes = elements / block_elems * block_bytes;
    return true;
}

bool read_at(std::ifstream & f, uint64_t at, uint64_t n, std::vector<uint8_t> & out, std::string & err) {
    out.resize(static_cast<size_t>(n));
    f.seekg(static_cast<std::streamoff>(at));
    if (n != 0 && !f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(n))) {
        err = "short read at " + std::to_string(at) + " (" + std::to_string(n) + " bytes)";
        return false;
    }
    return true;
}

// C1_G16 (types 45/46) is a row-plus-companion layout, not self-describing: the row bytes are
// k/2 + k/16 with the per-row F16 scale in `<name>.c1_rows` ([rows, experts]) and the 256 (d, m)
// pairs in `<name>.c1_table` ([2, 256, experts]). Decode every expert's rows to f32; the encoder
// then takes those values the same way it takes a dequantushed block tensor.
bool decode_c1(onebit::GgufHeader & header, std::ifstream & f, const onebit::GgufTensorInfo & src,
               uint64_t rows, uint64_t cols, std::vector<float> & values, std::string & err) {
    const uint64_t k = cols;
    const uint64_t row_bytes = k / 2 + k / 16;
    const uint64_t experts = src.dims.size() == 3 ? src.dims[2] : 1;
    const uint64_t per = src.dims.size() == 3 ? src.dims[1] : rows;  // rows per expert
    if (per * experts != rows) {
        err = src.name + ": row count " + std::to_string(rows) + " is not " + std::to_string(per) + " x " + std::to_string(experts);
        return false;
    }
    const std::string base = src.name.substr(0, src.name.rfind('.'));
    const onebit::GgufTensorInfo * rinfo = header.tensor(base + ".c1_rows");
    const onebit::GgufTensorInfo * tinfo = header.tensor(base + ".c1_table");
    if (rinfo == nullptr || tinfo == nullptr) {
        err = "C1_G16 needs the .c1_rows and .c1_table companion tensors (missing for " + src.name + ")";
        return false;
    }
    if (rinfo->type != 1 || tinfo->type != 1) {
        err = src.name + ": .c1_rows/.c1_table must be F16, they are ggml types " + std::to_string(rinfo->type) +
              "/" + std::to_string(tinfo->type);
        return false;
    }
    if (rinfo->dims.size() != 2 || rinfo->dims[0] != per || rinfo->dims[1] != experts) {
        err = src.name + ": .c1_rows is not [" + std::to_string(per) + ", " + std::to_string(experts) + "]";
        return false;
    }
    if (tinfo->dims.size() != 3 || tinfo->dims[0] != 2 || tinfo->dims[1] != 256 || tinfo->dims[2] != experts) {
        err = src.name + ": .c1_table is not [2, 256, " + std::to_string(experts) + "]";
        return false;
    }
    std::vector<uint8_t> rbytes, tbytes, row;
    if (!read_at(f, header.data_start + rinfo->offset, per * experts * 2, rbytes, err) ||
        !read_at(f, header.data_start + tinfo->offset, 2 * 256 * experts * 2, tbytes, err)) {
        err = src.name + ": " + err;
        return false;
    }
    values.resize(static_cast<size_t>(rows * cols));
    for (uint64_t e = 0; e < experts; ++e) {
        std::vector<float> table(2 * 256);
        for (size_t i = 0; i < table.size(); ++i) {
            const size_t at = (e * 256 * 2 + i) * 2;
            table[i] = q4nx::f16_to_f32(static_cast<uint16_t>(tbytes[at] | (tbytes[at + 1] << 8)));
        }
        for (uint64_t r = 0; r < per; ++r) {
            const size_t rat = (e * per + r) * 2;
            const float scale = q4nx::f16_to_f32(static_cast<uint16_t>(rbytes[rat] | (rbytes[rat + 1] << 8)));
            if (!read_at(f, header.data_start + src.offset + (e * per + r) * row_bytes, row_bytes, row, err)) {
                err = src.name + ": " + err;
                return false;
            }
            std::vector<float> decoded;
            if (!q4nx::dequantize_c1_g16_row(src.type, row.data(), row.size(), k, scale, table.data(), decoded, err)) {
                err = src.name + ": " + err;
                return false;
            }
            std::copy(decoded.begin(), decoded.end(), values.begin() + static_cast<std::ptrdiff_t>((e * per + r) * cols));
        }
    }
    return true;
}


std::string basename(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string dirname_of(const std::string & path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string(".") : path.substr(0, slash);
}

bool copy_file(const std::string & from, const std::string & to) {
    std::ifstream in(from, std::ios::binary);
    if (!in) {
        return false;
    }
    // 0600 and O_NOFOLLOW (file_create.h): what is copied here is a weight file or the tokenizer beside it.
    std::FILE * out = onebit_fopen_private_wb(to.c_str());
    if (out == nullptr) {
        return false;
    }
    std::vector<char> buf(1u << 16);
    bool              ok = true;
    while (in) {
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = in.gcount();
        if (got > 0 && std::fwrite(buf.data(), 1, static_cast<size_t>(got), out) != static_cast<size_t>(got)) {
            ok = false;
            break;
        }
    }
    if (std::fclose(out) != 0) {
        ok = false;
    }
    return ok && !in.bad();
}

}  // namespace

bool q4nx_pack(const Q4nxPackOptions & opt, Q4nxPackSummary & out, std::string & err) {
    out = Q4nxPackSummary();
    if (opt.gguf.empty() || opt.out_dir.empty()) {
        err = "a source GGUF and an output directory are both required";
        return false;
    }
    // the value is recorded in config.json and tells forward-serve which kernel family to build for, so
    // the API refuses a layout no family implements rather than only the CLI doing it
    if (opt.weight_layout != "rm" && opt.weight_layout != "b8") {
        err = "weight layout '" + opt.weight_layout + "' is neither rm nor b8";
        return false;
    }

    onebit::GgufHeader header;
    if (!onebit::gguf_read_header(opt.gguf, &header)) {
        err = "cannot read the GGUF header of " + opt.gguf;
        return false;
    }

    // the planner sees names and dimensions only, which is all it decides on
    std::vector<q4nx::Tensor> tensors;
    tensors.reserve(header.tensors.size());
    for (const auto & t : header.tensors) {
        tensors.push_back({t.name, t.dims});
    }
    std::vector<q4nx::Planned> items;
    if (!q4nx::plan(tensors, items, err)) {
        return false;  // BEFORE the output directory exists: a refusal leaves no empty directory
    }

    std::ifstream f(opt.gguf, std::ios::binary);
    if (!f) {
        err = "cannot open " + opt.gguf;
        return false;
    }

    // the pattern is validated before anything is read, so a bad regex is an argv-time refusal rather
    // than an exception in the middle of a repack
    std::regex pattern;
    if (!opt.dtype8.empty()) {
        try {
            pattern = std::regex(opt.dtype8);
        } catch (const std::regex_error & e) {
            err = "dtype8 pattern '" + opt.dtype8 + "' is not a regular expression: " + e.what();
            return false;
        }
    }

    std::vector<Q4nxBlob> blobs;
    blobs.reserve(items.size());
    for (const auto & item : items) {
        const onebit::GgufTensorInfo * src = header.tensor(item.gguf_name);
        if (src == nullptr) {
            err = "the planner named " + item.gguf_name + ", which the header does not have";
            return false;
        }
        uint64_t elements = 1;
        for (uint64_t d : src->dims) {
            elements *= d;
        }
        const bool is_c1 = src->type == q4nx::kTypeC1_G16_K512 || src->type == q4nx::kTypeC1_G16_K2048;
        uint64_t bytes = 0;
        std::vector<uint8_t> raw;
        if (!is_c1) {
            if (!tensor_bytes(src->type, elements, bytes, err)) {
                err = item.gguf_name + ": " + err;
                return false;
            }
            if (!read_at(f, header.data_start + src->offset, bytes, raw, err)) {
                err = item.gguf_name + ": " + err;
                return false;
            }
        }

        // the geometry the encoder takes: cols is ne0, rows is ne1 -- times the expert count for a stack
        uint64_t rows = 0, cols = 0;
        if (item.kind == q4nx::Kind::bf16) {
            rows = 1;
            cols = elements;
        } else if (src->dims.size() >= 2) {
            cols = src->dims[0];
            if (item.kind == q4nx::Kind::expert_tiles) {
                // the planner only calls a 3-D tensor an expert stack, so dims[2] exists -- but this read
                // happens BEFORE blob_shape re-asks, and a repack that trusts an invariant it does not
                // check is one refactor away from reading past the vector (audited by hand against the
                // XTF-CodeAudit categories: boundary + truncation)
                if (src->dims.size() != 3) {
                    err = item.gguf_name + ": the planner called this an expert stack but it has " +
                          std::to_string(src->dims.size()) + " dimensions";
                    return false;
                }
                rows = src->dims[1] * src->dims[2];
            } else {
                rows = src->dims[1];
            }
        } else {
            err = item.gguf_name + ": a tiled tensor needs two dimensions";
            return false;
        }

        // which chunk: q4_1 by default, Q8 where --dtype8 names this tensor -- except on a type whose own
        // blocks are already the container's 4-bit parts, where 8 bits can only make it bigger (the
        // converter prints "already exact at 4 bits" and keeps q4_1 for exactly this case)
        // the converter's rule has THREE conjuncts, and this had two: `kind != "bf16"` is the one that
        // matters for a name like `embed_tokens` or a router, where the tensor is written bf16 whatever the
        // pattern says. Without it the counter reported Q8 chunks that were never written (6 + 15 + 1 = 22
        // for a 21-tensor model) while the bytes were right -- a wrong number in the one line a reviewer
        // reads to check that a repack did what they asked.
        const bool want_q8 = !opt.dtype8.empty() && item.kind != q4nx::Kind::bf16 &&
                             !q4nx::has_exact_split(src->type) && std::regex_search(item.q4nx_name, pattern);
        const uint64_t chunk = want_q8 ? q4nx::kChunkQ8 : q4nx::kTile;
        out.dtype8 += want_q8 ? 1 : 0;
        // the containers' APIs take the geometry as `int` (npu/pack_import's Q4, q4nx_encode): no model this
        // engine ships comes near that, but a silent narrowing here would repack a giant tensor as a
        // smaller one rather than refuse it
        if (rows > 0x7fffffffULL || cols > 0x7fffffffULL) {
            err = item.gguf_name + ": " + std::to_string(rows) + " x " + std::to_string(cols) +
                  " does not fit the container API's 32-bit geometry";
            return false;
        }
        q4nx::Encoded enc;
        std::string   why;
        if (is_c1) {
            std::vector<float> values;
            if (!decode_c1(header, f, *src, rows, cols, values, err)) {
                err = item.gguf_name + ": " + err;
                return false;
            }
            if (!q4nx::encode_values(values, rows, cols, item.kind, chunk, enc, why)) {
                err = item.gguf_name + ": " + why;
                return false;
            }
        } else if (!q4nx::encode_tensor(src->type, raw.data(), raw.size(), rows, cols, item.kind, chunk, enc, why)) {
            err = item.gguf_name + ": " + why;
            return false;
        }

        Q4nxBlob blob;
        blob.name  = item.q4nx_name;
        blob.bf16  = item.kind == q4nx::Kind::bf16;
        blob.bytes = std::move(enc.bytes);
        // the recorded shape: the planner's own answer, so the container cannot disagree with the plan
        q4nx::Tensor planned_tensor{src->name, src->dims};
        if (!q4nx::blob_shape(planned_tensor, item.kind, chunk, blob.shape, why)) {
            err = item.gguf_name + ": " + why;
            return false;
        }
        out.exact += enc.exact ? 1 : 0;
        out.requant += enc.exact ? 0 : 1;
        blobs.push_back(std::move(blob));
    }

    Q4nxPackResult res;
    if (!write_container(opt.out_dir, blobs, basename(opt.gguf), opt.dtype8, res, err)) {
        return false;
    }
    out.tensors    = res.tensors;
    out.file_bytes = res.file_bytes;

    // config.json: item 3 step 2's writer, gated on the converter's own output
    Q4nxConfigOptions cfg_opt;
    cfg_opt.converter     = "tools/gguf_to_q4nx.py";
    cfg_opt.weight_layout = opt.weight_layout;
    const Q4nxConfig cfg = q4nx_config_from_gguf(opt.gguf, cfg_opt);
    if (!cfg.ok) {
        err = "config.json: " + cfg.concern;
        return false;
    }
    {
        // 0600 and O_NOFOLLOW: the serve reads this back, but it is ours and it is created at a predictable
        // name -- file_create.h's rule for anything that is not a shared cache.
        std::FILE * c = onebit_fopen_private_wb((opt.out_dir + "/config.json").c_str());
        if (c == nullptr) {
            err = "cannot write " + opt.out_dir + "/config.json";
            return false;
        }
        const bool wrote = std::fwrite(cfg.json.data(), 1, cfg.json.size(), c) == cfg.json.size() &&
                           std::fclose(c) == 0;
        if (!wrote) {
            err = "cannot write " + opt.out_dir + "/config.json";
            return false;
        }
    }

    // the tokenizer: the converter copies it when the source directory has one and warns when it does
    // not, because a container without it is a directory `1bit forward-serve` refuses
    const std::string tok_dir = opt.tokenizer_dir.empty() ? dirname_of(opt.gguf) : opt.tokenizer_dir;
    for (const char * name : {"tokenizer.json", "tokenizer_config.json"}) {
        const std::string from = tok_dir + "/" + name;
        std::ifstream     probe(from);
        if (probe && copy_file(from, opt.out_dir + "/" + name)) {
            out.tokenizer_copied = true;
        }
    }
    return true;
}

}  // namespace onebit::npu
