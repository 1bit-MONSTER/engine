#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regenerates npu/gguf_dequant_tables.h from ggml-common.h's GGML_TABLE_BEGIN blocks.

The I-quants (IQ2_XXS..IQ4_XS, IQ1_S/M) decode through lookup tables that live in ggml-common.h. This
module (npu/gguf_dequant.cpp) is the q4nx pack pipeline's decoder and does not link ggml, so the tables
are copied here. A table that drifts from ggml-common.h would decode weights that differ from what
llama.cpp loads, so this file is the only way it is generated and the golden test pins the output to
gguf.quants where an oracle exists.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "third_party", "llama.cpp", "ggml", "src", "ggml-common.h")
OUT = os.path.join(HERE, "gguf_dequant_tables.h")

HEADER = """// Copyright 2026 bong-water-water-bong
//
// engine#3848 item 3, step 3c (back): the lookup tables ggml's I-quants decode through, copied
// verbatim from third_party/llama.cpp/ggml/src/ggml-common.h (GGML_TABLE_BEGIN blocks) so this
// module does not link ggml. Regenerate with:
//   python3 npu/gguf_dequant_tables.py
#pragma once
#include <cstdint>

#define NGRID_IQ1S 2048
#define IQ1S_DELTA 0.125f
#define IQ1M_DELTA 0.125f

"""

def main():
    with open(SRC) as f:
        src = f.read()
    start = src.index("GGML_TABLE_BEGIN(uint8_t, kmask_iq2xs, 8)")
    iq1s = src.index("GGML_TABLE_BEGIN(uint64_t, iq1s_grid, NGRID_IQ1S)")
    end = src.index("\n", src.index("GGML_TABLE_END()", iq1s)) + 1
    sect = src[start:end]
    # GGML_TABLE_BEGIN(type, name, size) -> static const type name[size] = {
    def repl(m):
        ty, name, size = m.group(1), m.group(2), m.group(3)
        return "static const %s %s[%s] = {" % (ty, name, size)
    sect = re.sub(r"GGML_TABLE_BEGIN\(\s*(\w+)\s*,\s*(\w+)\s*,\s*([^)]+)\s*\)", repl, sect)
    sect = sect.replace("GGML_TABLE_END()", "};")
    # ggml-common.h guards iq1s_grid behind #if defined(GGML_COMMON_IMPL_C) || defined(GGML_COMMON_IMPL_CPP)
    sect = "\n".join(l for l in sect.splitlines() if not l.startswith("#if defined(GGML_COMMON_IMPL"))
    sect = sect.replace("#endif // GGML_COMMON_IMPL", "")
    sect = "\n".join(l for l in sect.splitlines() if l.strip() != "#endif") + "\n"
    with open(OUT, "w") as f:
        f.write(HEADER + sect)
    print("wrote", OUT, len(sect.splitlines()) + len(HEADER.splitlines()), "lines")

if __name__ == "__main__":
    main()
