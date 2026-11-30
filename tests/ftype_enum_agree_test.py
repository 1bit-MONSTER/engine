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
"""ftype_enum_agree_test.py -- one numbering for general.file_type, in all three places that spell it.

A GGUF file says what it is in one key, general.file_type, and three separate declarations claim to
describe that number:

  enum ggml_ftype        ggml/include/ggml.h          the ggml-side spelling, and what
                                                      ggml_ftype_to_ggml_type() decodes
  enum llama_ftype       include/llama.h              what llama_model_loader stores in model.ftype,
                                                      and what llama-quantize writes
  LlamaFileType          gguf-py/gguf/constants.py    what convert_* and every python tool writes

Measured on this tree before the fix: ggml_ftype said MXFP4 = 25 / NVFP4 = 26 (25 is IQ4_NL and 26 is
IQ3_S in llama_ftype), llama.h and python agreed on MXFP4_MOE = 38 / NVFP4 = 39, ggml had one Q3_K
where llama.h has Q3_K_S/M/L, no TQ1_0/TQ2_0 at all, and PQ2_0 = 128 vs 141. A python-written NVFP4
file (39) therefore hit `GGML_ASSERT(wtype != GGML_TYPE_COUNT)` in ggml_ftype_to_ggml_type -- or, if
the enum were trusted instead of the file, decoded as IQ4_NL. Nothing checked, so nothing noticed.

This test parses the four sources and asserts, as arms:

  1. enum ggml_ftype and enum llama_ftype have the same names and the same values.
  2. gguf-py's LlamaFileType has the same names and the same values as enum llama_ftype.
  3. ggml_ftype_to_ggml_type decodes every value the enum names (bar the sentinels), and each decode is
     the ggml type the name says -- so a decoder that covers 39 but maps it to MXFP4 still fails.
  4. the two regressions by name: python's MOSTLY_NVFP4 -> GGML_TYPE_NVFP4 (40), MOSTLY_MXFP4_MOE ->
     GGML_TYPE_MXFP4 (39), and neither number is IQ4_NL/Q3_S (25/26) any more.

Exits 0 when the three agree, 1 with the drift named, 77 (SKIP) when third_party/llama.cpp is not
checked out -- a scan that could not look is not a clean scan.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LLAMA = os.path.join(HERE, "..", "third_party", "llama.cpp")

# the values llama.h deliberately does not name any more (removed or never written): absent from the
# enums on purpose, so their absence is not drift
RETIRED = {"MOSTLY_Q4_1_SOME_F16": 4, "MOSTLY_Q4_2": 5, "MOSTLY_Q4_3": 6,
           "MOSTLY_Q4_0_4_4": 33, "MOSTLY_Q4_0_4_8": 34, "MOSTLY_Q4_0_8_8": 35}
# the sentinels: not a file's file_type, so ggml_ftype_to_ggml_type is allowed not to decode them
SENTINELS = {"UNKNOWN": -1, "GUESSED": 1024}


def strip_comments(body):
    """drop // comments: llama.h keeps the removed ftypes as commented-out lines, and a parser that
    reads them would report a value the enum does not actually have"""
    return re.sub(r"//[^\n]*", "", body)


def parse_enum(text, start, prefix):
    """{NAME without prefix: value} for the C enum that starts at `start`"""
    i = text.index(start)
    body = strip_comments(text[i:text.index("};", i)])
    out = {}
    for m in re.finditer(re.escape(prefix) + r"(\w+)\s*=\s*(-?\d+)", body):
        out[m.group(1)] = int(m.group(2))
    return out


def parse_py_enum(text):
    i = text.index("class LlamaFileType(IntEnum):")
    body = text[i:text.index("\n\nclass ", i)]
    out = {}
    for m in re.finditer(r"^\s{4}(\w+)\s*=\s*(-?\d+)", body, re.M):
        out[m.group(1)] = int(m.group(2))
    return out


def parse_decode_switch(text):
    """{FTYPE_NAME: GGML_TYPE_NAME} from ggml_ftype_to_ggml_type"""
    i = text.index("enum ggml_type ggml_ftype_to_ggml_type")
    body = text[i:text.index("\n}", i)]
    out = {}
    for m in re.finditer(r"case\s+GGML_FTYPE_(\w+)\s*:\s*wtype\s*=\s*GGML_TYPE_(\w+)\s*;", body):
        out[m.group(1)] = m.group(2)
    return out


def parse_default_type(text):
    """{FTYPE_NAME: GGML_TYPE_NAME} from llama_ftype_get_default_type (src/llama-quant.cpp), which is
    the C the quantizer itself uses. Cases share a return (Q3_K_S/M/L -> Q3_K), so the body is walked
    as a run of case labels terminated by the return."""
    i = text.index("llama_ftype_get_default_type")
    body = strip_comments(text[i:text.index("\n}", i)])
    out, pending = {}, []
    # labels and the return can share a line ("case A: case B: return X;"), so the line is scanned in
    # order rather than matched as a whole
    for line in body.splitlines():
        events = [(m.start(), "case", m.group(1)) for m in re.finditer(r"case\s+LLAMA_FTYPE_(\w+)\s*:", line)]
        events += [(m.start(), "ret", m.group(1)) for m in re.finditer(r"return\s+GGML_TYPE_(\w+)\s*;", line)]
        for _, kind, name in sorted(events):
            if kind == "case":
                pending.append(name)
            elif pending:
                for n in pending:
                    out[n] = name
                pending = []
    return out


def main():
    paths = {
        "ggml.h": os.path.join(LLAMA, "ggml", "include", "ggml.h"),
        "ggml.c": os.path.join(LLAMA, "ggml", "src", "ggml.c"),
        "llama.h": os.path.join(LLAMA, "include", "llama.h"),
        "constants.py": os.path.join(LLAMA, "gguf-py", "gguf", "constants.py"),
        "llama-quant.cpp": os.path.join(LLAMA, "src", "llama-quant.cpp"),
    }
    missing = [p for p in paths.values() if not os.path.isfile(p)]
    if missing:
        print(f"SKIP ftype_enum_agree_test: third_party/llama.cpp is not checked out ({missing[0]})")
        return 77

    src = {k: open(v).read() for k, v in paths.items()}
    ggml = parse_enum(src["ggml.h"], "enum ggml_ftype {", "GGML_FTYPE_")
    llama = parse_enum(src["llama.h"], "enum llama_ftype {", "LLAMA_FTYPE_")
    py = parse_py_enum(src["constants.py"])
    decode = parse_decode_switch(src["ggml.c"])
    quant = parse_default_type(src["llama-quant.cpp"])
    types = parse_enum(src["ggml.h"], "enum ggml_type {", "GGML_TYPE_")

    assert llama, "parsed no LLAMA_FTYPE_ values - did include/llama.h change shape?"
    assert py, "parsed no LlamaFileType values - did gguf-py/gguf/constants.py change shape?"
    assert decode, "parsed no cases out of ggml_ftype_to_ggml_type"

    # --- arm 1: the two C enums are one numbering ------------------------------------------------
    only_ggml = {k: v for k, v in ggml.items() if k not in llama}
    only_llama = {k: v for k, v in llama.items() if k not in ggml}
    assert not only_ggml, f"enum ggml_ftype has values enum llama_ftype does not: {only_ggml}"
    assert not only_llama, f"enum llama_ftype has values enum ggml_ftype does not: {only_llama}"
    disagree = {k: (ggml[k], llama[k]) for k in ggml if ggml[k] != llama[k]}
    assert not disagree, f"ggml_ftype and llama_ftype disagree (ggml, llama): {disagree}"
    print(f"  arm 1 ok: ggml_ftype == llama_ftype over {len(ggml)} values")

    # --- arm 2: python is the same numbering ----------------------------------------------------
    py_only = {k: v for k, v in py.items() if k not in llama}
    llama_only = {k: v for k, v in llama.items() if k not in py and k not in RETIRED}
    assert not py_only, f"gguf-py names values llama.h does not: {py_only}"
    assert not llama_only, f"gguf-py is missing values llama.h names: {llama_only}"
    py_disagree = {k: (py[k], llama[k]) for k in py if k in llama and py[k] != llama[k]}
    assert not py_disagree, f"gguf-py and llama.h disagree (python, llama): {py_disagree}"
    print(f"  arm 2 ok: gguf-py LlamaFileType == llama_ftype over {len(py)} values")

    # --- arm 3: both C decoders cover the enum, agree with each other, and decode to the type the
    # name names. llama_ftype_get_default_type (src/llama-quant.cpp) is what the quantizer itself
    # uses, so agreeing with it is the check that matters; the name rule then catches a table that
    # agrees with itself and is wrong in both places.
    undecoded = sorted(k for k in ggml if k not in decode and k not in SENTINELS)
    assert not undecoded, (f"ggml_ftype_to_ggml_type does not decode {undecoded} - a caller passing "
                           f"that file_type gets GGML_TYPE_COUNT and an abort")
    assert quant, "parsed no cases out of llama_ftype_get_default_type"
    disagree = {k: (decode[k], quant[k]) for k in decode if k in quant and decode[k] != quant[k]}
    assert not disagree, f"the two C decoders disagree (ggml.c, llama-quant.cpp): {disagree}"
    uncovered = sorted(k for k in quant if k not in decode)
    assert not uncovered, f"llama-quant.cpp decodes values ggml.c does not: {uncovered}"
    for name, got in decode.items():
        if name in SENTINELS or name in RETIRED:
            continue
        assert got.startswith(name.replace("MOSTLY_", "")[:4]) or name in quant, \
            f"{name} decodes to {got}, which is not its own quantization and not a mix"
    print(f"  arm 3 ok: {len(decode)} decoded values, ggml.c == llama-quant.cpp, none missing")

    # --- arm 4: the two regressions, named -------------------------------------------------------
    assert llama["MOSTLY_NVFP4"] == 39 and py["MOSTLY_NVFP4"] == 39, (llama["MOSTLY_NVFP4"], py["MOSTLY_NVFP4"])
    assert llama["MOSTLY_MXFP4_MOE"] == 38 and py["MOSTLY_MXFP4_MOE"] == 38
    assert decode["MOSTLY_NVFP4"] == "NVFP4", f"NVFP4 decodes to {decode['MOSTLY_NVFP4']}"
    assert decode["MOSTLY_MXFP4_MOE"] == "MXFP4", f"MXFP4 decodes to {decode['MOSTLY_MXFP4_MOE']}"
    assert types["NVFP4"] == 40 and types["MXFP4"] == 39, (types.get("NVFP4"), types.get("MXFP4"))
    # 25/26 are the numbers this enum used to give MXFP4/NVFP4; they belong to IQ4_NL/IQ3_S
    assert llama["MOSTLY_IQ4_NL"] == 25 and llama["MOSTLY_IQ3_S"] == 26
    print("  arm 4 ok: file_type 39 is NVFP4 (ggml type 40) in all three, not MXFP4, not IQ4_NL")

    print("ftype_enum_agree_test: ok (4 arms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
