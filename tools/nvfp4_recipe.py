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
"""nvfp4_recipe.py -- a 27B-class GGUF quantized to NVFP4, optionally in a rotated basis.

    tools/nvfp4_recipe.py SRC.gguf DST.gguf [--block 64|128|256|1024 | --no-rotate]
                                           [--format nvfp4|mxfp4] [--quantize-bin PATH]
                                           [--threads N] [--pure] [--stamp PATH]
                                           [--keep-folded PATH] [--dry-run] [--self-test]

The recipe is two steps and the order is not negotiable: rotate the weights offline with
tools/hadamard_fold.py, THEN quantize with llama-quantize (llama-quant.cpp copies the
prism.hadamard.* keys into the quantized file, so the loader still knows to rotate the
activation). Quantizing first and rotating after is not a thing: the fold needs F32/F16/BF16.

INVARIANTS this tool enforces before it writes a byte (each one refuses, it does not warn):

  1. NVFP4 packs 64 values as four 16-value sub-blocks (QK_NVFP4 = 64, QK_NVFP4_SUB = 16,
     ggml/src/ggml-common.h), and each sub-block carries its own UE4M3 scale. So the rotation
     block must be a MULTIPLE OF 64 and must therefore also be aligned to the 16-value
     sub-blocks: 64, 128, 256 and 1024 are the candidate sizes. A rotation that straddles a
     quantization block boundary moves energy between two independently-scaled sub-blocks, which
     is the exact direction this lever does not want.
  2. The block must be a power of two -- the transform is a Walsh-Hadamard matrix, and
     tools/hadamard_fold.py builds it by doubling.
  3. Every folded tensor's input width (dims[0], the dimension the rotation runs along and the
     dimension the quantizer blocks along) must be a multiple of the block. A tensor that does
     not divide is a refusal, not a skip: a file half in the plain basis and half in the rotated
     one is a model whose next token nobody can predict.
  4. Only F32/F16/BF16 weights can be folded. A quantized input is refused with the command that
     produces a foldable one.
  5. MXFP8 is refused: ggml has no MXFP8 type. It is also the one format the rotation data says
     never to rotate (docs/nvfp4-recipe.md), so there is nothing here to fold it for.
  6. The written file's general.file_type must be the llama_ftype of the format (39 NVFP4,
     38 MXFP4). This is checked after llama-quantize returns, because the two C enums in this
     tree have disagreed about NVFP4 before (tests/ftype_enum_agree_test.py).

MXFP4 is the format where rotation is a WIN (+1.17 avg at block 32 in the sweep recorded in
docs/nvfp4-recipe.md); NVFP4 is the one where it is a LOSS (-0.45 avg), because NVFP4's per-16
E4M3 scale already absorbs the outliers and the residual error then sits in the near-maximal
values a rotation pushes there. --block exists so that A/B can be run on the same source, and
--no-rotate is the default-shaped arm of it: the same recipe, one level up.

Provenance: a JSON stamp next to the output (--stamp to move it) records the source sha256 and
size, the block size, the fold flags, the quantizer binary and argv, the output sha256, and the
tensor counts. It is printed on stdout as one line too, so a shell log keeps it.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hadamard_fold as hf  # noqa: E402

DOC = __doc__ or ""

# ggml/include/ggml.h: GGML_TYPE_MXFP4 = 39, GGML_TYPE_NVFP4 = 40
# include/llama.h:   LLAMA_FTYPE_MOSTLY_MXFP4_MOE = 38, LLAMA_FTYPE_MOSTLY_NVFP4 = 39
FORMATS = {
    "nvfp4": {"type": 40, "block": 64, "sub": 16, "ftype": 39, "quantize": "NVFP4"},
    "mxfp4": {"type": 39, "block": 32, "sub": 32, "ftype": 38, "quantize": "MXFP4_MOE"},
}
NX_BLOCKS = (64, 128, 256, 1024)  # the candidate rotation block sizes for NVFP4
FOLDABLE_TYPES = (hf.F32, hf.F16, hf.BF16)
TYPE_NAMES = {hf.F32: "F32", hf.F16: "F16", hf.BF16: "BF16", 2: "Q4_0", 12: "Q4_K", 14: "Q6_K"}

# E2M1, doubled (ggml-common.h kvalues_fp4); ggml_ue4m3_to_fp32 returns half the E4M3 value, so
# kvalue * d is the weight in the E2M1 grid: {0, .5, 1, 1.5, 2, 3, 4, 6}
KVALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


class Refusal(Exception):
    """Exit 2: the input cannot become what was asked for, and nothing was written."""


# ----------------------------------------------------------------- the NVFP4 block, in python
def ue4m3_to_fp32(b):
    """ggml-impl.h ggml_ue4m3_to_fp32: unsigned E4M3 (bias 7), returned as half its value."""
    b = np.asarray(b, dtype=np.uint8)
    exp = ((b >> 3) & 0xF).astype(np.int32)
    man = (b & 0x7).astype(np.int32)
    with np.errstate(divide="ignore", invalid="ignore"):
        normal = np.ldexp(1.0 + man / 8.0, exp - 7).astype(np.float32)
        sub = np.ldexp(man.astype(np.float32), -9).astype(np.float32)
    raw = np.where(exp == 0, sub, normal).astype(np.float32)
    raw = np.where((b == 0) | (b == 0x7F), 0.0, raw).astype(np.float32)
    return (raw * 0.5).astype(np.float32)


def fp32_to_ue4m3(x):
    """ggml-impl.h ggml_fp32_to_ue4m3, transcribed: the subnormal path rounds x * 2^9."""
    x = np.asarray(x, dtype=np.float32)
    out = np.zeros(x.shape, dtype=np.uint8)
    pos = x > 0
    xc = np.where(pos, np.minimum(x, np.float32(448.0)), np.float32(0.0)).astype(np.float32)
    bits = xc.view(np.uint32)
    fp32_exp = ((bits >> 23) & 0xFF).astype(np.int64) - 127
    fp32_man = ((bits >> 20) & 0x7).astype(np.int64)
    ue_exp = fp32_exp + 7
    round_bit = ((bits >> 19) & 1).astype(np.int64)

    sub = ue_exp <= 0
    man = np.clip((xc.astype(np.float64) * 512.0 + 0.5).astype(np.int64), 0, 7)
    out = np.where(sub, np.where(man < 1, 0, man).astype(np.uint8), out)

    ue_man = fp32_man + round_bit
    carry = ue_man > 7
    ue_man = np.where(carry, 0, ue_man)
    ue_exp2 = np.where(carry, ue_exp + 1, ue_exp)
    norm = ((ue_exp2 << 3) | ue_man).astype(np.int64)
    overflow = (ue_exp2 >= 15) | sub
    norm = np.where(overflow, 0x7E, norm).astype(np.uint8)
    out = np.where(sub, out, norm)
    return out


def quantize_nvfp4(a, block=64, sub=16):
    """float32 (rows, width) -> packed NVFP4 bytes, the layout quantize_row_nvfp4_ref writes.

    Per block: four UE4M3 scales (sub-block amax / 6), then 16 bytes per sub-block of two E2M1
    codes per byte (low nibble = first value of the 8, high nibble = the value 8 past it).
    NVFP4 only: MXFP4's scale is E8M0, which the C reads as a 2^e exponent, not an E4M3 value.
    """
    if (block, sub) != (64, 16):
        raise Refusal("the python codec here is the NVFP4 block (64 values, four 16-value UE4M3 "
                      "sub-blocks); MXFP4's per-32 scale is E8M0 and is not implemented")
    a = np.asarray(a, dtype=np.float32)
    width = a.shape[-1]
    if width % block:
        raise Refusal(f"width {width} is not a multiple of the {block}-value quantization block")
    nsub = block // sub if sub else 1
    v = a.reshape(-1, block // sub, sub) if sub else a.reshape(-1, 1, block)
    amax = np.abs(v).max(axis=-1)
    ue = fp32_to_ue4m3((amax / np.float32(6.0)).astype(np.float32))
    d = ue4m3_to_fp32(ue)
    # best_index_mxfp4 compares kvalues[i]*d against x, not x/d against kvalues[i]: with the
    # division the last bit can round a tie the other way and one byte in a hundred disagrees
    grid = KVALUES[None, None, None, :] * d[..., None, None]
    idx = np.abs(grid - v[..., None]).argmin(axis=-1).astype(np.uint8)
    g = idx.reshape(-1, nsub, sub)
    first, second = g[..., : sub // 2], g[..., sub // 2 :]
    # the C writes y[0..7] into the low nibble and y[8..15] into the high one
    packed = (first | (second << 4)).astype(np.uint8)
    scales = ue.reshape(-1, nsub)
    out = np.concatenate([scales, packed.reshape(len(scales), -1)], axis=1)
    return out.tobytes()


def dequantize_nvfp4(raw, width, block=64, sub=16):
    """packed NVFP4 bytes -> float32 rows (dequantize_row_nvfp4, same layout as above)."""
    nbytes = (block // sub) + block // 2  # 4 UE4M3 scales + 32 packed bytes, per 64 values
    nblk = len(raw) // nbytes
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nblk, nbytes)
    nsub = block // sub
    scales = ue4m3_to_fp32(buf[:, :nsub])
    qs = buf[:, nsub:].reshape(nblk, nsub, sub // 2)
    # one sub-block is sub/2 bytes: element j is the low nibble of byte j, element j + sub/2 the high
    codes = np.concatenate([qs & 0x0F, qs >> 4], axis=-1)  # (nblk, nsub, sub)
    vals = KVALUES[codes] * scales[:, :, None]
    return vals.reshape(nblk, block).reshape(-1, width)


def nvfp4_row_bytes(width, block=64, sub=16):
    return width // block * ((block // sub) + block // 2)


def nvfp4_rel_error(a, b):
    """rms(a-b) / rms(b), with the per-16-sub-block scale as the bound it should stay under."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    den = float(np.sqrt(np.mean(b * b))) or 1.0
    return float(np.sqrt(np.mean((a - b) ** 2)) / den)


# ------------------------------------------------------------------------------ gguf + preflight
def sha256_of(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def find_quantizer(explicit):
    if explicit:
        path = os.path.abspath(explicit)
        if not (os.path.isfile(path) and os.access(path, os.X_OK)):
            raise Refusal(f"{explicit}: not an executable llama-quantize")
        return path
    for cand in (os.environ.get("LLAMA_QUANTIZE"), shutil.which("llama-quantize")):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return os.path.abspath(cand)
    raise Refusal("no llama-quantize: pass --quantize-bin PATH or set LLAMA_QUANTIZE "
                  "(build it with `cmake --build build --target llama-quantize`)")


def check_block(block, fmt):
    """the rule from the docstring, in one place so the refusal text and the help agree"""
    fblock = FORMATS[fmt]["block"]
    if block <= 0 or block & (block - 1):
        raise Refusal(f"--block {block}: the rotation block must be a power of two "
                      "(the transform is a Walsh-Hadamard matrix, built by doubling)")
    if block % fblock:
        raise Refusal(f"--block {block}: the rotation block must be a multiple of the {fmt.upper()} "
                      f"quantization block ({fblock} values"
                      + (", four 16-value sub-blocks with their own UE4M3 scale" if fblock == 64 else "")
                      + f"); candidates are {', '.join(str(b) for b in NX_BLOCKS)}")
    if fmt == "nvfp4" and block not in NX_BLOCKS:
        raise Refusal(f"--block {block}: NVFP4 candidates are {', '.join(str(b) for b in NX_BLOCKS)}"
                      " (a multiple of 64 and a power of two)")


def plan(src, block, fmt):
    """(foldable tensors to rotate, every tensor name) or a Refusal. Reads headers only."""
    version, kvs, tensors, alignment, data = hf.parse(src)
    keys = [k[0] for k in kvs]
    if any(k.startswith("prism.hadamard") or k.startswith("onebit.hadamard") for k in keys):
        raise Refusal(f"{src}: already carries Hadamard keys - folding twice is not the identity")
    foldable = [t for t in tensors if hf.foldable_prism(t["name"])]
    # trunk only: the NextN/MTP block is not loaded by a plain llama-model, and llama-hadamard::setup
    # refuses a stamped name it cannot bind, so the preflight list has to agree with the fold
    n_trunk = hf.trunk_layers(kvs)
    if n_trunk is not None:
        foldable = [t for t in foldable
                    if not (t["name"].startswith("blk.") and int(t["name"].split(".")[1]) >= n_trunk)]
    if not foldable:
        raise Refusal(f"{src}: no tensor on the loader's foldable list "
                      f"(llama-hadamard.cpp FOLDABLE) - nothing to rotate")
    bad_type = [(t["name"], TYPE_NAMES.get(t["type"], f"ggml type {t['type']}"))
                for t in foldable if t["type"] not in FOLDABLE_TYPES]
    if bad_type:
        names = ", ".join(f"{n} ({tp})" for n, tp in bad_type[:6])
        more = "" if len(bad_type) <= 6 else f" and {len(bad_type) - 6} more"
        raise Refusal(f"{src}: {names}{more} are already quantized; only F32/F16/BF16 weights can be"
                      f" folded. Produce a foldable copy first:\n"
                      f"    llama-quantize {src} f16.gguf F16 --allow-requantize")
    if block:
        misaligned = [(t["name"], t["dims"][0]) for t in foldable if t["dims"][0] % block]
        if misaligned:
            names = ", ".join(f"{n} (input {w})" for n, w in misaligned[:6])
            more = "" if len(misaligned) <= 6 else f" and {len(misaligned) - 6} more"
            raise Refusal(f"{src}: {names}{more}: the input width does not divide the rotation block "
                          f"{block}. Refusing rather than leaving part of the model in the other "
                          f"basis; a smaller block on the same list may fit "
                          f"({', '.join(str(b) for b in NX_BLOCKS if b <= block)})")
    return foldable, [t["name"] for t in tensors], version


def run(argv, what):
    p = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        tail = "\n".join((p.stderr or p.stdout or "").strip().splitlines()[-8:])
        raise Refusal(f"{what} failed (exit {p.returncode}):\n{tail}")
    return p


def kv_u32(raw):
    """raw is the bytes hf.parse keeps for one key: a 4-byte value type, then the value"""
    return struct.unpack("<I", raw[4:8])[0]


def kv_str(raw):
    (n,) = struct.unpack("<Q", raw[4:12])
    return raw[12:12 + n].decode()


def kv_strs(raw):
    (n,) = struct.unpack("<Q", raw[8:16])
    body, out = raw[16:], []
    for _ in range(n):
        (ln,) = struct.unpack("<Q", body[:8])
        out.append(body[8:8 + ln].decode())
        body = body[8 + ln:]
    return out


def post_check(path, fmt, rotated_names, all_names, expect_keys=True):
    """the file has to say what we think it says: ftype, and the hadamard keys iff rotated"""
    _, kvs, tensors, _, _ = hf.parse(path)
    kv, decoders = {}, {"prism.hadamard.weight_names": kv_strs}
    for key, t, raw in kvs:
        if key == "general.file_type":
            kv[key] = kv_u32(raw)
        elif key == "prism.hadamard.block_size":
            kv[key] = kv_u32(raw)
        elif key == "prism.hadamard.sign_mode":
            kv[key] = kv_str(raw)
        elif key in decoders:
            kv[key] = decoders[key](raw)
    want = FORMATS[fmt]["ftype"]
    got = kv.get("general.file_type")
    if got != want:
        raise Refusal(f"{path}: general.file_type is {got}, expected {want} for {fmt.upper()} - the "
                      f"quantizer's ftype numbering disagrees (tests/ftype_enum_agree_test.py)")
    if expect_keys:
        names = kv.get("prism.hadamard.weight_names") or []
        if sorted(names) != sorted(rotated_names):
            raise Refusal(f"{path}: prism.hadamard.weight_names is {sorted(names)}, expected the "
                          f"{len(rotated_names)} folded tensors")
        if sorted(set(names) - set(all_names)):
            raise Refusal(f"{path}: prism.hadamard names a tensor the file does not hold")
    elif "prism.hadamard.weight_names" in kv:
        raise Refusal(f"{path}: unrotated output still carries prism.hadamard keys")
    by_name = {t["name"]: t for t in tensors}
    for n in rotated_names:
        if by_name[n]["type"] != FORMATS[fmt]["type"]:
            raise Refusal(f"{path}: {n} is ggml type {by_name[n]['type']}, expected "
                          f"{FORMATS[fmt]['type']} ({fmt.upper()}) - the quantizer did not take it "
                          f"(llama-quantize keeps some tensors in another type by arch; --pure forces "
                          f"this format everywhere)")
    return kv, by_name


def main():
    ap = argparse.ArgumentParser(description=DOC.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n\n".join(DOC.split("\n\n")[1:]))
    ap.add_argument("src", nargs="?", help="F16/BF16/F32 GGUF (the 27B base)")
    ap.add_argument("dst", nargs="?", help="output GGUF; omitted only with --dry-run or --self-test")
    ap.add_argument("--block", type=int, default=64,
                    help=f"rotation block: {', '.join(str(b) for b in NX_BLOCKS)} for NVFP4 "
                         "(multiple of 64, power of two; default 64)")
    ap.add_argument("--no-rotate", action="store_true",
                    help="unrotated arm: skip the fold, quantize the plain weights")
    ap.add_argument("--format", default="nvfp4", type=str.lower,
                    help="nvfp4 (default) or mxfp4; mxfp8 is refused (no ggml type)")
    ap.add_argument("--quantize-bin", default=None,
                    help="llama-quantize to run (default: $LLAMA_QUANTIZE, then PATH)")
    ap.add_argument("--threads", type=int, default=4, help="threads for llama-quantize (default 4)")
    ap.add_argument("--pure", action="store_true",
                    help="pass --pure to llama-quantize: every tensor to the format, no q6_K mix")
    ap.add_argument("--stamp", default=None,
                    help="provenance JSON path (default: DST.provenance.json)")
    ap.add_argument("--keep-folded", default=None,
                    help="keep the folded intermediate here instead of a tempfile")
    ap.add_argument("--dry-run", action="store_true",
                    help="run the preflight (every refusal arm) and print the plan; write nothing")
    ap.add_argument("--self-test", action="store_true",
                    help="numeric self-check of the block codec and the refusal rules, no files")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not args.src:
        _die("src is required: tools/nvfp4_recipe.py SRC.gguf DST.gguf [--block N]")

    fmt = args.format
    if fmt == "mxfp8":
        _die("--format mxfp8: MXFP8 has no ggml type yet (the ggml_type enum stops at "
             "GGML_TYPE_NVFP4 = 40), so there is no file to write. It is also the one format the "
             "rotation never improves: MXFP8 is lossless-class (docs/nvfp4-recipe.md)")
    if fmt not in FORMATS:
        _die(f"--format {fmt}: known formats are {', '.join(FORMATS)} (mxfp8 is refused: no ggml type)")
    block = 0 if args.no_rotate else args.block
    if block:
        _die_on(check_block, block, fmt)

    foldable, all_names, _ = _die_on(plan, args.src, block, fmt)
    foldable_names = [t["name"] for t in foldable]
    total = sum(hf.nbytes(t["type"], t["dims"]) for t in foldable)
    print(f"nvfp4_recipe: {fmt.upper()} from {args.src}, "
          f"{len(foldable)} foldable tensor(s) {total / 2**30:.2f} GiB, "
          f"block {block or 'none (unrotated)'}", file=sys.stderr)
    quant = find_quantizer(args.quantize_bin)

    if args.dry_run:
        for t in foldable:
            print(f"  {t['name']} {t['dims']} type {TYPE_NAMES.get(t['type'], t['type'])}", file=sys.stderr)
        print(f"  would fold with block {block or 'none'}, then: {quant} FOLDED DST "
              f"{FORMATS[fmt]['quantize']} {args.threads}", file=sys.stderr)
        return 0
    if not args.dst:
        _die("dst is required (only --dry-run and --self-test run without one)")
    dst = os.path.abspath(args.dst)
    if os.path.exists(dst):
        _die(f"{dst} exists; refusing to overwrite")

    started = time.time()
    tmpdir = tempfile.mkdtemp(prefix="nvfp4-recipe-")
    try:
        folded = tmpdir + "/folded.gguf"
        if block:
            run([sys.executable, os.path.join(HERE, "hadamard_fold.py"), args.src, folded,
                 "--block", str(block), "--check", "8", "--prism"], "hadamard_fold.py")
        else:
            folded = args.src
        partial = tmpdir + "/out.gguf"
        qargs = []
        if args.pure:
            qargs.append("--pure")
        run([quant, *qargs, folded, partial, FORMATS[fmt]["quantize"], str(args.threads)],
            "llama-quantize")
        # the foldable tensors are checked for the format's ggml type in both arms; only the rotated
        # arm has to carry the prism.hadamard keys
        kv, types = post_check(partial, fmt, foldable_names, all_names, expect_keys=bool(block))
        if args.keep_folded and block:
            shutil.copyfile(folded, args.keep_folded)
        os.replace(partial, dst)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    stamp = {
        "schema": 1,
        "recipe": "nvfp4_recipe",
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {"path": os.path.abspath(args.src), "bytes": os.path.getsize(args.src),
                   "sha256": sha256_of(args.src)},
        "fold": {"applied": bool(block), "block": block or 0,
                 "tool": "tools/hadamard_fold.py", "sign_mode": kv.get("prism.hadamard.sign_mode", "n/a"),
                 "flags": f"--block {block} --check 8" if block else "(none: --no-rotate)"},
        "quantize": {"binary": quant, "format": fmt.upper(),
                     "flags": " ".join([*qargs, FORMATS[fmt]["quantize"], str(args.threads)]),
                     "ftype": kv.get("general.file_type")},
        "tensors": {"total": len(all_names), "rotated": len(foldable_names),
                    "quantized": sum(1 for t in types.values() if t["type"] == FORMATS[fmt]["type"]),
                    "names_rotated": foldable_names},
        "output": {"path": dst, "bytes": os.path.getsize(dst), "sha256": sha256_of(dst)},
        "elapsed_s": round(time.time() - started, 1),
    }
    stamp_path = args.stamp or dst + ".provenance.json"
    with open(stamp_path, "w") as f:
        json.dump(stamp, f, indent=1, sort_keys=True)
        f.write("\n")
    print("provenance " + json.dumps({"source_sha256": stamp["source"]["sha256"][:16],
                                      "block": stamp["fold"]["block"],
                                      "quantize": stamp["quantize"]["flags"],
                                      "output_sha256": stamp["output"]["sha256"][:16]}))
    print(f"wrote {dst} ({stamp['output']['bytes'] / 2**30:.2f} GiB) and {stamp_path}", file=sys.stderr)
    return 0


def _die(msg, code=2):
    print(f"nvfp4_recipe: {msg}", file=sys.stderr)
    raise SystemExit(code)


def _die_on(fn, *a):
    try:
        return fn(*a)
    except Refusal as e:
        _die(str(e))


# ------------------------------------------------------------------------------------ self-test
def self_test():
    arms = 0

    def check(name, cond, detail=""):
        nonlocal arms
        arms += 1
        if not cond:
            print(f"self-test FAIL: {name} {detail}", file=sys.stderr)
            raise SystemExit(1)
        print(f"  ok  {name} {detail}")

    # 1. the E4M3 scale codec round-trips to within its own 3-bit mantissa (<= 2^-4 relative).
    #    ue4m3_to_fp32 returns HALF the E4M3 value (ggml-impl.h, to match the doubled kvalues), so
    #    the round trip is compared after doubling it back. The range starts at 2^-6: below that
    #    the codec is in its subnormal path, where the step is a fixed 2^-9 and a relative bound is
    #    the wrong question -- that path is one arm further down.
    grid = np.concatenate([np.linspace(2 ** -6, 1.0, 401), np.linspace(1, 200, 401)]).astype(np.float32)
    back = 2.0 * ue4m3_to_fp32(fp32_to_ue4m3(grid))
    rel = float(np.max(np.abs(back - grid) / grid))
    check("ue4m3 codec", rel <= 2 ** -4, f"worst relative error {rel:.2e} (mantissa bound 2^-4)")
    sub = 2.0 * ue4m3_to_fp32(fp32_to_ue4m3(np.float32(1.2 * 2 ** -9)))
    check("ue4m3 subnormal path", abs(sub - 2 ** -9) < 1e-12,
          f"1.2*2^-9 -> {sub:.3e} (nearest multiple of 2^-9)")
    # the reference encoder saturates from 256 up (ue4m3_exp >= 15 -> 0x7E, which decodes to 448):
    # an amax/6 above that is a weight cluster NVFP4 was not designed for, and it does not round
    sat = 2.0 * ue4m3_to_fp32(fp32_to_ue4m3(np.float32(300.0)))
    check("ue4m3 saturates like the C", abs(sat - 448.0) < 1e-9, f"300 -> {sat:.1f} (C behaviour)")

    # 2. a sub-block whose max is exactly 6.0 encodes a scale of 1.0 and reproduces 6.0
    flat = np.zeros(64, dtype=np.float32)
    flat[5] = 6.0
    dq = dequantize_nvfp4(quantize_nvfp4(flat.reshape(1, 64)), 64)[0]
    check("scale of 1.0 at amax 6.0", abs(dq[5] - 6.0) < 1e-6, f"got {dq[5]:.7f}")

    # 3. quantize -> dequantize stays inside the E2M1 half-step bound (amax/6 per sub-block)
    rng = np.random.default_rng(0)
    w = rng.standard_normal((32, 256)).astype(np.float32) * 0.05
    q = dequantize_nvfp4(quantize_nvfp4(w), 256)
    amax = np.abs(w.reshape(32, 4, 64).reshape(-1, 4, 16)).max(axis=-1).max()
    worst = float(np.abs(q - w).max())
    err = nvfp4_rel_error(q, w)
    check("nvfp4 round-trip", worst <= amax / 6 + 1e-6 and err < 0.13,
          f"max |err| {worst:.2e} <= amax/6 {amax / 6:.2e}, rms {err:.4f}")

    # 4. the fold leaves the matmul alone, so a rotated NVFP4 weight is a different file, not a
    #    different function: x'W' must track xW, and the rotated file must not be the plain one
    h = hf.hadamard(64)
    w2 = rng.standard_normal((128, 128)).astype(np.float32) * 0.05
    folded = hf.fold(w2, h, None)
    check("fold is orthogonal", float(np.abs(h @ h.T - np.eye(64)).max()) < 1e-5)
    check("fold moved the weight", float(np.abs(folded - w2).max()) > 1e-3,
          f"max |W'-W| {float(np.abs(folded - w2).max()):.3f}")
    rot_q = dequantize_nvfp4(quantize_nvfp4(folded), 128)
    plain_q = dequantize_nvfp4(quantize_nvfp4(w2), 128)
    x = rng.standard_normal(128).astype(np.float32)
    xs = hf.fold(x.reshape(1, 128), h, None)[0]   # the loader's rotation: blocks along ne[0]
    ref, got = w2 @ x, rot_q @ xs
    relF = float(np.abs(ref - got).max() / (np.abs(ref).max() + 1e-9))
    check("rotated NVFP4 preserves x'^T W'", relF < 0.15, f"relative error {relF:.3f}")
    print(f"  note: rms error folded {nvfp4_rel_error(rot_q, folded):.4f} vs plain "
          f"{nvfp4_rel_error(plain_q, w2):.4f} (NVFP4: rotation is not expected to win here)")

    # 5. every refusal arm refuses, with the message the docs promise
    for blk, why in ((48, "power of two"), (96, "power of two"),
                     (32, "multiple of the NVFP4"), (2048, "candidates are")):
        try:
            check_block(blk, "nvfp4")
        except Refusal as e:
            check(f"block {blk} refused", why in str(e), str(e).split(";")[0][:70])
        else:
            check(f"block {blk} refused", False, "was accepted")
    for blk in NX_BLOCKS:
        check_block(blk, "nvfp4")
    arms += 1
    print(f"  ok  blocks {', '.join(map(str, NX_BLOCKS))} accepted")
    try:
        check_block(16, "mxfp4")
    except Refusal as e:
        check("mxfp4 block 16 refused", "multiple of the MXFP4" in str(e), str(e)[:70])
    else:
        check("mxfp4 block 16 refused", False, "was accepted")
    check_block(32, "mxfp4")
    return _self_test_done(arms)


def _self_test_done(arms):
    print(f"self-test ok: {arms} arms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
