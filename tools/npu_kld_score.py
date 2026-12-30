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
"""Same-top-1 and mean KLD of the NPU route against a llama-perplexity reference base.

The registry convention measures a file with `llama-perplexity --kl-divergence`: the reference's
base log-probabilities are saved once (`--kl-divergence-base ref.kld`, the `_logits_` file: n_ctx,
n_vocab, n_chunk, the n_chunk x n_ctx evaluation tokens, then for each chunk the quantised base
log-probs at the scored positions n_ctx/2 .. n_ctx-2), and every candidate is scored against it on
the last half of every 512-token window.

An NPU Q4NX container is not a llama.cpp file, so llama-perplexity cannot score it. This tool
scores the NPU route with the SAME arithmetic: the same reference base file, the same scored
positions, the same mean KLD (KL(base||model) over p_base > -16, natural log), the same
same-top-1 (argmax of the model logits == argmax of the base), and the same mean +- standard
error formulas as tools/perplexity/perplexity.cpp's kl_divergence().

Logits come out of the NPU route through `1bit npu-run --ids ... --dump-rows <dir>` (the sealed
full-ELF route's `step_batch_all()`: one multi-row pass returns M x NV prefix-conditioned
next-token logits; --dump-rows writes row_<i>.bin, float32, NV values, i = the row's position in
--ids). `--run` drives that per chunk and then scores; `--chunk-dir` scores rows already dumped
(one directory per chunk, in file order).

    tools/npu_kld_score.py --base ref-c8.kld --chunk-dir d0 --chunk-dir d1 ...
    tools/npu_kld_score.py --base ref-c8.kld --run --bin ./build-npu/onebit \\
        --model <container dir> --kernels <container dir>/npu --work <dir> [--chunk-start-bos ID]
    tools/npu_kld_score.py --self-test
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import subprocess
import sys


class Bad(Exception):
    """A refusal: the message names the file and what is wrong with it."""


def load_base(path: str) -> dict:
    """Read a llama-perplexity --kl-divergence-base `_logits_` file.

    Returns {"n_ctx", "n_vocab", "n_chunk", "tokens" (n_chunk lists of n_ctx ids),
             "rows" (n_chunk lists of (scale, min_log_prob, uint16 codes))}."""
    import numpy as np
    if not os.path.isfile(path):
        raise Bad(f"{path}: not a file")
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"_logits_":
            raise Bad(f"{path}: not a --kl-divergence-base file (magic {magic!r}, expected b'_logits_')")
        header = f.read(12)
        if len(header) != 12:
            raise Bad(f"{path}: truncated header")
        n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", header)
        if n_ctx < 4 or n_vocab <= 0 or n_chunk <= 0:
            raise Bad(f"{path}: bad header n_ctx={n_ctx} n_vocab={n_vocab} n_chunk={n_chunk}")
        raw_tokens = f.read(4 * n_ctx * n_chunk)
        if len(raw_tokens) != 4 * n_ctx * n_chunk:
            raise Bad(f"{path}: truncated token table")
        tokens = struct.unpack(f"<{n_ctx * n_chunk}i", raw_tokens)
        nv = 2 * ((n_vocab + 1) // 2) + 4
        n_pos = n_ctx - 1 - n_ctx // 2
        rows = []
        for c in range(n_chunk):
            chunk_rows = []
            for _ in range(n_pos):
                entry = f.read(2 * nv)
                if len(entry) != 2 * nv:
                    raise Bad(f"{path}: truncated base log-probs in chunk {c}")
                scale, min_lp = struct.unpack("<ff", entry[:8])
                if not math.isfinite(scale) or not math.isfinite(min_lp):
                    raise Bad(f"{path}: non-finite base parameters in chunk {c}")
                # A 16 x 512 Qwen4 base has over a billion codes. Keep their
                # packed representation instead of allocating Python integers.
                codes = np.frombuffer(entry, dtype="<u2", count=n_vocab, offset=8)
                chunk_rows.append((scale, min_lp, codes))
            rows.append(chunk_rows)
    return {"n_ctx": n_ctx, "n_vocab": n_vocab, "n_chunk": n_chunk,
            "tokens": [list(tokens[c * n_ctx:(c + 1) * n_ctx]) for c in range(n_chunk)],
            "rows": rows}


def load_row(path: str, n_vocab: int):
    import numpy as np
    if not os.path.isfile(path):
        raise Bad(f"{path}: missing row logits")
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) % 4 != 0:
        raise Bad(f"{path}: {len(raw)} bytes is not a whole number of float32 values")
    n = len(raw) // 4
    if n < n_vocab:
        raise Bad(f"{path}: {n} floats, fewer than the reference vocabulary {n_vocab}")
    row = np.frombuffer(raw, dtype="<f4", count=n_vocab)
    if not np.isfinite(row).all():
        raise Bad(f"{path}: non-finite logit inside the reference vocabulary")
    return row


def score_position(logits, scale: float, min_lp: float, codes) -> tuple[float, bool]:
    """One position: (KL(base||model), same_top). Identical arithmetic to llama-perplexity's
    log_softmax()/kl_divergence() for the base-probability side (float32 p_base = expf(logp_base),
    p_base > -16f cutoff, double sum)."""
    import numpy as np
    lg = np.asarray(logits, dtype=np.float32)
    max_logit = float(lg.max())
    imax = int(lg.argmax())
    # llama-perplexity: double sum_exp += expf(float); the exp terms are float32, the sum double.
    exp_terms = np.exp(lg - np.float32(max_logit), dtype=np.float32)
    sum_exp = float(exp_terms.sum(dtype=np.float64))
    log_sum_exp = math.log(sum_exp)
    base_logp = (np.float32(scale) * np.asarray(codes, dtype=np.float32) + np.float32(min_lp)).astype(np.float32)
    imax_base = int(base_logp.argmax())
    # p_base > -16 filter and the term shape of kl_divergence(): p_base * (logp_base - logp_model)
    mask = base_logp > np.float32(-16.0)
    p = np.exp(base_logp[mask].astype(np.float64))
    logp_base = base_logp[mask].astype(np.float64)
    logp_model = lg[mask].astype(np.float64) - max_logit - log_sum_exp
    kl = float((p * (logp_base - logp_model)).sum())
    return kl, (imax == imax_base)


def score(base: dict, chunk_dirs: list[str]) -> dict:
    n_ctx, n_vocab, n_chunk = base["n_ctx"], base["n_vocab"], base["n_chunk"]
    first = n_ctx // 2
    n_pos = n_ctx - 1 - first
    if len(chunk_dirs) != n_chunk:
        raise Bad(f"{len(chunk_dirs)} chunk row directories for {n_chunk} chunks in the base file")
    count = 0
    sum_kld = sum_kld2 = 0.0
    n_same = 0
    vals = []
    for c in range(n_chunk):
        for k in range(n_pos):
            p = first + k
            logits = load_row(os.path.join(chunk_dirs[c], f"row_{p}.bin"), n_vocab)
            scale, min_lp, codes = base["rows"][c][k]
            kl, same = score_position(logits, scale, min_lp, codes)
            sum_kld += kl
            sum_kld2 += kl * kl
            n_same += 1 if same else 0
            count += 1
            vals.append(kl)
    mean = sum_kld / count
    var = sum_kld2 / count - mean * mean
    se = math.sqrt(var / (count - 1)) if count > 10 and var > 0 else 0.0
    ptop = n_same / count
    ptop_se = math.sqrt(ptop * (1.0 - ptop) / (count - 1)) if count > 1 else 0.0
    vals.sort()
    return {"positions": count, "chunks": n_chunk, "mean_kld": mean, "mean_kld_se": se,
            "same_top_pct": 100.0 * ptop, "same_top_se_pct": 100.0 * ptop_se,
            "max_kld": vals[-1], "median_kld": vals[len(vals) // 2],
            "n_same_top": n_same}


def run_chunks(base: dict, args) -> list[str]:
    """Drive `1bit npu-run --ids ... --dump-rows` once per chunk; returns the per-chunk row dirs."""
    dirs = []
    for c in range(base["n_chunk"]):
        ids = list(base["tokens"][c])
        if args.chunk_start_bos is not None:
            ids[0] = args.chunk_start_bos
        d = os.path.join(args.work, f"chunk_{c}")
        os.makedirs(d, exist_ok=True)
        cmd = [args.bin, "npu-run", "--model", args.model, "--kernels", args.kernels,
               "--ids", " ".join(str(t) for t in ids), "--dump-rows", d, "-n", "0"]
        print(f"[npu_kld_score] chunk {c}: {' '.join(cmd[:7])} ... ({len(ids)} ids)", file=sys.stderr, flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise Bad(f"npu-run failed on chunk {c} (rc {r.returncode})")
        dirs.append(d)
    return dirs


def self_test() -> int:
    import tempfile
    ok = fail = 0

    def check(cond, what):
        nonlocal ok, fail
        if cond:
            ok += 1
            print("ok   " + what)
        else:
            fail += 1
            print("FAIL " + what)

    # synthetic base: n_ctx=8 -> scored positions 4..6 (3 per chunk), n_vocab=16, one chunk
    n_ctx, n_vocab, n_chunk = 8, 16, 1
    n_pos = n_ctx - 1 - n_ctx // 2
    tokens = list(range(1, n_ctx + 1))
    with tempfile.TemporaryDirectory() as td:
        base_path = os.path.join(td, "b.kld")
        with open(base_path, "wb") as f:
            f.write(b"_logits_")
            f.write(struct.pack("<I", n_ctx))
            f.write(struct.pack("<ii", n_vocab, n_chunk))
            f.write(struct.pack(f"<{n_ctx}i", *tokens))
            for _ in range(n_pos):
                # log-probs of a real distribution: p[3] = 4/n_vocab, the rest split the remainder
                p = [(1.0 - 4.0 / n_vocab) / (n_vocab - 1)] * n_vocab
                p[3] = 4.0 / n_vocab
                lp = [math.log(v) for v in p]
                scale, min_lp = 1.0 / 256.0, -16.0
                codes = [max(0, min(65535, round((v - min_lp) / scale))) for v in lp]
                f.write(struct.pack("<ff", scale, min_lp))
                f.write(struct.pack(f"<{n_vocab}H", *codes))
        base = load_base(base_path)
        check(base["n_ctx"] == n_ctx and base["n_vocab"] == n_vocab and base["n_chunk"] == n_chunk,
              "load_base reads n_ctx/n_vocab/n_chunk")
        check(base["tokens"][0][:3] == [1, 2, 3], "load_base reads the token table")
        # perfect model: logits == the same log-probabilities the base holds
        cdir = os.path.join(td, "c0")
        os.makedirs(cdir)
        for k in range(n_pos):
            p = n_ctx // 2 + k
            scale, min_lp, codes = base["rows"][0][k]
            logits = [scale * float(code) + min_lp for code in codes]
            with open(os.path.join(cdir, f"row_{p}.bin"), "wb") as f:
                f.write(struct.pack(f"<{n_vocab}f", *logits))
        r = score(base, [cdir])
        check(r["positions"] == n_pos, f"score counts {n_pos} positions")
        check(r["same_top_pct"] == 100.0, "identical distributions -> same-top-1 100 %")
        check(abs(r["mean_kld"]) < 1e-2, "identical distributions -> mean KLD ~ 0 (base is quantised, so a hair either side)")
        # A padded head can expose more output lanes than the tokenizer.
        # Ignore the extra columns even when they would win argmax.
        row_path = os.path.join(cdir, "row_4.bin")
        with open(row_path, "ab") as f:
            f.write(struct.pack("<ff", 1000, float("nan")))
        check(score(base, [cdir]) == r, "vocabulary padding does not affect any metric")
        for value in (float("nan"), float("inf"), -float("inf")):
            with open(row_path, "wb") as f:
                f.write(struct.pack(f"<{n_vocab}f", value, *logits[1:]))
            try:
                score(base, [cdir])
                check(False, f"invalid logit {value} accepted")
            except Bad as e:
                check("non-finite" in str(e), f"invalid logit {value} rejected")
        # wrong argmax: make token 2 the model's top; same-top drops to 0
        for k in range(n_pos):
            p = n_ctx // 2 + k
            scale, min_lp, codes = base["rows"][0][k]
            logits = [scale * float(code) + min_lp for code in codes]
            logits[2] += 5.0
            with open(os.path.join(cdir, f"row_{p}.bin"), "wb") as f:
                f.write(struct.pack(f"<{n_vocab}f", *logits))
        r2 = score(base, [cdir])
        check(r2["same_top_pct"] == 0.0, "a shifted argmax gives same-top-1 0 %")
        check(r2["mean_kld"] > 0.0, "and a positive KLD")
        # a row with fewer floats than the vocabulary is refused
        with open(os.path.join(cdir, "row_4.bin"), "wb") as f:
            f.write(struct.pack("<4f", 0, 0, 0, 0))
        try:
            score(base, [cdir])
            check(False, "short row refused")
        except Bad as e:
            check("fewer than the reference vocabulary" in str(e), "a short row is refused with its reason")
        with open(base_path, "r+b") as f:
            f.seek(20 + 4 * n_ctx)
            f.write(struct.pack("<f", float("nan")))
        try:
            load_base(base_path)
            check(False, "invalid base parameters accepted")
        except Bad as e:
            check("non-finite" in str(e), "invalid base parameters rejected")
        with open(base_path, "wb") as f:
            f.write(b"_logits_")
        try:
            load_base(base_path)
            check(False, "short header accepted")
        except Bad as e:
            check("truncated header" in str(e), "short header rejected")
    print(f"{ok} passed, {fail} failed")
    return 1 if fail else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", help="the llama-perplexity --kl-divergence-base file (_logits_)")
    ap.add_argument("--chunk-dir", action="append", default=[], help="row dump dir for one chunk (repeat per chunk)")
    ap.add_argument("--run", action="store_true", help="drive `npu-run --ids ... --dump-rows` per chunk first")
    ap.add_argument("--bin", help="the 1bit binary (--run)")
    ap.add_argument("--model", help="Q4NX container directory (--run)")
    ap.add_argument("--kernels", help="the container's kernel directory (--run)")
    ap.add_argument("--work", help="where the per-chunk row dumps go (--run)")
    ap.add_argument("--chunk-start-bos", type=int, default=None,
                    help="replace every chunk's first id with this BOS id, as llama-perplexity's eval loop does "
                         "when the reference tokenizer has add_bos_token")
    ap.add_argument("--json", help="also write the result as JSON to this path")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if not args.base:
        ap.error("--base is required")
    try:
        base = load_base(args.base)
        if args.run:
            if not all([args.bin, args.model, args.kernels, args.work]):
                ap.error("--run needs --bin --model --kernels --work")
            dirs = run_chunks(base, args)
        else:
            dirs = args.chunk_dir
        if not dirs:
            ap.error("give --chunk-dir per chunk, or --run")
        r = score(base, dirs)
    except Bad as e:
        print(f"npu_kld_score: {e}", file=sys.stderr)
        return 2
    print(f"reference base: {args.base}")
    print(f"positions: {r['positions']} ({r['chunks']} chunks)")
    print(f"Mean    KLD: {r['mean_kld']:10.6f} ± {r['mean_kld_se']:10.6f}")
    print(f"Same top p: {r['same_top_pct']:6.3f} ± {r['same_top_se_pct']:5.3f} %")
    print(f"Maximum KLD: {r['max_kld']:10.6f}")
    if args.json:
        import json
        with open(args.json, "w") as f:
            json.dump({"base": args.base, **r}, f, indent=2)
            f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
