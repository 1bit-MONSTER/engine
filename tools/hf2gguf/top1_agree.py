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
"""top1_agree.py -- the accuracy gate for `1bit convert-hf`: same-top-1 against a reference.

engine#3857 asks a converted checkpoint to keep >= 99.5 % of the reference's top-1 tokens. The
measurement already exists in llama.cpp's perplexity tool, in two passes: the reference model is
scored once with --save-all-logits, then the candidate is scored with --kl-divergence
--kl-divergence-base <that file>, which prints how the two distributions relate. The line that
matters is

    Same top p: 99.870 ±  0.021 %

which is `n_same_top / count` over every scored token -- literally the requirement. This tool runs
that command, reads the number, and decides, so a PR body can quote a command instead of a claim.

    top1_agree.py --candidate OUT.gguf --reference REF.gguf --corpus TEXTS.txt

The reference is the same checkpoint written by a path that is not ours (the pinned fork's
convert_hf_to_gguf.py at BF16), because two files from this converter agreeing with each other would
prove nothing about accuracy.

Two limits of the binary are refused up front rather than explained afterwards: it compares only the
second half of each chunk and prints no statistics below 100 compared tokens (so `--context 64
--chunks 1` scores 31 and cannot answer), and a reused `--logits-base` must match the corpus, context
and chunk count it was built from, which `<base>.meta` records. `--dtype f32` on our side and `--dtype bf16` on the reference is not
needed: bf16 against bf16 is the question the issue asks, and the bar is about tokens, not bits.

Usage:
    top1_agree.py --candidate OUT.gguf --reference REF.gguf --corpus TEXTS.txt [options]
    top1_agree.py --logits-pair REF.kld CAND.kld [--floor-pair FREF.kld FCAND.kld]
    top1_agree.py --self-test

Offline proposal (draft, no behaviour change to the GGUF gate): `--logits-pair` reads two
existing llama-perplexity `_logits_` files and ALSO reports (a) top-1 agreement where the
reference top-1 probability is >= 0.5 and (b) a `floor` column when a same-file control pair
is supplied with `--floor-pair`. It does not alter `BAR`, `decide()`, or any gate verdict.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

BAR = 99.5

# `Same top p: %6.3lf ± %5.3lf %%` from tools/perplexity/perplexity.cpp, and the same shape for the
# uncertainty on every other summary line.
SAME_TOP = re.compile(r"^Same top p:\s*([0-9.]+)\s*±\s*([0-9.]+)\s*%", re.M)
MEAN_KLD = re.compile(r"^Mean KLD\s*:\s*([0-9.]+)\s*±\s*([0-9.]+)", re.M)
# One row per chunk, so a good mean cannot hide one bad chunk. llama.cpp's own row is
# `   1      26.7141 ±    6.0536      -0.00000 ±       -nan      -0.00000 ±    0.00000     0.000 ±  0.000 %    100.000 ±  0.000 %`
# -- five columns, only the last ends the line with a percentage (perplexity.cpp:1837).
CHUNK_ROW = re.compile(r"^\s*[0-9]+\s+[0-9.]+.*?([0-9.]+)\s*±\s*[0-9.]+\s*%\s*$", re.M)

# perplexity.cpp:1739 sizes its comparison at `n_ctx - 1 - n_ctx/2` per chunk (the second half: the
# first half of a chunk is the context the second half is scored against) and :1889 refuses to print
# any statistics below 100 compared tokens. Both numbers are its arithmetic, not a policy of ours.
MIN_SCORED = 100

LOGITS_MAGIC = b"_logits_"


def _read_logits_header(path):
    """Header and tokens of a llama-perplexity `_logits_` file, refusing anything malformed."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            magic = fh.read(8)
            if magic != LOGITS_MAGIC:
                raise ValueError(f"{path}: not a llama-perplexity _logits_ file (magic {magic!r})")
            raw = fh.read(12)
            if len(raw) != 12:
                raise ValueError(f"{path}: truncated _logits_ header")
            ctx, vocab, chunks = struct.unpack("<iii", raw)
            if ctx < 4 or vocab <= 0 or chunks <= 0:
                raise ValueError(f"{path}: bad header n_ctx={ctx} n_vocab={vocab} n_chunk={chunks}")
            raw_tokens = fh.read(4 * ctx * chunks)
            if len(raw_tokens) != 4 * ctx * chunks:
                raise ValueError(f"{path}: truncated token table")
            toks = struct.unpack(f"<{ctx * chunks}i", raw_tokens)
    except OSError as err:
        raise ValueError(f"{path}: {err}")
    per = ctx - 1 - ctx // 2
    row_u16 = 2 * ((vocab + 1) // 2) + 4
    need = 20 + 4 * ctx * chunks + chunks * per * 2 * row_u16
    if size < need:
        raise ValueError(f"{path}: {size} B is shorter than the {need} B its header implies")
    return ctx, vocab, chunks, toks


def logits_pair_metrics(ref_path, cand_path):
    """Offline same-top-1, mean KL(ref||cand), and high-confidence agreement from two _logits_ files.

    The scored positions and row layout are llama-perplexity's own: chunks x (n_ctx - 1 - n_ctx//2)
    rows, each row `(scale, min_logp, uint16 codes)`. Only the common chunk prefix is compared.
    """
    try:
        import numpy as np
    except ImportError as err:
        raise ValueError(f"--logits-pair needs numpy ({err})")
    ctx_a, vocab_a, chunks_a, toks_a = _read_logits_header(ref_path)
    ctx_b, vocab_b, chunks_b, toks_b = _read_logits_header(cand_path)
    if (ctx_a, vocab_a) != (ctx_b, vocab_b):
        raise ValueError(f"{ref_path} ({ctx_a}/{vocab_a}) and {cand_path} ({ctx_b}/{vocab_b}) have different shapes")
    k = min(chunks_a, chunks_b)
    if toks_a[:ctx_a * k] != toks_b[:ctx_b * k]:
        raise ValueError(f"{ref_path} and {cand_path} do not score the same tokens on their common {k} chunk(s)")
    per = ctx_a - 1 - ctx_a // 2
    n_rows = per * k
    if n_rows <= 0:
        raise ValueError(f"{ref_path}: n_ctx={ctx_a} scores no positions")
    nv = 2 * ((vocab_a + 1) // 2) + 4
    off_a = 20 + 4 * ctx_a * chunks_a
    off_b = 20 + 4 * ctx_b * chunks_b
    mm_a = np.memmap(ref_path, dtype="<u2", mode="r", offset=off_a, shape=(chunks_a * per, nv))
    mm_b = np.memmap(cand_path, dtype="<u2", mode="r", offset=off_b, shape=(chunks_b * per, nv))
    same = high_n = high_same = 0
    kld_sum = 0.0
    log = np.log
    for i in range(n_rows):
        row_a = mm_a[i]
        row_b = mm_b[i]
        scale_a, min_a = struct.unpack("<ff", row_a[:4].tobytes())
        scale_b, min_b = struct.unpack("<ff", row_b[:4].tobytes())
        la = row_a[4:4 + vocab_a].astype(np.float64) * scale_a + min_a
        lb = row_b[4:4 + vocab_b].astype(np.float64) * scale_b + min_b
        ea = np.exp(la - la.max())
        pa = ea / ea.sum()
        eb = np.exp(lb - lb.max())
        pb = eb / eb.sum()
        # Same top-2 argpartition as /var/tmp/orch-kldpair.py, so exact ties at the top rank
        # pick the same side of the census numbers (llama-perplexity's own comparison).
        top2 = np.argpartition(pa, -2)[-2:]
        top2 = top2[np.argsort(pa[top2])][::-1]
        top_a = int(top2[0])
        top_b = int(pb.argmax())
        match = top_a == top_b
        same += int(match)
        if float(pa[top_a]) >= 0.5:
            high_n += 1
            high_same += int(match)
        kld_sum += float(np.sum(pa * (log(pa + 1e-300) - log(pb + 1e-300))))
    return {"tokens": n_rows, "same_top_pct": 100.0 * same / n_rows,
            "mean_kld": kld_sum / n_rows,
            "high_conf_n": high_n, "high_conf_same": high_same,
            "high_conf_pct": (100.0 * high_same / high_n) if high_n else None}


def report_logits_pair(args):
    """Print the offline pair report: high-confidence agreement and optional floor column."""
    try:
        main = logits_pair_metrics(*args.logits_pair)
        floor = logits_pair_metrics(*args.floor_pair) if args.floor_pair else None
    except ValueError as err:
        print(f"top1_agree: {err}", file=sys.stderr)
        return 2

    def hc(m):
        if m["high_conf_pct"] is None:
            return "- (0/0)"
        return f"{m['high_conf_pct']:.3f} % ({m['high_conf_same']}/{m['high_conf_n']})"

    ref_name, cand_name = args.logits_pair
    floor_cell = f"{floor['same_top_pct']:.3f} %" if floor else "-"
    print("pair\ttokens\tsame_top_1\tagree_ref_p1>=0.5\tmean_kld\tfloor")
    print(f"{os.path.basename(ref_name)} -> {os.path.basename(cand_name)}\t{main['tokens']}\t"
          f"{main['same_top_pct']:.3f} %\t{hc(main)}\t{main['mean_kld']:.6f}\t{floor_cell}")
    if floor:
        print(f"floor detail: {os.path.basename(args.floor_pair[0])} -> {os.path.basename(args.floor_pair[1])}: "
              f"same_top_1 {floor['same_top_pct']:.3f} %, agree_ref_p1>=0.5 {hc(floor)}, "
              f"mean_kld {floor['mean_kld']:.6f} ({floor['tokens']} tokens)")
    else:
        print("floor detail: - (no same-file control pair supplied)")
    return 0


def scored_tokens(context, chunks):
    """How many tokens llama-perplexity actually compares at this context and chunk count."""
    return max(context - 1 - context // 2, 0) * max(chunks, 0)


def length_refusal(context, chunks):
    """The message when the run could not print statistics, or "" when it will."""
    n = scored_tokens(context, chunks)
    if n >= MIN_SCORED:
        return ""
    return (f"--context {context} over {chunks} chunk(s) compares {n} token(s), and llama-perplexity prints no "
            f"statistics below {MIN_SCORED} (perplexity.cpp:1889 compares only the second half of each chunk, "
            f"so one chunk scores n_ctx-1-n_ctx/2). Raise --context (one 512-token chunk scores 255) or "
            f"--chunks.")


def parse_output(text):
    """The summary numbers llama-perplexity prints with --kl-divergence, or ValueError.

    Missing `Same top p` means the run did not get far enough to answer the question (a refused load,
    a corpus shorter than one chunk, a build without --kl-divergence), and that must not read as 0 %.
    """
    m = SAME_TOP.search(text)
    if not m:
        raise ValueError("no 'Same top p' line: the run did not score a comparison")
    out = {"same_top": float(m.group(1)), "same_top_sigma": float(m.group(2))}
    k = MEAN_KLD.search(text)
    if k:
        out["mean_kld"] = float(k.group(1))
        out["mean_kld_sigma"] = float(k.group(2))
    rows = CHUNK_ROW.findall(text)
    if rows:
        out["chunks"] = len(rows)
        out["worst_chunk"] = min(float(r) for r in rows)  # per-chunk Same top p, so the mean cannot hide one
    return out


def decide(measured, bar=BAR, tokens=None):
    """(ok, one line). `measured` is parse_output()'s dict; `bar` is a percentage.

    `tokens` turns the percentage into the thing a reader can check: how many disagreements the bar
    allows at that length. 100.000 % over 1023 tokens cannot resolve 99.95 %, and a lane that quoted
    it as "well clear of the bar" would be overclaiming -- the honest statement is "0 of 1023
    disagreed, and the bar tolerates 5". At small n the tolerance reaches 0, which is the case worth
    saying out loud: then every token must agree, so raise --chunks.
    """
    same = measured["same_top"]
    ok = same >= bar
    line = f"same top 1: {same:.3f} % ± {measured['same_top_sigma']:.3f} (bar {bar:.1f} %, "
    line += "PASS" if ok else "FAIL"
    if "worst_chunk" in measured:
        line += f"; worst of {measured['chunks']} chunks {measured['worst_chunk']:.3f} %"
    if "mean_kld" in measured:
        line += f"; mean KLD {measured['mean_kld']:.6f}"
    if tokens:
        tolerates = int(tokens * (100.0 - bar) / 100.0)
        line += (f"; {tokens} tokens, one token is {100.0 / tokens:.3f} %, so the bar tolerates "
                 f"{tolerates} disagreement{'s' if tolerates != 1 else ''}")
        if tolerates == 0:
            line += " -- every token must agree at this length: raise --chunks"
    return ok, line + ")"


def corpus_fingerprint(path):
    """(sha256, bytes) of the scored text: the base logits are only comparable to the same tokens."""
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
            total += len(block)
    return h.hexdigest(), total


def write_base_meta(logits, corpus, context, chunks):
    """Record what a kept --logits-base was made from, beside it, so a later run can check instead of trust."""
    sha, n = corpus_fingerprint(corpus)
    with open(logits + ".meta", "w") as fh:
        json.dump({"corpus_sha256": sha, "corpus_bytes": n, "context": context, "chunks": chunks}, fh)


def base_mismatch(logits, corpus, context, chunks):
    """"" when the kept base was made from this corpus/context/chunks, else the reason it cannot be reused."""
    meta_path = logits + ".meta"
    if not os.path.exists(meta_path):
        return (f"{logits} has no {os.path.basename(meta_path)}, so there is no record of what it scored; "
                f"delete it to rebuild, or point --logits-base elsewhere")
    try:
        with open(meta_path) as fh:
            meta = json.load(fh)
    except (OSError, ValueError) as err:
        return f"{meta_path} is not readable JSON ({err}); delete it to rebuild"
    sha, n = corpus_fingerprint(corpus)
    if meta.get("corpus_sha256") != sha or meta.get("corpus_bytes") != n:
        return (f"{logits} was built from a different corpus ({meta.get('corpus_bytes')} B) than "
                f"{corpus} ({n} B); a comparison against the wrong tokens means nothing -- delete it to rebuild")
    if meta.get("context") != context or meta.get("chunks") != chunks:
        return (f"{logits} was built at --context {meta.get('context')} --chunks {meta.get('chunks')}, and this "
                f"run is {context}/{chunks}; both passes must score the same tokens -- delete it to rebuild")
    return ""


def find_perplexity(explicit):
    """The llama-perplexity this tree builds, then PATH. "" when there is none."""
    if explicit:
        return explicit
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for rel in ("build/bin/llama-perplexity", "build/llama-perplexity", "third_party/llama.cpp/build/bin/llama-perplexity"):
        cand = os.path.join(root, rel)
        if os.access(cand, os.X_OK):
            return cand
    return shutil.which("llama-perplexity") or ""


def reference_command(perplexity, reference, corpus, ctx, threads, chunks, logits):
    """Pass 1: score the reference and keep its logits. Both passes must cover the same tokens."""
    return [perplexity, "-m", reference, "-f", corpus, "--save-all-logits", logits,
            "-c", str(ctx), "-b", str(ctx), "-t", str(threads), "--chunks", str(chunks)]


def candidate_command(perplexity, candidate, corpus, ctx, threads, chunks, logits):
    """Pass 2: --kl-divergence-base is what makes perplexity print Same top p at all."""
    return [perplexity, "-m", candidate, "-f", corpus, "--kl-divergence",
            "--kl-divergence-base", logits,
            "-c", str(ctx), "-b", str(ctx), "-t", str(threads), "--chunks", str(chunks)]


def run(args):
    perplexity = find_perplexity(args.perplexity)
    if not perplexity:
        print("top1_agree: no llama-perplexity found: pass --perplexity PATH (build it from "
              "third_party/llama.cpp, or install one)", file=sys.stderr)
        return 2
    for what, path in (("candidate", args.candidate), ("reference", args.reference), ("corpus", args.corpus)):
        if not os.path.exists(path):
            print(f"top1_agree: no {what} at {path}", file=sys.stderr)
            return 2
    refusal = length_refusal(args.context, args.chunks)
    if refusal:
        print(f"top1_agree: {refusal}", file=sys.stderr)
        return 2

    # The base logits are tens of MB per chunk (one row per token), so they live beside the corpus and
    # go away with the run unless --logits-base names a file to keep.
    keep = args.logits_base
    scratch = None
    if not keep or not os.path.exists(keep):
        scratch = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(args.corpus)) or None)
        logits = keep or os.path.join(scratch, "base.logits")
    else:
        logits = keep
        # A base built from another corpus, context or chunk count compares different tokens and its
        # percentages mean nothing, so a reused --logits-base is checked rather than trusted.
        why = base_mismatch(logits, args.corpus, args.context, args.chunks)
        if why:
            print(f"top1_agree: {why}", file=sys.stderr)
            return 2
    try:
        if not os.path.exists(logits):
            cmd = reference_command(perplexity, args.reference, args.corpus, args.context,
                                    args.threads, args.chunks, logits)
            print("+ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
            ref = subprocess.run(cmd, capture_output=True, text=True)
            if ref.returncode == 0 and os.path.exists(logits):
                write_base_meta(logits, args.corpus, args.context, args.chunks)
            if ref.returncode != 0 or not os.path.exists(logits):
                print(f"top1_agree: the reference pass failed (rc {ref.returncode}); tail:", file=sys.stderr)
                print("\n".join((ref.stdout + ref.stderr).strip().splitlines()[-8:]), file=sys.stderr)
                return 2
        cmd = candidate_command(perplexity, args.candidate, args.corpus, args.context,
                                args.threads, args.chunks, logits)
        print("+ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        text = proc.stdout + proc.stderr
        if proc.returncode != 0 and not SAME_TOP.search(text):
            print(f"top1_agree: llama-perplexity rc {proc.returncode} and no comparison; tail:", file=sys.stderr)
            print("\n".join(text.strip().splitlines()[-8:]), file=sys.stderr)
            return 2
        measured = parse_output(text)
    except ValueError as err:
        print(f"top1_agree: {err}", file=sys.stderr)
        return 2
    finally:
        if scratch:
            shutil.rmtree(scratch, ignore_errors=True)
    # `scored_tokens` is perplexity.cpp:1739's own count, so the tolerance the verdict quotes is the
    # number of tokens that were actually compared -- not chunks x (n_ctx-1), which is twice that.
    ok, line = decide(measured, args.bar, tokens=scored_tokens(args.context, args.chunks))
    print(line)
    return 0 if ok else 1


def self_test():
    failures = 0
    checks = 0

    def check(ok, what, detail=""):
        nonlocal failures, checks
        checks += 1
        if ok:
            print(f"ok   {what}")
            return
        failures += 1
        print(f"FAIL {what}{': ' + detail if detail else ''}")

    # The rows below are llama.cpp's own shape (perplexity.cpp:1837), copied from a real run: the
    # earlier fixture invented a `0 - 511` token-range row, so a regex that never matched the real table
    # passed its own test and the worst-chunk figure the docs promise was never printed (review, 06:05Z).
    summary = """\
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              RMS   Same top p
   1      26.7141 ±    6.0536      -0.00000 ±       -nan      -0.00000 ±    0.00000     0.000 ±  0.000 %     99.870 ±  0.021 %
Mean PPL(Q)                   :   8.123456 ± 0.001234
Mean PPL(base)                :   8.111111 ± 0.001111
Mean KLD                      :   0.000123 ± 0.000004
RMS Δp    :  0.512 ± 0.010 %
Same top p: 99.870 ±  0.021 %
"""
    m = parse_output(summary)
    check(m["same_top"] == 99.870, "the same-top line parses", repr(m))
    check(m["same_top_sigma"] == 0.021, "the same-top sigma parses")
    check(abs(m["mean_kld"] - 0.000123) < 1e-9, "mean KLD parses")
    check(m["chunks"] == 1 and m["worst_chunk"] == 99.870, "the chunk table is read", repr(m.get("chunks")))
    ok, line = decide(m)
    check(ok and "PASS" in line, "99.87 % clears the 99.5 % bar", line)
    ok, line = decide({**m, "same_top": 99.500}, 99.5)
    check(ok, "the bar is inclusive: exactly 99.5 % passes", line)
    ok, line = decide({**m, "same_top": 99.499}, 99.5)
    check(not ok and "FAIL" in line, "one thousandth under the bar fails", line)
    check("worst of" in decide(m)[1], "the worst chunk is reported when the table has rows", decide(m)[1])
    _, line = decide({"same_top": 100.0, "same_top_sigma": 0.0}, 99.5, tokens=1023)
    check("bar tolerates 5 disagreements" in line and "0.098 %" in line,
          "a token count turns the bar into a count of allowed disagreements", line)
    _, line = decide({"same_top": 100.0, "same_top_sigma": 0.0}, 99.5, tokens=100)
    check("every token must agree" in line, "at small n it says the bar needs every token", line)
    check("tokens," not in decide(m)[1], "no token count, no token claim")

    # Report-only guarantee: the gate bar and these fixture verdicts are the same before and after
    # the offline --logits-pair report was added; it cannot change a pass/fail decision.
    check(BAR == 99.5, "report-only: the 99.5 % gate bar is unchanged", repr(BAR))
    for meas, want_ok, want_word in ((dict(m), True, "PASS"),
                                     ({**m, "same_top": 99.500}, True, "PASS"),
                                     ({**m, "same_top": 99.499}, False, "FAIL")):
        got_ok, got_line = decide(meas)
        check(got_ok == want_ok and f"bar 99.5 %, {want_word}" in got_line,
              f"report-only: fixture verdict {meas['same_top']:.3f} % stays {want_word} before and after", got_line)

    # two chunks, one weak: the mean can look fine while a chunk is not
    two = summary.replace(
        "     99.870 ±  0.021 %\n",
        "     99.990 ±  0.021 %\n"
        "   2      27.1000 ±    6.1000       0.00041 ±    0.00041      -0.00000 ±    0.00000     0.000 ±  0.000 %      99.750 ±  0.030 %\n")
    m2 = parse_output(two)
    check(m2["chunks"] == 2 and m2["worst_chunk"] == 99.750, "the worst chunk is the minimum, not the first",
          repr(m2.get("worst_chunk")))

    # review 06:05Z item 2: perplexity.cpp:1889 prints no statistics below 100 compared tokens, and
    # :1739 compares only the second half of each chunk, so the count is n_ctx-1-n_ctx/2 per chunk.
    check(scored_tokens(512, 1) == 255 and scored_tokens(512, 4) == 1020 and scored_tokens(64, 2) == 62,
          "the compared-token count is perplexity's own arithmetic", repr(scored_tokens(512, 4)))
    check(scored_tokens(2, 1) == 0, "a 2-token context compares nothing")
    check(length_refusal(512, 1) == "", "a 512-token chunk will print statistics")
    ref64 = length_refusal(64, 1)
    check("compares 31 token(s)" in ref64 and "below 100" in ref64,
          "a context too short to print statistics is refused up front", ref64)
    check(length_refusal(64, 4) == "", "more chunks reach 100 without a longer context")
    check(length_refusal(100, 1) != "" and length_refusal(101, 1) != "",
          "one chunk under 201 tokens never prints statistics, however round the number")

    try:
        parse_output("llama_model_load: error loading model\n")
        check(False, "a failed load raises instead of reading as 0 %")
    except ValueError as err:
        check("did not score" in str(err), "a failed load raises instead of reading as 0 %", str(err))

    # the whole path against a stand-in binary: two passes, argv, parse, verdict, exit code
    with tempfile.TemporaryDirectory() as tmp:
        fake = os.path.join(tmp, "llama-perplexity")
        with open(fake, "w") as f:
            f.write("#!/bin/sh\n")
            f.write("case \"$*\" in\n")
            # pass 1 must name --save-all-logits; create that file so the tool believes the pass ran
            f.write("  *--save-all-logits*) logits=\"\"; prev=\"\"; for a in \"$@\"; do \n")
            f.write("      [ \"$prev\" = \"--save-all-logits\" ] && logits=\"$a\"; prev=\"$a\"; done\n")
            f.write("      : > \"$logits\"; echo 'Final estimate: PPL = 8.1'; exit 0;;\n")
            f.write("esac\n")
            f.write("echo 'Same top p: 99.870 ±  0.021 %'\n")
        # 0o700: the file lives in a mkdtemp directory (0700) and only this user runs it
        os.chmod(fake, 0o700)
        for name in ("cand.gguf", "ref.gguf"):
            with open(os.path.join(tmp, name), "w"):
                pass                                    # an empty file is enough: the fake never reads it
        corpus = os.path.join(tmp, "texts.txt")
        with open(corpus, "w") as fh:
            fh.write("hello")

        import argparse as _argparse
        import contextlib
        import io
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            rc = run(_argparse.Namespace(candidate=os.path.join(tmp, "cand.gguf"), reference=os.path.join(tmp, "ref.gguf"),
                                         corpus=corpus, perplexity=fake, context=512, threads=4, chunks=1,
                                         logits_base="", bar=BAR))
        check(rc == 0 and "PASS" in buf.getvalue(), "a run that clears the bar exits 0", buf.getvalue())
        check("--save-all-logits" in err.getvalue() and "--kl-divergence-base" in err.getvalue(),
              "both passes ran: the reference first, then the comparison", err.getvalue())
        leftovers = [n for n in os.listdir(tmp) if n != "llama-perplexity" and n.endswith(".logits")]
        check(not leftovers, "the base logits do not survive the run", repr(leftovers))

        # review 06:05Z item 3: a kept base is only comparable to the corpus, context and chunk count it
        # was built from, so reusing one is checked instead of trusted.
        kept = os.path.join(tmp, "kept.logits")
        write_base_meta(kept, corpus, 512, 2)
        check(base_mismatch(kept, corpus, 512, 2) == "", "a base built from these settings is reusable")
        other = os.path.join(tmp, "other.txt")
        with open(other, "w") as fh:
            fh.write("different text")
        check("different corpus" in base_mismatch(kept, other, 512, 2),
              "a base built from another corpus is refused", base_mismatch(kept, other, 512, 2))
        check("this run is 512/4" in base_mismatch(kept, corpus, 512, 4),
              "a base built at another chunk count is refused", base_mismatch(kept, corpus, 512, 4))
        check("no record of what it scored" in base_mismatch(kept + "x", corpus, 512, 2),
              "a base with no record of what it scored is refused", base_mismatch(kept + "x", corpus, 512, 2))

        with open(fake, "w") as f:
            f.write("#!/bin/sh\ncase \"$*\" in *--save-all-logits*) prev=\"\"; for a in \"$@\"; do "
                    "[ \"$prev\" = \"--save-all-logits\" ] && : > \"$a\"; prev=\"$a\"; done; exit 0;; esac\n"
                    "echo 'Same top p: 98.000 ±  0.100 %'\n")
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            rc = run(_argparse.Namespace(candidate=os.path.join(tmp, "cand.gguf"), reference=os.path.join(tmp, "ref.gguf"),
                                         corpus=corpus, perplexity=fake, context=512, threads=4, chunks=1,
                                         logits_base="", bar=BAR))
        check(rc == 1, "a run under the bar exits 1", buf.getvalue())

        # a reference pass that dies must read as "could not measure", not as 0 % agreement
        with open(fake, "w") as f:
            f.write("#!/bin/sh\necho 'llama_model_load: error' >&2\nexit 1\n")
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            rc = run(_argparse.Namespace(candidate=os.path.join(tmp, "cand.gguf"), reference=os.path.join(tmp, "ref.gguf"),
                                         corpus=corpus, perplexity=fake, context=512, threads=4, chunks=1,
                                         logits_base="", bar=BAR))
        check(rc == 2, "a dead reference pass exits 2", buf.getvalue())

    # offline logits-pair proposal: high-confidence agreement and floor column, no GGUF run
    with tempfile.TemporaryDirectory() as tmp:
        def write_kld(path, toks, probs_rows):
            import math
            with open(path, "wb") as fh:
                fh.write(LOGITS_MAGIC)
                fh.write(struct.pack("<iii", 8, 4, 1))
                fh.write(struct.pack("<8i", *toks))
                for probs in probs_rows:
                    scale, min_lp = 1.0 / 256.0, -16.0
                    codes = [max(0, min(65535, round((math.log(p) - min_lp) / scale))) for p in probs]
                    fh.write(struct.pack("<ff", scale, min_lp))
                    fh.write(struct.pack("<4H", *codes))
        toks = list(range(1, 9))
        ref_rows = [[0.7, 0.2, 0.05, 0.05], [0.35, 0.35, 0.2, 0.1], [0.5, 0.25, 0.15, 0.1]]
        cand_rows = [[0.7, 0.2, 0.05, 0.05], [0.35, 0.35, 0.2, 0.1], [0.25, 0.5, 0.15, 0.1]]
        ref_kld = os.path.join(tmp, "ref.kld")
        cand_kld = os.path.join(tmp, "cand.kld")
        floor_kld = os.path.join(tmp, "floor.kld")
        write_kld(ref_kld, toks, ref_rows)
        write_kld(cand_kld, toks, cand_rows)
        write_kld(floor_kld, toks, ref_rows)
        lm = logits_pair_metrics(ref_kld, cand_kld)
        check(lm["tokens"] == 3 and abs(lm["same_top_pct"] - 66.667) < 0.01,
              "logits pair: same-top-1 counts the common scored rows", repr(lm))
        check(lm["high_conf_n"] == 2 and lm["high_conf_same"] == 1 and lm["high_conf_pct"] == 50.0,
              "logits pair: agreement where reference p1 >= 0.5 is reported", repr(lm))
        check(lm["mean_kld"] > 0.0, "logits pair: mean KL(ref||cand) is positive on a disagreement", repr(lm))
        fm = logits_pair_metrics(ref_kld, floor_kld)
        check(fm["same_top_pct"] == 100.0 and fm["high_conf_pct"] == 100.0,
              "logits pair: identical same-file control pair is 100 %", repr(fm))
        import contextlib as _ctx
        import io as _io
        buf, err = _io.StringIO(), _io.StringIO()
        with _ctx.redirect_stdout(buf), _ctx.redirect_stderr(err):
            rc = report_logits_pair(_argparse.Namespace(logits_pair=(ref_kld, cand_kld),
                                                        floor_pair=(ref_kld, floor_kld)))
        out = buf.getvalue()
        check(rc == 0 and "floor" in out and "50.000 % (1/2)" in out and "100.000 %" in out,
              "logits pair: the floor column is filled from the control pair", out)
        check(rc == 0, "report-only: a below-bar pair report exits 0 and changes no verdict", out)
        with _ctx.redirect_stdout(buf), _ctx.redirect_stderr(err):
            rc = report_logits_pair(_argparse.Namespace(logits_pair=(ref_kld, cand_kld), floor_pair=None))
        check(rc == 0 and "no same-file control pair" in buf.getvalue(),
              "logits pair: without a control pair the floor is reported as absent", buf.getvalue())
        bad_toks = [1, 2, 3, 4, 5, 6, 7, 99]
        bad_kld = os.path.join(tmp, "bad.kld")
        write_kld(bad_kld, bad_toks, ref_rows)
        try:
            logits_pair_metrics(ref_kld, bad_kld)
            check(False, "logits pair: different token streams are refused")
        except ValueError as e:
            check("do not score the same tokens" in str(e),
                  "logits pair: different token streams are refused", str(e))

    ref_cmd = reference_command("llama-perplexity", "r.gguf", "t.txt", 512, 4, 1, "b.logits")
    cand_cmd = candidate_command("llama-perplexity", "c.gguf", "t.txt", 512, 4, 1, "b.logits")
    check(ref_cmd[2] == "r.gguf" and "--save-all-logits" in ref_cmd and "--kl-divergence" not in ref_cmd,
          "the reference pass scores the reference and saves its logits", " ".join(ref_cmd))
    check(cand_cmd[2] == "c.gguf" and "--kl-divergence-base" in cand_cmd and "b.logits" in cand_cmd,
          "the candidate pass compares against that file", " ".join(cand_cmd))
    check(ref_cmd[ref_cmd.index("--chunks") + 1] == cand_cmd[cand_cmd.index("--chunks") + 1],
          "both passes score the same number of chunks")

    print(f"\ntop1_agree self-test: {checks - failures}/{checks} arms passed")
    return 0 if failures == 0 else 1


def main(argv):
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if argv and argv[0] == "--self-test":
        return self_test()
    ap = argparse.ArgumentParser(description="same-top-1 of a converted GGUF against a reference GGUF (engine#3857)")
    ap.add_argument("--candidate", help="the GGUF this converter wrote")
    ap.add_argument("--reference", help="the same checkpoint written by another path (bf16)")
    ap.add_argument("--corpus", help="plain text to score")
    ap.add_argument("--perplexity", default="", help="llama-perplexity binary (default: this tree's build, then PATH)")
    ap.add_argument("--context", type=int, default=512, help="tokens per chunk (default 512)")
    ap.add_argument("--threads", type=int, default=4, help="threads (default 4)")
    ap.add_argument("--chunks", type=int, default=1, help="512-token chunks to score (default 1)")
    ap.add_argument("--logits-base", default="", help="keep the reference logits here, and reuse them on a later run")
    ap.add_argument("--bar", type=float, default=BAR, help=f"same-top-1 percentage that passes (default {BAR})")
    ap.add_argument("--logits-pair", nargs=2, metavar=("REF", "CAND"),
                    help="offline report from two llama-perplexity _logits_ files (no GGUF run)")
    ap.add_argument("--floor-pair", nargs=2, metavar=("FLOOR_REF", "FLOOR_CAND"),
                    help="same-file control pair whose same-top-1 fills the floor column (with --logits-pair)")
    args = ap.parse_args(argv)
    if args.logits_pair:
        if args.candidate or args.reference or args.corpus:
            ap.error("--logits-pair cannot be combined with --candidate/--reference/--corpus")
        return report_logits_pair(args)
    if args.floor_pair:
        ap.error("--floor-pair requires --logits-pair")
    for name in ("candidate", "reference", "corpus"):
        if not getattr(args, name):
            ap.error(f"--{name} is required (or use --logits-pair)")
    return run(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
