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
prove nothing about accuracy. `--dtype f32` on our side and `--dtype bf16` on the reference is not
needed: bf16 against bf16 is the question the issue asks, and the bar is about tokens, not bits.

Usage:
    top1_agree.py --candidate OUT.gguf --reference REF.gguf --corpus TEXTS.txt [options]
    top1_agree.py --self-test
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

BAR = 99.5

# `Same top p: %6.3lf ± %5.3lf %%` from tools/perplexity/perplexity.cpp, and the same shape for the
# uncertainty on every other summary line.
SAME_TOP = re.compile(r"^Same top p:\s*([0-9.]+)\s*±\s*([0-9.]+)\s*%", re.M)
MEAN_KLD = re.compile(r"^Mean KLD\s*:\s*([0-9.]+)\s*±\s*([0-9.]+)", re.M)
# One row per chunk, so a good mean cannot hide one bad chunk: `  0  -  511  ...`.
CHUNK_ROW = re.compile(r"^\s*[0-9]+\s+-\s+[0-9]+\s+.*?([0-9]+\.[0-9]+)\s*%\s*$", re.M)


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
        out["worst_chunk"] = min(float(r) for r in rows)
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

    # The base logits are tens of MB per chunk (one row per token), so they live beside the corpus and
    # go away with the run unless --logits-base names a file to keep.
    keep = args.logits_base
    scratch = None
    if not keep or not os.path.exists(keep):
        scratch = tempfile.mkdtemp(dir=os.path.dirname(os.path.abspath(args.corpus)) or None)
        logits = keep or os.path.join(scratch, "base.logits")
    else:
        logits = keep
    try:
        if not os.path.exists(logits):
            cmd = reference_command(perplexity, args.reference, args.corpus, args.context,
                                    args.threads, args.chunks, logits)
            print("+ " + " ".join(shlex.quote(c) for c in cmd), file=sys.stderr)
            ref = subprocess.run(cmd, capture_output=True, text=True)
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
    # perplexity scores context_length - 1 predictions per chunk; an upper bound is the honest label
    # because the last chunk of a short corpus is partial.
    ok, line = decide(measured, args.bar, tokens=args.chunks * (args.context - 1))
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

    summary = """\
    0  -  511  chunk     1  PPL(Q) 8.123456 ± 0.001234  PPL(base) 8.111111  Δ 0.15 %  KLD 0.000123  Δp RMS 0.512 %  same top p 99.870 %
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

    # two chunks, one weak: the mean can look fine while a chunk is not
    two = summary.replace("    0  -  511", "    0  -  255").replace(
        "same top p 99.870 %",
        "same top p 99.990 %\n  256  -  511  chunk     1  PPL(Q) 8.1  PPL(base) 8.1  Δ 0.1 %  KLD 0.0  Δp RMS 0.5 %  same top p 99.750 %")
    m2 = parse_output(two)
    check(m2["chunks"] == 2 and m2["worst_chunk"] == 99.750, "the worst chunk is the minimum, not the first",
          repr(m2.get("worst_chunk")))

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
            open(os.path.join(tmp, name), "w").close()
        corpus = os.path.join(tmp, "texts.txt")
        open(corpus, "w").write("hello")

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
    ap.add_argument("--candidate", required=True, help="the GGUF this converter wrote")
    ap.add_argument("--reference", required=True, help="the same checkpoint written by another path (bf16)")
    ap.add_argument("--corpus", required=True, help="plain text to score")
    ap.add_argument("--perplexity", default="", help="llama-perplexity binary (default: this tree's build, then PATH)")
    ap.add_argument("--context", type=int, default=512, help="tokens per chunk (default 512)")
    ap.add_argument("--threads", type=int, default=4, help="threads (default 4)")
    ap.add_argument("--chunks", type=int, default=1, help="512-token chunks to score (default 1)")
    ap.add_argument("--logits-base", default="", help="keep the reference logits here, and reuse them on a later run")
    ap.add_argument("--bar", type=float, default=BAR, help=f"same-top-1 percentage that passes (default {BAR})")
    args = ap.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
