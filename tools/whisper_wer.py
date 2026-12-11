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
"""Word error rate of whisper_transcribe runs on a manifest (tools/whisper_ls_subset.py), and token agreement between
two runs of the same set (engine#1783).

    whisper_wer.py <manifest.json> <arm dir> [<reference arm dir>] [--tokenizer DIR] [--diffs]

An arm dir holds either one `<id>.log` per utterance (the tool's stdout; its `ids:` line is read) or one `<id>.txt`
holding a transcript as text -- which is what the served verb answers (engine#3864). With `--serve URL` the run fills
such a dir itself, POSTing each manifest wav to `POST URL/v1/audio/transcriptions` (a curl child, so no HTTP library
is needed; `--serve-model NAME` adds the `model` field).

The ids are detokenised
with the multilingual Whisper tokenizer (tokenizer.json; default: the first whisper-tiny or whisper-small snapshot in the
Hugging Face cache) and both sides go through Whisper's English text normalizer (normalizer.json, transformers'
EnglishTextNormalizer) before a word-level Levenshtein distance; WER is total errors over total reference words.
With a reference arm it also prints the WER difference in points, how many utterances have identical token sequences,
and the token edit distance over the reference's tokens.

Needs `tokenizers` and `transformers` for the id arms and for Whisper's own English text normalizer. Neither is
required for a TEXT arm on a box without them: the run then falls back to a documented plain normalizer (NFKC,
casefold, punctuation to spaces, collapse) and says so on its first line, because a WER quoted without which
normalizer produced it is not comparable to any published number.
"""
import argparse
import glob
import json
import subprocess
import os
import sys


def find_tokenizer():
    for name in ("whisper-tiny", "whisper-small", "whisper-base"):
        hits = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--openai--{name}/snapshots/*/tokenizer.json"))
        if hits:
            return os.path.dirname(hits[0])
    return None


def ids_of(d, uid):
    p = os.path.join(d, uid + ".log")
    if not os.path.exists(p):
        return None
    with open(p, errors="replace") as f:
        for ln in f:
            if ln.startswith("ids:"):
                return [int(x) for x in ln[4:].split() if x.lstrip("-").isdigit()]
    return None


def text_of(d, uid):
    """A text arm: <id>.txt holds the transcript as the served verb returned it (engine#3864)."""
    p = os.path.join(d, uid + ".txt")
    if not os.path.exists(p):
        return None
    with open(p, errors="replace") as f:
        return f.read()


def plain_normalize(s):
    """The fallback normalizer: NFKC, casefold, punctuation to spaces, collapse.

    It is NOT Whisper's EnglishTextNormalizer (which also expands numbers and strips fillers), so a WER quoted from
    it is comparable to itself and not to a published figure. The run prints which one it used.
    """
    import unicodedata
    s = unicodedata.normalize("NFKC", s).casefold()
    s = "".join(" " if (c in "\u2019'\".,!?;:()-" or unicodedata.category(c)[0] == "P") else c for c in s)
    return " ".join(s.split())


def serve_arm(url, manifest, out_dir, model="", manifest_dir="."):
    """Fill an arm dir from a running `1bit serve`: one POST per manifest wav, the transcript to <id>.txt.

    A manifest may name each wav (`wav`) or rely on the layout `whisper_ls_subset.py` writes, `wav/<id>.wav`
    beside `manifest.json` -- which is the one this was written for and the one that has no `wav` key.
    """
    os.makedirs(out_dir, exist_ok=True)
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/v1/audio/transcriptions"):
        endpoint += "/v1/audio/transcriptions"
    done = 0
    for m in manifest:
        wav = m.get("wav") or os.path.join(manifest_dir, "wav", m["id"] + ".wav")
        if not os.path.exists(wav):
            print(f"  {m['id']}: no wav at {wav}", file=sys.stderr)
            continue
        # `-w` so the HTTP status arrives with the body: `curl -sS` exits 0 on a 4xx/5xx, so without it a proxy's
        # 502 page would be scored as a transcript and the run would report a WER over an error message.
        cmd = ["curl", "-sS", "-X", "POST", endpoint, "-F", f"file=@{wav};type=audio/wav",
               "-F", "response_format=text", "-w", "\n%{http_code}"]
        if model:
            cmd += ["-F", f"model={model}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        out = os.path.join(out_dir, m["id"] + ".txt")
        if r.returncode != 0:
            print(f"  {m['id']}: curl failed ({r.returncode}): {r.stderr.strip()[:120]}", file=sys.stderr)
            continue
        body, _, code = r.stdout.rpartition("\n")
        if not code.strip().startswith("2"):
            print(f"  {m['id']}: serve answered HTTP {code.strip()}: {body.strip()[:160]}", file=sys.stderr)
            continue
        if body.lstrip().startswith("{"):        # a JSON error with response_format ignored
            try:
                j = json.loads(body)
                print(f"  {m['id']}: serve answered {j.get('error', j)}", file=sys.stderr)
                continue
            except ValueError:
                # Status was 2xx and the body merely begins with `{`, which a transcript legitimately can. It is the
                # answer, so fall through and write it; silence here is the intended outcome, not a swallowed error.
                pass
        with open(out, "w") as f:
            f.write(body)
        done += 1
    return done


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest")
    ap.add_argument("arm")
    ap.add_argument("ref", nargs="?")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--diffs", action="store_true", help="print each utterance whose tokens differ from the reference")
    ap.add_argument("--serve", default=None,
                    help="fill the arm dir from a running 1bit serve at this URL (POST /v1/audio/transcriptions)")
    ap.add_argument("--serve-model", default="", help="the `model` field to send with --serve")
    a = ap.parse_args()

    # The libraries are needed for the ID arms (detokenising) and for Whisper's own normalizer. A TEXT arm on a box
    # with neither still scores, with the fallback normalizer and a line saying so (engine#3864).
    try:
        import tokenizers
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
        norm = None
    except ImportError:
        tokenizers = None
        EnglishTextNormalizer = None
        norm = plain_normalize

    with open(a.manifest) as f:
        man = json.load(f)

    if a.serve:
        arm_dir = a.arm
        n = serve_arm(a.serve, man, arm_dir, a.serve_model, os.path.dirname(os.path.abspath(a.manifest)))
        print(f"served: {n} of {len(man)} utterance(s) -> {arm_dir}/")

    tdir = a.tokenizer or find_tokenizer()
    tok = None
    if tdir is not None and tokenizers is not None:
        tok = tokenizers.Tokenizer.from_file(os.path.join(tdir, "tokenizer.json"))
        with open(os.path.join(tdir, "normalizer.json")) as f:
            norm = EnglishTextNormalizer(json.load(f))
    if norm is None:
        sys.exit("needs tokenizers and transformers: pass --tokenizer DIR, or score a TEXT arm (<id>.txt)")
    if norm is plain_normalize:
        print("normalizer: plain (no transformers on this box) -- NFKC, casefold, punctuation to spaces; "
              "NOT comparable to a published WER")
    else:
        print("normalizer: Whisper EnglishTextNormalizer")
    text = (lambda ids: tok.decode([i for i in ids if i < 50257])) if tok is not None else (lambda ids: "")

    normalize = norm
    assert normalize is not None            # guarded above: sys.exit when neither source is available

    def hypothesis(d, uid):
        """(text, ids) for one utterance: a text arm has the transcript, an id arm needs the tokenizer."""
        t = text_of(d, uid)
        if t is not None:
            return t, None
        ids = ids_of(d, uid)
        if ids is None:
            return None, None
        return (text(ids) if tok is not None else None), ids

    def score(d, only=None):
        errs = words = 0
        hyp = {}
        for m in man:
            if only is not None and m["id"] not in only:
                continue
            t, ids = hypothesis(d, m["id"])
            if t is None:
                continue
            hyp[m["id"]] = (t, ids)
            r = normalize(m["text"]).split()
            errs += edit_distance(r, normalize(t).split())
            words += len(r)
        return errs, words, hyp

    e, n, hyp = score(a.arm)
    if not hyp:
        # "WER 0.000 %" over nothing is the worst answer this tool can print: it reads as a perfect arm. Nothing
        # was scored, and the reason is in the lines above (an empty dir, or a serve that never answered).
        sys.exit(f"{a.arm}: nothing scored -- no <id>.log or <id>.txt for any of the {len(man)} manifest utterance(s)")
    print(f"{a.arm}: {len(hyp)} of {len(man)} utterances, {n} reference words, {e} word errors, WER {100.0 * e / max(n, 1):.3f} %")
    if a.ref:
        _, _, ref_all = score(a.ref)
        both = set(hyp) & set(ref_all)   # both arms are scored on the utterances they share
        e, n, hyp = score(a.arm, both)
        e2, n2, ref = score(a.ref, both)
        same = sum(1 for k in both if hyp[k][0] == ref[k][0])
        print(f"on the {len(both)} shared utterances ({n} reference words): {a.arm} {e} errors, WER {100.0 * e / max(n, 1):.3f} %; "
              f"{a.ref} {e2} errors, WER {100.0 * e2 / max(n2, 1):.3f} %")
        line = (f"difference: {100.0 * (e - e2) / max(n, 1):+.3f} WER points; identical transcripts "
                f"{same} of {len(both)}")
        # The token-level numbers need ids on both sides; a text arm has none, and inventing them would be worse
        # than saying what is missing.
        if all(hyp[k][1] is not None and ref[k][1] is not None for k in both) and both:
            te = sum(edit_distance(ref[k][1], hyp[k][1]) for k in both)
            tn = sum(len(ref[k][1]) for k in both)
            line += f"; token edits {te} of {tn} reference tokens ({100.0 * te / max(tn, 1):.3f} %)"
        else:
            line += "; token edits not computed (a text arm carries no ids)"
        print(line)
        if a.diffs:
            for k in sorted(both):
                if hyp[k][0] != ref[k][0]:
                    print(f"  {k}\n    ref: {ref[k][0].strip()}\n    arm: {hyp[k][0].strip()}")


if __name__ == "__main__":
    main()
