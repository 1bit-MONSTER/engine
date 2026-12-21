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
"""Host-side checks of the HRX hardware gate's judges (docs/hw-gate.md), no GPU needed:
tools/kat.py against a fake OpenAI server (pass, cache-path near-tie = WARN, cache-path wrong
answer = FAIL, nondeterminism = FAIL, golden drift = FAIL, a case the golden also missed = not a
FAIL) and tools/hw_gate_manifest.py (KLD verdicts, placement verdicts, manifest verification)."""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAT = os.path.join(ROOT, "tools", "kat.py")
MAN = os.path.join(ROOT, "tools", "hw_gate_manifest.py")

STATE = {"mode": "good", "n": 0}

# the cases whose "secret code" prompt prime-diff / prime-wrong-repeat make differ between the fresh request and
# the repeats (needle_words=600 in kat(); varied-40w is len 286, the only one prime-diff-one touches)
KNOWN_CASES = "needle,varied-40w,varied-120w,varied-270w,varied-420w"


def answer(prompt, cached):
    if "capital of France" in prompt:
        return ["Paris", "."]
    if "17 * 23" in prompt:
        return ["391"]
    if "def add" in prompt or "Python function" in prompt:
        return ["def add", "(a, b):", " return a + b"]
    if "color is the box" in prompt:
        return ["green"]
    if STATE["mode"] == "golden-missed" and "secret code" in prompt and len(prompt) < 3000:
        return ["21"]           # a small model missing the short needles, at the release pin too
    if STATE["mode"] == "cache-wrong" and cached and "secret code" in prompt:
        return ["21"]
    if STATE["mode"] == "cache-tie" and cached and "secret code" in prompt:
        return ["7341", " was", " it"]
    if (STATE["mode"] == "prime-diff" and not cached and "secret code" in prompt) or \
            (STATE["mode"] == "prime-diff-one" and not cached and "secret code" in prompt and len(prompt) == 286):
        # engine#4452: the FIRST fresh request for a prompt after a long warm answers differently; the repeats
        # (and any later request) agree. --prime sends that first request as the prime, and only the case NAMED in
        # --known-fresh-nondet may differ from the repeats without failing (scoped allowance, #4506 review).
        seen = STATE.setdefault("seen", {})
        seen[len(prompt)] = seen.get(len(prompt), 0) + 1
        if seen[len(prompt)] == 1:
            return ["The", " code", " is", " 7341"]
    if STATE["mode"] == "prime-wrong-repeat" and "secret code" in prompt:
        # the fresh request answers correctly; every later request for that prompt (repeats and the cache ones)
        # answers something without the expected number (the HRX bug landing before the answer token): the expect
        # check is on the fresh answer, so this is the known mismatch, not an `expected ... got ...` FAIL (#4506 note)
        seen = STATE.setdefault("seen", {})
        k = len(prompt)
        if not cached:
            seen[k] = seen.get(k, 0) + 1
        if seen.get(k, 0) > 1:
            return ["wrong"]
    if STATE["mode"] == "flaky" and "secret code" in prompt:
        STATE["n"] += 1
        return ["7341"] if STATE["n"] % 2 else ["7341", "!"]
    if STATE["mode"] == "drift" and "secret code" in prompt:
        return ["The", " code", " is", " 7341"]
    return ["7341", " is", " the", " code"] if "secret code" in prompt else ["?"]


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b"{}"
        st = STATE.get("served_through")
        if st is not None and self.path.rstrip("/") in ("/health", "/v1/health"):
            body = json.dumps({"status": "ok", "served_through": st}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"]
        if STATE["mode"] == "prime-fail" and not body.get("cache_prompt", True):
            # the first fresh request of a prompt fails (the prime): kat must FAIL on it and must not silently skip
            # the golden comparison (review CHANGES at dd68447d)
            seen = STATE.setdefault("seen", {})
            seen[len(prompt)] = seen.get(len(prompt), 0) + 1
            if seen[len(prompt)] == 1:
                self.send_response(500)
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(b"boom")
                return
        toks = answer(prompt, body.get("cache_prompt", True))
        # top-2 margin 0.3 at token 1 (a near-tie), 5.0 elsewhere
        content = [{"token": t, "logprob": -0.1,
                    "top_logprobs": [{"logprob": -0.1}, {"logprob": -0.4 if i == 1 else -5.1}]}
                   for i, t in enumerate(toks)]
        out = {"choices": [{"message": {"content": "".join(toks)}, "logprobs": {"content": content}}],
               "usage": {"prompt_tokens": len(prompt) // 4}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def kat(url, *args):
    p = subprocess.run([sys.executable, KAT, *args, "--url", url, "--repeat", "2", "--needle-words", "600"],
                       capture_output=True, text=True)
    return p.returncode, p.stdout


def result_build_real_failure_missing(src):
    """The one build FAIL that must survive: a compile that ran and failed, not a box condition."""
    return 'result build FAIL $(( $(date +%s) - t0 )) "see ' not in src


def script_invariants():
    """The gate's lock placement, from the script itself (no GPU needed): engine#682 took ~/npu.lock off the
    GPU steps, because an NPU serve and the GPU run concurrently here (engine#673 measured ~87 % of the NPU
    stream's bandwidth with the GPU busy). A flock creeping back into gpu() would silently re-break it."""
    bad = []
    with open(os.path.join(ROOT, "scripts", "hw-gate.sh")) as f:
        src = f.read()
    start = src.find("\ngpu() {")
    body = src[start + 1:]
    body = body[:body.find("\n}\n")]
    if start < 0 or "flock" in body:
        bad.append("gpu() must not take ~/npu.lock (engine#682): the GPU step path holds no lock")
    npu = src.find("if has npu;")
    if npu < 0 or "flock" not in src[npu:]:
        bad.append("the NPU phase must still hold ~/npu.lock: an NPU dispatch must not overlap another")
    # engine#2501: an absent INPUT is a SKIP row, not a FAIL row. The exit code already said so
    # (infra=1 -> exit 2), but the row is what a human reads, and it said FAIL on something nobody can
    # fix -- so every PR went red on main's own pin. A `sed` over all three FAILs would also flip the
    # KLD row, and that one is a RESULT: asserted below to stay FAIL.
    for absent in ('"model missing', '"text missing'):
        i = src.find(absent)
        if i < 0:                       # renamed or removed: fail rather than pass over nothing
            bad.append(f"no {absent} row found: the absent-input rows must exist and be SKIP")
            continue
        line = src[src.rfind(chr(10), 0, i) + 1:src.find(chr(10), i)]
        if " SKIP " not in line:
            bad.append(f"{absent} must be SKIP, not FAIL: an absent input is not a result (engine#2501)")
        if "infra=1" not in line:       # SKIP alone would let "ran nothing" look like "all passed"
            bad.append(f"{absent} must keep infra=1, so a run with no inputs still exits 2")
    # engine#2501/#2522's rule, third site: a GPU token held by another job is "could not run", not a
    # verdict on the PR under test. As a FAIL row it reds every PR for a queue condition -- the most
    # frequently hit of the three infra-as-failure sites, because any lane holding the token causes it.
    if 'result gpu-token FAIL' in src:
        bad.append("a held GPU token is an infra condition: the row must be SKIP, not FAIL")
    if 'result gpu-token SKIP' not in src:
        bad.append("the gpu-token row must exist and be SKIP (it was renamed or removed)")
    # Same rule, third and fourth sites: a build that never started, or that the memory guard stopped,
    # is "could not run". The compile failure stays FAIL -- that one IS the job's verdict.
    if 'result build FAIL' in src and '"not started' in src.split('result build FAIL', 1)[1][:40]:
        bad.append("a build that never started is an infra condition: the row must be SKIP, not FAIL")
    if 'stopped by the memory guard' in src and 'result build SKIP' not in src:
        bad.append("a memory-guard stop is an infra condition: the row must be SKIP, not FAIL")
    if result_build_real_failure_missing(src):
        bad.append("the compile-failure build row must stay FAIL: that is the job's own verdict")
    if src.find('result "kld $name" FAIL') < 0:
        bad.append("the KLD mismatch row must stay FAIL: a verify mismatch is a result, not an absent input")
    # engine#2643/#2676: hw_gate_manifest's judge exits 2 when the golden's base cannot be placed (INCOMPLETE). The
    # gate's KLD row must read that as "could not run" -- SKIP + infra=1 -- after the line that maps any non-zero
    # exit to FAIL, or a shallow submodule turns every KLD row into a FAIL for a clone depth, not a measurement.
    j = src.find('hw_gate_manifest.py" judge')
    row = src.find('result "kld $name" $st', j) if j >= 0 else -1
    if j < 0 or row < 0:
        bad.append("the KLD judge call and its result row must exist (renamed or removed)")
    else:
        block = src[j:row]
        fail_at = block.find("st=FAIL")
        skip = block.find("[ $vrc = 2 ] && { st=SKIP; infra=1; }")
        if skip < 0:
            bad.append("judge exit 2 (INCOMPLETE) must map to SKIP + infra=1, not FAIL (engine#2643)")
        elif fail_at < 0 or skip < fail_at:
            bad.append("the exit-2 SKIP must come AFTER the non-zero -> FAIL line, or FAIL overwrites it")
    return bad


def main():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    bad = script_invariants()
    with tempfile.TemporaryDirectory() as d:
        gold = os.path.join(d, "g.json")
        STATE["mode"] = "good"
        rc, out = kat(url, "run", "--out", gold)
        if rc != 0 or "warn" in out:
            bad.append("good server should pass with no warning:\n" + out)
        # engine#3849/#4695: the hw-gate per-model JSON records /health's served_through, so a fallback row cannot
        # be read as a native row (null for a native /health, the object when 1bit serve went through Lemonade)
        with open(gold) as f:
            native_st = json.load(f).get("served_through")
        if native_st is not None:
            bad.append("a native /health must record served_through as null in the kat report")
        STATE["served_through"] = {"recipe": "llamacpp", "backend": "vulkan", "version": "b0000-fake",
                                    "native": False, "reason": "test"}
        stgold = os.path.join(d, "st.json")
        rc, out = kat(url, "run", "--out", stgold)
        with open(stgold) as f:
            rep = json.load(f)
        if rep.get("served_through") != STATE["served_through"]:
            bad.append("a served-through /health must be recorded in the kat report:\n" + json.dumps(rep)[:400])
        if "served through Lemonade llamacpp/vulkan/b0000-fake" not in out:
            bad.append("a served-through /health must be named on stdout, not silent:\n" + out)
        STATE.pop("served_through", None)
        rc, out = kat(url, "check", "--golden", gold)
        if rc != 0:
            bad.append("check against its own golden should pass:\n" + out)
        STATE["mode"] = "cache-tie"
        rc, out = kat(url, "check", "--golden", gold)
        if rc != 0 or "WARN cache path" not in out:
            bad.append("a cached run diverging at a near-tie is a WARN, not a FAIL:\n" + out)
        STATE["mode"] = "cache-wrong"
        rc, out = kat(url, "check", "--golden", gold)
        if rc != 1 or "misses the answer the fresh run gave" not in out:
            bad.append("a cached run missing the fresh run's answer must FAIL:\n" + out)
        STATE["mode"] = "flaky"
        rc, out = kat(url, "run")
        if rc != 1 or "nondeterministic" not in out:
            bad.append("different texts for the same fresh request must FAIL:\n" + out)
        # engine#4452: the first fresh request of a prompt differs from the repeats (measured [x, A, A] on
        # zaya1-8b varied-1620w at both pins). Without --prime the pair straddles it -> nondeterminism FAIL.
        STATE["mode"] = "prime-diff"; STATE["seen"] = {}
        rc, out = kat(url, "run")
        if rc != 1 or "nondeterministic" not in out:
            bad.append("prime-diff without --prime: the pair straddling the first request must FAIL:\n" + out)
        # with --prime and NO allowance the fresh-vs-repeat difference is not blessed: it FAILS (the allowance is
        # scoped to the named case, not a general pass -- #4506 review)
        STATE["mode"] = "prime-diff"; STATE["seen"] = {}
        rc, out = kat(url, "run", "--prime")
        if rc != 1 or "is not in the --known-fresh-nondet list" not in out:
            bad.append("prime-diff with --prime and no allowance must FAIL (unscoped):\n" + out)
        # with the allowance naming the differing cases: PASS + a known line per case, never `nondeterministic`
        STATE["mode"] = "prime-diff"; STATE["seen"] = {}
        rc, out = kat(url, "run", "--prime", "--known-fresh-nondet", KNOWN_CASES)
        if rc != 0 or not any(l.startswith("known ") for l in out.splitlines()):
            bad.append("prime-diff with the named allowance must PASS and print `known <case>` lines:\n" + out)
        if "nondeterministic" in out:
            bad.append("prime-diff with the named allowance must not report nondeterministic:\n" + out)
        # scoping: prime-diff-one touches only varied-40w (len 286); naming some OTHER case must FAIL, naming
        # varied-40w must PASS
        STATE["mode"] = "prime-diff-one"; STATE["seen"] = {}
        rc, out = kat(url, "run", "--prime", "--known-fresh-nondet", "varied-120w")
        if rc != 1 or "varied-40w is not in the --known-fresh-nondet list" not in out:
            bad.append("an allowance for another case must not cover varied-40w:\n" + out)
        STATE["mode"] = "prime-diff-one"; STATE["seen"] = {}
        rc, out = kat(url, "run", "--prime", "--known-fresh-nondet", "varied-40w")
        if rc != 0 or not any(l.startswith("known varied-40w") for l in out.splitlines()):
            bad.append("the named allowance covers its own case and only it:\n" + out)
        # a repeat that misses the expected answer while the fresh one has it is the known mismatch (for the
        # allowed case), not an `expected ... got ...` FAIL
        STATE["mode"] = "prime-wrong-repeat"; STATE["seen"] = {}
        rc, out = kat(url, "run", "--prime", "--known-fresh-nondet", KNOWN_CASES)
        if rc != 0 or "expected" in out or not any(l.startswith("known ") for l in out.splitlines()):
            bad.append("a repeat that misses the expected answer while the fresh one has it is the known mismatch:\n" + out)
        # the same mode WITHOUT the allowance fails: the expect check is per run for every other case and the
        # fresh-vs-repeat difference is not blessed
        STATE["mode"] = "prime-wrong-repeat"; STATE["seen"] = {}
        rc, out = kat(url, "run", "--prime")
        if rc != 1:
            bad.append("prime-wrong-repeat without the allowance must FAIL:\n" + out)
        # an ERRORED prime is a failure, never a silent skip of the golden comparison (review CHANGES at dd68447d)
        STATE["mode"] = "prime-fail"; STATE["seen"] = {}
        rc, out = kat(url, "run", "--prime")
        if rc != 1 or "prime: HTTP 500" not in out:
            bad.append("an errored prime must FAIL and name the error:\n" + out)
        STATE["mode"] = "prime-fail"; STATE["seen"] = {}
        rc, out = kat(url, "check", "--golden", gold, "--prime")
        if rc != 1 or "prime: HTTP 500" not in out:
            bad.append("check with an errored prime must FAIL on the prime:\n" + out)
        STATE["mode"] = "good"
        rc, out = kat(url, "run", "--prime")
        if rc != 0 or any(l.startswith("known ") for l in out.splitlines()):
            bad.append("--prime on a deterministic server must stay quiet (no known line):\n" + out)
        # 12-15 AST: for the NAMED case the GOLDEN is compared against the FRESH (prime) answer -- the golden was
        # recorded from a fresh server, and a repeat answering differently is the HRX bug, not a new golden.
        g3 = os.path.join(d, "g3.json")
        STATE["mode"] = "prime-diff"; STATE["seen"] = {}
        rc, out = kat(url, "run", "--prime", "--known-fresh-nondet", KNOWN_CASES, "--out", g3)
        if rc != 0:
            bad.append("prime-diff: recording the golden with --prime must succeed:\n" + out)
        STATE["mode"] = "prime-diff"; STATE["seen"] = {}
        rc, out = kat(url, "check", "--golden", g3, "--prime", "--known-fresh-nondet", KNOWN_CASES)
        if rc != 0 or "diverges from golden" in out or not any(l.startswith("known ") for l in out.splitlines()):
            bad.append("the golden compares against the FRESH answer (no drift), the mismatch is `known`:\n" + out)
        # and for a case NOT in the list the golden is compared against the REPEAT answer (base): check the same
        # golden with the allowance naming a different case and the needle-family case (which prime-diff changes)
        # must FAIL on drift
        STATE["mode"] = "prime-diff"; STATE["seen"] = {}
        rc, out = kat(url, "check", "--golden", g3, "--prime", "--known-fresh-nondet", "capital")
        if rc != 1 or "diverges from golden" not in out:
            bad.append("outside the allowance the golden-vs-repeat drift FAIL is kept:\n" + out)
        STATE["mode"] = "drift"
        rc, out = kat(url, "check", "--golden", gold)
        if rc != 1 or "diverges from golden" not in out:
            bad.append("text that leaves the golden early must FAIL:\n" + out)
        STATE["mode"] = "golden-missed"
        gold2 = os.path.join(d, "g2.json")
        kat(url, "run", "--out", gold2)
        rc, out = kat(url, "check", "--golden", gold2)
        if rc != 0 or "so did the golden" not in out:
            bad.append("a case the golden also missed must not FAIL on the expected answer:\n" + out)

        # KLD verdicts. `_tested_pin` is what hw_gate_manifest reads as the tested tree, so a fixture that names it
        # as its own base has a PLACEABLE provenance and these arms stay about the limits (engine#2643).
        _root = os.path.dirname(os.path.dirname(os.path.abspath(MAN)))
        _tested_pin = subprocess.run(["git", "-C", _root, "ls-tree", "HEAD", "third_party/llama.cpp"],
                                     capture_output=True, text=True).stdout.split()[2]
        man = os.path.join(d, "manifest.json")
        with open(man, "w") as f:
            # engine#2643: the base's provenance is part of the verdict now -- a manifest whose base cannot be
            # placed is INCOMPLETE (2), not a PASS. These arms are about the LIMITS, so the fixture names the
            # tested pin as its base: provenance is then "same commit" and cannot decide the outcome.
            json.dump({"kld": {"m": {"recorded_at": {"llama.cpp": _tested_pin},
                                     "limits": {"max_mean_kld": 0.01, "max_kld_p99": 0.2,
                                                "min_same_top_p": 95.0}}}}, f)
        for mean, p99, top, want in ((0.0, 0.0, 100.0, 0), (0.002, 0.05, 99.1, 0), (0.08, 0.9, 91.0, 1)):
            log = os.path.join(d, "ppl.log")
            with open(log, "w") as f:
                f.write(f"Mean    KLD: {mean:10.6f} ±   0.000010\nMaximum KLD:   1.0\n99.0%   KLD: {p99:10.6f}\n"
                        f"Same top p: {top:6.3f} ± 0.100 %\n")
            rc = subprocess.run([sys.executable, MAN, "judge", man, "m", log], capture_output=True).returncode
            if rc != want:
                bad.append(f"judge mean={mean} p99={p99} top={top}: rc {rc}, want {want}")
        with open(os.path.join(d, "ppl.log"), "w") as f:
            f.write("main: llama_decode() failed\n")
        if subprocess.run([sys.executable, MAN, "judge", man, "m", os.path.join(d, "ppl.log")],
                          capture_output=True).returncode != 1:
            bad.append("a log without KLD statistics must fail")

        # placement verdicts (engine #390's report; the gate fails on any node off HRX)
        clean = "placement_observer: placement: 512 nodes, 0 off HRX (none), 1 graph splits\n"
        off = "placement_observer: placement: 354 nodes, 20 off HRX (MUL_MAT x 20), 5 graph splits\n"
        abort = ('ggml-hrx.cpp:444: placement_observer: GGML_HRX_STRICT=1: "attn_out-0" is MUL_MAT f32 '
                 'ne=[1024,7,1,1] and is not placed on HRX; 1 of 512 nodes off HRX (MUL_MAT x 1), 3 splits\n')
        # engine#2450: the engine classifies an off-HRX node as by-design (mapped weight, unaligned matmul) or
        # unexplained, and only the second is a misplacement -- measured on main at 989/3897/6570 nodes, always
        # the same two token-embedding GET_ROWS. The row must stop calling a documented default a failure, and
        # must keep calling a real misplacement one; both directions are pinned below.
        byd = "placement_observer: placement: 989 nodes, 2 off HRX (GET_ROWS x 2), 2 by design, 0 unexplained, 2 graph splits\n"
        unex = "placement_observer: placement: 989 nodes, 2 off HRX (GET_ROWS x 2), 1 by design, 1 unexplained, 2 graph splits\n"
        for name, text, want, says in (("clean", clean * 3, 0, "all on HRX in 3 graphs"),
                                       ("worst graph", clean + off + clean, 1, "20 of 354 nodes off HRX"),
                                       ("no report", "srv  load_model: loaded\n", 1, "no placement report"),
                                       ("strict abort", clean + abort, 1, "attn_out-0"),
                                       ("by design only", clean + byd, 0, "BY DESIGN and none unexplained"),
                                       ("one unexplained", clean + unex, 1, "1 unexplained")):
            log = os.path.join(d, "server.log")
            with open(log, "w") as f:
                f.write(text)
            p = subprocess.run([sys.executable, MAN, "placement", log], capture_output=True, text=True)
            if p.returncode != want or says not in p.stdout:
                bad.append(f"placement {name}: rc {p.returncode}, want {want}; said {p.stdout.strip()!r}")

        # manifest set / verify
        base, model, text = (os.path.join(d, n) for n in ("b.kld", "m.gguf", "t.txt"))
        for p, c in ((base, b"base"), (model, b"GGUF" * 100), (text, b"text")):
            with open(p, "wb") as f:
                f.write(c)
        man2 = os.path.join(d, "m2.json")
        subprocess.run([sys.executable, MAN, "set", man2, "m", base, model, text], check=True)
        if subprocess.run([sys.executable, MAN, "verify", man2, "m", base, model, text], capture_output=True).returncode != 0:
            bad.append("verify must accept what set recorded")
        with open(base, "ab") as f:
            f.write(b"x")
        if subprocess.run([sys.executable, MAN, "verify", man2, "m", base, model, text], capture_output=True).returncode != 1:
            bad.append("verify must refuse a changed base")

        # recorded_at: a pin that cannot be read is null AND named on stderr with the exception type (#2362).
        # Nothing consumes recorded_at, so this arm is the only thing that would notice "unknown" coming back,
        # or a None with the message dropped. Two unresolvable refs, each in a repo of its own (a bare temp dir
        # could sit inside some other checkout and read that checkout's pins):
        #   no commit at all -> `git ls-tree HEAD` fails  -> CalledProcessError
        #   a commit without the submodule rows -> no line -> IndexError
        git_env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                       GIT_COMMITTER_EMAIL="t@t")
        empty, norows = os.path.join(d, "pin-empty"), os.path.join(d, "pin-norows")
        for repo in (empty, norows):
            subprocess.run(["git", "init", "-q", repo], check=True, env=git_env)
        subprocess.run(["git", "-C", norows, "commit", "-q", "--allow-empty", "-m", "x"], check=True, env=git_env)
        read_pins = ("import json, sys; sys.path.insert(0, sys.argv[1]); import hw_gate_manifest as h; "
                     "print(json.dumps(h.pins(sys.argv[2])))")
        for repo, exc in ((empty, "CalledProcessError"), (norows, "IndexError")):
            p = subprocess.run([sys.executable, "-c", read_pins, os.path.join(ROOT, "tools"), repo],
                               capture_output=True, text=True)
            name = os.path.basename(repo)
            try:
                got = json.loads(p.stdout)
            except ValueError:
                bad.append(f"pins {name}: rc {p.returncode}, no JSON on stdout: {p.stdout!r} {p.stderr!r}")
                continue
            for sub in ("llama.cpp", "hrx-system"):
                if sub not in got or got[sub] is not None:
                    bad.append(f"pins {name}: {sub} must be null when unreadable, got {got.get(sub, '<missing>')!r}")
                said = [l for l in p.stderr.splitlines() if "third_party/" + sub in l]
                if not said or exc not in said[0]:
                    bad.append(f"pins {name}: stderr must name third_party/{sub} and {exc}; said {p.stderr.strip()!r}")
        # provenance (engine#2643): the verdict line names the golden's llama.cpp commit and the tested one, with their
        # relation. Each outcome is pinned on a repo of its own making, the shallow one included: a clone holding two
        # commits without the history between them answers "no common ancestor" for commits that DO share one, which is
        # how #2643 first read an ancestor as a disjoint history; that case must say "cannot place", never a relation.
        prov_repo = os.path.join(d, "prov")
        subprocess.run(["git", "init", "-q", "-b", "main", prov_repo], check=True, env=git_env)
        sha = {}
        for c in ("A", "B", "C"):
            subprocess.run(["git", "-C", prov_repo, "commit", "-q", "--allow-empty", "-m", c], check=True, env=git_env)
            sha[c] = subprocess.run(["git", "-C", prov_repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                                    check=True).stdout.strip()
        subprocess.run(["git", "-C", prov_repo, "checkout", "-q", "-b", "side", sha["B"]], check=True, env=git_env)
        subprocess.run(["git", "-C", prov_repo, "commit", "-q", "--allow-empty", "-m", "E"], check=True, env=git_env)
        sha["E"] = subprocess.run(["git", "-C", prov_repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        subprocess.run(["git", "-C", prov_repo, "checkout", "-q", "--orphan", "other"], check=True, env=git_env)
        subprocess.run(["git", "-C", prov_repo, "commit", "-q", "--allow-empty", "-m", "D"], check=True, env=git_env)
        sha["D"] = subprocess.run(["git", "-C", prov_repo, "rev-parse", "HEAD"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        shallow = os.path.join(d, "prov-shallow")
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", "main", "file://" + prov_repo, shallow],
                       check=True, env=git_env)
        subprocess.run(["git", "-C", shallow, "fetch", "-q", "--depth", "1", "origin", sha["A"]], check=True, env=git_env)
        sys.path.insert(0, os.path.join(ROOT, "tools"))
        import hw_gate_manifest as hgm
        cases = (("same", sha["C"], sha["C"], prov_repo, "same commit"),
                 ("behind", sha["A"], sha["C"], prov_repo, "golden is 2 commits behind the tested tree"),
                 ("ahead", sha["C"], sha["A"], prov_repo, "golden is 2 commits AHEAD of the tested tree"),
                 ("diverged", sha["E"], sha["C"], prov_repo, f"diverged at {sha['B'][:12]} (golden +1, tested +1)"),
                 ("disjoint", sha["D"], sha["C"], prov_repo,
                  "cannot place (no common ancestor in this repository: two root histories; shallow=false)"),
                 ("shallow", sha["A"], sha["C"], shallow,
                  "cannot place (the history between them is not in this clone; shallow=true"),
                 ("absent", "0" * 40, sha["C"], prov_repo, "is not in"),
                 ("null golden", None, sha["C"], prov_repo, "cannot place (a null pin)"),
                 ("null tested", sha["C"], None, prov_repo, "cannot place (a null pin)"))
        for name, rec, tst, repo, says in cases:
            got = hgm.provenance(rec, tst, repo)
            if says not in got or not got.startswith(f"golden llama.cpp {(rec or 'null')[:12]}, tested {(tst or 'null')[:12]}"):
                bad.append(f"provenance {name}: said {got!r}, want {says!r}")
        # and it reaches the verdict line the gate prints, on a pass as well as on a fail
        for top, want in ((100.0, 0), (91.0, 1)):
            with open(os.path.join(d, "ppl.log"), "w") as f:
                f.write(f"Mean    KLD:   0.000000 ±   0.000010\n99.0%   KLD:   0.000000\nSame top p: {top:6.3f} ± 0.1 %\n")
            p = subprocess.run([sys.executable, MAN, "judge", man, "m", os.path.join(d, "ppl.log")],
                               capture_output=True, text=True)
            if p.returncode != want or "[golden llama.cpp " not in p.stdout or len(p.stdout.strip().splitlines()) != 1:
                bad.append(f"judge top={top}: rc {p.returncode} (want {want}), one line naming the golden's commit; "
                           f"said {p.stdout.strip()!r}")
    srv.shutdown()
    for b in bad:
        print("FAIL:", b)
    # engine#2713: "cannot place" is two different facts. A shallow clone lacks the commit because the RUNNER is too
    # shallow; a full clone lacks it because the commit is gone upstream. A reader who cannot tell them apart retries the
    # wrong thing, so the verdict line must name which. Fixture: a two-commit origin and a --depth 1 clone of it, which is
    # the shape the gate's own `submodule update --depth 1` produces. Both directions are asserted: the shallow clone says
    # "absent input", the full clone keeps the plain sentence.
    with tempfile.TemporaryDirectory() as td:
        org = os.path.join(td, "origin")
        def sh(*a, cwd=None):
            return subprocess.run(a, cwd=cwd, capture_output=True, text=True)
        sh("git", "init", "-q", org)
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
        for msg in ("one", "two"):
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", msg],
                           cwd=org, capture_output=True, env=env)
        shal = os.path.join(td, "shallow")
        sh("git", "clone", "-q", "--depth", "1", "file://" + org, shal)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
        from hw_gate_manifest import provenance
        shallow_line = provenance("4a58da9b087d", "deadbeef1234", shal)
        full_line = provenance("4a58da9b087d", "deadbeef1234", org)
        if "SHALLOW clone" not in shallow_line or "absent input" not in shallow_line:
            print("  arm engine#2713 shallow-absence: FAIL (a --depth 1 clone must say the input is absent, not that the row is wrong)")
            print("   ", shallow_line)
            bad = True
        elif "SHALLOW" in full_line:
            print("  arm engine#2713 shallow-absence: FAIL (a full clone must not be described as shallow)")
            print("   ", full_line)
            bad = True
        else:
            print("  arm engine#2713 shallow-absence: ok (shallow names the absent input; full clone keeps the plain line)")

    print("hw_gate_test:", "FAIL" if bad else "PASS")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
