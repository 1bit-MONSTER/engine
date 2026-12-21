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
"""tools/bench.py: A/B-measure `1bit serve` configurations the way the engine's numbers are
measured (docs/bench.md).

The first --config is the baseline. Every config gets its own fresh `1bit serve`, the configs
run interleaved round by round (A B A B ...), so drift on a shared box hits all of them alike,
and each result is reported against the baseline measured in the same run. The tool, not the
person reading the numbers, runs every measurement: prompt speed on one long prompt, decode
speed on three chat prompts (code, prose, short), greedy, as `serve` reports them.

  tools/bench.py -m Qwen3.8-27B-UD-Q4_K_XL.gguf \\
      --config base= --config dflash='--dflash Qwen3.8-27B-DFlash2-q8_0.gguf' \\
      --lock ~/.cache/lax-decode/box.lock --json out.json
"""
import argparse
import os, contextlib, fcntl, json, os, pathlib, shlex, signal, socket, statistics, subprocess, sys, threading, time
import urllib.error, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DECODE_PROMPTS = {
    "code": "Write a Python function that parses an ISO-8601 timestamp without using datetime, with tests.",
    "prose": "Explain how a B-tree insert works, step by step.",
    "short": "Translate to French: The quick brown fox jumps over the lazy dog, and then it goes home to sleep.",
}


def default_prompt_text(chars):
    # the engine's own docs, a fixed text anyone with the repo has (about 1,800 tokens at 8,000 chars)
    text = "".join(p.read_text() for p in sorted((ROOT / "docs").glob("*.md")))
    return text[:chars]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _chat_body(content, max_tokens, stream=False):
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": max_tokens,
            "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    if stream:
        body["stream"] = True
    return body


def _open_chat(port, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"content-type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def client_timings(port, content, max_tokens, timeout, want):
    """Rates timed by this client, for a route that reports no `timings` (the in-process GGUF route of
    `1bit serve` since engine#4392; engine#3847: rows must be measured in-process, not via --llama-child).

    prompt: one non-streaming request with max_tokens 1; usage.prompt_tokens / wall time. It includes one
    decode step and the HTTP hop, so it reads slightly below the server's own prompt rate.
    decode: one streaming request; (content chunks - 1) / (last chunk - first chunk). Prefill and the
    first token are outside that interval, as in llama-server's predicted_per_second.
    """
    if want == "prompt":
        t0 = time.perf_counter()
        with _open_chat(port, _chat_body(content, 1), timeout) as r:
            reply = json.load(r)
        wall = time.perf_counter() - t0
        n = (reply.get("usage") or {}).get("prompt_tokens")
        if not n or wall <= 0:
            raise RuntimeError("client timing: the reply carries no usage.prompt_tokens")
        return {"prompt_per_second": n / wall}
    first = last = None
    chunks = 0
    with _open_chat(port, _chat_body(content, max_tokens, stream=True), timeout) as r:
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            delta = (json.loads(data).get("choices") or [{}])[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.perf_counter()
                first = now if first is None else first
                last = now
                chunks += 1
    if chunks < 2 or last <= first:
        raise RuntimeError(f"client timing: {chunks} streamed chunk(s), too few to time decode")
    return {"predicted_per_second": (chunks - 1) / (last - first)}


def ask(port, content, max_tokens, timeout, want="prompt", source=None):
    """The rates for one request. `source` (a dict, one per serve) remembers which side times them:
    "server" (llama-server's `timings`) or "client" (client_timings, for a route that has none)."""
    source = {} if source is None else source
    if source.get("timing") != "client":
        with _open_chat(port, _chat_body(content, max_tokens), timeout) as r:
            reply = json.load(r)
        if "timings" in reply:
            source["timing"] = "server"
            return reply["timings"]
        if source.get("timing") == "server":
            raise RuntimeError("the backend stopped reporting timings mid-run")
        source["timing"] = "client"
    return client_timings(port, content, max_tokens, timeout, want)


def health_served_through(body):
    """The `served_through` object from a /health body, or None for a native load (engine#3849 / #4695).

    `1bit serve` answers {"status": "ok"} natively and adds `served_through` only when Lemonade's backend answers
    instead. A row measured on such a serve is a fallback row, not a native one, so the bench JSON carries the
    object (null when the /health body has none) and a reader cannot take it for native.
    """
    try:
        d = json.loads(body or b"{}")
    except (TypeError, ValueError):
        return None
    st = d.get("served_through") if isinstance(d, dict) else None
    return st if isinstance(st, dict) else None


def record_served_through(results, seen, name, served_through):
    """Record one round's `/health` served_through for a config, refusing a change between rounds (engine#3849).

    `None` is both "native load" and the initial value, so `seen` (the configs that have had a round) is what
    tells a first round from a later one: round 1 native then round 2 served through must raise just like the
    reverse, or the last round silently decides whether the row reads as native.
    """
    if name in seen and served_through != results[name]["served_through"]:
        raise RuntimeError(f"{name}: served_through changed between rounds: "
                           f"{results[name]['served_through']!r} then {served_through!r}")
    seen.add(name)
    results[name]["served_through"] = served_through


@contextlib.contextmanager
def serve(args, name, cfg_args, log_dir):
    port = free_port()
    cmd = [args.onebit, "serve", "-m", args.model, "--port", str(port)] + cfg_args
    log = open(log_dir / f"{name}.log", "ab")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    served_through = None
    try:
        deadline = time.time() + args.load_timeout
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"{name}: `1bit serve` exited ({proc.returncode}); see {log_dir / (name + '.log')}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    if r.status == 200:
                        served_through = health_served_through(r.read())
                        break
            except (urllib.error.URLError, OSError):
                pass
            if time.time() > deadline:
                raise RuntimeError(f"{name}: not healthy after {args.load_timeout} s")
            time.sleep(1)
        yield port, served_through
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        log.close()


def measure(port, args, prompt):
    src = {}
    ask(port, "hi", 4, args.request_timeout, "decode", src)  # warm-up; also finds who times the rates
    pp = [ask(port, prompt, 8, args.request_timeout, "prompt", src)["prompt_per_second"]
          for _ in range(args.prompt_reps)]
    tg = {k: [ask(port, p, args.decode_tokens, args.request_timeout, "decode", src)["predicted_per_second"]
              for _ in range(args.decode_reps)] for k, p in DECODE_PROMPTS.items()}
    return {"prompt": pp, **tg, "timing": [src["timing"]]}


def box_witness():
    """Who else held a compute queue, and the clock/temperature, as they are right now (engine#4109).

    A tok/s row is only comparable to another taken on the same box in the same machine state. Two runs of
    the same binary, model and flags 25 minutes apart produced counters equal to two decimals and wall
    times 2.2x apart, because engine CI was sweeping the same iGPU (engine#4109). The row therefore
    carries the evidence of what else was on the queue, not a claim that it was quiet.
    """
    try:
        dh = _device_holders()

        held = dh.holders()
        # ancestors of this process are our own bench (the serve child is ours too), so they are not
        # "someone else on the box"
        foreign = dh.foreign_holders(held, dh.ancestry, os.getpid(), lambda p: dh.cgroup_of(p))
        sclk, temp = dh.read_clock()
        # A compute queue (/dev/kfd, /dev/accel*) is what a decode step waits on; a bare render node is the
        # desktop compositing itself, which every GUI process holds (10 of them on this box) and which must not
        # make every measurement on a desktop warn "shared" (engine#4109 review, 2026-12-10).
        out = {"foreign": [], "render_only": [], "sclk_mhz": sclk, "temp_c": temp}
        for p, c, d in foreign:
            k = "foreign" if any(dh.COMPUTE.match(x) for x in d) else "render_only"
            out[k].append({"pid": p, "cmd": c, "devs": d})
        return out
    except Exception as e:  # noqa: BLE001 - a witness that dies must not fail the measurement
        return {"error": f"{type(e).__name__}: {e}"}


_device_holders_module = None


def _device_holders():
    """`tools/device_holders.py`, imported once: the witness samples every few seconds and each import inserted the
    tools directory on `sys.path` again (cl-review's caveat 2 -- a few hundred duplicate entries over a long round)."""
    global _device_holders_module
    if _device_holders_module is None:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import device_holders as dh

        _device_holders_module = dh
    return _device_holders_module


def _sample_foreign():
    """Foreign holders of a GPU node right now, classified for the record (a compute node or a render node)."""
    dh = _device_holders()
    held = dh.holders()
    foreign = dh.foreign_holders(held, dh.ancestry, os.getpid(), lambda p: dh.cgroup_of(p))
    return [{"pid": p, "cmd": c, "devs": d, "compute": any(dh.COMPUTE.match(x) for x in d)}
            for p, c, d in foreign]


class RoundWitness:
    """Sample the box for the whole round, not only at its two ends (fleet BACKLOG 12-11).

    A before/after pair says only "the box was shared at the boundaries". A CI job that sweeps the same iGPU for
    90 s inside a 3-minute round is invisible to it — and that is exactly the shape engine#4109 measured: the
    counters matched and the wall times differed 2.2x. The sampler the window witness already uses runs here, on a
    thread, for the duration of the round; the first sighting of a pid wins, so a long run of samples stays small.

    A sampler that dies is recorded (`samples_error`) and never fails a measurement that has already been paid for.
    The two boundary samples run synchronously on the caller's thread, so they are the one unbounded part; their cost is
    recorded (`sample_ms`, `max_sample_ms`) instead of silently inflating the wall time this feature exists to explain
    (cl-review's caveat 1).
    """

    def __init__(self, interval=5.0, sampler=None):
        self.interval = max(float(interval), 0.05)
        self.sampler = sampler or _sample_foreign
        self.seen = {}            # pid -> holder, first sighting wins
        self.samples = 0
        self.sample_ms = 0.0      # the last sample's cost, and the worst one: a slow box must not look like a slow config
        self.max_sample_ms = 0.0
        self.error = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None

    def _sample(self):
        t0 = time.monotonic()
        try:
            holders = self.sampler()
        except Exception as e:  # noqa: BLE001 - a witness that dies must not fail the measurement
            self.error = f"{type(e).__name__}: {e}"
            return
        ms = (time.monotonic() - t0) * 1000.0
        with self._lock:
            self.samples += 1
            self.sample_ms = ms
            self.max_sample_ms = max(self.max_sample_ms, ms)
            for h in holders:
                self.seen.setdefault(h["pid"], h)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval + 5)
        self._sample()            # the round's last instant is part of its cover
        return False

    def record(self):
        with self._lock:
            during = list(self.seen.values())
        return {"during": during, "samples": self.samples, "samples_error": self.error,
                "sample_ms": round(self.sample_ms, 1), "max_sample_ms": round(self.max_sample_ms, 1)}


def box_shared_of(results, configs, strict_render=False):
    """{config: {pid: holder}} — who else held the device at a round boundary, from every round's witness.

    A witness that failed carries `{"error": ...}` and no holder keys; that must degrade to "nothing seen",
    not raise at the end of a run that has already paid for every round. Render-only holders are counted only
    when `--strict-render` asked for them, so the printed warning and the `--json` record cannot disagree
    (engine#4109 review).
    """
    shared = {}
    for name, _ in configs:
        for w in results.get(name, {}).get("witness", []):
            for side in ("before", "after"):
                wit = w.get(side) or {}
                for h in wit.get("foreign", []) + (wit.get("render_only", []) if strict_render else []):
                    shared.setdefault(name, {}).setdefault(h["pid"], h)
            # the same rule for the round's continuous cover: a compute holder always counts, a render-only one
            # only when --strict-render asked for it
            for h in w.get("during") or []:
                if strict_render or h.get("compute"):
                    shared.setdefault(name, {}).setdefault(h["pid"], h)
    return shared


def provenance(binary=None, repo=None):
    """Which build produced these numbers (engine#2858).

    A bench table quoting tok/s is comparable to another only if both name the build they came from. The shipped CI artifact
    this issue is about records its build HOST and nothing else -- no git revision in its CMakeCache, no 40-hex commit in the
    binary -- so a 5x discrepancy could not be attributed to anything. The rule here is the one `recorded_at` learned: an
    unavailable value is written as the explicit string "unknown", never as an empty field a reader would take for a value.

    The build tree's own stamp is the authority for the lowering: `tools/ci/bench_stamp.py` reads it out of the code objects
    the build emitted, so this stanza carries that field through instead of keeping a second, permanently-unknown notion of
    it. A tree with no stamp keeps "unknown" -- it is a source tree or a hand-built directory, and saying so is the point.

    **Until that writer exists, the stamp half cannot fire.** engine#2882 is the PR that adds
    `bench_stamp.py write`; on this tree the only mentions of `bench-stamp.txt` are this reader, a doc, and a test that
    fabricates the file, so `loom_or_iree_rev` still reads "unknown" for every real bench run -- with a better reason
    than before ("no stamp in this tree") but the same value. `llama_cpp_rev` is the field a lane can rely on *today*:
    the fork pin straight out of the engine tree's gitlink, which is the lowering HOST the binary was built against and
    needs no submodule on disk (`git ls-tree HEAD third_party/llama.cpp` works in a bare checkout, unlike `rev-parse`
    inside the submodule). So the stanza answers "which fork" always, and "which compiler emitted the code objects"
    once a stamp is written.
    """
    import hashlib
    out = {"binary": binary or "unknown", "binary_sha256": "unknown", "engine_rev": "unknown",
           "engine_dirty": "unknown", "loom_or_iree_rev": "unknown", "llama_cpp_rev": "unknown",
           "stamp_tree": "unknown", "stamp_built_at": "unknown", "stamp_matches_checkout": "unknown"}
    if binary:
        try:
            out["binary_sha256"] = hashlib.sha256(pathlib.Path(binary).read_bytes()).hexdigest()
        except OSError:
            pass
    root = repo or str(pathlib.Path(__file__).resolve().parent.parent)
    def git(*a):
        import subprocess
        try:
            r = subprocess.run(["git", "-C", root] + list(a), capture_output=True, text=True, timeout=10)
            return r.stdout.strip() if r.returncode == 0 else ""
        except Exception:
            return ""
    if git("rev-parse", "--git-dir"):
        out["engine_rev"] = git("rev-parse", "HEAD") or "unknown"
        out["engine_dirty"] = "yes" if git("status", "--porcelain") else "no"
        # the fork pin as the engine records it: the gitlink is the lowering host, and it is readable with the
        # submodule absent -- `rev-parse` inside third_party/llama.cpp needs the tree, this does not
        pin = git("ls-tree", "HEAD", "third_party/llama.cpp").split()
        if len(pin) >= 3 and len(pin[2]) == 40:
            out["llama_cpp_rev"] = pin[2]

    # The stamp sits at the build tree's root; the binary it describes is inside that tree.
    tree = None
    if binary:
        tree = pathlib.Path(binary).resolve().parent
        if not (tree / "bench-stamp.txt").is_file():
            tree = tree.parent if (tree.parent / "bench-stamp.txt").is_file() else None
    else:
        env = os.environ.get("HRX_BUILD")
        if env and (pathlib.Path(env) / "bench-stamp.txt").is_file():
            tree = pathlib.Path(env)
    if tree is not None:
        # The stamp is a `key=value` file, so this reads it directly rather than importing the tool that writes
        # it: the writer (tools/ci/bench_stamp.py) lands with engine#2882 and a reader that only works after it
        # merges would be dead code today, and the format is three lines, not an API.
        try:
            stamp = {}
            for line in (tree / "bench-stamp.txt").read_text(errors="replace").splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.split("=", 1)
                    stamp[k.strip()] = v.strip()
        except OSError:
            stamp = {}
        out["stamp_tree"] = str(tree)
        if stamp:
            out["loom_or_iree_rev"] = stamp.get("loom", "unknown")
            out["stamp_built_at"] = stamp.get("built_at", "unknown")
            mine, theirs = out["engine_rev"], stamp.get("engine", "")
            if mine != "unknown" and theirs and theirs != "unknown":
                out["stamp_matches_checkout"] = "yes" if mine.startswith(theirs) or theirs.startswith(mine) else "no"
    return out


def main():
    if "--self-test" in sys.argv[1:]:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", required=True, help="the model every config serves")
    ap.add_argument("--config", action="append", required=True, metavar="NAME=ARGS",
                    help="a configuration: its name and its extra `1bit serve` arguments; the first is the baseline")
    ap.add_argument("--onebit", default=str(ROOT / "build" / "1bit"), help="the 1bit binary (default: build/1bit)")
    ap.add_argument("--rounds", type=int, default=1, help="interleaved rounds; each round restarts every config")
    ap.add_argument("--prompt-reps", type=int, default=5)
    ap.add_argument("--decode-reps", type=int, default=3)
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--prompt-file", help="the long prompt (default: the first --prompt-chars of docs/*.md)")
    ap.add_argument("--prompt-chars", type=int, default=8000)
    ap.add_argument("--lock", help="hold this flock for the whole run (a box other jobs share)")
    ap.add_argument("--strict-render", action="store_true",
                    help="also count a graphics-only holder (/dev/dri/renderD*) as a shared box")
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--request-timeout", type=int, default=900)
    ap.add_argument("--log-dir", default="bench-logs")
    ap.add_argument("--witness-interval", type=float, default=5.0,
                    help="seconds between box samples inside a round; the JSON records the pids seen in "
                         "`witness[].during`, not only the two boundary witnesses")
    ap.add_argument("--json", help="write every measurement here")
    args = ap.parse_args()

    configs = []
    for c in args.config:
        name, sep, rest = c.partition("=")
        if not sep or not name:
            ap.error(f"--config {c!r}: expected NAME=ARGS")
        if name in (n for n, _ in configs):
            ap.error(f"--config {name} given twice")
        configs.append((name, shlex.split(rest)))
    prompt = pathlib.Path(args.prompt_file).read_text() if args.prompt_file else default_prompt_text(args.prompt_chars)
    log_dir = pathlib.Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    lock = None
    if args.lock:
        lock = open(os.path.expanduser(args.lock), "a")
        print(f"waiting for {args.lock} ...", file=sys.stderr)
        fcntl.flock(lock, fcntl.LOCK_EX)

    results = {name: {"prompt": [], "witness": [], "timing": [], "served_through": None,
                      **{k: [] for k in DECODE_PROMPTS}}
               for name, _ in configs}
    served_seen = set()
    for rnd in range(args.rounds):
        for name, cfg_args in configs:
            print(f"round {rnd + 1}/{args.rounds}: {name} {shlex.join(cfg_args)}", file=sys.stderr)
            before = box_witness()
            # the witness covers the ROUND, not its ends (fleet BACKLOG 12-11): a sweep that starts and finishes
            # inside one round is invisible to a boundary pair, which is the shape engine#4109 measured. The sampler
            # runs on its own thread, so it costs the measurement nothing but a /proc scan every interval.
            watcher = RoundWitness(args.witness_interval)
            with watcher:
                with serve(args, name, cfg_args, log_dir) as (port, served_through):
                    record_served_through(results, served_seen, name, served_through)
                    for k, v in measure(port, args, prompt).items():
                        results[name][k] += v
            results[name]["witness"].append({"round": rnd + 1, "before": before, "after": box_witness(),
                                             **watcher.record()})

    base = configs[0][0]
    cols = ["prompt"] + list(DECODE_PROMPTS)
    print(f"\n{args.model}: best / median over {args.rounds} round(s), tok/s, "
          f"change against {base} (the first config) on the median\n")
    print("| config | " + " | ".join(("prompt" if c == "prompt" else f"decode {c}") for c in cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for name, _ in configs:
        cells = []
        for c in cols:
            v = results[name][c]
            med, bmed = statistics.median(v), statistics.median(results[base][c])
            delta = "" if name == base else f" ({(med / bmed - 1) * 100:+.1f}%)"
            cells.append(f"{max(v):.1f} / {med:.1f}{delta}")
        print(f"| {name} | " + " | ".join(cells) + " |")
    through = {n: results[n]["served_through"] for n, _ in configs if results[n].get("served_through")}
    if through:
        print("\n**served through Lemonade, not native** - the row is labelled `served_through` in the JSON and "
              "must not be read as a native measurement:", file=sys.stderr)
        for name, st in through.items():
            print(f"  {name}: {st.get('recipe', '?')}/{st.get('backend', '?')}/{st.get('version', '?')}",
                  file=sys.stderr)
    client = [n for n, _ in configs if "client" in results[n]["timing"]]
    if client:
        print(f"\ntimed by this client (the route reports no `timings`): {', '.join(client)}; prompt rates include "
              "one decode step and the HTTP hop, so they read slightly low against server-timed rows")
    shared = box_shared_of(results, configs, args.strict_render)
    if shared:
        print("\n**the box was shared while these rows ran** — a foreign compute holder was seen while the round "
              "ran (not only at its boundaries); the row is evidence of a shared box, not of the config:", file=sys.stderr)
        for name, holders in shared.items():
            for pid, h in holders.items():
                print(f"  {name}: pid {pid} on {', '.join(h['devs'])}: {h['cmd'][:90]}", file=sys.stderr)
        print(f"  (sampled every --witness-interval s; the same set is `witness[].during` in --json)", file=sys.stderr)
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps({
            "model": args.model, "configs": {n: shlex.join(a) for n, a in configs}, "baseline": base,
            "rounds": args.rounds, "prompt_chars": len(prompt), "results": results,
            "witness_interval_s": args.witness_interval,
            # the same holders the stderr warning listed: deduped by pid, and render-only included only
            # when --strict-render asked for it, so the JSON and the console cannot disagree
            "box_shared": {n: list(shared.get(n, {}).values()) for n, _ in configs},
            "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "provenance": provenance(args.onebit)},
            indent=1))
        # args.onebit, not the first token of the first --config: that token is an option ("--device") in every
        # framework convention this file accepts, so the stanza hashed the string "--device" and could never find
        # the build tree's stamp. The binary that was actually measured is the one the JSON must name (engine#2858).
        pv = provenance(args.onebit)
        print(f"provenance: rev {pv['engine_rev']} (dirty {pv['engine_dirty']}), "
              f"binary sha256 {pv['binary_sha256'][:16]}...")
    if lock:
        lock.close()


def self_test():
    """The round witness's arms: what it must catch, and what it must not turn into a warning.

    Hermetic -- the sampler is injected, so no /proc, no GPU and no serve is involved.
    """
    ok = []

    def check(cond, what):
        ok.append(bool(cond))
        if not cond:
            print(f"FAIL: {what}")

    def holder(pid, compute=True):
        return {"pid": pid, "cmd": f"job{pid}", "devs": ["/dev/kfd" if compute else "/dev/dri/renderD128"],
                "compute": compute}

    # 1. a holder that appears only between the boundaries is in the record -- the bug this exists for
    state = {"n": 0}

    def mid_round():
        state["n"] += 1
        return [holder(4242)] if state["n"] == 2 else []

    w = RoundWitness(interval=5, sampler=mid_round)
    with w:
        w._sample()
    during = {h["pid"] for h in w.record()["during"]}
    check(4242 in during, "a holder seen only inside a round is recorded (a boundary pair misses it)")

    # 2. the boundaries themselves are sampled: enter and exit are two samples even with no thread tick
    w = RoundWitness(interval=5, sampler=lambda: [])
    with w:
        pass
    check(w.record()["samples"] >= 2, "the round's first and last instant are both sampled")

    # 3. the same pid seen many times is one entry, and the first sighting wins
    w = RoundWitness(interval=5, sampler=lambda: [holder(7), holder(7)])
    with w:
        w._sample()
    rec = w.record()
    check(len(rec["during"]) == 1 and rec["during"][0]["pid"] == 7, "a pid seen repeatedly is one holder")

    # 4. a dying sampler is recorded, and the round still produces a record
    def boom():
        raise OSError("no /proc")

    w = RoundWitness(interval=5, sampler=boom)
    with w:
        pass
    rec = w.record()
    check(rec["during"] == [] and "no /proc" in (rec["samples_error"] or ""),
          "a sampler that dies is recorded as samples_error and yields no holder")

    # 5. the interval has a floor, so a 0 cannot busy-loop a thread
    check(RoundWitness(interval=0).interval == 0.05, "a zero interval is floored, not a busy loop")

    # 6. a compute holder seen mid-round reaches the warning and the JSON
    results = {"base": {"witness": [{"round": 1, "before": {}, "after": {}, "during": [holder(99)]}]}}
    shared = box_shared_of(results, [("base", [])])
    check(99 in shared.get("base", {}), "a compute holder seen only during the round warns")

    # 7. a render-only holder is not a shared box unless it was asked for
    results = {"base": {"witness": [{"round": 1, "before": {}, "after": {}, "during": [holder(98, False)]}]}}
    check(not box_shared_of(results, [("base", [])]), "a render-only holder during the round is not a warning")
    check(98 in box_shared_of(results, [("base", [])], strict_render=True).get("base", {}),
          "and --strict-render counts it, the same rule as the boundary witness")

    # 8. a boundary holder still counts (the pre-existing record shape is not lost)
    results = {"base": {"witness": [{"round": 1, "before": {"foreign": [holder(5)]}, "after": {}}]}}
    check(5 in box_shared_of(results, [("base", [])]).get("base", {}), "a holder at a boundary still warns")

    # 9. a slow box is visible: the sample's own cost is in the record, and the worst one survives
    w = RoundWitness(interval=5, sampler=lambda: (time.sleep(0.02), [])[1])
    with w:
        pass
    rec = w.record()
    check(rec["max_sample_ms"] >= 20.0, "a slow sampler shows as max_sample_ms: %r" % rec["max_sample_ms"])
    check(rec["sample_ms"] > 0.0, "the last sample's own cost is recorded: %r" % rec["sample_ms"])
    check(RoundWitness(interval=5, sampler=lambda: []).record()["max_sample_ms"] == 0.0,
          "a witness that never sampled reports 0 ms, not a missing key")

    # 10. a serve-through fallback (engine#3849 / #4695) is recorded in the bench JSON; a native /health records null
    check(health_served_through(b'{"status": "ok"}') is None,
          "a native /health body (no served_through) records null")
    st = {"recipe": "llamacpp", "backend": "vulkan", "version": "b123", "native": False}
    got = health_served_through(json.dumps({"status": "ok", "served_through": st}).encode())
    check(got == st, "a served_through object from /health is carried into the bench record")
    check(health_served_through(b"not json") is None, "a non-JSON /health body is not a served_through")
    # 11. native in round 1 then served through in round 2 must raise: None is both "native" and the initial
    # value, so a `prev is not None` guard missed exactly this direction (review at eabcdfda)
    res, seen = {"a": {"served_through": None}}, set()
    record_served_through(res, seen, "a", None)
    record_served_through(res, seen, "a", None)
    check(res["a"]["served_through"] is None, "native in every round stays null without raising")
    try:
        record_served_through(res, seen, "a", st)
        check(False, "native -> served through between rounds must raise")
    except RuntimeError as e:
        check("changed between rounds" in str(e), "native -> served through between rounds raises")
    res2, seen2 = {"a": {"served_through": None}}, set()
    record_served_through(res2, seen2, "a", st)
    try:
        record_served_through(res2, seen2, "a", None)
        check(False, "served through -> native between rounds must raise")
    except RuntimeError as e:
        check("changed between rounds" in str(e), "served through -> native between rounds raises")
    res3, seen3 = {"a": {"served_through": None}}, set()
    record_served_through(res3, seen3, "a", st)
    record_served_through(res3, seen3, "a", st)
    check(res3["a"]["served_through"] == st, "served through in every round is recorded without raising")

    print(f"bench self-test: {sum(ok)}/{len(ok)} passed")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
