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
"""parity_row.py: one measured parity row — THEIR third-party engine against OURS on the same file.

OWNER PRINCIPLE, 2026-12-15 ~10:50 AST (verbatim):
  "A lot of these engines are model specific so if we can use their model cards and not need them and also
   meet parity in performance and quality."

Rule for every model-specific card (ds4, strata, gufo, halogen, thenoise, flm, ...): keep their catalogue model
rows, re-point each row to OUR engine, and drop their engine from our default install once, per row, OURS reaches
PARITY measured on this box against THEIR engine on the same file:

  * speed: prefill + decode tok/s, 3 alternating warm rounds (theirs,ours / ours,theirs / theirs,ours), the measured
    spread of each arm reported; ours >= theirs within the measured spread;
  * quality: same-top-1 >= 95 % vs the NAMED reference, and not below theirs (KLD reported both ways), measured by
    tools/logprob_agree.py against the same prompts for all three routes (the reference, theirs, ours — run one at
    a time and combined from their JSON reports, so an 80 GB model does not need three servers in RAM);
  * peak GTT and RAM while each arm runs (sysfs /proc/meminfo, no device open).

The row descriptor is JSON (scripts/parity-row.sh <row.json> runs it inside ONE box-hold ticket with hrx-keepalive):

  {
    "id": "llamacpp-hrx-b148-qwen2.5-omni",
    "file": "/path/to/model.gguf",
    "ours":      {"name": "1bit (hrx)",   "bin": "build/bin", "start": ["{bin}/1bit", "serve", "-m", "{file}", "--device", "hrx", "--port", "{port}"]},
    "theirs":    {"name": "llamacpp-hrx b148", "bin": "/opt/1bit-llama", "start": ["{bin}/llama-server", "-m", "{file}", "--device", "HRX0", "--port", "{port}"]},
    "reference": {"name": "CPU f32", "start": ["{bin}/1bit", "serve", "-m", "{file}", "--device", "cpu", "--port", "{port}"]},
    "rounds": 3, "decode_tokens": 128, "min_top1": 95.0,
    "quality": {"max_tokens": 16, "repeat": 1},         // optional; these are the defaults
    // an arm with no log-probs over HTTP: "report": "<logprob_agree route report.json>" -- its quality half is
    // loaded from the file (the arm is not started for quality; its speed rounds still run); docs/parity-row.md
    // engine quirks: "ready_regex": "<stdout line>" (ready from the log once the port accepts, e.g. DwarfStar)
    // and "chat_extra": {"think": false} (replaces the default chat_template_kwargs in the speed prompts)
  }

Placeholders in `start`: {bin} (the arm's own bin, or the row's top-level "bin"), {file}, {port}, {dir} (the output
directory), {tag}. A `reference` may also be an already-served {"name": ..., "url": "http://..."}.

Exit: 0 PASS (ours >= theirs within spread AND same-top-1 >= min_top1 AND >= theirs), 1 FAIL, 2 INCOMPLETE
(a quality half that could not be measured is never a PASS).
"""
import argparse
import json
import os
import pathlib
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
LOGPROB_AGREE = ROOT / "tools" / "logprob_agree.py"
KEEPALIVE_SRC = ROOT / "tools" / "hrx-keepalive.c"

# One fixed prompt for the speed probe: long enough that prefill is a real measurement, short enough for a 128-token
# decode to dominate the wall time on a small model.
PARITY_PROMPT = (
    "Read the notes below and then answer the question.\n\n"
    + ("Note: this row measures prefill and decode speed on one fixed prompt, three alternating warm rounds, greedy, "
       "on the same file for both engines, with the peak device and host memory recorded while each arm runs. ") * 10
    + "\nQuestion: in one short sentence, what two speeds does this row report?"
)

TSV_COLS = ["row", "file", "theirs", "ours", "theirs_prefill", "ours_prefill", "theirs_decode", "ours_decode",
            "decode_band", "prefill_band", "theirs_top1", "ours_top1", "theirs_kld", "ours_kld", "peak_gtt_mib",
            "peak_ram_mib", "verdict", "why"]
MD_COLS = ["row", "theirs", "ours", "theirs prefill / decode tok/s", "ours prefill / decode tok/s",
           "pass band (prefill / decode)", "same-top-1 theirs / ours vs ref", "KLD theirs / ours",
           "peak GTT / RAM MiB", "verdict"]


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url, timeout=30.0, body=None):
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _port_open(base):
    """Whether a TCP connect to the arm's port succeeds (the socket is accepting, not only a log line printed)."""
    try:
        u = urllib.parse.urlparse(base)
        with socket.create_connection((u.hostname or "127.0.0.1", u.port or 80), timeout=1):
            return True
    except OSError:
        return False


def wait_ready(base, timeout, proc=None, log_path=None, ready_regex=None, log_from=0):
    """(ok, why): a llama-server answers /v1/models once it serves; /health can report 503 'stalled' on an idle one.

    With `proc`, a server that died during load is reported at once (its rc and the log tail) instead of holding the
    whole --load-timeout, which inside a 3600 s box-hold ticket is the difference between one round and the ticket.

    With `ready_regex`, an arm whose stdout says it is listening (DwarfStar `ds4-server: listening on http://...`)
    is ready on that line too -- once the port actually accepts -- without waiting for /v1/models to start
    answering. Only the bytes logged since this start (`log_from`) are searched, so a previous round's line cannot
    make the next round's arm look ready before it is.
    """
    pat = re.compile(ready_regex) if ready_regex else None
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = ""
            if log_path is not None:
                try:
                    lines = log_path.read_text(errors="replace").splitlines()
                    tail = " | log tail: " + " / ".join(lines[-3:]) if lines else ""
                except OSError:
                    pass
            return False, f"process exited rc {proc.returncode} before answering /v1/models{tail}"
        if pat is not None and log_path is not None:
            try:
                if pat.search(log_path.read_text(errors="replace")[log_from:]) and _port_open(base):
                    return True, None
            except OSError:
                pass  # the log may not exist yet in the first milliseconds
        try:
            http_json(base + "/v1/models", timeout=5)
            return True, None
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(0.25)
    return False, (last if last else f"no answer in {timeout} s")


def gtt_used_mib():
    """Peak GTT as the sysfs counters report it (MiB), read from the DRM card that reports VRAM (console-tui rule)."""
    drm = pathlib.Path("/sys/class/drm")
    try:
        cards = sorted(p for p in drm.iterdir() if p.name.startswith("card"))
    except OSError:
        return None
    for card in cards:
        dev = card / "device"
        try:
            total = int((dev / "mem_info_vram_total").read_text().strip())
        except (OSError, ValueError):
            continue
        if total == 0:
            continue
        try:
            used = int((dev / "mem_info_gtt_used").read_text().strip())
        except (OSError, ValueError):
            return None
        return used / (1024 * 1024)
    return None


def ram_used_mib():
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    info[parts[0][:-1]] = int(parts[1])
        return (info["MemTotal"] - info["MemAvailable"]) / 1024.0
    except (OSError, KeyError, ValueError):
        return None


class Peaks:
    """Samples GTT and RAM every 0.25 s while an arm runs; max of each. No device is opened to read sysfs."""
    def __init__(self):
        self.stop = threading.Event()
        self.gtt = None
        self.ram = None
        self.t = None

    def _run(self):
        while not self.stop.wait(0.25):
            g = gtt_used_mib()
            r = ram_used_mib()
            if g is not None:
                self.gtt = g if self.gtt is None else max(self.gtt, g)
            if r is not None:
                self.ram = r if self.ram is None else max(self.ram, r)

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.t.join(timeout=2)


def expand(template, arm, row, out_dir, port, tag):
    binv = arm.get("bin") or row.get("bin") or ""
    vals = {"{bin}": str(binv), "{file}": str(row["file"]), "{port}": str(port), "{dir}": str(out_dir),
            "{tag}": tag, "{root}": str(ROOT)}
    return [re.sub(r"\{bin\}|\{file\}|\{port\}|\{dir\}|\{tag\}|\{root\}", lambda m: vals[m.group(0)], a)
            for a in template]


class Arm:
    """One engine: started per round, measured, stopped (own session/pgid, killed on the way out)."""
    def __init__(self, label, spec, row, out_dir, tag, args):
        self.label = label
        self.spec = spec
        self.row = row
        self.out_dir = out_dir
        self.tag = tag
        self.args = args
        self.proc = None
        self.port = None
        self.log = None

    def name(self):
        return self.spec.get("name", self.label)

    def start(self):
        self.port = free_port()
        base = f"http://127.0.0.1:{self.port}"
        if self.spec.get("url") and not self.spec.get("start"):
            ok, why = wait_ready(self.spec["url"].rstrip("/"), self.args.load_timeout)
            if not ok:  # note: the tuple is always unpacked -- `if not wait_ready(...)` is true for a failing (False, e) too
                raise RuntimeError(f"{self.label}: {self.spec['url']} did not answer /v1/models ({why})")
            self.port = None
            return base
        cmd = expand(self.spec["start"], self.spec, self.row, self.out_dir, self.port, self.tag)
        logp = self.out_dir / f"{self.tag}-{self.label}.log"
        self.log = open(logp, "ab")
        env = dict(os.environ)
        env["PARITY_ROW_TAG"] = self.tag
        env["PARITY_ROW_ARM"] = self.label
        log_from = logp.stat().st_size if logp.exists() else 0
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                     start_new_session=True, env=env)
        ok, why = wait_ready(base, self.args.load_timeout, proc=self.proc, log_path=logp,
                             ready_regex=self.spec.get("ready_regex"), log_from=log_from)
        if not ok:
            raise RuntimeError(f"{self.label}: not ready after {self.args.load_timeout} s ({why}); see {logp}")
        return base

    def stop(self):
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except ProcessLookupError:  # already exited between the check and the signal
                pass
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:  # already exited between the check and the signal
                    pass
                self.proc.wait()
            self.proc = None
        if self.log is not None:
            self.log.close()
            self.log = None


def chat_body(content, max_tokens, extra=None, stream=False):
    """The chat request body for the speed prompts.

    Without `extra` it disables thinking the llama.cpp way (`chat_template_kwargs.enable_thinking: false`). An arm
    with its own spelling passes `chat_extra` (e.g. DwarfStar's top-level `{"think": false}`); that map is merged
    into the body instead of the default `chat_template_kwargs`.
    """
    body = {"messages": [{"role": "user", "content": content}], "temperature": 0, "top_k": 1,
            "max_tokens": max_tokens, "cache_prompt": False}
    if isinstance(extra, dict) and extra:
        body.update(extra)
    else:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if stream:
        body["stream"] = True
    return body


def ask_timings(base, content, max_tokens, timeout, extra=None):
    body = chat_body(content, max_tokens, extra)
    reply = http_json(base + "/v1/chat/completions", timeout=timeout, body=body)
    return reply.get("timings")


def ask_stream(base, content, max_tokens, timeout, extra=None):
    """Fallback when the engine reports no `timings`: stream the reply and time the first and last content chunk."""
    body = chat_body(content, max_tokens, extra, stream=True)
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    t_first = t_last = None
    chunks = 0
    prompt_tokens = completion_tokens = None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                j = json.loads(payload)
            except ValueError:
                continue
            usage = j.get("usage") or {}
            if usage.get("prompt_tokens") is not None:
                prompt_tokens = usage.get("prompt_tokens")
            if usage.get("completion_tokens") is not None:
                completion_tokens = usage.get("completion_tokens")
            for ch in j.get("choices") or []:
                c = (ch.get("delta") or {}).get("content")
                if c:
                    now = time.time()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    chunks += 1
    prefill = decode = None
    if t_first is not None and prompt_tokens:
        prefill = prompt_tokens / max(t_first - t0, 1e-6)
    ntok = completion_tokens if completion_tokens else chunks
    if t_first is not None and t_last is not None and ntok and ntok > 1 and t_last > t_first:
        decode = (ntok - 1) / (t_last - t_first)
    return {"prompt_per_second": prefill, "predicted_per_second": decode}


def measure(base, prompt, decode_tokens, timeout, extra=None):
    """Warm-up (discarded) then one timed request: prefill + decode tok/s. `timings` when the engine reports them."""
    try:
        ask_timings(base, "hi", 4, timeout, extra)   # warm-up, discarded
    except Exception:  # noqa: BLE001
        pass
    t = ask_timings(base, prompt, decode_tokens, timeout, extra)
    if not t or t.get("predicted_per_second") is None:
        t = ask_stream(base, prompt, decode_tokens, timeout, extra)
    return {"prefill": t.get("prompt_per_second"), "decode": t.get("predicted_per_second")}


def median_spread(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None
    med = statistics.median(xs)
    spread = (max(xs) - min(xs)) if len(xs) > 1 else 0.0
    return med, spread, [round(x, 3) for x in xs]


def route_report_ok(rep, label):
    """(ok, why): whether a loaded JSON looks like a logprob_agree route report carrying `label`. The settings
    (max_tokens, top_logprobs, thinking, reasoning) and the prompts are checked by logprob_agree --load-route itself."""
    if not isinstance(rep, dict):
        return False, "not a JSON object"
    routes = rep.get("routes")
    if not isinstance(routes, dict) or label not in routes:
        have = sorted(routes.keys()) if isinstance(routes, dict) else []
        return False, f"no route {label!r} (it has {have})"
    per = routes[label]
    if not isinstance(per, list) or not per or not all(isinstance(x, dict) and "prompt" in x and "runs" in x
                                                       for x in per):
        return False, f"route {label!r} is not a list of {{prompt, runs}} entries"
    return True, ""


def quality_one(label, arm, out_path, q, args):
    """Run logprob_agree on one route alone and save its report (so three big models never have to be up at once).

    An arm carrying `"report": "<path>"` has no log-probs over HTTP (a server that answers chat only, plus a CLI
    that dumps them): its pre-made logprob_agree route report is copied to out_path and the arm is not started.
    The prompts and the quality settings still have to match -- `quality_combine` loads it with --load-route, which
    refuses a report made with other prompts/settings (engine#3482), so a mismatched report is INCOMPLETE, never PASS.
    """
    out_path.unlink(missing_ok=True)  # a stale report from an earlier run in this --out dir must not count as this one
    report = arm.spec.get("report")
    if report:
        rp = pathlib.Path(expand([report], arm.spec, arm.row, arm.out_dir, 0, arm.tag)[0])
        if not rp.exists():
            raise RuntimeError(f"report {rp} does not exist")
        try:
            rep = json.loads(rp.read_text())
        except (OSError, ValueError) as e:
            raise RuntimeError(f"report {rp} is not readable JSON: {e}")
        good, why = route_report_ok(rep, label)
        if not good:
            raise RuntimeError(f"report {rp}: {why}")
        shutil.copyfile(rp, out_path)
        out_path.with_suffix(".txt").write_text(f"from report {rp} (the arm was not started for quality)\n")
        print(f"parity_row: quality {label}: from report {rp} (arm not started)", file=sys.stderr)
        return True
    base = arm.start()
    try:
        cmd = [sys.executable, str(LOGPROB_AGREE), "--route", f"{label}={base}", "--repeat", str(q["repeat"]),
               "--max-tokens", str(q["max_tokens"]), "--timeout", str(args.request_timeout), "--json", str(out_path)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.request_timeout * 8 + 300)
        (out_path.with_suffix(".txt")).write_text(r.stdout + r.stderr)
        return out_path.exists()
    finally:
        arm.stop()


def quality_combine(paths, q, args, out_dir):
    cmd = [sys.executable, str(LOGPROB_AGREE)]
    for label in ("ref", "theirs", "ours"):
        if paths.get(label):
            cmd += ["--load-route", f"{label}={paths[label]}"]
    cmd += ["--repeat", str(q["repeat"]), "--max-tokens", str(q["max_tokens"]), "--json", str(out_dir / "quality-agree.json"),
            "--timeout", str(args.request_timeout)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.request_timeout * 4 + 300)
    (out_dir / "quality-agree.txt").write_text(r.stdout + r.stderr)
    p = out_dir / "quality-agree.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def parse_quality(agree):
    """same-top-1 and mean KLD of theirs and ours against the reference, from the combined logprob_agree report."""
    out = {"theirs_top1": None, "ours_top1": None, "theirs_kld": None, "ours_kld": None}
    if not agree:
        return out
    ag = agree.get("agreement") or {}
    for label, key in (("theirs", "theirs"), ("ours", "ours")):
        pair = ag.get(f"ref|{label}") or {}
        k = pair.get("kld") or {}
        out[f"{key}_top1"] = k.get("same_top_token_pct")
        out[f"{key}_kld"] = k.get("mean_kld")
    return out


def leftover_pids(tag):
    """Processes still carrying this run's environment tag (a server that outlived its arm). No engine flags needed."""
    found = []
    for p in pathlib.Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            env = (p / "environ").read_text(errors="replace")
        except OSError:
            continue
        if f"PARITY_ROW_TAG={tag}" in env:
            found.append(int(p.name))
    return found


def fmt(v, spec=".1f"):
    if v is None:
        return "n/a"
    try:
        return format(v, spec)
    except (TypeError, ValueError):
        return str(v)


def run(args):
    row = json.loads(pathlib.Path(args.row).read_text())
    for need in ("id", "file", "ours", "theirs", "reference"):
        if need not in row:
            print(f"parity_row: row descriptor lacks {need!r}", file=sys.stderr)
            return 2
    if not os.path.exists(row["file"]):
        print(f"parity_row: the model file does not exist: {row['file']}", file=sys.stderr)
        return 2
    out_dir = pathlib.Path(args.out or f"parity-{row['id']}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"parity-{row['id']}-{os.getpid()}"
    rounds = int(row.get("rounds", 3))
    if rounds < 1:
        print("parity_row: rounds must be >= 1", file=sys.stderr)
        return 2
    decode_tokens = int(row.get("decode_tokens", args.decode_tokens))
    prompt = row.get("prompt") or PARITY_PROMPT
    min_top1 = float(row.get("min_top1", 95.0))
    q = {"max_tokens": 16, "repeat": 1}
    if isinstance(row.get("quality"), dict):
        q.update(row["quality"])

    arms = {
        "theirs": Arm("theirs", row["theirs"], row, out_dir, tag, args),
        "ours": Arm("ours", row["ours"], row, out_dir, tag, args),
    }
    reference = Arm("ref", row["reference"], row, out_dir, tag, args)

    # ---- hrx-keepalive for the whole ticket (the 120 s publication stall hits any HRX program, not only a server) ----
    ka_proc = None
    ka_log = None
    if not args.no_keepalive:
        lib_dir = args.keepalive_lib
        if not lib_dir:
            for a in (arms["ours"], arms["theirs"]):
                b = a.spec.get("bin") or row.get("bin")
                if b and any(pathlib.Path(b).glob("libggml*")):
                    lib_dir = str(b)
                    break
        ka = out_dir / "hrx-keepalive"
        ka_logp = out_dir / "keepalive.log"
        built = ka.exists() and os.access(ka, os.X_OK)
        if not built and lib_dir:
            cc = os.environ.get("CC", "cc")
            r = subprocess.run([cc, "-O2", "-o", str(ka), str(KEEPALIVE_SRC), "-ldl"], capture_output=True, text=True)
            with open(ka_logp, "a") as f:
                f.write(r.stdout + r.stderr)
            built = r.returncode == 0
        if built and lib_dir:
            ka_log = open(ka_logp, "ab")
            ka_proc = subprocess.Popen([str(ka), "--lib-dir", lib_dir, "--watch", str(os.getpid())],
                                       stdout=ka_log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       start_new_session=True)
            print(f"parity_row: hrx-keepalive pid {ka_proc.pid} beside this ticket (lib {lib_dir}; log {ka_logp})",
                  file=sys.stderr)
        else:
            print("parity_row: hrx-keepalive not started (no lib dir with libggml* or it did not build) -- the row "
                  "is still valid, the 120 s stall risk is not covered", file=sys.stderr)

    result = {"row": row["id"], "file": row["file"], "theirs": arms["theirs"].name(), "ours": arms["ours"].name(),
              "rounds": rounds, "order": [], "speed": {"theirs": [], "ours": []}, "peaks": {"theirs": [], "ours": []},
              "errors": []}
    try:
        # ---- speed: `rounds` alternating warm rounds; reordered every odd round so drift hits both arms alike ----
        for rnd in range(rounds):
            order = ["theirs", "ours"] if rnd % 2 == 0 else ["ours", "theirs"]
            result["order"].append(list(order))
            for label in order:
                arm = arms[label]
                try:
                    with Peaks() as pk:
                        base = arm.start()
                        try:
                            m = measure(base, prompt, decode_tokens, args.request_timeout,
                                        arm.spec.get("chat_extra"))
                        finally:
                            arm.stop()
                except Exception as e:  # noqa: BLE001
                    # an arm that cannot start or answer is an UNMEASURED arm: the row still prints, INCOMPLETE
                    arm.stop()
                    result["errors"].append(f"{label} round {rnd + 1}: {e}")
                    print(f"round {rnd + 1} {label} ({arm.name()}): ERROR {e}", file=sys.stderr)
                    continue
                result["speed"][label].append({"round": rnd, **m})
                if pk.gtt is not None or pk.ram is not None:
                    result["peaks"][label].append({"round": rnd, "gtt_mib": pk.gtt, "ram_mib": pk.ram})
                print(f"round {rnd + 1} {label} ({arm.name()}): prefill {fmt(m['prefill'])} tok/s, "
                      f"decode {fmt(m['decode'])} tok/s", file=sys.stderr)

        # ---- quality: same-top-1 + KLD of theirs and ours against the NAMED reference, one route at a time ----
        quality = {"theirs_top1": None, "ours_top1": None, "theirs_kld": None, "ours_kld": None}
        if not args.no_quality:
            paths = {}
            try:
                for label, arm in (("ref", reference), ("theirs", arms["theirs"]), ("ours", arms["ours"])):
                    p = out_dir / f"quality-{label}.json"
                    try:
                        if quality_one(label, arm, p, q, args):
                            paths[label] = p
                    except Exception as e:  # noqa: BLE001
                        print(f"parity_row: quality {label}: {e}", file=sys.stderr)
                        arm.stop()
            finally:
                for a in (reference, arms["theirs"], arms["ours"]):
                    a.stop()
            agree = quality_combine(paths, q, args, out_dir) if len(paths) >= 2 else None
            quality = parse_quality(agree)
        result["quality"] = quality
    finally:
        for a in (reference, arms["theirs"], arms["ours"]):
            a.stop()
        if ka_proc is not None:
            try:
                os.killpg(ka_proc.pid, signal.SIGTERM)
            except ProcessLookupError:  # already exited between the check and the signal
                pass
            try:
                ka_proc.wait(5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(ka_proc.pid, signal.SIGKILL)
                except ProcessLookupError:  # already exited between the check and the signal
                    pass
            if ka_log is not None:
                ka_log.close()
        time.sleep(0.3)
        left = leftover_pids(tag)
        result["leftover_pids"] = left
        if left:
            print(f"parity_row: LEFTOVER {len(left)} process(es) still carry{'' if len(left) > 1 else 's'} "
                  f"PARITY_ROW_TAG={tag} after cleanup: {left}", file=sys.stderr)
            for p in left:
                try:
                    os.kill(p, signal.SIGKILL)
                except ProcessLookupError:  # already exited between the check and the signal
                    pass
        else:
            print(f"cleanup: 0 processes left for tag {tag}", file=sys.stderr)

    # ---- verdict ----
    tpre, tpre_sp, tpre_all = median_spread([x["prefill"] for x in result["speed"]["theirs"]])
    opre, opre_sp, opre_all = median_spread([x["prefill"] for x in result["speed"]["ours"]])
    tdec, tdec_sp, tdec_all = median_spread([x["decode"] for x in result["speed"]["theirs"]])
    odec, odec_sp, odec_all = median_spread([x["decode"] for x in result["speed"]["ours"]])
    gtt = max([p["gtt_mib"] for arm in result["peaks"].values() for p in arm if p["gtt_mib"] is not None] or [None],
              key=lambda x: -1 if x is None else x)
    ram = max([p["ram_mib"] for arm in result["peaks"].values() for p in arm if p["ram_mib"] is not None] or [None],
              key=lambda x: -1 if x is None else x)
    qres = result["quality"]
    why = []
    speed_ok = None
    measured = {label: len(result["speed"][label]) for label in ("theirs", "ours")}
    short = {label: rounds - n for label, n in measured.items() if n < rounds}
    if result["errors"]:
        why.append("arm(s) failed: " + "; ".join(result["errors"][:3]))
    if short:
        why.append("fewer than %d measured round(s): %s" % (rounds, ", ".join(f"{k} {measured[k]}/{rounds}"
                                                                            for k in short)))
    if None in (tpre, opre, tdec, odec):
        why.append("speed could not be measured")
    if result["errors"] or short:
        speed_ok = None  # one sample with spread 0 must not carry a row: no full set of rounds, no speed verdict
    else:
        # ours >= theirs within the measured spread: the noise band is HALF the larger spread of the two arms in that
        # metric -- the same +/- the row prints beside a median (a full max-min band passed a 10 % slower engine once)
        pre_band = max(tpre_sp or 0.0, opre_sp or 0.0) / 2.0
        dec_band = max(tdec_sp or 0.0, odec_sp or 0.0) / 2.0
        dec_ok = odec >= tdec - dec_band
        pre_ok = opre >= tpre - pre_band
        speed_ok = dec_ok and pre_ok
        if not dec_ok:
            why.append(f"decode {fmt(odec)} < theirs {fmt(tdec)} - spread {fmt(dec_band)}")
        if not pre_ok:
            why.append(f"prefill {fmt(opre)} < theirs {fmt(tpre)} - spread {fmt(pre_band)}")
        result["spread"] = {"decode": dec_band, "prefill": pre_band}
    top1_ok = None
    if qres["ours_top1"] is None:
        why.append("same-top-1 vs reference not measured (ours)")
    if qres["theirs_top1"] is None:
        # both arms must be measured: ours against the bar, theirs so that "not below theirs" can be judged
        why.append("same-top-1 vs reference not measured (theirs)")
    if qres["ours_top1"] is not None and qres["theirs_top1"] is not None:
        top1_ok = qres["ours_top1"] >= min_top1
        if not top1_ok:
            why.append(f"same-top-1 {fmt(qres['ours_top1'])} % < {fmt(min_top1)} %")
        if qres["ours_top1"] < qres["theirs_top1"]:
            top1_ok = False
            why.append(f"same-top-1 {fmt(qres['ours_top1'])} % below theirs {fmt(qres['theirs_top1'])} %")
    if speed_ok is True and top1_ok is True:
        verdict, rc = "PASS", 0
    elif speed_ok is None or top1_ok is None:
        verdict, rc = "INCOMPLETE", 2
    else:
        verdict, rc = "FAIL", 1
    result.update({"theirs_prefill": tpre, "ours_prefill": opre, "theirs_decode": tdec, "ours_decode": odec,
                   "theirs_prefill_spread": tpre_sp, "ours_prefill_spread": opre_sp, "theirs_decode_spread": tdec_sp,
                   "ours_decode_spread": odec_sp, "theirs_prefill_all": tpre_all, "ours_prefill_all": opre_all,
                   "theirs_decode_all": tdec_all, "ours_decode_all": odec_all, "peak_gtt_mib": gtt,
                   "peak_ram_mib": ram, "verdict": verdict, "why": "; ".join(why) or "ours >= theirs within spread, "
                   "same-top-1 >= %.1f %% and >= theirs" % min_top1})

    # ---- one TSV row + one markdown row ----
    perf = lambda m, s: f"{fmt(m)} ±{fmt((s or 0) / 2.0)}"
    tsv_vals = {
        "row": row["id"], "file": row["file"], "theirs": arms["theirs"].name(), "ours": arms["ours"].name(),
        "theirs_prefill": fmt(tpre), "ours_prefill": fmt(opre), "theirs_decode": fmt(tdec), "ours_decode": fmt(odec),
        "decode_band": fmt(result.get("spread", {}).get("decode")),
        "prefill_band": fmt(result.get("spread", {}).get("prefill")), "theirs_top1": fmt(qres["theirs_top1"]),
        "ours_top1": fmt(qres["ours_top1"]), "theirs_kld": fmt(qres["theirs_kld"], ".4f"),
        "ours_kld": fmt(qres["ours_kld"], ".4f"), "peak_gtt_mib": fmt(gtt, ".0f"), "peak_ram_mib": fmt(ram, ".0f"),
        "verdict": verdict, "why": result["why"],
    }
    tsv_line = "\t".join(str(tsv_vals[c]) for c in TSV_COLS)
    md_vals = {
        "row": row["id"], "theirs": arms["theirs"].name(), "ours": arms["ours"].name(),
        "theirs prefill / decode tok/s": f"{perf(tpre, tpre_sp)} / {perf(tdec, tdec_sp)}",
        "ours prefill / decode tok/s": f"{perf(opre, opre_sp)} / {perf(odec, odec_sp)}",
        "pass band (prefill / decode)": f"{fmt(result.get('spread', {}).get('prefill'))} / "
                                        f"{fmt(result.get('spread', {}).get('decode'))}",
        "same-top-1 theirs / ours vs ref": f"{fmt(qres['theirs_top1'])} % / {fmt(qres['ours_top1'])} %",
        "KLD theirs / ours": f"{fmt(qres['theirs_kld'], '.4f')} / {fmt(qres['ours_kld'], '.4f')}",
        "peak GTT / RAM MiB": f"{fmt(gtt, '.0f')} / {fmt(ram, '.0f')}",
        "verdict": verdict if verdict == "PASS" else f"{verdict} — {result['why']}",
    }
    md_line = "| " + " | ".join(str(md_vals[c]) for c in MD_COLS) + " |"
    tsv_header = "\t".join(TSV_COLS)
    md_header = "| " + " | ".join(MD_COLS) + " |\n|" + "|".join(["---"] * len(MD_COLS)) + "|"
    result["tsv"] = tsv_line
    result["markdown"] = md_line

    if args.tsv:
        p = pathlib.Path(args.tsv)
        new = not p.exists()
        with open(p, "a") as f:
            if new:
                f.write(tsv_header + "\n")
            f.write(tsv_line + "\n")
    if args.md:
        p = pathlib.Path(args.md)
        new = not p.exists()
        with open(p, "a") as f:
            if new:
                f.write(md_header + "\n")
            f.write(md_line + "\n")
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(result, indent=1))
    print(md_line)
    print(tsv_line)
    print(f"parity_row: {verdict} — {result['why']}", file=sys.stderr)
    return rc


def selftest():
    ok = True
    def chk(cond, what):
        nonlocal ok
        print(("ok   " if cond else "FAIL ") + what)
        if not cond:
            ok = False
    chk(expand(["{bin}/1bit", "-m", "{file}", "--port", "{port}"], {"bin": "B"}, {"file": "F"}, pathlib.Path("D"), 9,
               "T") == ["B/1bit", "-m", "F", "--port", "9"], "placeholders expand")
    chk(median_spread([1.0, 2.0, 3.0]) == (2.0, 2.0, [1.0, 2.0, 3.0]), "median, spread = max-min")
    chk(median_spread([]) == (None, None, None), "no samples -> no number, never 0")
    chk(parse_quality({"agreement": {"ref|ours": {"kld": {"same_top_token_pct": 99.0, "mean_kld": 0.01}},
                                       "ref|theirs": {"kld": {"same_top_token_pct": 98.0, "mean_kld": 0.02}}}})
        == {"theirs_top1": 98.0, "ours_top1": 99.0, "theirs_kld": 0.02, "ours_kld": 0.01}, "quality pairs parsed")
    chk(parse_quality(None)["ours_top1"] is None, "no report -> cannot tell, never a number")
    good = {"routes": {"theirs": [{"prompt": "p", "runs": [{"text": "x", "tokens": []}]}]}}
    chk(route_report_ok(good, "theirs")[0], "route_report_ok: a route report for that label is accepted")
    chk(not route_report_ok(good, "ours")[0] and "no route 'ours'" in route_report_ok(good, "ours")[1],
        "route_report_ok: a report without the label is refused, naming what it has")
    chk(not route_report_ok({"routes": {"theirs": [{"runs": []}]}}, "theirs")[0]
        and not route_report_ok({"routes": {"theirs": []}}, "theirs")[0] and not route_report_ok([], "theirs")[0],
        "route_report_ok: a report whose route is not a list of {prompt, runs} is refused")
    b0 = chat_body("hi", 8)
    chk(b0.get("chat_template_kwargs") == {"enable_thinking": False} and "think" not in b0 and "stream" not in b0,
        "chat_body: default disables thinking via chat_template_kwargs")
    b1 = chat_body("hi", 8, {"think": False}, stream=True)
    chk(b1.get("think") is False and "chat_template_kwargs" not in b1 and b1.get("stream") is True
        and b1.get("max_tokens") == 8 and b1.get("messages"),
        "chat_body: an arm's chat_extra replaces the default (top-level think:false, stream kept)")
    import tempfile as _tf
    with _tf.TemporaryDirectory() as td:
        lp = pathlib.Path(td) / "arm.log"
        lp.write_text("loading model...\nds4-server: listening on http://127.0.0.1:5\n")
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        live = "http://127.0.0.1:%d" % srv.getsockname()[1]
        try:
            ok_r, why_r = wait_ready(live, 3, log_path=lp, ready_regex="listening on http://")
            chk(ok_r and why_r is None, "wait_ready: a ready_regex line in the log is ready once the port accepts")
            ok_n, _ = wait_ready(live, 0.3, log_path=lp, ready_regex="never printed")
            chk(not ok_n, "wait_ready: a regex that does not match does not make an arm ready")
            ok_o, _ = wait_ready(live, 0.3, log_path=lp, ready_regex="listening on http://", log_from=10 ** 6)
            chk(not ok_o, "wait_ready: bytes logged before this start are not matched (no stale ready line)")
        finally:
            srv.close()
        ok_c, _ = wait_ready("http://127.0.0.1:1", 0.4, log_path=lp, ready_regex="listening on http://")
        chk(not ok_c, "wait_ready: a matching line does not make a dead port ready")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("row", nargs="?")
    ap.add_argument("--out", help="output directory (default: parity-<row id>)")
    ap.add_argument("--tsv", help="append one TSV row here (header on a new file)")
    ap.add_argument("--md", help="append one markdown row here")
    ap.add_argument("--json", help="write the full result JSON here")
    ap.add_argument("--tag", help="run tag (run id in the logs, the leftover check and the keepalive log)")
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--load-timeout", type=int, default=900)
    ap.add_argument("--request-timeout", type=int, default=900)
    ap.add_argument("--keepalive-lib", help="directory with libggml*.so for hrx-keepalive (default: an arm's bin dir)")
    ap.add_argument("--no-keepalive", action="store_true", help="do not start hrx-keepalive (CPU dry runs)")
    ap.add_argument("--no-quality", action="store_true", help="skip the same-top-1/KLD half (row can then not PASS)")
    ap.add_argument("--selftest", "--self-test", dest="selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.row:
        ap.error("a row descriptor (JSON) is required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
