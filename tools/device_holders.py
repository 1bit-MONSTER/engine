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
"""Every process holding the GPU or NPU device belongs to a live ticket.

Why this exists: "GPU only via `gpu-hold`, NPU only via `npu-hold`" is a rule everyone believes and
nothing checks. On 2026-11-08/09 the box produced three orphans of that shape — a 14 h `llama-server`
holding 51 GiB of GTT that knocked the PR-agent LLM off the iGPU, an NPU `forward-serve` 70 minutes
past a 6-minute ticket, and then, within one half hour, **two different lanes** each starting an HRX
server outside the token while a third lane held it (i1536's `i1536-long-next.sh`, i572's
`mtp_decode.py`). Each one is invisible from the outside: the process looks like work, and only the
token knows it is not.

What a clean result means, and what it does not: this is a **ticket** check, not a health check. `0` says
nobody is outside their ticket — it says nothing about whether the box has memory left. On 2026-11-09 a
single ticketed `supreme max bench` had GTT at 102.7 of 120 GiB with `MemAvailable 2.8 GiB`, which is the
state that got both self-hosted runners OOM-killed (engine#1504), and this check correctly printed "every
one inside a ticket". Pair it with `MemAvailable` and the GTT counter; the floor is 20 GiB.

The test is ancestry, not intention: a holder is fine when the pid recorded in `~/GPU-TOKEN` or
`~/NPU-TOKEN` is itself or one of its ancestors. Systemd `.service` units are exempt by name, because
the fleet's own resident services (`1bit-canonical`, `coder-llm`) are supposed to hold a device
handle; a `.scope` is a run, and a run needs a ticket.

    tools/device_holders.py --check          # exit 1 when an unticketed holder is found
    tools/device_holders.py --run CMD …      # run CMD and say whether anyone else shared the device
    tools/device_holders.py --self-test
"""
import argparse
import glob
import json
import os
import re
import subprocess
import pathlib
import sys
import threading
import time

DEVICE = re.compile(r"^/dev/(kfd|dri/renderD[0-9]+|accel/accel[0-9]+)$")
# A compute queue is what a decode step waits on; a render node alone is graphics work (a browser
# compositor, a desktop shell) that shares the memory bus but not the queue. The window verdict treats
# the two differently, because on a desktop every GUI app holds renderD128 and flagging them would make
# every measurement on that box "contaminated" (measured on ryzen, 2026-12-10: 10 such holders).
COMPUTE = re.compile(r"^/dev/(kfd|accel/accel[0-9]+)$")
TOKEN = re.compile(r"\bpid\s+([0-9]+)\b")


def token_pid(path):
    """The pid a gpu-hold/npu-hold token names, or None when there is no token."""
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8")
    except OSError:
        return None
    m = TOKEN.search(text)
    return int(m.group(1)) if m else None


def holders(root="/proc"):
    """{pid: (cmd, [device paths])} for every process with a device fd open."""
    out = {}
    for name in os.listdir(root):
        if not name.isdigit():
            continue
        pid = int(name)
        fds = os.path.join(root, name, "fd")
        try:
            links = os.listdir(fds)
        except OSError:
            continue
        devs = []
        for fd in links:
            try:
                target = os.readlink(os.path.join(fds, fd))
            except OSError:
                continue
            if DEVICE.match(target):
                devs.append(target)
        if not devs:
            continue
        try:
            cmd = pathlib.Path(root, name, "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except OSError:
            cmd = "?"
        out[pid] = (cmd, sorted(set(devs)))
    return out


def ancestry(pid, root="/proc"):
    """[pid, parent, grandparent, …] up to init."""
    chain = []
    seen = set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        chain.append(pid)
        try:
            stat = pathlib.Path(root, str(pid), "stat").read_text(encoding="utf-8")
        except OSError:
            break
        # "pid (comm) state ppid …", comm may contain spaces and parens: split after the last ')'
        pid = int(stat.rsplit(")", 1)[1].split()[1])
    return chain


def cgroup_of(pid, root="/proc"):
    try:
        text = pathlib.Path(root, str(pid), "cgroup").read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return text.rsplit(":", 1)[-1]


def service(cgroup):
    """The INNERMOST systemd .service unit a cgroup path belongs to, or None for a scope.

    The last component matters: a user session's cgroup is
    `user@1000.service/app.slice/1bit-canonical.service`, and matching the first `.service` names the
    session manager instead of the unit that actually holds the device — which is how the first version
    of this check reported both permanent services as unticketed.
    """
    found = re.findall(r"/([A-Za-z0-9@_.\\-]+\.service)", cgroup)
    return found[-1] if found else None


# box-hold's own directory, honouring its override the way box-hold itself does (`D=${BOX_HOLD_DIR:-/tmp/box-locks}`):
# this reads the CI ticket files and writes nothing, which is why the tree's /tmp-literal check counts it as a
# recogniser rather than a site.
BOX_LOCKS = os.environ.get("BOX_HOLD_DIR", "/tmp/box-locks")


def box_who_text(directory=BOX_LOCKS, devices=("gpu", "npu")):
    """The `box-<dev>.who` files, concatenated: the tickets CI takes through `box-hold` are written there."""
    out = []
    for dev in devices:
        try:
            out.append(pathlib.Path(directory, f"box-{dev}.who").read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return "\n".join(out)


def ci_ticket(pid, chain_of, env_of, who_text):
    """Why a GitHub-runner process is inside a ticket, or None when it is not.

    A CI job is not a lane: it writes its ticket to `box-<dev>.who` through `box-hold` (the `hw-gate` line reads
    `hw-gate run 48940114280 pid 2976354 …`), and it never writes a `GPU-TOKEN`.  Until 12-12 this check treated
    every runner process as unticketed, so `hw_gate` - which does hold a ticket - reddened the row whenever it ran,
    which is most of the day: a check that is always red is one nobody reads.

    The exemption is deliberately NARROW, per the owner's rule: a runner process is inside a ticket only while the
    `.who` text names *that* run - its `GITHUB_RUN_ID`, or a box-hold holder pid among its ancestors.  Anything else
    on the bench without a ticket stays red, CI or not.
    """
    env = env_of(pid)
    if env.get("GITHUB_ACTIONS") != "true" and not env.get("GITHUB_RUN_ID") and not env.get("RUNNER_TRACKING_ID"):
        return None
    run_id = (env.get("GITHUB_RUN_ID") or "").strip()
    named = set(re.findall(r"\brun[ =](\d{6,})", who_text or ""))
    holders = {int(m) for m in re.findall(r"\bpid[ =](\d+)", who_text or "")}
    if run_id and run_id in named:
        return f"a CI run ({run_id}) whose box-hold ticket is in box-*.who"
    if holders & set(chain_of(pid)):
        return "a CI process under a box-hold holder pid named in box-*.who"
    return None


def env_of(pid, root="/proc"):
    """{name: value} from /proc/<pid>/environ; empty when it is not readable (another user, or gone)."""
    try:
        raw = pathlib.Path(root, str(pid), "environ").read_bytes()
    except OSError:
        return {}
    env = {}
    for item in raw.split(b"\0"):
        name, sep, value = item.partition(b"=")
        if sep:
            env[name.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
    return env


def verdict(held, tokens, chain_of, cgroup_fn, exempt=("1bit-canonical.service", "coder-llm.service"),
            env_fn=None, who_text=""):
    """[(pid, cmd, devs, reason)] for holders that are NOT inside a ticket and NOT a permanent service."""
    bad = []
    tset = {t for t in tokens if t}
    for pid, (cmd, devs) in sorted(held.items()):
        if tset & set(chain_of(pid)):
            continue
        svc = service(cgroup_fn(pid))
        if svc and svc in exempt:
            continue
        why = f"no token names any of {chain_of(pid)[:3]}" if tset else "no ticket is held at all"
        if svc:
            why += f"; cgroup is {svc}, not an exempt service"
        if env_fn is not None:
            ticket = ci_ticket(pid, chain_of, env_fn, who_text)
            if ticket:
                continue
            if env_fn(pid).get("GITHUB_ACTIONS") == "true":
                why += "; a CI process, but box-*.who does not name its run"
        bad.append((pid, cmd, devs, why))
    return bad


def check(root="/proc", home=None):
    home = home or os.path.expanduser("~")
    tokens = [token_pid(os.path.join(home, "GPU-TOKEN")), token_pid(os.path.join(home, "NPU-TOKEN"))]
    held = holders(root)
    bad = verdict(held, tokens, lambda p: ancestry(p, root), lambda p: cgroup_of(p, root),
                  env_fn=lambda p: env_of(p, root), who_text=box_who_text())
    label = ", ".join(str(t) for t in tokens if t) or "none"
    if not bad:
        print(f"device_holders: {len(held)} holder(s), every one inside a ticket (token pid {label})")
        return 0
    for pid, cmd, devs, why in bad:
        print(f"device_holders: pid {pid} holds {', '.join(devs)} with no ticket — {why}")
        print(f"                {cmd[:110]}")
    print(f"device_holders: {len(bad)} unticketed holder(s); token pid {label} — this is the shape that cost "
          f"the fleet a 51 GiB GTT orphan (engine#1504) and two contended measurements on 2026-11-09")
    return 1


def read_clock(sysdir="/sys/class/drm", hwmondir="/sys/class/hwmon"):
    """(sclk MHz, temperature C) as they are now; either None when the box does not expose it.

    Read without any device access: a plain sysfs read, so it works from any shell and needs no
    ticket. The active DPM line is the one sysfs marks with `*`.
    """
    sclk = None
    for f in glob.glob(os.path.join(sysdir, "card*/device/pp_dpm_sclk")):
        try:
            text = pathlib.Path(f).read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            m = re.search(r"(\d+)\s*Mhz", line, re.I)
            if m and line.rstrip().endswith("*"):
                sclk = max(sclk or 0, int(m.group(1)))
    temp = read_temp(sysdir, hwmondir)
    return sclk, temp


def read_temp(sysdir="/sys/class/drm", hwmondir="/sys/class/hwmon"):
    """The card's temperature C, or None.

    The card's own hwmon, never max() over every sensor on the box: that returned the CPU's Tctl
    (k10temp 56.5 C) on the same line as the card's sclk, and the arm's sample read as a device
    temperature when it was the wrong die entirely (engine#4109 review).
    """
    def read(f):
        try:
            return int(pathlib.Path(f).read_text(encoding="utf-8").strip()) / 1000.0
        except (OSError, ValueError):
            return None

    temp = None
    for f in glob.glob(os.path.join(sysdir, "card*/device/hwmon/hwmon*/temp1_input")):
        t = read(f)
        if t is not None:
            temp = max(temp or 0.0, t)
    if temp is not None:
        return temp
    # a box that hangs the card's sensors off /sys/class/hwmon keeps them under name=amdgpu
    for f in glob.glob(os.path.join(hwmondir, "hwmon*/temp1_input")):
        try:
            name = pathlib.Path(os.path.dirname(f), "name").read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if name != "amdgpu":
            continue
        t = read(f)
        if t is not None:
            temp = max(temp or 0.0, t)
    return temp


def foreign_holders(held, chain_of, child, cgroup_fn=None):
    """Holders whose process tree does not contain `child` — whoever shared the device with us.

    Ticket status does NOT exempt a foreign holder here: a ticketed lane still shares the bandwidth, and
    a wall-time row measured beside it is not machine truth (engine#4109). Only the fleet's resident
    services are exempt, because they are always there and their handle is not a measurement beside ours.
    """
    mine = set(chain_of(child))
    out = []
    for pid, (cmd, devs) in sorted(held.items()):
        if pid in mine:
            continue
        svc = service(cgroup_fn(pid)) if cgroup_fn else None
        if svc in ("1bit-canonical.service", "coder-llm.service"):
            continue
        out.append((pid, cmd, devs))
    return out


def run_window(argv, root="/proc", sysdir="/sys/class/drm", hwmondir="/sys/class/hwmon",
               interval=2.0, witness=None, strict_render=False):
    """Run `argv` and sample who else held the device (plus sclk/temperature) while it ran.

    Returns (rc, report). rc is the command's own status, or 3 when another holder was seen during the
    window and the command succeeded: a number measured under contention must not be published as
    machine truth, and a distinct code is the only way a caller can notice (engine#4109: two identical
    decode runs 25 minutes apart, counters equal to two decimals, wall time 2.2x apart).
    """
    started = time.time()
    child = subprocess.Popen(argv)
    samples = []
    stop = threading.Event()
    drops = []

    def sample():
        try:
            held = holders(root)
            foreign = foreign_holders(held, lambda p: ancestry(p, root), child.pid,
                                      lambda p: cgroup_of(p, root))
            sclk, temp = read_clock(sysdir, hwmondir)
            samples.append((time.time() - started, foreign, sclk, temp))
        except Exception as e:  # noqa: BLE001 - a /proc or sysfs read mid-teardown must not kill the run
            # Counted, not swallowed: a sample lost to a /proc or sysfs read is a sample that cannot say
            # "clean", and the caller is entitled to know how many of its samples were dropped (engine#4109
            # review: a witness that silently loses samples under-reports exactly what it exists to catch).
            drops.append(f"{type(e).__name__}: {e}")

    def loop():
        while not stop.wait(interval):
            sample()

    sample()
    th = threading.Thread(target=loop, daemon=True)
    th.start()
    try:
        rc = child.wait()
    except KeyboardInterrupt:
        # stopping the watch must not leave the sweep running unwatched: that is exactly the shape this
        # tool exists to catch (engine#4109 review)
        child.terminate()
        child.wait()
        raise
    stop.set()
    th.join(timeout=5)
    sample()

    seen, render = {}, {}
    for _, foreign, _, _ in samples:
        for pid, cmd, devs in foreign:
            into = seen if any(COMPUTE.match(d) for d in devs) else render
            e = into.setdefault(pid, {"cmd": cmd, "devs": devs, "samples": 0})
            e["samples"] += 1
    sclks = [s for _, _, s, _ in samples if s]
    temps = [t for _, _, _, t in samples if t]
    report = {
        "seconds": round(time.time() - started, 1),
        "samples": len(samples),
        "contaminated": bool(seen) or (strict_render and bool(render)),
        "foreign": seen,
        "render_only": render,
        "sclk_mhz": [min(sclks), max(sclks)] if sclks else None,
        "temp_c": [min(temps), max(temps)] if temps else None,
        "rc": rc,
        "dropped_samples": len(drops),
        "dropped_reasons": sorted(set(drops)),
    }
    clock = ""
    if report["sclk_mhz"]:
        clock += f", sclk {report['sclk_mhz'][0]}-{report['sclk_mhz'][1]} MHz"
    if report["temp_c"]:
        clock += f", temp {report['temp_c'][0]:.1f}-{report['temp_c'][1]:.1f} C"
    if render and not strict_render:
        for pid, e in sorted(render.items()):
            print(f"box-window:   graphics only, not a compute queue: pid {pid} on "
                  f"{', '.join(e['devs'])} ({e['cmd'][:60]})", file=sys.stderr)
    if seen or (strict_render and render):
        print(f"box-window: CONTAMINATED — {report['samples']} sample(s) over {report['seconds']} s{clock}",
              file=sys.stderr)
        for pid, e in sorted({**seen, **(render if strict_render else {})}.items()):
            print(f"box-window:   pid {pid} held {', '.join(e['devs'])} in {e['samples']} sample(s): "
                  f"{e['cmd'][:100]}", file=sys.stderr)
        # "a box-hold ticket" is not enough advice and this arm measured why: box-hold's v7 split
        # (/etc/box-hold/split, present since 2026-12-03) lets a `gpu` ticket take only the GPU lock, so NPU
        # lanes run beside it -- four p16384 runs inside `box-hold gpu` all came back holding /dev/accel/accel0
        # work from other lanes. The scope that buys a quiet box is `both`.
        print("box-window: the wall times above are not machine truth; re-run on a quiet box, inside a "
              "`box-hold both` ticket (a `gpu` ticket leaves NPU lanes running), or publish them with this "
              "witness attached", file=sys.stderr)
    else:
        what = "no compute holder" if not render else f"{len(render)} render-only holder(s)"
        lost = f", {len(drops)} dropped" if drops else ""
        print(f"box-window: clean — {report['samples']} sample(s) over {report['seconds']} s, {what}{clock}{lost}",
              file=sys.stderr)
    if witness:
        with open(witness, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    return exit_code(rc, bool(seen) or (strict_render and bool(render))), report


def exit_code(rc, contaminated):
    """A command that failed keeps its own status: a crash outranks a dirty window, and 3 must never mask it.

    Contamination becomes the status only when the command itself succeeded (engine#4109 review asked for this
    precedence to be explicit rather than implied by a ternary). The witness JSON carries both facts either way.
    """
    if rc:
        return rc
    return 3 if contaminated else 0


def self_test():
    fails = 0

    def case(what, held, tokens, chain, cg, want):
        nonlocal fails
        got = len(verdict(held, tokens, chain, cg))
        ok = got == want
        print(f"  {'ok  ' if ok else 'FAIL'}  {what}  ({got} flagged, wanted {want})")
        if not ok:
            fails += 1

    h = {100: ("llama-server …", ["/dev/kfd"])}
    case("a holder under the token pid is fine", h, [50], lambda p: [100, 50, 1], lambda p: "/run-x.scope", 0)
    case("a holder outside the token is flagged", h, [50], lambda p: [100, 99, 1], lambda p: "/run-x.scope", 1)
    case("no token at all flags the holder", h, [None, None], lambda p: [100, 1], lambda p: "/run-x.scope", 1)
    case("… but not an exempt service",
         {7: ("lemond", ["/dev/kfd"])}, [], lambda p: [7, 1], lambda p: "/app.slice/1bit-canonical.service", 0)
    # The real cgroup of an exempt service starts with the user manager: the FIRST `.service` there is
    # user@1000.service, and taking it reported both permanent services as unticketed on 2026-11-09.
    case("… and the user manager in front does not defeat the exemption",
         {7: ("lemond", ["/dev/kfd"])}, [], lambda p: [7, 1],
         lambda p: "/user.slice/user-1000.slice/user@1000.service/app.slice/1bit-canonical.service", 0)
    case("a NON-exempt service is still flagged",
         {7: ("other", ["/dev/dri/renderD128"])}, [], lambda p: [7, 1], lambda p: "/app.slice/other.service", 1)
    case("the holder being the token pid itself counts", {9: ("x", ["/dev/kfd"])}, [9], lambda p: [9], lambda p: "", 0)
    # /dev/accel/accel0 is the XDNA NPU device, and it is the one the 05:0xZ orphan held. The first
    # version's pattern matched only /dev/kfd and /dev/dri/renderD*, so an NPU-only holder was invisible to
    # the device scan and was caught (when it was caught) only through the token test.
    case("an NPU-only holder (/dev/accel) is seen too",
         {587217: ("1bit forward-serve", ["/dev/accel/accel0"])}, [], lambda p: [587217, 1],
         lambda p: "/app.slice/thermal-run-1.scope", 1)
    # The CI exemption (owner rule 12-12): a runner process is inside a ticket ONLY while box-*.who names that
    # run. Before this, every `hw_gate` run read as unticketed - the row was red whenever the gate ran, and a row
    # that is always red is one nobody reads.
    who = "hw-gate run 48940114280 pid 2976354 2026-12-12T06:11:24Z timeout -k 5 2700 sh -c ...\n"
    ci = lambda p: {"GITHUB_ACTIONS": "true", "GITHUB_RUN_ID": "48940114280"} if p == 100 else {}
    other = lambda p: {"GITHUB_ACTIONS": "true", "GITHUB_RUN_ID": "99999999"} if p == 100 else {}
    plain = lambda p: {}
    v = lambda env, txt, chain=lambda p: [100, 2976354, 1]: verdict(
        {100: ("test-backend-ops -b HRX0", ["/dev/kfd"])}, [], chain, lambda p: "/", env_fn=env, who_text=txt)
    if len(v(ci, who)) != 0:
        fails += 1; print("  FAIL  a CI process named by box-*.who is inside its ticket")
    else:
        print("  ok    a CI process named by box-*.who is inside its ticket")
    for what, env, txt, chain in (
            ("a CI process whose run the .who names someone ELSE", other, who, lambda p: [100, 1]),
            ("a CI process with no .who at all", ci, "", lambda p: [100, 1]),
            ("a CI process under no holder pid named in .who", ci, "root 2026-12-12T06:09:57Z bash x.sh\n", lambda p: [100, 1]),
            ("a NON-CI process, .who or not", plain, who, lambda p: [100, 2976354, 1])):
        got = v(env, txt, chain)
        if len(got) != 1:
            fails += 1; print(f"  FAIL  {what} stays red")
        elif env is ci and "box-*.who does not name its run" not in got[0][3]:
            fails += 1; print(f"  FAIL  {what}: the reason should name the missing .who entry ({got[0][3]})")
        else:
            print(f"  ok    {what} stays red")
    # ... and the ancestor form, which is how box-hold actually records a CI ticket: the holder pid in .who
    if len(v(ci, "hw-gate run 111 pid 2976354 ", lambda p: [100, 2976354, 1])) != 0:
        fails += 1; print("  FAIL  a CI process under the .who holder pid is inside its ticket")
    else:
        print("  ok    a CI process under the .who holder pid is inside its ticket")

    # The --run window (engine#4109). Pure pieces over a fake /proc and a fake sysfs: no device, no
    # ticket, and the answer must still be right — a witness that needs the box is no witness.
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        def mkph(pid, cmd, devs, ppid=1, cg="/app.slice/run-x.scope", root=None):
            base = pathlib.Path(root or os.path.join(d, "proc"), str(pid))
            (base / "fd").mkdir(parents=True)
            for i, dev in enumerate(devs):
                os.symlink(dev, base / "fd" / str(3 + i))
            (base / "cmdline").write_bytes(cmd.replace(" ", "\0").encode() + b"\0")
            (base / "stat").write_text(f"{pid} ({cmd}) S {ppid} 1 1 0 -1")
            (base / "cgroup").write_text(f"0::/user.slice{cg}")
            return base

        mkph(500, "our-bench --mtp", ["/dev/kfd"], ppid=400)
        mkph(400, "sh", [], ppid=1)
        mkph(501, "test-backend-ops -j 4", ["/dev/kfd", "/dev/dri/renderD128"], ppid=1)
        mkph(502, "lemond", ["/dev/kfd"], ppid=1, cg="/app.slice/1bit-canonical.service")
        root = os.path.join(d, "proc")
        held = holders(root)
        f = foreign_holders(held, lambda p: ancestry(p, root), 500, lambda p: cgroup_of(p, root))
        ok = [p for p, _, _ in f] == [501]
        print(f"  {'ok  ' if ok else 'FAIL'}  the window flags the other lane's sweep, not our own child"
              f"  (flagged {[p for p, _, _ in f]})")
        fails += 0 if ok else 1

        sysdir = pathlib.Path(d, "drm", "card0", "device")
        sysdir.mkdir(parents=True)
        (sysdir / "pp_dpm_sclk").write_text("0: 800Mhz \n1: 1900Mhz *\n2: 2400Mhz \n")
        card_hwmon = sysdir / "hwmon" / "hwmon0"
        card_hwmon.mkdir(parents=True)
        (card_hwmon / "temp1_input").write_text("61500\n")
        # the CPU's Tctl is always hotter than an idle card, and max() over every hwmon used to report it
        # on the same line as the card's sclk (engine#4109 review)
        cpu = pathlib.Path(d, "hwmon", "hwmon9")
        cpu.mkdir(parents=True)
        (cpu / "name").write_text("k10temp\n")
        (cpu / "temp1_input").write_text("99000\n")
        sclk, temp = read_clock(str(pathlib.Path(d, "drm")), str(pathlib.Path(d, "hwmon")))
        ok = (sclk, temp) == (1900, 61.5)
        print(f"  {'ok  ' if ok else 'FAIL'}  the clock witness reads the starred DPM line and the card's"
              f" hwmon, not the CPU's Tctl (got {sclk}, {temp})")
        fails += 0 if ok else 1

        # a box that exposes only /sys/class/hwmon still gets the card's sensor, by name
        (card_hwmon / "temp1_input").unlink()
        card_hwmon.rmdir()
        (sysdir / "hwmon").rmdir()
        amd = pathlib.Path(d, "hwmon", "hwmon4")
        amd.mkdir()
        (amd / "name").write_text("amdgpu\n")
        (amd / "temp1_input").write_text("41000\n")
        sclk2, temp2 = read_clock(str(pathlib.Path(d, "drm")), str(pathlib.Path(d, "hwmon")))
        ok = (sclk2, temp2) == (1900, 41.0)
        print(f"  {'ok  ' if ok else 'FAIL'}  …and falls back to the hwmon named amdgpu, not the hottest"
              f"  (got {sclk2}, {temp2})")
        fails += 0 if ok else 1

        sclk, temp = read_clock(os.path.join(d, "absent"), os.path.join(d, "absent"))
        ok = (sclk, temp) == (None, None)
        print(f"  {'ok  ' if ok else 'FAIL'}  a box without sysfs readings says so instead of inventing them")
        fails += 0 if ok else 1

        witness = os.path.join(d, "w.json")
        rc, rep = run_window(["sh", "-c", "sleep 0.3"], root=root, sysdir=os.path.join(d, "drm"),
                             hwmondir=os.path.join(d, "hwmon"), interval=0.1, witness=witness)
        ok = rc == 3 and rep["contaminated"] and 501 in rep["foreign"] and os.path.exists(witness)
        print(f"  {'ok  ' if ok else 'FAIL'}  a shared window exits 3 and names the holder"
              f"  (rc {rc}, foreign {sorted(rep['foreign'])})")
        fails += 0 if ok else 1

        # A desktop session holds the render node without any compute queue (measured on ryzen: 10 such
        # holders). That is graphics beside our measurement, not a shared kernel queue: reported, not fatal.
        gfx = pathlib.Path(d, "gfxproc", "600", "fd")
        gfx.mkdir(parents=True)
        os.symlink("/dev/dri/renderD128", gfx / "3")
        (gfx.parent / "cmdline").write_bytes(b"firefox\0--gpu-process\0")
        (gfx.parent / "stat").write_text("600 (firefox) S 1 1 1 0 -1")
        (gfx.parent / "cgroup").write_text("0::/user.slice/user@1000.service/app.slice/firefox.scope")
        rc, rep = run_window(["sh", "-c", "sleep 0.3"], root=str(pathlib.Path(d, "gfxproc")),
                             sysdir=os.path.join(d, "drm"), hwmondir=os.path.join(d, "hwmon"),
                             interval=0.1)
        ok = rc == 0 and not rep["contaminated"] and 600 in rep["render_only"]
        print(f"  {'ok  ' if ok else 'FAIL'}  a render-node-only holder is reported, not fatal"
              f"  (rc {rc}, render {sorted(rep['render_only'])})")
        fails += 0 if ok else 1

        rc, rep = run_window(["sh", "-c", "sleep 0.3"], root=str(pathlib.Path(d, "gfxproc")),
                             sysdir=os.path.join(d, "drm"), hwmondir=os.path.join(d, "hwmon"),
                             interval=0.1, strict_render=True)
        ok = rc == 3 and rep["contaminated"]
        print(f"  {'ok  ' if ok else 'FAIL'}  --strict-render makes the same window fatal  (rc {rc})")
        fails += 0 if ok else 1

        # A holder that appears AND GOES mid-run. Without this arm the mid-run thread is unproven: a static
        # fake root satisfies every assertion above from the boundary samples alone, so deleting the
        # sampler keeps the suite green (engine#4137 review). It has to vanish again before the last
        # boundary sample, or the final sample catches it and the mutant survives.
        late = os.path.join(d, "lateproc")
        pathlib.Path(late, "fd").mkdir(parents=True)

        def appear():
            time.sleep(0.15)
            mkph(700, "test-backend-ops -j 8", ["/dev/kfd"], root=late)
            time.sleep(0.3)
            shutil.rmtree(os.path.join(late, "700"), ignore_errors=True)

        th = threading.Thread(target=appear)
        th.start()
        rc, rep = run_window(["sh", "-c", "sleep 0.8"], root=late,
                             sysdir=os.path.join(d, "drm"), hwmondir=os.path.join(d, "hwmon"),
                             interval=0.1)
        th.join(timeout=5)
        ok = rc == 3 and rep["contaminated"] and 700 in rep["foreign"]
        print(f"  {'ok  ' if ok else 'FAIL'}  a holder that appears mid-run is caught by the sampler, not"
              f" just at the boundaries  (rc {rc}, samples {rep['samples']}, foreign"
              f" {sorted(rep['foreign'])})")
        fails += 0 if ok else 1

        for bad in ("0", "-1"):
            try:
                _positive(bad)
                ok = False
            except argparse.ArgumentTypeError:
                ok = True
            print(f"  {'ok  ' if ok else 'FAIL'}  --interval {bad} is refused instead of spinning a core"
                  f" for the window")
            fails += 0 if ok else 1

        empty = pathlib.Path(d, "empty")
        (empty / "fd").mkdir(parents=True)
        rc, rep = run_window(["sh", "-c", "sleep 0.3"], root=str(empty),
                             sysdir=os.path.join(d, "drm"), hwmondir=os.path.join(d, "hwmon"),
                             interval=0.1)
        ok = rc == 0 and not rep["contaminated"]
        print(f"  {'ok  ' if ok else 'FAIL'}  a quiet window exits 0 and keeps the command's status"
              f"  (rc {rc})")
        fails += 0 if ok else 1

    # engine#4109 review: the rc-3 contract was implied by a ternary, so pin both directions. A dirty window on a
    # successful command is 3; a command that failed keeps its own status even when the window was dirty, because a
    # crash outranks a shared box and a silent 3 would hide it.
    for rc, cont, want in ((0, True, 3), (0, False, 0), (7, True, 7), (1, False, 1)):
        got = exit_code(rc, cont)
        ok = got == want
        print(f"  {'ok  ' if ok else 'FAIL'}  exit_code(rc={rc}, contaminated={cont}) -> {got} (wanted {want})")
        fails += 0 if ok else 1

    print(f"device_holders --self-test: {fails} failure(s)")
    return 1 if fails else 0


def _positive(text):
    """--interval must be > 0: 0 samples as fast as it can and burns a core beside the row it is
    certifying, and a negative value returns from the wait immediately (engine#4137 review)."""
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be > 0 (got %s)" % text)
    return value


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--root", default="/proc")
    ap.add_argument("--strict-render", action="store_true",
                    help="treat a graphics-only holder (/dev/dri/renderD*) as contention too")
    ap.add_argument("--interval", type=_positive, default=2.0,
                    help="seconds between samples (default 2); must be > 0")
    ap.add_argument("--witness", help="write the window report as JSON here")
    ap.add_argument("--sysfs", default="/sys/class/drm")
    ap.add_argument("--hwmon", default="/sys/class/hwmon")
    args = argv[1:]
    # --run takes everything after it verbatim (an optional `--` is dropped), so a command's own flags
    # can never be mistaken for this script's. Everything else must come before it.
    run_cmd = None
    if "--run" in args:
        i = args.index("--run")
        run_cmd, args = args[i + 1:], args[:i]
        if run_cmd[:1] == ["--"]:
            run_cmd = run_cmd[1:]
    a = ap.parse_args(args)
    if a.self_test:
        return self_test()
    if run_cmd is not None:
        if not run_cmd:
            print("device_holders: --run needs a command", file=sys.stderr)
            return 2
        rc, _ = run_window(run_cmd, root=a.root, sysdir=a.sysfs, hwmondir=a.hwmon,
                           interval=a.interval, witness=a.witness, strict_render=a.strict_render)
        return rc
    if a.check:
        return check(a.root)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
