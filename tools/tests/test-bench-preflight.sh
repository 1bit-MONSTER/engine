#!/usr/bin/env bash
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

# The gate must refuse for each FATAL condition, warn for each WARN condition, and promote warnings
# under --strict -- because a gate that passes everything is indistinguishable from no gate, and a
# gate that refuses everything gets removed.
#
# Each case fakes the world under $tmp and runs the real script with its roots pointed there, so this
# runs anywhere: no GPU, no model, no hold.
set -uo pipefail

tool=$(dirname "$0")/../bench-preflight.sh
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

fake() {  # fake <uptime_s> <busy> <mem_avail_gib> [gtt_used_b] [gtt_total_b] -> prints the root
    local root="$tmp/$1_$2_$3_${4:-0}"
    mkdir -p "$root/proc" "$root/sys/class/drm/card0/device/hwmon/hwmon4"
    printf '%s 1000\n' "$1" > "$root/proc/uptime"
    printf 'MemTotal: 131072000 kB\nMemAvailable: %s kB\n' "$(( $3 * 1048576 ))" > "$root/proc/meminfo"
    printf '%s\n' "$2" > "$root/sys/class/drm/card0/device/gpu_busy_percent"
    printf '%s\n' "${4:-0}" > "$root/sys/class/drm/card0/device/mem_info_gtt_used"
    printf '%s\n' "${5:-107374182400}" > "$root/sys/class/drm/card0/device/mem_info_gtt_total"
    printf '50000\n' > "$root/sys/class/drm/card0/device/hwmon/hwmon4/temp1_input"
    printf '%s\n' "$root"
}

patched() {  # patched <root> [args...] -> runs the real script against the world in <root>
    local root=$1; shift
    sed -e "s#/proc/uptime#$root/proc/uptime#g" \
        -e "s#/proc/meminfo#$root/proc/meminfo#g" \
        -e "s#/sys/class/drm/card0/device#$root/sys/class/drm/card0/device#g" \
        -e 's/^busy_window=10$/busy_window=1/' \
        -e "s#^token=.*#token=$root/GPU-TOKEN#" \
        "$tool" > "$root/run.sh"
    # No server and no ticket on a fake box: drive the process loop from /dev/null and let the pipeline
    # be a no-op. The loop's own heredoc and pipeline are two lines; replace both by exact line number
    # pattern so nothing else in the file is touched.
    python3 - "$root/run.sh" <<'PYFIX'
import re, sys
path = sys.argv[1]
src = open(path).read().splitlines()
out, i = [], 0
while i < len(src):
    if src[i].startswith('done < <(pgrep'):
        out.append('done < /dev/null')
        i += 1
        # the next line is the pipeline feeding that loop
        if i < len(src) and 'bench-preflight' in src[i]:
            i += 1
        continue
    out.append(src[i]); i += 1
open(path, 'w').write('\n'.join(out) + '\n')
PYFIX
    sed -i '/prov-libs/,/^fi$/d' "$root/run.sh"
    sed -i '/^for lib in llama-bench/,/^done$/d' "$root/run.sh"
    # A syntax error in the patched script exits non-zero, which the test would read as "the gate
    # refused". Prove it parses before asserting on its exit code.
    bash -n "$root/run.sh" || { echo "FAIL patched script does not parse: $root/run.sh" >&2; exit 99; }
    bash "$root/run.sh" "$@"
}

pass=0; fail=0
expect() {  # expect <want: ok|no> <name> <root> [args...]
    local want=$1 name=$2 root=$3; shift 3
    out=$(patched "$root" "$@" 2>&1); rc=$?
    got=ok
    [ $rc -ne 0 ] && got=no
    if [ "$got" = "$want" ]; then
        printf 'ok   %-38s rc=%d\n' "$name" "$rc"; pass=$((pass+1))
    else
        printf 'FAIL %-38s rc=%d want=%s\n%s\n' "$name" "$rc" "$want" "$out"; fail=$((fail+1))
    fi
}

want_text() {  # want_text <name> <root> <needle> [args...] -> exit 0 iff <needle> appears
    local name=$1 root=$2 needle=$3; shift 3
    out=$(patched "$root" "$@" 2>&1)
    if printf '%s' "$out" | grep -q -- "$needle"; then
        printf 'ok   %-38s saw %s\n' "$name" "$needle"; pass=$((pass+1))
    else
        printf 'FAIL %-38s missing %s\n%s\n' "$name" "$needle" "$out"; fail=$((fail+1))
    fi
}

GIB=1073741824
# FATAL conditions
expect ok  "fresh boot is a WARNING, not fatal"     "$(fake 300 0 60)"
expect no  "--strict makes fresh boot fatal"        "$(fake 300 0 60)" --strict
expect no  "die busy (38%)"                         "$(fake 3600 38 60)"
expect no  "RAM below the floor"                    "$(fake 3600 0 12)"
expect no  "--need-gtt 40 with 16 GiB free"         "$(fake 3600 0 60 $((112*GIB)) $((128*GIB)))" --need-gtt 40
expect ok  "--need-gtt 4 with 16 GiB free"          "$(fake 3600 0 60 $((112*GIB)) $((128*GIB)))" --need-gtt 4
expect ok  "--need-gtt 40 with 100 GiB free"        "$(fake 3600 0 60 $((28*GIB))  $((128*GIB)))" --need-gtt 40

# WARN conditions and strict
expect ok  "clean box"                              "$(fake 3600 0 60)"
expect ok  "clean box under --strict"               "$(fake 3600 0 60)" --strict
want_text  "the warning is printed, not hidden"     "$(fake 300 0 60)" "WARNING(S)"
want_text  "uptime warning names its reason"        "$(fake 300 0 60)" "still settling"

# --dispatch must fail when the bench prints no dispatch lines, rather than print an empty tally.
cat > "$tmp/fakebench" <<'SH'
#!/bin/sh
echo "| model | pp512 | 3000.00 t/s |" >&2
exit 0
SH
chmod +x "$tmp/fakebench"
mkdir -p "$tmp/models"; : > "$tmp/models/Qwen3-4B-Q4_K_M.gguf"
PREFLIGHT_MODEL=$tmp/models/Qwen3-4B-Q4_K_M.gguf expect no "--dispatch with silent bench" \
    "$(fake 3600 0 60)" --dispatch "$tmp/fakebench" 512

# --dispatch must PIN the load mode (engine #1668): `-lm none` is +17.5 % prefill at -1.6 % decode for +604 MiB of GTT, so a tally
# taken with the mode unstated is a tally of two variables. The bench below answers like a live one and records its own argv, so the
# assertions are about what was EXECUTED rather than about what the script printed.
cat > "$tmp/argbench" <<'SH'
#!/bin/sh
printf '%s\n' "$*" >> "$ARGV_FILE"
echo "ggml_hrx dispatch: common.mul_mat.q4_k_q8_1_x4_prefill" >&2
echo "| qwen3-4b | 2.30 GiB | 4B | HRX | 99 | 1 | pp512 | 3181.97 t/s |" >&2
exit 0
SH
chmod +x "$tmp/argbench"

argv_case() {  # argv_case <name> <want-needle> [PREFLIGHT_LM]
    local name=$1 needle=$2 lm=${3:-} root
    root=$(fake 3600 0 60)                      # the same clean box for every case; patched() rewrites run.sh in place
    : > "$tmp/argv"
    out=$(ARGV_FILE=$tmp/argv PREFLIGHT_LM=$lm PREFLIGHT_MODEL=$tmp/models/Qwen3-4B-Q4_K_M.gguf \
          patched "$root" --dispatch "$tmp/argbench" 512 2>&1)
    if grep -q -- "$needle" "$tmp/argv"; then
        printf 'ok   %-38s bench argv has %s\n' "$name" "$needle"; pass=$((pass+1))
    else
        printf 'FAIL %-38s bench argv lacks %s (argv: %s)\n%s\n' "$name" "$needle" "$(cat "$tmp/argv")" "$out"; fail=$((fail+1))
    fi
    printf '%s' "$out" > "$tmp/lastout"
}

argv_case "load mode is pinned to the default" "-lm mmap"
argv_case "PREFLIGHT_LM=none reaches the bench" "-lm none" none
# A mode nobody pinned must be refused, not forwarded: a typo would silently mean something else.
root=$(fake 3600 0 60); : > "$tmp/argv"
out=$(ARGV_FILE=$tmp/argv PREFLIGHT_LM=bogus PREFLIGHT_MODEL=$tmp/models/Qwen3-4B-Q4_K_M.gguf \
      patched "$root" --dispatch "$tmp/argbench" 512 2>&1)
if [ -s "$tmp/argv" ] || ! printf '%s' "$out" | grep -q 'is not a llama-bench load mode'; then
    printf 'FAIL %-38s a bogus PREFLIGHT_LM was not refused before the bench ran\n%s\n' "bogus load mode is refused" "$out"; fail=$((fail+1))
else
    printf 'ok   %-38s refused before the bench ran\n' "bogus load mode is refused"; pass=$((pass+1))
fi
# The header must name the mode, so a capture says which one it was.
if grep -q -- "-lm none" "$tmp/lastout"; then   # the last argv_case ran with PREFLIGHT_LM=none
    printf 'ok   %-38s header names the load mode\n' "tally header states -lm"; pass=$((pass+1))
else
    printf 'FAIL %-38s header does not name the load mode\n%s\n' "tally header states -lm" "$(cat "$tmp/lastout")"; fail=$((fail+1))
fi

# --dispatch must also OBSERVE the load mode, not only request it (engine #1668): llama.cpp puts a model it mmaps in
# `/proc/<pid>/maps` and a model it only reads is not there. The bench below really maps or really reads the model and then
# sleeps, so the observation has something to see; FAKE_BENCH_LM lets a case make the bench ignore `-lm`, which is the defect
# the check exists for (a number the header mislabels).
head -c 65536 /dev/urandom > "$tmp/models/big.gguf"      # non-empty: mmap of a zero-length file fails
cat > "$tmp/mapbench" <<'PY'
#!/usr/bin/env python3
import mmap, os, signal, sys, time
a = sys.argv[1:]
lm = a[a.index('-lm') + 1] if '-lm' in a else 'mmap'
model = a[a.index('-m') + 1]
mode = os.environ.get('FAKE_BENCH_LM') or lm          # a case sets this to make the bench disagree with -lm
time.sleep(float(os.environ.get('FAKE_BENCH_PRE') or 0))          # a load that takes a while: alive, nothing mapped yet
handle = keep = None
if os.environ.get('FAKE_BENCH_MAP_OTHER'):          # some other file of the same NAME is mapped the whole time
    other = open(os.environ['FAKE_BENCH_MAP_OTHER'], 'rb')
    keep_other = mmap.mmap(other.fileno(), 0, access=mmap.ACCESS_READ)
if mode in ('mmap', 'mmap+mlock'):
    handle = open(model, 'rb')
    keep = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
else:
    open(model, 'rb').read(4096)
sys.stderr.write('ggml_hrx dispatch: common.mul_mat.q4_k_q8_1_x4_prefill\n')
sys.stderr.write('| qwen3-4b | 2.30 GiB | 4B | HRX | 99 | 1 | pp512 | 3181.97 t/s |\n')
sys.stderr.flush()
if os.environ.get('FAKE_BENCH_IGNORE_TERM'):          # a bench wedged in the device does not answer SIGTERM
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if os.environ.get('FAKE_BENCH_PIDFILE'):          # a case reads this to see whether the bench outlived the preflight
    open(os.environ['FAKE_BENCH_PIDFILE'], 'w').write(str(os.getpid()))
time.sleep(float(os.environ.get('FAKE_BENCH_SLEEP') or 0.7))
if os.environ.get('FAKE_BENCH_DONEFILE'):         # written only if the bench ran its sleep to the end by itself
    open(os.environ['FAKE_BENCH_DONEFILE'], 'w').write('done')
assert keep is None or len(keep) == 65536          # the mapping must outlive the sleep
PY
chmod +x "$tmp/mapbench"

lm_case() {  # lm_case <want: ok|no> <name> <PREFLIGHT_LM> [FAKE_BENCH_LM]
    local want=$1 name=$2 lm=$3 fake_lm=${4:-} root out rc got
    root=$(fake 3600 0 60)
    out=$(PREFLIGHT_LM=$lm FAKE_BENCH_LM=$fake_lm PREFLIGHT_MODEL=$tmp/models/big.gguf \
          patched "$root" --dispatch "$tmp/mapbench" 512 2>&1); rc=$?
    got=ok; [ $rc -ne 0 ] && got=no
    if [ "$got" = "$want" ]; then
        printf 'ok   %-38s rc=%d\n' "$name" "$rc"; pass=$((pass+1))
    else
        printf 'FAIL %-38s rc=%d want=%s\n%s\n' "$name" "$rc" "$want" "$out"; fail=$((fail+1))
    fi
    printf '%s' "$out" > "$tmp/lastlm"
}

lm_case ok "observed mmap agrees with -lm mmap"        mmap
lm_case ok "observed read agrees with -lm none"        none
lm_case no "-lm none that actually mmapped is refused"  none mmap
lm_case no "-lm mmap that only read is refused"         mmap none
# The refusal has to say what it saw, or the reader cannot tell a mapping mismatch from a bench that never started.
if grep -q 'is not the measurement the header claims' "$tmp/lastlm"; then
    printf 'ok   %-38s names the mismatch\n' "the refusal names its reason"; pass=$((pass+1))
else
    printf 'FAIL %-38s missing reason\n%s\n' "the refusal names its reason" "$(cat "$tmp/lastlm")"; fail=$((fail+1))
fi

# A bench that honours `-lm mmap` but is short must not be refused (the review of #1913 at 7b218e0, 5 of 5 before this):
# it is alive and unmapped while it loads, then maps, dispatches and exits inside one poll interval, so no sample ever
# holds the mapping. Absence counts only on samples taken while the bench was dispatching and still running; this run has
# none, so the answer is the WARN and exit 0, every time.
short_ok=0
for try in 1 2 3 4 5; do
    root=$(fake 3600 0 60)
    out=$(PREFLIGHT_LM=mmap FAKE_BENCH_PRE=0.35 FAKE_BENCH_SLEEP=0 PREFLIGHT_MODEL=$tmp/models/big.gguf \
          patched "$root" --dispatch "$tmp/mapbench" 512 2>&1) && short_ok=$((short_ok + 1))
done
if [ "$short_ok" -eq 5 ]; then
    printf 'ok   %-38s 5 of 5 rc=0\n' "a short correct -lm mmap run passes"; pass=$((pass+1))
else
    printf 'FAIL %-38s %d of 5 rc=0\n%s\n' "a short correct -lm mmap run passes" "$short_ok" "$out"; fail=$((fail+1))
fi
# A bench that is gone before anything could be sampled says so instead of passing silently.
root=$(fake 3600 0 60)
out=$(PREFLIGHT_LM=mmap FAKE_BENCH_LM=none FAKE_BENCH_SLEEP=0 PREFLIGHT_MODEL=$tmp/models/big.gguf \
      patched "$root" --dispatch "$tmp/mapbench" 512 2>&1); rc=$?
if [ $rc -eq 0 ] && printf '%s' "$out" | grep -q -- '-lm mmap not checked'; then
    printf 'ok   %-38s rc=0 and WARN\n' "an unobserved run is a WARN"; pass=$((pass+1))
else
    printf 'FAIL %-38s rc=%d\n%s\n' "an unobserved run is a WARN" "$rc" "$out"; fail=$((fail+1))
fi
# The mapping is matched by the model's resolved path, not its file name. Another directory's big.gguf mapped by a bench
# that only reads the model is not the model; a model named through a symlink is.
mkdir -p "$tmp/elsewhere"; cp "$tmp/models/big.gguf" "$tmp/elsewhere/big.gguf"
root=$(fake 3600 0 60)
out=$(PREFLIGHT_LM=none FAKE_BENCH_MAP_OTHER=$tmp/elsewhere/big.gguf PREFLIGHT_MODEL=$tmp/models/big.gguf \
      patched "$root" --dispatch "$tmp/mapbench" 512 2>&1); rc=$?
if [ $rc -eq 0 ]; then
    printf 'ok   %-38s rc=0\n' "a same-named file elsewhere is not it"; pass=$((pass+1))
else
    printf 'FAIL %-38s rc=%d\n%s\n' "a same-named file elsewhere is not it" "$rc" "$out"; fail=$((fail+1))
fi
ln -sf "$tmp/models/big.gguf" "$tmp/models/alias.gguf"
root=$(fake 3600 0 60)
out=$(PREFLIGHT_LM=mmap PREFLIGHT_MODEL=$tmp/models/alias.gguf \
      patched "$root" --dispatch "$tmp/mapbench" 512 2>&1); rc=$?
if [ $rc -eq 0 ] && ! printf '%s' "$out" | grep -q 'not checked'; then
    printf 'ok   %-38s rc=0, observed\n' "a symlinked model is seen mapped"; pass=$((pass+1))
else
    printf 'FAIL %-38s rc=%d\n%s\n' "a symlinked model is seen mapped" "$rc" "$out"; fail=$((fail+1))
fi

# The bench runs in the background while the mode is observed, so the preflight has to take it down on every way out
# (engine #1668, the review of the observation): a preflight that is signalled must not leave a bench behind on the GPU.
# The fake bench sleeps 30 s; "gone" means its pid is no longer a live process shortly after the preflight has ended.
gone() {  # gone <pid> -> 0 once the process has ended, 1 if it is still running after 3 s
    local pid=$1 n=0
    while kill -0 "$pid" 2>/dev/null && ! grep -q '^State:[[:space:]]*Z' "/proc/$pid/status" 2>/dev/null; do
        n=$((n + 1)); [ "$n" -gt 30 ] && return 1
        sleep 0.1
    done
    return 0
}
wait_pidfile() {  # wait_pidfile <file> -> prints the bench pid once the bench has written it (5 s at most)
    local n=0
    until [ -s "$1" ]; do n=$((n + 1)); [ "$n" -gt 50 ] && return 1; sleep 0.1; done
    cat "$1"
}
orphan_case() {  # orphan_case <name> <signal> [ignore-term] -> signals the preflight while its bench runs, wants the bench gone
    local name=$1 how=$2 ignore=${3:-} root pidfile donefile pre bench
    root=$(fake 3600 0 60)
    pidfile=$root/bench.pid
    donefile=$pidfile.done
    rm -f "$pidfile" "$donefile"          # fake() hands the same root to equal arguments, so an earlier case's pid would be read
    patched "$root" >/dev/null 2>&1          # writes $root/run.sh; without --dispatch it stops after the gates
    # The bench would sleep 300 s; a donefile is written only if that sleep ends by itself. A preflight that returned
    # because it stopped the bench leaves no donefile; one that waited for the bench to end writes it. That event
    # replaces the wall-clock 15 s bound, which a thermal freeze stretched past on a loaded host.
    FAKE_BENCH_SLEEP=300 FAKE_BENCH_PIDFILE=$pidfile FAKE_BENCH_DONEFILE=$donefile FAKE_BENCH_IGNORE_TERM=$ignore \
        PREFLIGHT_MODEL=$tmp/models/big.gguf bash "$root/run.sh" --dispatch "$tmp/mapbench" 512 >/dev/null 2>&1 &
    pre=$!
    if ! bench=$(wait_pidfile "$pidfile"); then
        printf 'FAIL %-38s the fake bench never started\n' "$name"; fail=$((fail+1))
        kill "$pre" 2>/dev/null; return
    fi
    kill -s "$how" "$pre" 2>/dev/null
    wait "$pre" 2>/dev/null
    if [ -e "$donefile" ]; then
        printf 'FAIL %-38s the preflight waited for the bench to end by itself (donefile written)\n' "$name"; fail=$((fail+1))
        kill -KILL "$bench" 2>/dev/null; return
    fi
    if gone "$bench"; then
        printf 'ok   %-38s bench pid %s is gone\n' "$name" "$bench"; pass=$((pass+1))
    else
        printf 'FAIL %-38s bench pid %s is still running\n' "$name" "$bench"; fail=$((fail+1))
        kill "$bench" 2>/dev/null
    fi
}
orphan_case "SIGTERM to the preflight stops the bench" TERM
orphan_case "SIGHUP to the preflight stops the bench"  HUP
orphan_case "a bench that ignores TERM is killed"      TERM 1

# --watch execs tools/bench-arm.sh, so what reaches the arm is only what --watch forwards: the floor AND the drop
# (engine#2049's review: only --floor was forwarded, so the drop test never ran on the documented route). A stand-in
# bench-arm.sh beside the patched script records its argv.
watch_case() {  # watch_case <name> <needle> [env-assignment] -- preflight args...
    local name=$1 needle=$2 envset=$3 root; shift 3
    root=$(fake 3600 0 60)
    printf '#!/bin/sh\nprintf "%%s " "$@" > "%s/arm-argv"\n' "$root" > "$root/bench-arm.sh"; chmod +x "$root/bench-arm.sh"
    ( [ -z "$envset" ] || export "${envset?}"; patched "$root" "$@" ) >/dev/null 2>&1
    if grep -q -- "$needle" "$root/arm-argv" 2>/dev/null; then
        printf 'ok   %-38s argv has %s\n' "$name" "$needle"; pass=$((pass+1))
    else
        printf 'FAIL %-38s argv: %s\n' "$name" "$(cat "$root/arm-argv" 2>/dev/null)"; fail=$((fail+1))
    fi
}
watch_case "--watch forwards --drop-gib"           "--drop-gib 5 "  ""                 --drop-gib 5 --watch -- true
watch_case "--watch forwards BENCH_DROP_GIB"       "--drop-gib 7 "  BENCH_DROP_GIB=7   --watch -- true
watch_case "--watch forwards the floor"            "--floor 20 "    ""                 --watch -- true
watch_case "and the command after --"              "-- true "       ""                 --watch -- true

printf '\nbench-preflight test: %d passed, %d failed\n' "$pass" "$fail"
[ "$fail" -eq 0 ]
