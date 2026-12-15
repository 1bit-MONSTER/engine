#!/bin/bash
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
#
# Offline synthetic-fixture test for box-memguard-v2 (no real processes are signalled:
# MEMGUARD_DRYRUN=1 + MEMGUARD_ONESHOT=1, fake MEMGUARD_PROC/MEMINFO/DRM/LOG).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
G=${1:-$here/os/v3/puppy/embed/usr/local/bin/box-memguard-v2}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
L=$T/log
fail=0
pass() {
    echo "PASS $1"
}
bad() {
    echo "FAIL $1"
    fail=1
}
check_has() {
    if grep -q -- "$2" "$L"; then
        pass "$1"
    else
        bad "$1 (want '$2', log: $(cat "$L"))"
    fi
}
check_lacks() {
    if grep -q -- "$2" "$L"; then
        bad "$1 (unexpected '$2', log: $(cat "$L"))"
    else
        pass "$1"
    fi
}
setup() {
    rm -rf "$T/proc" "$T/drm"; mkdir -p "$T/proc" "$T/drm/card0/device"
    printf 'MemAvailable:\t8192000 kB\n' > "$T/proc/meminfo"
    printf '85899345920\n' > "$T/drm/card0/device/mem_info_gtt_used"
    printf '133143986176\n' > "$T/drm/card0/device/mem_info_gtt_total"
    : > "$L"
}
# mkproc PID UID RSS_KB CWD CMD RAM_NEED_GB(or -) [extra fdinfo contents...]
mkproc() {
    local pid=$1 uid=$2 rss=$3 cwd=$4 cmd=$5 need=$6; shift 6
    local d=$T/proc/$pid
    mkdir -p "$d/fdinfo"
    printf '%s\0' "$cmd" > "$d/cmdline"
    ln -s "$cwd" "$d/cwd"
    printf 'Name:\t%s\nUid:\t%s\t%s\t%s\t%s\nVmRSS:\t%s kB\n' "$(basename "$cmd")" "$uid" "$uid" "$uid" "$uid" "$rss" > "$d/status"
    if [ "$need" = - ]; then printf 'PATH=/bin\0' > "$d/environ"; else printf 'PATH=/bin\0RAM_NEED_GB=%s\0' "$need" > "$d/environ"; fi
    local i=0 a
    for a in "$@"; do i=$((i+1)); printf '%b' "$a" > "$d/fdinfo/$i"; done
}
run() {
    : > "$L"
    # Pin the synthetic lane uid so the fixtures do not depend on whether a bcloud user
    # exists in the build container.
    MEMGUARD_PROC=$T/proc MEMGUARD_MEMINFO=$T/proc/meminfo MEMGUARD_DRM=$T/drm \
    MEMGUARD_LOG=$L MEMGUARD_DRYRUN=1 MEMGUARD_ONESHOT=1 \
    MEMGUARD_MIN_VICTIM_MB=1024 MEMGUARD_UID=1005 bash "$G"
}
GTT80='drm-driver:\tamdgpu\ndrm-client-id:\t7\ndrm-total-gtt:\t80 GiB\ndrm-memory-gtt:\t1 KiB\n'
GTT80_DUP='drm-driver:\tamdgpu\ndrm-client-id:\t7\ndrm-total-gtt:\t80 GiB\ndrm-memory-gtt:\t1 KiB\n'

# 1. The 12-15 shape: an 80 GiB-GTT hw-gate process (actions-runner / .cache/hw-gate) and a
#    176 MB Claude lane under /data/dev; MemAvailable 8 GiB. Must pick the GTT holder, never Claude.
setup
mkproc 100 1005 256000 /home/bcloud/actions-runner/_work/engine/engine \
       /home/bcloud/.cache/hw-gate/build-4968f9b613/bin/test-backend-ops - - "$GTT80" "$GTT80_DUP"
mkproc 200 1005 180000 /data/dev/cl-review '/home/bcloud/.local/bin/claude --continue --permission-mode auto' -
mkproc 300 1005 50000 /home/bcloud '/bin/bash -c sleep 600' -
mkproc 400 0 2097152 /home/x '/usr/bin/outside-scope 2 GiB' -
run
check_has   "picks the 80 GiB GTT holder (deduped client id)" 'WOULD kill (dry run) pid 100 (charge 82170 MB: RSS 250 MB + GTT 81920 MB'
check_has   "names it as over/undeclared" 'RAM_NEED_GB=none, over/undeclared'
check_lacks "never picks the Claude lane" 'pid 200 '
check_lacks "never picks the small shell lane" 'pid 300 '
check_lacks "ignores an out-of-scope root process" 'pid 400 '
check_has   "logs the trigger and GTT state" 'MemAvailable 8000 MB < 12 GB \[GTT used 81920 MB'

# 2. Only sub-1-GiB candidates: log an ALERT, never kill.
setup
mkproc 200 1005 180000 /data/dev/cl-review '/home/bcloud/.local/bin/claude --continue --permission-mode auto' -
mkproc 300 1005 700000 /data/dev/cl-other '/home/bcloud/.local/bin/claude --continue' -
run
check_has   "sub-1-GiB candidate logs ALERT" 'ALERT largest candidate pid 300 is charge 683 MB < 1024 MB floor; not killing'
check_lacks "sub-1-GiB ALERT does not say WOULD kill" 'WOULD kill'
check_lacks "sub-1-GiB ALERT does not kill" 'killed pid'

# 3. Floor boundary: 1023 MiB is under the floor (ALERT); 1024 MiB is eligible.
setup
mkproc 310 1005 1047552 /data/dev/cl-a '/bin/bash -c big-ish' -
run
check_has   "1023 MiB is under the 1 GiB floor -> ALERT" 'ALERT largest candidate pid 310 is charge 1023 MB < 1024 MB floor; not killing'
setup
mkproc 311 1005 1048576 /data/dev/cl-a '/bin/bash -c one-GiB' -
run
check_has   "1024 MiB meets the floor -> WOULD kill" 'WOULD kill (dry run) pid 311 (charge 1024 MB'

# 4. Scope: actions-runner (uid 0 path), .cache/hw-gate, /data/ci included; /home/x root excluded.
setup
mkproc 500 0 2097152 / /home/bcloud/actions-runner/_work/engine/engine/build/1bit - -
mkproc 501 0 3145728 / /data/ci/hw-gate/run-something - -
mkproc 502 0 2097152 /home/x '/usr/bin/outside' - -
run
check_has   "root process under actions-runner is in scope" 'WOULD kill (dry run) pid 501 '  # 3 GiB > 2 GiB
check_lacks "out-of-scope root process excluded" 'pid 502 '
# check actions-runner path alone (without /data/ci, larger) is also eligible
setup
mkproc 503 0 2097152 / /home/bcloud/actions-runner/_work/engine/engine/build/1bit - -
mkproc 504 1005 3145728 /data/ci/model '/usr/bin/holder /data/ci/hw-gate/models/x.gguf' -
run
check_has "process whose cmdline names /data/ci is in scope" 'WOULD kill (dry run) pid 504 '

# 5. RAM_NEED_GB: an undeclared candidate is preferred over a within-budget one even if smaller;
#    when all are within budget the largest charge wins.
setup
mkproc 600 1005 1179648 /data/dev/cl-a '/data/dev/cl-a/trainer' 90 "$GTT80"
mkproc 601 1005 2097152 /data/dev/cl-b '/data/dev/cl-b/worker' -
run
check_has   "undeclared 2 GiB beats within-budget 80 GiB declaration" 'WOULD kill (dry run) pid 601 (charge 2048 MB: RSS 2048 MB + GTT 0 MB, RAM_NEED_GB=none, over/undeclared)'
setup
mkproc 602 1005 1179648 /data/dev/cl-a '/data/dev/cl-a/trainer' 100 "$GTT80"
mkproc 603 1005 2097152 /data/dev/cl-b '/data/dev/cl-b/worker' 8
run
check_has   "all within budget -> largest charge (GTT holder)" 'WOULD kill (dry run) pid 602 (charge 83072 MB'
check_lacks "protected lemond/herdr is never picked" 'pid 604 '
# 6. protected infrastructure names are skipped even when huge
setup
mkproc 604 1005 2097152 /data/dev/cl-x '/usr/bin/herdr server' -
mkproc 605 1005 1048576 /data/dev/cl-y '/data/dev/cl-y/runner' -
run
check_has "protected herdr skipped, eligible runner picked" 'WOULD kill (dry run) pid 605 '
check_lacks "herdr not picked" 'pid 604 '

# 7. No eligible candidate at all below threshold -> ALERT no victim.
setup
mkproc 700 0 2097152 /home/x '/usr/bin/system-thing' -
run
check_has   "no eligible victim logs ALERT" 'ALERT no eligible victim in scope (floor 1024 MB); not killing'
check_lacks "no victim ALERT does not say WOULD kill" 'WOULD kill'

# 8. Missing target user must not fall back to uid 0 and sweep root processes into scope.
setup
mkproc 800 0 2097152 /home/x '/usr/bin/system-thing' -
: > "$L"
MEMGUARD_PROC=$T/proc MEMGUARD_MEMINFO=$T/proc/meminfo MEMGUARD_DRM=$T/drm \
MEMGUARD_LOG=$L MEMGUARD_DRYRUN=1 MEMGUARD_ONESHOT=1 MEMGUARD_MIN_VICTIM_MB=1024 \
MEMGUARD_UID= MEMGUARD_USER=box-memguard-no-such-user bash "$G"
check_has   "missing lane user uses sentinel uid, not root" 'ALERT no eligible victim in scope (floor 1024 MB); not killing'
check_lacks "missing lane user never sweeps a root process into scope" 'WOULD kill'

if [ "$fail" = 0 ]; then echo "box_memguard: ok"; exit 0; fi
echo "box_memguard: FAILED"; exit 1
