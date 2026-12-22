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
# The `gpu_hold_*` ctest registrations (engine#1696).
#
# They live here rather than in CMakeLists.txt because every test-adding PR edits the same contiguous block of
# registrations there, so any two of them conflicted by construction: three rebases went through that region in one hour
# on 2026-11-09, none of them a logical conflict, all resolved the same mechanical "keep both". One family per file makes
# a new `gpu_hold_*` test a one-line addition in its own file.
#
# This file is included from CMakeLists.txt, where the registrations used to be. Two readers key on that filename and
# both were widened in the same commit: tools/ci/ci_targets_check.py follows `include(cmake/tests-*.cmake)` so the
# add_test ratchet still sees these, and tools/ci/hrx_build_scope.py treats `cmake/tests-*.cmake` like CMakeLists.txt so
# a registration-only PR here still classifies as `configure-only` instead of paying a full ONEBIT_HRX compile.

# engine#1621: a hold that ends must end everything it started. Three orphans in two days were all GRANDCHILDREN
# of a ticket (ticket → shell → runner → server): `pkill -P` reaches one level, so the process holding the memory
# outlived the ticket. Drives scripts/gpu-hold with a wrapper → mid → work chain and asserts the deepest one dies.
add_test(NAME gpu_hold_tree COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_tree_test.sh)

# engine#1650: a hold ends itself when the box runs out of memory, before the kernel picks a victim — the 11-08/09
# failure where an unbudgeted GPU run took the box to 0.7 GiB and the OOM killer chose the PR-agent LLM.
add_test(NAME gpu_hold_mem_abort COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_mem_abort_test.sh ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)

# CRASH-HUNT 2026-11-15: a GPU page fault / MES reset in the kernel log DURING a hold ends it (rc 78). #2480 checks only
# when the token is taken; the 11-13 crash was nine resets inside two tickets. The kernel log is a fixture file.
add_test(NAME gpu_hold_fault_abort COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_fault_abort_test.sh ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)

# engine#3000: the fork-ratchet row must refuse the ctest directory that CAUSES a nesting (one configured from the engine,
# whose ctest registers the same row), and the provenance stamp it reads must be written before it runs -- the depth marker
# merged in #3004 catches a nested run once it starts; neither of these can. Device-free, no ctest, no fork tree.
add_test(NAME fork_ctest_engine_cache COMMAND sh ${CMAKE_SOURCE_DIR}/tests/fork_ctest_engine_cache_test.sh
         ${CMAKE_SOURCE_DIR})

# engine#2961: one device's fault must not refuse the other device's ticket. Both consumers of the one fault regex (the
# take-time refusal and the during-hold watch) read every device on the box, so an amdxdna (NPU) fault refused two GPU
# tickets for ten minutes on 2026-11-20 and neither victim was touching the NPU. The ticket declares its device by the
# queue it is queued on (npu-hold execs gpu-hold with $HOLD/npu-queue). Kernel log is a fixture file; no device.
add_test(NAME gpu_hold_device_scope COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_device_scope_test.sh ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)

# CODER-LLM-TICKETED 2026-11-15 (engine#2494): the PR-Agent model (coder-llm, :8090) runs only inside a gpu-hold ticket,
# in on-demand windows. Drives scripts/coder-llm-ticketed with the real scripts/gpu-hold on a private queue and a fake
# /slots server: no demand -> no ticket, idle -> window closes, busy -> max hold, kernel fault -> rc 78, FIFO with a lane.
add_test(NAME coder_llm_ticketed COMMAND bash ${CMAKE_SOURCE_DIR}/tests/coder_llm_ticketed_test.sh
         ${CMAKE_SOURCE_DIR}/scripts/coder-llm-ticketed ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)
# its fake /slots server binds a loopback port, so it takes the route-port lock like every other route test (#1070). The
# row is declared in tests/route_port_lock_keep.txt, which CMakeLists.txt reads once for the whole tree -- one place for
# the set, not a line here beside the add_test.
# ...and scripts/install-coder-llm-ticketed.sh, on a fake unit dir and a stub systemctl: --diff changes nothing, --install
# backs up and keeps the server command byte for byte behind the wrapper, --status tells ticketed from not, idempotent.
add_test(NAME install_coder_llm_ticketed COMMAND bash ${CMAKE_SOURCE_DIR}/tests/install_coder_llm_ticketed_test.sh)

# engine#2741: a payload that leaves the process tree (`setsid`, double fork) is in neither the process group nor the
# descendant snapshot, so the release leaves it running with its memory mapped -- measured 2026-11-16: a `1bit serve`
# held 44.4 GiB of GTT for 64 minutes after its ticket ended, while the box went to 351 MiB available. The environment
# is the detector that does not depend on the tree: every process the payload started inherited this ticket's
# GPU_HOLD_TICKET. Four arms; arm 4 (the hold says it ended one) is decisive, arms 1/3 report inconclusive on a box that
# is itself killing sleepers.
add_test(NAME gpu_hold_escape COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_escape_test.sh ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)

# engine#2494: a lane learns AT QUEUE TIME that its take will be refused. Since the shared GPU_FAULT_RE was deployed, an
# NPU line sat inside the take-time window for 27 % of one day while the GPU logged nothing, so a GPU lane queues, waits,
# and loses the position to a refusal it could have predicted. The warning is the same pattern read over the same window
# and decides nothing -- the refusal at take is still the authority, because a queue wait can outlast the condition.
add_test(NAME gpu_hold_queue_state COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_queue_state_test.sh ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)

# engine#2917: `env_has_ticket()` answers 0 / 1 / 2 and the three must stay distinguishable -- the sweep counts an
# unreadable process (an escapee could hide there) while a plain non-match must not be counted, and neither may abort.
# The test sources the function out of the installed script, so it tests the real code; the binding arm fails if the
# redirect is ever un-grouped again, which is what prints "Permission denied" at the reader.
add_test(NAME gpu_hold_env_has_ticket COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_env_has_ticket_test.sh ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)

# engine#2727: a payload that re-invokes gpu-hold on the queue it is ALREADY inside queues behind its own ticket and
# waits for it -- 764 s of a 14-minute window with the GPU idle on 2026-11-16, while coder-llm (every PR's pr-agent
# check) waited 25 min behind it. The queue is now exported to the payload (GPU_HOLD_HELD_QUEUE/LABEL) and a same-queue
# nest is refused (rc 2); a DIFFERENT queue still runs (npu-hold's documented GPU claim). Five arms, private queue.
add_test(NAME gpu_hold_nested COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_nested_test.sh ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)

# engine#1635: a queued ticket that is removed (reaped, or deleted by another lane) used to leave its owner waiting for a
# queue position that no longer existed -- the full -w, 5400 s by default, looking exactly like "queued behind a busy box".
# Drives scripts/gpu-hold on a private queue: the ticket is deleted mid-wait, and separately rewritten to a dead pid so a
# second real gpu-hold reaps it and leaves the note the victim quotes. No device, no build; skips (77) without the script.
add_test(NAME gpu_hold_ticket_lost COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_ticket_lost_test.sh)

# engine #1504: the GPU hold queue is the FLEET's when the shared state is installed, with no environment to say
# so - the failure it guards against is silent (a caller under another account taking its own token). Two arms:
# fleet state present -> the claim uses the fleet's queue and token; absent -> the old ~/GPU-* paths, so a box
# that has not been set up is unchanged. No GPU: the claim holds the token for three seconds and runs `true`.
add_test(NAME gpu_hold_queue COMMAND ${CMAKE_SOURCE_DIR}/tests/gpu_hold_queue_test.sh)
# engine#1639: the half of the survivor bound that a CPU-only box can drive. The bound itself fires only for a payload root
# wedged in uninterruptible sleep, which user space cannot create, so this covers the other half: a holder that released with
# a survivor must leave a record, and the NEXT holder must warn about it and clear it.
add_test(NAME gpu_hold_survivors COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_survivors_test.sh)
add_test(NAME gpu_hold_group
         COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_group_test.sh)
# engine#1609 follow-up: the resolution has THREE directory states and `gpu_hold_queue` above covers two of them
# (fleet state fully installed, and absent). The third -- the hold directory exists but gpu-queue does not, which is
# what a partially-run install or any `mkdir` of /var/lib/1bit-fleet leaves -- is where the queue and the token used to
# resolve under DIFFERENT bases, so two callers could each hold a token and both run GPU work. Asserts the two
# resolve under one base in all three states, plus that the script's two predicates are textually identical.
add_test(NAME gpu_hold_hold_dir COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_hold_dir_test.sh ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)

# The holder can PROVE it holds the ticket. `[ -e "$TOKEN" ]` is true whenever ANY lane holds the box, so a guard built
# on it passes exactly when starting work is most harmful - measured 2026-11-14, when a lane's runner served on the GPU
# for 40 s inside another lane's 45-minute hold. gpu-hold exports the exact token line it wrote (GPU_HOLD_TICKET) and the
# label, and this asserts the child sees both, on a sandboxed HOME.
add_test(NAME gpu_hold_child_identity COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_child_identity_test.sh ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)

# engine#2773: a token whose holder is gone must be reaped WHOEVER wrote it. reap_token() gated on `gpu-hold*`,
# and npu-serve-keeper holds the NPU token by design (npu-hold:22) -- so when the owner stopped that keeper the
# token it left behind was never reaped: measured 11-16, a ticket queued 246 s behind "npu-serve-keeper pid
# 298235" whose pid was already gone. Two arms: a dead foreign holder is reaped and the ticket taken; a LIVE
# foreign holder is left alone, so the fix cannot steal a live lane's token.
add_test(NAME gpu_hold_stale_token COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_stale_token_test.sh ${CMAKE_SOURCE_DIR}/scripts/gpu-hold)

# engine#2494 (guard-drift class): the guards in scripts/gpu-hold protect the box only once they are INSTALLED, and what
# runs is ~/.local/bin/gpu-hold -- a copy nothing re-installs on merge. Measured twice: "identical to engine main" after
# #2486 (11-15 05:52Z), then 16 h later the pre-#2538 copy with no take-time refusal at all (11-16 03:2xZ). The take line
# now names the copy by its sha256, so the log answers "which copy ran?" in one field. Two claims, no device.
add_test(NAME gpu_hold_script_id COMMAND bash ${CMAKE_SOURCE_DIR}/tests/gpu_hold_script_id_test.sh)

# docs/ci-runners.md's exit-code table is a contract (review of engine#2539): every "<script> exits/sets it" in a row
# must be backed by `exit <rc>` or `rc=<rc>` in that script, and every row must name an emitter.
add_test(NAME exit_code_table COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tests/exit_code_table_test.py ${CMAKE_SOURCE_DIR})

# CL-PRAGENT 2026-11-27: the PR-Agent model moved to the 1bit OS appliance (no systemd, box-hold instead of gpu-hold).
# Drives scripts/appliance/coder-llm-window with a fake `1bit serve` (which forks a llama-server grandchild) and a fake
# box-hold: no demand -> no ticket, demand -> one box-hold gpu ticket, idle and max hold close the window and kill the
# whole serve chain, stale demand or a low memory floor start no server. No device.
add_test(NAME coder_llm_window COMMAND bash ${CMAKE_SOURCE_DIR}/tests/coder_llm_window_test.sh
         ${CMAKE_SOURCE_DIR}/scripts/appliance/coder-llm-window)
set_tests_properties(coder_llm_window PROPERTIES SKIP_RETURN_CODE 77)   # 77 on a host with coder-llm.conf / busybox sleep

# scripts/appliance/box-hold (orchestrator-approved 2026-11-27): the appliance's device lock serves waiters IN ORDER (a
# bare flock let five later tickets overtake the coder-llm window in an hour). Stub jobs on a private BOX_HOLD_DIR:
# arrival order with no overlap, a SIGKILLed waiter skipped, rc 4 behind a holder and while still queued, rc and .who.
add_test(NAME box_hold_fifo COMMAND bash ${CMAKE_SOURCE_DIR}/tests/box_hold_fifo_test.sh ${CMAKE_SOURCE_DIR}/scripts/appliance/box-hold)

# box-hold v6 LANE RUNS (owner 2026-11-28: "give the box to ONE lane until its job is done"): the focus lane runs back
# to back with no queued cap, keeps the focus within the grace, hands over after the grace or its budget, and CI runs
# between its tickets; `box-hold focus` prints the state. Stub jobs on a private BOX_HOLD_DIR, no device.
add_test(NAME box_hold_lanes COMMAND bash ${CMAKE_SOURCE_DIR}/tests/box_hold_lanes_test.sh ${CMAKE_SOURCE_DIR}/scripts/appliance/box-hold)

# box-hold v7 SPLIT DEVICES (owner 2026-11-28), behind /etc/box-hold/split: switch absent = both locks; on = gpu/npu
# tickets take one lock each, one lane run per device, a 'both' ticket blocks new starts on both until it runs.
add_test(NAME box_hold_split COMMAND bash ${CMAKE_SOURCE_DIR}/tests/box_hold_split_test.sh ${CMAKE_SOURCE_DIR}/scripts/appliance/box-hold)

# box-hold STATUS (engine#4109): `box-hold status` is the holder/lane report under the name people reach for, and a bare or
# command-less invocation names the subcommands instead of saying only "no command". No device, private BOX_HOLD_DIR.
add_test(NAME box_hold_status COMMAND bash ${CMAKE_SOURCE_DIR}/tests/box_hold_status_test.sh ${CMAKE_SOURCE_DIR}/scripts/appliance/box-hold)

# scripts/appliance/50github-runner (the strixhalo-bench runner's boot script): HOME is the account's home, not the boot
# environment's / (2026-11-28: every hw-gate job failed in "Prepare the appliance runner"), and the running check is
# anchored to this runner's listener (the pr-agent runner's must not stop it). Stub sudo/pgrep, no runner.
add_test(NAME appliance_runner_init COMMAND bash ${CMAKE_SOURCE_DIR}/tests/appliance_runner_init_test.sh ${CMAKE_SOURCE_DIR}/scripts/appliance/50github-runner)

# box-hold RELEASE class (owner 2026-11-28, v2026.49): after CI, before every lane ticket; honoured only for cl-release-rel*
# labels or a listed lane's ticket carrying one of its issues (box-hold-release.conf). Stub jobs, no device.
add_test(NAME box_hold_release COMMAND bash ${CMAKE_SOURCE_DIR}/tests/box_hold_release_test.sh ${CMAKE_SOURCE_DIR}/scripts/appliance/box-hold)
# box-hold DAY0 class (owner 2026-12-04, day-0 model support): a launch's day-0 run queues as a release-class ticket;
# honoured only for labels saying day0 with an active launch's issue (box-hold-day0.conf). Stub jobs, no device.
add_test(NAME box_hold_day0 COMMAND bash ${CMAKE_SOURCE_DIR}/tests/box_hold_day0_test.sh ${CMAKE_SOURCE_DIR}/scripts/appliance/box-hold)
# box-hold is re-entrant for its own ticket: a nested call for held device(s) runs directly instead of queueing behind
# its own ticket, proven by ancestry, not the environment (release-check vulkan row, 2026-11-29). Stub jobs, no device.
add_test(NAME box_hold_reentrant COMMAND bash ${CMAKE_SOURCE_DIR}/tests/box_hold_reentrant_test.sh ${CMAKE_SOURCE_DIR}/scripts/appliance/box-hold)
