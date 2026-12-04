<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# The amdxdna patches this fleet's builds run (not upstream)

`third_party/xdna-driver` pins upstream `amd/xdna-driver` at **`5b5686e1a55a`** (2026-12-04, moved from `526c6081974e`; see
"Rebased onto 5b5686e1" below). Before that it pinned `526c6081974e` ("accel/amdxdna: honour a user-requested
partition start column"). That pin is **pre-fix** for four defects that each take the NPU down on this hardware, and
none of the fixes is upstream, so **a module built from the pin alone has none of them**:

0001 and 0002 are what the c22/c23 images run. 0004 and 0005 are the recovery pair the box and the c25 candidate run on
top of them (`0008` and `0009` in `~/briefs/TKERNEL-74-STATE.md`'s numbering). 0006 and 0007 are carried but **deliberately not installed**: they fix the imported-dma-buf execution failure
(engine#812) and loading them is the owner's call, so their row says so rather than implying a shipped fix.

0003 is the partition fix, and it is **measured on strixhalo since 2026-11-05 06:26** — but as `0011v2` on the kernel lane's tree, i.e. the build
`349FDC99CADC56900E0249A`, not as the form in this directory (see its row and the fingerprint table). It touches
`aie2_solver.c`, `aie2_solver.h` and `aie2_ctx.c` only, so it applies on top of any of the TDR series and does not depend
on which one is loaded.

| # | patch | fixes | where it is measured |
|---|---|---|---|
| 0001 | `accel/amdxdna: fix the bo_invalid_list use-after-free at close` (4 files, +48/−4) | a client that closes while a BO sits on `client->bo_invalid_list` frees the client and leaves the BO linked into it → `kernel BUG at lib/list_debug.c:32` in `amdxdna_hmm_invalidate` | the 2026-11-04 01:48 panic on strixhalo; shipped since ~03:0x; **#971** carries the image-side half of shipping it |
| 0002 | `accel/amdxdna: recover the array after a TDR` (5 files, +91/−19) | a TDR restart gated on a condition a fully-wedged context never satisfies, so `aie2_hwctx_restart()` fails `-22` and every later request hangs until a reboot | provocation run 2026-11-04 10:48–10:50 on the loaded build: the recovery branch executes, the NPU is power-cycled, the array answers again **with no reboot**; **#1005** |
| 0003 | `accel/amdxdna: never share an array partition between two clients` (3 files, +23/−2) | the solver marks every partition `exclusive = false` ("always set exclusive to false for now"), so a second *client* with no free column range is handed the *same* columns as a live one (`nshared++`) and its configuration takes the array out from under the first: every client then wedges (`614`, `DPU PC 0xffffffff`). The patch records the owning client in `alloc_requests.owner` and only shares a partition between contexts of the same client — the per-op route that holds one context per design keeps working, a second process is refused | measured 2026-11-05: the **wedge**, shipped c24 payload under `npu-hold` — two clients that had each dispatched once shared `Partition Index 0, Columns [0..7]` and the next dispatch wedged 3/3 sequential and 3/3 concurrent (fabric's rows, `/home/bcloud/briefs/THRX-FABRIC-STATE.md`), while one client was clean in every row (1 000–3 408 positions) and a second serve that never dispatched was clean too; and the **fix**, as `0011v2` in `349FDC99CADC56900E0249A`, installed 06:26 — second client refused `code 102` while the holder kept its 1 099-chunk row (`~/lb/k74-ab/proof-0011-20261105-062629`), refusal not a lockout (partition released when the holder exits, `proof2-0011-20261105-063413`), one process with 2 contexts PASS 2/2 (`multictx-*`), the ZR1 per-op route creating **8** contexts and answering 200 (pi-onebp, engine#1084 comment 6655813656), single-client throughput unchanged (5/5 rows, median 82.37 tok/s) and 0 TDRs / power-cycles / latches across the day's tickets. A **per-context** version was measured first and refused the second context of one client's multi-context route (3/3) — that is why the unit is the client, not the context. **The file in this directory is the measured change**: applying it to the kernel lane's tree (0007+0008+0009+0010) and rebuilding reproduces `srcversion 349FDC99CADC56900E0249A` exactly — the build the rows above ran on — so this is byte-equivalent to the patch that was proven, not just the same idea. **It is also what the c26 image ships**: the module on the c26 artifact (`amdxdna.ko`,
`srcversion EE1F36A2B9BA294CE11AD80`, sha256 `3c040833…`) has all **40 content sections byte-identical** to a build of this
directory's `0001+0002+0003+0004+0005` (checked 2026-11-05 with `objcopy --only-section` per section, `.signature` excluded) —
only the signature and the ELF container layout differ, which is what signing does. So the shipping board driver is
reproducible from this directory rather than from a scratch tree **It is also the fix for the long-context reading of
engine#1051** (the 2026-11-04 per-block-count wedge at position 635 ran beside other clients on a pre-0003 module): on
`EE1F36A2…` (2026-11-06) one client ran 300-2 150 positions in both context routes with 0 TDRs (8/8), and the pre-0003
two-client shape (3/3 wedges on `646FFC30…`) now refuses the second client `code 102`, 0 TDRs, sequential and concurrent
(`docs/npu.md`, *Two streams on one NPU*) |
| 0004 | `accel/amdxdna: two TDR-recovery outcomes are not failures` (2 files, +36/−7) | 0002's recovery counted two non-failures as failures, and either one latched `hw_dead` (every later context refused `-ENODEV` until reload): a **throttled** power-cycle (`-EBUSY` inside `AIE2_HW_RESET_MIN_INTERVAL_MS`, two TDRs in 60 s were enough) and a **closing** context (`aie2_hwctx_restart()` `-ENODEV` for a context whose heap address is gone, now `-ESRCH` + `rarg.skipped`) | the kernel lane's `0008`; rebuilt from these files it is `6483D31718A008B3602114E`, the module installed at 23:2x on 2026-11-04; the two TDR-recovery proofs in `TKERNEL-74-STATE.md` ran on it |
| 0005 | `accel/amdxdna: check the power-cycle throttle before touching any context` (1 file, +20) | 0004 stops the throttle being counted at the reset call, but the recovery still ran both context walks — stopping every context and restarting it against an array that was never power-cycled, which sets `rarg.failed` and latches `hw_dead` through the other path. Check the throttle first and return having touched nothing | the kernel lane's `0009`; 0004+0005 is the `0007+0008+0009` shipping stack, and the fleet's live record shows the branch executing 32× with **0 latches** (`TKERNEL-74-STATE.md`, 2026-11-05 03:45) |
| 0006 | `accel/amdxdna: don't invalidate an imported dma-buf BO at mmap time` (1 file, +10/−31) — **carried, NOT installed, owner-gated** | `amdxdna_insert_pages()` marked an imported dma-buf BO's mapping invalid right after `dma_buf_mmap()`, which put it on `client->bo_invalid_list`; that list is drained client-wide by `amdxdna_populate_range()` → `hmm_range_fault()`, which cannot fault a mapping the exporter created, so the *next* submit of the process returned `-EFAULT` for every job — including a fresh context's admission. Imported BOs are left alone (their population is the exporter's); `amdxdna_mark_mapp_invalid()` loses its last caller and goes with it | measured 2026-11-02 on 0.18.0: import + map succeed, then `kernel_queue_create()` fails `0x30000000E` (EFAULT) and the client stays poisoned — engine#812, CTS cases in `FACTS-libamdf.md` §9; **the fix has never been loaded** (`/lib/modules` untouched, no `modprobe`, no parameter changed). Re-measured 2026-11-06 on the module the c26 image ships (`EE1F36A2B9BA294CE11AD80`): CTS binding **7/7 PASSED**, and of the 13 execution arms 4 pass / **9 fail**, all 8 `ImportedBacking/*` arms at `kernel_queue_create` with `aie2_cmd_submit: Populate ranges failed, ret -14` in dmesg while the registered-pages control passes — i.e. the array is fine and the import is what is refused. `tests/npu_import_contract.sh` is that pairing as a test (`ONEBIT_IMPORT_CONTRACT=advertised` is its acceptance form: red on this module, green on one carrying the pair) |
| 0007 | `accel/amdxdna: don't re-invalidate imported dma-buf BOs from the mmu notifier` (2 files, +13/−7) — **carried, NOT installed, owner-gated** | the same marking was applied again by `amdxdna_hmm_invalidate()`, so any real invalidation of that range (the exporter calling `unmap_mapping_range()` while it evicts) re-poisoned the client. Skips the marking for imported BOs and keeps the sequence update plus the `MMU_NOTIFY_UNMAP` cleanup for them | same measurement; the kept half is why this is not simply "return early" |

| 0008 (dropped on 5b5686e1, upstream `d11056b`; row kept as history) | `accel/amdxdna: a dying context must not fail the device resume` (2 files, +33/−4) | `aie2_hwctx_resume_cb()` failed the whole walk on the `-ESRCH` that `aie2_hwctx_restart()` returns for a context whose heap address is gone (a client closing while the device is runtime-suspended), and `aie2_hw_resume()` then `break`s out of the **client** loop: every context of every later client stayed destroyed with no firmware context at all, and `pm_runtime_resume_and_get()` reported failure for a resume that had in fact started the hardware, so `amdxdna_pm_resume_get()` called `pm_runtime_set_suspended()` on a started device | the c29 take's own log: `amdxdna_pm_resume_get: Resume failed: -3` then `amdxdna_drm_close: Resume failed (-3), pid 11374 restore data not reclaimed`, followed immediately by `device is already started` — the resume ran, the dying context made it report failure (engine#1051) |
| 0009 | `accel/amdxdna: keep the array awake while a context exists` (1 file, +35/−0) | a runtime suspend destroys every firmware context and the resume recreates them; on this platform a recreated context is created and host-buffer-mapped with the same messages, the same fw ctx id and the same address, `aie2_hwctx_restart()` returns 0 — and its first dispatch still never reaches the DPU (`DPU PC 0xffffffff`, `TXN OP ID 0xffffffff`, `timed out sub command 0`), after which the array wedges until a power-cycle. Take a runtime-PM usage reference for the life of each hw_context (`pm_runtime_get_noresume()` in `aie2_hwctx_init()`, released with `pm_runtime_put_autosuspend()` in `aie2_hwctx_fini()`), so the array cannot enter that state under any client; a device with no contexts still autosuspends at 5 s | the engine#1051 ladder on strixhalo 2026-11-06: **3/3 wedge** with `power/control=auto` on the shipping module, each log showing `Destroyed fw ctx 15` → suspend → `Created fw ctx 15` + host buffer → `restarted, ret 0` → wedge, while the same request into a context created after the resume succeeded and XRT's own validate passed 5/5 across resumes. This is the driver-level form of the c30 keep-awake policy, so it protects every client, not only the payload that polls GET_INFO |
| 0010 (dropped on 5b5686e1, upstream `0c697fc`; row kept as history) | `accel/amdxdna: a context that failed to restart stays paused` (2 files, +16/−3) | `aie2_hwctx_restart()` called `aie2_hwctx_job_unpause()` from its shared `out:` label, so a context whose restart had just **failed** was unpaused anyway, and `aie2_tdr_resume_hwctx()` logged it as restarted either way: the queue then drained onto a `fw_ctx_id` firmware no longer has, and the only visible symptom is an NPU that says it recovered and then silently stops answering (engine#1750). The unpause now happens only on success. **What this does NOT deliver** (engine#1855): `aie2_hwctx_fini()` still calls `aie2_hwctx_job_unpause()` unconditionally -- this patch touches one call site, not fini -- and `aie2_hwctx_job_unpause()` *runs* the parked jobs (`list_del` + `aie2_job_run`) rather than failing them, so a failed context's parked jobs are executed at teardown. That is strictly better than draining them onto a `fw_ctx_id` firmware no longer has, but it is not the clean, attributable failure this row used to claim: the residual is a context whose restart failed doing work at destroy time. Failing those jobs is a second patch, not a doc change: it is `0013`, which also replaces this patch's "stays paused" outcome on the failure path. One change fixes both callers — the TDR resume callback and `aie2_hwctx_resume_cb()` on the pm-resume path, which had the same defect; `aie2_hwctx_init()` keeps its own unpause and is untouched | **carried, NOT measured** — no TDR run yet, and the issue's own first question (does firmware reject a command on a destroyed `fw_ctx_id` cleanly?) is the run that would settle bug vs robustness smell. Verified here instead: it applies **on top of `0001`–`0009`** (`git apply --check` against the series result) and **conflicts on the bare pin**, so it must be applied in series order; and the module **compiles** against `7.4.0-rc1-1bit`'s build tree (`amdxdna.ko`, 14,033,392 B, 0 errors, `aie2_ctx.o` and `aie2_tdr.o` rebuilt), never loaded — `/lib/modules` untouched, no `modprobe`, no parameter changed |
| 0011 | `accel/amdxdna: document trusted mailbox ring geometry and drop the power-of-two check` (1 file, +7/−5) — **carried, NOT installed** | `xdna_mailbox_start_channel()` refused any channel whose firmware-supplied `rb_size` was not a power of two (`-EINVAL`), which turns a ring geometry AMD's signed firmware handed us into a channel that cannot start at all. Upstream drops the check and documents that the geometry, `rb_start_addr` and `rb_size` come from signed firmware and are trusted by design | **carried, NOT measured** — no run has needed a non-power-of-two ring here, so this is a port of an upstream decision rather than a fix we have watched. Verified: the file is the upstream change unmodified, and it `git apply --check`s **both** on the bare pin (`526c6081`) and on top of `0001`–`0010`, so it is order-independent in the series. Never loaded: `/lib/modules` untouched, no `modprobe`, no parameter changed |
| 0012 (dropped on 5b5686e1, upstream `318d514`; row kept as history) | `accel/amdxdna: Reject device heap BO when dev_mem_size is not set` (1 file, +5) — **carried, NOT installed** | a heap-BO request on a device with no heap hit a `WARN_ON` and a bogus alignment test instead of one quiet refusal; upstream returns `-EOPNOTSUPP` from the allocation path. Ours warns today (`amdxdna_gem.c`), so this removes a warning from a hot path rather than changing behaviour anyone has depended on | **carried, NOT measured** — the warn path has not been hit on this box in the fleet's runs. Verified the same way: unmodified upstream change, applies on the bare pin and on `0001`–`0011`. Not loaded |
| 0013 (reduced on 5b5686e1 to the logging; see "Rebased onto 5b5686e1"; row kept as history) | `accel/amdxdna: a context that failed to restart fails its jobs` (2 files, +47/−12) — **carried, NOT installed** | the half of engine#1750 that `0010` left (engine#1855). Read at the pin: `aie2_destroy_context()` clears the context's mailbox channel, `aie2_create_context()` sets it only on success, and `aie2_job_run()` already fails a job on a context with no channel (`-ENODEV` on its fence, signalled, freed). So after `0010` two cases were still wrong. (1) A restart that fails **after** the create succeeded (map host buffer, add heap, config CU) left a firmware context and a started channel with no host buffer or CU configuration, and `aie2_hwctx_fini()`, which unpauses unconditionally, ran the parked jobs on it at close. (2) In every failure case a parked job was never failed: its submitter waited until its own timeout or until close. On failure the patch destroys the firmware context again (a no-op when the create itself failed) and then unpauses, so the parked jobs and every later submission on that context fail with `-ENODEV` at once through the driver's existing path, and nothing is sent to a context firmware lacks or has half of. The failure is logged once at error level by `aie2_hwctx_restart()` itself (context name, error, teardown result, parked-job count), so the device-resume path, which logged nothing, is covered as well as the TDR path. Unchanged: `-ESRCH` for a context that is being torn down (`0004`, `0008` key on it), and the TDR resume callback returning 0 for every context | **carried, NOT measured on the NPU** — no TDR has been provoked against it, and it has never been loaded (`/lib/modules` untouched, no `modprobe`). Verified without the device: `tests/amdxdna_restart_test.sh` (ctest `amdxdna_restart`) applies the whole series to the pin and runs the patched `aie2_hwctx_restart()` / `aie2_hwctx_job_unpause()` text in a user-space harness with stubbed callees — 13 of its 26 checks fail on `0001`–`0012` and all pass with `0013`; and the module **compiles** against `7.4.0-rc1-1bit`'s build tree with `0001`–`0013` applied (`amdxdna.ko` 14,038,208 B, 0 errors, 0 warnings). The harness proves the control flow, not what firmware does with a destroy request on a half-built context: that is the TDR run |
| 0014 | `accel/amdxdna: temporal_only module parameter (default unchanged)` (1 file, +14/−1) — **carried, NOT installed; enabling it is the orchestrator's call** (engine#3318) | on firmware protocol >= 6.12 the NPU4/NPU5 feature table sets `AIE2_TEMPORAL_ONLY`, and `aie2_alloc_resource()` then makes every hardware context a full-array partition at column 0 whatever `num_tiles` it asked for, so two processes can never use the NPU at once (the second is refused by `0003`). `temporal_only` (int, 0400): `-1` follows the feature table (**default: the module behaves exactly as before**), `0` places each context on its own naturally aligned column range (two 4-column models side by side), `1` always full array. `0003`'s owner check is kept: a second client gets a *free disjoint* range, never another client's tiles. Switching it on is a modprobe.d line (`options amdxdna temporal_only=0`), not a rebuild | **measured as the fork commit, not as this file**: the same logic is `1bit-MONSTER/xdna-driver` `pin/ca385d85-1bit` `3449dd8d` (the old strixhalo dev box, firmware 1.1.2.65): two processes on columns [0..3] + [4..7] exact, 1.26-1.37x vs serial on 8 columns (2026-11-15); 1 h two-process 4+4 soak 37/37 rounds, ~1.95 M launches, 0 fault/timeout lines, median 1.52x combined (2026-11-16); production there with the default (-1) byte-identical smoke. This port onto the pin + `0001`-`0009` (2026-11-22, lane cl-npuconc): applies on `0001`-`0009` and in series order on `0001`-`0013` with the test-only patch still applying (`tests/amdxdna_restart_test.sh` ok); compiles against `7.4.0-rc1-1bit`'s headers (the `linux-headers-7.4.0-rc1-1bit_7.4.0~rc1-1` deb), 0 errors, 0 warnings. **Never loaded** on the appliance: `/lib/modules` untouched, no `modprobe`, no parameter changed. The parameter is declared next to `aie2_alloc_resource()` rather than after `tdr_timeout_ms` (where the fork has it) so the test-only patch, which adds its parameters there, still applies |

**Numbering note (2026-11-06):** the kernel lane's `~/briefs/TKERNEL-74-STATE.md` uses its own series names
(`0007`-`0012`) for what is `0004`/`0005`/`0003` here. The numbers in *this* directory are the ones the install order and
the fingerprint table use. The engine#1051 pair added on 2026-11-06 is `0008` (resume: a dying context must not fail the
device resume) and `0009` (runtime PM: no suspend under a live context) — those two exist only in this numbering.

They are a **series** — apply them in numeric order against `526c6081`. Applying them to a clean checkout of the pin
reproduces, byte for byte, the sources each shipped build was built from (checked by `cmp` over every
`drivers/accel/amdxdna/*.c` and `*.h`), and rebuilding that tree reproduces that build's fingerprint — see
*Expected fingerprints* below.

**`0010` and `0013` are outside that reproduced set.** A tree carrying either reproduces **no** shipped fingerprint, because nothing
has been built from them for a box: they are carried and unmeasured (see their rows), so a fingerprint comparison including them must fail
and that failure is the honest result. `0001`–`0009` remain the set whose rebuild matches a shipped build.

## Rebased onto 5b5686e1 (2026-12-04)

The pin moved 117 commits (65 in `drivers/accel/amdxdna`: AIE4 suspend/runtime-PM, job drain, restart-failure handling). Every
patch was re-applied and re-read against the new code, not just made to apply:

| patch | on 5b5686e1 |
|---|---|
| 0001 | **rebased**: upstream now keeps the client on `client_list` until its contexts are destroyed and handles `MMU_NOTIFY_UNMAP` in its own branch; the unconditional `synchronize_srcu()` and the `dying` guard are added on top of that structure |
| 0002 | **rebased** (3-way clean); upstream's TDR recovery is now `aie2_tdr_dead_fw_recover_all()` |
| 0003 | applies unchanged |
| 0004 | **rebased** |
| 0005 | **rebased**: the throttle check lands at the top of the renamed `aie2_tdr_dead_fw_recover_all()` |
| 0006, 0007 | **rebased** (carried, not installed): 0007's guard sits in upstream's non-UNMAP branch, which is the only one that marks a BO invalid |
| 0008 | **dropped, upstream**: `d11056b` ("handle aie2 context restart failures on resume") makes `aie2_hwctx_resume_cb()` return 0 on a failed restart while firmware answers, and `aie2_hw_resume()` stops only when the management channel is lost |
| 0009 | **rebased**: still needed on AIE2 (upstream's runtime-PM work is AIE4-only); the `pm_runtime_get_noresume()` sits after every error path of `aie2_hwctx_init()` |
| 0010 | **dropped, upstream**: `0c697fc` destroys the firmware context of a failed restart, and the shared `out:` label then unpauses, so `aie2_job_run()` fails the parked jobs with `-ENODEV` |
| 0011 | applies (carried, not installed) |
| 0012 | **dropped, upstream**: `318d514` is this exact change |
| 0013 | **reduced** to the logging upstream lacks: a failed restart is logged at error level with the context's name, not as "restarted" (`tests/amdxdna_restart_test.sh`: all behavioural checks pass on upstream's code; the six logging checks need this) |
| 0014 | applies |

`scripts/build-amdxdna.sh` builds `0001 0002 0004 0005 0003 0009` (+ `0014` with `--temporal-only`); `0008` is gone from it.
Built on ryzen against the `7.4.0-rc4-1bit` headers deb with `MODULE_VER_STR='2.21.0_20261204,5b5686e1a55a7d63f3d75b0382af7ea18225fae8'`,
0 warnings, 0 errors:

| build | srcversion |
|---|---|
| 5b5686e1 + 0001 0002 0004 0005 0003 0009 (the shipped series) | `C5C601B32AB6BD4B4D16109` |
| the same + 0014 (MOK-signed; staged on strixhalo 2026-12-04, loaded at the next boot) | `6CD75286FAA3FE066FD4F01` |
| 5b5686e1 + all numbered patches 0001-0014 in order (compile check of the carried ones) | `134CFACBDE1E2FA50627396` |

**Still to do before merge (the rule under "When the pin moves"):** the 0002 provocation on the loaded module (a TDR must
power-cycle the NPU and the array must answer afterwards). The fingerprint table further down records the 526c6081-era builds.

## Building, signing, installing, loading

`KERNEL_VER` is the kernel the module is for; a new kernel means a new build, and a module built for a different kernel
will not load (vermagic). Build through the driver's own `modules` target, not `make -C <kdir> M=…` directly: it
generates `config_kernel.h` by feature-testing the target kernel, and that step needs `ARCH`.

```sh
git clone https://github.com/amd/xdna-driver && cd xdna-driver
git checkout 5b5686e1a55a                                  # the engine's pin (526c6081974e before 2026-12-04)
git apply <engine>/third_party/patches/amdxdna/0001-*.patch # order matters
git apply <engine>/third_party/patches/amdxdna/0002-*.patch
git apply <engine>/third_party/patches/amdxdna/0004-*.patch
git apply <engine>/third_party/patches/amdxdna/0005-*.patch
git apply <engine>/third_party/patches/amdxdna/0003-*.patch # a candidate, order does not matter
git apply <engine>/third_party/patches/amdxdna/0009-*.patch # runtime PM: no suspend under a live context (engine#1051)
# optional, engine#3318: the temporal_only parameter (default -1 = unchanged); 0014 applies on top of 0009
# git apply <engine>/third_party/patches/amdxdna/0014-*.patch

make -C drivers/accel/amdxdna modules ARCH=x86_64 KERNEL_VER=$(uname -r) \
     MODULE_VER_STR='2.21.0_20261204,5b5686e1a55a7d63f3d75b0382af7ea18225fae8'
```

(At the 526c6081 pin the recipe also applied `0008` and used `MODULE_VER_STR='2.21.0_20261104,526c6081974ea4f0f7dd22329186c5d6adb8fad5'`;
the fingerprint table below is from those builds.)

`MODULE_VER_STR` is optional (the driver defaults it to `<version>_<today>,<HEAD>`), but it is what makes the built
module's fingerprint comparable with the table below, because `srcversion` hashes the built module's contents and the
version string is part of them — a rebuild of *identical sources* with a different string came out at
`1184D9F60CB1099D47420E9` when measured on 2026-11-04, so a srcversion mismatch on its own does not mean the patches
are missing. Check the source with `cmp`/`git diff`, and the fingerprint with the same string.

**To reproduce the *carried* fingerprint row** (`…+0006+0007` → `336751493A77C50DE0B50F7`) rather than the one the fleet
runs, apply the pair after `0003` and rebuild with the same `MODULE_VER_STR` — this is the compile proof, **not** an
install path (see *What this directory deliberately does not install*):

```sh
git apply <engine>/third_party/patches/amdxdna/0006-*.patch   # #812 pair: carried, owner-gated
git apply <engine>/third_party/patches/amdxdna/0007-*.patch
```


Under Secure Boot the module must be signed before it can load (`MOK-Kernel` here; the MOK must already be enrolled):

```sh
cp drivers/accel/amdxdna/amdxdna.ko /tmp/amdxdna.signed.ko
sudo /lib/modules/$KERNEL_VER/build/scripts/sign-file sha256 \
     /var/lib/shim-signed/mok/MOK-Kernel.priv /var/lib/shim-signed/mok/MOK-Kernel.pem /tmp/amdxdna.signed.ko
modinfo -F signer /tmp/amdxdna.signed.ko                    # must name the enrolled key

sudo cp -n /lib/modules/$KERNEL_VER/updates/amdxdna.ko /lib/modules/$KERNEL_VER/updates/amdxdna.ko.bak-$(date +%Y%m%d)
sudo modprobe -r amdxdna                                   # requires the NPU to be free: take an npu-hold ticket first
sudo install -m 644 /tmp/amdxdna.signed.ko /lib/modules/$KERNEL_VER/updates/amdxdna.ko
sudo depmod -a $KERNEL_VER && sudo modprobe amdxdna
```

**Regenerate the initramfs, or the next reboot undoes the install.** On 2026-11-04 this box installed 0002 at 10:23 and
then booted the *pre-patch* module for three reboots, because `/boot/initrd.img-$KERNEL_VER` still carried the old
`updates/amdxdna.ko` and the boot load takes the initramfs copy over the file in `/lib/modules/`. `modinfo -n`, `lsmod`
and `modinfo -F srcversion` all reported the file and none of them could see it.

```sh
sudo update-initramfs -u -k $KERNEL_VER
```

## Expected fingerprints

`srcversion` is what to assert, because it is a property of the built module rather than of the file sitting next to it.
All values below were produced on strixhalo against the `7.4.0-rc1-1bit` headers, with
`MODULE_VER_STR='2.21.0_20261104,526c6081974ea4f0f7dd22329186c5d6adb8fad5'`:

| build | `srcversion` |
|---|---|
| pin + 0001 | `EBC78CDA6FD7F3F6E824064` |
| pin + 0001 + 0002 (what the box and the c22/c23 images run) | `56AB94758C18FEEC838D18C` |
| pin + 0001 + 0002 + 0004 (the `0007+0008` intermediate) | `6483D31718A008B3602114E` |
| pin + 0001 + 0002 + 0004 + 0005 (the `0007+0008+0009` shipping stack) | `BBE1E5F0EE7A5FB235CA811` |
| pin + 0001 + 0002 + 0003 | `FA680E5F8334570CA318449` |
| pin + 0001 + 0002 + 0003 + 0004 + 0005 (shipping stack + the partition fix) — **this is the c26 image's driver**: its 40 content sections are byte-identical to the signed module on the artifact | `EE1F36A2B9BA294CE11AD80` |
| pin + 0001 + 0002 + 0003 + 0004 + 0005 + 0006 + 0007 (the above + the #812 pair, compile-proven, not installed) | `336751493A77C50DE0B50F7` |
| pin + 0001 + 0002 + 0003 + 0004 + 0005 + 0008 (**the shipped stack + #1051's resume fix, built 2026-11-06**) | `F77B98053D0D680105B251F` |
| pin + … + 00008 only (#1051 resume half) | `F77B98053D0D680105B251F` |
| pin + … + 0008 + 0009 (both #1051 halves, built 2026-11-06) | `F87D0BDF248067862F83BA3` |
| pin + … + 0008 + 0009 + 0014 (the c35 appliance's driver + the `temporal_only` parameter; built 2026-11-22 on ryzen against the `7.4.0-rc1-1bit` headers deb, same `MODULE_VER_STR`; the same tree without 0014 rebuilt to `F87D0BDF…` exactly; not installed) | `00B1A6B6F10B530FDD17CCF` |
| *(not buildable from this directory alone)* `0007+0008+0009+0010` + the partition fix — the build that measured it on strixhalo. **Reproduced from these files**: applying `0003` to that tree instead of the scratch `0011v2` delta rebuilds to the same srcversion | `349FDC99CADC56900E0249A` |

Every row above was produced by building the files in this directory, not inferred. `56AB94758C18FEEC838D18C` is
`cat /sys/module/amdxdna/srcversion` on the box that ran that build from 2026-11-04 10:23; `6483D31718A008B3602114E` is
the module pi-kernel-74 installed at 23:2x the same night; `BBE1E5F0EE7A5FB235CA811` is the recovery stack the box and
the c25 candidate run. `349FDC99CADC56900E0249A` is the only row here that cannot be rebuilt from this directory, because it carries the
0010 debugfs test hook (`0007+0008+0009+0010`) plus `0011v2`; it is listed because it is the build the partition rows above
were measured on. `646FFC305CAFF8F9BD736FF` is the same stack without the partition fix, and `169C46E2BB5F58ADCD5C1EB` is the
**per-context** version that was rolled back after it was measured refusing the second context of a single client's
multi-context route.

**Check the loaded module, never the file:**

```sh
cat /sys/module/amdxdna/srcversion                 # what the kernel is running
modinfo -F srcversion /lib/modules/$KERNEL_VER/updates/amdxdna.ko   # what is on disk — can differ, see above
```

A build that comes out at the pin's own srcversion, or at a value that is not in the table, means either the patches
were not applied or the version string differed — check both. An image whose zdrv carries a different `amdxdna.ko`
than the module tested on the board means the board tested something nobody measured.

## When the pin moves

`.github/workflows/bump-xdna.yml` moves the submodule by hand, and a move invalidates this series: re-apply the patches,
rebuild, re-run the 0002 provocation (a TDR must power-cycle the NPU and the array must answer afterwards), and update
the table above before the new pin is merged. `git apply --3way` is the sane way to see whether upstream moved under
a hunk.

The kernel's own in-tree `amdxdna` (kernel 7.4-rc1 and later) is a **rewrite**, not this driver: nothing here applies to
it, and it carries neither fix.

## What this directory deliberately does not install

The **#812 pair (0006, 0007)** is carried and compile-proven but never loaded: the owner decides whether the imported-dma-buf
execution path is enabled, and the runtime proof is the owner's run (`FACTS-libamdf.md` §9 has the failure it fixes). No image
may pick them up until that word exists.

The acceptance is written down as a test rather than as this paragraph: `tests/npu_import_contract.sh` (CTest
`npu_import_contract`) reads the advertised capability from the pinned libamdf, runs the imported-backing CTS arms plus
the registered-pages control, and keys the expected result on the loaded module's `srcversion` against the fingerprint
table above — so a module that is nobody's measured build is reported, not assumed. `ONEBIT_IMPORT_CONTRACT=advertised` is
the gate form: on this directory's pair it must be green, and on a driver without it the run fails naming this directory.

To load the pair (owner's call; strixhalo, 2026-11-06): the module built from the pin + `0001..0007` for
`7.4.0-rc1-1bit` reports `336751493A77C50DE0B50F7`, and the install has to sign it, `depmod`, and **`update-initramfs`** —
the initramfs copy is what boots (2026-11-04: three reboots on the old module without that step).

**`0014` (temporal_only)** is carried with its default (`-1`), which is the shipped behaviour. Installing a module that carries
it, and later the `options amdxdna temporal_only=0` line that turns spatial partitions on, are separate steps, and each one
needs the orchestrator's go (engine#3318). The owner approved the path on 2026-11-16 in this order: the parameter into the
production driver with the default unchanged; then the engine side (4-column sealed models, one context per model, half-NPU
placement behind a flag); then a 1 h serve test with two real models before the line is set. Until the module is installed,
a stage with `0014` is a different fingerprint (`00B1A6B6…`), and vm-check/g3-probe have to be told the one they expect.

## Reading what a recovery did: `tools/amdxdna_tdr_report.py`

The driver logs every step of a TDR recovery, and `tools/amdxdna_tdr_report.py` turns the kernel log into the counts
per module load: timeouts detected, power-cycle recoveries, throttled recoveries, skipped contexts, **failed restarts**
(context, error, the step that failed, and whether the module failed the parked jobs, i.e. carries `0013`), whether the
array latched, and refused context creates by error. It reads `journalctl -k -b` or saved logs, opens no device, and
`--fail-on-failed-restart` makes it a check.

The record on strixhalo with the module the fleet runs (`F87D0BDF248067862F83BA3`, pin + `0001`-`0009`), one boot,
2026-11-08 23:11 to 2026-11-10 17:40 AST, under the fleet's normal load:

```
$ python3 tools/amdxdna_tdr_report.py
module load 1: driver 0.18.0 (2636 amdxdna lines)
  timeouts detected        26
  power-cycle recoveries   18
  throttled                8
  skipped contexts         4
  failed restarts          0
  latched (reload needed)  0
  context creates refused  767 (ret -19 x767)
```

So in 18 real recoveries no context restart failed: the path `0010` and `0013` change (engine#1750) was not reached
once. That says how often it happens here, not what firmware does when it does.

## The test-only patch, and the run that would measure `0010`/`0013`

`test-only/restart-fault-injection.patch` is **not part of the series**. It is outside the numbered files, so
`scripts/mk-kernel-packages.sh` (which takes patches by number) and the series loop in `tests/amdxdna_restart_test.sh`
never pick it up; that test checks both that it still applies on top of the series and that no numbered patch carries
`TEST ONLY` code. It adds two module parameters that make `aie2_hwctx_restart()` fail on request, before or after the
firmware context is created, because a real restart failure needs firmware to refuse a message and cannot be arranged
from user space.

Verified without the device: applies on `0001`-`0013`; the module compiles against `7.4.0-rc1-1bit`
(`amdxdna.ko` 14,045,256 B, `srcversion 57DF58D0185B9D6E0397B6F`, 0 errors, 0 warnings; `modinfo` lists both
parameters). **Never loaded.**

The run, which needs a module load and is therefore the owner's:

1. Build pin + `0001`-`0013` + the test-only patch (`make -C drivers/accel/amdxdna ARCH=x86`), load it on a box nobody
   else is using the array on.
2. Start one client that keeps a context open and submits (any `npu-hold` serve).
3. `echo 1 > /sys/module/amdxdna/parameters/restart_inject_count`, then `echo 2 > .../restart_inject_step`
   (2 = after the create, the case that left a half-built firmware context), and provoke one recovery (the kernel
   lane's `tdr_test` hook, or a real timeout).
4. `python3 tools/amdxdna_tdr_report.py`. Expected with `0013`: one failed restart, with
   `firmware context taken away (teardown ret 0), N parked job(s) failed with -ENODEV`, and the client's pending
   requests returning at once instead of at their own timeout. `teardown ret` is the answer to the question engine#1750
   put first: whether firmware accepts a destroy for a context it has only half of. The array then latches (a failed
   restart in a recovery latches `hw_dead` by design), so reload the shipping module afterwards.
5. Repeat with `restart_inject_step` 1 (create failed: no firmware context to take away).

## What this directory deliberately does not carry

The **0010 debugfs test hook** (`debugfs/accel/<pci fn>/tdr_test`, root-only, commands `recover` / `throttle` /
`throttle_recover`). It is inert unless written and it is what made the throttled-recovery branch provable on demand, but
the fleet decision of 2026-11-05 00:49 was that a shipping image must not carry a debugfs file that can power-cycle the
array: the kernel lane rebuilds a `0009`-only module for c25, and strixhalo keeps the hook for testing. A build that
reproduces `646FFC305CAFF8F9BD736FF` (`0007+0008+0009+0010`) therefore cannot be made from this directory; the hook's own
patch is in `~/briefs/TKERNEL-74-STATE.md`'s list.
