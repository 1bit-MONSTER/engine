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
# Nightly upstream canary

`nightly_canary.py` answers one question every night: **do our llama.cpp and
Lemonade patch stacks still apply, build and pass their CPU tests against the
newest upstream commits?** The plain fork merge is still measured and reported
as one conflict-count line, but the build runs on the replayed patch stack.

It is read-only toward upstreams. It never changes a pin in this repository,
never pushes anywhere, and never opens an upstream issue or pull request. The
only persistent outputs are local files:

- `~/briefs/canary/YYYY-MM-DD.md` — the dated report (upstream SHAs, fork pins,
  patch-stack base/fork refs, per-topic replay status, plain-merge conflict
  count, new upstream commits touching patched files, build rc, failing tests,
  CPU/HRX status)
- `~/briefs/canary/STATUS.md` — one status line for the latest pass, also echoed
  to stdout and appended to `~/briefs/canary/status.log`
- `~/fleet/BACKLOG.md` — on a new failure set, one appended
  `[st-bpw canary YYYY-MM-DD]` line (append-only under a lock; never rewrites
  the shared ledger); failures are backlog items, not GitHub issues

## What it does

1. Reads the `third_party/llama.cpp`, `third_party/lemonade` and
   `third_party/hrx-system` gitlinks from the engine checkout (`--engine-ref`,
   default `HEAD`).
2. For **llama.cpp** and **Lemonade** separately:
   - fetches the fork pinned commit and the newest upstream commit
     (`ggml-org/llama.cpp master`, `lemonade-sdk/lemonade main`) into a
     throwaway repository (`--filter=blob:none`; no trees are kept);
   - computes the merge base, fork delta files, and the new upstream commits
     that touch any of those files;
   - reads the patch-stack manifest from the engine ref
     (`tools/patchstack/manifests/lemonade.json`, and `llama.cpp.json` when
     present; see `tools/patchstack/README.md`). If a manifest exists, the
     fork's base/fork-ref commits are fetched and each topic is regenerated as
     `git diff --no-renames --binary --full-index <base> <fork_ref> -- <files>`
     and replayed in order onto upstream HEAD:
     - `clean` — exact `git apply`;
     - `fuzz` — GNU patch with fuzz/offset, or a conflict-free 3-way apply;
     - `empty` — reverse-apply succeeds (the topic already landed upstream);
     - `conflict` — neither applies; the conflicting files are listed and the
       topic is skipped, while later topics continue to apply.
     The report states the applied and left-out topics so a red build/test is
     attributable, and each topic row carries its regenerated patch sha256.
     Because the replay/LKG tree is `fork_ref^{tree}`, the report prints the
     engine gitlink pin and the manifest `fork_ref` separately with their
     ahead/behind relation (and notes when they differ; the replay tree is not
     the shipped pin).
     The plain merge of the fork pin onto upstream is measured too, but only
     as one summary conflict-count line (never a build gate).
     The canary embeds this replay (it needs the applied tree to build); the
     `tools/patchstack/patchstack.py` tool remains the manifest validator,
     patch exporter and manual replay/verify tool. Its status names map to the
     report as `clean` -> `clean`, `rebased` -> `fuzz`, `landed-upstream` ->
     `empty`, `conflict` -> `conflict`.
   - without a manifest (until one is committed) the fallback is the old plain
     merge; conflicts are listed by file with unmerged status and stop the
     build phase.
3. Build/test basis:
   - if **no topic conflicts** on newest upstream, build/test the applied
     newest-upstream tree;
   - if any topic **conflicts**, do not build the partial newest tree; instead
     replay the full **last-known-good** topic set on the manifest `base`
     (the tree-proven `fork_ref` tree), build/test that, and report the
     conflicting newest-upstream topics/files as the **gap** (the topic table
     still shows the newest conflicts; the status line carries
     `basis=last-known-good`).  A conflict is still a reported failure/gap, but
     it no longer zeroes the build/test signal.
4. On the chosen tree (or clean plain merge):
   - **llama.cpp**: CPU configure/build with `LLAMA_BUILD_TESTS=ON` and the CPU
     `ctest` rows; failing rows already baselined in the engine's
     `tools/ci/ctest_known_fail.txt` are reported as `known` and do not fail the
     canary, only `new` failures do (`tests=0new/119(known=3)`); then an HRX
     configure/build (`GGML_HRX=ON`, pinned `hrx-system`) of `llama-server
     llama-bench llama-perplexity`. No device tests and no GPU ticket: v1 is
     compile/link for HRX.
   - **Lemonade**: configure/build `lemond`, `lemonade` and `cpp-ci-tests`, then
     `ctest -L '^cpp-ci$'` unit tests.
   - Any skipped (left-out) patch topic is named in the report/status and
     failure summary so a red build/test is attributable; with conflicts the
     build runs on the last-known-good tree and the newest conflict set is
     named as the gap.
5. Removes the throwaway work tree before exit (unless `--keep-work` for
   debugging), writes the report/status/BACKLOG line, and exits 0 only when
   both forks merge, build and test cleanly.

## Running

```sh
# manual, quiet-hour style
~/lb/thermal-run.sh python3 tools/canary/nightly_canary.py --jobs 4

# user cron example (03:15 local); the timer runs the merged script from main
15 3 * * * git -C /data/dev/st-bpw/canary-repo fetch -q origin main && git -C /data/dev/st-bpw/canary-repo reset -q --hard origin/main && /home/bcloud/lb/thermal-run.sh python3 /data/dev/st-bpw/canary-repo/tools/canary/nightly_canary.py --engine-repo /data/dev/st-bpw/canary-repo --engine-ref origin/main --work-dir /data/dev/st-bpw/canary-work --report-dir /home/bcloud/briefs/canary --backlog /home/bcloud/fleet/BACKLOG.md --jobs 4 >> /home/bcloud/briefs/canary/cron.log 2>&1
```

Options worth knowing:

- `--work-dir DIR` (or `CANARY_WORK_DIR`): where the throwaway repo/build
  trees go; default is a `canary-work` sibling of the engine repo. Point it at
  `/data` so the `/data` free-space floor is what is checked.
- `--disk-floor-gb` / `--disk-headroom-gb` (default 150 / 6): before starting,
  the script refuses when the filesystem holding the work dir has less than
  floor + headroom free; it writes a `SKIP disk` status (exit 77).
- `--no-backlog` / `--backlog PATH`: control the BACKLOG.md failure line.
- `--report-dir DIR`: output directory (default `~/briefs/canary`).
- `--keep-work`: leave the throwaway trees for inspection (debug only).
- `--lemonade-manifest PATH` / `--llama-manifest PATH`: local manifest
  overrides for validating replay before the manifest PR lands (defaults are
  read from `--engine-ref:tools/patchstack/manifests/<fork>.json`).
- `--self-test`: pure-function checks of the conflict and JUnit parsers.

Exit codes: `0` clean, `1` patch-stack conflict/build/test failure, `2` cannot tell
(engine pins unreadable or invocation error), `77` skipped for disk floor.
