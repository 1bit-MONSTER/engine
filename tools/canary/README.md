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
Lemonade forks still merge and build against the newest upstream commits?**

It is read-only toward upstreams. It never changes a pin in this repository,
never pushes anywhere, and never opens an upstream issue or pull request. The
only persistent outputs are local files:

- `~/briefs/canary/YYYY-MM-DD.md` — the dated report (upstream SHAs, fork pins,
  merge base, fork delta, conflicts by file, new upstream commits touching files
  we patch, build rc, failing tests, CPU/HRX status)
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
   - merges the fork delta onto upstream in the throwaway tree. **Conflicts are
     listed by file with their unmerged status (`UU`, `UD`, `DU`, ...)** and
     stop that fork's build phase — this is the first signal.
3. On a clean merge:
   - **llama.cpp**: CPU configure/build with `LLAMA_BUILD_TESTS=ON` and the CPU
     `ctest` rows; failing rows already baselined in the engine's
     `tools/ci/ctest_known_fail.txt` are reported as `known` and do not fail the
     canary, only `new` failures do (`tests=0new/119(known=3)`); then an HRX
     configure/build (`GGML_HRX=ON`, pinned `hrx-system`) of `llama-server
     llama-bench llama-perplexity`. No device tests and no GPU ticket: v1 is
     compile/link for HRX.
   - **Lemonade**: configure/build `lemond`, `lemonade` and `cpp-ci-tests`, then
     `ctest -L '^cpp-ci$'` unit tests.
4. Removes the throwaway work tree before exit (unless `--keep-work` for
   debugging), writes the report/status/BACKLOG line, and exits 0 only when
   both forks merge, build and test cleanly.

## Running

```sh
# manual, quiet-hour style
~/lb/thermal-run.sh python3 tools/canary/nightly_canary.py --jobs 4

# user cron example (03:15 local); update the engine checkout before the run
15 3 * * * cd /data/dev/st-bpw/canary-repo && git fetch -q origin main && git reset -q --hard origin/main && /home/bcloud/lb/thermal-run.sh python3 tools/canary/nightly_canary.py --engine-ref HEAD --jobs 4 >> /home/bcloud/briefs/canary/cron.log 2>&1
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
- `--self-test`: pure-function checks of the conflict and JUnit parsers.

Exit codes: `0` clean, `1` conflicts/build/test failure, `2` cannot tell
(engine pins unreadable or invocation error), `77` skipped for disk floor.
