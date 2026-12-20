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
# Patch stack replay

`tools/patchstack/` is the repo-resident home of the per-fork **patch stack**
and the replay logic consumed by the nightly canary.  It splits each fork's
delta from a chosen upstream base into short, ordered, one-topic patch slices,
then replays those slices onto a new upstream commit and reports which topics
are clean, need a three-way rebase, have already landed upstream, or conflict.

It is **read-only toward upstreams**: nothing is pushed, no upstream branch is
opened, and no engine pin is changed.  All work happens in a throwaway detached
worktree and is removed on exit.  Replay continues after a conflict (the
conflicting topic is reset) so a workflow-only conflict cannot hide code-topic
results.

## Contents

- `patchstack.py` — manifest validator, patch exporter, tree-equality proof,
  and topic-by-topic replay/report.
- `manifests/lemonade.json` — Lemonade fork delta on upstream release
  `v2026.51.5` (`f4080ebd4060f9fc0688336a6572a0db40c0acd6`), fork ref
  `a14683cd56337a4854a54806cdbdde2b4bc52c23`, engine pin
  `e6998351632608e81deafab067792fea6fdda4d3`; 9 topics, 126 files.
- `manifests/llama.cpp.json` — llama.cpp fork delta on merge base
  `1579b02545274244eb159d204218d8dfab37baf0`, fork ref
  `e4e9fc057c9b24238acf605fdccb2bfc39e83b8c`, engine pin
  `f8c98e95ae6af8000438c7426fba969b26ee97c9`; **18 topics**, 1,166 no-renames
  paths (1149 default rename paths).  The CI-workflow delta (`.github/**`) is
  its own first topic so its upstream conflicts cannot mask code topics; it is
  marked `replay: false` (stale upstream `.github` snapshot frozen at upstream
  `6f3c0a790`, only `ce0ed9aec` after that and already upstream) so it stays in
  the tree proof but replay reports it as `dropped` instead of reverting
  upstream CI.
  The former `03-hrx-backend-cpp` is split into `03-hrx-backend-cpp` (our
  backend) and `04-hrx-upstream-glue` (vendored upstream snapshot + glue); the
  former `07-generic-llama-ggml` is split into `08-generic-ggml-llama-fixes`
  (37 generic files that replay clean on upstream `a5377922`),
  `09-fork-quant-types`, `10-hrx-load-and-page-cache`,
  `11-model-feature-hooks`, `12-server-multi-instance`, and
  `13-generic-rebase-and-drops` (per UPSTREAM-PLAN.md §6.7). The former
  `08-fork-model-features` (topic 14) is split by module into
  `14-fork-model-families`, `15-qwen4exp-dflash-model-hooks`,
  `16-inkling-and-other-model-hooks`, and `17-mtmd-model-fixes`; the
  onebit-MTP/kvshare files move to `12-server-multi-instance`, loop-adapter
  moves to `11-model-feature-hooks`, and `15-docs-and-benchmarks` renumbers to
  `18-docs-and-benchmarks` (per §6.7.7). The former `06-generic-test-harness`
  (topic 07) is split per §6.7.4: the 23 generic harness files stay in
  `07-generic-test-harness`, the HRX test runner moves to `05-hrx-tests`, fork
  quant tests/fixtures to `09-fork-quant-types`, server/MTP/speculative tests
  to `12-server-multi-instance`, model/load fixtures to `14`, qwen MTP
  converters to `15`, and inkling/server-component tests to `16`.
- `manifests/lemonade.lock.json`, `manifests/llama.cpp.lock.json` — regenerated
  patch SHA-256/patch-id table and tree-equality proof for the pinned refs.
- `patches/lemonade/*.patch` — **generated data, evidence only; do not
  hand-edit**: the exported proof artifact for the small Lemonade stack
  (1.0 MB).  **The manifest + pinned base/fork commit SHAs are the source of
  truth**; `patchstack.py export` regenerates these patches byte-identically.
  llama.cpp patches are **not committed** (40.7 MB total); they regenerate from
  `manifests/llama.cpp.json`.

## Manifest format (`patchstack/v1`)

```json
{
  "schema": "patchstack/v1",
  "name": "lemonade",
  "upstream": "lemonade-sdk/lemonade",
  "fork": "1bit-MONSTER/lemonade",
  "base": "f4080ebd4060f9fc0688336a6572a0db40c0acd6",
  "base_name": "v2026.51.5",
  "fork_ref": "a14683cd56337a4854a54806cdbdde2b4bc52c23",
  "fork_branch": "main",
  "engine_pin": "e6998351632608e81deafab067792fea6fdda4d3",
  "ignore_whitespace": true,
  "notes": "optional provenance / split notes",
  "topics": [
    {
      "id": "01-generic-server-fixes",
      "order": 1,
      "classification": "generic",
      "files": ["src/cpp/...", "test/cpp/..."],
      "deps": [],
      "tests": ["test/cpp/..."],
      "replay": true,
      "pr": {"slug": "lemonade-generic-server-fixes", "title": "...", "split_required": false},
      "notes": "Path-sliced; hunk-split shared files before filing upstream."
    }
  ]
}
```

- `files` is an **explicit, sorted, disjoint** list of changed paths.  Use
  `git diff --no-renames --name-only -z base fork_ref` as the coverage set:
  renames contribute both old and new paths.  `validate` rejects missing,
  extra, or duplicate files.
- Topic ids are `NN-name` in replay order (`order` must equal list position).
- `classification` is one of `generic`, `backend-only`, `feature-candidate`,
  `project-only`, `mixed`, `already-upstream` (for any future split).  Only
  `generic` topics are candidates for standalone upstream PRs; `mixed` topics
  must be hunk-split first.
- `pr` is future upstream-PR metadata, not an instruction to file anything.
- `replay` (optional, default `true`) may be `false` for a topic that must stay in
  the manifest/tree proof but must **not** be replayed onto upstream — e.g. a
  stale upstream snapshot that a fork merge kept, so replaying it would revert
  upstream work. `validate`, `export` and `verify` still include the topic;
  `replay` reports it as `dropped` (with its `notes` as the note) and skips it
  without counting a conflict. Do not mark genuinely landed changes here — let
  replay detect them as `landed-upstream`.
- `ignore_whitespace` (default `true`) passes `--ignore-whitespace` to
  `git apply`; Lemonade's mixed CRLF baseline needed it for topic 08.
- Patches are always generated with
  `git diff --no-renames --binary --full-index <base> <fork_ref> -- <topic.files>`.
  A modified file shared between two topics is a known split point; keep it in
  one path-sliced topic in the first cut and split by hunk in the upstream PR
  series.  `verify` proves the **tree**, not per-hunk semantic cleanliness.

### Topic order and dependencies

- **Lemonade** (from upstream release tag): `01-generic-server-fixes` →
  `02-hold-api` → `03-hrx-backend` → `04-onebit-backend` →
  `05-onebit-core-and-router` → `06-catalog-and-proofs` → `07-app-ui` →
  `08-docs-tests-ci` → `09-docs-and-rest`.  Shared files that need hunk splits:
  `router.cpp`, `api_route.cpp`, `CMakeLists.txt`, `backend_versions.json`,
  `defaults.json`, `server_models.json`, docs/tests.  Generic PR order is one
  fix per PR (#82/#84/#85/#41/#57/#37/#39), not one PR for topic 01.
- **llama.cpp**: `01-ci-workflows` (`.github/**`, isolated) →
  `02-hrx-loom-kernels` (`.loom`) → `03-hrx-backend-cpp` (our HRX C++) →
  `04-hrx-upstream-glue` (vendored upstream snapshot + glue) →
  `05-hrx-tests` → `06-generic-build-windows` →
  `07-generic-test-harness` → `08-generic-ggml-llama-fixes` (generic clean) →
  `09-fork-quant-types` → `10-hrx-load-and-page-cache` →
  `11-model-feature-hooks` → `12-server-multi-instance` →
  `13-generic-rebase-and-drops` → `14-fork-model-families` →
  `15-qwen4exp-dflash-model-hooks` → `16-inkling-and-other-model-hooks` →
  `17-mtmd-model-fixes` → `18-docs-and-benchmarks`.
  Plan §6 topics `08-already-upstream-backports` and `09-merge-sync-history`
  are commit-history classifications, not path slices: replay flags topics
  that became empty/landed upstream, and merge commits are not in the file
  delta.  Generic fixes must be hunk-split per fix before upstream PRs; HRX
  backend/kernels and custom model features stay fork/owner-gated.

## Commands

```sh
# 1. validate exact path coverage
python3 tools/patchstack/patchstack.py validate \
  --manifest tools/patchstack/manifests/lemonade.json --repo /data/dev/lemonade

# 2. regenerate patches (not required to be committed; deterministic)
python3 tools/patchstack/patchstack.py export \
  --manifest tools/patchstack/manifests/lemonade.json --repo /data/dev/lemonade \
  --out <dir> [--topic 01-generic-server-fixes]

# 3. prove exported stack tree == fork tree (hard gate)
python3 tools/patchstack/patchstack.py verify \
  --manifest tools/patchstack/manifests/lemonade.json --repo /data/dev/lemonade \
  --work-dir <empty-dir> [--out <dir>]

# 4. replay topics on a new upstream commit and report
python3 tools/patchstack/patchstack.py replay \
  --manifest tools/patchstack/manifests/lemonade.json --repo <throwaway repo> \
  --upstream-ref <upstream SHA/ref> --work-dir <empty-dir> \
  [--patches-dir <dir>] [--report-json <file>] [--report-md <file>] [--fail-fast]
```

`replay` exits 0 when it completes a report (conflicts are data in the report,
not a script failure); `patchstack.py` exits 2 on invocation/manifest/IO errors.

### Replay statuses

- **`clean`** — direct `git apply --check` succeeded on current upstream tree;
  applied and committed in the throwaway tree.
- **`rebased`** — direct apply failed but `git apply --3way --index` applied;
  committed with `[stack] <id>` message.
- **`landed-upstream`** — the change is already present (reverse apply check
  succeeds, or applying produces no staged changes); dropped from the replayed
  stack and listed for the next manifest refresh.
- **`dropped`** — the topic is marked `replay: false` in the manifest; it stays
  in the manifest/tree proof (`validate`/`export`/`verify`) but replay does not
  apply it and does not count a conflict.  `--fail-fast` does not turn it into
  `blocked`.
- **`conflict`** — neither direct nor three-way apply succeeded; tree is reset
  and the report lists conflict files (from unmerged index entries and/or
  `git apply` error lines), direct error, and three-way error.  Replay
  continues to the next independent topic by default; `--fail-fast` marks
  subsequent topics `blocked`.
- **`blocked` / `error`** — skipped after an earlier conflict (`--fail-fast`),
  or patch generation failure.

### Exit codes

- `validate`, `export`, `verify`: `0` on success; `2` on invocation, manifest,
  git or tree-proof failure.
- `replay`: `0` when the report was written — **conflicts/errors are data in
  the report, not a script failure**. Pass `--fail-on-conflict` to make
  `conflict`/`blocked`/`error` exit `1` instead; `2` still means the report
  could not be produced.
- `--fail-fast` stops applying after the first conflict and marks remaining
  topics `blocked`; by default replay continues past conflicts.

### Report format (`patchstack-report/v1`)

The JSON report has top-level `schema`, `generated_at`, `manifest`, `upstream`,
`fork`, `base`, `fork_ref`, `upstream_ref`, `summary` (`topics`, `clean`,
`rebased`, `landed-upstream`, `conflict`, `blocked`, `error`), and `topics[]`
with `id`, `order`, `classification`, `deps`, `files`, `tests`, `pr`, `status`,
`patch_sha256`, `patch_id`, `patch_bytes`, `conflict_files`, `error`, optional
`direct_error`, and `commit` for clean/rebased topics.  The Markdown report is
a compact table for `~/briefs/canary/YYYY-MM-DD.md`.

### Canary integration

The nightly canary (`tools/canary/nightly_canary.py`, engine PR #4658) reads
`tools/patchstack/manifests/<fork>.json` and fetches the manifest `base` and
`fork_ref` commits read-only into its throwaway repo.  At #4658 it embeds its
own `replay_patchstack` implementation rather than invoking `patchstack.py`;
both consume the same `patchstack/v1` manifest and regenerate the same
path-sliced patches, so there is no lane-directory dependency.  Status mapping
between the two vocabularies:

| `patchstack.py` report | canary (`#4658`) status | meaning |
|---|---|---|
| `clean` | `clean` | direct `git apply` exact |
| `rebased` | `fuzz` | GNU patch fuzz or 3-way apply without conflict |
| `landed-upstream` | `empty` | change already present / dropped |
| `conflict` | `conflict` | did not apply; conflict files listed |

A `landed-upstream` topic is a candidate to drop from the next manifest refresh
(after the corresponding upstream PR is merged by the human submitter); a
`conflict` topic is a rebase item, not an upstream issue.  The canary keeps its
own full-delta merge report for context; the per-topic report is the actionable
signal.  `patchstack.py` is the standalone verifier/CLI (including `verify` and
`replay --report-json`); if the canary is switched to call it later, the JSON
shape is documented above.

## Current proofs (2026-12-19)

- Lemonade: 126 files, 9 topics; exported stack tree
  `19cd34f5c0727313d442dc8069c56a9ab8b4367e` equals fork tree
  (`verify` rc 0; 1,028,492 patch bytes total); replay on upstream main
  `71cf0135` gives clean=3, rebased=3, conflict=3.
- llama.cpp: 1,166 no-renames paths, 15 topics; exported stack index tree
  `b6b3e25e67a8b3ae24d37f5e61c735ffa710859a` equals fork tree
  (`verify` rc 0; 40,714,162 patch bytes total, patches not committed);
  replay on upstream `a5377922` gives clean=3 (02-hrx-loom-kernels,
  04-hrx-upstream-glue, 08-generic-ggml-llama-fixes), rebased=3
  (05-hrx-tests, 06-generic-build-windows, 10-hrx-load-and-page-cache),
  conflict=9 (01, 03, 07, 09, 11, 12, 13, 14, 15; replay continues past each
  conflict).

## Tests

```sh
python3 -m unittest tools/patchstack/tests/test_patchstack.py
# ctest -R '^patchstack_self$'
```

The test creates a tiny temporary git repo; it does not touch the network,
upstreams, or the engine pin. It is registered in `CMakeLists.txt` as
`patchstack_self`.
