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
# Before you ask for a merge

Every command below, all host-side, none needing a device or a build. Every one of them answers a question that
`mergeable=true`, a green CI tick and a careful read of your own diff do not.

Run them from the repository root on the branch you are about to hand over.

**`scripts/pre-pr-checks.sh` runs every command in the table below**, one line each (`--base <ref>` for the registration check, `--tree-only` to drop the two rows that read the whole open-PR set — this is what the `pre_pr_checks_tree` ctest row runs, so a duplicate PR opened by one lane cannot red every other lane's job — `--list` to see the
commands; a check that cannot run says `skip` and why — `77` (cannot run here) or `2` (cannot tell, e.g. the loss
checks in a shallow clone — counted separately as "could not be told", never as a skip), both named in the summary with
the tool's own reason; a row whose own invocation is wrong
still fails, and an unresolvable `--base` is a usage error rather than a skip — except under
**`--base-optional`**, which exists for an automated run in a checkout with no history: `actions/checkout` at its default
depth fetches one ref, so `origin/main` does not resolve and the four `--base` rows are reported as `cannot-tell` (with
their own lines, counted in "could not be told") while the rows that read files and the index still run. A person who
mistypes a ref still gets the usage error; nothing gets it by accident (engine#3131).

**Which rows can answer `2`** (measured in a `--depth 1` clone and in an orphan-root tree, 2026-11-21):
`registration_loss_check` and `guard_loss_check` (the shallow-clone guard), `branch_stale_check` (`no merge base for … ()`),
and `registry_loss_check` (`registry/significant.json missing on one side - cannot tell`). A missing registry file and a
missing merge base are the same cannot-tell here and are counted the same way. `pr_branch_stale_check` under `--advisory`
converts its own cannot-tell to `77`, so it reports as a skip rather than in this counter — and `doc_section_loss_check`
answers `2` under the same conditions but is **not** a row of this runner (`--list` does not name it).
So `could not be told: 3` on a `--depth 1` tree is the guards working, not a breakage; on a full clone it means the merge
base is missing (unrelated histories), which is a different thing and also not this PR's fault. One further check is an **author's check**, true or false exactly once — when you add a page — so it is not in the runner, and the section
below says why. The table's order is the runner's order: cheapest and most common first, and last the checks that need a revision (`--base`) or a fetched tree.

| command | red means |
|---|---|
| `python3 tools/copyright.py --check` | a file has no notice, or has two |
| `python3 tools/ci/notice_covers_deps.py --check` | a dependency that is fetched and compiled into the binary is not named in `NOTICE` |
| `python3 tools/ci/duplicate_fixes_check.py --gate` | two open PRs name one issue and neither is declared in `tools/ci/duplicate_fixes_allow.txt` — a legitimate **half** (a fix plus its arm) must be declared there, with its reason; this is the script's only network row, so it **skips** (77) rather than failing when it cannot tell |
| `python3 tools/ci/tests_referenced_check.py` | a test, tool self-test or python test exists that nothing runs |
| `python3 tools/ci/ci_targets_check.py --check` | a CI row names a target or path that does not exist |
| `python3 tools/ci/tmp_path_check.py --check` | a new `/tmp` or `/dev/shm` path, where builds and dumps belong under `~/wt` or `~/.cache/scratch-*` |
| `python3 tools/ci/hw_gate_ops_row_check.py --check` | the `ops` row in `scripts/hw-gate.sh` disagrees with its synthetic logs -- a failed case must outrank a skipped op (the known-gap branch once returned PASS without looking at the failure in the same log, and that window opens the moment the pin passes fork `946fd513ca`), a run that executed no case must be an infra SKIP, and an op that ran no case must be a named known gap or a fail |
| `python3 tools/ci/conflict_marker_check.py --check` | a merge-conflict marker committed at the start of a line -- #2625 shipped `<<<<<<< HEAD` inside a ```bash block and the page stopped rendering, and nothing read it back |
| `python3 tools/ci/submodule_pin_check.py --check` | a submodule's checkout is not the commit the tree pins (outside CI an off-pin lane worktree is a named notice, not a red row; CI and `--require-pins` fail it) |
| `python3 tools/ci/file_create_check.py --check` | a new `fopen(..., "w"/"a")` or `std::ofstream` in the tree's C/C++ — CodeQL's `cpp/world-writable-file-creation`, the rule the q4nx writers tripped (#4213): 0666 and a followed symlink on a file 1bit was asked to write. The two ways out are the 0600 opener (`forward/include/file_create.h`) or a `// file-create-ok: <reason>` at the site |
| `python3 tools/ci/vacuous_test_check.py --check` | a `tests/*.sh` that **defines** its assertion helpers and calls none of them — the shape #4266 merged, where the row printed `all arms ok` with `fails=0` for `/bin/true`. `vacuity-ok: <reason>` opts out |
| `python3 tools/ci/pr_gitlink_title_check.py --check --base origin/main` | the diff moves a submodule gitlink and the PR title does not declare it — an accidental `git submodule update` and a deliberate pin are the same one-line `160000 -> 160000` diff, so the title (`pins:`, `deps:` or `Bump`) is what records the intent (#4283 and #4285 both merged an undeclared bump); answers cannot-tell (2), never green, when a gitlink moved and there is no title to judge |
| `python3 tools/ci/lemonade_pin_check.py --check` | `config/lemonade-pin.json` (the README's "Lemonade embedded" badge) does not name the fork commit `third_party/lemonade` pins -- a Lemonade bump that forgot the file |
| `python3 tools/ci/loom_pin_check.py --check --no-installed` | the Loom toolchain pin's three facts disagree -- `config/loom.config` records a commit, a version and a model catalog, and nothing generic reads a version file (LOOM-GPU-SWITCH L5, engine#3160); answers cannot-tell when no local clone carries the pin, and `--no-installed` keeps the row a claim about the tree: which Loom venv a lane happens to have on PATH is not another lane's defect |
| `python3 tools/ci/loom_coverage_check.py --check --advisory` | which shipped GPU models have a Loom card, and on which quant -- the Loom switch moves one model at a time, so this is its plan (engine#3156). ADVISORY: being uncovered is the state of the world rather than this PR's defect, so it prints the map and stays green; answers cannot-tell when the card trees are absent |
| `python3 tools/lemonade_coverage.py --check` | Lemonade advertises a `loom` or `llamacpp-hrx` entry whose GGUF declares an architecture our llama.cpp does not build, or a catalogue refresh landed one: the snapshot (`registry/lemonade-catalogue.json`) and the recorded baseline (`registry/lemonade-coverage.json`) disagree. Offline, two committed files, no network |
| `python3 tools/ci/cmake_configure_check.py --check` | `CMakeLists.txt` no longer configures -- CI's Configure step would fail, and no text check can see a line that starts correctly and ends wrong |
| `python3 tools/ci/arch_drift_check.py --check` | an upstream llama.cpp architecture the pinned loader does not accept, or an accepted architecture upstream dropped, that `registry/arch-drift-ack.json` does not explain (or a ledger entry that no longer drifts). Offline against the committed `registry/upstream-architectures.json`; the message names the architecture and the count ([model-coverage.md](model-coverage.md)) |
| `python3 tools/ci/registration_loss_check.py --check --base origin/main` | your branch would drop rows `main` has |
| `python3 tools/ci/registry_loss_check.py --base origin/main` | a reviewed class, a `coverage` counter or a test's mention of a class that the base has is gone at the merge, not only at the endpoint (engine#2385, #2391) |
| `python3 tools/ci/branch_stale_check.py --base origin/main` | the merge with the base conflicts, or would not keep a base change the branch never touched; a branch that is only behind gets a note (the merge keeps the base's copy, but the branch's tests ran on the older one) (engine#2398, #2410) |
| `python3 tools/ci/guard_loss_check.py --check --base origin/main` | a guard-shaped line was deleted and its identifiers appear nowhere at head (a refusal or an assert silently removed) |
| `python3 tools/ci/ctest_row_name_check.py --check --base origin/main` | a ctest row **name** the branch adds is already registered at the base tip, so Configure will stop with `add_test given test NAME … which already exists` on the branch that rebased second (engine#3223). A row **rewritten in place** is not a duplicate (the diff's `-` side is subtracted, engine#3018); 2 when the clone is shallow, the base cannot be read, or either registration sits inside an `if()` block (engine#2989) |
| `python3 tools/ci/hip_f16_audit.py --find .` | a HIP add-on kernel accumulates in f16, or the gpu-kernels tree is not at the pinned commit; `skip` (the audit did NOT run) when there is no tree: set `GPU_KERNELS_DIR` to a checkout at the pin |
| `python3 tools/ci/kernel_id_selftest.py --check --find .` | gpu-kernels' own kernel-id self-test (the four fixtures that pin the id reader) failed, or the tree has no `tools/check-kernel-ids.py`. **skipped (77)** when there is no `$GPU_KERNELS_DIR` and no `third_party/gpu-kernels` |
| `python3 tools/ci/tool_selftest_wired_check.py` | a tool that carries a self-test and is named by neither `CMakeLists.txt` nor this list: nothing runs its arms, so they rot quietly (72 tools carry one; ten were unwired when this row was added) |
| `python3 tools/hf_release_check.py --self-test` | the publishing gate's checker ([docs/publishing-gate.md](publishing-gate.md)) lost an arm: a licence obligation, a broken `base_model` chain, a missing GGUF recipe, a missing Loom card, a missing measured row, or a sweet spot with no ladder. Offline; the live audit (`--json`, one repo id per row) needs `HF_TOKEN` and runs per release, not per PR |
| `python3 tools/hf_release_check.py --check-registry` | every row of `registry/quality-runs.json` has a `run` that resolves to a reader-visible file: a missing or git-ignored evidence log (`.gitignore` has `*.log`) fails the registry, not only the per-card gate. Offline |
| `python3 tools/hf2gguf/top1_agree.py --self-test` | the conversion accuracy gate ([docs/convert-hf.md](convert-hf.md)) lost an arm: the reference pass no longer runs before the comparison one, the bar stops being inclusive at 99.5 %, a run that could not measure stops reading as "0 % agreement", or the worst chunk stops being the minimum rather than the first |
| `python3 tools/ci/pr_branch_stale_check.py --advisory` | an open PR whose branch is behind `main` and whose **merge deletes lines `main` gained** since it was cut: the page shows a clean additive diff against the merge-base while the merge removes a day's work. Advisory here because it scans the whole open-PR set -- one lane's stale branch must not block another lane's gate; cannot-tell answers 77 (a skip), never 0 |
| `python3 tools/ci/pr_conflict_check.py --advisory` | the current branch's PR is **CONFLICTING** (or `mergeStateStatus=DIRTY`), or **BLOCKED** by an unresolved review thread. A conflicted PR gets **no run at all** -- GitHub builds the merge commit before dispatching, so the check list is empty and reads like "not started" rather than "impossible"; rebase before judging CI. `BLOCKED` is the other silence: `protect-main` sets `required_review_thread_resolution: true`, so one open conversation refuses the merge while every check stays green -- the row names the threads (`path:line author: text`) and says who resolves them. BLOCKED with no thread behind it returns cannot-tell rather than a guess. Advisory (1 prints and stays green; cannot-tell -> 77), and `--tree-only` drops it like the other open-PR rows |
| `git grep -l -F "$(basename <your new page>)" -- '*.md'` | nothing links to the page you just added — measured tonight: 45 docs, one with no inbound link, and it was the page whose whole subject is pre-merge checks |

Two more, for the moments they are for:

| command | when |
|---|---|
| `python3 tools/ci/conflict_triage.py . <their-branch>` | before resolving a merge with many conflicted files: it classifies them by kind (content, add/add, mod/del, rename) from the index, which text tools cannot see in a file whose conflict has no markers |
| `python3 tools/ci/hrx_f16_narrowing.py --check --root <tree with the .loom corpus>` | when the change could touch f32→f16 narrowing; it lists every body that narrows |

## A page nothing links to is a page nobody runs

`docs/pre-pr-checks.md` had no inbound link from any other `.md` for two hours after it merged: it was reachable only by knowing
its name. A new page is a claim that someone should read it, and the only mechanical half of that claim is a link — so before you
open the PR, grep for your own page's name and see someone else's file come back:

    git grep -l -F "$(basename docs/your-new-page.md)" -- '*.md'

Empty output means the page exists for whoever already knows about it, which is nobody.

**Why this one is not in `scripts/pre-pr-checks.sh`**: that runner is a loop over `python3` tools that carry their own self-tests,
and a repo-wide form of this check is a new tool for an invariant that measures **1 today — this page** — and 0 once engine#2350
adds its inbound link. That is the strongest argument for it being an author's step rather than a gate: **the number it reports is a
property of the tree at that moment, not of your change** — it flips from 1 to 0 when a *different* PR merges, which is not a
statement about anything the author did. What the author's own command answers is: does the page I am adding have a way in. Prefer the link from the page a reader is
already on when they need yours — here `CONTRIBUTING.md`, under the rules the page operationalises — rather than from an index
nobody opens.

## A private pin (`config/*.config`) is the one bump CI cannot check

One of these files pins a **private** repository; it is the one whose bumps need evidence (gpu-kernels was the second until
2026-11-29, when the owner made it public under Apache-2.0):

| file | `repo=` | private? |
|---|---|---|
| `config/npu-runtime.config` | `1bit-MONSTER/1bit-MONSTER` | **yes** (`gh api repos/… --jq .private` → `true`) |
| `config/gpu-kernels.config` | `1bit-MONSTER/gpu-kernels` | no, **public** since 2026-11-29 (its private history: `gpu-kernels-private`) |

The other two are **not** private pins, and assuming otherwise sends a reader looking for evidence that does not exist:
`config/llama-mirror-hold.config` holds a **bare sha** — which commit the mirror is held at, a decision rather than a fetched
pin — and `config/hrx-toolchain.config` names a **public** index (`index=https://nightly.repo.amd.com/rocm/whl-next/`, fetched by
`scripts/fetch-rocm-sdk.sh`).
`ONEBIT_GPU_PRIVATE` or `gpu-kernels` — so a green `build` on a pin bump proves the engine configures and builds *without* that
dependency and says nothing about the commit the pin names. `tools/check_pins.py` does not help either: it compares **submodule
gitlinks**, not `config/*.config` shas.

Three commands are the evidence, and they are cheap enough to run before merge (a fetched private pin was 3.4 MB and 1.4 s):

```bash
git ls-remote https://github.com/1bit-MONSTER/<repo>.git refs/heads/main     # note the tip
git fetch <repo> <tip> && git merge-base --is-ancestor <pinned> <tip>        # rc 0: the pin is still on the branch
bash scripts/fetch-private.sh config/<the>.config ~/.cache/scratch-<lane>/pin # rc 0, HEAD == the pinned sha,
                                                                             # both require= paths present
git -C ~/.cache/scratch-<lane>/pin diff --stat <the previous pin>..HEAD       # what the range actually contains
```

**The first check is reachability, not equality, and the difference is the whole point.** A pin is *normally behind* the tip —
`main` moves after the pin is taken — so "the pinned sha IS the advertised tip" flags almost every correct pin. Measured on the
gpu-kernels bump merged on 2026-11-13: the tip was `b0ed206` and the *previous, healthy* pin was `eb0f3839`, two commits behind and
still an ancestor, which `fetch-private.sh` checks out without complaint. What the check is *for* is a pin that no longer exists —
a force-push — so the test is `merge-base --is-ancestor`, and a pin that equals the tip is worth a second look for the opposite
reason (the branch moved after review).

Run the first two **from the branch that changes the pin**: `fetch-private.sh` reads the config out of the *working tree*, so the
same command in a checkout of an older commit fetches the older pin and returns **rc 0** — indistinguishable output, wrong answer.

That third command is the one a reviewer needs. A pin range is not "the fixes I named": measured on engine#2316,
`fd69590c..b0ed206` was **ten commits**, of which two were the f16-range fixes the PR closed, one was #572's routed GEMM, and the
rest were **two new ~400-line kernels, a new refusal path and an id renumbering**. A body that says "three fixes" asks a reviewer
to accept eight things they were not told about.

## Why the merge-base one is not the same as "it merges"

A PR's diff is computed against its **merge base**. If `main` moved under you, every row another lane landed shows in your
diff as a removal, and a resolution that takes your side deletes it. Measured three times on 2026-11-11/12: `main-whisper-tool`
(#2183) was five commits behind and its diff removed 48 of `main`'s 429 registrations, two rows of which had been merged the
same day; #2091's naive resolution would have dropped eight `policy_verdict` references; and one of this lane's own branches
carried an already-merged commit for the same reason.

`registration_loss_check` separates the three states, so its message is actionable rather than alarming:

- **rows deleted by your branch** (present at the merge base, absent at your head) — a merge honours the deletion; say in the
  commit message that you meant it;
- **stale and conflicting** — the risky combination: the conflict sits in a file full of other lanes' rows, and taking your
  side drops them; rebase and keep every row `main` has;
- **stale and clean** — behind, not destructive: the merge keeps `main`'s rows. Rebase when convenient.

### The same thing read from the reviewer's side: a stale branch is not a revert

`git diff --name-status origin/main <branch>` compares **two endpoints**, so on a branch that is merely behind it lists every file
`main` advanced as *modified or deleted* — including files the branch never touched. That output is indistinguishable from a branch
that reverted them, and on 2026-11-13 three reviewers in one night read it as a revert: #2021 ("the merge reverts #2368"), #2369
("the branch deletes a file it should keep") and #2387 ("would revert #2366/#2386's audio work"). In two of the three, the merge
preserved every file byte-for-byte.

Two commands separate the cases, and neither needs the branch checked out:

```bash
git diff --name-status origin/main...<branch>        # three dots: the branch's OWN changes, against its merge base
git merge-tree --write-tree <branch> origin/main     # what a merge would actually produce
```

If the three-dot diff lists only files the PR means to change, and the merged tree's copy of the suspect files is identical to
`main`'s, the branch is **behind, not reverting** — a merge or squash takes its diff from the merge base, which contains neither the
missing files nor a deletion of them. The case it *is* a revert is easy to tell apart too:

```bash
git log --oneline origin/main..<branch> -- <suspect file>    # empty = your branch never touched it
```

Rebasing is still worth doing for a stale branch — a rebased head makes the endpoint diff self-evident to the next reader and costs
one command — but *hold* is a different verdict from *stale*, and the difference is one `merge-tree` away.

## The one that is not a command: build the target that contains the file you edited

Nothing above compiles anything, and a green `build` tick does not answer this question either -- it answers "the targets CI built
compile", which is a different set, built by a different runner, from a different checkout.

    engine#2327, 2026-11-13: the image refusal added a 400 body to app/forward_serve.cpp and it was one brace short. The PR's unit
    test built and passed -- it covered `npu::message_carries_an_image()`, the *predicate*. The PR merged, `main` did not compile,
    and another lane fixed it in 273f6e9df ("serve: main does not compile at the #2327 image refusal") before I knew.

The trap is that the test which seemed to be the evidence links a different translation unit from the one that broke. Ask which
target compiles the file, not whether the file looks right:

    cmake --build build-<cfg> --target <that target> -j 6

`forward_serve.cpp` is in the serve binary, not in the helper's test. If you cannot name the target, `grep` `CMakeLists.txt` for
the file name -- and if the answer is "the whole `1bit` binary", that is the answer, not a reason to skip it.

## These are not CI rows

Every check above runs in CI except `registration_loss_check` and `conflict_triage`, which compare two revisions — a build only
ever has one. That is why they are here: the merge-base question can only be asked before the merge.

The self-tests of all of these *are* ctest rows (`tools/ci/*.py --self-test`), so a check that stops working turns the build red
even though its own verdict is a manual one.
