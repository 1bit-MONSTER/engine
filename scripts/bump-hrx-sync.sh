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
#
# The fork-side half of .github/workflows/bump-hrx.yml, kept in a script so it can be run
# locally without pushing anything:
#
#   DRY_RUN=1 AMD_LLAMA=<sha> OURS_LLAMA=<sha> OURS_HRX=<sha> scripts/bump-hrx-sync.sh llama
#   DRY_RUN=1 AMD_HRX=<sha> OURS_HRX=<sha> scripts/bump-hrx-sync.sh hrx
#
# Run it from the root of an engine checkout; it works in ./patched and ./hrxsystem.
# Results go to $GITHUB_OUTPUT and $GITHUB_STEP_SUMMARY when set, and are printed either way.
#
# llama: moves 1bit-MONSTER/llama.cpp 1bit/hrx-vulkan (our mirror of AMD's pin) to AMD's pin
#        and merges AMD's pin into 1bit/hrx-vulkan-patched (our line). Two cases the old
#        inline step could not handle:
#        - AMD rewrote its history (2026-10-10: AMD-Ecosystem/llama.cpp squashed 141 commits
#          into 53d443cd0, whose tree equals their old tip 8108322b7). The mirror then is not
#          an ancestor of the new pin. If every commit on the mirror is still on an AMD branch,
#          the old tip is tagged and the mirror moves; the merge treats the squash commit as a
#          child of its pre-squash equivalent, so only AMD's genuinely new changes are merged.
#          A mirror commit that is on no AMD branch fails the run and is named, as one of two
#          things (off_branch_commits): AMD's own commit from a line AMD rebased and dropped, to be
#          merged by hand, or a commit that is not AMD's, to be moved to our line.
#        - the mirror is held (config/llama-mirror-hold.config names its commit): the run reports the hold and
#          moves nothing. For a rewrite that cannot be merged by rule (engine#1945); see llama_hold_decision.
#        - hrx-system is held (config/hrx-system-hold.config). AMD's ggml-hrx is written against
#          AMD's hrx-system (e.g. #139 moved the kernel corpus to the `multiple_of` predicate that
#          our held hrx-system cannot parse), so only AMD's changes OUTSIDE the HRX backend paths
#          are taken, as an ordinary commit on our line. AMD is not recorded as a merge parent,
#          so its HRX changes are still merged in full once the hold is lifted.
# hrx:   merges AMD's hrx-system pin into 1bit-MONSTER/hrx-system 1bit/main, unless the hold
#        file names a commit, in which case it reports the hold and moves nothing.
#
# Conflicts that cannot be resolved by the rules above fail the run and name the files.
set -euo pipefail

cmd=${1:-}
DRY_RUN=${DRY_RUN:-0}
HOLD_FILE=${HOLD_FILE:-config/hrx-system-hold.config}
LLAMA_HOLD_FILE=${LLAMA_HOLD_FILE:-config/llama-mirror-hold.config}
LLAMA_MIRROR_FILE=${LLAMA_MIRROR_FILE:-config/llama-mirror-branch.config}
ENGINE_DIR=$(pwd)
# The HRX backend paths of the llama.cpp tree (what AMD's hrx-graph line adds on top of ggml).
# tests/CMakeLists.txt belongs here: it is where the HRX test targets are registered, so it moves
# with them. AMD renamed the four HRX tests (test-hrx-buffer -> hrx-buffer-test, ...) in its
# 2026-10-28 pin c1e1bcbf6839; the .cpp files are already covered by 'tests/*hrx*', but the
# registration block is in this one shared file, so leaving it out merges AMD's rename into our
# line and conflicts there (engine#628). While hrx-system is held we keep our registration with
# our tests; a full merge after the hold lifts brings AMD's block back in.
HRX_PATHS=(ggml/src/ggml-hrx ggml/include/ggml-hrx.h 'tests/*hrx*' tests/CMakeLists.txt)

note()    { echo "::notice::$*"; }
warn()    { echo "::warning::$*"; }
die()     { echo "::error::$*"; exit 1; }
output()  { echo "$1" >> "${GITHUB_OUTPUT:-/dev/null}"; echo "output: ${1%%$'\n'*}"; }
summary() { echo "$*" >> "${GITHUB_STEP_SUMMARY:-/dev/null}"; echo "summary: $*"; }
push() {
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: git push $*"; else git push -q "$@"; fi
}
# A local override, and it only accepts a local target (": " below). BACKLOG 12-13: the arm that matters for engine#4422
# is that an absent mirror is bootstrapped AND PUSHED -- three greps over this file pass while the run does nothing --
# so the test drives a real `llama` run against repositories it builds. A scheduled run must never be pointed at another
# remote by an environment variable, which is why a value that is not a local path or file:// URL is refused instead of
# honoured: an override that silently redirects a push is worse than no override.
local_url() {  # local_url <variable name> <value>
  case "$2" in
    file://*|/*) return 0 ;;
    *) die "$1 is set to '$2': only a file:// URL or an absolute path is accepted (this override exists for the local behaviour test, and a scheduled run must not be pointed at another remote)" ;;
  esac
}
# Called where a die is fatal (the script's own shell): a refusal inside `$(remote_url ...)` would exit only the
# substitution and hand `git remote add` an empty URL, which is the silent version of the same mistake.
check_local_overrides() {
  [ -z "${FORK_URL:-}" ] || local_url FORK_URL "$FORK_URL"
  [ -z "${AMD_URL:-}" ]  || local_url AMD_URL  "$AMD_URL"
}
remote_url() {
  if [ -n "${FORK_URL:-}" ]; then printf '%s' "$FORK_URL"; return 0; fi
  if [ -n "${GH_TOKEN:-}" ]; then echo "https://x-access-token:${GH_TOKEN}@github.com/$1.git"
  else echo "https://github.com/$1.git"; fi
}
# AMD's repository, overridable for the same reason (the behaviour arm builds AMD's line as a local bare repo).
amd_url() {
  if [ -n "${AMD_URL:-}" ]; then printf '%s' "$AMD_URL"; return 0; fi
  printf 'https://github.com/AMD-Ecosystem/llama.cpp.git'
}
ident() { git -c user.name=hrx-bump -c user.email=hrx-bump@users.noreply.github.com "$@"; }
# Every command that writes a commit object must carry an identity: GitHub runners (and
# `env HOME=<empty>` locally) have no user.name/user.email, so a bare `git commit-tree`,
# `git commit`, `git merge` or `git replace --graft` dies with "empty ident name"/"Author
# identity unknown" (engine#406). ident() wraps the call sites; these exports cover any
# command added later.
export GIT_AUTHOR_NAME=hrx-bump GIT_AUTHOR_EMAIL=hrx-bump@users.noreply.github.com
export GIT_COMMITTER_NAME=hrx-bump GIT_COMMITTER_EMAIL=hrx-bump@users.noreply.github.com

# A hold file names one commit and nothing else. Both readers below grep forty hex, so a short or
# malformed line reads as "no hold at all" and the guard passes vacuously (engine#4067).
require_hold_shape() {  # require_hold_shape <file> <what it is>
  local f=$1 what=$2 named
  case "$f" in /*) ;; *) f=$ENGINE_DIR/$f ;; esac
  [ -f "$f" ] || return 0
  named=$(grep -v '^[[:space:]]*#' "$f" | grep -v '^[[:space:]]*$' | head -n1 || true)
  [ -z "$named" ] && return 0   # nothing named: the hold is lifted, which is how it is meant to be
  # A trailing note after the sha is allowed, and a line that is pure prose is ignored (the reader takes
  # the first line that starts with forty hex). What must not pass is a file that names something and no
  # line the readers can read: that reads as "no hold" and the pin moves silently (engine#4067).
  grep -v '^[[:space:]]*#' "$f" | grep -qE '^[0-9a-f]{40}' && return 0
  die "$what: the file names '$named' but no line starts with a 40-character hex sha, so the readers see no hold at all and the pin would move silently. Write the full commit sha, or delete the line to lift the hold."
}

# The commit hrx-system is held at, or empty. Lines starting with # are comments.
hold_sha() {
  [ -f "$ENGINE_DIR/$HOLD_FILE" ] || return 0
  grep -v '^[[:space:]]*#' "$ENGINE_DIR/$HOLD_FILE" | grep -oE '^[0-9a-f]{40}' | head -n1 || true
}

# The commit 1bit/hrx-vulkan (our mirror of AMD's line) is held at, or empty. Same file shape as the hrx-system hold.
llama_hold_sha() {
  local f=$LLAMA_HOLD_FILE
  case "$f" in /*) ;; *) f=$ENGINE_DIR/$f ;; esac   # relative to the engine checkout unless given whole
  [ -f "$f" ] || return 0
  grep -v '^[[:space:]]*#' "$f" | grep -oE '^[0-9a-f]{40}' | head -n1 || true
}

# The branch of 1bit-MONSTER/llama.cpp that mirrors AMD's line: the first line of config/llama-mirror-branch.config
# that is not a comment, or 1bit/hrx-vulkan when the file is absent or names nothing.
# 2026-11-10 (engine#1945): AMD rebased its line, and the owner's rule is that no branch is ever force-moved. So the
# old mirror stays where it is, AMD's new line goes to a NEW branch (1bit/hrx-vulkan-<date>), and this file is how the
# sync is pointed at it -- the workflow file is not edited, and cannot be with the token this repository's lanes have.
# A name that is not a plain branch name is refused: it ends up inside a refspec.
llama_mirror_branch() {
  local f=$LLAMA_MIRROR_FILE name=""
  case "$f" in /*) ;; *) f=$ENGINE_DIR/$f ;; esac
  if [ -f "$f" ]; then name=$(grep -v '^[[:space:]]*#' "$f" | grep -v '^[[:space:]]*$' | head -n1 | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' || true); fi
  [ -n "$name" ] || name=1bit/hrx-vulkan
  case "$name" in
    */hrx-vulkan-patched|1bit/hrx-vulkan-patched) die "$LLAMA_MIRROR_FILE names $name, which is our own line, not a mirror of AMD's" >&2 ;;
  esac
  if ! [[ "$name" =~ ^[A-Za-z0-9._/-]+$ ]] || [[ "$name" == *..* ]] || [[ "$name" == -* ]] || [[ "$name" == refs/* ]]; then
    die "$LLAMA_MIRROR_FILE names '$name', which is not a plain branch name" >&2
  fi
  echo "$name"
}

# What a mirror hold means for this run. Reads repo $1; $2 is the held commit (may be empty), $3 the mirror tip,
# $4 AMD's pin. One word:
#   none      no commit is held: the sync runs as usual
#   held      the mirror is the held commit and AMD's pin does not descend from it: report it, move nothing
#   stale     a commit is held but the mirror is somewhere else: somebody moved the mirror, the file is out of date
#   unneeded  the mirror is the held commit and AMD's pin contains it: an ordinary fast-forward would work
# 2026-11-10 (engine#1945): AMD re-committed its HRX series on a base 1777 upstream commits newer. Taking that
# pin is a merge of about 150 conflicted files into our line, which is days of work for the lanes that own
# those files, and until it is done the daily run can only fail. A failure that is known, sized and assigned
# is not news; a hold says so in the run's summary and lets the run stay green for everything else it checks.
# The hold is deliberately narrow: `stale` and `unneeded` both FAIL the run, so the file cannot outlive the
# state it describes -- the day AMD's pin is reachable again, or the mirror moves, the run says to delete it.
llama_hold_decision() {
  local repo=$1 hold=$2 mirror=$3 pin=$4
  if [ -z "$hold" ]; then echo none; return; fi
  if [ "$hold" != "$mirror" ]; then echo stale; return; fi
  if [ "$mirror" = "$pin" ] || git -C "$repo" merge-base --is-ancestor "$mirror" "$pin" 2>/dev/null; then echo unneeded; return; fi
  echo held
}

# Why a mirror commit is on no AMD branch. Reads repo $1 (commits only are enough), whose refs/amd/*
# are AMD's branches; $2 is the mirror tip and $3 AMD's new pin. One line per such commit:
#   rebased <old> <new> <subject>   the new pin holds a commit with the same author, author date and
#                                   subject. A rebase keeps exactly those and changes the hash, so this
#                                   is AMD's commit from before AMD rebased its line and dropped the old one.
#   foreign <old> <subject>         no such commit: it is not AMD's, so it does not belong on the mirror.
# 2026-11-10 (engine#1945): AMD re-committed its HRX series on a base 1777 commits newer and left the
# old line on no branch. The run called the old tip, AMD's own #155, a commit of ours to move to
# 1bit/hrx-vulkan-patched, and a PR that did so was opened before anyone compared authors.
off_branch_commits() {
  local repo=$1 mirror=$2 pin=$3 h ae at s
  declare -A twin=()
  while IFS=$'\t' read -r h ae at s; do
    [ -n "${twin["$ae|$at|$s"]:-}" ] || twin["$ae|$at|$s"]=$h
  done < <(git -C "$repo" log --format='%h%x09%ae%x09%at%x09%s' "$pin" --not "$mirror")
  while IFS=$'\t' read -r h ae at s; do
    if [ -n "${twin["$ae|$at|$s"]:-}" ]; then echo "rebased $h ${twin["$ae|$at|$s"]} $s"
    else echo "foreign $h $s"; fi
  done < <(git -C "$repo" log --format='%h%x09%ae%x09%at%x09%s' "$mirror" --not "$pin" --glob='refs/amd/*')
}

sync_llama() {
  check_local_overrides
  : "${AMD_LLAMA:?}" "${OURS_HRX:?}"
  require_hold_shape "$HOLD_FILE" "the hrx-system hold"
  local hold refresh; hold=$(hold_sha)
  # Name the reason, not just the fact: every run since the token was scoped down logs
  # "refusing to allow a Personal Access Token to create or update workflow ... without
  # `workflow` scope (HTTP 422)" (engine#628), and "could not refresh" alone hid that the
  # fix is a token permission and not a fork problem. The message carries no secret.
  if [ "$DRY_RUN" != 1 ] && ! refresh=$(gh api -X POST repos/1bit-MONSTER/llama.cpp/merge-upstream -f branch=master 2>&1); then
    warn "could not refresh 1bit-MONSTER/llama.cpp master: $(printf '%s' "$refresh" | head -n1); continuing with the HRX pin sync"
  fi

  local mirror_branch; mirror_branch=$(llama_mirror_branch)
  rm -rf patched && git init -q patched && cd patched
  git remote add fork "$(remote_url 1bit-MONSTER/llama.cpp)"
  git remote add amd "$(amd_url)"
  git fetch -q --filter=blob:none amd "$AMD_LLAMA"
  # engine#4422: the mirror branch can be ABSENT on the fork -- measured 2026-12-13, `1bit/hrx-vulkan`
  # answers 404 while `1bit/hrx-vulkan-patched` is there -- and the fetch below then dies
  # "couldn't find remote ref", which the scheduled workflow files as an issue on EVERY run (and, because
  # the pins step reads the same ref and gets an empty string, it reports "a pin moved" when nothing did).
  # A mirror is DEFINED as AMD's commits and nothing else (see the off-branch check below), so an absent
  # one has exactly one correct value: AMD's pin. Bootstrapping it here is the answer a human reaches by
  # hand, without losing the run -- and without recreating the branch out-of-band, which is what hides
  # that it was ever lost.
  local mirror_absent=no boot_to=""
  if [ -z "$(git ls-remote --heads fork "refs/heads/$mirror_branch")" ]; then
      mirror_absent=yes
      # A HOLD names the commit the mirror is supposed to be at, and that is a state worth restoring rather
      # than something to decide freshly: engine#1945 holds the mirror at AMD's pre-rebase tip, and a
      # bootstrap to AMD's NEW pin puts the mirror somewhere the hold check then rejects ("out of date"),
      # so the run fails anyway -- measured 2026-12-14 with hold file config/llama-mirror-hold.config.
      local held; held=$(llama_hold_sha)
      if [ -n "$held" ]; then
          git fetch -q --filter=blob:none fork "$held" 2>/dev/null || true
          if git cat-file -e "${held}^{commit}" 2>/dev/null; then
              boot_to=$held
              echo "mirror $mirror_branch is ABSENT on the fork and $LLAMA_HOLD_FILE holds it at ${held:0:12}; bootstrapping it THERE, which is the state the hold describes"
          else
              boot_to=$AMD_LLAMA
              echo "mirror $mirror_branch is ABSENT and the held commit ${held:0:12} is not fetchable from the fork; bootstrapping at AMD's pin $AMD_LLAMA and letting the hold check report the mismatch"
          fi
      else
          boot_to=$AMD_LLAMA
          echo "mirror $mirror_branch is ABSENT on the fork; bootstrapping it at AMD's pin $AMD_LLAMA"
      fi
  fi
  if [ "$mirror_absent" = yes ]; then
      git fetch -q --filter=blob:none fork "1bit/hrx-vulkan-patched:refs/remotes/fork/patched"
      git update-ref refs/remotes/fork/mirror "$boot_to"
  else
      git fetch -q --filter=blob:none fork \
        "$mirror_branch:refs/remotes/fork/mirror" "1bit/hrx-vulkan-patched:refs/remotes/fork/patched"
  fi
  local mirror patched pin=$AMD_LLAMA
  mirror=$(git rev-parse refs/remotes/fork/mirror)
  patched=$(git rev-parse refs/remotes/fork/patched)
  echo "AMD pin $pin, mirror $mirror_branch $mirror, our line 1bit/hrx-vulkan-patched $patched"

  # 0. A mirror hold (config/llama-mirror-hold.config): the run reports it and moves nothing.
  require_hold_shape "$LLAMA_HOLD_FILE" "the llama.cpp mirror hold"
  local lhold; lhold=$(llama_hold_sha)
  case "$(llama_hold_decision . "$lhold" "$mirror" "$pin")" in
    stale)
      die "$LLAMA_HOLD_FILE holds $mirror_branch at ${lhold:0:12}, but the mirror is ${mirror:0:12}: the hold is out of date. Name the mirror's commit in it, or delete the commit line to let the sync run." ;;
    unneeded)
      die "$LLAMA_HOLD_FILE holds $mirror_branch at ${lhold:0:12}, and AMD's pin ${pin:0:12} contains that commit: an ordinary sync would work. Delete the commit line." ;;
    held)
      note "$mirror_branch is held at ${mirror:0:12} by $LLAMA_HOLD_FILE: AMD's pin ${pin:0:12} does not descend from it (AMD rewrote its line). Nothing was moved; the merge is tracked where the hold file says."
      summary "- llama.cpp: mirror \`$mirror_branch\` HELD at \`${mirror:0:12}\` ($LLAMA_HOLD_FILE); AMD's pin is \`${pin:0:12}\`, on a line that does not contain it. Not merged."
      # The engine's pin does not move while the mirror is held: `rebased` is what the workflow would pin, and
      # naming the engine's own pin makes its last step say "nothing to move" (our line may be ahead of the pin;
      # moving the pin along it is a reviewed PR of its own, not something a held run does).
      output "rebased=${OURS_LLAMA:-$patched}"
      output "llama_held=$mirror_branch HELD at \`${mirror:0:12}\` by \`$LLAMA_HOLD_FILE\` (AMD's pin is \`${pin:0:12}\`)."
      output "patches<<EOF
EOF"
      return 0 ;;
  esac

  # 1. The mirror. It holds AMD's commits only; ours live on 1bit/hrx-vulkan-patched.
  local rewritten=0
  if [ "$mirror" != "$pin" ] && ! git merge-base --is-ancestor "$mirror" "$pin"; then
    rewritten=1
    # Commits only: enough to compare histories and trees without downloading them.
    git init -q ../amdrefs
    git -C ../amdrefs fetch -q --filter=tree:0 https://github.com/AMD-Ecosystem/llama.cpp.git \
      '+refs/heads/*:refs/amd/*' "$pin"
    git -C ../amdrefs fetch -q --filter=tree:0 "$(remote_url 1bit-MONSTER/llama.cpp)" "+$mirror:refs/old-mirror"
    local off foreign rebased
    off=$(off_branch_commits ../amdrefs "$mirror" "$pin")
    foreign=$(sed -n 's/^foreign //p' <<< "$off")
    rebased=$(sed -n 's/^rebased //p' <<< "$off")
    if [ -n "$foreign" ]; then
      die "$mirror_branch has commits that are on no branch of AMD-Ecosystem/llama.cpp and have no same-author, same-date, same-subject commit in AMD's pin; the mirror must hold AMD's commits only. Move these to 1bit/hrx-vulkan-patched by hand: $(tr '\n' ';' <<< "$foreign")"
    fi
    if [ -n "$rebased" ]; then
      die "AMD rebased its line and dropped the old one: $(wc -l <<< "$rebased" | tr -d ' ') commit(s) of $mirror_branch are on no AMD branch, and each has a commit in AMD's pin ${pin:0:12} with the same author, author date and subject (old new subject: $(tr '\n' ';' <<< "$rebased")). They are AMD's commits, NOT ours: do not move them to 1bit/hrx-vulkan-patched. Merge AMD's pin into 1bit/hrx-vulkan-patched by hand, then move the mirror to the pin."
    fi
    # AMD rewrote history. Find the newest commit of the new pin whose tree equals a commit that
    # descends from the old mirror on some AMD branch (its pre-rewrite equivalent).
    local trees squash="" equiv=""
    trees=$( { git -C ../amdrefs log --format='%T %H' --ancestry-path --glob='refs/amd/*' "^$mirror"
               git -C ../amdrefs log -1 --format='%T %H' "$mirror"; } | sort -u -k1,1)
    while read -r c t; do
      equiv=$(awk -v t="$t" '$1 == t { print $2; exit }' <<< "$trees")
      if [ -n "$equiv" ]; then squash=$c; break; fi
    done < <(git -C ../amdrefs log --format='%H %T' "$pin" --not "$mirror")
    if [ -z "$squash" ]; then
      die "AMD's pin ${pin:0:12} does not contain $mirror_branch ${mirror:0:12} and no AMD commit after it has the same tree as any commit of the new pin; AMD rewrote its history in a way this job cannot map. Merge AMD's pin into 1bit/hrx-vulkan-patched by hand."
    fi
    git fetch -q --filter=blob:none amd "$equiv" 2>/dev/null || git fetch -q --filter=blob:none fork "$equiv"
    ident replace --graft "$squash" "$equiv"
    note "AMD rewrote its history: ${squash:0:12} (in the new pin) has the same tree as ${equiv:0:12}, which follows our mirror ${mirror:0:12}; merging as if ${squash:0:12} followed ${equiv:0:12}"
    summary "- AMD rewrote its llama.cpp history: \`${squash:0:12}\` = tree of \`${equiv:0:12}\`; old mirror tip \`${mirror:0:12}\` tagged \`hrx-vulkan-${mirror:0:12}\`."
  fi

  # 2. Our line.
  local rebased=$patched mode=merge
  [ -n "$hold" ] && mode=held
  if git merge-base --is-ancestor "$pin" "$patched"; then
    echo "1bit/hrx-vulkan-patched already contains AMD's ${pin:0:12}"
  elif [ "$mode" = merge ]; then
    git checkout -q --detach "$patched"
    if ! ident merge -q --no-edit --no-ff "$pin"; then
      local conflicts outside
      conflicts=$(git diff --name-only --diff-filter=U || true)
      outside=$(printf '%s\n' "$conflicts" | grep -v '^ggml/src/ggml-hrx/' | grep -v '^$' || true)
      if [ -n "$outside" ]; then
        git merge --abort || true
        die "merging AMD's ${pin:0:12} into 1bit/hrx-vulkan-patched conflicts outside ggml/src/ggml-hrx: $(printf '%s ' $outside); resolve those files by hand"
      fi
      # Every conflict is inside our HRX backend: keep ours (measured 2026-10-06: AMD core plus
      # our ggml-hrx passes the HRX0 gate 1073/1073 with 0 NaN; AMD's own ggml-hrx failed 54 cases
      # with NaN, engine#315). A file we deleted and AMD changed stays deleted.
      printf '%s\n' "$conflicts" | while read -r path; do
        [ -n "$path" ] || continue
        if git cat-file -e ":2:$path" 2>/dev/null; then
          git checkout --ours -- "$path" && git add -- "$path"
        else
          note "kept our deletion of $path (modify/delete conflict)"
          git rm -q -f -- "$path"
        fi
      done
      ident commit -q --no-edit
      note "merged AMD's ${pin:0:12} keeping our ggml/src/ggml-hrx for $(printf '%s\n' "$conflicts" | grep -c .) files"
    fi
    rebased=$(git rev-parse HEAD)
  else
    # hrx-system is held: take AMD's changes outside the HRX backend paths only.
    local base hrx_changed theirs_tree t res
    base=$(git merge-base "$patched" "$pin")
    hrx_changed=$(git diff --name-only "$base" "$pin" -- "${HRX_PATHS[@]}" | grep -c . || true)
    export GIT_INDEX_FILE="$PWD/.git/held-index"
    git read-tree "$pin"
    git rm -q -r --cached --ignore-unmatch -- "${HRX_PATHS[@]}"
    GIT_INDEX_FILE="$PWD/.git/base-index" git read-tree "$base"
    GIT_INDEX_FILE="$PWD/.git/base-index" git ls-files -s -- "${HRX_PATHS[@]}" | git update-index --index-info
    theirs_tree=$(git write-tree)
    unset GIT_INDEX_FILE
    if [ "$theirs_tree" = "$(git rev-parse "$base^{tree}")" ]; then
      note "hrx-system is held ($HOLD_FILE): AMD's ${pin:0:12} changes only HRX backend files ($hrx_changed since ${base:0:12}), which are written against AMD's hrx-system; 1bit/hrx-vulkan-patched stays at ${patched:0:12}"
      summary "- llama.cpp: AMD's \`${pin:0:12}\` changes only HRX backend files ($hrx_changed); our line stays at \`${patched:0:12}\` while hrx-system is held."
    else
      t=$(ident commit-tree "$theirs_tree" -p "$base" -m "AMD ${pin:0:12} outside the HRX backend")
      if ! res=$(git merge-tree --write-tree --name-only --merge-base="$base" "$patched" "$t"); then
        die "taking AMD's ${pin:0:12} changes outside the HRX backend conflicts in: $(printf '%s\n' "$res" | sed -n '2,/^$/p' | tr '\n' ' '); resolve those files by hand on 1bit/hrx-vulkan-patched"
      fi
      res=$(head -n1 <<< "$res")
      if [ "$res" = "$(git rev-parse "$patched^{tree}")" ]; then
        echo "AMD's changes outside the HRX backend are already on our line"
      else
        rebased=$(ident commit-tree "$res" -p "$patched" -m "Take AMD ${pin:0:12} outside the HRX backend (hrx-system held)

AMD's ggml-hrx changes ($hrx_changed files since ${base:0:12}) are left out because they are
written against AMD's hrx-system and ours is held ($HOLD_FILE). AMD is not a merge
parent here, so a later full merge still brings them in.")
        note "took AMD's ${pin:0:12} changes outside the HRX backend; left out $hrx_changed HRX backend files (hrx-system held)"
        summary "- llama.cpp: took AMD's \`${pin:0:12}\` changes outside the HRX backend; $hrx_changed HRX backend files left out (hrx-system held)."
      fi
    fi
  fi

  # 3. Push: our line first (tagging the commit the engine may pin), then the mirror.
  if [ "$rebased" != "$patched" ]; then
    git tag -f "patched-${patched:0:12}" "$patched"
    push fork "refs/tags/patched-${patched:0:12}"
    push --force-with-lease="refs/heads/1bit/hrx-vulkan-patched:$patched" fork "$rebased:refs/heads/1bit/hrx-vulkan-patched"
  fi
  if [ "$mirror_absent" = yes ]; then
    # The branch does not exist on the fork, so there is nothing to lease against -- and without this
    # push the next scheduled run would bootstrap again from a mirror that is still absent, i.e. the
    # workflow would keep filing engine#4422 while never repairing it.
    push fork "refs/remotes/fork/mirror:refs/heads/$mirror_branch"
  elif [ "$mirror" != "$pin" ]; then
    if [ "$rewritten" = 1 ]; then
      git tag -f "hrx-vulkan-${mirror:0:12}" "$mirror"
      push fork "refs/tags/hrx-vulkan-${mirror:0:12}"
      push --force-with-lease="refs/heads/$mirror_branch:$mirror" fork "$pin:refs/heads/$mirror_branch"
    else
      push fork "$pin:refs/heads/$mirror_branch"
    fi
  fi
  output "rebased=$rebased"
  output "patches<<EOF
$(git log --format='- `%h` %s' "${OURS_LLAMA:-$pin}..$rebased")
EOF"
}

sync_hrx() {
  check_local_overrides
  : "${AMD_HRX:?}" "${OURS_HRX:?}"
  local hold; hold=$(hold_sha)
  if [ -n "$hold" ]; then
    [ "$hold" = "$OURS_HRX" ] || warn "$HOLD_FILE holds ${hold:0:12} but the engine pins hrx-system ${OURS_HRX:0:12}; keeping the engine's pin"
    note "hrx-system is held at ${OURS_HRX:0:12} by $HOLD_FILE; AMD's tested pin is ${AMD_HRX:0:12}. Not merged."
    summary "- hrx-system: held at \`${OURS_HRX:0:12}\` ($HOLD_FILE); AMD's tested pin is \`${AMD_HRX:0:12}\`."
    output "hrx_rebased=$OURS_HRX"
    output "held=hrx-system HELD at \`${OURS_HRX:0:12}\` by \`$HOLD_FILE\` (AMD's tested pin is \`${AMD_HRX:0:12}\`)."
    return 0
  fi
  rm -rf hrxsystem && git init -q hrxsystem && cd hrxsystem
  git remote add fork "$(remote_url 1bit-MONSTER/hrx-system)"
  git remote add amd https://github.com/ROCm/hrx-system.git
  git fetch -q --filter=blob:none amd "$AMD_HRX" || git fetch -q --filter=blob:none fork "$AMD_HRX"
  git fetch -q --filter=blob:none fork 1bit/main:refs/remotes/fork/1bit-main
  local ours hrx_rebased
  ours=$(git rev-parse refs/remotes/fork/1bit-main)
  hrx_rebased=$ours
  if ! git merge-base --is-ancestor "$AMD_HRX" "$ours"; then
    git checkout -q --detach "$ours"
    if ! ident merge -q --no-edit --no-ff "$AMD_HRX"; then
      local conflicts
      conflicts=$(git diff --name-only --diff-filter=U | tr '\n' ' ' || true)
      git merge --abort || true
      die "merging AMD's hrx-system ${AMD_HRX:0:12} into 1bit-MONSTER/hrx-system 1bit/main conflicts in: ${conflicts}; resolve those files by hand"
    fi
    hrx_rebased=$(git rev-parse HEAD)
    git tag -f "main-${ours:0:12}" "$ours"
    push fork "refs/tags/main-${ours:0:12}"
    push --force-with-lease="refs/heads/1bit/main:$ours" fork "$hrx_rebased:refs/heads/1bit/main"
  fi
  output "hrx_rebased=$hrx_rebased"
  output "held="
}

case "$cmd" in
  llama) sync_llama ;;
  hrx) sync_hrx ;;
  # For tests/bump_hrx_sync_test.sh: the classification alone, on a local repository, no network.
  off-branch) off_branch_commits "${2:?repo}" "${3:?mirror}" "${4:?pin}" ;;
  # The mirror-hold decision alone, on a local repository: llama-hold <repo> <mirror> <pin>, hold file from LLAMA_HOLD_FILE.
  llama-hold) require_hold_shape "$LLAMA_HOLD_FILE" "the llama.cpp mirror hold"
               llama_hold_decision "${2:?repo}" "$(llama_hold_sha)" "${3:?mirror}" "${4:?pin}" ;;
  # The mirror branch this run would use (config/llama-mirror-branch.config, or LLAMA_MIRROR_FILE).
  mirror-branch) llama_mirror_branch ;;
  *) echo "usage: $0 llama|hrx" >&2; exit 2 ;;
esac
