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
# Run only stage_release, with no remote operations or real packages.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
source <(sed -n '/^stage_release() {$/,/^}$/p' "$root/scripts/weekly.sh")
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
SRC=$W OUT=$W/out TAG_FILE=$W/tag REPO=fixture DRY=0
mkdir "$OUT"
touch "$OUT/package"
say() { :; }
fixture_commit=
git() {
    case "$3" in
        show-ref) test -n "$fixture_commit" ;;
        rev-parse) if [ "$4" = --verify ]; then echo "$fixture_commit"; else echo 0123456789abcdef; fi ;;
        *) echo 0123456789abcdef ;;
    esac
}
review_rc=1
python3() {
    if [[ $* == *weekly_changes.py* ]]; then
        while (( $# )) && [[ "$1" != --previous ]]; do shift; done
        (( $# >= 2 )) || return 2
        prev_for_notes=$2
        return 0
    fi
    if [[ $* == *release_review.py* ]]; then
        test "$*" = "-IB $SRC/tools/release_review.py $W/security-review $REPO $(cat "$TAG_FILE") 0123456789abcdef" || return 2
        return "$review_rc"
    fi
    return 0
}
gh() {
    case "$1 $2" in
        'release list')
            if [[ ${list_failed:-0} == 1 ]]; then return 1; fi
            if [[ " $* " == *" --exclude-pre-releases "* ]]; then
                echo v2026.52
            else
                echo v2026.53-rc2
            fi ;;
        'release create') printf '%s\n' "$@" > "$W/args" ;;
        *) return 1 ;;
    esac
}
echo v2026.53-rc1 > "$TAG_FILE"
WEEKLY_PUBLISH=0
if stage_release; then exit 1; fi
test ! -e "$W/args"
WEEKLY_PUBLISH=1
DRY=1
stage_release
test ! -e "$W/args"
DRY=0
if stage_release; then exit 1; fi
test ! -e "$W/args"
review_rc=0
fixture_commit=deadbeef
if stage_release; then exit 1; fi
test ! -e "$W/args"
fixture_commit=
list_failed=1
if stage_release; then exit 1; fi
test ! -e "$W/args"
list_failed=0
for tag in v2026.53-rc1 v2026.53-rc12; do
    echo "$tag" > "$TAG_FILE"
    prev_for_notes=
    stage_release
    test "$prev_for_notes" = v2026.53-rc2
    grep -Fxq -- "$tag" "$W/args"
    grep -Fxq -- --prerelease "$W/args"
    grep -Fxq -- --latest=false "$W/args"
done
fixture_commit=0123456789abcdef
for tag in v2026.53 v2026.53.1; do
    echo "$tag" > "$TAG_FILE"
    prev_for_notes=
    stage_release
    test "$prev_for_notes" = v2026.52
    grep -Fxq -- "$tag" "$W/args"
    if grep -Eq '^--(prerelease|latest)' "$W/args"; then exit 1; fi
done
echo 'Release channel checks passed'
