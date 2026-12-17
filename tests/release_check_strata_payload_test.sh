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
# The strata-payload row's decision and its call site: a payload whose catalogue ships recipe: strata must carry
# strata_prepare.py and backend_versions.json(strata), or the first request fails after model selection.
set -u
RC=${1:?usage: release_check_strata_payload_test.sh <path-to-release-check.sh>}
[ -r "$RC" ] || { echo "not readable: $RC"; exit 1; }
FN=$(awk '/^ *strata_payload_missing\(\) \{/{f=1} f{print} f&&/^ *\}$/{exit}' "$RC")
FN2=$(awk '/^ *strata_payload_verdict\(\) \{/{f=1} f{print} f&&/^ *\}$/{exit}' "$RC")
[ -n "$FN" ] && [ -n "$FN2" ] || { echo "FAIL no strata_payload_missing/verdict in $RC"; exit 1; }
grep -q 'strata_payload_verdict "\$PDIR"' "$RC" || { echo "FAIL strata_payload_verdict() is never called on the payload"; exit 1; }
ROOT=$(mktemp -d "${TMPDIR:-$HOME/.cache}/release-check-strata.XXXXXX") || exit 1
trap 'rm -rf "$ROOT"' EXIT
eval "$FN"$'\n'"$FN2"
fail=0
mkdir -p "$ROOT/p/bin/resources"
case "$(strata_payload_verdict "$ROOT/p")" in FAIL*) ;; *) echo "FAIL an empty payload passed"; fail=1;; esac
printf 'x' > "$ROOT/p/bin/resources/strata_prepare.py"
case "$(strata_payload_verdict "$ROOT/p")" in FAIL*) ;; *) echo "FAIL a payload without the strata version table passed"; fail=1;; esac
printf '{"strata":{"rocm":"v0.2.13"}}' > "$ROOT/p/bin/resources/backend_versions.json"
case "$(strata_payload_verdict "$ROOT/p")" in PASS*) ;; *) echo "FAIL a complete Strata payload failed"; fail=1;; esac
echo "release_check_strata_payload_test: $fail failure(s)"
exit "$fail"
