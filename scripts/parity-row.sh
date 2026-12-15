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
# parity-row.sh <row.json> [options] — ONE measured parity row: THEIR engine and OURS on the same file.
#
# OWNER PRINCIPLE, 2026-12-15 ~10:50 AST: keep a model-specific card's model rows, re-point them to OUR engine, and
# drop THEIR engine from our default install once, per row, ours reaches parity measured on this box against their
# engine on the same file: speed (prefill + decode tok/s, 3 alternating warm rounds, ours >= theirs within the measured
# spread) and quality (same-top-1 >= 95 % vs the named reference and not below theirs; KLD reported).
#
# This wrapper takes ONE box-hold ticket for the whole row and starts hrx-keepalive beside it (the 120 s publication
# stall hits any HRX program, not only a server: engine#4452, #4528), then runs tools/parity_row.py, which:
#   - starts each arm in its own session (killed on the way out, leftover check by the run's tag);
#   - runs `rounds` (3) alternating warm rounds: theirs,ours / ours,theirs / theirs,ours, a warm-up request and then a
#     timed one per arm per round -> prefill + decode tok/s from the engine's `timings` (streamed timing fallback);
#   - reads peak GTT (/sys/class/drm/.../mem_info_gtt_used) and RAM (/proc/meminfo) while each arm runs;
#   - measures same-top-1 + KLD of theirs and ours against the reference with tools/logprob_agree.py, one route at a
#     time (theirs/ours/reference loaded from their JSON reports), so three big models are never up together;
#   - prints one markdown row and one TSV row, appends them with --md/--tsv, writes the full JSON with --json;
#   - PASS only when ours >= theirs within the measured spread AND same-top-1 >= 95 % AND >= theirs; an arm that
#     cannot start, or a quality half that cannot be measured, is INCOMPLETE (exit 2) with the row still printed.
#
#   scripts/parity-row.sh docs/parity-rows/example.json --no-ticket --no-keepalive    # CPU dry run (fake engines)
#   scripts/parity-row.sh my-row.json --md rows.md --tsv rows.tsv --json row.json      # a real row
#
# Options: --out DIR, --tsv FILE, --md FILE, --json FILE, --tag TAG, --decode-tokens N, --no-quality,
#          --no-keepalive, --no-ticket (run outside a ticket: CPU dry runs with fake engines).
# Exit: 0 PASS, 1 FAIL, 2 INCOMPLETE (a half that could not be measured) or usage. Describe the row in JSON — see the
# header of tools/parity_row.py and docs/parity-row.md.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$here/.." && pwd)

usage() {
    cat <<'USAGE'
usage: scripts/parity-row.sh <row.json> [--out DIR] [--tsv FILE] [--md FILE] [--json FILE] [--tag TAG]
                             [--decode-tokens N] [--load-timeout S] [--no-quality] [--no-keepalive] [--no-ticket]

  <row.json>   the row descriptor (id, file, ours, theirs, reference — see docs/parity-row.md)
  --no-ticket  do not take a box-hold ticket (CPU dry run with fake engines)
  --no-keepalive  do not start hrx-keepalive
USAGE
    exit 2
}

row=""
pass=()
want_ticket=1
while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage ;;
        --no-ticket) want_ticket=0; shift ;;
        --out|--tsv|--md|--json|--tag|--decode-tokens|--load-timeout) [ $# -ge 2 ] || { echo "parity-row: $1 wants a value" >&2; exit 2; }
                     pass+=("$1" "$2"); shift 2 ;;
        --out=*|--tsv=*|--md=*|--json=*|--tag=*|--decode-tokens=*|--load-timeout=*) pass+=("$1"); shift ;;
        --no-quality|--no-keepalive) pass+=("$1"); shift ;;
        --*) echo "parity-row: unknown option '$1'" >&2; usage ;;
        *) if [ -z "$row" ]; then row=$1; shift; else echo "parity-row: unexpected argument '$1'" >&2; usage; fi ;;
    esac
done
[ -n "$row" ] || usage
[ -f "$row" ] || { echo "parity-row: no such row descriptor: $row" >&2; exit 2; }

# ONE box-hold ticket for the whole row (both engines + the quality arms): both devices, CI class (a lane ticket would
# queue behind every lane), bounded by PARITY_ROW_BOX_WAIT and by the ticket length. Not under a ticket when asked not
# to, when already inside one (BOX_HOLD_OUTER / PARITY_ROW_IN_TICKET), or when box-hold is not on this host.
if [ "$want_ticket" = 1 ] && [ -z "${PARITY_ROW_IN_TICKET:-}" ] && [ -z "${BOX_HOLD_OUTER:-}" ] && command -v box-hold >/dev/null 2>&1; then
    dev=${PARITY_ROW_TICKET_DEV:-both}
    wait_s=${PARITY_ROW_BOX_WAIT:-5400}
    secs=${PARITY_ROW_TICKET_S:-3600}
    who="parity-row $(basename "$row" .json) $$"
    # pass the options through verbatim: an empty "${pass[@]:-}" would be one empty word and python would reject it
    if [ "${#pass[@]}" -gt 0 ]; then
        exec env BOX_HOLD_WAIT="$wait_s" BOX_HOLD_PRIORITY="${PARITY_ROW_PRIORITY:-ci}" BOX_HOLD_WHO="$who" \
            box-hold "$dev" timeout -k 30 "$secs" env PARITY_ROW_IN_TICKET=1 "$0" "$row" "${pass[@]}"
    fi
    exec env BOX_HOLD_WAIT="$wait_s" BOX_HOLD_PRIORITY="${PARITY_ROW_PRIORITY:-ci}" BOX_HOLD_WHO="$who" \
        box-hold "$dev" timeout -k 30 "$secs" env PARITY_ROW_IN_TICKET=1 "$0" "$row"
fi

if [ -n "${PARITY_ROW_IN_TICKET:-}" ]; then
    echo "parity-row: inside the box-hold ticket (${BOX_HOLD_WHO:-?})" >&2
fi
if [ "${#pass[@]}" -gt 0 ]; then
    exec python3 "$ROOT/tools/parity_row.py" "$row" "${pass[@]}"
fi
exec python3 "$ROOT/tools/parity_row.py" "$row"
