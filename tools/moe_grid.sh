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
# moe_grid.sh — the expert-cache residency grid engine#4103 asks for, in one command.
#
#   tools/moe_grid.sh <1bit> <model.gguf> [trace-code.tsv trace-chat.tsv] [repeats]
#
# Arms: {none, k, oracle} x {25, 50, 75, 100 %} residency x both traces, arm-major with the repeats INSIDE each arm.
# That order is the point: this box's absolute tok/s is not portable (the same cell has read 4.7 and 11.5 tok/s across
# reboots), so only cells taken in one session, next to each other, are comparable — which is how #4000/#4103 take them.
#
# Each row: arm, trace, slots, residency %, rep, tok_s, hits %, prefetched %, wasted %, read GB, load1, cores. Residency
# is a count against ALL experts (48 layers x 128 = 6144 on the 30B-A3B models the traces were recorded on): 25 % = 1536
# slots. The load pair is not decoration: on a shared box the same cell has read 14.4 and 5.2 tok/s in two consecutive
# repeats, so a table without the load next to it cannot be told apart from a contaminated one (engine#4103).
set -u
bin=${1:?usage: moe_grid.sh <1bit> <model.gguf> [trace-code trace-chat] [repeats]}
model=${2:?}
here=$(cd "$(dirname "$0")/.." && pwd)
code=${3:-$here/bench/moe-traces/trace-code.tsv}
chat=${4:-$here/bench/moe-traces/trace-chat.tsv}
reps=${5:-2}
total_experts=${MOE_GRID_EXPERTS:-6144}
out=${MOE_GRID_OUT:-grid-$(date -u +%Y%m%dT%H%M%SZ).tsv}
cores=$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 0)
printf "arm\ttrace\tslots\tresidency\trep\ttok_s\thits\tprefetched\twasted\tread_gb\tload1\tcores\n" > "$out"
for pf in none k oracle; do
  for pct in 25 50 75 100; do
    slots=$(( total_experts * pct / 100 ))
    for tr in code chat; do
      f=$code; [ "$tr" = chat ] && f=$chat
      for r in $(seq 1 "$reps"); do
        line=$("$bin" moe-cache --model "$model" --trace "$f" --slots "$slots" --prefetch "$pf" --no-pin 2>&1 | tail -3)
        tok=$(printf '%s' "$line" | sed -n 's/.*decode [0-9]* tokens: \([0-9.]*\) tok\/s.*/\1/p' | tail -1)
        hits=$(printf '%s' "$line" | sed -n 's/.*hits \([0-9.]*\)%,.*/\1/p' | tail -1)
        pre=$(printf '%s' "$line" | sed -n 's/.*prefetched \([0-9.]*\)%,.*/\1/p' | tail -1)
        was=$(printf '%s' "$line" | sed -n 's/.*(\([0-9.]*\)% wasted).*/\1/p' | tail -1)
        rd=$(printf '%s' "$line" | sed -n 's/.*read \([0-9.]*\) GB.*/\1/p' | tail -1)
        load=$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo ?)
        printf "%s\t%s\t%s\t%s%%\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$pf" "$tr" "$slots" "$pct" "$r" \
               "${tok:-?}" "${hits:-?}" "${pre:-?}" "${was:-?}" "${rd:-?}" "$load" "$cores" >> "$out"
        echo "  $pf/$pct%/$tr/rep$r -> ${tok:-?} tok/s (hits ${hits:-?}%, load $load/$cores)"
      done
    done
  done
done
echo "wrote $out"
