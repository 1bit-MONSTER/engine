#!/bin/sh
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

# engine#3868 step 3: the build's half of the per-stick record. `1bit-model-get --record-staged` itself is measured in
# model_get_test; what this measures is the CALL, because that is the half no runner can reach any other way - an image
# build needs root, mkfs.ext4 and the release's SFS set, so a test can only read the script. The failure this arm
# exists for has no other witness: if those four lines disappear, move above the model copy, or lose their `|| exit 1`,
# every image ships a record that calls no model `shipped` - which is exactly how a stick installed before the record
# existed reads, so nothing downstream could tell a broken build from an old stick.
#
# What is asserted, and why each one:
#   1. the call happens once, and it is `1bit-model-get --record-staged` from the image's own embed tree;
#   2. it records `$d/models` - the directory the copies above it wrote into, not some other tree;
#   3. it runs AFTER the model copy and BEFORE `mkfs.ext4 -d "$d"`, which is what makes the record travel in the image;
#   4. a failure REFUSES the image instead of leaving a record-less stick.
set -u
export PYTHONDONTWRITEBYTECODE=1   # running the embed python tools must not leave __pycache__ in the source tree
here=$(cd "$(dirname "$0")" && pwd)
mk="$here/../os/v3/puppy/mkimage.sh"
get="$here/../os/v3/puppy/embed/usr/local/bin/1bit-model-get"
[ -f "$mk" ] || { echo "mkimage_record_test: FAIL: no $mk"; exit 1; }
[ -f "$get" ] || { echo "mkimage_record_test: FAIL: no $get"; exit 1; }

work=$(mktemp -d "${TMPDIR:-/tmp}/1bit-mkimage-record.XXXXXX") || exit 1
trap 'rm -rf "$work"' EXIT
fails=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; fails=$((fails + 1)); }
check() {   # what, got, want
    if [ "$2" = "$3" ]; then ok "$1"; else bad "$1"; printf '       got:  %s\n       want: %s\n' "$2" "$3"; fi
}
has() {     # what, haystack, needle
    case $2 in *"$3"*) ok "$1" ;; *) bad "$1"; printf '       missing: %s\n' "$3" ;; esac
}

# --- the flag the build uses is the flag that writes `shipped` -----------------------------------------------------
# A staged tree in both shapes mkimage puts on the data partition, through the same entry point the build calls, so a
# renamed or repurposed flag fails here rather than at the next image cut.
ship="$work/ship"; mkdir -p "$ship/models/a-model" "$work/rec"
printf 'gguf\n' > "$ship/models/whole.gguf"
printf 'q4nx\n' > "$ship/models/a-model/model.q4nx"
out=$(ONEBIT_MODELS_DIR="$ship/models" python3 "$get" --record-staged 2>&1)
has "the step the build runs says what it recorded" "$out" \
    "recorded 2 shipped model(s) in $ship/models/models.json"
has_shipped=$(ONEBIT_MODELS_DIR="$ship/models" python3 "$get" --record 2>&1)
check "both staged shapes are on the record, shipped" "$has_shipped" \
    "a-model	release	shipped
whole	release	shipped"
# A tree with no model at all is not an error (an image with no models is allowed), but it must SAY so rather than
# write an empty record that would then read as an image that shipped nothing.
printf 'not a model\n' > "$ship/models/README"
out=$(ONEBIT_MODELS_DIR="$work/rec" python3 "$get" --record-staged 2>&1)
has "a directory with nothing staged is reported, not recorded" "$out" \
    "no record written: $work/rec holds no *.gguf and no */model.q4nx"
[ ! -e "$work/rec/models.json" ] && ok "and it writes no record" || bad "and it writes no record"

# --- the call site --------------------------------------------------------------------------------------------------
n=$(grep -cF -- '--record-staged' "$mk")
check "the build runs the record step, once" "$n" 1
l_record=$(grep -nF -- '--record-staged' "$mk" | cut -d: -f1)
l_tool=$(grep -nF 'embed/usr/local/bin/1bit-model-get' "$mk" | cut -d: -f1)
l_models=$(grep -nF 'ONEBIT_MODELS_DIR="$d/models"' "$mk" | cut -d: -f1)
l_copy=$(grep -nF 'cp -a "$dir" "$d/models/"' "$mk" | cut -d: -f1)
l_branch=$(grep -nF 'if [ -n "${MODELS:-}" ]' "$mk" | cut -d: -f1)
l_mkfs=$(grep -nF 'mkfs.ext4 -q -F -L 1BIT-DATA' "$mk" | cut -d: -f1)
for _l in "$l_record" "$l_tool" "$l_models" "$l_copy" "$l_branch" "$l_mkfs"; do
    case $_l in '' | *[!0-9]*) echo "mkimage_record_test: FAIL: could not locate a line in $mk"; exit 1 ;; esac
done
# The call is one statement spanning the flag's line and the two around it: the tool and the directory on the line
# above, the refusal below.
check "it records the directory the models were copied into" "$l_models" "$((l_record - 1))"
check "it is the image's own model tool" "$l_tool" "$((l_record - 1))"
check "it runs inside the models branch" "$( [ "$l_record" -gt "$l_branch" ] && echo yes || echo no )" yes
check "it runs after the model copy" "$( [ "$l_record" -gt "$l_copy" ] && echo yes || echo no )" yes
check "it runs before the data partition is built from that tree" \
    "$( [ "$l_record" -lt "$l_mkfs" ] && echo yes || echo no )" yes
# A record-less image must not be produced silently: the refusal is the point of running it inside the build at all.
_statement=$(sed -n "$((l_record - 1)),$((l_record + 1))p" "$mk")
case $_statement in *'|| {'*) ok "a failed record refuses the image" ;; *) bad "a failed record refuses the image" ;; esac
case $_statement in *'exit 1'*) ok "and the refusal exits" ;; *) bad "and the refusal exits" ;; esac

# --- the signature over that record (engine#3868 signing decision, 2026-12-10) ---------------------------------------
# Without this block the record exists but nothing can vouch for it, so every model on a release image reads
# `unverifiable` - byte-identical to a dev-stick build that never signed, which is why no other witness can tell a
# missing signature from an unsigned build. What is asserted, and why each one:
#   1. it signs `$d/models/models.json` - the file the record step above wrote - with the release key;
#   2. over a digest of that file, in the shape the verifier reads back (`<hex>  models.json` beside the record);
#   3. with `--domain stick-record`, so the signature cannot be read as the catalogue's or the release's;
#   4. AFTER the record and BEFORE `mkfs.ext4 -d "$d"`, which is what makes it travel in the image;
#   5. a failure REFUSES the image, and a build without a key SAYS the stick is unverifiable.
l_sig=$(grep -nF 'sign "$d/models/models.json.sha256"' "$mk" | head -1 | cut -d: -f1)
l_sums=$(grep -nF 'sha256sum models.json > models.json.sha256' "$mk" | cut -d: -f1)
for _l in "$l_sig" "$l_sums"; do
    case $_l in '' | *[!0-9]*) echo "mkimage_record_test: FAIL: could not locate the record signature in $mk"; exit 1 ;; esac
done
check "it signs a digest of the record file the step above wrote" \
    "$( [ "$l_sums" -lt "$l_sig" ] && echo before || echo after )" before
check "it signs after the record is written" "$( [ "$l_sig" -gt "$l_record" ] && echo yes || echo no )" yes
check "it signs before the data partition is built from that tree" \
    "$( [ "$l_sig" -lt "$l_mkfs" ] && echo yes || echo no )" yes
_sigblock=$(sed -n "$((l_sig - 4)),$((l_sig + 4))p" "$mk")
case $_sigblock in *'models.json.sha256 >'*) bad "it writes the record digest beside the record" ;;
    *) case $_sigblock in *'sha256sum models.json > models.json.sha256'*)
        ok "it writes the record digest beside the record" ;; *) bad "it writes the record digest beside the record" ;; esac ;; esac
case $_sigblock in *'--key "$RELEASE_KEY"'*) ok "with the release key" ;; *) bad "with the release key" ;; esac
case $_sigblock in *'--domain stick-record'*) ok "and the record's own domain, not the catalogue's" ;;
    *) bad "and the record's own domain, not the catalogue's" ;; esac
# the same two-line refusal shape the set signature uses: a failed signature must not leave an image behind
case $_sigblock in *'exit 1'*) ok "a failed record signature refuses the image" ;; *) bad "a failed record signature refuses the image" ;; esac
# a build with no key still builds - it just says, in the build log, that the stick will read unverifiable
_unsigned=$(grep -F 'no RELEASE_KEY' "$mk" | grep -c 'unverifiable')
check "a build without a key says the stick reads unverifiable" "$_unsigned" 1

if [ "$fails" -gt 0 ]; then echo "mkimage_record_test: $fails FAILED"; exit 1; fi
echo "mkimage_record_test: ok"
