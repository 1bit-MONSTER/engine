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
#
# 1bit-release-check: ONE command that says PASS or FAIL for a booted 1bit OS image.
#
# This is the release row as a command, not a judgement call. Run it on the live stick from the
# console, or over SSH (`ssh root@<box> 1bit-release-check`), and again after installing to disk.
# Every check prints PASS, FAIL or SKIP(reason) on its own line; any FAIL sets a non-zero exit and
# the transcript is appended to /data/release-check.log.
#
# Rows that cannot PASS without the hardware are marked SKIP in a VM (Lemonade hides its onebit
# entries on a machine with no AMD GPU or NPU, and there is no HRX or NPU device to run them on):
# gpu, npu, models, chat-hrx, chat-loom, chat-npu, chat-npu-followup, chat-npu-stream, chat-npu-ladder, chat-npu-queue, chat-npu-queue-plain,
# chat-npu-concurrent. Everything else - mode, kernel,
# Secure Boot, Lemonade up with its key, the stick's GGUF answering on vulkan, `lemonade bench`, the sealed NPU
# sets and the signed manifests over them, the licences and the image identity - is checked in the VM as well.
# npu-idle-evict reads the file the v3 appliance's boot step writes, so it needs no hardware: on a 1bit OS boot (and
# any v3 VM) it is PASS or FAIL, while on the os/mini CI/VM target it is a SKIP because that image starts lemond
# without the step (engine#3437).
set -u

LOG=/data/release-check.log
FAILS=0
ROWS=0
PASSES=0
SKIPS=0
SKIPPED=      # every row that skipped, for the footer: a SKIP is not a pass (engine#3353)
say() { printf '%s\n' "$*"; [ -w /data ] 2>/dev/null && printf '%s\n' "$*" >> "$LOG" 2>/dev/null; return 0; }
pass() { ROWS=$((ROWS + 1)); PASSES=$((PASSES + 1)); say "PASS  $1 : $2"; }
fail() { ROWS=$((ROWS + 1)); FAILS=$((FAILS + 1)); say "FAIL  $1 : $2"; }
HW_SKIPPED=   # the hardware-only rows that actually skipped, for the footer; empty means none did
skip() {
    ROWS=$((ROWS + 1)); SKIPS=$((SKIPS + 1)); SKIPPED="${SKIPPED:+$SKIPPED,}$1"
    case "$1" in gpu|npu|npu-power|hrx-placement|models|chat-hrx|chat-npu|chat-npu-followup|chat-npu-stream|chat-npu-ladder|chat-loom|chat-npu-queue|chat-npu-queue-plain|chat-npu-concurrent) HW_SKIPPED="${HW_SKIPPED:+$HW_SKIPPED, }$1" ;; esac
    say "SKIP  $1 : $2"
}
# A check that DIES must not take the evidence - or the NPU - with it. Measured on the c27 board (5 Nov 2026 21:52Z):
# bash killed this script at `PPID=$!` (a readonly builtin), so five rows of a later run were refused with
# `code 102: No such device` and the appliance's own u4-release-check row reded as "no RESULT line; rc=1" with nothing
# to act on. The turn that was mid-flight when the script died kept a hwctx in the driver; the next backend's
# `Init hwctx` was refused (ret -19, 21:55:37Z) and 20 s later the watchdog TDR'd and power-cycled the device
# (21:55:52Z). So: the footer announces itself (a death before it says so in the log, so the RESULT line is never
# silently missing), and a death ends the NPU turn (unload -> lemond stops the backend -> the context is released).
RC_FOOTER=
rc_on_exit() {
    [ -n "$RC_FOOTER" ] && return 0        # a normal run already printed its RESULT and owns the device state
    say "RESULT: FAIL (this check died before its footer: $ROWS row(s) ran - $PASSES PASS, $SKIPS SKIP, $FAILS FAIL - read the line above)"
    [ -n "${NPU:-}" ] && [ -n "${API:-}" ] || return 0
    got --header='Content-Type: application/json' --post-data='{}' "$API/api/v1/unload" >/dev/null 2>&1
    return 0
}
trap rc_on_exit EXIT
# A row that holds the NPU can hold it for a minute or two (a fresh backend per ladder rung, a 512-token turn),
# and on the owner's console that is indistinguishable from a hung check - which is what the board operator
# reported. So each NPU row announces itself before it starts. Not a row: the prefix is `info` so a harness that
# greps PASS/FAIL/SKIP is unaffected, and ROWS does not move.
# The GUI banner the brief also asked for ("if cheap") is not cheap (a status endpoint plus a poller), so the
# console line is what ships and the hand-off says the banner did not.
# Two guards are pi-release's, from their npu-console-notice row, and both are measured facts rather than caution:
# an X session owning the VT is graphics mode, where a text write corrupts what the person sees (the appliance can
# have a desktop session - the u2-desktop-session row exists for exactly that), and a headless boot may have no
# writable tty1 at all, so /dev/console is the fallback. Nothing here can fail a row.
npu_note() {  # <row>
    [ -e /tmp/.X11-unix/X0 ] && return 0
    for _d in /dev/tty1 /dev/console; do
        [ -c "$_d" ] && [ -w "$_d" ] || continue
        printf '\n1bit-release-check: %s is holding the NPU (this can take a minute)\n' "$1" > "$_d" 2>/dev/null && break
    done
    say "info  $1 : holding the NPU (this can take a minute)"
}
# Every fetch is capped. Without that, a Lemonade that accepts the connection and never answers hangs
# the whole check with no output - measured on the release candidate: 1bit-release-check sat in the
# lemonade row until an external 20-minute limit killed the run, which on the owner's console would
# look like a hung machine rather than a failed check.
got() { wget -q -T 15 -t 1 -O - "$@" 2>/dev/null ||
        curl -sf --connect-timeout 5 --max-time 20 "$@" 2>/dev/null; }

# The FIRST HRX request on a fresh stick is not a 20-second operation: the one-hop backend JIT-compiles
# its Loom kernels before it can answer, so chat-hrx reported "no answer" on candidate 10 while the exec
# chain was working perfectly (lemond: "one hop: /opt/1bit-llama/llama-server on port 8002").
# MEASURED on the board once the runtime was right: cold 2 s (66 cache files), warm 80 ms, then 120 tokens
# in 383 ms. So this is not a minutes-long operation and the cap need not be minutes either: 120 s is 60x
# the measured cold start - enough that a first-run JIT cannot fail the row, short enough that a genuinely
# hung backend still fails this row instead of stalling the whole check. Only the HRX chat row uses it.
got_slow() { wget -q -T 120 -t 1 -O - "$@" 2>/dev/null ||
             curl -sf --connect-timeout 5 --max-time 120 "$@" 2>/dev/null; }

# HTTP status of a request: 000 when nothing answered at all. A refusal has to be *proved* by its
# status, not inferred from an empty body: the unprepared stick returns an empty body to the keyless
# probe and the old row counted that as a refusal (it false-PASSED).
status() {
    c=
    if command -v curl >/dev/null 2>&1; then
        c=$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "$@" 2>/dev/null)
    fi
    if [ -z "$c" ] || [ "$c" = 000 ]; then
        if command -v wget >/dev/null 2>&1; then
            c=$(wget -S -O /dev/null --timeout=10 "$@" 2>&1 | sed -n 's/.*HTTP\/1\.[01] \([0-9][0-9][0-9]\).*/\1/p' | head -1)
        fi
    fi
    printf '%s' "${c:-000}"
}

# The Authorization header, and ONLY when this machine has a key (cycle 21, item 9a's other half, from the c20
# board). Blank mode is the shipped state and its contract is stock Lemonade's: a request with NO header at all.
# Cycle 20 sent `Authorization: Bearer none` on every call to keep one code path; on the board a header-less curl
# answered 200 and the NPU answered long then short with 0 TDR, so the header-less shape is the one that worked.
# Defined next to the fetchers so the keyed and blank shapes cannot drift apart.
auth_get() {  # <url>
    if [ -n "$KEY" ]; then got --header="Authorization: Bearer $KEY" "$1"; else got "$1"; fi
}
auth_status() {  # <url> -> HTTP status
    if [ -n "$KEY" ]; then status --header="Authorization: Bearer $KEY" "$1"; else status "$1"; fi
}
# The fetcher for a POST. `got`/`got_slow` try wget first and pass their arguments through unchanged, but
# a POST body is spelled differently by the two tools: wget takes `--post-data`, curl takes `--data`.
# Measured on this box while exercising the laya row: with wget absent and curl present, every POST row
# read an empty body and reported "no answer" for a server that had answered - a false FAIL on exactly the
# installed-to-disk run the release check is meant to prove. So the POST path picks its own fetcher.
# RELEASE_CHECK_FETCHER=wget|curl forces one, which is how both branches get exercised.
post_fetch() {  # <json body> <url> [slow]
    _cap=20; [ "${3:-}" = slow ] && _cap=120
    _f=${RELEASE_CHECK_FETCHER:-}
    if [ -z "$_f" ]; then
        if command -v wget >/dev/null 2>&1; then _f=wget; else _f=curl; fi
    fi
    if [ -n "$KEY" ]; then _auth="Authorization: Bearer $KEY"; else _auth=; fi
    if [ "$_f" = curl ]; then
        if [ -n "$_auth" ]; then
            curl -sf --connect-timeout 5 --max-time "$_cap" --header='Content-Type: application/json' \
                 --header="$_auth" --data "$1" "$2" 2>/dev/null
        else
            curl -sf --connect-timeout 5 --max-time "$_cap" --header='Content-Type: application/json' \
                 --data "$1" "$2" 2>/dev/null
        fi
    else
        if [ -n "$_auth" ]; then
            wget -q -T "$_cap" -t 1 -O - --header='Content-Type: application/json' \
                 --header="$_auth" --post-data="$1" "$2" 2>/dev/null
        else
            wget -q -T "$_cap" -t 1 -O - --header='Content-Type: application/json' \
                 --post-data="$1" "$2" 2>/dev/null
        fi
    fi
}

# ── `code 102` is a WAIT, not a verdict (TOS3-C29 item 2; c28 board, 5 Nov 2026) ─────────────────
# The NPU driver gives the accelerator to ONE client. When that client exits, 0011v2 frees the partition about
# 2 s later, and for those seconds every new client is refused with
#   npu runtime: device error (code 102): No such device
# Measured on the c28 board: this check ran straight after its own NPU rows released the device and 8 of 25 rows
# reded on that window, so a healthy appliance read as broken. (Worse, the failed run left a turn in flight and
# the driver TDR'd 15 s later - see PR #1177.) So a reply carrying code 102 is retried with a 1 s back-off, up to
# NPU_WAIT seconds, and the footer says how long was spent waiting. A 102 that outlives the window is reported
# unchanged: the wait shortens a transient, it does not excuse a device that stays gone.
NPU_WAIT=${NPU_WAIT:-10}
# The counter has to be a FILE: every reply is read through $( ), so the retry runs in a subshell and a plain variable
# set in there never reaches the footer (measured while proving this block - the wait worked and the footer said 0 s).
NPU_WAITFILE=${NPU_WAITFILE:-/tmp/.1bit-npu-waited.$$}
_npu_102() {  # <reply> -> 0 when the backend named the refusal, with its own words
    case "$1" in *'code 102'*) return 0 ;; esac
    return 1
}
_npu_waited() {  # <seconds spent backing off>
    [ "${1:-0}" -gt 0 ] 2>/dev/null && printf '%s\n' "$1" >> "$NPU_WAITFILE" 2>/dev/null
    return 0
}

auth_post() {  # <json body> <url> [slow] -> the reply
    _r=$(post_fetch "$1" "$2" "${3:-}")
    _w=0
    while _npu_102 "$_r" && [ "$_w" -lt "$NPU_WAIT" ]; do
        sleep 1; _w=$((_w + 1))
        _r=$(post_fetch "$1" "$2" "${3:-}")
    done
    _npu_waited "$_w"
    printf '%s' "$_r"
}

# A POST whose *status and headers* are the evidence (engine#1024's non-streamed arm answers 503 + Retry-After, so the
# body alone says nothing and got/get_slow hide both). Writes the body to $3 and prints "<status> <retry-after>".
# The same back-off, for the arm whose evidence is the status and headers: a non-streamed client refused code 102
# must be asked again rather than reported as "no HTTP status at all", which is what the c28 board said about a
# request the partition had simply not freed for yet.
post_watch_once() {  # <json body> <url> <file for the body>
    : > "$3"
    if command -v curl >/dev/null 2>&1; then
        # engine#3287: curl's own options. This branch had wget's (--header=, --post-data=), which curl rejects before it
        # sends anything, so every curl image reported "no HTTP status at all" for a serve that answered 503 in 5 s.
        if [ -n "$KEY" ]; then
            curl -s -m 200 -D "$3.headers" -o "$3" -w '%{http_code}' \
                 -H 'Content-Type: application/json' -H "Authorization: Bearer $KEY" \
                 --data-binary "$1" "$2" 2>/dev/null
        else
            curl -s -m 200 -D "$3.headers" -o "$3" -w '%{http_code}' \
                 -H 'Content-Type: application/json' --data-binary "$1" "$2" 2>/dev/null
        fi
    else
        # No curl on this image: wget can still prove a refusal, but it discards the body, so say what is missing.
        wget -S -O "$3" -T 200 --header='Content-Type: application/json' --post-data="$1" "$2" >"$3.headers" 2>&1
        printf '%s' "$(sed -n 's/.*HTTP\/1\.[01] \([0-9][0-9][0-9]\).*/\1/p' "$3.headers" | head -1)"
    fi
    printf ' '
    sed -n 's/^[Rr]etry-[Aa]fter: *//p' "${3}.headers" 2>/dev/null | tr -d '\r' | head -1
}

auth_post_watch() {  # <json body> <url> <file for the body>
    _s=$(post_watch_once "$1" "$2" "$3")
    _w=0
    while _npu_102 "$(cat "$3" 2>/dev/null)" && [ "$_w" -lt "$NPU_WAIT" ]; do
        sleep 1; _w=$((_w + 1))
        _s=$(post_watch_once "$1" "$2" "$3")
    done
    _npu_waited "$_w"
    printf '%s' "$_s"
}

# Readiness: on a cold stick lemond takes tens of seconds to answer its first request (catalog, web
# app, engine spawn). The capped fetches above then see "status 000" and the row fails although the
# server is fine - candidate 4 (25 Oct) failed exactly so, where candidate 3's uncapped wget had simply
# waited. So the port is polled with 2 s probes until anything answers, up to READY_WAIT seconds; only
# then do the capped assertions run. A server that never answers gets its own row (lemonade_ready
# false), distinct from a wrong key. The caps on the assertions stay: they are what keep the
# 20-minute hang from coming back.
READY_WAIT=${READY_WAIT:-120}
lemonade_ready() {
    i=0
    while [ "$i" -lt "$READY_WAIT" ]; do
        if command -v curl >/dev/null 2>&1; then
            c=$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "$API/api/v1/models" 2>/dev/null)
        else
            c=$(wget -S -O /dev/null --timeout=2 -t 1 "$API/api/v1/models" 2>&1 | sed -n 's/.*HTTP\/1\.[01] \([0-9][0-9][0-9]\).*/\1/p' | head -1)
        fi
        case "${c:-000}" in 000) ;; *) say "      lemond answered $API after ${i}s (status $c)"; return 0 ;; esac
        sleep 2; i=$((i + 2))
    done
    return 1
}

# The lemonade row, decided from what the two probes returned. Pure, so tests/release_check_row.sh can
# drive it (os/mini/release-check.sh --self-test): <keyed status> <keyed body> <keyless status>.
lemonade_verdict() {
    ws=$1; body=$2; ns=$3
    case "$ws" in
        200) ;;
        000) printf 'FAIL no answer with the key from /data/lemonade/lemond.conf (status 000; see /tmp/lemond.log)'; return 0 ;;
        *) printf 'FAIL the server answered %s with the key (wanted 200)' "$ws"; return 0 ;;
    esac
    case "$body" in
        *'"data"'*|*'"models"'*) ;;
        *) printf 'FAIL the keyed request answered 200 but not a model list: %.60s' "$body"; return 0 ;;
    esac
    case "$ns" in
        401|403) printf 'PASS answers on %s with the API key, and refuses it without (status %s)' "$API" "$ns" ;;
        200) printf 'FAIL answers on %s, but also answers WITHOUT the key (status 200)' "$API" ;;
        *) printf 'FAIL the keyless probe answered %s, not a refusal: the key is not proved to be enforced' "$ns" ;;
    esac
}

# The same row for BLANK mode (cycle 20, the shipped default): no key on the machine, so what it asserts is the
# other contract - the server answers 200 and a model list WITHOUT any Authorization header. Pure as well:
# <keyless status> <keyless body>.
lemonade_verdict_blank() {
    ns=$1; body=$2
    case "$ns" in
        200) ;;
        401|403) printf 'FAIL no key is configured, but %s refuses a keyless request (status %s): the appliance is locked out of its own server' "$API" "$ns"; return 0 ;;
        000) printf 'FAIL no answer from %s without a key (status 000; see /tmp/lemond.log)' "$API"; return 0 ;;
        *) printf 'FAIL the keyless probe answered %s, not 200' "$ns"; return 0 ;;
    esac
    case "$body" in
        *'"data"'*|*'"models"'*) printf 'PASS answers on %s without a key (blank mode: anyone on this network can use it)' "$API" ;;
        *) printf 'FAIL answered 200 but not a model list: %.60s' "$body" ;;
    esac
}

# The model list the rows below read (engine #945). In blank mode the keyless body IS the list; in keyed mode
# the authenticated one is. Pure and chosen in ONE place, so a mode that sets $BODY and forgets $MODELS cannot
# report a healthy server as dead and skip every chat/bench row behind it. <keyed body> <keyless body>
models_list() {
    if [ -n "${1:-}" ]; then printf '%s' "$1"; else printf '%s' "${2:-}"; fi
}

# The sealed-set manifest rule (engine #574). Sealing is confidentiality: the kernel files are
# 1BPKCRYP ciphertext and the loader opens them with the kernel key. A set re-sealed by another key,
# or swapped for a different set that also decrypts, is indistinguishable from ours by that alone.
# So every set ships manifest.json - every file it carries, with the sha256 of its ciphertext - and
# manifest.sig, an Ed25519 signature over those bytes by the release signing key (tools/seal_manifest.py
# write). This function is the half that needs no key: the set's files and its manifest must be the
# same set of files. Pure, so --self-test drives it and the row below uses the same code.
seal_manifest_problems() {  # <set dir>: one line per problem, nothing and status 0 when sound
    _sd=$1 _bad=0 _rel= _f= _sz= _h= _m=0 _n=
    # Two schemes ship: a signed manifest whose first line is `npumanifest 2` (one "<sha256> <size> <path>" line per
    # kernel, ELFs at <id>/layer1.elf) and the older format-1 manifest.json over 1BPKCRYP ciphertext. The newer one is
    # checked by matching each listed triple against the bytes on disk; its signature is over the manifest and the
    # engine verifies that at load, so this half needs no key either way.
    if [ -f "$_sd/manifest" ] && [ "$(head -c 13 "$_sd/manifest" 2>/dev/null)" = "npumanifest 2" ]; then
        [ -f "$_sd/manifest.sig" ] || { printf 'no manifest.sig: the manifest is not signed\n'; _bad=1; }
        [ "$(wc -c <"$_sd/manifest.sig" 2>/dev/null | tr -d ' ')" = 64 ] || { printf 'manifest.sig is not a 64-byte signature\n'; _bad=1; }
        while read -r _h _sz _rel; do
            case "$_h" in *[!0-9a-f]*|"") continue ;; esac
            [ "${#_h}" = 64 ] || continue
            [ -f "$_sd/$_rel" ] || { printf '%s is listed but absent\n' "$_rel"; _bad=1; continue; }
            [ "$(wc -c <"$_sd/$_rel" | tr -d ' ')" = "$_sz" ] || { printf '%s is not the size the manifest lists\n' "$_rel"; _bad=1; }
            [ "$(sha256sum "$_sd/$_rel" | cut -c1-64)" = "$_h" ] || { printf '%s is not the sha256 the manifest lists\n' "$_rel"; _bad=1; }
            _m=$((_m + 1))
        done <"$_sd/manifest"
        _n=$(grep -cE '^[0-9a-f]{64} [0-9]+ ' "$_sd/manifest" 2>/dev/null || true)
        [ "${_n:-0}" = "$_m" ] || { printf 'the manifest lists %s file(s), %s matched\n' "${_n:-0}" "$_m"; _bad=1; }
        return $_bad
    fi
    if [ ! -f "$_sd/manifest.json" ]; then
        printf 'no signed manifest: the set was never signed\n'
        return 1
    fi
    [ -f "$_sd/manifest.sig" ] || { printf 'no manifest.sig: the manifest is not signed\n'; _bad=1; }
    for _f in $(find "$_sd" -type f 2>/dev/null); do
        case "${_f##*/}" in manifest.json|manifest.sig) continue ;; esac
        _m=$((_m + 1)); _rel=${_f#"$_sd"/}
        _sz=$(wc -c <"$_f" | tr -d ' ')
        _h=$(sha256sum "$_f" 2>/dev/null | cut -c1-64)
        # the manifest is one file per line, keys in this order, so a plain grep can read it
        if ! grep -qF "{\"path\": \"$_rel\", \"size\": $_sz, \"sha256\": \"$_h\"}" "$_sd/manifest.json"; then
            printf '%s is not in the set manifest with the sha256 of its bytes\n' "$_rel"
            _bad=1
        fi
    done
    _n=$(grep -c '"sha256":' "$_sd/manifest.json" 2>/dev/null || true)
    [ "${_n:-0}" = "$_m" ] || {
        printf 'the manifest lists %s file(s), the set carries %s\n' "${_n:-0}" "$_m"
        _bad=1
    }
    return $_bad
}

# The NPU chat row's follow-up decision (engine #911). The board's cycle-17 demo lost the second
# turn after a long first one - 0 chunks, then one amdxdna TDR - while this check's single short
# prompt stayed green, so a row is needed that asks twice and looks at the kernel log. Pure, so
# --self-test drives it and the row below uses the same code:
#   <turn 1 body> <turn 2 body> <TDRs before> <TDRs after>
followup_verdict() {
    _r1=$1 _r2=$2 _t0=$3 _t1=$4
    case "$_r1" in
        *'"error"'*) printf 'FAIL the long turn answered an error: %.100s' "$_r1"; return 0 ;;
        *'"finish_reason"'*) ;;
        *) printf 'FAIL the long turn did not finish: %.100s' "${_r1:-no body}"; return 0 ;;
    esac
    case "$_r2" in
        *'"error"'*) printf 'FAIL the follow-up answered an error: %.100s' "$_r2"; return 0 ;;
    esac
    if [ -z "$(json_str "$_r2" content)" ] && [ -z "$(json_str "$_r2" reasoning_content)" ]; then
        printf 'FAIL the follow-up gave no content and no reasoning: %.100s' "${_r2:-no body}"; return 0
    fi
    case "$_r2" in
        *'"finish_reason"'*) ;;
        *) printf 'FAIL the follow-up came back without a finish_reason, i.e. a cut reply: %.100s' "$_r2"; return 0 ;;
    esac
    # An unreadable kernel log (empty count) is said out loud rather than counted as clean.
    if [ -z "$_t0" ] || [ -z "$_t1" ]; then
        printf 'PASS the follow-up answered; the kernel log was not readable, so no TDR was ruled out'
        return 0
    fi
    if [ "$_t1" -gt "$_t0" ]; then
        printf 'FAIL the NPU logged a TDR during the two turns (%s -> %s): see dmesg' "$_t0" "$_t1"; return 0
    fi
    printf 'PASS the follow-up answered after a long turn, no TDR (still %s)' "$_t1"
}

# The NPU row's STREAMING decision (engine #911, c21 board 2026-11-04). The page streams, and a stream can
# fail after its 200: the engine answers a mid-generation failure with `data: {"error":...}` inside the body,
# so the HTTP status says nothing at all - on the board two such 200s carried "npu runtime: invalid call (code
# 614): state 8, run 0 of 28" while every row that looks at a status stayed green. Pure, so --self-test drives
# it and the row below uses the same code: <sse body> <TDRs before> <TDRs after>.
stream_verdict() {
    _b=$1 _t0=$2 _t1=$3
    case "$_b" in
        '') printf 'FAIL nothing came back at all'; return 0 ;;
    esac
    case "$_b" in
        *'"error"'*) printf 'FAIL the reply carried an error inside the stream: %.100s' \
                          "$(printf '%s' "$_b" | sed -n 's/.*"message"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -1)"
                      return 0 ;;
    esac
    case "$_b" in
        # '[[]' outside the quotes is a literal '['; inside them the shell would take the text as-is and the
        # pattern would never match, and unquoted '[DONE]' is a character class (the 'perfopt+' trap again)
        *'data: '[[[]DONE]*) ;;
        *) printf 'FAIL the stream ended without data: [DONE], so the backend stopped mid-reply: %.80s' "$_b"
           return 0 ;;
    esac
    _n=$(printf '%s' "$_b" | grep -oE '"(content|reasoning_content)":"[^"]' | wc -l | tr -d ' ')
    [ "${_n:-0}" -gt 0 ] || { printf 'FAIL the stream carried no text chunk at all'; return 0; }
    if [ -z "$_t0" ] || [ -z "$_t1" ]; then
        printf 'PASS %s text chunk(s) and [DONE]; the kernel log was not readable, so no TDR was ruled out' "$_n"
        return 0
    fi
    [ "$_t1" -gt "$_t0" ] && { printf 'FAIL the NPU logged a TDR during the turn (%s -> %s): see dmesg' "$_t0" "$_t1"; return 0; }
    printf 'PASS %s text chunk(s) and [DONE] over the stream, no TDR (still %s)' "$_n" "$_t1"
}

# The NPU row's BUSY decision (engine#1024, c23 board 2026-11-04). A single-user appliance's second chat has to
# queue behind the first, not be refused. On the board the owner's chat got
# `{"message":"the NPU is busy with another request"}` inside a 200, because the serve waited --queue-ms (5 s) for
# the device and gave up while the check's own 1000-token ladder row held it for 14 s. The refusal is a frame in
# the body, so a row that looks at the status passes it. Pure, so --self-test drives it and the row below uses the
# same code: <the long chat's body> <the queued chat's body> <TDRs before> <TDRs after>.
queue_verdict() {
    _q1=$1 _q2=$2 _t0=$3 _t1=$4
    case "$_q1" in
        '') printf 'FAIL the long chat, which owns the device, came back empty'; return 0 ;;
        *'"error"'*) printf 'FAIL the long chat answered an error: %.100s' "$_q1"; return 0 ;;
    esac
    case "$_q2" in
        ''|'000') printf 'FAIL the queued chat came back empty: a refusal still has a body, so this is a dropped request'
                   return 0 ;;
    esac
    case "$_q2" in
        *'"error"'*) printf 'FAIL the second chat was refused while the device was busy: %.120s' \
                          "$(printf '%s' "$_q2" | sed -n 's/.*"message"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -1)"
                     return 0 ;;
    esac
    case "$_q2" in
        *'data: '[[[]DONE]*) ;;
        *) printf 'FAIL the queued chat ended without data: [DONE], so it was cut rather than answered: %.80s' "$_q2"
           return 0 ;;
    esac
    _qn=$(printf '%s' "$_q2" | grep -oE '"(content|reasoning_content)":"[^"]' | wc -l | tr -d ' ')
    [ "${_qn:-0}" -gt 0 ] || { printf 'FAIL the queued chat carried no text chunk at all: a queue that ends in silence is the #911 shape'
                               return 0; }
    if [ -z "$_t0" ] || [ -z "$_t1" ]; then
        printf 'PASS the second chat queued behind a 1000-token turn and answered (%s chunk(s), [DONE]); the kernel log was not readable, so no TDR was ruled out' "$_qn"
        return 0
    fi
    [ "$_t1" -gt "$_t0" ] && { printf 'FAIL the NPU logged a TDR while the second chat queued (%s -> %s): see dmesg' "$_t0" "$_t1"
                               return 0; }
    printf 'PASS the second chat queued behind a 1000-token turn and answered (%s chunk(s), [DONE]), no TDR (still %s)' "$_qn" "$_t1"
}

# The same row's OTHER arm (engine#1024): a **non-streamed** request cannot be told it is queueing, so it must be
# REFUSED at its own short bound (`--queue-ms-plain`, 5000 ms on the appliance) with `503 + Retry-After` - not parked
# silently for the whole queue. Without this arm the row cannot see the path the fix's second half is about, because
# both of its chats stream. Pure, so --self-test drives it: <long chat body> <status> <refusal body> <Retry-After>
# <TDRs before> <TDRs after> [<1 if the long chat was still running when this one came back>] [<timing text>].
plain_queue_verdict() {
    _p1=$1 _ps=$2 _pb=$3 _pr=$4 _t0=$5 _t1=$6
    case "$_p1" in
        *'data: '[[[]DONE]*) ;;
        *) printf 'FAIL the long (1000-token) chat, which owns the device, came back without data: [DONE]: %.120s' "${_p1:-no body}"
           return 0 ;;
    esac
    case "$_ps" in
        503) ;;
        000|'') printf 'FAIL the non-streamed chat got no HTTP status at all, so nothing can be said about its bound'
                return 0 ;;
        200) # engine#3318: a route that serves several requests at once answers this one ALONGSIDE the long chat. That
             # is a pass only when the answer is right and came back while the long chat was still running (arg 7 = 1);
             # a 200 after the long chat had finished is the old defect, a non-streamed request parked silently.
             if [ "${7:-0}" != 1 ]; then
                 # the timings tell a parked request from a slow box (review of #3381): seconds from the long chat's start
                 printf 'FAIL the non-streamed chat was ANSWERED while the device was still busy: the short bound did not apply%s' \
                        "${8:+ ($8)}"
                 return 0
             fi
             case "$_pb" in
                 *'1BIT OK'*) ;;
                 *) printf 'FAIL the non-streamed chat was served alongside the long one but did not answer 1BIT OK: %.120s' "${_pb:-empty body}"
                    return 0 ;;
             esac
             if [ -n "$_t0" ] && [ -n "$_t1" ] && [ "$_t1" -gt "$_t0" ]; then
                 printf 'FAIL the NPU logged a TDR during the non-streamed arm (%s -> %s): see dmesg' "$_t0" "$_t1"
                 return 0
             fi
             printf 'PASS the non-streamed chat was served alongside the long one (200, 1BIT OK, before the long chat ended): the NPU route serves requests concurrently (engine#3318)%s' \
                    "$([ -n "$_t0" ] && [ -n "$_t1" ] && printf ', no TDR (still %s)' "$_t1" || printf '; the kernel log was not readable, so no TDR was ruled out')"
             return 0 ;;
        *) printf 'FAIL the non-streamed chat answered %s, not the 503 + Retry-After a client can act on' "$_ps"
           return 0 ;;
    esac
    case "$_pb" in
        *device_busy*|*'the NPU is busy'*) ;;
        *) printf 'FAIL the 503 did not say the device is busy, so a client cannot tell it from a broken model: %.120s' "${_pb:-empty body}"
           return 0 ;;
    esac
    case "$_pr" in
        ''|*[!0-9]*) printf 'FAIL the 503 carried no numeric Retry-After (got "%s"), so the refusal names no wait' "${_pr:-none}"
                     return 0 ;;
    esac
    if [ -z "$_t0" ] || [ -z "$_t1" ]; then
        printf 'PASS the non-streamed chat was refused at its short bound (503, Retry-After %s) instead of waiting silently; the kernel log was not readable, so no TDR was ruled out' "$_pr"
        return 0
    fi
    [ "$_t1" -gt "$_t0" ] && { printf 'FAIL the NPU logged a TDR during the non-streamed arm (%s -> %s): see dmesg' "$_t0" "$_t1"
                               return 0; }
    printf 'PASS the non-streamed chat was refused at its short bound (503, Retry-After %s) instead of waiting silently, no TDR (still %s)' "$_pr" "$_t1"
}

# engine#3318: N chats at once on the NPU entry, each a known-answer question, all streamed. Every one must end in
# data: [DONE], carry no error frame, and contain its own answer: the gate for a route that serves several requests
# at once (a mixed-up slot answers another user's question, or nothing). A serve that runs one request at a time still
# passes - the others queue and answer - so the row is about correctness under concurrency, not speed; the wall time
# it prints is the number to compare. Pure over files, so --self-test drives it: <dir with u<i>.sse + u<i>.want> <n>
# <TDRs before> <TDRs after>.
concurrent_verdict() {
    _cd=$1 _cn=$2 _c0=$3 _c1=$4 _ci=0 _cok=""
    while [ "$_ci" -lt "$_cn" ]; do
        _cb=$(cat "$_cd/u$_ci.sse" 2>/dev/null) _cw=$(cat "$_cd/u$_ci.want" 2>/dev/null)
        case "$_cb" in
            '') printf 'FAIL chat %s of %s came back empty' "$((_ci + 1))" "$_cn"; return 0 ;;
            *'"error"'*) printf 'FAIL chat %s of %s answered an error: %.120s' "$((_ci + 1))" "$_cn" \
                              "$(printf '%s' "$_cb" | sed -n 's/.*"message"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -1)"
                         return 0 ;;
        esac
        case "$_cb" in
            *'data: '[[[]DONE]*) ;;
            *) printf 'FAIL chat %s of %s ended without data: [DONE]: %.80s' "$((_ci + 1))" "$_cn" "$_cb"; return 0 ;;
        esac
        _ct=$(printf '%s' "$_cb" | grep -oE '"content":"[^"]*"' | sed 's/^"content":"//; s/"$//' | tr -d '\n')
        # whole word, not substring: this row is the check for a slot handing a user the wrong text, so "Au" must not
        # pass inside "August" nor "42" inside "142" (review of #3381)
        if printf '%s' "$_ct" | grep -qw -- "$_cw"; then _cok="$_cok $((_ci + 1))"
        else printf 'FAIL chat %s of %s did not answer %s (said: %.80s)' "$((_ci + 1))" "$_cn" "$_cw" "${_ct:-nothing}"
             return 0
        fi
        _ci=$((_ci + 1))
    done
    if [ -z "$_c0" ] || [ -z "$_c1" ]; then
        printf 'PASS %s chats at once, every one answered its own question; the kernel log was not readable, so no TDR was ruled out' "$_cn"
        return 0
    fi
    [ "$_c1" -gt "$_c0" ] && { printf 'FAIL the NPU logged a TDR during %s concurrent chats (%s -> %s): see dmesg' "$_cn" "$_c0" "$_c1"
                               return 0; }
    printf 'PASS %s chats at once, every one answered its own question, no TDR (still %s)' "$_cn" "$_c1"
}

# The first value of a JSON key - quoted or not, since usage counts are bare numbers - for the row's
# small bodies (one line, one message: the same assumption chat() already makes).
json_str() { printf '%s' "$1" | sed -n "s/.*\"$2\"[[:space:]]*:[[:space:]]*\"\{0,1\}\([^\",}]*\)\"\{0,1\}.*/\\1/p" | head -1; }

# Text on its way into a JSON string: no control characters (a newline would end the line) and the
# two characters JSON escapes. Used to replay the long turn's own answer as the follow-up's history,
# as the web page does.
json_text() { printf '%s' "$1" | tr '\n\r\t' '   ' | sed 's/\\/\\\\/g; s/"/\\"/g'; }


laya_class_model() {  # <class> -> the model the shipped table names for it
    case "$1" in
        short)    printf 'Qwen3-0.6B-1bit' ;;
        prose)    printf 'ZAYA1-8B-1bit' ;;
        code)     printf 'Qwen3-Coder-30B-A3B-Instruct-1bit' ;;
        long_doc) printf 'Qwen3.8-27B-1bit' ;;
        *)        printf '' ;;
    esac
}

# The laya-auto row, decided from the router's own decision (docs/laya-first.md §7). Pure, so
# --self-test drives it: <response body carrying x_lemonade_route> <class> <model>. All four have to
# hold: the class's Laya rule matched, the request went to that class's model, the request did NOT fall
# open to default_model, and Laya's score is in the trace. A request that landed on the right model by
# accident - a deterministic rule, or the default - is a FAIL: the row exists to prove Laya decided.
#
# Spaces are stripped before matching because the decision is embedded JSON whose spacing is the
# server's business; none of the field names or values matched here carry spaces.
laya_verdict() {
    _b=$(printf '%s' "${1:-}" | tr -d ' \n\r\t')
    _cls=${2:-} _want=${3:-}
    # A gate fails closed on input it cannot interpret: a class this script has no model for would
    # otherwise skip both the class and the model check and PASS on shape alone (a row added without
    # touching laya_class_model is exactly how that happens).
    if [ -n "$_cls" ] && [ -z "$(laya_class_model "$_cls")" ]; then
        printf 'FAIL no model is named for class %s in this script' "$_cls"; return
    fi
    printf '%s' "$_b" | grep -q '"matched_rule":"laya-' || {
        printf 'FAIL no Laya rule matched the request'; return; }
    _rule=$(printf '%s' "$_b" | sed -n 's/.*"matched_rule":"laya-\([^"]*\)".*/\1/p')
    if [ -n "$_cls" ] && [ "$_rule" != "$_cls" ]; then
        printf 'FAIL matched the %s rule, not the %s one' "$_rule" "$_cls"; return
    fi
    printf '%s' "$_b" | grep -q '"default_used":true' && {
        printf 'FAIL fell open to default_model, so Laya did not decide'; return; }
    printf '%s' "$_b" | grep -q '"condition":"classifier:laya"' || {
        printf 'FAIL no Laya score in the trace'; return; }
    if [ -n "$_want" ]; then
        printf '%s' "$_b" | grep -q "\"route_to\":\"$_want\"" || {
            printf 'FAIL routed to another model than %s' "$_want"; return; }
    fi
    printf 'PASS'
}

# The NPU must be held awake (owner decision 2026-11-05 23:4x ADT: "keep the npu awake on the stick"; this is c30's
# `code 614` fix). The driver's runtime PM suspends the array between requests, and on the c29 take the request that
# followed such a window died `npu runtime: invalid call (code 614): state 8, run 0 of 28` - the picture page's prompt
# turn - and the fallback model wrote the prompt, so the client saw a clean answer and the demo lost the beat. The image
# sets `power/control=on` with a udev rule plus an early-boot fallback (a module loaded before udev misses the rule), so
# what this row reads is the state THIS boot has, not the intent of a rule file. `runtime_status` is asserted as well
# because `control=on` alone can be set while the array is not running at all - two different faults, two different
# messages. Pure, so --self-test drives it: <power/control> <runtime_status>
npu_power_verdict() {
    _c=$(printf '%s' "${1:-}" | tr -d ' \n\r\t') _s=$(printf '%s' "${2:-}" | tr -d ' \n\r\t')
    if [ -z "$_c" ]; then
        printf 'SKIP no power/control to read'; return 0
    fi
    if [ "$_c" != on ]; then
        printf 'FAIL power/control=%s (runtime_status=%s): the array may runtime-suspend between requests, which is the state the demo'"'"'s prompt turn died in' "$_c" "${_s:-unreadable}"
        return 0
    fi
    case "$_s" in
        active) printf 'PASS power/control=on, runtime_status=active' ;;
        '')     printf 'FAIL power/control=on but runtime_status is unreadable, so the array'"'"'s state is not proven' ;;
        *)      printf 'FAIL power/control=on but runtime_status=%s: held awake and not running' "$_s" ;;
    esac
}

# The HRX weight placement (engine#856 / llama.cpp #304, the mechanism that replaced #1339's), decided from two
# measurements of the same model. With the default `-lm mmap` the loader no longer uploads the model into a device buffer:
# it wraps its file mapping as a host buffer and HRX makes its own device copy of each weight it runs, at the first prompt.
# `GGML_HRX_MODEL_BUFFER_COPY=1` brings the upload back. Measured (docs/hrx.md, Qwen3-4B Q4_K_M, 5-token prompt, -n 64):
# 5,665.3 MiB of the process's own GTT with the upload, 3,225.3 MiB with #304 - the upload costs 1.76x. Nothing prints which
# path a server took, so the row measures the thing itself: load the model twice, ask each one short question (the copies
# are made then), and weigh each serve process's own GTT. (engine#3353: the row used to compare the long-gone weight-
# mapping import, GGML_HRX_WEIGHT_HOST_PLACEMENT, so it skipped on every build after fork #234.)
# Pure, so --self-test drives it: <default arm MiB> <upload arm MiB> [required % more] [model file MiB].
# With the model's size given, an arm below half of it never held the model on the GPU (the 23 Nov first run weighed the
# `1bit` wrapper, 3 and 4 MiB, instead of the HRX server it starts - and the relative test alone called that a PASS).
hrx_placement_verdict() {
    _d=${1:-} _u=${2:-} _f=${3:-15} _m=${4:-0}
    case "$_d" in ''|*[!0-9]*) printf 'FAIL the default arm'"'"'s own GTT is unreadable (%s)' "${_d:-empty}"; return 0 ;; esac
    case "$_u" in ''|*[!0-9]*) printf 'FAIL the upload arm'"'"'s own GTT is unreadable (%s)' "${_u:-empty}"; return 0 ;; esac
    if [ "$_d" -le 0 ] || [ "$_u" -le 0 ]; then
        printf 'FAIL an arm reported %s / %s MiB of own GTT: that is not a measurement' "$_d" "$_u"; return 0
    fi
    case "$_m" in ''|*[!0-9]*) _m=0 ;; esac
    if [ "$_m" -gt 0 ] && { [ $(( _d * 2 )) -lt "$_m" ] || [ $(( _u * 2 )) -lt "$_m" ]; }; then
        printf 'FAIL an arm held %s / %s MiB of own GTT for a %s MiB model: less than half of it, so that process never had the model on the GPU and this is not a measurement of the placement' "$_d" "$_u" "$_m"; return 0
    fi
    # docs/hrx.md's own pair is 1.76x; 15 % is a floor that cannot be reached by noise, and being relative it needs no absolute MiB
    # threshold to drift with ctx or slots
    if [ "$_u" -ge $(( _d + _d * _f / 100 )) ]; then
        printf 'PASS the shipped default (the loader'"'"'s mapping, #304) costs %s MiB of its own GTT against %s MiB with GGML_HRX_MODEL_BUFFER_COPY=1 (the upload costs at least %s%% more)' "$_d" "$_u" "$_f"
    else
        printf 'FAIL the default arm used %s MiB and the upload arm %s MiB - the default is not the mapped path that saves the model'"'"'s device copy (engine#856, llama.cpp #304)' "$_d" "$_u"
    fi
}

# The payload's modes (engine #1352, fixed by #1361). Until that fix `package-linux.sh` staged with `cp -a`, so every mode was
# inherited from the build tree: 134 of the 195 files under the payload were group- or other-writable (1bit and the HRX libs at
# 0775, LICENSE/NOTICE at 0664). All root:root, so nothing non-root could reach those bits, and no appliance user is in group
# root - the defect is that a mode in a release artifact was nobody's decision. #1361 makes the packer normalise (dirs 0755,
# files 0755 if executable else 0644) and assert it, so THIS row is the board-side proof that it did: a payload packed after that
# commit has no writable file, and a payload packed before it has 134. Pure, so --self-test drives it:
#   <group/other-writable file count> [<first few paths>]
# ── the identity file must be TRUE, not merely present ─────────────────────────────────────────
# /etc/1bit/release-identity states which payload and which engine the image carries. Nothing checked that the statement was true,
# and on 8 Nov it was not: c32 and c33 both shipped `payload=lemonade-onebit-rc-2026-11-05-c26c` with `engine_sha256=89a6c386…`
# (cycle 26's launcher) while the payloads carried `80aceca1…` and `7ba21108…`. The cause is per-path writers: os/v3/puppy/
# container-build.sh writes the file when it builds a base SFS, os/mini/mkimage.sh writes a different schema, and
# os/v3/puppy/mkimage.sh - what a payload roll like c33 runs - writes neither, so a cut reusing a base SFS inherits whatever the
# SFS was born with. This row used to `pass identity "$(tr '\n' ' ' < $ID)"`: it printed the lie and called it a PASS. It now
# compares the claims with the shipped bytes. Pure, so --self-test drives it: <claimed engine> <actual launcher> <claimed libhsa> <actual libhsa>
# Which file's bytes does an `engine_sha256` claim have to match? Two schemas, two layouts (engine#1481/#1541):
#   * v3 (`container-build.sh`): the payload launcher at /opt/1bit-package/1bit/1bit;
#   * mini (`os/mini/mkimage.sh`): the engine the image RUNS, /bin/1bit - a symlink to the image's own copy. Inside the
#     booted image that symlink resolves to the image copy, which is why reading it here is right; on the build host the
#     same expression escapes to the build tree, so the WRITER hashes $root$bin instead of hashing the symlink.
# An empty first argument means "no checkable claim"; then the git short sha (if any) decides whether the row SKIPs.
# Pure, so --self-test drives it: <claimed engine_sha256|""> <git sha|"">
identity_launcher_path() {
    [ -n "${1:-}" ] || return 0
    if [ -n "${2:-}" ]; then printf '%s\n' "${MINI_LAUNCHER:-/bin/1bit}"
    else printf '%s\n' "${PAYLOAD_DIR:-/opt/1bit-package}/1bit/1bit"; fi
}

# The payload's own identity (engine#1557). `payload=` in release-identity is a LABEL - the tarball stem, which the console
# shows and which no fact inside the image can equal (the payload directory is /opt/1bit-package, and nothing in the payload
# records the stem) - so it is printed and NOT asserted. What IS checkable is the version string the payload's own launcher
# reports; the writer reads it from the payload's bytes at build time and stores it as `payload_lemond=`, and this row
# compares the claim with what the payload on this machine says about itself. Two different claims, never mixed: the label is
# presented as a label, and the version is a real check. Pure, so --self-test drives it: <claimed> <actual>
payload_identity_verdict() {   # <payload_lemond claimed> <what the launcher reports>
    _pc=${1:-} _pa=${2:-}
    if [ -z "$_pc" ]; then
        printf 'SKIP this image'"'"'s identity carries no payload_lemond=, so the payload it names cannot be checked (engine#1557: only images built after this row have it)'
        return 0
    fi
    if [ -z "$_pa" ]; then
        printf 'FAIL the payload'"'"'s launcher reported no version, so the identity'"'"'s claim (%s) cannot be checked against it' "$_pc"
        return 0
    fi
    # COMPARE THE PIN, NOT THE WHOLE STRING. `lemond --version` is `2026.47.0~1.52a2a6b3`, and the `~N` is the commit count of
    # the CHECKOUT IT WAS BUILT IN (docs/releases.md: a depth-1 clone reports ~1, a full clone ~1752 for the same commit; c18
    # printed ~5). So the whole string is not a fact about the payload: an image built from a depth-1 clone and a machine payload
    # built from a full clone carry the same code and print different strings, and comparing them would red on a CORRECT pair.
    # What is a fact about the payload is the week pin and the trailing sha - `2026.47.0` and `52a2a6b3` - so the count is dropped
    # on both sides before comparing, and the verdict says so.
    _pc_pin=$(printf '%s' "$_pc" | sed 's/~[0-9]*\././')
    _pa_pin=$(printf '%s' "$_pa" | sed 's/~[0-9]*\././')
    if [ -n "$_pc_pin" ] && [ "$_pc_pin" = "$_pa_pin" ]; then
        printf 'PASS the identity claims payload_lemond=%s and the payload'"'"'s own launcher reports the same pin (%s, clone count ignored: the ~N is commits in the checkout that built it)' "$_pc" "$_pa_pin"
    else
        printf 'FAIL the identity claims payload_lemond=%s (pin %s) but the payload here reports %s (pin %s) - the name is stale, or the payload is not the one that was packed (engine#1557)' \
            "$_pc" "${_pc_pin:-?}" "$_pa" "${_pa_pin:-?}"
    fi
}

identity_verdict() {
    _ce=${1:-} _ae=${2:-} _ch=${3:-} _ah=${4:-}
    case "$_ce" in ''|*[!0-9a-f]*) printf 'FAIL the identity file'"'"'s engine_sha256 is not a hex digest (%s) - malformed, not merely old' "${_ce:-empty}"; return 0 ;; esac
    [ "${#_ce}" = 64 ] || { printf 'FAIL the identity file'"'"'s engine_sha256 is %s characters, not 64 - malformed, not merely old' "${#_ce}"; return 0; }
    # `libhsa_sha256=none` is a legitimate claim - "this image ships no runtime of its own" - and it is checkable, not a pass by
    # absence: it is true only if nothing /etc/1bit/libhsa.env names on the loader path is actually there. A cut that writes `none`
    # while libhsa.env still names a runtime has written a false statement, and the board's u5-hrxenv row pins its comparison to this
    # same field, so a `none` there fails that row too - with a message that blames the runtime instead of the file.
    if [ -z "$_ae" ]; then
        printf 'FAIL the identity file claims engine_sha256=%.16s but there is no payload launcher to compare it with - an uncheckable claim is not evidence' "$_ce"
        return 0
    fi
    if [ "$_ce" != "$_ae" ]; then
        printf 'FAIL the identity file says engine_sha256=%.16s but the payload'"'"'s launcher is %.16s - this cut does not write the file (os/v3/puppy/mkimage.sh writes it not at all), so it is an inherited base-SFS value naming an older engine' "$_ce" "$_ae"
        return 0
    fi
    if [ -n "$_ah" ] && [ "$_ch" != "$_ah" ]; then
        printf 'FAIL the identity file says libhsa_sha256=%.16s but the shipped runtime is %.16s - the image would name a runtime it does not carry' "$_ch" "$_ah"
        return 0
    fi
    case "$_ch" in
        not-stated)   # the mini schema writes tag/lemonade/engine/engine_sha256/built and no libhsa_sha256 at all, so there is
                      # nothing to check in that field. "Not stated" is not "none" (which claims the image ships no runtime) and
                      # it is not malformed - but it is only acceptable when the engine half IS checkable, or the row would PASS
                      # on a file with nothing in it.
            printf 'PASS consistent: engine_sha256=%.16s is the shipped engine; this schema states no libhsa_sha256, so that half is not claimed' "$_ce"
            return 0 ;;
        none)
            if [ -n "$_ah" ]; then
                printf 'FAIL the identity file says libhsa_sha256=none but the image loads a runtime libhsa.env names, sha256 %.16s - either write that sha or say why the two disagree' "$_ah"
            else
                printf 'PASS consistent: engine_sha256=%.16s is the shipped launcher and libhsa_sha256=none is true (libhsa.env names no runtime that exists here)' "$_ce"
            fi
            return 0 ;;
        ''|*[!0-9a-f]*) printf 'FAIL the identity file'"'"'s libhsa_sha256 is neither a hex digest nor none (%s) - malformed, not merely old' "${_ch:-empty}"; return 0 ;;
    esac
    printf 'PASS consistent: engine_sha256=%.16s and libhsa_sha256=%.16s are the shipped bytes, read off the payload rather than out of the file' "$_ce" "$_ch"
}

# ── the NPU's locked memory, read from the process that locks it ─────────────────────────────────
# Two mechanisms set this limit and either can silently override the other: /etc/security/limits.d/*.conf (pam_limits, files
# applied in LEXICAL order, the last assignment for an item wins) covers anything PAM starts, and
# /etc/profile.d/90onboard-limits sets it for a console session. A row that reads one of them passes on a machine where the
# other is overridden - measured 2026-11-08: this fleet's own box carries a hand-written
# /etc/security/limits.d/99-amdnpu-memlock.conf, and a higher-numbered user file wins over the 90- one our package ships
# (scripts/mk-kernel-packages.sh), so the value we intend is not necessarily the value in force.
# So this row reads neither file: it reads the effective soft limit of the process that actually locks command buffers
# (/proc/<pid>/limits, "Max locked memory") and, when it is not unlimited, names the highest-numbered limits file that sets
# memlock - the file whose value won, whether or not we shipped it.
# Pure, so --self-test drives it: <effective soft limit> <process name> [<winning file>]
memlock_verdict() {
    _v=${1:-} _p=${2:-} _f=${3:-}
    if [ -z "$_p" ]; then
        printf 'SKIP no lemond/1bit process is running, so the locked-memory limit in force cannot be read (this row measures the process that locks, not the files that configure it)'
        return 0
    fi
    case "$_v" in
        '') printf 'FAIL %s is running but its /proc limits could not be read, so the locked-memory limit in force is unknown' "$_p"; return 0 ;;
        unlimited) printf 'PASS %s may lock unlimited memory (soft limit read from /proc/.../limits, the value in force, not the value a file asks for)' "$_p"; return 0 ;;
        *[!0-9]*) printf 'FAIL %s'"'"'s locked-memory soft limit reads %s, which is neither a byte count nor unlimited' "$_p" "$_v"; return 0 ;;
    esac
    printf 'FAIL %s'"'"'s locked-memory soft limit is %s bytes, not unlimited, so a large NPU buffer allocation fails with "Lock limit exceeded"%s - that is the limit IN FORCE in the process; the files that ask for one are the highest-numbered limits.d files and /etc/profile.d, and a process can also fail to inherit an unlimited file (measured 2026-11-08: a lemond started outside the appliance'\''s sessions had 8388608 while this box'\''s own 99- file says unlimited)' \
        "$_p" "$_v" "${_f:+ (highest-numbered memlock file: $_f)}"
}

# ── the payload= label against the payload the image ships (engine#1557, containment) ───────────────
# `payload=` is a LABEL (the tarball stem, which no in-image fact equals) and the row above checks the payload's own version. Neither
# settles the incident: an image carrying payload=…c26c with a correctly computed payload_lemond passes both. The one in-image fact that
# DOES name the cycle is the payload's own README - `opt/1bit-package/1bit/README.txt` line 1 states `1bit engine rc-YYYY-MM-DD-cNN` - and
# `payload=` CONTAINS that token (it never equals it: the label carries the stem). So the comparison is containment, on the first line only.
payload_name_verdict() {
    _pn=${1:-} _pt=${2:-}
    case "$_pn" in
        '')
            printf 'FAIL the identity file states no payload at all (payload= is empty), so nothing says which payload this image carries' ;;
        unknown)
            printf 'FAIL the identity file states payload=unknown - the value is an environment input (container-build.sh: PAYLOAD_NAME), so "unknown" means the build never named what it shipped' ;;
        *)
            if [ -z "$_pt" ]; then
                printf 'SKIP the payload ships no release tag in its README, so payload=%s cannot be checked in the image (the tarball name lives beside the bundle, not in the image)' "$_pn"
            else
                # the label must CONTAIN the token with a BOUNDARY after it: `c33x` must not match `c33`, `c3` must not match `c33`.
                # Unanchored containment passed `…-c26b` against a `c26c` payload, and those letter-suffixed names are exactly the
                # incident's (this box carries payload-c17b, -c26b and -c26c).
                case "$_pn" in
                    *"$_pt"|*"$_pt"[!0-9a-z]*) printf 'PASS consistent: the identity says payload=%s and the payload ships %s' "$_pn" "$_pt" ;;
                    *) printf 'FAIL the identity says payload=%s but the payload ships %s - payload= is a declared environment input, so this image names a release it does not carry (c32 and c33 shipped exactly this)' "$_pn" "$_pt" ;;
                esac
            fi ;;
    esac
}

payload_name_from_image() {  # <identity file> <payload dir>
    _pi=${1:-} _pd=${2:-}
    _pval=$(sed -n 's/^payload=//p' "$_pi" 2>/dev/null | head -1)
    _ptag=
    if [ -n "$_pd" ] && [ -f "$_pd/1bit/README.txt" ]; then
        # an rc-YYYY-MM-DD-cNN cut tag, or a release's vYYYY.WW tag (engine#3353: v2026.48's README says
        # "1bit engine v2026.48 ..." and the old pattern skipped it)
        _ptag=$(sed -n '1s/.*\(rc-[0-9][0-9]*-[0-9][0-9]*-[0-9][0-9]*-c[0-9][0-9]*[a-z]*\).*/\1/p' "$_pd/1bit/README.txt" 2>/dev/null)
        [ -n "$_ptag" ] || _ptag=$(sed -n '1s/.*\(v[0-9][0-9][0-9][0-9]\.[0-9][0-9]*[a-z]*\).*/\1/p' "$_pd/1bit/README.txt" 2>/dev/null)
    fi
    payload_name_verdict "$_pval" "$_ptag"
}

# ── the pinned CVE table, and the running kernel's standing on each row ─────────────────────────
# The release gate asks one question per advisory that matters to what we ship: is the fix IN this kernel? Adding the
# next CVE is a row of DATA here (engine#3727: a pinned table of CVE -> fixed releases, read on the image, rather than
# the archaeology a version-string guess needs - a hand-built tree can be cut from a branch without the commit).
#
#   CVE-2026-98432  remote, unauthenticated use-after-free in IPv4 `ip_options` (request-socket path). The fix frees
#                   `ireq_opt` with `kfree_rcu` in `tcp_v4_reqsk_destructor`. Floors: 5.10.272, 5.15.223, 6.1.190,
#                   6.6.159, 6.12.113, 6.18.56, 7.2.10, 7.3, 7.4-rc1 (advisory; this table gates on 7.4=rc4).
#   CVE-2026-98232  "USB2Shell": `scsi_cdl_enable()` trusts the MODE SENSE length fields a USB storage device returns and
#                   reads/writes past a 64-byte stack buffer during AUTOMATIC SCAN - before any login or mount - so an
#                   appliance with a reachable port is the target. The fix validates and consumes the mode header and
#                   A patch floor is a release (engine#3782): a pre-release is never fixed by its patch number.
#                   block-descriptor lengths and requires 5 bytes of page. Floors: 6.6.158, 6.12.112, 6.18.54, 7.2.8,
#                   7.3 (the public PoC ran on a vulnerable 7.3-rc1), 7.4-rc1 (advisory; gated on 7.4=rc4).
#
# A floor token is `<line>` (that release and every later release of the line), `<line>=<patch>` (that patch and later
# patches of the line) or `<line>=rc<N>` (that rc, every later rc of the line, and the release). A pre-release at a bare
# or patch floor is NOT fixed - the fix lands in the release, not in the rc before it. A line NEWER than every pinned
# line carries the fix too; an older line is only fixed if it is pinned, because an advisory that lists 6.6/6.12/... is
# silent about 5.10.
#
# `7.4=rc4` rather than the advisory's own 7.4-rc1: on a `-1bit` build the version string cannot prove WHICH tree the
# kernel was cut from, so the rc floor is the last rc we verified (the shipped one - its compiled scsi_cdl_enable was
# read on the appliance), and an earlier rc of the line fails closed. Upstream v7.4-rc1 does carry both fixes; a tree
# that old proves it with the source predicate below instead, which outranks any floor.
#
# A token that is none of those three shapes fails closed: a table typo must not silently become "no floor here".
# Same for the source verdict - only yes/no/absent are understood, and anything else is unknown, never "no evidence".
#
# Two kinds of evidence, and the STRONGER one decides where it exists:
#   * a kernel source tree on the image: the named function must carry the fix itself, which outranks a version number -
#     a backport can carry the fix below the floor (this box's 7.3-rc4 perfopt tree does), and a vendor tree can lack it
#     above the floor. Headers packages carry no .c files, so on a normal appliance this is absent;
#   * otherwise the VERSION FLOOR for the shipped kernel's own line, which is what an appliance with no sources can offer.
kernel_cve_row() {  # <cve> -> "<source path>|<function start>|<fix marker>|<floors>", nothing when the CVE is not pinned
    case "${1:-}" in
        CVE-2026-98432) printf '%s' 'net/ipv4/tcp_ipv4.c|static void tcp_v4_reqsk_destructor|kfree_rcu|5.10=272 5.15=223 6.1=190 6.6=159 6.12=113 6.18=56 7.2=10 7.3 7.4=rc4' ;;
        CVE-2026-98232) printf '%s' 'drivers/scsi/scsi.c|int scsi_cdl_enable|data.header_length > avail|6.6=158 6.12=112 6.18=54 7.2=8 7.3 7.4=rc4' ;;
        # engine#3836: the AMD rows of docs/security-mitigations.md. Each marker is a line the fix itself adds (the
        # cve.org record names the fix commit, and config/kernel.config pins the tag: all five commits are ancestors
        # of v7.4-rc4's commit b6a9fa34, checked with `git merge-base --is-ancestor` against a kernel.org clone).
        # The floors are CVE-5.10's own "unaffected from" listing (CNA versions), so a 1bit row fails closed exactly
        # where the advisory says the line was fixed.
        CVE-2026-97496) printf '%s' 'drivers/gpu/drm/amd/amdkfd/kfd_mqd_manager_v9.c|static int get_wave_state(struct mqd_manager *mm, void *mqd,|cntl_stack_size = min_t(u32, m->cp_hqd_cntl_stack_size,|6.6=158 6.12=111 6.18=53 7.2' ;;
        CVE-2026-97422) printf '%s' 'drivers/gpu/drm/amd/amdkfd/kfd_smi_events.c|void kfd_smi_event_update_vmfault(struct kfd_node *dev, uint16_t pasid)|kfd_smi_event_add(task_info->tgid, dev,|6.1=191 6.6=160 6.12=114 6.18=53 7.2' ;;
        CVE-2026-99867) printf '%s' 'drivers/gpu/drm/amd/amdkfd/kfd_smi_events.c|static bool kfd_smi_ev_enabled|client->tgid != tgid|7.3=4 7.4=rc1' ;;
        CVE-2026-99869) printf '%s' 'drivers/gpu/drm/amd/amdgpu/amdgpu_cs.c|static int amdgpu_cs_pass1(struct amdgpu_cs_parser *p,|size > INT_MAX / sizeof(uint32_t)|5.10=275 5.15=226 6.1=193 6.6=163 6.12=118 6.18=63 7.3=4 7.4=rc1' ;;
        CVE-2026-99591) printf '%s' 'drivers/iommu/amd/init.c|static struct amd_iommu_pci_seg *__init alloc_pci_segment(u16 id,|amd_iommu_force_max_dev_table()|5.10=275 5.15=226 6.1=193 6.6=163 6.12=118 6.18=64 7.3=5 7.4=rc3' ;;
        *) return 1 ;;
    esac
}

kernel_cve_source_verdict() {  # <file> <function start> <fix marker> -> yes|no|absent
    [ -r "$1" ] || { printf 'absent'; return 0; }
    awk -v start="$2" -v marker="$3" '
        index($0, start) == 1 { seen = 1; inside = 1 }
        inside { body = body "\n" $0; if ($0 ~ /^}/) inside = 0 }
        END { if (!seen) print "absent"; else if (index(body, marker) > 0) print "yes"; else print "no" }' "$1" 2>/dev/null
}

# Pure, so --self-test drives it: <token> -> "<kind>|<maj>|<min>|<value>", nothing (status 1) when malformed.
cve_floor_token() {
    _tk=${1:-} _heq=
    _tl=${_tk%%=*}; _tv=
    case "$_tk" in *=*) _heq=1 _tv=${_tk#*=} ;; esac
    _tm=${_tl%%.*}; _tn=${_tl#*.}
    # Both halves and the dot, checked separately: `case ""` and `case "."` both pass a concatenation test, and an
    # empty major or minor then reaches `[ -gt ]` as an illegal number - or, worse, a `.4` token passes for a line.
    case "$_tm" in ''|*[!0-9]*) return 1 ;; esac
    case "$_tn" in ''|*[!0-9]*) return 1 ;; esac
    [ "$_tl" = "$_tm.$_tn" ] || return 1        # exactly one dot, no suffix: "7.4-rc1" is malformed, not a line
    case "$_tv" in
        # `6.6=` is a typo for `6.6=<patch>`, not a bare line: without this the empty value would read as "floor is the
        # line itself", which PASSes every patch of that line - the one shape where a typo weakens a floor.
        '')   [ -n "$_heq" ] && return 1
              printf 'line|%s|%s|' "$_tm" "$_tn" ;;
        rc*)  case "${_tv#rc}" in ''|*[!0-9]*) return 1 ;; esac
              printf 'rc|%s|%s|%s' "$_tm" "$_tn" "${_tv#rc}" ;;
        *)    case "$_tv" in *[!0-9]*) return 1 ;; esac
              printf 'patch|%s|%s|%s' "$_tm" "$_tn" "$_tv" ;;
    esac
}

# engine#3831: AMD's CPU and platform fixes for the Ryzen AI Max 300 (AMD-SB-4018, -7073, -7055, -7033) reach a box
# through the board's BIOS; 1bit OS also early-loads AMD's OS microcode (amd-ucode.py, ucode_note below), which the
# kernel applies only when it is newer than the BIOS's (on Strix Halo today it is not). AMD names StrixHalo PI-FP11
# 1.0.0.2d as the fixed level for the newest of them (docs/security-mitigations.md). The firmware states its PI in SMBIOS type 40 as
# "AGESA!V9 StrixHaloPI-FP11 1.0.0.2e" (strixhalo, BIOS 1.10) or "AGESA!V9 ComboAm5PI 1.3.0.1d" (an AM5 desktop).
# This is an INFO line, not a row: the release check does not fail a box on its BIOS. It says where the box stands.
BIOS_PI_MIN=1.0.0.2d
pi_version_ge() {  # <a> <b> -> 0 when PI version a >= b ("1.0.0.2e" >= "1.0.0.2d"; digits then letters), 1 below, 2 unreadable
    awk -v a="${1:-}" -v b="${2:-}" 'function key(v,   n, f, i, k, num, let) {
            n = split(v, f, "."); k = ""
            for (i = 1; i <= 6; i++) {
                num = (i <= n) ? f[i] : "0"; let = num
                sub(/[^0-9].*$/, "", num); sub(/^[0-9]*/, "", let)
                k = k sprintf("%09d%-4s|", num + 0, let)
            }
            return k
        }
        BEGIN { if (a !~ /^[0-9]+(\.[0-9]+[a-z]*)*$/ || b !~ /^[0-9]+(\.[0-9]+[a-z]*)*$/) exit 2
                # a field over 9 digits is not a PI version: busybox awk overflowed on it (review of #3898)
                if (a ~ /[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]/ || b ~ /[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]/) exit 2
                exit !(key(a) >= key(b)) }'
}
bios_pi_note() {  # <bios "vendor version (date)"> <SMBIOS type 40 AGESA string, or ""> -> the line after "info  bios-pi : "
    _bb=${1:-unknown BIOS}; _ba=${2:-}
    _bpi=${_ba#AGESA!V9 }; _bpi=${_bpi#AGESA!}
    case "$_bpi" in
        UNREADABLE) printf 'BIOS %s; could not read SMBIOS type 40, where the firmware states its AGESA/PI (run as root): AMD'"'"'s fixes need StrixHalo PI-FP11 %s or later (engine#3831)' "$_bb" "$BIOS_PI_MIN" ;;
        "") printf 'BIOS %s; the firmware does not state its AGESA/PI (SMBIOS type 40), so the PI level is unknown: AMD'"'"'s fixes need StrixHalo PI-FP11 %s or later from the board vendor (engine#3831)' "$_bb" "$BIOS_PI_MIN" ;;
        StrixHaloPI-FP11\ *)
            _bv=${_bpi#StrixHaloPI-FP11 }
            if pi_version_ge "$_bv" "$BIOS_PI_MIN"; then
                printf 'BIOS %s; StrixHalo PI-FP11 %s: at or above %s, the level AMD names for AMD-SB-4018/-7073 (docs/security-mitigations.md)' "$_bb" "$_bv" "$BIOS_PI_MIN"
            elif [ $? = 1 ]; then
                printf 'BIOS %s; StrixHalo PI-FP11 %s: BELOW %s, the level AMD names for AMD-SB-4018/-7073: update the BIOS from the board vendor (docs/security-mitigations.md)' "$_bb" "$_bv" "$BIOS_PI_MIN"
            else
                printf 'BIOS %s; StrixHalo PI-FP11 "%s" is not a version this check can read: compare it with %s by hand (engine#3831)' "$_bb" "$_bv" "$BIOS_PI_MIN"
            fi ;;
        *) printf 'BIOS %s; AGESA %s: not a Strix Halo PI, so the %s minimum (StrixHalo PI-FP11) does not apply; not judged' "$_bb" "$_bpi" "$BIOS_PI_MIN" ;;
    esac
}
bios_agesa_string() {  # -> the SMBIOS type 40 AGESA string (dmidecode, else the kernel's DMI entries), UNREADABLE, or ""
    _bs=
    if command -v "${BIOS_DMIDECODE:-dmidecode}" > /dev/null 2>&1; then
        _bs=$("${BIOS_DMIDECODE:-dmidecode}" -t 40 2> /dev/null | sed -n 's/^[[:space:]]*String: \(AGESA!.*\)$/\1/p' | head -1)
    fi
    if [ -z "$_bs" ]; then
        # 1bit OS ships no dmidecode: the same strings, NUL-separated, in /sys/firmware/dmi/entries/40-*/raw (root only)
        _bunread=
        for _bf in "${BIOS_DMI_DIR:-/sys/firmware/dmi/entries}"/40-*/raw; do
            [ -e "$_bf" ] || continue
            [ -r "$_bf" ] || { _bunread=1; continue; }
            _bs=$(tr '\000' '\n' < "$_bf" 2> /dev/null | LC_ALL=C grep -ao 'AGESA![ -~]*' | head -1)
            [ -n "$_bs" ] && break
        done
        # entries that exist but this user cannot read (not root): say so, rather than "the firmware does not state"
        [ -z "$_bs" ] && [ -n "$_bunread" ] && _bs=UNREADABLE
    fi
    printf '%s' "$_bs"
}

# engine#3831 (owner 2026-12-06: "load it"): 1bit OS early-loads AMD's OS microcode for family 1Ah from a cpio in front
# of the initrd (os/v3/puppy/amd-ucode.py, pin.txt). The kernel applies it only when it is newer than what the BIOS
# loaded, and says which at boot: "microcode: Current revision: 0x..." and, when it updated, "Updated early from: 0x...".
# INFO, not a row: a box running the BIOS's own (newer) patch is the expected case on Strix Halo today.
ucode_note() {  # <cpu family (dec)> <model (dec)> <stepping> <running revision> <the kernel's "microcode:" lines> -> the line after "info  microcode : "
    _uf=${1:-}; _um=${2:-}; _us=${3:-}; _ur=${4:-}; _ul=${5:-}
    case "$_uf$_um" in
        *[!0-9]*|'') _ucpu='CPU family/model unknown' ;;
        *) _ucpu=$(printf 'CPU family %Xh model %02Xh stepping %s' "$_uf" "$_um" "${_us:-?}") ;;
    esac
    [ -n "$_ur" ] || { printf '%s; the running microcode revision is not readable here' "$_ucpu"; return 0; }
    _uearly=$(printf '%s\n' "$_ul" | sed -n 's/.*microcode: Updated early from: \(0x[0-9a-fA-F]*\).*/\1/p' | head -1)
    _ucur=$(printf '%s\n' "$_ul" | sed -n 's/.*microcode: Current revision: \(0x[0-9a-fA-F]*\).*/\1/p' | head -1)
    if [ -n "$_uearly" ]; then
        printf '%s; running microcode %s, updated early at boot from the BIOS'"'"'s %s by the OS'"'"'s early microcode' "$_ucpu" "$_ur" "$_uearly"
    elif [ -n "$_ucur" ]; then
        printf '%s; running microcode %s, the BIOS'"'"'s own: the OS'"'"'s early microcode, if any, was not newer' "$_ucpu" "$_ur"
    else
        printf '%s; running microcode %s; the kernel log is not readable here, so whether it came from the BIOS or the OS is not known' "$_ucpu" "$_ur"
    fi
}

# Pure, so --self-test drives it: <cve> <kernel release> <source verdict: yes|no|absent>
kernel_cve_verdict() {
    _cve=${1:-} _v=${2:-} _src=${3-absent}    # ${3-default}, not ${3:-default}: an EMPTY verdict is unknown, not absent
    _row=$(kernel_cve_row "$_cve") || { printf 'FAIL %s is not in the pinned CVE table, so whether this kernel carries its fix is unknown' "${_cve:-no CVE}"; return 0; }
    _cvefile=${_row%%|*}; _row=${_row#*|}
    _cvefn=${_row%%|*}; _row=${_row#*|}
    _floors=${_row#*|}
    # Fail closed on anything the source predicate does not spell: the only two states that may answer are yes and no.
    # An "error" / "unreadable" / typo'd verdict must not fall through to the version floor, which would pass it.
    case "$_src" in
        absent) ;;
        yes) printf 'PASS %s: this kernel'"'"'s own %s carries the fix (source evidence, which outranks the version floor)' "$_cve" "$_cvefn"; return 0 ;;
        no)  printf 'FAIL %s: this kernel'"'"'s own %s does NOT carry the fix, whatever the version says' "$_cve" "$_cvefn"; return 0 ;;
        *)   printf 'FAIL %s: the kernel source verdict "%s" is not yes/no/absent, so whether this kernel carries the %s fix is unknown' "$_cve" "$_src" "$_cve"
             return 0 ;;
    esac
    # version floor per line, from the table: a patch equal to the floor is the fix; a PRE-release at that patch is not.
    # The advisory writes "7.4-rc1" and "5.10.272"; `uname -r` writes "7.4.0-rc1-1bit". Both must parse, so the
    # numeric part is taken from the text BEFORE the first '-': without this, `_min` kept the suffix ("4-rc1") and
    # every `X.Y-rcN` release - the advisory's own 7.4-rc1 included - fell through to "cannot be parsed".
    _vbase=${_v%%-*}
    _maj=${_vbase%%.*}; _rest=${_vbase#*.}
    _min=${_rest%%.*}; _rest2=${_rest#*.}
    if [ "$_rest2" = "$_rest" ]; then _pat=0; else _pat=${_rest2%%[!0-9]*}; fi   # "7.3" is 7.3.0, not 7.3.3
    _rc=$(printf '%s' "$_v" | sed -n 's/.*-rc\([0-9][0-9]*\).*/\1/p')
    # No dot means no minor, and `7` used to split into major 7 / minor 7 - a release that does not exist, which then
    # PASSed as "a line newer than every pinned one". Each half is checked on its own for the same reason the floor
    # tokens are: a concatenation test cannot see an empty half.
    case "$_vbase" in *.*) ;; *) printf 'FAIL the kernel release (%s) has no major.minor, so whether it carries the %s fix is unknown' "${_v:-empty}" "$_cve"; return 0 ;; esac
    case "$_maj" in ''|*[!0-9]*) printf 'FAIL the kernel release (%s) cannot be parsed, so whether it carries the %s fix is unknown' "$_v" "$_cve"; return 0 ;; esac
    case "$_min" in ''|*[!0-9]*) printf 'FAIL the kernel release (%s) cannot be parsed, so whether it carries the %s fix is unknown' "$_v" "$_cve"; return 0 ;; esac
    # "-rc" with no number after it is not a release either: without this it read as the plain release and PASSed at
    # an rc floor - the one way a pre-release could still become "after the fix".
    case "$_v" in *-rc*) [ -n "$_rc" ] || { printf 'FAIL the kernel release (%s) names an rc but no rc number, so it must not be read as the release' "$_v"; return 0; } ;; esac
    case "$_pat" in ''|*[!0-9]*) printf 'FAIL the kernel release (%s) has no patch number, so it is a pre-release of %s.%s and cannot be compared with the fix floor' "$_v" "$_maj" "$_min"; return 0 ;; esac
    # A row that pins no floor at all answers "newer than the newest floor (0.0)" and PASSes; the empty field is a
    # table defect, not evidence, so it is unknown.
    case "$(printf '%s' "$_floors" | tr -d ' \t')" in
        '') printf 'FAIL %s pins no floor at all, so whether this kernel carries the fix is unknown' "$_cve"; return 0 ;;
    esac
    _floorkind= _floor= _pinned= _newmaj=0 _newmin=0 _badfloor=
    for _t in $_floors; do
        _tk=$(cve_floor_token "$_t") || { _badfloor=$_t; continue; }
        _tkind=${_tk%%|*}; _tk=${_tk#*|}
        _m=${_tk%%|*}; _tk=${_tk#*|}
        _n=${_tk%%|*}; _val=${_tk#*|}
        if [ "$_m" -gt "$_newmaj" ] || { [ "$_m" -eq "$_newmaj" ] && [ "$_n" -gt "$_newmin" ]; }; then _newmaj=$_m _newmin=$_n; fi
        if [ "$_m" -eq "$_maj" ] && [ "$_n" -eq "$_min" ]; then _pinned=1 _floorkind=$_tkind _floor=$_val; fi
    done
    # A token the table cannot read is a broken row, not an absent floor: it would silently become "nothing pinned"
    # for that line and read as "older line, cannot confirm" - or, worse, leave the newer-line PASS believing the
    # table never meant to pin anything there. Either way the answer is unknown, so say unknown.
    [ -n "$_badfloor" ] && { printf 'FAIL the CVE table pins a floor token "%s" that is none of <line>, <line>=<patch> or <line>=rc<N>, so whether this kernel carries the %s fix is unknown' "$_badfloor" "$_cve"; return 0; }
    if [ -z "$_pinned" ]; then
        if [ "$_maj" -gt "$_newmaj" ] || { [ "$_maj" -eq "$_newmaj" ] && [ "$_min" -gt "$_newmin" ]; }; then
            printf 'PASS %s is on a line newer than the newest one %s pins (%s.%s), so it carries the fix (no kernel source on the image to read the function from)' "$_v" "$_cve" "$_newmaj" "$_newmin"
        else
            printf 'FAIL no fix floor is pinned for the %s.%s line (%s lists %s), so this kernel cannot be confirmed either way' "$_maj" "$_min" "$_cve" "$(printf '%s' "$_floors" | sed 's/=[^ ]*//g' | tr ' ' '/')"
        fi
        return 0
    fi
    case "$_floorkind" in
        line)  # bare line: the release itself is the floor, its rcs are not
            if [ -z "$_rc" ]; then
                printf 'PASS %s is the advisory'"'"'s floor for its line (no kernel source on the image to read the function from)' "$_v"
            else
                printf 'FAIL %s is a pre-release AT the floor release %s.%s - the fix landed in the release, not the rc' "$_v" "$_maj" "$_min"
            fi ;;
        rc)
            # An rc floor decides on the rc ALONE: the patch number of a pre-release is 0 by construction, so
            # comparing it here is what used to make 7.4.0-rc1 pass while the table pinned a later rc.
            _frc=$_floor
            if [ -z "$_rc" ]; then
                printf 'PASS %s is the %s release, which is after %s-rc%s, the rc the table pins as the first one carrying the fix (no kernel source on the image to read the function from)' "$_v" "$_maj.$_min" "$_maj.$_min" "$_frc"
            elif [ "$_rc" -ge "$_frc" ]; then
                printf 'PASS %s is at or after %s-rc%s, the rc the table pins as the first one carrying the fix (no kernel source on the image to read the function from)' "$_v" "$_maj.$_min" "$_frc"
            else
                printf 'FAIL %s is a pre-release below %s-rc%s, the first rc the table accepts for this fix - a -1bit tree'"'"'s rc cannot be told from one cut before the fix, so it fails closed (a source tree on the image proves it instead)' "$_v" "$_maj.$_min" "$_frc"
            fi ;;
        *)
            # A patch floor is a RELEASE, so a pre-release fails closed here too (engine#3782): `6.6.159-rc1`
            # against a `6.6=158` floor used to PASS on "159 > 158", which is the same unprovable tree the rc
            # branch above was fixed for - the version string says which release it precedes, not which commits
            # the tree carries. The source predicate is what answers it; the patch number never does.
            if [ -n "$_rc" ]; then
                printf 'FAIL %s is a pre-release, and the floor for its line is the release %s.%s.%s - a pre-release fails closed because its version string cannot show the fix is in it (a source tree on the image proves it instead)' "$_v" "$_maj" "$_min" "$_floor"
            elif [ "$_pat" -gt "$_floor" ] || [ "$_pat" -eq "$_floor" ]; then
                printf 'PASS %s is %s %s.%s.%s, the advisory'"'"'s floor for its line (no kernel source on the image to read the function from)' "$_v" "$([ "$_pat" -eq "$_floor" ] && echo at || echo after)" "$_maj" "$_min" "$_floor"
            else
                printf 'FAIL %s is before %s.%s.%s, the advisory'"'"'s floor for its line' "$_v" "$_maj" "$_min" "$_floor"
            fi ;;
    esac
}

# engine#3773: the MES firmware amdgpu runs, from its fw_version sysfs (no root, no debugfs). linux-firmware 7a4a30b05a99
# brings gfx1151 MES 0x96 / KIQ 0x75; with it a GPU page fault on strixhalo ended in a per-queue reset, not the whole-GPU
# MODE2 reset the base's 0x86 / 0x6f gave (6 Dec, one repro). INFO, not a row: judged on Strix Halo (PCI 0x1586) only.
MESFW_MIN=0x96
mesfw_note() {  # <card> <pci device id> <mes_fw_version> <mes_kiq_fw_version> -> the line after "info  mes-fw : "
    _mc=${1:-?}; _md=${2:-}; _mm=${3:-}; _mk=${4:-}
    case "$_mm" in
        0x[0-9a-fA-F]*) ;;
        *) printf '%s: no MES firmware version in its fw_version sysfs' "$_mc"; return 0 ;;
    esac
    _mmn=$(printf '%d' "$_mm" 2> /dev/null) || { printf '%s: MES %s is not a version' "$_mc" "$_mm"; return 0; }
    _mline=$(printf '%s: MES 0x%x, KIQ %s' "$_mc" "$_mmn" "$(printf '0x%x' "$_mk" 2> /dev/null || printf '?')")
    case "$_md" in
        0x1586) if [ "$_mmn" -ge "$(printf '%d' "$MESFW_MIN")" ]; then
                    printf '%s: the engine#3773 firmware (linux-firmware 7a4a30b05a99) or newer' "$_mline"
                else
                    printf '%s: OLDER than the engine#3773 firmware (MES %s): a GPU page fault can end in a whole-GPU reset' "$_mline" "$MESFW_MIN"
                fi ;;
        *) printf '%s: not a Strix Halo GPU (%s), not judged' "$_mline" "${_md:-device unknown}" ;;
    esac
}

payload_modes_noexec() {   # <payload dir> -> the binaries present but not executable, space-separated and payload-relative
    # engine#2422: the row prints the modes, and printing is not asserting. A 0644 `1bit/1bit` passes the writability rule and then
    # makes hrx-placement SKIP (`[ -x ]` cannot find a runnable engine), so the check was green over a payload that cannot run.
    # Absence is deliberately NOT an offender: a binary that is not here is hrx-device's or identity's claim, and a payload still
    # being extracted is caught by the entry floor above.
    #
    # `[ -x ]` is the right predicate and NOT a stricter "is it 0755" (engine#2424's phrasing, worth keeping): the appliance runs as
    # root, and access(2) documents that a real UID of zero passes X_OK "if execute permission is enabled for any of the file owner,
    # group, or other". So the property is *can it execute*, which is exactly what the row that would start the engine tests.
    # The HRX backend is the fourth binary and the one that actually failed first (2026-11-15): a payload whose
    # `llama-server` was 0644 answered the first chat request with "Failed to execute: ... Permission denied" and
    # HTTP 500 in one second, while this row - which had just been fixed to require the other three - was silent
    # about it. The three are the ones the appliance starts by name; this one is the one `serve` spawns for a model.
    _pe_dir=${1:-} _pe_out=
    for _pe_b in "$_pe_dir/1bit/1bit" "$_pe_dir/bin/lemond" "$_pe_dir/lemond-onebit" \
        "$_pe_dir/1bit/hrx/llama/bin/llama-server"; do
        [ -f "$_pe_b" ] || continue
        { [ -x "$_pe_b" ] || _pe_out="$_pe_out ${_pe_b#"$_pe_dir"/}"; } 2>/dev/null || true
    done
    printf '%s' "$_pe_out"
}

payload_modes_verdict() {   # <writable files> <writable directories> [<sample>]
    _f=${1:-} _d=${2:-} _sample=${3:-}
    case "$_f" in ''|*[!0-9]*) printf 'FAIL the payload'"'"'s file modes could not be counted (%s)' "${_f:-empty}"; return 0 ;; esac
    case "$_d" in ''|*[!0-9]*) printf 'FAIL the payload'"'"'s directory modes could not be counted (%s)' "${_d:-empty}"; return 0 ;; esac
    if [ "$_f" = 0 ] && [ "$_d" = 0 ]; then
        printf 'PASS no path in the payload is group- or other-writable - neither a file nor a directory (engine #1352: the packer normalises, this is the proof)'
    else
        # FILES AND DIRECTORIES BOTH COUNT. The first version of this row counted files only, which was the same "too narrow" shape as
        # the /home/-only and 1bit-only checks: measured 8 Nov, c32's shipped payload had **134 writable files AND 49 writable
        # directories** (183 paths, not 134), so a files-only row would pass a payload that had re-grown writable directories - and
        # the c33 cut's first image did exactly that (0 files, 1 directory: the payload root at 0775, because `tar -x` creates the
        # top directory with the caller's umask while every entry below it carries the archive's stored modes).
        printf 'FAIL %s file(s) and %s dir(s) in the payload are group- or other-writable%s - a packing site is not normalising (engine #1352: the fix is in scripts/package-linux.sh / pack-elf.sh, and for an unpacked payload the extraction root is the usual one)' \
            "$_f" "$_d" "${_sample:+: $_sample}"
    fi
}

# The BASE layer's modes (engine#1474). The payload row above closes the same class for opt/1bit-package; this one is one
# layer down, where woof-CE's build left 2,176 group/other-writable paths (1,814 of them files) inherited from the
# builder's umask. The appliance runs as root, so none of them was reachable by anything that should not have it - the
# defect is the same one: a mode in a release artifact that nobody decided.
#
# The keep-list is the point of the row as much as the count: eight classes of path DO need to stay writable (tmp,
# var/tmp, var/run, var/lock, var/spool, var/log, run, dev, proc, sys), and a cycle that silently changes that list is
# exactly what a row should make visible. So the row PRINTS it, and the verdict takes its size.
# Pure, so --self-test drives it: <writable count> <keep-list entries> [<sample>]
base_modes_verdict() {   # <writable> <keeplist entries> [<sample>]
    _b=${1:-} _k=${2:-} _bs=${3:-}
    case "$_b" in ''|*[!0-9]*) printf 'FAIL the base layer'"'"'s modes could not be counted (%s)' "${_b:-empty}"; return 0 ;; esac
    case "$_k" in ''|*[!0-9]*) printf 'FAIL the base keep-list could not be read (%s)' "${_k:-empty}"; return 0 ;; esac
    if [ "$_b" = 0 ]; then
        printf 'PASS no path in the BASE layer is group- or other-writable outside the %s keep-list entr(y/ies) - the packer normalises them and this is the proof (engine #1474)' "$_k"
    else
        printf 'FAIL %s path(s) in the BASE layer are group- or other-writable outside the keep-list%s - a packing site is not normalising (engine #1474: scripts/base-modes.sh / pack-elf.sh)' \
            "$_b" "${_bs:+: $_bs}"
    fi
}

# The payload's RUNPATH (the orchestrator's rule of 2026-11-08, after an installed engine's RUNPATH into a build tree made a
# rebuild swap the libraries under two running services: coder-llm on :8090 crash-looped 154 times and 1bit-canonical on :8095
# 755 times). An installed package must carry `$ORIGIN` ONLY: it finds its own libraries beside itself, and a path into a build
# tree is a live wire to whatever the next build there leaves behind. This is the shipped half of that rule - the appliance has no
# readelf/objdump, so the row reads DT_RUNPATH/DT_RPATH out of the dynamic section itself (python3, which the image does ship) and
# falls back to readelf on a host. Pure, so --self-test drives it: <offending count> [<sample>]
payload_runpath_verdict() {
    _n=${1:-} _sample=${2:-}
    case "$_n" in ''|*[!0-9]*) printf 'FAIL the payload'"'"'s RUNPATHs could not be read (%s)' "${_n:-empty}"; return 0 ;; esac
    if [ "$_n" = 0 ]; then
        printf 'PASS every RUNPATH in the payload is $ORIGIN: the package finds its libraries beside itself and points at no build tree'
    else
        printf 'FAIL %s payload ELF(s) carry a RUNPATH or RPATH that is not $ORIGIN%s - an installed package must not point into a build tree (a rebuild there swaps the libraries under a running service)' \
            "$_n" "${_sample:+: $_sample}"
    fi
}

# ── the payload's home-path LAYOUT (engine#1543, the fourth leak class) ─────────────────────────────────────────
# The first three classes are about CONTENT - a path compiled into a map or a debug string, a build tree packaged as
# bytes, a symbol table. The fourth is the path delivered as the FILESYSTEM LAYOUT: `bin/1bit` was an ABSOLUTE symlink
# to /home/<builder>/wt/issue-709-build/1bit, so the image shipped the builder's home as a directory and every content
# check passed. Discriminator measured on the shipped c33 SFS and on the leaking mini image: an absolute symlink whose
# target RESOLVES TO A FILE under home|Users|root (0 in c33, 1 in the leaking image). Targets that are a directory or
# absent are named but not failed - `root/spot -> /home/spot` is legitimate, and a payload scanned on a build host
# cannot tell an image directory from a missing one.
# The sealed NPU sets live on the stick and the engine looks for them BESIDE ITSELF, so `init.sh` links
# /data/npu/kernels to <engine dir>/npu/kernels at boot. engine#1543 moved the engine from its builder's path to
# /opt/1bit and had to move this link with it; a link left behind (or a guard that skips because the engine dir is
# absent) is not cosmetic: the engine finds no set, registers no device, and the boot is otherwise green.
# Pure, so --self-test drives it: <sets present 0|1> <link target or empty>
# engine#3287: where this boot's NPU sets are. v2026.47 (os/v3) ships them INSIDE the payload, beside the engine
# (<engine dir>/npu/kernels is a real directory), and signs them with a signed manifest (`manifest`, first line
# `npumanifest 2`) that carries no layout.json. The rows below used to look only at /data/npu/kernels for layout.json,
# so they failed on a boot whose NPU chat passed at ~98 tok/s. A set = a directory holding a manifest of either scheme
# (or the dev shape's layout.json); the engine dir is the first launcher found, as the identity row finds it.
npu_engine_dir() {
    if [ -n "${ENGINE_DIR:-}" ]; then printf '%s\n' "$ENGINE_DIR"; return 0; fi
    for _e in /opt/1bit-package/1bit /opt/1bit-engine /opt/1bit; do
        [ -x "$_e/1bit" ] && { printf '%s\n' "$_e"; return 0; }
    done
    printf '/opt/1bit\n'
}
npu_set_dirs() {  # <root>: one set directory per line, nothing when there is none
    [ -d "${1:-}" ] || return 0
    find "$1" -mindepth 2 -maxdepth 2 -type f \( -name layout.json -o -name manifest -o -name manifest.json \) 2>/dev/null |
        sed 's|/[^/]*$||' | sort -u
}
npu_sets_root() {  # the directory that holds this boot's sets: in the payload beside the engine, else the data partition
    _ed=$(npu_engine_dir)
    if [ -d "$_ed/npu/kernels" ] && [ ! -L "$_ed/npu/kernels" ] && [ -n "$(npu_set_dirs "$_ed/npu/kernels")" ]; then
        printf '%s\n' "$_ed/npu/kernels"
    else
        printf '%s\n' "${NPU_SETS_DIR:-/data/npu/kernels}"
    fi
}
# rc2 (npu-kernels#132): Qwen3-1.7B and 4B also ship as Q4_K packs, served by their own sets <shape>-dx4k6 BESIDE the
# Q4NX <shape> sets (the route picks the set by the pack's tile format and refuses a mismatch). The 4B keeps its Q4NX
# twin; the 1.7B's set stands alone, because its Q4NX set was never signed (engine#3400). The release carries the Q4_K
# sets ahead of the catalogue switch: the catalogue entries still name FastFlowLM's Q4NX packs and
# config/npu-catalogue-sets.json still names the Q4NX geometry, so tools/npu_catalogue_filter.py drops the 1.7B entry
# from a dx4k6-only payload until those entries switch to our Q4_K packs (a separate, pending change). AIR top-5 on the
# 1.7B Q4_K pack: 8/8 (npu-kernels#132). Pure, so --self-test drives it: <sets root>
npu_dx4k6_verdict() {
    _root=${1:-} _miss="" _ok=0
    for _s in 2048x6144x16x8 2560x9728x32x8; do
        _d="$_root/$_s-dx4k6"
        if [ ! -d "$_d" ]; then _miss="${_miss:+$_miss; }$_s-dx4k6 is missing"; continue; fi
        [ "$(head -c 13 "$_d/manifest" 2>/dev/null)" = "npumanifest 2" ] || { _miss="${_miss:+$_miss; }$_s-dx4k6 has no signed manifest"; continue; }
        { [ -f "$_d/manifest.sig" ] && [ "$(wc -c <"$_d/manifest.sig" | tr -d ' ')" = 64 ]; } || { _miss="${_miss:+$_miss; }$_s-dx4k6 has no 64-byte manifest.sig"; continue; }
        # the 4B ships BOTH packs, so its Q4_K set must sit beside the Q4NX one, not replace it; the 1.7B ships only the
        # Q4_K pack (its Q4NX set is unverified, engine#3400, and was never shipped), so its dx4k6 set stands alone
        case " ${ONEBIT_DX4K6_TWINS:-2560x9728x32x8} " in *" $_s "*)
            [ -d "$_root/$_s" ] || { _miss="${_miss:+$_miss; }$_s-dx4k6 ships without its Q4NX twin $_s (it must be beside, not instead)"; continue; } ;;
        esac
        _ok=$((_ok + 1))
    done
    if [ -z "$_miss" ]; then
        printf 'PASS the Q4_K NPU sets ship signed (2048x6144x16x8-dx4k6; 2560x9728x32x8-dx4k6 beside its Q4NX twin)'
    else
        printf 'FAIL Q4_K NPU sets (%s of 2 good): %s' "$_ok" "$_miss"
    fi
}
npu_link_verdict() {
    _sets=${1:-} _link=${2:-}
    case "$_sets" in
        0) printf 'PASS no sealed NPU set on this boot, so there is no link to check beside the engine'; return 0 ;;
        1) ;;
        *) printf 'FAIL whether the sealed NPU sets are present could not be read (%s)' "${_sets:-empty}"; return 0 ;;
    esac
    if [ -z "$_link" ]; then
        printf 'FAIL the boot carries sealed NPU sets but nothing is linked beside the engine: the engine loads them from <engine dir>/npu/kernels, so it would register NO device on an otherwise green boot (engine#1543)'
    elif [ "$_link" = "${NPU_SETS_DIR:-/data/npu/kernels}" ]; then
        printf 'PASS the sealed NPU sets are linked beside the engine (%s -> %s)' "$_link" "${ENGINE_DIR:-/opt/1bit}/npu/kernels"
    else
        printf 'FAIL %s/npu/kernels points at %s, not at the set directory of this boot (%s): the engine would load the wrong sets or none (engine#1543)' "${ENGINE_DIR:-/opt/1bit}" "$_link" "${NPU_SETS_DIR:-/data/npu/kernels}"
    fi
}

payload_home_layout_bad() {   # <payload dir> -> "relpath|TARGET|file|dir|dangling" per absolute home-targeting link
    python3 - "$1" 2>/dev/null <<'PYSCAN'
import os, sys
root = sys.argv[1]
HOMES = ('/home/', '/Users/', '/root/')
for dp, dns, fns in os.walk(root):
    for n in sorted(dns + fns):
        p = os.path.join(dp, n)
        if not os.path.islink(p):
            continue
        t = os.readlink(p)
        if not t.startswith('/') or not t.startswith(HOMES):
            continue
        kind = 'file' if os.path.isfile(p) else ('dir' if os.path.isdir(p) else 'dangling')
        print('%s|%s|%s' % (os.path.relpath(p, root), t, kind))
PYSCAN
}

payload_home_layout_verdict() {   # <links at a FILE or at NOTHING> <links at a DIRECTORY> [<sample>]
    _bad=${1:-} _dir=${2:-} _s=${3:-}
    case "${_bad}:${_dir}" in
        *[!0-9:]*) printf 'FAIL the home-path links in the payload could not be counted (%s:%s)' "${_bad:-empty}" "${_dir:-empty}"; return 0 ;;
    esac
    # FAIL on a FILE target AND on a target that is NOT THERE. A dangling `bin/1bit -> /home/<builder>/wt/build/onebit`
    # is the leak twice over: the disclosure IS the path (the image still ships the builder's username and workdir as its
    # layout), and it is the worse failure to stand up - nothing to load, so the engine registers no device on an
    # otherwise fine boot. Only a DIRECTORY target is a different, legitimate thing (`root/spot -> /home/spot`, a home
    # on /data): measured on the shipped c33 image, the whole rootfs has exactly one of those and the payload has none.
    if [ "$_bad" != 0 ]; then
        printf 'FAIL %s absolute symlink(s) in the payload point into a home directory at a file or at nothing%s - the image ships the builder path as its layout and no content check can see it' \
            "$_bad" "${_s:+: $_s}"
    elif [ "$_dir" != 0 ]; then
        printf 'PASS no payload symlink points at a builder file or at nothing (0); %s name a home DIRECTORY%s, which is a home on /data and not this class' \
            "$_dir" "${_s:+: $_s}"
    else
        printf "PASS no absolute symlink in the payload points into a home directory: the payload's layout carries no builder path"
    fi
}

xhci_capture_verdict() {   # <1 when /bin/1bit-xhci-capture is present and executable, 0 when not>
    case "${1:-}" in
        1) printf 'PASS /bin/1bit-xhci-capture is installed and executable: a boot can capture the xHCI state for engine#823, which is the only place a plug can be observed' ;;
        0) printf 'FAIL /bin/1bit-xhci-capture is not installed: engine#823 asks whether a rear USB-A or Type-C port sees a device, and nothing on this medium can read that' ;;
        *) printf 'FAIL whether the xHCI capture is installed could not be read (%s)' "${1:-empty}" ;;
    esac
}

# engine#3342: shadow_verdict <puppy 1/0> <installed 1/0> <exit code of `1bit-update --shadowed`> <its output>
# A save-layer copy of a release file wins over the release's SFS, so after an update the machine runs the OLD code of
# that path and nothing says so (v2026.48 kept c35's 05onboard-data). 1bit-update --shadowed lists those copies (exit 0
# none, 1 some, other = it could not look); `1bit-update <release>` moves them out. A live stick is not updated in place
# (the next image replaces it), and os/mini has no 1bit-update: SKIP there.
shadow_verdict() {
    _pup=${1:-} _inst=${2:-} _rc=${3:-} _out=${4:-}
    [ "$_pup" = 1 ] || { printf 'SKIP this image has no Puppy save layer (os/mini)'; return 0; }
    [ "$_inst" = 1 ] || { printf 'SKIP a live stick is replaced by the next image, not updated over a save layer'; return 0; }
    case "$_rc" in
        0) printf 'PASS no release file is shadowed by the save layer: the running release'"'"'s own code runs' ;;
        1) printf 'FAIL the save layer holds copies of release files, which keep the OLD code over this release:%s - `1bit-update <next release>` moves them out, or move them by hand' \
               "$(printf '%s\n' "$_out" | sed -n 's|^ *shadowed \(/[^ ]*\) .*|\1|p' | head -5 | tr '\n' ' ' | sed 's/^/ /; s/ $//')" ;;
        *) printf 'SKIP 1bit-update --shadowed could not look (exit %s): %s' "${_rc:-none}" "$(printf '%s' "$_out" | tail -1)" ;;
    esac
}

# OS updater U7: update_tools_verdict <installed 1/0> <1bit-update has --check+--latest 1/0> <verifier self-test rc>
# <sha256 of /etc/1bit/release-pub, or empty> - the pieces a signed in-system update needs are in this image, and the
# baked public key IS the release key (pinned: a key baked by mistake would make every update refuse, or worse, trust
# someone else). update_check_verdict <1bit-update --check output>: it answered, or the network did not. Pure, so
# --self-test drives them and the rows below use the same code.
RELEASE_PUB_SHA256=18346c4850290d0e9b60c314c21cc72754582522fe3cb90002a5a13bea6382e0   # release-v3 (from v2026.50): sha256 of the RAW 32-byte key
# v2026.47-v2026.49 baked npu-v2 (0db13630603b2e07...); its secret was lost 12-04 and the owner rotated the key
# (12-05). A box still on npu-v2 FAILs this row by design: the release notes carry the one-time re-key step.
# release_pub_key_sha FILE: sha256 of the key's RAW 32 bytes, whichever form the file holds - cut.sh bakes 64 hex + a
# newline (65 bytes, sha f60b6a4c...), a raw npu.pub is 32 bytes; hashing the file as-is FAILed the right key in the
# v2026.49-rc2 check (29 Nov). Prints nothing for a file that is neither form.
release_pub_key_sha() {
    [ -r "${1:-}" ] || return 0
    python3 -I -c '
import binascii, hashlib, sys
b = open(sys.argv[1], "rb").read()
if len(b) != 32:
    t = b.strip()
    try: b = binascii.unhexlify(t) if len(t) == 64 else b""
    except (binascii.Error, ValueError): b = b""
if len(b) == 32: print(hashlib.sha256(b).hexdigest())' "$1" 2> /dev/null
}
update_tools_verdict() {
    _in=${1:-0} _up=${2:-0} _st=${3:-1} _ph=${4:-}
    [ "$_up" = 1 ] || { printf 'FAIL 1bit-update has no --check / --latest: this image cannot update itself'; return 0; }
    [ "$_st" = 0 ] || { printf 'FAIL the release verifier (/usr/lib/1bit/release_sign.py --self-test) did not pass: no update can be verified'; return 0; }
    [ -n "$_ph" ] || { printf 'FAIL no /etc/1bit/release-pub: --latest refuses every update (the image was cut without RELEASE_PUB)'; return 0; }
    [ "$_ph" = "$RELEASE_PUB_SHA256" ] || { printf 'FAIL /etc/1bit/release-pub is not the release key (sha256 %.16s..., want %.16s...)' "$_ph" "$RELEASE_PUB_SHA256"; return 0; }
    printf 'PASS 1bit-update --check/--latest, the verifier self-test and the release key (%.16s...) are in this image' "$_ph"
}
update_check_verdict() {
    case "${1:-}" in
        *"could not reach GitHub"*|*"no answer from the"*"channel"*) printf 'SKIP %s' "$(printf '%s' "$1" | head -1 | cut -c1-160)" ;;
        *"running:"*"up to date"*|*"running:"*"an update is available"*|*"running:"*"has no version to compare"*)
            printf 'PASS %s' "$(printf '%s' "$1" | grep -E '^(running|stable|test):' | tr '\n' ' ' | sed 's/  */ /g' | cut -c1-160)" ;;
        *) printf 'FAIL 1bit-update --check gave no answer: %s' "$(printf '%s' "$1" | head -2 | tr '\n' ' ' | cut -c1-160)" ;;
    esac
}

# default_passwords_verdict <names whose password field is a base image's known default, space-separated | UNREADABLE>:
# images v2026.47 to v2026.49-rc1 shipped root with the base distribution's public default password, and the save
# layer's copy of /etc/shadow keeps it over any image that fixes it (every installed box has that copy). The row below
# matches each field's sha256 against DEFAULT_PW_SHA256 (the fingerprint of the hash STRING, which reveals nothing; the
# same set as tools/merge_accounts.py), prints names only, never a field. Pure, so --self-test drives it.
DEFAULT_PW_SHA256="c3d7234aee49a2723b63aed242c59fb180d78849cecee971a620fb321c80287f"
default_passwords_verdict() {
    case "${1:-}" in
        UNREADABLE) printf 'FAIL /etc/shadow could not be read (the release check runs as root)' ;;
        '')         printf 'PASS no account holds a base image'"'"'s default password' ;;
        *)          printf 'FAIL %s still hold(s) the base image'"'"'s default password (the save layer keeps it over the image): set your own with passwd, or reboot into a release whose 06onboard-accounts merges it away' "$1" ;;
    esac
}

# account_merge_verdict <the last line of /var/lib/1bit/accounts-merge.status | MISSING>: 06onboard-accounts merges the
# save layer's account files with the image's at every boot and records the outcome; a REFUSED merge leaves the box on
# its unmerged files (an update's account fixes, the locked root password among them, do not take effect) until a
# person resolves it, so it must not pass quietly. The reason holds names and ids only. Pure, so --self-test drives it.
account_merge_verdict() {
    case "${1:-MISSING}" in
        MISSING)       printf 'SKIP no account merge has run (an image without 06onboard-accounts, or not booted yet)' ;;
        *" ok:"*)      printf 'PASS the last boot merged the account files with the image (%s)' "$(printf '%s' "$1" | sed 's/^[^ ]* ok: //' | cut -c1-80)" ;;
        *" refused:"*) printf 'FAIL the last boot REFUSED to merge the account files, so the image'"'"'s account changes do not apply: %s' "$(printf '%s' "$1" | sed 's/^[^ ]* refused: //' | cut -c1-200)" ;;
        *)             printf 'FAIL /var/lib/1bit/accounts-merge.status says neither ok nor refused' ;;
    esac
}

# engine#3350 rc1: loom_verdict <gpu 1/0> <state: listed | absent | fetchfail:<why>> <reply> <serve's loom lines> <loom-serve
# processes> - the Loom route row. A known answer is not enough: `1bit serve` falls back to the llama.cpp route on
# purpose when a card is missing or a weight beside the model is not the card's (#3394/#3396), and that fallback answers
# 391 too. So the row passes only when serve said it routed the model to loom-serve, did not say it fell back, a
# loom-serve process ran, and the answer is right. Pure, so --self-test drives it and the row below uses the same code.
loom_verdict() {
    _g=${1:-0} _st=${2:-absent} _rp=${3:-} _ll=${4:-} _np=${5:-0} _m=${LOOM_MODEL:-Inkling-2-Mini-1bit}
    [ "$_g" = 1 ] || { printf 'SKIP no /dev/kfd or no /dev/dri/renderD*: this machine has no AMD GPU, so no Loom route can run'; return 0; }
    case "$_st" in
        listed) ;;
        absent) printf 'SKIP %s is not downloaded (--fetch pulls it: about 17.6 GB)' "$_m"; return 0 ;;
        fetchfail:*) printf 'FAIL --fetch asked for %s and it could not be pulled: %s' "$_m" "${_st#fetchfail:}"; return 0 ;;
        *) printf 'FAIL unknown state %s' "$_st"; return 0 ;;
    esac
    _fb=$(printf '%s\n' "$_ll" | grep -m1 'serving on the llama.cpp route')
    [ -z "$_fb" ] || { printf 'FAIL %s fell back to the llama.cpp route: %s' "$_m" "$(printf '%s' "$_fb" | sed 's/^.*1bit serve: //' | cut -c1-200)"; return 0; }
    # main's serve says "-> loom-serve card <card>", the rc1 build "<model> on loom (<loom-serve>)": either is the routing
    _rt=$(printf '%s\n' "$_ll" | grep -m1 -E -- '-> loom-serve card | on loom \(')
    [ -n "$_rt" ] || { printf 'FAIL serve never said it routed %s to loom-serve (no "-> loom-serve card" line in the Lemonade log), so the answer did not come from the Loom route' "$_m"; return 0; }
    [ "$_np" -gt 0 ] 2> /dev/null || { printf 'FAIL serve routed %s to loom-serve but no loom-serve process ran while it was loaded' "$_m"; return 0; }
    case "$_rp" in
        *391*) _how=$(printf '%s' "$_rt" | sed -n 's/.*1bit serve: loom route \([^:]*\):.*-> loom-serve card \([^ ]*\).*/route \1, card \2/p')
               [ -n "$_how" ] || _how=$(printf '%s' "$_rt" | sed -n 's/.*1bit serve: \(.*\) on loom (\([^)]*\)).*/\1 on \2/p')
               printf 'PASS %s answered 391 on loom-serve (%s)' "$_m" "$_how" ;;
        '') printf 'FAIL %s went through loom-serve but gave no reply' "$_m" ;;
        *)  printf 'FAIL %s went through loom-serve but did not answer 391: %s' "$_m" "$(printf '%s' "$_rp" | tr '\n' ' ' | cut -c1-160)" ;;
    esac
}

# engine#3350: hold_verdict <puppy 1/0> <GET /api/v1/hold status> <its body> <loaded models> <cycle outcome>
# `1bit-heavy -- <command>` frees every model slot around heavy work through Lemonade's hold (1bit-MONSTER/lemonade#58);
# without the endpoint it can only warn and run the command next to the loaded models, the shape that ran the box out of
# memory on 22 Nov. The row never takes a user's model away: with a model loaded it reads the endpoint only, and with
# none it runs the full hold -> active -> release -> inactive cycle (<cycle outcome>: "ok" or "fail <why>").
hold_verdict() {
    _pup=${1:-} _hs=${2:-} _hb=${3:-} _nl=${4:-0} _cy=${5:-}
    [ "$_pup" = 1 ] || { printf 'SKIP this image has no 1bit-heavy (os/mini)'; return 0; }
    case "$_hs" in
        200) ;;
        404) printf 'FAIL Lemonade has no hold endpoint (GET /api/v1/hold is 404): 1bit-heavy cannot free the models before heavy work (it needs 1bit-MONSTER/lemonade#58)'; return 0 ;;
        *)   printf 'FAIL GET /api/v1/hold answered %s: 1bit-heavy cannot tell whether it can hold the models' "${_hs:-nothing}"; return 0 ;;
    esac
    case "$_hb" in *'"active":true'*)
        printf 'SKIP a hold is active (%s): heavy work is running, so the cycle is not run over it' \
            "$(printf '%s' "$_hb" | sed -n 's/.*"reason":"\([^"]*\)".*/\1/p')"; return 0 ;;
    esac
    if [ "$_nl" -gt 0 ] 2> /dev/null; then
        printf 'PASS GET /api/v1/hold answers (no hold); the hold/release cycle was not run because %s model(s) are loaded and would be unloaded' "$_nl"
        return 0
    fi
    case "$_cy" in
        ok) printf 'PASS hold -> active -> release -> inactive: 1bit-heavy can free the model slots around heavy work' ;;
        fail*) printf 'FAIL the hold cycle failed: %s' "${_cy#fail }" ;;
        *) printf 'FAIL no model is loaded but the hold cycle did not run' ;;
    esac
}

# root_password_verdict <root's shadow password field, or the word UNREADABLE>: the image must not ship a usable
# default root password. The base the cuts are patched from carried the base distribution's public default (an MD5-crypt
# hash), so su (setuid) or sudo-with-the-root-password made any process root; the image now ships '*' (no password
# matches; console autologin and key-only ssh keep working). Judges the FORM of the field only and never prints it:
#   '*' or a '!' prefix  PASS  (no usable password)
#   a modern hash        PASS  (yescrypt $y$, sha-512 $6$, ...: a password a person set; passwd never writes MD5)
#   '$1$...' (MD5-crypt) FAIL  (the old images' default form: set your own with passwd, or update)
#   empty                FAIL  (no password at all: anyone at a login prompt is root)
# Pure, so --self-test drives it and the row below uses the same code.
root_password_verdict() {
    case "${1:-}" in
        UNREADABLE) printf 'FAIL /etc/shadow could not be read (the release check runs as root)' ;;
        '')         printf 'FAIL root has NO password at all: anyone at a login prompt is root' ;;
        '*'*|'!'*)  printf 'PASS root has no usable password (console autologin and ssh keys only)' ;;
        '$1$'*)     printf 'FAIL root has an MD5-crypt password, the form of the default the images up to v2026.49-rc1 shipped: set your own with passwd, or update' ;;
        '$'*)       printf 'PASS root has a password a person set (%s hash)' "$(printf '%s' "$1" | cut -d'$' -f2 | cut -c1-4)" ;;
        *)          printf 'FAIL root has a password field this check does not recognise (a DES hash or a plain value)' ;;
    esac
}

# layers_root_verdict <layers checked> <layers whose root field fails root_password_verdict, space-separated>: the
# image is a stack (lowerdir=/pup_b:/pup_ro2:/pup_f:/pup_z) and the base's bdrv, ABOVE the main SFS, carries its own
# etc/shadow, so a lock in the main SFS alone does not take effect. Every squashfs layer that has an etc/shadow must
# ship root with no usable password. The row passes each layer's field straight into root_password_verdict and
# never prints it. Pure, so --self-test drives it.
layers_root_verdict() {
    _n=${1:-0} _bad=${2:-}
    [ "$_n" -gt 0 ] || { printf 'SKIP no squashfs layer under the root overlay carries an etc/shadow (not the appliance)'; return 0; }
    [ -z "$_bad" ] || { printf 'FAIL %s ship(s) root with a usable password in its own etc/shadow (the image'"'"'s layers v2026.47 to v2026.49-rc1 carry the base default): update to a release that locks every layer' "$_bad"; return 0; }
    printf 'PASS root has no usable password in any of the %s image layer(s) that carry an etc/shadow' "$_n"
}

# local_system_ids_verdict <SYS_UID_MIN> <SYS_UID_MAX> <SYS_GID_MIN> <SYS_GID_MAX> (from /etc/login.defs; empty = not
# set): the box's own system accounts (useradd -r) must get ids the image's never use. Unset, SYS_UID_MAX defaults to
# 999 and useradd -r takes 999 down - the image's own system range (systemd-network 998, pipewire 994, ...), so an
# image that adds a system account can collide with one the box made and the account merge refuses. The image sets
# 800-899 (os/v3/puppy/local-system-ids.sh). Pure, so --self-test drives it.
local_system_ids_verdict() {
    if [ "${1:-}" = 800 ] && [ "${2:-}" = 899 ] && [ "${3:-}" = 800 ] && [ "${4:-}" = 899 ]; then
        printf "PASS useradd -r on this box allocates 800-899 (users and groups), a range the image's own system accounts do not use"
    else
        printf "FAIL /etc/login.defs SYS_UID_MIN/MAX %s-%s, SYS_GID_MIN/MAX %s-%s (want 800-899): useradd -r takes the image's own range (999 down) - update, or set the four keys to 800/899 in /etc/login.defs" \
            "${1:-unset}" "${2:-unset}" "${3:-unset}" "${4:-unset}"
    fi
}

# local_system_accounts_verdict <"name=id ..." of LOCAL system accounts/groups in the image's range | NOLAYERS>: an
# account or group the box made itself (not named by any image layer) with an id under 1000 outside 800-899 sits where
# the image's own system accounts live, so the first image that adds one with that id makes the account merge refuse
# on every boot (review cl-flm, engine#3569; strixhalo: ghrunner 999). Names and ids only. Pure, so --self-test drives it.
local_system_accounts_verdict() {
    case "${1:-}" in
        NOLAYERS) printf 'SKIP no squashfs image layers under the root overlay (not the appliance)' ;;
        '')       printf "PASS no local system account or group sits in the image's id range" ;;
        *)        printf "FAIL local system account(s)/group(s) in the image's id range: %s - an image that adds a system account there makes the account merge refuse: re-create them with useradd -r (now 800-899), or usermod -u / groupmod -g into 800-899 while nothing runs as them" "$1" ;;
    esac
}

# vulkan_verdict <backend dir present 1/0, or 2 = installed but this machine has NO AMD render node> <`llama-server --list-devices` output> <1-token run: "ok <what>" | "busy" (the
# GPU ticket did not come round) | "none" (no small GGUF staged) | "fail <why>"> <RADV's unresolved libraries, or empty>:
# Lemonade's llamacpp:vulkan must see the Radeon GPU through Mesa's RADV (os/v3/puppy/radv.pin) - rc1 shipped the Vulkan
# loader without a driver, so the backend listed as "installed" ran on the CPU (21.5 vs 55.8 tok/s published). The
# device is the first line naming RADV (not the ordinal Vulkan0: a second ICD could come first); a CPU Vulkan device
# (llvmpipe / lavapipe) is a FAIL, and so is a RADV that is present but cannot load. Pure, so --self-test drives it.
# chat_verdict <answer>: the chat row PASSES on the answer itself ("1BIT OK", any case, the row's request), never on
# tok/s alone - loom-serve replies through 1bit serve carry no predicted_per_second, which FAILed a correct answer
# in the v2026.49-rc2 check (29 Nov). Pure, so --self-test drives it.
# The answer counts only AFTER an inline <think>...</think> block (a server with reasoning parsing off leaves it in
# content) and only when it STARTS with the phrase (review cl-hrxsys on #3686: a model that only thought "I should
# say 1BIT OK" passed a substring match).
chat_verdict() {
    _cva=$(printf '%b' "${1:-}" | tr '\n' ' ' | sed 's/.*<\/think>//; s/<think>.*//' |
        sed 's/^[[:space:]"'"'"'`*]*//' | tr '[:lower:]' '[:upper:]')
    case "$_cva" in
        '1BIT OK'*) printf 'PASS answered 1BIT OK' ;;
        *) printf 'FAIL answered %.60s' "${1:-nothing}" ;;
    esac
}
# chat_pick (Lemonade's models JSON on stdin) -> "<id> plain|reasoning": a DOWNLOADED chat model, not an embedding or
# reranking model, not an NPU entry; the engine's own recipe (onebit) first, then plain chat before reasoning (a
# reasoning model spends its budget thinking), text before vision (MiniCPM-V answered "" to the text-only request on
# rc2), then the smallest - "the smallest" alone took Lemonade's Tiny-Test-Model (a 270M stub that answers "Okay,
# I'm ready."). Prints nothing when none qualifies (the row then falls back to the first model listed).
chat_pick() {
    python3 -I -c '
import json, re, sys
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(0)
ms = d.get("data", d) if isinstance(d, dict) else d
c = []
for e in ms if isinstance(ms, list) else []:
    i = e.get("id", ""); lb = [str(x).lower() for x in (e.get("labels") or [])]
    if not i or e.get("downloaded") is False or "npu" in i.lower(): continue
    if lb and ("chat" not in lb or "embeddings" in lb or "reranking" in lb): continue
    vis = "vision" in lb or re.search(r"(-V-|-VL|vision)", i, re.I) is not None
    test = re.search(r"tiny-test", i, re.I) is not None
    c.append((test, not lb, e.get("recipe") != "onebit", "reasoning" in lb, vis, e.get("size") or 1e9, i))   # labelled chat before unlabelled
if c:
    t = min(c)
    print(t[-1], "reasoning" if t[3] else "plain")' 2> /dev/null
}
# vulkan_gguf_ok <file>: 0 for a GGUF the 1-token run may load on its own - not a speculative drafter (dspark-*, *draft*)
# or a projector (*mmproj*): the rc2 check picked the Inkling dspark drafter as "the smallest GGUF" and llama.cpp could
# not load it (unknown pre-tokenizer inkling2). Pure, so --self-test drives it.
vulkan_gguf_ok() {
    case "$(basename "${1:-}" | tr '[:upper:]' '[:lower:]')" in
        dspark-*|*draft*|*mmproj*|'') return 1 ;;
        *-00001-of-[0-9][0-9][0-9][0-9][0-9].gguf) return 0 ;;   # a split GGUF opens from its first shard only
        *-[0-9][0-9][0-9][0-9][0-9]-of-[0-9][0-9][0-9][0-9][0-9].gguf) return 1 ;;   # (review cl-hf on #3686)
        *.gguf) return 0 ;;
        *) return 1 ;;
    esac
}
vulkan_verdict() {
    _vi=${1:-0} _vd=${2:-} _vr=${3:-none} _vm=${4:-}
    [ "$_vi" = 2 ] && { printf 'SKIP no AMD GPU render node on this machine (/sys/class/drm/renderD*/device/vendor 0x1002): a VM or another vendor - nothing for RADV to drive'; return 0; }
    [ "$_vi" = 1 ] || { printf 'SKIP llamacpp:vulkan is not installed on this machine (Lemonade has not fetched it)'; return 0; }
    _vn=$(printf '%s' "$_vd" | grep -m1 -E 'Vulkan[0-9]+:.*RADV' | sed 's/^ *Vulkan[0-9]*: *//' | cut -c1-70)
    if [ -z "$_vn" ]; then
        [ -z "$_vm" ] || { printf 'FAIL RADV is present but cannot load (missing: %s): llamacpp:vulkan runs on the CPU' "$_vm"; return 0; }
        case "$_vd" in
            *Vulkan[0-9]*:*llvmpipe*|*Vulkan[0-9]*:*lavapipe*) printf 'FAIL llamacpp:vulkan sees only a CPU Vulkan device (%s): it would run at CPU speed' "$(printf '%s' "$_vd" | grep -m1 -E 'Vulkan[0-9]+:' | sed 's/^ *//' | cut -c1-80)" ;;
            *) printf 'FAIL llamacpp:vulkan sees NO Radeon Vulkan device (no RADV driver?): it runs on the CPU - /usr/share/vulkan/icd.d/radeon_icd.json + libvulkan_radeon.so' ;;
        esac
        return 0
    fi
    case "$_vr" in
        ok*)  printf 'PASS llamacpp:vulkan sees %s and ran a token on it (%s)' "$_vn" "${_vr#ok }" ;;
        busy) printf 'PASS llamacpp:vulkan sees %s (the 1-token run waited for the GPU ticket and did not get it: not run beside another job)' "$_vn" ;;
        none) printf 'PASS llamacpp:vulkan sees %s (no small GGUF staged for the 1-token run)' "$_vn" ;;
        *)    printf 'FAIL llamacpp:vulkan sees %s but the 1-token run did not use it: %s' "$_vn" "${_vr#fail }" ;;
    esac
}

# pyxrt_verdict <the payload's python/ dir present 1/0> <`import pyxrt; print(pyxrt.implementation)` output, rc-tagged:
# "ok <implementation>" | "fail <why>">: the payload's pyxrt (engine#3594: XRT's Python binding on our NPU runtime, so
# AMD's IRON / mlir-air run on 1bit OS, which has no XRT) must import with the image's own python3 and say it is
# npu_rt. No device is opened. Pure, so --self-test drives it.
pyxrt_verdict() {
    [ "${1:-0}" = 1 ] || { printf 'SKIP the payload carries no python/ (no pyxrt in this build)'; return 0; }
    case "${2:-}" in
        "ok npu_rt")  printf 'PASS the payload'"'"'s pyxrt imports with the image'"'"'s python3 and is the npu_rt implementation' ;;
        ok*)          printf 'FAIL pyxrt imports but is not npu_rt (implementation: %s)' "${2#ok }" ;;
        *)            printf 'FAIL the payload'"'"'s pyxrt does not import with the image'"'"'s python3: %s' "$(printf '%s' "${2#fail }" | head -1 | cut -c1-120)" ;;
    esac
}

# loom_routes_verdict <results file>: engine#3618. rc1 shipped NO route cards (the payload's loom-cards was empty), so
# every Loom-route model was served on the llama.cpp fallback - Qwen3.8-27B at 13.11 tok/s against its route's 17.85
# leader - and no row noticed. One line per route of the shipped table (the payload's config/loom-routes.json):
#   <id> <card: ok | missing:<where>> <gguf: - (not downloaded) | path> <plan: loom | fallback:<serve's reason> | rc<N>:<why>>
# FAIL when any route has no usable card, or any downloaded route model does not plan loom-serve; PASS when every card is
# there and at least one route model planned loom; SKIP when the cards are there but no route model is downloaded (the
# plan is not proved; the board run fetches one for chat-loom first). "NOTABLE" = no routes table (an older payload).
# Pure, for --self-test.
loom_routes_verdict() {
    [ -s "${1:-}" ] || { printf 'SKIP the payload carries no Loom route table and no loom-serve (an older payload)'; return 0; }
    case "$(head -n 1 "$1")" in
        "-- noparser") printf 'FAIL no python3 to read the Loom route table: no route was checked'; return 0 ;;
        "-- notable "*) printf 'FAIL the payload has loom-serve but no Loom route table at %s: no route was checked' "$(head -n 1 "$1" | cut -c12-)"; return 0 ;;
    esac
    awk '
        { n++; id = $1; card = $2; gguf = $3; plan = $4; for (i = 5; i <= NF; i++) plan = plan " " $i
          if (card != "ok") { nc++; mc = mc (mc == "" ? "" : ", ") id " (" substr(card, 9) ")" }
          if (gguf != "-") { ng++; if (plan ~ /^loom($|\+)/) { nl++; if (plan != "loom") np++ } else { nf++; mf = mf (mf == "" ? "" : "; ") id ": " plan } } }
        END {
            if (nc > 0 || nf > 0) {
                printf "FAIL"
                if (nc > 0) printf " %d of %d Loom route(s) have no usable card, so their models serve on the llama.cpp fallback: %s.", nc, n, mc
                if (nf > 0) printf " %d downloaded route model(s) did not plan loom-serve: %s", nf, mf
                exit }
            if (nl > 0) { printf "PASS all %d Loom routes have their card; %d downloaded route model(s) plan loom-serve (1bit serve --print-backend rc 5, route matched by sha256)%s", n, nl, (np > 0 ? sprintf("; %d without its vision projector (text only)", np) : ""); exit }
            printf "SKIP all %d Loom routes have their card, but no route model is downloaded, so no plan was proved", n }' "$1"
}

# loom_routes_scan <routes json> <cards dir> <loom-serve> <HF cache> <1bit binary> <gpu 1/0> <out file>: writes one
# loom_routes_verdict line per route (see there). The row below runs it on the image; --self-test on a fake tree.
loom_routes_scan() {
    : > "$7"
    # no table: nothing to check only when there is no Loom server either (an older payload); a payload with loom-serve
    # and no table, or no python3 to read one, is a FAIL, never a quiet SKIP (rc1's shape; review cl-hrxtest)
    if [ ! -r "$1" ]; then [ -x "$3" ] && echo "-- notable $1" > "$7"; return 0; fi
    command -v python3 > /dev/null 2>&1 || { echo "-- noparser" > "$7"; return 0; }
    python3 -I -c 'import json,sys
for r in json.load(open(sys.argv[1]))["routes"]:
    m = r.get("match", {}); print(r["id"], r["card"], m.get("gguf_size", 0))' "$1" 2> /dev/null |
    while read -r _id _card _size; do
        _c=${_card%/model.json}
        if [ -f "$2/$_c/model.json" ]; then _cs=ok
        elif [ -d "/opt/1bit-package/loom-cards/$_c" ]; then _cs="missing:not-assembled-in-$2"
        else _cs=missing:payload; fi
        _g=$( [ "$_size" -gt 0 ] 2> /dev/null && find -L "$4" -name '*.gguf' -size "${_size}c" 2> /dev/null | head -1)
        if [ -z "$_g" ] || [ -z "$5" ] || [ "$6" != 1 ]; then printf '%s %s - -\n' "$_id" "$_cs" >> "$7"; continue; fi
        ONEBIT_LOOM_CARDS=$2 ONEBIT_LOOM_SERVE=$3 timeout 600 "$5" serve -m "$_g" --device hrx --print-backend \
            > "$7.out" 2> "$7.err" < /dev/null
        _rc=$?
        if [ "$_rc" = 5 ] && grep -q -- "loom route $_id: .*-> loom-serve card " "$7.err"; then
            # the plan is not the load: every weight the card's model.json names is a link under the card (1bit-loom-cards,
            # repointed by serve at the match) - a dangling one (a companion's MXFP8 experts, an mmproj, a drafter not
            # pulled) means loom-serve would fail to load it (reviews cl-nvfp4, cl-hf)
            # A missing VISION PROJECTOR is not a load failure: text loads and answers without it (measured 28 Nov on
            # loom-serve 0.3.0: Qwen3.5-4B's card with its mmproj-F16.gguf link dangling took the route and answered
            # 17*23 = 391, engine#3618), and the onebit catalogue entries pull no projector. It is reported, not failed.
            _dl=$(find -L "$2/$_c" -type l 2> /dev/null | sed "s|^$2/$_c/||" | grep -v 'mmproj' | head -3 | tr '\n' ' ')
            _dp=$(find -L "$2/$_c" -type l 2> /dev/null | sed "s|^$2/$_c/||" | grep 'mmproj' | head -2 | tr '\n' ' ')
            if [ -n "$_dl" ]; then _p="missing-weights:${_dl% }"
            elif [ -n "$_dp" ]; then _p="loom+no-projector:${_dp% }"
            else _p=loom; fi
        elif _w=$(grep -m1 -o "loom route $_id [^:]*, but [^:]*" "$7.err"); then _p="fallback:${_w#*, but }"
        else _p="rc$_rc:$(tail -n 1 "$7.err" | cut -c1-100)"; fi
        printf '%s %s %s %s\n' "$_id" "$_cs" "$_g" "$_p" >> "$7"
        rm -f "$7.out" "$7.err"
    done
}

# python_venv_verdict <python3 present 1/0> <`python3 -m venv` rc> <the venv's `pip --version` output>: users install
# Python wheels (AMD's IRON / mlir-air for the NPU, engine#3594) into a venv, and the base shipped venv WITHOUT ensurepip
# or pip wheels, so `python3 -m venv` failed on a fresh install ("ensurepip is not available"; os/v3/puppy/
# python-venv.pin adds them). Offline: ensurepip installs pip from /usr/share/python-wheels. Pure, for --self-test.
python_venv_verdict() {
    [ "${1:-0}" = 1 ] || { printf 'SKIP no python3 on this machine'; return 0; }
    [ "${2:-1}" = 0 ] || { printf 'FAIL python3 -m venv failed (no ensurepip / pip wheels? os/v3/puppy/python-venv.pin)'; return 0; }
    case "${3:-}" in
        pip\ *) printf 'PASS python3 -m venv makes a venv with %s' "$(printf '%s' "$3" | cut -d' ' -f1-2)" ;;
        *)      printf 'FAIL the venv was made but has no working pip (%s)' "$(printf '%s' "${3:-no output}" | head -1 | cut -c1-80)" ;;
    esac
}

# efi_pstore_verdict <EFI booted 0|1> <the /sys/fs/pstore line of /proc/mounts, or empty> <pstore's registered backend>:
# a hang must be able to leave a crash record (owner, 4 Dec: "the OS better get logs installed"). That needs pstore
# MOUNTED and its backend the EFI one: 03onboard-efivars loads efi_pstore (a module on 7.4.0-rc4-1bit, with no autoload
# this image runs), 1bit-logs mounts /sys/fs/pstore, and /sys/module/pstore/parameters/backend reads the name of the
# backend pstore_register() accepted ("efi_pstore"). An EFI-less boot has no EFI store at all: SKIP, not a pass.
efi_pstore_verdict() {
    if [ "${1:-0}" != 1 ]; then
        printf 'SKIP booted without EFI: there is no EFI pstore to keep a crash record in'
    elif [ -z "${2:-}" ]; then
        printf 'FAIL /sys/fs/pstore is not mounted (1bit-logs mounts it once /data is up): a crash or lockup record could not be read back'
    elif [ "${3:-}" != efi_pstore ]; then
        printf 'FAIL pstore is mounted but its backend is %s, not efi_pstore: a panic writes nowhere that survives a power-cycle (03onboard-efivars loads efi_pstore)' "${3:-none}"
    else
        printf 'PASS pstore is mounted with the efi_pstore backend: a panic, a hard lockup (61-1bit-lockup-panic.conf) or a reboot leaves its log tail in NVRAM for the next boot'
    fi
}

# container_runtime_verdict <root> (owner, 5 Dec: no container runtime in the image): 1bit OS ships no podman, docker,
# containerd or other OCI runtime, and no socket of one. Lemonade's container backends (gufo, halobox, nathanw) stay
# uninstallable on the appliance; Gufo's models come to the engine through the model-compatibility work instead.
# FAIL names every binary or socket found under <root> ("/" on the box); PASS when there is none.
container_runtime_verdict() {
    _cr=${1:-/}; _crf=''
    for _d in usr/bin usr/sbin bin sbin usr/local/bin usr/local/sbin usr/libexec/podman opt/bin; do
        for _n in podman docker dockerd containerd containerd-shim containerd-shim-runc-v2 ctr nerdctl runc crun \
                  buildah skopeo conmon lxc-start lxd incus; do
            [ -e "$_cr/$_d/$_n" ] || [ -L "$_cr/$_d/$_n" ] && _crf="$_crf /$_d/$_n"
        done
    done
    for _s in "$_cr"/run/docker.sock "$_cr"/var/run/docker.sock "$_cr"/run/podman/podman.sock \
              "$_cr"/run/containerd/containerd.sock "$_cr"/run/user/*/podman/podman.sock "$_cr"/run/user/*/docker.sock; do
        [ -e "$_s" ] || [ -L "$_s" ] && _crf="$_crf ${_s#"$_cr"}"
    done
    if [ -n "$_crf" ]; then
        printf 'FAIL a container runtime is in the image:%s - the owner ruled none (5 Dec)' "$_crf"
    else
        printf 'PASS no podman/docker/containerd/runc/crun binary and no container socket in the image'
    fi
}

# lockup_reboot_verdict <kernel.panic> <kernel.hardlockup_panic> [kernel.nmi_watchdog] (owner, 5 Dec, D4): a hard
# lockup must panic (so efi_pstore keeps its record, the efi-pstore row) AND the panic must reboot the box, not hold it
# until someone power-cycles it. kernel.panic is the reboot delay in seconds: 0 = wait forever (FAIL), > 0 = reboot after
# that long, < 0 = reboot at once (both PASS). /etc/sysctl.d/61-1bit-lockup-panic.conf sets 10 and 1. An unreadable
# value FAILs.
# kernel.nmi_watchdog (engine#3830): the hard-lockup detector IS the NMI watchdog, so with it off
# hardlockup_panic = 1 and kernel.panic are both inert - nothing detects the lockup to panic on. The kernel watches
# /proc/sys/kernel/hardlockup_panic only while the watchdog runs (kernel/watchdog.c arms it in
# watchdog_enable_hardlockup_detector), so a box can read 1 while nothing fires.
# The READER therefore decides whether it is checked: the third argument defaults to "not checked" here, while the
# live row always passes the value it read (empty when the file is missing), so an unreadable watchdog still FAILs.
lockup_reboot_verdict() {
    _lp=${1:-} _lh=${2:-} _nw=${3-not checked}
    case "$_lp" in
        ''|*[!0-9-]*|-|*?-*) printf 'FAIL kernel.panic cannot be read (%s): whether a lockup reboots the box cannot be told' "${_lp:-empty}"; return 0 ;;
    esac
    if [ "$_lp" -eq 0 ]; then
        printf 'FAIL kernel.panic = 0: after a panic or a hard lockup the box halts until it is power-cycled (61-1bit-lockup-panic.conf sets 10)'
    elif [ "$_lh" != 1 ]; then
        printf 'FAIL kernel.hardlockup_panic = %s, not 1: a hard lockup does not panic, so it neither leaves a crash record nor reboots' "${_lh:-unreadable}"
    elif [ "$_nw" != 'not checked' ] && [ "$_nw" != 1 ]; then
        printf 'FAIL kernel.nmi_watchdog = %s, not 1: the NMI watchdog is what DETECTS a hard lockup, so hardlockup_panic = 1 and kernel.panic never fire (the kernel refuses to arm a panic it cannot trigger)' "${_nw:-unreadable}"
    elif [ "$_lp" -lt 0 ]; then
        printf 'PASS a hard lockup panics (hardlockup_panic = 1%s) and the box reboots at once (kernel.panic = %s)' "$( [ "$_nw" = 1 ] && printf ', nmi_watchdog = 1')" "$_lp"
    else
        printf 'PASS a hard lockup panics (hardlockup_panic = 1%s) and the box reboots %s s later (kernel.panic = %s)' "$( [ "$_nw" = 1 ] && printf ', nmi_watchdog = 1')" "$_lp" "$_lp"
    fi
}

# lemonade_port_verdict <`iptables -S INPUT` output> (5 Dec): Lemonade (tcp/13305, no API key by default) is
# reachable from the private ranges and link-local only. FAIL: the INPUT policy is not DROP (every port is open); no
# rule lets 13305 in at all (the LAN cannot reach the box, U3); or any ACCEPT that can carry 13305 from beyond the
# private ranges. SKIP: no ruleset could be read (no iptables, not root). zz-onboard-ports writes the four.
# engine#3836, from #3834's row: "a rule that carries 13305" is not only `--dport 13305` on an INPUT line. A multiport
# (`-m multiport --dports 13305,1935`), a port range (`--dport 13000:13400`), a blanket `-A INPUT -j ACCEPT` and a
# negated source each let 13305 in without naming it, and the first version of this row reported PASS on all of them.
# `-s ! 10.0.0.0/8` is judged fail-closed as "any source"; a plain `! -s 10.0.0.0/8` is not (an accept that excludes
# one source is not an accept from all), so it is still FAIL, naming the rule instead of overstating the source.
lemonade_port_verdict() {
    # second argument: the rules of the chains INPUT jumps to. The live call passes `iptables -S`, because an accept
    # that hides in a user chain is invisible to an INPUT-only listing (engine#3836 review).
    [ -n "${1:-}" ] || { printf 'SKIP iptables -S INPUT returned nothing (no iptables, or not root): the Lemonade port rules cannot be read'; return 0; }
    printf '%s\n' "$1" | grep -qx -- '-P INPUT DROP' ||
        { printf 'FAIL the INPUT policy is not DROP (%s): every port, Lemonade tcp/13305 included, is open to anyone' "$(printf '%s\n' "$1" | grep -m1 -- '^-P INPUT' || echo unread)"; return 0; }

    # One awk program prints one line per finding. Conventions that keep this readable on every awk on this host:
    #  - no `x = "" + 1` style arithmetic: gawk 5.3.2 parses an assignment from a number-coerced string as a plain
    #    string assignment, so that idiom silently yields "" here (measured, engine#3836);
    #  - every variable is compared, never coerced, and `-F' '` is explicit so a field is a field.
    # One awk pass over the rules prints finding-tagged lines and (for a private port set) note-tagged ones, so a
    # private port set and a finding can never be confused for each other.
    _scan=$(printf '%s\n' "$1" ${2:+"$2"} | awk -F' ' '        BEGIN {
            split("10.0.0.0/8 172.16.0.0/12 192.168.0.0/16 169.254.0.0/16 127.0.0.0/8 127.0.0.1 127.0.0.1/32", a, " ")
            for (i in a) prv[a[i]] = 1
            split("ESTABLISHED RELATED", st, " ")
            for (i in st) ok_state[st[i]] = 1
            split("ACCEPT DROP REJECT RETURN LOG MARK QUEUE", t, " ")
            for (i in t) terminal[t[i]] = 1
            # ne must start as the NUMBER 0: an unset variable used as a subscript makes the string key "", so
            # `ed_from[ne]` and `ed_from[0]` would be different elements and the first edge would vanish.
            ne = 0
        }
        function covers(tok,   parts, np) {
            if (tok == "13305") return 1
            np = split(tok, parts, ":")
            if (np == 2) { if (parts[1] != "" && parts[2] != "" && (parts[1] + 0) <= 13305 && 13305 <= (parts[2] + 0)) return 1 }
            return 0
        }
        # Only the chains a packet arriving on 13305 can reach decide whether it is open: INPUT, then whatever INPUT
        # jumps (-j) or goes (-g) to, transitively. The stock image accepts everything on OUTPUT
        # (zz-onboard-ports:71 lifts the OUTPUT drop), and a FORWARD accept never sees a locally delivered packet, so
        # judging every -A rule convicted a correctly built box.
        /^-N / { declared[$2] = 1; next }
        /^-P / { next }
        {
            if ($1 != "-A") next
            chain = $2
            nr[chain] = nr[chain] + 1
            rules[chain, nr[chain]] = $0
            # (a quoted argument, the --comment text, is blanked first: its words are not options)
            pe = $0; gsub(/"([^"\\]|\\.)*"/, "\"\"", pe); npe = split(pe, ge, " ")
            for (i = 3; i <= npe; i++) {
                if (ge[i] == "--comment") { i++; continue }
                if (ge[i] != "-j" && ge[i] != "--jump" && ge[i] != "-g" && ge[i] != "--goto") continue
                tgt = ge[i + 1]
                if (tgt == "" || (tgt in terminal)) continue
                if ((chain SUBSEP tgt) in seen) continue
                seen[chain SUBSEP tgt] = 1
                ed_from[ne] = chain; ed_to[ne] = tgt; ne = ne + 1
            }
        }
        # A chain INPUT jumps to, whose rules were not given: the jump cannot be judged, and an accept inside it
        # would let 13305 in unseen. Refuse rather than call it clean.
        END {
            # Breadth-first over the jump/goto edges from INPUT.
            rch["INPUT"] = 1; bfsq[0] = "INPUT"; nq = 1; bh = 0
            while (bh < nq) {
                cur = bfsq[bh]; bh = bh + 1
                for (ei = 0; ei < ne; ei++) {
                    if (ed_from[ei] != cur) continue
                    if (ed_to[ei] in rch) continue
                    rch[ed_to[ei]] = 1; bfsq[nq] = ed_to[ei]; nq = nq + 1
                }
            }
            for (ei = 0; ei < ne; ei++) {
                if (!(ed_to[ei] in rch)) continue
                if (nr[ed_to[ei]] > 0) continue
                # A chain the listing declares with -N and gives no rules is EMPTY, not missing: a packet that
                # jumps there falls back to the caller, which is exactly what is being judged. Only a chain that
                # was never mentioned is "rules not given".
                if (ed_to[ei] in declared) continue
                printf "UNJUDGED INPUT reaches chain %s, whose rules were not given (pass the whole ruleset: iptables -S)\n", ed_to[ei]
            }
            for (ci = 0; ci < nq; ci++) {
                c = bfsq[ci]
                for (r = 1; r <= nr[c]; r++) {
                    line = rules[c, r]
                    # (the quoted string honours \" inside it: iptables -S prints --comment "x\" -p udp \"y" that way)
                    # engine#3913 review: a quoted argument (iptables -S quotes a --comment with spaces) is blanked before
                    # the options are read, and --comment skips its argument either way: comment text such as
                    # "-p udp" is not an option
                    pl = line; gsub(/"([^"\\]|\\.)*"/, "\"\"", pl)
                    nf = split(pl, f, " ")
                    src = ""; neg = 0; ports = ""; ports_neg = 0; jump = ""; neg_i_t = 0; ct_ok_t = 1; ct_neg_t = 0; ct = ""; proto = ""; proto_neg = 0
                    for (i = 3; i <= nf; i++) {
                        if (f[i] == "--comment") { i++; continue }
                        if (f[i] == "!") {
                            if (f[i + 1] == "-s" || f[i + 1] == "--source") { neg = 1; i++ }
                            else if (f[i + 1] == "-i" || f[i + 1] == "--in-interface") { neg_i_t = 2; i++ }
                            else if (f[i + 1] == "--ctstate" || f[i + 1] == "--state") { ct_neg_t = 1; i++ }
                            else if (f[i + 1] == "-p" || f[i + 1] == "--protocol") { proto_neg = 1; proto = f[i + 2]; i = i + 2 }
                            else if (f[i + 1] == "--dport" || f[i + 1] == "--dports" || f[i + 1] == "--destination-port") { ports_neg = 1; ports = f[i + 2]; i = i + 2 }
                            continue
                        }
                        if (f[i] == "-p" || f[i] == "--protocol") {
                            if (f[i + 1] == "!") { proto_neg = 1; proto = f[i + 2]; i = i + 2 } else { proto = f[i + 1]; i++ }
                            continue
                        }
                        if (f[i] == "-i" || f[i] == "--in-interface") { neg_i_t = (f[i + 1] == "lo") ? 1 : 2; i++; continue }
                        if (f[i] == "--ctstate" || f[i] == "--state") {
                            ct = f[i + 1]
                            nst = split(ct, sl, ",")
                            for (k = 1; k <= nst; k++) if (!(sl[k] in ok_state)) ct_ok_t = 0
                            i++; continue
                        }
                        if (f[i] == "-s" || f[i] == "--source") { if (f[i + 1] == "!") neg = 1; else src = f[i + 1]; i++; continue }
                        if (f[i] == "--dport" || f[i] == "--dports" || f[i] == "--destination-port") {
                            if (f[i + 1] == "!") { ports_neg = 1; ports = f[i + 2]; i = i + 2 } else { ports = f[i + 1]; i++ }
                            continue
                        }
                        if (f[i] == "-j" || f[i] == "--jump") { jump = f[i + 1]; i++; continue }
                    }
                    if (jump != "ACCEPT") continue
                    # engine#3912: a rule restricted to a protocol that is not tcp cannot admit tcp/13305 (the v2026.50
                    # box: -A icmp_packets -p icmp -m icmp --icmp-type 11 -j ACCEPT read as a blanket ACCEPT). No -p,
                    # all/0, tcp/6, or a negated other protocol (! -p udp) still match tcp and are judged below.
                    pt = (proto == "tcp" || proto == "6")
                    pany = (proto == "" || proto == "all" || proto == "0")
                    if (proto_neg) { if (pany || pt) continue }
                    else if (!pany && !pt) continue
                    portno = portno + 1
                    baseline = (neg_i_t == 1) || (neg_i_t == 0 && ct != "" && ct_ok_t == 1 && ct_neg_t == 0)
                    if (ports == "") { if (!baseline) { printf "BAD a blanket ACCEPT (%s)\n", line; nb = nb + 1 } continue }
                    ntok = split(ports, tok, ",")
                    hit = 0
                    for (k = 1; k <= ntok; k++) { if (covers(tok[k])) hit = 1 }
                    # engine#3913 review: a negated port match (! --dport 22, -m multiport ! --dports 22,80) is every port
                    # but those, so it covers 13305 unless 13305 is among them
                    if (ports_neg) { hit = !hit; ports = "! " ports }
                    if (!hit) continue
                    found = found + 1
                    if (ports != "13305") {
                        if (neg) { printf "BAD a negated source (%s)\n", line; nb = nb + 1 }
                        else if (src == "") { printf "BAD a port set covering 13305 from any source (%s)\n", line; nb = nb + 1 }
                        else if (src in prv) printf "SET %s %s\n", src, ports
                        else { printf "BAD a port set covering 13305 from %s (%s)\n", src, line; nb = nb + 1 }
                        continue
                    }
                    if (neg) { printf "BAD a negated source (%s)\n", line; nb = nb + 1 }
                    else if (src == "") { printf "BAD tcp/13305 from any source (%s)\n", line; nb = nb + 1 }
                    else if (!(src in prv)) { printf "BAD %s (%s)\n", src, line; nb = nb + 1 }
                }
            }
            # "no reachable rule carries 13305" is a finding of its own: a policy-only listing reaches nothing, so the
            # rule counter stays unset and testing it let a bare DROP policy read as "open to the private ranges".
            if (found == 0 && nb == 0) printf "NONE no rule lets tcp/13305 in: Lemonade cannot be reached from the LAN (zz-onboard-ports)\n"
        }
        ' | sort -u)
    # A chain INPUT reaches whose rules were not given: an accept could hide there, so it is a refusal, and it comes
    # before every other verdict because it is the only one that cannot be decided from what was passed.
    if printf '%s\n' "$_scan" | grep -q '^UNJUDGED '; then
        printf 'FAIL %s' "$(printf '%s\n' "$_scan" | sed -n 's/^UNJUDGED //p' | tr '\n' ';' | sed 's/;$//')"; return 0
    fi
    if printf '%s\n' "$_scan" | grep -q '^NONE '; then
        printf 'FAIL no rule lets tcp/13305 in: Lemonade cannot be reached from the LAN (zz-onboard-ports)'; return 0
    fi
    _bad=$(printf '%s\n' "$_scan" | sed -n 's/^BAD //p' | tr '\n' ' ')
    _set=$(printf '%s\n' "$_scan" | sed -n 's/^SET //p' | head -1)

    if [ -n "$_bad" ]; then
        printf 'FAIL tcp/13305 (Lemonade, no API key by default) is reachable beyond the private ranges: %s- it must be the private ranges or link-local only (zz-onboard-ports)' "$_bad"
    elif [ -n "$_set" ]; then
        printf 'PASS tcp/13305 (Lemonade) is reachable from the private ranges and link-local only, over a port set (%s) rather than the single-port rules zz-onboard-ports writes, INPUT policy DROP' "$_set"
    else
        printf 'PASS tcp/13305 (Lemonade) is open to the private ranges and link-local only, INPUT policy DROP'
    fi
}

# privileged_groups_verdict <group file> <passwd file>: no user but root may be in a group whose members are root in all
# but name - disk (raw block devices), kmem (kernel memory), shadow (password hashes), root, sudo, wheel - as a listed
# member or by primary gid. Puppy's base put its desktop user spot (uid 502) in disk and kmem, which undercuts the
# signed in-system updater (cl-npuconc, v2026.49-rc1); os/v3/puppy/harden-groups.sh takes them out at build time.
privileged_groups_verdict() {
    _gf=${1:-/etc/group} _pf=${2:-/etc/passwd}
    [ -r "$_gf" ] || { printf 'FAIL %s cannot be read, so who is in disk/kmem/shadow cannot be told' "$_gf"; return 0; }
    _bad=$(awk -F: -v PF="$_pf" '
        BEGIN { split("disk kmem shadow root sudo wheel", g, " "); for (i in g) priv[g[i]] = 1 }
        FILENAME == PF { if ($1 != "root" && $3 != 0) pgid[$4] = pgid[$4] " " $1; next }
        ($1 in priv) {
            n = split($4, m, ",")
            for (i = 1; i <= n; i++) if (m[i] != "" && m[i] != "root") out = out " " m[i] "(" $1 ")"
            if ($3 in pgid) { k = split(pgid[$3], u, " "); for (j = 1; j <= k; j++) if (u[j] != "") out = out " " u[j] "(" $1 ", primary)" }
        }
        END { print out }' "$_pf" "$_gf" 2>/dev/null)
    _bad=$(printf '%s' "$_bad" | sed 's/^ *//')
    if [ -n "$_bad" ]; then
        printf 'FAIL a user other than root is in a root-equivalent group: %s - raw disk or kernel memory access is root in all but name (os/v3/puppy/harden-groups.sh)' "$_bad"
    else
        printf 'PASS only root is in disk, kmem, shadow, root, sudo, wheel'
    fi
}

# engine#3310: node_verdict <puppy 1/0> <node --version> <npm --version> <npm prefix -g> <prefix's mount point> [<data mount>]
# 1bit OS ships Node.js so `lemonade launch <agent>` can follow its own `npm i -g <agent>` hint, and the global prefix has
# to be ON the data partition: the live stick's root is RAM, so a prefix anywhere else loses the agent at the next boot.
# The prefix's mount point is what df says for it, so a /data that is only a directory on the root (no partition mounted)
# fails rather than passing on its name. os/mini does not ship Node.js: there it is a SKIP.
node_verdict() {
    _pup=${1:-} _nv=${2:-} _pv=${3:-} _pre=${4:-} _mnt=${5:-} _data=${6:-/data}
    case "$_nv" in v[0-9]*) ;; *)
        [ "$_pup" = 1 ] || { printf 'SKIP this image does not ship Node.js (1bit OS does, engine#3310)'; return 0; }
        printf 'FAIL node --version printed %s: `lemonade launch <agent>` cannot install an npm-distributed agent (pi, claude, codex, opencode)' "'${_nv:-nothing}'"; return 0 ;;
    esac
    case "$_pv" in [0-9]*.[0-9]*) ;; *)
        printf 'FAIL node %s runs but npm --version printed %s: the agents install through npm' "$_nv" "'${_pv:-nothing}'"; return 0 ;;
    esac
    case "$_pre" in
        "$_data"/*) ;;
        *) printf 'FAIL npm %s global prefix is %s, not on %s: an agent installed with npm i -g is gone after a reboot' "$_pv" "'${_pre:-unset}'" "$_data"; return 0 ;;
    esac
    [ "$_mnt" = "$_data" ] || {
        printf 'FAIL npm global prefix %s is on %s, not on the mounted data partition %s: it would not survive a reboot' "$_pre" "'${_mnt:-unknown}'" "$_data"; return 0; }
    printf 'PASS node %s, npm %s, global prefix %s on the data partition (installing an agent needs the network; offline, lemonade launch prints its own hint)' "$_nv" "$_pv" "$_pre"
}

# engine#3437: the NPU's idle eviction, read from the recipe options 10lemonade writes. 23 Nov (strixhalo, v2026.48):
# Qwen3-0.6B-NPU-1bit was loaded from the web UI at 21:50Z, answered one chat, and held the NPU for 1 h 54 min until an
# unload-all. Lemonade ships idle eviction OFF: resources/defaults.json has "auto_evict": false, and
# src/cpp/server/eviction_engine.cpp:84-91 skips a model unless its recipe options carry auto_evict: true (a JSON
# boolean; a string "true" is ignored), so evict_idle_timeout - 300 s by default - is never consulted. The v3
# appliance's 10lemonade runs /usr/local/bin/1bit-npu-idle-evict before lemond; for every onebit NPU model it writes
# {"auto_evict": true, "evict_idle_timeout": 600} under Lemonade's canonical id (builtin.<name> for a catalogue entry,
# user.<name> for a pulled one; an old bare key is the same model and is extended in place). The NPU test below is the
# helper's own and so is the canonical-id resolution, so the row and the boot step cannot drift into two definitions.
# This reads the file, not the device: a VM checks it as well as the board.
#   PASS  every NPU model the image knows has auto_evict true; the idle timeout each one will use is printed
#   FAIL  an NPU model has no entry / auto_evict is false or not a boolean / its entry is not an object / the file is
#         missing or not JSON - in every one of those Lemonade skips it and the NPU stays held. A user model pulled
#         since the last boot has no entry yet; the boot step sets it at the next boot
#   SKIP  no catalogue to read, or a catalogue with no onebit NPU model in it
# The timeout alone is not a FAIL: with auto_evict on, a missing or non-integer value falls back to Lemonade's 300 s
# and the model is still evicted. The row prints the effective value, so a 24 h timeout is visible in the transcript.
# The engine also skips a pinned model (eviction_engine.cpp:81-82), a person's deliberate "keep this one resident": the
# boot step still writes the option for it and the image ships none pinned, so the row asks for it on every NPU model
# and does not try to interpret a pin.
# npu_idle_evict_verdict <catalogue> <user_models.json or ''> <recipe_options.json>
npu_idle_evict_verdict() {
    python3 -I - "$1" "$2" "$3" <<'PY'
import json, sys
cat, user, ro = sys.argv[1], sys.argv[2], sys.argv[3]

def load(p):
    try:
        with open(p) as f:
            return json.load(f), None
    except FileNotFoundError:
        return None, "missing"
    except OSError:
        return None, "unreadable"
    except ValueError:
        return None, "not-json"

def is_npu(name, v):
    # The boot step's own test (/usr/local/bin/1bit-npu-idle-evict), kept identical on purpose.
    if not isinstance(v, dict) or v.get("recipe") != "onebit":
        return False
    ck = v.get("checkpoint") or ""
    if isinstance(v.get("checkpoints"), dict):
        ck = " ".join(str(x) for x in v["checkpoints"].values())
    opts = v.get("recipe_options")
    if not isinstance(opts, dict):
        opts = {}
    return ("-npu-" in name.lower() or name.lower().endswith("-npu")
            or "fastflowlm/" in ck.lower()
            or str(opts.get("onebit_backend", "")).lower() == "npu")

c, _ = load(cat)
if not isinstance(c, dict):
    print("SKIP no readable catalogue at %s: nothing in this image names its NPU models" % cat)
    sys.exit(0)
want = [("builtin", k) for k, v in c.items() if is_npu(k, v)]
u, _ = load(user)
if isinstance(u, dict):
    want += [("user", k) for k, v in u.items() if is_npu(k, v)]
if not want:
    print("SKIP the catalogue at %s ships no onebit NPU model: nothing to set idle eviction for" % cat)
    sys.exit(0)
r, why = load(ro)
if r is None:
    if why == "not-json":
        print("FAIL %s is not valid JSON: lemond cannot read it either, so no NPU model has auto_evict on" % ro)
    elif why == "unreadable":
        print("FAIL %s cannot be read: nothing there turns Lemonade's idle eviction on for %s" % (ro, ", ".join(n for _, n in want)))
    else:
        print("FAIL no recipe_options.json at %s: nothing there turns auto_evict on, and Lemonade ships it off "
              "(defaults.json), so an idle load of %s is never evicted" % (ro, ", ".join(n for _, n in want)))
    sys.exit(0)
if not isinstance(r, dict):
    print("FAIL %s is not a JSON object: lemond reads recipe options from it, so every NPU model stays unevictable" % ro)
    sys.exit(0)

def canonical(src, name):
    if src == "user":
        return "user." + name
    # The boot step extends an old bare key in place; Lemonade's store migrates it to builtin.<name> at startup.
    return name if ("builtin." + name) not in r and name in r else "builtin." + name

good, bad = [], []
for src, name in want:
    k = canonical(src, name)
    e = r.get(k)
    if not isinstance(e, dict):
        if k in r:
            bad.append("%s (its entry is not an object)" % k)
        elif src == "user":
            bad.append("%s (no entry; a user model pulled since the last boot is set at the next boot)" % k)
        else:
            bad.append("%s (no entry)" % k)
        continue
    ae = e.get("auto_evict")
    if ae is not True:
        if "auto_evict" not in e:
            bad.append("%s (auto_evict not set)" % k)
        elif isinstance(ae, str):
            bad.append('%s (auto_evict is the string "%s", not a JSON boolean)' % (k, ae))
        elif isinstance(ae, bool):
            bad.append("%s (auto_evict is false)" % k)
        else:
            bad.append("%s (auto_evict is %s, not true)" % (k, json.dumps(ae)))
        continue
    to = e.get("evict_idle_timeout")
    if isinstance(to, int) and not isinstance(to, bool) and to > 0:
        good.append("%s (%d s)" % (k, to))
    else:
        good.append("%s (300 s, Lemonade's default)" % k)

if bad:
    print("FAIL %d of %d NPU model(s) would not be evicted when idle (%s): %s - Lemonade's eviction_engine.cpp:84-91 "
          "skips a model unless a per-model auto_evict is true" % (len(bad), len(want), ro, "; ".join(bad)))
else:
    print("PASS %d NPU model(s) evict when idle: %s" % (len(good), ", ".join(good)))
PY
}

# engine#3399: the running lemond's environment and the payload's own HRX backend, for the *-HRX catalogue rows.
# Lemonade's stock llamacpp-hrx recipe installs upstream's hrx-b99 bundle when nothing points it at a local build, and
# that bundle registers no HRX0 on 1bit OS (--list-devices -> "Available devices: (none)"), so every -HRX row fails
# with `--device: invalid device: HRX0`. The release package's launcher (scripts/lemond-onebit.sh) names the package's
# own 1bit/lemonade-hrx in LEMONADE_HRX_HRX_BIN. This verdict judges what the RUNNING lemond's environment says: a path
# that exists and is executable passes; a value that is not a path makes Lemonade install its own build again;
# `builtin` is the documented opt-out and is a SKIP, not a pass. Pure, so --self-test drives it.
hrx_recipe_verdict() {  # <LEMONADE_HRX_HRX_BIN from lemond's environ, or empty> <exists 1/0> <executable 1/0>
    case "${1:-}" in
        '')
            printf 'FAIL lemond has no LEMONADE_HRX_HRX_BIN: its llamacpp-hrx recipe would install upstream hrx-b99, which registers no HRX0 on this GPU'
            return 0 ;;
        builtin)
            printf "SKIP LEMONADE_HRX_HRX_BIN=builtin: this image deliberately uses Lemonade's own HRX download"
            return 0 ;;
    esac
    case "$1" in
        /*) ;;
        *)  printf 'FAIL LEMONADE_HRX_HRX_BIN=%s is not a path, so Lemonade installs its own HRX build instead' "$1"
            return 0 ;;
    esac
    [ "${2:-0}" = 1 ] || { printf 'FAIL LEMONADE_HRX_HRX_BIN=%s does not exist' "$1"; return 0; }
    [ "${3:-0}" = 1 ] || { printf 'FAIL LEMONADE_HRX_HRX_BIN=%s is not executable, so lemond cannot start it' "$1"; return 0; }
    printf "PASS lemond runs the payload's own HRX backend for its llamacpp-hrx recipe: %s" "$1"
}

# Strata is a Python backend: strata_server.cpp copies resources/strata_prepare.py beside lemond before it starts
# the downloaded Strata pack, and backend_versions.json names the pack it fetches. A payload whose catalogue ships a
# `recipe: strata` row needs both, or the first Strata request fails after the model is selected. Pure, so --self-test
# drives it against fixture trees.
strata_payload_missing() {  # <payload dir> -> the Strata pieces absent from it, payload-relative and space-separated
    _sp_dir=${1:-} _sp_out=
    [ -f "$_sp_dir/bin/resources/strata_prepare.py" ] || _sp_out="$_sp_out bin/resources/strata_prepare.py"
    if [ ! -f "$_sp_dir/bin/resources/backend_versions.json" ] || \
       ! grep -qE '"strata"[[:space:]]*:[[:space:]]*\{' "$_sp_dir/bin/resources/backend_versions.json" 2>/dev/null; then
        _sp_out="$_sp_out bin/resources/backend_versions.json(strata)"
    fi
    printf '%s' "$_sp_out"
}

strata_payload_verdict() {  # <payload dir> -> FAIL naming the missing pieces, or PASS
    _spv_miss=$(strata_payload_missing "$1")
    if [ -n "$_spv_miss" ]; then
        printf 'FAIL the payload ships Strata catalogue rows but its Strata resources are incomplete:%s - the first Strata request fails after model selection' "$_spv_miss"
    else
        printf 'PASS strata_prepare.py and backend_versions.json(strata) are both in the payload beside the catalog that needs them'
    fi
}

# ── flm-runtime: Lemonade's flm.runtime config value (xrt|hrx) ───────────────────────────────────────────────────
# The pinned fork's config API accepts `flm.runtime` only as 'xrt' or 'hrx' (`'flm.runtime' must be 'xrt' or 'hrx'`,
# runtime_config.cpp validate), and an older config without the key defaults to xrt. Startup does not validate the loaded
# config.json: fastflowlm_server.cpp treats anything but 'hrx' as xrt (the xrt asset path). This row reads the image's
# own config.json as a hygiene check for a hand-edited bad value. Pure, so --self-test drives it against fixtures.
flm_runtime_verdict() {  # <config.json path>
    python3 -I - "$1" <<'PY'
import json, sys
p = sys.argv[1]
try:
    with open(p) as f: d = json.load(f)
except FileNotFoundError:
    print("SKIP no config.json at %s: Lemonade will seed one on first boot" % p); sys.exit(0)
except OSError:
    print("FAIL %s cannot be read, so Lemonade's flm.runtime cannot be checked" % p); sys.exit(0)
except ValueError:
    print("FAIL %s is not valid JSON: lemond refuses to start with this config" % p); sys.exit(0)
if not isinstance(d, dict):
    print("FAIL %s is not a JSON object: lemond refuses to start with this config" % p); sys.exit(0)
flm = d.get("flm")
if flm is None:
    print("PASS no flm section in %s: Lemonade defaults flm.runtime to xrt" % p); sys.exit(0)
if not isinstance(flm, dict):
    print("FAIL %s has a non-object flm value: lemond refuses the config" % p); sys.exit(0)
rt = flm.get("runtime")
if rt is None:
    print("PASS no flm.runtime in %s: Lemonade defaults it to xrt" % p); sys.exit(0)
if rt in ("xrt", "hrx"):
    print("PASS flm.runtime=%s in %s" % (rt, p)); sys.exit(0)
print("FAIL flm.runtime=%s in %s: the config API accepts only 'xrt' or 'hrx' and rejects this value; a config.json value is read as xrt (the only special value is 'hrx') - fix it or the setting will not match the UI" % (json.dumps(rt), p))
PY
}
# Fork Lemonade links OpenSSL 3 dynamically (libssl.so.3 and libcrypto.so.3). An image without the runtime loads
# lemond only until the dynamic loader stops it; this verdict reads `ldd` of the payload's lemond. Pure, so
# --self-test drives it against the two failure shapes and the resolved one.
openssl3_ldd_verdict() {  # <ldd output for lemond>
    _ol=${1:-}
    if printf '%s\n' "$_ol" | grep -qE '(libssl\.so\.3|libcrypto\.so\.3).*not found'; then
        printf 'FAIL lemond cannot resolve OpenSSL 3: %s - the image lacks libssl3t64' "$(printf '%s\n' "$_ol" | grep -E '(libssl\.so\.3|libcrypto\.so\.3).*not found' | tr '\n' ';' | sed 's/;[[:space:]]*$//')"
        return 0
    fi
    if ! printf '%s\n' "$_ol" | grep -q 'libssl\.so\.3'; then
        printf 'FAIL lemond does not link libssl.so.3: the fork requires OpenSSL 3, so this binary is not the pinned build or was linked without it'
        return 0
    fi
    if ! printf '%s\n' "$_ol" | grep -q 'libcrypto\.so\.3'; then
        printf 'FAIL lemond does not link libcrypto.so.3: the fork requires OpenSSL 3, so this binary is not the pinned build or was linked without it'
        return 0
    fi
    printf 'PASS lemond resolves OpenSSL 3 (libssl.so.3 and libcrypto.so.3)'
}

# ── loom-extra-bundle: a moved Loom bundle under extra_models_dir ───────────────────────────────────────────────────
# The pinned fork reads a Loom bundle cache folder (`models--<org>--<repo>`) directly under extra_models_dir, with the
# weights beside `model.json` and `model.json.lock`; subfolders are not searched and a missing lock/weights is ignored
# (pull fetches into the managed models_dir instead). The appliance stages cards in /data/loom-cards, outside
# extra_models_dir, so this row checks whichever moved bundles are present there. Pure, so --self-test runs it.
loom_extra_bundle_verdict() {  # <extra_models_dir>
    python3 -I - "$1" <<'PY'
import json, os, sys
root = sys.argv[1]
if not os.path.isdir(root):
    print("SKIP extra_models_dir %s is not a directory: no moved Loom bundle can be read there" % root); sys.exit(0)
found = []
for dp, dn, fn in os.walk(root):
    if "model.json" not in fn: continue
    card_path = os.path.join(dp, "model.json")
    try:
        with open(card_path) as f: card = json.load(f)
    except Exception:
        continue
    if not (isinstance(card, dict) and isinstance(card.get("schema_version"), int)
            and card.get("schema_version") >= 1):
        continue
    rel = os.path.relpath(dp, root).split(os.sep)
    mi = next((i for i, part in enumerate(rel) if part.startswith("models--")), None)
    bundle = "/".join(rel[mi:]) if mi is not None else dp
    if mi != 0:
        print("FAIL Loom bundle %s sits in a subfolder of extra_models_dir %s: the fork does not search recursively, so it is not read there; move its models--... cache folder directly under %s" % (bundle, root, root))
        sys.exit(0)
    if len(rel) != 3 or rel[1] != "snapshots":
        print("FAIL Loom bundle %s has model.json at %s, not at snapshots/<revision>/model.json: the fork only reads a cache snapshot beside its card and lock" % (rel[0], "/".join(rel)))
        sys.exit(0)
    lock_path = os.path.join(dp, "model.json.lock")
    if not os.path.isfile(lock_path):
        print("FAIL Loom bundle %s has model.json but no model.json.lock: the fork treats it as incomplete and pulls into models_dir instead" % rel[0])
        sys.exit(0)
    others = 0
    for sdp, sdn, sfn in os.walk(dp):
        for f in sfn:
            fp = os.path.join(sdp, f)
            if fp in (card_path, lock_path): continue
            try:
                if os.path.getsize(fp) > 0: others += 1
            except OSError:
                pass
    if not others:
        print("FAIL Loom bundle %s has only model.json and model.json.lock, no weights beside them: the fork does not read it from extra_models_dir and pulls into models_dir instead" % rel[0])
        sys.exit(0)
    found.append(rel[0])
if not found:
    print("PASS no moved Loom bundle under extra_models_dir %s (cards staged in /data/loom-cards stay outside it)" % root)
else:
    print("PASS moved Loom bundle(s) directly under extra_models_dir %s with weights beside card and lock: %s" % (root, ", ".join(sorted(set(found)))))
PY
}

# --self-test: assert the lemonade verdict on the cases that matter (tests/release_check_row.sh runs
# this in CI). The unprepared-stick case is the one that used to false-PASS: 200 with the key, an empty
# body and no status without it.
# --fetch (or ONEBIT_CHECK_FETCH=1): pull what a row needs and cannot find, instead of skipping it - today the hrx-placement
# row's named 4B GGUF (2.5 GB, through this machine's own `lemonade pull`). The release run uses it (docs/releases.md,
# engine#3353); a user's run does not download gigabytes unasked.
FETCH=${ONEBIT_CHECK_FETCH:-}
for _a in "$@"; do [ "$_a" = --fetch ] && FETCH=1; done
if [ "${1:-}" = --self-test ]; then
    API=http://127.0.0.1:13305
    rc=0
    check() {  # <want> <got>
        want=$1; g=${2:-}
        case "$g" in
            "$want"*) printf 'ok   %s\n' "$(printf '%s' "$g" | cut -c1-78)" ;;
            *) printf 'FAIL want %s, got: %s\n' "$want" "$g"; rc=1 ;;
        esac
    }
    check PASS "$(lemonade_verdict 200 '{"data":[{"id":"m"}]}' 401)"
    check PASS "$(lemonade_verdict 200 '{"models":[]}' 403)"
    check FAIL "$(lemonade_verdict 200 '{"data":[{"id":"m"}]}' 200)"      # answers without the key
    check FAIL "$(lemonade_verdict 200 '{"data":[{"id":"m"}]}' 000)"      # empty body / no answer
    check FAIL "$(lemonade_verdict 000 '' 000)"                           # no server at all
    check FAIL "$(lemonade_verdict 200 '' 401)"                           # 200 with no model list
    check FAIL "$(lemonade_verdict 500 'error' 401)"                      # not a 200
    # cycle 20: the blank-mode row (the shipped default) - answers without a key, and says so when it does not
    check PASS "$(lemonade_verdict_blank 200 '{"data":[{"id":"m"}]}')"
    check PASS "$(lemonade_verdict_blank 200 '{"models":[]}')"
    check FAIL "$(lemonade_verdict_blank 401 'error')"                    # blank mode that demands a key
    check FAIL "$(lemonade_verdict_blank 200 '')"                         # 200 with no model list
    check FAIL "$(lemonade_verdict_blank 000 '')"                         # nothing answered
    # engine #945: whichever body this mode has is the model list the rows below read
    check '{"data":[{"id":"m"}]}' "$(models_list '' '{"data":[{"id":"m"}]}')"   # blank mode: the keyless body
    check '{"data":[{"id":"k"}]}' "$(models_list '{"data":[{"id":"k"}]}' '{"data":[]}')"  # keyed mode
    check '' "$(models_list '' '')"                                         # nothing answered
    # engine #911: the NPU follow-up row. The board's shape is the second case: a long turn that
    # finished, then a follow-up with no content at all and a TDR in the kernel log.
    check PASS "$(followup_verdict '{"choices":[{"finish_reason":"length"}]}' '{"choices":[{"message":{"content":"1BIT OK"},"finish_reason":"length"}]}' 0 0)"
    check FAIL "$(followup_verdict '{"choices":[{"finish_reason":"length"}]}' '{"error":{"message":"dx: position out of range"}}' 0 0)"
    check FAIL "$(followup_verdict '{"choices":[{"finish_reason":"length"}]}' '{"choices":[{"message":{"content":""},"finish_reason":"length"}]}' 0 0)"
    check FAIL "$(followup_verdict '{"choices":[{"finish_reason":"length"}]}' '{"choices":[{"message":{"content":"1BIT OK"},"finish_reason":"length"}]}' 0 1)"
    check FAIL "$(followup_verdict '{"error":{"message":"no answer"}}' '{"choices":[{"message":{"content":"1BIT OK"},"finish_reason":"length"}]}' 0 0)"
    check FAIL "$(followup_verdict '{"choices":[{"finish_reason":"length"}]}' '{"choices":[{"message":{"content":"1BIT"}}]}' 0 0)"
    check PASS "$(followup_verdict '{"choices":[{"finish_reason":"length"}]}' '{"choices":[{"message":{"content":"1BIT OK"},"finish_reason":"length"}]}' '' '')"
    # the RUNPATH rule (2026-11-08 incident): $ORIGIN only, and RPATH is always a fail.
    check PASS "$(payload_home_layout_verdict 0 0 '')"
    check FAIL "$(payload_home_layout_verdict 1 0 'bin/1bit|/home/x/wt/issue-709-build/1bit|file')"
    check FAIL "$(payload_home_layout_verdict 1 0 'bin/1bit|/home/x/wt/build/onebit|dangling')"
    check PASS "$(payload_home_layout_verdict 0 1 'root/spot|/home/spot|dir')"
    _hl_st=$(mktemp -d)
    mkdir -p "$_hl_st/bin" "$_hl_st/opt"
    ln -s /home/nonexistent-xyz/wt/build/1bit "$_hl_st/bin/leak"   # the class: absolute, target absent
    ln -s ../opt/1bit/1bit "$_hl_st/bin/rel"                       # relative: not this class
    ln -s /home/nonexistent-xyz "$_hl_st/opt/home"                 # a home directory target: named, not failed
    check "bin/leak|/home/nonexistent-xyz/wt/build/1bit|dangling" "$(payload_home_layout_bad "$_hl_st" | grep '^bin/leak|')"
    rm -rf "$_hl_st"
    check PASS "$(xhci_capture_verdict 1)"
    check FAIL "$(xhci_capture_verdict 0)"
    check FAIL "$(xhci_capture_verdict '')"
    check PASS "$(node_verdict 1 v24.22.3 11.19.1 /data/npm-global /data)"
    check SKIP "$(node_verdict 0 '' '' '' '')"                                   # os/mini: no Node.js
    _pg=$(mktemp -d)
    printf 'root:x:0:\ndisk:x:6:root\nkmem:x:15:root\nshadow:x:42:\naudio:x:29:root,spot\nspot:x:502:spot\n' > "$_pg/g"
    printf 'root:x:0:0::/root:/bin/sh\nspot:x:502:502::/home/spot:/bin/bash\n' > "$_pg/p"
    check PASS "$(privileged_groups_verdict "$_pg/g" "$_pg/p")"                     # the hardened group file
    sed 's/^disk:x:6:root$/disk:x:6:root,spot/' "$_pg/g" > "$_pg/g2"
    check PASS "$(efi_pstore_verdict 1 'none /sys/fs/pstore pstore rw,nosuid,nodev,noexec,relatime 0 0' efi_pstore)"
    check FAIL "$(efi_pstore_verdict 1 '' efi_pstore)"                                  # loaded, not mounted
    check FAIL "$(efi_pstore_verdict 1 'none /sys/fs/pstore pstore rw 0 0' '')"          # mounted, no backend (module not loaded)
    check FAIL "$(efi_pstore_verdict 1 'none /sys/fs/pstore pstore rw 0 0' ramoops)"     # another backend
    check SKIP "$(efi_pstore_verdict 0 '' '')"                                           # an EFI-less boot
    check PASS "$(lockup_reboot_verdict 10 1)"                                             # the image's setting
    check PASS "$(lockup_reboot_verdict -1 1)"                                             # reboot at once
    check FAIL "$(lockup_reboot_verdict 0 1)"                                              # halts until power-cycled
    check FAIL "$(lockup_reboot_verdict 10 0)"                                             # a hard lockup never panics
    check FAIL "$(lockup_reboot_verdict '' 1)"                                             # unreadable
    check FAIL "$(lockup_reboot_verdict 1x 1)"                                             # not a number
    # T29 fix (v2026.51 on the dev box): the listener on $PORT was a non-lemond proxy, the environ judged was
    # its, and hrx-recipe FAILed on a correct system. The lemond lookup is now by cmdline; LEMONADE_PROC points
    # the scanner at a FAKE /proc in the self-test, as a stubbed argv. The functions are defined further down,
    # after this block runs, so they are pulled out of THIS FILE here ($0 is the script being self-tested).
    grab_rc() { awk -v f="$1" 'index($0, f "()")==1{p=1} p{print; if($0=="}")exit}' "$0"; }
    eval "$(grab_rc lemond_scan_cmdlines; grab_rc lemond_proc; grab_rc lemond_pid; grab_rc lemond_key; grab_rc lemond_environ)"
    _lp_fd=$(mktemp -d); mkdir -p "$_lp_fd/4211" "$_lp_fd/4212" "$_lp_fd/4213"
    printf '/opt/1bit-package/bin/lemond\000/data/lemonade/cache\000/data/lemonade/config\000--port\00013300\000--host\0000.0.0.0\000' > "$_lp_fd/4211/cmdline"
    printf 'LEMONADE_HRX_HRX_BIN=/opt/1bit-package/1bit/lemonade-hrx\nLEMONADE_ONEBIT_BIN=/opt/1bit-package/1bit/1bit\nLEMONADE_API_KEY=k-two\n' > "$_lp_fd/4211/environ"
    printf '/usr/bin/python3\000-m\0001bit_webapp_proxy\000--listen\000127.0.0.1:13305\000\000' > "$_lp_fd/4212/cmdline"
    printf 'HOME=/root\n' > "$_lp_fd/4212/environ"                                          # the box: the proxy holds 13305
    printf '/opt/1bit-package/bin/lemond\000/data/lemonade/cache\000--port\00013305\000\000' > "$_lp_fd/4213/cmdline"
    printf 'LEMONADE_HRX_HRX_BIN=/elsewhere\nLEMONADE_API_KEY=k-one\n' > "$_lp_fd/4213/environ"
    check "4213" "$(PORT=13305 LEMONADE_PROC=$_lp_fd lemond_pid)"          # the --port 13305 lemond wins
    check '/elsewhere' "$(PORT=13305 LEMONADE_PROC=$_lp_fd lemond_environ | sed -n 's/^LEMONADE_HRX_HRX_BIN=//p')"
    check "4211" "$(PORT=13300 LEMONADE_PROC=$_lp_fd lemond_pid)"          # the stale-config case: lemond on 13300 found
    check '/opt/1bit-package/1bit/lemonade-hrx' "$(PORT=13300 LEMONADE_PROC=$_lp_fd lemond_environ | sed -n 's/^LEMONADE_HRX_HRX_BIN=//p')"
    check 'KEY:k-two' "$(KEY=$(PORT=13300 LEMONADE_PROC=$_lp_fd lemond_key); printf 'KEY:%s' "$KEY")"   # the key row's own lookup
    rm -rf "$_lp_fd"
    # hidepid: no cmdline readable, but something listens on $PORT - judged, unconfirmed (the pre-fix shape)
    _lp_fd=$(mktemp -d); mkdir -p "$_lp_fd/4999/fd" "$_lp_fd/net"
    printf '33F9 00000000:33F9 00000000:0000 0A 00000000:00000000 0F:00000000 0:0 0 0 77\n' > "$_lp_fd/net/tcp"
    ln -s 'socket:[77]' "$_lp_fd/4999/fd/3"
    check '4999' "$(PORT=13305 LEMONADE_PROC=$_lp_fd lemond_pid)"          # the listener's fd holder wins when cmdlines are dark
    rm -rf "$_lp_fd"
    # T23 caveat 1: a process that merely MENTIONS lemond in its arguments (or is a different program with lemond
    # in its name) is not the server - argv[0]'s basename is the identity, so nothing is judged as lemond here
    _lp_fd=$(mktemp -d); mkdir -p "$_lp_fd/4301" "$_lp_fd/4302" "$_lp_fd/4303"
    printf 'vim\000/tmp/notes-about-lemond.txt\000' > "$_lp_fd/4301/cmdline"
    printf 'LEMONADE_HRX_HRX_BIN=/wrong\n' > "$_lp_fd/4301/environ"
    printf '/usr/local/bin/lemond-helper\000--verbose\000' > "$_lp_fd/4302/cmdline"
    printf 'LEMONADE_HRX_HRX_BIN=/also-wrong\n' > "$_lp_fd/4302/environ"
    printf '/usr/bin/python3\000-m\0001bit_webapp_proxy\000--listen\000127.0.0.1:13305\000' > "$_lp_fd/4303/cmdline"
    printf 'LEMONADE_HRX_HRX_BIN=/proxy-env\n' > "$_lp_fd/4303/environ"
    check 'NONE' "$(_lp_v=$(PORT=13305 LEMONADE_PROC=$_lp_fd lemond_pid); printf '%s' "${_lp_v:-NONE}")"   # no lemond: vim/lemond-helper/proxy are not it
    check 'NONE' "$(_lp_v=$(PORT=13305 LEMONADE_PROC=$_lp_fd lemond_environ); printf '%s' "${_lp_v:-NONE}")"   # and none of their environments is judged
    check 'NONE' "$(_lp_v=$(KEY=$(PORT=13305 LEMONADE_PROC=$_lp_fd lemond_key); printf '%s' "$KEY"); printf '%s' "${_lp_v:-NONE}")"
    rm -rf "$_lp_fd"
    _lpok=$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 192.168.0.0/16 -p tcp -m tcp --dport 13305 -j ACCEPT' \
        '-A INPUT -s 172.16.0.0/12 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' \
        '-A INPUT -s 169.254.0.0/16 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT -p tcp -m tcp --dport 22 -j ACCEPT')
    check PASS "$(lemonade_port_verdict "$_lpok")"                                         # the image's rules
    _lpbase=$(printf '%s\n' '-P INPUT DROP' '-A INPUT -i lo -j ACCEPT' \
        '-A INPUT -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT' \
        '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT')
    check PASS "$(lemonade_port_verdict "$_lpbase")"                                       # the image baseline is not a blanket ACCEPT
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lpbase" '-A INPUT -j ACCEPT')")"  # a real blanket ACCEPT beside it
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -i lo -j ACCEPT' '-A INPUT -p tcp -m tcp --dport 13305 -j ACCEPT')")"  # lo alone does not make an any-source rule private
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 169.254.0.0/16 -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # link-local alone (a cabled laptop)
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 169.254.0.0/15 -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # wider than link-local
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # any source
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lpok" '-A INPUT -p tcp -m tcp --dport 13305 -j ACCEPT')")"           # + an old any-source rule
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 100.64.0.0/10 -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # not private
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT ACCEPT' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT')")"    # policy ACCEPT
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -p tcp -m tcp --dport 22 -j ACCEPT')")"  # no 13305 rule
    check FAIL "$(lemonade_port_verdict '-P INPUT DROP')"
# engine#3836 review: a chain the listing declares with -N and leaves empty is reached but decides nothing, so the
# answer is "no rule lets 13305 in", not "rules not given"; with the port rule inside it, it decides as usual.
check FAIL "$(lemonade_port_verdict '-P INPUT DROP
-N LEMON
-A INPUT -j LEMON')"
check PASS "$(lemonade_port_verdict '-P INPUT DROP
-N LEMON
-A LEMON -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT
-A INPUT -j LEMON')"
check FAIL "$(lemonade_port_verdict '-P INPUT DROP
-A INPUT -j GHOST')"  # a policy-only listing: nothing reaches 13305, not even a rule
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -p tcp -m tcp --dport 133050 -j ACCEPT' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # another port
    check SKIP "$(lemonade_port_verdict '')"                                               # unreadable
    # engine#3912: a reconstruction of the v2026.50 box's ruleset (the hardware run saved no iptables -S): Puppy's base
    # ICMP chain beside zz-onboard-ports' tcp/13305 rules. The icmp_packets accepts are ICMP only, not a blanket ACCEPT.
    # tests/release_check_firewall_test.sh generates the 13305 half from the shipped zz-onboard-ports instead.
    _lp3912=$(printf '%s\n' '-P INPUT DROP' '-P FORWARD DROP' '-P OUTPUT ACCEPT' '-N icmp_packets' \
        '-A INPUT -i lo -j ACCEPT' '-A INPUT -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT' \
        '-A INPUT -p icmp -j icmp_packets' \
        '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT -s 172.16.0.0/12 -p tcp -m tcp --dport 13305 -j ACCEPT' \
        '-A INPUT -s 192.168.0.0/16 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT -s 169.254.0.0/16 -p tcp -m tcp --dport 13305 -j ACCEPT' \
        '-A icmp_packets -p icmp -m icmp --icmp-type 0 -j ACCEPT' '-A icmp_packets -p icmp -m icmp --icmp-type 3 -j ACCEPT' \
        '-A icmp_packets -p icmp -m icmp --icmp-type 11 -j ACCEPT')
    check PASS "$(lemonade_port_verdict "$_lp3912")"                                       # an ICMP-only accept is not blanket
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p udp -m udp --dport 5353 -j ACCEPT' '-A INPUT -p 17 -j ACCEPT' '-A INPUT ! -p tcp -j ACCEPT')")"   # udp, numeric udp, not-tcp
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -j ACCEPT')")"                                # + a real blanket ACCEPT
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p tcp -m tcp --dport 13305 -j ACCEPT')")"    # + tcp/13305 from 0/0
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -s 0.0.0.0/0 -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # + tcp/13305 from an explicit 0.0.0.0/0
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p tcp -j ACCEPT')")"                         # + every tcp port
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT ! -p udp -j ACCEPT')")"                       # not-udp includes tcp
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p all -j ACCEPT')")"                         # -p all is no restriction
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p 6 -m tcp --dport 13305 -j ACCEPT')")"      # tcp by number, any source
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p ! udp -j ACCEPT')")"                       # old spelling of not-udp
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p ! tcp -j ACCEPT')")"                       # old spelling of not-tcp
    # engine#3913 review: comment text is not an option, and a negated port match is every other port
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p tcp -m comment --comment "allow -p udp only" -j ACCEPT')")"   # quoted comment naming -p udp
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p tcp -m comment --comment -p -j ACCEPT')")"   # unquoted one-word comment
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p tcp -m comment --comment "x\" -p udp \"y" -j ACCEPT')")"   # escaped quotes in the comment: every tcp port
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p tcp -m tcp --dport 13305 -m comment --comment "a\" -p udp \"b" -j ACCEPT')")"   # the same, tcp/13305 from anywhere
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p tcp -m tcp ! --dport 22 -j ACCEPT')")"      # every tcp port but 22
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p tcp -m multiport ! --dports 22,80 -j ACCEPT')")"   # every port but 22,80
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p tcp -m tcp --dport ! 22 -j ACCEPT')")"      # old spelling
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -p tcp -m multiport ! --dports 13305,22 -j ACCEPT')")"   # 13305 is among the excluded
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp ! --dport 22 -j ACCEPT')")"   # every port but 22, private source
    # chained: INPUT jumps to a user chain that accepts everything
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' "$_lp3912" '-N allow_all' '-A INPUT -j allow_all' '-A allow_all -j ACCEPT')")"
    # engine#3836: a rule carries 13305 without naming it in --dport 13305. Each of these reported PASS before.
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -p tcp -m multiport --dports 13305,1935 -j ACCEPT')")"   # multiport, any source
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -p tcp -m tcp --dport 13000:13400 -j ACCEPT')")"   # port range, any source
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 10.0.0.0/8 -p tcp -m multiport --dports 13305,1935 -j ACCEPT')")"   # a private port set passes
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13000:13400 -j ACCEPT')")"   # a private range passes
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 100.64.0.0/10 -p tcp -m multiport --dports 13305,1935 -j ACCEPT')")"   # a port set outside the private ranges
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s ! 10.0.0.0/8 -p tcp -m multiport --dports 13305,1935 -j ACCEPT')")"   # a negated source on a port set
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT -j ACCEPT')")"   # blanket ACCEPT
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT -s ! 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # negated -s
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT ! -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # negated -s, bash -S spelling
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT -p tcp -m multiport --dports 13000:13400 -j ACCEPT')")"   # range, any source
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 192.168.0.0/16 -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # a private source is not a finding
    # a sub-chain: INPUT jumps to LEMON, which accepts 13305 from anywhere
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT -j LEMON' '-A LEMON -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # sub-chain accept
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT -j LEMON' '-N LEMON' '-A LEMON -p tcp -m multiport --dports 13000:13400 -j ACCEPT')")"   # sub-chain range
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A INPUT -j LEMON' '-N LEMON' '-A LEMON -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # sub-chain, private
    # engine#3836 review: only the chains a packet arriving on 13305 can reach are judged. The stock image accepts
    # everything on OUTPUT (zz-onboard-ports:71 lifts the OUTPUT drop) and a FORWARD accept never sees a locally
    # delivered packet, so judging every rule convicted a correctly built box.
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -i lo -j ACCEPT' '-A INPUT -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A OUTPUT -p ALL -j ACCEPT')")"   # the stock image, OUTPUT accept and all
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT' '-A FORWARD -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # a FORWARD accept is not judged
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -j A' '-A A -j C')")"   # INPUT -> A -> C, C undefined
    check FAIL "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -g LEMON')")"   # -g to an undefined chain
    check PASS "$(lemonade_port_verdict "$(printf '%s\n' '-P INPUT DROP' '-A INPUT -j A' '-A A -s 10.0.0.0/8 -p tcp -m tcp --dport 13305 -j ACCEPT')")"   # the same jump with the chain given
    # engine#3830: the detector itself. With nmi_watchdog off nothing detects the lockup, so both settings above are
    # inert - the arm that would have reported PASS before this change.
    check 'FAIL kernel.nmi_watchdog = 0, not 1' "$(lockup_reboot_verdict 10 1 0)"        # the detector itself is off
    check 'FAIL kernel.nmi_watchdog = unreadable' "$(lockup_reboot_verdict 10 1 '')"      # unreadable watchdog
    check 'FAIL kernel.nmi_watchdog = 2, not 1'   "$(lockup_reboot_verdict 10 1 2)"       # not a flag
    check PASS "$(lockup_reboot_verdict 10 1 1)"                                          # both armed
    check PASS "$(lockup_reboot_verdict 10 1)"                                            # not checked: previous meaning kept
    _crt=$(mktemp -d); mkdir -p "$_crt/usr/bin" "$_crt/run/user/1000/podman" "$_crt/run/containerd"
    check PASS "$(container_runtime_verdict "$_crt")"                                       # none
    : > "$_crt/usr/bin/podman"; check FAIL "$(container_runtime_verdict "$_crt")"           # podman binary
    rm -f "$_crt/usr/bin/podman"; ln -s /nowhere "$_crt/usr/bin/runc"
    check FAIL "$(container_runtime_verdict "$_crt")"                                       # a dangling runc link counts
    rm -f "$_crt/usr/bin/runc"; : > "$_crt/run/user/1000/podman/podman.sock"
    check FAIL "$(container_runtime_verdict "$_crt")"                                       # a rootless podman socket
    rm -f "$_crt/run/user/1000/podman/podman.sock"; : > "$_crt/run/containerd/containerd.sock"
    check FAIL "$(container_runtime_verdict "$_crt")"                                       # containerd socket
    rm -f "$_crt/run/containerd/containerd.sock"; : > "$_crt/usr/bin/runcon"
    check PASS "$(container_runtime_verdict "$_crt")"                                       # runcon is not runc
    rm -rf "$_crt"
    check FAIL "$(privileged_groups_verdict "$_pg/g2" "$_pg/p")"                    # Puppy's base: spot in disk
    printf 'root:x:0:0::/root:/bin/sh\neve:x:600:15::/home/eve:/bin/sh\n' > "$_pg/p2"
    check FAIL "$(privileged_groups_verdict "$_pg/g" "$_pg/p2")"                    # kmem as a primary group
    check PASS "$(local_system_ids_verdict 800 899 800 899)"
    check FAIL "$(local_system_ids_verdict '' '' '' '')"                             # the base: unset (999 down)
    check FAIL "$(local_system_ids_verdict 101 999 101 999)"
    check FAIL "$(local_system_ids_verdict 800 899 '' '')"                           # groups not covered
    check PASS "$(local_system_accounts_verdict '')"
    check FAIL "$(local_system_accounts_verdict 'ghrunner=999 group:ghrunner=992')"
    check SKIP "$(local_system_accounts_verdict NOLAYERS)"
    check PASS "$(python_venv_verdict 1 0 'pip 25.1.1 from /tmp/v/lib/python3.14/site-packages/pip (python 3.14)')"
    check FAIL "$(python_venv_verdict 1 1 '')"                                     # the base as shipped: no ensurepip
    check FAIL "$(python_venv_verdict 1 0 '/tmp/v/bin/python: No module named pip')"
    check SKIP "$(python_venv_verdict 0 1 '')"
    _lrt=$(mktemp 2> /dev/null || echo /tmp/1bit-lrt.$$)
    printf 'qwen3-4b-q4_k_m ok /m/a.gguf loom\ninkling ok - -\n' > "$_lrt"
    check PASS "$(loom_routes_verdict "$_lrt")"
    printf 'qwen3-4b-q4_k_m ok - -\ninkling ok - -\n' > "$_lrt"
    check SKIP "$(loom_routes_verdict "$_lrt")"
    printf 'qwen38-27b missing:payload /m/q.gguf fallback:card is not usable\nqwen3-4b ok /m/a.gguf loom\n' > "$_lrt"   # rc1
    check FAIL "$(loom_routes_verdict "$_lrt")"
    printf 'qwen3-4b ok - -\nqwen3-8b missing:payload - -\n' > "$_lrt"           # a card missing, its model not downloaded
    check FAIL "$(loom_routes_verdict "$_lrt")"
    printf 'qwen3-4b ok /m/a.gguf rc0:planned llama-server\n' > "$_lrt"             # the card is there, the plan is not loom
    check FAIL "$(loom_routes_verdict "$_lrt")"
    : > "$_lrt"; check SKIP "$(loom_routes_verdict "$_lrt")"
    echo "-- noparser" > "$_lrt"; check FAIL "$(loom_routes_verdict "$_lrt")"
    echo "-- notable /opt/1bit-package/1bit/config/loom-routes.json" > "$_lrt"; check FAIL "$(loom_routes_verdict "$_lrt")"
    printf 'inkling ok /m/i.gguf missing-weights:parameter/experts.safetensors\n' > "$_lrt"   # planned, a companion missing
    check FAIL "$(loom_routes_verdict "$_lrt")"
    printf 'qwen3.5-4b ok /m/q.gguf loom+no-projector:parameter/mmproj-F16.gguf\n' > "$_lrt"   # text only: not a failure
    check PASS "$(loom_routes_verdict "$_lrt")"; rm -f "$_lrt"
    if command -v python3 > /dev/null 2>&1 && command -v truncate > /dev/null 2>&1; then   # the scan, on a fake tree
        _ft=$(mktemp -d 2> /dev/null || echo /tmp/1bit-lrs.$$); mkdir -p "$_ft/cards/CardA" "$_ft/hf/hub/x" "$_ft/bin"
        printf '{"routes":[{"id":"ra","card":"CardA","match":{"gguf_size":4096}},{"id":"rb","card":"CardB","match":{"gguf_size":8192}}]}' > "$_ft/r.json"
        echo '{}' > "$_ft/cards/CardA/model.json"; truncate -s 4096 "$_ft/hf/hub/x/a.gguf"; truncate -s 8192 "$_ft/hf/hub/x/b.gguf"
        printf '#!/bin/sh\ncase "$3" in *a.gguf) echo "1bit serve: loom route ra: x -> loom-serve card CardA (model m)" >&2; echo "1bit serve: --print-backend: --device loom is not a llama-server; run 1bit serve itself" >&2; exit 5 ;;\n*) echo "1bit serve: loom route rb has the size of $3, but its card is not usable (card path CardB is not a model.json inside the cards directory): serving on the llama.cpp route" >&2; echo "{}"; exit 0 ;; esac\n' > "$_ft/bin/1bit"; chmod 755 "$_ft/bin/1bit"
        loom_routes_scan "$_ft/r.json" "$_ft/cards" /x "$_ft/hf" "$_ft/bin/1bit" 1 "$_ft/out"
        check "ra ok $_ft/hf/hub/x/a.gguf loom" "$(sed -n 1p "$_ft/out")"
        check "rb missing:payload $_ft/hf/hub/x/b.gguf fallback:its card is not usable (card path CardB is not a model.json inside the cards directory)" "$(sed -n 2p "$_ft/out")"
        check FAIL "$(loom_routes_verdict "$_ft/out" | cut -c1-4)"
        loom_routes_scan "$_ft/r.json" "$_ft/cards" /x "$_ft/hf" "$_ft/bin/1bit" 0 "$_ft/out"   # no GPU: cards only
        check "ra ok - -" "$(sed -n 1p "$_ft/out")"
        mkdir -p "$_ft/cards/CardA/parameter"; ln -s "$_ft/nowhere.gguf" "$_ft/cards/CardA/parameter/mmproj.gguf"   # dangling
        loom_routes_scan "$_ft/r.json" "$_ft/cards" /x "$_ft/hf" "$_ft/bin/1bit" 1 "$_ft/out"
        check "ra ok $_ft/hf/hub/x/a.gguf loom+no-projector:parameter/mmproj.gguf" "$(sed -n 1p "$_ft/out")"   # text only
        check PASS "$(grep '^ra ' "$_ft/out" > "$_ft/ra"; loom_routes_verdict "$_ft/ra")"
        ln -s "$_ft/nowhere2.gguf" "$_ft/cards/CardA/parameter/drafter.gguf"                                         # a drafter missing
        loom_routes_scan "$_ft/r.json" "$_ft/cards" /x "$_ft/hf" "$_ft/bin/1bit" 1 "$_ft/out"
        check "ra ok $_ft/hf/hub/x/a.gguf missing-weights:parameter/drafter.gguf" "$(sed -n 1p "$_ft/out")"
        loom_routes_scan "$_ft/none.json" "$_ft/cards" "$_ft/bin/1bit" "$_ft/hf" "$_ft/bin/1bit" 1 "$_ft/out"   # loom-serve, no table
        check "-- notable" "$(cat "$_ft/out")"
        rm -rf "$_ft"
    fi
    check PASS "$(pyxrt_verdict 1 'ok npu_rt')"
    check FAIL "$(pyxrt_verdict 1 'ok xrt')"
    check FAIL "$(pyxrt_verdict 1 'fail ModuleNotFoundError: No module named pyxrt')"   # a module for another Python
    check SKIP "$(pyxrt_verdict 0 '')"
    _vk_ok='Available devices:
  Vulkan0: Radeon 8060S Graphics (RADV STRIX_HALO) (123904 MiB, 98941 MiB free)'
    check PASS "$(vulkan_verdict 1 "$_vk_ok" 'ok Vulkan, 1 token')"
    check PASS "$(chat_verdict '1BIT OK')"
    check PASS "$(chat_verdict '1bit ok.')"
    check FAIL "$(chat_verdict '')"
    check FAIL "$(chat_verdict '401')"
    check FAIL "$(chat_verdict '<think>I should say 1BIT OK</think>')"                  # thinking only, inline
    check PASS "$(chat_verdict '<think>\nthe user wants it\n</think>\n\n1BIT OK')"     # think block, then the answer
    check FAIL "$(chat_verdict 'Sure! I will now reply with 1BIT OK as asked')"          # mentions it mid-sentence
    check PASS "$(chat_verdict '"1BIT OK"')"                                             # quoted
    _cpj='{"data":[{"id":"Inkling-2-Mini-1bit","downloaded":true,"size":17.6,"labels":["chat","reasoning"]},{"id":"jina-reranker-v1-tiny-en-1bit","downloaded":true,"size":0.04,"labels":["reranking"]},{"id":"Qwen3-0.6B-NPU-1bit","downloaded":true,"size":0.7,"labels":["chat"]},{"id":"Qwen3-4B-Instruct-2507-1bit","downloaded":true,"size":2.5,"labels":["chat","tool-calling"],"recipe":"onebit"},{"id":"LFM2-1.2B-1bit","downloaded":false,"size":0.73,"labels":["chat"]},{"id":"Tiny-Test-Model-GGUF","downloaded":true,"size":0.18,"labels":["chat"],"recipe":"llamacpp"},{"id":"MiniCPM-V-4.6-1bit","downloaded":true,"size":0.53,"labels":["chat","tool-calling"],"recipe":"onebit"},{"id":"Qwen3-4B-Instruct-2507-GGUF","downloaded":true,"size":2.4,"labels":["chat"],"recipe":"llamacpp"}]}'
    [ "$(printf '%s' "$_cpj" | chat_pick)" = "Qwen3-4B-Instruct-2507-1bit plain" ] && check PASS "PASS chat_pick: onebit plain text chat, downloaded, no reranker/NPU/test stub/vision" || check PASS "FAIL chat_pick picked '$(printf '%s' "$_cpj" | chat_pick)'"
    [ "$(printf '%s' '{"data":[{"id":"Inkling-2-Mini-1bit","downloaded":true,"size":17.6,"labels":["chat","reasoning"]}]}' | chat_pick)" = "Inkling-2-Mini-1bit reasoning" ] && check PASS "PASS chat_pick: a reasoning model when that is all" || check PASS "FAIL chat_pick: reasoning-only case"
    vulkan_gguf_ok /x/Qwen3-1.7B-Q4_K_M.gguf && check PASS "PASS vulkan_gguf_ok: a model GGUF" || check PASS "FAIL vulkan_gguf_ok refused a model GGUF"
    vulkan_gguf_ok /x/dspark-Inkling-2-Mini-Q8_0_Old.gguf && check PASS "FAIL vulkan_gguf_ok took a drafter" || check PASS "PASS vulkan_gguf_ok: skips a dspark drafter"
    vulkan_gguf_ok /x/mmproj-F16.gguf && check PASS "FAIL vulkan_gguf_ok took a projector" || check PASS "PASS vulkan_gguf_ok: skips a projector"
    vulkan_gguf_ok /x/Qwen2.5-Coder-32B-Q8_0-00004-of-00004.gguf && check PASS "FAIL vulkan_gguf_ok took a later split shard" || check PASS "PASS vulkan_gguf_ok: skips a later split shard"
    vulkan_gguf_ok /x/Qwen2.5-Coder-32B-Q8_0-00001-of-00004.gguf && check PASS "PASS vulkan_gguf_ok: a split's first shard" || check PASS "FAIL vulkan_gguf_ok refused a split's first shard"
    check PASS "$(vulkan_verdict 1 "$_vk_ok" none)"
    check FAIL "$(vulkan_verdict 1 'Available devices:' none)"                     # rc1: the loader and no driver
    check FAIL "$(vulkan_verdict 1 'Available devices:' none 'libLLVM.so.21')"     # RADV present, unloadable
    check PASS "$(vulkan_verdict 1 "$_vk_ok" busy)"                                # the GPU ticket did not come round
    check PASS "$(vulkan_verdict 1 '  Vulkan0: llvmpipe (LLVM 21.1.8)
  Vulkan1: Radeon 8060S Graphics (RADV STRIX_HALO)' none)"                         # RADV is not first: matched by name
    check FAIL "$(vulkan_verdict 1 '  Vulkan0: llvmpipe (LLVM 21.1.8, 256 bits)' none)"   # a CPU Vulkan device
    check FAIL "$(vulkan_verdict 1 "$_vk_ok" 'fail the run used the CPU')"
    check SKIP "$(vulkan_verdict 0 '' none)"
    check SKIP "$(vulkan_verdict 2 'Available devices:' none)"                     # installed, no AMD node (the QEMU check)
    # root-password: the image's default is '*'; the old default's MD5 form, an empty field and an unreadable file FAIL
    check PASS "$(root_password_verdict '*')"
    check PASS "$(root_password_verdict '!')"
    check PASS "$(root_password_verdict '$y$j9T$abcdefghijkl$mnopqrstuvwxyz0123456789ABCDEFGHIJ')"
    check PASS "$(root_password_verdict '$6$saltsalt$0123456789')"
    check FAIL "$(root_password_verdict '$1$saltsalt$0123456789abcdefghij')"
    check FAIL "$(root_password_verdict '')"
    check FAIL "$(root_password_verdict UNREADABLE)"
    check FAIL "$(root_password_verdict 'abXYZ12345678')"
    # layers-root-password: every image layer with an etc/shadow
    check PASS "$(layers_root_verdict 2 '')"
    check FAIL "$(layers_root_verdict 2 'pup_b')"
    check FAIL "$(layers_root_verdict 2 'pup_b pup_ro2')"
    check SKIP "$(layers_root_verdict 0 '')"
    check FAIL "$(privileged_groups_verdict "$_pg/missing" "$_pg/p")"
    rm -rf "$_pg"
    check FAIL "$(node_verdict 1 '' '' '' '')"                                   # 1bit OS without Node.js
    check FAIL "$(node_verdict 1 v24.22.3 '' /data/npm-global /data)"            # node but no npm
    check FAIL "$(node_verdict 1 v24.22.3 11.19.1 /usr/local /)"                 # npm's default prefix: RAM on a stick
    check FAIL "$(node_verdict 1 v24.22.3 11.19.1 /data/npm-global /)"           # /data is only a directory on the root
    check PASS "$(hold_verdict 1 200 '{"active":false}' 0 ok)"
    check FAIL "$(hold_verdict 1 404 '' 0 '')"                                  # the v2026.48 Lemonade
    check FAIL "$(hold_verdict 1 000 '' 0 '')"
    check SKIP "$(hold_verdict 1 200 '{"active":true,"hold_id":"hold-3","reason":"build"}' 0 '')"
    check PASS "$(hold_verdict 1 200 '{"active":false}' 2 '')"                  # a loaded model is not taken away
    check FAIL "$(hold_verdict 1 200 '{"active":false}' 0 'fail release answered 500')"
    # chat-loom (engine#3350 rc1): the answer alone never passes - the fallback answers 391 too
    check PASS "$(loom_verdict 1 listed '{"content":"391"}' '1bit serve: loom route inkling-2-mini-ud-q4_k_xl: Inkling-2-Mini-1bit -> loom-serve card Inkling-2-Mini-NVFP4-MXFP8-loom (model x; gate y)' 1)"
    check FAIL "$(loom_verdict 1 listed '{"content":"391"}' '1bit serve: loom route inkling-2-mini-ud-q4_k_xl matches /m.gguf, but its card is not usable (no model.json): serving on the llama.cpp route (docs/loom-route.md)' 1)"                       # fell back, right answer
    check FAIL "$(loom_verdict 1 listed '{"content":"391"}' '' 0)"                           # no route line at all
    check FAIL "$(loom_verdict 1 listed '{"content":"391"}' '1bit serve: loom route inkling-2-mini-ud-q4_k_xl: Inkling-2-Mini-1bit -> loom-serve card Inkling-2-Mini-NVFP4-MXFP8-loom (model x; gate y)' 0)"                       # routed, no loom-serve ran
    check FAIL "$(loom_verdict 1 listed '{"content":"392"}' '1bit serve: loom route inkling-2-mini-ud-q4_k_xl: Inkling-2-Mini-1bit -> loom-serve card Inkling-2-Mini-NVFP4-MXFP8-loom (model x; gate y)' 1)"                       # Loom, wrong answer
    check PASS "$(loom_verdict 1 listed '{"content":"391"}' '1bit serve: Inkling-2-Mini-1bit on loom (/opt/1bit-package/loom/loom-serve)' 1)"                       # the rc1 build's wording
    check SKIP "$(loom_verdict 0 listed '' '' 0)"
    check SKIP "$(loom_verdict 1 absent '' '' 0)"
    check FAIL "$(loom_verdict 1 'fetchfail:lemonade pull exited 1' '' '' 0)"
    # default-passwords: names only
    check PASS "$(default_passwords_verdict '')"
    check FAIL "$(default_passwords_verdict 'root')"
    check FAIL "$(default_passwords_verdict 'root spot')"
    check FAIL "$(default_passwords_verdict UNREADABLE)"
    check SKIP "$(account_merge_verdict MISSING)"
    check PASS "$(account_merge_verdict '2026-11-27T12:00:00Z ok: already agree')"
    check PASS "$(account_merge_verdict '2026-11-27T12:00:00Z ok: rewrote shadow')"
    check FAIL "$(account_merge_verdict '2026-11-27T12:00:00Z refused: account lemonade is 1001/1001 on this box but 990/990 in the image')"
    check FAIL "$(account_merge_verdict 'garbage')"
    # OS updater U7: the update rows
    check PASS "$(update_tools_verdict 1 1 0 18346c4850290d0e9b60c314c21cc72754582522fe3cb90002a5a13bea6382e0)"
    check FAIL "$(update_tools_verdict 1 0 0 18346c4850290d0e9b60c314c21cc72754582522fe3cb90002a5a13bea6382e0)"   # no --latest
    check FAIL "$(update_tools_verdict 1 1 1 18346c4850290d0e9b60c314c21cc72754582522fe3cb90002a5a13bea6382e0)"   # verifier broken
    check FAIL "$(update_tools_verdict 1 1 0 0db13630603b2e07795b2074f73a6890a68251d30e757da9cbbdc7394c8607b6)"   # the retired npu-v2 key
    check FAIL "$(update_tools_verdict 1 1 0 '')"                                                                 # no key baked
    check FAIL "$(update_tools_verdict 1 1 0 1111111111111111111111111111111111111111111111111111111111111111)"   # another key
    # the key file in both forms cut.sh / a key dir hold: 64 hex + newline (what the image bakes) and 32 raw bytes
    _rpk=$(mktemp); printf '47258f67b0b850cf6efe331957a6cdbac32a1212f04e290c95dfbaba69fb582b\n' > "$_rpk"
    check PASS "$(update_tools_verdict 1 1 0 "$(release_pub_key_sha "$_rpk")")"                                 # baked hex form
    python3 -I -c 'import sys; open(sys.argv[1], "wb").write(bytes.fromhex("47258f67b0b850cf6efe331957a6cdbac32a1212f04e290c95dfbaba69fb582b"))' "$_rpk"
    check PASS "$(update_tools_verdict 1 1 0 "$(release_pub_key_sha "$_rpk")")"                                 # raw 32 bytes
    printf 'not a key\n' > "$_rpk"
    check FAIL "$(update_tools_verdict 1 1 0 "$(release_pub_key_sha "$_rpk")")"                                 # neither form
    rm -f "$_rpk"
    check PASS "$(update_check_verdict "$(printf 'running:  v2026.50\nstable: v2026.50 (2026-12-07)\nup to date\n')")"
    check PASS "$(update_check_verdict "$(printf 'running:  v2026.49\nstable: v2026.50 (2026-12-07)\nan update is available: x\n')")"
    # engine#3448: a running release ahead of the channel is still a PASS (the check answered), and the note line after
    # "up to date" must not turn the row into "no answer" on the board.
    _uo=$(printf '%s\n' 'running:  v2026.49' 'stable: v2026.48 (2026-11-23)' "up to date: running v2026.49 is newer than the stable channel's newest v2026.48" 'note: the release list is not signed, so a host that hides a newer release is not detectable (engine#3448)')
    check PASS "$(update_check_verdict "$_uo")"
    check SKIP "$(update_check_verdict '1bit-update: could not reach GitHub (timeout): no update check now (running v2026.50)')"
    check SKIP "$(update_check_verdict '1bit-update: no answer from the stable channel: API rate limit exceeded (running v2026.50)')"
    check FAIL "$(update_check_verdict 'sh: 1bit-update: not found')"
    check FAIL "$(hold_verdict 1 200 '{"active":false}' 0 '')"
    check SKIP "$(hold_verdict 0 '' '' 0 '')"
    check PASS "$(shadow_verdict 1 1 0 '1bit-update: 0 release-owned path(s) shadowed')"
    check FAIL "$(shadow_verdict 1 1 1 '   shadowed /etc/init.d/05onboard-data (file; differs)')"   # the v2026.48 case
    check SKIP "$(shadow_verdict 1 0 0 '')"                                     # a live stick
    check SKIP "$(shadow_verdict 0 0 '' '')"                                    # os/mini
    check SKIP "$(shadow_verdict 1 1 2 '1bit-update: REFUSED: run as root')"   # could not look: not a silent PASS
    _g=$(shadow_verdict 1 1 1 '   shadowed /etc/init.d/05onboard-data (file; differs)')
    case "$_g" in *'copies of release files, which keep the OLD code over this release: /etc/init.d/05onboard-data - '*)
        check FAIL "$_g" ;; *) check 'FAIL naming /etc/init.d/05onboard-data' "$_g" ;; esac     # it names the path
    check PASS "$(payload_runpath_verdict 0)"
    check FAIL "$(payload_runpath_verdict 3 '/opt/1bit-package/1bit/1bit runs /home/x/wt/release-rc/work/build')"
    check FAIL "$(payload_runpath_verdict 1)"
    check FAIL "$(payload_runpath_verdict '')"
    # engine#1543's other half: the sets are linked BESIDE the engine, so moving the engine without the link
    # registers no device on a green boot
    check PASS "$(npu_link_verdict 0 '')"
    check PASS "$(npu_link_verdict 1 /data/npu/kernels)"
    check FAIL "$(npu_link_verdict 1 '')"
    check FAIL "$(npu_link_verdict 1 /home/builder/wt/npupkg-build/npu/kernels)"
    check FAIL "$(npu_link_verdict '')"

    # engine #1352: the payload's modes. c31/c32 shipped 134 writable files; a payload packed after #1361 has none.
    check PASS "$(identity_verdict aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb)"
    check FAIL "$(identity_verdict aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa 7ba2110811111111111111111111111111111111111111111111111111111111 bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb)"       # the c26-in-a-c32-image shape: engine claim vs shipped launcher
    check FAIL "$(identity_verdict aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc)"       # libhsa claim vs the runtime the image carries
    check FAIL "$(identity_verdict 89a6c386 bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb)"    # malformed claim is FAIL, not unknown
    check FAIL "$(identity_verdict aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa '' bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb)"          # nothing to check the claim against
    check PASS "$(identity_verdict aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa none '')"           # `none` and nothing on the loader path: consistent
    check FAIL "$(identity_verdict aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa none bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb)"        # `none` while the image loads a runtime: false statement
    # `check` matches by PREFIX, so a path helper is asserted by giving the expected path as <want>
    # 64 'a's generated POSIX-ly: `{1..60}` is a BASH brace expansion, and this file is #!/bin/sh - under dash it does not
    # expand, printf formats the literal, the claim arrives 5 characters long and this PASS case fails as "malformed". That is
    # what CI saw while a `bash release-check.sh --self-test` here passed: the self-test was run with a different shell than the
    # one ctest uses, so the run was not evidence about the artifact.
    a64=$(printf '%064s' '' | tr ' ' a)
    check PASS "$(identity_verdict "$a64" "$a64" not-stated '')"   # mini: no libhsa claim
    check FAIL "$(identity_verdict '' '' not-stated '')"                                                          # nothing checkable: still a FAIL
    check /opt/1bit-package/1bit/1bit "$(PAYLOAD_DIR= identity_launcher_path aaaa '')"      # v3: no git sha -> the payload launcher
    check /bin/1bit "$(MINI_LAUNCHER= identity_launcher_path aaaa bbbb)"                   # mini: both keys -> /bin/1bit
    check /x/1bit "$(MINI_LAUNCHER=/x/1bit identity_launcher_path aa bb)"                  # the seam is honoured
    check /y/1bit/1bit "$(PAYLOAD_DIR=/y identity_launcher_path aa '')"                    # PAYLOAD_DIR is honoured
    if [ -z "$(identity_launcher_path '' bbbb)" ]; then printf 'ok   no claim yields no path (the row SKIPs)\n'
    else printf 'FAIL no claim should yield no path\n'; rc=1; fi
    check FAIL "$(payload_name_verdict lemonade-onebit-rc-2026-11-05-c26 rc-2026-11-05-c26c)"       # c26 must NOT match c26c
    check FAIL "$(payload_name_verdict lemonade-onebit-rc-2026-11-05-c26b rc-2026-11-05-c26c)"      # nor c26b
    check FAIL "$(payload_name_verdict lemonade-onebit-rc-2026-11-08-c33x rc-2026-11-08-c33)"        # the token must END there, not continue
    check PASS "$(payload_name_verdict lemonade-onebit-rc-2026-11-08-c33.tar rc-2026-11-08-c33)"    # a non-alphanumeric after it is fine
    check PASS "$(payload_name_verdict lemonade-onebit-rc-2026-11-05-c26c rc-2026-11-05-c26c)"      # the real c26c pair still passes
    check PASS "$(payload_name_verdict lemonade-onebit-v2026.48 v2026.48)"                          # engine#3353: a release tag
    check FAIL "$(payload_name_verdict lemonade-onebit-v2026.47 v2026.48)"                          # the other release's payload
    check FAIL "$(payload_name_verdict lemonade-onebit-v2026.48 v2026.4)"                           # v2026.4 must not match v2026.48
    _pt_dir=$(mktemp -d); mkdir -p "$_pt_dir/1bit"
    printf '1bit engine v2026.48 for Linux x86_64 (Strix Halo / Ryzen AI): https://1bit.gg/\n' > "$_pt_dir/1bit/README.txt"
    printf 'payload=lemonade-onebit-v2026.48\n' > "$_pt_dir/id"
    check PASS "$(payload_name_from_image "$_pt_dir/id" "$_pt_dir")"                                # v2026.48's own README line
    rm -rf "${_pt_dir:?}"
    check PASS "$(payload_name_verdict lemonade-onebit-rc-2026-11-08-c33 rc-2026-11-08-c33)"        # the label CONTAINS the token
    check FAIL "$(payload_name_verdict lemonade-onebit-rc-2026-11-05-c26c rc-2026-11-08-c33)"        # the c26 incident: must red
    check SKIP "$(payload_name_verdict lemonade-onebit-rc-2026-11-08-c33 '')"                        # no README tag: not a pass by absence
    check FAIL "$(payload_name_verdict unknown rc-2026-11-08-c33)"                                   # PAYLOAD_NAME unset
    check FAIL "$(payload_name_verdict '' rc-2026-11-08-c33)"                                        # nothing stated
    check PASS "$(payload_identity_verdict 2026.47.0~1.52a2a6b3 2026.47.0~1.52a2a6b3)"
    check PASS "$(payload_identity_verdict 2026.47.0~1.52a2a6b3 2026.47.0~1752.52a2a6b3)"   # the clone-count case: must NOT red
    check FAIL "$(payload_identity_verdict 2026.47.0~1.52a2a6b3 2026.47.0~1.abcdef01)"      # a different sha IS a different pin
    check SKIP "$(payload_identity_verdict '' 2026.47.0~1.52a2a6b3)"
    check FAIL "$(payload_identity_verdict 2026.47.0~1.52a2a6b3 '')"
    check PASS "$(memlock_verdict unlimited lemond)"
    check FAIL "$(memlock_verdict 65536 lemond /etc/security/limits.d/99-amdnpu-memlock.conf)"   # a user's 99- winning over our 90-
    check FAIL "$(memlock_verdict 4294967296 1bit)"                                             # finite is not what the driver asks for
    check SKIP "$(memlock_verdict '' '')"                                                       # nothing running: say so, do not pass
    check FAIL "$(memlock_verdict '' lemond)"                                                   # running but unreadable: unknown is not a pass
    check FAIL "$(memlock_verdict 'lots' lemond)"                                               # nonsense is a fail, not a skip
    check PASS "$(payload_modes_verdict 0 0)"
    check FAIL "$(payload_modes_verdict 134 49)"        # c31/c32's real shape: 134 files AND 49 directories
    check FAIL "$(payload_modes_verdict 0 1)"           # the c33 first cut: no files, the payload ROOT writable
    check FAIL "$(payload_modes_verdict 1 0 '/opt/1bit-package/1bit/1bit')"
    check FAIL "$(payload_modes_verdict '' 0)"
    check FAIL "$(payload_modes_verdict 0 '')"
    check FAIL "$(payload_modes_verdict x 0)"
    # engine#2422 (the helper main kept from #2423): the row now FAILS on a payload that carries its own binaries
    # without an execute bit, and nothing above exercised the helper that decides it -- so the rule was asserted in
    # prose and untested where the tool tests itself. engine#2424 measured the shape: both binaries at 0644.
    ST=$(mktemp -d)
    mkdir -p "$ST/noexec/1bit" "$ST/noexec/bin" "$ST/exec/1bit" "$ST/exec/bin"
    for _f in "$ST/noexec/1bit/1bit" "$ST/noexec/bin/lemond" "$ST/exec/1bit/1bit" "$ST/exec/bin/lemond"; do : > "$_f"; done
    chmod 0644 "$ST/noexec/1bit/1bit" "$ST/noexec/bin/lemond"
    chmod 0755 "$ST/exec/1bit/1bit" "$ST/exec/bin/lemond"
    check ' 1bit/1bit bin/lemond' "$(payload_modes_noexec "$ST/noexec")"   # the measured 0644 shape: named, in payload order
    check '' "$(payload_modes_noexec "$ST/exec")"                        # an executable payload is not an offender
    check '' "$(payload_modes_noexec "$ST/absent")"                      # absence is deliberately NOT an offender (the helper's own note)
    rm -rf "$ST"
    # engine#1557: the payload's own identity - a claim that matches is a PASS, a stale one is a FAIL, and an image without
    # the field is a SKIP that says why rather than a pass by absence
    check PASS "$(payload_identity_verdict '2026.47.0~8.f44ff953' '2026.47.0~8.f44ff953')"
    check FAIL "$(payload_identity_verdict '2026.47.0~8.f44ff953' '2026.48.0~1.aaaaaaaa')"
    check SKIP "$(payload_identity_verdict '' '2026.47.0~8.f44ff953')"
    check FAIL "$(payload_identity_verdict '2026.47.0~8.f44ff953' '')"
    # engine #1474: the base layer's row - clean only when the count is 0 AND a keep-list was read
    check PASS "$(base_modes_verdict 0 11)"   # 11: the entry count in os/v3/puppy/base-modes-keep today
    check FAIL "$(base_modes_verdict 2166 10 'drwxrwxr-x usr/share')"   # c33's base layer, the shape this closes
    check FAIL "$(base_modes_verdict 1 10 'drwxrwxr-x usr')"
    check FAIL "$(base_modes_verdict '' 10)"                            # unreadable count
    check FAIL "$(base_modes_verdict 0 '')"                             # no keep-list to judge against
    check FAIL "$(base_modes_verdict 0 x)"                              # a non-numeric keep count
    # a ZERO keep count is not a verdict failure: the row SKIPs when the keep-list file is absent, and a present-but-empty
    # one is a repository error rather than a machine state, so it is covered at the call site (documented here so the
    # split is not mistaken for a gap)
    # c32: the HRX weight placement. The measured arms from #1339 are the first two; the failure shapes are a default
    # that already imported (2), an unreadable arm, and a zero.
    check PASS "$(hrx_placement_verdict 3225 5665)"        # 4B, docs/hrx.md (#304 vs the upload)
    check FAIL "$(hrx_placement_verdict 6055 6311)"        # 4B, a 1,282-word prompt: 1.04x - why the row asks a SHORT question
    check FAIL "$(hrx_placement_verdict 5665 3225)"        # the default uploads: the wrong way round
    check FAIL "$(hrx_placement_verdict 1000 1000)"        # no difference at all
    check FAIL "$(hrx_placement_verdict 0 3010)"           # a zero is not a measurement
    check FAIL "$(hrx_placement_verdict '' 3010)"          # unreadable default
    check FAIL "$(hrx_placement_verdict 3225 '')"          # unreadable upload
    check PASS "$(hrx_placement_verdict 1000 1150)"        # exactly the floor is enough
    check FAIL "$(hrx_placement_verdict 1000 1140)"        # just under it is not
    check FAIL "$(hrx_placement_verdict 3 4 15 2384)"      # 23 Nov: the wrapper weighed, not the server - never a PASS
    check PASS "$(hrx_placement_verdict 3225 5665 15 2384)"  # the docs pair over the 4B's 2,384 MiB file
    # hrxp_gtt reads the key's UNIT: 7.4 prints KiB, and dividing it as bytes made 3.2 GiB read "3 MiB" (23 Nov)
    _hp=$(mktemp -d); mkdir -p "$_hp/11/fdinfo" "$_hp/12/fdinfo"
    printf 'drm-driver:\tamdgpu\ndrm-total-gtt:\t3281620 KiB\n' > "$_hp/12/fdinfo/7"
    printf 'drm-driver:\tamdgpu\ndrm-total-gtt:\t2 MiB\n' > "$_hp/11/fdinfo/3"
    eval "$(sed -n '/^hrxp_gtt() {/,/^}/p' "$0")"   # defined with its row, after this self-test returns
    _hg=$(HRXP_PROC=$_hp hrxp_gtt 11 12); rm -rf "${_hp:?}"
    if [ "$_hg" = 3206 ]; then check PASS "PASS hrxp_gtt sums KiB and MiB lines to 3206 MiB"
    else check PASS "FAIL hrxp_gtt read $_hg MiB, want 3206 (the fdinfo unit is not read)"; fi
    # engine#3689: an arm `1bit serve` sent to loom-serve is not this row's measurement; a matched route whose card is not
    # usable stays on llama.cpp and is
    eval "$(sed -n '/^hrxp_loom_routed() {/,/^}/p' "$0")"
    _hl=$(mktemp)
    printf '1bit serve: loom route qwen3-4b-instruct-2507-q4_k_m: /m/Q.gguf sha256 ab -> loom-serve card /data/loom-cards/c/model.json (model m; gate g); the card sets these, not applied: --ctx-size\n' > "$_hl"
    if hrxp_loom_routed "$_hl"; then check PASS "PASS hrxp_loom_routed: a loom-serve route line is loom-routed"
    else check PASS "FAIL hrxp_loom_routed missed the loom-serve route line"; fi
    printf '1bit serve: loom route qwen3-4b-instruct-2507-q4_k_m has the size of /m/Q.gguf, but its card is not usable (card path c is not a model.json inside the cards directory): serving on the llama.cpp route (docs/loom-route.md)\n' > "$_hl"
    if hrxp_loom_routed "$_hl"; then check PASS "FAIL hrxp_loom_routed called an unusable-card fallback loom-routed"
    else check PASS "PASS hrxp_loom_routed: an unusable-card fallback stays on llama.cpp"; fi
    rm -f "$_hl"
    # engine#3353: hrxp_has_switch looks for the lib BESIDE THE LAUNCHER, and the shipped launcher is a symlink
    # (/usr/local/bin/1bit -> /opt/1bit-package/1bit/1bit), so the lib is under the payload the link points at. Taking
    # dirname of the link missed it, and the rc1 board run SKIPped hrx-placement "this build's libggml-hrx does not carry
    # GGML_HRX_MODEL_BUFFER_COPY" over an image whose lib carries it (grep -ac on rc1's payload: 1). Two arms: the
    # release image's layout must be FOUND, and a lib without the switch must still be ABSENT (the check stays a check).
    eval "$(sed -n '/^hrxp_has_switch() {/,/^}/p' "$0")"   # defined with its row, after this self-test returns
    _hsw=$(mktemp -d)
    mkdir -p "$_hsw/usr/local/bin" "$_hsw/opt/1bit-package/1bit/hrx/llama/bin"
    printf 'GGML_HRX_MODEL_BUFFER_COPY\n' > "$_hsw/opt/1bit-package/1bit/hrx/llama/bin/libggml-hrx.so.0.28.0"
    ln -s libggml-hrx.so.0.28.0 "$_hsw/opt/1bit-package/1bit/hrx/llama/bin/libggml-hrx.so"   # as shipped: the soname link the row looks for
    printf '#!/bin/sh\n' > "$_hsw/opt/1bit-package/1bit/1bit"; chmod +x "$_hsw/opt/1bit-package/1bit/1bit"
    ln -s ../../../opt/1bit-package/1bit/1bit "$_hsw/usr/local/bin/1bit"
    check found "$(hrxp_has_switch "$_hsw/usr/local/bin/1bit" && echo 'found it through the symlink launcher: /usr/local/bin/1bit -> the payload' || echo absent)"   # the release image's layout
    check found "$(hrxp_has_switch "$_hsw/opt/1bit-package/1bit/1bit" && echo 'found it beside the payload launcher' || echo absent)"                             # given the payload path
    rm -f "$_hsw/opt/1bit-package/1bit/hrx/llama/bin/libggml-hrx.so" "$_hsw/opt/1bit-package/1bit/hrx/llama/bin/libggml-hrx.so.0.28.0"
    check absent "$(hrxp_has_switch "$_hsw/usr/local/bin/1bit" && echo found || echo 'absent: a lib without the switch is not claimed')"                          # the check stays a check
    rm -rf "$_hsw"
    # c30 (owner decision 2026-11-05): the NPU's power state. The c29 take's shape is the second case - the array was
    # allowed to suspend between requests, and the prompt turn that followed it came back `code 614`.
    check PASS "$(npu_power_verdict on active)"
    check FAIL "$(npu_power_verdict auto suspended)"                     # the c29 take's state
    check FAIL "$(npu_power_verdict auto active)"                        # suspended as soon as the work stops
    check FAIL "$(npu_power_verdict on suspended)"                       # held awake but not running
    check FAIL "$(npu_power_verdict on '')"                              # status unreadable
    check SKIP "$(npu_power_verdict '' 'active')"                        # not an NPU boot
    check SKIP "$(npu_power_verdict '' '')"
    # engine #911 / c21 board: the streaming row. The board's own failure is the second case - the status was
    # 200, the body carried the error and the stream still closed with [DONE], so only the body can tell.
    check PASS "$(stream_verdict 'data: {"choices":[{"delta":{"content":"1BIT"}}]}
data: {"choices":[{"delta":{"content":" OK"}}]}
data: [DONE]' 0 0)"
    check FAIL "$(stream_verdict 'data: {"error":{"message":"npu runtime: invalid call (code 614): state 8, run 0 of 28"}}
data: [DONE]' 0 0)"
    check FAIL "$(stream_verdict 'data: {"choices":[{"delta":{"content":"1BI"}}]}
data: [DONE]' 0 1)"
    check FAIL "$(stream_verdict 'data: {"choices":[{"delta":{"content":"1BI"}}]}' 0 0)"      # no [DONE]
    check FAIL "$(stream_verdict 'data: [DONE]' 0 0)"                                              # no text at all
    check FAIL "$(stream_verdict '' 0 0)"
    check PASS "$(stream_verdict 'data: {"choices":[{"delta":{"reasoning_content":"thinking"}}]}
data: [DONE]' 0 0)"
    check PASS "$(stream_verdict 'data: {"choices":[{"delta":{"content":"1BIT OK"}}]}
data: [DONE]' '' '')"
    # engine #1024 / c23 board: the busy row. The board's shape is the second case - the refusal is an `error`
    # frame inside a 200, so a row that looks at a status stays green on it.
    check PASS "$(queue_verdict 'data: {"choices":[{"delta":{"content":"long"}}]}
data: [DONE]' 'data: {"choices":[{"delta":{"content":""}}]}
data: {"choices":[{"delta":{"content":"1BIT OK"}}]}
data: [DONE]' 0 0)"
    check FAIL "$(queue_verdict 'data: [DONE]' 'data: {"error":{"message":"the NPU is busy with another request"}}
data: [DONE]' 0 0)"
    check FAIL "$(queue_verdict 'data: [DONE]' 'data: {"choices":[{"delta":{"content":""}}]}
data: [DONE]' 0 0)"                                                                                   # queued, then nothing
    check FAIL "$(queue_verdict 'data: [DONE]' 'data: {"choices":[{"delta":{"content":"OK"}}]}' 0 0)"   # no [DONE]
    check FAIL "$(queue_verdict 'data: [DONE]' '' 0 0)"                                                  # no body at all
    check FAIL "$(queue_verdict 'data: [DONE]' 'data: {"choices":[{"delta":{"content":"OK"}}]}
data: [DONE]' 0 1)"                                                                                    # a TDR while queueing
    check PASS "$(queue_verdict 'data: [DONE]' 'data: {"choices":[{"delta":{"reasoning_content":"OK"}}]}
data: [DONE]' '' '')"                                                                                  # dmesg unreadable
    # engine #1024, the non-streamed arm: it cannot be told it is queueing, so a 503 + Retry-After at its own bound is
    # the pass, and being *answered* while the device is busy is the failure (that would mean the bound did not apply).
    check PASS "$(plain_queue_verdict 'data: [DONE]' 503 '{"error":{"message":"the NPU is busy with another request","type":"device_busy"}}' 1 0 0)"
    check FAIL "$(plain_queue_verdict 'data: [DONE]' 200 '{"choices":[{"message":{"content":"OK"}}]}' '' 0 0)"
    check FAIL "$(plain_queue_verdict 'data: [DONE]' 503 '{"error":{"message":"the NPU is busy with another request","type":"device_busy"}}' '' 0 0)"   # no Retry-After
    check FAIL "$(plain_queue_verdict 'data: [DONE]' 503 '{"error":{"message":"model failed to load"}}' 1 0 0)"                                        # no device_busy
    check FAIL "$(plain_queue_verdict 'data: [DONE]' 000 '' '' 0 0)"                                                                                   # nothing answered
    check FAIL "$(plain_queue_verdict 'data: {"choices":[{"delta":{"content":"long"}}]}' 503 '{"type":"device_busy"}' 1 0 0)"                           # long chat cut
    check FAIL "$(plain_queue_verdict 'data: [DONE]' 503 '{"type":"device_busy"}' 1 0 1)"                                                               # a TDR
    check PASS "$(plain_queue_verdict 'data: [DONE]' 503 '{"type":"device_busy"}' 1 '' '')"                                                             # dmesg unreadable
    # engine#3318: a route serving several requests at once answers the non-streamed chat alongside the long one
    check PASS "$(plain_queue_verdict 'data: [DONE]' 200 '{"choices":[{"message":{"content":"1BIT OK"}}]}' '' 0 0 1)"
    check PASS "$(plain_queue_verdict 'data: [DONE]' 200 '{"choices":[{"message":{"content":"1BIT OK"}}]}' '' '' '' 1)"                                # dmesg unreadable
    check FAIL "$(plain_queue_verdict 'data: [DONE]' 200 '{"choices":[{"message":{"content":"1BIT OK"}}]}' '' 0 0 0)"                                  # after the long one ended
    case "$(plain_queue_verdict 'data: [DONE]' 200 '{"choices":[{"message":{"content":"1BIT OK"}}]}' '' 0 0 0 'short chat back at 41 s, long chat ended at 38 s')" in
        *'(short chat back at 41 s, long chat ended at 38 s)') printf 'ok   plain_queue_verdict puts the measured timings in its FAIL text\n' ;;
        *) printf 'FAIL plain_queue_verdict dropped the timings from its FAIL text\n'; rc=1 ;;
    esac
    check FAIL "$(plain_queue_verdict 'data: [DONE]' 200 '{"choices":[{"message":{"content":"OK"}}]}' '' 0 0 1)"                                       # wrong answer
    check FAIL "$(plain_queue_verdict 'data: [DONE]' 200 '{"choices":[{"message":{"content":"1BIT OK"}}]}' '' 0 1 1)"                                  # a TDR
    check FAIL "$(plain_queue_verdict 'data: {"choices":[{"delta":{"content":"long"}}]}' 200 '{"choices":[{"message":{"content":"1BIT OK"}}]}' '' 0 0 1)"   # long chat cut
    # engine#3318: N concurrent chats, each must answer its own question
    CT=$(mktemp -d)
    _cset() {  # <i> <want> <sse body>
        printf '%s' "$2" > "$CT/u$1.want"; printf '%s\n' "$3" > "$CT/u$1.sse"
    }
    _cset 0 42 'data: {"choices":[{"delta":{"content":"4"}}]}
data: {"choices":[{"delta":{"content":"2"}}]}
data: [DONE]'
    _cset 1 Paris 'data: {"choices":[{"delta":{"content":"Paris"}}]}
data: [DONE]'
    check PASS "$(concurrent_verdict "$CT" 2 0 0)"                                                       # answers split over chunks
    check PASS "$(concurrent_verdict "$CT" 2 '' '')"                                                     # dmesg unreadable
    check FAIL "$(concurrent_verdict "$CT" 2 0 1)"                                                       # a TDR
    check FAIL "$(concurrent_verdict "$CT" 3 0 0)"                                                       # a chat with no body
    _cset 1 Paris 'data: {"choices":[{"delta":{"content":"42"}}]}
data: [DONE]'
    check FAIL "$(concurrent_verdict "$CT" 2 0 0)"                                                       # another user's answer
    _cset 1 Paris 'data: {"choices":[{"delta":{"content":"Paris"}}]}'
    check FAIL "$(concurrent_verdict "$CT" 2 0 0)"                                                       # cut: no [DONE]
    _cset 1 Paris 'data: {"error":{"message":"the NPU is busy with another request"}}
data: [DONE]'
    check FAIL "$(concurrent_verdict "$CT" 2 0 0)"                                                       # refused
    # whole word (review of #3381): a substring of a longer word is not the answer, punctuation around it is fine
    _cset 1 Au 'data: {"choices":[{"delta":{"content":"August"}}]}
data: [DONE]'
    check FAIL "$(concurrent_verdict "$CT" 2 0 0)"                                                       # "Au" inside "August"
    _cset 1 42 'data: {"choices":[{"delta":{"content":"142"}}]}
data: [DONE]'
    check FAIL "$(concurrent_verdict "$CT" 2 0 0)"                                                       # "42" inside "142"
    _cset 1 Paris 'data: {"choices":[{"delta":{"content":"**Paris**."}}]}
data: [DONE]'
    check PASS "$(concurrent_verdict "$CT" 2 0 0)"                                                       # markdown + punctuation
    rm -rf "$CT"
    # the history that goes back into the request has to survive a JSON string
    jt=$(json_text 'a "quoted" \\ line
next')
    if printf '{"x":"%s"}' "$jt" | grep -q '\\"quoted\\"'; then printf 'ok   json_text escapes quotes and drops the newline\n'
    else printf 'FAIL json_text left the text unsafe for JSON: %s\n' "$jt"; rc=1; fi
    # engine #574: the sealed set's manifest, on sets built here (a manifest whose file list and
    # the set's files are not the same set of files is exactly what the packaging and this check
    # have to refuse)
    ST=$(mktemp -d)
    mkdir -p "$ST/set/layer1_1"
    printf 'ciphertext' > "$ST/set/layer1_1/layer1.elf"
    hs=$(sha256sum "$ST/set/layer1_1/layer1.elf" | cut -c1-64)
    printf '{\n  "format": 1,\n  "set": "set",\n  "files": [\n    {"path": "layer1_1/layer1.elf", "size": 10, "sha256": "%s"}\n  ]\n}\n' \
        "$hs" > "$ST/set/manifest.json"
    printf 'abababab\n' > "$ST/set/manifest.sig"
    st() {  # <want> <label> <set dir>
        _got=FAIL; seal_manifest_problems "$3" >/dev/null 2>&1 && _got=PASS
        if [ "$_got" = "$1" ]; then printf 'ok   %s -> %s\n' "$2" "$_got"
        else printf 'FAIL want %s, got %s: %s\n' "$1" "$_got" "$2"; rc=1; fi
    }
    st PASS "a sealed set whose manifest lists exactly its files" "$ST/set"
    printf 'more' > "$ST/set/layer1_1/extra.elf"
    st FAIL "a file the manifest does not list" "$ST/set"
    rm -f "$ST/set/layer1_1/extra.elf" "$ST/set/manifest.sig"
    st FAIL "a manifest with no signature" "$ST/set"
    printf 'abababab\n' > "$ST/set/manifest.sig"; printf 'tampered' > "$ST/set/layer1_1/layer1.elf"
    st FAIL "a ciphertext byte that changed after it was hashed" "$ST/set"
    rm -f "$ST/set/manifest.json"
    st FAIL "a sealed set with no manifest at all" "$ST/set"
    rm -rf "$ST"
    # engine#3287: the sets are found beside the engine (os/v3 payload) before the data partition
    NT=$(mktemp -d); mkdir -p "$NT/eng/npu/kernels/1024x3072x16x8/38bf" "$NT/data/npu/kernels"
    printf 'npumanifest 2\nset 1024x3072x16x8\n' > "$NT/eng/npu/kernels/1024x3072x16x8/manifest"
    _r=$(ENGINE_DIR="$NT/eng" NPU_SETS_DIR="$NT/data/npu/kernels" npu_sets_root)
    if [ "$_r" = "$NT/eng/npu/kernels" ]; then printf 'ok   a signed-manifest set inside the payload is the set root\n'
    else printf 'FAIL want the payload set root, got %s\n' "$_r"; rc=1; fi
    _n=$(npu_set_dirs "$NT/eng/npu/kernels" | grep -c . || true)
    if [ "$_n" = 1 ]; then printf 'ok   a set with a signed manifest and no layout.json is one set\n'
    else printf 'FAIL want 1 set, got %s\n' "$_n"; rc=1; fi
    rm -rf "$NT/eng/npu"
    _r=$(ENGINE_DIR="$NT/eng" NPU_SETS_DIR="$NT/data/npu/kernels" npu_sets_root)
    if [ "$_r" = "$NT/data/npu/kernels" ]; then printf 'ok   no sets in the payload falls back to the data partition\n'
    else printf 'FAIL want the data partition, got %s\n' "$_r"; rc=1; fi
    rm -rf "$NT"
    # rc2: the Q4_K (dx4k6) sets, the 4B's beside its Q4NX twin, the 1.7B's alone (no 1.7B Q4NX set was signed)
    QT=$(mktemp -d)
    for _s in 2048x6144x16x8 2560x9728x32x8; do
        mkdir -p "$QT/$_s" "$QT/$_s-dx4k6"
        printf 'npumanifest 2\nset x\n' > "$QT/$_s-dx4k6/manifest"; head -c 64 /dev/zero > "$QT/$_s-dx4k6/manifest.sig"
    done
    check PASS "$(npu_dx4k6_verdict "$QT")"
    rm -f "$QT/2560x9728x32x8-dx4k6/manifest.sig"
    check FAIL "$(npu_dx4k6_verdict "$QT")"
    head -c 64 /dev/zero > "$QT/2560x9728x32x8-dx4k6/manifest.sig"; rm -rf "$QT/2048x6144x16x8"
    check PASS "$(npu_dx4k6_verdict "$QT")"     # rc2's layout: no 1.7B Q4NX set (never shipped, #3400) - the 1.7B Q4_K set stands alone
    rm -rf "$QT/2560x9728x32x8"
    check FAIL "$(npu_dx4k6_verdict "$QT")"     # the 4B Q4_K set without its Q4NX twin
    mkdir -p "$QT/2560x9728x32x8"
    rm -rf "$QT/2048x6144x16x8-dx4k6"; mkdir -p "$QT/2048x6144x16x8"
    check FAIL "$(npu_dx4k6_verdict "$QT")"
    rm -rf "$QT"
    # docs/laya-first.md §7: the laya-auto row. The second case is the one a status-only row misses - the
    # request answered 200 on default_model, which looks like a healthy route until you read the decision.
    LV='{"x_lemonade_route":{"route_to":"Qwen3-Coder-30B-A3B-Instruct-1bit","matched_rule":"laya-code","default_used":false,"trace":[{"condition":"classifier:laya","label":"code","score":0.46}]}}'
    check PASS "$(laya_verdict "$LV" code Qwen3-Coder-30B-A3B-Instruct-1bit)"
    check PASS "$(laya_verdict "$LV" '' '')"
    check FAIL "$(laya_verdict '{"x_lemonade_route":{"route_to":"Qwen3-0.6B-1bit","matched_rule":"laya-code","default_used":true,"trace":[{"condition":"classifier:laya","score":0.46}]}}' code Qwen3-0.6B-1bit)"   # fell open
    check FAIL "$(laya_verdict '{"x_lemonade_route":{"route_to":"Qwen3-0.6B-1bit","matched_rule":"long-input","default_used":false,"trace":[]}}' code Qwen3-0.6B-1bit)"   # a deterministic rule decided
    check FAIL "$(laya_verdict "$LV" prose '')"                                        # the wrong class's rule matched
    check FAIL "$(laya_verdict "$LV" code Qwen3-0.6B-1bit)"                            # the wrong model
    check FAIL "$(laya_verdict '{"x_lemonade_route":{"route_to":"m","matched_rule":"laya-code","default_used":false,"trace":[]}}' code m)"   # no Laya score
    check 'FAIL no model is named for class not-a-class' "$(laya_verdict "$LV" not-a-class '')"   # an unmapped class must not skip the checks
    check FAIL "$(laya_verdict '' code m)"                                             # nothing answered
    # the row's class -> model mapping mirrors config/laya-first.json; assert it here so a table change is
    # a red self-test rather than a row that checks agreement with a mapping nobody updated
    map_check() {  # <class> <want model>
        _got=$(laya_class_model "$1")
        if [ "$_got" = "$2" ]; then printf 'ok   %s -> %s\n' "$1" "$_got"
        else printf 'FAIL %s -> %s (want %s)\n' "$1" "$_got" "$2"; rc=1; fi
    }
    map_check short Qwen3-0.6B-1bit
    map_check prose ZAYA1-8B-1bit
    map_check code Qwen3-Coder-30B-A3B-Instruct-1bit
    map_check long_doc Qwen3.8-27B-1bit
    map_check not-a-class ''
    # a body with the answer text in front of the decision still decides on the decision
    check PASS "$(laya_verdict '{"choices":[{"message":{"content":"Here you go"}}],"x_lemonade_route":{"route_to":"m","matched_rule":"laya-prose","default_used":false,"trace":[{"condition":"classifier:laya","score":0.77}]}}' prose m)"

    # engine#3437: the NPU's idle eviction. The first case is the 23 Nov box's own shape - the person's user entry
    # only, nothing for either catalogue NPU model - and the case after it is what the boot step's helper leaves on the
    # same catalogue. The rest pin the parts of eviction_engine.cpp a naive row would miss: a string "true" is not a
    # JSON boolean (the engine ignores it), an old bare key is the canonical entry before Lemonade migrates it, and a
    # GPU onebit model or the Windows-only ryzenai-llm NPU entry must not be demanded.
    IE=$(mktemp -d)
    printf '%s\n' '{"Qwen3-0.6B-NPU-1bit": {"checkpoint": "FastFlowLM/Qwen3-0.6B-NPU2", "recipe": "onebit"}, "Qwen3-4B-NPU-1bit": {"checkpoint": "FastFlowLM/Qwen3-4B-NPU2", "recipe": "onebit"}, "Qwen3-4B-Instruct-2507-1bit": {"checkpoint": "unsloth/Qwen3-4B-Instruct-2507-GGUF:x.gguf", "recipe": "onebit"}, "Llama-3.1-8B-NPU": {"checkpoint": "amd/Llama-3.1-8B-onnx-ryzenai-npu", "recipe": "ryzenai-llm"}}' > "$IE/cat.json"
    _ie_both='{"builtin.Qwen3-0.6B-NPU-1bit": {"auto_evict": true, "evict_idle_timeout": 600}, "builtin.Qwen3-4B-NPU-1bit": {"auto_evict": true, "evict_idle_timeout": 600}}'
    printf '%s\n' "$_ie_both" > "$IE/ok.json"
    printf '%s\n' '{"user.Qwen3.8-27B-ThinkingCoder": {"ctx_size": 0}}' > "$IE/pre.json"
    _ieg=$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/pre.json")
    check FAIL "$_ieg"
    case "$_ieg" in *Qwen3-0.6B-NPU-1bit*Qwen3-4B-NPU-1bit*)
        printf 'ok   the pre-fix config names both NPU models it leaves unevictable\n' ;;
    *) printf 'FAIL the pre-fix FAIL did not name both NPU models: %s\n' "$_ieg"; rc=1 ;; esac
    check PASS "$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/ok.json")"
    printf '%s\n' '{"builtin.Qwen3-0.6B-NPU-1bit": {"auto_evict": true, "evict_idle_timeout": 1200}, "builtin.Qwen3-4B-NPU-1bit": {"auto_evict": true, "evict_idle_timeout": 600}}' > "$IE/person.json"
    _ieg=$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/person.json")
    check PASS "$_ieg"
    case "$_ieg" in *'1200 s'*)
        printf 'ok   the row reports the timeout a value a person set will use\n' ;;
    *) printf 'FAIL the row hid the person-set 1200 s: %s\n' "$_ieg"; rc=1 ;; esac
    printf '%s\n' '{"builtin.Qwen3-0.6B-NPU-1bit": {"auto_evict": false}, "builtin.Qwen3-4B-NPU-1bit": {"auto_evict": true}}' > "$IE/off.json"
    check FAIL "$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/off.json")"
    printf '%s\n' '{"builtin.Qwen3-0.6B-NPU-1bit": {"auto_evict": "true"}, "builtin.Qwen3-4B-NPU-1bit": {"auto_evict": true}}' > "$IE/str.json"
    check FAIL "$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/str.json")"      # the engine's is_boolean() gate
    printf '%s\n' '{"builtin.Qwen3-0.6B-NPU-1bit": "auto_evict", "builtin.Qwen3-4B-NPU-1bit": {"auto_evict": true}}' > "$IE/obj.json"
    check FAIL "$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/obj.json")"
    printf '%s\n' '{"Qwen3-0.6B-NPU-1bit": {"auto_evict": true, "evict_idle_timeout": 600}, "builtin.Qwen3-4B-NPU-1bit": {"auto_evict": true}}' > "$IE/bare.json"
    check PASS "$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/bare.json")"    # an un-migrated bare key, and the 300 s default
    check FAIL "$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/none.json")"
    printf '%s\n' 'not json' > "$IE/bad.json"
    check FAIL "$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/bad.json")"
    printf '%s\n' '[]' > "$IE/arr.json"
    check FAIL "$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/arr.json")"
    check SKIP "$(npu_idle_evict_verdict "$IE/none.json" '' "$IE/ok.json")"
    printf '%s\n' '{"Qwen3-4B-Instruct-2507-1bit": {"checkpoint": "unsloth/x.gguf", "recipe": "onebit"}}' > "$IE/gpu.json"
    check SKIP "$(npu_idle_evict_verdict "$IE/gpu.json" '' "$IE/ok.json")"
    # the boot step's other half: a user model with onebit_backend npu in user_models.json
    printf '%s\n' '{"Big-1bit": {"recipe": "onebit", "recipe_options": {"onebit_backend": "npu"}}, "Coder": {"recipe": "llamacpp"}}' > "$IE/user.json"
    printf '%s\n' '{"builtin.Qwen3-0.6B-NPU-1bit": {"auto_evict": true}, "builtin.Qwen3-4B-NPU-1bit": {"auto_evict": true}, "user.Big-1bit": {"auto_evict": true, "evict_idle_timeout": 600}}' > "$IE/uok.json"
    check PASS "$(npu_idle_evict_verdict "$IE/cat.json" "$IE/user.json" "$IE/uok.json")"
    check FAIL "$(npu_idle_evict_verdict "$IE/cat.json" "$IE/user.json" "$IE/ok.json")"
    # the row and the boot step must agree: drive the real helper over the pre-fix config and read its file back
    _ih=$(dirname "$0")/../v3/puppy/embed/usr/local/bin/1bit-npu-idle-evict
    [ -x "$_ih" ] || _ih=/usr/local/bin/1bit-npu-idle-evict
    if [ -x "$_ih" ]; then
        printf '%s\n' '{"user.Qwen3.8-27B-ThinkingCoder": {"ctx_size": 0}}' > "$IE/recipe_options.json"
        sh "$_ih" "$IE/cat.json" "$IE" > "$IE/helper.log" 2>&1
        _ieg=$(npu_idle_evict_verdict "$IE/cat.json" '' "$IE/recipe_options.json")
        check PASS "$_ieg"
        case "$_ieg" in *'600 s'*'600 s'*)
            printf 'ok   the boot step 1bit-npu-idle-evict leaves exactly what this row passes\n' ;;
        *) printf 'FAIL the boot step and the row disagree: %s\n' "$_ieg"; rc=1 ;; esac
        case "$_ieg" in *user.Qwen3.8-27B-ThinkingCoder*|*Instruct-2507*|*Llama-3.1-8B-NPU*)
            printf 'FAIL the row judged a model the boot step must leave alone: %s\n' "$_ieg"; rc=1 ;;
        *) printf 'ok   a GPU model, the ryzenai-llm entry and a person entry are not judged by the row\n' ;; esac
    fi
    # flm.runtime config arms: absent -> default xrt PASS, xrt/hrx PASS, other value FAIL.
    _fc=$(mktemp -d)
    printf '{}' > "$_fc/a.json"; check PASS "$(flm_runtime_verdict "$_fc/a.json")"
    printf '{"flm":{"runtime":"hrx"}}' > "$_fc/b.json"; check PASS "$(flm_runtime_verdict "$_fc/b.json")"
    printf '{"flm":{"runtime":"bogus"}}' > "$_fc/c.json"; check FAIL "$(flm_runtime_verdict "$_fc/c.json")"
    check SKIP "$(flm_runtime_verdict "$_fc/missing.json")"
    rm -rf "$_fc"
    rm -rf "$IE"
    # engine#3399: the *-HRX recipe's backend, as the running lemond's environment names it. The empty value is
    # v2026.48's state - the one every -HRX row failed in - and is deliberately the arm a "row exists" check misses.
    check PASS "$(hrx_recipe_verdict /opt/1bit-package/1bit/lemonade-hrx 1 1)"
    check FAIL "$(hrx_recipe_verdict '' 0 0)"
    check FAIL "$(hrx_recipe_verdict /opt/1bit-package/1bit/lemonade-hrx 0 0)"     # named, absent
    check FAIL "$(hrx_recipe_verdict /opt/1bit-package/1bit/lemonade-hrx 1 0)"     # present, not executable
    check FAIL "$(hrx_recipe_verdict hrx-b99 0 0)"                                  # a release tag: Lemonade installs its own
    check SKIP "$(hrx_recipe_verdict builtin 0 0)"                                  # the documented opt-out
    # Strata payload resources: when the catalogue ships a recipe: strata row, the payload must carry the Python
    # helper and the backend_versions entry the Strata server reads. Both directions, so a checker that always fails
    # or always passes cannot satisfy these arms.
    _st=$(mktemp -d); mkdir -p "$_st/p/bin/resources"
    check FAIL "$(strata_payload_verdict "$_st/p")"
    printf 'x' > "$_st/p/bin/resources/strata_prepare.py"
    check FAIL "$(strata_payload_verdict "$_st/p")"
    printf '{"strata":{"rocm":"v0.2.13"}}' > "$_st/p/bin/resources/backend_versions.json"
    check PASS "$(strata_payload_verdict "$_st/p")"
    rm -rf "$_st"
    # OpenSSL 3 ldd arms: both libraries resolved, one missing, and a binary that never linked them.
    check PASS "$(openssl3_ldd_verdict $'\tlibssl.so.3 => /lib/x86_64-linux-gnu/libssl.so.3 (0x1)\n\tlibcrypto.so.3 => /lib/x86_64-linux-gnu/libcrypto.so.3 (0x2)')"
    check FAIL "$(openssl3_ldd_verdict $'\tlibssl.so.3 => not found\n\tlibcrypto.so.3 => /lib/x86_64-linux-gnu/libcrypto.so.3 (0x2)')"
    check FAIL "$(openssl3_ldd_verdict $'\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x1)')"
    # Loom bundle under extra_models_dir arms: direct complete bundle PASS; nested, lockless and weightless FAIL.
    _lb=$(mktemp -d)
    _lbd="$_lb/models--loom-fun--Qwen-Qwen4-35B-A3B-loom/snapshots/rev1"
    mkdir -p "$_lbd"; printf '{"schema_version":1}' > "$_lbd/model.json"; printf '{}' > "$_lbd/model.json.lock"; printf x > "$_lbd/weights.bin"
    check PASS "$(loom_extra_bundle_verdict "$_lb")"
    mkdir -p "$_lb/sub/models--loom-fun--Qwen-Qwen4-35B-A3B-loom/snapshots/rev1"
    cp "$_lbd/model.json" "$_lbd/model.json.lock" "$_lbd/weights.bin" "$_lb/sub/models--loom-fun--Qwen-Qwen4-35B-A3B-loom/snapshots/rev1/"
    check FAIL "$(loom_extra_bundle_verdict "$_lb")"
    rm -rf "$_lb/sub"
    rm "$_lbd/model.json.lock"; check FAIL "$(loom_extra_bundle_verdict "$_lb")"
    printf '{}' > "$_lbd/model.json.lock"; rm "$_lbd/weights.bin"; check FAIL "$(loom_extra_bundle_verdict "$_lb")"
    rm -rf "$_lb"
    check SKIP "$(loom_extra_bundle_verdict "$_lb-not-there")"

    [ $rc = 0 ] && echo "release-check self-test PASS" || echo "release-check self-test FAIL"
    # ── kernel_cve_verdict: the pinned CVE table's standing on a kernel release ──────────────────────────
    # The advisory's own spelling, `X.Y-rcN` and `X.Y` with no patch component, is driven first: the first
    # version of the parse rejected those as unparsable while the code had a 7.4 branch waiting for them.
    # The 7.4 floor is `7.4=rc4` (the rc we ship and have read the compiled function of), so the rcs below it
    # fail closed and the release passes - #3776: a pre-release of the floor release used to pass on its patch
    # number (0) instead of on `_rc`, so rc1..rc3 were reported as carrying a fix that is not in that tree.
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4-rc0 absent)"          # before the first rc at all
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4-rc1 absent)"          # below the pinned rc4
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4.0-rc1-1bit absent)"   # the same, as `uname -r` writes it
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4.0-rc2-1bit absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4-rc3 absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.4-rc4 absent)"          # the rc the table pins
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.4.0-rc4-1bit absent)"   # the kernel 1bit OS ships
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.4-rc9 absent)"          # later rcs of the line
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.4 absent)"              # the release
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4-rc1 no)"             # source evidence convicts regardless
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.4-rc1 yes)"             # ... and acquits a tree that has it
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.3 absent)"              # a release with no patch component
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.3-rc4 absent)"          # a pre-release AT the floor release
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.3.0-rc4-1bit absent)"   # the same, in `uname -r` form
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.3-rc4 yes)"             # source evidence outranks the floor
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 5.10.272-rc1 absent)"     # pre-release at a patch floor
    check PASS "$(kernel_cve_verdict CVE-2026-98432 5.10.272 absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 6.6.158 absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98432 6.6.159 absent)"
    # #3782: a patch floor is a release, so every pre-release above it fails closed too. 6.6.159-rc1 is a
    # pre-release of the release that carries the fix, and it used to PASS on "159 > 158" - the tree it was cut
    # from is exactly what the version string cannot show, the same reason an rc below an rc floor fails.
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 6.6.159-rc1 absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 6.6.160-rc1-1bit absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 6.6.200-rc1 absent)"        # far above the floor, still an rc
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 5.10.273-rc1 absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98432 6.6.159-rc1 yes)"          # the source predicate is the answer
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 6.6.159-rc1 no)"
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.4-rc4 absent)"           # control: an rc floor still decides on the rc
    # engine#3773: the MES line. strixhalo 6 Dec: card1 0x1586, MES 0x86 / KIQ 0x6f before the swap, 0x96 / 0x75 after
    check 'card1: MES 0x96, KIQ 0x75: the engine#3773 firmware' "$(mesfw_note card1 0x1586 0x00000096 0x00000075)"
    check 'card1: MES 0x86, KIQ 0x6f: OLDER than the engine#3773 firmware (MES 0x96)' "$(mesfw_note card1 0x1586 0x00000086 0x0000006f)"
    check 'card1: MES 0x97, KIQ 0x75: the engine#3773 firmware' "$(mesfw_note card1 0x1586 0x00000097 0x00000075)"
    check 'card1: MES 0x89, KIQ 0x89: not a Strix Halo GPU (0x7550), not judged' "$(mesfw_note card1 0x7550 0x00000089 0x00000089)"
    check 'card0: no MES firmware version' "$(mesfw_note card0 0x1586 '' '')"
    check 'card0: MES 0x9g is not a version' "$(mesfw_note card0 0x1586 0x9g '')"
    # engine#3836: the five AMD rows must exist in the real table and must answer the shipped kernel (7.4.0-rc4-1bit)
    # with PASS on the version floor alone - the appliance has no kernel sources, so `absent` is the live case.
    # 97496 and 97422 are fixed in v7.2 itself (the CNA record's original_commit_for_fix), so they carry no rc floor:
    # every 7.2.x and every 7.4 pre-release is at or above the fix. Their arms and the three that DO carry an rc floor
    # are therefore split - a shared arm here is what let a stale `7.4=rc4` survive review (engine#3836).
    for _ac in CVE-2026-97496 CVE-2026-97422; do
        check PASS "$(kernel_cve_verdict "$_ac" 7.4.0-rc4-1bit absent)"        # the shipped kernel, floor decides
        check PASS "$(kernel_cve_verdict "$_ac" 7.3-rc1 absent)"               # fixed in 7.2, so a later pre-release is fixed
        check PASS "$(kernel_cve_verdict "$_ac" 7.2.0 absent)"                 # the release the fix landed in
        check FAIL "$(kernel_cve_verdict "$_ac" 7.1.0 absent)"                 # below the 7.2 floor
        check FAIL "$(kernel_cve_verdict "$_ac" 6.6.157 absent)"               # an old line, below its floor
        check FAIL "$(kernel_cve_verdict "$_ac" 7.4.0-rc4-1bit no)"            # source evidence convicts anyway
        check PASS "$(kernel_cve_verdict "$_ac" 7.1.0 yes)"                    # ... and acquits
    done
    for _ac in CVE-2026-99867 CVE-2026-99869 CVE-2026-99591; do
        check PASS "$(kernel_cve_verdict "$_ac" 7.4.0-rc4-1bit absent)"        # the shipped kernel, floor decides
        check FAIL "$(kernel_cve_verdict "$_ac" 7.3-rc1 absent)"               # a pre-release below every floor
        check FAIL "$(kernel_cve_verdict "$_ac" 6.6.1 absent)"                 # an old line, far below its floor
        check FAIL "$(kernel_cve_verdict "$_ac" 7.4.0-rc4-1bit no)"            # source evidence convicts anyway
        check PASS "$(kernel_cve_verdict "$_ac" 7.4.0-rc4-1bit yes)"           # ... and acquits
    done
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.2.9 absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.2.10 absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 4.19.0 absent)"           # a line the advisory does not list
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 '' absent)"               # nothing may read as safe
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.x.0 absent)"
    # #3777: only yes/no/absent may answer. Anything else is unknown - never "no source evidence" falling
    # through to the version floor, which passes.
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4.0-rc4-1bit maybe)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4.0-rc4-1bit '')"
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4.0-rc4-1bit YES)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 7.4.0-rc4-1bit error)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 7.4.0-rc4-1bit unreadable)"
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.4.0-rc4-1bit yes)"      # yes still acquits
    # CVE-2026-98232 on its own floors, including the two kernels this fleet actually runs: the public PoC's
    # 7.3-rc1 (vulnerable - rc's are below the 7.3 release) and the appliance's 7.4.0-rc4-1bit (fixed).
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 7.3-rc1 absent)"          # the PoC's kernel
    check PASS "$(kernel_cve_verdict CVE-2026-98232 7.3 absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 7.4.0-rc1-1bit absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 7.4.0-rc3-1bit absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98232 7.4.0-rc4-1bit absent)"   # the kernel 1bit OS ships
    check PASS "$(kernel_cve_verdict CVE-2026-98232 7.4 absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 7.2.7 absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98232 7.2.8 absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 6.6.157 absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98232 6.6.158 absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 5.10.272 absent)"         # a line its advisory does not list
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 7.4.0-rc4-1bit no)"       # its scsi_cdl_enable lacks the validation
    check PASS "$(kernel_cve_verdict CVE-2026-98232 7.4.0-rc4-1bit yes)"
    check FAIL "$(kernel_cve_verdict CVE-2026-00000 7.4 absent)"              # not in the pinned table at all
    # The two directions of a line the table does not pin, which is where a kernel bump lands: newer than every
    # floor PASSES (the fix is in mainline, so a bump needs no table edit), older FAILS (an advisory silent about
    # 5.10 is not a fix for it). The source predicate still convicts a newer line whose tree lacks the fix.
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.5-rc1 absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98232 7.5-rc1 absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98232 7.5.0-rc1-1bit absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98232 8.0-rc1 absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 7.5.0-rc1-1bit no)"        # a newer line without the fix
    check FAIL "$(kernel_cve_verdict CVE-2026-98232 6.1.190 absent)"           # an older unpinned line
    # ... and the source predicate the rows read, on fixtures: the fixed body, the pre-fix body, a file that does
    # not define the function, and a file that does not exist (absent, never a silent "no").
    _csd=$(mktemp -d "${TMPDIR:-/tmp}/cve-src.XXXXXX") || exit 1
    printf 'int scsi_cdl_enable(struct scsi_device *sdev, bool enable)\n{\n\tif (data.header_length > avail)\n\t\treturn -EINVAL;\n}\n' >"$_csd/fixed.c"
    printf 'int scsi_cdl_enable(struct scsi_device *sdev, bool enable)\n{\n\tlen = min_t(size_t, sizeof(buf), data.length);\n}\n' >"$_csd/unfixed.c"
    printf 'int sd_probe(struct device *dev)\n{\n}\n' >"$_csd/other.c"
    check yes "$(kernel_cve_source_verdict "$_csd/fixed.c" 'int scsi_cdl_enable' 'data.header_length > avail')"
    check no "$(kernel_cve_source_verdict "$_csd/unfixed.c" 'int scsi_cdl_enable' 'data.header_length > avail')"
    check absent "$(kernel_cve_source_verdict "$_csd/other.c" 'int scsi_cdl_enable' 'data.header_length > avail')"
    check absent "$(kernel_cve_source_verdict "$_csd/missing.c" 'int scsi_cdl_enable' 'data.header_length > avail')"
    rm -rf "$_csd"
    # ... and the floor token parser, on the shapes the table can carry: a malformed token must report nothing
    # (which the verdict turns into FAIL) rather than be silently skipped as if the line were unpinned.
    # `check '' <got>` would assert nothing - the harness matches a prefix, and an empty want is the pattern `*`,
    # which matches any output - so every rejection goes through a wrapper that names its own answer.
    _ct() { if _co=$(cve_floor_token "$1"); then printf 'accept|%s' "$_co"; else printf 'reject'; fi; }
    check 'accept|line|7|3|'     "$(_ct 7.3)"
    check 'accept|rc|7|4|4'      "$(_ct 7.4=rc4)"
    check 'accept|patch|6|6|159' "$(_ct 6.6=159)"
    check reject "$(_ct 7.4-rc4)"   # the advisory's spelling is not a table token
    check reject "$(_ct 7.4=x)"
    check reject "$(_ct 7.4=rc)"
    check reject "$(_ct 7)"
    check reject "$(_ct '')"
    check reject "$(_ct 7.4=)"      # a typo for `<line>=<patch>`, never a bare line
    check reject "$(_ct .4)"        # both halves are checked on their own: `.4` used to pass as a line
    check reject "$(_ct 7.)"
    check reject "$(_ct 7.4.0)"
    check reject "$(_ct ' 7.4')"
    check reject "$(_ct 7.4=12x)"
    # The row table is a hardcoded case, so a broken token cannot be injected through it; the arms override
    # kernel_cve_row inside a subshell for one call, which leaves the real table untouched. Every one of these
    # shapes used to read as "no floor for that line" and PASS (or, for a `6.6=` typo, as a bare line floor,
    # which PASSes every patch of the line - the one shape where a typo weakens a floor).
    for _bt in '6.6=' '7.4=bogus' '7.4=rc' '.4' '7.' '7.4.0'; do
        check FAIL "$(kernel_cve_row() { printf 'a.c|int f|mk|7.3 %s' "$_bt"; }; kernel_cve_verdict CVE-2026-98432 6.6.1 absent)"
    done
    # The arms above cannot see the `_badfloor` guard at all: they all ask about 6.6.1, which the REAL table already
    # FAILs on `6.6=159`, so `check FAIL` is satisfied with or without the guard (`git stash` the guard and they stay
    # green). These two differ only in the bogus token on a line NEWER than the pins, where the real table says PASS:
    check 'FAIL the CVE table pins a floor token "7.5=bogus"' "$(kernel_cve_row() { printf 'a.c|int f|mk|7.3 7.5=bogus'; }; kernel_cve_verdict CVE-2026-98432 7.6 absent)"
    check PASS "$(kernel_cve_row() { printf 'a.c|int f|mk|7.3 7.5=9'; }; kernel_cve_verdict CVE-2026-98432 7.6 absent)"
    # ... and one row the real table answers the other way (6.6.1 FAILs on `6.6=159`), which proves the override is
    # the function being called - the older-line arms above passed for the real table's reason, not the override's.
    check PASS "$(kernel_cve_row() { printf 'a.c|int f|mk|1.2=9'; }; kernel_cve_verdict CVE-2026-98432 6.6.1 absent)"
    # A row with no floors at all is a table defect: it used to PASS as "newer than the newest floor (0.0)".
    check FAIL "$(kernel_cve_row() { printf 'a.c|int f|mk|'; }; kernel_cve_verdict CVE-2026-98432 7.4 absent)"
    # The release string itself: no dot, an empty half, and an `-rc` with no number each used to reach PASS as a
    # release that does not exist (or as the release after a pre-release).
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7 absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7. absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4-rc absent)"
    check FAIL "$(kernel_cve_verdict CVE-2026-98432 7.4.0-rc-1bit absent)"
    check PASS "$(kernel_cve_verdict CVE-2026-98432 7.4-rc4 absent)"   # the control for the four above
    # engine#3831: the BIOS PI note, on the SMBIOS type 40 strings of real boards (strixhalo BIOS 1.10, an AM5 desktop)
    _bios='American Megatrends International, LLC. 1.10 (11/04/2026)'
    check 'BIOS American Megatrends International, LLC. 1.10 (11/04/2026); StrixHalo PI-FP11 1.0.0.2e: at or above 1.0.0.2d' \
        "$(bios_pi_note "$_bios" 'AGESA!V9 StrixHaloPI-FP11 1.0.0.2e')"
    check "BIOS $_bios; StrixHalo PI-FP11 1.0.0.2d: at or above" "$(bios_pi_note "$_bios" 'AGESA!V9 StrixHaloPI-FP11 1.0.0.2d')"
    check "BIOS $_bios; StrixHalo PI-FP11 1.0.0.2a: BELOW 1.0.0.2d" "$(bios_pi_note "$_bios" 'AGESA!V9 StrixHaloPI-FP11 1.0.0.2a')"
    check "BIOS $_bios; StrixHalo PI-FP11 1.0.0.1: BELOW 1.0.0.2d" "$(bios_pi_note "$_bios" 'AGESA!V9 StrixHaloPI-FP11 1.0.0.1')"
    check "BIOS $_bios; StrixHalo PI-FP11 1.0.1.0: at or above" "$(bios_pi_note "$_bios" 'AGESA!V9 StrixHaloPI-FP11 1.0.1.0')"
    check "BIOS $_bios; StrixHalo PI-FP11 1.0.0.10: at or above" "$(bios_pi_note "$_bios" 'AGESA!V9 StrixHaloPI-FP11 1.0.0.10')"
    check "BIOS $_bios; StrixHalo PI-FP11 \"1.0.0.x2\" is not a version" "$(bios_pi_note "$_bios" 'AGESA!V9 StrixHaloPI-FP11 1.0.0.x2')"
    check 'BIOS American Megatrends Inc. 1805 (09/18/2026); AGESA ComboAm5PI 1.3.0.1d: not a Strix Halo PI' \
        "$(bios_pi_note 'American Megatrends Inc. 1805 (09/18/2026)' 'AGESA!V9 ComboAm5PI 1.3.0.1d')"
    check "BIOS $_bios; the firmware does not state its AGESA/PI" "$(bios_pi_note "$_bios" '')"
    check 'BIOS unknown BIOS; the firmware does not state' "$(bios_pi_note '' '')"
    # the string as the kernel's DMI entry holds it (strixhalo's 40-0/raw, byte for byte), without dmidecode; and the
    # same string from dmidecode's own output (a stub that prints strixhalo's type 40 record)
    _bdmi=$(mktemp -d); mkdir -p "$_bdmi/40-0"
    printf '(\016+\000\001\011\000\000\005\001\000\000\000\000AGESA!V9 StrixHaloPI-FP11 1.0.0.2e\000\000' > "$_bdmi/40-0/raw"
    check 'AGESA!V9 StrixHaloPI-FP11 1.0.0.2e' "$(BIOS_DMIDECODE=/nonexistent BIOS_DMI_DIR=$_bdmi bios_agesa_string)"
    printf '#!/bin/sh\nprintf "Handle 0x002B, DMI type 40, 14 bytes\\nAdditional Information 1\\n\\tReferenced Handle: 0x0000\\n\\tString: AGESA!V9 StrixHaloPI-FP11 1.0.0.2e\\n\\tValue: 0x00000000\\n"\n' > "$_bdmi/dmidecode"
    chmod +x "$_bdmi/dmidecode"
    check 'AGESA!V9 StrixHaloPI-FP11 1.0.0.2e' "$(BIOS_DMIDECODE=$_bdmi/dmidecode BIOS_DMI_DIR=/nonexistent bios_agesa_string)"
    check 'BIOS unknown BIOS; the firmware does not state' \
        "$(bios_pi_note '' "$(BIOS_DMIDECODE=/nonexistent BIOS_DMI_DIR=/nonexistent bios_agesa_string)")"
    # review of #3898: an entry this user cannot read is "run as root", not "the firmware does not state" (root reads
    # a mode-000 file anyway, so this one is only meaningful as a user)
    if [ "$(id -u)" != 0 ]; then
        chmod 000 "$_bdmi/40-0/raw"
        check "BIOS $_bios; could not read SMBIOS type 40, where the firmware states its AGESA/PI (run as root)" \
            "$(bios_pi_note "$_bios" "$(BIOS_DMIDECODE=/nonexistent BIOS_DMI_DIR=$_bdmi bios_agesa_string)")"
        chmod 644 "$_bdmi/40-0/raw"
    fi
    rm -rf "$_bdmi"
    # review of #3898: a field over 9 digits is not a PI version (busybox awk overflowed on it), never "at or above"
    check "BIOS $_bios; StrixHalo PI-FP11 \"1.0.0.99999999999\" is not a version" \
        "$(bios_pi_note "$_bios" 'AGESA!V9 StrixHaloPI-FP11 1.0.0.99999999999')"
    check "BIOS $_bios; StrixHalo PI-FP11 1.0.0.999999999: at or above" \
        "$(bios_pi_note "$_bios" 'AGESA!V9 StrixHaloPI-FP11 1.0.0.999999999')"
    # engine#3831 "load it": the microcode line. strixhalo 2026-12-06 (FW-SWAP-3773): family 1Ah model 70h stepping 0,
    # BIOS-loaded 0x0b70003e, newer than linux-firmware's 0x0b700037, so the kernel keeps the BIOS's patch.
    check 'CPU family 1Ah model 70h stepping 0; running microcode 0xb70003e, the BIOS'"'"'s own' \
        "$(ucode_note 26 112 0 0xb70003e '[    0.000000] microcode: Current revision: 0x0b70003e')"
    check 'CPU family 1Ah model 70h stepping 0; running microcode 0xb70003e, updated early at boot from the BIOS'"'"'s 0x0b700030' \
        "$(ucode_note 26 112 0 0xb70003e "$(printf '%s\n' '[    0.000000] microcode: Current revision: 0x0b70003e' \
                                                     '[    0.000000] microcode: Updated early from: 0x0b700030')")"
    check 'CPU family 1Ah model 70h stepping 0; running microcode 0xb70003e; the kernel log is not readable here' \
        "$(ucode_note 26 112 0 0xb70003e '')"
    check 'CPU family 1Ah model 70h stepping 0; the running microcode revision is not readable here' \
        "$(ucode_note 26 112 0 '' '')"
    check 'CPU family/model unknown; running microcode 0x1' "$(ucode_note '' '' '' 0x1 '')"
    check 'CPU family 19h model 44h stepping 0; running microcode 0xa' "$(ucode_note 25 68 0 0xa '')"
    # A self-test is not a check run: without this the EXIT trap above appended "RESULT: FAIL (this check died
    # before its footer)" to every green self-test, which reads exactly like the death the trap exists to report.
    RC_FOOTER=1
    exit $rc
fi


# Where this image keeps the Lemonade package. os/mini installs it at /opt/lemonade; the Puppy appliance
# (os/v3/puppy) embeds the same release package at /opt/1bit-package. Found, not configured, so one tool
# answers for both artifacts instead of drifting into two copies.
LEMDIR=
for _d in /opt/lemonade /opt/1bit-package; do
    if [ -d "$_d/bin" ]; then LEMDIR=$_d; break; fi
done
LEMDIR=${LEMDIR:-/opt/lemonade}

PORT=$(sed -n 's/.*"port"[^0-9]*\([0-9]\+\).*/\1/p' /data/lemonade/config/config.json 2>/dev/null | head -1)
PORT=${PORT:-13305}
# The key the running lemond actually holds, read from the environment of the process that listens on
# the Lemonade port (via the socket inode in /proc/net/tcp). Candidate 10 on the board (26 Oct): the conf
# held two active key lines for a while (a staged one glued to the previous line, and the one init then
# minted); lemond, which SOURCES the file, ran on the last one, and this check, taking the first, sent the
# other and read 401 as "the key is wrong". The file is only the fallback, and then the last assignment
# wins, as it does for the shell that started lemond.
# lemond_proc: which PID is lemond itself. The box's config.json may lag the running server (v2026.51 on
# the development box carried a stale "port" line while init started `lemond --port 13300`), and port
# 13305 can be held by a NON-lemond local forwarder (there it was a python proxy in front of lemond), so
# the listener on $PORT alone is not proof of identity. lemond is found by its cmdline: a process whose
# argv[0] basename is `lemond` and that carries `--port <N>` binds the truth about its own port; one without a
# matching --port is still the server when the config is stale (step 2). Only when no lemond cmdline is
# readable at all (hidepid) does the listener's fd holder answer (step 3, unconfirmed). /proc/net/tcp6 is
# read as well: a lemond bound on :: lists only there.
LEMONADE_PROC=${LEMONADE_PROC:-/proc}
lemond_scan_cmdlines() {   # prints "<pid><TAB><cmdline with NULs as spaces>" for every process whose argv[0] is lemond
    for d in "$LEMONADE_PROC"/[0-9]*; do
        _lc=$( { tr '\0' ' ' < "$d/cmdline"; } 2> /dev/null) || continue
        # argv[0] only (T23 caveat 1: the substring anywhere in a command line is not identity): the program is
        # `lemond` by its own basename -- /opt/1bit-package/bin/lemond, or the bare `lemond` init execs. A vim on
        # a notes file that mentions lemond, a lemond-helper script or the proxy in front of it are not the server,
        # and their environment must not be judged.
        case ${_lc%% *} in lemond|*/lemond) printf '%s\t%s\n' "${d##*/}" "$_lc" ;; esac
    done
}
lemond_proc() {   # prints "<pid><TAB><cmdline>"; returns 0 only when a lemond is visible
    # 1. the lemond whose --port names our resolved port: that is the server these rows mean
    #    (cmdlines carry a trailing space from the NUL translation, so " --port N " is the exact argument)
    _lp_hit=$(lemond_scan_cmdlines | awk -v p=" --port $PORT " 'index(" " $0 " ", p) { print; exit }')
    [ -n "$_lp_hit" ] && { printf '%s\n' "$_lp_hit"; return 0; }
    # 2. any other lemond: the config is stale, or it was started without --port; the first is the answer
    _lp_any=$(lemond_scan_cmdlines | head -n 1)
    [ -n "$_lp_any" ] && { printf '%s\n' "$_lp_any"; return 0; }
    # 3. no cmdline visible (hidepid) but a listener on $PORT: judge it as before, unconfirmed. tcp6 read as
    #    well (a :: bound listener lists only there); first LISTEN inode across both wins; the holder is the
    #    process whose fd carries the inode (like the pre-fix walk, minus ls).
    _ino=$(awk -v p="$(printf ':%04X' "$PORT")" '$2 ~ p"$" && $4 == "0A" { print $10; exit }' "$LEMONADE_PROC/net/tcp" "$LEMONADE_PROC/net/tcp6" 2> /dev/null)
    [ -n "$_ino" ] || return 1
    for d in "$LEMONADE_PROC"/[0-9]*; do
        for _f in "$d"/fd/*; do
            [ "$(readlink "$_f" 2> /dev/null)" = "socket:[$_ino]" ] && { printf '%s\t\n' "${d##*/}"; return 0; }
        done
    done
    return 1
}
lemond_pid() {   # prints just the pid, empty when lemond_proc could not find one
    lemond_proc | cut -f1
}
lemond_key() {
    _lk_d=$(lemond_pid); [ -n "$_lk_d" ] || return 1
    tr '\0' '\n' < "$LEMONADE_PROC/$_lk_d/environ" 2>/dev/null | sed -n 's/^LEMONADE_API_KEY=//p' | head -n 1
}
# The running lemond's whole environment, for the rows that judge what its backend children inherit (hrx-recipe,
# engine#3399). Same process lookup as lemond_key: lemond's own pid, by cmdline (see lemond_proc), so the
# proxy in front of it is never mistaken for the server. Nothing printed when it cannot be read.
lemond_environ() {
    _le_d=$(lemond_pid); [ -n "$_le_d" ] || return 1
    tr '\0' '\n' < "$LEMONADE_PROC/$_le_d/environ" 2>/dev/null
    return 0
}

KEY=$(lemond_key)
[ -n "$KEY" ] || KEY=$(sed -n 's/^LEMONADE_API_KEY=//p' /data/lemonade/lemond.conf 2>/dev/null | tail -n 1)
# Cycle 20, the owner's "blank key": blank mode is the SHIPPED state. Cycle 21: a request in blank mode carries no
# Authorization header at all (auth_get/auth_status/auth_post above), and on a keyed machine the same calls carry the
# real key (a wrong one is still a 401, which the auth row asserts).
API="http://127.0.0.1:$PORT"
CATALOG=$LEMDIR/bin/resources/server_models.json
PLAIN_TOTAL=$(find /data/npu/kernels -name 'layer1.elf' 2>/dev/null | wc -l)

say "1bit OS release check   $(date -u +%FT%TZ)"

# ── mode ─────────────────────────────────────────────────────────────────────────────────────────
i=0
while [ ! -e /etc/1bit/live ] && [ ! -e /data/.installed ] && [ "$i" -lt 10 ]; do sleep 1; i=$((i + 1)); done
if [ -e /data/.installed ] || [ -e /etc/1bit/installed ]; then
    MODE=INSTALLED
elif [ -e /etc/1bit/live ]; then
    MODE=LIVE
elif [ -e /data/lemonade ] && [ ! -e /data/.installed ]; then
    MODE=LIVE      # init.sh writes /etc/1bit/live late; the data partition is still the live one
else
    MODE=
fi
if [ -n "$MODE" ]; then pass mode "$MODE - $( [ "$MODE" = LIVE ] && echo 'RAM only, /data on the stick' || echo '/data on the internal disk')"
else fail mode "neither /etc/1bit/live nor /etc/1bit/installed: not a 1bit OS boot"; fi

# ── kernel + Secure Boot ────────────────────────────────────────────────────────────────────────
REL=$(uname -r)
if [ -d "/lib/modules/$REL" ]; then pass kernel "$REL with its modules"
else fail kernel "$REL but /lib/modules/$REL is missing (the image booted a kernel it does not carry)"; fi

if command -v mokutil >/dev/null 2>&1; then
    SB=$(mokutil --sb-state 2>&1 | head -1)
    case "$SB" in
        *enabled*) pass secureboot "$SB (the MOK-signed kernel is what booted)";;
        *disabled*|*"not supported"*) pass secureboot "$SB";;
        *) skip secureboot "mokutil answered: $SB";;
    esac
elif [ -e /sys/firmware/efi ]; then
    # mokutil is not shipped, but the firmware's own variable says it plainly: SecureBoot-<vendor guid>,
    # 5 bytes - attributes(4) then the value. Reading it needs no new binary, and the previous wording
    # ("no mokutil in the image") reported a SKIP on a machine that had Secure Boot ON and had just
    # booted our MOK-signed kernel, which is the pass the owner actually cares about.
    SBVAR=/sys/firmware/efi/efivars/SecureBoot-8be4df61-93ca-11d2-aa0d-00e098032b8c
    if [ -r "$SBVAR" ]; then
        sbv=$(od -An -tu1 -j4 -N1 "$SBVAR" 2>/dev/null | tr -d ' \n')
        case "${sbv:-}" in
            1) pass secureboot "Secure Boot enabled; the MOK-signed kernel booted";;
            0) pass secureboot "Secure Boot disabled (the firmware reports it off)";;
            *) skip secureboot "Secure Boot state unreadable from $SBVAR";;
        esac
    else
        skip secureboot "no mokutil and no readable $SBVAR; firmware reports EFI but not the Secure Boot state"
    fi
else
    fail secureboot "no /sys/firmware/efi: booted in legacy mode, not the signed UEFI chain"
fi

# ── devices ─────────────────────────────────────────────────────────────────────────────────────
if [ -e /dev/kfd ] && ls /dev/dri/renderD* >/dev/null 2>&1; then
    pass gpu "$(ls /dev/dri/renderD* 2>/dev/null | tr '\n' ' ')/dev/kfd present (amdgpu up)"
else
    skip gpu "no AMD GPU in this VM: /dev/kfd and /dev/dri/renderD* only appear on the machine"
fi
if ls /dev/accel/accel* >/dev/null 2>&1 && [ -e /lib/firmware/amdnpu/17f0_11 ]; then
    pass npu "$(ls /dev/accel/accel* 2>/dev/null | tr '\n' ' ')and the NPU firmware present"
else
    skip npu "no NPU in this VM: /dev/accel and /lib/firmware/amdnpu only appear on the machine"
fi
# The NPU's power state (owner decision 2026-11-05, c30's `code 614` fix - see npu_power_verdict above). The device is
# matched on its PCI id `17f0` - the same XDNA2 device the image's own udev rule matches (`pci 1022:17f0`) and the same
# one the firmware row above tests for - rather than on a hardcoded 0000:c6:00.1, so a different board's NPU answers the
# same row and a machine with no NPU says so in the image's own words (04onboard-npu-keepawake prints "no XDNA2 NPU,
# nothing to keep awake").
NPUDIR=
for ctl in /sys/bus/pci/devices/*/power/control; do
    [ -e "$ctl" ] || continue
    [ "$(cat "${ctl%/power/control}/device" 2>/dev/null)" = 0x17f0 ] && NPUDIR=${ctl%/power/control}
done
if [ -z "$NPUDIR" ]; then
    skip npu-power "no XDNA2 NPU (PCI device id 0x17f0) in this boot: there is no power state to read"
else
    # A device the udev rule just resumed can take a moment to report `active`, and that race is not a fault: wait for
    # it rather than red a boot for the driver's own workqueue. Ten seconds, then the row says what it sees.
    _i=0
    while :; do
        _c=$(cat "$NPUDIR/power/control" 2>/dev/null)
        _s=$(cat "$NPUDIR/power/runtime_status" 2>/dev/null)
        [ "$_c" = on ] && [ "$_s" = active ] && break
        _i=$((_i + 1))
        [ "$_i" -lt 10 ] || break
        sleep 1
    done
    VP=$(npu_power_verdict "$_c" "$_s")
    case "$VP" in
        PASS*) pass npu-power "the NPU is held awake ($(basename "$NPUDIR")): ${VP#PASS }" ;;
        SKIP*) skip npu-power "${VP#SKIP }" ;;
        *)     fail npu-power "$(basename "$NPUDIR") ${VP#FAIL }" ;;
    esac
fi

# ── the HRX weight placement, measured (engine #1339's mitigation - see hrx_placement_verdict) ────────────
# The model is NAMED in the row on purpose: it has to be UNTIED. Fork #233 (engine #1316) changes where a TIED
# embedding lands, so a tied model would move between the two arms for a second reason and prove nothing about this
# switch. The shipped demo 4B carries both token_embd.weight and output.weight and no tie_word_embeddings key.
# Seams for measurement off a stick: HRXP_SERVE (a command that stands in for `1bit serve`), HRXP_GTT (a command that
# prints the MiB of own GTT for the pids given), HRXP_MODEL (a model path), HRXP_WAIT (seconds to wait for /health).
hrxp_model() {  # the staged 4B GGUF, if this medium has one
    if [ -n "${HRXP_MODEL:-}" ]; then printf '%s' "$HRXP_MODEL"; return 0; fi
    # engine#3353: Lemonade's Hugging Face cache keeps repos under $HF_HOME/hub/ (10lemonade: HF_HOME=/data/lemonade/huggingface);
    # the flat $HF_HOME/models--* path this looked in alone never existed on an appliance, so the row skipped with the model there
    _hf=${HF_HOME:-/data/lemonade/huggingface}
    for _g in "$_hf"/hub/models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/*/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
              "$_hf"/models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/*/Qwen3-4B-Instruct-2507-Q4_K_M.gguf; do
        [ -f "$_g" ] && { printf '%s' "$_g"; return 0; }
    done
    return 1
}
# --fetch: pull the row's named model through this machine's Lemonade; sets HRXP_MODEL_PATH, or HRXP_FETCH_WHY on failure
hrxp_fetch() {
    _lc=$(command -v lemonade 2> /dev/null); [ -n "$_lc" ] || _lc=/opt/1bit-package/bin/lemonade
    [ -x "$_lc" ] || { HRXP_FETCH_WHY="no lemonade CLI on this image"; return 1; }
    _t0=$(date +%s)
    if [ -n "$KEY" ]; then
        LEMONADE_API_KEY=$KEY "$_lc" --port "$PORT" pull Qwen3-4B-Instruct-2507-1bit > /tmp/1bit-hrxp-pull.$$ 2>&1
    else
        "$_lc" --port "$PORT" pull Qwen3-4B-Instruct-2507-1bit > /tmp/1bit-hrxp-pull.$$ 2>&1
    fi
    _prc=$?
    HRXP_FETCH_WHY="lemonade pull exited $_prc: $(tail -n 1 /tmp/1bit-hrxp-pull.$$ 2> /dev/null)"
    rm -f /tmp/1bit-hrxp-pull.$$
    [ "$_prc" = 0 ] || return 1
    HRXP_MODEL_PATH=$(hrxp_model) || { HRXP_FETCH_WHY="the pull finished but no Qwen3-4B-Instruct-2507-Q4_K_M.gguf is under ${HF_HOME:-/data/lemonade/huggingface}/hub"; return 1; }
    say "info  fetch : pulled Qwen3-4B-Instruct-2507-1bit for hrx-placement in $(( $(date +%s) - _t0 )) s"
    return 0
}
# --fetch: pull the small prebuilt NPU pack the chat-npu rows need (engine#3959). About 0.4 GB, and it is the only
# NPU entry the release ships a kernel set for, so a board run without it has no NPU chat row at all.
npu_fetch() {
    _lc=$(command -v lemonade 2> /dev/null); [ -n "$_lc" ] || _lc=/opt/1bit-package/bin/lemonade
    [ -x "$_lc" ] || { NPU_FETCH_WHY="no lemonade CLI on this image"; return 1; }
    _t0=$(date +%s)
    if [ -n "$KEY" ]; then
        LEMONADE_API_KEY=$KEY "$_lc" --port "$PORT" pull Qwen3-0.6B-NPU-1bit > /tmp/1bit-npu-pull.$$ 2>&1
    else
        "$_lc" --port "$PORT" pull Qwen3-0.6B-NPU-1bit > /tmp/1bit-npu-pull.$$ 2>&1
    fi
    _prc=$?
    NPU_FETCH_WHY="lemonade pull exited $_prc: $(tail -n 1 /tmp/1bit-npu-pull.$$ 2> /dev/null)"
    rm -f /tmp/1bit-npu-pull.$$
    [ "$_prc" = 0 ] || return 1
    say "info  fetch : pulled Qwen3-0.6B-NPU-1bit for the chat-npu rows in $(( $(date +%s) - _t0 )) s"
    return 0
}

hrxp_tree() {  # <pid> -> it and every descendant, space-separated
    _t=" $1 " _grew=1
    while [ "$_grew" = 1 ]; do
        _grew=0
        for _s in /proc/[0-9]*/stat; do
            IFS= read -r _l 2> /dev/null < "$_s" || continue
            _r=${_l##*) }; _pp=${_r#* }; _pp=${_pp%% *}; _c=${_s%/stat}; _c=${_c##*/}
            case "$_t" in *" $_pp "*) case "$_t" in *" $_c "*) ;; *) _t="$_t$_c "; _grew=1 ;; esac ;; esac
        done
    done
    printf '%s' "$_t"
}
hrxp_gtt() {  # <pid>... -> that process tree's own drm-total-gtt, in MiB
    if [ -n "${HRXP_GTT:-}" ]; then "$HRXP_GTT" "$@"; return 0; fi
    # engine#3353: the key carries its unit (`drm-total-gtt:\t3281620 KiB` on 7.4; MiB or bare bytes elsewhere). This summed
    # the number and divided by 1024*1024 as if it were bytes, so 3.2 GiB read as "3 MiB" and the 23 Nov runs looked empty
    _k=0
    for _p in "$@"; do
        for _fd in "${HRXP_PROC:-/proc}/$_p"/fdinfo/*; do
            [ -r "$_fd" ] || continue
            _v=$(sed -n 's/^drm-total-gtt:[[:space:]]*\([0-9]*\)[[:space:]]*\([A-Za-z]*\).*/\1 \2/p' "$_fd" 2>/dev/null | head -1)
            [ -n "$_v" ] || continue
            _n=${_v%% *} _u=${_v#* }; [ "$_u" = "$_v" ] && _u=
            case "$_u" in
                KiB) _k=$((_k + _n)) ;;
                MiB) _k=$((_k + _n * 1024)) ;;
                GiB) _k=$((_k + _n * 1048576)) ;;
                *)   _k=$((_k + _n / 1024)) ;;          # no unit: bytes
            esac
        done
    done
    [ "$_k" -gt 0 ] && printf '%s' $(( _k / 1024 )) || printf '0'
}
# Which mechanism does the SHIPPED engine have? Fork #231 (engine #1343) added the import switch and made it opt-in;
# fork #234 (engine #1351, which also closed #1339) REMOVED it - that build reads the weights into their buffers and drops
# their page cache instead. On the second kind the env var is ignored, both arms take the same path and their GTT readings
# are identical, so a verdict would red a correct image. The row therefore asks the shipped code, and SKIPs with the reason
# when the switch is not in it: a gate that fails a correct build is its own defect. Measuring the read+DONTNEED mechanism
# needs its own row (#1351 measured page-cache residency 16.5 GiB -> nothing, peak RSS 16.4 -> 2.9 GiB, load 14.3 -> 18.6 s),
# and it must be built and measured on a pin that has it before it can gate one.
hrxp_has_switch() {  # <engine binary> -> 0 when the shipped libs carry GGML_HRX_MODEL_BUFFER_COPY (the upload arm's switch)
    case "${HRXP_SWITCH:-}" in 1) return 0 ;; 0) return 1 ;; esac
    # engine#3353 (rc1 board run): the shipped launcher is a SYMLINK, /usr/local/bin/1bit -> /opt/1bit-package/1bit/1bit,
    # so the lib sits under the payload the link POINTS AT (/opt/1bit-package/1bit/hrx/llama/bin/libggml-hrx.so), not
    # beside the link in /usr/local/bin. Taking dirname of the link made every search below miss, and the row SKIPped
    # "does not carry GGML_HRX_MODEL_BUFFER_COPY" over a lib that does carry it (grep -ac on the image: 1) - a release
    # gate declining to measure the mechanism it exists to measure. Resolve the launcher first; if readlink cannot
    # (no -f support), keep the old path so this cannot turn a SKIP into a hard error.
    _e=${1:-}
    _r=$(readlink -f "$_e" 2>/dev/null) || _r=
    [ -n "$_r" ] && _e=$_r
    _d=$(dirname "$_e" 2>/dev/null) _l=
    for _cand in "$_d/libggml-hrx.so" "$_d"/libggml-hrx.so.* "$_d/../lib/ggml/libggml-hrx.so" "$_d"/../lib/ggml/libggml-hrx.so.* "$_d"/hrx/llama/bin/libggml-hrx.so; do
        [ -f "$_cand" ] || continue
        if grep -aq 'GGML_HRX_MODEL_BUFFER_COPY' "$_cand" 2>/dev/null; then _l=$_cand; break; fi
    done
    [ -n "$_l" ]
}

# hrxp_loom_routed <serve log>: 0 when `1bit serve` sent that arm to loom-serve (its route line names the card it serves),
# so the arm's GTT is not the HRX llama-server's and the two-arm comparison means nothing (engine#3689). A route that
# MATCHED but whose card is not usable ("... serving on the llama.cpp route") is not loom-routed. Pure, so --self-test
# drives it.
hrxp_loom_routed() {
    [ -r "${1:-}" ] || return 1
    grep -a -q -- '-> loom-serve card ' "$1" 2> /dev/null
}

hrxp_arm() {  # <port> <upload 0|1> -> "<own GTT MiB>" on stdout; non-zero when the arm did not come up
    if [ -n "${HRXP_SERVE:-}" ]; then
        _g=$($HRXP_SERVE "$1" "$2" 2>/dev/null | tail -1)
        case "${_g:-}" in ''|*[!0-9]*) return 1 ;; esac
        printf '%s' "$_g"; return 0
    fi
    set -- "$1" "$2"
    _port=$1 _optin=$2
    if [ "$_optin" = 1 ]; then export GGML_HRX_MODEL_BUFFER_COPY=1; else unset GGML_HRX_MODEL_BUFFER_COPY; fi
    # engine#3689: --no-loom. The row's model got a Loom route on 23 Nov (0a0e550a), and on an image whose /data/loom-cards
    # holds its card both arms went to loom-serve, where --ctx-size and GGML_HRX_MODEL_BUFFER_COPY do not apply: they read
    # an identical 40506 MiB (36864 of it the KV of the native 262144 ctx) and the row FAILed a mapped path that works
    # (v2026.49's own build, --no-loom: 3224 vs 4525 MiB). This row measures the HRX llama-server, so it asks for it.
    setsid "$ONEBIT_BIN" serve -m "$HRXP_MODEL_PATH" --device hrx --no-loom --ctx-size 512 --host 127.0.0.1 --port "$_port" \
        >/tmp/1bit-hrxp-$_port.log 2>&1 &
    _pgid=$!
    _i=0; _w=${HRXP_WAIT:-120}
    while [ "$_i" -lt "$_w" ]; do
        if command -v curl >/dev/null 2>&1; then
            curl -sf -m 2 "http://127.0.0.1:$_port/health" >/dev/null 2>&1 && break
        else
            wget -q -O /dev/null --timeout=2 -t 1 "http://127.0.0.1:$_port/health" 2>/dev/null && break
        fi
        kill -0 "$_pgid" 2>/dev/null || break
        sleep 2; _i=$((_i + 2))
    done
    if ! kill -0 "$_pgid" 2>/dev/null; then
        kill -TERM -- -"$_pgid" 2>/dev/null; return 1
    fi
    # #304 makes HRX's device copies at the first prompt, so an idle server would weigh nothing: one SHORT question first
    # (a long prompt shrinks the difference to 1.04x, docs/hrx.md), the measured shape's 5 tokens and -n 64
    _q='{"messages":[{"role":"user","content":"Hello there, how are you?"}],"max_tokens":64,"temperature":0}'
    # `1bit serve` answers /health while its llama-server still loads, and a request in that window is a quick 503 (the
    # 23 Nov runs weighed a server that had not loaded, 3 MiB): ask until the question is ANSWERED, within HRXP_WAIT
    _ok=0 _j=0
    while [ "$_j" -lt "$_w" ]; do
        if command -v curl >/dev/null 2>&1; then
            curl -sf -m 120 -H 'Content-Type: application/json' -d "$_q" "http://127.0.0.1:$_port/v1/chat/completions" >/dev/null 2>&1 && { _ok=1; break; }
        else
            wget -q -O /dev/null --timeout=120 -t 1 --header='Content-Type: application/json' --post-data="$_q" \
                "http://127.0.0.1:$_port/v1/chat/completions" 2>/dev/null && { _ok=1; break; }
        fi
        kill -0 "$_pgid" 2>/dev/null || break
        sleep 2; _j=$((_j + 2))
    done
    if [ "$_ok" != 1 ]; then
        kill -TERM -- -"$_pgid" 2>/dev/null; sleep 2; kill -KILL -- -"$_pgid" 2>/dev/null; return 1
    fi
    # the HRX server holds the device, and `1bit serve` may start it in a process group of its own: weigh the whole TREE
    # under the arm (parent links in /proc), not just setsid's group, then stop it and let the GTT go
    _pids=$(hrxp_tree "$_pgid")
    _g=$(hrxp_gtt $_pids)
    kill -TERM -- -"$_pgid" 2>/dev/null; sleep 2; kill -KILL -- -"$_pgid" 2>/dev/null
    case "${_g:-}" in ''|*[!0-9]*) return 1 ;; esac
    printf '%s' "$_g"
}
if [ ! -e "${HRXP_KFD:-/dev/kfd}" ]; then
    skip hrx-placement "no /dev/kfd: this machine has no AMD GPU, so there is no HRX placement to measure"
elif ! HRXP_MODEL_PATH=$(hrxp_model) && [ -z "$FETCH" ]; then
    skip hrx-placement "no staged Qwen3-4B-Instruct-2507-Q4_K_M.gguf under ${HF_HOME:-/data/lemonade/huggingface}/hub: the row measures one named model twice and will not substitute another (1bit-release-check --fetch pulls it)"
elif [ -z "${HRXP_MODEL_PATH:-}" ] && ! hrxp_fetch; then
    fail hrx-placement "--fetch asked for Qwen3-4B-Instruct-2507-1bit and it could not be pulled: $HRXP_FETCH_WHY"
else
    ONEBIT_BIN=${ONEBIT_BIN:-}
    if [ -z "$ONEBIT_BIN" ]; then
        for _b in $(command -v 1bit 2>/dev/null) /opt/1bit-package/1bit/1bit /opt/1bit-engine/1bit /opt/1bit/1bit; do
            [ -x "$_b" ] && { ONEBIT_BIN=$_b; break; }
        done
    fi
    if [ -z "$ONEBIT_BIN" ] && [ -z "${HRXP_SERVE:-}" ]; then
        skip hrx-placement "no 1bit engine binary in the image, so the two arms cannot be started"
    elif ! hrxp_has_switch "$ONEBIT_BIN"; then
        skip hrx-placement "this build's libggml-hrx does not carry GGML_HRX_MODEL_BUFFER_COPY (llama.cpp #304), so both arms would take the same path and the two-arm GTT measurement cannot distinguish anything"
    else
        export HRXP_MODEL_PATH
        DFLT=$(hrxp_arm 18301 0) || _drc=$?
        UPLOAD=$(hrxp_arm 18302 1) || _orc=$?
        if [ -n "${_drc:-}" ] || [ -n "${_orc:-}" ]; then
            # an arm that never answered /health is not a measurement of the placement: name which one, and why, rather
            # than reporting "unreadable GTT" and sending the reader after the wrong fault
            VM="FAIL an arm did not come up (default${_drc:+ rc=$_drc} ${DFLT:-no-answer} / upload${_orc:+ rc=$_orc} ${UPLOAD:-no-answer}); see /tmp/1bit-hrxp-1830{1,2}.log"
        elif hrxp_loom_routed /tmp/1bit-hrxp-18301.log || hrxp_loom_routed /tmp/1bit-hrxp-18302.log; then
            # serve's own word on where the arm went (engine#3689): even with --no-loom, a loom-served arm is not this row's
            VM="FAIL an arm was served by loom-serve, not the HRX llama-server whose mapped path this row measures (see /tmp/1bit-hrxp-1830{1,2}.log)"
        else
            _hm=$(( $(stat -c %s "$HRXP_MODEL_PATH" 2> /dev/null || echo 0) / 1048576 ))
            VM=$(hrx_placement_verdict "${DFLT:-}" "${UPLOAD:-}" 15 "$_hm")
        fi
        case "$VM" in
            PASS*) pass hrx-placement "$(basename "$HRXP_MODEL_PATH") (untied): ${VM#PASS }" ;;
            *)     fail hrx-placement "$(basename "$HRXP_MODEL_PATH"): ${VM#FAIL }" ;;
        esac
        unset HRXP_MODEL_PATH GGML_HRX_MODEL_BUFFER_COPY
    fi
fi

# Placed BEFORE the chat rows on purpose: lemond loads a model for those, and this row wants the device to itself -
# two arms that load while another serve holds the NPU/GPU would differ for the wrong reason.
# ── fans (EC fan curve; only a board we know has one we drive) ──────────────────────────────────
if [ ! -x /usr/sbin/1bit-board ]; then
    skip fans "no /usr/sbin/1bit-board in this image: the fans stay on the firmware curve"
elif ! /usr/sbin/1bit-board known; then
    skip fans "this board has no EC we drive: the firmware fan curve stays"
elif [ ! -d /sys/class/ec_su_axb35 ]; then
    skip fans "ec_su_axb35 did not load: the firmware fan curve stays"
else
    # level 4 (the boost level) for 5 s, then every CPU fan must report rpm > 0. A fan that reads 0 rpm
    # at 80 % is exactly the fault this row exists for - it is how the system fan failed on 2026-10-04.
    for f in fan1 fan2; do
        printf 'fixed\n' > "/sys/class/ec_su_axb35/$f/mode" 2>/dev/null
        printf '4\n' > "/sys/class/ec_su_axb35/$f/level" 2>/dev/null
    done
    sleep 5
    RPMS=; BAD=0
    for f in fan1 fan2; do
        r=$(cat "/sys/class/ec_su_axb35/$f/rpm" 2>/dev/null || echo 0)
        RPMS="$RPMS$f $r rpm, "
        [ "$r" -gt 0 ] 2>/dev/null || BAD=1
    done
    for f in fan1 fan2; do printf 'curve\n' > "/sys/class/ec_su_axb35/$f/mode" 2>/dev/null; done
    RPMS=$(printf '%s' "$RPMS" | sed 's/, $//')
    if [ "$BAD" = 0 ]; then pass fans "controlled ($RPMS at level 4)"
    else fail fans "the driver loaded but a fan reads 0 rpm at level 4 ($RPMS): the curve and the boost cannot cool this board"
    fi
fi

# ── Lemonade, with and without the key ──────────────────────────────────────────────────────────
if [ -z "$KEY" ]; then
    # Blank mode: the shipped state (cycle 20). Assert what THAT means instead of failing for a key nobody asked for.
    if ! lemonade_ready; then
        fail lemonade "lemond did not answer $API within ${READY_WAIT}s (see /tmp/lemond.log)"
    else
        BODY=$(got "$API/api/v1/models")
        WITHOUT=$(status "$API/api/v1/models")
        v=$(lemonade_verdict_blank "$WITHOUT" "$BODY")
        case "$v" in
            PASS*) pass lemonade "$(printf '%s' "$v" | sed 's/^PASS //')";;
            *) fail lemonade "$(printf '%s' "$v" | sed 's/^FAIL //')";;
        esac
    fi
elif ! lemonade_ready; then
    # Not the same row as a wrong key: nothing answered on the port at all within the wait.
    fail lemonade "lemond did not answer $API within ${READY_WAIT}s (see /tmp/lemond.log)"
else
    MODELS=$(auth_get "$API/api/v1/models")
    WITH=$(auth_status "$API/api/v1/models")
    BODY=$(got "$API/api/v1/models")
    WITHOUT=$(status "$API/api/v1/models")
    case "$(lemonade_verdict "$WITH" "$MODELS" "$WITHOUT")" in
        PASS*) pass lemonade "$(printf '%s' "$(lemonade_verdict "$WITH" "$MODELS" "$WITHOUT")" | sed 's/^PASS //')";;
        *) fail lemonade "$(printf '%s' "$(lemonade_verdict "$WITH" "$MODELS" "$WITHOUT")" | sed 's/^FAIL //')";;
    esac
fi

# The rows below read only $MODELS, so it is chosen here for BOTH modes (engine #945): the keyed probe's answer
# when there is a key, else the keyless body - which is the list in blank mode.
MODELS=$(models_list "${MODELS:-}" "$BODY")

# Lemonade registers the onebit entries under a "user." prefix: candidate 8's hardware boot logged
# "lemond DID register user.Qwen3-0.6B-Q4_K_M-1bit". The manifest holds the bare catalogue id, so a
# plain ""$1"" match found nothing and every entry counted as missing - which is how the row ended up
# claiming the machine had no GPU. Match either form. -F, because ids contain dots that would otherwise
# be regex wildcards.
have_model() {
    printf '%s' "${MODELS:-}" | grep -qF "\"$1\"" && return 0
    printf '%s' "${MODELS:-}" | grep -qF "\"user.$1\"" && return 0
    return 1
}
# Case-insensitive sibling, for comparing a FILE name against an id. The appliance registers a .gguf under
# the shipped catalogue id, which is lower-cased (05onboard-data: name[:-5].lower() + "-1bit"), while the file
# on the partition keeps the model's own spelling - so on the 2026-11-02 board boot
# /data/models/Qwen3-0.6B-Q4_K_M.gguf WAS registered and served as qwen3-0.6b-q4_k_m-1bit, and this row
# failed it with a case-sensitive grep. The row still asks the same question (does Lemonade list this file);
# it just no longer answers it by spelling.
have_model_ci() {
    printf '%s' "${MODELS:-}" | grep -qiF "$1" && return 0
    return 1
}
GGUF=$(ls /data/models/*.gguf 2>/dev/null | head -1)
GGUF_NAME=$(basename "${GGUF:-none}" .gguf)

# ── the onebit entries, against the manifest the build wrote from the shipped catalog ───────────
MAN=/etc/1bit/onebit-models.txt
if [ -z "${MODELS:-}" ]; then
    fail models "Lemonade did not answer, so the model list cannot be checked"
elif [ ! -f "$MAN" ] && ! ( [ -e /dev/kfd ] && ls /dev/dri/renderD* >/dev/null 2>&1 ) && ! ls /dev/accel/accel* >/dev/null 2>&1; then
    CAT=$LEMDIR/bin/resources/server_models.json
    WANT_HRX=$(grep -oE '"recipe"[[:space:]]*:[[:space:]]*"onebit"' "$CAT" 2>/dev/null | wc -l)
    WANT_NPU=$(grep -oE '"onebit_backend"[[:space:]]*:[[:space:]]*"npu"' "$CAT" 2>/dev/null | wc -l)
    skip models "no GPU or NPU here, so Lemonade hides the onebit entries ($WANT_HRX HRX + $WANT_NPU NPU in the catalog; $MAN records the shipped subset when the build writes it)"
elif [ ! -f "$MAN" ]; then
    fail models "$MAN is missing from the image (the build writes it from server_models.json)"
else
    HRX_WANT=$(grep -c '^hrx ' "$MAN")
    NPU_WANT=$(grep -c '^npu ' "$MAN")
    HRX_GOT=0; NPU_GOT=0; MISSING=
    while read -r kind id; do
        [ -n "${id:-}" ] || continue
        if have_model "$id"; then
            [ "$kind" = hrx ] && HRX_GOT=$((HRX_GOT + 1)) || NPU_GOT=$((NPU_GOT + 1))
        else
            MISSING="$MISSING $id"
        fi
    done < "$MAN"
    # Decide from the HARDWARE, not from whether the count happened to be zero. On candidate 8's hardware
    # boot this row said "the machine has no AMD GPU or NPU ... Lemonade hides them here" on a box with a
    # Radeon 8060S: two bugs made that happen. First, $MODE is LIVE/INSTALLED while the manifest this build
    # writes says "mode=live" / "mode=installed", so the mismatch test was always true - a case difference,
    # invisible and permanent. Second, the skip was gated on HRX_GOT = 0, so any failure to match a single
    # id was reported as "this machine has no GPU" instead of as a count. Now: a machine with a device never
    # gets the no-hardware skip (it gets a PASS or a count), and the mode comparison is case-folded.
    man_mode=$(sed -n 's/^mode=//p' "$MAN" 2>/dev/null | head -1 | tr '[:lower:]' '[:upper:]')
    have_gpu=0
    [ -e /dev/kfd ] && ls /dev/dri/renderD* >/dev/null 2>&1 && have_gpu=1
    have_npu=0
    ls /dev/accel/accel* >/dev/null 2>&1 && have_npu=1
    # "listed by Lemonade" means LISTED AND DOWNLOADED, not "known". On candidate 10's stick this row
    # reported "0/22 HRX and 0/4 NPU listed" and looked like a build defect, while every id was in the
    # catalogue the image ships: the stick simply carries one model, so Lemonade offered only that one.
    # The question this row can actually answer on any machine is whether the manifest and the shipped
    # catalogue agree; how many are downloaded is context, and chat-hrx is the row that proves serving.
    CAT=$LEMDIR/bin/resources/server_models.json
    HRX_REG=0; NPU_REG=0; NOTCAT=
    while read -r kind id; do
        [ -n "${id:-}" ] || continue
        if grep -qF "\"$id\"" "$CAT" 2>/dev/null; then
            [ "$kind" = hrx ] && HRX_REG=$((HRX_REG + 1)) || NPU_REG=$((NPU_REG + 1))
        else
            NOTCAT="$NOTCAT $id"
        fi
    done < "$MAN"
    SERVED="$HRX_GOT HRX + $NPU_GOT NPU downloaded"
    if [ -n "$NOTCAT" ]; then
        fail models "the manifest names ids the shipped catalogue ($CAT) does not contain:$NOTCAT"
    elif [ "$HRX_REG" = "$HRX_WANT" ] && [ "$NPU_REG" = "$NPU_WANT" ]; then
        pass models "$HRX_REG HRX and $NPU_REG NPU onebit entries are in the shipped catalogue ($SERVED here)"
    elif [ "$have_gpu" = 0 ] && [ "$have_npu" = 0 ]; then
        skip models "this machine has no AMD GPU or NPU, so Lemonade hides the onebit entries ($HRX_WANT HRX + $NPU_WANT NPU are registered in $MAN)"
    elif [ "${man_mode:-}" != "$MODE" ] && [ "$HRX_REG" = 0 ]; then
        skip models "a $MODE boot lists no onebit entries; the manifest records the ${man_mode:-<unknown>} set ($HRX_WANT HRX + $NPU_WANT NPU): checked in the registry by vmtest.sh"
    else
        fail models "$HRX_REG/$HRX_WANT HRX and $NPU_REG/$NPU_WANT NPU entries found in the shipped catalogue; not in it:$NOTCAT"
    fi
fi

# ── the NPU's idle eviction, from the recipe options the boot step writes (engine#3437) ──────────────────────────
# 23 Nov (strixhalo, v2026.48): Qwen3-0.6B-NPU-1bit was loaded from the web UI at 21:50Z, answered one chat, and held
# the NPU for 1 h 54 min until an unload-all. Lemonade ships idle eviction OFF (resources/defaults.json
# "auto_evict": false) and eviction_engine.cpp:84-91 skips a model unless its recipe options carry auto_evict: true,
# so the per-model 300 s timeout was never consulted. The v3 appliance's 10lemonade runs 1bit-npu-idle-evict before
# lemond, which writes auto_evict true + a 600 s timeout for every NPU model; this row reads that file the way lemond
# does (npu_idle_evict_verdict above). os/mini starts lemond from os/mini/init.sh and has no such step, and that image
# is the CI/VM target rather than 1bit OS, so that artifact gets a SKIP that names the gap instead of a red row - the
# 1bit OS board (and any future v3 VM) gets the PASS or the FAIL that closes engine#3437's regression.
if [ "$LEMDIR" != /opt/1bit-package ]; then
    skip npu-idle-evict "not the v3 appliance (no /opt/1bit-package here): os/mini starts lemond from os/mini/init.sh, which does not set NPU idle eviction - engine#3437's fix is os/v3/puppy's 10lemonade"
elif ! command -v python3 > /dev/null 2>&1; then
    fail npu-idle-evict "no python3 to read $CATALOG and recipe_options.json (the boot step that writes it needs python3 too)"
else
    # 10lemonade keeps Lemonade's state on the data partition and falls back to /var/lib/lemonade when there is none.
    _ie_ro=/data/lemonade/config/recipe_options.json
    if [ ! -f "$_ie_ro" ] && [ -f /var/lib/lemonade/config/recipe_options.json ]; then
        _ie_ro=/var/lib/lemonade/config/recipe_options.json
    fi
    _ie_v=$(npu_idle_evict_verdict "$CATALOG" "$(dirname "$_ie_ro")/user_models.json" "$_ie_ro")
    case "$_ie_v" in
        PASS*) pass npu-idle-evict "${_ie_v#PASS }" ;;
        SKIP*) skip npu-idle-evict "${_ie_v#SKIP }" ;;
        *) fail npu-idle-evict "${_ie_v#FAIL }" ;;
    esac
fi

# ── flm-runtime: the image's config.json flm.runtime is what the pinned fork accepts ──────────────────────────────
_fr_cfg=/data/lemonade/config/config.json
if [ ! -f "$_fr_cfg" ] && [ -f /var/lib/lemonade/config/config.json ]; then
    _fr_cfg=/var/lib/lemonade/config/config.json
fi
if [ ! -f "$_fr_cfg" ]; then
    skip flm-runtime "no Lemonade config.json on this system: nothing sets flm.runtime before first boot"
elif ! command -v python3 > /dev/null 2>&1; then
    skip flm-runtime "no python3 to read $_fr_cfg, so flm.runtime cannot be checked"
else
    _fr_v=$(flm_runtime_verdict "$_fr_cfg")
    case "$_fr_v" in
        PASS*) pass flm-runtime "${_fr_v#PASS }" ;;
        SKIP*) skip flm-runtime "${_fr_v#SKIP }" ;;
        *)     fail flm-runtime "${_fr_v#FAIL }" ;;
    esac
fi

# ── loom-extra-bundle: moved Loom bundles under extra_models_dir are in the layout the fork reads ─────────────────
_lb_cfg=/data/lemonade/config/config.json
if [ ! -f "$_lb_cfg" ] && [ -f /var/lib/lemonade/config/config.json ]; then
    _lb_cfg=/var/lib/lemonade/config/config.json
fi
if [ ! -f "$_lb_cfg" ]; then
    skip loom-extra-bundle "no Lemonade config.json on this system: nothing sets extra_models_dir"
elif ! command -v python3 > /dev/null 2>&1; then
    skip loom-extra-bundle "no python3 to read $_lb_cfg, so extra_models_dir and moved Loom bundles cannot be checked"
else
    _lb_extra=$(python3 -I - "$_lb_cfg" <<'PY'
import json, sys
try:
    with open(sys.argv[1]) as f: d = json.load(f)
    v = d.get("extra_models_dir", "") if isinstance(d, dict) else ""
except Exception:
    v = ""
print(v if isinstance(v, str) else "")
PY
)
    if [ -z "$_lb_extra" ]; then
        skip loom-extra-bundle "extra_models_dir is not set in $_lb_cfg: the appliance stages Loom cards in /data/loom-cards, outside extra_models_dir"
    elif [ ! -d "$_lb_extra" ]; then
        skip loom-extra-bundle "extra_models_dir=$_lb_extra does not exist on this system: no moved Loom bundle there"
    else
        _lb_v=$(loom_extra_bundle_verdict "$_lb_extra")
        case "$_lb_v" in
            PASS*) pass loom-extra-bundle "${_lb_v#PASS }" ;;
            SKIP*) skip loom-extra-bundle "${_lb_v#SKIP }" ;;
            *)     fail loom-extra-bundle "${_lb_v#FAIL }" ;;
        esac
    fi
fi
# Three different situations used to share one message. On candidate 10's first hardware run the gguf row
# said "no /data/models/*.gguf on the data partition" while `ls /data/models/*.gguf` plainly found the
# file: the row never looked at the partition at all. It took this else branch because $MODELS was empty -
# Lemonade's list had come back 401 with a stale key - so a missing model list was reported as a missing
# file, and the person reading it went looking at the data partition instead of the key.
if [ "$GGUF_NAME" = none ]; then
    skip gguf "no /data/models/*.gguf on the data partition"
elif [ -z "${MODELS:-}" ]; then
    skip gguf "'$GGUF_NAME.gguf' is on the data partition, but Lemonade listed no models, so it cannot be checked (see the lemonade row)"
elif [ ! -e /dev/kfd ] && ! ls /dev/accel/accel* > /dev/null 2>&1; then
    # The file is on the partition and the registry names it, but Lemonade hides every onebit entry on a
    # machine with no AMD GPU and no NPU - so "not listed" here says nothing about the image. Measured in
    # QEMU (cycle 12): /api/v1/models carried no onebit id at all on a VM, while the same image on the
    # board lists the model. Same hardware test the gpu/npu/models rows use.
    skip gguf "'$GGUF_NAME.gguf' is on the data partition; this machine has no GPU or NPU, so Lemonade hides the onebit entries that would list it"
elif have_model_ci "$GGUF_NAME"; then
    # the local registry names a GGUF <name>-1bit (os/mini/init.sh and /etc/init.d/05onboard-data both do,
    # the appliance under the catalogue's lower-cased id), and llama.cpp lists the bare name; either answer
    # means Lemonade knows this file
    pass gguf "the stick's own model '$GGUF_NAME' is listed"
else
    fail gguf "/data/models/$GGUF_NAME.gguf is on the data partition but Lemonade does not list it"
fi

# ── one chat per backend that this machine can actually run ─────────────────────────────────────
# load_model <model id>: load it FIRST through Lemonade's /api/v1/load, under a cap sized for a COLD load, and set LOAD_S
# to how long it took. A cold first load is not the answer: cl-flm's v2026.49 dry run (29 Nov) timed chat/chat-hrx out
# on Inkling-2-Mini's first load - 141 s, 47 s of it the Loom route's sha256 match of the 17.6 GB GGUF (#3620 caches it
# only after that first time) - while the server did answer. chat-loom already loads first (LOOM_LOAD_WAIT); the chat
# rows now do too, so the answer caps (20 s, 120 s slow) measure ANSWERING and a hung answer still fails the row.
# CHAT_LOAD_WAIT overrides the 900 s cap. A load that fails or is refused is reported by the chat that follows, with the
# load's HTTP status (LOAD_HTTP; curl only - wget gives none). Worst case: a load that HANGS (not fails) costs up to
# CHAT_LOAD_WAIT per row before the answer cap, so ~45 min across chat / chat-hrx / chat-npu on a wedged server - a long
# check, never a hung one; the row lines say where the time went (review cl-nvfp4 on #3672).
load_model() {
    LOAD_S=; LOAD_HTTP=; _lt0=$(date +%s)
    if command -v curl > /dev/null 2>&1; then
        LOAD_HTTP=$(curl -s -m "${CHAT_LOAD_WAIT:-900}" -o /dev/null -w '%{http_code}' -X POST ${KEY:+-H "Authorization: Bearer $KEY"} \
             -H 'Content-Type: application/json' -d "{\"model_name\":\"$1\"}" "$API/api/v1/load" 2> /dev/null)
    else
        wget -q -T "${CHAT_LOAD_WAIT:-900}" -t 1 -O /dev/null --header='Content-Type: application/json' \
             ${KEY:+--header="Authorization: Bearer $KEY"} --post-data="{\"model_name\":\"$1\"}" "$API/api/v1/load" 2> /dev/null
    fi
    LOAD_S=$(( $(date +%s) - _lt0 ))
}
chat() {   # chat <model id> [slow] [max tokens, default 48] -> sets ANSWER, TPS and LOAD_S (the model is loaded first: load_model)
    ANSWER=; TPS=
    load_model "$1"
    R=$(auth_post "{\"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"/no_think Reply with exactly: 1BIT OK\"}],\"max_tokens\":${3:-48},\"temperature\":0}" \
        "$API/api/v1/chat/completions" "${2:-}")
    case "$R" in
        *'"content"'*)
            # choices[0].message.content from the JSON (never reasoning_content; review cl-hf on #3686), else the old sed
            ANSWER=$(printf '%s' "$R" | python3 -I -c 'import json, sys
try: print(json.load(sys.stdin)["choices"][0]["message"].get("content") or "")
except Exception: sys.exit(1)' 2> /dev/null) ||
                ANSWER=$(printf '%s' "$R" | sed -n 's/.*"content":"\([^"]*\)".*/\1/p' | head -1)
            TPS=$(printf '%s' "$R" | sed -n 's/.*"predicted_per_second":\([0-9.]*\).*/\1/p' | head -1) ;;
        *) ANSWER="no answer: $(printf '%s' "${R:-}" | head -c 120)" ;;
    esac
}
pick() { printf '%s' "${MODELS:-}" | tr '{' '\n' | sed -n "s/.*\"id\":\"\($1\)\".*/\1/p" | head -1; }
# The ids Lemonade has already downloaded, one per line. The model object carries "downloaded": true|false,
# and the entries that are false would have to be pulled from the Hub before they can answer - so a chat row
# that picked one would either download 400 MB during a gate or fail offline on a machine with no network.
# /v1/models defaults to show_all=false, i.e. exactly this list; /api/v1/models carries the same records.
# Falls back to pick() when nothing matches (an older Lemonade without the flag reads as "none downloaded").
listed() {   # <ere over the id>
    printf '%s' "${MODELS:-}" | tr '{' '\n' |
        grep -E '"downloaded"[[:space:]]*:[[:space:]]*true' |
        sed -n "s/.*\"id\"[[:space:]]*:[[:space:]]*\"\($1\)\".*/\1/p"
}

# the model: chat_pick (a downloaded chat model, plain before reasoning, smallest first), else the first one listed
_cpk=$(printf '%s' "${MODELS:-}" | chat_pick)
VMODEL=${_cpk% *}; _cpkind=${_cpk##* }
[ -n "$VMODEL" ] || { VMODEL=$(pick '[^"]*'); _cpkind=plain; }
if [ -n "$VMODEL" ]; then
    _cmt=48; [ "$_cpkind" = reasoning ] && _cmt=512   # a reasoning model thinks first: 48 tokens were all thinking (rc2)
    chat "$VMODEL" '' "$_cmt"
    case "$(chat_verdict "$ANSWER")" in
        PASS*) pass chat "$VMODEL answered \"$ANSWER\"${TPS:+ at ${TPS} tok/s} (loaded in ${LOAD_S} s)" ;;
        *)     fail chat "$VMODEL did not answer 1BIT OK (got: ${ANSWER:-nothing}; its load took ${LOAD_S} s${LOAD_HTTP:+, HTTP $LOAD_HTTP})" ;;
    esac
else
    skip chat "Lemonade lists no model this machine can run"
fi
# ── the HRX runtime itself, before any chat row that depends on it ─────────────────────────────
# A chat-hrx failure is useless on its own: it says an entry did not answer, not whether the runtime
# below it registered a device at all. Candidate 5 shipped an HRX runtime from before the pin that
# carries HRX_ALLOW_NO_SVM, so it registered no HRX0 while every other row stayed green - the engine
# sets HSA_USE_SVM=0 on a CWSR-on kernel and needs that gate to still see the device. This row asks
# llama-server directly, which is the smallest question with a yes/no answer.
# The same device test the gpu row uses: /dev/kfd alone is not enough. In the QEMU gate /dev/kfd is
# present but /dev/dri/renderD* is not, so a guard on /dev/kfd alone runs this row on a machine with no
# usable GPU, gets an honest "no device", and FAILS a candidate that is fine - a false FAIL in the row
# written to prevent false results. Require both, exactly as `gpu` does.
if [ -e /dev/kfd ] && ls /dev/dri/renderD* >/dev/null 2>&1; then
    LSRV=${ONEBIT_HRX_LLAMA_SERVER:-/opt/1bit-llama/llama-server}
    if [ ! -x "$LSRV" ]; then
        fail hrx-device "no llama-server at $LSRV"
    else
        # The runtime resolves libhsa through IREE_HAL_AMDGPU_LIBHSA_PATH (iree/.../util/libhsa.c) -
        # that is the only libhsa knob in libggml-hrx/libhrx, and init.sh exports it from
        # /etc/1bit/libhsa. Set the same variable here so this row tests the runtime the engine
        # actually loads, not whatever the loader would find first. It accepts a directory or an exact
        # library path; /etc/1bit/libhsa holds the exact path, which is passed through unchanged.
        if [ -z "${IREE_HAL_AMDGPU_LIBHSA_PATH:-}" ] && [ -r /etc/1bit/libhsa ]; then
            HRXLIB=$(cat /etc/1bit/libhsa 2>/dev/null)
            [ -n "$HRXLIB" ] && export IREE_HAL_AMDGPU_LIBHSA_PATH="$HRXLIB"
        fi
        # Cycle 14, measured on the cycle-13 board: this row printed "no HRX0 listed ... (Available devices: (none))",
        # which reads as a GPU fault. The GPU was fine. The appliance names the runtime in /etc/1bit/libhsa.env as
        # ONEBIT_HRX_LIBHSA - a build-time CMake name that no code reads from the environment - and ships that runtime
        # ALONE, with five NEEDED libraries missing, so the dlopen fails whoever names it. So: take the path from either
        # file and either key, then ask the loader whether the file can be loaded BEFORE asking llama-server for devices,
        # and give the two failures different words.
        if [ -z "${IREE_HAL_AMDGPU_LIBHSA_PATH:-}" ] && [ -r /etc/1bit/libhsa.env ]; then
            HRXLIB=$(sed -n 's/^IREE_HAL_AMDGPU_LIBHSA_PATH=//p;s/^ONEBIT_HRX_LIBHSA=//p' /etc/1bit/libhsa.env 2>/dev/null | head -1)
            [ -n "$HRXLIB" ] && export IREE_HAL_AMDGPU_LIBHSA_PATH="$HRXLIB"
        fi
        # A runtime that LOADS is not a runtime that initialises: libhsa can be present and still lack a symbol the
        # backend needs (`hsa_amd_queue_create`, measured on a distro ROCr), and ldd cannot see that - it resolves NEEDED
        # libraries, never symbols. So the row is told the reason by the backend's own log line, and repeating it is the
        # difference between "no HRX0 listed" (which reads as a GPU fault) and "the HRX runtime did not initialise:
        # NOT_FOUND: symbol 'hsa_amd_queue_create' not found" (engine#1766).
        hrx_init_reason() {
            printf '%s\n' "$1" | grep -m1 'hrx_gpu_initialize(0) failed:' | sed 's/.*failed: *//'
        }
        HRXUNLOADABLE=
        if [ -n "${IREE_HAL_AMDGPU_LIBHSA_PATH:-}" ]; then
            # ldd where it exists (it lists EVERY missing library); the loader itself where it does not - and the loader
            # refuses a library with missing dependencies without printing any "=> not found" line at all:
            #   <path>: error while loading shared libraries: librocm_sysdeps_elf.so.1: cannot open shared object file
            # so both shapes are read here. (Measured on the cycle-13 runtime: the loader form is the only one it gives.)
            if command -v ldd > /dev/null 2>&1; then HRXLOAD=$(ldd "$IREE_HAL_AMDGPU_LIBHSA_PATH" 2>&1)
            else HRXLOAD=$(/lib64/ld-linux-x86-64.so.2 --list "$IREE_HAL_AMDGPU_LIBHSA_PATH" 2>&1); fi
            HRXMISS=$(printf '%s\n' "$HRXLOAD" | sed -n 's/^[[:space:]]*\([^[:space:]]*\)[[:space:]]*=>[[:space:]]*not found.*/\1/p; s/.*error while loading shared libraries: \([^:]*\):.*/\1/p' | sort -u | tr '\n' ' ')
            if [ -n "$HRXMISS" ]; then
                fail hrx-device "the HRX runtime $IREE_HAL_AMDGPU_LIBHSA_PATH cannot be dlopened: it needs ${HRXMISS}- the image must ship them flat beside it (os/mini/mkimage.sh does), so this is a wiring defect, not a GPU one"
                HRXUNLOADABLE=1
            fi
        fi
        if [ -n "$HRXUNLOADABLE" ]; then
            :   # already reported above, with the cause; do not ask llama-server and blame the device
        else
            # --list-devices prints the devices ggml can see; an HRX backend that registered appears as
            # "HRX0: <name>". Capture both streams: a runtime that refuses prints its INCOMPATIBLE line
            # on stderr and that text is the diagnostic.
            LD=$(timeout 120 "$LSRV" --list-devices 2>&1)
            # A device that registered but says INCOMPATIBLE still prints "HRX0: INCOMPATIBLE (...)", so it
            # must be rejected BEFORE the match is accepted - otherwise this row passes on the exact failure
            # it exists to catch (candidate 5 printed HRX0: INCOMPATIBLE and had no usable device).
            HRXDEV=$(printf '%s\n' "$LD" | sed -n 's/^[[:space:]]*\(HRX[0-9][0-9]*\): *\(.*\)$/\1: \2/p' | grep -vi 'INCOMPATIBLE' | head -1)
            if [ -n "$HRXDEV" ]; then
                pass hrx-device "$HRXDEV"
            elif printf '%s' "$LD" | grep -qi "INCOMPATIBLE\|only systems with SVM"; then
                fail hrx-device "no HRX0 listed: $(printf '%s\n' "$LD" | grep -i 'INCOMPATIBLE\|only systems with SVM' | head -1)"
            else
                HRXREASON=$(hrx_init_reason "$LD")
                if [ -n "$HRXREASON" ]; then
                    fail hrx-device "the HRX runtime did not initialise: $HRXREASON (it loaded, so this is not a missing library; a symbol or config the runtime needs is absent)"
                else
                    fail hrx-device "no HRX0 listed by $LSRV (${LD:+$(printf '%s' "$LD" | tr '\n' ' ' | cut -c1-120)})"
                fi
            fi
        fi
    fi
else
    skip hrx-device "no /dev/kfd or no /dev/dri/renderD*: this machine has no AMD GPU, so no HRX device can register"
fi

# A downloaded entry first, and never an NPU one for the HRX row: the ids say which backend they are for
# ("-NPU-1bit"), and a machine can have both downloaded at once. Without this, the first "-1bit" id in the
# catalogue order was picked and the HRX row could be answered by the NPU model - a green row that proves
# nothing about the GPU path the row exists for.
# And never a model with a LOOM ROUTE (cl-flm's dry run, 29 Nov, orchestrator): `1bit serve` serves that one on loom-serve,
# so the row would be answered by Loom and prove nothing about the HRX llama-server path its name says (on strixhalo the
# first downloaded onebit entry was Inkling-2-Mini-1bit, a Loom route). A route matches by the GGUF's size, then sha256
# (app/loom_route.h): a downloaded onebit, non-NPU entry whose GGUF size is no route's is picked, the smallest first (a
# fast load). Without python3 or the route table it falls back to the old pick; either way the log check below FAILs a
# chat that serve routed to loom-serve.
hrx_pick() { command -v python3 > /dev/null 2>&1 && printf '%s' "${MODELS:-}" | python3 -I -c '
import json, os, sys, glob
try: d = json.load(sys.stdin)
except Exception: sys.exit(0)
ms = d.get("data", d) if isinstance(d, dict) else d
try: sizes = {r["match"].get("gguf_size") for r in json.load(open(sys.argv[1]))["routes"]}
except Exception: sizes = None
hf = sys.argv[2]; best = None
for e in ms if isinstance(ms, list) else []:
    i = e.get("id", ""); ck = e.get("checkpoint", "")
    if not i.endswith("-1bit") or "npu" in i.lower() or e.get("downloaded") is not True or ":" not in ck: continue
    repo, fn = ck.split(":", 1)
    fs = glob.glob(os.path.join(hf, "hub", "models--" + repo.replace("/", "--"), "snapshots", "*", fn))
    if not fs or sizes is None: continue
    sz = os.path.getsize(fs[0])
    if sz in sizes: continue
    if best is None or sz < best[0]: best = (sz, i)
print(best[1] if best else "")' "$_hrt" "$_hhf" 2> /dev/null; }   # prints the no-route pick, or nothing
_hrt=/opt/1bit-package/1bit/config/loom-routes.json
_hhf=${HF_HOME:-$([ -d /data/lemonade ] && echo /data/lemonade/huggingface || echo /var/lib/lemonade/huggingface)}
HRX=$(hrx_pick)
# --fetch and every downloaded onebit model has a Loom route (a fresh stick that pulled Inkling): pull the SMALLEST
# catalogue onebit, non-NPU entry that is no route - by the catalogue's size (GB) against the routes' sizes, within 2 %, as
# the file does not exist yet - then pick again (review cl-lb on #3679). The log check below still guards the answer.
_hnr=
if [ -z "$HRX" ] && [ -r "$_hrt" ] && command -v python3 > /dev/null 2>&1; then
    _hnr=1
    if [ -n "$FETCH" ]; then
        _hpull=$(printf '%s' "${MODELS:-}" | python3 -I -c '
import json, sys
d = json.load(sys.stdin); ms = d.get("data", d) if isinstance(d, dict) else d
gb = [r["match"].get("gguf_size", 0) / 1e9 for r in json.load(open(sys.argv[1]))["routes"]]
c = [(e.get("size") or 1e9, e["id"]) for e in ms if e.get("id", "").endswith("-1bit") and "npu" not in e["id"].lower()
     and e.get("recipe") == "onebit" and not any(abs((e.get("size") or 0) - g) <= 0.02 * g for g in gb)]
print(min(c)[1] if c else "")' "$_hrt" 2> /dev/null)
        _hlc=$(command -v lemonade 2> /dev/null); [ -n "$_hlc" ] || _hlc=/opt/1bit-package/bin/lemonade
        if [ -n "$_hpull" ] && [ -x "$_hlc" ]; then
            say "info  fetch : chat-hrx: every downloaded onebit model has a Loom route; pulling $_hpull (no route)"
            if [ -n "$KEY" ]; then LEMONADE_API_KEY=$KEY "$_hlc" --port "$PORT" pull "$_hpull" > /dev/null 2>&1; else "$_hlc" --port "$PORT" pull "$_hpull" > /dev/null 2>&1; fi
            MODELS=$(got ${KEY:+--header="Authorization: Bearer $KEY"} "$API/api/v1/models" 2> /dev/null || printf '%s' "$MODELS")
            HRX=$(hrx_pick)
        fi
    fi
fi
[ -n "$HRX" ] || [ -n "$_hnr" ] || HRX=$(listed '[^"]*-1bit' | grep -vi 'npu' | head -1)
[ -n "$HRX" ] || [ -n "$_hnr" ] || HRX=$(pick '[^"]*-1bit')
if [ -e /dev/kfd ] && [ -z "$HRX" ] && [ -n "$_hnr" ]; then
    skip chat-hrx "every downloaded onebit model has a Loom route, so none can test the HRX llama-server path (--fetch pulls one with no route)"
elif [ -e /dev/kfd ] && [ -n "$HRX" ]; then
    # slow: the first HRX call compiles Loom kernels (see got_slow)
    _hoff=$(wc -c < "${ONEBIT_LEMOND_LOG:-/var/log/lemond-onebit.log}" 2> /dev/null || echo 0)
    chat "$HRX" slow
    # serve's own word on where it went: a Loom route line for this chat means the HRX llama-server path was NOT tested
    _hloom=$(tail -c +$((_hoff + 1)) "${ONEBIT_LEMOND_LOG:-/var/log/lemond-onebit.log}" 2> /dev/null | grep -a -m1 -E -- '-> loom-serve card | on loom \(')
    if [ -n "$_hloom" ]; then fail chat-hrx "$HRX was served by loom-serve, not the HRX llama-server this row tests: $(printf '%s' "$_hloom" | cut -c1-140)"
    elif [ -n "$TPS" ]; then pass chat-hrx "$HRX (onebit, HRX llama-server) answered \"$ANSWER\" at ${TPS} tok/s (loaded in ${LOAD_S} s)"
    else fail chat-hrx "$HRX (onebit, HRX) did not answer ($ANSWER; its load took ${LOAD_S} s${LOAD_HTTP:+, HTTP $LOAD_HTTP})"; fi
elif [ ! -e /dev/kfd ]; then
    skip chat-hrx "no /dev/kfd: this machine has no AMD GPU, so no HRX entry can run"
else
    skip chat-hrx "no onebit HRX entry is listed by Lemonade, so there is nothing to ask"
fi

# ── chat-loom: one model on the Loom route, proved by serve's own log (engine#3350 rc1) ─────────────────────────
# The rc1 test build exists to serve Inkling-2-Mini on loom-serve. `1bit serve` falls back to the llama.cpp route when
# the card is not usable (and that answers too), so the row reads the Lemonade log lines written DURING it and counts the
# loom-serve processes while the model is loaded (loom_verdict). --fetch pulls the model (about 17.6 GB, ~48 GB RAM
# with the chat preset). The model is unloaded after. ONEBIT_CHECK_LOOM_MODEL / ONEBIT_LEMOND_LOG override.
# The row asks "17*23" and wants 391: right for the default (Inkling-2-Mini) and for every route model measured on
# 28 Nov EXCEPT Qwen3-4B-Instruct-2507-1bit, whose own greedy answer at Q4_K_M is 401 - on the Loom route AND on
# llama.cpp's CPU path with the same GGUF (engine#3618). Pointing ONEBIT_CHECK_LOOM_MODEL at that model FAILs this row on
# the model's arithmetic, not on Loom; pick another route model to override with.
LOOM_MODEL=${ONEBIT_CHECK_LOOM_MODEL:-Inkling-2-Mini-1bit}
LEMLOG=${ONEBIT_LEMOND_LOG:-/var/log/lemond-onebit.log}
_lg=0; [ -e /dev/kfd ] && ls /dev/dri/renderD* > /dev/null 2>&1 && _lg=1
_ls=absent _lr= _ll= _lp=0
if [ "$_lg" = 1 ]; then
    if listed "$LOOM_MODEL" | grep -qx "$LOOM_MODEL"; then _ls=listed
    elif [ -n "$FETCH" ]; then
        _lc=$(command -v lemonade 2> /dev/null); [ -n "$_lc" ] || _lc=/opt/1bit-package/bin/lemonade
        if [ ! -x "$_lc" ]; then _ls="fetchfail:no lemonade CLI on this image"
        else
            _t0=$(date +%s)
            if [ -n "$KEY" ]; then LEMONADE_API_KEY=$KEY "$_lc" --port "$PORT" pull "$LOOM_MODEL" > /tmp/1bit-loom-pull.$$ 2>&1
            else "$_lc" --port "$PORT" pull "$LOOM_MODEL" > /tmp/1bit-loom-pull.$$ 2>&1; fi
            _prc=$?
            if [ "$_prc" = 0 ]; then _ls=listed; say "info  fetch : pulled $LOOM_MODEL for chat-loom in $(( $(date +%s) - _t0 )) s"
            else _ls="fetchfail:lemonade pull exited $_prc: $(tail -n 1 /tmp/1bit-loom-pull.$$ 2> /dev/null)"; fi
            rm -f /tmp/1bit-loom-pull.$$
        fi
    fi
fi
# a card's companion weights (a second repository its lock pins, e.g. the native Inkling card's MXFP8 experts) are not in
# Lemonade's pull; fetch them now, before the load, as 10lemonade's watcher would within 5 minutes - and say so when one
# is still missing, so a load failure names its cause
_lcm=
if [ "$_ls" = listed ] && [ -x /usr/local/bin/1bit-loom-companions ]; then
    # the cache 10lemonade gave Lemonade: $HF_HOME, else /data/lemonade/huggingface (installed), else the live stick's
    _lhf=${HF_HOME:-}; [ -n "$_lhf" ] || { [ -d /data/lemonade ] && _lhf=/data/lemonade/huggingface || _lhf=/var/lib/lemonade/huggingface; }
    /usr/local/bin/1bit-loom-companions --once /opt/1bit-package/loom-cards "$_lhf" > /tmp/1bit-loom-comp.$$ 2>&1 || true
    sed 's/^/info  loom  : /' /tmp/1bit-loom-comp.$$ | head -5
    /usr/local/bin/1bit-loom-companions --status /opt/1bit-package/loom-cards "$_lhf" > /tmp/1bit-loom-comp.$$ 2>&1 || _lcm=$(grep MISSING /tmp/1bit-loom-comp.$$ | head -2 | tr '\n' ' ')
    rm -f /tmp/1bit-loom-comp.$$
fi
if [ "$_ls" = listed ]; then
    _off=$(wc -c < "$LEMLOG" 2> /dev/null || echo 0)
    # load FIRST, with a long cap: the rc1 board run (24 Nov) took 153 s to load Inkling (45 s hashing the 17.6 GB GGUF
    # for the route match, then loom-serve), the chat's own cap ran out first, the row read the log before serve said
    # where it routed, and the next row's model evicted Inkling from Lemonade's one llm slot
    _lt0=$(date +%s)
    if command -v curl > /dev/null 2>&1; then
        curl -s -m "${LOOM_LOAD_WAIT:-900}" -X POST ${KEY:+-H "Authorization: Bearer $KEY"} -H 'Content-Type: application/json' \
             -d "{\"model_name\":\"$LOOM_MODEL\"}" "$API/api/v1/load" > /dev/null 2>&1
    else
        wget -q -T "${LOOM_LOAD_WAIT:-900}" -t 1 -O /dev/null --header='Content-Type: application/json' \
             --post-data="{\"model_name\":\"$LOOM_MODEL\"}" "$API/api/v1/load" 2> /dev/null
    fi
    say "info  loom  : $LOOM_MODEL loaded in $(( $(date +%s) - _lt0 )) s"
    _lr=$(auth_post "{\"model\":\"$LOOM_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 * 23? Reply with the number only.\"}],\"max_tokens\":1024,\"temperature\":0}" \
          "$API/api/v1/chat/completions" slow)
    _lp=$(pgrep -f '/loom-serve' 2> /dev/null | wc -l)
    _ll=$(tail -c +$((_off + 1)) "$LEMLOG" 2> /dev/null | grep -a -E '1bit serve: loom route|1bit serve: .* on loom \(')
    got --header='Content-Type: application/json' --post-data="{\"model_name\":\"$LOOM_MODEL\"}" "$API/api/v1/unload" > /dev/null 2>&1
fi
_lv=$(loom_verdict "$_lg" "$_ls" "$_lr" "$_ll" "$_lp")
case "$_lv" in FAIL*) [ -n "$_lcm" ] && _lv="$_lv (a card companion is MISSING: $_lcm- 1bit-loom-companions --status)" ;; esac
case "$_lv" in
    PASS*) pass chat-loom "${_lv#PASS }" ;;
    SKIP*) skip chat-loom "${_lv#SKIP }" ;;
    *)     fail chat-loom "${_lv#FAIL }" ;;
esac

# ── loom-routes: every Loom route has its card, and a downloaded route model plans loom-serve (engine#3618) ──────
# In the environment lemond gives `1bit serve` (10lemonade: ONEBIT_LOOM_CARDS, ONEBIT_LOOM_SERVE). For each route of the
# shipped table: its card must be a model.json in the cards dir (1bit-loom-cards assembles it there at boot from the
# payload's loom-cards); its GGUF is looked for in the Hugging Face cache by the route's exact size, and when found,
# `1bit serve -m <it> --device hrx --print-backend` must exit 5 ("--device loom is not a llama-server") with serve's
# "loom route <id>: ... -> loom-serve card" line - rc 0 is a llama-server plan: the fallback rc1 shipped. A 27B GGUF
# takes ~2-3 min to hash (the route matches by sha256). Runs after chat-loom, so a model --fetch pulled is counted.
_lrj=/opt/1bit-package/1bit/config/loom-routes.json
_lrc=${ONEBIT_LOOM_CARDS:-/data/loom-cards}
_lrs=${ONEBIT_LOOM_SERVE:-/opt/1bit-package/loom/loom-serve}
_lrhf=${HF_HOME:-}; [ -n "$_lrhf" ] || { [ -d /data/lemonade ] && _lrhf=/data/lemonade/huggingface || _lrhf=/var/lib/lemonade/huggingface; }
_lrb=/opt/1bit-package/1bit/1bit; [ -x "$_lrb" ] || _lrb=$(command -v 1bit 2> /dev/null)
_lrt=$(mktemp 2> /dev/null || echo /tmp/1bit-loom-routes.$$)
# --fetch: first fetch the cards' COMPANION weights (drafters, the Inkling card's MXFP8 experts: second repositories a
# lock names, which Lemonade's catalogue pull does not fetch) for every route whose model is pulled, as 10lemonade's
# watcher would within 5 minutes - measured 28 Nov on strixhalo: without them 2 downloaded routes report missing weights
if [ -n "$FETCH" ] && [ -x /usr/local/bin/1bit-loom-companions ] && [ -d /opt/1bit-package/loom-cards ]; then
    # to a file, then trimmed: piped into `head`, the fetcher was killed by SIGPIPE on its next write once it had printed
    # 8 lines - possibly mid-download, so the row then reported the companions it was still fetching as missing
    _lrco=$(mktemp 2> /dev/null || echo /tmp/1bit-loom-comp-r.$$)
    /usr/local/bin/1bit-loom-companions --once /opt/1bit-package/loom-cards "$_lrhf" > "$_lrco" 2>&1 || true
    sed 's/^/info  loom-route: companions: /' "$_lrco" | head -8
    rm -f "$_lrco"
fi
loom_routes_scan "$_lrj" "$_lrc" "$_lrs" "$_lrhf" "$_lrb" "$_lg" "$_lrt"
LR=$(loom_routes_verdict "$_lrt")
sed 's/^/info  loom-route: /' "$_lrt" | cut -c1-200
rm -f "$_lrt"
case "$LR" in
    PASS*) pass loom-routes "${LR#PASS }" ;;
    SKIP*) skip loom-routes "${LR#SKIP }" ;;
    *)     fail loom-routes "${LR#FAIL }" ;;
esac
# ── no account keeps a base image's default password (the save layer's shadow copy outlives the image's fix) ─────────
if [ -r /etc/shadow ]; then
    _dp=
    while IFS=: read -r _dn _dw _drest; do
        case "$_dw" in '$'*) ;; *) continue ;; esac
        _dh=$(printf '%s' "$_dw" | sha256sum | cut -c1-64)
        for _dk in $DEFAULT_PW_SHA256; do [ "$_dh" = "$_dk" ] && _dp="${_dp:+$_dp }$_dn"; done
    done < /etc/shadow
    _dv=$(default_passwords_verdict "$_dp")
else
    _dv=$(default_passwords_verdict UNREADABLE)
fi
unset _dw _dh
case "$_dv" in PASS*) pass default-passwords "${_dv#PASS }" ;; *) fail default-passwords "${_dv#FAIL }" ;; esac
_am=MISSING; [ -s /var/lib/1bit/accounts-merge.status ] && _am=$(tail -1 /var/lib/1bit/accounts-merge.status)
_av=$(account_merge_verdict "$_am")
case "$_av" in PASS*) pass account-merge "${_av#PASS }" ;; SKIP*) skip account-merge "${_av#SKIP }" ;; *) fail account-merge "${_av#FAIL }" ;; esac

# ── the in-system updater (OS updater U7): its pieces are in the image, and it can ask ──────────────────────────────
_ut_in=0; [ -e /data/.installed ] && _ut_in=1
_ut_up=0; _ub=$(command -v 1bit-update 2> /dev/null || echo /usr/local/bin/1bit-update)
[ -r "$_ub" ] && grep -q -- '--latest)' "$_ub" && grep -q -- '--check)' "$_ub" && _ut_up=1
_ut_st=1; [ -r /usr/lib/1bit/release_sign.py ] && python3 -I /usr/lib/1bit/release_sign.py --self-test > /dev/null 2>&1 && _ut_st=0
_ut_ph=$(release_pub_key_sha /etc/1bit/release-pub)
_uv=$(update_tools_verdict "$_ut_in" "$_ut_up" "$_ut_st" "$_ut_ph")
case "$_uv" in PASS*) pass update-tools "${_uv#PASS }" ;; *) fail update-tools "${_uv#FAIL }" ;; esac
if [ "$_ut_up" = 1 ]; then
    _uv=$(update_check_verdict "$("$_ub" --check 2>&1)")
    case "$_uv" in PASS*) pass update-check "${_uv#PASS }" ;; SKIP*) skip update-check "${_uv#SKIP }" ;; *) fail update-check "${_uv#FAIL }" ;; esac
else
    skip update-check "this image's 1bit-update has no --check (update-tools says why)"
fi
NPU=$(listed '[^"]*-1bit' | grep -i 'npu' | head -1)
[ -n "$NPU" ] || NPU=$(pick '[^"]*-NPU-1bit')
if ls /dev/accel/accel* >/dev/null 2>&1 && [ -n "$NPU" ]; then
    npu_note chat-npu
    chat "$NPU"
    if [ -n "$TPS" ]; then pass chat-npu "$NPU (onebit, NPU) answered \"$ANSWER\" at ${TPS} tok/s"
    else fail chat-npu "$NPU (onebit, NPU) did not answer ($ANSWER)"; fi
elif ! ls /dev/accel/accel* >/dev/null 2>&1; then
    skip chat-npu "no /dev/accel/accel*: this machine has no NPU, so no NPU entry can run"
elif [ "${FETCH:-0}" = 1 ] && npu_fetch; then
    # engine#3959: --fetch pulls the small NPU pack, so a board run has a real NPU chat row instead of every
    # chat-npu row skipping for want of a model.
    NPU=Qwen3-0.6B-NPU-1bit
    npu_note chat-npu
    chat "$NPU"
    if [ -n "$TPS" ]; then pass chat-npu "$NPU (onebit, NPU) answered \"$ANSWER\" at ${TPS} tok/s"
    else fail chat-npu "$NPU (onebit, NPU) did not answer ($ANSWER)"; fi
elif [ "${FETCH:-0}" = 1 ]; then
    fail chat-npu "--fetch asked for Qwen3-0.6B-NPU-1bit and it could not be pulled: $NPU_FETCH_WHY"
else
    skip chat-npu "no onebit NPU entry is listed by Lemonade, so there is nothing to ask (--fetch pulls Qwen3-0.6B-NPU-1bit)"
fi

# ── NPU chat, twice: a 512-token turn, then a short prompt like the page's (engine #911) ────────
# The cycle-17 board demo lost the second turn of a chat - the page itself printed "done: 0 chunks in
# 5.9 s", Lemonade logged "Backend did not send [DONE] marker", and the kernel logged one amdxdna TDR -
# while this check's NPU row, one short question on a freshly loaded model, stayed green all evening.
# A fault that needs a long context first cannot appear in that row.
#
# The page is not a multi-turn client: index.html posts `messages: [{role: user, content: text}]`,
# the latest message only, so the demo's second turn was a SHORT PROMPT alone after a long one, on
# the same device state. That is arm A here. Arm B sends the stricter shape - the long turn's answer
# replayed as history - which the page never does, so the row covers both. dmesg's TDR line is
# counted between the arms, so a TDR during any of the three requests fails the row.
#
# The prompt is ~70 words with the answer space left open and the first turn is allowed the page's
# 512 tokens, so turn 2 starts from the context the demo had. Each request keeps got_slow's 120 s cap:
# 512 tokens is ~8 s on the 0.6B entry, and the same row runs on the 4B entry at 17 tok/s (30 s).
tdr_count() {  # the kernel's TDR lines so far; empty when the kernel log cannot be read
    _d=$(dmesg 2>/dev/null) || return 0
    [ -n "$_d" ] && printf '%s\n' "$_d" | grep -c 'aie2_legacy_tdr_detect'
    return 0
}
if ls /dev/accel/accel* >/dev/null 2>&1 && [ -n "$NPU" ]; then
    npu_note chat-npu-followup
    TDR0=$(tdr_count)
    Q_LONG='/no_think Explain in detail how tides work: the moon and the sun, the shape of ocean basins, why some coasts have two high tides a day and others one, and what an amphidromic point is'
    _post() {  # <json body> -> the reply
        auth_post "$1" "$API/api/v1/chat/completions" slow
    }
    R1=$(_post "{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":$(json_text "$Q_LONG" | sed 's/.*/"&"/')}],\"max_tokens\":512,\"temperature\":0}")
    A1=$(json_str "$R1" content)
    N1=$(json_str "$R1" completion_tokens)
    TDR1=$(tdr_count)
    # Arm A is the page's own shape: index.html posts `messages: [{role: user, content: text}]`
    # - the latest message only, no history - so the demo's second turn was a SHORT PROMPT after a
    # long one, on the same device state. Arm B is the stricter shape the web page does not send:
    # the long turn's own answer replayed as history.
    RA=$(_post "{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":\"/no_think Reply with exactly: 1BIT OK\"}],\"max_tokens\":48,\"temperature\":0}")
    TDRA=$(tdr_count)
    RB=$(_post "{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":$(json_text "$Q_LONG" | sed 's/.*/"&"/')},{\"role\":\"assistant\",\"content\":\"$(json_text "$A1")\"},{\"role\":\"user\",\"content\":\"/no_think Reply with exactly: 1BIT OK\"}],\"max_tokens\":48,\"temperature\":0}")
    TDRB=$(tdr_count)
    VA=$(followup_verdict "$R1" "$RA" "$TDR1" "$TDRA")
    VB=$(followup_verdict "$R1" "$RB" "$TDRA" "$TDRB")
    _tdrs() { if [ -n "$TDR0" ] && [ -n "$TDRB" ]; then
                  printf 'TDRs %s -> %s -> %s -> %s' "$TDR0" "$TDR1" "$TDRA" "$TDRB"
              else printf 'dmesg not readable, so the TDR count is unknown'; fi; }
    if [ -n "$TDR0" ] && [ "$TDR1" -gt "$TDR0" ]; then
        fail chat-npu-followup "$NPU: a TDR landed during the 512-token turn ($(_tdrs))"
    elif [ "${VA%% *}" != PASS ] || [ "${VB%% *}" != PASS ]; then
        fail chat-npu-followup "$NPU: short follow-up -> $VA | with history -> $VB ($(_tdrs))"
    else
        pass chat-npu-followup "$NPU answered a 512-token turn (${N1:-?} tokens), then \"$(json_str "$RA" content | cut -c1-24)\" alone (as the page sends it) and again with that turn as history ($(_tdrs))"
    fi
elif ! ls /dev/accel/accel* >/dev/null 2>&1; then
    skip chat-npu-followup "no /dev/accel/accel*: this machine has no NPU, so no NPU entry can run"
else
    skip chat-npu-followup "no onebit NPU entry is listed by Lemonade, so there is nothing to ask"
fi

# ── the first request, decided by Laya (docs/laya-first.md §7) ───────────────────────────────────
# A cold Lemonade loads no model; the first request must go through Laya's router, which classifies it
# and picks one of OUR models. The row sends one prompt per class through the Laya-first router
# (`1bit laya-first` emits that collection's policy) and reads the router's own decision back. What
# makes it a row rather than a chat test: the decision has to say Laya decided - the class's own rule,
# no fall-through to default_model, and Laya's score in the trace. A request that lands on the right
# model by accident (a deterministic rule, or the default) fails laya_verdict, because the whole point
# of the appliance's first request is who chose.
#
# The class -> model pairs below mirror config/laya-first.json. If the table changes, this row fails
# loudly instead of quietly checking yesterday's promise; the engine's `1bit laya-first --check`
# validates the table itself.
# The router's name comes from the engine itself: `1bit laya-first` prints the collection Lemonade
# registers (user.Laya-First in the shipped table). Hardcoding it here would break the row the day the
# table's name changes - and a name is not a detail, the server only registers `user.*` definitions.
LAYA_ROUTER=user.Laya-First
LAYA_BIN=
for _b in $(command -v 1bit 2>/dev/null) /opt/1bit-engine/1bit /opt/1bit/1bit /opt/1bit-package/bin/1bit; do
    [ -x "$_b" ] && { LAYA_BIN=$_b; break; }
done
if [ -n "$LAYA_BIN" ]; then
    _n=$("$LAYA_BIN" laya-first 2>/dev/null | sed -n 's/.*"model_name": *"\([^"]*\)".*/\1/p' | head -1)
    [ -n "$_n" ] && LAYA_ROUTER=$_n
fi
if ! printf '%s' "${MODELS:-}" | grep -q "\"$LAYA_ROUTER\""; then
    skip laya-auto "no $LAYA_ROUTER router is registered (it needs a Laya checkpoint - scripts/fetch-laya.sh - and the desugared policy registered: 1bit laya-first --policy FILE)"
else
    LAYA_FAILS=0
    LAYA_SEEN=
    # auth_post_watch, not auth_post: the latter spells its body as wget's `--post-data`, so on an image
    # with curl but no wget it returns nothing and every post row reads as "no answer" (measured while
    # exercising this row off the stick). This helper handles both fetchers and hands back the body.
    LAYA_BODY=/tmp/1bit-laya-body.$$
    : > "$LAYA_BODY"
    laya_probe() {  # <class> <prompt>
        _cls=$1
        _want=$(laya_class_model "$_cls")
        _body="{\"model\":\"$LAYA_ROUTER\",\"messages\":[{\"role\":\"user\",\"content\":$(json_text "$2" | sed 's/.*/"&"/')}],\"max_tokens\":16,\"temperature\":0,\"route_trace\":true}"
        _st=$(auth_post_watch "$_body" "$API/api/v1/chat/completions" "$LAYA_BODY")
        case "${_st%% *}" in
            200) ;;
            *)   printf '      %s: the router did not answer (status %s)\n' "$_cls" "${_st%% *}"
                 LAYA_FAILS=$((LAYA_FAILS + 1)); return ;;
        esac
        _v=$(laya_verdict "$(cat "$LAYA_BODY" 2>/dev/null)" "$_cls" "$_want")
        case "$_v" in
            PASS) LAYA_SEEN="$LAYA_SEEN ${_cls}->${_want}";;
            *)    printf '      %s: %s\n' "$_cls" "$_v"; LAYA_FAILS=$((LAYA_FAILS + 1));;
        esac
    }
    # one prompt per class, each short enough to answer on a cold 0.6B and unmistakable to Laya
    laya_probe short "Say hello in five words."
    laya_probe prose "Summarise what tides are and why they happen, in two sentences."
    laya_probe code "Write a Python function that reverses a linked list."
    if [ "$LAYA_FAILS" = 0 ]; then
        pass laya-auto "Laya decided all three:${LAYA_SEEN}"
    else
        fail laya-auto "$LAYA_FAILS of 3 classes were not decided by Laya (see the lines above)"
    fi
fi

# ── NPU chat the way a person uses it: after a reload, streaming, thinking on (engine #911, c21 board) ──────
# The board's green check proved nothing about the shape the release onebit page actually uses: the page
# loads the model on demand (after this check's own rows evicted it), leaves thinking ON and streams the
# reply. On the c21 board exactly that failed twice, "npu runtime: invalid call (code 614): state 8, run 0 of
# 28", inside two 200s, while every row above stayed green - and the same boot logged one amdxdna TDR. So a
# 200 is not evidence here: the body is read (stream_verdict) and the kernel log is counted.
if ls /dev/accel/accel* >/dev/null 2>&1 && [ -n "$NPU" ]; then
    npu_note chat-npu-stream
    TDRS0=$(tdr_count)
    _stream() {  # <json body> -> the whole SSE body
        got_slow --header='Content-Type: application/json' --header="Authorization: Bearer $KEY" \
            --post-data="$1" "$API/api/v1/chat/completions"
    }
    # Evict first: that is what makes the next request auto-load the model, and an auto-load is when Lemonade's
    # ctx auto-tune runs (the board's reload resolved 32768 where the rows above load at 4096).
    got --header='Content-Type: application/json' --post-data='{}' "$API/api/v1/unload" >/dev/null 2>&1
    SS1=$(_stream "{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":\"Give me the history of New Brunswick in several paragraphs.\"}],\"max_tokens\":300,\"temperature\":0.7,\"stream\":true}")
    TDRS1=$(tdr_count)
    VSS1=$(stream_verdict "$SS1" "$TDRS0" "$TDRS1")
    SS2=$(_stream "{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":\"/no_think Reply with exactly: 1BIT OK\"}],\"max_tokens\":48,\"temperature\":0,\"stream\":true}")
    TDRS2=$(tdr_count)
    VSS2=$(stream_verdict "$SS2" "$TDRS1" "$TDRS2")
    _tdrs_s() { if [ -n "$TDRS0" ] && [ -n "$TDRS2" ]; then printf 'TDRs %s -> %s -> %s' "$TDRS0" "$TDRS1" "$TDRS2"
                else printf 'dmesg not readable, so the TDR count is unknown'; fi; }
    if [ "${VSS1%% *}" != PASS ] || [ "${VSS2%% *}" != PASS ]; then
        fail chat-npu-stream "$NPU: reload + thinking on -> $VSS1 | follow-up -> $VSS2 ($(_tdrs_s))"
    else
        pass chat-npu-stream "$NPU after an evict and a reload, streaming: $VSS1; then $VSS2 ($(_tdrs_s))"
    fi
elif ! ls /dev/accel/accel* >/dev/null 2>&1; then
    skip chat-npu-stream "no /dev/accel/accel*: this machine has no NPU, so no NPU entry can run"
else
    skip chat-npu-stream "no onebit NPU entry is listed by Lemonade, so there is nothing to ask"
fi

# ── NPU length ladder: the position count a real chat reaches (cycle 23; c22 board, 4 Nov 2026) ──────────────
# The c22 board made the wedge deterministic. Fresh backend each time, temperature 0, /no_think, a long-essay
# prompt: 400 max_tokens (429 positions) answered, 480 (509) answered, and 600 - the first step that crosses 512 -
# produced `npu runtime: invalid call (code 614): state 8` plus one amdxdna TDR and a power-cycle, and both board
# chat failures that day (12:56, 13:13 AST) sat ~7 s into a thinking-on reply, at that same boundary. The image
# now ships `options amdxdna tdr_timeout_ms=15000`, so the same ladder has to answer at 1000 with no new TDR line.
# The model is unloaded before every step: a warm context would let one step hide the next.
if ls /dev/accel/accel* >/dev/null 2>&1 && [ -n "$NPU" ]; then
    npu_note chat-npu-ladder
    TDRL0=$(tdr_count)
    TDRL1=$TDRL0
    LAD_OK=
    LAD_BAD=
    for n in 400 600 1000; do
        got --header='Content-Type: application/json' --post-data='{}' "$API/api/v1/unload" > /dev/null 2>&1
        RL=$(auth_post "{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":\"/no_think Write a long essay about the history of cartography, and about what map-making changed in how people understood the world.\"}],\"max_tokens\":$n,\"temperature\":0}" "$API/api/v1/chat/completions" slow)
        AL=$(json_str "$RL" content)
        CL=$(json_str "$RL" completion_tokens)
        PL=$(json_str "$RL" prompt_tokens)
        TDRL1=$(tdr_count)
        if [ -z "$AL" ]; then
            LAD_BAD="$LAD_BAD ${n}->no-answer"
        elif [ -n "$TDRL1" ] && [ -n "$TDRL0" ] && [ "$TDRL1" -gt "$TDRL0" ]; then
            LAD_BAD="$LAD_BAD ${n}->TDR(${TDRL0}->${TDRL1})"
        else
            LAD_OK="$LAD_OK $n ok (${CL:-?} tokens${PL:+, ${PL} prompt})"
        fi
        [ -z "$LAD_BAD" ] || break
    done
    _tdrs_l() { if [ -n "$TDRL0" ] && [ -n "$TDRL1" ]; then printf 'TDRs %s -> %s' "$TDRL0" "$TDRL1"
                else printf 'dmesg not readable, so the TDR count is unknown'; fi; }
    if [ -n "$LAD_BAD" ]; then
        fail chat-npu-ladder "$NPU ladder 400/600/1000:$LAD_BAD; clean steps:$LAD_OK ($(_tdrs_l))"
    else
        pass chat-npu-ladder "$NPU answered every rung of 400/600/1000 max_tokens with a fresh backend, no TDR:$LAD_OK ($(_tdrs_l))"
    fi
elif ! ls /dev/accel/accel* >/dev/null 2>&1; then
    skip chat-npu-ladder "no /dev/accel/accel*: this machine has no NPU, so no NPU entry can run"
else
    skip chat-npu-ladder "no onebit NPU entry is listed by Lemonade, so there is nothing to ask"
fi

# ── NPU chat while the device is busy: two concurrent chats, both complete (engine#1024; c23 board, 4 Nov 2026) ──
# The c23 board refused the owner's chat with `the NPU is busy with another request` because THIS check's own
# 1000-token ladder row held the device for 14 s: the serve waited --queue-ms (5 s) and gave up. On a single-user
# appliance the second request has to queue, so a streamed 16-token chat started 1 s into a streamed 1000-token one
# must be ANSWERED, and the long one must stay whole. The refusal arrives inside a 200 on the stream path, so the
# bodies are read (queue_verdict), not the statuses.
if ls /dev/accel/accel* >/dev/null 2>&1 && [ -n "$NPU" ]; then
    TDRQ0=$(tdr_count)
    QDIR=$(mktemp -d /tmp/npu-queue.XXXXXX)
    QLONG="{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":\"/no_think Write a long essay about the history of cartography, and about what map-making changed in how people understood the world.\"}],\"max_tokens\":1000,\"temperature\":0,\"stream\":true}"
    QSHORT="{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":\"/no_think Reply with exactly: 1BIT OK\"}],\"max_tokens\":16,\"temperature\":0,\"stream\":true}"
    ( auth_post "$QLONG" "$API/api/v1/chat/completions" slow > "$QDIR/long.sse" 2>&1 ) &
    QPID=$!
    sleep 1
    QSHORT_BODY=$(auth_post "$QSHORT" "$API/api/v1/chat/completions" slow)
    wait "$QPID" 2>/dev/null
    QLONG_BODY=$(cat "$QDIR/long.sse" 2>/dev/null)
    TDRQ1=$(tdr_count)
    # Name the arm that failed: the long chat is the one in the background, so a refusal or a cut there would otherwise
    # be reported under the short one's name and cost a round trip on the board.
    case "$QLONG_BODY" in
        *'data: '[[[]DONE]*) VQ=$(queue_verdict "$QLONG_BODY" "$QSHORT_BODY" "$TDRQ0" "$TDRQ1") ;;
        *) VQ="FAIL the long (1000-token) chat, which owns the device, came back without data: [DONE]: $(printf '%.120s' "${QLONG_BODY:-no body}")" ;;
    esac
    rm -rf "$QDIR"
    case "$VQ" in
        PASS*) pass chat-npu-queue "$NPU: $VQ" ;;
        *)     fail chat-npu-queue "$NPU: $VQ" ;;
    esac
elif ! ls /dev/accel/accel* >/dev/null 2>&1; then
    skip chat-npu-queue "no /dev/accel/accel*: this machine has no NPU, so no NPU entry can run"
else
    skip chat-npu-queue "no onebit NPU entry is listed by Lemonade, so there is nothing to ask"
fi

# ── NPU chat from a NON-STREAMED client while the device is busy (engine#1024; measured 4 Nov 2026) ────────────
# A non-streamed request has no way to say "queueing": no chunk, no comment, no header - so a long wait would be the
# #911 shape again (nothing on the wire while the client's own no-data timer runs out). The serve therefore keeps a
# short bound for it (`--queue-ms-plain`, 5000 ms) and answers `503 + Retry-After: 1` with `type: device_busy`, which a
# client can act on; Lemonade's agentic tool loop is exactly such a call site. This arm exists because
# `chat-npu-queue`'s two chats both stream, so it cannot see this path at all.
if ls /dev/accel/accel* >/dev/null 2>&1 && [ -n "$NPU" ]; then
    TDRP0=$(tdr_count)
    PDIR=$(mktemp -d /tmp/npu-queue-plain.XXXXXX)
    PLONG="{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":\"/no_think Write a long essay about the history of cartography, and about what map-making changed in how people understood the world.\"}],\"max_tokens\":1000,\"temperature\":0,\"stream\":true}"
    PSHORT="{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":\"/no_think Reply with exactly: 1BIT OK\"}],\"max_tokens\":16,\"temperature\":0}"
    PT0=$(date +%s)
    ( auth_post "$PLONG" "$API/api/v1/chat/completions" slow > "$PDIR/long.sse" 2>&1 ) &
    # NOT `PPID=$!`: PPID is a readonly bash builtin, so this line was a fatal error in the image's own shell (it
    # printed "PPID: readonly variable" and exited 1, with no RESULT line - measured on the c27 board, and the row
    # before this one had already passed). busybox ash does not have PPID readonly, which is why a shell that never
    # ships the check could not catch it.
    QPLPID=$!
    sleep 1
    PW=$(auth_post_watch "$PSHORT" "$API/api/v1/chat/completions" "$PDIR/short.json")
    kill -0 "$QPLPID" 2>/dev/null && PALIVE=1 || PALIVE=0   # engine#3318: was it served alongside the long chat?
    PTS=$(($(date +%s) - PT0))
    wait "$QPLPID" 2>/dev/null
    PTL=$(($(date +%s) - PT0))
    PLONG_BODY=$(cat "$PDIR/long.sse" 2>/dev/null)
    PSHORT_BODY=$(cat "$PDIR/short.json" 2>/dev/null)
    TDRP1=$(tdr_count)
    VP=$(plain_queue_verdict "$PLONG_BODY" "${PW%% *}" "$PSHORT_BODY" "${PW#* }" "$TDRP0" "$TDRP1" "$PALIVE" "short chat back at ${PTS} s, long chat ended at ${PTL} s")
    rm -rf "$PDIR"
    case "$VP" in
        PASS*) pass chat-npu-queue-plain "$NPU: $VP" ;;
        *)     fail chat-npu-queue-plain "$NPU: $VP" ;;
    esac
elif ! ls /dev/accel/accel* >/dev/null 2>&1; then
    skip chat-npu-queue-plain "no /dev/accel/accel*: this machine has no NPU, so no NPU entry can run"
else
    skip chat-npu-queue-plain "no onebit NPU entry is listed by Lemonade, so there is nothing to ask"
fi

# ── NPU chats from several users at once (engine#3318) ─────────────────────────────────────────────────────────────
# Four streamed known-answer chats are sent together (questions Qwen3-0.6B answers reliably: measured on strixhalo 23 Nov,
# the earlier "largest planet" question got "Earth" from it, which is the model, not the route). Every one must come back whole and with ITS OWN answer: the
# check for a route that serves several requests at once on one model (one decoder slot per request), where a slot
# mix-up would hand one user another's text. A route that serves one request at a time queues the other three and
# passes too; the wall time says which kind ran.
if ls /dev/accel/accel* >/dev/null 2>&1 && [ -n "$NPU" ]; then
    TDRC0=$(tdr_count)
    CDIR=$(mktemp -d /tmp/npu-concurrent.XXXXXX)
    CN=0
    CPIDS=""
    CT0=$(date +%s)
    for cq in "What is 17 + 25? Reply with the number only.|42" "What is the capital of France? Reply with one word.|Paris" \
              "What is the chemical symbol for gold? Reply with the symbol only.|Au" \
              "What is 3 times 3? Reply with the number only.|9"; do
        printf '%s' "${cq#*|}" > "$CDIR/u$CN.want"
        CB="{\"model\":\"$NPU\",\"messages\":[{\"role\":\"user\",\"content\":\"/no_think ${cq%|*}\"}],\"max_tokens\":64,\"temperature\":0,\"stream\":true}"
        ( auth_post "$CB" "$API/api/v1/chat/completions" slow > "$CDIR/u$CN.sse" 2>&1 ) &
        CPIDS="$CPIDS $!"
        CN=$((CN + 1))
    done
    for cp in $CPIDS; do wait "$cp" 2>/dev/null; done
    CWALL=$(( $(date +%s) - CT0 ))
    TDRC1=$(tdr_count)
    VC=$(concurrent_verdict "$CDIR" "$CN" "$TDRC0" "$TDRC1")
    rm -rf "$CDIR"
    case "$VC" in
        PASS*) pass chat-npu-concurrent "$NPU: $VC (all $CN in ${CWALL} s)" ;;
        *)     fail chat-npu-concurrent "$NPU: $VC" ;;
    esac
elif ! ls /dev/accel/accel* >/dev/null 2>&1; then
    skip chat-npu-concurrent "no /dev/accel/accel*: this machine has no NPU, so no NPU entry can run"
else
    skip chat-npu-concurrent "no onebit NPU entry is listed by Lemonade, so there is nothing to ask"
fi

# ── lemonade bench, one chat-short row on the default model ─────────────────────────────────────
BENCH=$LEMDIR/bin/lemonade
if [ ! -x "$BENCH" ]; then
    skip bench "no $BENCH in the image"
elif [ -z "$VMODEL" ]; then
    skip bench "no model to bench"
else
    BLF=/tmp/bench.json
    # `lemonade bench` prints one human row per run: "Run 1/1... TTFT=30.6ms PP=881.6t/s TPS=120.2".
    # That line is the evidence; --json/--output is only a fallback because its shape moves between
    # Lemonade versions (and it wrote nothing to stdout in the 2026-10-23 candidate image).
    # Blank mode hands the CLI NO key at all: the variable is unset rather than set to a placeholder, so the
    # command runs exactly as a person's would on a keyless stick.
    unset LEMONADE_API_KEY
    [ -n "$KEY" ] && export LEMONADE_API_KEY="$KEY"
    # engine#3959: without --backend, bench sweeps every backend the model's recipe can run on, and this row
    # parsed only the HRX run -- so a failed NPU load went to /tmp/bench.err and the row still passed. The row
    # measures the HRX path, so it asks for the HRX path; a backend that cannot load is the chat-npu rows' job.
    BL=$(timeout 900 "$BENCH" bench "$VMODEL" --backend hrx --scenarios chat-short --runs 1 --warmup 0 \
            --json --output "$BLF" 2>/tmp/bench.err) || BL=
    BTT=$(printf '%s\n' "$BL" | sed -n 's/.*TTFT=\([0-9.]*\)ms.*/\1/p' | head -1)
    BPP=$(printf '%s\n' "$BL" | sed -n 's/.*PP=\([0-9.]*\)t\/s.*/\1/p' | head -1)
    BTG=$(printf '%s\n' "$BL" | sed -n 's/.* TPS=\([0-9.]*\).*/\1/p' | head -1)
    [ -n "$BTG" ] || BTG=$(sed -n 's/.*"tg_tps":[[:space:]]*\([0-9.]*\).*/\1/p' "$BLF" 2>/dev/null | head -1)
    [ -n "$BPP" ] || BPP=$(sed -n 's/.*"pp_tps":[[:space:]]*\([0-9.]*\).*/\1/p' "$BLF" 2>/dev/null | head -1)
    if [ -n "$BTG" ]; then pass bench "lemonade bench chat-short on $VMODEL: TTFT ${BTT:-?} ms, prefill ${BPP:-?} tok/s, decode ${BTG} tok/s"
    else
        # Say what bench actually printed, so the row diagnoses itself instead of needing a second run.
        say "      bench stderr: $(head -c 200 /tmp/bench.err 2>/dev/null | tr '\n' ' ')"
        say "      bench stdout: $(head -c 200 "$BLF" 2>/dev/null | tr '\n' ' ')"
        fail bench "lemonade bench produced no chat-short row for $VMODEL (its own output is printed above, /tmp/bench.json)"
    fi
fi

# ── sealed NPU sets: the method never ships in the clear, and every file is in its set's manifest ────────
NPUROOT=$(npu_sets_root)
SETDIRS=$(npu_set_dirs "$NPUROOT")
SETS=$(printf '%s\n' "$SETDIRS" | grep -c . || true)
if [ "$SETS" = 0 ]; then
    fail sealed "no NPU kernel set beside the engine or on the data partition (looked in $NPUROOT)"
else
    BAD=0; K2=0
    for d in $SETDIRS; do
        if [ "$(head -c 13 "$d/manifest" 2>/dev/null)" = "npumanifest 2" ]; then
            # signed-manifest sets ship plain ELFs by design (integrity, not secrecy): the manifest check below is the test
            K2=$((K2 + 1))
        else
            for f in $(find "$d" -type f 2>/dev/null); do
                case "${f##*/}" in layout.json|manifest.json|manifest.sig) continue ;; esac
                [ "$(head -c 8 "$f" 2>/dev/null)" = 1BPKCRYP ] && continue
                BAD=$((BAD + 1)); say "      not sealed: $f"
            done
        fi
        # engine #574: every set carries a manifest listing every file it ships with its sha256, and a signature over it
        P=$(seal_manifest_problems "$d") && continue
        BAD=$((BAD + 1))
        printf '%s\n' "$P" | sed "s|^|      ${d#"$NPUROOT"/}: |" | while IFS= read -r l; do say "$l"; done
    done
    [ "$(find "$NPUROOT" -name '*.mlir' -o -name 'layer1.work' 2>/dev/null | wc -l)" = 0 ] || { BAD=$((BAD + 1)); say "      plaintext build tree under $NPUROOT"; }
    if [ "$BAD" = 0 ]; then pass sealed "$SETS NPU sets under $NPUROOT ($K2 signed-manifest, $((SETS - K2)) sealed), every file in its set's manifest, no build tree"
    else fail sealed "$BAD problem(s) under $NPUROOT: a sealed set in the clear, a file not in its set's manifest, or a build tree"; fi
fi

# ── rc2: the Q4_K (dx4k6) NPU sets for Qwen3-1.7B / 4B, signed, beside the Q4NX ones where they ship (npu-kernels#132) ──
_v=$(npu_dx4k6_verdict "$NPUROOT")
case "$_v" in PASS*) pass npu-dx4k6 "${_v#PASS }" ;; *) fail npu-dx4k6 "${_v#FAIL }" ;; esac

# ── the signatures over those manifests (engine #574): the release public key is the only thing needed ──
# The loader - the private NPU runtime - holds the same key and verifies the signature before it opens
# a kernel. This row is the same judgement on the stick, where it can be made at all: it needs an
# interpreter (the image carries busybox, not python) and the release public key. Where either is
# missing it says so, rather than passing a row it did not check.
SEALPUB=${ONEBIT_SEAL_PUB:-/etc/1bit/seal-pub.txt}
SEALTOOL=
for t in "$(dirname "$0")/../../tools/seal_manifest.py" "$(dirname "$0")/../lib/1bit/seal_manifest.py" \
         /usr/lib/1bit/seal_manifest.py /opt/1bit/tools/seal_manifest.py; do
    [ -f "$t" ] && { SEALTOOL=$t; break; }
done
if [ "$SETS" = 0 ]; then
    skip sealed-sig "no NPU kernel set beside the engine or on the data partition, so there is no manifest to verify"
elif ! command -v python3 >/dev/null 2>&1; then
    skip sealed-sig "no python3 in this image, so the signatures can only be verified by the loader (the private NPU runtime holds the release public key)"
elif [ -z "$SEALTOOL" ]; then
    skip sealed-sig "no verifier (tools/seal_manifest.py) in this image; the loader verifies the signatures here"
elif [ ! -f "$SEALPUB" ]; then
    skip sealed-sig "no release public key at $SEALPUB: install the key the loader was built with to check the signatures here"
else
    SIGBAD=0; SIGS=0
    for d in $SETDIRS; do
        # a signed-manifest set is verified by the loader against the key built into it, not by seal_manifest.py
        [ "$(head -c 13 "$d/manifest" 2>/dev/null)" = "npumanifest 2" ] && continue
        SIGS=$((SIGS + 1))
        _o=$(python3 "$SEALTOOL" verify "$d" --pub "$SEALPUB" 2>&1) || {
            SIGBAD=$((SIGBAD + 1)); say "      ${d#"$NPUROOT"/}: $(printf '%s\n' "$_o" | head -1)"
        }
    done
    if [ "$SIGS" = 0 ]; then skip sealed-sig "every set here uses the signed manifest, which the loader verifies with the key built into it; no older sealed set to verify with $SEALPUB"
    elif [ "$SIGBAD" = 0 ]; then pass sealed-sig "$SIGS manifest.sig verified with the release public key ($SEALPUB)"
    else fail sealed-sig "$SIGBAD of $SIGS set manifests are not signed by the release public key"; fi
fi

# ── licences and image identity ────────────────────────────────────────────────────────────────
LIC=; NOT=; LOOKED=
for d in /usr/share/licenses/1bit-os "$LEMDIR/bin/resources/../../.." "$LEMDIR" "$LEMDIR/1bit" "$LEMDIR/bin" /; do
    LOOKED="$LOOKED $d"
    [ -f "$d/LICENSE-BINARY" ] && LIC=$d/LICENSE-BINARY
    [ -f "$d/NOTICE-BINARY" ] && NOT=$d/NOTICE-BINARY
done
if [ -n "$LIC" ] && [ -n "$NOT" ]; then pass licences "$LIC and $NOT present"
elif [ -n "$LIC" ]; then fail licences "$LIC present but no NOTICE-BINARY beside it (looked in:$LOOKED)"
elif [ -n "$LIC" ]; then fail licences "$LIC present but no NOTICE-BINARY beside it"
else fail licences "no LICENSE-BINARY/NOTICE-BINARY in the image (looked in:$LOOKED)"; fi

ID=${RELEASE_IDENTITY:-/etc/1bit/release-identity}
if [ -f "$ID" ]; then
    _id_name=$(sed -n 's/^payload=//p' "$ID" 2>/dev/null | head -1)
    _id_built=$(sed -n 's/^built=//p' "$ID" 2>/dev/null | head -1)
    # BOTH separators: os/v3/puppy/container-build.sh writes `engine_sha256=<sha>` (key=value) and os/mini/mkimage.sh
    # writes `engine_sha256: <sha>` (key: value) beside its `engine:` git sha (engine#1541). Reading only `=` made a mini
    # image's claim arrive empty, which sent it down the SKIP branch for ever - found by a fixture built the way the
    # writer writes it, not the way the reader expected it.
    _id_engine=$(sed -n 's/^engine_sha256 *[=:] *//p' "$ID" 2>/dev/null | head -1 | tr -d '[:space:]')
    # Two schemas write this file and only one of them is checkable against a payload (engine#1481): os/v3/puppy/
    # container-build.sh writes `engine_sha256=<sha256 of the launcher>` (key=value), while os/mini/mkimage.sh writes
    # `engine: <git short sha>` (key: value). Without this branch the mini schema reaches identity_verdict with an empty
    # claim and reds as "malformed, not merely old" - a false red on every mini image. A git short sha is not a file
    # hash, so the honest answer there is a SKIP that says why, not a FAIL and not a pass by absence.
    _id_gitsha=$(sed -n 's/^engine: *//p' "$ID" 2>/dev/null | head -1)
    _id_hsasha=$(sed -n 's/^libhsa_sha256 *[=:] *//p' "$ID" 2>/dev/null | head -1 | tr -d '[:space:]')
    # the mini schema has no libhsa field: say "not stated" rather than letting the strict verdict call it malformed
    [ -z "$_id_hsasha" ] && [ -n "${_id_gitsha:-}" ] && _id_hsasha=not-stated
    _id_launcher=$(identity_launcher_path "${_id_engine:-}" "${_id_gitsha:-}")
    _id_act_engine=
    # sha256sum follows the symlink, so a mini image's /bin/1bit is hashed as the image copy it points at - which is the
    # file the writer hashed ($root$bin). The resolved path goes into the message, because "/bin/1bit" and the file it
    # names are different facts on a build host.
    [ -n "$_id_launcher" ] && [ -f "$_id_launcher" ] && _id_act_engine=$(sha256sum "$_id_launcher" 2>/dev/null | cut -d' ' -f1)
    _id_where=${_id_launcher:+$(readlink -f "$_id_launcher" 2>/dev/null || printf '%s' "$_id_launcher")}
    _id_hsadir=$(sed -n 's/^\(export \)\{0,1\}LD_LIBRARY_PATH=//p' "${LIBHSA_ENV:-/etc/1bit/libhsa.env}" 2>/dev/null | sed 's/\$.*//' | cut -d: -f1)
    _id_act_hsasha=; [ -n "$_id_hsadir" ] && [ -f "${_id_hsadir%/}/libhsa-runtime64.so.1" ] && _id_act_hsasha=$(sha256sum "${_id_hsadir%/}/libhsa-runtime64.so.1" 2>/dev/null | cut -d' ' -f1)
    _idinfo="payload=${_id_name:-?} built=${_id_built:-?}${_id_where:+ launcher=${_id_where}}"
    if [ -z "$_id_engine" ] && [ -n "$_id_gitsha" ]; then
        skip identity "this image's identity is the mini schema: it records engine: $_id_gitsha, a git short sha rather than the launcher's sha256, so the payload it carries cannot be checked from it (engine#1481)"
    else
        _idv=$(identity_verdict "$_id_engine" "$_id_act_engine" "$_id_hsasha" "$_id_act_hsasha")
        case "$_idv" in
            PASS*) pass identity "${_idv#PASS } (${_idinfo})" ;;
            *)     fail identity "${_idv#FAIL } (${_idinfo})" ;;
        esac
    fi
    # engine#1557: the label is printed, the payload's own version is CHECKED. `payload=` stays the human label (the tarball
    # stem, which no in-image fact equals) and payload_lemond= is the claim the launcher on this machine can settle.
    _pl_claim=$(sed -n 's/^payload_lemond=//p' "$ID" 2>/dev/null | head -1)
    _pl_actual=
    if [ -x "${PAYLOAD_DIR:-/opt/1bit-package}/lemond-onebit" ]; then
        _pl_actual=$("${PAYLOAD_DIR:-/opt/1bit-package}/lemond-onebit" --version 2> /dev/null | sed -n 's/^lemond version //p' | head -1)
    fi
    PLV=$(payload_identity_verdict "$_pl_claim" "$_pl_actual")
    case "$PLV" in
        PASS*) pass payload-identity "${PLV#PASS } (label: ${_id_name:-?})" ;;
        SKIP*) skip payload-identity "${PLV#SKIP }" ;;
        *)     fail payload-identity "${PLV#FAIL } (label: ${_id_name:-?})" ;;
    esac
    # engine#3353: mkimage.sh writes SHA256SUMS beside the boot set, in the psubdir= slot (/1bit on a stick, /1bit or
    # /1bit-alt on an installed disk, which 1bit-update copies with the set) - not at the partition's root, where this
    # row used to look and skipped on every release.
    _ss_sub=$(tr ' ' '\n' < /proc/cmdline 2> /dev/null | sed -n 's/^psubdir=//p' | head -1); _ss_sub=${_ss_sub#/}
    _ss=
    for _c in ${_ss_sub:+/data/$_ss_sub/SHA256SUMS} /data/SHA256SUMS; do [ -f "$_c" ] && { _ss=$_c; break; }; done
    if [ -n "$_ss" ]; then
        _ssd=$(dirname "$_ss"); _ssn=$(grep -c . "$_ss")
        if (cd "$_ssd" && sha256sum -c SHA256SUMS > /dev/null 2>&1); then
            pass sha256sums "$_ss verifies: the $_ssn file(s) of the set this machine booted are the release's bytes"
        else fail sha256sums "$_ss does not verify (cd $_ssd && sha256sum -c SHA256SUMS)"; fi
    elif [ -f /etc/rc.d/PUPSTATE ]; then
        fail sha256sums "no SHA256SUMS beside the boot set (${_ss_sub:+/data/$_ss_sub, }/data): every 1bit OS image writes one there (mkimage.sh), so nothing proves this set is the release's"
    else
        skip sha256sums "no SHA256SUMS on the data partition (this image is not a 1bit OS Puppy set)"
    fi
else
    skip identity "no /etc/1bit/release-identity in this image build; the tag and the image sha256 are in the release table beside the .img.zst"
fi

# ── the payload's modes (engine #1352) ─────────────────────────────────────────────────────────────
# The board-side half of #1361: the packer now normalises and asserts at pack time, and this proves it on the shipped tree. It
# also prints the two binaries' modes, so the identity of a boot says 0755 for `1bit` and `bin/lemond` rather than leaving a reader
# to trust that a mode fix happened. A SKIP (not a failure) when the payload is not where an appliance keeps it, so the row can be
# run off a stick.
PDIR=${PAYLOAD_DIR:-/opt/1bit-package}
# A clean mode count over an EMPTY payload proves nothing - and a directory that exists but holds nothing is exactly what an
# interrupted extraction leaves behind (measured 2026-11-08: an `unsquashfs -d` with the wrong path argument produced 0 entries
# and this row printed PASS over it). So the row checks its subject before it checks the modes: a real payload carries hundreds
# of entries (c33: 263).
# Absence first, then vacuity: the SKIP below is the row's documented behaviour on a machine where the payload is not
# unpacked (a stick, a dev box), and the floor must not pre-empt it. A missing payload is a claim about THIS system; a
# payload that exists and holds nothing is a claim about the ARTIFACT - and only the second is a FAIL.
if [ ! -d "$PDIR" ]; then
    skip payload-modes "no $PDIR on this system: the payload is not unpacked where an appliance keeps it, so its modes cannot be read"
else
    _pm_entries=$(find "$PDIR" -mindepth 1 2>/dev/null | wc -l)
    if [ "${_pm_entries:-0}" -lt 100 ] 2>/dev/null; then
        fail payload-modes "the payload at $PDIR holds only ${_pm_entries:-0} entries - a payload has hundreds (c33: 263), so this is an interrupted extraction, not a clean payload"
    else
        _pm_f=$(find "$PDIR" -type f \( -perm -g+w -o -perm -o+w \) 2>/dev/null | wc -l)
        _pm_d=$(find "$PDIR" -mindepth 0 -type d \( -perm -g+w -o -perm -o+w \) 2>/dev/null | wc -l)
        # the sample is relative to the payload: an absolute path per file makes a line nobody can scroll, and the
        # prefix is identical for every one of them. It prints the mode too, because "writable" is not actionable
        # and `drwxrwxr-x opt/1bit-package` is.
        _pm_s=$(find "$PDIR" -mindepth 0 \( -type f -o -type d \) \( -perm -g+w -o -perm -o+w \) 2>/dev/null | head -3 |
            while IFS= read -r _p; do _r=${_p#"$PDIR"}; _r=${_r#/}; printf '%s %s ' "$(stat -c %A "$_p" 2>/dev/null)" "${_r:-.}"; done)
        PM=$(payload_modes_verdict "${_pm_f:-}" "${_pm_d:-}" "${_pm_s:-}")
        _pm_bits=
        # engine#2422: printing the bits is not asserting them. A 0644 `1bit/1bit` passes the writability rule and then makes
        # hrx-placement SKIP (`[ -x ]` cannot find a runnable engine), so the release check was green over a payload whose
        # engine cannot run - measured on a real 258-entry payload: `PASS payload-modes (modes: 644 1bit/1bit 644 bin/lemond)`
        # beside `SKIP hrx-placement`. Absence stays out of this row's claim: a binary that is not here is hrx-device's or
        # identity's business, and a payload mid-extraction is already caught by the floor above.
        for _b in "$PDIR/1bit/1bit" "$PDIR/bin/lemond" "$PDIR/lemond-onebit"; do
            [ -f "$_b" ] && _pm_bits="$_pm_bits $(stat -c '%a %n' "$_b" 2>/dev/null | sed "s|$PDIR/||")"
        done
        # The executability requirement is its own function so `tests/release_check_payload_modes_test.sh` can extract and test
        # it without running the whole check: the first version of that fixture ran `release-check.sh --check` three times and cost
        # **392 s** in CI (18 s locally became 130 s per arm in a container), which is not a price three `[ -x ]` lines may charge.
        _pm_noexec=$(payload_modes_noexec "$PDIR")
        if [ -n "$_pm_noexec" ]; then
            fail payload-modes "in the payload but not executable:${_pm_noexec} - a 0644 engine or lemond refuses to run, and hrx-placement then SKIPs instead of failing (modes:$_pm_bits)"
        else
            case "$PM" in
                PASS*) pass payload-modes "${PM#PASS }${_pm_bits:+ (modes:$_pm_bits)}" ;;
                *)     fail payload-modes "${PM#FAIL }${_pm_bits:+ (modes:$_pm_bits)}" ;;
            esac
        fi
    fi
fi

payload_backend_missing() {   # <payload dir> -> the HRX backend pieces absent from it, payload-relative and space-separated
    # Measured 2026-11-15 in an `npu-hold`+`gpu-hold` demo rehearsal: a partial payload dir launched `lemond-onebit`,
    # listed all three demo models, and then answered `/api/v1/chat/completions` with HTTP 500 in 1 s:
    #   "Failed to execute: <payload>/1bit/hrx/llama/bin/llama-server"
    # `payload-modes` catches that particular payload on its entry floor (94 entries), but the floor is a count: a
    # payload with hundreds of entries can still be missing the one binary every HRX model spawns, and the first
    # request is where that surfaces - for a user, not for a checker.
    # Two pieces, because `llama-server` present and its HRX compute library absent is the same failure one step later
    # (the exec succeeds and the `dlopen` of `libggml-hrx.so` does not).
    #
    # Absence of the CATALOG is not this function's question and neither is a payload that ships no HRX model: the
    # caller skips both. This returns only "which pieces are missing from a payload that should have them".
    _pb_dir=${1:-} _pb_out=
    [ -f "$_pb_dir/1bit/hrx/llama/bin/llama-server" ] || _pb_out="$_pb_out 1bit/hrx/llama/bin/llama-server"
    if ! ls "$_pb_dir"/1bit/hrx/llama/bin/libggml-hrx.so* > /dev/null 2>&1; then
        _pb_out="$_pb_out 1bit/hrx/llama/bin/libggml-hrx.so*"
    fi
    printf '%s' "$_pb_out"
}

# ── payload-backend: the executable `serve` spawns for an HRX model ─────────────────────────────────────────────
# The presence question comes from the payload's OWN catalog, so a payload that ships no HRX model is not asked for an
# HRX backend, and a payload with no catalog at all is a different row's FAIL (payload-modes' floor) rather than a
# claim invented here.
_cat=$PDIR/bin/resources/server_models.json
if [ ! -d "$PDIR" ]; then
    skip payload-backend "no $PDIR on this system: the payload is not unpacked where an appliance keeps it"
elif [ ! -f "$_cat" ]; then
    skip payload-backend "the payload has no catalog at $_cat, so what it will spawn cannot be read"
elif ! grep -qE '"recipe"[[:space:]]*:[[:space:]]*"(onebit|llamacpp-hrx)"' "$_cat" 2> /dev/null; then
    skip payload-backend "the payload's catalog ships no HRX model, so it needs no HRX backend"
else
    _pb_miss=$(payload_backend_missing "$PDIR")
    if [ -n "$_pb_miss" ]; then
        fail payload-backend "the payload's catalog ships HRX models but the backend is incomplete:${_pb_miss} - the first chat request fails with \"Failed to execute\" (HTTP 500), which is what a partial extraction looks like"
    else
        pass payload-backend "llama-server and libggml-hrx are both in the payload beside the catalog that needs them"
    fi
fi

# ── strata-payload: the Python helper and version table for catalogue `recipe: strata` rows ──────────────────────
# The payload-backend row above is for HRX executables. Strata is a downloaded Python backend whose helper is copied
# from resources/ beside lemond (strata_server.cpp); a payload with a Strata row but no helper fails the first request.
_cat=$PDIR/bin/resources/server_models.json
if [ ! -d "$PDIR" ]; then
    skip strata-payload "no $PDIR on this system: the payload is not unpacked where an appliance keeps it"
elif [ ! -f "$_cat" ]; then
    skip strata-payload "the payload has no catalog at $_cat, so what it will spawn cannot be read"
elif ! grep -qE '"recipe"[[:space:]]*:[[:space:]]*"strata"' "$_cat" 2> /dev/null; then
    skip strata-payload "the payload's catalog ships no Strata model, so it needs no Strata resources"
else
    _sp_v=$(strata_payload_verdict "$PDIR")
    case "$_sp_v" in
        PASS*) pass strata-payload "${_sp_v#PASS }" ;;
        *)     fail strata-payload "${_sp_v#FAIL }" ;;
    esac
fi

# ── lemond-openssl: the payload's lemond resolves the OpenSSL 3 runtime it links ─────────────────────────────────
# Fork Lemonade's CMake requires OpenSSL 3 and the built lemond has NEEDED libssl.so.3 and libcrypto.so.3. An
# appliance rootfs without libssl3t64 stops at the loader; read what the shipped binary actually resolves.
_lo_bin=$LEMDIR/bin/lemond
if [ ! -x "$_lo_bin" ]; then
    skip lemond-openssl "no executable $_lo_bin on this system: the Lemonade payload is not installed here"
elif ! command -v ldd > /dev/null 2>&1; then
    skip lemond-openssl "ldd is not installed, so lemond's shared-library resolution cannot be read"
else
    _lo_v=$(openssl3_ldd_verdict "$(ldd "$_lo_bin" 2>&1)")
    case "$_lo_v" in
        PASS*) pass lemond-openssl "${_lo_v#PASS }" ;;
        *)     fail lemond-openssl "${_lo_v#FAIL }" ;;
    esac
fi

# ── hrx-recipe: the *-HRX catalogue rows run the payload's own HRX backend (engine#3399) ─────────────────────────
# The payload-backend row above asks whether the payload carries a backend. This one asks whether the RUNNING lemond
# knows to use it: Lemonade's stock llamacpp-hrx recipe installs upstream's hrx-b99 bundle when nothing points it at a
# local build, and that bundle registers no HRX0 on 1bit OS, so every -HRX row fails to load. The question is the
# server's environment, not a config file, because the environment is what its backend children inherit - and it is
# read from the lemond that listens on the Lemonade port, the same process every other row talks to.
if [ ! -x "$LEMDIR/lemond-onebit" ]; then
    skip hrx-recipe "no $LEMDIR/lemond-onebit on this image: Lemonade is not started through the release package's launcher"
elif ! grep -qE '"recipe"[[:space:]]*:[[:space:]]*"llamacpp-hrx"' "$CATALOG" 2> /dev/null; then
    skip hrx-recipe "the catalogue ships no *-HRX row (recipe llamacpp-hrx), so no upstream HRX recipe is offered"
elif _hrx_lp=$(lemond_pid) && [ -z "$_hrx_lp" ]; then
    skip hrx-recipe "cannot find the running lemond (no lemond process: no Lemonade listener on $PORT, or this check is not root): run it as root on the booted image"
elif ! _hrx_all=$(lemond_environ) || [ -z "$_hrx_all" ]; then
    skip hrx-recipe "the running lemond's environment cannot be read ($LEMONADE_PROC/$_hrx_lp/environ, or this check is not root)"
else
    _hrx_val=$(printf '%s\n' "$_hrx_all" | sed -n 's/^LEMONADE_HRX_HRX_BIN=//p' | head -1)
    _hrx_exists=0 _hrx_exec=0
    case "$_hrx_val" in
        /*) [ -e "$_hrx_val" ] && _hrx_exists=1
            [ -x "$_hrx_val" ] && _hrx_exec=1 ;;
    esac
    _hrx_v=$(hrx_recipe_verdict "$_hrx_val" "$_hrx_exists" "$_hrx_exec")
    case "$_hrx_v" in
        PASS*) pass hrx-recipe "${_hrx_v#PASS }" ;;
        SKIP*) skip hrx-recipe "${_hrx_v#SKIP }" ;;
        *)     fail hrx-recipe "${_hrx_v#FAIL }" ;;
    esac
fi

# ── the BASE layer's modes (engine#1474) ────────────────────────────────────────────────────────────────────────
# The scan is the root filesystem only, and the keep-list is the ONE source of truth for what may stay writable: the prune
# list is BUILT from it rather than copied beside it (the first version hardcoded the same eleven entries by hand, so the
# next cycle to edit the keep-list - the file whose whole purpose is to be edited - would have had no prune for its new
# entry, and the row would have failed on a path the keep-list explicitly allows). The four paths pruned for a DIFFERENT
# reason are named separately, because "not part of the OS image" is not "allowed to be writable".
#
# The scan root is overridable for the same reason PAYLOAD_DIR is above: a row that can only be judged by booting an image
# cannot be tested. `BASE_SCAN_ROOT=<tree>` points it at any tree of the same shape.
BKEEP=${BASE_KEEP:-/etc/1bit/base-modes-keep}
if [ ! -f "$BKEEP" ]; then
    skip base-modes "no $BKEEP on this system: this image predates the base-layer row (engine #1474), so there is no keep-list to judge against"
else
    _bm_keep=$(awk '{ sub(/#.*/, ""); gsub(/[[:space:]]/, ""); if ($0 != "") print }' "$BKEEP")
    _bm_n=$(printf '%s\n' "$_bm_keep" | grep -c . || true)
    BROOT=${BASE_SCAN_ROOT:-/}
    BROOT=${BROOT%/}
    # the rows that are not the OS image at all (a mounted data partition, the initramfs, removable media)
    _bm_excl='data initrd mnt media'
    _bm_prune=
    for _p in $_bm_excl; do
        _bm_prune="$_bm_prune -path $BROOT/$_p -prune -o"
    done
    # and everything the keep-list names, from the keep-list itself
    for _p in $_bm_keep; do
        _bm_prune="$_bm_prune -path $BROOT/${_p%/} -prune -o"
    done
    # COUNT the whole set, then sample from it: `find … | head -40` before the count capped the number at 40, so the one
    # sentence a reader uses to judge severity said "40 path(s)" for a base layer with 2,176 of them (review on #1544)
    _bm_list=${TMPDIR:-/tmp}/.1bit-base-modes.$$
    # shellcheck disable=SC2086  # the prune expression is built as separate words on purpose
    find "${BROOT:-/}" $_bm_prune \( -type f -o -type d \) \( -perm -g+w -o -perm -o+w \) -print 2> /dev/null > "$_bm_list" || true
    _bm_n_paths=$(wc -l < "$_bm_list" | tr -d ' ')
    _bm_s=$(head -3 "$_bm_list" | while IFS= read -r _p; do [ -n "$_p" ] && printf '%s %s ' "$(stat -c %A "$_p" 2>/dev/null)" "$_p"; done)
    rm -f "$_bm_list"
    BM=$(base_modes_verdict "$_bm_n_paths" "$_bm_n" "$_bm_s")
    case "$BM" in
        PASS*) pass base-modes "${BM#PASS } (keep-list: $(printf '%s' "$_bm_keep" | tr '\n' ' '))" ;;
        *)     fail base-modes "${BM#FAIL }" ;;
    esac
fi

# ── the payload's RUNPATH (orchestrator's rule, 2026-11-08) ─────────────────────────────────────────────────────
# An installed package must carry `$ORIGIN` ONLY. The incident: an installed engine whose RUNPATH pointed into
# ~/wt/release-rc/work/build had its libraries swapped by a rebuild there, and two running services crash-looped
# (coder-llm on :8090 154x, 1bit-canonical on :8095 755x). The appliance ships no readelf/objdump, so the dynamic section is read
# directly: python3 is in the image, with readelf as the host fallback. DT_RPATH is a fail on its own - it is deprecated and cannot
# be overridden by LD_LIBRARY_PATH, which is exactly the property that makes a stale path stick.
payload_runpath_bad() {   # <payload dir> -> "relpath|TAG|value" per offending entry
    if command -v python3 >/dev/null 2>&1; then
        python3 - "$1" <<'PYSCAN' 2>/dev/null
import os, struct, sys
root = sys.argv[1]
def dyn(path):
    try:
        with open(path, 'rb') as f:
            d = f.read()
    except OSError:
        return None
    if len(d) < 64 or d[:4] != b'\x7fELF':
        return None
    is64 = d[4] == 2
    try:
        if is64:
            shoff, = struct.unpack_from('<Q', d, 0x28)
            shent, = struct.unpack_from('<H', d, 0x3A)
            shnum, = struct.unpack_from('<H', d, 0x3C)
        else:
            shoff, = struct.unpack_from('<I', d, 0x20)
            shent, = struct.unpack_from('<H', d, 0x2E)
            shnum, = struct.unpack_from('<H', d, 0x30)
        secs = []
        for i in range(shnum):
            o = shoff + i * shent
            if is64:
                nm, typ, fl, addr, off, size, link, info, al, ent = struct.unpack_from('<IIQQQQIIQQ', d, o)
            else:
                nm, typ, fl, addr, off, size, link, info, al, ent = struct.unpack_from('<IIIIIIIIII', d, o)
            secs.append((typ, off, size, link))
    except struct.error:
        return None
    out = []
    for (typ, off, size, link) in secs:
        if typ != 6 or link >= len(secs):
            continue
        stroff = secs[link][1]
        step = 16 if is64 else 8
        fmt = '<qQ' if is64 else '<iI'
        for j in range(0, size - step + 1, step):
            tag, val = struct.unpack_from(fmt, d, off + j)
            if tag == 0:
                break
            if tag in (15, 29):
                end = d.find(b'\0', stroff + val)
                out.append((tag, d[stroff + val:end].decode('utf-8', 'replace')))
    return out
for dirpath, _, files in os.walk(root):
    for name in files:
        p = os.path.join(dirpath, name)
        for (tag, value) in dyn(p) or []:
            if tag == 15:
                print('%s|RPATH|%s' % (os.path.relpath(p, root), value))
            elif value not in ('$ORIGIN', '$ORIGIN/'):
                print('%s|RUNPATH|%s' % (os.path.relpath(p, root), value))
PYSCAN
    elif command -v readelf >/dev/null 2>&1; then
        find "$1" -type f -perm /111 2>/dev/null | while IFS= read -r _f; do
            readelf -d "$_f" 2>/dev/null | sed -n "s|.*(\(RUNPATH\|RPATH\)).*\[\(.*\)\]|${_f#$1/}|\1|\2|p"
        done | awk -F'|' '($2 == "RPATH") || ($3 != "$ORIGIN" && $3 != "$ORIGIN/")'
    else
        return 2
    fi
}
RUNDIR=${PAYLOAD_DIR:-/opt/1bit-package}
# A payload with no ELF in it is an empty or interrupted unpack, not a clean RUNPATH set: the row would print
# "ELF=0 non-$ORIGIN=0" and read as a pass over nothing. Same floor as payload-modes, for the same reason.
# Same order as payload-modes, and one chain rather than two `if`s: with the floor checked first, a missing payload
# took the FAIL branch and its own SKIP was unreachable - and in this row both ran, recording a FAIL and a SKIP for the
# same path, which also double-counted in the summary.
if [ ! -d "$RUNDIR" ]; then
    skip payload-runpath "no $RUNDIR on this system: the payload is not unpacked where an appliance keeps it, so its RUNPATHs cannot be read"
else
    # Count ELFs by magic rather than by name, and judge only after: a RUNPATH scan over a tree holding no ELF prints
    # the same PASS whether it read a payload or an empty directory.
    _rp_elfs=$(find "$RUNDIR" -type f -size +1k 2>/dev/null | head -400 | while IFS= read -r _f; do
        head -c4 "$_f" 2>/dev/null | od -An -tx1 | tr -d ' \n' | grep -q '^7f454c46' && echo x; done | wc -l)
    if [ "${_rp_elfs:-0}" -lt 5 ] 2>/dev/null; then
        fail payload-runpath "the payload at $RUNDIR holds ${_rp_elfs:-0} ELF(s) - a payload carries dozens (c33: 19 real ELFs), so this is an interrupted extraction, not a clean payload"
    else
        _rp_bad=$(payload_runpath_bad "$RUNDIR"); _rp_rc=$?
        if [ "$_rp_rc" = 2 ]; then
            skip payload-runpath "neither python3 nor readelf is here, so the payload's RUNPATHs cannot be read - that is no verdict either way"
        else
            _rp_n=$(printf '%s\n' "${_rp_bad:-}" | sed '/^$/d' | wc -l)
            _rp_s=$(printf '%s\n' "${_rp_bad:-}" | sed '/^$/d' | head -3 | tr '\n' ' ')
            RP=$(payload_runpath_verdict "${_rp_n:-0}" "${_rp_s:-}")
            case "$RP" in
                PASS*) pass payload-runpath "${RP#PASS }" ;;
                *)     fail payload-runpath "${RP#FAIL }" ;;
            esac
        fi
    fi
fi

# The layout row gets the same subject check as the other payload rows (engine#1599 measured why): existence first,
# so a host that simply has no payload SKIPs, then the subject, so an empty or interrupted unpack FAILs rather than
# passing over nothing, and only then the row itself - once, in the else, so a subject failure never falls through.
# ── the NPU sets are linked BESIDE the engine (engine#1543's coupling) ──────────────────────────────
# init.sh links the stick's /data/npu/kernels to <engine dir>/npu/kernels at boot, because that is where the
# engine looks. The failure this row exists for is silent: the boot is green and no NPU device registers.
_npu_ed=$(npu_engine_dir)
_npu_sets=0; [ -d "${NPU_SETS_DIR:-/data/npu/kernels}" ] && _npu_sets=1
_npu_link=$(readlink "$_npu_ed/npu/kernels" 2>/dev/null || true)
if [ -d "$_npu_ed/npu/kernels" ] && [ ! -L "$_npu_ed/npu/kernels" ] && [ -n "$(npu_set_dirs "$_npu_ed/npu/kernels")" ]; then
    # engine#3287: os/v3 ships the sets inside the payload, so they are beside the engine by construction
    pass npu-kernels-beside-engine "the NPU sets ship beside the engine in the payload ($_npu_ed/npu/kernels, $(npu_set_dirs "$_npu_ed/npu/kernels" | grep -c .) sets)"
elif [ "$_npu_sets" = 1 ]; then
    _nv=$(npu_link_verdict 1 "${_npu_link:-}")
    case "$_nv" in PASS*) pass npu-kernels-beside-engine "${_nv#PASS }" ;; *) fail npu-kernels-beside-engine "${_nv#FAIL }" ;; esac
else
    skip npu-kernels-beside-engine "no ${NPU_SETS_DIR:-/data/npu/kernels} on this boot, so there is no set to link beside the engine"
fi

_HL_DIR=${PAYLOAD_DIR:-/opt/1bit-package}
if [ ! -d "$_HL_DIR" ]; then
    skip payload-home-layout "no $_HL_DIR on this system: the payload is not unpacked where an appliance keeps it, so its symlinks cannot be judged here - that is not evidence"
elif [ "$(find "$_HL_DIR" -mindepth 1 2>/dev/null | wc -l)" -lt 100 ]; then
    fail payload-home-layout "the payload at $_HL_DIR holds fewer than 100 entries - an empty or interrupted unpack has no layout to judge, and a green row here would be a pass over nothing (c33: 263 entries)"
elif ! command -v python3 >/dev/null 2>&1; then
    skip payload-home-layout "no python3 here, so the payload's symlinks cannot be read - that is not evidence"
else
    _hl_bad=$(payload_home_layout_bad "$_HL_DIR" 2>/dev/null)
    _hl_nf=$(printf '%s\n' "${_hl_bad:-}" | sed '/^$/d' | awk -F'|' '$3 != "dir"' | wc -l)
    _hl_nd=$(printf '%s\n' "${_hl_bad:-}" | sed '/^$/d' | awk -F'|' '$3 == "dir"' | wc -l)
    _hl_s=$(printf '%s\n' "${_hl_bad:-}" | sed '/^$/d' | awk -F'|' '$3 != "dir"' | head -3 | tr '\n' ' ')
    [ "$_hl_nf" = 0 ] && [ -n "$(printf '%s\n' "${_hl_bad:-}" | sed '/^$/d')" ] && _hl_s=$(printf '%s\n' "${_hl_bad:-}" | sed '/^$/d' | head -2 | tr '\n' ' ')
    HL=$(payload_home_layout_verdict "$_hl_nf" "$_hl_nd" "${_hl_s:-}")
    case "$HL" in
        PASS*) pass payload-home-layout "${HL#PASS }" ;;
        *)     fail payload-home-layout "${HL#FAIL }" ;;
    esac
fi


# engine#823: the instrument the plug test needs must be on the medium (see os/mini/mkimage.sh).
if [ -x /bin/1bit-xhci-capture ]; then
    XC=$(xhci_capture_verdict 1)
else
    XC=$(xhci_capture_verdict 0)
fi
case "$XC" in
    PASS*) pass xhci-capture "${XC#PASS }" ;;
    *)     fail xhci-capture "${XC#FAIL }" ;;
esac

# engine#3310: Node.js + npm for `lemonade launch <agent>`, with npm's global prefix on the data partition.
_nd_pup=0; [ -f /etc/rc.d/PUPSTATE ] && _nd_pup=1
_nd_v=$(node --version 2> /dev/null | head -1)
_nd_pv= _nd_pre= _nd_mnt=
if [ -n "$_nd_v" ]; then
    _nd_pv=$(npm --version 2> /dev/null | head -1)
    _nd_pre=$(npm prefix -g 2> /dev/null | head -1)
    [ -n "$_nd_pre" ] && [ -d "$_nd_pre" ] && _nd_mnt=$(df -P "$_nd_pre" 2> /dev/null | awk 'NR == 2 {print $6}')
fi
_ep_efi=0; [ -d /sys/firmware/efi ] && _ep_efi=1
EP=$(efi_pstore_verdict "$_ep_efi" "$(grep -m1 ' /sys/fs/pstore pstore ' /proc/mounts 2> /dev/null)" \
     "$(cat /sys/module/pstore/parameters/backend 2> /dev/null)")
case "$EP" in
    PASS*) pass efi-pstore "${EP#PASS }" ;;
    SKIP*) skip efi-pstore "${EP#SKIP }" ;;
    *)     fail efi-pstore "${EP#FAIL }" ;;
esac
LR=$(lockup_reboot_verdict "$(cat /proc/sys/kernel/panic 2> /dev/null)" "$(cat /proc/sys/kernel/hardlockup_panic 2> /dev/null)" "$(cat /proc/sys/kernel/nmi_watchdog 2> /dev/null)")
case "$LR" in
    PASS*) pass lockup-reboot "${LR#PASS }" ;;
    *)     fail lockup-reboot "${LR#FAIL }" ;;
esac
CR=$(container_runtime_verdict /)
case "$CR" in PASS*) pass no-container-runtime "${CR#PASS }" ;; *) fail no-container-runtime "${CR#FAIL }" ;; esac
LP=$(lemonade_port_verdict "$(iptables -S 2> /dev/null)")
case "$LP" in
    PASS*) pass lemonade-port "${LP#PASS }" ;;
    SKIP*) skip lemonade-port "${LP#SKIP }" ;;
    *)     fail lemonade-port "${LP#FAIL }" ;;
esac
PG=$(privileged_groups_verdict /etc/group /etc/passwd)
case "$PG" in
    PASS*) pass privileged-groups "${PG#PASS }" ;;
    *)     fail privileged-groups "${PG#FAIL }" ;;
esac
_sid() { awk -v k="$1" '$1 == k { print $2; exit }' /etc/login.defs 2> /dev/null; }
LS=$(local_system_ids_verdict "$(_sid SYS_UID_MIN)" "$(_sid SYS_UID_MAX)" "$(_sid SYS_GID_MIN)" "$(_sid SYS_GID_MAX)")
case "$LS" in
    PASS*) pass local-system-ids "${LS#PASS }" ;;
    *)     fail local-system-ids "${LS#FAIL }" ;;
esac
# the image's account names: every squashfs layer under the root overlay (as layers-root-password reads them)
_lsl=$(awk '$2 == "/" && $3 == "overlay" { n = split($4, o, ","); for (i = 1; i <= n; i++) if (o[i] ~ /^lowerdir=/) { sub(/^lowerdir=/, "", o[i]); print o[i]; exit } }' /proc/mounts 2> /dev/null)
_lsn=/tmp/1bit-img-names.$$; : > "$_lsn"; _lsk=0
_ifs=$IFS; IFS=:
for _le in $_lsl; do
    for _lm in "/initrd$_le" "$_le"; do
        awk -v m="$_lm" '$2 == m && $3 == "squashfs" { f = 1 } END { exit !f }' /proc/mounts 2> /dev/null || continue
        _lsk=1
        for _lf in passwd group; do
            [ -r "$_lm/etc/$_lf" ] && awk -F: -v k="$_lf" '{ print k ":" $1 }' "$_lm/etc/$_lf" >> "$_lsn"
        done
        break
    done
done
IFS=$_ifs
if [ "$_lsk" = 1 ]; then
    _lsa=$( { awk -F: '$3 < 1000 && ($3 < 800 || $3 > 899) { print "passwd:" $1 "=" $3 }' /etc/passwd 2> /dev/null
              awk -F: '$3 < 1000 && ($3 < 800 || $3 > 899) { print "group:" $1 "=" $3 }' /etc/group 2> /dev/null; } |
            while IFS= read -r _x; do grep -qxF "${_x%=*}" "$_lsn" || printf '%s ' "$(printf '%s' "$_x" | sed 's/^passwd://')"; done)
    LA=$(local_system_accounts_verdict "${_lsa% }")
else
    LA=$(local_system_accounts_verdict NOLAYERS)
fi
rm -f "$_lsn"
case "$LA" in
    PASS*) pass local-system-accounts "${LA#PASS }" ;;
    SKIP*) skip local-system-accounts "${LA#SKIP }" ;;
    *)     fail local-system-accounts "${LA#FAIL }" ;;
esac
# ── python3 -m venv makes a venv that has pip (offline: ensurepip from /usr/share/python-wheels) ───────────────────────
_pvp=0 _pvr=1 _pvo=
if command -v python3 > /dev/null 2>&1; then
    _pvp=1; _pvd=$(mktemp -d 2> /dev/null || echo /tmp/1bit-venv-check.$$)
    timeout 120 python3 -m venv "$_pvd/v" > /dev/null 2>&1; _pvr=$?
    [ "$_pvr" = 0 ] && _pvo=$(timeout 60 "$_pvd/v/bin/python" -m pip --version 2>&1)
    rm -rf "$_pvd"
fi
PV=$(python_venv_verdict "$_pvp" "$_pvr" "$_pvo")
case "$PV" in
    PASS*) pass python-venv "${PV#PASS }" ;;
    SKIP*) skip python-venv "${PV#SKIP }" ;;
    *)     fail python-venv "${PV#FAIL }" ;;
esac
# ── pyxrt: the payload's NPU-runtime Python binding imports with the image's python3 (no device opened) ────────────
_pxd=/opt/1bit-package/1bit/python _pxp=0 _pxo=
if [ -d "$_pxd" ] && command -v python3 > /dev/null 2>&1; then
    _pxp=1
    if _pxr=$(PYTHONPATH=$_pxd timeout 30 python3 -c 'import pyxrt; print(pyxrt.implementation)' 2>&1); then _pxo="ok $(printf '%s' "$_pxr" | tail -1)"
    else _pxo="fail $(printf '%s' "$_pxr" | tail -1)"; fi
fi
PX=$(pyxrt_verdict "$_pxp" "$_pxo")
case "$PX" in
    PASS*) pass pyxrt "${PX#PASS }" ;;
    SKIP*) skip pyxrt "${PX#SKIP }" ;;
    *)     fail pyxrt "${PX#FAIL }" ;;
esac
# ── vulkan: Lemonade's llamacpp:vulkan sees the Radeon through RADV, and a 1-token run uses it (not the CPU) ─────────
_vlem=/data/lemonade; [ -d "$_vlem" ] || _vlem=/var/lib/lemonade
_vb=$_vlem/cache/bin/llamacpp/vulkan
_vi=0 _vd= _vr=none
_vamd=0
for _vv in /sys/class/drm/renderD*/device/vendor; do [ "$(cat "$_vv" 2> /dev/null)" = 0x1002 ] && _vamd=1; done
if [ -x "$_vb/llama-server" ] && [ "$_vamd" = 0 ]; then
    _vi=2                                       # review cl-buildenv: no AMD GPU here (vm-check's QEMU): SKIP, not FAIL
elif [ -x "$_vb/llama-server" ]; then
    _vi=1
    _vd=$(LD_LIBRARY_PATH=$_vb timeout 60 "$_vb/llama-server" --list-devices 2>&1)
    # present but unloadable (review cl-i679): the libraries the driver needs that the system does not resolve
    _vm=
    for _vl in /usr/lib/x86_64-linux-gnu/libvulkan_radeon.so; do
        [ -e "$_vl" ] && _vm=$(ldd "$_vl" 2> /dev/null | awk '/not found/ { printf "%s ", $1 }')
    done
    # the 1-token run: the smallest GGUF (<= 4 GB) already in Lemonade's cache (--fetch stages the hrx-placement 4B)
    # (not a drafter or projector: vulkan_gguf_ok - the rc2 check picked the Inkling dspark drafter, which cannot load alone)
    _vg=$(find "${HF_HOME:-$_vlem/huggingface}/hub" -name '*.gguf' -size -4G -size +100M 2> /dev/null | while IFS= read -r _x; do
          vulkan_gguf_ok "$_x" && printf '%s %s\n' "$(stat -c %s "$_x" 2> /dev/null)" "$_x"; done | sort -n | head -1 | cut -d' ' -f2-)
    if [ -n "$_vg" ] && [ -x "$_vb/llama-bench" ]; then
        # GPU work: through box-hold where there is one (review cl-i679: the shared dev box runs this same check), with
        # a short wait - a busy GPU is said, never shared
        _vh=0
        if command -v box-hold > /dev/null 2>&1; then
            _vh=1
            _vo=$(BOX_HOLD_WAIT="${ONEBIT_CHECK_VULKAN_WAIT:-600}" BOX_HOLD_WHO="release-check vulkan 1-token" \
                box-hold gpu env LD_LIBRARY_PATH="$_vb" timeout 300 "$_vb/llama-bench" -m "$_vg" -ngl 99 -p 0 -n 1 -r 1 -o md 2>&1); _vrc=$?
        else
            _vo=$(LD_LIBRARY_PATH=$_vb timeout 300 "$_vb/llama-bench" -m "$_vg" -ngl 99 -p 0 -n 1 -r 1 -o md 2>&1); _vrc=$?
        fi
        if [ "$_vh" = 1 ] && [ "$_vrc" = 4 ]; then _vr=busy
        elif printf '%s' "$_vo" | grep -q '| *Vulkan *|'; then _vr="ok Vulkan backend, 1 token on $(basename "$_vg")"
        else _vr="fail llama-bench did not run on Vulkan: $(printf '%s' "$_vo" | tail -n 2 | tr '\n' ' ' | cut -c1-120)"; fi
    fi
fi
VK=$(vulkan_verdict "$_vi" "$_vd" "$_vr" "${_vm:-}")
case "$VK" in
    PASS*) pass vulkan "${VK#PASS }" ;;
    SKIP*) skip vulkan "${VK#SKIP }" ;;
    *)     fail vulkan "${VK#FAIL }" ;;
esac
# root's password FIELD goes straight into the verdict and is never echoed
if [ -r /etc/shadow ]; then RP=$(root_password_verdict "$(awk -F: '$1 == "root" { print $2; exit }' /etc/shadow)")
else RP=$(root_password_verdict UNREADABLE); fi
case "$RP" in
    PASS*) pass root-password "${RP#PASS }" ;;
    *)     fail root-password "${RP#FAIL }" ;;
esac
# the same, in every squashfs layer of the image (the effective /etc/shadow above can be a save-layer copy that hides
# them, and a lower layer is what a fresh install or a cleared save layer reads)
_lrn=0 _lrb=
_lrl=$(awk '$2 == "/" && $3 == "overlay" { n = split($4, o, ","); for (i = 1; i <= n; i++) if (o[i] ~ /^lowerdir=/) { sub(/^lowerdir=/, "", o[i]); print o[i]; exit } }' /proc/mounts 2> /dev/null)
_ifs=$IFS; IFS=:
for _le in $_lrl; do
    for _lm in "/initrd$_le" "$_le"; do
        awk -v m="$_lm" '$2 == m && $3 == "squashfs" { f = 1 } END { exit !f }' /proc/mounts 2> /dev/null || continue
        [ -f "$_lm/etc/shadow" ] || break
        _lrn=$((_lrn + 1))
        if [ -r "$_lm/etc/shadow" ]; then
            case "$(root_password_verdict "$(awk -F: '$1 == "root" { print $2; exit }' "$_lm/etc/shadow")")" in PASS*) ;; *) _lrb="${_lrb:+$_lrb }${_lm##*/}" ;; esac
        else
            _lrb="${_lrb:+$_lrb }${_lm##*/}(unreadable)"
        fi
        break
    done
done
IFS=$_ifs
LR=$(layers_root_verdict "$_lrn" "$_lrb")
case "$LR" in
    PASS*) pass layers-root-password "${LR#PASS }" ;;
    SKIP*) skip layers-root-password "${LR#SKIP }" ;;
    *)     fail layers-root-password "${LR#FAIL }" ;;
esac
ND=$(node_verdict "$_nd_pup" "$_nd_v" "$_nd_pv" "$_nd_pre" "$_nd_mnt")
case "$ND" in
    PASS*) pass node "${ND#PASS }" ;;
    SKIP*) skip node "${ND#SKIP }" ;;
    *)     fail node "${ND#FAIL }" ;;
esac

# engine#3350: Lemonade can hold the models for heavy work (1bit-heavy); the cycle runs only when nothing is loaded
_hd_body=/tmp/1bit-hold-body.$$
_hd_s=$(auth_status "$API/api/v1/hold"); _hd_b=$(auth_get "$API/api/v1/hold")
_hd_n=$(auth_get "$API/api/v1/health" | tr -d ' \n' | sed -n 's/.*"all_models_loaded":\[\([^]]*\)\].*/\1/p' | grep -o '"model_name"' | wc -l)
_hd_c=
if [ "$_nd_pup" = 1 ] && [ "$_hd_s" = 200 ] && [ "${_hd_n:-0}" = 0 ]; then
    case "$_hd_b" in *'"active":true'*) ;; *)
        # post_watch_once prints "<status> <Retry-After>" (the NPU rows need both), so take the status field: comparing the
        # whole string to 200 read "200 " as a refusal and FAILed every hold cycle, the v2026.49-rc1 QEMU run included
        _st=$(post_watch_once '{"reason":"release-check hold row","max_seconds":30}' "$API/api/v1/hold" "$_hd_body"); _st=${_st%% *}
        _id=$(sed -n 's/.*"hold_id":"\([^"]*\)".*/\1/p' "$_hd_body" 2>/dev/null)
        if [ "$_st" != 200 ] || [ -z "$_id" ]; then _hd_c="fail POST /api/v1/hold answered ${_st:-nothing}"
        else
            case "$(auth_get "$API/api/v1/hold")" in *'"active":true'*) _act=1 ;; *) _act=0 ;; esac
            _rs=$(post_watch_once "{\"hold_id\":\"$_id\"}" "$API/api/v1/hold/release" "$_hd_body"); _rs=${_rs%% *}
            case "$(auth_get "$API/api/v1/hold")" in *'"active":false'*) _gone=1 ;; *) _gone=0 ;; esac
            if [ "$_act" != 1 ]; then _hd_c="fail GET /api/v1/hold did not show the hold while it was taken"
            elif [ "$_rs" != 200 ]; then _hd_c="fail POST /api/v1/hold/release answered ${_rs:-nothing}"
            elif [ "$_gone" != 1 ]; then _hd_c="fail the hold was still active after its release"
            else _hd_c=ok; fi
        fi
        rm -f "$_hd_body" "$_hd_body.headers" ;;
    esac
fi
HD=$(hold_verdict "$_nd_pup" "$_hd_s" "$_hd_b" "${_hd_n:-0}" "$_hd_c")
case "$HD" in
    PASS*) pass hold "${HD#PASS }" ;;
    SKIP*) skip hold "${HD#SKIP }" ;;
    *)     fail hold "${HD#FAIL }" ;;
esac

# engine#3342: no release file shadowed by the save layer (the old code would run over this release)
_sh_inst=0; [ -e /data/.installed ] && _sh_inst=1
_sh_rc= _sh_out=
if [ "$_nd_pup" = 1 ] && [ "$_sh_inst" = 1 ] && [ -x /usr/local/bin/1bit-update ]; then
    _sh_out=$(/usr/local/bin/1bit-update --shadowed 2>&1); _sh_rc=$?
fi
SH=$(shadow_verdict "$_nd_pup" "$_sh_inst" "$_sh_rc" "$_sh_out")
case "$SH" in
    PASS*) pass shadow "${SH#PASS }" ;;
    SKIP*) skip shadow "${SH#SKIP }" ;;
    *)     fail shadow "${SH#FAIL }" ;;
esac

# ── the NPU's locked memory in force (the driver asks for unlimited; this fleet's own 99- file can override ours) ──
MEMLOCK_PID=${MEMLOCK_PID:-}
MEMLOCK_NAME=${MEMLOCK_NAME:-}
if [ -z "$MEMLOCK_PID" ]; then
    for _n in lemond 1bit; do
        _p=$(pgrep -x "$_n" 2>/dev/null | head -1)
        [ -n "$_p" ] && { MEMLOCK_PID=$_p; MEMLOCK_NAME=$_n; break; }
    done
fi
MEMLOCK_LIMITS=${MEMLOCK_LIMITS:-/proc/${MEMLOCK_PID:-0}/limits}
MLV=
if [ -n "$MEMLOCK_PID" ] && [ -r "$MEMLOCK_LIMITS" ]; then
    # the last field is the UNIT ("bytes"), the value is the field before it - $NF here reads "bytes" and looks like a
    # value that is not a number, which is the same $NF confusion as reading a path off a symlink line
    MLV=$(awk '/^Max locked memory/ {print $(NF-1)}' "$MEMLOCK_LIMITS" 2>/dev/null | head -1)
    MLV=${MLV:-}
fi
# the file whose value won: the LAST limits.d file in lexical order that mentions memlock at all
MLF=
for _c in $(ls "${LIMITS_D:-/etc/security/limits.d}"/*.conf 2>/dev/null | sort); do
    grep -qs 'memlock' "$_c" && MLF=$_c
done
if [ "$MLV" != unlimited ]; then
    _pf=${PROFILE_D:-/etc/profile.d}/90onboard-limits
    if [ -f "$_pf" ] && grep -qs 'ulimit -l unlimited' "$_pf"; then
        MLF="${MLF}${MLF:+, }$_pf (console sessions only)"
    fi
fi
ML=$(memlock_verdict "${MLV:-}" "${MEMLOCK_NAME:-}" "${MLF:-}")
case "$ML" in
    PASS*) pass memlock "${ML#PASS }" ;;
    SKIP*) skip memlock "${ML#SKIP }" ;;
    *)     fail memlock "${ML#FAIL }" ;;
esac


# ── the payload= label is consistent with the payload the image ships (engine#1557) ──────────────
if [ ! -f "$ID" ]; then
    skip payload-name "no $ID in this image build, so there is no payload label to read (an image older than the identity file is not wrong, it is silent)"
elif [ -n "${_id_gitsha:-}" ]; then
    skip payload-name "this image's identity is the mini schema (tag/engine/engine_sha256/built), which carries no payload= label and no ${PAYLOAD_DIR:-/opt/1bit-package}: there is nothing here to check"
elif [ ! -d "${PAYLOAD_DIR:-/opt/1bit-package}" ]; then
    skip payload-name "no ${PAYLOAD_DIR:-/opt/1bit-package} in this image, so the payload's own README cannot be read"
else
    PNV=$(payload_name_from_image "$ID" "${PAYLOAD_DIR:-/opt/1bit-package}")
    case "$PNV" in
        PASS*) pass payload-name "${PNV#PASS }" ;;
        SKIP*) skip payload-name "${PNV#SKIP }" ;;
        *)     fail payload-name "${PNV#FAIL }" ;;
    esac
fi

# ── every pinned CVE, judged against the kernel this image boots ─────────────────────────────────
_kver=$(uname -r 2>/dev/null)
# Kernel-headers packages do NOT carry the .c files the table names, so on a normal appliance this is absent and
# the version floor decides. When a source tree IS here it outranks the floor: a backport can carry the fix below
# the floor and a vendor tree can lack it above it. <cve> - one row, reported under kernel-cve-<lowercased cve>.
kernel_cve_row_check() {
    _ccve=$1
    _crow=$(kernel_cve_row "$_ccve") || return 0
    _cfile=${_crow%%|*}; _crest=${_crow#*|}
    _cfn=${_crest%%|*}; _crest=${_crest#*|}
    _cmarker=${_crest%%|*}
    _cpath= _ckind=absent
    for _d in "/usr/src/linux-headers-$_kver" "/usr/src/linux-source-$_kver" "/usr/src/linux-$_kver" /usr/src/linux "/lib/modules/$_kver/build"; do
        if [ -f "$_d/$_cfile" ]; then _cpath="$_d/$_cfile"; break; fi
    done
    [ -n "$_cpath" ] && _ckind=$(kernel_cve_source_verdict "$_cpath" "$_cfn" "$_cmarker")
    _cv=$(kernel_cve_verdict "$_ccve" "$_kver" "$_ckind")
    _cname=$(printf '%s' "$_ccve" | tr 'A-Z' 'a-z')
    case "$_cv" in
        PASS*) pass "kernel-$_cname" "${_cv#PASS }" ;;
        *)     fail "kernel-$_cname" "${_cv#FAIL }" ;;
    esac
}

# Remote, unauthenticated UAF in the IPv4 request-socket path; the fix frees ireq_opt with kfree_rcu in
# tcp_v4_reqsk_destructor. An appliance is exactly the thing this CVE is aimed at: a listening socket someone
# else can reach - so the released kernel's standing on it is a release fact, not a distro footnote.
kernel_cve_row_check CVE-2026-98432

# "USB2Shell" fires during AUTOMATIC scan, before any login or mount, and on this image nothing userspace does can
# stop it: CONFIG_USB_STORAGE=y (the boot medium is the USB stick, so the driver cannot be dropped) with
# CONFIG_USB_UAS=m. The kernel fix is the mitigation - this row is what keeps a future pin from going back below it.
kernel_cve_row_check CVE-2026-98232

# engine#3836: the AMD rows of docs/security-mitigations.md, which named each fix commit and each commit's ancestry of
# the v7.4-rc4 tag but had no row that would catch a future pin falling below a fix. The amdkfd three leak GPU memory
# or another process's details to an unprivileged client, amdgpu takes a submission too large for kvmalloc(), and the
# AMD IOMMU reads past its device table (the kernel side of AMD-SB-3060 / CVE-2024-21963). Same fail-closed rule as the
# two above: a source tree that lacks the fix convicts, one that has it acquits, and with no tree the version floor
# decides - so a pre-release below the floor is a FAIL, not a benefit of the doubt.
kernel_cve_row_check CVE-2026-97496
kernel_cve_row_check CVE-2026-97422
kernel_cve_row_check CVE-2026-99867
kernel_cve_row_check CVE-2026-99869
kernel_cve_row_check CVE-2026-99591
# engine#3831: the firmware side of the AMD rows. INFO, not a row (see bios_pi_note).
_bios_id=$(cd /sys/class/dmi/id 2> /dev/null && printf '%s %s (%s)' "$(cat bios_vendor 2> /dev/null)" "$(cat bios_version 2> /dev/null)" "$(cat bios_date 2> /dev/null)")
say "info  bios-pi : $(bios_pi_note "$_bios_id" "$(bios_agesa_string)")"
# engine#3831: the CPU microcode the box runs, and whether 1bit OS's early microcode or the BIOS put it there. INFO.
_ucpu=$(awk -F': *' '/^cpu family/ {f = $2} /^model[[:space:]]*:/ {m = $2} /^stepping/ {s = $2} /^microcode/ {u = $2}
                     /^$/ {exit} END {printf "%s %s %s %s", f, m, s, u}' /proc/cpuinfo 2> /dev/null)
read -r _uf _um _us _uu << EOF_UCPU
$_ucpu
EOF_UCPU
_urev=$(cat /sys/devices/system/cpu/cpu0/microcode/version 2> /dev/null || printf '%s' "${_uu:-}")
# the boot lines: the kernel ring buffer (the image boots with log_buf_len=32M), else this boot's journal on a host
_ulog=$(dmesg 2> /dev/null | grep 'microcode: ' | head -5)
[ -n "$_ulog" ] || _ulog=$(journalctl -k -b -q --no-pager 2> /dev/null | grep 'microcode: ' | head -5)
say "info  microcode : $(ucode_note "${_uf:-}" "${_um:-}" "${_us:-}" "$_urev" "$_ulog")"
say ""
# The back-off leaves a trace: a run that only passed because the partition freed in time must say so, or the next
# person reads a clean transcript and believes nothing was ever refused.
NPU_WAITED=$(awk '{s += $1} END {print s + 0}' "$NPU_WAITFILE" 2>/dev/null)
# engine#3773: the MES firmware each amdgpu GPU runs (fw_version sysfs). INFO, never a row.
for _mf in /sys/class/drm/card[0-9]*/device/fw_version/mes_fw_version; do
    [ -r "$_mf" ] || continue
    _mdir=${_mf%/fw_version/mes_fw_version}; _mcard=${_mdir%/device}; _mcard=${_mcard##*/}
    say "info  mes-fw : $(mesfw_note "$_mcard" "$(cat "$_mdir/device" 2> /dev/null)" "$(cat "$_mf" 2> /dev/null)" \
        "$(cat "$_mdir/fw_version/mes_kiq_fw_version" 2> /dev/null)")"
done
[ "${NPU_WAITED:-0}" -gt 0 ] 2>/dev/null && say "info  npu-wait : $NPU_WAITED s spent backing off on code 102 (a client had just released the partition; the window is ~2 s)"
RC_FOOTER=1
# engine#3353: the footer states all three counts, and SUMMARY is the line a release note copies. v2026.48's footer said
# "RESULT: PASS (39 checks, no failures)" over 33 PASS / 6 SKIP, and the release notes repeated it as "39 of 39".
say "SUMMARY: rows=$ROWS pass=$PASSES skip=$SKIPS fail=$FAILS${SKIPPED:+ skipped=$SKIPPED}"
if [ "$FAILS" = 0 ]; then
    say "RESULT: PASS ($ROWS rows: $PASSES PASS, $SKIPS SKIP, 0 FAIL)"
    [ "$SKIPS" = 0 ] || say "Not passed, skipped: $(printf '%s' "$SKIPPED" | sed 's/,/, /g') - each SKIP line above says why; a release note counts $PASSES of $ROWS as passing"
    # Name only the rows that actually skipped. On the 2026-11-02 live boot four of these five PASSED on the board and
    # this line still listed all five as skipped "here", which puts a false statement in the release evidence file.
    [ -z "$HW_SKIPPED" ] || say "Hardware-only rows (SKIP here): $HW_SKIPPED - they need the Strix Halo GPU and NPU."
    exit 0
fi
say "RESULT: FAIL ($FAILS of $ROWS rows failed: $PASSES PASS, $SKIPS SKIP, $FAILS FAIL)"
exit 1
