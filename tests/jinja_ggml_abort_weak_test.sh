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
# tests/jinja_ggml_abort_weak_test.sh <libonebit_jinja.a> <C++ compiler> -- app/jinja_ggml_abort.cpp defines
# ggml_abort weakly, so onebit_jinja links both without ggml (the standalone tests) and beside ggml's own
# definition in a static 1bit (BUILD_SHARED_LIBS=OFF, the shape scripts/package-linux.sh ships).
#
# A strong definition here links fine while ggml is shared (its archive member is never pulled in) and fails
# only in the static build -- which CI does not configure -- so the property is held on the archive itself:
# nm must show `W ggml_abort`, and a link against a strong definition must choose the strong one.
set -uo pipefail

lib=${1:?usage: jinja_ggml_abort_weak_test.sh <libonebit_jinja.a> <C++ compiler>}
cxx=${2:?usage: jinja_ggml_abort_weak_test.sh <libonebit_jinja.a> <C++ compiler>}
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd -- "$here/.." && pwd)
fails=0
check() {  # check <ok|fail> <what>
    if [ "$1" = ok ]; then printf 'ok   %s\n' "$2"; else printf 'FAIL %s\n' "$2"; fails=$((fails + 1)); fi
}
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT

if [ ! -f "$lib" ]; then
    echo "FAIL no archive at $lib"
    exit 1
fi
nm=${NM:-nm}
command -v "$nm" > /dev/null 2>&1 || { echo "FAIL no nm ($nm) to read $lib"; exit 1; }

# 1. the definition in the built archive is weak
syms=$("$nm" --defined-only "$lib" 2>/dev/null | awk 'NF >= 3 && $3 == "ggml_abort" { print $2 }')
[ "$syms" = "W" ] && check ok "libonebit_jinja.a defines ggml_abort weakly (nm: W ggml_abort)" ||
    check fail "libonebit_jinja.a defines ggml_abort weakly (nm says '${syms:-<none>}', expected W)"

# 2. a caller resolves it when no ggml is linked (what the standalone tests do)
cat > "$tmp/caller.cpp" <<'CPP'
#include "ggml.h"
int main() { ggml_abort("jinja_test.cpp", 1, "weak definition resolves without ggml"); return 0; }
CPP
cat > "$tmp/strong.cpp" <<'CPP'
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
extern "C" void ggml_abort(const char* file, int line, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    std::fprintf(stderr, "STRONG %s:%d ", file, line);
    std::vfprintf(stderr, fmt, args);
    std::fputc('\n', stderr);
    va_end(args);
    std::exit(0);
}
CPP
ggml_inc=${ONEBIT_GGML_INCLUDE:-$root/third_party/llama.cpp/ggml/include}
inc=(-I"$ggml_inc")
"$cxx" -std=c++17 -o "$tmp/without_ggml" "$tmp/caller.cpp" "$root/app/jinja_ggml_abort.cpp" "${inc[@]}" 2> "$tmp/without_ggml.err"
if [ $? != 0 ]; then
    check fail "the weak definition links without ggml (standalone tests' shape): $(tail -2 "$tmp/without_ggml.err" | tr '\n' ' ')"
else
    check ok "the weak definition links without ggml (standalone tests' shape)"
    # sh reports the abort as a plain exit status (134), so the script's own stderr stays clean
    sh -c '"$1" 2> "$2"' sh "$tmp/without_ggml" "$tmp/without_ggml.out" > /dev/null 2>&1
    grep -q "jinja_test.cpp:1: weak definition resolves without ggml" "$tmp/without_ggml.out" &&
        check ok "and is the definition that runs (message + abort, no unresolved symbol)" ||
        check fail "and is the definition that runs ($(head -1 "$tmp/without_ggml.out"))"
fi

# 3. beside a strong definition the link succeeds and the strong one is chosen (1bit's static shape)
"$cxx" -std=c++17 -o "$tmp/with_strong" "$tmp/caller.cpp" "$root/app/jinja_ggml_abort.cpp" "$tmp/strong.cpp" "${inc[@]}" 2> "$tmp/with_strong.err"
if [ $? != 0 ]; then
    check fail "weak + strong link together: $(tail -2 "$tmp/with_strong.err" | tr '\n' ' ')"
else
    check ok "weak + strong link together (the static 1bit's shape: no duplicate definition)"
    "$tmp/with_strong" 2> "$tmp/with_strong.out"
    grep -q "^STRONG " "$tmp/with_strong.out" && check ok "the strong definition wins at run time" ||
        check fail "the strong definition wins at run time ($(head -1 "$tmp/with_strong.out"))"
fi

# 4. negative control: the check can fail -- two strong definitions are refused
sed 's/^#define ONEBIT_JINJA_WEAK __attribute__((weak))$/#define ONEBIT_JINJA_WEAK/' "$root/app/jinja_ggml_abort.cpp" > "$tmp/strong_abort.cpp"
"$cxx" -std=c++17 -o "$tmp/two_strong" "$tmp/caller.cpp" "$tmp/strong_abort.cpp" "$tmp/strong.cpp" "${inc[@]}" 2> /dev/null
[ $? != 0 ] && check ok "negative control: two strong definitions are refused" ||
    check fail "negative control: two strong definitions were accepted"

[ "$fails" = 0 ] && echo "PASS" || echo "$fails failed"
[ "$fails" = 0 ]
