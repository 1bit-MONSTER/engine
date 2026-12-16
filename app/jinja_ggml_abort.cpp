// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// engine#2138: the one ggml symbol the fork's chat-template sources reach for.
//
// From llama.cpp #327 on, common/jinja/value.cpp works through common_json (common/json.cpp), and
// json.cpp routes nlohmann's JSON_ASSERT to GGML_ASSERT, which calls ggml_abort(). onebit_jinja
// carries this definition for the binaries that link it without ggml: the same message ggml prints
// (file:line: text) on stderr, then abort(). It has no abort callback and no backtrace, because
// nothing in those binaries sets one.
//
// Two link shapes compile onebit_jinja:
//   * a test that links onebit_jinja and no ggml -- this definition is what resolves ggml_abort;
//   * `1bit` with ONEBIT_LLAMA_INPROC=ON (the default): the in-process fork links ggml into the
//     binary, and libggml-base.a (ggml.c) defines ggml_abort itself. With the fork's default shared
//     libraries the archive member was never pulled in, so the duplicate stayed invisible; in the
//     static build the package ships (BUILD_SHARED_LIBS=OFF -- one binary, no libggml.so beside it,
//     scripts/package-linux.sh) both definitions reach ld and it refuses "multiple definition of
//     ggml_abort". The definition is therefore weak: a weak definition still satisfies an undefined
//     reference, and ggml's strong definition wins wherever both are linked.
#include "ggml.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

#if defined(__GNUC__) || defined(__clang__)
#define ONEBIT_JINJA_WEAK __attribute__((weak))
#else
#define ONEBIT_JINJA_WEAK
#endif

extern "C" ONEBIT_JINJA_WEAK void ggml_abort(const char* file, int line, const char* fmt, ...) {
    std::fflush(stdout);
    char message[2048];
    const int offset = std::snprintf(message, sizeof message, "%s:%d: ", file, line);
    va_list args;
    va_start(args, fmt);
    if (offset >= 0 && size_t(offset) < sizeof message) std::vsnprintf(message + offset, sizeof message - size_t(offset), fmt, args);
    va_end(args);
    std::fprintf(stderr, "%s\n", message);
    std::abort();
}
