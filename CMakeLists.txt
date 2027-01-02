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
cmake_minimum_required(VERSION 3.24)
# The engine needs GCC 16: C++26 std::simd (<simd>) is in libstdc++ from GCC 16.
# Pick gcc-16 / g++-16 when no compiler was chosen and they are installed.
if(NOT CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  find_program(ONEBIT_GXX16 g++-16)
  find_program(ONEBIT_GCC16 gcc-16)
  if(ONEBIT_GXX16 AND ONEBIT_GCC16)
    set(CMAKE_C_COMPILER "${ONEBIT_GCC16}")
    set(CMAKE_CXX_COMPILER "${ONEBIT_GXX16}")
  endif()
endif()
project(onebit_engine VERSION 0.0.1 LANGUAGES C CXX)
if(APPLE)
    enable_language(OBJC OBJCXX)  # engine#3883: ggml-metal's .m sources; without it they compile as C
endif()
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 16)
  message(FATAL_ERROR "The engine needs GCC 16 or newer for C++26 std::simd; found "
                      "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}. Install g++-16 or pass "
                      "-DCMAKE_CXX_COMPILER=g++-16 -DCMAKE_C_COMPILER=gcc-16.")
endif()

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# engine#3883 (P4 on hardware, 12-29): CMake derives CUDA's dialect from CXX's when CMAKE_CUDA_STANDARD is unset, and
# nvcc has no C++26, so ggml-cuda failed to configure on the first real NVIDIA box. ggml-cuda is C++17 code.
if(NOT DEFINED CMAKE_CUDA_STANDARD)
    set(CMAKE_CUDA_STANDARD 17)
endif()

# Every string the build bakes in (asserts, log prefixes, __FILE__) has to name a path that exists in
# the package, not on the machine that built it: the shipped binaries are gated on it
# (scripts/pack-elf.sh, pack_artifact_hygiene). -ffile-prefix-map covers -fmacro-prefix-map and
# -fdebug-prefix-map on GCC and clang alike; ONEBIT_PATH_MAPS is also handed to the externals below.
set(ONEBIT_PATH_MAP_FLAGS
    "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=."
    "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build"
    CACHE STRING "Compiler flags that rewrite build-machine paths out of embedded strings")
add_compile_options(${ONEBIT_PATH_MAP_FLAGS})

# The public binary drop (docs/releases.md): prebuilt proprietary parts for a source build outside
# the org. Sets ONEBIT_BINARY_DROP_* and verifies the drop; a no-op when ONEBIT_BINARY_DROP is unset.
include(cmake/binary_drop.cmake)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

enable_testing()

# Components are ported in the order listed in docs/PORTING.md.

# ── The engine binary: `1bit serve`, an OpenAI-compatible API (docs/serve.md)
# The engine is a backend a host such as Lemonade launches; it no longer embeds
# one. JSON and the HTTP server/client are pinned here, at the commits the
# engine used before (nlohmann/json v3.11.3, cpp-httplib v0.47.0).
include(FetchContent)
if(WIN32)
    # Windows 10 or later: cpp-httplib's floor; the headers leave out min/max macros
    add_compile_definitions(_WIN32_WINNT=0x0A00 WINVER=0x0A00 NOMINMAX WIN32_LEAN_AND_MEAN)
    # MinGW's headers lack GetAddrInfoExCancel; the engine only ever connects to 127.0.0.1
    set(HTTPLIB_USE_NON_BLOCKING_GETADDRINFO OFF CACHE BOOL "" FORCE)
    if(MINGW)
        # one self-contained 1bit.exe: the C++ runtime linked in, not beside it as DLLs
        add_link_options(-static)
        # engine#3883 Windows step 1: with ggml's backend DLLs beside 1bit.exe (BUILD_SHARED_LIBS for GGML_BACKEND_DL),
        # each DLL links its own static runtime; without --exclude-libs ggml-base.dll re-exported libgcc's unwinder and
        # every ggml-cpu-*.dll failed with "multiple definition of `_Unwind_Resume'".
        add_link_options($<$<NOT:$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>>:LINKER:--exclude-libs,ALL>)
        # the POSIX calls the unit tests and tools use that MinGW-w64 lacks (app/windows/posix_compat.h)
        add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-include$<SEMICOLON>${CMAKE_SOURCE_DIR}/app/windows/posix_compat.h>)
    # POSIX open()/fopen() are binary; the MSVCRT default is text mode, which rewrites every \n byte a GGUF, a cache
    # file or a fixture writes. MinGW's binmode.o sets the process default (_fmode = _O_BINARY) for every executable.
    find_file(ONEBIT_MINGW_BINMODE binmode.o PATHS ${CMAKE_FIND_ROOT_PATH} PATH_SUFFIXES lib NO_DEFAULT_PATH REQUIRED)
    add_link_options($<$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>:${ONEBIT_MINGW_BINMODE}>)
    endif()
endif()
find_package(Threads REQUIRED)
set(JSON_BuildTests OFF CACHE INTERNAL "")
FetchContent_Declare(json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG 9cca280a4d0ccf0c08f47a99aa71d1b0e52f8d03)  # v3.11.3
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG fe332fa06bac76a1c6d402c08f414052999347da)  # v0.47.0
# engine#2324: images in a chat request arrive as PNG or JPEG bytes; stb_image decodes them (one header, public domain /
# MIT). It has no CMakeLists, so it is only fetched; app/stb_image_impl.cpp compiles it with PNG, JPEG and PNM only.
FetchContent_Declare(stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG 9600522de53973336fa033a289858a4354cbb04c)
FetchContent_MakeAvailable(json httplib stb)
# engine#2482: httplib caps an application/x-www-form-urlencoded body at 8192 bytes (its default for
# CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH) and answers 413. `curl -d` labels a JSON body that way, so every
# request over 8 KB sent like that was refused. No engine route takes a form, but a form-labelled body is still
# parsed into req.params after it is buffered: a dedupe copy per '&' segment plus the decoded key and value, so its
# peak is about 3x the body, where a JSON-labelled body is buffered once (up to CPPHTTPLIB_PAYLOAD_MAX_LENGTH,
# 100 MiB). 16 MiB keeps that peak near 48 MiB and is far above any real request (long prompts, base64 images).
# On the INTERFACE target, so every translation unit that includes httplib.h through it gets the same value.
target_compile_definitions(httplib INTERFACE CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=16777216)
# engine#3158: httplib's client adds "Expect: 100-continue" to every request body >= 1024 bytes
# (CPPHTTPLIB_EXPECT_100_THRESHOLD, default 1024). The pinned loom-serve closes such a connection without answering,
# so the Loom route answered 502 "backend did not answer" to every real prompt (measured: a 1067-byte chat request
# fails in 0.2 ms, 1059 bytes is served). 0 turns the header off. Every backend serve talks to (llama-server,
# loom-serve) is on loopback, where a 100-continue round trip saves nothing.
target_compile_definitions(httplib INTERFACE CPPHTTPLIB_EXPECT_100_THRESHOLD=0)

# config/laya-first.json (the routing table, docs/laya-first.md §4) is compiled in like
# config/recipes.json; `1bit laya-first --laya-first FILE` replaces it at run time.
# engine#2858: `1bit --version` says which checkout produced this binary, because a shipped binary drop is exactly
# the artefact whose provenance nobody can see. The bench tree gets the same stamp in tools/ci/bench_stamp.py; this
# is the copy that travels. A missing submodule prints `unknown` rather than the parent checkout's sha -- `git -C
# <missing dir>` walks UP to the enclosing repository, which is how a stamp naming the engine three times looks
# complete and says nothing.
# No lowering field here: the lowering is read from the code objects the build EMITS (bench_stamp.py reads any
# .hsaco's `.comment`), and at configure time there are none. A field here could only say `unknown` and contradict
# the tree stamp about the same build.
# ONEBIT_BUILD_ENGINE wins over `git rev-parse HEAD` because a CI checkout's HEAD is actions/checkout's SYNTHETIC
# merge commit: one job printed `engine 0210b23a669c` from the binary and `engine 2767c7914585` from its own stamp
# (run 44682796555, 11-20). Two stamps of one build that disagree are worse than neither.
if (DEFINED ENV{ONEBIT_BUILD_ENGINE} AND NOT "$ENV{ONEBIT_BUILD_ENGINE}" STREQUAL "")
    set(ONEBIT_STAMP_ENGINE "$ENV{ONEBIT_BUILD_ENGINE}")
else ()
    execute_process(COMMAND git rev-parse --short=12 HEAD WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                    OUTPUT_VARIABLE ONEBIT_STAMP_ENGINE OUTPUT_STRIP_TRAILING_WHITESPACE
                    RESULT_VARIABLE _stamp_rc ERROR_QUIET)
    if (NOT _stamp_rc EQUAL 0)
        set(ONEBIT_STAMP_ENGINE "unknown")
    endif ()
endif ()
# .git is a FILE in a submodule checkout, so EXISTS is the right test for "this is its own tree"
foreach (_sub llama.cpp hrx-system)
    string(REPLACE "." "_" _var ${_sub})
    string(REPLACE "-" "_" _var ${_var})
    if (EXISTS ${CMAKE_SOURCE_DIR}/third_party/${_sub}/.git)
        execute_process(COMMAND git -C ${CMAKE_SOURCE_DIR}/third_party/${_sub} rev-parse --short=12 HEAD
                        OUTPUT_VARIABLE _sha OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _rc ERROR_QUIET)
        if (NOT _rc EQUAL 0)
            set(_sha "unknown")
        endif ()
        set(ONEBIT_STAMP_${_var} "${_sha}")
    else ()
        set(ONEBIT_STAMP_${_var} "unknown")
    endif ()
endforeach ()
string(TIMESTAMP ONEBIT_STAMP_WHEN "%Y-%m-%dT%H:%M:%SZ" UTC)
file(WRITE ${CMAKE_BINARY_DIR}/generated/onebit_build_stamp.h
     "// generated by CMakeLists.txt: where this binary came from (engine#2858)\n#pragma once\n"
     "static const char kBuildStamp[] = \"engine ${ONEBIT_STAMP_ENGINE} llama.cpp ${ONEBIT_STAMP_llama_cpp} hrx-system ${ONEBIT_STAMP_hrx_system} built ${ONEBIT_STAMP_WHEN}\";\n")
file(READ ${CMAKE_SOURCE_DIR}/config/laya-first.json ONEBIT_LAYA_FIRST_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/laya_first_default.h
     "// generated from config/laya-first.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultLayaFirstJson[] = R\"ONEBITLAYAFIRST(${ONEBIT_LAYA_FIRST_JSON})ONEBITLAYAFIRST\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/config/laya-first.json)
# engine#2263: the Q4NX cache's sweep, below both of its callers: `onebit` (serve start, `1bit q4nx-cache`) and onebit_npu
# (npu/q4nx_device.cpp, the conversion that writes entries). Its own library so each binary links exactly one copy.
add_library(onebit_q4nx_cache STATIC npu/q4nx_cache_sweep.cpp)
target_include_directories(onebit_q4nx_cache PUBLIC ${CMAKE_SOURCE_DIR}/npu)
add_executable(onebit app/main.cpp app/serve.cpp app/recipes.cpp app/pm.cpp app/pm_plan.cpp app/zaya_plan.cpp
                     app/route_serve.cpp app/route_eval.cpp app/laya_checkpoint.cpp app/laya_first.cpp
                     app/embed_serve.cpp app/embed_model.cpp app/q4nx_cache.cpp app/ple_shards.cpp
                     app/hf2gguf.cpp app/hf_pack.cpp app/osmos_pack.cpp app/exl3_loader.cpp app/image_pack.cpp app/image_gen.cpp app/image_serve.cpp)
if(WIN32)
    # engine#3883 Windows step 1: the executable's manifest (UTF-8 code page, long paths), app/windows/1bit.manifest
    enable_language(RC)
    target_sources(onebit PRIVATE app/windows/1bit.rc)
    # 1bit.exe sits beside the DLLs it imports and loads (ggml*.dll, libllama.dll, ggml-cpu-*.dll, ggml-vulkan.dll):
    # Windows resolves imports and ggml_backend_load_best() searches from the executable's own directory.
    set_target_properties(onebit PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    # tools/windows/wine-ctest.sh selects the tests this emulator runs (a target .exe), so it reads it from the cache.
    set(ONEBIT_WINDOWS_EMULATOR "${CMAKE_CROSSCOMPILING_EMULATOR}" CACHE INTERNAL "engine#3883: the cross build's test emulator")
endif()
# config/recipes.json (tuned llama-server settings per model and route, docs/recipes.md) is
# compiled in as serve's default recipes; --recipes replaces them at run time.
file(READ ${CMAKE_SOURCE_DIR}/config/recipes.json ONEBIT_RECIPES_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/recipes_default.h
     "// generated from config/recipes.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultRecipesJson[] = R\"ONEBITRECIPES(${ONEBIT_RECIPES_JSON})ONEBITRECIPES\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/config/recipes.json)
# config/pm-experts.json (the Project Manager's experts, docs/pm.md) is compiled in the same way;
# `serve --pm-experts FILE` replaces it at run time.
file(READ ${CMAKE_SOURCE_DIR}/config/pm-experts.json ONEBIT_PM_EXPERTS_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/pm_experts_default.h
     "// generated from config/pm-experts.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultPmExpertsJson[] = R\"ONEBITPM(${ONEBIT_PM_EXPERTS_JSON})ONEBITPM\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/config/pm-experts.json)
# config/zaya-plan.schema.json (the plan contract, docs/zaya-plan.md) is compiled in for the same reason:
# the plan executor (app/pm_plan.cpp) refuses a plan with the validator's own message, and it must be
# refusing against the schema this tree ships, wherever serve is started from.
file(READ ${CMAKE_SOURCE_DIR}/config/zaya-plan.schema.json ONEBIT_ZAYA_PLAN_SCHEMA_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/zaya_plan_schema_default.h
     "// generated from config/zaya-plan.schema.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultPlanSchemaJson[] = R\"ONEBITZAYAPLAN(${ONEBIT_ZAYA_PLAN_SCHEMA_JSON})ONEBITZAYAPLAN\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/config/zaya-plan.schema.json)
# config/laya-models-pm.json (the PM's roster, docs/laya-models-pm.md) is the table the plan executor
# resolves a subtask's `kind` through, so `kind` and the router's classes cannot drift; `--pm-plan-roster`
# replaces it at run time.
file(READ ${CMAKE_SOURCE_DIR}/config/laya-models-pm.json ONEBIT_PM_ROSTER_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/pm_roster_default.h
     "// generated from config/laya-models-pm.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultPmRosterJson[] = R\"ONEBITPMROSTER(${ONEBIT_PM_ROSTER_JSON})ONEBITPMROSTER\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/config/laya-models-pm.json)
# config/template-pins.json (the chat-template sha256 expected per model, docs/serve.md "Chat template") is
# compiled in the same way; `serve --template-pin FILE` replaces it, `--no-template-pin` drops it.
file(READ ${CMAKE_SOURCE_DIR}/config/template-pins.json ONEBIT_TEMPLATE_PINS_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/template_pins_default.h
     "// generated from config/template-pins.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultTemplatePinsJson[] = R\"ONEBITTEMPLATE(${ONEBIT_TEMPLATE_PINS_JSON})ONEBITTEMPLATE\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/config/template-pins.json)
# config/templates/*.chat_template.jinja: the authors' verbatim GLM-5.3 / GLM-5.3-Flash templates
# (licences and provenance in config/templates/README.md), compiled in so 1bit serve can pass the
# authors' template to llama-server (--chat-template) instead of the stale one in a third-party GGUF.
file(READ ${CMAKE_SOURCE_DIR}/config/templates/glm-5.3-flash.chat_template.jinja ONEBIT_GLM53_FLASH_TEMPLATE)
file(READ ${CMAKE_SOURCE_DIR}/config/templates/glm-5.3.chat_template.jinja ONEBIT_GLM53_TEMPLATE)
file(WRITE ${CMAKE_BINARY_DIR}/generated/glm_templates_default.h
     "// generated from config/templates/glm-5.3*.chat_template.jinja by CMakeLists.txt\n#pragma once\n"
     "static const char kGlm53FlashChatTemplate[] = R\"ONEBITGLMTPL(${ONEBIT_GLM53_FLASH_TEMPLATE})ONEBITGLMTPL\";\n"
     "static const char kGlm53ChatTemplate[] = R\"ONEBITGLMTPL(${ONEBIT_GLM53_TEMPLATE})ONEBITGLMTPL\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
     ${CMAKE_SOURCE_DIR}/config/templates/glm-5.3-flash.chat_template.jinja
     ${CMAKE_SOURCE_DIR}/config/templates/glm-5.3.chat_template.jinja)
# registry/sampling-defaults.json (the authors' recommended sampling defaults per model family,
# applied by serve only to fields the request omits; docs/serve.md "Sampling defaults") is compiled in
# the same way; an explicit request field always wins and temperature <= 0 stays greedy.
file(READ ${CMAKE_SOURCE_DIR}/registry/sampling-defaults.json ONEBIT_SAMPLING_DEFAULTS_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/sampling_defaults_default.h
     "// generated from registry/sampling-defaults.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultSamplingDefaultsJson[] = R\"ONEBITSAMPLING(${ONEBIT_SAMPLING_DEFAULTS_JSON})ONEBITSAMPLING\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/registry/sampling-defaults.json)
# config/templates/deepseek4.jinja (the DeepSeek-V4 encoding as its authors define it, app/chat_template_override.h)
# is compiled in the same way: serve hands it to the llama-server child in place of a deepseek4 GGUF's own template.
file(READ ${CMAKE_SOURCE_DIR}/config/templates/deepseek4.jinja ONEBIT_TEMPLATE_DEEPSEEK4)
# config/templates/muse-glimmer.jinja (meta-models/Muse-Glimmer-30B chat_template.jinja, Apache-2.0, verbatim)
# is compiled in the same registry: both Muse-Glimmer catalogue GGUFs embed stale templates (missing
# response_format; unsloth also lacks the Reasoning effort -> Reasoning strength normalisation).
file(READ ${CMAKE_SOURCE_DIR}/config/templates/muse-glimmer.jinja ONEBIT_TEMPLATE_MUSE_GLIMMER)
file(WRITE ${CMAKE_BINARY_DIR}/generated/official_templates_default.h
     "// generated from config/templates/*.jinja by CMakeLists.txt\n#pragma once\n"
     "static const char kOfficialTemplateDeepseek4[] = R\"ONEBITDSV4TPL(${ONEBIT_TEMPLATE_DEEPSEEK4})ONEBITDSV4TPL\";\n"
     "static const char kOfficialTemplateMuseGlimmer[] = R\"ONEBITMUSETPL(${ONEBIT_TEMPLATE_MUSE_GLIMMER})ONEBITMUSETPL\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
     ${CMAKE_SOURCE_DIR}/config/templates/deepseek4.jinja
     ${CMAKE_SOURCE_DIR}/config/templates/muse-glimmer.jinja)
# config/loom-routes.json (model -> Loom card for the GPU route, docs/loom-route.md) is compiled in the same way;
# `serve --loom-routes FILE` replaces it. Shipped empty: every model takes the llama.cpp route until it passes the gate.
file(READ ${CMAKE_SOURCE_DIR}/config/loom-routes.json ONEBIT_LOOM_ROUTES_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/loom_routes_default.h
     "// generated from config/loom-routes.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultLoomRoutesJson[] = R\"ONEBITLOOM(${ONEBIT_LOOM_ROUTES_JSON})ONEBITLOOM\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/config/loom-routes.json)
# config/exl3-graphs.json (engine#4166 S4): the reviewed class -> graph tensor map the EXL3 loader reads; compiled
# into the binary like loom-routes.json. No kernels: the loader parses config + safetensors tables and maps tensors.
file(READ ${CMAKE_SOURCE_DIR}/config/exl3-graphs.json ONEBIT_EXL3_GRAPHS_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/exl3_graphs_default.h
     "// generated from config/exl3-graphs.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultExl3GraphsJson[] = R\"ONEBITEXL3(${ONEBIT_EXL3_GRAPHS_JSON})ONEBITEXL3\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/config/exl3-graphs.json)
# registry/loom-community.json (every Loom package on HF the pinned hrx-loom loads, docs/loom-route.md "Community
# packages") is compiled in the same way: `serve --allow-untested` serves an UNTESTED entry from it, `1bit models` lists it;
# `--loom-community FILE` replaces it. Data only: config/loom-routes.json stays the default route.
file(READ ${CMAKE_SOURCE_DIR}/registry/loom-community.json ONEBIT_LOOM_COMMUNITY_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/loom_community_default.h
     "// generated from registry/loom-community.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultLoomCommunityJson[] = R\"ONEBITCOMM(${ONEBIT_LOOM_COMMUNITY_JSON})ONEBITCOMM\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/registry/loom-community.json)
target_include_directories(onebit PRIVATE ${CMAKE_BINARY_DIR}/generated)
# The GGUF architectures the pinned llama.cpp fork builds a model for (registry/architectures.json,
# gguf_architectures.hrx, from tools/registry_build.py): serve refuses any other on hrx and cpu.
file(READ ${CMAKE_SOURCE_DIR}/registry/architectures.json _onebit_registry)
string(JSON _onebit_n_archs LENGTH "${_onebit_registry}" gguf_architectures hrx)
set(_onebit_archs "")
math(EXPR _onebit_last "${_onebit_n_archs} - 1")
foreach(_i RANGE ${_onebit_last})
    string(JSON _a GET "${_onebit_registry}" gguf_architectures hrx ${_i})
    string(APPEND _onebit_archs "    \"${_a}\",\n")
endforeach()
file(WRITE ${CMAKE_BINARY_DIR}/generated/hrx_archs.h
     "// generated from registry/architectures.json by CMakeLists.txt\n#pragma once\n"
     "static const char* const kHrxGgufArchs[] = {\n${_onebit_archs}};\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/registry/architectures.json)
set_target_properties(onebit PROPERTIES OUTPUT_NAME 1bit)
# engine#4452 (comment 7726343982): `1bit serve` starts tools/hrx-keepalive.c beside itself for every HRX route -- an
# idle second process on HRX0, without which a code publication on an otherwise idle device waits for another process.
# Plain C with dlopen (no ggml headers or link), so it is built with the host compiler next to 1bit and comes along with
# every `onebit` build.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(hrx_keepalive tools/hrx-keepalive.c)
    set_target_properties(hrx_keepalive PROPERTIES OUTPUT_NAME hrx-keepalive)
    target_link_libraries(hrx_keepalive PRIVATE ${CMAKE_DL_LIBS})
    add_dependencies(onebit hrx_keepalive)
endif()

# engine#1993: `1bit` is the OUTPUT NAME, not a target -- the target is `onebit`. With the MAKEFILE generator (CMake's
# default) the output file `1bit` in the build directory makes `--target 1bit` a satisfied FILE rule, so the command prints
# nothing, exits 0 and builds nothing while a stale binary keeps its old timestamp: a typo that succeeds, which is the
# failure this fleet pays for most. With Ninja the same command is not a trap: `1bit` there is the output-file rule of
# `onebit`, so `--target 1bit` rebuilds and relinks the binary (measured, CMake 4.2.3: a touched source, rc 0, new mtime).
# So this refusal is added ONLY for the Makefile generator, and it cannot be added for Ninja at all: a custom target with
# that name is a second rule for an output `onebit` already produces, which ninja rejects outright ("multiple rules generate
# 1bit") and Makefile absorbs as a phony. Deliberately not an alias: an alias that built `onebit` would keep the wrong name
# in everyone's fingers and logs.
if(CMAKE_GENERATOR MATCHES "Makefiles")
    add_custom_target(1bit
        COMMAND ${CMAKE_COMMAND} -E echo "error: the build target is onebit; 1bit is only its output file name. Nothing was built. Use: cmake --build <dir> --target onebit"
        COMMAND ${CMAKE_COMMAND} -E false
        VERBATIM)
endif()
target_link_libraries(onebit PRIVATE nlohmann_json::nlohmann_json httplib::httplib Threads::Threads onebit_q4nx_cache)

# ── The chat-template renderer (engine #963, docs/npu-chat-template.md) ──────
# The NPU chat route renders the container's own `chat_template` (app/npu_template.h) with the pinned
# llama.cpp fork's Jinja engine (`third_party/llama.cpp/common/jinja`, upstream's, the one
# `llama-server --jinja` uses) rather than with a second, weaker interpreter of the same language.
#
# The sources are the fork's, so they exist exactly when the submodule is checked out: the option
# defaults to that, and a tree that never initialised the submodules still builds -- without the
# renderer, which the load line and the route say out loud rather than rendering something else
# (app/npu_template.h). Nothing is downloaded at build time.
if(EXISTS ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/common/jinja/lexer.cpp)
    set(_onebit_jinja_default ON)
else()
    set(_onebit_jinja_default OFF)
endif()
option(ONEBIT_JINJA "Build the Jinja chat-template renderer from the llama.cpp submodule" ${_onebit_jinja_default})
if(ONEBIT_JINJA)
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/common/jinja/lexer.cpp)
        message(FATAL_ERROR "ONEBIT_JINJA=ON but third_party/llama.cpp/common/jinja is missing: "
                            "git submodule update --init third_party/llama.cpp")
    endif()
    set(_onebit_jinja_dir ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/common)
    add_library(onebit_jinja STATIC
        ${_onebit_jinja_dir}/jinja/lexer.cpp
        ${_onebit_jinja_dir}/jinja/parser.cpp
        ${_onebit_jinja_dir}/jinja/runtime.cpp
        ${_onebit_jinja_dir}/jinja/value.cpp
        ${_onebit_jinja_dir}/jinja/string.cpp
        ${_onebit_jinja_dir}/jinja/caps.cpp
        # jinja/value.cpp includes the fork's unicode.h, and these are its implementation
        ${_onebit_jinja_dir}/unicode.cpp)
    # engine#2138: from llama.cpp #327 on, jinja/value.cpp works through common_json (common/json.cpp),
    # whose JSON_ASSERT is GGML_ASSERT, which calls the one function that needs defining, ggml_abort();
    # app/jinja_ggml_abort.cpp carries it (weak: with ONEBIT_LLAMA_INPROC the in-process fork links ggml
    # and libggml-base.a defines ggml_abort too, so a static build would fail the link on a duplicate).
    target_sources(onebit_jinja PRIVATE ${_onebit_jinja_dir}/json.cpp ${CMAKE_SOURCE_DIR}/app/jinja_ggml_abort.cpp)
    target_include_directories(onebit_jinja PRIVATE ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include)
    target_include_directories(onebit_jinja PUBLIC ${_onebit_jinja_dir})
    target_link_libraries(onebit_jinja PUBLIC nlohmann_json::nlohmann_json)
    target_compile_definitions(onebit_jinja PUBLIC ONEBIT_JINJA=1)
    target_compile_definitions(onebit PRIVATE ONEBIT_JINJA=1)
    target_link_libraries(onebit PRIVATE onebit_jinja)
    # the weak ggml_abort above only shows at link time, and only in a static build, which CI does not do:
    # hold the property on the built archive (W ggml_abort) and prove it links beside a strong definition.
    add_test(NAME jinja_ggml_abort_weak COMMAND bash ${CMAKE_SOURCE_DIR}/tests/jinja_ggml_abort_weak_test.sh
             $<TARGET_FILE:onebit_jinja> ${CMAKE_CXX_COMPILER})
    message(STATUS "ONEBIT_JINJA=ON — the NPU chat route renders the container's own chat template")
else()
    message(STATUS "ONEBIT_JINJA=OFF — no chat-template renderer: the NPU chat route keeps ChatML (#963 option 1)")
endif()
# ── item 1 of engine#3848: the pinned fork linked in-process ─────────────────
# "the single 1bit binary is the loader" (owner, 12-05): llama + ggml are linked here so a model can be
# loaded and run in THIS process, instead of exec'ing llama-server as a child. The child stays behind a
# debug flag until the in-process route replaces it.
# The fork's own tools/tests/examples stay off: the engine needs the libraries, and its regression
# gate is tests/, not llama.cpp's.
#
# engine#4125 review, 12-12: this is the **CPU** ggml. `ggml-hrx` is NOT linked here, and `--ngl 999`
# on this binary therefore runs every layer on the CPU -- measured on a box-hold ticket: 29 of 29 layers
# "assigned to device CPU", no HRX device in the roster, with libggml-hrx.so only present in the
# separate `build/hrx/llama/` tree that cmake/hrx.cmake builds for llama-server. The earlier comment and
# option text here said "ggml-hrx", which was wrong. Serving in-process ON HRX needs the fork built
# with its HIP ggml and *that* single ggml linked -- the same one-ggml constraint that decided the
# stable-diffusion block below, not a flag on this one.
# engine#3864: image generation, in-process. `third_party/stable-diffusion.cpp` (MIT) is the ggml
# UNet/VAE/CLIP implementation this binary runs; the engine owns the pack recognition, the CLI and the
# OpenAI route, not a second diffusion stack. The submodule is optional exactly as llama.cpp is: a tree
# that never initialised it still builds and `1bit image` says the lane is not in this build.
set(_onebit_sd_default OFF)
if(EXISTS ${CMAKE_SOURCE_DIR}/third_party/stable-diffusion.cpp/CMakeLists.txt)
    set(_onebit_sd_default ON)
endif()
option(ONEBIT_SD "Build stable-diffusion.cpp in-process for image generation (engine#3864)" ${_onebit_sd_default})
option(ONEBIT_SD_HIP "Build stable-diffusion.cpp's HIP backend for image generation (TheRock/ROCm; needs hip_DIR, AMDDeviceLibs_DIR, CMAKE_HIP_COMPILER)" OFF)

option(ONEBIT_LLAMA_INPROC "Link the pinned llama.cpp fork (llama, ggml) into 1bit -- CPU only today" ON)
if(ONEBIT_LLAMA_INPROC)
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt)
        message(FATAL_ERROR "ONEBIT_LLAMA_INPROC=ON but third_party/llama.cpp is missing: "
                            "git submodule update --init third_party/llama.cpp")
    endif()
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # engine#3848 PR 0: link the fork's own server libraries into 1bit so the default GGUF route
        # can run llama_server_run_with_handle in this process (app/llama_embed.cpp). The server
        # libraries need the fork's common + tools; the Web UI and curl are not needed.
        set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_SERVER ON CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
        set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
        set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
    else()
        set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    endif()
    # engine#3848 item 1's GPU half, measured on a box-hold ticket: the HRX backend is a ggml BACKEND MODULE, and
    # ggml only loads modules when it is built for it -- with DL off `--ngl 999` places 29/29 layers on the CPU and
    # `GGML_BACKEND_PATH` does nothing; with DL on the same binary loads `libggml-hrx.so` and places 29/29 on HRX0
    # (res/tglm-item1/hrx-dl/ticket.log, 1.0 s to listen, all four endpoints answering).
    #
    # It is an OPTION and not a default, for two measured reasons: `GGML_BACKEND_DL` makes `ggml-cpu` a module too,
    # so the binary only works when the modules sit beside it (the appliance does that for llama-server; a bare
    # build tree puts them in build/bin) -- on by default would break every row that runs
    # `$<TARGET_FILE:onebit>` from build/. And `GGML_NATIVE` must go off with it (ggml-cpu/CMakeLists.txt:417
    # refuses the pair), trading a native CPU build for a generic one. The other half is fork PR llama.cpp#619,
    # without which an HRX tree cannot build DL-on at all (its analyze-graph tool and its test block both LINK the
    # backend).
    # P2 (owner 12-12 07:50): "make ONEBIT_LLAMA_HRX_DL the default". The default lives in one line so the flip is
    # reviewable on its own; it goes ON once the two measured blockers are solved *and* proved by a 29/29 device run.
    set(_onebit_hrx_dl_default ON)
    option(ONEBIT_LLAMA_HRX_DL "Build the in-process fork for dynamic backends, so HRX is loadable at run time" ${_onebit_hrx_dl_default})
    # P3 (kept from main): the Vulkan route's module build, independent of P2's option.
    # P3 of the one-binary direction (~/briefs/ONE-BINARY-WHOLE-BOX.md): route 3 is Vulkan, and the rule there is
    # "every GPU backend is a run-time-loadable module beside `1bit`" -- so the test is whether ggml-vulkan can be
    # that module on this pin, before any question of which Vulkan implementation wins.
    #
    # Measured on strixhalo (8060S, RADV/Mesa 26.0.8, Vulkan 1.4.335, glslc + glslangValidator present): with
    # GGML_VULKAN=ON the fork builds `libggml-vulkan.so` as a ggml BACKEND MODULE (`ggml_add_backend_library` +
    # GGML_BACKEND_DL), and `1bit llama-probe` lists `Vulkan0` without the engine linking anything Vulkan into the
    # binary -- the module is opened by `ggml_backend_load_all()` from the executable's own directory. It carries the
    # same two costs as the HRX module: `GGML_BACKEND_DL` makes ggml-cpu a module too, and `GGML_NATIVE` must go off.
    # OFF by default for those reasons, and because a box without a Vulkan ICD has nothing to load.
    option(ONEBIT_LLAMA_VULKAN_DL "Build ggml-vulkan as a loadable backend module beside onebit (route 3, Vulkan)" OFF)
    if(ONEBIT_LLAMA_VULKAN_DL)
        set(GGML_VULKAN ON CACHE BOOL "" FORCE)
        set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
        set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    endif()
    # P4 of the one-binary direction: route 4 is CUDA, and the same rule applies -- ggml-cuda is a loadable backend
    # MODULE beside `1bit`, not a link into it. OFF by default for the same two costs the other DL options carry
    # (GGML_BACKEND_DL makes ggml-cpu a module too, and GGML_NATIVE must go off with it), and because a box with no
    # NVIDIA device has nothing to load. The module build needs a CUDA toolkit; the compile-only job exercises it.
    option(ONEBIT_LLAMA_CUDA_DL "Build ggml-cuda as a loadable backend module beside onebit (route 4, CUDA)" OFF)
    if(ONEBIT_LLAMA_CUDA_DL)
        set(GGML_CUDA ON CACHE BOOL "" FORCE)
        set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
        set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    endif()
    # P5 of the one-binary direction: route 5 is Metal, and the same rule applies -- ggml-metal is a loadable backend
    # MODULE beside `1bit`, not a link into it. OFF by default for the same two costs the other DL options carry, and
    # because only a macOS box has a Metal device to load it.
    #
    # Unlike the CUDA option this one refuses where it cannot work: on a non-Apple host there IS no Metal backend to
    # build, so configuring would produce a binary with no module and an option that reads as if it had one. A
    # configure-time error is the whole point -- the same reasoning as the fork's own "not there" vs "there but did
    # not load" distinction, applied to a build flag rather than a module.
    option(ONEBIT_LLAMA_METAL_DL "Build ggml-metal as a loadable backend module beside onebit (route 5, Metal)" OFF)
    if(ONEBIT_LLAMA_METAL_DL)
        if(NOT APPLE)
            message(FATAL_ERROR "ONEBIT_LLAMA_METAL_DL=ON, but ggml-metal exists only on Apple platforms (this host is "
                                "${CMAKE_SYSTEM_NAME}). The option would configure a build with no Metal module in it; "
                                "leave it OFF here -- .github/workflows/metal-compile.yml is the row that builds it.")
        endif()
        set(GGML_METAL ON CACHE BOOL "" FORCE)
        set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
        set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    endif()
    if(ONEBIT_LLAMA_HRX_DL)
        set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
        # GGML_NATIVE cannot be used with DL (ggml-cpu/CMakeLists.txt:417 says so and names the replacement), so the
        # native build is traded for ggml's own answer: per-microarchitecture CPU modules chosen at RUN TIME from the
        # host's features. That is also the better shape to ship -- `-march=native` builds are illegal-instruction
        # bombs on any other machine, and this single binary is meant to run on whatever box it lands on.
        set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
        set(GGML_CPU_ALL_VARIANTS ON CACHE BOOL "" FORCE)
        # NOT forcing ONEBIT_HRX: that tree needs the HRX toolchain and its submodules, which a CI runner does not
        # have, and this option is the *default* now -- a default that cannot configure off-box is not a default.
        # Without the HRX tree the build is still a DL build with its CPU modules; it simply has no HRX module to
        # place, so `1bit` runs whatever the box can supply, which is the whole point of the one-binary shape.
        if(ONEBIT_HRX)
            message(STATUS "ONEBIT_LLAMA_HRX_DL=ON with ONEBIT_HRX=ON: libggml-hrx.so is placed beside the binary")
        else()
            message(STATUS "ONEBIT_LLAMA_HRX_DL=ON with ONEBIT_HRX=OFF: dynamic CPU backends only, no HRX module in this build")
        endif()
    endif()
    # engine#3864: stable-diffusion.cpp's own CMake adds -DGGML_MAX_NAME=160 to its SD target
    # (third_party/stable-diffusion.cpp/CMakeLists.txt:385), while older fork pins default the
    # header to 64. With ONEBIT_SD + ONEBIT_LLAMA_INPROC the SD objects and the fork's ggml share
    # one struct ggml_tensor, so every target in this build must see the same layout or SD
    # generation aborts in ggml binary-ops (GGML_ASSERT(nb0 == sizeof(dst_t))). Fork PR #733
    # makes 160 the header default; pass it here as well so source builds at pins before #733
    # work out of the box.
    if(ONEBIT_SD)
        add_compile_definitions(GGML_MAX_NAME=160)
    endif()
    add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)
    if(WIN32 AND TARGET onebit_jinja AND TARGET ggml-base)
        # engine#3883 Windows: in a shared ggml build ggml.h declares ggml_abort dllimport, so onebit_jinja's json.cpp
        # asks for __imp_ggml_abort, which app/jinja_ggml_abort.cpp's weak definition cannot give: it comes from
        # ggml-base.dll's import library (every test that links onebit_jinja failed with "undefined reference")
        target_link_libraries(onebit_jinja PUBLIC ggml-base)
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT BUILD_SHARED_LIBS)
        message(FATAL_ERROR "ONEBIT_LLAMA_INPROC on Linux embeds the fork llama-server (engine#3848 PR 0): "
                            "BUILD_SHARED_LIBS=OFF would statically mix the fork's cpp-httplib 0.69 with the "
                            "engine's 0.47 and bypass the -Wl,-Bsymbolic isolation; build with BUILD_SHARED_LIBS=ON")
    endif()
    target_sources(onebit PRIVATE app/llama_probe.cpp app/llama_inproc.cpp app/llama_backends.cpp app/module_file.cpp)
    # engine#3848 follow-up (owner 12-20 15:45): in an HRX source build the embedded server, llama/ggml and the
    # server libraries come from the SAME external tree as the shipped hrx/llama/bin/llama-server child
    # (amdclang + GGML_CPU_ALL_VARIANTS=OFF, cmake/hrx.cmake). Linking the root fork here would build the
    # embedded server with the engine's compiler + all-variants CPU backend, i.e. not like the child the
    # package ships. CPU-only builds (ONEBIT_HRX=OFF) and drop builds keep the root fork as before.
    set(_onebit_embed_hrx_external FALSE)
    if(ONEBIT_HRX AND NOT ONEBIT_BINARY_DROP_HRX_BIN)
        set(_onebit_embed_hrx_external TRUE)
    endif()
    if(_onebit_embed_hrx_external)
        target_include_directories(onebit PRIVATE
            ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/common
            ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/tools/server
            ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/include
            ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/ggml/include
            ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/vendor/nlohmann
            ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/vendor/sheredom
            ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/tools/mtmd)
        target_compile_definitions(onebit PRIVATE GGML_BACKEND_DL GGML_SHARED LLAMA_SHARED LLAMA_SUBPROCESS)
    else()
        target_link_libraries(onebit PRIVATE llama ggml)
    endif()
    target_compile_definitions(onebit PRIVATE ONEBIT_LLAMA_INPROC=1)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # engine#3848 PR 0: embedded llama-server foundation. The fork vendors cpp-httplib 0.69 while
        # engine uses 0.47; nothing crosses the boundary (loopback HTTP only), and -Bsymbolic binds the
        # fork shared libraries' own httplib symbols locally so 0.47 cannot interpose them. A later PR
        # unifies on 0.69. tests/embed_httplib_boundary_test.sh guards the boundary at link time.
        target_sources(onebit PRIVATE app/llama_embed.cpp)
        target_include_directories(onebit PRIVATE
            ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/common
            ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/tools/server)
        target_compile_definitions(onebit PRIVATE ONEBIT_LLAMA_EMBED=1)
        if(_onebit_embed_hrx_external)
            # Linked after include(cmake/hrx.cmake) creates the llama_hrx target (and add_dependencies).
        else()
            target_link_libraries(onebit PRIVATE llama-server-impl server-context llama-common)
            if(TARGET llama-server-impl)
                target_link_options(llama-server-impl PRIVATE -Wl,-Bsymbolic)
            endif()
            if(TARGET llama-common)
                target_link_options(llama-common PRIVATE -Wl,-Bsymbolic)
            endif()
            if(TARGET llama-server)
                add_dependencies(onebit llama-server)
            endif()
        endif()
    endif()
    # A backend MODULE is not linked into onebit, so nothing in the target graph would build it before the smoke row
    # runs. Where it LANDS reuses #4358's script rather than a second mechanism: ggml resolves modules from the
    # executable's directory (measured: with them in build/bin, `1bit llama-probe` printed `ggml devices (0)`), and
    # copy_ggml_modules.cmake is the one place that knows the module names.
    if(ONEBIT_LLAMA_VULKAN_DL)
        if(TARGET ggml-vulkan)
            add_dependencies(onebit ggml-vulkan)
        endif()
        add_custom_command(TARGET onebit POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                    "-DSRC_DIRS=${CMAKE_BINARY_DIR}/bin"
                    "-DDST_DIR=$<TARGET_FILE_DIR:onebit>"
                    -P "${CMAKE_SOURCE_DIR}/cmake/copy_ggml_modules.cmake"
            COMMENT "Copying the ggml backend modules beside 1bit (ONEBIT_LLAMA_VULKAN_DL=ON)"
            VERBATIM)
    endif()
    if(ONEBIT_LLAMA_CUDA_DL)
        if(TARGET ggml-cuda)
            add_dependencies(onebit ggml-cuda)
        endif()
        add_custom_command(TARGET onebit POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                    "-DSRC_DIRS=${CMAKE_BINARY_DIR}/bin"
                    "-DDST_DIR=$<TARGET_FILE_DIR:onebit>"
                    -P "${CMAKE_SOURCE_DIR}/cmake/copy_ggml_modules.cmake"
            COMMENT "Copying the ggml backend modules beside 1bit (ONEBIT_LLAMA_CUDA_DL=ON)"
            VERBATIM)
    endif()
    if(ONEBIT_LLAMA_HRX_DL)
        # app/llama_inproc.cpp loads libggml-hrx.so from beside the executable: llama.cpp's loader has no "hrx" in its
        # name list, so without this the module is only reachable through GGML_BACKEND_PATH (measured 12-12: module
        # beside the binary, variable unset -> all 29 layers on CPU, every endpoint still green).
        target_compile_definitions(onebit PRIVATE ONEBIT_LLAMA_HRX_DL=1)
    endif()
    message(STATUS "ONEBIT_LLAMA_INPROC=ON — llama/ggml (CPU) linked into 1bit; HRX is not (engine#3848)")
else()
    target_sources(onebit PRIVATE app/module_file.cpp app/llama_backends_disabled.cpp)
endif()

# engine#3848 item 1 and engine#3864 build against ONE ggml, and it has to be the fork's.
# Both llama.cpp and stable-diffusion.cpp carry their own ggml, and both guard the add with
# `if (NOT TARGET ggml)`: whichever is added first wins and the other silently compiles
# against it. SD first (the order #4155 landed in) meant the fork compiled against SD's
# upstream ggml and died on `ggml_mul_mat_set_prec` -- a fork-only op -- which is how this
# CI went red (12-11). Two ggml copies could not be linked into one binary anyway: the
# symbols are the same. So the fork is added first and SD is told the ggml under it is not
# its patched one, which turns off SD's INT8 tensorwise/convrot paths (SD prints the
# warning itself). That is a quality/perf trade in the image lane, made deliberately: the
# alternative is no in-process llama at all.
if(ONEBIT_SD)
    if(NOT EXISTS ${CMAKE_SOURCE_DIR}/third_party/stable-diffusion.cpp/ggml/CMakeLists.txt)
        message(FATAL_ERROR "ONEBIT_SD=ON but third_party/stable-diffusion.cpp is not checked out recursively: "
                            "git submodule update --init --recursive --depth 1 third_party/stable-diffusion.cpp")
    endif()
    # Library only: no sd-cli/sd-server, no image/video container I/O we do not use, no TLS, and no
    # third-party install rules (the engine's own install targets stay as they are).
    if(ONEBIT_LLAMA_INPROC)
        # The `ggml` target already exists (the pinned fork's, added above), so SD's cmake/ggml.cmake
        # skips its own copy and SD compiles against the fork's. Point it at its own ggml source for the
        # private headers it includes, and turn its patched-ggml paths off -- they call ops the fork does
        # not have, and the same symbols cannot be linked twice (see the note above the block).
        set(SD_USE_UPSTREAM_GGML ON CACHE BOOL "" FORCE)
        set(SD_GGML_SOURCE_DIR "${CMAKE_SOURCE_DIR}/third_party/stable-diffusion.cpp/ggml" CACHE PATH "" FORCE)
    endif()
    set(SD_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SD_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(SD_OPENSSL OFF CACHE BOOL "" FORCE)
    set(SD_WEBP OFF CACHE BOOL "" FORCE)
    set(SD_WEBM OFF CACHE BOOL "" FORCE)
    set(SD_BUILD_PCH OFF CACHE BOOL "" FORCE)
    if(ONEBIT_SD_HIP)
        # The image lane on the GPU: sd.cpp's own ggml-hip, selected by the existing HRX/ROCm toolchain.
        # CI and ordinary CPU builds leave this off; the default backend roster then has CPU only.
        set(SD_HIPBLAS ON CACHE BOOL "" FORCE)
        set(GGML_HIP ON CACHE BOOL "" FORCE)
    endif()
    set(CMAKE_SKIP_INSTALL_RULES TRUE)
    add_subdirectory(third_party/stable-diffusion.cpp EXCLUDE_FROM_ALL)
    unset(CMAKE_SKIP_INSTALL_RULES)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 16)
        # Upstream 207065c's name_conversion.cpp uses std::set without including <set>, which libstdc++ 15
        # pulled in transitively and 16 does not. One forced include, no source change in the submodule.
        target_compile_options(stable-diffusion PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-include;set>)
    endif()
    target_link_libraries(onebit PRIVATE stable-diffusion)
    # stable-diffusion.cpp compiles stb_image_write with STB_IMAGE_WRITE_STATIC (TU-local), so `1bit image`
    # gets its own exported instantiation of the same public-domain header.
    target_sources(onebit PRIVATE ${CMAKE_SOURCE_DIR}/app/stb_image_write_impl.cpp)
    target_compile_definitions(onebit PRIVATE ONEBIT_SD=1)
    set(ONEBIT_SD_HIP_MSG "")
    if(ONEBIT_SD_HIP)
        set(ONEBIT_SD_HIP_MSG ", HIP backend")
        target_compile_definitions(onebit PRIVATE ONEBIT_SD_HIP=1)
    endif()
    message(STATUS "ONEBIT_SD=ON — image generation in-process (third_party/stable-diffusion.cpp${ONEBIT_SD_HIP_MSG})")
else()
    message(STATUS "ONEBIT_SD=OFF — no image generation; '1bit image' refuses and names the submodule (#3864)")
endif()

if(ONEBIT_ORT)
    add_subdirectory(onnx)
    target_link_libraries(onebit PRIVATE onebit_ort_info onebit_ort_run)
    target_compile_definitions(onebit PRIVATE ONEBIT_ORT=1)
    message(STATUS "ONEBIT_ORT=ON — ONNX Runtime ${ONEBIT_ORT_PC_VERSION}: '1bit ort-info' + '1bit ort-run' + libonebit_ep.so")
endif()
# backends are compiled in by build-tree path; a package keeps that layout (app/built_path.h)
# Backend paths are embedded RELATIVE to the build dir (see app/built_path.h): a shipped binary
# must not name a build-machine path. Each define below is turned into its relative form first.
function(onebit_build_relative var out)
    file(RELATIVE_PATH _rel "${CMAKE_BINARY_DIR}" "${${var}}")
    set(${out} "${_rel}" PARENT_SCOPE)
endfunction()

# Runs everywhere, CI included: serve's proxy against a fake backend.
add_test(NAME smoke_serve COMMAND ${CMAKE_SOURCE_DIR}/tests/smoke_serve.sh $<TARGET_FILE:onebit>)
# The embedding role served in-process from a 1-bit container (engine#1311): /v1/embeddings for a string and an
# array, the OpenAI shape, and the refusals named. Device-free on the 32-token fixture.
# engine#2826 follow-up: it binds a loopback port (now a free one), so it holds the route_ports lock like every other
# route test. The census could not see it before because its port was a fixed 8247, not one of the shapes
# tests/route_port_lock_test.py recognises; the script stopped hard-coding a port in the same commit.
add_test(NAME embed_serve COMMAND ${CMAKE_SOURCE_DIR}/tests/embed_serve.sh $<TARGET_FILE:onebit>)
# serve takes a hung backend down (docs/serve.md, "When a backend hangs"): a fake backend, no GPU.
add_test(NAME watchdog_serve COMMAND ${CMAKE_SOURCE_DIR}/tests/watchdog_serve.sh $<TARGET_FILE:onebit>)
# serve's GET /metrics (docs/serve.md, "Metrics"): a fake backend, no GPU.
add_test(NAME serve_hangup COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_hangup_test.sh $<TARGET_FILE:onebit>)
# engine#3958: a GGUF asked for the NPU is refused by name at once -- no repack attempt, no retry, no driver hint.
add_test(NAME serve_npu_gguf_refusal COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_npu_gguf_refusal_test.sh
         $<TARGET_FILE:onebit>)
set_tests_properties(serve_npu_gguf_refusal PROPERTIES ENVIRONMENT "ONEBIT_BIN=$<TARGET_FILE:onebit>" SKIP_RETURN_CODE 77)
# BACKLOG 12-11: `tests/lib/onebit_bin.sh` is the single copy of "which 1bit does this test measure?" for the six
# suites that run a built binary. Its answers are contract -- a ctest-supplied $1 wins, ONEBIT_BIN next, a tree build
# last, PATH never, a non-executable refused, nothing found exits 2 instead of skipping -- so it is pinned on a fake
# tree: no build, no model, no GPU.
add_test(NAME onebit_bin_resolution COMMAND ${CMAKE_SOURCE_DIR}/tests/onebit_bin_helper_test.sh)
# engine#3848 item 1, blocker 1 of 2 (the option map on #3847): with ONEBIT_LLAMA_HRX_DL the backends are modules
# and ggml loads them from the executable's directory, so cmake/copy_ggml_modules.cmake puts them beside `1bit` at
# build time. Pinned on fake directories: no HRX build, no toolchain, no GPU.
add_test(NAME ggml_modules_beside_binary
         COMMAND bash ${CMAKE_SOURCE_DIR}/tests/ggml_modules_beside_binary_test.sh
                 ${CMAKE_SOURCE_DIR}/cmake/copy_ggml_modules.cmake ${CMAKE_COMMAND})

# ~/briefs/ONE-BINARY-WHOLE-BOX.md route 3: ggml-vulkan as a loadable module beside onebit. Registered always, skips
# (77) when the tree was not configured with ONEBIT_LLAMA_VULKAN_DL or the box has no Vulkan ICD -- so it costs a
# CPU-only CI image nothing and cannot silently stop existing. It asserts the module is beside the binary, that the
# binary does not link Vulkan itself, and that `1bit llama-probe` lists the device (P3's "the module builds and loads").
add_test(NAME vulkan_module_smoke
         COMMAND bash ${CMAKE_SOURCE_DIR}/tests/vulkan_module_smoke_test.sh $<TARGET_FILE:onebit>)
set_tests_properties(vulkan_module_smoke PROPERTIES SKIP_RETURN_CODE 77)
# ~/briefs/ONE-BINARY-WHOLE-BOX.md route 4: ggml-cuda as a loadable module beside onebit (P4 step 1). Registered
# always, skips (77) when the tree was not configured with ONEBIT_LLAMA_CUDA_DL or the box has no NVIDIA device --
# so a CPU-only image pays nothing and the row cannot silently disappear. Step 2 turns the no-device case into a
# clean "no CUDA device" report in the cuda_compile job.
add_test(NAME cuda_module_smoke
         COMMAND bash ${CMAKE_SOURCE_DIR}/tests/cuda_module_smoke_test.sh $<TARGET_FILE:onebit>)
set_tests_properties(cuda_module_smoke PROPERTIES SKIP_RETURN_CODE 77)
# The portable half of the same question, folded in from the two Vulkan-first PRs that land as #4362: does the module
# dlopen and does it export the ABI ggml's loader resolves? No device, no shader compile -- so a CPU-only CI image runs
# this where the smoke row can only skip. Both rows skip (77) in a tree that did not build the option.
add_test(NAME ggml_vulkan_module
         COMMAND python3 ${CMAKE_SOURCE_DIR}/tests/ggml_vulkan_module_test.py $<TARGET_FILE_DIR:onebit>/libggml-vulkan.so)
set_tests_properties(ggml_vulkan_module PROPERTIES SKIP_RETURN_CODE 77)
# engine#3911: an HRX backend that cannot publish compute code stays ready and answers 500; serve must
# quarantine the JIT cache's entries and start that backend once more cold (no GPU: fake backend).
add_test(NAME jit_cache_quarantine COMMAND ${CMAKE_SOURCE_DIR}/tests/jit_cache_quarantine_test.sh $<TARGET_FILE:onebit>)
# engine#1945: scripts/bump-hrx-sync.sh tells AMD's own commit from a line AMD rebased apart from a commit that
# is not AMD's. Local git repositories only: no network, no GPU.
add_test(NAME bump_hrx_sync COMMAND bash ${CMAKE_SOURCE_DIR}/tests/bump_hrx_sync_test.sh ${CMAKE_SOURCE_DIR}/scripts/bump-hrx-sync.sh)
# engine#1016/#1025: the shipped firewall script's mDNS/port rules hold against a stub iptables — one insert per
# LAN range, idempotent re-run, no any-source 13305. Pure: stub iptables, no root, no network.
add_test(NAME mdns_ports_selftest COMMAND bash ${CMAKE_SOURCE_DIR}/os/v3/puppy/mdns-ports-selftest.sh)
# engine#2102: the sentence a serve owes an operator when no 16-row decode kernel was found (app/npu_decode_note.h). Pure:
# the silent cases are the ones that matter, and they are arms.
add_executable(npu_decode_note_test tests/npu_decode_note_test.cpp)
target_include_directories(npu_decode_note_test PRIVATE app)
add_test(NAME npu_decode_note COMMAND npu_decode_note_test)
# engine#823: tools/xhci_boot_capture.sh's verdict function says of itself "A function, not an inline block, so the
# three classifications can be driven on a fixture without a device" -- and was never driven. It takes no build input,
# so a script row is the whole registration.
add_test(NAME xhci_verdict_line COMMAND bash ${CMAKE_SOURCE_DIR}/tests/xhci_verdict_line_test.sh
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# engine#2316 named the gap: `tools/check_pins.py` compares submodule gitlinks and does not look at
# `config/*.config` shas, which are consumed by fetch-private.sh and hw-gate.sh. Offline shape, no network.
add_test(NAME config_pin_check COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/config_pin_check.py --check
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME config_pin_check_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/config_pin_check.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# BACKLOG line 7: this tree carries an `onnx/` directory, so a bare `import onnx` succeeds from inside the tree even with
# the onnx package absent (a namespace package, onnx.__file__ is None) and every probe written that way reports onnx as
# present. `onnx_probe --self-test` builds that exact directory in a temp dir and proves the symbol probe refuses it --
# run from the SOURCE root, which is the working directory where the trap bites.
add_test(NAME onnx_probe_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/onnx_probe.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# config/loom-cards.json (catalogue model -> loom-fun Loom card, pinned; docs/loom-route.md "Card map"): every
# `exact` claim is re-checked against models/pins.json, every card pinned at a commit, every weights licence present.
add_test(NAME loom_cards_check COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/loom_cards.py --check
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME loom_cards_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/loom_cards.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# registry/loom-community.json (every Loom package on HF the pinned hrx-loom loads on gfx1151; docs/loom-route.md
# "Community packages"): offline shape, pins, gate links and the licence rule.
add_test(NAME loom_community_check COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/loom_community.py --check
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME loom_community_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/loom_community.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# Lemonade advertises models on our stack (`loom`, `llamacpp-hrx`); `registry/lemonade-catalogue.json` is every
# entry resolved to the GGUF it serves, with the `general.architecture` that file declares, and
# `registry/lemonade-coverage.json` is the last set this engine was measured to load. The check is a diff of those
# two files, so it needs no network and no model: a catalogue refresh that lands an entry we cannot load is red here.
add_test(NAME lemonade_coverage_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/lemonade_coverage.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME lemonade_coverage COMMAND python3 ${CMAKE_SOURCE_DIR}/tests/lemonade_coverage_test.py
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# A CIRU `ple/` sidecar is a paged n-gram embedding table (4096-byte pages, 29 rows of 128 int8 + scales, a
# SHA-256 per page in the trailer). `tools/ciru_ple.py` reads that layout; its self-test builds pages in the
# documented shape and checks that a flipped byte, a wrong page index, non-zero padding and a foreign magic are
# each caught, so the reader is red before a pack that would have loaded is called good.
add_test(NAME ciru_ple_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ciru_ple.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# The CIRU trunk is a 4-bit code byte stream, one index byte per 16 values, and two FP16 companion tensors
# (`<weight>.c1_rows`, `<weight>.c1_table`). Its family spans two numberings: the publisher's types 43-46
# (`c1_g16_k2560`/`k640`/`k2048`/`k512`) versus this fork's 45/46 only (`ggml.h:439-440`; 43/44 are reserved with
# that exact meaning at `ggml.h:433`), so a k=2560 trunk repacks to Q8_0 rather than ever running as C1 here. The
# publisher picks the width from the layer's shape, not the model's name (`qwen4exp.cpp:498-499`: K2048/K512 only
# when `n_embd` is 2048 and the expert width is 512), so all four are one layout. `tools/ciru_c1.py` decodes a row of it, and its
# self-test pins the row size of every width against `ggml.c`'s `type_size`, the nibble order, the index byte's
# role, the `LLAMA_C1_CENTERED` variant, and that a k=2560 tensor repacks by name instead of falling through the
# byte-for-byte copy, so the decoder is red before a trunk that would have run is called supported (engine#3853).
add_test(NAME ciru_c1_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ciru_c1.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# A halogen `.hgn` container is refused by name (engine#3856), but its *tensor table* needs no reverse
# engineering: `HGN1` version 2 keeps 160-byte entries (name, dtype code, dims, offset, bytes) at the front of the
# file, so the whole inventory is one small range request. `tools/hgn_inventory.py` reads that table and checks the
# payload chain (64-byte alignment, and a file that ends within 63 bytes of the last payload -- published containers
# leave 0, 32 or 60 bytes of zero padding there). `--types` fits each dtype code's block geometry from the payload
# sizes and refuses a code whose ratio varies with the row length. Its self-test builds containers in the measured
# shape and breaks the magic, the version, the header end, the alignment, the final extent, a dim of 0 and a 0-byte
# payload, hands the reader a server that ignores `Range`, and feeds the geometry fit a code that must not fit, so it
# is red before a table that would have parsed is called good.
add_test(NAME hgn_inventory_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/hgn_inventory.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# Three of the eight dtype codes the inventory maps have a ggml type that stores the same bytes (0 and 2 are
# f16 -> GGML_TYPE_F16, 4 is i64 -> GGML_TYPE_I64), and `tools/hgn_to_gguf.py` writes those tensors out as a GGUF
# without touching a byte of them: 0.204 GB of the 66.7 GB trunk. The other five (5, 7, 16, 23, 24 -- 66.48 GB, and
# 93.4% of it code 23) have no published decoder, so the tool refuses them by name and says what it would need, and
# `--convert` exits 3 rather than write a GGUF that looks whole. Its self-test converts a container built in the
# measured shape, reads the GGUF back, compares every payload with the container byte for byte, and checks that a
# tensor with no twin stops the write (engine#3856, step 3).
add_test(NAME hgn_to_gguf_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/hgn_to_gguf.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# A Strata `.strata` pack is refused by name today (engine#3854); the full-bar row loads it. `tools/strata_reader.py`
# reads the v1.x container from the public MIT layout facts: both 4 KiB/16 KiB header layouts (strict section table
# probe, ambiguous/neither refused), the six-section table, and the zstd Section 0 manifest (stored-block frames work
# without a zstd module). Its self-test writes synthetic fixtures in both layouts, checks sections/manifest/engram sha,
# corrupts a section and checks the sha, and breaks magic/length/count/alignment/overlap/truncation and a split part.
add_test(NAME strata_reader_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/strata_reader.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# engine#3855: app/osmos_pack.* now reads a libosmos pack in serve; `tools/osmos_pack_reader.py` is the standalone
# reference reader/assembler, it reads `osmos.json`, assembles base/delta/patch shards bit-exactly
# (gguf_delta/gguf_assemble rules: same tensor order/metadata, offsets modulo 4096 preserved, untouched shards
# copied) and decodes the XOR abliteration overlay. `tools/osmos_pack_reader.py`
# self-tests with synthetic GGUFs: delta metadata replace/append, bit-exact tensor bytes and offset layout,
# determinism, refusal of missing/mismatched replacements, multi-shard linking, overlay modes/XOR decode and
# manifest validation.
add_test(NAME osmos_pack_reader_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/osmos_pack_reader.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# EXL3 (ExLlamaV3's quantised format, MIT) needs no container work: an EXL3 model is safetensors, so its whole
# inventory is in the tables at the front of each shard -- the trellis shape carries the bitrate
# (`K = dims[-1] / 16`, integer 1..8 or a half step only `mul1` can carry), and a codebook is named by which
# one-int32 marker is present, absence meaning 3INST. `tools/exl3_inventory.py` reads that and refuses the
# arithmetic that a decoder would otherwise get wrong: a half bitrate on a codebook with no half steps, two
# markers, a trellis that is not whole 16x16 tiles, a span that is not dtype x elements, a payload chain with a
# gap, an unknown dtype, a group with scales but no trellis. Its `--range` reader is the reason a 60 GB shard is
# checkable at all: it requests the header region and refuses a server that answers 200, because that is a whole
# shard in memory. Its self-test builds files in the format's shape, serves one from a local HTTP server that
# honours `Range` and one that ignores it, and checks the `mul1` codebook against `hgn_to_gguf.ht_codebook` over
# all 65536 trellis states, so the two formats' shared table cannot drift (engine#4166).
add_test(NAME exl3_inventory_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/exl3_inventory.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# The converter's first primitive: one EXL3 trellis tile (256 weights at K bits) to the symbols the codebook is
# indexed by. `tools/exl3_tile.py` transcribes `pack_trellis_kernel` (quant/pack.cu: 16 spans of 16 weights,
# MSB-first inside a span, SWAP16 on every 32-bit pair before the store) and then unpacks it, so the reading has a
# test that fails when it drifts: a wrong bit order or a missing pair swap still round-trips against itself,
# which is why two cases pin literal word values instead. It also decodes the mul1 codebook and forms the
# ring state (newest symbol in the low bits, the same convention as the format's embedding rows). What it does
# NOT claim is bit equality with ExLlamaV3's kernel: that needs their unpack_trellis on the same bytes
# (engine#4166).
add_test(NAME exl3_tile_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/exl3_tile.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# S0/S3-prep EXL3 CPU reference decoder / kernel test oracle: every codebook (3INST/MCG/MUL1) across every
# bitrate (K=1..8 and half 1.5..7.5 -- 45 codebook x K pairs), shapes (rotated 1x1/1x4/4x1/8x8/5x7 tile
# grids, dense non-square 128x256 and multi-block 256x384/256x128, legacy su/sv across codebooks), a
# dedicated Qwen3.8-27B lm_head K=6 MUL1 slice (5120x256, 40x2 128-blocks, T=4), suh/svh
# + 128-block Sylvester Hadamard, tile permutation and SWAP16 ring windows. `dequant(trellis, suh, svh, K, codebook)` is
# the numpy oracle; its self-test pins codebook, window and rotated-decoded digests against the ExLlamaV3
# CPU reference and dense samples within 1e-11 (the reference float64 agreement is ~4e-16 relative). Real
# tensors are checked only for checkpoints on disk (currently ZR1 mul1 K=4/K=6; other codebook/rate real
# checkpoints need sizes first before any pull). numpy only, no model, no device; skip (77) without it.
add_test(NAME exl3_oracle_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/exl3_oracle.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(exl3_oracle_selftest PROPERTIES SKIP_RETURN_CODE 77)
# `tools/exl3_to_gguf.py --plan` is the EXL3 converter's "will this fit, under which names" mode, and it needs no
# decoder: the names come from the map hgn_to_gguf.py already carries for this family, and the dispositions come
# off the tables (a trellis is decoded, a per-expert group is fused into one `ffn_<proj>_exps`, a non-quantised
# tensor is copied, a `mcg`/3INST codebook is refused by name because only mul1 has a decode). Its self-test
# pins the naming, the fusion grouping (two experts of one projection become ONE tensor), a refusal that must not
# become a silent drop, and the Q8_0 arithmetic (34 bytes per 32 weights) the size total is built from
# (engine#4166).
add_test(NAME exl3_to_gguf_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/exl3_to_gguf.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# An EXL3 n-gram (PLE) table's rows -- which may be up to 128 tensors, with a global row index across them --
# decoded from the ring codec (`ngram_codec.py`: word 0 an fp16 scale, then a
# bitstream where position i's low K bits start at bit i*K, the state over the preceding positions mod dim, and the
# mul1 codebook over it). `tools/exl3_ngram.py` derives the bitrate from the word count (1 + dim*K/16, dim 160 for
# n-gram rows and 256 for token-embedding groups), decodes one row or a sample, and reports the statistics the
# codebook is built for. Its self-test round-trips a row through a transcription of `pack_rows`, holds the
# derivation at both widths, and refuses a ring that is not a whole number of symbols (engine#4166, for #4170).
add_test(NAME exl3_ngram_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/exl3_ngram.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# Gantt "Kernel 7.4 readiness": the inputs written inline in workflows and build scripts (a container image, a
# `uses:` ref, a raw download, a pip requirement) name a commit or a digest. CI's `ubuntu:26.04` changed digest between
# 2026-11-09 and 2026-11-13 with no change in this tree. Offline, reads the tree only.
add_test(NAME moving_ref_check COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/moving_ref_check.py --check --root ${CMAKE_SOURCE_DIR})
add_test(NAME moving_ref_check_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/moving_ref_check.py --self-test)
# Gantt "Kernel 7.4 readiness": config/kernel.config names the kernel by tag, commit, release and config hash, and
add_test(NAME kernel_id_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/kernel_id_selftest.py --self-test)
# os/kernel/config-<release> is the config of record itself. Offline: the hash and the config's own LOCALVERSION /
# CC_VERSION_TEXT agree with the pin (`--box`, run by hand, compares the running kernel too).
add_test(NAME kernel_pin COMMAND bash ${CMAKE_SOURCE_DIR}/tests/kernel_pin_test.sh ${CMAKE_SOURCE_DIR})
# engine#3088: the 1bit kernel's device-table rows (third_party/patches/linux; the YMTC PC41Q's dmapool_align_512) and
# os/v3/puppy/kernel-quirks-check.sh, which mk-huge-kernel.sh runs on a kernel stage. Offline, fixture stages.
add_test(NAME kernel_quirks COMMAND bash ${CMAKE_SOURCE_DIR}/tests/kernel_quirks_test.sh ${CMAKE_SOURCE_DIR})
# ONE-BINARY-WHOLE-BOX P0 (BACKLOG, st-bpw 12-12, the "release" blocker): `ONEBIT_HRX` and `ONEBIT_NPU` must stay
# default-OFF (a plain `cmake` cannot need TheRock/HRX submodules or the private NPU runtime) while the appliance sets
# them by hand in scripts/weekly.sh -- so the release's feature set rides on a shell line. This row checks both
# directions: every -DONEBIT_* the appliance passes is a declared option (an unknown one is a silent cache no-op), the
# hand-set ones are still there, and the two that must stay OFF still are. Text only, runs anywhere.
add_test(NAME release_appliance_options COMMAND bash ${CMAKE_SOURCE_DIR}/tests/release_appliance_options_test.sh ${CMAKE_SOURCE_DIR})
# BACKLOG 364 (hermes-review 12-12): a refused command must not announce a route. The pair is present and no route
# line precedes it -- the arm this row exists for, so the announce stays downstream of every combination refusal.
add_test(NAME serve_route_order_refusal
         COMMAND bash ${CMAKE_SOURCE_DIR}/tests/serve_route_order_refusal_test.sh $<TARGET_FILE:onebit>)
# os/v3/puppy/sfs-writable-check.sh, which mk-huge-kernel.sh runs on the zdrv: a group/other-writable path (the rc4 zdrv's
# 0775 modules updates/ dir) is refused. Offline, fixture SFSs; skips (77) without squashfs-tools.
add_test(NAME sfs_writable_check COMMAND bash ${CMAKE_SOURCE_DIR}/tests/sfs_writable_check_test.sh ${CMAKE_SOURCE_DIR})
set_tests_properties(sfs_writable_check PROPERTIES SKIP_RETURN_CODE 77)
# engine#3194: `scripts/npu-kernel-bitx.sh` gave a serve a fixed 60 s and then reported `serve did not come up -- `
# with the reason grepped away, so a 14B host-GEMM arm that spends minutes warming was filed as a device failure.
# The budget is `BITX_SERVE_WAIT_S` and the message carries the child's own last line; both are checked here with a stub
# binary under a fake ticket, so this runs in CI with no NPU, no container and no device.
add_test(NAME npu_kernel_bitx_wait COMMAND bash ${CMAKE_SOURCE_DIR}/tests/npu_kernel_bitx_wait_test.sh ${CMAKE_SOURCE_DIR}/scripts/npu-kernel-bitx.sh)
# engine#3196: the sibling arm. `npu-window11.sh` reported a serve that DIED with its log tail but a serve that stayed
# alive and never bound with nothing at all -- which is what a warm-killed 14B arm looks like. Both arms now print the
# log and the budget, and both are checked here with a stub under a 1 s budget: no NPU, no container, no device.
add_test(NAME npu_window11_wait COMMAND bash ${CMAKE_SOURCE_DIR}/tests/npu_window11_wait_test.sh ${CMAKE_SOURCE_DIR}/scripts/npu-window11.sh)
# engine#3200 review: the test frees a loopback port (free_port) and curls it, so it holds the same RESOURCE_LOCK as the
# route rows -- route_port_lock_test.py's BIND_RE matches `free_port` by design, and without the lock a concurrent route
# test's server could be handed that number: the "never binds" arm would then see a stranger's /health and post the
# fixture prompts at it. The guard is what caught this, not a reviewer.
# engine#2183: the lost-update class has a second medium. `registration_loss_check` covers what a branch removes
# from the BUILD; this covers what it removes from the DOCS -- a rebase that resolved `docs/npu.md` by taking the
# branch's side dropped a section that had merged that morning (#2314). Offline, git-only, no build input.
add_test(NAME doc_section_loss_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/doc_section_loss_check.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# engine#2330: CI builds with ONEBIT_NPU=OFF, so a source added to a target only inside `if(ONEBIT_NPU)` is never
# compiled by it -- `app/forward_serve.cpp` was one `}` short after #2327 and main did not compile for the lane, while
# every commit reported `build: success`. A brace imbalance needs no headers, no runtime and no link, so this catches
# the class in CI. Files whose `#if` conditions cannot be resolved are named as not checked, never guessed at.
add_test(NAME lane_syntax_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/lane_syntax_check.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# engine#679/tools/ci/medians.py: the median+spread verdict tool. Its self-test carries the arms that make
# the rule checkable -- disjoint ranges (not disjoint medians), the shared-endpoint case, and the direction.
add_test(NAME medians_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/medians.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})# The review queue every reviewer hand-rolls with `gh api`, which defaults to per_page=30 -- a PR with 30+ reviews
# loses its newest ones, so a verdict that exists reads as missing and a reviewer repeats work. Only the SELF-TEST is a
# row: the live mode needs `gh` and the network, which a ctest row must not.
add_test(NAME pr_review_queue_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/pr_review_queue.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_dependencies(onebit npu_decode_note_test)
# engine#2106: a shipped kernel set's own consistency -- manifest vs bytes, one form or none, name vs directory. The
# refusal this pre-empts ("differ in size") needed private-repo archaeology to diagnose; the symptom is checkable here.
add_test(NAME kernel_set_check COMMAND bash ${CMAKE_SOURCE_DIR}/tests/kernel_set_check_test.sh)
add_test(NAME fold_initializer_transpose COMMAND bash ${CMAKE_SOURCE_DIR}/tests/fold_initializer_transpose_test.sh)
set_tests_properties(fold_initializer_transpose PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME make_audio_pack COMMAND bash ${CMAKE_SOURCE_DIR}/tests/make_audio_pack_test.sh)
set_tests_properties(make_audio_pack PROPERTIES SKIP_RETURN_CODE 77)
# engine#2761: the fork's own ctest suite against a known-failure baseline. The helper owns the two
# refusals in its header -- it skips 77 until engine#2825's ratchet tool is on the branch, and it
# cannot-tell (exit 2) when the llama.cpp submodule is not at the sha the tree pins, because a build
# tree configured against a different submodule keeps stale include paths and reports a missing
# header as a suite failure. SKIP_RETURN_CODE 77 is what makes a not-yet-applicable row a SKIP and
# not a FAIL in the ctest log.
# engine#2912: once it does run, a fork row that printed "test skipped: no device available" is counted as
# not having run -- neither a known failure nor a new one -- and FAILS this row, whose subject is the
# hardware. ONEBIT_FORK_CTEST_NO_DEVICE=skip is the explicit 77 for a box that is allowed to have none.
add_test(NAME fork_ctest_known_fail
         COMMAND /bin/sh ${CMAKE_SOURCE_DIR}/tools/ci/fork_ctest_known_fail.sh)
set_tests_properties(fork_ctest_known_fail PROPERTIES SKIP_RETURN_CODE 77)

# engine#3000: the row above must refuse to run inside itself -- a caller that exported ONEBIT_FORK_CTEST=1 handed the
# opt-in to the inner ctest, the row re-entered, and on 2026-11-20 that reached ~36,600 processes and a force-reboot.
# Device-free, build-free, fork-free: the refusal happens before anything is read.
add_test(NAME fork_ctest_nest COMMAND bash ${CMAKE_SOURCE_DIR}/tests/fork_ctest_nest_test.sh
                                          ${CMAKE_SOURCE_DIR}/tools/ci/fork_ctest_known_fail.sh)

# engine#2186/#2244: `tools/ci/dupdef_check.py`, a check that was only ever run by hand. It is the one
# that found a shadowed `def self_test()` in tools/hrx_f16_narrowing_check.py -- the surviving copy
# passed and the shadowed one's arms could never fail. It takes no build input, so a ctest row is the
# route that needs no ci.yml line (the workflow is not editable from a lane).
# engine#2246 also added a row for that file's --self-test; `add_python_test(hrx_f16_narrowing ...)`

# at line 418 has run exactly that since #2204, so the row was a duplicate and is gone -- one script
# gets one row.
add_test(NAME dupdef_check COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/dupdef_check.py --check
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# engine#2255: `--help` must not be a traceback. Five tools indexed sys.argv directly, so the flag
# arrived as a filename -- one with IndexError, the others with `FileNotFoundError: '--help'`, and two
# of those on `--help/dd_metastate_...`, which is what a path join with the flag looks like. Fixed; this
# row keeps the next one from landing.
add_test(NAME tool_help_check COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/tool_help_check.py --check --root tools
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# The same question, asked of the two trees the row above does not cover: `tests/` had 7 helpers that treated the
# flag as a path (4 crashed with FileNotFoundError, 2 as int(), and tests/laya_route_cases.py WROTE a file named
# `--help` into the checkout), plus one onnx runner path. They answer with a usage line and rc 2 now.
add_test(NAME tool_help_check_tests COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/tool_help_check.py --check --root tests
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME tool_help_check_onnx COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/tool_help_check.py --check --root onnx
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
add_test(NAME tool_help_check_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/tool_help_check.py --self-test
         WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# engine#2826 (ORCH 2026-11-17, ctest -j 4): these three rows assert on a GLOBAL fact -- `tree_state()` is taken
# before and after each tool's `--help`, and any difference is reported as "wrote into the tree while answering
# --help". That is only a property of the tool when nothing else is writing, so under -j they fail on another row's
# output rather than on a defect: measured on #2826's first -j 4 build, `tool_help_check_tests` reported
# `pin_holdings_test.py` and `python_test_order_check.py` as tree-writers because `npu_serve_smoke_self` (below) was
# creating `npu_serve_smoke_selftest.*` in the checkout at the same moment. RUN_SERIAL runs the test by itself
# instead of removing it from the parallel batch: the assertion stays exactly as strong as it was, and the rest of
# the suite keeps its four workers.
set_tests_properties(tool_help_check tool_help_check_tests tool_help_check_onnx PROPERTIES RUN_SERIAL TRUE)

add_test(NAME bump_hrx_report COMMAND bash ${CMAKE_SOURCE_DIR}/tests/bump_hrx_report_test.sh ${CMAKE_SOURCE_DIR}/scripts/bump-hrx-report.sh)
add_test(NAME metrics_serve COMMAND ${CMAKE_SOURCE_DIR}/tests/metrics_serve.sh $<TARGET_FILE:onebit>)
# serve --print-backend: the llama-server Lemonade starts itself, one hop (docs/serve.md): no GPU.
add_test(NAME print_backend COMMAND ${CMAKE_SOURCE_DIR}/tests/print_backend.sh $<TARGET_FILE:onebit>)
# token_rate_floor's four arms (engine#374): the rate floor that fails in the direction a correctness check
# cannot, since a 3.7x regression still emits the right tokens. The self-test needs no device; the --log mode
# is what a device row calls with llama-cli's output.
add_test(NAME token_rate_floor_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/token_rate_floor.py --self-test)
# The --log mode's caller (engine#2432 review item 1: a self-test with no consumer is engine#2418's defect). It
# judges one real `1bit serve` rate inside a gpu-hold ticket, and exits 77 -- CTest's skip -- naming the missing
# prerequisite when it cannot: a device row that passes for want of a model would be the failure this tool catches.
add_test(NAME token_rate_floor_device COMMAND ${CMAKE_SOURCE_DIR}/tools/ci/token_rate_floor_device.sh ${CMAKE_SOURCE_DIR})
set_tests_properties(token_rate_floor_device PROPERTIES SKIP_RETURN_CODE 77)
# The check for 2026-11-15's 22 h NPU orphan: `setsid CMD &` makes $! the setsid pid, so every `kill "$pid"`
# misses the server and it survives with PPID 1 holding the device. Scans scripts/ and tools/ (fails) and,
# with --include-bin, ~/bin (warns) -- which is where the orphan lived and where no check had ever looked.
add_test(NAME server_launch_check COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/server_launch_check.py --root ${CMAKE_SOURCE_DIR})
# engine#2542: name the driver's refusals -- "Unsupported op %d" is a bare DECIMAL ERT op while
# "command opcode 0x%x failed" is a HEX mailbox opcode: two namespaces in one log, and 18 vs 0x12 is the
# coincidence this row exists to keep apart.
add_test(NAME driver_refusal_census_selftest
         COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/diag/driver_refusal_census.py --self-test)
# engine#2542: the accel sampler's logs (pi-pkg) are written to be *read*, and the reader is where the difference
# between "no sample in the window" and "sampled, nothing held the node" survives. Self-test only: it never reads the
# live logs (a CI runner has no /dev/accel), and it pins the window arithmetic with hand-checked cases.
add_test(NAME accel_attribution_selftest
         COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/diag/accel_attribution.py --self-test)
# engine#2542's review loop: a verdict is a claim about a HEAD, and four measured failures (a pending review blocking
# every lane, a body whose first line names no head, a stale head, an issue comment mistaken for a review) are
# refusals here. Self-test only: it drives the pure decisions, never the API.
add_test(NAME pr_verdict_selftest
         COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/pr_verdict.py --self-test)
# engine#2478/#2568: the unmap/fault ordering correlator. Volume is ruled out four ways (3 TiB O_DIRECT, 157 TiB of
# mmap churn, three boots of uptime, 60,459 dma_iova_destroy calls in one build), so what is left is ordering -- and
# this is the tool for it. Self-test only: it pins the four shapes (before / after / out-of-window / no timestamp) and
# the tracefs line shape, which is where my own first parser failed (timestamps are not at the start of the line).
add_test(NAME unmap_fault_order_selftest
         COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/diag/unmap_fault_order.py --self-test)
add_test(NAME server_launch_check_selftest COMMAND python3 ${CMAKE_SOURCE_DIR}/tools/ci/server_launch_check.py --self-test)
# scripts/lemonade-hrx: the PPA lemond's HRX recipe runs our llama-server (docs/lemonade.md): no GPU.
add_test(NAME lemonade_hrx COMMAND ${CMAKE_SOURCE_DIR}/tests/lemonade_hrx.sh $<TARGET_FILE:onebit>)
# scripts/lemond-onebit.sh: the release package's launcher points Lemonade's stock llamacpp-hrx recipe at the
# package's own HRX llama-server, so the *-HRX catalogue rows run the engine instead of upstream's hrx-b99
# bundle, which finds no GPU on 1bit OS (engine#3399). No build, no device: bin/lemond is a stub that records
# its environment.
add_test(NAME lemond_onebit COMMAND ${CMAKE_SOURCE_DIR}/tests/lemond_onebit.sh)
# RESOURCE_LOCK route_ports: the stub binds nothing, but the census (tests/route_port_lock_test.py) reads the
# script and sees the fixed --port literal this row feeds the stub, so the row is a route row to it -- and the
# lock costs nothing here (engine#3399).
add_test(NAME parallel_args COMMAND ${CMAKE_SOURCE_DIR}/tests/parallel_args.sh $<TARGET_FILE:onebit>)
add_test(NAME recipes_route COMMAND ${CMAKE_SOURCE_DIR}/tests/recipes_route.sh $<TARGET_FILE:onebit>)
# The match decisions of the recipe set serve ships (config/recipes.json), against the compiled default set: no
# server and no device, so CI runs the shape of every recipe and not only the mechanism. The case it exists for is
# `bonsai-ternary-mtp-n2` matching on `prism.hadamard.version`, which tools/hadamard_fold.py also stamps on our
# rotated NVFP4 arms: those came out at 2 drafts (9.25 against 10.67 tok/s) for a ternary measurement.
add_executable(recipes_test tests/recipes_test.cpp app/recipes.cpp)
target_include_directories(recipes_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(recipes_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME recipes_match COMMAND recipes_test)
# built with onebit, so the configuration CI builds has it (tools/ci/ci_targets_check.py)
add_dependencies(onebit recipes_test)
# The Loom GPU route (app/loom_route.h, docs/loom-route.md): the table, the match, readiness and the request/reply
# normalisation as pure functions, then `1bit serve` end to end against tests/fake_loom_serve.py (route chosen,
# fallback with no entry, a card that fails to prepare, a foreign process on the port, the normalised fields).
# engine#4497: onebit_llama_module_sane reads a file header and needs nothing from llama, so it lives in
# app/module_file.cpp and is driven with fixtures here -- including a Mach-O one, which is the case no Linux
# box can otherwise exercise (#4497 review: it knew only ELF, so every libggml-metal.dylib was refused).
add_executable(module_file_test tests/module_file_test.cpp app/module_file.cpp)
target_include_directories(module_file_test PRIVATE ${CMAKE_SOURCE_DIR}/app)
add_test(NAME module_file_unit COMMAND module_file_test)
# The same line loom_route_test carries (:897): ci.yml builds `onebit`, so a target it does not depend on never
# gets built there and the test never reaches ctest (ci_targets_check says so by name).
add_dependencies(onebit module_file_test)

add_executable(loom_route_test tests/loom_route_test.cpp)
target_include_directories(loom_route_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(loom_route_test PRIVATE nlohmann_json::nlohmann_json)
# the shipped table is matched against the names its checkpoints are served under (models/pins.json, Lemonade's catalogue)
target_compile_definitions(loom_route_test PRIVATE ONEBIT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME loom_route_unit COMMAND loom_route_test)
set_tests_properties(loom_route_unit PROPERTIES SKIP_RETURN_CODE 77)  # a Windows build skips it (engine#3883)
# built with onebit, so the configuration CI builds has it (tools/ci/ci_targets_check.py)
add_dependencies(onebit loom_route_test)
# engine#3868 part 2: what goes on the stick and whether it fits, as pure functions (app/models_plan.h) - the
# reserve, the room, the default set and every refusal, then `1bit models plan` on top of them.
add_executable(models_plan_test tests/models_plan_test.cpp)
target_include_directories(models_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(models_plan_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME models_plan_unit COMMAND models_plan_test)
# built with onebit, so the configuration CI builds has it (tools/ci/ci_targets_check.py)
add_dependencies(onebit models_plan_test)
add_test(NAME loom_route COMMAND ${CMAKE_SOURCE_DIR}/tests/loom_route.sh $<TARGET_FILE:onebit>)
# engine#3875: a client that hangs up mid-prefill frees loom-serve's slot within ONEBIT_LOOM_CANCEL_SECS (serve
# restarts the child); fake loom-serve with a 300 s prefill, no GPU
add_test(NAME loom_cancel COMMAND ${CMAKE_SOURCE_DIR}/tests/loom_cancel.sh $<TARGET_FILE:onebit>)
# BACKLOG (cl-3849 12-12): a backend that ignores SIGTERM (llama-server stuck in HRX code publication) still dies when
# serve is SIGKILLed -- PR_SET_PDEATHSIG must be SIGKILL. Fake backend behind a SIGTERM-ignoring wrapper, no GPU.
add_test(NAME serve_backend_orphan COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_backend_orphan_test.sh $<TARGET_FILE:onebit>)
# engine#4452: hrx-keepalive dies with its parent / its --watch pid within 2 s, and refuses a missing runtime (no GPU)
if(TARGET hrx_keepalive)
    add_test(NAME hrx_keepalive COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hrx_keepalive_test.sh ${CMAKE_SOURCE_DIR}
             $<TARGET_FILE:hrx_keepalive> ${CMAKE_C_COMPILER})
endif()
set_tests_properties(serve_backend_orphan PROPERTIES SKIP_RETURN_CODE 77)
# os/mini/release-check.sh --self-test: the shipped release gate's own verdict rows, asserted (engine#1596). It needs no
# build and no device - the subject is the row functions - so it is the one test here that takes no $<TARGET_FILE>, and
# it is here because nothing else runs it: the rows had 128 assertions and no runner. It names no add_executable, so it
# adds nothing to the set of test targets the CI --target list would have to build (the direction-B measurement, #1595).
add_test(NAME release_check_selftest COMMAND bash ${CMAKE_SOURCE_DIR}/os/mini/release-check.sh --self-test)
# engine#3773: the gfx1151 MES firmware the image ships in place of the base's (os/v3/puppy/stage-mesfw.sh, cut.sh):
# offline, crafted files and pin; no build, no device, no download. Skips (77) on a host without zstd.
add_test(NAME mesfw COMMAND sh ${CMAKE_SOURCE_DIR}/tests/mesfw_test.sh)
set_tests_properties(mesfw PROPERTIES SKIP_RETURN_CODE 77)
# engine#3901: every firmware file in a layer gets the WHENCE entry and the licence that covers it (os/v3/puppy/
# fw-licences.sh), over a crafted layer tree with a fixture WHENCE and its LICENSES/ files: no build, no image, no
# device, no download. It pins the two properties the cut relies on -- a blob from WHENCE is under a licence that
# travels with it, and a blob WHENCE has no entry for is declared in WHENCE.uncovered and refused under --strict.
add_test(NAME fw_licences COMMAND sh ${CMAKE_SOURCE_DIR}/tests/fw_licences_test.sh)
# engine#1800: the 1bit OS base layer's mode normaliser and reporter (scripts/pack-elf.sh, engine#1474), run over a
# crafted tree. Same shape as the row above: no build, no device, no target, so it adds nothing to the CI --target list.
# It was in tests/ with nothing referencing it, so the property it pins (the normaliser only NARROWS modes: a 0600
# secret stays 0600 and /tmp keeps 1777) had no runner at all.
add_test(NAME base_modes COMMAND bash ${CMAKE_SOURCE_DIR}/tests/base_modes_test.sh ${CMAKE_SOURCE_DIR})
add_test(NAME puppy_init_commands COMMAND bash ${CMAKE_SOURCE_DIR}/tests/puppy_init_commands_test.sh)
add_test(NAME template_pin COMMAND ${CMAKE_SOURCE_DIR}/tests/template_pin.sh $<TARGET_FILE:onebit>)
add_test(NAME greedy_shortcut COMMAND ${CMAKE_SOURCE_DIR}/tests/greedy_shortcut.sh $<TARGET_FILE:onebit>)
add_test(NAME sampling_defaults COMMAND ${CMAKE_SOURCE_DIR}/tests/sampling_defaults.sh $<TARGET_FILE:onebit>)
add_test(NAME device_route COMMAND ${CMAKE_SOURCE_DIR}/tests/device_route.sh $<TARGET_FILE:onebit>)
add_test(NAME hf_serve COMMAND ${CMAKE_SOURCE_DIR}/tests/hf_serve_test.sh $<TARGET_FILE:onebit>)
set_tests_properties(hf_serve PROPERTIES ENVIRONMENT "ONEBIT_BIN=$<TARGET_FILE:onebit>")
# where --device npu finds the GGUF repack script: beside 1bit in a package (scripts/package-linux.sh),
# else ONEBIT_Q4NX_REPACK; no NPU needed (the repack runs before the device)
add_test(NAME npu_repack_path COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_repack_path.sh $<TARGET_FILE:onebit>)
# a build without the NPU lane has no repack path: the test says skip (77) there, not fail
set_tests_properties(npu_repack_path PROPERTIES SKIP_RETURN_CODE 77)
# engine#812: the XDNA import class advertises device execution on an imported dma-buf. This pairs that
# advertisement (the pinned libamdf's import profile) with what the loaded driver actually does (libamdf's
# own CTS: GPU export -> NPU import -> NPU executes on the imported range), keyed on the module's
# fingerprint against third_party/patches/amdxdna/README.md. It skips (77) without the array or without a
# CTS build (ONEBIT_LIBAMDF_CTS_DIR), so public CI neither runs nor fails it.
# 1bit-update's slot decisions (engine#1334 review): the second update targets the slot holding the machine's own
# save layer and must keep it, a foreign layer is still refused. The script sourced as a library over fake /data
# layouts: no root, no mounts, no device, no VM.
add_test(NAME one_bit_update_slots
         COMMAND sh ${CMAKE_SOURCE_DIR}/tests/one_bit_update_slots_test.sh ${CMAKE_SOURCE_DIR})
add_test(NAME one_bit_network_conf
         COMMAND sh ${CMAKE_SOURCE_DIR}/tests/one_bit_network_conf_test.sh ${CMAKE_SOURCE_DIR})
add_test(NAME npu_import_contract
         COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_import_contract.sh ${CMAKE_SOURCE_DIR})
set_tests_properties(npu_import_contract PROPERTIES SKIP_RETURN_CODE 77)
# The advertisement half of that test is a parse of the pinned libamdf, so it is tested device-free here: the
# two fixtures are an advertising import profile and the same profile with the flag dropped from its dma-buf
# entry. Runs everywhere, needs no array, no GPU and no submodule (the pinned file is read only if present).
add_test(NAME npu_import_advert
         COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_import_contract.sh --self-test)
# engine#876: the gate row for a folded (pb16i/t2s) container.  Its device half needs the array, but its
# assertion does not: these are the accept/refuse cases of `scripts/npu-window11.sh --compare` on hand-written
# logs -- folded against folded passes, one differing rotated activation fails, a folded log against a plain one
# fails, and the plain row keeps its old ms tolerance.  No device, no model, no build products.
add_test(NAME npu_window11_compare COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_window11_compare.sh)
# the OS image's own release check: its lemonade row must prove the API key is enforced, not infer it
# from an empty body (os/mini/release-check.sh --self-test; no device and no build needed)
add_test(NAME release_check_row COMMAND ${CMAKE_SOURCE_DIR}/os/mini/release-check.sh --self-test)
# engine#3831 ("load it"): the early AMD microcode cpio in front of the 1bit OS initrd (os/v3/puppy/amd-ucode.py, used
# by mkimage.sh): offline, a crafted container and pin; no build, no device, no download.
add_test(NAME amd_ucode COMMAND sh ${CMAKE_SOURCE_DIR}/tests/amd_ucode_test.sh)
# engine #574: the signed manifest of a sealed NPU kernel set. tools/seal_manifest.py writes it (sha256
# of the ciphertext, Ed25519 over the manifest) and checks it; the test is a throwaway set in a temp
# dir, so no key, no device and no build: the four refusals are a set with no manifest, a file the
# manifest does not list, a ciphertext byte flipped after signing, and a manifest signed by another key.
# the handoff driver must not orphan its server on SIGKILL (PR_SET_PDEATHSIG); no GPU, no model
add_test(NAME kvshare_orphan COMMAND ${CMAKE_SOURCE_DIR}/tests/kvshare_orphan_test.sh)
add_test(NAME seal_manifest COMMAND ${CMAKE_SOURCE_DIR}/tests/seal_manifest_test.sh)
# OS-UPDATER item 3: the signed SHA256SUMS of a 1bit OS release (tools/release_sign.py), the in-system updater's check
# the image build takes non-root users out of the root-equivalent groups (spot was in disk + kmem)
add_test(NAME harden_groups COMMAND sh ${CMAKE_SOURCE_DIR}/tests/harden_groups_test.sh)
add_test(NAME merge_accounts COMMAND sh ${CMAKE_SOURCE_DIR}/tests/merge_accounts_test.sh)
add_test(NAME lock_root_password COMMAND sh ${CMAKE_SOURCE_DIR}/tests/lock_root_password_test.sh)
add_test(NAME stage_radv COMMAND sh ${CMAKE_SOURCE_DIR}/tests/stage_radv_test.sh)
add_test(NAME stage_debs COMMAND sh ${CMAKE_SOURCE_DIR}/tests/stage_debs_test.sh)
add_test(NAME initd_lock_fds COMMAND sh ${CMAKE_SOURCE_DIR}/tests/initd_lock_fds_test.sh)
add_test(NAME daemon_supervise COMMAND sh ${CMAKE_SOURCE_DIR}/tests/daemon_supervise_test.sh)
add_test(NAME daemon_supervise_image COMMAND sh ${CMAKE_SOURCE_DIR}/tests/daemon_supervise_image_test.sh)
set_tests_properties(daemon_supervise_image PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME lemond_memcap COMMAND sh ${CMAKE_SOURCE_DIR}/tests/lemond_memcap_test.sh)
add_test(NAME lemond_memcap_refusals COMMAND sh ${CMAKE_SOURCE_DIR}/tests/lemond_memcap_refusals_test.sh)
# engine#3933: the image ships the udev rules that hand /dev/kfd, /dev/dri/renderD* and /dev/accel/accel* to the
# `render` group, and etc/1bit/release-owned covers both paths (so a save layer's copy is moved out of the overlay
# instead of shadowing the release's). Tree only: no image, no root, no device, no udev.
add_test(NAME render_access COMMAND sh ${CMAKE_SOURCE_DIR}/tests/render_access_test.sh)
add_test(NAME save_opaque COMMAND sh ${CMAKE_SOURCE_DIR}/tests/save_opaque_test.sh)
add_test(NAME local_system_ids COMMAND sh ${CMAKE_SOURCE_DIR}/tests/local_system_ids_test.sh)
add_test(NAME release_sign COMMAND sh ${CMAKE_SOURCE_DIR}/tests/release_sign_test.sh)
set_tests_properties(release_sign PROPERTIES SKIP_RETURN_CODE 77)
# engine#3914: mkimage signs the stick's set (/1bit/SHA256SUMS.sig, stick-set domain) and covers the boot line in
# SHA256SUMS. #3922 added it, #3928 put the file back the way it was, both merged, and the next keyed cut shipped an
# unsigned stick with nothing failing - so this row runs mkimage's own set lines with a throwaway key.
add_test(NAME stick_set_signing COMMAND sh ${CMAKE_SOURCE_DIR}/tests/stick_set_signing_test.sh)
set_tests_properties(stick_set_signing PROPERTIES SKIP_RETURN_CODE 77)
# engine#1564: which files the copyright gate looks at -- a staged file is seen, an untracked one is seen (that is why
# running it before `git add` is useful), an ignored one is not. A throwaway repo in a temp dir: no build, no device.
add_test(NAME copyright_gate COMMAND ${CMAKE_SOURCE_DIR}/tests/copyright_gate_test.sh)
# engine#1701: the NPU hold's queue/token follow ONEBIT_HOLD_DIR, and its queue settings never reach the payload.
# Shell only (a stub gpu-hold plus the tree's own), no device, ~1 s.
add_test(NAME npu_hold COMMAND bash ${CMAKE_SOURCE_DIR}/tests/npu_hold_test.sh)
# engine#1696: the gpu_hold_* registrations live in cmake/tests-gpu-hold.cmake. It is no longer named here: every
# cmake/tests-*.cmake is included by the glob near the end of this file (engine#1979).
# engine#1485: the two port read-backs the route tests use (tests/serve_port.sh). Script-based, no device, no model --
# it feeds the parsers the exact lines `1bit serve` and `llama-server` print, because a read-back that silently returns
# empty turns into "the server did not come up" and is blamed on whatever the row under test checks.
add_test(NAME serve_port COMMAND bash ${CMAKE_SOURCE_DIR}/tests/serve_port_test.sh)
# engine#1844: the serve_context_limit row's classifier used to accept anything that was not 2xx, so a server that DIED
# mid-request (curl 000) or answered 5xx passed as "a refusal". The classifier and its pass set are pure functions of
# (http code, body), so their cases -- especially the ones that must reject -- run here with no model, no server and no
# device. Deliberately OUTSIDE if(ONEBIT_SERVE_TEST_GGUF): that row is device-gated, and the whole point is that the
# classification is checked in every configure, including the ones that never load a model.
add_test(NAME serve_context_limit_classify COMMAND bash ${CMAKE_SOURCE_DIR}/tests/serve_context_limit_test.sh --self-test)
# engine#1785: `serve --flash` names two settings (--ctx-size 1024, --prefix-pin on --device npu) and refuses what
# contradicts them. Every case ends in the option check, so the row needs no model, no device and no port.
add_test(NAME serve_flash_refusals COMMAND bash ${CMAKE_SOURCE_DIR}/tests/serve_flash_test.sh $<TARGET_FILE:onebit>)
# engine#3856: a halogen .hgn/.hnpw file is refused by name, before a reader opens it, with the way out (GGUF or Q4NX)
add_test(NAME halogen_refusal COMMAND bash ${CMAKE_SOURCE_DIR}/tests/halogen_refusal_test.sh $<TARGET_FILE:onebit>)
# engine#3854: a Strata pack (.strata, one part of a split pack, or any file carrying its STRATA\0\1 magic) is
# refused before a reader opens it, with the same base model as GGUF named as the way out
add_test(NAME strata_refusal COMMAND bash ${CMAKE_SOURCE_DIR}/tests/strata_refusal_test.sh $<TARGET_FILE:onebit>)
# engine#3855: a libosmos pack (osmos.json) loads natively in serve (stock GGUF, --ple, delta/patch cache)
add_test(NAME osmos_pack_serve COMMAND bash ${CMAKE_SOURCE_DIR}/tests/osmos_pack_serve_test.sh $<TARGET_FILE:onebit>)
# engine#3855: malformed/incomplete packs keep their named manifest refusals (the old structural refusal is gone)
add_test(NAME osmos_pack_refusal COMMAND bash ${CMAKE_SOURCE_DIR}/tests/osmos_pack_refusal_test.sh $<TARGET_FILE:onebit>)
# engine#3850: a DSpark draft head is a drafter, not a model -- refused by its general.architecture
add_test(NAME dspark_head_refusal COMMAND bash ${CMAKE_SOURCE_DIR}/tests/dspark_head_refusal_test.sh $<TARGET_FILE:onebit>)
# engine#1594: every target ci.yml's `cmake --build --target …` list names must exist in the configuration ci.yml
# creates. #1583 added one name for a target defined inside if(ONEBIT_NPU), which CI does not configure -- and ninja
# rejects the whole command line before building anything, so `onebit` stopped being compiled for every PR. Reads the
# two files, no build and no submodules; --self-test drives it.
# engine#1864: `find_package(Python3)` used to be at :761, long after the first `${Python3_EXECUTABLE}` users above, so those
# registrations carried an EMPTY interpreter and ctest executed each script directly -- which passes only while the file keeps
# its exec bit (a mode-only rewrite of tools/ci/hrx_build_scope.py turned that row into BAD_COMMAND). Find the interpreter
# first and register every Python test through one place: it runs the script THROUGH the interpreter, and on a machine
# without one the test is dropped with a status line instead of a .py being handed to the kernel as a program.
find_package(Python3 COMPONENTS Interpreter)
function(add_python_test name)
    if(Python3_Interpreter_FOUND)
        add_test(NAME ${name} COMMAND ${Python3_EXECUTABLE} ${ARGN})
        # engine#2344 review: ctest runs a test in the BUILD directory unless told otherwise, so a python
        # row whose tool defaults to `--root .` looked for CMakeLists.txt where there is none -- the
        # self-test passed beside a failing check and the log said only "no CMakeLists.txt under .".
        # The source tree is what these rows are about; a row that needs the build tree says so itself.
        set_tests_properties(${name} PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    else()
        message(STATUS "ctest: not registering ${name} (no Python3 interpreter)")
    endif()
endfunction()
# engine#3883 Windows step 1: the plan Lemonade's onebit backend runs on Windows (under Wine on a cross build). Registered
# after find_package(Python3) (engine#1864), in a Windows configuration only.
if(WIN32)
    add_python_test(windows_print_backend ${CMAKE_SOURCE_DIR}/tests/windows_print_backend_test.py
                    ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:onebit>)
    if(TEST windows_print_backend)
        set_tests_properties(windows_print_backend PROPERTIES LABELS windows TIMEOUT 300)
    endif()
endif()
# engine#3848 item 1 (review, 12-10): the in-process surface had 660 lines and no ctest row, so no CI leg ever
# opened /health, /v1/models or /v1/chat/completions. The row builds its OWN model -- a two-layer
# llama-architecture GGUF with a byte-token vocabulary, ~420 KB in a temp dir -- so it needs no checkpoint on
# disk and no device (the server runs --ngl 0). It also holds the two crashes fixed beside it: an invalid-UTF-8
# dump() that killed the process, and a prompt past the batch cap, which GGML_ABORTed in llama_decode.
# Registered here, after find_package(Python3) and the add_python_test above, and only in a build that has the
# subcommand. No add_dependencies: the row is a script, not a target.
if(ONEBIT_LLAMA_INPROC)
    add_python_test(llama_inproc ${CMAKE_SOURCE_DIR}/tests/llama_inproc_test.py $<TARGET_FILE:onebit>)
    if(TEST llama_inproc)
        set_tests_properties(llama_inproc PROPERTIES SKIP_RETURN_CODE 77)   # no numpy or gguf-py: a skip
    endif()
    # Llama 4's <|eom|> spelling (official tokenizer id 200007) is not in llama.cpp's EOG auto-detect;
    # serve finds it in the GGUF vocabulary and treats it as end of generation on both GGUF routes.
    add_python_test(llama4_eom ${CMAKE_SOURCE_DIR}/tests/llama4_eom_test.py $<TARGET_FILE:onebit>)
    if(TEST llama4_eom)
        set_tests_properties(llama4_eom PROPERTIES SKIP_RETURN_CODE 77)     # no numpy or gguf-py: a skip
    endif()
    # reasoning_budget_tokens end to end on `1bit serve` (default .gguf route) and `1bit llama-serve`: a tiny
    # synthetic thinking model built in the test (no checkpoint on disk, CPU only) covers the budget closing the
    # think block, the 400 refusal on raw completions, the --reasoning-budget CLI default and the request override.
    add_python_test(reasoning_budget_e2e ${CMAKE_SOURCE_DIR}/tests/reasoning_budget_e2e_test.py $<TARGET_FILE:onebit>)
    if(TEST reasoning_budget_e2e)
        set_tests_properties(reasoning_budget_e2e PROPERTIES SKIP_RETURN_CODE 77)   # no numpy or gguf-py: a skip
    endif()
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # NOTE: cmake/hrx.cmake is included later in this file, so TARGET llama_hrx is not defined yet here;
        # _onebit_embed_hrx_external (set with the onebit target above) is the condition.
        if(_onebit_embed_hrx_external)
            set(_embed_server_lib "${CMAKE_BINARY_DIR}/hrx/llama/bin/libllama-server-impl.so")
            set(_embed_common_lib "${CMAKE_BINARY_DIR}/hrx/llama/bin/libllama-common.so.1")
            set(_embed_child_bin "${CMAKE_BINARY_DIR}/hrx/llama/bin/llama-server")
            add_test(NAME embed_httplib_boundary COMMAND bash ${CMAKE_SOURCE_DIR}/tests/embed_httplib_boundary_test.sh
                     ${_embed_server_lib} ${_embed_common_lib})
        elseif(TARGET llama-server-impl AND TARGET llama-common)
            add_test(NAME embed_httplib_boundary COMMAND bash ${CMAKE_SOURCE_DIR}/tests/embed_httplib_boundary_test.sh
                     $<TARGET_FILE:llama-server-impl> $<TARGET_FILE:llama-common>)
        endif()
        if(_onebit_embed_hrx_external)
            add_test(NAME embed_server COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_server_test.py
                     $<TARGET_FILE:onebit> ${_embed_child_bin})
        elseif(TARGET llama-server)
            add_test(NAME embed_server COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_server_test.py
                     $<TARGET_FILE:onebit> $<TARGET_FILE:llama-server>)
        endif()
        if(TEST embed_server)
            # #3858: exercise conversion, caching and inference in the embedded CPU server.
            add_test(NAME hf_quant_serve COMMAND ${Python3_EXECUTABLE}
                     ${CMAKE_SOURCE_DIR}/tests/hf_quant_serve_test.py $<TARGET_FILE:onebit>)
            set_tests_properties(hf_quant_serve PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300
                ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/third_party/llama.cpp/gguf-py")
            set_tests_properties(embed_server PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
            set_tests_properties(embed_server PROPERTIES
                ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/third_party/llama.cpp/gguf-py")
        endif()
        if(_onebit_embed_hrx_external)
            add_test(NAME embed_mmproj COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_mmproj_test.py
                     $<TARGET_FILE:onebit> ${CMAKE_BINARY_DIR}/hrx/llama/bin/llama-server)
        elseif(TARGET llama-server)
            add_test(NAME embed_mmproj COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_mmproj_test.py
                     $<TARGET_FILE:onebit> $<TARGET_FILE:llama-server>)
        endif()
        if(TEST embed_mmproj)
            set_tests_properties(embed_mmproj PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
        endif()
        if(_onebit_embed_hrx_external)
            add_test(NAME embed_mtp COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_mtp_test.py
                     $<TARGET_FILE:onebit> ${CMAKE_BINARY_DIR}/hrx/llama/bin/llama-server)
        elseif(TARGET llama-server)
            add_test(NAME embed_mtp COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_mtp_test.py
                     $<TARGET_FILE:onebit> $<TARGET_FILE:llama-server>)
        endif()
        if(TEST embed_mtp)
            set_tests_properties(embed_mtp PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
        endif()
        if(_onebit_embed_hrx_external)
            add_test(NAME embed_dflash COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_dflash_test.py
                     $<TARGET_FILE:onebit> ${CMAKE_BINARY_DIR}/hrx/llama/bin/llama-server)
        elseif(TARGET llama-server)
            add_test(NAME embed_dflash COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_dflash_test.py
                     $<TARGET_FILE:onebit> $<TARGET_FILE:llama-server>)
        endif()
        if(TEST embed_dflash)
            set_tests_properties(embed_dflash PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
        endif()
        if(_onebit_embed_hrx_external)
            add_test(NAME embed_moe_stream COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_moe_stream_test.py
                     $<TARGET_FILE:onebit> ${CMAKE_BINARY_DIR}/hrx/llama/bin/llama-server)
        elseif(TARGET llama-server)
            add_test(NAME embed_moe_stream COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_moe_stream_test.py
                     $<TARGET_FILE:onebit> $<TARGET_FILE:llama-server>)
        endif()
        if(TEST embed_moe_stream)
            set_tests_properties(embed_moe_stream PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
        endif()
    endif()
endif()
# engine#1864: the ordering rule itself, checked on the file (no configure, no build): every ${Python3_EXECUTABLE} use has
# to follow the find_package above. The nine that did not ran through their exec bit, and a mode-only rewrite of one
# script turned the row into BAD_COMMAND.
# engine#3216: four tools carried a `--self-test` that nothing invoked, and `tool_selftest_wired_check` called them
# wired because their NAME appeared in a row for another subcommand (`registry_build.py` had --check-gaps/-check-pins/
# --check and an eight-arm --self-test that ran nowhere). The checker now requires the marker on the same line as the
# name; these are the rows that make that rule true instead of merely strict. `registry_build_self` is not among them
# because #3212/#3217 already wired it above.
# engine#3857: `1bit convert-hf` needs the HF -> GGUF tensor-name table, and that table is the pinned llama.cpp
# fork's own TensorMap (gguf-py/gguf/tensor_mapping.py). Generate the C++ table here, at configure time, so the
# binary carries the map the submodule under it carries -- and so a pin bump that renames a tensor fails the
# configure instead of producing a wrong GGUF at run time.
if(Python3_Interpreter_FOUND)
    set(ONEBIT_HF2GGUF_MAP ${CMAKE_BINARY_DIR}/generated/hf2gguf_map.inc)
    set(_onebit_gguf_py ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/gguf-py)
    # engine#3857 / backlog 12-11: the map is read from the PINNED fork's gguf-py, never from an installed
    # `gguf` wheel (an old wheel has no MODEL_ARCH.OPT and the failure used to read as a code defect). A
    # missing checkout is named here, before Python can fall back to site-packages.
    # A fresh `git worktree` shares no submodules with the tree it was cut from, which is the commonest way to
    # land here: the directory is empty, the probe then imports whatever `gguf` the interpreter happens to have,
    # and the failure reads as a wrong wheel rather than an uninitialised submodule (BACKLOG 12-12: four attempts
    # and ~20 minutes to review a one-file test PR).  Say so in the message, not only in the fix.
    if(NOT EXISTS ${_onebit_gguf_py}/gguf/__init__.py)
        message(FATAL_ERROR "engine#3857: ${_onebit_gguf_py} is missing; the HF->GGUF map needs the pinned "
                            "llama.cpp. A fresh `git worktree` always looks like this (submodules are "
                            "not shared with the tree it was cut from). Run: git submodule update --init --depth 1 "
                            "third_party/llama.cpp")
    endif()
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${_onebit_gguf_py}"
                ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/hf2gguf/gen_tensor_map.py
                --gguf-py ${_onebit_gguf_py} --out ${ONEBIT_HF2GGUF_MAP}
        RESULT_VARIABLE _hf2gguf_rc OUTPUT_VARIABLE _hf2gguf_out ERROR_VARIABLE _hf2gguf_err)
    if(NOT _hf2gguf_rc EQUAL 0)
        message(FATAL_ERROR "engine#3857: cannot generate the HF->GGUF tensor map with "
                            "${Python3_EXECUTABLE} against ${ONEBIT_GGUF_PY} (the interpreter must be able to "
                            "import that gguf-py, which needs numpy): ${_hf2gguf_out}${_hf2gguf_err}")
    endif()
    message(STATUS "${_hf2gguf_out}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                 ${CMAKE_SOURCE_DIR}/tools/hf2gguf/gen_tensor_map.py
                 ${CMAKE_SOURCE_DIR}/third_party/llama.cpp/gguf-py/gguf/tensor_mapping.py)
endif()
add_python_test(census_counters_self ${CMAKE_SOURCE_DIR}/tools/ci/census_counters_check.py --self-test)
# a doc that cites `third_party/<x>/<file>:<line>` must be right at the pin in this tree; three PRs each
# corrected one such sentence because nothing checked it.
add_python_test(doc_pin_citation_self ${CMAKE_SOURCE_DIR}/tools/ci/doc_pin_citation_check.py --self-test)
# docs/milestones.md is the week's record: a row must carry a date, stay newest-last and cite its source.
add_python_test(doc_milestone_self ${CMAKE_SOURCE_DIR}/tools/ci/doc_milestone_check.py --self-test)
# BACKLOG 12-16 (pi-notes): the site renders docs/*.md with python-markdown and exits 1 on a page with
# other than one <h1>. docs/quant-ladder.md:287 (a 4-space `# ` line after a list item) rendered a second
# <h1> and broke the public site's build from 12-15 until #4596; nothing on the engine side rendered the docs.
add_python_test(doc_h1 ${CMAKE_SOURCE_DIR}/tools/ci/doc_h1_check.py --check --root ${CMAKE_SOURCE_DIR})
add_python_test(doc_h1_self ${CMAKE_SOURCE_DIR}/tools/ci/doc_h1_check.py --self-test)
# exit 77 with a named reason when python-markdown is not installed (wrong host, not a docs failure)
set_tests_properties(doc_h1 doc_h1_self PROPERTIES SKIP_RETURN_CODE 77)
# BACKLOG 12-13: --report is print-only, so the file a gate checks is the file the reader looked at.
add_python_test(census_report_self ${CMAKE_SOURCE_DIR}/tools/census.py --self-test)
# A config pin is not a gitlink, so the submodule walk cannot see it and a stale branch can revert one invisibly
# (BACKLOG 12-12). The arms are the parse and the verdict -- the compare API is exercised by the required step.
add_python_test(check_pins_self ${CMAKE_SOURCE_DIR}/tools/check_pins.py --self-test)
# engine#3237: the release ships signed-manifest NPU kernel sets, and `tools/npu_set_scheme.py` decides which set
# an image carries -- it was the one release-path tool with no arms at all (`--self-test` was not a verb, and the
# `check` verb needs a staged set plus a release key). The arms are hermetic: two schemes and the three failure
# shapes, all built from bytes in a temp dir, so they run wherever ctest does.
add_python_test(npu_set_scheme_self ${CMAKE_SOURCE_DIR}/tools/npu_set_scheme.py --self-test)
# OS-UPDATER item 3: the release signature tool's own arms (RFC 8032 key, tampered image/SUMS, foreign key)
add_python_test(release_sign_self ${CMAKE_SOURCE_DIR}/tools/release_sign.py --self-test)
# engine#3868: the picker's list is generated from the registry, never hand-edited; --check is what keeps the ESV
# (the image's model-picker.tsv) in step with registry/loom-community.json.
add_python_test(model_picker_tsv_self ${CMAKE_SOURCE_DIR}/tools/model_picker_tsv.py --self-test)
add_test(NAME model_picker_tsv_check COMMAND python3 -I ${CMAKE_SOURCE_DIR}/tools/model_picker_tsv.py --check)
# engine#3857: `1bit convert-hf` against a checkpoint the test writes itself (two small tensors, BF16 and FP16),
# read back with the fork's GGUF parser. The binary is passed in, so the row runs the build under test.
add_test(NAME hf2gguf_convert COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/hf2gguf_convert_test.py
         $<TARGET_FILE:onebit>)
set_tests_properties(hf2gguf_convert PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME bitnet_i2s COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/bitnet_i2s.py)
set_tests_properties(bitnet_i2s PROPERTIES SKIP_RETURN_CODE 77)
# engine#3857: the accuracy gate's own arms. It runs llama-perplexity against two GGUFs for the real
# answer, so the row here is the offline half: argument order (candidate in -m, reference in -md), the
# summary parse, the inclusive bar, and that a run which could not measure exits 2 instead of reading
# as 0 % agreement. No model and no llama-perplexity build needed.
add_test(NAME top1_agree_selftest COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/hf2gguf/top1_agree.py --self-test)
# engine#3310: os/v3/puppy/stage-node.sh on a fake Node.js release (gzip, so it runs in the CI container; 77 = skip without gzip)
add_test(NAME stage_node COMMAND sh ${CMAKE_SOURCE_DIR}/tests/stage_node_test.sh)
set_tests_properties(stage_node PROPERTIES SKIP_RETURN_CODE 77)
# engine#3287: the stick's online data-partition grow, on a loop-device stick mounted while it grows (root + loop devices;
# 77 = skip where the runner has neither, so a skip is recorded as a skip, never as a pass)
add_test(NAME grow_data COMMAND sh ${CMAKE_SOURCE_DIR}/tests/grow_data_test.sh)
set_tests_properties(grow_data PROPERTIES SKIP_RETURN_CODE 77)
add_python_test(npu_catalogue_filter_self ${CMAKE_SOURCE_DIR}/tools/npu_catalogue_filter.py --self-test)  # engine#3287
# engine#3863: a family table cannot say which Q4NX *sizes* a payload serves -- a pack loads only when a sealed
# set is named for its shape, and the failure otherwise is a shape in a load error. The arms are hermetic (packs
# and a payload written into a temp dir), so they run wherever ctest does, and they compare the two padding grids
# against tools/npu_plan.py's so the printed shape and the planned one cannot drift.
add_python_test(q4nx_coverage_self ${CMAKE_SOURCE_DIR}/tools/q4nx_coverage.py --self-test)  # engine#3863
add_test(NAME pstore_harvest COMMAND sh ${CMAKE_SOURCE_DIR}/tests/pstore_harvest_test.sh)
# The crash store loads on every boot path (03onboard-efivars loads efi_pstore even when efivarfs was already mounted)
# and the lockup sysctls panic without rebooting (owner, 4 Dec: "the OS better get logs installed").
add_test(NAME efivars_pstore COMMAND sh ${CMAKE_SOURCE_DIR}/tests/efivars_pstore_test.sh)
add_test(NAME thermal_log COMMAND sh ${CMAKE_SOURCE_DIR}/tests/thermal_log_test.sh)
# scripts/thermal-run.sh: rc passthrough, and a job frozen when the sensor becomes unreadable is thawed and reported.
add_test(NAME thermal_run COMMAND sh ${CMAKE_SOURCE_DIR}/tests/thermal_run_test.sh)
add_test(NAME npu_idle_evict COMMAND sh ${CMAKE_SOURCE_DIR}/tests/npu_idle_evict_test.sh)
add_test(NAME heavy_wrapper COMMAND sh ${CMAKE_SOURCE_DIR}/tests/heavy_wrapper_test.sh)
# engine#3478: a held turn waits in Lemonade's load path with no bytes on the wire until the hold ends, and the appliance
# page's fetch has no timeout of its own, so 1bit-webapp-proxy's upstream socket timeout is the only deadline it has. It
# was 900 s while 1bit-heavy's default hold window is 3600 s; the test locks the proxy's bound to the window and drives a
# silent (held) upstream inside the bound and past it. Seconds-long: the shipped 4500 s bound is scaled through the
# proxy's own ONEBIT_WEBAPP_UPSTREAM_TIMEOUT.
add_test(NAME loom_companions COMMAND sh ${CMAKE_SOURCE_DIR}/tests/loom_companions_test.sh)
add_test(NAME webapp_proxy_hold_timeout COMMAND sh ${CMAKE_SOURCE_DIR}/tests/webapp_proxy_hold_timeout_test.sh)
add_test(NAME webapp_update COMMAND sh ${CMAKE_SOURCE_DIR}/tests/webapp_update_test.sh)
set_tests_properties(webapp_update PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME webapp_update_lan COMMAND sh ${CMAKE_SOURCE_DIR}/tests/webapp_update_lan_test.sh)
set_tests_properties(webapp_update_lan PROPERTIES SKIP_RETURN_CODE 77)
# RESOURCE_LOCK route_ports: the row starts a fake loopback upstream; the census reads the script and
# requires the lock on anything that binds one (tests/route_port_lock_test.py).
add_test(NAME laya_fetch COMMAND sh ${CMAKE_SOURCE_DIR}/tests/laya_fetch_test.sh)
add_test(NAME loom_payload COMMAND sh ${CMAKE_SOURCE_DIR}/tests/loom_payload_test.sh)
# the Loom tools every package ships as loom/ (scripts/stage-loom-tools.sh): staging, the empty-environment runs, an
# offline fetch smoke and the pin refusals, on miniature wheels
add_test(NAME loom_tools COMMAND sh ${CMAKE_SOURCE_DIR}/tests/loom_tools_test.sh)
set_tests_properties(loom_tools PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME loom_profile COMMAND sh ${CMAKE_SOURCE_DIR}/tests/loom_profile_test.sh)
if(Python3_Interpreter_FOUND)
    add_test(NAME loom_qwen35 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/loom_qwen35_test.py)
endif()
add_test(NAME shutdown_watch COMMAND sh ${CMAKE_SOURCE_DIR}/tests/shutdown_watch_test.sh)
add_test(NAME box_memguard COMMAND sh ${CMAKE_SOURCE_DIR}/tests/box_memguard_test.sh)
add_test(NAME update_shadow COMMAND sh ${CMAKE_SOURCE_DIR}/tests/update_shadow_test.sh)
add_test(NAME update_check COMMAND sh ${CMAKE_SOURCE_DIR}/tests/update_check_test.sh)
add_test(NAME update_latest COMMAND sh ${CMAKE_SOURCE_DIR}/tests/update_latest_test.sh)
add_test(NAME update_workdir COMMAND sh ${CMAKE_SOURCE_DIR}/tests/update_workdir_test.sh)
add_test(NAME update_identity COMMAND sh ${CMAKE_SOURCE_DIR}/tests/update_identity_test.sh)
# engine#3914: a set being installed from a release stick is checked against the INSTALLED system's release key, not
# against a key the stick carries. The functions over throwaway keys and fake slots: no root, no disk, no mount.
add_test(NAME update_stick_sig COMMAND sh ${CMAKE_SOURCE_DIR}/tests/update_stick_sig_test.sh)
set_tests_properties(update_stick_sig PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME update_notice COMMAND sh ${CMAKE_SOURCE_DIR}/tests/update_notice_test.sh)
# engine#3342 end to end: the real `1bit-update` against a loop-mounted installed disk, then the new release booted as an
# overlay and what the machine sees checked. Needs root + loop devices + getfattr/setfattr: returns 77 in CI.
add_test(NAME update_e2e_loop COMMAND sh ${CMAKE_SOURCE_DIR}/tests/update_e2e_loop_test.sh)
set_tests_properties(update_e2e_loop PROPERTIES SKIP_RETURN_CODE 77)
# engine#3909 end to end: the real 1bit-stick-update / `1bit-update --target-data` from a loop "stick" onto a loop
# "install" (refusals, a --plan that writes nothing, the update, strixhalo's custom-entry shape, the recorded rollback).
add_test(NAME stick_update_e2e_loop COMMAND sh ${CMAKE_SOURCE_DIR}/tests/stick_update_e2e_loop_test.sh)
set_tests_properties(stick_update_e2e_loop PROPERTIES SKIP_RETURN_CODE 77)
# engine#3939: the private-mount-namespace guard both loop tests re-enter through is decided by the namespace the
# process is in, not by an inherited ONEBIT_E2E_NS. The two mount arms need root, like the tests they guard: in CI only
# the `wired` arm runs and the row returns 77.
add_test(NAME e2e_ns_guard COMMAND sh ${CMAKE_SOURCE_DIR}/tests/e2e_ns_guard_test.sh)
# engine#3939 ask 3: both e2e loop tests prove their /proc/cmdline fixture landed before the real updater runs.
add_test(NAME e2e_cmdline_override COMMAND bash ${CMAKE_SOURCE_DIR}/tests/e2e_cmdline_override_test.sh ${CMAKE_SOURCE_DIR})
set_tests_properties(e2e_ns_guard PROPERTIES SKIP_RETURN_CODE 77)
add_python_test(loom_arch_probe ${CMAKE_SOURCE_DIR}/tools/loom_arch_probe.py --self-test)  # engine#3221: arms only, no GGUF needed
add_python_test(dupdef_check_self ${CMAKE_SOURCE_DIR}/tools/ci/dupdef_check.py --self-test)
add_python_test(stale_expectations_self ${CMAKE_SOURCE_DIR}/tools/ci/stale_expectations_check.py --self-test)
add_python_test(python_test_order_check ${CMAKE_SOURCE_DIR}/tests/python_test_order_check.py --check --root ${CMAKE_SOURCE_DIR})
add_python_test(python_test_order_check_self ${CMAKE_SOURCE_DIR}/tests/python_test_order_check.py --self-test)
# engine#3193: the harness both arms of the Unsloth comparison are measured with. Its --self-test drives the stub in
# tools/sse_stub.py, which streams the same words in each shape a server may use - the check that separates "the
# backend returned nothing my client reads" from "my client cannot read what it returned". Wired here because
# tool_selftest_wired refuses a tool whose arms nothing ever runs.
add_python_test(unsloth_probe_self ${CMAKE_SOURCE_DIR}/tools/unsloth_probe.py --self-test)
# engine#3741 owner 12-19: nightly upstream canary pure-function arms (conflict status and JUnit parsers).
add_python_test(canary_self ${CMAKE_SOURCE_DIR}/tools/canary/nightly_canary.py --self-test)
# engine#2893 counted key-string mentions in one file and read zero as "cannot be reading it", which is how
# `temperature` and `top_k` were filed as silently dropped when app/npu_sampling.h reads both. This row classifies
# every request field by where its disposition lives (route parse, options parse, named refusal) and fails on a field
# that has none, so the sixth field cannot slip through the same way.
add_python_test(serve_field_census ${CMAKE_SOURCE_DIR}/tools/ci/serve_field_census.py --root ${CMAKE_SOURCE_DIR})
add_python_test(serve_field_census_self ${CMAKE_SOURCE_DIR}/tools/ci/serve_field_census.py --self-test)
# engine#2478: the lifecycle classifier and its cannot-tell exits are the whole
# point of this tool, so its --self-test runs as a test rather than as a comment.
add_python_test(iommu_dma_lifecycle_self ${CMAKE_SOURCE_DIR}/tools/diag/iommu_dma_lifecycle.py --self-test)
# engine#3223: the ctest-row NAME collision checker. Its own arms run here because the checker that catches an
# unwired self-test (tool_selftest_wired_check, tightened in #3219) said so about this file on the first build --
# which is the rule working on the lane that wrote it.
add_python_test(ctest_row_name_self ${CMAKE_SOURCE_DIR}/tools/ci/ctest_row_name_check.py --self-test)
# engine#2916: the pair check's self-test, wired because a tool with a --self-test that no
# runner names is a self-test nobody runs (tool_selftest_wired_check says so, and it said so
# about this file in the PR's first build).
add_python_test(loomc_pair_check_self ${CMAKE_SOURCE_DIR}/tools/ci/loomc_pair_check.py --self-test)
# engine#2878: the fold tool is only useful if its output is something llama-hadamard.cpp can run,
# and that is what this row checks; it had no runner, so tests_referenced named it.
add_python_test(hadamard_fold_test ${CMAKE_SOURCE_DIR}/tests/hadamard_fold_test.py)
# A fold of a qwen35-shaped model is a different question: block_count 65 and nextn_predict_layers 1
# make blk.64 the MTP block, which a llama-model without --mtp never loads, and the prism loader's
# foldable list is narrower than llama-hadamard.cpp's (no ssm_alpha/ssm_beta/ssm_ba). A folded file
# that disagrees with either refused to load at all, which no unit arm of the tool could see: this
# row folds a synthetic 65-block model and asserts the stamped list, the untouched bytes and the
# recipe preflight's agreement.
add_python_test(hadamard_fold_qwen35_test ${CMAKE_SOURCE_DIR}/tests/hadamard_fold_qwen35_test.py)
# The NVFP4 recipe is the thing that produces a 27B's NVFP4 file (docs/nvfp4-recipe.md), and three
# things about it can only be seen by RUNNING it: whether the fold landed on the axis the loader
# rotates (llama-impl.h llama_mul_mat_hadamard, ne[0]), whether the python NVFP4 encoder is the C
# one, and whether the refusals refuse. The self-test is wired too: it is the numeric arm that runs
# without a llama-quantize, so the row still has arms on a machine that only has python.
set(ONEBIT_NVFP4_TEST_QUANTIZE "" CACHE FILEPATH
    "llama-quantize for nvfp4_recipe_test (default: $LLAMA_QUANTIZE, then PATH)")
add_python_test(nvfp4_recipe_self ${CMAKE_SOURCE_DIR}/tools/nvfp4_recipe.py --self-test)
# The fixture row is registered only where its quantizer exists. The engine build does not produce
# llama.cpp's tools, so in CI there is no llama-quantize: the row would SKIP, and the "every test that did
# not run is a known one" gate refuses to baseline a test whose BINARY is missing (tools/ci/ctest_skips.txt:
# "that is a build-list mistake, not a fixture"). Registering it only when a quantizer was named keeps that
# honest: pass -DONEBIT_NVFP4_TEST_QUANTIZE=/path/to/llama-quantize (or set $LLAMA_QUANTIZE) on a machine
# that has one, and the fold axis, the encoder bit-exactness and the refusals are all exercised there.
set(_nvfp4_quantize "${ONEBIT_NVFP4_TEST_QUANTIZE}")
if(NOT _nvfp4_quantize AND DEFINED ENV{LLAMA_QUANTIZE})
    set(_nvfp4_quantize "$ENV{LLAMA_QUANTIZE}")
endif()
if(NOT _nvfp4_quantize)
    find_program(_nvfp4_quantize NAMES llama-quantize HINTS "${CMAKE_BINARY_DIR}/bin")
endif()
if(_nvfp4_quantize)
    add_python_test(nvfp4_recipe_test ${CMAKE_SOURCE_DIR}/tests/nvfp4_recipe_test.py)
    set_tests_properties(nvfp4_recipe_test PROPERTIES
                         ENVIRONMENT "LLAMA_QUANTIZE=${_nvfp4_quantize}")
else()
    message(STATUS "nvfp4_recipe_test: not registered (no llama-quantize; pass -DONEBIT_NVFP4_TEST_QUANTIZE=...)")
endif()
# One numbering for general.file_type: ggml/include/ggml.h, include/llama.h and gguf-py's
# LlamaFileType all describe the same number, and they disagreed about MXFP4/NVFP4 (25/26 vs 38/39)
# until this branch. The row parses the submodule's sources in place, so a pin bump re-checks it.
add_python_test(ftype_enum_agree_test ${CMAKE_SOURCE_DIR}/tests/ftype_enum_agree_test.py)
set_tests_properties(ftype_enum_agree_test PROPERTIES SKIP_RETURN_CODE 77)
add_python_test(ci_targets ${CMAKE_SOURCE_DIR}/tools/ci/ci_targets_check.py --check --root ${CMAKE_SOURCE_DIR})
add_python_test(ci_targets_self ${CMAKE_SOURCE_DIR}/tools/ci/ci_targets_check.py --self-test)
# engine#2878: the parser is the part of the fault-burst capture that has to be right, and it is
# pure, so its self-test runs here; the capture itself needs the box.
add_python_test(fault_burst_capture_self ${CMAKE_SOURCE_DIR}/tools/diag/fault_burst_capture.py --self-test)
# engine#2641: #2625 merged with its own conflict markers still in docs/nvme-iommu-fault-triage.md, inside a ```bash
# block, so the page did not render and nothing noticed -- the merge kept them because the file was never read back.
# The check is stateful on purpose: a bare `=======` is a Markdown underline or a shell rule (the first version
# flagged 10 of those on a clean tree), so a separator counts only inside an unterminated conflict block.
add_python_test(conflict_marker ${CMAKE_SOURCE_DIR}/tools/ci/conflict_marker_check.py --check --root ${CMAKE_SOURCE_DIR})
add_python_test(conflict_marker_self ${CMAKE_SOURCE_DIR}/tools/ci/conflict_marker_check.py --self-test)
# engine#4057 review: the `ops` row in scripts/hw-gate.sh decides PASS/FAIL from a test-backend-ops log, and its
# branch ORDER is the contract -- the known-gap branch returned PASS without looking at the failing case in the same
# log, a window that opens the moment the pin passes fork 946fd513ca. This drives the shipped function with synthetic
# logs (clean, known-gap skip, failing case + known-gap skip, zero cases ran, unknown skip).
add_python_test(hw_gate_ops_row ${CMAKE_SOURCE_DIR}/tools/ci/hw_gate_ops_row_check.py --check)
add_python_test(hw_gate_ops_row_self ${CMAKE_SOURCE_DIR}/tools/ci/hw_gate_ops_row_check.py --selftest)
# engine#2478: the map side, so the "stale translation" question can be asked of a capture instead of argued about.
# An unfiltered 795 s capture with 252,704 map/unmap events showed four of eight faults on an IOVA that was never
# mapped and never unmapped anywhere in the window -- absent and never re-created, not stale.
add_python_test(iommu_map_side_self ${CMAKE_SOURCE_DIR}/tools/diag/iommu_map_side.py --self-test)
# engine#803 gate, second half: the comparator that turns two --dump-logits directories into the KLD verdict the
# P4 gate asks for. No device and no model, so the gate is one command when a ticket is free; the self-test pins
# the four cases a KLD implementation gets wrong (identical -> exactly 0, a shift is positive and directional, a
# uniform shift stays 0, and an asymmetric file set is refused by name).
add_python_test(logits_kld_self ${CMAKE_SOURCE_DIR}/tools/logits_kld.py --self-test)
# the NPU route's quality score (same-top-1 + mean KLD against a llama-perplexity --kl-divergence-base file): reads
# the row logits `1bit npu-run --dump-rows` writes and applies the same arithmetic as llama-perplexity's
# kl_divergence(). No device, no model, no container; the self-test pins the arithmetic with a synthetic base file.
add_python_test(npu_kld_score_self ${CMAKE_SOURCE_DIR}/tools/npu_kld_score.py --self-test)
# engine#2542: the sampler's rate arithmetic (a frozen printed count with a growing dropped count is FAULTING,
# and a falling total is the ring buffer rotating, not a negative rate) is why the file is not a two-line shell
# loop. `tests_referenced` requires a row for any tools/**/*.py that declares --self-test, and it caught this
# omission on this PR -- which is the gate doing its job, not an obstacle.
add_python_test(iommu_fault_sampler_self ${CMAKE_SOURCE_DIR}/tools/diag/iommu_fault_sampler.py --self-test)
# engine#2542: the per-fault join. Its self-test covers the four verdicts, the handover case a window
# cannot express, and the no-timestamp line (which must never default to the nearest holder).
add_python_test(iommu_fault_attribution_self ${CMAKE_SOURCE_DIR}/tools/diag/iommu_fault_attribution.py --self-test)
# engine#2018: this one was in tools/ci/unreferenced_py_tests.txt as a baseline entry, and it should not have been: the
# file is portable and passes (worst-case |sum| 11.18e6 inside int32 at K=11008, 4 arms), it just never had a runner. A
# baseline records a test as never-run, which for a passing test is the wrong outcome -- so it is registered and the line
# is removed, which is the shrink the baseline's own comment asks for.
add_python_test(moe_expert_chunks_accum_test ${CMAKE_SOURCE_DIR}/tests/moe_expert_chunks_accum_test.py)
# engine#2018: the last baseline entry. The file recorded it as "needs the benchmark harness", but the test stubs
# llama-bench (stdlib only: hashlib/importlib.util/json/pathlib/platform/sys) and passes on a plain interpreter, so it is a
# test with no runner rather than a test that cannot run here. Registered, and the baseline is now empty: from here the
# sweep is zero-tolerance instead of a record of known gaps.
# engine#2138 slice: a merge's conflicts classified by kind, from git's index -- the conflicts a text search cannot
# see (add/delete with no markers) are the ones a pin merge is mostly made of. Device-free, no checkout.
add_python_test(conflict_triage_self ${CMAKE_SOURCE_DIR}/tools/ci/conflict_triage.py --self-test)
# engine#2335 review: a FetchContent dependency compiled into the app with no NOTICE entry. NOTICE is
# maintained by hand and nothing compared it to CMakeLists, so `stb_image` was fetched, compiled and
# shipped without a licence line until a reviewer noticed. Matched on the GIT_REPOSITORY URL: that is
# what the two files share (`stb` in CMake is `stb_image (nothings/stb)` in NOTICE, so the name is not).
# engine#2643: provenance() tells apart four cases a reader cannot re-check by eye -- same commit, absent
# object, ancestor at N commits, shallow clone -- and shipped with no arm. Hermetic: throwaway repos, no network.
add_python_test(hw_gate_manifest_self ${CMAKE_SOURCE_DIR}/tools/hw_gate_manifest.py selftest)
# engine#2478 review: a tool whose self-test nothing runs is a tool with no arms. The other rows live in
# cmake/tests-unreferenced-selftest-rows.cmake (engine#2456 made the same point for four of them); the checker
# below is what stops the next one from going quiet, across all three reference sources.
add_python_test(tool_selftest_wired ${CMAKE_SOURCE_DIR}/tools/ci/tool_selftest_wired_check.py)
add_python_test(tool_selftest_wired_self ${CMAKE_SOURCE_DIR}/tools/ci/tool_selftest_wired_check.py --self-test)
add_python_test(notice_covers_deps_self ${CMAKE_SOURCE_DIR}/tools/ci/notice_covers_deps.py --self-test)
# `--root` is explicit: add_python_test() sets no WORKING_DIRECTORY, so ctest runs this row in the BUILD
# directory and a `--root .` default would look for CMakeLists.txt where there is none (review of #2344 --
# the self-test passed next to a failing check, which is that diagnosis in one line).
add_python_test(notice_covers_deps ${CMAKE_SOURCE_DIR}/tools/ci/notice_covers_deps.py --check --root ${CMAKE_SOURCE_DIR})
# reviews: a PR that carries another PR's files lands two merge decisions as one, and one whose work base
# already has reads as a fresh duplicate. Both are invisible to a diffstat; this compares blobs. Device-free.
add_python_test(pr_carry_check_self ${CMAKE_SOURCE_DIR}/tools/ci/pr_carry_check.py --self-test)
# engine#2021 / engine#2369 review: `registry_build.py --check-gaps` iterates the classes that are PRESENT, so a
# branch that deletes a reviewed class passes it -- measured on #2021, where 41 classes became 40 and --check-gaps
# still printed "none of the 41 reviewed significant classes is mapped". A test row for the three arms that do see it.
# engine#2445 review: run the tool, not the file, so CI exercises `--self-test` itself -- a row that
# invokes tests/<tool>_test.py directly never notices if the flag stops working. Same row names, same arms.
add_python_test(registry_loss_check_test ${CMAKE_SOURCE_DIR}/tools/ci/registry_loss_check.py --self-test)
# engine#2406 puts "audit those on a pin bump" on the f16 ratchet's green line; this is that audit
# for the HIP add-on's kernels, which the ratchet cannot see (it walks *.loom).
add_python_test(hip_f16_audit_self ${CMAKE_SOURCE_DIR}/tools/ci/hip_f16_audit.py --self-test)
# engine#2416: the audit itself, not just its --self-test. The engine has no gpu-kernels submodule, so the row audits
# $GPU_KERNELS_DIR (or third_party/gpu-kernels) against config/gpu-kernels.config's pin, refuses a tree at any other
# commit, and with no tree prints "the add-on f16 audit did NOT run" and is reported as skipped (77), not passed.
add_test(NAME hip_f16_audit COMMAND ${Python3_EXECUTABLE}
         ${CMAKE_SOURCE_DIR}/tools/ci/hip_f16_audit.py --find ${CMAKE_SOURCE_DIR})
set_tests_properties(hip_f16_audit PROPERTIES SKIP_RETURN_CODE 77)
# engine#2398: the stale-branch test, which `tests_referenced` refuses to leave unregistered -- a test no
# runner names is a test nobody runs.
# engine#2445 review: the rows run the tool, so CI exercises the flag (a row naming the test file never
# would). base's own addition here -- guard_loss_check_self -- is kept as it is.
add_python_test(branch_stale_check_test ${CMAKE_SOURCE_DIR}/tools/ci/branch_stale_check.py --self-test)
# engine#2652: a commit pushed to a branch AFTER its PR merged is on a branch nothing will ever merge
# again -- the PR is MERGED, so the gate's reviewed-head rule has already done its job and cannot see
# the push. #2623 lost two commits that way (recovered by #2640) and #2605 lost one (recovered by
# #2654). The row below is the hermetic one: the tool builds throwaway repos in a temp dir.
add_python_test(merged_tail_check_self ${CMAKE_SOURCE_DIR}/tools/ci/merged_tail_check.py --self-test)
# engine#2761: the known-failure ratchet for the fork's ctest suite. Its --self-test is hermetic
# (it builds log fixtures in the process), so it is a default row like the one above. The ratchet's
# LIVE use needs the fork built and is the ci.yml job the issue asks for, not this row.
add_python_test(ctest_known_fail_self ${CMAKE_SOURCE_DIR}/tools/ci/ctest_known_fail.py --self-test)
# The live scan needs the network and `gh`, so it is off by default rather than a flaky default row;
# a scheduled workflow is its proper home, and that file needs the `workflow` token scope a lane does
# not have. Turn it on with -DMERGED_TAIL_CHECK_LIVE=ON to run it locally or in a job that has gh.
option(MERGED_TAIL_CHECK_LIVE "run the network merged-branch tail scan (needs gh + network)" OFF)
if(MERGED_TAIL_CHECK_LIVE)
  add_test(NAME merged_tail_check_live COMMAND ${Python3_EXECUTABLE}
           ${CMAKE_SOURCE_DIR}/tools/ci/merged_tail_check.py --days 10 --worktree ${CMAKE_SOURCE_DIR})
  set_tests_properties(merged_tail_check_live PROPERTIES SKIP_RETURN_CODE 77)
endif()
# engine#2429: the guard-loss check declares a self-test, so it needs a row -- tests_referenced_check caught
# this omission on the PR that added the tool, which is the check doing exactly its job.
add_python_test(guard_loss_check_self ${CMAKE_SOURCE_DIR}/tools/ci/guard_loss_check.py --self-test)
# engine#3106: the shallow-clone guard those tools ask first. Its arms include a real `git clone --depth 1`, because the
# whole point is a fact about git that a table cannot establish.
add_python_test(git_shallow_self ${CMAKE_SOURCE_DIR}/tools/ci/git_shallow.py --self-test)
# engine#3106: the guard's --self-test pins the decision table; this pins the WIRING by running the instruments in a real
# `git clone --depth 1` with the files they parse present, and requires each to name the shallow clone rather than
# answering cannot-tell for some other reason (a thin fixture is how an audit certifies safety it never tested -- the
# finding cl-hrxnan made while auditing this issue; the test is theirs, handed over when #3109 closed naming this PR).
add_test(NAME git_shallow_instruments COMMAND bash ${CMAKE_SOURCE_DIR}/tests/git_shallow_instruments_test.sh)
# ... and its documented 77 (not applicable here) has to be a skip rather than a failure: #3113 landed the row without
# this property, and a tree with no registry/*.json showed it as `git_shallow_instruments (Failed)` -- measured on merged
# main by the reviewer of #3116 (cl-review). The test's header says 77 = not applicable; ctest needs to be told.
set_tests_properties(git_shallow_instruments PROPERTIES SKIP_RETURN_CODE 77)
# engine#3116: the pre-PR runner's verdict table (0 ok / 77 skip / 2 cannot-tell / * fail), asserted without running the
# list. It exists because 2 fell through to FAIL: after #3107 the loss checks answer cannot-tell on a shallow clone, and
# `actions/checkout` is shallow by default, so a correct refusal read as a verdict on the PR.
add_test(NAME pre_pr_checks_self COMMAND bash ${CMAKE_SOURCE_DIR}/scripts/pre-pr-checks.sh --self-test)
# engine#3131: nothing in CI ran the checks themselves -- only a lane that remembered, and two of that page's own recorded
# incidents are "a check that exists and was not run". The WORKFLOW half of #3131 cannot land from this box (the token has
# `gist, read:org, repo`, no `workflow`: every `git push` and `gh api contents` is refused on `.github/workflows/*`), but
# the execution half does not need a workflow file: ci.yml runs the whole `ctest`, and rows live here. `--tree-only` drops
# the two rows that read the OPEN-PR SET (they would red every PR for a condition no author can fix -- #3131's own reason
# for not wiring those), and `--base-optional` is what makes it runnable in `actions/checkout`'s default depth: a `--depth 1`
# clone of one branch has that branch's remote ref and nothing else (measured), so `origin/main` does not resolve and the
# four `--base` rows are reported as `cannot-tell` -- counted and printed apart since engine#3116 -- instead of the run
# refusing with "--base does not resolve", which is right for a person and wrong for a checkout with no history.
# Measured on main at 7f8613b4c, full clone, under thermal-run.sh: 12 green / 3 skipped / 0 could not be told, wall 19.18 s.
# RUN_SERIAL because one row (`cmake_configure_check`) runs a CMake configure: a configure racing another row that reads the
# build tree is a race, not a check.
add_test(NAME pre_pr_checks_tree COMMAND bash ${CMAKE_SOURCE_DIR}/scripts/pre-pr-checks.sh --base origin/main
         --base-optional --fetch-base --tree-only)
# WORKING_DIRECTORY for the reason the other git-reading rows set it: ctest runs a test with the BUILD directory as its
# cwd, and an out-of-tree build (`-B ~/.cache/…`) is then outside the work tree, where the runner exits 2 with "not
# inside a git work tree" -- measured on a build dir under ~/.cache, where it took the two rows above down with it.
set_tests_properties(pre_pr_checks_tree PROPERTIES RUN_SERIAL TRUE WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# ... and the two modes that row depends on are a contract, not prose: `--tree-only` must drop exactly the open-PR rows,
# and `--base-optional` must turn a missing base into cannot-tell while still counting it. Two runs, ~2 s total on a
# cached configure check (the tools are the cost, and they run either way in the row above).
add_test(NAME pre_pr_checks_modes COMMAND bash ${CMAKE_SOURCE_DIR}/tests/pre_pr_checks_modes_test.sh)
set_tests_properties(pre_pr_checks_modes PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
# engine#2992: the pre-merge twin of merged_tail_check -- a stale open branch deletes main's newer lines when it
# merges, and the PR page shows a clean additive diff while it would do so. Self-test wired because
# tools/ci/tool_selftest_wired_check.py requires a tool that carries one to be named here.
add_python_test(pr_branch_stale_check_self ${CMAKE_SOURCE_DIR}/tools/ci/pr_branch_stale_check.py --self-test)
# orchestrator 12-11: a diff that moves a submodule gitlink must declare it in the PR title (`pins:`/`deps:`/`Bump`),
# because an accidental `git submodule update` and a deliberate pin are the same one-line diff (#4283/#4285 both merged
# that way). A tool that carries a self-test must be named here (tools/ci/tool_selftest_wired_check.py).
add_python_test(pr_gitlink_title_check_self ${CMAKE_SOURCE_DIR}/tools/ci/pr_gitlink_title_check.py --self-test)
# BACKLOG (hermes-review 12-11, bug line 6): `protect-main` sets `required_review_thread_resolution: true`, so a PR with every
# check green and an APPROVE verdict sits at MERGEABLE/BLOCKED while an unresolved thread (#4213, #4137, #4125 at the time)
# explains nothing. This row names the blocking threads; a tool that carries a self-test must be named here
# (tools/ci/tool_selftest_wired_check.py).
add_python_test(pr_review_threads_check_self ${CMAKE_SOURCE_DIR}/tools/ci/pr_review_threads_check.py --self-test)
# a CONFLICTING PR gets no pull_request runs; the row warns about the empty check list and its states are table-tested.
add_python_test(pr_conflict_check_self ${CMAKE_SOURCE_DIR}/tools/ci/pr_conflict_check.py --self-test)
# engine#2445 review: and the flag itself must be load-bearing -- a row that ran the tool but
# dropped the child's status would stay green while both arms above went red. Measured with a
# scratch tree whose test file exits 1 (status dropped -> 0 vs 0), and with the flag ignored.
add_python_test(self_test_flag ${CMAKE_SOURCE_DIR}/tests/self_test_flag_test.py)
add_python_test(tool_selftest_spelling ${CMAKE_SOURCE_DIR}/tests/tool_selftest_spelling_test.py)
add_python_test(parity_row_self ${CMAKE_SOURCE_DIR}/tools/parity_row.py --selftest)
# tools/hf_download.py: the streaming HF download lanes run instead of hf_hub_download (whose xet path held 4.7-6.6 GiB
# RSS for a 5 GiB GGUF and the RAM-window guard killed it, 2026-12-16). One fixed 4 MiB chunk buffer, resumable, verified.
add_python_test(hf_download_self ${CMAKE_SOURCE_DIR}/tools/hf_download.py --selftest)

add_python_test(hyperloom_benchmark_test ${CMAKE_SOURCE_DIR}/tests/hyperloom_benchmark_test.py)
set_tests_properties(hyperloom_benchmark_test PROPERTIES SKIP_RETURN_CODE 77)   # 77 when /tmp is a symlink (named reason)
# Hyperloom 1.2.0 workloads (tools/hyperloom/box_ticket.sh, inkling-loom/, custom/): Hyperloom runs on ryzen and every
# round is ONE box-hold ticket on strixhalo over ssh. The end-to-end test stubs ssh/box-hold/sudo and loom-serve, so the lever
# validation, the ticket wiring, the gauntlet and the fail-closed gate are all exercised without a device.
add_python_test(hyperloom_box_ticket_test ${CMAKE_SOURCE_DIR}/tests/hyperloom_box_ticket_test.py)
# the screen cache (tools/hyperloom/screen.sh + hl_screen_hit): one ticket screens a lever batch, rounds read it
add_python_test(hyperloom_screen_test ${CMAKE_SOURCE_DIR}/tests/hyperloom_screen_test.py)
# Both start the fake loom-serve through box_inkling.sh, which takes the first FREE port from 18400 (probe, then bind):
# run in parallel (ctest -j in CI) both rounds can probe the same port before either server binds it, and one round's
# curls then reach the OTHER test's server -- "a model that never registers" read a healthy one and the RAM guard
# watched the wrong process (main red after 2a43f279, runs 46023617984 / 46024778642). One lock, never concurrent.
foreach(_hl_t hyperloom_box_ticket_test hyperloom_screen_test)
    if(TEST ${_hl_t})
        set_tests_properties(${_hl_t} PROPERTIES RESOURCE_LOCK hyperloom_loom_port)
    endif()
endforeach()
add_python_test(hyperloom_inkling_score_self ${CMAKE_SOURCE_DIR}/tools/hyperloom/inkling-loom/hl_score.py --self-test)
# engine#L5 (LOOM-GPU-SWITCH): the Loom toolchain pin is three facts that are only true together -- the hrx-system
# commit, the hrx_loom version that commit declares, and the hrx-loom-library catalog commit the same file names.
# The self-test arms the agreement and the cannot-tell; the live check runs where a clone of the repo exists.
add_python_test(loom_pin_check_self ${CMAKE_SOURCE_DIR}/tools/ci/loom_pin_check.py --self-test)
# engine#3156: the Loom coverage map is the switch's plan (one model at a time), and a hand-written table is how the row
# that matters gets missed -- `Qwen2.5-VL-7B-Instruct` and `Qwen3-30B-A3B-Instruct-2507` match a shipped row on family
# and size and are different models. The self-test arms that trap and the cannot-tell; the live check needs the card
# tree, which is a ~GB download, so it is a lane command and not a CI row.
add_python_test(loom_coverage_check_self ${CMAKE_SOURCE_DIR}/tools/ci/loom_coverage_check.py --self-test)
add_python_test(loom_card_meta_self ${CMAKE_SOURCE_DIR}/tools/loom_card_meta.py --self-test)  # engine#3156
# engine#3196 fix 2: two arms' per-layer residual dumps compared on their own, so a bit-exactness verdict can
# say whether the BODY or the HEAD differs. Self-test only in CI: the live comparison needs two NPU runs that
# dumped `layer_<ll>.f32` (`NPU_INFER_DUMP_DIR`), and `scripts/npu-kernel-bitx.sh` calls the tool on the runs it
# already makes.
add_python_test(npu_residual_diff_self ${CMAKE_SOURCE_DIR}/tools/ci/npu_residual_diff.py --self-test)
# engine#3103: hrx2kineto.py gained a --self-test (its per-kernel ranking's FLOP attribution and its shape-log join),
# and a self-test no runner names is a self-test nobody runs -- tool_selftest_wired_check and tests_referenced both said
# so on the PR's first build, which is the same failure the loomc pair check above records.
add_python_test(hrx2kineto_self ${CMAKE_SOURCE_DIR}/tools/hyperloom/hrx2kineto.py --self-test)
# engine#1820: the other half of ci_targets_check -- a standalone shell test that nothing references cannot fail.
# `need` is every tests/*.sh, `have` is every file that mentions its basename somewhere that can run it, and
# tools/ci/unreferenced_tests.txt carries the deliberate exclusions WITH their reasons, so the list can shrink.
add_python_test(tests_referenced ${CMAKE_SOURCE_DIR}/tools/ci/tests_referenced_check.py --check --root ${CMAKE_SOURCE_DIR})
add_python_test(tests_referenced_self ${CMAKE_SOURCE_DIR}/tools/ci/tests_referenced_check.py --self-test)
# engine#4266: tests_referenced_check asks whether a shell test is RUN; none of the loss checks ask whether it still
# ASSERTS. serve_audio_model_route_test.sh reached main (8482d5ee) with its whole body deleted and printed "all arms
# ok" with fails=0 for /bin/true. A file that defines an assertion helper (its body bumps a failure counter or prints
# FAIL) and calls none of them is the shape, reported by name.
add_python_test(vacuous_test ${CMAKE_SOURCE_DIR}/tools/ci/vacuous_test_check.py --check --root ${CMAKE_SOURCE_DIR})
add_python_test(vacuous_test_self ${CMAKE_SOURCE_DIR}/tools/ci/vacuous_test_check.py --self-test)
# engine#2445: the tree must CONFIGURE, not just parse as text -- a rebase resolution left one line ending
# `…_test.py)ms)` and every text check stayed green while CI's Configure step failed in 63 s.
add_python_test(cmake_configure_check_self ${CMAKE_SOURCE_DIR}/tools/ci/cmake_configure_check.py --self-test)
# engine#1901: five tools ship a --self-test that no runner named, so the arms existed, were maintained beside the logic they
# check, and never executed. All five run device-free and fast (58-277 ms measured), so they are rows rather than allow-list
# excuses, and tools/ci/tests_referenced_check.py now counts tools/**/*.py that declare one and are named by no RUNNER
# (CMakeLists/cmake/workflows -- a citation in another tool's source is not a runner: that is the 5-vs-2 difference).
# Registered through add_python_test (engine#1864), so they run THROUGH the interpreter: my first version used the raw
# `${Python3_EXECUTABLE}` form above the find_package and the repository's own ordering guard caught it by name --
# tools/mtp_head_ref.py is the one of the five without an exec bit, and it became BAD_COMMAND under ctest.
# engine#1962: the narrowing-body enumeration, as a ratchet. The corpus is a submodule, so the check
# skips (rc 77) where third_party/llama.cpp is not checked out; the baseline file is in the engine tree,
# so the recorded set is reviewable everywhere.
add_python_test(tool_selftest_hrx_f16_narrowing ${CMAKE_SOURCE_DIR}/tools/ci/hrx_f16_narrowing.py --self-test)
add_test(NAME hrx_f16_narrowing_check COMMAND ${Python3_EXECUTABLE}
         ${CMAKE_SOURCE_DIR}/tools/ci/hrx_f16_narrowing.py --check --root ${CMAKE_SOURCE_DIR})
set_tests_properties(hrx_f16_narrowing_check PROPERTIES SKIP_RETURN_CODE 77)
add_python_test(tool_selftest_batched_repeat ${CMAKE_SOURCE_DIR}/tools/batched_repeat.py --selftest)
# engine#2805: three duplicate PRs on one issue in one night (#2778, #2795, #2779) and a human reviewer noticed each time.
# The claim is in the title/body (`Fixes #N`), so the self-test is hermetic and the live run is a lane tool: `Refs #N` and a
# bare mention are deliberately NOT claims, which is the arm below that keeps the detector from firing on every PR.
add_python_test(tool_selftest_duplicate_fixes ${CMAKE_SOURCE_DIR}/tools/ci/duplicate_fixes_check.py --self-test)
# engine#2836: the fork registers 48 ctest rows and nothing runs them, because the engine never builds the fork's tests.
# The host-runnable one that matters is `check_stale_expectations.py` (fork #419): since fork #490 it answers "does
# every kernel name hrx-ops-test expects have a registration, and is the suppression table still gone", engine#2774's
# question, in ~1 s, with no device and no fixture.
# On a pin BEFORE `ddd415f4a` (the fork commit that adds the script) it cannot run, so the row skips (77) and the
# message names the commit that turns it on, the same shape as hrx_f16_narrowing_check above; on `ddd415f4a` and
# later -- which is the pin this engine carries today -- it RUNS and passes, so the row is live, not inert. A row
# that always skipped silently would be a green tick over nothing; a row that failed for want of a file would be
# red on every PR until the bump.
add_test(NAME hrx_stale_expectations COMMAND ${Python3_EXECUTABLE}
         ${CMAKE_SOURCE_DIR}/tools/ci/stale_expectations_check.py --root ${CMAKE_SOURCE_DIR})
set_tests_properties(hrx_stale_expectations PROPERTIES SKIP_RETURN_CODE 77)
# engine#2858: a build tree carries a provenance stamp and a comparison asks the stamp first. Hermetic self-test
# (temp dirs, no build, no device): a matching stamp and a recorded lowering pass (rc 0), a moved checkout or a
# different host is rc 1 naming the field, and "cannot tell" (rc 2) is only for what the stamp cannot answer.
add_python_test(tool_selftest_bench_stamp ${CMAKE_SOURCE_DIR}/tools/ci/bench_stamp.py --self-test)
add_python_test(tool_selftest_logprob_agree ${CMAKE_SOURCE_DIR}/tools/logprob_agree.py --selftest)
add_python_test(tool_selftest_mtp_head_ref ${CMAKE_SOURCE_DIR}/tools/mtp_head_ref.py --selftest)
add_python_test(tool_selftest_spec_decode_acceptance ${CMAKE_SOURCE_DIR}/tools/spec_decode_acceptance.py --selftest)
add_python_test(tool_selftest_whisper_encoder_baseline ${CMAKE_SOURCE_DIR}/tools/whisper_encoder_baseline.py --self-test)
# engine#1780: the DFlash draft package's gate before a loader -- tile-grid sizes from the config, tile-header sanity and
# the container's scalars against config.json, on a synthetic package with eight negative controls. Stdlib only.
add_python_test(tool_selftest_dflash_draft_info ${CMAKE_SOURCE_DIR}/tools/dflash_draft_info.py --selftest)
# engine#1750: what a TDR recovery did, counted from the kernel log (failed context restarts among them). The self-test
# parses lines in the driver's own formats for three module generations. Stdlib only, no device.
add_python_test(tool_selftest_amdxdna_tdr_report ${CMAKE_SOURCE_DIR}/tools/amdxdna_tdr_report.py --self-test)
# engine#2013: the qwen35 (gated linear attention) GGUF -> Q4NX converter. Its own selftest (tile round-trips, the
# value-head permutation), and a pack + verify of a small qwen35 GGUF the test writes itself, with the three inputs it
# has to refuse. numpy only: no gguf package, no model, no device.
add_python_test(tool_selftest_qwen35_to_q4nx ${CMAKE_SOURCE_DIR}/tools/qwen35_to_q4nx.py selftest)
add_python_test(tool_selftest_qwen4_c1 ${CMAKE_SOURCE_DIR}/tools/qwen4_c1_dequant.py --self-test)
add_python_test(tool_selftest_qwen4exp_to_q4nx ${CMAKE_SOURCE_DIR}/tools/qwen4exp_to_q4nx.py selftest)
# tools/patchstack/: manifest validator, tree-proof verifier and replay for the nightly canary.
# The unittest file creates tiny temporary git repositories; no network, no device, no fork checkout.
add_python_test(patchstack_self ${CMAKE_SOURCE_DIR}/tools/patchstack/tests/test_patchstack.py)
add_python_test(qwen35_to_q4nx ${CMAKE_SOURCE_DIR}/tests/qwen35_to_q4nx_test.py)
# engine#1777: the release row's own arm, which merged unregistered -- this sweep is what found it (engine#1820).
add_test(NAME release_check_hrx_init_reason COMMAND bash ${CMAKE_SOURCE_DIR}/tests/release_check_hrx_init_reason_test.sh ${CMAKE_SOURCE_DIR}/os/mini/release-check.sh)
# engine#3959: --fetch pulls the small NPU pack, and the bench row pins --backend hrx so a swept failure cannot hide.
add_test(NAME release_check_npu_fetch COMMAND bash ${CMAKE_SOURCE_DIR}/tests/release_check_npu_fetch_test.sh ${CMAKE_SOURCE_DIR}/os/mini/release-check.sh)
# the stub records `--port <port>`, which the census reads as a route test: take the route lock like its siblings.
add_test(NAME release_check_hold_cycle COMMAND bash ${CMAKE_SOURCE_DIR}/tests/release_check_hold_cycle_test.sh ${CMAKE_SOURCE_DIR}/os/mini/release-check.sh)
# engine#3912: the lemonade-port row on the ruleset the shipped zz-onboard-ports writes (fake iptables), beside Puppy's
# base ICMP chain
add_test(NAME release_check_firewall COMMAND bash ${CMAKE_SOURCE_DIR}/tests/release_check_firewall_test.sh ${CMAKE_SOURCE_DIR}/os/mini/release-check.sh)
set_tests_properties(release_check_firewall PROPERTIES SKIP_RETURN_CODE 77)
# engine#1615: every process holding the GPU/NPU device must belong to a live gpu-hold/npu-hold ticket. Three
# orphans of that shape landed in two days (51 GiB of GTT for 14 h; an NPU server 70 min past a 6-min ticket;
# then two lanes each starting an HRX server outside the token within one half hour). The ancestry test is the
# check; the two permanent services are exempt by name. --self-test drives the decision, no device needed.
add_python_test(device_holders ${CMAKE_SOURCE_DIR}/tools/device_holders.py --self-test)
# engine#1901's rule: a tool that declares --self-test must be registered where something runs it. engine#1828's
# fconst19_prescreen has one (the alignment decision on a synthetic pair whose answer is known -- the control that caught a
# broken negative arm in its first version), and it needs no network and no packs, so it belongs in the default suite.
add_python_test(fconst19_prescreen_selftest ${CMAKE_SOURCE_DIR}/tools/fconst19_prescreen.py --self-test)
# engine#1911/#2018: a tools/*.py whose --selftest nothing runs is a comment, not a test. npu_pack_components.py
# lists the components of a partitioned 1.9 pack (root text + sibling vision in either form) and its rule is pinned by
# --selftest, which builds a synthetic layout: three components across both forms, a directory with no graph ignored,
# an empty directory refused. Pure python, no pack on disk, no device, no network. Registered with add_python_test,
# matching the migration this file has already made for device_holders: the helper satisfies engine#1864's ordering
# rule by construction, so a future reorder cannot turn this row into BAD_COMMAND.
add_python_test(npu_pack_components ${CMAKE_SOURCE_DIR}/tools/npu_pack_components.py --selftest)
# engine #1668: the bench preflight must pin the load mode, because `-lm none` is +17.5 % prefill at -1.6 % decode for +604 MiB of
# GTT. The script existed with a test that nothing ran; a test nobody runs is a comment, so the loader/flag assertions are registered
# here (the test fakes the box, so it needs no device and no ticket).
add_test(NAME bench_preflight COMMAND bash ${CMAKE_SOURCE_DIR}/tools/tests/test-bench-preflight.sh)
# engine#572: an arm's memory trace. --drop-gib exists because a floor relative to a reading taken before the arm is
# fragile -- other lanes move MemAvailable between the two -- while "fell by more than N GiB during this arm" is the
# contamination itself. Same reason the test uses --drop-gib rather than a floor.
add_test(NAME bench_arm_watch COMMAND bash ${CMAKE_SOURCE_DIR}/tools/tests/test-bench-arm-watch.sh
                                           ${CMAKE_SOURCE_DIR}/tools/bench-arm.sh)
# engine#1702: builds a per-layer MoE expert placement table from a moe_trace, and refuses a prefill-only trace because
# placement is a decode lever (5.4-6.9 % on batched prefill against dedup's 90-94 %). --self-test drives it on synthetic
# traces with a known answer; no model, no device.
# engine#1990: the padded-head row arithmetic, driven on the shape that broke it (CodeLlama-7b's I8 [16016, 6144] for a
# 32,032-row head at kpad 4,096). It is header-only (`npu/forward/include/pad_head_rows.h`) precisely so it can live HERE:
# an earlier version linked `onebit_npu_forward`, which exists only under `if(ONEBIT_NPU)`, so CI -- which configures
# without the NPU runtime -- never built or ran the arm. `add_dependencies(onebit ...)` keeps it in the build CI runs.
# engine#2689: a model that shares the NPU opens every context at one partition width and keeps decode and prefill in
# one hardware context. Host-only: the ELF partition-note reader (elf_partition.h) on crafted ELFs, and the sealed
# prefill instance table (no key may equal a decode key, since one context refuses a duplicate).
add_executable(npu_partition_test tests/npu_partition_test.cpp npu/forward/src/q4nx_pack.c npu/forward/src/q4nx_dequant.c)
target_include_directories(npu_partition_test PRIVATE npu/forward/include)
add_dependencies(onebit npu_partition_test)
add_test(NAME npu_partition COMMAND npu_partition_test)
add_executable(npu_pad_head_rows_test tests/npu_pad_head_rows_test.cpp)
target_include_directories(npu_pad_head_rows_test PRIVATE npu/forward/include)
add_dependencies(onebit npu_pad_head_rows_test)
add_test(NAME npu_pad_head_rows COMMAND npu_pad_head_rows_test)

# engine#1934: reading ONE tensor out of a safetensors shard needs `data_offsets` measured from 8 + header_len, not
# from byte 8. Getting that wrong returns a *different* tensor of the same size that still looks finite, and it cost
# two false conclusions about a pack in one night. `--self-test` drives the rule on a synthetic shard (no network):
# the same offset from the data section returns the tensor, from byte 8 it does not.
add_python_test(hf_tensor_self ${CMAKE_SOURCE_DIR}/tools/hf_tensor.py --self-test)
# docs/publishing-gate.md: the gate every model release passes before it goes to Hugging Face. The live audit needs
# HF_TOKEN and the network, so the ctest row is the offline self-test -- one arm per box (licence obligation, broken
# base_model chain, a GGUF with no recipe, a missing Loom card, a missing measured row, a sweet spot with no ladder).
add_python_test(hf_release_check_self ${CMAKE_SOURCE_DIR}/tools/hf_release_check.py --self-test)
# BACKLOG line 416: `.gitignore:19` is `*.log`, so a registry commit could register its `run` pointer without
# the log (`git add -A` skips ignored files silently) and the gate only refused it per card when the gate ran.
# This is the registry's own check: every row of registry/quality-runs.json must resolve (present, not ignored).
# Offline (no network); the firing arms are in hf_release_check --self-test.
add_python_test(quality_runs_resolve ${CMAKE_SOURCE_DIR}/tools/hf_release_check.py --check-registry)
# fleet BACKLOG 12-11: `tools/bench.py` witnessed the box at a round's two boundaries, so a CI sweep that started and
# finished inside one round left no trace — the shape engine#4109 measured (equal counters, 2.2x wall time). The
# witness now samples for the round's duration; this row holds the sampler's arms (a holder seen only mid-round is
# recorded and warns, a dying sampler is recorded and does not fail the run, render-only keeps the --strict-render
# rule) with an injected sampler, so it needs no /proc, GPU or serve.
add_python_test(bench_witness_self ${CMAKE_SOURCE_DIR}/tools/bench.py --self-test)
# tools/model_sweet_spots.py computes the per-model sweet spot (the smallest quant that clears the 95 % same-top
# bar, confirmed by both neighbours) from a measured ladder. Its arms are the refusals that keep the registry
# honest: no pick below the bar, no pick at the top of a ladder, no `unmeasured` family guessed at, and a `UD-`
# line never mixed with a bare-quant line.
add_python_test(model_sweet_spots_self ${CMAKE_SOURCE_DIR}/tools/model_sweet_spots.py --self-test)
add_python_test(model_sweet_spots_registry ${CMAKE_SOURCE_DIR}/tools/model_sweet_spots.py --check)
# tools/day0_s5.py: day-0 stage S5 as one command (model pin + Lemonade-fork catalogue entry + sweet spot from a
# measured board; routes stay gated). Offline self-test: split variants, projector size, refusals.
add_python_test(day0_s5_self ${CMAKE_SOURCE_DIR}/tools/day0_s5.py --self-test)
# engine#1946: a test that returns 77 is green, and green-because-it-did-not-run is the failure this fleet keeps paying
# for. `tools/ci/ctest_skips.py` reads a ctest log and reports every test that did not execute -- `***Skipped` (77) against
# `tools/ci/ctest_skips.txt`, and `(Not Run)` (a missing binary) as a build-list mistake that can never be baselined.
# The tool's `--self-test` is a ctest row; its useful mode (`--log`) runs in ci.yml's Test step, on that step's own log,
# since engine#2730: a workflow edit needed a `workflow`-scoped token over HTTPS OAuth, which this fleet pushes over
# `ssh://git@github.com/...` instead, so the row is no longer blocked. `--write` stays a manual developer action.
add_python_test(ctest_skips_self ${CMAKE_SOURCE_DIR}/tools/ci/ctest_skips.py --self-test)
add_python_test(fork_hrx_rows_self ${CMAKE_SOURCE_DIR}/tools/ci/fork_hrx_rows.py --self-test)
# engine#2106 / #2102: the release gate's NPU serve check asserts the fast route, a decode floor, the first token and a
# non-empty answer, because a serve on the slow per-op route still answers. --self-test drives the judging on the shape
# of each failure (the silent fallback at 1.9 tok/s, thinking left on, a degenerate reply); no device, no binary.
add_python_test(npu_serve_smoke_self ${CMAKE_SOURCE_DIR}/tools/npu_serve_smoke.py --self-test)
# engine#2826 (ORCH 2026-11-17, ctest -j 4): its self-test writes its scratch INTO THE CHECKOUT --
# `tempfile.mkdtemp(prefix="npu_serve_smoke_selftest.", dir=os.getcwd())` (tools/npu_serve_smoke.py:338) -- so under
# `-j` it both perturbs every row that asserts a stable tree (`tool_help_check_tests` read it as two tools writing into
# the tree) and can itself be disturbed by a concurrent row. RUN_SERIAL makes it run alone, which is the smallest
# change that makes it safe; the row's own root cause (writing into cwd instead of a scratch dir) is named here so a
# follow-up can give it a WORKING_DIRECTORY instead, and then this property can go.
set_tests_properties(npu_serve_smoke_self PROPERTIES RUN_SERIAL TRUE)
add_python_test(moe_placement ${CMAKE_SOURCE_DIR}/tools/moe_placement.py --self-test)
# The three ways this corpus loses a value to half precision (engine #1962/#2127/#2186): an input
# truncated without a prescale, a computed value published to f16, and an f16 accumulator updated by a
# multiply -- the last has no conversion instruction at all, which is why a truncation scan cannot see it.
add_python_test(hrx_f16_narrowing ${CMAKE_SOURCE_DIR}/tools/hrx_f16_narrowing_check.py --self-test)
# engine#1313 item 3: the "after" of "before/after routing accuracy" -- a ridge head over --dump-encoder output, with the
# table's own logits as the before arm. Self-test only, so it needs no dump and no model.
add_python_test(laya_head_finetune ${CMAKE_SOURCE_DIR}/tools/laya_head_finetune.py --self-test)
# engine#856: one HRX process's GTT split into the loader's copy and HRX's packed second copy, from its own -v log.
add_python_test(hrx_gtt_split_self ${CMAKE_SOURCE_DIR}/tools/hrx_gtt_split.py --self-test)
# engine#2143: GGML_HRX_LOG_DISPATCH stays a logging switch - read only in the two static void dispatch log functions
# of the pinned fork (skips the tree check, not its self-test, when the submodule is not checked out).
add_python_test(hrx_log_dispatch_neutral ${CMAKE_SOURCE_DIR}/tests/hrx_log_dispatch_neutral_test.py)
# engine#679: time per HRX dispatch from the backend's serial trace (the id hash and the per-kernel sums).
add_python_test(hrx_dispatch_profile_self ${CMAKE_SOURCE_DIR}/tools/hrx_dispatch_profile.py --self-test)
# CL-220GBS (owner goal 220 GB/s): bytes one decode step reads, from the GGUF, and the effective-bandwidth row.
add_python_test(hrx_decode_bw_self ${CMAKE_SOURCE_DIR}/tools/hrx_decode_bw.py --self-test)
# engine #1279: the version a package is built with (scripts/pack-version.sh) -- a release tag as
# it stands, a candidate mapped into the ISO week of its own date with a suffix that sorts below that
# release, and the ordering a candidate needs: previous release < candidate < its release. The
# ordering is the row dpkg, rpm and pacman had to agree on; no container, no build, dpkg only.
add_test(NAME pack_version COMMAND ${CMAKE_SOURCE_DIR}/tests/pack_version_test.sh)
# engine #1461/#1411: the two release rows that read a PACKED tree (scripts/pack-check.sh). Synthetic trees
# built with the C compiler: a build-machine path in an ELF, an absolute RUNPATH, a relative rpath that
# resolves outside the payload, and a runtime set shipped without the aqlprofile agent libhsa opens. Each
# arm asserts the row's message, and a clean tree is the control. No package build, no GPU, runs in CI.
add_test(NAME pack_check COMMAND ${CMAKE_SOURCE_DIR}/tests/pack_check_test.sh)
# engine#2106: the hardware gate's `npuserve` phase, end to end against the stand-in serve tools/npu_serve_smoke.py
# writes: a fast-route serve passes the gate, a slow-route one fails it while its answers are fine, a dead one fails,
# and an unconfigured or NPU-less host skips. No device, no 1bit binary, and the fleet's queues are not touched.
add_test(NAME hw_gate_npuserve COMMAND ${CMAKE_SOURCE_DIR}/tests/hw_gate_npuserve_test.sh)
# Both start a loopback serve on a port picked by binding port 0 and releasing it, so they take the lock every
# loopback-server test takes (tests/route_port_lock_test.py): two of them racing for one freed port is a flaky failure.
add_test(NAME check_ci_runners COMMAND ${CMAKE_SOURCE_DIR}/tests/check_ci_runners_test.sh)
# engine #1504: the hardware gate's build does not start below its memory floor, a memory-guard stop is not
# resumed like a thermal stop, and the stopped compile (or GPU step) is really gone. A fake root with a stub
# cmake, a stub thermal-run and a fake meminfo: no GPU, no compiler, runs in CI.
add_test(NAME hw_gate_mem COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_mem_test.sh ${CMAKE_SOURCE_DIR})
# engine#2500/#2513: a failing row's kept server log gets a name unique per failure (CI's $OUT basename is constant, so
# the first version overwrote the previous run's evidence), and a failed copy names nothing. No GPU, no ticket.
add_test(NAME hw_gate_kept_log COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_kept_log_test.sh ${CMAKE_SOURCE_DIR})

# engine#4094: the gate must not pass a run whose log shows a compute failure, whatever the tools' exit codes said
# (llama-cli exited 0 after every kernel in the graph failed to prepare, and 0 tokens were produced). --scan-log drives
# the rule on synthetic logs: no device, no model, no ticket.
add_test(NAME hw_gate_fatal_log COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_fatal_log_test.sh ${CMAKE_SOURCE_DIR})
add_test(NAME hw_gate_phase_rows COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_phase_rows_test.sh ${CMAKE_SOURCE_DIR})
# engine#4185: a row must not record a number for a run that went 100x slow INSIDE it. The comparison is the same prompt
# twice (measured: 1.1-2.6 % spread on a quiet box, so 2x is ~30x the honest noise). --scan-repeat drives the predicate
# on synthetic server logs: no device, no ticket.
add_test(NAME hw_gate_drift COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_drift_test.sh ${CMAKE_SOURCE_DIR})
# BACKLOG 12-14: a re-run gate keeps the PR's old merge ref, so main's later gate fixes are absent - the startup note
# now prints the base sha (HEAD^1 of the PR merge) and warns when scripts/hw-gate.sh is not the base's copy.
# --base-line drives it on a throwaway git repo: no device, no ticket, no network.
add_test(NAME hw_gate_base COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_base_test.sh)
# engine#3030: an NPU-only phase set must not claim the GPU token. The gate claims ~/GPU-TOKEN for the whole run, which is
# right when a GPU phase is named and wrong when only `npu`/`npuserve` are: measured 2026-11-20, `--phases npuserve` waited
# 858 s behind GPU work and then held the GPU for an NPU-only test. A stub gpu-hold on PATH counts the calls, so this row
# needs no token, no device and no build.
add_test(NAME hw_gate_npu_phases COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_npu_phases_test.sh)
# scripts/fetch-private.sh over a read-only deploy-key ssh alias (Host github-<repo>, orchestrator 2026-11-27), https with
# gh credentials otherwise, and https when the ssh fetch is refused. A local bare repo, a stub ssh, url.insteadOf: no network.
add_test(NAME fetch_private_ssh COMMAND bash ${CMAKE_SOURCE_DIR}/tests/fetch_private_ssh_test.sh)
# the 1bit OS appliance: GPU steps and NPU phases queue with box-hold (one ticket each, lock fds closed in the step), the
# repo gpu-hold wrapper is skipped, and a gate already inside a box-hold ticket does not re-queue. Stubs only, no device.
add_test(NAME hw_gate_box_hold COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_box_hold_test.sh)
# hw-gate.yml's prepare step points the gate at the appliance's read-only inputs (/data/ci/hw-gate): HW_GATE_MODELS, and
# $STORE/kld linked to the KLD bases only when it is empty or a link. The snippet extracted from the workflow; no device.
add_test(NAME hw_gate_inputs COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_inputs_test.sh)
# BACKLOG 12-14 (gufo): a hw_gate dispatch without -f ref= tested main, not the PR (workflow_dispatch.ref had
# default: main), and the persistent build-tree key omitted the pinned gitlinks so a cached tree was reused
# across a pin bump (build PASS 5 s with nothing recompiled). Lint + driven key arms against a temp git repo.
add_test(NAME hw_gate_build_pin_key COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_build_pin_key_test.sh)
# hw-gate keeps ONE box-hold ticket across consecutive GPU steps while they fit in 45 min (run 46014683686 lost the GPU to a
# lane between two steps). The held-ticket helpers, extracted from the script, against the real appliance box-hold. No device.
add_test(NAME hw_gate_held_ticket COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_held_ticket_test.sh)
# hrx-build's device rows (fork_ctest_known_fail) take a box-hold gpu ticket on the appliance (the runner can open /dev/kfd
# since 2026-11-26). The step's snippet is extracted from the workflow and run with stub box-hold and ctest. No device.
add_test(NAME hrx_build_box_hold COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hrx_build_box_hold_test.sh)
# scripts/gpu-step-reap: a device step leaves nothing behind (an orphaned or TERM-ignoring grandchild is reaped; the
# exit code and the 124 timeout pass through; another job of the same user is untouched). No device.
add_test(NAME gpu_step_reap COMMAND sh ${CMAKE_SOURCE_DIR}/tests/gpu_step_reap_test.sh)
# engine#3079: the NPU link gate configured third_party/llama.cpp -- a tree that defines no npu_rt_shim_test -- so it
# could never pass and said "the runtime does not link" about a configure that never read the engine. Text-level arms
# pin the tree, the two targets, and the order that makes "did not run" distinct from "does not link".
add_test(NAME hw_gate_npu_link_src COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_npu_link_src_test.sh)
# engine#2542: the accel sampler's self-test -- the correlation and rotation arms must be green before anyone
# starts a long capture, because a silent correlator loses exactly the event it exists to catch.
add_test(NAME accel_sampler COMMAND bash ${CMAKE_SOURCE_DIR}/tools/diag/accel_sampler.sh selftest)
# engine#2778: the arm for the rename that #2784 merged. `summary()` was rewritten in place every ~15 min (96 windows/day),
# so a reader -- accel_attribution.py, or a lane grepping at the moment of a fault -- could see a partial file whose header
# is already valid: a zero that reads as "nothing was held". Hermetic: the real summary() driven in a subshell against
# synthetic samples, with a racing reader; no device, no sampler, no ticket.
add_test(NAME accel_sampler_summary COMMAND bash ${CMAKE_SOURCE_DIR}/tests/accel_sampler_summary_test.sh ${CMAKE_SOURCE_DIR})
# engine#2523's rule reached main without its runtime arm: the source-reading hw_gate_test.py asserts the SKIP rows'
# text and their `infra=1`, and hw_gate_phase_rows asserts phase parsing, but nothing ran the gate end to end with a
# backend that reports "no test case ran". That is the case the fix was for -- zero cases must read INCOMPLETE and exit
# 2, never PASS. Fakes only (three stub binaries on PATH); no GPU, no device, no ticket.
add_test(NAME hw_gate_zero_cases COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_zero_cases_test.sh ${CMAKE_SOURCE_DIR})
# engine#3626: any GPU page fault in the kernel log during the run fails the gate (kernel-gpu-faults row); the log is
# read from dmesg / sudo -n dmesg / journalctl -k (journalctl alone was blind on the appliance). Stub kernel log, no GPU.
add_test(NAME hw_gate_gpu_faults COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_gpu_faults_test.sh ${CMAKE_SOURCE_DIR})
# engine #1504: the release preflight blocks on a runner unit that is down and only warns on a short restart policy.
# The gate's "is the coder busy?" probe: `0` idle, `N` busy, `-1` cannot tell. The parser answered `0` on any
# exception while `curl -s` exits 0 on a 404, so a wrong URL, a refused connection and an idle coder were one answer.
add_test(NAME hw_gate_coder_idle COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_coder_idle_test.sh ${CMAKE_SOURCE_DIR})
# engine#4452: the gate names a foreign device/coder user at step start (foreign_device_users in scripts/hw-gate.sh).
# A new test file with no row is an arm nobody runs, which is what tests_referenced_check exists to catch; this is its
# row, next to the coder-idle one it complements.
add_test(NAME hw_gate_foreign_users COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_foreign_users_test.sh ${CMAKE_SOURCE_DIR})
add_test(NAME hw_gate_foreign_hrx COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_foreign_hrx_test.sh ${CMAKE_SOURCE_DIR})
# engine#4452: the thermal wait must be paid BEFORE the ticket, not out of the step's own budget (run 49161498015
# logged 3018 s waiting and then killed `ops` at 3084 s with rc=124). Own row: a new test with no add_test is an arm
# nobody runs.
add_test(NAME hw_gate_cool_before_ticket COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_cool_before_ticket_test.sh ${CMAKE_SOURCE_DIR})
# engine#4452 attempt 5: the gate records the top CPU consumers before a GPU step, so a 3094 s ops kill names
# its own neighbourhood (no atop/sar/accounting on the box).
add_test(NAME hw_gate_cpu_hogs COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_cpu_hogs_test.sh ${CMAKE_SOURCE_DIR})
# engine#4452: the HRX kernel publication is paid with one warm prefill before kat's 600 s requests (the 27B
# row's rc=124 was a cold publication inside the request: 3291 tokens 120.8 s cold vs 5.8 s warm).
add_test(NAME hw_gate_warm COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_warm_test.sh ${CMAKE_SOURCE_DIR})
# engine#4452: the known fresh-vs-repeat allowance is scoped to the measured pair and its named row is KNOWN
# with the mismatch and FAIL when it is gone (cl-review on #4506).
add_test(NAME hw_gate_known_nondet COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_known_nondet_test.sh ${CMAKE_SOURCE_DIR})
# engine#3883 P5 (Metal): the CPU-side contract of scripts/metal-smoke.sh -- the arms a rented Mac needs,
# the non-Darwin refusal by name, and metal-compile.yml staying disabled with its reason in the header.
add_test(NAME metal_smoke COMMAND bash ${CMAKE_SOURCE_DIR}/tests/metal_smoke_test.sh ${CMAKE_SOURCE_DIR})
# engine#3883 P4 (CUDA): the CPU-side contract of scripts/cuda-smoke.sh -- the arms a rented NVIDIA box needs,
# the no-NVIDIA-device refusal by name, arm 5b's plan-device check (#4601), the Q6_K gate, and cuda-compile.yml's
# CPU-runner module build with the pinned arch and its clean no-device load line.
add_test(NAME cuda_smoke COMMAND bash ${CMAKE_SOURCE_DIR}/tests/cuda_smoke_test.sh ${CMAKE_SOURCE_DIR})
# engine#4452-sibling: the generic third-party parity row (owner principle 12-15 10:50 AST) — THEIR engine vs OURS
# on one file, 3 alternating warm rounds, prefill+decode spread, same-top-1 + KLD vs a named reference, peak
# GTT/RAM, one TSV/markdown row. CPU dry run with fake engines (no device, no ticket).
add_test(NAME parity_row COMMAND bash ${CMAKE_SOURCE_DIR}/tests/parity_row_test.sh ${CMAKE_SOURCE_DIR})
# engine#4452 (12-15 10:25 AST): one hrx-keepalive for EVERY device step, ops included (test-backend-ops is no
# server, so the console TUI's 120 s probe would stall its publication -- attempt 8 ops group 1, 2640 s).
add_test(NAME hw_gate_step_keepalive COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_step_keepalive_test.sh ${CMAKE_SOURCE_DIR})
# engine#4452: the gate's ticket covers both devices (a CPU-serving lane shares host threads with it), and the gate
# reaps its own leftovers on the way out (a serve in D state / a cancelled job left 1bit+llama-server behind).
add_test(NAME hw_gate_both_reap COMMAND bash ${CMAKE_SOURCE_DIR}/tests/hw_gate_both_reap_test.sh ${CMAKE_SOURCE_DIR})



# The real scripts/ci-runner-health.sh and weekly.sh's preflight_runner_units() against a stub systemctl; no systemd.
add_python_test(release_review -IB ${CMAKE_SOURCE_DIR}/tests/release_review_test.py)
add_test(NAME weekly_release_channel COMMAND bash ${CMAKE_SOURCE_DIR}/tests/weekly_release_channel_test.sh)
add_test(NAME weekly_runner_preflight COMMAND ${CMAKE_SOURCE_DIR}/tests/weekly_runner_preflight_test.sh)
# engine#3287: three package_checks rows (NPU set count, AIE kernels vs the host-ELF rule, private names as whole words)
# on miniature tarballs; git + python3, no compiler, device or network
add_test(NAME weekly_package_checks COMMAND ${CMAKE_SOURCE_DIR}/tests/weekly_package_checks_test.sh)
set_tests_properties(weekly_package_checks PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME empty_selector COMMAND ${CMAKE_SOURCE_DIR}/tests/empty_selector_test.sh)
add_test(NAME ci_runner_health_selftest COMMAND bash ${CMAKE_SOURCE_DIR}/scripts/ci-runner-health.sh --self-test)
# engine #1750: the carried amdxdna series applies in order to the pinned driver, and the context-restart code it
# produces fails a context's jobs (and logs it) when the restart fails, instead of leaving them parked or running
# them at close on a half-built firmware context. The driver's own functions in a user-space harness: no NPU, no
# kernel headers. Skips (77) where the driver source is not checked out (third_party/xdna-driver or ONEBIT_XDNA_SRC).
add_test(NAME amdxdna_restart COMMAND bash ${CMAKE_SOURCE_DIR}/tests/amdxdna_restart_test.sh ${CMAKE_SOURCE_DIR})
set_tests_properties(amdxdna_restart PROPERTIES SKIP_RETURN_CODE 77)
# engine #713: the pinned HRX toolchain (config/hrx-toolchain.config, scripts/fetch-rocm-sdk.sh) -- the
# pin file's refusals, the completeness check against a fabricated tree, and that cmake and
# weekly.sh both use the pin instead of the box's /opt/rocm-therock. No network, no SDK, no GPU.
add_test(NAME hrx_toolchain_pin COMMAND ${CMAKE_SOURCE_DIR}/tests/hrx_toolchain_pin.sh)
add_test(NAME pm_route COMMAND ${CMAKE_SOURCE_DIR}/tests/pm_route.sh $<TARGET_FILE:onebit>)
add_test(NAME bench_selftest COMMAND ${CMAKE_SOURCE_DIR}/tests/bench_selftest.sh $<TARGET_FILE:onebit>)
# engine#3849 serve-through fallback: an unaccepted architecture goes to Lemonade's llamacpp (vulkan) backend, labelled;
# --native-only refuses; a native GGUF is unchanged. tests/fake_backend.py in a fabricated lemond cache, no GPU.
add_test(NAME serve_through COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_through.sh $<TARGET_FILE:onebit>)
add_test(NAME prism_route COMMAND ${CMAKE_SOURCE_DIR}/tests/prism_route.sh $<TARGET_FILE:onebit>)
add_test(NAME laya_gguf_route COMMAND ${CMAKE_SOURCE_DIR}/tests/laya_gguf_route.sh $<TARGET_FILE:onebit>)
# The routing table that ships and the collection.router policy it desugars into (docs/laya-first.md §4).
add_test(NAME laya_first COMMAND ${CMAKE_SOURCE_DIR}/tests/laya_first.sh $<TARGET_FILE:onebit>)
add_test(NAME mem_admit_route COMMAND ${CMAKE_SOURCE_DIR}/tests/mem_admit_route.sh $<TARGET_FILE:onebit>)
# engine#315: what --hrx-cwsr-placement puts in an HRX backend's environment (app/hrx_cwsr.h); fake backend, no GPU.
add_test(NAME hrx_cwsr_route COMMAND ${CMAKE_SOURCE_DIR}/tests/hrx_cwsr_route.sh $<TARGET_FILE:onebit>)
# engine#713 criterion 4 end to end without a GPU: a fake runtime file and a fake backend, the line
# serve prints and the IREE_HAL_AMDGPU_LIBHSA_PATH it hands over, sha256 included.
add_test(NAME hrx_runtime_route COMMAND ${CMAKE_SOURCE_DIR}/tests/hrx_runtime_route.sh $<TARGET_FILE:onebit>)
# --device hybrid (docs/hybrid.md): the handoff with a fake backend and a fake provider; and, with a model,
# end to end on the CPU llama-server (ONEBIT_SERVE_TEST_LLAMA_SERVER, else the build's own; skips without one)
add_test(NAME hybrid_route COMMAND ${CMAKE_SOURCE_DIR}/tests/hybrid_route.sh $<TARGET_FILE:onebit>)
# target 1's shared route (ONEBIT_KV_SHARE=1): the fake backend speaks ?action=share/adopt and the fake
# provider fails unless it was handed one readable fd per region -- so the socket, the inherited fds, the
# share_id and the fallback are all pinned with no model, no GPU and no dma-buf. Needs no exporter, so CI can
# run it (the GPU gate in ~/wt/zc-probes cannot).
add_test(NAME hybrid_kvshare_route COMMAND ${CMAKE_SOURCE_DIR}/tests/hybrid_kvshare_route.sh $<TARGET_FILE:onebit>)
set(ONEBIT_SERVE_TEST_LLAMA_SERVER "" CACHE FILEPATH "llama-server for hybrid_e2e (default: the build's own)")
set(ONEBIT_KVSHARE_PREFILL "" CACHE FILEPATH "reference provider for hybrid_kvshare_e2e (the fork's llama-kvshare-prefill; empty skips)")
if(ONEBIT_SERVE_TEST_GGUF)
    add_test(NAME hybrid_e2e
             COMMAND ${CMAKE_SOURCE_DIR}/tests/hybrid_e2e.sh $<TARGET_FILE:onebit> ${ONEBIT_SERVE_TEST_GGUF} ${ONEBIT_SERVE_TEST_LLAMA_SERVER})
    set_tests_properties(hybrid_e2e PROPERTIES SKIP_RETURN_CODE 77)
endif()
# engine#3848 phase 1: one process, not two. With the GGUF backend served in-process, `1bit serve` must run no
# llama-server child.
#
# The row is RED until that lands -- it is the failing-first half of the phase -- so it is registered behind its
# own opt-in and is NOT part of any CI ctest set: a knowingly-failing row in a shared test set costs every other
# lane a red build and teaches nobody anything. Turn this on to run it by hand while the phase is in flight:
#   cmake ... -DONEBIT_SERVE_TEST_GGUF=<model.gguf> -DONEBIT_SERVE_TEST_INPROCESS=ON
option(ONEBIT_SERVE_TEST_INPROCESS "register the in-process proof row (red until engine#3848 phase 1 lands)" OFF)
if(ONEBIT_SERVE_TEST_GGUF AND ONEBIT_SERVE_TEST_INPROCESS)
    add_test(NAME serve_one_process
             COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_one_process_test.sh $<TARGET_FILE:onebit> ${ONEBIT_SERVE_TEST_GGUF} ${ONEBIT_SERVE_TEST_LLAMA_SERVER})
    set_tests_properties(serve_one_process PROPERTIES SKIP_RETURN_CODE 77)
endif()
# engine#3969: `serve --lora` applies a llama.cpp LoRA adapter GGUF (e.g. one Unsloth Studio saved) to its base,
# and refuses an adapter whose tensors are not in that base by name. Needs a base GGUF *and* an adapter for it, so
# it is registered with the model option and skips (77) when ONEBIT_SERVE_TEST_LORA is unset:
#   cmake ... -DONEBIT_SERVE_TEST_GGUF=<base.gguf> -DONEBIT_SERVE_TEST_LORA=<adapter.gguf>
if(ONEBIT_SERVE_TEST_GGUF)
    add_test(NAME serve_lora
             COMMAND bash ${CMAKE_SOURCE_DIR}/tests/serve_lora_test.sh $<TARGET_FILE:onebit> ${ONEBIT_SERVE_TEST_GGUF} ${ONEBIT_SERVE_TEST_LORA} ${ONEBIT_SERVE_TEST_LLAMA_SERVER})
    # It starts a loopback server, so it holds the route-port lock like every other route row (#4255's census
    # names it: "census the same rows everywhere, and lock serve_lora" -- the lock half never landed, and it is
    # invisible in CI because this row is registered only when the model option is set).
    set_tests_properties(serve_lora PROPERTIES SKIP_RETURN_CODE 77)
endif()
# The NPU route's <think> split into reasoning_content (app/think_split.h); header only, runs in CI.
add_executable(think_split_test tests/think_split_test.cpp)
target_include_directories(think_split_test PRIVATE app)
add_test(NAME think_split COMMAND think_split_test)
# engine#2135: what enable_thinking can mean for a pack, read off its own chat template (app/think_template.h).
add_executable(think_template_test tests/think_template_test.cpp)
target_include_directories(think_template_test PRIVATE app)
add_test(NAME think_template COMMAND think_template_test)
# The reasoning-budget request field and the 400 a route without the sampler gives (app/reasoning_budget_field.h):
# a budget field must never be accepted and silently ignored.
add_executable(reasoning_budget_field_test tests/reasoning_budget_field_test.cpp)
target_include_directories(reasoning_budget_field_test PRIVATE app)
target_link_libraries(reasoning_budget_field_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME reasoning_budget_field COMMAND reasoning_budget_field_test)
add_dependencies(onebit reasoning_budget_field_test)

add_executable(repetition_penalty_field_test tests/repetition_penalty_field_test.cpp)
target_include_directories(repetition_penalty_field_test PRIVATE app)
target_link_libraries(repetition_penalty_field_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME repetition_penalty_field COMMAND repetition_penalty_field_test)
add_dependencies(onebit repetition_penalty_field_test)
# The token-level reasoning-budget state machine for the NPU routes (app/reasoning_budget.h), mirroring the
# vendored llama.cpp sampler's common/reasoning-budget.cpp decisions: forced closing-think-tag tokens.
add_executable(reasoning_budget_test tests/reasoning_budget_test.cpp)
target_include_directories(reasoning_budget_test PRIVATE app)
add_test(NAME reasoning_budget COMMAND reasoning_budget_test)
add_dependencies(onebit reasoning_budget_test)
# ci.yml's build list is not ours to edit without `workflow` scope, so the test reaches CI as a build dependency of a
# target it already builds (tools/ci/ci_targets_check.py follows this edge).
add_dependencies(onebit think_template_test)
# Host / Origin checks every engine HTTP server applies (app/http_guard.h); header only, runs in CI.
# engine#1779 (F10 fault 2): the degenerate-repetition predicate at the context limit. Header only, no device.
add_executable(serve_degenerate_test tests/serve_degenerate_test.cpp)
target_include_directories(serve_degenerate_test PRIVATE app)
add_test(NAME serve_degenerate COMMAND serve_degenerate_test)

# engine#2897: the token budget's three cases (-1 is the room, 0 is zero, positive is capped), device-free. Built with
# `onebit` for the same reason as the target above: a target of its own would need a line in ci.yml, which a lane
# cannot push.
add_executable(npu_token_limit_test tests/npu_token_limit_test.cpp)
target_include_directories(npu_token_limit_test PRIVATE npu)
add_test(NAME npu_token_limit COMMAND npu_token_limit_test)
add_dependencies(onebit npu_token_limit_test)
# Built with `onebit`, which CI's --target list already names: a test target of its own would need a line in
# .github/workflows/ci.yml, and a PR that edits a workflow cannot be merged by a token without the `workflow` scope.
add_dependencies(onebit serve_degenerate_test)

add_executable(http_guard_test tests/http_guard_test.cpp)
target_include_directories(http_guard_test PRIVATE app)
# engine#2482: the test starts a real httplib server on loopback, the entry point the 413 came through.
target_link_libraries(http_guard_test PRIVATE httplib::httplib Threads::Threads)
add_test(NAME http_guard COMMAND http_guard_test)

# engine#2482 follow-up: this test now drives a loopback httplib::Server, so it takes the route_ports lock
# like every other test that binds a port (tests/route_port_lock_test.py: "a new route test that forgets
# the lock fails here by name, instead of flaking a later PR"). That check reads tests/*.sh only, so a
# C++ route test is invisible to it -- this property is the lock it would have required had it seen it.
# The "the device is gone" classifiers of app/serve_watchdog.h: a backend's device-lost stderr line, and the
# NPU runtime's failed-runlist message that makes `1bit unified` answer the request and exit non-zero. Header
# only, no device, no model.
add_executable(serve_watchdog_test tests/serve_watchdog_test.cpp)
target_include_directories(serve_watchdog_test PRIVATE app)
add_test(NAME serve_watchdog COMMAND serve_watchdog_test)
# The NPU route's sampling controls and GBNF output constraint (app/npu_sampling.h,
# app/npu_grammar.h, docs/npu.md "Sampling and structured output"); header only, no device.
# engine#1781: the comparator behind NPU_BATCH_CHECK -- pure arithmetic over two float arrays, so it runs with no model,
# no device and no runtime. It is a header, so the test includes it directly and needs no link libraries.
# engine#1786: an unquantised BF16 matrix in either of FastFlowLM's two orientations (npu/forward/include/bf16_matrix.h).
add_executable(bf16_matrix_test tests/bf16_matrix_test.cpp)
target_include_directories(bf16_matrix_test PRIVATE npu/forward/include)
add_test(NAME bf16_matrix COMMAND bf16_matrix_test)
add_dependencies(onebit bf16_matrix_test)   # ci.yml builds onebit: this is how the arm reaches CI's ctest
# engine#1783: the NPU_PROFILE accumulator keeps a weight-cache fill out of `pack` (npu/target/xdna/prof_acc.h). The
# target that uses it needs the private runtime, so this header-only arm is what CI compiles of the rule.
add_executable(prof_acc_test tests/prof_acc_test.cpp)
target_include_directories(prof_acc_test PRIVATE npu/target/xdna)
add_test(NAME prof_acc COMMAND prof_acc_test)
add_dependencies(onebit prof_acc_test)
# engine#1783: a launch larger than the context it is routed to is refused, not run into its buffers
# (npu/target/xdna/launch_fit.h). Header-only for the same reason as prof_acc_test.
add_executable(launch_fit_test tests/launch_fit_test.cpp)
target_include_directories(launch_fit_test PRIVATE npu/target/xdna)
add_test(NAME launch_fit COMMAND launch_fit_test)
add_dependencies(onebit launch_fit_test)
add_executable(npu_sampling_test tests/npu_sampling_test.cpp)
# The shape rule for a 1.8 external-data initializer (npu/pack_initializer_shape.h, engine#1503's graph-initializer
# reader). Those packs zero every `dims`, so a byte length has to become a shape -- and a shape inferred wrongly imports
# cleanly and serves garbage, so the refusals are the arms worth pinning. Header-only, no parser, no pack, no device.
add_executable(pack_initializer_shape_test tests/pack_initializer_shape_test.cpp)
target_include_directories(pack_initializer_shape_test PRIVATE npu)
add_test(NAME pack_initializer_shape COMMAND pack_initializer_shape_test)
add_dependencies(onebit pack_initializer_shape_test)
target_include_directories(npu_sampling_test PRIVATE app)
target_link_libraries(npu_sampling_test PRIVATE nlohmann_json::nlohmann_json)
# The speculative round's bookkeeping (app/spec_decode.h, engine#1781): a drafter's proposals against the verifier's
# per-row logits, with the acceptance rule from npu/mtp/spec_accept.h (#1958, merged). Header-only and pure -- the
# uniforms come from the caller, so every arm is a hand-computed value and there is no model, device or RNG here.
# `add_dependencies(onebit ...)` because a target ci.yml never builds is the failure that check exists to catch.
add_executable(spec_decode_test tests/spec_decode_test.cpp)
# ${CMAKE_SOURCE_DIR} as well as app/, because app/spec_decode.h includes "npu/mtp/spec_accept.h" by its repo-relative
# path -- which is how every other consumer of that header spells it. Without the root on this target's path the build
# fails with "npu/mtp/spec_accept.h: No such file or directory", measured on CI run 42935896650 (the risk the PR body
# named, so it cost one run rather than a review).
target_include_directories(spec_decode_test PRIVATE app ${CMAKE_SOURCE_DIR})
add_test(NAME spec_decode COMMAND spec_decode_test)
add_dependencies(onebit spec_decode_test)
# The reader for a tools/moe_placement.py table (app/moe_placement.h, engine#1702): a consumer that splits experts across
# devices adopts a table only if it was written for this model -- schema, group count, every routed layer, every expert
# id exactly once -- and only on the held-out share, never the in-sample one. Header only, no device, no model.
add_executable(moe_placement_test tests/moe_placement_test.cpp)
target_include_directories(moe_placement_test PRIVATE app)
target_link_libraries(moe_placement_test PRIVATE nlohmann_json::nlohmann_json)
# engine#1702: the second arm reads the writer's real output for the Flash-Next decode trace, so the fixture the issue
# quotes (48 layers / 512 experts / 2 groups, held-out share 0.1892 over 5280 steps) is checked by the reader, not by prose.
add_test(NAME moe_placement_reader COMMAND moe_placement_test)
add_test(NAME moe_placement_reader_fixture COMMAND moe_placement_test
         ${CMAKE_SOURCE_DIR}/tests/fixtures/moe_placement/flash-next-decode.placement.json)
add_dependencies(onebit moe_placement_test)
# The NPU route's bounded load retry (app/npu_load_retry.h, engine #1010, docs/npu.md "When a load follows an evict"):
# a load started right after an evict can hit the previous backend's hardware context still being torn down, which used
# to be fatal on the first attempt. Header only, no device, no model.
add_executable(npu_load_retry_test tests/npu_load_retry_test.cpp)
target_include_directories(npu_load_retry_test PRIVATE app)
add_test(NAME npu_load_retry COMMAND npu_load_retry_test)

# The optional-op fallback seam (npu/model/op_dispatch.h, engine#803 A3): every op but `gemv` is optional, and the
# model runs its own implementation when the target does not take it -- including when the target claims it and
# fails. Header only, stub targets, no device and no runtime library, so it runs in CI.
add_executable(npu_op_dispatch_test tests/npu_op_dispatch_test.cpp)
target_include_directories(npu_op_dispatch_test PRIVATE npu)
add_test(NAME npu_op_dispatch COMMAND npu_op_dispatch_test)
# ci.yml builds a named list of targets, so a test target that is not in it reports "Not Run" (#635); this lane's
# token cannot edit the workflow. Hooking onto one that IS in the list gets it built there too.
add_dependencies(npu_sampling_test npu_op_dispatch_test)

add_test(NAME npu_sampling COMMAND npu_sampling_test)
# Same reason as the other device-free tests: ci.yml builds a named list of targets, so a test whose target is
# not built reports "Not Run" (#635). This lane's token cannot edit the workflow.
add_dependencies(npu_sampling_test serve_watchdog_test)
add_dependencies(npu_sampling_test npu_load_retry_test)
# The MTP draft loop (npu/mtp/draft.h): draft k tokens, verify them as one batch, keep the longest prefix
# the base model agrees with, roll its state back.  Policy only -- a toy base model and toy draft heads stand
# in for the forward and the MTP head, so the invariants (identical text whatever the head proposes, exact
# rollback, k clamped to the batch width) are checked on every build without a device.
add_executable(mtp_draft_test tests/mtp_draft_test.cpp npu/mtp/mtp_head.cpp)
target_include_directories(mtp_draft_test PRIVATE npu)
if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(mtp_draft_test PRIVATE OpenMP::OpenMP_CXX)
endif()
add_test(NAME mtp_draft COMMAND mtp_draft_test)
# engine#1781 gate 2: mtp::run_from() under a sampler (RowSampler) -- the reply distribution of both round shapes
# against the exact product of a toy chain's conditionals, plain sampling as the control, and forward-serve's own
# sampler (app/npu_spec_sampler.h) with temperature, top_k and top_p.
add_executable(mtp_sampled_test tests/mtp_sampled_test.cpp)
target_include_directories(mtp_sampled_test PRIVATE npu app)
target_link_libraries(mtp_sampled_test PRIVATE nlohmann_json::nlohmann_json)
add_dependencies(onebit mtp_sampled_test)
add_test(NAME mtp_sampled COMMAND mtp_sampled_test)
# engine#1781: the prompt-lookup drafter (npu/mtp/prompt_lookup.h), by hand and through mtp::run() on a toy base.
add_executable(prompt_lookup_test tests/prompt_lookup_test.cpp)
target_include_directories(prompt_lookup_test PRIVATE npu)
add_dependencies(onebit prompt_lookup_test)
add_test(NAME prompt_lookup COMMAND prompt_lookup_test)
# engine#1781 gate 2: the distribution-following acceptance rule (accept with min(1, p/q), resample the residual at the
# first rejection), with the temperature-0 identity and a deliberately wrong drafter whose output must still follow p.
# Header-only and device-free; pulled into CI through npu_sampling_test for the same reason as mtp_draft_test below.
add_executable(spec_accept_test tests/spec_accept_test.cpp)
target_include_directories(spec_accept_test PRIVATE npu)
add_test(NAME spec_accept COMMAND spec_accept_test)
add_dependencies(npu_sampling_test spec_accept_test)
# ci.yml's build step lists every ctest target explicitly, and this branch cannot edit that file (the push
# token has no `workflow` scope), so the binary is pulled in as a dependency of a listed test target. When a
# workflow-scoped push is available, add `mtp_draft_test` to ci.yml's build list and delete this line.
add_dependencies(npu_sampling_test mtp_draft_test)
# Who may have the NPU (app/npu_device_lock.h, engine#612, docs/npu.md "Two streams on one
# NPU"): the exclusive default and the shared --npu-streams >= 2 opt-in, on a lock file in a
# temp dir; header only, no device, runs in CI. Since engine#1241 the same test forks a live
# holder and proves the wait names it after ~2 s and ONEBIT_NPU_LOCK_WAIT_MAX fails fast with it.
add_executable(npu_device_lock_test tests/npu_device_lock_test.cpp)
target_include_directories(npu_device_lock_test PRIVATE app)
add_test(NAME npu_device_lock COMMAND npu_device_lock_test)
# The snapshot's two kinds of plane (npu/forward/include/q4nx_state_planes.h): the KV cut to the positions being
# snapshotted, and the GDN conv window and recurrent state carried whole, since those are one fixed block per layer
# that every position updates rather than appends to. Header only, no device, runs in CI. Regression it pins: the
# whole planes used to be cut with the per-position count, so restore_state refused every snapshot the prefix cache
# offered (`slot has no usable state`) and every shared-prefix request re-prefilled the prompt from 0.
add_executable(q4nx_state_planes_test tests/q4nx_state_planes_test.cpp)
target_include_directories(q4nx_state_planes_test PRIVATE npu/forward/include app)
add_test(NAME q4nx_state_planes COMMAND q4nx_state_planes_test)
# ci.yml's build step lists every ctest target explicitly and this branch cannot edit that file (the push token has
# no `workflow` scope), so as with mtp_draft_test the binary is pulled in as a dependency of a listed target.
add_dependencies(npu_sampling_test q4nx_state_planes_test)
# The lazy GDN rollback ring (npu/forward/include/q4nx_gdn_ring.h, RFC engine#4056 / docs/rfc/4042-lazy-gdn-rollback-ring.md):
# 24 slots of (slot, rows, first_row) holding the rows q, k, v, g, b the recurrence consumed, replayed instead of
# storing a 63.09 MiB state plane per draft round. Header only, no device, runs in CI. What it pins down is that a
# replay is BIT-identical to the eager path, not merely close: 200 random verify cycles compared with memcmp, plus
# the RFC's own arithmetic (which disagrees with itself by 16x about rows per slot -- see the test's block 1).
add_executable(q4nx_gdn_ring_test tests/q4nx_gdn_ring_test.cpp)
target_include_directories(q4nx_gdn_ring_test PRIVATE npu/forward/include)
add_test(NAME q4nx_gdn_ring COMMAND q4nx_gdn_ring_test)
# engine#3847 / P2: the reasoning split a thinking model's output gets, as a pure function -- the child path's
# llama-server answers message.content="" + reasoning_content, and one binary must not change what a client sees
# (owner 12-13 15:00). Header only, no model, no device.
add_executable(llama_reasoning_test tests/llama_reasoning_test.cpp)
target_include_directories(llama_reasoning_test PRIVATE app)
# llama_reasoning.h now carries the template-family split (npu_answer_parser.h), which includes nlohmann/json.hpp.
target_link_libraries(llama_reasoning_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME llama_reasoning COMMAND llama_reasoning_test)
# engine#3847 / P2 (owner 12-13 16:00): the GGUF route serves from this process by default, with the llama-server child
# behind --llama-child for one release. Needs a real GGUF (the in-process loader checks metadata a header-only fixture
# lacks), so it skips (77) without one; ONEBIT_INPROC_TEST_GGUF names it in CI.
if(ONEBIT_LLAMA_INPROC)
    add_test(NAME inproc_default COMMAND bash ${CMAKE_SOURCE_DIR}/tests/inproc_default_test.sh $<TARGET_FILE:onebit>)
    set_tests_properties(inproc_default PROPERTIES SKIP_RETURN_CODE 77)
    # engine#4611 follow-up: an in-process route asked for --device hrx with no HRX device in this process must fall
    # back to the child (which has HRX) with the reason printed, never run the model on the CPU as "on hrx".
    add_test(NAME inproc_hrx_guard COMMAND bash ${CMAKE_SOURCE_DIR}/tests/inproc_hrx_guard_test.sh $<TARGET_FILE:onebit>)
    set_tests_properties(inproc_hrx_guard PROPERTIES SKIP_RETURN_CODE 77)
endif()
add_dependencies(npu_sampling_test llama_reasoning_test)
# P2: a DL build has no embedded backends, so "the modules are beside the binary" is a runtime fact that nothing else
# asserts -- and its failure mode is silent (every layer on CPU, every endpoint green). This row is host-only: it checks
# that the build actually placed them where the binary looks. It skips in a non-DL build, where an empty list is correct.

add_dependencies(npu_sampling_test q4nx_gdn_ring_test)  # ci.yml's build list does not name it; same reason as above

# general.architecture from a GGUF header (app/gguf_meta.h), which routes fork-only
# architectures to our llama.cpp; header only, runs in CI.
add_executable(gguf_meta_test tests/gguf_meta_test.cpp)
target_include_directories(gguf_meta_test PRIVATE app)
add_test(NAME gguf_meta COMMAND gguf_meta_test)
add_executable(fa_default_test tests/fa_default_test.cpp)
target_include_directories(fa_default_test PRIVATE app)
add_test(NAME fa_default COMMAND fa_default_test)
# engine#3848 follow-up: the in-process route's default CPU threads must match the llama-server child's
# (common_cpu_get_num_math: physical cores, LLAMA_ARG_THREADS wins). Header only, fake sysfs, runs in CI.
add_executable(llama_threads_test tests/llama_threads_test.cpp)
target_include_directories(llama_threads_test PRIVATE app)
add_test(NAME llama_threads COMMAND llama_threads_test)
add_dependencies(onebit llama_threads_test)
add_dependencies(npu_sampling_test llama_threads_test)
# the PLE/engram table a Qwen4-class model ships beside itself (app/ple_shards.h, engine#3852): which
# file serve hands llama-server as --ple, worked out as data; runs in CI, no model needed.
add_executable(ple_shards_test tests/ple_shards_test.cpp app/ple_shards.cpp)
# engine#3857: the HF -> GGUF name table, split_name()'s block-index templates and the dtype conversions, all
# against the generated table -- no checkpoint, no device, no Python.
add_executable(hf2gguf_map_test tests/hf2gguf_map_test.cpp app/hf2gguf.cpp)
target_include_directories(hf2gguf_map_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(hf2gguf_map_test PRIVATE onebit_laya nlohmann_json::nlohmann_json)
# engine#3864: the image reader behind `1bit image-info` -- structure, config geometry and safetensors headers.
# Same shape as hf2gguf_map_test: host only, no device, and rides along with the one target CI builds.
add_executable(image_pack_test tests/image_pack_test.cpp app/image_pack.cpp)
target_include_directories(image_pack_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(image_pack_test PRIVATE onebit_laya nlohmann_json::nlohmann_json)
add_dependencies(onebit image_pack_test)
add_test(NAME image_pack COMMAND image_pack_test)
add_test(NAME image_info COMMAND ${CMAKE_SOURCE_DIR}/tests/image_info_test.sh $<TARGET_FILE:onebit>)
set_tests_properties(image_info PROPERTIES ENVIRONMENT "ONEBIT_BIN=$<TARGET_FILE:onebit>")
add_test(NAME image_cli COMMAND ${CMAKE_SOURCE_DIR}/tests/image_cli_test.sh $<TARGET_FILE:onebit>)
set_tests_properties(image_cli PROPERTIES ENVIRONMENT "ONEBIT_BIN=$<TARGET_FILE:onebit>")
add_test(NAME image_serve COMMAND ${CMAKE_SOURCE_DIR}/tests/image_serve_test.sh $<TARGET_FILE:onebit>)
set_tests_properties(image_serve PROPERTIES ENVIRONMENT "ONEBIT_BIN=$<TARGET_FILE:onebit>")
# CI builds `onebit` and nothing else from here, so the table test rides along with it (ci_targets_check's
# "make it a build dependency" route, the same as oga_pack_test).
add_dependencies(onebit hf2gguf_map_test)
add_test(NAME hf2gguf_map COMMAND hf2gguf_map_test)

# engine#3857 item 2: `1bit serve -m <HF safetensors checkpoint>` converts once into the model cache and reuses
# it (app/hf_pack.h, the shape of genai_pack_test): detection (and that an NPU/Q4NX, GenAI/OGA or Loom dir is not a
# checkpoint), the cache key, the reuse, and that a refused checkpoint caches nothing -- the converter is injected,
# so no checkpoint, device or runtime is needed.
add_executable(hf_pack_test tests/hf_pack_test.cpp app/hf_pack.cpp)
target_include_directories(hf_pack_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(hf_pack_test PRIVATE onebit_q4nx_cache nlohmann_json::nlohmann_json)
add_dependencies(onebit hf_pack_test)
add_test(NAME hf_pack COMMAND hf_pack_test)
target_include_directories(ple_shards_test PRIVATE ${CMAKE_SOURCE_DIR}/app)
add_test(NAME ple_shards COMMAND ple_shards_test)
add_dependencies(onebit ple_shards_test)
add_dependencies(onebit fa_default_test)   # CI builds onebit, so this test reaches ctest (ci_targets_check)
# serve's memory admission (app/mem_admit.h, docs/serve.md "Will it fit?"): KV/state sizes against
# HRX0 logs, the box readings on a fake /proc and /sys; header only, runs in CI.
add_executable(serve_foreign_ready_test tests/serve_foreign_ready_test.cpp)
target_include_directories(serve_foreign_ready_test PRIVATE app)
add_test(NAME serve_foreign_ready COMMAND serve_foreign_ready_test)
# engine#3171: a row whose target CI never builds never reaches ctest. ci.yml builds `onebit`, so the test is a build
# dependency of it -- the second supported way (tools/ci/ci_targets_check.py names both).
add_dependencies(onebit serve_foreign_ready_test)
add_executable(mem_admit_test tests/mem_admit_test.cpp)
target_include_directories(mem_admit_test PRIVATE app)
add_test(NAME mem_admit COMMAND mem_admit_test)
# engine#3157 (L4): the Loom hybrid handover's state arithmetic -- the offsets and block sizes an NPU prefill must write
# for Loom's decode (app/loom_kv_layout.h). Header only, no device, no Loom present; every expected number in the test is
# read out of the MIT loom sources, so it checks the arithmetic rather than snapshotting it.
add_executable(loom_kv_layout_test tests/loom_kv_layout_test.cpp)
target_include_directories(loom_kv_layout_test PRIVATE app)
# ci.yml builds `onebit`, not this target, so without the dependency the test is registered and never built there -- the
# same gap npu_partition_test documents at the top of this file. Header-only, so it needs no device and no Loom.
add_dependencies(onebit loom_kv_layout_test)
add_test(NAME loom_kv_layout COMMAND loom_kv_layout_test)
# engine#3157 (L4), part 2: how the handover is DRIVEN -- the per-epoch chunking the card's config contract forces
# (llm.spans/llm.tokens range 1..8192) and the control words that carry the absolute position between epochs
# (app/loom_epoch_driver.h). Header only, no device, no Loom; the same dependency line as the layout test, because ci.yml
# builds `onebit` and an add_test alone never reaches ctest there.
add_executable(loom_epoch_driver_test tests/loom_epoch_driver_test.cpp)
target_include_directories(loom_epoch_driver_test PRIVATE app)
add_dependencies(onebit loom_epoch_driver_test)
add_test(NAME loom_epoch_driver COMMAND loom_epoch_driver_test)
# engine #390's load-time placement report and --strict-device (app/serve_metrics.h, docs/serve.md
# "Off-HRX placement"): the backend's placement line in, serve's line and the refusal out; header
# only, no GPU, no backend.
add_executable(hrx_placement_test tests/hrx_placement_test.cpp)
target_include_directories(hrx_placement_test PRIVATE app)
target_link_libraries(hrx_placement_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME hrx_placement COMMAND hrx_placement_test)
# engine#315 candidate 1's --hrx-cwsr-placement decision (app/hrx_cwsr.h, docs/hrx.md "CWSR
# save-area placement"): a fake cwsr_enable file and environment in, the variables out; header
# only, no GPU.
add_executable(hrx_cwsr_test tests/hrx_cwsr_test.cpp)
target_include_directories(hrx_cwsr_test PRIVATE app)
add_test(NAME hrx_cwsr COMMAND hrx_cwsr_test)
# engine#713 criterion 4's runtime identity (app/hrx_runtime.h, docs/hrx.md "The HSA runtime"):
# sha256 of a buffer and of a file, and the line that names the runtime HRX will dlopen; FIPS 180-4
# vectors, no GPU, no runtime.
add_executable(hrx_runtime_test tests/hrx_runtime_test.cpp)
target_include_directories(hrx_runtime_test PRIVATE app)
add_test(NAME hrx_runtime COMMAND hrx_runtime_test)
# --pm-router's class -> expert table and its flag values (app/pm.cpp, docs/pm.md "Routing with
# Laya"); no GPU, no checkpoint, no Lemonade: config in, mapping out.
# app/pm.cpp now reaches the plan executor (app/pm_plan.cpp) for a request with a `plan` field, so this
# row links the executor too: the alternative was a hook a serve could forget to set.
add_executable(pm_routes_test tests/pm_routes_test.cpp app/pm.cpp app/pm_plan.cpp app/zaya_plan.cpp)
target_include_directories(pm_routes_test PRIVATE app ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(pm_routes_test PRIVATE onebit_laya nlohmann_json::nlohmann_json httplib::httplib Threads::Threads)
add_test(NAME pm_routes COMMAND pm_routes_test)

# ── `1bit serve` end to end (docs/serve.md) ───────────────────────────────
# Needs a GGUF (e.g. Qwen3-0.6B Q4_K_M); tests each device this build has.
set(ONEBIT_SERVE_TEST_GGUF "" CACHE FILEPATH "GGUF the serve_e2e tests load")
# engine#3023: the NPU route serves a Q4NX PACK DIRECTORY rather than a GGUF, and the row below is registered OUTSIDE the
# GGUF/HRX guards on purpose. Registering it only where a pack was at hand is how the NPU serve path came to have no row at
# all, and how engine#3009 (`--port 0` announcing the port it was asked for) reached main on a green CI: the script skips
# (77) when this is empty, so every configure has the row and every machine says plainly whether it ran.
set(ONEBIT_SERVE_TEST_NPU_PACK "" CACHE PATH "Q4NX pack directory the serve_e2e_npu row loads")
add_test(NAME serve_e2e_npu
         COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_e2e.sh $<TARGET_FILE:onebit> "${ONEBIT_SERVE_TEST_NPU_PACK}" npu)
set_tests_properties(serve_e2e_npu PROPERTIES SKIP_RETURN_CODE 77)
# Its skip contract, asserted without a pack, a device or a built binary: with no pack the row must skip and say why,
# and with one it must NOT skip (a row that always skips is named in tools/ci/ctest_skips.txt and would be silent).
add_test(NAME serve_e2e_npu_skip COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_e2e_npu_skip_test.sh)
# The opt-in per-model known-answer / reference-parity mode of serve_e2e.sh (task and locale fine-tunes),
# asserted device-free with a fake server: default mode unchanged, reference pass, and fail-closed arms.
add_test(NAME serve_e2e_reference COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_e2e_reference_test.sh)

# ── ONNX Runtime in-process (docs/onnx.md) ───────────────────────────────
# Off by default: it needs the libonnxruntime 1.23.2 dev package (pkg-config libonnxruntime) and
# nothing in CI or a normal engine build should depend on it. ON adds `1bit ort-info` (the pin and
# the EP roster this binary actually has) and links onnx/, which also builds libonebit_ep.so.
option(ONEBIT_ORT "Link ONNX Runtime 1.23.2 in-process (1bit ort-info + the plugin EP)" OFF)

# ── the ONNX EP's NPU leg compiles and links without ORT, the device or the runtime (#874) ───────
# npu/ort/onebit_npu_gemm.cpp is built by onebit_npu_forward (the embedding route's device path, engine#1311)
# and by onnx/ep when ONEBIT_EP_NPU=ON, which needs ONNX
# Runtime *and* the private NPU runtime -- so no configuration CI has ever built it, and #874 (a call
# to q4nx_elf_arg_sizes with no declaration, then the file defining it missing from the link) was
# green for a week. This target compiles onnx/ep's own source list (onnx/ep/npu_sources.cmake, the
# list the EP builds) and links it against onnx/ep/npu_runtime_ci_stub.cpp instead of the private
# runtime, so a broken leg turns the `build` job red. `onebit` depends on it because that is the
# target the CI build step names; nothing here is linked into `onebit` or into libonebit_ep.so.
if(NOT WIN32 AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/onnx/ep/npu_sources.cmake)
    include(${CMAKE_CURRENT_SOURCE_DIR}/onnx/ep/npu_sources.cmake)
    add_executable(onebit_ep_npu_linkcheck ${ONEBIT_EP_NPU_COMMON_SRC}
        onnx/ep/npu_runtime_ci_stub.cpp onnx/ep/npu_linkcheck.cpp)
    target_include_directories(onebit_ep_npu_linkcheck PRIVATE ${ONEBIT_EP_NPU_COMMON_INCS})
    target_compile_definitions(onebit_ep_npu_linkcheck PRIVATE ${ONEBIT_EP_NPU_COMMON_DEFS})
    add_dependencies(onebit onebit_ep_npu_linkcheck)
endif()

# ── Step 2: HRX, the engine's GPU route (docs/hrx.md) ─────────────────────
# Off by default: it needs TheRock/ROCm and the HRX submodules, and it only runs on AMD GPUs.
# `1bit serve --device hrx` (and auto for a .gguf) then uses this llama-server on HRX0, and
# --device cpu the same build with no GPU layers. The build has no Vulkan or ROCm backend
# (RFC #213 stage 3): what HRX does not run, Lemonade serves with its own llamacpp backends.
option(ONEBIT_HRX "Build the HRX llama-server and wire it into Lemonade" OFF)
set(ONEBIT_GPU_PRIVATE "" CACHE PATH "A gpu-kernels checkout whose addons/hip-hrx HIP kernels are built into the HRX llama.cpp (needs ONEBIT_HRX)")
# engine#2836: the fork registers 43 `test-hrx-*` ctest rows and nothing built or ran them, because the
# ExternalProject built three targets by name. P0 (ONE-BINARY-WHOLE-BOX, 12-12): ON by default now. It is
# INERT when ONEBIT_HRX=OFF (cmake/hrx.cmake is the only reader, and it is included inside if(ONEBIT_HRX)),
# so a plain build does not change; in an HRX build it adds the two fork suite targets (`test-hrx-ops`,
# `hrx-ops-test`) to BUILD_COMMAND -- the cost is build time and disk on HRX builds, named rather than
# hidden, and -DONEBIT_HRX_BUILD_TESTS=OFF skips them. hrx-build.yml already passed it ON.
option(ONEBIT_HRX_BUILD_TESTS "Configure the HRX llama.cpp with LLAMA_BUILD_TESTS, so its test-hrx-* rows exist" ON)
if(ONEBIT_GPU_PRIVATE AND NOT ONEBIT_HRX)
    message(FATAL_ERROR "ONEBIT_GPU_PRIVATE needs ONEBIT_HRX=ON")
endif()

# P2 / engine#3848 item 1, blocker 1: with ONEBIT_LLAMA_HRX_DL the backends are MODULES and ggml loads them from the
# executable's directory. Our ggml-cpu lands in `<build>/bin` and the fork's ggml-hrx in `<build>/hrx/llama/bin`, so a bare
# build tree gave `1bit` no modules at all and every row running `$<TARGET_FILE:onebit>` from build/ ran on the CPU.
# The copy that puts them beside the binary lives AFTER the `if(ONEBIT_HRX)` block below: it needs `TARGET llama_hrx`,
# which only `include(cmake/hrx.cmake)` creates -- see the block at the end of that guard.
if(ONEBIT_HRX)
    include(cmake/hrx.cmake)
    # A drop build has no llama_hrx target: the prebuilt server and its libraries come from the drop.
    if(TARGET llama_hrx)
        add_dependencies(onebit llama_hrx)
    endif()
    if(ONEBIT_LLAMA_INPROC AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND _onebit_embed_hrx_external AND TARGET llama_hrx)
        set(_hrx_llama_libdir "${CMAKE_BINARY_DIR}/hrx/llama/bin")
        target_link_libraries(onebit PRIVATE
            "${_hrx_llama_libdir}/libllama-server-impl.so"
            "${_hrx_llama_libdir}/libllama-common.so.1"
            "${_hrx_llama_libdir}/libmtmd.so.1"
            "${_hrx_llama_libdir}/libllama.so.1"
            "${_hrx_llama_libdir}/libggml.so.1"
            "${_hrx_llama_libdir}/libggml-base.so.1")
        set_property(TARGET onebit APPEND PROPERTY BUILD_RPATH "${_hrx_llama_libdir}")
    endif()
    onebit_build_relative(ONEBIT_HRX_SERVER _onebit_hrx_server)
    # ONEBIT_HRX_LIBHSA (the auto-detected path in the cache) is NOT compiled in. It is a *build-machine* path by
    # construction - cmake/hrx.cmake globs it out of ONEBIT_HRX_TOOLCHAIN - so baking it (a) makes the bytes depend
    # on where the build ran, (b) writes the builder's tree into a public tarball (the c33 roll of 2026-11-08 failed
    # its own package gate on the one string /home/<builder>/wt/.../libhsa-runtime64.so.1), and (c) names a location
    # the target does not have: the appliance installs the runtime at /opt/rocm-therock/lib and the distro packages
    # at /opt/1bit/engine/hrx/llama/bin, so the baked path never resolves there and serve falls through to its scan
    # anyway (app/serve.cpp:212-224; docs/hrx.md). The cache value stays build metadata - os/mini/mkimage.sh reads
    # it to decide which runtime to SHIP - and ONEBIT_HRX_LIBHSA_BAKE is the explicit way to put a path into the
    # binary, for a builder whose layout is the target's.
    if(ONEBIT_HRX_LIBHSA_BAKE)
        target_compile_definitions(onebit PRIVATE ONEBIT_HRX_LIBHSA="${ONEBIT_HRX_LIBHSA_BAKE}")
    endif()
    target_compile_definitions(onebit PRIVATE ONEBIT_HRX_SERVER="${_onebit_hrx_server}"
                               ONEBIT_HRX_ALLOW_NO_SVM=${ONEBIT_HRX_ALLOW_NO_SVM})
    # engine#3848 MoE streaming row: the fork carries the HRX routed-expert streamer
    # (llama-moe-stream.cpp, fork #764 plus the DL build fix #767) and compiles it in the HRX source
    # build's DL shape. Offer --moe-slots in process/child only on that shape; binary-drop and non-HRX
    # builds keep the "not available in this build" refusal.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT ONEBIT_BINARY_DROP_HRX_BIN
       AND EXISTS "${CMAKE_SOURCE_DIR}/third_party/llama.cpp/src/llama-moe-stream.cpp")
        target_compile_definitions(onebit PRIVATE ONEBIT_MOE_STREAMING_HRX=1)
        message(STATUS "ONEBIT_HRX source build: MoE expert streaming enabled (ONEBIT_MOE_STREAMING_HRX)")
    endif()
    if(ONEBIT_SERVE_TEST_GGUF)
        foreach(_dev hrx cpu)
            add_test(NAME serve_e2e_${_dev}
                     COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_e2e.sh $<TARGET_FILE:onebit> ${ONEBIT_SERVE_TEST_GGUF} ${_dev})
            # hrx skips without a gfx1151 (ONEBIT_HRX_E2E_TARGETS)
            set_tests_properties(serve_e2e_${_dev} PROPERTIES SKIP_RETURN_CODE 77)
        endforeach()
        # Placement must not change the answer (engine #674): the same greedy prompt through the CPU, through the device
        # with every layer assigned to the CPU, and fully offloaded, compared byte for byte.
        add_test(NAME hrx_cpu_weight_parity
                 COMMAND ${CMAKE_SOURCE_DIR}/tests/hrx_cpu_weight_parity.sh ${ONEBIT_HRX_SERVER} ${ONEBIT_SERVE_TEST_GGUF})
        set_tests_properties(hrx_cpu_weight_parity PROPERTIES SKIP_RETURN_CODE 77)
        # Target 1 with real dma-bufs (docs/zero-copy.md, "Target 1"): the decoder exports its KV region, a
        # separate provider process receives the fds over SCM_RIGHTS and prefills into them, and the decoder
        # adopts the cells with no data movement. Registered here, after include(cmake/hrx.cmake), because
        # ONEBIT_HRX_SERVER is only defined there -- reading it earlier drops the argument on a first configure
        # and shifts the rest. Needs the fork's reference provider, which this build does not produce: pass
        # ONEBIT_KVSHARE_PREFILL or the test skips (77), as it does without a gfx1151.
        add_test(NAME hybrid_kvshare_e2e
                 COMMAND ${CMAKE_SOURCE_DIR}/tests/hybrid_kvshare_e2e.sh "${ONEBIT_HRX_SERVER}" "${ONEBIT_SERVE_TEST_GGUF}" "${ONEBIT_KVSHARE_PREFILL}")
        set_tests_properties(hybrid_kvshare_e2e PROPERTIES SKIP_RETURN_CODE 77)
    endif()

endif()

# P2 / engine#3848 item 1, blocker 1: with ONEBIT_LLAMA_HRX_DL the backends are MODULES and ggml loads them from the
# executable's directory. Our ggml-cpu lands in `<build>/bin` and the fork's ggml-hrx in `<build>/hrx/llama/bin`, so a bare
# build tree gave `1bit` no modules at all and every row running `$<TARGET_FILE:onebit>` from build/ ran on the CPU.
# Copy them beside the binary at build time; the drop case takes them from the drop instead.
#
# Deliberately OUTSIDE `if(ONEBIT_HRX)` (this branch): the modules are a property of the DL *build*, not of the HRX tree.
# ci.yml sets neither option and ONEBIT_LLAMA_HRX_DL is the default, so a runner builds DL-without-HRX -- and with this
# block inside the HRX conditional that tree placed nothing, i.e. its `1bit` would have started with "no backends are
# loaded" while every check stayed green.
#
# AFTER `if(ONEBIT_HRX)` on purpose (12-17): `TARGET llama_hrx` is created by `include(cmake/hrx.cmake)` above
# (ExternalProject_Add in cmake/hrx.cmake:291), so a check for it BEFORE that include is always false and the fork's
# module directory was never in SRC_DIRS: the DL=ON tree placed 17 modules (base + cpu only) and `libggml-hrx.so` stayed
# in hrx/llama/bin, so `1bit llama-probe` there printed "no libggml-hrx.so beside ..." and "ggml devices (1): [0] CPU"
# (measured on the CI tree ~/.cache/hrx-build/bench-dl, bench-stamp engine=180c0d405062; docs/hw-gate.md:89-91).
if(ONEBIT_LLAMA_HRX_DL)
    set(_onebit_dl_src_dirs "${CMAKE_BINARY_DIR}/bin")
    if(TARGET llama_hrx)
        list(APPEND _onebit_dl_src_dirs "${CMAKE_BINARY_DIR}/hrx/llama/bin")
    endif()
    if(ONEBIT_BINARY_DROP_HRX_BIN)
        list(APPEND _onebit_dl_src_dirs "${ONEBIT_BINARY_DROP_HRX_BIN}")
    endif()
    add_custom_command(TARGET onebit POST_BUILD
        COMMAND ${CMAKE_COMMAND}
                "-DSRC_DIRS=${_onebit_dl_src_dirs}"
                "-DDST_DIR=$<TARGET_FILE_DIR:onebit>"
                -P "${CMAKE_SOURCE_DIR}/cmake/copy_ggml_modules.cmake"
        COMMENT "Copying the ggml backend modules beside 1bit (ONEBIT_LLAMA_HRX_DL=ON)"
        VERBATIM)
endif()

    # engine#1779: these two are registered OUTSIDE both `if(ONEBIT_SERVE_TEST_GGUF)` and `if(ONEBIT_HRX)` on purpose.
    # Inside the GGUF guard they did not exist in CI at all (a configure-time cache path CI never sets: the build job
    # runs 164 tests and none of the serve_* family is among them, so a gap in the family looked like coverage), and
    # inside the HRX guard they would only exist for an HRX build while ci.yml configures without ONEBIT_HRX. They skip
    # (77) when the model path is empty, which is a visible skip in the CI table, not an absent test. `onebit` is an
    # unconditional target (CMakeLists.txt:97), so $<TARGET_FILE:onebit> resolves in any configuration.
    # engine#1779 fault 1 (FLM 1.0.12: "a server that stopped accepting connections after clients hung up"): a
    # client that disconnects mid-response, repeated, then a fresh client must still be served. The assertion is
    # about the LISTENER, so an interrupted request is allowed to get nothing. `cpu` on purpose: the fault is
    # server logic, and the issue's rule is that these four are tested without a device where possible.
    add_test(NAME serve_client_hangup_cpu
             COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_client_hangup_test.sh $<TARGET_FILE:onebit>
                     "${ONEBIT_SERVE_TEST_GGUF}" cpu)
    set_tests_properties(serve_client_hangup_cpu PROPERTIES SKIP_RETURN_CODE 77)
    # engine#1779 fault 2 (FLM 1.0.12: "Qwen3.5 answering `//////` after hitting the context limit"): a prompt that
    # fills the context is served, the next turn cannot fit, and the answer must be a refusal or a truncated-but-clean
    # reply - never one character repeated. Also `cpu`: the fault is in the request path's clamp, not in a kernel.
    add_test(NAME serve_context_limit_cpu
             COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_context_limit_test.sh $<TARGET_FILE:onebit>
                     "${ONEBIT_SERVE_TEST_GGUF}" cpu)
    set_tests_properties(serve_context_limit_cpu PROPERTIES SKIP_RETURN_CODE 77)
# engine#1779 fault 3 ("wrong vectors from embed-gemma"): tested on the route where OUR code computes the vector -
# `serve.cpp:2264 if (embed_serve::container(model))` serves a container directory in-process - not on the
# `rag_launch()` proxy, where the numbers come from a delegated llama-server. Same registration rule as the two
# above (outside both guards, skip 77 when unset); ONEBIT_EMBED_TEST_CONTAINER names a directory holding model.embed.
set(ONEBIT_EMBED_TEST_CONTAINER "" CACHE PATH "1-bit encoder container (.embed dir) the embed-vector test loads")
add_test(NAME serve_embed_vectors_cpu
         COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_embed_vectors_test.sh $<TARGET_FILE:onebit>
                 "${ONEBIT_EMBED_TEST_CONTAINER}" cpu)
set_tests_properties(serve_embed_vectors_cpu PROPERTIES SKIP_RETURN_CODE 77)

# ── DwarfStar is gone (owner 2026-11-01, removed 2026-11-02) ───────────────
# `--device ds4` ran DwarfStar (third_party/ds4: antirez's CUDA kernels behind a HIP shim plus
# hipBLAS), and its ds4-server was the engine's only 1BP reader. It is out of the shipped builds
# and out of the tree: serve lists it as a removed device, and nothing here builds it any more.
# (1BP itself was retired 29 Nov 2026: models are GGUF or Loom packages, docs/serve.md.)
# A stale -DONEBIT_DS4=ON is refused by name instead of being silently ignored.
if(ONEBIT_DS4)
    message(FATAL_ERROR "ONEBIT_DS4 was removed with DwarfStar (owner 2026-11-01): drop the option and use --device hrx")
endif()

# ── Hugging Face tokenizers (docs/tokenizers.md) ───────────────────────────
# Off by default: it needs cargo. Any model's tokenizer.json, through our C ABI
# over third_party/tokenizers (the same release as the tokenizers npm/PyPI
# packages). tests/data/tokenizers/ holds golden cases for 18 models.
option(ONEBIT_HF_TOKENIZERS "Build Hugging Face tokenizers (Rust) behind a C ABI" OFF)
if(ONEBIT_HF_TOKENIZERS)
    find_package(Threads REQUIRED)

    include(cmake/hf_tokenizers.cmake)
    add_executable(hf_tokenizer_test tests/hf_tokenizer_test.cpp)
    target_link_libraries(hf_tokenizer_test PRIVATE onebit_hf_tokenizers nlohmann_json::nlohmann_json)
    # Golden cases whose tokenizer.json is under a model root (ONEBIT_TOKENIZER_ROOT,
    # e.g. ~/.config/flm/models: <root>/<model>/tokenizer.json).
    set(ONEBIT_TOKENIZER_ROOT "" CACHE PATH "Directory of model dirs holding tokenizer.json, for hf_tokenizer tests")
    if(ONEBIT_TOKENIZER_ROOT)
        file(GLOB _tok_golden "${CMAKE_SOURCE_DIR}/tests/data/tokenizers/*.json")
        foreach(_g ${_tok_golden})
            get_filename_component(_m "${_g}" NAME_WLE)
            if(EXISTS "${ONEBIT_TOKENIZER_ROOT}/${_m}/tokenizer.json")
                add_test(NAME hf_tokenizer_${_m}
                         COMMAND hf_tokenizer_test ${ONEBIT_TOKENIZER_ROOT}/${_m}/tokenizer.json ${_g})
            endif()
        endforeach()
    endif()
endif()

# ── Step 3: NPU engine, full ELFs only (docs/npu.md) ──────────────────────
# Host side (full-ELF generation, model reader, buffer packing): pure C++, no
# NPU runtime. It needs PCRE2 (the tokenizer), and macOS has no NPU, so it is off there
# by default.
if(APPLE)
    set(_onebit_npu_host_default OFF)
else()
    set(_onebit_npu_host_default ON)
endif()
option(ONEBIT_NPU_HOST "Build the NPU host library and its tests" ${_onebit_npu_host_default})
if(ONEBIT_NPU_HOST)
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)
# engine#3883 Windows: link PCRE2 statically, so 1bit.exe does not need a libpcre2-8-0.dll beside it.
if(MINGW)
    find_library(ONEBIT_PCRE2_STATIC NAMES libpcre2-8.a HINTS ${PCRE2_LIBRARY_DIRS} REQUIRED)
    set_target_properties(PkgConfig::PCRE2 PROPERTIES
        INTERFACE_LINK_LIBRARIES "${ONEBIT_PCRE2_STATIC}"
        INTERFACE_COMPILE_DEFINITIONS PCRE2_STATIC)
endif()
# engine#2399: the audio graph's core is a 4-row f32 GEMM. At the tree's own -O3 the microbenchmark gives 37.5 GFLOP/s,
# but the ISA is never requested, so the vectoriser emits mul+add instead of fused multiply-add. Measured IN SITU on the
# whisper-small encoder's MatMul family, alternating two binaries under one load at 4 threads:
#   2698.9 / 2699.4 ms (-O3)   ->   2037.9 / 2019.2 ms (-O3 -mavx2 -mfma)   1.33x
# Transcripts unchanged: ids md5 91c6561060 (jfk.wav) and fd875ac0d9 (a German clip -- checked because FMA changes
# rounding, and English transcribe==translate would hide a last-bit divergence).
#
# The flags must cover the TESTS as well as the library: audio_parallel_test compares each thread count against an
# ordered per-element reference computed in its own TU. Flags on the library only fails 16 checks with "matches the
# ordered sum" at every thread count -- not a reproducibility defect, just two TUs compiled differently. Verified both
# ways: flags on both sides -> ok at ONEBIT_AUDIO_THREADS=1,2,4; library only -> 16 failures.
#
# Explicit -mavx2 -mfma rather than -march=native: the same speed within noise, but it states the requirement instead
# of inheriting the build host. The cost is real: the audio TUs then need AVX2+FMA at RUN time (universal on this
# fleet -- Zen 2 and later -- not universal for a distributed build). The cost is real, so this is an OPTION, and an
# option that imposes a run-time ISA requirement defaults to OFF: the speedup is 1.33x on the audio GEMM and buying it
# is a decision the distributor makes, not one a default makes for them. (engine#2403: the default was ON while the
# paragraph above argued that the requirement is why it is optional -- the two disagreed with each other.)
option(ONEBIT_AUDIO_AVX2 "Compile the audio TUs with -mavx2 -mfma: audio GEMM 1.33x; those TUs then require AVX2+FMA at run time" OFF)
if(ONEBIT_AUDIO_AVX2)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mavx2" ONEBIT_HAVE_MAVX2)
    check_cxx_compiler_flag("-mfma" ONEBIT_HAVE_MFMA)
    if(ONEBIT_HAVE_MAVX2 AND ONEBIT_HAVE_MFMA)
        set(ONEBIT_AUDIO_AVX2_READY ON)
    else()
        message(STATUS "ONEBIT_AUDIO_AVX2=ON but the compiler rejects -mavx2/-mfma; building portable")
    endif()
endif()

# engine#1783: the audio executor is compiled twice and picked at load. The flags effect is a WHOLE-TU one
# (measured 1.252x TU-wide vs 1.010x for a clone of just the four-row GEMM), and the appliance must keep the
# baseline, so this is a runtime choice rather than a build-wide -mavx2 (engine#2403).
add_library(onebit_audio_exec_base OBJECT npu/audio_exec.cpp)
add_library(onebit_audio_exec_avx2 OBJECT npu/audio_exec.cpp)
foreach(_f onebit_audio_exec_base onebit_audio_exec_avx2)
    target_include_directories(${_f} PRIVATE npu)
endforeach()
target_compile_definitions(onebit_audio_exec_base PRIVATE ONEBIT_AUDIO_TU_SUFFIX=base)
target_compile_definitions(onebit_audio_exec_avx2 PRIVATE ONEBIT_AUDIO_TU_SUFFIX=avx2)
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-mavx2" ONEBIT_HAVE_AVX2_TU)
if(ONEBIT_HAVE_AVX2_TU AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(onebit_audio_exec_avx2 PRIVATE -mavx2)   # NOT -mfma: it breaks the ordered-sum contract
endif()
add_library(onebit_npu STATIC npu/file_map.cpp npu/flm_head_import.cpp npu/audio_step_invariant.cpp npu/full_elf.cpp npu/model.cpp npu/vision_pack.cpp npu/vision_tower.cpp npu/vision_image.cpp npu/vision_request.cpp
                            $<TARGET_OBJECTS:onebit_audio_exec_base> $<TARGET_OBJECTS:onebit_audio_exec_avx2> npu/audio_exec_dispatch.cpp npu/audio_pack.cpp npu/moe.cpp npu/pack.cpp npu/pack_import.cpp npu/private_route.cpp
                            npu/q4nx.cpp npu/q4nx_device.cpp npu/tokenizer.cpp)
target_include_directories(onebit_npu PUBLIC npu)
target_link_libraries(onebit_npu PUBLIC nlohmann_json::nlohmann_json onebit_q4nx_cache PRIVATE PkgConfig::PCRE2)

# ── npu/forward's forward C++ compiles without the NPU runtime (engine #898) ───────────────
# CI configures without ONEBIT_NPU, so npu/forward/src/q4nx_forward.cpp - where every A1 defect so
# far has lived (engine #808, #874) - reached a green build without being compiled. This OBJECT
# library compiles it and links nothing: the runtime's symbols are only needed at link time, and
# the in-tree npu/rt.h needs no XRT. `onebit` depends on it, so the CI build job (which builds
# `onebit`) compiles it without a workflow change.
add_library(onebit_npu_forward_syntax OBJECT npu/forward/src/q4nx_forward.cpp
    npu/forward/src/q4nx_qwen4_hc.cpp npu/forward/src/q4nx_qwen4_qsa.cpp npu/forward/src/q4nx_qwen4_ple.cpp)
target_compile_definitions(onebit_npu_forward_syntax PRIVATE ONEBIT_NPU_RUNTIME_OWN)
target_include_directories(onebit_npu_forward_syntax PRIVATE
    npu/forward/include npu/forward/engine-src npu)
target_link_libraries(onebit_npu_forward_syntax PRIVATE nlohmann_json::nlohmann_json)
# Same OpenMP flags as onebit_npu_forward, so `#pragma omp` clauses are parsed here too.
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(onebit_npu_forward_syntax PRIVATE OpenMP::OpenMP_CXX)
endif()
add_dependencies(onebit onebit_npu_forward_syntax)

# engine#2330: app/forward_serve.cpp lives under `if(ONEBIT_NPU)` (below), and CI configures without it because
# the NPU runtime is private -- so on 2026-11-13 a one-brace error in that file reached main with `build` green,
# and the next lane's container import failed on it. The file is compiled by ITSELF here, outside the guard, with
# ONEBIT_NPU_RUNTIME_OWN and only public headers: the same shape as onebit_npu_forward_syntax above, and it needs
# no private runtime, no device and no workflow change -- `add_dependencies(onebit ...)` puts it in the CI build.
# Not on Windows (engine#3883): the NPU serve path is Linux-only (flock device lock, /proc), and a Windows build
# has no XDNA device to serve on; the Linux CI build still compiles it.
if(NOT WIN32)
add_library(onebit_serve_syntax OBJECT app/forward_serve.cpp)
target_compile_definitions(onebit_serve_syntax PRIVATE ONEBIT_NPU_RUNTIME_OWN)
target_include_directories(onebit_serve_syntax PRIVATE
    app npu npu/forward/include ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(onebit_serve_syntax PRIVATE nlohmann_json::nlohmann_json httplib::httplib)
add_dependencies(onebit onebit_serve_syntax)
endif()

# What one MTP head step costs on the HOST (tools/mtp_head_bench.cpp).  The draft route's per-iteration cost is two
# base passes plus the drafter's logits calls (both on the array) and the head's own arithmetic (this host), so this
# is the only term measurable without the device -- and the term a maths change has to be stated on.  It also prints
# a hash of every output hidden, so "no number moves" is checked bit for bit instead of argued.
add_executable(mtp_head_bench tools/mtp_head_bench.cpp npu/mtp/mtp_head.cpp)
target_include_directories(mtp_head_bench PRIVATE npu)
if(OpenMP_CXX_FOUND)
    target_link_libraries(mtp_head_bench PRIVATE OpenMP::OpenMP_CXX)
endif()

# ── MoE expert streaming (docs/moe-streaming.md) ─────────────────────────
# The routed-expert cache: pinned RAM slots filled with O_DIRECT reads, and
# `1bit moe-cache`, which replays expert traces through it. Linux only.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(onebit_moe STATIC moe/gguf_index.cpp moe/expert_cache.cpp moe/cache_bench.cpp)
    target_include_directories(onebit_moe PUBLIC moe)
    find_package(Threads REQUIRED)
    target_link_libraries(onebit_moe PUBLIC Threads::Threads)
    target_link_libraries(onebit PRIVATE onebit_moe)
    target_compile_definitions(onebit PRIVATE ONEBIT_MOE)
    # Crafted GGUF headers the --moe-slots index must refuse (written at run time); runs in CI.
    add_executable(moe_gguf_index_test tests/moe_gguf_index_test.cpp)
    target_link_libraries(moe_gguf_index_test PRIVATE onebit_moe)
    add_test(NAME moe_gguf_index COMMAND moe_gguf_index_test)
    set_tests_properties(moe_gguf_index PROPERTIES TIMEOUT 60)
    # The placement probe's allowed decisions (engine#4000; moe/cache_bench.cpp), pinned on the
    # measured numbers so no wall clock can flake them, plus --no-placement-probe and the
    # --probe-tokens validation: one crafted MoE GGUF and trace, no model.
    add_executable(moe_placement_probe_test tests/moe_placement_probe_test.cpp)
    target_link_libraries(moe_placement_probe_test PRIVATE onebit_moe)
    add_test(NAME moe_placement_probe COMMAND moe_placement_probe_test)
    # The prefill window pass (moe/cache_bench.h, engine#4164 review): a layer-major prefill holds ONE layer's union
    # at a time, so `fits` means "does a layer's union fit", not "does the sum over layers". Header-only and pure --
    # a fake cache with N slots and synthetic routes -- so the arms need no model, no trace and no device.
    add_executable(moe_prefill_windows_test tests/moe_prefill_windows_test.cpp)
    target_include_directories(moe_prefill_windows_test PRIVATE ${CMAKE_SOURCE_DIR})
    add_test(NAME moe_prefill_windows COMMAND moe_prefill_windows_test)
    # A stride regression hangs rather than fails, so this row needs a clock as well as an assert.
    set_tests_properties(moe_prefill_windows PROPERTIES TIMEOUT 60)
    add_dependencies(onebit moe_prefill_windows_test)
    set_tests_properties(moe_placement_probe PROPERTIES TIMEOUT 60)
    # ci.yml builds `onebit` plus the targets it names, so a test binary it does not name is compiled nowhere and the
    # row never reaches ctest. Making it a build dependency of `onebit` is the route that needs no workflow edit
    # (ci.yml is a `.github/` file); `ci_targets` reads add_dependencies and follows it (engine#1728).
    add_dependencies(onebit moe_placement_probe_test)
    # engine#4103 / BACKLOG main-red: a demand acquire that finds every slot held by an in-flight
    # prefetch must wait for it instead of aborting (a712092c made `--slots 512 --prefetch k` throw).
    # One crafted MoE GGUF and a two-line trace; no model, no device.
    add_executable(moe_cache_prefetch_wait_test tests/moe_cache_prefetch_wait_test.cpp)
    target_link_libraries(moe_cache_prefetch_wait_test PRIVATE onebit_moe)
    add_test(NAME moe_cache_prefetch_wait COMMAND moe_cache_prefetch_wait_test)
    set_tests_properties(moe_cache_prefetch_wait PROPERTIES TIMEOUT 60)
    add_dependencies(onebit moe_cache_prefetch_wait_test)
endif()

# ── Step 4: Laya router (docs/laya.md) ───────────────────────────────────
# The non-autoregressive decision scorer that picks where each request runs.
# Depends on onebit_npu only for its tokenizer.json reader; the scorer itself
# is device-independent (weights via model.safetensors, no Python at runtime).
# config/route-policy.json (request class -> device, RFC #186) is compiled in as the default
# policy; --route-policy replaces it at run time.
file(READ ${CMAKE_SOURCE_DIR}/config/route-policy.json ONEBIT_ROUTE_POLICY_JSON)
file(WRITE ${CMAKE_BINARY_DIR}/generated/route_policy_default.h
     "// generated from config/route-policy.json by CMakeLists.txt\n#pragma once\n"
     "static const char kDefaultRoutePolicyJson[] = R\"ONEBITPOLICY(${ONEBIT_ROUTE_POLICY_JSON})ONEBITPOLICY\";\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/config/route-policy.json)
add_library(onebit_laya STATIC laya/scorer.cpp laya/safetensors.cpp laya/route.cpp laya/policy.cpp laya/encoder.cpp
            laya/models.cpp laya/eval.cpp)
target_include_directories(onebit_laya PUBLIC laya PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(onebit_laya PUBLIC onebit_npu nlohmann_json::nlohmann_json)
# The engine binary gets `1bit route` and per-request routing through the scorer.
target_link_libraries(onebit PRIVATE onebit_laya)
target_compile_definitions(onebit PRIVATE ONEBIT_LAYA)
# Off by default (it needs TheRock and the HRX submodules): ggmlc's laya runs the pinned Laya GGUF
# on HRX0, 25 ms a routing decision (15 at a steady length) instead of about 540 ms on the CPU scorer, same accuracy (docs/laya.md).
option(ONEBIT_LAYA_GGML "Build ggmlc's laya (HRX) as the router's scorer" OFF)
if(ONEBIT_LAYA_GGML)
    include(cmake/laya-ggml.cmake)
    add_dependencies(onebit laya_ggml)
    onebit_build_relative(ONEBIT_LAYA_GGML_BIN _onebit_laya_ggml)
    target_compile_definitions(onebit PRIVATE ONEBIT_LAYA_GGML_BIN="${_onebit_laya_ggml}")
endif()

add_executable(laya_gate tests/laya_gate.cpp)
add_executable(laya_encoder_test tests/laya_encoder_test.cpp)
target_link_libraries(laya_encoder_test PRIVATE onebit_laya)
add_test(NAME laya_encoder COMMAND laya_encoder_test)
add_executable(laya_models_test tests/laya_models_test.cpp)
target_link_libraries(laya_models_test PRIVATE onebit_laya)
# Two shipped tables: the game agent's (engine#1313) and the project manager's roster (docs/laya-models-pm.md),
# plus the PM's labelled cases - so the table, and the cases that measure it, are parsed in every configure.
add_test(NAME laya_models COMMAND laya_models_test ${CMAKE_SOURCE_DIR}/config/laya-models-game.json
         ${CMAKE_SOURCE_DIR}/config/laya-models-pm.json ${CMAKE_SOURCE_DIR}/tests/laya_pm_route_cases.json)
# The ZAYA planner contract (docs/zaya-plan.md): the shipped JSON Schema, the GBNF that makes the answer
# parseable (app/npu_grammar.h, the engine's own parser), the case corpus under tests/data/zaya_plans/, and
# the roster whose classes the schema's `kind` enum has to name. A header-only grammar and a schema -- no
# checkpoint, no device, no tokenizer -- so the row runs in every configure.
add_executable(zaya_plan_test tests/zaya_plan_test.cpp app/zaya_plan.cpp)
target_include_directories(zaya_plan_test PRIVATE app ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(zaya_plan_test PRIVATE onebit_laya nlohmann_json::nlohmann_json)
add_test(NAME zaya_plan COMMAND zaya_plan_test
         ${CMAKE_SOURCE_DIR}/config/zaya-plan.schema.json ${CMAKE_SOURCE_DIR}/config/zaya-plan.gbnf
         ${CMAKE_SOURCE_DIR}/tests/data/zaya_plans ${CMAKE_SOURCE_DIR}/config/laya-models-pm.json)
add_dependencies(onebit zaya_plan_test)
# The plan executor (app/pm_plan.cpp): a good plan runs in order and passes, a failing acceptance stops
# the run with its diagnostic, an invalid plan is refused with the validator's message, a resumed run
# does not repeat a passed subtask's side effects, a non-allowlisted command is refused, and a spawn
# subtask with no executor is refused with a reason. A fake llama-server, a fake Lemonade and a fake
# spawn executor: no checkpoint, no device. RESOURCE_LOCK route_ports: the mocks and the serve under test
# pick loopback ports (tests/route_port_lock_test.py reads this script and requires the lock).
add_test(NAME pm_plan_route COMMAND ${CMAKE_SOURCE_DIR}/tests/pm_plan_route.sh $<TARGET_FILE:onebit>)
# The decision record itself (app/route_log.h): the classified state a decision keeps, so a
# /v1/route/decisions log can become `--eval` cases and fine-tune data (engine#1313, docs/laya-models.md
# "Measuring and fine-tuning the router").  Header only: no checkpoint, no device.
add_executable(route_log_test tests/route_log_test.cpp)
target_include_directories(route_log_test PRIVATE app)
target_link_libraries(route_log_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME route_log COMMAND route_log_test)
# `tools/copyright.py --check` must see a file that has not been staged yet (the check used `git
# ls-files`, so a brand-new file was invisible to it -- PR #1406's test script passed --check locally
# and failed CI's copyright step on the same head).  Runs the real tool in a scratch git repo.
# The HRX build's scope decision (engine#1499, .github/workflows/hrx-build.yml): a PR whose only
# CMakeLists.txt change is a ctest registration skips the compile but still configures.  Each self-test
# case is an artefact someone would actually push, and the conservative direction -- "full" -- is the
# one every uncertain case must land on, because the build being skipped is the one that catches a
# broken HRX pin.  Stdlib only: no git needed for the decision itself.
add_python_test(hrx_build_scope ${CMAKE_SOURCE_DIR}/tools/ci/hrx_build_scope.py --self-test)
# engine#2935: an HRX build that succeeds and a server that then refuses every model at load ("N HIP kernel registration(s)
# do not match their compiled code objects"). Everything that refusal compares is in the build tree when the build ends,
# so cmake/hrx.cmake runs tools/ci/hrx_embedded_objects_check.py as a step of llama_hrx and the BUILD fails instead. This
# row is the tool's fixtures (every verdict, no build, no device); the real check has no row because it is the build.
add_python_test(hrx_embedded_objects_check ${CMAKE_SOURCE_DIR}/tools/ci/hrx_embedded_objects_check.py --self-test)
add_python_test(copyright_check_untracked ${CMAKE_SOURCE_DIR}/tests/copyright_check_untracked_test.py)
# engine#1517: the prefill flash-attention ratio is measured in adjacent pairs and only quoted when the pairs agree, so a
# loaded box yields VOID instead of a number.  The self-test is the estimator's own gate and needs no GPU: it accepts
# agreement, refuses disagreement, and proves a dropped run cannot shift an arm.
add_python_test(fa_ratio_estimator ${CMAKE_SOURCE_DIR}/tools/fa_ratio.py --self-test)
add_dependencies(onebit route_log_test)
# CI builds `--target onebit` plus a fixed list in .github/workflows/ci.yml; building this check with onebit
# keeps the laya_models ctest from reporting "Not Run" without a workflow change.
add_dependencies(onebit laya_models_test)
# The routing eval's arithmetic (laya/eval.cpp): accuracy, recall, precision, confusion, ECE, log loss.
add_executable(laya_eval_test tests/laya_eval_test.cpp)
target_link_libraries(laya_eval_test PRIVATE onebit_laya nlohmann_json::nlohmann_json)
add_test(NAME laya_eval COMMAND laya_eval_test)
add_dependencies(onebit laya_eval_test)
# engine#1313 item 3: the head-only fine-tune over --dump-encoder dumps, on a synthetic checkpoint and dump (no model,
# no device). It needs torch + numpy, which the engine build does not, so a box without them skips (77).
add_python_test(laya_finetune ${CMAKE_SOURCE_DIR}/tests/laya_finetune_test.py)
if(Python3_Interpreter_FOUND)
    set_tests_properties(laya_finetune PROPERTIES SKIP_RETURN_CODE 77)
endif()
# Crafted Laya checkpoints the reader and the scorer must refuse (written at run time); runs in CI.
add_executable(laya_bounds_test tests/laya_bounds_test.cpp)
target_link_libraries(laya_bounds_test PRIVATE onebit_laya nlohmann_json::nlohmann_json)
add_test(NAME laya_bounds COMMAND laya_bounds_test)
add_executable(laya_classify_eval tests/laya_classify_eval.cpp)
target_link_libraries(laya_classify_eval PRIVATE onebit_laya nlohmann_json::nlohmann_json)
target_link_libraries(laya_gate PRIVATE onebit_laya nlohmann_json::nlohmann_json)
# Each pinned checkpoint gates against its own golden.json from the Python reference.
set(ONEBIT_LAYA_ROOT "" CACHE PATH "Root Laya checkpoint dir (model.safetensors + tokenizer/tokenizer.json)")
set(ONEBIT_LAYA_GOLDEN "" CACHE FILEPATH "golden.json for the root checkpoint")
set(ONEBIT_LAYA_TYPED_ROOT "" CACHE PATH "typed-decisions checkpoint dir")
set(ONEBIT_LAYA_TYPED_GOLDEN "" CACHE FILEPATH "golden.json for the typed-decisions checkpoint")
if(ONEBIT_LAYA_ROOT AND ONEBIT_LAYA_GOLDEN)
    add_test(NAME laya_gate_root COMMAND laya_gate ${ONEBIT_LAYA_ROOT} ${ONEBIT_LAYA_GOLDEN})
endif()
if(ONEBIT_LAYA_TYPED_ROOT AND ONEBIT_LAYA_TYPED_GOLDEN)
    add_test(NAME laya_gate_typed_decisions COMMAND laya_gate ${ONEBIT_LAYA_TYPED_ROOT} ${ONEBIT_LAYA_TYPED_GOLDEN})
endif()
# engine#3161: these five rows used to exist only when ONEBIT_LAYA_ROUTE_MODEL was set, and neither ci.yml nor a default
# configure sets it -- so the whole `--laya-models` rail ran in NO job at all, and it changed tonight with nothing testing
# it (#3130 part 2, #3155). They are registered unconditionally now (as #3162 proposed) and a checkpoint that is not
# there is a 77 skip with a reason naming the variable, the same contract serve_e2e_npu and hip_f16_audit use.
# A GENERATED checkpoint was tried (#3163) and is not possible: the loader is a whole encoder, not a head --
# laya/scorer.cpp hard-codes D=1024, NLAYER=28, UP=5248, which is 46.8 MB per encoder layer and ~1.4 GiB in total.
# The rows genuinely run where a checkpoint exists: scripts/fetch-laya.sh installs the pinned public one
# (convaiinnovations/laya; its typed-decisions/ subtree is 808 MiB), which is what a job would cache to run them.
set(ONEBIT_LAYA_ROUTE_MODEL "" CACHE PATH "Laya checkpoint dir for the per-request routing e2e test (empty: those rows skip)")
set(_laya_guard ${CMAKE_SOURCE_DIR}/tests/laya_e2e_guard.sh)
add_test(NAME laya_route_e2e COMMAND ${_laya_guard} ${CMAKE_SOURCE_DIR}/tests/laya_route_e2e.sh $<TARGET_FILE:onebit> ${ONEBIT_LAYA_ROUTE_MODEL})
# --laya-models: model auto picked per request among the table's rows (docs/laya-models.md)
add_test(NAME laya_models_e2e COMMAND ${_laya_guard} ${CMAKE_SOURCE_DIR}/tests/laya_models_e2e.sh $<TARGET_FILE:onebit> ${ONEBIT_LAYA_ROUTE_MODEL})
# `1bit route --laya-models --eval / --dump-encoder`: the table's routing measured, the head's input written
add_test(NAME laya_eval_e2e COMMAND ${_laya_guard} ${CMAKE_SOURCE_DIR}/tests/laya_eval_e2e.sh $<TARGET_FILE:onebit> ${ONEBIT_LAYA_ROUTE_MODEL})
# `1bit route --serve`, the resident form the fork calls per request (docs/laya-first.md §8).
add_test(NAME laya_route_serve COMMAND ${_laya_guard} ${CMAKE_SOURCE_DIR}/tests/laya_route_serve.sh $<TARGET_FILE:onebit> ${ONEBIT_LAYA_ROUTE_MODEL})
# One checkpoint resolution for serve --laya and 1bit route (app/laya_checkpoint.h).
add_test(NAME laya_checkpoint COMMAND ${_laya_guard} ${CMAKE_SOURCE_DIR}/tests/laya_checkpoint.sh $<TARGET_FILE:onebit> ${ONEBIT_LAYA_ROUTE_MODEL})
# engine#3350: route --serve pulls a missing checkpoint with ONEBIT_LAYA_FETCH, keeping the fetcher off its stdout
add_test(NAME laya_fetch_hook COMMAND sh ${CMAKE_SOURCE_DIR}/tests/laya_fetch_hook.sh $<TARGET_FILE:onebit>)
# the request classifier on the 200 labelled requests (RFC #186): 96.5% measured, floor 90%
if(ONEBIT_LAYA_ROUTE_MODEL)
    add_test(NAME laya_classify COMMAND laya_classify_eval ${ONEBIT_LAYA_ROUTE_MODEL}/typed-decisions
             ${CMAKE_SOURCE_DIR}/tests/laya_route_cases.json --min-accuracy 90)
    # The short/prose boundary the release-check laya-auto row depends on (engine#3355): its three probes
    # plus the one- and two-sentence explanation asks the boundary decision covers, in its own file with a
    # 100% floor. The 200-case corpus's 90% floor cannot see one case move -- the "Summarise what tides
    # are..." probe was one of the 9 prose misses and stayed under it, which is how it shipped as a FAIL
    # waiting for the laya-auto row. --per-case names the request that moved.
    add_test(NAME laya_class_boundary COMMAND laya_classify_eval ${ONEBIT_LAYA_ROUTE_MODEL}/typed-decisions
             ${CMAKE_SOURCE_DIR}/tests/laya_class_boundary_cases.json --min-accuracy 100 --per-case)
endif()
# `--pm-router laya` end to end without a GPU: the same classifier decides the class of two
# labelled requests and the engine's table decides whether the PM delegates (docs/pm.md).
add_test(NAME pm_laya_route COMMAND ${_laya_guard} ${CMAKE_SOURCE_DIR}/tests/pm_laya_route.sh $<TARGET_FILE:onebit> ${ONEBIT_LAYA_ROUTE_MODEL})
# The PM's roster measured on its own labelled cases (docs/laya-models-pm.md): the same `--eval` path
# serve takes, with a floor under it, so a class wording change that costs the table three cases is red
# and one that costs a case is not. Needs the checkpoint, so it skips like the rows above without one.
add_test(NAME laya_models_pm COMMAND ${_laya_guard} ${CMAKE_SOURCE_DIR}/tests/laya_models_pm.sh $<TARGET_FILE:onebit> ${ONEBIT_LAYA_ROUTE_MODEL})
# The roster corpus (docs/laya-pm-classes.md): 1,250 cases whose class is fixed by the artifact they
# were cut from, so the router can be measured over the five roster classes and not only the four Laya
# answers. The corpus itself is NOT in git -- 1.2 MB of JSON is not reviewable, and with its issue cache
# it put this PR's diff at 2 MB and the reviewer over its timeout (engine#3720). It is deterministic, so:
#
#   laya_pm_classes         generates the full set into a scratch dir (tests/laya_pm_classes_corpus.py),
#                           runs the corpus self-test at the full floors (>=100 a class, >=20 a split) and
#                           scores the rule layer over all five classes. SKIPS (rc 77) with a named reason
#                           when an input the harvest cannot synthesise is absent -- `plan` needs the
#                           cached issue dump, because issue bodies are not in git; LAYA_PM_CLASSES_FETCH=1
#                           fetches it with `gh` first.
#   laya_pm_classes_sample  the committed 50-case fixture (tests/data/laya_pm_classes/sample.json, 10 a
#                           class, ids and `why` from the same harvest): the invariants, at the floors that
#                           fit 50 cases (>=10 a class, >=5 a split). Always runs; no inputs.
#
# The measurement's two checkpoint passes are not rows -- they need the 808 MiB typed-decisions
# checkpoint, and docs/laya-pm-classes.md quotes them as a number, not a floor, because the set measures
# a gap rather than guarding against a change.
add_python_test(laya_pm_classes ${CMAKE_SOURCE_DIR}/tests/laya_pm_classes_corpus.py
                --root ${CMAKE_SOURCE_DIR})
set_tests_properties(laya_pm_classes PROPERTIES SKIP_RETURN_CODE 77)
add_python_test(laya_pm_classes_sample ${CMAKE_SOURCE_DIR}/tools/laya_pm_classes.py --self-test
                --cases ${CMAKE_SOURCE_DIR}/tests/data/laya_pm_classes/sample.json
                --min-per-class 10 --min-per-split 5)
add_python_test(laya_pm_preclass ${CMAKE_SOURCE_DIR}/tools/laya_pm_preclass.py --self-test)

# engine#3161: no checkpoint (the default) -> 77 with the scripts' own reason, never a green pass. A path that is
# given and wrong exits 2 from the scripts, which ctest reports as a failure, not a skip.
foreach(_laya_row laya_route_e2e laya_models_e2e laya_eval_e2e laya_route_serve laya_checkpoint pm_laya_route laya_models_pm)
    set_tests_properties(${_laya_row} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

# The registry against the reviewed not-an-alias list (docs/arch-gaps.md) and the committed pins:
# no checkouts or network. (The interpreter is found once, at :287: engine#1864.)
if(Python3_Interpreter_FOUND)
    add_test(NAME registry_gaps COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/registry_build.py --check-gaps)
    # pin the guard's firing behavior: the committed registry always passes --check-gaps, so
    # this drives gap_violations against synthetic registries to prove it still fires.
    add_test(NAME registry_gaps_fire COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/registry_gaps_test.py)
    # a pin bump that did not regenerate the registry (only the gitlinks: no checkouts)
    add_test(NAME registry_pins COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/registry_build.py --check-pins)
    # the CONTENT axis, which registry_pins above cannot see: it compares one sha and never reads the fork, so a
    # hand-edited architecture list or backend -- including `gguf_architectures.hrx`, which CMakeLists.txt compiles
    # into hrx_archs.h and `serve` refuses architectures against -- passed every PR job (engine#2698). The content
    # comes from a submodule, so this skips (77) where the fork is not checked out, like hrx_f16_narrowing_check.
    add_test(NAME registry_content COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/registry_build.py --check)
    set_tests_properties(registry_content PROPERTIES SKIP_RETURN_CODE 77)
    # engine#3212 follow-up: `--from-tarball` brought a `--self-test` whose arms are all offline (no pinned sha, no repo
    # slug, a cache entry that is not the fork's tree), and a self-test no runner names is a self-test nobody runs --
    # tool_selftest_wired_check counted it as wired through the other three rows, which is why this was easy to miss.
    add_python_test(registry_build_self ${CMAKE_SOURCE_DIR}/tools/registry_build.py --self-test)
    # engine#3340: a checked-model row states what was MEASURED, not only what a one-prompt serve check said. The
    # decode record is reviewed data copied onto the row (--annotate-decode), so this row compares two files: no
    # device, no GGUF. It fails on the checked.json that has no decode block, which is the control the tool's
    # --self-test arm pins on a scratch registry, so the check cannot be weakened into paper again.
    add_python_test(registry_decode ${CMAKE_SOURCE_DIR}/tools/registry_check.py --check-decode)
    add_python_test(registry_check_self ${CMAKE_SOURCE_DIR}/tools/registry_check.py --self-test)
    # the row's own mutant: a fake fork and a fake gitlink in a scratch repo, so the content edit that made every
    # other row green is proved to make this one red, and the no-checkout case is proved to be 77 and not 0.
    add_test(NAME registry_content_fire COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/registry_content_test.py)
    # engine#3817: the census reports a class as "unmapped" when no converter names it, and one such class on the pin
    # (`K2HorizonForCausalLM`) is converted AND served and blocked only by a missing `MODEL_ARCH_NAMES` entry in
    # gguf-py/gguf/constants.py -- whose KeyError `hf_to_gguf()` swallows with the vision projectors. This drives
    # `unnamed_converters()` over a synthetic tree, so the report cannot quietly stop reporting, and so a pin that
    # fixes the constant needs no edit here.
    add_python_test(unnamed_converters ${CMAKE_SOURCE_DIR}/tests/unnamed_converter_test.py)
    # engine#3849 item 4 / Cascade-3 S5: `architectures.json`'s optional `gguf_also` (a config-dependent converter
    # class: NemotronHForCausalLM -> nemotron_h, gguf_also [nemotron_h_moe]). Drives hf_to_gguf_also() over a
    # synthetic tree, and checks the committed file still parses in census_watch and CMake's string(JSON).
    add_python_test(registry_gguf_also ${CMAKE_SOURCE_DIR}/tests/registry_gguf_also_test.py)
    # engine#3702: the CONTENT axis above asks whether the registry still matches the PIN. This asks whether the
    # pin still matches UPSTREAM: the accepted GGUF list against a committed snapshot of llama.cpp's LLM_ARCH_NAMES
    # (registry/upstream-architectures.json), both directions, with registry/arch-drift-ack.json as the reviewed
    # boundary. Offline; --refresh-upstream is the one network mode (docs/model-coverage.md).
    add_python_test(arch_drift ${CMAKE_SOURCE_DIR}/tools/ci/arch_drift_check.py --check)
    add_python_test(arch_drift_self ${CMAKE_SOURCE_DIR}/tools/ci/arch_drift_check.py --self-test)
    # the backports this branch lands: architectures ported into the pinned fork and proved to load, which must
    # STAY in gguf_architectures.hrx. The drift comparison above cannot say that on its own -- if one slipped out
    # of the registry the ledger would grow a row and the check would still pass. Add a name here when a backport
    # lands, with its checkpoint and load evidence in docs/model-coverage.md.
    add_python_test(arch_drift_backported ${CMAKE_SOURCE_DIR}/tools/ci/arch_drift_check.py --check --require domynedge --require minicpm5_moe --require raon1)
    # engine#1745 review: pin() reads the INDEX (a staged bump) and refuses an UNMERGED index instead of returning the
    # merge base. Hermetic: a scratch git repo and a copy of the tool, git only, ~0.1 s.
    add_test(NAME registry_pin_index COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/registry_pin_index_test.py)
    # the box half of the pin watch (UNSLOTH-UD31): a box copy or a re-host that is not the pinned file, on synthetic
    # pins and files; the cases the daily pin watch stayed green through (same size other bytes, a stale cached hash)
    add_test(NAME pin_holdings COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/pin_holdings_test.py)
    # the same check where a lane actually runs it: with the bump staged and HEAD still behind, where a HEAD-only
    # read of the gitlink passed a registry recording the pin being replaced (engine#1738's post-commit failure)
    add_test(NAME registry_pins_staged COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/registry_pin_staged_test.py)
    # ModelScope as a fallback source for pinned files, against a fake mirror: a same-named file with other bytes is
    # refused, an unverified fetch never lands, a non-LFS pin is compared by its git blob id, and no request carries a token
    add_test(NAME pin_mirror COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/pin_mirror_test.py)
    # tools/hf_download.py against a fake Hub serving a 128 MiB streamed file: the bytes/hash land while the child's
    # peak RSS stays flat (33 MiB, under half the file), a .part resumes with Range and still verifies the whole file,
    # an already-verified file is not fetched again, and a sha256 mismatch exits 1 without placing anything.
    add_test(NAME hf_download COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/hf_download_test.py)
    # the 1.9 measurement tool's own paths, on synthetic packs: the "trying next" line it shipped broken (its
    # only real pair verified on the first candidate, so the line never ran) and the residual tolerance it
    # accepts and refuses at. Fixtures are ~200 KB each and built from the rule, so they can be wrong on purpose.
    add_test(NAME fconst19_measure COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/fconst19_measure_test.py)
    # The 1.9 tail-head tool (engine#1693/#1740): its geometry, its decoder against the vendor golden tile, and the
    # three refusals a real pack needed -- a block-32 head refused by name, an untied head given no false oracle, the
    # trailing zeros counted. It was never registered, so nothing ran it after #1710.
    add_test(NAME q4nx_tail_head COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/q4nx_tail_head_test.py)
    # Without onnx its two refusal arms cannot run: it exits 77, so ctest shows SKIPPED rather than a pass (#1747 review).
    set_tests_properties(q4nx_tail_head PROPERTIES SKIP_RETURN_CODE 77)
    # A member declared in npu/forward/include/q4nx_forward.h and never defined keeps `main` green while a full
    # `cmake --build` fails at link time (engine#1573: the 3-argument step_batch_embeds).  CI cannot catch it --
    # .github/workflows/ci.yml builds `--target onebit` only, because a full build wants the private NPU runtime --
    # and `-fsyntax-only` cannot see a link-time fact.  This pairs the two lists by (name, arity): device-free, no
    # runtime, no build, milliseconds.
    add_test(NAME npu_decl_check
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/ci/npu_decl_check.py --check --root ${CMAKE_SOURCE_DIR})
    add_test(NAME npu_decl_check_self
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/ci/npu_decl_check.py --self-test)
    # engine#2057: no fopen(..., "w"/"a") or std::ofstream in the tree without a stated reason -- CodeQL's
    # world-writable class, kept fixed by a check rather than by the next scan. std::ofstream is a ratchet:
    # tools/ci/file_create_baseline.txt lists the sites that predate it. Source text only: no build, no device.
    add_test(NAME file_create_check
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/ci/file_create_check.py --check --root ${CMAKE_SOURCE_DIR})
    add_test(NAME file_create_check_self
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/ci/file_create_check.py --self-test)
    # the new-model watcher's alert contract (offline: synthetic batches against the
    # committed registry, plus FastFlowLM's org listing and releases from the recorded
    # payloads under tests/fixtures/fflm/ — engine #588), so a regression cannot leave the
    # daily alert permanently green.
    add_test(NAME census_watch COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/census_watch_test.py)
    # The day-0 watch (docs/day0-support.md, S1) routes work: `alias` is a one-file converter PR, `new-arch` is a
    # port. A rule change one character too loose would answer runs-as-is for a class the pin does not map and
    # quietly tell the porting lane there is nothing to do, so the verdict contract is pinned offline against the
    # recorded 7 days (tests/fixtures/day0/replay-7d.json), including Qwen4 -> alias -> qwen4exp.
    add_python_test(day0_watch ${CMAKE_SOURCE_DIR}/tools/day0_watch.py --self-test)
    add_python_test(day0_watch_contract ${CMAKE_SOURCE_DIR}/tests/day0_watch_test.py)
    # engine#2710: the WATCHER is tested above; the issue EXCERPT that carries its findings is shell in
    # .github/workflows/census-watch.yml, and it is capped at 40 lines, so which lines fill it decides whether the
    # issue says anything. Runs the workflow's own block against a log of the 11-16 13:00Z shape.
    add_test(NAME census_watch_excerpt COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/census_watch_excerpt_test.py)
    set_tests_properties(census_watch_excerpt PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    # engine#2846: the alert job computed an `alert` output and nothing read it, so a QUIET scheduled run still filed
    # a "coverage breach" whose excerpt held no finding. This runs the job's own `run:` block with a stub `gh` and
    # asserts the three states: quiet files nothing, an alert files one coverage issue, a failed watch still files.
    # Hermetic -- no network, no token, ~0.2 s -- and it fails on the version that shipped.
    add_test(NAME census_alert_job COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/census_alert_job_test.py)
    set_tests_properties(census_alert_job PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    # engine#2848: `tools/ci/fork_ctest_known_fail.sh` shipped with none of its paths armed -- the body verified
    # them by hand, and the two `cannot tell` paths are exactly what decides whether a PR is red. Nine assertions
    # over six fixtures (no opt-in, tool absent, no build tree, no git in ROOT, submodule absent, submodule stale),
    # all upstream of the suite, so the test never runs ctest. It also catches the shebang: an `sh` script is run as
    # an executable here, which is how the python3 shebang it shipped with reads as a SyntaxError.
    # engine#2912 added the states past that point, on a stub `ctest`: rows that printed the fork's no-device line
    # fail the row in their own column (1), or skip it (77) where a box may have no device; never 0.
    add_test(NAME fork_ctest_row COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/fork_ctest_row_test.py)
    set_tests_properties(fork_ctest_row PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    # engine#3848 / P2 (#4356): the out-of-tree backend registration is one line in two files, and both halves of it
    # fail silently -- a path that never calls it prints a roster with no HRX0 (the probe did, while serve did not),
    # and a call placed before `llama_backend_init()` suppresses the CPU backend instead. Source-only, no compiler
    # and no device, ~5 ms; three fixtures (call before init, no call, comment-only mention) must fail.
    add_test(NAME llama_backends_order COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/llama_backends_order_test.py)
    set_tests_properties(llama_backends_order PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

    # Source-only, no build and no device, ~0.1 s: a warm-up is a POST the server makes to itself, so a path it never
    # registered 404s and a field its parser never reads runs at the default limit -- and neither shows up on stdout
    # anyone greps. engine#2853: `/completion` was that path for two warm-ups until #2855 registered it;
    # engine#2884: their `n_predict` was that field until #2887 taught the parser the alias. The route table and the
    # warm-up list are two literals in app/serve.cpp, so this fails when they disagree.
    #
    # One file, not two: `warmup_route_check.py` (#2883) checked the same route half with raw-string route support,
    # which `serve_routes_check.py` now carries with arms (a regex route, and srv.Get), so the second check and its
    # row are gone rather than kept in step by hand.
    add_python_test(tool_selftest_serve_routes ${CMAKE_SOURCE_DIR}/tools/ci/serve_routes_check.py --self-test)
    # Hermetic (--self-test over fixtures): every FA decode-split expectation must name a readable matcher
    # and carry the padded fixture plus the storage guard. Source only, no device. tests_referenced wants a runner.
    add_test(NAME fa_split_expectation_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/ci/fa_split_expectation_check.py --self-test)
    set_tests_properties(fa_split_expectation_check PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    # engine#2925: the row above runs `--self-test`, which proves the tool's fixtures -- so the invariant the tool was
    # written for ("every decode-split expectation has the padded fixture AND the matcher compares storage against the
    # padded capacity") was evaluated nowhere on main. This is the real check. `--root` is the FORK, not the engine
    # tree: both paths it joins are fork-relative (`tests/hrx-ops-test.cpp`, `ggml/src/ggml-hrx/.../dispatch-flash-
    # attention.cpp`), and at the engine root it answers `cannot tell`. CI checks the fork out (ci.yml:110), so this row
    # runs there; a lane without the submodule gets the tool's `cannot tell` as a red row, which is the same stance
    # submodule_pin_check takes and is why no skip code is registered here.
    add_test(NAME fa_split_expectation COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_SOURCE_DIR}/tools/ci/fa_split_expectation_check.py --check
             --root ${CMAKE_SOURCE_DIR}/third_party/llama.cpp)
    set_tests_properties(fa_split_expectation PROPERTIES WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    add_test(NAME serve_warmup_routes COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/ci/serve_routes_check.py ${CMAKE_SOURCE_DIR})
    # an installed package must find its libraries beside itself: the 2026-11-08 incident's rule, from
    # the installed side that no release gate can reach (engine #1411). Skips without patchelf/readelf.
    add_test(NAME installed_rpath COMMAND bash ${CMAKE_SOURCE_DIR}/tests/installed_rpath_test.sh)
    # engine#2667 left the file unreachable from CI: it exits 77 without patchelf, and `exit 0` made that a PASS
    # (ci.yml installs no patchelf), so a red sweep read green. 77 is the house SKIP and is reported as one.
    set_tests_properties(installed_rpath PROPERTIES SKIP_RETURN_CODE 77)
    # engine#1411 decision: the sweep's LIVE count by what it resolves THROUGH -- a build tree fails (the
    # tree going away stops the package starting), a declared SDK warns (it is a dependency, and making
    # the package $ORIGIN-only would vendor a second libomp and ship an untested artifact), and an
    # unclassified absolute path fails, because "I do not know what that is" may not pass a gate.
    add_test(NAME installed_rpath_kind_self
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/check-installed-rpath.py --self-test)
    # every scheduled bump workflow must report its own failure (engine #665): bump-hrx froze its
    # pin while going red every day unnoticed. The step is driven against a stubbed gh, with and
    # without an open issue.
    add_test(NAME bump_workflow_report COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/bump_workflow_report_test.py)
    # every workflow's `run:` must parse, and the pin bump step must open one PR per moved repo while a
    # repo that went upstream stays a human decision: the step shipped with an unterminated quote that
    # nothing executed until a pin moved, i.e. until its first scheduled run (engine #1148)
    add_test(NAME workflow_shell COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/workflow_shell_test.py)
    # BACKLOG 12-15 (pi-recut): on a pin PR hrx_build's device rows died at the 90-min box-hold wait behind the PR's
    # own hw_gate (2700 s tickets); the ctest step now waits for this PR's hw-gate run before taking the ticket. Driven
    # against a stubbed gh: live runs -> waits; none live -> immediate; gh missing/failing -> fail-open.
    add_test(NAME hrx_build_gate_order COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/hrx_build_gate_order_test.py)
    # BACKLOG 12-15 (pi-npuload): hw-gate prints the commit and base parent it tests and warns when the checkout's
    # scripts/hw-gate.sh differs from origin/main's (a re-run/label run tests GitHub's cached merge ref, #4452)
    add_test(NAME hw_gate_stale_script COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/hw_gate_stale_script_test.py)
    # engine#1070: every configured test that starts a server holds RESOURCE_LOCK route_ports, so
    # the list at the end of this file cannot drift away from the tests it protects. Reads the
    # configured test list (ctest -N --show-only=json-v1); no device, no model, no build products.
add_test(NAME route_port_lock COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/route_port_lock_test.py ${CMAKE_CTEST_COMMAND} ${CMAKE_BINARY_DIR})

    # a Q4NX directory's chunk layout (engine #587): synthetic containers, so the check a
    # published FastFlowLM model goes through is proved to fire without the model at hand.
    add_test(NAME q4nx_dir_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/check_q4nx_dir.py --self-test)
    # engine#1443: "carries HIP code objects" is an ELF e_machine, not a bundle-header string
    add_test(NAME code_objects COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/code_objects_test.py)
    add_test(NAME trit_embed_pack COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/trit_embed_pack_test.py)
    # the FFN row/block sparsity measurements (docs/npu.md, "FFN row sparsity"): a synthetic GGUF and
    # a synthetic capture, so the byte budget and the capture arithmetic are gated without a model
    add_test(NAME ffn_sparsity COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tools/ffn_sparsity.py --self-test)
    # the HRX hardware gate's judges (docs/hw-gate.md) against a fake server and synthetic logs;
    # the gate itself needs the GPU and runs on Strix Halo (.github/workflows/hw-gate.yml)
    add_test(NAME hw_gate_judges COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/hw_gate_test.py)
    # engine#1781: the comparator behind NPU_BATCH_CHECK, host-only (no model, no device, no runtime):
    # the batched verify pass is compared row for row against the sequential one, bitwise.
    add_test(NAME q4nx_pb16i COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/q4nx_pb16i_test.py)
    # The padded-grid read (engine#1097/#1110): tools/q4nx_diff.py decode reads a container whose weight sits on a
    # WIDER tile grid than the model's dimensions (the FastFlowLM repack pads intermediate_size to 512 columns, IM
    # 8960 -> 9216) instead of reporting it as an unreadable reshape.  Pure python + numpy, no model, no device.
    add_test(NAME q4nx_diff_grid COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/q4nx_diff_grid_test.py)
    # The pooled per-depth live-vs-offline verdict (tools/mtp_depth_pool.py): the brief's "within 2 pp at every
    # depth" is judged on 8 prompts x 64 tokens POOLED, which is two or three npu-hold tickets of <= 3 min, and
    # pooling those logs by eye produced two wrong numbers in this lane.  Fixture tickets only -- no model, no
    # device; the recorded 8x64 window is the tool's known-answer check and is run by hand with --selftest.
    add_test(NAME mtp_depth_pool COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/mtp_depth_pool_test.py)

    # The speculative-decoding harness for AMD's draft models (docs/amd-drafters.md): the acceptance measurement is against
    # a live llama-server, which CI cannot start, so the test covers the part that is wrong silently -- the accepted-prefix
    # rule, the two units printed side by side, and the refusal when no server answers.
    add_test(NAME spec_decode_acceptance COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_SOURCE_DIR}/tests/spec_decode_acceptance_test.py)

    # Declared-vs-defined guard for the forward classes (engine#1575): CI links only --target onebit, so a declaration with no
    # definition is invisible until a target that odr-uses it is linked -- and the NPU targets cannot be linked in CI at all.
    # Arity-aware on purpose: the defect that motivated it was a three-argument overload declared while only the four-argument
    # one had a body (#1573, fixed by #1574).
    add_test(NAME declared_vs_defined COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_SOURCE_DIR}/tests/declared_vs_defined_test.py)
    # The AXB35-02 xHCI keepawake check (docs/axb35-usb-ports.md, engine#823): board-specific, so the test builds fake sysfs
    # trees and asserts each verdict -- including "NOT THIS BOARD", which is what CI will get from the real /sys run and must
    # never be reported as a pass for the board.
    add_test(NAME xhci_keepawake_check COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_SOURCE_DIR}/tests/xhci_keepawake_check_test.py)

    # The OGA probe's ticket guard (engine#1371): a fake token file naming an ancestor's pid is the positive case, and the two
    # argv-based versions this replaced could never match a bash-script helper at all.
    add_test(NAME oga_pack_probe COMMAND ${Python3_EXECUTABLE}
             ${CMAKE_SOURCE_DIR}/tests/oga_pack_probe_test.py)
    # docs/npu-leaderboard.md is generated by tools/npu_leaderboard.py from bench/npu-leaderboard/*.json and says
    # "edit the records, not this file", but nothing regenerated it: a record could change and the page would keep
    # the old table, still reading as measured.  This regenerates into a temp file and fails on any difference, and
    # it self-checks the comparison with a one-value change so a comparator that always passed cannot look the same.
    # Pure python, no model, no device, no network.
    add_test(NAME npu_leaderboard COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/npu_leaderboard_test.py)
    # An accuracy figure is the easiest number here to produce wrongly and the hardest to notice (tools/gsm8k_eval.py):
    # a scorer that reads the wrong number out of a completion, or that counts a completion cut off by the token
    # budget as a clean miss, still prints a plausible percentage.  This drives the extractor, the gold normaliser and
    # the whole run loop against canned completions, and re-derives the summary from the written transcript.  Stdlib
    # only, with no route, no socket, no dataset fetch and no device.
    add_test(NAME gsm8k_eval COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gsm8k_eval_test.py)
    # engine#1808's integer host arm is pinned inside tests/npu_pack_test.cpp (ctest npu_pack): that binary is
    # already built by ci.yml, and a new ctest target would need a `.github/workflows/ci.yml` edit, which this
    # lane's token cannot push (the OAuth app has no `workflow` scope) -- the ci_targets check caught exactly
    # that, with both failures ("ci_targets" and "npu_host_gemm_i8 Not Run").
    # The repack's tile-order claim (engine#1110): `npu_plan.py` writes container.tile_order=engine-1 for every
    # plan, so the load-time guard (#1130) is green on a container whose TILES are another order.  This pins the
    # mapping from q4nx_diff's verdict to (stamp value, fatal), stdlib only: no model, no numpy, no device.
    add_test(NAME repack_tile_order COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/repack_tile_order_test.py)
    # The M-split ceiling (engine#754): tools/split_ceiling.py turns two measured rates into the optimum NPU
    # share, the per-GEMM ceiling and the end-to-end factor, and this pins it to the three iGPU states
    # docs/hetero-prefill.md records (40.7 TFLOP/s, the engine#782 regression, post-#782) so the arithmetic
    # cannot drift from the page.  Stdlib only: no model, no device.
    add_test(NAME split_ceiling COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/split_ceiling_test.py)
    # The same gate end to end (engine#1110 review): a synthetic one-tensor GGUF and a synthetic container whose
    # only tensor is named for another layer, so nothing is comparable -- the pair that used to read as a match --
    # plus the same bytes under the mapped name, which must be compared and refused.  numpy + gguf-py, no model.
    add_test(NAME tile_check_no_shared_tensor
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/tile_check_no_shared_tensor_test.py)
    set_tests_properties(tile_check_no_shared_tensor PROPERTIES SKIP_RETURN_CODE 77)   # 77 without numpy/gguf (named reason)
    # The offline half (engine#1110): a container whose q4_1 TILE ORDER is foreign has no metadata signature at
    # all -- same chunk kind, same bytes, same names -- so the fixture encodes one known weight in the engine's
    # order and in the foreign one and requires check_q4nx_dir.py --against to accept the first and refuse the
    # second by name.  numpy + gguf-py, no model, no device.
    add_test(NAME check_q4nx_tile_order
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/check_q4nx_tile_order_test.py)
    # backlog 12-11: the fixture needs the pinned fork's gguf-py and numpy; on a bare venv it is a skip, not a
    # regression. The test exits 77 with the reason before it imports either -- and the row SUPPLIES gguf-py on
    # PYTHONPATH, so CI runs it for real instead of skipping everywhere (#4278; without the ENVIRONMENT, a 77 on
    # every box would make the row look green while testing nothing).
    set_tests_properties(check_q4nx_tile_order PROPERTIES
                         SKIP_RETURN_CODE 77
                         ENVIRONMENT "PYTHONPATH=${CMAKE_SOURCE_DIR}/third_party/llama.cpp/gguf-py")
    # The other half of that gate: the plan's container.tile_order is a measurement read from the repack's
    # stamp, not a constant -- a plan written for a directory the repack refused would hand the loader the
    # one value it accepts, undoing that refusal.  Stdlib only: no model, no numpy, no device.
    add_test(NAME npu_plan_tile_order COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/npu_plan_tile_order_test.py)
    # tools/onebp_import.py is a refusal now: 1BP was retired 29 Nov 2026 (models are GGUF or Loom
    # packages, docs/serve.md) and the converter had no input and no reader left. The ROW stays, and the
    # test with it, and that is not sentiment: tools/ci/registration_loss_check.py reads a registration
    # that disappears as a deletion the merge will honour, and it has no way to be told one was intended
    # -- the file is append-ordered and shared, so a vanishing row is also how another lane's row gets
    # eaten. The tool's subject is now the retirement itself: it refuses by name, with the way out.
    add_test(NAME onebp_import
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/onebp_import_test.py)
    # the t2 chunk kind (docs/npu.md "The t2 chunk kind"): synthetic only, because the real-model
    # leg needs 14 GB of Bonsai-2 images. Run tests/q4nx_t2_test.py without --no-model for the gate.
    add_test(NAME q4nx_t2 COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/q4nx_t2_test.py --no-model)
    # the 2-bit ternary stream the XDNA decode kernel reads (tools/q4nx_t2s.py): the expansion it derives
    # must reproduce the pb16i image's own int4 code bytes, block for block. Synthetic weights only -- the
    # real-image leg is the same check on 14 GB of Bonsai-2 images and is run by hand.
    add_test(NAME q4nx_t2s COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/q4nx_t2s_test.py)
    # the acceptance gate for a t2 consumer (docs/npu.md, "Gating a t2 target"): the pinned
    # accumulation order, bit for bit -- it accepts the oracle and refuses four near-misses
    # (float64 accumulation, a reversed group order, a one-bit change, a short dump).  numpy only;
    # the real-tensor leg needs --tensor/--dump and runs by hand.  engine #804.
    add_test(NAME npu_t2_target_gate
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/npu_t2_target_gate.py --quiet)
    # the safetensors -> Q4NX converter and the d3 readout head it packs (engine #653): every
    # fixture is synthesised, so this needs numpy and nothing else — no gguf-py, no model, no
    # device, no download.
    add_test(NAME safetensors_to_q4nx
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/safetensors_to_q4nx_test.py)
    # AMD Quark int4 -> Q4NX with Quark's own codes (tools/quark_to_q4nx.py): synthetic parts, numpy only.
    # Pins the exact int4 map, the uint4 refusal (the bf16 zero rounds) and "no Quark linear" refusing.
    add_test(NAME quark_to_q4nx
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/quark_to_q4nx_test.py)
endif()

# The d3 readout head loader (npu/decision.h): two files and the arithmetic on a hidden vector, so
# it runs with no model, no backbone and no device.
add_executable(decision_test tests/decision_test.cpp)
target_include_directories(decision_test PRIVATE ${CMAKE_SOURCE_DIR}/npu)
target_link_libraries(decision_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME decision_head COMMAND decision_test)
# .github/workflows/ci.yml builds a named list of targets and ctest runs whatever binaries exist, so a
# test whose target is not in that list reports "Not Run" and never executes (the #635 trap). Building
# decision_test as a dependency of a listed target keeps its row live without a workflow edit, which
# this lane's token cannot make.
add_dependencies(npu_sampling_test decision_test)

# Where a downloaded pack's `location` may point (npu/path_guard.h, engine-ghas). This is the test for the
# path-injection fix in npu/pack_import.cpp / npu/audio_exec.cpp: the guard is a header, so the target has no
# libraries to link and builds in a second.
add_executable(pack_path_guard_test tests/pack_path_guard_test.cpp)
target_include_directories(pack_path_guard_test PRIVATE ${CMAKE_SOURCE_DIR}/npu)
add_test(NAME pack_path_guard COMMAND pack_path_guard_test)
# Same reason as decision_test: ci.yml builds a named list of targets, and a test whose target is not built
# reports "Not Run" and never executes (#635).
add_dependencies(npu_sampling_test pack_path_guard_test)

# The d3 question/answer contract, byte-compared against fixtures generated by the PACK'S own
# d3_format.py (tests/golden/systemone/prompts.json): no device, no model, no network.
add_executable(systemone_test tests/systemone_test.cpp)
target_include_directories(systemone_test PRIVATE ${CMAKE_SOURCE_DIR}/npu)
target_link_libraries(systemone_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME systemone_contract
         COMMAND systemone_test ${CMAKE_SOURCE_DIR}/tests/golden/systemone/prompts.json)
# Same reason as decision_test: ci.yml builds a named list of targets, and a test whose target is not
# built reports "Not Run" and silently never executes (#635). This lane's token cannot edit the
# workflow, so the binary is built from a listed target until someone with workflow scope adds it.
add_dependencies(npu_sampling_test systemone_test)

# The HTTP half of the same contract (app/npu_systemone.h): the request envelope, the chat-template
# wrapper around the user turn and the reply shape. Still no device, no model, no network.
add_executable(systemone_route_test tests/systemone_route_test.cpp)
target_include_directories(systemone_route_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_SOURCE_DIR}/npu)
target_link_libraries(systemone_route_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME systemone_route
         COMMAND systemone_route_test ${CMAKE_SOURCE_DIR}/tests/golden/systemone/prompts.json)
# Same reason as decision_test and systemone_test: ci.yml builds a named list of targets, so a test
# whose target is not built reports "Not Run" and silently never executes (#635). This lane's token
# cannot edit the workflow.
add_dependencies(npu_sampling_test systemone_route_test)

# The Qwen3-lane chat prompt of `1bit forward-serve` (app/npu_chatml.h): `chat_template_kwargs.enable_thinking`
# and the bytes it produces, which is the half of issue #832 a test can pin without a model.
add_executable(npu_chatml_test tests/npu_chatml_test.cpp)
target_include_directories(npu_chatml_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_SOURCE_DIR}/npu)
target_link_libraries(npu_chatml_test PRIVATE onebit_npu nlohmann_json::nlohmann_json)
# The #963 rows read the two fixtures: a tokenizer with ChatML anchors (served) and one without (refused).
add_test(NAME npu_chatml COMMAND npu_chatml_test ${CMAKE_SOURCE_DIR}/tests/data/tokenizer_chatml.json
                                          ${CMAKE_SOURCE_DIR}/tests/data/tokenizer_linear.json)
# Same reason as the other device-free tests: ci.yml builds a named list of targets, so a test whose
# target is not built reports "Not Run" (#635). This lane's token cannot edit the workflow.
add_dependencies(npu_sampling_test npu_chatml_test)

# The container's own chat template rendered (app/npu_template.h, engine #963 option 2): the golden rows are
# Jinja2 3.1.6's own renders of the fixtures' templates, so the assertion is a comparison against an oracle
# that is not this code. Device-free.  Without the renderer (ONEBIT_JINJA=OFF) the two fixture rows cannot
# pass, so the test says so in its first line rather than skipping quietly.
add_executable(npu_template_test tests/npu_template_test.cpp)
# app/template_pin.h includes the pins compiled in from config/template-pins.json (the same read the
# load line does), which CMake writes into the build's generated/ at configure time.
target_include_directories(npu_template_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_SOURCE_DIR}/npu
                            ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(npu_template_test PRIVATE onebit_npu nlohmann_json::nlohmann_json)
if(ONEBIT_JINJA)
    target_link_libraries(npu_template_test PRIVATE onebit_jinja)
    target_compile_definitions(npu_template_test PRIVATE ONEBIT_JINJA=1)
    add_test(NAME npu_template
             COMMAND npu_template_test ${CMAKE_SOURCE_DIR}/tests/data/templates/qwen3_flm.json
                                       ${CMAKE_SOURCE_DIR}/tests/data/templates/zr1.json
                                       ${CMAKE_SOURCE_DIR}/tests/data/templates/gemma4.json
                                       ${CMAKE_SOURCE_DIR}/tests/data/templates/qwen3.json
                                       ${CMAKE_SOURCE_DIR}/tests/data/templates/glm53_flash.json
                                       --tokenizer ${CMAKE_SOURCE_DIR}/tests/data/tokenizer_chatml.json)
else()
    add_test(NAME npu_template COMMAND npu_template_test --no-renderer)
    set_tests_properties(npu_template PROPERTIES SKIP_RETURN_CODE 77)
endif()

# registry/sampling-defaults.json source vectors (shared source-fix spec
# ~/briefs/SOURCE-FIX-TESTS.md §3C): the authors' sampling blocks are asserted through the
# production resolver and the official Qwen3-8B template prompt is rendered through
# app/npu_template.h. Device-free; ONEBIT_JINJA=OFF reports skip 77 (the prompt render is the
# only part needing the renderer).
add_executable(sampling_source_vectors_test tests/sampling_source_vectors_test.cpp)
target_include_directories(sampling_source_vectors_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_SOURCE_DIR}/npu
                            ${CMAKE_SOURCE_DIR}/npu/forward/include ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(sampling_source_vectors_test PRIVATE onebit_npu nlohmann_json::nlohmann_json)
if(ONEBIT_JINJA)
    target_link_libraries(sampling_source_vectors_test PRIVATE onebit_jinja)
    target_compile_definitions(sampling_source_vectors_test PRIVATE ONEBIT_JINJA=1)
endif()
add_test(NAME sampling_source_vectors
         COMMAND sampling_source_vectors_test ${CMAKE_SOURCE_DIR}/tests/data/source_vectors/sampling-defaults/families.json)
set_tests_properties(sampling_source_vectors PROPERTIES SKIP_RETURN_CODE 77)
add_dependencies(onebit sampling_source_vectors_test)
# The DeepSeek-V4 prompt encoding against deepseek-ai's own test vectors (app/chat_template_override.h): the template
# serve compiles in, rendered by the fork's Jinja engine, against their vectors 1 and 2 and goldens their encoder wrote
# (tests/data/deepseek4, regen.py). The route row renders the template serve's plan really hands the child for a
# deepseek4 GGUF, so it is red wherever the child would still get the GGUF's own. Device-free.
# deepseek-ai's tokenizer.json for the token-id half of the deepseek4 rows, kept packed in the tree
# (tests/data/deepseek4/tokenizer.tar.xz, 1.3 MB for 6.4 MB) and unpacked into the build tree here
set(ONEBIT_DS4_TOKENIZER_DIR ${CMAKE_BINARY_DIR}/test-data/deepseek4)
file(ARCHIVE_EXTRACT INPUT ${CMAKE_SOURCE_DIR}/tests/data/deepseek4/tokenizer.tar.xz DESTINATION ${ONEBIT_DS4_TOKENIZER_DIR})
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/data/deepseek4/tokenizer.tar.xz)
add_executable(deepseek4_template_test tests/deepseek4_template_test.cpp)
target_include_directories(deepseek4_template_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_SOURCE_DIR}/npu
                            ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(deepseek4_template_test PRIVATE onebit_npu nlohmann_json::nlohmann_json)
if(ONEBIT_JINJA)
    target_link_libraries(deepseek4_template_test PRIVATE onebit_jinja)
    target_compile_definitions(deepseek4_template_test PRIVATE ONEBIT_JINJA=1)
    add_test(NAME deepseek4_template
             COMMAND deepseek4_template_test --builtin --data ${CMAKE_SOURCE_DIR}/tests/data/deepseek4
                     --tokenizer ${ONEBIT_DS4_TOKENIZER_DIR}/tokenizer.json)
    add_test(NAME deepseek4_template_route
             COMMAND ${CMAKE_SOURCE_DIR}/tests/deepseek4_template_route.sh $<TARGET_FILE:onebit>
                     $<TARGET_FILE:deepseek4_template_test> ${CMAKE_SOURCE_DIR}/tests/data/deepseek4
                     ${ONEBIT_DS4_TOKENIZER_DIR}/tokenizer.json)
    set_tests_properties(deepseek4_template_route PROPERTIES SKIP_RETURN_CODE 77)
else()
    add_test(NAME deepseek4_template COMMAND deepseek4_template_test --no-renderer)
    set_tests_properties(deepseek4_template PROPERTIES SKIP_RETURN_CODE 77)
endif()
# The Muse-Glimmer ATEM chat template against its authors' official template and rendered vectors
# (app/chat_template_override.h, tests/data/muse-glimmer): the two published GGUF rows embed stale templates
# (unsloth lacks response_format and the Reasoning effort -> Reasoning strength normalisation; ggml-org lacks
# response_format), so serve hands the llama-server child the authors' 10,621 B template. The route row renders the
# template serve's plan really hands the child for both row GGUFs, so it is red wherever the child still gets a stale
# one. Device-free.
add_executable(muse_glimmer_template_test tests/muse_glimmer_template_test.cpp)
target_include_directories(muse_glimmer_template_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_SOURCE_DIR}/npu
                            ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(muse_glimmer_template_test PRIVATE onebit_npu nlohmann_json::nlohmann_json)
if(ONEBIT_JINJA)
    target_link_libraries(muse_glimmer_template_test PRIVATE onebit_jinja)
    target_compile_definitions(muse_glimmer_template_test PRIVATE ONEBIT_JINJA=1)
    add_test(NAME muse_glimmer_template
             COMMAND muse_glimmer_template_test --builtin --data ${CMAKE_SOURCE_DIR}/tests/data/muse-glimmer)
    add_test(NAME muse_glimmer_template_route
             COMMAND ${CMAKE_SOURCE_DIR}/tests/muse_glimmer_template_route.sh $<TARGET_FILE:onebit>
                     $<TARGET_FILE:muse_glimmer_template_test> ${CMAKE_SOURCE_DIR}/tests/data/muse-glimmer)
    set_tests_properties(muse_glimmer_template_route PROPERTIES SKIP_RETURN_CODE 77)
else()
    add_test(NAME muse_glimmer_template COMMAND muse_glimmer_template_test --no-renderer)
    set_tests_properties(muse_glimmer_template PROPERTIES SKIP_RETURN_CODE 77)
endif()

# `1bit unified`'s wait for the single NPU (app/npu_queue.h, engine#1024): bounded, and a queued request says so
# instead of leaving a stream silent past the proxy's no-data timer. Device-free.
add_executable(npu_queue_test tests/npu_queue_test.cpp)
target_include_directories(npu_queue_test PRIVATE ${CMAKE_SOURCE_DIR}/app)
add_test(NAME npu_queue COMMAND npu_queue_test)
# Same reason as the other device-free tests: ci.yml builds a named list of targets, so a test whose
# target is not built reports "Not Run" (#635). This lane's token cannot edit the workflow.
add_dependencies(npu_sampling_test npu_queue_test)

# 1-bit sentence embeddings (engine#1311): the container the importer writes and the encoder that reads it.
# Device-free on a tiny fixture -- the real model's gate (min cosine 0.9997 vs the reference on 1,000
# sentences) needs the 17.9 MB container the importer writes (the source safetensors is 13.9 MB) and stays
# a measured row in the PR.
add_executable(embed_model_test tests/embed_model_test.cpp app/embed_model.cpp)
# engine#1956: the Q4NX container cache's sweep, driven on a synthetic cache (bound, LRU order, the entry just written, the
# age window, and the disabled case). Listed explicitly like the other app/ units so the test needs no `onebit`.
add_executable(q4nx_cache_test tests/q4nx_cache_test.cpp app/q4nx_cache.cpp)
target_include_directories(q4nx_cache_test PRIVATE app)
target_link_libraries(q4nx_cache_test PRIVATE onebit_q4nx_cache)
add_test(NAME q4nx_cache COMMAND q4nx_cache_test)
# engine#1956 review: an `add_test` whose target ci.yml never builds never runs in CI -- the documented route, no workflow edit.
add_dependencies(onebit q4nx_cache_test)
target_include_directories(embed_model_test PRIVATE ${CMAKE_SOURCE_DIR}/app)
target_link_libraries(embed_model_test PRIVATE nlohmann_json::nlohmann_json)
target_compile_definitions(embed_model_test PRIVATE SRC_DIR="${CMAKE_SOURCE_DIR}")
add_test(NAME embed_model COMMAND embed_model_test)
# The WordPiece pipeline an embedding model's ids depend on (cleaning, lowercase, accents, punctuation, CJK,
# "##" continuations, [CLS]/[SEP], truncation). Device-free.
add_executable(embed_wordpiece_test tests/embed_wordpiece_test.cpp)
target_include_directories(embed_wordpiece_test PRIVATE ${CMAKE_SOURCE_DIR}/app)
add_test(NAME embed_wordpiece COMMAND embed_wordpiece_test)
add_dependencies(npu_sampling_test embed_model_test)
add_dependencies(npu_sampling_test embed_wordpiece_test)

# `forward-serve`'s /v1/completions prompt as text or as the caller's exact token ids (app/npu_prompt_ids.h):
# the acceptance rules and the refusals that keep an out-of-vocabulary id from reaching the embedding
# lookup.  Device-free, model-free.
add_executable(npu_prompt_ids_test tests/npu_prompt_ids_test.cpp)
target_include_directories(npu_prompt_ids_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_SOURCE_DIR}/npu)
target_link_libraries(npu_prompt_ids_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME npu_prompt_ids COMMAND npu_prompt_ids_test)
# Same reason as the other device-free tests: ci.yml builds a named list of targets, so a test whose
# target is not built reports "Not Run" (#635). This lane's token cannot edit the workflow.
add_dependencies(npu_sampling_test npu_prompt_ids_test)

# The ids that end a generation are a list, not an integer (app/npu_stop_tokens.h, engine#1044): a
# Llama-3.2 container declares eos_token_id [128001, 128008, 128009] and forward-serve read that key as
# one integer, so 128009 was served as text with finish_reason "length".
add_executable(npu_stop_tokens_test tests/npu_stop_tokens_test.cpp)
target_include_directories(npu_stop_tokens_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_SOURCE_DIR}/npu)
target_link_libraries(npu_stop_tokens_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME npu_stop_tokens COMMAND npu_stop_tokens_test)
add_dependencies(npu_sampling_test npu_stop_tokens_test)

# The hand-off between the thread that generates a streamed reply and the one that writes it (app/stream_bridge.h,
# engine#1785: the NPU route sent every frame after the generation ended). Two threads and a clock; no device.
add_executable(stream_bridge_test tests/stream_bridge_test.cpp)
target_include_directories(stream_bridge_test PRIVATE ${CMAKE_SOURCE_DIR}/app)
target_link_libraries(stream_bridge_test PRIVATE Threads::Threads)
add_test(NAME stream_bridge COMMAND stream_bridge_test)
add_dependencies(npu_sampling_test stream_bridge_test)

# The plan.json loader (npu/plan/plan.h, engine #799 P1): schema, refusals and the decision fields that
# replaced the filename probes.  No model, no container, no device.
add_executable(npu_elf_args_test tests/npu_elf_args_test.c npu/forward/src/q4nx_pack.c npu/forward/src/q4nx_dequant.c)
target_include_directories(npu_elf_args_test PRIVATE npu/forward/include)
target_link_libraries(npu_elf_args_test PRIVATE m)
add_test(NAME npu_elf_args COMMAND npu_elf_args_test)
# Every op a plan may name must ship a host reference with known answers, and the test walks the table
# (engine#799): an op without one is named by op_coverage() and asserted here, so the gap is a decision in
# the test rather than an omission.  Host-only, no model, no device.
add_executable(npu_plan_op_reference_test tests/npu_plan_op_reference.cpp npu/plan/op_registry.cpp)
target_include_directories(npu_plan_op_reference_test PRIVATE ${CMAKE_SOURCE_DIR}/npu)
add_test(NAME npu_plan_op_reference COMMAND npu_plan_op_reference_test)
add_executable(npu_plan_test tests/npu_plan_test.cpp)
target_include_directories(npu_plan_test PRIVATE ${CMAKE_SOURCE_DIR}/npu)
target_link_libraries(npu_plan_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME npu_plan COMMAND npu_plan_test)
# Same reason as the other device-free tests: ci.yml builds a named list of targets, so a test whose
# target is not built reports "Not Run" (#635).  This lane's token cannot edit the workflow.
add_dependencies(npu_sampling_test npu_plan_test)
# The plan-vs-target rule (npu/target/target.h, check_kv_caps): a plan that asks for a cache the target
# cannot store is a refusal by name, never a silent f16 store.  Device-free: the refusal happens before any
# kernel is touched, and it is the same answer for a target that does not exist yet (engine#806 P7a).
add_executable(npu_target_caps_test tests/npu_target_caps_test.cpp)
target_include_directories(npu_target_caps_test PRIVATE ${CMAKE_SOURCE_DIR}/npu)
target_link_libraries(npu_target_caps_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME npu_target_caps COMMAND npu_target_caps_test)
add_dependencies(npu_sampling_test npu_target_caps_test)

# The generator behind that loader: a synthetic model dir, so the fused/split decision and --check are
# tested without a model or a kernel build.
add_test(NAME npu_plan_generate
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/npu_plan_generate_test.py
                 ${CMAKE_SOURCE_DIR}/tools/npu_plan.py)
# engine #709: the installer's firmware boot-entry rules, exercised with a fake efibootmgr and a fake
# /sys/class/block, so CI covers selection/rollback without NVRAM. The OVMF install gate
# (os/mini/vmtest.sh) is the end-to-end row and is run separately.
add_test(NAME os_mini_efi_boot COMMAND ${CMAKE_SOURCE_DIR}/tests/os_mini_efi_boot_test.sh)
add_executable(npu_full_elf_test tests/npu_full_elf_test.cpp)
target_link_libraries(npu_full_elf_test PRIVATE onebit_npu)
add_test(NAME npu_full_elf_md5 COMMAND npu_full_elf_test)
# Against a model's kernel artifacts (docs/npu.md, "Checking the generator").
set(ONEBIT_NPU_CAPTURED "" CACHE PATH "Directory of captured layer_ctx<N>.elf instruction ELFs")
set(ONEBIT_NPU_PDI "" CACHE FILEPATH "The layer kernel's design PDI")
set(ONEBIT_NPU_GOLDEN "" CACHE PATH "Directory of full ELFs the fast lane ran")
set(ONEBIT_NPU_KERNELS_DIR "" CACHE PATH "Full-ELF directory the GGUF-on-NPU forward loads (docs/npu.md)")
set(_onebit_npu_repack "${CMAKE_SOURCE_DIR}/scripts/repack_gguf.py")
onebit_build_relative(_onebit_npu_repack _onebit_npu_repack_rel)
target_compile_definitions(onebit PRIVATE ONEBIT_NPU_REPACK_SCRIPT="${_onebit_npu_repack_rel}")
# The GGUF -> fused-lane Q4NX layout packer (docs/npu.md, "From a GGUF").  A
# different layout from repack_gguf.py; used only when ONEBIT_NPU_LANE_DIR routes
# a GGUF to the fast lane, and never on the per-op forward's path.
set(_onebit_npu_lane_pack "${CMAKE_SOURCE_DIR}/tools/gguf_to_q4nx.py")
onebit_build_relative(_onebit_npu_lane_pack _onebit_npu_lane_pack_rel)
target_compile_definitions(onebit PRIVATE ONEBIT_NPU_LANE_PACK_SCRIPT="${_onebit_npu_lane_pack_rel}")
if(ONEBIT_NPU_KERNELS_DIR)
    target_compile_definitions(onebit PRIVATE ONEBIT_NPU_KERNELS_DIR="${ONEBIT_NPU_KERNELS_DIR}")
endif()
if(ONEBIT_NPU_CAPTURED AND ONEBIT_NPU_PDI AND ONEBIT_NPU_GOLDEN)
    add_test(NAME npu_full_elf_model
             COMMAND npu_full_elf_test ${ONEBIT_NPU_CAPTURED} ${ONEBIT_NPU_PDI} ${ONEBIT_NPU_GOLDEN})
endif()

# Q4NX chunk decoders against 1bit-MONSTER's verified decoders, on committed real tiles
# engine#1788: the vision component reader (vision_weight.q4nx). Crafted containers for every refusal; the published
# pack's own numbers when ONEBIT_MINICPM_PACK names a MiniCPM-V 4.7 pack directory.
add_executable(npu_vision_pack_test tests/npu_vision_pack_test.cpp)
target_link_libraries(npu_vision_pack_test PRIVATE onebit_npu)
add_test(NAME npu_vision_pack COMMAND npu_vision_pack_test)
add_dependencies(onebit npu_vision_pack_test)
# The host float32 tower against goldens from the transformers implementation (see the test's header).
add_executable(npu_vision_tower_test tests/npu_vision_tower_test.cpp)
target_link_libraries(npu_vision_tower_test PRIVATE onebit_npu)
add_test(NAME npu_vision_tower COMMAND npu_vision_tower_test)
add_dependencies(onebit npu_vision_tower_test)
# The image plan (sizes, slice grid, text rows) against the reference image processor's answers for 3,481 sizes.
add_executable(npu_vision_plan_test tests/npu_vision_plan_test.cpp)
target_include_directories(npu_vision_plan_test PRIVATE npu)
add_test(NAME npu_vision_plan COMMAND npu_vision_plan_test)
add_dependencies(onebit npu_vision_plan_test)
# The resize (bit for bit against torch's uint8 antialiased bicubic) and the pieces handed to the tower.
add_executable(npu_vision_image_test tests/npu_vision_image_test.cpp)
target_link_libraries(npu_vision_image_test PRIVATE onebit_npu)
add_test(NAME npu_vision_image COMMAND npu_vision_image_test)
add_dependencies(onebit npu_vision_image_test)
# engine#2324: a chat request's pictures (data URLs, PNG / JPEG / PPM) to RGB bytes, exactly.
add_executable(npu_image_request_test tests/npu_image_request_test.cpp app/stb_image_impl.cpp)
target_include_directories(npu_image_request_test PRIVATE app npu ${stb_SOURCE_DIR})
target_link_libraries(npu_image_request_test PRIVATE onebit_npu nlohmann_json::nlohmann_json)
add_test(NAME npu_image_request COMMAND npu_image_request_test)
add_dependencies(onebit npu_image_request_test)
# The text side of an image: its tokens and the canvas positions, against the reference model code's own answers.
add_executable(npu_vision_prompt_test tests/npu_vision_prompt_test.cpp)
target_include_directories(npu_vision_prompt_test PRIVATE npu)
add_test(NAME npu_vision_prompt COMMAND npu_vision_prompt_test)
add_dependencies(onebit npu_vision_prompt_test)
add_executable(npu_q4nx_test tests/npu_q4nx_test.cpp)
target_include_directories(npu_q4nx_test PRIVATE app)
target_link_libraries(npu_q4nx_test PRIVATE onebit_npu)
add_test(NAME npu_q4nx COMMAND npu_q4nx_test ${CMAKE_SOURCE_DIR}/tests/golden/q4nx)
# engine#3848 item 3: the Q8 encoder that turns GGUF f32 weights into (codes, scale). The golden is the tree's own
# converter's output (tools/q4nx_pack.py), so this row is what lets a C++ repack be byte-compared against the Python
# one instead of "looks right". No NPU library, like npu_pack_test above.
add_executable(q4nx_encode_test tests/q4nx_encode_test.cpp npu/q4nx_encode.cpp)
target_include_directories(q4nx_encode_test PRIVATE app npu)
target_link_libraries(q4nx_encode_test PRIVATE onebit_npu)
add_test(NAME q4nx_encode COMMAND q4nx_encode_test ${CMAKE_SOURCE_DIR}/tests/golden/q4nx_encode)
add_dependencies(onebit q4nx_encode_test)  # ci_targets: ctest ci.yml's build list does not name it either
# engine#3848 item 3, step 2: config.json for a Q4NX container straight from the GGUF header, so a
# repack needs no Python. `npu/q4nx_config.cpp` is gated on the converter's own output
# (tests/golden/q4nx_config, made by make_golden.py), and it parses the header through
# app/gguf_kv.h rather than ggml -- the engine does not build llama.cpp's ggml, and `app/gguf_meta.h`
# exists for the same reason.
add_executable(q4nx_config_test tests/q4nx_config_test.cpp npu/q4nx_config.cpp)
target_include_directories(q4nx_config_test PRIVATE app npu ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(q4nx_config_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME q4nx_config COMMAND q4nx_config_test ${CMAKE_SOURCE_DIR}/tests/golden/q4nx_config)
add_dependencies(onebit q4nx_config_test)  # ci_targets: ci.yml's build list does not name it either
# engine#3848 item 3, step 3a: the GGUF -> Q4NX tensor-name map, the C++ twin of the converter's
# `hf_name()`. Its golden is that function's answers for 175 names (every LAYER/TOP/MOE key at four
# layer indices and two suffixes, plus the 14 shapes it refuses): a map that is wrong-but-plausible
# repacks a weight under the wrong name and the container still loads, so this row is the gate, not a
# formality. Pure strings -- no ggml, no NPU library, no model.
add_executable(q4nx_names_test tests/q4nx_names_test.cpp npu/q4nx_names.cpp)
target_include_directories(q4nx_names_test PRIVATE npu)
add_test(NAME q4nx_names COMMAND q4nx_names_test ${CMAKE_SOURCE_DIR}/tests/golden/q4nx_names)
add_dependencies(onebit q4nx_names_test)  # ci_targets: ci.yml's build list does not name it either
# engine#3848 item 3, step 3c (front): the packer's front half -- GGUF blocks and f32 weights into the
# (codes, scale, zero) the tiler takes. Gated on tools/q4nx_pack.py's own bytes: the parts for a 32 x 256
# matrix, the TILED bytes through the existing `tile_q4_1` (so the two halves of encode() are gated
# together), and the exact Q4_0/Q4_1 splits of blocks the gguf package quantised. The ordering under
# test is that scale and zero are rounded to bf16 BEFORE the codes are computed, because the container
# stores them that way.
add_executable(q4nx_blocks_test tests/q4nx_blocks_test.cpp npu/q4nx_blocks.cpp)
target_include_directories(q4nx_blocks_test PRIVATE app npu ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(q4nx_blocks_test PRIVATE onebit_npu)
add_test(NAME q4nx_blocks COMMAND q4nx_blocks_test ${CMAKE_SOURCE_DIR}/tests/golden/q4nx_blocks)
add_dependencies(onebit q4nx_blocks_test)  # ci_targets: ci.yml's build list does not name it either
# engine#3848 item 3, step 3b: the planner -- which tensors a container holds, at what kind, and the
# recorded blob shape for each. Two goldens from `planned()`/`blob_shape()`/`blob_bytes()`: five whole
# models (tied, untied, a Qwen3MoE with router + expert stacks + shared expert, a dense 3-D refusal, an
# unnameable tensor) and the per-kind blob shapes at both chunk sizes. The recorded shape counts rows
# from ne1 and columns from ne0, which is exactly the thing a planner gets wrong silently.
add_executable(q4nx_plan_test tests/q4nx_plan_test.cpp npu/q4nx_plan.cpp npu/q4nx_names.cpp)
target_include_directories(q4nx_plan_test PRIVATE npu)
add_test(NAME q4nx_plan COMMAND q4nx_plan_test ${CMAKE_SOURCE_DIR}/tests/golden/q4nx_plan)
add_dependencies(onebit q4nx_plan_test)  # ci_targets: ci.yml's build list does not name it either
# engine#3848 item 3, step 3c (middle): a GGUF tensor's bytes -> f32, for the types a repack meets
# (the file this engine ships is F32 + Q4_K + Q6_K and nothing else). Gated bit for bit on
# gguf.quants.dequantize for eight types, because a decoder that differs in the last mantissa bit has
# read a different block layout, and a repack would then ship weights nobody measured.
add_executable(q4nx_dequant_test tests/q4nx_dequant_test.cpp npu/gguf_dequant.cpp npu/q4nx_blocks.cpp)
target_include_directories(q4nx_dequant_test PRIVATE npu)
add_test(NAME q4nx_dequant COMMAND q4nx_dequant_test ${CMAKE_SOURCE_DIR}/tests/golden/q4nx_dequant)
add_dependencies(onebit q4nx_dequant_test)  # ci_targets: ci.yml's build list does not name it either
# engine#3848 item 3, step 3c (back): one planned tensor -> the bytes its blob holds, i.e. the
# converter's `encode()`. This is where the earlier slices meet (split, dequantiser, re-quantiser, tiler,
# Q8 encoder), so the golden is ten cases through that one function: bf16, exact tiles, re-quantised
# tiles, an expert stack and Q8 chunks -- compared byte for byte, plus the converter's own `exact` flag.
add_executable(q4nx_blob_test tests/q4nx_blob_test.cpp npu/q4nx_blob.cpp npu/q4nx_blocks.cpp
               npu/gguf_dequant.cpp npu/q4nx_encode.cpp npu/q4nx_plan.cpp
               npu/q4nx_names.cpp)
target_include_directories(q4nx_blob_test PRIVATE app npu ${CMAKE_SOURCE_DIR}/tests)
target_link_libraries(q4nx_blob_test PRIVATE onebit_npu)
add_test(NAME q4nx_blob COMMAND q4nx_blob_test ${CMAKE_SOURCE_DIR}/tests/golden/q4nx_blob)
add_dependencies(onebit q4nx_blob_test)  # ci_targets: ci.yml's build list does not name it either
# engine#3848 item 3, step 3d: the whole pipeline -- GGUF -> plan -> encode -> container -> config.
# The row's gate is the converter itself: tests/q4nx_pack_test.py writes a 288-vocabulary, 256-wide
# llama-arch GGUF (tile-divisible, so the whole Python pack() runs on it), packs it with
# tools/gguf_to_q4nx.py, then runs this binary on the same file and diffs model.q4nx and config.json
# byte for byte. gguf-py + numpy are what CI installs; without them the row skips (77).
# engine#3848 item 3, step 3d: the pipeline in the BINARY, not only in a test tool -- `1bit pack` is the
# subcommand the issue is about (a GGUF -> a Q4NX directory with no python and no converter checkout).
target_sources(onebit PRIVATE npu/q4nx_pack.cpp npu/q4nx_container.cpp npu/q4nx_blob.cpp
               npu/gguf_dequant.cpp npu/q4nx_plan.cpp npu/q4nx_names.cpp npu/q4nx_blocks.cpp
               npu/q4nx_config.cpp npu/q4nx_encode.cpp)
add_executable(q4nx_pack_tool tests/q4nx_pack_tool.cpp npu/q4nx_pack.cpp npu/q4nx_blob.cpp
               npu/q4nx_blocks.cpp npu/gguf_dequant.cpp npu/q4nx_encode.cpp npu/q4nx_plan.cpp
               npu/q4nx_names.cpp npu/q4nx_container.cpp npu/q4nx_config.cpp)
target_include_directories(q4nx_pack_tool PRIVATE app npu ${CMAKE_SOURCE_DIR}/tests)
# onebit_npu supplies the tiler (tile_q4_1) and f32_to_bf16/bf16_to_f32 -- the same objects the engine
# uses, not a second copy of either
target_link_libraries(q4nx_pack_tool PRIVATE onebit_npu nlohmann_json::nlohmann_json)
if(Python3_Interpreter_FOUND)
    add_test(NAME q4nx_pack
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/q4nx_pack_test.py
                     $<TARGET_FILE:q4nx_pack_tool> $<TARGET_FILE:onebit>)
    set_tests_properties(q4nx_pack PROPERTIES SKIP_RETURN_CODE 77 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    add_test(NAME q4nx_pack_c1
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/q4nx_pack_c1_test.py
                     $<TARGET_FILE:q4nx_pack_tool> $<TARGET_FILE:onebit>)
    set_tests_properties(q4nx_pack_c1 PROPERTIES SKIP_RETURN_CODE 77 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endif()
add_dependencies(onebit q4nx_pack_tool)  # ci_targets: ci.yml's build list does not name it either
# engine#1503 W4: the vision tower's position embedding -- bilinear with align_corners, then the merge-block reorder.
# Listed explicitly like npu_pack_test above so the test needs no NPU library to build.
add_executable(q4nx_vision_pos_test tests/q4nx_vision_pos_test.cpp npu/forward/src/q4nx_vision_pos.cpp)
add_executable(q4nx_vision_rope_test tests/q4nx_vision_rope_test.cpp npu/forward/src/q4nx_vision_rope.cpp)
# engine#1930: the block test calls `pos_embed` too (a block is rope AND position embedding), so it needs that source as
# well -- without it the link fails with "undefined reference to q4nx_vision::pos_embed" and the build job dies before any
# test runs.
add_executable(q4nx_vision_block_test tests/q4nx_vision_block_test.cpp npu/forward/src/q4nx_vision_block.cpp npu/forward/src/q4nx_vision_pos.cpp npu/forward/src/q4nx_vision_rope.cpp)
add_executable(q4nx_vision_tower_test tests/q4nx_vision_tower_test.cpp npu/forward/src/q4nx_vision_block.cpp npu/forward/src/q4nx_vision_pos.cpp npu/forward/src/q4nx_vision_rope.cpp)
# engine#1930 review: three of these four targets are tests ci.yml never builds, so their `add_test` rows would never run in
# CI -- `ci_targets_check` refuses that. `add_dependencies(onebit <target>)` is the tree's documented route (it needs no
# `.github/workflows/` edit, so it also needs no `workflow` scope for the push), and the checker follows it.
add_dependencies(onebit q4nx_vision_block_test q4nx_vision_pos_test q4nx_vision_rope_test q4nx_vision_tower_test)
target_include_directories(q4nx_vision_tower_test PRIVATE npu/forward/include)
add_test(NAME q4nx_vision_tower COMMAND q4nx_vision_tower_test)
target_include_directories(q4nx_vision_block_test PRIVATE npu/forward/include)
add_test(NAME q4nx_vision_block COMMAND q4nx_vision_block_test)
target_include_directories(q4nx_vision_rope_test PRIVATE npu/forward/include)
add_test(NAME q4nx_vision_rope COMMAND q4nx_vision_rope_test)
target_include_directories(q4nx_vision_pos_test PRIVATE npu/forward/include)
add_test(NAME q4nx_vision_pos COMMAND q4nx_vision_pos_test)
add_executable(npu_pack_import_test tests/npu_pack_import_test.cpp)
target_link_libraries(npu_pack_import_test PRIVATE onebit_npu)
add_test(NAME npu_pack_import COMMAND npu_pack_import_test ${CMAKE_SOURCE_DIR}/tests/golden)
# engine#2668: an INLINE initializer's OnnxTensor::raw must still be readable after parse_onnx() returns (it used to point
# into a mapping the parse had already unmapped). Built with AddressSanitizer so a read of freed or unmapped memory is a
# report, not a lucky pass (the test fails if it was built without the sanitizer). Leak detection is off on purpose: the
# arm is about a mapping's lifetime, and the library holds some allocations for the process lifetime, which a leak report
# would list as noise -- do not "fix" detect_leaks=0 into a leak hunt here.
add_executable(onnx_inline_lifetime_test tests/onnx_inline_lifetime_test.cpp)
target_link_libraries(onnx_inline_lifetime_test PRIVATE onebit_npu)
target_include_directories(onnx_inline_lifetime_test PRIVATE npu)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MINGW)  # MinGW-w64 GCC ships no AddressSanitizer (engine#3883)
    target_compile_options(onnx_inline_lifetime_test PRIVATE -fsanitize=address -fno-omit-frame-pointer)
    target_link_options(onnx_inline_lifetime_test PRIVATE -fsanitize=address)
endif()
add_test(NAME onnx_inline_lifetime COMMAND sh ${CMAKE_SOURCE_DIR}/tests/onnx_inline_lifetime_run.sh
         $<TARGET_FILE:onnx_inline_lifetime_test> ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(onnx_inline_lifetime PROPERTIES ENVIRONMENT "ASAN_OPTIONS=detect_leaks=0" SKIP_RETURN_CODE 77)
add_dependencies(onebit onnx_inline_lifetime_test)   # so CI's build list (which builds `onebit`) builds and runs it
# engine#1726: NPU_INFER_DUMP_DIR's residual write must SAY when it cannot write -- a missing or unwritable directory, or a
# full disk, used to leave a run that printed it was dumping with no files and no error. Pure stdio, no device, no NPU
# headers: the arm a version that only checks fopen would pass is the short write, which /dev/full produces for real.
add_executable(npu_residual_dump_test tests/npu_residual_dump_test.cpp)
target_include_directories(npu_residual_dump_test PRIVATE npu/forward/include)
add_test(NAME npu_residual_dump COMMAND npu_residual_dump_test)
# The OGA pack importer against a real pack (1bit npu-pack), when one is on the box
set(ONEBIT_OGA_PACK "" CACHE PATH "A Ryzen AI OGA NPU model pack directory")
if(ONEBIT_OGA_PACK)
    add_test(NAME npu_pack_import_oga
             COMMAND npu_pack_import_test ${CMAKE_SOURCE_DIR}/tests/golden ${ONEBIT_OGA_PACK})
endif()
# q4nx_pack.c is listed here rather than reached through onebit_npu: the integer host arm's checks
# (engine#1808) call q4nx_host_gemm_i8*() directly, and those live in that file.
add_executable(npu_pack_test tests/npu_pack_test.cpp npu/forward/src/q4nx_pack.c npu/forward/src/q4nx_dequant.c)
# The Whisper encoder front-end's four f32 host kernels: no container, no device, so it runs wherever this file is built
# (the same reason #1830/#1863 put their arms in a binary CI already compiles). Values come from the encoder reference.
add_executable(audio_ops_test tests/audio_ops_test.cpp)
target_include_directories(audio_ops_test PRIVATE npu/forward/include)
# The audio pack's graph, read through the engine: pins the topological-order assumption the executor needs and the op
# census the host reference was written against. Skips (77) without a path.
add_executable(onnx_graph_test tests/onnx_graph_test.cpp)
target_link_libraries(onnx_graph_test PRIVATE onebit_npu)
# engine#3864 (the audio verb): the parts a served transcription needs and the harness never did -- ids ->
# text from the repo's own vocabulary, and (app/audio_verb.cpp) a wav in memory -> 16 kHz mono f32.
add_library(onebit_whisper_text STATIC npu/whisper_text.cpp)
target_include_directories(onebit_whisper_text PUBLIC ${CMAKE_SOURCE_DIR}/npu ${CMAKE_SOURCE_DIR}/npu/forward/include)
target_link_libraries(onebit_whisper_text PUBLIC nlohmann_json::nlohmann_json)

# engine#3864's front door: WAV bytes -> 16 kHz mono, and the multipart split cpp-httplib 0.62 does not expose.
# Neither needs a model, so these arms run everywhere; the transcript itself is measured on the real pair.
add_executable(audio_verb_test tests/audio_verb_test.cpp app/audio_verb.cpp)
target_include_directories(audio_verb_test PRIVATE ${CMAKE_SOURCE_DIR}/app)
target_link_libraries(audio_verb_test PRIVATE onebit_whisper_text onebit_npu nlohmann_json::nlohmann_json)
# ci.yml builds `onebit` and nothing else from here, so a row that is not wired to it reports "Not Run"
# (tools/ci/ci_targets_check.py fails on exactly that). Same route as oga_pack_test and onnx_genai_test.
add_dependencies(onebit audio_verb_test whisper_text_test)
add_test(NAME audio_verb COMMAND audio_verb_test)

# engine#4158 review: the flag is served on ONE route, and every other route that starts its own server has to
# refuse it by name. Model-free (the refusals happen before a model is opened), so CI runs it.
add_test(NAME serve_audio_model_route COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_audio_model_route_test.sh
         $<TARGET_FILE:onebit>)

add_executable(whisper_text_test tests/whisper_text_test.cpp)
target_link_libraries(whisper_text_test PRIVATE onebit_whisper_text)
add_test(NAME whisper_text COMMAND whisper_text_test)
if(WHISPER_TEXT_VOCAB)
    set_tests_properties(whisper_text PROPERTIES ENVIRONMENT "ONEBIT_WHISPER_VOCAB=${WHISPER_TEXT_VOCAB}")
endif()

add_executable(whisper_transcribe tools/whisper_transcribe.cpp)
target_include_directories(whisper_transcribe PRIVATE npu/forward/include)
target_link_libraries(whisper_transcribe PRIVATE onebit_npu)
add_executable(audio_mel_test tests/audio_mel_test.cpp)
target_include_directories(audio_mel_test PRIVATE npu/forward/include ${CMAKE_SOURCE_DIR}/tools)   # engine#2183: whisper_args.h
add_executable(audio_exec_test tests/audio_exec_test.cpp)
target_link_libraries(audio_exec_test PRIVATE onebit_npu)
# The executor's fork-join (npu/audio_parallel.h): MatMul bit-identical across ONEBIT_AUDIO_THREADS, and a throwing unit
# is a caught exception rather than std::terminate. The graph is built in memory, so: no pack, no device.
add_executable(audio_parallel_test tests/audio_parallel_test.cpp)
target_link_libraries(audio_parallel_test PRIVATE onebit_npu Threads::Threads)
# ci.yml's build list is not ours to edit without `workflow` scope, so these reach CI the way ops_dump_test does: as build
# dependencies of a target it already builds (tools/ci/ci_targets_check.py follows this edge).
# One line, deliberately: tools/ci/ci_targets_check.py follows `add_dependencies` line by line.
add_dependencies(onebit audio_ops_test audio_mel_test onnx_graph_test audio_exec_test audio_parallel_test audio_pack_test audio_kernel_roles_test whisper_ids_test audio_device_gemm_test audio_npu_gemm_test whisper_npu_wcache_test npu_rows_host_test audio_launch_plan_test audio_kernel_shapes whisper_transcribe)
# A DFlash draft package as a model source (engine#1780): config + container -> a checked model whose tensors decode
# one at a time. The loader is compiled here and not into onebit_npu because it needs the q4_1 tile decoder, which
# lives with the forward (npu/forward/src/q4nx_dequant.c); it moves there with the draft's forward. Synthetic package,
# so no model, no device; a real package is an optional argument (-DONEBIT_DFLASH_DRAFT=<dir>).
add_executable(dflash_draft_test tests/dflash_draft_test.cpp npu/dflash_draft.cpp npu/forward/src/q4nx_dequant.c)
target_include_directories(dflash_draft_test PRIVATE npu npu/forward/include)
target_link_libraries(dflash_draft_test PRIVATE onebit_npu)
add_dependencies(onebit dflash_draft_test)
set(ONEBIT_DFLASH_DRAFT "" CACHE PATH "A DFlash draft package directory for dflash_draft_test's real-package arm")
add_test(NAME dflash_draft COMMAND dflash_draft_test ${ONEBIT_DFLASH_DRAFT})
# The draft's forward as a host reference (engine#1780): hand-computed cases and structure properties; the real
# package arm runs when ONEBIT_DFLASH_DRAFT names one.
add_executable(dflash_forward_test tests/dflash_forward_test.cpp npu/dflash_forward.cpp npu/dflash_draft.cpp npu/forward/src/q4nx_dequant.c)
target_include_directories(dflash_forward_test PRIVATE npu npu/forward/include)
target_link_libraries(dflash_forward_test PRIVATE onebit_npu)
add_dependencies(onebit dflash_forward_test)
add_test(NAME dflash_forward COMMAND dflash_forward_test ${ONEBIT_DFLASH_DRAFT})
# engine#1781: the DFlash draft as mtp::run()'s drafter (npu/dflash_head.h) on a toy base that writes a tap row per
# position, rejected rows included: text equals plain decode, the sink keeps only committed rows, every draft equals
# draft_forward() over them. Host only.
add_executable(dflash_head_test tests/dflash_head_test.cpp npu/dflash_forward.cpp npu/dflash_draft.cpp npu/forward/src/q4nx_dequant.c)
target_include_directories(dflash_head_test PRIVATE npu npu/forward/include)
target_link_libraries(dflash_head_test PRIVATE onebit_npu)
add_dependencies(onebit dflash_head_test)
add_test(NAME dflash_head COMMAND dflash_head_test)
add_executable(flm_head_import tools/flm_head_import.cpp)
target_link_libraries(flm_head_import PRIVATE onebit_npu)
add_executable(npu_flm_head_import_test tests/npu_flm_head_import_test.cpp)
target_link_libraries(npu_flm_head_import_test PRIVATE onebit_npu)
add_test(NAME npu_flm_head_import COMMAND npu_flm_head_import_test ${CMAKE_SOURCE_DIR}/tests/golden/flm-i8)
target_link_libraries(npu_pack_test PRIVATE onebit_npu)
# engine#1808: the integer host arm's checks live in this binary (see above), so it needs the header and the
# golden fixture that pins them.
target_include_directories(npu_pack_test PRIVATE npu/forward/include ${CMAKE_SOURCE_DIR}/tests)

# NPU_INFER_DUMP_OPS (npu/forward/include/ops-dump.h, engine#1503): the on/off rule, the mean|x|/absmax arithmetic and
# the line's text. Header-only, no device. `add_dependencies(onebit ...)` is what gets it built in CI, whose target
# list is explicit (tools/ci/ci_targets_check.py).
# npu/forward/include/file_create.h (engine#2057): the openers every dump and the head-image cache write through -- 0600 /
# at most 0644 whatever the umask, an existing 0666 file narrowed, a symlink refused with ELOOP. Plain C, no model, no
# device; the call sites only swapped fopen() for an opener, so without this arm a revert to fopen() passes every test.
if(NOT WIN32)
    add_executable(file_create_test tests/file_create_test.c)
    target_include_directories(file_create_test PRIVATE npu/forward/include)
    add_test(NAME file_create COMMAND file_create_test)
    add_dependencies(onebit file_create_test)
endif()
# npu/forward/include/dump_dir.h (engine#205-#208): the audio dump switches are on/off and every dump writes into one
# fixed 0700 directory -- no value of ONEBIT_AUDIO_DUMP / ONEBIT_AUDIO_DUMP_NODES ever becomes a path, which is what
# CodeQL reported as cpp/path-injection (app/audio_verb.cpp:333/337/349/353). Plain C, no model, no device: a revert to
# using the value as a prefix has to fail here, because no model run can see the difference.
if(NOT WIN32)
    add_executable(dump_dir_test tests/dump_dir_test.c)
    target_include_directories(dump_dir_test PRIVATE npu/forward/include)
    add_test(NAME dump_dir COMMAND dump_dir_test)
    add_dependencies(onebit dump_dir_test)
endif()
add_executable(ops_dump_test tests/ops_dump_test.cpp)
target_include_directories(ops_dump_test PRIVATE npu/forward/include)
add_test(NAME ops_dump COMMAND ops_dump_test)
add_dependencies(onebit ops_dump_test)
# When the dense-tail cache is on by default (npu/forward/include/ffn_cache_policy.h): the size rule and the two
# models it was measured on, one on each side of the old floor. Header-only, no device.
# engine#2536: the ffn_down outlier-channel split's picking, arithmetic and column-block gather (act_outliers.h).
add_executable(act_outliers_test tests/act_outliers_test.cpp npu/forward/src/q4nx_dequant.c)
target_include_directories(act_outliers_test PRIVATE npu/forward/include)
add_test(NAME act_outliers COMMAND act_outliers_test)
add_dependencies(onebit act_outliers_test)
add_executable(ffn_cache_policy_test tests/ffn_cache_policy_test.cpp)
target_include_directories(ffn_cache_policy_test PRIVATE npu/forward/include)
add_test(NAME ffn_cache_policy COMMAND ffn_cache_policy_test)
add_dependencies(onebit ffn_cache_policy_test)
# LFM2's gated short convolution as host arithmetic (npu/forward/include/lfm2_shortconv.h, engine#1786): the batched
# form must equal the token-by-token form bit for bit. Header-only, no model, no device.
add_executable(lfm2_shortconv_test tests/lfm2_shortconv_test.cpp)
target_include_directories(lfm2_shortconv_test PRIVATE npu/forward/include)
add_test(NAME lfm2_shortconv COMMAND lfm2_shortconv_test)
add_dependencies(onebit lfm2_shortconv_test)

# The device weight layout contract (q4nx_weight_layout): pure index math, no device
# and no runtime.  CI builds an explicit target list, so the check compiles itself with
# the build's compiler at test time (tests/npu_blocked_layout_test.sh) rather than being
# one missing target away from "Not Run".
add_test(NAME npu_blocked_layout
         COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_blocked_layout_test.sh
                 ${CMAKE_CXX_COMPILER} ${CMAKE_SOURCE_DIR}/npu/forward/include
                 ${CMAKE_SOURCE_DIR}/tests/npu_blocked_layout_test.cpp)
# The pb16i weight image (q4nx_weight_layout "pb16i"): the same kind of contract, plus the
# packer that builds the images (tools/q4nx_pb16i.py).  No device, no model: the real-GGUF
# leg is skipped when the model is not on the machine.
add_test(NAME npu_pb16i_layout
         COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_pb16i_layout_test.sh
                 ${CMAKE_CXX_COMPILER} ${CMAKE_SOURCE_DIR}/npu/forward/include
                 ${CMAKE_SOURCE_DIR}/tests/npu_pb16i_layout_test.cpp)
# engine#2599's decision (npu/target/xdna/elf_twin.h): a prefill ELF runs at 16 rows only when it is byte-identical to
# the _m16 twin of its own stem.  Every arm, on files it writes itself; no device.
# Self-compiling (like npu_pb16i_layout): CI builds an explicit target list, so a plain add_executable would be "Not Run"
# there and trip ci_targets.
add_test(NAME npu_elf_twin
         COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_elf_twin_test.sh
                 ${CMAKE_CXX_COMPILER} ${CMAKE_SOURCE_DIR}/npu
                 ${CMAKE_SOURCE_DIR}/tests/npu_elf_twin_test.cpp)
# The w4g32 weight image (q4nx_w4g32.h): the large-M int4-weight prefill tier's contract -- the b4 tile
# order, the per-32 signed magnitudes, the A pack and the int64 reference.  No device; set
# W4G32_VEC="<dir> M K N" to also check it against a gate vector set the NPU reproduced bit-exact.
add_test(NAME npu_w4g32_layout
         COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_w4g32_layout_test.sh
                 ${CMAKE_CXX_COMPILER} ${CMAKE_SOURCE_DIR}/npu/forward/include
                 ${CMAKE_SOURCE_DIR}/tests/npu_w4g32_layout_test.cpp)
# The t2s weight stream (q4nx_weight_layout "t2s"): the same integer-exact weights at 2.125 b/w,
# expanded on the core.  Its host-side contract is the file size, so the test pins the tile against
# the numbers tools/q4nx_t2s.py measured on a real image (50,135,040 -> 23,674,880 B for gate/up).
add_test(NAME npu_t2s_layout
         COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_t2s_layout_test.sh
                 ${CMAKE_CXX_COMPILER} ${CMAKE_SOURCE_DIR}/npu/forward/include
                 ${CMAKE_SOURCE_DIR}/tests/npu_t2s_layout_test.cpp)
# The t2 chunk (npu/q4nx.h, "The t2 chunk kind"): the same kind of contract, but the thing under
# test is the shipped decoder, so it compiles npu/q4nx.cpp as well.  No device, no model.
add_test(NAME npu_t2_layout
         COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_t2_layout_test.sh
                 ${CMAKE_CXX_COMPILER} ${CMAKE_SOURCE_DIR}
                 ${CMAKE_SOURCE_DIR}/tests/npu_t2_layout_test.cpp)
# The padded-grid contract (engine#1097): a container may store a weight on a WIDER tile grid than the
# model's own dimensions -- the FastFlowLM repack pads intermediate_size up to its 512-column grid, so
# an 8960-wide MLP arrives as 9216 and holds 1728 tiles where the model's dims imply 1680.  The
# decoder reads the container's grid and writes the model's [rows, cols], so a caller's buffer, its
# row stride and the kernel's B layout never move.  Self-compiling like the other layout contracts
# (tests/npu_padded_grid_test.sh) so ctest needs no build target and CI cannot report "Not Run".
add_test(NAME npu_padded_grid
         COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_padded_grid_test.sh
                 ${CMAKE_CXX_COMPILER} ${CMAKE_SOURCE_DIR}
                 ${CMAKE_SOURCE_DIR}/tests/npu_padded_grid_test.cpp)
# The MoE container-convention contract (npu/forward/include/moe_container.h, engine#1035): the
# engine converter's `mlp.experts.*` names + [N][K] per-expert tile grid and HF-shaped config keys,
# against the FLM-style `*_exps_proj` names + [K][N] grid and llama.cpp-shaped keys. A wrong
# choice is silent (a missing tensor, or a permuted expert), so the test is a known-answer decode.
# Self-compiling like the layout contracts, with the shipped chunk decoder, so CI needs no target.
add_test(NAME npu_moe_container
         COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_moe_container_test.sh
                 ${CMAKE_CXX_COMPILER} ${CMAKE_SOURCE_DIR}
                 ${CMAKE_SOURCE_DIR}/tests/npu_moe_container_test.cpp)
# The host side of a MoE container: __metadata__.moe, per-expert chunk pointers and the router.
# Crafted directories at run time, so CI needs no 18 GB model; with two arguments it checks the
# same code against a real container and a gate.json from tools/moe_expert_chunks.py gate.
add_executable(npu_moe_test tests/npu_moe_test.cpp)
target_link_libraries(npu_moe_test PRIVATE onebit_npu)
add_test(NAME npu_moe COMMAND npu_moe_test)
if(ONEBIT_NPU_MODEL AND ONEBIT_NPU_MOE_GATE)
    add_test(NAME npu_moe_model COMMAND npu_moe_test ${ONEBIT_NPU_MODEL} ${ONEBIT_NPU_MOE_GATE})
endif()
# Crafted model.q4nx files the loader and the packer must refuse (written at run time); runs in CI.
add_executable(npu_model_bounds_test tests/npu_model_bounds_test.cpp)
target_link_libraries(npu_model_bounds_test PRIVATE onebit_npu)
add_test(NAME npu_model_bounds COMMAND npu_model_bounds_test)
# CI builds an explicit target list (.github/workflows/ci.yml, "Keep this list in step with
# add_test()"), and extending that list needs a token with the `workflow` scope, which a lane does
# not carry. Binding npu_moe_test to a target the list already names gets it built either way (a
# target-level dependency needs that target to exist, hence this position). Delete this line and add
# npu_moe_test to the workflow list the next time the workflow is touched with the right scope.
add_dependencies(npu_model_bounds_test npu_moe_test)
# The forward's Q4NX loader is plain C (no NPU runtime), so its crafted-file checks run in CI too.
add_executable(npu_forward_loader_test tests/npu_forward_loader_test.c npu/forward/src/model.c)
target_include_directories(npu_forward_loader_test PRIVATE npu/forward/include)
target_link_libraries(npu_forward_loader_test PRIVATE m)
add_test(NAME npu_forward_loader COMMAND npu_forward_loader_test)

# rope_type "llama3" (npu/forward/include/q4nx_rope.h, engine#1048): the frequency band is fixed data.
# Old code built theta^(-i/half) for every dim pair, and 17 of Llama-3.2-1B's 32 differ from that.
add_executable(npu_rope_llama3_test tests/npu_rope_llama3_test.c)
target_include_directories(npu_rope_llama3_test PRIVATE npu/forward/include)
target_link_libraries(npu_rope_llama3_test PRIVATE m)
add_test(NAME npu_rope_llama3 COMMAND npu_rope_llama3_test)
add_dependencies(npu_sampling_test npu_rope_llama3_test)
# engine#2673: RoPE pair order -- chatglm3's GQO states rotary_interleaved = 1 (pairs (2i, 2i+1)); header + semantics only.
add_executable(npu_rope_interleave_test tests/npu_rope_interleave_test.c npu/forward/src/q4nx_semantics.c)
target_include_directories(npu_rope_interleave_test PRIVATE npu/forward/include)
target_link_libraries(npu_rope_interleave_test PRIVATE m)
add_test(NAME npu_rope_interleave COMMAND npu_rope_interleave_test)
# engine#2673: ci.yml builds `onebit`, not this binary, so without this line ctest registers the row and reports
# `Not Run` (and ci_targets flags it: "add_test names 'npu_rope_interleave_test', and ci.yml never builds
# npu_rope_interleave"). Same route as npu_pad_head_rows_test and bf16_matrix_test above: a dependency of a target
# ci.yml already builds, which needs no `.github/workflows/` edit.
add_dependencies(onebit npu_rope_interleave_test)
# The activation rotation a folded container needs (npu/forward/include/hadamard.h): its SIMD path must be
# bit-identical to the shipped scalar loop on every shape a container carries, and the scalar loop must still
# be the Hadamard transform.  Header only, no device, no model: runs in CI.
add_executable(hadamard_rotate_test tests/hadamard_rotate_test.cpp)
target_include_directories(hadamard_rotate_test PRIVATE npu/forward/include)
add_test(NAME hadamard_rotate COMMAND hadamard_rotate_test)
# The arithmetic P7 (#806) part A rests on: (QH)(KH)^T = QK^T to f32 rounding, and what the rotation is
# worth against an f16 KV cache (attention-weight KLD) with and without outlier channels.  Header only, no
# device, no model: runs in CI.
add_executable(npu_kv_int8_test tests/npu_kv_int8_test.cpp)
target_include_directories(npu_kv_int8_test PRIVATE npu/forward/include)
add_test(NAME npu_kv_int8 COMMAND npu_kv_int8_test)
# The A-row quantiser every NPU GEMM runs on the host before its launch (npu/forward/include/quant_i8.h): its
# AVX2 path must be byte-identical to the shipped scalar loop, including the .5 boundaries, the NaN/inf inputs
# and the values past 2^31 that the (int) cast saturates.  Header only, no device, no model: runs in CI.
add_executable(quant_i8_row_test tests/quant_i8_row_test.cpp)
target_include_directories(quant_i8_row_test PRIVATE npu/forward/include)
add_test(NAME quant_i8_row COMMAND quant_i8_row_test)
# The forward's two attention kernels (npu/forward/include/attn_math.h): the AVX2+FMA body and the portable
# four-accumulator body must both be a float rounding of the same sum, checked against a double-precision
# direct sum over the head dims the forward serves plus the widths where a vector body's tail runs.  This is
# also the only thing that exercises the portable body on an AVX2 CI host, where production never takes it.
# Header only, no device, no model: runs in CI.
add_executable(attn_math_test tests/attn_math_test.cpp)
target_include_directories(attn_math_test PRIVATE npu/forward/include)
add_test(NAME attn_math COMMAND attn_math_test)
# engine#1990: the test also holds rows_context() (M rows in one thread team) to the per-row form bit for bit,
# and that comparison is only about threads when the test has them.
if(TARGET OpenMP::OpenMP_CXX)
    target_link_libraries(attn_math_test PRIVATE OpenMP::OpenMP_CXX)
endif()
# ci.yml's build step names its targets explicitly and needs the `workflow` scope to extend, so bind each new
# test binary to a target the list already builds (same reason as npu_moe_test above); drop this line when the
# workflow is next touched with that scope and add these to the list itself. `host_gemm_pad_test` is here for the
# same reason: without it ctest reports the row as "Not Run" and the job fails after every other test passes.
add_dependencies(npu_forward_loader_test hadamard_rotate_test quant_i8_row_test attn_math_test npu_kv_int8_test
                 host_gemm_pad_test npu_derive_designs_dump npu_plan_op_reference_test)
# The window11 gate's comparison policy (engine#834): no tolerance without a measurement behind it, the
# statistic named, and a control pair setting the tolerance from its own spread.  Shell + the fixtures it
# writes itself, so there is no target for the build list to miss.
add_test(NAME npu_window11_policy COMMAND bash ${CMAKE_SOURCE_DIR}/scripts/npu-window11.sh --self-test)
# The package's file modes (engine#1352): a release artifact's modes are the packer's decision, so every staged file is
# 0755 (was executable) or 0644 (was not), no file or directory is group/other-writable, and the reporter that catches a
# staging line added below the normalisation still fires on a tree nobody normalised.  Fixture tree: no build, no tar.
add_test(NAME pack_modes COMMAND bash ${CMAKE_SOURCE_DIR}/tests/pack_modes_test.sh)
# The HSA runtime set's RUNPATH (engine#3287): TheRock links it into its own pip tree, so package-linux.sh gives every
# file of the set $ORIGIN alone (pack_origin_rpath) - what the tested c35 payload shipped. Compiled fixtures, no build.
add_test(NAME pack_origin_rpath COMMAND bash ${CMAKE_SOURCE_DIR}/tests/pack_origin_rpath_test.sh)
# The DL=ON (default) package shape: the fork's shared core libraries and the root ggml modules beside 1bit are given
# $ORIGIN, the modules' build-tree deps and 1bit's core libs are copied beside them, and package-linux.sh keeps $ORIGIN on
# a DL 1bit. Compiled fixtures + text arms, no build.
add_test(NAME pack_dl_shape COMMAND bash ${CMAKE_SOURCE_DIR}/tests/pack_dl_shape_test.sh ${CMAKE_SOURCE_DIR})
# The engine's own packages carry every library their programs NEED (v2026.51 cut: mk-plugin-package.sh's hand-kept list
# left out the five libraries the in-process server made 1bit load from beside itself; no CI job builds the packages).
# Runs mk-plugin-package.sh's payload assembly on a compiled fixture bundle and reads the ELFs: no build, no docker.
add_test(NAME pack_needed_closure COMMAND bash ${CMAKE_SOURCE_DIR}/tests/pack_needed_closure_test.sh)
# engine#4980: the release ships the ggml-vulkan module beside 1bit (the Intel Arc route), NEEDing the distribution's
# libvulkan.so.1 and never carrying a Vulkan loader or driver. scripts/pack-elf.sh pack_vulkan_module on compiled
# fixtures: no GPU, no Vulkan SDK.
add_test(NAME pack_vulkan_module COMMAND bash ${CMAKE_SOURCE_DIR}/tests/pack_vulkan_module_test.sh)
# patch-sfs must not destroy the artifact it was asked to replace (#1491: two pre-pack refusals did `rm -f "$out"` before the
# output had been reassigned to its .partial name, so a failed cut deleted the previous good SFS). Skips without root, since
# patch-sfs needs uid/gid and setuid bits - this is the only test here that does, hence the property.
add_test(NAME patch_sfs_atomic COMMAND ${CMAKE_SOURCE_DIR}/tests/patch_sfs_atomic_test.sh)
set_tests_properties(patch_sfs_atomic PROPERTIES SKIP_RETURN_CODE 77)
# The pre-write probe and the image archive (engine#3287): image-probe.sh passes only an image whose own filesystem
# carries the payload just built, fails a stale one, and refuses (non-zero) whenever it cannot look; archive-image.sh
# keeps the exact bytes with their hash and never overwrites a tag. A miniature image, built as an ordinary user.
add_test(NAME image_probe COMMAND bash ${CMAKE_SOURCE_DIR}/tests/image_probe_test.sh)
set_tests_properties(image_probe PROPERTIES SKIP_RETURN_CODE 77)
# build-static.sh must never print a quotable artifact hash for a tree that is not a commit (engine#1326, from
# engine#1323's mis-quoted hash). The toolchain is stubbed inside the test - it is the provenance line under test,
# not the compile - so this costs milliseconds and needs no rustup, no musl target and no network.
add_test(NAME build_static_provenance COMMAND ${CMAKE_SOURCE_DIR}/tests/build_static_provenance_test.sh)
# embed/usr/local/bin/1bit-console owns tty1 and its whole job is that there is no path from this screen to a bare
# prompt; nothing tested it. Same shape as the test above - the script is copied and its absolute paths rewritten into
# a temp tree, so every branch (installer, desktop, TUI-then-menu, no-TUI) is reachable without root or a build.
add_test(NAME console_chain COMMAND ${CMAKE_SOURCE_DIR}/tests/console_chain_test.sh)
# engine#3868: the console's model picker against a fake model list and a fake free space, and the same plan checked
# by the build's own models-plan-check.sh - size, licence, gate verdict, room, and the plan (or the refusal).
add_test(NAME model_picker COMMAND sh ${CMAKE_SOURCE_DIR}/tests/model_picker_test.sh)
# engine#3868 part 2: the fetch that plan is for. A local http server stands in for huggingface.co, so the write
# discipline (part -> sha256 -> rename, and a refusal that leaves neither a file nor a .part) is measured with no
# model, no GPU and no network.
add_test(NAME model_get COMMAND sh ${CMAKE_SOURCE_DIR}/tests/model_get_test.sh)
# engine#4168: which int8 dot-product tier this CPU actually wins on, at a MoE expert's shape. Standalone (no ggml, no
# model, no device); the self-test checks every available tier bit-exact against a scalar reference and that the reported
# choice is the fastest MEASURED one. 77 = no AVX2 here, which is a skip rather than a pass.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")  # x86 intrinsics (engine#3883: not on ARM64)
add_executable(cpu_tier_bench tools/cpu_tier_bench.cpp)
add_test(NAME cpu_tier_bench_self COMMAND cpu_tier_bench --self-test --dims 512x2048)
set_tests_properties(cpu_tier_bench_self PROPERTIES SKIP_RETURN_CODE 77)
add_dependencies(onebit cpu_tier_bench)
endif()
# engine#4058: `1bit models installed` reads <models>/models.json, the record `1bit-model-get` writes (which bucket this
# machine carries, shipped vs fetched, and the repository/revision the bytes were verified against). No network, no
# device: a fixture record in a temp dir, a malformed one, and a machine with none.
add_test(NAME models_installed COMMAND sh ${CMAKE_SOURCE_DIR}/tests/models_installed_test.sh $<TARGET_FILE:onebit>)
# RESOURCE_LOCK route_ports: tests/model_get_test.sh binds 127.0.0.1:0 for its fixture CDN, and the census
# (tests/route_port_lock_test.py) requires the lock on every test that does - ctest -j would otherwise hand the
# same port to another route test between the close and the child's bind (engine#1070, seen on engine#4031).
# engine#3868 step 3, the build's half: `--record-staged` is measured in model_get, and what this adds is the CALL in
# mkimage.sh - a cut image that ships no `shipped` list reads exactly like a stick older than the record, so nothing
# downstream could tell a broken build from an old stick. An image build needs root, mkfs and the release's SFS set, so
# the arms read the script and check the order they cannot run.
add_test(NAME mkimage_record COMMAND sh ${CMAKE_SOURCE_DIR}/tests/mkimage_record_test.sh)
add_test(NAME console_update COMMAND sh ${CMAKE_SOURCE_DIR}/tests/console_update_test.sh)
# build_path_strings must see compiler output, not only ELFs: a shipped devicetable-offsets.s with 449 build-tree paths
# passed the row that exists to stop that (engine#1487). No root, no fixture beyond two text files.
add_test(NAME pack_check_generated_text COMMAND bash ${CMAKE_SOURCE_DIR}/tests/pack_check_generated_text_test.sh)
# The GEMM designs are derived on the container's K grid and the kernel's N grid (engine#845); a
# model already on both is unchanged.  Pure arithmetic + one assemble_B, so it runs without a model.
# The engine's derived design set for a set of dims, as `ROLE M K N elf` lines.  The instrument the
# parity test above needs: the plan generator must state the same kernels q4nx_derive_designs() does, and
# comparing the two is the only way that can be checked rather than assumed (engine#803 A2a).
add_executable(npu_derive_designs_dump tests/npu_derive_designs_dump.c npu/forward/src/q4nx_pack.c npu/forward/src/q4nx_dequant.c)
target_include_directories(npu_derive_designs_dump PRIVATE npu/forward/include)
target_link_libraries(npu_derive_designs_dump PRIVATE m)
# q4nx_dequant.c joins this target: the fused chunks->int8 path (engine #1416) dequantises one tile at a time and
# the test compares it against the two-step dequant+pack, so both live here.
# q4nx_pack_blocked.cpp is here because the head-tile identity arm (engine#1716) compares the blocked packer the forward
# actually calls against the reference; the test links both. It is C++, so CMake switches this target's linker to CXX.
# q4nx_head_image.c is the image cache's file format (engine#1716's cache slice, this branch): the identity arm above pins
# what the image must contain, this one pins that what is written and read back is byte-identical to it.
# q4nx_head_tile_cache.cpp is what a serve calls per head tile (load the image a previous serve wrote, or pack and write
# it): the arms here are the cache's behaviour -- a second pass does not pack, a changed key does, a damaged or stale image
# is replaced rather than used -- with a counter on the gather, so "rebuilt on every serve" cannot come back unnoticed.
add_executable(npu_design_grid_test tests/npu_design_grid_test.c npu/forward/src/q4nx_pack.c npu/forward/src/q4nx_dequant.c
                                  npu/forward/src/q4nx_pack_blocked.cpp npu/forward/src/q4nx_head_image.c
                                  npu/forward/src/q4nx_head_tile_cache.cpp)
target_include_directories(npu_design_grid_test PRIVATE npu/forward/include)
target_link_libraries(npu_design_grid_test PRIVATE m)
# engine#1779 fault 4 ("Gemma 4 tool-call parsing"): the answer parser is header-only (app/npu_answer_parser.h), so
# this is a PURE unit test - no server, no model, no device - of the contract that header states: a template's own
# <tool_call>{"name":...,"arguments":{...}}</tool_call> becomes a structured call with the arguments re-dumped as JSON
# text; a call-only reply reports content_null; WITHOUT tools declared the marker stays text in content; and a
# malformed call body is never dropped. The issue asked for name, arguments and a non-tool reply that must not be
# parsed as one; the last two arms are the loss-proofing the header promises at :193 and :216-221.
add_executable(npu_answer_parser_test tests/npu_answer_parser_test.cpp)
target_include_directories(npu_answer_parser_test PRIVATE app)
target_link_libraries(npu_answer_parser_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME npu_answer_parser COMMAND npu_answer_parser_test)
# direction B (tools/ci/ci_targets_check.py, engine#1595): a target no ci.yml line names is "never built", and its test
# then reports "Not Run" instead of running. `ci.yml` is a workflow file no lane can patch, so the documented hook is the
# one this tree already uses for onebit_npu_forward_syntax: add_dependencies(onebit <target>), which the checker follows.
add_dependencies(onebit npu_answer_parser_test)
# engine#1781's oracle (merged in #1813) arrived with its test file but no registration, so the comparator behind
# NPU_BATCH_CHECK -- "every drafted position's logits, bitwise" instead of one argmax at the last row -- was neither
# built nor run while every job stayed green. Header-only, so the test needs no link libraries; host-only, so it needs no
# model and no device.
add_executable(batch_check_compare_test tests/batch_check_compare_test.cpp)
target_include_directories(batch_check_compare_test PRIVATE npu/forward/include)
add_test(NAME batch_check_compare COMMAND batch_check_compare_test)

# engine#1780: the DFlash draft block's acceptance arithmetic -- tokens = accepted + bonus, the break-even rule, and the
# published OGA-route counts as known answers. Header-only and host-only: no container, no device, no NPU runtime, so it
# runs wherever this file is built. Registered at top level with the same hook as the row above, for the same reason.
# The per-layer weight-cache keys are distinct (npu/forward/include/weight_keys.h): two projections of one layer
# under one key launch with the same weights on the device. Header-only, no model.
add_executable(weight_keys_test tests/weight_keys_test.cpp)
target_include_directories(weight_keys_test PRIVATE npu/forward/include)
add_test(NAME weight_keys COMMAND weight_keys_test)
add_dependencies(onebit weight_keys_test)
# engine#1780: where a tapped layer's rows go (npu/forward/include/layer_taps.h), header-only, no model.
add_executable(layer_taps_test tests/layer_taps_test.cpp)
target_include_directories(layer_taps_test PRIVATE npu/forward/include)
add_test(NAME layer_taps COMMAND layer_taps_test)
add_dependencies(onebit layer_taps_test)
# The greedy speculative round and its fallback rule (npu/forward/include/spec_greedy.h, engine#1781). Header-only.
add_executable(spec_greedy_test tests/spec_greedy_test.cpp)
target_include_directories(spec_greedy_test PRIVATE npu/forward/include)
add_test(NAME spec_greedy COMMAND spec_greedy_test)
add_dependencies(onebit spec_greedy_test)
# Choosing the draft width per cycle from the acceptance table the round loop already keeps
# (npu/forward/include/spec_width.h, engine#4036). Header-only and pure: counts and a cost curve in, a width out, so
# every arm in the test is a hand-computed number and no device is involved. The wiring into npu/mtp/draft.h needs the
# per-package cost curve measured on a device (the issue's second half) and is not in this change.
add_executable(spec_width_test tests/spec_width_test.cpp)
target_include_directories(spec_width_test PRIVATE npu/forward/include)
add_test(NAME spec_width COMMAND spec_width_test)
add_dependencies(onebit spec_width_test)
# The other half of the same constraint: the rule may not look at the tokens it is deciding about. Exact enumeration
# of a three-letter toy (nine sequences, closed form), so a policy that keys on the drawn draft or on a later draft
# shows up as total variation instead of as an argument in review (engine#4036).
add_executable(spec_width_bias_test tests/spec_width_bias_test.cpp)
add_test(NAME spec_width_bias COMMAND spec_width_bias_test)
add_dependencies(onebit spec_width_bias_test)
add_executable(dflash_accept_test tests/dflash_accept_test.cpp)
target_include_directories(dflash_accept_test PRIVATE npu/forward/include)
add_test(NAME dflash_accept COMMAND dflash_accept_test)
add_dependencies(onebit dflash_accept_test)
# direction B (tools/ci/ci_targets_check.py): a target ci.yml's --target list does not name is "never built", and ci.yml
# is a workflow file no lane can patch. The documented hook is the one onebit_npu_forward_syntax uses.
add_dependencies(onebit batch_check_compare_test)
add_test(NAME npu_design_grid COMMAND npu_design_grid_test)
# The plan's `designs` section against the engine's own derivation (engine#803 A2a): the generator and
# q4nx_derive_designs() must state the same kernels, because a section that disagreed would be refused at
# load for every model that carried one.  Runs the dump binary, so it is a build dependency above.
add_test(NAME npu_plan_designs_parity
         COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/npu_plan_designs_parity_test.py
                 ${CMAKE_SOURCE_DIR}/tools/npu_plan.py $<TARGET_FILE:npu_derive_designs_dump>)
# The host fallback GEMM reads a padded design's activations at stride a_k, inside the caller's buffer
# (engine#808 review: the split moved the engine#845 pad into the target and left the host branch on the
# raw A). The test's activation buffer carries a NaN guard tail, so an implementation that reads past the
# buffer fails even when its numbers look plausible. Host-only, no model, no device.
add_executable(host_gemm_pad_test tests/host_gemm_pad_test.c npu/forward/src/q4nx_pack.c npu/forward/src/q4nx_dequant.c)
target_include_directories(host_gemm_pad_test PRIVATE npu/forward/include)
target_link_libraries(host_gemm_pad_test PRIVATE m)
add_test(NAME host_gemm_pad COMMAND host_gemm_pad_test)
# A PLAIN bf16 tensor (rows*cols*2 bytes, no tile header) must decode as bf16, not as 5120-byte
# q4_1 tiles, and a buffer of any other size must be refused (engine#875).  Plain C, no device.
add_executable(npu_dequant_bf16_test tests/npu_dequant_bf16_test.c npu/forward/src/q4nx_dequant.c)
target_include_directories(npu_dequant_bf16_test PRIVATE npu/forward/include)
add_test(NAME npu_dequant_bf16 COMMAND npu_dequant_bf16_test)
# ci.yml's target list needs the `workflow` scope to extend, so bind this binary to a target the list
# already builds (same reason as npu_forward_loader_test above); drop this line when the workflow is next
# touched with that scope and add npu_dequant_bf16_test to the list itself.
add_dependencies(npu_forward_loader_test npu_dequant_bf16_test)
# qwen3_5 ships BOTH RMSNorm conventions under one model_type, so the forward resolves (1 + w) vs w from
# the layer-0 input_layernorm weight (engine#796).  The rule is exported and checked here with the two
# real shapes on this box; no model, no device.  Plain C.
add_executable(npu_rmsnorm_offset_test tests/npu_rmsnorm_offset_test.c npu/forward/src/q4nx_semantics.c)
target_include_directories(npu_rmsnorm_offset_test PRIVATE npu/forward/include)
target_link_libraries(npu_rmsnorm_offset_test PRIVATE m)
add_test(NAME npu_rmsnorm_offset COMMAND npu_rmsnorm_offset_test)
# Same ci.yml workaround as above: npu_sampling_test is in the workflow's target list, this binary is not.
add_dependencies(npu_sampling_test npu_rmsnorm_offset_test)
# layer_types -> per-layer kind, and the name the forward refuses an unimplemented kind by (q4nx_forward.cpp,
# the engine#1087 shape).  Plain C, links the semantics TU directly, no model and no device.
# Interleaved MRoPE is declarable in two spellings (rope_parameters for OGA/Qwen3.5 packs, rope_scaling for a
# Hugging Face qwen3_vl config); the flag is what a route or a refusal can act on, so both are pinned here, with
# the controls that keep a yarn/linear rope_scaling block from being read as mrope.  Plain C, no model, no device.
add_executable(q4nx_mrope_test tests/q4nx_mrope_test.c npu/forward/src/q4nx_semantics.c)
target_include_directories(q4nx_mrope_test PRIVATE npu/forward/include)
target_link_libraries(q4nx_mrope_test PRIVATE m)
add_test(NAME q4nx_mrope COMMAND q4nx_mrope_test)
add_dependencies(npu_sampling_test q4nx_mrope_test)
# Which models get the per-head q/k RMSNorm: config.json's use_qk_norm when the config states it, else the
# model_type table (engine#1889: Hunyuan declares it under a model_type the table has no row for, so its gains were
# loaded and never applied).  Plain C, links the semantics TU directly, no model and no device.
add_executable(q4nx_qk_norm_test tests/q4nx_qk_norm_test.c npu/forward/src/q4nx_semantics.c)
target_include_directories(q4nx_qk_norm_test PRIVATE npu/forward/include)
target_link_libraries(q4nx_qk_norm_test PRIVATE m)
add_test(NAME q4nx_qk_norm COMMAND q4nx_qk_norm_test)
add_executable(q4nx_gemma3_semantics_test tests/q4nx_gemma3_semantics_test.c npu/forward/src/q4nx_semantics.c)
target_include_directories(q4nx_gemma3_semantics_test PRIVATE npu/forward/include)
target_link_libraries(q4nx_gemma3_semantics_test PRIVATE m)
add_test(NAME q4nx_gemma3_semantics COMMAND q4nx_gemma3_semantics_test)
add_dependencies(npu_sampling_test q4nx_gemma3_semantics_test)
# LFM3 (engine#1786): "conv" in layer_types, the sandwich, the per-head gate, the zero-tail RoPE, and model_load's
# renaming of the upstream tensor names. Links the two C sources directly, no model and no device.
add_executable(q4nx_lfm3_semantics_test tests/q4nx_lfm3_semantics_test.cpp npu/forward/src/model.c
               npu/forward/src/q4nx_semantics.c)
target_include_directories(q4nx_lfm3_semantics_test PRIVATE npu/forward/include)
target_link_libraries(q4nx_lfm3_semantics_test PRIVATE m)
add_test(NAME q4nx_lfm3_semantics COMMAND q4nx_lfm3_semantics_test)
add_dependencies(npu_sampling_test q4nx_lfm3_semantics_test)
add_dependencies(npu_sampling_test q4nx_qk_norm_test)
add_executable(q4nx_layer_kinds_test tests/q4nx_layer_kinds_test.c npu/forward/src/q4nx_semantics.c)
target_include_directories(q4nx_layer_kinds_test PRIVATE npu/forward/include)
target_link_libraries(q4nx_layer_kinds_test PRIVATE m)
add_test(NAME q4nx_layer_kinds COMMAND q4nx_layer_kinds_test)
add_dependencies(npu_sampling_test q4nx_layer_kinds_test)
# Qwen4 (qwen4_moe): the nested text_config and its flags (hc, indexer, PLE, MTP).  Plain C, links the
# semantics TU directly, no model and no device.
add_executable(q4nx_qwen4_semantics_test tests/q4nx_qwen4_semantics_test.c npu/forward/src/q4nx_semantics.c)
target_include_directories(q4nx_qwen4_semantics_test PRIVATE npu/forward/include)
target_link_libraries(q4nx_qwen4_semantics_test PRIVATE m)
add_test(NAME q4nx_qwen4_semantics COMMAND q4nx_qwen4_semantics_test)
add_dependencies(npu_sampling_test q4nx_qwen4_semantics_test)
add_executable(q4nx_qwen4_hc_test tests/q4nx_qwen4_hc_test.cpp npu/forward/src/q4nx_qwen4_hc.cpp)
target_include_directories(q4nx_qwen4_hc_test PRIVATE npu/forward/include)
target_link_libraries(q4nx_qwen4_hc_test PRIVATE m)
add_test(NAME q4nx_qwen4_hc COMMAND q4nx_qwen4_hc_test)
add_dependencies(npu_sampling_test q4nx_qwen4_hc_test)
add_executable(q4nx_qwen4_ple_test tests/q4nx_qwen4_ple_test.cpp npu/forward/src/q4nx_qwen4_ple.cpp)
target_include_directories(q4nx_qwen4_ple_test PRIVATE npu/forward/include)
target_link_libraries(q4nx_qwen4_ple_test PRIVATE m)
add_test(NAME q4nx_qwen4_ple COMMAND q4nx_qwen4_ple_test)
add_dependencies(npu_sampling_test q4nx_qwen4_ple_test)
add_executable(q4nx_qwen4_qsa_test tests/q4nx_qwen4_qsa_test.cpp npu/forward/src/q4nx_qwen4_qsa.cpp)
target_include_directories(q4nx_qwen4_qsa_test PRIVATE npu/forward/include)
target_link_libraries(q4nx_qwen4_qsa_test PRIVATE m)
add_test(NAME q4nx_qwen4_qsa COMMAND q4nx_qwen4_qsa_test)
add_dependencies(npu_sampling_test q4nx_qwen4_qsa_test)
set(ONEBIT_NPU_MODEL "" CACHE PATH "Q4NX model directory (model.q4nx + config.json)")
set(ONEBIT_NPU_MOE_GATE "" CACHE FILEPATH "gate.json from tools/moe_expert_chunks.py gate")
set(ONEBIT_NPU_BO_DUMP "" CACHE PATH "The reference lane's buffer dump (RT_DUMP_BOS)")
add_executable(tokenizer_test tests/tokenizer_test.cpp)
target_link_libraries(tokenizer_test PRIVATE onebit_npu)
# Large inputs tokenize in linear time (a synthetic vocabulary, no model needed); runs in CI.
add_executable(tokenizer_linear_test tests/tokenizer_linear_test.cpp)
target_link_libraries(tokenizer_linear_test PRIVATE onebit_npu)
add_test(NAME tokenizer_linear COMMAND tokenizer_linear_test ${CMAKE_SOURCE_DIR}/tests/data/tokenizer_linear.json)
# A vocabulary whose normalizer rewrites spaces to the metaspace symbol without prepending one (Gemma4's shape):
# ids held to the reference library's on a synthetic nine-token file; no model needed, runs in CI.
add_executable(tokenizer_replace_meta_test tests/tokenizer_replace_meta_test.cpp)
target_link_libraries(tokenizer_replace_meta_test PRIVATE onebit_npu)
add_test(NAME tokenizer_replace_meta COMMAND tokenizer_replace_meta_test ${CMAKE_SOURCE_DIR}/tests/data/tokenizer_replace_meta.json)
add_dependencies(onebit tokenizer_replace_meta_test)
# engine#1503: a Metaspace PRE-TOKENIZER (no normalizer) is SentencePiece too -- Mistral-7B v0.2/v0.3's shape.
add_executable(tokenizer_metaspace_test tests/tokenizer_metaspace_test.cpp)
target_link_libraries(tokenizer_metaspace_test PRIVATE onebit_npu)
add_test(NAME tokenizer_metaspace COMMAND tokenizer_metaspace_test ${CMAKE_SOURCE_DIR}/tests/data/tokenizer_metaspace.json)
add_dependencies(onebit tokenizer_metaspace_test)
# A SentencePiece-shaped vocabulary that KEEPS its merge list (engine#1189): the shape Phi-3.5-mini's
# pack has, whose ids come from Hugging Face `tokenizers` on the same fixture. No model needed.
add_test(NAME tokenizer_spm_bpe
         COMMAND tokenizer_test ${CMAKE_SOURCE_DIR}/tests/data/spm_bpe_tokenizer.json ${CMAKE_SOURCE_DIR}/tests/data/spm_bpe_tokenizer_golden.json)
if(ONEBIT_NPU_MODEL)
    add_test(NAME tokenizer_qwen3
             COMMAND tokenizer_test ${ONEBIT_NPU_MODEL}/tokenizer.json ${CMAKE_SOURCE_DIR}/tests/data/qwen3_tokenizer_golden.json)
endif()
# The Gemma family's own tokenizer.json through the NPU reader (engine#2215), against the reference-library cases
# already kept for it under tests/data/tokenizers/. The file is 32 MB and is not in the tree, so this needs
# -DONEBIT_GEMMA_TOKENIZER=<a Gemma4 tokenizer.json> (sha256 cc8d3a0ce364..., the one the cases were made from).
set(ONEBIT_GEMMA_TOKENIZER "" CACHE FILEPATH "A Gemma4 tokenizer.json, for the NPU reader's reference cases")
if(ONEBIT_GEMMA_TOKENIZER)
    add_test(NAME tokenizer_gemma4
             COMMAND tokenizer_test ${ONEBIT_GEMMA_TOKENIZER} ${CMAKE_SOURCE_DIR}/tests/data/tokenizers/Gemma4-E4B-IT-NPU2.json)
endif()
if(ONEBIT_NPU_MODEL AND ONEBIT_NPU_BO_DUMP)
    add_test(NAME npu_pack_model COMMAND npu_pack_test ${ONEBIT_NPU_MODEL} ${ONEBIT_NPU_BO_DUMP})
endif()
add_test(NAME audio_ops COMMAND audio_ops_test)
add_test(NAME audio_mel COMMAND audio_mel_test)
set_tests_properties(audio_ops PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME onnx_graph COMMAND onnx_graph_test ${ONEBIT_AUDIO_ONNX})
add_test(NAME audio_exec COMMAND audio_exec_test ${ONEBIT_AUDIO_ONNX})
# engine#1783: the audio pack -- two graphs by their exported names (never `decoder_with_past`), mel bins from the encoder's
# own first Conv, config.json as a cross-check.
add_executable(audio_pack_test tests/audio_pack_test.cpp)
target_include_directories(audio_pack_test PRIVATE npu/forward/include)
target_link_libraries(audio_pack_test PRIVATE onebit_npu)
add_executable(audio_kernel_roles_test tests/audio_kernel_roles_test.cpp)
target_include_directories(audio_kernel_roles_test PRIVATE npu/forward/include)
add_executable(whisper_ids_test tests/whisper_ids_test.cpp)
target_include_directories(whisper_ids_test PRIVATE npu/forward/include)
add_executable(audio_kernel_shapes tools/audio_kernel_shapes.cpp)
target_include_directories(audio_kernel_shapes PRIVATE npu/forward/include)
target_link_libraries(audio_kernel_shapes PRIVATE onebit_npu)
add_executable(audio_device_gemm_test tests/audio_device_gemm_test.cpp)
target_include_directories(audio_device_gemm_test PRIVATE npu/forward/include npu/target npu/plan)
target_link_libraries(audio_device_gemm_test PRIVATE nlohmann_json::nlohmann_json)
# engine#1783: the encoder's products on an NpuTarget (routing by staged shape, M-row chunks, padded weight sent once,
# de-pad), against a fake target.
add_executable(audio_npu_gemm_test tests/audio_npu_gemm_test.cpp)
target_include_directories(audio_npu_gemm_test PRIVATE npu npu/forward/include npu/target npu/plan)
target_link_libraries(audio_npu_gemm_test PRIVATE nlohmann_json::nlohmann_json)
add_executable(audio_launch_plan_test tests/audio_launch_plan_test.cpp)
# engine#2399: apply the ISA flags to the audio targets only (see the option above). Placed here, after those targets are
# declared, so nothing outside the audio path inherits an AVX2 requirement.
if(ONEBIT_AUDIO_AVX2_READY)
    # Enumerated HERE, after every audio target exists: the option block runs ~600 lines earlier, where
    # audio_ops_test/audio_parallel_test are not defined yet, so an `if(TARGET ...)` test there is always false.
    # engine#2403: onebit_npu is a STATIC library that ALSO holds the tokenizer, the pack/ELF import path and the
    # vision packer. A target-level flag here made every one of those TUs require AVX2+FMA, which is a run-time
    # requirement nobody asked them to take. The requirement belongs to the audio sources, so the flags go on the
    # audio sources -- and the list is a GLOB, so the next npu/audio_*.cpp is covered without anyone remembering.
    file(GLOB _onebit_audio_srcs CONFIGURE_DEPENDS npu/audio_*.cpp)
    if(_onebit_audio_srcs)
        set_source_files_properties(${_onebit_audio_srcs} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
    # The test targets below compute their per-element reference in their OWN TU, and the comment above records that
    # flags on one side only fails 16 checks at ONEBIT_AUDIO_THREADS=1,2,4 -- so both sides get them. Same glob
    # argument: a new tests/audio_*.cpp is picked up, and the named targets are the ones whose TU is not named audio_*.
    file(GLOB _onebit_audio_test_srcs CONFIGURE_DEPENDS tests/audio_*.cpp tests/whisper_*.cpp)
    if(_onebit_audio_test_srcs)
        set_source_files_properties(${_onebit_audio_test_srcs} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
    foreach(_t audio_parallel_test audio_ops_test audio_exec_test audio_mel_test audio_kernel_shapes
             audio_device_gemm_test whisper_transcribe)
        if(TARGET ${_t})
            target_compile_options(${_t} PRIVATE -mavx2 -mfma)
        endif()
    endforeach()
endif()
target_include_directories(audio_launch_plan_test PRIVATE npu/forward/include npu/target npu/plan)
target_link_libraries(audio_launch_plan_test PRIVATE nlohmann_json::nlohmann_json)
add_test(NAME whisper_ids COMMAND whisper_ids_test)
add_test(NAME audio_kernel_roles COMMAND audio_kernel_roles_test)
add_test(NAME audio_pack COMMAND audio_pack_test)
add_test(NAME audio_device_gemm COMMAND audio_device_gemm_test)
add_test(NAME audio_npu_gemm COMMAND audio_npu_gemm_test)
# engine#1783 / #3036 review: the packed-weight cache's identity (content-hashed graph and kernels) and its refusals
add_executable(whisper_npu_wcache_test tests/whisper_npu_wcache_test.cpp)
target_include_directories(whisper_npu_wcache_test PRIVATE tools npu npu/forward/include npu/target npu/plan)
target_link_libraries(whisper_npu_wcache_test PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
add_test(NAME whisper_npu_wcache COMMAND whisper_npu_wcache_test)
set_tests_properties(whisper_npu_wcache PROPERTIES SKIP_RETURN_CODE 77)  # a Windows build skips it (engine#3883)
# engine#1783: the batched int8 launch's host loops (threaded, AVX2) against the scalar loops they replace, device-free.
add_executable(npu_rows_host_test tests/npu_rows_host_test.cpp)
target_include_directories(npu_rows_host_test PRIVATE npu)
add_test(NAME npu_rows_host COMMAND npu_rows_host_test)
add_test(NAME audio_launch_plan COMMAND audio_launch_plan_test)
add_test(NAME whisper_transcribe_jfk COMMAND whisper_transcribe)
set_tests_properties(whisper_transcribe_jfk PROPERTIES
    ENVIRONMENT "ONEBIT_TEST_WHISPER_IDS_FILE=${CMAKE_SOURCE_DIR}/tests/data/whisper-jfk-ids.json"
    SKIP_RETURN_CODE 77 TIMEOUT 1800)
add_test(NAME whisper_transcribe_jfk_lv3
         COMMAND ${CMAKE_SOURCE_DIR}/tests/whisper_lv3_row.sh $<TARGET_FILE:whisper_transcribe>
                 ${CMAKE_SOURCE_DIR}/tests/data/whisper-jfk-ids.json)
set_tests_properties(whisper_transcribe_jfk_lv3 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
add_test(NAME audio_kernel_plan
         COMMAND bash ${CMAKE_SOURCE_DIR}/tests/audio_kernel_plan.sh $<TARGET_FILE:audio_kernel_shapes>)
set_tests_properties(audio_kernel_plan PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME audio_parallel COMMAND audio_parallel_test)
set_tests_properties(audio_exec PROPERTIES SKIP_RETURN_CODE 77)
set_tests_properties(onnx_graph PROPERTIES SKIP_RETURN_CODE 77)
# The private NPU route registry (npu/private_route.h), without an add-on.
add_executable(npu_private_route_test tests/npu_private_route_test.cpp)
target_link_libraries(npu_private_route_test PRIVATE onebit_npu)
add_test(NAME npu_private_route COMMAND npu_private_route_test)
# `1bit npu-pack` is host-only: it reads a vendor pack's weights and writes our container,
# so it belongs to a build without the device lane too (docs/npu.md, "OGA packs").
target_link_libraries(onebit PRIVATE onebit_npu)
target_compile_definitions(onebit PRIVATE ONEBIT_NPU_HOST)
# engine#3860: `serve -m <pack dir>` imports a Ryzen AI OGA pack once and serves the container, so serve
# needs the importer in the same binary (app/oga_pack.cpp).  Host-only, like npu-pack: it reads a pack
# and writes a container, and runs no kernel.
target_sources(onebit PRIVATE app/oga_pack.cpp)
add_executable(oga_pack_test tests/oga_pack_test.cpp app/oga_pack.cpp)
target_link_libraries(oga_pack_test PRIVATE onebit_npu)
target_include_directories(oga_pack_test PRIVATE app)
target_compile_definitions(oga_pack_test PRIVATE ONEBIT_NPU_HOST)
add_test(NAME oga_pack COMMAND oga_pack_test)
# ci.yml builds a fixed target list, and a test whose binary was never built reports "Not Run" instead of
# running (tools/ci/ci_targets_check.py fails on exactly that). Making the test a dependency of `onebit`
# keeps this row in the configuration CI creates without a workflow edit; the same route
# `add_dependencies(onebit onebit_npu_forward_syntax)` above takes.
add_dependencies(onebit oga_pack_test)
# The wiring, not the header: `1bit serve -m <pack>` twice against a scratch cache. Needs only the built
# binary, so it runs in CI (where onebit has no NPU lane) and asserts the import/reuse lines and the cache.
add_test(NAME oga_pack_serve COMMAND ${CMAKE_SOURCE_DIR}/tests/oga_pack_serve_test.sh
         $<TARGET_FILE:onebit> $<TARGET_FILE:oga_pack_test>)
# engine#3859: `1bit onnx-info` reads an ORT GenAI text-generation package (genai_config.json + the
# decoder's .onnx, int4/int8 MatMulNBits weights) and prints the repack plan, refusing by name every
# weight it cannot express. Host-only like npu-pack: it maps a graph and reads a JSON, no kernel.
# It shares both readers instead of growing its own -- the graph from npu/onnx_graph.h, the GGUF names
# from app/hf2gguf.cpp -- so the sources are the two files and nothing else.
target_sources(onebit PRIVATE onnx/genai.cpp onnx/repack.cpp app/genai_pack.cpp app/audio_verb.cpp)
target_link_libraries(onebit PRIVATE onebit_whisper_text)
target_include_directories(onebit PRIVATE ${CMAKE_SOURCE_DIR}/onnx ${CMAKE_SOURCE_DIR}/app
                                          ${CMAKE_BINARY_DIR}/generated)
add_executable(onnx_genai_test tests/onnx_genai_test.cpp onnx/genai.cpp onnx/repack.cpp app/hf2gguf.cpp)
target_include_directories(onnx_genai_test PRIVATE ${CMAKE_SOURCE_DIR}/onnx ${CMAKE_SOURCE_DIR}/app
                                                   ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(onnx_genai_test PRIVATE onebit_npu onebit_laya nlohmann_json::nlohmann_json)
target_compile_definitions(onnx_genai_test PRIVATE ONEBIT_NPU_HOST)
# CI builds `onebit` and nothing else from here, so the row rides along with it (ci_targets_check).
add_dependencies(onebit onnx_genai_test)
# The fixture arm always runs (no model, no device). The arm that reads a real package is opt-in through
# ONEBIT_ONNX_GENAI, so a runner with no model still proves the reader and a lane can point it at one.
add_test(NAME onnx_genai COMMAND onnx_genai_test)
if(ONEBIT_ONNX_GENAI)
    set_tests_properties(onnx_genai PROPERTIES ENVIRONMENT "ONEBIT_ONNX_GENAI=${ONEBIT_ONNX_GENAI}")
endif()
# engine#3859: the write half -- the same fixture package repacked into a GGUF, then read back out of
# that GGUF and checked against the package's own arithmetic (Q4_1's (d, m), Q8_0's code offsets, the
# re-quantised arm, and a computed weight writing nothing).
add_executable(onnx_repack_test tests/onnx_repack_test.cpp onnx/genai.cpp onnx/repack.cpp app/hf2gguf.cpp)
target_include_directories(onnx_repack_test PRIVATE ${CMAKE_SOURCE_DIR}/onnx ${CMAKE_SOURCE_DIR}/app
                                                   ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(onnx_repack_test PRIVATE onebit_npu onebit_laya nlohmann_json::nlohmann_json)
target_compile_definitions(onnx_repack_test PRIVATE ONEBIT_NPU_HOST)
add_dependencies(onebit onnx_repack_test)
add_test(NAME onnx_repack COMMAND onnx_repack_test)
# engine#3859's last step: `serve -m <package>` repacks once into the model cache and reuses it. The repacker
# is injected, so this needs no package, no device and no runtime -- it holds the detection (and that an OGA
# pack is NOT one), the cache key, the reuse, and that a refused package caches nothing.
add_executable(genai_pack_test tests/genai_pack_test.cpp app/genai_pack.cpp)
target_include_directories(genai_pack_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(genai_pack_test PRIVATE onebit_npu onebit_q4nx_cache nlohmann_json::nlohmann_json)
add_dependencies(onebit genai_pack_test)
add_test(NAME genai_pack COMMAND genai_pack_test)
# engine#3864: a vendor-compiled image pack (`-amdnpu`, `-medusa`) is refused by name, in the same binary and
# on the same detection, so the row belongs here beside the pack rows.
add_test(NAME serve_vendor_pack_refusal COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_vendor_pack_refusal_test.sh
         $<TARGET_FILE:onebit>)
set_tests_properties(serve_vendor_pack_refusal PROPERTIES ENVIRONMENT "ONEBIT_BIN=$<TARGET_FILE:onebit>")
endif()  # ONEBIT_NPU_HOST

# engine#3855: app/osmos_pack.* resolves a libosmos pack (osmos.json) to its stock GGUF, or assembles delta/patch
# into the model cache; synthetic GGUFs only, no model/device. Registered outside ONEBIT_NPU_HOST: osmos_pack.cpp
# is linked into every 1bit (serve's pack route is not an NPU-host feature).
add_executable(osmos_pack_test tests/osmos_pack_test.cpp app/osmos_pack.cpp)
target_include_directories(osmos_pack_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(osmos_pack_test PRIVATE onebit_q4nx_cache nlohmann_json::nlohmann_json)
add_dependencies(onebit osmos_pack_test)
add_test(NAME osmos_pack COMMAND osmos_pack_test)
# engine#4166 S4: app/exl3_loader.* parses an EXL3 checkpoint directory (config.json + safetensors index/headers),
# validates the trellis/scales inventory and maps HF tensor names through config/exl3-graphs.json; CPU only, no
# kernels, no decode. Synthetic safetensors fixtures in the unit row; the real-checkpoint oracle row
# (tests/exl3_loader_oracle_test.py) skips (77) when ONEBIT_EXL3_TEST_MODEL is unset, and decodes mapped tensors with
# tools/exl3_oracle.py when a pair is on disk.
add_executable(exl3_loader_test tests/exl3_loader_test.cpp app/exl3_loader.cpp)
target_include_directories(exl3_loader_test PRIVATE ${CMAKE_SOURCE_DIR}/app ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(exl3_loader_test PRIVATE nlohmann_json::nlohmann_json)
add_dependencies(onebit exl3_loader_test)
add_test(NAME exl3_loader COMMAND exl3_loader_test)
add_test(NAME exl3_loader_oracle COMMAND python3 ${CMAKE_SOURCE_DIR}/tests/exl3_loader_oracle_test.py
         $<TARGET_FILE:exl3_loader_test> WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
set_tests_properties(exl3_loader_oracle PROPERTIES SKIP_RETURN_CODE 77)
add_test(NAME exl3_loader_serve COMMAND bash ${CMAKE_SOURCE_DIR}/tests/exl3_loader_serve_test.sh
         $<TARGET_FILE:onebit> $<TARGET_FILE:exl3_loader_test>)

# Device-free: `tests/serve_kill_tree_test.sh` drives the helper against a synthetic wrapper, so this needs neither
# the NPU host lane nor Python -- registered unconditionally. It sat inside ONEBIT_NPU_HOST /
# Python3_Interpreter_FOUND by accident (appended next to route_port_lock in engine #1653), which silently
# unregistered it in any build with -DONEBIT_NPU_HOST=OFF.
# Ending a serve must end the process that holds the memory: `1bit serve` is a wrapper and the model lives in the
# `llama-server` child (engine #1653 review). Device-free: it drives the helper against a synthetic wrapper.
add_test(NAME serve_kill_tree COMMAND ${CMAKE_SOURCE_DIR}/tests/serve_kill_tree_test.sh)

# The NPU forward library: one source list and one link interface, built against a runtime target named by the
# caller. if(ONEBIT_NPU) builds onebit_npu_forward against the private runtime; a configure without it (CI)
# builds onebit_npu_forward_ci against onnx/ep/npu_runtime_ci_stub.cpp, whose device calls throw -- enough for
# the host-GEMM forward (init_host), which never opens the device (engine#1946).
option(ONEBIT_NPU_DEBUG_DUMPS "NPU forward: env-named debug dumps (developer builds)" OFF)
function(onebit_npu_forward_library name runtime)
    add_library(${name} STATIC
        # gemm_q8_raw / gemm_f32: the int8 GEMM the ONNX EP's QDQ leg uses, and now the embedding route's
        # ternary linears on the array (engine#1311). Its own probe checks the accumulators are exact.
        npu/ort/onebit_npu_gemm.cpp
        npu/forward/src/model.c
        npu/forward/src/q4nx_dequant.c
        npu/forward/src/q4nx_pack.c
        # The production weight packer, extracted from I8Ctx so it can be tested without the device runtime (#1416).
        npu/forward/src/q4nx_pack_blocked.cpp
        # The lm-head image cache (engine#1716): the file format, and the load-or-pack a serve calls per head tile.
        npu/forward/src/q4nx_head_image.c
        npu/forward/src/q4nx_head_tile_cache.cpp
        npu/forward/src/q4nx_semantics.c
        npu/forward/src/q4nx_forward.cpp
        # Qwen4 host-float blocks the forward calls (HC mixer, QSA indexer, PLE n-gram hash).
        npu/forward/src/q4nx_qwen4_hc.cpp
        npu/forward/src/q4nx_qwen4_qsa.cpp
        npu/forward/src/q4nx_qwen4_ple.cpp
        # The NPU target interface and this box's target (engine#799 P4): the model keeps the maths, the
        # target keeps the runtime, the kernels and the weight residency.
        npu/target/xdna/xdna_target.cpp)
    # The Q4NX pack and dequant loops carry `#pragma omp parallel for`; without the
    # OpenMP flags those compile to serial code. Wire it in (both C and C++ sources)
    # so they actually use the cores.
    find_package(OpenMP)
    if(OpenMP_C_FOUND AND OpenMP_CXX_FOUND)
        target_link_libraries(${name} PUBLIC OpenMP::OpenMP_C OpenMP::OpenMP_CXX)
    endif()
    # NPU_INFER_DUMP_ATTN / _LN / _HEAD write debug dumps to a path taken from the environment;
    # only debug builds carry them (ONEBIT_NPU_DEBUG_DUMPS)
    if(ONEBIT_NPU_DEBUG_DUMPS)
        target_compile_definitions(${name} PRIVATE NPU_INFER_DEBUG_DUMPS)
    endif()
    target_include_directories(${name} SYSTEM PUBLIC
        npu/forward/include npu/forward/engine-src npu ${CMAKE_CURRENT_SOURCE_DIR})
    # plan.json (npu/plan/plan.h, engine #799 P1) is read with nlohmann's parser, and the header is
    # part of this library's interface, so the dependency is PUBLIC.
    # engine#1185: the forward converts an imported q4nx-2 container to the device's 5,120-byte
    # q4_1 form before model_load (npu/q4nx_device.cpp, onebit_npu), so the host layer is part of
    # this library's link interface.
    target_link_libraries(${name} PUBLIC onebit_npu ${runtime} nlohmann_json::nlohmann_json dl
                                                  pthread m)
endfunction()

# The lane itself: needs the NPU runtime and an XDNA NPU to run.
option(ONEBIT_NPU "Build the NPU lane (needs the private NPU runtime: ONEBIT_NPU_RT_LIB or ONEBIT_NPU_RT_DIR)" OFF)
# The NPU code compiles against one runtime (npu/rt.h, docs/npu.md "The runtime"): our own runtime,
# which is not part of this repository, behind our public header npu/npu_rt_api.h. It comes one of
# two ways, exactly one of which must be set:
#   ONEBIT_NPU_RT_LIB  a prebuilt static library (libnpu_rt_api.a) that implements npu_rt_api.h;
#                      no runtime source or private header is needed.
#   ONEBIT_NPU_RT_DIR  the runtime's private sources (npu_rt.h, npu_rt.cpp, npu_rt_api.cpp), built
#                      here into the static library onebit_npu_rt. npu_rt.h stays on that library's
#                      own include path only; the engine's sources see npu_rt_api.h.
# The release build takes the runtime from the pinned private checkout in config/npu-runtime.config
# (scripts/fetch-private.sh); the engine has that one NPU runtime and no other.
set(ONEBIT_NPU_RUNTIME "own" CACHE STRING "NPU runtime: own (the only value)")
set_property(CACHE ONEBIT_NPU_RUNTIME PROPERTY STRINGS own)
set(ONEBIT_NPU_RT_DIR "" CACHE PATH "Directory with the NPU runtime's private sources: npu_rt.h, npu_rt.cpp, npu_rt_api.cpp")
set(ONEBIT_NPU_RT_LIB "" CACHE FILEPATH "Prebuilt NPU runtime static library implementing npu/npu_rt_api.h (libnpu_rt_api.a)")
if(NOT ONEBIT_NPU_RUNTIME STREQUAL "own")
    message(FATAL_ERROR "ONEBIT_NPU_RUNTIME must be own, not '${ONEBIT_NPU_RUNTIME}': the engine has one "
                        "NPU runtime, its own (docs/npu.md, \"The runtime\")")
endif()
if(ONEBIT_NPU AND NOT ONEBIT_NPU_HOST)
    message(FATAL_ERROR "ONEBIT_NPU needs ONEBIT_NPU_HOST=ON")
endif()
# The option's refusals (bad value, no runtime directory); needs no NPU runtime, runs in CI.
if(ONEBIT_NPU_HOST AND NOT WIN32)
    add_test(NAME npu_runtime_option
             COMMAND ${CMAKE_SOURCE_DIR}/tests/npu_runtime_option.sh ${CMAKE_SOURCE_DIR} ${FETCHCONTENT_BASE_DIR})
    set_tests_properties(npu_runtime_option PROPERTIES TIMEOUT 300)
endif()
if(ONEBIT_NPU)
    # The public binary drop carries the runtime already compiled (libnpu_rt_api.a behind
    # npu/npu_rt_api.h), for a source build that has no private runtime sources
    # (docs/releases.md, "The public binary drop").
    if(NOT ONEBIT_NPU_RT_LIB AND NOT ONEBIT_NPU_RT_DIR AND ONEBIT_BINARY_DROP_NPU_LIB)
        set(ONEBIT_NPU_RT_LIB "${ONEBIT_BINARY_DROP_NPU_LIB}")
        message(STATUS "ONEBIT_NPU: runtime from the binary drop: ${ONEBIT_NPU_RT_LIB}")
    endif()
    if(ONEBIT_NPU_RT_LIB AND ONEBIT_NPU_RT_DIR)
        message(FATAL_ERROR "ONEBIT_NPU takes one NPU runtime: set ONEBIT_NPU_RT_LIB or ONEBIT_NPU_RT_DIR, "
                            "not both (docs/npu.md, \"The NPU runtime\")")
    endif()
    find_package(Threads REQUIRED)
    if(ONEBIT_NPU_RT_LIB)
        if(NOT EXISTS "${ONEBIT_NPU_RT_LIB}" OR IS_DIRECTORY "${ONEBIT_NPU_RT_LIB}")
            message(FATAL_ERROR "ONEBIT_NPU_RT_LIB='${ONEBIT_NPU_RT_LIB}' is not a library file "
                                "(docs/npu.md, \"The NPU runtime\")")
        endif()
        add_library(onebit_npu_rt_prebuilt STATIC IMPORTED)
        set_target_properties(onebit_npu_rt_prebuilt PROPERTIES IMPORTED_LOCATION "${ONEBIT_NPU_RT_LIB}")
        add_library(onebit_npu_rt INTERFACE)
        target_link_libraries(onebit_npu_rt INTERFACE onebit_npu_rt_prebuilt Threads::Threads)
        target_include_directories(onebit_npu_rt INTERFACE ${CMAKE_SOURCE_DIR}/npu)
        target_compile_definitions(onebit_npu_rt INTERFACE ONEBIT_NPU_RUNTIME_OWN)
    else()
        if(NOT EXISTS "${ONEBIT_NPU_RT_DIR}/npu_rt.h" OR NOT EXISTS "${ONEBIT_NPU_RT_DIR}/npu_rt.cpp"
           OR NOT EXISTS "${ONEBIT_NPU_RT_DIR}/npu_rt_api.cpp")
            message(FATAL_ERROR "ONEBIT_NPU needs the NPU runtime: ONEBIT_NPU_RT_LIB must name its prebuilt "
                                "library, or ONEBIT_NPU_RT_DIR must hold npu_rt.h, npu_rt.cpp and npu_rt_api.cpp "
                                "(ONEBIT_NPU_RT_DIR='${ONEBIT_NPU_RT_DIR}'). The runtime is private; "
                                "without it, build with ONEBIT_NPU=OFF (docs/npu.md, \"The NPU runtime\")")
        endif()
        add_library(onebit_npu_rt STATIC ${ONEBIT_NPU_RT_DIR}/npu_rt.cpp ${ONEBIT_NPU_RT_DIR}/npu_rt_api.cpp)
        # npu_rt.h: this library's own include path only (PRIVATE), never the engine's.
        target_include_directories(onebit_npu_rt SYSTEM PRIVATE ${ONEBIT_NPU_RT_DIR})
        target_include_directories(onebit_npu_rt PUBLIC ${CMAKE_SOURCE_DIR}/npu)
        target_compile_definitions(onebit_npu_rt PUBLIC ONEBIT_NPU_RUNTIME_OWN)
        target_link_libraries(onebit_npu_rt PUBLIC Threads::Threads)
        # pyxrt for 1bit OS (docs/npu-iron-air.md): the Python module AMD's mlir-aie / IRON and mlir-air host code
        # imports, on the NPU runtime, full-ELF flow only. Built from the runtime's sources when they carry it
        # (python/pyxrt_npu_rt.cpp) and pybind11 and the build Python's headers are found; packaged as
        # python/pyxrt.<abi>.so (scripts/package-linux.sh). The build Python must be 1bit OS's (3.14).
        # ONEBIT_PYXRT: AUTO builds it when it can (a WARNING otherwise), ON makes a missing prerequisite a configure
        # error (the release: scripts/weekly.sh), OFF skips it.
        set(ONEBIT_PYXRT AUTO CACHE STRING "Build python/pyxrt from the NPU runtime's sources: AUTO, ON or OFF")
        set_property(CACHE ONEBIT_PYXRT PROPERTY STRINGS AUTO ON OFF)
        if(NOT ONEBIT_PYXRT STREQUAL "OFF")
            set(_pyxrt_why "")
            if(NOT EXISTS "${ONEBIT_NPU_RT_DIR}/python/pyxrt_npu_rt.cpp")
                set(_pyxrt_why "the runtime at ONEBIT_NPU_RT_DIR carries no python/pyxrt_npu_rt.cpp")
            else()
                find_package(Python3 COMPONENTS Interpreter Development.Module)
                find_package(pybind11 CONFIG QUIET)
                if(NOT Python3_Development.Module_FOUND OR NOT pybind11_FOUND)
                    set(_pyxrt_why "needs pybind11 and the headers of '${Python3_EXECUTABLE}'")
                endif()
            endif()
            if(_pyxrt_why STREQUAL "")
                pybind11_add_module(onebit_pyxrt MODULE ${ONEBIT_NPU_RT_DIR}/python/pyxrt_npu_rt.cpp
                                    ${ONEBIT_NPU_RT_DIR}/npu_rt.cpp)
                set_target_properties(onebit_pyxrt PROPERTIES OUTPUT_NAME pyxrt
                                      LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/python)
                target_include_directories(onebit_pyxrt SYSTEM PRIVATE ${ONEBIT_NPU_RT_DIR})
                target_compile_features(onebit_pyxrt PRIVATE cxx_std_20)
                target_link_libraries(onebit_pyxrt PRIVATE Threads::Threads)
                message(STATUS "ONEBIT_NPU: pyxrt for ${Python3_EXECUTABLE} (${Python3_VERSION}) -> python/")
            elseif(ONEBIT_PYXRT STREQUAL "ON")
                message(FATAL_ERROR "ONEBIT_PYXRT=ON: pyxrt cannot be built: ${_pyxrt_why}")
            else()
                message(WARNING "ONEBIT_NPU: pyxrt NOT built (${_pyxrt_why}); the payload will not carry python/pyxrt")
            endif()
        endif()
    endif()
    add_library(onebit_npu_lane STATIC npu/lane.cpp npu/generate.cpp)
    target_link_libraries(onebit_npu_lane PUBLIC onebit_npu onebit_npu_rt)
    target_sources(onebit PRIVATE app/unified.cpp)
    target_link_libraries(onebit PRIVATE onebit_npu_lane)
    target_compile_definitions(onebit PRIVATE ONEBIT_NPU)
    # The shim compiles against the runtime (and runs without an NPU: it only builds objects and
    # checks the API surface the engine uses).
    add_executable(npu_rt_shim_test tests/npu_rt_shim_test.cpp)
    target_link_libraries(npu_rt_shim_test PRIVATE onebit_npu_lane)
    add_test(NAME npu_rt_shim COMMAND npu_rt_shim_test)
    # xdna-driver#3: how long after a client dies does the next hardware context create succeed? `hold` is the victim a
    # SIGKILL is aimed at, `wait` measures the recovery through npu_rt's own create path (npu_rt_retry.h). Not a ctest
    # row: it needs a device and a deliberate kill, so it is a tool a lane runs under an npu-hold ticket.
    add_executable(npu_ctx_create_probe tools/npu_ctx_create_probe.cpp)
    target_link_libraries(npu_ctx_create_probe PRIVATE onebit_npu_lane)
    # engine#3759: which columns each hardware context holds, and whether it was migrated or preempted -- the driver's own
    # answer to "spatial or time-shared" (DRM_IOCTL_AMDXDNA_GET_ARRAY / HW_CONTEXT_ALL). Needs only the kernel uapi header,
    # not the runtime. A tool, not a ctest row: it lists live contexts, so it is run beside serving clients, as root.
    # The header alone is not enough: GET_ARRAY / HW_CONTEXT_ALL / hwctx_entry came after amdxdna_accel.h itself, so an
    # older linux-libc-dev would pass an include check and then fail to compile (review cl-air); probe the symbols.
    include(CheckSourceCompiles)
    check_source_compiles(C "
#include <sys/ioctl.h>
#include <drm/amdxdna_accel.h>
int main(void) { struct amdxdna_drm_hwctx_entry e; struct amdxdna_drm_query_aie_metadata m; (void)e; (void)m;
  return DRM_AMDXDNA_HW_CONTEXT_ALL + (int)DRM_IOCTL_AMDXDNA_GET_ARRAY + DRM_AMDXDNA_QUERY_AIE_METADATA; }" ONEBIT_HAVE_AMDXDNA_UAPI)
    if(ONEBIT_HAVE_AMDXDNA_UAPI)
        add_executable(npuctx tools/npuctx.c)
    endif()
    # engine#753: does the engine EXECUTE on a dma-buf it did not allocate? This one does open the device (it imports a udmabuf and
    # hands the exporter's mapping to the runtime), so it takes the kernel ELF as an argument and SKIPS (77) without one -- a box
    # with no ELF registers a skip rather than a red row, the same rule as the other device-dependent rows.
    add_executable(npu_dmabuf_import_test tests/npu_dmabuf_import_test.cpp)
    target_link_libraries(npu_dmabuf_import_test PRIVATE onebit_npu_lane)
    # No argument, so the row SKIPS (77). It used to be registered with an empty string, which the test's `argc < 2` guard
    # does not see -- argv[1] was "" and the row failed with `invalid program file (code 401)` instead of skipping, on every
    # box without an ELF to pass (engine#3003 review).
    add_test(NAME npu_dmabuf_import COMMAND npu_dmabuf_import_test)
    set_tests_properties(npu_dmabuf_import PROPERTIES SKIP_RETURN_CODE 77)

    # npu-kernels#142: process-owned memory as an NPU buffer (`ext::bo(device, void* host, size_t)`),
    # shared with the GPU via hipHostRegister on the same pages. Like npu_dmabuf_import_test it takes
    # an ELF (plus M K N) and SKIPS (77) without one; the executing test is under an npu-hold ticket.
    # The small HIP kernel is a dlopen'd helper built by hipcc when the ROCm toolchain is present;
    # without hipcc the test still builds and the device arm says the helper is missing.
    add_executable(npu_userptr_bo_test tests/npu_userptr_bo_test.cpp)
    target_link_libraries(npu_userptr_bo_test PRIVATE onebit_npu_lane ${CMAKE_DL_LIBS})
    find_program(ONEBIT_USERPTR_HIPCC NAMES hipcc
                 HINTS ${ONEBIT_HRX_TOOLCHAIN}/bin /opt/rocm-therock/bin /opt/rocm/bin)
    if(ONEBIT_USERPTR_HIPCC)
        set(ONEBIT_USERPTR_HIP_ARCH "gfx1151" CACHE STRING "offload arch for tests/npu_userptr_hip_kernel.hip")
        set(_npu_userptr_hip_helper "${CMAKE_CURRENT_BINARY_DIR}/npu_userptr_hip_helper.so")
        add_custom_command(OUTPUT "${_npu_userptr_hip_helper}"
            COMMAND "${ONEBIT_USERPTR_HIPCC}" -O2 -fPIC -shared --offload-arch=${ONEBIT_USERPTR_HIP_ARCH}
                    "${CMAKE_SOURCE_DIR}/tests/npu_userptr_hip_kernel.hip" -o "${_npu_userptr_hip_helper}"
            DEPENDS "${CMAKE_SOURCE_DIR}/tests/npu_userptr_hip_kernel.hip"
            COMMENT "Building the HIP helper for npu_userptr_bo_test")
        add_custom_target(npu_userptr_hip_helper ALL DEPENDS "${_npu_userptr_hip_helper}")
        add_dependencies(npu_userptr_bo_test npu_userptr_hip_helper)
    endif()
    add_test(NAME npu_userptr_bo COMMAND npu_userptr_bo_test)
    set_tests_properties(npu_userptr_bo PROPERTIES SKIP_RETURN_CODE 77)

    # The w4g32 prefill kernel (q4nx_w4g32.h, NPU_W4_PREFILL), bit-exact on the device against the CPU reference over a
    # seed set and the edge set (|P| at the int16 bound, |C| at the int32 bound MAGMAX picks).  W4G32_GATE="<elf> M K N"
    # names the ELF; unset it SKIPS (77).  It submits to the NPU: run it inside an npu-hold ticket.
    add_executable(npu_w4g32_gate_test tests/npu_w4g32_gate_test.cpp)
    target_include_directories(npu_w4g32_gate_test PRIVATE ${CMAKE_SOURCE_DIR}/npu/forward/include)
    target_link_libraries(npu_w4g32_gate_test PRIVATE onebit_npu_lane)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(npu_w4g32_gate_test PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_test(NAME npu_w4g32_gate COMMAND npu_w4g32_gate_test)
    set_tests_properties(npu_w4g32_gate PROPERTIES SKIP_RETURN_CODE 77)

    # The model-generic forward (npu/forward): the GGUF-on-NPU serve route
    # (docs/npu.md, "Open"). q4nx_forward.cpp + its Q4NX dequant/pack/semantics
    # + model loader, against the engine tree's I8Ctx header.
# ── 1-bit sentence embeddings on the NPU (engine#1311) ────────────────────────────────────────
# The encoder's ternary linears run as int8 GEMMs through the engine's own NPU GEMM (npu/ort/
# onebit_npu_gemm.cpp, the same call the ONNX EP's QDQ leg uses), so a device row can be produced from the
# tree: encode a fixed sentence list and compare with the reference vectors.
if(ONEBIT_NPU)
    # The decoder's precomputed-embedding entry point (npu/forward/embeds_equiv_probe.cpp): rows built from the
    # model's own table must give byte-identical logits to the token-id path, on the host and on the array.
    # The three-plane (MRoPE) position input: equal planes must be byte-identical to plain RoPE, different planes
    # must move the logits (npu/forward/mrope_planes_probe.cpp).
    # The wiring a vision-conditioned prompt needs on the engine side: vision rows + 3-plane positions + deepstack
    # sets through step_batch_embeds(), then a greedy decode (npu/forward/hybrid_prompt_probe.cpp).
    add_executable(hybrid_prompt_probe npu/forward/hybrid_prompt_probe.cpp)
    target_include_directories(hybrid_prompt_probe PRIVATE ${CMAKE_SOURCE_DIR}/npu
        ${CMAKE_SOURCE_DIR}/npu/forward/include ${CMAKE_SOURCE_DIR}/npu/forward/engine-src)
    target_link_libraries(hybrid_prompt_probe PRIVATE onebit_npu_forward onebit_npu_rt)
    # engine#1788: one picture and one question through a MiniCPM-V 4.7 pack with every step the engine's own
    # (plan, resize, host tower, prompt tokens, canvas positions, then step_batch_embeds on the text model).
    add_executable(minicpm_image_probe npu/forward/minicpm_image_probe.cpp)
    target_include_directories(minicpm_image_probe PRIVATE ${CMAKE_SOURCE_DIR}/npu
        ${CMAKE_SOURCE_DIR}/npu/forward/include ${CMAKE_SOURCE_DIR}/npu/forward/engine-src)
    target_link_libraries(minicpm_image_probe PRIVATE onebit_npu onebit_npu_forward onebit_npu_rt)
    add_executable(mrope_planes_probe npu/forward/mrope_planes_probe.cpp)
    target_include_directories(mrope_planes_probe PRIVATE ${CMAKE_SOURCE_DIR}/npu
        ${CMAKE_SOURCE_DIR}/npu/forward/include ${CMAKE_SOURCE_DIR}/npu/forward/engine-src)
    target_link_libraries(mrope_planes_probe PRIVATE onebit_npu_forward onebit_npu_rt)
    add_executable(embeds_equiv_probe npu/forward/embeds_equiv_probe.cpp)
    target_include_directories(embeds_equiv_probe PRIVATE ${CMAKE_SOURCE_DIR}/npu
        ${CMAKE_SOURCE_DIR}/npu/forward/include ${CMAKE_SOURCE_DIR}/npu/forward/engine-src)
    target_link_libraries(embeds_equiv_probe PRIVATE onebit_npu_forward onebit_npu_rt)
    add_executable(embed_npu_gate_probe npu/embed/embed_gate_probe.cpp app/embed_model.cpp
                   npu/ort/onebit_npu_gemm.cpp)
    # npu/ort/onebit_npu_gemm.cpp includes "q4nx_pack.h": npu/forward/include has the forward pack API
    # (q4nx_elf_arg_sizes_for / q4nx_gemv_family / q4nx_pack_B_int8_blocked) while npu/q4nx_pack.h is the
    # pack-side API with the same name, so forward/include must come first (BACKLOG 422).
    target_include_directories(embed_npu_gate_probe PRIVATE ${CMAKE_SOURCE_DIR}/app
        ${CMAKE_SOURCE_DIR}/npu/forward/include ${CMAKE_SOURCE_DIR}/npu
        ${CMAKE_SOURCE_DIR}/npu/forward/engine-src ${CMAKE_SOURCE_DIR}/npu/ort ${CMAKE_SOURCE_DIR}/npu/embed)
    target_compile_definitions(embed_npu_gate_probe PRIVATE ONEBIT_NPU_RUNTIME_OWN)
    target_link_libraries(embed_npu_gate_probe PRIVATE onebit_npu_forward onebit_npu_rt
        nlohmann_json::nlohmann_json)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(embed_npu_gate_probe PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

    # The library body is onebit_npu_forward_library() (defined above the runtime options), so the CI build of the
    # same sources against the runtime stub (engine#1946) cannot drift from this one.
    onebit_npu_forward_library(onebit_npu_forward onebit_npu_rt)
    # engine#1783: whisper_transcribe with the encoder's products on the NPU (ONEBIT_WHISPER_NPU_KERNELS=<dir>).
    add_executable(whisper_transcribe_npu tools/whisper_transcribe.cpp)
    target_compile_definitions(whisper_transcribe_npu PRIVATE ONEBIT_WHISPER_NPU)
    target_include_directories(whisper_transcribe_npu PRIVATE npu/forward/include npu/target tools)
    target_link_libraries(whisper_transcribe_npu PRIVATE onebit_npu_forward onebit_npu_rt)
    target_sources(onebit PRIVATE app/forward_serve.cpp app/stb_image_impl.cpp)   # engine#2324: stb_image for pictures
    target_include_directories(onebit PRIVATE ${stb_SOURCE_DIR})
    # engine#1781: forward-serve --spec-draft runs a DFlash draft package (npu/dflash_head.h) as its drafter.
    target_sources(onebit PRIVATE npu/dflash_forward.cpp npu/dflash_draft.cpp)
    # engine#2111: the usage object's pure function, its own TU so tests/serve_usage_test.cpp can link it without
    # dragging in npu/rt.h (see cmake/tests-serve-usage.cmake).
    target_sources(onebit PRIVATE app/serve_usage.cpp)
    # app/embed_serve.cpp's device path includes npu/embed/embed_npu.h (engine#1311): the embedding route's
    # ternary linears on the array, through the same int8 GEMM the forward links.
    target_include_directories(onebit PRIVATE ${CMAKE_SOURCE_DIR}/npu/embed ${CMAKE_SOURCE_DIR}/app
        ${CMAKE_SOURCE_DIR}/npu/ort)
    target_link_libraries(onebit PRIVATE onebit_npu_forward)
    set(ONEBIT_NPU_KERNELS "" CACHE PATH "Kernel directory (layer_ctx{1,2,17}.elf, lmhead.elf, layer.pdi)")
    # step_batch_all(): per-row logits from ONE batched pass -- the contract speculative verification
    # rests on (a draft token is accepted only when the model's own choice at that position matches it).
    # Host-GEMM mode, no device; needs a Q4NX container, so it skips (77) unless ONEBIT_TEST_Q4NX names one.
    add_executable(mtp_batch_all_test tests/mtp_batch_all_test.cpp)
    target_include_directories(mtp_batch_all_test PRIVATE npu/forward/include)
    target_link_libraries(mtp_batch_all_test PRIVATE onebit_npu_forward)
    add_dependencies(npu_sampling_test mtp_batch_all_test)
    add_test(NAME mtp_batch_all COMMAND mtp_batch_all_test)
    # The batched GDN recurrence is head-major (one parallel region per layer, not per layer AND row); the engine
    # asserts the two nestings agree bit for bit under NPU_GDN_CHECK=1, so this test enables it and makes the
    # batched path run.  Host-GEMM, no device; skips (77) unless ONEBIT_TEST_Q4NX names a linear-attention
    # container.
    add_executable(gdn_batch_order_test tests/gdn_batch_order_test.cpp)
    target_include_directories(gdn_batch_order_test PRIVATE npu/forward/include)
    target_link_libraries(gdn_batch_order_test PRIVATE onebit_npu_forward)
    add_dependencies(npu_sampling_test gdn_batch_order_test)
    add_test(NAME gdn_batch_order COMMAND gdn_batch_order_test)
    # engine#1780: set_layer_taps() on a real container -- the last layer's tap is the forward's own residual, bit for
    # bit, in the batched pass and in step(). Host-GEMM, no device; skips (77) unless ONEBIT_TEST_Q4NX names a model.
    add_executable(layer_taps_model_test tests/layer_taps_model_test.cpp)
    target_include_directories(layer_taps_model_test PRIVATE npu/forward/include)
    target_link_libraries(layer_taps_model_test PRIVATE onebit_npu_forward)
    add_dependencies(npu_sampling_test layer_taps_model_test)
    add_test(NAME layer_taps_model COMMAND layer_taps_model_test)
    # engine#1781: a fully accepted verify batch keeps its own state, and it equals the restore + replay path, bit for
    # bit. Host-GEMM, no device; skips (77) unless ONEBIT_TEST_Q4NX names a causal model with GDN layers.
    # engine#2689 item 3: several sequences in ONE batched pass. Host-GEMM, no device; skips (77) unless
    # ONEBIT_TEST_Q4NX names a container. Each row must be bit-identical to that sequence's own single-sequence run.
    # engine#2689 item 3b: several in-flight requests share one decode pass. Host-GEMM, no device; skips (77) unless
    # ONEBIT_TEST_Q4NX names a container. Threads, because a serve runs one worker per request.
    add_executable(npu_batch_decode_test tests/npu_batch_decode_test.cpp)
    target_include_directories(npu_batch_decode_test PRIVATE npu/forward/include app)
    target_link_libraries(npu_batch_decode_test PRIVATE onebit_npu_forward)
    add_dependencies(npu_sampling_test npu_batch_decode_test)
    add_test(NAME npu_batch_decode COMMAND npu_batch_decode_test)
    set_tests_properties(npu_batch_decode PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(step_users_test tests/step_users_test.cpp)
    target_include_directories(step_users_test PRIVATE npu/forward/include)
    target_link_libraries(step_users_test PRIVATE onebit_npu_forward)
    add_dependencies(npu_sampling_test step_users_test)
    add_test(NAME step_users COMMAND step_users_test)
    set_tests_properties(step_users PROPERTIES SKIP_RETURN_CODE 77)
    # engine#2978: two consecutive requests on ONE slot of the decode batcher, with a neighbour in flight. Host-GEMM, no
    # device, no threads; skips (77) unless ONEBIT_TEST_Q4NX names a container. A configure without ONEBIT_NPU -- CI's --
    # registers this and step_users on a fabricated container below.
    add_executable(npu_batch_slot_reuse_test tests/npu_batch_slot_reuse_test.cpp)
    target_include_directories(npu_batch_slot_reuse_test PRIVATE npu/forward/include app)
    target_link_libraries(npu_batch_slot_reuse_test PRIVATE onebit_npu_forward)
    add_dependencies(npu_sampling_test npu_batch_slot_reuse_test)
    add_test(NAME npu_batch_slot_reuse COMMAND npu_batch_slot_reuse_test)
    set_tests_properties(npu_batch_slot_reuse PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(commit_full_accept_test tests/commit_full_accept_test.cpp)
    target_include_directories(commit_full_accept_test PRIVATE npu/forward/include)
    target_link_libraries(commit_full_accept_test PRIVATE onebit_npu_forward)
    add_dependencies(npu_sampling_test commit_full_accept_test)
    add_test(NAME commit_full_accept COMMAND commit_full_accept_test)
    # engine#1905: the NPU_BATCH_CHECK oracle restores the prefix it replays from instead of resetting it, so a chunk
    # at start_pos > 0 is compared (and then run) from the state the batched pass continues. Host-GEMM, no device;
    # skips (77) unless ONEBIT_TEST_Q4NX names a container. This is the dev-box row (the private runtime, a real
    # container); a configure without ONEBIT_NPU -- CI's -- registers the same test on a fabricated container below.
    add_executable(batch_check_state_test tests/batch_check_state_test.cpp)
    target_include_directories(batch_check_state_test PRIVATE npu/forward/include)
    target_link_libraries(batch_check_state_test PRIVATE onebit_npu_forward)
    # engine#1783: XdnaTarget::gemv() refuses a launch wider than its context, through the target itself (no device).
    add_executable(npu_gemm_shape_guard_test tests/npu_gemm_shape_guard_test.cpp)
    target_link_libraries(npu_gemm_shape_guard_test PRIVATE onebit_npu_forward)
    add_test(NAME npu_gemm_shape_guard COMMAND npu_gemm_shape_guard_test)
    add_dependencies(onebit npu_gemm_shape_guard_test)   # CI builds `onebit` only; without this the test is Not Run
    add_dependencies(npu_sampling_test batch_check_state_test)
    add_test(NAME batch_check_state COMMAND batch_check_state_test)
    # The MTP drafter measured against the real base model (tools/mtp_acceptance.cpp): draft, verify through
    # step_batch_all(), commit the accepted prefix, repeat.  The head runs on the host in the pb16i-exact
    # arithmetic, the base on the exact route.  Needs the device, so it is a tool, not a ctest.
    # Device-free harness for the batched GDN recurrence: why gdn_layer_batch holds one parallel region per layer
    # instead of one per layer AND row.  Times today's nesting against the exchanged one (both through one body,
    # bit-identity required before any timing is printed) so the region-count claim can be reproduced without the
    # device: 2.06 ms/row idle, 252-301 with spinners, 16.8 vs 4.1 between the two nestings at equal contention.
    add_executable(gdn_row_bench tools/gdn_row_bench.cpp)
    find_package(OpenMP COMPONENTS CXX QUIET)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(gdn_row_bench PRIVATE OpenMP::OpenMP_CXX)
    endif()
    # A DFlash draft scored against its target, both on the host (engine#1780): the target's tapped hidden states
    # into the draft's reference forward, proposals checked against the target's greedy tokens. A tool, not a ctest:
    # it needs two packages and minutes of host time.
    # A DFlash 2 draft against the served 27B (engine#1781): acceptance in stages, and the speculative loop end to end
    # (draft -> one batched verify pass -> commit). A tool, not a ctest: target pack, draft package and the device.
    add_executable(dflash2_probe tools/dflash2_probe.cpp npu/dflash_forward.cpp npu/dflash_draft.cpp)
    target_include_directories(dflash2_probe PRIVATE npu npu/forward/include)
    target_link_libraries(dflash2_probe PRIVATE onebit_npu_forward onebit_npu)
    find_package(OpenMP COMPONENTS CXX QUIET)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(dflash2_probe PRIVATE OpenMP::OpenMP_CXX)
    endif()
    add_executable(dflash_acceptance tools/dflash_acceptance.cpp npu/dflash_forward.cpp npu/dflash_draft.cpp)
    target_include_directories(dflash_acceptance PRIVATE npu npu/forward/include)
    target_link_libraries(dflash_acceptance PRIVATE onebit_npu_forward onebit_npu)
    add_executable(mtp_acceptance tools/mtp_acceptance.cpp npu/mtp/mtp_head.cpp)
    target_include_directories(mtp_acceptance PRIVATE npu npu/forward/include)
    target_link_libraries(mtp_acceptance PRIVATE onebit_npu_forward)
    find_package(OpenMP COMPONENTS CXX QUIET)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(mtp_acceptance PRIVATE OpenMP::OpenMP_CXX)
    endif()
    set_tests_properties(mtp_batch_all PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(gdn_batch_order PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(layer_taps_model PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(commit_full_accept PROPERTIES SKIP_RETURN_CODE 77)
    # engine#1781: forward-serve --spec-lookup gives the plain loop's replies, end to end, host-GEMM on a container the
    # script fabricates (no device, no model on disk). forward-serve exists only in this build, so it is a dev-box row.
    add_test(NAME serve_spec_lookup
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/serve_spec_lookup_test.py $<TARGET_FILE:onebit>)
    set_tests_properties(serve_spec_lookup PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    set_tests_properties(batch_check_state PROPERTIES SKIP_RETURN_CODE 77)
    # The fast-lane end-to-end test (npu_lane_e2e) is retired: its kernels were FastFlowLM-derived
    # and its reference logits are lost. The NPU check is the private dx add-on's from-source
    # check, outside this repository (docs/npu.md, "Checking the NPU").
endif()

# engine#1946: the batch-check state pin in CI. Under if(ONEBIT_NPU) above, batch_check_state_test is a dev-box row (the
# private runtime, a container named by ONEBIT_TEST_Q4NX), so a regression of #1909 -- the oracle resetting the prefix it
# replays from -- would land green. Here, in a configure WITHOUT the NPU lane (CI's), the same test is built from the same
# forward sources linked against the public runtime stub (its device calls throw; the host-GEMM forward never makes one),
# and tests/batch_check_state_ci.py runs it on a two-layer qwen3 container it writes and packs at test time
# (tools/safetensors_to_q4nx.py): no device, no model on disk, under a second. Skips (77) without numpy.
if(ONEBIT_NPU_HOST AND NOT ONEBIT_NPU AND NOT WIN32 AND Python3_Interpreter_FOUND)
    add_library(onebit_npu_rt_ci_stub STATIC onnx/ep/npu_runtime_ci_stub.cpp)
    target_include_directories(onebit_npu_rt_ci_stub PUBLIC ${CMAKE_SOURCE_DIR}/npu)
    target_compile_definitions(onebit_npu_rt_ci_stub PUBLIC ONEBIT_NPU_RUNTIME_OWN)
    target_link_libraries(onebit_npu_rt_ci_stub PUBLIC Threads::Threads)
    onebit_npu_forward_library(onebit_npu_forward_ci onebit_npu_rt_ci_stub)
    # engine#1783: the same gemv()-level shape-guard test as the NPU configure's, on the stub runtime (no device call).
    add_executable(npu_gemm_shape_guard_test tests/npu_gemm_shape_guard_test.cpp)
    target_link_libraries(npu_gemm_shape_guard_test PRIVATE onebit_npu_forward_ci)
    add_test(NAME npu_gemm_shape_guard COMMAND npu_gemm_shape_guard_test)
    add_dependencies(onebit npu_gemm_shape_guard_test)   # CI builds `onebit` only; without this the test is Not Run
    # engine#1783: the device build of whisper_transcribe, compiled here against the stub so CI sees its sources.
    add_executable(whisper_transcribe_npu_ci tools/whisper_transcribe.cpp)
    target_compile_definitions(whisper_transcribe_npu_ci PRIVATE ONEBIT_WHISPER_NPU)
    target_include_directories(whisper_transcribe_npu_ci PRIVATE npu/forward/include npu/target tools)
    target_link_libraries(whisper_transcribe_npu_ci PRIVATE onebit_npu_forward_ci)
    add_dependencies(onebit whisper_transcribe_npu_ci)
    add_executable(batch_check_state_test tests/batch_check_state_test.cpp)
    target_link_libraries(batch_check_state_test PRIVATE onebit_npu_forward_ci)
    # Qwen4 host-GEMM lane smoke test (HC + QSA + PLE + MoE): skips unless ONEBIT_TEST_Q4NX is set.
    add_executable(qwen4_host_step_test tests/qwen4_host_step_test.cpp)
    target_link_libraries(qwen4_host_step_test PRIVATE onebit_npu_forward_ci)
    # Regression pins for the opt-in Qwen4 HC lane (Q4NX_QWEN4_HC=1): argmax, logits/stream-mean
    # cosines and PLE stream gains against tests/fixtures/qwen4_hc_regression.json.  Skips (77)
    # unless ONEBIT_TEST_Q4NX points at a Qwen4 Q4NX dir (built as a host test, not a CI gate).
    add_executable(qwen4_hc_regression_test tests/qwen4_hc_regression_test.cpp)
    add_test(NAME qwen4_hc_regression
             COMMAND ${CMAKE_COMMAND} -E env ONEBIT_TEST_QWEN4_HC_REGRESSION=$<TARGET_FILE:qwen4_host_step_test>
                     ONEBIT_TEST_QWEN4_HC_FIXTURE=${CMAKE_SOURCE_DIR}/tests/fixtures/qwen4_hc_regression.json
                     $<TARGET_FILE:qwen4_hc_regression_test>)
    set_tests_properties(qwen4_hc_regression PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    add_executable(qwen4_batch_test tests/qwen4_batch_test.cpp)
    target_link_libraries(qwen4_batch_test PRIVATE onebit_npu_forward_ci)
    add_test(NAME qwen4_batch
             COMMAND $<TARGET_FILE:qwen4_batch_test>)
    set_tests_properties(qwen4_batch PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
    add_dependencies(onebit qwen4_host_step_test qwen4_hc_regression_test qwen4_batch_test)
    # direction B (tools/ci/ci_targets_check.py): ci.yml's --target list is a workflow file no lane can patch; the
    # documented hook is the one onebit_npu_forward_syntax uses.
    add_dependencies(onebit batch_check_state_test)
    add_test(NAME batch_check_state
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:batch_check_state_test>)
    set_tests_properties(batch_check_state PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # The same test on an LFM2-shaped hybrid the script fabricates (conv, attention, conv): the only container with
    # short-convolution layers CI loads through the forward (engine#1786).
    add_test(NAME batch_check_state_lfm2
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:batch_check_state_test> lfm2)
    set_tests_properties(batch_check_state_lfm2 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # LFM3 (engine#1786): the upstream tensor names, "conv" in layer_types, sandwich norms and the per-head gate.
    add_test(NAME batch_check_state_lfm3
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:batch_check_state_test> lfm3)
    set_tests_properties(batch_check_state_lfm3 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # Qwen2 (engine#1786): q/k/v biases with no attention_bias key in config.json, against a numpy Qwen2 reference.
    add_test(NAME batch_check_state_qwen2
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:batch_check_state_test> qwen2)
    set_tests_properties(batch_check_state_qwen2 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # The same Qwen2 declaring Qwen2.5-VL's contiguous "mrope": accepted, and exact on a text-only prompt.
    add_test(NAME batch_check_state_qwen2vl
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:batch_check_state_test> qwen2vl)
    set_tests_properties(batch_check_state_qwen2vl PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # The same Qwen2 with tie_word_embeddings removed from the container's config.json, as FastFlowLM's
    # Qwen3.5-9B-NPU2 ships it: the separate lm_head must still be the head (engine#1786).
    add_test(NAME batch_check_state_qwen2_untied
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:batch_check_state_test> qwen2_untied)
    set_tests_properties(batch_check_state_qwen2_untied PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # Hy-Memory (hy_v3, engine#1786): sigmoid routing with a selection bias, router [H][E], a leading dense layer,
    # [N][K] expert slices under FLM names, expert_hidden_dim, against a numpy hy_v3 reference.
    add_test(NAME batch_check_state_hy_v3
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:batch_check_state_test> hy_v3)
    set_tests_properties(batch_check_state_hy_v3 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # The same hy_v3 with a `shared_expert_gate.weight` beside the router, as FastFlowLM's Qwen3.6-35B-A3B-NPU2 names its
    # shared expert's sigmoid gate: the gate must be read and applied (engine#1786).
    add_test(NAME batch_check_state_hy_v3_sgate
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:batch_check_state_test> hy_v3_sgate)
    set_tests_properties(batch_check_state_hy_v3_sgate PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # GPT-OSS (engine#1786): a container written in FastFlowLM's D2560/MX2560 form, sinks, o bias, yarn, the top-k
    # MoE with clamped SwiGLU, against a numpy GPT-OSS forward on the same bytes.
    add_test(NAME gptoss_forward
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gptoss_forward_ci.py
                     $<TARGET_FILE:batch_check_state_test>)
    set_tests_properties(gptoss_forward PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # A fabricated qwen3_5 hybrid (a linear-attention layer, then attention), off the kernel's N grid on purpose.
    add_test(NAME batch_check_state_qwen35
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:batch_check_state_test> qwen3_5)
    set_tests_properties(batch_check_state_qwen35 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # engine#2978: several sequences in one pass, and a slot handed from one request to the next, on the fabricated
    # two-layer qwen3 container. Both tests skip (77) without a container, so in CI they never ran: the guard added in
    # engine#2734 made step_users_test's own re-used-slot arm fail on main and nothing went red for three days. Neither
    # test depends on how long a row takes, which is what lets them run on a model this small.
    add_executable(step_users_test tests/step_users_test.cpp)
    target_link_libraries(step_users_test PRIVATE onebit_npu_forward_ci)
    add_dependencies(onebit step_users_test)
    add_test(NAME step_users
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:step_users_test>)
    set_tests_properties(step_users PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # The same test on the fabricated LFM2 and LFM3 hybrids: short-convolution layers keep a per-sequence window that is
    # not KV, and each slot has its own, so every row must be bit-identical to its own single-sequence run here too.
    # With one window for the whole model these rows fail on their first decode row (a slot reads the window another
    # slot's row left).
    add_test(NAME step_users_lfm2
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:step_users_test> lfm2)
    set_tests_properties(step_users_lfm2 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    add_test(NAME step_users_lfm3
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:step_users_test> lfm3)
    set_tests_properties(step_users_lfm3 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # And on the fabricated qwen3_5 hybrid, whose linear-attention state is NOT per slot: refused by name, no rows.
    add_test(NAME step_users_refused
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:step_users_test> qwen3_5)
    set_tests_properties(step_users_refused PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    add_executable(npu_batch_slot_reuse_test tests/npu_batch_slot_reuse_test.cpp)
    target_include_directories(npu_batch_slot_reuse_test PRIVATE app)
    target_link_libraries(npu_batch_slot_reuse_test PRIVATE onebit_npu_forward_ci)
    add_dependencies(onebit npu_batch_slot_reuse_test)
    add_test(NAME npu_batch_slot_reuse
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:npu_batch_slot_reuse_test>)
    set_tests_properties(npu_batch_slot_reuse PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # The same hand-over on the short-convolution hybrids: the second request on a slot must not start inside the first
    # one's convolution window, and the neighbour's window must survive it.
    add_test(NAME npu_batch_slot_reuse_lfm2
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:npu_batch_slot_reuse_test> lfm2)
    set_tests_properties(npu_batch_slot_reuse_lfm2 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    add_test(NAME npu_batch_slot_reuse_lfm3
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/batch_check_state_ci.py
                     $<TARGET_FILE:npu_batch_slot_reuse_test> lfm3)
    set_tests_properties(npu_batch_slot_reuse_lfm3 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
    # engine#1786: the bidirectional gemma3 encoder (Embedding-Gemma-300M-NPU2's layout: BF16 projections, unprefixed
    # names, pre-scaled embedding, raw norms, a sliding and a full layer) through embed_pooled(), against a numpy
    # encoder on the same weights, and an over-long input refused by name.
    add_executable(embed_pooled_test tests/embed_pooled_test.cpp)
    target_link_libraries(embed_pooled_test PRIVATE onebit_npu_forward_ci)
    add_dependencies(onebit embed_pooled_test)
    add_test(NAME embed_forward
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/embed_forward_ci.py $<TARGET_FILE:embed_pooled_test>)
    set_tests_properties(embed_forward PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 360)
endif()

# Explicit hardware test. Never substitute the host GEMM for missing device kernels.
if(ONEBIT_NPU AND TARGET onebit_npu_forward AND NOT WIN32)
    add_executable(qwen4_device_batch_test EXCLUDE_FROM_ALL tests/qwen4_batch_test.cpp)
    target_compile_definitions(qwen4_device_batch_test PRIVATE QWEN4_DEVICE)
    target_link_libraries(qwen4_device_batch_test PRIVATE onebit_npu_forward onebit_npu_rt)
endif()

# Explicit probe target. Keep it beside ggml's dynamically loaded CPU modules.
if(ONEBIT_LLAMA_INPROC AND TARGET llama AND NOT WIN32)
    add_executable(qwen4_mtp EXCLUDE_FROM_ALL tools/qwen4_mtp.cpp)
    set_target_properties(qwen4_mtp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    target_link_libraries(qwen4_mtp PRIVATE llama ggml)
    if(TARGET onebit_npu_forward)
        target_link_libraries(qwen4_mtp PRIVATE onebit_npu_forward onebit_npu_rt)
        target_compile_definitions(qwen4_mtp PRIVATE QWEN4_Q4NX QWEN4_DEVICE)
    elseif(TARGET onebit_npu_forward_ci)
        target_link_libraries(qwen4_mtp PRIVATE onebit_npu_forward_ci)
        target_compile_definitions(qwen4_mtp PRIVATE QWEN4_Q4NX)
    endif()
    set(ONEBIT_QWEN4_MTP_GGUF "" CACHE FILEPATH "Qwen4 UD-Q4_K_XL shard 1 for the MTP regression")
    set(ONEBIT_QWEN4_MTP_DUMP "" CACHE PATH "CIRU integer host dump for tokens 1,2,3,4")
    if(Python3_Interpreter_FOUND AND ONEBIT_QWEN4_MTP_GGUF AND ONEBIT_QWEN4_MTP_DUMP)
        add_dependencies(onebit qwen4_mtp)
        add_python_test(qwen4_mtp_replay ${CMAKE_SOURCE_DIR}/tests/qwen4_mtp_test.py
                        $<TARGET_FILE:qwen4_mtp> "${ONEBIT_QWEN4_MTP_GGUF}" "${ONEBIT_QWEN4_MTP_DUMP}")
    endif()
endif()

# Private NPU routes (docs/npu.md, "Private routes"): closed-source add-ons in a checkout of
# the private npu-kernels repository. Its addons/ directory defines the target
# onebit_npu_private, which holds register_private_addon() (npu/private_route.h) and brings
# its own options and tests.
# P2: `cmake --install` is a second path with the same silent failure as the tarball -- an installed DL build must carry
# its modules beside `1bit`. The build-tree copy is a POST_BUILD of `onebit` (top level, outside any other option), so this
# only has to describe WHERE they go.
#
# `libggml*.so*`, not `libggml*.so`: in a real ggml build tree those names are a symlink chain
# (`libggml-base.so -> libggml-base.so.0 -> libggml-base.so.0.28.0`), and `install(DIRECTORY ... FILES_MATCHING PATTERN
# "libggml*.so")` matches only the first link -- install ships a dangling symlink and the installed backends cannot load
# (review, 12-12). The trailing `*` takes the versioned files with it, so the chain resolves.
if(ONEBIT_LLAMA_HRX_DL)
    install(DIRECTORY "${CMAKE_BINARY_DIR}/bin/" DESTINATION bin FILES_MATCHING PATTERN "libggml*.so*")
    # The HRX module comes from the tree that built it, not from the copy beside the binary: that copy carries a real
    # `libggml-hrx.so` next to a VERSIONED sibling from an earlier build, so installing the copied directory can pair a
    # current unversioned module with a stale versioned one. Here both are the same build.
    if(TARGET llama_hrx)
        install(DIRECTORY "${CMAKE_BINARY_DIR}/hrx/llama/bin/" DESTINATION bin FILES_MATCHING PATTERN "libggml-hrx*.so*")
    endif()
endif()

include(cmake/npu-accel.cmake)   # llama-npu-server (ONEBIT_NPU_ACCEL), before the add-on so it can see the option
set(ONEBIT_NPU_PRIVATE "" CACHE PATH "An npu-kernels checkout whose addons/ are built into 1bit (needs ONEBIT_NPU)")
if(ONEBIT_NPU_PRIVATE)
    if(NOT ONEBIT_NPU)
        message(FATAL_ERROR "ONEBIT_NPU_PRIVATE needs ONEBIT_NPU=ON")
    endif()
    if(NOT EXISTS "${ONEBIT_NPU_PRIVATE}/addons/CMakeLists.txt")
        message(FATAL_ERROR "ONEBIT_NPU_PRIVATE=${ONEBIT_NPU_PRIVATE} has no addons/CMakeLists.txt")
    endif()
    add_subdirectory(${ONEBIT_NPU_PRIVATE}/addons ${CMAKE_BINARY_DIR}/npu_private)
    if(NOT TARGET onebit_npu_private)
        message(FATAL_ERROR "${ONEBIT_NPU_PRIVATE}/addons defines no onebit_npu_private target")
    endif()
    target_link_libraries(onebit PRIVATE onebit_npu_private)
    target_compile_definitions(onebit PRIVATE ONEBIT_NPU_PRIVATE)
    # The add-on's ACCEL extension (cmake/npu-accel.cmake): linked whole into llama-npu-server, which then claims the
    # matmuls the add-on has kernels for before the public int8 path.
    if(ONEBIT_NPU_ACCEL AND TARGET onebit_npu_accel_ext)
        target_sources(llama-npu-server PRIVATE $<TARGET_OBJECTS:onebit_npu_accel_ext>)
    endif()
    # Make the dx kernels' build default visible to app/serve.cpp's GGUF -> fused dx
    # routing branch too (the add-on compiles it only onto onebit_npu_dx, PRIVATE).
    if(ONEBIT_NPU_DX_KERNELS)
        target_compile_definitions(onebit PRIVATE ONEBIT_NPU_DX_KERNELS_DEFAULT="${ONEBIT_NPU_DX_KERNELS}")
    endif()
endif()

# ── Test registrations that live in their own file (engine#1696, engine#1979) ─
# Every cmake/tests-*.cmake is included here, in name order. A test added as a NEW file there touches no line any
# other pull request touches, so it cannot conflict and its registration cannot go stale while the PR waits: 37 commits
# changed this file in the 24 h before engine#1979 was filed, and three open PRs had a registration hunk that no longer
# applied. The rows above stay where they are; nothing has to move.
# Here, after every target and after find_package(Python3), so a file may use if(TARGET ...), add_python_test() and
# ${Python3_EXECUTABLE}; and before the RESOURCE_LOCK loop below, which asks if(TEST ...).
# CONFIGURE_DEPENDS re-runs the glob at build time, so a file added after the first configure is picked up.
# Readers that follow this shape: tools/ci/ci_targets_check.py (the glob), tools/ci/hrx_build_scope.py and
# .github/workflows/hrx-build.yml (the cmake/tests-*.cmake path), tools/ci/tests_referenced_check.py (all of cmake/).
# The lines between the two markers are run as they stand by tests/registration_glob_test.sh, in a scratch project.
# >>> registration glob
file(GLOB ONEBIT_TEST_REGISTRATION_FILES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/cmake/tests-*.cmake)
list(SORT ONEBIT_TEST_REGISTRATION_FILES)
# A file this CMakeLists.txt already include()s by name is skipped: that include fixes the file's position (some rows
# need one), and including it twice stops the configure with `add_test given test NAME ... which already exists`. So a
# family file moved out with its own include() line and this glob can land in either order.
# "By name" means a line CMake would execute -- include( at the start of a line, the same rule
# tools/ci/ci_targets_check.py reads by -- and not the same text in a comment: a substring search took
# `# was include(cmake/tests-gpu-hold.cmake)` for an include, and the seven gpu_hold_* tests left the configuration with
# every gate green (review of engine#1983). An include this pattern does not recognise is the loud miss: both includes
# run and the configure stops.
file(READ ${CMAKE_CURRENT_LIST_FILE} _onebit_top_cmake_text)
set(_onebit_include_prefix "(^|\n)[ \t]*include\\([ \t]*\"?(\\$\\{CMAKE_(CURRENT_)?SOURCE_DIR\\}/)?cmake/")
foreach(_onebit_test_registration_file IN LISTS ONEBIT_TEST_REGISTRATION_FILES)
    get_filename_component(_onebit_test_registration_name ${_onebit_test_registration_file} NAME)
    string(REGEX REPLACE "([.+])" "\\\\\\1" _onebit_test_registration_re "${_onebit_test_registration_name}")
    string(REGEX MATCH "${_onebit_include_prefix}${_onebit_test_registration_re}\"?[ \t]*\\)" _onebit_named
           "${_onebit_top_cmake_text}")
    if(_onebit_named STREQUAL "")
        include(${_onebit_test_registration_file})
    endif()
endforeach()
unset(_onebit_top_cmake_text)
# <<< registration glob

# ── Loopback ports: route tests run one at a time (engine#1070) ──────────────
# Every test named below starts a server on 127.0.0.1. Most pick a port by binding :0, closing the
# socket, then letting the child bind that number; three use fixed 43xxx literals. Under `ctest -j`
# two such tests can be handed the same port between the close and the child's bind, which surfaces
# as EADDRINUSE in the child and a JSON decode error on an empty /health body in the parent (pm_route
# did exactly that on PR #1065, and passed on the same commit's re-run). RESOURCE_LOCK makes the
# collision impossible rather than unlikely, and serialises nothing else: the rest of the suite stays
# parallel. A test that starts a server belongs in this list.
# The scripts' own failure path says which port could not be bound, so a socket leaked by an aborted
# run is still named when it bites.
# engine #1485: a script that runs `serve --port 0` no longer picks a port and releases it, so there is no window to
# collide in and nothing for the lock to prevent - those are gone from this list (watchdog_serve, metrics_serve,
# parallel_args, recipes_route, greedy_shortcut, prism_route, hrx_runtime_route, laya_gguf_route, mem_admit_route,
# npu_repack_path, serve_e2e_<dev>, laya_route_e2e, laya_models_e2e, device_route, hrx_cwsr_route, hybrid_route,
# hybrid_kvshare_route), and the list now names exactly the
# tests that still choose their port up front. bench_selftest stays: tools/bench.py picks its own free_port under it.
set(_onebit_route_tests
    smoke_serve print_backend lemonade_hrx template_pin pm_route bench_selftest)
# Tests that only exist for some configurations (a model was passed, a device is built in).
# serve_e2e_<dev>, laya_route_e2e and laya_models_e2e left this list with engine #1485: they run `serve --port 0`
# now, so they pick nothing and there is no window for the lock to close. hrx_cpu_weight_parity stays - it starts `llama-server` itself, whose port is not ours to
# choose (that is also why it is not in the `1bit serve` migration).
# engine #1485: hybrid_kvshare_e2e chooses its port in its own driver (tests/kvshare_fd_handoff.py calls free_port(),
# binds :0, closes, and hands the number to the server it starts), so the census - which reads the .sh text - sees no
# bind to require the lock for. Same shape as bench_selftest, so it is named here for the same reason.
# hybrid_e2e is no longer here: it takes `serve --port 0` and reads the port back (this PR).
list(APPEND _onebit_route_tests pm_laya_route hrx_cpu_weight_parity hybrid_kvshare_e2e)

file(WRITE ${CMAKE_BINARY_DIR}/onebit_route_rows.txt "")
foreach(_onebit_route_test IN LISTS _onebit_route_tests)
    if(TEST ${_onebit_route_test})
        set_tests_properties(${_onebit_route_test} PROPERTIES RESOURCE_LOCK route_ports)
        # engine#1070 (review of #4255): the census unions this with tests/route_port_lock_keep.txt, so "declared" is
        # the file plus every row this helper registered -- one place to add a hand-registered row, and no way for the
        # helper's own rows to look undeclared.
        file(APPEND ${CMAKE_BINARY_DIR}/onebit_route_rows.txt "${_onebit_route_test}\n")
    endif()
endforeach()

# engine#2455: the window runner self-test, which tests_referenced_check requires a runner for: the
# claim is that its refusals hold, so it has to run somewhere other than by hand.
add_test(NAME window_run_self COMMAND ${CMAKE_SOURCE_DIR}/scripts/window-run.sh --self-test)

# build-lemonade's OpenSSL 3 preflight: pkg-config missing but header present (strixhalo /usr/local OpenSSL)
add_test(NAME build_lemonade_preflight COMMAND bash ${CMAKE_SOURCE_DIR}/scripts/build-lemonade.sh --self-test)

# engine#1070 (review of #4255): the hand-registered route rows live in ONE file, not in twenty conditional
# `set_tests_properties` calls scattered through this file. A row registered by hand needs one line there, and the census
# (tests/route_port_lock_test.py) fails by name when a configured route row is missing from it. Rows that `_onebit_route_tests`
# registers keep their lock from the function itself, because every row it registers is a route row by construction.
file(STRINGS ${CMAKE_SOURCE_DIR}/tests/route_port_lock_keep.txt _onebit_route_lock_rows)
foreach(_onebit_row IN LISTS _onebit_route_lock_rows)
    string(STRIP "${_onebit_row}" _onebit_row)
    if(_onebit_row STREQUAL "" OR _onebit_row MATCHES "^#")
        continue()
    endif()
    if(TEST ${_onebit_row})
        set_tests_properties(${_onebit_row} PROPERTIES RESOURCE_LOCK route_ports)
    endif()
endforeach()
unset(_onebit_route_lock_rows)

# engine#3883 Windows: unit tests of Linux-only routes (the NPU, HRX, laya, ONNX/audio NPU paths) that a Windows build
# compiles but cannot pass, because they assert POSIX behaviour (/dev/full, an empty environment variable -- the CRT's
# _putenv_s removes it --, removing a file that is still open, '/'-rooted paths). None of these routes runs on Windows.
# Disabled in a Windows configuration only, so a Linux build and its CI baseline keep every one of them.
if(WIN32)
    foreach(_onebit_linux_row laya_models q4nx_config hrx_runtime npu_residual_dump audio_verb onnx_genai onnx_repack
                              ops_dump audio_parallel oga_pack q4nx_cache npu_decode_note npu_vision_pack audio_pack
                              # NPU tests outside `1bit`'s build that do not compile for Windows (sys/mman.h, sys/wait.h,
                              # readlink, a char* fs::path): the NPU host route is Linux-only
                              npu_load_retry npu_device_lock npu_pack_import npu_moe npu_model_bounds npu_design_grid
                              q4nx_lfm3_semantics npu_forward_loader npu_sampling)
        if(TEST ${_onebit_linux_row})
            set_tests_properties(${_onebit_linux_row} PROPERTIES DISABLED TRUE)
        endif()
    endforeach()
    unset(_onebit_linux_row)
endif()
