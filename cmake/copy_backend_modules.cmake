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
# copy_backend_modules.cmake - put the ggml dynamic-backend modules beside the `1bit` binary.
#
# Why this is a script and not one `cmake -E copy`: `third_party/llama.cpp/CMakeLists.txt:50` sets
# CMAKE_RUNTIME_OUTPUT_DIRECTORY to <build>/bin *inside the fork's directory scope*, so every ggml backend MODULE lands
# in <build>/bin while `onebit` (created in the parent scope) lands in <build>/. llama.cpp's loader looks for modules
# beside the executable plus GGML_BACKEND_PATH, so a DL build run from the build tree found `libggml-cpu.so` in <build>
# only because an older configure had also written one there, and found neither the CPU variants nor libggml-hrx.so
# without an environment variable -- measured 12-12: 29 of 29 layers on CPU, every endpoint still green.
#
# The list is globbed, not enumerated: GGML_CPU_ALL_VARIANTS decides how many libggml-cpu-*.so exist (14 on x86) and a
# hardcoded list would silently stop covering them the moment upstream adds a variant.
#
# Usage: cmake -DSRC=<dir with the modules> -DDST=<dir of the binary> -P cmake/copy_backend_modules.cmake
if(NOT DEFINED SRC OR NOT DEFINED DST)
    message(FATAL_ERROR "copy_backend_modules.cmake needs -DSRC=<dir> -DDST=<dir>")
endif()
file(GLOB _mods "${SRC}/libggml*.so" "${SRC}/libggml*.dylib" "${SRC}/ggml*.dll")
if(NOT _mods)
    message(FATAL_ERROR "copy_backend_modules.cmake: no libggml* modules under ${SRC} -- is GGML_BACKEND_DL=ON?")
endif()
set(_n 0)
foreach(_m IN LISTS _mods)
    get_filename_component(_name "${_m}" NAME)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_m}" "${DST}/${_name}")
    math(EXPR _n "${_n} + 1")
endforeach()
message(STATUS "copy_backend_modules: ${_n} module(s) beside the binary in ${DST}")
