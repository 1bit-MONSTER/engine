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
# engine#3848 item 1, blocker 1 of 2 (the option map on #3847): with ONEBIT_LLAMA_HRX_DL the backends are ggml
# MODULES, and ggml loads them from the executable's own directory. A build tree puts `1bit` in <build>/ and the
# modules in <build>/bin (our ggml-cpu) and <build>/hrx/llama/bin (the fork's ggml-hrx), so every row that ran
# `$<TARGET_FILE:onebit>` from build/ got a CPU-only binary: exactly the measurement that keeps the option OFF.
# This runs at BUILD time (a configure-time glob would see files that do not exist yet) and copies the modules
# beside the binary, which is the same layout the appliance ships.
#
# -DSRC_DIRS=<a;b;c>  directories to search for backend modules
# -DDST_DIR=<dir>     the directory holding `1bit` (`$<TARGET_FILE_DIR:onebit>`)
#
# Fatal when nothing is found: the option exists to load modules, so a build that produced none is a layout bug
# that would otherwise surface on a GPU at run time, in someone else's ticket.

if(NOT DST_DIR)
    message(FATAL_ERROR "copy_ggml_modules: DST_DIR is required")
endif()

set(_found 0)
foreach(_dir IN LISTS SRC_DIRS)
    if(NOT IS_DIRECTORY "${_dir}")
        continue()
    endif()
    # Every ggml MODULE, not a list of the families that existed when this was written. The literal list was
    # cpu, hrx and base; a fourth family (vulkan, cuda, hip -- the routes the one-binary plan names) built into the
    # same directory was silently left behind, which is the failure this whole file exists to prevent, one level
    # down: a module that builds, is not placed, and is not loaded, discovered on a GPU in someone else's ticket.
    # `libggml-*` is exactly the module namespace: ggml's loader itself (`libggml.so`) has no hyphen and is not
    # matched, and neither is any other library that happens to be in the directory.
    file(GLOB _mods
         "${_dir}/libggml-*.so*" "${_dir}/libggml-*.dylib" "${_dir}/ggml-*.dll")
    foreach(_m IN LISTS _mods)
        get_filename_component(_name "${_m}" NAME)
        file(COPY "${_m}" DESTINATION "${DST_DIR}")
        list(APPEND _copied "${_name}")
        math(EXPR _found "${_found} + 1")
    endforeach()
endforeach()

if(_found EQUAL 0)
    message(FATAL_ERROR
        "copy_ggml_modules: no ggml backend modules under [${SRC_DIRS}] -- ONEBIT_LLAMA_HRX_DL=ON needs the "
        "modules the binary loads at run time")
endif()

# A symlink chain (`libggml-cpu.so -> .so.0 -> .so.0.28.0`) matches three times and copies three files; that is what
# the run-time loader wants, so the names are listed, not collapsed.
list(REMOVE_DUPLICATES _copied)
list(SORT _copied)
message(STATUS "ONEBIT_LLAMA_HRX_DL: ${_found} module file(s) beside 1bit: ${_copied}")
