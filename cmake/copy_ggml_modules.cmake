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
    file(GLOB _mods
         "${_dir}/libggml-cpu*.so*" "${_dir}/libggml-hrx*.so*" "${_dir}/libggml-base*.so*"
         "${_dir}/libggml-vulkan*.so*"
         "${_dir}/libggml-cpu*.dylib" "${_dir}/libggml-hrx*.dylib" "${_dir}/libggml-base*.dylib"
         "${_dir}/libggml-vulkan*.dylib"
         "${_dir}/ggml-cpu*.dll" "${_dir}/ggml-hrx*.dll" "${_dir}/ggml-base*.dll"
         "${_dir}/ggml-vulkan*.dll")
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

list(REMOVE_DUPLICATES _copied)
list(SORT _copied)
message(STATUS "ONEBIT_LLAMA_HRX_DL: ${_found} module file(s) beside 1bit: ${_copied}")
