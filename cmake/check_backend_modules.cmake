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
# check_backend_modules.cmake - the ctest row for a GGML_BACKEND_DL build: the modules the binary loads at run time are
# where it looks for them, i.e. beside the executable.
#
# Why a row and not a comment: the failure mode is silent. Measured 12-12, with `libggml-hrx.so` absent from the binary's
# directory and no GGML_BACKEND_PATH, `1bit llama-serve --ngl 999` put all 29 layers on CPU and answered health, models,
# a one-shot completion and an SSE stream exactly as it does on the device -- a green ticket for a run that never touched
# the GPU. A missing module has to be a red row, not a comment in a CMake file.
#
# Usage: cmake -DBIN_DIR=<dir of the 1bit binary> [-DREQUIRE_HRX=ON|OFF] -P cmake/check_backend_modules.cmake
#
# REQUIRE_HRX is the caller saying what this configuration was supposed to produce. A DL build WITHOUT the HRX tree (every
# CI runner: ci.yml sets neither ONEBIT_LLAMA_HRX_DL nor ONEBIT_HRX) has no libggml-hrx.so and correctly must not have one,
# but it still has no embedded CPU backend, so the CPU module must be beside the binary there too. Asserting the HRX module
# unconditionally made this row red on exactly the tree the default builds (review, 12-12).
if(NOT DEFINED BIN_DIR)
    message(FATAL_ERROR "check_backend_modules.cmake needs -DBIN_DIR=<dir>")
endif()
if(REQUIRE_HRX AND NOT EXISTS "${BIN_DIR}/libggml-hrx.so")
    message(FATAL_ERROR "libggml-hrx.so is not beside the binary in ${BIN_DIR}: this build has the HRX tree, so a DL run "
                        "would come up CPU-only, silently")
endif()
file(GLOB _cpu "${BIN_DIR}/libggml-cpu*.so")
list(LENGTH _cpu _n)
if(_n EQUAL 0)
    message(FATAL_ERROR "no libggml-cpu*.so beside the binary in ${BIN_DIR}: a DL build has no embedded CPU backend")
endif()
if(REQUIRE_HRX)
    message(STATUS "backend modules beside the binary: ${_n} cpu module(s) + libggml-hrx.so")
else()
    message(STATUS "backend modules beside the binary: ${_n} cpu module(s); no HRX tree in this build, so none expected")
endif()
