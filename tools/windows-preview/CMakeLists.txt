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
project(onebit_windows_preview LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(BUILD_SHARED_LIBS OFF)
foreach(feature LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_SERVER LLAMA_CURL GGML_NATIVE GGML_HRX GGML_CUDA GGML_METAL GGML_OPENMP GGML_BLAS GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_AVX_VNNI GGML_BMI2 GGML_LLAMAFILE GGML_CCACHE)
    set(${feature} OFF CACHE BOOL "" FORCE)
endforeach()
if(MINGW)
    add_compile_definitions(_WIN32_WINNT=0x0A00 WINVER=0x0A00 NOMINMAX)
    add_link_options(-static -s -Wl,--no-insert-timestamp)
endif()
add_subdirectory(../../third_party/llama.cpp llama EXCLUDE_FROM_ALL)
add_executable(1bit-preview main.cpp)
target_include_directories(1bit-preview PRIVATE ../../app)
target_link_libraries(1bit-preview PRIVATE llama)

enable_testing()
add_test(NAME preview_cpu COMMAND 1bit-preview --self-test)
set_tests_properties(preview_cpu PROPERTIES PASS_REGULAR_EXPRESSION "PASS CPU dot product = 20")
add_test(NAME preview_missing COMMAND 1bit-preview inspect "${CMAKE_CURRENT_BINARY_DIR}/missing-model.gguf")
add_test(NAME preview_invalid_count COMMAND 1bit-preview generate missing.gguf test -1)
# Require the message of the rejecting code path, not only a non-zero exit: WILL_FAIL also
# passed when the program never started (a missing DLL, a broken loader or emulator).
set_tests_properties(preview_missing PROPERTIES PASS_REGULAR_EXPRESSION "Cannot read GGUF architecture\\.")
set_tests_properties(preview_invalid_count PROPERTIES PASS_REGULAR_EXPRESSION "Token count must be 1 to 128\\.")
