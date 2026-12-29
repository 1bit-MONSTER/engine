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
# engine#3883 Windows: CMake toolchain for the MinGW-w64 GCC 16 cross build of 1bit.exe (tools/windows/fetch-mingw.sh
# unpacks the compiler). ONEBIT_MINGW_ROOT is that unpacked root; ONEBIT_WINE, when set, runs the tests (under Wine).
if(NOT ONEBIT_MINGW_ROOT)
    set(ONEBIT_MINGW_ROOT "$ENV{ONEBIT_MINGW_ROOT}")
endif()
if(NOT ONEBIT_MINGW_ROOT OR NOT EXISTS "${ONEBIT_MINGW_ROOT}/usr/bin/x86_64-w64-mingw32-g++")
    message(FATAL_ERROR "mingw-gcc16.cmake: set ONEBIT_MINGW_ROOT to the root tools/windows/fetch-mingw.sh unpacked")
endif()
# try_compile projects re-read this file without the cache: hand the root to them too.
set(CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ONEBIT_MINGW_ROOT ONEBIT_WINE)
set(_onebit_mingw_bin "${ONEBIT_MINGW_ROOT}/usr/bin/x86_64-w64-mingw32")
set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(CMAKE_C_COMPILER "${_onebit_mingw_bin}-gcc")
set(CMAKE_CXX_COMPILER "${_onebit_mingw_bin}-g++")
set(CMAKE_RC_COMPILER "${_onebit_mingw_bin}-windres")
set(CMAKE_AR "${_onebit_mingw_bin}-ar")
set(CMAKE_RANLIB "${_onebit_mingw_bin}-ranlib")
set(CMAKE_FIND_ROOT_PATH "${ONEBIT_MINGW_ROOT}/usr/x86_64-w64-mingw32/sys-root/mingw")
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
# pkg-config (PCRE2) looks in the sysroot only, never at the build host's libraries.
set(ENV{PKG_CONFIG_LIBDIR} "${CMAKE_FIND_ROOT_PATH}/lib/pkgconfig")
set(ENV{PKG_CONFIG_SYSROOT_DIR} "${ONEBIT_MINGW_ROOT}")
if(NOT ONEBIT_WINE)
    set(ONEBIT_WINE "$ENV{ONEBIT_WINE}")
endif()
if(ONEBIT_WINE)
    set(CMAKE_CROSSCOMPILING_EMULATOR "${ONEBIT_WINE}")
endif()
