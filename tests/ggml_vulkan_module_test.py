#!/usr/bin/env python3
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
# ggml_vulkan_module_test.py -- the Vulkan backend is a MODULE the one binary can load (engine#3847, ONE-BINARY P3).
#
# The route's first step is "a DL module that builds and loads, with a smoke row": this is the row. It does not
# shader-compile anything and it does not need a device -- it asks whether the module exists where ONEBIT_LLAMA_VULKAN
# put it and whether it exports the ABI ggml's dynamic loader looks for (`ggml_backend_init`). A build with the
# option OFF skips (77), because "not built" is not a failure of this row; a module that exists but cannot be
# dlopened, or that exports no `ggml_backend_init`, is one.
#
# Measured 12-12 on ryzen (RADV, 9070 XT) with a fork configured `-DGGML_VULKAN=ON -DGGML_BACKEND_DL=ON
# -DGGML_NATIVE=OFF`: bin/libggml-vulkan.so 41.5 MB, dlopen ok, `ggml_backend_init` present.
import ctypes
import os
import sys


def main(argv):
    module = argv[1] if len(argv) > 1 else ""
    if not module or not os.path.exists(module):
        print("ggml_vulkan_module: skip: no module at %r (ONEBIT_LLAMA_VULKAN is off, or the fork was not built)"
              % (module or "<no path>",), file=sys.stderr)
        return 77
    try:
        lib = ctypes.CDLL(module)
    except OSError as e:
        print("FAIL ggml_vulkan_module: %s exists but does not dlopen: %s" % (module, e))
        return 1
    for sym in ("ggml_backend_init",):
        if not hasattr(lib, sym):
            print("FAIL ggml_vulkan_module: %s dlopens but exports no %s -- ggml's dynamic loader would find a "
                  "module it cannot initialise" % (module, sym))
            return 1
    size = os.path.getsize(module)
    print("ok   the Vulkan backend is a loadable module: %s (%d bytes), exports ggml_backend_init" % (module, size))
    print("ggml_vulkan_module: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
