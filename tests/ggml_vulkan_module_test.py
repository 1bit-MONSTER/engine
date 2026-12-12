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
#
# tests/ggml_vulkan_module_test.py [module]
#
# The Vulkan backend is a MODULE the one binary can load (engine#3847, ONE-BINARY P3). This row asks the two questions
# that do not need a device -- is there a file, and does it export the ABI ggml's dynamic loader resolves? -- so it runs
# in a CPU-only CI image where `tests/vulkan_module_smoke_test.sh` can only skip.
#
# The split is deliberate. `vulkan_module_smoke_test.sh` is the live proof (module beside the binary, `ldd` with no
# libvulkan, a device in `llama-probe`'s roster) and needs the box's GPU; this is the portable half, and it fails on the
# two shapes a smoke row is blind to until it holds a ticket:
#   * the file exists but does not dlopen (a missing dependency, a truncated copy),
#   * the file dlopens but exports no `ggml_backend_init` (ggml's loader then reports a module it cannot initialise).
# A tree that did not build the option skips (77): "not built" is not a failure of this row.
import ctypes
import os
import sys

EXPORT = "ggml_backend_init"     # GGML_BACKEND_DL_IMPL(ggml_backend_vk_reg); the only symbol the loader requires


def main(argv):
    module = argv[1] if len(argv) > 1 else ""
    if not module or not os.path.exists(module):
        print("ggml_vulkan_module: skip: no module at %r (ONEBIT_LLAMA_VULKAN_DL is off, or the fork was not built)"
              % (module or "<no path>",), file=sys.stderr)
        return 77
    try:
        lib = ctypes.CDLL(module)
    except OSError as e:
        print("ggml_vulkan_module: FAIL %s exists but does not dlopen: %s" % (module, e))
        return 1
    if not hasattr(lib, EXPORT):
        print("ggml_vulkan_module: FAIL %s dlopens but exports no %s -- ggml's dynamic loader would find a module "
              "it cannot initialise" % (module, EXPORT))
        return 1
    print("ok   the Vulkan backend is a loadable module: %s (%d bytes), exports %s"
          % (module, os.path.getsize(module), EXPORT))
    print("ggml_vulkan_module: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
