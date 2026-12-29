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
"""engine#3883 Windows: the plan `1bit.exe serve --print-backend` hands Lemonade's onebit backend.

Lemonade's onebit backend runs `1bit serve ... --print-backend`, then launches argv[0] with argv[1:] itself (its
ProcessManager quotes each element for CreateProcess). On Windows that plan must name this very 1bit.exe by its
absolute path (no llama-server.exe ships beside it), run the in-binary `llama-serve` on the CPU, and keep a model
path with a space in it as one argv element.

    windows_print_backend_test.py [EMULATOR ...] 1BIT_EXE

EMULATOR is CMAKE_CROSSCOMPILING_EMULATOR (Wine) on a cross build, and nothing on Windows itself.
"""
import json
import os
import struct
import subprocess
import sys
import tempfile

failures = 0


def check(what, ok, detail=""):
    global failures
    print(("ok   " if ok else "FAIL ") + what + ("" if ok else "  (" + detail + ")"))
    if not ok:
        failures += 1


def tiny_gguf(path):
    # A header-only GGUF: architecture llama, no tensors. Enough for serve's route and --print-backend, which
    # never load weights.
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = s("general.architecture") + struct.pack("<I", 8) + s("llama")
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv)


def plan(cmd, *args):
    # No GPU is touched: --device cpu, and Vulkan is kept away from Wine's driver bridge.
    env = dict(os.environ, VK_ICD_FILENAMES="", WINEDEBUG="-all")
    r = subprocess.run(cmd + ["serve", *args, "--print-backend", "--port", "8123"], capture_output=True, text=True,
                       timeout=120, env=env)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("{")), "")
    return r.returncode, line, r.stdout + r.stderr


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd = sys.argv[1:]
    exe = cmd[-1]
    with tempfile.TemporaryDirectory(prefix="1bit win plan ") as scratch:
        model_dir = os.path.join(scratch, "My Models")
        os.makedirs(model_dir)
        model = os.path.join(model_dir, "tiny llama.gguf")
        tiny_gguf(model)

        rc, line, out = plan(cmd, "-m", model, "--device", "cpu")
        check("--device cpu --print-backend exits 0", rc == 0, f"rc {rc}: {out[-400:]}")
        try:
            j = json.loads(line)
        except ValueError:
            j = {}
        argv = j.get("argv", [])
        check("it prints one JSON plan", bool(argv), out[-400:])
        if not argv:
            return 1
        check("device is cpu", j.get("device") == "cpu", str(j.get("device")))
        a0 = argv[0]
        # Under Wine the binary sees its own path as a drive path (Z:\...\1bit.exe); on Windows it is C:\...\1bit.exe.
        check("argv[0] is this 1bit.exe by an absolute Windows path",
              a0.lower().endswith("1bit.exe") and len(a0) > 3 and a0[1] == ":" and a0[2] in "\\/", a0)
        check("argv[0] is the same file as the binary under test",
              os.path.basename(a0.replace("\\", "/")).lower() == os.path.basename(exe).lower(), a0)
        check("argv[1] is the in-binary llama-serve (no llama-server.exe on Windows)",
              len(argv) > 1 and argv[1] == "llama-serve", " ".join(argv[:3]))

        def after(flag):
            return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None

        check("the CPU arm offloads nothing (--ngl 0)", after("--ngl") == "0", str(after("--ngl")))
        check("the port is the one asked for", after("--port") == "8123", str(after("--port")))
        m = after("--model")
        check("a model path with spaces stays one argv element",
              m is not None and m.replace("\\", "/").endswith("My Models/tiny llama.gguf"), str(m))
        check("llama-serve is not given llama-server's --cache-reuse", "--cache-reuse" not in argv, " ".join(argv))

        # auto stays on the CPU on Windows until a measured Windows row earns a GPU family (engine#3883 step 3).
        rc, line, out = plan(cmd, "-m", model)
        try:
            dev = json.loads(line).get("device")
        except ValueError:
            dev = None
        check("--device auto plans the CPU on Windows", rc == 0 and dev == "cpu", f"rc {rc} device {dev}: {out[-300:]}")

    print("PASS" if failures == 0 else f"FAIL ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
