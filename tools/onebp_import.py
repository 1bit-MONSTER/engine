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
"""Refuse a 1BP package by name: the format was retired on 29 Nov 2026.

This file was the importer (`tools/onebp_import.py <model.1bp> <out dir>` -> a model-generic NPU
container, docs/npu.md, "From a 1BP package"). 1BP is retired: the 84 `*-1BP` HF repos and every local
`.1bp` file were deleted, models are GGUF or Loom packages, and `1bit serve` refuses the format's
`1BP\\0` magic at the load boundary instead of handing it to llama.cpp (app/serve.cpp). There is no
input left for a converter, and its 478 lines had none of the engine's current readers.

**What is here is the refusal, and it stays.** The ctest row `onebp_import` (CMakeLists.txt) is a
registration, and `tools/ci/registration_loss_check.py` reads a row that disappears as a deletion the
merge will honour. That check has no way to be told "this one was intended" -- no allowlist, no
trailer, no marker: `check()` fails on every row present at the base and absent at the head, and the
"say so in the commit message" line is advice to a reader, not an escape hatch. It is right to have
none: `CMakeLists.txt` is append-ordered and shared, so a deletion is also how another lane's row gets
eaten. So the row keeps a subject -- this one -- and an old script that calls the converter gets a named
refusal with the way out instead of a file that vanished.

usage: tools/onebp_import.py [anything]   -> exit 2, one line on stderr, nothing read, nothing written
"""
from __future__ import annotations

import sys

RETIRED = ("1BP was retired 29 Nov 2026; models are GGUF or Loom packages. This converter did not "
           "outlive the format - convert the model to GGUF and serve it on --device hrx (docs/serve.md).")


def main(argv: list[str]) -> int:
    # No argument parsing: every invocation refuses the same way, including `--verify` and a bare call.
    # A refusal that varied by flag would read as "this one still works" to the script that passed it.
    print(f"onebp_import: nothing to import: {RETIRED}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
