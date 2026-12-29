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
"""Validate the CUDA smoke's paired KAT reports and the actual child loader log."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import kat


def check_report(report, expected, label):
    if report.get("served_through", "missing") is not None:
        raise ValueError(f"{label} needs a native KAT report with no fallback")
    if report.get("pass") is not True or report.get("repeat") != 3:
        raise ValueError(f"{label} needs three successful repeats")
    rows = report["cases"]
    if [row["name"] for row in rows] != expected:
        raise ValueError(f"{label} KAT case list differs from the smoke suite")
    for row in rows:
        timings = row["secs"]
        if (len(timings) != 3 or any(not math.isfinite(t) or t < 0 for t in timings)
                or row["fails"] or not row["text"].strip() or row["prompt_tokens"] <= 0
                or row["prime"]["text"] != row["text"]):
            raise ValueError(f"{label} incomplete or inconsistent case {row['name']}")
    return rows


def proof(cpu, cuda, log, quant, cpu_log):
    # Pinned llama-model.cpp logs both the layer count and the backing buffers.
    # A CUDA device roster or a CUDA_Host buffer alone can coexist with CPU inference.
    if any(int(n) for n in re.findall(r"offloaded (\d+)/\d+ layers to GPU", cpu_log)):
        raise ValueError("CPU reference reports GPU layers")
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log)
    # Check every device line, including any following a valid allocation. The
    # loader prints a size_t byte count as MiB with two decimal places.
    buffers = []
    for line in log.splitlines():
        match = re.search(r"\b(CUDA[0-9]+)\s+model buffer size\s*=\s*(.*)", line)
        if not match:
            continue
        value = re.fullmatch(r"([0-9]+\.[0-9]{2}) MiB\s*", match[2])
        if not value or float(value[1]) > 2**44:
            raise ValueError("invalid CUDA device model buffer size")
        buffers.append((match[1], value[1]))
    if len(layers) != 1 or not 0 < int(layers[0][0]) <= int(layers[0][1]):
        raise ValueError("expected one positive GPU layer count")
    if not any(float(size) > 0 for _, size in buffers):
        raise ValueError("no positive CUDA device model buffer")
    kinds = re.findall(r"\bfile type\s*=\s*(?:\(guessed\) )?(?:all )?(\w+)", log)
    if kinds != [quant]:
        raise ValueError(f"loaded GGUF file type does not confirm {quant}")
    expected = [case["name"] for case in kat.cases(3600)]
    reference = check_report(cpu, expected, "CPU")
    measured = check_report(cuda, expected, "CUDA")
    rows = []
    for a, b in zip(reference, measured):
        if a["text"] != b["text"] or b["drift"]["same_text"] is not True:
            raise ValueError(f"CPU and CUDA answers differ for {a['name']}")
        rows.append({"case": a["name"], "cpu_ptok": a["prompt_tokens"], "cuda_ptok": b["prompt_tokens"],
                     "cpu_seconds": a["secs"], "cuda_seconds": b["secs"]})
    return {"file_type": quant, "gpu_layers": "/".join(layers[0]), "cuda_model_mib": buffers,
            "comparison": "exact_text", "cases": rows}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    scratch, quant, model, binary, module = sys.argv[1:]
    root = Path(scratch)
    try:
        row = proof(json.loads((root / "cpu-golden.json").read_text()),
                    json.loads((root / "cuda-kat.json").read_text()),
                    (root / "cuda.log").read_text(errors="replace"), quant,
                    (root / "cpu.log").read_text(errors="replace"))
        row["sha256"] = {key: sha256(Path(path)) for key, path in
                         (("model", model), ("binary", binary), ("module", module))}
        print("cuda-evidence " + json.dumps(row, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        sys.exit(f"cuda-evidence refused: {exc}")
