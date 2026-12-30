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
"""Check PLE row order, a saved offline HF reference run and optional Q4NX logits."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np


def test_shard_order():
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from qwen4_hf_reference import ShardedEmbedding
    reference = torch.arange(132, dtype=torch.bfloat16).view(33, 4)
    shards = list(reference.split(3))
    lookup = ShardedEmbedding(shards, reference.shape)
    ids = torch.tensor([[[0, 32, 10, 9], [2, 3, 30, 3]]])
    assert torch.equal(lookup(ids), reference[ids])
    for bad in (-1, 33):
        try:
            lookup(torch.tensor([bad]))
        except IndexError:
            continue
        raise AssertionError("out of range PLE row accepted")
    print("PASS PLE lookup matches concatenated shards")


def check_run(out):
    fixture = json.loads((Path(__file__).parent / "fixtures/qwen4_hf_reference.json").read_text())
    info = json.loads((out / "run.json").read_text())
    for key in ("snapshot", "tokens", "steps", "dtype"):
        assert info[key] == fixture[key], key
    scores = np.load(out / "prefix.npy", allow_pickle=False)
    assert scores.shape == (len(info["tokens"]), 248320)
    assert scores.dtype == np.float32 and np.isfinite(scores).all()
    assert scores.argmax(-1).tolist() == fixture["prefix_argmax"]
    rows = [json.loads(line) for line in (out / "tokens.jsonl").read_text().splitlines()]
    assert len(rows) == info["steps"] == len(fixture["generated"])
    for i, row in enumerate(rows):
        assert row["index"] == i and row["argmax"] == fixture["generated"][i], f"greedy step {i}"
        assert row["top1"] == (fixture["prefix_argmax"] if i == 0 else [row["argmax"]])
    print("PASS prefix logits shape and argmax, all 64 generated IDs")
    return scores.astype(np.float64)


def test_result_validation():
    """Exercise the result checker without requiring torch or model files in CI."""
    fixture = json.loads((Path(__file__).parent / "fixtures/qwen4_hf_reference.json").read_text())
    assert fixture["tokens"] == [1, 2, 3, 4] and fixture["steps"] == 64
    assert fixture["prefix_argmax"][-1] == fixture["generated"][0]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        info = {key: fixture[key] for key in ("snapshot", "tokens", "steps", "dtype")}
        (out / "run.json").write_text(json.dumps(info))
        scores = np.zeros((4, 248320), np.float32)
        scores[np.arange(4), fixture["prefix_argmax"]] = 1
        np.save(out / "prefix.npy", scores)
        rows = [{"index": i, "top1": [token], "argmax": token} for i, token in enumerate(fixture["generated"])]
        rows[0]["top1"] = fixture["prefix_argmax"]
        path = out / "tokens.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        check_run(out)
        rows[-1]["argmax"] += 1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        try:
            check_run(out)
        except AssertionError as exc:
            assert str(exc) == "greedy step 63"
        else:
            raise AssertionError("accepted a changed final prediction")
        print("PASS synthetic HF result validation and last-token drift detection")


def compare(scores, directory):
    for i, ref in enumerate(scores):
        path = directory / f"logits_t{i}.f32"
        if not path.exists():
            path = directory / f"serial{i}.f32"
        got = np.fromfile(path, "<f4").astype(np.float64)
        assert got.shape == ref.shape and np.isfinite(got).all() and np.any(got), path
        cosine = (ref @ got) / (np.linalg.norm(ref) * np.linalg.norm(got))
        print(f"{path} top {got.argmax()} HF {ref.argmax()} cosine {cosine:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--results", type=Path)
    mode.add_argument("--fixture-test", action="store_true")
    parser.add_argument("--compare", nargs="+", type=Path)
    params = parser.parse_args()
    if params.compare and not params.results:
        parser.error("--compare needs --results")
    if params.fixture_test:
        test_result_validation()
    elif params.results:
        scores = check_run(params.results)
        for folder in params.compare or []:
            compare(scores, folder)
    else:
        test_shard_order()
