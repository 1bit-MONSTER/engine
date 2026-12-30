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
"""Exercise packed HF checkpoints through the real CPU route, including a warm cache."""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile


def serve(binary, model, warm=False):
    from embed_server_test import Serve, post

    server = Serve(binary, str(model), ["--ctx-size", "128"], str(model) + ".log")
    try:
        log = server.log_text()
        assert server.ready and "embedded in this process on cpu: ngl 0" in log, log
        assert ("quantised safetensors checkpoint" in log) == (model.name != "dense"), log
        assert ("already converted" if warm else "converting the Hugging Face checkpoint") in log, log
        # Input IDs avoid tokenizer differences. Check scores too, since a wrong
        # zero point or transposed matrix may leave the winning token unchanged.
        status, _, raw = post(server.port, "/completion", {
            "prompt": [1, 2, 3], "n_predict": 3, "temperature": 0,
            "ignore_eos": True, "n_probs": 3, "return_tokens": True,
        })
        result = json.loads(raw)
        assert status == 200 and len(result["tokens"]) == 3, result
        top = result["completion_probabilities"]
        assert len(top) == 3 and all(len(t["top_logprobs"]) == 3 for t in top)
        scores = [(p["id"], p["logprob"]) for t in top for p in t["top_logprobs"]]
        assert all(math.isfinite(v) for _, v in scores)
        assert any(scores[i][1] > scores[i + 2][1] for i in (0, 3, 6)), "uniform logits"
        return result["tokens"], scores
    finally:
        server.stop()


def serving_checkpoint(model, family):
    """Reuse the converter fixture, adding a final norm and distinct token embeddings."""
    import random
    import struct
    from hf2gguf_convert_test import I4H, I4V, f16, int4_checkpoint, int4_reference, write_safetensors

    dense = family == "dense"
    if family == "gptq_v2":
        from hf2gguf_convert_test import gptq_checkpoint
        gptq_checkpoint(model, {"checkpoint_format": family})
    else:
        int4_checkpoint(model, family="awq" if dense else family)
    config_path = model / "config.json"
    config = json.loads(config_path.read_text())
    if dense:
        group = config.pop("quantization_config")["group_size"]
        config_path.write_text(json.dumps(config))

    path = model / "model.safetensors"
    data = path.read_bytes()
    start = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:start])
    rng = random.Random(42)
    embeddings = b"".join(f16(rng.uniform(-0.1, 0.1)) for _ in range(I4V * I4H))
    tensors = [("model.embed_tokens.weight", [I4V, I4H], "F16", embeddings),
               ("model.norm.weight", [I4H], "F16", f16(1.0) * I4H)]
    for name, meta in header.items():
        if name == "model.embed_tokens.weight":
            continue
        if dense and name.endswith((".qzeros", ".scales")):
            continue
        if dense and name.endswith(".qweight"):
            # AWQ packs eight output channels per word. Generate independent dense values.
            inputs, words = meta["shape"]
            outputs = words * 8
            values = int4_reference("awq", inputs, outputs, group)
            tensors.append((name.removesuffix(".qweight"), [outputs, inputs],
                            "F32", struct.pack(f"<{len(values)}f", *values)))
            continue
        lo, hi = meta["data_offsets"]
        tensors.append((name, meta["shape"], meta["dtype"], data[start + lo:start + hi]))
    write_safetensors(path, tensors)


def main(binary):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        os.environ["ONEBIT_Q4NX_CACHE"] = str(root / "cache")
        for family in ("dense", "awq", "gptq", "gptq_v2"):
            model = root / family
            model.mkdir()
            serving_checkpoint(model, family)
            actual = serve(binary, model)
            if family == "dense":
                reference = actual
                continue
            for tokens, scores in (actual, serve(binary, model, warm=True)):
                assert tokens == reference[0], (family, tokens, reference[0])
                for (i, x), (j, y) in zip(scores, reference[1]):
                    assert i == j and abs(x - y) < 1e-4, (family, i, x, j, y)
            print(f"PASS {family} first load and cache reuse match dense CPU control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", help="path to the 1bit executable with embedded server support")
    main(parser.parse_args().binary)
