<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# Qwen4exp host reference dumps

Run from the engine root with Python 3.9+ and NumPy. No tokenizer or llama.cpp build is needed.

```sh
model=/home/bcloud/models/ciru-iu4/Qwen4-35B-A3B-CIRU-STRIX-IU4-v1.0.gguf
python3 tools/qwen4_ref_dump.py --gguf "$model" --tokens "1,2,3,4" --out /tmp/ref0 --layers 0
python3 tools/qwen4_ref_dump.py --gguf "$model" --tokens "1,2,3,4" --out /tmp/ref
```

Use a fresh output directory. Each run starts with empty caches, position zero and exactly the supplied text IDs, with no automatic BOS. The script advances one position at a time within each layer so its dense weights can be released before loading the next layer. It decodes only routed experts and streams the output projection in chunks. The scope is the ordinary text trunk without MTP, vision or loop adapters.

Layer numbers are zero-based. `--layers 0,3` executes 0 through 3 and saves layers 0 and 3. Omit the flag for the full trunk. **A truncated run projects the last executed residual through the real output HC mixer and vocabulary matrix.** These diagnostic logits can only be compared with the same early exit. Check `partial_logits` in the metadata.

The CIRU file needs PLE starting at block 1. Native `per_layer_token_embd.weight` takes priority. For external CIRUPLE1 rows, use `--ple-dir DIR` containing the manifest, payload and BF16 scale. The default is the GGUF's sibling `ple/` directory. If absent, the script uses `~/.cache/ciruple/ple` only when the adjacent CIRU_RELEASE.json identifies the GGUF filename and matches the cached manifest SHA-256. Every accessed page is checked against its trailer digest. Missing rows are fatal.

## Arrays

All NPY files are C-contiguous float32. T counts input positions, H is 2048, S is 4 streams and V is 248320 on this checkpoint.

| File | Shape | Graph boundary |
| --- | --- | --- |
| `embed.npy` | T × H | Token lookup before repetition |
| `layer_0_hc.npy` etc. | T × S × H | Full post-FFN residual (`l_last`), stream then channel |
| `layer_0_out.npy` etc. | T × H | Arithmetic mean of that residual over S, following `hc_stream_mean` at the next layer input |
| `logits.npy` | T × V | Raw scores for the next token after each input position |
| `meta.json` | JSON | Model path, qwen4exp KV fields with prefix removed, IDs, layer selection, partial flag, conventions and array shapes |

The stream mean is a comparison view. All four streams propagate to the next layer. The final HC head uses the full residual.

## Compare with Q4NX

Use identical weights, IDs, position order and cache reset. In this tree `NPU_INFER_DUMP_OPS=1` prints tagged mean absolute value and absolute maximum for row zero of each projection or norm call. Use `NPU_INFER_DUMP_DIR` pointing to an existing directory for binary layer residuals. The current writer uses `layer_%02d.f32`, headerless row-major native floats. Capture each decode step separately if the engine reuses filenames, then concatenate in token order. Remove any padded rows. Confirm that the engine hook emits the same post-FFN mean. For full HC dumps compare against the HC file after matching axes. A single stream or the gated sublayer input has a different meaning.

Example for a four-row engine dump on a little-endian host, with paths adjusted to the run:

```python
import numpy as np
ref = np.load("/tmp/ref/layer_0_out.npy").astype(np.float64)
got = np.fromfile("/tmp/engine/layer_00.f32", dtype="<f4").reshape(ref.shape).astype(np.float64)
assert np.isfinite(got).all()
for t, (a, b) in enumerate(zip(ref, got)):
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    cosine = a @ b / denom if denom else float(np.array_equal(a, b))
    print(t, "cos", cosine, "max_abs", np.max(abs(a-b)), "rms", np.sqrt(np.mean((a-b)**2)))
```

For other named float files use the same reader with the corresponding shape. Check both magnitude and cosine from the earliest boundary onward. For matching op tags compare `abs(a).mean()` and `abs(a).max()` on the same row. For full logits also compare per-row argmax. This reference uses float32 activations and caches with decoded weights. Quantized activation dot products, cache casts, reduction order and top-k ties can change results, especially near routing boundaries. No bitwise end-to-end match is assumed.

## Reference details

Sources under `third_party/llama.cpp` include `src/models/qwen4exp.cpp`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-quants.c`, `ggml/src/ggml-c1.c` and `conversion/{qwen,qwen4exp}.py`.

- Normalize each H-vector as `xn = x * rsqrt(mean(x*x) + eps) * gamma`. Use stored gamma directly. Conversion folds +1 for zero-centred gains, including HC, Q/K, PLE and indexer. Linear-attention output norm is excluded from that addition.
- Unlike the formula in architecture notes §2, the mixer gates **xn**. Flatten contiguous streams for the projections. Compute `mean_stream(xn * sigmoid(up(silu(down(xn)/S))))`. Add `2 * sigmoid(inject(xn)/S) * block_output` to each original stream. The output mixer has no injection or extra norm. CIRU stores split down/inject, QKV/Z and beta/alpha matrices. Merged forms are also accepted.
- GDN uses causal depthwise convolution then SiLU. Divide Q/K by max(L2 norm, eps), mapping value head h to key head h modulo the number of key heads. With M in value-by-key order, decay M by `exp(ssm_a * softplus(alpha + dt))`, then add `outer(sigmoid(beta) * (v - M @ k), k)`. Read `M @ q / sqrt(d)` from the updated state, RMS-normalize by head, multiply by sigmoid(z) and project.
- PLE converts the HF one-based ID 2 to GGUF block 1. XOR unsigned 64-bit token products with EOS padding beyond sequence start or a previous EOS. Apply each head's modulus and offset. The signed square root gate floors the absolute score at 1e-6. The causal convolution uses n-gram dilation. The cached payload is about 22 GiB.
- QSA pools raw keys before RMS and rotation at the first position of each block. Rank complete blocks by summed rectified head dots scaled by inverse square root of indexer width. Keep the best 512 blocks plus the incomplete tail. Text IMRoPE uses equal positions on all active axes. GQA groups consecutive query heads and applies the per-head sigmoid gate before projection.
- Routed SwiGLU uses renormalized top-8 softmax weights plus a sigmoid-gated shared expert. C1 types 45/46 use K=2048/512. Each row starts with K/2 adjacent low-then-high code bytes followed by K/16 table indices. Each group uses the expert's FP16 pair and the row's FP16 scale as `r * (d * code + m)`. Standard Q4_0 and Q4_1 instead place the low nibbles in positions 0–15 and high in 16–31, using `d*(code-8)` or `d*code+m`. The actual file also uses Q5_K for embeddings, logits and many projections, Q5_1 for shared down, Q8_0 for HC projections and F32 for the router.

On this host with warm files, tokens 1,2,3,4 took 1.419 s wall time through layer 0 (0.434 s layer, 0.774 s head) and 11.000 s for all 40 layers. Four tokens fit the full QSA budget and do not test block eviction.
