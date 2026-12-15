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
repo        1bit-MONSTER/ZAYA1-base-GGUF
measured by pi-gufo, 2026-12-14, CPU on ryzen (no device hold)

instrument  llama-perplexity 0.8.0-dev (build 2, commit 345dbad3c), GNU 15.2.0, x86_64,
            4 threads, -ngl 0 (CPU only, no GPU or NPU involved)
corpus      wikitext-2-raw/wiki.test.raw sha256 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08
window      -c 512 --chunks 8 -b 512 -ub 512  (4096 scored tokens, the house gate recipe)
reference   the repo's own BF16 GGUF, run with --kl-divergence-base to record logits; every quant below is
            then scored against those logits with --kl-divergence

files
  ZAYA1-base-BF16.gguf     sha256 c17d60eb92999bf4e2716a8244871db73f21bad95b10759687a8d3f7ccff7622
      reference (base PPL 7.5074 +/- 0.42928)
  ZAYA1-base-Q8_0.gguf     sha256 38cb9160b244ec3d34658424037e91f97fe32dcbdb4109cecf2e32ce6759c9e6
      measured: Same top p 95.784 ± 0.445 %, Median KLD 0.005344
  ZAYA1-base-Q4_K_M.gguf   sha256 55bbf16aa995805feb797b1946101ddda4f0d9d8afce865e440000f020f78c1e
      measured: Same top p 80.000 ± 0.886 %, Median KLD 0.123799
  ZAYA1-base-Q6_K.gguf     sha256 3cccbfed6b49fdf6d77ef1786d61a9cfcd56f1f35da18fc33ee8611fe3d2575b
      added 2026-12-15 (engine#3723, the third ladder rung): Same top p 89.020 ± 0.692 %, Mean KLD 0.043834,
      Median KLD 0.037128 -- under the bar, published as a rung, not as the pick

convention   the registry row carries the Q8_0 number (the ZAYA1 91.6 % held case was measured on Q8_0).
             This repo also publishes Q4_K_M at 80.000 % -- far under the bar, and worth knowing before
             calling the row clean: the box judges the bytes, a reader still needs the quant.

### `quant-Q4_K_M.log`

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.179826 ±   0.005672
  95.0%   KLD:   0.486922
  Median  KLD:   0.123799
  5.0%   KLD:   0.002113
  1.0%   KLD:   0.000366
  0.1%   KLD:   0.000031
  Minimum KLD:   0.000003
  Same top p: 80.000 ± 0.886 %
```

### `quant-Q8_0.log` (the same log, trimmed to its measurement lines)

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.006873 ±   0.000216
  95.0%   KLD:   0.017688
  Median  KLD:   0.005344
  10.0%   KLD:   0.000200
  5.0%   KLD:   0.000036
  1.0%   KLD:   0.000001
  0.1%   KLD:  -0.000006
  Minimum KLD:  -0.000014
  Mean    Δp: -0.026 ± 0.050 %
  Same top p: 95.784 ± 0.445 %
```

### `reference-bf16.log` (the same log, trimmed to its measurement lines)

```
  0.30.344.900 I perplexity: saving all logits to /home/bcloud/models/hfgate/runs/ZAYA1-base-GGUF/ref.logits
  0.30.345.023 I perplexity: tokenizing the input ..
  0.30.850.654 I perplexity: tokenization took 505.624 ms
  0.30.850.862 I perplexity: calculating perplexity over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
  0.41.068.117 I perplexity: 10.14 seconds per pass - ETA 1.35 minutes
  [1]5.1628,[2]7.2842,[3]5.2338,[4]5.6267,[5]6.0733,[6]6.5744,[7]7.0772,[8]7.5074,
  1.49.369.248 I Final estimate: PPL = 7.5074 +/- 0.42928
```

## 2026-12-15 additions (cl-closer, strixhalo, CPU under `box-hold both`)

Same instrument rebuilt from the same commit (`llama-perplexity` / `llama-quantize` 0.8.0-dev, commit 345dbad3c, GNU 15.2.0,
x86_64, `-ngl 0 -t 4`, under `scripts/thermal-run.sh`), same corpus (sha256 verified), same window, the reference logits
re-recorded from the same BF16 file (sha256 verified against the line above). **Instrument check:** the reference PPL and
the published Q4_K_M row reproduce this record exactly (PPL 7.5074 +/- 0.42928; Q4_K_M Mean KLD 0.179826, Same top p
80.000 %), so the new rows sit on the same instrument as the two above.

Q6_K was quantized from the BF16 file: `llama-quantize ZAYA1-base-BF16.gguf ZAYA1-base-Q6_K.gguf Q6_K 4` (no importance matrix).
The BF16 file scored against its own logits gives the ladder's top row.

### `reference-c8.log`

```
0.28.489.013 I Final estimate: PPL = 7.5074 +/- 0.42928
```

### `kld-c8-ZAYA1-base-Q6_K.log`

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.043834 ±   0.001086
Median  KLD:   0.037128
Same top p: 89.020 ± 0.692 %
```

### `kld-c8-ZAYA1-base-Q4_K_M.log` (instrument check)

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.179826 ±   0.005672
Median  KLD:   0.123799
Same top p: 80.000 ± 0.886 %
```

### `kld-c8-ZAYA1-base-BF16-self.log`

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:  -0.000000 ±   0.000000
Median  KLD:  -0.000000
Same top p: 100.000 ± 0.000 %
```

