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
repo        1bit-MONSTER/ZAYA1-reasoning-base-GGUF
measured by pi-gufo, 2026-12-14, CPU on ryzen (no device hold)

instrument  llama-perplexity 0.8.0-dev (build 2, commit 345dbad3c), GNU 15.2.0, x86_64,
            4 threads, -ngl 0 (CPU only, no GPU or NPU involved)
corpus      wikitext-2-raw/wiki.test.raw sha256 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08
window      -c 512 --chunks 8 -b 512 -ub 512  (4096 scored tokens, the house gate recipe)
reference   the repo's own BF16 GGUF, --kl-divergence-base to record logits, then each quant scored with
            --kl-divergence against those logits

files
  ZAYA1-reasoning-base-BF16.gguf    sha256 de47e21231174adcd4ec01bc1b783b61078e64e76ca22e9583709e554c0a4bc1
      reference (base PPL 9.8658 +/- 0.60831)
  ZAYA1-reasoning-base-Q8_0.gguf    sha256 ce28a909f67d6ebca6660b9f9525c448e5e186cfc3ade633a4974cc6d959acfc
      measured: Same top p 95.637 ± 0.452 %, Median KLD 0.004862
  ZAYA1-reasoning-base-Q4_K_M.gguf  sha256 107c6ca9143640c7830af75ba640a7bf15a60105f7d0a8edd0f09d117f84b73c
      measured: Same top p 80.686 ± 0.874 %, Median KLD 0.112475
  ZAYA1-reasoning-base-Q6_K.gguf    sha256 bda737862f7dcc0c703dcf0b5890ba77eb58cc16fb89b7c6848674d43467f53c
      added 2026-12-15 (engine#3723, the third ladder rung): Same top p 90.098 ± 0.661 %, Mean KLD 0.034751,
      Median KLD 0.027275 -- under the bar, published as a rung, not as the pick

convention   the registry row carries the Q8_0 number; the Q4_K_M this repo also publishes is 15 points
             under the bar, which the row cannot express -- read the logs before calling the row clean.

### `quant-Q4_K_M.log`

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.144979 ±   0.003253
  95.0%   KLD:   0.394135
  Median  KLD:   0.112475
  5.0%   KLD:   0.001324
  1.0%   KLD:   0.000200
  0.1%   KLD:   0.000030
  Minimum KLD:   0.000002
  Same top p: 80.686 ± 0.874 %
```

### `quant-Q8_0.log` (the same log, trimmed to its measurement lines)

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.007340 ±   0.000344
  95.0%   KLD:   0.018985
  Median  KLD:   0.004862
  10.0%   KLD:   0.000194
  5.0%   KLD:   0.000043
  1.0%   KLD:   0.000004
  0.1%   KLD:  -0.000008
  Minimum KLD:  -0.000025
  Mean    Δp: -0.000 ± 0.052 %
  Same top p: 95.637 ± 0.452 %
```

### `reference-bf16.log` (the same log, trimmed to its measurement lines)

```
  0.09.377.510 I perplexity: saving all logits to /home/bcloud/models/hfgate/runs/ZAYA1-reasoning-base-GGUF/ref.logits
  0.09.377.517 I perplexity: tokenizing the input ..
  0.09.896.291 I perplexity: tokenization took 518.766 ms
  0.09.896.479 I perplexity: calculating perplexity over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
  0.18.900.116 I perplexity: 8.91 seconds per pass - ETA 1.18 minutes
  [1]6.6507,[2]8.9047,[3]7.6698,[4]8.0744,[5]8.4115,[6]8.8720,[7]9.3185,[8]9.8658,
  1.20.971.929 I Final estimate: PPL = 9.8658 +/- 0.60831
```

## 2026-12-15 additions (cl-closer, strixhalo, CPU under `box-hold gpu`)

Same instrument rebuilt from the same commit (`llama-perplexity` / `llama-quantize` 0.8.0-dev, commit 345dbad3c, GNU 15.2.0,
x86_64, `-ngl 0 -t 4`, under `scripts/thermal-run.sh`), same corpus (sha256 verified), same window, the reference logits
re-recorded from the same BF16 file (sha256 verified against the line above). **Instrument check:** the reference PPL and
the published Q4_K_M row reproduce this record exactly (PPL 9.8658 +/- 0.60831; Q4_K_M Median KLD 0.112475, Same top p
80.686 %), so the new rows sit on the same instrument as the two above.

Q6_K was quantized from the BF16 file: `llama-quantize ZAYA1-reasoning-base-BF16.gguf ZAYA1-reasoning-base-Q6_K.gguf Q6_K 4`
(no importance matrix). The BF16 file scored against its own logits gives the ladder's top row.

### `reference-c8.log`

```
0.18.159.520 I Final estimate: PPL = 9.8658 +/- 0.60831
```

### `kld-c8-ZAYA1-reasoning-base-Q6_K.log`

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.034751 ±   0.000885
Median  KLD:   0.027275
Same top p: 90.098 ± 0.661 %
```

### `kld-c8-ZAYA1-reasoning-base-Q4_K_M.log` (instrument check)

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.144979 ±   0.003253
Median  KLD:   0.112475
Same top p: 80.686 ± 0.874 %
```

### `kld-c8-ZAYA1-reasoning-base-BF16-self.log`

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.000000 ±   0.000000
Median  KLD:   0.000000
Same top p: 100.000 ± 0.000 %
```
