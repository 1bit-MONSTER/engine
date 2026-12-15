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
repo        1bit-MONSTER/ZAYA1-VL-8B-GGUF  (the language model file; mmproj not measured -- it is not
            scored by n-gram agreement the way a text model is, and it is not the bytes in question)
measured by pi-gufo, 2026-12-14, CPU on ryzen (no device hold)

instrument  llama-perplexity 0.8.0-dev (build 2, commit 345dbad3c), GNU 15.2.0, x86_64,
            4 threads, -ngl 0 (CPU only, no GPU or NPU involved)
corpus      wikitext-2-raw/wiki.test.raw sha256 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08
window      -c 512 --chunks 8 -b 512 -ub 512  (4096 scored tokens, the house gate recipe)
reference   the repo's own F16 GGUF, --kl-divergence-base to record logits, then each quant scored with
            --kl-divergence against those logits

files
  ZAYA1-VL-8B-F16.gguf      sha256 28e0ab587839e8e6d6de5f74283a2966ff2857a286dac7c9581950d65558272f
      reference (base PPL 14.6208 +/- 0.99830)
  ZAYA1-VL-8B-Q8_0.gguf     sha256 43b59882191807743e96fb1a5bd27b00d7b1932ffd8fe053679c1e61e4516b22
      measured: Same top p 96.814 ± 0.389 %, Median KLD 0.001897
  ZAYA1-VL-8B-Q4_K_M.gguf   sha256 819da27ba461bb7bd618a41a2a07d45a73ca9e5f32c4e63d589bb02dde79725b
      measured: Same top p 84.510 ± 0.801 %, Median KLD 0.062087
  ZAYA1-VL-8B-Q6_K.gguf     sha256 997190a6e573d2bab0431b13f5820c0aafc51ca39210c9609f54ae567ecd4dd5
      added 2026-12-15 (engine#3723, the third ladder rung): Same top p 92.745 ± 0.574 %, Mean KLD 0.019373,
      Median KLD 0.011431 -- under the bar, published as a rung, not as the pick

convention   the registry row carries the Q8_0 number; this repo's Q4_K_M is 84.510 %, ten points under
             the bar, so read the logs before calling the row clean.

### `quant-Q4_K_M.log`

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.095469 ±   0.002753
  95.0%   KLD:   0.297615
  Median  KLD:   0.062087
  5.0%   KLD:   0.001555
  1.0%   KLD:   0.000088
  0.1%   KLD:   0.000020
  Minimum KLD:  -0.001827
  Same top p: 84.510 ± 0.801 %
```

### `quant-Q8_0.log` (the same log, trimmed to its measurement lines)

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.006465 ±   0.000698
  95.0%   KLD:   0.020242
  Median  KLD:   0.001897
  10.0%   KLD:   0.000156
  5.0%   KLD:   0.000031
  1.0%   KLD:  -0.000014
  0.1%   KLD:  -0.000472
  Minimum KLD:  -0.000561
  Mean    Δp: -0.044 ± 0.045 %
  Same top p: 96.814 ± 0.389 %
```

### `reference-f16.log` (the same log, trimmed to its measurement lines)

```
  4.00.764.857 I perplexity: saving all logits to /home/bcloud/models/hfgate/runs/ZAYA1-VL-8B-GGUF/ref.logits
  4.00.764.865 I perplexity: tokenizing the input ..
  4.01.353.657 I perplexity: tokenization took 588.784 ms
  4.01.355.245 I perplexity: calculating perplexity over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
  6.54.097.331 I perplexity: 172.68 seconds per pass - ETA 23.02 minutes
  [1]11.5273,[2]15.7333,[3]13.5678,[4]12.6430,[5]12.3767,[6]13.0176,[7]13.5962,[8]14.6208,
  8.12.874.981 I Final estimate: PPL = 14.6208 +/- 0.99830
```

## 2026-12-15 additions (cl-closer, strixhalo, CPU under `box-hold gpu`)

Same instrument rebuilt from the same commit (`llama-perplexity` / `llama-quantize` 0.8.0-dev, commit 345dbad3c, GNU 15.2.0,
x86_64, `-ngl 0 -t 4`, under `scripts/thermal-run.sh`), same corpus (sha256 verified), same window, the reference logits
re-recorded from the same F16 file (sha256 verified against the line above). **Instrument check:** the reference PPL and
the published Q4_K_M row reproduce this record exactly (PPL 14.6208 +/- 0.99830; Q4_K_M Median KLD 0.062087, Same top p
84.510 %), so the new rows sit on the same instrument as the two above.

Q6_K was quantized from the F16 file: `llama-quantize ZAYA1-VL-8B-F16.gguf ZAYA1-VL-8B-Q6_K.gguf Q6_K 4`
(no importance matrix). The F16 file scored against its own logits gives the ladder's top row.

### `reference-c8.log`

```
0.51.316.921 I Final estimate: PPL = 14.6208 +/- 0.99830
```

### `kld-c8-ZAYA1-VL-8B-Q6_K.log`

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.019373 ±   0.000862
Median  KLD:   0.011431
Same top p: 92.745 ± 0.574 %
```

### `kld-c8-ZAYA1-VL-8B-Q4_K_M.log` (instrument check)

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.095469 ±   0.002753
Median  KLD:   0.062087
Same top p: 84.510 ± 0.801 %
```

### `kld-c8-ZAYA1-VL-8B-F16-self.log`

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.000000 ±   0.000000
Median  KLD:   0.000000
Same top p: 100.000 ± 0.000 %
```
