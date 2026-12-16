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
repo        1bit-MONSTER/BlackMamba-1.5B-GGUF
measured by pi-gufo, 2026-12-14, CPU on ryzen (no device hold)

instrument  llama-perplexity 0.8.0-dev (build 2, commit 345dbad3c), GNU 15.2.0, x86_64,
            4 threads, -ngl 0 (CPU only, no GPU or NPU involved)
corpus      wikitext-2-raw/wiki.test.raw sha256 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08
window      -c 512 --chunks 8 -b 512 -ub 512  (4096 scored tokens, the house gate recipe)
reference   the repo's own full-precision GGUF, run with --kl-divergence-base to record logits;
            every quant below is then scored against those logits with --kl-divergence

files
  BlackMamba-1.5B-BF16.gguf          sha256 860039edade43a3d8c8d6c9e4d293fe9db0e8eb616cd80eac8f77658a5ed1e38
      reference
  BlackMamba-1.5B-Q8_0.gguf          sha256 d1ca5507bdeee51a8d6a56c0a550aab2a136bcd2da02acaf4dd9dd5ce3867b8f
      measured: Same top p 97.794 ± 0.325 %, Median KLD 0.000730
  BlackMamba-1.5B-Q6_K.gguf          sha256 7b61c4e0bdd802f50d59a326c7b00529a852f62aa44c4486fc141fc794afac55
      measured: Same top p 96.471 ± 0.409 %, Median KLD 0.002117   (2026-12-15 addition, below)
  BlackMamba-1.5B-Q5_K_M.gguf        sha256 0a2bd43c05e8a709022ee69333bdbe89106a6f9462d092092f9648c97f6b2af3
      measured: Same top p 94.412 ± 0.509 %, Median KLD 0.004999   (2026-12-15 addition, below)
  BlackMamba-1.5B-IQ2_M.gguf         sha256 11fd573c92976cbc62487b4b8b89bf5f5fb30870db05c3f9ca51c33c89fd5734
      measured: Same top p 76.324 ± 0.941 %, Median KLD 0.136003

logs   inline below, one fenced block per pass. The reference/Q8_0 blocks keep the full per-chunk
       table; a lower quant keeps its summary lines and the first and last of its per-chunk series, because
       the gate budgets a review at 16k tokens and this file is the diff.

crosscheck  both numbers were re-measured with the tree's OWN pinned llama.cpp (`110e8b551`, the gitlink at
           `origin/main`, built `-GGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`, CPU, same window and corpus) --
           the `crosscheck-*` block below. Same top p and KLD are IDENTICAL to the digit:
             Mamba-370M      Q8_0  92.157 +/- 0.595 %, KLD 0.016153  (both builds)
             BlackMamba-1.5B Q8_0  97.794 +/- 0.325 %, KLD 0.000730  (both builds)
           so the number is a property of the bytes, not of which of the two builds ran.

convention   the registry row carries the Q8_0 number (the closest published quant to full
             precision, and the row ZAYA1 Q8_0 91.6 % was measured and held on). Lower-precision
             quants are measured too and are in the same directory, because a repo that ships them
             ships them to users.

### `crosscheck-quant-Q8_0-110e8b551.log` (the same log, trimmed to its measurement lines)

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.005857 ±   0.003730
  95.0%   KLD:   0.003624
  Median  KLD:   0.000730
  10.0%   KLD:   0.000165
  5.0%   KLD:   0.000060
  1.0%   KLD:   0.000002
  0.1%   KLD:  -0.000001
  Minimum KLD:  -0.000001
  Mean    Δp: -0.013 ± 0.023 %
  Same top p: 97.794 ± 0.325 %
```

### `crosscheck-reference-110e8b551.log` (the same log, trimmed to its measurement lines)

```
  0.02.975.290 I perplexity: saving all logits to bm-pin.logits
  0.02.975.295 I perplexity: tokenizing the input ..
  0.03.239.805 I perplexity: tokenization took 264.501 ms
  0.03.240.125 I perplexity: calculating perplexity over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
  0.04.382.400 I perplexity: 1.13 seconds per pass - ETA 0.15 minutes
  [1]12.1802,[2]14.7506,[3]15.5346,[4]15.3905,[5]15.1257,[6]15.3789,[7]16.2931,[8]17.0279,
  0.11.726.725 I Final estimate: PPL = 17.0279 +/- 1.04223
```

### `quant-IQ2_M.log`

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.199456 ±   0.005945
  95.0%   KLD:   0.568178
  Median  KLD:   0.136003
  5.0%   KLD:   0.014552
  1.0%   KLD:   0.001910
  0.1%   KLD:   0.000540
  Minimum KLD:   0.000238
  Same top p: 76.324 ± 0.941 %
```

### `quant-Q8_0.log` (the same log, trimmed to its measurement lines)

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.005857 ±   0.003730
  95.0%   KLD:   0.003624
  Median  KLD:   0.000730
  10.0%   KLD:   0.000165
  5.0%   KLD:   0.000060
  1.0%   KLD:   0.000002
  0.1%   KLD:  -0.000001
  Minimum KLD:  -0.000001
  Mean    Δp: -0.013 ± 0.023 %
  Same top p: 97.794 ± 0.325 %
```

### `reference-bf16.log` (the same log, trimmed to its measurement lines)

```
  0.04.057.842 I perplexity: saving all logits to /home/bcloud/models/hfgate/blackmamba-1.5b/bm15-bf16.logits
  0.04.057.850 I perplexity: tokenizing the input ..
  0.04.330.965 I perplexity: tokenization took 273.104 ms
  0.04.331.401 I perplexity: calculating perplexity over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
  0.06.797.167 I perplexity: 2.45 seconds per pass - ETA 0.32 minutes
  [1]12.1802,[2]14.7506,[3]15.5346,[4]15.3905,[5]15.1257,[6]15.3789,[7]16.2931,[8]17.0279,
  0.17.061.874 I Final estimate: PPL = 17.0279 +/- 1.04223
```

## 2026-12-15 additions (cl-closer, strixhalo, CPU, no device)

Same instrument rebuilt from the same commit (`llama-perplexity` 0.8.0-dev, commit 345dbad3c, GNU 15.2.0, x86_64,
`-ngl 0 -t 4`, under `scripts/thermal-run.sh`), same corpus (sha256 verified), same window, the reference logits
re-recorded from the same BF16 file (sha256 verified against the line above). **Instrument check:** the published Q8_0 row
reproduces this record exactly (Same top p 97.794 %, Median KLD 0.000730). The Q6_K and Q5_K_M files are the ones published
in the repo (sha256 above, repo revision aaddc3b2), not re-quantized. They are the card's pick (Q6_K, above the 95 % bar)
and its lower neighbour (Q5_K_M, below the bar); Q8_0 is the upper neighbour.

### `kld-c8-BF16-base.log`

```
0.06.343.205 I Final estimate: PPL = 17.0279 +/- 1.04223
```

### `kld-c8-Q6_K.log`

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.004741 ±   0.000308
Median  KLD:   0.002117
Same top p: 96.471 ± 0.409 %
```

### `kld-c8-Q5_K_M.log`

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.014839 ±   0.003238
Median  KLD:   0.004999
Same top p: 94.412 ± 0.509 %
```

### `kld-c8-Q8_0.log` (instrument check)

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:   0.005857 ±   0.003730
Median  KLD:   0.000730
Same top p: 97.794 ± 0.325 %
```

### `kld-c8-BF16.log` (the BF16 against its own logits)

```
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
Mean    KLD:  -0.000000 ±   0.000000
Median  KLD:   0.000000
Same top p: 100.000 ± 0.000 %
```
