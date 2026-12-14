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
repo        1bit-MONSTER/Mamba-370M-GGUF
measured by pi-gufo, 2026-12-14, CPU on ryzen (no device hold)

instrument  llama-perplexity 0.8.0-dev (build 2, commit 345dbad3c), GNU 15.2.0, x86_64,
            4 threads, -ngl 0 (CPU only, no GPU or NPU involved)
corpus      wikitext-2-raw/wiki.test.raw sha256 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08
window      -c 512 --chunks 8 -b 512 -ub 512  (4096 scored tokens, the house gate recipe)
reference   the repo's own full-precision GGUF, run with --kl-divergence-base to record logits;
            every quant below is then scored against those logits with --kl-divergence

files
  mamba-370m-f16.gguf                sha256 d77303b0e3063c0e329265d3c2bed501d64c3e465f9dab3a57f17f4737b46465
      reference
  mamba-370m-Q8_0.gguf               sha256 634cd9552201d9b3ddfd98a3f50d76eaa616aa91fd08f2bc4ac939b07fc26194
      measured: Same top p 92.157 ± 0.595 %, Median KLD 0.016153
  mamba-370m-Q4_K_M.gguf             sha256 d21e9ac637a16e01520bc4b46f85a909a5f8d044c30dbd77b78910bcba18ade8
      measured: Same top p 72.206 ± 0.992 %, Median KLD 0.216344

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
  Mean    KLD:   0.018599 ±   0.000340
  95.0%   KLD:   0.044641
  Median  KLD:   0.016153
  10.0%   KLD:   0.001971
  5.0%   KLD:   0.000401
  1.0%   KLD:   0.000037
  0.1%   KLD:   0.000002
  Minimum KLD:  -0.000000
  Mean    Δp: -0.178 ± 0.071 %
  Same top p: 92.157 ± 0.595 %
```

### `crosscheck-reference-110e8b551.log` (the same log, trimmed to its measurement lines)

```
  0.01.228.952 I perplexity: saving all logits to m-pin.logits
  0.01.228.973 I perplexity: tokenizing the input ..
  0.01.511.503 I perplexity: tokenization took 282.522 ms
  0.01.511.837 I perplexity: calculating perplexity over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
  0.03.002.189 I perplexity: 1.48 seconds per pass - ETA 0.18 minutes
  [1]10.8003,[2]13.3032,[3]14.3658,[4]14.2220,[5]13.8769,[6]14.1767,[7]14.8447,[8]15.4222,
  0.14.254.771 I Final estimate: PPL = 15.4222 +/- 0.96389
```

### `quant-Q4_K_M.log`

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.254595 ±   0.004778
  95.0%   KLD:   0.619958
  Median  KLD:   0.216344
  5.0%   KLD:   0.007307
  1.0%   KLD:   0.000787
  0.1%   KLD:   0.000013
  Minimum KLD:   0.000008
  Same top p: 72.206 ± 0.992 %
```

### `quant-Q8_0.log` (the same log, trimmed to its measurement lines)

```
  chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
  Mean    KLD:   0.018599 ±   0.000340
  95.0%   KLD:   0.044641
  Median  KLD:   0.016153
  10.0%   KLD:   0.001971
  5.0%   KLD:   0.000401
  1.0%   KLD:   0.000037
  0.1%   KLD:   0.000002
  Minimum KLD:  -0.000000
  Mean    Δp: -0.178 ± 0.071 %
  Same top p: 92.157 ± 0.595 %
```

### `reference-f16.log` (the same log, trimmed to its measurement lines)

```
  0.00.719.941 I perplexity: saving all logits to /home/bcloud/models/hfgate/mamba-370m/mamba370-f16.logits
  0.00.719.954 I perplexity: tokenizing the input ..
  0.00.989.520 I perplexity: tokenization took 269.557 ms
  0.00.989.869 I perplexity: calculating perplexity over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
  0.04.544.921 I perplexity: 3.54 seconds per pass - ETA 0.47 minutes
  [1]10.8003,[2]13.3032,[3]14.3658,[4]14.2220,[5]13.8769,[6]14.1767,[7]14.8447,[8]15.4222,
  0.27.642.251 I Final estimate: PPL = 15.4222 +/- 0.96389
```
