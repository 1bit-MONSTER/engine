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

logs   reference-*.log (the recording pass) and quant-*.log (one per measured quant);
       `Same top p` in each quant log is the headline number this registry row records.

crosscheck  both numbers were re-measured with the tree's OWN pinned llama.cpp (`110e8b551`, the gitlink at
           `origin/main`, built `-GGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release`, CPU, same window and corpus) --
           `crosscheck-*.log` in this directory. Same top p and KLD are IDENTICAL to the digit:
             Mamba-370M      Q8_0  92.157 +/- 0.595 %, KLD 0.016153  (both builds)
             BlackMamba-1.5B Q8_0  97.794 +/- 0.325 %, KLD 0.000730  (both builds)
           so the number is a property of the bytes, not of which of the two builds ran.

convention   the registry row carries the Q8_0 number (the closest published quant to full
             precision, and the row ZAYA1 Q8_0 91.6 % was measured and held on). Lower-precision
             quants are measured too and are in the same directory, because a repo that ships them
             ships them to users.
