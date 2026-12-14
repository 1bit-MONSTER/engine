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
  BlackMamba-1.5B-IQ2_M.gguf         sha256 11fd573c92976cbc62487b4b8b89bf5f5fb30870db05c3f9ca51c33c89fd5734
      measured: Same top p 76.324 ± 0.941 %, Median KLD 0.136003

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
