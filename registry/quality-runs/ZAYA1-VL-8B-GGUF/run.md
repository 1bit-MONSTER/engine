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

convention   the registry row carries the Q8_0 number; this repo's Q4_K_M is 84.510 %, ten points under
             the bar, so read the logs before calling the row clean.
