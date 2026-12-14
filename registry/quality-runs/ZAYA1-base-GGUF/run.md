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

convention   the registry row carries the Q8_0 number (the ZAYA1 91.6 % held case was measured on Q8_0).
             This repo also publishes Q4_K_M at 80.000 % -- far under the bar, and worth knowing before
             calling the row clean: the box judges the bytes, a reader still needs the quant.
