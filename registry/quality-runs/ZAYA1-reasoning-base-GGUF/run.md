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

convention   the registry row carries the Q8_0 number; the Q4_K_M this repo also publishes is 15 points
             under the bar, which the row cannot express -- read the logs before calling the row clean.
