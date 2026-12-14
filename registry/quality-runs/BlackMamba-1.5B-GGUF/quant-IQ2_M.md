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
0.00.712.488 I cmn          init: llama threadpool init, n_threads = 4
0.00.745.198 I 
0.00.745.271 I system_info: n_threads = 4 (n_threads_batch = 4) / 16 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | 
0.00.751.201 I kl_divergence: computing over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
0.01.702.924 I kl_divergence: 0.95 seconds per pass - ETA 0.12 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1      14.3956 ±    2.5893       0.16711 ±    0.05002       0.26281 ±    0.03020    13.413 ±  1.223 %    76.471 ±  2.662 %
   2      18.2495 ±    2.3873       0.21290 ±    0.03450       0.25245 ±    0.01881    14.461 ±  1.105 %    74.902 ±  1.922 %
   3      19.0650 ±    2.0266       0.20481 ±    0.02833       0.24557 ±    0.01387    14.051 ±  0.848 %    75.817 ±  1.549 %
   4      18.7134 ±    1.6648       0.19552 ±    0.02353       0.22832 ±    0.01077    13.048 ±  0.698 %    75.196 ±  1.353 %
   5      17.9253 ±    1.3827       0.16984 ±    0.02018       0.21305 ±    0.00880    12.309 ±  0.601 %    76.392 ±  1.190 %
   6      18.1377 ±    1.2762       0.16501 ±    0.01823       0.20508 ±    0.00748    11.862 ±  0.534 %    77.059 ±  1.075 %
   7      19.0868 ±    1.2551       0.15888 ±    0.01688       0.20306 ±    0.00662    11.727 ±  0.483 %    77.143 ±  0.994 %
   8      19.8796 ±    1.2320       0.15538 ±    0.01566       0.19946 ±    0.00594    11.396 ±  0.448 %    76.324 ±  0.941 %

====== Perplexity statistics ======
Mean PPL(Q)                   :  19.879582 ±   1.232005
Mean PPL(base)                :  17.018672 ±   1.040610
Cor(ln(PPL(Q)), ln(PPL(base))):  96.77%
Mean ln(PPL(Q)/PPL(base))     :   0.155382 ±   0.015663
Mean PPL(Q)/PPL(base)         :   1.168104 ±   0.018296
Mean PPL(Q)-PPL(base)         :   2.860910 ±   0.345544

====== KL divergence statistics ======
Mean    KLD:   0.199456 ±   0.005945
Maximum KLD:   6.027948
99.9%   KLD:   2.338055
99.0%   KLD:   1.418622
95.0%   KLD:   0.568178
90.0%   KLD:   0.386426
Median  KLD:   0.136003
10.0%   KLD:   0.034943
 5.0%   KLD:   0.014552
 1.0%   KLD:   0.001910
 0.1%   KLD:   0.000540
Minimum KLD:   0.000238

====== Token probability statistics ======
Mean    Δp: -2.594 ± 0.246 %
Maximum Δp: 59.691%
99.9%   Δp: 37.374%
99.0%   Δp: 21.983%
95.0%   Δp: 11.071%
90.0%   Δp:  6.326%
75.0%   Δp:  0.632%
Median  Δp: -0.161%
25.0%   Δp: -4.226%
10.0%   Δp: -13.698%
 5.0%   Δp: -22.534%
 1.0%   Δp: -43.323%
 0.1%   Δp: -72.347%
Minimum Δp: -88.076%
RMS Δp    : 11.396 ± 0.448 %
Same top p: 76.324 ± 0.941 %

