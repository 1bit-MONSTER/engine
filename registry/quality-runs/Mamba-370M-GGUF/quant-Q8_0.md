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
0.00.537.305 I cmn          init: llama threadpool init, n_threads = 4
0.00.798.458 I 
0.00.799.864 I system_info: n_threads = 4 (n_threads_batch = 4) / 16 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | 
0.00.805.733 I kl_divergence: computing over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
0.05.196.962 I kl_divergence: 4.39 seconds per pass - ETA 0.58 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1      10.9050 ±    1.9695       0.00964 ±    0.01179       0.01597 ±    0.00100     3.094 ±  0.214 %    95.686 ±  1.275 %
   2      13.5665 ±    1.8300       0.03104 ±    0.01384       0.01749 ±    0.00078     3.539 ±  0.297 %    93.922 ±  1.059 %
   3      14.7745 ±    1.6246       0.03957 ±    0.01091       0.01833 ±    0.00062     3.551 ±  0.224 %    93.464 ±  0.894 %
   4      14.6273 ±    1.3290       0.03674 ±    0.00875       0.01778 ±    0.00049     3.406 ±  0.183 %    93.137 ±  0.792 %
   5      14.2598 ±    1.1257       0.03413 ±    0.00742       0.01775 ±    0.00043     3.306 ±  0.155 %    92.549 ±  0.736 %
   6      14.5091 ±    1.0308       0.02894 ±    0.00650       0.01779 ±    0.00038     3.223 ±  0.136 %    92.549 ±  0.672 %
   7      15.1759 ±    1.0109       0.02709 ±    0.00580       0.01781 ±    0.00035     3.184 ±  0.123 %    92.605 ±  0.620 %
   8      15.8063 ±    0.9941       0.02901 ±    0.00535       0.01860 ±    0.00034     3.210 ±  0.113 %    92.157 ±  0.595 %

====== Perplexity statistics ======
Mean PPL(Q)                   :  15.806268 ±   0.994061
Mean PPL(base)                :  15.354373 ±   0.951163
Cor(ln(PPL(Q)), ln(PPL(base))):  99.64%
Mean ln(PPL(Q)/PPL(base))     :   0.029006 ±   0.005354
Mean PPL(Q)/PPL(base)         :   1.029431 ±   0.005511
Mean PPL(Q)-PPL(base)         :   0.451895 ±   0.092631

====== KL divergence statistics ======
Mean    KLD:   0.018599 ±   0.000340
Maximum KLD:   0.193436
99.9%   KLD:   0.104302
99.0%   KLD:   0.071574
95.0%   KLD:   0.044641
90.0%   KLD:   0.036663
Median  KLD:   0.016153
10.0%   KLD:   0.001971
 5.0%   KLD:   0.000401
 1.0%   KLD:   0.000037
 0.1%   KLD:   0.000002
Minimum KLD:  -0.000000

====== Token probability statistics ======
Mean    Δp: -0.178 ± 0.071 %
Maximum Δp: 18.351%
99.9%   Δp: 14.401%
99.0%   Δp:  8.965%
95.0%   Δp:  4.979%
90.0%   Δp:  2.866%
75.0%   Δp:  0.508%
Median  Δp: -0.005%
25.0%   Δp: -0.825%
10.0%   Δp: -3.382%
 5.0%   Δp: -5.640%
 1.0%   Δp: -9.914%
 0.1%   Δp: -16.207%
Minimum Δp: -29.339%
RMS Δp    :  3.210 ± 0.113 %
Same top p: 92.157 ± 0.595 %

