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
0.01.124.782 I cmn          init: llama threadpool init, n_threads = 4
0.01.142.586 I 
0.01.142.663 I system_info: n_threads = 4 (n_threads_batch = 4) / 16 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | 
0.01.148.563 I kl_divergence: computing over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
0.02.455.243 I kl_divergence: 1.31 seconds per pass - ETA 0.17 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1      12.0398 ±    2.0976      -0.01160 ±    0.01125       0.03115 ±    0.02977     1.155 ±  0.186 %    98.039 ±  0.870 %
   2      14.6785 ±    1.8777      -0.00486 ±    0.00576       0.01607 ±    0.01489     0.944 ±  0.119 %    98.824 ±  0.478 %
   3      15.5345 ±    1.6236       0.00002 ±    0.00465       0.01156 ±    0.00993     0.992 ±  0.089 %    98.562 ±  0.431 %
   4      15.4020 ±    1.3496       0.00077 ±    0.00392       0.00936 ±    0.00745     0.972 ±  0.072 %    98.529 ±  0.377 %
   5      15.1282 ±    1.1504       0.00018 ±    0.00322       0.00774 ±    0.00596     1.047 ±  0.138 %    98.510 ±  0.339 %
   6      15.4007 ±    1.0679       0.00143 ±    0.00274       0.00675 ±    0.00497     1.005 ±  0.120 %    98.366 ±  0.324 %
   7      16.3037 ±    1.0582       0.00127 ±    0.00249       0.00608 ±    0.00426     1.039 ±  0.123 %    98.151 ±  0.319 %
   8      17.0317 ±    1.0423       0.00076 ±    0.00224       0.00586 ±    0.00373     1.046 ±  0.109 %    97.794 ±  0.325 %

====== Perplexity statistics ======
Mean PPL(Q)                   :  17.031689 ±   1.042259
Mean PPL(base)                :  17.018672 ±   1.040610
Cor(ln(PPL(Q)), ln(PPL(base))):  99.93%
Mean ln(PPL(Q)/PPL(base))     :   0.000765 ±   0.002236
Mean PPL(Q)/PPL(base)         :   1.000765 ±   0.002238
Mean PPL(Q)-PPL(base)         :   0.013018 ±   0.038100

====== KL divergence statistics ======
Mean    KLD:   0.005857 ±   0.003730
Maximum KLD:   7.592618
99.9%   KLD:   0.197090
99.0%   KLD:   0.036635
95.0%   KLD:   0.003624
90.0%   KLD:   0.002179
Median  KLD:   0.000730
10.0%   KLD:   0.000165
 5.0%   KLD:   0.000060
 1.0%   KLD:   0.000002
 0.1%   KLD:  -0.000001
Minimum KLD:  -0.000001

====== Token probability statistics ======
Mean    Δp: -0.013 ± 0.023 %
Maximum Δp: 18.396%
99.9%   Δp:  8.064%
99.0%   Δp:  2.460%
95.0%   Δp:  1.053%
90.0%   Δp:  0.661%
75.0%   Δp:  0.154%
Median  Δp: -0.000%
25.0%   Δp: -0.166%
10.0%   Δp: -0.641%
 5.0%   Δp: -1.210%
 1.0%   Δp: -2.981%
 0.1%   Δp: -6.141%
Minimum Δp: -8.844%
RMS Δp    :  1.046 ± 0.109 %
Same top p: 97.794 ± 0.325 %

