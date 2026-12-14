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
0.00.385.340 W load: control-looking token:    212 '</s>' was not control-type; this is probably a bug in the model. its type will be overridden
0.04.768.955 I cmn          init: llama threadpool init, n_threads = 4
0.05.364.475 I 
0.05.365.160 I system_info: n_threads = 4 (n_threads_batch = 4) / 16 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | 
0.05.393.924 I kl_divergence: computing over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
0.08.094.710 I kl_divergence: 2.70 seconds per pass - ETA 0.35 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1      12.5058 ±    2.7967       0.08148 ±    0.03166       0.08948 ±    0.00935     7.433 ±  0.652 %    86.667 ±  2.133 %
   2      17.3251 ±    2.7961       0.10387 ±    0.02752       0.10108 ±    0.00657     7.218 ±  0.458 %    85.882 ±  1.543 %
   3      14.8294 ±    1.8198       0.09392 ±    0.02076       0.10144 ±    0.00525     7.099 ±  0.351 %    84.967 ±  1.293 %
   4      13.5580 ±    1.3788       0.07362 ±    0.01682       0.09561 ±    0.00415     7.078 ±  0.298 %    85.490 ±  1.103 %
   5      13.2602 ±    1.1680       0.07195 ±    0.01455       0.09164 ±    0.00349     7.060 ±  0.281 %    85.412 ±  0.989 %
   6      14.1192 ±    1.1371       0.08373 ±    0.01303       0.09282 ±    0.00306     6.938 ±  0.253 %    84.771 ±  0.919 %
   7      14.6974 ±    1.0884       0.08002 ±    0.01198       0.09331 ±    0.00284     6.736 ±  0.230 %    85.098 ±  0.843 %
   8      15.7783 ±    1.1044       0.07807 ±    0.01128       0.09547 ±    0.00275     6.790 ±  0.253 %    84.510 ±  0.801 %

====== Perplexity statistics ======
Mean PPL(Q)                   :  15.778292 ±   1.104405
Mean PPL(base)                :  14.593387 ±   0.993422
Cor(ln(PPL(Q)), ln(PPL(base))):  98.70%
Mean ln(PPL(Q)/PPL(base))     :   0.078067 ±   0.011278
Mean PPL(Q)/PPL(base)         :   1.081195 ±   0.012193
Mean PPL(Q)-PPL(base)         :   1.184905 ±   0.201872

====== KL divergence statistics ======
Mean    KLD:   0.095469 ±   0.002753
Maximum KLD:   1.727273
99.9%   KLD:   1.097353
99.0%   KLD:   0.622372
95.0%   KLD:   0.297615
90.0%   KLD:   0.205100
Median  KLD:   0.062087
10.0%   KLD:   0.005609
 5.0%   KLD:   0.001555
 1.0%   KLD:   0.000088
 0.1%   KLD:   0.000020
Minimum KLD:  -0.001827

====== Token probability statistics ======
Mean    Δp: -0.922 ± 0.149 %
Maximum Δp: 36.952%
99.9%   Δp: 30.293%
99.0%   Δp: 17.437%
95.0%   Δp:  8.356%
90.0%   Δp:  4.890%
75.0%   Δp:  0.748%
Median  Δp: -0.028%
25.0%   Δp: -2.388%
10.0%   Δp: -7.746%
 5.0%   Δp: -12.765%
 1.0%   Δp: -23.636%
 0.1%   Δp: -37.744%
Minimum Δp: -62.593%
RMS Δp    :  6.790 ± 0.253 %
Same top p: 84.510 ± 0.801 %

