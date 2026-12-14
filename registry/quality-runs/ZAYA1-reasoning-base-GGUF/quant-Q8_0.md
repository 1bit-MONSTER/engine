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
0.00.428.428 W load: control-looking token:    212 '</s>' was not control-type; this is probably a bug in the model. its type will be overridden
0.04.347.996 I cmn          init: llama threadpool init, n_threads = 4
0.06.093.922 I 
0.06.094.354 I system_info: n_threads = 4 (n_threads_batch = 4) / 16 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | 
0.06.126.821 I kl_divergence: computing over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
0.15.508.575 I kl_divergence: 9.38 seconds per pass - ETA 1.25 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1       6.7078 ±    1.2138       0.00856 ±    0.00544       0.00379 ±    0.00027     1.789 ±  0.123 %    97.647 ±  0.951 %
   2       8.9265 ±    1.2015       0.00639 ±    0.00676       0.00571 ±    0.00041     1.913 ±  0.093 %    97.059 ±  0.749 %
   3       7.6838 ±    0.7970       0.00446 ±    0.00523       0.00660 ±    0.00069     2.236 ±  0.135 %    97.386 ±  0.577 %
   4       8.0942 ±    0.7173       0.00442 ±    0.00430       0.00641 ±    0.00053     2.190 ±  0.109 %    96.863 ±  0.546 %
   5       8.4207 ±    0.6601       0.00274 ±    0.00384       0.00709 ±    0.00051     2.295 ±  0.116 %    96.471 ±  0.517 %
   6       8.8858 ±    0.6332       0.00292 ±    0.00344       0.00718 ±    0.00044     2.339 ±  0.108 %    96.144 ±  0.492 %
   7       9.3488 ±    0.6169       0.00574 ±    0.00340       0.00699 ±    0.00038     2.286 ±  0.096 %    96.078 ±  0.460 %
   8       9.9189 ±    0.6138       0.00755 ±    0.00325       0.00734 ±    0.00034     2.356 ±  0.092 %    95.637 ±  0.452 %

====== Perplexity statistics ======
Mean PPL(Q)                   :   9.918941 ±   0.613800
Mean PPL(base)                :   9.844334 ±   0.604432
Cor(ln(PPL(Q)), ln(PPL(base))):  99.86%
Mean ln(PPL(Q)/PPL(base))     :   0.007550 ±   0.003251
Mean PPL(Q)/PPL(base)         :   1.007579 ±   0.003276
Mean PPL(Q)-PPL(base)         :   0.074607 ±   0.033122

====== KL divergence statistics ======
Mean    KLD:   0.007340 ±   0.000344
Maximum KLD:   0.462878
99.9%   KLD:   0.201196
99.0%   KLD:   0.055500
95.0%   KLD:   0.018985
90.0%   KLD:   0.013574
Median  KLD:   0.004862
10.0%   KLD:   0.000194
 5.0%   KLD:   0.000043
 1.0%   KLD:   0.000004
 0.1%   KLD:  -0.000008
Minimum KLD:  -0.000025

====== Token probability statistics ======
Mean    Δp: -0.000 ± 0.052 %
Maximum Δp: 13.475%
99.9%   Δp:  9.158%
99.0%   Δp:  6.862%
95.0%   Δp:  4.039%
90.0%   Δp:  2.306%
75.0%   Δp:  0.489%
Median  Δp: -0.000%
25.0%   Δp: -0.511%
10.0%   Δp: -2.262%
 5.0%   Δp: -3.637%
 1.0%   Δp: -6.861%
 0.1%   Δp: -17.688%
Minimum Δp: -20.176%
RMS Δp    :  2.356 ± 0.092 %
Same top p: 95.637 ± 0.452 %

