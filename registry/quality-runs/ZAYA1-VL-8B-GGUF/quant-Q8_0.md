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
0.00.404.052 W load: control-looking token:    212 '</s>' was not control-type; this is probably a bug in the model. its type will be overridden
0.04.428.037 I cmn          init: llama threadpool init, n_threads = 4
0.05.938.131 I 
0.05.938.756 I system_info: n_threads = 4 (n_threads_batch = 4) / 16 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | 
0.05.972.421 I kl_divergence: computing over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
0.14.211.637 I kl_divergence: 8.24 seconds per pass - ETA 1.08 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1      11.4643 ±    2.4719      -0.00548 ±    0.00775       0.00620 ±    0.00104     2.464 ±  0.495 %    96.471 ±  1.158 %
   2      15.7622 ±    2.4565       0.00933 ±    0.01021       0.00685 ±    0.00150     2.127 ±  0.319 %    97.059 ±  0.749 %
   3      13.5721 ±    1.6106       0.00532 ±    0.00739       0.00817 ±    0.00146     2.460 ±  0.462 %    96.340 ±  0.679 %
   4      12.6590 ±    1.2543       0.00501 ±    0.00570       0.00719 ±    0.00112     2.329 ±  0.371 %    96.961 ±  0.538 %
   5      12.4072 ±    1.0661       0.00547 ±    0.00476       0.00693 ±    0.00091     2.215 ±  0.313 %    96.941 ±  0.482 %
   6      13.0630 ±    1.0254       0.00598 ±    0.00405       0.00636 ±    0.00076     2.074 ±  0.279 %    96.928 ±  0.441 %
   7      13.6284 ±    0.9870       0.00451 ±    0.00362       0.00653 ±    0.00078     1.976 ±  0.251 %    97.087 ±  0.398 %
   8      14.6408 ±    1.0004       0.00324 ±    0.00358       0.00646 ±    0.00070     2.016 ±  0.239 %    96.814 ±  0.389 %

====== Perplexity statistics ======
Mean PPL(Q)                   :  14.640754 ±   1.000397
Mean PPL(base)                :  14.593387 ±   0.993422
Cor(ln(PPL(Q)), ln(PPL(base))):  99.86%
Mean ln(PPL(Q)/PPL(base))     :   0.003240 ±   0.003580
Mean PPL(Q)/PPL(base)         :   1.003246 ±   0.003591
Mean PPL(Q)-PPL(base)         :   0.047366 ±   0.052652

====== KL divergence statistics ======
Mean    KLD:   0.006465 ±   0.000698
Maximum KLD:   0.709882
99.9%   KLD:   0.566922
99.0%   KLD:   0.080122
95.0%   KLD:   0.020242
90.0%   KLD:   0.010033
Median  KLD:   0.001897
10.0%   KLD:   0.000156
 5.0%   KLD:   0.000031
 1.0%   KLD:  -0.000014
 0.1%   KLD:  -0.000472
Minimum KLD:  -0.000561

====== Token probability statistics ======
Mean    Δp: -0.044 ± 0.045 %
Maximum Δp: 28.901%
99.9%   Δp: 14.487%
99.0%   Δp:  4.813%
95.0%   Δp:  2.208%
90.0%   Δp:  1.149%
75.0%   Δp:  0.241%
Median  Δp: -0.000%
25.0%   Δp: -0.275%
10.0%   Δp: -1.206%
 5.0%   Δp: -2.409%
 1.0%   Δp: -5.119%
 0.1%   Δp: -16.878%
Minimum Δp: -39.783%
RMS Δp    :  2.016 ± 0.239 %
Same top p: 96.814 ± 0.389 %

