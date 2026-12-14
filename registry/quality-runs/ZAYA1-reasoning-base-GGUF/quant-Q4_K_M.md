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
0.00.382.289 W load: control-looking token:    212 '</s>' was not control-type; this is probably a bug in the model. its type will be overridden
0.05.028.912 I cmn          init: llama threadpool init, n_threads = 4
0.05.730.822 I 
0.05.731.950 I system_info: n_threads = 4 (n_threads_batch = 4) / 16 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | 
0.05.769.620 I kl_divergence: computing over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
0.09.088.514 I kl_divergence: 3.32 seconds per pass - ETA 0.43 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1       7.2920 ±    1.3608       0.09207 ±    0.02828       0.10713 ±    0.00842     8.820 ±  0.649 %    85.882 ±  2.185 %
   2      10.0523 ±    1.3929       0.12517 ±    0.02484       0.11533 ±    0.00608     8.115 ±  0.442 %    83.725 ±  1.636 %
   3       8.4688 ±    0.8937       0.10173 ±    0.01982       0.12704 ±    0.00550     9.419 ±  0.511 %    83.399 ±  1.346 %
   4       9.1521 ±    0.8335       0.12726 ±    0.01906       0.13673 ±    0.00487     9.352 ±  0.417 %    83.824 ±  1.154 %
   5       9.5313 ±    0.7607       0.12664 ±    0.01703       0.14414 ±    0.00455     9.559 ±  0.363 %    82.588 ±  1.062 %
   6      10.0246 ±    0.7281       0.12352 ±    0.01506       0.14409 ±    0.00396     9.525 ±  0.331 %    81.503 ±  0.993 %
   7      10.5089 ±    0.7052       0.12271 ±    0.01373       0.14419 ±    0.00357     9.484 ±  0.301 %    80.952 ±  0.930 %
   8      11.1248 ±    0.7024       0.12228 ±    0.01277       0.14498 ±    0.00325     9.367 ±  0.278 %    80.686 ±  0.874 %

====== Perplexity statistics ======
Mean PPL(Q)                   :  11.124823 ±   0.702372
Mean PPL(base)                :   9.844334 ±   0.604432
Cor(ln(PPL(Q)), ln(PPL(base))):  97.94%
Mean ln(PPL(Q)/PPL(base))     :   0.122283 ±   0.012769
Mean PPL(Q)/PPL(base)         :   1.130074 ±   0.014430
Mean PPL(Q)-PPL(base)         :   1.280489 ±   0.164679

====== KL divergence statistics ======
Mean    KLD:   0.144979 ±   0.003253
Maximum KLD:   1.517287
99.9%   KLD:   1.138088
99.0%   KLD:   0.717593
95.0%   KLD:   0.394135
90.0%   KLD:   0.316537
Median  KLD:   0.112475
10.0%   KLD:   0.005208
 5.0%   KLD:   0.001324
 1.0%   KLD:   0.000200
 0.1%   KLD:   0.000030
Minimum KLD:   0.000002

====== Token probability statistics ======
Mean    Δp: -1.568 ± 0.205 %
Maximum Δp: 59.418%
99.9%   Δp: 46.744%
99.0%   Δp: 24.240%
95.0%   Δp: 12.498%
90.0%   Δp:  7.122%
75.0%   Δp:  0.957%
Median  Δp: -0.120%
25.0%   Δp: -4.265%
10.0%   Δp: -12.438%
 5.0%   Δp: -17.384%
 1.0%   Δp: -32.603%
 0.1%   Δp: -43.480%
Minimum Δp: -46.298%
RMS Δp    :  9.367 ± 0.278 %
Same top p: 80.686 ± 0.874 %

