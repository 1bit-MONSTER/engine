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
0.00.384.577 W load: control-looking token:    212 '</s>' was not control-type; this is probably a bug in the model. its type will be overridden
0.04.188.958 I cmn          init: llama threadpool init, n_threads = 4
0.05.426.582 I 
0.05.427.058 I system_info: n_threads = 4 (n_threads_batch = 4) / 16 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | 
0.05.460.251 I kl_divergence: computing over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
0.12.016.199 I kl_divergence: 6.56 seconds per pass - ETA 0.87 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1       5.1817 ±    0.8549       0.00366 ±    0.00617       0.00480 ±    0.00038     2.139 ±  0.157 %    98.431 ±  0.780 %
   2       7.3152 ±    0.9377       0.00825 ±    0.00627       0.00539 ±    0.00025     2.027 ±  0.106 %    95.882 ±  0.881 %
   3       5.2515 ±    0.5058       0.00605 ±    0.00449       0.00554 ±    0.00039     1.994 ±  0.090 %    96.732 ±  0.643 %
   4       5.6482 ±    0.4583       0.00581 ±    0.00386       0.00584 ±    0.00031     2.131 ±  0.082 %    96.373 ±  0.586 %
   5       6.1024 ±    0.4334       0.00638 ±    0.00341       0.00625 ±    0.00027     2.182 ±  0.074 %    95.843 ±  0.559 %
   6       6.6035 ±    0.4317       0.00582 ±    0.00311       0.00644 ±    0.00025     2.287 ±  0.104 %    96.078 ±  0.496 %
   7       7.1056 ±    0.4351       0.00703 ±    0.00335       0.00656 ±    0.00023     2.296 ±  0.104 %    95.854 ±  0.472 %
   8       7.5415 ±    0.4317       0.00719 ±    0.00310       0.00687 ±    0.00022     2.280 ±  0.094 %    95.784 ±  0.445 %

====== Perplexity statistics ======
Mean PPL(Q)                   :   7.541538 ±   0.431667
Mean PPL(base)                :   7.487497 ±   0.425492
Cor(ln(PPL(Q)), ln(PPL(base))):  99.86%
Mean ln(PPL(Q)/PPL(base))     :   0.007192 ±   0.003098
Mean PPL(Q)/PPL(base)         :   1.007218 ±   0.003120
Mean PPL(Q)-PPL(base)         :   0.054042 ±   0.023886

====== KL divergence statistics ======
Mean    KLD:   0.006873 ±   0.000216
Maximum KLD:   0.242734
99.9%   KLD:   0.125894
99.0%   KLD:   0.034854
95.0%   KLD:   0.017688
90.0%   KLD:   0.013782
Median  KLD:   0.005344
10.0%   KLD:   0.000200
 5.0%   KLD:   0.000036
 1.0%   KLD:   0.000001
 0.1%   KLD:  -0.000006
Minimum KLD:  -0.000014

====== Token probability statistics ======
Mean    Δp: -0.026 ± 0.050 %
Maximum Δp: 20.810%
99.9%   Δp:  8.162%
99.0%   Δp:  6.082%
95.0%   Δp:  3.755%
90.0%   Δp:  2.495%
75.0%   Δp:  0.553%
Median  Δp: -0.000%
25.0%   Δp: -0.563%
10.0%   Δp: -2.502%
 5.0%   Δp: -4.041%
 1.0%   Δp: -6.549%
 0.1%   Δp: -10.055%
Minimum Δp: -24.087%
RMS Δp    :  2.280 ± 0.094 %
Same top p: 95.784 ± 0.445 %

