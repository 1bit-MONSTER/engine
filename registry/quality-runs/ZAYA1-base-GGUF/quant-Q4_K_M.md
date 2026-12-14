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
0.00.394.626 W load: control-looking token:    212 '</s>' was not control-type; this is probably a bug in the model. its type will be overridden
0.04.878.122 I cmn          init: llama threadpool init, n_threads = 4
0.05.667.539 I 
0.05.668.079 I system_info: n_threads = 4 (n_threads_batch = 4) / 16 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | 
0.05.696.595 I kl_divergence: computing over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
0.08.767.548 I kl_divergence: 3.07 seconds per pass - ETA 0.40 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1       5.5599 ±    0.9220       0.07409 ±    0.02947       0.12984 ±    0.01099     9.947 ±  0.741 %    87.451 ±  2.079 %
   2       8.3000 ±    1.0761       0.13455 ±    0.02420       0.14871 ±    0.00829     9.334 ±  0.511 %    81.569 ±  1.719 %
   3       6.0539 ±    0.5910       0.14825 ±    0.02182       0.18109 ±    0.01228    12.909 ±  0.955 %    82.745 ±  1.367 %
   4       6.5756 ±    0.5469       0.15784 ±    0.01949       0.18078 ±    0.00994    12.586 ±  0.772 %    82.353 ±  1.194 %
   5       7.0252 ±    0.5104       0.14721 ±    0.01702       0.17922 ±    0.00837    12.319 ±  0.652 %    81.412 ±  1.090 %
   6       7.6293 ±    0.5127       0.15022 ±    0.01520       0.17740 ±    0.00714    11.926 ±  0.585 %    81.046 ±  1.002 %
   7       8.2043 ±    0.5175       0.15081 ±    0.01430       0.17666 ±    0.00630    11.661 ±  0.524 %    80.560 ±  0.937 %
   8       8.6738 ±    0.5101       0.14707 ±    0.01333       0.17983 ±    0.00567    11.583 ±  0.474 %    80.000 ±  0.886 %

====== Perplexity statistics ======
Mean PPL(Q)                   :   8.673784 ±   0.510136
Mean PPL(base)                :   7.487497 ±   0.425492
Cor(ln(PPL(Q)), ln(PPL(base))):  97.40%
Mean ln(PPL(Q)/PPL(base))     :   0.147071 ±   0.013334
Mean PPL(Q)/PPL(base)         :   1.158436 ±   0.015447
Mean PPL(Q)-PPL(base)         :   1.186287 ±   0.135852

====== KL divergence statistics ======
Mean    KLD:   0.179826 ±   0.005672
Maximum KLD:   4.790678
99.9%   KLD:   2.889585
99.0%   KLD:   1.043329
95.0%   KLD:   0.486922
90.0%   KLD:   0.381223
Median  KLD:   0.123799
10.0%   KLD:   0.006976
 5.0%   KLD:   0.002113
 1.0%   KLD:   0.000366
 0.1%   KLD:   0.000031
Minimum KLD:   0.000003

====== Token probability statistics ======
Mean    Δp: -2.473 ± 0.251 %
Maximum Δp: 53.797%
99.9%   Δp: 46.238%
99.0%   Δp: 27.770%
95.0%   Δp: 12.493%
90.0%   Δp:  6.912%
75.0%   Δp:  0.681%
Median  Δp: -0.387%
25.0%   Δp: -5.103%
10.0%   Δp: -14.491%
 5.0%   Δp: -21.015%
 1.0%   Δp: -40.042%
 0.1%   Δp: -89.978%
Minimum Δp: -93.084%
RMS Δp    : 11.583 ± 0.474 %
Same top p: 80.000 ± 0.886 %

