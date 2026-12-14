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
0.00.273.479 I cmn          init: llama threadpool init, n_threads = 4
0.00.353.803 I 
0.00.353.882 I system_info: n_threads = 4 (n_threads_batch = 4) / 16 | CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | BMI2 = 1 | AVX512 = 1 | AVX512_VBMI = 1 | AVX512_VNNI = 1 | AVX512_BF16 = 1 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | 
0.00.360.205 I kl_divergence: computing over 8 chunks, n_ctx=512, batch_size=512, n_seq=1
0.02.982.414 I kl_divergence: 2.62 seconds per pass - ETA 0.33 minutes

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1      14.0165 ±    2.7507       0.26065 ±    0.04788       0.22914 ±    0.01496    12.623 ±  0.982 %    76.078 ±  2.677 %
   2      17.6345 ±    2.5436       0.29330 ±    0.03601       0.24958 ±    0.01052    13.122 ±  0.754 %    73.529 ±  1.955 %
   3      18.5112 ±    2.1217       0.26504 ±    0.02836       0.25462 ±    0.00811    13.117 ±  0.598 %    72.810 ±  1.610 %
   4      17.9127 ±    1.6992       0.23936 ±    0.02367       0.24712 ±    0.00654    12.472 ±  0.497 %    72.647 ±  1.396 %
   5      17.5033 ±    1.4471       0.23907 ±    0.02073       0.24307 ±    0.00559    12.142 ±  0.427 %    72.157 ±  1.256 %
   6      18.1109 ±    1.3584       0.25068 ±    0.01891       0.24438 ±    0.00549    11.922 ±  0.440 %    72.418 ±  1.143 %
   7      18.7775 ±    1.3056       0.24005 ±    0.01769       0.24787 ±    0.00502    12.035 ±  0.414 %    73.053 ±  1.050 %
   8      19.5267 ±    1.2808       0.24038 ±    0.01674       0.25460 ±    0.00478    12.029 ±  0.385 %    72.206 ±  0.992 %

====== Perplexity statistics ======
Mean PPL(Q)                   :  19.526660 ±   1.280845
Mean PPL(base)                :  15.354373 ±   0.951163
Cor(ln(PPL(Q)), ln(PPL(base))):  96.72%
Mean ln(PPL(Q)/PPL(base))     :   0.240380 ±   0.016739
Mean PPL(Q)/PPL(base)         :   1.271733 ±   0.021287
Mean PPL(Q)-PPL(base)         :   4.172286 ±   0.434402

====== KL divergence statistics ======
Mean    KLD:   0.254595 ±   0.004778
Maximum KLD:   3.477034
99.9%   KLD:   1.681422
99.0%   KLD:   0.912234
95.0%   KLD:   0.619958
90.0%   KLD:   0.492569
Median  KLD:   0.216344
10.0%   KLD:   0.032622
 5.0%   KLD:   0.007307
 1.0%   KLD:   0.000787
 0.1%   KLD:   0.000013
Minimum KLD:   0.000008

====== Token probability statistics ======
Mean    Δp: -1.942 ± 0.263 %
Maximum Δp: 64.992%
99.9%   Δp: 43.164%
99.0%   Δp: 28.347%
95.0%   Δp: 16.144%
90.0%   Δp:  9.395%
75.0%   Δp:  1.076%
Median  Δp: -0.116%
25.0%   Δp: -4.475%
10.0%   Δp: -14.782%
 5.0%   Δp: -23.164%
 1.0%   Δp: -42.599%
 0.1%   Δp: -62.177%
Minimum Δp: -92.860%
RMS Δp    : 12.029 ± 0.385 %
Same top p: 72.206 ± 0.992 %

