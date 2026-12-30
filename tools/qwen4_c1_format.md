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
# Qwen4 CIRU C1_G16 expert stacks

The fork assigns types 45 and 46 in
[ggml.h lines 433–440](../third_party/llama.cpp/ggml/include/ggml.h#L433-L440).
Each GGML block spans **one whole row**. The 16-value groups within that row
share codebook entries. [ggml.c lines 695–708](../third_party/llama.cpp/ggml/src/ggml.c#L695-L708)
give these sizes and leave the generic conversion callback unset.

| GGML type | Projection in the 35B IU4 file | K | Code bytes | Index bytes | Bytes per row |
|---|---|---:|---:|---:|---:|
| 45 C1_G16_K2048 | gate, up | 2048 | 1024 | 128 | 1152 |
| 46 C1_G16_K512 | down | 512 | 256 | 32 | 288 |

## Three tensors per projection

For a stem such as `blk.0.ffn_gate_exps`, append each suffix directly to the
stem. GGUF lists the fastest dimension first. E counts experts and R counts
output rows per expert. The example file has E = 256 and R = 512 for gate
and up, R = 2048 for down.

| Suffix | GGUF dimensions | Contiguous NumPy view | Contents |
|---|---|---|---|
| `.weight` | (K, R, E) | uint8 [E, R, 9K/16] | packed codes followed by indices in each row |
| `.c1_rows` | (R, E) | little-endian F16 [E, R] | one multiplier r per row |
| `.c1_table` | (2, 256, E) | little-endian F16 [E, 256, 2] | one codebook per expert, shared across its rows |

The companions are required inputs. The main row has no inline scale or
minimum. Pair i starts at byte `4 * (256 * e + i)` in the table tensor.
Its first two bytes hold step d and its next two hold additive offset m,
the value at code zero before applying r. The row multiplier starts at byte
`2 * (e * R + row)` in the scales tensor. See
[ggml-c1.h lines 5–19](../third_party/llama.cpp/ggml/src/ggml-c1.h#L5-L19)
and [lines 27–37](../third_party/llama.cpp/ggml/src/ggml-c1.h#L27-L37).

## Row decoding

Row `(e, row)` starts at byte `(e * R + row) * (K/2 + K/16)` of the main
tensor. For each group g from 0 through K/16 − 1, read unsigned index
`row_bytes[K/2 + g]` and promote its (d, m) pair and the row's r to float32.
For j from 0 through 7, read `b = row_bytes[8*g + j]`. The two unsigned
codes in b are consecutive, low nibble first.

```text
w[e, row, 16*g + 2*j    ] = r * (d * (b & 15) + m)
w[e, row, 16*g + 2*j + 1] = r * (d * (b >> 4) + m)
```

The CPU reference is
[ggml-c1.c lines 13–32](../third_party/llama.cpp/ggml/src/ggml-c1.c#L13-L32).
There is no ordinary C1 vec_dot in this fork. The CPU backend also guards
against gathering a quantized type without a conversion callback in
[ggml-cpu.cpp lines 546–550](../third_party/llama.cpp/ggml/src/ggml-cpu/ggml-cpu.cpp#L546-L550).

## Checks and conversion

Run `python3 tools/qwen4_c1_dequant.py` for synthetic round-trips at both
widths. Each synthetic group gets its own pair, so the error bound covers
half a step and F16 endpoint rounding. This test does not estimate the
publisher's codebook fitting error. Supply the GGUF path as the first argument
to time the full layer-0 gate decode, or add `--tensor blk.0.ffn_down_exps.weight`
to select another stack. The check for expert 0 builds all 16 levels per
table entry and independently unpacks each code into bits. Every output must
equal the selected level times that row's multiplier. This checks consistency
with the supplied companions. It cannot recover the original unquantized weights.

The packer requantizes each expert independently via
[`quantize_q4_1`](q4nx_pack.py#L53-L62) and `tile_q4_1`. This lossy step
fits a BF16 scale and offset per 32 columns. The I8 container payload is
packed Q4_1 in [E, tiles per expert, 5120] order. Only the gate, up and down
stacks are emitted. Neither companion becomes a Q4NX weight.
