// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Copyright (c) 2026 bong-water-water-bong
// q4nx_dequant.h — Q4NX (FastFlowLM model.q4nx) INT4 weight dequantizer.
//
// Layout (established empirically; see npu-infer/tools/q4nx_dequant.py and
// npu-infer/tests/verify_q4nx_format.py for the verification):
//
//   Tensor = grid of 32x256 tiles, 5120 bytes each:
//     [0..511]     256 BF16 scales,      index i = g*32 + r   (GROUP-MAJOR)
//     [512..1023]  256 BF16 zero_points, same indexing
//     [1024..5119] 4096 B packed INT4 codes
//
//   The packed region is 16 regions of 256 B, region index = h*8 + g, where
//   h = row/16 (row half) and g = col/32 (column group).  For column j = col%32
//   and rr = row%16:
//       byte   = region*256 + 8*j + rr/2
//       nibble = LOW if rr is even, HIGH if rr is odd
//   and
//       value[row][col] = code * scale[g][row] + zero_point[g][row]
//
//   A tile of that size comes in two kinds. The one above is the asymmetric kind (FastFlowLM lists such packs as
//   "Q4_1"): codes 0..15 and a zero-point that is the group's offset. The symmetric kind (listed as "Q4_0"; the
//   LFM2 packs) has the SAME byte layout with every zero-point stored as 0, a scale that carries a sign, and the
//   code as a two's-complement nibble:
//       value[row][col] = (code >= 8 ? code - 16 : code) * scale[g][row]
//   Nothing in the container names the kind (no metadata, no config key; the name is in FastFlowLM's model list,
//   which is not part of a pack), so it is read from the weights, with three rules:
//     - a tile is SYMMETRIC on its own evidence only when all 256 zero-points are zero AND some scale is below
//       zero. The sign is what an asymmetric tile with no offset does not have: a zero offset with positive scales
//       is a legitimate asymmetric tile (weights 0..15 * scale; tests/npu_moe_container_test.cpp writes one), and it
//       reads as it always did. A symmetric scale is max/-8 of its group, so it is negative whenever the group's
//       largest weight is positive: about half of them, and never none of 256 in a real tile.
//     - a TENSOR is one kind. The tensor-level readers look at all of its tiles first: any symmetric tile makes
//       the tensor symmetric, and its undecided tiles (all zero-points zero, no negative scale: padding, mostly)
//       follow it; a tensor with both a symmetric and an asymmetric tile is refused, by name, on stderr.
//       The fused int8 packer (q4nx_pack_q4_1_tiles_to_int8) takes the kind the same way, over the whole tensor.
//     - the one-row reader (q4nx_dequant_tile_row) takes it from the tiles of the row's own tile-row: it runs once
//       per token on an embedding it exists to avoid paging in, so it does not scan the table.
//     - q4nx_dequant_tile() on one tile, with no tensor around it, uses that tile's own evidence.
//   Measured 2026-11-11 on every 5120-byte tile of the fifteen packs on the box: 1,889,236 tiles in the other
//   packs, none with an all-zero zero-point block and none with a negative scale; 285,696 tiles in the two LFM2
//   packs, every one with both. Read as asymmetric, an LFM2 projection correlates -0.39 with the same tensor of
//   the upstream GGUF; read as above, 0.99.
//   The same tie test that settled the asymmetric layout settles this reading: LFM2.5-1.2B's lm_head is the
//   quantised copy of its own bf16 token_embd, and over the first 2048 rows |dequant - embedding| / |scale| has
//   mean 0.243 and maximum 1.000 (0.48 % of elements above 0.5, all of them the clip of +8 steps to +7). The
//   other two candidate readings, (code - 8) * scale and unsigned code * scale, are 8 and 7 steps off on average.
//
// NOTE: this is NOT the layout asserted by the older tests/verify_i4_dequant.py
// and tests/verify_q4nx_format.py (per-row 20-byte [scale][zp][16B nibbles]
// groups with signed nibbles).  That layout drives the reconstruction to NaN
// and contradicts the byte structure; the tie test vs the BF16 embed_tokens
// (corr 0.997, max |d|/step 0.554) settles it in favour of the layout here.
#ifndef NPU_INFER_Q4NX_DEQUANT_H
#define NPU_INFER_Q4NX_DEQUANT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4NX_TILE_ROWS 32
#define Q4NX_TILE_COLS 256
#define Q4NX_GROUP_SIZE 32
#define Q4NX_GROUPS_PER_ROW (Q4NX_TILE_COLS / Q4NX_GROUP_SIZE)   /* 8 */
#define Q4NX_TILE_BYTES 5120

/* ── The newer chunk formats (OFLM 1.0.x / Qwen3.5-4B) ─────────────────────
 * The unpacked Qwen3.5-4B container does NOT use the 5120-byte q4_1 tile
 * above.  Its projections are OFLM's `q4k_block_t` (Q4_K) and its embedding /
 * ssm_alpha/beta projections are Q8 chunks.  `flm_dtype_t == 8` is special-
 * cased to exactly 4736 B in the FastFlowLM runtime (libqwen3_5_omni_npu.so
 * @ 0x52ae0; the Qwen3.6 MoE lib likewise), and dtype 1 is the 8704-B Q8
 * chunk; see npu-infer/docs/qwen35-4b-weight-format.md for the derivation and
 * the cross-validation against the checkpoint's own `.bf16` twin. */
#define Q4NX_CHUNK_Q4K 4736
#define Q4NX_CHUNK_Q8  8704
/* The symmetric 4-bit chunk with no zero-point block (FastFlowLM lists the pack as "Q4_0"; Hy-MT2-1.8B-NPU2):
 *   scales [256] bf16 @[0,512)     index g*32 + r (group-major, as in the 5120-byte tile)
 *   codes  [256][16]  @[512,4608)  byte c*16 + r/2, even row = low nibble (column-major, as in the Q4K chunk)
 *   value[r][c] = (code >= 8 ? code - 16 : code) * scale[g][r]
 * Settled by the tie test on that pack (2026-11-11): its lm_head is the quantised copy of its own bf16
 * embed_tokens, and over the first 1024 rows |dequant - embedding| / |scale| has mean 0.244 and maximum 1.000 with
 * this reading; the eleven other combinations of scale order, code order and code sign are 3 to 8 steps off.
 * The size names the kind (no tile of another kind is 4608 bytes), so nothing is inferred from the data. */
#define Q4NX_CHUNK_Q4S 4608
void q4nx_dequant_tile_q4s(const uint8_t* chunk, float* out, int ld);

/* The quarter tile (FastFlowLM's Gemma3-270M-NPU2, whose K = 640 is not on the 256-column grid): 16 rows x 128 columns
 * in 1280 bytes, the 5120-byte tile's reading with one half and four groups:
 *   scales      [64] bf16 @[0,128)     index g*16 + r
 *   zero-points [64] bf16 @[128,256)   index g*16 + r
 *   codes            @[256,1280)       byte c*8 + r/2, even row = low nibble
 *   value[r][c] = code * scale + zero   (the symmetric kind: zero-points 0, signed scale, two's-complement code)
 * A tensor of these declares its shape as [chunks, 1280], where the tiled kind declares [tiles, 5120]; both cost 0.625
 * bytes a weight, so the byte count cannot tell them apart and the declared row width is what names the kind. The grid
 * is (rows/16) x (K/128), row-major. Settled 2026-11-12 on that pack: v_proj against the Q5_0 attn_v of an
 * independent GGUF of the same model, corr 0.9962 (the next reading 0.84, the 5120-tile reading 0.09); and lm_head
 * against the pack's own bf16 embedding (which it stores x sqrt(H)), corr 0.9963, |dequant - embedding| / |scale|
 * mean 0.235, max 0.567. */
#define Q4NX_CHUNK_Q4H 1280
#define Q4NX_Q4H_ROWS 16
#define Q4NX_Q4H_COLS 128
void q4nx_dequant_chunk_q4h(const uint8_t* chunk, float* out, int ld, int symmetric);
/* A [rows, k] tensor of quarter tiles (k = the container's own K, a multiple of 128) read into `out` as [rows, cols]
 * with cols >= k; columns k..cols-1 are written 0 (the forward's K pad). Returns 0, or -1 when the sizes disagree or
 * the tensor mixes the symmetric and asymmetric kinds. */
int q4nx_dequant_tensor_q4h(const uint8_t* data, size_t nbytes, int rows, int k, int cols, float* out);

/* The 16 x 256 "wide" chunks of FastFlowLM's Gemma4-12B-IT-NPU2 (engine#1786), declared [rows/16, K/256, bytes]:
 *   bytes 0..255   128 bf16 scales, slot g*16 + r (g the 32-column group, r the row), symmetric (no zero-point)
 *   Q4W (2304 B)   then 2048 B of 4-bit codes at byte c*8 + r/2, even row in the low nibble, two's complement
 *   Q8W (4352 B)   then 4096 B of int8 codes at byte c*16 + r
 * w[r][c] = code * scale[c/32][r].  The Q4W reading matches google's own QAT Q4_0 GGUF of the model at corr 0.9986
 * (seven tensors over layers 0, 5 and 47); the Q8W head matches the pack's bf16 embedding at 1.00000.  A Q4W
 * tensor's byte count equals a 4608-byte Q4S grid's, which is why the declared shape, not the size, picks it. */
#define Q4NX_CHUNK_Q4W 2304
#define Q4NX_CHUNK_Q8W 4352
#define Q4NX_WIDE_ROWS 16
#define Q4NX_WIDE_COLS 256
void q4nx_dequant_chunk_wide(const uint8_t* chunk, int bits, float* out, int ld);

/* FastFlowLM's GPT-OSS-20B-NPU2 (engine#1786) stores its I8 tensors as [RB, CB, S, 2560] and its experts as U8
 * [E, 69, CB, S, 2560]. One 2560-byte chunk is 32 rows x 128 columns, and tensor row rb*S*32 + s*32 + r.
 *   D2560 (I8)  bytes 0..255 bf16 scales and 256..511 bf16 zero-points, both at slot g*32 + r (g the 32-column group);
 *               then 4-bit codes 0..15 in two 16-row halves h = r/16, at byte 512 + h*1024 + c*8 + (r%16)/2, even row in
 *               the low nibble; w = code * scale + zero.
 *   MX2560 (U8) MXFP4: bytes 0..127 E8M0 exponents at g*32 + r (scale 2^(e-127)); E2M1 codes in the same order from
 *               byte 512; bytes 128..511 are not part of the weight.
 * Settled against ggml-org/gpt-oss-20b-GGUF: D2560 q/k/o/v and lm_head corr 0.995-0.997 against its Q8_0 (4-bit
 * against 8-bit), MX2560 experts 1.0000 against its MXFP4 (a lossless repack). */
#define Q4NX_CHUNK_D2560 2560
#define Q4NX_D2560_ROWS 32
#define Q4NX_D2560_COLS 128
void q4nx_dequant_chunk_d2560(const uint8_t* chunk, float* out, int ld);
void q4nx_dequant_chunk_mx2560(const uint8_t* chunk, float* out, int ld);
/* [rb, cb, s] chunks (declared [RB, CB, S, 2560]) into rows x cols (rows <= RB*S*32, the first `rows` kept; cols >= the
 * container's CB*128 or equal to it after clipping to `k` real columns: columns past k are written 0). */
int q4nx_dequant_tensor_d2560(const uint8_t* data, size_t nbytes, int RB, int CB, int S, int rows, int k, int cols,
                              float* out);
/* Whole tensor: ntr x ntc chunks, row-major, into a rows x cols buffer (cols >= k; the pad columns are zeroed). */
int q4nx_dequant_tensor_wide(const uint8_t* data, size_t nbytes, int chunk_bytes, int rows, int k, int cols, float* out);

/* Q4_K chunk: 32 rows x 256 K, 4736 B.
 *   scales[8][32] uint8 @[0,256)    index g*32 + r
 *   mins  [8][32] uint8 @[256,512)  index g*32 + r
 *   qs    [256][16]     @[512,4608) byte k*16 + r/2, even row = low nibble
 *   S[32] bf16 @[4608,4672)   M[32] bf16 @[4672,4736)  (M already negated)
 *   value(r,k) = S[r]*scales[g][r]*nib + M[r]*mins[g][r] */
void q4nx_dequant_tile_q4k(const uint8_t* chunk, float* out, int ld);
/* The chunk's own byte layout, as read by tools/q4nx_tile_writer.py and npu/model.c:
 *   [0,256)    u8 scales, index g*32 + r (group-major: g = col/32, r = row)
 *   [256,512)  u8 mins,   same index
 *   [512,4608) u8 packed codes, byte k*16 + r/2, even row = low nibble (column-major: k = col)
 *   [4608,4672) 32 bf16 S, index r (per row)
 *   [4672,4736) 32 bf16 M, index r
 *   value[r][k] = S[r] * scale[g][r] * nibble + M[r] * min[g][r]
 * (the tile is 4,736 bytes = 4736; see Q4NX_CHUNK_Q4K above.) */

/* Q8 chunk: 32 rows x 256 K, 8704 B.
 *   d[256] bf16 @[0,512)   index g*32 + r
 *   q[8192] i8  @[512,8704) byte k*32 + r
 *   value(r,k) = d[g*32+r] * q[k*32+r] */
void q4nx_dequant_tile_q8(const uint8_t* chunk, float* out, int ld);
/* The same 8704-byte Q8 chunk as FastFlowLM's 0.9.x packs write it (the Qwen3.5 packs on the hub, flm_version 0.9.45):
 * the scales are as above, but the 8192 codes are two 16-row halves, each column-major -- byte h*4096 + c*16 + r%16
 * for row r = 16h + r%16 -- where the 1.0.x writer stores one 32-row column-major block (byte c*32 + r). The size is
 * the same, so the order is read from the codes (q4nx_q8_split16). Settled on Qwen3.5-0.8B-NPU2 against the BF16 GGUF
 * of the same checkpoint: blk.0.ssm_alpha/ssm_beta corr 0.99998, blk.0.ssm_out 0.9993 (the 32-row reading: 0.01). */
void q4nx_dequant_tile_q8_split16(const uint8_t* chunk, float* out, int ld);
/* Which order a run of 8704-byte Q8 chunks is in: 1 for split16, 0 for the 32-row block. A symmetric Q8 group is
 * scaled by its own absmax, so in the right order every (row, 32-column group) with a nonzero code holds a code of
 * magnitude 127; the wrong order mixes rows and most groups miss it (0.50 to 0.77 measured). split16 is chosen only
 * when it alone holds every group at 127; anything else keeps the 32-row reading this decoder always used. */
int q4nx_q8_split16(const uint8_t* data, size_t ntiles, size_t stride);

/* Dequantize a whole [rows, cols] tensor whose tiles are `chunk_bytes` each
 * (5120 = q4_1, 4736 = Q4_K, 8704 = Q8).  Picks the matching tile decoder and
 * lays the row-tile-major grid out into out[rows*cols].  Returns 0, or -1 on a
 * geometry/size mismatch. */
int q4nx_dequant_tensor_chunked(const uint8_t* data, size_t nbytes, int rows,
                                int cols, int chunk_bytes, float* out);
/* ONE row of the same chunked (tiled) tensor, decoded without decoding the table: row `r` lives as row `r % 32` inside
 * each of `cols / 256` tiles, so this reads those tiles and nothing else. A loader that reads a row per token needs no
 * table-sized buffer, which is the difference between 0.74 GiB of packed container and its 4.74 GiB f32 expansion
 * (engine#1784). Returns 0 and writes `cols` floats, or -1 for the same conditions q4nx_dequant_tensor_chunked()
 * refuses, plus an out-of-range row. The values are the ones that function would place at that row, bit for bit. */
int q4nx_dequant_tile_row(const uint8_t* data, size_t nbytes, int rows, int cols, int chunk_bytes, int r,
                          float* out /* cols */);
/* The chunk kind q4nx_dequant_tile_row() would accept for a [rows, cols] table of `nbytes`, or 0 when it would refuse
 * every row: rows a multiple of 32, cols a multiple of 256, and nbytes exactly (rows/32)*(cols/256) tiles of one of the
 * three kinds. A loader that picks the per-row path asks this first (engine#1842): choosing it on `nbytes % tiles == 0`
 * alone let a table the reader refuses load fine and then serve every embedding read as 0.0f. */
int q4nx_tile_row_kind(size_t nbytes, int rows, int cols);

/* The (rows, cols) tile grid a container actually stores, when it is LARGER than the model's.
 *
 * data_size pins it exactly -- it is (rows_p/32)*(cols_p/256)*chunk_bytes for one of the three chunk
 * kinds -- so the grid is recoverable without knowing the kind first (engine#1097: the FastFlowLM
 * repack pads intermediate_size to its 512-column grid, IM 8960 -> 9216, so a ZR1 MLP weight holds
 * 1728 tiles where the model's dims imply 1680).
 *
 * Returns 1 and the grid when exactly one candidate fits, 0 otherwise. A container that needs no
 * padding is 0 (the caller keeps the plain decoder), and so is anything unsuitable: no chunk kind
 * dividing data_size, a grid smaller than the model's, more than Q4NX_PACKED_MAX_EXCESS extra tiles,
 * or **two different grids with the same least excess**. That last one is not a guess worth making:
 * (ntr, ntc+1) and (ntr+1, ntc) with equal excess are a transposed decode waiting to happen, so an
 * ambiguous tile count is refused rather than resolved by loop order. */
#define Q4NX_PACKED_MAX_EXCESS 64
int q4nx_packed_grid(size_t nbytes, int rows, int cols, int* cb_out, int* rp_out, int* cp_out);

/* Dequantize a [rows, cols] tensor out of a container whose tile grid is LARGER: (rows_packed,
 * cols_packed).  A converter may pad a weight to a wider grid than the model's dimensions
 * (engine#1097: the FastFlowLM repack pads intermediate_size to 512 columns, 8960 -> 9216, so the
 * weight holds 1728 tiles where the model's dims imply 1680).  The container's grid is the read
 * geometry; only the model's [rows, cols] are written, so the caller's buffers, its row stride and
 * the kernel's B layout are unchanged.  rows_packed/cols_packed must be on the 32x256 tile grid and
 * must dominate rows/cols; equal values make this exactly q4nx_dequant_tensor_chunked().
 * Returns 0, or -1 on a geometry/size mismatch. */
int q4nx_dequant_tensor_packed(const uint8_t* data, size_t nbytes, int rows, int cols,
                               int rows_packed, int cols_packed, int chunk_bytes, float* out);

/* What one 5120-byte tile says about its kind (see the layout notes above). */
#define Q4NX_TILE_ASYMMETRIC 0   /* a zero-point is present */
#define Q4NX_TILE_SYMMETRIC  1   /* every zero-point is +-0 and some scale is below zero */
#define Q4NX_TILE_UNDECIDED  2   /* every zero-point is +-0, no scale below zero: asymmetric unless its tensor says otherwise */
int q4nx_tile_kind(const uint8_t* tile);

/* The kind of `ntiles` 5120-byte tiles of ONE tensor, `stride` bytes apart: Q4NX_TILE_SYMMETRIC when any tile is
 * symmetric and none asymmetric, Q4NX_TILE_ASYMMETRIC when none is symmetric, -1 when both occur. */
int q4nx_tiles_kind(const uint8_t* data, size_t ntiles, size_t stride);

/* Dequantize one 5120-byte tile into out[32][ld] (row-major, strided by ld), on the tile's own evidence. */
void q4nx_dequant_tile(const uint8_t* tile, float* out, int ld);
/* The same with the kind given by the caller, which knows the tensor the tile belongs to (symmetric != 0). */
void q4nx_dequant_tile_as(const uint8_t* tile, float* out, int ld, int symmetric);

/* Dequantize a whole INT4 tensor of logical shape [rows, cols] whose packed
 * bytes are a row-major grid of 32x256 tiles, or a PLAIN bf16 tensor of that
 * shape.  out must hold rows*cols floats (row-major).  `nbytes` must be exactly
 * rows*cols*2 (plain bf16) or exactly the tile grid's size; anything else is a
 * format this decoder does not know and is refused.  Returns 0 on success, -1
 * otherwise. */
int q4nx_dequant_tensor(const uint8_t* data, size_t nbytes, int rows, int cols,
                        float* out);

/* Bytes a [rows, cols] tensor occupies in the packed grid. */
size_t q4nx_tensor_bytes(int rows, int cols);

/* PLAIN bf16, row-major, no tile header (`tools/safetensors_to_q4nx.py pack --dtype
 * bf16` writes these): out[r*cols + c] = bf16(data)[r*cols + c].  q4nx_dequant_tensor()
 * takes this path when the buffer is exactly rows*cols*2 bytes, so a bf16 container is
 * no longer decoded as 5120-byte q4_1 tiles (engine#875).  Returns 0, or -1 on a
 * geometry argument that cannot describe a tensor. */
int q4nx_dequant_plain_bf16(const uint8_t* data, int rows, int cols, float* out);

/* PLAIN int8 with a per-32-column F32 scale (Gemma4 stores `embed_tokens` and
 * `per_layer_token_embd` this way instead of the packed tile grid):
 *
 *   out[r*cols + c] = (float)data[r*cols + c] * scale[r*(cols/32) + c/32]
 *
 * `scale` may be NULL, in which case the raw int8 codes are cast to float.
 * Returns 0 on success, -1 on a geometry mismatch. */
int q4nx_dequant_plain_i8(const uint8_t* data, const float* scale, int rows,
                          int cols, float* out);

/* One element of the same table `q4nx_dequant_plain_i8()` decodes, without decoding the table: what a loader needs
 * to read a row per token out of a read-only mapping instead of expanding the whole table into RAM (engine#1784).
 * `row`/`col` out of range give 0.0f. `scale` may be NULL, which is the unscaled int8 table. The arithmetic is the
 * one in the loop above -- `(float)q * scale[row * groups + col / group]` -- so a row read this way is bit-identical
 * to the same element of the fully decoded table, which is what the test pins. */
float q4nx_plain_i8_at(const uint8_t* data, const float* scale, int rows, int cols, int row, int col);

#ifdef __cplusplus
}
#endif
#endif /* NPU_INFER_Q4NX_DEQUANT_H */
