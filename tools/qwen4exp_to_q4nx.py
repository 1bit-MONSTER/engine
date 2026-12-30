#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""qwen4exp_to_q4nx.py -- GGUF (qwen4exp) -> Q4NX model dir for the qwen4 NPU forward (plan, §12).

C1_G16 routed expert stacks are decoded with their F16 companions and requantised
to Q4_1 one expert at a time. Dense Q5_1/Q4_K/Q5_K/Q6_K/Q8_0/IQ4_NL inputs use the gguf package.
For the UD split, pass shard 00001. Its sibling contains the native PLE table.
The output covers the text trunk only (MTP is omitted). Rotated and PTQ1 inputs
must be converted first.

Writes, matching the forward's own readers (npu/forward/src/q4nx_forward.cpp):

  q4_1 tiles [tiles, 5120]   every 2-D projection, the embedding and lm_head.  Q4_0/Q4_1
                             convert exactly: codes kept, scale/zero to bf16.
  Q8 tiles   [rt, kt, 8704]  ssm_alpha/beta, row-padded 48 -> 64 because the forward's
                             deq_pad dequantises at the padded height (40 tiles x 8704 B).
  F32        [n]             ssm_a, ssm_dt.bias (the forward memcpy's these raw).
  BF16       [n]             every RMSNorm, ssm_norm, and ssm_conv1d transposed to [CK][CD].

The v-head reorder is the H2 container's, measured against the FLM reference container
(ssm_a cos 1.000000 interleaved vs 0.456755 identity): 48 v-heads are stored rep-major
(`i = rep*16 + kh`) and the forward wants HF grouping (`j = kh*3 + rep`; it repeats q/k per
v-head as `src = h / rep`), so HF head j takes stored head `perm[j] = (j%3)*16 + j//3`.
Applied to the 48-head axis of the GDN families (head-blocks of 128 for qkv v-rows,
gate_proj rows, conv1d v-channels, ssm_out columns; whole rows for ssm_alpha/beta; scalars
for ssm_a/ssm_dt) and, on full-attention layers, to the per-head `[q|gate]` interleave of
attn_q (`(h, p, d) -> (p, h, d)`, p = 2, d = head_dim).

usage: qwen4exp_to_q4nx.py pack   <model.gguf> <out dir> [--tokenizer <dir>] [--no-reorder]
       qwen4exp_to_q4nx.py verify <model.gguf> <out dir>
"""
import argparse
import json
import mmap
import os
import shutil
import struct
import sys

import numpy as np

if __package__:
    from .q4nx_pack import quantize_q4_1
    from .qwen4_c1_dequant import C1_WIDTH, c1_inputs, dequant_c1
else:
    from q4nx_pack import quantize_q4_1
    from qwen4_c1_dequant import C1_WIDTH, c1_inputs, dequant_c1

ROWS, COLS, GROUP = 32, 256, 32
F32, F16, Q4_0, Q4_1, BF16, PTQ1 = 0, 1, 2, 3, 30, 143
BLK = {F32: (4, 1), F16: (2, 1), Q4_0: (18, 32), Q4_1: (20, 32), BF16: (2, 1), PTQ1: (28, 128)}
# dense quants whose elements can be dequantized: (bytes per 32 elems, 32).  BF16 = 30 (2 bytes/elem)
DENSE_QUANTS = {7: (24, 32), 8: (34, 32), 12: (144, 256), 13: (176, 256),
                14: (210, 256), 20: (18, 32), 30: (64, 32)}
BLK.update(DENSE_QUANTS)
BLK.update({tt: (k // 2 + k // 16, k) for tt, k in C1_WIDTH.items()})
NKH, NVH = 16, 48                  # k-groups, v-heads (qwen35 27B: group_count 16, inner 6144 / 128)


# --- GGUF reader --------------------------------------------------------------------------
class Gguf:
    """Tensor table, an mmap, and per-type readers for the types this model uses."""

    _SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: 0, 9: 0, 10: 8, 11: 8, 12: 8}
    _FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}

    def __init__(self, path):
        self.path = os.fspath(path)
        self.ple_shard = None
        with open(path, "rb") as self.f:
            magic, _ = struct.unpack("<II", self.f.read(8))
            if magic != 0x46554747:
                raise SystemExit(f"{path}: not a GGUF")
            n_t, n_kv = struct.unpack("<QQ", self.f.read(16))
            self.kv = {}
            for _ in range(n_kv):
                k = self._str()
                (t,) = struct.unpack("<I", self.f.read(4))
                self.kv[k] = self._val(t)
            self.tensors = {}
            for _ in range(n_t):
                name = self._str()
                (nd,) = struct.unpack("<I", self.f.read(4))
                dims = struct.unpack("<%dQ" % nd, self.f.read(8 * nd))
                (tt,) = struct.unpack("<I", self.f.read(4))
                (off,) = struct.unpack("<Q", self.f.read(8))
                self.tensors[name] = (dims, tt, off)
            pos = self.f.tell()
            self.base = pos + (-pos) % int(self.kv.get("general.alignment", 32))
            self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)

    def _str(self):
        (n,) = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode("utf-8", "replace")

    def _val(self, t):
        if t == 8:
            return self._str()
        if t == 9:
            at, n = struct.unpack("<IQ", self.f.read(12))
            return [self._val(at) for _ in range(n)]
        return struct.unpack("<" + self._FMT[t], self.f.read(self._SZ[t]))[0]

    def attach_ple(self):
        """Only the known two-part UD layout is supported. Shard 2 holds just the PLE table."""
        suffix = "-00001-of-00002.gguf"
        if (not self.path.endswith(suffix) or self.kv.get("split.no") != 0
                or self.kv.get("split.count") != 2):
            raise SystemExit("expected first shard of a two-part Qwen4 GGUF")
        path = self.path[:-len(suffix)] + "-00002-of-00002.gguf"
        if not os.path.isfile(path):
            raise SystemExit(f"missing PLE shard: {path}")
        shard = Gguf(path)
        name = "per_layer_token_embd.weight"
        count = len(self.tensors) + 1
        if (shard.kv.get("split.no") != 1 or shard.kv.get("split.count") != 2
                or any(g.kv.get("split.tensors.count") != count for g in (self, shard))
                or set(shard.tensors) != {name} or name in self.tensors):
            raise SystemExit(f"{path}: incompatible PLE shard")
        dims, tt, off = shard.tensors[name]
        if len(dims) != 2 or dims[0] != 128 or tt not in (8, 20):
            raise SystemExit(f"{path}: expected Q8_0/IQ4_NL PLE rows of width 128")
        offsets = self.kv.get("qwen4exp.ple.head_offsets", [])
        sizes = self.kv.get("qwen4exp.ple.head_vocab_sizes", [])
        if not sizes or len(offsets) != len(sizes) or max(o + n for o, n in zip(offsets, sizes)) > dims[1]:
            raise SystemExit(f"{path}: PLE table does not cover head offsets")
        if shard.base + off + dims[1] * 4 * BLK[tt][0] > len(shard.mm):
            raise SystemExit(f"{path}: truncated PLE data")
        self.ple_shard = shard
        self.tensors.update(shard.tensors)

    def split_projections(self):
        # Undo conversion/qwen4exp.py's _SHARED_INPUT_MERGES. Rows are contiguous.
        def a(key):
            return int(self.kv["qwen4exp." + key])

        for name in list(self.tensors):
            if not name.startswith("blk."):
                continue
            prefix, _, part = name.rpartition(".")
            base, _, stem = prefix.rpartition(".")
            if part != "weight":
                continue
            if stem in ("hc_attn_down_inject", "hc_ffn_down_inject"):
                first, second = stem.removesuffix("_inject"), stem.removesuffix("down_inject") + "inject"
                rows = a("hyper_connection.low_rank")
                extra = a("hyper_connection.count")
            elif stem == "attn_qkv_gate":
                first, second = "attn_qkv", "attn_gate"
                extra = a("ssm.inner_size")
                rows = 2 * a("ssm.group_count") * a("ssm.state_size") + extra
            elif stem == "ssm_beta_alpha":
                first, second = "ssm_beta", "ssm_alpha"
                rows = extra = a("ssm.inner_size") // a("ssm.state_size")
            else:
                continue
            (k, n), tt, off = self.tensors.pop(name)
            size, width = BLK[tt]
            if k % width or not 0 < rows < n or rows + extra != n:
                raise SystemExit(f"{name}: invalid fused projection shape")
            for key, start, length in ((first, 0, rows), (second, rows, n - rows)):
                dst = f"{base}.{key}.weight"
                if dst in self.tensors:
                    raise SystemExit(f"duplicate projection {dst}")
                self.tensors[dst] = ((k, length), tt, off + start * (k // width) * size)

    def raw(self, name):
        if self.ple_shard is not None and name in self.ple_shard.tensors:
            return self.ple_shard.raw(name)
        dims, tt, off = self.tensors[name]
        sz, per = BLK[tt]
        n = int(np.prod(dims))
        return np.frombuffer(self.mm, np.uint8, count=(n // per) * sz, offset=self.base + off), dims, tt

    def f32(self, name):
        a, _, tt = self.raw(name)
        if tt in DENSE_QUANTS:
            from gguf import GGMLQuantizationType
            from gguf.quants import dequantize
            return dequantize(a.reshape(-1, BLK[tt][0]), GGMLQuantizationType(tt)).reshape(-1)
        if tt == F16:
            return a.view("<f2").astype(np.float32)
        if tt == F32:
            return np.frombuffer(a.tobytes(), "<f4")
        if tt == BF16:
            return from_bf16(np.frombuffer(a.tobytes(), "<u2"))
        raise SystemExit(f"{name}: type {tt}, expected f32/bf16")

    def q4(self, name):
        """-> codes [N, K] u8, scale [N, K/32] f32, zero [N, K/32] f32, exact for Q4_0/Q4_1."""
        a, dims, tt = self.raw(name)
        if tt in DENSE_QUANTS:
            return quantize_q4_1(self.f32(name).reshape(dims[::-1]))
        if tt not in (Q4_0, Q4_1):
            raise SystemExit(f"{name}: ggml type {tt}, expected Q4_0 (2) or Q4_1 (3)"
                             + ("; 143 is PTQ1_0: rewrite it as Q4_0 (tools/ternary_to_q4_0.py) and un-rotate it "
                                "first" if tt == PTQ1 else ""))
        K, N = int(dims[0]), int(dims[1])
        b = a.reshape(N, K // 32, 18 if tt == Q4_0 else 20)
        f16 = lambda x: np.frombuffer(x.tobytes(), "<f2").reshape(N, K // 32).astype(np.float32)  # noqa: E731
        d = f16(b[:, :, 0:2])
        if tt == Q4_0:
            m, q = -8.0 * d, b[:, :, 2:18]
        else:
            m, q = f16(b[:, :, 2:4]), b[:, :, 4:20]
        return np.ascontiguousarray(np.concatenate([q & 0xF, q >> 4], axis=-1).reshape(N, K)), d, m

    def i64(self, name):
        a, dims, tt = self.raw(name)
        if tt != 26:   # ggml I64
            raise SystemExit(f"{name}: type {tt}, expected i64 (26)")
        return np.frombuffer(a.tobytes(), "<i8")


# --- reorders ---------------------------------------------------------------------------------
def head_perm():
    """HF v-head j <- stored head (j % rep) * NKH + j // rep (rep = NVH // NKH).
    The GGUF stores V heads tiled/rep-major (stored index i = rep * NKH + kh = v*NKH + k); the
    forward wants HF grouping and repeats q/k per v-head as src = h / rep, so HF head j takes
    the stored head k*rep + v with k = j // rep, v = j % rep.  (qwen35_to_q4nx.py measured the
    same rule against the FLM reference: 48 heads, rep 3 -> (j%3)*16 + j//3; here rep = 2.)"""
    rep = NVH // NKH
    j = np.arange(NVH)
    return (j % rep) * NKH + j // rep


def perm_block(off, n, hd):
    """Row gather for n head-blocks of hd rows starting at row `off` (identity elsewhere)."""
    idx = np.concatenate([off + b * hd + np.arange(hd) for b in head_perm()[:n]])
    return np.concatenate([np.arange(off), idx]) if off else idx


def perm_rows(n, hd, off):
    """Compatibility wrapper: n head-blocks of hd starting at row off, everything else identity."""
    base = perm_block(off, n, hd)
    if off == 0:
        return base
    return base


def perm_cols(n, hd, off):
    """Column gather for n head-blocks of hd columns starting at column `off`."""
    return np.concatenate([off + b * hd + np.arange(hd) for b in head_perm()[:n]])


def deinterleave_qgate(n, hd):
    """Stored [head][q|gate][hd] -> [all q][all gate]."""
    nh = n // (2 * hd)
    out = np.empty(n, np.int64)
    for h in range(nh):
        for p in range(2):
            dst = p * nh * hd + h * hd
            out[dst:dst + hd] = h * 2 * hd + p * hd + np.arange(hd)
    return out


def row_gather(codes, scale, zero, idx):
    if idx is None:
        return codes, scale, zero
    return codes[idx], scale[idx], zero[idx]


def col_gather(codes, scale, zero, hd, off):
    """Reorder the 48 head-blocks of `hd` columns starting at column `off` (rows kept)."""
    ci = np.concatenate([off + b * hd + np.arange(hd) for b in head_perm()])
    gi = np.concatenate([(off + b * hd) // GROUP + np.arange(hd // GROUP) for b in head_perm()])
    return codes[:, ci], scale[:, gi], zero[:, gi]


# --- tiles ------------------------------------------------------------------------------------
def bf16_bits(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def from_bf16(b):
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32)


def tile_q4_1(codes, scale, zero):
    N, K = codes.shape
    RT, KT = N // ROWS, K // COLS

    def plane(v):
        return bf16_bits(v).reshape(RT, ROWS, KT, 8).transpose(0, 2, 3, 1).reshape(RT * KT, 256)

    c = codes.astype(np.uint8).reshape(RT, 2, 8, 2, KT, 8, 32)
    packed = (c[:, :, :, 0] | (c[:, :, :, 1] << 4)).transpose(0, 3, 1, 4, 5, 2).reshape(RT * KT, 4096)
    return np.concatenate([plane(scale).view(np.uint8), plane(zero).view(np.uint8), packed], axis=1)


def untile_q4_1(raw, N, K):
    """[tiles, 5120] -> f32 [N, K] (npu/q4nx.h: w = code*scale + zero)."""
    RT, KT = N // ROWS, K // COLS
    t = np.asarray(raw).reshape(RT, KT, 5120)
    sc = from_bf16(t[..., :512].copy().view("<u2")).reshape(RT, KT, 8, 32)
    zr = from_bf16(t[..., 512:1024].copy().view("<u2")).reshape(RT, KT, 8, 32)
    p = t[..., 1024:].reshape(RT, KT, 2, 8, 32, 8)
    c = np.stack([p & 0xF, p >> 4], axis=-1).transpose(0, 2, 5, 6, 1, 3, 4).reshape(RT, 32, KT, 8, 32)
    return (c * sc.transpose(0, 3, 1, 2)[..., None] + zr.transpose(0, 3, 1, 2)[..., None]).reshape(N, K)


def streamed_tiles(gb, name, ple=False):
    """Return header shape and a bounded iterator, preserving expert-major tile order."""
    from gguf import GGMLQuantizationType as T
    from gguf.quants import dequantize, quantize

    raw, dims, tt = gb.raw(name)
    k, n = dims[:2]
    size, width = BLK[tt]
    if len(dims) not in (2, 3) or k % width or (not ple and (k % COLS or n % ROWS)):
        raise SystemExit(f"{name}: incompatible tile dimensions {dims}")
    experts = dims[2] if len(dims) == 3 else 1
    shape = [n * k // 32 * 34] if ple else [n // ROWS * (k // COLS), 5120]
    if len(dims) == 3:
        shape.insert(0, experts)
    packed = raw.reshape(experts * n, k // width * size)
    batch = max(ROWS, (1024 * 1024 // k // ROWS) * ROWS)

    def chunks():
        for i in range(0, len(packed), batch):
            block = packed[i:i + batch]
            if ple and tt == 8:
                yield block
                continue
            w = dequantize(block, T(tt)).reshape(-1, k)
            yield quantize(w, T.Q8_0) if ple else tile_q4_1(*quantize_q4_1(w))

    return shape, chunks()


def c1_tiles(gb, name):
    """Stack Q4_1 tiles in expert order, with one independent grid per expert."""
    raw, rows, table = c1_inputs(gb, name)
    k, n, experts = gb.tensors[name][0]
    if n % ROWS:
        raise ValueError(f"{name}: {n} rows cannot fill {ROWS}-row tiles")
    out = np.empty((experts, (n // ROWS) * (k // COLS), 5120), np.uint8)
    for e in range(experts):
        w = dequant_c1(raw[e], rows[e:e+1], table[e:e+1])[0]
        out[e] = tile_q4_1(*quantize_q4_1(w))
    return out


def tile_q8(w):
    """f32 [N, K] (multiples of 32) -> [N/32, K/256, 8704]; d[g*32+r] @0, int8 codes @512 at k*32+r."""
    N, K = w.shape
    RT, KT = N // ROWS, K // COLS
    out = np.empty((RT, KT, 8704), np.uint8)
    for rt in range(RT):
        for kt in range(KT):
            g = w[rt * ROWS:(rt + 1) * ROWS, kt * COLS:(kt + 1) * COLS].reshape(ROWS, 8, 32)
            d = from_bf16(bf16_bits(np.abs(g).max(-1) / 127.0))
            d = np.where(d > 0, d, 1.0)
            q = np.clip(np.rint(g / d[..., None]), -127, 127).astype(np.int8)
            out[rt, kt, 0:512] = np.ascontiguousarray(bf16_bits(d).T).view(np.uint8).reshape(-1)
            out[rt, kt, 512:] = np.ascontiguousarray(q.reshape(ROWS, COLS).T).view(np.uint8).reshape(-1)
    return out


# --- names ------------------------------------------------------------------------------------
# qwen4exp (docs/qwen4exp-architecture.md §9, the GGUF -> HF names).  The forward's q4nx reader
# wants the model.layers.N.<hf>.weight spelling (what the real qwen4 container's tensors will be
# called); the container *shape* a given tensor is written with is the forward's (tiles for 2-D
# weights, bf16 for norms, f32 for scalars).
GRE = {"hc_attn_norm": "attn_hyper_connection.hc_norm", "hc_ffn_norm": "mlp_hyper_connection.hc_norm",
       "hc_attn_up": "attn_hyper_connection.input_mix_weight_up",
       "hc_ffn_up": "mlp_hyper_connection.input_mix_weight_up",
       "hc_attn_down": "attn_hyper_connection.input_mix_weight_down",
       "hc_ffn_down": "mlp_hyper_connection.input_mix_weight_down",
       "hc_attn_inject": "attn_hyper_connection.block_inject_weight",
       "hc_ffn_inject": "mlp_hyper_connection.block_inject_weight"}
# GDN (linear-attention) layers: the qwen3_5 vocabulary the forward's load_gdn_layer reads
# (linear_attn.*, self_attn.gate_proj) -- the same names qwen3_5 containers carry.
GDN = {"attn_qkv": "linear_attn.qkv_proj", "attn_gate": "self_attn.gate_proj",
       "ssm_out": "linear_attn.ssm_out_proj", "ssm_alpha": "linear_attn.ssm_alpha_proj",
       "ssm_beta": "linear_attn.ssm_beta_proj", "ssm_conv1d": "linear_attn.ssm_conv1d",
       "ssm_norm": "linear_attn.ssm_norm", "ssm_a": "linear_attn.ssm_a",
       "ssm_dt": "linear_attn.ssm_dt"}
# Full-attention layers: QSA's originals plus the indexer tensors (not yet read by the forward).
FULL = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm",
        "attn_k_norm": "self_attn.k_norm",
        "indexer.q_proj": "self_attn.indexer.index_q_proj",
        "indexer.k_proj": "self_attn.indexer.index_k_proj",
        "indexer.q_norm": "self_attn.indexer.q_layernorm",
        "indexer.k_norm": "self_attn.indexer.k_layernorm"}
COMMON = {"attn_norm": "input_layernorm", "post_attention_norm": "post_attention_layernorm",
          "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
# MoE FFN (the routed experts are 3-D stacks, the shared expert is dense): names the forward's
# moe path reads (qwen3moe/qwen35moe spelling).
MOE = {"ffn_gate_inp": "mlp.gate", "ffn_gate_inp_shexp": "mlp.shared_expert_gate",
       "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
       "ffn_up_shexp": "mlp.shared_expert.up_proj",
       "ffn_down_shexp": "mlp.shared_expert.down_proj",
       "ffn_gate_exps": "mlp.experts.gate_up_proj", "ffn_up_exps": "mlp.experts.gate_up_proj",
       "ffn_down_exps": "mlp.experts.down_proj"}
# PLE injection tensors (layer 2 only; the big n-gram table is a sidecar / per_layer_token_embd).
PLE = {"ple_key": "ple.key_proj", "ple_value": "ple.value_proj",
       "ple_norm_key": "ple.norm_key", "ple_norm_query": "ple.norm_query",
       "ple_norm_conv": "ple.norm_conv", "ple_conv1d": "ple.conv1d"}
# The extra MTP block at index n_layer (blk.40.*): refused here, named in the plan as not ported.
MTP_PREFIX = "nextn."
SUFFIX = {"ssm_a": "", "ssm_dt": ".bias", "ffn_gate_inp_shexp": ""}
KIND = {"ssm_a": "f32", "ssm_dt": "f32", "ssm_conv1d": "conv1d", "ssm_alpha": "q8", "ssm_beta": "q8",
        "ssm_norm": "bf16", "attn_norm": "bf16", "post_attention_norm": "bf16",
        "attn_q_norm": "bf16", "attn_k_norm": "bf16", "hc_attn_norm": "bf16", "hc_ffn_norm": "bf16",
        "indexer.q_norm": "bf16", "indexer.k_norm": "bf16",
        "ple_norm_key": "bf16", "ple_norm_query": "bf16", "ple_norm_conv": "bf16",
        "ple_conv1d": "bf16", "ple_key": "tiles", "ple_value": "tiles",
        # HC mixers are read by hc_decode_f32 (F32/BF16 only); the up/down matrices are small
        # (256 x 5120), so bf16 instead of Q4_1 tiles.
        "hc_attn_inject": "bf16", "hc_ffn_inject": "bf16",
        "hc_attn_up": "bf16", "hc_ffn_up": "bf16",
        "hc_attn_down": "bf16", "hc_ffn_down": "bf16",
        "ffn_gate_inp": "bf16"}


def plan(nl, fai):
    """Every qwen4exp GGUF tensor -> its Q4NX name, or skipped with a reason (see skip())."""
    out = []
    for l in range(nl):
        full = (l % fai) == (fai - 1)
        fam = dict(COMMON)
        fam.update(FULL if full else GDN)
        # (MoE names are appended once per layer below; not doubled from the fam dict)
        for g, hf in fam.items():
            src = f"blk.{l}.{g}" + SUFFIX.get(g, ".weight")
            if src not in GB.tensors:
                continue
            dst = f"model.layers.{l}.{hf}" + SUFFIX.get(g, "")
            if g not in ("ssm_a", "ssm_dt", "ffn_gate_inp_shexp"):
                dst += ".weight"
            out.append((src, dst, KIND.get(g, "tiles"), full, g))
        for g, hf in GRE.items():
            src = f"blk.{l}.{g}.weight"
            if src in GB.tensors:
                out.append((src, f"model.layers.{l}.{hf}.weight", KIND.get(g, "tiles"), full, g))
        if l in PLE_LAYERS:
            for g, hf in PLE.items():
                # GGUF name is `blk.L.ple_key.weight` (no dot in the source key)
                src = f"blk.{l}.{g}.weight" if f"blk.{l}.{g}.weight" in GB.tensors else                       f"blk.{l}.{g.replace('.', '_')}.weight"
                if src in GB.tensors:
                    out.append((src, f"model.layers.{l}.{hf}.weight",
                                KIND.get(g, "tiles"), full, g))

    def vocab_kind(src):
        return "stream" if GB.tensors[src][1] in DENSE_QUANTS else "tiles"

    out.append(("token_embd.weight", "model.embed_tokens.weight", vocab_kind("token_embd.weight"), True, "emb"))
    # The engine-converter names select ordinary [N,K] expert grids in the forward.
    for l in range(nl):
        for part in ("gate", "up", "down"):
            g = f"ffn_{part}_exps"
            src = f"blk.{l}.{g}.weight"
            if src in GB.tensors:
                kind = "c1" if GB.tensors[src][1] in C1_WIDTH else "stream"
                out.append((src, f"model.layers.{l}.mlp.experts.{part}_proj.weight", kind, True, g))
        for g, hf in (("ffn_gate_inp", "mlp.gate"), ("ffn_gate_inp_shexp", "mlp.shared_expert_gate")):
            src = f"blk.{l}.{g}.weight"
            if src in GB.tensors and src not in [o[0] for o in out]:
                out.append((src, f"model.layers.{l}.{hf}.weight", KIND.get(g, "bf16"), True, g))
        for g, hf in (("ffn_gate_shexp", "mlp.shared_expert.gate_proj"),
                      ("ffn_up_shexp", "mlp.shared_expert.up_proj"),
                      ("ffn_down_shexp", "mlp.shared_expert.down_proj")):
            src = f"blk.{l}.{g}.weight"
            if src in GB.tensors:
                out.append((src, f"model.layers.{l}.{hf}.weight", "tiles", True, g))
    for g, hf in (("output_hc_norm", "hyper_connection_mixer.hc_norm"),
                  ("output_hc_down", "hyper_connection_mixer.input_mix_weight_down"),
                  ("output_hc_up", "hyper_connection_mixer.input_mix_weight_up")):
        if g + ".weight" in GB.tensors:
            out.append((g + ".weight", f"{hf}.weight", "bf16", True, g))
    if "output_norm.weight" in GB.tensors:
        out.append(("output_norm.weight", "model.norm.weight", "bf16", True, "norm"))
    if "output.weight" in GB.tensors:
        out.append(("output.weight", "lm_head.weight", vocab_kind("output.weight"), True, "head"))
    # the PLE n-gram table (shared) and its int64 constants, when the GGUF carries them native
    for nm, hf in (("per_layer_token_embd.weight", "model.per_layer_token_embd.weight"),
                   ("per_layer_token_embd", "model.per_layer_token_embd.weight")):
        if nm in GB.tensors:
            out.append((nm, hf, "ple_table", True, "ple_table"))
            break
    return [t for t in out if t[0] in GB.tensors]


def skip_report():
    """What this tool will not pack yet, by source name (a reader of the plan, not a silent drop)."""
    skip = {}
    planned = {s[0] for s in plan(NL, FAI)}
    for name in GB.tensors:
        if name in planned:
            continue
        if ".nextn." in name or name.startswith("blk." + str(NL) + "."):
            skip.setdefault("MTP (blk.%d.nextn.*)" % NL, []).append(name)
        elif "indexer" in name:
            skip.setdefault("QSA indexer (unmapped name)", []).append(name)
        elif "ple" in name:
            skip.setdefault("PLE (unmapped name)", []).append(name)
        elif ".hc_" in name and not name.startswith("output_hc_"):
            skip.setdefault("HC (unmapped name)", []).append(name)
    return skip


def reorder_idx(g, full, N, hd_g, hd_a):
    """The row gather for this tensor, or None.  hd_g = the GDN head dim, hd_a = attention's."""
    if not REORDER:
        return None
    if g in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
        return None                                      # 3-D [expert][row][K]
    if g == "attn_qkv" and not full:                     # [q(2*kd) | v(vd)]: v-head rows permuted
        q_rows = 2 * NKH * hd_g
        v = perm_block(q_rows, NVH, hd_g)
        return v if N >= q_rows + NVH * hd_g else None
    if g == "attn_q" and full:                           # [head][q|gate][hd_a] -> [q|gate]
        return deinterleave_qgate(N, hd_a) if N % (2 * hd_a) == 0 else None
    if g == "attn_gate":                                 # z, the GDN sigmoid gate (value heads)
        return perm_block(0, NVH, hd_g) if N == NVH * hd_g else None
    return None


def config(nl, fai):
    a = lambda k, d=None: GB.kv.get(f"qwen4exp.{k}", d)  # noqa: E731
    s = lambda k, d=0: int(GB.kv.get(f"qwen4exp.ssm.{k}", d))  # noqa: E731
    nvh = s("inner_size") // s("state_size")
    c = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "hidden_size": a("embedding_length"),
        "intermediate_size": a("feed_forward_length", a("expert_feed_forward_length")),
        "moe_intermediate_size": a("expert_feed_forward_length"),
        "num_experts": a("expert_count"),
        "n_expert": a("expert_count"),
        "num_experts_per_tok": a("expert_used_count"),
        "top_k": a("expert_used_count"),
        "num_hidden_layers": nl,
        "num_attention_heads": a("attention.head_count"),
        "num_key_value_heads": a("attention.head_count_kv"),
        "head_dim": a("attention.key_length"),
        "max_position_embeddings": a("context_length"),
        "rms_norm_eps": float(a("attention.layer_norm_rms_epsilon")),
        "rope_theta": float(a("rope.freq_base")),
        "vocab_size": int(GB.tensors["token_embd.weight"][0][1]),   # ggml dims are [hidden, vocab]
        "bos_token_id": GB.kv.get("tokenizer.ggml.bos_token_id"),
        "eos_token_id": GB.kv.get("tokenizer.ggml.eos_token_id"),
        "tie_word_embeddings": "output.weight" not in GB.tensors,
        "torch_dtype": "bfloat16",
        "hidden_act": "silu",
        "linear_num_key_heads": s("group_count"),
        "linear_key_head_dim": s("state_size"),
        "linear_value_head_dim": s("state_size"),
        "linear_num_value_heads": nvh,
        "linear_conv_kernel_dim": s("conv_kernel", 4),
        "attn_output_gate": 1,
        "hc_count": int(GB.kv.get("qwen4exp.hyper_connection.count", 0) or 0),
        "hc_lowrank": int(GB.kv.get("qwen4exp.hyper_connection.low_rank", 0) or 0),
        "indexer_budget": int(GB.kv.get("qwen4exp.attention.indexer.top_k", 0) or 0),
        # compress_ratios is per-layer (0 on linear, one kpool on full-attention layers); the
        # forward models a single value for every QSA layer (llama.cpp's indexer_kpool rule).
        "indexer_compress_ratio": int(next((int(x) for x in (GB.kv.get("qwen4exp.attention.compress_ratios") or [])
                                            if int(x)), 0)),
        "indexer_head_dim": int(GB.kv.get("qwen4exp.attention.indexer.key_length", 0) or 0),
        "indexer_n_heads": int(GB.kv.get("qwen4exp.attention.indexer.head_count", 0) or 0),
        "indexer_kv_heads": 1,
        "ngram_size": int(GB.kv.get("qwen4exp.ple.ngram_size", 0) or 0),
        "ngram_vocab_size_base": int(GB.kv.get("qwen4exp.ple.ngram_vocab_size_base", 10000000) or 10000000),
        "heads_per_ngram": int(GB.kv.get("qwen4exp.ple.heads_per_ngram", 0) or 0),
        "ple_conv_kernel_size": int(GB.kv.get("qwen4exp.ple.conv_kernel", 0) or 0),
        "ple_embed_dim": int(a("embedding_length")),
        "ple_eos_token_id": int(GB.kv.get("qwen4exp.ple.eos_token_id", 0) or 0),
        "ple_layer_multipliers": [int(x) for x in (GB.kv.get("qwen4exp.ple.layer_multipliers") or [])],
        "ple_head_offsets": [int(x) for x in (GB.kv.get("qwen4exp.ple.head_offsets") or [])],
        "ple_head_vocab_sizes": [int(x) for x in (GB.kv.get("qwen4exp.ple.head_vocab_sizes") or [])],
        "ple_image_token_id": int(GB.kv.get("qwen4exp.ple.image_token_id", 0) or 0),
        "ple_layer_ids": list(PLE_LAYERS),
        "layer_types": ["full_attention" if (i % fai) == (fai - 1) else "linear_attention"
                        for i in range(nl)],
        "partial_rotary_factor": 0.25,
        "q4nx_weight_layout": "rm",
        "q4nx_source": {"converter": "qwen4exp_to_q4nx.py", "gguf": os.path.basename(GB.path),
                        "v_head_reorder": "hf" if REORDER else "stored",
                        "partial": True, "skipped": sorted(SKIPPED)},
    }
    return {k: v for k, v in c.items() if v is not None}


def refuse_unsupported(gb):
    """The inputs this tool would turn into a wrong container, refused by name (engine#2013)."""
    arch = gb.kv.get("general.architecture")
    if arch != "qwen4exp":
        raise SystemExit(f"{gb.path}: general.architecture is {arch!r}; this tool packs qwen4exp only "
                         "(qwen3_5 is tools/qwen35_to_q4nx.py's, qwen3/qwen3moe/qwen2 are tools/gguf_to_q4nx.py's)")
    rotated = sorted(k for k in gb.kv if k.startswith("prism.hadamard"))
    if rotated:
        raise SystemExit(f"{gb.path}: carries {rotated[0]} ({len(rotated)} prism.hadamard key(s)), so its weights "
                         "are stored in a Hadamard-rotated basis; un-rotate the GGUF first")
    tern = [name for name, (_dims, tt, _off) in gb.tensors.items() if tt == PTQ1]
    if tern:
        raise SystemExit(f"{gb.path}: {len(tern)} tensor(s) are ggml type 143, PTQ1_0 (first: {tern[0]}); this tool "
                         "packs Q4_0/Q4_1 codes. Rewrite the file as Q4_0 and un-rotate it first")
    odd = {}
    for name, (_dims, tt, _off) in gb.tensors.items():
        if tt not in BLK:
            odd.setdefault(tt, name)
    if odd:
        raise SystemExit(f"{gb.path}: " + "; ".join(f"ggml tensor type {tt} (first: {n})" for tt, n in sorted(odd.items()))
                         + " is not one this tool reads")


def prepare(args):
    global GB, REORDER, NL, FAI, NKH, NVH, PLE_LAYERS, SKIPPED
    GB, REORDER = Gguf(args.gguf), getattr(args, "reorder", True)
    refuse_unsupported(GB)
    if GB.kv.get("split.count", 1) > 1:
        GB.attach_ple()
    GB.split_projections()
    blocks = int(GB.kv["qwen4exp.block_count"])
    NL = blocks - int(GB.kv.get("qwen4exp.nextn_predict_layers", 0))
    if not 0 < NL <= blocks:
        raise SystemExit(f"{GB.path}: invalid trunk layer count {NL}")
    FAI = int(GB.kv.get("qwen4exp.full_attention_interval", 4))
    hd_g = int(GB.kv["qwen4exp.ssm.state_size"])
    hd_a = int(GB.kv["qwen4exp.attention.key_length"])
    s = lambda k, d=0: int(GB.kv.get(f"qwen4exp.ssm.{k}", d))  # noqa: E731
    NKH, NVH = s("group_count"), s("inner_size") // s("state_size")
    PLE_LAYERS = set()
    pl = GB.kv.get("qwen4exp.ple.layers")
    if pl:
        PLE_LAYERS = set(int(x) for x in (pl if isinstance(pl, (list, tuple)) else [pl]))
    SKIPPED = set(skip_report())
    return hd_g, hd_a


def pack(args):
    hd_g, hd_a = prepare(args)

    for msg in sorted(SKIPPED):
        print(f"  SKIP: {msg}")

    os.makedirs(args.out, exist_ok=True)
    table, off, done = {}, 0, 0
    out_path = os.path.join(args.out, "model.q4nx")
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as body:
        body.write(b"\0" * 16)          # 8-byte header length + at least 8 bytes of header, patched at the end

        def emit(name, data, dtype, shape):
            nonlocal off
            # write each tensor as it is produced: a 20 GB pack must not need 20 GB of RAM
            arr = np.asarray(data)
            pad = (-off) % 64
            if pad:
                body.write(b"\0" * pad)
                off += pad
            table[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + arr.nbytes]}
            body.write(arr.tobytes())
            off += arr.nbytes

        for src, dst, kind, full, g in plan(NL, FAI):
            dims = GB.tensors[src][0]
            N = int(dims[1]) if len(dims) > 1 else 1
            K = int(dims[0])
            if kind in ("stream", "ple_table"):
                shape, chunks = streamed_tiles(GB, src, kind == "ple_table")
                pad = (-off) % 64
                body.write(b"\0" * pad)
                off += pad
                start = off
                for chunk in chunks:
                    off += body.write(chunk.tobytes())
                if off - start != int(np.prod(shape)):
                    raise ValueError(f"{src}: incomplete stream")
                table[dst] = {"dtype": "I8", "shape": shape, "data_offsets": [start, off]}
            elif kind == "c1":
                d = c1_tiles(GB, src)
                emit(dst, d, "I8", d.shape)
            elif kind == "tiles":
                codes, scale, zero = GB.q4(src)
                idx = reorder_idx(g, full, N, hd_g, hd_a)
                if idx is not None:
                    codes, scale, zero = row_gather(codes, scale, zero, idx)
                elif g == "ssm_out" and REORDER:
                    # ssm_out is [H][value_dim]: the value-head blocks are COLUMNS here, and the
                    # forward reads its input in HF head order (src = h / rep), so the columns are
                    # gathered with head_perm the way qwen35_to_q4nx.py does.
                    codes, scale, zero = col_gather(codes, scale, zero, hd_g, 0)
                d = tile_q4_1(codes, scale, zero)
                emit(dst, d, "I8", d.shape)
            elif kind == "q8":
                w = GB.f32(src).reshape(N, K)
                pad = np.zeros(((N + ROWS - 1) // ROWS * ROWS, K), np.float32)
                pad[:N] = w[head_perm()] if REORDER else w
                d = tile_q8(pad)
                emit(dst, d, "I8", d.shape)
            elif kind == "conv1d":
                ck, cd = int(dims[0]), int(dims[1])
                m = GB.f32(src).reshape(cd, ck).T.copy()
                if REORDER:
                    m = m[:, np.concatenate([np.arange(2 * NKH * hd_g),
                                             perm_cols(NVH, hd_g, 2 * NKH * hd_g)])]
                emit(dst, bf16_bits(m.reshape(-1)), "BF16", [m.size])
            elif kind == "f32":
                v = GB.f32(src)
                emit(dst, (v[head_perm()] if REORDER else v).astype("<f4"), "F32", [v.size])
            elif kind == "i64":
                v = GB.i64(src)
                emit(dst, np.asarray(v, dtype="<i8"), "I64", [int(v.size)])
            else:
                v = GB.f32(src)
                emit(dst, bf16_bits(v), "BF16", [v.size])
            done += 1
            if done % 100 == 0:
                print(f"  {done} tensors, {off / 1e9:.2f} GB", flush=True)

        table["__metadata__"] = {"format": "q4nx", "source": os.path.basename(GB.path),
                                 "converter": "qwen4exp_to_q4nx.py",
                                 "partial": True, "skipped": sorted(SKIPPED)}
    header = json.dumps(table, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % 64)
    # The body starts at file offset 16 in the temp file; the final header may be longer than 8
    # bytes.  Precompute the real header size from a first pass is not possible (names/sizes are
    # known up-front, though): pad the header with trailing spaces so 8 + len(header) == 16, or,
    # when the header is bigger, extend the file by the growth and slide the body up.
    # Simplest exact form: write header at offset 0 and make total prefix == 8 + len(header)
    # by placing the body at the aligned offset and recording offsets relative to the body start.
    shift = len(header) - 8
    assert shift >= 0, shift
    with open(tmp_path, "r+b") as f:
        # Move the body first: it starts at 16 in the temp file and must end up at 8+len(header).
        # Writing the header before the move would overwrite the body's first `shift` bytes.
        f.seek(0, 2)
        size = f.tell()
        # slide the body [16, size) to [8 + len(header), ...) one chunk at a time, from the end
        chunk = 64 * 1024 * 1024
        pos = size
        while pos > 16:
            take = min(chunk, pos - 16)
            src = pos - take
            f.seek(src)
            data = f.read(take)
            f.seek(src + shift)
            f.write(data)
            pos = src
        f.seek(0)
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, out_path)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config(NL, FAI), f, indent=2)
        f.write("\n")
    tok = args.tokenizer or os.path.dirname(os.path.abspath(args.gguf))
    copied = []
    for n in ("tokenizer.json", "tokenizer_config.json"):
        if os.path.exists(os.path.join(tok, n)):
            shutil.copyfile(os.path.join(tok, n), os.path.join(args.out, n))
            copied.append(n)
    if "tokenizer.json" not in copied:
        print(f"WARNING: no tokenizer.json in {tok}; 1bit forward-serve will refuse {args.out}")
    print(f"wrote {args.out}/model.q4nx ({8 + len(header) + off} bytes, {len(table) - 1} tensors, "
          f"{len(SKIPPED)} skipped blocks)")


def verify(args):
    """Every tile tensor untiles back to code*scale+zero exactly, at the shape the plan asks for."""
    hd_g, hd_a = prepare(args)
    with open(os.path.join(args.out, "model.q4nx"), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
    mm = np.memmap(os.path.join(args.out, "model.q4nx"), np.uint8, mode="r")
    bad = 0
    for src, dst, kind, full, g in plan(NL, FAI):
        lo, hi = hdr[dst]["data_offsets"]
        raw = np.asarray(mm[base + lo:base + hi])
        dims = GB.tensors[src][0]
        N = int(dims[1]) if len(dims) > 1 else 1
        K = int(dims[0])
        if kind in ("stream", "ple_table"):
            shape, chunks = streamed_tiles(GB, src, kind == "ple_table")
            ok = hdr[dst]["shape"] == shape and hdr[dst]["dtype"] == "I8"
            pos = 0
            for chunk in chunks:
                if not np.array_equal(raw[pos:pos + chunk.nbytes], chunk.ravel()):
                    ok = False
                    break
                pos += chunk.nbytes
            ok, note = ok and pos == raw.size, f"streamed exact {shape}"
        elif kind == "c1":
            expected = c1_tiles(GB, src)
            ok = hdr[dst]["shape"] == list(expected.shape) and np.array_equal(raw, expected.ravel())
            note = f"C1 requantised tiles {expected.shape}"
        elif kind == "tiles":
            # reference: the GGUF's own dequant, reordered the same way, with bf16-rounded scale/zero
            codes, scale, zero = GB.q4(src)
            idx = reorder_idx(g, full, N, hd_g, hd_a)
            if idx is not None:
                codes, scale, zero = row_gather(codes, scale, zero, idx)
            elif g == "ssm_out":
                codes, scale, zero = col_gather(codes, scale, zero, hd_g, 0)
            ref = (codes.reshape(N, K // GROUP, GROUP) * from_bf16(bf16_bits(scale))[..., None]
                   + from_bf16(bf16_bits(zero))[..., None]).reshape(N, K)
            err = np.abs(untile_q4_1(raw, N, K) - ref)
            ok, note = err.max() == 0, f"exact, {hdr[dst]['shape']}"
        elif kind == "f32":
            got = np.frombuffer(raw.tobytes(), "<f4")
            ref = GB.f32(src)
            exp = ref[head_perm()] if REORDER else ref
            ok, note = np.array_equal(got, exp), "f32 exact"
        elif kind == "conv1d":
            ck, cd = int(dims[0]), int(dims[1])
            got = from_bf16(raw.view("<u2")).reshape(ck, cd)
            m = GB.f32(src).reshape(cd, ck).T.copy()             # [cd][ck] -> [ck][cd]
            exp = m[:, np.concatenate([np.arange(2 * NKH * hd_g),
                                       perm_cols(NVH, hd_g, 2 * NKH * hd_g)])] if REORDER else m
            exact = np.array_equal(got, from_bf16(bf16_bits(exp)))
            # the v-band permutation's DIRECTION, checked independently of the packer's gather:
            # Both sides are summed from bf16-rounded values, in f64: a head's sum can cancel to near zero, and
            # a relative tolerance between a rounded and an unrounded sum then fails a correct container.
            gb = got[:, 2 * NKH * hd_g:].astype(np.float64).reshape(ck, NVH, hd_g).sum(-1)
            rb = from_bf16(bf16_bits(m))[:, 2 * NKH * hd_g:].astype(np.float64).reshape(ck, NVH, hd_g).sum(-1)
            hf = np.array_equal(gb, rb[:, head_perm()])
            ok = exact and hf
            where = "hf" if hf else "stored" if np.array_equal(gb, rb) else "neither"
            note = f"bf16 {'exact' if exact else 'MISMATCH'}, v-band direction {where}"
        elif kind == "bf16":
            got, ref = from_bf16(raw.view("<u2")), GB.f32(src)
            rel = np.max(np.abs(got - ref) / (np.abs(ref) + 1e-30))
            ok, note = rel <= 2 ** -8 + 1e-6, f"bf16 max rel {rel:.3g}"
        else:
            ok, note = got_q8(raw, src, N, K), "Q8 (checked separately)"
        bad += not ok
        if not ok or ".layers.0." in dst or ".layers.3." in dst or ".layers." not in dst:
            print(f"{'ok ' if ok else 'BAD'} {dst:52s} {note}")
    print(f"{bad} bad tensors")
    return 1 if bad else 0


def got_q8(raw, src, N, K):
    """Q8 tiles back to f32, compared against the padded, reordered BF16 source."""
    w = GB.f32(src).reshape(N, K)
    if REORDER:
        w = w[head_perm()]
    pad = np.zeros(((N + ROWS - 1) // ROWS * ROWS, K), np.float32)
    pad[:N] = w
    got = np.empty_like(pad)
    rt, ktn = pad.shape[0] // ROWS, pad.shape[1] // COLS
    t = raw.reshape(rt, ktn, 8704)
    for r in range(rt):
        for k in range(ktn):
            d = from_bf16(t[r, k, :512].copy().view("<u2")).reshape(8, ROWS)
            q = t[r, k, 512:].copy().view(np.int8).reshape(COLS, ROWS).T
            got[r * ROWS:(r + 1) * ROWS, k * COLS:(k + 1) * COLS] = \
                (q.reshape(ROWS, 8, 32) * d.T[..., None]).reshape(ROWS, COLS)
    rel = np.abs(got[:N] - w).max() / (np.abs(w).max() + 1e-30)
    print(f"     Q8 {src}: max abs err {np.abs(got[:N] - w).max():.3g} (rel to max {rel:.2e})")
    return rel < 0.01


def selftest(_args=None):
    """The tile round-trips, the head permutation and the q|gate de-interleave, on small data."""
    rng = np.random.default_rng(0)
    N, K = 64, 512
    codes = rng.integers(0, 16, (N, K), dtype=np.uint8)
    scale = rng.random((N, K // GROUP)).astype(np.float32)
    zero = (rng.random((N, K // GROUP)) - 0.5).astype(np.float32)
    ref = (codes.reshape(N, K // GROUP, GROUP) * from_bf16(bf16_bits(scale))[..., None]
           + from_bf16(bf16_bits(zero))[..., None]).reshape(N, K)
    got = untile_q4_1(tile_q4_1(codes, scale, zero), N, K)
    assert np.array_equal(got, ref), "q4_1 tile round-trip"
    p = head_perm()
    assert sorted(p.tolist()) == list(range(NVH)), "head_perm is not a bijection"
    rep_ = NVH // NKH
    assert all(p[j] == (j % rep_) * NKH + j // rep_ for j in range(NVH)), "head_perm formula"
    idx = perm_rows(NVH, 128, off=4096)
    assert idx[:4096].tolist() == list(range(4096)) and len(idx) == 4096 + NVH * 128
    assert sorted(idx[4096:].tolist()) == list(range(4096, 4096 + NVH * 128)), "perm_rows tail"
    q = deinterleave_qgate(2 * 24 * 256, 256)
    assert sorted(q.tolist()) == list(range(12288)), "deinterleave is not a bijection"
    for h in (0, 7):                                     # head h, part p, dim d  ->  p, h, d
        for part in (0, 1):
            src = h * 512 + part * 256 + 3
            assert q[part * 6144 + h * 256 + 3] == src, "deinterleave mapping"
    w = rng.standard_normal((64, 512)).astype(np.float32)
    back = np.zeros_like(w)
    t = tile_q8(w)
    for r in range(2):
        for k in range(2):
            d = from_bf16(t[r, k, :512].copy().view("<u2")).reshape(8, ROWS)
            qq = t[r, k, 512:].copy().view(np.int8).reshape(COLS, ROWS).T
            back[r * 32:(r + 1) * 32, k * 256:(k + 1) * 256] = \
                (qq.reshape(ROWS, 8, 32) * d.T[..., None]).reshape(ROWS, COLS)
    rel = np.abs(back - w).max() / np.abs(w).max()
    assert rel < 0.01, f"q8 round-trip {rel}"
    print(f"selftest ok (q4_1 exact, q8 max rel {rel:.4f}, head_perm/deinterleave bijective)")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pack")
    a.add_argument("gguf")
    a.add_argument("out")
    a.add_argument("--tokenizer")
    a.add_argument("--no-reorder", dest="reorder", action="store_false",
                   help="keep the stored (rep-major) v-head order")
    b = sub.add_parser("verify")
    b.add_argument("gguf")
    b.add_argument("out")
    sub.add_parser("selftest")
    c = sub.add_parser("config", help="(re)write config.json from the GGUF metadata only")
    c.add_argument("gguf")
    c.add_argument("out")
    args = p.parse_args()
    return {"pack": pack, "verify": verify, "selftest": selftest, "config": config_only}[args.cmd](args)


def config_only(args):
    prepare(args)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(config(NL, FAI), f, indent=2)
        f.write("\n")
    print("wrote", os.path.join(args.out, "config.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
