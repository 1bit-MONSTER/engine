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
"""Single-sequence, teacher-forced Qwen4exp text reference. See qwen4_ref_dump_README.md."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np


class GGUF:
    """Little-endian GGUF v2/v3. Reverse ggml dimensions for C-order arrays."""

    def __init__(self, path):
        self.data = np.memmap(path, mode="r", dtype="u1")
        self.config = {}
        self.tensors = {}
        with open(path, "rb") as f:
            def read(fmt):
                return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

            def string():
                return f.read(read("Q")).decode()

            def value(kind, keep=True):
                if kind == 8:
                    if keep:
                        return string()
                    f.seek(read("Q"), 1)
                    return None
                if kind == 9:
                    subtype, n = read("I"), read("Q")
                    if keep:
                        return [value(subtype) for _ in range(n)]
                    for _ in range(n):
                        value(subtype, False)
                    return None
                return read("BbHhIif?xxQqd"[kind])  # 8 and 9 handled above

            if f.read(4) != b"GGUF" or read("I") not in (2, 3):
                raise ValueError("Expected little-endian GGUF v2 or v3")
            nt, nk = read("Q"), read("Q")
            alignment = 32
            for _ in range(nk):
                key, kind = string(), read("I")
                if key.startswith("qwen4exp."):
                    self.config[key.split(".", 1)[1]] = value(kind)
                elif key == "general.alignment":
                    alignment = value(kind)
                else:
                    value(kind, False)
            for _ in range(nt):
                name = string()
                shape = tuple(read("Q") for _ in range(read("I")))[::-1]
                self.tensors[name] = shape, read("I"), read("Q")
            self.base = (f.tell() + alignment - 1) // alignment * alignment

    def get(self, name, start=0, count=None):
        """Slice the outermost axis before expanding blocks (also selects experts)."""
        shape, kind, offset = self.tensors[name]
        count = shape[0] - start if count is None else count
        if start < 0 or count < 1 or start + count > shape[0]:
            raise IndexError(f"{name}: invalid slice {start}+{count}")
        stride = math.prod(shape[1:])
        layouts = {
            0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 3: (32, 20),
            7: (32, 24), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 45: (16, 9), 46: (16, 9),
        }
        if kind not in layouts:
            raise ValueError(f"{name}: unsupported GGML type {kind}")
        block, size = layouts[kind]
        if stride % block:
            raise ValueError(f"{name}: unaligned quantized slice")
        step = stride // block * size
        pos = self.base + offset + start * step
        raw = np.asarray(self.data[pos:pos + count * step])
        if kind in (45, 46):
            prefix = name.removesuffix(".weight")
            scales = self.get(prefix + ".c1_rows", start, count)
            table = self.get(prefix + ".c1_table", start, count)
            x = c1(raw.reshape(count, shape[1], -1), scales, table)
        else:
            x = decode(raw.reshape(-1, size), kind)
        return x.reshape(count, *shape[1:])


def c1(raw, scales, table):
    # ggml-c1.c: adjacent low/high nibbles, then one table index per group.
    groups = raw.shape[-1] // 9
    packed = raw[..., :8 * groups]
    indices = raw[..., 8 * groups:]
    dm = table[np.arange(len(table))[:, None, None], indices]
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(*indices.shape, 16)
    return scales[..., None, None] * (dm[..., :1] * codes + dm[..., 1:])


def decode(b, kind, global_scale=1.0):
    """Rows of raw block bytes, following ggml-quants.c."""
    if kind == 0:
        return b.view("<f4")
    if kind == 1:
        return b.view("<f2").astype(np.float32)
    if kind == 30:
        return (b.view("<u2").astype("<u4") << 16).view("<f4")
    if kind in (12, 13):  # Q4_K / Q5_K: eight 32-value groups share d and dmin
        dm = b[:, :4].view("<f2").astype(np.float32)
        a, m, tail = np.split(b[:, 4:16], 3, axis=1)
        sc = np.concatenate((a & 63, (tail & 15) | ((a >> 6) << 4)), axis=1)
        mn = np.concatenate((m & 63, (tail >> 4) | ((m >> 6) << 4)), axis=1)
        packed = b[:, -128:].reshape(-1, 4, 32)
        q = np.stack((packed & 15, packed >> 4), axis=2).reshape(-1, 8, 32)
        if kind == 13:
            for i in range(8):
                q[:, i] |= ((b[:, 16:48] >> i) & 1) << 4
        return (dm[:, :1] * sc)[..., None] * q - (dm[:, 1:] * mn)[..., None]
    if kind == 14:  # Q6_K, two 128-element halves per superblock
        low = b[:, :128].reshape(-1, 2, 64)
        high = b[:, 128:192].reshape(-1, 2, 32)
        q = np.concatenate((low & 15, low >> 4), axis=-1).reshape(-1, 2, 4, 32)
        for i in range(4):
            q[:, :, i] |= ((high >> (2 * i)) & 3) << 4
        d = b[:, 208:].view("<f2").astype(np.float32)
        scale = d * b[:, 192:208].view("i1")
        return scale[..., None] * (q.reshape(-1, 16, 16).view("i1") - 32)
    d = b[:, :2].view("<f2").astype(np.float32)
    if kind == 8:
        return (d * global_scale) * b[:, 2:].view("i1")
    packed = b[:, -16:]
    q = np.concatenate((packed & 15, packed >> 4), axis=1)
    if kind == 2:
        return d * (q.view("i1") - 8)
    if kind == 7:  # Q5_1
        q |= np.unpackbits(b[:, 4:8], axis=1, bitorder="little") << 4
    elif kind != 3:
        raise ValueError(f"Unsupported GGML type {kind}")
    return d * q + b[:, 2:4].view("<f2").astype(np.float32)


def sigmoid(x):
    with np.errstate(over="ignore"):
        return 1 / (1 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softmax(x):
    p = np.exp(x - x.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def rms(x, gamma, eps):
    ms = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float64).astype(np.float32)
    gain = gamma.ravel() if gamma.size == x.shape[-1] else gamma.reshape(x.shape)
    return x * (1 / np.sqrt(ms + eps)) * gain


def causal_conv(x, w, history, dilation=1):
    history.append(x)
    y = np.zeros_like(x)
    for i in range(w.shape[1]):
        lag = (w.shape[1] - 1 - i) * dilation
        if lag < len(history):
            y += w[:, i] * history[-1 - lag]
    return silu(y)


class Layer:
    def __init__(self, gguf, index):
        self.g = gguf
        self.cfg = gguf.config
        self.index = index
        self.prefix = f"blk.{index}." if index >= 0 else ""
        self.eps = self.cfg["attention.layer_norm_rms_epsilon"]
        self.cache = {}
        self.state = None
        self.conv, self.ple_conv = [], []
        self.keys, self.values, self.raw, self.pools = [], [], [], []

    def has(self, key):
        return self.prefix + key + ".weight" in self.g.tensors

    def w(self, key):
        if key not in self.cache:
            suffix = "" if key in ("ssm_a", "ssm_dt.bias") else ".weight"
            self.cache[key] = self.g.get(self.prefix + key + suffix)
        return self.cache[key]

    def mix(self, x, prefix):
        hc = len(x)
        xn = rms(x, self.w(prefix + "_norm"), self.eps)
        inject = None
        if self.has(prefix + "_down_inject"):
            both = (self.w(prefix + "_down_inject") @ xn.ravel()) / hc
            lo, inject = both[:-hc], both[-hc:]
        else:
            lo = (self.w(prefix + "_down") @ xn.ravel()) / hc
            if self.index >= 0:
                inject = (self.w(prefix + "_inject") @ xn.ravel()) / hc
        gate = self.w(prefix + "_up") @ silu(lo)
        return (xn * sigmoid(gate.reshape(x.shape))).mean(axis=0), inject

    def linear(self, x):
        d = self.cfg["ssm.state_size"]
        nk = self.cfg["ssm.group_count"]
        nv = self.cfg["ssm.time_step_rank"]
        if self.has("attn_qkv_gate"):
            qkv, z = np.split(self.w("attn_qkv_gate") @ x, [-nv * d])
        else:
            qkv, z = self.w("attn_qkv") @ x, self.w("attn_gate") @ x
        if self.has("ssm_beta_alpha"):
            beta, alpha = np.split(self.w("ssm_beta_alpha") @ x, 2)
        else:
            beta, alpha = self.w("ssm_beta") @ x, self.w("ssm_alpha") @ x
        decay = np.exp(self.w("ssm_a") * np.logaddexp(0, alpha + self.w("ssm_dt.bias")))
        y = causal_conv(qkv, self.w("ssm_conv1d"), self.conv)
        q, k, v = np.split(y.reshape(-1, d), [nk, 2 * nk])

        def unit(a):
            # Match build_gdn_l2_norm in llama.cpp and the engine's GDN step.
            # Clamping the norm to eps overweights small queries and keys.
            sq = np.sum(a * a, axis=1, keepdims=True, dtype=np.float64)
            norm = np.sqrt(sq + self.eps).astype(np.float32)
            return (a / norm)[np.arange(nv) % nk]

        q, k = unit(q), unit(k)
        if self.state is None:
            self.state = np.zeros((nv, d, d), np.float32)
        # ggml-cpu/ops.cpp stores M[head, value, key].
        self.state *= decay[:, None, None]
        delta = sigmoid(beta)[:, None] * (v - np.einsum("hvi,hi->hv", self.state, k))
        self.state += delta[:, :, None] * k[:, None, :]
        out = np.einsum("hvi,hi->hv", self.state, q) / math.sqrt(d)
        return self.w("ssm_out") @ (rms(out, self.w("ssm_norm"), self.eps).ravel() * sigmoid(z))

    def rope(self, x, pos):
        # Text positions agree across the temporal and spatial IMRoPE sections.
        n = self.cfg["rope.dimension_count"]
        theta = pos * self.cfg["rope.freq_base"] ** (-np.arange(0, n, 2, dtype=np.float32) / n)
        a, b = x[..., :n//2], x[..., n//2:n]
        c, s = np.cos(theta), np.sin(theta)
        return np.concatenate((a*c - b*s, a*s + b*c, x[..., n:]), axis=-1)

    def select(self, x, pos):
        ratios = self.cfg.get("attention.compress_ratios", 0)
        r = ratios[self.index] if isinstance(ratios, list) else ratios
        if not r:
            return slice(None)
        d = self.cfg["attention.indexer.key_length"]
        self.raw.append(self.w("indexer.k_proj") @ x)
        if len(self.raw) == r:
            pooled = rms(np.mean(self.raw, axis=0), self.w("indexer.k_norm"), self.eps)
            self.pools.append(self.rope(pooled, pos + 1 - r))
            self.raw.clear()
        budget = self.cfg["attention.indexer.top_k"] // r
        if not self.pools:
            return slice(None)
        q = (self.w("indexer.q_proj") @ x).reshape(-1, d)
        q = self.rope(rms(q, self.w("indexer.q_norm"), self.eps), pos)
        scores = np.maximum(np.asarray(self.pools) @ q.T, 0).sum(axis=1) / math.sqrt(d)
        if len(scores) <= budget:
            return slice(None)
        picked = np.sort(np.argsort(-scores, kind="stable")[:budget])
        cells = picked[:, None] * r + np.arange(r)
        return np.concatenate((cells.ravel(), np.arange(len(self.pools) * r, pos + 1)))

    def attention(self, x):
        pos = len(self.keys)
        keep = self.select(x, pos)
        d = self.cfg["attention.key_length"]
        q, gate = np.split((self.w("attn_q") @ x).reshape(-1, 2*d), 2, axis=1)
        k = (self.w("attn_k") @ x).reshape(-1, d)
        q = self.rope(rms(q, self.w("attn_q_norm"), self.eps), pos)
        self.keys.append(self.rope(rms(k, self.w("attn_k_norm"), self.eps), pos))
        self.values.append((self.w("attn_v") @ x).reshape(-1, d))
        groups = np.arange(len(q)) // (len(q) // len(k))
        keys = np.asarray(self.keys)[keep][:, groups]
        values = np.asarray(self.values)[keep][:, groups]
        scale = self.cfg.get("attention.scale") or 1 / math.sqrt(d)
        probs = softmax(np.einsum("hd,thd->ht", q, keys) * scale)
        out = np.einsum("ht,thd->hd", probs, values)
        return self.w("attn_output") @ (out * sigmoid(gate)).ravel()

    def ple(self, x, emb):
        key = rms((self.w("ple_key") @ emb).reshape(x.shape), self.w("ple_norm_key"), self.eps)
        query = rms(x, self.w("ple_norm_query"), self.eps)
        s = (key * query).sum(axis=1, keepdims=True) / math.sqrt(x.shape[1])
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        gated = gate * (self.w("ple_value") @ emb)
        norm = rms(gated, self.w("ple_norm_conv"), self.eps)
        conv = causal_conv(norm.ravel(), self.w("ple_conv1d"), self.ple_conv, self.cfg["ple.ngram_size"])
        return x + (gated + conv.reshape(x.shape))

    def ffn(self, x):
        if not self.has("ffn_gate_inp"):
            return self.w("ffn_down") @ (silu(self.w("ffn_gate") @ x) * (self.w("ffn_up") @ x))
        probs = softmax(self.w("ffn_gate_inp") @ x)
        ids = np.argsort(-probs, kind="stable")[:self.cfg["expert_used_count"]]
        weights = probs[ids] / probs[ids].sum()
        weights *= self.cfg.get("expert_weights_scale") or 1
        out = np.zeros_like(x)
        for i, weight in zip(ids.tolist(), weights):
            def project(part, a):
                return self.g.get(f"{self.prefix}ffn_{part}_exps.weight", i, 1)[0] @ a

            if self.has("ffn_gate_up_exps"):
                gate, up = np.split(project("gate_up", x), 2)
            else:
                gate, up = project("gate", x), project("up", x)
            out += weight * project("down", silu(gate) * up)
        if self.has("ffn_up_shexp"):
            hidden = silu(self.w("ffn_gate_shexp") @ x) * (self.w("ffn_up_shexp") @ x)
            out += sigmoid(self.w("ffn_gate_inp_shexp") @ x) * (self.w("ffn_down_shexp") @ hidden)
        return out

    def step(self, x, ple_emb):
        if ple_emb is not None:
            x = self.ple(x, ple_emb)
        flags = self.cfg.get("attention.recurrent_layers")
        recurrent = flags[self.index] if flags else (self.index + 1) % self.cfg.get("full_attention_interval", 4)
        attn = self.linear if recurrent else self.attention
        for prefix, block in (("hc_attn", attn), ("hc_ffn", self.ffn)):
            mixed, inject = self.mix(x, prefix)
            x = x + (2 * sigmoid(inject))[:, None] * block(mixed)
        return x


def ple_rows(cfg, tokens, pos):
    eos = cfg["ple.eos_token_id"]
    per = cfg["ple.heads_per_ngram"]
    mixed = 0
    cut = False
    for j in range(cfg["ple.ngram_size"]):
        if j and (pos < j or tokens[pos-j] == eos):
            cut = True
        token = eos if cut else tokens[pos-j]
        mixed ^= (token * cfg["ple.layer_multipliers"][j]) & ((1 << 64) - 1)
        if j:
            for h in range((j-1)*per, j*per):
                yield mixed % cfg["ple.head_vocab_sizes"][h] + cfg["ple.head_offsets"][h]


def default_ple_dir(gguf):
    local = gguf.parent / "ple"
    release = gguf.parent / "CIRU_RELEASE.json"
    cached = Path.home() / ".cache/ciruple/ple"
    manifest = cached / "ple.manifest.json"
    if not local.exists() and release.is_file() and manifest.is_file():
        info = json.loads(release.read_text())
        if (info.get("target_filename") == gguf.name and
                info.get("ple_manifest_sha256") == hashlib.sha256(manifest.read_bytes()).hexdigest()):
            return cached
    return local


def ple_embeddings(g, tokens, directory):
    if "per_layer_token_embd.weight" in g.tensors:
        def row(i):
            return g.get("per_layer_token_embd.weight", i, 1).ravel()
    else:
        path = directory / "ple.manifest.json"
        if not path.exists():
            raise SystemExit(f"PLE requires native rows or {path}. Supply --ple-dir or stop before PLE.")
        manifest = json.loads(path.read_text())
        fmt = manifest["format"]
        dim = g.config["embedding_length_per_layer_input"]
        if (fmt["name"] != "CIRUPLE1" or fmt["encoding"] != "Q8_0" or fmt["row_straddling"]
                or fmt["row_dim"] != dim or fmt["row_bytes"] != dim // 32 * 34):
            raise ValueError("Unsupported PLE format")

        def file(key, default):
            name = manifest["outputs"][key].get("name", default)
            if Path(name).name != name:
                raise ValueError("Expected a local sidecar filename")
            return directory / name

        data = np.memmap(file("payload", "ple.payload.bin"), dtype="u1", mode="r")
        scale = decode(np.fromfile(file("scale", "ple.scale.bf16"), dtype="u1"), 30).item()
        if data.size != manifest["counts"]["page_count"] * fmt["page_size_bytes"]:
            raise ValueError("PLE payload size disagrees with manifest")

        def row(i):
            if not 0 <= i < manifest["counts"]["total_rows"]:
                raise IndexError(i)
            page, slot = divmod(i, fmt["rows_per_page"])
            base = page * fmt["page_size_bytes"]
            end = base + fmt["row_region_bytes"]
            trailer = struct.unpack_from("<8sIIQHHI32s", data, end)
            magic, version, flags, index, valid, size, length, digest = trailer
            if ((magic, version, flags, index) != (b"CIRUPLE1", 1, 0, page)
                    or slot >= valid or size != fmt["row_bytes"] or length != valid * size
                    or hashlib.sha256(data[base:end]).digest() != digest):
                raise ValueError(f"Invalid PLE page {page}")
            offset = base + slot * size
            b = np.asarray(data[offset:offset + fmt["row_bytes"]]).reshape(-1, 34)
            return decode(b, 8, scale).ravel()

    return [np.concatenate([row(i) for i in ple_rows(g.config, tokens, t)]) for t in range(len(tokens))]


def ids(s):
    return [int(i) for i in s.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=ids)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--layers", type=ids, help="dump these layers, execute through the largest")
    parser.add_argument("--ple-dir", type=Path, help="CIRUPLE1 directory (default: ple beside GGUF)")
    args = parser.parse_args()
    start = time.perf_counter()
    g = GGUF(args.gguf)
    cfg = g.config
    n = cfg["block_count"] - cfg.get("nextn_predict_layers", 0)
    layers = set(args.layers or range(n))
    if min(layers) < 0 or max(layers) >= n:
        parser.error(f"trunk layers must be in [0, {n-1}]")
    vocab, width = g.tensors["token_embd.weight"][0]
    if width != cfg["embedding_length"]:
        parser.error("embedding width disagrees with GGUF metadata")
    if any(t < 0 or t >= vocab for t in args.tokens):
        parser.error(f"token ids must be in [0, {vocab-1}]")
    ple_layers = set(cfg.get("ple.layers", [])) & set(range(max(layers) + 1))
    ple_dir = args.ple_dir or (default_ple_dir(args.gguf) if ple_layers else None)
    ple = ple_embeddings(g, args.tokens, ple_dir) if ple_layers else None
    partial = max(layers) < n - 1
    meta = dict(gguf=str(args.gguf), config=cfg, tokens=args.tokens, layers=sorted(layers),
                last_layer=max(layers), partial_logits=partial, vocab=vocab, shapes={},
                ple_dir=str(ple_dir) if ple_layers and "per_layer_token_embd.weight" not in g.tensors else None,
                norm="x / sqrt(mean_H(x*x) + attention.layer_norm_rms_epsilon) * stored gamma; runtime offset 0",
                hc="C [T,hc,H], H contiguous. xn=norm(x) per stream. Flatten xn stream-first. "
                   "mix=mean_stream(xn*sigmoid(up(silu(down(xn)/hc)))); "
                   "x += 2*sigmoid(inject(xn)/hc)*block(mix). layer_out=mean_stream(x). "
                   "output_hc mix feeds output.weight directly after last_layer.")
    args.out.mkdir(parents=True, exist_ok=True)

    def save(name, data):
        data = np.ascontiguousarray(data, dtype=np.float32)
        if not np.isfinite(data).all():
            raise FloatingPointError(f"non-finite {name}")
        np.save(args.out / name, data)
        meta["shapes"][name] = data.shape
        print(f"{name}.npy {data.shape} {data.dtype}", flush=True)

    embed = np.stack([g.get("token_embd.weight", t, 1)[0] for t in args.tokens])
    save("embed", embed)
    x = np.repeat(embed[:, None, :], cfg["hyper_connection.count"], axis=1)
    for i in range(max(layers) + 1):
        tic = time.perf_counter()
        layer = Layer(g, i)
        for t in range(len(x)):
            x[t] = layer.step(x[t], ple[t] if i in ple_layers else None)
        del layer
        if i in layers:
            save(f"layer_{i}_hc", x)
            save(f"layer_{i}_out", x.mean(axis=1))
        print(f"layer {i}: {time.perf_counter()-tic:.3f}s", flush=True)

    # Stream the large output matrix once for all positions.
    tic = time.perf_counter()
    head = Layer(g, -1)
    hidden = np.stack([head.mix(a, "output_hc")[0] for a in x])
    output = "output.weight" if "output.weight" in g.tensors else "token_embd.weight"
    logits = np.empty((len(x), g.tensors[output][0][0]), np.float32)
    for j in range(0, logits.shape[1], 1024):
        chunk = logits[:, j:j+1024]
        chunk[:] = hidden @ g.get(output, j, chunk.shape[1]).T
    save("logits", logits)
    print(f"head ({'partial' if partial else 'full'}): {time.perf_counter()-tic:.3f}s")
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"total: {time.perf_counter()-start:.3f}s")


if __name__ == "__main__":
    main()
