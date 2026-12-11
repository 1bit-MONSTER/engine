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

"""What an EXL3 model would become as a GGUF, from its tables alone (engine#4166).

`--plan` is the converter's "will this fit, and under which names" mode (and `gguf_payload` the writer primitive
it hands its answer to) -- the same first step the halogen
converter took (`tools/hgn_to_gguf.py --plan`), and it needs no decoder, so it can answer before any of the
decode questions below are settled.

Three things it settles from the tables, and one it cannot:

1. **Names.** EXL3 keeps the Hugging Face vocabulary (`model.language_model.layers.N.mlp.experts.3.down_proj`),
   so the llama.cpp names are the ones `hgn_to_gguf.py` already carries for this family (`QWEN4EXP_LAYER`,
   `QWEN4EXP_ROOT`) with the `model.language_model.` prefix dropped.
2. **Experts are per-expert files, not one fused tensor.** EXL3 stores `mlp.experts.3.down_proj` as its own
   linear; the GGUF loader wants one `blk.N.ffn_down_exps.weight` of shape {expert, hidden, inter}. So the plan
   counts the fusion groups and says the tensor count drops -- that is a writer job, not a rename, and it is the
   single biggest structural difference between the two formats.
3. **What is dropped.** The `suh`/`svh` side scales and the `mcg`/`mul1` marker are the format's basis and its
   codebook tag, not weights: a GGUF holds values. The PLE table is a separate file and is counted separately.
4. **What cannot be read yet**: `mcg` and 3INST trellises (only `mul1` has a decode in this tree, and only for
   its codebook), and any tensor whose name has no target. Both are refusals with the reason, never silent.

The bitrate is the format's own (`K = trellis words / 16`), and the output size is computed for the quantised
goal this tool would write at: **Q8_0** (34 bytes per 32 weights = 8.5 bpw), because 8 bits sit far below a
4-bit source's own error and are half of bf16 -- the same choice `hgn_to_gguf.py` makes, for the same reason.

Usage:
  exl3_to_gguf.py --plan MODEL_DIR [--json]
  exl3_to_gguf.py MODEL --write --out=OUT.gguf --ref=REF.gguf   # copy tensors only, for now
  exl3_to_gguf.py --plan MODEL.safetensors.index.json
  exl3_to_gguf.py --self-test
"""

import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exl3_inventory as INV                                        # the safetensors tables, one copy
import hgn_to_gguf as H                                             # the llama.cpp name map, one copy

# The prefix EXL3-format models carry around Hugging Face's own model root.
ROOTS = ("model.language_model.", "model.", "language_model.", "")

Q8_0_BYTES_PER_32 = 34         # one f16 scale plus 32 int8 = 34 bytes for 32 weights
TORCH_TO_GGML = {"F32": 4, "BF16": 2, "F16": 2, "I64": 8, "I32": 4, "I16": 2}


# Tensors this converter drops on purpose, with the reason -- a decision with a count, not a refusal. The draft
# head is the one case today: the fork has no GGUF names for this layout (its only `mtp` tensors are the
# DFLASH-style `mtp_prefix_norm/down/up`, `third_party/llama.cpp/src/llama-arch.cpp:986-988`), and the head ships
# as its own file in the halogen layout too.
# `mtp.*` is all-or-nothing: the block's hyper-connection tensors (`mtp.hyper_connection_mixer.*`,
# `mtp.layers.0.attn_hyper_connection.*`) *do* have generic names and would otherwise be copied into the GGUF, so
# they are dropped with the rest of the head -- a half-mapped draft head is worse than none.
DROPS = (("mtp.", "the MTP/draft head: no GGUF name for this layout in the fork, and it ships as its own file"),)


def dropped(key):
    """The reason a key is dropped on purpose, or None."""
    return next((why for prefix, why in DROPS if key.startswith(prefix)), None)


class BadPlan(ValueError):
    """A model the plan cannot be made for, with the reason named."""


def strip_root(key):
    """The key without Hugging Face's model root, or None when it carries none of the known ones."""
    for root in ROOTS:
        if key.startswith(root):
            return key[len(root):]
    return None


def target_name(key, dense_ok=True):
    """(llama.cpp name, reason) for one EXL3 linear key -- the name, or why there is none."""
    k = strip_root(key)
    if k is None:
        return None, "no known model root"
    parts = k.split(".")
    if parts[0] == "layers" and len(parts) > 2:
        try:
            layer = int(parts[1])
        except ValueError:
            return None, "layer index is not a number"
        suffix = ".".join(parts[2:])
        # The halogen map is keyed by the container's names, which end in `.weight`; an EXL3 key does not, because
        # the trellis *is* the weight, so both spellings are tried and the target loses the `.weight` the same way.
        target = H.QWEN4EXP_LAYER.get(suffix) or H.QWEN4EXP_LAYER.get(suffix + ".weight")
        if target is None:
            return None, "no llama.cpp name for this suffix"
        return f"blk.{layer}.{target}", None
    root = H.QWEN4EXP_ROOT.get(k) or H.QWEN4EXP_ROOT.get(k + ".weight")
    if root is None:
        return None, "no llama.cpp name for this tensor"
    return root, None


def expert_group(key):
    """(layer, projection, index) when a key is one expert of a fused tensor, else None.

    EXL3 has `layers.N.mlp.experts.I.<proj>`; llama.cpp has one `blk.N.ffn_<proj>_exps.weight` whose first dim
    is the expert. Grouping is per (layer, projection), and the writer emits one tensor from all of them.
    """
    k = strip_root(key)
    if k is None:
        return None
    parts = k.split(".")                    # layers . N . mlp . experts . I . proj
    if len(parts) != 6 or parts[0] != "layers" or parts[3] != "experts":
        return None
    if parts[5] not in ("gate_proj", "up_proj", "down_proj"):
        return None
    try:
        return int(parts[1]), parts[5], int(parts[4])
    except ValueError:
        return None


# The fork names `blk.N.indexer.q_proj` and `blk.N.indexer.k_proj` separately
# (`llama-arch.cpp:948-959`), and the halogen container carries the same projection as one fused payload that its
# converter splits on the 128-row grid (`QWEN4EXP_SPLIT` in `hgn_to_gguf.py`: a 640-wide payload -> 512 + 128).
# EXL3 has a fused `indexer.index_qk_proj` too, but at 2560x640, so the split is not the halogen one and this
# slice does not do it: the plan says which of the two things a reader needs to know -- a capability we lack, on
# a named axis -- rather than "no name".
FUSED_QK = "self_attn.indexer.index_qk_proj"
# The fork wants two tensors, `blk.N.indexer.q_proj` {n_embd, indexer.head_count * key_length} and
# `blk.N.indexer.k_proj` {n_embd, key_length} (`qwen4exp.cpp:304-305`), and the halogen converter splits the same
# projection as **640 = 512 + 128** on its 640-wide axis. Settled for this model from its own `config.json`
# (`text_config`): `hidden_size` 2560, `indexer_n_heads` 4, `indexer_head_dim` 128, `indexer_kv_heads` 1 -- so
# q is 4 x 128 = 512 and k is 1 x 128 = 128, which is exactly the halogen split, and the 2560 side is `n_embd`.
# The writer still owes the placement in ggml's {n_embd, ...} order (EXL3 stores the matrix transposed against it),
# which is a writer detail, not a plan decision -- the plan splits on the 640 axis, 0..512 and 512..640.
#
# `QK_SPLIT` is **this** model's geometry, hardcoded: 4 indexer heads x 128 for q and 1 x 128 for k. It is not a
# rule. `fused_qk_parts` returns None unless the payload's wide side is exactly 640, so a wider indexer
# (`indexer_n_heads 8` -> q 1024) falls back to the refusal instead of being cut on the wrong boundary -- and
# nobody should widen this tuple without re-deriving it from `indexer_n_heads x indexer_head_dim` for the model in
# hand, because a wrong split corrupts a tensor silently.
QK_SPLIT = (512, 640)


def fused_qk_parts(key, f):
    """(targets, widths) for a fused QK projection, or None when the key is not one."""
    if not (strip_root(key) or "").endswith(FUSED_QK):
        return None
    q, tot = QK_SPLIT
    if f["in_features"] != tot:
        return None
    return (("indexer.q_proj.weight", 0, q), ("indexer.k_proj.weight", q, tot))


def plan(facts):
    """The plan for one model: tensors, names, dispositions and the sizes they add up to."""
    entries, refused, drops = [], [], {}
    fused = {}
    for f in facts["linears"]:
        key = f["key"]
        why = dropped(key)
        if why:
            # A linear and a plain tensor are different units: one linear is 4-5 checkpoint tensors (trellis,
            # marker, two scales, maybe a bias), so counting both into one "tensors" figure misleads either way.
            d = drops.setdefault(why, {"linears": 0, "tensors": 0, "bytes": 0})
            d["linears"] += 1
            d["bytes"] += f["trellis_bytes"] + f["scales_bytes"]
            continue
        group = expert_group(key)
        if group is not None:
            layer, proj, idx = group
            slot = fused.setdefault((layer, proj), {"experts": [], "K": set(), "codebooks": set()})
            slot["experts"].append(idx)
            slot["K"].add(f["K"])
            slot["codebooks"].add(f["codebook"])
            continue
        parts = fused_qk_parts(key, f)
        if parts is not None:
            layer = int((strip_root(key) or "").split(".")[1])
            for target, lo, hi in parts:
                w = f["out_features"] * (hi - lo)
                entries.append({"key": key, "name": f"blk.{layer}.{target}", "K": f["K"], "weights": w,
                                "disposition": "split", "out_bytes": out_bytes(w)})
            continue
        name, why = target_name(key)
        if name is None:
            refused.append({"key": key, "why": why, "dims": [f["out_features"], f["in_features"]]})
            continue
        if f["codebook"] != "mul1":
            refused.append({"key": key, "why": f"{f['codebook']} codebook: only mul1 has a decode in this tree"})
            continue
        entries.append({"key": key, "name": name, "K": f["K"], "weights": f["weights"],
                        "disposition": "decode", "out_bytes": out_bytes(f["weights"])})

    for (layer, proj), slot in sorted(fused.items()):
        codebooks = set(slot["codebooks"])
        if codebooks != {"mul1"}:
            refused.append({"key": f"blk.{layer}.ffn_{proj[:-5]}_exps",
                            "why": f"{'/'.join(sorted(codebooks))} codebook: only mul1 has a decode in this tree"})
            continue
        if len(slot["K"]) != 1:
            refused.append({"key": f"blk.{layer}.ffn_{proj[:-5]}_exps",
                            "why": f"the experts disagree about the bitrate ({sorted(slot['K'])})"})
            continue
        idx = sorted(slot["experts"])
        if idx != list(range(len(idx))):
            refused.append({"key": f"blk.{layer}.ffn_{proj[:-5]}_exps",
                            "why": f"expert indices are not 0..{len(idx) - 1}"})
            continue
        # The weights come from the per-expert facts, matched by (layer, proj) rather than by name.
        weights = 0
        for f in facts["linears"]:
            g = expert_group(f["key"])
            if g is not None and g[0] == layer and g[1] == proj:
                weights += f["weights"]
        short = proj[:-len("_proj")]                                  # down_proj -> ffn_down_exps
        entries.append({"key": f"blk.{layer}.ffn_{short}_exps", "name": f"blk.{layer}.ffn_{short}_exps.weight",
                        "K": sorted(slot["K"])[0], "weights": weights, "experts": len(idx),
                        "disposition": "fuse", "out_bytes": out_bytes(weights)})

    copied = []
    for u in facts["unclassified"]:
        why = dropped(u["name"])
        if why:
            d = drops.setdefault(why, {"linears": 0, "tensors": 0, "bytes": 0})
            d["tensors"] += 1
            d["bytes"] += u["bytes"]
            continue
        k = strip_root(u["name"]) or u["name"]
        if u["dtype"] not in TORCH_TO_GGML:
            refused.append({"key": u["name"], "why": f"{u['dtype']} has no ggml type"})
            continue
        copied.append({"key": u["name"], "name": k, "dtype": u["dtype"], "bytes": u["bytes"],
                       "shape": u["shape"], "at": u.get("at"), "file": u.get("file"), "disposition": "copy",
                       "out_bytes": u["bytes"] if u["dtype"] != "F16" else u["bytes"]})

    out_total = sum(e["out_bytes"] for e in entries) + sum(c["out_bytes"] for c in copied)
    dropped_bytes = sum(d["bytes"] for d in drops.values())
    refused_keys = {r["key"] for r in refused}
    refused_bytes = sum(f["trellis_bytes"] + f["scales_bytes"] for f in facts["linears"] if f["key"] in refused_keys) \
        + sum(u["bytes"] for u in facts["unclassified"] if u["name"] in refused_keys)
    return {
        "entries": sorted(entries, key=lambda e: e["name"]),
        "copy": sorted(copied, key=lambda c: c["name"]),
        "refused": refused,
        "dropped": [dict(reason=r, **d) for r, d in sorted(drops.items())],
        "totals": {
            "decode": sum(1 for e in entries if e["disposition"] == "decode"),
            "fuse": sum(1 for e in entries if e["disposition"] == "fuse"),
            "copy": len(copied),
            "refused": len(refused),
            "dropped_linears": sum(d["linears"] for d in drops.values()),
            "dropped_tensors": sum(d["tensors"] for d in drops.values()),
            "dropped_bytes": dropped_bytes,
            "refused_bytes": refused_bytes,
            "groups_before": len(facts["linears"]),
            "tensors_after": len(entries) + len(copied),
            "weights": sum(e["weights"] for e in entries),
            "out_bytes": out_total,
            "source_bytes": facts["totals"]["payload_bytes"],
            "shard_bytes": facts["totals"].get("shard_bytes"),
            "files": len(facts.get("files") or []),
            # `payload` is every byte the shards hold; `source_bytes` is the part this plan converts, and the
            # difference is the dropped block plus any refused tensor. Printed together so the two tools cannot
            # look like they disagree about the same files.
            "duplicate_bytes": facts["totals"].get("duplicate_bytes", 0),
            "converted_bytes": facts["totals"]["payload_bytes"] - dropped_bytes - refused_bytes
                               - facts["totals"].get("duplicate_bytes", 0),
        },
    }


def build_safetensors_bytes(tensors):
    """(name, dtype, shape) -> safetensors bytes, zeroed, for the end-to-end arm."""
    header, at, blobs = {}, 0, []
    for name, dtype, shape in tensors:
        n = INV.DTYPE_BYTES[dtype] * INV.prod(shape)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [at, at + n]}
        blobs.append(bytes(n))
        at += n
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + b"".join(blobs)


GGML_TYPES = {"F32": H.GGUF_TYPE_F32, "F16": H.GGML_TYPE_F16, "BF16": H.GGML_TYPE_BF16,
              "I64": H.GGML_TYPE_I64}


def gguf_payload(kv, tensors):
    """A whole GGUF as bytes: metadata, tensor infos, then the payloads, 32-byte aligned.

    `kv` is `[(key, kind, value)]` in the typed form `hgn_to_gguf._gguf_typed` writes, and `tensors` is
    `[(name, dims_in_ggml_order, ggml_type, bytes)]`. This is the writer's primitive, kept separate from any
    decision about *which* tensors to write so it can be tested on two tensors instead of a 60 GB file.

    **The dims are reversed, the bytes are not.** A torch tensor of shape (out, in) is row-major with `in` as the
    fast axis, and ggml's `{ne0 = in, ne1 = out}` is row-major with `ne0` fast -- so the two layouts are the same
    byte order and only the dims tuple has to be reversed. That is why a non-quantised EXL3 tensor can be copied
    bit for bit, and why `out_bytes` (which counts weights) is the same number on both sides.
    """
    metas = b"".join(H._gguf_typed(key, kind, value) for key, kind, value in kv)
    infos, payloads, cursor = b"", b"", 0
    for name, dims, gtype, blob in tensors:
        infos += H._s(name) + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<I", gtype) + struct.pack("<Q", cursor)
        padded = blob + b"\0" * (-len(blob) % H.ALIGN)
        payloads += padded
        cursor += len(padded)
    head = H.GGUF_MAGIC + struct.pack("<IQQ", H.GGUF_VERSION, len(tensors), len(kv)) + metas + infos
    return head + b"\0" * (-len(head) % H.ALIGN) + payloads


# Metadata that describes the *file* rather than the model, so a lent block must not carry it: the quantisation
# type belongs to the file being written, and a provenance line from the reference would be a false claim about
# this one.
KV_NOT_LENT = ("general.quantization_version", "general.file_type", "general.quantized_by", "general.repo_url",
               "general.tags", "general.name", "general.basename", "general.size_label")


def read_gguf_kv(source, limit=1 << 26):
    """A GGUF's metadata block as `[(key, kind, value)]`, read from a local file or by range request.

    An EXL3 model carries no configuration (safetensors tables are names, dtypes and offsets), and a GGUF needs
    a whole metadata block before a loader will look at it: the count of blocks, the head geometry, the tokenizer.
    The halogen converter lent those keys from a reference file of the same model and so does this -- minus the
    keys that describe a file rather than the model.
    """
    if source.startswith(("http://", "https://")):
        raw = INV.fetch_range(source, 0, limit)[0]
    else:
        with open(source, "rb") as f:
            raw = f.read(limit)
    kv = H._parse_meta(raw)
    out = [(k, kind, v) for k, kind, v in kv if k not in KV_NOT_LENT]
    arch = next((v for k, _, v in out if k == "general.architecture"), None)
    if arch is None:
        raise BadPlan(f"{source}: no general.architecture to lend")
    return out, arch


class NotYet(BadPlan):
    """A model this writer will not produce yet, with the reason and how many tensors it would need."""


def write_model(facts, p, readers, kv):
    """The GGUF bytes for a model whose weights are *all* copyable, and a refusal otherwise.

    `readers` is `{shard file name: reader(at, nbytes)}` -- **per shard**, because an EXL3 tensor's offset is an
    offset in the file it came from: the 754 copy tensors of a 9-shard model carry offsets spanning 8.06 GB, which
    is more than any one shard holds. A single callable is accepted only when the model is one file; otherwise it
    is refused by name rather than left to read plausible ranges out of the wrong shard. The
    refusal is the point of this slice: a trellis tier needs the decode (the tile's matrix placement, `suh`/`svh`
    and the 128-point Hadamard, the transpose), so a file written now would load and be wrong. Writing only what
    is bit-exact means this function cannot produce a plausible-looking wrong model -- and the caller is told
    exactly which dispositions blocked it.
    """
    # Anything the plan *refused* is weight that would be missing from the file: writing the rest and exiting 0 is
    # the plausible-looking wrong model this writer exists to avoid, and it is reachable today (a `mcg` model's
    # linears are all refused, its biases are not).
    if p["totals"].get("refused"):
        first = p["refused"][0]
        raise NotYet(f"{p['totals']['refused']} tensor(s) are refused and their weights would be missing "
                     f"(first: {first['key']} -- {first['why']}). What unblocks them is either a name in the "
                     f"converter's map and the 1 + w norm transform, or the trellis decode for a codebook that has "
                     f"none yet (#4166)")
    blocked = {d: p["totals"][d] for d in ("decode", "fuse") if p["totals"].get(d)}
    if any(e["disposition"] == "split" for e in p["entries"]):
        blocked["split"] = sum(1 for e in p["entries"] if e["disposition"] == "split")
    if blocked:
        raise NotYet("cannot write this model yet: " + ", ".join(f"{n} {d}" for d, n in sorted(blocked.items()))
                     + " tensors need the trellis decode, which is not settled (tile placement, suh/svh + "
                       "Hadamard, transpose)")
    files = sorted({c.get("file") for c in p["copy"] if c.get("file")})
    if not isinstance(readers, dict):
        if len(files) > 1:
            raise NotYet(f"{len(files)} shards, and this writer addresses one file: pass {{shard: reader}}, "
                         f"because an offset belongs to the shard it came from")
        readers = {files[0] if files else "": readers}
    # The lent metadata is the *reference's* geometry, so it is only sound if the plan agrees with it. A
    # `blk.N.` tensor with N >= the reference's block_count would write a file that describes one model and
    # holds another's layers, which no loader reports as anything but a crash later.
    kv_by_key = {k: v for k, kind, v in kv if kind in (H.GGUF_UINT32, H.GGUF_UINT64)}
    arch = next((v for k, _, v in kv if k == "general.architecture"), None)
    blocks = kv_by_key.get(f"{arch}.block_count") if arch else None
    if blocks is not None:
        # Copy tensors keep the checkpoint's own spelling (`layers.N.…`) unless the map renamed them
        # (`blk.N.…`), so both are read: the point is the highest layer index the plan would write.
        used = []
        for c in p["copy"]:
            parts = c["name"].split(".")
            for i, part in enumerate(parts[:-1]):
                if part in ("layers", "blk") and parts[i + 1].isdigit():
                    used.append(int(parts[i + 1]))
        if used and max(used) >= blocks:
            raise NotYet(f"the lent metadata says {blocks} blocks, the plan holds blk.{max(used)}: the reference "
                         f"is not this model")
    tensors = []
    for c in p["copy"]:
        gtype = GGML_TYPES.get(c["dtype"])
        if gtype is None:
            raise NotYet(f"{c['name']}: {c['dtype']} has no ggml type")
        if c.get("at") is None:
            raise NotYet(f"{c['name']}: no payload offset, so it cannot be read")
        rd = readers.get(c.get("file") or "")
        if rd is None:
            raise NotYet(f"{c['name']}: no reader for shard {c.get('file')!r}")
        blob = rd(c["at"], c["bytes"])
        if len(blob) != c["bytes"]:
            raise NotYet(f"{c['name']}: short read, {len(blob)} of {c['bytes']} bytes")
        tensors.append((c["name"], tuple(reversed(c["shape"])), gtype, blob))
    return gguf_payload(kv, tensors)


def out_bytes(weights):
    """Q8_0 bytes for a weight count: one f16 scale and 32 int8 per 32 weights, rows padded to 32."""
    if weights % 32:
        raise BadPlan(f"{weights} weights is not a whole number of 32-wide blocks")
    return (weights // 32) * Q8_0_BYTES_PER_32


def plan_paths(path):
    """Shard paths + index for a directory, an index file or an index URL -- what the inventory already reads.

    The index support landed in `tools/exl3_inventory.py` after the inventory itself, so this works with or
    without it: a tree that has no `read_index` still plans a directory or a single shard.
    """
    has_index = hasattr(INV, "read_index")
    if has_index and path.endswith(".index.json"):
        idx = INV.read_index(path)
        return INV.shard_paths(path, idx), idx
    if path.startswith(("http://", "https://")):
        return [path], None
    if os.path.isdir(path) and has_index and os.path.exists(os.path.join(path, INV.INDEX_FILE)):
        idx = INV.read_index(path)
        return INV.shard_paths(path, idx), idx
    if os.path.isdir(path):
        return sorted(os.path.join(path, n) for n in os.listdir(path) if n.endswith(".safetensors")), None
    return [path], None


def self_test():
    ok = []

    def one(name, cond):
        if not cond:
            raise AssertionError(name)
        ok.append(name)
        print(f"  ok    {name}")

    one("a MoE linear keeps its llama.cpp name",
        target_name("model.language_model.layers.3.linear_attn.in_proj_qkv")[0] == "blk.3.attn_qkv.weight")
    one("a root tensor keeps its llama.cpp name",
        target_name("model.language_model.lm_head")[0] == "output.weight")
    one("an unknown suffix is refused with a reason",
        target_name("model.language_model.layers.0.mlp.nonsense")[1] is not None)
    one("per-expert keys group by (layer, projection)",
        expert_group("model.language_model.layers.7.mlp.experts.42.down_proj") == (7, "down_proj", 42))
    one("a fused expert name is not itself an expert key",
        expert_group("model.language_model.layers.7.mlp.experts.down_proj") is None)

    def linear(key, k=4, codebook="mul1", out=640, inn=2560):
        return {"key": key, "K": k, "codebook": codebook, "out_features": out, "in_features": inn,
                "weights": out * inn, "trellis_bytes": out * inn * k // 8, "scales_bytes": 0}

    facts = {
        "linears": [
            linear("model.language_model.layers.0.mlp.experts.0.down_proj"),
            linear("model.language_model.layers.0.mlp.experts.1.down_proj"),
            linear("model.language_model.layers.0.mlp.experts.0.gate_proj", out=2560, inn=640),
            linear("model.language_model.layers.0.mlp.experts.1.gate_proj", out=2560, inn=640),
            linear("model.language_model.layers.0.linear_attn.in_proj_qkv", out=2560, inn=10240),
            linear("model.language_model.layers.1.mlp.experts.0.down_proj", k=6, codebook="mcg"),
        ],
        "unclassified": [
            {"name": "model.language_model.norm.weight", "dtype": "F16", "shape": [2560], "bytes": 5120},
            {"name": "model.language_model.layers.0.mlp.gate.weight", "dtype": "F16", "shape": [512, 2560],
             "bytes": 512 * 2560 * 2},
        ],
        "totals": {"payload_bytes": 12345, "shard_bytes": 12345 + 4096},
        "files": ["a.safetensors"],
    }
    p = plan(facts)
    one("two experts per projection become ONE fused tensor",
        p["totals"]["fuse"] == 2 and any(e["name"] == "blk.0.ffn_down_exps.weight" and e["experts"] == 2
                                         for e in p["entries"]))
    one("a plain linear is a decode, not a fuse", p["totals"]["decode"] == 1)
    one("a mcg codebook is refused by the fused name it would have had, with the reason",
        any(r["key"] == "blk.1.ffn_down_exps" and "mcg" in r["why"] for r in p["refused"]))
    one("the fused tensor's bitrate is the experts' own",
        next(e for e in p["entries"] if e["disposition"] == "fuse")["K"] == 4)
    one("the fused tensor's weights are all its experts'",
        next(e for e in p["entries"] if e["name"] == "blk.0.ffn_down_exps.weight")["weights"] == 2 * 640 * 2560)
    one("a tensor with no decode and no name does not invent one",
        all(r["why"] for r in p["refused"]))
    one("non-quantised tensors are copied, not decoded",
        p["totals"]["copy"] == 2 and all(c["disposition"] == "copy" for c in p["copy"]))
    mtp = dict(facts, linears=facts["linears"] + [linear("mtp.layers.0.mlp.experts.0.down_proj")],
               unclassified=facts["unclassified"] + [{"name": "mtp.fc_hidden", "dtype": "F16", "shape": [8],
                                                      "bytes": 16}])
    pm = plan(mtp)
    one("the MTP block is a named drop with a count in the right units, not a refusal",
        pm["totals"]["dropped_linears"] == 1 and pm["totals"]["dropped_tensors"] == 1
        and not any(r["key"].startswith("mtp.") for r in pm["refused"]))
    one("the dropped block's bytes are subtracted from the payload, so the two tools agree",
        pm["totals"]["converted_bytes"] == pm["totals"]["source_bytes"] - pm["totals"]["dropped_bytes"])
    qk = linear("model.language_model.layers.3.self_attn.indexer.index_qk_proj", out=2560, inn=640)
    pq = plan(dict(facts, linears=[qk]))
    got = {e["name"]: e["weights"] for e in pq["entries"]}
    one("a fused QK projection splits 640 = 512 + 128 into the fork's two tensors",
        got == {"blk.3.indexer.q_proj.weight": 2560 * 512, "blk.3.indexer.k_proj.weight": 2560 * 128}
        and not pq["refused"])
    # The writer primitive: a two-tensor GGUF written to disk and read back with hgn_to_gguf's own reader.
    f16 = struct.pack("<4e", 1.0, -2.0, 0.5, 3.25) + b"\0\0\0\0"
    i64 = struct.pack("<6q", 1, 2, 3, 4, 5, 6)
    blob = gguf_payload([("general.architecture", H.GGUF_STRING, "qwen4exp"),
                         ("qwen4exp.block_count", H.GGUF_UINT32, 1)],
                        [("blk.0.attn_norm.weight", (4,), H.GGML_TYPE_F16, f16),
                         ("blk.0.ssm_dt.bias", (3, 2), H.GGML_TYPE_I64, i64)])
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as fh:
        fh.write(blob)
        path = fh.name
    infos, raw, data_at = H.read_gguf(path)
    os.unlink(path)
    got = {name: (dims, gtype, offset) for name, dims, gtype, offset in infos}
    one("the writer's GGUF reads back with the names, dims and types it was given",
        got.get("blk.0.attn_norm.weight", (None,))[0] == (4,) and got["blk.0.attn_norm.weight"][1] == H.GGML_TYPE_F16
        and got.get("blk.0.ssm_dt.bias", (None,))[0] == (3, 2)
        and got["blk.0.ssm_dt.bias"][1] == H.GGML_TYPE_I64)
    one("the payloads round-trip byte for byte and the data section is 32-byte aligned",
        raw[data_at + got["blk.0.attn_norm.weight"][2]:][:len(f16)] == f16
        and raw[data_at + got["blk.0.ssm_dt.bias"][2]:][:len(i64)] == i64
        and data_at % H.ALIGN == 0)
    one("dims are written as given -- the caller reverses them (see write_model, which is where torch order "
        "becomes ggml order)",
        got["blk.0.ssm_dt.bias"][0] == (3, 2))
    # write_model: a copy-only model writes, a model with any trellis tier refuses and says what blocked it.
    kv_ok = [("general.architecture", H.GGUF_STRING, "qwen4exp"), ("qwen4exp.block_count", H.GGUF_UINT32, 1)]
    store = {0: struct.pack("<4e", 1.0, -2.0, 0.5, 3.25) + b"\0\0\0\0", 64: struct.pack("<2e", 7.0, 8.0)}
    copy_only = dict(facts, linears=[], unclassified=[
        {"name": "model.language_model.norm.weight", "dtype": "F16", "shape": [4], "bytes": 12, "at": 0},
        {"name": "model.language_model.layers.0.mlp.gate.weight", "dtype": "F16", "shape": [2, 1], "bytes": 4,
         "at": 64}])
    pc = plan(copy_only)
    blob2 = write_model(copy_only, pc, {"": lambda at, n: store[at][:n]}, kv_ok)
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as fh:
        fh.write(blob2)
        path2 = fh.name
    infos2, _, _ = H.read_gguf(path2)
    os.unlink(path2)
    dims2 = {name: tuple(dims) for name, dims, _, _ in infos2}
    one("a copy-only model writes, and the 2-D tensor's torch (2, 1) order comes out as ggml {1, 2}",
        blob2[:4] == b"GGUF" and blob2.count(b"norm.weight") == 1
        and dims2.get("layers.0.mlp.gate.weight") == (1, 2))
    one("a 1-D tensor's dims are unchanged by the reversal", dims2.get("norm.weight") == (4,))
    try:
        write_model(facts, p, {"": lambda at, n: bytes(n)}, kv_ok)
        raise AssertionError("a model with trellis tiers was written")
    except NotYet as e:
        one("a model with any trellis tier is refused, naming the dispositions that blocked it",
            "decode" in str(e) and "fuse" in str(e))
    try:
        write_model(copy_only, pc, {"": lambda at, n: store[at][:n - 1]}, kv_ok)
        raise AssertionError("a short read was accepted")
    except NotYet as e:
        ok.append("short read")
        print(f"  ok    a short read is refused ({str(e).split(':')[0]})")
    # Two shards: each tensor is read through its OWN shard's reader, and one reader for two files is refused.
    two = dict(facts, linears=[], unclassified=[
        {"name": "model.language_model.norm.weight", "dtype": "F16", "shape": [4], "bytes": 12, "at": 0,
         "file": "a-00001.safetensors"},
        {"name": "model.language_model.layers.0.mlp.gate.weight", "dtype": "F16", "shape": [2, 1], "bytes": 4,
         "at": 0, "file": "a-00002.safetensors"}])
    p2 = plan(two)
    seen = []
    blob3 = write_model(two, p2, {"a-00001.safetensors": lambda at, n: (seen.append("a"), bytes(n))[1],
                                  "a-00002.safetensors": lambda at, n: (seen.append("b"), bytes(n))[1]}, kv_ok)
    one("each tensor is read through its own shard's reader, in name order",
        sorted(seen) == ["a", "b"] and len(seen) == 2 and blob3[:4] == b"GGUF")
    try:
        write_model(two, p2, lambda at, n: bytes(n), kv_ok)
        raise AssertionError("one reader was accepted for two shards")
    except NotYet as e:
        one("one reader for two shards is refused, naming why", "offset belongs to the shard" in str(e))
    ref_kv = [("general.architecture", H.GGUF_STRING, "qwen4exp"),
              ("qwen4exp.block_count", H.GGUF_UINT32, 40),
              ("general.file_type", H.GGUF_UINT32, 7),
              ("general.name", H.GGUF_STRING, "a reference")]
    import tempfile as _tf
    with _tf.NamedTemporaryFile(suffix=".gguf", delete=False) as fh:
        fh.write(gguf_payload(ref_kv, [("blk.0.attn_norm.weight", (4,), H.GGML_TYPE_F16, bytes(8))]))
        ref_path = fh.name
    lent, arch = read_gguf_kv(ref_path)
    os.unlink(ref_path)
    keys = [k for k, _, _ in lent]
    one("a reference GGUF lends its metadata block, minus the keys that describe the file",
        arch == "qwen4exp" and "qwen4exp.block_count" in keys and "general.file_type" not in keys
        and "general.name" not in keys)
    # The lent block must agree with the plan: a layer past the reference's block_count is refused.
    deep = dict(facts, linears=[], unclassified=[
        {"name": "model.language_model.layers.5.mlp.gate.weight", "dtype": "F16", "shape": [2, 1], "bytes": 4,
         "at": 0, "file": "a.safetensors"}])
    pdeep = plan(deep)
    try:
        write_model(deep, pdeep, {"a.safetensors": lambda at, n: bytes(n)},
                    [("general.architecture", H.GGUF_STRING, "qwen4exp"),
                     ("qwen4exp.block_count", H.GGUF_UINT32, 4)])
        raise AssertionError("a layer past the reference's block_count was written")
    except NotYet as e:
        one("a lent block_count that the plan exceeds is refused, naming both numbers",
            "4 blocks" in str(e) and "blk.5" in str(e))
    blob4 = write_model(deep, pdeep, {"a.safetensors": lambda at, n: bytes(n)},
                        [("general.architecture", H.GGUF_STRING, "qwen4exp"),
                         ("qwen4exp.block_count", H.GGUF_UINT32, 6)])
    one("the same plan writes when the lent block_count covers it", blob4[:4] == b"GGUF")
    # End to end: a copy-only model directory + a reference GGUF -> a file on disk a loader can read back.
    import tempfile as _tf
    d = _tf.mkdtemp(prefix="exl3-e2e-")
    body = build_safetensors_bytes([
        ("model.language_model.layers.0.input_layernorm.weight", "F16", (4,)),
        ("model.language_model.layers.0.mlp.gate.weight", "F16", (2, 2))])
    with open(os.path.join(d, "model-00001-of-00001.safetensors"), "wb") as fh:
        fh.write(body)
    with _tf.NamedTemporaryFile(suffix=".gguf", delete=False) as fh:
        fh.write(gguf_payload([("general.architecture", H.GGUF_STRING, "qwen4exp"),
                               ("qwen4exp.block_count", H.GGUF_UINT32, 1),
                               ("general.file_type", H.GGUF_UINT32, 7)], []))
        ref = fh.name
    out = os.path.join(d, "out.gguf")
    rc = main(["exl3_to_gguf.py", d, "--write", "--out=" + out, "--ref=" + ref])
    infos, _, _ = H.read_gguf(out) if rc == 0 else ([], b"", 0)
    names = sorted(n for n, _, _, _ in infos)
    # NB the names are the checkpoint's own, root-stripped: naming a copy tensor for the loader needs the map and
    # the `1 + w` transform for a zero-centred norm, which is the trellis writer's slice. So the arm asserts what
    # this slice does -- a file whose tensor names and dims read back -- not a loadable model.
    one("end to end: a copy-only model writes a GGUF whose names and dims a loader reads back",
        rc == 0 and names == ["layers.0.input_layernorm.weight", "layers.0.mlp.gate.weight"]
        and dict((n, d) for n, d, _, _ in infos)["layers.0.mlp.gate.weight"] == (2, 2))
    # The refusal fixture is built here, and it holds a real `mul1` trellis: that is the tier the writer cannot
    # write yet, so the refusal is the design's, not a malformed file's. It must not be another lane's file -- an
    # arm that skips its own body when a path is missing reads `ok` without ever calling the tool.
    bad_dir = _tf.mkdtemp(prefix="exl3-bad-")
    with open(os.path.join(bad_dir, "model-00001-of-00001.safetensors"), "wb") as fh:
        fh.write(build_safetensors_bytes([("model.language_model.layers.0.mlp.gate_proj.trellis", "I16", (1, 1, 64)),
                                          ("model.language_model.layers.0.mlp.gate_proj.mul1", "I32", ())]))
    bad_out = os.path.join(d, "bad.gguf")
    import io as _io
    import contextlib as _ctx
    err = _io.StringIO()
    with _ctx.redirect_stderr(err):
        rc2 = main(["exl3_to_gguf.py", bad_dir, "--write", "--out=" + bad_out, "--ref=" + ref])
    one("a model with a trellis tier is refused, names the tier, and creates no output file",
        rc2 == 3 and not os.path.exists(bad_out) and "decode" in err.getvalue())
    os.unlink(ref)
    # A refused tensor means weight that would be missing: the writer must not produce the rest and exit 0.
    mcg_facts = dict(facts, linears=[linear("model.language_model.layers.0.mlp.gate_proj", codebook="mcg")],
                     unclassified=[{"name": "model.language_model.norm.weight", "dtype": "F16", "shape": [4],
                                    "bytes": 8, "at": 0, "file": "a.safetensors"}])
    pmcg = plan(mcg_facts)
    try:
        write_model(mcg_facts, pmcg, {"a.safetensors": lambda at, n: bytes(n)}, kv_ok)
        raise AssertionError("a model with a refused linear was written")
    except NotYet as e:
        one("a refused tensor blocks the write, says how many, and says what would unblock it",
            "refused" in str(e) and "missing" in str(e) and "unblocks" in str(e))
    one("Q8_0 is 34 bytes per 32 weights", out_bytes(32) == 34 and out_bytes(2560 * 640) == 2560 * 640 // 32 * 34)
    one("the plan's output total is its parts", p["totals"]["out_bytes"] ==
        sum(e["out_bytes"] for e in p["entries"]) + sum(c["out_bytes"] for c in p["copy"]))
    print(f"\nexl3_to_gguf self-test: {len(ok)}/{len(ok)} passed")
    return 0


def shard_readers(paths):
    """One reader per shard, keyed by file name -- what `write_model` needs to read an offset in its own file."""
    readers = {}
    for path in paths:
        name = os.path.basename(path.split("?")[0])
        if path.startswith(("http://", "https://")):
            readers[name] = lambda at, n, u=path: INV.fetch_range(u, at, n)[0]
        else:
            def local(at, n, p=path):
                with open(p, "rb") as f:
                    f.seek(at)
                    return f.read(n)
            readers[name] = local
    return readers


def write_file(out_path, blob):
    """Write beside the target and rename, so a killed run never leaves a short file under the real name."""
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)


def main(argv):
    if "--self-test" in argv[1:]:
        return self_test()
    args = [a for a in argv[1:] if not a.startswith("--")]
    flags = {a for a in argv[1:] if a.startswith("--")}
    kv_flags = {a.split("=", 1)[0]: a.split("=", 1)[1] for a in argv[1:] if a.startswith("--") and "=" in a}
    if "--write" in flags or any(a.startswith("--ref=") for a in argv[1:]):
        if len(args) != 1 or "--out" not in kv_flags or "--ref" not in kv_flags:
            print("usage: exl3_to_gguf.py MODEL --out=OUT.gguf --ref=REF.gguf", file=sys.stderr)
            return 2
        try:
            paths, idx = plan_paths(args[0])
            try:
                facts = INV.model_facts(paths, idx)
            except TypeError:
                facts = INV.model_facts(paths)
            p = plan(facts)
            kv, arch = read_gguf_kv(kv_flags["--ref"])
            blob = write_model(facts, p, shard_readers(paths), kv)
        except (INV.BadModel, BadPlan) as e:
            print(f"exl3_to_gguf: {e}", file=sys.stderr)
            return 3
        write_file(kv_flags["--out"], blob)
        t = p["totals"]
        print(f"{kv_flags['--out']}: {t['tensors_after']} tensors, {len(blob)} B, architecture {arch} "
              f"(metadata lent from {kv_flags['--ref']})")
        # Said on stderr at the moment the file is written, not in a comment: this file holds the bit-exact tensors
        # under their checkpoint names, so it is not a model any loader will run -- and a tool whose rule is "never
        # produce a plausible-looking wrong file" has to say that where the user is looking.
        print("exl3_to_gguf: note: bit-exact tensors only, under the checkpoint's own names (naming them for the "
              "loader needs the tensor map and the 1 + w norm transform); this file is not a loadable model",
              file=sys.stderr)
        return 0
    if len(args) != 1 or "--plan" not in flags:
        print(__doc__.strip().split("Usage:")[1].strip(), file=sys.stderr)
        return 2
    path = args[0]
    try:
        paths, idx = plan_paths(path)
        try:
            facts = INV.model_facts(paths, idx)
        except TypeError:                       # the inventory before the index support
            facts = INV.model_facts(paths)
        p = plan(facts)
    except (INV.BadModel, BadPlan) as e:
        print(f"exl3_to_gguf: {e}", file=sys.stderr)
        return 2
    if "--json" in flags:
        print(json.dumps(p, indent=1))
        return 0
    t = p["totals"]
    print(f"{path}: plan for a Q8_0 GGUF")
    print(f"  {t['groups_before']} EXL3 linears -> {t['tensors_after']} GGUF tensors "
          f"({t['decode']} decoded, {t['fuse']} fused expert groups, {t['copy']} copied, {t['refused']} refused)")
    print(f"  {t['weights']} quantised weights in; {t['out_bytes']} B out at Q8_0")
    # The two tools must not look like they disagree about the same files: the shards' payload is every byte they
    # hold, and the plan converts part of it.
    # Two numbers, two meanings: the tensor spans the tables describe, and the files themselves (the difference is
    # the header tables). A reader summing the shard list from the inventory must land on the second.
    files = t.get("shard_bytes")
    if t.get("duplicate_bytes"):
        print(f"  {t['duplicate_bytes']} B is a second copy of {facts['totals']['duplicated']} linear(s) that two "
              f"shards both hold; read once and counted once")
    print(f"  payload {t['source_bytes']} B of tensor bytes"
          + (f" (the {t['files']} files are {files} B; {files - t['source_bytes']} B of that is the header "
             f"tables)" if files else "")
          + f"; {t['converted_bytes']} B of the payload converts"
          + (f" ({t['refused_bytes']} B in {t['refused']} refused tensors)" if t.get("refused_bytes") else ""))
    for d in p["dropped"]:
        print(f"  dropped: {d['linears']} linears + {d['tensors']} tensors, {d['bytes']} B -- {d['reason']}")
    if p["refused"]:
        print(f"\n  refused ({len(p['refused'])}):")
        for r in p["refused"][:8]:
            print(f"  {r['key'][-60:]:<60} {r['why']}")
        if len(p["refused"]) > 8:
            print(f"  ... and {len(p['refused']) - 8} more")
    if p["entries"]:
        print(f"\n  {'gguf tensor':<44} {'K':>2} {'weights':>14} {'out B':>14}  how")
        for e in p["entries"][:12]:
            print(f"  {e['name'][:44]:<44} {e['K']:>2} {e['weights']:>14} {e['out_bytes']:>14}  {e['disposition']}")
        if len(p["entries"]) > 12:
            print(f"  ... and {len(p['entries']) - 12} more")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except BrokenPipeError:
        os._exit(0)
