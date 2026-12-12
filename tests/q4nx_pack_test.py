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
"""`1bit pack` end to end, against the converter that it replaces (engine#3848 item 3, step 3d).

The pipeline is GGUF -> plan -> encode -> container -> config, and the only honest gate is
`tools/gguf_to_q4nx.py pack` on the same file: same table, same 64-byte pads, same blob bytes, same
config.json. So this row builds its own model, small enough to pack in a second --

  a 256-wide, 2-layer, **288-token** llama-arch GGUF. 288 = 3 specials + the 256 byte tokens + 29 pads,
  and it is a whole number of 32-row groups, which matters: `output.weight` is tiled, and 259 rows (a
  bare byte vocabulary) is not. The attention/FFN widths are tile-divisible too (cols 256 = one 256-wide
  tile column, rows 256/512 = 8/16 rows of 32), so the WHOLE converter runs on it.

Then: the converter packs it into <scratch>/ref, the C++ tool packs the same file into <scratch>/mine,
and every file the two produced is compared byte for byte. A model this size cannot hide a difference
-- the fixture has bf16 tensors, exact F32 splits (none: F32 is re-quantised), re-quantise cases and a
tied-vs-untied `output.weight`, which is what the pipeline branches on.

usage: tests/q4nx_pack_test.py path/to/q4nx_pack_tool [path/to/1bit]
       (needs gguf-py and numpy -- CI installs both; without them the row skips 77)
"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
FAIL = []


def read_bytes(path):
    """A file's bytes, with the handle closed deterministically (the code-quality threads on this PR).

    `open(path, "rb").read()` does close under CPython's refcounting, but "does today" is not "is closed": the explicit
    form is the one that stays true on another implementation, and a test that runs under a debug build or on a
    non-refcounting runtime should not leak every fixture it compares."""
    with open(path, "rb") as f:
        return f.read()


def check(ok, what, why=""):
    if ok:
        print("ok  ", what)
        return
    FAIL.append(what)
    print("FAIL", what, ("  -- " + why) if why else "")


def write_model(path):
    import numpy as np
    from gguf import GGUFWriter, TokenType

    n_embd, n_head, n_ff, n_layer = 256, 4, 512, 2
    tokens = (["<unk>", "<s>", "</s>"] + ["<0x%02X>" % i for i in range(256)]
              + ["<pad%d>" % i for i in range(29)])
    w = GGUFWriter(path, "qwen3")
    w.add_name("tiny-pack")
    w.add_context_length(512)
    w.add_embedding_length(n_embd)
    w.add_block_count(n_layer)
    w.add_feed_forward_length(n_ff)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head)
    w.add_key_length(64)
    w.add_rope_dimension_count(64)
    w.add_rope_freq_base(1000000.0)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_tokenizer_model("llama")
    w.add_token_list(tokens)
    w.add_token_types([TokenType.UNKNOWN, TokenType.CONTROL, TokenType.CONTROL] + [TokenType.BYTE] * 256
                      + [TokenType.CONTROL] * 29)
    w.add_token_scores([0.0] * len(tokens))
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_unk_token_id(0)

    rng = np.random.default_rng(5)

    def rand(*shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    w.add_tensor("token_embd.weight", rand(len(tokens), n_embd))
    w.add_tensor("output_norm.weight", np.ones(n_embd, np.float32))
    w.add_tensor("output.weight", rand(len(tokens), n_embd))
    for i in range(n_layer):
        w.add_tensor(f"blk.{i}.attn_norm.weight", np.ones(n_embd, np.float32))
        w.add_tensor(f"blk.{i}.attn_q.weight", rand(n_embd, n_embd))
        w.add_tensor(f"blk.{i}.attn_k.weight", rand(n_embd, n_embd))
        w.add_tensor(f"blk.{i}.attn_v.weight", rand(n_embd, n_embd))
        w.add_tensor(f"blk.{i}.attn_output.weight", rand(n_embd, n_embd))
        w.add_tensor(f"blk.{i}.ffn_norm.weight", np.ones(n_embd, np.float32))
        w.add_tensor(f"blk.{i}.ffn_gate.weight", rand(n_ff, n_embd))
        w.add_tensor(f"blk.{i}.ffn_up.weight", rand(n_ff, n_embd))
        w.add_tensor(f"blk.{i}.ffn_down.weight", rand(n_embd, n_ff))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main(argv):
    tool = argv[1] if len(argv) > 1 else "build/q4nx_pack_tool"
    if not os.path.exists(tool):
        raise SystemExit(f"no {tool}: pass the path to q4nx_pack_tool")
    binary = argv[2] if len(argv) > 2 else ""
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("skip: needs numpy (CI installs numpy==2.5.4 gguf==0.19.0)")
        return 77
    # CI installs gguf from PyPI; a tree that has the pinned fork has gguf-py under it, so the row also
    # runs on a host where nothing was pip-installed
    try:
        import gguf  # noqa: F401
    except ImportError:
        sys.path.insert(0, os.path.join(ROOT, "third_party", "llama.cpp", "gguf-py"))
        try:
            import gguf  # noqa: F401
        except ImportError:
            print("skip: no gguf module and no third_party/llama.cpp/gguf-py")
            return 77

    scratch = tempfile.mkdtemp(prefix="q4nx-pack-")
    try:
        gguf_path = os.path.join(scratch, "tiny-pack.gguf")
        write_model(gguf_path)
        check(os.path.getsize(gguf_path) > 100_000, "the fixture GGUF is written")

        ref  = os.path.join(scratch, "ref")
        mine = os.path.join(scratch, "mine")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [os.path.join(ROOT, "third_party", "llama.cpp", "gguf-py"), os.path.join(ROOT, "tools")]
            + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        conv = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "gguf_to_q4nx.py"), "pack",
                               gguf_path, ref], capture_output=True, text=True, env=env)
        check(conv.returncode == 0, "the converter packs the fixture",
              (conv.stderr or conv.stdout)[-300:])
        if conv.returncode != 0:
            return 1

        run = subprocess.run([tool, gguf_path, mine], capture_output=True, text=True)
        check(run.returncode == 0, "the C++ pipeline packs the fixture", (run.stderr or run.stdout)[-300:])
        if run.returncode != 0:
            return 1
        print("     ", run.stdout.strip())

        # --weight-layout b8: the same blobs, a different recorded device layout. The converter writes
        # it and the kernels are built for it, so the packer has to pass it through and record it, not
        # decide it. Same comparison as above, on the second directory.
        b8_ref  = os.path.join(scratch, "ref_b8")
        b8_mine = os.path.join(scratch, "mine_b8")
        conv_b8 = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "gguf_to_q4nx.py"), "pack",
                                  gguf_path, b8_ref, "--weight-layout", "b8"],
                                 capture_output=True, text=True, env=env)
        check(conv_b8.returncode == 0, "the converter packs the fixture with --weight-layout b8",
              (conv_b8.stderr or conv_b8.stdout)[-200:])
        run_b8 = subprocess.run([tool, gguf_path, b8_mine, "--weight-layout", "b8"],
                                capture_output=True, text=True)
        check(run_b8.returncode == 0, "the C++ pipeline packs with --weight-layout b8",
              (run_b8.stderr or run_b8.stdout)[-200:])
        if conv_b8.returncode == 0 and run_b8.returncode == 0:
            a = read_bytes(os.path.join(b8_ref, "config.json"))
            b = read_bytes(os.path.join(b8_mine, "config.json"))
            check(a == b, "the b8 config.json is byte-identical to the converter's")
            check(b'"q4nx_weight_layout": "b8"' in b, "the layer-out flag is recorded, not silently defaulted")

        # --dtype8: tensors whose Q4NX name matches go to Q8 chunks instead of q4_1, except a tensor whose
        # own blocks are already exact at 4 bits (8 bits would only grow it). The converter's own rule, and
        # the only observable difference is bytes -- so this is compared the same way as everything else.
        d8_ref  = os.path.join(scratch, "ref_d8")
        d8_mine = os.path.join(scratch, "mine_d8")
        d8 = "ffn_down|lm_head"
        conv_d8 = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "gguf_to_q4nx.py"), "pack",
                                  gguf_path, d8_ref, "--dtype8", d8],
                                 capture_output=True, text=True, env=env)
        check(conv_d8.returncode == 0, "the converter packs with --dtype8",
              (conv_d8.stderr or conv_d8.stdout)[-200:])
        run_d8 = subprocess.run([tool, gguf_path, d8_mine, "--dtype8", d8], capture_output=True, text=True)
        check(run_d8.returncode == 0, "the C++ pipeline packs with --dtype8",
              (run_d8.stderr or run_d8.stdout)[-200:])
        if conv_d8.returncode == 0 and run_d8.returncode == 0:
            a = read_bytes(os.path.join(d8_ref, "model.q4nx"))
            b = read_bytes(os.path.join(d8_mine, "model.q4nx"))
            check(a == b, "the --dtype8 container is byte-identical to the converter's",
                  f"{len(b)} vs {len(a)} bytes")
            check("Q8" in run_d8.stdout and ", 0 Q8" not in run_d8.stdout,
                  "the summary counts the Q8 chunks it wrote", run_d8.stdout.strip()[-120:])

        # a pattern that only names bf16 tensors must write NO Q8 chunks -- the converter's rule has
        # `kind != "bf16"` in it, and without that conjunct the summary counted chunks that were never
        # written (the container was right, the number was not)
        bf16_ref  = os.path.join(scratch, "ref_bf16")
        bf16_mine = os.path.join(scratch, "mine_bf16")
        conv_bf = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "gguf_to_q4nx.py"), "pack",
                                  gguf_path, bf16_ref, "--dtype8", "embed_tokens|norm"],
                                 capture_output=True, text=True, env=env)
        run_bf = subprocess.run([tool, gguf_path, bf16_mine, "--dtype8", "embed_tokens|norm"],
                                capture_output=True, text=True)
        check(conv_bf.returncode == 0 and run_bf.returncode == 0,
              "both pack the bf16-only pattern", (run_bf.stderr or "")[-160:])
        if conv_bf.returncode == 0 and run_bf.returncode == 0:
            a = read_bytes(os.path.join(bf16_ref, "model.q4nx"))
            b = read_bytes(os.path.join(bf16_mine, "model.q4nx"))
            check(a == b, "the bf16-only pattern's container is byte-identical to the converter's")
            check(", 0 Q8" in run_bf.stdout, "the summary says 0 Q8 when the pattern named only bf16 tensors",
                  run_bf.stdout.strip()[-100:])

        # the subcommand's own argument handling, on the real binary: a review asked for the layout to be
        # refused at argv the way the converter's `choices` does, and a rule that only the tool obeys is a
        # rule the binary does not have
        if binary and os.path.exists(binary):
            bad = subprocess.run([binary, "pack", gguf_path, os.path.join(scratch, "bad"), "--weight-layout",
                                  "b8x"], capture_output=True, text=True)
            check(bad.returncode == 2, "1bit pack refuses --weight-layout b8x with rc 2",
                  f"rc {bad.returncode}: {(bad.stderr or bad.stdout)[-160:]}")
            check("rm or b8" in (bad.stderr + bad.stdout), "the refusal names both layouts",
                  (bad.stderr or bad.stdout)[-160:])
            short = subprocess.run([binary, "pack", gguf_path], capture_output=True, text=True)
            check(short.returncode == 2 and "--weight-layout" in short.stderr,
                  "the missing-positional usage lists --weight-layout too", (short.stderr or "")[-160:])

        # every file the two produced, compared byte for byte
        ref_files  = sorted(os.listdir(ref))
        mine_files = sorted(os.listdir(mine))
        check(ref_files == mine_files, "both wrote the same files",
              f"ref {ref_files} vs mine {mine_files}")
        for name in ref_files:
            a = os.path.join(ref, name)
            b = os.path.join(mine, name)
            if not os.path.exists(b):
                check(False, f"{name} exists in both")
                continue
            da = read_bytes(a)
            db = read_bytes(b)
            where = ""
            if da != db:
                if len(da) != len(db):
                    where = f"{len(db)} bytes vs the converter's {len(da)}"
                else:
                    i = next(k for k in range(len(da)) if da[k] != db[k])
                    where = f"first difference at byte {i}: {db[i]} vs {da[i]}"
            check(da == db, f"{name} is byte-identical to the converter's ({len(da)} bytes)", where)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    print()
    if FAIL:
        print(f"{len(FAIL)} FAILED")
        return 1
    print("all arms passed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
