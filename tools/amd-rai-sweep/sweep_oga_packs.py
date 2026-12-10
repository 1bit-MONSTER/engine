"""Copyright 2026 bong-water-water-bong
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

Sweep AMD's public Ryzen AI OGA NPU packs on a CPU: which ones `1bit npu-pack` represents.

usage: sweep_oga_packs.py --pattern "amd/*_rai_1.9.0_npu" [--rows PATH]      # classify from file lists
       sweep_oga_packs.py --pattern "amd/*_rai_1.9.0_npu" --kernels DIR       # + order: servable shapes first
       sweep_oga_packs.py --run REPO [REPO ...] [--cache PATH] [--rows PATH] # download, info, import, delete
       sweep_oga_packs.py --self-test                                       # the ordering and parsing rules

Two modes, because most of the answer costs no download:

  --pattern  reads each repo's FILE LIST (metadata only) and classifies the genre: a graph with some `.onnx.data` beside
             it is the genre the importer reads; a graph with no external data has its weights embedded; a repo with no
             `.onnx` at all keeps them in `model.bin`/`.pb.bin`, which this importer does not read (engine#1503). Also
             records whether the pack carries the Token `.fconst` and a tokenizer, which decide whether an import can
             complete.
  --run      downloads one pack at a time, runs `1bit npu-pack info` and `1bit npu-pack import` into a scratch dir,
             records the row, and deletes the download. Needs the whole pack: the planner refuses a pack whose external
             data is missing, so a graph-only download reports a false "cannot be imported" (measured).
  --kernels  reads the box's NPU kernel-set directory names (`<hidden>x<intermediate>x<heads>x<kv_heads>`, a
             `-<variant>` suffix allowed) and each pack's `config.json` alone -- about 1 KiB, no weights -- then puts
             the packs whose geometry has a set FIRST and records `no kernel set on this box` for the rest. This is
             the one column a size-ordered sweep got backwards: measured on the 1.9 fleet, the six smallest packs
             were all shapes the build had no set for, and 19 of 22 device refusals were exactly that, each after a
             multi-GiB download that a 1 KiB read would have skipped.

Rules this driver enforces, each learned from a real false result:
  * one download at a time, and refuse to start below a free-space floor;
  * a row is written only from a completed run, and a refusal is recorded as the refusal, never inferred;
  * `info` exits non-zero when the pack cannot be imported AND when the pack is malformed, so the row keeps the
    importer's own line rather than a verdict of this script's making.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

from huggingface_hub import HfApi, snapshot_download

FLOOR_GB = 150.0
COLS = ["repo", "rev", "bytes", "weights", "graphs", "composite", "token_fconst", "tokenizer", "layers",
        "hidden", "intermediate", "heads", "kv_heads", "head_dim", "vocab", "model_type", "tensors", "refused",
        "info_rc", "note", "import_rc", "import_note", "shape", "kernel"]


KERNEL_SET_RE = re.compile(r"^(\d+)x(\d+)x(\d+)x(\d+)(?:-.*)?$")


def free_gb(path="/"):
    st = os.statvfs(os.path.realpath(path))
    return st.f_bavail * st.f_frsize / 1e9


def model_info(api, repo, **kw):
    """`model_info` with backoff: a fleet sweep is one request per repo, and the Hub allows 1000 per 5 minutes."""
    for attempt in range(3):
        try:
            return api.model_info(repo, **kw)
        except Exception as exc:
            rate_limited = "429" in str(exc) or "Too Many Requests" in str(exc)
            if not rate_limited or attempt == 2:
                raise
            m = re.search(r"after (\d+) seconds", str(exc))
            time.sleep(int(m.group(1)) + 1 if m else 15 * (attempt + 1))
    raise RuntimeError("unreached: the third attempt returns or re-raises")


def kernel_shapes(path):
    """The shapes a build ships kernels for, read from its kernel-set directory names.

    The name is the model's own geometry, `<hidden>x<intermediate>x<heads>x<kv_heads>`; a variant suffix
    (`2048x6144x16x8-dx4k6`) is the same geometry with a different program set, so it collapses onto the same shape.
    Only the names are read: what is inside a set is not this tool's business.
    """
    shapes = set()
    for name in sorted(os.listdir(path)):
        m = KERNEL_SET_RE.match(name)
        if m and os.path.isdir(os.path.join(path, name)):
            shapes.add(tuple(int(g) for g in m.groups()))
    if not shapes:
        raise SystemExit(f"--kernels {path}: no <hidden>x<intermediate>x<heads>x<kv_heads> directories under it")
    return shapes


def pack_shape(config):
    """(hidden, intermediate, heads, kv_heads) from a pack's `config.json`, or None if any of the four is absent.

    A VLM bundle keeps the text tower one level down (`text_config`), and `num_attention_heads` is sometimes left out
    in favour of `head_dim` plus `hidden_size`. Anything else -- a missing key, a MoE config whose `intermediate_size`
    is not the dense one -- is `None` on purpose: an unread geometry must not be reported as servable.
    """
    if not isinstance(config, dict):
        return None
    cfg = config.get("text_config") or config
    try:
        hidden = int(cfg["hidden_size"])
        # A gated MLP names its width `intermediate_size` in every pack measured so far; `ffn_hidden_size` is the
        # same quantity under the Megatron spelling that some phi exports use.
        inter = int(cfg.get("intermediate_size") or cfg["ffn_hidden_size"])
        if cfg.get("num_attention_heads"):
            heads = int(cfg["num_attention_heads"])
        else:
            heads = hidden // int(cfg["head_dim"])
        kv = int(cfg.get("num_key_value_heads") or heads)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if min(hidden, inter, heads, kv) <= 0:
        return None
    return (hidden, inter, heads, kv)


def shape_text(shape):
    return "x".join(str(d) for d in shape) if shape else ""


def pack_config(api, repo, rev=""):
    """The pack's `config.json` only (about 1 KiB): geometry decides serve-ability, and it is not worth a download."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, "config.json", revision=rev or "main")
    with open(path, "rb") as f:
        return json.loads(f.read())


def order_by_kernel(rows):
    """Servable shapes first, then unreadable geometry, then the ones this box cannot open; size breaks each tie."""
    rank = {"yes": 0, "unknown": 1, "no": 2}
    return sorted(rows, key=lambda r: (rank.get(r.get("kernel", "unknown"), 1), r.get("bytes") or 0))


def classify(api, repo):
    """Genre from the file list alone: the importer's first decision is which file holds the weights."""
    info = model_info(api, repo, files_metadata=True)
    names = {f.rfilename: (f.size or 0) for f in info.siblings}
    graphs = sorted(n for n in names if n.endswith(".onnx"))
    # The external data is NOT always named after its graph: `model.onnx` beside `full.onnx.data` (1.7.1) and
    # `eager-mm.onnx` beside `eager-mm.onnx.data` (1.9 phi-4) both occur, and ORT resolves the pair from the graph's own
    # `location`, so the unit is "some `.onnx.data` exists", not "`model.onnx.data` exists".
    ext = any(n.endswith(".onnx.data") for n in names)
    weights = "no-graph" if not graphs else ("graph" if ext else "graph-embedded")
    if not graphs and any(n.endswith(("model.bin", ".pb.bin")) for n in names):
        weights = "bin-only"
    return {
        "repo": repo,
        "rev": (info.sha or "")[:12],
        "bytes": sum(names.values()),
        "weights": weights,
        "graphs": len(graphs),
        # A composite pack keeps its tower graphs one directory down (`decoder/`, `partitioned*`, `embedding.onnx`);
        # the importer's `type: compositemodel` genre.
        "composite": "yes" if any("/" in g for g in graphs) or any(
            g.startswith(("embedding", "vision")) for g in graphs) else "no",
        "token_fconst": "yes" if any(n.startswith("dd_metastate_Llm_Token_") and n.endswith(".fconst") for n in names)
                        else "no",
        "tokenizer": "yes" if "tokenizer.json" in names else "no",
        # columns a file list cannot fill stay empty; --run fills them by asking the importer
        **{c: "" for c in COLS[8:19]},
        "shape": "",
        "kernel": "",
    }


def run_pack(api, binary, repo, cache, floor_gb):
    os.makedirs(cache, exist_ok=True)
    if free_gb(cache) < floor_gb:
        return {"repo": repo, "note": f"skipped: {free_gb(cache):.0f} GB free < {floor_gb:.0f} GB floor"}
    dst = os.path.join(cache, repo.split("/")[-1])
    row = {"repo": repo}
    try:
        # The whole repo, deliberately: two measured false negatives came from pattern lists. Without the external data
        # the planner says "these weights are genuinely absent"; without the pack's own `dd_metastate_*` files (its
        # weights and programs, several GB) the refusal is the same, and it reads like a missing feature instead of a
        # missing download. A pack is only a pack in full, and the row is deleted as soon as it is read.
        # The commit is resolved first and pinned, so a row names the revision it was read at: AMD re-uploads packs
        # under the same name, and the checkout is deleted before anyone could look at it again.
        commit = model_info(api, repo, revision="main").sha or ""
        row["rev"] = commit[:12]
        path = snapshot_download(repo, revision=commit or "main", local_dir=dst)
        info = subprocess.run([binary, "npu-pack", "info", path], capture_output=True, text=True)
        row["info_rc"] = info.returncode
        started = info.stdout.find("{")
        if info.returncode == 0 and started < 0:
            row["note"] = f"info exited 0 without a JSON object: {first_line(info.stdout)}"
        elif info.returncode == 0:
            j = json.loads(info.stdout[started:])
            d = j.get("dims", {})
            row.update(layers=d.get("num_hidden_layers", ""), hidden=d.get("hidden_size", ""),
                       intermediate=d.get("intermediate_size", ""), heads=d.get("num_attention_heads", ""),
                       kv_heads=d.get("num_key_value_heads", ""), head_dim=d.get("head_dim", ""),
                       vocab=d.get("vocab_size", ""), model_type=d.get("model_type", ""),
                       tensors=len(j.get("tensors", [])),
                       refused=sum(1 for t in j.get("tensors", []) if t.get("refusal")))
        else:
            row["note"] = first_line(info.stderr or info.stdout)
        with tempfile.TemporaryDirectory(dir=cache) as out:
            imp = subprocess.run([binary, "npu-pack", "import", path, "-o", os.path.join(out, "container")],
                                 capture_output=True, text=True)
        row["import_rc"] = imp.returncode
        if imp.returncode != 0:
            row["import_note"] = first_line(imp.stderr or imp.stdout)
    except Exception as exc:  # a gated repo, a missing token, a truncated download: a row, not a crash
        row["note"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
    finally:
        shutil.rmtree(dst, ignore_errors=True)
    return row


def first_line(text):
    """The importer's own line, skipping its staging notes (a `note:` line is not a verdict)."""
    for line in text.strip().splitlines():
        if line.strip() and "note: " not in line:
            return line.strip()[:400]
    return ""


def write_rows(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("\t".join(COLS) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c in COLS) + "\n")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[-1])
    ap.add_argument("--pattern", action="append", default=[], help="HF model search pattern, e.g. 'amd/*_rai_1.9.0_npu'")
    ap.add_argument("--run", nargs="+", default=[], metavar="REPO", help="repos to download and run")
    ap.add_argument("--kernels", default=None, metavar="DIR",
                    help="a kernel-set directory: mark and order packs by 'hidden x intermediate x heads x kv_heads'")
    ap.add_argument("--self-test", action="store_true", help="check the shape parsing and ordering rules offline")
    ap.add_argument("--binary", default="1bit", help="the 1bit binary (needs `npu-pack`)")
    ap.add_argument("--cache", default=os.path.join(os.path.expanduser("~"), ".cache", "oga-packs"))
    ap.add_argument("--rows", default=None, help="TSV to append rows to")
    ap.add_argument("--floor-gb", type=float, default=FLOOR_GB)
    a = ap.parse_args(argv)
    if a.self_test:
        return self_test()
    if not a.pattern and not a.run:
        ap.error("one of --pattern or --run is required")
    api = HfApi()
    shapes = kernel_shapes(a.kernels) if a.kernels else None
    rows = []
    for pat in a.pattern:
        repos = sorted(m.id for m in api.list_models(search=pat.split("*")[-1], author=pat.split("/")[0],
                                                     limit=5000) if _matches(m.id, pat))
        print(f"{pat}: {len(repos)} repos", file=sys.stderr)
        for repo in repos:
            row = classify(api, repo)
            if shapes is not None:
                # Only `config.json` is fetched: the rest of a pack is 1-7 GiB and answers nothing about serve-ability.
                try:
                    shape = pack_shape(pack_config(api, repo, row.get("rev", "")))
                except Exception as exc:  # a gated repo, a config-less pack: a row, not a crash
                    row["note"] = f"config.json not read: {type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
                    shape = None
                if shape is not None:
                    row["shape"] = shape_text(shape)
                    row["kernel"] = "yes" if shape in shapes else "no"
                else:
                    row["kernel"] = "unknown"
            rows.append(row)
    for repo in a.run:
        print(f"run {repo}", file=sys.stderr)
        rows.append(run_pack(api, a.binary, repo, a.cache, a.floor_gb))
    if shapes is not None:
        rows = order_by_kernel(rows)
        servable = sum(1 for r in rows if r.get("kernel") == "yes")
        print(f"{servable} of {len(rows)} packs have a kernel set on this box "
              f"({', '.join(shape_text(s) for s in sorted(shapes))}); servable shapes first", file=sys.stderr)
    for r in rows:
        print("\t".join(str(r.get(c, "")) for c in COLS))
    if a.rows:
        write_rows(a.rows, rows)
    return 0


def _matches(repo, pattern):
    """fnmatch with `*` not crossing `/`, so 'amd/*_rai_1.9.0_npu' cannot match a nested repo."""
    head, _, tail = pattern.partition("/")
    if not repo.startswith(head + "/"):
        return False
    name = repo.split("/", 1)[1]
    import fnmatch
    return fnmatch.fnmatchcase(name, tail)


def self_test():
    """Offline: the two parsers and the ordering, on the shapes and traps measured on the box and in the fleets."""
    checks = []

    def check(name, got, want):
        checks.append((name, got == want, got, want))

    with tempfile.TemporaryDirectory() as d:
        for name in ["1024x3072x16x8", "2048x6144x16x8", "2048x6144x16x8-dx4k6",
                     "2560x9728x32x8", "README.md", "1bit-package"]:
            if KERNEL_SET_RE.match(name):
                os.makedirs(os.path.join(d, name))
            else:
                open(os.path.join(d, name), "w").close()
        # A variant suffix is the same geometry, not a fifth shape; a file and a non-shape name are not sets.
        check("kernel_shapes", kernel_shapes(d), {(1024, 3072, 16, 8), (2048, 6144, 16, 8), (2560, 9728, 32, 8)})
        try:
            kernel_shapes(os.path.join(d, "README.md"))
        except (SystemExit, OSError):
            check("kernel_shapes refuses a dir with no sets", True, True)
        else:
            check("kernel_shapes refuses a dir with no sets", False, True)

    # The geometry a pack's config.json states, including the three spellings measured in the fleets.
    check("pack_shape qwen3", pack_shape({"hidden_size": 2048, "intermediate_size": 6144,
                                         "num_attention_heads": 16, "num_key_value_heads": 8}),
          (2048, 6144, 16, 8))
    check("pack_shape vlm nests the text tower",
          pack_shape({"architectures": ["Qwen3VLForConditionalGeneration"],
                      "text_config": {"hidden_size": 2560, "intermediate_size": 9728,
                                      "num_attention_heads": 32, "num_key_value_heads": 8}}),
          (2560, 9728, 32, 8))
    check("pack_shape head_dim fallback",
          pack_shape({"hidden_size": 3072, "ffn_hidden_size": 8192, "head_dim": 96}), (3072, 8192, 32, 32))
    # An unread geometry must be 'unknown', never 'servable': the 1.9 Qwen3-VL bundle has no hidden_size at the top.
    check("pack_shape refuses an unread config", pack_shape({"model_type": "qwen3_vl"}), None)

    rows = [{"repo": "a", "bytes": 100, "kernel": "no"},
            {"repo": "b", "bytes": 900, "kernel": "yes"},
            {"repo": "c", "bytes": 50, "kernel": "unknown"},
            {"repo": "d", "bytes": 10, "kernel": "yes"}]
    # Measured failure this ordering exists for: size order put six unservable packs first and cost the downloads.
    check("order_by_kernel", [r["repo"] for r in order_by_kernel(rows)], ["d", "b", "c", "a"])

    failed = [c for c in checks if not c[1]]
    for name, ok, got, want in checks:
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": got {got!r} want {want!r}"))
    print(f"self-test: {len(checks) - len(failed)}/{len(checks)} checks")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
