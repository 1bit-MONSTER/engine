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
"""Replay the per-fork patch stack against a new upstream commit.

A manifest (schema patchstack/v1) partitions the fork delta between a chosen
upstream base and the fork commit into ordered, one-topic patch slices.  Patches
are always regenerated from git; they are not committed to the engine tree.

Commands:
  validate  check that topics cover every changed path exactly once
  export    write regenerated patches (optionally one topic)
  verify    apply the exported stack onto the manifest base and prove
            the resulting tree equals the fork tree
  replay    apply topics one by one onto an upstream commit and report which
            topics are clean, rebased, already landed upstream, or conflicted

Read-only toward upstreams: all work happens in a throwaway detached worktree;
nothing is pushed and no branch in the source repository is moved.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

SCHEMA = "patchstack/v1"
REPORT_SCHEMA = "patchstack-report/v1"
TOPIC_ORDER_RE = re.compile(r"^\d\d-[a-z0-9][a-z0-9._-]*$")


class PatchstackError(RuntimeError):
    pass


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_git(
    repo: pathlib.Path,
    *args: str,
    timeout: float = 600,
    check: bool = True,
    input_text: str | None = None,
) -> subprocess.CompletedProcess:
    cmd = ["git", "-C", str(repo), *args]
    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    proc = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
        input=input_text,
    )
    if check and proc.returncode != 0:
        raise PatchstackError(
            f"git {' '.join(args)} failed (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[-1200:]}"
        )
    return proc


def rev_parse(repo: pathlib.Path, ref: str) -> str:
    proc = run_git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}", check=False)
    if proc.returncode != 0:
        raise PatchstackError(f"cannot resolve {ref!r} in {repo}: {proc.stderr.strip()[-400:]}")
    return proc.stdout.strip().splitlines()[0]


def changed_files(repo: pathlib.Path, base: str, fork: str) -> list[str]:
    proc = run_git(
        repo,
        "diff",
        "--no-renames",
        "--name-only",
        "-z",
        base,
        fork,
        timeout=300,
    )
    return sorted(p for p in proc.stdout.split("\0") if p)


def load_manifest(path: pathlib.Path) -> dict:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PatchstackError(f"cannot read manifest {path}: {exc}") from exc
    if manifest.get("schema") != SCHEMA:
        raise PatchstackError(
            f"{path}: schema must be {SCHEMA!r}, got {manifest.get('schema')!r}"
        )
    for field in ("name", "upstream", "base", "fork", "fork_ref", "topics"):
        if not manifest.get(field):
            raise PatchstackError(f"{path}: missing required field {field!r}")
    topics = manifest["topics"]
    if not isinstance(topics, list) or not topics:
        raise PatchstackError(f"{path}: topics must be a non-empty list")
    seen_ids: set[str] = set()
    seen_files: dict[str, str] = {}
    duplicates: list[str] = []
    for index, topic in enumerate(topics):
        if not isinstance(topic, dict):
            raise PatchstackError(f"{path}: topic #{index} is not an object")
        tid = topic.get("id")
        if not isinstance(tid, str) or not TOPIC_ORDER_RE.match(tid):
            raise PatchstackError(
                f"{path}: topic #{index} id {tid!r} must look like NN-name"
            )
        if tid in seen_ids:
            raise PatchstackError(f"{path}: duplicate topic id {tid!r}")
        seen_ids.add(tid)
        files = topic.get("files")
        if not isinstance(files, list) or not files or not all(isinstance(f, str) and f for f in files):
            raise PatchstackError(f"{path}: topic {tid} needs a non-empty files list")
        for f in files:
            if f in seen_files:
                if seen_files[f] == tid:
                    duplicates.append(f"{f} repeated inside {tid}")
                else:
                    duplicates.append(f"{f} in both {seen_files[f]} and {tid}")
            seen_files[f] = tid
        if "order" in topic and topic["order"] != index + 1:
            raise PatchstackError(
                f"{path}: topic {tid} order {topic['order']} != position {index + 1}"
            )
        if "replay" in topic and not isinstance(topic["replay"], bool):
            raise PatchstackError(f"{path}: topic {tid} replay must be true or false")
    if duplicates:
        raise PatchstackError(f"{path}: duplicate file assignment: " + "; ".join(duplicates[:8]))
    index_by_id = {t["id"]: i for i, t in enumerate(topics)}
    bad_deps: list[str] = []
    for i, topic in enumerate(topics):
        deps = topic.get("deps", [])
        if not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
            raise PatchstackError(f"{path}: topic {topic['id']} deps must be a list of topic ids")
        for dep in deps:
            if dep not in index_by_id:
                bad_deps.append(f"{topic['id']} -> unknown {dep}")
            elif index_by_id[dep] >= i:
                bad_deps.append(f"{topic['id']} -> {dep} is not earlier in order")
    if bad_deps:
        raise PatchstackError(f"{path}: invalid deps: " + "; ".join(bad_deps[:8]))
    return manifest


def _topic_order(manifest: dict) -> list[dict]:
    return list(manifest["topics"])


def validate_manifest(manifest: dict, repo: pathlib.Path) -> dict:
    base = rev_parse(repo, manifest["base"])
    fork = rev_parse(repo, manifest["fork_ref"])
    changed = changed_files(repo, base, fork)
    assigned: list[str] = []
    for topic in _topic_order(manifest):
        assigned.extend(topic["files"])
    changed_set = set(changed)
    assigned_set = set(assigned)
    missing = sorted(changed_set - assigned_set)
    extra = sorted(assigned_set - changed_set)
    duplicates = sorted({f for f in assigned if assigned.count(f) > 1})
    if missing or extra or duplicates:
        detail = []
        if missing:
            detail.append(f"missing {len(missing)}: {missing[:8]}")
        if extra:
            detail.append(f"extra {len(extra)}: {extra[:8]}")
        if duplicates:
            detail.append(f"duplicate {len(duplicates)}: {duplicates[:8]}")
        raise PatchstackError("manifest file coverage failed: " + "; ".join(detail))
    return {
        "repo": str(repo),
        "base": base,
        "fork_ref": fork,
        "changed_files": len(changed),
        "topics": len(manifest["topics"]),
        "files_per_topic": {t["id"]: len(t["files"]) for t in manifest["topics"]},
    }


def patch_path_for(topic: dict, out_dir: pathlib.Path) -> pathlib.Path:
    return out_dir / f"{topic['id']}.patch"


def generate_patch(manifest: dict, repo: pathlib.Path, topic: dict, out_file: pathlib.Path) -> pathlib.Path:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    files = topic["files"]
    # The manifest has explicit file names, so a path-limited diff is exact.
    # --no-renames keeps rename old+new paths in their own topic slices.
    proc = run_git(
        repo,
        "diff",
        "--no-renames",
        "--binary",
        "--full-index",
        manifest["base"],
        manifest["fork_ref"],
        "--",
        *files,
        timeout=900,
    )
    if not proc.stdout:
        raise PatchstackError(f"topic {topic['id']} produced an empty patch")
    out_file.write_text(proc.stdout, encoding="utf-8")
    return out_file


def export_patches(
    manifest: dict,
    repo: pathlib.Path,
    out_dir: pathlib.Path,
    only_topic: str | None = None,
) -> list[dict]:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    exported: list[dict] = []
    topics = _topic_order(manifest)
    if only_topic:
        topics = [t for t in topics if t["id"] == only_topic]
        if not topics:
            raise PatchstackError(f"topic {only_topic!r} not found")
    for topic in topics:
        path = generate_patch(manifest, repo, topic, patch_path_for(topic, out_dir))
        data = path.read_bytes()
        exported.append(
            {
                "id": topic["id"],
                "classification": topic.get("classification", "mixed"),
                "replay": topic.get("replay", True),
                "path": str(path),
                "sha256": hashlib.sha256(data).hexdigest(),
                "patch_id": patch_id_of(data),
                "bytes": len(data),
                "files": len(topic["files"]),
                "deps": topic.get("deps", []),
                "tests": topic.get("tests", []),
            }
        )
    return exported


def make_worktree(repo: pathlib.Path, work_dir: pathlib.Path, ref: str) -> tuple[pathlib.Path, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    tree = work_dir / "tree"
    if tree.exists():
        raise PatchstackError(f"work tree already exists: {tree}")
    sha = rev_parse(repo, ref)
    run_git(repo, "worktree", "add", "--detach", str(tree), sha, timeout=1200)
    return tree, sha


def remove_worktree(repo: pathlib.Path, tree: pathlib.Path) -> None:
    if tree.exists():
        run_git(repo, "worktree", "remove", "--force", str(tree), check=False, timeout=600)
    run_git(repo, "worktree", "prune", check=False, timeout=120)
    if tree.exists():
        shutil.rmtree(tree, ignore_errors=True)


def _apply_args(manifest: dict) -> list[str]:
    args: list[str] = []
    if manifest.get("ignore_whitespace", True):
        args.append("--ignore-whitespace")
    return args


def patch_id_of(patch_bytes: bytes) -> str:
    """Stable git patch-id for a regenerated topic patch (empty if not parseable)."""
    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    proc = subprocess.run(
        ["git", "patch-id", "--stable"],
        input=patch_bytes,
        capture_output=True,
        env=env,
        timeout=120,
    )
    if proc.returncode != 0:
        return ""
    out = proc.stdout.decode("utf-8", "replace").strip().split()
    return out[0] if out else ""


def _error_conflict_files(error_text: str, patch_file: pathlib.Path) -> list[str]:
    """Best-effort conflict paths from git apply stderr, falling back to the patch headers."""
    found: list[str] = []
    patterns = [
        r"patch failed: ([^:\n]+):\d+",
        r"([^\s:]+): patch does not apply",
        r"([^\s:]+): does not exist in index",
    ]
    for pat in patterns:
        for m in re.finditer(pat, error_text):
            path = m.group(1).strip()
            if path.startswith(("a/", "b/")):
                path = path[2:]
            if path not in found:
                found.append(path)
    if not found:
        # The patch is path-sliced; if git apply did not name a file, the
        # header paths are the candidate set.  Keep the report compact.
        try:
            for line in patch_file.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("diff --git "):
                    parts = line.split()
                    if len(parts) >= 4:
                        path = parts[3][2:] if parts[3].startswith("b/") else parts[3]
                        if path not in found:
                            found.append(path)
                if len(found) >= 40:
                    break
        except OSError:
            # Unreadable patch file: report whatever paths we found so far.
            return sorted(found)
    return sorted(found)


def _apply_patch(tree: pathlib.Path, patch_file: pathlib.Path, manifest: dict, *, three_way: bool) -> subprocess.CompletedProcess:
    args = ["apply", "--whitespace=nowarn"]
    args.extend(_apply_args(manifest))
    if three_way:
        args.append("--3way")
        args.append("--index")
    else:
        args.extend(["--index", "--check"])
    if not three_way:
        return run_git(tree, *args, str(patch_file), check=False, timeout=900)
    return run_git(tree, *args, str(patch_file), check=False, timeout=900)


def _has_staged_changes(tree: pathlib.Path) -> bool:
    return run_git(tree, "diff", "--cached", "--quiet", check=False).returncode != 0


def _unmerged_files(tree: pathlib.Path) -> list[str]:
    proc = run_git(tree, "status", "--porcelain=v1", "-z", check=False)
    out: list[str] = []
    for entry in proc.stdout.split("\0"):
        if len(entry) >= 4:
            xy, path = entry[:2], entry[3:]
            if "U" in xy or xy in ("AA", "DD"):
                out.append(path)
    return sorted(out)


def _reset_tree(tree: pathlib.Path) -> None:
    run_git(tree, "reset", "--hard", "HEAD", check=False)
    run_git(tree, "clean", "-fd", check=False)


def _commit_topic(tree: pathlib.Path, topic: dict, status: str) -> dict:
    msg = (
        f"[stack] {topic['id']} ({topic.get('classification', 'mixed')})\n"
        f"Stack-Topic: {topic['id']}\n"
        f"Classification: {topic.get('classification', 'mixed')}\n"
    )
    if topic.get("source_commits"):
        msg += "Source: " + ", ".join(topic["source_commits"]) + "\n"
    if topic.get("tests"):
        msg += "Tests: " + ", ".join(topic["tests"]) + "\n"
    proc = run_git(
        tree,
        "-c",
        "user.name=patchstack",
        "-c",
        "user.email=patchstack@localhost",
        "commit",
        "-m",
        msg,
        check=False,
        timeout=300,
    )
    if proc.returncode != 0:
        raise PatchstackError(
            f"commit for {topic['id']} failed: {(proc.stderr or proc.stdout).strip()[-600:]}"
        )
    head = run_git(tree, "rev-parse", "HEAD").stdout.strip()
    return {"commit": head, "status": status}


def replay(
    manifest: dict,
    repo: pathlib.Path,
    upstream_ref: str,
    work_dir: pathlib.Path,
    *,
    patches_dir: pathlib.Path | None = None,
    fail_fast: bool = False,
) -> dict:
    validate_manifest(manifest, repo)
    if patches_dir is None:
        patches_dir = work_dir / "patches"
    patches_dir = patches_dir.resolve()
    patches_dir.mkdir(parents=True, exist_ok=True)
    tree, upstream_sha = make_worktree(repo, work_dir, upstream_ref)
    report_topics: list[dict] = []
    conflict_seen = False
    try:
        for index, topic in enumerate(_topic_order(manifest), start=1):
            entry = {
                "id": topic["id"],
                "order": index,
                "classification": topic.get("classification", "mixed"),
                "deps": topic.get("deps", []),
                "files": len(topic["files"]),
                "tests": topic.get("tests", []),
                "pr": topic.get("pr", {}),
                "replay": topic.get("replay", True),
                "status": "not-run",
                "conflict_files": [],
                "error": "",
            }
            if topic.get("replay", True) is False:
                entry["status"] = "dropped"
                entry["note"] = topic.get("notes") or "topic marked replay=false (not applied)"
                report_topics.append(entry)
                continue
            if fail_fast and conflict_seen:
                entry["status"] = "blocked"
                entry["error"] = "skipped after earlier conflict (--fail-fast)"
                report_topics.append(entry)
                continue
            patch_file = patch_path_for(topic, patches_dir)
            try:
                generate_patch(manifest, repo, topic, patch_file)
            except PatchstackError as exc:
                entry["status"] = "error"
                entry["error"] = str(exc)
                report_topics.append(entry)
                continue
            patch_bytes = patch_file.read_bytes()
            entry["patch_sha256"] = hashlib.sha256(patch_bytes).hexdigest()
            entry["patch_id"] = patch_id_of(patch_bytes)
            entry["patch_bytes"] = len(patch_bytes)

            # First: is this topic already present in upstream head?  A reverse
            # apply that would succeed means the change is already landed.
            reverse = run_git(
                tree,
                "apply",
                "--reverse",
                "--check",
                "--whitespace=nowarn",
                *_apply_args(manifest),
                str(patch_file),
                check=False,
                timeout=900,
            )
            if reverse.returncode == 0:
                entry["status"] = "landed-upstream"
                report_topics.append(entry)
                continue

            direct = _apply_patch(tree, patch_file, manifest, three_way=False)
            if direct.returncode == 0:
                # --check passed; apply for real to the index/worktree.
                applied = run_git(
                    tree,
                    "apply",
                    "--whitespace=nowarn",
                    *_apply_args(manifest),
                    "--index",
                    str(patch_file),
                    check=False,
                    timeout=900,
                )
                if applied.returncode != 0:
                    entry["status"] = "conflict"
                    err = (applied.stderr or applied.stdout).strip()
                    entry["error"] = err[-800:]
                    entry["conflict_files"] = sorted(
                        set(_unmerged_files(tree)) | set(_error_conflict_files(err, patch_file))
                    )
                    _reset_tree(tree)
                    conflict_seen = True
                    report_topics.append(entry)
                    continue
                if not _has_staged_changes(tree):
                    entry["status"] = "landed-upstream"
                    report_topics.append(entry)
                    continue
                committed = _commit_topic(tree, topic, "clean")
                entry.update(committed)
                entry["status"] = "clean"
                report_topics.append(entry)
                continue

            # Direct apply failed.  Try a three-way apply; this is a rebase
            # onto the new upstream base and may resolve context shifts.
            rebased = _apply_patch(tree, patch_file, manifest, three_way=True)
            if rebased.returncode == 0:
                if not _has_staged_changes(tree):
                    entry["status"] = "landed-upstream"
                    report_topics.append(entry)
                    continue
                committed = _commit_topic(tree, topic, "rebased")
                entry.update(committed)
                entry["status"] = "rebased"
                report_topics.append(entry)
                continue

            entry["status"] = "conflict"
            err = (rebased.stderr or rebased.stdout or direct.stderr or direct.stdout).strip()
            entry["error"] = err[-1200:]
            direct_err = (direct.stderr or direct.stdout).strip()
            entry["conflict_files"] = sorted(
                set(_unmerged_files(tree))
                | set(_error_conflict_files(err, patch_file))
                | set(_error_conflict_files(direct_err, patch_file))
            )
            # Keep the direct error too; it usually names the missing context.
            if direct_err:
                entry["direct_error"] = direct_err[-600:]
            _reset_tree(tree)
            conflict_seen = True
            report_topics.append(entry)
            if fail_fast:
                pass  # remaining topics are marked blocked at the top of the loop
    finally:
        remove_worktree(repo, tree)

    summary = {
        "topics": len(report_topics),
        "clean": sum(1 for t in report_topics if t["status"] == "clean"),
        "rebased": sum(1 for t in report_topics if t["status"] == "rebased"),
        "landed-upstream": sum(1 for t in report_topics if t["status"] == "landed-upstream"),
        "dropped": sum(1 for t in report_topics if t["status"] == "dropped"),
        "conflict": sum(1 for t in report_topics if t["status"] == "conflict"),
        "blocked": sum(1 for t in report_topics if t["status"] == "blocked"),
        "error": sum(1 for t in report_topics if t["status"] == "error"),
    }
    return {
        "schema": REPORT_SCHEMA,
        "generated_at": utc_now(),
        "manifest": manifest["name"],
        "upstream": manifest.get("upstream", ""),
        "fork": manifest.get("fork", ""),
        "base": manifest["base"],
        "fork_ref": manifest["fork_ref"],
        "upstream_ref": upstream_sha,
        "summary": summary,
        "topics": report_topics,
    }


def verify(
    manifest: dict,
    repo: pathlib.Path,
    work_dir: pathlib.Path,
    out_dir: pathlib.Path | None = None,
) -> dict:
    validate_manifest(manifest, repo)
    patches_dir = out_dir if out_dir is not None else work_dir / "patches"
    exported = export_patches(manifest, repo, patches_dir)
    tree, base_sha = make_worktree(repo, work_dir, manifest["base"])
    applied: list[dict] = []
    try:
        for topic, ex in zip(_topic_order(manifest), exported):
            patch_file = pathlib.Path(ex["path"])
            proc = run_git(
                tree,
                "apply",
                "--whitespace=nowarn",
                *_apply_args(manifest),
                "--index",
                str(patch_file),
                check=False,
                timeout=900,
            )
            if proc.returncode != 0:
                raise PatchstackError(
                    f"verify apply failed for {topic['id']}: "
                    f"{(proc.stderr or proc.stdout).strip()[-800:]}"
                )
            applied.append(
                {
                    "id": topic["id"],
                    "sha256": ex["sha256"],
                    "patch_id": ex.get("patch_id", ""),
                    "bytes": ex["bytes"],
                }
            )
        index_tree = run_git(tree, "write-tree").stdout.strip()
        fork_tree = run_git(repo, "rev-parse", f"{manifest['fork_ref']}^{{tree}}").stdout.strip()
        diff = run_git(tree, "diff", "--exit-code", "--stat", manifest["fork_ref"], check=False, timeout=600)
        if index_tree != fork_tree or diff.returncode != 0:
            raise PatchstackError(
                f"tree proof failed: index {index_tree} vs fork {fork_tree}; "
                f"diff rc={diff.returncode} {(diff.stderr or diff.stdout).strip()[-500:]}"
            )
        return {
            "schema": "patchstack-verify/v1",
            "generated_at": utc_now(),
            "manifest": manifest["name"],
            "base": base_sha,
            "fork_ref": manifest["fork_ref"],
            "fork_tree": fork_tree,
            "index_tree": index_tree,
            "tree_equal": True,
            "patches": applied,
        }
    finally:
        remove_worktree(repo, tree)


def write_reports(report: dict, json_path: pathlib.Path | None, md_path: pathlib.Path | None) -> None:
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        s = report["summary"]
        lines = [
            f"# Patch stack replay — {report['manifest']}",
            "",
            f"Generated: {report['generated_at']}",
            f"Upstream ref: `{report['upstream_ref']}`",
            f"Base: `{report['base']}`  ·  Fork ref: `{report['fork_ref']}`",
            "",
            f"**Summary:** topics={s['topics']} clean={s['clean']} rebased={s['rebased']} "
            f"landed-upstream={s['landed-upstream']} dropped={s['dropped']} conflict={s['conflict']} "
            f"blocked={s['blocked']} error={s['error']}",
            "",
            "| # | topic | class | status | files | conflict files | notes |",
            "|---:|---|---|---|---:|---|---|",
        ]
        for t in report["topics"]:
            cf = "<br>".join(t.get("conflict_files", [])[:12])
            if len(t.get("conflict_files", [])) > 12:
                cf += f" (+{len(t['conflict_files']) - 12})"
            note_src = t.get("error") or t.get("note") or ""
            note = note_src.splitlines()[0][:160] if note_src else ""
            lines.append(
                f"| {t['order']} | `{t['id']}` | {t['classification']} | "
                f"**{t['status']}** | {t['files']} | {cf} | {note} |"
            )
        lines.append("")
        md_path.write_text("\n".join(lines), encoding="utf-8")


def cmd_validate(args: argparse.Namespace) -> int:
    manifest = load_manifest(pathlib.Path(args.manifest))
    result = validate_manifest(manifest, pathlib.Path(args.repo))
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(
            f"OK {manifest['name']}: {result['topics']} topics cover "
            f"{result['changed_files']} changed files"
        )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    manifest = load_manifest(pathlib.Path(args.manifest))
    validate_manifest(manifest, pathlib.Path(args.repo))
    exported = export_patches(
        manifest,
        pathlib.Path(args.repo),
        pathlib.Path(args.out),
        only_topic=args.topic,
    )
    if args.json:
        print(json.dumps(exported, indent=2))
    else:
        for ex in exported:
            print(f"{ex['id']}: {ex['files']} files, {ex['bytes']} B, sha256={ex['sha256']}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    manifest = load_manifest(pathlib.Path(args.manifest))
    work_dir = pathlib.Path(args.work_dir).resolve()
    out_dir = pathlib.Path(args.out).resolve() if args.out else None
    report = verify(manifest, pathlib.Path(args.repo), work_dir, out_dir)
    print(json.dumps(report, indent=2))
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    manifest = load_manifest(pathlib.Path(args.manifest))
    work_dir = pathlib.Path(args.work_dir).resolve()
    patches_dir = pathlib.Path(args.patches_dir).resolve() if args.patches_dir else None
    report = replay(
        manifest,
        pathlib.Path(args.repo),
        args.upstream_ref,
        work_dir,
        patches_dir=patches_dir,
        fail_fast=args.fail_fast,
    )
    write_reports(
        report,
        pathlib.Path(args.report_json) if args.report_json else None,
        pathlib.Path(args.report_md) if args.report_md else None,
    )
    s = report["summary"]
    print(
        f"replay {manifest['name']} @ {report['upstream_ref']}: "
        f"clean={s['clean']} rebased={s['rebased']} landed={s['landed-upstream']} "
        f"dropped={s['dropped']} conflict={s['conflict']} blocked={s['blocked']} error={s['error']}"
    )
    if args.fail_on_conflict and (s["conflict"] or s["blocked"] or s["error"]):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("validate", help="validate manifest file coverage")
    v.add_argument("--manifest", required=True)
    v.add_argument("--repo", required=True)
    v.add_argument("--json", action="store_true")
    v.set_defaults(func=cmd_validate)

    e = sub.add_parser("export", help="write regenerated topic patches")
    e.add_argument("--manifest", required=True)
    e.add_argument("--repo", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--topic", help="export only one topic id")
    e.add_argument("--json", action="store_true")
    e.set_defaults(func=cmd_export)

    f = sub.add_parser("verify", help="prove exported stack tree == fork tree")
    f.add_argument("--manifest", required=True)
    f.add_argument("--repo", required=True)
    f.add_argument("--work-dir", required=True)
    f.add_argument("--out", help="optional directory to keep regenerated patches")
    f.set_defaults(func=cmd_verify)

    r = sub.add_parser("replay", help="replay topics onto upstream HEAD")
    r.add_argument("--manifest", required=True)
    r.add_argument("--repo", required=True)
    r.add_argument("--upstream-ref", required=True)
    r.add_argument("--work-dir", required=True)
    r.add_argument("--patches-dir", help="optional directory to keep regenerated patches")
    r.add_argument("--report-json")
    r.add_argument("--report-md")
    r.add_argument("--fail-fast", action="store_true")
    r.add_argument(
        "--fail-on-conflict",
        action="store_true",
        help="exit 1 when any topic conflicts, is blocked, or errors (default: rc 0 = report written)",
    )
    r.set_defaults(func=cmd_replay)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except PatchstackError as exc:
        print(f"patchstack: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
