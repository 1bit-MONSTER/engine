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
"""Nightly upstream canary for our llama.cpp and Lemonade forks.

For each fork, this reads the pinned gitlink from the engine repo and fetches
the fork commit and the newest upstream commit into a throwaway repository.
When the engine ref carries a patch-stack manifest
(tools/patchstack/manifests/{lemonade,llama.cpp}.json), it replays the manifest
topics in order onto upstream HEAD (clean / fuzz / empty / conflict, continuing
past conflicts), then builds and runs the CPU-side checks on the accumulated
tree.  If any topic conflicts, it does not build the partial newest tree: it
replays the full last-known-good topic set on the manifest base (the tree-proven
fork_ref tree), builds/tests that, and names the newest-upstream conflict topics
as the gap.  The plain fork merge is measured only as one conflict-count summary
line; without a manifest it remains the fallback.  The checks are:

  llama.cpp: CPU build + ctest, HRX build (compile/link only, no device tests)
  Lemonade:  cpp-ci build + `ctest -L '^cpp-ci$'` unit tests

It NEVER changes a pin, NEVER pushes to an upstream and NEVER opens an issue
upstream.  It fetches upstream read-only, writes one dated report
(~/briefs/canary/YYYY-MM-DD.md), one machine-readable status line
(~/briefs/canary/STATUS.md), and on failure one line in ~/fleet/BACKLOG.md.
All build/test trees are throwaway and removed before exit unless --keep-work.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import fcntl
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

LLAMA_FORK_URL = "https://github.com/1bit-MONSTER/llama.cpp.git"
LLAMA_UPSTREAM_URL = "https://github.com/ggml-org/llama.cpp.git"
LEMONADE_FORK_URL = "https://github.com/1bit-MONSTER/lemonade.git"
LEMONADE_UPSTREAM_URL = "https://github.com/lemonade-sdk/lemonade.git"
HRX_FORK_URL = "https://github.com/1bit-MONSTER/hrx-system.git"
DEFAULT_DATA_FLOOR_GB = 150
DEFAULT_DISK_HEADROOM_GB = 6


class CanaryError(RuntimeError):
    pass


def utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def utc_stamp(t: _dt.datetime | None = None) -> str:
    t = t or utc_now()
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def disk_free_gb(path: pathlib.Path) -> float:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free / (1024 ** 3)
    except OSError:
        return -1.0


def data_floor_path(work_dir: pathlib.Path) -> pathlib.Path:
    # The operator's floor is on /data, but a work dir on another filesystem
    # must also be measured where it lives.
    try:
        work_dir.resolve().relative_to(pathlib.Path("/data").resolve())
        return pathlib.Path("/data")
    except ValueError:
        return work_dir


def git(repo: pathlib.Path, *args: str, timeout: float = 120, check: bool = True) -> subprocess.CompletedProcess:
    cmd = ["git", "-C", str(repo), *args]
    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, env=env)
    if check and proc.returncode != 0:
        raise CanaryError(
            f"git {' '.join(args)} failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[-800:]}"
        )
    return proc


def git_out(repo: pathlib.Path, *args: str, timeout: float = 120) -> str:
    return git(repo, *args, timeout=timeout).stdout.strip()


def git_ok(repo: pathlib.Path, *args: str, timeout: float = 120) -> bool:
    return git(repo, *args, timeout=timeout, check=False).returncode == 0


def run_logged(
    cmd: list[str],
    log_path: pathlib.Path,
    *,
    cwd: pathlib.Path | None = None,
    timeout: float = 600,
    env: dict[str, str] | None = None,
) -> dict:
    """Run a command with stdout/stderr in log_path; return rc, elapsed, tail.

    The child starts its own process group so a timeout kills cmake's ninja
    descendants too, not just the direct child.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        log.write(f"\n$ ({utc_stamp()}) {' '.join(cmd)}\n")
        log.flush()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd) if cwd else None,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            log.write(f"\n[canary] command not found: {exc}\n")
            rc = 127
        else:
            try:
                rc = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                log.write(f"\n[canary] TIMEOUT after {timeout}s: killing process group {proc.pid}\n")
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    # the process exited between timeout and killpg
                    pass
                proc.wait()
                rc = 124
    elapsed = round(time.monotonic() - start, 1)
    tail = tail_lines(log_path, 25)
    return {"rc": rc, "elapsed": elapsed, "log": str(log_path), "tail": tail}


def tail_lines(path: pathlib.Path, n: int = 25) -> list[str]:
    try:
        data = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [line[:240] for line in data[-n:]]


def parse_unmerged(repo: pathlib.Path) -> list[tuple[str, str]]:
    out = git_out(repo, "status", "--porcelain=v1", "-z")
    conflicts: list[tuple[str, str]] = []
    for entry in out.split("\0"):
        if not entry:
            continue
        if len(entry) < 4:
            continue
        xy, path = entry[:2], entry[3:]
        if "U" in xy or xy in ("AA", "DD"):
            conflicts.append((xy, path))
    return sorted(conflicts, key=lambda item: item[1])


def fetch_fork_and_upstream(
    repo: pathlib.Path,
    *,
    fork_url: str,
    upstream_url: str,
    fork_sha: str,
    fork_branch: str | None,
    upstream_ref: str,
    timeout: float,
) -> dict:
    repo.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        git(repo, "init", "-q")
    for name, url in (("fork", fork_url), ("upstream", upstream_url)):
        if not git_ok(repo, "remote", "get-url", name):
            git(repo, "remote", "add", name, url)
    # Fetch upstream newest read-only.  blob:none keeps the per-night network
    # cost small; Git fetches the blobs the checkout needs on demand.
    up_refspec = f"+{upstream_ref}:refs/canary/upstream"
    git(repo, "fetch", "--no-tags", "--filter=blob:none", "upstream", up_refspec, timeout=timeout)
    upstream_sha = git_out(repo, "rev-parse", "refs/canary/upstream")
    try:
        git(repo, "fetch", "--no-tags", "--filter=blob:none", "fork", f"{fork_sha}:refs/canary/fork", timeout=timeout)
    except CanaryError:
        if not fork_branch:
            raise
        git(repo, "fetch", "--no-tags", "--filter=blob:none", "fork", f"+{fork_branch}:refs/canary/fork", timeout=timeout)
    actual_fork = git_out(repo, "rev-parse", "refs/canary/fork")
    if actual_fork != fork_sha:
        # A branch fetch may have moved past the engine's pin: resolve the pin
        # explicitly from the fetched history so the report names the pin.
        if not git_ok(repo, "merge-base", "--is-ancestor", fork_sha, actual_fork):
            raise CanaryError(f"fork pin {fork_sha} is not reachable from fetched {fork_branch} ({actual_fork})")
        git(repo, "update-ref", "refs/canary/fork", fork_sha)
    git(repo, "checkout", "-q", "--detach", "refs/canary/upstream", timeout=timeout)
    return {"upstream_sha": upstream_sha, "fork_sha": fork_sha}


def collect_delta(repo: pathlib.Path, upstream_sha: str, fork_sha: str) -> dict:
    base_proc = git(repo, "merge-base", fork_sha, upstream_sha, check=False)
    if base_proc.returncode != 0 or not base_proc.stdout.strip():
        raise CanaryError("no merge base between fork pin and upstream newest (unrelated histories?)")
    base = base_proc.stdout.strip().splitlines()[0]
    delta_commits = int(git_out(repo, "rev-list", "--count", f"{base}..{fork_sha}"))
    patched_files = [
        p for p in git_out(repo, "diff", "--name-only", base, fork_sha).splitlines() if p.strip()
    ]
    upstream_commits: list[tuple[str, str, str]] = []
    if patched_files:
        fmt = "%H%x1f%ci%x1f%s"
        out = git_out(
            repo,
            "log",
            f"--format={fmt}",
            f"{base}..{upstream_sha}",
            "--",
            *patched_files,
            timeout=180,
        )
        for line in out.splitlines():
            parts = line.split("\x1f", 2)
            if len(parts) == 3:
                upstream_commits.append((parts[0], parts[1], parts[2]))
    return {
        "merge_base": base,
        "delta_commits": delta_commits,
        "patched_files": patched_files,
        "new_upstream_commits": upstream_commits,
    }


def merge_fork_on_upstream(repo: pathlib.Path, log: pathlib.Path, timeout: float) -> dict:
    cmd = [
        "git",
        "-C",
        str(repo),
        "-c",
        "user.name=nightly-canary",
        "-c",
        "user.email=nightly-canary@localhost",
        "merge",
        "--no-ff",
        "--no-edit",
        "refs/canary/fork",
    ]
    result = run_logged(cmd, log, timeout=timeout)
    if result["rc"] == 0:
        return {"clean": True, "merged_sha": git_out(repo, "rev-parse", "HEAD"), "conflicts": [], "log": result}
    conflicts = parse_unmerged(repo)
    if git_ok(repo, "rev-parse", "-q", "--verify", "MERGE_HEAD"):
        git(repo, "merge", "--abort", check=False)
    return {"clean": False, "merged_sha": None, "conflicts": conflicts, "log": result}


def parse_junit(path: pathlib.Path) -> dict:
    summary = {"total": 0, "failed": [], "skipped": [], "passed": 0}
    if not path.exists():
        return summary
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return summary
    for tc in root.iter("testcase"):
        summary["total"] += 1
        name = tc.get("name") or tc.get("classname") or "?"
        failed = tc.find("failure") is not None or tc.find("error") is not None
        skipped = tc.find("skipped") is not None
        if failed:
            summary["failed"].append(name)
        elif skipped:
            summary["skipped"].append(name)
        else:
            summary["passed"] += 1
    return summary


def ctest_counts_from_log(log: pathlib.Path) -> tuple[str, list[str]]:
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
    m = re.search(r"^\s*(\d+% tests passed, \d+ tests failed out of \d+.*)$", text, re.MULTILINE)
    summary = m.group(1).strip() if m else "no ctest summary line found"
    failed = re.findall(
        r"^\s*\d+ - (\S+) \((Failed|SEGFAULT|Subprocess aborted|Timeout|[A-Z][^)]*)\)(?:[ \t]+.*)?$",
        text,
        re.MULTILINE,
    )
    names = []
    for name, _reason in failed:
        if name not in names:
            names.append(name)
    return summary, names


def ccache_flags() -> list[str]:
    if shutil.which("ccache"):
        return ["-DCMAKE_C_COMPILER_LAUNCHER=ccache", "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache"]
    return []


def cmake_env(work_root: pathlib.Path) -> dict[str, str]:
    env = dict(os.environ)
    if shutil.which("ccache"):
        env.setdefault("CCACHE_BASEDIR", str(work_root))
        env.setdefault("CCACHE_NOHASHDIR", "1")
    env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "4")
    return env


def read_known_fail_names(engine_repo: pathlib.Path, engine_ref: str) -> set[str]:
    """Read the engine's fork ctest baseline (names before the first whitespace/#).

    The canary's llama CPU build runs the same fork tests as the engine's HRX
    build; the rows already baselined there are known debt, not a new upstream
    break. A new upstream failure is anything not in this set.
    """
    try:
        text = git_out(engine_repo, "show", f"{engine_ref}:tools/ci/ctest_known_fail.txt")
    except CanaryError:
        return set()
    names: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        names.add(stripped.split()[0])
    return names


def classify_failures(failed: list[str], known: set[str]) -> tuple[list[str], list[str]]:
    new = [name for name in failed if name not in known]
    known_hit = [name for name in failed if name in known]
    return new, known_hit


def build_llama_cpu(
    repo: pathlib.Path,
    work: pathlib.Path,
    logs: pathlib.Path,
    jobs: int,
    timeout: float,
    known_failures: set[str] | None = None,
) -> dict:
    out: dict = {
        "configure_rc": None,
        "build_rc": None,
        "tests_rc": None,
        "test_summary": "",
        "failed": [],
        "known_failed": [],
        "error": None,
    }
    known = known_failures or set()
    build = work / "llama-cpu"
    cfg_log = logs / "llama-cpu-configure.log"
    cmd = [
        "cmake",
        "-S",
        str(repo),
        "-B",
        str(build),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_TESTS=ON",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_CURL=OFF",
        "-DGGML_HRX=OFF",
        "-DGGML_NATIVE=OFF",
        "-DPython3_EXECUTABLE=/usr/bin/python3",
        *ccache_flags(),
    ]
    res = run_logged(cmd, cfg_log, timeout=600, env=cmake_env(work))
    out["configure_rc"] = res["rc"]
    if res["rc"] != 0:
        out["error"] = "configure failed: " + " | ".join(res["tail"][-6:])
        return out
    build_log = logs / "llama-cpu-build.log"
    res = run_logged(
        ["cmake", "--build", str(build), "-j", str(jobs)],
        build_log,
        timeout=timeout,
        env=cmake_env(work),
    )
    out["build_rc"] = res["rc"]
    if res["rc"] != 0:
        out["error"] = "build failed: " + " | ".join(res["tail"][-6:])
        return out
    ctest_log = logs / "llama-cpu-ctest.log"
    junit = work / "llama-cpu-junit.xml"
    res = run_logged(
        [
            "ctest",
            "--test-dir",
            str(build),
            "-j",
            str(jobs),
            "--output-on-failure",
            "--timeout",
            "300",
            "--output-junit",
            str(junit),
        ],
        ctest_log,
        timeout=timeout,
        env=cmake_env(work),
    )
    out["tests_rc"] = res["rc"]
    summary, failed_from_log = ctest_counts_from_log(ctest_log)
    parsed = parse_junit(junit)
    out["test_summary"] = summary
    all_failed = parsed["failed"] or failed_from_log
    out["failed"], out["known_failed"] = classify_failures(all_failed, known)
    out["known_baseline"] = sorted(known)
    out["skipped"] = parsed["skipped"]
    out["total"] = parsed["total"]
    out["passed"] = parsed["passed"]
    if res["rc"] != 0 and not all_failed:
        out["error"] = "ctest rc nonzero: " + " | ".join(res["tail"][-4:])
    return out


def fetch_hrx_system(dist: pathlib.Path, sha: str, timeout: float) -> pathlib.Path:
    repo = dist / "hrx-system.git"
    src = dist / "hrx-system"
    repo.mkdir(parents=True, exist_ok=True)
    if not (repo / "HEAD").exists():
        git(repo, "init", "--bare", "-q")
    if git(repo, "cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode != 0:
        git(repo, "fetch", "--no-tags", "--filter=blob:none", HRX_FORK_URL, f"{sha}:refs/canary/pin", timeout=timeout)
    if not (src / ".git").exists():
        git(repo, "worktree", "add", "--detach", str(src), f"{sha}", timeout=timeout)
    else:
        git(src, "checkout", "-q", "--detach", sha, timeout=timeout)
    return src


def build_llama_hrx(
    repo: pathlib.Path,
    work: pathlib.Path,
    logs: pathlib.Path,
    jobs: int,
    timeout: float,
    hrx_source: pathlib.Path,
) -> dict:
    out: dict = {"configure_rc": None, "build_rc": None, "error": None}
    build = work / "llama-hrx"
    cfg_log = logs / "llama-hrx-configure.log"
    toolchain = pathlib.Path("/opt/rocm-therock")
    cxx = toolchain / "bin" / "amdclang++"
    cc = toolchain / "bin" / "amdclang"
    if not cc.exists() or not cxx.exists():
        cc = pathlib.Path("/bin/gcc-16")
        cxx = pathlib.Path("/bin/g++-16")
    device_lib = next(iter(sorted(toolchain.glob("lib/python3*/site-packages/_rocm_sdk_core/lib/llvm/amdgcn/bitcode"))), None)
    hip_flags = "-O3"
    if device_lib is not None:
        hip_flags += f" --rocm-device-lib-path={device_lib}"
    cmd = [
        "cmake",
        "-S",
        str(repo),
        "-B",
        str(build),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_C_COMPILER={cc}",
        f"-DCMAKE_CXX_COMPILER={cxx}",
        "-DGGML_HRX=ON",
        f"-DHRX_SOURCE_DIR={hrx_source}",
        "-DGGML_BACKEND_DL=OFF",
        "-DGGML_CPU=ON",
        "-DGGML_VULKAN=OFF",
        "-DGGML_CUDA=OFF",
        "-DGGML_HIP=OFF",
        "-DGGML_NATIVE=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_CURL=OFF",
        "-DPython3_EXECUTABLE=/usr/bin/python3",
        f"-DGGML_HRX_HIP_COMPILER={cxx}",
        f"-DGGML_HRX_HIP_FLAGS={hip_flags}",
        *ccache_flags(),
    ]
    env = cmake_env(work)
    sdk_core = next(iter(sorted(toolchain.glob("lib/python3*/site-packages/_rocm_sdk_core"))), None)
    if sdk_core is not None:
        env.setdefault("ROCM_PATH", str(sdk_core))
        env.setdefault("HIP_PATH", str(sdk_core))
    res = run_logged(cmd, cfg_log, timeout=600, env=env)
    out["configure_rc"] = res["rc"]
    if res["rc"] != 0:
        out["error"] = "configure failed: " + " | ".join(res["tail"][-6:])
        return out
    build_log = logs / "llama-hrx-build.log"
    res = run_logged(
        [
            "cmake",
            "--build",
            str(build),
            "--target",
            "llama-server",
            "llama-bench",
            "llama-perplexity",
            "-j",
            str(jobs),
        ],
        build_log,
        timeout=timeout,
        env=env,
    )
    out["build_rc"] = res["rc"]
    if res["rc"] != 0:
        out["error"] = "build failed: " + " | ".join(res["tail"][-6:])
    return out


def build_lemonade(repo: pathlib.Path, work: pathlib.Path, logs: pathlib.Path, jobs: int, timeout: float) -> dict:
    out: dict = {
        "configure_rc": None,
        "build_rc": None,
        "tests_rc": None,
        "test_summary": "",
        "failed": [],
        "error": None,
    }
    build = work / "lemonade-build"
    cfg_log = logs / "lemonade-configure.log"
    cmd = [
        "cmake",
        "-S",
        str(repo),
        "-B",
        str(build),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_TESTING=ON",
        *ccache_flags(),
    ]
    env = cmake_env(work)
    res = run_logged(cmd, cfg_log, timeout=600, env=env)
    out["configure_rc"] = res["rc"]
    if res["rc"] != 0:
        out["error"] = "configure failed: " + " | ".join(res["tail"][-6:])
        return out
    build_log = logs / "lemonade-build.log"
    res = run_logged(
        [
            "cmake",
            "--build",
            str(build),
            "--target",
            "lemond",
            "lemonade",
            "cpp-ci-tests",
            "-j",
            str(jobs),
        ],
        build_log,
        timeout=timeout,
        env=env,
    )
    out["build_rc"] = res["rc"]
    if res["rc"] != 0:
        out["error"] = "build failed: " + " | ".join(res["tail"][-6:])
        return out
    test_log = logs / "lemonade-ctest.log"
    junit = work / "lemonade-junit.xml"
    res = run_logged(
        [
            "ctest",
            "--test-dir",
            str(build),
            "--output-on-failure",
            "--no-tests=error",
            "-L",
            "^cpp-ci$",
            "--output-junit",
            str(junit),
        ],
        test_log,
        timeout=timeout,
        env=env,
    )
    out["tests_rc"] = res["rc"]
    summary, failed_from_log = ctest_counts_from_log(test_log)
    parsed = parse_junit(junit)
    out["test_summary"] = summary
    out["failed"] = parsed["failed"] or failed_from_log
    out["skipped"] = parsed["skipped"]
    out["total"] = parsed["total"]
    out["passed"] = parsed["passed"]
    if res["rc"] != 0 and not out["failed"]:
        out["error"] = "ctest rc nonzero: " + " | ".join(res["tail"][-4:])
    return out


def short_sha(sha: str | None) -> str:
    return (sha or "?")[:10]


def repo_desc(repo: pathlib.Path, ref: str) -> str:
    try:
        return git_out(repo, "show", "-s", "--format=%ci %s", ref).replace("\n", " ")
    except CanaryError:
        return ""


def git_bytes(repo: pathlib.Path, *args: str, timeout: float = 300) -> bytes:
    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, timeout=timeout, env=env)
    if proc.returncode != 0:
        raise CanaryError(f"git {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.decode(errors='replace')[-800:]}")
    return proc.stdout


def load_patchstack(
    engine_repo: pathlib.Path,
    engine_ref: str,
    fork_name: str,
    local_manifest: str | None = None,
) -> dict | None:
    """Load tools/patchstack/manifests/<fork>.json from the engine ref (or a local override)."""
    source = local_manifest or f"{engine_ref}:tools/patchstack/manifests/{fork_name}.json"
    try:
        if local_manifest:
            text = pathlib.Path(local_manifest).read_text(encoding="utf-8")
        else:
            text = git_out(engine_repo, "show", f"{engine_ref}:tools/patchstack/manifests/{fork_name}.json")
    except FileNotFoundError as exc:
        raise CanaryError(f"patchstack manifest override {local_manifest} not found") from exc
    except (OSError, CanaryError):
        return None
    try:
        manifest = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CanaryError(f"patchstack manifest {source} is not valid JSON: {exc}") from exc
    if manifest.get("schema") != "patchstack/v1":
        raise CanaryError(f"patchstack manifest {source} has schema {manifest.get('schema')!r}, expected patchstack/v1")
    for field in ("name", "base", "fork_ref", "topics"):
        if not manifest.get(field):
            raise CanaryError(f"patchstack manifest {source} is missing {field}")
    return {"manifest": manifest, "source": source}


def ensure_commit(repo: pathlib.Path, sha: str, remote: str, refname: str, timeout: float) -> None:
    if git_ok(repo, "cat-file", "-e", f"{sha}^{{commit}}"):
        return
    git(repo, "fetch", "--no-tags", "--filter=blob:none", remote, f"{sha}:refs/canary/{refname}", timeout=timeout)
    if not git_ok(repo, "cat-file", "-e", f"{sha}^{{commit}}"):
        raise CanaryError(f"commit {sha} is not available after fetching {remote}")


def patch_paths_from_text(patch_text: str) -> list[str]:
    paths: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            p = line[6:].split("\t")[0]
            if p != "/dev/null" and p not in paths:
                paths.append(p)
        elif line.startswith("--- a/"):
            p = line[6:].split("\t")[0]
            if p != "/dev/null" and p not in paths:
                paths.append(p)
    return paths


def parse_conflict_files(git_err: str, patch_out: str, patch_text: str) -> list[str]:
    files: list[str] = []

    def add(p: str) -> None:
        p = p.strip().strip('"')
        if p and p not in files:
            files.append(p)

    for rx in (
        r"error: patch failed: ([^:\n]+):\d+",
        r"error: ([^:\n]+): patch does not apply",
        r"error: ([^:\n]+): (?:already exists|No such file or directory)",
    ):
        for m in re.finditer(rx, git_err):
            add(m.group(1))
    current = None
    for line in patch_out.splitlines():
        m = re.match(r"^\s*(?:patching file|File to patch:)\s+(.+?)\s*$", line)
        if m:
            current = m.group(1).strip()
            continue
        if current and ("FAILED" in line or "rejected" in line.lower() or "can't find file" in line):
            add(current)
    if not files:
        files = patch_paths_from_text(patch_text)
    return files


def unmerged_files(repo: pathlib.Path) -> list[str]:
    try:
        out = git_out(repo, "diff", "--name-only", "--diff-filter=U", timeout=60)
    except CanaryError:
        return []
    return [line.strip() for line in out.splitlines() if line.strip()]


def reject_files(repo: pathlib.Path) -> list[str]:
    try:
        out = git_out(repo, "ls-files", "--others", "*.rej", timeout=60)
    except CanaryError:
        return []
    return [line.strip()[:-4] if line.strip().endswith(".rej") else line.strip() for line in out.splitlines() if line.strip()]


def needs_last_known_good(stack_result: dict) -> bool:
    """A newest-upstream conflict means build/test the last-known-good set instead."""
    return bool(stack_result.get("left_out"))


def replay_patchstack(
    repo: pathlib.Path,
    work: pathlib.Path,
    logs: pathlib.Path,
    stack: dict,
    name: str,
    timeout: float,
    *,
    label: str = "newest",
    checkout_ref: str | None = None,
) -> dict:
    manifest = stack["manifest"]
    base = manifest["base"]
    fork_ref = manifest["fork_ref"]
    patch_dir = work / "patchstack" / f"{name}-{label}"
    patch_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs / f"{name}-patchstack-{label}.log"
    result: dict = {
        "source": stack["source"],
        "label": label,
        "checkout_ref": checkout_ref or "newest",
        "name": manifest.get("name", name),
        "upstream": manifest.get("upstream", ""),
        "fork": manifest.get("fork", ""),
        "base": base,
        "fork_ref": fork_ref,
        "topics": [],
        "applied": [],
        "left_out": [],
        "landed": [],
        "summary": {},
    }
    if checkout_ref:
        git(repo, "checkout", "-q", "-f", "--detach", checkout_ref, timeout=timeout)
        git(repo, "reset", "--hard", "-q", "HEAD", timeout=timeout)
        git(repo, "clean", "-fdq", timeout=timeout)
    raw_topics = list(enumerate(manifest.get("topics", []), start=1))
    raw_topics.sort(
        key=lambda it: (
            it[1].get("order") if isinstance(it[1].get("order"), int) else it[0],
            it[0],
        )
    )
    with open(log_path, "a", encoding="utf-8", errors="replace") as log:
        log.write(f"\n=== replay {name} label={label} checkout_ref={checkout_ref or 'newest'} ===\n")
        for index, topic in raw_topics:
            tid = topic["id"]
            cls = topic.get("classification", "mixed")
            files = topic.get("files", [])
            entry: dict = {
                "id": tid,
                "order": topic.get("order", index),
                "classification": cls,
                "files": len(files),
                "status": "conflict",
                "conflict_files": [],
                "detail": "",
            }
            committed: subprocess.CompletedProcess | None = None
            log.write(f"\n=== topic {topic.get('order', index)} {tid} ({cls}) [{len(files)} files] ===\n")
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", tid)
            patch_file = patch_dir / f"{safe_id}.patch"
            patch_bytes = git_bytes(
                repo,
                "diff",
                "--no-renames",
                "--binary",
                "--full-index",
                base,
                fork_ref,
                "--",
                *files,
                timeout=max(timeout, 900),
            )
            patch_text = patch_bytes.decode("utf-8", errors="replace")
            patch_file.write_bytes(patch_bytes)
            entry["patch_sha256"] = hashlib.sha256(patch_bytes).hexdigest()
            entry["patch_bytes"] = len(patch_bytes)
            log.write(f"patch {len(patch_bytes)} B sha256={entry['patch_sha256']}\n")
            if not patch_bytes.strip():
                entry["status"] = "empty"
                entry["detail"] = "empty patch (landed upstream)"
                result["topics"].append(entry)
                result["landed"].append(tid)
                continue

            def run_patch_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
                patch_timeout = max(timeout, 900)
                env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
                try:
                    child = subprocess.Popen(
                        cmd,
                        cwd=str(repo),
                        text=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        env=env,
                        start_new_session=True,
                    )
                except FileNotFoundError as exc:
                    proc = subprocess.CompletedProcess(cmd, 127, "", str(exc))
                else:
                    try:
                        stdout, stderr = child.communicate(timeout=patch_timeout)
                        proc = subprocess.CompletedProcess(cmd, child.returncode, stdout, stderr)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            # the command exited between timeout and killpg
                            pass
                        stdout, stderr = child.communicate()
                        proc = subprocess.CompletedProcess(cmd, 124, stdout, (stderr or "") + f"\n[canary] timeout after {patch_timeout}s")
                log.write(f"$ {' '.join(cmd)}\nrc={proc.returncode}\n")
                if proc.stdout:
                    log.write(proc.stdout[-3000:])
                if proc.stderr:
                    log.write(proc.stderr[-3000:])
                return proc

            reverse = run_patch_cmd(
                ["git", "apply", "--reverse", "--check", "--whitespace=nowarn", str(patch_file)]
            )
            if reverse.returncode == 0:
                entry["status"] = "empty"
                entry["detail"] = "reverse-apply check succeeded (landed upstream)"
                result["topics"].append(entry)
                result["landed"].append(tid)
                continue

            direct = run_patch_cmd(
                ["git", "apply", "--check", "--whitespace=nowarn", str(patch_file)]
            )
            if direct.returncode == 0:
                applied = run_patch_cmd(
                    ["git", "apply", "--whitespace=nowarn", "--index", str(patch_file)]
                )
                if applied.returncode == 0:
                    run_patch_cmd(["git", "add", "-A"])
                    committed = run_patch_cmd(
                        [
                            "git",
                            "-c",
                            "user.name=nightly-canary",
                            "-c",
                            "user.email=nightly-canary@localhost",
                            "commit",
                            "-q",
                            "-m",
                            f"[canary] {tid} (clean)",
                        ]
                    )
                    if committed.returncode == 0:
                        entry["status"] = "clean"
                        result["applied"].append(tid)
                        result["topics"].append(entry)
                        continue
                entry["status"] = "conflict"
                entry["error"] = (
                    applied.stderr
                    or applied.stdout
                    or (committed.stderr if committed else "")
                    or (committed.stdout if committed else "")
                ).strip()[-800:]
                cf = parse_conflict_files(entry["error"], "", patch_text) + unmerged_files(repo)
                entry["conflict_files"] = list(dict.fromkeys(cf))
                run_patch_cmd(["git", "reset", "--hard", "-q", "HEAD"])
                run_patch_cmd(["git", "clean", "-fdq"])
                result["topics"].append(entry)
                result["left_out"].append(tid)
                continue

            # Git apply's exact context failed: try GNU patch with fuzz, then 3-way.
            dry = run_patch_cmd(
                [
                    "patch",
                    "-p1",
                    "--dry-run",
                    "--batch",
                    "--forward",
                    "--fuzz=3",
                    "--no-backup-if-mismatch",
                    "-i",
                    str(patch_file),
                ]
            )
            if dry.returncode == 0:
                fuzz_out = dry.stdout + dry.stderr
                apply = run_patch_cmd(
                    [
                        "patch",
                        "-p1",
                        "--batch",
                        "--forward",
                        "--fuzz=3",
                        "--no-backup-if-mismatch",
                        "-i",
                        str(patch_file),
                    ]
                )
                rej = reject_files(repo)
                if apply.returncode == 0 and not rej:
                    run_patch_cmd(["git", "add", "-A"])
                    committed = run_patch_cmd(
                        [
                            "git",
                            "-c",
                            "user.name=nightly-canary",
                            "-c",
                            "user.email=nightly-canary@localhost",
                            "commit",
                            "-q",
                            "-m",
                            f"[canary] {tid} (fuzz)",
                        ]
                    )
                    if committed.returncode == 0:
                        entry["status"] = "fuzz"
                        lines = [ln.strip() for ln in fuzz_out.splitlines() if "fuzz" in ln.lower() or "offset" in ln.lower()]
                        entry["detail"] = "; ".join(lines[:3])
                        result["applied"].append(tid)
                        result["topics"].append(entry)
                        continue
                entry["status"] = "conflict"
                entry["error"] = (
                    apply.stderr
                    or apply.stdout
                    or (committed.stderr if committed else "")
                    or (committed.stdout if committed else "")
                ).strip()[-800:]
                cf = parse_conflict_files(entry["error"] + fuzz_out, fuzz_out, patch_text) + rej
                entry["conflict_files"] = list(dict.fromkeys(cf))
                run_patch_cmd(["git", "reset", "--hard", "-q", "HEAD"])
                run_patch_cmd(["git", "clean", "-fdq"])
                result["topics"].append(entry)
                result["left_out"].append(tid)
                continue

            three = run_patch_cmd(
                ["git", "apply", "--3way", "--index", "--whitespace=nowarn", str(patch_file)]
            )
            three_commit_err = ""
            if three.returncode == 0:
                run_patch_cmd(["git", "add", "-A"])
                committed = run_patch_cmd(
                    [
                        "git",
                        "-c",
                        "user.name=nightly-canary",
                        "-c",
                        "user.email=nightly-canary@localhost",
                        "commit",
                        "-q",
                        "-m",
                        f"[canary] {tid} (fuzz/3way)",
                    ]
                )
                if committed.returncode == 0:
                    entry["status"] = "fuzz"
                    entry["detail"] = "3-way apply without conflict"
                    result["applied"].append(tid)
                    result["topics"].append(entry)
                    continue
                three_commit_err = (committed.stderr or committed.stdout).strip()

            git_err = direct.stderr + direct.stdout
            entry["status"] = "conflict"
            cf = (
                unmerged_files(repo)
                + parse_conflict_files(git_err + (three.stderr or ""), dry.stdout + dry.stderr, patch_text)
                + reject_files(repo)
            )
            entry["conflict_files"] = list(dict.fromkeys(cf))
            entry["detail"] = (three_commit_err or three.stderr or three.stdout or direct.stderr or direct.stdout).strip()[:400]
            run_patch_cmd(["git", "reset", "--hard", "-q", "HEAD"])
            run_patch_cmd(["git", "clean", "-fdq"])
            result["topics"].append(entry)
            result["left_out"].append(tid)

    result["summary"] = {
        "topics": len(result["topics"]),
        "clean": sum(1 for t in result["topics"] if t["status"] == "clean"),
        "fuzz": sum(1 for t in result["topics"] if t["status"] == "fuzz"),
        "conflict": sum(1 for t in result["topics"] if t["status"] == "conflict"),
        "empty": sum(1 for t in result["topics"] if t["status"] == "empty"),
        "applied": len(result["applied"]),
        "left_out": len(result["left_out"]),
    }
    return result


def canary_repo(
    name: str,
    *,
    work: pathlib.Path,
    logs: pathlib.Path,
    fork_url: str,
    upstream_url: str,
    fork_sha: str,
    fork_branch: str | None,
    upstream_ref: str,
    timeout: float,
    build_cb,
    stack: dict | None = None,
) -> dict:
    rel = f"{name}.log"
    log = logs / rel
    out: dict = {
        "name": name,
        "upstream_sha": None,
        "upstream_desc": "",
        "fork_sha": fork_sha,
        "fork_desc": "",
        "merge_base": None,
        "delta_commits": None,
        "patched_files": [],
        "new_upstream_commits": [],
        "merge": {"clean": None, "merged_sha": None, "conflicts": [], "error": None},
        "stack": None,
        "last_known_good": None,
        "build_basis": None,
        "last_known_good_tree_matches_fork_ref": None,
        "manifest_fork_ref": None,
        "manifest_fork_ref_desc": "",
        "fork_ref_vs_pin": None,
        "plain_merge": None,
        "error": None,
        "build": None,
    }
    repo = work / f"{name}-repo"
    try:
        # A URL-with-sha fetch needs a repo; use one remote per URL as git
        # records the promisor remote from the URL it was fetched from.
        fetched = fetch_fork_and_upstream(
            repo,
            fork_url=fork_url,
            upstream_url=upstream_url,
            fork_sha=fork_sha,
            fork_branch=fork_branch,
            upstream_ref=upstream_ref,
            timeout=timeout,
        )
        upstream_sha = fetched["upstream_sha"]
        out["upstream_sha"] = upstream_sha
        out["upstream_desc"] = repo_desc(repo, "refs/canary/upstream")
        out["fork_desc"] = repo_desc(repo, "refs/canary/fork")

        if stack is not None:
            manifest = stack["manifest"]
            ensure_commit(repo, manifest["base"], "upstream", "stack-base", timeout)
            ensure_commit(repo, manifest["fork_ref"], "fork", "stack-fork-ref", timeout)
            out["merge_base"] = manifest["base"]
            patched_files = sorted({p for t in manifest.get("topics", []) for p in t.get("files", [])})
            out["patched_files"] = patched_files
            out["delta_commits"] = int(
                git_out(repo, "rev-list", "--count", f"{manifest['base']}..{manifest['fork_ref']}")
            )
            out["stack_fork_desc"] = repo_desc(repo, manifest["fork_ref"])
            out["manifest_fork_ref"] = manifest["fork_ref"]
            out["manifest_fork_ref_desc"] = out["stack_fork_desc"]
            counts = git_out(
                repo, "rev-list", "--left-right", "--count", f"{fork_sha}...{manifest['fork_ref']}"
            ).split()
            if len(counts) == 2:
                # left = commits in the engine pin not in fork_ref (behind),
                # right = commits in fork_ref not in the engine pin (ahead)
                out["fork_ref_vs_pin"] = {"ahead": int(counts[1]), "behind": int(counts[0])}
            if patched_files:
                fmt = "%H%x1f%ci%x1f%s"
                log_out = git_out(
                    repo,
                    "log",
                    f"--format={fmt}",
                    f"{manifest['base']}..{upstream_sha}",
                    "--",
                    *patched_files,
                    timeout=180,
                )
                out["new_upstream_commits"] = [
                    tuple(line.split("\x1f", 2)) for line in log_out.splitlines() if line.count("\x1f") == 2
                ]
            # Keep the plain-merge count as one summary line; replay is the
            # actual canary on the patch stack.
            plain = merge_fork_on_upstream(repo, logs / f"{name}-plain-merge.log", timeout=timeout)
            out["plain_merge"] = {"clean": plain["clean"], "conflict_files": len(plain["conflicts"])}
            git(repo, "checkout", "-q", "-f", "--detach", "refs/canary/upstream", timeout=timeout)
            git(repo, "reset", "--hard", "-q", "HEAD", timeout=timeout)
            git(repo, "clean", "-fdq", timeout=timeout)
            newest_stack = replay_patchstack(repo, work, logs, stack, name, timeout, label="newest")
            out["stack"] = newest_stack
            if needs_last_known_good(newest_stack):
                # A conflicting topic must not zero the build: build the
                # last-known-good full topic set on the manifest base (which
                # reproduces the tree-proven fork_ref tree) and name the
                # newest-upstream gap in the report.
                lkg = replay_patchstack(
                    repo,
                    work,
                    logs,
                    stack,
                    name,
                    timeout,
                    label="last-known-good",
                    checkout_ref=manifest["base"],
                )
                out["last_known_good"] = lkg
                out["build_basis"] = "last-known-good"
                try:
                    tree_now = git_out(repo, "rev-parse", "HEAD^{tree}")
                    tree_fork = git_out(repo, "rev-parse", f"{manifest['fork_ref']}^{{tree}}")
                    out["last_known_good_tree_matches_fork_ref"] = tree_now == tree_fork
                except CanaryError:
                    out["last_known_good_tree_matches_fork_ref"] = None
            else:
                out["build_basis"] = "newest"
            out["build"] = build_cb(repo)
        else:
            delta = collect_delta(repo, upstream_sha, fetched["fork_sha"])
            out.update(delta)
            merged = merge_fork_on_upstream(repo, log, timeout=timeout)
            out["merge"] = {
                "clean": merged["clean"],
                "merged_sha": merged["merged_sha"],
                "conflicts": merged["conflicts"],
                "error": None if merged["clean"] else None,
                "log": merged["log"]["log"],
                "merge_rc": merged["log"]["rc"],
                "tail": merged["log"]["tail"] if not merged["clean"] else [],
            }
            if merged["clean"]:
                out["build"] = build_cb(repo)
    except Exception as exc:  # noqa: BLE001 - one repo's failure must not hide the other
        out["error"] = str(exc)
    return out


def render_report(
    engine_repo: pathlib.Path,
    engine_ref: str,
    engine_sha: str,
    pins: dict[str, str],
    llama: dict,
    lemonade: dict,
    started: _dt.datetime,
    finished: _dt.datetime,
    disk_before: float,
    disk_after: float,
    status_line: str,
    failures: list[str],
) -> str:
    def fmt_sha(sha: str | None) -> str:
        return sha or "n/a"

    def conflict_lines(conflicts: list[tuple[str, str]]) -> list[str]:
        if not conflicts:
            return []
        return ["", "Conflicts by file:"] + [f"- `{xy}` `{path}`" for xy, path in conflicts]

    def upstream_lines(commits: list[tuple[str, str, str]]) -> list[str]:
        if not commits:
            return ["- none"]
        return [f"- `{sha[:12]}` {date} — {subject}" for sha, date, subject in commits]

    def stack_lines(res: dict) -> list[str]:
        st = res.get("stack") or {}
        s = st.get("summary") or {}
        out = [
            f"- Patch stack: `{st.get('source', '?')}`; base `{fmt_sha(st.get('base'))}`; "
            f"fork_ref `{fmt_sha(st.get('fork_ref'))}` — {res.get('stack_fork_desc', '')}",
            f"- Engine pin (shipped gitlink): `{fmt_sha(res.get('fork_sha'))}` — {res.get('fork_desc', '')}",
            f"- Manifest fork_ref (replay / last-known-good basis): `{fmt_sha(res.get('manifest_fork_ref') or st.get('fork_ref'))}` — {res.get('manifest_fork_ref_desc', '')}",
        ]
        diff = res.get("fork_ref_vs_pin") or {}
        if diff:
            ahead = diff.get("ahead", 0)
            behind = diff.get("behind", 0)
            out.append(
                f"- fork_ref vs engine pin: **ahead {ahead}, behind {behind}**"
                + (" — the replay/LKG tree is manifest fork_ref, NOT the shipped engine pin" if (ahead or behind) else " (same commit)")
            )
        pm = res.get("plain_merge") or {}
        if pm.get("clean") is True:
            out.append("- Plain merge of fork pin onto upstream (summary only): **clean**")
        elif pm.get("clean") is False:
            out.append(
                f"- Plain merge of fork pin onto upstream (summary only): **{pm.get('conflict_files', 0)} conflicting file(s)**"
            )
        else:
            out.append("- Plain merge of fork pin onto upstream (summary only): **not run**")
        out.append(
            f"- Stack replay (newest upstream): topics={s.get('topics', 0)} clean={s.get('clean', 0)} "
            f"fuzz={s.get('fuzz', 0)} conflict={s.get('conflict', 0)} empty={s.get('empty', 0)} "
            f"(applied={s.get('applied', 0)}, left_out={s.get('left_out', 0)})"
        )
        applied = st.get("applied") or []
        left_out = st.get("left_out") or []
        landed = st.get("landed") or []
        basis = res.get("build_basis")
        if basis == "last-known-good":
            lkg = res.get("last_known_good") or {}
            ls = lkg.get("summary") or {}
            out.append(
                f"- Build basis: **last-known-good full topic set on manifest base `{fmt_sha(lkg.get('base') or st.get('base'))}`** "
                f"(newest replay has conflicts; build/tests below run on the last-known-good tree)"
            )
            out.append(
                f"- Last-known-good replay: topics={ls.get('topics', 0)} clean={ls.get('clean', 0)} "
                f"fuzz={ls.get('fuzz', 0)} conflict={ls.get('conflict', 0)} empty={ls.get('empty', 0)} "
                f"(applied={ls.get('applied', 0)}, left_out={ls.get('left_out', 0)}; "
                f"tree_matches_fork_ref={res.get('last_known_good_tree_matches_fork_ref')})"
            )
            out.append(
                "- Gap on newest upstream: " + (", ".join(f"`{x}`" for x in left_out) if left_out else "none")
            )
        elif basis == "newest":
            out.append("- Build basis: **newest upstream tree with applied topics**")
        out.append("- Applied topics: " + (", ".join(f"`{x}`" for x in applied) if applied else "none"))
        out.append("- Left out topics (conflict): " + (", ".join(f"`{x}`" for x in left_out) if left_out else "none"))
        out.append(
            "- Landed upstream (empty, not applied): "
            + (", ".join(f"`{x}`" for x in landed) if landed else "none")
        )
        out += [
            "",
            "| # | topic | class | status | files | patch sha256 | conflict files | detail |",
            "|---:|---|---|---|---:|---|---|---|",
        ]
        for t in st.get("topics") or []:
            cf = "<br>".join(t.get("conflict_files") or [])
            sha = (t.get("patch_sha256") or "")[:12]
            detail = (t.get("detail") or t.get("error") or "").replace("\n", " ").replace("|", "\\|")[:200]
            out.append(
                f"| {t.get('order')} | `{t.get('id')}` | {t.get('classification')} | "
                f"**{t.get('status')}** | {t.get('files')} | `{sha}` | {cf} | {detail} |"
            )
        return out

    lines = [
        f"# Nightly canary — {started.strftime('%Y-%m-%d')}",
        "",
        f"Run: {utc_stamp(started)} → {utc_stamp(finished)} (UTC)",
        f"Engine repo: `{engine_repo}` at `{engine_ref}` (`{engine_sha}`)",
        f"Pins: llama.cpp `{fmt_sha(pins.get('llama.cpp'))}`; Lemonade `{fmt_sha(pins.get('lemonade'))}`; "
        f"hrx-system `{fmt_sha(pins.get('hrx-system'))}`",
        f"Disk /data free: {disk_before:.1f} GiB before → {disk_after:.1f} GiB after (floor {DEFAULT_DATA_FLOOR_GB} GiB)",
        "",
        f"**Status:** `{status_line}`",
        "",
        "## llama.cpp",
        f"- Upstream newest: `{fmt_sha(llama.get('upstream_sha'))}` — {llama.get('upstream_desc', '')}",
        f"- Our fork pin (engine gitlink): `{fmt_sha(llama.get('fork_sha'))}` — {llama.get('fork_desc', '')}",
        f"- Merge base: `{fmt_sha(llama.get('merge_base'))}`",
        f"- Fork delta: {llama.get('delta_commits')} commits touching {len(llama.get('patched_files') or [])} files"
        + (" (base .. manifest fork_ref)" if llama.get("stack") else ""),
    ]
    if llama.get("error"):
        lines.append(f"- ERROR: {llama['error']}")
    if llama.get("stack"):
        lines.extend(stack_lines(llama))
    else:
        merge = llama.get("merge") or {}
        if merge.get("clean") is True:
            lines.append(f"- Merge onto upstream: **clean** (`{fmt_sha(merge.get('merged_sha'))}`)")
        elif merge.get("clean") is False:
            lines.append(f"- Merge onto upstream: **CONFLICTS** ({len(merge.get('conflicts') or [])} file(s))")
            lines.extend(conflict_lines(merge.get("conflicts") or []))
            lines.append("- CPU build / CPU tests / HRX build: **not run (merge conflicts)**")
        else:
            lines.append("- Merge onto upstream: **not run** (fetch/merge error)")
    new_up = llama.get("new_upstream_commits") or []
    lines.append(f"- New upstream commits touching files we patch: {len(new_up)}")
    lines.extend(upstream_lines(new_up))
    build = llama.get("build") or {}
    if build:
        cpu = build.get("cpu") or build.get("llama_cpu") or {}
        if isinstance(build, dict) and "configure_rc" in build:
            cpu = build
        lines.append(f"- CPU build rc: configure={cpu.get('configure_rc')} build={cpu.get('build_rc')}")
        if cpu.get("error"):
            lines.append(f"  - error: {cpu['error']}")
        if cpu.get("tests_rc") is not None:
            known_hit = cpu.get("known_failed") or []
            lines.append(
                f"- CPU tests: rc={cpu.get('tests_rc')}; {cpu.get('test_summary')} "
                f"(passed={cpu.get('passed')}, new={len(cpu.get('failed') or [])}, "
                f"known={len(known_hit)}, skipped={len(cpu.get('skipped') or [])}; "
                f"baseline=tools/ci/ctest_known_fail.txt)"
            )
            if cpu.get("failed"):
                lines.append("  - new failing tests: " + ", ".join(f"`{x}`" for x in cpu["failed"]))
            if known_hit:
                lines.append("  - known failing tests: " + ", ".join(f"`{x}`" for x in known_hit))
        hrx = build.get("hrx") or {}
        lines.append(f"- HRX build rc: configure={hrx.get('configure_rc')} build={hrx.get('build_rc')} (no device tests)")
        if hrx.get("error"):
            lines.append(f"  - error: {hrx['error']}")

    lines += [
        "",
        "## Lemonade",
        f"- Upstream newest: `{fmt_sha(lemonade.get('upstream_sha'))}` — {lemonade.get('upstream_desc', '')}",
        f"- Our fork pin (engine gitlink): `{fmt_sha(lemonade.get('fork_sha'))}` — {lemonade.get('fork_desc', '')}",
        f"- Merge base: `{fmt_sha(lemonade.get('merge_base'))}`",
        f"- Fork delta: {lemonade.get('delta_commits')} commits touching {len(lemonade.get('patched_files') or [])} files"
        + (" (base .. manifest fork_ref)" if lemonade.get("stack") else ""),
    ]
    if lemonade.get("error"):
        lines.append(f"- ERROR: {lemonade['error']}")
    if lemonade.get("stack"):
        lines.extend(stack_lines(lemonade))
    else:
        lmerge = lemonade.get("merge") or {}
        if lmerge.get("clean") is True:
            lines.append(f"- Merge onto upstream: **clean** (`{fmt_sha(lmerge.get('merged_sha'))}`)")
        elif lmerge.get("clean") is False:
            lines.append(f"- Merge onto upstream: **CONFLICTS** ({len(lmerge.get('conflicts') or [])} file(s))")
            lines.extend(conflict_lines(lmerge.get("conflicts") or []))
            lines.append("- Build / unit tests: **not run (merge conflicts)**")
        else:
            lines.append("- Merge onto upstream: **not run** (fetch/merge error)")
    lnew = lemonade.get("new_upstream_commits") or []
    lines.append(f"- New upstream commits touching files we patch: {len(lnew)}")
    lines.extend(upstream_lines(lnew))
    lbuild = lemonade.get("build") or {}
    if lbuild:
        lines.append(
            f"- Build rc: configure={lbuild.get('configure_rc')} build={lbuild.get('build_rc')}; "
            f"cpp-ci tests rc={lbuild.get('tests_rc')}; {lbuild.get('test_summary')} "
            f"(passed={lbuild.get('passed')}, failed={len(lbuild.get('failed') or [])}, skipped={len(lbuild.get('skipped') or [])})"
        )
        if lbuild.get("error"):
            lines.append(f"  - error: {lbuild['error']}")
        if lbuild.get("failed"):
            lines.append("  - failing tests: " + ", ".join(f"`{x}`" for x in lbuild["failed"]))
    lines += ["", "## Failures"]
    lines += [f"- {failure}" for failure in failures] if failures else ["- none"]
    lines += ["", "No engine pin changed, no upstream push, no upstream issue opened."]
    return "\n".join(lines) + "\n"


def update_backlog(path: pathlib.Path, date: str, line: str | None) -> None:
    """Append one canary line under a lock; never rewrite the shared ledger."""
    if line is None or path.parent.exists() is False:
        return
    lock_path = path.with_name(path.name + ".lock")
    with open(lock_path, "a", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            marker = f"[st-bpw canary {date}]"
            existing = path.read_text(encoding="utf-8") if path.exists() else ""
            if marker in existing:
                return
            with open(path, "a", encoding="utf-8") as out:
                if existing and not existing.endswith("\n"):
                    out.write("\n")
                out.write(line + "\n")
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def build_failure_lines(llama: dict, lemonade: dict) -> list[str]:
    failures: list[str] = []
    for name, res in (("llama.cpp", llama), ("Lemonade", lemonade)):
        if res.get("error"):
            failures.append(f"{name}: {res['error']}")
            continue
        stack = res.get("stack")
        if stack:
            left = stack.get("left_out") or []
            if left:
                failures.append(
                    f"{name}: patchstack conflict in {len(left)} topic(s): " + ", ".join(left[:8])
                    + (", ..." if len(left) > 8 else "")
                )
            if res.get("last_known_good_tree_matches_fork_ref") is False:
                failures.append(f"{name}: last-known-good tree does not match fork_ref tree")
        merge = res.get("merge") or {}
        if not stack and merge.get("clean") is False:
            conflicts = merge.get("conflicts") or []
            sample = ", ".join(path for _xy, path in conflicts[:4])
            failures.append(
                f"{name}: merge conflicts in {len(conflicts)} file(s)"
                + (f" ({sample}{', ...' if len(conflicts) > 4 else ''})" if sample else "")
            )
            continue
        build = res.get("build") or {}
        if name == "llama.cpp":
            cpu = build.get("cpu") or build
            hrx = build.get("hrx") or {}
            if cpu and cpu.get("configure_rc") not in (None, 0):
                failures.append(f"llama.cpp CPU configure rc={cpu.get('configure_rc')}")
            elif cpu and cpu.get("build_rc") not in (None, 0):
                failures.append(f"llama.cpp CPU build rc={cpu.get('build_rc')}")
            if cpu.get("tests_rc") not in (None, 0) and cpu.get("failed"):
                fails = cpu.get("failed") or []
                failures.append(
                    f"llama.cpp CPU tests rc={cpu.get('tests_rc')} ({len(fails)} new failing: "
                    + ", ".join(fails[:6])
                    + (", ..." if len(fails) > 6 else "")
                    + ")"
                )
            elif cpu.get("tests_rc") not in (None, 0) and not cpu.get("known_failed"):
                failures.append(f"llama.cpp CPU ctest rc={cpu.get('tests_rc')} with no named new failure")
            if hrx and hrx.get("configure_rc") not in (None, 0):
                failures.append(f"llama.cpp HRX configure rc={hrx.get('configure_rc')}")
            elif hrx and hrx.get("build_rc") not in (None, 0):
                failures.append(f"llama.cpp HRX build rc={hrx.get('build_rc')}")
        else:
            if build and build.get("configure_rc") not in (None, 0):
                failures.append(f"Lemonade configure rc={build.get('configure_rc')}")
            elif build and build.get("build_rc") not in (None, 0):
                failures.append(f"Lemonade build rc={build.get('build_rc')}")
            if build and build.get("tests_rc") not in (None, 0):
                fails = build.get("failed") or []
                failures.append(
                    f"Lemonade cpp-ci tests rc={build.get('tests_rc')} ({len(fails)} failing: "
                    + ", ".join(fails[:6])
                    + (", ..." if len(fails) > 6 else "")
                    + ")"
                )
    return failures


def status_line(started: _dt.datetime, llama: dict, lemonade: dict, failures: list[str], report: pathlib.Path) -> str:
    def phase(res: dict, name: str) -> str:
        if res.get("error"):
            return "error"
        stack = res.get("stack")
        bits = []
        if stack:
            s = stack.get("summary") or {}
            bits.append(
                f"stack={s.get('clean', 0)}c/{s.get('fuzz', 0)}f/"
                f"{s.get('conflict', 0)}x/{s.get('empty', 0)}e"
            )
            if res.get("build_basis") == "last-known-good":
                bits.append("basis=last-known-good")
        else:
            merge = res.get("merge") or {}
            if merge.get("clean") is False:
                return f"conflict({len(merge.get('conflicts') or [])})"
            if merge.get("clean") is not True:
                return "merge-skip"
        build = res.get("build") or {}
        if name == "llama":
            cpu = build.get("cpu") or build
            hrx = build.get("hrx") or {}
            bits.append("cpu=" + ("ok" if cpu.get("build_rc") == 0 and cpu.get("configure_rc") == 0 else "fail"))
            if cpu.get("tests_rc") is not None:
                bits.append(
                    f"tests={len(cpu.get('failed') or [])}new/{cpu.get('total', '?')}"
                    f"(known={len(cpu.get('known_failed') or [])})"
                )
            else:
                bits.append("tests=skip")
            bits.append("hrx=" + ("ok" if hrx.get("build_rc") == 0 and hrx.get("configure_rc") == 0 else "fail"))
            return ",".join(bits)
        if name == "lemonade":
            bits.append("build=" + ("ok" if build.get("build_rc") == 0 and build.get("configure_rc") == 0 else "fail"))
            if build.get("tests_rc") is not None:
                bits.append(f"tests={len(build.get('failed') or [])}fail/{build.get('total', '?')}")
            else:
                bits.append("tests=skip")
            return ",".join(bits)
        return "ok"

    verdict = "PASS" if not failures else "FAIL"
    return (
        f"{utc_stamp(started)} CANARY {verdict} "
        f"llama={phase(llama, 'llama')} lemonade={phase(lemonade, 'lemonade')} "
        f"report={report}"
    )


def self_test() -> int:
    """Small pure-function checks; run with --self-test."""
    import io

    # parse_unmerged is exercised through a tiny temp git repo
    with tempfile.TemporaryDirectory() as td:
        repo = pathlib.Path(td) / "repo"
        repo.mkdir()
        git(repo, "init", "-q")
        git(repo, "config", "user.email", "t@example.invalid")
        git(repo, "config", "user.name", "t")
        (repo / "a.txt").write_text("base\n")
        git(repo, "add", "a.txt")
        git(repo, "commit", "-q", "-m", "base")
        git(repo, "checkout", "-q", "-b", "other")
        (repo / "a.txt").write_text("other\n")
        git(repo, "commit", "-qam", "other")
        git(repo, "checkout", "-q", "-")
        (repo / "a.txt").write_text("main\n")
        git(repo, "commit", "-qam", "main")
        proc = git(repo, "merge", "other", check=False)
        assert proc.returncode != 0
        conflicts = parse_unmerged(repo)
        assert len(conflicts) == 1 and conflicts[0][1] == "a.txt", conflicts
        git(repo, "merge", "--abort")
    new, known = classify_failures(["a", "b"], {"b"})
    assert new == ["a"] and known == ["b"], (new, known)
    assert parse_conflict_files("error: patch failed: src/a.c:12\n", "", "") == ["src/a.c"]
    assert parse_conflict_files("error: src/b.h: already exists\n", "", "") == ["src/b.h"]
    assert parse_conflict_files("", "patching file x/y.cpp\nHunk #1 FAILED at 4.\n", "") == ["x/y.cpp"]
    assert patch_paths_from_text("--- a/p.c\n+++ b/p.c\n@@ -1 +1 @@\n") == ["p.c"]
    # patchstack manifest validation rejects a missing schema / field
    assert needs_last_known_good({"left_out": []}) is False
    assert needs_last_known_good({"left_out": ["05-x"]}) is True
    with tempfile.TemporaryDirectory() as td:
        man = pathlib.Path(td) / "lemonade.json"
        man.write_text(json.dumps({"schema": "patchstack/v1", "name": "lemonade", "base": "a" * 40, "fork_ref": "b" * 40, "topics": [{"id": "01-x", "files": ["a"]}]}))
        st = load_patchstack(pathlib.Path(td), "HEAD", "lemonade", str(man))
        assert st and st["manifest"]["name"] == "lemonade", st
    with tempfile.TemporaryDirectory() as td:
        junit = pathlib.Path(td) / "junit.xml"
        junit.write_text(
            '<testsuite><testcase name="ok"/><testcase name="bad"><failure/></testcase>'
            '<testcase name="skip"><skipped/></testcase></testsuite>'
        )
        parsed = parse_junit(junit)
    assert parsed["total"] == 3 and parsed["failed"] == ["bad"] and parsed["passed"] == 1 and parsed["skipped"] == ["skip"]
    print("nightly_canary self-test: PASS (unmerged/conflict parsers, junit parser, patchstack manifest)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = pathlib.Path(__file__).resolve()
    default_engine = here.parents[2]
    ap.add_argument("--engine-repo", default=str(default_engine), help="engine checkout to read the submodule pins from")
    ap.add_argument("--engine-ref", default="HEAD", help="engine git ref whose submodule pins are the forks to test")
    ap.add_argument("--work-dir", default=os.environ.get("CANARY_WORK_DIR", ""), help="throwaway work root (removed after run)")
    ap.add_argument("--report-dir", default=str(pathlib.Path.home() / "briefs" / "canary"))
    ap.add_argument("--backlog", default=str(pathlib.Path.home() / "fleet" / "BACKLOG.md"))
    ap.add_argument("--no-backlog", action="store_true", help="do not touch ~/fleet/BACKLOG.md")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--keep-work", action="store_true", help="keep the throwaway trees (debug only)")
    ap.add_argument("--llama-upstream-ref", default="refs/heads/master")
    ap.add_argument("--lemonade-upstream-ref", default="refs/heads/main")
    ap.add_argument("--lemonade-manifest", default=None, help="override path for tools/patchstack/manifests/lemonade.json")
    ap.add_argument("--llama-manifest", default=None, help="override path for tools/patchstack/manifests/llama.cpp.json")
    ap.add_argument("--fetch-timeout", type=float, default=300)
    ap.add_argument("--build-timeout", type=float, default=3600)
    ap.add_argument("--disk-floor-gb", type=float, default=DEFAULT_DATA_FLOOR_GB)
    ap.add_argument("--disk-headroom-gb", type=float, default=DEFAULT_DISK_HEADROOM_GB)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()

    engine_repo = pathlib.Path(args.engine_repo).resolve()
    report_dir = pathlib.Path(args.report_dir).expanduser()
    backlog = pathlib.Path(args.backlog).expanduser()
    started = utc_now()
    date_utc = started.strftime("%Y-%m-%d")

    try:
        engine_sha = git_out(engine_repo, "rev-parse", f"{args.engine_ref}^{{commit}}")
        pins = {}
        for name in ("llama.cpp", "lemonade", "hrx-system"):
            out = git_out(engine_repo, "ls-tree", engine_sha, f"third_party/{name}")
            parts = out.split()
            if len(parts) < 3 or parts[0] != "160000":
                raise CanaryError(f"engine {args.engine_ref} has no gitlink third_party/{name}: {out!r}")
            pins[name] = parts[2]
        known_fail_names = read_known_fail_names(engine_repo, args.engine_ref)
        lemonade_stack = load_patchstack(engine_repo, args.engine_ref, "lemonade", args.lemonade_manifest)
        llama_stack = load_patchstack(engine_repo, args.engine_ref, "llama.cpp", args.llama_manifest)
    except Exception as exc:  # noqa: BLE001
        print(f"CANARY ERROR: {exc}", file=sys.stderr)
        return 2

    work_root = pathlib.Path(args.work_dir).expanduser() if args.work_dir else (engine_repo.parent / "canary-work")
    work_root.mkdir(parents=True, exist_ok=True)
    floor_fs = data_floor_path(work_root)
    free_before = disk_free_gb(floor_fs)
    if free_before >= 0 and free_before < args.disk_floor_gb + args.disk_headroom_gb:
        line = (
            f"{utc_stamp(started)} CANARY SKIP disk {floor_fs} free {free_before:.1f} GiB "
            f"< floor {args.disk_floor_gb:g} + headroom {args.disk_headroom_gb:g} GiB"
        )
        print(line)
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "STATUS.md").write_text(line + "\n", encoding="utf-8")
        with open(report_dir / "status.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return 77

    work = pathlib.Path(tempfile.mkdtemp(prefix=f"run-{date_utc}-", dir=str(work_root)))
    logs = report_dir / "logs" / date_utc
    logs.mkdir(parents=True, exist_ok=True)
    llama: dict = {"name": "llama.cpp", "fork_sha": pins["llama.cpp"]}
    lemonade: dict = {"name": "Lemonade", "fork_sha": pins["lemonade"]}

    try:
        hrx_source: pathlib.Path | None = None
        hrx_error: str | None = None

        def llama_build(repo: pathlib.Path) -> dict:
            nonlocal hrx_source, hrx_error
            cpu = build_llama_cpu(repo, work, logs, args.jobs, args.build_timeout, known_fail_names)
            # Fetch hrx-system only after a clean llama merge: a conflict night
            # stops at the first signal and does not need it.
            if hrx_source is None and hrx_error is None:
                try:
                    hrx_source = fetch_hrx_system(work, pins["hrx-system"], args.fetch_timeout)
                except Exception as exc:  # noqa: BLE001
                    hrx_error = str(exc)
            if hrx_source is None:
                hrx = {"configure_rc": None, "build_rc": None, "error": f"hrx-system fetch failed: {hrx_error}"}
            else:
                hrx = build_llama_hrx(repo, work, logs, args.jobs, args.build_timeout, hrx_source)
            return {"cpu": cpu, "hrx": hrx}

        def lemonade_build(repo: pathlib.Path) -> dict:
            return build_lemonade(repo, work, logs, args.jobs, args.build_timeout)

        llama = canary_repo(
            "llama",
            work=work,
            logs=logs,
            fork_url=LLAMA_FORK_URL,
            upstream_url=LLAMA_UPSTREAM_URL,
            fork_sha=pins["llama.cpp"],
            fork_branch="refs/heads/1bit/hrx-vulkan-patched",
            upstream_ref=args.llama_upstream_ref,
            timeout=args.fetch_timeout,
            build_cb=llama_build,
            stack=llama_stack,
        )
        lemonade = canary_repo(
            "lemonade",
            work=work,
            logs=logs,
            fork_url=LEMONADE_FORK_URL,
            upstream_url=LEMONADE_UPSTREAM_URL,
            fork_sha=pins["lemonade"],
            fork_branch="refs/heads/main",
            upstream_ref=args.lemonade_upstream_ref,
            timeout=args.fetch_timeout,
            build_cb=lemonade_build,
            stack=lemonade_stack,
        )
        failures = build_failure_lines(llama, lemonade)
        finished = utc_now()
        report = report_dir / f"{date_utc}.md"
        report_dir.mkdir(parents=True, exist_ok=True)
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)
        free_after = disk_free_gb(floor_fs)
        status = status_line(started, llama, lemonade, failures, report)
        report.write_text(
            render_report(
                engine_repo,
                args.engine_ref,
                engine_sha,
                pins,
                llama,
                lemonade,
                started,
                finished,
                free_before,
                free_after,
                status,
                failures,
            )
            + "\nLogs: `"
            + str(logs)
            + "`\n",
            encoding="utf-8",
        )
        (report_dir / "STATUS.md").write_text(status + "\n", encoding="utf-8")
        with open(report_dir / "status.log", "a", encoding="utf-8") as fh:
            fh.write(status + "\n")
        last_file = report_dir / "last_failures.txt"
        previous = last_file.read_text(encoding="utf-8").splitlines() if last_file.exists() else []
        previous = [ln for ln in previous if ln.strip()]
        if not args.no_backlog:
            # One BACKLOG line per distinct failure set, not one per night: a
            # known conflict/build break already written down should not bury
            # the list under 30 copies while it is being fixed.
            if failures and failures != previous:
                summary = "; ".join(failures)
                if len(summary) > 700:
                    summary = summary[:697] + "..."
                backlog_line = (
                    f"- [st-bpw canary {date_utc}] **Nightly upstream canary FAIL** — {summary}; "
                    f"report `~/briefs/canary/{date_utc}.md` (no upstream issues opened)"
                )
                update_backlog(backlog, date_utc, backlog_line)
            elif not failures:
                update_backlog(backlog, date_utc, None)
        last_file.write_text("\n".join(failures) + ("\n" if failures else ""), encoding="utf-8")
        print(status)
        return 0 if not failures else 1
    finally:
        if args.keep_work:
            print(f"canary: work kept at {work}", file=sys.stderr)
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
