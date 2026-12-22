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
"""rc1_publish_check.py -- read-only checklist for the v2026.52 release publish folder.

The v2026.51 archive layout (GitHub release assets + SHA256SUMS) is the template:

  1bit-os-v2026.51.img.zst                          31a8cbb08703030c1d28257a26c154127b2289af862adb91d2f9a354d6411e2a
  1bit-engine_2026.51_amd64.deb                     6f6800e26d084edc08255d4bb71945c70672c258ab7ad383a43f25222c078275
  1bit-engine-2026.51-1.x86_64.rpm                  5a753d9022d4e8ea1975ffefb6a6d160b806da06f18fa01a82fbb531ec53ad51
  1bit-engine-2026.51-1-x86_64.pkg.tar.zst          19a94814e862df01dc659d5ed67f60df292e41d91a1fa0e93852d748b94349f5
  1bit-engine-2026.51-linux-x86_64.tar.zst          bf494aa5de0a77fd691205c456058cdb9e2b67e0ada8e84055232b2c69f6e4c7
  lemonade-onebit-v2026.51-linux-x86_64.tar.zst     794b2946ee720e09a11915a9559cb566e533d0d786a4f40961e4d398db5bac55
  SHA256SUMS                                        8f36c5c3471c57b641eb02d37c6fe5c520f08b9ebce48e4350c8dc3e640cc9f9
  SHA256SUMS.sig                                    (signature over SHA256SUMS bytes, key release-v3)

The v2026.52 publish folder must contain exactly the same eight names with 2026.52/v2026.52 in
place of 2026.51/v2026.51. The v2026.52 payload sha256 values are not known until the cut; the
expected values are therefore the folder's own signed SHA256SUMS. This script verifies, read-only:

  * exact file set: every expected name present, no missing, extra, symlink or subdirectory;
  * SHA256SUMS: exactly the six payload names once each, canonical `sha256sum` lines, and each
    payload file's actual sha256 equals its SHA256SUMS line (streamed, never written);
  * SHA256SUMS.sig: the 1bit release signature over these exact SHA256SUMS bytes, key
    release-v3 by default (override with --pub/--key-id for a rehearsal key);
  * optional --expected FILE: a recorded checklist of `sha256  name` lines (all eight files,
    e.g. from `--format sha256sum` saved at the cut or pasted from the release notes) pins every
    actual digest too.

Default output is the artifact-name + sha256 checklist; --format sha256sum emits the same list as
`sha256sum` lines (save it, then verify a copied folder with --expected FILE). Exit codes: 0 pass,
1 a checklist finding, 2 cannot tell / usage. The target folder is never modified.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys

RELEASE_V3_PUB = "47258f67b0b850cf6efe331957a6cdbac32a1212f04e290c95dfbaba69fb582b"
DEFAULT_KEY_ID = "release-v3"
SUMS_NAME = "SHA256SUMS"
SIG_NAME = "SHA256SUMS.sig"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
SUM_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def expected_names(tag, version, arch_version):
    """v2026.51 archive layout, with the release tag/versions substituted."""
    return [
        "1bit-os-%s.img.zst" % tag,
        "1bit-engine_%s_amd64.deb" % version,
        "1bit-engine-%s-1.x86_64.rpm" % version,
        "1bit-engine-%s-1-x86_64.pkg.tar.zst" % arch_version,
        "1bit-engine-%s-linux-x86_64.tar.zst" % version,
        "lemonade-onebit-%s-linux-x86_64.tar.zst" % tag,
        SUMS_NAME,
        SIG_NAME,
    ]


def sha256_file(path):
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
            size += len(b)
    return h.hexdigest(), size


def parse_sums(raw, payloads):
    """Return ({name: digest}, [errors]) for the six expected payload lines."""
    errors = []
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as e:
        return {}, ["SHA256SUMS is not ASCII: %s" % e]
    if "\r" in text:
        return {}, ["SHA256SUMS contains CR bytes; expected sha256sum LF lines"]
    lines = text.splitlines()
    found = {}
    for i, line in enumerate(lines, 1):
        m = SUM_LINE.fullmatch(line)
        if not m:
            errors.append("SHA256SUMS line %d is not '<64-hex><two spaces><name>': %r" % (i, line[:100]))
            continue
        digest, name = m.group(1), m.group(2)
        if name in found:
            errors.append("SHA256SUMS names %s more than once" % name)
            continue
        if name not in payloads:
            errors.append("SHA256SUMS names unexpected file %r" % name)
            continue
        found[name] = digest
    for name in payloads:
        if name not in found:
            errors.append("SHA256SUMS has no line for %s" % name)
    return found, errors


def load_release_sign():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "release_sign.py")
    spec = importlib.util.spec_from_file_location("onebit_release_sign", path)
    if spec is None or spec.loader is None:
        raise OSError("cannot load %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, path


def parse_pub(value):
    """--pub accepts 64-hex inline or a file containing one line of hex."""
    v = value.strip()
    if HEX64.fullmatch(v.lower()):
        return bytes.fromhex(v)
    with open(value, "r", encoding="ascii") as f:
        words = f.read().split()
    if not words or not HEX64.fullmatch(words[0].lower()):
        raise ValueError("--pub must be 64 hex characters or a file containing one public key hex line")
    return bytes.fromhex(words[0])


def parse_expected(path):
    with open(path, "r", encoding="ascii") as f:
        text = f.read()
    got = {}
    errors = []
    for i, line in enumerate(text.splitlines(), 1):
        if not line:
            continue
        m = SUM_LINE.fullmatch(line)
        if not m:
            errors.append("expected file line %d is not '<64-hex><two spaces><name>': %r" % (i, line[:100]))
            continue
        name, digest = m.group(2), m.group(1)
        if name in got:
            errors.append("expected file names %s more than once" % name)
            continue
        got[name] = digest
    return got, errors


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Read-only checklist for the v2026.52 release publish folder (layout from v2026.51 archive).",
        epilog="The folder must contain 1bit-os-<tag>.img.zst, the four 1bit-engine packages, "
               "lemonade-onebit-<tag>-linux-x86_64.tar.zst, SHA256SUMS and SHA256SUMS.sig.")
    ap.add_argument("dir", nargs="?", help="publish folder to verify (read-only)")
    ap.add_argument("--dir", dest="dir_opt", help="publish folder to verify (alternative to positional)")
    ap.add_argument("--tag", default="v2026.52", help="release tag (default: v2026.52)")
    ap.add_argument("--version", default=None, help="deb/rpm/tar version (default: tag without leading v)")
    ap.add_argument("--arch-version", default=None,
                    help="Arch package version (default: --version with ~ removed)")
    ap.add_argument("--expected", metavar="FILE",
                    help="recorded `sha256  name` checklist pinning all eight files' sha256")
    ap.add_argument("--pub", metavar="HEX|FILE", default=RELEASE_V3_PUB,
                    help="release public key hex or file (default: release-v3)")
    ap.add_argument("--key-id", default=DEFAULT_KEY_ID, help="expected signature key id (default: release-v3)")
    ap.add_argument("--format", choices=("text", "sha256sum", "tsv", "json"), default="text")
    args = ap.parse_args(argv)

    folder = args.dir_opt or args.dir
    if not folder:
        ap.error("give the publish folder as DIR or --dir DIR")
    if not os.path.isdir(folder):
        print("rc1_publish_check: cannot tell: not a directory: %s" % folder, file=sys.stderr)
        return 2
    if os.path.islink(folder):
        print("rc1_publish_check: cannot tell: publish folder is a symlink: %s" % folder, file=sys.stderr)
        return 2

    tag = args.tag
    if tag.startswith("v"):
        version = tag[1:]
    else:
        version = tag
    if args.version is not None:
        version = args.version
    arch_version = args.arch_version if args.arch_version is not None else version.replace("~", "")
    names = expected_names(tag, version, arch_version)
    payloads = names[:6]

    try:
        pub = parse_pub(args.pub)
    except (OSError, ValueError) as e:
        print("rc1_publish_check: cannot tell: %s" % e, file=sys.stderr)
        return 2
    if args.expected is not None:
        try:
            expected, exp_errs = parse_expected(args.expected)
        except OSError as e:
            print("rc1_publish_check: cannot tell: cannot read --expected %s: %s" % (args.expected, e), file=sys.stderr)
            return 2
    else:
        expected, exp_errs = None, []

    findings = []
    exp_set = set(names)
    try:
        entries = list(os.scandir(folder))
    except OSError as e:
        print("rc1_publish_check: cannot tell: cannot list %s: %s" % (folder, e), file=sys.stderr)
        return 2
    present = {e.name: e for e in entries}
    for e in entries:
        if e.name not in exp_set:
            findings.append("unexpected entry in publish folder: %s" % e.name)
        elif not e.is_file(follow_symlinks=False):
            findings.append("expected artifact is not a regular file: %s" % e.name)
    for name in names:
        if name not in present:
            findings.append("missing expected artifact: %s" % name)

    rows = []
    actual = {}
    for name in names:
        p = os.path.join(folder, name)
        if name in present and present[name].is_file(follow_symlinks=False):
            try:
                digest, size = sha256_file(p)
            except OSError as e:
                findings.append("cannot read %s: %s" % (name, e))
                continue
            actual[name] = digest
            rows.append({"name": name, "sha256": digest, "bytes": size})
        else:
            rows.append({"name": name, "sha256": None, "bytes": None})

    # SHA256SUMS: six payload lines, exact expected names, actual bytes match.
    sums_path = os.path.join(folder, SUMS_NAME)
    sig_path = os.path.join(folder, SIG_NAME)
    sums_digests = {}
    if SUMS_NAME in actual:
        try:
            with open(sums_path, "rb") as f:
                sums_raw = f.read()
        except OSError as e:
            findings.append("cannot read %s: %s" % (SUMS_NAME, e))
            sums_raw = None
        if sums_raw is not None:
            sums_digests, errs = parse_sums(sums_raw, set(payloads))
            findings.extend(errs)
    payload_ok = True
    for name in payloads:
        if name in actual and name in sums_digests:
            if actual[name] != sums_digests[name]:
                payload_ok = False
                findings.append("sha256 mismatch for %s: actual %s != SHA256SUMS %s"
                                % (name, actual[name], sums_digests[name]))
        elif name in sums_digests and name not in actual:
            payload_ok = False
        elif name in actual and name not in sums_digests:
            payload_ok = False

    # Signature over the exact SHA256SUMS bytes, by --key-id / --pub.
    sig_status = "NOT CHECKED"
    if SUMS_NAME in actual and SIG_NAME in actual:
        try:
            rs, rs_path = load_release_sign()
            parsed, why = rs._parse_sig(sig_path)
            if parsed is None:
                findings.append("%s: %s" % (SIG_NAME, why))
                sig_status = "FAIL: %s" % why
            else:
                if parsed.get("key") != args.key_id:
                    findings.append("%s key id is %r, expected %r" % (SIG_NAME, parsed.get("key"), args.key_id))
                ok, why = rs.verify(sums_path, sig_path, pub)
                if ok:
                    sig_status = "OK (%s)" % args.key_id
                else:
                    findings.append("signature check failed: %s" % why)
                    sig_status = "FAIL: %s" % why
        except Exception as e:  # cannot-tell for a broken sibling tool, not a folder finding
            print("rc1_publish_check: cannot tell: cannot verify signature with %s: %s" % (rs_path if 'rs_path' in locals() else 'release_sign.py', e), file=sys.stderr)
            return 2

    # Optional recorded checklist (all eight names + sha256).
    expected_ok = True
    if expected is not None:
        for e in exp_errs:
            findings.append(e)
            expected_ok = False
        for name in names:
            if name not in expected:
                findings.append("--expected has no sha256 line for %s" % name)
                expected_ok = False
            elif name in actual and actual[name] != expected[name]:
                findings.append("sha256 mismatch for %s vs --expected: actual %s != recorded %s"
                                % (name, actual[name], expected[name]))
                expected_ok = False
        for name in expected:
            if name not in exp_set:
                findings.append("--expected names unexpected file %r" % name)
                expected_ok = False

    passed = (not findings) and len(actual) == len(names) and payload_ok and sig_status.startswith("OK")

    if args.format == "sha256sum":
        for r in rows:
            if r["sha256"] is not None:
                print("%s  %s" % (r["sha256"], r["name"]))
    elif args.format == "tsv":
        print("artifact\tsha256\tbytes\trole")
        for r in rows:
            role = "payload" if r["name"] in payloads else ("signature" if r["name"] == SIG_NAME else "checksums")
            print("%s\t%s\t%s\t%s" % (r["name"], r["sha256"] or "MISSING", r["bytes"] if r["bytes"] is not None else "MISSING", role))
    elif args.format == "json":
        print(json.dumps({
            "dir": os.path.abspath(folder),
            "tag": tag,
            "expected": names,
            "rows": rows,
            "sha256sums_ok": payload_ok,
            "signature": sig_status,
            "expected_checklist_ok": expected_ok if expected is not None else None,
            "findings": findings,
            "pass": passed,
        }, indent=2))
    else:
        print("RC1 publish checklist: %s (layout from v2026.51 archive)" % tag)
        print("dir: %s" % os.path.abspath(folder))
        for r in rows:
            print("%-48s  %s  %s" % (r["name"], r["sha256"] or "MISSING".ljust(64),
                                     r["bytes"] if r["bytes"] is not None else "MISSING"))
        sums_ok = payload_ok and not any(f.startswith("SHA256SUMS") or f.startswith("sha256 mismatch for ")
                                         for f in findings)
        print("SHA256SUMS payloads: %s" % ("OK (6/6 match actual bytes)" if sums_ok else "CHECK FAILED"))
        print("SHA256SUMS.sig: %s" % sig_status)
        if expected is not None:
            print("recorded checklist (%s): %s" % (args.expected, "OK (8/8 match)" if expected_ok else "CHECK FAILED"))
        for f in findings:
            print("FINDING: %s" % f)
        print("RESULT: %s" % ("PASS" if passed else "FAIL"))

    if args.format in ("text", "json") and not passed:
        if args.format == "json":
            print("FINDING: see findings[]", file=sys.stderr)
    if not passed:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
