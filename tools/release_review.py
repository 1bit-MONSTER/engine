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
"""Verify the owner's private Daybreak review before publishing an engine tag."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_sign
from rc1_publish_check import DEFAULT_KEY_ID, RELEASE_V3_PUB

REPO = "1bit-MONSTER/engine"


def unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("duplicate review field")
    return data


def check(directory, repo, tag, commit):
    path = directory / "review.json"
    raw = release_sign._read_sums(str(path))
    ok, key = release_sign.verify_bytes(
        raw, str(path), str(path) + ".sig", bytes.fromhex(RELEASE_V3_PUB),
        release_sign.DOMAINS["security-review"])
    if not ok or key != DEFAULT_KEY_ID:
        raise ValueError("untrusted review signature")
    review = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    if repo != REPO or not re.fullmatch("[0-9a-f]{40}", commit) or not tag:
        raise ValueError("invalid release target")
    fixed = dict(schema="1bit-daybreak-v1", repository=repo, tag=tag,
                 target_commit_sha=commit, status="completed", decision="approved")
    if not isinstance(review, dict) or set(review) != set(fixed) | {
            "run_id", "reviewer", "unresolved_blockers", "evidence_sha256"}:
        raise ValueError("incomplete or unexpected review fields")
    if any(review[k] != v for k, v in fixed.items()):
        raise ValueError("review incomplete or for a different release")
    for field in ("run_id", "reviewer"):
        if not isinstance(review[field], str) or not review[field].strip():
            raise ValueError("missing review identity")
    count = review["unresolved_blockers"]
    if type(count) is not int or count != 0:
        raise ValueError("unresolved release blockers")
    evidence = directory / "evidence.md"
    with evidence.open("rb") as f:
        body = f.read(1048577)
    if not body.strip() or len(body) > 1048576 or hashlib.sha256(body).hexdigest() != review["evidence_sha256"]:
        raise ValueError("missing or changed review evidence")
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("repository")
    parser.add_argument("tag")
    parser.add_argument("commit")
    args = parser.parse_args()
    try:
        digest = check(args.directory, args.repository, args.tag, args.commit)
    except (ValueError, OSError) as exc:
        print("Security review refused:", exc, file=sys.stderr)
        return 1
    print("Signed security review verified", args.commit, args.tag, digest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
