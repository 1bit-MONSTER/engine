#!/usr/bin/env bash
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
#
# tools/bench.py against `1bit serve` with tests/fake_backend.py behind it, without a GPU: two
# configs over two interleaved rounds, a table with the baseline and a delta, the JSON record,
# and no serve left running afterwards.
#
# usage: tests/bench_selftest.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: bench_selftest.sh path/to/1bit}
here=$(cd "$(dirname "$0")" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

# engine#2858: a bench table is only comparable to another if both name the build they came from. The JSON must carry a
# provenance stanza, and an unavailable value must be the explicit string "unknown" rather than an empty field a reader would
# take for a value -- the same rule `recorded_at` learned the hard way. No server needed: this asserts the helper directly.
# The heredoc exits nonzero when an arm fails, and its status is the arm -- without `|| fail=1` the script printed that
# FAIL and then printed PASS, rc 0 (measured: one arm forced to fail left the whole run green).
python3 - "$here/../tools" "$here/.." <<'INNER' || fail=1
import sys, subprocess
sys.path.insert(0, sys.argv[1])
import bench
p = bench.provenance()
real = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
ok = p["engine_rev"] == real and p["engine_dirty"] in ("yes", "no")
print("ok   bench.py names the build it measured" if ok else
      "FAIL bench.py provenance: engine_rev %r vs git %r, dirty %r" % (p["engine_rev"], real, p["engine_dirty"]))
q = bench.provenance("/nonexistent/binary-xyz", repo="/tmp")
ok2 = q["binary_sha256"] == "unknown" and q["engine_rev"] == "unknown"
print("ok   an unavailable provenance value is the explicit string unknown" if ok2 else
      "FAIL provenance of a missing binary/absent repo should be 'unknown', got %r" % (q,))
# The fork pin is the lowering HOST and it must be READ, not a placeholder (engine#2888: the stanza's only other
# provenance field could not be filled by anything before engine#2882 merges, so this is the one a lane can rely on
# today). Asserted against the gitlink itself rather than against a literal, so a pin bump moves this arm with it.
# cwd-independent: run git AT the checkout, because `ls-tree <path>` resolves the path against the current
# directory's prefix, so the same command issued from build/ matches build/third_party/llama.cpp and finds
# nothing (it read as a red arm the first time this test ran from a build directory).
pin = subprocess.run(["git", "ls-tree", "HEAD", "third_party/llama.cpp"], cwd=sys.argv[2],
                     capture_output=True, text=True).stdout.split()
ok3 = len(pin) >= 3 and p["llama_cpp_rev"] == pin[2]
print("ok   the fork pin is read out of the gitlink" if ok3 else
      "FAIL llama_cpp_rev %r vs gitlink %r" % (p.get("llama_cpp_rev"), pin[2] if len(pin) >= 3 else None))
ok5 = q["llama_cpp_rev"] == "unknown"
print("ok   an absent repo leaves the fork pin unknown too" if ok5 else
      "FAIL llama_cpp_rev should be unknown outside a checkout, got %r" % (q.get("llama_cpp_rev"),))
sys.exit(0 if (ok and ok2 and ok3 and ok5) else 1)
INNER

# engine#2858: the lowering is the field that made an 11.22 tok/s artifact read as a real measurement beside 56.5, and the
# first version of this stanza could only ever write "unknown" for it -- a second notion of provenance that never learned
# anything. A build tree that carries `bench-stamp.txt` must have its `loom` read through, and a tree without one must still
# say "unknown" rather than guessing. No server, no build: the stamp is three key=value lines.
python3 - "$here/../tools" "$scratch" <<'INNER' || fail=1
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import bench
scratch = pathlib.Path(sys.argv[2])

stamped = scratch / "stamped-tree"
(stamped / "bin").mkdir(parents=True)
(stamped / "1bit").write_text("#!/bin/sh\n")
(stamped / "bench-stamp.txt").write_text("engine=abc123def456\nloom=e095f1b3becf\nhost=box\nbuilt_at=2026-11-20T06:50:51Z\n")
p = bench.provenance(str(stamped / "1bit"), repo="/tmp")
# engine#4171: `bench.provenance()` reports the tree's RESOLVED path (it resolves the binary it was handed), so the
# comparison has to resolve the scratch path too. Unresolved, this arm reads FAIL wherever $TMPDIR is a symlink --
# strixhalo's `/tmp -> /initrd/mnt/tmpfs/tmp` is one -- for a provenance that is correct in every field it names, and
# the suite's exit code follows that FAIL, so no lane on such a box could use a green run as a signal at all.
ok = (p["loom_or_iree_rev"] == "e095f1b3becf" and p["stamp_built_at"] == "2026-11-20T06:50:51Z"
      and p["stamp_tree"] == str(stamped.resolve()))
print("ok   the provenance carries the build tree's own lowering" if ok else
      "FAIL provenance ignored the tree's stamp: %r" % (p,))

plain = scratch / "plain-tree"
(plain / "bin").mkdir(parents=True)
(plain / "1bit").write_text("#!/bin/sh\n")
q = bench.provenance(str(plain / "1bit"), repo="/tmp")
ok2 = q["loom_or_iree_rev"] == "unknown" and q["stamp_tree"] == "unknown"
print("ok   a tree with no stamp says unknown rather than guessing" if ok2 else
      "FAIL a stamp-less tree produced %r" % (q,))

# and the tree whose stamp names a different checkout is distinguishable from one that matches: that is the case
# #2858 could not tell apart at all.
ok3 = q["stamp_matches_checkout"] == "unknown"
print("ok   and it does not claim a match it cannot check" if ok3 else
      "FAIL a stamp-less tree claimed a match: %r" % (q["stamp_matches_checkout"],))
# The stamp half and the pin half are independent: the pin is the lowering HOST (a gitlink, always readable) and the
# stamp is the emitting COMPILER (written by engine#2882's job, so "unknown" until that merges). This arm exists
# because the first resolution of the merge conflict put the pin read INSIDE `if tree is not None`, so every
# unstamped tree silently lost it -- the "a field that only fires in one branch" shape this stanza keeps fixing.
real = bench.provenance(repo=sys.argv[1].rsplit("/tools", 1)[0])
ok4 = real["llama_cpp_rev"] != "unknown"
print("ok   the fork pin is read without a stamp" if ok4 else
      "FAIL a checkout with no stamp dropped its fork pin: %r" % (real.get("llama_cpp_rev"),))
sys.exit(0 if (ok and ok2 and ok3 and ok4) else 1)
INNER

python3 - "$scratch/plain.gguf" <<'PY'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
kv = s("general.architecture") + struct.pack("<I", 8) + s("llama")
open(sys.argv[1], "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv)
PY

out=$(python3 "$here/../tools/bench.py" -m "$scratch/plain.gguf" --onebit "$bin" --rounds 2 --prompt-reps 2 \
      --decode-reps 1 --decode-tokens 8 --prompt-chars 2000 --log-dir "$scratch/logs" --json "$scratch/out.json" \
      --config "a=--device cpu --llama-server $here/fake_backend.py" \
      --config "b=--device cpu --llama-server $here/fake_backend.py --no-recipes" 2>"$scratch/err")
echo "$out"
check "a row per config" '[[ "$out" == *"| a | "* ]] && [[ "$out" == *"| b | "* ]]'
check "the second is measured against the first" '[[ "$out" == *"(+0.0%)"* ]]'
check "the JSON holds 2 rounds x 2 prompt runs per config" \
    '[ "$(python3 -c "import json; r=json.load(open(\"$scratch/out.json\")); print(len(r[\"results\"][\"b\"][\"prompt\"]))")" = 4 ]'
# engine#2858: the stanza must name the binary that was measured, not an option from the config line -- the first
# version hashed the string "--device", so the sha and the build tree's stamp were both unreachable.
check "the JSON names the binary that was measured" \
    '[ "$(python3 -c "import json; p=json.load(open(\"$scratch/out.json\"))[\"provenance\"]; print(p[\"binary\"] != \"unknown\" and p[\"binary_sha256\"] != \"unknown\")")" = True ]'
# engine#4109: every round also records what else held a compute queue, so a row carries the state of the
# box it was taken on. The fake backend needs no GPU, so the honest expectation here is a witness that exists
# and is well formed — not that the box was quiet.
# The witness now also records what it cost to sample (`samples`, `sample_ms`, `max_sample_ms`, `samples_error`)
# and the holders it saw DURING the round (`during`). This arm asked for exactly ["after","before","round"] until
# 12-11, so it failed the moment those fields landed -- an exact-set assertion on a dict that grows is a red CI
# job, not a check. It now requires the three it exists for to be present and asserts the sampling fields too:
# `samples >= 2` is "the first and last instant were sampled", which is the cover this witness claims.
check "each round carries a box witness" \
    '[ "$(python3 -c "import json; w=json.load(open(\"$scratch/out.json\"))[\"results\"][\"b\"][\"witness\"]; k=w[0]; print(len(w), {\"after\",\"before\",\"round\",\"during\",\"samples\",\"sample_ms\",\"max_sample_ms\"} <= set(k), sorted(k[\"before\"]) == [\"foreign\",\"render_only\",\"sclk_mhz\",\"temp_c\"], k[\"samples\"] >= 2)")" = "2 True True True" ]'
check "the JSON says whether the box was shared" \
    '[ "$(python3 -c "import json; print(\",\".join(json.load(open(\"$scratch/out.json\"))[\"box_shared\"]))")" = "a,b" ]'
# A witness that died must not cost the run its JSON: `box_shared` is built from every round's witness, and
# an error witness has no holder keys at all (engine#4109 review).
check "an error witness degrades to \"nothing seen\", it does not lose the JSON" \
    '[ "$(cd "$here/../tools" && python3 -c "import bench; print(bench.box_shared_of({\"a\": {\"witness\": [{\"round\": 1, \"before\": {\"error\": \"x\"}, \"after\": {\"error\": \"x\"}}]}}, [(\"a\", []), (\"b\", [])]))")" = "{}" ]'
# …and --strict-render has to mean the same thing in the record as in the warning it prints, or a run says
# "the box was shared" on the console and "[]" in the machine-readable file for the same measurement.
check "--strict-render counts a render-only holder in box_shared too" \
    '[ "$(cd "$here/../tools" && python3 -c "import bench; w={\"witness\": [{\"round\": 1, \"before\": {\"foreign\": [], \"render_only\": [{\"pid\": 600, \"cmd\": \"Xwayland\", \"devs\": [\"/dev/dri/renderD128\"]}]}}]}; print(len(bench.box_shared_of({\"a\": w}, [(\"a\", [])], False)), len(bench.box_shared_of({\"a\": w}, [(\"a\", [])], True)))")" = "0 1" ]'
# engine#3847: rows are measured in-process, and that route reports no `timings`. bench.py then times the
# request itself (non-streaming usage.prompt_tokens / wall for prompt, streamed chunk spacing for decode)
# and says so, in the table and in the JSON, rather than failing with "a llama-server route is needed".
out2=$(FAKE_BACKEND_NO_TIMINGS=1 python3 "$here/../tools/bench.py" -m "$scratch/plain.gguf" --onebit "$bin" --rounds 1 \
       --prompt-reps 1 --decode-reps 1 --decode-tokens 8 --prompt-chars 500 --log-dir "$scratch/logs2" \
       --json "$scratch/out2.json" --config "c=--device cpu --llama-server $here/fake_backend.py" 2>>"$scratch/err")
check "a route without timings is timed by the client and labelled" '[[ "$out2" == *"timed by this client"* ]]'
check "the client-timed JSON carries timing=client and positive rates" \
    '[ "$(python3 -c "import json; r=json.load(open(\"$scratch/out2.json\"))[\"results\"][\"c\"]; print(r[\"timing\"] == [\"client\"] and r[\"prompt\"][0] > 0 and r[\"code\"][0] > 0)")" = True ]'
check "a server-timed run keeps the server rates and says so" \
    '[ "$(python3 -c "import json; r=json.load(open(\"$scratch/out.json\"))[\"results\"][\"a\"]; print(r[\"timing\"] == [\"server\", \"server\"] and r[\"prompt\"][0] == 500.0)")" = True ]'
# engine#3849 / #4695: a serve-through fallback answers /health with `served_through`; bench.py must record it in
# the JSON (null for a native serve) so a fallback row can never be read as a native measurement. Hermetic fake
# `1bit` here (no GPU, no real serve): one config served through Lemonade, one native.
cat > "$scratch/fake-onebit" <<'PY'
#!/usr/bin/env python3
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
through = "--fake-through" in sys.argv
ST = {"recipe": "llamacpp", "backend": "vulkan", "version": "b0000-fake", "native": False, "reason": "test"}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body, ctype="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") in ("/health", "/v1/health"):
            d = {"status": "ok"}
            if through:
                d["served_through"] = ST
            self._send(json.dumps(d).encode())
        else:
            self._send(b"{}")

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send(json.dumps({"choices": [{"message": {"content": "Paris"}}],
                               "timings": {"prompt_per_second": 100.0, "predicted_per_second": 10.0}}).encode())

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
PY
chmod +x "$scratch/fake-onebit"
python3 "$here/../tools/bench.py" -m "$scratch/plain.gguf" --onebit "$scratch/fake-onebit" --rounds 2 --prompt-reps 1 \
    --decode-reps 1 --decode-tokens 4 --prompt-chars 200 --log-dir "$scratch/logs3" --json "$scratch/through.json" \
    --config "through=--fake-through" --config "native=" > /dev/null 2> "$scratch/through.err"
check "a native serve records served_through as null" \
    '[ "$(python3 -c "import json; print(json.load(open(\"$scratch/through.json\"))[\"results\"][\"native\"][\"served_through\"] is None)")" = True ]'
check "a served-through serve carries /health's served_through in the JSON" \
    '[ "$(python3 -c "import json; r=json.load(open(\"$scratch/through.json\"))[\"results\"][\"through\"][\"served_through\"]; print(r == {\"recipe\": \"llamacpp\", \"backend\": \"vulkan\", \"version\": \"b0000-fake\", \"native\": False, \"reason\": \"test\"})")" = True ]'
check "a served-through row says so on stderr, not only in the JSON" \
    'grep -q "served through Lemonade, not native" "$scratch/through.err" && grep -q "through: llamacpp/vulkan/b0000-fake" "$scratch/through.err"'
check "no serve left running" '! pgrep -f "serve -m $scratch/plain.gguf" >/dev/null'

if [ $fail -ne 0 ]; then cat "$scratch/err"; for f in "$scratch"/logs/*.log; do echo "--- $f"; cat "$f"; done; echo FAIL; exit 1; fi
echo PASS
