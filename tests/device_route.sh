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
# Which device `1bit serve` starts a plain .gguf on, without a GPU (RFC #213 stage 3: HRX only,
# no Vulkan, no ROCm):
#   - --device cpu: llama-server with no GPU layers or GPU operations,
#   - --device auto: HRX0 in a build with HRX, the CPU in one without (CI),
#   - --device auto with --mtp: the same route (HRX drafts on HRX0 now; it used to keep Vulkan),
#   - --device auto with --mmproj: the same route as a plain file (HRX0 is unverified for vision,
#     an open RFC #213 gate to check on ZAYA1-VL),
#   - Qwen3.8-Flash-Next's qwen4exp (ported to HRX at llama.cpp pin e57beb97) takes the same route
#     as a plain file,
#   - a mapped architecture the registry lists for HRX takes the same route: Zyphra Zamba2 was the
#     example of an *unmapped* one until the 2026-11-05 pin bump (817d0815b) mapped zamba2/zamba/
#     blackmamba, so it is a positive row now,
#   - an architecture our llama.cpp does not build (not in registry/architectures.json's
#     gguf_architectures.hrx: a made-up one) is refused with a pointer to Lemonade's
#     llamacpp backend, under auto and when asked for by name,
#   - --moe-slots is refused as not in this build on builds without the HRX streamer; an HRX source
#     build (ONEBIT_MOE_STREAMING_HRX) routes it to HRX0 with the streamer env/flags, and refuses --device cpu,
#   - --parallel 4 on a gated delta-net model: in a build with HRX, auto serves it on HRX0 with one
#     slot and says why; --device cpu keeps -np 4,
#   - an H32 file (onebit.hadamard_q4_0, a dropped format) is refused by name,
#   - --device vulkan / rocm / zinc / mlx and the removed flags (--lean, --adaptive, --long-model,
#     --prefill-device, --zinc, --mlx-server) are refused with the reason.
#
# usage: tests/device_route.sh path/to/1bit
set -uo pipefail

bin=${1:?usage: device_route.sh path/to/1bit}
# The `--device auto` cases below check the CPU/HRX decision for fake GGUFs. On a box whose GPU earns an in-process
# route (Intel Arc -> vulkan, engine#4980; NVIDIA -> cuda, engine#3883) auto would pick that GPU instead (measured on
# sliger's Arc B580), so hide those devices; the explicit --device vulkan block re-shows Vulkan for its own checks.
export CUDA_VISIBLE_DEVICES=
export GGML_VK_VISIBLE_DEVICES=
scratch=$(mktemp -d)
trap 'kill -9 $pid 2>/dev/null; wait $pid 2>/dev/null; rm -rf "$scratch"' EXIT
pid=
fail=0
check() { if eval "$2"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi; }

python3 - "$scratch" <<'PY'
import struct, sys
def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
ctx8k = s("llama.context_length") + struct.pack("<I", 4) + struct.pack("<I", 8192)
for name, arch, extra in (("plain", "llama", b""), ("ctx8k", "llama", ctx8k), ("flashnext", "qwen4exp", b""), ("zamba", "zamba2", b""),
                          ("domynedge", "domynedge", b""), ("nemochonk", "nemochonk", b""),
                          ("madeup", "not-an-arch", b""), ("renamed", "metis", b""), ("delta", "qwen35", b""),
                          ("h32", "qwen35", s("onebit.hadamard_q4_0") + struct.pack("<I", 5) + struct.pack("<i", 32))):
    kv = s("general.architecture") + struct.pack("<I", 8) + s(arch) + extra
    open(f"{sys.argv[1]}/{name}.gguf", "wb").write(b"GGUF" + struct.pack("<IQQ", 3, 0, 2 if extra else 1) + kv)

def fixture(name, metadata):
    kv = b"".join(s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<II", 4, v))
                  for k, v in metadata.items())
    with open(f"{sys.argv[1]}/{name}.gguf", "wb") as out:
        out.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(metadata)) + kv)

fixture("reader", {"general.architecture": "qwen35", "general.name": "DT-OCR-1.0"})
vision = {"general.architecture": "clip", "general.type": "mmproj", "general.name": "DT-OCR-1.0",
          "clip.vision.patch_size": 16, "clip.vision.spatial_merge_size": 2}
fixture("tower", vision)
for size in (24, 32, 48):
    model = f"Uni-Merge-Qwen3.5-0.8B-DomainMix-{size}in1"
    fixture(f"mix{size}", {"general.architecture": "qwen35", "general.name": model})
    fixture(f"proj{size}", {**vision, "general.name": model})
fixture("merge27", {"general.architecture": "qwen35", "general.name": "Uni-Merge-Qwen3.8-27B-General-10in1"})
# #5025's publisher names its tower Champ_Dl, not the text model.
p27 = {**vision, "general.name": "Champ_Dl", "clip.projector_type": "qwen3vl_merger", "clip.vision.projection_dim": 5120}
fixture("proj27", p27)
fixture("wrong-width", {**p27, "clip.vision.projection_dim": 4096})
fixture("wrong-kind", {**p27, "clip.projector_type": "other"})
fixture("limited27", {**p27, "clip.vision.image_min_pixels": 32768})
fixture("named-limit", {**vision, "clip.vision.image_min_pixels": 32768})
fixture("named-cap", {**vision, "clip.vision.image_max_pixels": 32768})
fixture("other-grid", {**vision, "clip.vision.patch_size": 14})
fixture("other-tower", {**vision, "general.name": "Other"})
PY
: > "$scratch/head.gguf"

cat > "$scratch/backend.py" <<'PY'
#!/usr/bin/env python3
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
argv = sys.argv[1:]
port = int(argv[argv.index("--port") + 1])
env = {k: os.environ.get(k) for k in ("ONEBIT_MOE_FILE", "ONEBIT_MOE_SLOTS", "ONEBIT_MOE_PREFETCH",
                                         "ONEBIT_MOE_PREDICT", "ONEBIT_MOE_SUBST")}
open(os.environ["RECORD"], "w").write(json.dumps({"argv": argv, "env": env}))
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        b = b'{"status":"ok"}'
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
HTTPServer(("127.0.0.1", port), H).serve_forever()
PY
chmod +x "$scratch/backend.py"

run() {  # <record> <model> [serve args]
    # --port 0: the kernel picks and serve reports it; this test reads the backend's record file, so it needs no
    # readiness parse - and nothing is picked and released before serve binds (engine #1444/#1485)
    # --llama-child: the row's subject is which DEVICE the route chose, and it reads that from the llama-server argv the
    # backend records. Since engine#3847/P2 (owner 12-13 16:00) a GGUF on hrx/cpu is served in-process unless the child
    # is named, and an in-process route starts no backend to record -- so the row asks for the child explicitly, which is
    # the flag the release keeps for exactly this.
    RECORD="$1" "$bin" serve -m "$scratch/$2.gguf" --port 0 --llama-child --llama-server "$scratch/backend.py" "${@:3}" >"$1.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 100); do [ -s "$1" ] && break; kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    kill -9 "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
}
field() { python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print(eval(sys.argv[2]))' "$1" "$2"; }
after() { field "$1" "r[\"argv\"][r[\"argv\"].index(\"$2\")+1] if \"$2\" in r[\"argv\"] else None"; }
# refused <expected text> <model> [serve args]: serve exits at once, non-zero, saying so
refused() {
    local out rc
    out=$(RECORD="$scratch/refused.json" timeout 20 "$bin" serve -m "$scratch/$2.gguf" --port 1 --llama-child \
          --llama-server "$scratch/backend.py" "${@:3}" 2>&1)
    rc=$?
    [ "$rc" != 0 ] && [ "$rc" != 124 ] && [[ "$out" == *"$1"* ]] || { echo "     got (exit $rc): $out"; return 1; }
}

run "$scratch/cpu.json" plain --device cpu
check "--device cpu runs no GPU layers" '[ "$(after "$scratch/cpu.json" -ngl)" = 0 ]'
check "  and explicitly excludes every offload device" '[ "$(after "$scratch/cpu.json" --device)" = none ]'
check "  and disables operation offload" '[ "$(field "$scratch/cpu.json" "\"--no-op-offload\" in r[\"argv\"]")" = True ]'
run "$scratch/cpu-mmproj.json" plain --device cpu --mmproj "$scratch/head.gguf"
check "  and keeps a projector on CPU" '[ "$(field "$scratch/cpu-mmproj.json" "\"--no-mmproj-offload\" in r[\"argv\"]")" = True ]'

# engine#4975: the DT-OCR floor belongs to the matching pair, independent of filenames.
unset LLAMA_ARG_IMAGE_MIN_TOKENS LLAMA_ARG_IMAGE_MAX_TOKENS
run "$scratch/ocr.json" reader --device cpu --mmproj "$scratch/tower.gguf"
check "DT-OCR uses the processor's 64-token minimum" '[ "$(after "$scratch/ocr.json" --image-min-tokens)" = 64 ]'
# engine#5047: require the exact checkpoint pair even within the same family.
for size in 24 32; do
    run "$scratch/mix-$size.json" "mix$size" --device cpu --mmproj "$scratch/proj$size.gguf"
    check "DomainMix ${size}in1 uses the processor's 64-token minimum" '[ "$(after "$scratch/mix-$size.json" --image-min-tokens)" = 64 ]'
done
for pair in "24 32" "32 24" "48 48"; do
    read -r model tower <<< "$pair"
    run "$scratch/mix-$model-$tower.json" "mix$model" --device cpu --mmproj "$scratch/proj$tower.gguf"
    check "no override on DomainMix model $model and projector $tower" '[ "$(after "$scratch/mix-$model-$tower.json" --image-min-tokens)" = None ]'
done
run "$scratch/27.json" merge27 --device cpu --mmproj "$scratch/proj27.gguf"
check "Uni-Merge 27B uses its processor's 64-token minimum" '[ "$(after "$scratch/27.json" --image-min-tokens)" = 64 ]'
for pair in "merge27 wrong-width" "merge27 wrong-kind" "merge27 limited27" "merge27 proj24" "mix24 proj27" "delta proj27"; do
    read -r model tower <<< "$pair"
    run "$scratch/test-$model-$tower.json" "$model" --device cpu --mmproj "$scratch/$tower.gguf"
    check "no override on $model with $tower" '[ "$(after "$scratch/test-$model-$tower.json" --image-min-tokens)" = None ]'
done
LLAMA_ARG_IMAGE_MAX_TOKENS=32 run "$scratch/limit27.json" merge27 --device cpu --mmproj "$scratch/proj27.gguf"
check "Uni-Merge 27B respects caller limits" '[ "$(after "$scratch/limit27.json" --image-min-tokens)" = None ]'
for tower in named-limit named-cap other-grid other-tower; do
    run "$scratch/$tower.json" reader --device cpu --mmproj "$scratch/$tower.gguf"
    check "DT-OCR leaves $tower alone" '[ "$(after "$scratch/$tower.json" --image-min-tokens)" = None ]'
done
run "$scratch/other-reader.json" delta --device cpu --mmproj "$scratch/tower.gguf"
check "other qwen35 models retain their defaults" '[ "$(after "$scratch/other-reader.json" --image-min-tokens)" = None ]'
LLAMA_ARG_IMAGE_MIN_TOKENS=32 run "$scratch/explicit.json" reader --device cpu --mmproj "$scratch/tower.gguf"
check "explicit image minimum wins" '[ "$(after "$scratch/explicit.json" --image-min-tokens)" = None ]'
LLAMA_ARG_IMAGE_MAX_TOKENS=32 run "$scratch/capped.json" reader --device cpu --mmproj "$scratch/tower.gguf"
check "avoid conflicting with an explicit image cap" '[ "$(after "$scratch/capped.json" --image-min-tokens)" = None ]'

hrx=0
if grep -q "^ONEBIT_HRX:BOOL=ON" "$(dirname "$bin")/CMakeCache.txt" 2>/dev/null; then hrx=1; fi
expected=None where="the CPU"   # the build's CMake cache says whether it has HRX
if [ $hrx = 1 ]; then expected=HRX0 where=HRX0; fi

run "$scratch/auto.json" plain
check "--device auto runs a plain .gguf on $where (this build)" '[ "$(after "$scratch/auto.json" --device)" = "$expected" ]'
check "  default route is opt-in: no ONEBIT_MOE_* env without --moe-slots" 'field "$scratch/auto.json" '"'"'r["env"]["ONEBIT_MOE_SLOTS"] is None and r["env"]["ONEBIT_MOE_FILE"] is None'"'"' | grep -q True'
run "$scratch/mtp.json" plain --mtp "$scratch/head.gguf"
check "--device auto runs --mtp on $where" '[ "$(after "$scratch/mtp.json" --device)" = "$expected" ] && [ "$(after "$scratch/mtp.json" -md)" = "$scratch/head.gguf" ]'
run "$scratch/mmproj.json" plain --mmproj "$scratch/head.gguf"
check "--device auto runs --mmproj on $where" '[ "$(after "$scratch/mmproj.json" --device)" = "$expected" ] && [ "$(after "$scratch/mmproj.json" --mmproj)" = "$scratch/head.gguf" ]'

run "$scratch/flashnext.json" flashnext
check "--device auto runs Flash-Next (qwen4exp) on $where" '[ "$(after "$scratch/flashnext.json" --device)" = "$expected" ]'
run "$scratch/zamba.json" zamba
check "Zyphra Zamba2 (mapped since the 817d0815b pin bump) routes like a plain file: $where" '[ "$(after "$scratch/zamba.json" --device)" = "$expected" ]'
# the backport this branch lands (llama.cpp 83d469e2, docs/model-coverage.md): serve must pass it through to
# llama-server like any other accepted architecture, not refuse it, and not answer it as a near-miss spelling
run "$scratch/domyn.json" domynedge
check "Domyn Edge (domynedge, backported in llama.cpp 83d469e2) routes like a plain file: $where" '[ "$(after "$scratch/domyn.json" --device)" = "$expected" ]'
check "  and is not answered as a near-miss of another architecture" '[ -s "$scratch/domyn.json.log" ] && ! grep -q "did you mean" "$scratch/domyn.json.log"'
# engine#3847 (#3866 row): nemochonk's HRX0 small-activation fault is fixed by fork #758 (dense/routed F32 WMMA
# dynamic activation prescale). With that fix in the pin, serve routes nemochonk like any other mapped architecture:
# HRX on an HRX build under --device auto, with no CPU-route label.
run "$scratch/nemochonk.json" nemochonk --device auto
check "NemoChonk (nemochonk) routes like a plain file: $where" '[ "$(after "$scratch/nemochonk.json" --device)" = "$expected" ]'
check "  and its load line carries no CPU-route guard label" '! grep -q "CPU route: nemochonk is not placed on HRX" "$scratch/nemochonk.json.log"'
check "  and any architecture the registry does not list" 'refused "architecture \"not-an-arch\" is not one the pinned llama.cpp builds" madeup'
# The accepted count is not a constant of this test: CMakeLists.txt compiles kHrxGgufArchs (and so
# serve's hrx_arch_count()) from registry/architectures.json's gguf_architectures.hrx. Derive it from that
# same field, so a pin bump that adds a family cannot leave this row asserting the previous number
# (engine#3938: the MiniCPM5 MoE pin bump took it from 174 to 175).
src=$(cd "$(dirname "$0")/.." && pwd)
n_accepted=$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["gguf_architectures"]["hrx"]))' \
    "$src/registry/architectures.json")
check "  the refusal says how many it does accept ($n_accepted)" \
    'refused "('"$n_accepted"' accepted, registry/architectures.json)" madeup'
check "  and points at the drift guard and the coverage page" 'refused "tools/ci/arch_drift_check.py" madeup && refused "docs/model-coverage.md" madeup'
# The example used to be zaya1 -> zaya. The 2026-12-09 pin bump made zaya1 an accepted arch too, so the rename case
# now uses metis -> metis16, which the pinned build still does not accept under the short name.
check "  a renamed family is answered with the accepted spelling" 'refused "did you mean \"metis16\"?" renamed'
check "an H32 file is refused by name" 'refused "H32 file" h32'
check "  on --device hrx too" 'refused "dropped that format" h32 --device hrx'
hrx_moe=0
if [ $hrx = 1 ] && ! grep -q '^ONEBIT_BINARY_DROP_HRX_BIN:[^=]*=.' "$(dirname "$bin")/CMakeCache.txt" 2>/dev/null; then
    hrx_moe=1
fi
if [ $hrx_moe = 1 ]; then
    run "$scratch/moe.json" plain --moe-slots 64
    check "--moe-slots on an HRX source build routes to HRX0" '[ "$(after "$scratch/moe.json" --device)" = HRX0 ]'
    check "  and passes the streamer placement flags" '[ "$(after "$scratch/moe.json" -ot)" = "exps=CPU,per_layer_token_embd=CPU" ] && [ "$(after "$scratch/moe.json" --load-mode)" = mmap ]'
    check "  and --no-host --no-repack" 'field "$scratch/moe.json" '"'"'"--no-host" in r["argv"] and "--no-repack" in r["argv"]'"'"' | grep -q True'
    check "  and exports ONEBIT_MOE_FILE/SLOTS/PREFETCH" 'field "$scratch/moe.json" '"'"'r["env"]["ONEBIT_MOE_FILE"].endswith("/plain.gguf") and r["env"]["ONEBIT_MOE_SLOTS"] == "64" and r["env"]["ONEBIT_MOE_PREFETCH"] == "0"'"'"' | grep -q True'
    check "--moe-slots with --device cpu is refused by name" 'refused "--moe-slots works with --device hrx" plain --moe-slots 64 --device cpu'
else
    check "--moe-slots is refused as not in this build" 'refused "--moe-slots is not available in this build" plain --moe-slots 64'
    check "  under auto too, naming HRX source builds" 'refused "HRX source builds" plain --moe-slots auto --device auto'
fi
if [ $hrx = 1 ]; then
    run "$scratch/delta.json" delta --parallel 4
    check "--parallel 4 on a gated delta-net model under auto: HRX0 with one slot" '[ "$(after "$scratch/delta.json" --device)" = HRX0 ] && [ "$(after "$scratch/delta.json" -np)" = 1 ]'
    check "  and a warning that says why" 'grep -q "HRX0 is served with one slot" "$scratch/delta.json.log"'
fi
run "$scratch/deltacpu.json" delta --parallel 4 --device cpu
check "--device cpu keeps --parallel 4 on a gated delta-net model" '[ "$(after "$scratch/deltacpu.json" -np)" = 4 ]'
for dev in rocm zinc mlx; do
    check "--device $dev is refused as removed" 'refused "--device $dev was removed" plain --device $dev'
done
# In-process llama-serve is optional. Never load weights here. A missing GPU must fail
# before the loader reaches the synthetic, metadata-only input, even with HRX visible.
cli_help=$(timeout 20 "$bin" --help 2>&1)
cli_rc=$?
check "the CLI advertises its compiled commands" '[ "$cli_rc" -eq 0 ] && [[ "$cli_help" == *"serve "* ]]'
if [[ "$cli_help" == *"llama-serve --model "* ]]; then
    unavailable=$(timeout 20 "$bin" llama-serve --model "$scratch/plain.gguf" --device Vulkan999999 --ngl 999 --port 0 2>&1)
    unavailable_rc=$?
    check "llama-serve refuses a missing Vulkan device before model load" \
          '[ "$unavailable_rc" -eq 1 ] && [[ "$unavailable" == *"requested GPU device is unavailable: Vulkan999999"* ]]'
    cpu_only=$(timeout 20 "$bin" llama-serve --model "$scratch/plain.gguf" --device Vulkan0 --ngl 0 --port 0 2>&1)
    cpu_only_rc=$?
    check "llama-serve refuses a GPU request with zero offload" \
          '[ "$cpu_only_rc" -eq 2 ] && [[ "$cpu_only" == *"--device requires a GPU name and nonzero --ngl"* ]]'
fi
# P3 (owner ruling 12-15 on RFC #213): Vulkan is selectable again, so it must NOT be refused as removed. Which
# message an operator gets depends on the tree, and each arm is deterministic in its own: a build with the module
# beside the binary gets past this check (the launch arm is the follow-up, so it stops at the .gguf gate), and a
# build without one is told the option that makes it, not that the device is gone.
if [ -e "$(dirname "$bin")/libggml-vulkan.so" ]; then
    unset GGML_VK_VISIBLE_DEVICES   # this block is about the module's own device (hidden above for the auto cases)
    check "--device vulkan with the module present is not refused as removed" \
          '! refused "--device vulkan was removed" plain --device vulkan'
    # P3: and it must launch THIS binary's in-process surface, not an external llama-server (the module is resolved
    # from the executable's own directory, so only `1bit` can open the copy that sits beside it). --print-backend is
    # the device-free way to inspect that argv, which is why the vulkan device is a llama.cpp surface to it.
    pb=$(timeout 20 "$bin" serve -m "$scratch/plain.gguf" --device vulkan --print-backend --port 0 2>&1)
    # The argv carries the RESOLVED path (/proc/self/exe), so compare against that: a relative $bin -- CTest passes
    # absolute, a person typing ./build/1bit does not -- made this arm fail spuriously (review on #4373, and the
    # reviewer hit it twice before I did).
    bin_real=$(realpath "$bin")
    check "--device vulkan launches this binary's own llama-serve" '[[ "$pb" == *"llama-serve"* && "$pb" == *"$bin_real"* ]]'
    check "--device vulkan pins the llama-serve child to Vulkan0 even with HRX installed" \
          '[[ "$pb" == *"\"--device\",\"Vulkan0\""* ]]'
    check "  ... with the device ngl and no llama-server-only flag" '[[ "$pb" == *"\"--ngl\",\"999\""* ]] && [[ "$pb" != *"--cache-reuse"* ]]'
    # review on #4995: the in-process surface takes --model/--ctx/--alias/--reasoning-budget only, so a projector,
    # a drafter or a slot count is REFUSED by name instead of dropped on the floor.
    check "--device vulkan refuses --mmproj instead of dropping it" \
          'refused "--device vulkan does not take --mmproj" plain --device vulkan --mmproj "$scratch/plain.gguf"'
    check "--device vulkan refuses --parallel 4 instead of dropping it" \
          'refused "--device vulkan does not take --parallel 4" plain --device vulkan --parallel 4'
    # engine#4980 follow-up: the Vulkan arm goes through admit::default_ctx like every other route, not literal 4096.
    # ctx8k.gguf's own context is 8192, so no --ctx-size must pass 8192 (not literal 4096 and not 0); an explicit
    # --ctx-size 16384 still wins.
    pb_ctx=$(timeout 20 "$bin" serve -m "$scratch/ctx8k.gguf" --device vulkan --print-backend --port 0 2>&1)
    check "--device vulkan: no --ctx-size uses the default context (8192), not literal 4096 or 0" \
          '[[ "$pb_ctx" == *"\"--ctx\",\"8192\""* ]]'
    pb_explicit=$(timeout 20 "$bin" serve -m "$scratch/ctx8k.gguf" --device vulkan --ctx-size 16384 --print-backend --port 0 2>&1)
    check "--device vulkan: an explicit --ctx-size 16384 still wins" '[[ "$pb_explicit" == *"\"--ctx\",\"16384\""* ]]'
    # #4375 review, measured on the head before it: a half-copied module (an interrupted cp or package step) made
    # `serve` die on SIGBUS (rc 135) inside route selection, before any message could print. The file is now checked
    # before it is opened, so the arm that matters is "refused, not mapped".
    tdir="$scratch/trunc"; mkdir -p "$tdir"
    cp "$bin" "$tdir/1bit"
    head -c 4096 "$(dirname "$bin")/libggml-vulkan.so" > "$tdir/libggml-vulkan.so"
    trc=0
    timeout 60 "$tdir/1bit" serve -m "$scratch/plain.gguf" --device vulkan --print-backend --port 0 \
        >"$tdir/log" 2>&1 || trc=$?
    check "a truncated module is refused instead of mapped (no SIGBUS)" \
          '[ "$trc" -ne 135 ] && grep -q "is truncated" "$tdir/log"'
else
    check "--device vulkan without the module names the build option, not a removal" \
          'refused "-DONEBIT_LLAMA_VULKAN_DL=ON" plain --device vulkan'
fi
# engine#3883 P5: Metal is a route slot with a launch arm on macOS, refused unless a ggml-metal module beside the
# binary registered a device. On this (Linux) install there is no module, so the refusal names the module build
# flag and the issue instead of leaving an operator with a usage line; the old aliases name the spelling.
check "--device metal says where the module is missing" 'refused "no ggml-metal module beside this binary" plain --device metal'
check "  and names the module build flag" 'refused "ONEBIT_LLAMA_METAL_DL=ON" plain --device metal'
check "  and the roadmap issue" 'refused "engine#3883" plain --device metal'
for dev in apple mps; do
    check "--device $dev names the spelling" 'refused "is spelled --device metal" plain --device $dev'
done
# P4 route 4: CUDA is a route slot now, refused unless a module beside the binary registered a device. On this
# test's install there is no module, so the refusal names the module build flag, not "not in this build".
for dev in cuda nvidia; do
    check "--device $dev says where the module is missing" 'refused "no ggml-cuda module beside this binary" plain --device $dev'
    check "  and names the module build flag" 'refused "ONEBIT_LLAMA_CUDA_DL=ON" plain --device $dev'
done
# engine#4980 follow-up: same argv contract for the CUDA arm when a module beside the binary really registered
# a CUDA device (compile-only CI has the module but no card, so there the refusal rows above are the whole test).
if [ -e "$(dirname "$bin")/libggml-cuda.so" ] && "$bin" llama-probe 2>/dev/null | grep -qi 'CUDA'; then
    cpb=$(timeout 20 "$bin" serve -m "$scratch/ctx8k.gguf" --device cuda --print-backend --port 0 2>&1)
    bin_real=$(realpath "$bin")
    check "--device cuda launches this binary's own llama-serve" '[[ "$cpb" == *"llama-serve"* && "$cpb" == *"$bin_real"* ]]'
    check "--device cuda: no --ctx-size uses the default context (8192), not literal 4096 or 0" \
          '[[ "$cpb" == *"\"--ctx\",\"8192\""* ]]'
    cpb_explicit=$(timeout 20 "$bin" serve -m "$scratch/ctx8k.gguf" --device cuda --ctx-size 16384 --print-backend --port 0 2>&1)
    check "--device cuda: an explicit --ctx-size 16384 still wins" '[[ "$cpb_explicit" == *"\"--ctx\",\"16384\""* ]]'
fi
# engine#3883 ledger 5.1: an unearned/unavailable cuda route in an explicit order is SKIPPED with the reason and the
# line still ends on the CPU plan -- the decision and the launched device have to agree (route_device() maps cuda to
# "cuda" when the route wins; with no module here it cannot win).
route_cuda=$(timeout 20 "$bin" serve -m "$scratch/plain.gguf" --route-order cuda,cpu --print-backend --port 0 2>&1)
check "--route-order cuda,cpu without the module skips cuda with the reason" \
      '[[ "$route_cuda" == *"-> cpu"* && "$route_cuda" == *"no ggml-cuda module beside the binary"* ]]'
check "  and the printed plan is the CPU, not a cuda the route did not take" \
      'printf "%s" "$route_cuda" | grep -q "\"device\":\"cpu\""'
for flag in --lean --adaptive "--long-model x.gguf" "--prefill-device hrx" "--zinc x" "--mlx-server x"; do
    # shellcheck disable=SC2086
    check "$flag is refused as removed" 'refused "${flag%% *} was removed" plain $flag'
done

if [ $fail -ne 0 ]; then for f in "$scratch"/*.log; do echo "--- $f"; cat "$f"; done; echo FAIL; exit 1; fi
echo PASS
