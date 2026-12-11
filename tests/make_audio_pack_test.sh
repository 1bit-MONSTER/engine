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
# make_audio_pack_test: the pack on disk is the folded one, and a pack that cannot be folded is refused
# (engine#2366).
#
# The arms that matter are the second and the third: a script that folds and then writes whatever it has is
# indistinguishable from this one until something re-reads the file it wrote, and a script that falls back to
# the unfurled decoder when `onnx` is missing turns a hard error into a silent 26x transpose per transcription.

set -uo pipefail

SRC=$(cd "$(dirname "$0")/.." && pwd)
SCRIPT=$SRC/tools/make-audio-pack.sh
# engine#2366 review: probe what the tool USES. This repo ships an `onnx/` directory at its root, so from inside
# the tree `import onnx` resolves to that namespace package and succeeds with no TensorProto in it -- the guard
# passed and the first fixture build failed with "cannot import name 'TensorProto'". Ask for the symbol.
python3 -c "from onnx import TensorProto; import numpy" 2>/dev/null || { echo "SKIP: python onnx module not installed"; exit 77; }

tmp=$(mktemp -d "${TMPDIR:-/tmp}/packtest.XXXXXX") || exit 1
trap 'rm -rf "$tmp"' EXIT
fail=0
check() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: want '$3' got '$2'"; fail=$((fail+1)); fi; }

# An encoder with no initializer-fed Transpose, and a decoder with one feeding a MatMul -- the shape the script
# is supposed to remove. `tiny` is the smallest graph `onnx` will still accept.
python3 - "$tmp/enc.onnx" "$tmp/dec.onnx" <<'PY' || { echo "FAIL could not build the fixture"; exit 1; }
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

def save(path, nodes, inits, ins, outs):
    g = helper.make_graph(nodes, "g", ins, outs, inits)
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), path)

x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])
y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])
w = numpy_helper.from_array(np.arange(12, dtype=np.float32).reshape(4, 3), "w")
save(sys.argv[1], [helper.make_node("Identity", ["x"], ["y2"])], [], [x],
     [helper.make_tensor_value_info("y2", TensorProto.FLOAT, [1, 3])])
save(sys.argv[2], [helper.make_node("Transpose", ["w"], ["wt"], perm=[1, 0]),
                   helper.make_node("MatMul", ["x", "wt"], ["y"])], [w], [x], [y])
PY
echo "sidecar" > "$tmp/dec.onnx.data"

out=$tmp/pack
"$SCRIPT" --out "$out" "$tmp/enc.onnx" "$tmp/dec.onnx" "$tmp/dec.onnx.data" >"$tmp/log" 2>&1
check "the pack is written" "$?" 0
check "the encoder is copied" "$([ -f "$out/encoder_model.onnx" ] && echo yes)" yes
check "the sidecar is copied beside the graph" "$([ -f "$out/dec.onnx.data" ] && echo yes)" yes

read -r left nodes <<EOF
$(python3 - "$out/decoder_model.onnx" <<'PY'
import sys
import onnx
m = onnx.load(sys.argv[1])
inits = {i.name for i in m.graph.initializer}
print(sum(1 for n in m.graph.node if n.op_type == "Transpose" and n.input[0] in inits),
      len(m.graph.node))
PY
)
EOF
check "the pack's decoder has no initializer-fed Transpose" "$left" 0
check "and the node was actually removed" "$nodes" 1      # Transpose + MatMul -> MatMul

# A square weight folded under two different perms produces two tensors of the SAME shape with DIFFERENT values.
# engine#2779: the first fold named its result after the source only, so the second fold collapsed onto the same
# name, the packed decoder kept one array, `--check` still passed and the build returned 0. This arm runs the
# collision through the shipped script -- the layer a pack builder meets -- rather than through the tool.
python3 - "$tmp/sq-dec.onnx" <<'PY2' || { echo "FAIL could not build the square fixture"; exit 1; }
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

w = numpy_helper.from_array(np.arange(9, dtype=np.float32).reshape(3, 3), "w")
x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])
oa = helper.make_tensor_value_info("oa", TensorProto.FLOAT, [1, 3])
ob = helper.make_tensor_value_info("ob", TensorProto.FLOAT, [1, 3])
g = helper.make_graph(
    [helper.make_node("Transpose", ["w"], ["wt1"], perm=[1, 0]),
     helper.make_node("MatMul", ["x", "wt1"], ["oa"]),
     helper.make_node("Transpose", ["w"], ["wt2"], perm=[0, 1]),
     helper.make_node("MatMul", ["x", "wt2"], ["ob"])],
    "g", [x], [oa, ob], [w])
onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), sys.argv[1])
PY2

sq=$tmp/sqpack
"$SCRIPT" --out "$sq" "$tmp/enc.onnx" "$tmp/sq-dec.onnx" >"$tmp/sqlog" 2>&1
check "a square weight under two perms packs" "$?" 0
read -r names distinct <<EOF
$(python3 - "$sq/decoder_model.onnx" <<'PY'
import sys
import numpy as np
import onnx
from onnx import numpy_helper
m = onnx.load(sys.argv[1])
inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
mms = [n for n in m.graph.node if n.op_type == "MatMul"]
a, b = inits[mms[0].input[1]], inits[mms[1].input[1]]
print(len({mms[0].input[1], mms[1].input[1]}), "different" if not np.array_equal(a, b) else "identical")
PY
)
EOF
check "each MatMul reads its own folded weight" "$names" 2
check "and the two folded weights hold different values" "$distinct" different

# The refusal arm: with `onnx` unimportable the script must fail rather than write the unfurled decoder. The
# stub is a module that raises, so the check is the same one CI would hit with no onnx installed at all.
mkdir -p "$tmp/stub" && echo 'raise ImportError("no onnx here")' > "$tmp/stub/onnx.py"
rc=0; PYTHONPATH=$tmp/stub "$SCRIPT" --out "$tmp/refused" "$tmp/enc.onnx" "$tmp/dec.onnx" >"$tmp/log2" 2>&1 || rc=$?
check "a pack that cannot be folded is refused" "$rc" 1
check "nothing was written" "$([ -e "$tmp/refused" ] && echo written || echo absent)" absent
check "and the error names the fold command" "$(grep -c 'fold_initializer_transpose.py' "$tmp/log2")" 1

# engine#2779: one weight feeding two Transposes with different perms used to fold to a single `{src}_t`, so the pack
# declared two shapes and held one tensor -- `--check` passed (no Transpose left) and the builder exited 0 on an
# invalid model. Asserted here, through the shipped script, because that is the path a pack actually takes.
python3 - "$tmp/dec2.onnx" <<'PY' || { echo "FAIL could not build the two-perm decoder"; exit 1; }
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

w = numpy_helper.from_array(np.arange(24, dtype=np.float32).reshape(2, 3, 4), "w")
g = helper.make_graph(
    [helper.make_node("Transpose", ["w"], ["t0"], perm=[0, 2, 1]),
     helper.make_node("Transpose", ["w"], ["t1"], perm=[2, 1, 0]),
     helper.make_node("Identity", ["t0"], ["y0"]),
     helper.make_node("Identity", ["t1"], ["y1"])],
    "g", [],
    [helper.make_tensor_value_info("y0", TensorProto.FLOAT, None),
     helper.make_tensor_value_info("y1", TensorProto.FLOAT, None)], [w])
onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), sys.argv[1])
PY
out2=$tmp/pack-two
"$SCRIPT" --out "$out2" "$tmp/enc.onnx" "$tmp/dec2.onnx" >"$tmp/log-two" 2>&1
check "two-perm decoder: the pack is written" "$?" 0
read -r distinct shapes <<EOF
$(python3 - "$out2/decoder_model.onnx" <<'PY'
import sys
import onnx
from onnx import numpy_helper
after = onnx.load(sys.argv[1])
inits = {i.name: numpy_helper.to_array(i) for i in after.graph.initializer}
reads = [n.input[0] for n in after.graph.node if n.op_type == "Identity"]
print(int(reads[0] != reads[1]),
      "x".join(str(d) for d in inits[reads[0]].shape) + "/" + "x".join(str(d) for d in inits[reads[1]].shape))
PY
)
EOF
check "two-perm pack: the two consumers read DIFFERENT initializers" "$distinct" "1"
check "two-perm pack: the two orientations keep their own shapes" "$shapes" "2x4x3/4x3x2"

echo "---"
if [ "$fail" -ne 0 ]; then echo "$fail failed"; exit 1; fi
echo "make_audio_pack: all checks ok"
