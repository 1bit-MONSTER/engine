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
# engine#3862: where a 1.5-era pack's `*MatMulNBits_packed` blob keeps its scales. The two readings a reader can build --
# 32 bf16 at +2,112 of each 2,176 B subvolume, or 4 bytes at +64 of each 68-byte row -- agree on the LENGTH (68*32 =
# 2,176) and disagree on the fields, which is how the node-parser comment in npu/pack_import.cpp came to describe a
# layout the bytes do not follow. The self-test crafts a blob with the scales planted where the subvolume rule puts them
# and asserts all three facts (both length rules agree, every subvolume scale plausible, the per-row reading
# implausible), so it needs no pack and no `onnx`.
add_python_test(amd_rai_blob_layout_self ${CMAKE_SOURCE_DIR}/tools/amd-rai-sweep/check_packed_blob_layout.py --self-test)
