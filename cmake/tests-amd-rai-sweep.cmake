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
# engine#3860: the OGA-pack sweep driver's `--kernels` prefilter decides which packs are even worth downloading, from
# a 1 KiB `config.json` instead of a multi-GiB pack. Its --self-test is the two parsers (kernel-set directory names,
# a pack config including the nested `text_config` of a VLM and the `head_dim` fallback) and the ordering rule, all
# offline: no Hub, no pack, no device.
#
# "No Hub" is a property of the file, not of this box: the CI image has no huggingface_hub, `add_python_test` registers
# this row for every `-L main` run, and a module-scope import made the row die at import before its first check
# (measured: `python3 -S -E sweep_oga_packs.py --self-test` -> ModuleNotFoundError at the import line). The driver
# therefore imports the Hub inside the two functions that use it, and the self-test asserts sys.modules carries no
# huggingface_hub at that point -- so re-adding a module-scope import re-reds this row here, not in CI.
add_python_test(amd_rai_sweep_self ${CMAKE_SOURCE_DIR}/tools/amd-rai-sweep/sweep_oga_packs.py --self-test)
