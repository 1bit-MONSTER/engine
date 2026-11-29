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
# Owner 29 Nov: the README's "Lemonade embedded" badge reads config/lemonade-pin.json (no page hard-codes the Lemonade
# version). The check holds the file's fork commit equal to the third_party/lemonade gitlink, so a Lemonade bump that
# forgets the file fails here; the self-test drives the rules against a throwaway repository.
add_python_test(lemonade_pin_check ${CMAKE_SOURCE_DIR}/tools/ci/lemonade_pin_check.py --check --root ${CMAKE_SOURCE_DIR})
add_python_test(lemonade_pin_check_self ${CMAKE_SOURCE_DIR}/tools/ci/lemonade_pin_check.py --self-test)
