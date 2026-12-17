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
# Strata payload resources (engine release-check): a payload whose catalogue ships a recipe: strata row must carry
# strata_prepare.py and backend_versions.json(strata), or the first request fails after model selection.
add_test(NAME release_check_strata_payload COMMAND bash ${CMAKE_SOURCE_DIR}/tests/release_check_strata_payload_test.sh ${CMAKE_SOURCE_DIR}/os/mini/release-check.sh)
