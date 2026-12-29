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
# GLM-5.3 / GLM-5.3-Flash authors' official chat templates: the shipped files and licences, the
# serve --chat-template override for glm5-next / glm-dsa, and the exact Jinja2 golden renders
# (tests/data/templates/glm53_flash_render.json, glm53.json) including explicit clear_thinking and
# reasoning_effort overrides of the template defaults. Device-free.
add_test(NAME glm_template COMMAND bash ${CMAKE_SOURCE_DIR}/tests/glm_template.sh $<TARGET_FILE:onebit>)
# npu_template_test is an NPU-host target (ONEBIT_NPU_HOST, off on macOS and Windows): no target, no render row
if(NOT TARGET npu_template_test)
elseif(ONEBIT_JINJA)
    add_test(NAME glm_template_render
             COMMAND bash ${CMAKE_SOURCE_DIR}/tests/glm_template_render.sh $<TARGET_FILE:npu_template_test>)
else()
    add_test(NAME glm_template_render COMMAND npu_template_test --no-renderer)
    set_tests_properties(glm_template_render PROPERTIES SKIP_RETURN_CODE 77)
endif()
