// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// The authors' own chat templates for GLM-5.3 and GLM-5.3-Flash, shipped verbatim in
// config/templates/ (provenance, hashes and licences in config/templates/README.md and NOTICE):
//   - GLM-5.3-Flash: MIT, Copyright (c) 2026 Z.AI Co., Ltd
//   - GLM-5.3: the GLM-5.3 License, Copyright (c) 2026 Z.AI (copy/distribute with the notice;
//     security-review clause for >US$10B MaaS revenue)
// The third-party GLM-5.3-Flash GGUF we serve embeds an older revision of the template (it drops
// prior reasoning by default where the authors keep it, and cannot encode media tokens), so serve
// replaces the embedded template for these two architectures with the authors' file.
#pragma once

#include "glm_templates_default.h"

#include <string>

namespace onebit {

struct GlmOfficialTemplate {
    const char* arch;         // GGUF general.architecture
    const char* source;       // authors' repo @ revision
    const char* file;         // authors' file in that repo
    const char* sha256;       // sha256 of the file bytes (also the served template's digest)
    const char* text;         // the file bytes, verbatim
};

inline const GlmOfficialTemplate* glm_official_chat_template(const std::string& arch) {
    static const GlmOfficialTemplate flash = {
        "glm5-next",
        "zai-org/GLM-5.3-Flash @ 83c03d317378f86f0a012f7c4cd48b6243c7e69b",
        "chat_template.jinja",
        "2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4",
        kGlm53FlashChatTemplate,
    };
    static const GlmOfficialTemplate glm53 = {
        "glm-dsa",
        "zai-org/GLM-5.3 @ ba32f8c19c8738e2c57c71798c601d477a7bf844",
        "chat_template.jinja",
        "0e2b6268ac54f04d2bc1157e8cfb896cb66f25c0b5e319ea12e56014c3914f24",
        kGlm53ChatTemplate,
    };
    if (arch == "glm5-next") return &flash;
    if (arch == "glm-dsa") return &glm53;
    return nullptr;
}

}  // namespace onebit
