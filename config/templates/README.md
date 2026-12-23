<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# Chat templates shipped verbatim from the model authors

These files are the authors' own `chat_template.jinja` and licence files, unmodified.
They are compiled into `1bit` (`generated/glm_templates_default.h` and
`generated/official_templates_default.h`) and passed to the fork `llama-server` (child or embedded) as
`--chat-template` for the matching GGUF architecture, because the third-party GGUFs we serve embed
older or altered template revisions (GLM-5.3-Flash, DeepSeek-V4, and both Muse-Glimmer rows).

| file | source (authors' repo, revision) | sha256 |
|---|---|---|
| `glm-5.3-flash.chat_template.jinja` | `zai-org/GLM-5.3-Flash` @ `83c03d317378f86f0a012f7c4cd48b6243c7e69b`, `chat_template.jinja` | `2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4` |
| `glm-5.3.chat_template.jinja` | `zai-org/GLM-5.3` @ `ba32f8c19c8738e2c57c71798c601d477a7bf844`, `chat_template.jinja` | `0e2b6268ac54f04d2bc1157e8cfb896cb66f25c0b5e319ea12e56014c3914f24` |
| `GLM-5.3-Flash.LICENSE` | `zai-org/GLM-5.3-Flash` @ `83c03d31…`, `LICENSE` | `30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1` |
| `GLM-5.3.LICENSE` | `zai-org/GLM-5.3` @ `ba32f8c1…`, `LICENSE` | `96e1622099fc9d6b70c9760f007d99e66d7497eec636b63c60fe208401e9170c` |
| `muse-glimmer.jinja` | `meta-models/Muse-Glimmer-30B` @ `1b461a261934254dc8f8a1cdce71687c72498b50`, `chat_template.jinja` | `a76e17585a2ec4f00a4a398a17c9cdf9b9d8a870d5939e21c7ea0b234b92df99` |
| `Muse-Glimmer.LICENSE` | `meta-models/Muse-Glimmer-30B` @ `1b461a26…`, `LICENSE` | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |

## Licences (what the authors' repos carry)
- **GLM-5.3-Flash: MIT** — Copyright (c) 2026 Z.AI Co., Ltd. Redistribution permitted with the
  copyright and permission notice included; the complete notice is in `GLM-5.3-Flash.LICENSE`.
- **GLM-5.3: the GLM-5.3 License** — Copyright (c) 2026 Z.AI. It grants the right to use, copy,
  modify, merge, publish, distribute, sublicense and/or sell copies of the software (including
  configuration files and documentation), conditioned on keeping the copyright and permission
  notice (clause 1) and, for a Model-as-a-Service business with aggregate revenue above
  US$10 billion in any 12 months, passing Z.AI's security review before commercial use (clause 2);
  complete text in `GLM-5.3.LICENSE`. The template is redistributed here verbatim under that
  notice. Questions: glmlicense@z.ai.
- **Muse-Glimmer: Apache License 2.0** — `meta-models/Muse-Glimmer-30B@1b461a26` (`chat_template.jinja`,
  10,621 B, sha256 `a76e1758…`); the model card credits Meta Superintelligence Lab and declares
  Apache-2.0. Complete notice in `Muse-Glimmer.LICENSE`. The template is redistributed verbatim
  under Apache-2.0. Both published catalogue GGUFs embed stale templates: unsloth's 7,167 B
  (sha256 `114f55eb…`) lacks `render_response_format` and the `Reasoning effort` → `Reasoning strength`
  system normalization; ggml-org's 9,992 B (sha256 `cfc67e5f…`) lacks `render_response_format`.
  The override is gated on exactly those two stale embedded digests, so Muse-Glimmer-1.5-30B (same
  `muse-glimmer` architecture, its own 17,034 B `chat_template.jinja` at
  `meta-models/Muse-Glimmer-1.5-30B@4bc2b405`) keeps its own template.

## Which engine behaviour this follows
The override follows the authors' template control flow, specifically the default that the
embedded file got wrong:
- GLM-5.3-Flash `chat_template.jinja` line 4:
  `{%- set clear_thinking = clear_thinking if clear_thinking is defined else false -%}`
  (keep prior assistant reasoning by default), and line 256:
  `<|assistant|>{{- '<think>' -}}` (generation prompt).
- GLM-5.3 `chat_template.jinja` line 4 and line 250: the same two lines.
- Muse-Glimmer `chat_template.jinja`: `render_response_format()` emits the JSON-schema instruction
  when `response_format.type == "json_schema"`, and the system branch maps the four realistic
  `Reasoning effort` casings to `Reasoning strength` and skips appending a second strength line when
  one is already present (the authors' default is `high`); ATEM tool calls and `reasoning_strength`
  are unchanged.
All other branches (reasoning_effort low/high/max default max, tool-call XML, tool-response order,
media tokens for Flash, text reminder for GLM-5.3, Muse-Glimmer ATEM protocol and image/video tokens)
are the authors' files unchanged. Explicit request fields in `chat_template_kwargs` (e.g.
`clear_thinking`, `reasoning_effort`) and top-level template variables (`tools`, `response_format`,
`reasoning_strength`, `current_date`) are handed to the template and win over its defaults; the engine
sets no template variables of its own.
