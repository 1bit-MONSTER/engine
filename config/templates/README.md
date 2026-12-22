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
They are compiled into `1bit` (CMakeLists.txt -> `generated/glm_templates_default.h`) and passed
to the fork `llama-server` (child or embedded) as `--chat-template` for the matching GGUF
architecture, because the third-party GLM-5.3-Flash GGUF we serve embeds an older template revision.

| file | source (authors' repo, revision) | sha256 |
|---|---|---|
| `glm-5.3-flash.chat_template.jinja` | `zai-org/GLM-5.3-Flash` @ `83c03d317378f86f0a012f7c4cd48b6243c7e69b`, `chat_template.jinja` | `2614a3c896d53e265f564c23701173c0049f985dacfbae79fc4bcd9f5ba083f4` |
| `glm-5.3.chat_template.jinja` | `zai-org/GLM-5.3` @ `ba32f8c19c8738e2c57c71798c601d477a7bf844`, `chat_template.jinja` | `0e2b6268ac54f04d2bc1157e8cfb896cb66f25c0b5e319ea12e56014c3914f24` |
| `GLM-5.3-Flash.LICENSE` | `zai-org/GLM-5.3-Flash` @ `83c03d31…`, `LICENSE` | `30b85b6b9659f2e78aa259f8faf5d920a68dee7c9ced3fa6dba1f19f2bc4fca1` |
| `GLM-5.3.LICENSE` | `zai-org/GLM-5.3` @ `ba32f8c1…`, `LICENSE` | `96e1622099fc9d6b70c9760f007d99e66d7497eec636b63c60fe208401e9170c` |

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

## Which engine behaviour this follows
The override follows the authors' template control flow, specifically the default that the
embedded file got wrong:
- GLM-5.3-Flash `chat_template.jinja` line 4:
  `{%- set clear_thinking = clear_thinking if clear_thinking is defined else false -%}`
  (keep prior assistant reasoning by default), and line 256:
  `<|assistant|>{{- '<think>' -}}` (generation prompt).
- GLM-5.3 `chat_template.jinja` line 4 and line 250: the same two lines.
All other branches (reasoning_effort low/high/max default max, tool-call XML, tool-response order,
media tokens for Flash, text reminder for GLM-5.3) are the authors' file unchanged. Explicit
request fields in `chat_template_kwargs` (e.g. `clear_thinking`, `reasoning_effort`) are handed to
the template and win over its defaults; the engine sets no template variables of its own.
