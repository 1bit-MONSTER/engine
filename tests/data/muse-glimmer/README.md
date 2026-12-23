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
# Muse-Glimmer template + vector fixtures

- `provenance.json` — official source `meta-models/Muse-Glimmer-30B@1b461a261934254dc8f8a1cdce71687c72498b50`:
  `chat_template.jinja` 10,621 B sha256 `a76e1758…` (shipped verbatim at
  `config/templates/muse-glimmer.jinja`) and `LICENSE` 11,358 B sha256 `cfc7749b…` (full Apache-2.0 at
  `config/templates/Muse-Glimmer.LICENSE`); model card credits Meta Superintelligence Lab.
- `vectors.json` — eight requests and their expected prompt bytes/sha256, rendered by **Jinja2 3.1.6**
  from the authors' template (never from this engine). `current_date` is fixed to `2026-12-23` in every
  request so the goldens are date-independent.
- `stale_templates.json` — the templates embedded in the two published catalogue row GGUFs, read from
  their metadata only (no weights): `Muse-Glimmer-30B-GGUF` (unsloth, 7,167 B `114f55eb…`) and
  `Muse-Glimmer-30B-Loom` (ggml-org, 9,992 B `cfc67e5f…`). The render test uses them to show the two
  stale rows fail `response_format` (and unsloth also the `Reasoning effort` normalization) while the
  authors' template passes all eight vectors. The override is gated on exactly these two embedded
  digests.
- `other_templates.json` — `meta-models/Muse-Glimmer-1.5-30B@4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`
  `chat_template.jinja` (17,034 B sha256 `ea996e9c…`, Apache-2.0, same LICENSE sha256 as 30B). 1.5 shares
  `general.architecture = muse-glimmer`; the route test embeds it in a header-only GGUF and asserts serve
  adds no `--chat-template` for it.
- Tests: `tests/muse_glimmer_template_test.cpp` (`--builtin` / `--template FILE`) and
  `tests/muse_glimmer_template_route.sh` (serve's `--print-backend` plan for both row GGUFs).
