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

// engine#3864: the OpenAI image route, from the same `1bit serve` command when `-m` is an image model.
//
// `run_serve` is the LLM route (a llama-server child behind the OpenAI surface); an image directory has no
// llama-server and no chat, so it is recognised before that path is entered. This header is the one hook:
// it returns false when the arguments are not an image model, so `serve` continues exactly as before.
#pragma once

namespace onebit::image {

// Scans `serve`'s arguments for `-m/--model`. When that is a directory `image-info` recognises as an image
// model, serves `/health`, `/v1/models` and `POST /v1/images/generations` in this process and returns true
// with `rc` set. Returns false (and touches nothing) for every other model, including a GGUF path.
bool maybe_serve_image(int argc, char** argv, int* rc);

}  // namespace onebit::image
