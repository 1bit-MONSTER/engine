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
#pragma once

// engine#3848 item 1, serve half: answer the OpenAI surface from llama.cpp *in this process*.
// The load half is `llama-probe` (app/llama_probe.cpp); this is the loop that used to be a
// `llama-server` child exec'd from app/serve.cpp:863.
//
// Two users, one loop: `1bit llama-serve` wires these to its own httplib routes today, and item 2 (moving
// app/serve.cpp's llama route off its child) calls onebit_llama_inproc_chat() from serve's existing
// handler instead of forward()-ing to a port. Keep that split: load/close/ready here, HTTP only there.
//
// Scope held deliberately small so the slice is reviewable: one context, one request at a time
// (mutex), non-streaming and SSE chat completions. Concurrency (#3848 item 3) comes later.

namespace httplib {
struct Request;
struct Response;
}  // namespace httplib

#include <string>

struct inproc_cfg {
    const char * model = nullptr;   // a .gguf
    const char * alias = nullptr;   // what /v1/models calls it; empty -> "inproc"
    int          ngl   = 999;       // llama.cpp n_gpu_layers: 999 = every layer the device takes
    int          n_ctx = 4096;
    // `-fa` as serve would have passed it to the child ("on"/"off"), or "" for llama's own AUTO. It matters beyond the
    // flag: `default_flash_attn(arch)` returns "off" for architectures whose graph has no FA node (inkling2), where AUTO
    // resolves to ON and builds the worse graph -- so an in-process route that leaves it AUTO answers differently from
    // the child on exactly those models (review on #4392, engine#3709).
    const char * fa    = nullptr;
    // Default reasoning budget for chat requests that carry no field (1bit llama-serve --reasoning-budget N; -1
    // = none). A request field other than -1 overrides it, the same rule the llama-server flag uses.
    int          reasoning_budget = -1;
};

// Load (or reload) the model this process will serve. Safe to call once; returns false with `err` set.
bool onebit_llama_inproc_open(const inproc_cfg & cfg, std::string & err);
void onebit_llama_inproc_close();
bool onebit_llama_inproc_ready();

// Answer one /v1/chat/completions request, streaming or not, from the open model.
// Writes an OpenAI-shaped error body (with status) when the request or the decode fails.
void onebit_llama_inproc_chat(const httplib::Request & req, httplib::Response & res);

// The two completion shapes on the same open model: /v1/completions (OpenAI) and /completion (llama.cpp). serve's
// in-process route registers them exactly as `1bit llama-serve` does, so a client sees the same payload on both.
void onebit_llama_inproc_completion(const httplib::Request & req, httplib::Response & res, bool openai);

int onebit_llama_serve_main(int argc, char ** argv);
