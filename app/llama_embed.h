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
// Copyright 2026 The 1bit Authors
//
//
//
#pragma once

// engine#3848 PR 0: run the pinned fork's own llama-server in this process.
//
// Boundary contract: NO cpp-httplib type crosses this module boundary. The embedded server is built
// with the fork's vendored cpp-httplib 0.69, while 1bit's own HTTP layer uses cpp-httplib 0.47; the two
// sides talk only over loopback HTTP. See docs/serve.md "In-process llama-server".
//
// Several instances can run in one process (engine#3848 multi-instance RAG: chat + --embed +
// --rerank). The fork reference-counts llama_backend_init/free and the stream-session manager
// start/stop (llama.cpp #757), so each instance starts and stops its own references. The caller
// keeps the returned handle and passes it to stop/running/exit_status; handles are process-local
// and never reused while an earlier instance's stop is in flight.
#include <cstdint>
#include <string>
#include <vector>

using llama_embed_handle = std::uint64_t;

// argv is the same llama-server command line serve would pass to a child (argv[0] is a program name,
// not executed). env_extra/env_override follow serve's child environment rules. On success the
// server thread has been started and a non-zero handle is returned; the caller polls
// http://127.0.0.1:<--port> for /health and forwards requests there exactly as it does for a child.
// Returns 0 on failure with `err` set (including an environment conflict with another embedded
// instance: the process environment is shared, so two instances cannot hold different values for
// the same variable).
llama_embed_handle onebit_llama_embed_start(const std::vector<std::string>& argv,
                                             const std::vector<std::string>& env_extra,
                                             const std::vector<std::string>& env_override,
                                             std::string& err);

// Stop the instance named by handle (idempotent), join its thread, release its environment claims
// and free the server state. Unknown/zero handles are ignored.
void onebit_llama_embed_stop(llama_embed_handle handle);

// True while the instance's server thread is alive.
bool onebit_llama_embed_running(llama_embed_handle handle);

// Process-style exit status for the instance's server thread once it has ended: 0 for a clean stop,
// non-zero for a failed server run, -1 while it is still running or the handle is unknown/stopped.
int onebit_llama_embed_exit_status(llama_embed_handle handle);
