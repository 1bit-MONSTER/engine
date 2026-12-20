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
// One instance at a time: the fork's server stream-session manager is process-global and its cleanup
// stops it, so a second concurrent llama_server_run_with_handle in the same process would lose it.
#include <string>
#include <vector>

// argv is the same llama-server command line serve would pass to a child (argv[0] is a program name,
// not executed). env_extra/env_override follow serve's child environment rules. On success the server
// thread has been started; the caller polls http://127.0.0.1:<--port> for /health and forwards requests
// there exactly as it does for a child.
bool onebit_llama_embed_start(const std::vector<std::string>& argv,
                              const std::vector<std::string>& env_extra,
                              const std::vector<std::string>& env_override,
                              std::string& err);

// Stop the instance (idempotent), join its thread, restore the environment and free the server state.
void onebit_llama_embed_stop();

// True while the server thread is alive.
bool onebit_llama_embed_running();

// Process-style exit status for the server thread once it has ended: 0 for a clean stop, non-zero for
// a failed server run, -1 while it is still running.
int onebit_llama_embed_exit_status();
