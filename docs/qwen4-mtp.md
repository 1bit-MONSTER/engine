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

# Qwen4 MTP and loop adapter probe

The `qwen4_mtp` target measures greedy agreement one position at a time. A CPU
draft uses the pinned llama.cpp fork's Qwen4exp nextn graph. The target can
be the same GGUF, a live Q4NX forward, or a captured Q4NX run. At each
position the draft consumes the current token and the target's preceding
flattened HC residual, before the head mixer. Position zero warms the draft
cache with a zero row and is excluded from scoring. Generated tokens always
come from the target. This probe does no rollback, speculative batching, or
serving, and its scores cannot establish a speedup.

Build on Linux with the pinned llama.cpp submodule and
`ONEBIT_LLAMA_INPROC=ON`. Enable `ONEBIT_NPU_HOST=ON` and provide Python at
configure time for a live host Q4NX target. Use the normal
`ONEBIT_NPU=ON` build for device access.

```sh
cmake --build build --target qwen4_mtp
probe=build/bin/qwen4_mtp
gguf=/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
"$probe" --gguf "$gguf" --tokens 1,2,3,4 --generate 2
"$probe" --gguf "$gguf" --tokens 1,2,3,4 --loop-adapter /path/to/loop.gguf
```

Provide all shards and a checkpoint with one embedded nextn block. The
CIRU IU4 checkpoint omits that block and works as a Q4NX target with a
separate UD draft. The caller must ensure the two models share a tokenizer.
The probe checks vocabulary and HC widths. The loop adapter applies to the
GGUF target only. Every pass needs an independent KV cache for its virtual
layers, so use a fork with the loop KV and rotation-table fixes.

```sh
NPU_INFER_HOST_GEMM=i8 "$probe" --gguf "$gguf" --tokens 1,2,3,4 --q4nx "$ciru_dir"
"$probe" --gguf "$gguf" --tokens 1,2,3,4 --q4nx "$ciru_dir" --device-kernels "$kernel_dir"
"$probe" --gguf "$gguf" --tokens 1,2,3,4 --replay "$dump"
```

Replay requires the exact input tokens used for a single-sequence
`NPU_INFER_DUMP_DIR` capture. It reads `layer_39_hc_t{position}.f32` and
`logits_t{position}.f32` from a 40-layer target. A missing, nonfinite or
wrong-sized row is an error. The probe accepts at most 4096 positions,
including the extra steps requested by `--generate`.

## Regression

The regression uses the CIRU integer host after the Q/K normalization fix.
Generate a fresh replay with `NPU_INFER_HOST_GEMM=i8`, `ONEBIT_TEST_Q4NX`
and `NPU_INFER_DUMP_DIR` set when running `qwen4_host_step_test 1,2,3,4`.
Use the two UD-Q4_K_XL shards from revision
`252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`. The first shard has the same
name and tensor shapes as an earlier revision with different nextn weights.
The test checks its SHA-256 before comparing token choices.

Live and replay runs gave target IDs 198, 220, 4, 5 and draft IDs 77, 220, 16, 5.
After warmup, two of three draft choices matched. This four-token check validates
the handoff only. It cannot estimate acceptance on longer prompts.

```sh
python3 tests/qwen4_mtp_test.py "$probe" "$gguf" "$dump" \
    --q4nx "$ciru_dir" --zero-loop /path/to/loop-qwen4-t3-zerogate.gguf
```

Set both CMake cache variables `ONEBIT_QWEN4_MTP_GGUF` and
`ONEBIT_QWEN4_MTP_DUMP` to register the replay test as `qwen4_mtp_replay`.
The optional live run compares the target and draft argmax at every
position against replay. The optional zero-gate adapter replays each core
pass from the original anchor. Its target and draft choices must match the
plain GGUF run. A trained adapter may change both sequences.

The Strix Halo run used a UD-Q4_K_M CPU draft with the live CIRU target.
The first draft choice was 76, and the three scored choices were 220, 16
and 5. The corresponding target choices were 220, 4 and 5. The replay test
above uses UD-Q4_K_XL and pins that checkpoint independently.
