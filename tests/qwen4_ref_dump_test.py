#!/usr/bin/env python3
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
"""A scalar first Gated DeltaNet step with a small query and key."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen4_ref_dump import Layer


def first_step(q, k):
    eps = 1e-6
    cfg = {"attention.layer_norm_rms_epsilon": eps, "ssm.state_size": 1,
           "ssm.group_count": 1, "ssm.time_step_rank": 1}
    layer = Layer(SimpleNamespace(config=cfg, tensors={}), 0)
    layer.cache.update({
        "attn_qkv": np.array([[q], [k], [1]], dtype=np.float32),
        "attn_gate": np.zeros((1, 1), dtype=np.float32),
        "ssm_beta": np.zeros((1, 1), dtype=np.float32),
        "ssm_alpha": np.zeros((1, 1), dtype=np.float32),
        "ssm_a": np.array([-1], dtype=np.float32),
        "ssm_dt.bias": np.zeros(1, dtype=np.float32),
        "ssm_conv1d": np.ones((3, 1), dtype=np.float32),
        "ssm_norm": np.ones(1, dtype=np.float32),
        "ssm_out": np.ones((1, 1), dtype=np.float32),
    })
    actual = layer.linear(np.ones(1, dtype=np.float32))

    # A single tap applies SiLU. With no history and beta = gate = 1/2,
    # the state is half the value times the normalized key.
    def unit(x):
        y = x / (1 + math.exp(-x))
        return y / math.sqrt(y * y + eps)

    state = 0.5 * unit(k) / (1 + math.exp(-1))
    out = state * unit(q)
    expected = 0.5 * out / math.sqrt(out * out + eps)
    np.testing.assert_allclose(layer.state[0, 0, 0], state, rtol=1e-6)
    np.testing.assert_allclose(actual, [expected], rtol=1e-6)


if __name__ == "__main__":
    for q, k in ((1e-4, 1e-4), (0, 0), (1, -1)):
        first_step(q, k)
    print("PASS Qwen4 GDN reference small, zero and ordinary Q/K")
