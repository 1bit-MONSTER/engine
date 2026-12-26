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
"""Import Microsoft's BitNet b1.58 2B4T I2_S release for a ReLU²-capable engine."""
import argparse
import hashlib
import math
import mmap
import os
from pathlib import Path
import struct
import tempfile

import numpy as np

# Other BitNet kernels also use type 36 for incompatible lane arrangements.
SOURCE_SHA = "4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162"
ARCH = b"bitnet-b1.58"
# The release GGUF ends the assistant prefix with end_of_text. Use the
# matching 2B4T tokenizer_config.json turn format and eot_id instead.
CHAT = (b"{% for message in messages %}"
        b"{{ (message['role'] | capitalize) + ': ' + (message['content'] | trim) + '<|eot_id|>' }}"
        b"{% endfor %}{% if add_generation_prompt %}{{ 'Assistant: ' }}{% endif %}")


def string(s):
    return struct.pack("<Q", len(s)) + s


def read_string(f):
    return f.read(struct.unpack("<Q", f.read(8))[0])


def skip_value(f, kind):
    if kind == 8:
        f.seek(struct.unpack("<Q", f.read(8))[0], 1)
    elif kind == 9:
        inner, count = struct.unpack("<IQ", f.read(12))
        if inner == 8:
            for _ in range(count):
                skip_value(f, inner)
        else:
            f.seek(count * (1, 1, 2, 2, 4, 4, 4, 1)[inner], 1)
    else:
        f.seek((1, 1, 2, 2, 4, 4, 4, 1)[kind], 1)


def tq2(packed, scale):
    # Each group of 32 bytes represents four successive 32-lane vectors.
    # TQ2_0 reverses the pair order and repeats the scale per 256 weights.
    x = np.frombuffer(packed, dtype=np.uint8).reshape(-1, 64)
    if np.any(x & (x >> 1) & 0x55):
        raise ValueError("reserved I2_S code")
    if not 0 < scale <= 65504:
        raise ValueError("invalid I2_S scale")
    blocks = np.empty((len(x), 66), dtype=np.uint8)
    blocks[:, :64] = (x << 6) | ((x & 12) << 2) | ((x & 48) >> 2) | (x >> 6)
    blocks[:, 64:] = np.frombuffer(struct.pack("<e", scale), dtype=np.uint8)
    return blocks


def convert(f, out):
    if hashlib.sha256(f).hexdigest() != SOURCE_SHA:
        raise ValueError("expected Microsoft's official 2B4T ggml-model-i2_s.gguf (SHA256 mismatch)")
    magic, version, nt, nk = struct.unpack("<4sIQQ", f.read(24))
    out.write(struct.pack("<4sIQQ", magic, version, nt, nk + 2))
    for _ in range(nk):
        key = read_string(f)
        start = f.tell()
        skip_value(f, struct.unpack("<I", f.read(4))[0])
        raw = f[start:f.tell()]
        if key == b"general.architecture":
            raw = struct.pack("<I", 8) + string(b"bitnet")
        elif key == b"general.file_type":
            raw = struct.pack("<II", 4, 37)
        elif key == b"tokenizer.chat_template":
            raw = struct.pack("<I", 8) + string(CHAT)
        elif key == b"tokenizer.ggml.eos_token_id":
            raw = struct.pack("<II", 4, 128009)
        out.write(string(key.replace(ARCH + b".", b"bitnet.", 1)) + raw)
    for key, value in [(b"bitnet.hidden_activation", b"relu2"),
                       (b"tokenizer.ggml.pre", b"llama-bpe")]:
        out.write(string(key) + struct.pack("<I", 8) + string(value))

    tensors = []
    offset = 0
    for _ in range(nt):
        start = f.tell()
        read_string(f)
        rank = struct.unpack("<I", f.read(4))[0]
        n = math.prod(struct.unpack("<" + "Q" * rank, f.read(8 * rank)))
        out.write(f[start:f.tell()])
        kind, pos = struct.unpack("<IQ", f.read(12))
        tensors.append((kind, pos, n))
        out.write(struct.pack("<IQ", 35 if kind == 36 else kind, offset))
        size = {0: n * 4, 1: n * 2, 36: n // 256 * 66}[kind]
        offset += (size + 31) & ~31
    base = (f.tell() + 31) & ~31
    for kind, pos, n in tensors:
        out.write(bytes(-out.tell() % 32))
        pos += base
        if kind == 36:
            end = pos + n // 4
            scale = struct.unpack_from("<f", f, end)[0]
            out.write(tq2(f[pos:end], scale))
        else:
            size = n * (4 if kind == 0 else 2)
            for i in range(0, size, 1 << 22):
                out.write(f[pos+i:pos+min(size, i+(1 << 22))])
    out.write(bytes(-out.tell() % 32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    with args.source.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as f:
        with tempfile.NamedTemporaryFile(dir=args.output.parent) as tmp:
            convert(f, tmp)
            tmp.flush()
            os.link(tmp.name, args.output)


if __name__ == "__main__":
    main()
