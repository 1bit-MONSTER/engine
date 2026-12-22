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
#
# Writes the derived goldens in this directory with deepseek-ai's own encoder, so every expected string here is the
# authors' output, never ours. test_input_N.json / test_output_N.txt are deepseek-ai's files verbatim
# (DeepSeek-V4-Flash-0731@7872f01b encoding/tests, MIT, LICENSE here); the rest come from their encode_messages:
#   case_N.prompt.txt   the serving prompt: every turn but the last, then the generation prompt
#   case_2.keep.txt     vector 2 with an explicit drop_thinking=False (a request field over the default)
#   case_2.chat.txt     vector 2 in chat mode (thinking off)
#   case_2.high.txt     vector 2 with reasoning_effort="high", and case_2.max.txt with "max" (the 0731 release's levels)
#   token_ids.json      every golden above (and test_output_1/2.txt) as token ids from DeepSeek's own tokenizer.json,
#                       through the Hugging Face `tokenizers` library: encode(text, add_special_tokens=False), because
#                       the encoder's text already carries <｜begin▁of▁sentence｜> (id 0), and special tokens written in
#                       the text are matched as tokens (the library's default)
#   tokenizer.tar.xz    that tokenizer.json, packed reproducibly (CMake unpacks it into the build tree for the test)
#
# usage: python3 -I tests/data/deepseek4/regen.py PATH/TO/encoding_dsv4.py PATH/TO/tokenizer.json
#        (the `tokenizers` package must be importable)
import copy, importlib.util, json, os, sys

here = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) != 3 or sys.argv[1] in ("-h", "--help"):
    print("usage: regen.py PATH/encoding_dsv4.py PATH/tokenizer.json\n"
          "  rewrites the case_*.txt goldens beside this file with DeepSeek's encode_messages, token_ids.json with\n"
          "  DeepSeek's tokenizer, and tokenizer.tar.xz (deepseek-ai/DeepSeek-V4-Flash-0731@7872f01b; see provenance.json)")
    sys.exit(0 if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help") else 2)
spec = importlib.util.spec_from_file_location("encoding_dsv4", sys.argv[1])
enc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enc)


def read(name):
    with open(os.path.join(here, name), encoding="utf-8") as f:
        return f.read()


def case(n):
    d = json.loads(read(f"test_input_{n}.json"))
    if isinstance(d, dict):
        msgs = d["messages"]
        msgs[0]["tools"] = d["tools"]  # as their test does: the tools ride on the system turn
        return msgs
    return d


def write(name, text):
    with open(os.path.join(here, name), "w", encoding="utf-8", newline="") as f:
        f.write(text)


for n in (1, 2):
    m = case(n)
    if enc.encode_messages(copy.deepcopy(m), thinking_mode="thinking") != read(f"test_output_{n}.txt"):
        sys.exit(f"vector {n}: the encoder does not reproduce test_output_{n}.txt")
    write(f"case_{n}.prompt.txt", enc.encode_messages(copy.deepcopy(m[:-1]), thinking_mode="thinking"))
m = case(2)
write("case_2.keep.txt", enc.encode_messages(copy.deepcopy(m), thinking_mode="thinking", drop_thinking=False))
write("case_2.chat.txt", enc.encode_messages(copy.deepcopy(m), thinking_mode="chat"))
for effort in ("high", "max"):
    write(f"case_2.{effort}.txt", enc.encode_messages(copy.deepcopy(m), thinking_mode="thinking", reasoning_effort=effort))
from tokenizers import Tokenizer  # noqa: E402  (only needed past this point)
import hashlib, io, tarfile  # noqa: E402

tok = Tokenizer.from_file(sys.argv[2])
goldens = ["test_output_1.txt", "test_output_2.txt", "case_1.prompt.txt", "case_2.prompt.txt",
           "case_2.keep.txt", "case_2.chat.txt", "case_2.high.txt", "case_2.max.txt"]
ids = {g: tok.encode(read(g), add_special_tokens=False).ids for g in goldens}
write("token_ids.json", json.dumps(ids, indent=0) + "\n")

# reproducible: one member, fixed name/mtime/owner/mode, so the same tokenizer.json gives the same bytes
with open(sys.argv[2], "rb") as f:
    data = f.read()
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as t:
    info = tarfile.TarInfo("tokenizer.json")
    info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(data), 0, 0o644, 0, 0, "", ""
    t.addfile(info, io.BytesIO(data))
with open(os.path.join(here, "tokenizer.tar.xz"), "wb") as f:
    f.write(buf.getvalue())
print(f"ok (tokenizer.json sha256 {hashlib.sha256(data).hexdigest()})")
