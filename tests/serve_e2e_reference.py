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
"""Reference-parity checks for tests/serve_e2e.sh (engine#4975 follow-up).

usage: tests/serve_e2e_reference.py <api> <model-path> <reference-json> <device>

For task/locale fine-tunes, the generic English capital question and the
>3-chunk stream bar in tests/serve_e2e.sh are not a valid failure signal.  This
helper is the opt-in mode: tests/serve_e2e.sh runs it with
`--reference-parity FILE`, where FILE maps the model's basename to the
expected answers recorded from the official transformers run and the model's
stream bar.  The default serve_e2e probe is untouched.

File shape:
{
  "models": {
    "MODEL-FILENAME.gguf": {
      "reference": "repo@revision (transformers X, dtype, device)",
      "answers": {
        "prompt": "expected answer"        # exact after trimming surrounding whitespace
                   | ["accepted 1", "accepted 2"]
      },
      "stream_prompt": "Count to five.",    # optional
      "stream_min_chunks": 4,               # optional, >= 1
      "max_tokens": 48,                     # optional
      "stream_max_tokens": 32               # optional
    }
  }
}
"""
import json
import os
import sys
import urllib.error
import urllib.request

ALIAS = "e2e-model"
DEFAULT_STREAM_PROMPT = "Count to five."
DEFAULT_STREAM_MIN_CHUNKS = 4
DEFAULT_MAX_TOKENS = 48
DEFAULT_STREAM_MAX_TOKENS = 32
REQUEST_TIMEOUT = 300


def fail(device, message):
    print(f"FAIL {device}: {message}")


def positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def load_entry(path, model, device):
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        fail(device, f"reference parity config {path} is unreadable: {exc}")
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("models"), dict):
        fail(device, "reference parity config must be an object with a 'models' object")
        return None
    models = doc["models"]
    name = os.path.basename(model)
    entry = models.get(name)
    if entry is None:
        entry = models.get(model)
    if not isinstance(entry, dict):
        fail(device, f"reference parity config has no entry for {name}")
        return None
    if not isinstance(entry.get("reference"), str) or not entry["reference"].strip():
        fail(device, f"reference parity config entry for {name} has no non-empty reference")
        return None
    answers = entry.get("answers")
    if not isinstance(answers, dict) or not answers:
        fail(device, f"reference parity config entry for {name} has no non-empty answers object")
        return None
    parsed = []
    for prompt, expected in answers.items():
        if not isinstance(prompt, str) or not prompt:
            fail(device, f"reference parity config entry for {name} has an empty prompt")
            return None
        if isinstance(expected, str):
            accepted = [expected]
        elif isinstance(expected, list) and expected and all(isinstance(v, str) for v in expected):
            accepted = expected
        else:
            fail(device, f"reference parity config entry for {name} has a non-string answer for {prompt!r}")
            return None
        if any(not v.strip() for v in accepted):
            fail(device, f"reference parity config entry for {name} has an empty expected answer for {prompt!r}")
            return None
        parsed.append((prompt, accepted))
    stream_min = entry.get("stream_min_chunks", DEFAULT_STREAM_MIN_CHUNKS)
    if not positive_int(stream_min):
        fail(device, f"reference parity config entry for {name} stream_min_chunks must be an integer >= 1")
        return None
    stream_prompt = entry.get("stream_prompt", DEFAULT_STREAM_PROMPT)
    if not isinstance(stream_prompt, str) or not stream_prompt:
        fail(device, f"reference parity config entry for {name} stream_prompt must be a non-empty string")
        return None
    max_tokens = entry.get("max_tokens", DEFAULT_MAX_TOKENS)
    stream_max_tokens = entry.get("stream_max_tokens", DEFAULT_STREAM_MAX_TOKENS)
    if not positive_int(max_tokens) or not positive_int(stream_max_tokens):
        fail(device, f"reference parity config entry for {name} token limits must be integers >= 1")
        return None
    return parsed, stream_prompt, stream_min, max_tokens, stream_max_tokens


def request_json(api, body):
    req = urllib.request.Request(
        api + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_answers(api, device, parsed, max_tokens):
    failed = 0
    name_ok = True
    for index, (prompt, accepted) in enumerate(parsed, 1):
        body = {
            "model": ALIAS,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            reply = request_json(api, body)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
            fail(device, f"reference answer {index} request failed: {exc}")
            return 0, False
        try:
            content = (reply["choices"][0]["message"].get("content") or "")
            name = reply.get("model", "")
        except (KeyError, IndexError, TypeError) as exc:
            fail(device, f"reference answer {index} reply is malformed: {exc}")
            return 0, False
        if index == 1:
            shown = content if content else "<no content>"
            print(f"     said: {shown}")
        if name != ALIAS:
            name_ok = False
        got = content.strip()
        if not any(got == want.strip() for want in accepted):
            wanted = " or ".join(repr(w) for w in accepted)
            fail(device, f"reference answer {index} expected {wanted}, said {content!r}")
            failed += 1
    total = len(parsed)
    matched = total - failed
    if failed == 0:
        print(f"ok   {device}: reference parity answers ({matched}/{total}) match official reference")
    if name_ok:
        print(f"ok   {device}: reply names {ALIAS}")
    else:
        fail(device, f"reply does not name {ALIAS}")
    return matched, name_ok


def check_stream(api, device, prompt, max_tokens, min_chunks):
    body = {
        "model": ALIAS,
        "stream": True,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        api + "/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            for raw in resp:
                if raw.startswith(b"data: {"):
                    chunks += 1
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        fail(device, f"reference stream request failed: {exc}")
        return False
    if chunks >= min_chunks:
        print(f"ok   {device}: streams ({chunks} chunks, bar {min_chunks})")
        return True
    fail(device, f"streams ({chunks} chunks, bar {min_chunks})")
    return False


def main(argv):
    if len(argv) != 5:
        print("usage: serve_e2e_reference.py <api> <model-path> <reference-json> <device>", file=sys.stderr)
        return 2
    api, model, path, device = argv[1], argv[2], argv[3], argv[4]
    api = api.rstrip("/")
    loaded = load_entry(path, model, device)
    if loaded is None:
        return 1
    parsed, stream_prompt, stream_min, max_tokens, stream_max_tokens = loaded
    matched, name_ok = check_answers(api, device, parsed, max_tokens)
    stream_ok = check_stream(api, device, stream_prompt, stream_max_tokens, stream_min)
    return 0 if matched == len(parsed) and name_ok and stream_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
