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

// engine#3864 (the audio verb): ids -> text.
//
// Whisper's decoder produces token ids, and every existing harness in this tree stops there -- the packs
// carry no tokenizer code, `tools/whisper_transcribe.cpp` prints `ids:` and compares them to
// tests/data/whisper-jfk-ids.json. A served transcription has to be text, so this reads the vocabulary the
// model repo already ships and turns ids into UTF-8.
//
// Decoding GPT-2 style BPE needs no `merges`: the vocabulary is the id -> token table and joining tokens is
// concatenation. What the tokens are written in is the byte-level alphabet BPE trained on (space is `Ġ`,
// newline is `Ċ`, and the bytes that are not printable ASCII live at U+0100 upward), so each token's
// characters are mapped back to the bytes they stand for and the bytes are the text. That is the whole
// algorithm, and it is why this is a page of code rather than a dependency: `ONEBIT_HF_TOKENIZERS` is a
// Rust build option that is OFF by default, and the single binary cannot require it for a transcript.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace onebit::audio {

class WhisperText {
  public:
    // `path` is the repo's `vocab.json` (a flat {"token": id} object, as `onnx-community/whisper-tiny.en`
    // ships) or a `tokenizer.json` whose `model.vocab` holds the same table. The two are told apart by
    // whether the top level has a "model" object.
    static bool load(const std::string& path, WhisperText* out, std::string* why);

    // ids -> UTF-8. Tokens written `<|...|>` are Whisper's own control and timestamp tokens and are dropped:
    // a served transcript is the words, and a timestamp would have to be rendered as SRT/TSV by a caller
    // that asked for it (that is the `response_format` question, not this function's).
    std::string text(const std::vector<int64_t>& ids) const;

    // The id of a named token (`<|startoftranscript|>`, `<|transcribe|>`, `<|en|>`, ...), or false when this
    // vocabulary does not hold it. This is how a caller gets Whisper's special ids right for a vocabulary
    // nobody has measured: the ids are offsets that shift between the multilingual tables (51865) and the
    // English-only ones (51864), which is exactly the bug `npu/forward/include/whisper_ids.h` records, and a
    // table that is read is right by construction where one that is guessed has to be re-pinned per model.
    bool id_of(const std::string& token, int64_t* id) const;

    // How many ordinary (non-`<|...|>`) entries the table holds, for a caller that wants to sanity-check it
    // against the decoder graph's vocabulary width.
    size_t words() const { return words_; }

  private:
    std::vector<std::string> by_id_;   // the raw token, still in the byte-level alphabet
    std::unordered_map<std::string, int64_t> by_token_;
    size_t words_ = 0;
};

// The byte-level alphabet, exposed because a test and a diagnostic both want it: `byte_alphabet()[b]` is the
// code point byte `b` is written as.
const uint32_t* byte_alphabet();

// One token's characters as the bytes they stand for. Characters outside the alphabet are copied through as
// UTF-8, so a vocabulary that is not byte-level (a plain sentencepiece one) still produces its own text.
std::string token_to_bytes(const std::string& token);

}  // namespace onebit::audio
