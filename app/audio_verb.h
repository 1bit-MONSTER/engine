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

// engine#3864 AUDIO VERB (owner said yes 12-10: Whisper speech-to-text in 1bit, /v1/audio/transcriptions).
//
// Two pieces that did not exist because every Whisper path here was a command-line benchmark:
//
//   1. an upload is BYTES, and the harness only ever read a path -- `read_wav_16k_mono` opens a file and
//      assumes 16 kHz mono. So `wav_to_pcm16k` takes the bytes of a RIFF/WAVE file and returns mono f32 at
//      16 kHz, refusing a container it does not read by name instead of transcribing noise.
//   2. a transcription is TEXT, and the harness prints token ids (`tools/whisper_transcribe.cpp`, whose
//      reference is tests/data/whisper-jfk-ids.json). `Transcriber` runs the same chain the harness does --
//      log-mel per 30 s window, encoder, greedy decoder -- and hands the ids to `WhisperText` (npu/whisper_text.h)
//      for the words.
//
// The host route only: no device hook is offered here. A served transcription is one window of a few seconds
// and the NPU path's win is on a workload this is not (engine#1783 measured it on 30 s windows in the
// harness); adding it later is a parameter, not a redesign.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "whisper_text.h"

namespace onebit::audio {

// The bytes of a RIFF/WAVE file as mono f32 in [-1, 1] at 16 kHz. Reads PCM 16/24/32-bit integer and IEEE
// float32; a WAVE_FORMAT_EXTENSIBLE header is accepted for the same three. Anything else (mp3, m4a, webm,
// or a rate that is not 16 kHz) is refused with the conversion to run -- resampling here would be a new
// front end, and Whisper's mel is defined at 16 kHz.
bool wav_to_pcm16k(const std::string& bytes, std::vector<float>* pcm, std::string* why);

// What the operator's `--audio-model` directory has to hold.
struct AudioModelFiles {
    std::string encoder;   // encoder_model.onnx (or the pack's own name for it)
    std::string decoder;   // decoder_model.onnx
    std::string vocab;     // vocab.json, or a tokenizer.json
};

// Find the three files in `dir`, or accept a path with commas. Returns false + why naming what is missing.
bool find_audio_model(const std::string& dir, AudioModelFiles* out, std::string* why);

class Transcriber {
  public:
    // Loads both graphs and the vocabulary once: serve keeps this object for the life of the process, which
    // is what the harness could not do (it prices a load into every run).
    static bool open(const AudioModelFiles& files, Transcriber* out, std::string* why);

    // The prompt for a language: <|startoftranscript|><|lang|><|transcribe|><|notimestamps|> on a multilingual
    // export, <|startoftranscript|><|notimestamps|> on an English-only (`.en`) one, and `en` when `language` is
    // empty. Separate from `run` because its failures are the CALLER's -- a code this vocabulary does not carry, or
    // any code but `en` on an `.en` model -- and a served transcription answers those 400, where a graph the
    // executor cannot run is a 500. One function, one class of answer (engine#4158 review).
    bool language_prompt(const std::string& language, std::vector<int64_t>* prompt, std::string* why) const;

    // One recording -> text. `pcm16k` is what `wav_to_pcm16k` returns and `prompt` what `language_prompt` built.
    // `ids` (optional) gets the tokens, so a caller can compare against the harness's reference decode. A false
    // return here is a FAILURE (the encoder or decoder, not the request).
    bool run(const std::vector<float>& pcm16k, const std::vector<int64_t>& prompt, std::string* text,
             std::vector<int64_t>* ids, std::string* why) const;

    // "vocab 51864, window 448 positions, 80 mel bins" -- the one line serve logs at startup, because a
    // transcript that is wrong for the vocabulary's sake reads exactly like one that is wrong for the audio's.
    std::string describe() const;

  private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace onebit::audio
