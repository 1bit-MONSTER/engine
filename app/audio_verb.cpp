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

#include "audio_verb.h"

#include "audio_exec.h"                 // run_audio_graph / run_decoder_graph / DecoderStepCache
#include "forward/include/audio_mel.h"  // MelConfig, log_mel_spectrogram
#include "forward/include/file_create.h"  // onebit_fopen_private_wb: 0600 dumps, no symlink follow
#include "forward/include/whisper_ids.h"
#include "onnx_graph.h"                 // parse_onnx_graph, OnnxGraphInfo

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>    // fwrite / fprintf on the 0600 dump files
#include <filesystem>
#include <memory>

namespace fs = std::filesystem;
using onebit::npu::pack_import::AudioRunResult;
using onebit::npu::pack_import::DecoderStepCache;
using onebit::npu::pack_import::OnnxGraphInfo;
using onebit::npu::pack_import::parse_onnx_graph;
using onebit::npu::pack_import::run_audio_graph;
using onebit::npu::pack_import::run_decoder_graph;

namespace onebit::audio {
namespace {

uint32_t le32(const std::string& b, size_t off) {
    return uint32_t(uint8_t(b[off])) | (uint32_t(uint8_t(b[off + 1])) << 8) | (uint32_t(uint8_t(b[off + 2])) << 16) |
           (uint32_t(uint8_t(b[off + 3])) << 24);
}
uint16_t le16(const std::string& b, size_t off) {
    return uint16_t(uint8_t(b[off]) | (uint16_t(uint8_t(b[off + 1])) << 8));
}

}  // namespace

bool wav_to_pcm16k(const std::string& bytes, std::vector<float>* pcm, std::string* why) {
    // 12 bytes is a header with no chunks in it -- a real (if useless) file, and the chunk loop below is what
    // decides it is missing a `data` chunk. Refusing on a length here reported such a file as "not a WAV".
    if (bytes.size() < 12 || bytes.compare(0, 4, "RIFF") != 0 || bytes.compare(8, 4, "WAVE") != 0) {
        *why = "not a RIFF/WAVE file (mp3, m4a, webm and ogg are not decoded here: "
               "convert first, e.g. ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav)";
        return false;
    }
    size_t off = 12;
    uint16_t channels = 0, bits = 0, format = 1;
    uint32_t rate = 0;
    const char* data = nullptr;
    size_t data_bytes = 0;
    while (off + 8 <= bytes.size()) {
        const std::string id = bytes.substr(off, 4);
        const uint32_t size = le32(bytes, off + 4);
        const size_t body = off + 8;
        if (body + size > bytes.size()) {
            *why = "the WAV chunk \"" + id + "\" claims " + std::to_string(size) + " bytes but the file ends";
            return false;
        }
        if (id == "fmt ") {
            if (size < 16) {
                *why = "the WAV fmt chunk is " + std::to_string(size) + " bytes";
                return false;
            }
            format = le16(bytes, body);
            channels = le16(bytes, body + 2);
            rate = le32(bytes, body + 4);
            bits = le16(bytes, body + 14);
            if (format == 0xFFFE && size >= 40) format = le16(bytes, body + 24);   // WAVE_FORMAT_EXTENSIBLE
        } else if (id == "data") {
            data = bytes.data() + body;
            data_bytes = size;
        }
        off = body + size + (size & 1);
    }
    if (data == nullptr) {
        *why = "the WAV has no data chunk";
        return false;
    }
    if (channels == 0 || rate == 0) {
        *why = "the WAV declares " + std::to_string(channels) + " channel(s) at " + std::to_string(rate) + " Hz";
        return false;
    }
    const bool f32 = format == 3 && bits == 32;
    const bool i16 = format == 1 && bits == 16;
    const bool i24 = format == 1 && bits == 24;
    const bool i32 = format == 1 && bits == 32;
    if (!f32 && !i16 && !i24 && !i32) {
        *why = "the WAV is format " + std::to_string(format) + " at " + std::to_string(bits) + " bits; this reads " +
               "PCM 16/24/32-bit integer and IEEE float32 (-ar 16000 -acodec pcm_s16le in ffmpeg)";
        return false;
    }
    // Whisper's front end is defined at 16 kHz; a resampler is a new front end with its own accuracy claim, so a
    // rate conversion is the caller's (ffmpeg does it better than a stub here would).
    if (rate != 16000) {
        *why = "the WAV is " + std::to_string(rate) + " Hz; Whisper's mel is defined at 16000 (convert with " +
               "ffmpeg -i in.wav -ar 16000 -ac 1 out.wav)";
        return false;
    }
    const size_t frame_bytes = size_t(bits / 8) * channels;
    if (frame_bytes == 0) {
        *why = "the WAV frame size is zero";
        return false;
    }
    const size_t frames = data_bytes / frame_bytes;
    pcm->clear();
    pcm->reserve(frames);
    for (size_t i = 0; i < frames; ++i) {
        double sum = 0.0;
        for (uint16_t c = 0; c < channels; ++c) {
            const size_t at = i * frame_bytes + size_t(c) * size_t(bits / 8);
            if (f32) {
                float v = 0.0f;
                std::memcpy(&v, data + at, 4);
                sum += double(v);
            } else if (i16) {
                sum += double(int16_t(le16(bytes, size_t(data - bytes.data()) + at))) / 32768.0;
            } else if (i24) {
                const int32_t v = int32_t(uint32_t(uint8_t(data[at])) | (uint32_t(uint8_t(data[at + 1])) << 8) |
                                          (uint32_t(uint8_t(data[at + 2])) << 16));
                sum += double(v >= 0x800000 ? v - 0x1000000 : v) / 8388608.0;
            } else {
                const int32_t v = int32_t(le32(bytes, size_t(data - bytes.data()) + at));
                sum += double(v) / 2147483648.0;
            }
        }
        pcm->push_back(float(sum / double(channels)));
    }
    if (pcm->empty()) {
        *why = "the WAV data chunk holds no whole frame";
        return false;
    }
    return true;
}

bool find_audio_model(const std::string& dir, AudioModelFiles* out, std::string* why) {
    const fs::path root(dir);
    std::error_code ec;
    if (!fs::is_directory(root, ec)) {
        *why = dir + " is not a directory (expected encoder_model.onnx, decoder_model.onnx and vocab.json in it)";
        return false;
    }
    // The published layout puts the graphs in `onnx/` and the vocabulary at the repository root
    // (onnx-community/whisper-*), so both levels are searched; the top first, because a directory an operator
    // assembled by hand usually has the two graphs beside the vocab.
    auto pick = [&](const std::vector<std::string>& names) {
        for (const fs::path& base : {root, root / "onnx"})
            for (const auto& n : names)
                if (fs::is_regular_file(base / n, ec)) return (base / n).string();
        return std::string();
    };
    out->encoder = pick({"encoder_model.onnx", "encoder.onnx"});
    out->decoder = pick({"decoder_model.onnx", "decoder.onnx"});
    out->vocab = pick({"vocab.json", "tokenizer.json"});
    if (out->encoder.empty() || out->decoder.empty() || out->vocab.empty()) {
        *why = dir + " is missing " + (out->encoder.empty() ? "encoder_model.onnx " : "") +
               (out->decoder.empty() ? "decoder_model.onnx " : "") + (out->vocab.empty() ? "vocab.json" : "") +
               " (looked at the top level and in onnx/; onnx-community/whisper-* publishes the pair under onnx/ "
               "and vocab.json at the root)";
        return false;
    }
    return true;
}

struct Transcriber::Impl {
    OnnxGraphInfo enc, dec;
    MelConfig cfg;
    WhisperIds slot;
    int64_t window = 128;
    int64_t vocab = 0;
    bool english_only = false;
    WhisperText text;
};

bool Transcriber::open(const AudioModelFiles& files, Transcriber* out, std::string* why) {
    auto impl = std::make_shared<Impl>();
    try {
        // fold_constants ON: the published exports keep scalars and shape constants in `Constant` nodes and the
        // executor reads initializers. The fix for engine#4218 (a step replaying tensors the file order had already
        // produced) is `step_invariant_nodes` (audio_exec.h), which computes the cache's invariant set to a fixpoint, so
        // which tensors a step replays no longer depends on how the exporter wrote `graph.node`.
        // sort_nodes ON: the executor resolves a node's inputs in one pass, so it needs producer-before-consumer for any
        // export, and the reason this was off -- a sorted decoder losing `model.decoder.embed_tokens.weight` between step 1
        // and step 2 -- was `Transpose` reading a produced tensor only, fixed in engine#4287. The witness is
        // tests/onnx_repack_test.cpp's tied-head arm: the same four-node graph in both orders and SORTED, driven for two
        // cached steps, asserting a bit-identical logits row. Both flags stay opt-in, so every other reader of the shared
        // function is untouched.
        impl->enc = parse_onnx_graph(files.encoder, true, true);
        impl->dec = parse_onnx_graph(files.decoder, true, true);
    } catch (const std::exception& e) {
        *why = std::string("reading the graphs: ") + e.what();
        return false;
    }
    // The decoder's declared shapes carry the two facts a wrong guess breaks: the token window (128 for the
    // small exports, 448 for large-v3 -- a 128-wide window against a 448-wide graph builds a mask the scores
    // cannot broadcast against, measured in engine#1783) and the vocabulary width the special ids are offsets
    // into (whisper-small exports 51865, large-v3 51866).
    if (!impl->dec.input_dims.empty() && impl->dec.input_dims[0].size() == 2 && impl->dec.input_dims[0][1] > 0)
        impl->window = impl->dec.input_dims[0][1];
    if (!impl->dec.output_dims.empty() && !impl->dec.output_dims[0].empty()) impl->vocab = impl->dec.output_dims[0].back();
    if (impl->vocab <= 0) {
        *why = "the decoder graph declares no output vocabulary width";
        return false;
    }
    std::string vwhy;
    if (!WhisperText::load(files.vocab, &impl->text, &vwhy)) {
        *why = vwhy;
        return false;
    }
    // The special ids come from the VOCABULARY when it holds them, and only fall back to the measured table by
    // width. `whisper-ids.h` pins whole families (51865 multilingual, 51866 large-v3) and learned the hard way
    // that the offsets shift between them; a vocabulary that carries `<|startoftranscript|>` and its neighbours
    // says which id each one is, so no width has to be measured again -- whisper-tiny.en's 51864 was the case
    // that had no entry at all.
    {
        const struct {
            const char* token;
            int64_t* slot;
        } named[] = {
            {"<|startoftranscript|>", &impl->slot.sot},
            {"<|en|>", &impl->slot.lang_en},
            {"<|transcribe|>", &impl->slot.transcribe},
            {"<|notimestamps|>", &impl->slot.no_timestamps},
            {"<|endoftext|>", &impl->slot.eot},
        };
        bool all = true;
        for (const auto& n : named)
            if (!impl->text.id_of(n.token, n.slot)) all = false;
        if (!all) {
            if (!whisper_ids_for_vocab(impl->vocab, &impl->slot)) {
                *why = "the vocabulary " + files.vocab + " does not name " + "<|startoftranscript|>/<|transcribe|>/" +
                       "<|notimestamps|>/<|endoftext|>, and there is no measured layout for a vocabulary of " +
                       std::to_string(impl->vocab) + " (npu/forward/include/whisper_ids.h)";
                return false;
            }
        }
    }
    // engine#3864: an ENGLISH-ONLY model does not take the multilingual prefix. whisper's `.en` family (51864,
    // one token below the multilingual 51865) is prompted with <|startoftranscript|><|notimestamps|>; feeding it
    // <|en|><|transcribe|> as well -- which the vocabulary does contain, as base-table leftovers -- decodes to
    // ") I) I) I) ..." and never reaches a real token. The width is the only family signal the export ships.
    impl->english_only = impl->vocab == 51864;
    // 80 bins is Whisper's default and every export but large-v3's; the encoder's first Conv declares its own.
    // The encoder input is [1, bins, frames] in the exports this was measured on, but a graph that declares
    // [1, frames, bins] is the same model and the smaller axis is the mel-bin count either way (80 for v1/v2,
    // 128 for large-v3, against 3000 frames).
    impl->cfg.bins = 80;
    if (!impl->enc.input_dims.empty() && impl->enc.input_dims[0].size() == 3) {
        const int64_t a = impl->enc.input_dims[0][1], b = impl->enc.input_dims[0][2];
        if (a > 0 && b > 0) impl->cfg.bins = int(std::min(a, b));
    }
    out->impl_ = impl;
    return true;
}

std::string Transcriber::describe() const {
    const Impl& i = *impl_;
    return "vocab " + std::to_string(i.vocab) + ", token window " + std::to_string(i.window) + " positions, " +
           std::to_string(i.cfg.bins) + " mel bins, " + std::to_string(i.text.words()) + " text tokens";
}

bool Transcriber::language_prompt(const std::string& language, std::vector<int64_t>* prompt,
                                  std::string* why) const {
    const Impl& i = *impl_;
    const std::string lang = language.empty() ? std::string("en") : language;
    if (i.english_only) {
        if (lang != "en") {
            *why = "this is an English-only Whisper model (vocabulary " + std::to_string(i.vocab) +
                   ") and cannot transcribe '" + lang + "': use a multilingual export for that";
            return false;
        }
        *prompt = {i.slot.sot, i.slot.no_timestamps};   // this family has no language or task token
        return true;
    }
    int64_t lang_id = 0;
    if (!i.text.id_of("<|" + lang + "|>", &lang_id)) {
        *why = "the vocabulary does not carry the language token <|" + lang +
               "|>: pass a Whisper language code this export knows, or leave it out for English";
        return false;
    }
    *prompt = {i.slot.sot, lang_id, i.slot.transcribe, i.slot.no_timestamps};
    return true;
}

bool Transcriber::run(const std::vector<float>& pcm16k, const std::vector<int64_t>& prompt, std::string* text,
                      std::vector<int64_t>* ids, std::string* why) const {
    const Impl& i = *impl_;
    if (pcm16k.empty()) {
        *why = "no samples";
        return false;
    }
    if (prompt.empty()) {
        *why = "no prompt: build one with language_prompt()";
        return false;
    }
    // engine#1783's windowing, kept: a recording longer than 30 s is cut into consecutive 30 s windows, each
    // padded with silence and turned into its OWN log-mel, because the log-mel is normalised against its own
    // maximum -- a mel computed over the whole recording and cut afterwards is a different input (measured).
    const size_t want = size_t(i.cfg.sample_rate) * 30;
    const size_t n_windows = std::max<size_t>(1, (pcm16k.size() + want - 1) / want);
    std::vector<int64_t> all;      // this window's ids
    std::vector<int64_t> every;    // the whole recording's, in order
    std::string out;
    for (size_t w = 0; w < n_windows; ++w) {
        const size_t from = w * want;
        const size_t to = std::min(pcm16k.size(), from + want);
        std::vector<float> chunk(pcm16k.begin() + std::ptrdiff_t(from), pcm16k.begin() + std::ptrdiff_t(to));
        chunk.resize(want, 0.0f);
        std::vector<float> mel;
        if (!log_mel_spectrogram(chunk.data(), chunk.size(), i.cfg, &mel)) {
            *why = "the mel front end refused window " + std::to_string(w);
            return false;
        }
        // engine#3864: ONEBIT_AUDIO_DUMP=<prefix> writes the mel window and the encoder output, so a transcript
        // that is wrong can be compared against a reference (onnxruntime's CPU EP on the same pair) instead of
        // being guessed at. Little-endian f32; the mel is (bins, frames), the encoder output (d0 x d1 x d2).
        if (const char* dump = std::getenv("ONEBIT_AUDIO_DUMP")) {
            const std::string pre = std::string(dump) + "-w" + std::to_string(w);
            // 0600 and never through a symlink (file_create.h): the path is built from an environment variable.
            if (std::FILE* f = onebit_fopen_private_wb((pre + "-mel.bin").c_str())) {
                std::fwrite(mel.data(), sizeof(float), mel.size(), f);
                std::fclose(f);
            }
            if (std::FILE* d = onebit_fopen_private_wb((pre + "-mel.dims").c_str())) {
                std::fprintf(d, "%d %d\n", int(i.cfg.bins), int(i.cfg.frames));
                std::fclose(d);
            }
        }
        AudioRunResult xa;
        if (!run_audio_graph(i.enc, mel.data(), i.cfg.bins, i.cfg.frames, "", &xa, why)) {
            *why = "encoder at window " + std::to_string(w) + ": " + *why;
            return false;
        }
        if (const char* dump = std::getenv("ONEBIT_AUDIO_DUMP")) {
            const std::string pre = std::string(dump) + "-w" + std::to_string(w);
            if (std::FILE* f = onebit_fopen_private_wb((pre + "-xa.bin").c_str())) {
                std::fwrite(xa.data.data(), sizeof(float), xa.data.size(), f);
                std::fclose(f);
            }
            if (std::FILE* dd = onebit_fopen_private_wb((pre + "-xa.dims").c_str())) {
                for (int64_t dim : xa.dims) std::fprintf(dd, "%lld ", static_cast<long long>(dim));
                std::fprintf(dd, "\n");
                std::fclose(dd);
            }
        }
        std::vector<int64_t> seq = prompt;
        DecoderStepCache dcache;
        while (true) {
            if (seq.size() >= size_t(i.window)) break;   // the token window filled before <|endoftext|>
            std::vector<int64_t> toks(size_t(i.window), i.slot.eot);   // HF pads with <|endoftext|>
            for (size_t k = 0; k < seq.size(); ++k) toks[k] = seq[k];
            dcache.output_row = int64_t(seq.size()) - 1;
            AudioRunResult y;
            if (!run_decoder_graph(i.dec, toks.data(), i.window, xa.data.data(), xa.dims, "", &y, why, &dcache)) {
                *why = "decoder at window " + std::to_string(w) + " step " + std::to_string(seq.size()) + ": " + *why;
                return false;
            }
            const int64_t out_vocab = y.dims.empty() ? 0 : y.dims.back();
            if (out_vocab <= 0 || y.data.size() < size_t(seq.size()) * size_t(out_vocab)) {
                *why = "the decoder returned " + std::to_string(y.dims.empty() ? 0 : y.dims.back()) +
                       " logits per position, which the token window cannot index";
                return false;
            }
            const size_t row = (seq.size() - 1) * size_t(out_vocab);
            int64_t best = 0;
            for (int64_t v = 1; v < out_vocab; ++v)
                if (y.data[row + size_t(v)] > y.data[row + size_t(best)]) best = v;
            if (best == i.slot.eot) break;
            seq.push_back(best);
            all.push_back(best);
        }
        // Windows are separated by whatever the decode produced; a space keeps two windows' words apart
        // without inventing a line structure a caller did not ask for.
        if (!out.empty()) out += ' ';
        out += i.text.text(all);
        every.insert(every.end(), all.begin(), all.end());
        all.clear();
    }
    if (ids != nullptr) *ids = every;
    *text = out;
    return true;
}

}  // namespace onebit::audio
