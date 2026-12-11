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
//
// tests/audio_verb_test.cpp -- engine#3864's two front-door pieces, without a model and without HTTP:
//
//   * `wav_to_pcm16k` on the WAV shapes a caller actually uploads (16-bit mono, 16-bit stereo, 24-bit,
//     float32, WAVE_FORMAT_EXTENSIBLE) and on the ones it refuses (8 kHz, mp3, a header with no data chunk),
//     because the refusals are what stop a served transcription from being noise;
//   * `find_audio_model` naming the file a directory is missing, and finding the pair in `onnx/` where the
//     published exports keep it.

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "audio_verb.h"
#include "onnx_graph.h"   // engine#3864: the Constant->initializer fold

namespace fs = std::filesystem;
namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        std::printf("ok   %s\n", what.c_str());
    } else {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

void put16(std::string& s, uint16_t v) {
    s.push_back(char(v & 0xFF));
    s.push_back(char((v >> 8) & 0xFF));
}
void put32(std::string& s, uint32_t v) {
    for (int i = 0; i < 4; ++i) s.push_back(char((v >> (8 * i)) & 0xFF));
}

struct WavSpec {
    uint16_t format = 1;   // 1 = PCM, 3 = IEEE float, 0xFFFE = extensible
    uint16_t channels = 1;
    uint32_t rate = 16000;
    uint16_t bits = 16;
};

// A WAV whose `data` chunk is `payload`, with a correct RIFF size -- the reader trusts neither without checking.
std::string make_wav(const WavSpec& spec, const std::string& payload) {
    std::string body = "WAVE";
    body += "fmt ";
    const uint32_t fmt_size = spec.format == 0xFFFE ? 40u : 16u;
    put32(body, fmt_size);
    put16(body, spec.format);
    put16(body, spec.channels);
    put32(body, spec.rate);
    put32(body, spec.rate * spec.channels * spec.bits / 8);   // byte rate
    put16(body, uint16_t(spec.channels * spec.bits / 8));      // block align
    put16(body, spec.bits);
    if (spec.format == 0xFFFE) {
        put16(body, 22);            // cbSize
        put16(body, spec.bits);     // valid bits
        put32(body, 0);             // channel mask
        put16(body, 1);             // the real format: PCM inside an extensible header
        for (int i = 0; i < 14; ++i) body.push_back('\0');   // the GUID's tail
    }
    body += "data";
    put32(body, uint32_t(payload.size()));
    body += payload;
    std::string out = "RIFF";
    put32(out, uint32_t(body.size()));
    out += body;
    return out;
}

}  // namespace

int main() {
    // 1. 16-bit mono: five samples, the middle one full scale.
    {
        std::string pcm;
        for (int16_t v : {0, 16384, -32768, 8192, -8192}) put16(pcm, uint16_t(v));
        const std::string wav = make_wav({}, pcm);
        std::vector<float> got;
        std::string why;
        check(onebit::audio::wav_to_pcm16k(wav, &got, &why), "a 16 kHz mono PCM16 WAV reads");
        check(got.size() == 5, "one sample per frame");
        check(got.size() == 5 && got[1] == 0.5f && got[2] == -1.0f, "and the values are scaled to [-1, 1]");
    }

    // 2. stereo is averaged, so a silent right channel halves the amplitude rather than doubling the frames.
    {
        std::string pcm;
        for (int i = 0; i < 4; ++i) {
            put16(pcm, uint16_t(20000));   // left
            put16(pcm, 0);                 // right
        }
        WavSpec s;
        s.channels = 2;
        s.bits = 16;
        std::vector<float> got;
        std::string why;
        check(onebit::audio::wav_to_pcm16k(make_wav(s, pcm), &got, &why), "a stereo WAV reads");
        check(got.size() == 4, "and folds to mono (frames, not samples)");
        check(!got.empty() && got[0] > 0.2f && got[0] < 0.35f, "by averaging the channels");
    }

    // 3. 24-bit and float32 are read at their own scale, and extensible headers are the same PCM.
    {
        std::string p24;
        for (int i = 0; i < 3; ++i) {   // +1.0 as a 24-bit sample, little endian
            p24.push_back(char(0x00));
            p24.push_back(char(0x00));
            p24.push_back(char(0x7F));
        }
        WavSpec s;
        s.bits = 24;
        std::vector<float> got;
        std::string why;
        check(onebit::audio::wav_to_pcm16k(make_wav(s, p24), &got, &why), "a 24-bit WAV reads");
        check(!got.empty() && got[0] > 0.99f && got[0] <= 1.0f, "and its full scale is +1");

        std::string pf;
        for (int i = 0; i < 3; ++i) {
            const float v = 0.25f;
            char b[4];
            std::memcpy(b, &v, 4);
            pf.append(b, 4);
        }
        WavSpec f;
        f.format = 3;
        f.bits = 32;
        std::vector<float> gf;
        check(onebit::audio::wav_to_pcm16k(make_wav(f, pf), &gf, &why), "an IEEE float32 WAV reads");
        check(!gf.empty() && gf[0] == 0.25f, "and a float sample is taken as it is");

        WavSpec x;
        x.format = 0xFFFE;
        x.bits = 16;
        std::string p16;
        put16(p16, 1000);
        std::vector<float> gx;
        check(onebit::audio::wav_to_pcm16k(make_wav(x, p16), &gx, &why), "a WAVE_FORMAT_EXTENSIBLE header reads");
        check(!gx.empty(), "and yields samples");
    }

    // 4. What it refuses, by name.
    {
        std::vector<float> got;
        std::string why;
        WavSpec s8;
        s8.rate = 8000;
        std::string p;
        put16(p, 1);
        check(!onebit::audio::wav_to_pcm16k(make_wav(s8, p), &got, &why), "an 8 kHz WAV is refused");
        check(why.find("8000") != std::string::npos && why.find("16000") != std::string::npos,
              "and the message names both rates and the conversion");

        why.clear();
        check(!onebit::audio::wav_to_pcm16k(std::string("ID3\x04\x00\x00\x00\x00\x00\x00", 10), &got, &why),
              "an mp3 is refused");
        check(why.find("ffmpeg") != std::string::npos, "and the message gives the ffmpeg line");

        why.clear();
        std::string no_data = "RIFF";
        put32(no_data, 4);
        no_data += "WAVE";
        check(!onebit::audio::wav_to_pcm16k(no_data, &got, &why), "a WAV with no data chunk is refused");
        check(why.find("data chunk") != std::string::npos, "and says which chunk is missing");
    }


    // 6. engine#3864: a `Constant` node becomes an initializer at parse time, because that is what it is -- and
    // because the published Whisper exports keep their scalars there (164 in whisper-tiny.en's encoder). A hand
    // written ModelProto with one Constant node and one output is enough to hold the fold: the node must be
    // gone, its output must be an initializer with the payload's dims and dtype.
    {
        auto varint = [](std::string& out, uint64_t v) {
            while (v >= 0x80) {
                out.push_back(char((v & 0x7F) | 0x80));
                v >>= 7;
            }
            out.push_back(char(v));
        };
        auto field_bytes = [&](std::string& out, int f, const std::string& v) {
            varint(out, uint64_t(f << 3 | 2));
            varint(out, v.size());
            out += v;
        };
        auto field_varint = [&](std::string& out, int f, uint64_t v) {
            varint(out, uint64_t(f << 3 | 0));
            varint(out, v);
        };
        // TensorProto: dims [2], FLOAT, 8 bytes of payload.
        std::string tensor;
        field_varint(tensor, 1, 2);
        field_varint(tensor, 2, 1);
        field_bytes(tensor, 9, std::string(8, '\x01'));
        // AttributeProto: name "value", t = tensor.
        std::string attr;
        field_bytes(attr, 1, "value");
        field_bytes(attr, 5, tensor);
        // NodeProto: op Constant, output "c0", attribute above.
        std::string node;
        field_bytes(node, 2, "c0");
        field_bytes(node, 4, "Constant");
        field_bytes(node, 5, attr);
        // GraphProto: the node plus one output ValueInfoProto named "c0".
        std::string vi;
        field_bytes(vi, 1, "c0");
        std::string graph;
        field_bytes(graph, 1, node);
        field_bytes(graph, 12, vi);
        std::string model;
        field_bytes(model, 7, graph);

        const fs::path dir = fs::temp_directory_path() / "audio-verb-constant";
        fs::create_directories(dir);
        const fs::path path = dir / "constant.onnx";
        {
            std::ofstream f(path, std::ios::binary);
            f.write(model.data(), std::streamsize(model.size()));
        }
        onebit::npu::pack_import::OnnxGraphInfo g;
        bool threw = false;
        try {
            g = onebit::npu::pack_import::parse_onnx_graph(path.string(), true);
        } catch (const std::exception& e) {
            threw = true;
            std::printf("FAIL parse of the Constant fixture threw: %s\n", e.what());
            ++failures;
        }
        if (!threw) {
            check(g.nodes.empty(), "a Constant node is not left in the node list");
            check(g.init_tensors.size() == 1, "its output is an initializer");
            check(!g.init_tensors.empty() && g.init_tensors[0].name == "c0", "named after the node's output");
            check(!g.init_tensors.empty() && g.init_tensors[0].dtype == 1, "with the payload's dtype");
            check(!g.init_tensors.empty() && g.init_tensors[0].dims == std::vector<int64_t>{2}, "and its dims");
            check(!g.init_tensors.empty() && g.init_tensors[0].raw_len == 8, "and its bytes");
            // The fold is opt-in because the reader is shared: without the flag the graph comes back as written,
            // which is what npu-pack, onnx-info and the OGA importer keep getting (engine#3864 review).
            const auto g_default = onebit::npu::pack_import::parse_onnx_graph(path.string());
            check(g_default.nodes.size() == 1 && g_default.nodes[0].op == "Constant",
                  "without the flag the Constant stays a node (shared readers are untouched)");
            check(g_default.init_tensors.empty(), "and nothing is folded for them");
        }
        // ...and a `Constant` written the other way -- `value_int`, which some exporters emit for a Shape bound --
        // is NOT folded: it stays a node, because its payload cannot be pointed at inside this mapping. The arm
        // exists so the boundary is a decision on the record rather than an accident (engine#4158 review).
        {
            std::string attr_int;
            field_bytes(attr_int, 1, "value_int");
            field_varint(attr_int, 3, 7);
            std::string node_int;
            field_bytes(node_int, 2, "c1");
            field_bytes(node_int, 4, "Constant");
            field_bytes(node_int, 5, attr_int);
            std::string graph_int;
            field_bytes(graph_int, 1, node_int);
            field_bytes(graph_int, 12, vi);
            std::string model_int;
            field_bytes(model_int, 7, graph_int);
            const fs::path p2 = dir / "constant-int.onnx";
            {
                std::ofstream f(p2, std::ios::binary);
                f.write(model_int.data(), std::streamsize(model_int.size()));
            }
            const auto g2 = onebit::npu::pack_import::parse_onnx_graph(p2.string());
            check(g2.nodes.size() == 1 && g2.nodes[0].op == "Constant",
                  "a Constant carrying value_int stays a node (documented boundary)");
            check(g2.init_tensors.empty(), "and nothing is folded for it");
        }
        fs::remove_all(dir);
    }

    // 7. find_audio_model names what a directory lacks.
    {
        const fs::path root = fs::temp_directory_path() / "audio-verb-test";
        fs::remove_all(root);
        fs::create_directories(root / "empty");
        onebit::audio::AudioModelFiles files;
        std::string why;
        check(!onebit::audio::find_audio_model((root / "empty").string(), &files, &why), "an empty directory is not a model");
        check(why.find("encoder_model.onnx") != std::string::npos && why.find("vocab.json") != std::string::npos,
              "and the message names every missing file");
        std::ofstream(root / "empty" / "encoder_model.onnx") << "x";
        std::ofstream(root / "empty" / "decoder_model.onnx") << "x";
        std::ofstream(root / "empty" / "vocab.json") << "{}";
        check(onebit::audio::find_audio_model((root / "empty").string(), &files, &why), "the three files are found");
        check(files.encoder.find("encoder_model.onnx") != std::string::npos, "encoder by name");
        // The published layout: graphs under onnx/, vocabulary at the root.
        const fs::path pub = root / "published";
        fs::create_directories(pub / "onnx");
        std::ofstream(pub / "onnx" / "encoder_model.onnx") << "x";
        std::ofstream(pub / "onnx" / "decoder_model.onnx") << "x";
        std::ofstream(pub / "vocab.json") << "{}";
        onebit::audio::AudioModelFiles pf;
        check(onebit::audio::find_audio_model(pub.string(), &pf, &why), "the onnx/ layout is found too");
        check(pf.encoder.find("onnx/") != std::string::npos, "and the path says which one it took");
        fs::remove_all(root);
    }

    if (failures != 0) {
        std::printf("FAILED: %d\n", failures);
        return 1;
    }
    std::printf("audio verb: all cases ok\n");
    return 0;
}
