#pragma once

#include <cstdint>
#include <vector>

namespace q4nx {

// One sequence and one HC stream. Slice the stream-specific weights on the
// outer HC axis. The table and value projection are common to all streams.
struct PleState {
    int ngram = 3;
    int heads = 8;          // per length, starting with bigrams
    int conv_k = 4;
    int embed_dim = 2048;   // concatenated width, normally H
    int H = 2048;
    int eos_token_id = 0;
    float eps = 1e-6f;

    std::vector<std::uint64_t> layer_multipliers; // [ngram]
    std::vector<std::uint32_t> head_offsets, head_vocab_sizes; // [(ngram-1)*heads]
    // One borrowed flat table covering every offset + vocab size. Each row
    // contains embed_dim / ((ngram-1)*heads) contiguous floats.
    std::vector<const float*> tables;
    std::vector<float> key_w, proj_w; // key and value, each [H][embed_dim]
    std::vector<float> norm_key_w, norm_query_w, norm_w; // [H], last is norm_conv
    std::vector<float> conv_w; // [H][conv_k], oldest tap first
    const float* hidden = nullptr; // current pre-attention residual [H]

    std::vector<int> hist; // up to ngram-1 ids, oldest first
    std::vector<float> conv_hist; // ring of normalized gated values
    std::int64_t next_pos = 0;
};

// Call in order from pos 0 (resets both histories). A non-null past overrides
// hist for hashing only. Supply image positions as image_token_id or EOS if
// unset. Add out[H] to this stream's hidden before calling hc_mix.
void ple_step(PleState& s, const int* past, int n_past, int token, int pos, float* out);

} // namespace q4nx
