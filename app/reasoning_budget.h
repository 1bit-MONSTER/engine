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
#pragma once

// reasoning_budget.h -- the reasoning-budget state machine for the routes that do NOT run the vendored
// llama.cpp sampler (the NPU routes: app/unified.cpp + npu/generate.cpp, and app/forward_serve.cpp).
//
// The llama.cpp route enforces `reasoning_budget_tokens` in its sampler
// (third_party/llama.cpp/common/reasoning-budget.cpp): it counts generated tokens inside the think block, then
// masks every logit but a forced token sequence (optional budget message + the model's own closing think tag)
// and feeds those tokens through the model, after which DONE is passthrough (re-armed by a later start tag).
//
// This is the same machine, token-level, for a route whose loop chooses tokens itself: the caller asks
// forcing()/next_forced() BEFORE the next choice and emits that token instead of sampling (so the close tag goes
// into the model's context and the answer continues after it), then reports every emitted token through
// accept(). Adapted from an outside take that worked on decoded text pieces; checked against the vendored
// sampler, these are the points where that take differed and this one follows the vendored behaviour:
//   * token forcing, not text emission: emitting the closing tag to the client only would leave the model still
//     thinking and label its reasoning as `content`;
//   * budget 0 closes the block at once (vendored: remaining <= 0 -> FORCING right after the start tag); only a
//     NEGATIVE budget (-1) / no budget is unlimited (the outside take treated 0 as unlimited);
//   * UTF-8: a token piece can be a partial multi-byte sequence, so the force waits for the piece to complete it
//     (vendored WAITING_UTF8);
//   * after DONE a new start-tag sequence re-arms a fresh budget (vendored re-arms in DONE);
//   * the forced sequence ends when it is exhausted OR an end-tag sequence matched on the forced tokens,
//     whichever comes first (vendored: match >= 0 || force_pos >= size).
// Pure (token ids + one text piece), so it is host-tested (tests/reasoning_budget_test.cpp) with no model.
#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace onebit {

// The vendored check (third_party/llama.cpp/common/unicode.cpp common_utf8_is_complete): true when the string
// does not end inside a multi-byte sequence. Empty counts as complete.
inline bool reasoning_budget_utf8_complete(const std::string& s) {
    if (s.empty()) return true;
    for (int i = 1; i <= int(std::min<size_t>(4, s.size())); i++) {
        const unsigned char c = static_cast<unsigned char>(s[s.size() - size_t(i)]);
        if ((c & 0xC0) != 0x80) {
            const int expected = (c >= 0xF0) ? 4 : (c >= 0xE0) ? 3 : (c >= 0xC0) ? 2 : 1;
            return i >= expected;
        }
    }
    return false;
}

class ReasoningBudget {
public:
    enum class State { Idle, Counting, WaitingUtf8, Forcing, Done };

    // budget: -1/negative = unlimited (never forces), 0 = close the block at once once it is open, N > 0 = close
    //         after N generated tokens inside the block.
    // start_tokens / end_tokens: the model template family's think open / close tag token sequences.
    // forced_tokens: what is emitted when the budget fires - the optional message tokens followed by the closing
    //                tag tokens (the first end-tag sequence, as the vendored sampler builds it).
    // prompt_opens: the prompt's generation part ends inside the think block.
    // prompt_closed: the prompt carries a closed think block (e.g. the empty block of a thinking-off request).
    ReasoningBudget(int budget, std::vector<int> start_tokens, std::vector<int> end_tokens,
                    std::vector<int> forced_tokens, bool prompt_opens, bool prompt_closed)
        : budget_(budget), start_(std::move(start_tokens)), end_(std::move(end_tokens)),
          forced_(std::move(forced_tokens)) {
        if (budget_ < 0 || forced_.empty()) {
            unlimited_ = true;
            state_ = State::Done;
            return;
        }
        remaining_ = budget_;
        if (prompt_opens) {
            state_ = State::Counting;
            if (remaining_ <= 0) {
                state_ = State::Forcing;
                force_pos_ = 0;
            }
        } else if (prompt_closed) {
            state_ = State::Done;
        } else {
            state_ = State::Idle;
        }
    }

    bool unlimited() const { return unlimited_; }
    State state() const { return state_; }
    bool forcing() const { return state_ == State::Forcing; }
    // Valid while forcing(): the token the caller must emit next instead of sampling.
    int next_forced() const { return forced_[size_t(force_pos_)]; }
    int remaining() const { return remaining_; }
    int spent() const { return spent_; }
    int forced_count() const { return force_pos_; }

    // Report one emitted token (its id and decoded piece). Call it right after the token is emitted, before asking
    // forcing() for the NEXT token. A forced token is reported the same way.
    void accept(int token, const std::string& piece) {
        if (unlimited_) return;
        switch (state_) {
            case State::Idle:
                note(seen_start_, start_, token);
                if (matched(seen_start_, start_)) {
                    state_ = State::Counting;
                    remaining_ = budget_;
                    seen_end_.clear();
                    if (remaining_ <= 0) {
                        state_ = State::Forcing;
                        force_pos_ = 0;
                    }
                }
                break;
            case State::Counting:
            case State::WaitingUtf8: {
                note(seen_end_, end_, token);
                if (matched(seen_end_, end_)) {  // the model closed the block itself first
                    state_ = State::Done;
                    break;
                }
                const bool full = reasoning_budget_utf8_complete(piece);
                if (state_ == State::WaitingUtf8) {
                    if (full) {
                        state_ = State::Forcing;
                        force_pos_ = 0;
                        seen_end_.clear();
                    }
                } else {
                    ++spent_;
                    --remaining_;
                    if (remaining_ <= 0) {
                        seen_end_.clear();
                        if (full) {
                            state_ = State::Forcing;
                            force_pos_ = 0;
                        } else {
                            state_ = State::WaitingUtf8;
                        }
                    }
                }
                break;
            }
            case State::Forcing:
                note(seen_end_, end_, token);
                if (matched(seen_end_, end_)) {
                    state_ = State::Done;
                    break;
                }
                ++force_pos_;
                if (force_pos_ >= int(forced_.size())) state_ = State::Done;
                break;
            case State::Done:
                // a later start tag re-arms a fresh budget, as the vendored sampler does in DONE
                note(seen_start_, start_, token);
                if (matched(seen_start_, start_)) {
                    state_ = State::Counting;
                    remaining_ = budget_;
                    seen_end_.clear();
                    if (remaining_ <= 0) {
                        state_ = State::Forcing;
                        force_pos_ = 0;
                    }
                }
                break;
        }
    }

private:
    static void note(std::vector<int>& seen, const std::vector<int>& seq, int token) {
        if (seq.empty()) return;
        seen.push_back(token);
        if (seen.size() > seq.size()) seen.erase(seen.begin());
    }
    static bool matched(const std::vector<int>& seen, const std::vector<int>& seq) {
        return !seq.empty() && seen.size() == seq.size() && seen == seq;
    }

    int budget_ = -1;
    std::vector<int> start_, end_, forced_;
    bool unlimited_ = false;
    State state_ = State::Done;
    int remaining_ = 0;
    int force_pos_ = 0;
    int spent_ = 0;
    std::vector<int> seen_start_, seen_end_;
};

// Builds the budget the way the vendored sampler does: the forced sequence is the optional message tokens followed
// by the closing think-tag tokens (`tokenize` is the route's tokenizer, e.g. npu::Tokenizer::encode). Both NPU
// routes call this so the sequence is assembled one way.
template <class Tokenize>
inline ReasoningBudget make_reasoning_budget(int budget, const std::string& open_tag, const std::string& close_tag,
                                             const std::string& message, Tokenize&& tokenize, bool prompt_opens,
                                             bool prompt_closed) {
    std::vector<int> open_tokens = tokenize(open_tag);
    std::vector<int> close_tokens = tokenize(close_tag);
    std::vector<int> forced;
    if (!message.empty()) {
        std::vector<int> msg = tokenize(message);
        forced.insert(forced.end(), msg.begin(), msg.end());
    }
    forced.insert(forced.end(), close_tokens.begin(), close_tokens.end());
    return ReasoningBudget(budget, std::move(open_tokens), std::move(close_tokens), std::move(forced), prompt_opens,
                           prompt_closed);
}

}  // namespace onebit
