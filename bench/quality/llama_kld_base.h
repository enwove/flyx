// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// llama.cpp's KL base file, read so that kld can hold flyx's next-token distributions to llama.cpp's at the same
// positions of the same tokens: what `llama-perplexity -m MODEL -f TEXT -c N --kl-divergence-base FILE` writes
// (llama.cpp's tools/perplexity).  This reader is written from the file's layout as llama.cpp writes it at commit
// 075e6c75 (the GGUF reader's way: the format read for interoperability, no code of theirs); the file carries no
// version, so a file whose size its header does not give exactly is refused rather than misread.
//
// The file, little-endian:
//   "_logits_"                            8 bytes
//   int32 n_ctx, n_vocab, n_chunk
//   int32 tokens[n_chunk * n_ctx]         the text's tokens, chunk after chunk, each as the text has it
//   then chunk after chunk, a record for each position p = n_ctx / 2 .. n_ctx - 2 (the distribution of the token at
//   p + 1), each 2 ceil(n_vocab / 2) + 4 uint16 values:
//     float32 scale, float32 floor (the first four), then n_vocab codes c_i (and an unused value where n_vocab is
//     odd): log p_i = floor + scale c_i.  The largest logit's entry has code 65535; an entry 16 or more below it has
//     code 0, so the file says only that its log-probability is at most floor's.
//
// llama-perplexity reads every chunk from position 0 on its own (a fresh cache), the bos token in place of the
// chunk's first token where its vocabulary adds one, and tokenizes the text with special tokens read as text: the bos
// is then the file's first token, and no other special token is in the file.
#pragma once

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace flyx::bench {

// One position's distribution as the file holds it.
struct LlamaKldRecord {
  float scale = 0, floor = 0;
  std::vector<uint16_t> codes;  // n_vocab
  double log_prob(size_t i) const { return double(floor) + double(scale) * double(codes[i]); }
};

// llama.cpp's --kl-divergence cut: its own sum takes the entries above log-probability -16 alone (the file resolves
// entries down to the floor, 16 below the largest logit less the normalizer, which is -16 or lower); compare_position
// takes the same ones, so that its numbers and llama.cpp's mean the same thing.
inline constexpr double kLlamaKldCut = -16.0;

// One position compared: llama.cpp's record (the reference) against flyx's log-probabilities over the same vocabulary.
struct LlamaKldPosition {
  double kl = 0;          // D(llama.cpp || flyx) = sum p_i (log p_i - log q_i) over the entries with log p_i > -16
                          // (not clamped at 0: the 16-bit codes make it slightly negative where the two agree)
  bool same_top = false;  // both put the same token first (each side's lowest id among its equal largest)
  double nll = 0;         // -log q of the next token: flyx's
  double nll_base = 0;    // -log p of the next token: llama.cpp's
};
LlamaKldPosition compare_position(const LlamaKldRecord& base, const float* log_probs, int32_t next);

class LlamaKldBase {
 public:
  // Reads the header and the tokens and checks the file's size against them; *err says why a file is refused.
  bool open(const std::string& path, std::string* err);

  const std::string& path() const { return path_; }
  int32_t n_ctx() const { return n_ctx_; }
  int32_t n_vocab() const { return n_vocab_; }
  int32_t n_chunk() const { return n_chunk_; }
  // A chunk's records are those of positions first() .. first() + positions() - 1.
  int32_t first() const { return n_ctx_ / 2; }
  int32_t positions() const { return n_ctx_ - 1 - n_ctx_ / 2; }
  // The file's first token, where llama-perplexity's vocabulary added a bos.
  int32_t first_token() const { return tokens_.front(); }
  // Chunk c's n_ctx tokens as the model read them: the file's, the first replaced by bos where bos >= 0.
  std::vector<int32_t> chunk_tokens(int32_t chunk, int32_t bos) const;
  // The next record in the file's order (chunk after chunk, position after position), of a file open() took; false at
  // the end or on a record that is no distribution.
  bool next(LlamaKldRecord* r, std::string* err);

 private:
  std::string path_;
  std::ifstream in_;
  int32_t n_ctx_ = 0, n_vocab_ = 0, n_chunk_ = 0;
  std::vector<int32_t> tokens_;
  std::vector<uint16_t> raw_;
  int64_t records_read_ = 0;
};

}  // namespace flyx::bench
