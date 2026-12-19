// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// BPE tokenizers: byte-level (Qwen3.5, Qwen3 with the Qwen2 split, MiniCPM5, Inkling-2, gpt-oss, Mistral's Tekken)
// and SentencePiece's (Gemma 4).
//
// Pipeline (must match HuggingFace `tokenizers` for these models):
//   added tokens split out first (leftmost-longest)  ->  optional NFC on the rest  ->
//   regex pre-tokenizer (hand-written, see pretokenize())  ->  BPE per piece;
// a raw prompt then gets the post-processor's tokens before it (prefix()).
// Gemma 4's (pre-tokenizer "gemma4", normalizer none): its pre-tokenizer writes each space U+2581 (SentencePiece's
// normalizer, in NFC's place) and cuts the text where newlines begin and end (Pretokenizer::kGemma4); its vocabulary
// names its byte tokens <0x00>..<0xFF> (the header's byte_ids), so a piece's symbols are its characters by their
// text, one <0xNN> byte token for each byte of a character the vocabulary lacks (and of a byte no character holds),
// then the merges by rank.
// The tables come from the model file (python/convert/tokenizer_export.py).
//
// A chat prompt mixes the template's own text with the client's strings.
// Special tokens (<|im_start|>, <|im_end|>, ...) count only where the
// template wrote them; in a client's string the same characters are plain
// text, so a message cannot open or close turns.  Added tokens that are not
// special (<think>, <tool_call>) are read everywhere, as HuggingFace does.
#pragma once

#include <array>
#include <cstdint>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"

namespace flyx {

class ModelFile;
using interfaces::TextSpan;

// A tokenizer's pre-tokenizer split, as python/convert/flyx_convert/tokenizer_export.py names it:
//   kQwen35    letters with their combining marks, one number at a time
//   kQwen2     Qwen2's and Qwen3's: letters without marks, one number at a time
//   kMiniCPM5  numbers cut into groups of up to three from the left first, then Qwen2's split on each piece, a run
//              of numbers as one
//   kInkling2  GPT-4o / o200k case-aware letter runs with optional contractions, numbers in groups of 1..3,
//              punctuation with trailing newlines or slashes
//   kTekken    Mistral's Tekken (Nemotron-H's): kInkling2's split without the contractions, one number at a time
//   kTekkenNum3  Mistral's later Tekken (tekken-num3): kTekken's with a run of numbers cut into threes from its right
//              end (1234567: 1, 234, 567)
//   kGemma4    each space written U+2581 first (encode() does it; pretokenize() takes a text written so), then runs
//              of newlines cut from the rest, nothing else split: Gemma 4's tokenizer splits nothing, but no token
//              of its vocabulary mixes a newline with other text (load refuses a vocabulary with one), so no merge
//              joins a piece to the next and the pieces merge as the whole text would
enum class Pretokenizer { kQwen35, kQwen2, kMiniCPM5, kInkling2, kTekken, kTekkenNum3, kGemma4 };

class Tokenizer {
 public:
  bool load(const ModelFile& file, std::string* err);

  // literal: sorted spans where special tokens are read (the template's text);
  // null: everywhere (a raw prompt the caller wrote).
  std::vector<int32_t> encode(std::string_view text, const std::vector<TextSpan>* literal = nullptr) const;
  // A raw prompt's tokens (text the caller wrote, no chat template): the prefix, then the text's, special tokens
  // read everywhere: what transformers' tokenizer gives with its special tokens.
  std::vector<int32_t> encode_prompt(std::string_view text) const;
  // The tokens the model's tokenizer puts before a text (its post-processor's: MiniCPM5's <s>; Qwen's: none), each a
  // special token.  A chat template writes its own.
  const std::vector<int32_t>& prefix() const { return prefix_; }
  std::string decode(const std::vector<int32_t>& ids) const;
  std::string_view token_bytes(int32_t id) const noexcept;
  int32_t n_tokens() const { return n_tokens_; }
  // Id of an added token by content, or -1.
  int32_t added_id(const std::string& content) const;
  // An added token marked special (<|im_start|>, <|im_end|>, ...; not <think>).
  bool special(int32_t id) const { return id >= 0 && size_t(id) < special_.size() && special_[size_t(id)] != 0; }

  // Exposed for tests: split (normalized) text into pre-tokenizer pieces.
  static std::vector<std::string> pretokenize(std::string_view text, Pretokenizer kind = Pretokenizer::kQwen35);
  static std::string nfc(std::string_view text);

 private:
  struct BytesEntry {
    uint32_t hash = 0;
    int32_t id = -1;  // -1 = empty slot; indexes directly into tokens_[id]
  };
  struct MergeEntry {
    uint64_t key = UINT64_MAX;  // (left << 32) | right; valid token ids < 2^24, so UINT64_MAX is never a valid key
    int32_t rank = 0;
    int32_t merged = 0;
  };
  struct PieceCacheSlot {
    uint32_t hash = 0;
    uint32_t key_off = 0;  // key_len <= 4: key bytes packed little-endian inline; else offset in piece_cache_keys_
    uint32_t val_off = 0;  // val_len == 1: single token id stored inline; else offset in piece_cache_vals_
    uint16_t key_len = 0;  // 0 = empty slot
    uint16_t val_len = 0;
  };
  struct MergePair {
    int32_t rank, at, left, right, merged;
    bool operator>(const MergePair& o) const noexcept { return rank != o.rank ? rank > o.rank : at > o.at; }
  };
  struct MergeScratch {
    std::vector<int32_t> next;
    std::vector<int32_t> prev;
    std::vector<MergePair> heap;
  };
  std::string_view token_lookup_key(int32_t id) const noexcept;
  int32_t find_by_bytes(std::string_view key) const noexcept;
  const MergeEntry* find_merge(int32_t left, int32_t right) const noexcept;
  const PieceCacheSlot* find_cached_piece(std::string_view key, uint32_t hash) const noexcept;
  void insert_cached_piece(std::string_view key, uint32_t hash, const int32_t* vals, size_t nvals) const;
  void encode_pieces(const std::vector<std::string_view>& pieces, std::vector<int32_t>* out) const;
  void encode_uncached(std::string_view piece, std::vector<int32_t>* sym, MergeScratch& merge_scratch) const;
  void character_symbols(std::string_view piece, std::vector<int32_t>* sym) const;
  void merge(std::vector<int32_t>* sym, MergeScratch& scratch) const;

  // Contiguous token byte arena (two allocations total instead of N std::string objects).
  std::vector<char> token_data_;
  std::vector<uint32_t> token_off_;  // size n_tokens_ + 1 when loaded
  int32_t n_tokens_ = 0;
  // Open-addressing power-of-2 table indexing into token_data_/token_off_ (populated only when queried: single-codepoint
  // tokens for symbols_by_text_ / Gemma 4, or non-added vocab when ignore_merges_ is true; empty otherwise).
  std::vector<BytesEntry> by_bytes_;
  size_t by_bytes_mask_ = 0;
  // Open-addressing power-of-2 hash table: (left, right) -> (rank, merged).
  std::vector<MergeEntry> merges_;
  size_t merges_mask_ = 0;
  int32_t byte_id_[256] = {};
  // Direct LUT for symbols_by_text_ (Gemma 4): ASCII character token (or byte_id_ fallback) and U+2581 metaspace.
  int32_t ascii_char_id_[128] = {};
  int32_t metaspace_id_ = -1;
  struct Added {
    std::string content;
    int32_t id;
    bool special;
  };
  std::vector<Added> added_;  // longest first
  // CSR buckets of indices into added_ grouped by content[0], preserving longest-first order within each bucket.
  std::array<uint32_t, 257> added_bucket_off_{};
  std::array<uint8_t, 256> added_has_first_{};
  std::vector<uint32_t> added_by_first_;
  int added_single_first_ = -1;  // >= 0 when every non-empty added token starts with this single byte (memchr fast path)
  // Per first byte: the second bytes of the added tokens that start with it (a 256-bit set), and whether one is that
  // byte alone.  encode() passes over a position neither allows without comparing its bucket (a harmony vocabulary's
  // ~1K "<|reserved_...|>" tokens at every '<' of a markup text).
  std::array<std::array<uint64_t, 4>, 256> added_second_{};
  std::array<uint8_t, 256> added_one_byte_{};
  std::vector<uint8_t> special_;
  std::vector<int32_t> prefix_;
  bool ignore_merges_ = false;
  Pretokenizer pretokenizer_ = Pretokenizer::kQwen35;
  bool normalize_nfc_ = true;
  // A piece's first symbols: where the vocabulary names its byte tokens (byte_ids: SentencePiece's BPE, the gemma4
  // pipeline's), its characters' tokens by their text (by_bytes_ then maps a token's text, its spaces as U+2581, to
  // its id); else its bytes' tokens (byte-level BPE).
  bool symbols_by_text_ = false;
  mutable std::shared_mutex cache_mu_;  // encode() may run concurrently across HTTP threads
  // Pieces met before: words come back, so most are.  Long pieces (a run of letters without a space) are rare and
  // would take the room of thousands of words: they are merged each time.
  // Flat open-addressed table backed by contiguous key/value arenas (3 allocations total instead of ~3*N heap nodes).
  static constexpr size_t kCachedPieces = 200000, kCachedPieceBytes = 256;
  mutable std::vector<PieceCacheSlot> piece_cache_slots_;
  mutable size_t piece_cache_mask_ = 0;
  mutable size_t piece_cache_count_ = 0;
  mutable std::vector<char> piece_cache_keys_;
  mutable std::vector<int32_t> piece_cache_vals_;
};

// Turns a token stream into text without splitting UTF-8 characters.
class StreamDecoder {
 public:
  explicit StreamDecoder(const Tokenizer* tok) : tok_(tok) {}
  // Returns the text that became complete with these tokens.
  std::string feed(const int32_t* ids, int n);
  std::string flush();

 private:
  const Tokenizer* tok_;
  std::string pending_;
};

// Token positions at the given byte offsets of the decoded text of `ids`
// (offsets that fall inside a token map to the token's start).
std::vector<int32_t> token_positions(const Tokenizer& tok, const std::vector<int32_t>& ids,
                                     const std::vector<size_t>& offsets);

}  // namespace flyx
