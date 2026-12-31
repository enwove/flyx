// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// BPE tokenizers: byte-level (Qwen3.5, Qwen3 with the Qwen2 split, MiniCPM5, Inkling-2, gpt-oss, Mistral's Tekken)
// and SentencePiece's (Gemma 4).
//
// Pipeline (must match HuggingFace `tokenizers` for these models):
//   added tokens split out first (leftmost-longest)  ->  optional NFC on the rest  ->
//   regex pre-tokenizer (hand-written: pretokenize.h)  ->  BPE per piece;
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
#include <string>
#include <string_view>
#include <vector>

#include "core/tokenizer/added_tokens.h"
#include "core/tokenizer/flat_table.h"
#include "core/tokenizer/piece_cache.h"
#include "core/tokenizer/pretokenize.h"
#include "core/tokenizer/text_hash.h"

namespace flyx {

class ModelFile;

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
  const std::vector<int32_t>& prefix() const { return t_.prefix; }
  std::string decode(const std::vector<int32_t>& ids) const;
  std::string_view token_bytes(int32_t id) const noexcept { return t_.bytes(id); }
  int32_t n_tokens() const { return t_.size(); }
  // Id of an added token by content, or -1.
  int32_t added_id(const std::string& content) const { return t_.added.id_of(content); }
  // An added token marked special (<|im_start|>, <|im_end|>, ...; not <think>).
  bool special(int32_t id) const { return id >= 0 && id < n_tokens() && t_.special[size_t(id)] != 0; }

 private:
  // A token by its text.
  struct TextSlot {
    uint32_t text_hash = 0;
    int32_t id = -1;
    bool empty() const { return id < 0; }
    size_t hash() const { return text_hash; }
  };
  // The token that two side by side merge into, and the merge's rank: the lowest goes first.
  struct Merge {
    uint64_t pair = UINT64_MAX;  // left << 32 | right
    int32_t rank = 0;
    int32_t merged = 0;
    bool empty() const { return pair == UINT64_MAX; }
    size_t hash() const { return size_t(mix_bits(pair)); }
  };
  static uint64_t pair_of(int32_t left, int32_t right) { return uint64_t(uint32_t(left)) << 32 | uint32_t(right); }

  // What the model file gives (tokenizer_load.cpp), never changed once it is loaded.
  struct Tables {
    Pretokenizer pretokenizer = Pretokenizer::kQwen35;
    bool nfc = true;
    bool ignore_merges = false;  // a piece that is a token is that token
    // A piece's first symbols: where the vocabulary names its byte tokens (byte_ids: SentencePiece's BPE, the gemma4
    // pipeline's), its characters' tokens by their text, a space's written U+2581; else its bytes' tokens (byte-level
    // BPE).
    bool symbols_by_text = false;
    std::vector<char> text;        // every token's bytes, one after the other
    std::vector<uint32_t> at{0};   // token i's: [at[i], at[i + 1]) of them
    std::vector<uint8_t> special;  // by token
    std::vector<int32_t> prefix;
    AddedTokens added;
    std::array<int32_t, 256> byte_id{};
    // Tokens by their text, where a piece asks for one: every token's but the added ones' (ignore_merges), those of
    // one character (symbols_by_text), of which an ASCII one's and U+2581's are at hand; else none.
    FlatTable<TextSlot> by_text;
    std::array<int32_t, 128> ascii_id{};
    int32_t metaspace_id = -1;
    FlatTable<Merge> merges;

    int32_t size() const { return int32_t(at.size()) - 1; }
    std::string_view bytes(int32_t id) const noexcept;
    // The text a token is found by: its bytes, a space's U+2581 where the pieces have it so.
    std::string_view key(int32_t id) const noexcept;
    int32_t find(std::string_view text) const noexcept;  // -1: none
    const Merge* merge(int32_t left, int32_t right) const noexcept;
  };
  class Loader;

  struct Pair {
    int32_t rank, at, left, right, merged;
    bool operator>(const Pair& o) const noexcept { return rank != o.rank ? rank > o.rank : at > o.at; }
  };
  struct MergeScratch {
    std::vector<int32_t> next;
    std::vector<int32_t> prev;
    std::vector<Pair> heap;
  };
  void encode_piece(std::string_view piece, std::vector<int32_t>* sym, MergeScratch& scratch) const;
  void character_symbols(std::string_view piece, std::vector<int32_t>* sym) const;
  void merge_word(std::vector<int32_t>* sym) const;
  void merge_long(std::vector<int32_t>* sym, MergeScratch& scratch) const;

  Tables t_;
  mutable PieceCache pieces_;  // encode() may run in several HTTP threads at once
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
