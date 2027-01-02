// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A text normalized and cut into the pieces BPE merges one by one, as each tokenizer's own expression cuts it.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace flyx {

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
//   kGemma4    each space written U+2581 first, then runs of newlines cut from the rest, nothing else split: Gemma 4's
//              tokenizer splits nothing, but no token of its vocabulary mixes a newline with other text (its load
//              refuses a vocabulary with one), so no merge joins a piece to the next and the pieces merge as the whole
//              text would
enum class Pretokenizer { kQwen35, kQwen2, kMiniCPM5, kInkling2, kTekken, kTekkenNum3, kGemma4 };

// Cuts one text after the other, in buffers it keeps from one to the next.
class TextSplitter {
 public:
  // nfc: a text is normalized (NFC) before it is cut.
  TextSplitter(Pretokenizer kind, bool nfc) : kind_(kind), nfc_(nfc) {}
  // The text's pieces, in the text itself or in the normalized copy kept here: both must outlive their use.
  const std::vector<std::string_view>& split(std::string_view text);

 private:
  // A text's characters: their code points (-1: a byte of no character), classes and places, and the text's end.
  struct Characters {
    std::vector<int32_t> code;
    std::vector<uint8_t> cls;
    std::vector<size_t> at;
  };
  bool decode(std::string_view text);
  void cut_characters(std::string_view text);
  void cut_newlines(std::string_view text);

  const Pretokenizer kind_;
  const bool nfc_;
  Characters chars_;
  std::string normal_;
  std::vector<std::string_view> pieces_;
};

// A text in NFC; one that is no valid UTF-8 as it is.
std::string to_nfc(std::string_view text);
// A text's pieces, not normalized.
std::vector<std::string> pretokenize(std::string_view text, Pretokenizer kind = Pretokenizer::kQwen35);

}  // namespace flyx
