// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A tokenizer's tables from its model file, every value of the file checked.
#include <algorithm>
#include <cstring>
#include <utility>

#include "core/modelfile/modelfile.h"
#include "core/tokenizer/tokenizer.h"
#include "core/tokenizer/utf8.h"

namespace flyx {
namespace {

// The pre-tokenizers this build has, by the names a file gives them (tokenizer_export.py; a GGUF file:
// core/modelfile/gguf_format.cpp).
constexpr std::pair<std::string_view, Pretokenizer> kPretokenizers[] = {
    {"qwen35", Pretokenizer::kQwen35},     {"qwen4", Pretokenizer::kQwen35},
    {"qwen2", Pretokenizer::kQwen2},       {"minicpm5", Pretokenizer::kMiniCPM5},
    {"inkling2", Pretokenizer::kInkling2}, {"gpt-4o", Pretokenizer::kInkling2},
    {"tekken", Pretokenizer::kTekken},     {"tekken-num3", Pretokenizer::kTekkenNum3},
    {"gemma4", Pretokenizer::kGemma4},
};

uint32_t rd32(const char* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}

int64_t integer(const nlohmann::json& v, int64_t otherwise) {
  return v.is_number_integer() ? v.get<int64_t>() : otherwise;
}

std::string text_of(const nlohmann::json& object, const char* key) {
  const auto at = object.find(key);
  return at != object.end() && at->is_string() ? at->get<std::string>() : "";
}

}  // namespace

// Fills the tables in steps, each of which refuses the file with its reason.
class Tokenizer::Loader {
 public:
  Loader(const ModelFile& file, Tables* tables, std::string* err) : file_(file), t_(*tables), err_(err) {}

  bool run() {
    const auto& h = file_.header();
    if (!h.is_object() || !h.contains("tokenizer") || !h["tokenizer"].is_object())
      return refuse("model file has no tokenizer");
    header_ = &h["tokenizer"];
    return pipeline() && vocabulary() && added_tokens() &&
           (t_.symbols_by_text ? symbols_by_text() : symbols_by_byte()) && merges() && prefix();
  }

 private:
  bool refuse(std::string why) {
    *err_ = std::move(why);
    return false;
  }

  bool pipeline() {
    const std::string pre = text_of(*header_, "pretokenizer"), normalizer = text_of(*header_, "normalizer");
    const auto known = std::find_if(std::begin(kPretokenizers), std::end(kPretokenizers),
                                    [&](const auto& p) { return p.first == pre; });
    // A vocabulary that names its byte tokens (byte_ids) is SentencePiece's: the gemma4 pipeline's, whose
    // pre-tokenizer writes each space U+2581 (SentencePiece's normalizer) in NFC's place.
    t_.symbols_by_text = header_->contains("byte_ids");
    t_.nfc = normalizer == "nfc";
    const bool gemma4 = pre == "gemma4";
    // A pre-tokenizer splits text by its own expression: one read as another's would give other ids without a word.
    if (known == std::end(kPretokenizers) || !(t_.nfc || normalizer == "none") || (gemma4 && t_.nfc) ||
        gemma4 != t_.symbols_by_text)
      return refuse("unsupported tokenizer pipeline (pre-tokenizer '" + pre + "', normalizer '" + normalizer + "', " +
                    (t_.symbols_by_text ? "" : "no ") +
                    "byte tokens named; this build splits text as qwen35, qwen4, qwen2, minicpm5, inkling2, gpt-4o, "
                    "tekken or tekken-num3, with nfc or none, or as gemma4 with none and its byte tokens named)");
    t_.pretokenizer = known->second;
    const auto ignore = header_->find("ignore_merges");
    t_.ignore_merges = ignore != header_->end() && ignore->is_boolean() && ignore->get<bool>();
    return true;
  }

  // tokenizer.vocab: n + 1 offsets, then the tokens' bytes.
  bool vocabulary() {
    constexpr int64_t kMaxTokens = 1 << 24;
    const int64_t n = header_->contains("n_tokens") ? integer((*header_)["n_tokens"], 0) : 0;
    const auto blob = file_.blob("tokenizer.vocab");
    if (n <= 0 || n > kMaxTokens || blob.size() / 4 < size_t(n) + 1)
      return refuse("tokenizer.vocab blob is truncated");
    n_ = int32_t(n);
    const size_t offsets = (size_t(n) + 1) * 4, bytes = blob.size() - offsets;
    t_.at.resize(size_t(n) + 1);
    std::memcpy(t_.at.data(), blob.data(), offsets);
    for (int32_t i = 0; i < n_; ++i)  // the offsets are the file's: a token's bytes lie inside the blob
      if (t_.at[size_t(i)] > t_.at[size_t(i) + 1] || t_.at[size_t(i) + 1] > bytes)
        return refuse("tokenizer.vocab blob: token " + std::to_string(i) + " lies outside it");
    t_.text.assign(blob.data() + offsets, blob.data() + offsets + t_.at.back());
    return true;
  }

  bool added_tokens() {
    const auto blob = file_.blob("tokenizer.added");
    const auto list = nlohmann::json::parse(blob.begin(), blob.end(), nullptr, false);
    if (!list.is_array()) return refuse("tokenizer.added blob is not a JSON list");
    is_added_.assign(size_t(n_), 0);
    t_.special.assign(size_t(n_), 0);
    std::vector<AddedTokens::Token> tokens;
    for (const auto& a : list) {
      if (!a.is_object() || !a.contains("id") || !a["id"].is_number_integer() || !a.contains("content") ||
          !a["content"].is_string())
        return refuse("tokenizer.added blob: an added token without an id or its content");
      const int64_t id = a["id"].get<int64_t>();
      if (id < 0 || id >= n_) return refuse("tokenizer.added blob: added token id out of range");
      const bool special = !a.contains("special") || (a["special"].is_boolean() && a["special"].get<bool>());
      tokens.push_back({a["content"].get<std::string>(), int32_t(id), special});
      is_added_[size_t(id)] = 1;
      t_.special[size_t(id)] = special;
    }
    t_.added = AddedTokens(std::move(tokens));
    return true;
  }

  // Byte-level BPE: a token for each byte, and every token by its text where a piece may be one (ignore_merges).
  bool symbols_by_byte() {
    std::vector<int32_t> found;
    t_.byte_id.fill(-1);
    for (int32_t i = 0; i < n_; ++i) {
      if (is_added_[size_t(i)]) continue;
      const std::string_view text = t_.bytes(i);
      if (t_.ignore_merges && !text.empty()) found.push_back(i);
      if (text.size() == 1) t_.byte_id[uint8_t(text[0])] = i;
    }
    for (int b = 0; b < 256; ++b)
      if (t_.byte_id[size_t(b)] < 0) return refuse("tokenizer has no token for byte " + std::to_string(b));
    find_by_text(found);
    return true;
  }

  // SentencePiece's BPE: the byte tokens <0x00>..<0xFF> by the header, the characters by their text, spaces U+2581.
  bool symbols_by_text() {
    const auto& ids = (*header_)["byte_ids"];
    if (!ids.is_array() || ids.size() != 256) return refuse("tokenizer.byte_ids: not the 256 byte tokens");
    std::vector<uint8_t> is_byte(size_t(n_), 0);
    for (size_t b = 0; b < 256; ++b) {
      const int64_t id = integer(ids[b], -1);
      if (id < 0 || id >= n_ || is_added_[size_t(id)] || t_.bytes(int32_t(id)) != std::string(1, char(b)))
        return refuse("tokenizer.byte_ids: " + ids[b].dump() + " is not the token of byte " + std::to_string(b));
      t_.byte_id[b] = int32_t(id);
      is_byte[size_t(id)] = 1;
    }
    std::vector<int32_t> found;
    for (int32_t i = 0; i < n_; ++i) {
      if (is_added_[size_t(i)] || is_byte[size_t(i)]) continue;
      const std::string_view text = t_.bytes(i);
      if (text.empty()) continue;
      // The cut at newlines (Pretokenizer::kGemma4) merges as the whole text would only while no token joins a
      // newline to other text: a merge could make one across the cut.
      if (text.find('\n') != std::string_view::npos && text.find_first_not_of('\n') != std::string_view::npos)
        return refuse("tokenizer.vocab: token " + std::to_string(i) +
                      " mixes a newline with other text (the gemma4 pipeline cuts a text at its newlines)");
      if (decode_utf8_char(reinterpret_cast<const uint8_t*>(text.data()), text.size()) == text.size())
        found.push_back(i);
    }
    find_by_text(found);
    for (size_t b = 0; b < t_.ascii_id.size(); ++b) {
      const char c = char(b);
      const int32_t id = t_.find({&c, 1});
      t_.ascii_id[b] = id >= 0 ? id : t_.byte_id[b];
    }
    t_.metaspace_id = t_.find("\xE2\x96\x81");
    return true;
  }

  // Of two tokens of one text, the lower id.
  void find_by_text(const std::vector<int32_t>& ids) {
    t_.by_text.build(
        ids.size(), [&](size_t i) { return TextSlot{hash_text(t_.key(ids[i])), ids[i]}; },
        [&](const TextSlot& a, const TextSlot& b) {
          return a.text_hash == b.text_hash && t_.key(a.id) == t_.key(b.id);
        });
  }

  // tokenizer.merges: left, right and the token they make, by rank.  Of two merges of one pair, the lower rank.
  bool merges() {
    constexpr size_t kRecord = 12;
    const auto blob = file_.blob("tokenizer.merges");
    if (blob.size() % kRecord != 0) return refuse("tokenizer.merges blob is truncated");
    const size_t n = blob.size() / kRecord;
    const uint32_t tokens = uint32_t(n_);
    size_t wrong = n;
    t_.merges.build(
        n,
        [&](size_t r) {
          const char* const p = blob.data() + r * kRecord;
          const uint32_t left = rd32(p), right = rd32(p + 4), merged = rd32(p + 8);
          if (left >= tokens || right >= tokens || merged >= tokens) {
            wrong = std::min(wrong, r);
            return Merge{};
          }
          return Merge{pair_of(int32_t(left), int32_t(right)), int32_t(r), int32_t(merged)};
        },
        [](const Merge& a, const Merge& b) { return a.pair == b.pair; });
    if (wrong < n)
      return refuse("tokenizer.merges blob: merge " + std::to_string(wrong) +
                    " names a token the vocabulary does not have");
    return true;
  }

  // Each a special token: render_request writes a raw prompt's prefix as its tokens' text where special tokens are
  // read, which must give these tokens back.
  bool prefix() {
    const auto ids = header_->find("prefix_ids");
    if (ids == header_->end()) return true;
    if (!ids->is_array()) return refuse("tokenizer.prefix_ids is not a list");
    for (const auto& id : *ids) {
      const int64_t v = integer(id, -1);
      if (v < 0 || v >= n_ || !t_.special[size_t(v)])
        return refuse("tokenizer.prefix_ids: " + id.dump() + " is not a special token of the vocabulary");
      t_.prefix.push_back(int32_t(v));
    }
    return true;
  }

  const ModelFile& file_;
  Tables& t_;
  std::string* const err_;
  const nlohmann::json* header_ = nullptr;
  int32_t n_ = 0;
  std::vector<uint8_t> is_added_;  // by token
};

bool Tokenizer::load(const ModelFile& file, std::string* err) {
  Tables loaded;
  const bool ok = Loader(file, &loaded, err).run();
  t_ = ok ? std::move(loaded) : Tables{};
  pieces_.clear();
  return ok;
}

}  // namespace flyx
