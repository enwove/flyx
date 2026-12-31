// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GGUF's tokenizer models read here: gpt2 (byte-level BPE, its tokens in GPT-2's byte alphabet) and gemma4
// (SentencePiece's BPE: tokens as text with spaces written U+2581, the bytes as tokens <0x00>..<0xFF>; llama.cpp's
// converter for Gemma 4 writes it, with add_bos_token.  A raw prompt takes transformers' tokens all the same, which
// begin with no <bos> (the chat template writes it): the model's .flyx and GGUF files give it the same tokens).
// A gpt2 file's add_bos_token is its tokenizer's post-processor (Muse Glimmer's TemplateProcessing puts
// <|begin_of_text|> before every text, Cascade-3's <s>): a raw prompt begins with the bos token, the .flyx file's
// prefix_ids.
// A gpt2 vocabulary split as tekken-num3 (Mistral's Tekken) has no transformers tokenizer to match: its raw prompt
// begins with <s>, as mistral_common's and llama.cpp's do (add_bos_token, on unless the file turns it off); a chat
// template writes its own <s>, so a chat prompt has one.
#include "core/modelfile/gguf_tokenizer.h"

#include <algorithm>
#include <array>
#include <cstring>

#include "core/flat_table.h"
#include "core/prefetch.h"
#include "core/text_hash.h"

namespace flyx::modelfile {
namespace {

using json = nlohmann::json;

// A text's hash, which a joined text's follows from: of a merge only its two parts are read.
struct JoinHash {
  uint64_t sum = 0, power = 1;
  JoinHash() = default;
  explicit JoinHash(std::string_view text) {
    constexpr uint64_t kBase = 0x9e3779b97f4a7c15ULL;
    for (const char c : text) {
      sum = sum * kBase + uint8_t(c) + 1;
      power *= kBase;
    }
  }
  friend JoinHash operator+(JoinHash a, const JoinHash& b) {
    a.sum = a.sum * b.power + b.sum;
    a.power *= b.power;
    return a;
  }
  uint32_t key() const { return fold_hash(mix_bits(sum)); }
};

// GPT-2's printable alphabet: the byte that each code point below 324 stands for, -1 for none.
constexpr std::array<int16_t, 324> make_gpt2_bytes() {
  std::array<int16_t, 324> table{};
  for (auto& v : table) v = -1;
  int extra = 256;
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    table[size_t(printable ? b : extra++)] = int16_t(b);
  }
  return table;
}
constexpr std::array<int16_t, 324> kGpt2Bytes = make_gpt2_bytes();

// The bytes of a token written in it, a code point (1 or 2 bytes of UTF-8) each, at `to`; past them.
uint8_t* decode_gpt2(std::string_view token, uint8_t* to) {
  const auto* p = reinterpret_cast<const uint8_t*>(token.data());
  for (size_t i = 0; i < token.size();) {
    int code = p[i++];
    if (code >= 0xC2 && code <= 0xC5 && i < token.size() && (p[i] & 0xC0) == 0x80)
      code = (code & 0x1F) << 6 | (p[i++] & 0x3F);
    else if (code >= 0x80)
      code = -1;
    if (code < 0 || code >= int(kGpt2Bytes.size()) || kGpt2Bytes[size_t(code)] < 0)
      invalid("GGUF token is outside the GPT-2 byte alphabet");
    *to++ = uint8_t(kGpt2Bytes[size_t(code)]);
  }
  return to;
}

// The bytes of a SentencePiece token, its spaces written U+2581, at `to`; past them.
uint8_t* decode_metaspace(std::string_view token, uint8_t* to) {
  constexpr std::string_view kSpace = "\xE2\x96\x81";
  if (token.find(' ') != std::string_view::npos) invalid("GGUF gemma4 token with a space in it");
  while (!token.empty()) {
    const size_t text = std::min(token.find(kSpace), token.size());
    to = std::copy_n(token.data(), text, to);
    token.remove_prefix(text);
    if (token.empty()) break;
    *to++ = ' ';
    token.remove_prefix(kSpace.size());
  }
  return to;
}

// The byte a SentencePiece byte token names ("<0x0A>": 10): "<0x", two hexadecimal digits, ">"; -1 for any other text.
int byte_token_value(std::string_view s) {
  auto digit = [](char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
  };
  if (s.size() != 6 || s.substr(0, 3) != "<0x" || s[5] != '>') return -1;
  const int hi = digit(s[3]), lo = digit(s[4]);
  return hi < 0 || lo < 0 ? -1 : hi * 16 + lo;
}

// A gpt2 file's pre-tokenizer.  Two models can share a split, and a converter names it by either:
//   pixtral  Mistral's Tekken (Nemotron-3-Nano's files); llama.cpp reads both names as one.
//   llama4   o200k's letter runs, inkling2 here.  Muse Glimmer has Llama 4's vocabulary, merges and split (both
//            tokenizer.json files: the same expression, no normalizer, ignore_merges), and its GGUFs carry either name.
std::string pre_tokenizer(const json& meta) {
  const std::string pre = meta.value("tokenizer.ggml.pre", "");
  return pre == "pixtral" ? "tekken" : pre == "llama4" ? "inkling2" : pre;
}

class TokenizerWriter {
 public:
  TokenizerWriter(const json& meta, const GgufVocabulary& vocabulary, ModelFile::Contents* out)
      : meta_(meta), raw_(vocabulary), out_(out) {}

  void write() {
    options();
    index();
    vocabulary();
    merges();
    header();
    generation();
    if (meta_.contains("tokenizer.chat_template") && meta_.at("tokenizer.chat_template").is_string())
      add_text("chat_template.jinja", meta_.at("tokenizer.chat_template").get<std::string>());
  }

 private:
  struct IdSlot {
    uint32_t text_hash = 0;
    int32_t id = -1;
    bool empty() const { return id < 0; }
    size_t hash() const { return text_hash; }
  };
  struct PairSlot {
    uint64_t pair = UINT64_MAX;
    bool empty() const { return pair == UINT64_MAX; }
    size_t hash() const { return size_t(mix_bits(pair)); }
  };

  void options() {
    const std::string model = meta_.value("tokenizer.ggml.model", "");
    metaspace_ = model == "gemma4";
    if (model != "gpt2" && !metaspace_) invalid("unsupported GGUF tokenizer model (need gpt2 or gemma4 BPE)");
    pre_ = metaspace_ ? "gemma4" : pre_tokenizer(meta_);
    for (const char* key :
         {"tokenizer.ggml.add_eos_token", "tokenizer.ggml.add_prefix_space", "tokenizer.ggml.clean_spaces"})
      if (meta_.value(key, false)) invalid(std::string("unsupported GGUF tokenizer option ") + key);
    if (!raw_.seen_tokens || !raw_.seen_types || !raw_.seen_merges)
      invalid("GGUF tokenizer without tokens, token types or merges");
    if (!raw_.has_tokens || raw_.tokens.empty() || !raw_.has_types || raw_.types.size() != raw_.tokens.size())
      invalid("invalid GGUF tokenizer vocabulary/types");
    if (!raw_.has_merges) invalid("invalid GGUF BPE merges");
  }

  // The tokens by their text as the file has it: what its merges are written in.
  void index() {
    ids_.reserve(raw_.tokens.size());
    look_ahead(
        raw_.tokens.size(),
        [&](size_t i) {
          const uint32_t hash = JoinHash(raw_.tokens[i]).key();
          ids_.prefetch(hash);
          return hash;
        },
        [&](size_t i, uint32_t hash) {
          const IdSlot& kept = ids_.insert({hash, int32_t(i)}, [&](const IdSlot& s) {
            return s.text_hash == hash && raw_.tokens[size_t(s.id)] == raw_.tokens[i];
          });
          if (kept.id != int32_t(i)) invalid("duplicate GGUF tokenizer token");
        });
  }
  // The token that reads `left` and `right` together, whose hash is given; -1: none.
  int32_t find(uint32_t hash, std::string_view left, std::string_view right = {}) const {
    const IdSlot* s = ids_.find(hash, [&](const IdSlot& o) {
      const std::string_view token = raw_.tokens[size_t(o.id)];
      return o.text_hash == hash && token.size() == left.size() + right.size() && token.starts_with(left) &&
             token.ends_with(right);
    });
    return s ? s->id : -1;
  }

  // tokenizer.vocab: n + 1 offsets, then the tokens' bytes.
  void vocabulary() {
    const size_t n = raw_.tokens.size(), offsets = (n + 1) * 4;
    size_t most = 0;  // no token has more bytes than its text in the file
    for (const std::string_view s : raw_.tokens) {
      if (s.size() > size_t(UINT32_MAX) * 3 || most > size_t(UINT32_MAX) * 3 - s.size())
        invalid("GGUF tokenizer byte table is too large");
      most += s.size();
    }
    std::vector<uint8_t>& blob = out_->owned["tokenizer.vocab"];
    blob.assign(offsets + most, 0);
    uint8_t* const bytes = blob.data() + offsets;
    uint8_t* end = bytes;
    for (size_t i = 0; i < n; ++i) {
      end = token(int(i), end);
      if (size_t(end - bytes) > UINT32_MAX) invalid("GGUF tokenizer byte table is too large");
      put(&blob, i + 1, uint32_t(end - bytes));
    }
    blob.resize(size_t(end - blob.data()));
    publish("tokenizer.vocab");
  }

  // Token i's bytes at `to`; past them.
  uint8_t* token(int i, uint8_t* to) {
    const std::string_view s = raw_.tokens[size_t(i)];
    // GGUF token types: 1 normal, 3 control (special), 4 user defined (added, not special), 6 byte.  Gemma 4's <eos>,
    // which some of its GGUF files name a normal token (unsloth's, converted from a tokenizer_config.json that names
    // <turn|> the eos token; a file converted from Google's own names <eos> a control token already, and this changes
    // nothing there): the special added token its tokenizer.json has, so a raw prompt's <eos> is that token, as in
    // transformers and the model's .flyx file.
    const int type = metaspace_ && s == "<eos>" ? 3 : raw_.types[size_t(i)];
    if (type != 1 && type != 6) {
      added_.push_back({{"id", i}, {"content", std::string(s)}, {"special", type != 4}});
      return std::copy(s.begin(), s.end(), to);
    }
    if (!metaspace_) return decode_gpt2(s, to);
    if (type != 6) return decode_metaspace(s, to);
    const int byte = byte_token_value(s);
    if (byte < 0) invalid("GGUF gemma4 byte token is not <0xNN>");
    if (std::exchange(byte_ids_[size_t(byte)], i) >= 0) invalid("GGUF gemma4 byte token twice");
    *to = uint8_t(byte);
    return to + 1;
  }

  // tokenizer.merges: each "left right" of the file as left, right and the token they make.
  void merges() {
    struct Names {
      std::string_view left, right;
      uint32_t left_hash, right_hash, both_hash;
    };
    const size_t n = raw_.merges.size();
    std::vector<uint8_t>& blob = out_->owned["tokenizer.merges"];
    blob.resize(n * 12);
    FlatTable<PairSlot> pairs;
    pairs.reserve(n);
    look_ahead(
        n,
        [&](size_t r) {
          const std::string_view s = raw_.merges[r];
          const size_t space = s.find(' ');
          if (space == std::string_view::npos || space == 0 || space + 1 == s.size())
            invalid("invalid GGUF BPE merge");
          Names m{s.substr(0, space), s.substr(space + 1), 0, 0, 0};
          const JoinHash left(m.left), right(m.right);
          m.left_hash = left.key();
          m.right_hash = right.key();
          m.both_hash = (left + right).key();
          for (const uint32_t hash : {m.left_hash, m.right_hash, m.both_hash}) ids_.prefetch(hash);
          return m;
        },
        [&](size_t r, const Names& m) {
          const int32_t left = find(m.left_hash, m.left), right = find(m.right_hash, m.right);
          const int32_t merged = find(m.both_hash, m.left, m.right);
          const uint64_t pair = uint64_t(uint32_t(left)) << 32 | uint32_t(right);
          if (left >= 0 && right >= 0) pairs.insert({pair}, [&](const PairSlot& p) { return p.pair == pair; });
          if (merged < 0 || pairs.size() != r + 1) invalid("GGUF BPE merge has missing tokens or duplicates");
          put(&blob, 3 * r, uint32_t(left));
          put(&blob, 3 * r + 1, uint32_t(right));
          put(&blob, 3 * r + 2, uint32_t(merged));
        });
    publish("tokenizer.merges");
  }

  void header() {
    // Where the file does not say: these splits have no normalizer, and but for gpt-4o a piece that is a token whole
    // is that token.  gemma4's normalizer is none: its pre-tokenizer writes the spaces U+2581 (core/tokenizer).
    const bool whole = pre_ == "inkling2" || pre_ == "qwen4" || pre_ == "tekken" || pre_ == "tekken-num3";
    const bool nfc = !metaspace_ && meta_.value("tokenizer.ggml.normalizer.nfc", !(whole || pre_ == "gpt-4o"));
    json& h = out_->header["tokenizer"];
    h = {{"pretokenizer", pre_},
         {"normalizer", nfc ? "nfc" : "none"},
         {"ignore_merges", meta_.value("tokenizer.ggml.ignore_merges", whole)},
         {"n_tokens", raw_.tokens.size()},
         {"n_merges", raw_.merges.size()}};
    if (metaspace_) {
      const auto missing = std::find(byte_ids_.begin(), byte_ids_.end(), -1);
      if (missing != byte_ids_.end())
        invalid("GGUF gemma4 tokenizer without the token of byte " + std::to_string(missing - byte_ids_.begin()));
      h["byte_ids"] = byte_ids_;
    }
    add_text("tokenizer.added", added_.dump());
  }

  // Where generation ends: the ids the file names, and ChatML's turn end and GPT-2's text end when the vocabulary has
  // them (files often name only one; llama.cpp's loader adds the well-known ones by their text too).
  void generation() {
    // Gemma 4's turn end and the tool response a call stops at (its generation_config's eos ids with <eos>)
    for (std::string_view s : {"<|im_end|>", "<|endoftext|>", "<turn|>", "<|tool_response>"}) stop_at(s);
    // Gemma 4's <eos>: a file that names <turn|> the eos id (unsloth's) names <eos> a normal token; one that names
    // <eos> the eos id (converted from Google's own tokenizer_config.json) ends a turn at <turn|> by the list above
    // alone
    if (metaspace_) stop_at("<eos>");
    if (pre_ == "tekken") stop_at("</s>");  // beside the turn's end, the text's (Nemotron-H's generation_config)
    const bool bos_prefix = !metaspace_ && meta_.value("tokenizer.ggml.add_bos_token", pre_ == "tekken-num3");
    for (const std::string kind : {"eos", "eot", "eom", "bos"}) {
      const std::string key = "tokenizer.ggml." + kind + "_token_id";
      if (!meta_.contains(key)) continue;
      const int id = int(integer(meta_.at(key), key, 0, int64_t(raw_.tokens.size()) - 1));
      if (kind != "bos") stop_at(id);
      if (kind == "bos" || kind == "eos")
        out_->header["chat"][kind + "_token"] = std::string(raw_.tokens[size_t(id)]);
      if (kind == "bos" && bos_prefix) out_->header["tokenizer"]["prefix_ids"] = json::array({id});
    }
    if (bos_prefix && !meta_.contains("tokenizer.ggml.bos_token_id"))
      invalid("GGUF tokenizer with add_bos_token but no bos_token_id");
    if (stops_.empty()) invalid("GGUF has no end-of-sequence token");
    out_->header["generation"] = {{"eos_ids", stops_}};
  }
  void stop_at(std::string_view token) {
    if (const int32_t id = find(JoinHash(token).key(), token); id >= 0) stop_at(id);
  }
  void stop_at(int id) {
    if (std::find(stops_.begin(), stops_.end(), id) == stops_.end()) stops_.push_back(id);
  }

  static void put(std::vector<uint8_t>* blob, size_t word, uint32_t v) { std::memcpy(blob->data() + 4 * word, &v, 4); }
  void publish(const std::string& name) {
    const std::vector<uint8_t>& blob = out_->owned[name];
    out_->blobs[name] = std::string_view(reinterpret_cast<const char*>(blob.data()), blob.size());
  }
  void add_text(const std::string& name, const std::string& text) {
    out_->owned[name].assign(text.begin(), text.end());
    publish(name);
  }

  const json& meta_;
  const GgufVocabulary& raw_;
  ModelFile::Contents* const out_;
  bool metaspace_ = false;  // the gemma4 model
  std::string pre_;
  FlatTable<IdSlot> ids_;
  json added_ = json::array();
  std::vector<int> byte_ids_ = std::vector<int>(256, -1);  // gemma4's token of each byte, <0x00>..<0xFF>
  std::vector<int> stops_;
};

}  // namespace

int64_t integer(const json& v, const std::string& name, int64_t minimum, int64_t maximum) {
  if (!v.is_number_integer() || (v.is_number_unsigned() && v.get<uint64_t>() > uint64_t(maximum)))
    invalid("GGUF " + name + ": expected an integer in range");
  const int64_t n = v.get<int64_t>();
  if (n < minimum || n > maximum) invalid("GGUF " + name + ": integer out of range");
  return n;
}

void write_gguf_tokenizer(const json& meta, const GgufVocabulary& vocabulary, ModelFile::Contents* out) {
  TokenizerWriter(meta, vocabulary, out).write();
}

}  // namespace flyx::modelfile
