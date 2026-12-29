// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GGUF (little-endian, v2 and v3), the container only: its metadata becomes
// header["gguf"], its byte-level BPE vocabulary the tokenizer tables, its
// tensors keep their names, with shapes turned row-major and types named as
// backend_abi.h names them.  Which tensor is which weight of an architecture,
// and how that architecture's GGUF lays them out, is for models/<arch>;
// nothing here knows a model.
#include "core/modelfile/readers.h"

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

#include "core/ascii.h"
#include "core/os/path.h"
#include "core/prefetch.h"

namespace flyx::modelfile {
namespace {

using json = nlohmann::json;

[[noreturn]] void invalid(const std::string& message) { throw std::runtime_error(message); }

// The header, read front to back with every length checked against the file.
class Cursor {
 public:
  Cursor(const uint8_t* data, size_t size) : data_(data), size_(size) {}
  size_t position() const { return position_; }
  size_t remaining() const { return size_ - position_; }
  const uint8_t* ptr() const { return data_ + position_; }
  void advance(size_t bytes) { position_ += bytes; }
  template <class T>
  T read() {
    if (remaining() < sizeof(T)) invalid("truncated GGUF header at byte " + std::to_string(position_));
    T v;
    std::memcpy(&v, data_ + position_, sizeof(T));
    position_ += sizeof(T);
    return v;
  }
  std::string_view view(size_t limit = std::numeric_limits<size_t>::max()) {
    const uint64_t n = read<uint64_t>();
    if (n > remaining() || n > limit) invalid("invalid GGUF string length at byte " + std::to_string(position_));
    std::string_view result(reinterpret_cast<const char*>(data_ + position_), size_t(n));
    position_ += size_t(n);
    return result;
  }
  std::string string(size_t limit = std::numeric_limits<size_t>::max()) { return std::string(view(limit)); }
  static bool is_int_type(uint32_t type) {
    return type <= 5 || type == 10 || type == 11;
  }
  int64_t read_int(uint32_t type) {
    switch (type) {
      case 0: return int64_t(read<uint8_t>());
      case 1: return int64_t(read<int8_t>());
      case 2: return int64_t(read<uint16_t>());
      case 3: return int64_t(read<int16_t>());
      case 4: return int64_t(read<uint32_t>());
      case 5: return int64_t(read<int32_t>());
      case 10: {
        const uint64_t u = read<uint64_t>();
        if (u > uint64_t(INT64_MAX)) invalid("GGUF token type: expected an integer in range");
        return int64_t(u);
      }
      case 11: return read<int64_t>();
      default: invalid("GGUF token type: expected an integer in range");
    }
  }
  static size_t min_elem_bytes(uint32_t element) {
    static constexpr size_t kMin[13] = {1, 1, 2, 2, 4, 4, 4, 1, 8, 12, 8, 8, 8};
    return element <= 12 ? kMin[element] : 0;
  }
  void skip_array(uint32_t element, uint64_t n, int depth) {
    if (depth >= 8) invalid("GGUF metadata arrays nested too deeply");
    const size_t min_sz = min_elem_bytes(element);
    if (!min_sz || n > remaining() / min_sz) invalid("invalid GGUF array type or length");
    static constexpr size_t kIntSize[13] = {1, 1, 2, 2, 4, 4, 0, 0, 0, 0, 8, 8, 0};
    if (const size_t sz = kIntSize[element]) {
      position_ += size_t(n) * sz;
      return;
    }
    switch (element) {
      case 6:
        for (uint64_t i = 0; i < n; ++i) (void)finite(read<float>());
        return;
      case 7:
        for (uint64_t i = 0; i < n; ++i)
          if (read<uint8_t>() > 1) invalid("invalid GGUF boolean");
        return;
      case 8:
        for (uint64_t i = 0; i < n; ++i) (void)view();
        return;
      case 9:
        for (uint64_t i = 0; i < n; ++i) {
          const uint32_t sub_el = read<uint32_t>();
          const uint64_t sub_n = read<uint64_t>();
          skip_array(sub_el, sub_n, depth + 1);
        }
        return;
      case 12:
        for (uint64_t i = 0; i < n; ++i) (void)finite(read<double>());
        return;
      default: invalid("unsupported GGUF metadata type " + std::to_string(element));
    }
  }
  void skip_value(uint32_t type, int depth = 0) {
    switch (type) {
      case 0: (void)read<uint8_t>(); return;
      case 1: (void)read<int8_t>(); return;
      case 2: (void)read<uint16_t>(); return;
      case 3: (void)read<int16_t>(); return;
      case 4: (void)read<uint32_t>(); return;
      case 5: (void)read<int32_t>(); return;
      case 6: (void)finite(read<float>()); return;
      case 7:
        if (read<uint8_t>() > 1) invalid("invalid GGUF boolean");
        return;
      case 8: (void)view(); return;
      case 9: {
        const uint32_t element = read<uint32_t>();
        const uint64_t n = read<uint64_t>();
        skip_array(element, n, depth);
        return;
      }
      case 10: (void)read<uint64_t>(); return;
      case 11: (void)read<int64_t>(); return;
      case 12: (void)finite(read<double>()); return;
      default: invalid("unsupported GGUF metadata type " + std::to_string(type));
    }
  }
  // A metadata value of GGUF type `type` (0..12; 9 is an array).
  json value(uint32_t type, bool sampling, int depth = 0) {
    switch (type) {
      case 0: return read<uint8_t>();
      case 1: return read<int8_t>();
      case 2: return read<uint16_t>();
      case 3: return read<int16_t>();
      case 4: return read<uint32_t>();
      case 5: return read<int32_t>();
      case 6: return metadata_number(read<float>(), sampling);
      case 7: {
        const uint8_t b = read<uint8_t>();
        if (sampling && b > 1) return nullptr;
        if (b > 1) invalid("invalid GGUF boolean");
        return b != 0;
      }
      case 8: return string();
      case 9: {
        if (depth >= 8) invalid("GGUF metadata arrays nested too deeply");
        const uint32_t element = read<uint32_t>();
        const uint64_t n = read<uint64_t>();
        const size_t min_sz = min_elem_bytes(element);
        if (!min_sz || n > remaining() / min_sz) invalid("invalid GGUF array type or length");
        json result = json::array();
        for (uint64_t i = 0; i < n; ++i) result.push_back(value(element, sampling, depth + 1));
        return result;
      }
      case 10: return read<uint64_t>();
      case 11: return read<int64_t>();
      case 12: return metadata_number(read<double>(), sampling);
      default: invalid("unsupported GGUF metadata type " + std::to_string(type));
    }
  }

 private:
  // A malformed optional default is diagnosed by read_model_sampling. Keep strict validation of model metadata.
  static json metadata_number(double v, bool sampling) {
    if (sampling && !std::isfinite(v)) return nullptr;
    return finite(v);
  }
  static double finite(double v) {
    if (!std::isfinite(v)) invalid("non-finite GGUF metadata number");
    return v;
  }
  const uint8_t* data_;
  size_t size_, position_ = 0;
};

int64_t integer(const json& v, const std::string& name, int64_t minimum, int64_t maximum) {
  if (!v.is_number_integer() || (v.is_number_unsigned() && v.get<uint64_t>() > uint64_t(maximum)))
    invalid("GGUF " + name + ": expected an integer in range");
  const int64_t n = v.get<int64_t>();
  if (n < minimum || n > maximum) invalid("GGUF " + name + ": integer out of range");
  return n;
}

// GGML's tensor type numbers -> ours; -1 for the ones no backend reads.
int dtype_of(uint32_t ggml_type) {
  switch (ggml_type) {
    case 0: return FLYX_DT_F32;
    case 1: return FLYX_DT_F16;
    case 2: return FLYX_DT_GGML_Q4_0;
    case 3: return FLYX_DT_GGML_Q4_1;
    case 6: return FLYX_DT_GGML_Q5_0;
    case 7: return FLYX_DT_GGML_Q5_1;
    case 8: return FLYX_DT_GGML_Q8_0;
    case 10: return FLYX_DT_GGML_Q2_K;
    case 11: return FLYX_DT_GGML_Q3_K;
    case 12: return FLYX_DT_GGML_Q4_K;
    case 13: return FLYX_DT_GGML_Q5_K;
    case 14: return FLYX_DT_GGML_Q6_K;
    case 16: return FLYX_DT_GGML_IQ2_XXS;
    case 17: return FLYX_DT_GGML_IQ2_XS;
    case 18: return FLYX_DT_GGML_IQ3_XXS;
    case 19: return FLYX_DT_GGML_IQ1_S;
    case 20: return FLYX_DT_GGML_IQ4_NL;
    case 21: return FLYX_DT_GGML_IQ3_S;
    case 22: return FLYX_DT_GGML_IQ2_S;
    case 23: return FLYX_DT_GGML_IQ4_XS;
    case 28: return FLYX_DT_F64;
    case 29: return FLYX_DT_GGML_IQ1_M;
    case 30: return FLYX_DT_BF16;
    case 39: return FLYX_DT_GGML_MXFP4;
    case 40: return FLYX_DT_GGML_NVFP4;
    case 42: return FLYX_DT_GGML_Q2_0;
    case 43: return FLYX_DT_F8E4M3;  // F8_E4M3, its NAME.scale (float32 [1]) beside it
    default: return -1;
  }
}

void add_blob(ModelFile::Contents* out, const std::string& name, const std::string& bytes) {
  auto& buffer = out->owned[name];
  buffer.assign(bytes.begin(), bytes.end());
  out->blobs[name] = std::string_view(reinterpret_cast<const char*>(buffer.data()), buffer.size());
}

// Zero-copy views of the large GGUF tokenizer arrays parsed directly out of the mapped file
// without building hundreds of thousands of transient nlohmann::json nodes.
struct RawTokenizer {
  bool seen_tokens = false, seen_types = false, seen_merges = false, seen_scores = false;
  bool has_tokens = false, has_types = false, has_merges = false;
  std::vector<std::string_view> tokens;
  std::vector<int32_t> types;
  std::vector<std::string_view> merges;
};

constexpr std::array<int16_t, 324> make_gpt2_byte_table() {
  std::array<int16_t, 324> table{};
  for (auto& v : table) v = -1;
  int extra = 256;
  for (int b = 0; b < 256; ++b) {
    const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    table[size_t(printable ? b : extra++)] = int16_t(b);
  }
  return table;
}

constexpr std::array<int16_t, 324> kGpt2ByteTable = make_gpt2_byte_table();

// Decodes a vocabulary entry of a byte-level BPE directly into `dst`: GGUF stores it in
// GPT-2's printable alphabet, one Unicode scalar (code points 33..323, 1 or 2 UTF-8 bytes) per byte.
// Writes at most `encoded.size()` bytes and returns the advanced output pointer.
uint8_t* decode_gpt2_token_bytes(std::string_view encoded, uint8_t* dst) {
  const auto* p = reinterpret_cast<const uint8_t*>(encoded.data());
  const size_t n = encoded.size();
  for (size_t i = 0; i < n;) {
    const uint8_t c0 = p[i];
    if (c0 < 0x80) {
      if (c0 < 33 || c0 > 126) invalid("GGUF token is outside the GPT-2 byte alphabet");
      *dst++ = c0;
      ++i;
    } else if (c0 >= 0xC2 && c0 <= 0xC5 && i + 1 < n) {
      const uint8_t c1 = p[i + 1];
      if ((c1 & 0xC0) != 0x80) invalid("GGUF token is outside the GPT-2 byte alphabet");
      const int cp = ((c0 & 0x1F) << 6) | (c1 & 0x3F);
      if (cp >= int(kGpt2ByteTable.size()) || kGpt2ByteTable[size_t(cp)] < 0)
        invalid("GGUF token is outside the GPT-2 byte alphabet");
      *dst++ = static_cast<uint8_t>(kGpt2ByteTable[size_t(cp)]);
      i += 2;
    } else {
      invalid("GGUF token is outside the GPT-2 byte alphabet");
    }
  }
  return dst;
}

void write_u32(uint8_t* dst, uint32_t v) { std::memcpy(dst, &v, 4); }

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

// The tokenizer tables core/tokenizer reads (the layout python/convert
// writes), the stop tokens and the chat template, from GGUF's tokenizer keys.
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
void tokenizer(const json& meta, const RawTokenizer& raw, ModelFile::Contents* out) {
  const std::string model = meta.value("tokenizer.ggml.model", "");
  const bool metaspace = model == "gemma4";
  if (model != "gpt2" && !metaspace) invalid("unsupported GGUF tokenizer model (need gpt2 or gemma4 BPE)");
  const std::string pre = metaspace ? "gemma4" : pre_tokenizer(meta);
  const bool is_tekken_num3 = pre == "tekken-num3";
  for (const char* key :
       {"tokenizer.ggml.add_eos_token", "tokenizer.ggml.add_prefix_space", "tokenizer.ggml.clean_spaces"})
    if (meta.value(key, false)) invalid(std::string("unsupported GGUF tokenizer option ") + key);
  const bool bos_prefix = !metaspace && meta.value("tokenizer.ggml.add_bos_token", is_tekken_num3);
  if (!raw.seen_tokens || !raw.seen_types || !raw.seen_merges)
    invalid("GGUF tokenizer without tokens, token types or merges");
  if (!raw.has_tokens || raw.tokens.empty() || !raw.has_types || raw.types.size() != raw.tokens.size())
    invalid("invalid GGUF tokenizer vocabulary/types");
  if (!raw.has_merges) invalid("invalid GGUF BPE merges");

  const int n = int(raw.tokens.size());
  // Flat open-addressed string_view -> token id table (single allocation, stores hash32 + id).
  size_t id_cap = 16;
  while (id_cap < size_t(n) * 2) id_cap <<= 1;
  struct IdSlot {
    uint32_t hash = 0;
    uint32_t id = UINT32_MAX;
  };
  std::vector<IdSlot> id_table(id_cap);
  const size_t id_mask = id_cap - 1;
  static constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
  static constexpr uint64_t kFnvPrime = 1099511628211ULL;
  auto fnv_step = [](uint64_t h, std::string_view sv) -> uint64_t {
    for (unsigned char c : sv) h = (h ^ c) * kFnvPrime;
    return h;
  };
  auto mix_hash = [](uint64_t h) -> uint64_t { return h ^ (h >> 33); };
  auto insert_id = [&](std::string_view sv, uint32_t id, uint64_t h) -> bool {
    const uint32_t tag = static_cast<uint32_t>(h ^ (h >> 32));
    size_t slot = size_t(h) & id_mask;
    for (;;) {
      IdSlot& e = id_table[slot];
      if (e.id == UINT32_MAX) {
        e = {tag, id};
        return true;
      }
      if (e.hash == tag && raw.tokens[e.id] == sv) return false;
      slot = (slot + 1) & id_mask;
    }
  };
  auto find_id_hashed = [&](std::string_view sv, uint64_t h) -> uint32_t {
    const uint32_t tag = static_cast<uint32_t>(h ^ (h >> 32));
    size_t slot = size_t(h) & id_mask;
    for (;;) {
      const IdSlot& e = id_table[slot];
      if (e.id == UINT32_MAX) return UINT32_MAX;
      if (e.hash == tag && raw.tokens[e.id] == sv) return e.id;
      slot = (slot + 1) & id_mask;
    }
  };
  auto find_id = [&](std::string_view sv) -> uint32_t {
    return find_id_hashed(sv, mix_hash(fnv_step(kFnvOffset, sv)));
  };
  auto find_pair_hashed = [&](std::string_view left, std::string_view right, uint64_t h) -> uint32_t {
    const uint32_t tag = static_cast<uint32_t>(h ^ (h >> 32));
    const size_t total = left.size() + right.size();
    size_t slot = size_t(h) & id_mask;
    for (;;) {
      const IdSlot& e = id_table[slot];
      if (e.id == UINT32_MAX) return UINT32_MAX;
      if (e.hash == tag) {
        const std::string_view tok = raw.tokens[e.id];
        if (tok.size() == total && std::memcmp(tok.data(), left.data(), left.size()) == 0 &&
            std::memcmp(tok.data() + left.size(), right.data(), right.size()) == 0)
          return e.id;
      }
      slot = (slot + 1) & id_mask;
    }
  };
  json added = json::array();
  json byte_ids = json::array();  // gemma4: the token of each byte, <0x00>..<0xFF>
  std::vector<int> byte_token(256, -1);

  auto& vocab_buf = out->owned["tokenizer.vocab"];
  const size_t offsets_bytes = (size_t(n) + 1) * 4;
  // Every decoded token writes <= s.size() bytes (raw added: s.size(), <0xNN> byte: 1 <= 6, metaspace/GPT-2: <= s.size()).
  size_t max_data_bytes = 0;
  for (const std::string_view s : raw.tokens) {
    if (s.size() > size_t(UINT32_MAX) * 3 || max_data_bytes > size_t(UINT32_MAX) * 3 - s.size())
      invalid("GGUF tokenizer byte table is too large");
    max_data_bytes += s.size();
  }
  vocab_buf.clear();
  vocab_buf.resize(offsets_bytes + max_data_bytes);
  uint8_t* const offsets = vocab_buf.data();
  uint8_t* const data_base = offsets + offsets_bytes;
  uint8_t* dst = data_base;
  write_u32(offsets, 0);
  constexpr int kTokPrefetch = 8;
  uint64_t tok_hashes[kTokPrefetch];
  const int tok_pre = std::min(n, kTokPrefetch);
  for (int i = 0; i < tok_pre; ++i) {
    tok_hashes[i] = mix_hash(fnv_step(kFnvOffset, raw.tokens[size_t(i)]));
    prefetch_write(id_table.data() + (size_t(tok_hashes[i]) & id_mask));
  }
  for (int i = 0; i < n; ++i) {
    const uint64_t h = tok_hashes[i & (kTokPrefetch - 1)];
    if (i + kTokPrefetch < n) {
      const uint64_t nh = mix_hash(fnv_step(kFnvOffset, raw.tokens[size_t(i + kTokPrefetch)]));
      tok_hashes[i & (kTokPrefetch - 1)] = nh;
      prefetch_write(id_table.data() + (size_t(nh) & id_mask));
    }
    const std::string_view s = raw.tokens[size_t(i)];
    if (!insert_id(s, uint32_t(i), h)) invalid("duplicate GGUF tokenizer token");
    // GGUF token types: 1 normal, 3 control (special), 4 user defined (added, not special), 6 byte.  Gemma 4's <eos>,
    // which some of its GGUF files name a normal token (unsloth's, converted from a tokenizer_config.json that names
    // <turn|> the eos token; a file converted from Google's own names <eos> a control token already, and this changes
    // nothing there): the special added token its tokenizer.json has, so a raw prompt's <eos> is that token, as in
    // transformers and the model's .flyx file.
    const int type = metaspace && s == "<eos>" ? 3 : raw.types[size_t(i)];
    const bool is_added = type != 1 && type != 6;
    if (is_added) {
      if (!s.empty()) {
        std::memcpy(dst, s.data(), s.size());
        dst += s.size();
      }
      added.push_back({{"id", i}, {"content", std::string(s)}, {"special", type != 4}});
    } else if (metaspace && type == 6) {  // <0xNN>: the byte
      const int v = byte_token_value(s);
      if (v < 0) invalid("GGUF gemma4 byte token is not <0xNN>");
      if (byte_token[size_t(v)] >= 0) invalid("GGUF gemma4 byte token twice");
      byte_token[size_t(v)] = i;
      *dst++ = uint8_t(v);
    } else if (metaspace) {  // its text, spaces written U+2581 as SentencePiece writes them
      const auto* p = reinterpret_cast<const uint8_t*>(s.data());
      const size_t sn = s.size();
      for (size_t k = 0; k < sn;) {
        const uint8_t c = p[k];
        if (c == 0xE2 && k + 2 < sn && p[k + 1] == 0x96 && p[k + 2] == 0x81) {
          *dst++ = ' ';
          k += 3;
        } else {
          if (c == ' ') invalid("GGUF gemma4 token with a space in it");
          *dst++ = c;
          ++k;
        }
      }
    } else {
      dst = decode_gpt2_token_bytes(s, dst);
    }
    const size_t data_bytes = size_t(dst - data_base);
    if (data_bytes > UINT32_MAX) invalid("GGUF tokenizer byte table is too large");
    write_u32(offsets + size_t(i + 1) * 4, uint32_t(data_bytes));
  }
  vocab_buf.resize(offsets_bytes + size_t(dst - data_base));
  out->blobs["tokenizer.vocab"] = std::string_view(reinterpret_cast<const char*>(vocab_buf.data()), vocab_buf.size());

  const size_t n_merges = raw.merges.size();
  auto& merges_buf = out->owned["tokenizer.merges"];
  merges_buf.resize(n_merges * 12);
  size_t cap = 16;
  while (cap < n_merges * 2) cap <<= 1;
  std::vector<uint64_t> seen(cap, UINT64_MAX);
  const size_t mask = cap - 1;
  struct PendingMerge {
    std::string_view left, right;
    uint64_t hl = 0, hr = 0, hc = 0;
    bool bad_format = false;
  };
  auto prep_merge = [&](size_t idx, PendingMerge* pm) {
    const std::string_view s = raw.merges[idx];
    const auto at = s.find(' ');
    if (at == std::string_view::npos || at == 0 || at + 1 == s.size()) {
      pm->bad_format = true;
      return;
    }
    pm->bad_format = false;
    pm->left = s.substr(0, at);
    pm->right = s.substr(at + 1);
    const uint64_t hl_raw = fnv_step(kFnvOffset, pm->left);
    uint64_t hc_raw = hl_raw;
    uint64_t hr_raw = kFnvOffset;
    for (unsigned char ch : pm->right) {
      hc_raw = (hc_raw ^ ch) * kFnvPrime;
      hr_raw = (hr_raw ^ ch) * kFnvPrime;
    }
    pm->hl = mix_hash(hl_raw);
    pm->hr = mix_hash(hr_raw);
    pm->hc = mix_hash(hc_raw);
    prefetch_read(id_table.data() + (size_t(pm->hl) & id_mask));
    prefetch_read(id_table.data() + (size_t(pm->hr) & id_mask));
    prefetch_read(id_table.data() + (size_t(pm->hc) & id_mask));
  };
  auto commit_merge = [&](size_t idx, const PendingMerge& pm) {
    if (pm.bad_format) invalid("invalid GGUF BPE merge");
    const uint32_t a = find_id_hashed(pm.left, pm.hl);
    const uint32_t b = find_id_hashed(pm.right, pm.hr);
    const uint32_t c = find_pair_hashed(pm.left, pm.right, pm.hc);
    if (a == UINT32_MAX || b == UINT32_MAX || c == UINT32_MAX)
      invalid("GGUF BPE merge has missing tokens or duplicates");
    const uint64_t key = (uint64_t(a) << 32) | uint64_t(b);
    uint64_t h = key * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 30;
    size_t slot = size_t(h) & mask;
    for (;;) {
      const uint64_t cur = seen[slot];
      if (cur == UINT64_MAX) {
        seen[slot] = key;
        break;
      }
      if (cur == key) invalid("GGUF BPE merge has missing tokens or duplicates");
      slot = (slot + 1) & mask;
    }
    uint8_t* dst = merges_buf.data() + idx * 12;
    write_u32(dst, a);
    write_u32(dst + 4, b);
    write_u32(dst + 8, c);
  };
  constexpr size_t kMergePrefetch = 16;
  if (n_merges >= kMergePrefetch * 2) {
    PendingMerge ring[kMergePrefetch];
    for (size_t i = 0; i < kMergePrefetch; ++i) prep_merge(i, &ring[i]);
    for (size_t i = 0; i < n_merges; ++i) {
      const PendingMerge cur = ring[i & (kMergePrefetch - 1)];
      if (i + kMergePrefetch < n_merges) prep_merge(i + kMergePrefetch, &ring[i & (kMergePrefetch - 1)]);
      commit_merge(i, cur);
    }
  } else {
    for (size_t i = 0; i < n_merges; ++i) {
      PendingMerge pm;
      prep_merge(i, &pm);
      commit_merge(i, pm);
    }
  }
  out->blobs["tokenizer.merges"] =
      std::string_view(reinterpret_cast<const char*>(merges_buf.data()), merges_buf.size());
  const bool is_inkling2 = pre == "inkling2";
  const bool is_gpt4o = pre == "gpt-4o";
  const bool is_qwen4 = pre == "qwen4";
  const bool is_tekken = pre == "tekken";  // no normalizer, and a piece that is a token whole is that token
  // gemma4's normalizer none: its pre-tokenizer writes the spaces U+2581 (core/tokenizer), its byte_ids below
  const bool nfc = !metaspace && meta.value("tokenizer.ggml.normalizer.nfc", !(is_inkling2 || is_gpt4o || is_qwen4 ||
                                                                               is_tekken || is_tekken_num3));
  out->header["tokenizer"] = {
      {"pretokenizer", pre},
      {"normalizer", nfc ? "nfc" : "none"},
      {"ignore_merges",
       meta.value("tokenizer.ggml.ignore_merges", is_inkling2 || is_qwen4 || is_tekken || is_tekken_num3)},
      {"n_tokens", n},
      {"n_merges", n_merges}};
  if (metaspace) {
    for (int b = 0; b < 256; ++b) {
      if (byte_token[size_t(b)] < 0) invalid("GGUF gemma4 tokenizer without the token of byte " + std::to_string(b));
      byte_ids.push_back(byte_token[size_t(b)]);
    }
    out->header["tokenizer"]["byte_ids"] = byte_ids;
  }
  add_blob(out, "tokenizer.added", added.dump());

  // Where generation ends: the ids the file names, and ChatML's turn end and
  // GPT-2's text end when the vocabulary has them (files often name only
  // one; llama.cpp's loader adds the well-known ones by their text too).
  json eos = json::array();
  auto stop = [&](int id) {
    if (std::find(eos.begin(), eos.end(), json(id)) == eos.end()) eos.push_back(id);
  };
  // Gemma 4's turn end and the tool response a call stops at (its generation_config's eos ids with <eos>)
  for (std::string_view s : {"<|im_end|>", "<|endoftext|>", "<turn|>", "<|tool_response>"})
    if (const uint32_t id = find_id(s); id != UINT32_MAX) stop(int(id));
  // Gemma 4's <eos>: a file that names <turn|> the eos id (unsloth's) names <eos> a normal token; one that names
  // <eos> the eos id (converted from Google's own tokenizer_config.json) ends a turn at <turn|> by the list above alone
  if (metaspace)
    if (const uint32_t id = find_id("<eos>"); id != UINT32_MAX) stop(int(id));
  if (is_tekken)  // beside the turn's end, the text's (Nemotron-H's generation_config names both)
    if (const uint32_t id = find_id("</s>"); id != UINT32_MAX) stop(int(id));
  for (const char* kind : {"eos", "eot", "eom", "bos"}) {
    const std::string key = std::string("tokenizer.ggml.") + kind + "_token_id";
    if (!meta.contains(key)) continue;
    const int id = int(integer(meta.at(key), key, 0, n - 1));
    const std::string k = kind;
    if (k != "bos") stop(id);
    if (k == "bos" || k == "eos") out->header["chat"][k + "_token"] = std::string(raw.tokens[size_t(id)]);
    if (k == "bos" && bos_prefix) out->header["tokenizer"]["prefix_ids"] = json::array({id});
  }
  if (bos_prefix && !meta.contains("tokenizer.ggml.bos_token_id"))
    invalid("GGUF tokenizer with add_bos_token but no bos_token_id");
  if (eos.empty()) invalid("GGUF has no end-of-sequence token");
  out->header["generation"] = {{"eos_ids", eos}};
  if (meta.contains("tokenizer.chat_template") && meta.at("tokenizer.chat_template").is_string())
    add_blob(out, "chat_template.jinja", meta.at("tokenizer.chat_template").get<std::string>());
}

std::string shard_path(const SplitGguf& sp, int index_0based) {
  auto pad = [&](int n) {
    std::string s = std::to_string(n);
    if (int(s.size()) < sp.digits) s.insert(0, size_t(sp.digits - int(s.size())), '0');
    return s;
  };
  return sp.prefix + "-" + pad(index_0based + 1) + "-of-" + pad(sp.count) + sp.ext;
}

struct ShardHeader {
  uint32_t version = 0;
  uint64_t n_tensors = 0;
  size_t alignment = 32;
  json meta = json::object();
  RawTokenizer tok{};
  size_t tensor_pos = 0;
};

ShardHeader parse_shard_header(const uint8_t* data, size_t size, bool allow_zero_tensors, bool need_tokenizer) {
  if constexpr (std::endian::native != std::endian::little) invalid("the GGUF reader needs a little-endian host");
  Cursor r(data, size);
  if (r.read<uint32_t>() != 0x46554747) invalid("not a GGUF file");
  ShardHeader h;
  h.version = r.read<uint32_t>();
  if (h.version != 2 && h.version != 3)
    invalid("unsupported GGUF version or byte order (need little-endian v2 or v3)");
  h.n_tensors = r.read<uint64_t>();
  const uint64_t n_keys = r.read<uint64_t>();
  if ((!allow_zero_tensors && !h.n_tensors) || h.n_tensors > r.remaining() / 24 || n_keys > r.remaining() / 12)
    invalid("invalid GGUF tensor/metadata counts");
  auto read_str_array = [&](bool* seen, bool* valid, std::vector<std::string_view>* dst, uint32_t type) {
    if (*seen) invalid("empty or duplicate GGUF metadata key");
    *seen = true;
    if (!need_tokenizer || type != 9) {
      r.skip_value(type);
      return;
    }
    const uint32_t element = r.read<uint32_t>();
    const uint64_t n = r.read<uint64_t>();
    const size_t min_sz = Cursor::min_elem_bytes(element);
    if (!min_sz || n > r.remaining() / min_sz) invalid("invalid GGUF array type or length");
    if (element == 8 && n <= size_t(INT_MAX)) {
      dst->resize(size_t(n));
      std::string_view* out_p = dst->data();
      for (uint64_t j = 0; j < n; ++j) out_p[j] = r.view();
      *valid = true;
    } else {
      r.skip_array(element, n, 0);
    }
  };
  for (uint64_t i = 0; i < n_keys; ++i) {
    const std::string_view key = r.view(65535);
    if (key.empty() || key.find('\0') != std::string_view::npos) invalid("empty or duplicate GGUF metadata key");
    const uint32_t type = r.read<uint32_t>();
    if (key == "tokenizer.ggml.tokens") {
      read_str_array(&h.tok.seen_tokens, &h.tok.has_tokens, &h.tok.tokens, type);
    } else if (key == "tokenizer.ggml.merges") {
      read_str_array(&h.tok.seen_merges, &h.tok.has_merges, &h.tok.merges, type);
    } else if (key == "tokenizer.ggml.token_type") {
      if (h.tok.seen_types) invalid("empty or duplicate GGUF metadata key");
      h.tok.seen_types = true;
      if (!need_tokenizer || type != 9) {
        r.skip_value(type);
      } else {
        const uint32_t element = r.read<uint32_t>();
        const uint64_t n = r.read<uint64_t>();
        const size_t min_sz = Cursor::min_elem_bytes(element);
        if (!min_sz || n > r.remaining() / min_sz) invalid("invalid GGUF array type or length");
        if (Cursor::is_int_type(element) && n <= size_t(INT_MAX)) {
          h.tok.types.resize(size_t(n));
          int32_t* tp = h.tok.types.data();
          if (element == 4 || element == 5) {
            std::memcpy(tp, r.ptr(), size_t(n) * 4);
            r.advance(size_t(n) * 4);
            for (size_t j = 0; j < size_t(n); ++j) {
              if (uint32_t(tp[j]) - 1u >= 6u) invalid("GGUF token type: integer out of range");
            }
          } else {
            for (size_t j = 0; j < size_t(n); ++j) {
              const int64_t v = r.read_int(element);
              if (v < 1 || v > 6) invalid("GGUF token type: integer out of range");
              tp[j] = int32_t(v);
            }
          }
          h.tok.has_types = true;
        } else {
          r.skip_array(element, n, 0);
        }
      }
    } else if (key == "tokenizer.ggml.scores") {
      if (h.tok.seen_scores) invalid("empty or duplicate GGUF metadata key");
      h.tok.seen_scores = true;
      r.skip_value(type);
    } else {
      const std::string k(key);
      if (h.meta.contains(k)) invalid("empty or duplicate GGUF metadata key");
      h.meta[k] = r.value(type, key.starts_with("general.sampling."));
    }
  }
  h.alignment = h.meta.contains("general.alignment")
                    ? size_t(integer(h.meta.at("general.alignment"), "alignment", 8, 1 << 20))
                    : 32;
  if (h.alignment % 8) invalid("GGUF alignment must be a multiple of eight");
  h.tensor_pos = r.position();
  return h;
}

void append_shard_tensors(const uint8_t* data, size_t size, const ShardHeader& h, ModelFile::Contents* result,
                          bool* quantized, const os::MappedFile* file = nullptr) {
  if (!h.n_tensors) return;  // A metadata-only split shard has no tensor data section to align.
  Cursor r(data + h.tensor_pos, size - h.tensor_pos);
  struct Entry {
    uint64_t offset;
    size_t tensor;
  };
  std::vector<Entry> entries;
  entries.reserve(size_t(h.n_tensors));
  for (uint64_t i = 0; i < h.n_tensors; ++i) {
    std::string name = r.string(64);
    if (name.empty() || result->index.count(name)) invalid("empty or duplicate GGUF tensor name");
    flyx_tensor_view v{};
    const uint32_t rank = r.read<uint32_t>();
    if (rank < 1 || rank > 4) invalid("unsupported GGUF tensor rank: " + name);
    uint64_t dims[4] = {};
    size_t n = 1;
    for (uint32_t d = 0; d < rank; ++d) {  // GGUF lists the fastest dimension first
      const uint64_t dim = r.read<uint64_t>();
      if (!dim || dim > INT_MAX || dim > std::numeric_limits<size_t>::max() / n)
        invalid("invalid GGUF tensor dimension: " + name);
      dims[d] = dim;
      n *= size_t(dim);
    }
    // Some GGUF writers serialize all 4 ggml_tensor::ne[] slots with trailing 1s (e.g. 1D/2D weights as
    // [d0, 1, 1, 1] or [d0, d1, 1, 1]); unwrap trailing 1s only on 4-dim padded headers so genuine rank-2/3
    // leading-1 shapes (e.g. [1, H] or [1, r, in]) keep their rank.
    uint32_t eff_rank = rank;
    if (rank == 4) {
      while (eff_rank > 1 && dims[eff_rank - 1] == 1) --eff_rank;
    }
    v.ndim = int32_t(eff_rank);
    for (uint32_t d = 0; d < eff_rank; ++d) v.shape[eff_rank - d - 1] = int64_t(dims[d]);
    const uint32_t type = r.read<uint32_t>();
    v.dtype = dtype_of(type);
    if (v.dtype < 0) invalid(name + ": GGUF tensor type " + std::to_string(type) + " is not one this build reads");
    const size_t per = size_t(flyx_block_values(v.dtype));
    if (per) {  // a row is a whole number of blocks
      if (size_t(v.shape[eff_rank - 1]) % per) invalid("GGUF tensor rows are not whole blocks: " + name);
      const size_t blocks = n / per;
      const size_t bb = size_t(flyx_block_bytes(v.dtype));
      if (blocks > std::numeric_limits<size_t>::max() / bb) invalid("GGUF tensor byte size overflows: " + name);
      v.nbytes = blocks * bb;
      *quantized = true;
    } else {
      const size_t eb = size_t(plain_dtype_bytes(v.dtype));
      if (!eb || n > std::numeric_limits<size_t>::max() / eb) invalid("GGUF tensor byte size overflows: " + name);
      v.nbytes = n * eb;
    }
    const uint64_t offset = r.read<uint64_t>();
    if (offset % h.alignment) invalid("unaligned GGUF tensor offset: " + name);
    entries.push_back({offset, result->tensors.size()});
    result->index[name] = result->tensors.size();
    result->names.push_back(std::move(name));
    result->tensors.push_back(v);
  }
  const size_t header_end = h.tensor_pos + r.position();
  const size_t padding = (h.alignment - header_end % h.alignment) % h.alignment;
  if (padding > size - header_end) invalid("truncated GGUF tensor alignment padding");
  const size_t base = header_end + padding;
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  ranges.reserve(entries.size());
  for (const Entry& e : entries) {
    auto& v = result->tensors[e.tensor];
    if (e.offset > size - base || v.nbytes > size - base - e.offset)
      invalid("GGUF tensor outside the file: " + result->names[e.tensor]);
    v.data = data + base + size_t(e.offset);
    if (file) bind_file_reads(&v, file, base + e.offset);
    ranges.push_back({e.offset, e.offset + v.nbytes});
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second) invalid("overlapping GGUF tensor data");
}

void finalize_contents(json&& meta, const RawTokenizer& raw_tok, uint32_t version, int shards, bool quantized,
                       bool need_tokenizer, ModelFile::Contents* result) {
  if (result->tensors.empty()) invalid("GGUF has no tensors");
  if (quantized && (!meta.contains("general.quantization_version") ||
                    integer(meta.at("general.quantization_version"), "quantization version", 0, INT_MAX) != 2))
    invalid("unsupported or missing GGUF quantization version (need 2)");
  for (size_t i = 0; i < result->tensors.size(); ++i)
    result->tensors[i].name = result->names[i].c_str();  // names is final now: its strings do not move
  if (!meta.contains("general.architecture") || !meta.at("general.architecture").is_string())
    invalid("GGUF without general.architecture");
  result->arch = meta.at("general.architecture").get<std::string>();
  result->header["arch"] = result->arch;
  result->header["source"] = {{"format", "gguf"}, {"version", version}};
  if (shards > 1) result->header["source"]["shards"] = shards;
  if (need_tokenizer) tokenizer(meta, raw_tok, result);
  // What a model reads: every key but the tokenizer's tables, which are blobs now.
  meta.erase("tokenizer.chat_template");
  result->header["gguf"] = std::move(meta);
}

// What a file opened on its own is (general.type; "model" where it says nothing), refused where it cannot be that:
// a model, and beside one (a companion: need_tokenizer false) a multimodal projector too; a DFlash2 drafter is never
// a model.  The same for a single file and a split one (its first shard's word; the other shards may only agree).
std::string file_type(const json& meta, bool need_tokenizer) {
  if (need_tokenizer && meta.value("general.architecture", "") == "dflash")
    invalid("GGUF holds a drafter alone, not a model: give it beside the model (--drafter-file)");
  const std::string type = meta.value("general.type", "model");
  if (type != "model" && (need_tokenizer || type != "mmproj"))
    invalid(type == "mmproj" ? "GGUF is a multimodal projector (pass beside a model with --mmproj)"
                             : "GGUF is not a complete model");
  return type;
}

}  // namespace

bool is_gguf(const uint8_t* data, size_t size) { return size >= 4 && std::memcmp(data, "GGUF", 4) == 0; }

bool read_gguf(const uint8_t* data, size_t size, const std::string& path, ModelFile::Contents* out,
               std::string* err, bool need_tokenizer) {
  try {
    ShardHeader h = parse_shard_header(data, size, false, need_tokenizer);
    file_type(h.meta, need_tokenizer);
    if (h.meta.contains("split.count") && integer(h.meta.at("split.count"), "split.count", 0, INT_MAX) > 1)
      invalid("split GGUF requires opening its files from disk");
    ModelFile::Contents result;
    bool quantized = false;
    append_shard_tensors(data, size, h, &result, &quantized);
    finalize_contents(std::move(h.meta), h.tok, h.version, 1, quantized, need_tokenizer, &result);
    *out = std::move(result);
    return true;
  } catch (const std::exception& e) {
    *out = {};
    *err = path + ": " + e.what();
    return false;
  }
}

namespace {

// A path's file name, as the file system compares names (Windows': without case).
std::string file_name_of(const std::string& path) {
  const size_t slash = path.find_last_of("/\\");
  std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
#ifdef _WIN32
  return ascii_lower(name);
#else
  return name;
#endif
}

// Opens `path` when the policy allows it; false with *why where it cannot be opened.
bool map_file(const std::string& path, const PathAllowFn& allow_path, const std::string& what,
              std::unique_ptr<os::MappedFile>* out, std::string* why) {
  if (allow_path && !allow_path(path)) invalid(what + " is not allowed by remote path policy (" + path + ")");
  auto m = std::make_unique<os::MappedFile>();
  if (!m->open(path, why)) return false;
  *out = std::move(m);
  return true;
}

// Adds a file's tensors to the model's.  A tensor of a name the model has already is refused, but one of the first
// `replaceable` (the numbered files') takes the place of `from`'s where `replaces` (an extra shard of one tensor, as
// llama.cpp lets its PLE-only file replace the model's table and nothing another extra file holds).  Once an extra
// shard replaces a slot, that slot belongs to the extra shard and a second extra shard cannot replace it again.
// Returns the number of tensors that were new.
int merge_tensors(ModelFile::Contents* into, ModelFile::Contents&& from, bool replaces, size_t replaceable,
                  std::set<size_t>* overridden, const std::string& file) {
  int added = 0;
  for (size_t i = 0; i < from.names.size(); ++i) {
    const auto it = into->index.find(from.names[i]);
    if (it != into->index.end()) {
      if (!replaces || it->second >= replaceable || (overridden && !overridden->insert(it->second).second))
        invalid("tensor " + from.names[i] + " is in " + file + " and in another file of the model");
      into->tensors[it->second] = from.tensors[i];
      continue;
    }
    into->index[from.names[i]] = into->tensors.size();
    into->names.push_back(std::move(from.names[i]));
    into->tensors.push_back(from.tensors[i]);
    ++added;
  }
  return added;
}

// The model's GGUF in more than one file: a split's numbered files, and the files given beside it (readers.h).
void read_gguf_files(std::vector<std::unique_ptr<os::MappedFile>>* maps, const std::string& path,
                     ShardHeader&& initial, int split_count, ModelFile::Contents* out, bool need_tokenizer,
                     const PathAllowFn& allow_path, const std::vector<std::string>& shards) {
  const int count = std::max(1, split_count);
  const int initial_no =
      initial.meta.contains("split.no") ? int(integer(initial.meta.at("split.no"), "split.no", 0, count - 1)) : 0;
  // The numbered files' paths, and the files given beyond them.
  std::vector<std::string> numbered(static_cast<size_t>(count));
  std::vector<std::string> extra_paths;
  SplitGguf sp;
  if (count == 1) {
    numbered[0] = path;
    extra_paths = shards;
  } else if (parse_split_gguf_name(path, &sp)) {
    if (sp.count != count)
      invalid("split GGUF file name says " + std::to_string(sp.count) + " parts, header says " + std::to_string(count));
    if (sp.part != initial_no + 1)
      invalid("split GGUF file name says part " + std::to_string(sp.part) + ", header says " +
              std::to_string(initial_no + 1));
    for (int i = 0; i < count; ++i) numbered[size_t(i)] = i == initial_no ? path : shard_path(sp, i);
    for (const std::string& s : shards) {  // one of the split's files given from another directory: it is that file
      const auto it = std::find_if(numbered.begin(), numbered.end(),
                                   [&](const std::string& n) { return file_name_of(n) == file_name_of(s); });
      if (it == numbered.end()) extra_paths.push_back(s);
      else if (it - numbered.begin() != initial_no) *it = s;
    }
  } else {  // not named as a split: its other files are the ones given, in order
    if (initial_no != 0 || int(shards.size()) < count - 1)
      invalid("split GGUF file name must end with -XXXXX-of-YYYYY.gguf, or the first file be given with its other " +
              std::to_string(count - 1) + " in order (--shard)");
    numbered[0] = path;
    for (int i = 1; i < count; ++i) numbered[size_t(i)] = shards[size_t(i - 1)];
    extra_paths.assign(shards.begin() + (count - 1), shards.end());
  }

  // The extra files first: whether one replaces a tensor (it holds one alone) decides how a missing split is read.
  std::vector<std::unique_ptr<os::MappedFile>> extra_maps;
  std::vector<ModelFile::Contents> extras;
  std::set<std::string> replaced;  // the tensors of the extra files of one tensor
  for (const std::string& p : extra_paths) {
    std::unique_ptr<os::MappedFile> m;
    std::string why;
    if (!map_file(p, allow_path, "extra GGUF shard", &m, &why)) invalid("extra GGUF shard " + p + ": " + why);
    if (!is_gguf(m->data(), m->size())) invalid("extra GGUF shard " + p + ": not a GGUF file");
    const ShardHeader h = parse_shard_header(m->data(), m->size(), false, false);
    if (h.meta.value("general.type", "model") != "model") invalid("extra GGUF shard " + p + ": not a model's part");
    ModelFile::Contents c;
    bool quantized = false;
    append_shard_tensors(m->data(), m->size(), h, &c, &quantized, m.get());
    if (quantized && (!h.meta.contains("general.quantization_version") ||
                      integer(h.meta.at("general.quantization_version"), "quantization version", 0, INT_MAX) != 2))
      invalid("extra GGUF shard " + p + ": unsupported or missing GGUF quantization version (need 2)");
    if (c.names.size() == 1) replaced.insert(c.names[0]);
    extra_maps.push_back(std::move(m));
    extras.push_back(std::move(c));
  }

  std::vector<std::unique_ptr<os::MappedFile>> files(static_cast<size_t>(count));
  files[size_t(initial_no)] = std::move((*maps)[0]);
  int skipped = 0;
  for (int i = 0; i < count; ++i) {
    if (i == initial_no) continue;
    std::string why;
    if (map_file(numbered[size_t(i)], allow_path,
                 "split GGUF shard " + std::to_string(i + 1) + " of " + std::to_string(count), &files[size_t(i)], &why))
      continue;
    // A split of a table given beside it may be absent (llama.cpp's PLE-only split, --shard ple.gguf): checked below
    // against the tensors the split says it has.  The first holds the metadata.
    if (i == 0 || replaced.empty())
      invalid("missing split GGUF shard " + std::to_string(i + 1) + " of " + std::to_string(count) + " (" + why + ")");
    ++skipped;
  }
  ShardHeader h0 = initial_no == 0 ? std::move(initial)
                                   : parse_shard_header(files[0]->data(), files[0]->size(), true, need_tokenizer);
  const std::string type = file_type(h0.meta, need_tokenizer);
  int64_t expected_tensors = -1;
  if (count > 1) {
    if (!h0.meta.contains("split.count") || int(integer(h0.meta.at("split.count"), "split.count", 0, 99999)) != count)
      invalid("shard 1 split.count does not match");
    if (h0.meta.contains("split.no") && integer(h0.meta.at("split.no"), "split.no", 0, count - 1) != 0)
      invalid("shard 1 has non-zero split.no");
    if (h0.meta.contains("split.tensors.count"))
      expected_tensors = integer(h0.meta.at("split.tensors.count"), "split.tensors.count", 1, INT_MAX);
  } else if (!h0.n_tensors) {
    invalid("invalid GGUF tensor/metadata counts");
  }

  ModelFile::Contents result;
  bool quantized = false;
  int found = 0;  // the numbered files' tensors read
  for (int i = 0; i < count; ++i) {
    if (!files[size_t(i)]) continue;
    const os::MappedFile& f = *files[size_t(i)];
    ShardHeader parsed;
    const ShardHeader* h = &h0;
    if (i > 0) {
      parsed = i == initial_no ? std::move(initial) : parse_shard_header(f.data(), f.size(), true, false);
      h = &parsed;
      if (h->meta.contains("general.type") && h->meta.value("general.type", "model") != type)
        invalid("shard " + std::to_string(i + 1) + " general.type " + h->meta.value("general.type", "model") +
                " does not match shard 1's " + type);
      if (!h->meta.contains("split.count") || int(integer(h->meta.at("split.count"), "split.count", 0, 99999)) != count)
        invalid("shard " + std::to_string(i + 1) + " split.count does not match");
      if (!h->meta.contains("split.no") || int(integer(h->meta.at("split.no"), "split.no", 0, count - 1)) != i)
        invalid("shard " + std::to_string(i + 1) + " split.no does not match its index");
    }
    ModelFile::Contents part;
    append_shard_tensors(f.data(), f.size(), *h, &part, &quantized, &f);
    // A split holding the one tensor a file given beside it holds: the table given takes its place (#31185).
    if (i > 0 && part.names.size() == 1 && replaced.count(part.names[0])) {
      files[size_t(i)].reset();
      ++skipped;
      continue;
    }
    found += merge_tensors(&result, std::move(part), false, 0, nullptr, numbered[size_t(i)]);
  }
  const size_t model_tensors = result.tensors.size();
  std::set<size_t> overridden;
  int given = 0;  // tensors the extra files add
  for (size_t e = 0; e < extras.size(); ++e)
    given += merge_tensors(&result, std::move(extras[e]), extras[e].names.size() == 1, model_tensors, &overridden,
                           extra_paths[e]);
  if (skipped) {
    if (expected_tensors < 0 || skipped > int(replaced.size()) || found + given != expected_tensors)
      invalid("incomplete split GGUF: " + std::to_string(skipped) + " of its files missing or skipped, " +
              std::to_string(found) + " tensors in the others and " + std::to_string(given) +
              " given beside them, of " + (expected_tensors < 0 ? std::string("?") : std::to_string(expected_tensors)));
  } else if (extras.empty() && expected_tensors >= 0 && found != expected_tensors) {
    invalid("split GGUF tensor count mismatch: header says " + std::to_string(expected_tensors) + ", shards hold " +
            std::to_string(found));
  }
  std::vector<std::unique_ptr<os::MappedFile>> kept;
  for (auto& f : files)
    if (f) kept.push_back(std::move(f));
  for (auto& f : extra_maps) kept.push_back(std::move(f));
  finalize_contents(std::move(h0.meta), h0.tok, h0.version, int(kept.size()), quantized, need_tokenizer, &result);
  *maps = std::move(kept);
  *out = std::move(result);
}

}  // namespace

bool read_gguf(std::vector<std::unique_ptr<os::MappedFile>>* maps, const std::string& path, ModelFile::Contents* out,
               std::string* err, bool need_tokenizer, const PathAllowFn& allow_path,
               const std::vector<std::string>& shards) {
  try {
    if (!maps || maps->empty() || !(*maps)[0]) invalid("missing GGUF mapping");
    ShardHeader initial = parse_shard_header((*maps)[0]->data(), (*maps)[0]->size(), true, need_tokenizer);
    const int split_count =
        initial.meta.contains("split.count") ? int(integer(initial.meta.at("split.count"), "split.count", 0, 99999)) : 1;
    if (split_count <= 1 && shards.empty()) {
      if (initial.n_tensors == 0) invalid("invalid GGUF tensor/metadata counts");
      file_type(initial.meta, need_tokenizer);
      ModelFile::Contents result;
      bool quantized = false;
      append_shard_tensors((*maps)[0]->data(), (*maps)[0]->size(), initial, &result, &quantized, (*maps)[0].get());
      finalize_contents(std::move(initial.meta), initial.tok, initial.version, 1, quantized, need_tokenizer, &result);
      *out = std::move(result);
      return true;
    }
    read_gguf_files(maps, path, std::move(initial), split_count, out, need_tokenizer, allow_path, shards);
    return true;
  } catch (const std::exception& e) {
    *out = {};
    *err = path + ": " + e.what();
    return false;
  }
}

namespace {

// A GGUF header read sequentially from either a buffered file stream or an in-memory span (zero allocation for
// gguf_peek_prefix), skipping values not needed (such as tokenizer tables).
class HeaderReader {
 public:
  explicit HeaderReader(std::istream& input) : f_(&input), buf_(size_t(64) << 10) {}
  explicit HeaderReader(std::string_view mem) : data_(mem.data()), len_(mem.size()) {}
  bool read(void* out, size_t n) {
    char* o = static_cast<char*>(out);
    while (n > 0) {
      if (at_ == len_ && !fill()) return short_by(n);
      const size_t k = std::min(n, len_ - at_);
      std::memcpy(o, data_ + at_, k);
      o += k, n -= k, at_ += k, done_ += k;
    }
    return true;
  }
  bool skip(uint64_t n) {
    const uint64_t here = std::min<uint64_t>(n, len_ - at_);
    at_ += size_t(here), n -= here, done_ += here;
    if (n == 0) return true;
    if (!f_) return short_by(n);
    constexpr uint64_t kMaxStep = static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max());
    if (n > kMaxStep) return false;
    f_->seekg(static_cast<std::streamoff>(n), std::ios::cur);
    done_ += n;
    return bool(*f_);
  }
  // The bytes read or skipped so far: where the reader is in the file.
  uint64_t consumed() const { return done_; }
  // Where the read or skip that ran past the end of the bytes in memory would have ended (0: none did): the file's
  // first bytes it needs at least.
  uint64_t wanted() const { return wanted_; }
  template <class T>
  bool get(T* v) {
    return read(v, sizeof(T));
  }

 private:
  bool short_by(uint64_t n) {
    if (!f_) wanted_ = done_ + n;
    return false;
  }
  bool fill() {
    if (!f_ || !(*f_)) return false;
    f_->read(buf_.data(), std::streamsize(buf_.size()));
    data_ = buf_.data();
    len_ = size_t(f_->gcount()), at_ = 0;
    if (f_->eof()) f_->clear();
    return len_ > 0;
  }
  std::istream* f_ = nullptr;
  std::vector<char> buf_;
  const char* data_ = nullptr;
  size_t at_ = 0, len_ = 0;
  uint64_t done_ = 0, wanted_ = 0;
};

}  // namespace

}  // namespace flyx::modelfile

namespace flyx {

bool parse_split_gguf_name(std::string_view path, SplitGguf* out) {
  if (path.size() < 20) return false;  // "-00001-of-00002.gguf"
  const auto ext = path.substr(path.size() - 5);
  if (!ascii_iequals(ext, ".gguf")) return false;
  const auto stem = path.substr(0, path.size() - ext.size());
  const size_t of = stem.rfind("-of-");
  if (of == std::string_view::npos) return false;
  const size_t digits = stem.size() - of - 4;
  if (digits < 5 || digits > 9 || of <= digits || stem[of - digits - 1] != '-') return false;
  auto number = [&](size_t start) {
    int n = 0;
    for (char c : stem.substr(start, digits)) {
      if (c < '0' || c > '9') return 0;
      n = 10 * n + (c - '0');
    }
    return n;
  };
  const int part = number(of - digits), count = number(of + 4);
  if (count < 2 || part < 1 || part > count) return false;
  if (out) *out = {std::string(stem.substr(0, of - digits - 1)), std::string(ext), part, count, int(digits)};
  return true;
}

std::string gguf_header_path(const std::string& path) {
  SplitGguf sp;
  return parse_split_gguf_name(path, &sp) && sp.part != 1 ? modelfile::shard_path(sp, 0) : path;
}

std::vector<std::string> gguf_part_paths(const std::string& path, int parts) {
  SplitGguf sp;
  if (parts <= 1 || !parse_split_gguf_name(path, &sp)) return {path};
  std::vector<std::string> out;
  for (int i = 0; i < parts; ++i) out.push_back(modelfile::shard_path(sp, i));
  return out;
}

namespace {

// "org/name" of a Hub repository's URL as llama.cpp writes it (https://huggingface.co/org/name); "" for other text.
std::string hub_repo_of_url(const std::string& url) {
  static const std::string kHub = "https://huggingface.co/";
  if (!url.starts_with(kHub)) return "";
  const std::string id = url.substr(kHub.size());
  const size_t slash = id.find('/');
  return slash == std::string::npos || slash == 0 || slash + 1 == id.size() || id.find('/', slash + 1) != std::string::npos
             ? ""
             : id;
}

// *metadata_end, where valid: the bytes from the file's start to its key/value metadata's end.
GgufPeek read_gguf_peek(modelfile::HeaderReader& r, uint64_t* metadata_end = nullptr) {
  GgufPeek out;
  char magic[4];
  uint32_t version = 0;
  if (!r.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 || !r.get(&version) || version < 1 || version > 3)
    return out;
  auto count = [&](uint64_t* n) {
    if (version > 1) return r.get(n);
    uint32_t v = 0;
    return r.get(&v) ? (*n = v, true) : false;
  };
  constexpr uint64_t kLongest = uint64_t(16) << 20;
  constexpr uint64_t kLongestKept = 4096;
  auto text = [&](std::string* s) {
    uint64_t n = 0;
    if (!count(&n) || n > kLongest) return false;
    if (!s) return r.skip(n);
    if (n > kLongestKept) return false;
    s->resize(size_t(n));
    return r.read(s->data(), size_t(n));
  };
  static constexpr int kSize[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};  // GGUF value types; 0: not fixed
  constexpr int kMaxArrayDepth = 8;
  auto skip_array = [&](auto&& self, int depth) -> bool {
    if (depth >= kMaxArrayDepth) return false;
    uint32_t of = 0;
    uint64_t n = 0;
    if (!r.get(&of) || of > 12 || !count(&n)) return false;
    if (of == 9) {
      for (uint64_t k = 0; k < n; ++k)
        if (!self(self, depth + 1)) return false;
      return true;
    }
    if (of == 8) {
      for (uint64_t k = 0; k < n; ++k)
        if (!text(nullptr)) return false;
      return true;
    }
    const uint64_t es = uint64_t(kSize[of]);
    return es && n <= std::numeric_limits<uint64_t>::max() / es && r.skip(n * es);
  };
  uint64_t tensors = 0, entries = 0;
  if (!count(&tensors) || !count(&entries) || entries > (uint64_t(1) << 24)) return out;
  std::string arch;
  std::map<std::string, int64_t> layers;  // keyed by architecture: the key may come before general.architecture
  bool has_markov = false;
  uint64_t alignment = 32;  // general.alignment, GGUF's default
  for (uint64_t i = 0; i < entries; ++i) {
    std::string key;
    uint32_t type = 0;
    if (!text(&key) || !r.get(&type) || type > 12) return out;
    if (type == 9) {  // array: element type, count, elements
      if (!skip_array(skip_array, 0)) return out;
      continue;
    }
    if (type == 8) {
      const bool repo = key == "general.source.repo_url" ||
                        (key.starts_with("general.base_model.") && key.ends_with(".repo_url"));
      std::string value;
      if (!text(key == "general.architecture" ? &arch : repo ? &value : nullptr)) return out;
      if (const std::string id = hub_repo_of_url(value);
          !id.empty() && std::find(out.base_models.begin(), out.base_models.end(), id) == out.base_models.end())
        out.base_models.push_back(id);
      continue;
    }
    int64_t v = 0;
    const int size = kSize[type];
    unsigned char raw[8] = {};
    if (!r.read(raw, size_t(size))) return out;
    const bool is_signed = type == 1 || type == 3 || type == 5 || type == 11;
    for (int b = size - 1; b >= 0; --b) v = (v << 8) | raw[b];  // GGUF is little-endian
    if (is_signed && size < 8 && (raw[size - 1] & 0x80)) v -= int64_t(1) << (8 * size);
    static const std::string kKey = ".nextn_predict_layers";
    if (type != 6 && type != 12 && key.size() > kKey.size() && key.ends_with(kKey))
      layers[key.substr(0, key.size() - kKey.size())] = v;
    else if (type == 7 && key == "dflash.has_markov_context")
      has_markov = v != 0;
    else if (key == "general.alignment" && type != 6 && type != 12)
      alignment = uint64_t(v);
  }
  out.valid = true;
  if (metadata_end) *metadata_end = r.consumed();
  out.tensors = tensors;
  // The tensor infos (name, dimensions, type, offset), where the header holds them all: the first one's name, and
  // where the data starts (past them, at the alignment).
  bool infos = version > 1 && alignment > 0 && alignment <= (uint64_t(1) << 20);
  for (uint64_t i = 0; infos && i < tensors; ++i) {
    std::string name;
    uint32_t dims = 0;
    infos = text(i == 0 ? &name : nullptr) && r.get(&dims) && dims <= 8 && r.skip(uint64_t(dims) * 8 + 4 + 8);
    if (infos && i == 0) out.first_tensor = std::move(name);
  }
  if (infos) out.data_offset = (r.consumed() + alignment - 1) / alignment * alignment;
  out.arch = arch;
  const auto it = layers.find(arch);
  out.mtp_layers = it == layers.end() || it->second < 0 ? 0 : int(std::min<int64_t>(it->second, 1 << 20));
  out.has_markov_context = arch == "dflash" && has_markov;
  return out;
}

}  // namespace

GgufPeek gguf_peek(const std::string& path, const PathAllowFn& allow_path) {
  const std::string header = gguf_header_path(path);
  if (allow_path && !allow_path(header)) return {};
  std::ifstream input(os::to_path(header), std::ios::binary);
  modelfile::HeaderReader r(input);
  return read_gguf_peek(r);
}

GgufPeek gguf_peek_prefix(std::string prefix) {
  modelfile::HeaderReader r(std::string_view(prefix.data(), prefix.size()));
  return read_gguf_peek(r);
}

uint64_t gguf_metadata_bytes(std::string_view prefix) {
  modelfile::HeaderReader r(prefix);
  uint64_t end = 0;
  return read_gguf_peek(r, &end).valid ? end : r.wanted();
}

}  // namespace flyx
