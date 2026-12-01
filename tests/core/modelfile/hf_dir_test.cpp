// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit, security, tokenizer, NVFP4 pairing, and end-to-end cpu_ref bit-identical parity tests
// for direct loading of Hugging Face .safetensors model directories via ModelFile::open.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/engine.h"
#include "core/modelfile/modelfile.h"
#include "core/modelfile/readers.h"
#include "core/modelfile/sampling.h"
#include "core/os/os.h"
#include "core/session/session.h"
#include "core/tokenizer/tokenizer.h"
#include "nlohmann/json.hpp"
#include "tests/common/check.h"
#include "tests/core/modelfile/write_flyx.h"

using namespace flyx;
using flyx::test::check;
namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr const char* kQwen2Split =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr const char* kQwen35Split =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr const char* kLlama3Split =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
constexpr const char* kMiniCpm5Numbers = R"(\p{N}{1,3})";
constexpr const char* kMiniCpm5Split =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// Encodes one raw byte into GPT-2's printable UTF-8 alphabet (code points 33..323).
std::string gpt2_byte_str(int b) {
  static const std::array<std::string, 256> kTable = []() {
    std::array<std::string, 256> t;
    int extra = 256;
    for (int i = 0; i < 256; ++i) {
      const bool keep = (i >= 0x21 && i <= 0x7E) || (i >= 0xA1 && i <= 0xAC) || (i >= 0xAE && i <= 0xFF);
      const int cp = keep ? i : extra++;
      if (cp < 0x80) {
        t[size_t(i)] = std::string(1, char(cp));
      } else {
        char buf[2] = {char(0xC0 | (cp >> 6)), char(0x80 | (cp & 0x3F))};
        t[size_t(i)] = std::string(buf, 2);
      }
    }
    return t;
  }();
  return kTable[size_t(b)];
}

std::string gpt2_encode_str(std::string_view raw) {
  std::string out;
  for (unsigned char c : raw) out += gpt2_byte_str(c);
  return out;
}

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

std::vector<uint8_t> make_bf16_bytes(size_t count, uint32_t seed, float scale = 0.05f, float bias = 0.0f) {
  std::vector<uint8_t> out(count * 2);
  uint32_t s = seed;
  for (size_t i = 0; i < count; ++i) {
    s = s * 1664525u + 1013904223u;
    const float v = bias + scale * (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f);
    const uint16_t h = f32_to_bf16(v);
    std::memcpy(out.data() + i * 2, &h, 2);
  }
  return out;
}

std::vector<uint8_t> make_f32_bytes(size_t count, uint32_t seed, float scale = 0.05f, float bias = 0.0f) {
  std::vector<uint8_t> out(count * 4);
  uint32_t s = seed;
  for (size_t i = 0; i < count; ++i) {
    s = s * 1664525u + 1013904223u;
    const float v = bias + scale * (float(int32_t(s >> 8)) / float(1 << 23) - 1.0f);
    std::memcpy(out.data() + i * 4, &v, 4);
  }
  return out;
}

std::vector<uint8_t> make_f32_scalar(float v) {
  std::vector<uint8_t> out(4);
  std::memcpy(out.data(), &v, 4);
  return out;
}

struct TensorSpec {
  std::string name;
  std::string st_dtype;  // "BF16", "F16", "F32", "U8", "F8_E4M3"
  std::vector<int64_t> shape;
  std::vector<uint8_t> bytes;
};

void write_bytes(const fs::path& p, const void* data, size_t n) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(n));
}

void write_text(const fs::path& p, const std::string& text) { write_bytes(p, text.data(), text.size()); }

void write_safetensors(const fs::path& p, const std::vector<TensorSpec>& tensors, size_t pad_header = 0) {
  json hdr = json::object();
  std::vector<uint8_t> payload;
  uint64_t at = 0;
  for (const auto& t : tensors) {
    hdr[t.name] = {{"dtype", t.st_dtype}, {"shape", t.shape}, {"data_offsets", {at, at + t.bytes.size()}}};
    payload.insert(payload.end(), t.bytes.begin(), t.bytes.end());
    at += t.bytes.size();
  }
  hdr["__metadata__"] = {{"format", "pt"}};
  std::string hs = hdr.dump() + std::string(pad_header, ' ');
  const uint64_t hlen = hs.size();
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(&hlen), 8);
  f.write(hs.data(), static_cast<std::streamsize>(hs.size()));
  if (!payload.empty())
    f.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
}

// Synthetic BPE vocabulary (272 tokens):
//   0..255   all 256 raw bytes in GPT-2 printable alphabet
//   256..265 merged words/subwords ("he", "ll", "lo", "hel", "hello", " w", "wo", "wor", "worl", "world")
//   266      "<s>"           (special)
//   267      "<|im_start|>"  (special)
//   268      "<|im_end|>"    (special)
//   269      "<|endoftext|>" (special)
//   270      "<think>"       (non-special added)
//   271      "</think>"      (non-special added)
constexpr int kVocab = 272;
constexpr int kBosId = 266;
constexpr int kImStartId = 267;
constexpr int kImEndId = 268;
constexpr int kEotId = 269;

struct SynthVocab {
  std::vector<std::string> tokens;  // length kVocab (GPT-2 encoded for normal, raw UTF-8 for added)
  std::vector<int32_t> gguf_types;  // 1=normal, 3=control(special), 4=user_defined(non-special added)
  std::vector<std::pair<std::string, std::string>> merges;
  std::vector<std::tuple<int, std::string, bool>> added;
};

SynthVocab make_synth_vocab() {
  SynthVocab v;
  v.tokens.resize(kVocab);
  v.gguf_types.resize(kVocab, 1);
  for (int b = 0; b < 256; ++b) v.tokens[size_t(b)] = gpt2_byte_str(b);
  const std::vector<std::pair<std::string, std::string>> raw_merges = {
      {"h", "e"},     {"l", "l"},      {"l", "o"},      {"he", "l"},     {"hel", "lo"},
      {" ", "w"},     {" w", "o"},     {" wo", "r"},    {" wor", "l"},   {" worl", "d"},
  };
  for (size_t i = 0; i < raw_merges.size(); ++i) {
    const std::string a = gpt2_encode_str(raw_merges[i].first);
    const std::string b = gpt2_encode_str(raw_merges[i].second);
    v.merges.emplace_back(a, b);
    v.tokens[256 + i] = a + b;
  }
  v.added = {
      {kBosId, "<s>", true},
      {kImStartId, "<|im_start|>", true},
      {kImEndId, "<|im_end|>", true},
      {kEotId, "<|endoftext|>", true},
      {270, "<think>", false},
      {271, "</think>", false},
  };
  for (const auto& [id, content, special] : v.added) {
    v.tokens[size_t(id)] = content;
    v.gguf_types[size_t(id)] = special ? 3 : 4;
  }
  return v;
}

json make_hf_tokenizer_json(const SynthVocab& v, const std::string& pre_kind = "qwen2", bool array_merges = false,
                            bool nfc = true, bool add_bos_post = false) {
  json vocab = json::object();
  for (int i = 0; i < 266; ++i) vocab[v.tokens[size_t(i)]] = i;
  json merges = json::array();
  for (const auto& [a, b] : v.merges) {
    if (array_merges) merges.push_back(json::array({a, b}));
    else merges.push_back(a + " " + b);
  }
  json added = json::array();
  for (const auto& [id, content, special] : v.added) {
    added.push_back({{"id", id},
                     {"content", content},
                     {"single_word", false},
                     {"lstrip", false},
                     {"rstrip", false},
                     {"normalized", false},
                     {"special", special}});
  }
  json pre_steps = json::array();
  if (pre_kind == "minicpm5") {
    pre_steps.push_back({{"type", "Split"}, {"pattern", {{"Regex", kMiniCpm5Numbers}}}, {"behavior", "Isolated"}, {"invert", false}});
    pre_steps.push_back({{"type", "Split"}, {"pattern", {{"Regex", kMiniCpm5Split}}}, {"behavior", "Isolated"}, {"invert", false}});
  } else {
    const char* rx = pre_kind == "qwen35" ? kQwen35Split : pre_kind == "llama3" ? kLlama3Split : kQwen2Split;
    pre_steps.push_back({{"type", "Split"}, {"pattern", {{"Regex", rx}}}, {"behavior", "Isolated"}, {"invert", false}});
  }
  pre_steps.push_back({{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", false}, {"use_regex", false}});

  json post = nullptr;
  if (add_bos_post) {
    post = {{"type", "Sequence"},
            {"processors",
             json::array({{{"type", "TemplateProcessing"},
                           {"single", json::array({{{"SpecialToken", {{"id", "<s>"}, {"type_id", 0}}}},
                                                   {{"Sequence", {{"id", "A"}, {"type_id", 0}}}}})},
                           {"pair", json::array()},
                           {"special_tokens", {{"<s>", {{"id", "<s>"}, {"ids", json::array({kBosId})}, {"tokens", json::array({"<s>"})}}}}}},
                          {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", false}, {"use_regex", false}}})}};
  }
  return {{"version", "1.0"},
          {"normalizer", nfc ? json({{"type", "NFC"}}) : json(nullptr)},
          {"pre_tokenizer", {{"type", "Sequence"}, {"pretokenizers", pre_steps}}},
          {"post_processor", post},
          {"added_tokens", added},
          {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", merges}}}};
}

// Minimal GGUF v3 binary writer for exact parity tests (BF16 / F32 tensors).
struct GgufWriter {
  std::vector<uint8_t> buf;

  template <class T>
  void put(T v) {
    const size_t at = buf.size();
    buf.resize(at + sizeof(T));
    std::memcpy(buf.data() + at, &v, sizeof(T));
  }
  void put_str(std::string_view s) {
    put<uint64_t>(s.size());
    buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(s.data()),
               reinterpret_cast<const uint8_t*>(s.data() + s.size()));
  }
  void kv_str(std::string_view k, std::string_view v) {
    put_str(k);
    put<uint32_t>(8);
    put_str(v);
  }
  void kv_u32(std::string_view k, uint32_t v) {
    put_str(k);
    put<uint32_t>(4);
    put<uint32_t>(v);
  }
  void kv_f32(std::string_view k, float v) {
    put_str(k);
    put<uint32_t>(6);
    put<float>(v);
  }
  void kv_bool(std::string_view k, bool v) {
    put_str(k);
    put<uint32_t>(7);
    put<uint8_t>(v ? 1 : 0);
  }
  void kv_str_arr(std::string_view k, const std::vector<std::string>& arr) {
    put_str(k);
    put<uint32_t>(9);
    put<uint32_t>(8);
    put<uint64_t>(arr.size());
    for (const auto& s : arr) put_str(s);
  }
  void kv_i32_arr(std::string_view k, const std::vector<int32_t>& arr) {
    put_str(k);
    put<uint32_t>(9);
    put<uint32_t>(5);
    put<uint64_t>(arr.size());
    for (int32_t x : arr) put<int32_t>(x);
  }
};

uint32_t ggml_type_of(const std::string& st_dtype) {
  if (st_dtype == "F32") return 0;
  if (st_dtype == "F16") return 1;
  return 30;  // BF16
}

struct TinyQwen3 {
  int layers = 2;
  int hidden = 32;
  int inter = 64;
  int n_heads = 4;
  int n_kv = 2;
  int head_dim = 8;
  double rope_theta = 1000000.0;
  double eps = 1e-6;
  bool tie_embed = false;
  std::vector<TensorSpec> hf_tensors;
  std::vector<std::pair<std::string, TensorSpec>> gguf_tensors;  // gguf_name -> same bytes & shape
};

TinyQwen3 make_tiny_qwen3(bool tie_embed = false) {
  TinyQwen3 m;
  m.tie_embed = tie_embed;
  uint32_t seed = 42;
  auto add = [&](const std::string& hf_name, const std::string& gguf_name, const std::string& dtype,
                 std::vector<int64_t> shape, float scale = 0.05f, float bias = 0.0f) {
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    auto bytes = dtype == "F32" ? make_f32_bytes(n, seed++, scale, bias) : make_bf16_bytes(n, seed++, scale, bias);
    m.hf_tensors.push_back({hf_name, dtype, shape, bytes});
    m.gguf_tensors.push_back({gguf_name, {gguf_name, dtype, shape, bytes}});
  };
  add("model.embed_tokens.weight", "token_embd.weight", "BF16", {kVocab, m.hidden});
  add("model.norm.weight", "output_norm.weight", "F32", {m.hidden}, 0.02f, 1.0f);
  if (!tie_embed) add("lm_head.weight", "output.weight", "BF16", {kVocab, m.hidden});
  for (int l = 0; l < m.layers; ++l) {
    const std::string hp = "model.layers." + std::to_string(l) + ".";
    const std::string gp = "blk." + std::to_string(l) + ".";
    add(hp + "input_layernorm.weight", gp + "attn_norm.weight", "F32", {m.hidden}, 0.02f, 1.0f);
    add(hp + "post_attention_layernorm.weight", gp + "ffn_norm.weight", "F32", {m.hidden}, 0.02f, 1.0f);
    add(hp + "self_attn.q_proj.weight", gp + "attn_q.weight", "BF16", {m.n_heads * m.head_dim, m.hidden});
    add(hp + "self_attn.k_proj.weight", gp + "attn_k.weight", "BF16", {m.n_kv * m.head_dim, m.hidden});
    add(hp + "self_attn.v_proj.weight", gp + "attn_v.weight", "BF16", {m.n_kv * m.head_dim, m.hidden});
    add(hp + "self_attn.o_proj.weight", gp + "attn_output.weight", "BF16", {m.hidden, m.n_heads * m.head_dim});
    add(hp + "self_attn.q_norm.weight", gp + "attn_q_norm.weight", "F32", {m.head_dim}, 0.02f, 1.0f);
    add(hp + "self_attn.k_norm.weight", gp + "attn_k_norm.weight", "F32", {m.head_dim}, 0.02f, 1.0f);
    add(hp + "mlp.gate_proj.weight", gp + "ffn_gate.weight", "BF16", {m.inter, m.hidden});
    add(hp + "mlp.up_proj.weight", gp + "ffn_up.weight", "BF16", {m.inter, m.hidden});
    add(hp + "mlp.down_proj.weight", gp + "ffn_down.weight", "BF16", {m.hidden, m.inter});
  }
  return m;
}

json make_qwen3_config(const TinyQwen3& m) {
  return {{"model_type", "qwen3"},
          {"architectures", {"Qwen3ForCausalLM"}},
          {"hidden_size", m.hidden},
          {"num_hidden_layers", m.layers},
          {"vocab_size", kVocab},
          {"intermediate_size", m.inter},
          {"num_attention_heads", m.n_heads},
          {"num_key_value_heads", m.n_kv},
          {"head_dim", m.head_dim},
          {"rope_theta", m.rope_theta},
          {"rms_norm_eps", m.eps},
          {"hidden_act", "silu"},
          {"tie_word_embeddings", m.tie_embed},
          {"max_position_embeddings", 2048},
          {"eos_token_id", kImEndId}};
}

void write_qwen3_gguf(const fs::path& path, const TinyQwen3& m, const SynthVocab& v, const std::string& chat_tmpl) {
  GgufWriter w;
  w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
  w.put<uint32_t>(3);
  w.put<uint64_t>(m.gguf_tensors.size());
  w.put<uint64_t>(21);  // exact kv count below

  w.kv_str("general.architecture", "qwen3");
  w.kv_u32("general.alignment", 32);
  w.kv_u32("qwen3.block_count", uint32_t(m.layers));
  w.kv_u32("qwen3.embedding_length", uint32_t(m.hidden));
  w.kv_u32("qwen3.feed_forward_length", uint32_t(m.inter));
  w.kv_u32("qwen3.attention.head_count", uint32_t(m.n_heads));
  w.kv_u32("qwen3.attention.head_count_kv", uint32_t(m.n_kv));
  w.kv_u32("qwen3.attention.key_length", uint32_t(m.head_dim));
  w.kv_u32("qwen3.attention.value_length", uint32_t(m.head_dim));
  w.kv_u32("qwen3.context_length", 2048);
  w.kv_f32("qwen3.rope.freq_base", float(m.rope_theta));
  w.kv_f32("qwen3.attention.layer_norm_rms_epsilon", float(m.eps));
  w.kv_str("tokenizer.ggml.model", "gpt2");
  w.kv_str("tokenizer.ggml.pre", "qwen2");
  w.kv_bool("tokenizer.ggml.normalizer.nfc", true);
  w.kv_str_arr("tokenizer.ggml.tokens", v.tokens);
  w.kv_i32_arr("tokenizer.ggml.token_type", v.gguf_types);
  std::vector<std::string> merge_strs;
  for (const auto& [a, b] : v.merges) merge_strs.push_back(a + " " + b);
  w.kv_str_arr("tokenizer.ggml.merges", merge_strs);
  w.kv_u32("tokenizer.ggml.eos_token_id", uint32_t(kImEndId));
  w.kv_u32("tokenizer.ggml.bos_token_id", uint32_t(kBosId));
  w.kv_str("tokenizer.chat_template", chat_tmpl);

  uint64_t offset = 0;
  for (const auto& [gname, t] : m.gguf_tensors) {
    w.put_str(gname);
    w.put<uint32_t>(uint32_t(t.shape.size()));
    // GGUF stores dims reversed (innermost / column dim first).
    for (size_t i = t.shape.size(); i-- > 0;) w.put<uint64_t>(uint64_t(t.shape[i]));
    w.put<uint32_t>(ggml_type_of(t.st_dtype));
    w.put<uint64_t>(offset);
    offset = ((offset + t.bytes.size() + 31) / 32) * 32;
  }
  while (w.buf.size() % 32 != 0) w.buf.push_back(0);
  for (const auto& [gname, t] : m.gguf_tensors) {
    w.buf.insert(w.buf.end(), t.bytes.begin(), t.bytes.end());
    while (w.buf.size() % 32 != 0) w.buf.push_back(0);
  }
  write_bytes(path, w.buf.data(), w.buf.size());
}

void write_hf_common_files(const fs::path& dir, const json& cfg, const SynthVocab& v, const std::string& chat_tmpl,
                           const std::string& pre_kind = "qwen2", bool array_merges = false, bool nfc = true,
                           bool add_bos_post = false, bool template_in_file = true) {
  fs::create_directories(dir);
  write_text(dir / "config.json", cfg.dump(2));
  write_text(dir / "tokenizer.json", make_hf_tokenizer_json(v, pre_kind, array_merges, nfc, add_bos_post).dump());
  json tok_cfg = {{"bos_token", "<s>"}, {"eos_token", "<|im_end|>"}};
  if (!template_in_file && !chat_tmpl.empty()) tok_cfg["chat_template"] = chat_tmpl;
  write_text(dir / "tokenizer_config.json", tok_cfg.dump(2));
  if (template_in_file && !chat_tmpl.empty()) write_text(dir / "chat_template.jinja", chat_tmpl);
  write_text(dir / "generation_config.json",
             json({{"eos_token_id", {kImEndId, kEotId}}, {"max_new_tokens", 128}, {"temperature", 0.6}, {"top_p", 0.95}})
                 .dump(2));
}

struct Trace {
  std::vector<int32_t> tokens;
  std::vector<float> logits;
};

bool run_cpu_ref_trace(const std::string& model_path, const std::vector<int32_t>& prompt, int decode_steps, Trace* out,
                       std::string* err) {
  EngineOptions opt;
  opt.backend = "cpu_ref";
  opt.max_ctx = 128;
  Engine engine;
  if (!engine.load(model_path, opt, err)) return false;
  Session session(&engine);
  if (!session.init(err)) return false;
  const auto* api = engine.api();
  const int vocab = engine.model().desc().vocab;
  flyx_gen_params g{};
  g.temperature = 0.0f;
  g.top_p = 1.0f;
  g.seed = 7;

  if (api->prefill(engine.prefill_plan(), session.seq(), prompt.data(), int(prompt.size()), &g) != 0)
    return *err = api->last_error(), false;
  flyx_round_result r{};
  if (api->read(session.seq(), &r) != 0) return *err = api->last_error(), false;
  out->tokens.clear();
  out->logits.clear();
  out->tokens.push_back(r.tokens[0]);
  out->logits.resize(size_t(vocab));
  if (api->logits(session.seq(), 0, out->logits.data()) != 0) return *err = api->last_error(), false;

  auto* plain = engine.round_plan(0);
  for (int s = 0; s < decode_steps; ++s) {
    if (api->launch(plain, session.seq(), &g) != 0) return *err = api->last_error(), false;
    if (api->read(session.seq(), &r) != 0) return *err = api->last_error(), false;
    out->tokens.push_back(r.tokens[0]);
    const size_t at = out->logits.size();
    out->logits.resize(at + size_t(vocab));
    if (api->logits(session.seq(), 0, out->logits.data() + at) != 0) return *err = api->last_error(), false;
  }
  return true;
}

bool same_trace_bits(const Trace& a, const Trace& b) {
  return a.tokens == b.tokens && a.logits.size() == b.logits.size() &&
         std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)) == 0;
}

// Writes a native .flyx file from canonical tensors, header metadata, and tokenizer blobs copied from a ModelFile.
void write_canonical_flyx(const fs::path& out_path, const json& base_header, const std::vector<TensorSpec>& tensors,
                          const ModelFile& tok_src) {
  json h = base_header;
  h["tensors"] = json::object();
  h["blobs"] = json::object();
  std::string data;
  auto align256 = [&]() {
    while (data.size() % 256 != 0) data.push_back('\0');
  };
  for (const auto& t : tensors) {
    align256();
    const uint64_t off = data.size();
    data.append(reinterpret_cast<const char*>(t.bytes.data()), t.bytes.size());
    std::string dt = t.st_dtype;
    if (dt == "BF16") dt = "bf16";
    else if (dt == "F16") dt = "f16";
    else if (dt == "F32") dt = "f32";
    else if (dt == "F8_E4M3") dt = "f8e4m3";
    else if (dt == "NVFP4") dt = "nvfp4";
    h["tensors"][t.name] = {{"dtype", dt}, {"shape", t.shape}, {"offset", off}, {"nbytes", t.bytes.size()}};
  }
  for (const char* bname : {"tokenizer.vocab", "tokenizer.merges", "tokenizer.added", "chat_template.jinja"}) {
    const std::string_view bv = tok_src.blob(bname);
    if (bv.empty()) continue;
    align256();
    const uint64_t off = data.size();
    data.append(bv.data(), bv.size());
    h["blobs"][bname] = {{"offset", off}, {"nbytes", bv.size()}};
  }
  flyx::testing::write_file(out_path.string(), flyx::testing::flyx_file(h.dump(), data));
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const fs::path root = fs::temp_directory_path() / ("flyx_hf_dir_test_" + std::to_string(stamp));
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root);

  const SynthVocab vocab = make_synth_vocab();
  const std::string chat_tmpl = "{{ bos_token }}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}";

  // ---------------------------------------------------------------------------
  // 1. End-to-End cpu_ref bit-identical parity: GGUF vs single-file HF dir vs 2-shard HF dir (Qwen3)
  // ---------------------------------------------------------------------------
  {
    const TinyQwen3 m = make_tiny_qwen3(/*tie_embed=*/false);
    const fs::path gguf_path = root / "tiny_qwen3.gguf";
    const fs::path hf_single = root / "hf_qwen3_single";
    const fs::path hf_sharded = root / "hf_qwen3_sharded";

    write_qwen3_gguf(gguf_path, m, vocab, chat_tmpl);
    write_hf_common_files(hf_single, make_qwen3_config(m), vocab, chat_tmpl, "qwen2", /*array_merges=*/false);
    write_safetensors(hf_single / "model.safetensors", m.hf_tensors);

    // 2-shard directory with model.safetensors.index.json and array-format BPE merges (tokenizers >= 0.20).
    write_hf_common_files(hf_sharded, make_qwen3_config(m), vocab, chat_tmpl, "qwen2", /*array_merges=*/true);
    const size_t split = m.hf_tensors.size() / 2;
    std::vector<TensorSpec> s1(m.hf_tensors.begin(), m.hf_tensors.begin() + ptrdiff_t(split));
    std::vector<TensorSpec> s2(m.hf_tensors.begin() + ptrdiff_t(split), m.hf_tensors.end());
    write_safetensors(hf_sharded / "model-00001-of-00002.safetensors", s1);
    write_safetensors(hf_sharded / "model-00002-of-00002.safetensors", s2);
    json wm = json::object();
    for (const auto& t : s1) wm[t.name] = "model-00001-of-00002.safetensors";
    for (const auto& t : s2) wm[t.name] = "model-00002-of-00002.safetensors";
    write_text(hf_sharded / "model.safetensors.index.json", json({{"metadata", {{"total_size", 0}}}, {"weight_map", wm}}).dump(2));

    ModelFile f_gguf, f_single, f_sharded;
    std::string err;
    check(f_gguf.open(gguf_path.string(), &err), "open synthetic Qwen3 GGUF: " + err);
    check(f_single.open(hf_single.string(), &err), "open single-file HF Qwen3 dir: " + err);
    check(f_sharded.open(hf_sharded.string(), &err), "open 2-shard HF Qwen3 dir: " + err);

    check(f_single.arch() == "qwen3" && f_sharded.arch() == "qwen3", "arch mapped to qwen3");
    check(f_single.own_paths().size() == 1 && f_sharded.own_paths().size() == 2, "mapped shard count (1 vs 2)");
    check(f_single.header()["source"]["format"] == "safetensors" && f_sharded.header()["source"]["shards"] == 2,
          "source metadata records safetensors format and shard count");
    check(f_single.max_new_tokens() == 128, "generation_config.json max_new_tokens read");
    const ModelSampling ms = read_model_sampling(f_single.header());
    check(ms.generation.temperature.has_value() && std::abs(*ms.generation.temperature - 0.6f) < 1e-5f &&
              ms.generation.top_p.has_value() && std::abs(*ms.generation.top_p - 0.95f) < 1e-5f,
          "generation_config.json sampling defaults read");

    // Byte-exact tensor verification (single & sharded) plus read_at callback check.
    const flyx_tensor_view* tv1 = f_single.tensor("target.L1.mlp.down");
    const flyx_tensor_view* tv2 = f_sharded.tensor("target.L1.mlp.down");
    const flyx_tensor_view* tvg = f_gguf.tensor("blk.1.ffn_down.weight");
    check(tv1 && tv2 && tvg && tv1->nbytes == tvg->nbytes && tv2->nbytes == tvg->nbytes &&
              std::memcmp(tv1->data, tvg->data, size_t(tvg->nbytes)) == 0 &&
              std::memcmp(tv2->data, tvg->data, size_t(tvg->nbytes)) == 0,
          "single and 2-shard tensors match GGUF byte-for-byte");
    if (tv2 && tv2->read_at && tv2->file) {
      std::vector<uint8_t> via_read_at(size_t(tv2->nbytes));
      check(tv2->read_at(tv2->file, tv2->file_offset, via_read_at.data(), via_read_at.size()) == 0 &&
                std::memcmp(via_read_at.data(), tv2->data, via_read_at.size()) == 0,
            "sharded tensor read_at callback reads identical bytes");
    }

    // Tokenizer parity: blobs & encode/decode across GGUF, string-merge HF, and array-merge HF.
    for (const char* bname : {"tokenizer.vocab", "tokenizer.merges", "chat_template.jinja"}) {
      check(!f_gguf.blob(bname).empty() && f_single.blob(bname) == f_gguf.blob(bname) &&
                f_sharded.blob(bname) == f_gguf.blob(bname),
            std::string("HF tokenizer blob matches GGUF byte-for-byte: ") + bname);
    }
    Tokenizer tg, ts, th;
    check(tg.load(f_gguf, &err) && ts.load(f_single, &err) && th.load(f_sharded, &err),
          "load tokenizers from GGUF, single HF, and sharded HF: " + err);
    for (const std::string& sample : {"hello world! 2026", "<|im_start|>user\nhello world<|im_end|>\n<think>hi</think>",
                                      "e\xcc\x81 world\n<|endoftext|>"}) {
      const auto eg = tg.encode(sample), es = ts.encode(sample), eh = th.encode(sample);
      check(eg == es && eg == eh, "encode parity vs GGUF: " + sample.substr(0, 20));
      check(ts.decode(es) == tg.decode(eg), "decode parity vs GGUF");
      const std::vector<TextSpan> no_literal;
      check(tg.encode(sample, &no_literal) == ts.encode(sample, &no_literal),
            "client-text special token isolation parity vs GGUF");
    }
    check(ts.added_id("<|im_end|>") == kImEndId && ts.special(kImEndId) && !ts.special(270),
          "special vs non-special added token flags match");

    // E2E cpu_ref bit-identical logits & generated tokens across GGUF, single HF, and 2-shard HF!
    const std::vector<int32_t> prompt = ts.encode("<|im_start|>user\nhello world<|im_end|>");
    Trace tr_gguf, tr_single, tr_sharded;
    check(run_cpu_ref_trace(gguf_path.string(), prompt, 8, &tr_gguf, &err), "cpu_ref on Qwen3 GGUF: " + err);
    check(run_cpu_ref_trace(hf_single.string(), prompt, 8, &tr_single, &err), "cpu_ref on single HF Qwen3: " + err);
    check(run_cpu_ref_trace(hf_sharded.string(), prompt, 8, &tr_sharded, &err), "cpu_ref on 2-shard HF Qwen3: " + err);
    check(same_trace_bits(tr_gguf, tr_single), "E2E cpu_ref single HF Qwen3 logits & tokens bit-identical to GGUF");
    check(same_trace_bits(tr_gguf, tr_sharded), "E2E cpu_ref 2-shard HF Qwen3 logits & tokens bit-identical to GGUF");
  }

  // ---------------------------------------------------------------------------
  // 2. Tokenizer variants: Llama 3 pre-tokenizer, MiniCPM5 prefix_ids, list chat_template, F16 & tied Llama / bias-free Qwen2
  // ---------------------------------------------------------------------------
  {
    auto build_llama_like = [&](const std::string& name, const std::string& model_type, const std::string& pre_kind,
                                bool add_bos_post, bool tie_embed, const std::string& weight_dtype) -> fs::path {
      const fs::path d = root / name;
      const int H = 32, I = 64, nh = 4, nkv = 2, hd = 8;
      json cfg = {{"model_type", model_type},
                  {"hidden_size", H},
                  {"num_hidden_layers", 1},
                  {"vocab_size", kVocab},
                  {"intermediate_size", I},
                  {"num_attention_heads", nh},
                  {"num_key_value_heads", nkv},
                  {"head_dim", hd},
                  {"rope_theta", 500000.0},
                  {"rms_norm_eps", 1e-5},
                  {"hidden_act", "silu"},
                  {"tie_word_embeddings", tie_embed}};
      write_hf_common_files(d, cfg, vocab, "", pre_kind, /*array_merges=*/true, /*nfc=*/false, add_bos_post,
                            /*template_in_file=*/false);
      // List-format chat_template and object-format bos/eos tokens in tokenizer_config.json.
      write_text(d / "tokenizer_config.json",
                 json({{"bos_token", {{"content", "<s>"}}},
                       {"eos_token", {{"content", "<|im_end|>"}}},
                       {"chat_template",
                        json::array({{{"name", "alt"}, {"template", "ALT"}}, {{"name", "default"}, {"template", chat_tmpl}}})}})
                     .dump(2));
      uint32_t s = 99;
      auto mk = [&](size_t n) { return weight_dtype == "F16" ? make_bf16_bytes(n, s++, 0.01f) : make_bf16_bytes(n, s++, 0.05f); };
      std::vector<TensorSpec> ts = {
          {"model.embed_tokens.weight", weight_dtype, {kVocab, H}, mk(size_t(kVocab * H))},
          {"model.norm.weight", "F32", {H}, make_f32_bytes(H, s++, 0.01f, 1.0f)},
          {"model.layers.0.input_layernorm.weight", "F32", {H}, make_f32_bytes(H, s++, 0.01f, 1.0f)},
          {"model.layers.0.post_attention_layernorm.weight", "F32", {H}, make_f32_bytes(H, s++, 0.01f, 1.0f)},
          {"model.layers.0.self_attn.q_proj.weight", weight_dtype, {nh * hd, H}, mk(size_t(nh * hd * H))},
          {"model.layers.0.self_attn.k_proj.weight", weight_dtype, {nkv * hd, H}, mk(size_t(nkv * hd * H))},
          {"model.layers.0.self_attn.v_proj.weight", weight_dtype, {nkv * hd, H}, mk(size_t(nkv * hd * H))},
          {"model.layers.0.self_attn.o_proj.weight", weight_dtype, {H, nh * hd}, mk(size_t(H * nh * hd))},
          {"model.layers.0.mlp.gate_proj.weight", weight_dtype, {I, H}, mk(size_t(I * H))},
          {"model.layers.0.mlp.up_proj.weight", weight_dtype, {I, H}, mk(size_t(I * H))},
          {"model.layers.0.mlp.down_proj.weight", weight_dtype, {H, I}, mk(size_t(H * I))},
      };
      if (!tie_embed) ts.push_back({"lm_head.weight", weight_dtype, {kVocab, H}, mk(size_t(kVocab * H))});
      write_safetensors(d / "weights-00001.safetensors", ts);  // fallback *.safetensors scan
      return d;
    };

    const fs::path llama_dir = build_llama_like("hf_llama3", "llama", "llama3", /*add_bos_post=*/true, /*tie=*/true, "F16");
    const fs::path qwen2_dir = build_llama_like("hf_qwen2_nobias", "qwen2", "minicpm5", /*add_bos_post=*/true, /*tie=*/false, "BF16");

    ModelFile fl, fq2;
    std::string err;
    check(fl.open(llama_dir.string(), &err), "open Llama3 F16 tied HF dir: " + err);
    check(fl.arch() == "llama" && fl.tensor("target.lm_head") == nullptr && fl.blob("chat_template.jinja") == chat_tmpl &&
              fl.header()["chat"]["bos_token"] == "<s>" && fl.header()["chat"]["eos_token"] == "<|im_end|>",
          "Llama3 tied F16 metadata, list chat_template default, and bos/eos token objects");
    Tokenizer tl;
    check(tl.load(fl, &err), "load Llama3 tokenizer: " + err);
    check(Tokenizer::pretokenize("202612", Pretokenizer::kLlama3) == std::vector<std::string>({"202", "612"}),
          "Llama3 pretokenizer splits digits in runs of 1..3");
    check(tl.prefix() == std::vector<int32_t>({kBosId}) && tl.encode_prompt("hi")[0] == kBosId,
          "TemplateProcessing post_processor populates prefix_ids");

    check(fq2.open(qwen2_dir.string(), &err), "open bias-free Qwen2 HF dir: " + err);
    check(fq2.arch() == "llama" && fq2.tensor("target.lm_head") != nullptr, "bias-free Qwen2 loads as llama arch");
    // Verify cpu_ref executes the tied Llama3 model cleanly too.
    Trace tr_llama;
    check(run_cpu_ref_trace(llama_dir.string(), {kBosId, 'h', 'i'}, 3, &tr_llama, &err),
          "cpu_ref runs F16 tied Llama3 HF dir: " + err);
  }

  // ---------------------------------------------------------------------------
  // 3. ModelOpt NVFP4 & compressed-tensors NVFP4 pairing + exact parity vs native .flyx on cpu_ref
  // ---------------------------------------------------------------------------
  {
    const int H = 32, I = 64, nh = 4, nkv = 2, hd = 8;
    const fs::path hf_mo = root / "hf_qwen3_nvfp4_modelopt";
    const fs::path hf_mo_inferred = root / "hf_qwen3_nvfp4_inferred";
    const fs::path hf_ct = root / "hf_qwen3_nvfp4_ct";
    const fs::path native_flyx = root / "tiny_qwen3_nvfp4.flyx";

    json base_cfg = {{"model_type", "qwen3"},
                     {"hidden_size", H},
                     {"num_hidden_layers", 1},
                     {"vocab_size", kVocab},
                     {"intermediate_size", I},
                     {"num_attention_heads", nh},
                     {"num_key_value_heads", nkv},
                     {"head_dim", hd},
                     {"rope_theta", 1000000.0},
                     {"rms_norm_eps", 1e-6},
                     {"tie_word_embeddings", false},
                     {"eos_token_id", kImEndId}};

    std::vector<TensorSpec> mo_ts, ct_ts, flyx_ts;
    uint32_t s = 777;
    auto add_plain = [&](const std::string& hf_n, const std::string& canon_n, const std::string& dt,
                         std::vector<int64_t> sh, float sc = 0.05f, float bias = 0.0f) {
      size_t n = 1;
      for (int64_t d : sh) n *= size_t(d);
      auto b = dt == "F32" ? make_f32_bytes(n, s++, sc, bias) : make_bf16_bytes(n, s++, sc, bias);
      mo_ts.push_back({hf_n, dt, sh, b});
      ct_ts.push_back({hf_n, dt, sh, b});
      flyx_ts.push_back({canon_n, dt, sh, b});
    };
    auto add_nvfp4 = [&](const std::string& hf_base, const std::string& canon_n, int64_t N, int64_t K, float scale2) {
      std::vector<uint8_t> packed(size_t(N * (K / 2)));
      for (size_t i = 0; i < packed.size(); ++i) packed[i] = uint8_t((s++ * 37u + i) & 0xFFu);
      std::vector<uint8_t> sc(size_t(N * (K / 16)));
      for (size_t i = 0; i < sc.size(); ++i) sc[i] = uint8_t(0x38 + (i % 8));  // valid positive finite F8_E4M3 values
      const auto s2_bytes = make_f32_scalar(scale2);
      const auto gs_bytes = make_f32_scalar(float(1.0 / double(scale2)));
      const auto in_bytes = make_f32_scalar(0.25f);

      mo_ts.push_back({hf_base + ".weight", "U8", {N, K / 2}, packed});
      mo_ts.push_back({hf_base + ".weight_scale", "F8_E4M3", {N, K / 16}, sc});
      mo_ts.push_back({hf_base + ".weight_scale_2", "F32", {}, s2_bytes});  // 0D scalar as ModelOpt often writes
      mo_ts.push_back({hf_base + ".input_scale", "F32", {}, in_bytes});

      ct_ts.push_back({hf_base + ".weight_packed", "U8", {N, K / 2}, packed});
      ct_ts.push_back({hf_base + ".weight_scale", "F8_E4M3", {N, K / 16}, sc});
      ct_ts.push_back({hf_base + ".weight_global_scale", "F32", {1}, gs_bytes});
      ct_ts.push_back({hf_base + ".input_global_scale", "F32", {1}, in_bytes});

      flyx_ts.push_back({canon_n, "NVFP4", {N, K}, packed});
      flyx_ts.push_back({canon_n + ".scale", "F8_E4M3", {N, K / 16}, sc});
      flyx_ts.push_back({canon_n + ".scale2", "F32", {1}, s2_bytes});
    };

    add_plain("model.embed_tokens.weight", "target.embed", "BF16", {kVocab, H});
    add_plain("model.norm.weight", "target.norm", "F32", {H}, 0.02f, 1.0f);
    add_plain("lm_head.weight", "target.lm_head", "BF16", {kVocab, H});
    add_plain("model.layers.0.input_layernorm.weight", "target.L0.in_norm", "F32", {H}, 0.02f, 1.0f);
    add_plain("model.layers.0.post_attention_layernorm.weight", "target.L0.post_norm", "F32", {H}, 0.02f, 1.0f);
    add_plain("model.layers.0.self_attn.q_norm.weight", "target.L0.attn.q_norm", "F32", {hd}, 0.02f, 1.0f);
    add_plain("model.layers.0.self_attn.k_norm.weight", "target.L0.attn.k_norm", "F32", {hd}, 0.02f, 1.0f);
    // Powers of 2 for scale2 ensure 1.0 / (1.0 / scale2) is bit-identical in float32 for CT parity!
    add_nvfp4("model.layers.0.self_attn.q_proj", "target.L0.attn.q", nh * hd, H, 0.015625f);
    add_nvfp4("model.layers.0.self_attn.k_proj", "target.L0.attn.k", nkv * hd, H, 0.03125f);
    add_nvfp4("model.layers.0.self_attn.v_proj", "target.L0.attn.v", nkv * hd, H, 0.0078125f);
    add_nvfp4("model.layers.0.self_attn.o_proj", "target.L0.attn.o", H, nh * hd, 0.015625f);
    add_nvfp4("model.layers.0.mlp.gate_proj", "target.L0.mlp.gate", I, H, 0.03125f);
    add_nvfp4("model.layers.0.mlp.up_proj", "target.L0.mlp.up", I, H, 0.015625f);
    add_nvfp4("model.layers.0.mlp.down_proj", "target.L0.mlp.down", H, I, 0.0078125f);

    // (a) ModelOpt with hf_quant_config.json
    write_hf_common_files(hf_mo, base_cfg, vocab, chat_tmpl);
    write_text(hf_mo / "hf_quant_config.json",
               json({{"producer", {{"name", "modelopt"}}}, {"quantization", {{"quant_algo", "NVFP4"}}}}).dump(2));
    write_safetensors(hf_mo / "model.safetensors", mo_ts);

    // (b) ModelOpt inferred directly from triplets (no hf_quant_config.json)
    write_hf_common_files(hf_mo_inferred, base_cfg, vocab, chat_tmpl);
    write_safetensors(hf_mo_inferred / "model.safetensors", mo_ts);

    // (c) compressed-tensors nvfp4-pack-quantized
    json ct_cfg = base_cfg;
    ct_cfg["quantization_config"] = {
        {"quant_method", "compressed-tensors"},
        {"format", "nvfp4-pack-quantized"},
        {"config_groups",
         {{"group_0",
           {{"weights", {{"num_bits", 4}, {"type", "float"}, {"group_size", 16}}},
            {"input_activations", {{"num_bits", 4}, {"type", "float"}, {"group_size", 16}}}}}}}};
    write_hf_common_files(hf_ct, ct_cfg, vocab, chat_tmpl);
    write_safetensors(hf_ct / "model.safetensors", ct_ts);

    ModelFile f_mo, f_inf, f_ct;
    std::string err;
    check(f_mo.open(hf_mo.string(), &err), "open ModelOpt NVFP4 HF dir: " + err);
    check(f_inf.open(hf_mo_inferred.string(), &err), "open inferred ModelOpt NVFP4 HF dir: " + err);
    check(f_ct.open(hf_ct.string(), &err), "open compressed-tensors NVFP4 HF dir: " + err);

    // Write native .flyx using the exact header & tokenizer blobs.
    write_canonical_flyx(native_flyx, f_mo.header(), flyx_ts, f_mo);
    ModelFile f_native;
    check(f_native.open(native_flyx.string(), &err), "open native NVFP4 .flyx: " + err);

    for (const std::string& wname : {"target.L0.attn.q", "target.L0.mlp.down"}) {
      const auto* wn = f_native.tensor(wname);
      const auto* wm = f_mo.tensor(wname);
      const auto* wc = f_ct.tensor(wname);
      const auto* sn = f_native.tensor(wname + ".scale");
      const auto* sm = f_mo.tensor(wname + ".scale");
      const auto* s2n = f_native.tensor(wname + ".scale2");
      const auto* s2m = f_mo.tensor(wname + ".scale2");
      const auto* s2c = f_ct.tensor(wname + ".scale2");
      check(wn && wm && wc && wm->dtype == FLYX_DT_NVFP4 && wm->ndim == 2 && wm->shape[0] == wn->shape[0] &&
                wm->shape[1] == wn->shape[1] && wm->nbytes == wn->nbytes &&
                std::memcmp(wm->data, wn->data, size_t(wn->nbytes)) == 0 &&
                std::memcmp(wc->data, wn->data, size_t(wn->nbytes)) == 0,
            "NVFP4 paired weight metadata & bytes match native .flyx: " + wname);
      check(sn && sm && sm->dtype == FLYX_DT_F8E4M3 && sm->shape[0] == sn->shape[0] && sm->shape[1] == sn->shape[1] &&
                std::memcmp(sm->data, sn->data, size_t(sn->nbytes)) == 0,
            "NVFP4 .scale matches native .flyx: " + wname);
      check(s2n && s2m && s2c && s2m->dtype == FLYX_DT_F32 && s2m->ndim == 1 && s2m->shape[0] == 1 &&
                std::memcmp(s2m->data, s2n->data, 4) == 0 && std::memcmp(s2c->data, s2n->data, 4) == 0,
            "NVFP4 .scale2 matches native .flyx (ModelOpt & compressed-tensors): " + wname);
    }

    const std::vector<int32_t> prompt = {kImStartId, 'h', 'i', kImEndId};
    Trace tr_native, tr_mo, tr_inf, tr_ct;
    check(run_cpu_ref_trace(native_flyx.string(), prompt, 6, &tr_native, &err), "cpu_ref native NVFP4 .flyx: " + err);
    check(run_cpu_ref_trace(hf_mo.string(), prompt, 6, &tr_mo, &err), "cpu_ref ModelOpt NVFP4 HF dir: " + err);
    check(run_cpu_ref_trace(hf_mo_inferred.string(), prompt, 6, &tr_inf, &err), "cpu_ref inferred NVFP4 HF dir: " + err);
    check(run_cpu_ref_trace(hf_ct.string(), prompt, 6, &tr_ct, &err), "cpu_ref compressed-tensors NVFP4 HF dir: " + err);
    check(same_trace_bits(tr_native, tr_mo), "E2E cpu_ref ModelOpt NVFP4 HF dir bit-identical to native .flyx");
    check(same_trace_bits(tr_native, tr_inf), "E2E cpu_ref inferred NVFP4 HF dir bit-identical to native .flyx");
    check(same_trace_bits(tr_native, tr_ct), "E2E cpu_ref compressed-tensors NVFP4 HF dir bit-identical to native .flyx");
  }

  // ---------------------------------------------------------------------------
  // 4. Dense Qwen3.5 HF dir (GDN + gated Attention + VLM text_config + visual.* skip + MTP) vs native .flyx
  // ---------------------------------------------------------------------------
  {
    const int H = 32, I = 64, nh = 4, nkv = 2, hd = 8, rot = 4;
    const int nk = 2, nv = 4, dk = 8, dv = 8, conv_k = 4;
    const int C = 2 * nk * dk + nv * dv;  // 64
    const fs::path hf_q35 = root / "hf_qwen35";
    const fs::path flyx_q35 = root / "tiny_qwen35.flyx";

    json q35_cfg = {{"model_type", "qwen3_5"},
                    {"text_config",
                     {{"model_type", "qwen3_5_text"},
                      {"hidden_size", H},
                      {"num_hidden_layers", 2},
                      {"vocab_size", kVocab},
                      {"intermediate_size", I},
                      {"num_attention_heads", nh},
                      {"num_key_value_heads", nkv},
                      {"head_dim", hd},
                      {"partial_rotary_factor", 0.5},
                      {"rope_theta", 10000000.0},
                      {"rms_norm_eps", 1e-6},
                      {"tie_word_embeddings", true},
                      {"attn_output_gate", true},
                      {"layer_types", {"linear_attention", "full_attention"}},
                      {"linear_num_key_heads", nk},
                      {"linear_num_value_heads", nv},
                      {"linear_key_head_dim", dk},
                      {"linear_value_head_dim", dv},
                      {"linear_conv_kernel_dim", conv_k},
                      {"mtp_num_hidden_layers", 1},
                      {"eos_token_id", kImEndId}}}};
    write_hf_common_files(hf_q35, q35_cfg, vocab, chat_tmpl, "qwen35");

    std::vector<TensorSpec> hf_ts, flyx_ts;
    uint32_t s = 1234;
    auto add = [&](const std::string& hf_n, const std::string& canon_n, const std::string& dt, std::vector<int64_t> sh,
                   float sc = 0.04f, float bias = 0.0f) {
      size_t n = 1;
      for (int64_t d : sh) n *= size_t(d);
      auto b = dt == "F32" ? make_f32_bytes(n, s++, sc, bias) : make_bf16_bytes(n, s++, sc, bias);
      hf_ts.push_back({hf_n, dt, sh, b});
      flyx_ts.push_back({canon_n, dt, sh, b});
    };
    auto add_q_reordered = [&](const std::string& hf_n, const std::string& canon_n) {
      const int64_t rows = 2 * nh * hd;
      auto b = make_bf16_bytes(size_t(rows * H), s++, 0.04f);
      hf_ts.push_back({hf_n, "BF16", {rows, H}, b});
      // Reorder from [nh, 2, hd, H] -> [2, nh, hd, H] for native .flyx ground truth.
      std::vector<uint8_t> r(b.size());
      const size_t hb = size_t(hd * H * 2);
      const size_t half = size_t(nh) * hb;
      for (int h = 0; h < nh; ++h) {
        std::memcpy(r.data() + size_t(h) * hb, b.data() + size_t(2 * h) * hb, hb);
        std::memcpy(r.data() + half + size_t(h) * hb, b.data() + size_t(2 * h + 1) * hb, hb);
      }
      flyx_ts.push_back({canon_n, "BF16", {rows, H}, r});
    };

    const std::string p = "model.language_model.";
    add(p + "embed_tokens.weight", "target.embed", "BF16", {kVocab, H});
    add(p + "norm.weight", "target.norm", "F32", {H}, 0.02f, 0.0f);  // (1 + w) norm
    // Skipped vision tensor in VLM checkpoint
    hf_ts.push_back({"model.visual.patch_embed.weight", "BF16", {4, 4}, make_bf16_bytes(16, s++)});
    // Layer 0: GDN
    add(p + "layers.0.input_layernorm.weight", "target.L0.in_norm", "F32", {H}, 0.02f, 0.0f);
    add(p + "layers.0.post_attention_layernorm.weight", "target.L0.post_norm", "F32", {H}, 0.02f, 0.0f);
    add(p + "layers.0.linear_attn.in_proj_qkv.weight", "target.L0.gdn.qkv", "BF16", {C, H});
    add(p + "layers.0.linear_attn.in_proj_z.weight", "target.L0.gdn.z", "BF16", {nv * dv, H});
    add(p + "layers.0.linear_attn.in_proj_b.weight", "target.L0.gdn.b", "BF16", {nv, H});
    add(p + "layers.0.linear_attn.in_proj_a.weight", "target.L0.gdn.a", "BF16", {nv, H});
    {
      auto cb = make_bf16_bytes(size_t(C * conv_k), s++, 0.04f);
      hf_ts.push_back({p + "layers.0.linear_attn.conv1d.weight", "BF16", {C, 1, conv_k}, cb});
      flyx_ts.push_back({"target.L0.gdn.conv", "BF16", {C, conv_k}, cb});
    }
    add(p + "layers.0.linear_attn.A_log", "target.L0.gdn.A_log", "F32", {nv}, 0.1f, -1.0f);
    add(p + "layers.0.linear_attn.dt_bias", "target.L0.gdn.dt_bias", "F32", {nv}, 0.1f, 0.0f);
    add(p + "layers.0.linear_attn.norm.weight", "target.L0.gdn.norm", "F32", {dv}, 0.02f, 1.0f);
    add(p + "layers.0.linear_attn.out_proj.weight", "target.L0.gdn.out", "BF16", {H, nv * dv});
    add(p + "layers.0.mlp.gate_proj.weight", "target.L0.mlp.gate", "BF16", {I, H});
    add(p + "layers.0.mlp.up_proj.weight", "target.L0.mlp.up", "BF16", {I, H});
    add(p + "layers.0.mlp.down_proj.weight", "target.L0.mlp.down", "BF16", {H, I});
    // Layer 1: full attention with gated q_proj
    add(p + "layers.1.input_layernorm.weight", "target.L1.in_norm", "F32", {H}, 0.02f, 0.0f);
    add(p + "layers.1.post_attention_layernorm.weight", "target.L1.post_norm", "F32", {H}, 0.02f, 0.0f);
    add_q_reordered(p + "layers.1.self_attn.q_proj.weight", "target.L1.attn.q");
    add(p + "layers.1.self_attn.k_proj.weight", "target.L1.attn.k", "BF16", {nkv * hd, H});
    add(p + "layers.1.self_attn.v_proj.weight", "target.L1.attn.v", "BF16", {nkv * hd, H});
    add(p + "layers.1.self_attn.o_proj.weight", "target.L1.attn.o", "BF16", {H, nh * hd});
    add(p + "layers.1.self_attn.q_norm.weight", "target.L1.attn.q_norm", "F32", {hd}, 0.02f, 0.0f);
    add(p + "layers.1.self_attn.k_norm.weight", "target.L1.attn.k_norm", "F32", {hd}, 0.02f, 0.0f);
    add(p + "layers.1.mlp.gate_proj.weight", "target.L1.mlp.gate", "BF16", {I, H});
    add(p + "layers.1.mlp.up_proj.weight", "target.L1.mlp.up", "BF16", {I, H});
    add(p + "layers.1.mlp.down_proj.weight", "target.L1.mlp.down", "BF16", {H, I});
    // Embedded MTP layer
    add("mtp.fc.weight", "mtp.fc", "BF16", {H, 2 * H});
    add("mtp.pre_fc_norm_embedding.weight", "mtp.norm_emb", "F32", {H}, 0.02f, 0.0f);
    add("mtp.pre_fc_norm_hidden.weight", "mtp.norm_hidden", "F32", {H}, 0.02f, 0.0f);
    add("mtp.norm.weight", "mtp.norm", "F32", {H}, 0.02f, 0.0f);
    add("mtp.layers.0.input_layernorm.weight", "mtp.L0.in_norm", "F32", {H}, 0.02f, 0.0f);
    add("mtp.layers.0.post_attention_layernorm.weight", "mtp.L0.post_norm", "F32", {H}, 0.02f, 0.0f);
    add_q_reordered("mtp.layers.0.self_attn.q_proj.weight", "mtp.L0.attn.q");
    add("mtp.layers.0.self_attn.k_proj.weight", "mtp.L0.attn.k", "BF16", {nkv * hd, H});
    add("mtp.layers.0.self_attn.v_proj.weight", "mtp.L0.attn.v", "BF16", {nkv * hd, H});
    add("mtp.layers.0.self_attn.o_proj.weight", "mtp.L0.attn.o", "BF16", {H, nh * hd});
    add("mtp.layers.0.self_attn.q_norm.weight", "mtp.L0.attn.q_norm", "F32", {hd}, 0.02f, 0.0f);
    add("mtp.layers.0.self_attn.k_norm.weight", "mtp.L0.attn.k_norm", "F32", {hd}, 0.02f, 0.0f);
    add("mtp.layers.0.mlp.gate_proj.weight", "mtp.L0.mlp.gate", "BF16", {I, H});
    add("mtp.layers.0.mlp.up_proj.weight", "mtp.L0.mlp.up", "BF16", {I, H});
    add("mtp.layers.0.mlp.down_proj.weight", "mtp.L0.mlp.down", "BF16", {H, I});
    write_safetensors(hf_q35 / "model.safetensors", hf_ts);

    ModelFile fq35;
    std::string err;
    check(fq35.open(hf_q35.string(), &err), "open Qwen3.5 VLM+MTP HF dir: " + err);
    check(fq35.arch() == "qwen35" && fq35.header()["config"]["rot_dim"] == rot && fq35.header()["mtp"]["layers"] == 1,
          "Qwen3.5 config + MTP metadata parsed");
    const auto* conv_v = fq35.tensor("target.L0.gdn.conv");
    check(conv_v && conv_v->ndim == 2 && conv_v->shape[0] == C && conv_v->shape[1] == conv_k,
          "Qwen3.5 conv1d zero-copy squeezed [C, 1, K] -> [C, K]");
    write_canonical_flyx(flyx_q35, fq35.header(), flyx_ts, fq35);

    const std::vector<int32_t> prompt = {kImStartId, 'h', 'e', 'l', 'l', 'o', kImEndId};
    Trace tr_hf, tr_flyx;
    check(run_cpu_ref_trace(hf_q35.string(), prompt, 5, &tr_hf, &err), "cpu_ref on Qwen3.5 HF dir: " + err);
    check(run_cpu_ref_trace(flyx_q35.string(), prompt, 5, &tr_flyx, &err), "cpu_ref on Qwen3.5 .flyx: " + err);
    check(same_trace_bits(tr_hf, tr_flyx), "E2E cpu_ref Qwen3.5 HF dir bit-identical to native .flyx");
  }

  // ---------------------------------------------------------------------------
  // 5. Security, malformed safetensors, unsupported configs/quants/tokenizers, and role isolation
  // ---------------------------------------------------------------------------
  auto expect_fail = [](const fs::path& dir, const std::string& substr, const std::string& label,
                        const PathAllowFn& allow = {}, const std::vector<std::string>& shards = {}) {
    ModelFile f;
    std::string err;
    const bool ok = f.open(dir.string(), &err, allow, shards);
    check(!ok && err.find(substr) != std::string::npos, label + ": " + (ok ? "(unexpectedly opened)" : err));
  };

  const TinyQwen3 base_m = make_tiny_qwen3(/*tie_embed=*/true);
  auto make_valid_case = [&](const std::string& name, json cfg_override = json::object()) -> fs::path {
    const fs::path d = root / name;
    json cfg = make_qwen3_config(base_m);
    for (auto it = cfg_override.begin(); it != cfg_override.end(); ++it) cfg[it.key()] = it.value();
    write_hf_common_files(d, cfg, vocab, chat_tmpl);
    write_safetensors(d / "model.safetensors", base_m.hf_tensors);
    return d;
  };

  // Path traversal & absolute shard paths in model.safetensors.index.json
  for (const auto& [name, bad_rel] : std::vector<std::pair<std::string, std::string>>{
           {"sec_dotdot", "../escape.safetensors"},
           {"sec_bslash", "sub\\..\\..\\escape.safetensors"},
           {"sec_abs_posix", "/etc/passwd"},
           {"sec_abs_win", "C:/Windows/win.ini"},
       }) {
    const fs::path d = root / name;
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    write_text(d / "model.safetensors.index.json",
               json({{"weight_map", {{"model.embed_tokens.weight", bad_rel}}}}).dump());
    expect_fail(d, "unsafe relative path", "reject " + name);
  }

  // Symlink escaping model directory (skip gracefully if OS denies symlink creation without privilege)
  {
    const fs::path outside = root / "outside_secret.safetensors";
    write_safetensors(outside, base_m.hf_tensors);
    const fs::path d = root / "sec_symlink";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    std::error_code sym_ec;
    fs::create_symlink(outside, d / "model.safetensors", sym_ec);
    if (!sym_ec) {
      expect_fail(d, "escapes model directory", "reject symlink escaping model dir");
    } else {
      std::printf("skip symlink test (OS requires privilege to create symlinks: %s)\n", sym_ec.message().c_str());
    }
  }

  // Remote path policy allow_path blocks derived shard path BEFORE opening
  {
    const fs::path d = make_valid_case("sec_allow_path");
    const auto deny_shard = [&](std::string_view p) { return p.find("model.safetensors") == std::string_view::npos; };
    expect_fail(d, "remote path policy", "allow_path blocks shard file", deny_shard);
  }

  // --shard flag rejected on HF directories
  {
    const fs::path d = make_valid_case("sec_extra_shard");
    expect_fail(d, "--shard", "reject --shard beside HF dir", {}, {(d / "model.safetensors").string()});
  }

  // Truncated header, >16 MiB header, deeply nested header, deeply nested config
  {
    const fs::path d = root / "sec_trunc_short";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    write_bytes(d / "model.safetensors", "1234", 4);
    expect_fail(d, "not a safetensors file", "reject <8 byte safetensors");
  }
  {
    const fs::path d = root / "sec_trunc_hdr";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    uint64_t hlen = 500;
    std::vector<uint8_t> raw(20, 0);
    std::memcpy(raw.data(), &hlen, 8);
    write_bytes(d / "model.safetensors", raw.data(), raw.size());
    expect_fail(d, "truncated header", "reject truncated safetensors header");
  }
  {
    const fs::path d = root / "sec_big_hdr";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    uint64_t hlen = (uint64_t(16) << 20) + 1;
    std::vector<uint8_t> raw(16, 0);
    std::memcpy(raw.data(), &hlen, 8);
    write_bytes(d / "model.safetensors", raw.data(), raw.size());
    expect_fail(d, "more than a safetensors header holds (16 MiB)", "reject >16 MiB safetensors header");
  }
  {
    const fs::path d = root / "sec_deep_hdr";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    const std::string deep = "{\"a\":" + std::string(100, '[') + std::string(100, ']') + "}";
    const uint64_t hlen = deep.size();
    std::vector<uint8_t> raw(8 + deep.size());
    std::memcpy(raw.data(), &hlen, 8);
    std::memcpy(raw.data() + 8, deep.data(), deep.size());
    write_bytes(d / "model.safetensors", raw.data(), raw.size());
    expect_fail(d, "nested too deeply", "reject deeply nested safetensors header");
  }
  {
    const fs::path d = root / "sec_deep_cfg";
    fs::create_directories(d);
    write_text(d / "config.json", "{\"x\":" + std::string(100, '[') + std::string(100, ']') + "}");
    expect_fail(d, "nested too deeply", "reject deeply nested config.json");
  }

  // Duplicate tensor key within one shard header AND across two shards
  {
    const fs::path d = root / "sec_dup_in_shard";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    const std::string hdr =
        R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})";
    const uint64_t hlen = hdr.size();
    std::vector<uint8_t> raw(8 + hdr.size() + 8, 0);
    std::memcpy(raw.data(), &hlen, 8);
    std::memcpy(raw.data() + 8, hdr.data(), hdr.size());
    write_bytes(d / "model.safetensors", raw.data(), raw.size());
    expect_fail(d, "duplicate tensor", "reject duplicate tensor key inside one shard");
  }
  {
    const fs::path d = root / "sec_dup_across_shards";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    write_safetensors(d / "s1.safetensors", {base_m.hf_tensors[0]});
    write_safetensors(d / "s2.safetensors", {base_m.hf_tensors[0]});
    expect_fail(d, "duplicate tensor", "reject duplicate tensor key across shards");
  }

  // Overlapping offsets, OOB offsets, inverted offsets, integer overflow dims
  auto write_raw_st = [](const fs::path& p, const std::string& hdr, size_t payload_bytes) {
    const uint64_t hlen = hdr.size();
    std::vector<uint8_t> raw(8 + hdr.size() + payload_bytes, 0);
    std::memcpy(raw.data(), &hlen, 8);
    std::memcpy(raw.data() + 8, hdr.data(), hdr.size());
    write_bytes(p, raw.data(), raw.size());
  };
  {
    const fs::path d = root / "sec_overlap";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    write_raw_st(
        d / "model.safetensors",
        R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}})",
        12);
    expect_fail(d, "overlapping", "reject overlapping data_offsets");
  }
  {
    const fs::path d = root / "sec_oob";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    write_raw_st(d / "model.safetensors", R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})", 4);
    expect_fail(d, "outside the file", "reject OOB data_offsets");
  }
  {
    const fs::path d = root / "sec_inverted";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    write_raw_st(d / "model.safetensors", R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}})", 16);
    expect_fail(d, "outside the file", "reject inverted data_offsets");
  }
  {
    const fs::path d = root / "sec_overflow";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    write_raw_st(d / "model.safetensors",
                 R"({"a":{"dtype":"F32","shape":[1000000000,1000000000,1000000000],"data_offsets":[0,4]}})", 4);
    expect_fail(d, "byte size does not match", "reject integer overflow tensor shape");
  }

  // Unsupported model_type, Qwen2 with bias, MoE, GGUF-only arch, RoPE scaling, sliding window, pickle-only
  expect_fail(make_valid_case("bad_unknown_arch", {{"model_type", "mistral_next_v9"}}), "unsupported model_type",
              "reject unknown model_type");
  expect_fail(make_valid_case("bad_qwen3_moe", {{"model_type", "qwen3_moe"}}), "MoE", "reject qwen3_moe");
  expect_fail(make_valid_case("bad_qwen35_moe", {{"model_type", "qwen3_5_moe"}}), "MoE", "reject qwen3_5_moe");
  expect_fail(make_valid_case("bad_qwen4", {{"model_type", "qwen4_exp"}}), "GGUF", "reject qwen4_exp");
  expect_fail(make_valid_case("bad_inkling2", {{"model_type", "inkling2_loop"}}), "GGUF", "reject inkling2_loop");
  expect_fail(make_valid_case("bad_qwen2_cfg_bias", {{"model_type", "qwen2"}, {"attention_bias", true}}),
              "attention bias", "reject qwen2 with attention_bias=true");
  {
    const fs::path d = root / "bad_qwen2_tensor_bias";
    json cfg = make_qwen3_config(base_m);
    cfg["model_type"] = "qwen2";
    write_hf_common_files(d, cfg, vocab, chat_tmpl);
    auto ts = base_m.hf_tensors;
    ts.push_back({"model.layers.0.self_attn.q_proj.bias", "F32", {base_m.n_heads * base_m.head_dim},
                  make_f32_bytes(size_t(base_m.n_heads * base_m.head_dim), 1)});
    write_safetensors(d / "model.safetensors", ts);
    expect_fail(d, "attention bias", "reject qwen2 with self_attn.q_proj.bias tensor");
  }
  expect_fail(make_valid_case("bad_rope", {{"rope_scaling", {{"type", "linear"}, {"factor", 2.0}}}}),
              "unsupported rope type", "reject scaled RoPE");
  expect_fail(make_valid_case("bad_sliding", {{"use_sliding_window", true}}), "sliding-window",
              "reject sliding-window attention");
  expect_fail(make_valid_case("bad_act", {{"hidden_act", "gelu"}}), "activation", "reject non-silu activation");
  {
    const fs::path d = root / "bad_pickle_only";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    write_text(d / "pytorch_model.bin", "pickle");
    expect_fail(d, "PyTorch pickle", "reject pytorch_model.bin-only dir");
  }
  {
    const fs::path d = root / "bad_missing_tensor";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    auto ts = base_m.hf_tensors;
    ts.pop_back();
    write_safetensors(d / "model.safetensors", ts);
    expect_fail(d, "missing target tensor", "reject missing required tensor");
  }

  // Unsupported quantization configs (AWQ, GPTQ, bitsandbytes, FP8) & broken NVFP4 scales
  expect_fail(make_valid_case("bad_awq", {{"quantization_config", {{"quant_method", "awq"}}}}), "not supported",
              "reject AWQ quantization_config");
  expect_fail(make_valid_case("bad_gptq", {{"quantization_config", {{"quant_method", "gptq"}}}}), "not supported",
              "reject GPTQ quantization_config");
  expect_fail(make_valid_case("bad_bnb", {{"quantization_config", {{"quant_method", "bitsandbytes"}}}}),
              "not supported", "reject bitsandbytes quantization_config");
  expect_fail(make_valid_case("bad_fp8", {{"quantization_config", {{"quant_algo", "FP8"}}}}), "not supported",
              "reject FP8 quantization_config");
  {
    const fs::path d = root / "bad_orphan_scale";
    write_hf_common_files(d, make_qwen3_config(base_m), vocab, chat_tmpl);
    auto ts = base_m.hf_tensors;
    ts.push_back({"model.layers.0.mlp.down_proj.weight_scale", "F8_E4M3", {base_m.hidden, base_m.inter / 16},
                  std::vector<uint8_t>(size_t(base_m.hidden * (base_m.inter / 16)), 0x38)});
    write_safetensors(d / "model.safetensors", ts);
    expect_fail(d, "without a supported NVFP4 quantization config", "reject orphaned weight_scale (e.g. FP8)");
  }
  {
    const fs::path d = root / "bad_nvfp4_zero_scale2";
    json cfg = make_qwen3_config(base_m);
    cfg["quantization_config"] = {{"quant_algo", "NVFP4"}};
    write_hf_common_files(d, cfg, vocab, chat_tmpl);
    auto ts = base_m.hf_tensors;
    for (auto& t : ts) {
      if (t.name == "model.layers.0.mlp.down_proj.weight") {
        t.st_dtype = "U8";
        t.shape = {base_m.hidden, base_m.inter / 2};
        t.bytes.assign(size_t(base_m.hidden * (base_m.inter / 2)), 0x11);
      }
    }
    ts.push_back({"model.layers.0.mlp.down_proj.weight_scale", "F8_E4M3", {base_m.hidden, base_m.inter / 16},
                  std::vector<uint8_t>(size_t(base_m.hidden * (base_m.inter / 16)), 0x38)});
    ts.push_back({"model.layers.0.mlp.down_proj.weight_scale_2", "F32", {1}, make_f32_scalar(0.0f)});
    write_safetensors(d / "model.safetensors", ts);
    expect_fail(d, "positive and finite", "reject zero NVFP4 weight_scale_2");
  }

  // Unsupported tokenizers: SentencePiece-only, Unigram, unsupported normalizer, unsupported pre_tokenizer
  {
    const fs::path d = root / "bad_sp_only";
    fs::create_directories(d);
    write_text(d / "config.json", make_qwen3_config(base_m).dump());
    write_safetensors(d / "model.safetensors", base_m.hf_tensors);
    write_text(d / "tokenizer.model", "spiece");
    expect_fail(d, "SentencePiece-only", "reject SentencePiece-only without tokenizer.json");
  }
  {
    const fs::path d = make_valid_case("bad_unigram");
    json tj = make_hf_tokenizer_json(vocab);
    tj["model"]["type"] = "Unigram";
    write_text(d / "tokenizer.json", tj.dump());
    expect_fail(d, "only byte-level BPE", "reject Unigram tokenizer.json");
  }
  {
    const fs::path d = make_valid_case("bad_norm");
    json tj = make_hf_tokenizer_json(vocab);
    tj["normalizer"] = {{"type", "NFKC"}};
    write_text(d / "tokenizer.json", tj.dump());
    expect_fail(d, "unsupported normalizer", "reject NFKC normalizer");
  }
  {
    const fs::path d = make_valid_case("bad_pretok");
    json tj = make_hf_tokenizer_json(vocab);
    tj["pre_tokenizer"] = {{"type", "Metaspace"}};
    write_text(d / "tokenizer.json", tj.dump());
    expect_fail(d, "unsupported pre_tokenizer", "reject Metaspace pre_tokenizer");
  }

  // Role isolation: PEFT dir and drafter dir rejected cleanly by ModelFile::open
  {
    const fs::path d = root / "role_peft";
    fs::create_directories(d);
    write_text(d / "adapter_config.json", json({{"peft_type", "LORA"}, {"r", 4}}).dump());
    expect_fail(d, "LoRA adapter", "PEFT adapter dir rejected by ModelFile::open");
  }
  {
    const fs::path d = root / "role_drafter";
    fs::create_directories(d);
    write_text(d / "config.json", json({{"architectures", {"DFlash2DraftModel"}}}).dump());
    expect_fail(d, "a drafter alone", "drafter dir still rejected as drafter alone by ModelFile::open");
  }

  fs::remove_all(root, ec);
  return flyx::test::finish("hf_dir_test");
}
