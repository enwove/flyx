// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// End-to-end verification of Inkling-2 (`inkling2_loop`) and its DSpark companion drafter (`dspark`)
// on self-contained synthetic GGUF models (no PyTorch/assets dependency):
//   * Looped core (prelude + 3-pass core + postlude), AttnRes, cross-pass loop gates, ShortConv (static + dynamic),
//     relative-position-bias attention (SWA ring + Global log-scaled), padded->unpadded vocab + softcap,
//     sparse MoE (SiTU, 3D NVFP4 with per-expert .scale, MXFP4, Q2_0, Q8_0, BF16), and BF16/F32 sinks and taps.
//   * Gate 2: fusion=0 == fusion=1 bit-identical.
//   * Gate 3: CUDA == float64 cpu_ref (greedy, seeded sampling with penalties, prefill chunking, rewind, edit).
//   * Gate 4: Plain == DSpark speculative decoding (greedy & seeded sampling with penalties), CUDA graphs on/off,
//     its drafts from both heads read whole and from their 1-bit copies (the two-stage draft head).
//   * SWA ring wraparound: checkpoint/restore and snapshot_save/snapshot_load past ring capacity.
//   * Multi-sequence concurrent batch (`launch_batch` fallback) and Inkling-2 chat template / format / grammar.
//   * --lora: an adapter as Tinker saves one (relative attention, routed experts, head) against the model with it
//     merged, CUDA against cpu_ref, at every expert placement, fused or not, drafted or not.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <new>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "core/exec/request.h"
#include "core/exec/scheduler.h"
#include "core/grammar/grammar.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/exec/plans.h"
#include "core/plan/plans.h"
#include "core/render/chat.h"
#include "core/session/store.h"
#include "flyx/backend_abi.h"
#include "models/inkling2/inkling2.h"
#include "nlohmann/json.hpp"
#include "tests/common/batched_pair.h"
#include "tests/common/check.h"
#include "tests/common/borrow_test_helpers.h"

using namespace flyx;
using json = nlohmann::json;

namespace {

bool same_tokens(const std::vector<int32_t>& got, const std::vector<int32_t>& want) {
  if (got == want) return true;
  size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
  std::printf("    tokens diverge at %zu (got len %zu val %d vs want len %zu val %d)\n", i, got.size(),
              i < got.size() ? got[i] : -1, want.size(), i < want.size() ? want[i] : -1);
  return false;
}

// ---- Minimal GGUF v3 binary writer ----------------------------------------------------------

constexpr uint32_t kGgufTypeU32 = 4;
constexpr uint32_t kGgufTypeF32 = 6;
constexpr uint32_t kGgufTypeBool = 7;
constexpr uint32_t kGgufTypeStr = 8;
constexpr uint32_t kGgufTypeArr = 9;

constexpr uint32_t kGgmlF32 = 0;
constexpr uint32_t kGgmlQ8_0 = 8;
constexpr uint32_t kGgmlBF16 = 30;
constexpr uint32_t kGgmlMXFP4 = 39;
constexpr uint32_t kGgmlNVFP4 = 40;
constexpr uint32_t kGgmlQ2_0 = 42;
constexpr uint32_t kGgmlIQ2_XXS = 16;

uint16_t f32_to_bf16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t(u >> 16);
}

uint16_t f32_to_f16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint16_t sign = uint16_t((u >> 16) & 0x8000u);
  const int exp = int((u >> 23) & 0xFFu) - 127 + 15;
  const uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return sign;
  if (exp >= 31) return uint16_t(sign | 0x7BFFu);
  return uint16_t(sign | (uint16_t(exp) << 10) | uint16_t((mant + 0x1000u) >> 13));
}

class GgufWriter {
 public:
  void add_str(const std::string& k, const std::string& v) {
    kv_.push_back({k, [v](std::vector<uint8_t>& b) {
                     put_u32(b, kGgufTypeStr);
                     put_str(b, v);
                   }});
  }
  void add_u32(const std::string& k, uint32_t v) {
    kv_.push_back({k, [=](std::vector<uint8_t>& b) {
                     put_u32(b, kGgufTypeU32);
                     put_u32(b, v);
                   }});
  }
  void add_f32(const std::string& k, float v) {
    kv_.push_back({k, [=](std::vector<uint8_t>& b) {
                     put_u32(b, kGgufTypeF32);
                     put_pod(b, v);
                   }});
  }
  void add_rgb(const std::string& k, float v) {
    kv_.push_back({k, [v](std::vector<uint8_t>& b) {
      put_u32(b, kGgufTypeArr);
      put_u32(b, kGgufTypeF32);
      put_u64(b, 3);
      for (int i = 0; i < 3; ++i) put_pod(b, v);
    }});
  }
  void add_bool(const std::string& k, bool v) {
    kv_.push_back({k, [=](std::vector<uint8_t>& b) {
                     put_u32(b, kGgufTypeBool);
                     b.push_back(v ? 1 : 0);
                   }});
  }
  void add_bool_arr(const std::string& k, const std::vector<bool>& v) {
    kv_.push_back({k, [=](std::vector<uint8_t>& b) {
                     put_u32(b, kGgufTypeArr);
                     put_u32(b, kGgufTypeBool);
                     put_u64(b, v.size());
                     for (bool x : v) b.push_back(x ? 1 : 0);
                   }});
  }
  void add_u32_arr(const std::string& k, const std::vector<uint32_t>& v) {
    kv_.push_back({k, [=](std::vector<uint8_t>& b) {
                     put_u32(b, kGgufTypeArr);
                     put_u32(b, kGgufTypeU32);
                     put_u64(b, v.size());
                     for (uint32_t x : v) put_u32(b, x);
                   }});
  }
  void add_str_arr(const std::string& k, const std::vector<std::string>& v) {
    kv_.push_back({k, [=](std::vector<uint8_t>& b) {
                     put_u32(b, kGgufTypeArr);
                     put_u32(b, kGgufTypeStr);
                     put_u64(b, v.size());
                     for (const auto& s : v) put_str(b, s);
                   }});
  }

  // Row-major shape (e.g. {N, K} or {E, N, K}); writer reverses dims to GGUF fastest-first order.
  void add_tensor(const std::string& name, const std::vector<uint64_t>& shape_rm, uint32_t ggml_type,
                  std::vector<uint8_t> bytes) {
    tensors_.push_back({name, shape_rm, ggml_type, std::move(bytes)});
  }

  void write(const std::filesystem::path& path) const {
    std::vector<uint8_t> buf;
    buf.reserve(1 << 20);
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    put_u32(buf, 3);
    put_u64(buf, tensors_.size());
    put_u64(buf, kv_.size());
    for (const auto& kv : kv_) {
      put_str(buf, kv.key);
      kv.emit(buf);
    }
    constexpr size_t kAlign = 32;
    size_t off = 0;
    for (const auto& t : tensors_) {
      put_str(buf, t.name);
      put_u32(buf, uint32_t(t.shape_rm.size()));
      for (size_t d = 0; d < t.shape_rm.size(); ++d) put_u64(buf, t.shape_rm[t.shape_rm.size() - 1 - d]);
      put_u32(buf, t.ggml_type);
      put_u64(buf, off);
      off += (t.bytes.size() + kAlign - 1) / kAlign * kAlign;
    }
    while (buf.size() % kAlign) buf.push_back(0);
    for (const auto& t : tensors_) {
      buf.insert(buf.end(), t.bytes.begin(), t.bytes.end());
      while (buf.size() % kAlign) buf.push_back(0);
    }
    std::filesystem::create_directories(path.parent_path());
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path.string());
    f.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
  }

 private:
  struct Kv {
    std::string key;
    std::function<void(std::vector<uint8_t>&)> emit;
  };
  struct Tensor {
    std::string name;
    std::vector<uint64_t> shape_rm;
    uint32_t ggml_type;
    std::vector<uint8_t> bytes;
  };
  template <class T>
  static void put_pod(std::vector<uint8_t>& b, T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
  }
  static void put_u32(std::vector<uint8_t>& b, uint32_t v) { put_pod(b, v); }
  static void put_u64(std::vector<uint8_t>& b, uint64_t v) { put_pod(b, v); }
  static void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
  }
  std::vector<Kv> kv_;
  std::vector<Tensor> tensors_;
};

// GPT-2 printable alphabet encoder for byte 0..255 (exact inverse of gguf_format.cpp's kGpt2ByteTable).
std::string gpt2_byte_token(int b) {
  int extra = 256;
  int cp = -1;
  for (int i = 0; i < 256; ++i) {
    const bool printable = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
    const int c = printable ? i : extra++;
    if (i == b) {
      cp = c;
      break;
    }
  }
  std::string s;
  if (cp < 0x80) {
    s.push_back(char(cp));
  } else {
    s.push_back(char(0xC0 | (cp >> 6)));
    s.push_back(char(0x80 | (cp & 0x3F)));
  }
  return s;
}

// The tiny models' draws, the same on every platform.  <random>'s engines are specified and its distributions are not
// (libstdc++ and MSVC make other values of one engine's bits), so Linux and Windows wrote two different models from
// the same seeds, and what a check counts against cpu_ref was another count on each (the mixed-quant model, teacher
// forced: 12 or 13 of 16 on Linux under a check that wants 15).  Integers from the engine, and exact arithmetic on
// them up to one rounding.
int draw_int(std::mt19937& rng, int lo, int hi) { return lo + int(rng() % uint32_t(hi - lo + 1)); }  // lo .. hi

// lo + (hi - lo) * u, u in [0, 1) of 24 bits: the product of two floats is exact in a double, so the sum rounds once
// whether or not a compiler fuses it.
float draw_uniform(std::mt19937& rng, float lo, float hi) {
  const double u = double(rng() >> 8) * 0x1p-24;
  return float(double(lo) + double(hi - lo) * u);
}

// A normal's mean and deviation and nearly its shape (Irwin-Hall: twelve uniforms of 16 bits, variance 1, within 6).
// The sum is exact in an integer and its product with sd exact in a double (20 and 24 bits).
float draw_normal(std::mt19937& rng, float mean, float sd) {
  uint32_t sum = 0;
  for (int i = 0; i < 12; ++i) sum += rng() >> 16;
  const double z = (double(sum) - 6.0 * 65536.0) * 0x1p-16;
  return float(double(mean) + double(sd) * z);
}

std::vector<uint8_t> gen_f32(std::mt19937& rng, size_t n, float mean, float sd) {
  std::vector<uint8_t> out(n * 4);
  for (size_t i = 0; i < n; ++i) {
    const float v = draw_normal(rng, mean, sd);
    std::memcpy(out.data() + i * 4, &v, 4);
  }
  return out;
}

std::vector<uint8_t> gen_bf16(std::mt19937& rng, size_t n, float sd) {
  std::vector<uint8_t> out(n * 2);
  for (size_t i = 0; i < n; ++i) {
    const uint16_t h = f32_to_bf16(draw_normal(rng, 0.f, sd));
    std::memcpy(out.data() + i * 2, &h, 2);
  }
  return out;
}

// IQ2_XXS blocks of 256 values: a binary16 scale, then 64 bytes of grid rows, signs and sub-block scales; any bytes
// are a valid block.
std::vector<uint8_t> gen_iq2_xxs(std::mt19937& rng, size_t n) {
  const size_t nb = n / 256;
  std::vector<uint8_t> out(nb * 66);
  for (size_t b = 0; b < nb; ++b) {
    uint8_t* dst = out.data() + b * 66;
    const uint16_t dh = f32_to_f16(draw_uniform(rng, 0.002f, 0.01f));
    std::memcpy(dst, &dh, 2);
    for (int i = 0; i < 64; ++i) dst[2 + i] = uint8_t(draw_int(rng, 0, 255));
  }
  return out;
}

std::vector<uint8_t> gen_q8_0(std::mt19937& rng, size_t n, float sd) {
  const size_t nb = n / 32;
  std::vector<uint8_t> out(nb * 34);
  for (size_t b = 0; b < nb; ++b) {
    float vals[32], amax = 0.f;
    for (int i = 0; i < 32; ++i) {
      vals[i] = draw_normal(rng, 0.f, sd);
      amax = std::max(amax, std::fabs(vals[i]));
    }
    const float scale = amax > 0.f ? amax / 127.f : 1e-4f;
    const uint16_t dh = f32_to_f16(scale);
    uint8_t* dst = out.data() + b * 34;
    std::memcpy(dst, &dh, 2);
    for (int i = 0; i < 32; ++i) {
      const int q = std::clamp(int(std::lround(vals[i] / scale)), -127, 127);
      dst[2 + i] = uint8_t(int8_t(q));
    }
  }
  return out;
}

std::vector<uint8_t> gen_mxfp4(std::mt19937& rng, size_t n) {
  const size_t nb = n / 32;
  std::vector<uint8_t> out(nb * 17);
  for (size_t b = 0; b < nb; ++b) {
    uint8_t* dst = out.data() + b * 17;
    dst[0] = uint8_t(draw_int(rng, 120, 124));
    for (int i = 0; i < 16; ++i) dst[1 + i] = uint8_t(draw_int(rng, 0, 255));
  }
  return out;
}

std::vector<uint8_t> gen_q2_0(std::mt19937& rng, size_t n) {
  const size_t nb = n / 64;
  std::vector<uint8_t> out(nb * 18);
  for (size_t b = 0; b < nb; ++b) {
    uint8_t* dst = out.data() + b * 18;
    const uint16_t dh = f32_to_f16(draw_uniform(rng, 0.01f, 0.08f));
    std::memcpy(dst, &dh, 2);
    for (int i = 0; i < 16; ++i) dst[2 + i] = uint8_t(draw_int(rng, 0, 255));
  }
  return out;
}

std::vector<uint8_t> gen_nvfp4(std::mt19937& rng, size_t n) {
  const size_t nb = n / 64;
  std::vector<uint8_t> out(nb * 36);
  for (size_t b = 0; b < nb; ++b) {
    uint8_t* dst = out.data() + b * 36;
    for (int g = 0; g < 4; ++g) dst[g] = uint8_t(draw_int(rng, 0x18, 0x38));  // positive E4M3 scales, none 0x7F/0xFF
    for (int i = 0; i < 32; ++i) dst[4 + i] = uint8_t(draw_int(rng, 0, 255));
  }
  return out;
}

struct TinySpec {
  int H = 64, nh = 4, nkv = 2, hd = 32, d_rel = 8, rel_extent = 16, window = 8, conv = 4;
  int log_floor = 8, attn_res_block = 2, n_phys = 6, core_start = 2, core_end = 4, n_passes = 3, gate_rank = 16;
  int n_experts = 4, top_k = 2, inter = 64, vocab_padded = 320, vocab_unpadded = 272;
  float eps = 1e-6f, qk_clip = 6.f, rel_clip = 4.f, log_alpha = 0.2f;
  float route_scale = 1.5f, situ_beta = 6.f, situ_linear_beta = 8.f, softcap = 30.f;
  bool packed_gate_nvfp4_down = false;
  bool iq_gate = false;  // gate|up in IQ2_XXS beside Q8_0 down (the hybrid cold experts' CPU type)
  bool gguf_experts = false;  // every layer's experts GGUF NVFP4 (even layers) or Q8_0 (odd): the CPU path's GPU order
  bool nvfp4_gate_q8_down = false;  // every layer's gate|up GGUF NVFP4 (>50% bytes) and down GGUF Q8_0
  // The linears an adapter reaches (q, k, v, o, gate, rel, the experts' stacks, the head) in F32, and `merge` (when
  // set) called on each one's values before it is written ([N, K], an expert stack [E, N, K]): an adapter merged in.
  bool f32_linears = false;
  std::function<void(const std::string& name, std::vector<float>* w)> merge;
  std::vector<bool> is_swa = {true, false, true, false, true, false};
};

// Minimal Inkling-2 chat template exercising tojson(sort_keys=true), thinking, text, and tool invocation tags, and
// the thinking effort the real template writes (reasoning_effort, 0.9 unless given, "none" for no thinking).
const char* kInkling2Template = R"jinja(
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
<|message_system|><|content_text|>Thinking effort level: {{ 0 if eff == 'none' else eff }}<|end_message|>
{%- for m in messages -%}
{%- if m.role == 'user' -%}
{%- if m.content is string -%}
<|message_user|><|content_text|>{{ m.content or '' }}<|end_message|>
{%- else -%}
{%- for part in m.content -%}
{%- if part.type == "image" -%}<|message_user|><|content_image|><|unused_200054|><|end_message|>
{%- else -%}<|message_user|><|content_text|>{{ part.text }}<|end_message|>{%- endif -%}
{%- endfor -%}
{%- endif -%}
{%- elif m.role == 'assistant' -%}
{%- if m.reasoning_content -%}
<|message_model|><|content_thinking|>{{ m.reasoning_content }}<|end_message|>
{%- endif -%}
{%- if m.content -%}
<|message_model|><|content_text|>{{ m.content }}<|end_message|>
{%- endif -%}
{%- if m.tool_calls -%}
{%- for tc in m.tool_calls -%}
<|message_model|>{{ tc.function.name }}<|content_invoke_tool_json|>{"name":"{{ tc.function.name }}","args":{{ tc.function.arguments | tojson(sort_keys=true) }}}<|end_message|>
{%- endfor -%}
{%- endif -%}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
<|message_model|>
{%- endif -%}
)jinja";

enum class RoundMatrixCase { Generated, ExactBf16, OneLowBit };

void write_tiny_inkling2(const std::filesystem::path& path, const TinySpec& c, bool mixed_quant, uint32_t seed_val,
                         RoundMatrixCase round_case = RoundMatrixCase::Generated, uint32_t header_heads = 0) {
  std::mt19937 rng(seed_val);
  GgufWriter w;
  const std::string arch = "inkling2_loop";
  w.add_str("general.architecture", arch);
  w.add_u32("general.quantization_version", 2);
  w.add_u32(arch + ".context_length", 1024);
  w.add_u32(arch + ".block_count", uint32_t(c.n_phys));
  w.add_u32(arch + ".embedding_length", uint32_t(c.H));
  w.add_u32(arch + ".vocab_size", uint32_t(c.vocab_padded));
  w.add_u32(arch + ".vocab_size_unpadded", uint32_t(c.vocab_unpadded));
  w.add_u32(arch + ".attention.head_count", header_heads ? header_heads : uint32_t(c.nh));
  w.add_u32(arch + ".attention.head_count_kv", uint32_t(c.nkv));
  w.add_u32(arch + ".attention.key_length", uint32_t(c.hd));
  w.add_u32(arch + ".attention.value_length", uint32_t(c.hd));
  w.add_f32(arch + ".attention.layer_norm_rms_epsilon", c.eps);
  w.add_f32(arch + ".attention.qk_clip", c.qk_clip);
  w.add_u32(arch + ".attention.relative_length", uint32_t(c.d_rel));
  w.add_u32(arch + ".attention.relative_extent", uint32_t(c.rel_extent));
  w.add_f32(arch + ".attention.relative_clip", c.rel_clip);
  w.add_u32(arch + ".attention.log_scale_floor", uint32_t(c.log_floor));
  w.add_f32(arch + ".attention.log_scale_alpha", c.log_alpha);
  w.add_u32(arch + ".attention.sliding_window", uint32_t(c.window));
  w.add_bool_arr(arch + ".attention.sliding_window_pattern", c.is_swa);
  w.add_u32(arch + ".shortconv.l_cache", uint32_t(c.conv));
  w.add_u32(arch + ".attn_res.block_size", uint32_t(c.attn_res_block));
  w.add_u32(arch + ".expert_count", uint32_t(c.n_experts));
  w.add_u32(arch + ".expert_used_count", uint32_t(c.top_k));
  w.add_u32(arch + ".expert_feed_forward_length", uint32_t(c.inter));
  w.add_f32(arch + ".expert_weights_scale", c.route_scale);
  w.add_f32(arch + ".activation.situ_beta", c.situ_beta);
  w.add_f32(arch + ".activation.situ_linear_beta", c.situ_linear_beta);
  w.add_f32(arch + ".final_logit_softcapping", c.softcap);
  w.add_u32(arch + ".loop.start", uint32_t(c.core_start));
  w.add_u32(arch + ".loop.end", uint32_t(c.core_end));
  w.add_u32(arch + ".loop.count", uint32_t(c.n_passes));
  w.add_u32(arch + ".loop.gate_rank", uint32_t(c.gate_rank));
  w.add_bool(arch + ".loop.varying", false);

  // Tokenizer metadata (o200k / gpt-4o style byte-level BPE with 272 unpadded tokens).
  std::vector<std::string> toks;
  std::vector<uint32_t> ttypes;
  for (int b = 0; b < 256; ++b) {
    toks.push_back(gpt2_byte_token(b));
    ttypes.push_back(1);
  }
  const std::vector<std::string> extra_toks = {"he", "ll", "lo", "hel", "llo", "hello", "in", "kl"};
  const std::vector<std::string> merges = {"h e", "l l", "l o", "he l", "l lo", "hel lo", "i n", "k l"};
  for (const auto& s : extra_toks) {
    toks.push_back(s);
    ttypes.push_back(1);
  }
  const std::vector<std::string> ctrl = {
      "<|message_user|>",          "<|message_model|>",
      "<|content_thinking|>",      "<|content_text|>",
      "<|content_invoke_tool_json|>", "<|end_message|>",
      "<|content_model_end_sampling|>", "<|message_system|>"};
  for (const auto& s : ctrl) {
    toks.push_back(s);
    ttypes.push_back(3);
  }
  for (int t = int(toks.size()); t < c.vocab_unpadded; ++t) {  // a larger vocabulary's other tokens: never text
    if (t == 272) toks.push_back("<|content_image|>");
    else if (t == 273) toks.push_back("<|unused_200054|>");
    else toks.push_back("<|unused_" + std::to_string(t) + "|>");
    ttypes.push_back(3);
  }
  w.add_str("tokenizer.ggml.model", "gpt2");
  // Exercise both "inkling2" (unsloth GGUFs) and "gpt-4o" (o200k alias) pre-tokenizers.
  w.add_str("tokenizer.ggml.pre", mixed_quant ? "gpt-4o" : "inkling2");
  w.add_str_arr("tokenizer.ggml.tokens", toks);
  w.add_u32_arr("tokenizer.ggml.token_type", ttypes);
  w.add_str_arr("tokenizer.ggml.merges", merges);
  w.add_u32("tokenizer.ggml.eos_token_id", 269);  // <|end_message|>
  w.add_str("tokenizer.chat_template", kInkling2Template);

  const std::string core = "blk." + std::to_string(c.core_start) + ".";
  // An F32 tensor's bytes, the adapter merged into them where the spec merges one.
  auto merged = [&](const std::string& name, std::vector<uint8_t> bytes) {
    if (!c.merge) return bytes;
    std::vector<float> v(bytes.size() / 4);
    std::memcpy(v.data(), bytes.data(), bytes.size());
    c.merge(name, &v);
    std::memcpy(bytes.data(), v.data(), bytes.size());
    return bytes;
  };
  auto add_mat = [&](const std::string& name, int N, int K, uint32_t dt, float sd = 0.08f) {
    const size_t n = size_t(N) * K;
    if (round_case != RoundMatrixCase::Generated &&
        (name == core + "ffn_gate_inp.weight" || name == core + "loop_q_ctrl_forget.weight")) {
      auto data = gen_f32(rng, n, 0.f, sd);
      for (size_t i = 0; i < data.size(); i += 4) data[i] = data[i + 1] = 0;  // little-endian GGUF
      if (round_case == RoundMatrixCase::OneLowBit) data[data.size() - 4] = 1;
      w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlF32, std::move(data));
      return;
    }
    if (dt == kGgmlF32) w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlF32, merged(name, gen_f32(rng, n, 0.f, sd)));
    else if (dt == kGgmlBF16) w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlBF16, gen_bf16(rng, n, sd));
    else if (dt == kGgmlQ8_0) w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlQ8_0, gen_q8_0(rng, n, sd));
    else if (dt == kGgmlMXFP4) w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlMXFP4, gen_mxfp4(rng, n));
    else if (dt == kGgmlQ2_0) w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlQ2_0, gen_q2_0(rng, n));
    else if (dt == kGgmlNVFP4) w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlNVFP4, gen_nvfp4(rng, n));
  };
  auto add_vec = [&](const std::string& name, const std::vector<uint64_t>& shape, float mean, float sd) {
    size_t n = 1;
    for (uint64_t d : shape) n *= size_t(d);
    w.add_tensor(name, shape, kGgmlF32, gen_f32(rng, n, mean, sd));
  };

  add_mat("token_embd.weight", c.vocab_padded, c.H, mixed_quant ? kGgmlQ8_0 : kGgmlBF16, 0.4f);
  add_vec("token_embd_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
  add_mat("output.weight", c.vocab_padded, c.H, c.f32_linears ? kGgmlF32 : mixed_quant ? kGgmlQ8_0 : kGgmlBF16, 0.15f);
  add_vec("output_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
  add_vec("output_res_query.weight", {uint64_t(c.H)}, 0.f, 0.2f);

  const int q_dim = c.nh * c.hd, kv_dim = c.nkv * c.hd;
  for (int i = 0; i < c.n_phys; ++i) {
    const std::string b = "blk." + std::to_string(i) + ".";
    const bool swa = c.is_swa[size_t(i)];
    const int extent = swa ? c.window : c.rel_extent;
    // Exercise both the split BF16 companion GEMM and the exact float32 control projection beside Q8 inputs.
    const uint32_t companion_dt = mixed_quant && i % 3 != 1 ? kGgmlBF16 : kGgmlF32;
    if (swa) {
      add_vec(b + "attn_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
    } else {
      add_vec(b + "attn_q_inp_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
      add_vec(b + "attn_k_inp_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
      add_vec(b + "attn_v_inp_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
      add_mat(b + "attn_k_conv_proj.weight", c.conv * c.nkv, c.H, companion_dt, 0.05f);
      add_mat(b + "attn_v_conv_proj.weight", c.conv * c.nkv, c.H, companion_dt, 0.05f);
    }
    const uint32_t attn_dt = c.f32_linears ? kGgmlF32
                             : mixed_quant ? (i % 3 == 0 ? kGgmlQ8_0 : i % 3 == 1 ? kGgmlMXFP4 : kGgmlQ2_0)
                                           : kGgmlBF16;
    add_mat(b + "attn_q.weight", q_dim, c.H, attn_dt);
    add_mat(b + "attn_k.weight", kv_dim, c.H, attn_dt);
    add_mat(b + "attn_v.weight", kv_dim, c.H, attn_dt);
    add_mat(b + "attn_output.weight", c.H, q_dim, attn_dt);
    add_mat(b + "attn_gate.weight", q_dim, c.H, attn_dt);
    add_mat(b + "attn_rel.weight", c.d_rel * c.nh, c.H, attn_dt);
    add_vec(b + "attn_rel_bias.weight", {uint64_t(extent), uint64_t(c.d_rel)}, 0.f, 0.2f);
    add_vec(b + "attn_q_clip.weight", {uint64_t(c.nh), uint64_t(c.hd)}, 1.f, 0.1f);
    add_vec(b + "attn_rel_clip.weight", {uint64_t(c.nh), uint64_t(c.d_rel)}, 1.f, 0.1f);
    add_mat(b + "attn_sink_proj.weight", c.nh, c.H, companion_dt, 0.1f);
    add_vec(b + "attn_k_conv.weight", {uint64_t(kv_dim), uint64_t(c.conv)}, 0.f, 0.15f);
    add_vec(b + "attn_v_conv.weight", {uint64_t(kv_dim), uint64_t(c.conv)}, 0.f, 0.15f);
    add_vec(b + "attn_post_conv.weight", {uint64_t(c.H), uint64_t(c.conv)}, 0.f, 0.15f);
    if (i > 0) {
      if (swa) add_vec(b + "attn_res_query.weight", {uint64_t(c.H)}, 0.f, 0.2f);
      else add_vec(b + "attn_res_query.weight", {3, uint64_t(c.H)}, 0.f, 0.2f);
    }

    // MoE weights: in non-mixed model, test BF16 + 3D NVFP4 with per-expert .scale; in mixed model, test ALL 4!
    add_vec(b + "ffn_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
    add_mat(b + "ffn_gate_inp.weight", c.n_experts, c.H, kGgmlF32, 0.2f);
    add_vec(b + "exp_probs_b.bias", {uint64_t(c.n_experts)}, 0.f, 0.1f);
    uint32_t exp_dt = kGgmlBF16;
    if (c.gguf_experts) {
      exp_dt = i % 2 ? kGgmlQ8_0 : kGgmlNVFP4;
    } else if (!mixed_quant) {
      exp_dt = (i == 2 || i == 3) ? kGgmlNVFP4 : kGgmlBF16;
    } else {
      const uint32_t cycle[4] = {kGgmlNVFP4, kGgmlMXFP4, kGgmlQ2_0, kGgmlQ8_0};
      exp_dt = cycle[i % 4];
    }
    auto add_3d = [&](const std::string& name, int E, int N, int K, uint32_t dt) {
      const size_t n = size_t(E) * N * K;
      std::vector<uint8_t> data;
      if (dt == kGgmlF32) data = merged(name, gen_f32(rng, n, 0.f, 0.08f));
      else if (dt == kGgmlBF16) data = gen_bf16(rng, n, 0.08f);
      else if (dt == kGgmlNVFP4) data = gen_nvfp4(rng, n);
      else if (dt == kGgmlMXFP4) data = gen_mxfp4(rng, n);
      else if (dt == kGgmlQ2_0) data = gen_q2_0(rng, n);
      else if (dt == kGgmlQ8_0) data = gen_q8_0(rng, n, 0.08f);
      else if (dt == kGgmlIQ2_XXS) data = gen_iq2_xxs(rng, n);
      w.add_tensor(name, {uint64_t(E), uint64_t(N), uint64_t(K)}, dt, std::move(data));
    };
    if (c.iq_gate || c.nvfp4_gate_q8_down) exp_dt = kGgmlQ8_0;
    if (c.f32_linears) exp_dt = kGgmlF32;
    const uint32_t gate_type = c.iq_gate                                         ? kGgmlIQ2_XXS
                               : c.nvfp4_gate_q8_down                            ? kGgmlNVFP4
                               : c.packed_gate_nvfp4_down && exp_dt == kGgmlNVFP4 ? kGgmlQ8_0
                                                                                   : exp_dt;
    add_3d(b + "ffn_gate_up_exps.weight", c.n_experts, 2 * c.inter, c.H, gate_type);
    add_3d(b + "ffn_down_exps.weight", c.n_experts, c.H, c.inter, exp_dt);
    if (gate_type == kGgmlNVFP4 || exp_dt == kGgmlNVFP4) {
      // Distinct positive per-expert F32 tensor scales!
      std::vector<uint8_t> sc_gu(size_t(c.n_experts) * 4), sc_dn(size_t(c.n_experts) * 4);
      for (int e = 0; e < c.n_experts; ++e) {
        // In double, where the products are exact: in float a compiler that fuses them rounds another bit.
        const float s1 = float(double(0.04f) + double(0.015f) * e);
        const float s2 = float(double(0.03f) + double(0.012f) * e);
        std::memcpy(sc_gu.data() + e * 4, &s1, 4);
        std::memcpy(sc_dn.data() + e * 4, &s2, 4);
      }
      if (gate_type == kGgmlNVFP4)
        w.add_tensor(b + "ffn_gate_up_exps.scale", {uint64_t(c.n_experts)}, kGgmlF32, std::move(sc_gu));
      if (exp_dt == kGgmlNVFP4)
        w.add_tensor(b + "ffn_down_exps.scale", {uint64_t(c.n_experts)}, kGgmlF32, std::move(sc_dn));
    }
    add_vec(b + "ffn_post_conv.weight", {uint64_t(c.H), uint64_t(c.conv)}, 0.f, 0.15f);
    add_vec(b + "ffn_res_query.weight", {uint64_t(c.H)}, 0.f, 0.2f);

    // Core layers own cross-pass loop gate tensors.
    if (i >= c.core_start && i < c.core_end) {
      add_vec(b + "loop_msg_query.weight", {4, uint64_t(c.H)}, 0.f, 0.2f);
      for (const char* cn : {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"}) {
        add_mat(b + cn + "_down.weight", c.gate_rank, 2 * c.H, kGgmlBF16, 0.05f);
        add_mat(b + cn + "_gain.weight", c.H, c.gate_rank, kGgmlBF16, 0.05f);
        add_mat(b + cn + "_forget.weight", c.H, c.gate_rank, kGgmlBF16, 0.05f);
      }
    }
  }
  w.write(path);
}

void write_tiny_dspark(const std::filesystem::path& path, const TinySpec& c, bool packed_w1, uint32_t seed_val,
                       int rank = 32, uint32_t header_heads = 0) {
  std::mt19937 rng(seed_val);
  GgufWriter w;
  const std::string arch = "dflash";
  const int layers = 3, block = 8;
  const int n_visits = c.core_start + c.n_passes * (c.core_end - c.core_start) + (c.n_phys - c.core_end);  // 10
  const std::vector<uint32_t> taps = {0, 3, 7, uint32_t(n_visits)};  // includes post output_norm tap!
  const std::vector<bool> swa_pat = {true, true, false};

  w.add_str("general.architecture", arch);
  w.add_u32("general.quantization_version", 2);
  w.add_bool(arch + ".has_markov_context", true);
  w.add_u32(arch + ".block_count", uint32_t(layers));
  w.add_u32(arch + ".embedding_length", uint32_t(c.H));
  w.add_u32(arch + ".feed_forward_length", uint32_t(c.inter));
  w.add_u32(arch + ".attention.head_count", header_heads ? header_heads : uint32_t(c.nh));
  w.add_u32(arch + ".attention.head_count_kv", uint32_t(c.nkv));
  w.add_u32(arch + ".attention.key_length", uint32_t(c.hd));
  w.add_u32(arch + ".block_size", uint32_t(block));
  w.add_f32(arch + ".rope.freq_base", 1000000.f);
  w.add_f32(arch + ".attention.layer_norm_rms_epsilon", c.eps);
  w.add_f32(arch + ".final_logit_softcapping", c.softcap);
  w.add_u32(arch + ".attention.sliding_window", uint32_t(c.window));
  w.add_bool_arr(arch + ".attention.sliding_window_pattern", swa_pat);
  w.add_u32_arr(arch + ".target_layers", taps);

  auto add_mat = [&](const std::string& name, int N, int K, uint32_t dt, float sd = 0.08f) {
    const size_t n = size_t(N) * K;
    if (dt == kGgmlBF16) w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlBF16, gen_bf16(rng, n, sd));
    else if (dt == kGgmlQ8_0) w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlQ8_0, gen_q8_0(rng, n, sd));
    else w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlF32, gen_f32(rng, n, 0.f, sd));
  };
  auto add_vec = [&](const std::string& name, const std::vector<uint64_t>& shape, float mean, float sd) {
    size_t n = 1;
    for (uint64_t d : shape) n *= size_t(d);
    w.add_tensor(name, shape, kGgmlF32, gen_f32(rng, n, mean, sd));
  };

  const int q_dim = c.nh * c.hd, kv_dim = c.nkv * c.hd;
  for (int l = 0; l < layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_vec(p + "attn_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
    add_vec(p + "ffn_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
    add_vec(p + "attn_q_norm.weight", {uint64_t(c.hd)}, 1.f, 0.1f);
    add_vec(p + "attn_k_norm.weight", {uint64_t(c.hd)}, 1.f, 0.1f);
    add_vec(p + "attn_k_ctx_norm.weight", {uint64_t(c.hd)}, 1.f, 0.1f);
    add_vec(p + "ctx_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
    add_mat(p + "attn_q.weight", q_dim, c.H, kGgmlBF16);
    add_mat(p + "attn_k.weight", kv_dim, c.H, kGgmlBF16);
    add_mat(p + "attn_v.weight", kv_dim, c.H, kGgmlBF16);
    add_mat(p + "attn_output.weight", c.H, q_dim, kGgmlBF16);
    add_mat(p + "attn_k_ctx.weight", kv_dim, c.H, kGgmlBF16);
    add_mat(p + "attn_v_ctx.weight", kv_dim, c.H, kGgmlBF16);
    add_vec(p + "ctx_mix.weight", {uint64_t(taps.size())}, 0.25f, 0.1f);
    add_mat(p + "ffn_gate.weight", c.inter, c.H, kGgmlBF16);
    add_mat(p + "ffn_up.weight", c.inter, c.H, kGgmlBF16);
    add_mat(p + "ffn_down.weight", c.H, c.inter, kGgmlBF16);
  }
  add_vec("token_embd_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
  add_vec("output_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
  add_vec("markov_ctx_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
  add_vec("mask_embd.weight", {uint64_t(block - 1), uint64_t(c.H)}, 0.f, 0.2f);
  add_vec("markov_ctx_mix.weight", {uint64_t(taps.size())}, 0.25f, 0.1f);
  add_mat("markov_w1.weight", c.vocab_unpadded, rank, packed_w1 ? kGgmlQ8_0 : kGgmlBF16, 0.1f);
  add_mat("markov_w2.weight", c.vocab_unpadded, rank, packed_w1 ? kGgmlQ8_0 : kGgmlBF16, 0.1f);
  add_vec("markov_w2.bias", {uint64_t(c.vocab_unpadded)}, 0.f, 0.1f);
  add_mat("joint_proj.weight", 3 * rank, 2 * c.H + 2 * rank, kGgmlBF16, 0.05f);
  add_vec("joint_proj.bias", {uint64_t(3 * rank)}, 0.f, 0.1f);
  w.write(path);
}

void write_tiny_dflash2_gguf(const std::filesystem::path& path, const TinySpec& c, bool q8_weights,
                             bool padded_codebook, uint32_t seed_val, int rank = 32, int d_nh = 0) {
  std::mt19937 rng(seed_val);
  GgufWriter w;
  const std::string arch = "dflash";
  const int nh = d_nh > 0 ? d_nh : c.nh;
  const int layers = 2, block = 8, conv_taps = 2, conv_group = 16, topk = 16;
  const int n_visits = c.core_start + c.n_passes * (c.core_end - c.core_start) + (c.n_phys - c.core_end);  // 10
  const std::vector<uint32_t> taps = {2, 6, uint32_t(n_visits)};  // 1-based, ending at post-output_norm tap!
  const std::vector<bool> swa_pat(size_t(layers), true);
  const int sel_vocab = padded_codebook ? c.vocab_padded : c.vocab_unpadded;

  w.add_str("general.architecture", arch);
  w.add_u32("general.quantization_version", 2);
  w.add_u32(arch + ".block_count", uint32_t(layers));
  w.add_u32(arch + ".embedding_length", uint32_t(c.H));
  w.add_u32(arch + ".feed_forward_length", uint32_t(c.inter));
  w.add_u32(arch + ".attention.head_count", uint32_t(nh));
  w.add_u32(arch + ".attention.head_count_kv", uint32_t(c.nkv));
  w.add_u32(arch + ".attention.key_length", uint32_t(c.hd));
  w.add_u32(arch + ".attention.value_length", uint32_t(c.hd));
  w.add_bool(arch + ".attention.causal", false);
  w.add_f32(arch + ".rope.freq_base", 10000.f);
  w.add_f32(arch + ".attention.layer_norm_rms_epsilon", c.eps);
  w.add_u32(arch + ".block_size", uint32_t(block));
  w.add_u32(arch + ".conv_kernel_size", uint32_t(conv_taps));
  w.add_u32(arch + ".conv_group_size", uint32_t(conv_group));
  w.add_u32(arch + ".selector_rank", uint32_t(rank));
  w.add_u32(arch + ".selector_top_k", uint32_t(topk));
  w.add_f32(arch + ".final_logit_softcapping", c.softcap);
  w.add_u32(arch + ".attention.sliding_window", uint32_t(c.window));
  w.add_bool_arr(arch + ".attention.sliding_window_pattern", swa_pat);
  w.add_u32_arr(arch + ".target_layers", taps);
  w.add_u32("tokenizer.ggml.mask_token_id", 266);

  const uint32_t lin_dt = q8_weights ? kGgmlQ8_0 : kGgmlBF16;
  auto add_mat = [&](const std::string& name, int N, int K, uint32_t dt, float sd = 0.08f) {
    const size_t n = size_t(N) * K;
    if (dt == kGgmlBF16) w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlBF16, gen_bf16(rng, n, sd));
    else if (dt == kGgmlQ8_0) w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlQ8_0, gen_q8_0(rng, n, sd));
    else w.add_tensor(name, {uint64_t(N), uint64_t(K)}, kGgmlF32, gen_f32(rng, n, 0.f, sd));
  };
  auto add_vec = [&](const std::string& name, const std::vector<uint64_t>& shape, float mean, float sd) {
    size_t n = 1;
    for (uint64_t d : shape) n *= size_t(d);
    w.add_tensor(name, shape, kGgmlF32, gen_f32(rng, n, mean, sd));
  };

  const int q_dim = nh * c.hd, kv_dim = c.nkv * c.hd;
  const int tg2 = 2 * conv_taps * (c.H / conv_group);
  for (int l = 0; l < layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    add_vec(p + "attn_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
    add_vec(p + "ffn_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
    add_vec(p + "attn_q_norm.weight", {uint64_t(c.hd)}, 1.f, 0.1f);
    add_vec(p + "attn_k_norm.weight", {uint64_t(c.hd)}, 1.f, 0.1f);
    add_mat(p + "attn_q.weight", q_dim, c.H, lin_dt);
    add_mat(p + "attn_k.weight", kv_dim, c.H, lin_dt);
    add_mat(p + "attn_v.weight", kv_dim, c.H, lin_dt);
    add_mat(p + "attn_output.weight", c.H, q_dim, lin_dt);
    add_mat(p + "ffn_gate.weight", c.inter, c.H, lin_dt);
    add_mat(p + "ffn_up.weight", c.inter, c.H, lin_dt);
    add_mat(p + "ffn_down.weight", c.H, c.inter, lin_dt);
    add_mat(p + "attn_conv_proj.weight", tg2, c.H, lin_dt, 0.05f);
    add_vec(p + "attn_conv_base", {2, uint64_t(conv_taps), uint64_t(c.H)}, 0.5f, 0.1f);
    add_mat(p + "ffn_conv_proj.weight", tg2, c.H, lin_dt, 0.05f);
    add_vec(p + "ffn_conv_base", {2, uint64_t(conv_taps), uint64_t(c.H)}, 0.5f, 0.1f);
  }
  add_mat("fc.weight", c.H, int(taps.size()) * c.H, lin_dt);
  add_vec("enc.output_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
  add_vec("output_norm.weight", {uint64_t(c.H)}, 1.f, 0.1f);
  add_mat("selector_predecessor.weight", sel_vocab, rank, kGgmlBF16, 0.1f);
  add_mat("selector_successor.weight", sel_vocab, rank, kGgmlBF16, 0.1f);
  add_mat("selector_hidden.weight", rank, c.H, lin_dt, 0.1f);
  w.write(path);
}

void write_tiny_dflash2_dir(const std::filesystem::path& dir, const TinySpec& c, uint32_t seed_val, int rank = 32) {
  std::filesystem::create_directories(dir);
  std::mt19937 rng(seed_val);
  const int layers = 2, block = 8, conv_taps = 2, conv_group = 16, topk = 16;
  const int n_visits = c.core_start + c.n_passes * (c.core_end - c.core_start) + (c.n_phys - c.core_end);  // 10
  const json cfg = {
      {"architectures", {"DFlash2DraftModel"}},
      {"hidden_size", c.H},
      {"intermediate_size", c.inter},
      {"num_hidden_layers", layers},
      {"num_attention_heads", c.nh},
      {"num_key_value_heads", c.nkv},
      {"head_dim", c.hd},
      {"rms_norm_eps", c.eps},
      {"rope_parameters", {{"rope_theta", 10000.0}}},
      {"is_causal", false},
      {"layer_types", std::vector<std::string>(size_t(layers), "sliding_attention")},
      {"sliding_window", c.window},
      {"num_target_layers", n_visits},
      {"vocab_size", c.vocab_padded},
      {"dflash_config",
       {{"block_size", block},
        {"conv_group_size", conv_group},
        {"conv_kernel_size", conv_taps},
        {"final_logit_softcapping", c.softcap},
        {"mask_token_id", 266},
        {"selector_rank", rank},
        {"selector_softcap_mode", "after_correction"},
        {"selector_top_k", topk},
        {"target_layer_ids", {1, 5, n_visits}}}},
  };
  {
    std::ofstream out(dir / "config.json", std::ios::binary | std::ios::trunc);
    out << cfg.dump(2);
  }
  json hdr = json::object();
  std::vector<uint8_t> blob;
  auto add_t = [&](const std::string& name, const std::vector<int64_t>& shape, const std::string& dt,
                   const std::vector<uint8_t>& bytes) {
    const uint64_t start = blob.size();
    blob.insert(blob.end(), bytes.begin(), bytes.end());
    hdr[name] = {{"dtype", dt}, {"shape", shape}, {"data_offsets", {start, uint64_t(blob.size())}}};
  };
  auto add_bf16 = [&](const std::string& name, const std::vector<int64_t>& shape, float sd = 0.08f) {
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    add_t(name, shape, "BF16", gen_bf16(rng, n, sd));
  };
  auto add_f32 = [&](const std::string& name, const std::vector<int64_t>& shape, float mean, float sd) {
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    add_t(name, shape, "F32", gen_f32(rng, n, mean, sd));
  };

  const int q_dim = c.nh * c.hd, kv_dim = c.nkv * c.hd;
  const int tg2 = 2 * conv_taps * (c.H / conv_group);
  for (int l = 0; l < layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    add_f32(p + "input_layernorm.weight", {c.H}, 1.f, 0.1f);
    add_f32(p + "post_attention_layernorm.weight", {c.H}, 1.f, 0.1f);
    add_f32(p + "self_attn.q_norm.weight", {c.hd}, 1.f, 0.1f);
    add_f32(p + "self_attn.k_norm.weight", {c.hd}, 1.f, 0.1f);
    add_bf16(p + "self_attn.q_proj.weight", {q_dim, c.H});
    add_bf16(p + "self_attn.k_proj.weight", {kv_dim, c.H});
    add_bf16(p + "self_attn.v_proj.weight", {kv_dim, c.H});
    add_bf16(p + "self_attn.o_proj.weight", {c.H, q_dim});
    add_bf16(p + "mlp.gate_proj.weight", {c.inter, c.H});
    add_bf16(p + "mlp.up_proj.weight", {c.inter, c.H});
    add_bf16(p + "mlp.down_proj.weight", {c.H, c.inter});
    add_bf16(p + "attention_conv.kernel_projection.weight", {tg2, c.H}, 0.05f);
    add_f32(p + "attention_conv.base_kernel", {2, conv_taps, c.H}, 0.5f, 0.1f);
    add_bf16(p + "mlp_conv.kernel_projection.weight", {tg2, c.H}, 0.05f);
    add_f32(p + "mlp_conv.base_kernel", {2, conv_taps, c.H}, 0.5f, 0.1f);
  }
  add_bf16("model.fc.weight", {c.H, 3 * c.H});
  add_f32("model.hidden_norm.weight", {c.H}, 1.f, 0.1f);
  add_f32("model.norm.weight", {c.H}, 1.f, 0.1f);
  add_bf16("model.candidate_selector.predecessor_codebook", {c.vocab_padded, rank}, 0.1f);
  add_bf16("model.candidate_selector.successor_codebook", {c.vocab_padded, rank}, 0.1f);
  add_bf16("model.candidate_selector.hidden_projection.weight", {rank, c.H}, 0.1f);

  const std::string hdr_s = hdr.dump();
  const uint64_t hlen = hdr_s.size();
  std::ofstream out(dir / "model.safetensors", std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(hdr_s.data(), std::streamsize(hdr_s.size()));
  out.write(reinterpret_cast<const char*>(blob.data()), std::streamsize(blob.size()));
}

// LoadOpts::width: the rounds chosen every round as in real use (EngineOptions::width -1), adaptive rounds included.
constexpr int kChosen = -2;

struct LoadOpts {
  bool speculative = false;
  bool lookup = false;
  int max_ctx = 512;
  int prefill_chunk = 32;
  int width = -1;  // -1: pinned 7 when speculative; 0: no drafter's rounds (plain decoding, lookup rounds); kChosen
  int kv = FLYX_KV_16;
  int kv_gpu = -1;
  int kv_copy_gpu = -1;
  int64_t kv_ram = 0;
  std::string kv_method = "exact";
  std::string drafter = "none";
  std::vector<std::string> drafter_files{};
  std::string backend_opts{};
  std::string activations{};
  std::string projector;
  std::string vision_quant = "exact", vision_device = "disk";
  bool draft_trees = false;  // EngineOptions::draft_trees: the drafters' trees beside their chains
  int verbose = 0;           // EngineOptions::verbose: the backend's own report on stderr
  std::string lora{};        // EngineOptions::lora_file: a PEFT adapter's directory (--lora)
};

std::unique_ptr<Engine> load_engine(const std::string& path, const std::string& backend, const LoadOpts& o = {}) {
  EngineOptions eo;
  eo.backend = backend;
  eo.backend_options = o.backend_opts;
  eo.max_ctx = o.max_ctx;
  eo.prefill_chunk = o.prefill_chunk;
  eo.lookup = o.lookup;
  eo.lookup_given = o.lookup;
  eo.speculative = o.speculative;
  eo.drafter = o.speculative ? o.drafter : "none";
  eo.width = !o.speculative ? 0 : o.width == kChosen ? -1 : o.width >= 0 ? o.width : 7;
  eo.drafter_files = o.drafter_files;
  eo.activations = o.activations;
  eo.mmproj_file = o.projector;
  if (!o.projector.empty()) {
    eo.vision_quant = o.vision_quant;
    eo.vision_device = o.vision_device;
  }
  eo.kv = o.kv;
  eo.kv_gpu = o.kv_gpu;
  eo.kv_copy_gpu = o.kv_copy_gpu;
  eo.kv_ram = o.kv_ram;
  eo.kv_method = o.kv_method;
  eo.verbose = o.verbose;
  eo.lora_file = o.lora;
  if (o.draft_trees) eo.draft_trees = eo.draft_trees_given = true;
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(path, eo, &err)) throw std::runtime_error("load(" + backend + "): " + err);
  return e;
}

std::vector<int32_t> run_gen(Session& s, const std::vector<int32_t>& prompt, int n, bool sampled = false,
                             const std::vector<int32_t>& ckps = {}, int32_t keep_ckpt = -1,
                             GenerateResult* result = nullptr) {
  GenerateRequest req;
  req.prompt = prompt;
  req.max_new_tokens = n;
  req.ignore_eos = true;
  req.checkpoints = ckps.empty() ? std::vector<int32_t>{int32_t(prompt.size())} : ckps;
  req.keep_checkpoint = keep_ckpt;
  if (sampled) req.sampling = {0.75f, 0.9f, 20, 42, 0.4f, 0.15f};
  GenerateResult res;
  std::string err;
  std::vector<int32_t> out;
  if (generate(s, req,
               [&](std::string_view, const int32_t* ids, int cnt) {
                 out.insert(out.end(), ids, ids + cnt);
                 return true;
               },
               &res, &err) != 0)
    throw std::runtime_error("generate: " + err);
  if (result) *result = res;
  return out;
}

void write_tiny_projector(const std::filesystem::path& path, int output, bool with_bias = false) {
  GgufWriter w;
  w.add_str("general.architecture", "clip");
  w.add_str("general.type", "mmproj");
  const std::string v = "clip.vision.";
  w.add_str(v + "projector_type", "inkling2v");
  constexpr int H = 16, I = 32, M = 2, P = 2;
  w.add_u32(v + "embedding_length", H);
  w.add_u32(v + "attention.head_count", 2);
  w.add_u32(v + "block_count", 1);
  w.add_u32(v + "image_size", 8);
  w.add_u32(v + "patch_size", P);
  w.add_u32(v + "spatial_merge_size", M);
  w.add_u32(v + "feed_forward_length", I);
  w.add_u32(v + "projection_dim", output);
  w.add_f32(v + "attention.layer_norm_epsilon", 1e-5f);
  w.add_rgb(v + "image_mean", 0.5f);
  w.add_rgb(v + "image_std", 0.5f);
  std::mt19937 rng(1964);
  auto tensor = [&](const std::string& name, std::vector<uint64_t> shape, float mean = 0.f) {
    size_t n = 1;
    for (auto d : shape) n *= d;
    if (name == "v.patch_embd.weight") {
      std::vector<uint8_t> bytes(2 * n);
      for (size_t i = 0; i < n; ++i) {
        const uint16_t half = f32_to_f16(draw_normal(rng, 0.f, 0.2f));
        std::memcpy(bytes.data() + 2 * i, &half, 2);
      }
      w.add_tensor(name, shape, 1 /* F16 */, std::move(bytes));
    } else if (shape.size() == 2 && name != "v.position_embd.weight") {
      w.add_tensor(name, shape, kGgmlBF16, gen_bf16(rng, n, 0.2f));
    } else {
      w.add_tensor(name, shape, kGgmlF32, gen_f32(rng, n, mean, 0.2f));
    }
  };
  tensor("v.patch_embd.weight", {H, 3, P, P});
  tensor("v.position_embd.weight", {16, H});
  tensor("v.class_embd", {H});
  tensor("v.class_position_embd.weight", {H});
  for (const char* n : {"v.pre_ln", "v.blk.0.ln1", "v.blk.0.ln2"}) {
    tensor(std::string(n) + ".weight", {H}, 1.f);
    tensor(std::string(n) + ".bias", {H});
  }
  const std::string block = "v.blk.0.";
  for (const char* n : {"attn_q", "attn_k", "attn_v", "attn_out"}) {
    tensor(block + n + ".weight", {H, H});
    tensor(block + n + ".bias", {H});
  }
  tensor(block + "ls1.weight", {H}, 1.f);
  tensor(block + "ls2.weight", {H}, 1.f);
  tensor(block + "ffn_up.weight", {I, H});
  tensor(block + "ffn_up.bias", {I});
  tensor(block + "ffn_down.weight", {H, I});
  tensor(block + "ffn_down.bias", {H});
  tensor("mm.1.weight", {I, H * M * M});
  tensor("mm.2.weight", {uint64_t(output), I});
  if (with_bias) {
    tensor("mm.1.bias", {I});
    tensor("mm.2.bias", {uint64_t(output)});
  }
  w.write(path);
}

void test_images(const std::filesystem::path& dir, TinySpec spec, const std::string& backend) {
  const auto model = dir / "vision-target.gguf", proj = dir / "vision-projector.gguf";
  const auto draft = dir / "vision-draft.gguf";
  spec.vocab_unpadded = 274;
  write_tiny_inkling2(model, spec, false, 1001);
  write_tiny_projector(proj, spec.H, true);
  write_tiny_dspark(draft, spec, false, 3003);
  const auto wrong_width = dir / "wrong-width-projector.gguf";
  write_tiny_projector(wrong_width, spec.H / 2);
  {
    Engine engine;
    EngineOptions options;
    options.backend = "cpu_ref";
    options.mmproj_file = wrong_width.string();
    std::string why;
    check(!engine.load(model.string(), options, &why) && why.find("projection_dim") != std::string::npos,
          "reject an inkling2v projector for a different language width");
  }
  Request request;
  ChatMessage msg;
  msg.role = "user";
  std::string why;
  const std::string header = "P6\n7 3\n255\n";
  std::vector<uint8_t> bytes(header.begin(), header.end());
  for (int i = 0; i < 21; ++i) bytes.insert(bytes.end(), {0, uint8_t(11 * i), 17});
  auto rgb = std::make_shared<interfaces::ImageInput>();
  if (!vision::make_image_from_bytes(std::move(bytes), "image/x-portable-pixmap", "", rgb.get(), &why))
    throw std::runtime_error(why);
  // 10x9 RGBA, RGB (26,175,212), repeating alpha 0,85,255 across each row. Crosses both checkerboard edges.
  auto rgba = std::make_shared<interfaces::ImageInput>();
  if (!vision::parse_image_data_uri("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAoAAAAJCAYAAAALpr0TAAAA"
                                    "JUlEQVR4nGOUWn+FgYGBIZSBgWEVAwMDIy42EwORgGlUIQMeAABtDQSvPfSZvwAAAABJRU5ErkJggg==",
                                    rgba.get(), &why)) throw std::runtime_error(why);
  msg.parts = {interfaces::ContentPart::make_image(rgb), interfaces::ContentPart::make_text("literal <|unused_200054|>"),
               interfaces::ContentPart::make_image(rgba)};
  request.messages.push_back(msg);
  request.gen.max_new_tokens = 6;
  request.gen.ignore_eos = true;
  std::vector<int32_t> plain[2];
  for (bool speculative : {false, true}) {
    LoadOpts options;
    options.projector = proj.string();
    options.speculative = speculative;
    options.drafter = speculative ? "dspark" : "none";
    if (speculative) options.drafter_files.push_back(draft.string());
    auto engine = load_engine(model.string(), backend, options);
    Session session(engine.get());
    RenderedChat rendered;
    PreparedRequest prepared;
    if (!session.init(&why) || !render_request(engine->chat(), engine->tokenizer(), request, &rendered, &why) ||
        !prepare_request(*engine, session, request, rendered, &prepared, &why))
      throw std::runtime_error("prepare image request: " + why);
    auto& gen = prepared.gen;
    constexpr int n_rows = 2 + 9;
    check(rendered.images.size() == 2 && gen.media_spans.size() == 2 && gen.prompt_embed_rows.size() == n_rows &&
          !gen.has_mrope, "two unequal grids expand into eleven 1D positions");
    check(gen.media_spans.at(0).n_tokens == 2 && gen.media_spans.at(1).n_tokens == 9, "one token per image tile");
    check(prepared.images.images == 2 && prepared.images.capped == 0 && prepared.images.rows == n_rows &&
              prepared.images.full_rows == n_rows,
          "the request counts its two images' rows, none capped");
    for (const auto& span : gen.media_spans) {
      auto first = gen.prompt.begin() + span.token_pos, end = first + span.n_tokens;
      check(first[-1] == 272 && std::all_of(first, end, [](int id) { return id == 273; }) && *end == 269,
            "projected rows replace only the image placeholders");
    }
    check(gen.prompt_embeds.size() == size_t(n_rows * spec.H) &&
          std::all_of(gen.prompt_embeds.begin(), gen.prompt_embeds.end(), [](float f) { return std::isfinite(f); }) &&
          !std::equal(gen.prompt_embeds.begin(), gen.prompt_embeds.begin() + 2 * spec.H,
                      gen.prompt_embeds.begin() + 2 * spec.H), "image-specific projected embeddings");
    if (!speculative) {
      std::vector<float> patches;
      std::vector<int32_t> grids, bounds{0};
      int patch_dim = 0;
      for (const auto& part : msg.parts) {
        if (!part.image) continue;
        interfaces::RgbImage decoded;
        interfaces::PreparedMedia media;
        if (!vision::decode_image_bytes(part.image->bytes.data(), part.image->bytes.size(), &decoded, &why,
                                       engine->model().vision()->alpha_background()) ||
            !engine->model().vision()->preprocess(decoded, 32, &media, &why)) throw std::runtime_error(why);
        patch_dim = media.patch_dim;
        patches.insert(patches.end(), media.patches.begin(), media.patches.end());
        grids.insert(grids.end(), media.grid_thw.begin(), media.grid_thw.end());
        bounds.push_back(bounds.back() + media.n_patches);
      }
      flyx_vision_input batch{};
      batch.patches = patches.data();
      batch.n_patches = bounds.back();
      batch.patch_dim = patch_dim;
      batch.grid_thw = grids.data();
      batch.n_grids = batch.n_segs = int(bounds.size()) - 1;
      batch.cu_seqlens = bounds.data();
      std::vector<float> joint(gen.prompt_embeds.size());
      int32_t rows = 0;
      if (engine->api()->encode_vision(engine->vision_plan(), &batch, joint.data(), n_rows, &rows) != 0)
        throw std::runtime_error(engine->api()->last_error());
      check(rows == n_rows, "mixed-size batch row count");
      if (backend == "cpu_ref") {
        check(joint == gen.prompt_embeds, "mixed-size grids match separately encoded images");
        const auto bias_free = dir / "bias-free-projector.gguf";
        write_tiny_projector(bias_free, spec.H);
        auto unbiased_opts = options;
        unbiased_opts.projector = bias_free.string();
        auto unbiased = load_engine(model.string(), backend, unbiased_opts);
        std::shared_ptr<const vision::CachedVision> output;
        if (!unbiased->encode_image(*rgba, 32, &output, &why)) throw std::runtime_error(why);
        check(output->n_embeds == 9 && output->embeds.size() == size_t(9 * spec.H) &&
              !std::equal(output->embeds.begin(), output->embeds.end(), joint.begin() + 2 * spec.H),
              "projector also encodes without either optional bias");
        for (const auto& [filename, img] : {std::pair{"vision.ppm", rgb}, std::pair{"vision.png", rgba}}) {
          std::ofstream input(dir / filename, std::ios::binary);
          input.write(reinterpret_cast<const char*>(img->bytes.data()), img->bytes.size());
          check(input.good(), "write image for the Transformers comparison");
        }
        std::ofstream features(dir / "vision-features.f32", std::ios::binary);
        features.write(reinterpret_cast<const char*>(joint.data()), joint.size() * sizeof(float));
        check(features.good(), "write projected features for the Transformers comparison");
      } else {
        auto reference = load_engine(model.string(), "cpu_ref", options);
        int row = 0;
        for (const auto& img : {rgb, rgba}) {
          std::shared_ptr<const vision::CachedVision> ref;
          if (!reference->encode_image(*img, 32, &ref, &why)) throw std::runtime_error(why);
          for (int i = 0; i < ref->n_embeds; ++i, ++row) {
            for (const auto* output : {&joint, &gen.prompt_embeds}) {
              double dot = 0, xx = 0, yy = 0, max_abs = 0;
              for (int j = 0; j < spec.H; ++j) {
                const double x = (*output)[row * spec.H + j], y = ref->embeds[i * spec.H + j];
                dot += x * y;
                xx += x * x;
                yy += y * y;
                max_abs = std::max(max_abs, std::abs(x - y));
              }
              const double cosine = dot / std::sqrt(xx * yy);
              check(cosine > 0.9999 && max_abs < 1e-2, "exact CUDA vs cpu_ref image row " + std::to_string(row) +
                    ", cosine " + std::to_string(cosine) + ", max abs " + std::to_string(max_abs));
            }
          }
        }
        check(row == n_rows, "reference covers every projected row");
      }
    }
    for (bool sampled : {false, true}) {
      Session decode(engine.get());
      if (!decode.init(&why)) throw std::runtime_error(why);
      GenerateRequest rq = gen;
      if (sampled) rq.sampling = {0.75f, 0.9f, 20, 42, 0.4f, 0.15f};
      GenerateResult result;
      std::vector<int32_t> tokens;
      if (generate(decode, rq, [&](std::string_view, const int32_t* ids, int count) {
            tokens.insert(tokens.end(), ids, ids + count);
            return true;
          }, &result, &why) != 0) throw std::runtime_error(why);
      if (!speculative) plain[sampled] = tokens;
      check(tokens.size() == 6 && tokens == plain[sampled],
            sampled ? "multimodal sampled plain and DSpark agree" : "multimodal greedy plain and DSpark agree");
    }
    // Identical multimodal prompt replays prompt-end head under new sampling; changed image hash invalidates replay.
    {
      Session reuse(engine.get());
      if (!reuse.init(&why)) throw std::runtime_error(why);
      GenerateResult r0, r1, r2;
      std::vector<int32_t> t0, t1, t2, t2_fresh;
      auto run = [&](Session& s, const GenerateRequest& rq, std::vector<int32_t>* out, GenerateResult* res) {
        if (generate(s, rq, [&](std::string_view, const int32_t* ids, int count) {
              out->insert(out->end(), ids, ids + count);
              return true;
            }, res, &why) != 0) throw std::runtime_error(why);
      };
      run(reuse, gen, &t0, &r0);
      GenerateRequest rq_samp = gen;
      rq_samp.sampling = {0.75f, 0.9f, 20, 42, 0.4f, 0.15f};
      run(reuse, rq_samp, &t1, &r1);
      check(r1.usage.reused_tokens == int(gen.prompt.size()) && t1 == plain[1],
            "multimodal repeated prompt replays head with new sampling (" + std::to_string(r1.usage.reused_tokens) +
                "/" + std::to_string(gen.prompt.size()) + ")");
      GenerateRequest rq_other_img = gen;
      rq_other_img.media_spans[0].sha256[0] ^= 0xff;
      for (float& f : rq_other_img.prompt_embeds) f *= -0.5f;
      run(reuse, rq_other_img, &t2, &r2);
      Session fresh_img(engine.get());
      if (!fresh_img.init(&why)) throw std::runtime_error(why);
      GenerateResult r2f;
      run(fresh_img, rq_other_img, &t2_fresh, &r2f);
      check(r2.usage.reused_tokens < int(gen.prompt.size()) && t2 == t2_fresh,
            "multimodal changed image invalidates prompt-end replay (" + std::to_string(r2.usage.reused_tokens) +
                "/" + std::to_string(gen.prompt.size()) + ")");
    }
  }
  if (backend == "cuda") {
    for (const char* quant : {"exact", "q8", "nvfp4"}) {
      std::vector<float> resident;
      for (const char* device : {"gpu", "host", "disk"}) {
        LoadOpts options;
        options.projector = proj.string();
        options.vision_quant = quant;
        options.vision_device = device;
        auto engine = load_engine(model.string(), backend, options);
        std::shared_ptr<const vision::CachedVision> output;
        if (!engine->encode_image(*msg.parts[0].image, 32, &output, &why)) throw std::runtime_error(why);
        if (resident.empty()) resident = output->embeds;
        check(output->embeds == resident, std::string("inkling2v ") + quant + " projected embeddings on " + device);
      }
    }
  }
}

std::vector<int32_t> fresh_gen(Engine& e, const std::vector<int32_t>& prompt, int n, bool sampled = false) {
  Session s(&e);
  std::string err;
  if (!s.init(&err)) throw std::runtime_error("session init: " + err);
  return run_gen(s, prompt, n, sampled);
}

// The bytes snapshot_save writes for the session's checkpoint of the first `pos` tokens of `prompt` (its K/V, ring
// slots, recurrent state and hidden row): equal bytes, equal state.
std::vector<uint8_t> checkpoint_bytes(Session& s, const std::vector<int32_t>& prompt, int pos,
                                      const std::vector<interfaces::MediaSpan>* media = nullptr) {
  SnapshotStore store(64ull << 20, 64ull << 10);
  std::string why;
  s.save_to(store, &why);
  const SnapshotStore::Entry* e = store.find(prompt, size_t(pos), size_t(pos - 1), media);
  if (!e) throw std::runtime_error("no checkpoint of " + std::to_string(pos) + " tokens to save (" + why + ")");
  std::vector<uint8_t> out;
  for (size_t i = 0; i < e->at.size(); ++i) {
    const uint64_t n = std::min<uint64_t>(e->piece, e->bytes - i * e->piece);
    const auto* p = static_cast<const uint8_t*>(e->at[i]);
    out.insert(out.end(), p, p + n);
  }
  return out;
}

// Gate 3: a prompt extended from a kept checkpoint decodes as a fresh prefill of the same tokens does, from the same
// state.  A first request asks for the prompt's first `k` tokens and keeps the checkpoint a token before their end,
// as a client sending one conversation's growing prompts does: its last pass is one row, which computes as a round
// (numerics.md: K).  Then a reply long enough to run the sliding-window rings round several times and leave the
// rounds' rollback far behind, one the rollback still reaches, or none (the request prefills only); the whole prompt
// then prefills on from the state before that row, in passes cut off the chunk grid.  A fresh session asked the whole
// prompt with a boundary at the same place (its passes cut there, no reply between) separates a cut's effect from a
// restore's.  `drafted`: the same requests with drafted rounds (gate 4).
void test_extended_prompt(Engine& e, Engine* drafted, const std::string& tag, int k, int n, int out) {
  std::vector<int32_t> whole;
  for (int i = 0; i < n; ++i) whole.push_back(11 + int((uint32_t(i) * 2654435761u) >> 8) % 250);
  const std::vector<int32_t> head(whole.begin(), whole.begin() + k);
  auto session = [](Engine* on) {
    auto s = std::make_unique<Session>(on);
    std::string err;
    if (!s->init(&err)) throw std::runtime_error("session init: " + err);
    return s;
  };
  // The first request: a reply of `reply` tokens, or -1 for none (prefill_only).
  auto ask_head = [&](Session& s, int reply, bool sampled) {
    if (reply >= 0) return (void)run_gen(s, head, reply, sampled, {k - 1}, k - 1);
    GenerateRequest req;
    req.prompt = head;
    req.prefill_only = true;
    req.checkpoints = {k - 1};
    req.keep_checkpoint = k - 1;
    GenerateResult res;
    std::string err;
    if (generate(s, req, [](std::string_view, const int32_t*, int) { return true; }, &res, &err) != 0)
      throw std::runtime_error("generate: " + err);
  };
  for (const bool sampled : {false, true}) {
    const std::string what = tag + (sampled ? ", sampled" : ", greedy");
    auto fresh = session(&e), cut = session(&e);
    const auto want = run_gen(*fresh, whole, out, sampled, {n - 1}, n - 1);
    const auto want_state = checkpoint_bytes(*fresh, whole, n - 1);
    const auto got_cut = run_gen(*cut, whole, out, sampled, {k - 1, n - 1}, n - 1);
    check(same_tokens(got_cut, want) && checkpoint_bytes(*cut, whole, n - 1) == want_state,
          "Gate 3: a fresh prefill cut at " + std::to_string(k - 1) + " == one cut at the grid, tokens and state (" +
              what + ")");
    for (const int reply : {230, 2, -1}) {
      const std::string between = reply < 0 ? "no reply" : "a " + std::to_string(reply) + "-token reply";
      auto grown = session(&e);
      ask_head(*grown, reply, sampled);
      GenerateResult res;
      const auto got = run_gen(*grown, whole, out, sampled, {n - 1}, n - 1, &res);
      check(res.usage.reused_tokens == k - 1,
            "the whole prompt after " + between + " prefills on from before the first request's one-row pass (" +
                res.reuse + ", " + std::to_string(res.usage.reused_tokens) + " of " + std::to_string(k) +
                " reused, " + what + ")");
      check(same_tokens(got, want) && checkpoint_bytes(*grown, whole, n - 1) == want_state,
            "Gate 3: a prompt extended after " + between + " == a fresh prefill of it, tokens and state (" + what +
                ")");
    }
    {
      // A prompt of 10 tokens prefilled only (one pass, a round's rows), then 14: a fresh prefill of those computes
      // them in one round's pass too, so the state is continued.
      const std::vector<int32_t> ten(whole.begin(), whole.begin() + 10), more(whole.begin(), whole.begin() + 14);
      auto warm = session(&e), cold = session(&e);
      GenerateRequest req;
      req.prompt = ten;
      req.prefill_only = true;
      GenerateResult pre, res;
      std::string err;
      if (generate(*warm, req, [](std::string_view, const int32_t*, int) { return true; }, &pre, &err) != 0)
        throw std::runtime_error("generate: " + err);
      const auto got = run_gen(*warm, more, out, sampled, {}, -1, &res);
      check(res.usage.reused_tokens == 10 && same_tokens(got, run_gen(*cold, more, out, sampled)),
            "a prompt continued within a round's rows keeps the state (" + res.reuse + ", " + what + ")");
    }
    if (drafted) {
      auto spec = session(drafted);
      ask_head(*spec, 230, sampled);
      check(same_tokens(run_gen(*spec, whole, out, sampled, {n - 1}, n - 1), want),
            "Gate 4: the extended prompt's drafted rounds == plain decoding (" + what + ")");
    }
  }
}

// Round tails (Session::round_tail) through what moves a session's state, on an engine of 128-row passes; each longer
// prompt is checked against a fresh session: where it resumes, its tokens and its checkpoint's snapshot bytes.
//   * A 266-token prompt (its last pass [256, 266) a round), a 2-token reply, then 270 tokens that leave the reply
//     at once (prefilled only: the rollback to 266 leaves the reply's round a rollback source there): a fresh
//     prefill of 270 computes [256, 270) as one round too, so the state is continued, and its tail still starts at
//     256.  Then 356 tokens resume at 256, not at 266: those 270 and 86 more, 356 that leave them at 266 (inside the
//     tail, where the rollback source is), and, after 270 others that leave them at 266 and are continued there
//     (the tail then [256, 266), then [256, 270) again), those and 86 more.  The same after a 230-token reply: the
//     270 tokens restore the checkpoint at 266 (one ending a tail, through the general restore).
//   * A boundary's checkpoint at 280, then 420 tokens leaving it at 285: the passes from 280 end in one longer than
//     a round's rows, as a fresh prefill's do ([384, 420)).
//   * A stored 384-token snapshot loaded into a fresh session and prefilled to 385 (one row): 385 is not stored, and
//     480 tokens load 384 again.
//   * A round tail [256, 266) after a 2-token reply, then 500 tokens leaving the reply, with a stored snapshot of
//     their first 384: they load it, past the tail.
//   * A boundary in the longer request: 394 tokens (their last pass [384, 394) a round), then 398 with a boundary at
//     320 (a fresh prefill's last pass [320, 398), longer than a round's rows): resuming at 384 would leave 14 rows
//     to a round, so they start over, as an identically cut fresh prefill; 398 without it continue at 394.  The
//     same where a stored 398-token snapshot with its head fails to load beside a whole one of 384.
//   * A last pass starting inside an image's span ([120, 132), 136 tokens: [128, 136)), where no checkpoint can be:
//     300 tokens with the same image start over.
//   * On `small`, an engine of 32-row passes: a round tail [276, 281) after boundaries at 256 and 276, then 309
//     tokens (33 rows from 276 have no passes of 17 to 32 rows: they restart at 256) and 341 (65 rows from 276: 31,
//     17 and 17).
void test_round_tails(Engine& e, Engine* small, const std::string& tag, int out) {
  const int hidden = e.model().desc().hidden;
  std::vector<int32_t> whole;
  for (int i = 0; i < 700; ++i) whole.push_back(11 + int((uint32_t(i) * 2654435761u) >> 8) % 250);
  auto first = [&](int n) { return std::vector<int32_t>(whole.begin(), whole.begin() + n); };
  struct Media {
    std::vector<interfaces::MediaSpan> spans;
    std::vector<float> embeds;
    std::vector<int32_t> rows;
  };
  auto session_on = [&](Engine& on) {
    auto s = std::make_unique<Session>(&on);
    std::string err;
    if (!s->init(&err)) throw std::runtime_error("session init: " + err);
    return s;
  };
  auto session = [&]() { return session_on(e); };
  // n_out < 0: prefill only.
  auto ask = [&](Session& s, const std::vector<int32_t>& prompt, int n_out, std::vector<int32_t> ckps, int keep,
                 const Media* m = nullptr, GenerateResult* result = nullptr, std::vector<int>* passes = nullptr) {
    GenerateRequest req;
    req.prompt = prompt;
    if (passes) req.on_prefill = [passes](int done, int) { passes->push_back(done); };
    req.prefill_only = n_out < 0;
    req.max_new_tokens = n_out < 0 ? 1 : n_out;
    req.ignore_eos = true;
    req.checkpoints = ckps.empty() ? std::vector<int32_t>{int32_t(prompt.size())} : ckps;
    req.keep_checkpoint = keep;
    if (m) {
      req.media_spans = m->spans;
      req.prompt_embeds = m->embeds;
      req.prompt_embed_rows = m->rows;
    }
    GenerateResult res;
    std::string err;
    std::vector<int32_t> tokens;
    if (generate(s, req,
                 [&](std::string_view, const int32_t* ids, int cnt) {
                   tokens.insert(tokens.end(), ids, ids + cnt);
                   return true;
                 },
                 &res, &err) != 0)
      throw std::runtime_error("generate: " + err);
    if (result) *result = res;
    return tokens;
  };
  // A longer prompt `p` on `warm`: it resumes at `at`, and gives the tokens and the state (the checkpoint of
  // `state_at` tokens) of a fresh session asked the same, under the same boundaries (`ckps`; none: one at n - 1,
  // kept).
  auto longer = [&](Session& warm, const std::vector<int32_t>& p, int at, const std::string& what,
                    const Media* m = nullptr, std::vector<int32_t> ckps = {}) {
    const int n = int(p.size());
    const int keep = ckps.empty() ? n - 1 : -1, state_at = ckps.empty() ? n - 1 : n;
    if (ckps.empty()) ckps = {n - 1};
    GenerateResult res;
    const auto got = ask(warm, p, out, ckps, keep, m, &res);
    auto cold = session();
    const auto want = ask(*cold, p, out, ckps, keep, m);
    const auto* spans = m ? &m->spans : nullptr;
    // The fresh session's bytes first, then the warm one's: the order MSVC gave the two operands of the comparison this
    // replaced, now fixed, so a backend whose saved bytes depend on which session ran last fails the same way everywhere.
    const auto cold_state = checkpoint_bytes(*cold, p, state_at, spans);
    const auto warm_state = checkpoint_bytes(warm, p, state_at, spans);
    const bool resumed = res.usage.reused_tokens == at, same = same_tokens(got, want), state = warm_state == cold_state;
    check(resumed && same && state,
          what + ": " + std::to_string(n) + " tokens resume at " + std::to_string(at) + " and give a fresh prefill's "
              "tokens and state (" + res.reuse + ", " + std::to_string(res.usage.reused_tokens) + " reused, " + tag +
              ")");
    if (!(resumed && same && state)) {
      // Which part: the resume point, the tokens, or the snapshot (its size alone says whether a part is missing).
      size_t first = 0;
      while (first < std::min(warm_state.size(), cold_state.size()) && warm_state[first] == cold_state[first]) ++first;
      std::fprintf(stderr,
                   "     which: resume %s, tokens %s, state %s (snapshot %zu bytes warm, %zu fresh, first differing "
                   "byte %zu)\n",
                   resumed ? "same" : "differs", same ? "same" : "differ", state ? "same" : "differs",
                   warm_state.size(), cold_state.size(), state ? size_t(0) : first);
    }
    return res;
  };

  {
    // A session's snapshot is its state's alone: the bytes it saves right after its own request, again after another
    // session's request on the same engine (whatever plan and residency that one left live: a paged strata copy is
    // bound only while the live plan keeps it), and the other session's for the same request, are the same.
    auto a = session(), b = session();
    const auto p = first(300);
    ask(*a, p, out, {299}, 299);
    const auto right_after = checkpoint_bytes(*a, p, 299);
    ask(*b, p, out, {299}, 299);
    const auto after_other = checkpoint_bytes(*a, p, 299), other = checkpoint_bytes(*b, p, 299);
    check(right_after == after_other && other == right_after,
          "a snapshot's bytes are its session's state: saved after its request, after another session's, and that "
          "session's (" + std::to_string(right_after.size()) + ", " + std::to_string(after_other.size()) + ", " +
              std::to_string(other.size()) + " bytes, " + tag + ")");
  }
  const char* const thens[] = {"270 and 86 more", "356 leaving them at 266", "270 continued at 266 and 86 more"};
  for (const int reply : {2, 230})
    for (int then = 0; then < 3; ++then) {
      const std::string what = "a round tail after a " + std::to_string(reply) + "-token reply, " + thens[then];
      auto warm = session();
      const auto said = ask(*warm, first(266), reply, {}, -1);
      std::vector<int32_t> b = first(266);
      b.push_back(said.at(0) == 30 ? 31 : 30);  // leaves the reply at its first token
      b.insert(b.end(), whole.begin() + 267, whole.begin() + 270);
      GenerateResult res;
      ask(*warm, b, -1, {}, -1, nullptr, &res);
      check(res.usage.reused_tokens == 266, what + ": 270 tokens a fresh prefill computes [256, 270) of in one "
                                                   "round's pass keep the 266 (" + res.reuse + ", " + tag + ")");
      std::vector<int32_t> c = first(266);
      c.push_back(b[266] == 40 ? 41 : 40);  // leaves b at 266
      if (then == 0) {
        c = b;
      } else if (then == 2) {
        c.insert(c.end(), whole.begin() + 267, whole.begin() + 270);
        ask(*warm, c, -1, {}, -1, nullptr, &res);
        check(res.usage.reused_tokens == 266, what + ": 270 others a fresh prefill computes [256, 270) of in one "
                                                     "round's pass are continued at 266 (" + res.reuse + ", " + tag +
                                                     ")");
      }
      c.insert(c.end(), whole.begin() + int(c.size()), whole.begin() + 356);
      longer(*warm, c, 256, what);
    }
  {
    // A boundary's checkpoint at 280, then 420 tokens leaving it at 285: a fresh prefill's last pass [384, 420) is
    // longer than a round's rows, so the passes from 280 end with one too: [280, 403), [403, 420).
    auto warm = session();
    ask(*warm, first(300), -1, {280}, -1);
    std::vector<int32_t> p = first(285);
    p.push_back(whole[285] == 50 ? 51 : 50);
    p.insert(p.end(), whole.begin() + 286, whole.begin() + 420);
    std::vector<int> passes;
    GenerateResult res;
    const auto got = ask(*warm, p, out, {420}, -1, nullptr, &res, &passes);
    auto cold = session();
    const auto want = ask(*cold, p, out, {420}, -1);
    const auto cold_state = checkpoint_bytes(*cold, p, 420);  // as longer(): the fresh session's first
    const auto warm_state = checkpoint_bytes(*warm, p, 420);
    const bool resumed = res.usage.reused_tokens == 280, cut = passes == std::vector<int>{280, 403, 420},
               same = same_tokens(got, want), state = warm_state == cold_state;
    check(resumed && cut && same && state,
          "a restart at 280 for 420 tokens ends in a pass longer than a round's rows, as a fresh prefill does, and gives "
          "its tokens and state (" + res.reuse + ", " + tag + ")");
    if (!(resumed && cut && same && state))
      std::fprintf(stderr, "     which: resume %s, passes %s, tokens %s, state %s (snapshot %zu bytes warm, %zu fresh)\n",
                   resumed ? "same" : "differs", cut ? "same" : "differ", same ? "same" : "differ",
                   state ? "same" : "differs", warm_state.size(), cold_state.size());
  }
  {
    SnapshotStore stored(64ull << 20, 64ull << 10);
    auto writer = session();
    ask(*writer, first(384), -1, {}, -1);
    std::string why;
    check(writer->save_to(stored, &why) == 384, "the 384-token snapshot is stored (" + why + ", " + tag + ")");
    auto warm = session();
    warm->set_store(&stored);
    GenerateResult res;
    ask(*warm, first(385), -1, {}, -1, nullptr, &res);
    SnapshotStore again(64ull << 20, 64ull << 10);
    warm->save_to(again, &why);
    check(res.usage.reused_tokens == 384 && !again.find(first(385), 385, 384),
          "a stored snapshot then one row: the 385 is not stored (" + res.reuse + ", " + tag + ")");
    longer(*warm, first(480), 384, "a round tail after a stored snapshot");
  }
  {
    // A round tail [256, 266) after a 2-token reply, then 500 tokens that leave the reply at once, with a stored
    // snapshot of their first 384 (a fresh prefill's last pass [384, 500)): one pass of 116 rows follows it.
    SnapshotStore stored(64ull << 20, 64ull << 10);
    auto warm = session();
    const auto said = ask(*warm, first(266), 2, {}, -1);
    std::vector<int32_t> p = first(266);
    p.push_back(said.at(0) == 30 ? 31 : 30);
    p.insert(p.end(), whole.begin() + 267, whole.begin() + 500);
    auto writer = session();
    ask(*writer, std::vector<int32_t>(p.begin(), p.begin() + 384), -1, {}, -1);
    std::string why;
    check(writer->save_to(stored, &why) == 384, "the 384-token snapshot is stored (" + why + ", " + tag + ")");
    warm->set_store(&stored);
    longer(*warm, p, 384, "a round tail [256, 266), then a stored snapshot past it", nullptr, {500});
    warm->set_store(nullptr);
  }
  {
    auto cut = session(), plain = session();
    ask(*cut, first(394), -1, {}, -1);
    ask(*plain, first(394), -1, {}, -1);
    longer(*cut, first(398), 0, "a round tail [384, 394), then a boundary at 320", nullptr, {320, 398});
    GenerateResult without;
    const auto got = ask(*plain, first(398), out, {}, -1, nullptr, &without);
    auto cold = session();
    check(without.usage.reused_tokens == 394 && same_tokens(got, ask(*cold, first(398), out, {}, -1)),
          "398 tokens without that boundary continue at 394, as a fresh prefill computes [384, 398) (" +
              without.reuse + ", " + tag + ")");
  }
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("flyx-inkling2-test-" + std::to_string(os::process_id()));
  {
    // The same with a stored snapshot of all 398 tokens and their head, whose read fails, beside a whole one of their
    // first 384: that one would leave 14 rows to a round as well, so they start over.
    SnapshotStore disk(0, 4096);
    std::string err, why;
    const auto utf8 = dir.u8string();
    check(disk.set_disk({utf8.begin(), utf8.end()}, 64u << 20, &err), "a disk store (" + err + ", " + tag + ")");
    auto short_writer = session(), head_writer = session();
    ask(*short_writer, first(384), -1, {}, -1);
    ask(*head_writer, first(398), -1, {320, 398}, -1);
    const int kept = short_writer->save_to(disk, &why), kept_head = head_writer->save_to(disk, &why);
    disk.settle();
    const auto* head = disk.find(first(398), 398, 397, nullptr, /*require_head=*/true);
    bool broken = kept == 384 && kept_head == 398 && head && !head->file.empty();
    if (broken) {
      std::fstream file(fs::path(std::u8string(head->file.begin(), head->file.end())),
                        std::ios::binary | std::ios::in | std::ios::out);
      file.put('!');
      broken = file.good();
    }
    check(broken, "snapshots of 384 and of 398 tokens with their head are on disk, the second broken (" + why + ", " +
                      tag + ")");
    auto cut = session();
    ask(*cut, first(394), -1, {}, -1);
    cut->set_store(&disk);
    const auto res = longer(*cut, first(398), 0, "a round tail [384, 394), a boundary at 320, a broken stored 398",
                            nullptr, {320, 398});
    check(res.reuse.find("incomplete snapshot") != std::string::npos,
          "the broken snapshot of 398 tokens was tried first (" + res.reuse + ", " + tag + ")");
    cut->set_store(nullptr);
  }
  fs::remove_all(dir);
  if (small) {
    // Passes of 32 rows: 281 tokens with boundaries at 256 and 276 end in a round tail [276, 281).  Then 309 tokens (a
    // fresh prefill's last pass [288, 309)): no passes of 17 to 32 rows hold the 33 from 276, so they restart at the
    // boundary before, in passes [256, 288), [288, 309).  And 341 ([320, 341)): from 276, passes of 31, 17 and 17.
    for (const int n : {309, 341}) {
      auto warm = session_on(*small), cold = session_on(*small);
      ask(*warm, first(281), -1, {256, 276}, -1);
      const auto p = first(n);
      std::vector<int> passes;
      GenerateResult res;
      const auto got = ask(*warm, p, out, {n}, -1, nullptr, &res, &passes);
      const auto want = ask(*cold, p, out, {n}, -1);
      const auto expect = n == 309 ? std::vector<int>{256, 288, 309} : std::vector<int>{276, 307, 324, 341};
      std::string ran;
      for (const int at : passes) ran += (ran.empty() ? "" : " ") + std::to_string(at);
      check(res.usage.reused_tokens == expect.front() && passes == expect && same_tokens(got, want) &&
                checkpoint_bytes(*warm, p, n) == checkpoint_bytes(*cold, p, n),
            "passes of 32 rows: a round tail [276, 281), then " + std::to_string(n) + " tokens prefilled from " +
                std::to_string(expect.front()) + " in passes longer than a round's rows, as a fresh prefill's last "
                "one, with its tokens and state (" + res.reuse + "; passes ending " + ran + ", " + tag + ")");
    }
  }
  {
    Media m;
    interfaces::MediaSpan span;
    span.token_pos = 120;
    span.n_tokens = 12;
    span.n_embeds = 12;
    for (int i = 0; i < 32; ++i) span.sha256[size_t(i)] = uint8_t(i * 7 + 1);
    m.spans = {span};
    for (int r = 0; r < 12; ++r) {
      m.rows.push_back(120 + r);
      for (int d = 0; d < hidden; ++d) m.embeds.push_back(0.02f * std::sin(0.37f * float(r * hidden + d)));
    }
    auto warm = session();
    ask(*warm, first(136), -1, {}, -1, &m);
    longer(*warm, first(300), 0, "a round tail starting inside an image's span", &m);
  }
}
// The logits of n greedy plain rounds after the prompt, on the CUDA backend under these options.
std::vector<float> round_logits(const std::filesystem::path& path, const std::string& opts,
                                const std::vector<int32_t>& prompt, int n) {
  auto e = load_engine(path.string(), "cuda", {.backend_opts = opts});
  Session s(e.get());
  std::string err;
  if (!s.init(&err)) throw std::runtime_error("session init: " + err);
  const auto* api = e->api();
  const int vocab = e->model().desc().vocab;
  flyx_gen_params plain{};
  plain.top_p = 1.f;
  flyx_round_result r{};
  if (api->prefill(e->prefill_plan(), s.seq(), prompt.data(), int(prompt.size()), &plain) || api->read(s.seq(), &r))
    throw std::runtime_error(api->last_error());
  std::vector<float> logits;
  for (int i = 0; i < n; ++i) {
    if (api->launch(e->round_plan(0), s.seq(), &plain) || api->read(s.seq(), &r))
      throw std::runtime_error(api->last_error());
    logits.resize(logits.size() + size_t(vocab));
    if (api->logits(s.seq(), 0, logits.data() + logits.size() - vocab)) throw std::runtime_error(api->last_error());
  }
  return logits;
}

// The CPU path's ggml arithmetic against resident experts on the tiny models (8-bit inputs on NVFP4 and Q8_0): measured
// 0.0047 on the BF16 trunk and 0.0004 on mixed weights (RTX 5070 Ti, AVX2 and AVX-512 the same bits).
constexpr double kCpuKlBf16Trunk = 1e-2, kCpuKlMixed = 1e-3;

// Gate 2 on every row of a round: a fused round's producers, each writing what
// the next GEMM reads, against the generic layers.  All of a four-row round's
// logits, with its last draft rejected, then the next round's, and the round
// after a rewind into the accepted ones.
// kl_limit bounds the placements with every expert on the GPU and cpu_kl_limit those with experts on the CPU, whose
// arithmetic (the CPU path's own, or the hybrid's timing-dependent fast sums) is its own.  extra: options before
// each placement's; exact: every placement's logits the resident ones bit for bit instead (only where the path
// computes the same bits at every placement: the mapped path).
void test_fused_rounds(const std::filesystem::path& path, const std::string& model, const std::vector<int32_t>& prompt,
                       double kl_limit, double cpu_kl_limit, const std::string& extra = "", bool exact = false) {
  std::vector<int32_t> want;
  std::vector<float> resident_logits, generic_logits;
  for (const std::string fusion :
       {"fusion=0", "fusion=1", "fusion=0,gpu_experts=2", "fusion=1,gpu_experts=2", "fusion=0,gpu_experts=0",
        "fusion=1,gpu_experts=0", "fusion=0,gpu_experts=2,expert_prefill_min=2",
        "fusion=1,gpu_experts=2,expert_prefill_min=2", "fusion=0,gpu_experts=0,expert_prefill_min=2",
        "fusion=1,gpu_experts=0,expert_prefill_min=2"}) {
    const std::string opts = "head_cert=0,blocks=packed," + extra + fusion;
    auto e = load_engine(path.string(), "cuda", {.speculative = true, .lookup = true, .backend_opts = opts});
    if (e->lookup_widths().empty() || e->lookup_widths().front() != 3 || e->widths().front() != 0)
      throw std::runtime_error("missing plain or three-draft test plan");
    const int vocab = e->model().desc().vocab;
    if (want.empty()) want = fresh_gen(*e, prompt, 5);
    if (want.size() != 5) throw std::runtime_error("missing reference continuation");

    Session s(e.get());
    std::string err;
    if (!s.init(&err)) throw std::runtime_error("session init: " + err);
    const auto* api = e->api();
    const int prefix = int(prompt.size());
    flyx_gen_params plain{};
    plain.top_p = 1.f;
    flyx_round_result r{};
    if (api->prefill(e->prefill_plan(), s.seq(), prompt.data(), prefix, &plain) || api->read(s.seq(), &r))
      throw std::runtime_error(api->last_error());
    bool matches = r.n_tokens == 1 && r.tokens[0] == want[0];
    std::vector<float> logits;
    auto round = [&](flyx_plan* p, const flyx_gen_params& g, int rows) {
      if (api->launch(p, s.seq(), &g) || api->read(s.seq(), &r)) throw std::runtime_error(api->last_error());
      for (int row = 0; row < rows; ++row) {
        const size_t at = logits.size();
        logits.resize(at + vocab);
        if (api->logits(s.seq(), row, logits.data() + at)) throw std::runtime_error(api->last_error());
      }
    };

    // Force rejection of only the last draft, then read the history folded from
    // the three accepted inputs.
    const int32_t drafts[] = {want[1], want[2], (want[3] + 1) % vocab};
    flyx_gen_params given = plain;
    given.drafts = drafts;
    given.n_drafts = 3;
    given.drafts_at = prefix + 1;
    round(e->lookup_plan(0), given, 4);
    matches = matches && r.n_accepted == 2 && r.n_tokens == 3 && std::equal(r.tokens, r.tokens + 3, want.begin() + 1);
    round(e->round_plan(0), plain, 1);
    matches = matches && r.n_tokens == 1 && r.tokens[0] == want[4];
    if (api->rewind(s.seq(), prefix + 1, want[1]) != 1) throw std::runtime_error("rewinding inside the round");
    round(e->round_plan(0), plain, 1);
    matches = matches && r.n_tokens == 1 && r.tokens[0] == want[2] &&
              std::memcmp(logits.data() + vocab, logits.data() + 5 * vocab, vocab * sizeof(float)) == 0;
    if (resident_logits.empty()) resident_logits = logits;
    if (fusion.compare(0, 8, "fusion=0") == 0) generic_logits = logits;
    check(matches && logits == generic_logits, model +
                                                   ": greedy tokens, rewind and all six rows of fused logits match "
                                                   "generic at this placement (" +
                                                   fusion + ")");

    // A one-ulp change in an expert sum can cross a quantization boundary in a
    // later layer. Compare every token probability across placements, including
    // the rejected row, and require each top-1.
    double worst_kl = 0;
    bool same_top1 = true;
    for (size_t row = 0; row < logits.size(); row += vocab) {
      const float* a = resident_logits.data() + row;
      const float* b = logits.data() + row;
      const auto ia = std::max_element(a, a + vocab) - a;
      const auto ib = std::max_element(b, b + vocab) - b;
      same_top1 &= ia == ib;
      double za = 0, zb = 0, delta = 0;
      for (int i = 0; i < vocab; ++i) {
        const double x = double(a[i]) - a[ia], y = double(b[i]) - b[ib];
        const double p = std::exp(x);
        za += p;
        zb += std::exp(y);
        delta += p * (x - y);
      }
      const double kl = delta / za + std::log(zb / za);
      worst_kl = std::isfinite(kl) ? std::max(worst_kl, kl) : INFINITY;
    }
    const double limit = fusion.find("gpu_experts") == std::string::npos ? kl_limit : cpu_kl_limit;
    check(same_top1, model + ": every row matches resident top-1 (" + fusion + ")");
    if (exact)
      check(logits == resident_logits, model + ": every row's logits the resident ones bit for bit (" + extra + fusion +
                                           ")");
    else
      check(worst_kl <= limit, model + ": maximum KL " + std::to_string(worst_kl) + " against resident, at most " +
                                   std::to_string(limit) + " (" + fusion + ")");
  }
}

// Numerics class K with experts on the CPU: a prompt pass of more than 16 rows stages its cold experts to the GPU's
// prompt kernels whatever expert_prefill_min says, so the prompt's last row has the same logits after one pass of 56
// rows as after passes of 32 and 24 rows (with the threshold at 32, the 24-row pass once kept them on the CPU).
void test_cpu_experts_prompt_split(const std::filesystem::path& path, const std::string& model) {
  std::vector<int32_t> prompt;
  for (int i = 0; i < 56; ++i) prompt.push_back(10 + (i * 11) % 240);
  auto e = load_engine(path.string(), "cuda",
                       {.prefill_chunk = 64, .backend_opts = "head_cert=0,gpu_experts=2,expert_prefill_min=32"});
  const auto* api = e->api();
  const int vocab = e->model().desc().vocab;
  std::vector<float> logits[2];
  for (int split = 0; split < 2; ++split) {
    Session s(e.get());
    std::string err;
    if (!s.init(&err)) throw std::runtime_error("session init: " + err);
    flyx_gen_params plain{};
    plain.top_p = 1.f;
    flyx_round_result r{};
    const int first = split ? 32 : int(prompt.size());
    if (split && api->prefill(e->prefill_plan(), s.seq(), prompt.data(), first, nullptr))
      throw std::runtime_error(api->last_error());
    if (api->prefill(e->prefill_plan(), s.seq(), prompt.data() + (split ? first : 0),
                     int(prompt.size()) - (split ? first : 0), &plain) ||
        api->read(s.seq(), &r))
      throw std::runtime_error(api->last_error());
    logits[split].resize(size_t(vocab));
    if (api->logits(s.seq(), 0, logits[split].data())) throw std::runtime_error(api->last_error());
  }
  check(std::memcmp(logits[0].data(), logits[1].data(), size_t(vocab) * sizeof(float)) == 0,
        model + ": experts on the CPU, a prompt in passes of 32 and 24 rows == in one pass of 56 (class K)");
}

void test_unresolved_layer_major_limit(const std::filesystem::path& dir) {
  TinySpec spec;
  spec.H = 256;
  spec.inter = 512;
  spec.n_experts = 8;
  const auto path = dir / "tiny_inkling2_layer_major_limit.gguf";
  write_tiny_inkling2(path, spec, false, 2104);
  // 32 rows is below the minimum automatic sub-pass. The model can stage experts, but auto has no chosen sub-pass.
  auto e = load_engine(path.string(), "cuda",
                       {.prefill_chunk = 32, .backend_opts = "head_cert=0,expert_profile=0,expert_path=mapped,"
                                                           "gpu_experts=4,prefill_layer_major=auto"});
  flyx_plan* pass = nullptr;
  const auto* api = e->api();
  const int rc = plan::lower_prefill(api, e->bmodel(), e->model(), 65536, &pass);
  check(rc != 0 && std::string(api->last_error()).find("prefill passes of 65536 rows") != std::string::npos,
        "unresolved auto layer-major refuses an oversized pass before allocating its buffers");
  if (pass) api->plan_free(pass);
  check(api->prefill_rows_like(e->bmodel(), 4096, 1) > 4096,
        "lowering a legal plain pass still prepares the automatic layer-major width probe");
}

// Layer-major prompt passes (option prefill_layer_major; numerics class K): a pass of more rows than a sub-pass runs
// each node of the plan over its sub-passes in turn, an offloaded MoE's cold experts staged once for all of them, the
// buffers a node leaves to the next in a slot a sub-pass (on the CPU path a projection's cold experts staged as one bank
// and launched once, which passes of their own stage and launch a bank at a time).  Every sub-pass has more than 16
// rows, so every row has the
// bits a pass of any length gives it: the prompt's last logits after one layer-major pass of 300 rows (5 sub-passes
// of 60), and after two (200 rows, then 100), equal those after passes of 64 rows, and so do the greedy tokens, with
// every expert on the GPU, with cold experts mapped, on the CPU path, with the K/V in host memory read through staging
// windows (the copies ahead of a sub-pass hold what the sub-passes before it wrote) or pageable (each sub-pass's rows
// moved to host memory after its attention), fused and generic, plain and with
// DSpark (its taps and context a sub-pass at a time).  The pass's buffers take less than a plain pass of as many rows.
void test_layer_major_prefill(const std::filesystem::path& dir, const TinySpec& base) {
  TinySpec wide = base;  // the mapped path's planes span VMM pages (test_mapped_experts)
  wide.H = 256;
  wide.inter = 512;
  wide.n_experts = 8;
  const auto path = dir / "tiny_inkling2_layer_major.gguf";
  write_tiny_inkling2(path, wide, false, 2104);
  const auto draft = dir / "tiny_inkling2_layer_major_dspark.gguf";
  write_tiny_dspark(draft, wide, false, 3104);
  std::vector<int32_t> prompt;
  for (int i = 0; i < 300; ++i) prompt.push_back(10 + (i * 13) % 240);
  struct Place {
    const char* what;
    std::string opts;
    bool host_kv;
    std::string kv_method = "exact";
  };
  const Place places[] = {{"every expert on the GPU", "", false},
                          {"cold experts mapped", ",gpu_experts=4", false},
                          {"cold experts on the CPU path", ",expert_path=cpu,gpu_experts=4", false},
                          // passes of 64 stage the cold experts a bank an expert, the layer-major pass them all at once
                          {"cold experts on the CPU path, banks of one expert",
                           ",expert_path=cpu,gpu_experts=4,expert_bank_experts=1", false},
                          {"K/V in host memory, staging windows", ",gpu_experts=4,stage_window=64", true},
                          // pageable host K/V (WDDM's overflow): each sub-pass's rows to host memory after its attention
                          {"K/V in pageable host memory", ",gpu_experts=4,stage_window=64,pageable_kv=on,"
                           "strata_denom=8,strata_least=1", true, "strata"}};
  for (size_t pi = 0; pi < std::size(places); ++pi) {
    const Place& place = places[pi];
    for (const std::string fusion : {",fusion=0", ",fusion=1"})
      for (const bool drafted : {false, true}) {
        // Every placement runs fusion=1 (plain and DSpark). Gate 2 (fusion=0 == fusion=1) covers each orthogonal
        // mechanism (resident GPU, mapped cold, CPU cold, host KV staging) plus mapped+DSpark without multiplying
        // every redundant combination by 4x.
        if (fusion == ",fusion=0") {
          if (drafted && pi != 1) continue;
          if (!drafted && (pi == 3 || pi == 5)) continue;
        }
        const std::string opts = "head_cert=0,expert_profile=0" + place.opts + fusion;
        const std::string what = std::string(" (") + place.what + fusion + (drafted ? ", DSpark)" : ")");
        auto engine = [&](int chunk, const std::string& extra) {
          LoadOpts o;
          o.prefill_chunk = chunk;
          o.backend_opts = opts + extra;
          if (place.host_kv) {
            o.kv = FLYX_KV_FP8;
            o.kv_gpu = 0;
            o.kv_ram = 256ll << 20;
          }
          o.kv_method = place.kv_method;
          if (drafted) {
            o.speculative = true;
            o.drafter = "dspark";
            o.drafter_files = {draft.string()};
          }
          return load_engine(path.string(), "cuda", o);
        };
        auto last_logits = [&](Engine& e, const std::vector<int>& ends) {
          Session sess(&e);
          std::string err;
          if (!sess.init(&err)) throw std::runtime_error("session init: " + err);
          const auto* api = e.api();
          flyx_gen_params plain{};
          plain.top_p = 1.f;
          flyx_round_result r{};
          for (size_t i = 0, at = 0; i < ends.size(); at = size_t(ends[i++]))
            if (api->prefill(e.prefill_plan(), sess.seq(), prompt.data() + at, ends[i] - int(at),
                             i + 1 == ends.size() ? &plain : nullptr))
              throw std::runtime_error(api->last_error());
          if (api->read(sess.seq(), &r)) throw std::runtime_error(api->last_error());
          std::vector<float> logits(size_t(e.model().desc().vocab));
          if (api->logits(sess.seq(), 0, logits.data())) throw std::runtime_error(api->last_error());
          return logits;
        };
        auto passes = engine(64, "");
        auto layered = engine(320, ",prefill_layer_major=64");
        const auto want = last_logits(*passes, {64, 128, 192, 256, 300});
        check(last_logits(*layered, {300}) == want,
              "layer-major: one pass of 300 rows in 5 sub-passes, the last logits those of passes of 64" + what);
        check(last_logits(*layered, {200, 300}) == want,
              "layer-major: passes of 200 and 100 rows, the last logits those of passes of 64" + what);
        const auto tokens = fresh_gen(*passes, prompt, 8);
        const auto layered_tokens = fresh_gen(*layered, prompt, 8);
        check(tokens.size() == 8 && layered_tokens == tokens, "layer-major: the greedy tokens of passes of 64" + what);
        if (place.host_kv) {
          // A cut after the first sub-passes forces both the FP8 rows and their scales to
          // survive a new plan. The final prefill logits alone cannot detect missing scales.
          Session cut(layered.get());
          std::string err;
          if (!cut.init(&err)) throw std::runtime_error("session init: " + err);
          const std::vector<int32_t> cuts = {64, 128, 192, 256, 300};
          check(run_gen(cut, prompt, 8, false, cuts) == tokens,
                "layer-major: checkpoint cuts preserve the greedy tokens of passes of 64" + what);
        }
        if (fusion == ",fusion=1" && !drafted) {
          flyx_memory_info one{}, lm{};
          auto whole = engine(320, "");
          const bool read = whole->api()->memory(whole->bmodel(), &one) == 0 &&
                            layered->api()->memory(layered->bmodel(), &lm) == 0;
          // Class 5 (paged row_result) deletes carried row-bank slabs from the static prefill_slab (leaving only
          // tokens/choice/feats, which rounds to 1 VMM granule for tiny models), so layer-major never takes more
          // static workspace than plain (lm.workspace <= one.workspace).
          check(read && lm.workspace <= one.workspace,
                "layer-major: a pass of 320 rows' buffers take at most a plain pass's (" +
                    std::to_string(lm.workspace) + " <= " + std::to_string(one.workspace) + " bytes)" + what);
        }
      }
  }

  // Gate 4: prefill_layer_major=auto widens plain and DSpark to different pass widths (their dry workspace
  // carves differ), so Engine::layer_major_passes() must preserve the shared pre-widening round-tail grid
  // (prefill_base). Prompts of length rows_draft + 5 and base + 5 must yield bit-identical prefill logits and
  // identical greedy + sampled tokens between plain, DSpark, and the un-widened base load.
  {
    const int base_chunk = 256;
    const std::string base_opts = "head_cert=0,expert_profile=0,gpu_experts=4";
    auto plain_base = load_engine(
        path.string(), "cuda",
        {.max_ctx = 1536, .prefill_chunk = base_chunk, .kv_method = "exact", .backend_opts = base_opts});
    auto plain_auto = load_engine(path.string(), "cuda",
                                  {.max_ctx = 1536,
                                   .prefill_chunk = base_chunk,
                                   .kv_method = "exact",
                                   .backend_opts = base_opts + ",prefill_layer_major=auto"});
    auto dspark_auto = load_engine(path.string(), "cuda",
                                   {.speculative = true,
                                    .max_ctx = 1536,
                                    .prefill_chunk = base_chunk,
                                    .kv_method = "exact",
                                    .drafter = "dspark",
                                    .drafter_files = {draft.string()},
                                    .backend_opts = base_opts + ",prefill_layer_major=auto"});
    const int w_plain = plain_auto->prefill_chunk();
    const int w_draft = dspark_auto->prefill_chunk();
    // Class 5 removed carried row-bank slabs (x, res_bank) from the static prefill_slab, so plain now has
    // zero carried row-bank overhead while DSpark still carries its feats tap buffer; the invariant that
    // matters is that both widen past base with bit-identical logits and greedy tokens (below).
    check(w_plain > base_chunk && w_draft > base_chunk,
          "layer-major auto: both plain and DSpark widen past base (plain=" + std::to_string(w_plain) +
              ", dspark=" + std::to_string(w_draft) + ", base=" + std::to_string(base_chunk) + ")");
    check(plain_auto->prefill_base() == base_chunk && dspark_auto->prefill_base() == base_chunk,
          "layer-major auto: both plain and DSpark preserve prefill_base=" + std::to_string(base_chunk) +
              " (plain=" + std::to_string(plain_auto->prefill_base()) +
              ", dspark=" + std::to_string(dspark_auto->prefill_base()) + ")");
    auto prefill_logits = [&](Engine& e, const std::vector<int32_t>& p) {
      Session s(&e);
      std::string err;
      if (!s.init(&err)) throw std::runtime_error("session init: " + err);
      (void)run_gen(s, p, 1, false);
      std::vector<float> logits(size_t(e.model().desc().vocab));
      if (e.api()->logits(s.seq(), 0, logits.data()) != 0) throw std::runtime_error("logits failed");
      return logits;
    };
    for (const int plen : {w_draft + 5, base_chunk + 5}) {
      std::vector<int32_t> p(static_cast<size_t>(plen));
      for (int i = 0; i < plen; ++i) p[size_t(i)] = 10 + (i * 19 + (i / 11) * 7) % 240;
      const std::string tag = "layer-major auto Gate 4 (prompt=" + std::to_string(plen) + ")";
      const auto base_logits = prefill_logits(*plain_base, p);
      const auto plain_logits = prefill_logits(*plain_auto, p);
      const auto draft_logits = prefill_logits(*dspark_auto, p);
      check(plain_logits == base_logits && draft_logits == base_logits, tag + ": bit-identical prefill logits");
      const auto base_greedy = fresh_gen(*plain_base, p, 16, false);
      check(same_tokens(fresh_gen(*plain_auto, p, 16, false), base_greedy) &&
                same_tokens(fresh_gen(*dspark_auto, p, 16, false), base_greedy),
            tag + ": identical greedy tokens (plain_auto == dspark_auto == base)");
      const auto base_sampled = fresh_gen(*plain_base, p, 16, true);
      check(same_tokens(fresh_gen(*plain_auto, p, 16, true), base_sampled) &&
                same_tokens(fresh_gen(*dspark_auto, p, 16, true), base_sampled),
            tag + ": identical sampled tokens (plain_auto == dspark_auto == base)");
    }
  }
}

// A prompt pass of 16 rows or fewer takes the rounds' expert kernels with experts on the CPU too.  The resident
// experts' down projection there runs a row a routed pair (top_k 1), so it names the pass's rows (Launch::pass_rows):
// without them a pass of 12 rows (24 pairs) took the prompt kernel (moe_mmq) on the MXFP4 and Q2_0 layers.  With
// moe_mmq=0 no pass takes it, so the prompt's last row has the same logits either way.
// A block drafter's weights as one manifest object per part (its shared weights, then each layer's) on the CUDA paged
// weights path (cold experts mapped: the load's weights are movable objects): DSpark (3 layers), DFlash2 (2 layers)
// and both together (--drafter all) each publish 1 + layers parts with distinct keys and backend-packed bytes, the
// shared target embedding and head no more than without a drafter, and the drafted tokens are plain decoding's,
// greedy and seeded sampling (Gate 4).
void test_drafter_parts(const std::filesystem::path& dir, const TinySpec& base) {
  TinySpec wide = base;
  wide.H = 256;
  wide.inter = 512;
  wide.n_experts = 8;
  const auto path = dir / "tiny_inkling2_drafter_parts.gguf";
  write_tiny_inkling2(path, wide, false, 2104);
  const auto dspark = dir / "tiny_inkling2_drafter_parts_dspark.gguf";
  write_tiny_dspark(dspark, wide, false, 3104);
  const auto dflash = dir / "tiny_inkling2_drafter_parts_dflash2.gguf";
  write_tiny_dflash2_gguf(dflash, wide, false, /*padded_codebook=*/true, 5105);
  std::vector<int32_t> prompt;
  for (int i = 0; i < 200; ++i) prompt.push_back(10 + (i * 13) % 240);
  const std::string opts = "head_cert=0,expert_profile=0,gpu_experts=4";
  auto plain = load_engine(path.string(), "cuda", {.prefill_chunk = 64, .backend_opts = opts});
  const auto greedy = fresh_gen(*plain, prompt, 16, false);
  const auto sampled = fresh_gen(*plain, prompt, 16, true);
  auto manifest_of = [](Engine& e, bool spec) {
    interfaces::ManifestRequest r;
    r.phase = interfaces::ManifestPhase::decode;
    r.round_rows = 8;
    r.context = 256;
    r.speculation = spec;
    return e.build_adjusted_manifest(r);
  };
  auto shared_bytes = [](const interfaces::ResourceManifest& m) {
    uint64_t b = 0;
    for (const auto& o : m.objects)
      if (o.kind == interfaces::ObjectKind::embed_weights || o.kind == interfaces::ObjectKind::head_weights) b += o.bytes;
    return b;
  };
  const uint64_t plain_shared = shared_bytes(manifest_of(*plain, false));
  struct Case {
    const char* what;
    std::string drafter;
    std::vector<std::string> files;
    int parts;
  };
  const Case cases[] = {{"DSpark", "dspark", {dspark.string()}, 1 + 3},
                        {"DFlash2", "dflash2", {dflash.string()}, 1 + 2},
                        {"DSpark + DFlash2", "all", {dspark.string(), dflash.string()}, (1 + 3) + (1 + 2)}};
  for (const Case& c : cases) {
    auto e = load_engine(path.string(), "cuda",
                         {.speculative = true, .prefill_chunk = 64, .drafter = c.drafter, .drafter_files = c.files,
                          .backend_opts = opts});
    const std::string what = std::string(" (") + c.what + ")";
    check(e->has_paged_resource_plan(), "the paged weights path is taken (cold experts mapped)" + what);
    const auto m = manifest_of(*e, true);
    std::vector<const interfaces::ResourceObject*> parts;
    for (const auto& o : m.objects)
      if (o.kind == interfaces::ObjectKind::drafter_weights) parts.push_back(&o);
    std::set<uint64_t> keys;
    bool numbered = int(parts.size()) == c.parts;
    for (size_t k = 0; numbered && k < parts.size(); ++k) {
      numbered = parts[k]->part == int(k) && parts[k]->bytes > 0;
      keys.insert(parts[k]->key);
    }
    check(numbered && int(keys.size()) == c.parts,
          "one drafter_weights object per part, numbered, each with bytes and its own key (" +
              std::to_string(parts.size()) + " of " + std::to_string(c.parts) + ")" + what);
    int round_parts = 0;
    for (const auto& st : m.steps)
      if (st.kind == interfaces::StepKind::drafter_round)
        for (const auto& u : st.uses) round_parts += m.objects[size_t(u.object)].kind == interfaces::ObjectKind::drafter_weights;
    check(round_parts == c.parts, "the round reads every part" + what);
    check(shared_bytes(m) == plain_shared, "the embedding and head the drafter reads: counted once, as plain" + what);
    check(same_tokens(fresh_gen(*e, prompt, 16, false), greedy), "Gate 4: drafter parts, greedy == plain" + what);
    check(same_tokens(fresh_gen(*e, prompt, 16, true), sampled), "Gate 4: drafter parts, sampled == plain" + what);
  }
}

void test_cpu_experts_short_pass(const std::filesystem::path& path, const std::string& model) {
  std::vector<int32_t> prompt;
  for (int i = 0; i < 12; ++i) prompt.push_back(10 + (i * 11) % 240);
  std::vector<float> logits[2];
  for (int mmq = 0; mmq < 2; ++mmq) {
    auto e = load_engine(path.string(), "cuda",
                         {.prefill_chunk = 64,
                          .backend_opts = std::string("head_cert=0,gpu_experts=2,expert_prefill_min=32,moe_mmq=") +
                                          (mmq ? "1" : "0")});
    const auto* api = e->api();
    Session s(e.get());
    std::string err;
    if (!s.init(&err)) throw std::runtime_error("session init: " + err);
    flyx_gen_params plain{};
    plain.top_p = 1.f;
    flyx_round_result r{};
    if (api->prefill(e->prefill_plan(), s.seq(), prompt.data(), int(prompt.size()), &plain) || api->read(s.seq(), &r))
      throw std::runtime_error(api->last_error());
    logits[mmq].resize(size_t(e->model().desc().vocab));
    if (api->logits(s.seq(), 0, logits[mmq].data())) throw std::runtime_error(api->last_error());
  }
  check(std::memcmp(logits[0].data(), logits[1].data(), logits[0].size() * sizeof(float)) == 0,
        model + ": experts on the CPU, a prompt pass of 12 rows (24 routed pairs) takes the rounds' kernels "
                "(moe_mmq=1 == moe_mmq=0)");
}

// With experts on the CPU their placement changes bits, so only users' requests move them (request_boundary): prompt
// passes through the raw API before any request, as the load's calibration runs, leave the placement as loaded, and a
// prompt's logits afterwards are a fresh engine's.  That prompt has 8 rows, below the staging threshold, so its cold
// experts run on the CPU (a staged pass runs them all on the GPU, where placement changes nothing).
void test_cpu_experts_calibration_placement(const std::filesystem::path& path) {
  const LoadOpts opts{.prefill_chunk = 64, .backend_opts = "head_cert=0,gpu_experts=2,expert_prefill_min=32"};
  std::vector<int32_t> busy, prompt;
  for (int i = 0; i < 48; ++i) busy.push_back(200 + (i * 13) % 50);
  for (int i = 0; i < 8; ++i) prompt.push_back(10 + (i * 7) % 240);
  auto logits_after = [&](Engine& e, bool raw_passes) {
    const auto* api = e.api();
    flyx_gen_params plain{};
    plain.top_p = 1.f;
    flyx_round_result r{};
    std::string err;
    if (raw_passes)
      for (int k = 0; k < 3; ++k) {
        Session s(&e);
        if (!s.init(&err)) throw std::runtime_error("session init: " + err);
        if (api->prefill(e.prefill_plan(), s.seq(), busy.data(), int(busy.size()), &plain) || api->read(s.seq(), &r))
          throw std::runtime_error(api->last_error());
      }
    Session s(&e);
    if (!s.init(&err)) throw std::runtime_error("session init: " + err);
    if (api->prefill(e.prefill_plan(), s.seq(), prompt.data(), int(prompt.size()), &plain) || api->read(s.seq(), &r))
      throw std::runtime_error(api->last_error());
    std::vector<float> logits(size_t(e.model().desc().vocab));
    if (api->logits(s.seq(), 0, logits.data())) throw std::runtime_error(api->last_error());
    return logits;
  };
  auto busy_engine = load_engine(path.string(), "cuda", opts);
  auto fresh_engine = load_engine(path.string(), "cuda", opts);
  check(logits_after(*busy_engine, true) == logits_after(*fresh_engine, false),
        "experts on the CPU: raw prompt passes before any request leave the loaded placement");
}

// set_expert_residency (ABI 62): the mapped path's resident experts change at quiescence, pages moving between the
// device and pinned host memory with their addresses kept (no graph recaptured), and every count gives the fully
// resident tokens.  test_mapped_experts' wide model loaded at 4 of 8 experts resident, then 2, 8 and 4 again: the
// greedy tokens each time are full residency's, and memory() reports the device bytes moved.  While a request is open
// the change is refused and nothing moves (1); a load mapping no expert, or with residency changes off, never moves
// (2).
void test_mapped_residency(const std::filesystem::path& dir, const std::vector<int32_t>& prompt) {
  const auto path = dir / "tiny_inkling2_mapped.gguf";  // written by test_mapped_experts
  const std::string options = "head_cert=0,blocks=packed,expert_profile=0";
  std::vector<int32_t> want;
  {  // every expert resident maps none, and residency changes off (expert_adapt=0) move none: never, for the load (2)
    auto full = load_engine(path.string(), "cuda", {.speculative = false, .backend_opts = options});
    want = fresh_gen(*full, prompt, 12);
    flyx_residency_cost cost{};
    check(full->api()->set_expert_residency && full->api()->set_expert_residency(full->bmodel(), 4, &cost) == 2 &&
              cost.pages == 0,
          "every expert resident: the residency never moves (2)");
    auto fixed = load_engine(path.string(), "cuda",
                             {.speculative = false, .backend_opts = options + ",gpu_experts=4,expert_adapt=0"});
    check(fixed->api()->set_expert_residency(fixed->bmodel(), 2, &cost) == 2 && cost.pages == 0 &&
              fresh_gen(*fixed, prompt, 12) == want,
          "expert_adapt=0: the residency never moves (2), full residency's tokens");
  }
  {  // no expert resident stays mapped (every page in host memory, the same kernels): full residency's tokens, as at
     // one; expert_direct=0 asks for the CPU path, whose arithmetic the estimate says the split changes.
    for (int n : {0, 1}) {
      const std::string split = options + ",gpu_experts=" + std::to_string(n);
      auto none = load_engine(path.string(), "cuda", {.speculative = false, .backend_opts = split});
      flyx_load_estimate est{};
      flyx_open_options oo{};
      oo.options = split.c_str();
      const int rc = none->api()->estimate_load(&none->model().desc(), &oo, 8ull << 30, 16ull << 30, &est);
      check(rc == 0 && est.cpu_experts == 0 && fresh_gen(*none, prompt, 12) == want,
            std::to_string(n) + " of 8 experts resident: mapped, full residency's tokens");
    }
    const std::string cpu = options + ",gpu_experts=0,expert_direct=0";
    auto none = load_engine(path.string(), "cuda", {.speculative = false, .backend_opts = cpu});
    flyx_load_estimate est{};
    flyx_open_options oo{};
    oo.options = cpu.c_str();
    const int rc = none->api()->estimate_load(&none->model().desc(), &oo, 8ull << 30, 16ull << 30, &est);
    check(rc == 0 && est.cpu_experts != 0 && fresh_gen(*none, prompt, 12).size() == 12,
          "expert_direct=0 at 0 resident: the CPU path, which still runs");
  }
  auto e = load_engine(path.string(), "cuda", {.speculative = false, .backend_opts = options + ",gpu_experts=4"});
  const auto* api = e->api();
  if (!api->set_expert_residency) {
    check(false, "the CUDA backend changes mapped residency (set_expert_residency)");
    return;
  }
  check(fresh_gen(*e, prompt, 12) == want, "4 of 8 experts resident: full residency's tokens");
  {  // asked only (-1): it would move, and nothing moves
    flyx_memory_info before{}, after{};
    api->memory(e->bmodel(), &before);
    flyx_residency_cost cost{};
    const int rc = api->set_expert_residency(e->bmodel(), -1, &cost);
    api->memory(e->bmodel(), &after);
    check(rc == 0 && cost.pages == 0 && after.weights == before.weights, "asked only: 0, no page moved");
  }
  {  // ABI 71: a decoded token's routes off the device at every split, as the placement ranks the experts: all of them
     // at none resident, none at all 8, never more at more experts; reading them moves nothing
    double routes[9] = {};
    flyx_memory_info before{}, after{};
    api->memory(e->bmodel(), &before);
    const int n = api->expert_cold_routes ? api->expert_cold_routes(e->bmodel(), 1, routes, 9) : 0;
    api->memory(e->bmodel(), &after);
    bool falls = n == 9 && routes[0] > 0 && routes[8] == 0 && after.weights == before.weights;
    std::string text;
    for (int k = 0; k < n; ++k) {
      falls = falls && (k == 0 || routes[k] <= routes[k - 1] + 1e-9);
      text += " " + std::to_string(routes[k]);
    }
    check(falls, "expert_cold_routes: " + std::to_string(n) + " entries," + text);
    // A prompt pass's rows route to more of them, each counted once, fewer at more experts resident.
    double wide[9] = {};
    bool more = api->expert_cold_routes && api->expert_cold_routes(e->bmodel(), 256, wide, 9) == 9 && wide[8] == 0;
    for (int k = 0; k < 9; ++k) more = more && wide[k] + 1e-9 >= routes[k] && wide[k] <= wide[0] + 1e-9;
    check(more, "expert_cold_routes, 256 rows: at least a token's at every split, none at all 8 (" +
                    std::to_string(wide[0]) + " at none)");
    // ABI 71: the link's measured copy rate, once a load (a second ask the same number): 1 to 1,000 GB/s. Asked before
    // the check, whose message an argument evaluated first (GCC's order) would otherwise build from a zero rate.
    double rate = 0, again = 0;
    const bool measured = api->host_copy_rate && api->host_copy_rate(e->bmodel(), &rate) == 0 &&
                          api->host_copy_rate(e->bmodel(), &again) == 0;
    check(measured && rate > 1e6 && rate < 1e9 && again == rate,
          "host_copy_rate: " + std::to_string(rate / 1e6) + " GB/s, again " + std::to_string(again / 1e6));
  }
  {  // The shared prefill buffers resize at their own addresses (VMM): a wider plan widens them, and once it is gone a
     // narrower plan's lowering gives the device its memory back (a new narrower slab beside an old one a session's
     // pool kept took new room); no session's pool maps them here, so nothing is kept; the tokens stay the same.
    const int rows = e->prefill_chunk(), wider = std::min(4096, rows * 4);
    flyx_memory_info at{}, wide{}, back{};
    api->memory(e->bmodel(), &at);
    flyx_plan* w = nullptr;
    const bool widened = plan::lower_prefill(api, e->bmodel(), e->model(), wider, &w) == 0;
    api->memory(e->bmodel(), &wide);
    if (w) api->plan_free(w);
    flyx_plan* n = nullptr;
    const bool narrowed = plan::lower_prefill(api, e->bmodel(), e->model(), rows, &n) == 0;
    api->memory(e->bmodel(), &back);
    if (n) api->plan_free(n);
    const uint64_t taken = wide.workspace - std::min(wide.workspace, at.workspace);
    // Class 5 (paged row_result) removed carried row-bank slabs from prefill_slab, so tiny models stay at 1 VMM
    // granule across 32 -> 128 -> 32 (taken == 0); whenever prefill_slab does grow (taken > 0), free VRAM must
    // track the growth and return to baseline after narrowing back.
    check(widened && narrowed && wide.workspace >= at.workspace && back.workspace == at.workspace &&
              back.workspace_kept == 0 && (taken == 0 || (back.free + taken / 2 >= at.free && wide.free + taken / 2 <= at.free)),
          "prefill buffers " + std::to_string(rows) + " -> " + std::to_string(wider) + " -> " + std::to_string(rows) +
              " rows in place: " + std::to_string(at.workspace >> 20) + " -> " + std::to_string(wide.workspace >> 20) +
              " -> " + std::to_string(back.workspace >> 20) + " MiB, the device's free " + std::to_string(at.free >> 20) +
              " -> " + std::to_string(wide.free >> 20) + " -> " + std::to_string(back.free >> 20) + " MiB");
    check(fresh_gen(*e, prompt, 12) == want, "after the buffers widened and narrowed again: full residency's tokens");
  }
  // Each plane moves by the load formula's change between the counts: every expert takes every page, four gives them
  // back, and two (where the formula keeps these small planes' paged layers at none either way) may move none.
  for (int n : {8, 4, 2}) {
    flyx_memory_info before{}, after{};
    api->memory(e->bmodel(), &before);
    flyx_residency_cost cost{};
    const int rc = api->set_expert_residency(e->bmodel(), n, &cost);
    api->memory(e->bmodel(), &after);
    const int64_t moved = int64_t(after.weights) - int64_t(before.weights);
    check(rc == 0 && uint64_t(std::llabs(moved)) == cost.bytes &&
              (n == 8 ? moved > 0 && cost.pages > 0 : n == 4 ? moved < 0 && cost.pages > 0 : moved <= 0),
          "to " + std::to_string(n) + " resident: rc " + std::to_string(rc) + ", " + std::to_string(cost.pages) +
              " pages, " + std::to_string(cost.bytes) + " bytes, the model's device bytes moved by " +
              std::to_string(moved));
    check(fresh_gen(*e, prompt, 12) == want, std::to_string(n) + " of 8 experts resident: full residency's tokens");
  }
  {  // the load's split at every count: the same count moves nothing, a count and back returns the bytes exactly
    flyx_memory_info held{};
    api->memory(e->bmodel(), &held);
    for (int n : {4, 5, 3, 7, 4}) {
      flyx_residency_cost cost{};
      const int rc = api->set_expert_residency(e->bmodel(), n, &cost);
      flyx_memory_info now{};
      api->memory(e->bmodel(), &now);
      check(rc == 0 && (n != 4 || now.weights == held.weights),
            "to " + std::to_string(n) + " and back: rc " + std::to_string(rc) + ", " + std::to_string(cost.pages) +
                " pages, the device's weights " + std::to_string(now.weights) + " against " +
                std::to_string(held.weights) + " at 4");
    }
    flyx_residency_cost cost{};
    check(api->set_expert_residency(e->bmodel(), 4, &cost) == 0 && cost.pages == 0,
          "the count it has again moves no page");
    check(fresh_gen(*e, prompt, 12) == want, "after the round trip: full residency's tokens");
  }
  {
    Session s(e.get());
    std::string error;
    if (!s.init(&error)) throw std::runtime_error(error);
    api->request_boundary(s.seq(), 1);
    flyx_residency_cost cost{};
    const int rc = api->set_expert_residency(e->bmodel(), 2, &cost);
    const int asked = api->set_expert_residency(e->bmodel(), -1, &cost);
    check(rc == 1 && asked == 1 && cost.pages == 0, "refused while a request is open (asked only too), nothing moved");
    // Prefill quiescence barrier (begin = 2): sole open request may change residency; a second open request blocks it.
    const int barrier_set = api->request_boundary(s.seq(), 2);
    const int barrier_asked = api->set_expert_residency(e->bmodel(), -1, &cost);
    flyx_residency_cost up{}, down{};
    const int barrier_up = api->set_expert_residency(e->bmodel(), 8, &up);
    const int barrier_down = api->set_expert_residency(e->bmodel(), 4, &down);
    check(barrier_set == 0 && barrier_asked == 0 && barrier_up == 0 && barrier_down == 0 && up.pages > 0 &&
              down.pages == up.pages,
          "request_boundary(2) permits set_expert_residency for sole open request");
    Session s2(e.get());
    if (!s2.init(&error)) throw std::runtime_error(error);
    api->request_boundary(s2.seq(), 1);
    const int barrier_refused = api->request_boundary(s.seq(), 2);
    const int concurrent = api->set_expert_residency(e->bmodel(), -1, &cost);
    api->request_boundary(s2.seq(), 0);
    api->request_boundary(s.seq(), 0);
    check(barrier_refused == 1 && concurrent == 1,
          "request_boundary(2) with a second request open is not set (1), and set_expert_residency refuses (1)");
  }
  check(fresh_gen(*e, prompt, 12) == want, "after the refusal and barrier round trip: full residency's tokens");
}

// The mapped expert path: experts past the split stay in host pages behind the GPU addresses the resident ones have,
// and the same kernels read them, so every split gives the fully resident bits.  The tiny models' expert planes are
// smaller than the VMM granule (2 MiB), which sends them to the CPU path; this one is wider (8 experts of 256 x 512:
// planes of 4 and 2 MiB), and 4 of its 8 experts per layer stay resident.  Its greedy tokens, its four-row lookup
// round's logits (gathered: only the host experts copied, beside the resident ones' GEMMs), the round after it and a
// round after a rewind, and two interleaved sessions' tokens, against full residency: with the gathered copies, the
// copies made one projection after the other (expert_overlap=0), reads through the mapped pages (expert_gather=0), and
// a decode profile written by one load and placing the next one's experts (page exchange at load and between
// requests).
void test_mapped_experts(const std::filesystem::path& dir, const TinySpec& base, const std::vector<int32_t>& prompt) {
  TinySpec wide = base;
  wide.H = 256;
  wide.inter = 512;
  wide.n_experts = 8;
  const auto path = dir / "tiny_inkling2_mapped.gguf";
  write_tiny_inkling2(path, wide, false, 2004);
  const auto profile = dir / "mapped_expert_profile";
  std::error_code ec;
  std::filesystem::remove_all(profile, ec);
  const std::string split = ",gpu_experts=4", cached = ",expert_profile=" + profile.generic_string();
  int cached_loads = 0;
  std::vector<int32_t> want_tokens, want_pair;
  std::vector<float> want_logits;
  for (const std::string place :
       {std::string(",expert_profile=0"), ",expert_profile=0" + split, ",expert_profile=0,expert_overlap=0" + split,
        ",expert_profile=0,expert_gather=0" + split, cached + split, cached + split}) {
    const std::string options = "head_cert=0,blocks=packed" + place;
    auto e = load_engine(path.string(), "cuda", {.speculative = true, .lookup = true, .backend_opts = options});
    const auto* api = e->api();
    if (place.find("gpu_experts") != std::string::npos) {
      flyx_open_options oo{};
      oo.options = options.c_str();
      flyx_load_estimate est{};
      check(api->estimate_load && api->estimate_load(&e->model().desc(), &oo, 8ull << 30, 16ull << 30, &est) == 0 &&
                est.experts_per_layer == 8 && est.cpu_experts == 0,
            "the wide tiny model's split takes mapped expert pages, not the CPU (" + place + ")");
    }
    if (place == cached + split && ++cached_loads == 2) {
      // The profile's load places pages across layers (warm): the split it is at moves none, and a split and back
      // returns them (each plane was set to the formula's count, undoing that placement).
      flyx_memory_info held{}, now{};
      api->memory(e->bmodel(), &held);
      flyx_residency_cost same{}, all{}, back{};
      const int rc = api->set_expert_residency(e->bmodel(), 4, &same);
      const int ra = api->set_expert_residency(e->bmodel(), 8, &all);
      const int rb = api->set_expert_residency(e->bmodel(), 4, &back);
      api->memory(e->bmodel(), &now);
      check(rc == 0 && same.pages == 0 && ra == 0 && rb == 0 && all.pages > 0 && all.pages == back.pages &&
                now.weights == held.weights,
            "warm placement: its split moves no page (" + std::to_string(same.pages) +
                "), every expert and back returns the same pages (" + std::to_string(all.pages) + " and " +
                std::to_string(back.pages) + ")");
    }
    const auto tokens = fresh_gen(*e, prompt, 12);
    // Two sessions interleaved, a round each in turn.
    std::vector<int32_t> pair;
    {
      std::string error;
      Session a(e.get()), b(e.get());
      if (!a.init(&error) || !b.init(&error)) throw std::runtime_error(error);
      GenerateRequest request;
      request.prompt = prompt;
      request.max_new_tokens = 12;
      request.ignore_eos = true;
      std::vector<int32_t> result[2];
      auto collect = [&](int index) {
        return [&, index](std::string_view, const int32_t* ids, int count) {
          result[index].insert(result[index].end(), ids, ids + count);
          return true;
        };
      };
      Generation first(&a, request, collect(0)), second(&b, request, collect(1));
      while (!first.done() || !second.done()) {
        if (!first.done()) first.advance(true);
        if (!second.done()) second.advance(true);
      }
      pair = result[0];
      pair.insert(pair.end(), result[1].begin(), result[1].end());
    }
    // A four-row lookup round with its last draft rejected, the round after it, and a round after a rewind.
    std::vector<float> logits;
    {
      Session s(e.get());
      std::string err;
      if (!s.init(&err)) throw std::runtime_error("session init: " + err);
      const int vocab = e->model().desc().vocab, prefix = int(prompt.size());
      flyx_gen_params plain{};
      plain.top_p = 1.f;
      flyx_round_result r{};
      if (api->prefill(e->prefill_plan(), s.seq(), prompt.data(), prefix, &plain) || api->read(s.seq(), &r))
        throw std::runtime_error(api->last_error());
      auto round = [&](flyx_plan* plan, const flyx_gen_params& g, int rows) {
        if (api->launch(plan, s.seq(), &g) || api->read(s.seq(), &r)) throw std::runtime_error(api->last_error());
        for (int row = 0; row < rows; ++row) {
          const size_t at = logits.size();
          logits.resize(at + vocab);
          if (api->logits(s.seq(), row, logits.data() + at)) throw std::runtime_error(api->last_error());
        }
      };
      const int32_t drafts[] = {tokens[1], tokens[2], (tokens[3] + 1) % vocab};
      flyx_gen_params given = plain;
      given.drafts = drafts;
      given.n_drafts = 3;
      given.drafts_at = prefix + 1;
      round(e->lookup_plan(0), given, 4);
      round(e->round_plan(0), plain, 1);
      if (api->rewind(s.seq(), prefix + 1, tokens[1]) != 1) throw std::runtime_error("rewinding inside the round");
      round(e->round_plan(0), plain, 1);
    }
    if (want_tokens.empty()) {
      want_tokens = tokens;
      want_pair = pair;
      want_logits = logits;
      check(tokens.size() == 12 && pair.size() == 24, "the wide tiny model decodes its reference");
      continue;
    }
    check(tokens == want_tokens && pair == want_pair && logits == want_logits,
          "mapped experts give the fully resident tokens and every round row's logits, bit for bit (" + place + ")");
  }
  check(std::filesystem::exists(profile), "the mapped split wrote its decode profile");
  {  // ABI 72: estimate_cold_routes, before any open, gives the routes off the device the CPU path's placement leaves
     // at each resident count, from the decode profile the mapped loads above wrote at this split: what the open
     // model reports (expert_cold_routes) for a decoded token and for a 256-row pass.
    auto e = load_engine(path.string(), "cuda",
                         {.speculative = false, .backend_opts = "head_cert=0,blocks=packed,expert_profile=0"});
    const auto* api = e->api();
    const std::string cpu = "head_cert=0,blocks=packed,expert_direct=0" + cached + split;
    flyx_open_options oo{};
    oo.options = cpu.c_str();
    const int rows[2] = {1, 256};
    double est[2][9] = {}, open[2][9] = {};
    int ne[2] = {}, no[2] = {};
    for (int r = 0; r < 2; ++r)  // before the open: no model of it holds host memory yet
      ne[r] = api->estimate_cold_routes ? api->estimate_cold_routes(&e->model().desc(), &oo, rows[r], est[r], 9) : 0;
    flyx_bmodel* m = nullptr;
    if (api->open(&e->model().desc(), &oo, &m) == 0 && m) {
      for (int r = 0; r < 2; ++r) no[r] = api->expert_cold_routes ? api->expert_cold_routes(m, rows[r], open[r], 9) : 0;
      api->close(m);
    }
    for (int r = 0; r < 2; ++r) {
      bool same = ne[r] == 9 && no[r] == ne[r] && est[r][0] > 0 && est[r][8] == 0;
      std::string text;
      for (int k = 0; k < ne[r]; ++k) {
        same = same && std::abs(est[r][k] - open[r][k]) <= 1e-9 * std::max(1.0, open[r][k]);
        text += " " + std::to_string(est[r][k]) + "/" + std::to_string(open[r][k]);
      }
      check(same, "estimate_cold_routes at " + std::to_string(rows[r]) + " rows: the open CPU path's routes (" +
                      std::to_string(ne[r]) + " and " + std::to_string(no[r]) + " entries:" + text + ")");
    }
    // With expert_prefill_min=0, neither estimate nor open keeps the expert archive (so no placement routes).
    const std::string no_arch = cpu + ",expert_prefill_min=0";
    flyx_open_options oo0{};
    oo0.options = no_arch.c_str();
    double est0[9] = {}, open0[9] = {};
    const int ne0 = api->estimate_cold_routes ? api->estimate_cold_routes(&e->model().desc(), &oo0, 1, est0, 9) : 0;
    int no0 = -1;
    if (api->open(&e->model().desc(), &oo0, &m) == 0 && m) {
      no0 = api->expert_cold_routes ? api->expert_cold_routes(m, 1, open0, 9) : 0;
      api->close(m);
    }
    check(ne0 == 0 && no0 == 0,
          "estimate_cold_routes agrees with open when expert_prefill_min=0 (est=" + std::to_string(ne0) +
              " open=" + std::to_string(no0) + ")");
  }
  std::filesystem::remove_all(profile, ec);
}

// The process's stderr (file descriptor 2, the backend's verbose report) into `file` while it lives; finish() gives
// what was written.  What placement did is in that report only.
class StderrCapture {
 public:
  explicit StderrCapture(const std::filesystem::path& file) : file_(file) {
    std::fflush(stderr);
#ifdef _WIN32
    saved_ = _dup(2);
    const int fd = _open(file.string().c_str(), _O_CREAT | _O_TRUNC | _O_WRONLY, 0644);
    _dup2(fd, 2);
    _close(fd);
#else
    saved_ = dup(2);
    const int fd = open(file.string().c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    dup2(fd, 2);
    close(fd);
#endif
  }
  std::string finish() {
    if (saved_ >= 0) {
      std::fflush(stderr);
#ifdef _WIN32
      _dup2(saved_, 2);
      _close(saved_);
#else
      dup2(saved_, 2);
      close(saved_);
#endif
      saved_ = -1;
    }
    std::ifstream in(file_);
    return std::string(std::istreambuf_iterator<char>(in), {});
  }
  ~StderrCapture() { finish(); }

 private:
  std::filesystem::path file_;
  int saved_ = -1;
};

// learned-*.txt follows strata_profile=auto|off|nocache: auto creates missing parent folders and persists/loads
// learned stats (even on a 1-token reply); off and nocache neither write to an empty folder nor read/overwrite an
// existing learned-*.txt.
void test_learned_cache_modes(const std::filesystem::path& dir, const std::vector<int32_t>& prompt) {
  const auto path = dir / "tiny_inkling2_mapped.gguf";
  const auto folder = dir / "learned_cache_modes" / "nested";
  std::error_code ec;
  std::filesystem::remove_all(dir / "learned_cache_modes", ec);
  auto find_learned = [&](const std::filesystem::path& p) -> std::filesystem::path {
    if (!std::filesystem::exists(p, ec)) return {};
    for (const auto& f : std::filesystem::directory_iterator(p, ec)) {
      const std::string name = f.path().filename().string();
      if (name.rfind("learned-", 0) == 0 && name.size() > 4 && name.substr(name.size() - 4) == ".txt") return f.path();
    }
    return {};
  };
  auto read_text = [](const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  const std::string base = "head_cert=0,blocks=packed,gpu_experts=4,expert_profile=" + folder.generic_string();
  // 1. off and nocache on a non-existent folder: neither writes learned-*.txt.
  for (const std::string mode : {"strata_profile=off", "strata_profile=nocache"}) {
    auto e = load_engine(path.string(), "cuda", {.backend_opts = base + "," + mode});
    (void)fresh_gen(*e, prompt, 4);
    check(find_learned(folder).empty(), "learned-*.txt not written under " + mode + " into missing folder");
  }
  // 2. auto on a missing nested folder: writes learned-*.txt even on a 1-token reply.
  {
    auto e = load_engine(path.string(), "cuda", {.backend_opts = base + ",strata_profile=auto"});
    (void)fresh_gen(*e, prompt, 1);
  }
  const auto learned_file = find_learned(folder);
  check(!learned_file.empty(), "learned-*.txt created under strata_profile=auto in missing nested folder (1-token reply)");
  const std::string seeded = learned_file.empty() ? std::string() : read_text(learned_file);
  check(seeded.rfind("flyx-expert-learned 1\n", 0) == 0, "learned-*.txt starts with flyx-expert-learned 1 header");
  // 3. Seeded folder under auto: verbose load reports earlier requests.
  {
    StderrCapture capture(dir / "learned_auto.log");
    auto e = load_engine(path.string(), "cuda", {.backend_opts = base + ",strata_profile=auto", .verbose = 1});
    (void)fresh_gen(*e, prompt, 4);
    e.reset();
    const std::string report = capture.finish();
    if (report.find("expert cache hit rate") != std::string::npos) {
      check(report.find("this machine's earlier requests:") != std::string::npos,
            "learned-*.txt loaded under strata_profile=auto");
    }
  }
  const std::string after_auto = learned_file.empty() ? std::string() : read_text(learned_file);
  // 4. Seeded folder under off and nocache: neither logs earlier requests nor modifies learned-*.txt.
  for (const std::string mode : {"strata_profile=off", "strata_profile=nocache"}) {
    StderrCapture capture(dir / ("learned_" + mode + ".log"));
    auto e = load_engine(path.string(), "cuda", {.backend_opts = base + "," + mode, .verbose = 1});
    (void)fresh_gen(*e, prompt, 8);
    e.reset();
    const std::string report = capture.finish();
    if (report.find("expert cache hit rate") != std::string::npos) {
      check(report.find("this machine's earlier requests:") == std::string::npos,
            "learned-*.txt not read under " + mode);
    }
    check(read_text(learned_file) == after_auto, "learned-*.txt not overwritten under " + mode);
  }
  std::filesystem::remove_all(dir / "learned_cache_modes", ec);
}

// A server keeps a session for each conversation it has served and runs one request at a time.  With one request
// active among resident sessions, its prompt's end places the experts, as with one session (ranked there, moved at its
// first round): session a decodes a short reply and stays open, and session b's request then redistributes in the
// backend's report.  Before,
// with a second session open nothing moved, and the placement a's reply left served every later request.  Placement
// changes no bit: b's tokens are a fresh engine's, and two sessions decoding at once, on two threads, give each the
// tokens it gives alone.
void test_sole_request_placement(const std::filesystem::path& dir, const TinySpec& base,
                                 const std::vector<int32_t>& prompt) {
  TinySpec wide = base;
  wide.H = 256;
  wide.inter = 512;
  wide.n_experts = 8;
  const auto path = dir / "tiny_inkling2_sole.gguf";
  write_tiny_inkling2(path, wide, false, 2004);
  const std::string options = "head_cert=0,blocks=packed,expert_profile=0,gpu_experts=4";
  std::vector<int32_t> other;
  for (int i = 0; i < 24; ++i) other.push_back(40 + (i * 13) % 200);
  std::vector<int32_t> want_first, want_other;
  {
    auto reference = load_engine(path.string(), "cuda", {.backend_opts = options});
    want_first = fresh_gen(*reference, prompt, 12);
    want_other = fresh_gen(*reference, other, 12);
  }
  auto e = load_engine(path.string(), "cuda", {.backend_opts = options, .verbose = 1});
  auto generate = [&](Session& s, const std::vector<int32_t>& p) {
    GenerateRequest request;
    request.prompt = p;
    request.max_new_tokens = 12;
    request.ignore_eos = true;
    std::vector<int32_t> out;
    Generation g(&s, request, [&](std::string_view, const int32_t* ids, int count) {
      out.insert(out.end(), ids, ids + count);
      return true;
    });
    while (!g.done()) g.advance(true);
    return out;
  };
  std::string error, report;
  std::vector<int32_t> first, second;
  {
    auto a = std::make_unique<Session>(e.get()), b = std::make_unique<Session>(e.get());
    if (!a->init(&error) || !b->init(&error)) throw std::runtime_error(error);
    first = generate(*a, prompt);
    StderrCapture capture(dir / "sole_request.log");
    second = generate(*b, other);
    a.reset();
    b.reset();  // the last session's close reports its hit rate: the report reached the capture
    report = capture.finish();
  }
  if (report.find("expert cache hit rate") == std::string::npos) {
    std::printf("  (the backend's report did not reach the capture: sole-request placement not checked)\n");
  } else {
    check(report.find("expert pages at quiescence") != std::string::npos,
          "one request among two resident sessions places the experts at its prompt's end");
  }
  check(first == want_first && second == want_other, "with two sessions resident, each request's tokens are a "
                                                     "fresh engine's (placement changes no bit)");
  std::vector<int32_t> threaded[2];
  {
    Session a(e.get()), b(e.get());
    if (!a.init(&error) || !b.init(&error)) throw std::runtime_error(error);
    std::thread one([&] { threaded[0] = generate(a, prompt); });
    std::thread two([&] { threaded[1] = generate(b, other); });
    one.join();
    two.join();
  }
  check(threaded[0] == want_first && threaded[1] == want_other,
        "two requests decoding at once, either one's prompt end able to place the experts, give their own tokens");
}

// A prompt end's swaps within a layer (exchange_experts): priced, a request's own decode rows repay some on the tiny
// model, so they happen (the report's "MB of experts swapped" above 0 at some boundary) and change no token.  A page
// pair's exchange is no measure of them, nor is a report of 0 pages moved.
void test_prompt_end_swaps(const std::filesystem::path& dir, const TinySpec& base, const std::vector<int32_t>& prompt) {
  TinySpec wide = base;
  wide.H = 256;
  wide.inter = 512;
  wide.n_experts = 8;
  const auto path = dir / "tiny_inkling2_swaps.gguf";
  write_tiny_inkling2(path, wide, false, 2005);
  const std::string options = "head_cert=0,blocks=packed,expert_profile=0,gpu_experts=4";
  std::vector<int32_t> other;
  for (int i = 0; i < 24; ++i) other.push_back(40 + (i * 13) % 200);
  std::vector<int32_t> want_first, want_other;
  {
    auto reference = load_engine(path.string(), "cuda", {.backend_opts = options + ",expert_adapt=0"});
    want_first = fresh_gen(*reference, prompt, 12);
    want_other = fresh_gen(*reference, other, 12);
  }
  auto e = load_engine(path.string(), "cuda", {.backend_opts = options, .verbose = 1});
  bool same = true;
  std::string report;
  {
    StderrCapture capture(dir / "prompt_end_swaps.log");
    for (int k = 0; k < 4; ++k) same = same && fresh_gen(*e, k % 2 ? other : prompt, 12) == (k % 2 ? want_other : want_first);
    report = capture.finish();
  }
  check(same, "four requests whose prompt ends swap experts within layers: the tokens of a placement that never moves");
  if (report.find("expert cache hit rate") == std::string::npos) {
    std::printf("  (the backend's report did not reach the capture: the swaps not checked)\n");
    return;
  }
  double swapped = 0;
  const std::string mark = " MB of experts swapped";
  for (size_t at = report.find(mark); at != std::string::npos; at = report.find(mark, at + 1)) {
    size_t from = report.rfind(", ", at);
    if (from != std::string::npos) swapped += std::strtod(report.c_str() + from + 2, nullptr);
  }
  check(swapped > 0, "a prompt end swaps experts within a layer (" + std::to_string(swapped) + " MB in all)");
}

// A call that failed leaves rounds no one read.  A rewind then waits for them (an error of the device's that ended
// them would be its own) and drops them: to the start the sequence is usable at once, inside the prompt the state is
// reset (0, outside the window).  Before, every later rewind refused ("rounds still in flight"), so the session failed
// every later request with that message.
void test_rewind_unread_rounds(const std::filesystem::path& path, const std::vector<int32_t>& prompt) {
  auto e = load_engine(path.string(), "cuda", {});
  const auto want = fresh_gen(*e, prompt, 1);
  Session s(e.get());
  std::string err;
  if (!s.init(&err)) throw std::runtime_error("session init: " + err);
  const auto* api = e->api();
  const int n = int(prompt.size());
  flyx_gen_params plain{};
  plain.top_p = 1.f;
  flyx_round_result r{};
  auto unread = [&] {
    if (api->prefill(e->prefill_plan(), s.seq(), prompt.data(), n, &plain)) throw std::runtime_error(api->last_error());
  };
  auto first_token = [&] {
    unread();
    if (api->read(s.seq(), &r)) throw std::runtime_error(api->last_error());
    return r.n_tokens == 1 && r.tokens[0] == want[0];
  };
  unread();
  const int inside = api->rewind(s.seq(), n / 2, prompt[size_t(n / 2)]);
  const bool fresh = first_token();
  check(inside == 0 && fresh, "a rewind inside the prompt past an unread round: the state reset (0), then the "
                              "prompt's first token (" + std::to_string(inside) + ")");
  if (api->rewind(s.seq(), 0, prompt[0]) != 1) throw std::runtime_error(api->last_error());
  unread();
  const int start = api->rewind(s.seq(), 0, prompt[0]);
  const std::string why = start == 1 ? "" : api->last_error();
  const bool again = start == 1 && first_token();
  check(again, "a rewind to the start past an unread round: done (1), then the prompt's first token (" +
                   std::to_string(start) + why + ")");
}

// The hybrid cold experts (expert_hybrid) end to end: a tiny model whose gate|up is IQ2_XXS in a plane of the VMM
// granule (8 experts of 512 x 1024), split 4 of 8 on the mapped path.  IQ2_XXS runs the fast ColdQ8 integer dots in
// HybridPool (Gate 4: KL-close with the same top-1 against the mapped reference), and with a wait of 0 us the GPU
// computes every expert bit-for-bit.  With expert_hybrid_share=-2, take tables are measured and cached to disk.
void test_hybrid_experts(const std::filesystem::path& dir, const TinySpec& base, const std::vector<int32_t>& prompt) {
  TinySpec wide = base;
  wide.H = 512;
  wide.inter = 1024;
  wide.n_experts = 8;
  wide.iq_gate = true;
  const auto path = dir / "tiny_inkling2_hybrid.gguf";
  write_tiny_inkling2(path, wide, false, 2005);
  // The measured take, twice: the first load measures the tables and keeps them in `cache`, the second reads them.
  const auto cache = dir / "hybrid_takes";
  std::error_code ec;
  std::filesystem::remove_all(cache, ec);
  const std::string measured = ",expert_hybrid=1,expert_hybrid_share=-2,expert_hybrid_cache=" + cache.generic_string();
  std::vector<int32_t> want_tokens, want_pair;
  std::vector<float> want_logits;
  for (const std::string place :
       {std::string(""), std::string(",expert_hybrid=1,expert_hybrid_share=50"),
        std::string(",expert_hybrid=1,expert_hybrid_share=100"),
        std::string(",expert_hybrid=1,expert_hybrid_share=100,expert_hybrid_wait_us=0"), measured, measured,
        std::string(",expert_hybrid=1,expert_hybrid_share=50,expert_hybrid_threads=1,fusion=0")}) {
    const std::string options = "head_cert=0,expert_profile=0,gpu_experts=4" + place;
    auto e = load_engine(path.string(), "cuda", {.speculative = true, .lookup = true, .backend_opts = options});
    const auto* api = e->api();
    const auto tokens = fresh_gen(*e, prompt, 12);
    std::vector<int32_t> pair;
    {
      std::string error;
      Session a(e.get()), b(e.get());
      if (!a.init(&error) || !b.init(&error)) throw std::runtime_error(error);
      GenerateRequest request;
      request.prompt = prompt;
      request.max_new_tokens = 12;
      request.ignore_eos = true;
      std::vector<int32_t> result[2];
      auto collect = [&](int index) {
        return [&, index](std::string_view, const int32_t* ids, int count) {
          result[index].insert(result[index].end(), ids, ids + count);
          return true;
        };
      };
      Generation first(&a, request, collect(0)), second(&b, request, collect(1));
      while (!first.done() || !second.done()) {
        if (!first.done()) first.advance(true);
        if (!second.done()) second.advance(true);
      }
      pair = result[0];
      pair.insert(pair.end(), result[1].begin(), result[1].end());
    }
    const int vocab = e->model().desc().vocab;
    const int32_t* dt = want_tokens.empty() ? tokens.data() : want_tokens.data();
    const int32_t drafts[] = {dt[1], dt[2], (dt[3] + 1) % vocab};
    std::vector<float> logits;
    {
      Session s(e.get());
      std::string err;
      if (!s.init(&err)) throw std::runtime_error("session init: " + err);
      const int prefix = int(prompt.size());
      flyx_gen_params plain{};
      plain.top_p = 1.f;
      flyx_round_result r{};
      if (api->prefill(e->prefill_plan(), s.seq(), prompt.data(), prefix, &plain) || api->read(s.seq(), &r))
        throw std::runtime_error(api->last_error());
      auto round = [&](flyx_plan* plan, const flyx_gen_params& g, int rows) {
        if (api->launch(plan, s.seq(), &g) || api->read(s.seq(), &r)) throw std::runtime_error(api->last_error());
        for (int row = 0; row < rows; ++row) {
          const size_t at = logits.size();
          logits.resize(at + vocab);
          if (api->logits(s.seq(), row, logits.data() + at)) throw std::runtime_error(api->last_error());
        }
      };
      flyx_gen_params given = plain;
      given.drafts = drafts;
      given.n_drafts = 3;
      given.drafts_at = prefix + 1;
      round(e->lookup_plan(0), given, 4);
      round(e->round_plan(0), plain, 1);
    }
    if (want_tokens.empty()) {
      want_tokens = tokens;
      want_pair = pair;
      want_logits = logits;
      check(tokens.size() == 12 && pair.size() == 24, "the IQ2_XXS tiny model decodes its reference");
      continue;
    }
    if (place.find("expert_hybrid_wait_us=0") != std::string::npos) {
      check(tokens == want_tokens && pair == want_pair && logits == want_logits,
            "hybrid cold experts (IQ2_XXS, wait=0) compute everything on GPU bit-for-bit (" + place + ")");
      continue;
    }
    check(tokens.size() == 12 && pair.size() == 24, "IQ2_XXS hybrid decodes 12 single and 24 paired tokens (" + place + ")");
    double worst_kl = 0;
    bool same_top1 = true;
    for (size_t row = 0; row < logits.size(); row += size_t(vocab)) {
      const float* a = want_logits.data() + row;
      const float* b = logits.data() + row;
      const auto ia = std::max_element(a, a + vocab) - a;
      const auto ib = std::max_element(b, b + vocab) - b;
      same_top1 = same_top1 && ia == ib;
      double za = 0, zb = 0, delta = 0;
      for (int i = 0; i < vocab; ++i) {
        const double x = double(a[i]) - a[ia], y = double(b[i]) - b[ib];
        const double p = std::exp(x);
        za += p;
        zb += std::exp(y);
        delta += p * (x - y);
      }
      const double kl = delta / za + std::log(zb / za);
      worst_kl = std::isfinite(kl) ? std::max(worst_kl, kl) : INFINITY;
    }
    check(same_top1 && worst_kl <= kCpuKlMixed,
          "hybrid IQ2_XXS matches mapped top-1 and KL <= " + std::to_string(kCpuKlMixed) + " (kl=" +
              std::to_string(worst_kl) + ", " + place + ")");
  }
  int files = 0;
  if (std::filesystem::exists(cache, ec))
    for (const auto& f : std::filesystem::directory_iterator(cache, ec)) files += f.path().extension() == ".txt";
  std::string report;
  {
    StderrCapture capture(dir / "hybrid_cache.log");
    auto e = load_engine(path.string(), "cuda",
                         {.backend_opts = "head_cert=0,expert_profile=0,gpu_experts=4" + measured, .verbose = 1});
    report = capture.finish();
  }
  const bool reached = report.find("flyx-cuda:") != std::string::npos;
  check(files >= 1 && (!reached || report.find("the take tables this machine measured") != std::string::npos ||
                       report.find("the CPU's take by candidates") != std::string::npos),
        "IQ2_XXS hybrid measures and caches take tables (" + std::to_string(files) + " file" +
            (reached ? "" : "; the backend's report did not reach the capture") + ")");
  std::filesystem::remove_all(cache, ec);
  // Whole-expert hybrid Plan A (expert_hybrid=2) on GGUF NVFP4 and Q8_0 experts, with both gate|up and down payload
  // planes past the 2 MiB VMM granule: the pool takes whole blocks with the fast float dots (Gate 4:
  // timing-dependent, KL close to the mapped path, not bits).  With a wait of 0 us the GPU computes everything
  // and the placement stays bit for bit.
  TinySpec whole = base;
  whole.H = 512;
  whole.inter = 1024;
  whole.n_experts = 16;
  whole.gguf_experts = true;
  const auto whole_path = dir / "tiny_inkling2_hybrid_whole.gguf";
  write_tiny_inkling2(whole_path, whole, false, 2006);
  std::vector<int32_t> whole_want_tokens;
  std::vector<float> whole_want_logits;
  for (const std::string place :
       {std::string(""), std::string(",expert_hybrid=1,expert_hybrid_share=50"),
        std::string(",expert_hybrid=1,expert_hybrid_share=100"),
        std::string(",expert_hybrid=1,expert_hybrid_share=-2,expert_hybrid_cache=0"),
        std::string(",expert_hybrid=2,expert_hybrid_share=50"),
        std::string(",expert_hybrid=2,expert_hybrid_share=100"),
        std::string(",expert_hybrid=2,expert_hybrid_share=100,expert_hybrid_wait_us=0"),
        std::string(",expert_hybrid=2,expert_hybrid_share=50,expert_hybrid_threads=1,fusion=0")}) {
    const std::string options =
        "head_cert=0,expert_profile=0,gpu_experts=4,moe_nvfp4_rounds=q8,moe_situ=exact" + place;
    auto e = load_engine(whole_path.string(), "cuda", {.speculative = true, .lookup = true, .backend_opts = options});
    const auto* api = e->api();
    const auto tokens = fresh_gen(*e, prompt, 12);
    const int vocab = e->model().desc().vocab;
    // Fixed drafts from the mapped reference, so every placement verifies the same lookup rows.
    const int32_t* dt = whole_want_tokens.empty() ? tokens.data() : whole_want_tokens.data();
    const int32_t drafts[] = {dt[1], dt[2], (dt[3] + 1) % vocab};
    std::vector<float> logits;
    {
      Session s(e.get());
      std::string err;
      if (!s.init(&err)) throw std::runtime_error("session init: " + err);
      const int prefix = int(prompt.size());
      flyx_gen_params plain{};
      plain.top_p = 1.f;
      flyx_round_result r{};
      if (api->prefill(e->prefill_plan(), s.seq(), prompt.data(), prefix, &plain) || api->read(s.seq(), &r))
        throw std::runtime_error(api->last_error());
      flyx_gen_params given = plain;
      given.drafts = drafts;
      given.n_drafts = 3;
      given.drafts_at = prefix + 1;
      for (const auto& [plan, g, rows] :
           {std::tuple{e->lookup_plan(0), given, 4}, std::tuple{e->round_plan(0), plain, 1}}) {
        if (api->launch(plan, s.seq(), &g) || api->read(s.seq(), &r)) throw std::runtime_error(api->last_error());
        for (int row = 0; row < rows; ++row) {
          const size_t at = logits.size();
          logits.resize(at + size_t(vocab));
          if (api->logits(s.seq(), row, logits.data() + at)) throw std::runtime_error(api->last_error());
        }
      }
    }
    if (whole_want_tokens.empty()) {
      whole_want_tokens = tokens;
      whole_want_logits = logits;
      check(tokens.size() == 12, "the whole-expert hybrid tiny model decodes its reference");
      continue;
    }
    if (place.find("expert_hybrid_wait_us=0") != std::string::npos) {
      check(tokens == whole_want_tokens && logits == whole_want_logits,
            "whole-expert hybrid with no wait computes everything on the GPU, bit for bit (" + place + ")");
      continue;
    }
    // The pool's fast float sums are their own arithmetic (Gate 4): every row's top-1 the mapped path's, KL close.
    check(tokens.size() == 12, "whole-expert hybrid Plan A decodes 12 tokens (" + place + ")");
    double worst_kl = 0;
    bool same_top1 = true;
    for (size_t row = 0; row < logits.size(); row += size_t(vocab)) {
      const float* a = whole_want_logits.data() + row;
      const float* b = logits.data() + row;
      const auto ia = std::max_element(a, a + vocab) - a;
      const auto ib = std::max_element(b, b + vocab) - b;
      same_top1 = same_top1 && ia == ib;
      double za = 0, zb = 0, delta = 0;
      for (int i = 0; i < vocab; ++i) {
        const double x = double(a[i]) - a[ia], y = double(b[i]) - b[ib];
        const double p = std::exp(x);
        za += p;
        zb += std::exp(y);
        delta += p * (x - y);
      }
      const double kl = delta / za + std::log(zb / za);
      worst_kl = std::isfinite(kl) ? std::max(worst_kl, kl) : INFINITY;
    }
    check(same_top1, "whole-expert hybrid Plan A: every row matches the mapped top-1 (" + place + ")");
    check(worst_kl <= kCpuKlMixed,
          "whole-expert hybrid Plan A: maximum KL " + std::to_string(worst_kl) + " against mapped, at most " +
              std::to_string(kCpuKlMixed) + " (" + place + ")");
  }
}

// Device bytes the backend's model holds (weights and the copies made of them).
uint64_t weight_bytes(const Engine& e) {
  flyx_memory_info mi{};
  if (!e.api()->memory || e.api()->memory(e.bmodel(), &mi) != 0) throw std::runtime_error("memory() failed");
  return mi.weights;
}

int teacher_forced_matches(Engine& e, const std::vector<int32_t>& prompt, const std::vector<int32_t>& want) {
  int agree = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    std::vector<int32_t> p = prompt;
    p.insert(p.end(), want.begin(), want.begin() + ptrdiff_t(i));
    if (fresh_gen(e, p, 1)[0] == want[i]) ++agree;
  }
  return agree;
}

void test_chat_and_format(const std::string& model_path) {
  std::printf("Inkling-2 chat format, Jinja tojson(sort_keys=true), and grammar\n");
  auto e = load_engine(model_path, "cpu_ref");
  const auto& tok = e->tokenizer();
  check(e->chat().ok(), "chat template loaded");
  check(std::string(e->chat().format()) == "inkling2", "detected chat format is inkling2");

  // Render with Jinja including tojson(sort_keys=true) on unsorted tool call arguments.
  std::vector<ChatMessage> msgs;
  {
    ChatMessage u1;
    u1.role = "user";
    u1.content = "hello";
    msgs.push_back(std::move(u1));
    ChatMessage a1;
    a1.role = "assistant";
    a1.content = "checking";
    a1.reasoning = "thinking step";
    ToolCall tc;
    tc.id = "call_1";
    tc.name = "lookup";
    tc.arguments = ojson::parse(R"({"z":1,"a":2,"m":3})");
    a1.tool_calls.push_back(std::move(tc));
    msgs.push_back(std::move(a1));
    ChatMessage u2;
    u2.role = "user";
    u2.content = "next";
    msgs.push_back(std::move(u2));
  }
  const std::vector<ojson> tools = {ojson::parse(R"({
    "type": "function",
    "function": {
      "name": "lookup",
      "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    }
  })")};
  ChatOptions copt;
  copt.add_generation_prompt = true;
  RenderedChat rc;
  std::string err;
  const bool ok_render = e->chat().render(msgs, tools, copt, &rc, &err, false);
  check(ok_render, "Jinja chat render succeeded" + (err.empty() ? "" : ": " + err));
  check(rc.text.find(R"({"a":2,"m":3,"z":1})") != std::string::npos ||
            rc.text.find(R"({"a": 2, "m": 3, "z": 1})") != std::string::npos,
        "tojson(sort_keys=true) sorted keys a, m, z in rendered prompt");

  // Thinking switched off reaches the template as the effort it reads (it has no enable_thinking), unless the request
  // names an effort itself.
  {
    auto effort = [&](bool thinking, const char* asked) {
      ChatOptions o;
      o.enable_thinking = thinking;
      if (asked) o.kwargs["reasoning_effort"] = asked;
      RenderedChat r;
      std::string why;
      if (!e->chat().render(msgs, tools, o, &r, &why, false)) return "error: " + why;
      const std::string key = "Thinking effort level: ";
      const size_t at = r.text.find(key);
      if (at == std::string::npos) return std::string("not written");
      return r.text.substr(at + key.size(), r.text.find("<|end_message|>", at) - at - key.size());
    };
    const std::string on = effort(true, nullptr), off = effort(false, nullptr), low = effort(false, "low"),
                      none = effort(true, "none");
    check(on == "0.9" && off == "0" && low == "low" && none == "0",
          "thinking off is the template's effort none; a request's own effort stays (" + on + ", " + off + ", " + low +
              ", " + none + ")");
  }

  // Parse Inkling-2 reply with thinking, visible text, and tool call.
  auto parser = e->chat().parser(rc, &tools);
  std::string reasoning, content;
  std::vector<ToolCall> calls;
  auto collect = [&](const std::vector<OutputEvent>& evs) {
    for (const auto& ev : evs) {
      if (ev.kind == OutputEvent::kReasoning) reasoning += ev.text;
      else if (ev.kind == OutputEvent::kContent) content += ev.text;
      else if (ev.kind == OutputEvent::kToolCall) calls.push_back(ev.call);
    }
  };
  collect(parser->feed("<|content_thinking|>plan<|end_message|><|message_model|><|content_text|>hello<|end_message|>"
                       "<|message_model|>lookup<|content_invoke_tool_json|>{\"name\":\"lookup\",\"args\":{\"a\":2}}"
                       "<|end_message|>"));
  collect(parser->finish());
  check(reasoning == "plan", "parsed <|content_thinking|> section");
  check(content == "hello", "parsed <|content_text|> section");
  check(calls.size() == 1 && calls[0].name == "lookup" && calls[0].arguments.contains("a") &&
            calls[0].arguments["a"] == 2,
        "parsed <|content_invoke_tool_json|> tool call");

  // Grammar construction for tool_choice=required.
  ReplyRules rules;
  rules.tools = ReplyRules::kRequired;
  const std::string grm = e->chat().reply_grammar(tools, rules, rc);
  check(!grm.empty() && grm.find("<|content_invoke_tool_json|>") != std::string::npos,
        "Inkling-2 XGrammar structural tag generated");

  {
    std::vector<int32_t> markers;
    for (const std::string& text : e->chat().reply_tokens()) markers.push_back(tok.added_id(text));
    // A reply as the model writes it, every marker its control token: the grammar takes a marker's token where a
    // delimiter spells it and nowhere else.  A grammar that knows no marker takes none of them (they are special
    // tokens) and is left with their spelling in ordinary tokens.  The stop token as in the real model's file,
    // <|content_model_end_sampling|>: <|end_message|> closes a section and the reply may go on.
    const int32_t eos = tok.added_id("<|content_model_end_sampling|>");
    Grammar g;
    auto matcher = [](Grammar& grammar, const std::string& tag) {
      std::string why;
      auto m = grammar.matcher(tag, &why);
      if (!m) throw std::runtime_error(why);
      return m;
    };
    auto take = [](GrammarMatcher& m, const std::vector<int32_t>& ids) {
      for (int32_t id : ids)
        if (!m.accept(id)) return false;
      return true;
    };
    auto admits = [&](const std::string& tag, const std::string& reply) {
      auto m = matcher(g, tag);
      return take(*m, tok.encode(reply)) && m->can_end();
    };
    auto mask_allows = [&](GrammarMatcher& m, int32_t id) {
      std::vector<uint32_t> mask(g.words());
      m.allowed(mask.data());
      return (mask.at(size_t(id) / 32) & (1u << (size_t(id) % 32))) != 0;
    };
    const std::vector<TextSpan> no_literals;
    const std::string text_begin = "<|message_model|><|content_text|>";
    const std::string end_message = "<|end_message|>";
    const int32_t end_id = tok.added_id(end_message);
    const std::string thought = "<|message_model|><|content_thinking|>plan<|end_message|>";
    const std::string hello = text_begin + "hello" + end_message;
    const std::string call_begin = R"(<|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":)";
    const std::string call = call_begin + R"({"a":2}})" + end_message;
    const std::vector<int32_t> written = tok.encode(thought + call);
    const int64_t as_tokens = std::count_if(written.begin(), written.end(), [&](int32_t id) {
      return std::find(markers.begin(), markers.end(), id) != markers.end();
    });
    check(markers.size() == 5 && std::none_of(markers.begin(), markers.end(), [](int32_t id) { return id < 0; }) &&
              as_tokens == 6,
          "the format names its reply markers, each a control token of the model");
    g.init(tok, tok.n_tokens(), {eos});
    {
      auto fallback = matcher(g, grm);
      check(!fallback->accept(tok.added_id("<|message_model|>")) &&
                take(*fallback, tok.encode(thought + call, &no_literals)) && fallback->can_end(),
            "a grammar that knows no markers requires their ordinary spellings");
    }
    g.init(tok, tok.n_tokens(), {eos}, markers);
    check(admits(grm, thought + call), "the same tag takes the control tokens after the vocabulary changes");

    const std::string auto_grm = e->chat().reply_grammar(tools, ReplyRules{}, rc);
    auto quoting = matcher(g, auto_grm);
    const int32_t text_id = tok.added_id("<|content_text|>");
    check(take(*quoting, tok.encode(text_begin + "a")) && !mask_allows(*quoting, text_id) &&
              !quoting->accept(text_id) && take(*quoting, tok.encode("<|content_text|>", &no_literals)) &&
              take(*quoting, tok.encode("b" + end_message)) && quoting->can_end(),
          "a section can quote an opening marker only in ordinary tokens");
    auto spelled_end = matcher(g, auto_grm);
    check(take(*spelled_end, tok.encode(text_begin + "a")) &&
              !take(*spelled_end, tok.encode(end_message, &no_literals)),
          "a section refuses an end marker spelled in ordinary tokens");
    auto closed = matcher(g, auto_grm);
    check(take(*closed, tok.encode(hello)) && closed->can_end() && !take(*closed, tok.encode("b")) &&
              closed->accept(tok.added_id("<|message_model|>")) &&
              !closed->accept(tok.added_id("<|content_thinking|>")),
          "the end token closes the text section, allowing a call header but no more text or thinking");
    auto middle = matcher(e->grammar(), grm);
    check(take(*middle, tok.encode("<|message_model|><|content_thinking|>plan")) && !middle->accept(end_id) &&
              !take(*middle, tok.encode(end_message, &no_literals)),
          "the tiny model's stop marker cannot close thinking before a required call, even spelled in ordinary tokens");
    auto stopped = matcher(e->grammar(), auto_grm);
    check(take(*stopped, tok.encode(text_begin + "hello")) && !stopped->can_end() &&
              stopped->accept(end_id) && stopped->can_end(),
          "the tiny model's stop marker completes a text reply at its section end");

    ReplyRules json_answer;
    json_answer.json = true;
    json_answer.schema = ojson::parse(R"({"type":"object","properties":{"s":{"type":"string"}},"required":["s"]})");
    auto string_case = [&](const std::string& tag, const std::string& prefix, const std::string& suffix) {
      auto m = matcher(g, tag);
      return take(*m, tok.encode(prefix)) && !mask_allows(*m, end_id) && !m->accept(end_id) &&
             take(*m, tok.encode(suffix)) && mask_allows(*m, end_id) && m->accept(end_id) && m->can_end();
    };
    check(string_case(e->chat().reply_grammar({}, json_answer, rc), text_begin + R"({"s":"a)", R"("})"),
          "JSON answer masks and refuses the end token inside a string and takes it after the object");
    auto string_tools = tools;
    auto& parameters = string_tools[0]["function"]["parameters"];
    parameters = json_answer.schema;
    parameters["properties"]["s"]["maxLength"] = 64;
    check(string_case(e->chat().reply_grammar(string_tools, rules, rc), call_begin + R"({"s":"a)", R"("}})"),
          "tool call masks and refuses the end token inside a bounded string argument and takes it after the call");

    std::vector<ojson> marked_tools;
    for (const std::string& marker : e->chat().reply_tokens()) {
      auto tool = tools.front();
      tool["function"]["name"] = "x" + marker + "y";
      marked_tools.push_back(std::move(tool));
    }
    // A name that holds a reply marker would put the marker in its call's header: no grammar offers that call.
    check(e->chat().reply_grammar(marked_tools, rules, rc).empty(),
          "tools whose names all hold a reply marker leave no call a grammar could offer");
    // Under tool_choice auto they leave the reply as without tools: a JSON answer's grammar where one is asked.  A call
    // required of them, or forced to one, is refused for them (none can be called), not for the format.
    check(e->chat().reply_grammar(marked_tools, json_answer, rc) == e->chat().reply_grammar({}, json_answer, rc),
          "tools whose names all hold a reply marker, tool_choice auto with a JSON answer: the answer's grammar");
    for (const auto choice : {ReplyRules::kRequired, ReplyRules::kForced}) {
      Session session(e.get());
      Request request;
      ChatMessage user;
      user.role = "user";
      user.content = "hello";
      request.messages.push_back(std::move(user));
      request.tools = marked_tools;
      request.rules.tools = choice;
      request.rules.forced = marked_tools.front()["function"]["name"].get<std::string>();
      RenderedChat rendered;
      PreparedRequest prepared;
      std::string why;
      const bool ok = session.init(&why) && render_request(e->chat(), tok, request, &rendered, &why) &&
                      prepare_request(*e, session, request, rendered, &prepared, &why);
      const std::string want = choice == ReplyRules::kRequired
                                   ? "none of the tools can be called in this model's reply format"
                                   : "tool_choice names the function '" + request.rules.forced +
                                         "', which this model's reply format cannot call";
      check(!ok && prepared.invalid && why == want,
            std::string("a call ") + (choice == ReplyRules::kRequired ? "required of" : "forced to one of") +
                " tools whose names all hold a reply marker: refused for the tools (" + why + ")");
    }
    marked_tools.push_back(tools.front());
    check(e->chat().reply_grammar(marked_tools, rules, rc) == grm,
          "a tool whose name holds a reply marker is left out beside a callable one");

    // Thinking switched off: the reply has no thinking section, with tools and without, and is otherwise the
    // model's (as many text sections as it writes); left on, a reply with no tools is not held to anything.
    ReplyRules quiet;
    quiet.thinking = false;
    const std::string quiet_text = e->chat().reply_grammar({}, quiet, rc);
    const std::string quiet_tools = e->chat().reply_grammar(tools, quiet, rc);
    check(e->chat().reply_grammar({}, ReplyRules{}, rc).empty() && admits(quiet_text, hello) &&
              !admits(quiet_text, thought + hello) && admits(quiet_tools, hello) &&
              admits(quiet_tools, call) && !admits(quiet_tools, thought + call) &&
              admits(auto_grm, thought + hello) && admits(auto_grm, thought + call),
          "thinking off: text or calls, no thinking section; on: an optional one first");
    check(admits(quiet_text, hello + hello) && !admits(quiet_text, hello + thought) && !admits(quiet_text, hello + call),
          "thinking off, no tools: text sections and nothing else");
  }

  // Round-trip tokenizer encode/decode on control tokens and text.
  auto ids = tok.encode("<|message_user|><|content_text|>hello<|end_message|>");
  check(!ids.empty() && ids.front() == 264 && ids.back() == 269, "inkling2/o200k tokenizer encodes control tokens");
}

// ---- Prefill borrow execution & multi-session between-pass yield tests (mock GPU over cpu_ref) ----

using namespace flyx::test::fake_borrow;
using namespace flyx::test::fake_backend;

void test_prefill_borrows_exec(const std::string& model_path) {
  std::printf("\n-- Prefill borrows execution & multi-session yield tests --\n");
  const os::ScopedHostMemoryForTest host_memory([] {
    os::HostMemory m;
    m.total = m.host_total = 32ull << 30;
    m.available = m.host_available = 24ull << 30;
    return m;
  });
  // Keep cpu_ref backend alive while mock delegates to it.
  auto cpu_eng = load_engine(model_path, "cpu_ref", {.max_ctx = 2048, .prefill_chunk = 256});
  g_fake_borrow.cpu = cpu_eng->api();
  g_fake_borrow_api = *g_fake_borrow.cpu;
  g_fake_borrow_api.set_resource_plan = nullptr;
  g_fake_borrow_api.name = "test-prefill-borrow";
  g_fake_borrow_api.last_error = fake_borrow_last_error;
  g_fake_borrow_api.probe = fake_borrow_probe;
  g_fake_borrow_api.device_stats = fake_borrow_device_stats;
  g_fake_borrow_api.link_rate = fake_borrow_link_rate;
  g_fake_borrow_api.estimate_load = fake_borrow_estimate_load;
  g_fake_borrow_api.open = fake_borrow_open;
  g_fake_borrow_api.memory = fake_borrow_memory;
  g_fake_borrow_api.seq_size = fake_borrow_seq_size;
  g_fake_borrow_api.seq_new = fake_borrow_seq_new;
  g_fake_borrow_api.seq_new_in = fake_borrow_seq_new_in;
  g_fake_borrow_api.seq_free = fake_borrow_seq_free;
  g_fake_borrow_api.lower = fake_borrow_lower;
  g_fake_borrow_api.plan_free = fake_borrow_plan_free;
  g_fake_borrow_api.request_boundary = fake_borrow_request_boundary;
  g_fake_borrow_api.set_expert_residency = fake_borrow_set_expert_residency;
  g_fake_borrow_api.expert_cold_routes = fake_borrow_expert_cold_routes;
  g_fake_borrow_api.prefill = fake_borrow_prefill;
  g_fake_borrow_api.ready = fake_borrow_ready;
  g_fake_borrow_api.replay_head = fake_borrow_replay_head;
  g_fake_borrow_api.launch = fake_borrow_launch;
  g_fake_borrow_api.launch_batch = fake_borrow_launch_batch;
  g_fake_borrow_api.seq_limits = fake_borrow_seq_limits;
  g_fake_borrow_api.keep_lent_pages = fake_borrow_keep_lent_pages;
  register_builtin_backend("test-prefill-borrow", fake_borrow_entry);

  auto make_opts = [](const std::string& plan_switch) {
    EngineOptions eo;
    eo.backend = "test-prefill-borrow";
    eo.max_ctx = 2048;
    eo.ctx_given = true;
    eo.prefill_chunk = 0;  // auto -> elastic fit settles at 256
    eo.kv_method = "exact";
    eo.kv_ram = int64_t(32ull << 30);
    eo.speculative = false;
    eo.drafter = "none";
    eo.plan_switch = plan_switch;
    return eo;
  };
  auto set_profile_dir = [](const char* value) {
#if defined(_WIN32)
    _putenv_s(env::kStrataProfileDir, value);
#else
    if (*value) setenv(env::kStrataProfileDir, value, 1);
    else unsetenv(env::kStrataProfileDir);
#endif
  };
  // Lifecycle cases need profitable borrows at the widths the probe reached. Supply repeatable feedback samples
  // with a fixed dispatch cost so the host's load cannot change which borrow these cases exercise.
  auto price_lifecycle_borrow = [](Engine& e) {
    for (int width : e.borrow_pass_times().widths())
      for (size_t i = 0; i < plan::kRecentPasses; ++i) e.note_pass_time(width, 200.0 + width / 32.0);
  };
  // Borrow mechanics subtests run on a funded device: Track D refuses a
  // borrow its return cannot fund (upload + workspace + growth + fence
  // against live free), so the tight reset() default that OOM tests need
  // would refuse every borrow here. Topping up after load keeps load-time
  // settling (256-row base) identical while funding the borrow's peak.
  // Explicit OOM injections (oom_above_rows, temp_extra_bytes, partial
  // shrink) still fire: funding never masks a fault hook.
  auto fund_loan_device = [] { g_fake_borrow.free_vram += 2ull << 30; };

  std::vector<int32_t> prompt_1024(1024);
  for (size_t i = 0; i < prompt_1024.size(); ++i) prompt_1024[i] = 10 + int32_t((i * 13 + 7) % 230);
  std::vector<int32_t> prompt_1536(1536);
  for (size_t i = 0; i < prompt_1536.size(); ++i) prompt_1536[i] = 10 + int32_t((i * 17 + 3) % 230);
  std::vector<int32_t> prompt_64(64);
  for (size_t i = 0; i < prompt_64.size(); ++i) prompt_64[i] = 20 + int32_t((i * 11 + 5) % 220);

  auto run_gen = [](Engine& eng, const std::vector<int32_t>& prompt, int n_new, GenerateResult* out_res,
                    bool prefill_only = false, std::function<void(int, int)> on_prefill = nullptr,
                    std::atomic<bool>* cancel = nullptr, std::string* out_text = nullptr) {
    Session s(&eng);
    std::string err;
    check(s.init(&err), "borrow exec: Session::init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = n_new;
    rq.ignore_eos = true;
    rq.prefill_only = prefill_only;
    rq.on_prefill = std::move(on_prefill);
    rq.cancel = cancel;
    std::vector<int32_t> out;
    if (out_text) out_text->clear();
    TextSink sink = [&](std::string_view piece, const int32_t* t, int k) {
      out.insert(out.end(), t, t + k);
      if (out_text) out_text->append(piece.data(), piece.size());
      return true;
    };
    *out_res = {};
    const int rc = generate(s, rq, sink, out_res, &err);
    check(rc == 0 || cancel != nullptr, "borrow exec: generate: " + err);
    return out;
  };

  // Baseline: --plan-switch off (no prefill borrow, 256-row passes throughout).
  std::vector<int32_t> want_1024, want_1536, want_64;
  std::string want_text_1536, want_text_64;
  {
    g_fake_borrow.reset(2048);
    Engine e;
    std::string err;
    // The old borrow baseline explicitly required the retired switch. Never construct
    // a session on a failed load. Exercise its prompt lengths on the unified path.
    const bool loaded = e.load(model_path, make_opts("off"), &err);
    check(!loaded && !e.bmodel() && err.find("--plan-switch off") != std::string::npos,
          "refuse the legacy borrow baseline before opening a session: " + err);
    if (!loaded) {
      auto automatic = load_engine(model_path, "cpu_ref", {.max_ctx = 2048, .prefill_chunk = 0});
      for (const auto* prompt : {&prompt_64, &prompt_1024, &prompt_1536}) {
        GenerateResult fixed{}, fitted{};
        const auto expected = run_gen(*cpu_eng, *prompt, 8, &fixed);
        const auto actual = run_gen(*automatic, *prompt, 8, &fitted);
        check(expected.size() == 8 && actual == expected, "unified prefill preserves tokens across chunk sizes");
      }
      return;
    }
    check(e.prefill_chunk() == 256 && !e.plan_dynamic(),
          "borrow baseline: prefill_chunk=256, dynamic off (chunk=" + std::to_string(e.prefill_chunk()) +
              " dyn=" + std::to_string(e.plan_dynamic()) + ")");
    GenerateResult r{};
    want_1024 = run_gen(e, prompt_1024, 12, &r);
    want_1536 = run_gen(e, prompt_1536, 8, &r, false, nullptr, nullptr, &want_text_1536);
    want_64 = run_gen(e, prompt_64, 8, &r, false, nullptr, nullptr, &want_text_64);
    check(want_1024.size() == 12 && want_1536.size() == 8 && want_64.size() == 8, "borrow baseline produced tokens");
  }

  // Subtest A: Full prefill borrow lifecycle + request_boundary(2) + Gate 4 bit-identity.
  {
    g_fake_borrow.reset(2048);
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "borrow subtest A load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    check(e.plan_dynamic() && e.prefill_chunk() == 256,
          "borrow subtest A: dynamic on, base prefill_chunk=256 (chunk=" + std::to_string(e.prefill_chunk()) +
              " dyn=" + std::to_string(e.plan_dynamic()) + ")");
    g_fake_borrow.prefill_calls.clear();
    g_fake_borrow.decode_experts.clear();
    g_fake_borrow.residency_history.clear();
    g_fake_borrow.boundary2_calls = 0;
    g_fake_borrow.moves.clear();

    GenerateResult r{};
    const auto got = run_gen(e, prompt_1024, 12, &r);
    check(same_tokens(got, want_1024), "borrow subtest A: Gate 4 bit-identical tokens vs no-borrow");
    // The borrow through L4: borrow, lower, pass (nothing kept: no scope-guard
    // retention, the return fence lives in the L2 quote), free, return.
    check(g_fake_borrow.moves == "s-l-p-f-g-" && !g_fake_borrow.keeping,
          "borrow subtest A: the borrow moves keep nothing, its pass none (moves " + g_fake_borrow.moves + ")");
    check(r.plan_note.find("prefill borrow:") != std::string::npos, "borrow subtest A: plan_note records prefill borrow");
    check(g_fake_borrow.prefill_calls.size() == 1 && g_fake_borrow.prefill_calls[0].rows == 1024 &&
              g_fake_borrow.prefill_calls[0].is_borrow && g_fake_borrow.prefill_calls[0].experts < 2,
          "borrow subtest A: ran single 1024-row borrowed pass with borrowed experts");
    check(g_fake_borrow.boundary2_calls == 1, "borrow subtest A: used request_boundary(2) before returning experts");
    check(g_fake_borrow.refused_residency_calls == 0, "borrow subtest A: zero refused residency calls");
    check(g_fake_borrow.current_experts == 2 && g_fake_borrow.borrow_plans_live == 0 && g_fake_borrow.borrow_ws == 0,
          "borrow subtest A: restored 2 experts and freed temporary borrow workspace");
    check(!g_fake_borrow.decode_experts.empty(), "borrow subtest A: ran decode rounds");
    bool all_decode_at_base = true;
    for (int ex : g_fake_borrow.decode_experts)
      if (ex != 2) all_decode_at_base = false;
    check(all_decode_at_base, "borrow subtest A: every decode round ran at full base residency (2 experts)");
  }

  // Subtest B: OOM backoff when widest candidate fails lower_prefill with FLYX_ERR_OOM.
  {
    g_fake_borrow.reset(2048);
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "borrow subtest B load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    g_fake_borrow.prefill_calls.clear();
    g_fake_borrow.oom_above_rows = 512;  // 1024 fails OOM -> must back off to 512!
    g_fake_borrow.moves.clear();
    GenerateResult r{};
    const auto got = run_gen(e, prompt_1024, 12, &r);
    check(same_tokens(got, want_1024), "borrow subtest B (OOM backoff): bit-identical tokens");
    // The refused width, the narrower one's restore, borrow, and lower (nothing
    // kept: no keep_lent_pages scopes), the passes, the free and the return.
    check(g_fake_borrow.moves == "s-x-g-s-l-p-p-f-g-" && !g_fake_borrow.keeping,
          "borrow subtest B: the backoff keeps nothing (moves " + g_fake_borrow.moves + ")");
    check(g_fake_borrow.prefill_calls.size() == 2 && g_fake_borrow.prefill_calls[0].rows == 512 &&
              g_fake_borrow.prefill_calls[0].is_borrow,
          "borrow subtest B: backed off cleanly to 512-row borrowed passes");
    check(g_fake_borrow.current_experts == 2 && g_fake_borrow.borrow_plans_live == 0,
          "borrow subtest B: restored base experts and freed borrow plan");
  }

  // Subtest C: Unconditional return on prefill_only and mid-prefill cancel.
  {
    g_fake_borrow.reset(512);  // max_prefill_rows=512 -> 1024 prompt runs 2 passes of 512
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "borrow subtest C load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    g_fake_borrow.prefill_calls.clear();
    GenerateResult r{};
    (void)run_gen(e, prompt_1024, 0, &r, /*prefill_only=*/true);
    check(!g_fake_borrow.prefill_calls.empty() && g_fake_borrow.prefill_calls[0].is_borrow,
          "borrow subtest C (prefill_only): used wide borrow pass");
    check(g_fake_borrow.current_experts == 2 && g_fake_borrow.borrow_plans_live == 0 && !e.prefill_borrow_active(),
          "borrow subtest C (prefill_only): unconditionally returned experts and freed wide plan");

    // Cancel after pass 1 of a 2-pass borrowed prefill.
    g_fake_borrow.prefill_calls.clear();
    std::atomic<bool> cancel{false};
    (void)run_gen(
        e, prompt_1024, 12, &r, /*prefill_only=*/false,
        [&](int done, int total) {
          if (done > 0 && done < total) cancel.store(true);
        },
        &cancel);
    check(r.usage.finish_reason == FLYX_FINISH_CANCEL, "borrow subtest C (cancel): cancelled mid-prefill");
    check(g_fake_borrow.current_experts == 2 && g_fake_borrow.borrow_plans_live == 0 && !e.prefill_borrow_active(),
          "borrow subtest C (cancel): unconditionally returned experts and freed wide plan on cancel");
  }

  // Subtest D: Multi-session Scheduler between-pass preemption yield ("between-pass return").
  {
    g_fake_borrow.reset(512);  // 1536-token prompt -> 3 wide passes of 512 rows; base is 6 passes of 256 rows
    SchedulerOptions so;
    so.max_sessions = 2;
    so.batch_rounds = false;
    Scheduler sched(model_path, make_opts("auto"), so);
    std::string err;
    check(sched.ok(&err), "borrow subtest D Scheduler init: " + err);
    fund_loan_device();
    if (sched.engine()) price_lifecycle_borrow(*sched.engine());
    g_fake_borrow.prefill_calls.clear();
    g_fake_borrow.refused_residency_calls = 0;

    std::shared_ptr<Job> job_b;
    std::atomic<bool> b_submitted{false};
    // During Request A's first wide pass (call_idx == 0), submit Request B from another thread so Scheduler sees B
    // waiting right after pass 1 finishes and triggers between-pass yield before pass 2!
    g_fake_borrow.on_prefill = [&](int rows, bool is_borrow, int call_idx) {
      if (call_idx == 0 && is_borrow && rows == 512 && !b_submitted.exchange(true)) {
        Request rb;
        rb.chat = false;
        rb.tokens = prompt_64;
        rb.gen.max_new_tokens = 8;
        rb.gen.ignore_eos = true;
        rb.label = "req-B";
        std::string serr;
        int status = 0;
        job_b = sched.submit(std::move(rb), &serr, &status);
        check(job_b != nullptr, "borrow subtest D: submit Request B mid-borrow: " + serr);
      }
    };

    Request ra;
    ra.chat = false;
    ra.tokens = prompt_1536;
    ra.gen.max_new_tokens = 8;
    ra.gen.ignore_eos = true;
    ra.label = "req-A";
    int status_a = 0;
    auto job_a = sched.submit(std::move(ra), &err, &status_a);
    check(job_a != nullptr, "borrow subtest D: submit Request A: " + err);

    auto collect = [](const std::shared_ptr<Job>& j, GenerateResult* out_res, std::string* out_text) {
      JobEvent ev{};
      out_text->clear();
      while (j->next(&ev, 30000)) {
        if (ev.kind == JobEvent::kContent || ev.kind == JobEvent::kReasoning) {
          *out_text += ev.text;
        } else if (ev.kind == JobEvent::kDone) {
          *out_res = std::move(ev.result);
          return true;
        } else if (ev.kind == JobEvent::kError) {
          check(false, "borrow subtest D job error: " + ev.text);
          return false;
        }
      }
      check(false, "borrow subtest D job timed out");
      return false;
    };

    GenerateResult res_a{}, res_b{};
    std::string text_a, text_b;
    check(collect(job_a, &res_a, &text_a), "borrow subtest D: Request A finished");
    check(job_b != nullptr && collect(job_b, &res_b, &text_b), "borrow subtest D: Request B finished");

    check(text_a == want_text_1536 && res_a.usage.new_tokens == 8,
          "borrow subtest D: Request A output bit-identical after between-pass yield");
    check(text_b == want_text_64 && res_b.usage.new_tokens == 8,
          "borrow subtest D: Request B output bit-identical");

    // Verify true between-pass yield: pass 1 ran wide (512, borrowed), then remaining passes of A dropped to 256 (base)
    // and Request B's 64-row prefill interleaved BEFORE Request A finished all its passes!
    bool saw_wide_a = false, saw_base_a_after = false, saw_b_interleaved = false;
    int a_base_passes = 0;
    for (size_t i = 0; i < g_fake_borrow.prefill_calls.size(); ++i) {
      const auto& c = g_fake_borrow.prefill_calls[i];
      if (i == 0 && c.is_borrow && c.rows == 512 && c.experts < 2) saw_wide_a = true;
      if (i > 0 && !c.is_borrow && c.rows == 256 && c.experts == 2) {
        saw_base_a_after = true;
        ++a_base_passes;
      }
      if (i > 0 && c.rows == 64 && c.experts == 2 && a_base_passes < 4) saw_b_interleaved = true;
    }
    check(saw_wide_a, "borrow subtest D: Request A pass 1 ran wide under borrow (512 rows)");
    check(saw_base_a_after && a_base_passes == 4,
          "borrow subtest D: Request A returned borrow after pass 1 and finished remaining 1024 tokens in 4x256 base passes");
    check(saw_b_interleaved,
          "borrow subtest D: Request B was admitted immediately after pass 1 yield (interleaved with A's base passes)");
    check(g_fake_borrow.current_experts == 2 && g_fake_borrow.borrow_plans_live == 0 &&
              g_fake_borrow.refused_residency_calls == 0,
          "borrow subtest D: clean final residency and zero refused residency calls");
  }

  // Subtest E: the borrow is its session's.  Another session's generation that ends (here before it ever started)
  // leaves the borrow, its wide plan and its borrowed experts alone; one that wants to start waits in its start, asks
  // the owner to yield, and starts once the owner's next pass boundary returned the borrow (the barrier then applies:
  // no other request is open).
  {
    g_fake_borrow.reset(512);  // 1536-token prompt: three 512-row borrowed passes
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "borrow subtest E load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    Session sa(&e), sb(&e), sc(&e);  // sc's generation never starts: it needs no sequence
    check(sa.init(&err) && sb.init(&err), "borrow subtest E: Session::init: " + err);
    auto request = [](const std::vector<int32_t>& prompt, int n_new) {
      GenerateRequest rq;
      rq.prompt = prompt;
      rq.max_new_tokens = n_new;
      rq.ignore_eos = true;
      return rq;
    };
    std::vector<int32_t> got_a, got_b;
    auto sink_to = [](std::vector<int32_t>* out) {
      return [out](std::string_view, const int32_t* t, int k) {
        out->insert(out->end(), t, t + k);
        return true;
      };
    };
    const GenerateRequest req_a = request(prompt_1536, 8), req_b = request(prompt_64, 8), req_c = request(prompt_64, 4);
    {
      // Warm B's prompt so its next start can go straight from prepare() to admission without trying a borrow.
      GenerateRequest warm = req_b;
      warm.keep_checkpoint = int(warm.prompt.size());
      Generation gb(&sb, warm, {});
      while (!gb.done()) gb.advance(true);
    }
    g_fake_borrow.prefill_calls.clear();
    g_fake_borrow.refused_residency_calls = 0;
    Generation ga(&sa, req_a, sink_to(&got_a));
    while (!ga.done() && g_fake_borrow.prefill_calls.empty()) ga.advance(true);
    check(e.owns_prefill_borrow(sa) && g_fake_borrow.prefill_calls.size() == 1 && g_fake_borrow.prefill_calls[0].is_borrow,
          "borrow subtest E: A holds the borrow after its first wide pass");
    {
      // C's generation ends without running: its end (and a failure's) must not end A's borrow.
      Generation gc(&sc, req_c, sink_to(&got_b));
    }
    check(e.owns_prefill_borrow(sa) && g_fake_borrow.borrow_plans_live == 1 && g_fake_borrow.current_experts < 2,
          "borrow subtest E: another session's generation ending leaves A's borrow, wide plan and borrowed experts");
    Generation gb(&sb, req_b, sink_to(&got_b));
    check(gb.advance(true) == Generation::Progress::kBusy && g_fake_borrow.requests == 1 && e.owns_prefill_borrow(sa),
          "borrow subtest E: B waits to start while A's borrow is held (no request of its own opened)");
    bool waited_at_barrier = false;
    g_fake_borrow.before_prefill_barrier = [&] {
      // Interleave B's admission after the wide plan was freed and before the backend sets A's barrier.
      waited_at_barrier = g_fake_borrow.borrow_plans_live == 0 && gb.advance(false) == Generation::Progress::kBusy &&
                          g_fake_borrow.requests == 1;
    };
    ga.advance(true);  // A's next pass boundary: the yield B asked for
    g_fake_borrow.before_prefill_barrier = nullptr;
    check(waited_at_barrier, "borrow subtest E: B cannot open between A freeing the plan and setting the barrier");
    check(!e.prefill_borrow_active() && g_fake_borrow.current_experts == 2 && g_fake_borrow.borrow_plans_live == 0 &&
              g_fake_borrow.refused_residency_calls == 0 && g_fake_borrow.boundary2_calls == 1,
          "borrow subtest E: A ended its borrow at the pass boundary, the barrier applied and the experts came back");
    while (!ga.done() || !gb.done()) {
      if (!ga.done()) ga.advance(true);
      if (!gb.done()) gb.advance(true);
    }
    check(same_tokens(got_a, want_1536) && same_tokens(got_b, want_64),
          "borrow subtest E: both generations give the no-borrow tokens");
  }

  {
    g_fake_borrow.reset(512);
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "load for nonblocking borrow admission: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    Session sa(&e), sb(&e);
    check(sa.init(&err) && sb.init(&err), "initialize nonblocking borrow admission sessions: " + err);
    GenerateRequest req_a, req_b;
    req_a.prompt = prompt_1536;
    req_a.max_new_tokens = 1;
    req_b.prompt = prompt_64;
    req_b.max_new_tokens = 1;
    req_b.keep_checkpoint = int(prompt_64.size());
    {
      Generation warm(&sb, req_b, {});
      while (!warm.done()) warm.advance(true);
    }
    int checks_b = 0;
    g_fake_borrow.on_check_replay = [&](flyx_seq* seq) {
      if (seq == sb.seq()) ++checks_b;
    };
    Generation ga(&sa, req_a, {});
    std::unique_ptr<Generation> gb;
    std::future<Generation::Progress> attempted;
    bool returned_while_a_borrowing = false;
    bool skipped_route_refresh = false;
    g_fake_borrow.before_borrow_shrink = [&] {
      // A passed the sole-generation check and still holds the borrow lock, with no owner published yet.
      if (gb) return;
      const int routes_before_admission = g_fake_borrow.route_queries.load();
      gb = std::make_unique<Generation>(&sb, req_b, TextSink{});
      attempted = std::async(std::launch::async, [&] { return gb->advance(false); });
      returned_while_a_borrowing = attempted.wait_for(std::chrono::seconds(2)) == std::future_status::ready;
      skipped_route_refresh = routes_before_admission > 0 && g_fake_borrow.route_queries == routes_before_admission;
    };
    ga.advance(true);
    g_fake_borrow.before_borrow_shrink = nullptr;
    check(returned_while_a_borrowing && attempted.get() == Generation::Progress::kBusy && g_fake_borrow.requests == 1,
          "nonblocking admission returns busy while another thread is taking the borrow");
    check(skipped_route_refresh, "nonblocking admission skips the route query during another thread's shrink");
    const int prepared = returned_while_a_borrowing ? checks_b : 0;
    if (returned_while_a_borrowing)
      check(gb->advance(false) == Generation::Progress::kBusy && g_fake_borrow.requests == 1,
            "prepared admission retries without opening while the borrow is held");
    while (!ga.done()) ga.advance(true);
    if (attempted.valid()) attempted.get();
    while (gb && !gb->done()) gb->advance(true);
    g_fake_borrow.on_check_replay = nullptr;
    check(gb && prepared > 0 && checks_b == prepared && gb->result().usage.reused_tokens == int(prompt_64.size()),
          "request resumes admission with its prepared prompt and reply head");
  }

  // Subtest F: a return the backend refuses.  A request opened on another session in the moment before A's borrow
  // began (raw request_boundary here) is open when A ends its borrow: the barrier is not set (1) and the experts stay
  // borrowed through A's decode (its tokens unchanged), the boundary closing A's request still finds the other open, and
  // the boundary that closes the last one returns them.  A later borrow is not taken while a return is due.
  {
    g_fake_borrow.reset(512);
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "borrow subtest F load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    Session sa(&e), sb(&e);
    check(sa.init(&err) && sb.init(&err), "borrow subtest F: Session::init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt_1024;
    rq.max_new_tokens = 12;
    rq.ignore_eos = true;
    std::vector<int32_t> got;
    g_fake_borrow.prefill_calls.clear();
    g_fake_borrow.decode_experts.clear();
    {
      Generation ga(&sa, rq, [&](std::string_view, const int32_t* t, int k) {
        got.insert(got.end(), t, t + k);
        return true;
      });
      while (!ga.done() && g_fake_borrow.prefill_calls.empty()) ga.advance(true);
      check(e.owns_prefill_borrow(sa) && g_fake_borrow.current_experts < 2, "borrow subtest F: A took a borrow");
      const int borrowed = g_fake_borrow.current_experts;
      check(e.api()->request_boundary(sb.seq(), 1) == 0, "borrow subtest F: another request opens");
      while (!ga.done()) ga.advance(true);
      check(same_tokens(got, want_1024), "borrow subtest F: A's tokens are the no-borrow ones with the experts still borrowed");
      check(!e.prefill_borrow_active() && g_fake_borrow.current_experts == borrowed && g_fake_borrow.borrow_plans_live == 0,
            "borrow subtest F: the refused return keeps the experts borrowed, the wide plan freed");
      bool decoded_borrowed = !g_fake_borrow.decode_experts.empty();
      for (int ex : g_fake_borrow.decode_experts) decoded_borrowed = decoded_borrowed && ex == borrowed;
      check(decoded_borrowed, "borrow subtest F: A decoded at the borrowed split (the return was not made)");
    }
    check(g_fake_borrow.current_experts < 2 && g_fake_borrow.requests == 1,
          "borrow subtest F: closing A's request with another open still defers the return");
    GenerateResult r{};
    check(e.api()->request_boundary(sb.seq(), 0) == 0, "borrow subtest F: the other request closes");
    e.settle_borrow_return();  // as the closing generation's ~Generation does
    check(g_fake_borrow.current_experts == 2, "borrow subtest F: the last request's boundary returned the experts");
    // A later request on A's session (the mock fits two sessions): its own borrow, from the base split and back.
    GenerateRequest later;
    later.prompt = prompt_1536;
    later.max_new_tokens = 8;
    later.ignore_eos = true;
    std::vector<int32_t> again;
    g_fake_borrow.prefill_calls.clear();
    check(generate(sa, later,
                   [&](std::string_view, const int32_t* t, int k) {
                     again.insert(again.end(), t, t + k);
                     return true;
                   },
                   &r, &err) == 0,
          "borrow subtest F: a later request runs: " + err);
    check(same_tokens(again, want_1536) && !g_fake_borrow.prefill_calls.empty() && g_fake_borrow.prefill_calls[0].is_borrow &&
              g_fake_borrow.current_experts == 2 && !e.prefill_borrow_active(),
          "borrow subtest F: a later request takes its own borrow from the base split and returns it");
  }

  // Subtest G: the session's own pass cap (seq_limits; CUDA: a pageable K/V layer's ring of slots) bounds the borrow's
  // width below the device's (max_prefill_rows 2048, which alone gives subtest A's one 1024-row pass): two 512-row
  // borrowed passes, as the backend refuses a pass above it.
  {
    g_fake_borrow.reset(2048);
    g_fake_borrow.seq_max_rows = 512;
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "borrow subtest G load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    g_fake_borrow.prefill_calls.clear();
    GenerateResult r{};
    const auto got = run_gen(e, prompt_1024, 12, &r);
    bool within = !g_fake_borrow.prefill_calls.empty();
    for (const auto& c : g_fake_borrow.prefill_calls) within = within && c.rows <= 512;
    check(same_tokens(got, want_1024) && within && g_fake_borrow.prefill_calls.size() == 2 &&
              g_fake_borrow.prefill_calls[0].is_borrow && g_fake_borrow.prefill_calls[0].rows == 512,
          "borrow subtest G: the session's 512-row cap gives two 512-row borrowed passes, the no-borrow tokens");
    check(g_fake_borrow.current_experts == 2 && g_fake_borrow.borrow_plans_live == 0 && !e.prefill_borrow_active(),
          "borrow subtest G: restored base experts and freed borrow plan");
  }

  // A full first pass feeds the price before progress, unless another generation lived during that pass.
  {
    g_fake_borrow.reset(512);
    std::string err;
    Engine e;
    check(e.load(model_path, make_opts("auto"), &err), "load for first-pass timing: " + err);
    GenerateRequest req;
    req.prompt.assign(prompt_1024.begin(), prompt_1024.begin() + 256);
    req.max_new_tokens = 1;
    size_t samples_at_callback = 0;
    req.on_prefill = [&](int, int) { samples_at_callback = e.borrow_pass_times().at(256).size(); };
    const size_t before = e.borrow_pass_times().at(256).size();
    {
      Session sa(&e), sb(&e);
      check(sa.init(&err) && sb.init(&err), "initialize first-pass timing sessions: " + err);
      auto generate = [&] {
        {
          Generation ga(&sa, req, {});
          while (!ga.done()) ga.advance(true);
        }
        sa.reset_after_error();  // each pass starts at position zero
      };
      generate();
      check(samples_at_callback == before + 1, "first-pass sample is recorded before the progress callback");
      g_fake_borrow.on_prefill = [&](int, bool, int) { Generation gb(&sb, req, {}); };
      generate();
      g_fake_borrow.on_prefill = nullptr;
      check(e.borrow_pass_times().at(256).size() == before + 1,
            "first-pass timing rejects a generation that starts and finishes within the pass");

      int post_submit_polls = 0;
      g_fake_borrow.on_prefill = [&](int, bool, int) {
        g_fake_borrow.on_ready = [&] { return ++post_submit_polls > 1; };
      };
      {
        Generation ga(&sa, req, {});
        ga.advance(false);
        ga.advance(false);
        check(post_submit_polls == 0 && e.borrow_pass_times().at(256).size() == before + 1,
              "nonblocking first-pass submission neither polls completion nor adds a timing sample");
        g_fake_borrow.on_ready = nullptr;
        while (!ga.done()) ga.advance(true);
      }
      g_fake_borrow.on_prefill = nullptr;
    }

    auto hosted_plan = e.full_session();
    hosted_plan.layout.device_positions = hosted_plan.size.device_positions = 128;
    Session hosted(&e);
    check(hosted.init(hosted_plan, &err), "initialize partially hosted K/V timing session: " + err);
    {
      Generation gh(&hosted, req, {});
      while (!gh.done()) gh.advance(true);
      check(!gh.failed() && hosted.plan().layout.device_positions == 128 &&
                e.borrow_pass_times().at(256).size() == before + 1,
            "first-pass timing skips a full-width pass that reaches host K/V");
    }
  }

  {
    g_fake_borrow.reset(1024);
    std::string err;
    Engine e;
    auto opts = make_opts("auto");
    opts.backend_options = "strata_profile=nocache";
    opts.kv_ram = int64_t(3 * g_fake_borrow.expert_bytes / 2);
    check(e.load(model_path, opts, &err), "load with host headroom for only one expert: " + err);
    check(e.borrow_pass_times().widths() == std::vector<int>({256, 512}) &&
              std::find(g_fake_borrow.residency_history.begin(), g_fake_borrow.residency_history.end(), 0) ==
                  g_fake_borrow.residency_history.end() && g_fake_borrow.current_experts == 2,
          "borrow probe tests cumulative host room before shrinking: 512 rows fit, 1024 would borrow two experts");
  }

  {
    namespace fs = std::filesystem;
    const auto dir = fs::path(model_path).parent_path() / ("borrow-probes-" + std::to_string(os::process_id()));
    const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
    set_profile_dir(dir.string().c_str());
    const std::vector<int> base{256}, wide{256, 512};
    // One mock allocation piece fits within an expert plane, so the seed still moves one expert.
    constexpr uint64_t granularity = 64;
    struct ProbeCase {
      int dense = 0;
      bool scratch_fails = false, limits_fail = false, legacy_option = false;
      int switch_at = 969, cap = 512, oom_above = 0, pcie_width = 16;
      std::optional<bool> seed_moved;
      uint64_t more_room = 0;
      std::vector<int> borrow_rows;
    };
    auto load_probe = [&](const ProbeCase& c, const std::vector<int>& widths, bool ran_wide) {
      g_fake_borrow.reset(c.cap);
      g_fake_borrow.granularity = granularity;
      g_fake_borrow.session_switch = c.switch_at;
      g_fake_borrow.oom_above_rows = c.oom_above;
      g_fake_borrow.free_vram += c.more_room;
      g_fake_borrow.pcie_width = c.pcie_width;
      g_fake_borrow.refuse_seq_rows = c.scratch_fails ? 512 + FLYX_MAX_ROWS : 0;
      g_fake_borrow.refuse_seq_limits = c.limits_fail;
      auto opts = make_opts("auto");
      opts.kv_method = "auto";
      if (c.legacy_option) opts.backend_options = "gpu_layers=" + std::to_string(c.dense);
      else opts.gpu_layers = c.dense;
      Engine e;
      std::string err;
      check(e.load(model_path, opts, &err), "load for borrow probe cache: " + err);
      const bool timed_wide = std::any_of(g_fake_borrow.prefill_calls.begin(), g_fake_borrow.prefill_calls.end(),
                                          [](const auto& call) { return call.is_borrow; });
      check(e.kv_layout().strata_from == c.switch_at, "the borrow probe's test session holds the expected AUTO switch");
      if (c.seed_moved)
        check((!g_fake_borrow.residency_history.empty()) == *c.seed_moved, "residency seed cache follows the link");
      if (c.oom_above && ran_wide)
        check(g_fake_borrow.moves.find("x-") != std::string::npos, "the widest temporary workspace was refused");
      if (!c.borrow_rows.empty()) {
        std::vector<int> timed;
        for (const auto& call : g_fake_borrow.prefill_calls)
          if (call.is_borrow) timed.push_back(call.rows);
        check(timed == c.borrow_rows, "a resumed borrow probe times only the missing width");
      }
      return e.borrow_pass_times().widths() == widths && timed_wide == ran_wide &&
             g_fake_borrow.opened_dense_layers == c.dense;
    };
    check(load_probe({.scratch_fails = true}, base, false) && load_probe({}, wide, true),
          "borrow probe cache retries a scratch sequence fallback on the next load");
    check(load_probe({}, wide, false), "borrow probe cache reuses a complete probe at the same placement");
    check(load_probe({.legacy_option = true}, wide, false), "borrow probe cache uses the opened backend options");
    check(load_probe({.switch_at = 1053}, wide, false), "borrow probe cache survives a changed session switch");
    check(load_probe({.seed_moved = false}, wide, false), "the same link uses the saved seed without moving pages");
    check(load_probe({.pcie_width = 8, .seed_moved = true}, wide, false), "a different link width probes the seed again");
    for (const auto& entry : fs::directory_iterator(dir)) {
      if (!entry.path().filename().string().starts_with("loan-passes-")) continue;
      std::ifstream in(entry.path());
      std::string key, first_pass;
      std::getline(in, key);
      std::getline(in, first_pass);
      in.close();
      check(key.starts_with("flyx loan passes 6|"), "borrow probe cache keeps persisted loan-passes key format");
      check(first_pass.starts_with("pass "), "borrow probe cache has a valid first pass to retain");
      std::ofstream(entry.path()) << key << '\n' << first_pass << '\n';
    }
    check(load_probe({}, wide, true), "borrow probe cache retries a record truncated after a valid pass");
    check(load_probe({.dense = 1, .limits_fail = true}, base, false), "borrow probe cache misses for another dense split");
    check(load_probe({.dense = 1}, wide, true), "borrow probe cache retries a failed sequence limits query");
    const ProbeCase narrow_prefix{.dense = 2, .cap = 1024, .oom_above = 512};
    check(load_probe(narrow_prefix, wide, true),
          "borrow probe measures 512 rows before the 1024-row workspace is refused");
    check(load_probe(narrow_prefix, wide, false),
          "borrow probe caches the measured prefix after wider workspace OOM");
    const ProbeCase recovered{.dense = 2, .cap = 1024, .more_room = 64ull << 20, .borrow_rows = {1024}};
    check(load_probe(recovered, {256, 512, 1024}, true),
          "a borrow prefix extends when the same placement has more device room");
    check(load_probe({.dense = 2, .cap = 1024, .more_room = 64ull << 20}, {256, 512, 1024}, false),
          "the extended ladder is cached");

    const auto another_model = dir / "second-model.gguf";
    fs::copy_file(model_path, another_model, fs::copy_options::overwrite_existing);
    size_t growth_before = 0, rates_before = 0;
    for (const auto& entry : fs::directory_iterator(dir)) {
      const auto name = entry.path().filename().string();
      growth_before += name.starts_with("residency-growth-");
      rates_before += name.starts_with("residency-seed-");
    }
    {
      g_fake_borrow.reset(256);
      g_fake_borrow.granularity = granularity;
      g_fake_borrow.extra_growth = granularity;
      Engine e;
      std::string err;
      check(e.load(another_model.string(), make_opts("auto"), &err), "load a second model on the same link: " + err);
      check(g_fake_borrow.residency_history == std::vector<int>({1, 2}),
            "a second model measures its own growth allowance on a warm link");
    }
    size_t growth_after = 0, rates_after = 0;
    bool measured_growth = false;
    for (const auto& entry : fs::directory_iterator(dir)) {
      const auto name = entry.path().filename().string();
      rates_after += name.starts_with("residency-seed-");
      if (!name.starts_with("residency-growth-")) continue;
      ++growth_after;
      std::ifstream in(entry.path());
      std::string key;
      uint64_t away = 0, home = 0;
      std::getline(in, key);
      measured_growth |= bool(in >> away >> home) && home >= away &&
                         home - away == g_fake_borrow.expert_bytes + granularity;
    }
    check(growth_after == growth_before + 1 && measured_growth && rates_after == rates_before,
          "the second model saves its measured allowance beside the existing link rates");
    {
      g_fake_borrow.reset(256);
      g_fake_borrow.granularity = granularity;
      Engine e;
      std::string err;
      check(e.load(another_model.string(), make_opts("auto"), &err) && g_fake_borrow.residency_history.empty(),
            "the second model can reuse its own saved growth allowance: " + err);
    }
    for (const auto& entry : fs::directory_iterator(dir)) {
      if (!entry.path().filename().string().starts_with("loan-passes-")) continue;
      std::ifstream in(entry.path());
      std::string line, record;
      while (std::getline(in, line)) {
        if (line.starts_with("ws 512 ")) line = "ws 512 18446744073709551615 1 1";
        record += line + "\n";
      }
      in.close();
      std::ofstream(entry.path()) << record;
    }
    check(load_probe({}, wide, true), "an impossible cached workspace forces a fresh borrow probe");
    set_profile_dir(saved_dir.c_str());
  }

  for (bool after_shrink : {false, true}) {
    g_fake_borrow.reset(512);
    g_fake_borrow.fail_after_temporary_lower = !after_shrink;
    g_fake_borrow.fail_after_probe_shrink = after_shrink;
    auto opts = make_opts("auto");
    opts.backend_options = "strata_profile=nocache";
    Engine e;
    std::string err;
    bool threw = false;
    try {
      e.load(model_path, opts, &err);
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    check(threw && g_fake_borrow.live_sessions == 0 && g_fake_borrow.borrow_plans_live == 0 &&
              g_fake_borrow.current_experts == 2 && !g_fake_borrow.keeping &&
              g_fake_borrow.moves.ends_with(after_shrink ? "s-g-" : "s-l-f-g-"),
          after_shrink ? "borrow probe returns the first shrink when its memory query throws"
                       : "borrow probe frees the temporary plan and scratch sequence and returns the borrow on allocation failure");
  }

  // Subtest H: what a borrow is priced from is measured on the load.  The seed steps past one device piece in every
  // expert plane (granularity over the smallest plane's bytes an expert, here more than the two resident: all of
  // them), each leg timed apart (the mock's shrink 2 ms and grow 8 ms an expert: asymmetric); the temporary
  // workspace's line goes through the temporary plans the load's pass probe lowers and frees past its own pass, after
  // their borrows (the mock's lowering 30 ms), not the load's whole plan build.  The strata profile cache is off for this
  // load: the earlier subtests' loads of this configuration kept their probe's (Engine::time_borrow_passes), lowered in
  // no time, which a load would read instead of timing.
  {
    g_fake_borrow.reset(2048);
    g_fake_borrow.granularity = 1ull << 30;
    g_fake_borrow.temporary_lower_ms = 30;
    std::string err;
    {
      const std::string saved_dir = os::getenv_str(env::kStrataProfileDir);
      set_profile_dir("off");
      Engine e;
      auto opts = make_opts("auto");
      opts.verbose = true;
      check(e.load(model_path, opts, &err), "borrow subtest H load: " + err);
      set_profile_dir(saved_dir.c_str());
      const std::vector<int> seed(g_fake_borrow.residency_history.begin(), g_fake_borrow.residency_history.end());
      check(seed.size() >= 2 && seed[0] == 0 && seed[1] == 2,
            "borrow subtest H: the seed stepped past a piece in every plane (2 -> 0 -> 2 experts)");
      const plan::LinkModel link = e.borrow_link();
      check(link.shrink.bytes_per_ms > 0 && link.grow.bytes_per_ms > 0 &&
                std::abs(link.shrink.bytes_per_ms / link.grow.bytes_per_ms - 4.0) < 0.01,
            "borrow subtest H: shrink and grow timed apart (the mock's 2 and 8 ms an expert)");
      const plan::WorkspaceCost ws = e.borrow_workspace_cost();
      // Read at the probe's first temporary plan (512 rows, past the load's 256): below its points the line is an
      // extrapolation, which one lowering slowed by a busy host tilts.
      const double at_512 = ws.alloc.at(double(g_fake_borrow.ws_for(512)));
      check(ws.measured && at_512 >= 25,
            "borrow subtest H: the workspace's lowering timed on the probe's temporary plans (~30 ms each, " +
                std::to_string(at_512) + " ms at 512 rows)");
      GenerateResult r{};
      check(same_tokens(run_gen(e, prompt_1024, 12, &r), want_1024) && g_fake_borrow.current_experts == 2,
            "borrow subtest H: a borrow priced from them gives the no-borrow tokens");
    }
    g_fake_borrow.reset(2048);
    Engine plain_seed;
    auto opts = make_opts("auto");
    opts.backend_options = "strata_profile=nocache";
    check(plain_seed.load(model_path, opts, &err), "borrow subtest H load (no granularity): " + err);
    check(!g_fake_borrow.residency_history.empty() && g_fake_borrow.residency_history[0] == 1,
          "borrow subtest H: without a granularity the seed steps one expert");
  }

  struct FakeApiRestorer {
    flyx_backend_api saved = g_fake_borrow_api;
    ~FakeApiRestorer() { g_fake_borrow_api = saved; }
  };

  for (const bool pass_probe : {false, true}) {
    for (const bool stuck_rollback : {false, true}) {
      FakeApiRestorer restore_api;
      g_fake_borrow.reset(pass_probe ? 512 : 256);
      g_fake_borrow_api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
        *out = {};
        out->choice = 1;
        out->path = 1;  // The mapped path does not report a resident count.
        return 0;
      };
      static int shrink_calls, rollback_calls, fault_on_shrink;
      static bool strand_weights;
      shrink_calls = rollback_calls = 0;
      fault_on_shrink = pass_probe ? 2 : 1;
      strand_weights = stuck_rollback;
      g_fake_borrow_api.set_expert_residency = [](flyx_bmodel* model, int32_t experts, flyx_residency_cost* out) -> int {
        if (experts == 1 && g_fake_borrow.current_experts == 2 && ++shrink_calls == fault_on_shrink && !strand_weights) {
          *out = {};
          return 0;
        }
        if (experts == 2 && shrink_calls == fault_on_shrink) {
          ++rollback_calls;
          if (strand_weights) {
            *out = {};
            return 0;
          }
        }
        return fake_borrow_set_expert_residency(model, experts, out);
      };
      Engine e;
      std::string err;
      auto opts = make_opts("auto");
      opts.backend_options = "strata_profile=nocache";
      if (!pass_probe) opts.prefill_chunk = 256;
      const std::string probe = pass_probe ? "prefill pass probe" : "residency seed";
      const bool loaded = e.load(model_path, opts, &err);
      check(shrink_calls == fault_on_shrink && rollback_calls > 0, probe + " exercised the injected residency fault");
      if (stuck_rollback) {
        check(!loaded && err.find("startup residency isolation") != std::string::npos &&
                  err.find(probe) != std::string::npos && g_fake_borrow.current_experts == 1 && e.borrow_isolated() &&
                  !e.bmodel() && !e.prefill_plan() && g_fake_borrow.plans.empty() && g_fake_borrow.live_sessions == 0,
              probe + " failed the load and closed the model after a successful rollback that left it torn (" + err + ")");
      } else {
        check(loaded && e.bmodel() && !e.borrow_isolated() && g_fake_borrow.current_experts == 2 &&
                  e.measured_weight_bytes(2) == (3ull << 30),
              probe + " kept the load's two experts and 3 GiB after a successful no-op (" + err + ")");
        if (pass_probe) {
          check(e.measured_weight_bytes(1) == (5ull << 29) && e.borrow_pass_times().widths() == std::vector<int>{256},
                probe + " kept the seed's 2.5 GiB measurement and skipped timing the unverified split");
        } else {
          const plan::LinkModel link = e.borrow_link();
          check(!e.measured_weight_bytes(1) && link.shrink.bytes_per_ms == 0 && link.grow.bytes_per_ms == 0,
                probe + " kept the one-expert weight and move rates unset");
        }
      }
    }
  }

  // Blocking 1a (borrow isolation): delegate moves from 2 experts to 0 and returns FLYX_ERR_DEVICE.
  // L4 records isolated, generation MUST fail cleanly before any prefill pass or emitted token, and discard the seq.
  {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(512);
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "blocking 1a load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    g_fake_borrow.prefill_calls.clear();
    static auto saved_residency = restore_api.saved.set_expert_residency;
    saved_residency = restore_api.saved.set_expert_residency;
    g_fake_borrow_api.set_expert_residency = [](flyx_bmodel*, int32_t experts, flyx_residency_cost* out) -> int {
      if (experts >= 0 && experts < g_fake_borrow.current_experts) {
        g_fake_borrow.current_experts = 0;
        if (out) *out = {};
        return FLYX_ERR_DEVICE;
      }
      return saved_residency(nullptr, experts, out);
    };
    Session s(&e);
    check(s.init(&err), "blocking 1a session init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt_1024;
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    std::vector<int32_t> out;
    GenerateResult gr{};
    const int rc = generate(
        s, rq,
        [&](std::string_view, const int32_t* t, int k) {
          out.insert(out.end(), t, t + k);
          return true;
        },
        &gr, &err);
    check(rc != 0 && e.borrow_isolated(), "blocking 1a: torn borrow isolates engine and fails generate (" + err + ")");
    check(g_fake_borrow.prefill_calls.empty() && out.empty(),
          "blocking 1a: zero prefill passes and zero emitted tokens after borrow isolation");
    check(s.seq() == nullptr && s.state_pos() == 0 && s.tokens().empty(),
          "blocking 1a: affected sequence discarded/reset before further work");
    Session sb(&e);
    check(sb.init(&err), "blocking 1a follow-up session init: " + err);
    std::vector<int32_t> out2;
    GenerateResult gr2{};
    const int rc2 = generate(
        sb, rq,
        [&](std::string_view, const int32_t* t, int k) {
          out2.insert(out2.end(), t, t + k);
          return true;
        },
        &gr2, &err);
    check(rc2 != 0 && g_fake_borrow.prefill_calls.empty() && out2.empty() && sb.seq() == nullptr,
          "blocking 1a: subsequent request on isolated engine is rejected cleanly");
  }

  // Blocking 1b (torn return isolation): delegate succeeds on borrow shrink, runs wide pass, then moves 1 -> 0 and
  // returns FLYX_ERR_DEVICE on return. Isolation must not be reduced to a deferred retry boolean; generation must fail
  // before emitting decoded tokens, discard sequence, and block subsequent requests.
  {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(512);
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "blocking 1b load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    g_fake_borrow.prefill_calls.clear();
    static auto saved_residency_1b = restore_api.saved.set_expert_residency;
    saved_residency_1b = restore_api.saved.set_expert_residency;
    g_fake_borrow_api.set_expert_residency = [](flyx_bmodel*, int32_t experts, flyx_residency_cost* out) -> int {
      if (experts == 2 && !g_fake_borrow.prefill_calls.empty()) {
        g_fake_borrow.current_experts = 0;
        if (out) *out = {};
        return FLYX_ERR_DEVICE;
      }
      return saved_residency_1b(nullptr, experts, out);
    };
    Session s(&e);
    check(s.init(&err), "blocking 1b session init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt_1024;
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    std::vector<int32_t> out;
    GenerateResult gr{};
    const int rc = generate(
        s, rq,
        [&](std::string_view, const int32_t* t, int k) {
          out.insert(out.end(), t, t + k);
          return true;
        },
        &gr, &err);
    check(rc != 0 && e.borrow_isolated() && !e.borrow_return_due(),
          "blocking 1b: torn return isolates engine without leaving a deferred retry boolean (" + err + ")");
    check(!g_fake_borrow.prefill_calls.empty() && out.empty() && s.seq() == nullptr,
          "blocking 1b: isolated torn return emits 0 tokens and discards sequence");
    const size_t calls_after_fail = g_fake_borrow.prefill_calls.size();
    Session sb(&e);
    check(sb.init(&err), "blocking 1b follow-up session init: " + err);
    std::vector<int32_t> out2;
    GenerateResult gr2{};
    const int rc2 = generate(
        sb, rq,
        [&](std::string_view, const int32_t* t, int k) {
          out2.insert(out2.end(), t, t + k);
          return true;
        },
        &gr2, &err);
    check(rc2 != 0 && g_fake_borrow.prefill_calls.size() == calls_after_fail && out2.empty() && sb.seq() == nullptr,
          "blocking 1b: isolated state blocks subsequent work");
  }

  // Blocking 2a (valid mapped/hybrid plan_facts residency probe): CUDA's
  // OffloadRuntime::decode_counts leaves plan_facts.resident == 0 on mapped
  // (path == 1) and hybrid (path == 2) paths even with 2 experts resident.
  // Valid moves MUST succeed and run 1 wide borrowed pass (NOT 4 base passes).
  for (const int pf_mode : {1, 2, 10}) {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(2048);
    static int active_pf_mode_2a = 1;
    active_pf_mode_2a = pf_mode;
    g_fake_borrow_api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
      if (!out) return -1;
      *out = {};
      out->choice = 1;
      out->path = (active_pf_mode_2a == 2) ? 2 : 1;
      // Real CUDA mapped/hybrid shape leaves resident == 0; mode 10 reports exact count.
      out->resident = (active_pf_mode_2a == 10) ? double(g_fake_borrow.current_experts) : 0.0;
      return 0;
    };
    Engine e;
    std::string err;
    auto opts = make_opts("auto");
    opts.backend_options = "strata_profile=nocache";
    check(e.load(model_path, opts, &err), "blocking 2a load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    g_fake_borrow.prefill_calls.clear();
    GenerateResult r{};
    const auto got = run_gen(e, prompt_1024, 12, &r);
    check(same_tokens(got, want_1024),
          "blocking 2a (mode=" + std::to_string(pf_mode) + "): Gate 4 bit-identical tokens");
    check(g_fake_borrow.prefill_calls.size() == 1 && g_fake_borrow.prefill_calls[0].rows == 1024 &&
              g_fake_borrow.prefill_calls[0].is_borrow && g_fake_borrow.prefill_calls[0].experts < 2,
          "blocking 2a (mode=" + std::to_string(pf_mode) +
              "): valid mapped residency ran 1 wide borrowed pass (not 4 base passes; calls=" +
              std::to_string(g_fake_borrow.prefill_calls.size()) + ")");
    check(g_fake_borrow.current_experts == 2 && !e.borrow_isolated(),
          "blocking 2a (mode=" + std::to_string(pf_mode) + "): settled cleanly back to 2 resident experts");
  }

  // Blocking 2b (512-row 1->0 wrong-split probe): ask for 1 resident expert, delegate lands at 0 and returns 0.
  // Engine must verify independent placement via memory() / plan_facts() and never run wide prefill at 0 while recording 1,
  // including when plan_facts reports the real CUDA mapped-path shape (choice=1, path=1, resident=0).
  for (const int pf_mode : {0, 1, 3}) {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(512);
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "blocking 2b load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    g_fake_borrow.prefill_calls.clear();
    static auto saved_residency_2 = restore_api.saved.set_expert_residency;
    saved_residency_2 = restore_api.saved.set_expert_residency;
    g_fake_borrow_api.set_expert_residency = [](flyx_bmodel*, int32_t experts, flyx_residency_cost* out) -> int {
      if (experts == 1) {
        g_fake_borrow.current_experts = 0;
        if (out) {
          out->bytes = g_fake_borrow.expert_bytes;
          out->pages = g_fake_borrow.expert_bytes >> 21;
          out->ms = 2.0;
        }
        return 0;
      }
      return saved_residency_2(nullptr, experts, out);
    };
    if (pf_mode != 0) {
      static int active_pf_mode_2b = 1;
      active_pf_mode_2b = pf_mode;
      g_fake_borrow_api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
        if (!out) return -1;
        *out = {};
        out->choice = 1;
        out->path = active_pf_mode_2b;
        out->resident = (active_pf_mode_2b == 3) ? double(g_fake_borrow.current_experts) : 0.0;
        return 0;
      };
    }
    Session s(&e);
    check(s.init(&err), "blocking 2b session init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt_1024;
    rq.max_new_tokens = 12;
    rq.ignore_eos = true;
    std::vector<int32_t> out;
    GenerateResult gr{};
    const int rc = generate(
        s, rq,
        [&](std::string_view, const int32_t* t, int k) {
          out.insert(out.end(), t, t + k);
          return true;
        },
        &gr, &err);
    check(rc == 0 && same_tokens(out, want_1024),
          "blocking 2b (mode=" + std::to_string(pf_mode) + "): rolled back to verified base and produced identical tokens");
    bool ran_wide_at_zero = false;
    for (const auto& c : g_fake_borrow.prefill_calls) {
      if (c.is_borrow || c.experts == 0) ran_wide_at_zero = true;
    }
    check(!ran_wide_at_zero && g_fake_borrow.current_experts == 2 && !e.borrow_isolated(),
          "blocking 2b (mode=" + std::to_string(pf_mode) +
              "): refused contradicted 1->0 split (never ran wide prefill at 0 experts)");
  }

  // Blocking 2c (mapped shrink one allocation piece short): mapped backend starts at 2 experts (3 GiB),
  // quoted drop for 2->1 is 1 allocation piece (512 MiB == granularity), and there is NO prior measured
  // weight for 1 expert. When set_expert_residency(1) returns 0 with 0 moved pages (or indistinguishable
  // weight delta) while staying at 3 GiB, the engine must reject the placement check, keep residency at 2,
  // leave measured_weight_bytes(1) unrecorded (never publishing 3 GiB at 1 expert), and allow a subsequent
  // healthy 2->1 mapped shrink (2.5 GiB) to run wide passes cleanly.
  for (const int fault_mode : {0, 1, 2}) {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(512);
    g_fake_borrow.free_vram += 480ull << 20;             // lets load probe time 512 rows at 2 experts without measuring 1
    g_fake_borrow.granularity = g_fake_borrow.expert_bytes;  // 512 MiB: 1 allocation piece == quoted drop
    static auto saved_lower_2c = restore_api.saved.lower;
    saved_lower_2c = restore_api.saved.lower;
    g_fake_borrow_api.lower = [](flyx_bmodel* m, const flyx_program* prog, flyx_plan** out) -> int {
      if (prog && prog->phase == FLYX_PHASE_PREFILL && !prog->temporary && prog->max_rows > 256) {
        return FLYX_ERR_OOM;  // keep permanent base prefill at 256 while temporary borrow passes reach 512
      }
      return saved_lower_2c(m, prog, out);
    };
    g_fake_borrow_api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
      if (!out) return -1;
      *out = {};
      out->choice = 1;
      out->path = 1;        // CUDA mapped path
      out->resident = 0.0;  // CUDA OffloadRuntime::decode_counts leaves resident == 0 on mapped path
      return 0;
    };
    Engine e;
    std::string err;
    auto opts = make_opts("auto");
    opts.backend_options = "strata_profile=nocache";
    check(e.load(model_path, opts, &err), "blocking 2c load (mode=" + std::to_string(fault_mode) + "): " + err);
    g_fake_borrow_api.lower = saved_lower_2c;
    check(e.prefill_chunk() == 256 && !e.measured_weight_bytes(1).has_value(),
          "blocking 2c (mode=" + std::to_string(fault_mode) +
              "): starts at 256-row base with no prior measured weight for 1 expert");
    const uint64_t avail_2c = e.ledger().available();
    const uint64_t keep_2c = 200ull << 20;
    Lease pressure_2c = avail_2c > keep_2c
                            ? e.ledger().reserve("test", "blocking 2c pressure", avail_2c - keep_2c, &err)
                            : Lease{};
    fund_loan_device();
    price_lifecycle_borrow(e);
    Session s1(&e), s2(&e);
    check(s1.init(&err) && s2.init(&err), "blocking 2c session init: " + err);

    static int active_fault_2c = 0;
    static uint64_t partial_drop_2c = 0;
    static auto saved_residency_2c = restore_api.saved.set_expert_residency;
    static auto saved_memory_2c = restore_api.saved.memory;
    active_fault_2c = fault_mode;
    partial_drop_2c = 0;
    saved_residency_2c = restore_api.saved.set_expert_residency;
    saved_memory_2c = restore_api.saved.memory;
    g_fake_borrow_api.set_expert_residency = [](flyx_bmodel*, int32_t experts, flyx_residency_cost* out) -> int {
      if (experts == 1) {
        if (out) *out = {};
        if (active_fault_2c == 0) {
          // Exact reviewer probe: returns 0 with 0 pages moved while still holding 2 experts (3 GiB).
          return 0;
        }
        if (active_fault_2c == 1) {
          // Lying pages count while memory() still reports 3 GiB (2 experts).
          if (out) {
            out->bytes = g_fake_borrow.expert_bytes;
            out->pages = uint32_t(g_fake_borrow.expert_bytes >> 21);
            out->ms = 2.0;
          }
          return 0;
        }
        // Indistinguishable 2 MiB partial drop (closer to 3 GiB prior than 2.5 GiB target).
        partial_drop_2c = 2ull << 20;
        if (out) {
          out->bytes = partial_drop_2c;
          out->pages = 1;
          out->ms = 2.0;
        }
        return 0;
      }
      if (experts == 2) partial_drop_2c = 0;
      return saved_residency_2c(nullptr, experts, out);
    };
    g_fake_borrow_api.memory = [](flyx_bmodel* bm, flyx_memory_info* out) -> int {
      const int rc = saved_memory_2c(bm, out);
      if (rc == 0 && out && partial_drop_2c > 0 && out->weights > partial_drop_2c) {
        out->weights -= partial_drop_2c;
      }
      return rc;
    };

    g_fake_borrow.prefill_calls.clear();
    GenerateRequest rq;
    rq.prompt = prompt_1024;
    rq.max_new_tokens = 12;
    rq.ignore_eos = true;
    std::vector<int32_t> out;
    GenerateResult gr{};
    const int rc = generate(
        s1, rq,
        [&](std::string_view, const int32_t* t, int k) {
          out.insert(out.end(), t, t + k);
          return true;
        },
        &gr, &err);
    check(rc == 0 && same_tokens(out, want_1024),
          "blocking 2c (mode=" + std::to_string(fault_mode) + "): rejected false split and produced identical tokens");
    bool ran_borrow = false;
    for (const auto& c : g_fake_borrow.prefill_calls) ran_borrow |= c.is_borrow;
    check(!ran_borrow && g_fake_borrow.prefill_calls.size() == 4 && g_fake_borrow.current_experts == 2 &&
              e.plan_facts(s1.plan()).experts == 2 && !e.borrow_isolated(),
          "blocking 2c (mode=" + std::to_string(fault_mode) +
              "): kept request on base passes without publishing residency as 1 expert");
    check(!e.measured_weight_bytes(1).has_value(),
          "blocking 2c (mode=" + std::to_string(fault_mode) +
              "): did NOT publish false 3 GiB weight measurement for 1 expert");

    // Restore healthy mapped residency on the same engine: uncorrupted table must allow a true 2->1 (2.5 GiB) borrow.
    partial_drop_2c = 0;
    g_fake_borrow_api.set_expert_residency = saved_residency_2c;
    g_fake_borrow_api.memory = saved_memory_2c;
    g_fake_borrow.prefill_calls.clear();
    out.clear();
    GenerateResult gr2{};
    const int rc2 = generate(
        s2, rq,
        [&](std::string_view, const int32_t* t, int k) {
          out.insert(out.end(), t, t + k);
          return true;
        },
        &gr2, &err);
    const uint64_t true_one_expert_bytes = g_fake_borrow.base_weights + g_fake_borrow.expert_bytes;
    check(rc2 == 0 && same_tokens(out, want_1024) && g_fake_borrow.prefill_calls.size() == 2 &&
              g_fake_borrow.prefill_calls[0].rows == 512 && g_fake_borrow.prefill_calls[0].is_borrow &&
              g_fake_borrow.prefill_calls[0].experts == 1 && g_fake_borrow.current_experts == 2 && !e.borrow_isolated() &&
              e.measured_weight_bytes(1) == true_one_expert_bytes,
          "blocking 2c (mode=" + std::to_string(fault_mode) +
              "): follow-up healthy mapped 2->1 borrow succeeded and recorded true 2.5 GiB measurement");
  }

  // Blocking 2d (symmetric mapped grow 1->2 with 0 moved pages staying at 2.5 GiB):
  // Neither borrow return (end_prefill_borrow) nor plan_move may certify 2 experts or overwrite 2-expert weight with 2.5 GiB.
  {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(512);
    g_fake_borrow.granularity = g_fake_borrow.expert_bytes;
    g_fake_borrow_api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
      if (!out) return -1;
      *out = {};
      out->choice = 1;
      out->path = 1;
      out->resident = 0.0;
      return 0;
    };
    Engine e;
    std::string err;
    auto opts = make_opts("auto");
    opts.backend_options = "strata_profile=nocache";
    check(e.load(model_path, opts, &err), "blocking 2d return load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    const uint64_t true_two_expert_bytes = g_fake_borrow.base_weights + 2 * g_fake_borrow.expert_bytes;
    static auto saved_residency_2d = restore_api.saved.set_expert_residency;
    saved_residency_2d = restore_api.saved.set_expert_residency;
    g_fake_borrow_api.set_expert_residency = [](flyx_bmodel*, int32_t experts, flyx_residency_cost* out) -> int {
      if (experts == 2 && g_fake_borrow.current_experts == 1) {
        if (out) *out = {};
        return 0;  // claims success with 0 pages moved while still holding 1 expert (2.5 GiB)
      }
      return saved_residency_2d(nullptr, experts, out);
    };
    Session s(&e);
    check(s.init(&err), "blocking 2d return session init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt_1024;
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    GenerateResult gr{};
    (void)generate(s, rq, [&](std::string_view, const int32_t*, int) { return true; }, &gr, &err);
    check(e.borrow_isolated() && g_fake_borrow.current_experts == 1 && e.plan_facts(s.plan()).experts != 2 &&
              e.measured_weight_bytes(2) == true_two_expert_bytes,
          "blocking 2d return: zero-page grow 1->2 staying at 2.5 GiB isolated instead of certifying 2 experts");
  }
  {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(512);
    g_fake_borrow.granularity = g_fake_borrow.expert_bytes;
    g_fake_borrow_api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
      if (!out) return -1;
      *out = {};
      out->choice = 1;
      out->path = 1;
      out->resident = 0.0;
      return 0;
    };
    Engine e;
    std::string err;
    auto opts = make_opts("auto");
    opts.backend_options = "strata_profile=nocache";
    check(e.load(model_path, opts, &err), "blocking 2d plan_move load: " + err);
    const uint64_t true_two_expert_bytes = g_fake_borrow.base_weights + 2 * g_fake_borrow.expert_bytes;
    Session s(&e);
    check(s.init(&err), "blocking 2d plan_move session init: " + err);
    Engine::PlanEstimate move{};
    move.ok = true;
    move.experts = 1;
    move.rows = e.prefill_chunk();
    move.device_positions = s.plan().layout.device_positions;
    move.copies_host = s.plan().layout.copy_host;
    move.in_place = true;
    move.request_ms = 1e300;
    Engine::PlanChange down_change{};
    check(e.plan_move(s, move, {}, "test: shrink 2->1", &down_change) && e.plan_facts(s.plan()).experts == 1 &&
              g_fake_borrow.current_experts == 1,
          "blocking 2d plan_move: valid shrink 2->1 succeeded");
    static auto saved_residency_2d_pm = restore_api.saved.set_expert_residency;
    saved_residency_2d_pm = restore_api.saved.set_expert_residency;
    g_fake_borrow_api.set_expert_residency = [](flyx_bmodel*, int32_t experts, flyx_residency_cost* out) -> int {
      if (experts == 2 && g_fake_borrow.current_experts == 1) {
        if (out) *out = {};
        return 0;  // claims success with 0 pages moved while staying at 1 expert (2.5 GiB)
      }
      return saved_residency_2d_pm(nullptr, experts, out);
    };
    move.experts = 2;
    Engine::PlanChange up_change{};
    (void)e.plan_move(s, move, {}, "test: zero-page grow 1->2", &up_change);
    check(up_change.epoch == 0 && e.plan_facts(s.plan()).experts == 1 && g_fake_borrow.current_experts == 1 &&
              e.measured_weight_bytes(2) == true_two_expert_bytes,
          "blocking 2d plan_move: zero-page grow 1->2 rejected without certifying 2 experts or corrupting 2-expert weight");
  }

  struct ResidencyFault {
    const char* name;
    int prior;
    int target;
    int landing;
    bool zero_pages = false;
    bool stuck_rollback = false;
  };
  for (const auto& fault : {ResidencyFault{"shrink overshoot", 2, 1, 0},
                           ResidencyFault{"grow overshoot", 1, 2, 3},
                           ResidencyFault{"zero-page shrink, stuck rollback", 2, 1, 1, true, true},
                           ResidencyFault{"zero-page shrink, healthy rollback", 2, 1, 1, true},
                           ResidencyFault{"verified grow, refused weights lease", 2, 3, 3}}) {
    const std::string tag = std::string("mapped plan_move ") + fault.name;
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(512);
    g_fake_borrow.granularity = g_fake_borrow.expert_bytes;
    g_fake_borrow_api.plan_facts = [](flyx_bmodel*, flyx_plan_facts* out) -> int {
      *out = {};
      out->choice = 1;
      out->path = 1;
      return 0;
    };
    auto opts = make_opts("auto");
    opts.backend_options = "strata_profile=nocache";
    Engine e;
    std::string err;
    if (!e.load(model_path, opts, &err)) return check(false, tag + " load: " + err);
    Session s(&e);
    if (!s.init(&err)) return check(false, tag + " session: " + err);
    Engine::PlanEstimate move{};
    move.ok = move.in_place = true;
    move.rows = e.prefill_chunk();
    move.device_positions = s.plan().layout.device_positions;
    move.copies_host = s.plan().layout.copy_host;
    move.request_ms = 1e300;
    Engine::PlanChange change;
    if (fault.prior == 1) {
      move.experts = 1;
      if (!e.plan_move(s, move, {}, tag + " setup", &change)) return check(false, tag + " setup: " + change.why);
    }
    const auto weights_for = [](int experts) { return (4ull + experts) * (512ull << 20); };
    flyx_memory_info before{};
    check(e.api()->memory(e.bmodel(), &before) == 0 && before.weights == weights_for(fault.prior) &&
              e.plan_facts(s.plan()).experts == fault.prior,
          tag + " starts at the expected split");
    const auto target_sample = e.measured_weight_bytes(fault.target);
    const auto prior_sample = e.measured_weight_bytes(fault.prior);
    const auto changes = e.plan_changes().size();
    const bool exact_grow = fault.landing == fault.target && fault.target > fault.prior;
    if (exact_grow) check(!target_sample, tag + " has no existing measurement at three experts");
    static ResidencyFault active{};
    static auto delegate = restore_api.saved.set_expert_residency;
    static int forwards, rollbacks;
    active = fault;
    delegate = restore_api.saved.set_expert_residency;
    forwards = rollbacks = 0;
    g_fake_borrow_api.set_expert_residency = [](flyx_bmodel* model, int32_t experts, flyx_residency_cost* out) -> int {
      if (experts == active.target) {
        ++forwards;
        const int rc = delegate(model, active.landing, out);
        if (active.zero_pages) out->pages = 0;
        return rc;
      }
      if (experts == active.prior) {
        ++rollbacks;
        if (active.stuck_rollback) {
          *out = {};
          return 0;
        }
      }
      return delegate(model, experts, out);
    };
    move.experts = fault.target;
    const bool usable = e.plan_move(s, move, {}, tag, &change);
    flyx_memory_info after{};
    check(e.api()->memory(e.bmodel(), &after) == 0 && change.epoch == 0 && e.plan_changes().size() == changes &&
              forwards == 1 && rollbacks == 1 && e.measured_weight_bytes(fault.target) == target_sample &&
              e.measured_weight_bytes(fault.prior) == prior_sample,
          tag + " rejects the forward move without publishing a split or storing a weight: " + change.why);
    const bool mismatch = change.why.find("residency placement not independently distinguished") != std::string::npos;
    check(mismatch == !exact_grow, tag + " distinguishes a placement mismatch from a rejected lease");
    if (fault.stuck_rollback) {
      check(!usable && e.borrow_isolated() && change.why.find("isolated") != std::string::npos && !s.seq() &&
                e.plan_facts(s.plan()).experts < 0 && after.weights == weights_for(1),
            tag + " isolates at the stuck 2.5 GiB split and discards its sequence");
    } else {
      check(usable && !e.borrow_isolated() && s.seq() && after.weights == before.weights &&
                e.plan_facts(s.plan()).experts == fault.prior,
            tag + " independently restores the prior split and keeps the sequence");
    }
    if (fault.prior == 1 || exact_grow)
      check(change.why.find("the weights' lease found no room") != std::string::npos, tag + " also hits the lease cap");

    g_fake_borrow_api.set_expert_residency = delegate;
    GenerateRequest rq;
    rq.prompt = prompt_64;
    rq.max_new_tokens = 2;
    rq.ignore_eos = true;
    GenerateResult gr{};
    const size_t passed = g_fake_borrow.prefill_calls.size();
    int tokens = 0;
    const int rc = generate(s, rq, [&](std::string_view, const int32_t*, int n) { tokens += n; return true; }, &gr, &err);
    if (fault.stuck_rollback) {
      check(rc != 0 && err.find("isolated") != std::string::npos && !s.seq() && tokens == 0 &&
                g_fake_borrow.prefill_calls.size() == passed,
            tag + " blocks subsequent generation before prefill or token output");
    } else {
      check(rc == 0 && s.seq() && tokens == rq.max_new_tokens, tag + " serves after verified rollback: " + err);
    }
  }

  // Blocking 3b: deferred settle must use borrower's exact recorded source layout, never incoming session or budget layout.
  {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(512);
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "blocking 3b load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    plan::SessionPlan plan_borrower = e.full_session();
    plan_borrower.layout.copy_host = 1;
    plan_borrower.sizing_epoch = 0;
    plan::SessionPlan plan_other = e.full_session();
    plan_other.layout.copy_host = 2;
    plan_other.sizing_epoch = 0;
    Session sa(&e), sb(&e);
    check(sa.init(plan_borrower, &err) && sb.init(plan_other, &err), "blocking 3b Session::init: " + err);
    std::vector<int32_t> got_a;
    GenerateRequest rq;
    rq.prompt = prompt_1024;
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    g_fake_borrow.prefill_calls.clear();
    {
      Generation ga(
          &sa, rq,
          [&](std::string_view, const int32_t* t, int k) {
            got_a.insert(got_a.end(), t, t + k);
            return true;
          });
      while (!ga.done() && g_fake_borrow.prefill_calls.empty()) ga.advance(true);
      check(e.owns_prefill_borrow(sa) && !g_fake_borrow.prefill_calls.empty() && g_fake_borrow.prefill_calls[0].is_borrow,
            "blocking 3b: borrower acquired borrow under distinct layout (copy_host=1, done=" +
                std::to_string(ga.done()) + ", err=" + ga.error() +
                ", calls=" + std::to_string(g_fake_borrow.prefill_calls.size()) + ")");
      check(e.api()->request_boundary(sb.seq(), 1) == 0, "blocking 3b: sb opens concurrent request to force deferred return");
      while (!ga.done()) ga.advance(true);
    }
    check(e.borrow_return_due() && g_fake_borrow.current_experts < 2,
          "blocking 3b: return was deferred while sb stayed open");
    static std::vector<int> settle_copy_host;
    settle_copy_host.clear();
    static auto saved_seq_size_3b = restore_api.saved.seq_size;
    saved_seq_size_3b = restore_api.saved.seq_size;
    g_fake_borrow_api.seq_size = [](flyx_bmodel* bm, const flyx_seq_layout* l, flyx_seq_size* out) -> int {
      if (l) settle_copy_host.push_back(l->copy_host);
      return saved_seq_size_3b(bm, l, out);
    };
    check(e.api()->request_boundary(sb.seq(), 0) == 0, "blocking 3b: sb closes request");
    check(e.settle_borrow_return() && !e.borrow_return_due() && g_fake_borrow.current_experts == 2,
          "blocking 3b: deferred settle succeeded");
    check(settle_copy_host.size() >= 3,
          "blocking 3b / Blocking 4: deferred settle re-sizes borrower layout under barrier (" +
              std::to_string(settle_copy_host.size()) + " seq_size reads)");
    bool all_borrower_layout = true;
    for (int ch : settle_copy_host)
      if (ch != 1) all_borrower_layout = false;
    check(all_borrower_layout,
          "blocking 3b: deferred settle used borrower's exact recorded source layout (copy_host=1, not 2 or 0)");
  }

  // Blocking 4: move-time fresh backend sizing under the barrier on Track D default path
  // must re-read seq_size inside apply_candidate/settle_return and reject (!= 0 / FLYX_ERR_DEVICE)
  // BEFORE calling set_expert_residency, keeping borrow_return_due() == true until sizing recovers.
  {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(512);
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "blocking 4 load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    plan::SessionPlan plan_borrower = e.full_session();
    plan_borrower.layout.copy_host = 1;
    plan_borrower.sizing_epoch = 0;
    plan::SessionPlan plan_other = e.full_session();
    plan_other.layout.copy_host = 2;
    plan_other.sizing_epoch = 0;
    Session sa(&e), sb(&e);
    check(sa.init(plan_borrower, &err) && sb.init(plan_other, &err), "blocking 4 Session::init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt_1024;
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    g_fake_borrow.prefill_calls.clear();
    {
      Generation ga(&sa, rq, [](std::string_view, const int32_t*, int) { return true; });
      while (!ga.done() && g_fake_borrow.prefill_calls.empty()) ga.advance(true);
      check(e.owns_prefill_borrow(sa), "blocking 4: sa acquired borrow");
      check(e.api()->request_boundary(sb.seq(), 1) == 0, "blocking 4: sb opens to defer return");
      while (!ga.done()) ga.advance(true);
    }
    check(e.borrow_return_due() && g_fake_borrow.current_experts < 2, "blocking 4: return deferred");
    check(e.api()->request_boundary(sb.seq(), 0) == 0, "blocking 4: sb closes request");

    static int seq_size_calls_b4 = 0;
    seq_size_calls_b4 = 0;
    static int residency_calls_b4 = 0;
    residency_calls_b4 = 0;
    static auto saved_seq_size_b4 = restore_api.saved.seq_size;
    saved_seq_size_b4 = restore_api.saved.seq_size;
    static auto saved_res_b4 = restore_api.saved.set_expert_residency;
    saved_res_b4 = restore_api.saved.set_expert_residency;
    g_fake_borrow_api.seq_size = [](flyx_bmodel* bm, const flyx_seq_layout* l, flyx_seq_size* out) -> int {
      ++seq_size_calls_b4;
      // Fail move-time fresh sizing under the barrier (calls >= 3 after the 2 initial quote reads).
      if (seq_size_calls_b4 >= 3) return FLYX_ERR_DEVICE;
      return saved_seq_size_b4(bm, l, out);
    };
    g_fake_borrow_api.set_expert_residency = [](flyx_bmodel* bm, int32_t experts, flyx_residency_cost* c) -> int {
      ++residency_calls_b4;
      return saved_res_b4(bm, experts, c);
    };
    check(e.settle_borrow_return() && !e.borrow_isolated(nullptr) && e.borrow_return_due() &&
              g_fake_borrow.current_experts < 2,
          "blocking 4: settle_borrow_return refuses FLYX_ERR_DEVICE during move-time re-sizing without isolating "
          "and keeps fence");
    check(seq_size_calls_b4 >= 3 && residency_calls_b4 == 0,
          "blocking 4: move-time sizing ran after the 2 quote reads and refused BEFORE calling set_expert_residency");

    // Once seq_size recovers, settle_borrow_return succeeds cleanly.
    g_fake_borrow_api.seq_size = saved_seq_size_b4;
    check(e.settle_borrow_return() && !e.borrow_return_due() && g_fake_borrow.current_experts == 2 &&
              residency_calls_b4 == 1,
          "blocking 4: settle_borrow_return settles cleanly after seq_size recovery");
  }

  // Round 2 Backlog 3: Track D borrow & deferred settle quotes preserve nonuniform per-cache KV arrays
  // (n_device_positions > 0, n_copy_host > 0) instead of collapsing them to a scalar broadcast.
  {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(512);
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "r2 backlog 3 load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    std::vector<int32_t> dev_pos_arr = {1024, 512};
    std::vector<int32_t> copy_host_arr = {1, 0};
    plan::SessionPlan plan_borrower = e.full_session();
    plan_borrower.layout.device_positions = 1024;
    plan_borrower.layout.copy_host = 1;
    plan_borrower.layout.device_positions_per_cache = dev_pos_arr.data();
    plan_borrower.layout.n_device_positions = int32_t(dev_pos_arr.size());
    plan_borrower.layout.copy_host_per_cache = copy_host_arr.data();
    plan_borrower.layout.n_copy_host = int32_t(copy_host_arr.size());
    plan_borrower.sizing_epoch = 0;

    plan::SessionPlan plan_other = e.full_session();
    plan_other.layout.copy_host = 2;
    plan_other.sizing_epoch = 0;

    Session sa(&e), sb(&e);
    check(sa.init(plan_borrower, &err) && sb.init(plan_other, &err), "r2 backlog 3 Session::init: " + err);

    static std::vector<std::vector<int32_t>> seen_dev_pos;
    static std::vector<std::vector<int32_t>> seen_copy_host;
    seen_dev_pos.clear();
    seen_copy_host.clear();
    static auto saved_seq_size_r2 = restore_api.saved.seq_size;
    saved_seq_size_r2 = restore_api.saved.seq_size;
    g_fake_borrow_api.seq_size = [](flyx_bmodel* bm, const flyx_seq_layout* l, flyx_seq_size* out) -> int {
      if (l) {
        std::vector<int32_t> dp;
        if (l->n_device_positions > 0 && l->device_positions_per_cache) {
          dp.assign(l->device_positions_per_cache, l->device_positions_per_cache + l->n_device_positions);
        }
        std::vector<int32_t> ch;
        if (l->n_copy_host > 0 && l->copy_host_per_cache) {
          ch.assign(l->copy_host_per_cache, l->copy_host_per_cache + l->n_copy_host);
        }
        seen_dev_pos.push_back(std::move(dp));
        seen_copy_host.push_back(std::move(ch));
      }
      return saved_seq_size_r2(bm, l, out);
    };

    GenerateRequest rq;
    rq.prompt = prompt_1024;
    rq.max_new_tokens = 4;
    rq.ignore_eos = true;
    g_fake_borrow.prefill_calls.clear();
    {
      Generation ga(&sa, rq, [](std::string_view, const int32_t*, int) { return true; });
      while (!ga.done() && g_fake_borrow.prefill_calls.empty()) ga.advance(true);
      check(e.owns_prefill_borrow(sa), "r2 backlog 3: sa acquired Track D borrow with nonuniform per-cache KV");
      check(e.api()->request_boundary(sb.seq(), 1) == 0, "r2 backlog 3: sb opens to defer return");
      while (!ga.done()) ga.advance(true);
    }
    size_t borrow_preserved = 0;
    for (size_t i = 0; i < seen_dev_pos.size(); ++i) {
      if (seen_dev_pos[i] == dev_pos_arr && seen_copy_host[i] == copy_host_arr) ++borrow_preserved;
    }
    check(borrow_preserved >= 4,
          "r2 backlog 3: Track D borrow sizing preserved nonuniform per-cache KV {1024,512} & {1,0} across quote and "
          "move-time revalidation (" +
              std::to_string(borrow_preserved) + " preserved reads)");
    check(e.borrow_return_due() && g_fake_borrow.current_experts < 2, "r2 backlog 3: borrow return deferred");
    check(e.api()->request_boundary(sb.seq(), 0) == 0, "r2 backlog 3: sb closes request");

    seen_dev_pos.clear();
    seen_copy_host.clear();
    check(e.settle_borrow_return() && !e.borrow_return_due() && g_fake_borrow.current_experts == 2,
          "r2 backlog 3: deferred settle succeeded");
    check(seen_dev_pos.size() >= 4,
          "r2 backlog 3: deferred settle observed seq_size (" + std::to_string(seen_dev_pos.size()) + " reads)");
    bool all_settle_preserved = !seen_dev_pos.empty();
    for (size_t i = 0; i < seen_dev_pos.size(); ++i) {
      if (seen_dev_pos[i] != dev_pos_arr || seen_copy_host[i] != copy_host_arr) all_settle_preserved = false;
    }
    check(all_settle_preserved,
          "r2 backlog 3: every Track D deferred settle seq_size call preserved nonuniform per-cache KV {1024,512} & {1,0}");
  }

  // Blocking 6: ABI 89 free_pinned_ram_bytes returning -1 must still quote/apply borrows that need 0 new pinned bytes,
  // while rejecting borrows that require > 0 new pinned bytes.
  {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(2048);
    g_fake_borrow_api.abi_version = FLYX_BACKEND_ABI_VERSION;
    g_fake_borrow_api.struct_size = sizeof(flyx_backend_api);
    g_fake_borrow_api.free_pinned_ram_bytes = [](uint64_t*) { return -1; };
    static auto saved_est_6 = restore_api.saved.estimate_load;
    saved_est_6 = restore_api.saved.estimate_load;
    g_fake_borrow_api.estimate_load = [](const flyx_model_desc* desc, const flyx_open_options* opts, uint64_t fv,
                                         uint64_t tv, flyx_load_estimate* out) -> int {
      const int rc = saved_est_6(desc, opts, fv, tv, out);
      if (rc == 0 && out) out->offload_pinned_bytes = 0;
      return rc;
    };
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "blocking 6a load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    g_fake_borrow.prefill_calls.clear();
    GenerateResult r{};
    const auto got = run_gen(e, prompt_1024, 12, &r);
    check(same_tokens(got, want_1024), "blocking 6a: Gate 4 bit-identical tokens with 0 new pinned bytes");
    check(!g_fake_borrow.prefill_calls.empty() && g_fake_borrow.prefill_calls[0].is_borrow &&
              g_fake_borrow.prefill_calls[0].rows >= 512,
          "blocking 6a: ABI 89 -1 still quotes/runs wide borrow when 0 new pinned bytes are needed");
  }
  {
    FakeApiRestorer restore_api;
    g_fake_borrow.reset(2048);
    g_fake_borrow_api.abi_version = FLYX_BACKEND_ABI_VERSION;
    g_fake_borrow_api.struct_size = sizeof(flyx_backend_api);
    g_fake_borrow_api.free_pinned_ram_bytes = [](uint64_t*) { return -1; };
    Engine e;
    std::string err;
    check(e.load(model_path, make_opts("auto"), &err), "blocking 6b load: " + err);
    fund_loan_device();
    price_lifecycle_borrow(e);
    g_fake_borrow.prefill_calls.clear();
    GenerateResult r{};
    const auto got = run_gen(e, prompt_1024, 12, &r);
    check(same_tokens(got, want_1024), "blocking 6b: base passes produce bit-identical tokens");
    bool any_borrow = false;
    for (const auto& c : g_fake_borrow.prefill_calls) any_borrow |= c.is_borrow;
    check(!any_borrow && g_fake_borrow.prefill_calls.size() == 4,
          "blocking 6b: ABI 89 -1 rejects borrow that requires > 0 new pinned bytes");
  }
}

// ---- --lora (ABI 92) ------------------------------------------------------------------------------------------------

// An Inkling-2 adapter as Tinker saves one: PEFT's names under language_model. (attn.wq_du, ..., mlp.experts.w1, w3,
// w2, lm_head), float32, the routed experts' stacks packed as Tinker packs them (gate and up share one lora_A
// [1, r, H] and have a lora_B per expert [E, I, r]; down has a lora_A per expert [E, r, I] and one lora_B [1, H, r]),
// on every linear of every layer and on the head.  Its values are bf16's, what the backends run an adapter in.
struct TinyAdapter {
  struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> v;
  };
  int rank = 8;
  float alpha = 16.f;
  std::map<std::string, Tensor> t;  // its name in the file -> its shape and values
  const float* at(const std::string& name) const { return t.at(name).v.data(); }
};

// The relative attention's linears an adapter reaches: as the GGUF names them, as Tinker does, and their [out, in].
struct AdaptedLinear {
  const char *gguf, *tinker;
  int out, in;
};
std::vector<AdaptedLinear> rel_linears(const TinySpec& c) {
  const int q = c.nh * c.hd, kv = c.nkv * c.hd;
  return {{"attn_q", "wq_du", q, c.H},          {"attn_k", "wk_dv", kv, c.H},    {"attn_v", "wv_dv", kv, c.H},
          {"attn_output", "wo_ud", c.H, q},     {"attn_gate", "gate_attn", q, c.H},
          {"attn_rel", "wr_du", c.d_rel * c.nh, c.H}};
}

TinyAdapter make_adapter(const TinySpec& c, uint32_t seed) {
  std::mt19937 rng(seed);
  TinyAdapter a;
  const int r = a.rank;
  auto add = [&](const std::string& name, std::vector<int64_t> shape, float sd) {
    size_t n = 1;
    for (int64_t d : shape) n *= size_t(d);
    std::vector<float> v(n);
    for (float& x : v) {
      const uint32_t u = uint32_t(f32_to_bf16(draw_normal(rng, 0.f, sd))) << 16;
      std::memcpy(&x, &u, 4);
    }
    a.t[name] = {std::move(shape), std::move(v)};
  };
  for (int i = 0; i < c.n_phys; ++i) {
    const std::string p = "language_model.layers." + std::to_string(i) + ".";
    for (const AdaptedLinear& l : rel_linears(c)) {
      add(p + "attn." + l.tinker + ".lora_A.weight", {r, l.in}, 0.06f);
      add(p + "attn." + l.tinker + ".lora_B.weight", {l.out, r}, 0.05f);
    }
    for (const char* w : {"w1", "w3"}) {
      add(p + "mlp.experts." + w + ".lora_A.weight", {1, r, c.H}, 0.06f);
      add(p + "mlp.experts." + w + ".lora_B.weight", {c.n_experts, c.inter, r}, 0.05f);
    }
    add(p + "mlp.experts.w2.lora_A.weight", {c.n_experts, r, c.inter}, 0.06f);
    add(p + "mlp.experts.w2.lora_B.weight", {1, c.H, r}, 0.05f);
  }
  add("language_model.lm_head.lora_A.weight", {r, c.H}, 0.06f);
  add("language_model.lm_head.lora_B.weight", {c.vocab_padded, r}, 0.05f);
  return a;
}

// The adapter's directory as PEFT writes one: adapter_config.json and adapter_model.safetensors.
void write_adapter(const std::filesystem::path& dir, const TinyAdapter& a) {
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "adapter_config.json") << json{{"peft_type", "LORA"},
                                                     {"r", a.rank},
                                                     {"lora_alpha", a.alpha},
                                                     {"target_modules", "all-linear"},
                                                     {"base_model_name_or_path", "tiny-inkling2"}}
                                                    .dump();
  json h = json::object();
  size_t at = 0;
  for (const auto& [name, t] : a.t) {
    h[name] = {{"dtype", "F32"}, {"shape", t.shape}, {"data_offsets", {at, at + t.v.size() * 4}}};
    at += t.v.size() * 4;
  }
  const std::string header = h.dump();
  const uint64_t n = header.size();
  std::ofstream f(dir / "adapter_model.safetensors", std::ios::binary);
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(header.data(), std::streamsize(n));
  for (const auto& [name, t] : a.t) f.write(reinterpret_cast<const char*>(t.v.data()), std::streamsize(t.v.size() * 4));
}

// The adapter merged into the F32 weight `name` of a model written with f32_linears: W += (alpha / r) B A, in double.
void merge_adapter(const TinyAdapter& a, const TinySpec& c, const std::string& name, std::vector<float>* w) {
  const int r = a.rank, E = c.n_experts, I = c.inter, H = c.H;
  const double s = double(a.alpha) / r;
  // W [N, K] += s B [N, r] A [r, K]
  auto add = [&](float* W, int N, int K, const float* B, const float* A) {
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k) {
        double d = 0;
        for (int j = 0; j < r; ++j) d += double(B[size_t(n) * r + j]) * A[size_t(j) * K + k];
        W[size_t(n) * K + k] = float(double(W[size_t(n) * K + k]) + s * d);
      }
  };
  if (name == "output.weight")
    return add(w->data(), c.vocab_padded, H, a.at("language_model.lm_head.lora_B.weight"),
               a.at("language_model.lm_head.lora_A.weight"));
  const std::string suffix = ".weight";
  if (name.rfind("blk.", 0) != 0 || name.size() <= suffix.size() || !name.ends_with(suffix)) return;
  const size_t dot = name.find('.', 4);
  const std::string p = "language_model.layers." + name.substr(4, dot - 4) + ".";
  const std::string linear = name.substr(dot + 1, name.size() - dot - 1 - suffix.size());
  for (const AdaptedLinear& l : rel_linears(c))
    if (linear == l.gguf)
      return add(w->data(), l.out, l.in, a.at(p + "attn." + l.tinker + ".lora_B.weight"),
                 a.at(p + "attn." + l.tinker + ".lora_A.weight"));
  if (linear == "ffn_gate_up_exps")  // [E, 2I, H]: an expert's gate rows, then its up rows
    for (int e = 0; e < E; ++e) {
      float* W = w->data() + size_t(e) * 2 * I * H;
      add(W, I, H, a.at(p + "mlp.experts.w1.lora_B.weight") + size_t(e) * I * r, a.at(p + "mlp.experts.w1.lora_A.weight"));
      add(W + size_t(I) * H, I, H, a.at(p + "mlp.experts.w3.lora_B.weight") + size_t(e) * I * r,
          a.at(p + "mlp.experts.w3.lora_A.weight"));
    }
  if (linear == "ffn_down_exps")  // [E, H, I]
    for (int e = 0; e < E; ++e)
      add(w->data() + size_t(e) * H * I, H, I, a.at(p + "mlp.experts.w2.lora_B.weight"),
          a.at(p + "mlp.experts.w2.lora_A.weight") + size_t(e) * r * I);
}

// The logits of the prompt's last row and of the round after it (the prompt's greedy token its input).
std::vector<float> prompt_logits(Engine& e, const std::vector<int32_t>& prompt) {
  Session s(&e);
  std::string err;
  if (!s.init(&err)) throw std::runtime_error("session init: " + err);
  const auto* api = e.api();
  const size_t vocab = size_t(e.model().desc().vocab);
  flyx_gen_params plain{};
  plain.top_p = 1.f;
  flyx_round_result r{};
  std::vector<float> logits(2 * vocab);
  if (api->prefill(e.prefill_plan(), s.seq(), prompt.data(), int(prompt.size()), &plain) || api->read(s.seq(), &r) ||
      api->logits(s.seq(), 0, logits.data()) || api->launch(e.round_plan(0), s.seq(), &plain) ||
      api->read(s.seq(), &r) || api->logits(s.seq(), 0, logits.data() + vocab))
    throw std::runtime_error(api->last_error());
  return logits;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double d = a.size() == b.size() ? 0 : INFINITY;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) d = std::max(d, std::abs(double(a[i]) - b[i]));
  return d;
}

// Gate 3 for --lora: cpu_ref with the adapter computes what the model with it merged into its float32 weights does
// (but for float32's rounding of the merged weights): the same tokens, the same logits to 1e-4; the adapter changes
// both.  On CUDA (bf16 and NVFP4 weights): the float64 backend's tokens with the adapter, resident or mapped experts,
// the CPU path's placement keeping the adapted layers' experts on the GPU, fused or generic (Gate 2), drafted (Gate 4).
void test_lora(const std::filesystem::path& dir, const TinySpec& base, const std::string& backend,
               const std::vector<int32_t>& prompt, const std::filesystem::path& bf16_gguf,
               const std::filesystem::path& dspark) {
  std::printf("Inkling-2 with an adapter as Tinker saves one (%s)\n", backend.c_str());
  TinySpec spec = base;
  spec.f32_linears = true;
  const TinyAdapter adapter = make_adapter(spec, 9009);
  const auto lora = (dir / "tinker_adapter").string();
  write_adapter(lora, adapter);
  if (backend != "cuda") {
    const auto f32 = dir / "tiny_inkling2_f32.gguf", merged_f32 = dir / "tiny_inkling2_f32_merged.gguf";
    write_tiny_inkling2(f32, spec, false, 1101);
    spec.merge = [&](const std::string& name, std::vector<float>* w) { merge_adapter(adapter, spec, name, w); };
    write_tiny_inkling2(merged_f32, spec, false, 1101);
    {
      auto adapted = load_engine(f32.string(), "cpu_ref", {.lora = lora});
      auto merged = load_engine(merged_f32.string(), "cpu_ref");
      auto plain = load_engine(f32.string(), "cpu_ref");
      const auto want = fresh_gen(*merged, prompt, 24), want_sampled = fresh_gen(*merged, prompt, 24, true);
      check(same_tokens(fresh_gen(*adapted, prompt, 24), want), "cpu_ref --lora: greedy == the merged model's");
      check(same_tokens(fresh_gen(*adapted, prompt, 24, true), want_sampled),
            "cpu_ref --lora: sampled+penalties == the merged model's");
      const auto logits = prompt_logits(*merged, prompt);
      const double off = max_abs_diff(prompt_logits(*adapted, prompt), logits);
      const double moved = max_abs_diff(prompt_logits(*plain, prompt), logits);
      check(off < 1e-4, "cpu_ref --lora: logits the merged model's to " + std::to_string(off));
      check(moved > 0.05 && fresh_gen(*plain, prompt, 24) != want,
            "the adapter moves the logits (by " + std::to_string(moved) + ") and the tokens");
    }
    {  // Drafting with the adapter gives the adapter's tokens (the drafter reads the head without it).
      auto plain = load_engine(bf16_gguf.string(), "cpu_ref", {.lora = lora});
      auto drafted = load_engine(bf16_gguf.string(), "cpu_ref",
                                 {.speculative = true, .drafter = "dspark", .drafter_files = {dspark.string()}, .lora = lora});
      check(same_tokens(fresh_gen(*drafted, prompt, 24), fresh_gen(*plain, prompt, 24)),
            "cpu_ref --lora: DSpark greedy == plain");
    }
    return;
  }

  auto ref = load_engine(bf16_gguf.string(), "cpu_ref", {.lora = lora});
  const auto want = fresh_gen(*ref, prompt, 24), want_sampled = fresh_gen(*ref, prompt, 24, true);
  check(want != fresh_gen(*load_engine(bf16_gguf.string(), "cpu_ref"), prompt, 24),
        "the adapter changes the bf16 model's tokens");
  auto cu = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32, .lora = lora});
  const auto got = fresh_gen(*cu, prompt, 24);
  check(same_tokens(got, want), "cuda --lora greedy == float64 cpu_ref --lora");
  check(same_tokens(fresh_gen(*cu, prompt, 24, true), want_sampled),
        "cuda --lora sampled+penalties == float64 cpu_ref --lora");
  for (const char* opts : {"fusion=0", "graphs=0", "gpu_experts=2,expert_cpu_kernels=0", "gpu_experts=0",
                           "gpu_experts=2,fusion=0", "gpu_experts=2,expert_prefill_min=2",
                           "expert_path=cpu,gpu_experts=2"}) {
    auto e = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32, .backend_opts = opts, .lora = lora});
    check(same_tokens(fresh_gen(*e, prompt, 24), got), std::string("cuda --lora, ") + opts + ": the same tokens");
  }
  check(same_tokens(fresh_gen(*load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 8, .lora = lora}), prompt, 24),
                    got),
        "cuda --lora, prefill_chunk=8: the same tokens");
  for (const char* opts : {"", "fusion=0"}) {
    auto drafted = load_engine(bf16_gguf.string(), "cuda",
                               {.speculative = true, .prefill_chunk = 32, .drafter = "dspark",
                                .drafter_files = {dspark.string()}, .backend_opts = opts, .lora = lora});
    check(same_tokens(fresh_gen(*drafted, prompt, 24), got),
          std::string("Gate 4: cuda --lora DSpark greedy == plain ") + opts);
    check(same_tokens(fresh_gen(*drafted, prompt, 24, true), want_sampled),
          std::string("Gate 4: cuda --lora DSpark sampled+penalties == plain ") + opts);
  }
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 3) {
    std::fprintf(stderr, "usage: inkling2_test WORK_DIR cpu_ref|cuda [--section NAME|--layer-major-limit]\n");
    return 2;
  }
  const std::filesystem::path dir(argv[1]);
  const std::string backend = argv[2];
  std::string section;
  if (argc == 5 && std::string_view(argv[3]) == "--section") {
    section = argv[4];
    static const std::unordered_set<std::string> kValid = {
        "core", "strata", "extended", "layer_major", "experts_fused", "experts_mapped", "wide"};
    if (!kValid.count(section)) {
      std::fprintf(stderr, "unknown --section: %s\n", section.c_str());
      return 2;
    }
  } else if (argc != 3 && !(argc == 4 && backend == "cuda" && std::string_view(argv[3]) == "--layer-major-limit")) {
    std::fprintf(stderr, "usage: inkling2_test WORK_DIR cpu_ref|cuda [--section NAME|--layer-major-limit]\n");
    return 2;
  }
  const auto run_section = [&](const char* name) { return section.empty() || section == name; };
  try {
    if (argc == 4 && backend == "cuda" && std::string_view(argv[3]) == "--layer-major-limit") {
      test_unresolved_layer_major_limit(dir);
      return flyx::test::finish("inkling2_layer_major_limit");
    }
    const TinySpec spec;
    const auto bf16_gguf = dir / "tiny_inkling2_bf16.gguf";
    const auto mixed_gguf = dir / "tiny_inkling2_mixed.gguf";
    const auto dspark_bf16 = dir / "dspark-tiny-bf16.gguf";
    const auto dspark_q8 = dir / "dspark-tiny-q8.gguf";
    const auto dflash2_bf16 = dir / "dflash2-tiny-bf16.gguf";
    const auto dflash2_q8 = dir / "dflash2-tiny-q8.gguf";
    const auto dflash2_dir = dir / "dflash2-tiny-hf";
    write_tiny_inkling2(bf16_gguf, spec, false, 1001);
    write_tiny_inkling2(mixed_gguf, spec, true, 2002);
    write_tiny_dspark(dspark_bf16, spec, false, 3003);
    write_tiny_dspark(dspark_q8, spec, true, 4004);
    write_tiny_dflash2_gguf(dflash2_bf16, spec, false, /*padded_codebook=*/true, 5005);
    // Use more query heads than the target (8 > 4) so wide-block DFlash2 rounds (B=16) guard attention partial sizing.
    write_tiny_dflash2_gguf(dflash2_q8, spec, true, /*padded_codebook=*/false, 6006, 32, spec.nh * 2);
    write_tiny_dflash2_dir(dflash2_dir, spec, 7007);

    // Pure CPU checks (router prior table, malformed GGUF head count, chat templates, borrow unit test) run under
    // cpu_ref so CUDA shards do not repeat them.
    if (backend == "cpu_ref") {
      // Model-owned Inkling-2-Mini routing prior table (moved out of backends/cuda/ in ABI 66).
      {
        constexpr uint64_t known_router = 0x8ea2955866f6a8f5ull;
        const auto prior = models::inkling2::default_expert_scores(known_router, 128);
        check(prior.size() == 128 && std::any_of(prior.begin(), prior.end(), [](uint16_t n) { return n > 0; }),
              "Inkling-2-Mini router has trained routing count prior in models/inkling2/");
        check(models::inkling2::default_expert_scores(known_router + 1, 128).empty() &&
                  models::inkling2::default_expert_scores(known_router, 64).empty(),
              "unrecognized router or expert count returns empty prior");
        ModelFile mf;
        std::string err;
        check(mf.open(bf16_gguf.string(), &err), "open tiny inkling2 ModelFile: " + err);
        interfaces::ModelOptions mo;
        auto mod = models::inkling2::open(mf, mo, &err);
        check(mod != nullptr, "open tiny inkling2 model: " + err);
        if (mod) {
          int moe_blocks = 0;
          bool all_null = true;
          const auto& desc = mod->desc();
          for (int i = 0; i < desc.n_blocks; ++i)
            if (desc.blocks[i].kind == FLYX_BLOCK_MOE) {
              ++moe_blocks;
              if (desc.blocks[i].moe.expert_prior != nullptr) all_null = false;
            }
          check(moe_blocks > 0 && all_null, "synthetic tiny Inkling-2 leaves flyx_moe_block::expert_prior NULL");
        }
      }

      for (bool drafter : {false, true}) {
        const auto bad = dir / (drafter ? "dspark_excess_heads.gguf" : "inkling_excess_heads.gguf");
        EngineOptions opts{};
        opts.backend = "cpu_ref";
        if (drafter) {
          write_tiny_dspark(bad, spec, false, 3003, 32, 1u << 27);
          opts.drafter = "dspark";
          opts.speculative = true;
          opts.drafter_files = {bad.string()};
        } else {
          write_tiny_inkling2(bad, spec, false, 1001, RoundMatrixCase::Generated, 1u << 27);
        }
        Engine engine;
        std::string why;
        check(!engine.load((drafter ? bf16_gguf : bad).string(), opts, &why) &&
                  why.find(drafter ? "invalid DSpark drafter dimensions" : "invalid inkling2_loop GGUF configuration") !=
                      std::string::npos,
              "excessive attention head count rejected before forming weight dimensions");
      }
      test_chat_and_format(bf16_gguf.string());
      test_prefill_borrows_exec(mixed_gguf.string());
    }
    if (backend == "cpu_ref" || run_section("core")) test_images(dir, spec, backend);

    std::vector<int32_t> prompt;
    for (int i = 0; i < 20; ++i) prompt.push_back(10 + (i * 7) % 240);

    // ---- 1. Float64 cpu_ref baseline (+ cpu_ref drafters when running cpu_ref) ----
    std::vector<int32_t> ref_greedy, ref_sampled;
    if (backend == "cpu_ref" || run_section("core")) {
      std::printf("Inkling-2 bf16+nvfp4 target (%s vs cpu_ref)\n", backend.c_str());
      auto ref_plain = load_engine(bf16_gguf.string(), "cpu_ref");
      ref_greedy = fresh_gen(*ref_plain, prompt, 24, false);
      ref_sampled = fresh_gen(*ref_plain, prompt, 24, true);
      if (backend == "cpu_ref") {
        auto ref_dspark = load_engine(bf16_gguf.string(), "cpu_ref",
                                      {.speculative = true, .drafter = "dspark", .drafter_files = {dspark_bf16.string()}});
        auto ref_dflash2 = load_engine(bf16_gguf.string(), "cpu_ref",
                                       {.speculative = true, .drafter = "dflash2", .drafter_files = {dflash2_bf16.string()}});
        auto ref_dflash2_dir =
            load_engine(bf16_gguf.string(), "cpu_ref",
                        {.speculative = true, .drafter = "dflash2", .drafter_files = {dflash2_dir.string()}});
        auto ref_both = load_engine(bf16_gguf.string(), "cpu_ref",
                                    {.speculative = true,
                                     .drafter = "all",
                                     .drafter_files = {dspark_bf16.string(), dflash2_bf16.string()}});
        check(std::string(ref_dspark->drafter()) == "dspark", "cpu_ref loaded DSpark companion drafter");
        check(std::string(ref_dflash2->drafter()) == "dflash2", "cpu_ref loaded DFlash2 GGUF companion drafter");
        check(std::string(ref_dflash2_dir->drafter()) == "dflash2", "cpu_ref loaded DFlash2 HF dir companion drafter");
        check(ref_both->model().drafters() == 2, "cpu_ref loaded DSpark + DFlash2 simultaneously (--drafter all)");
        check(same_tokens(fresh_gen(*ref_dspark, prompt, 24, false), ref_greedy),
              "cpu_ref DSpark greedy == cpu_ref plain");
        check(same_tokens(fresh_gen(*ref_dspark, prompt, 24, true), ref_sampled),
              "cpu_ref DSpark sampled+penalties == cpu_ref plain");
        check(same_tokens(fresh_gen(*ref_dflash2, prompt, 24, false), ref_greedy),
              "cpu_ref DFlash2 GGUF greedy == cpu_ref plain");
        check(same_tokens(fresh_gen(*ref_dflash2, prompt, 24, true), ref_sampled),
              "cpu_ref DFlash2 GGUF sampled+penalties == cpu_ref plain");
        check(same_tokens(fresh_gen(*ref_dflash2_dir, prompt, 24, false), ref_greedy),
              "cpu_ref DFlash2 HF dir greedy == cpu_ref plain");
        check(same_tokens(fresh_gen(*ref_both, prompt, 24, false), ref_greedy),
              "cpu_ref DSpark + DFlash2 (--drafter all) greedy == cpu_ref plain");
      }
      test_lora(dir, spec, backend, prompt, bf16_gguf, dspark_bf16);
      // A MoE that routes each row to more experts than the CUDA kernels take (65 of 72; moe_route keeps 64): cpu_ref
      // runs it, and the CUDA load refuses it before allocating anything, saying why.
      {
        TinySpec routed = spec;
        routed.n_experts = 72;
        routed.top_k = 65;
        const auto path = dir / "tiny_inkling2_top65.gguf";
        write_tiny_inkling2(path, routed, false, 1001);
        if (backend == "cpu_ref") {
          check(fresh_gen(*load_engine(path.string(), "cpu_ref"), prompt, 4, false).size() == 4,
                "cpu_ref runs a MoE routing each row to 65 of 72 experts");
        } else {
          std::string why;
          try {
            (void)load_engine(path.string(), "cuda");
          } catch (const std::exception& e) {
            why = e.what();
          }
          check(why.find("route to up to 64") != std::string::npos,
                "the CUDA load refuses a MoE routing to 65 experts a row (" + why + ")");
        }
      }
      if (backend == "cpu_ref") {
        const auto clip_gguf = dir / "invalid-projector.gguf";
        GgufWriter cw;
        cw.add_str("general.architecture", "clip");
        cw.add_str("clip.vision.projector_type", "qwen3vl_merger");
        cw.add_tensor("v.dummy", {4}, kGgmlF32, std::vector<uint8_t>(16, 0));
        cw.write(clip_gguf);
        EngineOptions clip_opts{};
        clip_opts.backend = "cpu_ref";
        clip_opts.mmproj_file = clip_gguf.string();
        Engine clip_eng;
        std::string clip_err;
        const bool ok = clip_eng.load(bf16_gguf.string(), clip_opts, &clip_err);
        check(!ok && clip_err.find("vision projector") != std::string::npos &&
                  clip_err.find("drafter file") == std::string::npos,
              "inkling2_loop refuses an incompatible projector family (" + clip_err + ")");
      }
    }

    // A prompt asked again, its conversation ending where the prompt does (the real template opens a reply with
    // nothing of its own): the session kept the state its last prefill pass started from, and runs that pass again.
    // Eight rounds later no rollback reaches the prompt (FLYX_ROUND_SLOTS).  The boundary gives the first request no
    // pass of its own and moves none: its passes are those of a request that names no boundary (32 rows, then 24),
    // so its first token is computed as theirs is, and the one asked again computes it from the same 24 rows.
    if (backend == "cpu_ref" || run_section("core")) {
      std::vector<int32_t> longer;
      for (int i = 0; i < 56; ++i) longer.push_back(10 + (i * 11) % 240);
      auto e = load_engine(bf16_gguf.string(), backend);
      struct Asked {
        std::vector<int32_t> tokens;
        std::vector<int> passes;  // the prompt tokens in the state as the request starts, then after each pass
        int reused = -1;
      };
      // boundary: the conversation ends where the prompt does; question: and that end is a question's.
      auto ask = [&](Session& s, const std::vector<int32_t>& prompt, bool boundary, bool question) {
        Asked a;
        GenerateRequest req;
        req.prompt = prompt;
        req.max_new_tokens = 8;
        req.ignore_eos = true;
        if (boundary) req.checkpoints = {int32_t(prompt.size())};
        if (question) req.keep_checkpoint = int32_t(prompt.size());
        req.on_prefill = [&](int done, int) { a.passes.push_back(done); };
        GenerateResult res;
        std::string gerr;
        if (generate(s, req,
                     [&](std::string_view, const int32_t* ids, int cnt) {
                       a.tokens.insert(a.tokens.end(), ids, ids + cnt);
                       return true;
                     },
                     &res, &gerr) != 0)
          throw std::runtime_error("generate: " + gerr);
        a.reused = res.usage.reused_tokens;
        return a;
      };
      Session s(e.get()), bare(e.get()), chat(e.get());
      std::string serr;
      if (!s.init(&serr) || !bare.init(&serr) || !chat.init(&serr)) throw std::runtime_error("session init: " + serr);
      const Asked first = ask(s, longer, true, true), again = ask(s, longer, true, true),
                  unmarked = ask(bare, longer, false, false);
      check(first.reused == 0 && first.passes == std::vector<int>{0, 32, 56} && unmarked.passes == first.passes &&
                same_tokens(first.tokens, unmarked.tokens),
            "a boundary at the prompt's end adds no prefill pass and moves none (" + backend + ")");
      check(again.reused == int(longer.size()) && again.passes == std::vector<int>{int(longer.size())} &&
                same_tokens(again.tokens, first.tokens),
            "a prompt asked again replays its head from the prompt-end checkpoint (" + std::to_string(again.reused) +
                " of " + std::to_string(longer.size()) + " reused), the same tokens (" + backend + ")");
      {
        auto ask_sampled = [&](Session& sess, const SamplingParams& sp) {
          Asked a;
          GenerateRequest req;
          req.prompt = longer;
          req.max_new_tokens = 12;
          req.ignore_eos = true;
          req.sampling = sp;
          req.checkpoints = {int32_t(longer.size())};
          req.on_prefill = [&](int done, int) { a.passes.push_back(done); };
          GenerateResult res;
          std::string gerr;
          if (generate(sess, req,
                       [&](std::string_view, const int32_t* ids, int cnt) {
                         a.tokens.insert(a.tokens.end(), ids, ids + cnt);
                         return true;
                       },
                       &res, &gerr) != 0)
            throw std::runtime_error("generate: " + gerr);
          a.reused = res.usage.reused_tokens;
          return a;
        };
        const SamplingParams sp{0.9f, 0.9f, 16, 777, 0.5f, 0.25f};
        Session fresh_sp(e.get());
        if (!fresh_sp.init(&serr)) throw std::runtime_error("session init: " + serr);
        const Asked got_sp = ask_sampled(s, sp), want_sp = ask_sampled(fresh_sp, sp);
        check(got_sp.reused == int(longer.size()) && got_sp.passes == std::vector<int>{int(longer.size())} &&
                  same_tokens(got_sp.tokens, want_sp.tokens),
              "inkling2 prompt-end replay with changed sampling/penalties matches fresh (" + backend + ")");

        // Editing the last token after prompt-end replays must still reuse the before_last pass boundary (32 of 56).
        std::vector<int32_t> edited_last = longer;
        edited_last.back() = (edited_last.back() + 1) % e->model().desc().vocab;
        Session fresh_ed(e.get());
        if (!fresh_ed.init(&serr)) throw std::runtime_error("session init: " + serr);
        const Asked got_ed = ask(s, edited_last, false, false), want_ed = ask(fresh_ed, edited_last, false, false);
        check(got_ed.reused == 32 && same_tokens(got_ed.tokens, want_ed.tokens),
              "inkling2 end-edited prompt still reuses before_last checkpoint (" + std::to_string(got_ed.reused) +
                  " of " + std::to_string(edited_last.size()) + " reused, " + backend + ")");
      }

      // A question that ends where its prompt does (one pass here: no pass start to keep): the checkpoint at its end
      // is the question's, kept through the turns that follow, six of them with a checkpoint each at its own end
      // where a sequence has four slots.  The next question's prompt leaves the conversation right after the first
      // (a template drops the thinking of the turns since), and starts from that checkpoint.
      const std::vector<int32_t> question(longer.begin(), longer.begin() + 24);
      ask(chat, question, true, true);
      std::vector<int32_t> turns = question;
      for (int t = 0; t < 6; ++t) {
        for (int i = 0; i < 9; ++i) turns.push_back(40 + int(turns.size() * 7 % 200));
        ask(chat, turns, true, false);
      }
      std::vector<int32_t> next = question;
      for (int i = 0; i < 12; ++i) next.push_back(3 + i * 5);
      const Asked asked_next = ask(chat, next, true, true);
      check(asked_next.reused == int(question.size()),
            "a question's checkpoint at its prompt's end is kept through six turns (" +
                std::to_string(asked_next.reused) + " of " + std::to_string(question.size()) + " reused, " + backend +
                ")");
    }

    // A conversation's longer prompt from its kept checkpoint == a fresh prefill (gates 3 and 4): passes of 128 rows,
    // the checkpoint at 199 (71 past the grid), 500 rows prefilled on.  On CUDA also FP8
    // and 2-bit copies (read from the start, and past a switch), 8-bit and NVFP4 weights, and K/V in host memory read
    // in windows.
    if (backend == "cpu_ref" || run_section("extended")) {
      struct Extended {
        const char* tag;
        const std::filesystem::path* target;
        const std::filesystem::path* drafter;
        int kv;
        const char* method;
        std::string opts;
        int kv_gpu;
      };
      const std::string narrow = "strata_denom=8,strata_least=1";
      std::vector<Extended> cases = {{"bf16", &bf16_gguf, &dspark_bf16, FLYX_KV_16, "exact", "", -1}};
      if (backend == "cuda") {
        cases.push_back({"bf16 fp8", &bf16_gguf, &dspark_bf16, FLYX_KV_FP8, "exact", "", -1});
        cases.push_back({"bf16 fp8 strata", &bf16_gguf, &dspark_bf16, FLYX_KV_FP8, "strata", narrow, -1});
        cases.push_back({"bf16 fp8 auto past 400", &bf16_gguf, &dspark_bf16, FLYX_KV_FP8, "auto",
                         narrow + ",strata_from=400", -1});
        cases.push_back({"mixed fp8", &mixed_gguf, &dspark_q8, FLYX_KV_FP8, "exact", "", -1});
        cases.push_back({"bf16 fp8 host K/V", &bf16_gguf, &dspark_bf16, FLYX_KV_FP8, "exact", "stage_window=64", 0});
      }
      for (const Extended& c : cases) {
        LoadOpts o;
        o.max_ctx = 1024;
        o.prefill_chunk = 128;
        o.kv = c.kv;
        o.kv_gpu = c.kv_gpu;
        o.kv_ram = c.kv_gpu == 0 ? (256ll << 20) : 0;
        o.kv_method = c.method;
        o.backend_opts = c.opts;
        auto plain = load_engine(c.target->string(), backend, o);
        if (backend == "cuda") {
          const std::string tag(c.tag);
          check(plain->unified_manifest_load() && plain->unified_loop_available(),
                "inkling2 zero-legacy guard (" + tag + " plain): unified load & loop");
          check(plain->plan_shadow() == nullptr && !plain->new_planner_active() && !plain->forced_shape_active(),
                "inkling2 zero-legacy guard (" + tag + " plain): zero legacy shadow/planner/forced_shape");
          check(!plain->api()->legacy_migratable_host_bytes,
                "inkling2 zero-legacy guard (" + tag + " plain): no legacy migration callback");
          flyx_memory_info mi{};
          check(plain->api()->memory && plain->api()->memory(plain->bmodel(), &mi) == 0 && !mi.reclaimable_device &&
                    !mi.reclaimable_pinned,
                "inkling2 zero-legacy guard (" + tag + " plain): zero legacy migration credits");
        }
        // Passes of 32 rows, where some restarts have no passes longer than a round's rows: the first case only.
        LoadOpts small_o = o;
        small_o.prefill_chunk = 32;
        auto small = &c == &cases.front() ? load_engine(c.target->string(), backend, small_o) : nullptr;
        o.speculative = true;
        o.drafter = "dspark";
        o.drafter_files = {c.drafter->string()};
        auto drafted = load_engine(c.target->string(), backend, o);
        if (backend == "cuda") {
          const std::string tag(c.tag);
          check(drafted->unified_manifest_load() && drafted->unified_loop_available(),
                "inkling2 zero-legacy guard (" + tag + " dspark): unified load & loop");
          check(!drafted->api()->legacy_migratable_host_bytes,
                "inkling2 zero-legacy guard (" + tag + " dspark): no legacy migration callback");
          flyx_memory_info mi{};
          check(drafted->api()->memory && drafted->api()->memory(drafted->bmodel(), &mi) == 0 &&
                    !mi.reclaimable_device && !mi.reclaimable_pinned,
                "inkling2 zero-legacy guard (" + tag + " dspark): zero legacy migration credits");
        }
        test_extended_prompt(*plain, drafted.get(), backend + " " + c.tag, 200, 700, 24);
        test_round_tails(*plain, small.get(), backend + " " + c.tag, 24);
      }
    }

    if (backend == "cuda") {
      if (run_section("experts_fused")) {
      // The attention's producers on the mixed weights; the MoE's on experts whose gate|up GEMM reads 8-bit rows
      // and whose down GEMM is NVFP4.  Experts on the CPU take ggml's 8-bit inputs on NVFP4 and Q8_0 and add in an
      // order of their own (kCpuKl*); beside device experts in the prompt passes' kernel (moe_mmq) about 0.0002.
      test_fused_rounds(bf16_gguf, "BF16 trunk", prompt, 1e-6, kCpuKlBf16Trunk);
      test_fused_rounds(mixed_gguf, "mixed weights", prompt, 3e-4, kCpuKlMixed);
      {
        TinySpec experts = spec;
        experts.packed_gate_nvfp4_down = true;
        const auto path = dir / "tiny_inkling2_mixed_experts.gguf";
        // Seed 2013: at every placement below the rounds' routing stays 0.0099 or more (selection score, sigmoid +
        // bias) from taking another expert, on sm_80 and sm_89 and on sm_90 and later.  The CPU path's arithmetic
        // moves those scores by up to about 0.014, so a seed whose rounds route nearer a tie swaps a row's experts
        // at one placement and fails the top-1 and KL checks with every path computing what it should.
        write_tiny_inkling2(path, experts, true, 2013);
        test_fused_rounds(path, "mixed experts", prompt, 3e-4, kCpuKlMixed);
      }
      // The q8 rounds with the exact SiTU on every NVFP4 and Q8_0 layer: the mapped path gives the resident bits at
      // every placement, fused or not (Gate 4 removed the GPU-order CPU kernels: expert_cpu_order still parses but no
      // longer moves the CPU path's arithmetic, which takes its own, covered below).
      {
        TinySpec experts = spec;
        experts.gguf_experts = true;
        const auto path = dir / "tiny_inkling2_gguf_experts.gguf";
        write_tiny_inkling2(path, experts, false, 2004);
        // Wide variant whose payload planes reach the 2 MiB VMM granule so expert_path=mapped actually maps cold
        // experts on CUDA instead of falling back to CPU arithmetic.
        TinySpec wide_experts = experts;
        wide_experts.H = 512;
        wide_experts.inter = 1024;
        wide_experts.n_experts = 8;
        const auto wide_path = dir / "tiny_inkling2_gguf_experts_wide.gguf";
        write_tiny_inkling2(wide_path, wide_experts, false, 2004);
        test_fused_rounds(wide_path, "NVFP4 and Q8_0 experts, mapped", prompt, 0, 0,
                          "expert_path=mapped,moe_nvfp4_rounds=q8,moe_situ=exact,", true);
        // The CPU path under the same rounds and activation: its own arithmetic, KL close to resident with the same
        // top-1 (the deprecated order option still parses and changes nothing).
        test_fused_rounds(path, "NVFP4 and Q8_0 experts, CPU path", prompt, 3e-4, kCpuKlMixed,
                          "expert_path=cpu,moe_nvfp4_rounds=q8,moe_situ=exact,expert_cpu_order=gpu,", false);
        // The defaults (auto, resolve_nvfp4_decode): the q8exact bundle on this NVFP4 expert file, its Q8_0 experts
        // too; the options before it on files of other experts beside NVFP4 (Q8_0, MXFP4 and Q2_0; Q8_0 gate|up beside
        // NVFP4 down, as UD-Q2_K_XL's Q2_K beside its NVFP4 downs): bit for bit what those options pinned give, all
        // experts on the GPU and two of them (auto takes the mapped path here), and on the NVFP4 file not what the
        // tensor cores give.  expert_cpu_order still parses (a deprecated no-op) and pins nothing.
        const std::string q8exact = "moe_nvfp4_rounds=q8,moe_situ=exact,",
                          before = "moe_nvfp4_rounds=mma,moe_situ=fast,";
        for (const auto& [file, pins, what] :
             {std::tuple{path, q8exact, "NVFP4 and Q8_0 experts: q8exact"},
              std::tuple{mixed_gguf, before, "mixed weights: the options before q8exact"},
              std::tuple{dir / "tiny_inkling2_mixed_experts.gguf", before,
                         "Q8_0 gate|up beside NVFP4 down: the options before q8exact"}})
          for (const std::string place : {"", "gpu_experts=2,"}) {
            const auto defaults = round_logits(file, "head_cert=0," + place, prompt, 4);
            check(!defaults.empty() && defaults == round_logits(file, "head_cert=0," + place + pins, prompt, 4),
                  std::string("inkling2 NVFP4 decode defaults, ") + what + " (" + place + "logits bit for bit)");
          }
        check(round_logits(path, "head_cert=0," + before, prompt, 4) != round_logits(path, "head_cert=0,", prompt, 4),
              "inkling2 NVFP4 decode defaults: q8exact's logits are not the tensor cores' on the NVFP4 expert file");
        // Gate 4: every split that leaves cold experts to the CPU moves the tokens (the CPU path's own arithmetic),
        // so the estimate reports cpu_experts on all of these, the deprecated no-op options changing nothing.
        {
          const std::string cpu = "head_cert=0,expert_path=cpu,gpu_experts=2,";
          auto e = load_engine(path.string(), "cuda", {.backend_opts = cpu});
          for (const std::string opts :
               {cpu, cpu + "expert_split_strict=1", cpu + before, cpu + "expert_cpu_kernels=0",
                cpu + "expert_prefill_min=0"}) {
            flyx_open_options oo{};
            oo.options = opts.c_str();
            flyx_load_estimate est{};
            check(e->api()->estimate_load(&e->model().desc(), &oo, 8ull << 30, 16ull << 30, &est) == 0 &&
                      est.cpu_experts != 0,
                  "Gate 4: a CPU-path split's estimate reports cpu_experts (" + opts + ")");
          }
          const auto draft = dir / "tiny_inkling2_gguf_experts_dspark.gguf";
          write_tiny_dspark(draft, experts, false, 3003);
          for (const std::string place :
               {"head_cert=0,expert_path=cpu,gpu_experts=2", "head_cert=0,expert_path=cpu,gpu_experts=4",
                "head_cert=0"}) {
            auto plain = load_engine(path.string(), "cuda", {.backend_opts = place});
            auto drafted = load_engine(path.string(), "cuda",
                                       {.speculative = true, .drafter = "dspark", .drafter_files = {draft.string()},
                                        .backend_opts = place});
            const auto want = fresh_gen(*plain, prompt, 12);
            check(want.size() == 12 && fresh_gen(*drafted, prompt, 12) == want,
                  "Gate 4 at one split: DSpark gives plain decoding's tokens (" + place + ")");
          }
          // Gate 4 under expert_path=auto with fixed split and >16-row prompt (the deprecated CPU-order no-op,
          // no-archive, blocks=bf16, and exact activations: checking logits, greedy, and fixed-seed sampled tokens).
          {
            auto first_logits = [&](Engine& eng) {
              Session s(&eng);
              std::string err;
              check(s.init(&err), "session init for logits: " + err);
              const auto* api = eng.api();
              const int vocab = eng.model().desc().vocab;
              flyx_gen_params p{};
              p.top_p = 1.f;
              flyx_round_result rr{};
              check(api->prefill(eng.prefill_plan(), s.seq(), prompt.data(), int(prompt.size()), &p) == 0 &&
                        api->read(s.seq(), &rr) == 0 && api->launch(eng.round_plan(0), s.seq(), &p) == 0 &&
                        api->read(s.seq(), &rr) == 0,
                    "logits prefill + round");
              std::vector<float> out(static_cast<size_t>(vocab), 0.f);
              check(api->logits(s.seq(), 0, out.data()) == 0, "read first-token logits");
              return out;
            };
            // blocks=bf16 and activations=exact must report cpu_experts != 0 on CPU placement for NVFP4+Q8_0.
            {
              flyx_open_options oo_bf{};
              const std::string bf_opts = cpu + "blocks=bf16";
              oo_bf.options = bf_opts.c_str();
              flyx_load_estimate est_bf{};
              check(e->api()->estimate_load(&e->model().desc(), &oo_bf, 8ull << 30, 16ull << 30, &est_bf) == 0 &&
                        est_bf.cpu_experts == 1,
                    "R2-B1: blocks=bf16 CPU estimate reports cpu_experts == 1 on NVFP4+Q8_0");
              auto e_exact = load_engine(path.string(), "cuda", {.backend_opts = cpu, .activations = "exact"});
              flyx_open_options oo_ex{};
              oo_ex.options = cpu.c_str();
              flyx_load_estimate est_ex{};
              check(e_exact->api()->estimate_load(&e_exact->model().desc(), &oo_ex, 8ull << 30, 16ull << 30, &est_ex) ==
                            0 &&
                        est_ex.cpu_experts == 1,
                    "R2-B1: activations=exact CPU estimate reports cpu_experts == 1 on NVFP4+Q8_0");
            }
            struct AutoCase {
              std::string extra;
              std::string activations;
              std::string label;
            };
            for (const AutoCase& ac : {AutoCase{"expert_cpu_order=gpu", "", "expert_cpu_order=gpu"},
                                       AutoCase{"expert_cpu_order=ggml", "", "expert_cpu_order=ggml"},
                                       AutoCase{"expert_prefill_min=0", "", "expert_prefill_min=0"},
                                       AutoCase{"blocks=bf16", "", "blocks=bf16"},
                                       AutoCase{"expert_cpu_order=gpu", "exact", "activations=exact"}}) {
              const std::string opts = "head_cert=0,expert_path=auto,gpu_experts=2," + ac.extra;
              auto a_plain = load_engine(path.string(), "cuda", {.backend_opts = opts, .activations = ac.activations});
              auto a_draft = load_engine(path.string(), "cuda",
                                         {.speculative = true, .drafter = "dspark", .drafter_files = {draft.string()},
                                          .backend_opts = opts, .activations = ac.activations});
              const auto plog = first_logits(*a_plain);
              const auto dlog = first_logits(*a_draft);
              check(!plog.empty() && plog == dlog,
                    "Gate 4 expert_path=auto (>16-row prompt): DSpark logits match plain (" + ac.label + ")");
              const auto ptok = fresh_gen(*a_plain, prompt, 12, false);
              const auto dtok = fresh_gen(*a_draft, prompt, 12, false);
              check(ptok.size() == 12 && dtok == ptok,
                    "Gate 4 expert_path=auto (>16-row prompt): DSpark greedy matches plain (" + ac.label + ")");
              const auto psamp = fresh_gen(*a_plain, prompt, 12, true);
              const auto dsamp = fresh_gen(*a_draft, prompt, 12, true);
              check(psamp.size() == 12 && dsamp == psamp,
                    "Gate 4 expert_path=auto (>16-row prompt): DSpark fixed-seed sampled matches plain (" + ac.label +
                        ")");
            }
            // R2-B1: mappable NVFP4 gate|up (>50% bytes) + Q8_0 down model (2 MiB payload planes >= VMM granularity):
            // under blocks=bf16 or activations=exact, auto must keep plain and DSpark on the same path and match
            // first-token logits, greedy tokens, and fixed-seed sampled tokens.
            {
              TinySpec map_mix = spec;
              map_mix.H = 256;
              map_mix.inter = 512;
              map_mix.n_experts = 16;
              map_mix.nvfp4_gate_q8_down = true;
              const auto mix_path = dir / "tiny_inkling2_nvfp4_gu_q8_dn.gguf";
              const auto mix_draft = dir / "tiny_inkling2_nvfp4_gu_q8_dn_dspark.gguf";
              write_tiny_inkling2(mix_path, map_mix, false, 2011);
              write_tiny_dspark(mix_draft, map_mix, false, 3011);
              for (const AutoCase& ac : {AutoCase{"", "", "q8exact bundle"},
                                         AutoCase{",blocks=bf16", "", "blocks=bf16"},
                                         AutoCase{"", "exact", "activations=exact"}}) {
                const std::string opts = "head_cert=0,expert_path=auto,gpu_experts=4" + ac.extra;
                auto mp = load_engine(mix_path.string(), "cuda", {.backend_opts = opts, .activations = ac.activations});
                auto md = load_engine(mix_path.string(), "cuda",
                                      {.speculative = true, .drafter = "dspark", .drafter_files = {mix_draft.string()},
                                       .backend_opts = opts, .activations = ac.activations});
                if (!ac.extra.empty() || !ac.activations.empty()) {
                  // Both facts read before the message names them (a call's arguments are evaluated in no set order).
                  flyx_plan_facts fp{}, fd{};
                  const bool facts = mp->api()->plan_facts && mp->api()->plan_facts(mp->bmodel(), &fp) == 0 &&
                                     md->api()->plan_facts(md->bmodel(), &fd) == 0;
                  check(facts && fp.path == fd.path,
                        "R2-B1 mappable NVFP4+Q8_0: auto keeps plain and DSpark on same path (" + ac.label +
                            ", plain=" + std::to_string(fp.path) + " draft=" + std::to_string(fd.path) +
                            (facts ? "" : ", plan_facts failed") + ")");
                }
                check(first_logits(*mp) == first_logits(*md),
                      "R2-B1 mappable NVFP4+Q8_0: DSpark logits match plain (" + ac.label + ")");
                const auto ptok = fresh_gen(*mp, prompt, 12, false);
                const auto dtok = fresh_gen(*md, prompt, 12, false);
                check(ptok.size() == 12 && dtok == ptok,
                      "R2-B1 mappable NVFP4+Q8_0: DSpark greedy matches plain (" + ac.label + ")");
                const auto psamp = fresh_gen(*mp, prompt, 12, true);
                const auto dsamp = fresh_gen(*md, prompt, 12, true);
                check(psamp.size() == 12 && dsamp == psamp,
                      "R2-B1 mappable NVFP4+Q8_0: DSpark fixed-seed sampled matches plain (" + ac.label + ")");
              }
            }
          }
        }
      }
      }  // experts_fused
      if (run_section("experts_mapped")) {
      // Over the BF16 trunk (the tiny quantized trunks miss this check with every expert on the GPU too, on main
      // as well): BF16 and NVFP4 experts, then packed 8-bit gate|up beside NVFP4 down.
      test_cpu_experts_prompt_split(bf16_gguf, "BF16 trunk");
      test_cpu_experts_calibration_placement(bf16_gguf);
      test_cpu_experts_short_pass(mixed_gguf, "mixed weights");
      test_mapped_experts(dir, spec, prompt);
      test_learned_cache_modes(dir, prompt);
      test_mapped_residency(dir, prompt);
      test_sole_request_placement(dir, spec, prompt);
      test_prompt_end_swaps(dir, spec, prompt);
      test_rewind_unread_rounds(bf16_gguf, prompt);
      test_hybrid_experts(dir, spec, prompt);
      {
        TinySpec experts = spec;
        experts.packed_gate_nvfp4_down = true;
        const auto path = dir / "tiny_inkling2_packed_experts.gguf";
        write_tiny_inkling2(path, experts, false, 2003);
        test_cpu_experts_prompt_split(path, "BF16 trunk, packed gate|up");
      }
      }  // experts_mapped
      if (run_section("layer_major")) {
        test_unresolved_layer_major_limit(dir);
        test_layer_major_prefill(dir, spec);
        test_drafter_parts(dir, spec);
      }
      if (run_section("core")) {
      {
        auto held = [&](RoundMatrixCase round_case, const char* filename, uint64_t* estimated) {
          const auto path = dir / filename;
          write_tiny_inkling2(path, spec, false, 1001, round_case);
          auto e = load_engine(path.string(), "cuda");
          flyx_device_info di{};
          flyx_open_options oo{};
          oo.max_ctx = e->options().max_ctx;
          flyx_load_estimate est{};
          check(e->api()->probe(&di) == 0 &&
                    e->api()->estimate_load(&e->model().desc(), &oo, di.mem_free, di.mem_total, &est) == 0,
                "estimate_load for tiny inkling2 round case");
          *estimated = est.weights_bytes;
          return weight_bytes(*e);
        };
        uint64_t est_exact = 0, est_inexact = 0;
        const uint64_t exact = held(RoundMatrixCase::ExactBf16, "tiny_inkling2_exact_round.gguf", &est_exact);
        const uint64_t inexact = held(RoundMatrixCase::OneLowBit, "tiny_inkling2_inexact_round.gguf", &est_inexact);
        check(exact >= est_exact && inexact >= est_inexact && inexact >= exact &&
                  exact - est_exact == inexact - est_inexact && exact - est_exact < (1ull << 20),
              "tiny inkling2 exact and inexact round matrices match estimate_load (" + std::to_string(exact) + " vs " +
                  std::to_string(est_exact) + ", " + std::to_string(inexact) + " vs " + std::to_string(est_inexact) +
                  ")");
      }
      // A softcap small enough to saturate: cap * tanh(z / cap) is the cap itself for every score well above the
      // cap, and the greedy choice the lowest token id of those, which a screen bounding z apart would have cut.  A
      // softcapped head holds no certified copy: greedy decoding with head_cert on (the default) reads the whole head,
      // in plain rounds and in lookup rounds of several rows, token for token what head_cert=0 gives.
      {
        TinySpec capped = spec;
        capped.softcap = 0.01f;
        const auto path = dir / "tiny_inkling2_saturated_cap.gguf";
        write_tiny_inkling2(path, capped, false, 1001);
        auto whole = load_engine(path.string(), "cuda", {.backend_opts = "head_cert=0"});
        auto cert = load_engine(path.string(), "cuda");
        auto cert_rows = load_engine(path.string(), "cuda", {.speculative = true, .lookup = true, .width = 0});
        const auto want = fresh_gen(*whole, prompt, 32, false);
        // The tie is there: the first token's capped scores have their highest at two or more ids, the lowest chosen.
        int ties = 0, lowest = -1;
        {
          Session s(whole.get());
          std::string err;
          if (!s.init(&err)) throw std::runtime_error(err);
          const auto* api = whole->api();
          flyx_gen_params gp{};
          gp.top_p = 1.f;
          flyx_round_result rr{};
          std::vector<float> z(size_t(whole->model().desc().vocab));
          if (api->prefill(whole->prefill_plan(), s.seq(), prompt.data(), int32_t(prompt.size()), &gp) ||
              api->read(s.seq(), &rr) || api->logits(s.seq(), 0, z.data()))
            throw std::runtime_error(api->last_error());
          const float top = *std::max_element(z.begin(), z.end());
          for (size_t v = 0; v < z.size(); ++v)
            if (z[v] == top && ties++ == 0) lowest = int(v);
        }
        check(ties >= 2 && !want.empty() && want[0] == lowest,
              "saturating softcap: " + std::to_string(ties) + " ids tie at the cap, the lowest (" +
                  std::to_string(lowest) + ") chosen");
        check(weight_bytes(*cert) == weight_bytes(*whole), "a softcapped head holds no certified copy");
        check(same_tokens(fresh_gen(*cert, prompt, 32, false), want),
              "saturating softcap: greedy with head_cert on == the whole head");
        check(same_tokens(fresh_gen(*cert_rows, prompt, 32, false), want),
              "saturating softcap: greedy with head_cert on, lookup rounds of several rows == the whole head");
      }
      // ---- 2. CUDA vs cpu_ref, Gate 2 (fusion=0 == fusion=1), Gate 4 (plain == DSpark), CUDA graphs ----
      auto cu_plain = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32});
      auto cu_unfused = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32, .backend_opts = "fusion=0"});
      auto cu_nographs = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32, .backend_opts = "graphs=0"});
      auto cu_small_chunk = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 8});
      auto cu_dspark = load_engine(bf16_gguf.string(), "cuda",
                                   {.speculative = true,
                                    .prefill_chunk = 32,
                                    .drafter = "dspark",
                                    .drafter_files = {dspark_bf16.string()}});
      auto cu_dspark_unfused = load_engine(bf16_gguf.string(), "cuda",
                                           {.speculative = true,
                                            .prefill_chunk = 32,
                                            .drafter = "dspark",
                                            .drafter_files = {dspark_bf16.string()},
                                            .backend_opts = "fusion=0"});
      check(std::string(cu_dspark->drafter()) == "dspark", "cuda loaded DSpark companion drafter");

      const auto cu_greedy = fresh_gen(*cu_plain, prompt, 24, false);
      // Mapped splits (auto takes the mapped path on this BF16 file): the same bits at every placement, whatever
      // the CPU-path-only options say (expert_cpu_kernels, expert_prefill_min); the CPU path's own arithmetic is
      // bounded by test_fused_rounds instead.
      for (const auto* cap : {"gpu_experts=2,expert_cpu_kernels=0", "gpu_experts=0,expert_cpu_kernels=0",
                              "gpu_experts=2,fusion=0,expert_cpu_kernels=0",
                              "gpu_experts=0,expert_prefill_min=2,expert_cpu_kernels=0"}) {
        auto split = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32, .backend_opts = cap});
        check(same_tokens(fresh_gen(*split, prompt, 24, false), cu_greedy),
              std::string("mapped split matches resident greedy tokens: ") + cap);
      }
      {
        auto e = load_engine(bf16_gguf.string(), "cuda",
                             {.prefill_chunk = 32, .backend_opts = "gpu_experts=2,expert_prefill_min=2"});
        std::string error;
        {
          Session a(e.get()), b(e.get());
          if (!a.init(&error) || !b.init(&error)) throw std::runtime_error(error);
          GenerateRequest request;
          request.prompt = prompt;
          request.max_new_tokens = 24;
          request.ignore_eos = true;
          std::vector<int32_t> result[2];
          auto collect = [&](int index) {
            return [&, index](std::string_view, const int32_t* ids, int count) {
              result[index].insert(result[index].end(), ids, ids + count);
              return true;
            };
          };
          Generation first(&a, request, collect(0)), second(&b, request, collect(1));
          while (!first.done() || !second.done()) {
            if (!first.done()) first.advance(true);
            if (!second.done()) second.advance(true);
          }
          check(result[0] == cu_greedy && result[1] == cu_greedy,
                "interleaved sessions on a mapped split match resident tokens");
          for (auto* session : {&a, &b}) {
            flyx_graph_stats stats{};
            check(e->api()->graph_stats(session->seq(), &stats) == 0 && stats.from_graph > 0 &&
                      stats.held > 0 && stats.held <= stats.room,
                  "split rounds replay split graphs within each session's reservation");
          }
        }
        check(same_tokens(fresh_gen(*e, prompt, 24), cu_greedy), "fresh session after promotion");
      }
      const auto cu_sampled = fresh_gen(*cu_plain, prompt, 24, true);
      check(same_tokens(cu_greedy, ref_greedy), "cuda plain greedy == float64 cpu_ref");
      check(same_tokens(cu_sampled, ref_sampled), "cuda plain sampled+penalties == float64 cpu_ref");
      check(same_tokens(fresh_gen(*cu_unfused, prompt, 24, false), cu_greedy), "Gate 2: cuda fusion=0 == fusion=1");
      check(same_tokens(fresh_gen(*cu_nographs, prompt, 24, false), cu_greedy), "cuda graphs=0 == graphs=1");
      check(same_tokens(fresh_gen(*cu_small_chunk, prompt, 24, false), cu_greedy),
            "cuda prefill_chunk=8 (direct MoE) == prefill_chunk=32 (grouped MoE)");
      check(same_tokens(fresh_gen(*cu_dspark, prompt, 24, false), cu_greedy),
            "Gate 4: cuda DSpark greedy == cuda plain");
      check(same_tokens(fresh_gen(*cu_dspark, prompt, 24, true), cu_sampled),
            "Gate 4: cuda DSpark sampled+penalties == cuda plain");
      check(same_tokens(fresh_gen(*cu_dspark_unfused, prompt, 24, false), cu_greedy),
            "Gate 2+4: cuda DSpark fusion=0 == cuda plain");

      // ---- 2b. Inkling-2 + DFlash2 (GGUF BF16/Q8_0, HF safetensors dir) & DSpark + DFlash2 together ----
      std::printf("Inkling-2 DFlash2 (GGUF BF16/Q8_0, HF safetensors) and DSpark+DFlash2 simultaneously\n");
      {
        auto cu_df_bf16 = load_engine(bf16_gguf.string(), "cuda",
                                      {.speculative = true,
                                       .prefill_chunk = 32,
                                       .drafter = "dflash2",
                                       .drafter_files = {dflash2_bf16.string()}});
        auto cu_df_unfused = load_engine(bf16_gguf.string(), "cuda",
                                         {.speculative = true,
                                          .prefill_chunk = 32,
                                          .drafter = "dflash2",
                                          .drafter_files = {dflash2_bf16.string()},
                                          .backend_opts = "fusion=0"});
        auto cu_df_nographs = load_engine(bf16_gguf.string(), "cuda",
                                          {.speculative = true,
                                           .prefill_chunk = 32,
                                           .drafter = "dflash2",
                                           .drafter_files = {dflash2_bf16.string()},
                                           .backend_opts = "graphs=0"});
        auto cu_df_dir = load_engine(bf16_gguf.string(), "cuda",
                                     {.speculative = true,
                                      .prefill_chunk = 32,
                                      .drafter = "dflash2",
                                      .drafter_files = {dflash2_dir.string()}});
        auto cu_df_q8 = load_engine(mixed_gguf.string(), "cuda",
                                    {.speculative = true,
                                     .prefill_chunk = 32,
                                     .drafter = "dflash2",
                                     .drafter_files = {dflash2_q8.string()}});
        auto cu_mix_plain_df = load_engine(mixed_gguf.string(), "cuda", {.prefill_chunk = 32});
        auto cu_both = load_engine(bf16_gguf.string(), "cuda",
                                   {.speculative = true,
                                    .prefill_chunk = 32,
                                    .drafter = "all",
                                    .drafter_files = {dspark_bf16.string(), dflash2_bf16.string()}});
        check(std::string(cu_df_bf16->drafter()) == "dflash2", "cuda loaded DFlash2 GGUF on Inkling-2");
        check(std::string(cu_df_dir->drafter()) == "dflash2", "cuda loaded DFlash2 HF safetensors on Inkling-2");
        check(cu_both->model().drafters() == 2, "cuda loaded DSpark + DFlash2 simultaneously (--drafter all)");
        check(same_tokens(fresh_gen(*cu_df_bf16, prompt, 24, false), cu_greedy),
              "Gate 4: cuda DFlash2 GGUF greedy == cuda plain");
        check(same_tokens(fresh_gen(*cu_df_bf16, prompt, 24, true), cu_sampled),
              "Gate 4: cuda DFlash2 GGUF sampled+penalties == cuda plain");
        check(same_tokens(fresh_gen(*cu_df_unfused, prompt, 24, false), cu_greedy),
              "Gate 2+4: cuda DFlash2 GGUF fusion=0 == cuda plain");
        check(same_tokens(fresh_gen(*cu_df_nographs, prompt, 24, true), cu_sampled),
              "Gate 4: cuda DFlash2 GGUF graphs=0 sampled == cuda plain");
        check(same_tokens(fresh_gen(*cu_df_dir, prompt, 24, false), cu_greedy),
              "Gate 4: cuda DFlash2 HF safetensors greedy == cuda plain");
        check(same_tokens(fresh_gen(*cu_df_dir, prompt, 24, true), cu_sampled),
              "Gate 4: cuda DFlash2 HF safetensors sampled+penalties == cuda plain");
        const auto mix_g = fresh_gen(*cu_mix_plain_df, prompt, 24, false);
        const auto mix_s = fresh_gen(*cu_mix_plain_df, prompt, 24, true);
        check(same_tokens(fresh_gen(*cu_df_q8, prompt, 24, false), mix_g),
              "Gate 4: cuda mixed-quant Inkling-2 + Q8_0 DFlash2 GGUF greedy == plain");
        check(same_tokens(fresh_gen(*cu_df_q8, prompt, 24, true), mix_s),
              "Gate 4: cuda mixed-quant Inkling-2 + Q8_0 DFlash2 GGUF sampled+penalties == plain");
        check(same_tokens(fresh_gen(*cu_both, prompt, 24, false), cu_greedy),
              "Gate 4: cuda DSpark + DFlash2 (--drafter all) greedy == cuda plain");
        check(same_tokens(fresh_gen(*cu_both, prompt, 24, true), cu_sampled),
              "Gate 4: cuda DSpark + DFlash2 (--drafter all) sampled+penalties == cuda plain");
      }

      // ---- 2c. Tree rounds: an Inkling-2 target verifies chains only ----
      // Relative-position attention scores a round's rows as consecutive positions and its ShortConvs (and the
      // MoE's) fold them in order, with no replay of a fork: of two siblings, the second would read the first.  The
      // backend refuses every tree round (given, and DFlash2's drafted), so that no tree reaches a launch; the engine
      // keeps plain rounds, its drafters' chains and lookup's.
      std::printf("Inkling-2 tree rounds refused (relative-position attention, ShortConv)\n");
      {
        auto e = load_engine(bf16_gguf.string(), "cuda",
                             {.speculative = true,
                              .lookup = true,
                              .prefill_chunk = 32,
                              .width = kChosen,
                              .drafter = "dflash2",
                              .drafter_files = {dflash2_bf16.string()},
                              .draft_trees = true});
        const auto& trees = e->round_trees();
        check(e->tree_widths().empty() && !e->lookup_widths().empty() && e->widths().size() > 1 &&
                  std::find(trees.begin(), trees.end(), true) == trees.end(),
              "with draft trees asked for, the engine lowers DFlash2's chains, lookup's and plain rounds, no tree");
        const auto* api = e->api();
        auto lowers = [&](std::vector<flyx_node> rnd, int k, std::string* why) {
          flyx_program rp{FLYX_PHASE_ROUND, k, k + 1, int32_t(rnd.size()), rnd.data()};
          flyx_plan* plan = nullptr;
          const int rc = api->lower(e->bmodel(), &rp, &plan);
          if (plan) api->plan_free(plan);
          *why = rc != 0 && api->last_error() ? api->last_error() : "";
          return rc == 0;
        };
        // The tree of three given drafts the lookup would send with parents {-1, -1, 0}: drafts 0 and 1 siblings.
        std::string why;
        auto given_tree = e->model().round_program(3, -1, true);
        for (auto& n : given_tree)
          if (n.kind == FLYX_NODE_GIVEN) n.arg1 = FLYX_GIVEN_TREE;
        check(!lowers(given_tree, 3, &why) && why.find("tree rounds on relative-position attention") != std::string::npos,
              "a round verifying a tree of given drafts (siblings) is refused at lower (" + why + ")");
        auto drafted_tree = e->model().round_program(9, 0, false);
        for (auto& n : drafted_tree)
          if (n.kind == FLYX_NODE_DRAFT) n.arg1 = FLYX_DRAFT_TREE;
        check(!lowers(drafted_tree, 9, &why) && why.find("tree rounds on relative-position attention") != std::string::npos,
              "a round verifying DFlash2's drafted tree is refused at lower (" + why + ")");
        check(lowers(e->model().round_program(3, -1, true), 3, &why) && lowers(e->model().round_program(7, 0, false), 7, &why),
              "the same rounds as chains (given drafts, DFlash2's) still lower");
        check(same_tokens(fresh_gen(*e, prompt, 24, false), cu_greedy),
              "Gate 4: DFlash2 + lookup with draft trees asked for (chains only) greedy == cuda plain");
      }

      // ---- 3. Rewind, edited prompt, and SWA ring wraparound checkpoint/restore & snapshot ----
      std::printf("Inkling-2 rewind, edit, and SWA ring wraparound checkpoint/snapshot\n");
      {
        Session s(cu_dspark.get());
        std::string err;
        if (!s.init(&err)) throw std::runtime_error(err);
        auto t0 = run_gen(s, prompt, 24, false);
        check(same_tokens(t0, cu_greedy), "session initial DSpark run");
        // Rewind inside last rounds and continue from prompt + first 12 generated tokens.
        auto cont = prompt;
        cont.insert(cont.end(), cu_greedy.begin(), cu_greedy.begin() + 12);
        auto t1 = run_gen(s, cont, 12, false);
        check(same_tokens(t1, std::vector<int32_t>(cu_greedy.begin() + 12, cu_greedy.end())),
              "session rewind + continuation (ShortConv fold + SWA ring)");
        // Prompt edit.
        auto edit = prompt;
        edit.back() = (edit.back() + 5) % 240;
        check(same_tokens(run_gen(s, edit, 16, false), fresh_gen(*cu_plain, edit, 16, false)),
              "session edited prompt == fresh session");
      }

      // SWA ring wraparound test: max_ctx = 512, prefill_chunk = 32 -> SWA ring = 128 slots (< 544)!
      // Save kept checkpoint at pos 260 (>= kSnapshotWorth = 256), advance past pos 420 (overwriting ALL 128 slots
      // of the live SWA ring past 260 + 128 = 388), save_to(store) while wrapped, then restore checkpoint AND load
      // snapshot into a fresh session -> both must match fresh prefill at pos 261!
      {
        std::vector<int32_t> long_p(420);
        for (int i = 0; i < 420; ++i) long_p[size_t(i)] = 5 + (i * 13) % 240;
        std::vector<int32_t> prefix261(long_p.begin(), long_p.begin() + 261);
        const auto want_from_261 = fresh_gen(*cu_plain, prefix261, 16, false);

        Session s(cu_plain.get());
        std::string err;
        if (!s.init(&err)) throw std::runtime_error(err);
        // Prefill to 260, keep checkpoint at 260 (prefix size 260 >= kSnapshotWorth), decode 4 tokens.
        auto first_out = run_gen(s, prefix261, 4, false, {260}, 260);
        check(same_tokens(first_out, std::vector<int32_t>(want_from_261.begin(), want_from_261.begin() + 4)),
              "SWA ring prefix261 initial run");

        // Advance to pos 420 (> 260 + 128 = 388) so every slot in the 128-slot SWA ring is overwritten.
        // Keep keep_checkpoint = -1 so the kept checkpoint at 260 stays protected!
        (void)run_gen(s, long_p, 4, false, {420}, -1);

        // Save checkpoints to SnapshotStore (includes kept pos 260 while live ring has wrapped to 424!).
        SnapshotStore store(64ull << 20, 64ull << 10);
        std::string why;
        const int saved = s.save_to(store, &why);
        check(saved >= 260, "SnapshotStore save_to after SWA ring wraparound (" + why + ")");

        // Restore checkpoint on the wrapped session and verify output from pos 261!
        auto after_restore = run_gen(s, prefix261, 16, false);
        check(same_tokens(after_restore, want_from_261), "checkpoint restore past SWA ring wraparound == fresh");

        // Load saved snapshot (pos 260) into a brand-new session and verify output from pos 261!
        Session s2(cu_plain.get());
        if (!s2.init(&err)) throw std::runtime_error(err);
        s2.set_store(&store);
        std::string how;
        const int kept = s2.prepare(prefix261, &how, &err);
        check(kept == 260 && how.find("snapshot") != std::string::npos,
              "fresh session prepared pos 260 from snapshot (" + how + ")");
        auto after_snap = run_gen(s2, prefix261, 16, false);
        check(same_tokens(after_snap, want_from_261), "snapshot_load after SWA ring wraparound == fresh");
      }

      // A rewind into a committed round after prefill passes appended past it: the passes move the position on and
      // not the round, so the round is still a rollback source of the recurrent state (ShortConv); the SWA ring
      // (320 manifest slots from kDefaultRingSessionRowsCap=256, window 8) holds the positions the row there reads
      // only while the passes have not gone round it.
      // Within the ring, the rewind is taken and the rounds after it are those of the same rewind without the passes;
      // past it, the rewind is refused (0: the caller restores a checkpoint or prefills again), never a rollback that
      // reads slots overwritten since.
      {
        auto e = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32});
        const auto* api = e->api();
        const int vocab = e->model().desc().vocab;
        flyx_gen_params gp{};
        gp.top_p = 1.f;
        const int P = int(prompt.size());
        std::vector<int32_t> extra(360);
        for (int i = 0; i < 360; ++i) extra[size_t(i)] = 7 + (i * 19) % 230;
        // Prefill the prompt, three plain rounds (from positions P, P + 1 and P + 2), then `appended` tokens in passes
        // of at most 32 and of `appends` calls; then the rewind to P + 2 with another anchor, and 8 rounds.
        auto rewound = [&](int appended, int appends, int* rc) {
          Session s(e.get());
          std::string err;
          if (!s.init(&err)) throw std::runtime_error(err);
          flyx_round_result rr{};
          std::vector<int32_t> got;
          auto round = [&] {
            if (api->launch(e->round_plan(0), s.seq(), &gp) || api->read(s.seq(), &rr))
              throw std::runtime_error(api->last_error());
            got.push_back(rr.tokens[0]);
          };
          if (api->prefill(e->prefill_plan(), s.seq(), prompt.data(), P, &gp) || api->read(s.seq(), &rr))
            throw std::runtime_error(api->last_error());
          got.push_back(rr.tokens[0]);
          for (int i = 0; i < 3; ++i) round();
          for (int a = 0, done = 0; a < appends; ++a)
            for (const int end = appended * (a + 1) / appends; done < end;) {
              const int n = std::min(32, end - done);
              if (api->prefill(e->prefill_plan(), s.seq(), extra.data() + done, n, nullptr))
                throw std::runtime_error(api->last_error());
              done += n;
            }
          const int32_t anchor = (got[2] + 1) % vocab;
          *rc = api->rewind(s.seq(), P + 2, anchor);
          if (*rc != 1) return std::vector<int32_t>{};
          got.clear();
          for (int i = 0; i < 8; ++i) round();
          return got;
        };
        int rc_none = -1, rc_within = -1, rc_past = -1;
        const auto after_none = rewound(0, 1, &rc_none);
        const auto after_within = rewound(8, 1, &rc_within);
        (void)rewound(360, 2, &rc_past);
        check(rc_none == 1 && rc_within == 1 && after_none.size() == 8 && same_tokens(after_within, after_none),
              "a rewind into a round after 8 appended tokens (inside the SWA ring) is taken, its rounds those of the "
              "rewind without them");
        check(rc_past == 0,
              "a rewind into a round after prefill passes went round the SWA ring (360 tokens in two appends) is "
              "refused, not rolled back over overwritten slots (" + std::to_string(rc_past) + ")");

        // The same through sessions, from plain and DSpark rounds: a reply, a long continuation of the conversation
        // in two turns (prefill passes, no rounds of their own past the first token), then the conversation edited
        // back inside the reply: the state the session brings it to (a checkpoint and a prefill, the rewind refused)
        // continues as a fresh prefill of the edited prompt does.
        for (Engine* eng : {cu_plain.get(), cu_dspark.get()}) {
          const std::string tag = eng == cu_dspark.get() ? "DSpark" : "plain";
          Session s(eng);
          std::string err;
          if (!s.init(&err)) throw std::runtime_error(err);
          const auto reply = run_gen(s, prompt, 6, false);
          std::vector<int32_t> convo = prompt;
          convo.insert(convo.end(), reply.begin(), reply.end());
          for (int turn = 0; turn < 2; ++turn) {
            convo.insert(convo.end(), extra.begin() + 180 * turn, extra.begin() + 180 * (turn + 1));
            (void)run_gen(s, convo, 1, false, {int32_t(convo.size())});
          }
          std::vector<int32_t> edit = prompt;
          edit.insert(edit.end(), reply.begin(), reply.begin() + 3);
          edit.push_back((reply[3] + 1) % vocab);
          GenerateResult res;
          const auto got = run_gen(s, edit, 12, false, {}, -1, &res);
          check(same_tokens(got, fresh_gen(*cu_plain, edit, 12, false)),
                tag + ": the conversation edited back into a reply after 360 appended tokens == a fresh prefill (" +
                    std::to_string(res.usage.reused_tokens) + " of " + std::to_string(edit.size()) + " reused)");
        }
      }

      // Multi-sequence concurrent generation on one Engine (exercises launch_batch fallback + independent state).
      {
        std::vector<int32_t> prompt_b(16);
        for (int i = 0; i < 16; ++i) prompt_b[size_t(i)] = 30 + (i * 11) % 200;
        const auto want_a = cu_greedy;
        const auto want_b = fresh_gen(*cu_plain, prompt_b, 16, false);

        Session sa(cu_dspark.get()), sb(cu_dspark.get());
        std::string err;
        if (!sa.init(&err) || !sb.init(&err)) throw std::runtime_error("dual session init: " + err);
        std::vector<int32_t> out_a, out_b;
        GenerateRequest ra, rb;
        ra.prompt = prompt;
        ra.max_new_tokens = 24;
        ra.ignore_eos = true;
        rb.prompt = prompt_b;
        rb.max_new_tokens = 16;
        rb.ignore_eos = true;
        Generation ga(&sa, ra, [&](std::string_view, const int32_t* ids, int cnt) {
          out_a.insert(out_a.end(), ids, ids + cnt);
          return true;
        });
        Generation gb(&sb, rb, [&](std::string_view, const int32_t* ids, int cnt) {
          out_b.insert(out_b.end(), ids, ids + cnt);
          return true;
        });
        const int batch_calls = flyx::test::run_batched_pair(*cu_dspark, ga, gb);
        check(!ga.failed() && !gb.failed() && batch_calls > 0 && same_tokens(out_a, want_a) &&
                  same_tokens(out_b, want_b),
              "dual batched Inkling-2 + DSpark sessions via launch_batch (" + std::to_string(batch_calls) +
                  " paired batches) == fresh");
      }

      // ---- 4. Mixed quantization GGUF with BF16 and F32 sinks/taps, plus Q8 DSpark ----
      std::printf("Inkling-2 mixed-quant target (NVFP4 + MXFP4 + Q2_0 + Q8_0 + BF16/F32 sinks and taps)\n");
      auto ref_mix = load_engine(mixed_gguf.string(), "cpu_ref");
      auto cu_mix = load_engine(mixed_gguf.string(), "cuda", {.prefill_chunk = 32, .backend_opts = "head_cert=0"});
      auto cu_mix_unfused = load_engine(mixed_gguf.string(), "cuda",
                                       {.prefill_chunk = 32, .backend_opts = "fusion=0,head_cert=0"});
      auto cu_mix_dspark = load_engine(mixed_gguf.string(), "cuda",
                                       {.speculative = true,
                                        .prefill_chunk = 32,
                                        .drafter = "dspark",
                                        .drafter_files = {dspark_q8.string()}});
      const auto ref_mix_tok = fresh_gen(*ref_mix, prompt, 16, false);
      const int tf_agree = teacher_forced_matches(*cu_mix, prompt, ref_mix_tok);
      check(tf_agree >= 15, "mixed-quant cuda teacher-forced vs cpu_ref (" + std::to_string(tf_agree) + "/16)");
      std::vector<int32_t> cu_mix_greedy;
      {
        Session fused(cu_mix.get()), generic(cu_mix_unfused.get());
        std::string err;
        if (!fused.init(&err) || !generic.init(&err)) throw std::runtime_error("session init: " + err);
        cu_mix_greedy = run_gen(fused, prompt, 24);
        check(same_tokens(run_gen(generic, prompt, 24), cu_mix_greedy), "mixed-quant Gate 2: fusion=0 == fusion=1");
        std::vector<float> a(spec.vocab_unpadded), b(spec.vocab_unpadded);
        check(cu_mix->api()->logits(fused.seq(), 0, a.data()) == 0 &&
                  cu_mix_unfused->api()->logits(generic.seq(), 0, b.data()) == 0 &&
                  std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
              "mixed-quant Gate 2: identical final round logits with BF16 and F32 sinks and taps");
      }
      const auto cu_mix_sampled = fresh_gen(*cu_mix, prompt, 24, true);
      check(same_tokens(fresh_gen(*cu_mix_dspark, prompt, 24, false), cu_mix_greedy),
            "mixed-quant Gate 4: Q8 DSpark greedy == cuda plain");
      check(same_tokens(fresh_gen(*cu_mix_dspark, prompt, 24, true), cu_mix_sampled),
            "mixed-quant Gate 4: Q8 DSpark sampled+penalties == cuda plain");

      // Also verify exact activations mode (--activations exact: a16h on MXFP4/Q2_0/Q8_0) on CUDA vs cpu_ref + Gate 4.
      auto ref_exact = load_engine(mixed_gguf.string(), "cpu_ref", {.activations = "exact"});
      auto cu_exact = load_engine(mixed_gguf.string(), "cuda", {.prefill_chunk = 32, .activations = "exact"});
      auto cu_exact_dspark = load_engine(mixed_gguf.string(), "cuda",
                                         {.speculative = true,
                                          .prefill_chunk = 32,
                                          .drafter = "dspark",
                                          .drafter_files = {dspark_q8.string()},
                                          .activations = "exact"});
      const auto ref_exact_tok = fresh_gen(*ref_exact, prompt, 16, false);
      const int tf_exact = teacher_forced_matches(*cu_exact, prompt, ref_exact_tok);
      check(tf_exact >= 15,
            "mixed-quant --activations exact (a16h) teacher-forced vs cpu_ref (" + std::to_string(tf_exact) + "/16)");
      const auto cu_exact_sampled = fresh_gen(*cu_exact, prompt, 24, true);
      check(same_tokens(fresh_gen(*cu_exact_dspark, prompt, 24, true), cu_exact_sampled),
            "mixed-quant --activations exact Gate 4: DSpark sampled+penalties == cuda plain");
      }  // core

      // ---- 5. FP8 KV, 2/3-bit StrataFlux, auto switch, host-RAM windowed prefill, and DSpark KV rings ----
      if (run_section("strata")) {
      std::printf("Inkling-2 FP8 KV, StrataFlux (2/3-bit & auto), windowed prefill, and DSpark KV rings\n");
      {
        auto cu_plain_s = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32});
        const auto cu_greedy = fresh_gen(*cu_plain_s, prompt, 24, false);
        const int64_t ram = 256ll << 20;
        const std::string narrow = "strata_denom=8,strata_least=1";
        // 5a. FP8 KV exact: plain == DSpark (greedy & sampled+penalties).
        auto fp8_plain = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32, .kv = FLYX_KV_FP8});
        auto fp8_dspark = load_engine(bf16_gguf.string(), "cuda",
                                      {.speculative = true,
                                       .prefill_chunk = 32,
                                       .kv = FLYX_KV_FP8,
                                       .drafter = "dspark",
                                       .drafter_files = {dspark_bf16.string()}});
        const auto fp8_greedy = fresh_gen(*fp8_plain, prompt, 24, false);
        const auto fp8_sampled = fresh_gen(*fp8_plain, prompt, 24, true);
        check(same_tokens(fresh_gen(*fp8_dspark, prompt, 24, false), fp8_greedy),
              "FP8 KV Gate 4: DSpark greedy == plain");
        check(same_tokens(fresh_gen(*fp8_dspark, prompt, 24, true), fp8_sampled),
              "FP8 KV Gate 4: DSpark sampled+penalties == plain");

        // 5b. StrataFlux with every pair refined reproduces exact binary16 tokens identically.
        auto strata_all = load_engine(bf16_gguf.string(), "cuda",
                                      {.prefill_chunk = 32,
                                       .kv = FLYX_KV_16,
                                       .kv_method = "strata",
                                       .backend_opts = "strata_least=100000"});
        check(same_tokens(fresh_gen(*strata_all, prompt, 24, false), cu_greedy),
              "RelAttn strata:2 all pairs refined == exact binary16");

        // 5c. 2-bit & 3-bit StrataFlux (binary16 and FP8): plain == DSpark, host KV (+ hot cache), host copy streaming.
        for (const char* method : {"strata", "strata:3"}) {
          for (int kv_fmt : {FLYX_KV_16, FLYX_KV_FP8}) {
            const std::string tag = std::string(method) + (kv_fmt == FLYX_KV_FP8 ? " fp8" : " f16");
            auto st_plain = load_engine(bf16_gguf.string(), "cuda",
                                        {.prefill_chunk = 32, .kv = kv_fmt, .kv_method = method, .backend_opts = narrow});
            auto st_dspark = load_engine(bf16_gguf.string(), "cuda",
                                         {.speculative = true,
                                          .prefill_chunk = 32,
                                          .kv = kv_fmt,
                                          .kv_method = method,
                                          .drafter = "dspark",
                                          .drafter_files = {dspark_bf16.string()},
                                          .backend_opts = narrow});
            auto st_host_kv = load_engine(bf16_gguf.string(), "cuda",
                                          {.speculative = true,
                                           .prefill_chunk = 32,
                                           .kv = kv_fmt,
                                           .kv_gpu = 0,
                                           .kv_ram = ram,
                                           .kv_method = method,
                                           .drafter = "dspark",
                                           .drafter_files = {dspark_bf16.string()},
                                           .backend_opts = narrow});
            auto st_host_copy = load_engine(bf16_gguf.string(), "cuda",
                                            {.speculative = true,
                                             .prefill_chunk = 32,
                                             .kv = kv_fmt,
                                             .kv_gpu = 0,
                                             .kv_copy_gpu = 0,
                                             .kv_ram = ram,
                                             .kv_method = method,
                                             .drafter = "dspark",
                                             .drafter_files = {dspark_bf16.string()},
                                             .backend_opts = narrow});
            const auto t_plain = fresh_gen(*st_plain, prompt, 24, false);
            check(same_tokens(fresh_gen(*st_dspark, prompt, 24, false), t_plain),
                  tag + " Gate 4: DSpark == plain");
            check(same_tokens(fresh_gen(*st_host_kv, prompt, 24, false), t_plain),
                  tag + " host KV (+ hot cache) + DSpark == GPU plain");
            check(same_tokens(fresh_gen(*st_host_copy, prompt, 24, false), t_plain),
                  tag + " host KV + host copy streaming + DSpark == GPU plain");
            // Rounds whose rows pass 128 and 256 keys, where a row's first split is shorter than the row's before it
            // (attn_split_range), so that the round's last row is not the one whose split ends last: DSpark's rounds
            // still read every key of every row.  A prompt of 100 tokens, 180 decoded after it.
            std::vector<int32_t> longer;
            for (int i = 0; i < 100; ++i) longer.push_back(10 + (i * 11) % 240);
            const auto t_across = fresh_gen(*st_plain, longer, 180, false);
            check(same_tokens(fresh_gen(*st_dspark, longer, 180, false), t_across) &&
                      same_tokens(fresh_gen(*st_host_kv, longer, 180, false), t_across),
                  tag + " rounds across 128 and 256 keys: DSpark == plain, host KV too");
          }
        }

        // 5d. auto:2 across strata_from switch (default Qwen3.8/Inkling-2 path): exact before switch, DSpark == plain across.
        const int sw = int(prompt.size()) + 10;
        const std::string auto_opts = narrow + ",strata_from=" + std::to_string(sw);
        for (int kv_fmt : {FLYX_KV_16, FLYX_KV_FP8}) {
          const std::string tag = kv_fmt == FLYX_KV_FP8 ? "auto:2 fp8" : "auto:2 f16";
          auto au_plain = load_engine(bf16_gguf.string(), "cuda",
                                      {.prefill_chunk = 32, .kv = kv_fmt, .kv_method = "auto", .backend_opts = auto_opts});
          auto au_dspark = load_engine(bf16_gguf.string(), "cuda",
                                       {.speculative = true,
                                        .prefill_chunk = 32,
                                        .kv = kv_fmt,
                                        .kv_gpu = 0,
                                        .kv_ram = ram,
                                        .kv_method = "auto",
                                        .drafter = "dspark",
                                        .drafter_files = {dspark_bf16.string()},
                                        .backend_opts = auto_opts});
          const auto t_au = fresh_gen(*au_plain, prompt, 24, false);
          const auto& t_exact = kv_fmt == FLYX_KV_FP8 ? fp8_greedy : cu_greedy;
          check(same_tokens(std::vector<int32_t>(t_au.begin(), t_au.begin() + 10),
                            std::vector<int32_t>(t_exact.begin(), t_exact.begin() + 10)),
                tag + " before strata_from switch == exact");
          check(same_tokens(fresh_gen(*au_dspark, prompt, 24, false), t_au),
                tag + " across strata_from switch (host KV + DSpark) == plain");
        }

        // 5e. Windowed prefill staging (RelWindow) + DSpark Full-layer bounded ring (mtp_window=16, max_ctx=512 > 8*16).
        std::vector<int32_t> long_prompt(180);
        for (int i = 0; i < 180; ++i) long_prompt[size_t(i)] = 12 + (i * 17) % 230;
        auto gpu_strata = load_engine(bf16_gguf.string(), "cuda",
                                      {.prefill_chunk = 32,
                                       .kv = FLYX_KV_FP8,
                                       .kv_method = "strata",
                                       .backend_opts = narrow});
        auto win_dspark = load_engine(bf16_gguf.string(), "cuda",
                                      {.speculative = true,
                                       .max_ctx = 512,
                                       .prefill_chunk = 32,
                                       .kv = FLYX_KV_FP8,
                                       .kv_gpu = 0,
                                       .kv_ram = ram,
                                       .kv_method = "strata",
                                       .drafter = "dspark",
                                       .drafter_files = {dspark_bf16.string()},
                                       .backend_opts = narrow + ",stage_window=64,mtp_window=16"});
        const auto want_long = fresh_gen(*gpu_strata, long_prompt, 24, false);
        check(same_tokens(fresh_gen(*win_dspark, long_prompt, 24, false), want_long),
              "RelAttn windowed prefill (stage_window=64) + DSpark Full ring (mtp_window=16) == GPU strata");

        // 5f. seq_limits: a session's own caps on one pass, below the device's 16,384 rows.  Pageable host K/V
        // (pageable_kv=on) reads its layers through a ring of slots, which holds max_rows of a pass beside the recent
        // window; the DSpark Full ring holds a snapshot's window max_snap_lag rows behind a pass end.  A pass of more
        // rows (a plan lowered wider, as a prefill borrow's) is refused, and so is a snapshot asked for further back:
        // never dropped, whose checkpoint would hold the pass end's state.
        auto paged = load_engine(bf16_gguf.string(), "cuda",
                                 {.speculative = true,
                                  .max_ctx = 512,
                                  .prefill_chunk = 32,
                                  .kv = FLYX_KV_FP8,
                                  .kv_gpu = 0,
                                  .kv_ram = ram,
                                  .kv_method = "strata",
                                  .drafter = "dspark",
                                  .drafter_files = {dspark_bf16.string()},
                                  .backend_opts = narrow + ",stage_window=64,mtp_window=16,pageable_kv=on"});
        {
          // A temporary plan (flyx_program::temporary, a borrow's; the load's workspace probe lowers two with no session
          // live): its own row buffers, the shared ones and their width as they were once it is freed.
          const auto* api = paged->api();
          flyx_memory_info m0{}, m1{}, m2{};
          flyx_plan* probe = nullptr;
          const int probe_rows = 4 * paged->prefill_chunk();
          check(api->memory(paged->bmodel(), &m0) == 0 &&
                    plan::lower_prefill(api, paged->bmodel(), paged->model(), probe_rows, &probe, true) == 0 &&
                    api->memory(paged->bmodel(), &m1) == 0 && m1.workspace > m0.workspace,
                "temporary plan: its own buffers, lowered with no session live");
          if (probe) api->plan_free(probe);
          const int got = api->memory(paged->bmodel(), &m2);  // before the message (MSVC builds it first)
          check(got == 0 && m2.workspace == m0.workspace,
                "temporary plan: freed, the shared workspace is as it was (" + std::to_string(m0.workspace) + " -> " +
                    std::to_string(m2.workspace) + " bytes)");
          Session s(paged.get());
          std::string err;
          check(s.init(&err), "seq_limits: Session::init: " + err);
          flyx_seq_limits lim{};
          check(api->seq_limits && api->seq_limits(s.seq(), &lim) == 0, "seq_limits: the CUDA backend reports them");
          const int align = std::max(1, int(api->prefill_align(paged->bmodel())));
          std::printf("seq_limits: max_rows %d, max_snap_lag %d, align %d\n", lim.max_rows, lim.max_snap_lag, align);
          check(lim.max_rows >= paged->prefill_chunk() && lim.max_rows < 400,
                "seq_limits: pageable K/V caps a pass at its ring (" + std::to_string(lim.max_rows) + " rows)");
          check(lim.max_snap_lag >= paged->prefill_chunk() && lim.max_snap_lag < 400,
                "seq_limits: the DSpark ring caps a snapshot's lag (" + std::to_string(lim.max_snap_lag) + " rows)");
          const int over = (lim.max_rows / align + 1) * align;  // aligned, past the session's cap
          flyx_plan* wide = nullptr;
          check(plan::lower_prefill(api, paged->bmodel(), paged->model(), over, &wide, /*temporary=*/true) == 0,
                "seq_limits: a plan " + std::to_string(over) + " rows wide lowers");
          std::vector<int32_t> toks(static_cast<size_t>(over));
          for (int i = 0; i < over; ++i) toks[size_t(i)] = 12 + (i * 29) % 230;
          check(wide && api->prefill(wide, s.seq(), toks.data(), over, nullptr) != 0,
                "seq_limits: a pass past the session's max_rows is refused");
          const int n = std::min(lim.max_rows, (lim.max_snap_lag / align + 2) * align);
          if (align > 1 && n - lim.max_snap_lag > align && api->prefill_snapshot) {
            check(api->prefill_snapshot(s.seq(), 0) == 0 && api->prefill(wide, s.seq(), toks.data(), n, nullptr) != 0 &&
                      std::string(api->last_error()).find("seq_limits") != std::string::npos,
                  "seq_limits: a snapshot asked for " + std::to_string(n) + " rows before the pass end is refused");
            check(api->prefill_snapshot(s.seq(), n / align * align - align) == 0 &&
                      api->prefill(wide, s.seq(), toks.data(), n, nullptr) == 0 && api->checkpoint(s.seq(), 0) >= 0,
                  "seq_limits: one within max_snap_lag is kept");
          } else {
            std::printf("seq_limits: no pass between the lag and the row cap to ask a snapshot in (skipped)\n");
          }
          if (wide) api->plan_free(wide);
        }
      }
      }  // strata

      // ---- 6. DSpark's two-stage draft head: 1-bit copies of the head and of the Markov head pick the candidates ----
      // The tiny models above are too small for the copies (a hidden width and a Markov rank of 128s, 1,025 tokens
      // or more), so their drafts read both heads whole; these take the two-stage path, from bf16 and from packed
      // weights, and draft_head=full reads the heads whole again.
      if (run_section("extended")) {
      std::printf("Inkling-2 DSpark two-stage draft head (1-bit copies of the head and the Markov head)\n");
      {
        TinySpec wide;
        wide.H = 128;
        wide.vocab_padded = 1344;
        wide.vocab_unpadded = 1280;
        const int rank = 128;
        for (const bool packed : {false, true}) {
          const std::string tag = packed ? "Q8_0 heads" : "bf16 heads";
          const auto target = dir / (packed ? "wide_inkling2_mixed.gguf" : "wide_inkling2_bf16.gguf");
          const auto drafter = dir / (packed ? "dspark-wide-q8.gguf" : "dspark-wide-bf16.gguf");
          write_tiny_inkling2(target, wide, packed, packed ? 6006 : 5005);
          write_tiny_dspark(drafter, wide, packed, packed ? 8008 : 7007, rank);
          auto dspark = [&](const std::string& opts) {
            return load_engine(target.string(), "cuda",
                               {.speculative = true,
                                .prefill_chunk = 32,
                                .drafter = "dspark",
                                .drafter_files = {drafter.string()},
                                .backend_opts = opts});
          };
          auto plain = load_engine(target.string(), "cuda", {.prefill_chunk = 32});
          auto pick = dspark(""), pick_unfused = dspark("fusion=0"), pick_nographs = dspark("graphs=0");
          auto full = dspark("draft_head=full");
          const auto greedy = fresh_gen(*plain, prompt, 40, false);
          const auto sampled = fresh_gen(*plain, prompt, 40, true);
          check(same_tokens(fresh_gen(*pick, prompt, 40, false), greedy), tag + ": two-stage DSpark greedy == plain");
          check(same_tokens(fresh_gen(*pick, prompt, 40, true), sampled),
                tag + ": two-stage DSpark sampled+penalties == plain");
          check(same_tokens(fresh_gen(*pick_unfused, prompt, 40, false), greedy),
                tag + ": two-stage DSpark fusion=0 == plain");
          check(same_tokens(fresh_gen(*pick_nographs, prompt, 40, true), sampled),
                tag + ": two-stage DSpark graphs=0 sampled+penalties == plain");
          check(same_tokens(fresh_gen(*full, prompt, 40, false), greedy),
                tag + ": draft_head=full DSpark greedy == plain");
          check(same_tokens(fresh_gen(*full, prompt, 40, true), sampled),
                tag + ": draft_head=full DSpark sampled+penalties == plain");
          // What the default holds for it: the two 1-bit copies (now inside paged drafter_weights slabs), where
          // draft_head=full holds an NVFP4 copy of a bf16 head (larger than both) and no copy of a packed one.
          auto total_draft_bytes = [](Engine& e) -> int64_t {
            int64_t b = int64_t(weight_bytes(e));
            interfaces::ManifestRequest r;
            r.phase = interfaces::ManifestPhase::decode;
            r.round_rows = 1;
            r.context = 64;
            r.speculation = true;
            for (const auto& o : e.build_adjusted_manifest(r).objects)
              if (o.kind == interfaces::ObjectKind::drafter_weights) b += int64_t(o.bytes);
            return b;
          };
          const int64_t held = total_draft_bytes(*pick) - total_draft_bytes(*full);
          const int64_t rows = (wide.vocab_unpadded + 255) / 256 * 256;
          const int64_t copies = rows * (wide.H + rank) / 8 + rows * (wide.H + rank) / 64 * 2;  // signs, group scales
          const int64_t nvfp4_head = int64_t(wide.vocab_unpadded) * (wide.H / 2 + wide.H / 16 + 4);
          const int64_t want_held = copies - (packed ? 0 : nvfp4_head);
          check(held >= want_held && held <= want_held + 1024,
                tag + ": the default holds the head's and the Markov head's 1-bit copies (" + std::to_string(held) +
                    " bytes against draft_head=full, want " + std::to_string(want_held) + ")");
        }
      }
      }  // extended

      // ---- 7. 16-row lookup/adaptive/oracle rounds + Class K prefill width invariance + mapped prefill borrow ----
      if (run_section("wide")) {
      // 16-row (width=15) row-count invariance + adaptive conditional graphs (rounds chosen) + oracle + lookup.
      for (const bool mixed : {false, true}) {
        const std::string tag = mixed ? "mixed-quant" : "bf16";
        const auto& tgt = mixed ? mixed_gguf : bf16_gguf;
        const auto& df = mixed ? dflash2_q8 : dflash2_bf16;
        auto e_plain = load_engine(tgt.string(), "cuda", {.prefill_chunk = 32, .backend_opts = "head_cert=0"});
        const auto want48 = fresh_gen(*e_plain, prompt, 48, false);
        const auto want48_s = fresh_gen(*e_plain, prompt, 48, true);

        // 16-row lookup round (width=15, 14 accepted + 1 rejected) logits vs 1-row plain and fusion=0 vs fusion=1.
        for (const std::string fusion : {"fusion=0", "fusion=1"}) {
          auto e16 = load_engine(tgt.string(), "cuda",
                                 {.speculative = true,
                                  .lookup = true,
                                  .prefill_chunk = 32,
                                  .width = 0,
                                  .backend_opts = "head_cert=0,blocks=packed," + fusion});
          size_t idx15 = SIZE_MAX;
          for (size_t i = 0; i < e16->lookup_widths().size(); ++i)
            if (e16->lookup_widths()[i] == 15) idx15 = i;
          check(idx15 != SIZE_MAX, tag + " (" + fusion + "): has lookup width=15 plan");
          if (idx15 != SIZE_MAX) {
            const int vocab = e16->model().desc().vocab;
            // Collect 1-row reference logits for steps 0..16.
            std::vector<float> ref_logits(17 * size_t(vocab));
            {
              Session sr(e16.get());
              std::string serr;
              if (!sr.init(&serr)) throw std::runtime_error(serr);
              flyx_gen_params gp{};
              gp.top_p = 1.f;
              flyx_round_result rr{};
              const auto* api = e16->api();
              if (api->prefill(e16->prefill_plan(), sr.seq(), prompt.data(), int32_t(prompt.size()), &gp) ||
                  api->read(sr.seq(), &rr))
                throw std::runtime_error(api->last_error());
              for (int step = 0; step < 17; ++step) {
                if (api->launch(e16->round_plan(0), sr.seq(), &gp) || api->read(sr.seq(), &rr))
                  throw std::runtime_error(api->last_error());
                if (api->logits(sr.seq(), 0, ref_logits.data() + size_t(step) * vocab))
                  throw std::runtime_error(api->last_error());
              }
            }
            // Run 16-row lookup round with 14 accepted drafts + 1 wrong, then a 1-row follow-up round.
            Session s16(e16.get());
            std::string serr;
            if (!s16.init(&serr)) throw std::runtime_error(serr);
            flyx_gen_params gp{};
            gp.top_p = 1.f;
            flyx_round_result rr{};
            const auto* api = e16->api();
            if (api->prefill(e16->prefill_plan(), s16.seq(), prompt.data(), int32_t(prompt.size()), &gp) ||
                api->read(s16.seq(), &rr))
              throw std::runtime_error(api->last_error());
            int32_t drafts15[15];
            for (int i = 0; i < 14; ++i) drafts15[i] = want48[size_t(1 + i)];
            drafts15[14] = (want48[15] + 1) % vocab;
            flyx_gen_params gv = gp;
            gv.drafts = drafts15;
            gv.n_drafts = 15;
            gv.drafts_at = int32_t(prompt.size()) + 1;
            if (api->launch(e16->lookup_plan(idx15), s16.seq(), &gv) || api->read(s16.seq(), &rr))
              throw std::runtime_error(api->last_error());
            bool ok16 = rr.n_accepted == 14 && rr.n_tokens == 15 &&
                        std::equal(rr.tokens, rr.tokens + 15, want48.begin() + 1);
            int bad_row = -1;
            float max_diff = 0.f;
            std::vector<float> got(static_cast<size_t>(vocab));
            for (int row = 0; row < 15; ++row) {
              if (api->logits(s16.seq(), row, got.data())) throw std::runtime_error(api->last_error());
              for (int v = 0; v < vocab; ++v) {
                const float d = std::fabs(got[size_t(v)] - ref_logits[size_t(row) * vocab + size_t(v)]);
                if (d > max_diff) {
                  max_diff = d;
                  if (bad_row < 0 && d > 0.f) bad_row = row;
                }
              }
            }
            if (api->launch(e16->round_plan(0), s16.seq(), &gp) || api->read(s16.seq(), &rr))
              throw std::runtime_error(api->last_error());
            const bool next_ok = rr.n_tokens == 1 && rr.tokens[0] == want48[16];
            check(ok16 && next_ok && max_diff == 0.f,
                  tag + " (" + fusion + "): 16-row lookup round (14 accepted) bit-identical to 1-row plain" +
                      (max_diff > 0.f ? " [bad_row=" + std::to_string(bad_row) + " max_diff=" + std::to_string(max_diff) + "]" : ""));
          }
        }

        // Adaptive rounds (the rounds chosen every round, lookup rounds too): a block drafter's whole block and one
        // decision (DFlash2, stop_decide_block); DSpark's backbone once and its Markov head a checkpoint at a time,
        // each step's decision on the device (stop_decide_step: another step, or the verify body of the prefix that
        // pays).  Free, and with the oracle, whose accepted runs make the drafter's rounds pay so that they run and
        // reach the later checkpoints.  (Pinned at a width, 0 included, an engine has no adaptive plan.)
        for (const std::string which : {"dflash2", "dspark"}) {
          const auto& file = which == "dspark" ? (mixed ? dspark_q8 : dspark_bf16) : df;
          const std::string name = which == "dspark" ? "DSpark" : "DFlash2";
          auto e_adapt = load_engine(tgt.string(), "cuda",
                                     {.speculative = true,
                                      .lookup = true,
                                      .prefill_chunk = 32,
                                      .width = kChosen,
                                      .drafter = which,
                                      .drafter_files = {file.string()}});
          check(e_adapt->model().drafters() == 1 && e_adapt->adaptive_plan(0) != nullptr,
                tag + " adaptive " + name + ": the drafter has an adaptive round plan");
          check(same_tokens(fresh_gen(*e_adapt, prompt, 48, false), want48),
                tag + " Gate 4: adaptive " + name + " + lookup greedy == plain");
          check(same_tokens(fresh_gen(*e_adapt, prompt, 48, true), want48_s),
                tag + " Gate 4: adaptive " + name + " + lookup sampled+penalties == plain");
          Session so(e_adapt.get());
          std::string serr;
          if (!so.init(&serr)) throw std::runtime_error(serr);
          std::vector<int32_t> oracle = prompt;
          oracle.insert(oracle.end(), want48.begin(), want48.end());
          if (e_adapt->api()->set_oracle(so.seq(), oracle.data(), int32_t(oracle.size())) != 0)
            throw std::runtime_error(e_adapt->api()->last_error());
          GenerateResult res;
          check(same_tokens(run_gen(so, prompt, 48, false, {}, -1, &res), want48),
                tag + " Gate 4: adaptive " + name + " + oracle (forced accepted runs) greedy == plain");
          // Launched on the adaptive plan, not on a fixed round the engine falls back to (a round launched as the
          // reply ends is counted there and never read, so the count may pass the drafter's rounds read by one or
          // two); and drafts accepted beyond the lookup rounds'.
          const int drafted = res.drafter_rounds.empty() ? 0 : res.drafter_rounds[0];
          check(res.adaptive_rounds > 0 && drafted > 0 && res.usage.accepted_drafts > res.lookup_accepted,
                tag + " adaptive " + name + " + oracle: rounds launched on the adaptive plan (" +
                    std::to_string(res.adaptive_rounds) + "; the drafter's rounds read " + std::to_string(drafted) +
                    ", " + std::to_string(res.usage.accepted_drafts - res.lookup_accepted) + " drafts accepted)");
        }
        // Fixed width=15 DFlash2 + oracle.
        auto e_w15 = load_engine(tgt.string(), "cuda",
                                 {.speculative = true,
                                  .lookup = true,
                                  .prefill_chunk = 32,
                                  .width = 15,
                                  .drafter = "dflash2",
                                  .drafter_files = {df.string()}});
        {
          Session so(e_w15.get());
          std::string serr;
          if (!so.init(&serr)) throw std::runtime_error(serr);
          std::vector<int32_t> oracle = prompt;
          oracle.insert(oracle.end(), want48.begin(), want48.end());
          if (e_w15->api()->set_oracle(so.seq(), oracle.data(), int32_t(oracle.size())) != 0)
            throw std::runtime_error(e_w15->api()->last_error());
          check(same_tokens(run_gen(so, prompt, 48, false), want48),
                tag + " Gate 4: width=15 DFlash2 + oracle (15 accepted/round) greedy == plain");
        }
      }

      // Numerics Contract Class K: prefill pass width invariance (256..prefill_launch_rows)
      // Prefill borrows and wide passes scale up to the opened model's reported prefill launch limit
      // (flyx_backend_abilities::prefill_launch_rows, the widest pass-by-pass pass lower() takes).
      // First verify 256..4096 on a 4300-token prompt (tail 204 > 16) across BF16, mixed-quant F16 KV, and FP8 KV;
      // then verify wide passes up to that limit on a (limit + 204)-token prompt against w=256.
      std::printf("Inkling-2 Class K: prefill width invariance (256..prefill_launch_rows)\n");
      {
        std::vector<int32_t> k_prompt(4300);
        for (size_t i = 0; i < k_prompt.size(); ++i)
          k_prompt[i] = int32_t(10 + (i * 37 + (i / 17) * 13) % 240);

        struct WidthCase {
          const char* tag;
          std::string path;
          int kv;
        };
        const std::vector<WidthCase> cases = {
            {"bf16 f16", bf16_gguf.string(), FLYX_KV_16},
            {"mixed f16", mixed_gguf.string(), FLYX_KV_16},
            {"mixed fp8", mixed_gguf.string(), FLYX_KV_FP8},
        };
        constexpr int kWidths[] = {256, 512, 1024, 2048, 4096};
        int reported_max_rows = 0;

        for (const auto& tc : cases) {
          std::vector<float> ref_prefill_logits(spec.vocab_unpadded);
          std::vector<float> ref_decode_logits(spec.vocab_unpadded);
          std::vector<int32_t> ref_tokens;

          for (const int w : kWidths) {
            auto eng = load_engine(tc.path, "cuda",
                                   {.max_ctx = 5120, .prefill_chunk = w, .kv = tc.kv, .kv_method = "exact"});
            if (!reported_max_rows) {
              flyx_backend_abilities abilities{};
              check(flyx_backend_query_abilities(eng->api(), eng->bmodel(), &abilities) == 0 &&
                        abilities.prefill_launch_rows > 0,
                    "Class K: the backend reports the model's prefill launch limit");
              reported_max_rows = abilities.prefill_launch_rows;
            }
            check(eng->prefill_chunk() == w,
                  std::string("Class K ") + tc.tag + " w=" + std::to_string(w) + ": prefill_chunk honored");

            std::vector<float> prefill_logits(spec.vocab_unpadded);
            std::vector<float> decode_logits(spec.vocab_unpadded);
            std::vector<int32_t> tokens;
            {
              Session s1(eng.get());
              std::string err;
              if (!s1.init(&err)) throw std::runtime_error("session init: " + err);
              (void)run_gen(s1, k_prompt, 1, false);
              if (eng->api()->logits(s1.seq(), 0, prefill_logits.data()) != 0)
                throw std::runtime_error("logits(prefill) failed");
            }
            {
              Session s2(eng.get());
              std::string err;
              if (!s2.init(&err)) throw std::runtime_error("session init: " + err);
              tokens = run_gen(s2, k_prompt, 16, false);
              if (eng->api()->logits(s2.seq(), 0, decode_logits.data()) != 0)
                throw std::runtime_error("logits(decode) failed");
            }

            if (w == kWidths[0]) {
              ref_prefill_logits = std::move(prefill_logits);
              ref_decode_logits = std::move(decode_logits);
              ref_tokens = std::move(tokens);
            } else {
              const std::string label =
                  std::string("Class K ") + tc.tag + " w=" + std::to_string(w) + " vs w=256";
              check(std::memcmp(prefill_logits.data(), ref_prefill_logits.data(),
                                ref_prefill_logits.size() * sizeof(float)) == 0,
                    label + ": bit-identical prefill logits");
              check(same_tokens(tokens, ref_tokens), label + ": identical greedy tokens");
              check(std::memcmp(decode_logits.data(), ref_decode_logits.data(),
                                ref_decode_logits.size() * sizeof(float)) == 0,
                    label + ": bit-identical post-decode logits");
            }
          }

          if (tc.path == mixed_gguf.string() && tc.kv == FLYX_KV_16) {
            auto eng_ds = load_engine(tc.path, "cuda",
                                      {.speculative = true,
                                       .max_ctx = 5120,
                                       .prefill_chunk = 4096,
                                       .kv = tc.kv,
                                       .kv_method = "exact",
                                       .drafter = "dspark",
                                       .drafter_files = {dspark_q8.string()}});
            check(eng_ds->prefill_chunk() == 4096, "Class K mixed f16 DSpark w=4096: prefill_chunk honored");
            check(same_tokens(fresh_gen(*eng_ds, k_prompt, 16, false), ref_tokens),
                  "Class K mixed f16 Gate 4: DSpark w=4096 == plain w=256 (exact)");
          }
        }

        // Wide Class K sweep up to the backend-reported prefill launch limit.
        check(reported_max_rows > 4096,
              "CUDA reports a prefill launch limit past the narrow sweep (got " +
                  std::to_string(reported_max_rows) + ")");
        if (reported_max_rows > 4096) {
          const int max_w = reported_max_rows;
          const int wide_ctx = max_w + 512;
          std::vector<int32_t> long_prompt(size_t(max_w + 204));
          for (size_t i = 0; i < long_prompt.size(); ++i)
            long_prompt[i] = int32_t(10 + (i * 37 + (i / 17) * 13) % 240);
          std::vector<int> wide_widths{256};
          if (max_w >= 8192) wide_widths.push_back(8192);
          if (wide_widths.back() != max_w) wide_widths.push_back(max_w);

          for (const auto& tc : cases) {
            std::vector<float> ref_prefill_logits(spec.vocab_unpadded);
            std::vector<float> ref_decode_logits(spec.vocab_unpadded);
            std::vector<int32_t> ref_tokens;
            for (const int w : wide_widths) {
              auto eng = load_engine(tc.path, "cuda",
                                     {.max_ctx = wide_ctx, .prefill_chunk = w, .kv = tc.kv, .kv_method = "exact"});
              check(eng->prefill_chunk() == w,
                    std::string("Class K wide ") + tc.tag + " w=" + std::to_string(w) + ": prefill_chunk honored");
              std::vector<float> prefill_logits(spec.vocab_unpadded);
              std::vector<float> decode_logits(spec.vocab_unpadded);
              std::vector<int32_t> tokens;
              {
                Session s1(eng.get());
                std::string err;
                if (!s1.init(&err)) throw std::runtime_error("session init: " + err);
                (void)run_gen(s1, long_prompt, 1, false);
                if (eng->api()->logits(s1.seq(), 0, prefill_logits.data()) != 0)
                  throw std::runtime_error("logits(prefill) failed");
              }
              {
                Session s2(eng.get());
                std::string err;
                if (!s2.init(&err)) throw std::runtime_error("session init: " + err);
                tokens = run_gen(s2, long_prompt, 16, false);
                if (eng->api()->logits(s2.seq(), 0, decode_logits.data()) != 0)
                  throw std::runtime_error("logits(decode) failed");
              }
              if (w == wide_widths[0]) {
                ref_prefill_logits = std::move(prefill_logits);
                ref_decode_logits = std::move(decode_logits);
                ref_tokens = std::move(tokens);
              } else {
                const std::string label =
                    std::string("Class K wide ") + tc.tag + " w=" + std::to_string(w) + " vs w=256";
                check(std::memcmp(prefill_logits.data(), ref_prefill_logits.data(),
                                  ref_prefill_logits.size() * sizeof(float)) == 0,
                      label + ": bit-identical prefill logits");
                check(same_tokens(tokens, ref_tokens), label + ": identical greedy tokens");
                check(std::memcmp(decode_logits.data(), ref_decode_logits.data(),
                                  ref_decode_logits.size() * sizeof(float)) == 0,
                      label + ": bit-identical post-decode logits");
              }
            }
            if (tc.path == mixed_gguf.string() && tc.kv == FLYX_KV_16) {
              auto eng_ds = load_engine(tc.path, "cuda",
                                        {.speculative = true,
                                         .max_ctx = wide_ctx,
                                         .prefill_chunk = max_w,
                                         .kv = tc.kv,
                                         .kv_method = "exact",
                                         .drafter = "dspark",
                                         .drafter_files = {dspark_q8.string()}});
              check(eng_ds->prefill_chunk() == max_w,
                    "Class K wide mixed f16 DSpark w=" + std::to_string(max_w) + ": prefill_chunk honored");
              check(same_tokens(fresh_gen(*eng_ds, long_prompt, 16, false), ref_tokens),
                    "Class K wide mixed f16 Gate 4: DSpark w=" + std::to_string(max_w) + " == plain w=256");
              // Exceeding the prefill launch limit must be rejected by lower().
              flyx_plan* bad = nullptr;
              check(flyx::plan::lower_prefill(eng_ds->api(), eng_ds->bmodel(), eng_ds->model(), max_w + 1, &bad) != 0 &&
                        bad == nullptr,
                    "lower_prefill(prefill_launch_rows + 1) rejected");

              // Temporary wide prefill plan lowered while a narrow session is live: allocates plan-owned
              // borrow buffers without disturbing base workspace, runs on the narrow session (including SWA ring
              // chunking and >rows_cap token staging), produces bit-identical output, and returns workspace on free.
              auto eng_narrow = load_engine(tc.path, "cuda",
                                            {.max_ctx = wide_ctx, .prefill_chunk = 256, .kv = tc.kv, .kv_method = "exact"});
              std::string sess_err;
              Session s(eng_narrow.get());
              check(s.init(&sess_err), "borrow workspace: init narrow session: " + sess_err);
              flyx_memory_info mi_base{}, mi_borrow{}, mi_after{};
              check(eng_narrow->api()->memory(eng_narrow->bmodel(), &mi_base) == 0, "borrow workspace: base memory()");
              const int borrow_w = 4096;
              flyx_plan* borrow_plan = nullptr;
              check(flyx::plan::lower_prefill(eng_narrow->api(), eng_narrow->bmodel(), eng_narrow->model(), borrow_w,
                                              &borrow_plan, /*temporary=*/true) == 0 &&
                        borrow_plan != nullptr,
                    "borrow workspace: lower temporary wide plan");
              check(eng_narrow->api()->memory(eng_narrow->bmodel(), &mi_borrow) == 0 &&
                        mi_borrow.workspace > mi_base.workspace,
                    "borrow workspace: workspace grows while borrow plan is live");
              const int n_tok = int(long_prompt.size());
              for (int pos = 0; pos < n_tok;) {
                const int cnt = std::min(borrow_w, n_tok - pos);
                const bool last = pos + cnt == n_tok;
                flyx_gen_params gp{};
                gp.temperature = 0.0f;
                gp.seed = 1;
                check(eng_narrow->api()->prefill(borrow_plan, s.seq(), long_prompt.data() + pos, cnt,
                                                 last ? &gp : nullptr) == 0,
                      "borrow workspace: wide prefill on narrow session");
                pos += cnt;
              }
              flyx_round_result rr{};
              check(eng_narrow->api()->read(s.seq(), &rr) == 0, "borrow workspace: read");
              std::vector<float> borrow_logits(spec.vocab_unpadded);
              check(eng_narrow->api()->logits(s.seq(), 0, borrow_logits.data()) == 0, "borrow workspace: logits");
              eng_narrow->api()->plan_free(borrow_plan);
              check(eng_narrow->api()->memory(eng_narrow->bmodel(), &mi_after) == 0 &&
                        mi_after.workspace == mi_base.workspace,
                    "borrow workspace: workspace restored after plan_free");
              check(std::memcmp(borrow_logits.data(), ref_prefill_logits.data(),
                                ref_prefill_logits.size() * sizeof(float)) == 0,
                    "borrow workspace: bit-identical prefill logits vs w=256");
              check(rr.tokens[0] == ref_tokens[0], "borrow workspace: identical first token vs w=256");
            }
          }
        }

        // Real CUDA mapped-expert prefill borrow round-trip: move to 8 resident experts, borrow 8 -> 4, lower temporary
        // 4096-row prefill plan, run 4300-token prefill, free wide plan, cross request_boundary(2), return 4 -> 8,
        // decode 16 tokens; verify bit-identical prefill/decode logits, tokens, and exact weight+workspace restoration.
        {
          const auto mapped_path = dir / "tiny_inkling2_mapped.gguf";
          if (!std::filesystem::exists(mapped_path)) {
            TinySpec wide = spec;
            wide.H = 256;
            wide.inter = 512;
            wide.n_experts = 8;
            write_tiny_inkling2(mapped_path, wide, false, 2004);
          }
          const std::string mapped_opts = "head_cert=0,blocks=packed,expert_profile=0,gpu_experts=4,expert_adapt=1";
          auto eng_ref = load_engine(mapped_path.string(), "cuda",
                                     {.max_ctx = 5120, .prefill_chunk = 256, .kv = FLYX_KV_16,
                                      .kv_method = "exact", .backend_opts = mapped_opts});
          std::vector<float> ref_p_logits(spec.vocab_unpadded), ref_d_logits(spec.vocab_unpadded);
          std::vector<int32_t> ref_tok;
          {
            Session sr(eng_ref.get());
            std::string err;
            if (!sr.init(&err)) throw std::runtime_error("mapped borrow ref init: " + err);
            (void)run_gen(sr, k_prompt, 1, false);
            check(eng_ref->api()->logits(sr.seq(), 0, ref_p_logits.data()) == 0, "mapped borrow ref: prefill logits");
          }
          {
            Session sr(eng_ref.get());
            std::string err;
            if (!sr.init(&err)) throw std::runtime_error("mapped borrow ref decode init: " + err);
            ref_tok = run_gen(sr, k_prompt, 16, false);
          }
          {
            Session sr(eng_ref.get());
            std::string err;
            if (!sr.init(&err)) throw std::runtime_error("mapped borrow ref logits init: " + err);
            const auto* api_r = eng_ref->api();
            api_r->request_boundary(sr.seq(), 1);
            const int n_tok = int(k_prompt.size());
            flyx_gen_params gp{};
            gp.top_p = 1.0f;
            for (int pos = 0; pos < n_tok;) {
              const int cnt = std::min(256, n_tok - pos);
              const bool last = pos + cnt == n_tok;
              check(api_r->prefill(eng_ref->prefill_plan(), sr.seq(), k_prompt.data() + pos, cnt,
                                   last ? &gp : nullptr) == 0,
                    "mapped borrow ref: w=256 prefill pass");
              pos += cnt;
            }
            flyx_round_result rr{};
            check(api_r->read(sr.seq(), &rr) == 0, "mapped borrow ref: read first token");
            for (int i = 1; i < 16; ++i)
              check(api_r->launch(eng_ref->round_plan(0), sr.seq(), &gp) == 0 && api_r->read(sr.seq(), &rr) == 0,
                    "mapped borrow ref: decode round");
            check(api_r->logits(sr.seq(), 0, ref_d_logits.data()) == 0, "mapped borrow ref: decode logits");
            api_r->request_boundary(sr.seq(), 0);
          }

          const auto* api = eng_ref->api();
          flyx_residency_cost c_seed{}, c_borrow{}, c_ret{};
          check(api->set_expert_residency(eng_ref->bmodel(), 8, &c_seed) == 0 && c_seed.pages > 0,
                "mapped borrow: seed 8 resident experts");
          Session sl(eng_ref.get());
          std::string err;
          check(sl.init(&err), "mapped borrow: init session: " + err);
          flyx_memory_info m0{}, m_borrowed{}, m_wide{}, m_end{};
          check(api->memory(eng_ref->bmodel(), &m0) == 0, "mapped borrow: initial memory()");
          check(api->set_expert_residency(eng_ref->bmodel(), 4, &c_borrow) == 0 && c_borrow.pages > 0,
                "mapped borrow: borrow experts 8 -> 4");
          check(api->memory(eng_ref->bmodel(), &m_borrowed) == 0 && m_borrowed.weights < m0.weights,
                "mapped borrow: weight bytes decreased after borrow");
          flyx_plan* wide_plan = nullptr;
          check(flyx::plan::lower_prefill(api, eng_ref->bmodel(), eng_ref->model(), 4096, &wide_plan, true) == 0 &&
                    wide_plan != nullptr,
                "mapped borrow: lower 4096-row temporary prefill plan");
          check(api->memory(eng_ref->bmodel(), &m_wide) == 0 && m_wide.workspace > m0.workspace,
                "mapped borrow: workspace grew for wide plan");
          api->request_boundary(sl.seq(), 1);
          const int n_tok = int(k_prompt.size());
          for (int pos = 0; pos < n_tok;) {
            const int cnt = std::min(4096, n_tok - pos);
            const bool last = pos + cnt == n_tok;
            flyx_gen_params gp{};
            gp.top_p = 1.0f;
            check(api->prefill(wide_plan, sl.seq(), k_prompt.data() + pos, cnt, last ? &gp : nullptr) == 0,
                  "mapped borrow: wide prefill pass");
            pos += cnt;
          }
          flyx_round_result rr{};
          check(api->read(sl.seq(), &rr) == 0, "mapped borrow: read first token");
          std::vector<float> borrow_p_logits(spec.vocab_unpadded);
          check(api->logits(sl.seq(), 0, borrow_p_logits.data()) == 0, "mapped borrow: prefill logits");
          api->plan_free(wide_plan);
          api->request_boundary(sl.seq(), 2);
          check(api->set_expert_residency(eng_ref->bmodel(), 8, &c_ret) == 0 && c_ret.pages == c_borrow.pages,
                "mapped borrow: return experts 4 -> 8 at request_boundary(2)");
          std::vector<int32_t> borrow_tok{rr.tokens[0]};
          flyx_gen_params gp{};
          gp.top_p = 1.0f;
          for (int i = 1; i < 16; ++i) {
            check(api->launch(eng_ref->round_plan(0), sl.seq(), &gp) == 0 && api->read(sl.seq(), &rr) == 0,
                  "mapped borrow: decode round after return");
            borrow_tok.push_back(rr.tokens[0]);
          }
          std::vector<float> borrow_d_logits(spec.vocab_unpadded);
          check(api->logits(sl.seq(), 0, borrow_d_logits.data()) == 0, "mapped borrow: decode logits");
          api->request_boundary(sl.seq(), 0);
          check(api->memory(eng_ref->bmodel(), &m_end) == 0 && m_end.weights == m0.weights &&
                    m_end.workspace == m0.workspace,
                "mapped borrow: exact weight and workspace bytes restored");
          check(std::memcmp(borrow_p_logits.data(), ref_p_logits.data(), ref_p_logits.size() * sizeof(float)) == 0,
                "mapped borrow: bit-identical prefill logits vs w=256");
          check(same_tokens(borrow_tok, ref_tok), "mapped borrow: identical 16 greedy tokens vs w=256");
          check(std::memcmp(borrow_d_logits.data(), ref_d_logits.data(), ref_d_logits.size() * sizeof(float)) == 0,
                "mapped borrow: bit-identical post-decode logits vs w=256");
        }
      }
      }  // wide
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
  }
  return flyx::test::finish("inkling2_test (" + backend + (section.empty() ? "" : ":" + section) + ")");
}
