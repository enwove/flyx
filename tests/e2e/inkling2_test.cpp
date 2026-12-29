// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// End-to-end verification of Inkling-2 (`inkling2_loop`) and its DSpark companion drafter (`dspark`)
// on self-contained synthetic GGUF models (no PyTorch/assets dependency):
//   * Looped core (prelude + 3-pass core + postlude), AttnRes, cross-pass loop gates, ShortConv (static + dynamic),
//     relative-position-bias attention (SWA ring + Global log-scaled), padded->unpadded vocab + softcap,
//     sparse MoE (SiTU, 3D NVFP4 with per-expert .scale, MXFP4, Q2_0, Q8_0, BF16), and BF16/F32/Q8_0 sinks and taps.
//   * Gate 2: fusion=0 == fusion=1 bit-identical.
//   * Gate 3: CUDA == float64 cpu_ref (greedy, seeded sampling with penalties, prefill chunking, rewind, edit).
//   * Gate 4: Plain == DSpark speculative decoding (greedy & seeded sampling with penalties), CUDA graphs on/off,
//     its drafts from both heads read whole and from their 1-bit copies (the two-stage draft head).
//   * SWA ring wraparound: checkpoint/restore and snapshot_save/snapshot_load past ring capacity.
//   * Rounds of several sequences (`launch_batch`): every sequence what it gets alone, plain decoding, DSpark's and
//     lookup rounds in one round, through the scheduler too; Inkling-2 chat template / format / grammar.
//   * --lora: an adapter as Tinker saves one (relative attention, routed experts, head) against the model with it
//     merged, CUDA against cpu_ref, at every expert placement, fused or not, drafted or not; each of its parts
//     alone, on wide rounds, with the far key tiles and the loop controllers of prompt passes, and no round shared.
#include <algorithm>
#include <atomic>
#include <cctype>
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
#include "core/interfaces/op_sizing.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/exec/plans.h"
#include "core/plan/plans.h"
#include "core/render/chat.h"
#include "core/session/store.h"
#include "flyx/backend_abi.h"
#include "models/inkling2/inkling2.h"
#include "tests/common/placement_plan.h"
#include "tests/common/unified_pass.h"
#include "nlohmann/json.hpp"
#include "tests/common/batched_pair.h"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"
#include "tests/common/decode_home.h"
#include "tests/common/shared_rounds.h"
#include "tests/common/stderr_capture.h"
#include "tests/e2e/e2e_common.h"

using namespace flyx;
using flyx::ops::bf16_bits;
using flyx::test::same_tokens;
using json = nlohmann::json;

namespace {

inline uint16_t f32_to_bf16(float x) { return bf16_bits(x); }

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
  bool q8_attn = false;  // every attention projection, the sink and a global layer's taps Q8_0 (a mixed-quant file's)
  // With q8_attn: q, gate, rel and the sink in Q2_0 (8-bit inputs, not the per-row INT8 GEMM's Q8_0) beside k, v and
  // out in Q8_0, so that a sliding-window block's q rows are staged in 8 bits where k's and v's GEMMs take float32 ones
  bool q2_q = false;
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
    const uint32_t companion_dt = c.q8_attn ? kGgmlQ8_0 : mixed_quant && i % 3 != 1 ? kGgmlBF16 : kGgmlF32;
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
                             : c.q8_attn   ? kGgmlQ8_0
                             : mixed_quant ? (i % 3 == 0 ? kGgmlQ8_0 : i % 3 == 1 ? kGgmlMXFP4 : kGgmlQ2_0)
                                           : kGgmlBF16;
    const uint32_t q_dt = c.q2_q ? kGgmlQ2_0 : attn_dt;
    add_mat(b + "attn_q.weight", q_dim, c.H, q_dt);
    add_mat(b + "attn_k.weight", kv_dim, c.H, attn_dt);
    add_mat(b + "attn_v.weight", kv_dim, c.H, attn_dt);
    add_mat(b + "attn_output.weight", c.H, q_dim, attn_dt);
    add_mat(b + "attn_gate.weight", q_dim, c.H, q_dt);
    add_mat(b + "attn_rel.weight", c.d_rel * c.nh, c.H, q_dt);
    add_vec(b + "attn_rel_bias.weight", {uint64_t(extent), uint64_t(c.d_rel)}, 0.f, 0.2f);
    add_vec(b + "attn_q_clip.weight", {uint64_t(c.nh), uint64_t(c.hd)}, 1.f, 0.1f);
    add_vec(b + "attn_rel_clip.weight", {uint64_t(c.nh), uint64_t(c.d_rel)}, 1.f, 0.1f);
    add_mat(b + "attn_sink_proj.weight", c.nh, c.H, c.q2_q ? kGgmlQ2_0 : companion_dt, 0.1f);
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
  std::string projector{};
  std::string vision_quant = "exact", vision_device = "disk";
  bool draft_trees = false;  // EngineOptions::draft_trees: the drafters' trees beside their chains
  int verbose = 0;           // EngineOptions::verbose: the backend's own report on stderr
  std::string lora{};        // EngineOptions::lora_file: a PEFT adapter's directory (--lora)
  std::string plan_file{};
  int decode_experts = -1;  // EngineOptions::decode_experts: the experts a layer keeps on the device (-1: the planner's)
  bool decode_stream_all = false;  // EngineOptions::decode_stream + decode_stream_all (no global env mutation)
};

// A load's options.  FLYX_TEST_CUDA_OPTIONS: options every CUDA load of a run takes before its own (ctest's
// inkling2_cuda_<section> and inkling2_cuda_no_pdl: the whole file with programmatic dependent launch on, in its
// sections, and off).  FLYX_BACKEND_OPTIONS would reach the float64 backend's loads too, which take none of CUDA's
// options.
EngineOptions engine_options(const std::string& backend, const LoadOpts& o) {
  EngineOptions eo;
  eo.backend = backend;
  eo.backend_options = o.backend_opts;
  if (backend == "cuda")
    if (const std::string run = os::getenv_str("FLYX_TEST_CUDA_OPTIONS"); !run.empty())
      eo.backend_options = eo.backend_options.empty() ? run : run + "," + eo.backend_options;
  eo.resource_plan_file = o.plan_file;
  eo.decode_experts = o.decode_experts;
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
  if (o.decode_stream_all) {
    eo.decode_stream = true;
    eo.decode_stream_all = true;
  }
  return eo;
}

std::unique_ptr<Engine> load_engine(const std::string& path, const std::string& backend, const LoadOpts& o = {}) {
  auto e = std::make_unique<Engine>();
  std::string err;
  if (!e->load(path, engine_options(backend, o), &err)) throw std::runtime_error("load(" + backend + "): " + err);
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
    // Its relative-position attention and ShortConvs read a round's rows in order: chains only, DSpark's included
    if (speculative)
      check(!engine->model().draft_trees_by_default(),
            "Inkling-2 with DSpark: no trees by default (its layers read a round's rows in order)");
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

// Where two checkpoints' bytes (checkpoint_bytes) differ, for a failed check's message: how many of the bytes both
// hold, the first and the last of them, the runs they lie in (bytes fewer than kRunGap apart in one run: a cache's rows
// in one, its K plane's and its V plane's apart; the first kMostRuns runs), and whether the sizes differ; empty where
// the bytes are equal.
std::string bytes_differ(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  constexpr size_t kRunGap = 64, kMostRuns = 6;
  if (a == b) return {};
  const size_t common = std::min(a.size(), b.size());
  size_t n = 0, first = common, last = 0;
  std::vector<std::pair<size_t, size_t>> runs;  // [first, last] of each
  for (size_t i = 0; i < common; ++i) {
    if (a[i] == b[i]) continue;
    first = std::min(first, i), last = i, ++n;
    if (!runs.empty() && i - runs.back().second < kRunGap) runs.back().second = i;
    else runs.emplace_back(i, i);
  }
  std::string in;
  for (size_t r = 0; r < runs.size() && r < kMostRuns; ++r)
    in += (r ? ", " : " (in ") + std::to_string(runs[r].first) + "-" + std::to_string(runs[r].second);
  if (runs.size() > kMostRuns) in += " and " + std::to_string(runs.size() - kMostRuns) + " more runs";
  if (!in.empty()) in += ")";
  return "; " + std::to_string(n) + " bytes differ" +
         (n ? ", from byte " + std::to_string(first) + " to " + std::to_string(last) + in : std::string()) +
         (a.size() != b.size() ? ", and the sizes" : "");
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
// prompt is checked against a fresh session: where it resumes, its tokens and its checkpoint's snapshot bytes.  At
// such a width a fresh prefill's passes are all longer than a round's rows (plan::FreshPasses) but where a boundary
// leaves 16 rows or fewer after it, so each tail here starts at one.
//   * A 266-token prompt with a boundary at 256 (its last pass [256, 266) a round), a 2-token reply, then 270 tokens
//     with that boundary that leave the reply at once (prefilled only: the rollback to 266 leaves the reply's round
//     a rollback source there): a fresh prefill of 270 computes [256, 270) as one round too, so the state is
//     continued, and its tail still starts at 256.  Then 356 tokens without it resume at 256, not at 266: those 270
//     and 86 more, 356 that leave them at 266 (inside the tail, where the rollback source is), and, after 270 others
//     that leave them at 266 and are continued there (the tail then [256, 266), then [256, 270) again), those and 86
//     more.  The same after a 230-token reply: the 270 tokens restore the checkpoint at 266 (one ending a tail,
//     through the general restore).
//   * A boundary's checkpoint at 280, then 420 tokens leaving it at 285: the passes from 280 end in one longer than
//     a round's rows, as a fresh prefill's do ([384, 420)).
//   * A stored 384-token snapshot loaded into a fresh session and prefilled to 385 (one row): 385 is not stored, and
//     480 tokens load 384 again.
//   * A round tail [256, 266) after a 2-token reply, then 500 tokens leaving the reply, with a stored snapshot of
//     their first 384: they load it, past the tail.
//   * A boundary in the longer request: 394 tokens with a boundary at 384 (their last pass [384, 394) a round), then
//     398 with a boundary at 320 instead (a fresh prefill's last pass [320, 398), longer than a round's rows):
//     resuming at 384 would leave 14 rows to a round, so they start over, as an identically cut fresh prefill; 398
//     with the boundary at 384 continue at 394.  The same where a stored 398-token snapshot with its head fails to
//     load beside a whole one of 384.
//   * On `small`, an engine of 32-row passes: a round tail [276, 281) after boundaries at 256 and 276, then 309
//     tokens (33 rows from 276 have no passes of 17 to 32 rows: they restart at 256) and 341 (65 rows from 276: 31,
//     17 and 17).  And a last pass starting inside an image's span: 132 tokens with a boundary at 99 and the image
//     [120, 132), whose 33 rows from the boundary have no such passes either (a pass [99, 131) and the round
//     [131, 132)), where no checkpoint can be; 300 tokens with the same image resume at the boundary.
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
      const auto said = ask(*warm, first(266), reply, {256, 266}, -1);
      std::vector<int32_t> b = first(266);
      b.push_back(said.at(0) == 30 ? 31 : 30);  // leaves the reply at its first token
      b.insert(b.end(), whole.begin() + 267, whole.begin() + 270);
      GenerateResult res;
      ask(*warm, b, -1, {256, 270}, -1, nullptr, &res);
      check(res.usage.reused_tokens == 266, what + ": 270 tokens a fresh prefill computes [256, 270) of in one "
                                                   "round's pass keep the 266 (" + res.reuse + ", " + tag + ")");
      std::vector<int32_t> c = first(266);
      c.push_back(b[266] == 40 ? 41 : 40);  // leaves b at 266
      if (then == 0) {
        c = b;
      } else if (then == 2) {
        c.insert(c.end(), whole.begin() + 267, whole.begin() + 270);
        ask(*warm, c, -1, {256, 270}, -1, nullptr, &res);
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
    const auto said = ask(*warm, first(266), 2, {256, 266}, -1);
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
    ask(*cut, first(394), -1, {384, 394}, -1);
    ask(*plain, first(394), -1, {384, 394}, -1);
    longer(*cut, first(398), 0, "a round tail [384, 394), then a boundary at 320", nullptr, {320, 398});
    GenerateResult without;
    const auto got = ask(*plain, first(398), out, {384, 398}, -1, nullptr, &without);
    auto cold = session();
    check(without.usage.reused_tokens == 394 && same_tokens(got, ask(*cold, first(398), out, {384, 398}, -1)),
          "398 tokens with the boundary at 384 continue at 394, as a fresh prefill computes [384, 398) (" +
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
    ask(*cut, first(394), -1, {384, 394}, -1);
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
    // 132 tokens, a boundary at 99, an image [120, 132): the 33 rows from the boundary run as [99, 131) and a round
    // [131, 132), from inside the image, where no checkpoint can be.  300 tokens with the same image resume at 99.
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
    auto warm = session_on(*small), cold = session_on(*small);
    ask(*warm, first(132), -1, {99, 132}, -1, &m);
    const auto p = first(300);
    GenerateResult res;
    const auto got = ask(*warm, p, out, {299}, 299, &m, &res);
    const auto want = ask(*cold, p, out, {299}, 299, &m);
    check(res.usage.reused_tokens == 99 && same_tokens(got, want) &&
              checkpoint_bytes(*warm, p, 299, &m.spans) == checkpoint_bytes(*cold, p, 299, &m.spans),
          "passes of 32 rows: a round tail starting inside an image's span, then 300 tokens with the image resume at "
          "the boundary before it, with a fresh prefill's tokens and state (" + res.reuse + ", " + tag + ")");
  }
}

// `prompt` into s's sequence in passes of `rows` at most, the last one choosing the first token by g: that pass's rows.
int prefill_in_passes(Engine& e, Session& s, const std::vector<int32_t>& prompt, int rows, const flyx_gen_params& g) {
  const auto* api = e.api();
  const int count = int(prompt.size());
  int last = 0;
  for (int done = 0; done < count; done += last) {
    last = std::min(rows, count - done);
    if (api->prefill(e.prefill_plan(), s.seq(), prompt.data() + done, last, done + last == count ? &g : nullptr))
      throw std::runtime_error(api->last_error());
  }
  return last;
}

// The logits of n greedy plain rounds after the prompt, on the CUDA backend under these options (lora: with that
// adapter's directory; chunk: the engine's prompt chunk, the prompt in passes of it; max_ctx: the engine's context).
std::vector<float> round_logits(const std::filesystem::path& path, const std::string& opts,
                                const std::vector<int32_t>& prompt, int n, const std::string& lora = "",
                                int chunk = 32, int max_ctx = 512) {
  auto e = load_engine(path.string(), "cuda",
                       {.max_ctx = max_ctx, .prefill_chunk = chunk, .backend_opts = opts, .lora = lora});
  Session s(e.get());
  std::string err;
  if (!s.init(&err)) throw std::runtime_error("session init: " + err);
  if (!test::publish_session_decode_home(s, &err)) throw std::runtime_error(err);
  const auto* api = e->api();
  const int vocab = e->model().desc().vocab;
  flyx_gen_params plain{};
  plain.top_p = 1.f;
  flyx_round_result r{};
  prefill_in_passes(*e, s, prompt, chunk, plain);
  if (api->read(s.seq(), &r)) throw std::runtime_error(api->last_error());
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
  const int prefix = int(prompt.size());
  for (const bool host : {false, true}) {
    json rules = json::array();
    if (host) rules.push_back({{"kind", "expert_group"}, {"keep", "host_read"}});
    test::PlacementPlan plan(prefix, rules);
    for (const std::string fusion : {"fusion=0", "fusion=1"}) {
      auto e = load_engine(path.string(), "cuda", {.speculative = true, .lookup = true, .prefill_chunk = prefix,
                           .backend_opts = "blocks=packed," + extra + fusion, .plan_file = plan.path()});
      if (e->lookup_widths().empty() || e->lookup_widths().front() != 3 || e->widths().front() != 0)
        throw std::runtime_error("missing plain or three-draft test plan");
      const int vocab = e->model().desc().vocab;
      if (want.empty()) want = fresh_gen(*e, prompt, 5);
      if (want.size() != 5) throw std::runtime_error("missing reference continuation");

      Session s(e.get());
      std::string err;
      if (!s.init(&err)) throw std::runtime_error("session init: " + err);
      const auto* api = e->api();
      flyx_gen_params plain{};
      plain.top_p = 1.f;
      flyx_round_result r{};
      {
        std::lock_guard<std::recursive_mutex> rlock(e->resource_plan_mu());
        flyx_plan* pass = test::publish_unified_pass(*e, s, 0, prefix, "inkling2 fused rounds prompt");
        if (api->prefill(pass, s.seq(), prompt.data(), prefix, &plain)) throw std::runtime_error(api->last_error());
      }
      if (api->read(s.seq(), &r)) throw std::runtime_error(api->last_error());
      if (!test::publish_session_decode_home(s, &err)) throw std::runtime_error(err);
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
      if (fusion == "fusion=0") generic_logits = logits;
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
      const double limit = host && extra.find("expert_hybrid=1") != std::string::npos ? cpu_kl_limit : kl_limit;
      check(same_top1, model + ": every row matches resident top-1 (" + fusion + ")");
      if (exact)
        check(logits == resident_logits, model + ": every row's logits the resident ones bit for bit (" + extra + fusion +
                                             ")");
      else
        check(worst_kl <= limit, model + ": maximum KL " + std::to_string(worst_kl) + " against resident, at most " +
                                     std::to_string(limit) + " (" + fusion + ")");
    }
  }
}

// Backend option round_wide=32 (a wide round's packed GEMMs in launches of 32 rows) where the build has it: a release
// build compiles the kernel of such a launch into the code of an architecture where a GPU table that this code runs
// names blocks_round_wide (tables::bucket_runs) and refuses the option for other loaded code, naming the option, its
// value and what the build lacks.  The wide rounds' run asks once, with the load a user would make
// (ask_round_wide_32: any other failure of that load is the test's); where the build refuses, the refusal is held to
// that wording and every case whose options name round_wide=32 is passed over, saying why (passed_over).
std::string g_round_wide_32_refused;  // the load's refusal; empty: the build takes the option, or was not asked

void ask_round_wide_32(const std::string& model) {
  try {
    load_engine(model, "cuda", {.backend_opts = "round_wide=32"});
  } catch (const std::runtime_error& err) {
    g_round_wide_32_refused = err.what();
    if (g_round_wide_32_refused.find("round_wide=32") == std::string::npos) throw;
    check(g_round_wide_32_refused.find("is not compiled for loaded sm_") != std::string::npos,
          "round_wide=32 in a build without the kernel of a 32-row launch: the load is refused, saying what the "
          "build lacks (" + g_round_wide_32_refused + ")");
  }
}

bool passed_over(const std::string& what, const std::string& opts) {
  if (g_round_wide_32_refused.empty() || opts.find("round_wide=32") == std::string::npos) return false;
  std::printf("  skip %s: %s\n", what.c_str(), g_round_wide_32_refused.c_str());
  return true;
}

// Numerics class R on a wide lookup round (backend option wide=1: 17 to FLYX_MAX_WIDE_ROWS rows of one sequence):
// after the prompt, a lookup round of 31, 47 or 63 given drafts (plain decoding's own continuation, so every row is
// accepted) gives plain decoding's tokens, and the two plain rounds after it the logits plain decoding has at those
// positions, bit for bit: what the round's rows left in the caches is what the plain rounds of those rows leave
// (the head's logits of a wide round's own rows are not kept a row each).  opts: both engines'; kv: their K/V
// caches (FLYX_KV_16, FLYX_KV_FP8); lora: both engines' adapter (its directory); reference: the float64 backend's
// tokens of the same prompt (the prompt's choice and FLYX_MAX_WIDE_ROWS + 2 after it), which plain decoding's are
// held to, and so the wide rounds' drafts and tokens.
void test_wide_round_rows(const std::filesystem::path& path, const std::string& what,
                          const std::vector<int32_t>& prompt, const std::string& opts, int kv = FLYX_KV_16,
                          const std::string& lora = "", const std::vector<int32_t>* reference = nullptr) {
  if (passed_over(what, opts)) return;
  auto plain = load_engine(path.string(), "cuda",
                           {.prefill_chunk = 64, .kv = kv, .backend_opts = opts, .lora = lora});
  auto wide = load_engine(path.string(), "cuda",
                          {.speculative = true,
                           .lookup = true,
                           .prefill_chunk = 64,
                           .kv = kv,
                           .backend_opts = "wide=1," + opts,
                           .lora = lora});
  const int vocab = plain->model().desc().vocab, prefix = int(prompt.size());
  constexpr int kAfter = 2;  // plain rounds after the wide one
  const flyx_gen_params g = greedy_params();
  flyx_round_result r{};
  auto start = [&](Engine& e, Session& s) {
    std::string err;
    if (!s.init(&err)) throw std::runtime_error("session init: " + err);
    if (!test::publish_session_decode_home(s, &err)) throw std::runtime_error(err);
    if (e.api()->prefill(e.prefill_plan(), s.seq(), prompt.data(), prefix, &g) || e.api()->read(s.seq(), &r))
      throw std::runtime_error(e.api()->last_error());
  };
  // A plain round of the engine's session: its token, and its logits after `to`.
  auto plain_round = [&](Engine& e, Session& s, std::vector<float>* to) {
    if (e.api()->launch(e.round_plan(0), s.seq(), &g) || e.api()->read(s.seq(), &r))
      throw std::runtime_error(e.api()->last_error());
    to->resize(to->size() + size_t(vocab));
    if (e.api()->logits(s.seq(), 0, to->data() + to->size() - vocab)) throw std::runtime_error(e.api()->last_error());
    return r.n_tokens == 1 ? r.tokens[0] : -1;
  };
  // Plain decoding: the prompt's token, then a round a row; round i's logits at alone[i * vocab].
  std::vector<int32_t> tokens;
  std::vector<float> alone;
  {
    Session s(plain.get());
    start(*plain, s);
    tokens.assign(r.tokens, r.tokens + r.n_tokens);
    for (int i = 0; i < FLYX_MAX_WIDE_ROWS + kAfter; ++i) tokens.push_back(plain_round(*plain, s, &alone));
  }
  if (reference) {
    size_t same = 0;
    while (same < tokens.size() && same < reference->size() && tokens[same] == (*reference)[same]) ++same;
    check(same == tokens.size(),
          what + ": the tokens its wide rounds are given and held to are float64 cpu_ref's (" + std::to_string(same) +
              " of " + std::to_string(tokens.size()) + ")");
  }
  int wide_rounds = 0;
  for (size_t k = 0; k < wide->lookup_widths().size(); ++k) {
    const int width = wide->lookup_widths()[k];
    if (width < FLYX_MAX_ROWS) continue;
    ++wide_rounds;
    Session s(wide.get());
    start(*wide, s);
    bool same = r.n_tokens == 1 && r.tokens[0] == tokens[0];
    flyx_gen_params given = g;
    given.drafts = tokens.data() + 1;
    given.n_drafts = width;
    given.drafts_at = prefix + 1;
    if (wide->api()->launch(wide->lookup_plan(k), s.seq(), &given) || wide->api()->read(s.seq(), &r))
      throw std::runtime_error(wide->api()->last_error());
    same = same && r.n_accepted == width && r.n_tokens == width + 1 &&
           std::equal(r.tokens, r.tokens + r.n_tokens, tokens.begin() + 1);
    // The rounds after it: plain decoding's rounds width + 1 and width + 2.
    std::vector<float> after;
    bool tokens_after = true;
    for (int i = 0; i < kAfter; ++i)
      tokens_after = plain_round(*wide, s, &after) == tokens[size_t(width + 2 + i)] && tokens_after;
    const bool logits_after =
        std::memcmp(after.data(), alone.data() + size_t(width + 1) * vocab, after.size() * sizeof(float)) == 0;
    check(same && tokens_after && logits_after,
          what + ": a wide round of " + std::to_string(width + 1) +
              " rows gives plain decoding's tokens, and the plain rounds after it its logits bit for bit" +
              (same ? "" : " (NOT the round's tokens: " + std::to_string(r.n_accepted) + " drafts accepted)") +
              (logits_after ? "" : " (NOT the logits after it)"));
  }
  check(wide_rounds == 3, what + ": lookup rounds of 31, 47 and 63 drafts lowered");
}

void test_prefill_row_limit(const std::filesystem::path& dir) {
  TinySpec spec;
  spec.H = 256;
  spec.inter = 512;
  spec.n_experts = 8;
  const auto path = dir / "tiny_inkling2_layer_major_limit.gguf";
  write_tiny_inkling2(path, spec, false, 2104);
  auto e = load_engine(path.string(), "cuda", {.prefill_chunk = 32});
  flyx_plan* pass = nullptr;
  const auto* api = e->api();
  const int rc = plan::lower_prefill(api, e->bmodel(), e->model(), 65536, &pass);
  check(rc != 0 && std::string(api->last_error()).find("prefill passes of 65536 rows") != std::string::npos,
        "plain prefill refuses an oversized pass before allocating its buffers");
  if (pass) api->plan_free(pass);
}

// Class K across pass orders, expert groups and draft taps. Every pass, including the
// final partial pass, has more than 16 rows.
void test_layer_major_prefill(const std::filesystem::path& dir, const TinySpec& base) {
  TinySpec wide = base;
  wide.H = 256;
  wide.inter = 512;
  wide.n_experts = 8;
  const auto path = dir / "tiny_inkling2_layer_major.gguf";
  write_tiny_inkling2(path, wide, false, 2104);
  const auto draft = dir / "tiny_inkling2_layer_major_dspark.gguf";
  write_tiny_dspark(draft, wide, false, 3104);
  std::vector<int32_t> prompt;
  for (int i = 0; i < 300; ++i) prompt.push_back(10 + (i * 13) % 240);
  for (const bool fused : {false, true}) {
    const std::string mode = fused ? "fusion=1" : "fusion=0";
    auto base_engine = load_engine(path.string(), "cuda", {.prefill_chunk = 64, .backend_opts = mode});
    for (const bool sampled : {false, true}) {
      const auto want = fresh_gen(*base_engine, prompt, 16, sampled);
      for (const bool drafted : {false, true}) {
        const json rules = json::array({{{"kind", "expert_group"}, {"parts", {1}}, {"keep", "host_read"}}});
        test::PlacementPlan plan(320, rules, 4, 64);
        LoadOpts how;
        how.prefill_chunk = 320;
        how.backend_opts = mode;
        how.plan_file = plan.path();
        if (drafted) {
          how.speculative = true;
          how.drafter = "dspark";
          how.drafter_files = {draft.string()};
        }
        auto e = load_engine(path.string(), "cuda", how);
        const auto got = fresh_gen(*e, prompt, 16, sampled);
        check(want.size() == 16 && got == want, mode + ": layer-major vs 64-row passes" +
              (drafted ? " with DSpark" : " plain") + (sampled ? " sampled" : " greedy"));
      }
    }
  }
}

// A block drafter's weights as one manifest object per part (its shared weights, each layer's, and for DFlash2 with
// selector codebooks its decode-only selector codebook part) on the CUDA paged weights path: DSpark (1 shared + 3
// layers), DFlash2 (1 shared + 2 layers + 1 selector codebook, rank=32) and both together (--drafter all) publish
// parts with distinct keys and backend-packed bytes, the shared target embedding and head no more than without a
// drafter, and the drafted tokens are plain decoding's, greedy and seeded sampling (Gate 4).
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
  const std::string opts = "expert_profile=0";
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
  // DSpark: 1 shared + 3 layers; DFlash2 (rank=32): 1 shared + 2 layers + 1 selector codebook.
  const Case cases[] = {{"DSpark", "dspark", {dspark.string()}, 1 + 3},
                        {"DFlash2", "dflash2", {dflash.string()}, 1 + 2 + 1},
                        {"DSpark + DFlash2", "all", {dspark.string(), dflash.string()}, (1 + 3) + (1 + 2 + 1)}};
  for (const Case& c : cases) {
    auto e = load_engine(path.string(), "cuda",
                         {.speculative = true, .prefill_chunk = 64, .drafter = c.drafter, .drafter_files = c.files,
                          .backend_opts = opts});
    const std::string what = std::string(" (") + c.what + ")";
    check(e->has_paged_resource_plan(), "the paged weights path is taken" + what);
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

// How often a closed engine's verbose report says its sessions' layer visits handed the CPU cold experts, and how many
// of those visits the GPU then computed itself, late or refused (hybrid cold experts, weight-offload.md).
std::pair<long, long> cpu_visits(const std::string& log) {
  long handed = 0, late = 0;
  const std::string key = "layer visits handed the CPU ";
  for (size_t at = log.find(key); at != std::string::npos; at = log.find(key, at + 1)) {
    unsigned h = 0, l = 0;
    if (std::sscanf(log.c_str() + at + key.size(), "%u times, %u of them", &h, &l) == 2) handed += h, late += l;
  }
  return {handed, late};
}

// Experts in host memory give the replies of every expert on the device: read by the GPU where a hand plan leaves them,
// nonzero group offsets among them (a hand plan gives the CPU no work), or, half or all of a layer's off the device,
// their gate and up (expert_hybrid=1) or whole experts (2) computed by the CPU.  Of GGUF NVFP4 and Q8_0 experts, and of
// an F32 file's, held as rows of bf16.
void test_paged_experts(const std::filesystem::path& dir, TinySpec spec, const std::vector<int32_t>& prompt,
                        bool bf16) {
  spec.H = 512;
  spec.inter = 1024;
  spec.n_experts = 8;
  spec.gguf_experts = !bf16;
  spec.f32_linears = bf16;
  const std::string kind = bf16 ? "bf16 rows, " : "", name = bf16 ? "tiny_inkling2_mapped_f32" : "tiny_inkling2_mapped";
  const auto model = dir / (name + ".gguf");
  const auto draft = dir / (name + "_dspark.gguf");
  write_tiny_inkling2(model, spec, false, 2004);
  write_tiny_dspark(draft, spec, false, 3104);
  auto ref = load_engine(model.string(), "cuda", {.prefill_chunk = 64});
  const std::vector<int32_t> want[] = {fresh_gen(*ref, prompt, 12, false), fresh_gen(*ref, prompt, 12, true)};
  for (const std::string mode : {"expert_path=mapped", "expert_hybrid=1", "expert_hybrid=2"}) {
    for (const bool all : {false, true}) {
      json rule = {{"kind", "expert_group"}, {"keep", "host_read"}};
      if (!all) rule["parts"] = {1};
      test::PlacementPlan plan(64, json::array({rule}), 4);
      const bool cpu = mode != "expert_path=mapped";
      LoadOpts how;
      how.prefill_chunk = 64;
      how.backend_opts = mode;
      if (cpu) how.decode_experts = all ? 0 : spec.n_experts / 2;
      else how.plan_file = plan.path();
      how.verbose = 1;
      const std::string what = kind + mode + (all ? " all" : " half") + " host";
      StderrCapture log(dir / (name + "_visits.log"));
      for (const bool sampled : {false, true}) {
        how.speculative = false;
        how.drafter = "none";
        how.drafter_files = {};
        auto plain = load_engine(model.string(), "cuda", how);
        how.speculative = true;
        how.drafter = "dspark";
        how.drafter_files = {draft.string()};
        auto drafted = load_engine(model.string(), "cuda", how);
        const auto got = fresh_gen(*plain, prompt, 12, sampled);
        check(got.size() == 12 && got == want[sampled] && fresh_gen(*drafted, prompt, 12, sampled) == got,
              what + ", plain and DSpark match reference" + (sampled ? " sampled" : " greedy"));
      }
      const auto [handed, late] = cpu_visits(log.finish());
      const std::string counted = " (" + std::to_string(handed) + " visits, " + std::to_string(late) + " late)";
      check(cpu ? handed > late : handed == 0,
            what + (cpu ? ": the CPU computed cold experts in time" : ": the CPU computed none") + counted);
    }
  }
  if (bf16) return;
  for (const std::string option : {"expert_path=cpu", "expert_profile=learned"}) {
    Engine e;
    EngineOptions opt;
    opt.backend = "cuda";
    opt.backend_options = option;
    std::string err;
    check(!e.load(model.string(), opt, &err) && err.find(option.substr(0, option.find('='))) != std::string::npos,
          "explicit refusal of " + option + ": " + err);
  }
  // The retired loaders' options: no backend takes them.
  for (const std::string option :
       {"gpu_experts=4", "expert_adapt=1", "expert_hybrid_share=100", "prefill_layer_major=auto", "head_cert=0",
        "head_w12=0"}) {
    Engine e;
    EngineOptions opt;
    opt.backend = "cuda";
    opt.backend_options = option;
    std::string err;
    check(!e.load(model.string(), opt, &err) && err.find("unknown option") != std::string::npos &&
              err.find(option.substr(0, option.find('='))) != std::string::npos,
          "retired " + option + " is an unknown option: " + err);
  }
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

// ---- Prefill chunk sizes on the unified path ----

void test_unified_prefill_chunks(const std::string& model_path) {
  std::printf("\n-- Unified prefill chunk sizes --\n");
  const os::ScopedHostMemoryForTest host_memory([] {
    os::HostMemory m;
    m.total = m.host_total = 32ull << 30;
    m.available = m.host_available = 24ull << 30;
    return m;
  });
  auto run_gen = [](Engine& eng, const std::vector<int32_t>& prompt, int n_new) {
    Session s(&eng);
    std::string err;
    check(s.init(&err), "unified chunks: Session::init: " + err);
    GenerateRequest rq;
    rq.prompt = prompt;
    rq.max_new_tokens = n_new;
    rq.ignore_eos = true;
    std::vector<int32_t> out;
    TextSink sink = [&](std::string_view, const int32_t* t, int k) {
      out.insert(out.end(), t, t + k);
      return true;
    };
    GenerateResult res{};
    check(generate(s, rq, sink, &res, &err) == 0, "unified chunks: generate: " + err);
    return out;
  };
  std::vector<int32_t> prompt_1024(1024);
  for (size_t i = 0; i < prompt_1024.size(); ++i) prompt_1024[i] = 10 + int32_t((i * 13 + 7) % 230);
  std::vector<int32_t> prompt_1536(1536);
  for (size_t i = 0; i < prompt_1536.size(); ++i) prompt_1536[i] = 10 + int32_t((i * 17 + 3) % 230);
  std::vector<int32_t> prompt_64(64);
  for (size_t i = 0; i < prompt_64.size(); ++i) prompt_64[i] = 20 + int32_t((i * 11 + 5) % 220);
  auto fixed = load_engine(model_path, "cpu_ref", {.max_ctx = 2048, .prefill_chunk = 256});
  auto automatic = load_engine(model_path, "cpu_ref", {.max_ctx = 2048, .prefill_chunk = 0});
  for (const auto* prompt : {&prompt_64, &prompt_1024, &prompt_1536}) {
    const auto expected = run_gen(*fixed, *prompt, 8);
    const auto actual = run_gen(*automatic, *prompt, 8);
    check(expected.size() == 8 && actual == expected, "unified prefill preserves tokens across chunk sizes");
  }
}

// ---- rounds of several sequences ---------------------------------------------------------------------------------

// A prompt length past every sliding-window ring on the tiny files: the target's ring by the unbound sizing (the
// window and kDefaultRingSessionRowsCap rows, in whole 64s).  A session's own rings, the target's and DSpark's, hold
// the window and its passes' rows (128 slots at passes of 32).  A prompt this long has gone round every ring.
int target_ring() {
  return int(interfaces::op_sizing::window_ring_slots(TinySpec{}.window, 0,
                                                      interfaces::op_sizing::kDefaultRingSessionRowsCap,
                                                      FLYX_MAX_ROWS, INT32_MAX));
}

// A load whose K/V lies in host memory (kv_gpu 0: every position in page-locked host memory, the GPU reading it in
// place): its rounds of several sequences run a sequence after the other, each what its rounds alone give it, and by
// the backend's report as the model closes it ran none with its sequences' rows together (shared_round_rows asks at
// each launch).
void test_host_kv_serial(const std::filesystem::path& dir, const std::string& model, const std::string& dspark) {
  std::printf("Inkling-2 rounds of several sequences, K/V in host memory\n");
  StderrCapture log(dir / "host_kv_serial.log");
  {
    auto e = load_engine(model, "cuda",
                         {.speculative = true,
                          .prefill_chunk = 32,
                          .width = kChosen,
                          .kv_gpu = 0,
                          .kv_ram = 256ll << 20,
                          .drafter = "dspark",
                          .drafter_files = {dspark},
                          .verbose = 1});
    const flyx_gen_params greedy = greedy_params();
    (void)shared_rounds(e.get(),
                        {{seeded_prompt(20, 10, 7), round_plan_of(*e, 0), 0, greedy},
                         {seeded_prompt(16, 30, 11), round_plan_of(*e, 0), 0, greedy},
                         {seeded_prompt(9, 50, 13), round_plan_of(*e, 3), 0, greedy}},
                        "K/V in host memory: two plain sequences and one of three DSpark drafts", 6);
  }
  const long together = shared_rounds_reported(log.finish());
  check(together == 0, "K/V in host memory: no round of several sequences ran their rows together (" +
                           std::to_string(together) + ")");
}

// Sequences of an Inkling-2 target share rounds (regions/batch_rel.cpp): plain decoding, DSpark's rounds of every
// width and lookup rounds together; requests that sample, with penalties, under a mask; past the sliding windows'
// rings; after a rewind and a restored checkpoint; one sequence stopping while the others go on; sequences whose
// drafts are accepted in runs (an oracle's) beside ones whose drafts are rejected.  With the fused layers and the
// generic ones (fusion=0), with and without graphs.  The backend's report says each of those rounds ran its
// sequences' rows together, in one launch for all of them where the layers are fused; a round with an adaptive plan
// among its sequences', or of more than FLYX_MAX_ROWS rows, runs them one after the other.
// with: backend options every engine takes besides.
void test_shared_rounds(const std::filesystem::path& dir, const std::string& model, const std::string& dspark,
                        const std::string& with = "") {
  std::printf("Inkling-2 rounds of several sequences (launch_batch)%s\n", with.empty() ? "" : (", " + with).c_str());
  const flyx_gen_params sampled = sampled_params(), seeded = seeded_params(7), greedy = greedy_params();
  const int ring = target_ring();  // prompts just short of it: every ring has gone round before their rounds
  for (const std::string how : {"", "fusion=0", "graphs=0"}) {
    const std::string opts = with.empty() || how.empty() ? with + how : with + "," + how;
    const std::string tag = opts.empty() ? "" : " (" + opts + ")";
    const int rounds = how.empty() ? 12 : 9;  // past the eighth, which captures the batch's graph
    {
      StderrCapture log(dir / "shared_rounds_plain.log");
      int together = 0;
      {
        auto e = load_engine(model, "cuda", {.prefill_chunk = 32, .backend_opts = opts, .verbose = 1});
        flyx_plan* plain = e->round_plan(0);
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), plain, 0, greedy},
                                   {seeded_prompt(16, 30, 11), plain, 0, greedy},
                                   {seeded_prompt(9, 50, 13), plain, 0, greedy}},
                                  "three plain sequences" + tag, rounds);
        std::vector<RoundMember> eight;
        for (int i = 0; i < 8; ++i) eight.push_back({seeded_prompt(6 + 2 * i, 20 + 9 * i, 5 + 2 * i), plain, 0, greedy});
        together += shared_rounds(e.get(), eight, "eight plain sequences" + tag, rounds);
        // Twelve sequences, a row each, their accepts in one launch (kRoundSeqs: a round's most sequences).
        std::vector<RoundMember> twelve;
        for (int i = 0; i < 12; ++i)
          twelve.push_back({seeded_prompt(5 + i, 15 + 7 * i, 3 + 2 * i), plain, 0, i % 4 == 3 ? seeded : greedy});
        together += shared_rounds(e.get(), twelve, "twelve plain sequences" + tag, rounds);
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), plain, 0, greedy},
                                   {seeded_prompt(16, 30, 11), plain, 0, sampled},
                                   {seeded_prompt(12, 50, 13), plain, 0, greedy, true},
                                   {seeded_prompt(18, 70, 17), plain, 0, seeded}},
                                  "plain sequences that sample, with penalties, under a mask" + tag, rounds);
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(ring - 10, 10, 7), plain, 0, greedy},
                                   {seeded_prompt(ring - 4, 30, 11), plain, 0, seeded},
                                   {seeded_prompt(ring - 1, 50, 13), plain, 0, greedy}},
                                  "plain sequences past the sliding windows' rings" + tag, rounds);
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), plain, 0, greedy},
                                   {seeded_prompt(16, 30, 11), plain, 0, seeded},
                                   {seeded_prompt(9, 50, 13), plain, 0, greedy}},
                                  "plain sequences after a rewind and a restored checkpoint" + tag, rounds + 2, 5, 2,
                                  8);
        flyx_gen_params limited = greedy;
        limited.limit = 16 + 4;  // its prompt's 16 tokens and 4 more
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), plain, 0, greedy},
                                   {seeded_prompt(16, 30, 11), plain, 0, limited},
                                   {seeded_prompt(9, 50, 13), plain, 0, seeded}},
                                  "a plain sequence stopping among others" + tag, rounds);
        together += mixed_rounds(e.get(),
                                 {seeded_prompt(20, 10, 7), seeded_prompt(16, 30, 11), seeded_prompt(9, 50, 13),
                                  seeded_prompt(14, 70, 17), seeded_prompt(18, 90, 19)},
                                 {0}, "plain sequences that come and go from round to round" + tag, 40, 20261203u);
      }
      const std::string report = log.finish();
      const long ran = shared_rounds_reported(report), by_seq = shared_rounds_by_sequence(report);
      check(ran == together, "plain decoding" + tag + ": every round of several sequences ran their rows together (" +
                                 std::to_string(ran) + " of " + std::to_string(together) + ")");
      check(by_seq == (how == "fusion=0" ? together : 0),
            "plain decoding" + tag + ": the fused layers' rounds one launch for every sequence's rows, the generic " +
                "ones' a launch a sequence (" + std::to_string(by_seq) + " of " + std::to_string(together) + ")");
    }
    {
      StderrCapture log(dir / "shared_rounds_dspark.log");
      int together = 0;
      {
        auto e = load_engine(model, "cuda",
                             {.speculative = true,
                              .lookup = true,
                              .prefill_chunk = 32,
                              .width = kChosen,
                              .drafter = "dspark",
                              .drafter_files = {dspark},
                              .backend_opts = opts,
                              .verbose = 1});
        auto width = [&](int w) { return round_plan_of(*e, w); };
        auto lookup = [&](int w) { return lookup_plan_of(*e, w); };
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), width(0), 0, greedy},
                                   {seeded_prompt(16, 30, 11), width(1), 0, greedy},
                                   {seeded_prompt(9, 50, 13), width(2), 0, greedy},
                                   {seeded_prompt(14, 70, 17), width(3), 0, greedy},
                                   {seeded_prompt(18, 90, 19), lookup(3), 3, greedy}},
                                  "plain, DSpark 1, 2 and 3 and a lookup round of 3 (14 rows)" + tag, rounds);
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), width(5), 0, greedy},
                                   {seeded_prompt(16, 30, 11), width(7), 0, greedy},
                                   {seeded_prompt(9, 50, 13), width(0), 0, greedy}},
                                  "DSpark 5 and 7 and plain (15 rows)" + tag, rounds);
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), lookup(7), 7, greedy},
                                   {seeded_prompt(16, 30, 11), width(2), 0, greedy},
                                   {seeded_prompt(9, 50, 13), width(0), 0, greedy},
                                   {seeded_prompt(14, 70, 17), width(1), 0, greedy},
                                   {seeded_prompt(18, 90, 19), width(0), 0, greedy}},
                                  "a lookup round of 7, DSpark 2 and 1 and two plain (15 rows)" + tag, rounds);
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), width(3), 0, sampled},
                                   {seeded_prompt(16, 30, 11), width(2), 0, greedy, true},
                                   {seeded_prompt(12, 50, 13), width(0), 0, seeded},
                                   {seeded_prompt(18, 70, 17), width(1), 0, seeded},
                                   {seeded_prompt(14, 90, 19), lookup(3), 3, greedy, true}},
                                  "drafted sequences that sample, with penalties, under a mask" + tag, rounds);
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(ring - 10, 10, 7), width(3), 0, greedy},
                                   {seeded_prompt(ring - 4, 30, 11), width(5), 0, seeded},
                                   {seeded_prompt(ring - 1, 50, 13), width(0), 0, greedy}},
                                  "drafted sequences past the sliding windows' rings" + tag, rounds);
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), width(2), 0, greedy},
                                   {seeded_prompt(16, 30, 11), width(3), 0, seeded},
                                   {seeded_prompt(9, 50, 13), width(0), 0, greedy},
                                   {seeded_prompt(14, 70, 17), lookup(3), 3, greedy}},
                                  "drafted sequences after a rewind and a restored checkpoint" + tag, rounds + 2, 5,
                                  2, 8);
        flyx_gen_params limited = greedy;
        limited.limit = 16 + 6;
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), width(2), 0, greedy},
                                   {seeded_prompt(16, 30, 11), width(3), 0, limited},
                                   {seeded_prompt(9, 50, 13), width(0), 0, seeded}},
                                  "a drafted sequence stopping among others" + tag, rounds);
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(20, 10, 7), width(5), 0, greedy, false, true},
                                   {seeded_prompt(16, 30, 11), width(2), 0, greedy},
                                   {seeded_prompt(9, 50, 13), width(3), 0, greedy, false, true},
                                   {seeded_prompt(14, 70, 17), width(1), 0, seeded}},
                                  "sequences whose drafts are accepted in runs beside ones whose drafts are " +
                                      std::string("rejected (15 rows), and after a rewind") + tag,
                                  rounds + 2, 7);
        together += mixed_rounds(e.get(),
                                 {seeded_prompt(20, 10, 7), seeded_prompt(16, 30, 11), seeded_prompt(9, 50, 13),
                                  seeded_prompt(14, 70, 17), seeded_prompt(18, 90, 19), seeded_prompt(12, 40, 23)},
                                 {0, 1, 2, 3, 5},
                                 "sequences that come and go, by another plan each round" + tag, 40, 20261204u);
        // An adaptive plan's round stops drafting on the device: its sequence's rows are not known at the launch, so
        // such a round's sequences run one after the other (as they do alone).
        if (flyx_plan* adaptive = e->adaptive_plan(0))
          (void)shared_rounds(e.get(),
                              {{seeded_prompt(20, 10, 7), adaptive, 0, greedy},
                               {seeded_prompt(16, 30, 11), width(0), 0, greedy}},
                              "an adaptive round beside a plain one, one after the other" + tag, 4);
        // More rows than FLYX_MAX_ROWS: one after the other, each sequence what it is alone.
        (void)shared_rounds(e.get(),
                            {{seeded_prompt(20, 10, 7), lookup(15), 15, greedy},
                             {seeded_prompt(16, 30, 11), width(0), 0, greedy}},
                            "a lookup round of 15 beside a plain one (17 rows), one after the other" + tag, 4);
      }
      const std::string report = log.finish();
      const long ran = shared_rounds_reported(report), by_seq = shared_rounds_by_sequence(report);
      check(ran == together, "DSpark" + tag + ": every round of several sequences with fixed widths ran their rows " +
                                 "together (" + std::to_string(ran) + " of " + std::to_string(together) + ")");
      check(by_seq == (how == "fusion=0" ? together : 0),
            "DSpark" + tag + ": the fused layers' rounds one launch for every sequence's rows, the generic ones' a " +
                "launch a sequence (" + std::to_string(by_seq) + " of " + std::to_string(together) + ")");
    }
  }
}

// Gate 2 on Q8_0 attention projections in a prompt pass of 700 rows (inkling2_test cuda --q8-fusion; ctest's
// inkling2_cuda_q8_fusion), the per-row INT8 GEMM on every Q8_0 projection's float32 rows (i8_row=2: the file's are
// narrower than the default's rule; gemm_blocks_i8_row_f32_takes): the last row's logits fusion=0's bits.  Gate rank
// 16: a projection and its companion behind one norm (proj_norm_q8); 32: a looped block's controllers together, q's
// applied rows the norm's (loop_up_fused); and gate rank 16 with q, gate, rel and the sink in Q2_0 (q2_q): a
// sliding-window block's q rows staged in 8 bits while k's and v's GEMMs take float32 ones, which then project their
// own rows (reuse_q).  Over binary16 and FP8 K/V caches: on FP8 the attention writes its out projection's 8-bit rows
// where that GEMM reads them (attn_out_q8).
void test_q8_fusion(const std::filesystem::path& dir, const TinySpec& spec) {
  std::vector<int32_t> prompt(700);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(10 + (i * 37 + i / 7) % 240);
  for (const auto& [rank, q2] : {std::pair{16, false}, std::pair{32, false}, std::pair{16, true}}) {
    TinySpec packed = spec;
    packed.gate_rank = rank, packed.gguf_experts = true, packed.q8_attn = true, packed.q2_q = q2;
    const auto path =
        dir / ("tiny_inkling2_q8_attn_rank" + std::to_string(rank) + (q2 ? "_q2_q" : "") + ".gguf");
    write_tiny_inkling2(path, packed, true, 2011);
    for (const int kv : {FLYX_KV_16, FLYX_KV_FP8}) {
      std::vector<float> logits[2];
      for (const bool generic : {true, false}) {
        auto eng = load_engine(path.string(), "cuda",
                               {.max_ctx = 1024,
                                .prefill_chunk = 1024,
                                .kv = kv,
                                .backend_opts = generic ? "i8_row=2,fusion=0" : "i8_row=2"});
        Session s(eng.get());
        std::string err;
        if (!s.init(&err)) throw std::runtime_error("session init: " + err);
        (void)run_gen(s, prompt, 1, false);
        std::vector<float>& z = logits[generic];
        z.resize(size_t(spec.vocab_unpadded));
        if (eng->api()->logits(s.seq(), 0, z.data()) != 0) throw std::runtime_error("logits(prefill) failed");
      }
      size_t differ = 0;
      for (size_t i = 0; i < logits[0].size(); ++i) differ += std::memcmp(&logits[0][i], &logits[1][i], 4) != 0;
      const std::string what = std::string(q2 ? "Q8_0 k, v and out beside Q2_0 q" : "Q8_0 attention") +
                               ", gate rank " + std::to_string(rank) +
                               (kv == FLYX_KV_FP8 ? ", FP8 K/V" : ", binary16 K/V");
      check(differ == 0, what + ": a pass of 700 rows, the last row's logits fusion=0's bits (" +
                             std::to_string(differ) + " of " + std::to_string(logits[0].size()) + " differ)");
    }
  }
}

// The wide rounds' run (inkling2_test cuda --wide-rounds; ctest's inkling2_cuda_wide_rounds), on the tiny file whose
// every dense projection, sink and tap is Q8_0 beside NVFP4 and Q8_0 experts (ggml-org's Inkling-2-Mini NVFP4 layout),
// each row of a wide round through the fused layers (the group's parts, the boundaries and the norms in 8 bits a row a
// block).  One sequence's lookup rounds of 31, 47 and 63 drafts (numerics class R): with the launches of 16 rows and of
// 32, a launch a projection, the generic layers, no graphs, programmatic dependent launch on and off, and FP8 K/V
// caches.  The cases with the launches of 32 rows run where the build has their kernel (ask_round_wide_32).
void test_wide_rounds(const std::filesystem::path& dir, const TinySpec& spec, const std::vector<int32_t>& prompt) {
  TinySpec packed = spec;
  packed.gguf_experts = true;
  packed.q8_attn = true;
  const auto path = dir / "tiny_inkling2_q8_proj.gguf";
  write_tiny_inkling2(path, packed, true, 2006);
  ask_round_wide_32(path.string());
  const std::string q8x = "moe_nvfp4_rounds=q8,moe_situ=exact,";
  for (const std::string o : {"round_wide=16", "round_wide=32", "round_wide=32,attn_group=0",
                              "round_wide=16,fusion=0", "round_wide=32,graphs=0", "round_wide=32,pdl=0",
                              "round_wide=32,pdl=1"})
    test_wide_round_rows(path, "Q8_0 projections (" + o + ")", prompt, q8x + o);
  for (const std::string o : {"round_wide=16", "round_wide=32"})
    test_wide_round_rows(path, "Q8_0 projections, FP8 K/V (" + o + ")", prompt, q8x + o, FLYX_KV_FP8);
}

// DSpark's two-stage draft head in shared rounds: the sequences that draft together run the drafter's block once a
// round, as one group (regions/batch_rel.cpp: their block rows through its layers together, the head's 1-bit copy
// read once, each kernel on a sequence's own state and each of their draft steps' kernels one launch for the group's
// sequences), and each still drafts what it drafts alone: eight sequences of one draft and four of three drafts (16
// rows each: the rows the batch holds for a round's drafting sequences), one and more drafts together, two and
// three, beside plain rounds, sequences that come and go; greedy and sampled, drafts accepted in runs (an oracle's)
// and rejected; after a rewind and a restored checkpoint; fusion=0 (the round's graph holds its drafting).
// in_flight: also with two of every sequence's rounds in flight (rounds_in_flight), eight sequences of one draft and
// two of seven drafts: a group whose rows of the batch's buffers the round before it still holds as it is launched.
// The backend's report holds every engine to the rounds launched here: the sequences that drafted together are those
// rounds' drafting sequences (tally_drafts).
void test_shared_drafts(const std::filesystem::path& dir, const std::string& model, const std::string& dspark,
                        const std::string& tag, bool in_flight) {
  flyx_gen_params sampled = greedy_params();
  sampled.temperature = 0.8f;
  sampled.top_p = 0.9f;
  sampled.top_k = 20;
  sampled.seed = 42;
  sampled.presence_penalty = 0.4f;
  sampled.frequency_penalty = 0.15f;
  const flyx_gen_params greedy = greedy_params();
  for (const bool fused : {true, false}) {
    const std::string opts = fused ? "" : "fusion=0";
    const std::string what = tag + (opts.empty() ? "" : " (" + opts + ")");
    StderrCapture log(dir / "shared_drafts.log");
    DraftTally tally;
    g_draft_tally = &tally;
    int together = 0;
    {
      auto e = load_engine(model, "cuda",
                           {.speculative = true,
                            .lookup = true,
                            .prefill_chunk = 32,
                            .width = kChosen,
                            .drafter = "dspark",
                            .drafter_files = {dspark},
                            .backend_opts = opts,
                            .verbose = 1});
      auto width = [&](int w) { return round_plan_of(*e, w); };
      std::vector<RoundMember> ones, threes;
      for (int i = 0; i < 8; ++i)
        ones.push_back({seeded_prompt(6 + 2 * i, 20 + 9 * i, 5 + 2 * i), width(1), 0, i == 3 ? sampled : greedy, false,
                        i == 0 || i == 6});
      for (int i = 0; i < 4; ++i)
        threes.push_back({seeded_prompt(9 + 3 * i, 30 + 7 * i, 3 + 2 * i), width(3), 0, i == 1 ? sampled : greedy,
                          false, i == 2});
      // Eight sequences of one draft: the round's graph of the generic layers is captured at the eighth round and
      // launched after it.
      together += shared_rounds(e.get(), ones, what + ": eight sequences of one DSpark draft (16 rows)", 10);
      together += shared_rounds(e.get(), threes, what + ": four sequences of three DSpark drafts (16 rows)", 10);
      together += shared_rounds(e.get(),
                                {{seeded_prompt(20, 10, 7), width(1), 0, greedy, false, true},
                                 {seeded_prompt(16, 30, 11), width(2), 0, sampled},
                                 {seeded_prompt(9, 50, 13), width(0), 0, greedy},
                                 {seeded_prompt(14, 70, 17), width(1), 0, greedy},
                                 {seeded_prompt(18, 90, 19), width(3), 0, greedy, false, true},
                                 {seeded_prompt(12, 40, 23), width(1), 0, greedy}},
                                what + ": DSpark 1, 2, 1, 3 and 1 beside plain (14 rows)", 10, 5, 2, 8);
      together += mixed_rounds(e.get(),
                               {seeded_prompt(20, 10, 7), seeded_prompt(16, 30, 11), seeded_prompt(9, 50, 13),
                                seeded_prompt(14, 70, 17), seeded_prompt(18, 90, 19), seeded_prompt(12, 40, 23),
                                seeded_prompt(10, 60, 29)},
                               {0, 1, 2, 3}, what + ": sequences that come and go, by another plan each round", 30,
                               20261205u);
      // Sequences that draft different numbers of tokens together: a step's kernels take the sequences that have
      // the step, the most drafts first (the second sequence's steps lead).
      if (fused)
        together += shared_rounds(e.get(),
                                  {{seeded_prompt(11, 15, 9), width(2), 0, sampled},
                                   {seeded_prompt(17, 35, 5), width(3), 0, greedy, false, true},
                                   {seeded_prompt(13, 55, 21), width(1), 0, greedy},
                                   {seeded_prompt(8, 75, 15), width(2), 0, greedy, false, true}},
                                  what + ": DSpark 2, 3, 1 and 2 (12 rows)", 6, 3);
      if (in_flight && fused) {
        // Two of every sequence's rounds in flight: a round's group is launched while the round before it still
        // runs, on the batch's rows that round holds.
        flyx_gen_params seeded = greedy;
        seeded.temperature = 1.f;
        seeded.seed = 7;
        std::vector<RoundMember> eight, two;
        for (int i = 0; i < 8; ++i)
          eight.push_back({seeded_prompt(7 + 2 * i, 25 + 8 * i, 3 + 2 * i), width(1), 0, i == 5 ? seeded : greedy});
        for (int i = 0; i < 2; ++i)
          two.push_back({seeded_prompt(10 + 3 * i, 35 + 6 * i, 5 + 2 * i), width(7), 0, i == 1 ? seeded : greedy});
        together += rounds_in_flight(e.get(), eight, 8, 2,
                                     what + ": eight sequences of one DSpark draft, two rounds in flight", 4);
        together += rounds_in_flight(e.get(), two, 2, 2,
                                     what + ": two sequences of seven DSpark drafts, two rounds in flight", 4);
      }
    }
    g_draft_tally = nullptr;
    const std::string report = log.finish();
    const long ran = shared_rounds_reported(report), by_seq = shared_rounds_by_sequence(report);
    check(ran == together, what + ": every one of those rounds ran its sequences' rows together (" +
                               std::to_string(ran) + " of " + std::to_string(together) + ")");
    check(by_seq == (fused ? 0 : together),
          what + ": the fused layers' rounds one launch for every sequence's rows, the generic ones' a launch a " +
              "sequence (" + std::to_string(by_seq) + " of " + std::to_string(together) + ")");
    // The drafting the backend reports: no sequence fell back to a draft of its own plan's.
    const DraftsReported drafts = drafting_reported(report);
    check(drafts.as(tally),
          what + ": every sequence that drafts with DSpark drafted together (" + drafts.counts(tally) + ")");
  }
}

// A shared round's rows are a graph of their own, kept by the lead sequence, the rows and the target, for whichever
// sequences the rows are: five sequences, three of them a round (the lead and two others, in an order of the
// seed's), the rounds' rows the same round after round.  One graph, launched for every round once it is made, for
// plain decoding and for DSpark sequences whose widths change places; each sequence what it gets alone.  Then the
// lead comes and goes like the others (any three of five more sequences a round): a graph for each sequence that
// leads kRowsGraphWarmHits rounds, made in its second and launched for its every round after, the rounds others lead
// between them from theirs.  A graph launched for other sequences than it was made with writes nothing of the ones that
// left: every sequence, whichever rounds it sat out, ends in the state of its twin's rounds alone (mixed_rounds'
// checkpoints).
void test_shared_rows_graph(const std::filesystem::path& dir, const std::string& model, const std::string& dspark) {
  constexpr int kRowsGraphWarmHits = 2;  // BatchRounds': the launch of a key that captures its graph
  const std::vector<std::vector<int32_t>> prompts = {seeded_prompt(20, 10, 7), seeded_prompt(16, 30, 11),
                                                     seeded_prompt(9, 50, 13), seeded_prompt(14, 70, 17),
                                                     seeded_prompt(18, 90, 19)};
  for (const bool drafted : {false, true}) {
    const std::string what = drafted ? "DSpark 1, 2 and 2 by turns, the rows one graph"
                                     : "plain sequences that come and go, the rows one graph";
    const std::string turns = drafted ? "DSpark 1, 2 and 2 by turns, the lead coming and going"
                                      : "plain sequences, the lead coming and going";
    const std::vector<int> widths = drafted ? std::vector<int>{1, 2, 2} : std::vector<int>{0, 0, 0};
    StderrCapture log(dir / "shared_rows_graph.log");
    int stays = 0, goes = 0;
    std::vector<int> led;
    {
      LoadOpts o{.prefill_chunk = 32, .verbose = 1};
      if (drafted) {
        o.speculative = o.lookup = true;
        o.width = kChosen;
        o.drafter = "dspark";
        o.drafter_files = {dspark};
      }
      auto e = load_engine(model, "cuda", o);
      stays = mixed_rounds(e.get(), prompts, {0}, what, 40, 20261206u, widths);
      // (This seed's 64 rounds: whichever of the five sequences have the lowest addresses, the second to lead leads
      // 14 rounds or more, so two graphs at least are made and launched again after rounds of another lead.)
      goes = mixed_rounds(e.get(), prompts, {0}, turns, 64, 20261213u, widths, &led);
    }
    const std::string report = log.finish();
    const auto [graphed, captured] = shared_rounds_graphs(report);
    const int before = kRowsGraphWarmHits - 1;  // a lead's rounds ahead of its graph's capture
    long graphs = 0, from_graphs = 0;  // of the rounds whose lead comes and goes
    for (const int rounds : led) {
      graphs += rounds > before;
      from_graphs += std::max(0, rounds - before);
    }
    const bool as_made = captured == 1 + graphs && graphed == stays - before + from_graphs;
    check(shared_rounds_reported(report) == stays + goes && as_made,
          what + ": launched for every round's sequences once made; " + turns + ": a graph for each of " +
              std::to_string(graphs) + " leads, launched whenever it leads again (" + std::to_string(graphed) +
              " of " + std::to_string(stays + goes) + " rounds from a graph, " + std::to_string(captured) +
              " captures)");
    check(graphs >= 2, turns + ": two sequences and more led rounds enough for a graph of theirs");
  }
}

// The probability and margin a drafter's head gave each draft (flyx_round_result's draft_prob and draft_margin, which
// a round's accept keeps where its plan drafts: the engine's confidence stopping learns from them) in rounds of
// several sequences: every sequence's entries hold the bits its rounds alone give it, a sequence that drafts with
// DSpark has them (its first draft's probability is not zero) and plain decoding none.  Ten sequences of a round's
// FLYX_MAX_ROWS rows: by the order the backend gives a round's sequences (their addresses) the first four and the
// last two draft, the four between them decode plainly.  With the fused layers (the accepts in one launch,
// regions/batch_rel.cpp), through the rounds that capture the rows' graph and launch it, and with the generic ones
// (fusion=0: each sequence's own accept).
void test_shared_confidences(const std::string& model, const std::string& dspark) {
  for (const std::string opts : {"", "fusion=0"}) {
    const std::string what = "the drafts' confidences in rounds of several sequences" +
                             (opts.empty() ? std::string() : " (" + opts + ")");
    auto e = load_engine(model, "cuda",
                         {.speculative = true,
                          .lookup = true,
                          .prefill_chunk = 32,
                          .width = kChosen,
                          .drafter = "dspark",
                          .drafter_files = {dspark},
                          .backend_opts = opts});
    const auto* api = e->api();
    const flyx_gen_params g = greedy_params();
    const size_t n = 10;
    std::vector<std::unique_ptr<Session>> alone(n), together(n);
    std::vector<flyx_seq*> seqs(n);
    std::vector<Session*> sessions(n);  // seqs' sessions: a round's decode homes are theirs
    for (size_t i = 0; i < n; ++i) {
      const std::vector<int32_t> prompt = seeded_prompt(6 + int(i), 12 + 9 * int(i), 5 + 2 * int(i));
      int position = 0;
      int32_t next = 0;
      alone[i] = prompted_session(e.get(), prompt, g, what, &position, &next);
      together[i] = prompted_session(e.get(), prompt, g, what, &position, &next);
      seqs[i] = together[i]->seq();
      sessions[i] = together[i].get();
    }
    std::vector<flyx_plan*> plans(n);
    for (size_t i = 0; i < n; ++i) {
      size_t before = 0;  // the sequences the backend's order puts ahead of this one
      for (size_t j = 0; j < n; ++j) before += std::less<const flyx_seq*>()(seqs[j], seqs[i]);
      plans[i] = round_plan_of(*e, before < 4 || before >= 8 ? 1 : 0);  // 6 x 2 + 4 x 1 = 16 rows
    }
    const std::vector<const flyx_gen_params*> gens(n, &g);
    int total = 0, same = 0, drafted = 0, kept = 0;
    bool ok = true;
    for (int r = 0; r < 10 && ok; ++r) {
      std::vector<flyx_round_result> a(n), b(n);
      for (size_t i = 0; i < n && ok; ++i) {
        const DecodeHome home(e.get(), *alone[i], what);
        ok = api->launch(plans[i], alone[i]->seq(), &g) == 0 && api->read(alone[i]->seq(), &a[i]) == 0;
      }
      if (ok) {
        const DecodeHome home(e.get(), sessions.data(), n, what);
        ok = api->launch_batch(plans.data(), seqs.data(), gens.data(), int32_t(n)) == 0;
      }
      for (size_t i = 0; i < n; ++i) ok = ok && api->read(seqs[i], &b[i]) == 0;
      if (!ok) {
        std::printf("  %s: %s\n", what.c_str(), api->last_error());
        break;
      }
      for (size_t i = 0; i < n; ++i, ++total) {
        const flyx_round_result &x = a[i], &y = b[i];
        same += same_round(x, y);
        if (x.n_drafts > 0) {
          ++drafted;
          kept += x.draft_prob[0] > 0.f && y.draft_prob[0] > 0.f;
        }
      }
    }
    check(ok && total > 0 && same == total,
          what + ": each sequence's ring entries with its drafts' probability and margin are those of its rounds " +
              "alone, bit for bit (" + std::to_string(same) + " of " + std::to_string(total) + ")");
    check(drafted > 0 && kept == drafted,
          what + ": a round that drafts keeps its drafts' probability and margin (" + std::to_string(kept) + " of " +
              std::to_string(drafted) + " drafted rounds)");
  }
}

// The ABI's logits after rounds of several sequences: each sequence reads its row of the round's head, wherever the
// round's rows are held, through the rounds that capture the rows' graph and launch it (shared_rounds' logits).
void test_shared_logits(const std::string& model) {
  auto e = load_engine(model, "cuda", {.prefill_chunk = 32});
  flyx_plan* plain = e->round_plan(0);
  const flyx_gen_params greedy = greedy_params(), seeded = seeded_params(7);
  (void)shared_rounds(e.get(),
                      {{seeded_prompt(20, 10, 7), plain, 0, greedy},
                       {seeded_prompt(16, 30, 11), plain, 0, seeded},
                       {seeded_prompt(9, 50, 13), plain, 0, greedy}},
                      "three plain sequences, every row scored", 11, -1, -1, -1, true);
  // A sequence's own launch after such rounds scores its head into its own buffers again: a prompt pass that
  // chooses a token, the head replayed at its prompt's end (own_head_after_shared).  Two sequences and four, through
  // the rounds launched kernel by kernel and, with 9 rounds, those from the graph of the round's rows.
  (void)own_head_after_shared(e.get(), {seeded_prompt(20, 10, 7), seeded_prompt(16, 30, 11)},
                              "two plain sequences, then each one's own launch");
  (void)own_head_after_shared(e.get(),
                              {seeded_prompt(20, 10, 7), seeded_prompt(16, 30, 11), seeded_prompt(9, 50, 13),
                               seeded_prompt(14, 70, 17)},
                              "four plain sequences, then each one's own launch", 9);
}

// Shared rounds launched before the ones in flight are read (rounds_in_flight).  Plain decoding: ten sequences in five
// pairs, five rounds of two in flight and then ten (both more than the round's tables have copies in host memory), and
// four sequences with two of their rounds in flight.  DSpark: sequences of three widths and a plain one, two of their
// rounds in flight, all together and in pairs.  The backend's report: every one of those rounds ran its sequences' rows
// together, in one launch for all of them.
void test_shared_in_flight(const std::filesystem::path& dir, const std::string& model, const std::string& dspark) {
  const flyx_gen_params greedy = greedy_params(), seeded = seeded_params(7);
  for (const bool drafted : {false, true}) {
    const std::string tag = drafted ? "DSpark" : "plain decoding";
    StderrCapture log(dir / "shared_in_flight.log");
    int together = 0;
    {
      LoadOpts o{.prefill_chunk = 32, .verbose = 1};
      if (drafted) {
        o.speculative = o.lookup = true;
        o.width = kChosen;
        o.drafter = "dspark";
        o.drafter_files = {dspark};
      }
      auto e = load_engine(model, "cuda", o);
      std::vector<RoundMember> members;
      if (drafted) {
        const int widths[6] = {1, 2, 0, 3, 1, 0};
        for (int i = 0; i < 6; ++i)
          members.push_back({seeded_prompt(8 + 3 * i, 20 + 9 * i, 5 + 2 * i), round_plan_of(*e, widths[i]), 0,
                             i == 3 ? seeded : greedy});
        const std::vector<RoundMember> four(members.begin(), members.begin() + 4);
        together += rounds_in_flight(e.get(), four, 4, 2, "DSpark 1, 2, 3 and plain, two rounds in flight", 8);
        together +=
            rounds_in_flight(e.get(), members, 2, 2, "three pairs of DSpark and plain, six rounds in flight", 6);
      } else {
        for (int i = 0; i < 10; ++i)
          members.push_back({seeded_prompt(6 + 2 * i, 20 + 9 * i, 5 + 2 * i), e->round_plan(0), 0,
                             i % 4 == 3 ? seeded : greedy});
        const std::vector<RoundMember> four(members.begin(), members.begin() + 4);
        together +=
            rounds_in_flight(e.get(), members, 2, 1, "five pairs of plain sequences, five rounds in flight", 10);
        together +=
            rounds_in_flight(e.get(), members, 2, 2, "five pairs of plain sequences, ten rounds in flight", 6);
        together += rounds_in_flight(e.get(), four, 4, 2, "four plain sequences, two rounds in flight", 8);
      }
    }
    const std::string report = log.finish();
    const long ran = shared_rounds_reported(report), by_seq = shared_rounds_by_sequence(report);
    check(ran == together && by_seq == 0,
          tag + ": every round of several sequences in flight with others ran its rows together (" +
              std::to_string(ran) + " of " + std::to_string(together) + "), one launch for every sequence's rows (" +
              std::to_string(by_seq) + " a launch a sequence)");
  }
}

// Sequences whose caches keep a low-bit copy for the rounds past a switch (kv_method auto, the switch at 48
// positions): the rounds before it share, and write each sequence's copy as they go; the rounds that reach it read
// the copy, each sequence's own (launch_batch runs those one after the other).  Each sequence gets the entries of
// its rounds alone throughout and ends in their state: the copy its shared rounds wrote is the one its own write.
void test_shared_copy(const std::filesystem::path& dir, const std::string& model, const std::string& dspark) {
  const flyx_gen_params greedy = greedy_params();
  for (const int kv : {FLYX_KV_16, FLYX_KV_FP8}) {
    const std::string what =
        std::string("a low-bit copy past 48 positions, ") + (kv == FLYX_KV_FP8 ? "FP8" : "binary16") + " K/V";
    StderrCapture log(dir / "shared_copy.log");
    int launched = 0;
    {
      auto e = load_engine(model, "cuda",
                           {.speculative = true,
                            .lookup = true,
                            .prefill_chunk = 32,
                            .width = kChosen,
                            .kv = kv,
                            .kv_method = "auto",
                            .drafter = "dspark",
                            .drafter_files = {dspark},
                            .backend_opts = "strata_denom=8,strata_least=1,strata_from=48",
                            .verbose = 1});
      auto width = [&](int w) { return round_plan_of(*e, w); };
      launched = shared_rounds(e.get(),
                               {{seeded_prompt(20, 10, 7), width(0), 0, greedy},
                                {seeded_prompt(16, 30, 11), width(2), 0, greedy},
                                {seeded_prompt(9, 50, 13), width(1), 0, greedy},
                                {seeded_prompt(12, 70, 17), width(0), 0, greedy}},
                               what, 44);
    }
    const long ran = shared_rounds_reported(log.finish());
    check(ran > 0 && ran < launched,
          what + ": the rounds before the switch ran together, those that read the copy one after the other (" +
              std::to_string(ran) + " of " + std::to_string(launched) + ")");
  }
}

// Requests through the scheduler, whose sessions share rounds: four at once, one of them sampling with a seed, each
// give the reply they give alone, plain decoding and with DSpark.  With DSpark the scheduler weighs each session's
// adaptive round, which runs alone, against rounds of fixed widths together, by the round costs it timed at load:
// the replies are checked under whichever it takes, the rounds together counted where every round has a fixed width.
void test_scheduler_shared(const std::filesystem::path& dir, const std::string& model, const std::string& dspark) {
  struct Case {
    const char* tag;
    bool drafted, adaptive;
  };
  for (const Case& c : {Case{"plain decoding", false, true}, Case{"DSpark", true, true},
                        Case{"DSpark, rounds of fixed widths", true, false}}) {
    const std::string tag = c.tag;
    const bool drafted = c.drafted;
    constexpr int kRequests = 4, kNew = 320;
    std::vector<std::string> alone(kRequests), at_once(kRequests);
    bool done = true;
    StderrCapture log(dir / "scheduler_shared.log");
    {
      // The tests' load (engine_options: the run's CUDA options first), host memory for K/V as a server's (kv_ram -1).
      LoadOpts lo{.speculative = drafted, .prefill_chunk = 32, .width = kChosen, .kv_ram = -1, .verbose = 1};
      if (drafted) {
        lo.drafter = "dspark";
        lo.drafter_files = {dspark};
      }
      EngineOptions eo = engine_options("cuda", lo);
      if (!c.adaptive) eo.adaptive = false, eo.adaptive_given = true;
      SchedulerOptions so;
      so.max_sessions = kRequests;
      Scheduler sched(model, eo, so);
      std::string err;
      if (!sched.ok(&err)) throw std::runtime_error("scheduler (" + tag + "): " + err);
      auto submit = [&](int i) {
        Request r;
        r.chat = false;
        r.tokens = seeded_prompt(12 + 4 * i, 10 + 20 * i, 7 + 2 * i);
        r.gen.max_new_tokens = kNew;
        r.gen.ignore_eos = true;
        if (i == 1) r.gen.sampling = SamplingParams{0.9f, 0.9f, 40, 4242};
        r.label = "request " + std::to_string(i);
        std::string serr;
        int status = 0;
        auto job = sched.submit(std::move(r), &serr, &status);
        if (!job) throw std::runtime_error("submit (" + tag + "): " + serr);
        return job;
      };
      auto collect = [&](const std::shared_ptr<Job>& job, std::string* text) {
        JobEvent ev{};
        while (job->next(&ev, 120000)) {
          if (ev.kind == JobEvent::kContent || ev.kind == JobEvent::kReasoning) *text += ev.text;
          else if (ev.kind == JobEvent::kDone) return ev.result.usage.new_tokens == kNew;
          else if (ev.kind == JobEvent::kError) return false;
        }
        return false;
      };
      for (int i = 0; i < kRequests; ++i) done = collect(submit(i), &alone[size_t(i)]) && done;
      std::vector<std::shared_ptr<Job>> jobs;
      for (int i = 0; i < kRequests; ++i) jobs.push_back(submit(i));
      for (int i = 0; i < kRequests; ++i) done = collect(jobs[size_t(i)], &at_once[size_t(i)]) && done;
    }
    const long ran = shared_rounds_reported(log.finish());
    check(done && at_once == alone,
          "the scheduler, " + tag + ": four requests at once, each the reply it gives alone (" + std::to_string(ran) +
              " rounds of several sessions)");
    if (!drafted || !c.adaptive)
      check(ran >= 32, "the scheduler, " + tag + ": their sessions shared rounds (" + std::to_string(ran) + ")");
  }
}

// ---- prompt passes at Inkling-2-Mini's head shape ----------------------------------------------------------------

// Gates 2 and 3 on the prompt passes of a file with Inkling-2-Mini's heads (head dim 128, three query heads a KV head,
// relative dim 16), whose layers take kernels no other tiny file reaches.  A 2,100-token prompt in passes of 1,024
// rows, the far kernel in the passes of 2^20 rows times far keys or more (option attn_far_pairs, named here: a GPU's
// own table names its count, and a GPU without one runs no far kernel): the second pass is far enough into a layer
// without a sliding window for the layer to lend its rows' softmax state to the far kernel (rel_far_pass), the first
// pass and the last (52 rows) run on one kernel.  And in passes of 1,000 rows, where a row's group of 16 rows, and so
// the key tiles the far kernel takes of it, are others.  In each size, against the options' defaults with that count
// (the GPU's table's block, else the KV head's group with 64 rows of each head; the far kernel, the warp prep): the far
// kernel off (attn_far_tiles=0) and in every pass whose last row has a far key (attn_far_pairs=1: the first pass, which
// starts before the bias extent, and the last), a head a block (attn_gqa_block=0), the group's blocks of 64 rows a
// head, 12 warps (attn_gqa_block=1) and the block prep (attn_prep_warp=0) give the logits after 16 greedy tokens bit
// for bit, those tokens, and the bytes of the checkpoint at the prompt's end (every position's K and V of every visit,
// which a row's attention in the visits before it decides); and with the defaults and with every Q8_0 projection on
// the per-row INT8 kernels (i8_row=2), the generic layers (fusion=0) the tokens and the two pass sizes each other's
// logits and tokens (contract K).  Over binary16 and FP8 caches.
void test_heads_prompt_passes(const std::string& model, const std::string& what) {
  std::vector<int32_t> prompt(2100);
  for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(10 + (i * 37 + (i / 17) * 13) % 240);
  struct Passes {
    std::vector<int32_t> tokens;
    std::vector<float> logits;
    std::vector<uint8_t> state;
  };
  const std::string pairs = "attn_far_pairs=1048576";  // the far kernel's passes, on any GPU
  auto run = [&](int kv, int chunk, const std::string& opts) {
    const LoadOpts o{.max_ctx = 2304,
                     .prefill_chunk = chunk,
                     .kv = kv,
                     .kv_method = "exact",
                     .backend_opts = opts.empty() ? pairs : pairs + "," + opts};
    auto e = load_engine(model, "cuda", o);
    if (e->prefill_chunk() != chunk) throw std::runtime_error("prefill_chunk " + std::to_string(chunk) + " not taken");
    Session s(e.get());
    std::string err;
    if (!s.init(&err)) throw std::runtime_error("session init: " + err);
    Passes p;
    p.tokens = run_gen(s, prompt, 16, false);
    p.logits.resize(size_t(e->model().desc().vocab));
    if (e->api()->logits(s.seq(), 0, p.logits.data()) != 0) throw std::runtime_error("logits failed");
    p.state = checkpoint_bytes(s, prompt, int(prompt.size()));
    return p;
  };
  auto same_logits = [](const Passes& a, const Passes& b) {
    return a.logits.size() == b.logits.size() &&
           std::memcmp(a.logits.data(), b.logits.data(), a.logits.size() * sizeof(float)) == 0;
  };
  for (const int kv : {FLYX_KV_16, FLYX_KV_FP8}) {
    const std::string tag = what + (kv == FLYX_KV_FP8 ? ", FP8 K/V" : ", binary16 K/V");
    Passes first[2];
    for (const int chunk : {1024, 1000}) {
      const std::string rows = std::to_string(chunk) + "-row passes";
      const Passes want = run(kv, chunk, "");
      check(want.tokens.size() == 16 && !want.state.empty(), tag + ": a 2,100-token prompt in " + rows);
      for (const char* opt :
           {"attn_far_tiles=0", "attn_far_pairs=1", "attn_gqa_block=0", "attn_gqa_block=1", "attn_prep_warp=0"}) {
        const Passes got = run(kv, chunk, opt);
        check(same_logits(got, want) && same_tokens(got.tokens, want.tokens) && got.state == want.state,
              tag + ", " + rows + ": " + opt + " == the options' defaults with " + pairs +
                  ", logits, tokens and the checkpoint's bytes");
      }
      // Gate 2 and contract K, the per-row INT8 kernels on their layers by shape (the defaults: none of this file's)
      // and on every Q8_0 projection (i8_row=2)
      for (const int i8 : {0, 1}) {
        const std::string o = i8 ? "i8_row=2" : "", how = i8 ? ", i8_row=2" : "";
        const Passes got = i8 ? run(kv, chunk, o) : want;
        check(same_tokens(run(kv, chunk, i8 ? o + ",fusion=0" : "fusion=0").tokens, got.tokens),
              tag + ", " + rows + how + " Gate 2: fusion=0 == fusion=1");
        if (chunk == 1024) first[i8] = got;
        else
          check(same_logits(got, first[i8]) && same_tokens(got.tokens, first[i8].tokens),
                tag + how + " Class K: passes of 1,000 rows == passes of 1,024 rows, logits and tokens");
      }
    }
  }
}

// A low-bit copy in host memory (kv_gpu = 0, kv_copy_gpu = 0): a prompt pass stages its writes of the copy, whole
// groups of 16 positions from its first, and takes a group it starts or ends inside from the host first.  A
// 320-token prompt in passes of 20 rows, which start 4, 8 and 12 positions into a group and end inside one; a reply
// of 9 tokens, whose rounds write the copy direct; then the conversation continued to 368 tokens, whose passes start
// inside the group the reply's rounds wrote into.  The rounds read the copy alone (strata_denom=0), so a position's
// wrong code shows in the tokens.  Against the same requests with the copy on the device, which every kernel writes
// direct: both replies and where the second request resumed; the same with the block prep (attn_prep_warp=0) for head
// dim 128's warp prep, and the two preps' checkpoints at the two prompts' ends bit for bit (16 divides both: the
// copy's words and grids of whole groups are among them).  A checkpoint holds a copy the session keeps in host memory,
// not the one a plan places on the device (saved_copy: that one is made again from the exact K/V after a load), so the
// device copy's checkpoints are not among the bytes compared.
void test_heads_hosted_copy(const std::string& model, const std::string& what) {
  const std::vector<int32_t> asked = seeded_prompt(320, 10, 7);
  struct Turns {
    std::vector<int32_t> said, then;
    std::vector<uint8_t> state, state_then;
    int resumed = 0;
    std::string reuse;
  };
  auto turns = [&](Engine& e) {
    Session s(&e);
    std::string err;
    if (!s.init(&err)) throw std::runtime_error("session init: " + err);
    Turns t;
    t.said = run_gen(s, asked, 9, false);
    t.state = checkpoint_bytes(s, asked, int(asked.size()));
    std::vector<int32_t> more = asked;
    more.insert(more.end(), t.said.begin(), t.said.end());
    while (more.size() < 368) more.push_back(int32_t(12 + (more.size() * 17) % 230));
    GenerateResult res;
    t.then = run_gen(s, more, 9, false, {}, -1, &res);
    t.resumed = res.usage.reused_tokens;
    t.reuse = res.reuse;
    t.state_then = checkpoint_bytes(s, more, int(more.size()));
    return t;
  };
  for (const int kv : {FLYX_KV_16, FLYX_KV_FP8}) {
    const std::string tag = what + (kv == FLYX_KV_FP8 ? ", FP8 K/V" : ", binary16 K/V");
    const std::string copy_only = "strata_denom=0";
    auto engine = [&](bool hosted, const std::string& opts) {
      LoadOpts o{.prefill_chunk = 20, .kv = kv, .kv_method = "strata", .backend_opts = opts};
      if (hosted) o.kv_gpu = 0, o.kv_copy_gpu = 0, o.kv_ram = 256ll << 20;
      return load_engine(model, "cuda", o);
    };
    const Turns direct = turns(*engine(false, copy_only));
    const Turns staged = turns(*engine(true, copy_only));
    const Turns staged_block = turns(*engine(true, copy_only + ",attn_prep_warp=0"));
    check(direct.said.size() == 9 && direct.then.size() == 9 && direct.resumed > 320 && direct.resumed % 16 != 0,
          tag + ": the continued conversation's passes start inside a group of 16 positions, after the reply's "
                "rounds (" + direct.reuse + ", " + std::to_string(direct.resumed) + " reused)");
    for (const auto& [got, how] : {std::pair{&staged, "the warp prep"}, std::pair{&staged_block, "the block prep"}})
      check(same_tokens(got->said, direct.said) && same_tokens(got->then, direct.then) &&
                got->resumed == direct.resumed,
            tag + ": a copy in host memory, passes off the groups of 16 positions, " + how +
                " == the copy on the device, both replies");
    check(staged.state.size() > direct.state.size() && staged_block.state == staged.state &&
              staged_block.state_then == staged.state_then,
          tag + ": a copy in host memory, the block prep's checkpoints == the warp prep's, the copy among their bytes");
  }
}

// A checkpoint's rings in host memory after the checkpoint (flyx_seq::ckp_late; docs/design/architecture.md,
// Checkpoints of a ring): checkpoint() copies the recurrent state at once and leaves the rings' sinks and windows where
// the rings hold them, until something would write over them.  A sequence at the end of `prompt` under rounds of
// `drafts` drafts (0: plain decoding; -1: the engine's widest), against a checkpoint of that position saved at once
// (snapshot_save reads the rings, nothing written since).  The same bytes from a checkpoint saved
//   * after rounds that went round the rings (`reply` tokens: its copy ahead of the round that would have reached its
//     window), alone and, by plain rounds where the engine has them, together with a sequence at the end of `beside`
//     (launch_batch: a drafter's context is written for those rows too);
//   * after the request's end and then such rounds;
//   * after a restore that found its rings still to copy, and after a rewind into the rounds that followed it;
//   * inside the prompt, half way, after the prefill passes that went on to the prompt's end (its copy ahead of the
//     pass that would have reached its window);
//   * after another checkpoint's restore (its copy ahead of the rings written whole);
// and the rounds after each give the reply's tokens.  One given up (checkpoint_drop) is not restored.  Returns the
// rounds of two sequences it launched.
int late_checkpoints(Engine* e, const std::vector<int32_t>& prompt, const std::vector<int32_t>& beside, int drafts,
                     int reply, const std::string& what) {
  const auto* api = e->api();
  auto must = [&](bool ok, const char* at) {
    if (!ok) throw std::runtime_error(what + ": " + at + ": " + api->last_error());
  };
  const flyx_gen_params g = greedy_params();
  struct Seq {
    std::unique_ptr<Session> s;
    int start = 0, position = 0;  // the prompt's end, and where its rounds have come to
    int32_t first = 0, next = 0;  // the inputs there
    std::vector<uint8_t> at_once;
  };
  auto begin = [&](const std::vector<int32_t>& p) {
    Seq q;
    q.s = prompted_session(e, p, g, what, &q.position, &q.next);
    q.start = q.position;
    q.first = q.next;
    return q;
  };
  auto saved_at = [&](flyx_seq* seq, int c, int pos) {  // slot c's checkpoint (of position pos) as snapshot_save writes it
    uint64_t bytes = 0;
    must(api->snapshot_bytes(seq, c, 0, &bytes) == 0, "snapshot_bytes");
    std::vector<uint8_t> out(static_cast<size_t>(bytes));
    void* at = out.data();
    const flyx_host_pieces pieces{&at, 1, 0, std::max<uint64_t>(4096, bytes)};
    must(api->snapshot_save(seq, c, 0, &pieces, bytes) == pos, "snapshot_save");
    return out;
  };
  auto keep = [&](Seq& q, int c) {
    must(api->checkpoint(q.s->seq(), c) == q.start, "a checkpoint at the prompt's end");
  };
  auto saved = [&](Seq& q, int c) { return saved_at(q.s->seq(), c, q.start); };
  auto took = [](Seq& q, const flyx_round_result& r, std::vector<int32_t>* out) {
    out->insert(out->end(), r.tokens, r.tokens + r.n_tokens);
    q.position = r.position;
    if (r.n_tokens > 0) q.next = r.tokens[r.n_tokens - 1];
  };
  // Rounds until the sequence is `tokens` past the prompt's end, or further: their tokens.
  auto rounds = [&](Seq& q, flyx_plan* plan, int tokens) {
    std::vector<int32_t> out;
    while (q.position < q.start + tokens) {
      flyx_round_result r{};
      const DecodeHome home(e, *q.s, what);
      must(api->launch(plan, q.s->seq(), &g) == 0 && api->read(q.s->seq(), &r) == 0, "a round");
      took(q, r, &out);
    }
    return out;
  };
  auto back = [&](Seq& q, int c) {
    must(api->restore(q.s->seq(), c, q.first) == q.start, "the checkpoint restored");
    q.position = q.start;
    q.next = q.first;
  };
  // `got` against the reply `want` from its token `from` on: the same tokens, as far as both go.
  auto agree = [](const std::vector<int32_t>& got, const std::vector<int32_t>& want, size_t from) {
    const auto n = std::ptrdiff_t(std::min(got.size(), want.size() - std::min(from, want.size())));
    return n > 0 && std::equal(got.begin(), got.begin() + n, want.begin() + std::ptrdiff_t(from));
  };
  flyx_plan* plan = drafts < 0 ? e->round_plan(e->widths().size() - 1) : round_plan_of(*e, drafts);
  Seq q = begin(prompt);
  keep(q, 0);
  q.at_once = saved(q, 0);
  // Round the rings.
  keep(q, 1);
  const std::vector<int32_t> want = rounds(q, plan, reply);
  const bool around = saved(q, 1) == q.at_once;
  // Restored with its rings still to copy (two tokens on), then the reply again.
  back(q, 0);
  keep(q, 2);
  const std::vector<int32_t> few = rounds(q, plan, 2);
  back(q, 2);
  const bool restored = saved(q, 2) == q.at_once && agree(few, want, 0) && agree(rounds(q, plan, reply), want, 0);
  // The request's end, then the reply.  The end of a request that began, as the engine pairs them: the backend
  // refuses an end without its begin (request_boundary).
  back(q, 0);
  must(api->request_boundary(q.s->seq(), 1) == 0, "the request's begin");
  keep(q, 3);
  must(api->request_boundary(q.s->seq(), 0) == 0, "the request's end");
  const bool ended = agree(rounds(q, plan, reply), want, 0) && saved(q, 3) == q.at_once;
  // A rewind into the rounds after it: to where the last of them started, with the input it had.
  back(q, 0);
  keep(q, 1);
  (void)rounds(q, plan, 3);
  const int before = q.position;
  const int32_t anchor = q.next;
  (void)rounds(q, plan, before - q.start + 1);
  must(api->rewind(q.s->seq(), before, anchor) == 1, "a rewind into the last round");
  q.position = before;
  q.next = anchor;
  const bool rewound = agree(rounds(q, plan, reply), want, size_t(before - q.start)) && saved(q, 1) == q.at_once;
  // Inside the prompt, the passes going on past it to the prompt's end: the copy ahead of the pass that would reach
  // the checkpoint's window.  (The passes after it are those of a prompt cut there; the rest of the prompt alone.)
  bool passed = false, crossed = false;
  {
    const int P = int(prompt.size()), half = P / 2;
    auto s = std::make_unique<Session>(e);
    std::string err;
    if (!s->init(&err)) throw std::runtime_error(what + ": session: " + err);
    auto passes = [&](int from, int to, bool last) {
      for (int done = from; done < to;) {
        const int k = std::min(32, to - done);
        const DecodeHome home(e, *s, what);
        must(api->prefill(e->prefill_plan(), s->seq(), prompt.data() + done, k,
                          last && done + k == to ? &g : nullptr) == 0,
             "a prefill pass");
        done += k;
      }
    };
    passes(0, half, false);
    must(api->checkpoint(s->seq(), 0) == half, "a checkpoint inside the prompt");
    const std::vector<uint8_t> at_once = saved_at(s->seq(), 0, half);
    must(api->checkpoint(s->seq(), 1) == half, "a second checkpoint inside the prompt");
    passes(half, P, true);
    flyx_round_result r{};
    must(api->read(s->seq(), &r) == 0, "the first token");
    passed = r.position == P && saved_at(s->seq(), 1, half) == at_once;
    // The prompt's end kept, still in the rings alone, as the one half way is restored.
    for (int c : {2, 3}) must(api->checkpoint(s->seq(), c) == P, "a checkpoint at the prompt's end");
    const std::vector<uint8_t> at_end = saved_at(s->seq(), 2, P);
    api->checkpoint_drop(s->seq(), 3);
    must(api->restore(s->seq(), 0, prompt[size_t(half)]) == half, "the checkpoint half way restored");
    crossed = saved_at(s->seq(), 2, P) == at_end && saved_at(s->seq(), 0, half) == at_once &&
              api->restore(s->seq(), 3, 0) == -1;
  }
  // Plain rounds of two sequences together, round the rings: each one's copy ahead of the batch.
  bool shared = true;
  int launched = 0;
  const bool together = e->widths()[0] == 0;
  if (together) {
    Seq a = begin(prompt), b = begin(beside);
    for (Seq* x : {&a, &b}) {
      keep(*x, 0);
      x->at_once = saved(*x, 0);
      keep(*x, 1);
    }
    flyx_plan* plans[2] = {e->round_plan(0), e->round_plan(0)};
    flyx_seq* seqs[2] = {a.s->seq(), b.s->seq()};
    Session* const sessions[2] = {a.s.get(), b.s.get()};
    const flyx_gen_params* gens[2] = {&g, &g};
    std::vector<int32_t> ta, tb;
    while (a.position < a.start + reply) {
      const DecodeHome home(e, sessions, 2, what);
      must(api->launch_batch(plans, seqs, gens, 2) == 0, "launch_batch");
      ++launched;
      flyx_round_result ra{}, rb{};
      must(api->read(seqs[0], &ra) == 0 && api->read(seqs[1], &rb) == 0, "a shared round's entries");
      took(a, ra, &ta);
      took(b, rb, &tb);
    }
    shared = agree(ta, want, 0) && b.position >= b.start + reply && saved(a, 1) == a.at_once &&
             saved(b, 1) == b.at_once && a.at_once == q.at_once && b.at_once != q.at_once;
  }
  check(want.size() >= size_t(reply) && around && restored && ended && rewound && passed && crossed && shared,
        what + ": a checkpoint's rings copied after it are those copied at once (" + std::to_string(q.at_once.size()) +
            " bytes): past " + std::to_string(reply) + " tokens of rounds" + (around ? "" : " [differ]") +
            ", restored before its copy" + (restored ? "" : " [differs]") + ", past the request's end" +
            (ended ? "" : " [differs]") + ", past a rewind" + (rewound ? "" : " [differs]") +
            ", inside the prompt past the passes to its end" + (passed ? "" : " [differs]") +
            ", past another's restore" + (crossed ? "" : " [differs]") +
            (together ? ", in rounds of two sequences" : ", no plain round to share") + (shared ? "" : " [differ]"));
  return launched;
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
  bool use_rslora = false;
  std::vector<std::pair<std::string, int>> rank_pattern;
  std::vector<std::pair<std::string, double>> alpha_pattern;
  std::map<std::string, std::pair<int, double>> resolved;  // module_key -> (rank, scale); empty => uniform (rank, alpha/rank)
  std::map<std::string, Tensor> t;  // its name in the file -> its shape and values
  const float* at(const std::string& name) const { return t.at(name).v.data(); }
  bool has(const std::string& name) const { return t.count(name) != 0; }
  std::pair<int, double> module_rs(const std::string& module_key) const {
    if (auto it = resolved.find(module_key); it != resolved.end()) return it->second;
    const double s = use_rslora ? double(alpha) / std::sqrt(double(rank)) : double(alpha) / double(rank);
    return {rank, s};
  }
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
  nlohmann::ordered_json cfg = {{"peft_type", "LORA"},
                                {"r", a.rank},
                                {"lora_alpha", a.alpha},
                                {"use_rslora", a.use_rslora},
                                {"target_modules", "all-linear"},
                                {"base_model_name_or_path", "tiny-inkling2"}};
  if (!a.rank_pattern.empty()) {
    nlohmann::ordered_json rp = nlohmann::ordered_json::object();
    for (const auto& [k, v] : a.rank_pattern) rp[k] = v;
    cfg["rank_pattern"] = std::move(rp);
  }
  if (!a.alpha_pattern.empty()) {
    nlohmann::ordered_json ap = nlohmann::ordered_json::object();
    for (const auto& [k, v] : a.alpha_pattern) ap[k] = v;
    cfg["alpha_pattern"] = std::move(ap);
  }
  std::ofstream(dir / "adapter_config.json") << cfg.dump();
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

// The adapter merged into the F32 weight `name` of a model written with f32_linears: W += scale B A, in double
// (per-linear rank and float32 scale matching PEFT's rank_pattern / alpha_pattern / use_rslora).
void merge_adapter(const TinyAdapter& a, const TinySpec& c, const std::string& name, std::vector<float>* w) {
  const int E = c.n_experts, I = c.inter, H = c.H;
  // W [N, K] += s B [N, r] A [r, K]
  auto add = [&](float* W, int N, int K, int r, double s, const float* B, const float* A) {
    if (r <= 0) return;
    const double sf = double(float(s));  // float32 scale as backends apply it
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k) {
        double d = 0;
        for (int j = 0; j < r; ++j) d += double(B[size_t(n) * r + j]) * A[size_t(j) * K + k];
        W[size_t(n) * K + k] = float(double(W[size_t(n) * K + k]) + sf * d);
      }
  };
  if (name == "output.weight") {
    const std::string mk = "language_model.lm_head";
    if (!a.has(mk + ".lora_A.weight")) return;
    const auto [r, s] = a.module_rs(mk);
    return add(w->data(), c.vocab_padded, H, r, s, a.at(mk + ".lora_B.weight"), a.at(mk + ".lora_A.weight"));
  }
  const std::string suffix = ".weight";
  if (name.rfind("blk.", 0) != 0 || name.size() <= suffix.size() || !name.ends_with(suffix)) return;
  const size_t dot = name.find('.', 4);
  const std::string p = "language_model.layers." + name.substr(4, dot - 4) + ".";
  const std::string linear = name.substr(dot + 1, name.size() - dot - 1 - suffix.size());
  for (const AdaptedLinear& l : rel_linears(c))
    if (linear == l.gguf) {
      const std::string mk = p + "attn." + l.tinker;
      if (!a.has(mk + ".lora_A.weight")) return;
      const auto [r, s] = a.module_rs(mk);
      return add(w->data(), l.out, l.in, r, s, a.at(mk + ".lora_B.weight"), a.at(mk + ".lora_A.weight"));
    }
  if (linear == "ffn_gate_up_exps") {  // [E, 2I, H]: an expert's gate rows, then its up rows
    const std::string mk1 = p + "mlp.experts.w1", mk3 = p + "mlp.experts.w3";
    const auto [r1, s1] = a.has(mk1 + ".lora_A.weight") ? a.module_rs(mk1) : std::pair{0, 0.0};
    const auto [r3, s3] = a.has(mk3 + ".lora_A.weight") ? a.module_rs(mk3) : std::pair{0, 0.0};
    for (int e = 0; e < E; ++e) {
      float* W = w->data() + size_t(e) * 2 * I * H;
      if (r1 > 0) add(W, I, H, r1, s1, a.at(mk1 + ".lora_B.weight") + size_t(e) * I * r1, a.at(mk1 + ".lora_A.weight"));
      if (r3 > 0)
        add(W + size_t(I) * H, I, H, r3, s3, a.at(mk3 + ".lora_B.weight") + size_t(e) * I * r3,
            a.at(mk3 + ".lora_A.weight"));
    }
  }
  if (linear == "ffn_down_exps") {  // [E, H, I]
    const std::string mk2 = p + "mlp.experts.w2";
    if (!a.has(mk2 + ".lora_A.weight")) return;
    const auto [r2, s2] = a.module_rs(mk2);
    for (int e = 0; e < E; ++e)
      add(w->data() + size_t(e) * H * I, H, I, r2, s2, a.at(mk2 + ".lora_B.weight"),
          a.at(mk2 + ".lora_A.weight") + size_t(e) * r2 * I);
  }
}

// Variable-rank PEFT adapter exercising rank_pattern, alpha_pattern, use_rslora, r=0 global, rank-0 skipped linears,
// non-multiples of 8 (3, 5) beside multiples of 8 (8, 16), output-only attention (L0 o-only), output-only MoE (L0
// down-only), gate-only MoE (L1 w1+w2), up-only MoE (L2 w3-only), heterogeneous MoE (L3 w1=3,w3=16,w2=5), regex and
// insertion-order precedence (L4/L5), and non-multiple-of-8 head adapter (r=5).
TinyAdapter make_variable_adapter(const TinySpec& c, uint32_t seed) {
  std::mt19937 rng(seed);
  TinyAdapter a;
  a.rank = 0;
  a.alpha = 8.f;
  a.use_rslora = true;
  // Ordered patterns (exact HF PEFT first-match insertion order):
  a.rank_pattern = {
      {"layers.0.attn.wo_ud", 5},       {"layers.0.mlp.experts.w2", 3},
      {"layers.1.attn.wq_du", 3},       {"layers.1.attn.wv_dv", 8},
      {"layers.1.attn.wo_ud", 16},      {"layers.1.attn.gate_attn", 5},
      {"layers.1.mlp.experts.w1", 5},   {"layers.1.mlp.experts.w2", 8},
      {"layers.2.attn.wq_du", 16},      {"layers.2.attn.wk_dv", 5},
      {"layers.2.attn.gate_attn", 3},   {"layers.2.attn.wr_du", 8},
      {"layers.2.mlp.experts.w3", 16},  {"layers.3.attn.wq_du", 8},
      {"layers.3.attn.wk_dv", 3},       {"layers.3.attn.wv_dv", 5},
      {"layers.3.attn.wo_ud", 16},      {"layers.3.attn.gate_attn", 8},
      {"layers.3.attn.wr_du", 3},       {"layers.3.mlp.experts.w1", 3},
      {"layers.3.mlp.experts.w3", 16},  {"layers.3.mlp.experts.w2", 5},
      {"layers\\.5\\..*", 0},           // precedes general layers.[45] regex: disables all of layer 5
      {"layers\\.[45]\\.attn\\.w[qv]_d[uv]", 8},
      {"layers\\.4\\.mlp\\.experts\\.w[12]", 5},
      {"lm_head", 5},
  };
  a.alpha_pattern = {
      {"layers.3.attn.gate_attn", 24.0},  // differs from layers.3.attn.wq_du (same rank 8, distinct scale)
      {"layers.3.mlp.experts.w3", 32.0},
      {"layers\\.1\\.attn\\..*", 12.0},
      {"wo_ud", 20.0},
      {"lm_head", 16.0},
  };
  // Explicit per-linear (rank, alpha) matching the patterns above so merge_adapter verifies exact resolution.
  const std::map<std::string, std::pair<int, double>> want = {
      {"language_model.layers.0.attn.wo_ud", {5, 20.0}},
      {"language_model.layers.0.mlp.experts.w2", {3, 8.0}},
      {"language_model.layers.1.attn.wq_du", {3, 12.0}},
      {"language_model.layers.1.attn.wv_dv", {8, 12.0}},
      {"language_model.layers.1.attn.wo_ud", {16, 12.0}},
      {"language_model.layers.1.attn.gate_attn", {5, 12.0}},
      {"language_model.layers.1.mlp.experts.w1", {5, 8.0}},
      {"language_model.layers.1.mlp.experts.w2", {8, 8.0}},
      {"language_model.layers.2.attn.wq_du", {16, 8.0}},
      {"language_model.layers.2.attn.wk_dv", {5, 8.0}},
      {"language_model.layers.2.attn.gate_attn", {3, 8.0}},
      {"language_model.layers.2.attn.wr_du", {8, 8.0}},
      {"language_model.layers.2.mlp.experts.w3", {16, 8.0}},
      {"language_model.layers.3.attn.wq_du", {8, 8.0}},
      {"language_model.layers.3.attn.wk_dv", {3, 8.0}},
      {"language_model.layers.3.attn.wv_dv", {5, 8.0}},
      {"language_model.layers.3.attn.wo_ud", {16, 20.0}},
      {"language_model.layers.3.attn.gate_attn", {8, 24.0}},
      {"language_model.layers.3.attn.wr_du", {3, 8.0}},
      {"language_model.layers.3.mlp.experts.w1", {3, 8.0}},
      {"language_model.layers.3.mlp.experts.w3", {16, 32.0}},
      {"language_model.layers.3.mlp.experts.w2", {5, 8.0}},
      {"language_model.layers.4.attn.wq_du", {8, 8.0}},
      {"language_model.layers.4.attn.wv_dv", {8, 8.0}},
      {"language_model.layers.4.mlp.experts.w1", {5, 8.0}},
      {"language_model.layers.4.mlp.experts.w2", {5, 8.0}},
      {"language_model.lm_head", {5, 16.0}},
  };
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
  auto emit_if = [&](const std::string& mk, auto&& fn) {
    auto it = want.find(mk);
    if (it == want.end() || it->second.first <= 0) return;
    const int r = it->second.first;
    const double al = it->second.second;
    a.resolved[mk] = {r, al / std::sqrt(double(r))};
    fn(r);
  };
  for (int i = 0; i < c.n_phys; ++i) {
    const std::string p = "language_model.layers." + std::to_string(i) + ".";
    for (const AdaptedLinear& l : rel_linears(c))
      emit_if(p + "attn." + l.tinker, [&](int r) {
        add(p + "attn." + l.tinker + ".lora_A.weight", {r, l.in}, 0.08f);
        add(p + "attn." + l.tinker + ".lora_B.weight", {l.out, r}, 0.06f);
      });
    for (const char* w : {"w1", "w3"})
      emit_if(p + "mlp.experts." + w, [&](int r) {
        add(p + "mlp.experts." + w + ".lora_A.weight", {1, r, c.H}, 0.08f);
        add(p + "mlp.experts." + w + ".lora_B.weight", {c.n_experts, c.inter, r}, 0.06f);
      });
    emit_if(p + "mlp.experts.w2", [&](int r) {
      add(p + "mlp.experts.w2.lora_A.weight", {c.n_experts, r, c.inter}, 0.08f);
      add(p + "mlp.experts.w2.lora_B.weight", {1, c.H, r}, 0.06f);
    });
  }
  emit_if("language_model.lm_head", [&](int r) {
    add("language_model.lm_head.lora_A.weight", {r, c.H}, 0.08f);
    add("language_model.lm_head.lora_B.weight", {c.vocab_padded, r}, 0.06f);
  });
  return a;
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
// The float64 backend's run alone holds it against the merged model and its drafted rounds (the CUDA runs do not
// repeat them).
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
  for (const char* opts : {"fusion=0", "graphs=0"}) {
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

// ---- --lora on wide rounds, the far key tiles, the loop controllers and rounds of several sequences ----------------
//
// A block with an adapter runs the generic layer of its linears, the adapters' kernels beside them, whatever the
// rows (regions/layers.cpp rel_attn_layer and moe_layer): a wide round's 17 to FLYX_MAX_WIDE_ROWS rows too, where
// the blocks without one keep their fused layers and a head that scores such a round's rows at once adds its
// adapter to them at once (head_gemm).  What the attention's kernels do with a row's keys does not ask for the
// block's layer: an adapted attention's rows take their far key tiles on tensor cores as option attn_round_far says.
// The loop gate controllers of a prompt pass run together in the fused attention layer alone (option
// loop_ctrl_stack): an adapted attention's run a launch each.  And a stack with any adapter shares no round
// (regions/batch_rel.cpp rel_model): launch_batch runs its sequences one after the other.  The cases below run the
// adapted models on those paths, with all of an adapter and with each of its parts alone, against the float64 backend
// with the same adapter, and read which path ran from the backend's own answers and report.

// A part of an adapter, an adapter of its own: the tensors of make_adapter's whose names hold `part` (every layer's
// attention linears, its routed experts, the head, or all of them), and what a check calls it.
struct AdapterPart {
  const char* what;
  const char* part;
  const char* tag;  // in its directory's name
};
constexpr AdapterPart kOnAttention{"an adapter on the attention's linears", ".attn.", "attn"},
    kOnExperts{"an adapter on the routed experts", ".mlp.experts.", "experts"},
    kOnHead{"an adapter on the head", "lm_head", "head"}, kOnAll{"an adapter on every linear", "", "all"};

// That part of make_adapter(spec, seed), written as PEFT writes an adapter: its directory.
std::string write_adapter_part(const std::filesystem::path& dir, const std::string& name, const TinySpec& spec,
                               uint32_t seed, const AdapterPart& p) {
  const TinyAdapter a = make_adapter(spec, seed);
  TinyAdapter part;
  part.rank = a.rank;
  part.alpha = a.alpha;
  for (const auto& [tensor, t] : a.t)
    if (tensor.find(p.part) != std::string::npos) part.t[tensor] = t;
  const std::string to = (dir / (name + "_" + std::to_string(seed) + "_" + p.tag)).string();
  write_adapter(to, part);
  return to;
}

// The float64 backend's greedy reply of n tokens to `prompt` on `e` (the prompt's choice first), and the reply's
// room: the least distance, over its tokens, between the logit of the token chosen and the next highest one.  A
// backend whose logits lie nearer the float64 ones than half of that makes the same choices.  (That backend keeps
// the logits a prompt pass chooses from at the pass's last row, a round's from row 0.)
std::vector<int32_t> reply_with_room(Engine& e, const std::vector<int32_t>& prompt, int n, double* room) {
  Session s(&e);
  std::string err;
  if (!s.init(&err)) throw std::runtime_error("session init: " + err);
  const auto* api = e.api();
  const flyx_gen_params plain = greedy_params();
  const int last = prefill_in_passes(e, s, prompt, e.prefill_chunk(), plain);  // the rows of the prompt's last pass
  flyx_round_result r{};
  if (api->read(s.seq(), &r)) throw std::runtime_error(api->last_error());
  std::vector<float> logits(static_cast<size_t>(e.model().desc().vocab));
  std::vector<int32_t> reply;
  *room = INFINITY;
  for (int i = 0; i < n; ++i) {
    if (r.n_tokens != 1 || api->logits(s.seq(), i == 0 ? last - 1 : 0, logits.data()))
      throw std::runtime_error("a reference round");
    reply.push_back(r.tokens[0]);
    float first = -INFINITY, second = -INFINITY;
    for (const float x : logits) {
      if (x > first) {
        second = first;
        first = x;
      } else if (x > second) {
        second = x;
      }
    }
    if (logits[size_t(r.tokens[0])] != first)
      throw std::runtime_error("a reference round's logits are not those its token was chosen from");
    *room = std::min(*room, double(first) - double(second));
    if (i + 1 < n && (api->launch(e.round_plan(0), s.seq(), &plain) || api->read(s.seq(), &r)))
      throw std::runtime_error(api->last_error());
  }
  return reply;
}

// The tokens test_wide_round_rows decodes after a prompt: its choice, a wide round's rows and two plain rounds.
constexpr int kLoraReply = 1 + FLYX_MAX_WIDE_ROWS + 2;

// Rounds of several sequences on a model with the adapter `lora` (launch_batch).  A stack with an adapter shares no
// round (regions/batch_rel.cpp rel_model: the shared rounds' kernels take none), so its sequences run a round one
// after the other, each what its rounds alone give it (its ring entries, the bytes of a checkpoint): three plain
// sequences for 23 rounds, the first with the prompt that `want` is the float64 backend's reply to with the same
// adapter, and so with that reply's tokens; four that draft three tokens a round with DSpark (16 rows); a round of
// 15 lookup drafts beside a plain one.  By the backend's report as the model closes it ran no round with its
// sequences' rows together.
void test_lora_serial(const std::filesystem::path& dir, const std::filesystem::path& model, const std::string& lora,
                      const std::filesystem::path& dspark, const std::string& what,
                      const std::vector<int32_t>& prompt, const std::vector<int32_t>& want) {
  constexpr int kRounds = 23;
  StderrCapture log(dir / "lora_serial_rounds.log");
  std::vector<std::vector<int32_t>> said;
  {
    auto e = load_engine(model.string(), "cuda",
                         {.speculative = true,
                          .lookup = true,
                          .prefill_chunk = 32,
                          .width = kChosen,
                          .drafter = "dspark",
                          .drafter_files = {dspark.string()},
                          .verbose = 1,
                          .lora = lora});
    const flyx_gen_params greedy = greedy_params();
    flyx_plan* plain = round_plan_of(*e, 0);
    (void)shared_rounds(e.get(),
                        {{prompt, plain, 0, greedy},
                         {seeded_prompt(16, 30, 11), plain, 0, greedy},
                         {seeded_prompt(9, 50, 13), plain, 0, greedy}},
                        what + ": three plain sequences", kRounds, -1, -1, -1, false, &said);
    std::vector<RoundMember> fours;
    for (int i = 0; i < 4; ++i)
      fours.push_back({seeded_prompt(9 + 2 * i, 30 + 7 * i, 3 + 2 * i), round_plan_of(*e, 3), 0, greedy});
    (void)shared_rounds(e.get(), fours, what + ": four sequences of three DSpark drafts (16 rows)", 10);
    (void)shared_rounds(e.get(),
                        {{seeded_prompt(20, 10, 7), lookup_plan_of(*e, 15), 15, greedy},
                         {seeded_prompt(16, 30, 11), plain, 0, greedy}},
                        what + ": a lookup round of 15 drafts beside a plain one", 4);
  }
  const std::string report = log.finish();
  const long together = shared_rounds_reported(report);
  check(said.size() == 3 && want.size() == size_t(kRounds) + 1 && same_tokens(said[0], want),
        what + ": the first sequence's tokens of those rounds == float64 cpu_ref with it");
  check(together == 0,
        what + ": no round of several sequences ran their rows together (" + std::to_string(together) + ")");
}

// The least room (reply_with_room) of a float64 reply the CUDA backend's tokens are held to, token for token.  The
// tiny models' logits lie close, and the CUDA backend's, of bf16 activations, lie 0.013 to 0.04 from the float64
// backend's at best, the distance between a reply's first two logits moving by about 0.01 and by up to 0.044 (RTX
// PRO 6000): make_adapter's seed 9009, test_lora's, on the attention's linears alone leaves two logits 0.00011
// apart at the reply's eleventh token, and the CUDA backend chooses the other one there.  The cases' adapters are
// of seeds whose replies have the room, and which the CUDA backend decodes.
constexpr double kLoraRoom = 0.03;

// The adapted bf16 model beyond test_lora's rounds, with a part of an adapter (the
// attention's linears, the routed experts, the head) or with all of one.  The float64 backend with the adapter
// decodes other tokens than the model without it, and the CUDA backend decodes the float64 backend's: plain (Gate
// 3), with the generic layers (Gate 2), and drafted by DSpark at the widths the engine chooses, with lookup rounds;
// sampled, the drafted rounds give plain decoding's tokens (Gate 4).  One sequence's wide lookup rounds of 32, 48
// and 64 rows are given the float64 backend's reply and leave what plain rounds leave (test_wide_round_rows: R; an
// adapted block the generic layer of those rows, the others their fused ones).  And no round is shared
// (test_lora_serial).
void test_lora_part(const std::filesystem::path& dir, const TinySpec& spec, const std::vector<int32_t>& prompt,
                    const std::filesystem::path& bf16_gguf, const std::filesystem::path& dspark,
                    const AdapterPart& part, uint32_t seed, const std::vector<int32_t>& unadapted) {
  const std::string what = part.what;
  const std::string lora = write_adapter_part(dir, "tinker_adapter", spec, seed, part);
  double room = 0;
  const auto want =
      reply_with_room(*load_engine(bf16_gguf.string(), "cpu_ref", {.lora = lora}), prompt, kLoraReply, &room);
  check(want.size() == size_t(kLoraReply) && room >= kLoraRoom,
        what + ": the float64 backend's reply with it keeps its first two logits apart (" + std::to_string(room) +
            " at the nearest)");
  check(want != unadapted, what + " changes the bf16 model's tokens");
  const std::vector<int32_t> want24(want.begin(), want.begin() + 24), want48(want.begin(), want.begin() + 48);
  auto cu = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32, .lora = lora});
  auto generic =
      load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32, .backend_opts = "fusion=0", .lora = lora});
  auto chosen = load_engine(bf16_gguf.string(), "cuda",
                            {.speculative = true,
                             .lookup = true,
                             .prefill_chunk = 32,
                             .width = kChosen,
                             .drafter = "dspark",
                             .drafter_files = {dspark.string()},
                             .lora = lora});
  check(same_tokens(fresh_gen(*cu, prompt, 48), want48), what + ": cuda greedy == float64 cpu_ref with it");
  check(same_tokens(fresh_gen(*generic, prompt, 48), want48), what + " Gate 2: fusion=0 == float64 cpu_ref with it");
  check(chosen->adaptive_plan(0) != nullptr && same_tokens(fresh_gen(*chosen, prompt, 48), want48),
        what + ", Gate 4: DSpark at the widths the engine chooses + lookup greedy == float64 cpu_ref with it");
  check(same_tokens(fresh_gen(*chosen, prompt, 48, true), fresh_gen(*cu, prompt, 48, true)),
        what + ", Gate 4: DSpark at the widths the engine chooses + lookup sampled+penalties == plain");
  test_lora_serial(dir, bf16_gguf, lora, dspark, what, prompt, want24);
  test_wide_round_rows(bf16_gguf, what, prompt, "", FLYX_KV_16, lora, &want);
}

void test_lora_rounds(const std::filesystem::path& dir, const TinySpec& spec, const std::vector<int32_t>& prompt,
                      const std::filesystem::path& bf16_gguf, const std::filesystem::path& dspark) {
  std::printf("Inkling-2 with an adapter: its parts, wide rounds, chosen widths, several sequences\n");
  const auto unadapted = fresh_gen(*load_engine(bf16_gguf.string(), "cpu_ref"), prompt, kLoraReply);
  for (const auto& [part, seed] : {std::pair{kOnAttention, 9156u}, std::pair{kOnExperts, 9456u},
                                   std::pair{kOnHead, 9158u}, std::pair{kOnAll, 9380u}})
    test_lora_part(dir, spec, prompt, bf16_gguf, dspark, part, seed, unadapted);
}

// The wide rounds' run with an adapter (inkling2_test WORK_DIR cuda --wide-rounds), on the file test_wide_rounds wrote
// (every dense projection Q8_0 beside NVFP4 and Q8_0 experts), whose head scores a wide round's rows at once.  With
// each part of an adapter and with all of it: four sequences of three DSpark drafts get what they get alone, in no
// round with their rows together (a model with an adapter shares none); and one sequence's wide lookup rounds of 32, 48
// and 64 rows leave what plain rounds leave (test_wide_round_rows: its adapted blocks the generic layers of those rows,
// the others the fused layers of a wide round, the head's adapter on the rows the head scores at once), with the
// launches of 32 rows and with the generic layers.
void test_lora_wide_rounds(const std::filesystem::path& dir, const TinySpec& spec,
                           const std::vector<int32_t>& prompt) {
  std::printf("Inkling-2 wide rounds with an adapter\n");
  const auto path = dir / "tiny_inkling2_q8_proj.gguf", dspark = dir / "dspark-tiny-q8.gguf";
  write_tiny_dspark(dspark, spec, true, 4004);
  const std::string q8exact = "moe_nvfp4_rounds=q8,moe_situ=exact,";
  const flyx_gen_params greedy = greedy_params();
  for (const AdapterPart& part : {kOnAttention, kOnExperts, kOnHead, kOnAll}) {
    const std::string what = std::string("Q8_0 projections, ") + part.what;
    const std::string lora = write_adapter_part(dir, "tinker_adapter", spec, 9009, part);
    StderrCapture log(dir / "lora_shared_rounds.log");
    {
      auto e = load_engine(path.string(), "cuda",
                           {.speculative = true,
                            .lookup = true,
                            .prefill_chunk = 32,
                            .width = kChosen,
                            .drafter = "dspark",
                            .drafter_files = {dspark.string()},
                            .verbose = 1,
                            .lora = lora});
      std::vector<RoundMember> fours;
      for (int i = 0; i < 4; ++i)
        fours.push_back({seeded_prompt(9 + 2 * i, 30 + 7 * i, 3 + 2 * i), round_plan_of(*e, 3), 0, greedy});
      (void)shared_rounds(e.get(), fours, what + ": four sequences of three DSpark drafts (16 rows)", 10);
    }
    const std::string report = log.finish();
    check(shared_rounds_reported(report) == 0,
          what + ": no round with its sequences' rows together (" +
              std::to_string(shared_rounds_reported(report)) + ")");
    for (const std::string& o : {std::string("round_wide=32"), std::string("round_wide=16,fusion=0")})
      test_wide_round_rows(path, what + " (" + o + ")", prompt, q8exact + o, FLYX_KV_16, lora);
  }
}

// One round of the engine's widest lookup plan of FLYX_MAX_ROWS rows or fewer against the float64 backend's reply
// `want` to `prompt`, teacher-forced: after the prompt (in the engine's passes), whose choice counts where it is
// want[0], the round's rows read want[0] and the drafts want[1..], and each counts where the highest of its logits is
// the reference's next token.  *of: the choices counted.
int forced_round_matches(Engine& e, const std::vector<int32_t>& prompt, const std::vector<int32_t>& want, int* of) {
  int k = -1;
  for (size_t i = 0; i < e.lookup_widths().size(); ++i)
    if (e.lookup_widths()[i] < FLYX_MAX_ROWS && (k < 0 || e.lookup_widths()[i] > e.lookup_widths()[size_t(k)]))
      k = int(i);
  if (k < 0) throw std::runtime_error("no lookup round of FLYX_MAX_ROWS rows or fewer");
  const int drafts = e.lookup_widths()[size_t(k)], rows = drafts + 1;
  if (want.size() < size_t(rows) + 1) throw std::runtime_error("a reference reply shorter than the round");
  Session s(&e);
  std::string err;
  if (!s.init(&err)) throw std::runtime_error("session init: " + err);
  if (!test::publish_session_decode_home(s, &err)) throw std::runtime_error(err);
  const auto* api = e.api();
  const int vocab = e.model().desc().vocab, prefix = int(prompt.size());
  const flyx_gen_params plain = greedy_params();
  flyx_round_result r{};
  prefill_in_passes(e, s, prompt, e.prefill_chunk(), plain);
  if (api->read(s.seq(), &r)) throw std::runtime_error(api->last_error());
  int agree = r.n_tokens == 1 && r.tokens[0] == want[0];
  // The reference's first token the round's first input whatever the prompt's choice was: a plain round, then back
  // before it with that token the anchor.
  if (api->launch(e.round_plan(0), s.seq(), &plain) || api->read(s.seq(), &r))
    throw std::runtime_error(api->last_error());
  if (api->rewind(s.seq(), prefix, want[0]) != 1) throw std::runtime_error("rewinding to the prompt's end");
  flyx_gen_params given = plain;
  given.drafts = want.data() + 1;
  given.n_drafts = drafts;
  given.drafts_at = prefix + 1;
  if (api->launch(e.lookup_plan(size_t(k)), s.seq(), &given) || api->read(s.seq(), &r))
    throw std::runtime_error(api->last_error());
  std::vector<float> logits(static_cast<size_t>(vocab));
  for (int row = 0; row < rows; ++row) {
    if (api->logits(s.seq(), row, logits.data())) throw std::runtime_error(api->last_error());
    agree += int(std::max_element(logits.begin(), logits.end()) - logits.begin()) == want[size_t(row) + 1];
  }
  *of = rows + 1;
  return agree;
}

// The far key tiles of a round's rows on tensor cores (option attn_round_far: other bits for the rows that take
// them) with an adapter, on the file of Inkling-2-Mini's head shape after a prompt past position 47, where this
// file's rows have such tiles from the first.  With all of an adapter and with it on the attention's linears alone
// (the generic attention layer, whose rows take the tiles as the fused layer's do), at the options' defaults and with
// the tiles from the first (attn_round_far=1): the prompt's choice and a
// round's rows against the float64 backend with the same adapter, teacher-forced (this file's criterion against
// the reference: main()), and the fused boundaries decode the generic layers' tokens.  The option moves the logits
// of the rounds after the prompt (its rows took the far kernel), and a wide lookup round's rows with the tiles
// leave what plain rounds leave.
// A table's count, past 4,300 tokens (where a round's rows take far tiles at the count a table names): a stack with
// an adapter on the attention's linears takes the count by the option alone.  With the RTX PRO 6000 Blackwell Server
// Edition's table named (tuning=rtxpro6000, whose count the load without an adapter prints among its options with
// -v), so that the rule is held on every GPU that table's kernels run on: without the option the stack's rounds'
// logits are those of attn_round_far=0 bit for bit and the load says so with -v, and with the count named by the
// option they are others; with an adapter on the routed experts alone the stack takes the table's count, as without
// one.  Each way, the option's too, the fused boundaries decode the generic layers' tokens.  A build without that
// table's kernels for the loaded code refuses the name: there the fused boundaries are held to the generic layers'
// tokens after the same prompt with the GPU's own table, and the checks of the count are passed over.
void test_lora_far_tiles(const std::filesystem::path& dir, const TinySpec& heads,
                         const std::filesystem::path& model) {
  std::printf("Inkling-2 Mini's heads with an adapter: the far key tiles of a round's rows\n");
  const std::vector<int32_t> past = seeded_prompt(56, 11, 7), far_past = seeded_prompt(4300, 10, 37, 240);
  const std::string far_opt = "attn_round_far=1";
  for (const AdapterPart& part : {kOnAll, kOnAttention}) {
    const std::string what = std::string("Mini's heads, ") + part.what;
    const std::string lora = write_adapter_part(dir, "tinker_adapter_mini_heads", heads, 9011, part);
    const auto want = fresh_gen(*load_engine(model.string(), "cpu_ref", {.prefill_chunk = 64, .lora = lora}), past, 24);
    for (const std::string& opts : {std::string(), far_opt}) {
      const std::string how = opts.empty() ? ", the options' defaults" : ", far tiles from the first";
      auto scored = load_engine(model.string(), "cuda",
                                {.speculative = true,
                                 .lookup = true,
                                 .prefill_chunk = 64,
                                 .backend_opts = opts,
                                 .lora = lora});
      auto fused = load_engine(model.string(), "cuda", {.prefill_chunk = 64, .backend_opts = opts, .lora = lora});
      auto generic = load_engine(model.string(), "cuda",
                                 {.prefill_chunk = 64,
                                  .backend_opts = opts.empty() ? "fusion=0" : opts + ",fusion=0",
                                  .lora = lora});
      int of = 0;
      const int agree = forced_round_matches(*scored, past, want, &of);
      check(agree * 6 >= of * 5,
            what + how + ": cuda teacher-forced vs float64 cpu_ref with it, the prompt's choice and a round's rows (" +
                std::to_string(agree) + "/" + std::to_string(of) + ")");
      const auto got = fresh_gen(*fused, past, 48);
      check(got.size() == 48 && same_tokens(fresh_gen(*generic, past, 48), got),
            what + how + ": 48 tokens, the fused layers == the generic layers");
    }
    const auto with = round_logits(model, "attn_round_far=1", past, 4, lora, 64);
    check(!with.empty() && with != round_logits(model, "attn_round_far=0", past, 4, lora, 64),
          what + ": option attn_round_far moves the logits of the rounds past the bias extent");
    test_wide_round_rows(model, what + ", far tiles", past, far_opt, FLYX_KV_16, lora);
  }
  // The count the named table has: the options a load without an adapter prints.
  std::string table = "tuning=rtxpro6000";
  int table_far = 0;
  {
    StderrCapture log(dir / "lora_far_tiles.log");
    bool loaded = true;
    try {
      (void)load_engine(model.string(), "cuda", {.backend_opts = table, .verbose = 1});
    } catch (const std::runtime_error& err) {
      if (std::string(err.what()).find("is not compiled for") == std::string::npos) throw;
      loaded = false;
    }
    const std::string said = log.finish();
    if (!loaded) {
      std::printf("  (this build has no kernels of table rtxpro6000 for the loaded code: an adapted stack's far key "
                  "tiles under a table's count are not checked here, its fused layers after the long prompt with "
                  "this GPU's table)\n");
      table.clear();
    } else if (const size_t at = said.find("attn_round_far="); at != std::string::npos) {
      table_far = std::atoi(said.c_str() + at + std::strlen("attn_round_far="));
    }
  }
  const bool counted = !table.empty();  // the checks of the named table's count run
  if (counted) {
    check(table_far > 0, "the named table has a count of far key tiles (" + table + ": attn_round_far=" +
                             std::to_string(table_far) + ")");
    if (table_far <= 0) return;
  }
  const std::string named = "attn_round_far=" + std::to_string(table_far);
  const char* const note = "attn_round_far=0: a relative attention with adapters";
  // opts after the table's name, where the build takes it
  auto tabled = [&](const std::string& opts) {
    return table.empty() || opts.empty() ? table + opts : table + "," + opts;
  };
  auto rounds = [&](const std::string& opts, const std::string& lora) {
    return round_logits(model, tabled(opts), far_past, 2, lora, 1024, 5120);
  };
  // 16 tokens after the long prompt: whether the fused layers decode the generic layers', with opts after the
  // table's name (verbose: the fused load's report on stderr)
  auto fused_generic = [&](const std::string& opts, const std::string& lora, int verbose) {
    auto e = load_engine(
        model.string(), "cuda",
        {.max_ctx = 5120, .prefill_chunk = 1024, .backend_opts = tabled(opts), .verbose = verbose, .lora = lora});
    auto g = load_engine(
        model.string(), "cuda",
        {.max_ctx = 5120,
         .prefill_chunk = 1024,
         .backend_opts = tabled(opts.empty() ? "fusion=0" : opts + ",fusion=0"),
         .lora = lora});
    const auto got = fresh_gen(*e, far_past, 16);
    return got.size() == 16 && same_tokens(fresh_gen(*g, far_past, 16), got);
  };
  for (const AdapterPart& part : {kOnAll, kOnAttention, kOnExperts}) {
    const bool taken = std::string(part.tag) == kOnExperts.tag;  // the stack takes the table's count
    const std::string what = std::string("Mini's heads, ") + part.what + ", past 4,300 tokens, " +
                             (counted ? table : std::string("this GPU's table"));
    const std::string lora = write_adapter_part(dir, "tinker_adapter_mini_heads", heads, 9011, part);
    StderrCapture log(dir / "lora_far_tiles.log");
    const bool same = fused_generic("", lora, 1);
    const bool said = log.finish().find(note) != std::string::npos;
    check(same, what + ": 16 tokens, the fused layers == the generic layers");
    if (!counted) continue;
    const auto as_is = rounds("", lora), none = rounds("attn_round_far=0", lora);
    if (taken) {
      check(!as_is.empty() && !said && as_is == rounds(named, lora) && as_is != none,
            what + ": the stack takes the far tiles the table names (" + named + ")");
    } else {
      check(!as_is.empty() && as_is == none && said,
            what + ": without the option the stack takes no far key tile, its rounds' logits those of "
                   "attn_round_far=0 bit for bit (the load says so)");
      check(rounds(named, lora) != none, what + ": the option gives the stack the table's count (" + named + ")");
      check(fused_generic(named, lora, 0),
            what + ", " + named + ": 16 tokens, the fused layers == the generic layers");
    }
  }
}

// A looped attention block's loop gate controllers in prompt passes (option loop_ctrl_stack) with an adapter, on
// the file of gate rank 32, whose controllers the stacked kernels take.  They are the fused attention layer's: with
// an adapter on the attention's linears (the generic layer) a block's controllers run a launch each, with one on
// the routed experts or on the head alone they run together (the backend's report, as the model closes).  Either
// way, after a prompt of passes of 256 and 44 rows the prompt's choice and a round's rows are the float64
// backend's with the same adapter, teacher-forced (this file's criterion against the reference: main(); after 300
// tokens the two backends' logits lie further apart than a reply's first two, with no adapter on the stack too),
// and with loop_ctrl_stack=0 the prompt's logits bit for bit and the tokens, and the generic layers' tokens.
void test_lora_loop_ctrls(const std::filesystem::path& dir, const TinySpec& ranked,
                          const std::filesystem::path& model, const std::vector<int32_t>& prompt) {
  std::printf("Inkling-2 gate rank 32 with an adapter: the loop controllers of prompt passes\n");
  struct Case {
    AdapterPart part;
    uint32_t seed;
    bool together;  // the looped attention blocks' controllers run together
  };
  for (const Case& c : {Case{kOnAttention, 9015u, false}, Case{kOnExperts, 9014u, true},
                        Case{kOnHead, 9019u, true}, Case{kOnAll, 9015u, false}}) {
    const std::string what = std::string("loop controllers, gate rank 32, ") + c.part.what;
    const std::string lora = write_adapter_part(dir, "tinker_adapter_rank32", ranked, c.seed, c.part);
    const auto want =
        fresh_gen(*load_engine(model.string(), "cpu_ref", {.prefill_chunk = 256, .lora = lora}), prompt, 24);
    {
      auto scored = load_engine(model.string(), "cuda",
                                {.speculative = true,
                                 .lookup = true,
                                 .prefill_chunk = 256,
                                 .lora = lora});
      int of = 0;
      const int agree = forced_round_matches(*scored, prompt, want, &of);
      check(agree * 6 >= of * 5,
            what + ": cuda teacher-forced vs float64 cpu_ref with it, the prompt's choice and a round's rows (" +
                std::to_string(agree) + "/" + std::to_string(of) + ")");
    }
    std::vector<std::vector<int32_t>> tokens;
    std::vector<std::vector<float>> logits;
    long together = 0, each = 0;
    for (const char* opt : {"", "loop_ctrl_stack=0", "fusion=0"}) {
      StderrCapture log(dir / "lora_loop_controllers.log");
      {
        auto eng = load_engine(model.string(), "cuda",
                               {.prefill_chunk = 256, .backend_opts = opt, .verbose = 1, .lora = lora});
        Session s(eng.get());
        std::string err;
        if (!s.init(&err)) throw std::runtime_error("session init: " + err);
        (void)run_gen(s, prompt, 1, false);
        logits.emplace_back(size_t(eng->model().desc().vocab));
        if (eng->api()->logits(s.seq(), 0, logits.back().data()) != 0)
          throw std::runtime_error("logits(prefill) failed");
        tokens.push_back(fresh_gen(*eng, prompt, 16, false));
      }
      const std::string report = log.finish();
      if (*opt) continue;
      together = std::max(0L, reported_before(report, " looped attention blocks' controllers together"));
      each = std::max(0L, reported_before(report, " a controller a launch"));
    }
    check(c.together ? together > 0 && each == 0 : together == 0 && each > 0,
          what + ": the looped attention blocks' controllers ran " +
              (c.together ? "together" : "a controller a launch") + " (" + std::to_string(together) + " together, " +
              std::to_string(each) + " a controller a launch)");
    check(same_tokens(tokens[1], tokens[0]) && logits[1] == logits[0],
          what + ": loop_ctrl_stack=0 == the options' defaults, the prompt's logits bit for bit and the tokens");
    check(same_tokens(tokens[2], tokens[0]), what + " Gate 2: fusion=0 == fusion=1");
  }
}

// DSpark's two-stage draft head on a target with an adapter on every linear and on its head (the drafter reads the
// head without it): its rounds at the widths the engine chooses, with lookup rounds, give plain decoding's tokens,
// greedy and sampled (Gate 4).
void test_lora_two_stage(const std::filesystem::path& dir, const TinySpec& wide, const std::string& model,
                         const std::string& dspark, const std::vector<int32_t>& prompt) {
  const std::string what = "bf16 heads, an adapter on every linear";
  const std::string lora = write_adapter_part(dir, "tinker_adapter_wide", wide, 9013, kOnAll);
  auto plain = load_engine(model, "cuda", {.prefill_chunk = 32, .lora = lora});
  auto drafted = load_engine(model, "cuda",
                             {.speculative = true,
                              .lookup = true,
                              .prefill_chunk = 32,
                              .width = kChosen,
                              .drafter = "dspark",
                              .drafter_files = {dspark},
                              .lora = lora});
  check(same_tokens(fresh_gen(*drafted, prompt, 40, false), fresh_gen(*plain, prompt, 40, false)),
        what + ": two-stage DSpark greedy == plain");
  check(same_tokens(fresh_gen(*drafted, prompt, 40, true), fresh_gen(*plain, prompt, 40, true)),
        what + ": two-stage DSpark sampled+penalties == plain");
}

void test_lora_rank_alpha_pattern(const std::filesystem::path& dir, const TinySpec& base, const std::string& backend,
                                  const std::vector<int32_t>& prompt, const std::filesystem::path& bf16_gguf,
                                  const std::filesystem::path& dspark) {
  std::printf("Inkling-2 with PEFT rank_pattern/alpha_pattern + use_rslora (%s)\n", backend.c_str());
  TinySpec spec = base;
  spec.f32_linears = true;
  // Blind cpu_ref selection: seed 9129 is the first ascending seed >= 9124 whose float64 cpu_ref 24-step greedy reply
  // keeps top1-top2 margin >= 2 * kLoraRoom (0.06; measured 0.072570, vs seed 9123's 0.023742 < kLoraRoom).
  const TinyAdapter adapter = make_variable_adapter(spec, 9129);
  const auto lora = (dir / "tinker_var_rank_adapter").string();
  write_adapter(lora, adapter);
  if (backend != "cuda") {
    const auto f32 = dir / "tiny_inkling2_f32_vr.gguf", merged_f32 = dir / "tiny_inkling2_f32_vr_merged.gguf";
    write_tiny_inkling2(f32, spec, false, 1102);
    spec.merge = [&](const std::string& name, std::vector<float>* w) { merge_adapter(adapter, spec, name, w); };
    write_tiny_inkling2(merged_f32, spec, false, 1102);
    {
      auto adapted = load_engine(f32.string(), "cpu_ref", {.lora = lora});
      auto merged = load_engine(merged_f32.string(), "cpu_ref");
      auto plain = load_engine(f32.string(), "cpu_ref");
      const auto want = fresh_gen(*merged, prompt, 24), want_sampled = fresh_gen(*merged, prompt, 24, true);
      check(same_tokens(fresh_gen(*adapted, prompt, 24), want),
            "cpu_ref --lora (rank_pattern): greedy == merged model");
      check(same_tokens(fresh_gen(*adapted, prompt, 24, true), want_sampled),
            "cpu_ref --lora (rank_pattern): sampled+penalties == merged model");
      const auto logits = prompt_logits(*merged, prompt);
      const double off = max_abs_diff(prompt_logits(*adapted, prompt), logits);
      const double moved = max_abs_diff(prompt_logits(*plain, prompt), logits);
      check(off < 1e-4, "cpu_ref --lora (rank_pattern): logits match merged model to " + std::to_string(off));
      check(moved > 0.05 && fresh_gen(*plain, prompt, 24) != want,
            "rank_pattern adapter moves logits (by " + std::to_string(moved) + ") and tokens");
    }
    {
      auto plain = load_engine(bf16_gguf.string(), "cpu_ref", {.lora = lora});
      auto drafted = load_engine(bf16_gguf.string(), "cpu_ref",
                                 {.speculative = true, .drafter = "dspark", .drafter_files = {dspark.string()},
                                  .lora = lora});
      check(same_tokens(fresh_gen(*drafted, prompt, 24), fresh_gen(*plain, prompt, 24)),
            "cpu_ref --lora (rank_pattern): DSpark greedy == plain");
    }
    return;
  }

  auto ref = load_engine(bf16_gguf.string(), "cpu_ref", {.lora = lora});
  double room = 0;
  const auto want = reply_with_room(*ref, prompt, 24, &room);
  check(want.size() == 24 && room >= 2 * kLoraRoom,
        "rank_pattern: float64 cpu_ref reply keeps top1-top2 margin >= 2*kLoraRoom (" + std::to_string(room) + ")");
  check(want != fresh_gen(*load_engine(bf16_gguf.string(), "cpu_ref"), prompt, 24),
        "rank_pattern adapter changes bf16 model tokens");
  auto cu = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32, .lora = lora});
  const auto got = fresh_gen(*cu, prompt, 24);
  const auto got_sampled = fresh_gen(*cu, prompt, 24, true);
  // Like test_lora_part, CUDA vs float64 cpu_ref checks greedy (reply_with_room >= 2 * kLoraRoom); sampled+penalties
  // (top_k=20, top_p=0.9, T=0.75) checks bit-identical CUDA paths (fusion=0, graphs=0, DSpark) and merged float64.
  check(same_tokens(got, want), "cuda --lora (rank_pattern) greedy == float64 cpu_ref");
  for (const char* opts : {"fusion=0", "graphs=0"}) {
    auto e = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32, .backend_opts = opts, .lora = lora});
    check(same_tokens(fresh_gen(*e, prompt, 24), got),
          std::string("cuda --lora (rank_pattern), ") + opts + ": identical tokens");
    check(same_tokens(fresh_gen(*e, prompt, 24, true), got_sampled),
          std::string("cuda --lora (rank_pattern), ") + opts + ": identical sampled+penalties tokens");
  }
  check(same_tokens(fresh_gen(*load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 8, .lora = lora}), prompt, 24),
                    got),
        "cuda --lora (rank_pattern), prefill_chunk=8: identical tokens");
  for (const char* opts : {"", "fusion=0"}) {
    auto drafted = load_engine(bf16_gguf.string(), "cuda",
                               {.speculative = true, .prefill_chunk = 32, .drafter = "dspark",
                                .drafter_files = {dspark.string()}, .backend_opts = opts, .lora = lora});
    check(same_tokens(fresh_gen(*drafted, prompt, 24), got),
          std::string("Gate 4: cuda --lora (rank_pattern) DSpark greedy == plain ") + opts);
    check(same_tokens(fresh_gen(*drafted, prompt, 24, true), got_sampled),
          std::string("Gate 4: cuda --lora (rank_pattern) DSpark sampled+penalties == plain ") + opts);
  }
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: inkling2_test WORK_DIR cpu_ref|cuda [--section NAME] | cuda --layer-major-limit|--wide-rounds|"
                 "--q8-fusion\n");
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
  }
  const auto run_section = [&](const char* name) { return section.empty() || section == name; };
  try {
    if (argc == 4 && backend == "cuda" && std::string_view(argv[3]) == "--layer-major-limit") {
      test_prefill_row_limit(dir);
      return flyx::test::finish("inkling2_layer_major_limit");
    }
    if (argc == 4 && backend == "cuda" && std::string_view(argv[3]) == "--q8-fusion") {
      test_q8_fusion(dir, TinySpec{});
      return flyx::test::finish("inkling2_q8_fusion");
    }
    if (argc == 4 && backend == "cuda" && std::string_view(argv[3]) == "--wide-rounds") {
      std::vector<int32_t> prompt;
      for (int i = 0; i < 20; ++i) prompt.push_back(10 + (i * 7) % 240);
      test_wide_rounds(dir, TinySpec{}, prompt);
      test_lora_wide_rounds(dir, TinySpec{}, prompt);
      return flyx::test::finish("inkling2_wide_rounds");
    }
    // Arguments that name none of the runs above, nor a section, are refused: they are not the whole run by another
    // name.
    if (argc > 3 && section.empty()) {
      std::string run = backend;
      for (int i = 3; i < argc; ++i) run += std::string(" ") + argv[i];
      std::fprintf(stderr, "inkling2_test: no run \"%s\"\n", run.c_str());
      return 2;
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
      test_unified_prefill_chunks(mixed_gguf.string());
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
      test_lora_rank_alpha_pattern(dir, spec, backend, prompt, bf16_gguf, dspark_bf16);
      if (backend == "cuda") test_lora_rounds(dir, spec, prompt, bf16_gguf, dspark_bf16);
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
    // in windows; and the sampled requests beside the greedy ones.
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
          flyx_memory_info mi{};
          check(plain->api()->memory && plain->api()->memory(plain->bmodel(), &mi) == 0 && !mi.reclaimable_device,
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
          flyx_memory_info mi{};
          check(drafted->api()->memory && drafted->api()->memory(drafted->bmodel(), &mi) == 0 &&
                    !mi.reclaimable_device,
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
        write_tiny_inkling2(path, experts, true, 2013);  // the decode defaults' cases below read it too
        test_fused_rounds(path, "mixed experts", prompt, 3e-4, kCpuKlMixed);
      }
      // Inkling-2-Mini's head shape (head dim 128, three query heads a KV head, relative dim 16), whose rounds take
      // k_rel_round_gqa (the other tiny files take the grouped kernel of every other shape).  Every row of a round's
      // fused logits against the generic layers'; plain rounds' logits bit for bit in the kernel's forms (options
      // attn_round_lean and attn_round_ctas); a reply long enough to run the sliding-window rings round, plain and
      // drafted by DSpark, greedy and sampled, token for token in those forms and with the generic layers; rounds
      // of several sequences (k_rel_round_gqa_seqs); and its start against cpu_ref's, teacher-forced.
      {
        TinySpec heads = spec;
        heads.nh = 6, heads.nkv = 2, heads.hd = 128, heads.d_rel = 16;
        const auto heads_gguf = dir / "tiny_inkling2_mini_heads.gguf";
        const auto heads_dspark = dir / "dspark-tiny-mini-heads.gguf";
        write_tiny_inkling2(heads_gguf, heads, false, 1001);
        write_tiny_dspark(heads_dspark, heads, false, 3003);
        const std::string what = "Mini's heads";
        test_fused_rounds(heads_gguf, what, prompt, 1e-6, kCpuKlBf16Trunk);
        const std::string loop = "attn_round_lean=0,attn_round_ctas=48";
        const auto as_is = round_logits(heads_gguf, "", prompt, 4);
        for (const std::string& form : {loop, std::string("attn_round_lean=0"), std::string("attn_round_ctas=48"),
                                        std::string("attn_round_ctas=5")})
          check(!as_is.empty() && as_is == round_logits(heads_gguf, form, prompt, 4),
                what + ": plain rounds' logits bit for bit with " + form);
        auto lean = load_engine(heads_gguf.string(), "cuda");
        auto tested = load_engine(heads_gguf.string(), "cuda", {.backend_opts = loop});
        auto generic = load_engine(heads_gguf.string(), "cuda", {.backend_opts = "fusion=0"});
        auto drafted = load_engine(heads_gguf.string(), "cuda",
                                   {.speculative = true, .drafter = "dspark", .drafter_files = {heads_dspark.string()}});
        auto drafted_tested = load_engine(heads_gguf.string(), "cuda",
                                          {.speculative = true,
                                           .drafter = "dspark",
                                           .drafter_files = {heads_dspark.string()},
                                           .backend_opts = loop});
        for (bool sampled : {false, true}) {
          const auto want = fresh_gen(*tested, prompt, 150, sampled);
          const std::string how = sampled ? " (sampled)" : " (greedy)";
          check(want.size() == 150 && same_tokens(fresh_gen(*lean, prompt, 150, sampled), want) &&
                    same_tokens(fresh_gen(*generic, prompt, 150, sampled), want),
                what + ": 150 tokens through the rings' wrap, the lean key loop == the loop with its tests == the "
                       "generic layers" + how);
          check(same_tokens(fresh_gen(*drafted, prompt, 150, sampled), want) &&
                    same_tokens(fresh_gen(*drafted_tested, prompt, 150, sampled), want),
                what + ": DSpark's rounds == plain decoding, both loops" + how);
        }
        std::printf("Inkling-2 Mini's heads: rounds of several sequences\n");
        test_shared_rounds(dir, heads_gguf.string(), heads_dspark.string());
        test_shared_confidences(heads_gguf.string(), heads_dspark.string());
        test_shared_copy(dir, heads_gguf.string(), heads_dspark.string());
        test_shared_rows_graph(dir, heads_gguf.string(), heads_dspark.string());
        test_shared_in_flight(dir, heads_gguf.string(), heads_dspark.string());
        // Against the float64 reference, teacher-forced: the logits of this file's first choice lie 0.05 to 0.1 apart
        // between sm_80 or sm_89 and sm_90 or later, where the same file with every expert routed, like the other
        // tiny files, lies 0.005 apart: the reference's tokens are fed and the choices counted (24 of 24 on sm_90,
        // sm_100 and sm_120, 21 on sm_80 and sm_89).
        auto ref = load_engine(heads_gguf.string(), "cpu_ref");
        const int agree = teacher_forced_matches(*lean, prompt, fresh_gen(*ref, prompt, 24, false));
        check(agree >= 20, what + ": cuda teacher-forced vs cpu_ref (" + std::to_string(agree) + "/24)");
        // The far key tiles of a global layer's rows on tensor cores (option attn_round_far; k_rel_round_far, and
        // k_rel_round_far_seqs in rounds of several sequences), from the first tile on: this file's bias extent is
        // 16, so a row from position 47 on has one.  After a prompt past that position: every row of a round's fused
        // logits against the generic layers', a row of a round of four against the row of a round of its own after
        // a rewind (test_fused_rounds); 150 tokens, plain and drafted by DSpark, greedy and sampled, token for token
        // with the generic layers; rounds of several sequences against each sequence alone.
        {
          const std::string far_opt = "attn_round_far=1";
          const std::vector<int32_t> past = seeded_prompt(56, 11, 7);
          test_fused_rounds(heads_gguf, what + ", far tiles", past, 1e-6, kCpuKlBf16Trunk, far_opt + ",", false);
          auto far_plain = load_engine(heads_gguf.string(), "cuda", {.backend_opts = far_opt});
          auto far_generic = load_engine(heads_gguf.string(), "cuda", {.backend_opts = far_opt + ",fusion=0"});
          auto far_drafted = load_engine(heads_gguf.string(), "cuda",
                                         {.speculative = true,
                                          .drafter = "dspark",
                                          .drafter_files = {heads_dspark.string()},
                                          .backend_opts = far_opt});
          for (bool sampled : {false, true}) {
            const auto want = fresh_gen(*far_generic, prompt, 150, sampled);
            const std::string how = sampled ? " (sampled)" : " (greedy)";
            check(want.size() == 150 && same_tokens(fresh_gen(*far_plain, prompt, 150, sampled), want),
                  what + ", far tiles: 150 tokens, the fused layers == the generic layers" + how);
            check(same_tokens(fresh_gen(*far_drafted, prompt, 150, sampled), want),
                  what + ", far tiles: DSpark's rounds == plain decoding" + how);
          }
          // An FP8 cache's far tiles (its keys and values rounded to binary16 a tile at a time).
          auto far_fp8 = load_engine(heads_gguf.string(), "cuda", {.kv = FLYX_KV_FP8, .backend_opts = far_opt});
          auto far_fp8_generic =
              load_engine(heads_gguf.string(), "cuda", {.kv = FLYX_KV_FP8, .backend_opts = far_opt + ",fusion=0"});
          auto far_fp8_drafted = load_engine(heads_gguf.string(), "cuda",
                                             {.speculative = true,
                                              .kv = FLYX_KV_FP8,
                                              .drafter = "dspark",
                                              .drafter_files = {heads_dspark.string()},
                                              .backend_opts = far_opt});
          const auto want_fp8 = fresh_gen(*far_fp8_generic, prompt, 150, false);
          check(want_fp8.size() == 150 && same_tokens(fresh_gen(*far_fp8, prompt, 150, false), want_fp8) &&
                    same_tokens(fresh_gen(*far_fp8_drafted, prompt, 150, false), want_fp8),
                what + ", far tiles, FP8 K/V: 150 tokens, the fused layers == the generic layers == DSpark's rounds");
          test_shared_rounds(dir, heads_gguf.string(), heads_dspark.string(), far_opt);
          // Without the GPU's tuning table (tuning=defaults: programmatic dependent launches off, as on a GPU whose
          // table does not turn them on): the float32 kernel after the far kernel.
          const std::string plain_table = far_opt + ",tuning=defaults";
          test_fused_rounds(heads_gguf, what + ", far tiles, no GPU table", past, 1e-6, kCpuKlBf16Trunk,
                            plain_table + ",", false);
          auto untabled = load_engine(heads_gguf.string(), "cuda", {.backend_opts = plain_table + ",fusion=0"});
          auto untabled_drafted = load_engine(heads_gguf.string(), "cuda",
                                              {.speculative = true,
                                               .drafter = "dspark",
                                               .drafter_files = {heads_dspark.string()},
                                               .backend_opts = plain_table});
          const auto want_untabled = fresh_gen(*untabled, prompt, 150, false);
          check(want_untabled.size() == 150 &&
                    same_tokens(fresh_gen(*untabled_drafted, prompt, 150, false), want_untabled),
                what + ", far tiles, no GPU table: DSpark's rounds == the generic layers' plain decoding");
          // A wide lookup round's rows (17 to 64 of one sequence, which the far kernel takes 16 at a time), with far
          // tiles from the first and without the far kernel.
          test_wide_round_rows(heads_gguf, what + ", far tiles", past, far_opt);
          test_wide_round_rows(heads_gguf, what + ", no far tiles", past, "attn_round_far=0");
        }
        // The same head shape on the layout of ggml-org's Inkling-2-Mini NVFP4 file (every dense projection, sink and
        // tap Q8_0 beside NVFP4 and Q8_0 experts: section 4b's), where the attention's last kernel writes the output
        // projection's 8-bit rows.  Fused against generic logits at every expert placement, bit for bit (a placement's
        // logits against the resident ones by their KL; the mapped path's on a larger file bit for bit), without far
        // tiles and with them from the first after a prompt past position 47; DSpark's rounds against plain decoding,
        // greedy and sampled; a wide round's rows.
        {
          TinySpec packed = heads;
          packed.gguf_experts = true;
          packed.q8_attn = true;
          const auto q8_gguf = dir / "tiny_inkling2_mini_heads_q8_proj.gguf";
          const auto q8_dspark = dir / "dspark-tiny-mini-heads-q8.gguf";
          write_tiny_inkling2(q8_gguf, packed, true, 2008);
          write_tiny_dspark(q8_dspark, heads, true, 4005);
          const std::string q8x = "moe_nvfp4_rounds=q8,moe_situ=exact,";
          const std::string far_opt = "attn_round_far=1";
          const std::vector<int32_t> past = seeded_prompt(56, 11, 7);
          const std::string q8_what = what + ", Q8_0 projections";
          test_fused_rounds(q8_gguf, q8_what, prompt, 0, kCpuKlMixed, q8x, false);
          test_fused_rounds(q8_gguf, q8_what + ", far tiles", past, 0, kCpuKlMixed, q8x + far_opt + ",", false);
          // The same with expert_path=mapped on a larger file of the layout: every placement's logits the resident
          // ones bit for bit.  Its prompt pass of 20 rows takes the NVFP4 experts' FP4 inputs (K % 128): moe_act16=0
          // keeps the fused layers' activations in float32 between gate|up and down, as the generic layers' (bf16
          // there is the fused layers' own contract, numerics.md).
          {
            TinySpec larger = packed;
            larger.H = 512;
            larger.inter = 1024;
            larger.n_experts = 8;
            const auto larger_gguf = dir / "tiny_inkling2_mini_heads_q8_proj_mapped.gguf";
            write_tiny_inkling2(larger_gguf, larger, true, 2008);
            const std::string mapped = "expert_path=mapped,moe_act16=0," + q8x;
            test_fused_rounds(larger_gguf, q8_what + ", mapped", prompt, 0, 0, mapped, true);
            test_fused_rounds(larger_gguf, q8_what + ", mapped, far tiles", past, 0, 0, mapped + far_opt + ",", true);
          }
          // The tiny layout's Q8_0 projections on a larger file the same way: with the group launch, a launch a
          // projection and the weights asked of L2 ahead.
          {
            TinySpec larger = spec;
            larger.gguf_experts = true;
            larger.q8_attn = true;
            larger.H = 512;
            larger.inter = 1024;
            larger.n_experts = 8;
            const auto larger_path = dir / "tiny_inkling2_q8_proj_mapped.gguf";
            write_tiny_inkling2(larger_path, larger, true, 2006);
            const std::string mapped = "expert_path=mapped,moe_act16=0," + q8x;
            test_fused_rounds(larger_path, "Q8_0 projections, mapped", prompt, 0, 0, mapped, true);
            test_fused_rounds(larger_path, "Q8_0 projections, mapped, a launch each", prompt, 0, 0,
                              mapped + "attn_group=0,", true);
            test_fused_rounds(larger_path, "Q8_0 projections, mapped, asked ahead", prompt, 0, 0,
                              mapped + "ahead_blocks=8,", true);
          }
          for (const std::string& opts : {std::string(), far_opt}) {
            const std::string how = opts.empty() ? "" : ", far tiles";
            auto generic = load_engine(q8_gguf.string(), "cuda",
                                       {.backend_opts = opts.empty() ? "fusion=0" : opts + ",fusion=0"});
            auto fused = load_engine(q8_gguf.string(), "cuda", {.backend_opts = opts});
            auto drafted = load_engine(q8_gguf.string(), "cuda",
                                       {.speculative = true,
                                        .drafter = "dspark",
                                        .drafter_files = {q8_dspark.string()},
                                        .backend_opts = opts});
            for (bool sampled : {false, true}) {
              const auto want = fresh_gen(*generic, prompt, 150, sampled);
              check(want.size() == 150 && same_tokens(fresh_gen(*fused, prompt, 150, sampled), want) &&
                        same_tokens(fresh_gen(*drafted, prompt, 150, sampled), want),
                    q8_what + how + ": 150 tokens, the fused layers == the generic layers == DSpark's rounds" +
                        (sampled ? " (sampled)" : " (greedy)"));
            }
          }
          test_wide_round_rows(q8_gguf, q8_what + ", far tiles", past, far_opt);
        }
        // Its prompt passes (the kernels of this head shape through the layers), on this file and on one with its
        // heads whose every dense projection is Q8_0 beside NVFP4 and Q8_0 experts: over FP8 caches that file's
        // prompt passes take the output projection's 8-bit rows from the attention kernel (option attn_out_q8).
        std::printf("Inkling-2 Mini's heads: prompt passes\n");
        TinySpec heads_q8 = heads;
        heads_q8.gguf_experts = true, heads_q8.q8_attn = true;
        const auto heads_q8_gguf = dir / "tiny_inkling2_mini_heads_q8_proj_passes.gguf";
        write_tiny_inkling2(heads_q8_gguf, heads_q8, true, 2006);
        test_heads_prompt_passes(heads_gguf.string(), what);
        test_heads_prompt_passes(heads_q8_gguf.string(), what + ", Q8_0 projections");
        test_heads_hosted_copy(heads_gguf.string(), what);
        test_lora_far_tiles(dir, heads, heads_gguf);
      }
      // The q8 rounds with the exact SiTU on every NVFP4 and Q8_0 layer: the mapped path gives the resident bits at
      // every placement, fused or not (Gate 4 removed the GPU-order CPU kernels: the CPU path takes its own
      // arithmetic, covered below).
      {
        TinySpec experts = spec;
        experts.gguf_experts = true;
        const auto path = dir / "tiny_inkling2_gguf_experts.gguf";
        write_tiny_inkling2(path, experts, false, 2004);
        // Wide variant whose payload planes reach the 2 MiB VMM granule so expert_path=mapped actually maps cold
        // experts on CUDA instead of falling back to CPU arithmetic.  Its prompt pass takes the experts' FP4 inputs
        // (K % 128): moe_act16=0, the generic layers' float32 activations between gate|up and down in the fused ones.
        TinySpec wide_experts = experts;
        wide_experts.H = 512;
        wide_experts.inter = 1024;
        wide_experts.n_experts = 8;
        const auto wide_path = dir / "tiny_inkling2_gguf_experts_wide.gguf";
        write_tiny_inkling2(wide_path, wide_experts, false, 2004);
        test_fused_rounds(wide_path, "NVFP4 and Q8_0 experts, mapped", prompt, 0, 0,
                          "expert_path=mapped,moe_act16=0,moe_nvfp4_rounds=q8,moe_situ=exact,", true);
        test_fused_rounds(path, "NVFP4 and Q8_0 experts, hybrid", prompt, 3e-4, kCpuKlMixed,
                          "expert_hybrid=1,moe_nvfp4_rounds=q8,moe_situ=exact,", false);
        // The defaults (auto, resolve_nvfp4_decode): the q8exact bundle on this NVFP4 expert file, its Q8_0 experts
        // too; the options before it on files of other experts beside NVFP4 (Q8_0, MXFP4 and Q2_0; Q8_0 gate|up beside
        // NVFP4 down, as UD-Q2_K_XL's Q2_K beside its NVFP4 downs): bit for bit what those options pinned give, with
        // both automatic routing and GPU-only execution.
        const std::string q8exact = "moe_nvfp4_rounds=q8,moe_situ=exact,",
                          before = "moe_nvfp4_rounds=mma,moe_situ=fast,";
        for (const auto& [file, pins, what] :
             {std::tuple{path, q8exact, "NVFP4 and Q8_0 experts: q8exact"},
              std::tuple{mixed_gguf, before, "mixed weights: the options before q8exact"},
              std::tuple{dir / "tiny_inkling2_mixed_experts.gguf", before,
                         "Q8_0 gate|up beside NVFP4 down: the options before q8exact"}})
          for (const std::string place : {"", "expert_path=mapped,"}) {
            const auto defaults = round_logits(file, place, prompt, 4);
            check(!defaults.empty() && defaults == round_logits(file, place + pins, prompt, 4),
                  std::string("inkling2 NVFP4 decode defaults, ") + what + " (" + place + "logits bit for bit)");
          }
        check(round_logits(path, before, prompt, 4) != round_logits(path, "", prompt, 4),
              "inkling2 NVFP4 decode defaults: q8exact's logits are not the tensor cores' on the NVFP4 expert file");
      }
      }  // experts_fused
      if (run_section("experts_mapped")) {
        test_paged_experts(dir, spec, prompt, /*bf16=*/false);
        test_paged_experts(dir, spec, prompt, /*bf16=*/true);
        test_rewind_unread_rounds(bf16_gguf, prompt);
      }  // experts_mapped
      if (run_section("layer_major")) {
        test_prefill_row_limit(dir);
        test_layer_major_prefill(dir, spec);
        test_drafter_parts(dir, spec);
      }
      if (run_section("core")) {
      {
        auto held = [&](RoundMatrixCase round_case, const char* filename) {
          const auto path = dir / filename;
          write_tiny_inkling2(path, spec, false, 1001, round_case);
          auto e = load_engine(path.string(), "cuda");
          return weight_bytes(*e);
        };
        const uint64_t exact = held(RoundMatrixCase::ExactBf16, "tiny_inkling2_exact_round.gguf");
        const uint64_t inexact = held(RoundMatrixCase::OneLowBit, "tiny_inkling2_inexact_round.gguf");
        check(exact > 0 && inexact >= exact, "tiny inkling2 inexact round matrices hold at least the exact ones (" +
                                                 std::to_string(inexact) + " vs " + std::to_string(exact) + ")");
      }
      // A softcap small enough to saturate: cap * tanh(z / cap) is the cap itself for every score well above the
      // cap, and the greedy choice the lowest token id of those.  Greedy decoding reads the whole head, in plain
      // rounds and in lookup rounds of several rows.
      {
        TinySpec capped = spec;
        capped.softcap = 0.01f;
        const auto path = dir / "tiny_inkling2_saturated_cap.gguf";
        write_tiny_inkling2(path, capped, false, 1001);
        auto whole = load_engine(path.string(), "cuda");
        auto rows = load_engine(path.string(), "cuda", {.speculative = true, .lookup = true, .width = 0});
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
        check(same_tokens(fresh_gen(*rows, prompt, 32, false), want),
              "saturating softcap: greedy lookup rounds of several rows == plain rounds");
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
      {
        auto e = load_engine(bf16_gguf.string(), "cuda", {.prefill_chunk = 32});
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
        // The fresh session cuts its prompt at 260 as the restored ones do: the one row after the cut is a pass of 16
        // rows or fewer, which computes as a round (numerics.md, K: chunks), not as a row of a longer pass.
        Session fresh(cu_plain.get()), s(cu_plain.get());
        std::string err;
        if (!fresh.init(&err) || !s.init(&err)) throw std::runtime_error(err);
        const auto want_from_261 = run_gen(fresh, prefix261, 16, false, {260}, 260);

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

      {
        // A ring's checkpoint is its window by position, not its slots: sessions whose passes take 32 rows and 128 rows
        // (rings of the window and the passes' rows: DSpark's of 128 and 192 slots, the target's its session's own)
        // save the same bytes of the same state (the first multiple of 128 tokens past target_ring, 384: every ring
        // gone round, every row in a pass of more than a round's rows: numerics.md, K), and one loads the other's
        // snapshot and goes on as a fresh session does.  The target's sliding-window layers, and DSpark's caches
        // beside them; binary16 K/V, and FP8 K/V, whose scales are kept a position as the values are.
        const int at = (target_ring() / 128 + 1) * 128;
        auto fp8_dspark = load_engine(bf16_gguf.string(), "cuda",
                                      {.speculative = true,
                                       .prefill_chunk = 32,
                                       .kv = FLYX_KV_FP8,
                                       .drafter = "dspark",
                                       .drafter_files = {dspark_bf16.string()}});
        struct RingSnapshot {
          const char* what;
          Engine* narrow;
          bool drafted;
          int kv;
        };
        for (const RingSnapshot& rs : {RingSnapshot{"plain", cu_plain.get(), false, FLYX_KV_16},
                                       RingSnapshot{"with DSpark", cu_dspark.get(), true, FLYX_KV_16},
                                       RingSnapshot{"with DSpark, FP8 K/V", fp8_dspark.get(), true, FLYX_KV_FP8}}) {
          const std::string what = rs.what;
          LoadOpts wide_opts{.prefill_chunk = 128, .kv = rs.kv};
          if (rs.drafted) {
            wide_opts.speculative = true;
            wide_opts.drafter = "dspark";
            wide_opts.drafter_files = {dspark_bf16.string()};
          }
          auto wide_eng = load_engine(bf16_gguf.string(), "cuda", wide_opts);
          Engine& narrow_eng = *rs.narrow;
          std::vector<int32_t> wrapped(size_t(at) + 1);
          for (int i = 0; i <= at; ++i) wrapped[size_t(i)] = 5 + (i * 13) % 240;
          // (the reply of a fresh session over the same K/V format: the narrow engine's own where the caches are FP8)
          const auto want = fresh_gen(rs.kv == FLYX_KV_16 ? *cu_plain : narrow_eng, wrapped, 16, false);
          Session narrow(&narrow_eng), wide(wide_eng.get());
          std::string err;
          if (!narrow.init(&err) || !wide.init(&err)) throw std::runtime_error(err);
          const auto narrow_out = run_gen(narrow, wrapped, 16, false, {at}, at);
          const auto wide_out = run_gen(wide, wrapped, 16, false, {at}, at);
          const auto narrow_state = checkpoint_bytes(narrow, wrapped, at);
          const auto wide_state = checkpoint_bytes(wide, wrapped, at);
          // (same_tokens prints where a reply leaves the fresh session's; the message, where the states differ)
          std::string state_differs = bytes_differ(narrow_state, wide_state);
          if (!state_differs.empty()) {
            // Which of the two left what a session of a fresh engine of 128-row passes leaves.  These checks have failed
            // only beside other GPU tests (ctest -j; with programmatic dependent launch on and off), never run alone:
            // DSpark's context K and V (its Full layer's cache, past the target's) over a window of a prompt pass's
            // rows, rows 0 to 31 for binary16 K/V every time, a window that moves from run to run for FP8; the tokens
            // the same.
            auto ref_eng = load_engine(bf16_gguf.string(), "cuda", wide_opts);
            Session ref(ref_eng.get());
            if (!ref.init(&err)) throw std::runtime_error(err);
            (void)run_gen(ref, wrapped, 16, false, {at}, at);
            const auto ref_state = checkpoint_bytes(ref, wrapped, at);
            auto against = [&](const std::vector<uint8_t>& state) {
              const std::string d = bytes_differ(state, ref_state);
              return d.empty() ? std::string("equal") : d.substr(2);  // without bytes_differ's "; "
            };
            state_differs += "; against a fresh engine's of 128-row passes, the 32-row passes': " +
                             against(narrow_state) + "; the 128-row passes': " + against(wide_state);
          }
          check(same_tokens(narrow_out, want) && same_tokens(wide_out, want) && state_differs.empty(),
                "a ring's snapshot is its window by position: the same " + std::to_string(narrow_state.size()) +
                    " bytes from passes of 32 and of 128 rows (" + std::to_string(wide_state.size()) + ", " + what +
                    state_differs + ")");
          for (const bool to_wide : {true, false}) {
            SnapshotStore store(64ull << 20, 64ull << 10);
            std::string why, how;
            const int saved = (to_wide ? narrow : wide).save_to(store, &why);
            Session other(to_wide ? wide_eng.get() : &narrow_eng);
            if (!other.init(&err)) throw std::runtime_error(err);
            other.set_store(&store);
            const int kept = other.prepare(wrapped, &how, &err);
            const auto got = run_gen(other, wrapped, 16, false);
            other.set_store(nullptr);
            check(saved >= at && kept == at && how.find("snapshot") != std::string::npos && same_tokens(got, want),
                  std::string("  the snapshot of passes of ") +
                      (to_wide ? "32 rows loads into a session of 128" : "128 rows loads into a session of 32") +
                      " and goes on as a fresh session (" + how + ", " + why + ", " + what + ")");
          }
        }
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
          if (!test::publish_session_decode_home(s, &err)) throw std::runtime_error(err);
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

      // Two generations on one Engine, their rounds handed to launch_batch together (run_batched_pair: each member's
      // decode home published first); each sequence's state is its own.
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
      auto cu_mix = load_engine(mixed_gguf.string(), "cuda", {.prefill_chunk = 32});
      auto cu_mix_unfused = load_engine(mixed_gguf.string(), "cuda",
                                       {.prefill_chunk = 32, .backend_opts = "fusion=0"});
      auto cu_mix_dspark = load_engine(mixed_gguf.string(), "cuda",
                                       {.speculative = true,
                                        .prefill_chunk = 32,
                                        .drafter = "dspark",
                                        .drafter_files = {dspark_q8.string()}});
      const auto ref_mix_tok = fresh_gen(*ref_mix, prompt, 16, false);
      // Against the float64 reference, teacher-forced, in passes of 32 rows (from 34 tokens on all longer than a
      // round's rows, so each prompt's last row has the bits of one pass over it): 14 of 16 on sm_120, where at 26
      // and 35 tokens the two highest logits lie 0.04 and 0.02 apart and the reference takes the other.
      const int tf_agree = teacher_forced_matches(*cu_mix, prompt, ref_mix_tok);
      check(tf_agree >= 14, "mixed-quant cuda teacher-forced vs cpu_ref (" + std::to_string(tf_agree) + "/16)");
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

      // Streamed decode dense ring (decode_stream_all, no env mutation): exercises cross-layer deferred post_conv /
      // moe_sum / hc_scatter flush + expert_side join before slot switch on BF16 and mixed-quant Inkling-2 + drafters.
      std::printf("Inkling-2 streamed decode dense ring Gate 4 (BF16 + DFlash2, mixed-quant + Q8 DSpark)\n");
      {
        auto cu_bf16_stream_plain = load_engine(bf16_gguf.string(), "cuda",
                                                {.prefill_chunk = 32, .decode_stream_all = true});
        auto cu_bf16_stream_df = load_engine(bf16_gguf.string(), "cuda",
                                             {.speculative = true,
                                              .prefill_chunk = 32,
                                              .drafter = "dflash2",
                                              .drafter_files = {dflash2_bf16.string()},
                                              .decode_stream_all = true});
        auto cu_mix_stream_plain = load_engine(mixed_gguf.string(), "cuda",
                                               {.prefill_chunk = 32,
                                                .decode_stream_all = true});
        auto cu_mix_stream_dspark = load_engine(mixed_gguf.string(), "cuda",
                                                {.speculative = true,
                                                 .prefill_chunk = 32,
                                                 .drafter = "dspark",
                                                 .drafter_files = {dspark_q8.string()},
                                                 .decode_stream_all = true});
        check(same_tokens(fresh_gen(*cu_bf16_stream_plain, prompt, 24, false), cu_greedy),
              "streamed decode Gate 4: BF16 Inkling-2 plain greedy == non-streamed plain");
        check(same_tokens(fresh_gen(*cu_bf16_stream_plain, prompt, 24, true), cu_sampled),
              "streamed decode Gate 4: BF16 Inkling-2 plain sampled+penalties == non-streamed plain");
        check(same_tokens(fresh_gen(*cu_bf16_stream_df, prompt, 24, false), cu_greedy),
              "streamed decode Gate 4: BF16 Inkling-2 DFlash2 greedy == non-streamed plain");
        check(same_tokens(fresh_gen(*cu_bf16_stream_df, prompt, 24, true), cu_sampled),
              "streamed decode Gate 4: BF16 Inkling-2 DFlash2 sampled+penalties == non-streamed plain");
        check(same_tokens(fresh_gen(*cu_mix_stream_plain, prompt, 24, false), cu_mix_greedy),
              "streamed decode Gate 4: mixed-quant Inkling-2 plain greedy == non-streamed plain");
        check(same_tokens(fresh_gen(*cu_mix_stream_plain, prompt, 24, true), cu_mix_sampled),
              "streamed decode Gate 4: mixed-quant Inkling-2 plain sampled+penalties == non-streamed plain");
        check(same_tokens(fresh_gen(*cu_mix_stream_dspark, prompt, 24, false), cu_mix_greedy),
              "streamed decode Gate 4: mixed-quant Inkling-2 Q8 DSpark greedy == non-streamed plain");
        check(same_tokens(fresh_gen(*cu_mix_stream_dspark, prompt, 24, true), cu_mix_sampled),
              "streamed decode Gate 4: mixed-quant Inkling-2 Q8 DSpark sampled+penalties == non-streamed plain");
      }

      // ---- 4b. Every dense projection Q8_0, the sinks and the taps too (ggml-org's Inkling-2-Mini NVFP4): a round's
      // attention inputs staged once and its projections in one launch (option attn_group) ----
      {
        std::printf("Inkling-2 Q8_0 projections, sinks and taps beside NVFP4 and Q8_0 experts (attn_group)\n");
        TinySpec packed = spec;
        packed.gguf_experts = true;
        packed.q8_attn = true;
        const auto path = dir / "tiny_inkling2_q8_proj.gguf";
        // Seed 3006: this file's dense projections take 8-bit inputs as its experts do, so a changed expert sum that
        // crosses a quantization boundary of a later layer moves a row's logits far further than on the files above.
        write_tiny_inkling2(path, packed, true, 3006);
        // Gate 2 on a plain round, a four-row round with a rejected draft and the round after a rewind, at every
        // expert placement: the group launch (and, without it, a launch a projection) against the generic layers;
        // and each placement against the resident logits.
        const std::string q8x = "moe_nvfp4_rounds=q8,moe_situ=exact,";
        test_fused_rounds(path, "Q8_0 projections", prompt, 0, kCpuKlMixed, q8x, false);
        test_fused_rounds(path, "Q8_0 projections, a launch each", prompt, 0, kCpuKlMixed, q8x + "attn_group=0,",
                          false);
        // (The weights asked of L2 ahead on every GPU of sm_90 or later, not only where the GPU's table says so.)
        test_fused_rounds(path, "Q8_0 projections, asked ahead", prompt, 0, kCpuKlMixed, q8x + "ahead_blocks=8,",
                          false);
        // Every row of rounds of 1, 4, 8 and 16 rows (their drafts given: the generic layers' greedy tokens, all
        // accepted): the logits of the generic layers bit for bit, with the group launch, without it and without
        // graphs.
        std::vector<int32_t> want;
        {
          auto generic = load_engine(path.string(), "cuda", {.backend_opts = "fusion=0"});
          want = fresh_gen(*generic, prompt, 32, false);
        }
        std::vector<int32_t> cu_tokens;
        int sm_major = 0;  // the device's compute capability, where a session's graphs are read too
        auto rounds = [&](const std::string& opts, flyx_graph_stats* graphs = nullptr) {
          auto e = load_engine(path.string(), "cuda",
                               {.speculative = true, .lookup = true, .backend_opts = opts});
          Session s(e.get());
          std::string err;
          if (!s.init(&err)) throw std::runtime_error("session init: " + err);
          if (!test::publish_session_decode_home(s, &err)) throw std::runtime_error(err);
          const auto* api = e->api();
          const int vocab = e->model().desc().vocab, prefix = int(prompt.size());
          const flyx_gen_params plain = greedy_params();
          flyx_round_result r{};
          if (api->prefill(e->prefill_plan(), s.seq(), prompt.data(), prefix, &plain) || api->read(s.seq(), &r))
            throw std::runtime_error(api->last_error());
          std::vector<int32_t> tokens(r.tokens, r.tokens + r.n_tokens);
          std::vector<float> logits;
          auto round = [&](flyx_plan* p, const flyx_gen_params& g, int rows) {
            if (api->launch(p, s.seq(), &g) || api->read(s.seq(), &r)) throw std::runtime_error(api->last_error());
            tokens.insert(tokens.end(), r.tokens, r.tokens + r.n_tokens);
            for (int row = 0; row < rows; ++row) {
              const size_t at = logits.size();
              logits.resize(at + vocab);
              if (api->logits(s.seq(), row, logits.data() + at)) throw std::runtime_error(api->last_error());
            }
          };
          round(e->round_plan(0), plain, 1);
          for (size_t i = 0; i < e->lookup_widths().size(); ++i) {  // 3, 7 and 15 drafts
            const int width = e->lookup_widths()[i];
            if (tokens.size() + size_t(width) + 1 > want.size()) break;
            flyx_gen_params given = plain;
            given.drafts = want.data() + tokens.size();
            given.n_drafts = width;
            given.drafts_at = prefix + int(tokens.size());
            round(e->lookup_plan(i), given, width + 1);
          }
          if (cu_tokens.empty()) cu_tokens = tokens;
          check(tokens == cu_tokens, "Q8_0 projections: the rounds' tokens (" + opts + ")");
          if (graphs) {
            flyx_device_info device{};
            if (api->graph_stats(s.seq(), graphs) || api->probe(&device)) throw std::runtime_error(api->last_error());
            sm_major = device.sm_major;
          }
          return logits;
        };
        const auto generic = rounds("fusion=0");
        check(cu_tokens.size() == 30, "Q8_0 projections: rounds of 1, 4, 8 and 16 rows ran (" +
                                          std::to_string(cu_tokens.size()) + " tokens)");
        check(!generic.empty() && rounds("fusion=1") == generic,
              "Q8_0 projections Gate 2: every row of rounds of 1, 4, 8 and 16 rows, one launch == generic logits");
        check(rounds("attn_group=0") == generic,
              "Q8_0 projections Gate 2: every row of rounds of 1, 4, 8 and 16 rows, a launch each == generic logits");
        flyx_graph_stats unasked{}, asked{};
        check(rounds("ahead_blocks=0", &unasked) == generic && rounds("ahead_blocks=8", &asked) == generic,
              "Q8_0 projections: the projections' weights asked of L2 ahead or not == generic logits");
        // The requests are in the graphs the rounds launch from: a kernel and a fork a block more than the graphs of
        // rounds that ask none, on sm_90 and later (code compiled for the device's architecture: blocks_ahead asks
        // nothing before it, and the graphs are then the same).
        const bool asks = sm_major >= 9;
        auto holds_requests = [&](const flyx_graph_stats& with, const flyx_graph_stats& without) {
          return without.from_graph > 0 && with.from_graph == without.from_graph &&
                 with.without_graph == without.without_graph &&
                 (asks ? with.held > without.held : with.held == without.held);
        };
        auto graphs_of = [](const flyx_graph_stats& with, const flyx_graph_stats& without) {
          auto both = [](uint64_t a, uint64_t b) { return std::to_string(a) + " and " + std::to_string(b); };
          return "asked and not: " + both(with.from_graph, without.from_graph) + " rounds from a graph, " +
                 both(with.without_graph, without.without_graph) + " without, " + both(with.held, without.held) +
                 " bytes of graphs";
        };
        check(holds_requests(asked, unasked),
              "Q8_0 projections: rounds that ask ahead launch from graphs, which hold the requests (" +
                  graphs_of(asked, unasked) + ")");
        check(rounds("graphs=0") == generic && rounds("ahead_blocks=8,graphs=0") == generic,
              "Q8_0 projections: launched kernel by kernel, asking ahead or not == generic logits");
        check(rounds("pdl=0") == generic && rounds("pdl=1") == generic,
              "Q8_0 projections: with and without programmatic dependent launch == generic logits");
        // Gate 4.
        auto cu = load_engine(path.string(), "cuda", {.prefill_chunk = 32});
        auto cu_dspark = load_engine(path.string(), "cuda",
                                     {.speculative = true,
                                      .prefill_chunk = 32,
                                      .drafter = "dspark",
                                      .drafter_files = {dspark_q8.string()}});
        const auto greedy = fresh_gen(*cu, prompt, 24, false), sampled = fresh_gen(*cu, prompt, 24, true);
        check(same_tokens(fresh_gen(*cu_dspark, prompt, 24, false), greedy),
              "Q8_0 projections Gate 4: Q8 DSpark greedy == cuda plain");
        check(same_tokens(fresh_gen(*cu_dspark, prompt, 24, true), sampled),
              "Q8_0 projections Gate 4: Q8 DSpark sampled+penalties == cuda plain");
        // (Rounds of several sequences on this file: in the section "extended".  A wide round's
        // rows on a file of its layout, one sequence's: the run of their own, test_wide_rounds.)
        // Gate 3, on the same projections beside the mixed file's experts, whose rounds cpu_ref computes (an NVFP4
        // expert file's 8-bit rounds on NVFP4 experts are a contract of their own).  Every projection of this file
        // rounds its input to 8 bits, where the mixed file's check (15 of 16) has a third of them: 14 of 16 here
        // (RTX PRO 6000), the generic layers' count too (their logits are these, bit for bit).
        TinySpec mixed = spec;
        mixed.q8_attn = true;
        const auto mixed_path = dir / "tiny_inkling2_q8_proj_mixed.gguf";
        write_tiny_inkling2(mixed_path, mixed, true, 2007);
        auto ref = load_engine(mixed_path.string(), "cpu_ref");
        auto cu_mixed = load_engine(mixed_path.string(), "cuda", {.prefill_chunk = 32});
        auto cu_mixed_dspark = load_engine(mixed_path.string(), "cuda",
                                           {.speculative = true,
                                            .prefill_chunk = 32,
                                            .drafter = "dspark",
                                            .drafter_files = {dspark_q8.string()}});
        const int agree = teacher_forced_matches(*cu_mixed, prompt, fresh_gen(*ref, prompt, 16, false));
        check(agree >= 13, "Q8_0 projections, mixed experts: cuda teacher-forced vs cpu_ref (" +
                               std::to_string(agree) + "/16)");
        {
          auto generic = load_engine(mixed_path.string(), "cuda",
                                     {.prefill_chunk = 32, .backend_opts = "fusion=0"});
          check(fresh_gen(*generic, prompt, 24, false) == fresh_gen(*cu_mixed, prompt, 24, false),
                "Q8_0 projections, mixed experts Gate 2: fusion=0 == fusion=1");
        }
        check(same_tokens(fresh_gen(*cu_mixed_dspark, prompt, 24, false), fresh_gen(*cu_mixed, prompt, 24, false)),
              "Q8_0 projections, mixed experts Gate 4: Q8 DSpark greedy == cuda plain");
      }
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
        // window; the DSpark Full ring holds a snapshot's window max_snap_lag rows behind a pass end, none at alignment 1
        // (the ShortConv windows inside a pass are not kept).  A pass of more rows (a plan lowered wider, as a prefill
        // borrow's) is refused, and so is a snapshot asked for further back: never dropped, whose checkpoint would hold
        // the pass end's state.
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
          check(api->seq_limits && api->seq_limits(s.seq(), 0, &lim) == 0, "seq_limits: the CUDA backend reports them");
          const int align = std::max(1, int(api->prefill_align(paged->bmodel())));
          std::printf("seq_limits: max_rows %d, max_snap_lag %d, align %d\n", lim.max_rows, lim.max_snap_lag, align);
          check(lim.max_rows >= paged->prefill_chunk() && lim.max_rows < 400,
                "seq_limits: pageable K/V caps a pass at its ring (" + std::to_string(lim.max_rows) + " rows)");
          check(align == 1 ? lim.max_snap_lag == 0
                           : lim.max_snap_lag >= paged->prefill_chunk() && lim.max_snap_lag < 400,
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

      // ---- 5g. A checkpoint's rings copied after it, on default loads ----
      // In the section "extended" (ctest's inkling2_cuda_extended), which quick does not take: "core"
      // (inkling2_cuda_core) is one of its tests.
      if (run_section("extended")) {
        // A checkpoint's rings in host memory after the checkpoint: the bytes and the state of a copy made at once.
        // Prompts of twice the target's ring and 4 tokens (a window across its slots' end; the passes after half of
        // them go round it), replies of a ring, at a context of 1024 that holds them.  Plain decoding; DSpark's 7
        // drafts, over binary16 caches, over FP8 caches (their scales a position too), and with DSpark's Full layer
        // kept as a ring beside the sliding-window layers' (mtp_window=16).
        const int ring = target_ring();
        const auto late_prompt = seeded_prompt(2 * ring + 4, 5, 13), late_beside = seeded_prompt(2 * ring + 4, 9, 7);
        auto late_engine = [&](bool drafted, int kv, const std::string& opts) {
          LoadOpts o{.max_ctx = 1024, .prefill_chunk = 32, .kv = kv, .backend_opts = opts};
          if (drafted) {
            o.speculative = true;
            o.drafter = "dspark";
            o.drafter_files = {dspark_bf16.string()};
          }
          return load_engine(bf16_gguf.string(), "cuda", o);
        };
        late_checkpoints(late_engine(false, FLYX_KV_16, "").get(), late_prompt, late_beside, 0, ring,
                         "Inkling-2 plain decoding");
        late_checkpoints(late_engine(true, FLYX_KV_16, "").get(), late_prompt, late_beside, 7, ring,
                         "Inkling-2 with DSpark's 7 drafts");
        late_checkpoints(late_engine(true, FLYX_KV_FP8, "").get(), late_prompt, late_beside, 7, ring,
                         "Inkling-2 with DSpark's 7 drafts, FP8 K/V");
        late_checkpoints(late_engine(true, FLYX_KV_16, "mtp_window=16").get(), late_prompt, late_beside, 7, ring,
                         "Inkling-2 with DSpark's 7 drafts, its Full layer a ring of 16 positions' window");
        {
          // These checkpoints under the rounds a reply chooses among (plain decoding first): DSpark's widest, and
          // plain rounds of two sequences.  By the model's own report as it closes, those rounds ran their rows
          // together, and the rings' copies were made after their checkpoints.
          StderrCapture log(dir / "late_checkpoints.log");
          int launched = 0;
          {
            auto chosen = load_engine(bf16_gguf.string(), "cuda",
                                      {.speculative = true,
                                       .max_ctx = 1024,
                                       .prefill_chunk = 32,
                                       .width = kChosen,
                                       .drafter = "dspark",
                                       .drafter_files = {dspark_bf16.string()},
                                       .backend_opts = "",
                                       .verbose = 1});
            launched = late_checkpoints(chosen.get(), late_prompt, late_beside, -1, ring,
                                        "Inkling-2 with DSpark's widest round of " +
                                            std::to_string(chosen->widths().back()) + " drafts");
          }
          const std::string report = log.finish();
          const long ran = shared_rounds_reported(report);
          const long copied = reported_before(report, " checkpoints' rings copied after them");
          check(launched > 0 && ran == launched && copied > 0,
                "  its rounds of two sequences ran their rows together (" + std::to_string(ran) + " of " +
                    std::to_string(launched) + "), " + std::to_string(copied) +
                    " checkpoints' rings copied after them");
        }
      }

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
          test_shared_drafts(dir, target.string(), drafter.string(), tag, /*in_flight=*/!packed);
          if (!packed) test_lora_two_stage(dir, wide, target.string(), drafter.string(), prompt);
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
          // What the default holds for it: the two 1-bit copies (inside paged drafter_weights slabs); unified paged
          // loads never allocate unpaged legacy NVFP4 copies under draft_head=full, for either bf16 or packed heads.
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
          check(held >= copies && held <= copies + 1024,
                tag + ": the default holds the head's and the Markov head's 1-bit copies (" + std::to_string(held) +
                    " bytes against draft_head=full, want " + std::to_string(copies) + ")");
        }
      }
      }  // extended

      // ---- 6b. Rounds of several sequences (launch_batch) on the BF16 file and on the file of Q8_0
      // projections ----
      if (run_section("extended")) {
        test_host_kv_serial(dir, bf16_gguf.string(), dspark_bf16.string());
        test_shared_rounds(dir, bf16_gguf.string(), dspark_bf16.string());
        test_shared_logits(bf16_gguf.string());
        test_shared_copy(dir, bf16_gguf.string(), dspark_bf16.string());
        test_shared_rows_graph(dir, bf16_gguf.string(), dspark_bf16.string());
        test_shared_in_flight(dir, bf16_gguf.string(), dspark_bf16.string());
        test_scheduler_shared(dir, bf16_gguf.string(), dspark_bf16.string());

        // The file whose every dense projection is Q8_0, as the section "core" writes it (4b: the same spec and seed,
        // so the same bytes), for a run of this section without that one.
        TinySpec packed = spec;
        packed.gguf_experts = true;
        packed.q8_attn = true;
        const auto path = dir / "tiny_inkling2_q8_proj.gguf";
        write_tiny_inkling2(path, packed, true, 3006);
        // Rounds of several sequences on this file.  Their attention inputs reach the group launch as a sequence's
        // own round's do, through the boundary's kernel on every sequence's rows (shortconv_res_mix_norm_seqs: the
        // inputs' norm in 8 bits); with fusion=0 through the boundary's parts (each sequence's convolution, one mix,
        // the inputs' norms staged in 8 bits).  Every sequence the ring entries it gets alone; the rows' graph kept
        // for whichever sequences have the rows.
        std::printf("Inkling-2 Q8_0 projections: rounds of several sequences\n");
        test_shared_rounds(dir, path.string(), dspark_q8.string());
        test_shared_rows_graph(dir, path.string(), dspark_q8.string());
      }

      // ---- 7. 16-row lookup/adaptive/oracle rounds + Class K prefill width invariance + mapped prefill borrow ----
      if (run_section("wide")) {
      // 16-row (width=15) row-count invariance + adaptive conditional graphs (rounds chosen) + oracle + lookup.
      for (const bool mixed : {false, true}) {
        const std::string tag = mixed ? "mixed-quant" : "bf16";
        const auto& tgt = mixed ? mixed_gguf : bf16_gguf;
        const auto& df = mixed ? dflash2_q8 : dflash2_bf16;
        auto e_plain = load_engine(tgt.string(), "cuda", {.prefill_chunk = 32});
        const auto want48 = fresh_gen(*e_plain, prompt, 48, false);
        const auto want48_s = fresh_gen(*e_plain, prompt, 48, true);

        // 16-row lookup round (width=15, 14 accepted + 1 rejected) logits vs 1-row plain and fusion=0 vs fusion=1.
        for (const std::string fusion : {"fusion=0", "fusion=1"}) {
          auto e16 = load_engine(tgt.string(), "cuda",
                                 {.speculative = true,
                                  .lookup = true,
                                  .prefill_chunk = 32,
                                  .width = 0,
                                  .backend_opts = "blocks=packed," + fusion});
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
              if (!test::publish_session_decode_home(sr, &serr)) throw std::runtime_error(serr);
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
            if (!test::publish_session_decode_home(s16, &serr)) throw std::runtime_error(serr);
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
        const std::vector<int> narrow_widths{256, 512, 1024, 2048, 4096};
        int reported_max_rows = 0;
        struct SweepRef {
          std::vector<float> prefill_logits;
          std::vector<int32_t> tokens;
        };
        auto run_width_sweep = [&](const WidthCase& tc, const std::vector<int>& widths, int ctx,
                                   const std::vector<int32_t>& prompt, const char* prefix, bool query_max_rows) {
          std::vector<float> ref_prefill_logits(spec.vocab_unpadded);
          std::vector<float> ref_decode_logits(spec.vocab_unpadded);
          std::vector<int32_t> ref_tokens;
          for (const int w : widths) {
            auto eng = load_engine(tc.path, "cuda",
                                   {.max_ctx = ctx, .prefill_chunk = w, .kv = tc.kv, .kv_method = "exact"});
            if (query_max_rows && !reported_max_rows) {
              flyx_backend_abilities abilities{};
              check(flyx_backend_query_abilities(eng->api(), eng->bmodel(), &abilities) == 0 &&
                        abilities.prefill_launch_rows > 0,
                    "Class K: the backend reports the model's prefill launch limit");
              reported_max_rows = abilities.prefill_launch_rows;
            }
            check(eng->prefill_chunk() == w,
                  std::string(prefix) + tc.tag + " w=" + std::to_string(w) + ": prefill_chunk honored");
            std::vector<float> prefill_logits(spec.vocab_unpadded);
            std::vector<float> decode_logits(spec.vocab_unpadded);
            std::vector<int32_t> tokens;
            {
              Session s1(eng.get());
              std::string err;
              if (!s1.init(&err)) throw std::runtime_error("session init: " + err);
              (void)run_gen(s1, prompt, 1, false);
              if (eng->api()->logits(s1.seq(), 0, prefill_logits.data()) != 0)
                throw std::runtime_error("logits(prefill) failed");
            }
            {
              Session s2(eng.get());
              std::string err;
              if (!s2.init(&err)) throw std::runtime_error("session init: " + err);
              tokens = run_gen(s2, prompt, 16, false);
              if (eng->api()->logits(s2.seq(), 0, decode_logits.data()) != 0)
                throw std::runtime_error("logits(decode) failed");
            }
            if (w == widths[0]) {
              ref_prefill_logits = std::move(prefill_logits);
              ref_decode_logits = std::move(decode_logits);
              ref_tokens = std::move(tokens);
            } else {
              const std::string label = std::string(prefix) + tc.tag + " w=" + std::to_string(w) + " vs w=256";
              check(std::memcmp(prefill_logits.data(), ref_prefill_logits.data(),
                                ref_prefill_logits.size() * sizeof(float)) == 0,
                    label + ": bit-identical prefill logits");
              check(same_tokens(tokens, ref_tokens), label + ": identical greedy tokens");
              check(std::memcmp(decode_logits.data(), ref_decode_logits.data(),
                                ref_decode_logits.size() * sizeof(float)) == 0,
                    label + ": bit-identical post-decode logits");
            }
          }
          return SweepRef{std::move(ref_prefill_logits), std::move(ref_tokens)};
        };

        for (const auto& tc : cases) {
          const auto ref = run_width_sweep(tc, narrow_widths, 5120, k_prompt, "Class K ", true);
          const auto& ref_tokens = ref.tokens;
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

        // Option loop_ctrl_stack (prompt passes: a block's loop gate controllers' inputs normed once and their down
        // projections in one launch) on files whose gate rank the
        // fused up projection takes (32; the files above have 16, whose controllers keep their own launches): one
        // of bf16 projections, and one on the layout of ggml-org's Inkling-2-Mini NVFP4 file (every attention
        // projection, sink and tap Q8_0 beside NVFP4 and Q8_0 experts), where the stack leaves q's applied rows to
        // the projections' norm, which writes them in 8 bits for both its GEMMs (proj_norm_q8).  The same bits with
        // the option off, a pass's rows whatever its width, and the generic layers' tokens; and by the backend's
        // own report (verbose, as a model closes) the looped attention blocks ran their controllers as the option
        // says: together, or a controller a launch.
        {
          TinySpec ranked = spec;
          ranked.gate_rank = 32;
          TinySpec ranked_q8 = ranked;
          ranked_q8.gguf_experts = true, ranked_q8.q8_attn = true;
          const auto ranked_gguf = dir / "tiny_inkling2_rank32.gguf";
          const auto ranked_q8_gguf = dir / "tiny_inkling2_rank32_q8_proj.gguf";
          write_tiny_inkling2(ranked_gguf, ranked, false, 1001);
          write_tiny_inkling2(ranked_q8_gguf, ranked_q8, true, 2009);
          struct Case {
            int w;
            const char* opt;
            bool logits, tokens;    // held to the file's first case: the prefill logits' bits, the greedy tokens
            bool together;          // the report: the blocks' controllers together
          };
          struct File {
            std::filesystem::path path;
            const char* what;
            std::vector<Case> cases;
          };
          const std::vector<File> files = {
              {ranked_gguf,
               "bf16 projections",
               {Case{256, "", true, true, true}, Case{256, "loop_ctrl_stack=0", true, false, false},
                Case{256, "fusion=0", false, true, false}, Case{1024, "", true, false, true}}},
              {ranked_q8_gguf,
               "Q8_0 projections",
               {Case{256, "", true, false, true}, Case{256, "loop_ctrl_stack=0", true, false, false}}}};
          for (const File& f : files) {
            std::vector<float> ref_logits;
            std::vector<int32_t> ref_tokens;
            for (const Case& c : f.cases) {
              std::vector<float> logits(spec.vocab_unpadded);
              std::vector<int32_t> tokens;
              StderrCapture log(dir / "loop_controllers.log");
              {
                auto eng = load_engine(f.path.string(), "cuda",
                                       {.max_ctx = 5120, .prefill_chunk = c.w, .backend_opts = c.opt, .verbose = 1});
                if (c.logits) {
                  Session s1(eng.get());
                  std::string err;
                  if (!s1.init(&err)) throw std::runtime_error("session init: " + err);
                  (void)run_gen(s1, k_prompt, 1, false);
                  if (eng->api()->logits(s1.seq(), 0, logits.data()) != 0)
                    throw std::runtime_error("logits(prefill) failed");
                }
                if (c.tokens) tokens = fresh_gen(*eng, k_prompt, 16, false);
              }
              const std::string report = log.finish();
              const long together =
                  std::max(0L, reported_before(report, " looped attention blocks' controllers together"));
              const long each = std::max(0L, reported_before(report, " a controller a launch"));
              const std::string label = std::string("loop controllers, gate rank 32, ") + f.what + ", w=" +
                                        std::to_string(c.w) + " " + (*c.opt ? c.opt : "stacked");
              check(c.together ? together > 0 && each == 0 : together == 0 && each > 0,
                    label + ": the looped attention blocks' controllers ran " +
                        (c.together ? "together" : "a controller a launch") + " (" + std::to_string(together) +
                        " together, " + std::to_string(each) + " a controller a launch)");
              if (ref_logits.empty()) {
                ref_logits = logits;
                ref_tokens = tokens;
                continue;
              }
              if (c.tokens)
                check(same_tokens(tokens, ref_tokens), label + " vs w=256 stacked: identical greedy tokens");
              if (c.logits)
                check(std::memcmp(logits.data(), ref_logits.data(), ref_logits.size() * sizeof(float)) == 0,
                      label + " vs w=256 stacked: bit-identical prefill logits");
            }
          }
          test_lora_loop_ctrls(dir, ranked, ranked_gguf,
                               std::vector<int32_t>(k_prompt.begin(), k_prompt.begin() + 300));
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
            const auto [ref_prefill_logits, ref_tokens] =
                run_width_sweep(tc, wide_widths, wide_ctx, long_prompt, "Class K wide ", false);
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

        // Cross a wide prefill boundary with half the experts on host, then
        // return to the solved decode layout and compare both logits and tokens.
        {
          TinySpec wide = spec;
          wide.H = 256;
          wide.inter = 512;
          wide.n_experts = 8;
          const auto path = dir / "tiny_inkling2_mapped_wide.gguf";
          write_tiny_inkling2(path, wide, false, 2004);
          const json rules = json::array({{{"kind", "expert_group"}, {"parts", {1}}, {"keep", "host_read"}}});
          test::PlacementPlan plan(4096, rules, 4);
          auto run = [&](bool mapped, int tokens) {
            auto eng = load_engine(path.string(), "cuda",
                                   {.max_ctx = 5120, .prefill_chunk = mapped ? 4096 : 256,
                                    .backend_opts = "blocks=packed,expert_path=mapped",
                                    .plan_file = mapped ? plan.path() : ""});
            Session session(eng.get());
            std::string err;
            if (!session.init(&err)) throw std::runtime_error(err);
            auto got = run_gen(session, k_prompt, tokens, false);
            std::vector<float> logits(eng->model().desc().vocab);
            if (eng->api()->logits(session.seq(), 0, logits.data())) throw std::runtime_error(eng->api()->last_error());
            return std::pair{got, logits};
          };
          for (int n : {1, 17}) {
            const auto ref = run(false, n), mapped = run(true, n);
            check(int(ref.first.size()) == n && ref == mapped,
                  "mapped wide prefill: identical tokens and logits after " + std::to_string(n) + " tokens");
          }
          // Phase 1 NVFP4 refusal: relative attention reads FP8 or binary16 K/V only.
          {
            EngineOptions eo;
            eo.backend = "cuda";
            eo.max_ctx = 512;
            eo.speculative = false;
            eo.kv = FLYX_KV_NVFP4;
            Engine e4;
            std::string err4;
            check(!e4.load(path.string(), eo, &err4) &&
                      err4.find("Inkling-2's relative attention reads FP8 or binary16 K/V") != std::string::npos,
                  "Inkling-2 refuses --kv nvfp4 with an explicit message: " + err4);
          }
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
