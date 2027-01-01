// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The model that cpu_ref runs: a description's blocks and states, and its weights in float64 (weights.cpp).
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "backends/common/capture_rules.h"
#include "backends/common/packed_rows.h"
#include "core/interfaces/adapter_sizing.h"
#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {

using Vec = std::vector<double>;

// How a linear rounds its inputs before the product.
enum class Inputs : uint8_t {
  kExact,      // not at all: a weight held in floats
  kBf16,       // NVFP4 weights
  kBinary16,   // over a row's scale: GGML blocks
  kQ8,         // 8-bit integers with a scale per 32 values, in every pass (FLYX_ACT_Q8)
  kMxfp8,      // MXFP4 weights asked for it (FLYX_ACT_MXFP8)
  kMxfp8Q8,    // ... MXFP8 in passes of more than FLYX_MAX_ROWS rows, 8 bits in rounds
  kNvfp4Bf16,  // NVFP4 in those passes, bf16 in rounds
};

struct RefModel {
  int hidden = 0, vocab = 0;
  std::vector<flyx_block> blocks;
  std::vector<flyx_state> states;
  CaptureRules capture;
  // Per weight; every floating-point one (bf16, f16, f32, NVFP4, GGML blocks) decoded to float64 at open, so the
  // ops read doubles instead of decoding each element again in every call.
  std::vector<const flyx_tensor_view*> W;
  std::unordered_map<int, std::unique_ptr<PackedRows>> packed;
  std::unordered_map<int, double> packed_scale;
  std::vector<std::unique_ptr<std::vector<double>>> owned;
  std::vector<std::unique_ptr<flyx_tensor_view>> owned_views;
  std::vector<Inputs> inputs;           // per weight
  std::unordered_set<int> packed_lora;  // weight indices decoded from FLYX_DT_LORA_Q4_64 / FLYX_DT_LORA_Q8_64 (B^T)
  mutable std::unordered_map<int, Vec> cache;
  // A clustered head's token order (flyx_kv_shared_mtp_block token_order) as int32, by weight: checked at open.
  std::unordered_map<int, std::vector<int32_t>> token_orders;
  int dflash = -1;  // the tapped drafter's block (DFlash2's, DSpine's or EAGLE-4's), -1: none
  int dspark = -1;  // the DSpark drafter block, -1: none
  int dflash_tap_off = 0, dspark_tap_off = 0, total_taps = 0;
  int ring_width = 0;
  // Every residual add of the stack a weight with NVFP4 inputs, its product added as it is, and the embedding a bf16
  // table, its rows as stored: the engine keeps a prefill pass's residual in bf16 (as vLLM, SGLang and basalt do),
  // each sum in float32 then rounded.
  bool res16 = false;
  // Option profile=1: milliseconds by kind of node, printed when the model closes.
  bool profile = false;
  // Option vision_room=N (tests): the encoder holds N patches of one image, as a GPU short of memory would, so a test
  // caps an image without one (vision_room).  -1: no bound, its buffers being host memory.
  int vision_room = -1;
  bool resource_plan_active = false;
  uint32_t resource_plan_phase = 0;
  uint32_t resource_plan_objects = 0;
  uint32_t resource_plan_steps = 0;
  kv_storage::KvFormat kv_format = kv_storage::KvFormat::binary16;
  mutable std::unordered_map<std::string, double> profile_ms;
  mutable std::mutex mu;  // cache and profile_ms: sessions may run on several threads

  ~RefModel() {
    if (!profile || profile_ms.empty()) return;
    std::vector<std::pair<double, std::string>> by;
    double total = 0;
    for (const auto& [what, ms] : profile_ms) by.emplace_back(ms, what), total += ms;
    std::sort(by.rbegin(), by.rend());
    std::fprintf(stderr, "cpu_ref profile: %.0f ms in the nodes\n", total);
    for (const auto& [ms, what] : by) std::fprintf(stderr, "  %9.1f ms  %s\n", ms, what.c_str());
  }
  // Adds the time since t0 to `what` when profiling.
  void timed(const char* what, std::chrono::steady_clock::time_point t0) const {
    if (!profile) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> lock(mu);
    profile_ms[what] += ms;
  }

  const flyx_tensor_view* w(int i) const {
    if (i < 0 || i >= int(W.size())) throw std::runtime_error("weight " + std::to_string(i) + " missing");
    return W[size_t(i)];
  }
  // Small tensors (norm weights, conv kernels, gate params) as doubles.
  const Vec& vec(int i) const {  // an element's reference outlives later insertions
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(i);
    if (it != cache.end()) return it->second;
    return cache.emplace(i, ops::to_vec(w(i))).first->second;
  }
  const flyx_block& block(int i) const { return blocks[size_t(i)]; }
};

using interfaces::adapter_sizing::has_adapters;
inline bool attn_has_adapter(const flyx_attn_block& a) {
  return has_adapters(a.lora, 4) || has_adapters(&a.gate_lora, 1);
}

// An MLP block's SwiGLU added as it is (the CUDA backend's MlpBlock::plain): no other activation, no norm after down,
// no layer scalar, no per-layer stage.
inline bool mlp_plain(const flyx_mlp_block& f) {
  return f.act == FLYX_MOE_SWIGLU && !f.has_post_norm && !f.has_out_scale && !f.has_per_layer;
}

inline bool mlp_takes_lora(const flyx_mlp_block& f) {
  return f.act == FLYX_MOE_SWIGLU && !f.body_only && !f.has_out_scale && !f.has_per_layer;
}

inline bool has_mrope(const flyx_attn_block& b) {
  return b.mrope_section[0] > 0 || b.mrope_section[1] > 0 || b.mrope_section[2] > 0;
}

// What `desc` holds, checked and made ready to run, in m, whose blocks and states are set (description.cpp).  Throws
// what is wrong with it.
void read_description(const flyx_model_desc& desc, const flyx_open_options& options, RefModel* m);

// Its parts.  Every weight (weights.cpp):
void read_weights(const flyx_model_desc& desc, const flyx_open_options& options, RefModel* m);
// A block's adapters, checked, their rows in the order of the weights' (adapters.cpp).
void read_adapters(const flyx_model_desc& desc, int block, RefModel* m);

}  // namespace flyx::backends::cpu_ref
