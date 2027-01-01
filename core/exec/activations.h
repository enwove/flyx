// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill-only intermediate activation readout: hook specification, resolved capture plan, host canonicalization
// (GDN TILED -> HF GROUPED head order), and tensor result packing.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "flyx/backend_abi.h"

namespace flyx {

inline constexpr size_t kMaxCaptureHooks = 4096;
inline constexpr size_t kMaxCapturePositions = 65536;
inline constexpr uint64_t kMaxCaptureBytes = 512ULL << 20;  // 512 MiB total float32 capture payload cap

struct ActivationHookSpec {
  int32_t layer = 0;
  std::string proj;
  bool want_in = false;
  bool want_out = false;
  // When true (cross-product layers x projections), skip projections not present on this layer's block kind
  // (e.g. self_attn.o_proj on a GDN layer), while still rejecting invalid layers and unknown projection names.
  bool skip_missing_on_layer = false;
};

struct ActivationCaptureSpec {
  std::vector<ActivationHookSpec> hooks;
  std::vector<int32_t> positions;  // empty defaults to {-1}; negative indices resolve from n_tokens
  bool no_prefix_reuse = false;
};

struct CapturedTensor {
  std::string name;
  int32_t rows = 0;
  int32_t cols = 0;
  std::vector<float> data;
};

struct CapturedTensorView {
  std::string name;
  int32_t rows = 0;
  int32_t cols = 0;
  const float* data = nullptr;
  size_t count = 0;
};

struct ActivationCaptureResult {
  std::vector<CapturedTensor> tensors;
  int32_t prompt_tokens = 0;
  int32_t reused_tokens = 0;
  std::vector<int32_t> positions;
};

// Permute a captured GDN activation buffer [n_rows, dim] in place from GGUF TILED value-head order
// (v_tiled = i * nk + k, rep = nv / nk) to Hugging Face GROUPED order (v_hf = k * rep + i).
// No-op for projections/sides that are already head-order invariant (e.g. gdn.out:out, gdn.qkv/z/b/a:in).
void canonicalize_gdn_tiled_to_grouped(flyx_proj_kind proj, bool is_out, int32_t nk, int32_t nv, int32_t dk,
                                       int32_t dv, int32_t n_rows, float* data);

// Resolve prompt positions (negative indices resolved against `n_tokens`, sorted ascending and deduplicated).
// Empty input defaults to {n_tokens - 1}.
bool resolve_capture_positions(const std::vector<int32_t>& raw, int32_t n_tokens, std::vector<int32_t>* out,
                               std::string* err);

// Runtime capture plan attached to GenerateRequest for a single prefill run.
struct ActivationCapturePlan {
  struct Hook {
    int32_t layer = 0;
    interfaces::ResolvedHook resolved;
    bool want_in = false;
    bool want_out = false;
    std::vector<float> in_data;
    std::vector<float> out_data;
  };

  std::vector<Hook> hooks;
  std::vector<int32_t> positions;  // sorted ascending unique non-negative prompt positions
  bool no_prefix_reuse = false;
  bool canonicalized = false;

  // ABI views pointing into `hooks[i].in_data` / `out_data` and `positions`.
  std::vector<flyx_activation_hook> abi_hooks;
  flyx_activation_capture abi{};

  int32_t min_position() const { return positions.empty() ? 0 : positions.front(); }

  static bool build(const interfaces::Model& model, const ActivationCaptureSpec& spec, int32_t n_tokens,
                    std::shared_ptr<ActivationCapturePlan>* out, std::string* err);

  // Permute any GDN TILED buffers into HF GROUPED order once after prefill completes.
  void canonicalize(const flyx_model_desc& desc);

  uint64_t total_bytes() const;
  std::vector<CapturedTensorView> views() const;
  ActivationCaptureResult to_result(int32_t prompt_tokens, int32_t reused_tokens) const;
  // The tensors as a safetensors file, what they were read from in its metadata.
  bool to_safetensors(int32_t prompt_tokens, int32_t reused_tokens, const std::string& model, const std::string& lora,
                      std::string* out, std::string* err) const;
};

}  // namespace flyx
