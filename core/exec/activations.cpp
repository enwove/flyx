// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/activations.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <unordered_map>

#include "core/modelfile/safetensors_write.h"

namespace flyx {

void canonicalize_gdn_tiled_to_grouped(flyx_proj_kind proj, bool is_out, int32_t nk, int32_t nv, int32_t dk,
                                       int32_t dv, int32_t n_rows, float* data) {
  if (!data || n_rows <= 0 || nk <= 0 || nv <= 0 || nv % nk != 0 || dk <= 0 || dv <= 0) return;
  const int32_t rep = nv / nk;
  if (rep <= 1) return;  // TILED == GROUPED when nk == nv

  auto permute_heads = [&](int32_t row_stride, int32_t col_offset, int32_t head_width) {
    std::vector<float> tmp(static_cast<size_t>(nv) * static_cast<size_t>(head_width));
    for (int32_t r = 0; r < n_rows; ++r) {
      float* row = data + static_cast<size_t>(r) * static_cast<size_t>(row_stride) + static_cast<size_t>(col_offset);
      for (int32_t k = 0; k < nk; ++k) {
        for (int32_t i = 0; i < rep; ++i) {
          const int32_t v_tiled = i * nk + k;
          const int32_t v_hf = k * rep + i;
          std::memcpy(tmp.data() + static_cast<size_t>(v_hf) * static_cast<size_t>(head_width),
                      row + static_cast<size_t>(v_tiled) * static_cast<size_t>(head_width),
                      static_cast<size_t>(head_width) * sizeof(float));
        }
      }
      std::memcpy(row, tmp.data(), tmp.size() * sizeof(float));
    }
  };

  if (proj == FLYX_PROJ_GDN_OUT && !is_out) {
    permute_heads(nv * dv, 0, dv);
  } else if (proj == FLYX_PROJ_GDN_Z && is_out) {
    permute_heads(nv * dv, 0, dv);
  } else if (proj == FLYX_PROJ_GDN_QKV && is_out) {
    const int32_t qk_dim = 2 * nk * dk;
    permute_heads(qk_dim + nv * dv, qk_dim, dv);
  } else if ((proj == FLYX_PROJ_GDN_B || proj == FLYX_PROJ_GDN_A) && is_out) {
    permute_heads(nv, 0, 1);
  }
}

bool resolve_capture_positions(const std::vector<int32_t>& raw, int32_t n_tokens, std::vector<int32_t>* out,
                               std::string* err) {
  if (n_tokens <= 0) {
    if (err) *err = "activation capture requires at least one prompt token";
    return false;
  }
  std::vector<int32_t> resolved;
  if (raw.empty()) {
    resolved.push_back(n_tokens - 1);
  } else {
    resolved.reserve(raw.size());
    for (int32_t p : raw) {
      const int64_t idx = p < 0 ? static_cast<int64_t>(n_tokens) + static_cast<int64_t>(p) : static_cast<int64_t>(p);
      if (idx < 0 || idx >= n_tokens) {
        if (err) {
          *err = "capture position " + std::to_string(p) + " out of range for prompt of " + std::to_string(n_tokens) +
                 " tokens";
        }
        return false;
      }
      resolved.push_back(static_cast<int32_t>(idx));
    }
    std::sort(resolved.begin(), resolved.end());
    resolved.erase(std::unique(resolved.begin(), resolved.end()), resolved.end());
  }
  if (out) *out = std::move(resolved);
  return true;
}

bool ActivationCapturePlan::build(const interfaces::Model& model, const ActivationCaptureSpec& spec, int32_t n_tokens,
                                  std::shared_ptr<ActivationCapturePlan>* out, std::string* err) {
  if (spec.hooks.empty()) {
    if (err) *err = "activation capture requires at least one hook";
    return false;
  }
  if (spec.hooks.size() > kMaxCaptureHooks) {
    if (err) *err = "activation capture exceeds maximum hook count (" + std::to_string(kMaxCaptureHooks) + ")";
    return false;
  }
  if (spec.positions.size() > kMaxCapturePositions) {
    if (err) {
      *err = "activation capture exceeds maximum position count (" + std::to_string(kMaxCapturePositions) + ")";
    }
    return false;
  }
  auto plan = std::make_shared<ActivationCapturePlan>();
  plan->no_prefix_reuse = spec.no_prefix_reuse;
  if (!resolve_capture_positions(spec.positions, n_tokens, &plan->positions, err)) return false;

  const size_t n_pos = plan->positions.size();
  std::unordered_map<uint64_t, size_t> seen;
  seen.reserve(spec.hooks.size());

  for (const ActivationHookSpec& hs : spec.hooks) {
    if (!hs.want_in && !hs.want_out) {
      if (err) *err = "capture hook on layer " + std::to_string(hs.layer) + " '" + hs.proj + "' requests neither side";
      return false;
    }
    interfaces::ResolvedHook rh;
    interfaces::ProjectionResolveStatus status = interfaces::ProjectionResolveStatus::kOk;
    if (!model.resolve_projection(hs.layer, hs.proj, &rh, err, &status)) {
      if (hs.skip_missing_on_layer && status == interfaces::ProjectionResolveStatus::kNotOnLayer) {
        if (err) err->clear();
        continue;
      }
      return false;
    }
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(rh.block)) << 32) |
                         static_cast<uint64_t>(static_cast<uint32_t>(rh.proj));
    const auto it = seen.find(key);
    if (it != seen.end()) {
      Hook& existing = plan->hooks[it->second];
      existing.want_in = existing.want_in || hs.want_in;
      existing.want_out = existing.want_out || hs.want_out;
      continue;
    }
    seen.emplace(key, plan->hooks.size());
    Hook hk;
    hk.layer = hs.layer;
    hk.resolved = std::move(rh);
    hk.want_in = hs.want_in;
    hk.want_out = hs.want_out;
    plan->hooks.push_back(std::move(hk));
  }
  if (plan->hooks.empty()) {
    if (err) *err = "activation capture: no requested projections matched the specified layers";
    return false;
  }

  // Enforce total payload budget before allocating any float32 buffers so large requests fail cleanly instead of OOMing.
  uint64_t total_bytes = 0;
  auto add_buf_bytes = [&](int32_t dim, uint64_t* out_elems) -> bool {
    if (dim <= 0) {
      if (err) *err = "activation capture projection has non-positive dimension";
      return false;
    }
    const uint64_t u_pos = static_cast<uint64_t>(n_pos);
    const uint64_t u_dim = static_cast<uint64_t>(dim);
    if (u_pos > std::numeric_limits<uint64_t>::max() / u_dim) {
      if (err) *err = "activation capture buffer size overflow";
      return false;
    }
    const uint64_t elems = u_pos * u_dim;
    if (elems > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / sizeof(float)) ||
        elems > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
      if (err) *err = "activation capture buffer size overflow";
      return false;
    }
    const uint64_t bytes = elems * sizeof(float);
    if (bytes > kMaxCaptureBytes || total_bytes > kMaxCaptureBytes - bytes) {
      if (err) {
        *err = "activation capture payload exceeds maximum budget of " +
               std::to_string(kMaxCaptureBytes >> 20) + " MiB";
      }
      return false;
    }
    total_bytes += bytes;
    *out_elems = elems;
    return true;
  };

  std::vector<uint64_t> in_elems(plan->hooks.size(), 0);
  std::vector<uint64_t> out_elems(plan->hooks.size(), 0);
  for (size_t i = 0; i < plan->hooks.size(); ++i) {
    const Hook& hk = plan->hooks[i];
    if (hk.want_in && !add_buf_bytes(hk.resolved.in_dim, &in_elems[i])) return false;
    if (hk.want_out && !add_buf_bytes(hk.resolved.out_dim, &out_elems[i])) return false;
  }

  try {
    plan->abi_hooks.resize(plan->hooks.size());
    for (size_t i = 0; i < plan->hooks.size(); ++i) {
      Hook& hk = plan->hooks[i];
      if (hk.want_in) hk.in_data.assign(static_cast<size_t>(in_elems[i]), 0.f);
      if (hk.want_out) hk.out_data.assign(static_cast<size_t>(out_elems[i]), 0.f);
      flyx_activation_hook& ah = plan->abi_hooks[i];
      ah.block = hk.resolved.block;
      ah.proj = static_cast<int32_t>(hk.resolved.proj);
      ah.want_in = hk.want_in ? 1 : 0;
      ah.want_out = hk.want_out ? 1 : 0;
      ah.in_dst = hk.want_in ? hk.in_data.data() : nullptr;
      ah.out_dst = hk.want_out ? hk.out_data.data() : nullptr;
    }
  } catch (const std::bad_alloc&) {
    if (err) *err = "activation capture host buffer allocation failed";
    return false;
  }

  plan->abi.hooks = plan->abi_hooks.data();
  plan->abi.n_hooks = static_cast<int32_t>(plan->abi_hooks.size());
  plan->abi.positions = plan->positions.data();
  plan->abi.n_positions = static_cast<int32_t>(plan->positions.size());
  if (out) *out = std::move(plan);
  return true;
}

void ActivationCapturePlan::canonicalize(const flyx_model_desc& desc) {
  if (canonicalized) return;
  canonicalized = true;
  const int32_t n_pos = static_cast<int32_t>(positions.size());
  if (n_pos <= 0 || !desc.blocks) return;
  for (Hook& hk : hooks) {
    if (hk.resolved.block < 0 || hk.resolved.block >= desc.n_blocks) continue;
    const flyx_block& blk = desc.blocks[hk.resolved.block];
    if (blk.kind != FLYX_BLOCK_GDN || blk.gdn.head_order != FLYX_GDN_HEADS_TILED) continue;
    const flyx_gdn_block& g = blk.gdn;
    if (hk.want_in) {
      canonicalize_gdn_tiled_to_grouped(hk.resolved.proj, false, g.nk, g.nv, g.dk, g.dv, n_pos, hk.in_data.data());
    }
    if (hk.want_out) {
      canonicalize_gdn_tiled_to_grouped(hk.resolved.proj, true, g.nk, g.nv, g.dk, g.dv, n_pos, hk.out_data.data());
    }
  }
}

uint64_t ActivationCapturePlan::total_bytes() const {
  uint64_t bytes = 0;
  for (const Hook& hk : hooks) {
    if (hk.want_in) bytes += static_cast<uint64_t>(hk.in_data.size()) * sizeof(float);
    if (hk.want_out) bytes += static_cast<uint64_t>(hk.out_data.size()) * sizeof(float);
  }
  return bytes;
}

std::vector<CapturedTensorView> ActivationCapturePlan::views() const {
  std::vector<CapturedTensorView> out;
  out.reserve(hooks.size() * 2);
  const int32_t n_pos = static_cast<int32_t>(positions.size());
  for (const Hook& hk : hooks) {
    const std::string base = "layers." + std::to_string(hk.layer) + "." + hk.resolved.canonical;
    if (hk.want_in) {
      out.push_back({base + ".in", n_pos, hk.resolved.in_dim, hk.in_data.data(), hk.in_data.size()});
    }
    if (hk.want_out) {
      out.push_back({base + ".out", n_pos, hk.resolved.out_dim, hk.out_data.data(), hk.out_data.size()});
    }
  }
  return out;
}

ActivationCaptureResult ActivationCapturePlan::to_result(int32_t prompt_tokens, int32_t reused_tokens) const {
  ActivationCaptureResult res;
  res.prompt_tokens = prompt_tokens;
  res.reused_tokens = reused_tokens;
  res.positions = positions;
  for (const CapturedTensorView& v : views())
    res.tensors.push_back({v.name, v.rows, v.cols, std::vector<float>(v.data, v.data + v.count)});
  return res;
}

bool ActivationCapturePlan::to_safetensors(int32_t prompt_tokens, int32_t reused_tokens, const std::string& model,
                                           const std::string& lora, std::string* out, std::string* err) const {
  std::vector<modelfile::SafetensorsF32Tensor> tensors;
  for (const CapturedTensorView& v : views()) tensors.push_back({v.name, {v.rows, v.cols}, v.data, v.count});
  return modelfile::serialize_safetensors_f32(tensors,
                                              {{"prompt_tokens", std::to_string(prompt_tokens)},
                                               {"reused_tokens", std::to_string(reused_tokens)},
                                               {"positions", nlohmann::ordered_json(positions).dump()},
                                               {"model", model},
                                               {"lora", lora}},
                                              out, err);
}

}  // namespace flyx
