// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The expert path's decode-option helpers and the machine's kept rates (expert_path.h); nothing here touches the
// device.
#include "backends/cuda/runtime/offload/expert_path.h"

#include <cstdio>
#include <map>
#include <mutex>
#include <vector>

#include "backends/cuda/runtime/offload/expert_profile.h"
#include "core/interfaces/target_blocks.h"

namespace flyx::cuda {
namespace {
// Bumped where a measurement's method changes: what was read before is another rate's.
constexpr unsigned kRatesVersion = 8;
}  // namespace

std::vector<char> draft_moe_blocks(const flyx_model_desc& d) {
  std::vector<char> draft(size_t(d.n_blocks), 0);
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP && b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
        d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE)
      draft[size_t(b.mtp.mlp)] = 1;
  }
  return draft;
}

namespace {
// The target's MoE blocks of latent experts.
std::vector<int> latent_moe_blocks(const flyx_model_desc& d) {
  std::vector<int> latent;
  if (d.n_blocks <= 0 || !d.blocks) return latent;
  const std::vector<char> draft_moe = draft_moe_blocks(d);
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_MOE && !draft_moe[size_t(i)] && d.blocks[i].moe.latent > 0) latent.push_back(i);
  return latent;
}
}  // namespace

const char* expert_path_name(ExpertPath path) {
  switch (path) {
    case ExpertPath::mapped: return "mapped";
    case ExpertPath::hybrid: return "hybrid";
    default: return "auto";
  }
}

bool latent_experts(const flyx_model_desc& d) { return !latent_moe_blocks(d).empty(); }

std::string cpu_path_refusal(const flyx_model_desc& d) {
  const auto mxfp4_q8 = [&](int w) {
    return w >= 0 && w < d.n_weights && d.weights[w].t && d.weights[w].t->dtype == FLYX_DT_GGML_MXFP4 &&
           d.weights[w].activations == FLYX_ACT_Q8;
  };
  for (const int i : latent_moe_blocks(d)) {
    const flyx_moe_block& e = d.blocks[i].moe;
    if (e.act == FLYX_MOE_RELU2 && mxfp4_q8(e.gate_up) && mxfp4_q8(e.down)) continue;
    return "moe block " + std::to_string(i) + ": its experts have no CPU path (latent experts)";
  }
  return "";
}
bool nvfp4_expert_file(const flyx_model_desc& d, std::optional<bool> packed_blocks) {
  bool nvfp4 = false;
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  // Draft-only MTP MoE blocks (e.g. Q8_0 or requantized Q4_K) must not alter target NVFP4 decode arithmetic:
  // plain decoding has no MTP block, so Gate 4 requires target rounds to resolve from target MoE blocks alone.
  const std::vector<char> draft_moe = draft_moe_blocks(d);
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE || draft_moe[size_t(i)]) continue;
    const auto& f = d.blocks[i].moe;
    // The q8exact bundle (the q8 rounds and the exact SiTU) is SwiGLU's and SiTU's with no expert
    // bias: the CPU path computes no other activation nor biases, and the exact SiTU has no form of another.  Gateless
    // experts (relu^2) take its q8 rounds too, every expert on the GPU (hybrid_kernel): their GEMMs run apart.
    if ((f.act != FLYX_MOE_SWIGLU && f.act != FLYX_MOE_SITU && f.act != FLYX_MOE_RELU2) || f.gate_b >= 0 ||
        f.up_b >= 0 || f.down_b >= 0)
      return false;
    for (int w : {f.gate_up < 0 ? f.gate : f.gate_up, f.gate_up < 0 ? f.up : -1, f.down}) {
      if (w < 0) continue;
      if (w >= d.n_weights || !d.weights[w].t) return false;
      const auto& t = *d.weights[w].t;
      if (t.dtype != FLYX_DT_GGML_NVFP4 && t.dtype != FLYX_DT_GGML_Q8_0) return false;
      if (packed_blocks && t.dtype == FLYX_DT_GGML_Q8_0 &&
          (!*packed_blocks || d.weights[w].activations != FLYX_ACT_Q8))
        return false;
      nvfp4 |= t.dtype == FLYX_DT_GGML_NVFP4;
    }
  }
  return nvfp4;
}

bool dense_q4k_file(const flyx_model_desc& d, std::optional<bool> packed_blocks) {
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  if (packed_blocks && !*packed_blocks) return false;
  const std::vector<char> beside = interfaces::blocks_beside_target_layers(d);
  bool any_q4k_mlp = false;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (beside[size_t(i)]) continue;
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MOE) return false;
    if (b.kind != FLYX_BLOCK_MLP) continue;
    const auto& f = b.mlp;
    const bool has_lora = f.lora[0].rank > 0 || f.lora[1].rank > 0 || f.lora[2].rank > 0;
    if (f.body_only || f.has_per_layer || has_lora || f.act != FLYX_MOE_SWIGLU || f.norm.w < 0) continue;
    if (f.hidden <= 0 || f.inter <= 0 || (f.hidden % 256) != 0 || (f.inter % 256) != 0) continue;
    auto is_q4k_q8 = [&](int w) {
      if (w < 0 || w >= d.n_weights || !d.weights[w].t) return false;
      return d.weights[w].t->dtype == FLYX_DT_GGML_Q4_K && d.weights[w].activations == FLYX_ACT_Q8;
    };
    if (is_q4k_q8(f.gate) && is_q4k_q8(f.up) && is_q4k_q8(f.down)) any_q4k_mlp = true;
  }
  return any_q4k_mlp;
}

Nvfp4Decode nvfp4_decode_for(bool nvfp4_file, int rounds_given, int situ_exact_given) {
  constexpr int kMma = 0, kQ8 = 1;  // kNvfp4RoundsMma, kNvfp4RoundsQ8 (launchers/options.cuh, not CUDA-free)
  Nvfp4Decode c;
  c.rounds = rounds_given >= 0 ? rounds_given : nvfp4_file ? kQ8 : kMma;
  c.exact_situ = situ_exact_given >= 0 ? situ_exact_given != 0 : nvfp4_file && c.rounds == kQ8;
  return c;
}

std::filesystem::path expert_path_folder(const std::string& option) {
  if (option == "0") return {};
  if (option != "auto") return std::filesystem::path(std::u8string(option.begin(), option.end()));
  const auto profiles = expert_profile_folder("auto");
  return profiles.empty() ? std::filesystem::path() : profiles.parent_path() / "expert_paths";
}

uint64_t expert_path_key(const std::string& machine) {
  return fingerprint_bytes(kFingerprintSeed ^ kRatesVersion, machine.data(), machine.size());
}

std::vector<interfaces::RateReading> machine_rate_readings(const std::string& folder, const char* what,
                                                           const std::string& id, size_t n,
                                                           const std::function<std::vector<double>()>& measure,
                                                           const char** source) {
  static std::mutex mu;
  static std::map<std::string, std::vector<interfaces::RateReading>> kept;
  const uint64_t key = expert_path_key(id);
  std::lock_guard lock(mu);
  auto& readings = kept[std::string(what) + "|" + id];
  if (source) *source = "kept";
  if (!readings.empty()) return readings;
  if (source) *source = "cached";
  std::filesystem::path file = expert_path_folder(folder);
  if (!file.empty()) {
    char name[64];
    std::snprintf(name, sizeof(name), "%s-v%u-%016llx.txt", what, kRatesVersion, static_cast<unsigned long long>(key));
    file /= name;
  }
  readings = interfaces::kept_rate_readings(file, key, n, [&] {
    if (source) *source = "measured";
    return measure();
  });
  return readings;
}

uint64_t expert_path_machine_id_from_string(const std::string& machine) {
  constexpr unsigned kMachineKeyVersion = 3;
  return machine.empty() ? 0 : fingerprint_bytes(kFingerprintSeed ^ kMachineKeyVersion, machine.data(), machine.size());
}

}  // namespace flyx::cuda
