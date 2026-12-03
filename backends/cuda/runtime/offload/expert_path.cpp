// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The expert path's choice and its cache file (expert_path.h); nothing here touches the device.
#include "backends/cuda/runtime/offload/expert_path.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "backends/cuda/runtime/offload/expert_profile.h"

namespace flyx::cuda {
namespace {
// 1: the rates' method (64 MiB of pinned copies; 256 MiB of NVFP4 rows on the CPU path's and the hybrid's threads).
// 2: the CPU path's NVFP4 dot in ggml's arithmetic.  3: every choice's CPU-side rates (ggml and GPU order; vec and q8).
constexpr unsigned kVersion = 3;
constexpr const char* kMagic = "flyx expert path rates";
}  // namespace

const char* expert_path_name(ExpertPath path) {
  switch (path) {
    case ExpertPath::mapped: return "mapped";
    case ExpertPath::hybrid: return "hybrid";
    case ExpertPath::cpu: return "cpu";
    default: return "auto";
  }
}

void expert_path_times(const PathRates& r, double* mapped, double* hybrid, double* cpu) {
  *mapped = r.link > 0 ? 1 / r.link : INFINITY;
  *cpu = r.cpu > 0 ? 1 / r.cpu : INFINITY;
  *hybrid = *mapped;
  if (r.link > 0 && r.exact > 0) {
    const double a = 1 / r.link, b = 1 / r.exact;
    // Link time a (1 - 2 s / 3) against CPU time b (2 s / 3): equal at s = 3 a / (2 (a + b)), at most all of gate|up.
    const double s = std::min(1.0, 3 * a / (2 * (a + b)));
    *hybrid = std::max(a * (1 - 2 * s / 3), b * 2 * s / 3);
    if (r.cpu > 0) *hybrid = std::max(*hybrid, 1 / r.cpu);  // the GPU's and the CPU's reads share the host's memory
  }
}

std::string expert_choice_options(const ExpertChoice& c) {
  static const char* rounds[] = {"mma", "vec", "q8"};
  std::string s = std::string("expert_path=") + expert_path_name(c.path);
  s += std::string(",moe_nvfp4_rounds=") + rounds[std::clamp(c.rounds, 0, 2)];
  s += c.cpu_gpu_order ? ",expert_cpu_order=gpu" : ",expert_cpu_order=ggml";
  s += c.exact_situ ? ",moe_situ=exact" : ",moe_situ=fast";
  return s;
}

bool expert_choice_placement_invariant(const ExpertChoice& c) {
  return c.path != ExpertPath::cpu || (c.cpu_gpu_order && c.rounds == 2 && c.exact_situ);
}

std::string expert_choice_caveat(const ExpertChoice& c) {
  std::string s;
  auto add = [&](const char* text) { s += (s.empty() ? "" : "; ") + std::string(text); };
  if (c.path == ExpertPath::hybrid && c.rounds == 0)
    add("the hybrid hands no NVFP4 gate|up to the CPU under the tensor-core rounds (mma)");
  if (c.cpu_gpu_order && c.path != ExpertPath::cpu) add("expert_cpu_order acts on the CPU path only");
  if (c.exact_situ && c.rounds != 2) add("moe_situ=exact acts on 8-bit rounds only (GGML blocks, NVFP4 under q8)");
  if (c.path == ExpertPath::cpu && c.cpu_gpu_order && !(c.rounds == 2 && c.exact_situ))
    add("the GPU order equals the mapped path only under moe_nvfp4_rounds=q8 and moe_situ=exact");
  return s;
}

double expert_choice_seconds_per_byte(const PathRates& r, const ExpertChoice& c) {
  PathRates v = r;
  v.cpu = c.cpu_gpu_order ? r.cpu_gpu : r.cpu_ggml;
  v.exact = c.rounds == 2 ? r.exact_q8 : c.rounds == 1 ? r.exact_vec : 0;
  double mapped, hybrid, cpu;
  expert_path_times(v, &mapped, &hybrid, &cpu);
  return c.path == ExpertPath::cpu ? cpu : c.path == ExpertPath::hybrid ? hybrid : mapped;
}

ExpertPath choose_expert_path(const PathRates& r, bool cpu_allowed) {
  if (!(r.link > 0)) return ExpertPath::mapped;
  double mapped, hybrid, cpu;
  expert_path_times(r, &mapped, &hybrid, &cpu);
  if (cpu_allowed && r.cpu >= kCpuPathRatio * r.link) return ExpertPath::cpu;
  if (hybrid * kHybridPathMargin < mapped) return ExpertPath::hybrid;
  return ExpertPath::mapped;
}

bool cpu_path_fits_host(uint64_t cpu_host_bytes, uint64_t host_room) {
  return !host_room || double(cpu_host_bytes) <= kCpuPathHostShare * double(host_room);
}

bool cpu_path_fits_commit(uint64_t cpu_host_bytes, uint64_t device_bytes, uint64_t commit_headroom) {
  return !commit_headroom ||
         double(cpu_host_bytes) + double(device_bytes) <= kCpuPathHostShare * double(commit_headroom);
}

bool nvfp4_expert_offload(const flyx_model_desc& d, int gpu_experts) {
  size_t nvfp4 = 0, all = 0;
  bool cold = false;
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    cold |= gpu_experts < f.n_experts;
    for (int w : {f.separate_gate_up ? f.gate : f.gate_up, f.separate_gate_up ? f.up : -1, f.down}) {
      if (w < 0 || w >= d.n_weights || !d.weights[w].t) continue;
      const size_t bytes = d.weights[w].t->nbytes;
      all += bytes;
      if (d.weights[w].t->dtype == FLYX_DT_GGML_NVFP4) nvfp4 += bytes;
    }
  }
  return cold && all && 2 * nvfp4 >= all;
}

bool nvfp4_expert_file(const flyx_model_desc& d, std::optional<bool> packed_blocks) {
  bool nvfp4 = false;
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    for (int w : {f.separate_gate_up ? f.gate : f.gate_up, f.separate_gate_up ? f.up : -1, f.down}) {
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

Nvfp4Decode nvfp4_decode_for(bool nvfp4_file, int rounds_given, int situ_exact_given, int gpu_order_given) {
  constexpr int kMma = 0, kQ8 = 2;  // kNvfp4RoundsMma, kNvfp4RoundsQ8 (kernels.cuh, not CUDA-free)
  Nvfp4Decode c;
  c.rounds = rounds_given >= 0 ? rounds_given : nvfp4_file ? kQ8 : kMma;
  c.exact_situ = situ_exact_given >= 0 ? situ_exact_given != 0 : nvfp4_file && c.rounds == kQ8;
  c.cpu_gpu_order = gpu_order_given >= 0 ? gpu_order_given != 0 : nvfp4_file && c.rounds == kQ8 && c.exact_situ;
  return c;
}

std::filesystem::path expert_path_folder(const std::string& option) {
  if (option == "0") return {};
  if (option != "auto") return std::filesystem::path(std::u8string(option.begin(), option.end()));
  const auto profiles = expert_profile_folder("auto");
  return profiles.empty() ? std::filesystem::path() : profiles.parent_path() / "expert_paths";
}

uint64_t expert_path_key(const std::string& machine) {
  return fingerprint_bytes(kFingerprintSeed ^ kVersion, machine.data(), machine.size());
}

std::filesystem::path expert_path_file(const std::filesystem::path& folder, uint64_t key) {
  char name[40];
  std::snprintf(name, sizeof(name), "v%u-%016llx.txt", kVersion, static_cast<unsigned long long>(key));
  return folder / name;
}

std::string encode_path_rates(uint64_t key, const PathRates& r) {
  char body[320];
  std::snprintf(body, sizeof(body), "%s %u\nkey %016llx\nrates %.4f %.4f %.4f %d %d\nchoices %.4f %.4f %.4f %.4f\n",
                kMagic, kVersion, static_cast<unsigned long long>(key), r.link, r.cpu, r.exact, r.cpu_threads,
                r.hybrid_threads, r.cpu_ggml, r.cpu_gpu, r.exact_vec, r.exact_q8);
  const std::string text = body;
  char sum[40];
  std::snprintf(sum, sizeof(sum), "sum %016llx\n",
                static_cast<unsigned long long>(fingerprint_bytes(kFingerprintSeed, text.data(), text.size())));
  return text + sum;
}

bool decode_path_rates(const std::string& text, uint64_t key, PathRates* out) {
  const size_t at = text.rfind("sum ");
  if (at == std::string::npos) return false;
  const std::string body = text.substr(0, at);
  unsigned long long sum = 0;
  if (std::sscanf(text.c_str() + at, "sum %llx", &sum) != 1 ||
      sum != fingerprint_bytes(kFingerprintSeed, body.data(), body.size()))
    return false;
  unsigned version = 0;
  unsigned long long file_key = 0;
  PathRates r;
  auto rate_ok = [](double v) { return std::isfinite(v) && v >= 0; };
  if (std::sscanf(body.c_str(), "flyx expert path rates %u\nkey %llx\nrates %lf %lf %lf %d %d\nchoices %lf %lf %lf %lf",
                  &version, &file_key, &r.link, &r.cpu, &r.exact, &r.cpu_threads, &r.hybrid_threads, &r.cpu_ggml,
                  &r.cpu_gpu, &r.exact_vec, &r.exact_q8) != 11 ||
      version != kVersion || file_key != key || !rate_ok(r.link) || !rate_ok(r.cpu) || !rate_ok(r.exact) ||
      !rate_ok(r.cpu_ggml) || !rate_ok(r.cpu_gpu) || !rate_ok(r.exact_vec) || !rate_ok(r.exact_q8) ||
      r.cpu_threads <= 0 || r.hybrid_threads <= 0)
    return false;
  *out = r;
  return true;
}

}  // namespace flyx::cuda
