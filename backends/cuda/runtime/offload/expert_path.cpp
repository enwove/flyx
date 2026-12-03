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
// 4: visit-level CPU rates at 1 and 4 round rows (with GPU<->Host ticket handoff) and concurrent GPU+CPU hybrid rates.
constexpr unsigned kVersion = 4;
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

double cpu_rate_at(const PathRates& r, int round_rows) {
  const int rows = std::max(1, round_rows);
  if (r.cpu_r1 > 0 && r.cpu_r4 > 0) {
    // Visit time T(R) = t_handoff + R * B_1 / rate_stream => 1 / rate(R) is linear in 1 / R.
    const double inv1 = 1.0 / r.cpu_r1;
    const double inv4 = 1.0 / r.cpu_r4;
    const double inv_span = 1.0 - 1.0 / double(kPathProbeWideRows);
    double u = (1.0 - 1.0 / double(rows)) / inv_span;
    if (inv4 >= inv1) u = std::min(u, 1.0);  // noise guard: never extrapolate slower past R=4
    double inv = inv1 + u * (inv4 - inv1);
    // Bound by the measured streaming ceiling (if available) and keep strictly positive.
    const double floor_inv = r.cpu > 0 ? std::min(1.0 / r.cpu, std::min(inv1, inv4)) : std::min(inv1, inv4);
    inv = std::max(inv, floor_inv);
    return inv > 0 ? 1.0 / inv : 0.0;
  }
  if (rows >= kPathProbeWideRows && r.cpu_r4 > 0) return r.cpu_r4;
  if (r.cpu_r1 > 0) return r.cpu_r1;
  if (r.cpu_r4 > 0) return r.cpu_r4;
  return r.cpu;
}

void expert_path_times(const PathRates& r, int round_rows, double* mapped, double* hybrid, double* cpu,
                       double gu_share) {
  const double mapped_link = r.link_mapped > 0 ? r.link_mapped : r.link;
  *mapped = mapped_link > 0 ? 1 / mapped_link : INFINITY;
  const double cpu_rate = cpu_rate_at(r, round_rows);
  *cpu = cpu_rate > 0 ? 1 / cpu_rate : INFINITY;
  *hybrid = *mapped;
  const double gu = std::clamp(std::isfinite(gu_share) ? gu_share : (2.0 / 3.0), 0.0, 1.0);
  const double down = 1.0 - gu;
  // The hybrid splits gate|up (byte fraction `gu`) between GPU and CPU workers running concurrently over host DDR
  // (aggregate rate hybrid_link + hybrid_exact), then runs down (fraction `1 - gu`) serially on the GPU over mapped
  // pages after SiTU.
  if (mapped_link > 0 && r.hybrid_link > 0 && r.hybrid_exact > 0) {
    const double t = gu / (r.hybrid_link + r.hybrid_exact) + down / mapped_link;
    *hybrid = std::min(*mapped, t);
  } else if (mapped_link > 0 && r.exact > 0) {
    double t = gu / (mapped_link + r.exact) + down / mapped_link;
    if (r.cpu > 0) t = std::max(t, 1 / r.cpu);  // fallback when concurrent DDR was not measured
    *hybrid = std::min(*mapped, t);
  }
}

void expert_path_times(const PathRates& r, double* mapped, double* hybrid, double* cpu) {
  expert_path_times(r, 1, mapped, hybrid, cpu);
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

double expert_choice_seconds_per_byte(const PathRates& r, const ExpertChoice& c, int round_rows, double gu_share) {
  PathRates v = r;
  v.cpu = c.cpu_gpu_order ? r.cpu_gpu : r.cpu_ggml;
  v.cpu_r1 = c.cpu_gpu_order ? r.cpu_gpu_r1 : r.cpu_ggml_r1;
  v.cpu_r4 = c.cpu_gpu_order ? r.cpu_gpu_r4 : r.cpu_ggml_r4;
  v.exact = c.rounds == 2 ? r.exact_q8 : c.rounds == 1 ? r.exact_vec : 0;
  v.hybrid_link = c.rounds == 2 ? r.hybrid_link_q8 : c.rounds == 1 ? r.hybrid_link_vec : 0;
  v.hybrid_exact = c.rounds == 2 ? r.hybrid_exact_q8 : c.rounds == 1 ? r.hybrid_exact_vec : 0;
  double mapped, hybrid, cpu;
  expert_path_times(v, round_rows, &mapped, &hybrid, &cpu, gu_share);
  return c.path == ExpertPath::cpu ? cpu : c.path == ExpertPath::hybrid ? hybrid : mapped;
}

ExpertPath choose_expert_path(const PathRates& r, int round_rows, bool cpu_allowed, double gu_share) {
  const double mapped_rate = r.link_mapped > 0 ? r.link_mapped : r.link;
  if (!(mapped_rate > 0)) return ExpertPath::mapped;
  double mapped, hybrid, cpu;
  expert_path_times(r, round_rows, &mapped, &hybrid, &cpu, gu_share);
  const bool use_hybrid = hybrid * kHybridPathMargin < mapped;
  const double gpu_rate = use_hybrid ? 1.0 / hybrid : mapped_rate;
  const double cpu_rate = cpu_rate_at(r, round_rows);
  const double ratio = use_hybrid ? kCpuVsHybridRatio : kCpuPathRatio;
  if (cpu_allowed && cpu_rate >= ratio * gpu_rate) return ExpertPath::cpu;
  return use_hybrid ? ExpertPath::hybrid : ExpertPath::mapped;
}

ExpertPath choose_expert_path(const PathRates& r, bool cpu_allowed) {
  return choose_expert_path(r, 1, cpu_allowed);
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

double nvfp4_expert_gu_share(const flyx_model_desc& d, int gpu_experts) {
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return 2.0 / 3.0;
  double gu = 0, down = 0;
  auto wbytes = [&](int w) -> double {
    return (w >= 0 && w < d.n_weights && d.weights[w].t) ? double(d.weights[w].t->nbytes) : 0.0;
  };
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    if (f.n_experts <= 0 || gpu_experts >= f.n_experts) continue;
    const double cold_frac = double(f.n_experts - std::max(0, gpu_experts)) / double(f.n_experts);
    gu += cold_frac * (f.separate_gate_up ? (wbytes(f.gate) + wbytes(f.up)) : wbytes(f.gate_up));
    down += cold_frac * wbytes(f.down);
  }
  return (gu + down) > 0 ? gu / (gu + down) : (2.0 / 3.0);
}

bool nvfp4_expert_file(const flyx_model_desc& d) {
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

uint64_t expert_path_machine_id_from_string(const std::string& machine) {
  constexpr unsigned kMachineKeyVersion = 3;
  return machine.empty() ? 0 : fingerprint_bytes(kFingerprintSeed ^ kMachineKeyVersion, machine.data(), machine.size());
}

std::filesystem::path expert_path_file(const std::filesystem::path& folder, uint64_t key) {
  char name[40];
  std::snprintf(name, sizeof(name), "v%u-%016llx.txt", kVersion, static_cast<unsigned long long>(key));
  return folder / name;
}

std::string encode_path_rates(uint64_t key, const PathRates& r) {
  char body[512];
  std::snprintf(body, sizeof(body),
                "%s %u\nkey %016llx\nrates %.4f %.4f %.4f %d %d\nchoices %.4f %.4f %.4f %.4f\n"
                "visits %.4f %.4f %.4f %.4f\nhybrid %.4f %.4f %.4f %.4f %.4f\n",
                kMagic, kVersion, static_cast<unsigned long long>(key), r.link, r.cpu, r.exact, r.cpu_threads,
                r.hybrid_threads, r.cpu_ggml, r.cpu_gpu, r.exact_vec, r.exact_q8, r.cpu_ggml_r1, r.cpu_ggml_r4,
                r.cpu_gpu_r1, r.cpu_gpu_r4, r.link_mapped, r.hybrid_link_vec, r.hybrid_exact_vec, r.hybrid_link_q8,
                r.hybrid_exact_q8);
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
  if (std::sscanf(body.c_str(),
                  "flyx expert path rates %u\nkey %llx\nrates %lf %lf %lf %d %d\nchoices %lf %lf %lf %lf\n"
                  "visits %lf %lf %lf %lf\nhybrid %lf %lf %lf %lf %lf",
                  &version, &file_key, &r.link, &r.cpu, &r.exact, &r.cpu_threads, &r.hybrid_threads, &r.cpu_ggml,
                  &r.cpu_gpu, &r.exact_vec, &r.exact_q8, &r.cpu_ggml_r1, &r.cpu_ggml_r4, &r.cpu_gpu_r1, &r.cpu_gpu_r4,
                  &r.link_mapped, &r.hybrid_link_vec, &r.hybrid_exact_vec, &r.hybrid_link_q8,
                  &r.hybrid_exact_q8) != 20 ||
      version != kVersion || file_key != key || !rate_ok(r.link) || !rate_ok(r.cpu) || !rate_ok(r.exact) ||
      !rate_ok(r.cpu_ggml) || !rate_ok(r.cpu_gpu) || !rate_ok(r.exact_vec) || !rate_ok(r.exact_q8) ||
      !rate_ok(r.cpu_ggml_r1) || !rate_ok(r.cpu_ggml_r4) || !rate_ok(r.cpu_gpu_r1) || !rate_ok(r.cpu_gpu_r4) ||
      !rate_ok(r.link_mapped) || !rate_ok(r.hybrid_link_vec) || !rate_ok(r.hybrid_exact_vec) ||
      !rate_ok(r.hybrid_link_q8) || !rate_ok(r.hybrid_exact_q8) || r.cpu_threads <= 0 || r.hybrid_threads <= 0)
    return false;
  *out = r;
  return true;
}

}  // namespace flyx::cuda
