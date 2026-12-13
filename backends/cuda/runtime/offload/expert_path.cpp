// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The expert path's choice and its cache file (expert_path.h); nothing here touches the device.
#include "backends/cuda/runtime/offload/expert_path.h"

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <string_view>
#include <vector>

#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/expert_store.h"

namespace flyx::cuda {
namespace {
// 1: the rates' method (64 MiB of pinned copies; 256 MiB of NVFP4 rows on the CPU path's and the hybrid's threads).
// 2: the CPU path's NVFP4 dot in ggml's arithmetic.  3: every choice's CPU-side rates (ggml and GPU order; vec and q8).
// 4: visit-level CPU rates at 1 and 4 round rows (with GPU<->Host ticket handoff) and concurrent GPU+CPU hybrid rates.
// 5: fast cold_dot/cold_q8 split-plane kernels (removed GPU-order CPU rates stay 0) with both q8 and vec hybrid rates.
// 6: multi-row L2-resident CPU cold-expert compute ceilings (exact_vec_gflops, exact_q8_gflops) for roofline pricing.
constexpr unsigned kVersion = 6;
constexpr const char* kMagic = "flyx expert path rates";
// Upper bound for plausible GB/s rates (1 PB/s): orders of magnitude above hardware, well below binary64 overflow.
constexpr double kMaxPlausibleRateGBs = 1e6;
constexpr int kMaxRateThreads = 4096;

bool rate_valid(double v) { return std::isfinite(v) && v >= 0.0 && v <= kMaxPlausibleRateGBs; }
bool rate_positive(double v) { return std::isfinite(v) && v > 0.0 && v <= kMaxPlausibleRateGBs; }
bool threads_valid(int n) { return n >= 1 && n <= kMaxRateThreads; }

bool parse_hex_u64(std::string_view s, uint64_t* out) {
  if (s.empty() || s.size() > 16) return false;
  uint64_t v = 0;
  for (const char c : s) {
    unsigned d = 0;
    if (c >= '0' && c <= '9') d = unsigned(c - '0');
    else if (c >= 'a' && c <= 'f') d = unsigned(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') d = unsigned(c - 'A' + 10);
    else return false;
    v = (v << 4) | d;
  }
  *out = v;
  return true;
}

bool parse_strict_double(std::string_view s, double* out) {
  if (s.empty() || s.front() == ' ' || s.front() == '\t') return false;
  std::string tmp(s);
  char* end = nullptr;
  errno = 0;
  const double v = std::strtod(tmp.c_str(), &end);
  if (errno == ERANGE || !end || end != tmp.c_str() + tmp.size() || !rate_valid(v)) return false;
  *out = v;
  return true;
}

bool parse_strict_int(std::string_view s, int* out) {
  if (s.empty() || s.front() == ' ' || s.front() == '\t') return false;
  std::string tmp(s);
  char* end = nullptr;
  errno = 0;
  const long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (errno == ERANGE || !end || end != tmp.c_str() + tmp.size() || v < INT_MIN || v > INT_MAX) return false;
  *out = int(v);
  return true;
}

bool split_line_tokens(std::string_view line, std::string_view* tokens, size_t want) {
  size_t pos = 0, got = 0;
  while (pos < line.size()) {
    if (line[pos] == ' ') {
      if (got == 0) return false;  // no leading spaces
      ++pos;
      if (pos >= line.size() || line[pos] == ' ') return false;  // single-space delimiter, no trailing space
    }
    const size_t start = pos;
    while (pos < line.size() && line[pos] != ' ') {
      if (static_cast<unsigned char>(line[pos]) <= 0x20 || static_cast<unsigned char>(line[pos]) >= 0x7f) return false;
      ++pos;
    }
    if (got >= want) return false;
    tokens[got++] = line.substr(start, pos - start);
  }
  return got == want;
}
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
  if (rate_positive(r.cpu_r1) && rate_positive(r.cpu_r4)) {
    // Visit time T(R) = t_handoff + R * B_1 / rate_stream => 1 / rate(R) is linear in 1 / R.
    const double inv1 = 1.0 / r.cpu_r1;
    const double inv4 = 1.0 / r.cpu_r4;
    const double inv_span = 1.0 - 1.0 / double(kPathProbeWideRows);
    double u = (1.0 - 1.0 / double(rows)) / inv_span;
    if (inv4 >= inv1) u = std::min(u, 1.0);  // noise guard: never extrapolate slower past R=4
    double inv = inv1 + u * (inv4 - inv1);
    // Bound by the measured streaming ceiling (if available) and keep strictly positive.
    const double floor_inv =
        rate_positive(r.cpu) ? std::min(1.0 / r.cpu, std::min(inv1, inv4)) : std::min(inv1, inv4);
    inv = std::max(inv, floor_inv);
    if (!(inv > 0.0) || !std::isfinite(inv)) return 0.0;
    const double res = 1.0 / inv;
    return std::isfinite(res) ? res : 0.0;
  }
  if (rows >= kPathProbeWideRows && rate_positive(r.cpu_r4)) return r.cpu_r4;
  if (rate_positive(r.cpu_r1)) return r.cpu_r1;
  if (rate_positive(r.cpu_r4)) return r.cpu_r4;
  return rate_positive(r.cpu) ? r.cpu : 0.0;
}

void expert_path_times(const PathRates& r, int round_rows, double* mapped, double* hybrid, double* cpu,
                       double gu_share) {
  const double mapped_link = rate_positive(r.link_mapped) ? r.link_mapped : (rate_positive(r.link) ? r.link : 0.0);
  *mapped = mapped_link > 0 ? 1 / mapped_link : INFINITY;
  const double cpu_rate = cpu_rate_at(r, round_rows);
  *cpu = cpu_rate > 0 ? 1 / cpu_rate : INFINITY;
  *hybrid = *mapped;
  const double gu = std::clamp(std::isfinite(gu_share) ? gu_share : (2.0 / 3.0), 0.0, 1.0);
  const double down = 1.0 - gu;
  // The hybrid splits gate|up (byte fraction `gu`) between GPU and CPU workers running concurrently over host DDR
  // (aggregate rate hybrid_link + hybrid_exact), then runs down (fraction `1 - gu`) serially on the GPU over mapped
  // pages after SiTU.
  if (mapped_link > 0 && rate_positive(r.hybrid_link) && rate_positive(r.hybrid_exact)) {
    const double agg = r.hybrid_link + r.hybrid_exact;
    const double t = (std::isfinite(agg) && agg > 0) ? (gu / agg + down / mapped_link) : INFINITY;
    if (std::isfinite(t)) *hybrid = std::min(*mapped, t);
  } else if (mapped_link > 0 && rate_positive(r.exact)) {
    const double agg = mapped_link + r.exact;
    double t = (std::isfinite(agg) && agg > 0) ? (gu / agg + down / mapped_link) : INFINITY;
    if (rate_positive(r.cpu)) t = std::max(t, 1 / r.cpu);  // fallback when concurrent DDR was not measured
    if (std::isfinite(t)) *hybrid = std::min(*mapped, t);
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

bool expert_choice_placement_invariant(const ExpertChoice& c) { return c.path == ExpertPath::mapped; }

std::string expert_choice_caveat(const ExpertChoice& c) {
  std::string s;
  auto add = [&](const char* text) { s += (s.empty() ? "" : "; ") + std::string(text); };
  if (c.path == ExpertPath::hybrid && c.rounds == 0)
    add("the hybrid hands no NVFP4 gate|up to the CPU under the mma rounds (its workers take q8 and vec visits only)");
  if (c.cpu_gpu_order) add("expert_cpu_order=gpu is a deprecated no-op (the GPU-order kernels were removed)");
  if (c.exact_situ && c.rounds != 2) add("moe_situ=exact acts on 8-bit rounds only (GGML blocks, NVFP4 under q8)");
  if (c.path == ExpertPath::cpu)
    add("the CPU path uses its own arithmetic: the output depends on the placement (Gate 4: KL close, not bits)");
  if (c.path == ExpertPath::hybrid)
    add("the hybrid's answer depends on worker timing (Gate 4: KL close, not bits)");
  return s;
}

double expert_choice_seconds_per_gb(const PathRates& r, const ExpertChoice& c, int round_rows, double gu_share) {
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
  const double mapped_rate = rate_positive(r.link_mapped) ? r.link_mapped : (rate_positive(r.link) ? r.link : 0.0);
  if (!(mapped_rate > 0)) return ExpertPath::mapped;
  double mapped, hybrid, cpu;
  expert_path_times(r, round_rows, &mapped, &hybrid, &cpu, gu_share);
  const bool use_hybrid = std::isfinite(hybrid) && hybrid > 0.0 && hybrid * kHybridPathMargin < mapped;
  const double gpu_rate = use_hybrid ? 1.0 / hybrid : mapped_rate;
  const double cpu_rate = cpu_rate_at(r, round_rows);
  const double ratio = use_hybrid ? kCpuVsHybridRatio : kCpuPathRatio;
  if (cpu_allowed && std::isfinite(gpu_rate) && cpu_rate >= ratio * gpu_rate) return ExpertPath::cpu;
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

// What of an MoE layer no cold-expert path takes (expert_path.h; load_layout.h declares it too and says why; here for
// this file's device-free users): by what the block is, never by its model.
std::string cold_refusal(const flyx_moe_block& f) {
  std::string why;
  auto add = [&](const char* what) { why += (why.empty() ? "" : ", ") + std::string(what); };
  if (f.act == FLYX_MOE_GELU_TANH) add("GELU experts");
  if (f.has_expert_scale) add("a per-expert route scale");
  if (f.has_router_norm) add("a router norm of its own");
  if (f.has_mlp) add("an MLP beside the experts");
  if (f.has_post_norm) add("a norm after the experts");
  if (f.has_out_norm) add("a norm after their sum");
  return why;
}

// A layer the CPU path computes (load_layout.h cpu_computes_experts): one a cold path takes (cold_refusal), a stored
// gate|up, or gate and up run apart, of SiTU or SwiGLU with no expert bias, its experts taking their format's inputs or
// 8-bit ones.  The others (gpt-oss's) keep every expert on the GPU off mapped pages (LoadLayout::kept_whole).
static bool cpu_path_layer(const flyx_model_desc& d, const flyx_moe_block& f) {
  auto inputs = [&](int w) {
    const int a = w >= 0 && w < d.n_weights ? d.weights[w].activations : FLYX_ACT_FORMAT;
    return a == FLYX_ACT_FORMAT || a == FLYX_ACT_Q8;
  };
  return cold_refusal(f).empty() && (f.gate_up >= 0 || f.separate_gate_up) &&
         (f.act == FLYX_MOE_SITU || f.act == FLYX_MOE_SWIGLU) && f.gate_b < 0 && f.up_b < 0 && f.down_b < 0 &&
         inputs(f.gate_up < 0 ? f.gate : f.gate_up) && (f.gate_up >= 0 || inputs(f.up)) && inputs(f.down);
}

bool nvfp4_expert_offload(const flyx_model_desc& d, int gpu_experts) {
  size_t nvfp4 = 0, all = 0;
  bool cold = false;
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    if (!cpu_path_layer(d, f)) continue;
    cold |= gpu_experts < f.n_experts;
    for (int w : {f.gate_up < 0 ? f.gate : f.gate_up, f.gate_up < 0 ? f.up : -1, f.down}) {
      if (w < 0 || w >= d.n_weights || !d.weights[w].t) continue;
      const size_t bytes = d.weights[w].t->nbytes;
      all += bytes;
      if (d.weights[w].t->dtype == FLYX_DT_GGML_NVFP4) nvfp4 += bytes;
    }
  }
  return cold && all && 2 * nvfp4 >= all;
}

double nvfp4_expert_gu_share(const flyx_model_desc& d, int gpu_experts, bool packed_blocks, int rounds) {
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return 2.0 / 3.0;
  auto wbytes = [&](int w) -> size_t {
    return (w >= 0 && w < d.n_weights && d.weights[w].t) ? d.weights[w].t->nbytes : 0u;
  };
  auto first_weight = [](const flyx_moe_block& f) { return f.separate_gate_up ? f.gate : f.gate_up; };
  auto layer_bytes = [&](const flyx_moe_block& f) -> size_t {
    return (f.separate_gate_up ? (wbytes(f.gate) + wbytes(f.up)) : wbytes(f.gate_up)) + wbytes(f.down);
  };
  // Mirror load_layout.cpp:440-479: group distinct MoE layers by (n_experts, top_k), sort descending by total
  // projection bytes (larger layers evicted first), and compute mapped_cold_split per group.  A layer no cold path
  // takes (cold_refusal) has no cold expert there, so none here.
  std::set<int> seen;
  std::map<std::pair<int, int>, std::vector<const flyx_moe_block*>> groups;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    const int g = first_weight(f);
    if (f.n_experts <= 0 || gpu_experts >= f.n_experts || g < 0 || !cold_refusal(f).empty() || !seen.insert(g).second)
      continue;
    groups[{f.n_experts, std::max(1, f.top_k)}].push_back(&f);
  }
  std::map<int, int> cold_by_layer;
  for (auto& [shape, group] : groups) {
    const auto [experts, routed] = shape;
    std::stable_sort(group.begin(), group.end(),
                     [&](const flyx_moe_block* a, const flyx_moe_block* b) { return layer_bytes(*a) > layer_bytes(*b); });
    const int cold = std::clamp(experts - gpu_experts, 0, experts);
    std::vector<int> split(group.size(), cold);
    if (cold > 0 && !group.empty() && !expects_cold_route(experts, cold, routed)) {
      const size_t total = group.size() * size_t(cold);
      const size_t spread = std::clamp(total / size_t(rows_per_expert_route(experts, routed)),
                                       (total + size_t(experts) - 1) / size_t(experts), group.size());
      for (size_t i = 0; i < group.size(); ++i)
        split[i] = i < spread ? int(total / spread + (i < total % spread ? 1 : 0)) : 0;
    }
    for (size_t i = 0; i < group.size(); ++i) cold_by_layer[first_weight(*group[i])] = split[i];
  }

  // Mirror mapped_experts.cpp start_hybrid eligibility: all 9 hybrid block types in whole blocks.
  auto mat_dtype = [&](int w) -> int {
    if (w < 0 || w >= d.n_weights || !d.weights[w].t) return 0;
    const flyx_weight& wt = d.weights[w];
    const flyx_tensor_view& t = *wt.t;
    if (t.dtype == FLYX_DT_GGML_NVFP4 || (t.dtype == FLYX_DT_NVFP4 && wt.scale)) {
      if (rounds == 2) return FLYX_DT_GGML_NVFP4;
      if (rounds == 1) return FLYX_DT_NVFP4;
      return 0;
    }
    if (packed_blocks && wt.activations == FLYX_ACT_Q8 && cold_split_dot_type(t.dtype)) return t.dtype;
    return 0;
  };
  auto hybrid_gu_eligible = [&](const flyx_moe_block& f) -> bool {
    const int gw = first_weight(f);
    if (gw < 0 || gw >= d.n_weights || !d.weights[gw].t) return false;
    const flyx_tensor_view& gt = *d.weights[gw].t;
    const int hidden = f.hidden > 0 ? f.hidden : (gt.ndim == 3 ? int(gt.shape[2]) : 0);
    const int g_dt = mat_dtype(gw);
    const int g_align = cold_split_block_align(g_dt);
    if (!cold_split_dot_type(g_dt) || g_align <= 0 || hidden <= 0 || (hidden % g_align) != 0 ||
        hidden > kColdSplitMaxK)
      return false;
    if (f.separate_gate_up) {
      if (f.up < 0 || f.up >= d.n_weights || !d.weights[f.up].t) return false;
      const flyx_tensor_view& ut = *d.weights[f.up].t;
      const int u_dt = mat_dtype(f.up);
      const int u_align = cold_split_block_align(u_dt);
      if (!cold_split_dot_type(u_dt) || u_align <= 0 || (hidden % u_align) != 0 ||
          cold_split_f32_input(u_dt) != cold_split_f32_input(g_dt))
        return false;
      if (gt.ndim == 3 && ut.ndim == 3 && (ut.shape[1] != gt.shape[1] || ut.shape[2] != gt.shape[2])) return false;
    }
    return true;
  };

  double eligible_gu = 0.0, serial = 0.0;
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE) continue;
    const auto& f = d.blocks[i].moe;
    if (f.n_experts <= 0) continue;
    const auto it = cold_by_layer.find(first_weight(f));
    const int cold_experts = it != cold_by_layer.end() ? it->second : 0;
    if (cold_experts <= 0) continue;
    const double cold_frac = double(cold_experts) / double(f.n_experts);
    const double gu_b = cold_frac * double(f.separate_gate_up ? (wbytes(f.gate) + wbytes(f.up)) : wbytes(f.gate_up));
    const double dn_b = cold_frac * double(wbytes(f.down));
    if (hybrid_gu_eligible(f)) {
      eligible_gu += gu_b;
      serial += dn_b;
    } else {
      serial += gu_b + dn_b;
    }
  }
  return (eligible_gu + serial) > 0.0 ? eligible_gu / (eligible_gu + serial) : (2.0 / 3.0);
}

bool nvfp4_expert_file(const flyx_model_desc& d, std::optional<bool> packed_blocks) {
  bool nvfp4 = false;
  if (d.n_blocks < 0 || (d.n_blocks && !d.blocks) || d.n_weights < 0 || (d.n_weights && !d.weights)) return false;
  // Draft-only MTP MoE blocks (e.g. Q8_0 or requantized Q4_K) must not alter target NVFP4 decode arithmetic:
  // plain decoding has no MTP block, so Gate 4 requires target rounds to resolve from target MoE blocks alone.
  std::vector<char> draft_moe(size_t(d.n_blocks), 0);
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP && b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
        d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE) {
      draft_moe[size_t(b.mtp.mlp)] = 1;
    }
  }
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind != FLYX_BLOCK_MOE || draft_moe[size_t(i)]) continue;
    const auto& f = d.blocks[i].moe;
    // The q8exact bundle (the q8 rounds and the exact SiTU) is SwiGLU's and SiTU's with no expert
    // bias: the CPU path computes no other activation nor biases, and the exact SiTU has no form of another.
    if ((f.act != FLYX_MOE_SWIGLU && f.act != FLYX_MOE_SITU) || f.gate_b >= 0 || f.up_b >= 0 || f.down_b >= 0)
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

Nvfp4Decode nvfp4_decode_for(bool nvfp4_file, int rounds_given, int situ_exact_given, int gpu_order_given) {
  constexpr int kMma = 0, kQ8 = 2;  // kNvfp4RoundsMma, kNvfp4RoundsQ8 (kernels.cuh, not CUDA-free)
  Nvfp4Decode c;
  c.rounds = rounds_given >= 0 ? rounds_given : nvfp4_file ? kQ8 : kMma;
  c.exact_situ = situ_exact_given >= 0 ? situ_exact_given != 0 : nvfp4_file && c.rounds == kQ8;
  // expert_cpu_order=gpu was removed with the GPU-order kernels in Gate 4 (deprecated no-op): the CPU path always
  // uses its own arithmetic. Kept parsed (and the flag stored) so existing option callers keep loading.
  (void)gpu_order_given;
  c.cpu_gpu_order = false;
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
  if (!rate_valid(r.link) || !rate_valid(r.cpu) || !rate_valid(r.exact) || !rate_valid(r.cpu_ggml) ||
      !rate_valid(r.cpu_gpu) || !rate_valid(r.exact_vec) || !rate_valid(r.exact_q8) || !rate_valid(r.cpu_ggml_r1) ||
      !rate_valid(r.cpu_ggml_r4) || !rate_valid(r.cpu_gpu_r1) || !rate_valid(r.cpu_gpu_r4) ||
      !rate_valid(r.link_mapped) || !rate_valid(r.hybrid_link_vec) || !rate_valid(r.hybrid_exact_vec) ||
      !rate_valid(r.hybrid_link_q8) || !rate_valid(r.hybrid_exact_q8) || !rate_valid(r.exact_vec_gflops) ||
      !rate_valid(r.exact_q8_gflops) || !threads_valid(r.cpu_threads) || !threads_valid(r.hybrid_threads))
    return {};
  char body[640];
  const int nb = std::snprintf(
      body, sizeof(body),
      "%s %u\nkey %016llx\nrates %.4f %.4f %.4f %d %d\nchoices %.4f %.4f %.4f %.4f\n"
      "visits %.4f %.4f %.4f %.4f\nhybrid %.4f %.4f %.4f %.4f %.4f\nflops %.4f %.4f\n",
      kMagic, kVersion, static_cast<unsigned long long>(key), r.link, r.cpu, r.exact, r.cpu_threads, r.hybrid_threads,
      r.cpu_ggml, r.cpu_gpu, r.exact_vec, r.exact_q8, r.cpu_ggml_r1, r.cpu_ggml_r4, r.cpu_gpu_r1, r.cpu_gpu_r4,
      r.link_mapped, r.hybrid_link_vec, r.hybrid_exact_vec, r.hybrid_link_q8, r.hybrid_exact_q8, r.exact_vec_gflops,
      r.exact_q8_gflops);
  if (nb <= 0 || size_t(nb) >= sizeof(body)) return {};
  const std::string text(body, size_t(nb));
  char sum[40];
  const int ns = std::snprintf(sum, sizeof(sum), "sum %016llx\n",
                               static_cast<unsigned long long>(fingerprint_bytes(kFingerprintSeed, text.data(),
                                                                                 text.size())));
  if (ns <= 0 || size_t(ns) >= sizeof(sum)) return {};
  return text + std::string(sum, size_t(ns));
}

bool decode_path_rates(const std::string& text, uint64_t key, PathRates* out) {
  if (text.find('\0') != std::string::npos) return false;
  const size_t at = text.rfind("sum ");
  if (at == std::string::npos || (at > 0 && text[at - 1] != '\n')) return false;
  const std::string_view body(text.data(), at);
  std::string_view tail(text.data() + at, text.size() - at);
  if (!tail.empty() && tail.back() == '\n') tail.remove_suffix(1);
  if (!tail.empty() && tail.back() == '\r') tail.remove_suffix(1);
  if (tail.size() <= 4 || tail.substr(0, 4) != "sum ") return false;
  uint64_t sum = 0;
  if (!parse_hex_u64(tail.substr(4), &sum) ||
      sum != fingerprint_bytes(kFingerprintSeed, body.data(), body.size()))
    return false;
  // Split body into exactly 7 LF/CRLF-terminated lines (no trailing garbage).
  std::string_view lines[7];
  size_t pos = 0, n_lines = 0;
  while (pos < body.size()) {
    const size_t nl = body.find('\n', pos);
    if (nl == std::string_view::npos || n_lines >= 7) return false;
    std::string_view line = body.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    lines[n_lines++] = line;
    pos = nl + 1;
  }
  if (n_lines != 7) return false;

  std::string_view tok[6];
  // Line 0: "flyx expert path rates <version>"
  const std::string_view magic(kMagic);
  if (lines[0].size() <= magic.size() + 1 || lines[0].substr(0, magic.size()) != magic ||
      lines[0][magic.size()] != ' ')
    return false;
  int version = 0;
  if (!parse_strict_int(lines[0].substr(magic.size() + 1), &version) || version != int(kVersion)) return false;

  // Line 1: "key <hex>"
  uint64_t file_key = 0;
  if (!split_line_tokens(lines[1], tok, 2) || tok[0] != "key" || !parse_hex_u64(tok[1], &file_key) ||
      file_key != key)
    return false;

  PathRates r;
  // Line 2: "rates <link> <cpu> <exact> <cpu_threads> <hybrid_threads>"
  if (!split_line_tokens(lines[2], tok, 6) || tok[0] != "rates" || !parse_strict_double(tok[1], &r.link) ||
      !parse_strict_double(tok[2], &r.cpu) || !parse_strict_double(tok[3], &r.exact) ||
      !parse_strict_int(tok[4], &r.cpu_threads) || !parse_strict_int(tok[5], &r.hybrid_threads) ||
      !threads_valid(r.cpu_threads) || !threads_valid(r.hybrid_threads))
    return false;

  // Line 3: "choices <cpu_ggml> <cpu_gpu> <exact_vec> <exact_q8>"
  if (!split_line_tokens(lines[3], tok, 5) || tok[0] != "choices" || !parse_strict_double(tok[1], &r.cpu_ggml) ||
      !parse_strict_double(tok[2], &r.cpu_gpu) || !parse_strict_double(tok[3], &r.exact_vec) ||
      !parse_strict_double(tok[4], &r.exact_q8))
    return false;

  // Line 4: "visits <cpu_ggml_r1> <cpu_ggml_r4> <cpu_gpu_r1> <cpu_gpu_r4>"
  if (!split_line_tokens(lines[4], tok, 5) || tok[0] != "visits" || !parse_strict_double(tok[1], &r.cpu_ggml_r1) ||
      !parse_strict_double(tok[2], &r.cpu_ggml_r4) || !parse_strict_double(tok[3], &r.cpu_gpu_r1) ||
      !parse_strict_double(tok[4], &r.cpu_gpu_r4))
    return false;

  // Line 5: "hybrid <link_mapped> <hybrid_link_vec> <hybrid_exact_vec> <hybrid_link_q8> <hybrid_exact_q8>"
  if (!split_line_tokens(lines[5], tok, 6) || tok[0] != "hybrid" || !parse_strict_double(tok[1], &r.link_mapped) ||
      !parse_strict_double(tok[2], &r.hybrid_link_vec) || !parse_strict_double(tok[3], &r.hybrid_exact_vec) ||
      !parse_strict_double(tok[4], &r.hybrid_link_q8) || !parse_strict_double(tok[5], &r.hybrid_exact_q8))
    return false;

  // Line 6: "flops <exact_vec_gflops> <exact_q8_gflops>"
  if (!split_line_tokens(lines[6], tok, 3) || tok[0] != "flops" ||
      !parse_strict_double(tok[1], &r.exact_vec_gflops) || !parse_strict_double(tok[2], &r.exact_q8_gflops))
    return false;

  if (out) *out = r;
  return true;
}

}  // namespace flyx::cuda
