// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/placement.h"

#include <numeric>
namespace flyx::plan {
namespace {
double duration(double b, double rate) {
  return !b ? 0 : rate > 0 ? b / rate : INFINITY;
}
auto ordered(std::vector<HostTierCandidate> items) {
  auto rank = [](const auto& c) {
    return std::tuple(!c.must_be_pinned, !c.startup_critical,
                      -c.pinned_benefit_ms / std::max(1., double(c.logical_bytes)), c.first_use_step, c.tie_key, c.id);
  };
  std::stable_sort(items.begin(), items.end(), [&](auto& a, auto& b) { return rank(a) < rank(b); });
  return items;
}
}  // namespace
uint64_t HostTierAllocator::round_up_granule(uint64_t n, uint64_t g) noexcept {
  return g ? ceil_granules(n, g) * g : n;
}
PrefillTierResult HostTierAllocator::solve_prefill(const PrefillTierRequest& r) {
  auto sorted = ordered(r.candidates);
  PrefillTierResult best;
  std::vector<uint64_t> sizes{r.locked_max_pageable_piece};
  for (auto& c : sorted)
    if (!c.must_be_pinned && c.logical_bytes > sizes.front()) sizes.push_back(c.logical_bytes);
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  for (auto limit : sizes) {
    PrefillTierResult trial;
    trial.is_pageable.resize(r.num_objects);
    trial.chosen_max_pageable_piece = limit;
    trial.estimated_ring_bytes = r.exact_ring_bytes_override
                                     ? r.exact_ring_bytes_override
                                     : round_up_granule(limit * (1 + uint64_t(r.pull_ahead)), r.granule_bytes);
    uint64_t used = r.base_pinned_bytes + trial.estimated_ring_bytes;
    for (auto& c : sorted)
      if (c.must_be_pinned || c.logical_bytes > limit) used += c.logical_bytes;
    if (r.pinned_budget_bytes && used > r.pinned_budget_bytes) continue;
    for (auto& c : sorted) {
      trial.priority_order.push_back(c.id);
      if (size_t(c.id) >= r.num_objects) continue;
      bool forced = c.must_be_pinned || c.logical_bytes > limit;
      if (!forced && r.pinned_budget_bytes && c.logical_bytes > r.pinned_budget_bytes - used) {
        trial.is_pageable[c.id] = 1;
        trial.pageable_assigned_bytes += c.logical_bytes;
        trial.pageable_access_bytes += c.access_bytes_per_pass;
        if (c.startup_critical) trial.startup_pageable_bytes += c.logical_bytes;
      } else {
        if (!forced) used += c.logical_bytes;
        if (!c.must_be_pinned) trial.pinned_assigned_bytes += c.logical_bytes;
        trial.total_pinned_benefit_ms += c.pinned_benefit_ms;
      }
    }
    trial.feasible = true;
    if (!best.feasible || trial.total_pinned_benefit_ms > best.total_pinned_benefit_ms) best = std::move(trial);
  }
  return best;
}
DecodeTierResult HostTierAllocator::solve_decode(const DecodeTierRequest& r) {
  DecodeTierResult out;
  out.is_pageable.resize(r.num_objects);
  out.accounted_pinned_bytes = r.non_candidate_pinned_bytes;
  std::map<int, uint64_t> remaining(r.arena_group_max_bytes.begin(), r.arena_group_max_bytes.end());
  for (auto& c : ordered(r.candidates)) {
    if (size_t(c.id) >= r.num_objects) continue;
    uint64_t bill =
        c.aligned_granule_bytes ? c.aligned_granule_bytes : round_up_granule(c.logical_bytes, r.granule_bytes);
    auto group = remaining.find(c.arena_group);
    if (group != remaining.end())
      bill = std::min(group->second, bill + r.granule_bytes * r.packed_boundary_granules_per_obj);
    if (!c.must_be_pinned && r.pinned_budget_bytes && out.accounted_pinned_bytes + bill > r.pinned_budget_bytes) {
      out.all_fit_pinned = false;
      out.spilled_logical_bytes += c.logical_bytes;
      out.is_pageable[c.id] = 1;
      ++out.spilled_count;
    } else {
      out.accounted_pinned_bytes += bill;
      if (group != remaining.end()) group->second -= bill;
    }
  }
  return out;
}
const char* dense_path_name(DensePath p) {
  return p == DensePath::cpu ? "cpu" : p == DensePath::streamed ? "streamed" : "host_read";
}
DenseRates DenseRates::of(const HardwareProbe& s) {
  return {s.pcie_h2d_bytes_per_ms, s.mapped_read_bytes_per_ms(), s.stage_bytes_per_ms, s.gpu_hbm_bytes_per_ms};
}
DensePathPrice price_dense_paths(const DenseOffloadObject& o, int rows, const HardwareProbe& hw, const DenseRates& r) {
  DensePathPrice p;
  double flops = hw.effective_flops_per_ms(rows);
  auto compute = duration(rows * o.flops_per_row, flops);
  p.gpu_ms = std::max(compute, duration(double(o.bytes), r.hbm_bytes_per_ms));
  p.dma_ms = duration(double(o.bytes), r.h2d_bytes_per_ms);
  p.stage_ms = o.pageable ? duration(double(o.bytes), r.stage_bytes_per_ms) : 0;
  p.host_read_ms = o.pageable ? INFINITY : std::max(compute, duration(double(o.bytes), r.mapped_bytes_per_ms));
  auto& c = o.cpu;
  p.cpu_ms = INFINITY;
  if (!o.pageable && c.executable && c.mlp_bytes <= o.bytes) {
    p.cpu_ms = hw.price_host_compute_ms(c.mlp_bytes, 8ull * rows * c.hidden, c.mlp_flops_per_row * rows) +
               std::max(duration(double(o.bytes - c.mlp_bytes), r.mapped_bytes_per_ms),
                        duration((o.flops_per_row - c.mlp_flops_per_row) * rows, flops));
  }
  return p;
}
bool dense_cpu_allowed(const DenseOffloadObject& o, const HardwareProbe& hw, bool allow, bool force) {
  return !o.pageable && o.cpu.executable && o.cpu.mlp_bytes > 0 && hw.cpu_cold_bytes_per_ms > 0 &&
         (force || (allow && o.cpu.bit_exact && hw.cpu_cold_bit_exact_with_gpu));
}
double dense_round_ms(const DenseRoundLanes& l) {
  double total = l.first_dma_ms;
  for (size_t i = 0; i < l.serial_ms.size(); ++i)
    total +=
        std::max({l.serial_ms[i], i < l.dma_ms.size() ? l.dma_ms[i] : 0, i < l.stage_ms.size() ? l.stage_ms[i] : 0});
  return total;
}
double dense_round_exposed_ms(const DenseRoundLanes& l) {
  return dense_round_ms(l) - std::accumulate(l.serial_ms.begin(), l.serial_ms.end(), 0.);
}
DenseChoice choose_dense_paths(const DenseChoiceRequest& r, const HardwareProbe& s) {
  DenseChoice result;
  result.round_ms = result.host_read_round_ms = r.base_serial_ms;
  auto rates = DenseRates::of(s);
  for (auto& o : r.objects) {
    auto p = price_dense_paths(o, r.rows, s, rates);
    // A batch shares a single mapped read across sessions. A private
    // streaming ring has to be filled for every session.
    p.host_read_ms /= std::max(1, r.decode_sessions);
    result.host_read_round_ms += p.host_read_ms * o.visits;
    auto path = DensePath::host_read;
    double cost = p.host_read_ms;
    if ((r.streaming_allowed || r.force_streamed) && (r.force_streamed || o.pageable || p.streamed_ms() < cost)) {
      path = DensePath::streamed;
      cost = p.streamed_ms();
    }
    if (dense_cpu_allowed(o, s, r.allow_auto_cpu, r.force_cpu) && (r.force_cpu || p.cpu_ms < cost)) {
      path = DensePath::cpu;
      cost = p.cpu_ms;
    }
    result.any_cpu |= path == DensePath::cpu;
    result.any_streamed |= path == DensePath::streamed;
    result.path.push_back(path);
    result.round_ms += cost * o.visits;
  }
  if (result.any_streamed && !r.arena_held) result.round_ms += r.arena_cost_ms;
  if (result.round_ms > result.host_read_round_ms && !r.force_streamed && !r.force_cpu) {
    result.any_cpu = result.any_streamed = false;
    result.path.assign(r.objects.size(), DensePath::host_read);
    result.round_ms = result.host_read_round_ms;
  }
  return result;
}
std::vector<double> compute_moe_expected_latency_curve(const MoeLayerCurveInput& l, int rows, const HardwareProbe& hw) {
  auto n = l.object_ids.size();
  std::vector<double> output(n + 1), traffic(n), routes(n), distinct(n);
  double bytes = 0, pairs = 0, count = 0;
  for (size_t i = 0; i < n; ++i) {
    double group = i < l.object_expert_count.size() ? std::max(1, l.object_expert_count[i]) : 1;
    double p = i < l.object_prob.size() ? l.object_prob[i] : 1. / n;
    auto share = 1 - std::pow(std::clamp(1 - p * l.top_k / group, 0., 1.), rows);
    bytes += traffic[i] = share * l.object_bytes[i];
    count += distinct[i] = share * group;
    pairs += routes[i] = rows * l.top_k * p;
  }
  double hot = 0;
  for (size_t i = 0; i <= n; i++) {
    auto local = duration(hot, hw.gpu_hbm_bytes_per_ms);
    auto cost =
        hw.price_cold_moe_ms(rows, local, std::max(bytes, 0.), std::max(0., pairs) * l.flops_per_route,
                             std::max(0., count), 8ull * rows * l.hidden, l.allow_cpu_compute, l.force_cpu_compute);
    output[i] = l.visits * (i == n ? local : cost.best_ms);
    if (i < n) {
      hot += traffic[i];
      bytes -= traffic[i];
      count -= distinct[i];
      pairs -= routes[i];
    }
  }
  return output;
}
KnapsackGroup build_moe_knapsack_group(const MoeLayerCurveInput& l, int rows, const HardwareProbe& hw, int max) {
  KnapsackGroup g;
  g.is_moe = true;
  g.tag = l.physical_layer;
  g.object_ids = l.object_ids;
  g.object_bytes = l.object_bytes;
  auto f = compute_moe_expected_latency_curve(l, rows, hw);
  uint64_t used = 0;
  for (size_t i = 0; i < f.size(); ++i) {
    if (i) used += l.object_bytes[i - 1];
    double gain = f.front() - f[i];
    g.full_gain_curve.push_back(gain);
    if (!i || i + 1 == f.size() || i * max / f.size() != (i - 1) * max / f.size())
      g.choices.push_back({int(i), used, gain});
  }
  return g;
}
KnapsackGroup build_binary_knapsack_group(int tag, std::vector<int> ids, std::vector<uint64_t> sizes, double gain) {
  auto bytes = std::accumulate(sizes.begin(), sizes.end(), uint64_t{});
  int count = int(ids.size());
  return {tag, false, std::move(ids), std::move(sizes), {0, gain}, {{}, {count, bytes, gain}}};
}
SteadyKnapsackResult solve_steady_knapsack_dp(const std::vector<KnapsackGroup>& groups, uint64_t cap, int max) {
  SteadyKnapsackResult r;
  if (max <= 0) return r;
  r.capacity_bytes = cap;
  r.step_bytes = std::max<uint64_t>(1, ceil_granules(cap, max));
  r.buckets = int(cap / r.step_bytes);
  std::vector<std::vector<int>> trace(groups.size(), std::vector<int>(r.buckets + 1, -1));
  r.dp_curve_ms.resize(r.buckets + 1);
  for (size_t i = 0; i < groups.size(); i++) {
    auto prior = r.dp_curve_ms;
    int j = 0;
    for (auto& c : groups[i].choices) {
      auto cost = ceil_granules(c.bytes, r.step_bytes);
      for (size_t k = cost; k < prior.size(); k++) {
        double gain = prior[k - cost] + c.gain_ms;
        if (gain > r.dp_curve_ms[k]) {
          r.dp_curve_ms[k] = gain;
          trace[i][k] = j;
        }
      }
      ++j;
    }
  }
  r.total_gain_ms = r.dp_curve_ms.back();
  r.chosen_prefix.resize(groups.size());
  int b = r.buckets;
  for (size_t i = groups.size(); i-- > 0;) {
    auto j = trace[i][b];
    if (j < 0) continue;
    auto& c = groups[i].choices[j];
    r.chosen_prefix[i] = c.prefix_count;
    b -= int(ceil_granules(c.bytes, r.step_bytes));
  }
  r.ok = true;
  return r;
}
double SteadyKnapsackResult::gain_at_bytes(uint64_t n) const {
  return dp_curve_ms.empty() ? 0 : dp_curve_ms[std::min<uint64_t>(n / step_bytes, dp_curve_ms.size() - 1)];
}
double SteadyKnapsackResult::shadow_price_ms_per_byte(uint64_t n) const {
  n = std::min(capacity_bytes, n);
  return n ? (total_gain_ms - gain_at_bytes(capacity_bytes - n)) / n : 0;
}
}  // namespace flyx::plan
