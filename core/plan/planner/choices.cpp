// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/placement.h"

#include <numeric>
namespace flyx::plan {
namespace {
double duration(double b, double rate) { return !b ? 0 : rate > 0 ? b / rate : INFINITY; }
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
HostTierResult HostTierAllocator::solve(const HostTierRequest& r) {
  auto sorted = ordered(r.candidates);
  HostTierResult best;
  // Only a streamed object needs a pinned bounce slot. Mapped groups
  // and DMA sources compete for the same remaining pinned bytes.
  std::vector<uint64_t> sizes{r.locked_max_pageable_piece};
  for (auto& c : sorted)
    if (c.needs_ring && !c.must_be_pinned && c.logical_bytes > sizes.front()) sizes.push_back(c.logical_bytes);
  std::sort(sizes.begin(), sizes.end());
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  for (auto limit : sizes) {
    HostTierResult t;
    t.is_pageable.resize(r.num_objects);
    t.estimated_ring_bytes = round_up_granule(limit * (1 + uint64_t(r.pull_ahead)), r.granule_bytes);
    auto& used = t.accounted_pinned_bytes;
    used = r.base_pinned_bytes + t.estimated_ring_bytes;
    std::map<int, uint64_t> remaining(r.arena_group_max_bytes.begin(), r.arena_group_max_bytes.end());
    for (bool mandatory : {true, false}) {
      for (auto& c : sorted) {
        if (size_t(c.id) >= r.num_objects ||
            mandatory != (c.must_be_pinned || (c.needs_ring && c.logical_bytes > limit)))
          continue;
        auto bill =
            c.aligned_granule_bytes ? c.aligned_granule_bytes : round_up_granule(c.logical_bytes, r.granule_bytes);
        auto group = remaining.find(c.arena_group);
        if (group != remaining.end())
          bill = std::min(group->second, bill + r.granule_bytes * r.packed_boundary_granules_per_obj);
        if (!mandatory && r.pinned_budget_bytes &&
            bill > r.pinned_budget_bytes - std::min(used, r.pinned_budget_bytes)) {
          t.all_fit_pinned = false;
          t.pageable_assigned_bytes += c.logical_bytes;
          t.is_pageable[c.id] = 1;
          ++t.spilled_count;
        } else {
          used += bill;
          if (group != remaining.end()) group->second -= bill;
          if (!c.must_be_pinned) t.pinned_assigned_bytes += bill;
          t.total_pinned_benefit_ms += c.pinned_benefit_ms;
        }
      }
    }
    if (r.pinned_budget_bytes && used > r.pinned_budget_bytes) continue;
    t.feasible = true;
    if (!best.feasible || t.total_pinned_benefit_ms > best.total_pinned_benefit_ms) best = std::move(t);
  }
  return best;
}
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

double positive_or(double v, double fallback) { return v > 0.0 && std::isfinite(v) ? v : fallback; }

bool has_cpu_path(const DenseOffloadObject& o) {
  return !o.pageable && o.cpu.physical_layer >= 0 && o.cpu.executable && o.cpu.mlp_bytes > 0 &&
         o.cpu.mlp_bytes <= o.bytes && o.cpu.hidden > 0;
}

}  // namespace

const char* dense_path_name(DensePath p) {
  switch (p) {
    case DensePath::host_read: return "host_read";
    case DensePath::streamed: return "streamed";
    case DensePath::cpu: return "cpu";
  }
  return "?";
}

DenseRates DenseRates::of(const HardwareProbe& speeds) {
  const HardwareProbe def = HardwareProbe::conservative_defaults();
  DenseRates r;
  r.h2d_bytes_per_ms = positive_or(speeds.pcie_h2d_bytes_per_ms, def.pcie_h2d_bytes_per_ms);
  r.mapped_bytes_per_ms = positive_or(speeds.mapped_read_bytes_per_ms(), r.h2d_bytes_per_ms);
  r.stage_bytes_per_ms =
      positive_or(speeds.stage_bytes_per_ms, positive_or(speeds.decode_copy_bytes_per_ms, def.stage_bytes_per_ms));
  r.hbm_bytes_per_ms = positive_or(speeds.gpu_hbm_bytes_per_ms, def.gpu_hbm_bytes_per_ms);
  return r;
}

DensePathPrice price_dense_paths(const DenseOffloadObject& o, int rows, const HardwareProbe& speeds,
                                 const DenseRates& rates) {
  DensePathPrice p;
  const int R = std::max(rows, 1);
  const double visits = double(std::max(o.visits, 1));
  const double bytes = double(o.bytes);
  const double gpu_flops = std::max(speeds.effective_flops_per_ms(R), 1.0);
  // T_gpu(R) of `b` bytes holding `f` FLOPs a row, read from device memory or (host_read) in place over the link.
  const auto gpu_of = [&](double b, double f) { return std::max(b / rates.hbm_bytes_per_ms, double(R) * f / gpu_flops); };
  const auto read_of = [&](double b, double f) { return std::max(b / rates.mapped_bytes_per_ms, double(R) * f / gpu_flops); };
  p.gpu_ms = visits * gpu_of(bytes, o.flops_per_row);
  p.host_read_ms = o.pageable ? kInf : visits * read_of(bytes, o.flops_per_row);
  p.dma_ms = visits * bytes / rates.h2d_bytes_per_ms;
  p.stage_ms = o.pageable ? visits * bytes / rates.stage_bytes_per_ms : 0.0;
  if (has_cpu_path(o)) {
    // The rows each way in float32: the normed input down, the MLP's output back.
    const uint64_t handoff = uint64_t(2) * uint64_t(R) * uint64_t(o.cpu.hidden) * sizeof(float);
    const double cpu = speeds.price_host_compute_ms(o.cpu.mlp_bytes, handoff, double(R) * o.cpu.mlp_flops_per_row);
    const double rest_flops = std::max(0.0, o.flops_per_row - o.cpu.mlp_flops_per_row);
    p.cpu_ms = visits * (cpu + read_of(double(o.bytes - o.cpu.mlp_bytes), rest_flops));
  } else {
    p.cpu_ms = kInf;
  }
  return p;
}

bool dense_cpu_allowed(const DenseOffloadObject& o, const HardwareProbe& speeds, bool allow_auto, bool force) {
  if (!has_cpu_path(o)) return false;
  if (force) return true;
  return allow_auto && o.cpu.bit_exact && speeds.cpu_cold_bit_exact_with_gpu && speeds.cpu_cold_bytes_per_ms > 0.0;
}

double dense_round_ms(const DenseRoundLanes& lanes) {
  double total = 0.0;
  for (size_t s = 0; s < lanes.serial_ms.size(); ++s) {
    const double dma = s < lanes.dma_ms.size() ? lanes.dma_ms[s] : 0.0;
    const double stage = s < lanes.stage_ms.size() ? lanes.stage_ms[s] : 0.0;
    total += std::max({lanes.serial_ms[s], dma, stage});
  }
  if (lanes.first_dma_ms > 0.0) total += lanes.first_dma_ms;
  return total;
}

double dense_round_exposed_ms(const DenseRoundLanes& lanes) {
  double exposed = 0.0;
  for (size_t s = 0; s < lanes.serial_ms.size(); ++s) {
    const double dma = s < lanes.dma_ms.size() ? lanes.dma_ms[s] : 0.0;
    const double stage = s < lanes.stage_ms.size() ? lanes.stage_ms[s] : 0.0;
    exposed += std::max(0.0, std::max(dma, stage) - lanes.serial_ms[s]);
  }
  if (lanes.first_dma_ms > 0.0) exposed += lanes.first_dma_ms;
  return exposed;
}

DenseChoice choose_dense_paths(const DenseChoiceRequest& req, const HardwareProbe& speeds) {
  DenseChoice out;
  const size_t n = req.objects.size();
  out.path.assign(n, DensePath::host_read);
  const DenseRates rates = DenseRates::of(speeds);
  std::vector<DensePathPrice> price(n);
  std::vector<double> serial(n, kInf);  // the object's cheapest serial-lane cost: T_host_read(R) or an allowed T_cpu(R)
  std::vector<DensePath> serial_path(n, DensePath::host_read);
  bool any_pageable = false;
  double host_read_sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const DenseOffloadObject& o = req.objects[i];
    price[i] = price_dense_paths(o, req.rows, speeds, rates);
    any_pageable = any_pageable || o.pageable;
    host_read_sum += price[i].host_read_ms;
    serial[i] = price[i].host_read_ms;
    if (dense_cpu_allowed(o, speeds, req.allow_auto_cpu, req.force_cpu) &&
        (req.force_cpu || price[i].cpu_ms < serial[i])) {
      // A forced choice takes the CPU wherever it runs; an automatic one only where it prices lower.
      serial[i] = price[i].cpu_ms;
      serial_path[i] = DensePath::cpu;
    }
  }
  out.host_read_round_ms = any_pageable ? kInf : req.base_serial_ms + host_read_sum;
  if (any_pageable && !req.streaming_allowed) {
    out.round_ms = kInf;
    return out;
  }

  // A forced CPU object stays on the CPU: the user's choice is not traded for a stream.
  const auto movable = [&](size_t i) { return !(req.force_cpu && serial_path[i] == DensePath::cpu); };
  std::vector<uint8_t> streamed(n, 0);
  // Every non-streamed object's share of the PCIe H2D link: host_read transfers the whole object over PCIe, and a CPU
  // MLP still transfers its non-MLP weights over PCIe.  Streamed DMA shares the same PCIe H2D link, so total link time
  // when streaming is dma + rem_pcie (never double-counting the bus by overlapping host_read with DMA).
  std::vector<double> serial_pcie(n, 0.0);
  double serial_total = req.base_serial_ms, dma_total = 0.0, rem_pcie_total = 0.0, stage_total = 0.0, first_pull = 0.0;
  const auto one_pull = [&](size_t i) { return price[i].dma_ms / double(std::max(req.objects[i].visits, 1)); };
  for (size_t i = 0; i < n; ++i) {
    if (req.objects[i].pageable) {
      streamed[i] = 1;
      serial_total += price[i].gpu_ms;
      dma_total += price[i].dma_ms;
      stage_total += price[i].stage_ms;
      first_pull = std::max(first_pull, one_pull(i));
    } else {
      serial_total += serial[i];
      if (serial_path[i] == DensePath::cpu) {
        const double visits = double(std::max(req.objects[i].visits, 1));
        serial_pcie[i] =
            visits * double(req.objects[i].bytes - req.objects[i].cpu.mlp_bytes) / rates.h2d_bytes_per_ms;
      } else {
        serial_pcie[i] = price[i].dma_ms;
      }
      rem_pcie_total += serial_pcie[i];
    }
  }
  // The round: the serial lane against the copy lanes (PCIe H2D carrying streamed DMA plus any remaining non-streamed
  // PCIe reads, and CPU staging), the first step's pull exposed (the largest single pull bounds it), and the arena's
  // cost once a choice streams anything into an arena not already held.
  const auto round_of = [&](double ser, double dma, double rem_pcie, double stage, double first, bool any) {
    const double arena = (any && !req.arena_held) ? req.arena_cost_ms : 0.0;
    const double pcie = any ? (dma + rem_pcie) : 0.0;
    return std::max({ser, pcie, stage}) + (any ? first : 0.0) + arena;
  };
  const int S = std::max(req.decode_sessions, 1);
  // When S > 1 concurrent sessions share a pinned host_read sweep (batching S * R rows over one PCIe weight read),
  // eager streamed decode disables batching and executes S rounds serially.  A pinned streamed candidate must
  // therefore beat the per-session amortized batched baseline (at S == 1 this reduces bit-identically to
  // serial_total; when any object is pageable, host_read is infeasible and streaming always runs).
  double batched_serial_total = serial_total;
  if (!any_pageable && S > 1) {
    const int batch_rows =
        int(std::min<int64_t>(int64_t(S) * int64_t(std::max(req.rows, 1)), std::numeric_limits<int>::max()));
    double sum = req.batch_base_ms.value_or(req.base_serial_ms);
    for (size_t i = 0; i < n; ++i) {
      const DensePathPrice bp = price_dense_paths(req.objects[i], batch_rows, speeds, rates);
      sum += (serial_path[i] == DensePath::cpu ? bp.cpu_ms : bp.host_read_ms) / double(S);
    }
    batched_serial_total = sum;
  }
  bool any = any_pageable;
  double best = round_of(serial_total, dma_total, rem_pcie_total, stage_total, first_pull, any);
  double best_compare = (!any_pageable && S > 1) ? batched_serial_total : best;

  if (req.streaming_allowed) {
    // Densest serial saving per DMA millisecond first; ties keep the object order.
    std::vector<size_t> order;
    for (size_t i = 0; i < n; ++i)
      if (!streamed[i] && std::isfinite(serial[i]) && movable(i)) order.push_back(i);
    const auto saving = [&](size_t i) { return (serial[i] - price[i].gpu_ms) / std::max(price[i].dma_ms, 1e-12); };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return saving(a) > saving(b); });
    // Every prefix of that order is a candidate (the arena's cost is paid once, so a single move can lose where many
    // win): the cheapest prefix is taken, the shortest among equals.
    size_t best_k = 0;
    double ser = serial_total, dma = dma_total, rem_pcie = rem_pcie_total, stage = stage_total, first = first_pull;
    for (size_t k = 0; k < order.size(); ++k) {
      const size_t i = order[k];
      ser = ser - serial[i] + price[i].gpu_ms;
      dma += price[i].dma_ms;
      rem_pcie = std::max(0.0, rem_pcie - serial_pcie[i]);
      stage += price[i].stage_ms;
      first = std::max(first, one_pull(i));
      const double r = round_of(ser, dma, rem_pcie, stage, first, true);
      if (r < best_compare) {
        best_compare = r;
        best = r;
        best_k = k + 1;
      }
    }
    if (req.force_streamed) {
      best_k = order.size();
      best = round_of(ser, dma, rem_pcie, stage, first, !order.empty() || any);
    }
    if (best_k > 0 && best_k < order.size()) {
      // Interleave streamed and CPU/host_read selections across identical-cost tied layers at the best_k cut via
      // Bresenham spacing so the 2-slot decode dense ring overlaps each streamed layer's PCIe DMA with neighboring
      // CPU MLPs instead of clumping all streamed layers consecutively with zero overlap.
      const auto same_cost = [&](size_t a, size_t b) {
        auto close = [](double x, double y) {
          return std::fabs(x - y) <= 1e-9 * std::max({1.0, std::fabs(x), std::fabs(y)});
        };
        return close(serial[a], serial[b]) && close(price[a].gpu_ms, price[b].gpu_ms) &&
               close(price[a].dma_ms, price[b].dma_ms) && close(price[a].stage_ms, price[b].stage_ms) &&
               close(serial_pcie[a], serial_pcie[b]) && close(one_pull(a), one_pull(b));
      };
      const size_t pivot = order[best_k - 1];
      size_t tie_lo = best_k - 1;
      while (tie_lo > 0 && same_cost(order[tie_lo - 1], pivot)) --tie_lo;
      size_t tie_hi = best_k;
      while (tie_hi < order.size() && same_cost(order[tie_hi], pivot)) ++tie_hi;
      for (size_t k = 0; k < tie_lo; ++k) streamed[order[k]] = 1;
      const size_t M = tie_hi - tie_lo;
      const size_t K = best_k - tie_lo;
      for (size_t j = 0; j < M; ++j) {
        if (((j + 1) * K) / M > (j * K) / M) streamed[order[tie_lo + j]] = 1;
      }
    } else {
      for (size_t k = 0; k < best_k; ++k) streamed[order[k]] = 1;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    out.path[i] = streamed[i] ? DensePath::streamed : serial_path[i];
    out.any_streamed = out.any_streamed || out.path[i] == DensePath::streamed;
    out.any_cpu = out.any_cpu || out.path[i] == DensePath::cpu;
  }
  out.round_ms = best;
  return out;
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
  uint64_t quantum = 0;
  for (const auto& g : groups)
    for (const auto& c : g.choices) quantum = std::gcd(quantum, c.bytes);
  r.step_bytes = std::max<uint64_t>(1, ceil_granules(cap, max));
  if (quantum) r.step_bytes = ceil_granules(r.step_bytes, quantum) * quantum;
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
