// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which layers' cold experts the CPU computes from their pinned host copies, beside the GPU's hot ones.  A user's
// request takes every layer the CPU can run; an automatic split is taken only where it wins at one row and at the
// round's rows alike, on arithmetic that is the GPU's bit for bit (Gate 4), and hands the backend the costs it splits
// each round by: how many distinct cold experts a round has is not known until its routers finish.
#include <algorithm>
#include <cmath>

#include "core/interfaces/hybrid_limits.h"
#include "core/plan/decode_layout.h"
#include "core/plan/pageable_stage.h"
#include "flyx/cold_split.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceObject;

namespace {

// A pageable group is staged to the device instead: spilling can leave a layer without any work for the CPU.
bool is_candidate(const DecodeDraft& d, int id) { return d.host_read(id) && d.pinned(id); }

// What one step's experts cost a round of `rows` rows, the hot ones on the GPU and the cold ones by either processor.
struct RoutedReads {
  double hot_bytes = 0.0, cold_bytes = 0.0;
  double cold_experts = 0.0;  // distinct ones the rows route to, expected
};
struct SplitPrice {
  double gpu_ms = 0.0;    // the GPU reading the cold experts over the link
  double split_ms = 0.0;  // the CPU computing them
  double hot_ms = 0.0;    // the hot experts alone
};

class ColdSplits {
 public:
  ColdSplits(const DecodeTask& t, DecodeDraft* d) : t_(t), d_(d), speeds_(*t.problem.req.speeds) {}

  // The layers whose split wins, their costs stated in the plan.
  std::unordered_set<int> choose() {
    if (speeds_.cache_split_measured)
      for (const auto& [layer, top_k] : d_->caches) price_cache_misses(layer, top_k);
    for (size_t s = 0; s < t_.manifest().steps.size(); ++s) price_step(s);
    std::unordered_set<int> won;
    for (const auto& [layer, l] : layers_) {
      const bool wins = l.split_one_ms < l.gpu_one_ms &&
                        (t_.problem.rows == 1 || l.split_round_ms <= l.gpu_round_ms * 1.02);
      if (!wins) continue;
      won.insert(layer);
      state_split(layer, l.costs);
    }
    return won;
  }

 private:
  void state_split(int layer, const flyx_cold_split& costs) {
    auto& stated = d_->walk.cold_splits;
    if (size_t(layer) >= stated.size()) stated.resize(size_t(layer) + 1);
    stated[size_t(layer)] = costs;
  }

  // A cached layer hands off whole misses while retaining the GPU addresses of its experts.
  // Skip the mailbox if even a full set of distinct misses cannot benefit.
  void price_cache_misses(int layer, int top_k) {
    constexpr uint32_t need = FLYX_COLD_CAP_GPU_MAPPED | FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_EXACT;
    if (size_t(layer) >= speeds_.cold_layer_caps.size()) return;
    if ((speeds_.cold_layer_caps[size_t(layer)] & (need | FLYX_COLD_CAP_CPU_GATE_UP)) != need) return;
    const auto it = t_.facts.layer_work.find(layer);
    if (it == t_.facts.layer_work.end()) return;
    const auto& w = it->second;
    const auto& group = t_.object(t_.facts.experts.at(layer).front());
    if (group.expert_count != 1 || w.moe_flops_per_route <= 0.0) return;
    const auto policy = speeds_.cold_split_costs(double(group.bytes), w.moe_flops_per_route, w.moe_hidden);
    if (cold_split::choose_cache(policy, 1, top_k, top_k, nullptr, std::min(top_k, interfaces::kHybridMaxJobs)))
      state_split(layer, policy);
  }

  struct Layer {
    flyx_cold_split costs{};
    double gpu_one_ms = 0.0, split_one_ms = 0.0;      // at one row
    double gpu_round_ms = 0.0, split_round_ms = 0.0;  // at the round's rows, where it has more
  };

  int layer_of(const interfaces::ResourceStep& step) const {
    for (const auto& u : step.uses) {
      if (u.object < 0 || size_t(u.object) >= t_.objects()) continue;
      const ResourceObject& o = t_.object(u.object);
      if (o.kind == ObjectKind::expert_group && is_candidate(*d_, o.id)) return o.owner.index;
    }
    return -1;
  }

  void price_step(size_t s) {
    const interfaces::ResourceStep& step = t_.manifest().steps[s];
    const int layer = layer_of(step);
    if (layer < 0 || !speeds_.cold_cpu_auto_eligible(layer)) return;
    if (d_->caches.count(layer) != 0) return;  // its rounds bring the experts they miss to the device
    const int rows = t_.problem.rows;
    const StepWorkEstimate one_row = rows == 1 ? t_.facts.step_work[s] : t_.facts.work_at(s, 1);
    const double top_k = double(std::max(one_row.moe_top_k, 1));
    RoutedReads one, round;
    double cold_share = 0.0, hot_share = 0.0;
    for (const auto& u : step.uses) {
      if (u.object < 0 || size_t(u.object) >= t_.objects()) continue;
      const ResourceObject& o = t_.object(u.object);
      if (o.kind != ObjectKind::expert_group) continue;
      const bool cold = is_candidate(*d_, o.id);
      // Staged experts join the GPU's work once routed; their copy is priced with the round (decode_round_price.cpp).
      if (!cold && !d_->resident(o.id) && !pageable_host_read(d_->walk, size_t(o.id))) continue;
      const double bytes = double(u.bytes > 0 ? u.bytes : o.bytes);
      const double experts = double(std::max<int>(int(o.expert_count), 1));
      const double share = t_.facts.route_share(o);
      const double by_one = std::clamp((top_k * share) / experts, 0.0, 1.0);
      const double by_round = rows > 1 ? 1.0 - std::pow(1.0 - by_one, double(rows)) : by_one;
      if (cold) {
        one.cold_bytes += bytes * by_one;
        round.cold_bytes += bytes * by_round;
        one.cold_experts += experts * by_one;
        round.cold_experts += experts * by_round;
        cold_share += share;
      } else {
        one.hot_bytes += bytes * by_one;
        round.hot_bytes += bytes * by_round;
        hot_share += share;
      }
    }
    if (!(one.cold_bytes > 0.0 && one.cold_experts > 0.0)) return;
    const double cold_part = std::clamp(cold_share / std::max(cold_share + hot_share, 1e-9), 0.0, 1.0);
    const auto [it, inserted] = layers_.try_emplace(layer);
    Layer& l = it->second;
    if (inserted)
      l.costs = speeds_.cold_split_costs(one.cold_bytes / one.cold_experts, one_row.moe_flops_per_route,
                                         one_row.moe_hidden);
    const SplitPrice alone = price(1, one, one_row, cold_part, l.costs);
    l.gpu_one_ms += alone.gpu_ms;
    l.split_one_ms += alone.split_ms;
    SplitPrice whole = alone;
    if (rows > 1) {
      whole = price(rows, round, one_row, cold_part, l.costs);
      l.gpu_round_ms += whole.gpu_ms;
      l.split_round_ms += whole.split_ms;
    }
    d_->split_ms[int(s)] = std::max(0.0, whole.split_ms - whole.hot_ms);
  }

  SplitPrice price(int rows, const RoutedReads& reads, const StepWorkEstimate& one_row, double cold_part,
                   const flyx_cold_split& costs) const {
    const double top_k = double(std::max(one_row.moe_top_k, 1));
    const double hbm = std::max(speeds_.gpu_hbm_bytes_per_ms, 1.0);
    const double gemm = std::max(speeds_.effective_flops_per_ms(rows), 1.0);
    const double cold_routes = double(rows) * cold_part * top_k;
    const double hot_routes = double(rows) * (1.0 - cold_part) * top_k;
    const uint64_t handoff =
        one_row.moe_hidden > 0
            ? uint64_t(std::llround(2.0 * std::min(double(rows), cold_routes) * double(one_row.moe_hidden) * 2.0))
            : uint64_t(rows) * 4096ull;
    SplitPrice p;
    p.hot_ms = std::max(reads.hot_bytes / hbm, hot_routes * one_row.moe_flops_per_route / gemm);
    const ColdMoeCost read = speeds_.price_cold_moe_ms(rows, p.hot_ms, reads.cold_bytes,
                                                       cold_routes * one_row.moe_flops_per_route, reads.cold_experts,
                                                       handoff, /*allow_cpu_compute=*/false);
    p.gpu_ms = std::min(read.gpu_mapped_ms, read.gpu_gather_ms);
    p.split_ms = HardwareSpeeds::expected_split_ms(costs, rows, int(top_k), reads.cold_experts, cold_routes, p.hot_ms);
    return p;
  }

  const DecodeTask& t_;
  DecodeDraft* d_;
  const HardwareSpeeds& speeds_;
  std::unordered_map<int, Layer> layers_;
};

std::unordered_set<int> cpu_layers(const DecodeTask& t, DecodeDraft* d) {
  const HardwareSpeeds* sp = t.problem.req.speeds;
  if (!sp) return {};
  if (t.work().force_host_compute) {
    std::unordered_set<int> layers;
    for (const ResourceObject& o : t.manifest().objects)
      if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && is_candidate(*d, o.id) &&
          sp->cold_cpu_executable(o.owner.index))
        layers.insert(o.owner.index);
    return layers;
  }
  if (!t.work().allow_host_compute || !sp->cpu_cold_bit_exact_with_gpu || !(sp->cpu_cold_bytes_per_ms > 0.0)) return {};
  return ColdSplits(t, d).choose();
}

}  // namespace

void place_cold_experts(const DecodeTask& t, DecodeDraft* d) {
  const std::unordered_set<int> layers = cpu_layers(t, d);
  for (const ResourceObject& o : t.manifest().objects)
    if (o.kind == ObjectKind::expert_group && is_candidate(*d, o.id) && layers.count(o.owner.index) != 0)
      d->place(o.id, ObjectLocation::host_compute);
}

}  // namespace flyx::plan
