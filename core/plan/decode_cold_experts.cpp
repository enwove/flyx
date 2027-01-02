// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which layers' cold experts the CPU computes from their pinned host copies, beside the GPU's hot ones.  A user's
// request takes every layer the CPU can run, and every cold expert of a round its mailbox carries; an automatic split
// is taken only where it wins at one row and at the round's rows alike, on arithmetic that is the GPU's bit for bit
// (Gate 4), and hands the backend the costs it splits each round by: how many distinct cold experts a round has is not
// known until its routers finish.
#include <algorithm>

#include "core/interfaces/hybrid_limits.h"
#include "core/plan/decode_layout.h"
#include "flyx/cold_split.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceObject;

namespace {

class ColdSplits {
 public:
  ColdSplits(const DecodeTask& t, DecodeDraft* d)
      : t_(t), d_(d), speeds_(*t.problem.req.speeds), forced_(t.work().force_host_compute) {
    for (const auto& [layer, top_k] : d->caches) cached_.push_back(layer);
  }

  void place() {
    if (!forced_ && speeds_.cache_split_measured)
      for (const auto& [layer, top_k] : d_->caches) hand_off_cache_misses(layer, top_k);
    for (const auto& [layer, steps] : layers_with_cold_experts()) {
      if (!(forced_ ? speeds_.cold_cpu_executable(layer) : speeds_.cold_cpu_auto_eligible(layer))) continue;
      if (d_->caches.count(layer) != 0) continue;  // its rounds bring the experts they miss to the device
      const auto work = t_.facts.layer_work.find(layer);
      if (forced_) move(layer, ObjectLocation::host_compute);
      else if (work != t_.facts.layer_work.end() && work->second.moe_top_k > 0) split_if_faster(layer, steps);
    }
  }

 private:
  // A pageable group is staged to the device instead: spilling can leave a layer without any work for the CPU.
  bool is_cold(const ResourceObject& o) const {
    return o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && d_->host_read(o.id) &&
           d_->pinned(o.id);
  }

  // The steps that read a layer's cold experts.
  std::map<int, std::vector<size_t>> layers_with_cold_experts() const {
    std::map<int, std::vector<size_t>> out;
    for (size_t s = 0; s < t_.manifest().steps.size(); ++s) {
      const auto& uses = t_.manifest().steps[s].uses;
      const auto it = std::ranges::find_if(uses, [&](const interfaces::StepUse& u) {
        return u.object >= 0 && size_t(u.object) < t_.objects() && is_cold(t_.object(u.object));
      });
      if (it != uses.end()) out[t_.object(it->object).owner.index].push_back(s);
    }
    return out;
  }

  void move(int layer, ObjectLocation to) {
    for (int id : t_.facts.experts.at(layer))
      if (is_cold(t_.object(id))) d_->place(id, to);
  }

  flyx_cold_split costs_of(int layer, const StepWorkEstimate& w) const {
    const ResourceObject& group = t_.object(t_.facts.experts.at(layer).front());
    return speeds_.cold_split_costs(double(group.bytes) / double(std::max<uint32_t>(group.expert_count, 1)),
                                    w.moe_flops_per_route, w.moe_hidden);
  }

  void state_split(int layer, const flyx_cold_split& costs) {
    auto& stated = d_->walk.cold_splits;
    if (size_t(layer) >= stated.size()) stated.resize(size_t(layer) + 1);
    stated[size_t(layer)] = costs;
  }

  void split_if_faster(int layer, const std::vector<size_t>& steps) {
    const auto price = [&](int rows) {
      double ms = 0.0;
      for (size_t s : steps) ms += price_round_step(round_model(t_, *d_, cached_), s, rows, t_.problem.bucket_end);
      return ms;
    };
    const int rows = t_.problem.rows;
    const double gpu_one = price(1), gpu_round = rows > 1 ? price(rows) : gpu_one;
    const std::vector<flyx_cold_split> stated = d_->walk.cold_splits;
    state_split(layer, costs_of(layer, t_.facts.layer_work.at(layer)));
    move(layer, ObjectLocation::host_compute);
    if (price(1) < gpu_one && (rows == 1 || price(rows) <= gpu_round * 1.02)) return;
    move(layer, ObjectLocation::host_read);
    d_->walk.cold_splits = stated;
  }

  // A cached layer hands off whole misses while retaining the GPU addresses of its experts.
  // Skip the mailbox if even a full set of distinct misses cannot benefit.
  void hand_off_cache_misses(int layer, int top_k) {
    constexpr uint32_t need = FLYX_COLD_CAP_GPU_MAPPED | FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_EXACT;
    if (size_t(layer) >= speeds_.cold_layer_caps.size()) return;
    if ((speeds_.cold_layer_caps[size_t(layer)] & (need | FLYX_COLD_CAP_CPU_GATE_UP)) != need) return;
    // Price the step that actually reads this bank. A drafter's experts have no target layer step.
    const int id = t_.facts.experts.at(layer).front();
    const int step = t_.facts.index->timeline()[size_t(id)].first_use();
    if (step < 0 || !t_.runs_step(size_t(step)) || t_.object(id).expert_count != 1) return;
    const auto& work = t_.facts.step_work[size_t(step)];
    if (work.moe_flops_per_route <= 0.0) return;
    const flyx_cold_split costs = costs_of(layer, work);
    const int jobs = std::min(top_k, interfaces::kHybridMaxJobs);
    if (cold_split::choose_cache(costs, 1, top_k, top_k, nullptr, jobs).priced)
      state_split(layer, costs);
  }

  const DecodeTask& t_;
  DecodeDraft* d_;
  const HardwareSpeeds& speeds_;
  const bool forced_;  // the user's choice (WorkBatch::force_host_compute)
  std::vector<int> cached_;
};

}  // namespace

void place_cold_experts(const DecodeTask& t, DecodeDraft* d) {
  const HardwareSpeeds* sp = t.problem.req.speeds;
  if (!sp) return;
  const bool automatic =
      t.work().allow_host_compute && sp->cpu_cold_bit_exact_with_gpu && sp->cpu_cold_bytes_per_ms > 0.0;
  if (automatic || t.work().force_host_compute) ColdSplits(t, d).place();
}

}  // namespace flyx::plan
