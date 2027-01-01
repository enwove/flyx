// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/decode_round_cost.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>
#include <unordered_set>

#include "core/interfaces/op_sizing.h"
#include "core/plan/pageable_stage.h"

namespace flyx::plan {

double expert_touch_probability(double share, int top_k, int rows) {
  const double p = std::clamp(double(top_k) * share, 0.0, 1.0);
  return 1.0 - std::pow(1.0 - p, double(rows));
}

namespace {

using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::StepKind;

bool is_dense(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::embed_weights || k == ObjectKind::head_weights;
}

// The manifest's routed-expert groups as the rounds route to them: a group's share of its layer's routes, and whether
// a live expert cache serves its layer.
class RoutedShares {
 public:
  explicit RoutedShares(const DecodeRoundModel& model) : model_(model), shares_(*model.manifest, model.heat) {}
  int total(int layer) const { return shares_.total(layer); }
  double share(const ResourceObject& o) const { return shares_.share(o); }
  // A layer whose rounds bring the experts they route to onto the device (cache_layers), with neither heat nor a prior
  // to say which: its routed experts read from device memory.
  bool cache_serves(const ResourceObject& o) const {
    const int p = o.owner.index;
    return model_.cache_layers && !(model_.heat && model_.heat->has_signal(p)) && !shares_.has_prior(p) &&
           std::find(model_.cache_layers->begin(), model_.cache_layers->end(), p) != model_.cache_layers->end();
  }

 private:
  const DecodeRoundModel& model_;
  ExpertGroupShares shares_;
};

// One MoE call's reads of its layer's routed experts, group by group, by where the placement keeps each.
struct RoutedReads {
  double hot_b = 0.0;           // from device memory: held, served by the expert cache, or staged first
  double pinned_b = 0.0;        // read in place from pinned host memory
  double pinned_experts = 0.0;  // ... the experts those are
  double staged_ms = 0.0;       // pageable groups: each copied whole, with its staging launch, in a call that hits it
  double cpu_b = 0.0;           // run on the CPU (ObjectLocation::host_compute)
  double cpu_experts = 0.0;
  double cpu_share = 0.0;
  int cpu_layer = -1;
  double share_sum = 0.0;
};

// What a group adds to a call of `rows` rows, each routing to top_k of the layer's experts: a group whose share of the
// routes is s is touched by a row with p = top_k s / experts and by the call with 1 - (1 - p)^rows, so only its
// distinct touched bytes (returned) are read.  `cold`: those are off the device.
double add_routed_group(RoutedReads& rr, const DecodeRoundModel& model, const RoutedShares& shares,
                        const ResourceObject& o, double full_b, int rows, int top_k, bool* cold) {
  const size_t id = size_t(o.id);
  const WalkPlan* wp = model.walk;
  const Keep keep = wp && id < wp->keep.size() ? wp->keep[id] : Keep::resident;
  const bool on_cpu =
      model.locations && id < model.locations->size() && (*model.locations)[id] == ObjectLocation::host_compute;
  const int ec = std::max<int>(int(o.expert_count), 1);
  const double sh = std::clamp(shares.share(o), 0.0, 1.0);
  const double q = expert_touch_probability(sh / double(ec), top_k, rows);
  const double distinct = full_b * q;
  rr.share_sum += sh;
  *cold = false;
  if (shares.cache_serves(o)) {
    rr.hot_b += distinct;
  } else if (on_cpu) {
    rr.cpu_b += distinct;
    rr.cpu_experts += double(ec) * q;
    rr.cpu_share += sh;
    rr.cpu_layer = o.owner.index;
    *cold = true;
  } else if (keep == Keep::host_read && wp && pageable_host_read(*wp, id)) {
    // A pageable group is copied whole once per call it is hit, then read from HBM with the hot ones.
    const double hit = group_touch_probability(sh, top_k, rows);
    const double copy_ms = model.speeds->pcie_transfer_ms(o.bytes, /*host_to_device=*/true, /*pinned=*/false);
    rr.staged_ms += hit * (copy_ms + kExpertPageableLaunchMs);
    rr.hot_b += distinct;
    *cold = true;
  } else if (keep == Keep::host_read) {
    rr.pinned_b += distinct;
    rr.pinned_experts += double(ec) * q;
    *cold = true;
  } else {
    rr.hot_b += distinct;
  }
  return distinct;
}

}  // namespace

ExpertGroupShares::ExpertGroupShares(const interfaces::ResourceManifest& manifest, const ExpertHeatTable* heat)
    : heat_(heat) {
  for (const ResourceObject& o : manifest.objects) {
    if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer) continue;
    Layer& l = layers_[o.owner.index];
    l.total += o.expert_count > 0 ? int(o.expert_count) : 1;
    if (o.prior_heat > 0.0) l.prior_sum += o.prior_heat;
  }
}

int ExpertGroupShares::total(int layer) const {
  const auto it = layers_.find(layer);
  return it != layers_.end() ? it->second.total : 0;
}

bool ExpertGroupShares::has_prior(int layer) const {
  const auto it = layers_.find(layer);
  return it != layers_.end() && it->second.prior_sum > 0.0;
}

double ExpertGroupShares::share(const ResourceObject& o) const {
  const int p = o.owner.index;
  const auto it = layers_.find(p);
  const int tot = it != layers_.end() ? std::max(it->second.total, 1) : 1;
  const int cnt = o.expert_count > 0 ? int(o.expert_count) : 1;
  if (heat_ && heat_->has_signal(p)) return heat_->heat_share(p, int(o.expert_first), cnt, tot);
  if (it != layers_.end() && it->second.prior_sum > 0.0) return std::max(0.0, o.prior_heat) / it->second.prior_sum;
  return double(cnt) / double(tot);
}

int tree_routed_top_k(const interfaces::ModuleNode* tree, int physical_layer) {
  if (!tree || physical_layer < 0) return 0;
  // A MoE node's children are its experts: no other MoE below it.
  if (tree->kind == interfaces::ModuleKind::moe)
    return tree->physical_layer == physical_layer ? std::max(tree->dims.top_k, 0) : 0;
  for (const interfaces::ModuleNode& child : tree->children)
    if (const int k = tree_routed_top_k(&child, physical_layer); k > 0) return k;
  return 0;
}

DecodeRoundPrice price_decode_round(const DecodeRoundModel& model, int rows, int64_t ctx) {
  DecodeRoundPrice out;
  if (!model.manifest || !model.estimate || !model.speeds || !model.speeds->valid()) return out;
  const ResourceManifest& m = *model.manifest;
  const HardwareSpeeds& sp = *model.speeds;
  const WalkPlan* wp = model.walk;
  const int r = std::max(rows, 1);
  const int64_t c = std::max<int64_t>(ctx, 1);

  const RoutedShares shares(model);
  const auto keep_of = [&](size_t id) { return wp && id < wp->keep.size() ? wp->keep[id] : Keep::resident; };
  const auto on_cpu = [&](size_t id) {
    return model.locations && id < model.locations->size() && (*model.locations)[id] == ObjectLocation::host_compute;
  };
  const auto cpu_fit = [&](const ResourceObject& o) -> const DenseCpuFit* {
    if (!model.dense_cpu || o.owner.kind != OwnerKind::layer) return nullptr;
    for (const DenseCpuFit& f : *model.dense_cpu)
      if (f.physical_layer == o.owner.index) return &f;
    return nullptr;
  };
  const double hbm_rate = std::max(sp.gpu_hbm_bytes_per_ms, 1.0);
  const double gemm_rate = std::max(sp.effective_flops_per_ms(r), 1.0);
  const double stage_rate = sp.staging_bytes_per_ms();

  // The dense layers the decode dense ring carries or the CPU runs the MLP of: such a round captures segmented CUDA
  // graphs, cut where the ring turns and around eager CPU MLPs (paying per-segment launch overhead unless pageable
  // cold-expert staging disables graphs altogether), its copies beside its steps (dense_offload.h dense_ring_round).
  const DenseRates dense_rates = DenseRates::of(sp);
  std::vector<DenseRingPiece> ring;
  const std::unordered_map<int, RingSlots::Parts> ring_parts =
      wp ? decode_ring_parts(m, *wp, model.dense_cpu ? *model.dense_cpu : std::vector<DenseCpuFit>{})
         : std::unordered_map<int, RingSlots::Parts>{};
  int held = -1;  // the last layer read, which the ring's slots hold until another takes them
  bool off_gpu = false;
  int launched_steps = 0;
  bool any_pageable_stage = false;

  double total = 0.0, gpu_only = 0.0;
  for (size_t s = 0; s < m.steps.size(); ++s) {
    const interfaces::ResourceStep& st = m.steps[s];
    if (st.kind != StepKind::layer && st.kind != StepKind::embed && st.kind != StepKind::head) continue;
    StepWorkEstimate w = model.estimate(m, int(s), r, c);
    const int top_k = std::max(w.moe_top_k, 1);
    const double fpr = w.moe_flops_per_route;
    const double gemm_row_flops = std::max(0.0, w.compute_flops - w.attn_flops) / double(r);

    // Routed experts: the estimate counts the uniform touch share of every group; the round reads each group's
    // distinct touched bytes by its share, wherever the group lives.
    double moe_uses = 0.0;
    RoutedReads rr;
    double dense_host_b = 0.0, kv_uses = 0.0, kv_host_pinned = 0.0, kv_host_pageable = 0.0;
    std::vector<const ResourceObject*> dense_off;  // streamed, or its MLP on the CPU
    double dense_layer_b = 0.0;                    // the step's dense layer weights, wherever they live
    for (const auto& u : st.uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      const size_t id = size_t(u.object);
      const ResourceObject& o = m.objects[id];
      const Keep keep = keep_of(id);
      if (o.kind == ObjectKind::dense_weights) dense_layer_b += double(o.bytes);
      if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer) {
        moe_uses += double(u.bytes);
        bool cold = false;
        const double distinct =
            add_routed_group(rr, model, shares, o, double(u.bytes > 0 ? u.bytes : o.bytes), r, top_k, &cold);
        out.expert_bytes += distinct;
        if (cold) out.cold_expert_bytes += distinct;
      } else if (o.kind == ObjectKind::dense_weights && (keep == Keep::streamed || (on_cpu(id) && cpu_fit(o)))) {
        dense_off.push_back(&o);
      } else if (is_dense(o.kind) && keep == Keep::host_read) {
        dense_host_b += double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
        const double b = double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
        kv_uses += b;
        if (keep == Keep::host_read) {
          if (wp && host_copy_pageable(*wp, id))
            kv_host_pageable += b;
          else
            kv_host_pinned += b;
        }
      }
    }

    // The K/V the step's attention reads (the estimate's: context, window and native selection), split by where its
    // planes live.
    out.kv_read_bytes += w.kv_read_bytes;
    double kv_pinned_b = 0.0, kv_pageable_b = 0.0;
    if (kv_uses > 0.0) {
      kv_pinned_b = w.kv_read_bytes * (kv_host_pinned / kv_uses);
      kv_pageable_b = w.kv_read_bytes * (kv_host_pageable / kv_uses);
    }
    w.kv_read_bytes = std::max(0.0, w.kv_read_bytes - kv_pinned_b - kv_pageable_b);

    double step_ms = rr.staged_ms, extra_ms = rr.staged_ms;
    if (w.moe_n_experts > 0 && moe_uses > 0.0) {
      const double uniform =
          moe_uses * interfaces::op_sizing::expected_expert_touch_share(r, w.moe_top_k, w.moe_n_experts);
      w.weight_read_bytes = std::max(0.0, w.weight_read_bytes - uniform) + rr.hot_b;
    }
    w.weight_read_bytes = std::max(0.0, w.weight_read_bytes - dense_host_b);
    if (rr.cpu_b > 0.0 && rr.cpu_experts > 0.0) {
      const double cold_frac = rr.share_sum > 0.0 ? std::clamp(rr.cpu_share / rr.share_sum, 0.0, 1.0) : 0.0;
      const double cold_routes = double(r) * double(top_k) * cold_frac;
      const double cold_flops = cold_routes * fpr;
      const double hot_gpu_ms =
          std::max(rr.hot_b / hbm_rate, double(r) * double(top_k) * (1.0 - cold_frac) * fpr / gemm_rate);
      flyx_cold_split policy{};
      if (wp && rr.cpu_layer >= 0 && size_t(rr.cpu_layer) < wp->cold_splits.size())
        policy = wp->cold_splits[size_t(rr.cpu_layer)];
      if (!policy.gpu_read_ns) policy = sp.cold_split_costs(rr.cpu_b / rr.cpu_experts, fpr, w.moe_hidden);
      const double mixed = HardwareSpeeds::expected_split_ms(policy, r, top_k, rr.cpu_experts, cold_routes, hot_gpu_ms);
      // The split's expected time already holds the hot GPU experts beside the CPU branch: only what it adds past
      // them is the cold experts' (the planner's split_extra_ms); without a split policy the roofline takes them.
      if (std::isfinite(mixed)) {
        const double add = std::max(0.0, mixed - hot_gpu_ms);
        step_ms += add;
        extra_ms += add;
      } else {
        w.cold_weight_bytes += rr.cpu_b;
      }
      w.cold_flops += cold_flops;
      w.compute_flops = std::max(w.attn_flops, w.compute_flops - cold_flops);
      w.row_handoff_bytes +=
          w.moe_hidden > 0 ? 2.0 * std::min(double(r), cold_routes) * double(w.moe_hidden) * 2.0 : 4096.0;
    }
    double copy_ms = 0.0, cpu_mlp_ms = 0.0;
    for (const ResourceObject* o : dense_off) {
      const size_t id = size_t(o->id);
      const bool streamed = keep_of(id) == Keep::streamed;
      DenseOffloadObject d;
      d.id = o->id;
      d.bytes = o->bytes;
      d.flops_per_row = dense_layer_b > 0.0 ? gemm_row_flops * double(o->bytes) / dense_layer_b : 0.0;
      d.pageable = wp && host_copy_pageable(*wp, id);
      if (!streamed) d.cpu = *cpu_fit(*o);
      const DensePathPrice p = price_dense_paths(d, r, sp, dense_rates);
      if (!streamed) {  // its bytes and FLOPs leave the GPU's; a streamed layer is read from device memory
        step_ms += p.cpu_ms;
        extra_ms += std::max(0.0, p.cpu_ms - p.gpu_ms);
        w.weight_read_bytes = std::max(0.0, w.weight_read_bytes - double(d.bytes));
        w.compute_flops = std::max(w.attn_flops, w.compute_flops - double(r) * d.flops_per_row);
      }
      if (o->id != held) copy_ms = streamed ? p.streamed_copy_ms() : p.rest_dma_ms;
      if (!streamed) cpu_mlp_ms = p.cpu_mlp_ms;
      held = o->id;
      off_gpu = true;
    }
    if (rr.staged_ms > 0.0) any_pageable_stage = true;
    const double compute_ms = sp.price_step_compute_ms(w, r);
    step_ms += compute_ms;
    if (dense_host_b > 0.0) {
      const double add = dense_host_b / dense_rates.mapped_bytes_per_ms;
      step_ms += add;
      extra_ms += add;
    }
    if (rr.pinned_b > 0.0) {
      const ColdMoeCost gc = sp.price_cold_moe_ms(r, /*hot_gpu_ms=*/0.0, rr.pinned_b, /*cold_flops=*/0.0,
                                                  rr.pinned_experts, /*row_handoff_bytes=*/0,
                                                  /*allow_cpu_compute=*/false);
      const double add = std::min(gc.gpu_mapped_ms, gc.gpu_gather_ms);
      step_ms += add;
      extra_ms += add;
    }
    if (kv_pinned_b + kv_pageable_b > 0.0) {
      double add = sp.price_host_read_ms(uint64_t(std::llround(kv_pinned_b + kv_pageable_b)));
      if (kv_pageable_b > 0.0) add += kv_pageable_b / stage_rate + kKvHostGatherCallbackMs;
      step_ms += add;
      extra_ms += add;
    }
    ++launched_steps;
    total += step_ms;
    gpu_only += step_ms - extra_ms;
    const bool holds_link = dense_host_b + rr.pinned_b > 0.0;
    if (dense_off.empty()) {
      ring.push_back({.serial_ms = step_ms, .holds_link = holds_link});
    } else {
      const auto it = ring_parts.find(held);
      add_ring_layer(&ring, it == ring_parts.end() ? RingSlots::Parts{} : it->second, copy_ms, step_ms, cpu_mlp_ms,
                     holds_link);
    }
  }
  const bool no_own_graphs = any_pageable_stage || (wp && wp->disable_own_graphs);
  const double ungraphed_ms = double(launched_steps) * sp.gpu_launch_overhead_ms;
  if (off_gpu) {
    const DenseRingRound round = dense_ring_round(ring);
    total += std::max(0.0, round.ms - total) +
             (no_own_graphs ? ungraphed_ms : double(round.cuts) * 2.0 * sp.gpu_launch_overhead_ms);
  } else if (wp && wp->disable_own_graphs) {
    total += ungraphed_ms;
  }
  out.ms = total;
  out.cold_ms = std::max(0.0, total - gpu_only);
  out.ok = true;
  return out;
}

DrafterReadPrice price_drafter_reads(const DecodeRoundModel& model) {
  DrafterReadPrice out;
  const ResourceManifest& m = *model.manifest;
  const HardwareSpeeds& sp = *model.speeds;
  const WalkPlan* wp = model.walk;
  const double hbm_rate = sp.gpu_hbm_bytes_per_ms;
  const double mapped_rate = DenseRates::of(sp).mapped_bytes_per_ms;
  std::unordered_set<int> target_layers;  // the layers a layer step reads
  for (const interfaces::ResourceStep& st : m.steps)
    if (st.kind == StepKind::layer) target_layers.insert(st.physical_layer);
  const auto own_expert = [&](const ResourceObject& o) {
    return o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer &&
           !target_layers.count(o.owner.index);
  };

  // A drafter's own routed experts, layer by layer: what one draft step reads of the groups its draft round reads.
  std::map<int, std::vector<const interfaces::StepUse*>> own;
  int step_rows = 1;
  for (const interfaces::ResourceStep& st : m.steps) {
    if (st.kind != StepKind::drafter_round) continue;
    step_rows = std::max(st.rows, 1);
    for (const auto& u : st.uses)
      if (u.object >= 0 && size_t(u.object) < m.objects.size() && own_expert(m.objects[size_t(u.object)]))
        own[m.objects[size_t(u.object)].owner.index].push_back(&u);
  }
  const RoutedShares shares(model);
  for (const auto& [layer, uses] : own) {
    const int top_k = tree_routed_top_k(model.tree, layer);
    if (top_k <= 0) continue;  // no MoE node states the layer's routes
    RoutedReads rr;
    for (const interfaces::StepUse* u : uses) {
      const ResourceObject& o = m.objects[size_t(u->object)];
      bool cold = false;
      (void)add_routed_group(rr, model, shares, o, double(u->bytes > 0 ? u->bytes : o.bytes), step_rows, top_k, &cold);
      out.bytes += double(o.bytes);
    }
    // The CPU runs no drafter's experts: any it was given are read in place as pinned ones.
    double ms = rr.hot_b / hbm_rate + rr.staged_ms;
    const double in_place_b = rr.pinned_b + rr.cpu_b;
    if (in_place_b > 0.0) {
      const ColdMoeCost gc = sp.price_cold_moe_ms(step_rows, /*hot_gpu_ms=*/0.0, in_place_b, /*cold_flops=*/0.0,
                                                  std::max(rr.pinned_experts + rr.cpu_experts, 1.0),
                                                  /*row_handoff_bytes=*/0, /*allow_cpu_compute=*/false);
      ms += std::min(gc.gpu_mapped_ms, gc.gpu_gather_ms);
    }
    out.experts_ms += ms;
  }

  for (const ResourceObject& o : m.objects) {
    if (o.bytes == 0) continue;
    out.own_experts = out.own_experts || own_expert(o);
    if (o.kind != ObjectKind::drafter_weights) continue;
    const size_t id = size_t(o.id);
    uint64_t read = o.bytes;
    for (const interfaces::ResourceStep& st : m.steps) {
      if (st.kind != StepKind::drafter_round) continue;
      for (const auto& u : st.uses)
        if (u.object == o.id && u.read_in_place_bytes > 0 && u.read_in_place_bytes < read) read = u.read_in_place_bytes;
    }
    const Keep keep = wp && id < wp->keep.size() ? wp->keep[id] : Keep::resident;
    const bool pageable = wp && host_copy_pageable(*wp, id);
    double ms = double(read) / hbm_rate;
    if (keep == Keep::host_read)
      ms = pageable ? sp.pcie_transfer_ms(o.bytes, /*host_to_device=*/true, /*pinned=*/false)
                    : double(read) / mapped_rate;
    else if (keep == Keep::streamed)
      ms = sp.pcie_transfer_ms(o.bytes, /*host_to_device=*/true, /*pinned=*/!pageable);
    out.bytes += double(o.bytes);
    out.draft_ms += ms;
    out.draft_hbm_ms += double(read) / hbm_rate;
    if (o.read_by_context) out.context_ms += ms;
    if (o.context_may_wait) out.waiting_ms += ms;
  }
  return out;
}

}  // namespace flyx::plan
