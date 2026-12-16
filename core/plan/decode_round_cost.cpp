// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/decode_round_cost.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "core/interfaces/op_sizing.h"
#include "core/plan/pageable_stage.h"

namespace flyx::plan {

namespace {

using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::StepKind;

struct LayerExperts {
  int total = 0;            // routed experts the layer's groups hold
  double prior_sum = 0.0;   // the model's routing prior over them (0: none)
};

bool is_dense(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::embed_weights || k == ObjectKind::head_weights;
}

}  // namespace

DecodeRoundPrice price_decode_round(const DecodeRoundModel& model, int rows, int64_t ctx) {
  DecodeRoundPrice out;
  if (!model.manifest || !model.estimate || !model.speeds || !model.speeds->valid()) return out;
  const ResourceManifest& m = *model.manifest;
  const HardwareSpeeds& sp = *model.speeds;
  const WalkPlan* wp = model.walk;
  const int r = std::max(rows, 1);
  const int64_t c = std::max<int64_t>(ctx, 1);

  std::unordered_map<int, LayerExperts> layers;
  for (const ResourceObject& o : m.objects) {
    if (o.kind != ObjectKind::expert_group || o.owner.kind != OwnerKind::layer) continue;
    LayerExperts& le = layers[o.owner.index];
    le.total += o.expert_count > 0 ? int(o.expert_count) : 1;
    if (o.prior_heat > 0.0) le.prior_sum += o.prior_heat;
  }
  // A group's share of its layer's routes: measured heat, else the model's prior, else its experts' count (the
  // planner's share_of).
  const auto share_of = [&](const ResourceObject& o) -> double {
    const int p = o.owner.index;
    const auto it = layers.find(p);
    const int tot = it != layers.end() ? std::max(it->second.total, 1) : 1;
    const int cnt = o.expert_count > 0 ? int(o.expert_count) : 1;
    if (model.heat && model.heat->has_signal(p)) return model.heat->heat_share(p, int(o.expert_first), cnt, tot);
    if (it != layers.end() && it->second.prior_sum > 0.0) return std::max(0.0, o.prior_heat) / it->second.prior_sum;
    return double(cnt) / double(tot);
  };
  const auto keep_of = [&](size_t id) { return wp && id < wp->keep.size() ? wp->keep[id] : Keep::resident; };
  const auto on_cpu = [&](size_t id) {
    return model.locations && id < model.locations->size() && (*model.locations)[id] == ObjectLocation::host_compute;
  };
  const double hbm_rate = std::max(sp.gpu_hbm_bytes_per_ms, 1.0);
  const double gemm_rate = std::max(sp.effective_flops_per_ms(r), 1.0);
  const double stage_rate =
      sp.stage_bytes_per_ms > 0.0
          ? sp.stage_bytes_per_ms
          : (sp.decode_copy_bytes_per_ms > 0.0 ? sp.decode_copy_bytes_per_ms
                                               : HardwareSpeeds::conservative_defaults().stage_bytes_per_ms);

  double total = 0.0, gpu_only = 0.0;
  for (size_t s = 0; s < m.steps.size(); ++s) {
    const interfaces::ResourceStep& st = m.steps[s];
    if (st.kind != StepKind::layer && st.kind != StepKind::embed && st.kind != StepKind::head) continue;
    StepWorkEstimate w = model.estimate(m, int(s), r, c);
    const int top_k = std::max(w.moe_top_k, 1);
    const double fpr = w.moe_flops_per_route;

    // Routed experts: the estimate counts the uniform touch share of every group; the round reads each group's
    // distinct touched bytes by its share, wherever the group lives.
    double moe_uses = 0.0, hot_b = 0.0, cold_cpu_b = 0.0, cold_cpu_experts = 0.0, pinned_b = 0.0;
    double share_sum = 0.0, cold_cpu_share = 0.0, staged_ms = 0.0;
    int cpu_layer = -1;
    double dense_host_b = 0.0, kv_uses = 0.0, kv_host_pinned = 0.0, kv_host_pageable = 0.0;
    for (const auto& u : st.uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      const size_t id = size_t(u.object);
      const ResourceObject& o = m.objects[id];
      const Keep keep = keep_of(id);
      if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer) {
        const double full_b = double(u.bytes > 0 ? u.bytes : o.bytes);
        moe_uses += double(u.bytes);
        const int ec = std::max<int>(int(o.expert_count), 1);
        const double sh = std::clamp(share_of(o), 0.0, 1.0);
        const double p_row = std::clamp(double(top_k) * sh / double(ec), 0.0, 1.0);
        const double q = 1.0 - std::pow(1.0 - p_row, double(r));
        const double distinct = full_b * q;
        share_sum += sh;
        out.expert_bytes += distinct;
        if (on_cpu(id)) {
          cold_cpu_b += distinct;
          cold_cpu_experts += double(ec) * q;
          cold_cpu_share += sh;
          cpu_layer = o.owner.index;
          out.cold_expert_bytes += distinct;
        } else if (keep == Keep::host_read && wp && pageable_host_read(*wp, id)) {
          // A pageable group is copied whole once per round it is hit, then read from HBM with the hot ones.
          const double hit = 1.0 - std::pow(1.0 - sh, double(r) * double(top_k));
          const double copy_ms = sp.pcie_transfer_ms(o.bytes, /*host_to_device=*/true, /*pinned=*/false);
          staged_ms += hit * (copy_ms + kExpertPageableLaunchMs);
          hot_b += distinct;
          out.cold_expert_bytes += distinct;
        } else if (keep == Keep::host_read) {
          pinned_b += distinct;
          out.cold_expert_bytes += distinct;
        } else {
          hot_b += distinct;
        }
      } else if (is_dense(o.kind) && keep == Keep::host_read) {
        dense_host_b += double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
        const double b = double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
        kv_uses += b;
        if (keep == Keep::host_read) {
          if (wp && id < wp->host_tier.size() && wp->host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE))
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

    double step_ms = staged_ms, extra_ms = staged_ms;
    if (w.moe_n_experts > 0 && moe_uses > 0.0) {
      const double uniform =
          moe_uses * interfaces::op_sizing::expected_expert_touch_share(r, w.moe_top_k, w.moe_n_experts);
      w.weight_read_bytes = std::max(0.0, w.weight_read_bytes - uniform) + hot_b;
    }
    w.weight_read_bytes = std::max(0.0, w.weight_read_bytes - dense_host_b);
    if (cold_cpu_b > 0.0 && cold_cpu_experts > 0.0) {
      const double cold_frac = share_sum > 0.0 ? std::clamp(cold_cpu_share / share_sum, 0.0, 1.0) : 0.0;
      const double cold_routes = double(r) * double(top_k) * cold_frac;
      const double cold_flops = cold_routes * fpr;
      const double hot_gpu_ms =
          std::max(hot_b / hbm_rate, double(r) * double(top_k) * (1.0 - cold_frac) * fpr / gemm_rate);
      flyx_cold_split policy{};
      if (wp && cpu_layer >= 0 && size_t(cpu_layer) < wp->cold_splits.size())
        policy = wp->cold_splits[size_t(cpu_layer)];
      if (!policy.gpu_read_ns) policy = sp.cold_split_costs(cold_cpu_b / cold_cpu_experts, fpr, w.moe_hidden);
      const double mixed = HardwareSpeeds::expected_split_ms(policy, r, top_k, cold_cpu_experts, cold_routes, hot_gpu_ms);
      // The split's expected time already holds the hot GPU experts beside the CPU branch: only what it adds past
      // them is the cold experts' (the planner's split_extra_ms); without a split policy the roofline takes them.
      if (std::isfinite(mixed)) {
        const double add = std::max(0.0, mixed - hot_gpu_ms);
        step_ms += add;
        extra_ms += add;
      } else {
        w.cold_weight_bytes += cold_cpu_b;
      }
      w.cold_flops += cold_flops;
      w.compute_flops = std::max(w.attn_flops, w.compute_flops - cold_flops);
      w.row_handoff_bytes +=
          w.moe_hidden > 0 ? 2.0 * std::min(double(r), cold_routes) * double(w.moe_hidden) * 2.0 : 4096.0;
    }
    const double compute_ms = sp.price_step_compute_ms(w, r);
    step_ms += compute_ms;
    const double in_place_b = pinned_b + dense_host_b;
    if (in_place_b > 0.0) {
      const double experts = w.moe_expert_bytes_one > 0.0 ? in_place_b / w.moe_expert_bytes_one : 1.0;
      const ColdMoeCost gc = sp.price_cold_moe_ms(r, /*hot_gpu_ms=*/0.0, in_place_b, /*cold_flops=*/0.0, experts,
                                                  /*row_handoff_bytes=*/0, /*allow_cpu_compute=*/false);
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
    total += step_ms;
    gpu_only += step_ms - extra_ms;
  }
  out.ms = total;
  out.cold_ms = std::max(0.0, total - gpu_only);
  out.ok = true;
  return out;
}

}  // namespace flyx::plan
