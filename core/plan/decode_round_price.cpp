// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What one steady round costs on a finished layout: every step's GPU work, what it reads from host memory by the way it
// reads it, the CPU's part, and the decode dense ring's stalls and graph cuts.
#include <algorithm>
#include <cmath>
#include <map>
#include <optional>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/decode_layout.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/pageable_stage.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/request_walk.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceObject;

namespace {

// A shared cache can replace its initial experts on every round. Price its capacity by the
// same marginal hits as the placement, independently of the names retained at the last switch.
// Equal-size slots trade between layers. The unfilled part of each curve is the expected
// number of misses per round, including repeated visits and the sequential drafter steps.
std::vector<std::optional<uint64_t>> cache_reads(const DecodeTask& t, const DecodeDraft& d) {
  if (d.caches.empty() || t.facts.cache_gains.empty()) return {};
  struct Slot {
    double gain;
    int id;
  };
  struct Pool {
    std::vector<Slot> slots;
    size_t held = 0;
  };
  std::map<uint64_t, Pool> pools;
  std::vector<std::optional<uint64_t>> reads(t.objects());
  for (const auto& [layer, gains] : t.facts.cache_gains) {
    if (!d.caches.contains(layer)) continue;
    const auto& ids = t.facts.experts.at(layer);
    Pool& pool = pools[t.object(ids.front()).bytes];
    for (size_t i = 0; i < ids.size(); ++i) {
      pool.held += d.resident(ids[i]);
      pool.slots.push_back({gains[i], ids[i]});
      reads[size_t(ids[i])] = 0;
    }
  }
  for (auto& [bytes, pool] : pools) {
    const auto first = pool.slots.begin() + pool.held;
    std::nth_element(pool.slots.begin(), first, pool.slots.end(),
                     [](const Slot& a, const Slot& b) { return a.gain > b.gain; });
    for (auto it = first; it != pool.slots.end(); ++it) {
      const int layer = t.object(it->id).owner.index;
      reads[size_t(it->id)] = uint64_t(std::llround(double(bytes) * it->gain / t.facts.visits_of(layer)));
    }
  }
  return reads;
}

class RoundPrice {
 public:
  RoundPrice(const DecodeTask& t, const DecodeDraft& d, const WalkResult& walked)
      : t_(t), d_(d), walked_(walked), speeds_(*t.problem.req.speeds), rates_(DenseRates::of(speeds_)) {}

  LayoutRoundPrice price() const {
    LayoutRoundPrice result;
    double& sum = result.total_ms;
    std::vector<DenseRingPiece> pieces(t_.manifest().steps.size());
    for (size_t s = 0; s < pieces.size(); ++s) {
      if (!t_.runs_step(s)) continue;
      const double before = sum;
      pieces[s].holds_link = add_step(s, &sum, &result.cached_miss_ms);
      pieces[s].serial_ms = sum - before;
    }
    add_dense_ring(std::move(pieces), &sum);
    add_kv_fetch(&sum);
    return result;
  }

 private:
  // Bytes a step reads from host memory, by the way they are read.
  struct HostReads {
    uint64_t cpu_experts = 0;     // computed where they lie
    uint64_t dense = 0;           // dense layers and the head, at the round GEMV's own measured rate
    uint64_t weights = 0;         // every other weight in place
    uint64_t cached_experts = 0;  // the part of weights read for a cache miss
    uint64_t kv_pinned = 0;
    uint64_t kv_pageable = 0;    // staged first
    bool any_kv_pageable = false;
    double cpu_share = 0.0;      // the CPU's part of the step's routes
    double routed_share = 0.0;   // all of them
  };

  // The draft steps of a round past the first, on average.  A drafter that drafts a step at a time (an MTP) runs
  // draft_steps in a round that drafts, in draft_share of the rounds.  The drafters' round step prices its first beside
  // the other drafters' passes; each further one reads its parts again, and the target's head where it picks its drafts
  // through it (ResourceObject::draft_step_bytes), from where the layout keeps them, and the K/V it attends over that
  // the backend keeps in the sequence (ResourceStep::draft_step_kv_bytes).
  double further_draft_steps(const interfaces::ResourceStep& step) const {
    if (step.kind != interfaces::StepKind::drafter_round) return 0.0;
    return std::max(0.0, t_.work().draft_share * double(t_.work().draft_steps) - 1.0);
  }

  // What the round reads of `o`, off the device, for one use of it.
  uint64_t bytes_read(const ResourceObject& o, const interfaces::StepUse& u, uint64_t further) const {
    // Native indexers already describe each plane's traffic for the whole decode bucket.  Pricing just the first
    // position would undercharge host reads until the next solve.
    const uint64_t b = (u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes) + further;
    const bool routed = o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer;
    const int experts = routed ? t_.facts.shares->total(o.owner.index) : 0;
    if (t_.facts.has_heat && experts > 0) {
      const double uniform = double(std::max<uint32_t>(o.expert_count, 1)) / double(experts);
      if (uniform > 0.0)
        return std::min<uint64_t>(u.bytes,
                                  uint64_t(std::llround(double(b) * (t_.facts.route_share(o) / uniform))));
    } else if (t_.variant.kv_indexed && o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit &&
               t_.facts.strata_visits.count(o.owner.index) != 0 && t_.work().kv_indexer.has_value()) {
      const double per_token = double(o.bytes) / double(t_.problem.capacity);
      return std::min<uint64_t>(o.bytes, uint64_t(std::llround(double(t_.problem.selected_tokens) * per_token *
                                                               double(t_.problem.rows))));
    }
    return b;
  }

  // Adds step `s`'s time to *sum; whether it holds the link.
  bool add_step(size_t s, double* sum, double* cached_miss_ms) const {
    const interfaces::ResourceStep& step = t_.manifest().steps[s];
    const int rows = t_.problem.rows;
    StepWorkEstimate w = t_.facts.step_work[s];
    HostReads reads;
    std::vector<int> cpu_dense;
    const double further_steps = further_draft_steps(step);
    w.kv_read_bytes += further_steps * double(step.draft_step_kv_bytes);
    for (const auto& u : step.uses) {
      if (u.object < 0 || size_t(u.object) >= t_.objects()) continue;
      const ResourceObject& o = t_.object(u.object);
      const uint64_t further = further_steps > 0.0 && o.draft_step_bytes > 0
                                   ? uint64_t(std::llround(further_steps * double(o.draft_step_bytes)))
                                   : 0;
      w.weight_read_bytes += double(further);
      const double share = t_.facts.route_share(o);
      reads.routed_share += share;
      if (!cache_reads_.empty() && cache_reads_[size_t(o.id)]) {
        const uint64_t bytes = *cache_reads_[size_t(o.id)];
        reads.weights += bytes;
        reads.cached_experts += bytes;
        continue;
      }
      if (!d_.host_read(o.id)) continue;
      const bool on_cpu = d_.on_cpu(o.id);
      if (on_cpu && d_.cpu_dense.count(o.id) != 0) {
        cpu_dense.push_back(o.id);
        continue;
      }
      const uint64_t bytes = bytes_read(o, u, further);
      if (on_cpu) {
        reads.cpu_experts += bytes;
        reads.cpu_share += share;
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
        (d_.pageable(o.id) ? reads.kv_pageable : reads.kv_pinned) += bytes;
        reads.any_kv_pageable = reads.any_kv_pageable || d_.pageable(o.id);
      } else if (o.kind == ObjectKind::expert_group && pageable_host_read(d_.walk, size_t(o.id))) {
        // A round copies a whole slab once per group it hits, then reads it from device memory: that work stays below,
        // and no in-place read is charged beside the copy.  The routes are taken as independent.
        const double hit = group_touch_probability(share, std::max(w.moe_top_k, 1), rows);
        *sum += hit * (speeds_.pcie_transfer_ms(o.bytes, /*host_to_device=*/true, /*pinned=*/false) +
                       kExpertPageableLaunchMs);
      } else if (speeds_.dense_host_read_bytes_per_ms > 0.0 &&
                 (o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::head_weights)) {
        reads.dense += bytes;
      } else {
        reads.weights += bytes;
        // A layer can also read dense weights at this rate. A drafter can read several layers' experts in one step.
        if (o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer && d_.caches.count(o.owner.index))
          reads.cached_experts += bytes;
      }
    }
    for (int id : cpu_dense) {
      // One visit of T_cpu(R): the MLP on the CPU, the rest from the ring; its bytes and FLOPs leave the GPU's.
      const DenseOffloadObject& o = d_.cpu_dense.at(id);
      *sum += price_dense_paths(o, rows, speeds_, rates_).cpu_ms / double(std::max(o.visits, 1));
      w.weight_read_bytes = std::max(0.0, w.weight_read_bytes - double(o.bytes));
      w.compute_flops = std::max(w.attn_flops, w.compute_flops - double(rows) * o.flops_per_row);
    }
    w.weight_read_bytes = std::max(0.0, w.weight_read_bytes - double(reads.cpu_experts + reads.weights + reads.dense));
    w.kv_read_bytes = std::max(0.0, w.kv_read_bytes - double(reads.kv_pinned + reads.kv_pageable));
    if (reads.cpu_experts > 0) add_cpu_experts(s, reads, &w, sum);
    *sum += speeds_.price_step_compute_ms(w, rows);
    if (reads.weights > 0) {
      const double experts = w.moe_expert_bytes_one > 0.0 ? double(reads.weights) / w.moe_expert_bytes_one : 1.0;
      const ColdMoeCost cold = speeds_.price_cold_moe_ms(rows, /*hot_gpu_ms=*/0.0, double(reads.weights),
                                                         /*cold_flops=*/0.0, experts, /*row_handoff_bytes=*/0,
                                                         /*allow_cpu_compute=*/false);
      const double miss_ms = std::min(cold.gpu_mapped_ms, cold.gpu_gather_ms);
      *sum += miss_ms;
      *cached_miss_ms += miss_ms * (double(reads.cached_experts) / double(reads.weights));
    }
    // The rate choose_dense_paths prices host_read with, so the solves with and without it compare alike.
    *sum += double(reads.dense) / rates_.mapped_bytes_per_ms;
    *sum += speeds_.price_host_read_ms(reads.kv_pinned + reads.kv_pageable);
    if (reads.kv_pageable > 0) *sum += double(reads.kv_pageable) / t_.problem.stage_bytes_per_ms;
    if (reads.any_kv_pageable) *sum += kKvHostGatherCallbackMs;
    return reads.dense > 0 || reads.weights > 0;
  }

  // The step's cold experts on the CPU leave the GPU's work.  An automatic split's quote already holds the GPU's reads
  // of the candidates it does not take and the CPU's branch beside them; a forced one is priced by the step's work.
  void add_cpu_experts(size_t s, const HostReads& reads, StepWorkEstimate* w, double* sum) const {
    if (const auto it = d_.split_ms.find(int(s)); it != d_.split_ms.end()) *sum += it->second;
    else w->cold_weight_bytes += double(reads.cpu_experts);
    const double rows = double(t_.problem.rows);
    const double part = reads.routed_share > 0.0 ? std::clamp(reads.cpu_share / reads.routed_share, 0.0, 1.0) : 0.0;
    const double routes = rows * double(std::max(w->moe_top_k, 1)) * part;
    const double flops = routes * w->moe_flops_per_route;
    w->cold_flops += flops;
    w->compute_flops = std::max(w->attn_flops, w->compute_flops - flops);
    w->row_handoff_bytes +=
        w->moe_hidden > 0 ? 2.0 * std::min(rows, routes) * double(w->moe_hidden) * 2.0 : 4096.0;
  }

  // The steps that read a layer the ring carries or run its MLP on the CPU, as the ring runs them: each copy shows
  // where it outlasts what runs beside it (dense_ring_round).  The round's graph is cut where the ring turns and around
  // each MLP on the CPU, a launch a segment, unless staging pageable experts, or the layout, leaves the round without
  // graphs altogether.
  void add_dense_ring(const std::vector<DenseRingPiece>& steps, double* sum) const {
    const std::unordered_map<int, RingSlots::Parts> carried =
        decode_ring_parts(t_.manifest(), d_.walk, t_.problem.req.dense_cpu_fits);
    if (carried.empty() && d_.cpu_dense.empty()) {
      if (t_.variant.disable_own_graphs) *sum += t_.facts.graph_loss_ms;
      return;
    }
    std::vector<DenseRingPiece> pieces;
    double serial = 0.0;
    int held = -1;  // the last layer read, which the ring's slots hold until another takes them
    for (size_t s = 0; s < steps.size(); ++s) {
      serial += steps[s].serial_ms;
      int id = -1;
      for (const auto& u : t_.manifest().steps[s].uses) {
        if (carried.count(u.object) == 0 && d_.cpu_dense.count(u.object) == 0) continue;
        id = u.object;
        break;
      }
      if (id < 0) {
        pieces.push_back(steps[s]);
        continue;
      }
      const auto it = carried.find(id);
      const RingSlots::Parts parts = it == carried.end() ? RingSlots::Parts{} : it->second;
      const double b = double(parts.total());
      const double copy_ms = std::max(b / rates_.h2d_bytes_per_ms,
                                      d_.pageable(id) ? b / rates_.stage_bytes_per_ms : 0.0);
      add_ring_layer(&pieces, parts, id == held ? 0.0 : copy_ms, steps[s].serial_ms, cpu_mlp_ms(id),
                     steps[s].holds_link);
      held = id;
    }
    const DenseRingRound round = dense_ring_round(pieces);
    *sum += std::max(0.0, round.ms - serial);
    *sum += walked_.pageable_stage_bytes > 0 || t_.variant.disable_own_graphs
                ? t_.facts.graph_loss_ms
                : double(round.cuts) * t_.facts.graph_segment_ms;
  }

  // The CPU's time for the MLP of layer object `id` in one step (0: the GPU runs it).
  double cpu_mlp_ms(int id) const {
    const auto it = d_.cpu_dense.find(id);
    if (it == d_.cpu_dense.end()) return 0.0;
    return price_dense_paths(it->second, t_.problem.rows, speeds_, rates_).cpu_mlp_ms / std::max(it->second.visits, 1);
  }

  void add_kv_fetch(double* sum) const {
    // The hosted caches' fetch for the round's rows past the native dense prefix, by the geometry's own quote: once for
    // the whole model, and the same for every residency of this geometry, as no manifest object carries it.  A round is
    // one serial sum, so adding it here gives what adding it per reader step would.
    if (const interfaces::SessionKvGeometry* g = request_kv_geometry(t_.problem.req).get()) {
      const int64_t first_row = std::max<int64_t>(0, t_.problem.context - t_.problem.rows);
      *sum += hosted_fetch_ms(g->hosted_fetch_bytes(hosted_sparse_prefix(t_.manifest(), *g), first_row,
                                                    t_.problem.context - first_row, /*decode=*/true),
                              speeds_);
    }
    if (t_.variant.kv_indexed) *sum += double(t_.facts.strata_visits.size()) * t_.problem.index_scan_ms();
  }

  const DecodeTask& t_;
  const DecodeDraft& d_;
  const WalkResult& walked_;
  const HardwareSpeeds& speeds_;
  const DenseRates rates_;
  const std::vector<std::optional<uint64_t>> cache_reads_ = cache_reads(t_, d_);
};

}  // namespace

LayoutRoundPrice price_layout_round(const DecodeTask& t, const DecodeDraft& d, const WalkResult& walked) {
  return RoundPrice(t, d, walked).price();
}

}  // namespace flyx::plan
