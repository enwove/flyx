// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/decode_round_cost.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <unordered_map>
#include <unordered_set>

#include "core/interfaces/op_sizing.h"
#include "core/plan/pageable_stage.h"
#include "core/plan/prefill_pricing.h"
#include "flyx/cold_split.h"

namespace flyx::plan {

namespace {

using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;

// The part of a priced round's cold reads that a layer's expert cache still misses.  Heat or a prior draws every
// round's experts anew; the cache keeps those of the last rounds, so rounds copy fewer: 0.3 of the price on
// Qwen4-35B-A3B and 0.8 to 0.9 on Mistral 5 Nano (RTX 5080, 260,000 tokens).  Half lies between the two.  Uniform
// shares say nothing of which experts the cache comes to hold: they read half of them over the link where it finds nine
// in ten on the device (NemoChonk Nano, RTX 5090).
constexpr double kCacheMissKnown = 0.5;
constexpr double kCacheMissUniform = 0.2;

Keep keep_of(const DecodeRoundModel& model, const ResourceObject& o) {
  const size_t id = size_t(o.id);
  return model.walk && id < model.walk->keep.size() ? model.walk->keep[id] : Keep::resident;
}

bool pageable(const DecodeRoundModel& model, const ResourceObject& o) {
  return model.walk && host_copy_pageable(*model.walk, size_t(o.id));
}

bool routed_group(const ResourceObject& o) {
  return o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer;
}

bool cached_layer(const DecodeRoundModel& model, int layer) {
  return model.cache_layers && std::ranges::find(*model.cache_layers, layer) != model.cache_layers->end();
}

// What a use reads where it lies, a round: all its bytes but where it states fewer.
double read_bytes(const interfaces::StepUse& u) {
  return double(u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes);
}

// Each of a step's uses of an object that holds any bytes.
template <class Visit>
void each_use(const ResourceManifest& m, const ResourceStep& step, Visit visit) {
  for (const interfaces::StepUse& u : step.uses)
    if (u.object >= 0 && size_t(u.object) < m.objects.size() && m.objects[size_t(u.object)].bytes > 0)
      visit(m.objects[size_t(u.object)], u);
}

// One MoE call's reads of its routed experts, group by group, by where the placement keeps each.
struct RoutedReads {
  double device = 0.0;          // bytes from device memory: held, found by the expert cache, or staged first
  double pinned = 0.0;          // ... read in place from pinned host memory
  double pinned_experts = 0.0;  // ... the experts those are
  double staged_ms = 0.0;       // pageable groups: each copied whole, with its staging launch, in a call that hits it
  double cpu = 0.0;             // bytes the CPU computes with
  double cpu_experts = 0.0;
  double cpu_share = 0.0, share = 0.0;  // the routes to those, and to all
  int cpu_layer = -1, cpu_candidates = 0;

  // Group `o` in `calls` calls of `rows` rows, each row routing to top_k of its layer's experts (<= 0: unknown, and the
  // use states what a call reads of an average group). Only target steps can place whole groups on the CPU.
  // A drafter can still hand individual cache misses to the CPU at run time.
  void add(const DecodeRoundModel& model, const ResourceObject& o, const interfaces::StepUse& u, int rows, int top_k,
           double calls, bool by_target) {
    const int count = std::max(int(o.expert_count), 1);
    const double experts = double(count);
    const double of_layer = std::clamp(model.shares->share(o), 0.0, 1.0);
    const double whole = double(u.bytes > 0 ? u.bytes : o.bytes);
    const double average = experts / double(std::max(model.shares->total(o.owner.index), 1));
    const double touched = top_k > 0 ? interfaces::op_sizing::expert_touch(of_layer, count, top_k, rows)
                                     : std::min(1.0, read_bytes(u) / whole * of_layer / average);
    const double bytes = calls * whole * touched;
    share += of_layer;
    if (const auto it = model.cache_misses.find(o.owner.index); it != model.cache_misses.end()) {
      add_pinned(bytes, calls * experts * touched, it->second * miss_share(model, o.owner.index));
    } else if (keep_of(model, o) != Keep::host_read) {
      device += bytes;
    } else if (by_target && cpu_computes(*model.walk, size_t(o.id))) {
      cpu += bytes;
      cpu_experts += experts * touched;
      cpu_share += of_layer;
      cpu_layer = o.owner.index;
      cpu_candidates += count;
    } else if (pageable(model, o)) {
      staged_ms += calls * group_touch_probability(of_layer, count, top_k, rows) *
                   (model.speeds->pcie_transfer_ms(o.bytes, /*host_to_device=*/true, /*pinned=*/false) +
                    kExpertPageableLaunchMs);
      device += bytes;
    } else {
      add_pinned(bytes, calls * experts * touched, miss_share(model, o.owner.index));
    }
  }

  double pinned_ms(const HardwareSpeeds& speeds) const {
    return pinned > 0.0 ? speeds.price_cold_read_ms(/*hot_ms=*/0.0, pinned, pinned_experts) : 0.0;
  }

  flyx_cold_split cpu_split(const WalkPlan& walk) const {
    const size_t layer = size_t(cpu_layer);
    return layer < walk.cold_splits.size() ? walk.cold_splits[layer] : flyx_cold_split{};
  }

  // Only a forced split whose largest possible handoff fits assigns every cold read to the CPU.
  bool fixed_cpu_reads(const DecodeRoundModel& model, int rows, int top_k) const {
    if (!cpu_candidates) return true;
    if (cpu_split(*model.walk).gpu_read_ns || !cold_split::can_publish(rows, top_k)) return false;
    return std::min(cpu_candidates, rows * top_k) <= cold_split::kHybridMaxJobs;
  }

 private:
  void add_pinned(double bytes, double count, double missed) {
    pinned += bytes * missed;
    pinned_experts += count * missed;
    device += bytes * (1.0 - missed);
  }

  static double miss_share(const DecodeRoundModel& model, int layer) {
    if (!cached_layer(model, layer)) return 1.0;
    return model.shares->known(layer) ? kCacheMissKnown : kCacheMissUniform;
  }
};

class RoundPrice {
 public:
  RoundPrice(const DecodeRoundModel& model, int rows, int64_t ctx)
      : model_(model),
        m_(*model.manifest),
        speeds_(*model.speeds),
        rates_(DenseRates::of(speeds_)),
        rows_(std::max(rows, 1)),
        ctx_(std::max<int64_t>(ctx, 1)) {}

  double round() {
    std::vector<StepPrice> steps;
    steps.reserve(m_.steps.size());
    for (size_t s = 0; s < m_.steps.size(); ++s)
      if (model_.draft_steps || target_step(m_.steps[s])) steps.push_back(step(s));
    return with_launches(steps) + hosted_fetch_ms(hosted_fetch_bytes(), speeds_);
  }

  std::optional<ReadBytes> reads() const {
    if (hosted_fetch_bytes() > 0.0) return {};
    const auto cached = [&](int layer) {
      return cached_layer(model_, layer) || model_.cache_misses.contains(layer);
    };
    ReadBytes sum;
    for (size_t s = 0; s < m_.steps.size(); ++s) {
      const ResourceStep& st = m_.steps[s];
      // The clock includes the drafter when it ran. Its expert banks have no target layer step.
      if (st.kind == StepKind::drafter_round && model_.draft_steps.value_or(0.0) > 0.0) {
        bool uses_cache = false;
        each_use(m_, st, [&](const ResourceObject& o, const interfaces::StepUse&) {
          if (routed_group(o) && cached(o.owner.index)) uses_cache = true;
        });
        if (uses_cache) return {};
      }
      if (!target_step(st)) continue;
      // Even initially resident experts can be evicted. Fitting predicted misses as GPU reads credits
      // the GPU with the CPU's work too and can price the CPU out of the next layout.
      if (cached(st.physical_layer)) return {};
      const StepPrice p = step(s);
      if (!p.fixed_reads) return {};
      sum.device_bytes += p.reads.device_bytes;
      sum.host_bytes += p.reads.host_bytes;
      sum.cpu_bytes += p.reads.cpu_bytes;
    }
    return sum;
  }

  // A dense layer a step reads off the device: the ring carries it, or what the CPU's MLP leaves of it.
  struct OffDevice {
    int layer = -1;  // its object; -1: none
    double cpu_ms = 0.0, cpu_mlp_ms = 0.0;
    double copy_ms = 0.0;
  };
  struct StepPrice {
    double ms = 0.0;  // by itself, but for the ring's copies and the launches
    OffDevice off;
    bool holds_link = false;  // it reads host memory in place over the link
    bool stages = false;      // it copies pageable experts to the device
    bool fixed_reads = false;  // its placement and reads suffice for bandwidth calibration
    int launches = 1;
    ReadBytes reads;
  };
  StepPrice step(size_t s) const {
    const ResourceStep& st = m_.steps[s];
    StepWorkEstimate w = model_.estimate(m_, int(s), rows_, ctx_);
    StepPrice p;
    p.launches = std::max(w.launch_count, 1);
    const StepReads r = place_reads(st, &w);
    const double kv = w.kv_read_bytes;
    p.ms = r.experts.staged_ms + r.experts.pinned_ms(speeds_) + cpu_experts_ms(r.experts, &w) +
           r.in_place / rates_.mapped_bytes_per_ms + kv_ms(r, &w) + (r.scans ? model_.index_scan_ms : 0.0);
    p.off = dense_off_device(r, &w);
    p.ms += p.off.cpu_ms + speeds_.price_step_compute_ms(w, rows_);
    p.holds_link = r.in_place + r.experts.pinned > 0.0;
    p.stages = r.experts.staged_ms > 0.0;
    p.fixed_reads = p.off.layer < 0 && !p.stages && !r.scans && r.experts.fixed_cpu_reads(model_, rows_, w.moe_top_k);
    p.reads = {.device_bytes = w.weight_read_bytes + w.kv_read_bytes,
               .host_bytes = r.in_place + r.experts.pinned + (kv - w.kv_read_bytes),
               .cpu_bytes = r.experts.cpu};
    return p;
  }

 private:
  static bool target_step(const ResourceStep& st) {
    return st.kind == StepKind::layer || st.kind == StepKind::embed || st.kind == StepKind::head;
  }

  // The hosted caches' fetch for the round's rows past the native dense prefix, by the geometry's own quote: once for the
  // whole model, as no manifest object carries it.
  double hosted_fetch_bytes() const {
    const interfaces::SessionKvGeometry* const g = model_.kv_geometry;
    if (!g) return 0.0;
    const int64_t first = std::max<int64_t>(0, ctx_ - rows_);
    return g->hosted_fetch_bytes(hosted_sparse_prefix(m_, *g), first, ctx_ - first, /*decode=*/true);
  }

  // The draft steps of a round past the first, on average.  A drafter that drafts a step at a time (an MTP) reads its
  // parts again in each, and the target's head where it picks its drafts through it (ResourceObject::draft_step_bytes),
  // and the K/V it attends over that the backend keeps in the sequence (ResourceStep::draft_step_kv_bytes).
  double further_draft_steps(const ResourceStep& st) const {
    return st.kind == StepKind::drafter_round ? std::max(0.0, model_.draft_steps.value_or(0.0) - 1.0) : 0.0;
  }

  // A step's reads by where the placement keeps what they read.
  struct StepReads {
    RoutedReads experts;
    double in_place = 0.0;  // weights that are no routed expert, read in place
    double kv = 0.0, kv_pinned = 0.0, kv_pageable = 0.0;  // K/V as the uses state it: all, and that in host memory
    bool scans = false;                                   // through a low-bit copy
    double dense = 0.0;  // the step's dense layer weights, wherever they are
    std::vector<const ResourceObject*> off_device;  // ... of them, those the ring carries or whose MLP the CPU runs
  };

  // The estimate counts every weight as read from device memory, the routed experts at the uniform touch share; *w is
  // left with what is read there.
  StepReads place_reads(const ResourceStep& st, StepWorkEstimate* w) const {
    StepReads r;
    const double further = further_draft_steps(st);
    const double uniform =
        w->moe_n_experts > 0 ? interfaces::op_sizing::expert_touch(1.0, w->moe_n_experts, w->moe_top_k, rows_) : 0.0;
    double elsewhere = 0.0, more = 0.0;
    each_use(m_, st, [&](const ResourceObject& o, const interfaces::StepUse& u) {
      const bool on_host = keep_of(model_, o) == Keep::host_read;
      const double again = o.draft_step_bytes > 0 ? further : 0.0;
      if (o.kind == ObjectKind::dense_weights) r.dense += double(o.bytes);
      if (routed_group(o)) {
        elsewhere += w->moe_n_experts > 0 ? double(u.bytes) * uniform : read_bytes(u);
        const bool by_target = st.kind == StepKind::layer;
        // An MTP's expert groups are routed on each draft step. Only its dense
        // weights state the repeated bytes in draft_step_bytes.
        const double calls = st.kind == StepKind::drafter_round ? model_.draft_steps.value_or(1.0) : 1.0;
        r.experts.add(model_, o, u, by_target ? rows_ : std::max(st.rows, 1),
                      w->moe_top_k > 0 ? w->moe_top_k : tree_routed_top_k(model_.tree, o.owner.index), calls, by_target);
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
        r.kv += read_bytes(u);
        if (on_host) (pageable(model_, o) ? r.kv_pageable : r.kv_pinned) += read_bytes(u);
        r.scans = r.scans || o.kind == ObjectKind::kv_draft;
      } else if (o.kind == ObjectKind::dense_weights && (keep_of(model_, o) == Keep::streamed || cpu_mlp(o))) {
        r.off_device.push_back(&o);
      } else if (is_weight_object_kind(o.kind)) {
        const double again_bytes = again * double(o.draft_step_bytes);
        if (on_host) {
          elsewhere += read_bytes(u);
          r.in_place += read_bytes(u) + again_bytes;
        } else {
          more += again_bytes;
        }
      }
    });
    w->weight_read_bytes = std::max(0.0, w->weight_read_bytes - elsewhere) + r.experts.device + more;
    w->kv_read_bytes += further * double(st.draft_step_kv_bytes);
    return r;
  }

  // What the cold experts the CPU computes add to the hot ones on the GPU, whose work they leave.
  double cpu_experts_ms(const RoutedReads& r, StepWorkEstimate* w) const {
    if (!(r.cpu > 0.0 && r.cpu_experts > 0.0)) return 0.0;
    const int top_k = std::max(w->moe_top_k, 1);
    const double routes = double(rows_) * double(top_k);
    const double cold_routes = routes * (r.share > 0.0 ? std::clamp(r.cpu_share / r.share, 0.0, 1.0) : 0.0);
    const double hot_flops = (routes - cold_routes) * w->moe_flops_per_route;
    const double hot_ms = std::max(r.device / std::max(speeds_.gpu_hbm_bytes_per_ms, 1.0),
                                   hot_flops / std::max(speeds_.effective_flops_per_ms(rows_), 1.0));
    w->compute_flops = std::max(w->attn_flops, w->compute_flops - cold_routes * w->moe_flops_per_route);
    flyx_cold_split costs = r.cpu_split(*model_.walk);
    const bool take_all = !costs.gpu_read_ns;  // the plan states no costs: the user's choice
    if (take_all) costs = speeds_.cold_split_costs(r.cpu / r.cpu_experts, w->moe_flops_per_route, w->moe_hidden);
    const double both_ms =
        HardwareSpeeds::expected_split_ms(costs, rows_, top_k, r.cpu_experts, cold_routes, hot_ms, take_all);
    return std::max(0.0, both_ms - hot_ms);
  }

  // The K/V in host memory: its part of what the step's attention reads (the estimate's: context, window and native
  // selection), split as the uses state it.
  double kv_ms(const StepReads& r, StepWorkEstimate* w) const {
    if (!(r.kv_pinned + r.kv_pageable > 0.0)) return 0.0;
    const double pinned = w->kv_read_bytes * (r.kv_pinned / r.kv);
    const double staged = w->kv_read_bytes * (r.kv_pageable / r.kv);
    w->kv_read_bytes = std::max(0.0, w->kv_read_bytes - pinned - staged);
    const double ms = speeds_.price_host_read_ms(uint64_t(std::llround(pinned + staged)));
    return staged > 0.0 ? ms + staged / speeds_.staging_bytes_per_ms() + kKvHostGatherCallbackMs : ms;
  }

  // The MLP of dense layer `o` where the placement has the CPU run it, else null.
  const DenseCpuFit* cpu_mlp(const ResourceObject& o) const {
    if (!model_.dense_cpu || o.owner.kind != OwnerKind::layer || !model_.walk ||
        !cpu_computes(*model_.walk, size_t(o.id)))
      return nullptr;
    const auto it = std::ranges::find(*model_.dense_cpu, o.owner.index, &DenseCpuFit::physical_layer);
    return it != model_.dense_cpu->end() ? &*it : nullptr;
  }

  OffDevice dense_off_device(const StepReads& r, StepWorkEstimate* w) const {
    OffDevice out;
    const double gemm_flops = std::max(0.0, w->compute_flops - w->attn_flops) / double(rows_);
    for (const ResourceObject* o : r.off_device) {
      const DenseCpuFit* fit = cpu_mlp(*o);
      DenseOffloadObject d;
      d.id = o->id;
      d.bytes = o->bytes;
      d.flops_per_row = gemm_flops * double(o->bytes) / r.dense;
      d.pageable = pageable(model_, *o);
      if (fit) d.cpu = *fit;
      const DensePathPrice p = price_dense_paths(d, rows_, speeds_, rates_);
      if (fit) {  // its bytes and FLOPs leave the GPU's; a layer the ring carries is read from device memory
        out.cpu_ms += p.cpu_ms;
        out.cpu_mlp_ms = p.cpu_mlp_ms;
        w->weight_read_bytes = std::max(0.0, w->weight_read_bytes - double(d.bytes));
        w->compute_flops = std::max(w->attn_flops, w->compute_flops - double(rows_) * d.flops_per_row);
      }
      out.copy_ms = fit ? p.rest_dma_ms : p.streamed_copy_ms();
      out.layer = o->id;
    }
    return out;
  }

  // The steps one after another.  A round with layers off the device is cut where the ring turns and around each MLP on
  // the CPU, a launch a segment, its copies beside its steps (dense_ring_round); staging pageable experts, or the
  // layout, leaves it without graphs.
  double with_launches(const std::vector<StepPrice>& steps) const {
    double ms = 0.0;
    int64_t launches = 0;
    bool stages = false, off_device = false;
    for (const StepPrice& s : steps) {
      ms += s.ms;
      launches += s.launches;
      stages = stages || s.stages;
      off_device = off_device || s.off.layer >= 0;
    }
    const RoundLaunchCosts launch = round_launch_costs(speeds_, launches, rows_);
    const bool ungraphed = model_.walk && model_.walk->disable_own_graphs;
    if (!off_device) return ungraphed ? ms + launch.ungraphed_ms : ms;
    const auto parts =
        decode_ring_parts(m_, *model_.walk, model_.dense_cpu ? *model_.dense_cpu : std::vector<DenseCpuFit>{});
    std::vector<DenseRingPiece> pieces;
    int held = -1;  // the last of those layers read, which the ring's slots hold until another takes them
    for (const StepPrice& s : steps) {
      if (s.off.layer < 0) {
        pieces.push_back({.serial_ms = s.ms, .holds_link = s.holds_link});
        continue;
      }
      const auto it = parts.find(s.off.layer);
      add_ring_layer(&pieces, it == parts.end() ? RingSlots::Parts{} : it->second,
                     s.off.layer == held ? 0.0 : s.off.copy_ms, s.ms, s.off.cpu_mlp_ms, s.holds_link);
      held = s.off.layer;
    }
    const DenseRingRound ring = dense_ring_round(pieces);
    return std::max(ms, ring.ms) +
           (ungraphed || stages ? launch.ungraphed_ms : double(ring.cuts) * launch.segment_ms);
  }

  const DecodeRoundModel& model_;
  const ResourceManifest& m_;
  const HardwareSpeeds& speeds_;
  const DenseRates rates_;
  const int rows_;
  const int64_t ctx_;
};

bool priceable(const DecodeRoundModel& model) {
  return model.manifest && model.estimate && model.shares && model.speeds && model.speeds->valid();
}

}  // namespace

RoundLaunchCosts round_launch_costs(const HardwareSpeeds& speeds, int64_t launches, int rows) {
  if (speeds.is_cpu_backend) return {};
  const double launch_ms = std::max(speeds.gpu_launch_overhead_ms, 0.004);
  return {2.0 * launch_ms, double(2 * launches + (rows > 1 ? 12ll * rows : 0)) * launch_ms};
}

double kv_index_scan_ms(const interfaces::KvIndexerSpec& indexer, const HardwareSpeeds& speeds) {
  if (indexer.fixed_scan_overhead_ms > 0.0) return indexer.fixed_scan_overhead_ms;
  if (speeds.kv_index_scan_overhead_ms > 0.0) return speeds.kv_index_scan_overhead_ms;
  return std::max(0.05, speeds.gpu_launch_overhead_ms * 4.0);
}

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

bool ExpertGroupShares::known(int layer) const {
  const auto it = layers_.find(layer);
  return (heat_ && heat_->has_signal(layer)) || (it != layers_.end() && it->second.prior_sum > 0.0);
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

double price_decode_round(const DecodeRoundModel& model, int rows, int64_t ctx) {
  return priceable(model) ? RoundPrice(model, rows, ctx).round() : 0.0;
}

std::optional<ReadBytes> decode_round_reads(const DecodeRoundModel& model, int rows, int64_t ctx) {
  return priceable(model) ? RoundPrice(model, rows, ctx).reads() : std::nullopt;
}

double price_round_step(const DecodeRoundModel& model, size_t step, int rows, int64_t ctx) {
  return priceable(model) && step < model.manifest->steps.size() ? RoundPrice(model, rows, ctx).step(step).ms : 0.0;
}

DrafterReadPrice price_drafter_reads(const DecodeRoundModel& model) {
  DrafterReadPrice out;
  const ResourceManifest& m = *model.manifest;
  const HardwareSpeeds& sp = *model.speeds;
  const double hbm_rate = sp.gpu_hbm_bytes_per_ms;
  const double mapped_rate = DenseRates::of(sp).mapped_bytes_per_ms;
  std::unordered_set<int> target_layers;  // the layers a layer step reads
  for (const ResourceStep& st : m.steps)
    if (st.kind == StepKind::layer) target_layers.insert(st.physical_layer);
  const auto own_expert = [&](const ResourceObject& o) {
    return routed_group(o) && !target_layers.count(o.owner.index);
  };

  // What one draft step reads of the drafters' own routed experts, a MoE call a layer, and what a round reads of a
  // part some of whose bytes alone are looked up.
  std::map<int, RoutedReads> own;
  std::unordered_map<int, double> looked_up;
  for (const ResourceStep& st : m.steps) {
    if (st.kind != StepKind::drafter_round) continue;
    each_use(m, st, [&](const ResourceObject& o, const interfaces::StepUse& u) {
      if (o.kind == ObjectKind::drafter_weights && u.read_in_place_bytes > 0) {
        double& read = looked_up.try_emplace(o.id, double(o.bytes)).first->second;
        read = std::min(read, read_bytes(u));
      }
      if (!own_expert(o)) return;
      const int top_k = tree_routed_top_k(model.tree, o.owner.index);
      if (top_k <= 0) return;  // no MoE node states the layer's routes
      own[o.owner.index].add(model, o, u, std::max(st.rows, 1), top_k, /*calls=*/1.0, /*by_target=*/false);
      out.bytes += double(o.bytes);
    });
  }
  for (const auto& [layer, r] : own) out.experts_ms += r.device / hbm_rate + r.staged_ms + r.pinned_ms(sp);

  for (const ResourceObject& o : m.objects) {
    if (o.bytes == 0) continue;
    out.own_experts = out.own_experts || own_expert(o);
    if (o.kind != ObjectKind::drafter_weights) continue;
    const auto it = looked_up.find(o.id);
    const double read = it != looked_up.end() ? it->second : double(o.bytes);
    const Keep keep = keep_of(model, o);
    const bool copied = keep == Keep::streamed || (keep == Keep::host_read && pageable(model, o));
    const double ms = copied ? sp.pcie_transfer_ms(o.bytes, /*host_to_device=*/true, /*pinned=*/!pageable(model, o))
                             : read / (keep == Keep::host_read ? mapped_rate : hbm_rate);
    out.bytes += double(o.bytes);
    out.draft_ms += ms;
    out.draft_hbm_ms += read / hbm_rate;
    if (o.read_by_context) out.context_ms += ms;
    if (o.context_may_wait) out.waiting_ms += ms;
  }
  return out;
}

}  // namespace flyx::plan
