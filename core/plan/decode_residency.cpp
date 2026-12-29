// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode layout's device memory: the state that must be there, the K/V that gives way where it does not fit, and
// the weights that take what is left by what holding each saves a round.
#include <algorithm>
#include <limits>

#include "core/plan/decode_layout.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/request_walk.h"
#include "core/plan/sort_value.h"
#include "core/plan/steady_knapsack_dp.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::StepKind;

namespace {

bool fits_device(const DecodeTask& t, const WalkResult& walked) {
  return walked.valid && (t.budgets.device_bytes == 0 || walk_held_vram(walked) <= t.budgets.device_bytes);
}

bool of_visit(const ResourceObject& o, ObjectKind kind) {
  return o.kind == kind && o.owner.kind == OwnerKind::visit;
}

// The exact K/V planes the low-bit copy stands in for, by visit.
std::map<int, std::vector<int>> strata_kv(const DecodeTask& t) {
  std::map<int, std::vector<int>> by_visit;
  for (const ResourceObject& o : t.manifest().objects)
    if (of_visit(o, ObjectKind::kv_exact) && t.facts.strata_visits.count(o.owner.index) != 0)
      by_visit[o.owner.index].push_back(o.id);
  return by_visit;
}

// What a decode round reads of each weight that is no routed expert, and what a byte of it held on the device saves.
class RoundReads {
 public:
  explicit RoundReads(const DecodeTask& t) : t_(t), sp_(t.problem.rates), dense_rates_(DenseRates::of(sp_)) {
    const double hbm = std::max(sp_.gpu_hbm_bytes_per_ms, 1.0);
    search_save_per_byte = 1.0 / std::max(sp_.mapped_read_bytes_per_ms(), 1.0) - 1.0 / hbm;
    save_per_byte = std::max(0.0, search_save_per_byte);
    // The output head has no path off the device but its read in place, which a round's GEMV reads at the backend's
    // measured dense rate where it gave one (the rate price_layout_round charges it at).
    head_save_per_byte = save_per_byte;
    if (sp_.dense_host_read_bytes_per_ms > 0.0) {
      head_save_per_byte = std::max(0.0, 1.0 / sp_.dense_host_read_bytes_per_ms - 1.0 / hbm);
      if (search_save_per_byte > 0.0) head_search_scale = head_save_per_byte / search_save_per_byte;
    }
    const WorkBatch& w = t.work();
    if (!w.speculation) return;
    draft_reads_ = w.draft_share * double(w.draft_steps);
    if (w.context_read_rows != 0)
      context_reads_ = w.draft_share + (1.0 - w.draft_share) * double(t.problem.rows) / double(w.context_read_rows);
  }

  double save_per_byte = 0.0;         // a weight's read in place, less its read from device memory
  double search_save_per_byte = 0.0;  // the same at the rate the placement search reads in place at
  double head_save_per_byte = 0.0;    // the output head's
  double head_search_scale = 1.0;     // the output head's saving in units of the search's

  double dense_bytes(int id) const {
    return double(t_.facts.visits_of(t_.object(id).owner.index)) * double(t_.object(id).bytes);
  }

  // The part of a dense weight's read in place that holding it saves: a layer whose MLP the CPU may run costs a round
  // no more off the device than that path does, however slowly the link would read it.
  double dense_scale(const DecodeDraft& d, int id, double read_save) const {
    if (!t_.variant.dense_offload || !(read_save > 0.0)) return 1.0;
    const DenseOffloadObject o = dense_offload_object(t_, d, t_.object(id));
    if (!dense_cpu_allowed(o, sp_, t_.work().allow_host_compute, t_.work().force_host_compute)) return 1.0;
    const DensePathPrice p = price_dense_paths(o, t_.problem.rows, sp_, dense_rates_);
    const double read_ms = double(o.visits) * double(o.bytes) * read_save;
    return read_ms > 0.0 ? std::clamp((p.cpu_ms - p.gpu_ms) / read_ms, 0.0, 1.0) : 1.0;
  }

  // The head's reads, in wholes of it: the round's logits, and what a drafter's picks through it read (the drafters'
  // round step's use of it, and each further draft step's draft_step_bytes).
  double head_reads(int id) const {
    const ResourceObject& o = t_.object(id);
    if (!t_.work().speculation || o.bytes == 0) return 1.0;
    double picked = 0.0;
    for (const auto& st : t_.manifest().steps) {
      if (st.kind != StepKind::drafter_round) continue;
      for (const auto& u : st.uses)
        if (u.object == id) picked += double(read_of(u));
    }
    picked += std::max(0.0, draft_reads_ - 1.0) * double(o.draft_step_bytes);
    return 1.0 + picked / double(o.bytes);
  }

  // The embedding table: its own step gathers a row a token; a tied head, or a drafter's tied pick, reads all of it in
  // place beside that (EmbedRead::whole_table), each such read as a head's own.
  uint64_t embed_bytes(int id) const {
    uint64_t read = std::min<uint64_t>(t_.object(id).bytes, uint64_t(t_.problem.rows) * 4096ull);
    for (const auto& st : t_.manifest().steps) {
      if (st.kind == StepKind::embed) continue;
      for (const auto& u : st.uses)
        if (u.object == id) read += read_of(u);
    }
    return read;
  }

  // A drafter's weight: the parts its context step reads, every round (a plain one too) unless that step may wait for
  // a round that drafts, and each part whole in every draft step.  A sparse lookup part (DFlash2's selector codebooks)
  // states what a round of drafts reads of it.
  double drafter_bytes(int id) const {
    if (!t_.work().speculation) return 0.0;
    const ResourceObject& o = t_.object(id);
    uint64_t sparse = 0;
    for (const auto& st : t_.manifest().steps)
      for (const auto& u : st.uses)
        if (u.object == id && u.read_in_place_bytes > 0 && u.read_in_place_bytes < o.bytes)
          sparse += u.read_in_place_bytes;
    if (sparse > 0) return t_.work().draft_share * double(sparse);
    const double context = !o.read_by_context ? 0.0 : o.context_may_wait ? context_reads_ : 1.0;
    return (context + draft_reads_) * double(o.bytes);
  }

 private:
  static uint64_t read_of(const interfaces::StepUse& u) {
    return u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes;
  }

  const DecodeTask& t_;
  const HardwareSpeeds& sp_;
  const DenseRates dense_rates_;
  double draft_reads_ = 0.0;    // a drafter's draft steps a round, on average
  double context_reads_ = 1.0;  // a round's reads of a context part that may wait
};

// The device bytes the state and the K/V leave the weights, in whole granules of the pool.
struct WeightRoom {
  uint64_t bytes = 0;
  uint64_t granule = 1;
};
WeightRoom weight_room(const DecodeTask& t, const DecodeDraft& d, const WalkResult& before) {
  WeightRoom room;
  room.granule = std::max<uint64_t>(t.problem.walk.held_granule_bytes, 1);
  const uint64_t g = room.granule;
  uint64_t held = 0;
  for (const ResourceObject& o : t.manifest().objects)
    if (d.resident(o.id) && o.bytes > 0 && is_weight_object_kind(o.kind)) held = align_pool_slot(held) + o.bytes;
  const uint64_t arena = before.stream_arena_bytes;
  const uint64_t device = walk_held_vram(before);
  const uint64_t pool = ceil_granules(arena + held, g) * g;
  const uint64_t beside = device >= pool ? device - pool : 0;
  const uint64_t most_pool = t.budgets.device_bytes > beside ? (t.budgets.device_bytes - beside) / g * g : 0;
  const uint64_t most_weights = most_pool > arena ? most_pool - arena : 0;
  room.bytes = most_weights > held ? most_weights - held : 0;
  return room;
}

// The placement search (decode_placement.h): every movable weight's reads and every layer's exact gain curve, filled by
// saving per byte.  Its answer counts bytes; hold_within_budget's walk is the proof of fit.  False: it has none.
//
// Placement is free here: keeping a resident is priced once, by its bonus.  Charging the move from the bound layout as
// well counts it twice and keeps a prefill's residents over decode's hot experts (Qwen4-35B, RTX 5070 Ti, after an
// 8192-row prompt: decode hit rate 76.5% against 79.2%, 508 against 546 tok/s).
bool search_weights(const DecodeTask& t, const RoundReads& reads, const WeightRoom& room, uint64_t kv_room,
                    PlacementIndexCache& index, DecodeDraft* d, std::vector<HeldWeight>* chosen) {
  const DecodeFacts& f = t.facts;
  std::vector<uint8_t> movable(t.objects(), 0);
  const auto mark = [&](const std::vector<int>& ids) {
    for (int id : ids)
      if (!d->resident(id)) movable[size_t(id)] = 1;
  };
  mark(f.dense);
  mark(f.head);
  mark(f.drafter);
  mark(f.embed);
  for (const auto& [layer, ids] : f.experts) mark(ids);
  std::vector<double> read_bytes(t.objects(), 0.0);
  for (int id : f.dense)
    read_bytes[size_t(id)] = reads.dense_bytes(id) * reads.dense_scale(*d, id, reads.search_save_per_byte);
  for (int id : f.head)
    read_bytes[size_t(id)] = reads.head_reads(id) * reads.head_search_scale * double(t.object(id).bytes);
  for (int id : f.drafter) read_bytes[size_t(id)] = reads.drafter_bytes(id);
  for (int id : f.embed) read_bytes[size_t(id)] = double(reads.embed_bytes(id));
  std::vector<uint8_t> host_pageable(t.objects(), 0);
  for (const ResourceObject& o : t.manifest().objects)
    if (movable[size_t(o.id)]) host_pageable[size_t(o.id)] = t.state().pageable_weight(object_key_of(o));
  const LayerMoeFn moe_of = [&](int layer) {
    LayerMoe moe;
    moe.top_k = f.routed_top_k(layer);
    if (const auto it = f.layer_work.find(layer); it != f.layer_work.end())
      moe.flops_per_route = it->second.moe_flops_per_route;
    return moe;
  };
  DecodeStep step;
  step.speeds = &t.problem.rates;
  step.rows = t.problem.rows;
  step.draft_share = t.work().speculation ? t.work().draft_share : 0.0;
  step.expert_share = f.share;
  step.expert_bonus = f.bonus;
  step.read_bytes = read_bytes;
  step.host_pageable = host_pageable;
  step.room_bytes = room.bytes;
  step.granule_bytes = room.granule;
  const DecodePlacement answer = place_decode_weights(index.get(f.manifest, movable, moe_of), step);
  if (!answer.ok) return false;
  for (size_t i = 0; i < answer.resident.size(); ++i) chosen->push_back({answer.resident[i], answer.density[i]});
  // The room K/V indexing would free is worth what the least valuable residents of that many bytes save.
  uint64_t left = kv_room;
  for (size_t i = answer.resident.size(); i-- > 0 && left > 0;) {
    const uint64_t b = std::min<uint64_t>(t.object(answer.resident[i]).bytes, left);
    d->indexed_kv_worth_ms += answer.density[i] * double(b);
    left -= b;
  }
  return true;
}

// Layer `layer`'s experts still off the device as a multiple-choice group: any prefix of them, hottest first.
MoeLayerCurveInput expert_curve(const DecodeTask& t, const DecodeDraft& d, int layer, const std::vector<int>& ids) {
  const DecodeFacts& f = t.facts;
  MoeLayerCurveInput c;
  c.physical_layer = layer;
  c.visits = f.visits_of(layer);
  // An automatic CPU split is decided after the residency (place_cold_experts): no hot weight gives way for a handoff
  // that may not pay for the reads it adds.
  c.allow_cpu_compute = false;
  c.force_cpu_compute = t.work().force_host_compute && !t.state().pageable_weights_only &&
                        t.problem.rates.cold_cpu_executable(layer);
  if (const auto it = f.layer_work.find(layer); it != f.layer_work.end()) {
    c.top_k = std::max(it->second.moe_top_k, 1);
    c.hidden = it->second.moe_hidden;
    c.flops_per_route = it->second.moe_flops_per_route;
  }
  if (c.flops_per_route <= 0.0) c.top_k = f.routed_top_k(layer);
  for (int id : ids) {
    if (d.resident(id)) continue;
    const ResourceObject& o = t.object(id);
    c.object_ids.push_back(id);
    c.object_bytes.push_back(o.bytes);
    c.object_prob.push_back(f.share[size_t(id)]);
    c.object_expert_count.push_back(std::max<int>(int(o.expert_count), 1));
  }
  return c;
}

// The same choice by dynamic programming (steady_knapsack_dp.h): where the CPU's part of every layer is forced, which
// the search does not place, and where the search has no answer.
void knapsack_weights(const DecodeTask& t, const RoundReads& reads, const WeightRoom& room, uint64_t kv_room,
                      DecodeDraft* d, std::vector<HeldWeight>* chosen) {
  const DecodeFacts& f = t.facts;
  std::vector<KnapsackGroup> groups;
  const auto add_whole = [&](const std::vector<int>& ids, const auto& gain_ms) {
    for (int id : ids)
      if (!d->resident(id)) groups.push_back(build_binary_knapsack_group(id, {id}, {t.object(id).bytes}, gain_ms(id)));
  };
  add_whole(f.dense, [&](int id) {
    return reads.dense_bytes(id) * reads.save_per_byte * reads.dense_scale(*d, id, reads.save_per_byte);
  });
  add_whole(f.head, [&](int id) {
    return reads.head_reads(id) * double(t.object(id).bytes) * reads.head_save_per_byte;
  });
  add_whole(f.drafter, [&](int id) { return reads.drafter_bytes(id) * reads.save_per_byte; });
  add_whole(f.embed, [&](int id) { return double(reads.embed_bytes(id)) * reads.save_per_byte; });
  for (const auto& [layer, ids] : f.experts) {
    // A drafter's own routed experts (an MTP's: no layer step reads them) save that in the rounds that draft alone.
    const double share_of_rounds = f.has_layer_step(layer)  ? 1.0
                                   : t.work().speculation ? t.work().draft_share
                                                          : 0.0;
    if (share_of_rounds <= 0.0) continue;
    const MoeLayerCurveInput curve = expert_curve(t, *d, layer, ids);
    if (curve.object_ids.empty()) continue;
    KnapsackGroup group = build_moe_knapsack_group(curve, t.problem.rows, t.problem.rates);
    if (share_of_rounds < 1.0) {
      for (KnapsackChoice& choice : group.choices) choice.gain_ms *= share_of_rounds;
      for (double& gain : group.full_gain_curve) gain *= share_of_rounds;
    }
    groups.push_back(std::move(group));
  }
  const SteadyKnapsackResult answer = solve_steady_knapsack_dp(groups, room.bytes);
  if (answer.ok && kv_room > 0) d->indexed_kv_worth_ms = answer.shadow_price_ms_per_byte(kv_room) * double(kv_room);
  for (size_t g = 0; g < groups.size(); ++g) {
    const KnapsackGroup& group = groups[g];
    for (size_t j = 0; int(j) < answer.chosen_prefix[g] && j < group.object_ids.size(); ++j) {
      double gain = 0.0;
      if (group.is_moe && j + 1 < group.full_gain_curve.size()) {
        gain = std::max(0.0, group.full_gain_curve[j + 1] - group.full_gain_curve[j]);
      } else if (!group.is_moe && group.choices.size() >= 2) {
        gain = group.choices[1].gain_ms;
      }
      chosen->push_back({group.object_ids[j], gain / double(std::max<uint64_t>(group.object_bytes[j], 1))});
    }
  }
}

// At most `most` experts of a layer on the device (FLYX_DECODE_EXPERTS), the hottest.
void cap_experts(const DecodeTask& t, int most, std::vector<HeldWeight>* chosen) {
  std::vector<uint8_t> past(t.objects(), 0);
  for (const auto& [layer, ids] : t.facts.experts) {
    int left = most;
    for (int id : ids) {
      left -= std::max<int>(int(t.object(id).expert_count), 1);
      if (left < 0) past[size_t(id)] = 1;
    }
  }
  std::erase_if(*chosen, [&](const HeldWeight& w) { return past[size_t(w.id)] != 0; });
}

struct Share {
  int layer = -1;
  int top_k = 1;
  const RuntimeStateSnapshot::ExpertCacheLayer* bounds = nullptr;
  std::vector<int> ids;  // hottest first
  size_t n = 0;          // of them, on the device
  uint64_t bytes = 0;    // an expert's
  int64_t slots() const { return std::min<int64_t>(int64_t(n), bounds->most_slots); }
};

// Trade only interchangeable slots. Already placed residents have no host copy for a replacement.
// Keep one full route in each participating layer and hold unmeasured layers at their initial share.
void redistribute_cache_slots(const DecodeFacts& f, std::vector<Share>& shares) {
  if (f.cache_gains.empty() || shares.size() < 2) return;
  for (const auto& s : shares)
    if (s.ids.size() != f.experts.at(s.layer).size() || s.bytes != shares.front().bytes ||
        int64_t(s.ids.size()) > s.bounds->most_slots)
      return;
  struct Slot {
    float gain;
    size_t rank, layer;
  };
  std::vector<Slot> bids;
  size_t extra = 0;
  for (size_t i = 0; i < shares.size(); ++i) {
    auto& s = shares[i];
    const auto it = f.cache_gains.find(s.layer);
    if (it == f.cache_gains.end()) continue;
    extra += s.n - size_t(s.top_k);
    s.n = size_t(s.top_k);
    for (size_t j = s.n; j < s.ids.size(); ++j) bids.push_back({sort_value(it->second[j]), j, i});
  }
  // Only the winning counts matter. Break ties by slot rank so flat curves share the room.
  const auto better = [](const Slot& a, const Slot& b) {
    if (a.gain != b.gain) return a.gain > b.gain;
    if (a.rank != b.rank) return a.rank < b.rank;
    return a.layer < b.layer;
  };
  if (extra && extra < bids.size()) std::nth_element(bids.begin(), bids.begin() + extra, bids.end(), better);
  for (size_t i = 0; i < extra; ++i) ++shares[bids[i].layer].n;
}

// The gain curves price a fixed set of residents, and may give one layer all of its experts and another none.  Where
// the rounds replace them, a layer's hits follow from how many it holds: the layers with a cache share the room the
// curves gave them, initially the same part of each layer's experts. A layer whose share leaves it fewer slots than
// the experts a token routes to (within its bounds, as the backend seeds them) has no cache: it keeps what the curves
// gave it, and the others share the rest.
void share_room_among_caches(const DecodeTask& t, DecodeDraft* d, std::vector<HeldWeight>* chosen) {
  std::vector<Share> shares;
  for (const auto& [layer, ids] : t.facts.experts) {
    if (t.facts.cacheable_layers.count(layer) == 0) continue;
    Share s;
    s.layer = layer;
    s.top_k = t.facts.routed_top_k(layer);
    s.bounds = t.problem.cache_bounds(layer);
    s.bytes = t.object(ids.front()).bytes;
    for (int id : ids)  // Residents already placed have no host copy for a replacement.
      if (!d->resident(id)) s.ids.push_back(id);
    shares.push_back(std::move(s));
  }
  if (shares.empty()) return;
  std::vector<uint8_t> is_chosen(t.objects(), 0);
  for (const HeldWeight& w : *chosen) is_chosen[size_t(w.id)] = 1;
  for (size_t layers = 0; layers != shares.size();) {
    layers = shares.size();
    uint64_t room = 0, all = 0;
    for (const Share& s : shares)
      for (int id : s.ids) {
        all += s.bytes;
        if (is_chosen[size_t(id)]) room += s.bytes;
      }
    if (room == 0 || room >= all) return;
    uint64_t left = room;
    for (Share& s : shares) {
      s.n = size_t(double(room) / double(all) * double(s.ids.size()));
      left -= std::min(left, uint64_t(s.n) * s.bytes);
    }
    for (Share& s : shares) {
      if (s.n >= s.ids.size() || left < s.bytes) continue;
      ++s.n;
      left -= s.bytes;
    }
    std::erase_if(shares, [](const Share& s) { return s.slots() < int64_t(s.top_k); });
  }
  if (shares.empty()) return;
  redistribute_cache_slots(t.facts, shares);
  std::vector<uint8_t> shared(t.objects(), 0);
  for (const Candidate& c : all) shared[size_t(c.id)] = 1;
  uint64_t room = 0;
  double least = std::numeric_limits<double>::infinity();
  for (const HeldWeight& w : *chosen)
    if (shared[size_t(w.id)]) least = std::min(least, w.density);
  std::erase_if(*chosen, [&](const HeldWeight& w) { return shared[size_t(w.id)] != 0; });
  // Room taken back comes off every layer's coldest experts alike: a share's densities fall from the least of those it
  // took over by up to this part of it, its coldest expert lowest.
  constexpr double kShareDensityFall = 0.5;
  for (const Share& s : shares) {
    d->caches.emplace(s.layer, s.top_k);
    for (size_t i = 0; i < s.n; ++i)
      chosen->push_back({s.ids[i], least * (1.0 - kShareDensityFall * double(i) / double(s.ids.size()))});
  }
  if (room == 0) return;
  std::stable_sort(all.begin(), all.end(), [](const Candidate& a, const Candidate& b) {
    return a.held != b.held ? a.held : a.depth < b.depth;
  });
  std::erase_if(*chosen, [&](const HeldWeight& w) { return shared[size_t(w.id)] != 0; });
  // What the budget takes back comes off the last taken: their densities fall from the least of those they took over
  // by up to this part of it.
  constexpr double kShareDensityFall = 0.5;
  for (size_t i = 0; i < all.size(); ++i) {
    const uint64_t bytes = t.object(all[i].id).bytes;
    if (bytes > room) break;
    room -= bytes;
    chosen->push_back({all[i].id, least * (1.0 - kShareDensityFall * double(i) / double(all.size()))});
  }
  for (int layer : t.facts.cacheable_layers) d->caches.emplace(layer, t.facts.routed_top_k(layer));
}

// Puts the chosen weights on the device, less the least valuable of them that pay for what the walk finds over the
// budget: the choice counts bytes, the walk pages and the arena.  Equal densities keep the order they were chosen in
// (a layer's experts hottest first), so a tie drops the coldest expert, not the highest id.
void hold_within_budget(const DecodeTask& t, std::vector<HeldWeight> chosen, DecodeDraft* d) {
  WalkPlan trial = d->walk;
  for (const HeldWeight& w : chosen) trial.keep[size_t(w.id)] = Keep::resident;
  WalkResult walked = t.walk(trial);
  if (!fits_device(t, walked)) {
    std::stable_sort(chosen.begin(), chosen.end(),
                     [](const HeldWeight& a, const HeldWeight& b) { return a.density > b.density; });
    while (walked.valid && !chosen.empty() && !fits_device(t, walked)) {
      uint64_t over = walk_held_vram(walked) - t.budgets.device_bytes;
      while (over && !chosen.empty()) {
        const int id = chosen.back().id;
        chosen.pop_back();
        trial.keep[size_t(id)] = d->walk.keep[size_t(id)];
        over -= std::min(over, t.object(id).bytes);
      }
      walked = t.walk(trial);
    }
  }
  if (!walked.valid || chosen.empty()) return;
  d->walk = std::move(trial);
  d->held = std::move(chosen);
}

// With every weight on the device, the exact K/V behind the low-bit copies takes what room is left, visit by visit.
void hold_exact_kv_too(const DecodeTask& t, DecodeDraft* d) {
  for (const ResourceObject& o : t.manifest().objects)
    if (is_weight_object_kind(o.kind) && o.bytes > 0 && !d->resident(o.id)) return;
  for (const auto& [visit, ids] : strata_kv(t)) {
    WalkPlan trial = d->walk;
    for (int id : ids) trial.keep[size_t(id)] = Keep::resident;
    if (fits_device(t, t.walk(trial))) d->walk = std::move(trial);
  }
}

}  // namespace

ObjectLocation DecodeDraft::location(int id) const {
  switch (walk.keep[size_t(id)]) {
    case Keep::resident: return ObjectLocation::resident;
    case Keep::streamed: return ObjectLocation::streamed;
    case Keep::lent: return ObjectLocation::lent;
    case Keep::host_read: break;
  }
  const bool cpu = size_t(id) < walk.compute_target.size() && walk.compute_target[size_t(id)] == FLYX_RES_COMPUTE_CPU;
  return cpu ? ObjectLocation::host_compute : ObjectLocation::host_read;
}

void DecodeDraft::place(int id, ObjectLocation to, std::optional<bool> pageable) {
  Keep keep = Keep::resident;
  uint8_t target = FLYX_RES_COMPUTE_GPU;
  switch (to) {
    case ObjectLocation::resident: break;
    case ObjectLocation::streamed: keep = Keep::streamed; break;
    case ObjectLocation::lent: keep = Keep::lent; break;
    case ObjectLocation::host_read:
      keep = Keep::host_read;
      target = FLYX_RES_COMPUTE_GPU_HOST_READ;
      break;
    case ObjectLocation::host_compute:
      keep = Keep::host_read;
      target = FLYX_RES_COMPUTE_CPU;
      break;
  }
  walk.keep[size_t(id)] = keep;
  walk.compute_target[size_t(id)] = target;
  if (pageable) set_host_tier(id, *pageable);
}

void DecodeDraft::set_host_tier(int id, bool to_pageable) {
  walk.host_pageable[size_t(id)] = to_pageable ? 1 : 0;
  walk.host_tier[size_t(id)] = int8_t(to_pageable ? FLYX_RES_HOST_PAGEABLE : FLYX_RES_HOST_PINNED);
}

// Graphs, recurrent state and the K/V the rounds read whole are on the device; rows, taps and scratch are lent; every
// weight starts in host memory and competes for the room, but for those with no other home.
DecodeDraft base_layout(const DecodeTask& t) {
  const ResourceManifest& m = t.manifest();
  DecodeDraft d;
  WalkPlan& wp = d.walk;
  wp = floor_plan(m);
  wp.disable_own_graphs = t.variant.disable_own_graphs;
  wp.host_pageable.assign(t.objects(), 0);
  wp.ownership.assign(t.objects(), OwnershipPolicy::single_copy);
  wp.host_tier.assign(t.objects(), int8_t(FLYX_RES_HOST_UNSPECIFIED));
  const auto keep_of = [&](const ResourceObject& o) {
    const bool visit = o.owner.kind == OwnerKind::visit;
    switch (o.kind) {
      case ObjectKind::graph: return Keep::resident;
      case ObjectKind::recurrent_state: return visit ? Keep::resident : Keep::lent;
      case ObjectKind::kv_draft: return visit && t.variant.kv_indexed ? Keep::resident : Keep::lent;
      case ObjectKind::kv_exact:
        if (!visit) return always_resident(o.kind, o.owner.kind) ? Keep::resident : Keep::lent;
        return (t.variant.kv_indexed && t.facts.strata_visits.count(o.owner.index) != 0) ||
                       (t.variant.native_kv_host && t.facts.native_visits.count(o.owner.index) != 0)
                   ? Keep::host_read
                   : Keep::resident;
      case ObjectKind::row_result:
      case ObjectKind::feature_tap:
      case ObjectKind::staging: return Keep::lent;
      // Only routed experts have a stage on the device: where the caller rules out reads in place, every other weight
      // needs a home there before the experts compete for the rest.
      case ObjectKind::expert_group: return Keep::host_read;
      case ObjectKind::dense_weights:
      case ObjectKind::embed_weights:
      case ObjectKind::head_weights:
      case ObjectKind::drafter_weights:
        return t.state().pageable_weights_only ? Keep::resident : Keep::host_read;
    }
    return Keep::host_read;
  };
  for (const ResourceObject& o : m.objects) {
    const size_t id = size_t(o.id);
    wp.keep[id] = keep_of(o);
    if (wp.keep[id] == Keep::lent) wp.ownership[id] = OwnershipPolicy::keep_host_for_streaming;
    // The native index's kernels read the K/V they select through mapped pinned pointers.
    if (wp.keep[id] == Keep::host_read && of_visit(o, ObjectKind::kv_exact) &&
        t.facts.native_visits.count(o.owner.index) != 0)
      wp.host_tier[id] = int8_t(FLYX_RES_HOST_PINNED);
  }
  return d;
}

// Moves whole K/V planes to host memory, the last ones first, until the walk fits: enough each time to cover what is
// over, so only page rounding or a change in the arena takes another walk.  Reading K/V through the low-bit copy, those
// copies give way; otherwise the exact K/V of the visits that have an index.
WalkResult demote_kv_to_fit(const DecodeTask& t, DecodeDraft* d) {
  if (t.problem.unlimited_device) return {};
  std::vector<std::vector<int>> planes;
  if (t.variant.kv_indexed) {
    for (const ResourceObject& o : t.manifest().objects)
      if (of_visit(o, ObjectKind::kv_draft)) planes.push_back({o.id});
  } else {
    std::map<int, std::vector<int>> by_visit;
    for (const ResourceObject& o : t.manifest().objects)
      if (of_visit(o, ObjectKind::kv_exact) && d->resident(o.id) &&
          (t.facts.strata_visits.count(o.owner.index) != 0 || t.facts.native_visits.count(o.owner.index) != 0))
        by_visit[o.owner.index].push_back(o.id);
    for (auto& [visit, ids] : by_visit) planes.push_back(std::move(ids));
  }
  WalkResult walked = t.walk(d->walk);
  while (walked.valid && !fits_device(t, walked) && !planes.empty()) {
    uint64_t over = walk_held_vram(walked) - t.budgets.device_bytes;
    while (over && !planes.empty()) {
      for (int id : planes.back()) {
        d->walk.keep[size_t(id)] = Keep::host_read;
        over -= std::min(over, t.facts.index->committed_bytes(size_t(id), t.problem.walk.held_granule_bytes));
      }
      planes.pop_back();
    }
    (t.variant.kv_indexed ? d->draft_demoted : d->kv_demoted) = true;
    walked = t.walk(d->walk);
  }
  return walked;
}

void place_weights(const DecodeTask& t, const WalkResult& before, PlacementIndexCache& index, DecodeDraft* d) {
  if (t.problem.unlimited_device) {
    for (const ResourceObject& o : t.manifest().objects)
      if (is_weight_object_kind(o.kind)) d->walk.keep[size_t(o.id)] = Keep::resident;
    if (t.variant.kv_indexed)
      for (const auto& [visit, ids] : strata_kv(t))
        for (int id : ids) d->walk.keep[size_t(id)] = Keep::resident;
    return;
  }
  if (!fits_device(t, before)) return;  // the state alone passes the budget
  const RoundReads reads(t);
  const WeightRoom room = weight_room(t, *d, before);
  const uint64_t kv_room =
      t.facts.indexed_kv_bytes > t.facts.draft_kv_bytes ? t.facts.indexed_kv_bytes - t.facts.draft_kv_bytes : 0;
  std::vector<HeldWeight> chosen;
  if (t.work().force_host_compute || !search_weights(t, reads, room, kv_room, index, d, &chosen))
    knapsack_weights(t, reads, room, kv_room, d, &chosen);
  if (t.state().decode_experts >= 0) cap_experts(t, t.state().decode_experts, &chosen);
  share_room_among_caches(t, d, &chosen);
  hold_within_budget(t, std::move(chosen), d);
  if (t.variant.kv_indexed && !d->draft_demoted) hold_exact_kv_too(t, d);
}

}  // namespace flyx::plan
