// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency_solver.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "core/plan/hardware_speeds.h"
#include "core/plan/host_tier_allocator.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/series_bound.h"
#include "core/plan/time_source.h"

namespace flyx::plan {
namespace {

using interfaces::ManifestOrder;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::StepUse;
using interfaces::WorkStage;

constexpr double kMsEps = 1e-9;

// Host DDR bytes each transfer lane moves per payload byte: the CPU staging thread reads a pageable byte and writes
// it into the pinned ring (2); the PCIe copy stream reads (H2D) or writes (D2H) one pinned byte (1).
constexpr double kStageDdrBytesPerByte = 2.0;
constexpr double kCopyDdrBytesPerByte = 1.0;

// PrefillStepSpeeds::host_ddr_bytes_per_ms as priced. A finite positive value is a hard cap on the DDR bytes/ms the
// stage and copy lanes move together, and on either lane alone; it is never raised toward the lanes' own peaks.
// Zero, negative, or non-finite values turn the contention model off.
double host_ddr_cap(double host_ddr_bytes_per_ms) {
  return (host_ddr_bytes_per_ms > 0.0 && std::isfinite(host_ddr_bytes_per_ms)) ? host_ddr_bytes_per_ms : 0.0;
}

struct LanePayloadRates {
  double stage = 0.0;  // payload bytes/ms
  double copy = 0.0;
};

// Splits a host DDR cap between the running stage and copy jobs (uncontended payload rates; 0 = lane idle) by
// max-min water-filling over DDR bytes: when both fit, both keep their rates bit-for-bit; otherwise a lane whose
// demand is at most half the cap keeps it and the other lane takes all the rest (no share is left idle), else each
// gets half. One lane alone is still capped at the whole cap.
LanePayloadRates share_host_ddr(double ddr_cap, double stage_rate, double copy_rate) {
  LanePayloadRates r{stage_rate, copy_rate};
  if (!(ddr_cap > 0.0)) return r;
  const double stage_ddr = kStageDdrBytesPerByte * stage_rate;
  const double copy_ddr = kCopyDdrBytesPerByte * copy_rate;
  if (stage_ddr + copy_ddr <= ddr_cap) return r;
  const double half = 0.5 * ddr_cap;
  if (stage_ddr <= half) {
    r.copy = (ddr_cap - stage_ddr) / kCopyDdrBytesPerByte;
  } else if (copy_ddr <= half) {
    r.stage = (ddr_cap - copy_ddr) / kStageDdrBytesPerByte;
  } else {
    r.stage = half / kStageDdrBytesPerByte;
    r.copy = half / kCopyDdrBytesPerByte;
  }
  return r;
}

// Pass time one more staged (pageable) payload byte costs at least: the stage lane moves it at min(r_stage, cap / 2),
// and in a DDR-bound pass its two DDR bytes take 2 / cap (its H2D byte is paid by either host tier). HostTierAllocator
// only ranks benefit densities, which a constant per-byte cost leaves unchanged, so a cap too small for 2 / cap to be
// representable falls back to 1 / r_stage; price_walk_pass still enforces the cap and refuses such a pass.
double staged_byte_ms(double r_stage, double ddr_cap) {
  const double stage_ms = 1.0 / r_stage;
  if (!(ddr_cap > 0.0)) return stage_ms;
  const double ddr_ms = kStageDdrBytesPerByte / ddr_cap;
  return std::isfinite(ddr_ms) ? std::max(stage_ms, ddr_ms) : stage_ms;
}

uint64_t ceil_granules(uint64_t bytes, uint64_t gran) {
  if (bytes == 0 || gran == 0) return 0;
  return (bytes + gran - 1) / gran;
}

// The one-time publish map priced out of step 0: the streaming arena plus each resident object rounded to granules
// on its own (never the resident total rounded once). price_walk_pass publishes exactly this and the depth replay
// subtracts exactly this, so the two never disagree about how much of step 0's VMM is publish rather than pass
// time. 0 without a VMM model.
double publish_vmm_ms(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk,
                      const PrefillStepSpeeds& speeds) {
  if (!speeds.vmm.has_value() || !speeds.vmm->valid()) return 0.0;
  const uint64_t gran = speeds.vmm->granule_bytes;
  uint64_t pub_granules = ceil_granules(walk.stream_arena_bytes, gran);
  for (const auto& o : manifest.objects) {
    if (size_t(o.id) < plan.keep.size() && plan.keep[size_t(o.id)] == Keep::resident && o.bytes > 0) {
      pub_granules += ceil_granules(o.bytes, gran);
    }
  }
  return double(pub_granules) * (speeds.vmm->map_ms_per_granule + speeds.vmm->access_ms_per_granule);
}

uint64_t held_vram_of(const WalkResult& wr) {
  return wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
}

bool fits_budgets(const ResourceManifest& m, const WalkResult& wr, const PrefillBudgets& budgets) {
  return check_hand_plan_fit(wr, m, budgets, nullptr);
}

uint64_t private_ram_of(const WalkResult& wr) { return wr.host_peak_bytes + wr.private_pageable_bytes; }

// What a candidate is compared and checked by. Without a prefill pricing: its one walk over the solved manifest
// against input.budgets, field for field the rule the solver always used. With one: its quote over the work's passes,
// each pass against its own shape's budgets: peaks are the largest pass's, shortfalls the worst pass's, device room the
// tightest bounded pass's.
struct CandidateMeasure {
  bool from_quote = false;
  bool walked = false;  // peaks are whole: the walk is valid (one walk) / every pass walked (quote)
  bool usable = false;  // may be weighed by a repair: the walk priced (one walk) / walked (quote; time_gain decides)
  bool priced = false;  // keys hold a price: the walk priced (one walk) / the quote feasible
  PrefillQuoteKeys keys;  // better_keys order: time (move-in and return home once each), traffic, RAM, held, pinned
  bool device_fits = true;
  bool pinned_fits = true;
  bool ram_fits = true;
  bool device_bounded = false;  // some device budget applies
  uint64_t held_vram_bytes = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t private_ram_bytes = 0;
  uint64_t stage_ring_bytes = 0;
  uint64_t pageable_bytes = 0;
  uint64_t device_spare_bytes = 0;    // 0 when no device budget applies (the one-walk rule's reading)
  uint64_t pinned_deficit_bytes = 0;  // need past the pinned budget (0 when inside or unbounded)
  uint64_t ram_deficit_bytes = 0;
};

CandidateMeasure measure_walk(const WalkResult& wr, const PassTiming& t, const PrefillBudgets& b) {
  CandidateMeasure c;
  c.walked = wr.valid;
  c.usable = wr.valid && t.valid;
  c.priced = t.valid;
  c.keys = keys_of(t, wr);
  c.held_vram_bytes = held_vram_of(wr);
  c.pinned_peak_bytes = wr.host_peak_bytes;
  c.private_ram_bytes = private_ram_of(wr);
  c.stage_ring_bytes = wr.stage_ring_bytes;
  c.pageable_bytes = wr.pageable_bytes;
  c.device_bounded = b.device_bytes > 0;
  c.device_fits = b.device_bytes == 0 || c.held_vram_bytes <= b.device_bytes;
  c.pinned_fits = b.pinned_bytes == 0 || c.pinned_peak_bytes <= b.pinned_bytes;
  c.ram_fits = b.ram_bytes == 0 || c.private_ram_bytes <= b.ram_bytes;
  c.device_spare_bytes = b.device_bytes > c.held_vram_bytes ? b.device_bytes - c.held_vram_bytes : 0;
  c.pinned_deficit_bytes = c.pinned_fits ? 0 : c.pinned_peak_bytes - b.pinned_bytes;
  c.ram_deficit_bytes = c.ram_fits ? 0 : c.private_ram_bytes - b.ram_bytes;
  return c;
}

CandidateMeasure measure_quote(const PrefillQuote& q, const PrefillPricing& pricing) {
  CandidateMeasure c;
  c.from_quote = true;
  c.walked = q.valid;
  c.usable = q.valid;
  c.priced = q.feasible;
  c.keys = q.keys;
  c.device_fits = q.device_fits;
  c.pinned_fits = q.pinned_fits;
  c.ram_fits = q.ram_fits;
  c.held_vram_bytes = q.held_vram_bytes;
  c.pinned_peak_bytes = q.pinned_peak_bytes;
  c.private_ram_bytes = q.private_ram_bytes;
  c.stage_ring_bytes = q.stage_ring_bytes;
  c.pageable_bytes = q.pageable_bytes;
  bool spare_set = false;
  for (size_t k = 0; k < q.passes.size() && int(k) < pricing.passes(); ++k) {
    const PrefillPassPrice& p = q.passes[k];
    const PrefillBudgets& b = pricing.budgets(int(k));
    if (b.device_bytes > 0) {
      const uint64_t spare = b.device_bytes > p.held_vram_bytes ? b.device_bytes - p.held_vram_bytes : 0;
      c.device_spare_bytes = spare_set ? std::min(c.device_spare_bytes, spare) : spare;
      spare_set = true;
    }
    if (b.pinned_bytes > 0 && p.pinned_peak_bytes > b.pinned_bytes) {
      c.pinned_deficit_bytes = std::max(c.pinned_deficit_bytes, p.pinned_peak_bytes - b.pinned_bytes);
    }
    if (b.ram_bytes > 0 && p.private_ram_bytes > b.ram_bytes) {
      c.ram_deficit_bytes = std::max(c.ram_deficit_bytes, p.private_ram_bytes - b.ram_bytes);
    }
  }
  for (int k = 0; k < pricing.passes(); ++k) c.device_bounded = c.device_bounded || pricing.budgets(k).device_bytes > 0;
  return c;
}

// The time a candidate saves over `cur`. The one-walk rule subtracts the two walks' totals as it always did (callers
// gate cand.priced). A quote prices only feasible candidates: a priced one gains everything over an unpriced `cur`,
// and an unpriced one gains nothing.
constexpr double kUnpricedGainMs = 1e30;
double time_gain(const CandidateMeasure& cur, const CandidateMeasure& cand) {
  if (!cand.priced) return -kUnpricedGainMs;
  if (!cand.from_quote) return cur.keys.total_ms - cand.keys.total_ms;
  if (!cur.priced) return kUnpricedGainMs;
  return cur.keys.total_ms - cand.keys.total_ms;
}

// a before b (better_keys): every comparison of candidates, ring depths and shapes.
bool better_measure(const CandidateMeasure& a, const CandidateMeasure& b) {
  if (!a.priced) return false;
  if (!b.priced) return true;
  return better_keys(a.keys, b.keys);
}

struct ObjectMeta {
  int id = -1;
  uint64_t bytes = 0;
  int pull_count = 0;      // number of distinct non-consecutive runs (pulls) when streamed
  int first_use_step = -1; // earliest step using this object
  int last_use_step = -1;
  bool moves_off_other_phase = false;
  std::vector<int> run_start_steps;
};

struct EquivalenceClass {
  ObjectKind kind = ObjectKind::dense_weights;
  int owner_index = 0;
  uint64_t bytes = 0;
  int pull_count = 0;
  int first_use_step = -1;
  bool moves_off_other_phase = false;
  std::vector<int> run_start_steps;
  std::vector<int> object_ids;  // sorted ascending by part / id
};

std::vector<ObjectMeta> analyze_weight_objects(const ResourceManifest& m,
                                               const std::vector<uint8_t>& moves_off_other) {
  std::vector<ObjectMeta> meta(m.objects.size());
  std::vector<std::vector<int>> use_steps(m.objects.size());
  for (size_t s = 0; s < m.steps.size(); ++s) {
    for (const StepUse& u : m.steps[s].uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      auto& vec = use_steps[size_t(u.object)];
      if (vec.empty() || vec.back() != int(s)) vec.push_back(int(s));
    }
  }
  for (size_t i = 0; i < m.objects.size(); ++i) {
    meta[i].id = int(i);
    meta[i].bytes = m.objects[i].bytes;
    meta[i].moves_off_other_phase = (i < moves_off_other.size() && moves_off_other[i] != 0);
    const auto& steps = use_steps[i];
    if (!steps.empty()) {
      meta[i].first_use_step = steps.front();
      meta[i].last_use_step = steps.back();
      for (size_t k = 0; k < steps.size(); ++k) {
        if (k == 0 || steps[k] != steps[k - 1] + 1) {
          meta[i].run_start_steps.push_back(steps[k]);
        }
      }
      meta[i].pull_count = int(meta[i].run_start_steps.size());
    }
  }
  return meta;
}

// Every field of every use walk() reads: step, slice, read span, access, write span, in-place read bytes.
using UseSignature = std::vector<std::tuple<int, int, uint64_t, uint64_t, uint8_t, uint64_t, uint64_t, uint64_t>>;

// Every value of one weight object that walk(), price_walk_pass() and evaluate_residency() read, apart from identity
// and position (id, part, key, name, prior heat, and the expert range, which decides how streamed neighbours coalesce
// in the stream arena). Equal keys do not make members interchangeable: coalescing, and object order where arena
// packing and the lane FIFOs break ties, can price two choices of r residents apart. So the member search enumerates
// every subset of a class, and the class-count search (first r members in part order) is not exact (see
// ResidencySolverResult::search_method). Each field takes one or two values across a layer's identical expert groups,
// so they stay one class rather than thousands.
struct WeightClassKey {
  uint8_t kind = 0;
  uint8_t owner_kind = 0;
  int owner_index = 0;
  uint64_t bytes = 0;
  int slices = 1;
  uint8_t persistent = 0;
  uint64_t prior_host_valid_bytes = 0;
  uint8_t moves_off_other_phase = 0;
  uint8_t decode_resident = 0;        // priced as decode copy-back / tail preload when not resident in prefill
  int8_t fixed_tier = -1;             // live host tier (0 pinned, 1 pageable); -1 while the solver picks tiers
  uint8_t pinned_in_other_phase = 0;  // must-pin input of the tier split, read only while the solver picks tiers
  uint8_t move_in_source = 0;         // where the valid copy starts (ResidencySolverInput::move_in_source)
  int tail_run = -1;                  // run inside a mixed-size tail-preload bucket (see build_weight_classes)
  UseSignature uses;

  auto fields() const {
    return std::tie(kind, owner_kind, owner_index, bytes, slices, persistent, prior_host_valid_bytes,
                    moves_off_other_phase, decode_resident, fixed_tier, pinned_in_other_phase, move_in_source,
                    tail_run, uses);
  }
  friend bool operator<(const WeightClassKey& a, const WeightClassKey& b) { return a.fields() < b.fields(); }
  friend bool operator==(const WeightClassKey& a, const WeightClassKey& b) { return a.fields() == b.fields(); }
};

std::vector<EquivalenceClass> build_weight_classes(const ResourceManifest& m, const std::vector<ObjectMeta>& meta,
                                                   const ResidencySolverInput& input) {
  const size_t n = m.objects.size();
  auto flag = [](const std::vector<uint8_t>& mask, size_t id) -> uint8_t {
    return id < mask.size() && mask[id] != 0 ? 1 : 0;
  };
  const bool tiers_fixed = input.fixed_host_pageable.size() == n;
  std::vector<std::optional<WeightClassKey>> keys(n);
  for (const ResourceObject& o : m.objects) {
    const size_t id = size_t(o.id);
    if (!is_weight_object_kind(o.kind) || o.bytes == 0) continue;
    if (flag(input.must_be_resident, id)) continue;  // always resident: nothing to search
    if (meta[id].pull_count == 0) continue;          // unused weight object in this pass
    WeightClassKey k;
    k.kind = uint8_t(o.kind);
    k.owner_kind = uint8_t(o.owner.kind);
    k.owner_index = o.owner.index;
    k.bytes = o.bytes;
    k.slices = o.slices;
    k.persistent = o.persistent ? 1 : 0;
    k.prior_host_valid_bytes = o.prior_host_valid_bytes;
    k.moves_off_other_phase = meta[id].moves_off_other_phase ? 1 : 0;
    k.decode_resident = flag(input.decode_resident_in_other_phase, id);
    k.fixed_tier = tiers_fixed ? int8_t(flag(input.fixed_host_pageable, id)) : int8_t(-1);
    k.pinned_in_other_phase = tiers_fixed ? 0 : flag(input.pinned_in_other_phase, id);
    k.move_in_source = id < input.move_in_source.size() ? input.move_in_source[id] : 0;
    keys[id] = std::move(k);
  }
  for (size_t s = 0; s < m.steps.size(); ++s) {
    for (const StepUse& u : m.steps[s].uses) {
      if (u.object < 0 || size_t(u.object) >= n || !keys[size_t(u.object)]) continue;
      keys[size_t(u.object)]->uses.push_back({int(s), u.slice, u.offset, u.bytes, uint8_t(u.access), u.write_bytes,
                                              u.write_offset, u.read_in_place_bytes});
    }
  }
  // price_walk_pass overlaps decode-only weights into idle VRAM first-fit, in (pageable, non-expert, last use step, id)
  // order. Inside a bucket that mixes sizes, which members of a class stay streamed changes the size sequence
  // first-fit sees, so members are exchangeable only along a run that no other bucket member interrupts in id order.
  // The bucket ignores the tier while the solver picks tiers (a coarser bucket only splits more). Buckets of one size,
  // such as a layer's equal expert groups, stay whole.
  if (!input.decode_resident_in_other_phase.empty()) {
    using TailBucket = std::tuple<uint8_t, int, int8_t>;  // (non-expert, last use step, fixed tier or -1)
    std::map<TailBucket, std::vector<size_t>> buckets;    // ids ascending
    for (size_t id = 0; id < n; ++id) {
      if (!keys[id] || keys[id]->decode_resident == 0) continue;
      const ObjectKind kind = m.objects[id].kind;
      const uint8_t non_expert = (kind != ObjectKind::expert_group && kind != ObjectKind::drafter_weights) ? 1 : 0;
      buckets[{non_expert, meta[id].last_use_step, keys[id]->fixed_tier}].push_back(id);
    }
    for (const auto& [bucket, ids] : buckets) {
      const uint64_t b0 = m.objects[ids.front()].bytes;
      if (std::all_of(ids.begin(), ids.end(), [&](size_t id) { return m.objects[id].bytes == b0; })) continue;
      std::vector<int> runs(ids.size(), 0);
      for (size_t i = 1; i < ids.size(); ++i) {
        runs[i] = runs[i - 1] + (*keys[ids[i]] == *keys[ids[i - 1]] ? 0 : 1);
      }
      for (size_t i = 0; i < ids.size(); ++i) keys[ids[i]]->tail_run = runs[i];
    }
  }
  std::map<WeightClassKey, size_t> class_map;
  std::vector<EquivalenceClass> classes;
  for (const ResourceObject& o : m.objects) {
    if (!keys[size_t(o.id)]) continue;
    const ObjectMeta& om = meta[size_t(o.id)];
    const int owner_idx = (o.owner.kind == OwnerKind::layer) ? o.owner.index : -1;
    WeightClassKey& key = *keys[size_t(o.id)];
    auto it = class_map.find(key);
    if (it == class_map.end()) {
      EquivalenceClass c;
      c.kind = o.kind;
      c.owner_index = owner_idx;
      c.bytes = o.bytes;
      c.pull_count = om.pull_count;
      c.first_use_step = om.first_use_step;
      c.moves_off_other_phase = om.moves_off_other_phase;
      c.run_start_steps = om.run_start_steps;
      c.object_ids.push_back(o.id);
      class_map.emplace(std::move(key), classes.size());
      classes.push_back(std::move(c));
    } else {
      classes[it->second].object_ids.push_back(o.id);
    }
  }
  for (auto& c : classes) {
    std::sort(c.object_ids.begin(), c.object_ids.end(), [&](int a, int b) {
      if (m.objects[size_t(a)].part != m.objects[size_t(b)].part)
        return m.objects[size_t(a)].part < m.objects[size_t(b)].part;
      return a < b;
    });
  }
  // Deterministic class ordering: first use step, kind, owner_index, first object id.
  std::sort(classes.begin(), classes.end(), [](const EquivalenceClass& a, const EquivalenceClass& b) {
    if (a.first_use_step != b.first_use_step) return a.first_use_step < b.first_use_step;
    if (a.kind != b.kind) return int(a.kind) < int(b.kind);
    if (a.owner_index != b.owner_index) return a.owner_index < b.owner_index;
    return a.object_ids.front() < b.object_ids.front();
  });
  return classes;
}

struct RowResultMeta {
  int id = -1;
  uint64_t bytes = 0;
  uint64_t traffic_saved_bytes = 0;  // exact D2H + H2D eliminated when hold_between_uses == 1
  double traffic_density = 0.0;      // traffic_saved_bytes / bytes
  int first_use_step = -1;
  int last_use_step = -1;
};

// Finds all row_result objects that spill across at least one non-consecutive step gap when hold_between_uses == 0.
std::vector<RowResultMeta> analyze_row_result_objects(const ResourceManifest& m) {
  std::map<std::pair<int, int>, std::vector<std::pair<int, uint64_t>>> slice_uses;  // (obj, slice) -> [(step, bytes)]
  for (size_t s = 0; s < m.steps.size(); ++s) {
    for (const StepUse& u : m.steps[s].uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      if (m.objects[size_t(u.object)].kind != ObjectKind::row_result) continue;
      const uint64_t b = u.bytes > 0 ? u.bytes : u.write_bytes;
      if (b == 0) continue;
      auto& vec = slice_uses[{u.object, u.slice}];
      if (!vec.empty() && vec.back().first == int(s)) {
        vec.back().second = std::max(vec.back().second, b);
      } else {
        vec.push_back({int(s), b});
      }
    }
  }
  std::map<int, RowResultMeta> by_obj;
  for (const auto& [key, uses] : slice_uses) {
    const int id = key.first;
    int runs = 0;
    uint64_t max_b = 0;
    for (size_t i = 0; i < uses.size(); ++i) {
      max_b = std::max(max_b, uses[i].second);
      if (i == 0 || uses[i].first != uses[i - 1].first + 1) ++runs;
    }
    if (runs <= 1) continue;  // contiguous single run: hold_between_uses has no effect
    auto& rm = by_obj[id];
    if (rm.id < 0) {
      rm.id = id;
      rm.bytes = m.objects[size_t(id)].bytes;
      rm.first_use_step = uses.front().first;
      rm.last_use_step = uses.back().first;
    } else {
      rm.first_use_step = std::min(rm.first_use_step, uses.front().first);
      rm.last_use_step = std::max(rm.last_use_step, uses.back().first);
    }
    // 1 write-back (D2H) + (runs - 1) re-pulls (H2D) eliminated for this slice when held.
    rm.traffic_saved_bytes += uint64_t(runs) * max_b;
  }
  std::vector<RowResultMeta> out;
  out.reserve(by_obj.size());
  for (auto& [id, rm] : by_obj) {
    if (rm.bytes == 0) continue;
    rm.traffic_density = double(rm.traffic_saved_bytes) / double(rm.bytes);
    out.push_back(rm);
  }
  // Highest traffic saved per byte first (AttnRes/Ouro long-bank vectors first, then sequential).
  std::sort(out.begin(), out.end(), [](const RowResultMeta& a, const RowResultMeta& b) {
    if (a.traffic_density != b.traffic_density) return a.traffic_density > b.traffic_density;
    if (a.first_use_step != b.first_use_step) return a.first_use_step < b.first_use_step;
    return a.id < b.id;
  });
  return out;
}

struct EvaluatedPlan {
  WalkPlan wp;
  WalkResult wr;       // wp walked over the solved manifest: the decisions' own walk, what an allocator projects from
  PassTiming timing;   // wr priced alone: what is compared without a pricing; with one, only the knapsack's stall map
  bool feasible = false;
  // The walk budget refused a walk this candidate needed (its source walk, a fallback walk, or a pass walk of its
  // quote): the candidate was not fully evaluated, so it is neither feasible nor proven infeasible, and the caller
  // stops the search instead of enumerating on.  A complete candidate evaluated before the cap keeps its values.
  bool budget_truncated = false;
  CandidateMeasure meas;
  std::shared_ptr<const PrefillQuote> quote;  // with a pricing: the candidate's quote (`first` cleared, shared on copy)
};

// How one solved shape walks and measures its candidates (built once per shape).
struct CandidatePricer {
  WalkOptions wopt;                         // the pricing's walk_options() when set, else the solver's own
  PrefillWalkBudget* budget = nullptr;      // the solve's one shared walk budget (nullptr: unlimited, uncounted here)
  const PrefillPricing* pricing = nullptr;  // nullptr: the one-walk rule against input.budgets
  bool source_timing = true;                // price wr alone too (always without a pricing; the knapsack with one)
  uint64_t policy_device_bytes = 0;         // the device budget the KV placement policy reads (the tightest pass's)
};

// Given resident counts `res_counts` per equivalence class, per-object `hold_flags` (hold_between_uses for
// row_result), and a fixed (pull_ahead, stage_ahead), picks the optimal pinned vs pageable assignment for the
// remaining streamed weight objects under budgets.pinned_bytes. A class's residents are its first res_counts[g]
// members in part order, unless `resident_members` (one flag per object, the member search) names them exactly.
EvaluatedPlan evaluate_residency(const ResourceManifest& m, const std::vector<EquivalenceClass>& classes,
                                 const std::vector<ObjectMeta>& meta, const std::vector<int>& res_counts,
                                 const std::vector<uint8_t>& hold_flags, int pull_ahead, int stage_ahead,
                                 const ResidencySolverInput& input, const CandidatePricer& pricer,
                                 const std::vector<uint8_t>* resident_members = nullptr) {
  const WalkOptions& base_wopt = pricer.wopt;
  auto is_resident_member = [&](const EquivalenceClass& c, int k, int r) {
    return resident_members ? (*resident_members)[size_t(c.object_ids[size_t(k)])] != 0 : k < r;
  };
  WalkPlan wp = floor_plan(m);
  wp.pull_ahead = pull_ahead;
  wp.stage_ahead = stage_ahead;
  wp.host_pageable.assign(m.objects.size(), 0);
  wp.ownership.assign(m.objects.size(), OwnershipPolicy::keep_host_for_streaming);
  if (hold_flags.size() == m.objects.size()) {
    wp.hold_between_uses = hold_flags;
  }
  if (!input.moves_off_device_in_other_phase.empty()) {
    wp.moves_off_device_in_other_phase = input.moves_off_device_in_other_phase;
  }
  // Session-permanent resident objects (no host copy) must always stay Keep::resident with 0 host backing.
  if (input.must_be_resident.size() == m.objects.size()) {
    for (size_t id = 0; id < m.objects.size(); ++id) {
      if (input.must_be_resident[id] != 0) {
        wp.keep[id] = Keep::resident;
        wp.ownership[id] = OwnershipPolicy::single_copy;
        if (id < wp.moves_off_device_in_other_phase.size()) wp.moves_off_device_in_other_phase[id] = 0;
      }
    }
  }
  // Keep session KV and recurrent states resident on GPU during prefill when decode also keeps them resident
  // and VRAM comfortably fits their active demand-paged footprint (eliminates phantom host pinned/RAM charges
  // and avoids redundant KV D2H/H2D round-trips).
  const uint64_t kv_gran = base_wopt.vmm ? base_wopt.vmm->granule_bytes : base_wopt.held_granule_bytes;
  if (input.decode_resident_in_other_phase.size() == m.objects.size()) {
    uint64_t kv_res_bytes = 0;
    for (const auto& o : m.objects) {
      if ((o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) &&
          input.decode_resident_in_other_phase[size_t(o.id)] != 0) {
        kv_res_bytes += active_state_committed_bytes(m, o.id, kv_gran);
      }
    }
    if (kv_res_bytes > 0 &&
        (pricer.policy_device_bytes == 0 || kv_res_bytes <= (pricer.policy_device_bytes * 2u) / 3u)) {
      for (const auto& o : m.objects) {
        if ((o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) &&
            input.decode_resident_in_other_phase[size_t(o.id)] != 0) {
          wp.keep[size_t(o.id)] = Keep::resident;
          wp.ownership[size_t(o.id)] = OwnershipPolicy::single_copy;
        }
      }
    }
  }

  std::vector<int> streamed_weights;
  for (size_t g = 0; g < classes.size(); ++g) {
    const auto& c = classes[g];
    const int r = res_counts[g];
    for (int k = 0; k < int(c.object_ids.size()); ++k) {
      const int id = c.object_ids[size_t(k)];
      if (is_resident_member(c, k, r)) {
        wp.keep[size_t(id)] = Keep::resident;
        // Single-copy when not explicitly pinned to legacy double-copy moves_off_device_in_other_phase. Under the
        // shared phase pool (decode_held_peak_bytes > 0), keep host copies on phase=0 resident weights first so
        // width/phase changes never pay D2H eviction + VMM churn, falling back to single_copy below only if host
        // RAM or pinned budgets actually require freeing their host backing (e.g. 384K-1M contexts).
        if ((input.single_copy_experts && c.kind == ObjectKind::expert_group) ||
            (input.moves_off_device_in_other_phase.empty() && input.decode_held_peak_bytes == 0)) {
          wp.ownership[size_t(id)] = OwnershipPolicy::single_copy;
        }
      } else {
        // Pinned embed_weights reads only the prompt's looked-up rows in-place (read_in_place_bytes << full vocab
        // table), eliminating a ~490 MiB pull_before_first cold-start stall on step 0 without consuming stream_arena.
        bool use_host_read_embed = false;
        if (c.kind == ObjectKind::embed_weights && input.fixed_host_pageable.size() == m.objects.size() &&
            input.fixed_host_pageable[size_t(id)] == 0 && m.objects[size_t(id)].bytes > 0) {
          uint64_t ip_bytes = 0;
          bool has_ip = false;
          for (const auto& st : m.steps) {
            for (const auto& u : st.uses) {
              if (u.object == id && u.read_in_place_bytes > 0) {
                ip_bytes += u.read_in_place_bytes;
                has_ip = true;
              }
            }
          }
          if (has_ip && ip_bytes < m.objects[size_t(id)].bytes / 2u) {
            use_host_read_embed = true;
          }
        }
        if (use_host_read_embed) {
          wp.keep[size_t(id)] = Keep::host_read;
          wp.ownership[size_t(id)] = OwnershipPolicy::keep_host_for_streaming;
        } else {
          wp.keep[size_t(id)] = Keep::streamed;
          wp.ownership[size_t(id)] = OwnershipPolicy::keep_host_for_streaming;
          streamed_weights.push_back(id);
        }
      }
    }
  }

  const uint64_t move_in_gran = move_in_granule_bytes(input.speeds.vmm, input.held_granule_bytes);
  // A fallback cut short by the budget must not let the caller read the earlier (complete) candidate as the
  // leaf's whole evaluation: latch the refusal onto whatever this evaluation finally returns.
  auto latch_truncation = [&](EvaluatedPlan& ev) {
    if (pricer.budget && pricer.budget->exhausted) ev.budget_truncated = true;
  };
  auto eval_wp = [&](const WalkPlan& cand_wp) -> EvaluatedPlan {
    EvaluatedPlan ev;
    ev.wp = cand_wp;
    // Charge at the call site, before the walk: a walk() that refuses still counts, and at the cap this walk is
    // not made at all (the candidate comes back truncated, proven neither feasible nor infeasible).
    if (pricer.budget && !pricer.budget->take()) {
      ev.budget_truncated = true;
      return ev;
    }
    ev.wr = walk(m, cand_wp, base_wopt);
    if (ev.wr.valid && pricer.source_timing) {
      DecodeTransitionContext trans;
      trans.decode_resident_in_other_phase = input.decode_resident_in_other_phase;
      trans.decode_held_peak_bytes = input.decode_held_peak_bytes;
      trans.held_granule_bytes = base_wopt.held_granule_bytes;
      ev.timing = price_walk_pass(m, cand_wp, ev.wr, input.speeds,
                                  input.decode_resident_in_other_phase.empty() ? nullptr : &trans);
      // Every candidate (each fallback below included) carries its move from the bound layout before anything
      // compares it: one pass over the per-shape code vector, no map. A pricing quotes its own move-in instead.
      if (ev.timing.valid && input.price_move_in && !pricer.pricing) {
        ev.timing.move_in = count_move_in(m, cand_wp, input.move_in_source, input.must_be_resident,
                                          input.move_in_outside, move_in_gran, input.pack_resident_weights_in_pool);
        ev.timing.move_in.ms = price_move_in_ms(ev.timing.move_in, input.speeds);
        ev.timing.total_ms += ev.timing.move_in.ms;
      }
    }
    if (!pricer.pricing) {
      ev.feasible = ev.wr.valid && ev.timing.valid && fits_budgets(m, ev.wr, input.budgets);
      ev.meas = measure_walk(ev.wr, ev.timing, input.budgets);
      return ev;
    }
    // Quoted over every pass before anything compares it. A one-pass split whose manifest is `m` reuses ev.wr (walked
    // under the pricing's own options); only the numbers and each pass's price are kept.
    if (!ev.wr.valid) return ev;  // unmeasured: walked, usable and priced all false
    WalkSource src;
    src.phase = 0;
    src.walk_plan = &ev.wp;
    src.manifest = &m;
    src.shape = input.shape;
    PrefillQuote q;
    try {
      // The quote charges its own pass walks to the same budget at their call sites (the reused source walk above
      // is charged once, there); a quote stopped mid-way by the budget is partial and never feasible.
      q = pricer.pricing->quote(src, &ev.wr, &base_wopt, pricer.budget);
    } catch (const std::exception& e) {
      q = PrefillQuote{};
      q.fail_kind = ResidencyFailKind::other;
      q.error = std::string("prefill quote threw: ") + e.what();
    }
    if (q.budget_exhausted) ev.budget_truncated = true;
    q.first = PrefillFirstPass{};
    ev.meas = measure_quote(q, *pricer.pricing);
    ev.feasible = q.feasible;
    ev.quote = std::make_shared<const PrefillQuote>(std::move(q));
    return ev;
  };

  // 0. If live runtime HostSlabs have already locked each object's host tier (pinned vs pageable),
  //    honor those exact tiers directly in ONE walk (zero tier mismatches, zero host-tier re-search).
  if (input.fixed_host_pageable.size() == m.objects.size()) {
    wp.host_pageable = input.fixed_host_pageable;
    bool any_streamed_pageable = false;
    for (size_t id = 0; id < m.objects.size(); ++id) {
      if (wp.keep[id] == Keep::host_read) wp.host_pageable[id] = 0;
      if (wp.keep[id] == Keep::streamed && wp.host_pageable[id] != 0) any_streamed_pageable = true;
    }
    if (!any_streamed_pageable) {
      wp.stage_ahead = 0;
    } else if (wp.stage_ahead <= 0) {
      wp.stage_ahead = std::max(pull_ahead, 1);
    }
    EvaluatedPlan ev = eval_wp(wp);
    // If keeping host copies on phase=0 resident weights overflowed pinned or RAM budget, reclaim their host
    // backing via OwnershipPolicy::single_copy (exact M3 tight-RAM behavior on 384K-1M contexts).
    if (!ev.feasible && ev.meas.walked && input.moves_off_device_in_other_phase.empty() &&
        input.decode_held_peak_bytes > 0 && ev.meas.device_fits) {
      WalkPlan wp_sc = wp;
      bool any_flipped = false;
      for (size_t g = 0; g < classes.size(); ++g) {
        const auto& c = classes[g];
        const int r = res_counts[g];
        for (int k = 0; k < int(c.object_ids.size()); ++k) {
          if (!is_resident_member(c, k, r)) continue;
          const int id = c.object_ids[size_t(k)];
          if (wp_sc.ownership[size_t(id)] != OwnershipPolicy::single_copy) {
            wp_sc.ownership[size_t(id)] = OwnershipPolicy::single_copy;
            any_flipped = true;
          }
        }
      }
      if (any_flipped) {
        EvaluatedPlan ev_sc = eval_wp(wp_sc);
        if (ev_sc.feasible) return ev_sc;
        if (ev_sc.meas.walked && (ev_sc.meas.private_ram_bytes < ev.meas.private_ram_bytes ||
                                  ev_sc.meas.pinned_peak_bytes < ev.meas.pinned_peak_bytes)) {
          wp = std::move(wp_sc);
          ev = std::move(ev_sc);
        }
      }
    }
    // If host pinned/RAM budgets refused the plan (e.g., tight host RAM with stage_ahead=2 staging ring or
    // decode using Strata host_read KV while prefill has ample idle VRAM), first try halving stage_ahead to 1
    // (cuts stage_ring_bytes ~2x while keeping full overlap on wide prefill steps), then try keeping KV/recurrent
    // state resident on GPU during prefill.
    if (!ev.feasible && ev.meas.walked && ev.meas.device_fits) {
      if (wp.stage_ahead > 1) {
        WalkPlan wp_sa1 = wp;
        wp_sa1.stage_ahead = 1;
        EvaluatedPlan ev_sa1 = eval_wp(wp_sa1);
        if (ev_sa1.feasible) return ev_sa1;
        if (ev_sa1.meas.walked && ev_sa1.meas.private_ram_bytes < ev.meas.private_ram_bytes) {
          wp = std::move(wp_sa1);
          ev = std::move(ev_sa1);
        }
      }
      uint64_t all_kv_bytes = 0;
      bool any_non_res_kv = false;
      bool all_kv_decode_resident = !input.decode_resident_in_other_phase.empty();
      for (const auto& o : m.objects) {
        if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
          all_kv_bytes += active_state_committed_bytes(m, o.id, kv_gran);
          if (wp.keep[size_t(o.id)] != Keep::resident && o.bytes > 0) any_non_res_kv = true;
          if (o.kind == ObjectKind::kv_exact && o.bytes > 0 && !input.decode_resident_in_other_phase.empty() &&
              (size_t(o.id) >= input.decode_resident_in_other_phase.size() ||
               input.decode_resident_in_other_phase[size_t(o.id)] == 0)) {
            all_kv_decode_resident = false;
          }
        }
      }
      // M1+M3: Try spilling streamed kv_exact write-backs to PageablePool FIRST (0 pinned KV bytes, 0 fixed-VA
      // VRAM conflict with decode layout's shared phase pool!).
      if (any_non_res_kv) {
        WalkPlan wp_pg_kv = wp;
        bool flipped = false;
        for (const auto& o : m.objects) {
          if (o.kind == ObjectKind::kv_exact && wp_pg_kv.keep[size_t(o.id)] == Keep::streamed &&
              wp_pg_kv.host_pageable[size_t(o.id)] == 0) {
            wp_pg_kv.host_pageable[size_t(o.id)] = 1;
            flipped = true;
          }
        }
        if (flipped) {
          if (wp_pg_kv.stage_ahead <= 0) wp_pg_kv.stage_ahead = 1;
          EvaluatedPlan ev_pg_kv = eval_wp(wp_pg_kv);
          if (ev_pg_kv.feasible) return ev_pg_kv;
          if (ev_pg_kv.meas.walked && ev_pg_kv.meas.pinned_peak_bytes < ev.meas.pinned_peak_bytes) {
            ev = std::move(ev_pg_kv);
          }
        }
      }
      // Only promote kv_exact to VRAM-resident in prefill if decode also keeps it resident (or no decode layout
      // was provided), avoiding fixed-VA KV pins colliding with a Strata decode shared pool at 384K-1M.
      if (any_non_res_kv && (input.decode_resident_in_other_phase.empty() || all_kv_decode_resident) &&
          (pricer.policy_device_bytes == 0 || all_kv_bytes <= (pricer.policy_device_bytes * 2u) / 3u)) {
        WalkPlan wp_kv = wp;
        for (const auto& o : m.objects) {
          if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
            wp_kv.keep[size_t(o.id)] = Keep::resident;
            wp_kv.ownership[size_t(o.id)] = OwnershipPolicy::single_copy;
          }
        }
        EvaluatedPlan ev_kv = eval_wp(wp_kv);
        if (ev_kv.feasible) return ev_kv;
      }
    }
    latch_truncation(ev);
    return ev;
  }

  // 1. Try all streamed weights pinned first (0 staging time, 0 staging ring).
  EvaluatedPlan all_pinned = eval_wp(wp);
  if (!all_pinned.meas.walked) {
    latch_truncation(all_pinned);
    return all_pinned;
  }
  // M1+M3: When streamed kv_exact overflows pinned_bytes (384K-1M), move streamed kv_exact to PageablePool first
  // so weights can stay pinned and prefill keeps wide 16K shapes without pinned OOM.
  if (!all_pinned.meas.pinned_fits) {
    bool flipped_kv = false;
    WalkPlan wp_pg_kv = wp;
    for (const auto& o : m.objects) {
      if (o.kind == ObjectKind::kv_exact && wp_pg_kv.keep[size_t(o.id)] == Keep::streamed &&
          wp_pg_kv.host_pageable[size_t(o.id)] == 0) {
        wp_pg_kv.host_pageable[size_t(o.id)] = 1;
        flipped_kv = true;
      }
    }
    if (flipped_kv) {
      if (wp_pg_kv.stage_ahead <= 0) wp_pg_kv.stage_ahead = std::max(pull_ahead, 1);
      EvaluatedPlan ev_pg_kv = eval_wp(wp_pg_kv);
      if (ev_pg_kv.meas.walked && ev_pg_kv.meas.pinned_peak_bytes < all_pinned.meas.pinned_peak_bytes) {
        wp = std::move(wp_pg_kv);
        all_pinned = std::move(ev_pg_kv);
      }
    }
  }
  if (all_pinned.meas.pinned_fits || streamed_weights.empty()) {
    // No pageable weights needed: canonicalize stage_ahead to 0 when nothing is pageable.
    if (all_pinned.meas.pageable_bytes == 0 && wp.stage_ahead != 0) {
      all_pinned.wp.stage_ahead = 0;
    }
    latch_truncation(all_pinned);
    return all_pinned;
  }

  // 2. Some streamed weights must live in pageable RAM.
  //    Delegate tier splitting to HostTierAllocator::solve_prefill (Class 1) using staging + DDR5 relief benefit
  //    density so startup-critical and highest-traffic weights stay in Pinned RAM.
  const bool has_pin_mask = input.pinned_in_other_phase.size() == m.objects.size();
  auto is_session_pinned = [&](int id) {
    return has_pin_mask && id >= 0 && size_t(id) < input.pinned_in_other_phase.size() &&
           input.pinned_in_other_phase[size_t(id)] != 0;
  };
  // A use below pull + stage stages before the pass. 64-bit: an explicit stage depth may be as deep as INT_MAX.
  const int64_t stage_eff = stage_ahead > 0 ? int64_t(stage_ahead) : int64_t(pull_ahead);
  const int64_t startup_cutoff = int64_t(pull_ahead) + stage_eff;
  const double r_stage_est = (input.speeds.stage_bytes_per_ms > 0.0) ? input.speeds.stage_bytes_per_ms
                                                                     : std::max(input.speeds.pcie_h2d_bytes_per_ms, 1.0);
  // Same lane model as price_walk_pass: a pinned home saves the staged byte's stage-lane time under the hard DDR cap.
  const double per_byte_stage_benefit =
      staged_byte_ms(r_stage_est, host_ddr_cap(input.speeds.host_ddr_bytes_per_ms));

  PrefillTierRequest tier_req;
  tier_req.num_objects = m.objects.size();
  tier_req.pinned_budget_bytes = input.budgets.pinned_bytes;
  tier_req.pull_ahead = pull_ahead;
  tier_req.granule_bytes = input.held_granule_bytes;
  tier_req.candidates.reserve(streamed_weights.size());

  uint64_t streamed_total_bytes = 0;
  bool any_pageable_eligible = false;
  for (int id : streamed_weights) {
    const uint64_t b = m.objects[size_t(id)].bytes;
    streamed_total_bytes += b;
    const auto& om = meta[size_t(id)];
    const bool must_pin = is_session_pinned(id);
    if (!must_pin) any_pageable_eligible = true;
    HostTierCandidate c;
    c.id = id;
    c.logical_bytes = b;
    c.aligned_granule_bytes = HostTierAllocator::round_up_granule(b, tier_req.granule_bytes);
    c.access_bytes_per_pass = b * uint64_t(std::max(om.pull_count, 1));
    c.pinned_benefit_ms = double(c.access_bytes_per_pass) * per_byte_stage_benefit;
    c.must_be_pinned = must_pin;
    c.startup_critical = om.first_use_step >= 0 && int64_t(om.first_use_step) < startup_cutoff;
    c.first_use_step = om.first_use_step;
    c.tie_key = id;
    tier_req.candidates.push_back(c);
  }
  if (!any_pageable_eligible) {
    latch_truncation(all_pinned);
    return all_pinned;
  }
  // The all-pinned plan's pinned bytes besides its streamed weights, against one pinned budget: the one walk's, or with
  // a pricing the pass with the least room past its own base (P_k - B_k, compared as P_k + B_j < P_j + B_k).
  auto base_of = [&](uint64_t peak) { return peak >= streamed_total_bytes ? peak - streamed_total_bytes : 0; };
  tier_req.base_pinned_bytes = base_of(all_pinned.meas.pinned_peak_bytes);
  if (pricer.pricing && all_pinned.quote) {
    bool bound = false;
    for (size_t k = 0; k < all_pinned.quote->passes.size() && int(k) < pricer.pricing->passes(); ++k) {
      const uint64_t budget = pricer.pricing->budgets(int(k)).pinned_bytes;
      if (budget == 0) continue;
      const uint64_t base = base_of(all_pinned.quote->passes[k].pinned_peak_bytes);
      if (!bound || budget + tier_req.base_pinned_bytes < tier_req.pinned_budget_bytes + base) {
        tier_req.pinned_budget_bytes = budget;
        tier_req.base_pinned_bytes = base;
        bound = true;
      }
    }
  }

  PrefillTierResult tier_res = HostTierAllocator::solve_prefill(tier_req);

  if (tier_res.feasible) {
    WalkPlan cand_wp = wp;
    cand_wp.host_pageable = std::move(tier_res.is_pageable);
    EvaluatedPlan ev = eval_wp(cand_wp);
    if (ev.meas.walked && !ev.meas.pinned_fits) {
      // Exact walk ring (`compute_stage_ring_bytes`, pull-completion FIFO across batches) can exceed the
      // per-piece lower bound (pull_ahead + 1) * M when steps carry multiple pieces; re-pack using the
      // measured `ev.wr.stage_ring_bytes` before falling back to demotion.
      PrefillTierRequest repack_req = tier_req;
      repack_req.exact_ring_bytes_override = ev.meas.stage_ring_bytes;  // the largest pass's with a pricing
      repack_req.locked_max_pageable_piece = tier_res.chosen_max_pageable_piece;
      PrefillTierResult repack = HostTierAllocator::solve_prefill(repack_req);
      if (repack.feasible) {
        cand_wp.host_pageable = std::move(repack.is_pageable);
        ev = eval_wp(cand_wp);
      }
    }
    if (ev.meas.walked) {
      // Guard against any minor peak shift when pinned weights interact with transient row_results:
      // if host_peak_bytes still exceeds pinned_bytes, binary-search the smallest suffix of lowest-priority
      // pinned streamed weights to demote to pageable (O(log N) walks instead of O(N)).
      if (!ev.meas.pinned_fits) {
        std::vector<int> demote_ids;
        for (auto it = tier_res.priority_order.rbegin(); it != tier_res.priority_order.rend(); ++it) {
          const int id = *it;
          if (cand_wp.host_pageable[size_t(id)] == 0 &&
              m.objects[size_t(id)].bytes <= tier_res.chosen_max_pageable_piece) {
            demote_ids.push_back(id);
          }
        }
        if (!demote_ids.empty()) {
          auto eval_demote = [&](size_t k) {
            WalkPlan twp = cand_wp;
            for (size_t i = 0; i < k; ++i) twp.host_pageable[size_t(demote_ids[i])] = 1;
            return eval_wp(twp);
          };
          EvaluatedPlan all_demoted = eval_demote(demote_ids.size());
          if (!all_demoted.meas.walked || !all_demoted.meas.pinned_fits) {
            ev = std::move(all_demoted);
          } else {
            size_t lo = 1, hi = demote_ids.size();
            ev = std::move(all_demoted);
            while (lo < hi && !(pricer.budget && pricer.budget->exhausted)) {
              const size_t mid = lo + (hi - lo) / 2;
              EvaluatedPlan cand_d = eval_demote(mid);
              if (cand_d.meas.walked && cand_d.meas.pinned_fits) {
                hi = mid;
                ev = std::move(cand_d);
              } else {
                lo = mid + 1;
              }
            }
          }
        }
      }
      if (ev.meas.pinned_fits) {
        latch_truncation(ev);
        return ev;
      }
    }
  }

  // Even making all eligible streamed weights pageable didn't fit pinned_bytes: return the walk so callers see
  // the exact shortfall.
  WalkPlan all_pg = wp;
  for (int id : tier_res.priority_order) all_pg.host_pageable[size_t(id)] = 1;
  return eval_wp(all_pg);
}

// Writes the solved plan as a plan file (out->hand_plan, out->plan_json) and reads the text back once: it must parse,
// name the solved shape and rebuild on `m` every decision a file states (same_hand_plan_decisions).  Runs once for
// the plan a solve returns, never per candidate.  A decision no file can state, or text that reads back as another
// plan, fails the solve (ok false, empty plan_json) instead of exporting a file whose meaning differs from the solve.
void emit_hand_plan(const ResourceManifest& m, const ResidencySolverInput& input, const HandPlanShape& shape,
                    ResidencySolverResult* out) {
  auto refuse = [out](const std::string& why) {
    out->ok = false;
    out->fail_kind = ResidencyFailKind::other;
    out->error = "solve_prefill_residency: the solved plan cannot be written as a plan file: " + why;
    out->plan_json.clear();
  };
  std::ostringstream desc;
  desc << "Solved by " << out->search_method << ": held VRAM " << (double(out->held_vram_bytes) / double(1ull << 20))
       << " MiB, pinned peak " << (double(out->pinned_peak_bytes) / double(1ull << 20)) << " MiB, private host RAM "
       << (double(out->private_host_ram_bytes) / double(1ull << 20)) << " MiB, priced pass " << out->timing.pass_ms
       << " ms, decode_copy " << out->timing.decode_copy_back_ms << " ms, kv_reload " << out->timing.kv_reload_ms
       << " ms, trans_vmm " << out->timing.transition_vmm_ms << " ms, TTFT " << out->timing.ttft_ms << " ms";
  std::string why;
  if (!export_hand_plan(m, out->walk_plan, shape, input.plan_name, input.model_name, desc.str(),
                        &out->hand_plan, &out->plan_json, &why)) refuse(why);
}

const char* keep_word(Keep k) {
  switch (k) {
    case Keep::resident: return "resident";
    case Keep::streamed: return "streamed";
    case Keep::lent: return "lent";
    case Keep::host_read: return "host_read";
  }
  return "streamed";
}

}  // namespace

bool is_weight_object_kind(ObjectKind kind) {
  return kind == ObjectKind::dense_weights || kind == ObjectKind::expert_group ||
         kind == ObjectKind::embed_weights || kind == ObjectKind::head_weights ||
         kind == ObjectKind::drafter_weights;
}

uint64_t move_in_granule_bytes(const std::optional<VmmCostModel>& vmm, uint64_t held_granule_bytes) {
  if (vmm && vmm->valid()) return vmm->granule_bytes;
  return held_granule_bytes > 0 ? held_granule_bytes : (2ull << 20);
}

MoveInCost count_move_in(const ResourceManifest& m, const WalkPlan& wp, const std::vector<uint8_t>& source,
                         const std::vector<uint8_t>& must_be_resident, const MoveInCost& outside,
                         uint64_t granule_bytes, bool packed) {
  MoveInCost c = outside;  // residents outside the manifest leave under every candidate
  c.ms = 0.0;
  const bool source_known = source.size() == m.objects.size();
  for (const ResourceObject& o : m.objects) {
    if (!is_weight_object_kind(o.kind) || o.bytes == 0 || o.id < 0) continue;
    const size_t id = size_t(o.id);
    if (id < must_be_resident.size() && must_be_resident[id] != 0) continue;  // session-permanent: never moves
    const uint8_t src = source_known ? source[id] : kMoveInUnknown;
    if (src == kMoveInUnpriced || src == kMoveInDisk) continue;
    if (src == kMoveInUnknown) {
      c.unknown_bytes += o.bytes;
      c.estimated = true;
    }
    const bool resident = id < wp.keep.size() && wp.keep[id] == Keep::resident;
    const bool on_device = src == kMoveInDeviceCopy || src == kMoveInDeviceOnly;
    if (resident && !on_device) {
      const bool pageable = (id < wp.host_pageable.size() && wp.host_pageable[id] != 0) ||
                            (id < wp.host_tier.size() && wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE));
      (pageable ? c.h2d_pageable_bytes : c.h2d_pinned_bytes) += o.bytes;
      if (!packed) c.map_granules += ceil_granules(o.bytes, granule_bytes);
      ++c.entered_objects;
    } else if (!resident && on_device) {
      c.leave_bytes += o.bytes;
      if (!packed) c.unmap_granules += ceil_granules(o.bytes, granule_bytes);
      if (src == kMoveInDeviceOnly) {
        c.d2h_bytes += o.bytes;  // paged_runtime saves a single-copy retiree whole; it may move less (estimate)
        c.estimated = true;
      }
      ++c.left_objects;
    }
  }
  if (packed) {
    c.map_granules = ceil_granules(c.h2d_pinned_bytes + c.h2d_pageable_bytes, granule_bytes);
    c.unmap_granules = ceil_granules(c.leave_bytes, granule_bytes);
  }
  return c;
}

double price_move_in_ms(const MoveInCost& cost, const HardwareSpeeds& speeds) {
  TransitionBytes tr{};
  tr.h2d_pinned_bytes = cost.h2d_pinned_bytes;
  tr.h2d_pageable_bytes = cost.h2d_pageable_bytes;
  tr.d2h_bytes = cost.d2h_bytes;  // vmm_granules stays 0: map and unmap are priced apart below
  double ms = speeds.price_transition_components(tr).total_ms;
  if (speeds.vmm && speeds.vmm->valid()) {
    ms += double(cost.map_granules) * (speeds.vmm->map_ms_per_granule + speeds.vmm->access_ms_per_granule) +
          double(cost.unmap_granules) * speeds.vmm->unmap_ms_per_granule;
  }
  return ms;
}

double price_move_in_ms(const MoveInCost& cost, const PrefillStepSpeeds& speeds) {
  // The rates price_walk_pass hands the same pricer, inverting build_step_speeds_from_hardware's fallbacks.
  HardwareSpeeds hs;
  hs.pcie_h2d_bytes_per_ms = speeds.pcie_h2d_bytes_per_ms;
  hs.pcie_d2h_bytes_per_ms = speeds.pcie_d2h_bytes_per_ms;
  hs.stage_bytes_per_ms = speeds.stage_bytes_per_ms;
  hs.decode_copy_bytes_per_ms = speeds.decode_pageable_copy_bytes_per_ms > 0.0 ? speeds.decode_pageable_copy_bytes_per_ms
                                                                              : speeds.stage_bytes_per_ms;
  hs.vmm = speeds.vmm;
  return price_move_in_ms(cost, hs);
}

// Roofline affine continuation strictly above the highest measured healthy point of a LogicalMeasurementSeries.
// Physics: t(w) = t_0 + c * w with t_0 >= 0 anchored at (hi.work, hi.max_ms). Because measured max_ms points carry
// non-negative timing jitter, any roofline that does not contradict an earlier upper-regime point (w_i, t_i) obeys
// t_hi - c * (w_hi - w_i) <= t_i, i.e., c >= (t_hi - t_i) / (w_hi - w_i). Taking the maximum secant over
// w_i in [hi.work / 8, hi.work) (at least the previous healthy point) ignores positive mid-point jitter bumps while
// preserving the measured fixed overhead t_0 >= 0 (clamping c <= hi.max_ms / hi.work for Varies::rows).
std::optional<double> extrapolate_series_above(const LogicalMeasurementSeries& ls, double w) {
  if (ls.healthy_indices.empty() || !(w > 0.0) || !std::isfinite(w)) return std::nullopt;
  const auto& hi = ls.points[ls.healthy_indices.back()];
  if (!(hi.work > 0.0) || !(hi.max_ms > 0.0) || w <= hi.work) return std::nullopt;

  double max_secant = -1.0;
  for (size_t k = 0; k + 1 < ls.healthy_indices.size(); ++k) {
    const auto& pt = ls.points[ls.healthy_indices[k]];
    const bool in_upper = (pt.work >= hi.work * 0.125 - 1e-9);
    const bool is_prev = (k + 2 == ls.healthy_indices.size());
    if (!in_upper && !is_prev) continue;
    if (pt.work < hi.work && pt.max_ms > 0.0) {
      const double sec = (hi.max_ms - pt.max_ms) / (hi.work - pt.work);
      if (sec > max_secant) max_secant = sec;
    }
  }

  double slope = (max_secant >= 0.0) ? max_secant : (hi.max_ms / hi.work);
  if (ls.varies == MeasurementSeries::Varies::rows) {
    slope = std::clamp(slope, 0.0, hi.max_ms / hi.work);
  } else {
    slope = std::max(0.0, slope);
  }
  const double ms = hi.max_ms + slope * (w - hi.work);
  if (!(ms > 0.0) || !std::isfinite(ms)) return std::nullopt;
  return ms;
}

bool matches_stage_scope(const LogicalMeasurementSeries& ls, const WorkStage& stage, int cpu_threads,
                         bool allow_l2_suffix) {
  if (ls.device != stage.device || ls.precision != stage.precision) return false;
  if (ls.device == WorkStage::Device::cpu && ls.cpu_threads != cpu_threads) return false;
  if (!(ls.dims == stage.dims)) return false;
  if (ls.kernel == stage.kernel) return true;
  if (allow_l2_suffix && ls.kernel == stage.kernel + "_l2") return true;
  return false;
}

bool extract_prefill_step_speeds(const ResourceManifest& manifest, const SpeedTable& speed, const StepWorkFn& step_work,
                                 double stage_bytes_per_ms, const std::optional<VmmCostModel>& vmm,
                                 PrefillStepSpeeds* out, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  if (!out) return fail("extract_prefill_step_speeds: null output");
  if (!step_work) return fail("extract_prefill_step_speeds: missing step_work callback");
  if (stage_bytes_per_ms < 0.0 || !std::isfinite(stage_bytes_per_ms))
    return fail("extract_prefill_step_speeds: stage_bytes_per_ms must be non-negative finite");
  if (vmm.has_value() && !vmm->valid()) return fail("extract_prefill_step_speeds: invalid VmmCostModel");

  TimeSource ts(speed, BatchKind::single);
  constexpr double kProbeBytes = 512.0 * 1024.0 * 1024.0;  // 512 MiB layer-scale probe
  const TransferBound h2d = ts.pcie_transfer_ms(WorkStage::Device::pcie_h2d, HostMemoryClass::pinned, kProbeBytes);
  if (!h2d.ok || !(h2d.ms > 0.0))
    return fail("extract_prefill_step_speeds: unmeasured pinned PCIe H2D rate: " + h2d.missing);
  const TransferBound d2h = ts.pcie_transfer_ms(WorkStage::Device::pcie_d2h, HostMemoryClass::pinned, kProbeBytes);
  if (!d2h.ok || !(d2h.ms > 0.0))
    return fail("extract_prefill_step_speeds: unmeasured pinned PCIe D2H rate: " + d2h.missing);

  // Largest fixed_rows measured for Varies::context_length series (e.g., 16384 when pricing 32768/65536 rows):
  // causal/windowed attention work over [ctx_pos, ctx_pos + R) is additive across sub-chunks of size <= max_ctx_rows.
  int max_ctx_rows = 0;
  for (const auto& ls : ts.index()) {
    if (ls.varies == MeasurementSeries::Varies::context_length && !ls.healthy_indices.empty()) {
      max_ctx_rows = std::max(max_ctx_rows, ls.fixed_rows);
    }
  }

  // A manifest that states no position: starts per (chunk, slice) summed from the request's first row.
  std::map<std::pair<int, int>, int> slice_rows;
  for (const auto& st : manifest.steps) {
    if (st.rows <= 0) continue;
    const std::pair<int, int> key{st.chunk, st.slice};
    auto it = slice_rows.find(key);
    if (it == slice_rows.end() || st.kind == interfaces::StepKind::layer) {
      slice_rows[key] = st.rows;
    }
  }
  std::map<std::pair<int, int>, int> slice_ctx_pos;
  int running_pos = 0;
  for (const auto& [key, r] : slice_rows) {
    slice_ctx_pos[key] = running_pos;
    running_pos += r;
  }

  auto try_extrapolate_stage = [&](const WorkStage& stage, double axis, int q_rows,
                                   bool* is_ctx_extrap) -> std::optional<double> {
    // 1. Exact fixed_rows Varies::context_length series with axis > max_measured_work (e.g. ctx > 33280).
    for (const auto& ls : ts.index()) {
      if (ls.varies != MeasurementSeries::Varies::context_length) continue;
      if (ls.fixed_rows != q_rows) continue;
      if (!matches_stage_scope(ls, stage, /*cpu_threads=*/1, /*allow_l2_suffix=*/false)) continue;
      if (auto ms = extrapolate_series_above(ls, axis)) {
        if (is_ctx_extrap) *is_ctx_extrap = true;
        return ms;
      }
    }
    // 2. Varies::rows series (GEMMs, router, embed) with axis > max_measured_work (e.g. rows > 16384).
    for (bool allow_l2 : {false, true}) {
      for (const auto& ls : ts.index()) {
        if (ls.varies != MeasurementSeries::Varies::rows) continue;
        if (!matches_stage_scope(ls, stage, /*cpu_threads=*/1, allow_l2)) continue;
        if (auto ms = extrapolate_series_above(ls, axis)) {
          if (is_ctx_extrap) *is_ctx_extrap = false;
          return ms;
        }
      }
    }
    return std::nullopt;
  };

  PrefillStepSpeeds res;
  res.pcie_h2d_bytes_per_ms = kProbeBytes / h2d.ms;
  res.pcie_d2h_bytes_per_ms = kProbeBytes / d2h.ms;
  res.stage_bytes_per_ms = stage_bytes_per_ms;
  res.vmm = vmm;
  res.step_compute_ms.assign(manifest.steps.size(), 0.0);

  for (size_t s = 0; s < manifest.steps.size(); ++s) {
    const auto& st = manifest.steps[s];
    const int rows = std::max(st.rows, 1);
    const auto pos_it = slice_ctx_pos.find({st.chunk, st.slice});
    const int ctx_pos = int(std::min<int64_t>(
        step_pricing_position(st, (pos_it != slice_ctx_pos.end()) ? pos_it->second : (st.slice * rows)),
        std::numeric_limits<int>::max()));
    const auto lw = step_work(int(s), rows, ctx_pos);
    if (!lw.has_value() || !lw->valid) {
      return fail("extract_prefill_step_speeds: step_work failed for step " + std::to_string(s) + " ('" + st.name +
                  "'): " + (lw.has_value() ? lw->error : "no LayerWork returned"));
    }
    double step_ms = 0.0;
    for (const WorkStage& stage : lw->stages) {
      if (stage.device != WorkStage::Device::gpu) continue;
      if (stage.stage_id == "kv_writeback" && stage.kernel.empty() && !(stage.flops > 0.0)) {
        // GPU KV writeback occurs inline inside the preceding mixer/attention write.
        continue;
      }
      const double axis = stage_work(stage);
      if (!(axis > 0.0)) continue;
      const int q_rows = stage.measurement_rows > 0 ? stage.measurement_rows : rows;
      StageBound sb = ts.stage_ms(stage, axis, /*cpu_threads=*/1, q_rows, ctx_pos, ctx_pos + q_rows,
                                  /*collect_basis=*/false);
      if (sb.ok) {
        if (sb.seg_tag == 1)
          ++res.stats.exact_stages;
        else
          ++res.stats.interpolated_stages;
        step_ms += sb.ms;
        continue;
      }

      bool is_ctx_extrap = false;
      if (auto ext = try_extrapolate_stage(stage, axis, q_rows, &is_ctx_extrap)) {
        if (is_ctx_extrap)
          ++res.stats.extrapolated_ctx_stages;
        else
          ++res.stats.extrapolated_rows_stages;
        step_ms += *ext;
        continue;
      }

      if (max_ctx_rows > 0 && q_rows > max_ctx_rows) {
        // Causal/windowed attention split across measured fixed_rows sub-chunks (with affine ctx continuation above
        // the highest measured context_pos when ctx_pos + q_rows exceeds the SpeedTable's context grid).
        double split_ms = 0.0;
        bool split_ok = true;
        int done = 0;
        while (done < q_rows && split_ok) {
          const int chunk_r = std::min(max_ctx_rows, q_rows - done);
          const int sub_ctx = ctx_pos + done;
          const auto sub_lw = step_work(int(s), chunk_r, sub_ctx);
          if (!sub_lw.has_value() || !sub_lw->valid) {
            split_ok = false;
            break;
          }
          bool matched = false;
          for (const WorkStage& sub_st : sub_lw->stages) {
            if (sub_st.stage_id != stage.stage_id || sub_st.device != WorkStage::Device::gpu) continue;
            const double sub_axis = stage_work(sub_st);
            const StageBound sub_sb = ts.stage_ms(sub_st, sub_axis, /*cpu_threads=*/1, chunk_r, sub_ctx,
                                                  sub_ctx + chunk_r, /*collect_basis=*/false);
            if (sub_sb.ok) {
              split_ms += sub_sb.ms;
              matched = true;
            } else if (auto sub_ext = try_extrapolate_stage(sub_st, sub_axis, chunk_r, nullptr)) {
              split_ms += *sub_ext;
              matched = true;
            } else {
              split_ok = false;
            }
            break;
          }
          if (!matched) split_ok = false;
          done += chunk_r;
        }
        if (split_ok) {
          ++res.stats.extrapolated_attn_split_stages;
          step_ms += split_ms;
          continue;
        }
      }
      return fail("extract_prefill_step_speeds: step " + std::to_string(s) + " ('" + st.name + "') stage '" +
                  stage.stage_id + "' unmeasured: " + sb.missing);
    }
    res.step_compute_ms[s] = step_ms;
  }

  *out = std::move(res);
  return true;
}

namespace {

// A pull piece and the staging copy holding the same bytes; StepExecutor consumes each key's copies in FIFO order.
struct StagedPieceKey {
  int object = 0;
  int slice = 0;
  uint64_t offset = 0;
  uint64_t bytes = 0;
  bool operator==(const StagedPieceKey&) const = default;
};

struct StagedPieceKeyHash {
  size_t operator()(const StagedPieceKey& k) const noexcept {
    uint64_t h = uint64_t(uint32_t(k.object)) * 0x9E3779B97F4A7C15ull;
    for (const uint64_t v : {uint64_t(uint32_t(k.slice)), k.offset, k.bytes}) {
      h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    }
    return size_t(h);
  }
};

// Payload bytes/ms of the three flows TransferLanes runs at once (0 = lane idle).
struct FlowRates {
  double stage = 0.0;
  double copy = 0.0;
  double mapped = 0.0;
};

// share_host_ddr with in-place reads running: max-min water-filling over host DDR bytes (stage x2, copy and in-place
// read x1) under the DDR cap when it is on, and, for the flows crossing PCIe host-to-device (the in-place reads and an
// H2D copy; a D2H copy runs the other direction), under that direction's link capacity, where a link byte is one DDR
// byte. The running flows rise at one level until a flow's own rate, the DDR cap or the link stops it; a flow its own
// rate stops keeps that rate bit-for-bit. With the in-place lane idle TransferLanes calls share_host_ddr itself, which
// is this split then (one H2D copy cannot fill the link alone: link_cap is at least its rate).
FlowRates share_host_ddr_and_link(double ddr_cap, double link_cap, const FlowRates& want, bool copy_on_link) {
  constexpr int kFlows = 3;
  const double rate[kFlows] = {want.stage, want.copy, want.mapped};
  const double ddr_per_byte[kFlows] = {kStageDdrBytesPerByte, kCopyDdrBytesPerByte, kCopyDdrBytesPerByte};
  const bool on_link[kFlows] = {false, copy_on_link, true};
  const double inf = std::numeric_limits<double>::infinity();
  double got[kFlows] = {0.0, 0.0, 0.0};
  bool open[kFlows];
  for (int f = 0; f < kFlows; ++f) open[f] = rate[f] > 0.0;
  double ddr_left = ddr_cap;
  double link_left = link_cap;
  for (;;) {  // every round closes at least one flow
    int n_ddr = 0;
    int n_link = 0;
    double level = inf;
    for (int f = 0; f < kFlows; ++f) {
      if (!open[f]) continue;
      ++n_ddr;
      if (on_link[f]) ++n_link;
      level = std::min(level, ddr_per_byte[f] * rate[f]);
    }
    if (n_ddr == 0) break;
    const double ddr_fair = ddr_cap > 0.0 ? std::max(0.0, ddr_left) / double(n_ddr) : inf;
    const double link_fair = n_link > 0 ? std::max(0.0, link_left) / double(n_link) : inf;
    level = std::min({level, ddr_fair, link_fair});
    const bool ddr_full = ddr_fair <= level;
    const bool link_full = link_fair <= level;
    double ddr_used = 0.0;
    double link_used = 0.0;
    for (int f = 0; f < kFlows; ++f) {
      if (!open[f]) continue;
      const double demand = ddr_per_byte[f] * rate[f];
      double used = level;
      if (demand <= level) {
        got[f] = rate[f];
        used = demand;
      } else if (ddr_full || (link_full && on_link[f])) {
        got[f] = level / ddr_per_byte[f];
      } else {
        continue;
      }
      open[f] = false;
      ddr_used += used;
      if (on_link[f]) link_used += used;
    }
    ddr_left -= ddr_used;
    link_left -= link_used;
  }
  return {got[0], got[1], got[2]};
}

// The FIFO transfer lanes of StepExecutor's ring, the CPU staging thread and the PCIe copy stream (H2D pulls, D2H
// write-backs, release fences), plus the in-place reads of Keep::host_read bytes, which the compute stream issues
// inside each step (one step's reads at a time), advanced event by event. A job starts at max(lane free, ready), where
// ready is its issue or fence time raised to the finish of every staging copy it reads. While it runs it moves payload
// at its lane's share of the host DDR cap and of the host-to-device link (share_host_ddr, share_host_ddr_and_link),
// recomputed only when a job starts or finishes, so every job starts and finishes once and a pass costs O(jobs). A job
// whose share never changed ends at start + bytes / rate, the expression of a lone FIFO, so pricing without a binding
// cap is bit-identical to independent lanes. Until an in-place read is added the lanes run exactly the two-lane model.
class TransferLanes {
 public:
  static constexpr int kStage = 0;
  static constexpr int kCopy = 1;
  static constexpr int kMapped = 2;  // in-place reads over the link, issued by the compute stream

  struct Job {
    uint64_t bytes = 0;
    double rate = 0.0;     // uncontended payload bytes/ms
    double ready = 0.0;    // issue or fence time, raised to each finished staging copy it reads
    int pending = 0;  // unfinished predecessors this job reads (staging copies, or a prior write-back for a stage)
    std::vector<int> waiters;  // jobs that may not start before this one finishes (one pull per staging copy; a
                               // write-back can gate several later staging copies of the same object)
    bool on_link = false;  // crosses PCIe host-to-device: an H2D pull or an in-place read
    bool solo = true;      // ran at `rate` throughout
    bool done = false;
    double start = 0.0;
    double end = 0.0;
    double busy_ms = 0.0;  // bytes / rate verbatim when solo, else end - start
  };

  // `link_cap`: the host-to-device link's capacity, shared by H2D pulls and in-place reads (bytes/ms, positive).
  TransferLanes(double ddr_cap, double link_cap, size_t stage_jobs, size_t copy_jobs, size_t mapped_jobs)
      : ddr_cap_(ddr_cap), link_cap_(link_cap) {
    jobs_.reserve(stage_jobs + copy_jobs + mapped_jobs);
    lanes_[kStage].fifo.reserve(stage_jobs);
    lanes_[kCopy].fifo.reserve(copy_jobs);
    lanes_[kMapped].fifo.reserve(mapped_jobs);
  }

  int add(int lane, uint64_t bytes, double rate, double ready, bool on_link = false) {
    const int id = int(jobs_.size());
    Job j;
    j.bytes = bytes;
    j.rate = rate;
    j.ready = ready;
    j.on_link = on_link;
    jobs_.push_back(j);
    lanes_[lane].fifo.push_back(id);
    if (lane == kMapped) has_mapped_ = true;
    return id;
  }

  // Job `waiter_id` may not start before job `predecessor_id` finishes (a pull reading a staging copy, or a
  // staging copy snapshotting pageable bytes a prior write-back must land first). Callers only pass an already
  // issued predecessor (a smaller job id), so these edges cannot cycle.
  void wait_for(int waiter_id, int predecessor_id) {
    if (waiter_id == predecessor_id) return;
    Job& p = jobs_[size_t(predecessor_id)];
    Job& w = jobs_[size_t(waiter_id)];
    if (p.done) {
      w.ready = std::max(w.ready, p.end);
    } else {
      for (const int seen : p.waiters) {
        if (seen == waiter_id) return;
      }
      p.waiters.push_back(waiter_id);
      ++w.pending;
    }
  }

  int size() const { return int(jobs_.size()); }
  const Job& job(int id) const { return jobs_[size_t(id)]; }
  double free_at(int lane) const { return lanes_[lane].free_at; }

  bool run_until(int id, std::string* err) {
    while (!jobs_[size_t(id)].done) {
      if (!advance(err)) return false;
    }
    return true;
  }

  bool run_all(std::string* err) {
    while (busy(lanes_[kStage]) || busy(lanes_[kCopy]) || busy(lanes_[kMapped])) {
      if (!advance(err)) return false;
    }
    return true;
  }

 private:
  struct Lane {
    std::vector<int> fifo;
    size_t head = 0;
    int running = -1;
    double rate = 0.0;      // current payload rate of `running`
    double seg_t = 0.0;     // when that rate took effect
    double seg_left = 0.0;  // payload bytes left at seg_t
    double seg_end = 0.0;   // finish time at the current rate
    double free_at = 0.0;   // finish of the lane's last job (StepExecutor's t_stage / t_copy)
  };

  static bool busy(const Lane& l) { return l.running >= 0 || l.head < l.fifo.size(); }

  // Processes the earliest start or finish (and whatever else happens at that instant), then reshares the cap.
  bool advance(std::string* err) {
    double t = 0.0;
    bool any = false;
    for (const Lane& l : lanes_) {
      double cand = 0.0;
      if (l.running >= 0) {
        cand = l.seg_end;
      } else if (l.head < l.fifo.size() && jobs_[size_t(l.fifo[l.head])].pending == 0) {
        cand = std::max(l.free_at, jobs_[size_t(l.fifo[l.head])].ready);
      } else {
        continue;
      }
      if (!any || cand < t) t = cand;
      any = true;
    }
    if (!any) {
      *err = "transfer timeline stalled: a job waits on a predecessor that never runs";
      return false;
    }
    for (Lane& l : lanes_) {
      if (l.running >= 0 && l.seg_end <= t) finish(l, l.running, l.seg_end);
    }
    for (bool started = true; started;) {
      started = false;
      for (Lane& l : lanes_) {
        if (l.running >= 0 || l.head >= l.fifo.size()) continue;
        const int id = l.fifo[l.head];
        const Job& j = jobs_[size_t(id)];
        if (j.pending > 0) continue;
        const double s = std::max(l.free_at, j.ready);
        if (!(s <= t)) continue;
        start(l, id, s);
        started = true;
      }
    }
    return reshare(t, err);
  }

  void start(Lane& l, int id, double t) {
    Job& j = jobs_[size_t(id)];
    ++l.head;
    j.start = t;
    if (j.bytes == 0) {
      finish(l, id, t);
      return;
    }
    l.running = id;
    l.rate = j.rate;
    l.seg_t = t;
    l.seg_left = double(j.bytes);
    j.busy_ms = l.seg_left / j.rate;
    l.seg_end = t + j.busy_ms;
  }

  void finish(Lane& l, int id, double end) {
    Job& j = jobs_[size_t(id)];
    j.end = end;
    if (j.bytes == 0) {
      j.busy_ms = 0.0;
    } else if (!j.solo) {
      j.busy_ms = end - j.start;
    }
    j.done = true;
    l.free_at = end;
    if (l.running == id) l.running = -1;
    for (const int waiter_id : j.waiters) {
      Job& w = jobs_[size_t(waiter_id)];
      w.ready = std::max(w.ready, end);
      --w.pending;
    }
  }

  // A share too small for a representable finish time fails here; non-finite step times just propagate.
  bool reshare(double t, std::string* err) {
    if (!std::isfinite(t)) return true;
    // No cap and no in-place read so far: every job runs at its own rate (the link cannot bind one H2D copy).
    if (!(ddr_cap_ > 0.0) && !has_mapped_) return true;
    auto want = [&](int lane) {
      const Lane& l = lanes_[lane];
      return l.running >= 0 ? jobs_[size_t(l.running)].rate : 0.0;
    };
    FlowRates share;
    if (lanes_[kMapped].running < 0) {
      // Without a cap this hands every running job its own rate back (after an in-place read slowed it).
      const LanePayloadRates two = share_host_ddr(ddr_cap_, want(kStage), want(kCopy));
      share = {two.stage, two.copy, 0.0};
    } else {
      const Lane& cp = lanes_[kCopy];
      share = share_host_ddr_and_link(ddr_cap_, link_cap_, {want(kStage), want(kCopy), want(kMapped)},
                                      cp.running >= 0 && jobs_[size_t(cp.running)].on_link);
    }
    for (int lane : {kStage, kCopy, kMapped}) {
      Lane& l = lanes_[lane];
      const double rate = lane == kStage ? share.stage : (lane == kCopy ? share.copy : share.mapped);
      if (l.running < 0 || rate == l.rate) continue;
      double left = l.seg_left - l.rate * (t - l.seg_t);
      if (!(left > 0.0)) left = 0.0;
      l.seg_t = t;
      l.seg_left = left;
      l.rate = rate;
      l.seg_end = left > 0.0 ? t + left / rate : t;
      jobs_[size_t(l.running)].solo = false;
      if (!std::isfinite(l.seg_end)) {
        *err = "host_ddr_bytes_per_ms is too small to price: a transfer has no representable finish time";
        return false;
      }
    }
    return true;
  }

  double ddr_cap_ = 0.0;
  double link_cap_ = 0.0;
  bool has_mapped_ = false;  // an in-place read was added: the link can bind and rates can differ without a cap
  std::vector<Job> jobs_;
  Lane lanes_[3];
};

}  // namespace

PassTiming price_walk_pass(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk_result,
                           const PrefillStepSpeeds& speeds, const DecodeTransitionContext* transition) {
  PassTiming out;
  auto fail = [&](const std::string& msg) {
    out.valid = false;
    out.error = msg;
    return out;
  };
  if (!walk_result.valid) return fail(std::string("walk is invalid: ") + (walk_result.error ? walk_result.error : ""));
  const size_t n = manifest.steps.size();
  if (walk_result.steps.size() != n) return fail("walk_result.steps does not match manifest.steps");
  if (speeds.step_compute_ms.size() != n) return fail("step_compute_ms does not match manifest.steps");
  if (!(speeds.pcie_h2d_bytes_per_ms > 0.0) || !std::isfinite(speeds.pcie_h2d_bytes_per_ms))
    return fail("pcie_h2d_bytes_per_ms must be positive");
  const double r_h2d = speeds.pcie_h2d_bytes_per_ms;
  const double r_d2h =
      (speeds.pcie_d2h_bytes_per_ms > 0.0 && std::isfinite(speeds.pcie_d2h_bytes_per_ms)) ? speeds.pcie_d2h_bytes_per_ms
                                                                                          : r_h2d;
  const bool has_pageable_stage =
      !walk_result.stage_before_first.empty() ||
      std::any_of(walk_result.steps.begin(), walk_result.steps.end(), [](const StepWalk& s) { return !s.stage.empty(); });
  if (has_pageable_stage && (!(speeds.stage_bytes_per_ms > 0.0) || !std::isfinite(speeds.stage_bytes_per_ms))) {
    return fail("stage_bytes_per_ms must be positive when the walk stages pageable pieces");
  }
  const double r_stage = speeds.stage_bytes_per_ms;
  // In-place reads run at the mapped single-path rate when one was measured, else at the H2D rate.
  const double r_mapped =
      (speeds.pcie_mapped_bytes_per_ms > 0.0 && std::isfinite(speeds.pcie_mapped_bytes_per_ms))
          ? speeds.pcie_mapped_bytes_per_ms
          : r_h2d;
  // The hosted caches' fetch (one entry a step, or none) at its own single-path rate, else the H2D rate.
  if (!speeds.hosted_read_bytes.empty() && speeds.hosted_read_bytes.size() != n) {
    return fail("hosted_read_bytes does not match manifest.steps");
  }
  const bool any_hosted = std::any_of(speeds.hosted_read_bytes.begin(), speeds.hosted_read_bytes.end(),
                                      [](uint64_t b) { return b > 0; });
  const double r_hosted =
      (speeds.hosted_read_bytes_per_ms > 0.0 && std::isfinite(speeds.hosted_read_bytes_per_ms))
          ? speeds.hosted_read_bytes_per_ms
          : r_h2d;
  // The walk counts every Keep::host_read use in host_read_bytes whatever reads it, and this pass prices those bytes
  // as GPU reads over PCIe: a plan that hands such an object to the CPU (host DDR reads, no link) is refused rather
  // than priced as link traffic.
  if (!plan.compute_target.empty()) {
    for (const auto& step : manifest.steps) {
      for (const auto& u : step.uses) {
        const size_t id = size_t(u.object);
        if (u.object >= 0 && id < plan.keep.size() && id < plan.compute_target.size() &&
            plan.keep[id] == Keep::host_read && plan.compute_target[id] == FLYX_RES_COMPUTE_CPU) {
          return fail("price_walk_pass prices in-place reads as GPU reads over PCIe; object " + std::to_string(id) +
                      " is read in place by the CPU");
        }
      }
    }
  }
  // Transfers run on two FIFO lanes (TransferLanes) issued at StepExecutor's nominal points: stage(s) and
  // pull_for_next(s) at begin_step(s), when step s's compute starts; write_back(s) and streamed-arena release fences
  // at end_step(s), behind compute_done[s]. Step s's in-place reads (Keep::host_read, then its hosted caches' fetch,
  // speeds.hosted_read_bytes) run on a third lane at the front of its compute: they start with it and its compute
  // follows them, serially, as the additive model priced them (compute + bytes / rate). With an explicit host DDR cap all three share it (one DDR byte per H2D, D2H or in-place
  // byte, two per staged byte), and the in-place reads share the host-to-device link with the H2D pulls, never with a
  // D2H write-back. A staged piece snapshots pageable host bytes, so it starts no earlier than the most recent
  // write-back already enqueued for the same object (StepExecutor::sync_and_commit_wb_for before issue_stage);
  // that write-back's host bounce commit is unmodelled (no independent measured rate), making the priced
  // stage start a lower bound. Outside this model: any lookahead the executor takes beyond the nominal issue points.
  const double ddr_cap = host_ddr_cap(speeds.host_ddr_bytes_per_ms);
  const double stage_rate = std::max(r_stage, 1e-6);
  const double h2d_rate = std::max(r_h2d, 1e-6);
  const double d2h_rate = std::max(r_d2h, 1e-6);
  const double mapped_rate = std::max(r_mapped, 1e-6);
  const double hosted_rate = std::max(r_hosted, 1e-6);
  // No probe measures H2D copies and in-place reads running together, so the link carries at most the faster rate
  // either demonstrated alone: never their sum, and no overlap factor.  A hosted fetch's rate counts among them only
  // when a step fetches something (without one the cap is the two-rate cap to the bit).
  const double link_cap = any_hosted ? std::max({h2d_rate, mapped_rate, hosted_rate}) : std::max(h2d_rate, mapped_rate);

  // Separate one-time publish VMM (resident objects + streaming arena mapped at load_plan) from per-step pass VMM
  // (workspace delta resizes + Keep::lent map/unmap): publish_vmm_ms, shared with the depth replay.
  out.vmm_publish_ms = publish_vmm_ms(manifest, plan, walk_result, speeds);

  size_t stage_pieces = walk_result.stage_before_first.size();
  for (const StepWalk& sw : walk_result.steps) stage_pieces += sw.stage.size();
  // Copy jobs: the first pull, then at most a pull and a write-back or fence a step; at most two in-place reads a step
  // (its Keep::host_read bytes, then its hosted fetch).
  TransferLanes lanes(ddr_cap, link_cap, stage_pieces, 2 * n + 1,
                      (walk_result.host_read_total > 0 ? n : 0) + (any_hosted ? n : 0));
  // Most recently issued write-back (copy-lane job id) per object, recorded only at end_step(s) below. A stage
  // issued at begin_step(s) therefore waits on write-backs of steps < s only, never on wb(s) itself.
  std::unordered_map<int, int> last_wb_by_object;
  last_wb_by_object.reserve(manifest.objects.size());
  // Unconsumed staging copies per piece key, oldest first, linked through staged_next[job id].
  struct StagedFifo {
    int head = -1;
    int tail = -1;
  };
  std::unordered_map<StagedPieceKey, StagedFifo, StagedPieceKeyHash> staged;
  staged.reserve(stage_pieces);
  std::vector<int> staged_next;
  struct JobRange {
    int first = 0;
    int last = 0;  // exclusive
  };

  auto issue_stage = [&](const std::vector<Piece>& pieces, double issue_t) -> JobRange {
    JobRange r{lanes.size(), lanes.size()};
    for (const Piece& p : pieces) {
      const int id = lanes.add(TransferLanes::kStage, p.bytes, stage_rate, issue_t);
      if (p.bytes == 0) continue;
      // StepExecutor::issue_stage snapshots pageable host bytes on the staging thread only after
      // sync_and_commit_wb_for(pieces) has waited for every already-enqueued write-back of the same object
      // (object equality, not range intersection: a slot commits whole). The copy lane is FIFO, so waiting for
      // the most recent such write-back subsumes the earlier ones. Without this edge this job could start
      // before that write-back lands and snapshot the pre-write bytes. Gating on wb_end is a lower bound for
      // pageable destinations: the bounce commit after the D2H (commit_pending_wb memcpy pinned bounce ->
      // pageable) has no independent measured rate (stage_bytes_per_ms and the decode copy rate are the
      // pageable -> pinned direction; pcie_d2h_bytes_per_ms is device -> pinned bounce), so it stays
      // unmodelled rather than priced at a guessed bandwidth.
      const auto wb_it = last_wb_by_object.find(p.object);
      if (wb_it != last_wb_by_object.end()) lanes.wait_for(id, wb_it->second);
      out.stage_bytes_total += p.bytes;
      if (staged_next.size() <= size_t(id)) staged_next.resize(size_t(id) + 1, -1);
      StagedFifo& q = staged[{p.object, p.slice, p.offset, p.bytes}];
      (q.tail >= 0 ? staged_next[size_t(q.tail)] : q.head) = id;
      q.tail = id;
    }
    r.last = lanes.size();
    return r;
  };

  // Returns the copy job, or -1 when nothing is pulled (such a pull ends at its issue time).
  auto issue_pull = [&](const std::vector<Piece>& pieces, double issue_t) -> int {
    if (pieces.empty()) return -1;
    uint64_t total_b = 0;
    for (const Piece& p : pieces) total_b += p.bytes;
    const int id = lanes.add(TransferLanes::kCopy, total_b, h2d_rate, issue_t, /*on_link=*/true);
    for (const Piece& p : pieces) {
      if (p.bytes == 0) continue;
      const auto it = staged.find({p.object, p.slice, p.offset, p.bytes});
      if (it == staged.end() || it->second.head < 0) continue;
      const int stage_id = it->second.head;
      it->second.head = staged_next[size_t(stage_id)];
      if (it->second.head < 0) it->second.tail = -1;
      lanes.wait_for(id, stage_id);
    }
    return id;
  };

  // start_pass(): stage_before_first + pull_before_first (before step 0).
  const JobRange first_stage = issue_stage(walk_result.stage_before_first, 0.0);
  const int first_pull = issue_pull(walk_result.pull_before_first, 0.0);

  out.steps.resize(n);
  std::vector<JobRange> stage_jobs(n);
  std::vector<int> pull_jobs(n, -1);
  std::vector<int> write_back_jobs(n, -1);
  const int pull_ahead = std::max(plan.pull_ahead, 1);
  double t_gpu = 0.0;
  std::string lane_error;

  for (size_t s = 0; s < n; ++s) {
    const StepWalk& sw = walk_result.steps[s];
    StepTiming& st = out.steps[s];
    st.step_index = int(s);

    // Per-step VMM time (step 0 subtracts one-time publish map of resident + streaming arena).
    double step_vmm = sw.vmm_overhead_ms;
    if (s == 0 && out.vmm_publish_ms > 0.0) {
      step_vmm = std::max(0.0, step_vmm - out.vmm_publish_ms);
    }
    st.vmm_ms = step_vmm;
    out.vmm_pass_total_ms += step_vmm;

    const double prev_gpu = t_gpu;
    const double vmm_done = prev_gpu + step_vmm;
    // Step s reads the pull issued pull_ahead steps earlier (or before the first step). Every job that could share
    // the cap before that pull finishes was issued already: later issues happen at or after this compute start.
    const bool reads_first_pull = int(s) < pull_ahead;
    const int pull_job = reads_first_pull ? first_pull : pull_jobs[s - size_t(pull_ahead)];
    double need_pull_end = reads_first_pull ? 0.0 : out.steps[s - size_t(pull_ahead)].pull_end_ms;
    if (pull_job >= 0) {
      if (!lanes.run_until(pull_job, &lane_error)) return fail(lane_error);
      need_pull_end = lanes.job(pull_job).end;
    }
    st.comp_start_ms = std::max(vmm_done, need_pull_end);
    st.exposed_transfer_ms = std::max(0.0, st.comp_start_ms - vmm_done);
    if (s == 0) out.startup_stall_ms = st.exposed_transfer_ms;
    out.exposed_transfer_total_ms += st.exposed_transfer_ms;

    // begin_step(s): issue stage(s) on CPU thread and pull_for_next(s) on copy_stream_. Queued jobs get their times
    // once the lanes drain; an empty stage or pull starts and ends at issue.
    stage_jobs[s] = issue_stage(sw.stage, st.comp_start_ms);
    pull_jobs[s] = issue_pull(sw.pull_for_next, st.comp_start_ms);
    st.stage_start_ms = st.stage_end_ms = st.comp_start_ms;
    st.pull_start_ms = st.pull_end_ms = st.comp_start_ms;

    // Step s compute, after its in-place reads (Keep::host_read) when it has any. Every job that can share the link or
    // the cap with those reads was issued already: the next issues come at or after this step's compute end.
    double kernel_ms = std::max(0.0, speeds.step_compute_ms[s]);
    // Those objects cross the link (the read below) instead of device memory: the roofline behind the step's time
    // (PrefillStepSpeeds::step_parts) is re-priced without the weight or K/V bytes its estimate counted for them, never
    // below its FLOPs, activations, CPU cold experts or launches.  Only while the time is still the one built from
    // those parts and their credits cover exactly the walk's in-place bytes; otherwise the time stands (both reads).
    if (sw.host_read_bytes > 0 && !speeds.step_parts.empty()) {
      if (speeds.step_parts.size() != n || speeds.hbm_credit_begin.size() != n + 1 ||
          speeds.hbm_credit_begin[n] != speeds.hbm_credits.size()) {
        return fail("step_parts / hbm_credits do not match manifest.steps");
      }
      const PrefillStepSpeeds::StepParts& parts = speeds.step_parts[s];
      if (speeds.step_compute_ms[s] == parts.priced_ms) {
        double weight_credit = 0.0;
        double kv_credit = 0.0;
        uint64_t link_bytes = 0;
        const size_t end = std::min<size_t>(speeds.hbm_credit_begin[s + 1], speeds.hbm_credits.size());
        for (size_t i = speeds.hbm_credit_begin[s]; i < end; ++i) {
          const PrefillStepSpeeds::HbmCredit& c = speeds.hbm_credits[i];
          if (c.object < 0 || size_t(c.object) >= plan.keep.size() || plan.keep[size_t(c.object)] != Keep::host_read) {
            continue;
          }
          link_bytes += c.mapped_bytes;
          (c.kv ? kv_credit : weight_credit) += c.credit_bytes;
        }
        if (link_bytes == sw.host_read_bytes && (weight_credit > 0.0 || kv_credit > 0.0)) {
          kernel_ms = std::max(0.0, parts.price_ms(weight_credit, kv_credit));
        }
      }
    }
    // The step's hosted fetch (PrefillStepSpeeds::hosted_read_bytes): issued by the same compute stream right after
    // its in-place reads, so it queues behind them on the in-place lane and the kernel waits for both.
    const uint64_t hosted_bytes = any_hosted ? speeds.hosted_read_bytes[s] : 0;
    if (sw.host_read_bytes == 0 && hosted_bytes == 0) {
      st.compute_ms = kernel_ms;
      st.comp_end_ms = st.comp_start_ms + st.compute_ms;
    } else {
      const int read_job =
          sw.host_read_bytes > 0
              ? lanes.add(TransferLanes::kMapped, sw.host_read_bytes, mapped_rate, st.comp_start_ms, /*on_link=*/true)
              : -1;
      const int hosted_job =
          hosted_bytes > 0
              ? lanes.add(TransferLanes::kMapped, hosted_bytes, hosted_rate, st.comp_start_ms, /*on_link=*/true)
              : -1;
      const int last_job = hosted_job >= 0 ? hosted_job : read_job;
      if (!lanes.run_until(last_job, &lane_error)) return fail(lane_error);
      // Uncontended: each read ran alone at its rate, the first from the compute start, the second right behind it.
      bool solo = true;
      double expect_start = st.comp_start_ms;
      for (const int id : {read_job, hosted_job}) {
        if (id < 0) continue;
        const TransferLanes::Job& j = lanes.job(id);
        solo = solo && j.solo && j.start == expect_start;
        expect_start = j.end;
      }
      if (solo) {
        // The additive price (compute + bytes / rate, each read in turn) verbatim.
        st.compute_ms = kernel_ms;
        if (read_job >= 0) st.compute_ms += lanes.job(read_job).busy_ms;
        if (hosted_job >= 0) st.compute_ms += lanes.job(hosted_job).busy_ms;
        st.comp_end_ms = st.comp_start_ms + st.compute_ms;
      } else {
        st.comp_end_ms = lanes.job(last_job).end + kernel_ms;
        st.compute_ms = st.comp_end_ms - st.comp_start_ms;
      }
      if (hosted_job >= 0) {
        st.hosted_read_ms = lanes.job(hosted_job).busy_ms;
        out.hosted_read_total_ms += st.hosted_read_ms;
        out.hosted_read_bytes_total += hosted_bytes;
      }
    }
    st.step_ms = st.comp_end_ms - prev_gpu;
    t_gpu = st.comp_end_ms;
    out.compute_total_ms += st.compute_ms;

    // end_step(s): copy_stream_ waits on compute_done[s] for write_back (D2H) or streaming-arena releases
    // (StepExecutor::end_step, backends/cuda/runtime/paged/step_executor.cpp:844, 912).
    st.wb_end_ms = st.comp_end_ms;
    if (!sw.write_back.empty()) {
      const int wb_job = lanes.add(TransferLanes::kCopy, sw.d2h_after, d2h_rate, st.comp_end_ms);
      write_back_jobs[s] = wb_job;
      // Only now, at end_step(s), do later stages snapshot these objects' pageable bytes after this D2H:
      // stages already issued at begin_step(s) never wait on wb(s), and the edge points at an earlier job
      // id, so stage -> wb -> earlier pull -> earlier stage stays acyclic. Zero-byte pieces enqueue no
      // snapshot in the backend and are not recorded; the zero-byte arena-release fence below is not a
      // write-back either and records nothing.
      for (const Piece& p : sw.write_back) {
        if (p.bytes > 0 && p.object >= 0) last_wb_by_object[p.object] = wb_job;
      }
    } else {
      bool has_arena_release = false;
      for (const Piece& p : sw.release) {
        if (p.bytes > 0 && p.object >= 0 && size_t(p.object) < plan.keep.size() &&
            plan.keep[size_t(p.object)] == Keep::streamed) {
          has_arena_release = true;
          break;
        }
      }
      if (has_arena_release) (void)lanes.add(TransferLanes::kCopy, 0, d2h_rate, st.comp_end_ms);  // fence only
    }
  }

  // finish_pass() drains copy_stream_, compute_stream_, and stage_thread_.
  if (!lanes.run_all(&lane_error)) return fail(lane_error);
  auto staged_ms = [&](const JobRange& r) {
    double ms = 0.0;
    for (int id = r.first; id < r.last; ++id) {
      if (lanes.job(id).bytes > 0) ms += lanes.job(id).busy_ms;
    }
    return ms;
  };
  // Busy totals add up in issue order, the order each lane finishes its jobs.
  out.stage_total_ms += staged_ms(first_stage);
  out.h2d_total_ms += first_pull >= 0 ? lanes.job(first_pull).busy_ms : 0.0;
  for (size_t s = 0; s < n; ++s) {
    StepTiming& st = out.steps[s];
    const JobRange& r = stage_jobs[s];
    if (r.first < r.last) {
      st.stage_start_ms = lanes.job(r.first).start;
      st.stage_end_ms = lanes.job(r.last - 1).end;
      st.stage_ms = staged_ms(r);
    }
    out.stage_total_ms += st.stage_ms;
    if (pull_jobs[s] >= 0) {
      const TransferLanes::Job& j = lanes.job(pull_jobs[s]);
      st.pull_start_ms = j.start;
      st.pull_end_ms = j.end;
      st.h2d_ms = j.busy_ms;
    }
    out.h2d_total_ms += st.h2d_ms;
    if (write_back_jobs[s] >= 0) {
      const TransferLanes::Job& j = lanes.job(write_back_jobs[s]);
      st.d2h_ms = j.busy_ms;
      st.wb_end_ms = j.end;
      out.d2h_total_ms += st.d2h_ms;
    }
  }
  const double t_copy = lanes.free_at(TransferLanes::kCopy);
  const double t_stage = lanes.free_at(TransferLanes::kStage);
  const double tail_copy = std::max(0.0, t_copy - t_gpu);
  out.exposed_transfer_total_ms += tail_copy;
  out.pass_ms = std::max({t_gpu, t_copy, t_stage});

  // Prefill->decode TTFT extension (Section 11.5): price non-overlappable decode-only weights (tail preload overlaps
  // finished layers greedily into decode_held_peak - prefill_held_peak headroom), KV/ShortConv reload, and VMM
  // map/unmap/access granules across non_overlapped + kv_reload + prefill_arena.
  if (transition && !transition->decode_resident_in_other_phase.empty()) {
    if (transition->decode_resident_in_other_phase.size() != manifest.objects.size()) {
      return fail("decode_resident_in_other_phase does not match manifest objects");
    }
    std::vector<int> last_use_step(manifest.objects.size(), -1);
    for (int s = 0; s < int(n); ++s) {
      for (const auto& u : manifest.steps[size_t(s)].uses) {
        if (u.object >= 0 && size_t(u.object) < last_use_step.size()) {
          last_use_step[size_t(u.object)] = std::max(last_use_step[size_t(u.object)], s);
        }
      }
    }
    const uint64_t gran = (speeds.vmm && speeds.vmm->granule_bytes > 0)
                              ? speeds.vmm->granule_bytes
                              : (transition->held_granule_bytes > 0 ? transition->held_granule_bytes : (2ull << 20));
    struct TailCand {
      int last_step = -1;
      int id = -1;
      uint64_t bytes = 0;
      uint64_t gran_bytes = 0;
      bool is_pageable = false;
      bool is_non_expert = false;
    };
    std::vector<TailCand> decode_cands;
    for (const auto& o : manifest.objects) {
      if (o.bytes == 0 || o.id < 0 || size_t(o.id) >= transition->decode_resident_in_other_phase.size()) continue;
      if (transition->decode_resident_in_other_phase[size_t(o.id)] == 0) continue;
      const Keep prefill_keep = size_t(o.id) < plan.keep.size() ? plan.keep[size_t(o.id)] : Keep::streamed;
      if (prefill_keep == Keep::resident) continue;
      if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
        out.kv_reload_bytes += o.bytes;
      } else if (is_weight_object_kind(o.kind)) {
        out.decode_only_weight_bytes += o.bytes;
        const bool is_pg = size_t(o.id) < plan.host_pageable.size() && plan.host_pageable[size_t(o.id)] != 0;
        const bool non_exp = (o.kind != ObjectKind::expert_group && o.kind != ObjectKind::drafter_weights);
        const uint64_t gbytes = gran > 0 ? (ceil_granules(o.bytes, gran) * gran) : o.bytes;
        decode_cands.push_back({last_use_step[size_t(o.id)], o.id, o.bytes, gbytes, is_pg, non_exp});
      }
    }
    std::sort(decode_cands.begin(), decode_cands.end(), [](const TailCand& a, const TailCand& b) {
      // Match shared-pool layout (zones 5/6/7): pageable decode weights and always-resident dense/head weights get
      // first claim on high_zone headroom so they survive prefill untouched with 0% eviction churn.
      if (a.is_pageable != b.is_pageable) return a.is_pageable;
      if (a.is_non_expert != b.is_non_expert) return a.is_non_expert;
      if (a.last_step != b.last_step) return a.last_step < b.last_step;
      return a.id < b.id;
    });
    uint64_t rem_headroom =
        (transition->decode_held_peak_bytes > walk_result.held_peak_bytes)
            ? (transition->decode_held_peak_bytes - walk_result.held_peak_bytes)
            : 0;
    for (const TailCand& c : decode_cands) {
      if (c.last_step >= 0 && c.gran_bytes <= rem_headroom) {
        rem_headroom -= c.gran_bytes;
        out.tail_overlapped_decode_bytes += c.bytes;
      } else if (c.is_pageable) {
        out.non_overlappable_pageable_bytes += c.bytes;
      } else {
        out.non_overlappable_pinned_bytes += c.bytes;
      }
    }
    if (out.non_overlappable_pageable_bytes > 0) {
      const double r_copy =
          (speeds.decode_pageable_copy_bytes_per_ms > 0.0 && std::isfinite(speeds.decode_pageable_copy_bytes_per_ms))
              ? speeds.decode_pageable_copy_bytes_per_ms
              : r_stage;
      if (!(r_copy > 0.0) || !std::isfinite(r_copy)) {
        return fail("stage_bytes_per_ms or decode_pageable_copy_bytes_per_ms must be positive for pageable decode copy-back");
      }
    }
    // Delegate to the single authoritative HardwareSpeeds::price_transition_components pricer (P9).
    HardwareSpeeds hs;
    hs.pcie_h2d_bytes_per_ms = r_h2d;
    hs.pcie_d2h_bytes_per_ms = r_d2h;
    hs.stage_bytes_per_ms = r_stage;
    hs.decode_copy_bytes_per_ms =
        (speeds.decode_pageable_copy_bytes_per_ms > 0.0 && std::isfinite(speeds.decode_pageable_copy_bytes_per_ms))
            ? speeds.decode_pageable_copy_bytes_per_ms
            : r_stage;
    hs.vmm = speeds.vmm;
    TransitionBytes tr{};
    tr.h2d_pinned_bytes = out.non_overlappable_pinned_bytes;
    tr.h2d_pageable_bytes = out.non_overlappable_pageable_bytes;
    tr.kv_reload_bytes = out.kv_reload_bytes;
    if (speeds.vmm.has_value() && speeds.vmm->valid()) {
      const uint64_t non_overlapped = out.non_overlappable_pinned_bytes + out.non_overlappable_pageable_bytes;
      tr.vmm_granules =
          ceil_granules(non_overlapped + out.kv_reload_bytes + walk_result.stream_arena_bytes, speeds.vmm->granule_bytes);
    }
    const TransitionTiming tt = hs.price_transition_components(tr);
    out.decode_copy_back_ms = tt.decode_copy_back_ms;
    out.kv_reload_ms = tt.kv_reload_ms;
    out.transition_vmm_ms = tt.vmm_ms;
  }
  out.ttft_ms = out.pass_ms + out.decode_copy_back_ms + out.kv_reload_ms + out.transition_vmm_ms;
  out.total_ms = out.ttft_ms;
  out.valid = true;
  return out;
}

bool export_hand_plan(const ResourceManifest& m, const WalkPlan& walk, const HandPlanShape& shape,
                      const std::string& name, const std::string& model, const std::string& description,
                      HandPlan* plan, std::string* text, std::string* err) {
  auto refuse = [err](const std::string& reason) {
    if (err) *err = reason;
    return false;
  };
  HandPlan hp;
  std::string why;
  if (!hand_plan_rules_from_walk(m, walk, &hp, &why)) return refuse(why);
  hp.name = name;
  hp.model = model;
  hp.shape = shape;
  int group_size = 0;
  for (const auto& o : m.objects) {
    if (o.kind == interfaces::ObjectKind::expert_group && o.expert_count > 0) {
      group_size = std::max(group_size, int(o.expert_count));
    }
  }
  hp.expert_group_size = group_size;
  std::string json;
  try {
    json = format_hand_plan_json(hp, description);
  } catch (const std::exception& e) {
    return refuse(std::string("its JSON cannot be written (") + e.what() + ")");
  }
  HandPlan back;
  WalkPlan rebuilt;
  if (!parse_hand_plan_json(json, &back, &why)) return refuse("the written JSON does not parse back: " + why);
  if (back.expert_group_size != hp.expert_group_size)
    return refuse("the written expert_group_size does not read back identically");
  if (!check_hand_plan_shape(back, hand_plan_request(hp, interfaces::ManifestRequest{}), &why))
    return refuse("the written shape reads back as another: " + why);
  if (!build_hand_plan_walk(back, m, &rebuilt, &why))
    return refuse("the written rules do not build on the solved manifest: " + why);
  if (!same_hand_plan_decisions(m, walk, rebuilt, &why))
    return refuse("the written file reads back as another plan: " + why);
  *plan = std::move(hp);
  *text = std::move(json);
  return true;
}

std::string format_hand_plan_json(const HandPlan& plan, const std::string& description) {
  nlohmann::json j = nlohmann::json::object();
  if (!plan.name.empty()) j["name"] = plan.name;
  if (!plan.model.empty()) j["model"] = plan.model;
  if (!description.empty()) j["description"] = description;
  nlohmann::json shape = nlohmann::json::object();
  shape["rows"] = plan.shape.rows;
  if (plan.shape.pass_rows > 0 && plan.shape.pass_rows < plan.shape.rows) {
    shape["pass_rows"] = plan.shape.pass_rows;
  }
  shape["order"] = plan.shape.order == ManifestOrder::layer_by_layer ? "layer_by_layer" : "pass_by_pass";
  if (plan.shape.order == ManifestOrder::layer_by_layer) {
    const int eff_pass =
        (plan.shape.pass_rows > 0 && plan.shape.pass_rows < plan.shape.rows) ? plan.shape.pass_rows : plan.shape.rows;
    shape["sub_rows"] = plan.shape.sub_rows > 0 ? std::min(plan.shape.sub_rows, eff_pass) : eff_pass;
  }
  j["shape"] = std::move(shape);
  j["pull_ahead"] = plan.pull_ahead;
  if (plan.stage_ahead > 0) j["stage_ahead"] = plan.stage_ahead;
  if (plan.expert_group_size > 0) j["expert_group_size"] = plan.expert_group_size;
  j["default_keep"] = keep_word(plan.default_keep);

  nlohmann::json rules = nlohmann::json::array();
  for (const HandPlanRule& rule : plan.rules) {
    nlohmann::json rj = nlohmann::json::object();
    rj["kind"] = hand_plan_object_kind_name(rule.kind);
    if (rule.has_layers) rj["layers"] = rule.layers;
    if (rule.has_visits) rj["visits"] = rule.visits;
    if (rule.has_parts) rj["parts"] = rule.parts;
    rj["keep"] = keep_word(rule.keep);
    if (rule.has_host) rj["host"] = (rule.host == HostTier::pageable ? "pageable" : "pinned");
    if (rule.has_hold_between_uses) rj["hold_between_uses"] = int(rule.hold_between_uses);
    if (rule.has_ownership) rj["ownership"] = hand_plan_ownership_name(rule.ownership);
    rules.push_back(std::move(rj));
  }
  j["rules"] = std::move(rules);
  return j.dump(2) + "\n";
}

std::vector<HandPlanShape> default_candidate_shapes(int request_rows, int min_rows, int max_sub_rows) {
  std::vector<HandPlanShape> out;
  if (request_rows <= 0) return out;
  const int lo = std::max(1, std::min(min_rows, request_rows));
  const int sub_cap = (max_sub_rows > 0 && max_sub_rows < request_rows) ? max_sub_rows : request_rows;
  // Power-of-2 widths from request_rows down to lo (always including request_rows itself).
  std::vector<int> widths;
  widths.push_back(request_rows);
  int p = 1;
  while (p < request_rows && p <= (1 << 29)) p <<= 1;
  if (p > request_rows) p >>= 1;
  while (p >= lo) {
    if (p != request_rows) widths.push_back(p);
    p >>= 1;
  }
  if (widths.back() > lo) widths.push_back(lo);

  for (int pr : widths) {
    // 1. Single sub-batch per pass (pass_by_pass with pass_rows = pr), only when pr <= sub_cap.
    if (pr <= sub_cap) {
      HandPlanShape sh;
      sh.rows = request_rows;
      sh.pass_rows = (pr < request_rows) ? pr : 0;
      sh.order = ManifestOrder::pass_by_pass;
      sh.sub_rows = 0;
      out.push_back(sh);
    }
    // 2. layer_by_layer sub-batches strictly narrower than pr and <= sub_cap.
    for (int sr : widths) {
      if (sr >= pr || sr > sub_cap) continue;
      HandPlanShape sh;
      sh.rows = request_rows;
      sh.pass_rows = (pr < request_rows) ? pr : 0;
      sh.order = ManifestOrder::layer_by_layer;
      sh.sub_rows = sr;
      out.push_back(sh);
    }
  }
  return out;
}

namespace {

// `pricing` (nullable, borrowed for this call): the work's passes every candidate is quoted over (see
// ResidencySolverInput::build_prefill_pricing); nullptr keeps the one-walk rule against input.budgets.
ResidencySolverResult solve_single_shape(const ResidencySolverInput& input, const PrefillPricing* pricing,
                                         PrefillWalkBudget* budget) {
  // The budget is the solve's one shared counter (created by solve_prefill_residency, shared across shapes); a
  // null one is an unlimited local budget, so this shape still counts its walks.  walks_evaluated below reports
  // this shape's delta, synced on every return path through `fail` and the search's end.
  PrefillWalkBudget local_budget;
  if (!budget) budget = &local_budget;
  const size_t walk_start = budget->walks_used;
  ResidencySolverResult out;
  auto sync_walks = [&]() {
    out.walks_evaluated = budget->walks_used - walk_start;
    out.budget_exhausted = budget->exhausted;
  };
  auto fail = [&](const std::string& msg) {
    sync_walks();
    out.ok = false;
    out.error = msg;
    return out;
  };
  if (!input.manifest) return fail("solve_prefill_residency: null manifest");
  const ResourceManifest& m = *input.manifest;
  // A refused manifest states no objects or steps and nothing is walked or priced from one -- including one that
  // unexpectedly carries data. Refuse before any walk, keeping its reason; this is no proof that none fits.
  if (!m.refusal.empty()) {
    ResidencySolverResult refused = fail("solve_prefill_residency: manifest refused: " + m.refusal);
    refused.fail_kind = ResidencyFailKind::other;
    return refused;
  }
  if (m.steps.empty()) return fail("solve_prefill_residency: manifest has no steps");
  if (input.speeds.step_compute_ms.size() != m.steps.size())
    return fail("solve_prefill_residency: step_compute_ms size does not match manifest steps");
  // Everything below indexes per-object vectors by ResourceObject::id, so every id must be its own index (this also
  // rules out negative, out-of-range and duplicate ids).
  for (size_t i = 0; i < m.objects.size(); ++i) {
    if (m.objects[i].id != int(i)) {
      return fail("solve_prefill_residency: manifest object " + std::to_string(i) + " has id " +
                  std::to_string(m.objects[i].id) + "; object ids must equal their index");
    }
  }
  // A per-object mask of the wrong length would silently drop a constraint (or merge objects that differ), so refuse.
  const std::pair<const char*, const std::vector<uint8_t>*> object_masks[] = {
      {"moves_off_device_in_other_phase", &input.moves_off_device_in_other_phase},
      {"pinned_in_other_phase", &input.pinned_in_other_phase},
      {"decode_resident_in_other_phase", &input.decode_resident_in_other_phase},
      {"fixed_host_pageable", &input.fixed_host_pageable},
      {"must_be_resident", &input.must_be_resident},
      {"move_in_source", &input.move_in_source},
  };
  for (const auto& [name, mask] : object_masks) {
    if (!mask->empty() && mask->size() != m.objects.size()) {
      return fail(std::string("solve_prefill_residency: ") + name + " size does not match manifest objects");
    }
  }
  out.speed_stats = input.speeds.stats;

  const std::vector<ObjectMeta> meta = analyze_weight_objects(m, input.moves_off_device_in_other_phase);
  const std::vector<EquivalenceClass> classes = build_weight_classes(m, meta, input);
  const std::vector<RowResultMeta> row_gap_objs =
      input.optimize_row_result_hold ? analyze_row_result_objects(m) : std::vector<RowResultMeta>{};

  // Lower bound on non-weight VRAM peak (workspace + lent objects) for branch-and-bound pruning.
  uint64_t max_ws_bytes = 0;
  for (const auto& st : m.steps) max_ws_bytes = std::max(max_ws_bytes, st.workspace_bytes());
  // The device budget and workspace the prune reads: input.budgets' with m's largest step workspace; with a pricing,
  // the pass with the least room (its device budget minus its own largest step workspace) among the bounded passes
  // that hold every searched weight at its bytes. Every pass must fit, so that pass's room bounds every candidate; a
  // pass missing a searched weight gives no bound, and none at all leaves the search unpruned. input.budgets is not
  // read: the solved shape's budget is no pass's.
  uint64_t prune_device_bytes = input.budgets.device_bytes;
  uint64_t prune_ws_bytes = max_ws_bytes;
  if (pricing) {
    prune_device_bytes = 0;
    prune_ws_bytes = 0;
    auto key_of = [](const ResourceObject& o) {
      return o.key ? o.key : interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, o.session_id);
    };
    for (int k = 0; k < pricing->passes(); ++k) {
      const uint64_t dev = pricing->budgets(k).device_bytes;
      const ResourceManifest& pm = *pricing->manifest(k);
      if (dev == 0) continue;
      std::unordered_map<uint64_t, uint64_t> bytes_by_key;
      bytes_by_key.reserve(pm.objects.size());
      for (const ResourceObject& o : pm.objects) bytes_by_key.emplace(key_of(o), o.bytes);
      bool holds_all = true;
      for (const EquivalenceClass& c : classes) {
        for (int id : c.object_ids) {
          const auto it = bytes_by_key.find(key_of(m.objects[size_t(id)]));
          holds_all = holds_all && it != bytes_by_key.end() && it->second == m.objects[size_t(id)].bytes;
        }
      }
      if (!holds_all) continue;
      uint64_t ws = 0;
      for (const auto& st : pm.steps) ws = std::max(ws, st.workspace_bytes());
      // dev - ws < prune_device_bytes - prune_ws_bytes, compared without wrapping.
      if (prune_device_bytes == 0 || dev + prune_ws_bytes < prune_device_bytes + ws) {
        prune_device_bytes = dev;
        prune_ws_bytes = ws;
      }
    }
  }

  // Search choice: at most kExactStateLimit leaves per ring depth for either branch and bound, else the knapsack.
  //   class states  = prod_g (n_g + 1) x 2^rows: one resident count per class, its first members in part order;
  //   member states = prod_g sum_{r <= rmax_g} C(n_g, r) x 2^rows: every subset of every class's members, r capped
  //                   by the same device prune the branch and bound applies (r * bytes + max workspace <= device).
  // Equal class keys do not make members interchangeable: which experts stay streamed decides which neighbours
  // coalesce in the stream arena, and object order breaks ties in arena packing and the lane FIFOs. Only the member
  // search is exact; it runs only where the class search would (class states within the limit), so no manifest
  // leaves the knapsack and no search walks more leaves than kExactStateLimit per depth. A walk costs about its
  // manifest's size, so the member search also keeps member states x searched objects (class members plus row holds)
  // within kMemberWorkLimit, the most a plain 2^n domain of kExactStateLimit points (12 objects) prices: a class of
  // tens or hundreds of experts expands only while the device prune keeps its subsets few, else the class search
  // keeps its cost. Counts saturate at kExactStateLimit + 1 (no shift, no product past it).
  constexpr uint64_t kExactStateLimit = 4096;
  constexpr uint64_t kMemberWorkLimit = kExactStateLimit * 12;  // 12 = log2(kExactStateLimit)
  auto capped_product = [&](uint64_t a, uint64_t b) -> uint64_t {
    if (a == 0 || b == 0) return 0;
    return a > kExactStateLimit / b ? kExactStateLimit + 1 : a * b;
  };
  const uint64_t device_room = prune_device_bytes == 0             ? 0
                               : prune_device_bytes > prune_ws_bytes ? prune_device_bytes - prune_ws_bytes
                                                                     : 0;
  // Largest resident count of one class the device prune admits on its own (class bytes are never 0).
  auto prune_cap = [&](const EquivalenceClass& c) -> uint64_t {
    const uint64_t n = c.object_ids.size();
    return prune_device_bytes == 0 ? n : std::min<uint64_t>(n, device_room / c.bytes);
  };
  uint64_t class_states = 1;
  uint64_t member_states = 1;
  uint64_t searched_objects = row_gap_objs.size();
  for (const auto& c : classes) {
    searched_objects += c.object_ids.size();
    class_states = capped_product(class_states, uint64_t(c.object_ids.size()) + 1);
    const uint64_t n = c.object_ids.size();
    const uint64_t r_max = prune_cap(c);
    uint64_t subsets = 0;
    uint64_t binom = 1;  // C(n, r); <= kExactStateLimit while summed, so binom * (n - r) stays far below 2^64
    for (uint64_t r = 0; r <= r_max; ++r) {
      subsets += binom;
      if (subsets > kExactStateLimit || r == r_max) break;
      binom = binom * (n - r) / (r + 1);
    }
    member_states = capped_product(member_states, std::min(subsets, kExactStateLimit + 1));
  }
  for (size_t i = 0; i < row_gap_objs.size(); ++i) {
    class_states = capped_product(class_states, 2);
    member_states = capped_product(member_states, 2);
  }
  // Each branch-and-bound leaf evaluates 1 source walk plus pricing->passes() pass walks when multi-pass.
  // Budget total walks per depth against kExactStateLimit / kMemberWorkLimit rather than raw leaf count so
  // narrow-chunk multi-pass splits (e.g. 512..1023 passes) never explode into 10^6+ walks; single-pass and
  // small multi-pass domains remain exact as before.
  const uint64_t walks_per_leaf = (pricing && pricing->passes() > 1) ? uint64_t(pricing->passes()) + 1 : 1;
  const uint64_t exact_leaf_limit = std::max<uint64_t>(1, kExactStateLimit / walks_per_leaf);
  const bool use_branch_and_bound = class_states <= exact_leaf_limit;
  // member_states <= kExactStateLimit + 1 and searched_objects < 2^32: check without wrapping.
  const uint64_t member_work =
      (member_states > kMemberWorkLimit / walks_per_leaf) ? kMemberWorkLimit + 1 : member_states * walks_per_leaf;
  const bool member_search = use_branch_and_bound && member_states <= exact_leaf_limit &&
                             member_work <= kMemberWorkLimit / std::max<uint64_t>(searched_objects, 1);

  std::vector<int> pull_aheads =
      input.candidate_pull_ahead.empty() ? std::vector<int>{1, 2} : input.candidate_pull_ahead;
  std::vector<int> stage_aheads =
      input.candidate_stage_ahead.empty() ? std::vector<int>{1, 2} : input.candidate_stage_ahead;
  // The deepest legal pull_ahead for this shape: the minimum over the source manifest and (with a pricing)
  // every actual pass of max(1, steps) -- the bound load_plan/start_pass enforce per pass, so a narrowed tail
  // with fewer steps than a long pass (or than the source) lowers the searched bound. Only depths inside it
  // are searched, and the defaults stay {1, 2} (no deeper default).
  const int source_pull_limit = std::max(1, int(m.steps.size()));
  int pull_limit = source_pull_limit;
  int tightest_pass = -1;
  int tightest_pass_limit = 0;
  if (pricing) {
    pull_limit = std::min(pull_limit, pricing->max_pull_ahead());
    for (int k = 0; k < pricing->passes(); ++k) {
      const int pa = std::max(1, int(pricing->manifest(k)->steps.size()));
      if (tightest_pass < 0 || pa < tightest_pass_limit) {
        tightest_pass = k;
        tightest_pass_limit = pa;
      }
    }
  }
  pull_aheads.erase(std::remove_if(pull_aheads.begin(), pull_aheads.end(),
                                   [&](int pa) { return pa < 1 || pa > pull_limit; }),
                    pull_aheads.end());
  if (pull_aheads.empty()) {
    if (!input.candidate_pull_ahead.empty()) {
      // Every explicit depth is illegal for this shape: refuse it (naming the limiting segment) rather than
      // silently substituting depth 1, which was never asked for.
      std::ostringstream ss;
      ss << "solve_prefill_residency: pull_ahead candidates {";
      for (size_t i = 0; i < input.candidate_pull_ahead.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << input.candidate_pull_ahead[i];
      }
      ss << "} are all outside [1, " << pull_limit << "] (source manifest: " << m.steps.size() << " steps";
      if (pricing && tightest_pass >= 0) {
        const PrefillPass& tp = pricing->pass(tightest_pass);
        ss << "; pass " << tp.index << " [" << tp.pos << ", " << tp.end()
           << "): " << pricing->manifest(tightest_pass)->steps.size() << " steps";
      }
      ss << "): no explicit depth is legal and none is substituted";
      ResidencySolverResult refused = fail(ss.str());
      refused.fail_kind = ResidencyFailKind::other;
      return refused;
    }
    pull_aheads.push_back(1);  // the defaults filtered by a limit that is always >= 1: depth 1 stands
  }
  // Duplicate depths would price identical walks again: keep each legal pull once, in first-seen order (stage
  // depths get the same dedup per pull below, where 0 reads as the pull).
  {
    std::vector<int> deduped;
    for (int pa : pull_aheads) {
      if (std::find(deduped.begin(), deduped.end(), pa) == deduped.end()) deduped.push_back(pa);
    }
    pull_aheads = std::move(deduped);
  }
  // A negative stage depth names no walk (the walk refuses stage_ahead < 0; 0 is legal and means the pull), so it
  // is dropped like an illegal pull; an explicit list of nothing else refuses rather than substituting a depth
  // that was never asked for.
  if (!input.candidate_stage_ahead.empty() &&
      std::all_of(stage_aheads.begin(), stage_aheads.end(), [](int sa) { return sa < 0; })) {
    std::ostringstream ss;
    ss << "solve_prefill_residency: stage_ahead candidates {";
    for (size_t i = 0; i < input.candidate_stage_ahead.size(); ++i) {
      if (i > 0) ss << ", ";
      ss << input.candidate_stage_ahead[i];
    }
    ss << "} are all negative (0 = pull_ahead): no explicit depth is legal and none is substituted";
    ResidencySolverResult refused = fail(ss.str());
    refused.fail_kind = ResidencyFailKind::other;
    return refused;
  }
  stage_aheads.erase(std::remove_if(stage_aheads.begin(), stage_aheads.end(), [](int sa) { return sa < 0; }),
                     stage_aheads.end());
  if (stage_aheads.empty()) stage_aheads.push_back(1);

  WalkOptions wopt;
  wopt.vmm = input.speeds.vmm;
  wopt.stream_arena_kind_mask = input.stream_arena_kind_mask;
  wopt.include_lent_in_arena = input.include_lent_in_arena;
  wopt.pack_resident_weights_in_pool = input.pack_resident_weights_in_pool;
  wopt.held_granule_bytes = input.held_granule_bytes;
  wopt.stage_bw_bytes_per_ms = input.speeds.stage_bytes_per_ms;

  // With a pricing every candidate walks under the bind's contract (so a one-pass split reuses that walk) and the KV
  // placement policy reads the tightest pass's device budget; the source timing is priced only for the knapsack's
  // stall map (the branch and bound compares quotes alone).
  CandidatePricer pricer;
  pricer.wopt = pricing ? pricing->walk_options() : wopt;
  pricer.budget = budget;
  pricer.pricing = pricing;
  pricer.source_timing = !pricing || !use_branch_and_bound;
  pricer.policy_device_bytes = input.budgets.device_bytes;
  if (pricing) {
    pricer.policy_device_bytes = 0;
    for (int k = 0; k < pricing->passes(); ++k) {
      const uint64_t dev = pricing->budgets(k).device_bytes;
      if (dev > 0 && (pricer.policy_device_bytes == 0 || dev < pricer.policy_device_bytes)) {
        pricer.policy_device_bytes = dev;
      }
    }
  }

  EvaluatedPlan global_best;
  bool have_global_best = false;
  std::string last_infeasible_reason;
  ResidencyFailKind last_fail_kind = ResidencyFailKind::other;
  auto classify_fail = [&](const EvaluatedPlan& ev) -> ResidencyFailKind {
    if (pricing) return ev.quote ? ev.quote->fail_kind : ResidencyFailKind::other;
    const WalkResult& wr = ev.wr;
    if (!wr.valid) return ResidencyFailKind::other;
    if (input.budgets.device_bytes > 0 && held_vram_of(wr) > input.budgets.device_bytes) return ResidencyFailKind::vram;
    if (input.budgets.pinned_bytes > 0 && wr.host_peak_bytes > input.budgets.pinned_bytes)
      return ResidencyFailKind::pinned;
    if (input.budgets.ram_bytes > 0 && private_ram_of(wr) > input.budgets.ram_bytes) return ResidencyFailKind::ram;
    return ResidencyFailKind::other;
  };

  // Every normalized (pull, stage) pair is searched. A winner that stages nothing at one stage proves nothing
  // about the other leaves at another stage: a different residency leaf may stage pageable pieces there and win
  // there (or only fit there), so the remaining stages are never skipped on a zero-pageable winner. The only
  // stage dedup is of identical effective depths, done per pull above the loop (0 reads as the pull).
  // A leaf whose walk is invalid, whose timing is refused, or whose quote is refused (or unpriced on a fitting
  // pass) is proven neither feasible nor budget-infeasible, so it bars the exact claim below.
  bool saw_unproven_leaf = false;
  for (int pull_ahead : pull_aheads) {
    if (budget->exhausted) break;  // a refused walk truncates every remaining depth too: stop, winner kept
    std::vector<int> stage_depths;
    for (int stage_ahead : stage_aheads) {
      const int eff = stage_ahead > 0 ? stage_ahead : pull_ahead;  // 0 = pull_ahead
      if (std::find(stage_depths.begin(), stage_depths.end(), eff) == stage_depths.end())
        stage_depths.push_back(eff);
    }
    for (int stage_ahead : stage_depths) {
      EvaluatedPlan depth_best;
      bool have_depth_best = false;

      if (use_branch_and_bound) {
        std::vector<int> res_counts(classes.size(), 0);
        std::vector<uint8_t> hold_flags(m.objects.size(), 0);
        // The member search flags each resident object; the class search keeps each class's first members.
        std::vector<uint8_t> resident_members(member_search ? m.objects.size() : 0, 0);
        size_t leaves_priced = 0;
        std::string last_leaf_error;  // with a pricing: the last refused leaf's quote (which pass, which budget)
        auto dfs = [&](auto& self, size_t idx, uint64_t cur_res_bytes) -> void {
          if (prune_device_bytes > 0 && cur_res_bytes + prune_ws_bytes > prune_device_bytes) return;
          // The prune comes first: a budget spent exactly by the previous leaf still proves pruned branches
          // walk-free.  `exhausted` latches only on a refused walk, so returning here stops the enumeration at
          // once without marking a traversal that merely finished on the cap as truncated.
          if (budget->exhausted) return;
          if (idx == classes.size() + row_gap_objs.size()) {
            ++leaves_priced;
            EvaluatedPlan ev = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead, stage_ahead,
                                                  input, pricer,
                                                  member_search ? &resident_members : nullptr);
            if (!ev.feasible && pricing) {
              last_leaf_error = ev.budget_truncated
                                    ? "walk budget exhausted at " + std::to_string(budget->walks_used) + " walks"
                                    : ev.quote ? ev.quote->error : (ev.wr.error ? ev.wr.error : "walk failed");
            }
            // Proven only when the leaf was actually priced over its domain: one walk priced (its fit then
            // decides), or a valid quote that is feasible or names a pass outside its own budgets. An invalid
            // walk, a refused timing, a refused quote, or an unpriced fitting pass proves neither.
            const bool proven =
                !ev.budget_truncated &&
                (pricing ? (ev.quote && ev.quote->valid &&
                           (ev.feasible ||
                            std::any_of(ev.quote->passes.begin(), ev.quote->passes.end(),
                                        [](const PrefillPassPrice& pp) { return !pp.fits; })))
                         : (ev.meas.walked && ev.meas.priced));
            if (!proven) saw_unproven_leaf = true;
            if (ev.feasible && (!have_depth_best || better_measure(ev.meas, depth_best.meas))) {
              depth_best = std::move(ev);
              have_depth_best = true;
            }
            return;
          }
          if (idx < classes.size()) {
            const EquivalenceClass& c = classes[idx];
            const int cnt = int(c.object_ids.size());
            // Counts past the device prune would return at once; stopping there also keeps the byte sum exact.
            const bool capped = prune_device_bytes > 0;
            const uint64_t room = capped ? device_room - std::min(device_room, cur_res_bytes) : 0;
            const int r_max = capped ? int(std::min<uint64_t>(uint64_t(cnt), room / c.bytes)) : cnt;
            for (int r = 0; r <= r_max; ++r) {
              if (budget->exhausted) break;
              res_counts[idx] = r;
              const uint64_t bytes = capped ? cur_res_bytes + uint64_t(r) * c.bytes : 0;
              if (!member_search) {
                self(self, idx + 1, bytes);
                continue;
              }
              // Every r-subset of the members, in lexicographic order of their positions.
              std::vector<int> pick(static_cast<size_t>(r));
              std::iota(pick.begin(), pick.end(), 0);
              for (;;) {
                for (int k : pick) resident_members[size_t(c.object_ids[size_t(k)])] = 1;
                self(self, idx + 1, bytes);
                for (int k : pick) resident_members[size_t(c.object_ids[size_t(k)])] = 0;
                if (budget->exhausted) break;
                int i = r - 1;
                while (i >= 0 && pick[size_t(i)] == cnt - r + i) --i;
                if (i < 0) break;
                ++pick[size_t(i)];
                for (int j = i + 1; j < r; ++j) pick[size_t(j)] = pick[size_t(j - 1)] + 1;
              }
            }
            res_counts[idx] = 0;
          } else {
            const int rr_id = row_gap_objs[idx - classes.size()].id;
            hold_flags[size_t(rr_id)] = 0;
            self(self, idx + 1, cur_res_bytes);
            if (budget->exhausted) return;
            hold_flags[size_t(rr_id)] = 1;
            self(self, idx + 1, cur_res_bytes);
            hold_flags[size_t(rr_id)] = 0;
          }
        };
        dfs(dfs, 0, 0);
        if (!have_depth_best) {
          std::ostringstream ss;
          ss << "pull_ahead=" << pull_ahead << " stage_ahead=" << stage_ahead << ": none of " << leaves_priced
             << " priced " << (member_search ? "member subsets" : "class counts") << " fits";
          if (!last_leaf_error.empty()) ss << " (last: " << last_leaf_error << ")";
          last_infeasible_reason = ss.str();
        }
      } else {
        // Stage B: Exact-evaluated Marginal-Gain Knapsack + Local 1-Swap Refinement (weights + row_result holds).
        // Every budget reading below is the candidate's measure: its one walk against input.budgets, or with a
        // pricing its quote (each pass against its own budgets; peaks the largest pass's, shortfalls the worst's).
        auto ram_ok_or_improved = [&](const EvaluatedPlan& cand, const EvaluatedPlan& base) {
          if (base.meas.ram_fits) return cand.meas.ram_fits;
          return cand.meas.private_ram_bytes <= base.meas.private_ram_bytes;
        };
        auto dev_fits = [&](const EvaluatedPlan& cand) { return cand.meas.device_fits; };
        auto pinned_fits = [&](const EvaluatedPlan& cand) { return cand.meas.pinned_fits; };

        std::vector<int> obj_to_class(m.objects.size(), -1);
        for (size_t g = 0; g < classes.size(); ++g) {
          for (int id : classes[g].object_ids) obj_to_class[size_t(id)] = int(g);
        }
        std::vector<int> obj_to_row(m.objects.size(), -1);
        for (size_t r = 0; r < row_gap_objs.size(); ++r) {
          obj_to_row[size_t(row_gap_objs[r].id)] = int(r);
        }

        auto run_knapsack_seed = [&](std::vector<uint8_t> hold_flags) -> EvaluatedPlan {
          std::vector<int> res_counts(classes.size(), 0);
          EvaluatedPlan cur = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead, stage_ahead,
                                                 input, pricer);
          if (cur.budget_truncated || !cur.meas.walked) {
            last_infeasible_reason = cur.budget_truncated
                                         ? "walk budget exhausted at " + std::to_string(budget->walks_used) + " walks"
                                         : !cur.wr.valid ? (cur.wr.error ? cur.wr.error : "walk failed")
                                                         : cur.quote ? cur.quote->error : "prefill quote missing";
            return cur;
          }
          // Multi-pass fast-path: after Seed A's floor candidate (r=0), when every weight class fits inside
          // device_room, test all-resident once. If it fits with zero transfer traffic, zero exposed stalls, and
          // zero move-home, it hits the exact compute lower bound and no subset can improve on it (avoids
          // O(classes * passes) knapsack steps on narrow-chunk prompts that easily fit VRAM).
          EvaluatedPlan all_res_seed;
          if (walks_per_leaf > 1 && !classes.empty() && !budget->exhausted) {
            uint64_t total_class_bytes = 0;
            bool overflow = false;
            for (const auto& c : classes) {
              const uint64_t cb = c.bytes * uint64_t(c.object_ids.size());
              if (total_class_bytes > UINT64_MAX - cb) {
                overflow = true;
                break;
              }
              total_class_bytes += cb;
            }
            if (!overflow && (prune_device_bytes == 0 || total_class_bytes <= device_room)) {
              std::vector<int> full_res(classes.size(), 0);
              for (size_t g = 0; g < classes.size(); ++g) full_res[g] = int(classes[g].object_ids.size());
              EvaluatedPlan trial = evaluate_residency(m, classes, meta, full_res, hold_flags, pull_ahead, stage_ahead,
                                                       input, pricer);
              if (trial.feasible) {
                const double home_ms = trial.quote ? trial.quote->home_ms()
                                                   : (trial.timing.decode_copy_back_ms + trial.timing.kv_reload_ms +
                                                      trial.timing.transition_vmm_ms);
                const double exp_ms =
                    trial.quote ? trial.quote->exposed_transfer_ms : trial.timing.exposed_transfer_total_ms;
                if (trial.meas.keys.traffic_bytes == 0 && home_ms <= kMsEps && exp_ms <= kMsEps &&
                    (!cur.feasible || better_measure(trial.meas, cur.meas))) {
                  return trial;
                }
                all_res_seed = std::move(trial);
              }
            }
          }
          // Fast floor refusal when even emptying the entire streaming arena cannot fit device_bytes (one walk only:
          // a quote keeps no pass's arena, and the solved shape's budget is no pass's).
          if (!pricing && input.budgets.device_bytes > 0 &&
              held_vram_of(cur.wr) > input.budgets.device_bytes + cur.wr.stream_arena_bytes) {
            std::ostringstream ss;
            ss << "pull_ahead=" << pull_ahead << " floor non-arena VRAM ("
               << (held_vram_of(cur.wr) - cur.wr.stream_arena_bytes) << " B, held=" << held_vram_of(cur.wr)
               << " B) exceeds device budget (" << input.budgets.device_bytes << " B)";
            last_infeasible_reason = ss.str();
            return cur;
          }
          // If this seed starts with held row_results that overflow device_bytes, binary-search the longest
          // highest-density prefix [0, k) of row_gap_objs whose held VRAM fits device_bytes.
          if (!dev_fits(cur) && !row_gap_objs.empty()) {
            size_t lo = 0;
            size_t hi = row_gap_objs.size();
            for (const auto& rm : row_gap_objs) hold_flags[size_t(rm.id)] = 0;
            EvaluatedPlan best_prefix = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead,
                                                           stage_ahead, input, pricer);
            if (best_prefix.meas.walked && dev_fits(best_prefix)) {
              while (lo + 1 < hi && !budget->exhausted) {
                const size_t mid = lo + (hi - lo) / 2;
                for (size_t r = 0; r < row_gap_objs.size(); ++r) {
                  hold_flags[size_t(row_gap_objs[r].id)] = (r < mid) ? 1 : 0;
                }
                EvaluatedPlan probe = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead,
                                                         stage_ahead, input, pricer);
                if (probe.meas.walked && dev_fits(probe)) {
                  lo = mid;
                  best_prefix = std::move(probe);
                } else {
                  hi = mid;
                }
              }
              for (size_t r = 0; r < row_gap_objs.size(); ++r) {
                hold_flags[size_t(row_gap_objs[r].id)] = (r < lo) ? 1 : 0;
              }
              cur = std::move(best_prefix);
            } else {
              cur = std::move(best_prefix);
            }
          }
          if (!dev_fits(cur)) {
            last_fail_kind = ResidencyFailKind::vram;
            return cur;
          }
          // Fast-fail on irreducible host pinned or total RAM overflow (e.g., 384K contexts where fixed
          // pinned weights + session KV + staging ring already exceed budgets.pinned_bytes): Phase 1/2/3 only
          // accepts candidates satisfying pinned_fits(), so spinning through kMaxSeedWalks cannot repair it.
          if (!pinned_fits(cur)) {
            uint64_t non_other_pinned_w = 0;
            uint64_t streamed_pg_w = 0;
            uint64_t max_pg_piece = 0;
            for (const auto& c : classes) {
              for (int id : c.object_ids) {
                const bool is_pg = size_t(id) < cur.wp.host_pageable.size() && cur.wp.host_pageable[size_t(id)] != 0;
                if (is_pg) {
                  streamed_pg_w += m.objects[size_t(id)].bytes;
                  max_pg_piece = std::max(max_pg_piece, m.objects[size_t(id)].bytes);
                } else if (!c.moves_off_other_phase) {
                  non_other_pinned_w += m.objects[size_t(id)].bytes;
                }
              }
            }
            // Weights made resident sit in every pass, so the tightest pass's room bounds what any pass can shed.
            const uint64_t dev_spare = cur.meas.device_spare_bytes;
            const uint64_t ring = cur.meas.stage_ring_bytes;
            // Even if every byte of dev_spare were used to make weights resident, pinned peak can decrease by at
            // most min(non_other_pinned_w, dev_spare) plus stage_ring_bytes (only if all pageable weights fit).
            const uint64_t max_ring_save =
                (streamed_pg_w <= dev_spare)
                    ? ring
                    : (ring > uint64_t(pull_ahead + 1) * max_pg_piece ? (ring - uint64_t(pull_ahead + 1) * max_pg_piece)
                                                                      : 0);
            const uint64_t max_weight_pinned_save = std::min(non_other_pinned_w, dev_spare) + max_ring_save;
            if (cur.meas.pinned_deficit_bytes > max_weight_pinned_save) {
              last_fail_kind = ResidencyFailKind::pinned;
              return cur;
            }
          }
          if (!cur.meas.ram_fits) {
            uint64_t non_other_w = 0;
            for (const auto& c : classes) {
              if (!c.moves_off_other_phase) {
                non_other_w += c.bytes * uint64_t(c.object_ids.size());
              }
            }
            const uint64_t dev_spare = cur.meas.device_spare_bytes;
            const uint64_t max_ram_save = std::min(non_other_w, dev_spare) + cur.meas.stage_ring_bytes;
            if (cur.meas.ram_deficit_bytes > max_ram_save) {
              last_fail_kind = ResidencyFailKind::ram;
              return cur;
            }
          }

          // M3 O(1) bulk single-copy RAM / pinned repair + pre-Phase-2 load pageable-spill relief:
          // when floor residency (r=0) fits VRAM with spare room but either (a) overflows host RAM or pinned budget
          // (e.g. 384K-1M contexts), or (b) is deciding permanent host tiers before Phase 2 (fixed_host_pageable empty)
          // and silently spilled streamed weights to host_pageable despite idle VRAM, promote a bulk batch of
          // !moves_off_other_phase (decode-resident) single-copy weights into spare VRAM in ONE walk instead of
          // leaving gigabytes spilled to pageable RAM and copying them back to VRAM for decode anyway.
          const bool bulk_pg_relief = input.fixed_host_pageable.empty() && cur.meas.pageable_bytes > 0;
          if (cur.meas.walked && !budget->exhausted && dev_fits(cur) &&
              (!pinned_fits(cur) || !cur.meas.ram_fits || bulk_pg_relief)) {
            const uint64_t ram_def = cur.meas.ram_deficit_bytes;
            const uint64_t pin_def = cur.meas.pinned_deficit_bytes;
            const uint64_t pg_def = bulk_pg_relief ? cur.meas.pageable_bytes : 0;
            const uint64_t need_save = std::max({ram_def, pin_def, pg_def});
            uint64_t dev_spare = cur.meas.device_spare_bytes;
            if (bulk_pg_relief && ram_def == 0 && pin_def == 0 && input.decode_held_peak_bytes > 0) {
              const uint64_t dec_spare = input.decode_held_peak_bytes > cur.meas.held_vram_bytes
                                             ? (input.decode_held_peak_bytes - cur.meas.held_vram_bytes)
                                             : 0;
              dev_spare = std::min(dev_spare, dec_spare);
            }
            if (need_save > 0 && dev_spare > 0) {
              std::vector<size_t> order;
              order.reserve(classes.size());
              for (size_t g = 0; g < classes.size(); ++g) {
                if (!classes[g].moves_off_other_phase && res_counts[g] < int(classes[g].object_ids.size())) {
                  order.push_back(g);
                }
              }
              std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                const bool apg = size_t(classes[a].object_ids[0]) < cur.wp.host_pageable.size() &&
                                 cur.wp.host_pageable[size_t(classes[a].object_ids[0])] != 0;
                const bool bpg = size_t(classes[b].object_ids[0]) < cur.wp.host_pageable.size() &&
                                 cur.wp.host_pageable[size_t(classes[b].object_ids[0])] != 0;
                // If repairing pinned (not RAM), prefer pinned weights first; otherwise prefer highest pull_count.
                if (pin_def > 0 && ram_def == 0 && apg != bpg) return !apg;
                if (classes[a].pull_count != classes[b].pull_count) return classes[a].pull_count > classes[b].pull_count;
                if (apg != bpg) return apg > bpg;
                return a < b;
              });
              // Reserve 2 VMM granules of slack so bulk promotion clears granule rounding cleanly without a 92% magic ratio.
              const uint64_t bulk_gran = std::max<uint64_t>(input.held_granule_bytes, 2ull << 20);
              const uint64_t vram_cap = dev_spare > 2 * bulk_gran ? (dev_spare - 2 * bulk_gran) : dev_spare;
              const uint64_t target_bytes = std::min<uint64_t>(vram_cap, need_save + (need_save / 10u) + (64ull << 20));
              auto build_bulk = [&](uint64_t byte_lim) {
                std::vector<int> trial_res = res_counts;
                uint64_t acc = 0;
                for (size_t g : order) {
                  if (acc >= byte_lim) break;
                  const uint64_t cb = std::max<uint64_t>(classes[g].bytes, 1);
                  const int rem = int(classes[g].object_ids.size()) - trial_res[g];
                  const int take = std::min(rem, int((byte_lim - acc + cb - 1) / cb));
                  if (take > 0) {
                    trial_res[g] += take;
                    acc += uint64_t(take) * cb;
                  }
                }
                return trial_res;
              };
              const uint64_t min_lim = std::min<uint64_t>(target_bytes, 64ull << 20);
              for (uint64_t lim = target_bytes; lim >= min_lim && lim > 0; lim = (lim * 3u) / 4u) {
                std::vector<int> trial_res = build_bulk(lim);
                EvaluatedPlan cand = evaluate_residency(m, classes, meta, trial_res, hold_flags, pull_ahead,
                                                        stage_ahead, input, pricer);
                if (cand.budget_truncated) break;
                const bool accepted =
                    !cur.feasible
                        ? (cand.feasible || cand.meas.private_ram_bytes < cur.meas.private_ram_bytes ||
                           cand.meas.pinned_peak_bytes < cur.meas.pinned_peak_bytes)
                        : (cand.feasible && cand.meas.pageable_bytes < cur.meas.pageable_bytes &&
                           time_gain(cur.meas, cand.meas) >= -kMsEps &&
                           (input.decode_held_peak_bytes == 0 ||
                            cand.meas.held_vram_bytes <= input.decode_held_peak_bytes));
                if (cand.meas.walked && dev_fits(cand) && accepted) {
                  res_counts = std::move(trial_res);
                  cur = std::move(cand);
                  break;
                }
                if (lim == min_lim || (!cur.feasible && lim < need_save)) break;
              }
            }
          }

          // Phase 1: Stall-Elimination Marginal-Gain Loop (weights and row_result holds compete on dt / dv).
          const size_t seed_walk_start = budget->walks_used;
          const size_t default_seed_walks =
              walks_per_leaf > 1 ? std::max<size_t>(size_t(16) * size_t(walks_per_leaf), 4096) : 120;
          const size_t kMaxSeedWalks = input.max_seed_walks > 0 ? input.max_seed_walks : default_seed_walks;
          int phase1_iters = 0;
          while (cur.timing.valid && cur.timing.exposed_transfer_total_ms > kMsEps && phase1_iters < 32 &&
                 !budget->exhausted && (budget->walks_used - seed_walk_start) < kMaxSeedWalks) {
            ++phase1_iters;
            std::vector<double> class_stall_weight(classes.size(), 0.0);
            std::vector<double> row_stall_weight(row_gap_objs.size(), 0.0);
            auto credit_pieces = [&](const std::vector<Piece>& pieces, double exp_ms) {
              for (const Piece& p : pieces) {
                if (p.object < 0 || size_t(p.object) >= m.objects.size()) continue;
                const int g = obj_to_class[size_t(p.object)];
                if (g >= 0 && res_counts[size_t(g)] < int(classes[size_t(g)].object_ids.size())) {
                  class_stall_weight[size_t(g)] += exp_ms;
                }
                const int rr = obj_to_row[size_t(p.object)];
                if (rr >= 0 && !hold_flags[size_t(p.object)]) {
                  row_stall_weight[size_t(rr)] += exp_ms;
                }
              }
            };
            for (const auto& st : cur.timing.steps) {
              if (st.exposed_transfer_ms <= kMsEps) continue;
              if (st.step_index < pull_ahead) {
                credit_pieces(cur.wr.pull_before_first, st.exposed_transfer_ms);
                credit_pieces(cur.wr.stage_before_first, st.exposed_transfer_ms);
              } else {
                const int issuer = st.step_index - pull_ahead;
                credit_pieces(cur.wr.steps[size_t(issuer)].pull_for_next, st.exposed_transfer_ms);
                if (issuer > 0) credit_pieces(cur.wr.steps[size_t(issuer - 1)].write_back, st.exposed_transfer_ms);
                const int stager = issuer - (stage_ahead > 0 ? stage_ahead : pull_ahead);
                if (stager >= 0) credit_pieces(cur.wr.steps[size_t(stager)].stage, st.exposed_transfer_ms);
                else credit_pieces(cur.wr.stage_before_first, st.exposed_transfer_ms);
              }
            }

            std::vector<size_t> cand_classes;
            for (size_t g = 0; g < classes.size(); ++g) {
              if (class_stall_weight[g] > 0.0) cand_classes.push_back(g);
            }
            std::sort(cand_classes.begin(), cand_classes.end(), [&](size_t a, size_t b) {
              const double da = class_stall_weight[a] / double(std::max<uint64_t>(classes[a].bytes, 1));
              const double db = class_stall_weight[b] / double(std::max<uint64_t>(classes[b].bytes, 1));
              return da != db ? da > db : a < b;
            });
            if (cand_classes.size() > 4) cand_classes.resize(4);

            std::vector<size_t> cand_rows;
            for (size_t r = 0; r < row_gap_objs.size(); ++r) {
              if (row_stall_weight[r] > 0.0) cand_rows.push_back(r);
            }
            std::sort(cand_rows.begin(), cand_rows.end(), [&](size_t a, size_t b) {
              const double da = row_stall_weight[a] / double(std::max<uint64_t>(row_gap_objs[a].bytes, 1));
              const double db = row_stall_weight[b] / double(std::max<uint64_t>(row_gap_objs[b].bytes, 1));
              return da != db ? da > db : a < b;
            });
            if (cand_rows.size() > 3) cand_rows.resize(3);

            if (cand_classes.empty() && cand_rows.empty()) break;

            int best_g = -1;
            int best_rr = -1;
            double best_density = -1.0;
            EvaluatedPlan best_cand;

            auto consider = [&](int g, int rr, EvaluatedPlan&& cand) {
              if (!cand.meas.usable || !dev_fits(cand) || !pinned_fits(cand) || !ram_ok_or_improved(cand, cur)) return;
              const double dt = time_gain(cur.meas, cand.meas);
              if (dt <= kMsEps) return;
              const uint64_t cand_held = cand.meas.held_vram_bytes, cur_held = cur.meas.held_vram_bytes;
              const uint64_t dv = cand_held > cur_held ? cand_held - cur_held : 0;
              const double density = (dv == 0) ? (1e30 + dt) : (dt / double(dv));
              if (density > best_density + 1e-18 ||
                  (std::abs(density - best_density) <= 1e-18 && (best_g >= 0 || best_rr >= 0) &&
                   better_measure(cand.meas, best_cand.meas))) {
                best_density = density;
                best_g = g;
                best_rr = rr;
                best_cand = std::move(cand);
              }
            };

            for (size_t g : cand_classes) {
              if ((budget->exhausted || (budget->walks_used - seed_walk_start) >= kMaxSeedWalks)) break;
              res_counts[g] += 1;
              EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead, stage_ahead,
                                                      input, pricer);
              res_counts[g] -= 1;
              consider(int(g), -1, std::move(cand));
            }
            for (size_t rr : cand_rows) {
              if ((budget->exhausted || (budget->walks_used - seed_walk_start) >= kMaxSeedWalks)) break;
              const int id = row_gap_objs[rr].id;
              hold_flags[size_t(id)] = 1;
              EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead, stage_ahead,
                                                      input, pricer);
              hold_flags[size_t(id)] = 0;
              consider(-1, int(rr), std::move(cand));
            }

            if (best_g < 0 && best_rr < 0) break;
            if (best_rr >= 0) {
              hold_flags[size_t(row_gap_objs[size_t(best_rr)].id)] = 1;
              cur = std::move(best_cand);
            } else {
              res_counts[size_t(best_g)] += 1;
              cur = std::move(best_cand);
              const int rem_after = int(classes[size_t(best_g)].object_ids.size()) - res_counts[size_t(best_g)];
              if (rem_after > 0 && cur.timing.exposed_transfer_total_ms > kMsEps) {
                int step = 1;
                while (res_counts[size_t(best_g)] < int(classes[size_t(best_g)].object_ids.size()) &&
                       cur.timing.exposed_transfer_total_ms > kMsEps &&
                       !budget->exhausted && (budget->walks_used - seed_walk_start) < kMaxSeedWalks) {
                  const int try_k =
                      std::min(step, int(classes[size_t(best_g)].object_ids.size()) - res_counts[size_t(best_g)]);
                  res_counts[size_t(best_g)] += try_k;
                  EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead,
                                                          stage_ahead, input, pricer);
                  if (cand.meas.usable && dev_fits(cand) && pinned_fits(cand) && ram_ok_or_improved(cand, cur) &&
                      time_gain(cur.meas, cand.meas) > kMsEps) {
                    cur = std::move(cand);
                    step = std::min(step * 2, 8);
                  } else {
                    res_counts[size_t(best_g)] -= try_k;
                    if (step > 1) step /= 2;
                    else break;
                  }
                }
              }
            }
          }

          // Phase 2: Unified Value-Density Packing (weights + unheld row_result objects ranked by traffic saved / byte).
          struct PackItem {
            bool is_row = false;
            size_t idx = 0;
            double density = 0.0;
            bool saves_ram = true;
            bool is_pageable = false;
            int first_use = 0;
            int tie_id = 0;
          };
          std::vector<uint8_t> row_rejected(row_gap_objs.size(), 0);
          std::vector<uint8_t> class_rejected(classes.size(), 0);
          for (;;) {
            if ((budget->exhausted || (budget->walks_used - seed_walk_start) >= kMaxSeedWalks)) break;
            const bool need_ram_repair = !cur.meas.ram_fits;
            std::vector<PackItem> items;
            for (size_t g = 0; g < classes.size(); ++g) {
              if (res_counts[g] >= int(classes[g].object_ids.size()) || class_rejected[g]) continue;
              const int next_id = classes[g].object_ids[size_t(res_counts[g])];
              const bool pg = size_t(next_id) < cur.wp.host_pageable.size() && cur.wp.host_pageable[size_t(next_id)] != 0;
              items.push_back({false, g, double(classes[g].pull_count) * (pg ? 2.0 : 1.0),
                               !classes[g].moves_off_other_phase, pg, classes[g].first_use_step,
                               classes[g].object_ids.front()});
            }
            for (size_t r = 0; r < row_gap_objs.size(); ++r) {
              if (hold_flags[size_t(row_gap_objs[r].id)] || row_rejected[r]) continue;
              items.push_back({true, r, row_gap_objs[r].traffic_density, true, false, row_gap_objs[r].first_use_step,
                               row_gap_objs[r].id});
            }
            if (items.empty()) break;

            std::sort(items.begin(), items.end(), [&](const PackItem& a, const PackItem& b) {
              if (need_ram_repair && a.saves_ram != b.saves_ram) return a.saves_ram > b.saves_ram;
              if (std::abs(a.density - b.density) > 1e-12) return a.density > b.density;
              if (a.is_pageable != b.is_pageable) return a.is_pageable > b.is_pageable;
              if (a.saves_ram != b.saves_ram) return a.saves_ram > b.saves_ram;
              if (a.first_use != b.first_use) return a.first_use < b.first_use;
              return a.tie_id < b.tie_id;
            });

            bool added_any = false;
            const uint64_t prev_held = cur.meas.held_vram_bytes;
            for (const PackItem& item : items) {
              if ((budget->exhausted || (budget->walks_used - seed_walk_start) >= kMaxSeedWalks)) break;
              if (item.is_row) {
                const int id = row_gap_objs[item.idx].id;
                hold_flags[size_t(id)] = 1;
                EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead,
                                                        stage_ahead, input, pricer);
                if (cand.budget_truncated) {
                  hold_flags[size_t(id)] = 0;
                  break;
                }
                const bool repairs_ram =
                    need_ram_repair && cand.meas.private_ram_bytes < cur.meas.private_ram_bytes;
                if (cand.meas.usable && dev_fits(cand) && pinned_fits(cand) && ram_ok_or_improved(cand, cur) &&
                    (repairs_ram || time_gain(cur.meas, cand.meas) >= -kMsEps)) {
                  cur = std::move(cand);
                  if (cur.meas.held_vram_bytes < prev_held) {
                    std::fill(row_rejected.begin(), row_rejected.end(), 0);
                    std::fill(class_rejected.begin(), class_rejected.end(), 0);
                  }
                  added_any = true;
                  break;
                }
                hold_flags[size_t(id)] = 0;
                row_rejected[item.idx] = 1;
                continue;
              }
              const size_t g = item.idx;
              const int rem = int(classes[g].object_ids.size()) - res_counts[g];
              if (rem <= 0) continue;

              auto try_add = [&](int k, EvaluatedPlan* ev_out) -> bool {
                res_counts[g] += k;
                EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead,
                                                        stage_ahead, input, pricer);
                res_counts[g] -= k;
                if (!cand.meas.usable || !dev_fits(cand) || !pinned_fits(cand)) return false;
                if (!ram_ok_or_improved(cand, cur)) return false;
                const bool repairs_ram =
                    need_ram_repair && cand.meas.private_ram_bytes < cur.meas.private_ram_bytes;
                if (!repairs_ram) {
                  // Under the shared phase pool (decode_held_peak_bytes > 0), decode-resident weights above
                  // stream_arena_bytes already survive prefill untouched in high_zone at 0 ms cost; promoting
                  // zero-gain single-copy weights into phase=0 resident_holds_ adds D2H retirement churn when pass
                  // width changes without improving prefill or decode copy-back time. Exception: before Phase 2
                  // (fixed_host_pageable empty), eliminating residual pageable spill into spare VRAM within
                  // decode_held_peak_bytes saves host RAM and eliminates staging without worsening pass time.
                  const bool relieves_load_pageable =
                      input.fixed_host_pageable.empty() && cand.meas.pageable_bytes < cur.meas.pageable_bytes &&
                      (input.decode_held_peak_bytes == 0 ||
                       cand.meas.held_vram_bytes <= input.decode_held_peak_bytes);
                  const double gain = time_gain(cur.meas, cand.meas);
                  if (input.decode_held_peak_bytes > 0 && cur.feasible && !relieves_load_pageable) {
                    if (gain <= kMsEps) return false;
                  } else if (gain < -kMsEps) {
                    return false;
                  }
                }
                *ev_out = std::move(cand);
                return true;
              };

              EvaluatedPlan cand_all;
              if (try_add(rem, &cand_all)) {
                res_counts[g] += rem;
                cur = std::move(cand_all);
                if (cur.meas.held_vram_bytes < prev_held) {
                  std::fill(row_rejected.begin(), row_rejected.end(), 0);
                  std::fill(class_rejected.begin(), class_rejected.end(), 0);
                }
                added_any = true;
                break;
              }
              if (budget->exhausted) break;
              if (rem == 1) {
                class_rejected[g] = 1;
                continue;
              }

              EvaluatedPlan cand_one;
              if (!try_add(1, &cand_one)) {
                class_rejected[g] = 1;
                continue;
              }
              int lo = 1, hi = rem - 1;
              EvaluatedPlan best_k = std::move(cand_one);
              while (lo < hi && !budget->exhausted && (budget->walks_used - seed_walk_start) < kMaxSeedWalks) {
                const int mid = lo + (hi - lo + 1) / 2;
                EvaluatedPlan cand_mid;
                if (try_add(mid, &cand_mid)) {
                  lo = mid;
                  best_k = std::move(cand_mid);
                } else {
                  hi = mid - 1;
                }
              }
              res_counts[g] += lo;
              cur = std::move(best_k);
              if (cur.meas.held_vram_bytes < prev_held) {
                std::fill(row_rejected.begin(), row_rejected.end(), 0);
                std::fill(class_rejected.begin(), class_rejected.end(), 0);
              }
              added_any = true;
              break;
            }
            if (!added_any) break;
          }

          // Phase 3: Local 1-Swap Refinement at the VRAM boundary (bounded top-6 candidates).
          bool improved_swap = true;
          int swap_rounds = 0;
          while (improved_swap && swap_rounds < 2 && !budget->exhausted &&
                 (budget->walks_used - seed_walk_start) < kMaxSeedWalks) {
            improved_swap = false;
            ++swap_rounds;
            const bool stalled = cur.timing.exposed_transfer_total_ms > kMsEps;
            std::vector<double> class_stall_ms(classes.size(), 0.0);
            if (stalled) {
              for (const auto& st : cur.timing.steps) {
                if (st.exposed_transfer_ms <= kMsEps) continue;
                const auto& pieces = (st.step_index < pull_ahead)
                                         ? cur.wr.pull_before_first
                                         : cur.wr.steps[size_t(st.step_index - pull_ahead)].pull_for_next;
                for (const Piece& p : pieces) {
                  if (p.object >= 0 && size_t(p.object) < obj_to_class.size()) {
                    const int g = obj_to_class[size_t(p.object)];
                    if (g >= 0) class_stall_ms[size_t(g)] += st.exposed_transfer_ms;
                  }
                }
              }
            }
            const uint64_t dev_spare = cur.meas.device_spare_bytes;

            std::vector<size_t> out_cands, in_cands;
            for (size_t g = 0; g < classes.size(); ++g) {
              if (res_counts[g] > 0) out_cands.push_back(g);
              if (res_counts[g] < int(classes[g].object_ids.size())) in_cands.push_back(g);
            }
            std::sort(out_cands.begin(), out_cands.end(), [&](size_t a, size_t b) {
              const bool as = class_stall_ms[a] > kMsEps, bs = class_stall_ms[b] > kMsEps;
              if (as != bs) return as < bs;
              if (classes[a].pull_count != classes[b].pull_count) return classes[a].pull_count < classes[b].pull_count;
              if (classes[a].moves_off_other_phase != classes[b].moves_off_other_phase)
                return classes[a].moves_off_other_phase > classes[b].moves_off_other_phase;
              return classes[a].bytes > classes[b].bytes;
            });
            std::sort(in_cands.begin(), in_cands.end(), [&](size_t a, size_t b) {
              if (std::abs(class_stall_ms[a] - class_stall_ms[b]) > kMsEps) return class_stall_ms[a] > class_stall_ms[b];
              if (classes[a].pull_count != classes[b].pull_count) return classes[a].pull_count > classes[b].pull_count;
              if (classes[a].moves_off_other_phase != classes[b].moves_off_other_phase)
                return classes[a].moves_off_other_phase < classes[b].moves_off_other_phase;
              return classes[a].bytes < classes[b].bytes;
            });
            constexpr size_t kMaxPhase3Cands = 6;
            if (out_cands.size() > kMaxPhase3Cands) out_cands.resize(kMaxPhase3Cands);
            if (in_cands.size() > kMaxPhase3Cands) in_cands.resize(kMaxPhase3Cands);

            for (size_t out_g : out_cands) {
              if (improved_swap || budget->exhausted ||
                  (budget->walks_used - seed_walk_start) >= kMaxSeedWalks)
                break;
              for (size_t in_g : in_cands) {
                if ((budget->exhausted || (budget->walks_used - seed_walk_start) >= kMaxSeedWalks)) break;
                if (in_g == out_g) continue;
                if (cur.meas.device_bounded &&
                    classes[in_g].bytes > classes[out_g].bytes + dev_spare + pricer.wopt.held_granule_bytes) {
                  continue;
                }
                const bool stall_swap = stalled && class_stall_ms[in_g] > kMsEps && class_stall_ms[out_g] <= kMsEps;
                const bool better_density = classes[in_g].pull_count > classes[out_g].pull_count;
                const bool equal_density_better_ram =
                    (classes[in_g].pull_count == classes[out_g].pull_count) &&
                    (!classes[in_g].moves_off_other_phase && classes[out_g].moves_off_other_phase);
                if (!stall_swap && !better_density && !equal_density_better_ram) continue;
                res_counts[out_g] -= 1;
                res_counts[in_g] += 1;
                EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead,
                                                        stage_ahead, input, pricer);
                if (cand.feasible && (!cur.feasible || better_measure(cand.meas, cur.meas))) {
                  cur = std::move(cand);
                  improved_swap = true;
                  break;
                }
                res_counts[in_g] -= 1;
                res_counts[out_g] += 1;
              }
            }
          }
          if (all_res_seed.feasible && (!cur.feasible || better_measure(all_res_seed.meas, cur.meas))) {
            return all_res_seed;
          }
          return cur;
        };

        std::vector<uint8_t> hold_none(m.objects.size(), 0);
        EvaluatedPlan cur = run_knapsack_seed(hold_none);
        bool skip_seed_b = false;
        // Seed B is skipped only on the one-walk rule: a quote keeps no pass's row_result pinned bytes.
        if (!pricing && !cur.feasible && cur.wr.valid) {
          const uint64_t rr_pin = cur.wr.host_peak_by_kind[size_t(ObjectKind::row_result)];
          if (input.budgets.pinned_bytes > 0 && cur.wr.host_peak_bytes > input.budgets.pinned_bytes + rr_pin) {
            skip_seed_b = true;
          }
          if (input.budgets.ram_bytes > 0 && private_ram_of(cur.wr) > input.budgets.ram_bytes + rr_pin) {
            skip_seed_b = true;
          }
        }
        if (!skip_seed_b && !budget->exhausted && !row_gap_objs.empty() &&
            (!cur.feasible || cur.timing.exposed_transfer_total_ms > kMsEps)) {
          // Seed B: start with all gap row_result objects held in shared stream_arena slots (capturing time-multiplexed
          // lifetime sharing across sequential hidden vectors), then pack remaining VRAM with weights.
          std::vector<uint8_t> hold_all(m.objects.size(), 0);
          for (const auto& rm : row_gap_objs) hold_all[size_t(rm.id)] = 1;
          EvaluatedPlan cur_all = run_knapsack_seed(hold_all);
          if (cur_all.feasible && (!cur.feasible || better_measure(cur_all.meas, cur.meas))) {
            cur = std::move(cur_all);
          }
        }

        if (cur.feasible) {
          depth_best = std::move(cur);
          have_depth_best = true;
        } else {
          last_fail_kind = classify_fail(cur);
          std::ostringstream ss;
          ss << "pull_ahead=" << pull_ahead << " stage_ahead=" << stage_ahead << " infeasible: ";
          if (!pricing) {
            ss << "held_vram=" << held_vram_of(cur.wr) << "/" << input.budgets.device_bytes
               << " pinned=" << cur.wr.host_peak_bytes << "/" << input.budgets.pinned_bytes
               << " ram=" << private_ram_of(cur.wr) << "/" << input.budgets.ram_bytes;
          } else {
            ss << "over " << pricing->passes() << " passes, largest held_vram=" << cur.meas.held_vram_bytes
               << " pinned=" << cur.meas.pinned_peak_bytes << " ram=" << cur.meas.private_ram_bytes << ": "
               << (cur.budget_truncated ? "walk budget exhausted" : cur.quote ? cur.quote->error
                                          : (cur.wr.error ? cur.wr.error : "walk failed"));
          }
          last_infeasible_reason = ss.str();
        }
      }

      if (have_depth_best) {
        if (!have_global_best || better_measure(depth_best.meas, global_best.meas)) {
          global_best = std::move(depth_best);
          have_global_best = true;
        }
      }
      if (budget->exhausted) break;  // depth_best above is complete and kept; no further depth is walked
    }
  }

  out.search_method = member_search          ? "exact_branch_and_bound"
                      : use_branch_and_bound ? "restricted_class_count_branch_and_bound"
                                             : "marginal_gain_knapsack";
  sync_walks();
  out.exact = member_search && !saw_unproven_leaf && !budget->exhausted;
  if (!have_global_best) {
    // Only an exact search proves its domain empty; the others only failed to find a plan.
    const std::string budgets_of = pricing ? "the budgets of every one of the work's " +
                                                 std::to_string(pricing->passes()) + " passes"
                                           : std::string("the budgets");
    const std::string what =
        budget->exhausted
            ? "no feasible plan found before the walk budget was exhausted (max_walks=" +
                  std::to_string(budget->max_walks) + ", walks_evaluated=" + std::to_string(out.walks_evaluated) +
                  "; not a proof that none fits " + budgets_of + ")"
            : out.exact ? "no feasible plan fits " + budgets_of +
                              " in the searched domain (every resident member subset, row_result hold and candidate "
                              "ring depth; host tiers, ownership and KV placement by policy)"
                        : "no feasible plan found by " + out.search_method +
                              " in its restricted domain (not a proof that none fits " + budgets_of + ")";
    ResidencySolverResult failed = fail("solve_prefill_residency: " + what + " (" + last_infeasible_reason + ")");
    failed.fail_kind = last_fail_kind;
    return failed;
  }

  out.ok = true;
  // The winner's own decisions and walk over m (never the first pass's projection: the allocator projects these).
  out.walk_plan = std::move(global_best.wp);
  out.walk_result = std::move(global_best.wr);
  out.timing = std::move(global_best.timing);
  out.held_vram_bytes = held_vram_of(out.walk_result);
  out.pinned_peak_bytes = out.walk_result.host_peak_bytes;
  out.private_host_ram_bytes = private_ram_of(out.walk_result);
  out.row_result_pinned_peak_bytes = out.walk_result.host_peak_by_kind[size_t(ObjectKind::row_result)];
  if (pricing) {
    // What was compared is the quote: timing and the three peaks follow it (ResidencySolverResult::prefill_quote).
    const PrefillQuote& q = *global_best.quote;
    PassTiming t;
    t.valid = true;
    t.pass_ms = q.pass_ms;
    t.compute_total_ms = q.compute_ms;
    t.exposed_transfer_total_ms = q.exposed_transfer_ms;
    t.vmm_pass_total_ms = q.vmm_pass_ms;
    t.decode_copy_back_ms = q.decode_copy_back_ms;
    t.kv_reload_ms = q.kv_reload_ms;
    t.transition_vmm_ms = q.transition_vmm_ms;
    t.ttft_ms = t.pass_ms + t.decode_copy_back_ms + t.kv_reload_ms + t.transition_vmm_ms;  // price_walk_pass's order
    t.total_ms = q.keys.total_ms;
    t.stage_bytes_total = q.stage_bytes;
    t.hosted_read_bytes_total = q.hosted_bytes;
    t.hosted_read_total_ms = q.hosted_kv_ms;  // the quote's: a pass placed serially (no reader step) included
    t.move_in = q.move_in;
    out.timing = std::move(t);
    out.held_vram_bytes = q.held_vram_bytes;
    out.pinned_peak_bytes = q.pinned_peak_bytes;
    out.private_host_ram_bytes = q.private_ram_bytes;
    out.prefill_quote = global_best.quote;
  }

  for (const auto& o : m.objects) {
    if (o.bytes == 0) continue;
    if (o.kind == ObjectKind::row_result) {
      const bool held =
          size_t(o.id) < out.walk_plan.hold_between_uses.size() && out.walk_plan.hold_between_uses[size_t(o.id)] != 0;
      if (held) ++out.held_row_result_objects;
      else ++out.spilled_row_result_objects;
      continue;
    }
    if (!is_weight_object_kind(o.kind)) continue;
    const Keep k = out.walk_plan.keep[size_t(o.id)];
    if (k == Keep::resident) {
      out.resident_weight_bytes += o.bytes;
      ++out.resident_weight_objects;
    } else if (k == Keep::streamed) {
      const bool pg = size_t(o.id) < out.walk_plan.host_pageable.size() && out.walk_plan.host_pageable[size_t(o.id)] != 0;
      if (pg) {
        out.streamed_pageable_weight_bytes += o.bytes;
        ++out.streamed_pageable_weight_objects;
      } else {
        out.streamed_pinned_weight_bytes += o.bytes;
        ++out.streamed_pinned_weight_objects;
      }
    }
  }

  if (input.emit_hand_plan_json) {
    emit_hand_plan(m, input, input.shape, &out);
  } else {
    out.hand_plan.name = input.plan_name;
    out.hand_plan.model = input.model_name;
    out.hand_plan.shape = input.shape;
    out.hand_plan.pull_ahead = out.walk_plan.pull_ahead;
    out.hand_plan.stage_ahead = out.walk_result.pageable_bytes > 0 ? out.walk_plan.stage_ahead : 0;
  }
  return out;
}

}  // namespace

namespace {

// input.build_prefill_pricing for one solved shape: nullptr, a throw or a pricing that is not ok() is a refusal with
// `why` (never a fallback to the one-walk rule).
std::shared_ptr<const PrefillPricing> build_shape_pricing(const ResidencySolverInput& input, const HandPlanShape& shape,
                                                          const ResourceManifest& m, std::string* why) {
  std::shared_ptr<const PrefillPricing> pricing;
  try {
    pricing = input.build_prefill_pricing(shape, m);
  } catch (const std::exception& e) {
    *why = std::string("prefill pricing: the pricing callback threw: ") + e.what();
    return nullptr;
  } catch (...) {
    *why = "prefill pricing: the pricing callback threw";
    return nullptr;
  }
  if (!pricing) {
    *why = "prefill pricing: the pricing callback answered nothing";
    return nullptr;
  }
  if (!pricing->ok()) {
    *why = "prefill pricing: " + pricing->error();
    return nullptr;
  }
  return pricing;
}

// What a solved shape is compared by across shapes: its quote's keys, else its one walk's (the same better_keys).
PrefillQuoteKeys result_keys(const ResidencySolverResult& r) {
  return r.prefill_quote ? r.prefill_quote->keys : keys_of(r.timing, r.walk_result);
}

}  // namespace

ResidencySolverResult solve_prefill_residency(const ResidencySolverInput& input) {
  // One budget for the whole solve: every shape, depth, leaf, seed and repair charges it at its walk call sites.
  PrefillWalkBudget budget;
  budget.max_walks = input.max_walks;
  if (!input.build_manifest || !input.build_speeds) {
    if (!input.build_prefill_pricing) return solve_single_shape(input, nullptr, &budget);
    if (!input.manifest || !input.manifest->refusal.empty())  // refuses the null/refused manifest before any call
      return solve_single_shape(input, nullptr, &budget);
    std::string why;
    const std::shared_ptr<const PrefillPricing> pricing = build_shape_pricing(input, input.shape, *input.manifest, &why);
    if (!pricing) {
      ResidencySolverResult refused;
      refused.fail_kind = ResidencyFailKind::other;
      refused.error = "solve_prefill_residency: " + why;
      return refused;
    }
    return solve_single_shape(input, pricing.get(), &budget);
  }
  ResidencySolverResult best;
  std::vector<ShapeCandidateSummary> summaries;
  size_t total_walks = 0;

  std::vector<HandPlanShape> shapes =
      input.candidate_shapes.empty()
          ? default_candidate_shapes(input.shape.rows, input.min_shape_rows, input.max_shape_rows)
          : input.candidate_shapes;
  if (input.max_shape_rows > 0) {
    shapes.erase(std::remove_if(shapes.begin(), shapes.end(),
                                [&](const HandPlanShape& sh) {
                                  const int pr = (sh.pass_rows > 0 && sh.pass_rows < sh.rows) ? sh.pass_rows : sh.rows;
                                  const int step_r =
                                      (sh.order == ManifestOrder::layer_by_layer && sh.sub_rows > 0 && sh.sub_rows < pr)
                                          ? sh.sub_rows
                                          : pr;
                                  return step_r > input.max_shape_rows;
                                }),
                 shapes.end());
  }
  if (shapes.empty()) {
    best.ok = false;
    best.error = "solve_prefill_residency: no candidate shapes to evaluate";
    return best;
  }

  std::string last_err;
  bool every_shape_exact = true;  // a shape that could not be built or priced leaves its part of the domain unsearched
  for (const HandPlanShape& sh : shapes) {
    ShapeCandidateSummary sum;
    sum.shape = sh;

    if (budget.exhausted) {
      // No walk of this shape will be made: record it unsearched instead of building and pricing it for nothing.
      sum.feasible = false;
      sum.fail_kind = ResidencyFailKind::other;
      sum.budget_exhausted = true;
      sum.error = "walk budget exhausted before this shape was searched (max_walks=" +
                  std::to_string(budget.max_walks) + ")";
      if (last_err.empty()) last_err = sum.error;
      every_shape_exact = false;
      summaries.push_back(std::move(sum));
      continue;
    }

    // The shape's budgets: the callback's answer, whose nullopt makes this shape unavailable (never solved against
    // input.budgets in its place; the other shapes are still searched), or input.budgets without a callback.
    const std::optional<PrefillBudgets> shape_b =
        input.budget_for_shape ? input.budget_for_shape(sh) : std::optional<PrefillBudgets>(input.budgets);
    if (!shape_b) {
      sum.feasible = false;
      sum.fail_kind = ResidencyFailKind::other;
      sum.error = "no budget for this shape";
      if (last_err.empty()) last_err = sum.error;  // a solved shape's refusal says more
      every_shape_exact = false;                   // its part of the domain went unsearched
      summaries.push_back(std::move(sum));
      continue;
    }

    const ResourceManifest m = input.build_manifest(sh);
    // A refused shape (data or none) is refused here, before speeds, masks, pricing or any walk: its summary keeps
    // the shape and the reason, the shape's part of the domain stays unsearched (no proof), and other shapes go on.
    if (!m.refusal.empty()) {
      sum.feasible = false;
      sum.fail_kind = ResidencyFailKind::other;
      sum.error = "manifest refused: " + m.refusal;
      last_err = sum.error;
      every_shape_exact = false;
      summaries.push_back(std::move(sum));
      continue;
    }
    if (m.steps.empty()) {
      sum.feasible = false;
      sum.error = "empty manifest";
      last_err = sum.error;
      every_shape_exact = false;
      summaries.push_back(std::move(sum));
      continue;
    }

    PrefillStepSpeeds sp;
    std::string sp_err;
    if (!input.build_speeds(m, sh, &sp, &sp_err)) {
      sum.feasible = false;
      sum.error = sp_err.empty() ? "speed extraction failed" : sp_err;
      last_err = sum.error;
      every_shape_exact = false;
      summaries.push_back(std::move(sum));
      continue;
    }
    sum.speed_stats = sp.stats;

    ResidencySolverInput sub = input;
    sub.build_manifest = {};
    sub.build_speeds = {};
    sub.build_other_phase_mask = {};
    sub.build_pinned_in_other_phase_mask = {};
    sub.build_decode_resident_mask = {};
    sub.build_fixed_host_pageable_mask = {};
    sub.build_must_be_resident_mask = {};
    sub.build_move_in_source_mask = {};
    sub.build_move_in_outside = {};
    sub.budget_for_shape = {};
    sub.candidate_shapes.clear();
    sub.emit_hand_plan_json = false;  // the winner's plan file is written once, after the search
    sub.manifest = &m;
    sub.shape = sh;
    sub.budgets = *shape_b;
    sub.speeds = std::move(sp);
    if (input.build_other_phase_mask) {
      sub.moves_off_device_in_other_phase = input.build_other_phase_mask(m);
    } else {
      sub.moves_off_device_in_other_phase.clear();
    }
    if (input.build_pinned_in_other_phase_mask) {
      sub.pinned_in_other_phase = input.build_pinned_in_other_phase_mask(m);
    } else {
      sub.pinned_in_other_phase.clear();
    }
    if (input.build_decode_resident_mask) {
      sub.decode_resident_in_other_phase = input.build_decode_resident_mask(m);
    } else {
      sub.decode_resident_in_other_phase.clear();
    }
    if (input.build_fixed_host_pageable_mask) {
      sub.fixed_host_pageable = input.build_fixed_host_pageable_mask(m);
    } else {
      sub.fixed_host_pageable.clear();
    }
    if (input.build_must_be_resident_mask) {
      sub.must_be_resident = input.build_must_be_resident_mask(m);
    } else {
      sub.must_be_resident.clear();
    }
    if (input.build_move_in_source_mask) {
      sub.move_in_source = input.build_move_in_source_mask(m);
    } else {
      sub.move_in_source.clear();
    }
    // Each shape's manifest names its own objects, so what lies outside it (and leaves anyway) is per shape too.
    if (input.build_move_in_outside) sub.move_in_outside = input.build_move_in_outside(m);

    // The shape's pricing, asked once and held only while this shape solves (it may alias m).
    std::shared_ptr<const PrefillPricing> pricing;
    if (input.build_prefill_pricing) {
      std::string why;
      pricing = build_shape_pricing(input, sh, m, &why);
      if (!pricing) {
        sum.feasible = false;
        sum.fail_kind = ResidencyFailKind::other;
        sum.error = why;
        last_err = sum.error;
        every_shape_exact = false;  // not priced: its part of the domain went unsearched
        summaries.push_back(std::move(sum));
        continue;
      }
    }
    sub.build_prefill_pricing = {};

    ResidencySolverResult r = solve_single_shape(sub, pricing.get(), &budget);
    pricing.reset();
    total_walks += r.walks_evaluated;
    sum.walks_evaluated = r.walks_evaluated;
    sum.budget_exhausted = r.budget_exhausted;
    every_shape_exact = every_shape_exact && r.exact;
    if (r.ok) {
      sum.feasible = true;
      sum.total_ms = r.timing.total_ms;
      sum.pass_ms = r.timing.pass_ms;
      sum.decode_copy_back_ms = r.timing.decode_copy_back_ms;
      sum.kv_reload_ms = r.timing.kv_reload_ms;
      sum.transition_vmm_ms = r.timing.transition_vmm_ms;
      sum.move_in_ms = r.timing.move_in.ms;
      sum.compute_ms = r.timing.compute_total_ms;
      sum.exposed_transfer_ms = r.timing.exposed_transfer_total_ms;
      sum.vmm_pass_ms = r.timing.vmm_pass_total_ms;
      sum.held_vram_bytes = r.held_vram_bytes;
      sum.resident_weight_bytes = r.resident_weight_bytes;
      sum.resident_weight_objects = r.resident_weight_objects;
      sum.pinned_peak_bytes = r.pinned_peak_bytes;
      sum.pageable_bytes = r.prefill_quote ? r.prefill_quote->pageable_bytes : r.walk_result.pageable_bytes;
      sum.private_host_ram_bytes = r.private_host_ram_bytes;
      sum.h2d_total_bytes = r.prefill_quote ? r.prefill_quote->h2d_bytes : r.walk_result.h2d_total;
      sum.d2h_total_bytes = r.prefill_quote ? r.prefill_quote->d2h_bytes : r.walk_result.d2h_total;
      sum.stage_bytes_total = r.timing.stage_bytes_total;
      sum.pull_ahead = r.walk_plan.pull_ahead;
      sum.stage_ahead = r.walk_plan.stage_ahead;
      sum.held_row_result_objects = r.held_row_result_objects;
      sum.spilled_row_result_objects = r.spilled_row_result_objects;
      sum.row_result_pinned_peak_bytes = r.row_result_pinned_peak_bytes;
      if (!best.ok || better_keys(result_keys(r), result_keys(best))) best = std::move(r);
    } else {
      sum.feasible = false;
      sum.fail_kind = r.fail_kind;
      sum.error = r.error;
      last_err = r.error;
    }
    summaries.push_back(std::move(sum));
  }

  best.walks_evaluated = total_walks;
  best.budget_exhausted = budget.exhausted;
  best.exact = every_shape_exact && !budget.exhausted;
  if (!best.ok) {
    bool all_pinned = !summaries.empty();
    bool all_ram = !summaries.empty();
    bool all_vram = !summaries.empty();
    for (const auto& s : summaries) {
      if (s.fail_kind != ResidencyFailKind::pinned) all_pinned = false;
      if (s.fail_kind != ResidencyFailKind::ram) all_ram = false;
      if (s.fail_kind != ResidencyFailKind::vram) all_vram = false;
    }
    best.fail_kind = all_pinned ? ResidencyFailKind::pinned
                     : all_ram  ? ResidencyFailKind::ram
                     : all_vram ? ResidencyFailKind::vram
                                : ResidencyFailKind::other;
    // Only every shape searched exactly proves none fits; otherwise the search only found none.
    best.error = every_shape_exact
                     ? "solve_prefill_residency: no candidate shape fits budgets (" + last_err + ")"
                     : "solve_prefill_residency: no feasible plan found for any candidate shape (a shape was not "
                       "budgeted, built or priced, or its search was restricted: not a proof that none fits) (" +
                           last_err + ")";
    if (budget.exhausted) {
      best.error += " walk budget exhausted at " + std::to_string(budget.walks_used) + " walks (max_walks=" +
                    std::to_string(budget.max_walks) + ")";
    }
  }
  if (best.ok && input.emit_hand_plan_json) {
    // The winner's own manifest again (the shape's build is deterministic; the read-back refuses any other).
    const HandPlanShape win = best.hand_plan.shape;
    emit_hand_plan(input.build_manifest(win), input, win, &best);
  }
  best.evaluated_shapes = std::move(summaries);
  return best;
}

std::optional<DeeperDepthProposal> propose_deeper_prefill_depth(const ResourceManifest& manifest,
                                                                 const WalkPlan& plan, const WalkResult& walk,
                                                                const PrefillStepSpeeds& speeds, int pull_limit) {
  const size_t n = walk.steps.size();
  if (n < 2 || !walk.valid || speeds.step_compute_ms.size() != n) return std::nullopt;
  const auto rate_or_zero = [](double r) { return (std::isfinite(r) && r > 0.0) ? r : 0.0; };
  const double h2d_rate = rate_or_zero(speeds.pcie_h2d_bytes_per_ms);
  if (h2d_rate <= 0.0) return std::nullopt;
  // price_walk_pass prices write-backs at the H2D rate when no D2H rate was measured.
  const double d2h_rate = rate_or_zero(speeds.pcie_d2h_bytes_per_ms) > 0.0 ? speeds.pcie_d2h_bytes_per_ms : h2d_rate;
  const double stage_rate = rate_or_zero(speeds.stage_bytes_per_ms);  // 0: stages unpriced here
  const double mapped_rate = rate_or_zero(speeds.pcie_mapped_bytes_per_ms) > 0.0 ? speeds.pcie_mapped_bytes_per_ms
                                                                                  : h2d_rate;
  // The hosted caches' fetch, at price_walk_pass's rate (H2D when unstated); speeds of another length are refused.
  if (!speeds.hosted_read_bytes.empty() && speeds.hosted_read_bytes.size() != n) return std::nullopt;
  const double hosted_rate = rate_or_zero(speeds.hosted_read_bytes_per_ms) > 0.0 ? speeds.hosted_read_bytes_per_ms
                                                                                  : h2d_rate;
  // Depths in int64 throughout: a source depth of INT_MAX plus one never overflows, and every depth at or past the step
  // count replays the same (all pulls, resp. all stages, before the pass), so the replay clamps to n.
  const int64_t n64 = int64_t(std::min<size_t>(n, size_t(std::numeric_limits<int>::max())));
  const int64_t p0 = std::max<int64_t>(1, plan.pull_ahead);
  const int64_t s0 = plan.stage_ahead > 0 ? int64_t(plan.stage_ahead) : p0;
  const int64_t p_limit = std::max<int64_t>(1, std::min<int64_t>(pull_limit, n64));
  const auto pageable = [&](int id) -> bool {
    if (id < 0) return false;
    const size_t i = size_t(id);
    if (i < plan.host_tier.size() && plan.host_tier[i] != int8_t(FLYX_RES_HOST_UNSPECIFIED)) {
      return plan.host_tier[i] == int8_t(FLYX_RES_HOST_PAGEABLE);
    }
    return i < plan.host_pageable.size() && plan.host_pageable[i] != 0;
  };

  // Per step: compute (in-place reads -- Keep::host_read, then the hosted fetch -- added uncontended), VMM, write-back (a copy-FIFO job only when the step writes
  // something back, as end_step issues it). Per use step u >= p0: its pull and stage, and whether a pull exists at all
  // (an empty pull_for_next issues no copy job: it neither waits behind an earlier write-back nor moves the FIFO).
  // pull_before_first serves the uses below p0 and is kept whole: at every replayed depth P >= p0 those uses stay
  // before the pass, in the one merged startup pull, whatever their split.
  std::vector<double> comp(n), vmm(n), wb(n, 0.0), pull(n, 0.0), stage(n, 0.0);
  std::vector<uint8_t> has_pull(n, 0), has_wb(n, 0);
  double first_pull_ms = 0.0;
  double first_stage_ms = 0.0;
  const bool first_has_pull = !walk.pull_before_first.empty();
  bool any_pull = first_has_pull;
  bool any_stage = false;
  const auto add_pieces = [&](const std::vector<Piece>& pieces, double* pull_ms, double* stage_ms) {
    for (const Piece& p : pieces) {
      *pull_ms += double(p.bytes) / h2d_rate;
      if (pageable(p.object)) {
        any_stage = true;
        if (stage_rate > 0.0) *stage_ms += double(p.bytes) / stage_rate;
      }
    }
  };
  add_pieces(walk.pull_before_first, &first_pull_ms, &first_stage_ms);
  for (size_t s = 0; s < n; ++s) {
    const StepWalk& sw = walk.steps[s];
    const double c = speeds.step_compute_ms[s];
    if (!std::isfinite(c) || c < 0.0) return std::nullopt;
    comp[s] = c + (sw.host_read_bytes > 0 ? double(sw.host_read_bytes) / mapped_rate : 0.0);
    if (!speeds.hosted_read_bytes.empty() && speeds.hosted_read_bytes[s] > 0) {
      comp[s] += double(speeds.hosted_read_bytes[s]) / hosted_rate;
    }
    vmm[s] = std::isfinite(sw.vmm_overhead_ms) ? std::max(0.0, sw.vmm_overhead_ms) : 0.0;
    if (!sw.write_back.empty()) {
      has_wb[s] = 1;
      wb[s] = double(sw.d2h_after) / d2h_rate;
    }
    if (sw.pull_for_next.empty()) continue;
    if (p0 >= n64 || s + size_t(p0) >= n) return std::nullopt;  // a pull past the last step
    const size_t use = s + size_t(p0);  // issue step s, use step s + pull_ahead (resource_walk's pull_step)
    has_pull[use] = 1;
    any_pull = true;
    add_pieces(sw.pull_for_next, &pull[use], &stage[use]);
  }
  if (!any_pull) return std::nullopt;  // nothing pulled: nothing a deeper ring could hide
  // price_walk_pass takes the one-time publish map out of step 0's VMM; subtract the same publish_vmm_ms here
  // (each resident object of `manifest` rounded on its own, never the walk's resident total rounded once, which
  // would leave publish time on step 0 to hide a startup pull the pricer exposes).
  vmm[0] = std::max(0.0, vmm[0] - publish_vmm_ms(manifest, plan, walk, speeds));

  // Fewest steps of compute right before `end` covering `need` ms; `end` when even all of them do not (0 at step 0).
  std::vector<double> prefix(n + 1, 0.0);
  for (size_t s = 0; s < n; ++s) prefix[s + 1] = prefix[s] + comp[s];
  const auto cover = [&](size_t end, double need) -> size_t {
    if (end == 0 || need <= 0.0) return 0;
    const double target = prefix[end] - need;
    const auto it = std::upper_bound(prefix.begin(), prefix.begin() + std::ptrdiff_t(end), target);
    if (it == prefix.begin()) return end;
    return end - size_t(it - prefix.begin() - 1);
  };

  // Three lanes at price_walk_pass's nominal issue points. start_pass(): the stages of every use below P + S on the CPU
  // lane at 0 (in use order), then ONE startup pull job holding every use below P (copy FIFO at 0, after all its
  // stages); every step below P waits for that whole job, as the pricer's reads_first_pull does. begin_step(s) at
  // the step's compute start: the stage for use s + P + S, then the pull for use s + P (after its stage; none issued
  // when that use pulls nothing: its step then waits for nothing, like the pricer's empty pull ending at issue).
  // end_step(s): the write-back on the same FIFO. Not modelled: the stage's wait on an earlier write-back of the same
  // object (and resource_walk's prev_wb stage clamp), the host DDR cap, in-place reads sharing the link.
  std::vector<double> pull_end(n, 0.0), stage_end(n, 0.0);
  const auto replay = [&](int64_t pull_ahead, int64_t stage_ahead) -> double {
    const size_t P = size_t(std::min(std::max<int64_t>(pull_ahead, 1), n64));
    const size_t S = size_t(std::min(std::max<int64_t>(stage_ahead, 1), n64));
    const size_t first_uses = std::min(n, P);
    const size_t first_staged = std::min(n, P + S);
    const size_t p0u = size_t(std::min(p0, n64));
    double cpu = 0.0;
    double link = 0.0;
    double first_ready = 0.0;  // the startup pull's stages done
    if (first_stage_ms > 0.0) first_ready = cpu += first_stage_ms;
    for (size_t u = 0; u < n; ++u) stage_end[u] = pull_end[u] = 0.0;
    for (size_t u = p0u; u < first_staged; ++u) {
      if (stage[u] > 0.0) {
        stage_end[u] = cpu += stage[u];
        if (u < first_uses) first_ready = stage_end[u];
      }
    }
    bool first_job = first_has_pull;
    double first_ms = first_pull_ms;
    for (size_t u = p0u; u < first_uses; ++u) {
      if (!has_pull[u]) continue;
      first_job = true;
      first_ms += pull[u];
    }
    const double first_end = first_job ? (link = first_ready + first_ms) : 0.0;
    for (size_t u = 0; u < first_uses; ++u) pull_end[u] = first_end;
    double gpu = 0.0;
    for (size_t s = 0; s < n; ++s) {
      const double start = std::max(gpu + vmm[s], pull_end[s]);
      const size_t su = s + P + S;
      if (su < n && stage[su] > 0.0) stage_end[su] = cpu = std::max(cpu, start) + stage[su];
      const size_t pu = s + P;
      if (pu < n) {
        if (has_pull[pu]) {
          pull_end[pu] = link = std::max({link, start, stage_end[pu]}) + pull[pu];
        } else {
          pull_end[pu] = start;  // no job: ends at issue, the FIFO untouched
        }
      }
      gpu = start + comp[s];
      if (has_wb[s]) link = std::max(link, gpu) + wb[s];
    }
    return std::max({gpu, link, cpu});
  };

  // Candidate depths in (lo, hi]: the neighbour lo + 1, geometric steps lo + 2^k, the bound read off the walk (when
  // inside), and hi itself; ascending, deduplicated. O(log n) replays of O(n) each, whatever the shape of the replay
  // curve over depth (no monotonicity assumed: each candidate is replayed, the strict minimum kept).
  const auto candidates = [](int64_t lo, int64_t hi, int64_t bound) {
    std::vector<int64_t> out;
    if (hi <= lo) return out;
    for (int64_t step = 1; step > 0 && step <= hi - lo; step *= 2) out.push_back(lo + step);
    if (bound > lo && bound <= hi) out.push_back(bound);
    out.push_back(hi);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
  };

  // The pull bound: per use u >= p0, the fewest steps of compute right before u that cover its pull (ignores the
  // write-backs sharing the FIFO, hence one candidate, never the search limit).
  size_t p_need = size_t(std::min(p0, n64));
  for (size_t u = size_t(std::min(p0, n64)); u < n; ++u) {
    if (has_pull[u]) p_need = std::max(p_need, cover(u, pull[u]));
  }

  DeeperDepthProposal best;
  int64_t best_p = p0;
  int64_t best_s = s0;
  best.source_replay_ms = best.replay_ms = replay(p0, s0);
  const double tie = 1e-9 * std::max(1.0, best.source_replay_ms);
  for (const int64_t p : candidates(p0, p_limit, int64_t(p_need))) {
    const double ms = replay(p, s0);
    if (ms < best.replay_ms - tie) {
      best.replay_ms = ms;
      best_p = p;
    }
  }
  if (any_stage && stage_rate > 0.0) {
    // A stage for use u is issued stage_ahead steps before its pull's issue step u - pull_ahead.
    const size_t at = size_t(std::min(best_p, n64));
    size_t s_need = size_t(std::min(s0, n64));
    for (size_t u = at; u < n; ++u) {
      if (stage[u] > 0.0) s_need = std::max(s_need, cover(u - at, stage[u]));
    }
    for (const int64_t st : candidates(s0, n64, int64_t(s_need))) {
      const double ms = replay(best_p, st);
      if (ms < best.replay_ms - tie) {
        best.replay_ms = ms;
        best_s = st;
      }
    }
  }
  if (best_p == p0 && best_s == s0) return std::nullopt;
  // A changed depth is at most p_limit (pull) or the step count (stage), both within int.
  best.pull_ahead = int(best_p);
  best.stage_ahead = int(std::min<int64_t>(best_s, std::numeric_limits<int>::max()));
  if (!any_stage) best.stage_ahead = plan.stage_ahead;  // nothing staged: the source's raw depth (0 = pull_ahead)
  return best;
}

}  // namespace flyx::plan
