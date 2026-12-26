// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency_solver.h"
#include "core/plan/piece_fifo.h"
#include "core/plan/prefill_equations.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "core/plan/hardware_speeds.h"
#include "core/plan/host_tier_allocator.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {
namespace {

using interfaces::ManifestOrder;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::StepUse;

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

bool fits_budgets(const ResourceManifest& m, const WalkResult& wr, const PrefillBudgets& budgets) {
  return check_hand_plan_fit(wr, m, budgets, nullptr);
}

uint64_t private_ram_of(const WalkResult& wr) { return wr.host_peak_bytes + wr.private_pageable_bytes; }

// What a candidate is compared and checked by. Without a prefill pricing: its one walk over the solved manifest
// against input.budgets, field for field the rule the solver always used. With one: its quote over the work's passes,
// each pass against its own shape's budgets: peaks are the largest pass's, shortfalls the worst pass's, device room the
// tightest bounded pass's.
struct CandidateMeasure {
  bool walked = false;  // peaks are whole: the walk is valid (one walk) / every pass walked (quote)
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
  uint64_t device_deficit_bytes = 0;  // need past the device budget (0 when inside or unbounded)
  uint64_t pinned_deficit_bytes = 0;  // need past the pinned budget (0 when inside or unbounded)
  uint64_t ram_deficit_bytes = 0;
};

CandidateMeasure measure_walk(const WalkResult& wr, const PassTiming& t, const PrefillBudgets& b) {
  CandidateMeasure c;
  c.walked = wr.valid;
  c.priced = t.valid;
  c.keys = keys_of(t, wr);
  c.held_vram_bytes = walk_held_vram(wr);
  c.pinned_peak_bytes = wr.host_peak_bytes;
  c.private_ram_bytes = private_ram_of(wr);
  c.stage_ring_bytes = wr.stage_ring_bytes;
  c.pageable_bytes = wr.pageable_bytes;
  c.device_bounded = b.device_bytes > 0;
  c.device_fits = b.device_bytes == 0 || c.held_vram_bytes <= b.device_bytes;
  c.pinned_fits = b.pinned_cap().holds(c.pinned_peak_bytes);
  c.ram_fits = b.ram_bytes == 0 || c.private_ram_bytes <= b.ram_bytes;
  c.device_spare_bytes = b.device_bytes > c.held_vram_bytes ? b.device_bytes - c.held_vram_bytes : 0;
  c.device_deficit_bytes = c.device_fits ? 0 : c.held_vram_bytes - b.device_bytes;
  c.pinned_deficit_bytes = c.pinned_fits ? 0 : c.pinned_peak_bytes - b.pinned_bytes;
  c.ram_deficit_bytes = c.ram_fits ? 0 : c.private_ram_bytes - b.ram_bytes;
  return c;
}

CandidateMeasure measure_quote(const PrefillQuote& q, const PrefillPricing& pricing) {
  CandidateMeasure c;
  c.walked = q.valid;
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
      if (p.held_vram_bytes > b.device_bytes) {
        c.device_deficit_bytes = std::max(c.device_deficit_bytes, p.held_vram_bytes - b.device_bytes);
      }
    }
    if (!b.pinned_cap().holds(p.pinned_peak_bytes)) {
      c.pinned_deficit_bytes = std::max(c.pinned_deficit_bytes, p.pinned_peak_bytes - b.pinned_bytes);
    }
    if (b.ram_bytes > 0 && p.private_ram_bytes > b.ram_bytes) {
      c.ram_deficit_bytes = std::max(c.ram_deficit_bytes, p.private_ram_bytes - b.ram_bytes);
    }
  }
  for (int k = 0; k < pricing.passes(); ++k) c.device_bounded = c.device_bounded || pricing.budgets(k).device_bytes > 0;
  return c;
}

// a before b (better_keys): every comparison of candidates, ring depths and shapes.
bool better_measure(const CandidateMeasure& a, const CandidateMeasure& b) {
  if (!a.priced) return false;
  if (!b.priced) return true;
  return better_keys(a.keys, b.keys);
}

int streamed_peak_step(const WalkResult& walk) {
  const auto& steps = walk.steps;
  const auto peak = std::max_element(steps.begin(), steps.end(), [](const auto& a, const auto& b) {
    return a.streamed_bytes + a.prefetch_bytes + a.workspace_bytes <
           b.streamed_bytes + b.prefetch_bytes + b.workspace_bytes;
  });
  return int(peak - steps.begin());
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
  PassTiming timing;   // wr priced alone: what is compared without a pricing; with one, only the uncovered wait per step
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
  bool source_timing = true;                // price wr alone too (the analytical rule reads its exposed waits)
  bool certify = false;                     // exact small-domain enumeration: keep fixed_host_pageable immutable
  uint64_t resident_limit = UINT64_MAX;     // min over passes of device budget minus peak workspace
  uint64_t kv_limit = UINT64_MAX;           // also reserve the largest weight working set and mandatory residents
};

// Materialize one placement. Host tiers, ownership, KV and every actual pass must still be checked.
EvaluatedPlan evaluate_residency(const WalkIndex& index, const std::vector<int>& weights,
                                 const std::vector<uint8_t>& resident,
                                 const std::vector<uint8_t>& hold_flags, int pull_ahead, int stage_ahead,
                                 const ResidencySolverInput& input, const CandidatePricer& pricer,
                                 bool allow_fixed_demote = false) {
  const ResourceManifest& m = index.manifest();
  const UseTimeline& meta = index.timeline();
  const WalkOptions& base_wopt = pricer.wopt;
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
        kv_res_bytes += index.committed_bytes(size_t(o.id), kv_gran);
      }
    }
    if (kv_res_bytes > 0 && kv_res_bytes <= pricer.kv_limit) {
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
  for (int id : weights) {
    const auto& object = m.objects[size_t(id)];
    if (resident[size_t(id)]) {
      wp.keep[size_t(id)] = Keep::resident;
      // Single-copy when not explicitly pinned to legacy double-copy moves_off_device_in_other_phase. Under the
      // shared phase pool (decode_held_peak_bytes > 0), keep host copies on phase=0 resident weights first so
      // width/phase changes never pay D2H eviction + VMM churn, falling back to single_copy below only if host
      // RAM or pinned budgets actually require freeing their host backing (e.g. 384K-1M contexts).
      if ((input.single_copy_experts && object.kind == ObjectKind::expert_group) ||
          (input.moves_off_device_in_other_phase.empty() && input.decode_held_peak_bytes == 0)) {
        wp.ownership[size_t(id)] = OwnershipPolicy::single_copy;
      }
    } else {
      // Pinned embed_weights reads only the prompt's looked-up rows in-place (read_in_place_bytes << full vocab
      // table), eliminating a ~490 MiB pull_before_first cold-start stall on step 0 without consuming stream_arena.
      bool use_host_read_embed = false;
      if (object.kind == ObjectKind::embed_weights && input.fixed_host_pageable.size() == m.objects.size() &&
          input.fixed_host_pageable[size_t(id)] == 0 && m.objects[size_t(id)].bytes > 0) {
        const uint64_t ip_bytes = index.in_place_bytes(size_t(id));
        const auto& rates = input.speeds;
        const double h2d = rates.pcie_h2d_bytes_per_ms;
        const double mapped = rates.pcie_mapped_bytes_per_ms > 0 ? rates.pcie_mapped_bytes_per_ms : h2d;
        use_host_read_embed = ip_bytes > 0 && mapped > 0 && h2d > 0 &&
                              double(ip_bytes) / mapped < double(object.bytes) / h2d;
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
  // A weight no step of the pass reads (a drafter part a prompt never touches) stays off the device in its host copy:
  // a tier candidate like any streamed weight, with nothing to gain from pinned memory and no ring to stage it, so a
  // tight pinned budget moves it to pageable memory first (live tiers: first of its retier bucket, by fewest pulls).
  for (const auto& o : m.objects) {
    const size_t id = size_t(o.id);
    if (is_weight_object_kind(o.kind) && o.bytes > 0 && meta[id].visits.empty() && wp.keep[id] == Keep::streamed)
      streamed_weights.push_back(o.id);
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
    ev.wr = walk(index, cand_wp, base_wopt);
    if (ev.wr.valid && pricer.source_timing) {
      DecodeTransitionContext trans;
      trans.decode_resident_in_other_phase = input.decode_resident_in_other_phase;
      trans.decode_held_peak_bytes = input.decode_held_peak_bytes;
      trans.held_granule_bytes = base_wopt.held_granule_bytes;
      trans.pack_resident_weights_in_pool = base_wopt.pack_resident_weights_in_pool;
      ev.timing = price_walk_pass(m, cand_wp, ev.wr, input.speeds,
                                  input.decode_resident_in_other_phase.empty() ? nullptr : &trans);
      // Every candidate (each fallback below included) carries its move from the bound layout before anything
      // compares it: one pass over the per-shape code vector, no map. A pricing quotes its own move-in instead.
      if (ev.timing.valid && input.price_move_in && !pricer.pricing) {
        ev.timing.move_in = count_move_in(m, cand_wp, input.move_in_source, input.must_be_resident,
                                          input.move_in_outside, move_in_gran, input.pack_resident_weights_in_pool);
        ev.timing.move_in.stage_ring_alloc_bytes = walk_stage_ring_alloc_bytes(ev.wr);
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
    if (!ev.wr.valid) return ev;  // unmeasured: walked and priced all false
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
      for (int id : weights) {
        if (resident[size_t(id)] && wp_sc.ownership[size_t(id)] != OwnershipPolicy::single_copy) {
          wp_sc.ownership[size_t(id)] = OwnershipPolicy::single_copy;
          any_flipped = true;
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
        if (ev_sa1.meas.walked && (ev_sa1.meas.private_ram_bytes < ev.meas.private_ram_bytes ||
                                   ev_sa1.meas.pinned_peak_bytes < ev.meas.pinned_peak_bytes)) {
          wp = std::move(wp_sa1);
          ev = std::move(ev_sa1);
        }
      }
      uint64_t all_kv_bytes = 0;
      bool any_non_res_kv = false;
      bool all_kv_decode_resident = !input.decode_resident_in_other_phase.empty();
      for (const auto& o : m.objects) {
        if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
          all_kv_bytes += index.committed_bytes(size_t(o.id), kv_gran);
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
          all_kv_bytes <= pricer.kv_limit) {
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
      // If published pinned tiers (or newly evicted single-copy GPU residents that had no host copy yet)
      // still exceed the live pinned budget, demote only the minimum necessary streamed pinned weights to
      // pageable RAM (never promoting already-pageable objects), preferring single-copy GPU-only objects
      // that retire directly to pageable with zero host-to-host retier cost. Within each priority bucket,
      // water-fill demotions across distinct first-use steps (accounting for already-pageable bytes per
      // step) so the staging ring grows minimally and the deficit closes in O(1) walks.
      if (allow_fixed_demote && !ev.feasible && ev.meas.walked && ev.meas.device_fits && !ev.meas.pinned_fits &&
          !ev.budget_truncated && !pricer.certify && !streamed_weights.empty()) {
        const bool has_pin_mask = input.pinned_in_other_phase.size() == m.objects.size();
        const bool has_move_src = input.move_in_source.size() == m.objects.size();
        std::vector<int> raw_cands;
        raw_cands.reserve(streamed_weights.size());
        std::unordered_map<int, uint64_t> step_pg_bytes;
        for (int id : streamed_weights) {
          const int step = meta[size_t(id)].first_use();
          if (wp.host_pageable[size_t(id)] != 0) {
            step_pg_bytes[step] += m.objects[size_t(id)].bytes;
            continue;
          }
          if (has_pin_mask && input.pinned_in_other_phase[size_t(id)] != 0) continue;
          raw_cands.push_back(id);
        }
        if (!raw_cands.empty()) {
          auto bucket_of = [&](int id) {
            const bool dev_only = has_move_src && input.move_in_source[size_t(id)] == kMoveInDeviceOnly;
            return std::pair<int, size_t>{dev_only ? 0 : 1, meta[size_t(id)].pulls.size()};
          };
          std::stable_sort(raw_cands.begin(), raw_cands.end(), [&](int a, int b) {
            const auto ba = bucket_of(a);
            const auto bb = bucket_of(b);
            if (ba != bb) return ba < bb;
            const int fa = meta[size_t(a)].first_use();
            const int fb = meta[size_t(b)].first_use();
            if (fa != fb) return fa > fb;
            return a > b;
          });
          std::vector<int> demote_cands;
          demote_cands.reserve(raw_cands.size());
          for (size_t b_lo = 0; b_lo < raw_cands.size();) {
            const auto bkey = bucket_of(raw_cands[b_lo]);
            size_t b_hi = b_lo + 1;
            while (b_hi < raw_cands.size() && bucket_of(raw_cands[b_hi]) == bkey) ++b_hi;
            // Group [b_lo, b_hi) by first-use step (already contiguous by descending step) and
            // interleave via a min-heap on (step_pg_bytes[step], -step) to minimize peak stage ring.
            struct StepSlice {
              int step = -1;
              size_t cur = 0;
              size_t end = 0;
            };
            std::vector<StepSlice> slices;
            for (size_t i = b_lo; i < b_hi;) {
              const int st = meta[size_t(raw_cands[i])].first_use();
              size_t j = i + 1;
              while (j < b_hi) {
                const int stj =
                    meta[size_t(raw_cands[j])].first_use();
                if (stj != st) break;
                ++j;
              }
              slices.push_back({st, i, j});
              i = j;
            }
            struct HeapItem {
              uint64_t pg_bytes = 0;
              int step = -1;
              size_t slice_idx = 0;
              bool operator>(const HeapItem& o) const {
                if (pg_bytes != o.pg_bytes) return pg_bytes > o.pg_bytes;
                return step < o.step;  // prefer later first-use steps on ties
              }
            };
            std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
            for (size_t si = 0; si < slices.size(); ++si) {
              pq.push({step_pg_bytes[slices[si].step], slices[si].step, si});
            }
            while (!pq.empty()) {
              const HeapItem top = pq.top();
              pq.pop();
              StepSlice& sl = slices[top.slice_idx];
              const int id = raw_cands[sl.cur++];
              demote_cands.push_back(id);
              step_pg_bytes[sl.step] += m.objects[size_t(id)].bytes;
              if (sl.cur < sl.end) {
                pq.push({step_pg_bytes[sl.step], sl.step, top.slice_idx});
              }
            }
            b_lo = b_hi;
          }
          // Copy initial per-step pageable totals before water-filling modified step_pg_bytes.
          std::unordered_map<int, uint64_t> live_step_pg;
          uint64_t init_max_step_pg = 0;
          for (int id : streamed_weights) {
            if (wp.host_pageable[size_t(id)] == 0 || meta[size_t(id)].pulls.empty()) continue;  // unread: no ring
            const int step = meta[size_t(id)].first_use();
            const uint64_t v = (live_step_pg[step] += m.objects[size_t(id)].bytes);
            if (v > init_max_step_pg) init_max_step_pg = v;
          }
          WalkPlan wp_demote = wp;
          wp_demote.stage_ahead = 1;
          // Approximate stage-ring window (pull_ahead + stage_ahead steps) so one walk covers both the
          // current pinned deficit and the incremental stage-ring growth from water-filled demotions.
          const uint64_t est_ring_window = uint64_t(std::max(pull_ahead, 1) + wp_demote.stage_ahead);
          EvaluatedPlan ev_d = ev;
          size_t cursor = 0;
          uint64_t min_step_bytes = 0;
          uint64_t cur_max_step_pg = init_max_step_pg;
          constexpr int kMaxDemoteIters = 10;
          for (int iter = 0; iter < kMaxDemoteIters && ev_d.meas.walked && !ev_d.meas.pinned_fits &&
                             !ev_d.budget_truncated && cursor < demote_cands.size();
               ++iter) {
            const uint64_t deficit = ev_d.meas.pinned_deficit_bytes;
            const uint64_t target = std::max(deficit, min_step_bytes);
            const uint64_t iter_base_max_pg = cur_max_step_pg;
            uint64_t freed = 0;
            uint64_t net_freed = 0;
            while (cursor < demote_cands.size() &&
                   (freed == 0 || (net_freed < target && freed < target * 2))) {
              const int id = demote_cands[cursor++];
              if (wp_demote.host_pageable[size_t(id)] != 0) continue;
              wp_demote.host_pageable[size_t(id)] = 1;
              if (!input.emit_hand_plan_json) {
                if (wp_demote.host_tier.size() != m.objects.size()) {
                  wp_demote.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_UNSPECIFIED));
                }
                wp_demote.host_tier[size_t(id)] = int8_t(FLYX_RES_HOST_PAGEABLE);
              }
              const uint64_t b = m.objects[size_t(id)].bytes;
              freed += b;
              if (!meta[size_t(id)].pulls.empty()) {  // an unread weight's pageable copy is never staged
                const uint64_t sv = (live_step_pg[meta[size_t(id)].first_use()] += b);
                if (sv > cur_max_step_pg) cur_max_step_pg = sv;
              }
              const uint64_t ring_inc =
                  cur_max_step_pg > iter_base_max_pg ? est_ring_window * (cur_max_step_pg - iter_base_max_pg) : 0;
              net_freed = freed > ring_inc ? freed - ring_inc : 0;
            }
            if (freed == 0) break;
            ev_d = eval_wp(wp_demote);
            if (ev_d.feasible) return ev_d;
            if (!ev_d.meas.walked || ev_d.budget_truncated || ev_d.meas.pinned_fits) break;
            const uint64_t new_deficit = ev_d.meas.pinned_deficit_bytes;
            if (new_deficit < deficit && (deficit - new_deficit) * 3 >= freed * 2) {
              min_step_bytes = 0;
            } else {
              min_step_bytes = std::max(freed * 2, new_deficit);
            }
          }
          if (ev_d.meas.walked && ev_d.meas.pinned_peak_bytes < ev.meas.pinned_peak_bytes) {
            ev = std::move(ev_d);
          }
        }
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
  tier_req.pinned_budget = input.budgets.pinned_cap();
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
    c.access_bytes_per_pass = b * uint64_t(om.pulls.size());
    c.pinned_benefit_ms = double(c.access_bytes_per_pass) * per_byte_stage_benefit;
    c.must_be_pinned = must_pin;
    c.startup_critical = !om.pulls.empty() && om.pulls.front() >= 0 && int64_t(om.pulls.front()) < startup_cutoff;
    c.first_use_step = om.pulls.empty() ? UseTimeline::kNever : om.pulls.front();
    c.staged = !om.pulls.empty();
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
      const PinnedCap budget = pricer.pricing->budgets(int(k)).pinned_cap();
      if (!budget.capped()) continue;
      const uint64_t base = base_of(all_pinned.quote->passes[k].pinned_peak_bytes);
      if (!bound || budget.bytes() + tier_req.base_pinned_bytes < tier_req.pinned_budget.bytes() + base) {
        tier_req.pinned_budget = budget;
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
      // Demote the lowest-priority prefix covering the measured deficit. Only a change of
      // ring size can leave a residual after this subtraction; never retry an object.
      auto next = tier_res.priority_order.rbegin();
      while (ev.meas.walked && !ev.meas.pinned_fits) {
        const uint64_t deficit = ev.meas.pinned_deficit_bytes;
        uint64_t freed = 0;
        while (next != tier_res.priority_order.rend() && freed < deficit) {
          const size_t id = size_t(*next++);
          if (cand_wp.host_pageable[id] ||
              (!meta[id].pulls.empty() && m.objects[id].bytes > tier_res.chosen_max_pageable_piece))
            continue;
          cand_wp.host_pageable[id] = 1;
          freed += m.objects[id].bytes;
        }
        if (!freed) break;
        ev = eval_wp(cand_wp);
      }
      if (ev.meas.walked && ev.meas.pinned_fits) {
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
        // paged_runtime saves a single-copy retiree whole to its host tier; it may move less (estimate)
        const bool pageable = (id < wp.host_pageable.size() && wp.host_pageable[id] != 0) ||
                              (id < wp.host_tier.size() && wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE));
        (pageable ? c.d2h_pageable_bytes : c.d2h_bytes) += o.bytes;
        c.estimated = true;
      }
      ++c.left_objects;
    }
  }
  if (packed) {
    // Shared pre-mapped phase pool: entering weights reuse granules already mapped for leaving weights, and
    // leaving weights do not unmap pool granules across phases (plan_translate.cpp keeps the pool mapped at
    // max(cur_mapped_pool, this_phase_need, other_phase_need)). Only net growth maps granules.
    const uint64_t enter_bytes = c.h2d_pinned_bytes + c.h2d_pageable_bytes;
    c.map_granules = enter_bytes > c.leave_bytes ? ceil_granules(enter_bytes - c.leave_bytes, granule_bytes) : 0;
    c.unmap_granules = 0;
  }
  return c;
}

double price_move_in_ms(const MoveInCost& cost, const HardwareSpeeds& speeds) {
  TransitionBytes tr{};
  tr.h2d_pinned_bytes = cost.h2d_pinned_bytes;
  tr.h2d_pageable_bytes = cost.h2d_pageable_bytes;
  tr.d2h_bytes = cost.d2h_bytes;  // vmm_granules stays 0: map and unmap are priced apart below
  tr.d2h_pageable_bytes = cost.d2h_pageable_bytes;
  tr.stage_ring_alloc_bytes = cost.stage_ring_alloc_bytes;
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
  hs.host_pin_alloc_bytes_per_ms = speeds.host_pin_alloc_bytes_per_ms;
  hs.vmm = speeds.vmm;
  return price_move_in_ms(cost, hs);
}

namespace {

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

// The rate step s's in-place reads run at alone: `mapped_rate`, or where the step reads its expert groups at a pass
// rate (PrefillStepSpeeds::pass_expert_read_bytes_per_ms), the one that moves all its bytes in the time they take at
// the two rates.  `speeds` states no rates or one per step.
double in_place_read_rate(const StepWalk& sw, const PrefillStepSpeeds& speeds, size_t s, double mapped_rate) {
  const double pass = speeds.pass_expert_read_bytes_per_ms.empty() ? 0.0 : speeds.pass_expert_read_bytes_per_ms[s];
  if (!(pass > 0.0) || sw.host_read_expert_bytes == 0) return mapped_rate;
  const double ms = double(sw.host_read_bytes - sw.host_read_expert_bytes) / mapped_rate +
                    double(sw.host_read_expert_bytes) / pass;
  return double(sw.host_read_bytes) / ms;
}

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
  // In-place reads run at the mapped single-path rate when one was measured, else at the H2D rate; a step's expert
  // groups at its pass rate where it states one (in_place_read_rate).
  const double r_mapped =
      (speeds.pcie_mapped_bytes_per_ms > 0.0 && std::isfinite(speeds.pcie_mapped_bytes_per_ms))
          ? speeds.pcie_mapped_bytes_per_ms
          : r_h2d;
  // The hosted caches' fetch (one entry a step, or none) at its own single-path rate, else the H2D rate.
  if (!speeds.hosted_read_bytes.empty() && speeds.hosted_read_bytes.size() != n) {
    return fail("hosted_read_bytes does not match manifest.steps");
  }
  if (!speeds.pass_expert_read_bytes_per_ms.empty() && speeds.pass_expert_read_bytes_per_ms.size() != n) {
    return fail("pass_expert_read_bytes_per_ms does not match manifest.steps");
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
  // Indexed by object id (allocated at the first write-back), a map only for ids outside the manifest.
  std::vector<int> last_wb_by_object;
  std::unordered_map<int, int> last_wb_by_other_object;
  auto last_wb_of = [&](int object) -> int {
    if (size_t(object) < last_wb_by_object.size()) return last_wb_by_object[size_t(object)];
    if (last_wb_by_other_object.empty() || (object >= 0 && size_t(object) < manifest.objects.size())) return -1;
    const auto it = last_wb_by_other_object.find(object);
    return it == last_wb_by_other_object.end() ? -1 : it->second;
  };
  PieceFifo staged(manifest);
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
      const int wb_job = last_wb_of(p.object);
      if (wb_job >= 0) lanes.wait_for(id, wb_job);
      out.stage_bytes_total += p.bytes;
      staged.push(p, id);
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
      if (staged.empty()) break;
      if (p.bytes == 0) continue;
      const int stage_id = staged.pop(p);
      if (stage_id >= 0) lanes.wait_for(id, stage_id);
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
      const int read_job = sw.host_read_bytes > 0 ? lanes.add(TransferLanes::kMapped, sw.host_read_bytes,
                                                              in_place_read_rate(sw, speeds, s, mapped_rate),
                                                              st.comp_start_ms, /*on_link=*/true)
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
        if (p.bytes == 0 || p.object < 0) continue;
        if (size_t(p.object) < manifest.objects.size()) {
          if (last_wb_by_object.empty()) last_wb_by_object.assign(manifest.objects.size(), -1);
          last_wb_by_object[size_t(p.object)] = wb_job;
        } else {
          last_wb_by_other_object[p.object] = wb_job;
        }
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
        const bool is_pg =
            (size_t(o.id) < plan.host_pageable.size() && plan.host_pageable[size_t(o.id)] != 0) ||
            (size_t(o.id) < plan.host_tier.size() && plan.host_tier[size_t(o.id)] == int8_t(FLYX_RES_HOST_PAGEABLE));
        const bool non_exp = (o.kind != ObjectKind::expert_group && o.kind != ObjectKind::drafter_weights);
        const uint64_t gbytes = gran > 0 ? (ceil_granules(o.bytes, gran) * gran) : o.bytes;
        decode_cands.push_back({last_use_step[size_t(o.id)], o.id, o.bytes, gbytes, is_pg, non_exp});
      }
    }
    // Match shared-pool layout (zones 5/6/7): pageable decode weights and always-resident dense/head weights get
    // first claim on high_zone headroom so they survive prefill untouched with 0% eviction churn.
    const auto tail_before = [](const TailCand& a, const TailCand& b) {
      if (a.is_pageable != b.is_pageable) return a.is_pageable;
      if (a.is_non_expert != b.is_non_expert) return a.is_non_expert;
      if (a.last_step != b.last_step) return a.last_step < b.last_step;
      return a.id < b.id;
    };
    // The same order as one 64-bit key per candidate (pageable, non-expert, last step + 1, id; every id is >= 0 and
    // every last step >= -1). Distinct keys make the order unique; two equal keys (one id listed twice) leave the tie
    // to std::sort with the comparator itself.
    bool keyed = n < (size_t(1) << 29);
    std::vector<std::pair<uint64_t, uint32_t>> tail_keys(keyed ? decode_cands.size() : 0);
    for (size_t i = 0; keyed && i < decode_cands.size(); ++i) {
      const TailCand& c = decode_cands[i];
      tail_keys[i] = {(uint64_t(c.is_pageable ? 0 : 1) << 63) | (uint64_t(c.is_non_expert ? 0 : 1) << 62) |
                          (uint64_t(int64_t(c.last_step) + 1) << 32) | uint64_t(uint32_t(c.id)),
                      uint32_t(i)};
    }
    if (keyed) {
      std::sort(tail_keys.begin(), tail_keys.end());
      for (size_t i = 1; i < tail_keys.size() && keyed; ++i) keyed = tail_keys[i].first != tail_keys[i - 1].first;
    }
    if (keyed) {
      std::vector<TailCand> sorted;
      sorted.reserve(decode_cands.size());
      for (const auto& k : tail_keys) sorted.push_back(decode_cands[k.second]);
      decode_cands = std::move(sorted);
    } else {
      std::sort(decode_cands.begin(), decode_cands.end(), tail_before);
    }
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
      if (transition->pack_resident_weights_in_pool) {
        // Shared pre-mapped phase pool stays mapped across phase=0 <-> phase=1: returning to decode touches VMM
        // only for fixed-VA persistent KV reloads and any net growth back up to decode_held_peak_bytes.
        const uint64_t pool_grow =
            transition->decode_held_peak_bytes > walk_result.held_peak_bytes
                ? (transition->decode_held_peak_bytes - walk_result.held_peak_bytes)
                : 0;
        tr.vmm_granules = ceil_granules(out.kv_reload_bytes + pool_grow, speeds.vmm->granule_bytes);
      } else {
        const uint64_t non_overlapped = out.non_overlappable_pinned_bytes + out.non_overlappable_pageable_bytes;
        tr.vmm_granules =
            ceil_granules(non_overlapped + out.kv_reload_bytes + walk_result.stream_arena_bytes,
                          speeds.vmm->granule_bytes);
      }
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

std::vector<HandPlanShape> default_candidate_shapes(int request_rows, int min_rows, int max_sub_rows,
                                                    LayerSliceLimits slices) {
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

  const int64_t align = std::max(1, slices.alignment);
  for (int pr : widths) {
    const int pass = pr < request_rows ? pr : 0;
    if (pr <= sub_cap) out.push_back({request_rows, ManifestOrder::pass_by_pass, 0, pass});

    // Keep the narrowest aligned kernel that covers this pass within the slice limit.
    // Rounding it up to the next power of two can force a second pass over all weights.
    // The limit bounds how far a kernel narrows below its pass, never how wide the pass is: where `count` sub-passes
    // would be wider than the kernel cap, the pass is cut at the cap into as many as its rows need.
    if (slices.count == kPassByPass) continue;
    const int64_t cap_width = int64_t(sub_cap) / align * align;
    if (slices.count > 0 && cap_width <= 0) continue;  // no aligned kernel within the cap
    const int64_t min_width =
        slices.count > 0 ? std::min(((pr - 1) / (align * slices.count) + 1) * align, cap_width) : 0;
    if (min_width >= pr) continue;
    for (int width : widths) {
      if (width >= pr || width > sub_cap) continue;
      const int sub = std::max(width, int(min_width));
      out.push_back({request_rows, ManifestOrder::layer_by_layer, sub, pass});
      if (sub == min_width) break;
    }
  }
  return out;
}

namespace {

// The floor streams every optional weight. Its real FIFO schedule gives the uncovered milliseconds at
// each deadline; its tightest pass gives the device bytes left. Produce one mask, never a sequence of swaps.
bool allocate_residency(const ResidencySolverInput& in, const std::vector<int>& weights,
                        const UseTimeline& meta, const std::vector<RowResultMeta>& rows, int passes,
                        uint64_t weight_limit, const EvaluatedPlan& base, std::vector<uint8_t>& resident,
                        std::vector<uint8_t>& hold, bool& relieved_spill,
                        std::vector<int>* promoted_weights = nullptr) {
  const auto& m = *in.manifest;
  const auto& cap = base.meas;
  uint64_t room = cap.device_bounded ? cap.device_spare_bytes : UINT64_MAX;
  uint64_t pin = cap.pinned_deficit_bytes, ram = cap.ram_deficit_bytes;
  const double link = in.speeds.pcie_h2d_bytes_per_ms;
  if (!(link > 0.0)) return false;
  // A promoted weight no longer needs a slot in the stream arena. Even at zero spare bytes the first
  // pull can trade its slot for a resident of the same size. A full walk verifies actual coalescing.
  if (cap.device_bounded && !base.wr.pull_before_first.empty()) {
    uint64_t startup = 0;
    for (const auto& piece : base.wr.pull_before_first) startup += piece.bytes;
    room = std::min(room, weight_limit);
    room += std::min({startup, base.wr.stream_arena_bytes, weight_limit - room});
  }
  if (!room) return false;

  // A held row saves a write and its later reads. Reuse the same bytes for disjoint lifetimes.
  std::vector<uint64_t> live(m.steps.size());
  uint64_t peak = 0;
  bool changed = false;
  for (const auto& row : rows) {
    auto first = live.begin() + row.first_use_step, end = live.begin() + row.last_use_step + 1;
    const uint64_t occupied = *std::max_element(first, end);
    if (row.bytes > room - occupied) continue;
    for (auto it = first; it != end; ++it) *it += row.bytes;
    peak = std::max(peak, occupied + row.bytes);
    hold[size_t(row.id)] = 1;
    changed = true;
  }
  room -= peak;

  // Before host tiers are fixed, a resident that needs no host copy also frees pinned
  // space for a spilled weight. Spend only the unused part of the decode pool on ties.
  uint64_t spill = base.feasible && in.fixed_host_pageable.empty() ? cap.pageable_bytes : 0;
  const uint64_t pool = in.decode_held_peak_bytes ? in.decode_held_peak_bytes : UINT64_MAX;
  uint64_t slack = pool - std::min(pool, cap.held_vram_bytes);
  slack -= std::min(slack, peak);

  // W_i = max(0, ready_i - deadline_i), in ms. Startup is one merged job. Charge its wait only once.
  std::vector<double> wait(m.steps.size());
  const auto deadline = [&](int step) { return prefill::deadline(step, base.wp.pull_ahead); };
  for (const auto& step : base.timing.steps) wait[deadline(step.step_index)] += step.exposed_transfer_ms;
  struct Item {
    size_t id;
    double rate, delta_move_ms, saved_per_byte;
    bool releases_host, pageable, spill_only;
  };
  std::vector<Item> order;
  order.reserve(weights.size());
  auto savings = [&](size_t id, double rate, double delta_move_ms) {
    return prefill::gain_ms(meta[id].pulls, base.wp.pull_ahead, wait, double(m.objects[id].bytes) / rate,
                            passes, delta_move_ms);
  };
  for (int object : weights) {
    const size_t id = size_t(object);
    // An in-place embedding lookup has no pull to remove.
    if (base.wp.keep[id] == Keep::host_read) continue;
    const bool pageable = id < base.wp.host_pageable.size() && base.wp.host_pageable[id];
    const double stage = in.speeds.stage_bytes_per_ms;
    const double rate = pageable && stage > 0 ? std::min(link, stage) : link;
    const auto src = in.move_in_source.empty() ? kMoveInUnknown : in.move_in_source[id];
    const bool load = in.price_move_in && (src == kMoveInNoDeviceCopy || src == kMoveInUnknown);
    const double bytes = double(m.objects[id].bytes);
    // Delta M = new H2D - avoided D2H - uncovered reload. A preload that fits in the idle tail is free.
    const bool home = !in.decode_resident_in_other_phase.empty() && in.decode_resident_in_other_phase[id];
    const double d2h = in.speeds.pcie_d2h_bytes_per_ms;
    const double d2h_base = d2h > 0 ? d2h : link;
    const double d2h_rate = pageable && stage > 0 ? std::min(d2h_base, stage) : d2h_base;
    const double retire = in.price_move_in && src == kMoveInDeviceOnly ? bytes / d2h_rate : 0.0;
    const auto& t = base.timing;
    const double back = home && t.decode_only_weight_bytes > 0
        ? bytes * t.decode_copy_back_ms / double(t.decode_only_weight_bytes) : 0.0;
    const double delta_move = (load ? bytes / rate : 0.0) - retire - back;
    const bool releases = in.moves_off_device_in_other_phase.empty() || !in.moves_off_device_in_other_phase[id];
    const double gain = savings(id, rate, delta_move);
    const bool useful = gain > kMsEps || (gain >= -kMsEps && delta_move > 0) ||
                        (releases && (ram || (pin && !pageable)));
    if (useful || (spill && releases && gain >= -kMsEps && m.objects[id].bytes <= slack))
      order.push_back({id, rate, delta_move, gain / bytes, releases, pageable, !useful});
  }
  // Order candidates by uncovered ms saved per device byte (stable ties keep neighbouring experts together;
  // equal time saving prefers fewer transferred bytes via more pull jobs).
  std::stable_sort(order.begin(), order.end(), [&](const Item& a, const Item& b) {
    if (a.saved_per_byte != b.saved_per_byte) return a.saved_per_byte > b.saved_per_byte;
    // For an equal time saving the quote prefers fewer transferred bytes. One byte of a weight
    // avoids one copy per pull, so the tie-break per byte is just the number of pull jobs.
    return meta[a.id].pulls.size() > meta[b.id].pulls.size();
  });
  // Track each step's transient stream-arena demand (streamed + prefetch + workspace) dynamically as weights leave
  // the stream ring. Promoting a weight reduces the global arena peak only by the drop in max_s(step_live[s]), never
  // by phantom credit from a single frozen peak step when other steps still hold the peak. When a narrower multi-pass
  // tail pass is tighter than the base pass (higher held_vram_bytes from merged startup pulls), weights in step 0's
  // startup pull can also displace up to that extra tail arena.
  const size_t n_steps = base.wr.steps.size();
  std::vector<uint64_t> step_live(n_steps, 0);
  uint64_t cur_peak = 0;
  size_t peak_count = 0;
  for (size_t s = 0; s < n_steps; ++s) {
    step_live[s] = base.wr.steps[s].streamed_bytes + base.wr.steps[s].prefetch_bytes +
                   base.wr.steps[s].workspace_bytes;
    if (step_live[s] > cur_peak) {
      cur_peak = step_live[s];
      peak_count = 1;
    } else if (step_live[s] == cur_peak) {
      ++peak_count;
    }
  }
  const uint64_t max_arena_credit = cap.device_bounded ? std::min(base.wr.stream_arena_bytes, cur_peak) : 0;
  uint64_t arena_credit_used = 0;
  uint64_t tail_startup_credit =
      (cap.device_bounded && cap.held_vram_bytes > base.wr.held_peak_bytes)
          ? (cap.held_vram_bytes - base.wr.held_peak_bytes)
          : 0;
  uint64_t spare = cap.device_bounded ? cap.device_spare_bytes - std::min(peak, cap.device_spare_bytes) : room;
  uint64_t weight_room = cap.device_bounded ? (weight_limit - std::min(peak, weight_limit)) : room;
  auto for_each_live_step = [&](int id, bool held, auto&& fn) {
    const auto visits = meta.uses(id);
    if (visits.empty()) return;
    const int ahead = base.wp.pull_ahead;
    const int n = int(n_steps);
    if (held) {
      const int lo = std::max(0, visits.front() - ahead);
      const int hi = std::min(n - 1, visits.back());
      for (int s = lo; s <= hi; ++s) fn(s);
    } else {
      int last = -1;
      for (int v : visits) {
        const int lo = std::max(last + 1, std::max(0, v - ahead));
        const int hi = std::min(n - 1, v);
        for (int s = lo; s <= hi; ++s) fn(s);
        last = std::max(last, hi);
      }
    }
  };
  auto try_promote = [&](const Item& w, bool required) {
    if (resident[w.id]) return;
    const uint64_t bytes = m.objects[w.id].bytes;
    if (w.spill_only && (!spill || bytes > slack)) return;
    if (bytes > weight_room) return;
    const bool held = w.id < base.wp.hold_between_uses.size() && base.wp.hold_between_uses[w.id];
    uint64_t peak_drop = 0;
    uint64_t tail_drop = 0;
    if (cap.device_bounded && n_steps > 0) {
      if (cur_peak > 0 && bytes > 0) {
        size_t hits_peak = 0;
        for_each_live_step(int(w.id), held, [&](int s) {
          if (step_live[size_t(s)] == cur_peak) ++hits_peak;
        });
        if (hits_peak == peak_count) {
          uint64_t next_peak = 0;
          for (size_t s = 0; s < n_steps; ++s) {
            uint64_t v = step_live[s];
            if (meta.live(int(w.id), int(s), base.wp.pull_ahead, held)) v -= std::min(v, bytes);
            if (v > next_peak) next_peak = v;
          }
          if (next_peak < cur_peak) {
            const uint64_t credit_left =
                arena_credit_used < max_arena_credit ? (max_arena_credit - arena_credit_used) : 0;
            peak_drop = std::min(cur_peak - next_peak, credit_left);
          }
        }
      }
      if (tail_startup_credit > 0 && peak_drop < bytes && meta.live(int(w.id), 0, base.wp.pull_ahead, held)) {
        tail_drop = std::min(bytes - peak_drop, tail_startup_credit);
      }
      const uint64_t total_drop = peak_drop + tail_drop;
      const uint64_t net_vram = bytes > total_drop ? (bytes - total_drop) : 0;
      if (net_vram > spare) return;
    }
    if (!required) {
      const double gain = savings(w.id, w.rate, w.delta_move_ms);
      if (gain < -kMsEps) return;
      if (gain <= kMsEps && w.delta_move_ms <= 0 && bytes > spare) return;
    }
    resident[w.id] = 1;
    if (promoted_weights) promoted_weights->push_back(int(w.id));
    relieved_spill |= w.spill_only;
    changed = true;
    weight_room -= bytes;
    slack -= std::min(slack, bytes);
    if (cap.device_bounded) {
      if (n_steps > 0 && bytes > 0) {
        bool touched_peak = false;
        for_each_live_step(int(w.id), held, [&](int s) {
          if (step_live[size_t(s)] == cur_peak) touched_peak = true;
          step_live[size_t(s)] -= std::min(step_live[size_t(s)], bytes);
        });
        if (touched_peak) {
          cur_peak = 0;
          peak_count = 0;
          for (size_t s = 0; s < n_steps; ++s) {
            if (step_live[s] > cur_peak) {
              cur_peak = step_live[s];
              peak_count = 1;
            } else if (step_live[s] == cur_peak) {
              ++peak_count;
            }
          }
        }
        arena_credit_used += peak_drop;
        tail_startup_credit -= tail_drop;
      }
      const uint64_t total_drop = peak_drop + tail_drop;
      spare = spare + total_drop - std::min(spare + total_drop, bytes);
    } else {
      spare -= std::min(spare, bytes);
    }
    if (w.releases_host) {
      spill -= std::min(spill, bytes);
      ram -= std::min(ram, bytes);
      if (!w.pageable) pin -= std::min(pin, bytes);
    }
    for (int use : meta[w.id].pulls) {
      double& ms = wait[deadline(use)];
      ms = std::max(0.0, ms - double(bytes) / w.rate);
    }
  };
  // Pass 1: satisfy hard pinned deficit using only the minimum bytes required so a small pinned shortfall
  // never crowds higher-value GPU-resident objects out of remaining VRAM once pin reaches zero.
  if (pin > 0) {
    for (const auto& w : order) {
      if (pin == 0) break;
      if (w.releases_host && !w.pageable) try_promote(w, /*required=*/true);
    }
  }
  // Pass 2: satisfy any remaining hard private-RAM deficit, likewise stopping once ram reaches zero.
  if (ram > 0) {
    for (const auto& w : order) {
      if (ram == 0) break;
      if (w.releases_host) try_promote(w, /*required=*/true);
    }
  }
  // Pass 3: spend remaining VRAM strictly in value order (highest saved_per_byte first).
  for (const auto& w : order) {
    try_promote(w, /*required=*/false);
  }
  return changed;
}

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

  const WalkIndex index(m);
  const UseTimeline& meta = index.timeline();
  std::vector<int> weights;
  for (const auto& o : m.objects) {
    if (!is_weight_object_kind(o.kind) || o.bytes == 0 || meta[size_t(o.id)].pulls.empty()) continue;
    if (input.must_be_resident.empty() || !input.must_be_resident[size_t(o.id)]) weights.push_back(o.id);
  }
  const auto rows = input.optimize_row_result_hold ? analyze_row_result_objects(m) : std::vector<RowResultMeta>{};
  // A caller requesting an exact certificate for a small discrete problem must also cover non-contiguous
  // subsets: adjacent experts coalesce, and arena packing and FIFO stalls are not additive. Never automatic.
  const size_t bits = weights.size() + rows.size();
  const size_t walks = pricing && pricing->passes() > 1 ? size_t(pricing->passes()) + 1 : 1;
  const bool certify = input.certify_small_domain && bits <= 12 && (size_t(1) << bits) <= 4096 / walks;

  // Resident bytes plus the largest step workspace must fit together. A pass missing a source
  // weight cannot exclude that subset, so only use this hard bound for the source's own budget.
  if (certify) std::stable_sort(weights.begin(), weights.end(), [&](int a, int b) {
    return meta[size_t(a)].pulls.front() < meta[size_t(b)].pulls.front();
  });
  uint64_t weight_limit = UINT64_MAX;
  if (!pricing && input.budgets.device_bytes) {
    uint64_t ws = 0;
    for (const auto& st : m.steps) ws = std::max(ws, st.workspace_bytes());
    weight_limit = input.budgets.device_bytes - std::min(input.budgets.device_bytes, ws);
  }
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
  wopt.carried_prefill_bytes = input.budgets.carried_prefill_bytes;
  wopt.stage_ring_floor_bytes = input.stage_ring_floor_bytes;

  // Apply the same memory contract to every pass, including a narrower tail.
  CandidatePricer pricer;
  pricer.wopt = pricing ? pricing->walk_options() : wopt;
  pricer.budget = budget;
  pricer.pricing = pricing;
  pricer.source_timing = !pricing || !certify;
  pricer.certify = certify;
  // KV room is V - workspace - max(permanent weights, weights in use). Both sets can overlap.
  // The actual walk charges their union, the prefetch buffers and their packing.
  uint64_t permanent = 0;
  for (const auto& o : m.objects)
    if (!input.must_be_resident.empty() && input.must_be_resident[size_t(o.id)] && is_weight_object_kind(o.kind))
      permanent += o.bytes;
  for (int k = 0; k < (pricing ? pricing->passes() : 1); ++k) {
    const auto pass_b = pricing ? pricing->budgets(k) : input.budgets;
    const auto budget = pass_b.device_bytes;
    if (!budget) continue;
    const auto& pass = pricing ? *pricing->manifest(k) : m;
    for (const auto& step : pass.steps) {
      const uint64_t step_ws = step.workspace_bytes() + pass_b.carried_prefill_bytes;
      const uint64_t room = budget - std::min(budget, step_ws);
      pricer.resident_limit = std::min(pricer.resident_limit, room);
      uint64_t active = 0;
      for (const auto& u : step.uses) {
        if (u.object < 0 || size_t(u.object) >= pass.objects.size()) continue;
        if (is_weight_object_kind(pass.objects[size_t(u.object)].kind)) active += u.bytes;
      }
      pricer.kv_limit = std::min(pricer.kv_limit, room - std::min(room, std::max(permanent, active)));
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
    if (input.budgets.device_bytes > 0 && walk_held_vram(wr) > input.budgets.device_bytes)
      return ResidencyFailKind::vram;
    if (!input.budgets.pinned_cap().holds(wr.host_peak_bytes))
      return ResidencyFailKind::pinned;
    if (input.budgets.ram_bytes > 0 && private_ram_of(wr) > input.budgets.ram_bytes) return ResidencyFailKind::ram;
    return ResidencyFailKind::other;
  };

  // Only an explicit policy can request multiple depths. Stage zero means the pull depth.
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
      std::vector<uint8_t> resident(m.objects.size()), hold(m.objects.size());
      auto evaluate = [&](bool allow_fixed_demote = false) {
        return evaluate_residency(index, weights, resident, hold, pull_ahead, stage_ahead, input, pricer,
                                  allow_fixed_demote);
      };
      auto accept = [&](EvaluatedPlan&& ev) {
        if (!ev.feasible) {
          last_fail_kind = classify_fail(ev);
          last_infeasible_reason = ev.quote ? ev.quote->error : ev.wr.error ? ev.wr.error : "outside budgets";
        } else if (!have_global_best || better_measure(ev.meas, global_best.meas)) {
          global_best = std::move(ev);
          have_global_best = true;
        }
      };
      if (certify) {
        for (size_t mask = 0; mask < (size_t(1) << bits) && !budget->exhausted; ++mask) {
          size_t bit = bits;
          uint64_t left = weight_limit;
          bool fits = true;
          for (int id : weights) {
            resident[size_t(id)] = uint8_t((mask >> --bit) & 1);
            if (!resident[size_t(id)]) continue;
            const auto bytes = m.objects[size_t(id)].bytes;
            if (bytes > left) { fits = false; break; }
            left -= bytes;
          }
          if (!fits) continue;
          for (const auto& row : rows) hold[size_t(row.id)] = uint8_t((mask >> --bit) & 1);
          auto ev = evaluate();
          const bool proven = pricing ? ev.quote && ev.quote->valid &&
              (ev.feasible || std::any_of(ev.quote->passes.begin(), ev.quote->passes.end(),
                                         [](const auto& pass) { return !pass.fits; }))
                                      : ev.meas.walked && ev.meas.priced;
          saw_unproven_leaf |= !proven || ev.budget_truncated;
          accept(std::move(ev));
        }
      } else {
        // Never demote fixed-pinned weights on the 0-resident seed: let allocate_residency see the real
        // pinned deficit and promote single-copy GPU residents first. Only demote residual pinned overflow
        // after GPU residency has been allocated (or on the seed if nothing could be promoted).
        auto base = evaluate(/*allow_fixed_demote=*/false);
        bool relieved_spill = false;
        std::vector<int> promoted_weights;
        const bool allocated =
            !base.budget_truncated && base.meas.walked &&
            allocate_residency(input, weights, meta, rows, pricing ? pricing->passes() : 1,
                               pricer.resident_limit, base, resident, hold, relieved_spill, &promoted_weights);
        if (allocated) {
          auto placed = evaluate(/*allow_fixed_demote=*/true);
          // allocate_residency budgets from the 0-resident walk's spare VRAM plus startup arena credit, which
          // can overshoot device_bytes once promoted residents pack alongside the remaining streaming ring
          // (or when peak_step shifts to a later streamed layer). Trim only the lowest-priority tail of
          // promoted_weights to cover the measured VRAM deficit instead of discarding the entire GPU resident
          // set and falling back to the 0-resident seed.
          constexpr int kMaxVramTrimIters = 6;
          uint64_t min_trim_bytes = 0;
          for (int iter = 0; iter < kMaxVramTrimIters && !placed.feasible && !placed.budget_truncated &&
                             placed.meas.walked && !placed.meas.device_fits &&
                             placed.meas.device_deficit_bytes > 0 && !promoted_weights.empty();
               ++iter) {
            // Re-evaluate at the new peak after every trim. Keep imminent and repeated uses;
            // for equally far visits retain the original gain order. Only tentative promotions
            // participate; permanent weights, live sessions and mutable state are outside this set.
            if (!placed.wr.steps.empty()) {
              const int peak = streamed_peak_step(placed.wr);
              auto distance = [&](int id) {
                const int d = meta.cyclic_distance(id, peak);
                return d <= placed.wp.pull_ahead ? 0 : d;
              };
              std::stable_sort(promoted_weights.begin(), promoted_weights.end(),
                               [&](int a, int b) { return distance(a) < distance(b); });
            }
            const uint64_t deficit = placed.meas.device_deficit_bytes;
            const uint64_t target = std::max(deficit, min_trim_bytes);
            uint64_t freed = 0;
            while (!promoted_weights.empty() && freed < target) {
              const int id = promoted_weights.back();
              promoted_weights.pop_back();
              if (!resident[size_t(id)]) continue;
              resident[size_t(id)] = 0;
              freed += m.objects[size_t(id)].bytes;
            }
            if (freed == 0) break;
            placed = evaluate(/*allow_fixed_demote=*/true);
            if (!placed.meas.walked || placed.budget_truncated || placed.meas.device_fits) break;
            const uint64_t new_deficit = placed.meas.device_deficit_bytes;
            if (new_deficit < deficit && (deficit - new_deficit) * 2 >= freed) {
              min_trim_bytes = 0;
            } else {
              min_trim_bytes = std::max(freed * 2, new_deficit);
            }
          }
          // The equations estimate overlap. Only the full schedule knows the actual arena, FIFO and return cost.
          const auto execution_ms = [](const EvaluatedPlan& v) {
            return v.quote ? v.quote->pass_ms : v.timing.pass_ms;
          };
          const bool spill_ok = !relieved_spill ||
              (placed.meas.pageable_bytes < base.meas.pageable_bytes &&
               (!input.decode_held_peak_bytes || placed.meas.held_vram_bytes <= input.decode_held_peak_bytes));
          const bool improves = !base.feasible || (execution_ms(placed) <= execution_ms(base) + kMsEps &&
                                                    better_measure(placed.meas, base.meas));
          if (placed.feasible && spill_ok && improves) {
            base = std::move(placed);
          }
        }
        if (!base.feasible && !base.budget_truncated && base.meas.walked && base.meas.device_fits &&
            !base.meas.pinned_fits && !input.fixed_host_pageable.empty()) {
          // Only if GPU promotion could not produce a feasible plan (e.g., device_bytes only fits workspace +
          // streaming ring), retry fixed-tier demotion on the clean 0-resident seed.
          resident.assign(m.objects.size(), 0);
          hold.assign(m.objects.size(), 0);
          auto demoted_base = evaluate(/*allow_fixed_demote=*/true);
          if (demoted_base.feasible) base = std::move(demoted_base);
        }
        accept(std::move(base));
      }
      if (budget->exhausted) break;
    }
  }

  out.search_method = certify ? "exact_subsets" : "analytical";
  sync_walks();
  out.exact = certify && !saw_unproven_leaf && !budget->exhausted;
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
  out.held_vram_bytes = walk_held_vram(out.walk_result);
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
  auto manifest_for = [&](const HandPlanShape& sh) {
    auto manifest = input.shared_manifest ? input.shared_manifest(sh) : nullptr;
    if (manifest) return manifest;
    return std::make_shared<const ResourceManifest>(input.build_manifest ? input.build_manifest(sh) : ResourceManifest{});
  };
  if ((!input.shared_manifest && !input.build_manifest) || !input.build_speeds) {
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
  const size_t offered = shapes.size();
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
    best.error = offered > 0 ? "solve_prefill_residency: every candidate shape steps more than " +
                                   std::to_string(input.max_shape_rows) + " rows at once, the most a step may take"
                             : "solve_prefill_residency: no candidate shapes to evaluate";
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

    const auto manifest = manifest_for(sh);
    const ResourceManifest& m = *manifest;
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

    ResidencySolverInput sub = input;
    sub.build_manifest = {};
    sub.shared_manifest = {};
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
    const auto mask = [&](const OtherPhaseMaskFn& get) { return get ? get(m) : std::vector<uint8_t>{}; };
    sub.moves_off_device_in_other_phase = mask(input.build_other_phase_mask);
    sub.pinned_in_other_phase = mask(input.build_pinned_in_other_phase_mask);
    sub.decode_resident_in_other_phase = mask(input.build_decode_resident_mask);
    sub.fixed_host_pageable = mask(input.build_fixed_host_pageable_mask);
    sub.must_be_resident = mask(input.build_must_be_resident_mask);
    sub.move_in_source = mask(input.build_move_in_source_mask);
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
      sum.publish_ms = r.prefill_quote ? r.prefill_quote->publish_ms : 0.0;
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
    emit_hand_plan(*manifest_for(win), input, win, &best);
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
  if (!speeds.pass_expert_read_bytes_per_ms.empty() && speeds.pass_expert_read_bytes_per_ms.size() != n) {
    return std::nullopt;
  }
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
    comp[s] = c + (sw.host_read_bytes > 0 ? double(sw.host_read_bytes) / in_place_read_rate(sw, speeds, s, mapped_rate)
                                          : 0.0);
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

  // D(u,t) = u - max{j <= u : C[u] - C[j] >= t}. A transfer of t ms due at u
  // needs D preceding steps. If a write-back overlaps that latest start, issue before it enters the FIFO.
  int64_t p_need = p0;
  int64_t write = -1;
  double write_end = 0;
  for (size_t u = 0; u < n; ++u) {
    if (has_pull[u]) {
      p_need = std::max(p_need, int64_t(prefill::cover(prefix, u, pull[u])));
      // Only a startup pull (P > u) can overlap the mapping before step zero.
      if (vmm[0] > 0.0 && pull[u] > prefix[u]) p_need = std::max(p_need, int64_t(u + 1));
      if (write >= 0 && write_end > prefix[u] - pull[u]) p_need = std::max(p_need, int64_t(u) - write);
    }
    if (has_wb[u]) {
      write = int64_t(u);
      write_end = std::max(write_end, prefix[u + 1]) + wb[u];
    }
  }

  // Check each derived depth once against the actual startup merge and lane ordering. A deeper
  // depth can make the first pull larger, so coverage alone does not imply a shorter pass.
  DeeperDepthProposal best;
  int64_t best_p = p0, best_s = s0;
  best.source_replay_ms = best.replay_ms = replay(p0, s0);
  const double tie = 1e-9 * std::max(1.0, best.source_replay_ms);
  auto verify = [&](int64_t p, int64_t st) {
    const double ms = replay(p, st);
    if (ms < best.replay_ms - tie) {
      best.replay_ms = ms;
      best_p = p;
      best_s = st;
    }
  };
  if (p_need > p0 && p_limit > p0) verify(std::min(p_need, p_limit), s0);
  if (any_stage && stage_rate > 0.0) {
    // A pageable stage must finish at the pull issue step u - P.
    const size_t at = size_t(std::min(best_p, n64));
    int64_t s_need = s0;
    for (size_t u = at; u < n; ++u) {
      if (stage[u] > 0.0) s_need = std::max(s_need, int64_t(prefill::cover(prefix, u - at, stage[u])));
    }
    if (s_need > s0) verify(best_p, s_need);
  }
  if (best_p == p0 && best_s == s0) return std::nullopt;
  // A changed depth is at most p_limit (pull) or the step count (stage), both within int.
  best.pull_ahead = int(best_p);
  best.stage_ahead = int(std::min<int64_t>(best_s, std::numeric_limits<int>::max()));
  if (!any_stage) best.stage_ahead = plan.stage_ahead;  // nothing staged: the source's raw depth (0 = pull_ahead)
  return best;
}

}  // namespace flyx::plan
