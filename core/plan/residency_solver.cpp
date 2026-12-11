// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency_solver.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <tuple>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "core/plan/hardware_speeds.h"
#include "core/plan/host_tier_allocator.h"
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

uint64_t ceil_granules(uint64_t bytes, uint64_t gran) {
  if (bytes == 0 || gran == 0) return 0;
  return (bytes + gran - 1) / gran;
}

uint64_t held_vram_of(const WalkResult& wr) {
  return wr.held_peak_bytes > 0 ? wr.held_peak_bytes : wr.arena_peak_bytes;
}

bool fits_budgets(const ResourceManifest& m, const WalkResult& wr, const PrefillBudgets& budgets) {
  return check_hand_plan_fit(wr, m, budgets, nullptr);
}

uint64_t private_ram_of(const WalkResult& wr) { return wr.host_peak_bytes + wr.private_pageable_bytes; }

// Lexicographic comparison for feasible plans:
//   1. minimum pass makespan total_ms (primary objective);
//   2. minimum total H2D + pageable staging bytes (physical bus/DRAM traffic tie-breaker);
//   3. minimum private host RAM (frees host memory when latency and traffic tie).
bool better_plan(const PassTiming& a_t, const WalkResult& a_w, const PassTiming& b_t, const WalkResult& b_w) {
  if (!a_t.valid) return false;
  if (!b_t.valid) return true;
  if (a_t.total_ms + kMsEps < b_t.total_ms) return true;
  if (b_t.total_ms + kMsEps < a_t.total_ms) return false;
  const uint64_t a_traffic = a_w.h2d_total + a_w.d2h_total + a_t.stage_bytes_total;
  const uint64_t b_traffic = b_w.h2d_total + b_w.d2h_total + b_t.stage_bytes_total;
  if (a_traffic != b_traffic) return a_traffic < b_traffic;
  const uint64_t a_ram = private_ram_of(a_w);
  const uint64_t b_ram = private_ram_of(b_w);
  if (a_ram != b_ram) return a_ram < b_ram;
  if (held_vram_of(a_w) != held_vram_of(b_w)) return held_vram_of(a_w) < held_vram_of(b_w);
  return a_w.host_peak_bytes < b_w.host_peak_bytes;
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

using UseSignature = std::vector<std::tuple<int, int, uint64_t, uint64_t, uint8_t>>;

std::vector<EquivalenceClass> build_weight_classes(const ResourceManifest& m, const std::vector<ObjectMeta>& meta,
                                                   const std::vector<uint8_t>& must_be_resident) {
  std::vector<UseSignature> sigs(m.objects.size());
  for (size_t s = 0; s < m.steps.size(); ++s) {
    for (const StepUse& u : m.steps[s].uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      sigs[size_t(u.object)].push_back({int(s), u.slice, u.offset, u.bytes, uint8_t(u.access)});
    }
  }
  using ClassKey = std::tuple<int, int, uint64_t, uint8_t, UseSignature>;
  std::map<ClassKey, size_t> class_map;
  std::vector<EquivalenceClass> classes;
  for (const ResourceObject& o : m.objects) {
    if (!is_weight_object_kind(o.kind) || o.bytes == 0) continue;
    if (size_t(o.id) < must_be_resident.size() && must_be_resident[size_t(o.id)] != 0) continue;
    const ObjectMeta& om = meta[size_t(o.id)];
    if (om.pull_count == 0) continue;  // unused weight object in this pass
    const int owner_idx = (o.owner.kind == OwnerKind::layer) ? o.owner.index : -1;
    ClassKey key{int(o.kind), owner_idx, o.bytes, uint8_t(om.moves_off_other_phase ? 1 : 0), sigs[size_t(o.id)]};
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
  WalkResult wr;
  PassTiming timing;
  bool feasible = false;
};

// Given resident counts `res_counts` per equivalence class, per-object `hold_flags` (hold_between_uses for
// row_result), and a fixed (pull_ahead, stage_ahead), picks the optimal pinned vs pageable assignment for the
// remaining streamed weight objects under budgets.pinned_bytes.
EvaluatedPlan evaluate_residency(const ResourceManifest& m, const std::vector<EquivalenceClass>& classes,
                                 const std::vector<ObjectMeta>& meta, const std::vector<int>& res_counts,
                                 const std::vector<uint8_t>& hold_flags, int pull_ahead, int stage_ahead,
                                 const ResidencySolverInput& input, const WalkOptions& base_wopt,
                                 size_t* walk_counter) {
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
  // and VRAM comfortably fits them (eliminates phantom 4-8 GiB host pinned/RAM charges at 256K-512K contexts
  // and avoids redundant KV D2H/H2D round-trips).
  if (input.decode_resident_in_other_phase.size() == m.objects.size()) {
    uint64_t kv_res_bytes = 0;
    for (const auto& o : m.objects) {
      if ((o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) &&
          input.decode_resident_in_other_phase[size_t(o.id)] != 0) {
        kv_res_bytes += o.bytes;
      }
    }
    if (kv_res_bytes > 0 &&
        (input.budgets.device_bytes == 0 || kv_res_bytes <= (input.budgets.device_bytes * 2u) / 3u)) {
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
      if (k < r) {
        wp.keep[size_t(id)] = Keep::resident;
        // Single-copy when not explicitly pinned to legacy double-copy moves_off_device_in_other_phase. Under the
        // shared phase pool (decode_held_peak_bytes > 0), keep host copies on phase=0 resident weights first so
        // width/phase changes never pay D2H eviction + VMM churn, falling back to single_copy below only if host
        // RAM or pinned budgets actually require freeing their host backing (e.g. 384K-1M contexts).
        if (input.moves_off_device_in_other_phase.empty() && input.decode_held_peak_bytes == 0) {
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

  auto eval_wp = [&](const WalkPlan& cand_wp) -> EvaluatedPlan {
    EvaluatedPlan ev;
    ev.wp = cand_wp;
    ev.wr = walk(m, cand_wp, base_wopt);
    if (walk_counter) ++(*walk_counter);
    if (ev.wr.valid) {
      DecodeTransitionContext trans;
      trans.decode_resident_in_other_phase = input.decode_resident_in_other_phase;
      trans.decode_held_peak_bytes = input.decode_held_peak_bytes;
      trans.held_granule_bytes = base_wopt.held_granule_bytes;
      ev.timing = price_walk_pass(m, cand_wp, ev.wr, input.speeds,
                                  input.decode_resident_in_other_phase.empty() ? nullptr : &trans);
      ev.feasible = ev.timing.valid && fits_budgets(m, ev.wr, input.budgets);
    }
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
    if (!ev.feasible && ev.wr.valid && input.moves_off_device_in_other_phase.empty() &&
        input.decode_held_peak_bytes > 0 &&
        (input.budgets.device_bytes == 0 || held_vram_of(ev.wr) <= input.budgets.device_bytes)) {
      WalkPlan wp_sc = wp;
      bool any_flipped = false;
      for (size_t g = 0; g < classes.size(); ++g) {
        const auto& c = classes[g];
        const int r = res_counts[g];
        for (int k = 0; k < r && k < int(c.object_ids.size()); ++k) {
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
        if (ev_sc.wr.valid &&
            (private_ram_of(ev_sc.wr) < private_ram_of(ev.wr) || ev_sc.wr.host_peak_bytes < ev.wr.host_peak_bytes)) {
          wp = std::move(wp_sc);
          ev = std::move(ev_sc);
        }
      }
    }
    // If host pinned/RAM budgets refused the plan (e.g., tight host RAM with stage_ahead=2 staging ring or
    // decode using Strata host_read KV while prefill has ample idle VRAM), first try halving stage_ahead to 1
    // (cuts stage_ring_bytes ~2x while keeping full overlap on wide prefill steps), then try keeping KV/recurrent
    // state resident on GPU during prefill.
    if (!ev.feasible && ev.wr.valid &&
        (input.budgets.device_bytes == 0 || held_vram_of(ev.wr) <= input.budgets.device_bytes)) {
      if (wp.stage_ahead > 1) {
        WalkPlan wp_sa1 = wp;
        wp_sa1.stage_ahead = 1;
        EvaluatedPlan ev_sa1 = eval_wp(wp_sa1);
        if (ev_sa1.feasible) return ev_sa1;
        if (ev_sa1.wr.valid && private_ram_of(ev_sa1.wr) < private_ram_of(ev.wr)) {
          wp = std::move(wp_sa1);
          ev = std::move(ev_sa1);
        }
      }
      uint64_t all_kv_bytes = 0;
      bool any_non_res_kv = false;
      bool all_kv_decode_resident = !input.decode_resident_in_other_phase.empty();
      for (const auto& o : m.objects) {
        if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
          all_kv_bytes += o.bytes;
          if (wp.keep[size_t(o.id)] != Keep::resident && o.bytes > 0) any_non_res_kv = true;
          if (o.kind == ObjectKind::kv_exact && o.bytes > 0 && !input.decode_resident_in_other_phase.empty() &&
              (size_t(o.id) >= input.decode_resident_in_other_phase.size() ||
               input.decode_resident_in_other_phase[size_t(o.id)] == 0)) {
            all_kv_decode_resident = false;
          }
        }
      }
      // M1+M3: Try spilling streamed kv_exact write-backs to PageablePool FIRST (0 pinned KV bytes, 0 fixed-VA
      // VRAM conflict with R_home's shared phase pool!).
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
          if (ev_pg_kv.wr.valid && ev_pg_kv.wr.host_peak_bytes < ev.wr.host_peak_bytes) {
            ev = std::move(ev_pg_kv);
          }
        }
      }
      // Only promote kv_exact to VRAM-resident in prefill if decode also keeps it resident (or no decode layout
      // was provided), avoiding fixed-VA KV pins colliding with a Strata decode shared pool at 384K-1M.
      if (any_non_res_kv && (input.decode_resident_in_other_phase.empty() || all_kv_decode_resident) &&
          (input.budgets.device_bytes == 0 || all_kv_bytes <= (input.budgets.device_bytes * 2u) / 3u)) {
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
    return ev;
  }

  // 1. Try all streamed weights pinned first (0 staging time, 0 staging ring).
  EvaluatedPlan all_pinned = eval_wp(wp);
  if (!all_pinned.wr.valid) return all_pinned;
  // M1+M3: When streamed kv_exact overflows pinned_bytes (384K-1M), move streamed kv_exact to PageablePool first
  // so weights can stay pinned and prefill keeps wide 16K shapes without pinned OOM.
  if (input.budgets.pinned_bytes > 0 && all_pinned.wr.host_peak_bytes > input.budgets.pinned_bytes) {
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
      if (ev_pg_kv.wr.valid && ev_pg_kv.wr.host_peak_bytes < all_pinned.wr.host_peak_bytes) {
        wp = std::move(wp_pg_kv);
        all_pinned = std::move(ev_pg_kv);
      }
    }
  }
  if (input.budgets.pinned_bytes == 0 || all_pinned.wr.host_peak_bytes <= input.budgets.pinned_bytes ||
      streamed_weights.empty()) {
    // No pageable weights needed: canonicalize stage_ahead to 0 when nothing is pageable.
    if (all_pinned.wr.pageable_bytes == 0 && wp.stage_ahead != 0) {
      all_pinned.wp.stage_ahead = 0;
    }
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
  const int stage_eff = stage_ahead > 0 ? stage_ahead : pull_ahead;
  const int startup_cutoff = pull_ahead + stage_eff;
  const double r_stage_est = (input.speeds.stage_bytes_per_ms > 0.0) ? input.speeds.stage_bytes_per_ms
                                                                     : std::max(input.speeds.pcie_h2d_bytes_per_ms, 1.0);
  const double r_h2d_est = std::max(input.speeds.pcie_h2d_bytes_per_ms, 1.0);
  const double b_ddr_est = input.speeds.host_ddr_bytes_per_ms;
  const double ddr_penalty_per_byte =
      (b_ddr_est > 0.0 && b_ddr_est / 3.0 < r_h2d_est) ? (3.0 / b_ddr_est - 1.0 / r_h2d_est) : 0.0;
  const double per_byte_stage_benefit = (1.0 / r_stage_est) + ddr_penalty_per_byte;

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
    c.startup_critical = om.first_use_step >= 0 && om.first_use_step < startup_cutoff;
    c.first_use_step = om.first_use_step;
    c.tie_key = id;
    tier_req.candidates.push_back(c);
  }
  if (!any_pageable_eligible) return all_pinned;
  tier_req.base_pinned_bytes =
      all_pinned.wr.host_peak_bytes >= streamed_total_bytes ? (all_pinned.wr.host_peak_bytes - streamed_total_bytes) : 0;

  PrefillTierResult tier_res = HostTierAllocator::solve_prefill(tier_req);

  if (tier_res.feasible) {
    WalkPlan cand_wp = wp;
    cand_wp.host_pageable = std::move(tier_res.is_pageable);
    EvaluatedPlan ev = eval_wp(cand_wp);
    if (ev.wr.valid && ev.wr.host_peak_bytes > input.budgets.pinned_bytes && input.budgets.pinned_bytes > 0) {
      // Exact walk ring (`compute_stage_ring_bytes`, pull-completion FIFO across batches) can exceed the
      // per-piece lower bound (pull_ahead + 1) * M when steps carry multiple pieces; re-pack using the
      // measured `ev.wr.stage_ring_bytes` before falling back to demotion.
      PrefillTierRequest repack_req = tier_req;
      repack_req.exact_ring_bytes_override = ev.wr.stage_ring_bytes;
      repack_req.locked_max_pageable_piece = tier_res.chosen_max_pageable_piece;
      PrefillTierResult repack = HostTierAllocator::solve_prefill(repack_req);
      if (repack.feasible) {
        cand_wp.host_pageable = std::move(repack.is_pageable);
        ev = eval_wp(cand_wp);
      }
    }
    if (ev.wr.valid) {
      // Guard against any minor peak shift when pinned weights interact with transient row_results:
      // if host_peak_bytes still exceeds pinned_bytes, binary-search the smallest suffix of lowest-priority
      // pinned streamed weights to demote to pageable (O(log N) walks instead of O(N)).
      if (ev.wr.host_peak_bytes > input.budgets.pinned_bytes) {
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
          if (!all_demoted.wr.valid || all_demoted.wr.host_peak_bytes > input.budgets.pinned_bytes) {
            ev = std::move(all_demoted);
          } else {
            size_t lo = 1, hi = demote_ids.size();
            ev = std::move(all_demoted);
            while (lo < hi) {
              const size_t mid = lo + (hi - lo) / 2;
              EvaluatedPlan cand_d = eval_demote(mid);
              if (cand_d.wr.valid && cand_d.wr.host_peak_bytes <= input.budgets.pinned_bytes) {
                hi = mid;
                ev = std::move(cand_d);
              } else {
                lo = mid + 1;
              }
            }
          }
        }
      }
      if (ev.wr.host_peak_bytes <= input.budgets.pinned_bytes) return ev;
    }
  }

  // Even making all eligible streamed weights pageable didn't fit pinned_bytes: return the walk so callers see
  // the exact shortfall.
  WalkPlan all_pg = wp;
  for (int id : tier_res.priority_order) all_pg.host_pageable[size_t(id)] = 1;
  return eval_wp(all_pg);
}

// Builds a compact HandPlan whose build_hand_plan_walk(manifest) reproduces `wp` bit-for-bit.
HandPlan build_hand_plan_from_walk(const ResourceManifest& m, const WalkPlan& wp, const WalkResult& wr,
                                   const ResidencySolverInput& input) {
  HandPlan hp;
  hp.name = input.plan_name;
  hp.model = input.model_name;
  hp.shape = input.shape;
  hp.pull_ahead = wp.pull_ahead;
  hp.stage_ahead = wr.pageable_bytes > 0 ? wp.stage_ahead : 0;
  hp.default_keep = Keep::streamed;

  // Device-only kinds match floor_plan / tools/plans/*.json conventions.
  {
    HandPlanRule r;
    r.kind = ObjectKind::staging;
    r.keep = Keep::lent;
    hp.rules.push_back(r);
  }
  {
    HandPlanRule r;
    r.kind = ObjectKind::graph;
    r.keep = Keep::resident;
    hp.rules.push_back(r);
  }

  auto tier_of = [&](int id) -> HostTier {
    if (size_t(id) < wp.host_pageable.size() && wp.host_pageable[size_t(id)] != 0) return HostTier::pageable;
    return HostTier::pinned;
  };

  static const ObjectKind kWeightKinds[] = {
      ObjectKind::embed_weights,
      ObjectKind::head_weights,
      ObjectKind::dense_weights,
      ObjectKind::expert_group,
      ObjectKind::drafter_weights,
  };

  for (ObjectKind kind : kWeightKinds) {
    std::vector<int> ids;
    for (const auto& o : m.objects) {
      if (o.kind == kind) ids.push_back(o.id);
    }
    if (ids.empty()) continue;

    // Check if every object of this kind shares the exact same (keep, host_tier).
    const Keep k0 = wp.keep[size_t(ids.front())];
    const HostTier t0 = tier_of(ids.front());
    bool uniform = true;
    for (int id : ids) {
      if (wp.keep[size_t(id)] != k0 || (k0 == Keep::streamed && tier_of(id) != t0)) {
        uniform = false;
        break;
      }
    }
    if (uniform) {
      HandPlanRule r;
      r.kind = kind;
      r.keep = k0;
      if (k0 == Keep::streamed) {
        r.has_host = true;
        r.host = t0;
      }
      hp.rules.push_back(std::move(r));
      continue;
    }

    // Group layer-owned objects by physical layer, compressing uniform layers together and emitting part-scoped rules
    // only for split layers.
    std::map<int, std::vector<int>> by_layer;
    std::vector<int> non_layer;
    for (int id : ids) {
      if (m.objects[size_t(id)].owner.kind == OwnerKind::layer)
        by_layer[m.objects[size_t(id)].owner.index].push_back(id);
      else
        non_layer.push_back(id);
    }

    // Group uniform layers by (keep, host_tier).
    using PlacementKey = std::pair<int, int>;  // (keep, host_tier or -1)
    std::map<PlacementKey, std::vector<int>> uniform_layers;
    std::vector<std::pair<int, std::vector<int>>> split_layers;
    for (auto& [layer, lids] : by_layer) {
      const Keep lk = wp.keep[size_t(lids.front())];
      const HostTier lt = tier_of(lids.front());
      bool l_uniform = true;
      for (int id : lids) {
        if (wp.keep[size_t(id)] != lk || (lk == Keep::streamed && tier_of(id) != lt)) {
          l_uniform = false;
          break;
        }
      }
      if (l_uniform) {
        uniform_layers[{int(lk), lk == Keep::streamed ? int(lt) : -1}].push_back(layer);
      } else {
        split_layers.push_back({layer, lids});
      }
    }

    for (auto& [pkey, layers] : uniform_layers) {
      std::sort(layers.begin(), layers.end());
      HandPlanRule r;
      r.kind = kind;
      r.keep = static_cast<Keep>(pkey.first);
      if (pkey.second >= 0) {
        r.has_host = true;
        r.host = static_cast<HostTier>(pkey.second);
      }
      r.has_layers = true;
      r.layers = std::move(layers);
      hp.rules.push_back(std::move(r));
    }

    for (auto& [layer, lids] : split_layers) {
      std::map<PlacementKey, std::vector<int>> by_placement;
      for (int id : lids) {
        const Keep k = wp.keep[size_t(id)];
        const int t = k == Keep::streamed ? int(tier_of(id)) : -1;
        by_placement[{int(k), t}].push_back(m.objects[size_t(id)].part);
      }
      for (auto& [pkey, parts] : by_placement) {
        std::sort(parts.begin(), parts.end());
        HandPlanRule r;
        r.kind = kind;
        r.keep = static_cast<Keep>(pkey.first);
        if (pkey.second >= 0) {
          r.has_host = true;
          r.host = static_cast<HostTier>(pkey.second);
        }
        r.has_layers = true;
        r.layers = {layer};
        r.has_parts = true;
        r.parts = std::move(parts);
        hp.rules.push_back(std::move(r));
      }
    }

    if (!non_layer.empty()) {
      std::map<PlacementKey, std::vector<int>> by_placement;
      for (int id : non_layer) {
        const Keep k = wp.keep[size_t(id)];
        const int t = k == Keep::streamed ? int(tier_of(id)) : -1;
        by_placement[{int(k), t}].push_back(m.objects[size_t(id)].part);
      }
      for (auto& [pkey, parts] : by_placement) {
        std::sort(parts.begin(), parts.end());
        HandPlanRule r;
        r.kind = kind;
        r.keep = static_cast<Keep>(pkey.first);
        if (pkey.second >= 0) {
          r.has_host = true;
          r.host = static_cast<HostTier>(pkey.second);
        }
        if (by_placement.size() > 1) {
          r.has_parts = true;
          r.parts = std::move(parts);
        }
        hp.rules.push_back(std::move(r));
      }
    }
  }

  // Emit row_result hold_between_uses rules if any row_result object is held on GPU between uses.
  {
    std::vector<int> rr_ids;
    bool any_held = false, all_held = true;
    for (const auto& o : m.objects) {
      if (o.kind != ObjectKind::row_result) continue;
      rr_ids.push_back(o.id);
      const bool held = size_t(o.id) < wp.hold_between_uses.size() && wp.hold_between_uses[size_t(o.id)] != 0;
      any_held |= held;
      all_held &= held;
    }
    if (!rr_ids.empty() && any_held) {
      if (all_held) {
        HandPlanRule r;
        r.kind = ObjectKind::row_result;
        r.keep = Keep::streamed;
        r.has_hold_between_uses = true;
        r.hold_between_uses = 1;
        hp.rules.push_back(std::move(r));
      } else {
        bool base_hold = false;
        std::map<int, uint8_t> model_part_hold;
        for (int id : rr_ids) {
          if (m.objects[size_t(id)].owner.kind == OwnerKind::model) {
            const uint8_t h = size_t(id) < wp.hold_between_uses.size() ? wp.hold_between_uses[size_t(id)] : 0;
            model_part_hold[m.objects[size_t(id)].part] = h;
            if (h) base_hold = true;
          }
        }
        if (base_hold) {
          HandPlanRule base_r;
          base_r.kind = ObjectKind::row_result;
          base_r.keep = Keep::streamed;
          base_r.has_hold_between_uses = true;
          base_r.hold_between_uses = 1;
          hp.rules.push_back(std::move(base_r));
          std::vector<int> model_zero_parts;
          for (const auto& [pt, h] : model_part_hold) {
            if (!h) model_zero_parts.push_back(pt);
          }
          if (!model_zero_parts.empty()) {
            HandPlanRule r;
            r.kind = ObjectKind::row_result;
            r.keep = Keep::streamed;
            r.has_parts = true;
            r.parts = std::move(model_zero_parts);
            r.has_hold_between_uses = true;
            r.hold_between_uses = 0;
            hp.rules.push_back(std::move(r));
          }
        }
        std::map<std::pair<int, uint8_t>, std::vector<int>> visit_rules;
        bool multi_part = false;
        int first_part = -1;
        for (int id : rr_ids) {
          const auto& o = m.objects[size_t(id)];
          if (o.owner.kind != OwnerKind::visit) continue;
          if (first_part < 0) first_part = o.part;
          else if (o.part != first_part) multi_part = true;
          const uint8_t h = size_t(id) < wp.hold_between_uses.size() ? wp.hold_between_uses[size_t(id)] : 0;
          visit_rules[{o.part, h}].push_back(o.owner.index);
        }
        for (auto& [key, visits] : visit_rules) {
          const int pt = key.first;
          const uint8_t h = key.second;
          if (!multi_part && bool(h) == base_hold) continue;
          std::sort(visits.begin(), visits.end());
          HandPlanRule r;
          r.kind = ObjectKind::row_result;
          r.keep = Keep::streamed;
          r.has_visits = true;
          r.visits = std::move(visits);
          if (multi_part) {
            r.has_parts = true;
            r.parts = {pt};
          }
          r.has_hold_between_uses = true;
          r.hold_between_uses = h;
          hp.rules.push_back(std::move(r));
        }
      }
    }
  }
  return hp;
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

  // Exact causal starting context position per (chunk, slice) across multi-chunk and multi-slice manifests.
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
    const int ctx_pos = (pos_it != slice_ctx_pos.end()) ? pos_it->second : (st.slice * rows);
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
  // Shared Host DDR Bandwidth Conservation Roofline (Design B):
  // When CPU pageable->WC staging overlaps PCIe H2D/D2H DMA on the shared host memory controller, every staged byte
  // crosses DDR twice (1x read pageable + 1x Write-Combined store, kWcCopyFactor = 2.0) while PCIe DMA crosses DDR
  // once (1x), bounding concurrent throughput by B_DDR5 / (1 + kWcCopyFactor).
  const double b_ddr = (speeds.host_ddr_bytes_per_ms > 0.0 && std::isfinite(speeds.host_ddr_bytes_per_ms))
                           ? speeds.host_ddr_bytes_per_ms
                           : 0.0;
  constexpr double kWcCopyFactor = 2.0;
  auto price_with_overlap = [&](uint64_t bytes, double t_start, double rate_uncontended, double other_end_t,
                                double rate_contended) -> double {
    if (bytes == 0) return 0.0;
    const double r_free = std::max(rate_uncontended, 1e-6);
    if (!(b_ddr > 0.0) || !(other_end_t > t_start) || !(rate_contended < r_free)) {
      return double(bytes) / r_free;
    }
    const double r_ov = std::max(rate_contended, 1e-6);
    const double avail_ov = other_end_t - t_start;
    const double full_ov_ms = double(bytes) / r_ov;
    if (full_ov_ms <= avail_ov) return full_ov_ms;
    const double bytes_in_ov = avail_ov * r_ov;
    const double rem_bytes = std::max(0.0, double(bytes) - bytes_in_ov);
    return avail_ov + rem_bytes / r_free;
  };
  const double r_stage_contended = (b_ddr > 0.0) ? std::min(r_stage, b_ddr / (kWcCopyFactor + 1.0)) : r_stage;
  const double r_h2d_contended = (b_ddr > 0.0) ? std::min(r_h2d, b_ddr / (1.0 + kWcCopyFactor)) : r_h2d;
  const double r_d2h_contended = (b_ddr > 0.0) ? std::min(r_d2h, b_ddr / (1.0 + kWcCopyFactor)) : r_d2h;

  // Separate one-time publish VMM (resident objects + streaming arena mapped at load_plan) from per-step pass VMM
  // (workspace delta resizes + Keep::lent map/unmap).
  if (speeds.vmm.has_value() && speeds.vmm->valid()) {
    const uint64_t gran = speeds.vmm->granule_bytes;
    uint64_t pub_granules = ceil_granules(walk_result.stream_arena_bytes, gran);
    for (const auto& o : manifest.objects) {
      if (size_t(o.id) < plan.keep.size() && plan.keep[size_t(o.id)] == Keep::resident && o.bytes > 0) {
        pub_granules += ceil_granules(o.bytes, gran);
      }
    }
    out.vmm_publish_ms =
        double(pub_granules) * (speeds.vmm->map_ms_per_granule + speeds.vmm->access_ms_per_granule);
  }

  using PieceKey = std::tuple<int, int, uint64_t, uint64_t>;
  std::map<PieceKey, std::deque<double>> stage_ready;

  double t_stage = 0.0;
  double t_copy = 0.0;
  double t_gpu = 0.0;

  auto run_stage = [&](const std::vector<Piece>& pieces, double issue_t, double* start_out, double* end_out) -> double {
    if (pieces.empty()) {
      if (start_out) *start_out = issue_t;
      if (end_out) *end_out = issue_t;
      return 0.0;
    }
    double ms = 0.0;
    const double s0 = std::max(t_stage, issue_t);
    t_stage = s0;
    for (const Piece& p : pieces) {
      if (p.bytes == 0) continue;
      const double d = price_with_overlap(p.bytes, t_stage, r_stage, t_copy, r_stage_contended);
      t_stage += d;
      ms += d;
      out.stage_bytes_total += p.bytes;
      stage_ready[{p.object, p.slice, p.offset, p.bytes}].push_back(t_stage);
    }
    out.stage_total_ms += ms;
    if (start_out) *start_out = s0;
    if (end_out) *end_out = t_stage;
    return ms;
  };

  auto run_pull = [&](const std::vector<Piece>& pieces, double issue_t, double* start_out, double* end_out) -> double {
    if (pieces.empty()) {
      if (start_out) *start_out = issue_t;
      if (end_out) *end_out = issue_t;
      return 0.0;
    }
    double ready = issue_t;
    uint64_t total_b = 0;
    for (const Piece& p : pieces) {
      if (p.bytes == 0) continue;
      total_b += p.bytes;
      auto it = stage_ready.find({p.object, p.slice, p.offset, p.bytes});
      if (it != stage_ready.end() && !it->second.empty()) {
        ready = std::max(ready, it->second.front());
        it->second.pop_front();
      }
    }
    const double p0 = std::max(t_copy, ready);
    const double ms = price_with_overlap(total_b, p0, r_h2d, t_stage, r_h2d_contended);
    t_copy = p0 + ms;
    out.h2d_total_ms += ms;
    if (start_out) *start_out = p0;
    if (end_out) *end_out = t_copy;
    return ms;
  };

  // start_pass(): stage_before_first + pull_before_first (before step 0).
  (void)run_stage(walk_result.stage_before_first, 0.0, nullptr, nullptr);
  double pull_end_before_first = 0.0;
  (void)run_pull(walk_result.pull_before_first, 0.0, nullptr, &pull_end_before_first);

  out.steps.resize(n);
  std::vector<double> pull_end(n, 0.0);
  const int pull_ahead = std::max(plan.pull_ahead, 1);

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
    const double need_pull_end = (int(s) < pull_ahead) ? pull_end_before_first : pull_end[s - size_t(pull_ahead)];
    st.comp_start_ms = std::max(vmm_done, need_pull_end);
    st.exposed_transfer_ms = std::max(0.0, st.comp_start_ms - vmm_done);
    if (s == 0) out.startup_stall_ms = st.exposed_transfer_ms;
    out.exposed_transfer_total_ms += st.exposed_transfer_ms;

    // begin_step(s): issue stage(s) on CPU thread and pull_for_next(s) on copy_stream_.
    st.stage_ms = run_stage(sw.stage, st.comp_start_ms, &st.stage_start_ms, &st.stage_end_ms);
    st.h2d_ms = run_pull(sw.pull_for_next, st.comp_start_ms, &st.pull_start_ms, &st.pull_end_ms);
    pull_end[s] = st.pull_end_ms;

    // Step s compute (plus in-place PCIe host_read if any object is Keep::host_read).
    const double host_read_ms = double(sw.host_read_bytes) / r_h2d;
    st.compute_ms = std::max(0.0, speeds.step_compute_ms[s]) + host_read_ms;
    st.comp_end_ms = st.comp_start_ms + st.compute_ms;
    st.step_ms = st.comp_end_ms - prev_gpu;
    t_gpu = st.comp_end_ms;
    out.compute_total_ms += st.compute_ms;

    // end_step(s): copy_stream_ waits on compute_done[s] for write_back (D2H) or streaming-arena releases
    // (StepExecutor::end_step, backends/cuda/runtime/paged/step_executor.cpp:844, 912).
    if (!sw.write_back.empty()) {
      const double wb0 = std::max(t_copy, st.comp_end_ms);
      const double wb_ms = price_with_overlap(sw.d2h_after, wb0, r_d2h, t_stage, r_d2h_contended);
      t_copy = wb0 + wb_ms;
      st.d2h_ms = wb_ms;
      st.wb_end_ms = t_copy;
      out.d2h_total_ms += wb_ms;
    } else {
      bool has_arena_release = false;
      for (const Piece& p : sw.release) {
        if (p.bytes > 0 && p.object >= 0 && size_t(p.object) < plan.keep.size() &&
            plan.keep[size_t(p.object)] == Keep::streamed) {
          has_arena_release = true;
          break;
        }
      }
      if (has_arena_release) {
        t_copy = std::max(t_copy, st.comp_end_ms);
      }
      st.wb_end_ms = st.comp_end_ms;
    }
  }

  // finish_pass() drains copy_stream_, compute_stream_, and stage_thread_.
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

ResidencySolverResult solve_single_shape(const ResidencySolverInput& input) {
  ResidencySolverResult out;
  auto fail = [&](const std::string& msg) {
    out.ok = false;
    out.error = msg;
    return out;
  };
  if (!input.manifest) return fail("solve_prefill_residency: null manifest");
  const ResourceManifest& m = *input.manifest;
  if (m.steps.empty()) return fail("solve_prefill_residency: manifest has no steps");
  if (input.speeds.step_compute_ms.size() != m.steps.size())
    return fail("solve_prefill_residency: step_compute_ms size does not match manifest steps");
  if (!input.moves_off_device_in_other_phase.empty() &&
      input.moves_off_device_in_other_phase.size() != m.objects.size()) {
    return fail("solve_prefill_residency: moves_off_device_in_other_phase size does not match manifest objects");
  }
  if (!input.decode_resident_in_other_phase.empty() &&
      input.decode_resident_in_other_phase.size() != m.objects.size()) {
    return fail("solve_prefill_residency: decode_resident_in_other_phase size does not match manifest objects");
  }
  out.speed_stats = input.speeds.stats;

  const std::vector<ObjectMeta> meta = analyze_weight_objects(m, input.moves_off_device_in_other_phase);
  const std::vector<EquivalenceClass> classes = build_weight_classes(m, meta, input.must_be_resident);
  const std::vector<RowResultMeta> row_gap_objs =
      input.optimize_row_result_hold ? analyze_row_result_objects(m) : std::vector<RowResultMeta>{};

  // Lower bound on non-weight VRAM peak (workspace + lent objects) for branch-and-bound pruning.
  uint64_t max_ws_bytes = 0;
  for (const auto& st : m.steps) max_ws_bytes = std::max(max_ws_bytes, st.workspace_bytes());

  // Determine exact vs marginal-gain search from exact equivalence-class + row_result hold state count.
  constexpr uint64_t kExactStateLimit = 4096;
  uint64_t total_states = 1;
  bool use_exact = true;
  for (const auto& c : classes) {
    const uint64_t mult = uint64_t(c.object_ids.size()) + 1;
    if (total_states > kExactStateLimit / mult) {
      use_exact = false;
      break;
    }
    total_states *= mult;
  }
  if (use_exact) {
    for (size_t i = 0; i < row_gap_objs.size(); ++i) {
      if (total_states > kExactStateLimit / 2) {
        use_exact = false;
        break;
      }
      total_states *= 2;
    }
  }

  std::vector<int> pull_aheads =
      input.candidate_pull_ahead.empty() ? std::vector<int>{1, 2} : input.candidate_pull_ahead;
  std::vector<int> stage_aheads =
      input.candidate_stage_ahead.empty() ? std::vector<int>{1, 2} : input.candidate_stage_ahead;
  const int max_steps = int(m.steps.size());
  pull_aheads.erase(std::remove_if(pull_aheads.begin(), pull_aheads.end(),
                                   [&](int pa) { return pa < 1 || pa > max_steps; }),
                    pull_aheads.end());
  if (pull_aheads.empty()) pull_aheads.push_back(1);
  if (stage_aheads.empty()) stage_aheads.push_back(1);

  WalkOptions wopt;
  wopt.vmm = input.speeds.vmm;
  wopt.stream_arena_kind_mask = input.stream_arena_kind_mask;
  wopt.include_lent_in_arena = input.include_lent_in_arena;
  wopt.pack_resident_weights_in_pool = input.pack_resident_weights_in_pool;
  wopt.held_granule_bytes = input.held_granule_bytes;
  wopt.stage_bw_bytes_per_ms = input.speeds.stage_bytes_per_ms;

  EvaluatedPlan global_best;
  bool have_global_best = false;
  std::string last_infeasible_reason;
  ResidencyFailKind last_fail_kind = ResidencyFailKind::other;
  auto classify_fail = [&](const WalkResult& wr) -> ResidencyFailKind {
    if (!wr.valid) return ResidencyFailKind::other;
    if (input.budgets.device_bytes > 0 && held_vram_of(wr) > input.budgets.device_bytes) return ResidencyFailKind::vram;
    if (input.budgets.pinned_bytes > 0 && wr.host_peak_bytes > input.budgets.pinned_bytes)
      return ResidencyFailKind::pinned;
    if (input.budgets.ram_bytes > 0 && private_ram_of(wr) > input.budgets.ram_bytes) return ResidencyFailKind::ram;
    return ResidencyFailKind::other;
  };

  for (int pull_ahead : pull_aheads) {
    // Evaluate distinct stage_ahead values; if the best plan for stage_ahead[0] has 0 pageable bytes, skip redundant
    // stage_ahead values for the same pull_ahead.
    bool saw_zero_pageable = false;
    for (int stage_ahead : stage_aheads) {
      if (saw_zero_pageable) break;
      EvaluatedPlan depth_best;
      bool have_depth_best = false;

      if (use_exact) {
        std::vector<int> res_counts(classes.size(), 0);
        std::vector<uint8_t> hold_flags(m.objects.size(), 0);
        auto dfs = [&](auto& self, size_t idx, uint64_t cur_res_bytes) -> void {
          if (input.budgets.device_bytes > 0 && cur_res_bytes + max_ws_bytes > input.budgets.device_bytes) return;
          if (idx == classes.size() + row_gap_objs.size()) {
            EvaluatedPlan ev = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead, stage_ahead,
                                                  input, wopt, &out.walks_evaluated);
            if (ev.feasible && (!have_depth_best || better_plan(ev.timing, ev.wr, depth_best.timing, depth_best.wr))) {
              depth_best = std::move(ev);
              have_depth_best = true;
            }
            return;
          }
          if (idx < classes.size()) {
            const int cnt = int(classes[idx].object_ids.size());
            for (int r = 0; r <= cnt; ++r) {
              res_counts[idx] = r;
              self(self, idx + 1, cur_res_bytes + uint64_t(r) * classes[idx].bytes);
            }
            res_counts[idx] = 0;
          } else {
            const int rr_id = row_gap_objs[idx - classes.size()].id;
            hold_flags[size_t(rr_id)] = 0;
            self(self, idx + 1, cur_res_bytes);
            hold_flags[size_t(rr_id)] = 1;
            self(self, idx + 1, cur_res_bytes);
            hold_flags[size_t(rr_id)] = 0;
          }
        };
        dfs(dfs, 0, 0);
      } else {
        // Stage B: Exact-evaluated Marginal-Gain Knapsack + Local 1-Swap Refinement (weights + row_result holds).
        auto ram_ok_or_improved = [&](const EvaluatedPlan& cand, const EvaluatedPlan& base) {
          if (input.budgets.ram_bytes == 0) return true;
          const uint64_t c_ram = private_ram_of(cand.wr);
          const uint64_t b_ram = private_ram_of(base.wr);
          if (b_ram <= input.budgets.ram_bytes) return c_ram <= input.budgets.ram_bytes;
          return c_ram <= b_ram;
        };
        auto dev_fits = [&](const EvaluatedPlan& cand) {
          return input.budgets.device_bytes == 0 || held_vram_of(cand.wr) <= input.budgets.device_bytes;
        };
        auto pinned_fits = [&](const EvaluatedPlan& cand) {
          return input.budgets.pinned_bytes == 0 || cand.wr.host_peak_bytes <= input.budgets.pinned_bytes;
        };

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
                                                 input, wopt, &out.walks_evaluated);
          if (!cur.wr.valid) {
            last_infeasible_reason = cur.wr.error ? cur.wr.error : "walk failed";
            return cur;
          }
          // Fast floor refusal when even emptying the entire streaming arena cannot fit device_bytes.
          if (input.budgets.device_bytes > 0 &&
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
                                                           stage_ahead, input, wopt, &out.walks_evaluated);
            if (best_prefix.wr.valid && dev_fits(best_prefix)) {
              while (lo + 1 < hi) {
                const size_t mid = lo + (hi - lo) / 2;
                for (size_t r = 0; r < row_gap_objs.size(); ++r) {
                  hold_flags[size_t(row_gap_objs[r].id)] = (r < mid) ? 1 : 0;
                }
                EvaluatedPlan probe = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead,
                                                         stage_ahead, input, wopt, &out.walks_evaluated);
                if (probe.wr.valid && dev_fits(probe)) {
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
            const uint64_t dev_spare =
                (input.budgets.device_bytes > held_vram_of(cur.wr))
                    ? (input.budgets.device_bytes - held_vram_of(cur.wr))
                    : 0;
            // Even if every byte of dev_spare were used to make weights resident, pinned peak can decrease by at
            // most min(non_other_pinned_w, dev_spare) plus stage_ring_bytes (only if all pageable weights fit).
            const uint64_t max_ring_save =
                (streamed_pg_w <= dev_spare)
                    ? cur.wr.stage_ring_bytes
                    : (cur.wr.stage_ring_bytes > uint64_t(pull_ahead + 1) * max_pg_piece
                           ? (cur.wr.stage_ring_bytes - uint64_t(pull_ahead + 1) * max_pg_piece)
                           : 0);
            const uint64_t max_weight_pinned_save = std::min(non_other_pinned_w, dev_spare) + max_ring_save;
            if (cur.wr.host_peak_bytes > input.budgets.pinned_bytes + max_weight_pinned_save) {
              last_fail_kind = ResidencyFailKind::pinned;
              return cur;
            }
          }
          if (input.budgets.ram_bytes > 0 && private_ram_of(cur.wr) > input.budgets.ram_bytes) {
            uint64_t non_other_w = 0;
            for (const auto& c : classes) {
              if (!c.moves_off_other_phase) {
                non_other_w += c.bytes * uint64_t(c.object_ids.size());
              }
            }
            const uint64_t dev_spare =
                (input.budgets.device_bytes > held_vram_of(cur.wr))
                    ? (input.budgets.device_bytes - held_vram_of(cur.wr))
                    : 0;
            const uint64_t max_ram_save = std::min(non_other_w, dev_spare) + cur.wr.stage_ring_bytes;
            if (private_ram_of(cur.wr) > input.budgets.ram_bytes + max_ram_save) {
              last_fail_kind = ResidencyFailKind::ram;
              return cur;
            }
          }

          // M3 O(1) bulk single-copy RAM / pinned repair: when floor residency (r=0) fits VRAM with spare room
          // but overflows host RAM or pinned budget (e.g. 384K-1M contexts where all-streamed weights + KV exceed
          // RAM), promote a bulk batch of highest-density single-copy weights into spare VRAM in ONE walk instead
          // of spending kMaxSeedWalks promoting one class at a time.
          if (cur.wr.valid && dev_fits(cur) &&
              (!pinned_fits(cur) || (input.budgets.ram_bytes > 0 && private_ram_of(cur.wr) > input.budgets.ram_bytes))) {
            const uint64_t ram_def =
                (input.budgets.ram_bytes > 0 && private_ram_of(cur.wr) > input.budgets.ram_bytes)
                    ? (private_ram_of(cur.wr) - input.budgets.ram_bytes)
                    : 0;
            const uint64_t pin_def =
                (input.budgets.pinned_bytes > 0 && cur.wr.host_peak_bytes > input.budgets.pinned_bytes)
                    ? (cur.wr.host_peak_bytes - input.budgets.pinned_bytes)
                    : 0;
            const uint64_t need_save = std::max(ram_def, pin_def);
            const uint64_t dev_spare =
                (input.budgets.device_bytes > held_vram_of(cur.wr))
                    ? (input.budgets.device_bytes - held_vram_of(cur.wr))
                    : 0;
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
              const uint64_t target_bytes =
                  std::min<uint64_t>(vram_cap, need_save + (need_save / 10u) + (64ull << 20));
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
              for (uint64_t lim = target_bytes; lim >= (64ull << 20); lim = (lim * 3u) / 4u) {
                std::vector<int> trial_res = build_bulk(lim);
                EvaluatedPlan cand = evaluate_residency(m, classes, meta, trial_res, hold_flags, pull_ahead,
                                                        stage_ahead, input, wopt, &out.walks_evaluated);
                if (cand.wr.valid && dev_fits(cand) &&
                    (cand.feasible || private_ram_of(cand.wr) < private_ram_of(cur.wr) ||
                     cand.wr.host_peak_bytes < cur.wr.host_peak_bytes)) {
                  res_counts = std::move(trial_res);
                  cur = std::move(cand);
                  break;
                }
                if (lim < need_save) break;
              }
            }
          }

          // Phase 1: Stall-Elimination Marginal-Gain Loop (weights and row_result holds compete on dt / dv).
          const size_t seed_walk_start = out.walks_evaluated;
          const size_t kMaxSeedWalks = input.max_seed_walks > 0 ? input.max_seed_walks : 120;
          int phase1_iters = 0;
          while (cur.timing.valid && cur.timing.exposed_transfer_total_ms > kMsEps && phase1_iters < 32 &&
                 (out.walks_evaluated - seed_walk_start) < kMaxSeedWalks) {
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
              if (!cand.timing.valid || !dev_fits(cand) || !pinned_fits(cand) || !ram_ok_or_improved(cand, cur)) return;
              const double dt = cur.timing.total_ms - cand.timing.total_ms;
              if (dt <= kMsEps) return;
              const uint64_t dv =
                  held_vram_of(cand.wr) > held_vram_of(cur.wr) ? (held_vram_of(cand.wr) - held_vram_of(cur.wr)) : 0;
              const double density = (dv == 0) ? (1e30 + dt) : (dt / double(dv));
              if (density > best_density + 1e-18 ||
                  (std::abs(density - best_density) <= 1e-18 && (best_g >= 0 || best_rr >= 0) &&
                   better_plan(cand.timing, cand.wr, best_cand.timing, best_cand.wr))) {
                best_density = density;
                best_g = g;
                best_rr = rr;
                best_cand = std::move(cand);
              }
            };

            for (size_t g : cand_classes) {
              if ((out.walks_evaluated - seed_walk_start) >= kMaxSeedWalks) break;
              res_counts[g] += 1;
              EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead, stage_ahead,
                                                      input, wopt, &out.walks_evaluated);
              res_counts[g] -= 1;
              consider(int(g), -1, std::move(cand));
            }
            for (size_t rr : cand_rows) {
              if ((out.walks_evaluated - seed_walk_start) >= kMaxSeedWalks) break;
              const int id = row_gap_objs[rr].id;
              hold_flags[size_t(id)] = 1;
              EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead, stage_ahead,
                                                      input, wopt, &out.walks_evaluated);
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
                       (out.walks_evaluated - seed_walk_start) < kMaxSeedWalks) {
                  const int try_k =
                      std::min(step, int(classes[size_t(best_g)].object_ids.size()) - res_counts[size_t(best_g)]);
                  res_counts[size_t(best_g)] += try_k;
                  EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead,
                                                          stage_ahead, input, wopt, &out.walks_evaluated);
                  if (cand.timing.valid && dev_fits(cand) && pinned_fits(cand) && ram_ok_or_improved(cand, cur) &&
                      cur.timing.total_ms - cand.timing.total_ms > kMsEps) {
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
            if ((out.walks_evaluated - seed_walk_start) >= kMaxSeedWalks) break;
            const bool need_ram_repair =
                (input.budgets.ram_bytes > 0 && private_ram_of(cur.wr) > input.budgets.ram_bytes);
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
            const uint64_t prev_held = held_vram_of(cur.wr);
            for (const PackItem& item : items) {
              if ((out.walks_evaluated - seed_walk_start) >= kMaxSeedWalks) break;
              if (item.is_row) {
                const int id = row_gap_objs[item.idx].id;
                hold_flags[size_t(id)] = 1;
                EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, hold_flags, pull_ahead,
                                                        stage_ahead, input, wopt, &out.walks_evaluated);
                const bool repairs_ram = need_ram_repair && private_ram_of(cand.wr) < private_ram_of(cur.wr);
                if (cand.timing.valid && dev_fits(cand) && pinned_fits(cand) && ram_ok_or_improved(cand, cur) &&
                    (repairs_ram || cand.timing.total_ms <= cur.timing.total_ms + kMsEps)) {
                  cur = std::move(cand);
                  if (held_vram_of(cur.wr) < prev_held) {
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
                                                        stage_ahead, input, wopt, &out.walks_evaluated);
                res_counts[g] -= k;
                if (!cand.timing.valid || !dev_fits(cand) || !pinned_fits(cand)) return false;
                if (!ram_ok_or_improved(cand, cur)) return false;
                const bool repairs_ram = need_ram_repair && private_ram_of(cand.wr) < private_ram_of(cur.wr);
                if (!repairs_ram) {
                  // Under the shared phase pool (decode_held_peak_bytes > 0), decode-resident weights above
                  // stream_arena_bytes already survive prefill untouched in high_zone at 0 ms cost; promoting
                  // zero-gain single-copy weights into phase=0 resident_holds_ adds D2H retirement churn when pass
                  // width changes without improving prefill or decode copy-back time.
                  if (input.decode_held_peak_bytes > 0 && cur.feasible) {
                    if (cand.timing.total_ms >= cur.timing.total_ms - kMsEps) return false;
                  } else if (cand.timing.total_ms > cur.timing.total_ms + kMsEps) {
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
                if (held_vram_of(cur.wr) < prev_held) {
                  std::fill(row_rejected.begin(), row_rejected.end(), 0);
                  std::fill(class_rejected.begin(), class_rejected.end(), 0);
                }
                added_any = true;
                break;
              }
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
              while (lo < hi && (out.walks_evaluated - seed_walk_start) < kMaxSeedWalks) {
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
              if (held_vram_of(cur.wr) < prev_held) {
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
          while (improved_swap && swap_rounds < 2 && (out.walks_evaluated - seed_walk_start) < kMaxSeedWalks) {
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
            const uint64_t dev_spare =
                (input.budgets.device_bytes > held_vram_of(cur.wr)) ? (input.budgets.device_bytes - held_vram_of(cur.wr)) : 0;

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
              if (improved_swap || (out.walks_evaluated - seed_walk_start) >= kMaxSeedWalks) break;
              for (size_t in_g : in_cands) {
                if ((out.walks_evaluated - seed_walk_start) >= kMaxSeedWalks) break;
                if (in_g == out_g) continue;
                if (input.budgets.device_bytes > 0 &&
                    classes[in_g].bytes > classes[out_g].bytes + dev_spare + wopt.held_granule_bytes) {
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
                                                        stage_ahead, input, wopt, &out.walks_evaluated);
                if (cand.feasible && (!cur.feasible || better_plan(cand.timing, cand.wr, cur.timing, cur.wr))) {
                  cur = std::move(cand);
                  improved_swap = true;
                  break;
                }
                res_counts[in_g] -= 1;
                res_counts[out_g] += 1;
              }
            }
          }
          return cur;
        };

        std::vector<uint8_t> hold_none(m.objects.size(), 0);
        EvaluatedPlan cur = run_knapsack_seed(hold_none);
        bool skip_seed_b = false;
        if (!cur.feasible && cur.wr.valid) {
          const uint64_t rr_pin = cur.wr.host_peak_by_kind[size_t(ObjectKind::row_result)];
          if (input.budgets.pinned_bytes > 0 && cur.wr.host_peak_bytes > input.budgets.pinned_bytes + rr_pin) {
            skip_seed_b = true;
          }
          if (input.budgets.ram_bytes > 0 && private_ram_of(cur.wr) > input.budgets.ram_bytes + rr_pin) {
            skip_seed_b = true;
          }
        }
        if (!skip_seed_b && !row_gap_objs.empty() && (!cur.feasible || cur.timing.exposed_transfer_total_ms > kMsEps)) {
          // Seed B: start with all gap row_result objects held in shared stream_arena slots (capturing time-multiplexed
          // lifetime sharing across sequential hidden vectors), then pack remaining VRAM with weights.
          std::vector<uint8_t> hold_all(m.objects.size(), 0);
          for (const auto& rm : row_gap_objs) hold_all[size_t(rm.id)] = 1;
          EvaluatedPlan cur_all = run_knapsack_seed(hold_all);
          if (cur_all.feasible && (!cur.feasible || better_plan(cur_all.timing, cur_all.wr, cur.timing, cur.wr))) {
            cur = std::move(cur_all);
          }
        }

        if (cur.feasible) {
          depth_best = std::move(cur);
          have_depth_best = true;
        } else {
          last_fail_kind = classify_fail(cur.wr);
          std::ostringstream ss;
          ss << "pull_ahead=" << pull_ahead << " stage_ahead=" << stage_ahead << " infeasible: held_vram="
             << held_vram_of(cur.wr) << "/" << input.budgets.device_bytes
             << " pinned=" << cur.wr.host_peak_bytes << "/" << input.budgets.pinned_bytes
             << " ram=" << private_ram_of(cur.wr) << "/" << input.budgets.ram_bytes;
          last_infeasible_reason = ss.str();
        }
      }

      if (have_depth_best) {
        if (depth_best.wr.pageable_bytes == 0) saw_zero_pageable = true;
        if (!have_global_best || better_plan(depth_best.timing, depth_best.wr, global_best.timing, global_best.wr)) {
          global_best = std::move(depth_best);
          have_global_best = true;
        }
      }
    }
  }

  if (!have_global_best) {
    ResidencySolverResult failed =
        fail("solve_prefill_residency: no feasible plan fits the budgets (" + last_infeasible_reason + ")");
    failed.fail_kind = last_fail_kind;
    return failed;
  }

  out.ok = true;
  out.search_method = use_exact ? "exact_branch_and_bound" : "marginal_gain_knapsack";
  out.walk_plan = std::move(global_best.wp);
  out.walk_result = std::move(global_best.wr);
  out.timing = std::move(global_best.timing);
  out.held_vram_bytes = held_vram_of(out.walk_result);
  out.pinned_peak_bytes = out.walk_result.host_peak_bytes;
  out.private_host_ram_bytes = private_ram_of(out.walk_result);
  out.row_result_pinned_peak_bytes = out.walk_result.host_peak_by_kind[size_t(ObjectKind::row_result)];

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
    out.hand_plan = build_hand_plan_from_walk(m, out.walk_plan, out.walk_result, input);
    std::ostringstream desc;
    desc << "Solved by " << out.search_method << ": held VRAM "
         << (double(out.held_vram_bytes) / double(1ull << 20)) << " MiB, pinned peak "
         << (double(out.pinned_peak_bytes) / double(1ull << 20)) << " MiB, private host RAM "
         << (double(out.private_host_ram_bytes) / double(1ull << 20)) << " MiB, priced pass "
         << out.timing.pass_ms << " ms, decode_copy " << out.timing.decode_copy_back_ms << " ms, kv_reload "
         << out.timing.kv_reload_ms << " ms, trans_vmm " << out.timing.transition_vmm_ms << " ms, TTFT "
         << out.timing.ttft_ms << " ms";
    out.plan_json = format_hand_plan_json(out.hand_plan, desc.str());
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

ResidencySolverResult solve_prefill_residency(const ResidencySolverInput& input) {
  if (!input.build_manifest || !input.build_speeds) {
    return solve_single_shape(input);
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
  for (const HandPlanShape& sh : shapes) {
    ShapeCandidateSummary sum;
    sum.shape = sh;

    const ResourceManifest m = input.build_manifest(sh);
    if (m.steps.empty()) {
      sum.feasible = false;
      sum.error = "empty manifest";
      last_err = sum.error;
      summaries.push_back(std::move(sum));
      continue;
    }

    PrefillStepSpeeds sp;
    std::string sp_err;
    if (!input.build_speeds(m, sh, &sp, &sp_err)) {
      sum.feasible = false;
      sum.error = sp_err.empty() ? "speed extraction failed" : sp_err;
      last_err = sum.error;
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
    sub.budget_for_shape = {};
    sub.candidate_shapes.clear();
    sub.manifest = &m;
    sub.shape = sh;
    if (input.budget_for_shape) {
      if (auto sb = input.budget_for_shape(sh)) sub.budgets = *sb;
    }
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

    ResidencySolverResult r = solve_single_shape(sub);
    total_walks += r.walks_evaluated;
    sum.walks_evaluated = r.walks_evaluated;
    if (r.ok) {
      sum.feasible = true;
      sum.total_ms = r.timing.total_ms;
      sum.pass_ms = r.timing.pass_ms;
      sum.decode_copy_back_ms = r.timing.decode_copy_back_ms;
      sum.kv_reload_ms = r.timing.kv_reload_ms;
      sum.transition_vmm_ms = r.timing.transition_vmm_ms;
      sum.compute_ms = r.timing.compute_total_ms;
      sum.exposed_transfer_ms = r.timing.exposed_transfer_total_ms;
      sum.vmm_pass_ms = r.timing.vmm_pass_total_ms;
      sum.held_vram_bytes = r.held_vram_bytes;
      sum.resident_weight_bytes = r.resident_weight_bytes;
      sum.resident_weight_objects = r.resident_weight_objects;
      sum.pinned_peak_bytes = r.pinned_peak_bytes;
      sum.pageable_bytes = r.walk_result.pageable_bytes;
      sum.private_host_ram_bytes = r.private_host_ram_bytes;
      sum.h2d_total_bytes = r.walk_result.h2d_total;
      sum.d2h_total_bytes = r.walk_result.d2h_total;
      sum.stage_bytes_total = r.timing.stage_bytes_total;
      sum.pull_ahead = r.walk_plan.pull_ahead;
      sum.stage_ahead = r.walk_plan.stage_ahead;
      sum.held_row_result_objects = r.held_row_result_objects;
      sum.spilled_row_result_objects = r.spilled_row_result_objects;
      sum.row_result_pinned_peak_bytes = r.row_result_pinned_peak_bytes;
      if (!best.ok || better_plan(r.timing, r.walk_result, best.timing, best.walk_result)) {
        best = std::move(r);
      }
    } else {
      sum.feasible = false;
      sum.fail_kind = r.fail_kind;
      sum.error = r.error;
      last_err = r.error;
    }
    summaries.push_back(std::move(sum));
  }

  best.walks_evaluated = total_walks;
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
    best.error = "solve_prefill_residency: no candidate shape fits budgets (" + last_err + ")";
  }
  best.evaluated_shapes = std::move(summaries);
  return best;
}

}  // namespace flyx::plan
