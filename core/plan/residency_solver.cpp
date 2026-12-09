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

bool fits_budgets(const WalkResult& wr, const PrefillBudgets& budgets) {
  if (!wr.valid) return false;
  if (budgets.device_bytes > 0 && wr.arena_peak_bytes > budgets.device_bytes) return false;
  if (budgets.pinned_bytes > 0 && wr.host_peak_bytes > budgets.pinned_bytes) return false;
  const uint64_t private_ram = wr.host_peak_bytes + wr.pageable_bytes;
  if (budgets.ram_bytes > 0 && private_ram > budgets.ram_bytes) return false;
  return true;
}

uint64_t private_ram_of(const WalkResult& wr) { return wr.host_peak_bytes + wr.pageable_bytes; }

// Lexicographic comparison for feasible plans:
//   1. minimum pass makespan total_ms (primary objective);
//   2. minimum total H2D + pageable staging bytes (physical bus/DRAM traffic tie-breaker);
//   3. minimum private host RAM (frees host memory when latency and traffic tie).
bool better_plan(const PassTiming& a_t, const WalkResult& a_w, const PassTiming& b_t, const WalkResult& b_w) {
  if (!a_t.valid) return false;
  if (!b_t.valid) return true;
  if (a_t.total_ms + kMsEps < b_t.total_ms) return true;
  if (b_t.total_ms + kMsEps < a_t.total_ms) return false;
  const uint64_t a_traffic = a_w.h2d_total + a_t.stage_bytes_total;
  const uint64_t b_traffic = b_w.h2d_total + b_t.stage_bytes_total;
  if (a_traffic != b_traffic) return a_traffic < b_traffic;
  const uint64_t a_ram = private_ram_of(a_w);
  const uint64_t b_ram = private_ram_of(b_w);
  if (a_ram != b_ram) return a_ram < b_ram;
  if (a_w.arena_peak_bytes != b_w.arena_peak_bytes) return a_w.arena_peak_bytes < b_w.arena_peak_bytes;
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

std::vector<EquivalenceClass> build_weight_classes(const ResourceManifest& m, const std::vector<ObjectMeta>& meta) {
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

struct EvaluatedPlan {
  WalkPlan wp;
  WalkResult wr;
  PassTiming timing;
  bool feasible = false;
};

// Given resident counts `res_counts` per equivalence class and a fixed (pull_ahead, stage_ahead), picks the optimal
// pinned vs pageable assignment for the remaining streamed weight objects under budgets.pinned_bytes.
EvaluatedPlan evaluate_residency(const ResourceManifest& m, const std::vector<EquivalenceClass>& classes,
                                 const std::vector<ObjectMeta>& meta, const std::vector<int>& res_counts,
                                 int pull_ahead, int stage_ahead, const ResidencySolverInput& input,
                                 const WalkOptions& base_wopt, size_t* walk_counter) {
  WalkPlan wp = floor_plan(m);
  wp.pull_ahead = pull_ahead;
  wp.stage_ahead = stage_ahead;
  wp.host_pageable.assign(m.objects.size(), 0);
  if (!input.moves_off_device_in_other_phase.empty()) {
    wp.moves_off_device_in_other_phase = input.moves_off_device_in_other_phase;
  }

  std::vector<int> streamed_weights;
  for (size_t g = 0; g < classes.size(); ++g) {
    const auto& c = classes[g];
    const int r = res_counts[g];
    for (int k = 0; k < int(c.object_ids.size()); ++k) {
      const int id = c.object_ids[size_t(k)];
      if (k < r) {
        wp.keep[size_t(id)] = Keep::resident;
      } else {
        wp.keep[size_t(id)] = Keep::streamed;
        streamed_weights.push_back(id);
      }
    }
  }

  auto eval_wp = [&](const WalkPlan& cand_wp) -> EvaluatedPlan {
    EvaluatedPlan ev;
    ev.wp = cand_wp;
    ev.wr = walk(m, cand_wp, base_wopt);
    if (walk_counter) ++(*walk_counter);
    if (ev.wr.valid) {
      ev.timing = price_walk_pass(m, cand_wp, ev.wr, input.speeds);
      ev.feasible = ev.timing.valid && fits_budgets(ev.wr, input.budgets);
    }
    return ev;
  };

  // 1. Try all streamed weights pinned first (0 staging time, 0 staging ring).
  EvaluatedPlan all_pinned = eval_wp(wp);
  if (!all_pinned.wr.valid) return all_pinned;
  if (input.budgets.pinned_bytes == 0 || all_pinned.wr.host_peak_bytes <= input.budgets.pinned_bytes ||
      streamed_weights.empty()) {
    // No pageable weights needed: canonicalize stage_ahead to 0 when nothing is pageable.
    if (all_pinned.wr.pageable_bytes == 0 && wp.stage_ahead != 0) {
      all_pinned.wp.stage_ahead = 0;
    }
    return all_pinned;
  }

  // 2. Some streamed weights must live in pageable RAM.
  //    Compute the fixed pinned baseline (non-weight pinned peak + other-phase-evicted resident weights).
  //    For every distinct object byte size M among streamed_weights, evaluate placing all objects with bytes > M
  //    in pinned RAM (capping stage_ring_bytes at (pull_ahead + 1) * M) and packing remaining pinned room with
  //    highest-value streamed objects (startup-critical first, then highest pull_count / byte).
  uint64_t streamed_total_bytes = 0;
  std::vector<uint64_t> distinct_sizes;
  for (int id : streamed_weights) {
    streamed_total_bytes += m.objects[size_t(id)].bytes;
    distinct_sizes.push_back(m.objects[size_t(id)].bytes);
  }
  std::sort(distinct_sizes.begin(), distinct_sizes.end());
  distinct_sizes.erase(std::unique(distinct_sizes.begin(), distinct_sizes.end()), distinct_sizes.end());

  const uint64_t fixed_pinned =
      all_pinned.wr.host_peak_bytes >= streamed_total_bytes ? (all_pinned.wr.host_peak_bytes - streamed_total_bytes) : 0;

  // Priority order for keeping streamed weights pinned when pinned memory is scarce:
  //   (a) objects pulled before the pass or staged before step 0 (directly impact startup latency);
  //   (b) highest pull_count (reused weights save pull_count * bytes of CPU staging per pinned byte);
  //   (c) larger byte size (reduces staging count and ring pressure);
  //   (d) earlier first use, then object id.
  const int stage_eff = stage_ahead > 0 ? stage_ahead : pull_ahead;
  const int startup_cutoff = pull_ahead + stage_eff;
  std::vector<int> pin_order = streamed_weights;
  std::sort(pin_order.begin(), pin_order.end(), [&](int a, int b) {
    const bool a_start = meta[size_t(a)].first_use_step >= 0 && meta[size_t(a)].first_use_step < startup_cutoff;
    const bool b_start = meta[size_t(b)].first_use_step >= 0 && meta[size_t(b)].first_use_step < startup_cutoff;
    if (a_start != b_start) return a_start > b_start;
    if (meta[size_t(a)].pull_count != meta[size_t(b)].pull_count)
      return meta[size_t(a)].pull_count > meta[size_t(b)].pull_count;
    if (meta[size_t(a)].bytes != meta[size_t(b)].bytes) return meta[size_t(a)].bytes > meta[size_t(b)].bytes;
    if (meta[size_t(a)].first_use_step != meta[size_t(b)].first_use_step)
      return meta[size_t(a)].first_use_step < meta[size_t(b)].first_use_step;
    return a < b;
  });

  EvaluatedPlan best;
  bool have_best = false;
  for (uint64_t max_pageable_piece : distinct_sizes) {
    const uint64_t ring_bytes = uint64_t(pull_ahead + 1) * max_pageable_piece;
    uint64_t forced_pinned = 0;
    for (int id : streamed_weights) {
      if (m.objects[size_t(id)].bytes > max_pageable_piece) forced_pinned += m.objects[size_t(id)].bytes;
    }
    if (fixed_pinned + ring_bytes + forced_pinned > input.budgets.pinned_bytes) continue;

    uint64_t room = input.budgets.pinned_bytes - fixed_pinned - ring_bytes - forced_pinned;
    WalkPlan cand_wp = wp;
    cand_wp.host_pageable.assign(m.objects.size(), 0);
    // Mark all <= max_pageable_piece as pageable first, then promote in pin_order while room allows.
    for (int id : streamed_weights) {
      if (m.objects[size_t(id)].bytes <= max_pageable_piece) cand_wp.host_pageable[size_t(id)] = 1;
    }
    for (int id : pin_order) {
      const uint64_t b = m.objects[size_t(id)].bytes;
      if (b > max_pageable_piece) continue;  // already pinned
      if (b <= room) {
        cand_wp.host_pageable[size_t(id)] = 0;
        room -= b;
      }
    }
    EvaluatedPlan ev = eval_wp(cand_wp);
    if (!ev.wr.valid) continue;
    // Guard against any minor peak shift when pinned weights interact with transient row_results:
    // if host_peak_bytes still exceeds pinned_bytes, demote lowest-priority pinned streamed weights to pageable.
    if (ev.wr.host_peak_bytes > input.budgets.pinned_bytes) {
      for (auto it = pin_order.rbegin(); it != pin_order.rend() && ev.wr.host_peak_bytes > input.budgets.pinned_bytes;
           ++it) {
        const int id = *it;
        if (cand_wp.host_pageable[size_t(id)] == 0 && m.objects[size_t(id)].bytes <= max_pageable_piece) {
          cand_wp.host_pageable[size_t(id)] = 1;
          ev = eval_wp(cand_wp);
        }
      }
    }
    if (ev.wr.host_peak_bytes <= input.budgets.pinned_bytes) {
      if (!have_best || better_plan(ev.timing, ev.wr, best.timing, best.wr)) {
        best = std::move(ev);
        have_best = true;
      }
    }
  }

  if (have_best) return best;

  // Even making all streamed weights pageable didn't fit pinned_bytes: return the all-pageable walk so callers see
  // the exact shortfall.
  WalkPlan all_pg = wp;
  for (int id : streamed_weights) all_pg.host_pageable[size_t(id)] = 1;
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

  // Largest fixed_rows measured for Varies::context_length series (e.g., 16384 when pricing 32768 rows):
  // causal/windowed attention work over [ctx_pos, ctx_pos + R) is additive across sub-chunks of size <= max_ctx_rows.
  int max_ctx_rows = 0;
  for (const auto& ls : ts.index()) {
    if (ls.varies == MeasurementSeries::Varies::context_length && !ls.healthy_indices.empty()) {
      max_ctx_rows = std::max(max_ctx_rows, ls.fixed_rows);
    }
  }

  PrefillStepSpeeds res;
  res.pcie_h2d_bytes_per_ms = kProbeBytes / h2d.ms;
  res.pcie_d2h_bytes_per_ms = kProbeBytes / d2h.ms;
  res.stage_bytes_per_ms = stage_bytes_per_ms;
  res.vmm = vmm;
  res.step_compute_ms.assign(manifest.steps.size(), 0.0);

  for (size_t s = 0; s < manifest.steps.size(); ++s) {
    const auto& st = manifest.steps[s];
    const int rows = std::max(st.rows, 1);
    const int ctx_pos = st.slice * rows;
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
      if (!sb.ok && max_ctx_rows > 0 && q_rows > max_ctx_rows) {
        // Additive causal/windowed split across measured fixed_rows sub-chunks using only SpeedTable measurements.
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
            if (!sub_sb.ok) {
              split_ok = false;
            } else {
              split_ms += sub_sb.ms;
              matched = true;
            }
            break;
          }
          if (!matched) split_ok = false;
          done += chunk_r;
        }
        if (split_ok) {
          step_ms += split_ms;
          continue;
        }
      }
      if (!sb.ok) {
        return fail("extract_prefill_step_speeds: step " + std::to_string(s) + " ('" + st.name + "') stage '" +
                    stage.stage_id + "' unmeasured: " + sb.missing);
      }
      step_ms += sb.ms;
    }
    res.step_compute_ms[s] = step_ms;
  }

  *out = std::move(res);
  return true;
}

PassTiming price_walk_pass(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk_result,
                           const PrefillStepSpeeds& speeds) {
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
      const double d = double(p.bytes) / r_stage;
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
    const double ms = double(total_b) / r_h2d;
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
      const double wb_ms = double(sw.d2h_after) / r_d2h;
      t_copy = std::max(t_copy, st.comp_end_ms) + wb_ms;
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
  out.total_ms = std::max({t_gpu, t_copy, t_stage});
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
  shape["order"] = plan.shape.order == ManifestOrder::layer_by_layer ? "layer_by_layer" : "pass_by_pass";
  if (plan.shape.order == ManifestOrder::layer_by_layer) {
    shape["sub_rows"] = plan.shape.sub_rows > 0 ? plan.shape.sub_rows : plan.shape.rows;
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

ResidencySolverResult solve_prefill_residency(const ResidencySolverInput& input) {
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

  const std::vector<ObjectMeta> meta = analyze_weight_objects(m, input.moves_off_device_in_other_phase);
  const std::vector<EquivalenceClass> classes = build_weight_classes(m, meta);

  // Lower bound on non-weight VRAM peak (workspace + lent objects) for branch-and-bound pruning.
  uint64_t max_ws_bytes = 0;
  for (const auto& st : m.steps) max_ws_bytes = std::max(max_ws_bytes, st.workspace_bytes());

  // Determine exact vs marginal-gain search from exact equivalence-class state count.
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
  wopt.stage_bw_bytes_per_ms = input.speeds.stage_bytes_per_ms;

  EvaluatedPlan global_best;
  bool have_global_best = false;
  std::string last_infeasible_reason;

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
        auto dfs = [&](auto& self, size_t idx, uint64_t cur_res_bytes) -> void {
          if (input.budgets.device_bytes > 0 && cur_res_bytes + max_ws_bytes > input.budgets.device_bytes) return;
          if (idx == classes.size()) {
            EvaluatedPlan ev =
                evaluate_residency(m, classes, meta, res_counts, pull_ahead, stage_ahead, input, wopt, &out.walks_evaluated);
            if (ev.feasible && (!have_depth_best || better_plan(ev.timing, ev.wr, depth_best.timing, depth_best.wr))) {
              depth_best = std::move(ev);
              have_depth_best = true;
            }
            return;
          }
          const int cnt = int(classes[idx].object_ids.size());
          for (int r = 0; r <= cnt; ++r) {
            res_counts[idx] = r;
            self(self, idx + 1, cur_res_bytes + uint64_t(r) * classes[idx].bytes);
          }
          res_counts[idx] = 0;
        };
        dfs(dfs, 0, 0);
      } else {
        // Stage B: Exact-evaluated Marginal-Gain Knapsack + Local 1-Swap Refinement.
        std::vector<int> res_counts(classes.size(), 0);
        EvaluatedPlan cur =
            evaluate_residency(m, classes, meta, res_counts, pull_ahead, stage_ahead, input, wopt, &out.walks_evaluated);
        if (!cur.wr.valid) {
          last_infeasible_reason = cur.wr.error ? cur.wr.error : "walk failed";
          continue;
        }

        // Check device-budget floor (streaming everything); if even streaming everything exceeds held VRAM, this
        // pull_ahead cannot fit unless making some peak-arena layer resident shrinks the arena.
        auto ram_ok_or_improved = [&](const EvaluatedPlan& cand, const EvaluatedPlan& base) {
          if (input.budgets.ram_bytes == 0) return true;
          const uint64_t c_ram = private_ram_of(cand.wr);
          const uint64_t b_ram = private_ram_of(base.wr);
          if (b_ram <= input.budgets.ram_bytes) return c_ram <= input.budgets.ram_bytes;
          return c_ram <= b_ram;
        };
        auto dev_fits = [&](const EvaluatedPlan& cand) {
          return input.budgets.device_bytes == 0 || cand.wr.arena_peak_bytes <= input.budgets.device_bytes;
        };
        auto pinned_fits = [&](const EvaluatedPlan& cand) {
          return input.budgets.pinned_bytes == 0 || cand.wr.host_peak_bytes <= input.budgets.pinned_bytes;
        };

        // Phase 1: Stall-Elimination Marginal-Gain Loop (directly minimizes total_ms).
        while (cur.timing.valid && cur.timing.exposed_transfer_total_ms > kMsEps) {
          int last_stalled_step = -1;
          for (const auto& st : cur.timing.steps) {
            if (st.exposed_transfer_ms > kMsEps) last_stalled_step = std::max(last_stalled_step, st.step_index);
          }
          if (last_stalled_step < 0) break;

          int best_g = -1;
          double best_density = -1.0;
          EvaluatedPlan best_cand;

          for (size_t g = 0; g < classes.size(); ++g) {
            if (res_counts[g] >= int(classes[g].object_ids.size())) continue;
            // Only classes that can feed a stalled step (pulled/staged at or before last_stalled_step).
            if (classes[g].first_use_step > last_stalled_step) continue;

            res_counts[g] += 1;
            EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, pull_ahead, stage_ahead, input, wopt,
                                                    &out.walks_evaluated);
            res_counts[g] -= 1;

            if (!cand.timing.valid || !dev_fits(cand) || !pinned_fits(cand) || !ram_ok_or_improved(cand, cur)) continue;
            const double dt = cur.timing.total_ms - cand.timing.total_ms;
            if (dt <= kMsEps) continue;
            const uint64_t dv =
                cand.wr.arena_peak_bytes > cur.wr.arena_peak_bytes ? (cand.wr.arena_peak_bytes - cur.wr.arena_peak_bytes) : 0;
            const double density = (dv == 0) ? (1e30 + dt) : (dt / double(dv));
            if (density > best_density + 1e-18 ||
                (std::abs(density - best_density) <= 1e-18 && best_g >= 0 &&
                 better_plan(cand.timing, cand.wr, best_cand.timing, best_cand.wr))) {
              best_density = density;
              best_g = int(g);
              best_cand = std::move(cand);
            }
          }

          if (best_g < 0) break;
          res_counts[size_t(best_g)] += 1;
          cur = std::move(best_cand);
        }

        // Phase 2: Value-Density Packing for RAM feasibility and minimum bus/staging traffic within device_bytes.
        // Repeatedly pick the highest-density remaining class until no remaining object fits.
        for (;;) {
          const bool need_ram_repair =
              (input.budgets.ram_bytes > 0 && private_ram_of(cur.wr) > input.budgets.ram_bytes);
          std::vector<size_t> order;
          for (size_t g = 0; g < classes.size(); ++g) {
            if (res_counts[g] < int(classes[g].object_ids.size())) order.push_back(g);
          }
          if (order.empty()) break;

          auto is_class_pageable = [&](size_t g) {
            const int id = classes[g].object_ids[size_t(res_counts[g])];
            return size_t(id) < cur.wp.host_pageable.size() && cur.wp.host_pageable[size_t(id)] != 0;
          };

          std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto& ca = classes[a];
            const auto& cb = classes[b];
            const bool a_saves_ram = !ca.moves_off_other_phase;
            const bool b_saves_ram = !cb.moves_off_other_phase;
            if (need_ram_repair && a_saves_ram != b_saves_ram) return a_saves_ram > b_saves_ram;
            // Primary physical density: H2D bytes eliminated per resident byte == pull_count.
            if (ca.pull_count != cb.pull_count) return ca.pull_count > cb.pull_count;
            // Secondary: eliminating a pageable object saves both H2D and CPU staging traffic.
            const bool a_pg = is_class_pageable(a);
            const bool b_pg = is_class_pageable(b);
            if (a_pg != b_pg) return a_pg > b_pg;
            // Tertiary: objects not moved off GPU by another phase eliminate their host copy completely.
            if (a_saves_ram != b_saves_ram) return a_saves_ram > b_saves_ram;
            if (ca.first_use_step != cb.first_use_step) return ca.first_use_step < cb.first_use_step;
            return ca.object_ids.front() < cb.object_ids.front();
          });

          bool added_any = false;
          for (size_t g : order) {
            const int rem = int(classes[g].object_ids.size()) - res_counts[g];
            if (rem <= 0) continue;

            // Quick lower bound: if we have a device budget and even adding 1 object with maximum possible arena
            // shrinkage (if this object's class size exceeds spare + arena_bytes) can't fit, skip.
            auto try_add = [&](int k, EvaluatedPlan* ev_out) -> bool {
              res_counts[g] += k;
              EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, pull_ahead, stage_ahead, input,
                                                      wopt, &out.walks_evaluated);
              res_counts[g] -= k;
              if (!cand.timing.valid || !dev_fits(cand) || !pinned_fits(cand)) return false;
              if (!ram_ok_or_improved(cand, cur)) return false;
              if (cand.timing.total_ms > cur.timing.total_ms + kMsEps) return false;
              *ev_out = std::move(cand);
              return true;
            };

            // First try taking the whole remaining class (catches full-layer stream-arena shrinkage).
            EvaluatedPlan cand_all;
            if (try_add(rem, &cand_all)) {
              res_counts[g] += rem;
              cur = std::move(cand_all);
              added_any = true;
              break;
            }
            if (rem == 1) continue;

            // Binary search the largest k in [1, rem - 1] that fits.
            EvaluatedPlan cand_one;
            if (!try_add(1, &cand_one)) continue;
            int lo = 1, hi = rem - 1;
            EvaluatedPlan best_k = std::move(cand_one);
            while (lo < hi) {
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
            added_any = true;
            break;
          }
          if (!added_any) break;
        }

        // Phase 3: Local 1-Swap Refinement at the VRAM boundary.
        // Only tests non-dominated swaps (when stalled, or when in_g has strictly higher pull_count or strictly
        // smaller byte size / better host-copy elimination than out_g) to keep runtime sub-second.
        bool improved_swap = true;
        int swap_rounds = 0;
        while (improved_swap && swap_rounds < 4) {
          improved_swap = false;
          ++swap_rounds;
          const bool stalled = cur.timing.exposed_transfer_total_ms > kMsEps;
          for (size_t out_g = 0; out_g < classes.size() && !improved_swap; ++out_g) {
            if (res_counts[out_g] <= 0) continue;
            for (size_t in_g = 0; in_g < classes.size(); ++in_g) {
              if (in_g == out_g || res_counts[in_g] >= int(classes[in_g].object_ids.size())) continue;
              const bool better_density = classes[in_g].pull_count > classes[out_g].pull_count;
              const bool equal_density_better_ram =
                  (classes[in_g].pull_count == classes[out_g].pull_count) &&
                  (!classes[in_g].moves_off_other_phase && classes[out_g].moves_off_other_phase);
              if (!stalled && !better_density && !equal_density_better_ram) continue;
              res_counts[out_g] -= 1;
              res_counts[in_g] += 1;
              EvaluatedPlan cand = evaluate_residency(m, classes, meta, res_counts, pull_ahead, stage_ahead, input,
                                                      wopt, &out.walks_evaluated);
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

        if (cur.feasible) {
          depth_best = std::move(cur);
          have_depth_best = true;
        } else {
          std::ostringstream ss;
          ss << "pull_ahead=" << pull_ahead << " stage_ahead=" << stage_ahead << " infeasible: held_vram="
             << cur.wr.arena_peak_bytes << "/" << input.budgets.device_bytes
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
    return fail("solve_prefill_residency: no feasible plan fits the budgets (" + last_infeasible_reason + ")");
  }

  out.ok = true;
  out.search_method = use_exact ? "exact_branch_and_bound" : "marginal_gain_knapsack";
  out.walk_plan = std::move(global_best.wp);
  out.walk_result = std::move(global_best.wr);
  out.timing = std::move(global_best.timing);
  out.held_vram_bytes = out.walk_result.arena_peak_bytes;
  out.pinned_peak_bytes = out.walk_result.host_peak_bytes;
  out.private_host_ram_bytes = private_ram_of(out.walk_result);

  for (const auto& o : m.objects) {
    if (!is_weight_object_kind(o.kind) || o.bytes == 0) continue;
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

  out.hand_plan = build_hand_plan_from_walk(m, out.walk_plan, out.walk_result, input);
  std::ostringstream desc;
  desc << "Solved by " << out.search_method << ": held VRAM "
       << (double(out.held_vram_bytes) / double(1ull << 20)) << " MiB, pinned peak "
       << (double(out.pinned_peak_bytes) / double(1ull << 20)) << " MiB, private host RAM "
       << (double(out.private_host_ram_bytes) / double(1ull << 20)) << " MiB, priced prefill "
       << out.timing.total_ms << " ms";
  out.plan_json = format_hand_plan_json(out.hand_plan, desc.str());
  return out;
}

}  // namespace flyx::plan
