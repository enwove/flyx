// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/plan_shadow.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <map>

#include "core/interfaces/atomic_file.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/memory_table.h"
#include "core/plan/candidate_source.h"
#include "core/plan/choose.h"
#include "core/plan/layer_inputs.h"
#include "core/plan/plan_prices.h"
#include "core/plan/residency_fitter.h"
#include "flyx/kv_storage.h"
#include "nlohmann/json.hpp"

namespace flyx {
struct PlanShadowTableAccess {
  static std::optional<plan::MemoryTable::MainModelMemory> split_load_estimate(const flyx_load_estimate& est) {
    return plan::MemoryTable::split_load_estimate(est, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
  }
  static std::optional<std::string> check_entries(const std::vector<plan::MemoryEntry>& entries) {
    return plan::MemoryTable::check_entries(entries);
  }
};

namespace {

bool seq_layout_equal(const flyx_seq_layout& a, const flyx_seq_layout& b) {
  return a.max_ctx == b.max_ctx && a.device_positions == b.device_positions && a.method == b.method &&
         a.method_arg == b.method_arg && a.copy_host == b.copy_host && a.strata_from == b.strata_from;
}

bool observed_entries_valid_for(const ShadowSnapshot& snap) {
  if (!snap.observed_entries.has_value() || snap.observed_entries->empty()) return false;
  if (snap.observed_generation.has_value() && *snap.observed_generation != snap.generation) return false;
  if (snap.observed_layout.has_value() &&
      (!snap.seq_layout.has_value() || !seq_layout_equal(*snap.observed_layout, *snap.seq_layout))) {
    return false;
  }
  return PlanShadowTableAccess::check_entries(*snap.observed_entries) == std::nullopt;
}

ShadowSnapshot::PlacementSource classify_placement_source(const ShadowSnapshot& snap) {
  if (observed_entries_valid_for(snap)) {
    return ShadowSnapshot::PlacementSource::observed;
  }
  if (snap.load_estimate.has_value()) {
    return ShadowSnapshot::PlacementSource::estimated;
  }
  return ShadowSnapshot::PlacementSource::unknown;
}

const char* placement_source_name(ShadowSnapshot::PlacementSource src) {
  switch (src) {
    case ShadowSnapshot::PlacementSource::observed:
      return "observed";
    case ShadowSnapshot::PlacementSource::estimated:
      return "estimated";
    case ShadowSnapshot::PlacementSource::unknown:
      return "unknown";
  }
  return "unknown";
}

// The exact target bytes per position include indexed attention. Only ordinary global K/V scans that whole suffix.
uint64_t indexed_kv_position_bytes(const flyx_model_desc& model, bool kv_fp8) {
  std::vector<bool> seen(size_t(model.n_states), false);
  uint64_t bytes = 0;
  for (int i = 0; i < model.n_blocks; ++i) {
    const flyx_block& block = model.blocks[i];
    if (block.kind != FLYX_BLOCK_ATTN) continue;
    const flyx_attn_block& a = block.attn;
    if (!a.has_indexer || a.group_size <= 0 || a.token_budget <= 0 || a.kv < 0 || a.kv >= model.n_states ||
        seen[size_t(a.kv)])
      continue;
    seen[size_t(a.kv)] = true;
    const flyx_state& st = model.states[a.kv];
    if (st.kind != FLYX_STATE_KV || st.draft || st.window > 0) continue;
    const uint64_t head = uint64_t(st.head_dim);
    const uint64_t head_bytes = kv_fp8 && st.layers == 1 ? head + sizeof(float) : head * sizeof(uint16_t);
    bytes += 2 * uint64_t(st.layers) * uint64_t(st.n_kv) * head_bytes;
  }
  return bytes;
}

// The model's MoE visits a token (its plain round's MoE nodes: looped layers count each visit), the mean bytes of an
// expert over them, the cold experts' bytes at `resident` experts a layer, and the full-attention states.
plan::Shape shape_of_model(const interfaces::Model& model, double resident, const flyx_load_estimate& estimate,
                           const flyx_seq_layout& layout, bool kv_fp8) {
  plan::Shape s;
  const flyx_model_desc& d = model.desc();
  double experts = 0, cold = 0;
  for (const flyx_node& n : model.round_program(0, -1, false)) {
    if (n.block < 0 || n.block >= d.n_blocks || d.blocks[n.block].kind != FLYX_BLOCK_MOE) continue;
    const flyx_moe_block& f = d.blocks[n.block].moe;
    if (f.n_experts <= 0) continue;
    double bytes = 0;
    for (int w : {f.gate_up, f.down, f.gate_up < 0 ? f.gate : -1, f.gate_up < 0 ? f.up : -1})
      if (w >= 0 && w < d.n_weights && d.weights[w].t) bytes += double(d.weights[w].t->nbytes);
    ++s.moe_visits;
    s.topk = f.top_k;
    experts += bytes / f.n_experts;
    const double hot = resident >= 0 ? std::min<double>(resident, f.n_experts) : f.n_experts;
    cold += bytes * (f.n_experts - hot) / f.n_experts;
  }
  if (s.moe_visits) s.expert_bytes = experts / s.moe_visits;
  s.cold_set_bytes = cold;
  // Window caches are fixed-size device rings. Indexed layers and their indices are priced separately.
  for (int i = 0; i < d.n_states; ++i) {
    const flyx_state& st = d.states[i];
    if (st.kind == FLYX_STATE_KV && !st.draft && st.window == 0) s.states += std::max(1, st.layers);
  }
  if (layout.method != FLYX_KV_READ_ALL)
    s.copy_bytes = double(plan::copy_position_bytes(d, layout.method_arg ? layout.method_arg : 2));
  if (s.states > 0) {
    const uint64_t global = estimate.target_kv_bytes_per_position;
    const uint64_t indexed = indexed_kv_position_bytes(d, kv_fp8) + estimate.qsa_index_bytes_per_position;
    s.kv_bytes = double(global - std::min(global, indexed)) / s.states;
  }
  return s;
}

nlohmann::ordered_json forecast_json(const plan::Forecast& f) {
  const plan::Candidate& c = f.plan;
  nlohmann::ordered_json j{{"plan", plan::candidate_name(c)},
                           {"candidate",
                            {{"prefill", c.prefill_path}, {"decode", c.decode_path}, {"rounds", c.rounds},
                             {"gpu_order", c.gpu_order}, {"pass_rows", c.pass_rows}, {"drafter", c.drafter},
                             {"drafter_freed", c.drafter_freed}, {"lent_scratch", c.borrowed_scratch}}},
                           {"feasible", f.feasible}};
  if (!f.why.empty()) j["why"] = f.why;
  j["layout"] = {{"fits", f.layout.fits},       {"capacity", f.layout.ctx},
                 {"device_positions", f.layout.device_positions},
                 {"strata_from", f.layout.strata_from}, {"hosted_copies", f.layout.hosted},
                 {"copies", f.layout.copies},   {"room_delta", f.layout.room_delta}};
  j["layout"]["qsa_round_bytes"] = f.layout.qsa_round_bytes;
  j["layout"]["qsa_prompt_bytes"] = f.layout.qsa_prompt_bytes;
  j["layout"]["qsa_sink"] = f.layout.qsa_sink;
  if (f.layout.exact_host_row_bytes) j["layout"]["exact_host_row_bytes"] = *f.layout.exact_host_row_bytes;
  if (f.layout.hosted_copy_row_bytes) j["layout"]["hosted_copy_row_bytes"] = *f.layout.hosted_copy_row_bytes;
  if (c.borrowed_scratch) j["hypothetical"] = true;
  if (f.layout.refused) j["layout"]["refused"] = true;
  if (!f.feasible) return j;
  j["round_ms"] = f.round_ms;
  j["ms_per_token"] = f.ms_per_token;
  j["prefill_ms"] = f.prefill_ms;
  j["switch_ms"] = f.switch_ms;
  j["decode_ms"] = f.decode_ms;
  j["whole_ms"] = f.whole_ms;
  j["parts_ms"] = {{"gpu", f.gpu_ms}, {"cold", f.cold_ms}, {"scan", f.scan_ms}, {"exact", f.exact_ms},
                   {"fixed", f.fixed_ms}};
  return j;
}


const char* compared_with_name(plan::MeasuredTimeDiff::ComparedWith w) {
  switch (w) {
    case plan::MeasuredTimeDiff::ComparedWith::formula: return "formula";
    case plan::MeasuredTimeDiff::ComparedWith::narrower_pass: return "narrower_pass";
    case plan::MeasuredTimeDiff::ComparedWith::combined_steps: return "combined_steps";
  }
  return "formula";
}

nlohmann::ordered_json measured_time_diff_json(const plan::MeasuredTimeDiff& d) {
  nlohmann::ordered_json j{{"compared_with", compared_with_name(d.compared_with)},
                           {"scope", d.scope},
                           {"stage_id", d.stage_id},
                           {"measured_ms", d.measured_ms},
                           {"ratio", d.ratio},
                           {"spread_ms", d.spread_ms},
                           {"sample_count", d.sample_count},
                           {"has_enough_samples", d.has_enough_samples}};
  if (d.compared_with == plan::MeasuredTimeDiff::ComparedWith::narrower_pass) {
    j["narrower_rows"] = d.narrower_rows;
    j["wider_rows"] = d.wider_rows;
    j["narrower_ms_per_row"] = d.narrower_ms_per_row;
    j["wider_ms_per_row"] = d.wider_ms_per_row;
    if (d.wider_work > 0) {
      j["narrower_work"] = d.narrower_work;
      j["wider_work"] = d.wider_work;
    }
  } else if (d.compared_with == plan::MeasuredTimeDiff::ComparedWith::combined_steps) {
    j["scheduled_ms"] = d.formula_ms;
  } else {
    j["formula_ms"] = d.formula_ms;
  }
  j["candidate_id"] = d.candidate_id;
  j["pass_pos"] = d.pass_pos ? nlohmann::ordered_json(*d.pass_pos) : nlohmann::ordered_json(nullptr);
  return j;
}

const char* access_path(int path) {
  // The Multi-GPU RFC's AccessPath names per owner: the mapped path and the hybrid read the GPU's bits over the link
  // (the hybrid an attribute of it); the CPU path computes them.
  return path == plan::kCpuPath ? "cpu_compute" : path == plan::kNoPath ? "resident" : "sm_mapped";
}
}  // namespace

plan::Layout PlanShadow::priced_layout(const flyx_seq_layout& l, const flyx_seq_size& size, int64_t room_delta) const {
  plan::Layout out;
  out.fits = true;
  out.ctx = l.max_ctx;
  out.device_positions = std::min(size.device_positions, l.max_ctx);
  out.copies = size.copies;
  out.hosted = l.method == FLYX_KV_READ_ALL || l.device_positions == INT32_MAX ? 0 : std::min(l.copy_host, size.copies);
  out.strata_from = size.strata_from;
  out.room_delta = room_delta;
  out.qsa_round_bytes = size.qsa_round_bytes;
  out.qsa_prompt_bytes = size.qsa_prompt_bytes;
  out.qsa_sink = out.qsa_round_bytes || out.qsa_prompt_bytes ? qsa_sink_ : 0;
  out.exact_host_row_bytes = exact_host_row_bytes_;
  const int copies = int(tiered_caches_.size());
  if (out.hosted > 0 && copies == size.copies) {
    uint64_t bytes = 0;
    const int bits = l.method_arg ? l.method_arg : 2;
    for (int i = 0; i < copies; ++i) {
      // CUDA's tuned edge placements apply only to equal-sized copies, so they give the same total.
      if (!kv_storage::hosted_copy_at(i, copies, out.hosted)) continue;
      const KvCache& k = tiered_caches_[size_t(i)];
      const int words = kv_storage::hosted_copy_words(plan::copy_words(k.head_dim, bits), k.head_dim, bits,
                                                     compact_hosted_copies_);
      bytes += 2 * uint64_t(k.heads) * (uint64_t(words) * sizeof(uint32_t) + 2 * sizeof(uint16_t));
    }
    out.hosted_copy_row_bytes = bytes;
  }
  return out;
}

bool PlanShadow::init(const LoadState& s) {
  active_ = false;
  verbose_ = s.verbose;
  live_ = s.live && s.api && s.api->plan_apply;
  if (!s.api || !s.api->plan_facts || !s.api->seq_size || !s.bm || !s.model || !s.budget || !s.estimate) return false;
  flyx_plan_facts f{};
  if (s.api->plan_facts(s.bm, &f) != 0 || !f.choice || f.path <= plan::kNoPath) return false;

  flyx_load_estimate loaded{};
  const std::string loaded_opt = std::string("expert_path=") + plan::cold_path_name(f.path);
  if (!s.estimate(loaded_opt, false, &loaded)) return false;
  const double resident = s.resident_experts >= 0 ? double(s.resident_experts) : f.resident;
  in_.shape = shape_of_model(*s.model, resident, loaded, s.budget->layout, s.kv_fp8);
  const auto& desc = s.model->desc();
  std::vector<bool> indexed(size_t(desc.n_states), false);
  int sink = INT32_MAX;
  for (int i = 0; i < desc.n_blocks; ++i) {
    const flyx_block& block = desc.blocks[i];
    if (block.kind != FLYX_BLOCK_ATTN) continue;
    const flyx_attn_block& a = block.attn;
    if (!a.has_indexer || a.kv < 0 || a.kv >= desc.n_states) continue;
    indexed[size_t(a.kv)] = true;
    if (a.group_size > 0 && a.token_budget >= a.group_size)
      sink = std::min(sink, kv_storage::qsa_sink(a.group_size, a.token_budget / a.group_size));
  }
  qsa_sink_ = sink < INT32_MAX ? sink : 0;
  compact_hosted_copies_ = s.compact_hosted_copies;
  tiered_caches_.clear();
  exact_host_row_bytes_.reset();
  if (s.cuda_storage) {
    std::map<uint64_t, int> row_counts;
    std::vector<uint64_t> rows(size_t(desc.n_states), 0);
    for (int i = 0; i < desc.n_states; ++i) {
      const flyx_state& st = desc.states[i];
      if (st.kind == FLYX_STATE_KV && kv_storage::tier_candidate(st.layers, st.draft, st.window, indexed[size_t(i)])) {
        rows[size_t(i)] = kv_storage::row_bytes(st.n_kv, st.head_dim, s.kv_fp8);
        ++row_counts[rows[size_t(i)]];
      }
    }
    exact_host_row_bytes_ = 0;
    for (int i = 0; i < desc.n_states; ++i) {
      const uint64_t row = rows[size_t(i)];
      if (row == 0 || row_counts[row] < 2) continue;
      const flyx_state& st = desc.states[i];
      tiered_caches_.push_back({st.n_kv, st.head_dim});
      *exact_host_row_bytes_ += 2 * (row + (s.kv_fp8 ? uint64_t(st.n_kv) * sizeof(float) : 0));
    }
  }
  in_.rates.link = f.link;
  in_.rates.mapped = f.n_ddr > 0 ? f.ddr[0].gpu_read : 0;
  in_.rates.cpu[0] = f.cpu_dot[0];
  in_.rates.cpu[1] = f.cpu_dot[1];
  for (int k = 0; k < 3; ++k) in_.rates.hybrid[k] = f.hybrid_dot[k];
  if (!s.calibration_file.empty()) {
    plan::Calibration c;
    if (!plan::read_calibration_file(s.calibration_file, &c))
      log::warn("flyx: plan calibration %s: not a calibration file; the chooser predicts from the rates alone",
                s.calibration_file.c_str());
    else if (c.machine && c.machine != f.machine)
      log::warn("flyx: plan calibration %s was measured on another machine (%016llx, this one %016llx); not used",
                s.calibration_file.c_str(), static_cast<unsigned long long>(c.machine),
                static_cast<unsigned long long>(f.machine));
    else
      in_.calib = c;
  }
  in_.loaded_path = f.path;
  in_.loaded_rounds = f.rounds;
  // The order a candidate names: the CPU path's, or on the hybrid its whole pairs (the mode of the rounds the load's
  // plan runs: wide ones beside a drafter); none on mapped.
  in_.loaded_gpu_order = f.path == plan::kCpuPath ? f.cpu_gpu_order != 0
                         : f.path == plan::kHybrid && (s.has_drafter ? f.hybrid_mode_wide : f.hybrid_mode) == 2;
  if (s.api->plan_apply) {
    flyx_cold_state cs{};
    if (s.api->plan_apply(s.bm, nullptr, &cs) == 0) in_.loaded_hybrid_modes = cs.hybrid_modes;
  }
  in_.loaded_pass_rows = s.prefill_chunk;
  in_.loaded_drafter = s.has_drafter;

  // The candidates: the three paths (the CPU path in either order where its rates say it runs), the rounds the
  // hybrid pairs with, the drafter drafting or not (and plain decoding on the drafter-free layout), passes of the
  // load's rows or wider, and the prompt on one path with decode on the other.
  std::vector<int> pass_rows{s.prefill_chunk};
  for (int r : {1024, 2048, 4096}) {
    const int aligned = std::max(s.prefill_align, r / std::max(1, s.prefill_align) * std::max(1, s.prefill_align));
    if (aligned <= s.max_ctx && std::find(pass_rows.begin(), pass_rows.end(), aligned) == pass_rows.end())
      pass_rows.push_back(aligned);
  }
  struct Decode {
    int path;
    bool gpu_order;
    int rounds;
  };
  std::vector<Decode> decodes{{plan::kMapped, false, f.rounds}, {plan::kCpuPath, false, f.rounds}};
  if (f.cpu_dot[1] > 0) decodes.push_back({plan::kCpuPath, true, f.rounds});
  for (int r = 0; r < 3; ++r) {
    if (r != f.rounds) decodes.push_back({plan::kMapped, false, r});
    if (f.hybrid_dot[r] > 0) decodes.push_back({plan::kHybrid, false, r});
  }
  // The hybrid's whole pairs (expert_hybrid=2) under the q8 rounds, where the CPU's GPU order has a rate.
  if (f.cpu_dot[1] > 0) decodes.push_back({plan::kHybrid, true, 2});
  std::vector<std::pair<bool, bool>> drafter_modes{{s.has_drafter, false}};  // (drafter, freed)
  if (s.has_drafter) drafter_modes.push_back({false, false}), drafter_modes.push_back({false, true});
  candidates_.clear();
  auto add = [&](const plan::Candidate& c) {
    if (std::find(candidates_.begin(), candidates_.end(), c) == candidates_.end()) candidates_.push_back(c);
  };
  for (const auto& d : decodes)
    for (const auto& [drafter, freed] : drafter_modes)
      for (int r : pass_rows)
        for (bool borrowed : {false, true}) {
          if (borrowed && r <= s.prefill_chunk) continue;
          for (int prefill : {d.path, int(plan::kMapped), int(plan::kCpuPath)}) {
            plan::Candidate c;
            c.prefill_path = prefill == plan::kHybrid ? plan::kMapped : prefill;
            c.decode_path = d.path;
            c.rounds = d.rounds;
            c.gpu_order = d.gpu_order;
            c.pass_rows = r;
            c.drafter = drafter;
            c.drafter_freed = freed;
            c.borrowed_scratch = borrowed;
            add(c);
          }
        }
  // The loaded plan first: the current placement.
  const plan::Candidate inc = plan::loaded_candidate(in_);
  candidates_.erase(std::remove(candidates_.begin(), candidates_.end(), inc), candidates_.end());
  candidates_.insert(candidates_.begin(), inc);
  current_ = applied_ = 0;

  // Each candidate's layout: the session account() would place on its room.  The room moves by what its path's load
  // takes beside the loaded path's (weights and the runtime a session needs, from the load's own estimator), by the
  // drafter's memory where it is given back, and by a wider prompt pass's workspace where the load keeps it.  A
  // per-phase plan keeps the layout its request starts on (the prompt's path): a prompt-end switch changes only the
  // cold-expert path, never D, S or the hosted copies (the Multi-GPU review's first guardrail).
  const plan::Budget& b = *s.budget;
  const uint64_t workspace = b.workspace.bytes();
  workspace_ = workspace;
  chunk_ = s.prefill_chunk;
  {  // a prompt row's MoE buffers for every pair: gate and up's outputs (or down's), the activations, the routes
    const flyx_model_desc& d = s.model->desc();
    for (int i = 0; i < d.n_blocks; ++i)
      if (d.blocks[i].kind == FLYX_BLOCK_MOE) {
        const flyx_moe_block& f = d.blocks[i].moe;
        moe_row_bytes_ = std::max(moe_row_bytes_, 4.0 * f.top_k * (std::max(2.0 * f.inter, double(f.hidden)) + f.inter) +
                                                      8.0 * f.top_k + 8.0 * f.hidden);
      }
  }
  struct Key {
    int path;
    bool freed;
    int rows;
    bool operator==(const Key&) const = default;
  };
  auto placement_path = [](int path) { return path == plan::kHybrid ? int(plan::kMapped) : path; };
  std::array<int, 4> reload_switches{FLYX_STRATA_ADVISE, FLYX_STRATA_ADVISE, FLYX_STRATA_ADVISE, FLYX_STRATA_ADVISE};
  if (s.auto_switch_room) {
    for (int path : {int(plan::kMapped), int(plan::kCpuPath)}) {
      if (path == placement_path(f.path)) continue;
      flyx_load_estimate target{};
      if (s.estimate(std::string("expert_path=") + plan::cold_path_name(path), true, &target))
        reload_switches[size_t(path)] = plan::auto_kv_switch(target, *s.auto_switch_room);
    }
  }
  using Placement = std::pair<flyx_seq_layout, plan::Layout>;
  std::vector<std::pair<Key, Placement>> cache;
  auto layout_of = [&](const Key& k) -> Placement {
    for (const auto& [key, l] : cache)
      if (key == k) return l;
    auto [sl, l] = Placement{};
    flyx_load_estimate e{};
    const std::string opt = std::string("expert_path=") + plan::cold_path_name(k.path);
    if (s.estimate(opt, k.freed, &e)) {
      const int64_t held_loaded = int64_t(loaded.weights_bytes + loaded.min_runtime_bytes);
      const int64_t held = int64_t(e.weights_bytes + e.min_runtime_bytes);
      int64_t ws = 0;
      if (k.rows > s.prefill_chunk && s.prefill_chunk > 0)
        ws = int64_t(double(workspace) * (double(k.rows) / s.prefill_chunk - 1.0));
      else if (k.rows < s.prefill_chunk && s.prefill_chunk > 0)
        ws = -int64_t(double(workspace) * (1.0 - double(k.rows) / s.prefill_chunk));
      l.room_delta = held_loaded - held - ws;
      const int64_t room = std::max<int64_t>(0, int64_t(b.sessions_room) + l.room_delta);
      flyx_seq_size sz{};
      const int reload = reload_switches[size_t(k.path)];
      const int from = reload == FLYX_STRATA_ADVISE ? b.layout.strata_from : reload == 0 ? FLYX_STRATA_AT_ZERO
                                                                                      : reload;
      plan::Budget probe;
      probe.layout = b.layout;
      probe.host_pageable_budget = b.host_pageable_budget;
      const bool override_pin = s.loaded_switch_pinned && reload >= 0;
      if (override_pin) probe.layout.method = reload >= b.layout.max_ctx ? FLYX_KV_READ_ALL : FLYX_KV_STRATA;
      if (plan::place_in_room(s.api, s.bm, s.tiers, probe, uint64_t(room), b.host_budget, &sl, &sz,
                              b.layout.max_ctx, from, b.host_pageable_budget)) {
        // A fitted switch pinned at open outranks AUTO layouts on this model. Size the reload with the requested
        // copy presence and keep its estimated switch in the forecast.
        if (override_pin) sz.strata_from = std::min(reload, sl.max_ctx);
        l = priced_layout(sl, sz, l.room_delta);
      }
    }
    cache.push_back({k, {sl, l}});
    return {sl, l};
  };
  layouts_.clear();
  placements_.clear();
  flyx_seq_size loaded_size{};
  if (s.api->seq_size(s.bm, &b.layout, &loaded_size) != 0) return false;
  layouts_.push_back(priced_layout(b.layout, loaded_size));
  placements_.push_back(b.layout);
  for (size_t i = 1; i < candidates_.size(); ++i) {
    const plan::Candidate& c = candidates_[i];
    const auto [sl, l] = layout_of({placement_path(c.prefill_path), c.drafter_freed,
                                   c.borrowed_scratch ? s.prefill_chunk : c.pass_rows});
    placements_.push_back(sl);
    layouts_.push_back(l);
    layouts_.back().refused =
        s.cpu_split_refused && c.drafter && (c.decode_path == plan::kCpuPath || c.prefill_path == plan::kCpuPath);
  }
  active_ = !candidates_.empty() && layouts_[0].fits;
  if (active_ && s.verbose) log::info("flyx: plan chooser (shadow): %s", layouts_text().c_str());
  return active_;
}

void PlanShadow::set_shadow_snapshot(ShadowSnapshot snap) {
  std::lock_guard lock(mu_);
  // Monotonic: never roll the shadow generation backwards after a bump. A
  // delayed snapshot from before the current generation is ignored, never
  // installed over newer state.
  if (snap.generation < shadow_version_) return;
  snap.open_options.options = nullptr;
  if (snap.observed_entries.has_value()) {
    if (!snap.observed_generation.has_value()) snap.observed_generation = snap.generation;
    if (!snap.observed_layout.has_value() && snap.seq_layout.has_value()) snap.observed_layout = *snap.seq_layout;
  }
  snap.placement_source = classify_placement_source(snap);
  shadow_snapshot_ = std::move(snap);
  shadow_version_ = shadow_snapshot_.generation;
}

uint64_t PlanShadow::shadow_version() const {
  std::lock_guard lock(mu_);
  return shadow_version_;
}

void PlanShadow::advance_shadow_version(bool invalidate_placement) {
  std::lock_guard lock(mu_);
  ++shadow_version_;
  if (invalidate_placement) shadow_snapshot_.valid = false;
}

void PlanShadow::run_before_saving_for_test(std::function<void()> hook) {
  std::lock_guard lock(mu_);
  before_publish_hook_ = std::move(hook);
}

ShadowSnapshot capture_live_shadow_snapshot(
    const ShadowSnapshot& base, const flyx_backend_api* api, flyx_bmodel* bm, const flyx_seq_layout& layout,
    int live_experts_override, int live_rows_per_pass, uint64_t live_workspace_bytes,
    const flyx_plan_facts* known_facts, std::optional<double> link_rate_override,
    const std::function<uint64_t()>& read_generation) {
  ShadowSnapshot out;
  const uint64_t gen_before = read_generation();
  out.generation = gen_before;
  out.valid = base.valid;
  out.gpu_layers = base.gpu_layers;
  out.gpu_experts_per_layer = live_experts_override >= 0 ? live_experts_override : base.gpu_experts_per_layer;
  out.rows_per_pass = live_rows_per_pass > 0 ? live_rows_per_pass : base.rows_per_pass;
  out.order = base.order;
  out.cold_path = base.cold_path;
  out.open_options = base.open_options;
  out.open_options.options = nullptr;
  out.open_options_text = base.open_options_text;
  out.host_reserved = base.host_reserved;
  out.ram_reserve = base.ram_reserve;
  out.host_keep_profile = base.host_keep_profile;
  out.model = base.model;
  out.layer_host_kv_copy_bytes_per_pos = base.layer_host_kv_copy_bytes_per_pos;
  out.compact_hosted_copies = base.compact_hosted_copies;
  out.has_full_width_sample = base.has_full_width_sample;
  {
    const bool same_generation =
        base.observed_generation.has_value() ? (*base.observed_generation == gen_before) : (base.generation == gen_before);
    const bool same_layout =
        base.observed_layout.has_value() ? seq_layout_equal(*base.observed_layout, layout)
                                         : (base.seq_layout.has_value() && seq_layout_equal(*base.seq_layout, layout));
    const bool same_experts = live_experts_override < 0 || live_experts_override == base.gpu_experts_per_layer;
    if (base.observed_entries.has_value() && same_generation && same_layout && same_experts) {
      out.observed_entries = base.observed_entries;
      out.observed_generation = gen_before;
      out.observed_layout = layout;
    }
  }
  // Single-capture live inputs, each at most once.
  if (api && api->memory && bm) {
    flyx_memory_info m{};
    if (api->memory(bm, &m) == 0) out.memory = m;
  }
  {
    const os::HostMemory ram = os::host_memory();
    if (ram.total != 0) out.host_ram = ram;
  }
  if (api && api->host_pinned && bm) {
    uint64_t u = 0, c = 0;
    if (api->host_pinned(&u, &c) == 0) out.host_pinned = std::pair<uint64_t, uint64_t>{u, c};
  }
  // Producer-level pinned room (ABI 89): exact remaining bytes, finite zero
  // kept distinct from uncapped. Unknown stays unknown, never guessed.
  // The new hook wins where present; a failed new hook never falls back to
  // legacy host_pinned. Legacy applies only where the hook is absent
  // (ABI 88 backend or NULL hook).
  {
    const bool has_new_hook = flyx_backend_has_free_pinned_mem(api);
    if (has_new_hook) {
      uint64_t room = 0;
      if (api->free_pinned_ram_bytes(&room) == 0) out.free_pinned_ram_bytes = room;
      // rc != 0: leave nullopt (unknown, DO NOT fall back to legacy).
    } else if (out.host_pinned.has_value()) {
      const uint64_t u = out.host_pinned->first, c = out.host_pinned->second;
      if (c > 0) out.free_pinned_ram_bytes = (c > u ? c - u : 0);
      // cap == 0 or unavailable: leave nullopt (unknown), never guess uncapped.
    }
  }
  if (api && api->seq_size && bm) {
    flyx_seq_size sz{};
    if (api->seq_size(bm, &layout, &sz) == 0) {
      out.seq_size = sz;
      out.seq_layout = layout;
    }
  }
  if (api && api->estimate_load && out.model && out.memory.has_value()) {
    const flyx_open_options oo = out.resolved_open_options();
    flyx_load_estimate e{};
    if (api->estimate_load(&out.model->desc(), &oo, out.memory->free, out.memory->total, &e) == 0) {
      out.load_estimate = e;
    }
  }
  if (known_facts) {
    out.plan_facts = *known_facts;
  } else if (api && api->plan_facts && bm) {
    flyx_plan_facts f{};
    if (api->plan_facts(bm, &f) == 0) out.plan_facts = f;
  }
  if (link_rate_override.has_value() && *link_rate_override > 0) {
    out.pcie_bytes_per_ms = *link_rate_override;
  } else if (api && api->host_copy_rate && bm) {
    double r = 0;
    if (api->host_copy_rate(bm, &r) == 0 && r > 0) out.pcie_bytes_per_ms = r;
  }
  if (!out.pcie_bytes_per_ms.has_value() && out.plan_facts.has_value() && out.plan_facts->link > 0) {
    out.pcie_bytes_per_ms = double(out.plan_facts->link) / 1e3;
  }
  if (live_workspace_bytes > 0 && out.rows_per_pass > 0) {
    out.workspace_bytes = live_workspace_bytes;
  }
  for (const auto& pt : base.wall_timings) {
    if (pt.generation != gen_before) continue;
    out.wall_timings.push_back(pt);
  }
  const uint64_t gen_after = read_generation();
  out.valid = out.valid && (gen_after == gen_before) && out.gpu_layers >= 0 && out.gpu_experts_per_layer >= 0 &&
              out.rows_per_pass > 0 && out.memory.has_value() && out.seq_size.has_value() &&
              out.load_estimate.has_value() && out.plan_facts.has_value();
  if (gen_after != gen_before) {
    out.valid = false;
    out.observed_entries.reset();
    out.observed_generation.reset();
    out.observed_layout.reset();
  }
  out.placement_source = classify_placement_source(out);
  out.generation = gen_before;
  return out;
}

// Strict binding of a QuoteRequest to the exact captured placement and layout.
bool request_matches_shadow_snapshot(const ShadowSnapshot& snap, const plan::QuoteRequest& req) {
  if (!snap.valid || !snap.seq_layout.has_value() || !snap.seq_size.has_value()) return false;
  // Captured shadow snapshot is post-open only: never quotes a pre-open move.
  if (req.pre_open) return false;
  // Bound to the single captured live stay.
  if (req.committed_sessions != 1) return false;
  if (req.gpu_layers != snap.gpu_layers) return false;
  if (req.gpu_experts_per_layer != snap.gpu_experts_per_layer) return false;
  if (req.rows_per_pass != snap.rows_per_pass) return false;
  if (req.order != snap.order) return false;
  if (req.cold_path != snap.cold_path) return false;
  if (req.borrow_target.has_value()) return false;
  const flyx_seq_layout& want = *snap.seq_layout;
  const flyx_seq_layout& got = req.layout;
  if (got.max_ctx != want.max_ctx || got.device_positions != want.device_positions ||
      got.method != want.method || got.method_arg != want.method_arg || got.copy_host != want.copy_host ||
      got.strata_from != want.strata_from)
    return false;
  const int expected_kv =
      (snap.seq_size->strata_from >= 0) ? snap.seq_size->strata_from : want.strata_from;
  if (req.kv_full_precision_rows != expected_kv) return false;
  // Never quotes a move from an absent or different source: the exact captured
  // current placement ID must match.
  {
    const std::string expected_id = plan::format_candidate_id(
        snap.gpu_layers, snap.gpu_experts_per_layer, snap.seq_size->device_positions, snap.seq_size->copies,
        expected_kv, snap.order, snap.cold_path, std::nullopt, snap.rows_per_pass);
    if (!req.current_candidate_id.has_value() || *req.current_candidate_id != expected_id) return false;
  }
  return true;
}

plan::MemorySizeCalculator shadow_memory_size_calculator(const ShadowSnapshot& snap) {
  plan::MemorySizeCalculator s;
  if (!snap.model) return s;
  const flyx_model_desc& d = snap.model->desc();
  int max_experts = 0, topk = 0, moe_blocks = 0;
  double expert_bytes_sum = 0.0;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind != FLYX_BLOCK_MOE) continue;
    const auto& f = b.moe;
    if (f.n_experts <= 0) continue;
    max_experts = std::max(max_experts, f.n_experts);
    if (moe_blocks == 0) topk = f.top_k;
    ++moe_blocks;
    double bytes = 0.0;
    for (int w : {f.gate_up, f.down, f.gate_up < 0 ? f.gate : -1, f.gate_up < 0 ? f.up : -1}) {
      if (w >= 0 && w < d.n_weights && d.weights[w].t) bytes += double(d.weights[w].t->nbytes);
    }
    if (f.n_experts > 0) expert_bytes_sum += bytes / double(f.n_experts);
  }
  if (moe_blocks > 0) {
    s.moe_visits = moe_blocks;
    s.topk = topk;
    s.experts = max_experts;
    s.expert_bytes = moe_blocks > 0 ? expert_bytes_sum / double(moe_blocks) : 0.0;
  }
  int kv_states = 0;
  for (int i = 0; i < d.n_states; ++i) {
    const flyx_state& st = d.states[i];
    if (st.kind == FLYX_STATE_KV && !st.draft && st.window == 0) ++kv_states;
  }
  s.states = kv_states;
  if (snap.load_estimate.has_value()) {
    s.kv_bytes = snap.load_estimate->target_kv_bytes_per_position;
    // Honest: pass through even when inconsistent; MemoryTable::shape_.valid()
    // refuses qsa_bytes > kv_bytes rather than silently zeroing it.
    s.qsa_bytes = snap.load_estimate->qsa_index_bytes_per_position;
    s.qsa_tile_rows = snap.load_estimate->qsa_tile_rows;
  }
  return s;
}

// Builds the single shared concrete MemoryTable::Backend serving every P6
// shadow caller (PlanShadow::end, Engine::plan_boundary) and the load-time
// adapter: all three quote through this exact same L2 boundary. Every
// callback returns frozen snapshot facts (zero redundant backend calls for
// snapshot-frozen common facts; at most the one host_copy_rate call the
// snapshot capture already made): resource_snapshot is captured once here,
// main_model_memory reconciles the aggregate load estimate through
// MemoryTable::split_load_estimate with zero non-target components so every
// byte is counted once (as target), seq_size/workspace/plan_facts return the
// frozen snapshot, qsa_pcie_traffic_counted_by is honestly estimate/estimate
// (the shadow holds no QSA measurement), move_bytes stays unknown (an
// identical current placement still quotes an explicit {0,0} move in
// quote_one), and only expert_cold_routes queries the live backend (it is
// candidate-width-parameterized, not a snapshot-frozen fact).
plan::MemoryTable::Backend make_shadow_memory_table_backend(const ShadowSnapshot& snap, const flyx_backend_api* api,
                                                             flyx_bmodel* bm) {
  plan::MemoryTable::Backend b;
  // Frozen machine room, captured once: free VRAM, split host budgets from the
  // producer-level pinned room (ABI 89), and the PCIe rate from the snapshot.
  const std::optional<plan::MemoryTable::AvailableMemory> frozen_room = [&]() {
    std::optional<plan::MemoryTable::AvailableMemory> none;
    if (!snap.memory.has_value() || !snap.host_ram.has_value() || snap.host_ram->total == 0) return none;
    plan::MemoryTable::AvailableMemory out;
    out.free_vram = snap.memory->free;
    const plan::ResidencyFitter::HostRoom rooms = plan::ResidencyFitter::host_rooms(
        *snap.host_ram, snap.host_reserved, snap.ram_reserve, snap.host_keep_profile);
    const std::optional<uint64_t> os_room =
        rooms.pinned == UINT64_MAX ? std::nullopt : std::optional<uint64_t>(rooms.pinned);
    // Producer tells finite zero apart from uncapped: unknown stays unknown
    // (nullopt), uncapped is capped by OS room, finite (including 0) is kept.
    if (!snap.free_pinned_ram_bytes.has_value()) {
      out.pinned_host_budget = std::nullopt;
    } else if (*snap.free_pinned_ram_bytes == UINT64_MAX) {
      out.pinned_host_budget = os_room.has_value() ? *os_room : uint64_t{UINT64_MAX};
    } else {
      out.pinned_host_budget =
          os_room.has_value() ? std::min(*snap.free_pinned_ram_bytes, *os_room) : *snap.free_pinned_ram_bytes;
    }
    out.pageable_host_budget =
        rooms.pageable == UINT64_MAX ? std::nullopt : std::optional<uint64_t>(rooms.pageable);
    out.total_host_budget = os_room;
    out.disk_staging_budget = std::nullopt;  // the shadow holds no disk staging quote
    out.resource_version = snap.generation;
    return std::optional<plan::MemoryTable::AvailableMemory>(out);
  }();
  b.resource_snapshot = [frozen_room]() -> std::optional<plan::MemoryTable::AvailableMemory> { return frozen_room; };
  auto seq_layout_equal = [](const flyx_seq_layout& a, const flyx_seq_layout& b) {
    return a.max_ctx == b.max_ctx && a.device_positions == b.device_positions && a.method == b.method &&
           a.method_arg == b.method_arg && a.copy_host == b.copy_host && a.strata_from == b.strata_from;
  };
  b.supported_candidates = [snap, seq_layout_equal](
                               const flyx_seq_layout& req_layout)
      -> std::optional<std::vector<plan::QuoteRequest>> {
    if (!snap.valid || snap.gpu_layers < 0 || snap.gpu_experts_per_layer < 0 || snap.rows_per_pass <= 0 ||
        !snap.seq_size.has_value() || !snap.seq_layout.has_value())
      return std::nullopt;
    if (!seq_layout_equal(req_layout, *snap.seq_layout)) return std::nullopt;
    return std::vector<plan::QuoteRequest>{
        make_shadow_quote_request(snap, snap.seq_layout->strata_from)};
  };
  b.main_model_memory = [snap](const plan::QuoteRequest& req)
      -> std::optional<plan::MemoryTable::MainModelMemory> {
    if (!request_matches_shadow_snapshot(snap, req)) return std::nullopt;
    if (!snap.model) return std::nullopt;
    if (!snap.load_estimate.has_value()) return std::nullopt;
    {
      const flyx_model_desc& d = snap.model->desc();
      for (int i = 0; i < d.n_blocks; ++i) {
        if (d.blocks[i].kind == FLYX_BLOCK_MTP) return std::nullopt;
        if (d.blocks[i].kind == FLYX_BLOCK_PLE) return std::nullopt;
        if (d.blocks[i].kind == FLYX_BLOCK_VISION_STEM || d.blocks[i].kind == FLYX_BLOCK_VIT_ATTN ||
            d.blocks[i].kind == FLYX_BLOCK_VIT_MLP || d.blocks[i].kind == FLYX_BLOCK_VISION_MERGE)
          return std::nullopt;
      }
      if (snap.model->drafters() > 0) return std::nullopt;
      if (snap.model->vision() != nullptr) return std::nullopt;
    }
    auto split = PlanShadowTableAccess::split_load_estimate(*snap.load_estimate);
    if (!split) return std::nullopt;
    split->cold_expert_ram_bytes = 0;
    split->main_model_non_expert_prefill_pcie_traffic = std::nullopt;
    split->main_model_non_expert_decode_pcie_traffic = std::nullopt;
    return split;
  };
  b.seq_size = [snap](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
    if (!request_matches_shadow_snapshot(snap, req)) return std::nullopt;
    if (!snap.seq_size.has_value()) return std::nullopt;
    return *snap.seq_size;
  };
  b.host_kv_copy_bytes_per_pos = [snap](const plan::QuoteRequest& req) -> std::optional<std::vector<double>> {
    if (!request_matches_shadow_snapshot(snap, req)) return std::nullopt;
    if (!snap.seq_size.has_value()) return std::nullopt;
    const int hosted = (req.layout.method == FLYX_KV_READ_ALL) ? 0 : std::max(0, std::min(req.layout.copy_host, snap.seq_size->copies));
    if (!snap.layer_host_kv_copy_bytes_per_pos.empty()) {
      if (hosted <= 0) return std::vector<double>(snap.layer_host_kv_copy_bytes_per_pos.size(), 0.0);
      return snap.layer_host_kv_copy_bytes_per_pos;
    }
    if (!snap.model) return std::nullopt;
    const flyx_model_desc& desc = snap.model->desc();
    int n_layers = 0;
    std::vector<int> state_layer(size_t(std::max(0, desc.n_states)), -1);
    std::vector<bool> indexed(size_t(std::max(0, desc.n_states)), false);
    for (int i = 0; i < desc.n_blocks; ++i) {
      const flyx_block& blk = desc.blocks[i];
      if (blk.kind == FLYX_BLOCK_ATTN) {
        if (blk.attn.kv >= 0 && blk.attn.kv < desc.n_states) {
          state_layer[size_t(blk.attn.kv)] = n_layers;
          if (blk.attn.has_indexer) indexed[size_t(blk.attn.kv)] = true;
        }
        ++n_layers;
      } else if (blk.kind == FLYX_BLOCK_GDN) {
        ++n_layers;
      }
    }
    if (n_layers <= 0) return std::nullopt;
    std::vector<double> out(size_t(n_layers), 0.0);
    if (hosted <= 0) return out;
    std::vector<int> tiered_states;
    for (int i = 0; i < desc.n_states; ++i) {
      const flyx_state& st = desc.states[i];
      if (st.kind == FLYX_STATE_KV && kv_storage::tier_candidate(st.layers, st.draft, st.window, indexed[size_t(i)])) {
        tiered_states.push_back(i);
      }
    }
    const int n_tiered = int(tiered_states.size());
    if (n_tiered <= 0) return out;
    const int bits = req.layout.method_arg ? req.layout.method_arg : 2;
    for (int ci = 0; ci < n_tiered; ++ci) {
      if (!kv_storage::hosted_copy_at(ci, n_tiered, hosted)) continue;
      const int si = tiered_states[size_t(ci)];
      const int l = state_layer[size_t(si)];
      if (l < 0 || l >= n_layers) continue;
      const flyx_state& st = desc.states[si];
      const int words = kv_storage::hosted_copy_words(plan::copy_words(st.head_dim, bits), st.head_dim, bits,
                                                      snap.compact_hosted_copies);
      out[size_t(l)] = double(2 * uint64_t(st.n_kv) * (uint64_t(words) * sizeof(uint32_t) + 2 * sizeof(uint16_t)));
    }
    return out;
  };
  b.qsa_pcie_traffic_counted_by = [snap](const plan::QuoteRequest& req)
      -> std::optional<plan::MemoryTable::Backend::QsaPcieTrafficCountedBy> {
    if (!request_matches_shadow_snapshot(snap, req)) return std::nullopt;
    // The shadow holds no QSA measurement: both phases are honestly estimate.
    return plan::MemoryTable::Backend::QsaPcieTrafficCountedBy{};
  };
  b.workspace_quote = [snap](const plan::QuoteRequest& req) -> std::optional<uint64_t> {
    if (!request_matches_shadow_snapshot(snap, req)) return std::nullopt;
    if (!snap.workspace_bytes.has_value() || snap.rows_per_pass <= 0) return std::nullopt;
    return *snap.workspace_bytes;
  };
  b.move_bytes = [](const plan::QuoteRequest&) -> std::optional<std::pair<std::optional<uint64_t>,
                                                                          std::optional<uint64_t>>> {
    return std::nullopt;
  };
  // MTP, external drafters, PLE lookup tables, and vision parts have no
  // separate quotes in the shadow backend (see shadow_memory_entries), so
  // quote_one refuses where they are present (never folded into main).
  b.mtp_quote = nullptr;
  b.drafter_quote = nullptr;
  b.ple_quote = nullptr;
  b.vision_quote = nullptr;
  b.plan_facts = [snap]() -> std::optional<flyx_plan_facts> {
    if (!snap.plan_facts.has_value()) return std::nullopt;
    return *snap.plan_facts;
  };
  b.expert_cold_routes = [api, bm](int rows) -> std::optional<std::vector<double>> {
    if (!api || !api->expert_cold_routes || !bm) return std::nullopt;
    std::vector<double> out(257, 0.0);
    const int32_t n = api->expert_cold_routes(bm, rows, out.data(), int(out.size()));
    if (n <= 0 || n > int(out.size())) return std::nullopt;
    out.resize(size_t(n));
    for (double v : out) {
      if (!std::isfinite(v) || v < 0) return std::nullopt;
    }
    if (out.empty()) return std::nullopt;
    return out;
  };
  return b;
}

// Shadow matrix entries honestly derived from ONE owned snapshot: explicit
// per-cell observed_entries from the backend wins; without per-cell
// observations, ONLY a pure target model proven 100% GPU-resident by
// load_estimate (offload_pinned_bytes == 0 && offload_pageable_bytes == 0,
// all layers and all MoE experts on GPU, and no MTP/PLE/vision/drafter parts)
// can place target cells on GPU. Any off-GPU target weights, partial residency,
// or MTP/PLE/vision/drafter parts without observed_entries stay unplaced
// (empty) so the quote refuses rather than inventing physical tiers.
std::vector<plan::MemoryEntry> shadow_memory_entries(const ShadowSnapshot& snap) {
  std::vector<plan::MemoryEntry> out;
  // Explicit physical per-cell residency wins where validly bound to this snapshot.
  if (observed_entries_valid_for(snap)) {
    return *snap.observed_entries;
  }
  if (!snap.model) return out;
  if (snap.gpu_layers < 0 || snap.gpu_experts_per_layer < 0) return out;
  // Without per-cell tier observations, require a backend load_estimate proving
  // zero host-offloaded weights (neither pinned nor pageable).
  if (!snap.load_estimate.has_value() || snap.load_estimate->weights_bytes == 0 ||
      snap.load_estimate->offload_pinned_bytes > 0 || snap.load_estimate->offload_pageable_bytes > 0) {
    return out;
  }
  if (snap.model->drafters() > 0 || snap.model->vision() != nullptr) return out;
  const flyx_model_desc& d = snap.model->desc();
  if (d.n_blocks <= 0) return out;
  // Never guess physical tiers for MTP, PLE, or vision blocks.
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP || b.kind == FLYX_BLOCK_PLE || b.kind == FLYX_BLOCK_VISION_STEM ||
        b.kind == FLYX_BLOCK_VIT_ATTN || b.kind == FLYX_BLOCK_VIT_MLP || b.kind == FLYX_BLOCK_VISION_MERGE) {
      return out;
    }
  }
  int n_mixers = 0, n_mlp = 0;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_GDN) ++n_mixers;
    if (b.kind == FLYX_BLOCK_MLP) ++n_mlp;
  }
  int total_layers = 0;
  if (snap.load_estimate->dense_layers > 0) {
    total_layers = snap.load_estimate->dense_layers;
  } else if (n_mixers > 0) {
    total_layers = n_mixers;
  } else {
    total_layers = n_mlp;
  }
  // Without observed_entries, any off-GPU layers or experts stay unplaced:
  // never stamp pinned_ram when CUDA may place cold experts/layers in pageable RAM.
  if (total_layers > 0 && snap.gpu_layers != total_layers) return out;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MOE) {
      const int n = b.moe.n_experts;
      if (n <= 0) continue;
      if (snap.gpu_experts_per_layer != n) return out;
    }
  }
  std::map<std::pair<int, int>, int> groups;
  int next_group = 0;
  int target_idx = 0;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MOE) {
      const auto& f = b.moe;
      if (f.n_experts <= 0) continue;
      auto key = std::make_pair(f.n_experts, f.top_k);
      auto it = groups.find(key);
      int g = (it == groups.end()) ? (groups[key] = next_group++) : it->second;
      for (int e = 0; e < f.n_experts; ++e) {
        plan::MemoryEntry c;
        c.layer = target_idx;
        c.expert = e;
        c.kind = plan::MemoryEntry::Kind::moe_expert;
        c.location = plan::MemoryLocation::gpu;
        c.layer_group = g;
        out.push_back(c);
      }
      ++target_idx;
    } else if (b.kind == FLYX_BLOCK_ATTN || b.kind == FLYX_BLOCK_MLP || b.kind == FLYX_BLOCK_GDN ||
               b.kind == FLYX_BLOCK_HC) {
      plan::MemoryEntry c;
      c.layer = target_idx;
      c.expert = -1;
      c.kind = plan::MemoryEntry::Kind::whole_layer;
      c.location = plan::MemoryLocation::gpu;
      out.push_back(c);
      ++target_idx;
    }
  }
  if (out.empty()) return out;
  bool has_kv_state = false, has_attn = false;
  for (int i = 0; i < d.n_states; ++i) {
    if (d.states[i].kind == FLYX_STATE_KV) {
      has_kv_state = true;
      break;
    }
  }
  for (int i = 0; i < d.n_blocks; ++i) {
    if (d.blocks[i].kind == FLYX_BLOCK_ATTN) {
      has_attn = true;
      break;
    }
  }
  if ((has_kv_state || has_attn) && snap.seq_size.has_value() &&
      (snap.seq_size->device > 0 || snap.seq_size->host > 0)) {
    const uint64_t dev = snap.seq_size->device;
    const uint64_t pinned = snap.seq_size->pinned;
    const uint64_t host = snap.seq_size->host;
    // Never emit a GPU-only kv_part for hosted KV: separate tiers matching
    // the actual seq_size split (device / pinned / pageable).
    if (dev > 0) {
      plan::MemoryEntry kv;
      kv.layer = 0;
      kv.expert = -1;
      kv.kind = plan::MemoryEntry::Kind::kv_part;
      kv.location = plan::MemoryLocation::gpu;
      kv.bytes = dev;
      kv.borrowable = false;
      out.push_back(kv);
    }
    if (pinned > 0) {
      plan::MemoryEntry kv;
      kv.layer = 0;
      kv.expert = -1;
      kv.kind = plan::MemoryEntry::Kind::kv_part;
      kv.location = plan::MemoryLocation::pinned_ram;
      kv.bytes = pinned;
      kv.borrowable = false;
      out.push_back(kv);
    }
    if (host > pinned) {
      plan::MemoryEntry kv;
      kv.layer = 0;
      kv.expert = -1;
      kv.kind = plan::MemoryEntry::Kind::kv_part;
      kv.location = plan::MemoryLocation::pageable_ram;
      kv.bytes = host - pinned;
      kv.borrowable = false;
      out.push_back(kv);
    }
  }
  return out;
}

// The single live quote request for a snapshot: the live placement, rows,
// order, and cold path at the live K/V layout, with one explicit committed
// session (the live request). kv_fallback_strata covers a negative live
// strata_from where the caller holds an explicit layout switch.
plan::QuoteRequest make_shadow_quote_request(const ShadowSnapshot& snap, int kv_fallback_strata) {
  plan::QuoteRequest req;
  if (snap.seq_layout.has_value()) req.layout = *snap.seq_layout;
  req.gpu_layers = snap.gpu_layers;
  req.gpu_experts_per_layer = snap.gpu_experts_per_layer;
  req.rows_per_pass = snap.rows_per_pass;
  req.order = snap.order;
  req.cold_path = snap.cold_path;
  req.kv_full_precision_rows =
      (snap.seq_size && snap.seq_size->strata_from >= 0) ? snap.seq_size->strata_from : kv_fallback_strata;
  req.committed_sessions = 1;
  // Coherent current placement from the live sequence for an explicit {0,0}
  // stay; unquoted moves stay nullopt and refuse. kv rows above already match
  // the live seq_size so the id matches the quoted candidate.
  if (snap.seq_size.has_value()) {
    req.current_candidate_id = plan::format_candidate_id(
        req.gpu_layers, req.gpu_experts_per_layer, snap.seq_size->device_positions, snap.seq_size->copies,
        req.kv_full_precision_rows, req.order, req.cold_path, std::nullopt, req.rows_per_pass);
    if (snap.seq_layout.has_value()) req.source_layout = *snap.seq_layout;
  }
  return req;
}

plan::BakedState make_load_shadow_baked_state(const ShadowSnapshot& snap, const plan::QuoteRequest& live_req,
                                              const plan::MemoryNeeded& live_quote, int prefill_chunk) {
  plan::BakedState b;
  b.shared_row_buffers = std::max(1, prefill_chunk > 0 ? prefill_chunk : snap.rows_per_pass);
  if (live_req.current_candidate_id.has_value() && !live_req.current_candidate_id->empty()) {
    b.start_candidate_id = live_req.current_candidate_id;
  } else if (!live_quote.candidates.empty() && !live_quote.candidates.front().candidate_id.empty()) {
    b.start_candidate_id = live_quote.candidates.front().candidate_id;
  }
  b.end_candidate_id = b.start_candidate_id;

  const auto entries = shadow_memory_entries(snap);
  int layers = 0;
  for (const auto& e : entries) layers = std::max(layers, e.layer + 1);
  if (!live_quote.candidates.empty()) {
    layers = std::max(layers, int(live_quote.candidates.front().layer_host_kv_copy_bytes_per_pos.size()));
  }
  layers = std::max(layers, int(snap.layer_host_kv_copy_bytes_per_pos.size()));
  if (layers > 0) {
    b.residency.assign(size_t(layers), plan::LayerResidency{});
    b.layer_static.assign(size_t(layers), plan::LayerStatic{});
    std::vector<int> experts(size_t(layers), 0);
    for (const auto& e : entries) {
      if (e.kind == plan::MemoryEntry::Kind::moe_expert && e.drafter_id < 0 && e.layer >= 0 && e.layer < layers) {
        experts[size_t(e.layer)] = std::max(experts[size_t(e.layer)], e.expert + 1);
      }
    }
    const int dev_pos = snap.seq_size ? snap.seq_size->device_positions : 0;
    const bool hosted_active = !live_quote.candidates.empty() && live_quote.candidates.front().active_hosted_copies() > 0;
    const auto& copy_widths = (!live_quote.candidates.empty() &&
                               !live_quote.candidates.front().layer_host_kv_copy_bytes_per_pos.empty())
                                  ? live_quote.candidates.front().layer_host_kv_copy_bytes_per_pos
                                  : snap.layer_host_kv_copy_bytes_per_pos;
    for (int l = 0; l < layers; ++l) {
      b.residency[size_t(l)].dense_on_device = l < snap.gpu_layers;
      b.residency[size_t(l)].resident_experts = std::max(0, snap.gpu_experts_per_layer);
      b.residency[size_t(l)].kv_device_positions = dev_pos;
      b.layer_static[size_t(l)].experts = experts[size_t(l)];
      if (hosted_active && size_t(l) < copy_widths.size() && copy_widths[size_t(l)] > 0.0) {
        b.layer_static[size_t(l)].has_host_kv_copy = true;
        b.layer_static[size_t(l)].host_kv_copy_bytes_per_pos = copy_widths[size_t(l)];
      }
    }
  }
  return b;
}

std::string PlanShadow::layouts_text() const {
  std::string s;
  std::vector<std::string> seen;
  for (size_t i = 0; i < candidates_.size(); ++i) {
    const plan::Candidate& c = candidates_[i];
    if (c.prefill_path != c.decode_path || c.borrowed_scratch || c.rounds != in_.loaded_rounds || c.gpu_order) continue;
    const plan::Layout& l = layouts_[i];
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%s %d%s: %s", plan::cold_path_name(c.decode_path), c.pass_rows,
                  c.drafter ? " w" : c.drafter_freed ? " P" : " p",
                  l.fits ? "" : "does not fit");
    std::string line = buf;
    if (l.fits) {
      std::snprintf(buf, sizeof(buf), "%d of %d copies hosted, D %d, S %d, room %+.2f GB", l.hosted, l.copies,
                    l.device_positions, l.strata_from, double(l.room_delta) / 1e9);
      line += buf;
    }
    if (std::find(seen.begin(), seen.end(), line) != seen.end()) continue;
    seen.push_back(line);
    s += (s.empty() ? "" : "; ") + line;
  }
  return s;
}

plan::ForecastRequest PlanShadow::shape_of(int prompt_start, int prompt_rows, int outputs) const {
  plan::ForecastRequest r;
  r.prompt_start = prompt_start;
  r.prompt_rows = prompt_rows;
  r.outputs = outputs;
  r.rows = std::max(1, int(std::lround(rows_)));
  r.tokens_per_round = tokens_per_round_;
  return r;
}

double PlanShadow::borrowable(const plan::Layout& l, int reach) const {
  // The device bytes this request leaves unwritten: exact positions on the device past its reach, and the device's
  // low-bit copies past it.
  const plan::Shape& sh = in_.shape;
  const double exact = double(std::max(0, l.device_positions - reach)) * sh.states * sh.kv_bytes;
  const double copies = double(std::max(0, l.copies - l.hosted)) * sh.copy_bytes * std::max(0, l.ctx - reach);
  return exact + copies;
}

std::vector<plan::Layout> PlanShadow::session_layouts(const flyx_backend_api* api, flyx_bmodel* bm,
                                                      const plan::SessionPlan* session) const {
  std::vector<plan::Layout> ls = layouts_;
  if (!session) return ls;
  const plan::Layout actual = priced_layout(session->layout, session->size);
  const int loaded = in_.loaded_path == plan::kHybrid ? plan::kMapped : in_.loaded_path;
  std::map<std::array<int, 6>, flyx_seq_size> sizes;
  for (size_t i = 0; i < candidates_.size(); ++i) {
    const plan::Candidate& c = candidates_[i];
    if (int(i) == current_ || (c.prefill_path == loaded && !c.drafter_freed &&
                                 (c.pass_rows == chunk_ || c.borrowed_scratch))) {
      const bool refused = ls[i].refused;
      ls[i] = actual;
      ls[i].refused = refused;
    } else if (ls[i].fits && actual.ctx < ls[i].ctx) {
      flyx_seq_layout short_layout = placements_[i];
      short_layout.max_ctx = actual.ctx;
      // An alternate reload sized as STRATA to bypass the current placement's pinned AUTO switch can end below its switch.
      if (short_layout.method == FLYX_KV_STRATA && ls[i].strata_from >= actual.ctx)
        short_layout.method = FLYX_KV_READ_ALL;
      const std::array<int, 6> key{short_layout.max_ctx, short_layout.device_positions, short_layout.method,
                                   short_layout.method_arg, short_layout.copy_host, short_layout.strata_from};
      auto [pos, fresh] = sizes.try_emplace(key);
      if (fresh && api->seq_size(bm, &short_layout, &pos->second) != 0) pos->second.device_positions = -1;
      if (pos->second.device_positions < 0) {
        ls[i].fits = false;
      } else {
        const bool refused = ls[i].refused;
        const int sw = ls[i].strata_from;
        ls[i] = priced_layout(short_layout, pos->second, ls[i].room_delta);
        ls[i].refused = refused;
        // Keep the simulated reload's switch when seq_size was asked for a fixed method.
        if (short_layout.method != FLYX_KV_AUTO) ls[i].strata_from = std::min(actual.ctx, sw);
      }
    }
  }
  return ls;
}

std::vector<plan::Layout> PlanShadow::request_layouts(const std::vector<plan::Layout>& layouts, int prompt_start,
                                                     int prompt_rows, int outputs) const {
  std::vector<plan::Layout> ls = layouts;
  const int reach = prompt_start + prompt_rows + std::max(0, outputs);
  for (size_t i = 0; i < candidates_.size(); ++i) {
    const plan::Candidate& c = candidates_[i];
    if (!c.borrowed_scratch || !ls[i].fits) continue;
    const double need = double(workspace_) * (double(c.pass_rows) / std::max(1, chunk_) - 1.0);
    if (borrowable(ls[i], reach) < need) ls[i].fits = false;
  }
  return ls;
}

PlanShadow::Begin PlanShadow::begin(const flyx_backend_api* api, flyx_bmodel* bm, int prompt_start, int prompt_rows,
                                    int outputs, const plan::SessionPlan* session) {
  Begin b;
  if (!active_) return b;
  b.ok = api->plan_facts(bm, &b.facts) == 0;
  if (!b.ok) return b;
  b.layouts = session_layouts(api, bm, session);
  std::lock_guard lock(mu_);
  b.shadow_version = shadow_version_;
  b.prefill_borrowed = false;
  b.pass_timings.clear();
  if (basis_.round_ms > 0) {
    // The forecast this request starts with: the last request's basis, this request's prompt and outputs (the
    // outputs as asked, else as the last requests had them).
    const int expected = outputs > 0 ? outputs : int(std::lround(outputs_ewma_));
    b.at_start = plan::forecast(in_, basis_, shape_of(prompt_start, prompt_rows, expected), candidates_,
                                request_layouts(b.layouts, prompt_start, prompt_rows, expected), &basis_layout_);
    b.choice_at_start = plan::choose(&b.at_start, current_);
  }
  return b;
}

void PlanShadow::apply_live(const flyx_backend_api* api, flyx_bmodel* bm, Begin* b) {
  if (!active_ || !live_ || !b->ok) return;
  std::lock_guard lock(mu_);
  if (b->at_start.empty()) return;  // a process's first request: no basis yet
  // Only the plans the loaded representation takes compete with what runs.
  std::vector<plan::Forecast> fs = b->at_start;
  for (size_t i = 0; i < fs.size() && i < candidates_.size(); ++i)
    if (int(i) != applied_ && fs[i].feasible) {
      const plan::LiveAction a = plan::live_action(in_, candidates_[i]);
      if (!a.live) fs[i].feasible = false, fs[i].why = "not live: " + a.why;
    }
  const int pick = plan::choose(&fs, applied_);
  if (b->choice_at_start >= 0 && b->choice_at_start != pick) {
    const plan::LiveAction best = plan::live_action(in_, candidates_[size_t(b->choice_at_start)]);
    if (!best.live) b->live_why = plan::candidate_name(candidates_[size_t(b->choice_at_start)]) + ": " + best.why;
  }
  if (pick < 0 || pick == applied_ || plan::same_plan_live(candidates_[size_t(pick)], candidates_[size_t(applied_)]))
    return;
  const plan::LiveAction a = plan::live_action(in_, candidates_[size_t(pick)]);
  if (!a.live) return;
  // A prior for the take's unmeasured slots, never a restart: what the tuner measured outranks the forecast.
  const flyx_cold_plan p{a.hybrid_start, -1, a.hybrid_mode, 0, epoch_ + 1};
  flyx_cold_state st{};
  if (api->plan_apply(bm, &p, &st) != 0) {
    b->live_why = std::string("plan_apply: ") + api->last_error();
    return;
  }
  ++epoch_;
  applied_ = pick;
  b->applied = plan::candidate_name(candidates_[size_t(pick)]);
  if (verbose_)
    log::info("flyx: plan (live, epoch %llu): %s (the hybrid's unmeasured slots seeded at %d/255)",
              static_cast<unsigned long long>(epoch_), b->applied.c_str(), a.hybrid_start);
}

namespace {

// Baked state for the shadow pick attempt: per-layer residency and static
// expert shapes from the live snapshot and L2 matrix. Candidate-specific L2
// overlays, KV write-back, and directional move bytes stay on each L2-issued
// QuotedCandidate (never merged by experts_per_layer, never blanket-applied).
plan::BakedState shadow_baked_state(const ShadowSnapshot& snap, const std::vector<plan::MemoryEntry>& entries,
                                    int top_k) {
  plan::BakedState b;
  int layers = 0;
  for (const auto& e : entries) layers = std::max(layers, e.layer + 1);
  b.residency.assign(size_t(std::max(0, layers)), plan::LayerResidency{});
  b.layer_static.assign(size_t(std::max(0, layers)), plan::LayerStatic{});
  std::vector<int> experts(size_t(std::max(0, layers)), 0);
  for (const auto& e : entries) {
    if (e.kind == plan::MemoryEntry::Kind::moe_expert && e.drafter_id < 0 && e.layer >= 0)
      experts[size_t(e.layer)] = std::max(experts[size_t(e.layer)], e.expert + 1);
  }
  const bool hosted_active =
      snap.seq_layout && snap.seq_size && snap.seq_layout->method != FLYX_KV_READ_ALL &&
      std::min(snap.seq_layout->copy_host, snap.seq_size->copies) > 0;
  for (int l = 0; l < layers; ++l) {
    b.residency[size_t(l)].dense_on_device = l < snap.gpu_layers;
    b.residency[size_t(l)].resident_experts = std::max(0, snap.gpu_experts_per_layer);
    b.residency[size_t(l)].kv_device_positions = snap.seq_size ? snap.seq_size->device_positions : 0;
    b.layer_static[size_t(l)].experts = experts[size_t(l)];
    b.layer_static[size_t(l)].top_k = top_k;
    if (hosted_active && size_t(l) < snap.layer_host_kv_copy_bytes_per_pos.size() &&
        snap.layer_host_kv_copy_bytes_per_pos[size_t(l)] > 0.0) {
      b.layer_static[size_t(l)].has_host_kv_copy = true;
      b.layer_static[size_t(l)].host_kv_copy_bytes_per_pos = snap.layer_host_kv_copy_bytes_per_pos[size_t(l)];
    }
  }
  b.cpu_threads = 1;  // the real CPU pool width lands with Step 4 measurement
  b.shared_row_buffers = std::max(1, snap.rows_per_pass);
  const int fallback_strata = snap.seq_layout ? snap.seq_layout->strata_from : 0;
  b.start_candidate_id = make_shadow_quote_request(snap, fallback_strata).current_candidate_id;
  b.end_candidate_id = b.start_candidate_id;
  return b;
}

// One shadow pick attempt (telemetry-only, never applied): enumerate ONE
// L2-issued QuotedCandidate list, thread it straight into PlanTable::build,
// and pick the representative unit. Until Step 4 measures, the build refuses
// naming the missing scopes.
PickedPlanLog shadow_pick_plan(const ShadowSnapshot& snap, const plan::MemoryTable& table, int prompt_rows,
                               int prompt_start, int new_tokens, const plan::Observed& o) {
  PickedPlanLog log;
  log.attempted = true;
  auto seam_names = [] {
    plan::PlanSeamNames s;
    s.work_key = plan::work_key_implementation_name();
    s.candidate_source = plan::CandidateSource::implementation_name();
    s.layer_inputs = plan::layer_inputs_implementation_name();
    s.split_passes = plan::split_passes_implementation_name();
    s.pricer = plan::PassPricer::implementation_name();
    s.time_source = plan::TimeSource::implementation_name();
    s.expert_touch = plan::ExpertTouchSource::implementation_name();
    s.move_cost = plan::MoveCost::implementation_name();
    s.choose = plan::choose_implementation_name();
    s.prices = plan::PlanPrices::implementation_name();
    return s;
  };
  log.seams = seam_names();
  const plan::MemorySizeCalculator shape = shadow_memory_size_calculator(snap);
  const plan::BakedState baked = shadow_baked_state(snap, shadow_memory_entries(snap), std::max(0, shape.topk));
  std::string enum_reason;
  const std::vector<plan::QuotedCandidate> quoted = plan::CandidateSource::enumerate(baked, table, &enum_reason);
  if (quoted.empty()) {
    log.refusal = enum_reason.empty() ? "no unit candidates enumerated" : enum_reason;
    return log;
  }
  plan::SpeedTable speed;  // the shadow holds no measured series yet (Step 4 measures)
  speed.version = snap.generation;
  plan::TimeSource time(speed, plan::BatchKind::single);
  const interfaces::Model* quote_model = snap.model;
  plan::LayerWorkIntoFn layer_work =
      [quote_model](int layer, const interfaces::LayerWorkInput& in, interfaces::LayerWork& out,
                    std::vector<interfaces::WorkStage>* stage_pool) -> bool {
    if (!quote_model) return false;
    interfaces::LayerWorkInput full = in;
    full.layer_index = layer;
    if (!quote_model->layer_work_into(full, out, stage_pool)) {
      out = quote_model->layer_work(full);
    }
    return out.valid;
  };
  plan::PassPricer pricer(baked, speed, plan::BatchKind::single, std::move(layer_work));
  if (quote_model) {
    pricer.set_branch_points_fn([quote_model](int layer, const interfaces::LayerPlacementInput& placement,
                                              int rows_max, int64_t ctx_max) {
      return quote_model->layer_work_branch_points(layer, placement, rows_max, ctx_max);
    });
  }
  plan::MoveCost moves(time);
  plan::PlanDomain domain;
  domain.kind = plan::BatchKind::single;
  domain.rows_max = std::max({1, prompt_rows, o.rows});
  domain.ctx_max = std::max({1, domain.rows_max, prompt_start + prompt_rows + new_tokens, o.length});
  domain.collect_trace = false;
  std::string build_missing;
  auto built = plan::PlanPrices::build(domain, quoted, pricer, moves, plan::choose, &build_missing, "shadow");
  if (!built || !built->valid) {
    log.refusal = build_missing.empty() ? "prices build failed" : build_missing;
    return log;
  }
  const plan::WorkKey key = prompt_rows > 0 ? plan::make_single_key(prompt_rows, prompt_start)
                                           : plan::make_single_key(std::max(1, o.rows),
                                                                   std::max(0, o.length - std::max(1, o.rows)));
  plan::PickScratch scratch;
  built->init_scratch(scratch);
  const plan::PickedPlan picked = plan::pick_offload_plan(*built, key, scratch);
  if (!picked.plan) {
    log.refusal = std::string("lookup refused: ") + plan::no_plan_reason_name(picked.no_plan);
    return log;
  }
  log.picked = true;
  log.plan = *picked.plan;
  log.total_ms = scratch.picked_total_ms;
  log.move_out_ms = scratch.picked_move_out_ms;
  log.pass_ms = scratch.picked_pass_ms;
  log.move_back_ms = scratch.picked_move_back_ms;
  double best_other = -1.0;
  for (size_t i = 0; i < scratch.evaluated.size(); ++i) {
    if (int(i) == scratch.picked_merged_index || !scratch.evaluated[i].ok) continue;
    if (best_other < 0.0 || scratch.evaluated[i].total_ms < best_other) {
      best_other = scratch.evaluated[i].total_ms;
    }
  }
  log.runner_up_hi = best_other;
  log.runner_up_lo = best_other;
  log.seams = built->seams;
  return log;
}

}  // namespace

PlanRecord PlanShadow::end(const flyx_backend_api* api, flyx_bmodel* bm, const Begin& b, int prompt_start,
                           int prompt_rows, int passes, double prefill_ms, int rounds, int new_tokens, int rows_sum,
                           double decode_ms) {
  PlanRecord r;
  if (!active_ || !b.ok) return r;
  flyx_plan_facts f{};
  if (api->plan_facts(bm, &f) != 0) return r;
  r.present = true;
  r.path_vector = {access_path(f.path)};
  r.current = current_;
  r.inputs = in_;
  r.machine = f.machine;
  r.facts = f;
  r.live = live_;
  r.applied = b.applied;
  r.live_why = b.live_why;
  if (api->plan_apply) api->plan_apply(bm, nullptr, &r.cold);
  r.prompt_start = prompt_start;
  r.prompt_rows = prompt_rows;
  r.passes = passes;
  r.prefill_ms = prefill_ms;
  r.outputs = new_tokens;
  r.decode_ms = decode_ms;
  // Decode: rounds after the first token (the prompt's last pass chose it).
  plan::Observed o;
  o.path = f.path;
  o.prompt_rows = prompt_rows;
  o.passes = passes;
  o.prompt_start = prompt_start;
  o.prompt_ms = prefill_ms;
  if (rounds > 0 && decode_ms > 0) {
    o.rows = std::max(1, int(std::lround(double(rows_sum) / rounds)));
    o.round_ms = decode_ms / rounds;
    o.tokens_per_round = std::max(1.0, double(std::max(0, new_tokens - 1)) / rounds);
    o.length = prompt_start + prompt_rows + new_tokens / 2;
    o.cold_pairs = double(f.decode_cold - std::min(f.decode_cold, b.facts.decode_cold)) / rounds;
    o.cold_pairs_cpu =
        double(f.decode_cold_cpu_path - std::min(f.decode_cold_cpu_path, b.facts.decode_cold_cpu_path)) / rounds;
    const double cpu_s = f.cpu_cold_seconds - b.facts.cpu_cold_seconds;
    o.cpu_ms = f.path == plan::kCpuPath && cpu_s > 0 ? cpu_s * 1e3 / rounds : 0;
    // The mode the request's rounds ended in (wide rounds where it drafted).
    if (f.path == plan::kHybrid) o.hybrid_whole = (o.rows >= 4 ? f.hybrid_mode_wide : f.hybrid_mode) == 2;
  }
  r.hybrid_whole = o.hybrid_whole;
  flyx_device_stats ds{};
  if (api->device_stats && api->device_stats(&ds) == 0 && ds.bus_bill.present && ds.bus_bill.samples &&
      ds.bus_bill.counters_valid && ds.bus_bill.rounds + 2 >= uint64_t(rounds) && ds.bus_bill.rounds <= uint64_t(rounds) + 2) {
    r.bus_cold = ds.bus_bill.estimated_rx_per_round[FLYX_BUS_COLD_EXPERTS];
    r.bus_scan = ds.bus_bill.estimated_rx_per_round[FLYX_BUS_HOSTED_COPIES];
    r.bus_exact = ds.bus_bill.estimated_rx_per_round[FLYX_BUS_EXACT_HOST_ROWS];
  }
  r.rows = rounds ? double(rows_sum) / rounds : 1;
  r.tokens_per_round = o.tokens_per_round;
  r.round_ms = o.round_ms;
  r.length = o.length;
  r.cold_pairs = o.cold_pairs;
  r.cold_pairs_cpu = o.cold_pairs_cpu;
  r.cpu_ms = o.cpu_ms;
  r.at_start = b.at_start;
  r.choice_at_start = b.choice_at_start;
  if (b.choice_at_start >= 0) r.chosen_at_start = plan::candidate_name(b.at_start[size_t(b.choice_at_start)].plan);
  std::unique_lock lock(mu_);
  r.epoch = epoch_;
  r.ran = plan::candidate_name(candidates_[size_t(applied_ >= 0 ? applied_ : current_)]);
  if (o.round_ms > 0) {
    basis_ = o;
    basis_layout_ = b.layouts[size_t(current_)];
    rows_ = r.rows;
    tokens_per_round_ = o.tokens_per_round;
    r.gpu_ms = plan::gpu_ms_of(in_, o, basis_layout_);
    // The matched forecast: this request's own prompt and outputs, every candidate from what this request measured.
    r.matched = plan::forecast(in_, o, shape_of(prompt_start, prompt_rows, new_tokens), candidates_,
                               request_layouts(b.layouts, prompt_start, prompt_rows, new_tokens), &basis_layout_);
    // The prompt's other orders on each path.
    const int reach = prompt_start + prompt_rows + new_tokens;
    for (int path : {int(plan::kMapped), int(plan::kCpuPath)}) {
      for (int rows : {chunk_, 2048, 4096}) {
        if (rows < chunk_ || (rows == chunk_ && rows != in_.loaded_pass_rows)) continue;
        PlanRecord::PromptPlan p;
        p.path = path;
        p.rows = rows;
        p.order = "passes";
        p.prompt_ms = plan::prompt_ms(in_, o, path, rows, prompt_start, prompt_rows);
        p.memory_bytes = double(workspace_) * (double(rows) / std::max(1, chunk_) - 1.0);
        p.fits = true;
        r.prompt_plans.push_back(p);
        if (rows > chunk_) {
          p.order = "hypothetical_lent";
          p.fits = borrowable(basis_layout_, reach) >= p.memory_bytes;
          r.prompt_plans.push_back(p);
        }
      }
      // Layer-major: every pass's cold-bank reads but one gone (its per-pass fixed cost and its path's extra), for
      // the whole prompt's MoE buffers.
      PlanRecord::PromptPlan p;
      p.path = path;
      p.rows = prompt_rows;
      p.order = "layer_major";
      const int passes_now = (prompt_rows + chunk_ - 1) / std::max(1, chunk_);
      const double per_pass = in_.calib.pass_fixed_ms + in_.calib.pass_ms[path];
      p.prompt_ms = std::max(0.0, plan::prompt_ms(in_, o, path, chunk_, prompt_start, prompt_rows) -
                                      std::max(0, passes_now - 1) * per_pass);
      p.memory_bytes = moe_row_bytes_ * prompt_rows;
      p.fits = borrowable(basis_layout_, reach) + double(workspace_) >= p.memory_bytes;
      r.prompt_plans.push_back(p);
    }
    r.choice = plan::choose(&r.matched, current_);
    if (r.choice >= 0) r.chosen = plan::candidate_name(r.matched[size_t(r.choice)].plan);
    // The drafter-free decision, as a diagnostic.
    std::vector<plan::Forecast> plain;
    int plain_current = -1;
    for (const plan::Forecast& fc : r.matched)
      if (!fc.plan.drafter) {
        if (fc.plan.decode_path == in_.loaded_path && fc.plan.prefill_path == in_.loaded_path &&
            fc.plan.pass_rows == in_.loaded_pass_rows && !fc.plan.drafter_freed && !fc.plan.borrowed_scratch &&
            fc.plan.rounds == in_.loaded_rounds)
          plain_current = int(plain.size());
        plain.push_back(fc);
      }
    const int pc = plan::choose(&plain, plain_current);
    if (pc >= 0) r.chosen_plain = plan::candidate_name(plain[size_t(pc)].plan);
  }
  if (plan::use_new_planner()) {
    r.planner_comparison.active = true;
    r.planner_comparison.old_choice = r.chosen;
    r.planner_comparison.new_choice = "";
    r.planner_comparison.new_quote_version = 0;
    r.planner_comparison.new_quote_id = "";
    r.planner_comparison.placement_source = "unknown";
    r.planner_comparison.has_full_width_sample = true;
    r.planner_comparison.agrees = std::nullopt;
    r.planner_comparison.status = "unavailable";
    // Bind ONE generation from input capture under mu_ all the way to
    // publication under mu_; backend calls and ranking run without mu_.
    const uint64_t bound_gen = b.shadow_version;
    const ShadowSnapshot snap_base = shadow_snapshot_;
    if (snap_base.valid) r.planner_comparison.has_full_width_sample = snap_base.has_full_width_sample;
    const int snap_chunk = chunk_;
    const uint64_t snap_workspace = workspace_;
    const int snap_current = current_;
    const std::vector<flyx_seq_layout> snap_placements = placements_;
    const bool gen_match_before = !b.prefill_borrowed && snap_base.valid && (shadow_version_ == bound_gen);
    const std::function<void()> before_publish = before_publish_hook_;
    lock.unlock();

    const bool have_layout_idx =
        snap_current >= 0 && size_t(snap_current) < snap_placements.size() && size_t(snap_current) < b.layouts.size();
    ShadowSnapshot live_snap;
    if (gen_match_before && have_layout_idx) {
      flyx_seq_layout snap_seq_layout = snap_placements[size_t(snap_current)];
      snap_seq_layout.max_ctx = b.layouts[size_t(snap_current)].ctx;
      live_snap = capture_live_shadow_snapshot(
          snap_base, api, bm, snap_seq_layout, snap_base.gpu_experts_per_layer, snap_base.rows_per_pass,
          snap_workspace, &f, std::nullopt, [this]() { return shadow_version(); });
    }
    const bool snap_ok = gen_match_before && have_layout_idx && live_snap.valid && !b.prefill_borrowed &&
                         live_snap.generation == bound_gen && snap_chunk > 0 && live_snap.seq_layout.has_value();

    std::vector<plan::MeasuredTimeDiff> shadow_diffs;
    std::string shadow_reason;
    bool gen_stale = !snap_ok;
    if (snap_ok) {
      // Single L2 boundary: the concrete MemoryTable plus the snapshot's own
      // matrix and real shape (no side adapter).
      plan::MemoryTable shadow_table(make_shadow_memory_table_backend(live_snap, api, bm),
                                     shadow_memory_entries(live_snap),
                                     shadow_memory_size_calculator(live_snap), {},
                                     /*shadow_only=*/true);
      const plan::QuoteRequest normal_req =
          make_shadow_quote_request(live_snap, b.layouts[size_t(snap_current)].strata_from);
      const auto shadow_needed = shadow_table.memory_needed(normal_req, &shadow_reason);
      if (shadow_version() != bound_gen) {
        gen_stale = true;
      } else if (shadow_needed && !shadow_needed->candidates.empty()) {
        // New-planner shadow pick (telemetry-only): enumerate unit candidates
        // from the L2 bills, build the unit table, and pick. Until Step 4
        // measures, the build refuses naming the missing scopes; the refusal
        // (or pick) is logged, never applied.
        r.picked_plan = shadow_pick_plan(live_snap, shadow_table, prompt_rows, prompt_start, new_tokens, o);
      }
    }
    if (before_publish) before_publish();
    lock.lock();
    const bool gen_still_bound = !gen_stale && (shadow_version_ == bound_gen);
    if (!gen_still_bound) {
      r.measured_time_diff.clear();
      r.picked_plan = PickedPlanLog{};
    } else {
      r.measured_time_diff = std::move(shadow_diffs);
    }
    r.planner_comparison.new_choice = "";
    r.planner_comparison.new_quote_version = 0;
    r.planner_comparison.new_quote_id = "";
    r.planner_comparison.placement_source =
        (gen_still_bound && snap_ok) ? placement_source_name(live_snap.placement_source) : "unknown";
    r.planner_comparison.has_full_width_sample =
        (gen_still_bound && snap_ok)
            ? live_snap.has_full_width_sample
            : (snap_base.valid ? snap_base.has_full_width_sample : true);
    r.planner_comparison.agrees = std::nullopt;
    r.planner_comparison.status = "unavailable";
  }
  outputs_ewma_ = outputs_ewma_ > 0 ? 0.8 * outputs_ewma_ + 0.2 * new_tokens : new_tokens;
  last_ = r;
  if (verbose_) log::info("flyx: %s", plan_record_text(r).c_str());
  return r;
}

PlanRecord PlanShadow::last() const {
  std::lock_guard lock(mu_);
  return last_;
}

std::optional<bool> compare_placements(const plan::Forecast& old_choice, int old_gpu_layers,
                                               int old_gpu_experts, interfaces::PrefillOrder old_order,
                                               const plan::MemoryNeeded::CandidateQuote& new_quote) {
  if (old_gpu_layers < 0 || old_gpu_experts < 0) return std::nullopt;
  if (old_choice.plan.prefill_path != old_choice.plan.decode_path) return false;
  interfaces::ColdExpertPath old_cold;
  switch (old_choice.plan.prefill_path) {
    case plan::kMapped:
      old_cold = interfaces::ColdExpertPath::gpu_reads_ram;
      break;
    case plan::kHybrid:
      old_cold = interfaces::ColdExpertPath::gpu_and_cpu;
      break;
    case plan::kCpuPath:
      old_cold = interfaces::ColdExpertPath::cpu;
      break;
    default:
      return std::nullopt;
  }
  // PR 2 never borrows: a borrowed old plan can never equal an unborrowed quote.
  if (old_choice.plan.borrowed_scratch) return false;
  if (new_quote.borrow_target.has_value()) return false;
  return old_gpu_layers == new_quote.gpu_layers &&
         old_gpu_experts == new_quote.gpu_experts_per_layer &&
         old_choice.layout.device_positions == new_quote.device_positions &&
         old_choice.layout.hosted == new_quote.hosted_copies &&
         old_choice.layout.strata_from == new_quote.kv_full_precision_rows && old_order == new_quote.order &&
         old_cold == new_quote.cold_path && old_choice.plan.pass_rows == new_quote.rows_per_pass;
}

std::string plan_record_text(const PlanRecord& r) {
  if (!r.present) return "plan: none";
  char buf[512];
  std::snprintf(buf, sizeof(buf),
                "plan (%s, epoch %llu): ran %s, %.2f ms/round, %.3f tokens/round, %.2f cold pairs/round, "
                "G %.2f ms; prompt %d rows in %d passes %.0f ms; chooser: %s",
                r.live ? "live" : "shadow", static_cast<unsigned long long>(r.epoch), r.ran.c_str(), r.round_ms, r.tokens_per_round, r.cold_pairs,
                r.gpu_ms, r.prompt_rows, r.passes, r.prefill_ms, r.chosen.empty() ? "-" : r.chosen.c_str());
  std::string s = buf;
  // The current placement's forecast beside the best of each decode path.
  auto row = [&](const plan::Forecast& f) {
    std::snprintf(buf, sizeof(buf), " | %s: %.2f ms/round %.2f ms/token, prompt %.0f, whole %.0f ms (hosted %d)",
                  plan::candidate_name(f.plan).c_str(), f.round_ms, f.ms_per_token, f.prefill_ms, f.whole_ms,
                  f.layout.hosted);
    s += buf;
  };
  for (int path : {int(plan::kMapped), int(plan::kHybrid), int(plan::kCpuPath)}) {
    const plan::Forecast* best = nullptr;
    for (const plan::Forecast& f : r.matched)
      if (f.feasible && !f.plan.borrowed_scratch && f.plan.decode_path == path && (!best || f.whole_ms < best->whole_ms))
        best = &f;
    if (best) row(*best);
  }
  // The picked OffloadPlan, its price parts, and the seam implementation names
  // (Commit 6 wires the PlanTable pick into the shadow record here).
  if (r.picked_plan.attempted) {
    if (r.picked_plan.picked) {
      std::snprintf(buf, sizeof(buf), " | picked %s: whole %.2f ms (move out %.2f, passes %.2f, move back %.2f)",
                    plan::make_placement_id(r.picked_plan.plan).c_str(), r.picked_plan.total_ms,
                    r.picked_plan.move_out_ms, r.picked_plan.pass_ms, r.picked_plan.move_back_ms);
    } else {
      std::snprintf(buf, sizeof(buf), " | picked: refused (%s)", r.picked_plan.refusal.c_str());
    }
    s += buf;
  }
  if (!r.measured_time_diff.empty()) {
    std::snprintf(buf, sizeof(buf), " | candidate measured time diffs %llu",
                  static_cast<unsigned long long>(r.measured_time_diff.size()));
    s += buf;
  }
  // PlannerComparison stays out of the default text unless the new planner ran.
  // Unknown stays unknown: no real pick, no agrees true.
  if (r.planner_comparison.active) {
    const char* verdict = "unknown";
    if (r.planner_comparison.agrees.has_value())
      verdict = *r.planner_comparison.agrees ? "agrees" : "differs";
    else if (!r.planner_comparison.status.empty())
      verdict = r.planner_comparison.status.c_str();
    std::snprintf(buf, sizeof(buf), " | planner_comparison old=%s new=%s %s",
                  r.planner_comparison.old_choice.empty() ? "-" : r.planner_comparison.old_choice.c_str(),
                  r.planner_comparison.new_choice.empty() ? "-" : r.planner_comparison.new_choice.c_str(), verdict);
    s += buf;
    if (!r.planner_comparison.has_full_width_sample) s += " (no full-width sample)";
  }
  return s;
}

std::string plan_record_json(const PlanRecord& r, bool compact) {
  nlohmann::ordered_json j;
  if (!r.present) return "null";
  j["epoch"] = r.epoch;
  j["path_vector"] = r.path_vector;
  j["ran"] = r.ran;
  if (r.cold.tuned)  // the hybrid's online take as the request ended: its modes, cap and mode trials
    j["hybrid"] = {{"mode", r.cold.hybrid_mode},           {"mode_wide", r.cold.hybrid_mode_wide},
                   {"modes", r.cold.hybrid_modes},         {"cap", r.cold.hybrid_cap},
                   {"mode_trials", r.cold.hybrid_mode_trials}, {"mode_moves", r.cold.hybrid_mode_moves}};
  if (r.live)
    j["live"] = {{"applied", r.applied.empty() ? nlohmann::ordered_json(nullptr) : nlohmann::ordered_json(r.applied)},
                 {"why_not", r.live_why.empty() ? nlohmann::ordered_json(nullptr) : nlohmann::ordered_json(r.live_why)},
                 {"backend_epoch", r.cold.epoch},
                 {"hybrid", {{"tuned", r.cold.tuned != 0}, {"mode", r.cold.hybrid_mode}, {"cap", r.cold.hybrid_cap},
                             {"ceiling", r.cold.hybrid_ceiling}, {"low", r.cold.hybrid_low},
                             {"high", r.cold.hybrid_high}, {"visits", r.cold.hybrid_visits},
                             {"plain_rounds", r.cold.hybrid_plain_rounds}}}};
  j["chosen"] = r.chosen.empty() ? nlohmann::ordered_json(nullptr) : nlohmann::ordered_json(r.chosen);
  j["chosen_at_start"] =
      r.chosen_at_start.empty() ? nlohmann::ordered_json(nullptr) : nlohmann::ordered_json(r.chosen_at_start);
  j["chosen_plain"] = r.chosen_plain.empty() ? nlohmann::ordered_json(nullptr) : nlohmann::ordered_json(r.chosen_plain);
  j["measured"] = {{"prompt_start", r.prompt_start}, {"prompt_rows", r.prompt_rows}, {"passes", r.passes},
                   {"prefill_ms", r.prefill_ms},     {"outputs", r.outputs},         {"decode_ms", r.decode_ms},
                   {"rows", r.rows},                 {"tokens_per_round", r.tokens_per_round},
                   {"round_ms", r.round_ms},         {"length", r.length},           {"cold_pairs", r.cold_pairs},
                   {"cold_pairs_cpu_path", r.cold_pairs_cpu},
                   {"hybrid_whole", r.hybrid_whole},
                   {"cpu_ms", r.cpu_ms},             {"gpu_ms", r.gpu_ms},
                   {"bus_rx_per_round", {{"cold_experts", r.bus_cold}, {"hosted_copies", r.bus_scan},
                                         {"exact_host_rows", r.bus_exact}}}};
  auto list = [](const std::vector<plan::Forecast>& fs) {
    nlohmann::ordered_json a = nlohmann::ordered_json::array();
    for (const auto& f : fs) a.push_back(forecast_json(f));
    return a;
  };
  const plan::ChooserInputs& in = r.inputs;
  char machine[24];
  std::snprintf(machine, sizeof(machine), "%016llx", static_cast<unsigned long long>(r.machine));
  j["inputs"] = {{"machine", machine},
                 {"shape", {{"moe_visits", in.shape.moe_visits}, {"topk", in.shape.topk}, {"states", in.shape.states},
                            {"expert_bytes", in.shape.expert_bytes}, {"cold_set_bytes", in.shape.cold_set_bytes},
                            {"copy_bytes", in.shape.copy_bytes}, {"kv_bytes", in.shape.kv_bytes}}},
                 {"rates", {{"link", in.rates.link}, {"mapped", in.rates.mapped},
                            {"cpu", {in.rates.cpu[0], in.rates.cpu[1]}},
                            {"hybrid", {in.rates.hybrid[0], in.rates.hybrid[1], in.rates.hybrid[2]}}}},
                 {"loaded", {{"path", in.loaded_path}, {"rounds", in.loaded_rounds}, {"pass_rows", in.loaded_pass_rows},
                             {"gpu_order", in.loaded_gpu_order}, {"drafter", in.loaded_drafter}}},
                 {"calibration", plan::encode_calibration(in.calib)}};
  const flyx_plan_facts& f = r.facts;
  j["switch_clocks"] = {{"graph_captures", f.graph_captures},        {"capture_s", f.capture_seconds},
                        {"pool_start_s", f.pool_start_seconds},      {"exchanges", f.exchanges},
                        {"exchange_s", f.exchange_seconds},          {"redistributed_pages", f.redistributed_pages},
                        {"redistribute_s", f.redistribute_seconds}};
  nlohmann::ordered_json pp = nlohmann::ordered_json::array();
  for (const auto& p : r.prompt_plans)
    pp.push_back({{"path", plan::cold_path_name(p.path)}, {"order", p.order}, {"rows", p.rows},
                  {"prompt_ms", p.prompt_ms}, {"memory_bytes", p.memory_bytes}, {"fits", p.fits}});
  j["prompt_plans"] = pp;
  // The picked OffloadPlan, its price parts, and the seam implementation names
  // log here once the PlanTable pick runs (Commit 6). Absent on the default
  // path, so default telemetry JSON stays unchanged. measured_time_diff stays
  // out of the default record until it carries data for the same reason.
  if (r.picked_plan.attempted) {
    nlohmann::ordered_json picked;
    picked["picked"] = r.picked_plan.picked;
    if (r.picked_plan.picked) {
      picked["plan"] = {{"experts_per_layer", r.picked_plan.plan.experts_per_layer},
                        {"rows_per_pass", r.picked_plan.plan.rows_per_pass},
                        {"cold_path", int(r.picked_plan.plan.cold_path)},
                        {"order", int(r.picked_plan.plan.order)},
                        {"own_row_buffers", r.picked_plan.plan.own_row_buffers},
                        {"id", plan::make_placement_id(r.picked_plan.plan)}};
      picked["price"] = {{"total_ms", r.picked_plan.total_ms},
                         {"move_out_ms", r.picked_plan.move_out_ms},
                         {"pass_ms", r.picked_plan.pass_ms},
                         {"move_back_ms", r.picked_plan.move_back_ms},
                         {"runner_up_hi", r.picked_plan.runner_up_hi},
                         {"runner_up_lo", r.picked_plan.runner_up_lo}};
    } else {
      picked["refusal"] = r.picked_plan.refusal;
    }
    const auto& sn = r.picked_plan.seams;
    auto name_or_null = [](const char* s) {
      return s ? nlohmann::ordered_json(std::string(s)) : nlohmann::ordered_json(nullptr);
    };
    picked["seams"] = {{"work_key", name_or_null(sn.work_key)},
                       {"candidate_source", name_or_null(sn.candidate_source)},
                       {"layer_inputs", name_or_null(sn.layer_inputs)},
                       {"split_passes", name_or_null(sn.split_passes)},
                       {"pricer", name_or_null(sn.pricer)},
                       {"time_source", name_or_null(sn.time_source)},
                       {"expert_touch", name_or_null(sn.expert_touch)},
                       {"move_cost", name_or_null(sn.move_cost)},
                       {"choose", name_or_null(sn.choose)},
                       {"prices", name_or_null(sn.prices)}};
    j["picked_plan"] = picked;
  }
  if (!r.measured_time_diff.empty()) {
    nlohmann::ordered_json diffs = nlohmann::ordered_json::array();
    for (const auto& d : r.measured_time_diff) diffs.push_back(measured_time_diff_json(d));
    j["measured_time_diff"] = diffs;
  }
  // PlannerComparison stays out of default JSON unless the new planner ran.
  if (r.planner_comparison.active) {
    j["planner_comparison"] = {
        {"old_choice", r.planner_comparison.old_choice.empty() ? nlohmann::ordered_json(nullptr)
                                                               : nlohmann::ordered_json(r.planner_comparison.old_choice)},
        {"new_choice", r.planner_comparison.new_choice.empty() ? nlohmann::ordered_json(nullptr)
                                                               : nlohmann::ordered_json(r.planner_comparison.new_choice)},
        {"new_quote_version", r.planner_comparison.new_quote_version},
        {"new_quote_id", r.planner_comparison.new_quote_id.empty() ? nlohmann::ordered_json(nullptr)
                                                                   : nlohmann::ordered_json(r.planner_comparison.new_quote_id)},
        {"agrees", r.planner_comparison.agrees.has_value()
                       ? nlohmann::ordered_json(*r.planner_comparison.agrees)
                       : nlohmann::ordered_json(nullptr)},
        {"status", r.planner_comparison.status},
        {"placement_source", r.planner_comparison.placement_source},
        {"has_full_width_sample", r.planner_comparison.has_full_width_sample}};
  }
  if (compact) {
    // The current placement, the pick, and each decode path's fastest feasible candidate.
    std::vector<plan::Forecast> some;
    auto add = [&](int i) {
      if (i >= 0 && size_t(i) < r.matched.size() &&
          std::find_if(some.begin(), some.end(), [&](const plan::Forecast& f) { return f.plan == r.matched[size_t(i)].plan; }) ==
              some.end())
        some.push_back(r.matched[size_t(i)]);
    };
    add(r.current);
    add(r.choice);
    for (int path : {int(plan::kMapped), int(plan::kHybrid), int(plan::kCpuPath)}) {
      int best = -1;
      for (size_t i = 0; i < r.matched.size(); ++i)
        if (r.matched[i].feasible && !r.matched[i].plan.borrowed_scratch && r.matched[i].plan.decode_path == path &&
            (best < 0 || r.matched[i].whole_ms < r.matched[size_t(best)].whole_ms))
          best = int(i);
      add(best);
    }
    j.erase("inputs");
    j["matched"] = list(some);
    j["candidates"] = r.matched.size();
  } else {
    j["matched"] = list(r.matched);
    if (!r.at_start.empty()) j["at_start"] = list(r.at_start);
  }
  return j.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
}

}  // namespace flyx
