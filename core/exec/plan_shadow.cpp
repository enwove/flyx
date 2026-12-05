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
#include "core/plan/residency_fitter.h"
#include "flyx/kv_storage.h"
#include "nlohmann/json.hpp"

namespace flyx {
namespace {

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
                             {"drafter_freed", c.drafter_freed}, {"lent_scratch", c.lent_scratch}}},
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
  if (c.lent_scratch) j["hypothetical"] = true;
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

nlohmann::ordered_json offload_candidate_json(const plan::OffloadCandidate& p) {
  nlohmann::ordered_json j{{"candidate_id", p.candidate_id},
                           {"gpu_layers", p.gpu_layers},
                           {"gpu_experts_per_layer", p.gpu_experts_per_layer},
                           {"rows_per_pass", p.rows_per_pass}};
  // P5: shadow telemetry strings keep "passes" and "layer_major" for
  // compatibility. Omitted only via empty top_candidates (default OFF JSON
  // stays byte-for-byte unchanged); when a candidate is present its order and
  // path are explicit, never defaulted in shadow.
  j["order"] =
      p.order == plan::PrefillOrder::layer_by_layer ? nlohmann::ordered_json("layer_major")
                                                   : nlohmann::ordered_json("passes");
  if (p.cold_path == plan::ColdExpertPath::cpu)
    j["cold_path"] = "cpu";
  else if (p.cold_path == plan::ColdExpertPath::gpu_and_cpu)
    j["cold_path"] = "gpu_and_cpu";
  else
    j["cold_path"] = "gpu_reads_ram";
  // Totals are absent (null, never 0) where a pass lacked a wall or compute quote.
  j["whole_ms"] = p.whole_ms ? nlohmann::ordered_json(*p.whole_ms) : nlohmann::ordered_json(nullptr);
  j["prefill_ms"] = p.prefill_ms ? nlohmann::ordered_json(*p.prefill_ms) : nlohmann::ordered_json(nullptr);
  j["decode_ms"] = p.decode_ms;
  j["switch_ms"] = p.switch_ms;
  j["link_bytes"] = p.link_bytes;
  j["partial_link_ms"] = p.partial_link_ms;
  j["covered"] = p.covered;
  j["compute_quoted"] = p.compute_quoted;
  j["workspace_quoted"] = p.workspace_quoted;
  j["timing_looks_wrong"] = p.timing_looks_wrong;
  return j;
}

nlohmann::ordered_json timing_anomaly_kind_json(plan::StartupMeasurements::Kind kind) {
  using Kind = plan::StartupMeasurements::Kind;
  switch (kind) {
    case Kind::wall_end_to_end:
      return "wall_end_to_end";
    case Kind::compute_only:
      return "compute_only";
    case Kind::compute_lower_bound:
      return "compute_lower_bound";
  }
  return "unknown";
}

nlohmann::ordered_json timing_anomaly_json(const plan::WiderIsSlower& a) {
  nlohmann::ordered_json j{{"kind", timing_anomaly_kind_json(a.kind)},
                                {"scope", a.scope},
                                {"narrower_rows", a.narrower_rows},
                                {"wider_rows", a.wider_rows},
                                {"narrower_ms_per_row", a.narrower_ms_per_row},
                                {"wider_ms_per_row", a.wider_ms_per_row}};
  j["candidate_id"] = a.candidate_id;
  j["pass_pos"] = a.pass_pos ? nlohmann::ordered_json(*a.pass_pos) : nlohmann::ordered_json(nullptr);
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
  // Model-capability flags for shadow come from the owned snapshot's model
  // (set by set_shadow_snapshot), never from a stored raw pointer here.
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
        for (bool lent : {false, true}) {
          if (lent && r <= s.prefill_chunk) continue;
          for (int prefill : {d.path, int(plan::kMapped), int(plan::kCpuPath)}) {
            plan::Candidate c;
            c.prefill_path = prefill == plan::kHybrid ? plan::kMapped : prefill;
            c.decode_path = d.path;
            c.rounds = d.rounds;
            c.gpu_order = d.gpu_order;
            c.pass_rows = r;
            c.drafter = drafter;
            c.drafter_freed = freed;
            c.lent_scratch = lent;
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
                                   c.lent_scratch ? s.prefill_chunk : c.pass_rows});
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
  snap.open_options.options = nullptr;
  shadow_snapshot_ = std::move(snap);
  shadow_generation_ = shadow_snapshot_.generation;
}

uint64_t PlanShadow::shadow_generation() const {
  std::lock_guard lock(mu_);
  return shadow_generation_;
}

void PlanShadow::bump_shadow_generation(bool invalidate_placement) {
  std::lock_guard lock(mu_);
  ++shadow_generation_;
  if (invalidate_placement) shadow_snapshot_.valid = false;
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
    out.link_rate_bytes_per_ms = *link_rate_override;
  } else if (api && api->host_copy_rate && bm) {
    double r = 0;
    if (api->host_copy_rate(bm, &r) == 0 && r > 0) out.link_rate_bytes_per_ms = r;
  }
  if (!out.link_rate_bytes_per_ms.has_value() && out.plan_facts.has_value() && out.plan_facts->link > 0) {
    out.link_rate_bytes_per_ms = double(out.plan_facts->link) / 1e3;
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
  if (gen_after != gen_before) out.valid = false;
  out.generation = gen_before;
  return out;
}

plan::InterimBackend make_shadow_interim_backend(const ShadowSnapshot& snap, const flyx_backend_api* api,
                                                 flyx_bmodel* bm) {
  plan::InterimBackend b;
  b.estimate_load = [snap]() -> std::optional<flyx_load_estimate> {
    if (!snap.load_estimate.has_value()) return std::nullopt;
    return *snap.load_estimate;
  };
  b.seq_size = [snap](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
    if (!snap.seq_size.has_value()) return std::nullopt;
    return *snap.seq_size;
  };
  b.memory = [snap]() -> std::optional<flyx_memory_info> {
    if (!snap.memory.has_value()) return std::nullopt;
    return *snap.memory;
  };
  b.host_pinned = [snap]() -> std::optional<std::pair<uint64_t, uint64_t>> {
    if (!snap.host_pinned.has_value()) return std::nullopt;
    return *snap.host_pinned;
  };
  b.link_rate_bytes_per_ms = [snap]() -> std::optional<double> {
    if (!snap.link_rate_bytes_per_ms.has_value() || !(*snap.link_rate_bytes_per_ms > 0)) return std::nullopt;
    return *snap.link_rate_bytes_per_ms;
  };
  b.workspace_quotes = [snap]() -> std::optional<std::vector<plan::MemoryNeeded::Workspace>> {
    if (!snap.workspace_bytes.has_value() || snap.rows_per_pass <= 0) return std::nullopt;
    return std::vector<plan::MemoryNeeded::Workspace>{{snap.rows_per_pass, *snap.workspace_bytes}};
  };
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
  b.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<std::pair<std::optional<uint64_t>,
                                                                                std::optional<uint64_t>>> {
    return std::nullopt;
  };
  b.os_host_room = [snap]() -> std::optional<uint64_t> {
    if (!snap.host_ram.has_value() || snap.host_ram->total == 0) return std::nullopt;
    return plan::ResidencyFitter::host_rooms(*snap.host_ram, snap.host_reserved, snap.ram_reserve,
                                             snap.host_keep_profile)
        .pinned;
  };
  b.host_pageable_room = [snap]() -> std::optional<uint64_t> {
    if (!snap.host_ram.has_value() || snap.host_ram->total == 0) return std::nullopt;
    const auto rooms = plan::ResidencyFitter::host_rooms(*snap.host_ram, snap.host_reserved, snap.ram_reserve,
                                                         snap.host_keep_profile);
    if (rooms.pageable == UINT64_MAX) return std::nullopt;
    return rooms.pageable;
  };
  return b;
}

std::string PlanShadow::layouts_text() const {
  std::string s;
  std::vector<std::string> seen;
  for (size_t i = 0; i < candidates_.size(); ++i) {
    const plan::Candidate& c = candidates_[i];
    if (c.prefill_path != c.decode_path || c.lent_scratch || c.rounds != in_.loaded_rounds || c.gpu_order) continue;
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

plan::RequestShape PlanShadow::shape_of(int prompt_start, int prompt_rows, int outputs) const {
  plan::RequestShape r;
  r.prompt_start = prompt_start;
  r.prompt_rows = prompt_rows;
  r.outputs = outputs;
  r.rows = std::max(1, int(std::lround(rows_)));
  r.tokens_per_round = tokens_per_round_;
  return r;
}

double PlanShadow::lendable(const plan::Layout& l, int reach) const {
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
                                 (c.pass_rows == chunk_ || c.lent_scratch))) {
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
    if (!c.lent_scratch || !ls[i].fits) continue;
    const double need = double(workspace_) * (double(c.pass_rows) / std::max(1, chunk_) - 1.0);
    if (lendable(ls[i], reach) < need) ls[i].fits = false;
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
  b.shadow_generation = shadow_generation_;
  b.prefill_loaned = false;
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
  // Live apply changes the running placement: stale wall timings must never
  // bind to the new placement.
  ++shadow_generation_;
  shadow_snapshot_.valid = false;
  if (verbose_)
    log::info("flyx: plan (live, epoch %llu): %s (the hybrid's unmeasured slots seeded at %d/255)",
              static_cast<unsigned long long>(epoch_), b->applied.c_str(), a.hybrid_start);
}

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
          p.fits = lendable(basis_layout_, reach) >= p.memory_bytes;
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
      p.fits = lendable(basis_layout_, reach) + double(workspace_) >= p.memory_bytes;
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
            fc.plan.pass_rows == in_.loaded_pass_rows && !fc.plan.drafter_freed && !fc.plan.lent_scratch &&
            fc.plan.rounds == in_.loaded_rounds)
          plain_current = int(plain.size());
        plain.push_back(fc);
      }
    const int pc = plan::choose(&plain, plain_current);
    if (pc >= 0) r.chosen_plain = plan::candidate_name(plain[size_t(pc)].plan);
    // Track A P1-P3 shadow (FLYX_USE_NEW_PLANNER only; default path untouched):
    // old-vs-new comparison beside the old chooser. Stage 1b freezes the
    // contract: without a real new-planner ranked result the comparison stays
    // unknown (never copying old_choice into new_choice and never reporting
    // agrees true). Track A2 P4-P6 fills new_choice/top/rejected/anomalies
    // from interim MemoryNeeded plus rank_candidates. Inactive by default
    // stays omitted from JSON.
    // P6: request-boundary shadow reuse. Builds per-request MemoryNeeded
    // quotes via the frozen InterimMemoryTable with real placement, real
    // max_ctx, real prompt_start/rows/decode span, real measured link, and a
    // shadow borrow candidate where eligible. Calls the exact same single
    // plan::rank_candidates selector as load-time shadow. Telemetry-only:
    // never moves, never invents rates or defaults, never copies old_choice.
    // plan_shadow today guarantees old-vs-new per-request comparison; after
    // Track A it guarantees nothing (tooling, deleted last).
    if (plan::use_new_planner()) {
      r.planner_comparison.active = true;
      r.planner_comparison.old_choice = r.chosen;
      r.planner_comparison.new_choice = "";
      r.planner_comparison.agrees = std::nullopt;
      r.planner_comparison.status = "unknown";
      // Copy ONE owned snapshot under mu_; backend calls and ranking run
      // without mu_ (never hold the mutex across api calls).
      const ShadowSnapshot snap = shadow_snapshot_;
      const int snap_chunk = chunk_;
      const uint64_t snap_workspace = workspace_;
      const int snap_current = current_;
      const std::vector<flyx_seq_layout> snap_placements = placements_;
      // Shared helpers (single capture, zero redundant calls): exercised for
      // L2/L3 below (results validated against the manual coherent path).
      {
        const auto read_gen = [&]() -> uint64_t {
          std::lock_guard l(mu_);
          return shadow_generation_;
        };
        ShadowSnapshot live_snap_for_check = capture_live_shadow_snapshot(
            snap, api, bm, snap_placements[size_t(std::max(0, snap_current))], snap.gpu_experts_per_layer,
            snap.rows_per_pass, snap_workspace, &f, std::nullopt, read_gen);
        plan::InterimBackend backend_for_check = make_shadow_interim_backend(live_snap_for_check, api, bm);
        (void)live_snap_for_check;
        (void)backend_for_check;
      }
      const bool snap_drafter = in_.loaded_drafter;
      const interfaces::Model* snap_model = shadow_snapshot_.model;
      lock.unlock();
      // Generation-checked, loan-aware gate: stale generation, loaned pass,
      // or invalid snapshot never binds timing to the wrong placement.
      const bool snap_ok = snap.valid && !b.prefill_loaned && b.shadow_generation == snap.generation;
      const bool have_layout =
          snap_ok && snap.gpu_layers >= 0 && snap.gpu_experts_per_layer >= 0 && snap.rows_per_pass > 0 &&
          snap_chunk > 0 && snap_current >= 0 && size_t(snap_current) < snap_placements.size() &&
          size_t(snap_current) < b.layouts.size();
      std::vector<plan::OffloadCandidate> shadow_top;
      std::vector<plan::RejectedCandidate> shadow_refused;
      std::vector<plan::WiderIsSlower> shadow_anomalies;
      std::string shadow_reason;
      bool shadow_quoted = false;
      std::optional<bool> shadow_match;
      // ONE coherent live snapshot outside mu_: memory, host, pinned, seq,
      // estimate, link_rate (each at most once, no duplicate host_copy_rate),
      // and facts are each queried once and the frozen values are returned
      // below. Never mixes load-time estimates with live calls.
      flyx_memory_info live_mem{};
      bool have_live_mem = api && api->memory && api->memory(bm, &live_mem) == 0;
      const os::HostMemory live_ram = os::host_memory();
      uint64_t live_pinned_usage = 0, live_pinned_cap = 0;
      bool have_live_pinned = api && api->host_pinned && api->host_pinned(&live_pinned_usage, &live_pinned_cap) == 0;
      flyx_seq_size live_seq{};
      bool have_live_seq = false;
      if (have_layout && api && api->seq_size) {
        flyx_seq_layout snap_seq_layout = snap_placements[size_t(snap_current)];
        snap_seq_layout.max_ctx = b.layouts[size_t(snap_current)].ctx;
        if (api->seq_size(bm, &snap_seq_layout, &live_seq) == 0) {
          have_live_seq = true;
        }
      }
      flyx_load_estimate live_est{};
      bool have_live_est = false;
      if (api && api->estimate_load && snap.model && have_live_mem) {
        const flyx_open_options oo = snap.resolved_open_options();
        if (api->estimate_load(&snap.model->desc(), &oo, live_mem.free, live_mem.total, &live_est) == 0) {
          have_live_est = true;
        }
      }
      // Link rate once, reused for backend and measured (no duplicate calls).
      double live_link_rate = 0;
      bool have_live_link = false;
      if (api && api->host_copy_rate) {
        double r = 0;
        if (api->host_copy_rate(bm, &r) == 0 && r > 0) {
          live_link_rate = r;
          have_live_link = true;
        }
      }
      if (!have_live_link && f.link > 0) {
        live_link_rate = double(f.link) / 1e3;
        have_live_link = true;
      }
      if (have_layout) {
        plan::InterimBackend shadow_backend;
        shadow_backend.estimate_load = [&, have_live_est, live_est]() -> std::optional<flyx_load_estimate> {
          if (!have_live_est) return std::nullopt;
          return live_est;
        };
        shadow_backend.seq_size = [&, have_live_seq, live_seq](
                                      const flyx_seq_layout& layout) -> std::optional<flyx_seq_size> {
          (void)layout;
          if (!have_live_seq) return std::nullopt;
          return live_seq;
        };
        shadow_backend.memory = [&, have_live_mem, live_mem]() -> std::optional<flyx_memory_info> {
          if (!have_live_mem) return std::nullopt;
          return live_mem;
        };
        shadow_backend.host_pinned = [&, have_live_pinned, live_pinned_usage, live_pinned_cap]()
            -> std::optional<std::pair<uint64_t, uint64_t>> {
          if (!have_live_pinned) return std::nullopt;
          return std::pair<uint64_t, uint64_t>{live_pinned_usage, live_pinned_cap};
        };
        shadow_backend.link_rate_bytes_per_ms = [&, have_live_link, live_link_rate]() -> std::optional<double> {
          if (!have_live_link) return std::nullopt;
          return live_link_rate;
        };
        shadow_backend.workspace_quotes = [&]() -> std::optional<std::vector<plan::MemoryNeeded::Workspace>> {
          if (snap_chunk <= 0 || snap_workspace == 0) return std::nullopt;
          return std::vector<plan::MemoryNeeded::Workspace>{{snap_chunk, snap_workspace}};
        };
        shadow_backend.plan_facts = [&]() -> std::optional<flyx_plan_facts> { return f; };
        shadow_backend.expert_cold_routes = [&](int rows) -> std::optional<std::vector<double>> {
          if (!api || !api->expert_cold_routes || !bm) return std::nullopt;
          std::vector<double> out(257, 0.0);
          const int32_t nrows = api->expert_cold_routes(bm, rows, out.data(), int(out.size()));
          if (nrows <= 0 || nrows > int(out.size())) return std::nullopt;
          out.resize(size_t(nrows));
          for (double v : out) {
            if (!std::isfinite(v) || v < 0) return std::nullopt;
          }
          if (out.empty()) return std::nullopt;
          return out;
        };
        shadow_backend.move_bytes =
            [](const plan::InterimQuoteRequest&) -> std::optional<std::pair<std::optional<uint64_t>,
                                                                            std::optional<uint64_t>>> {
          return std::nullopt;
        };
        shadow_backend.os_host_room = [&, live_ram]() -> std::optional<uint64_t> {
          if (live_ram.total == 0) return std::nullopt;
          return plan::ResidencyFitter::host_rooms(live_ram, snap.host_reserved, snap.ram_reserve, snap.host_keep_profile)
              .pinned;
        };
        shadow_backend.host_pageable_room = [&, live_ram]() -> std::optional<uint64_t> {
          if (live_ram.total == 0) return std::nullopt;
          const auto rooms = plan::ResidencyFitter::host_rooms(live_ram, snap.host_reserved, snap.ram_reserve,
                                                               snap.host_keep_profile);
          if (rooms.pageable == UINT64_MAX) return std::nullopt;
          return rooms.pageable;
        };
        plan::InterimMemoryTable shadow_table(std::move(shadow_backend));
        plan::InterimQuoteRequest normal_req;
        normal_req.layout = snap_placements[size_t(snap_current)];
        normal_req.layout.max_ctx = b.layouts[size_t(snap_current)].ctx;
        normal_req.gpu_layers = snap.gpu_layers;
        normal_req.gpu_experts_per_layer = snap.gpu_experts_per_layer;
        normal_req.rows_per_pass = snap.rows_per_pass;
        normal_req.order = snap.order;
        normal_req.cold_path = snap.cold_path;
        normal_req.kv_full_precision_rows =
            (have_live_seq && live_seq.strata_from >= 0) ? live_seq.strata_from
                                                         : b.layouts[size_t(snap_current)].strata_from;
        // Coherent current placement from the live sequence for explicit {0,0}.
        // kv_full_precision_rows above already matches live_seq so the id matches new_id.
        std::string shadow_current_id;
        bool have_shadow_current_id = false;
        if (have_live_seq && have_live_est) {
          shadow_current_id = plan::format_candidate_id(
              snap.gpu_layers, snap.gpu_experts_per_layer, live_seq.device_positions, live_seq.copies,
              normal_req.kv_full_precision_rows, snap.order, snap.cold_path, std::nullopt, snap.rows_per_pass);
          normal_req.current_candidate_id = shadow_current_id;
          have_shadow_current_id = true;
        }
        // Canonical match computed where the winning quote is in scope.
        if (const auto shadow_needed = shadow_table.memory_needed(normal_req, &shadow_reason)) {
          shadow_quoted = true;
          plan::StartupMeasurements shadow_measured;
          shadow_measured.link.bytes_per_ms = have_live_link ? live_link_rate : 0;
          // Wall timing bound to the placement that actually ran: load walls
          // plus this request's pass timings, filtered to the snap generation
          // and the normal placement. Never relabels loaned or stale timing
          // onto the post-return normal placement. No aggregate prefill_ms wall.
          for (const auto& pt : snap.wall_timings) {
            if (pt.generation != snap.generation) continue;
            if (!have_shadow_current_id || pt.candidate_id != shadow_current_id) continue;
            plan::StartupMeasurements::Quote wq;
            wq.rows = pt.rows;
            wq.ms = pt.ms;
            wq.kind = plan::StartupMeasurements::Kind::wall_end_to_end;
            wq.scope = shadow_measured.scope;
            wq.candidate_id = pt.candidate_id;
            wq.pass_pos = pt.pass_pos;
            wq.overlap_evidenced = false;
            shadow_measured.quotes.push_back(wq);
          }
          for (const auto& pt : b.pass_timings) {
            if (pt.generation != snap.generation) continue;
            if (!have_shadow_current_id || pt.candidate_id != shadow_current_id) continue;
            plan::StartupMeasurements::Quote wq;
            wq.rows = pt.rows;
            wq.ms = pt.ms;
            wq.kind = plan::StartupMeasurements::Kind::wall_end_to_end;
            wq.scope = shadow_measured.scope;
            wq.candidate_id = pt.candidate_id;
            wq.pass_pos = pt.pass_pos;
            wq.overlap_evidenced = false;
            shadow_measured.quotes.push_back(wq);
          }
          // No invented timing: empty quotes refuse correctly when evidence is missing.
          // No invented rates: shrink/grow stay 0 (unmeasured) so moves needing them refuse.
          plan::CandidateWorkload shadow_workload;
          shadow_workload.ctx = b.layouts[size_t(snap_current)].ctx;
          shadow_workload.prompt_start = prompt_start;
          shadow_workload.prompt_rows = prompt_rows;
          shadow_workload.decode_tokens = new_tokens;
          // Borrowing is not supported in PR 2: borrow quotes refuse whole.
          // Real measured decode geometry: plain only for measured single-row
          // single-token rounds on a drafter-free load; speculative yield from
          // the request's own measured rows and tokens; unknown stays unknown.
          if (!snap_drafter && rounds > 0 && decode_ms > 0 && o.rows == 1 &&
              std::fabs(o.tokens_per_round - 1.0) < 1e-9) {
            shadow_workload.plain_decode = true;
          } else if (rounds > 0 && decode_ms > 0 && o.rows >= 1 && o.tokens_per_round > 0) {
            shadow_workload.decode_rows = o.rows;
            shadow_workload.tokens_per_round = o.tokens_per_round;
          }
          // Real model flags from the loaded model (never guessed).
          if (snap.model) {
            const flyx_model_desc& desc = snap.model->desc();
            for (int i = 0; i < desc.n_blocks; ++i) {
              if (desc.blocks[i].kind == FLYX_BLOCK_GDN) shadow_workload.has_gated_delta_net = true;
              if (desc.blocks[i].kind == FLYX_BLOCK_PLE) shadow_workload.has_per_layer_embeddings = true;
              if (desc.blocks[i].kind == FLYX_BLOCK_HC) shadow_workload.has_hyper_connections = true;
              if (desc.blocks[i].kind == FLYX_BLOCK_ATTN && desc.blocks[i].attn.has_indexer)
                shadow_workload.has_attention_indexer = true;
            }
            if (snap_drafter) shadow_workload.has_special_drafter = true;
          }
          plan::ChosenCandidate shadow_current;
          if (have_shadow_current_id && have_live_est) {
            shadow_current.present = true;
            shadow_current.candidate_id = shadow_current_id;
            shadow_current.gpu_layers = snap.gpu_layers;
            shadow_current.gpu_experts_per_layer = snap.gpu_experts_per_layer;
            shadow_current.device_bytes = live_est.weights_bytes;
          } else {
            shadow_current.present = false;
          }
          shadow_top = plan::rank_candidates(*shadow_needed, shadow_measured, shadow_workload, shadow_current,
                                             &shadow_refused, &shadow_anomalies);
          // Canonical comparison where the winning quote is in scope.
          if (!shadow_top.empty()) {
            const plan::MemoryNeeded::CandidateQuote* win = nullptr;
            for (const auto& qc : shadow_needed->candidates) {
              if (qc.candidate_id == shadow_top.front().candidate_id) {
                win = &qc;
                break;
              }
            }
            if (win && r.choice >= 0 && size_t(r.choice) < r.matched.size()) {
              shadow_match = canonical_placements_match(r.matched[size_t(r.choice)], snap.gpu_layers,
                                                        snap.gpu_experts_per_layer, plan::PrefillOrder::pass_by_pass,
                                                        *win);
            } else {
              shadow_match = std::nullopt;
            }
          } else {
            shadow_match = std::nullopt;
          }
        }
      }
      lock.lock();
      if (have_layout && shadow_quoted) {
        r.top_candidates = shadow_top;
        r.rejected_candidates = shadow_refused;
        r.wider_is_slower = shadow_anomalies;
        if (!shadow_top.empty()) {
          r.planner_comparison.new_choice = shadow_top.front().candidate_id;
          r.planner_comparison.agrees = shadow_match;
          if (!shadow_match.has_value()) {
            r.planner_comparison.status = "unknown";
          } else {
            r.planner_comparison.status = *shadow_match ? "agrees" : "differs";
          }
        } else {
          r.planner_comparison.new_choice = "";
          r.planner_comparison.agrees = std::nullopt;
          r.planner_comparison.status = "unavailable";
        }
      } else {
        r.planner_comparison.status = "unavailable";
      }
    }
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

std::optional<bool> canonical_placements_match(const plan::Forecast& old_choice, int old_gpu_layers,
                                               int old_gpu_experts, plan::PrefillOrder old_order,
                                               const plan::MemoryNeeded::CandidateQuote& new_quote) {
  if (old_gpu_layers < 0 || old_gpu_experts < 0) return std::nullopt;
  if (old_choice.plan.prefill_path != old_choice.plan.decode_path) return false;
  plan::ColdExpertPath old_cold;
  switch (old_choice.plan.prefill_path) {
    case plan::kMapped:
      old_cold = plan::ColdExpertPath::gpu_reads_ram;
      break;
    case plan::kHybrid:
      old_cold = plan::ColdExpertPath::gpu_and_cpu;
      break;
    case plan::kCpuPath:
      old_cold = plan::ColdExpertPath::cpu;
      break;
    default:
      return std::nullopt;
  }
  // PR 2 never lends: a lent old plan can never equal an unborrowed quote.
  if (old_choice.plan.lent_scratch) return false;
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
      if (f.feasible && !f.plan.lent_scratch && f.plan.decode_path == path && (!best || f.whole_ms < best->whole_ms))
        best = &f;
    if (best) row(*best);
  }
  // rank_candidates' top candidates (P0: recorded only, empty until P1 wires the load path).
  // P5: order uses shadow strings "passes" and "layer_major" for compatibility.
  for (const auto& p : r.top_candidates) {
    const char* order_str = p.order == plan::PrefillOrder::layer_by_layer ? "layer_major" : "passes";
    if (p.whole_ms) {
      std::snprintf(buf, sizeof(buf),
                    " | candidate %s (%s): whole %.0f ms (prefill %.0f, decode %.0f, switch %.0f)%s%s%s", p.candidate_id.c_str(),
                    order_str, *p.whole_ms, p.prefill_ms ? *p.prefill_ms : 0.0, p.decode_ms, p.switch_ms,
                    p.compute_quoted ? "" : " compute-unquoted", p.covered ? "" : " exposed-or-unknown",
                    p.timing_looks_wrong ? " timing-looks-wrong" : "");
    } else {
      std::snprintf(buf, sizeof(buf),
                    " | candidate %s (%s): partial, link %.0f ms + decode %.0f + switch %.0f (compute unquoted)",
                    p.candidate_id.c_str(), order_str, p.partial_link_ms, p.decode_ms, p.switch_ms);
    }
    s += buf;
  }
  if (!r.rejected_candidates.empty()) {
    std::snprintf(buf, sizeof(buf), " | candidate refused %llu", static_cast<unsigned long long>(r.rejected_candidates.size()));
    s += buf;
  }
  if (!r.wider_is_slower.empty()) {
    std::snprintf(buf, sizeof(buf), " | candidate timing anomalies %llu",
                  static_cast<unsigned long long>(r.wider_is_slower.size()));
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
  // P0's selector fields stay out of the default record until they carry
  // data: an empty top_candidates/rejected_candidates/wider_is_slower emits no key, so the default
  // telemetry payload is unchanged while P1 has not wired the load path.
  if (!r.top_candidates.empty()) {
    nlohmann::ordered_json candidates = nlohmann::ordered_json::array();
    for (const auto& p : r.top_candidates) candidates.push_back(offload_candidate_json(p));
    j["top_candidates"] = candidates;
  }
  if (!r.rejected_candidates.empty()) {
    nlohmann::ordered_json refusals = nlohmann::ordered_json::array();
    for (const auto& f : r.rejected_candidates)
      refusals.push_back({{"candidate_id", f.candidate_id}, {"reason", f.reason}});
    j["rejected_candidates"] = refusals;
  }
  if (!r.wider_is_slower.empty()) {
    nlohmann::ordered_json anomalies = nlohmann::ordered_json::array();
    for (const auto& a : r.wider_is_slower) anomalies.push_back(timing_anomaly_json(a));
    j["wider_is_slower"] = anomalies;
  }
  // PlannerComparison stays out of the default record until it carries data:
  // inactive (active=false) emits no key, so default telemetry is unchanged.
  // Opt-in without a real pick emits status unknown (or unavailable), null
  // new_choice, and null agrees; a real comparison emits agrees or differs
  // with a boolean.
  if (r.planner_comparison.active) {
    j["planner_comparison"] = {
        {"old_choice", r.planner_comparison.old_choice.empty() ? nlohmann::ordered_json(nullptr)
                                                               : nlohmann::ordered_json(r.planner_comparison.old_choice)},
        {"new_choice", r.planner_comparison.new_choice.empty() ? nlohmann::ordered_json(nullptr)
                                                               : nlohmann::ordered_json(r.planner_comparison.new_choice)},
        {"agrees", r.planner_comparison.agrees.has_value()
                       ? nlohmann::ordered_json(*r.planner_comparison.agrees)
                       : nlohmann::ordered_json(nullptr)},
        {"status", r.planner_comparison.status}};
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
        if (r.matched[i].feasible && !r.matched[i].plan.lent_scratch && r.matched[i].plan.decode_path == path &&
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
