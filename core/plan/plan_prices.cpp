// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan prices (2D offload, Section 5 Fifth Revision): definitions.
// See plan_prices.h and docs/design/offload-plan.md Section 5.
#include "core/plan/plan_prices.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "core/plan/layer_inputs.h"
#include "core/plan/plan_facts.h"

namespace flyx::plan {

namespace {

constexpr size_t kMaxAffinePieces = 48;
constexpr int kMaxResiduePrefixCtx = 8192;
constexpr int kMaxInlineNonAffineSlice = 64;

double sum_int_range64(int64_t lo, int64_t hi) noexcept {
  if (hi < lo) return 0.0;
  const int64_t n = hi - lo + 1;
  return 0.5 * double(n) * double(lo + hi);
}

double accum_gqa_pairs_gpu_only(int64_t p, int64_t r, int64_t sw) noexcept {
  if (r <= 0) return 0.0;
  const int64_t A = p + 1;
  const int64_t B = p + r;
  if (sw <= 0 || B <= sw) return sum_int_range64(A, B);
  if (A >= sw) return double(r) * double(sw);
  return sum_int_range64(A, sw - 1) + double(B - sw + 1) * double(sw);
}

bool eval_fused_fast_profile(const FusedFastProfile& fast, const TimeSource& ts, int cpu_threads,
                             const WorkKey& key, SessionKvState session_kv, const BakedState& baked, double& pass_ms_out,
                             double& noise_ms_out, bool& proven_out) noexcept {
  if (!fast.valid || key.requests.empty()) return false;
  for (const auto& req : key.requests) {
    if (req.rows <= 0 || session_kv.get(req.session).filled < 0) return false;
  }
  double total_ms = fast.fixed_ms;
  double total_noise = fast.fixed_noise_ms;
  bool all_proven = fast.all_proven;
  bool has_est = fast.has_estimates;
  const int r = key.rows;
  for (const auto& term : fast.attn_terms) {
    double gpu_pairs = 0.0;
    for (const auto& req : key.requests) {
      const int64_t filled = session_kv.get(req.session).filled;
      if (filled > int64_t(term.min_dev_pos) - req.rows) return false;
      gpu_pairs += accum_gqa_pairs_gpu_only(filled, req.rows, term.sliding_window);
    }
    const double axis = gpu_pairs * term.flops_per_pair;
    const StageBound sb =
        ts.stage_ms_by_bucket_index(term.bucket_index, term.template_stage, axis, cpu_threads, r, 0, r, false);
    if (!sb.ok || !(sb.ms > 0.0)) return false;
    if (sb.sample_count < 2) has_est = true;
    for (int i = 0; i < term.layer_count; ++i) {
      total_ms += sb.ms;
      total_noise += sb.noise_ms;
    }
  }
  (void)baked;
  pass_ms_out = total_ms;
  noise_ms_out = total_noise;
  proven_out = all_proven && !has_est;
  return true;
}

void build_fused_candidate_cache(const BakedState& baked, const PassPricer& bp, const MoveCost& bm,
                                 const PlanTrafficOverlay* qc,
                                 std::span<const interfaces::LayerPlacementInput> layer_inputs,
                                 FusedCandidateEntry& entry, size_t& max_stages_out, bool build_fast_profile) {
  const int n_layers = baked.layer_count();
  const int r = entry.plan.rows_per_pass;
  if (n_layers <= 0 || baked.session_kv_layouts.empty() || r < 1 || r > FLYX_MAX_ROWS) return;

  std::vector<int> min_dev_per_layer(size_t(n_layers), std::numeric_limits<int>::max());
  bool any_mirror = false;
  for (size_t s = 0; s < baked.session_kv_layouts.size(); ++s) {
    const auto& kv = baked.session_kv_layouts[s];
    for (int l = 0; l < n_layers; ++l) {
      const int dp = (size_t(l) < kv.size()) ? kv[size_t(l)] : 0;
      min_dev_per_layer[size_t(l)] = std::min(min_dev_per_layer[size_t(l)], dp);
      if (s < baked.session_kv_mirror_to_host.size() && size_t(l) < baked.session_kv_mirror_to_host[s].size() &&
          baked.session_kv_mirror_to_host[s][size_t(l)]) {
        any_mirror = true;
      }
    }
  }
  int min_pos_dev = std::numeric_limits<int>::max();
  for (int dp : min_dev_per_layer) {
    if (dp > 0) min_pos_dev = std::min(min_pos_dev, dp);
  }
  if (min_pos_dev == std::numeric_limits<int>::max()) min_pos_dev = 0;

  std::vector<interfaces::LayerWork> lw_0, lw_hi;
  RequestShape req{r, 0};
  PassShape ps_0{0, r, WorkPhase::decode, 0, std::span<const RequestShape>(&req, 1)};
  const int hi_ctx = std::max(0, min_pos_dev - r);
  const SessionKv hi_kv[] = {{0, hi_ctx}};
  PassShape ps_hi{0, r, WorkPhase::decode, 0, std::span<const RequestShape>(&req, 1)};
  ps_hi.session_kv = {hi_kv};
  if (!bp.build_single_pass_work(entry.plan, ps_0, qc, lw_0, nullptr, nullptr)) return;
  if (!bp.build_single_pass_work(entry.plan, ps_hi, qc, lw_hi, nullptr, nullptr)) return;
  for (const auto& lw : lw_0) max_stages_out = std::max(max_stages_out, lw.stages.size());
  for (const auto& lw : lw_hi) max_stages_out = std::max(max_stages_out, lw.stages.size());

  bp.build_cached_program_layout(entry.plan, layer_inputs, entry.placement_id, lw_0, lw_hi, entry.class_cache);
  if (!build_fast_profile || !entry.class_cache.valid || entry.class_cache.has_any_measured_blocks || any_mirror) {
    return;
  }
  if (qc) {
    for (const auto& t : qc->independent_transfers) {
      if (t.applies && t.bytes > 0 && t.phase == MemoryNeeded::CandidateQuote::Phase::decode) return;
    }
  }
  for (const auto& li : layer_inputs) {
    if (li.write_kv_to_host || li.has_host_kv_copy || li.cpu_kv_begin != li.cpu_kv_end || li.stream_weights) return;
  }

  FusedFastProfile fp;
  fp.valid = true;
  for (size_t c = 0; c < entry.class_cache.classes.size(); ++c) {
    const auto& cls = entry.class_cache.classes[c];
    const int rep = cls.representative_layer;
    const auto& a = lw_0[size_t(rep)];
    const auto& b = lw_hi[size_t(rep)];
    if (!a.valid || !b.valid || a.stages.size() != b.stages.size() ||
        a.routing_counted_by == interfaces::BytesCountedBy::estimate ||
        b.routing_counted_by == interfaces::BytesCountedBy::estimate ||
        a.access_pattern_counted_by == interfaces::BytesCountedBy::estimate ||
        b.access_pattern_counted_by == interfaces::BytesCountedBy::estimate ||
        a.cpu_attention_pairs != 0.0 || b.cpu_attention_pairs != 0.0) {
      return;
    }
    double c_fixed_ms = 0.0;
    double c_fixed_noise = 0.0;
    for (size_t si = 0; si < a.stages.size(); ++si) {
      const auto& s0 = a.stages[si];
      const auto& s1 = b.stages[si];
      if (s0.device != interfaces::WorkStage::Device::gpu || s0.waits_for_weight_buffer ||
          s0.releases_weight_buffer || s0.is_expert_hold_upload || s0.releases_expert_hold ||
          s0.needs_host_bounce || s0.needs_sync || s0.dims.qsa_keep > 0) {
        return;
      }
      if (s1.device != s0.device || s1.kernel != s0.kernel || s1.precision != s0.precision || !(s1.dims == s0.dims)) {
        return;
      }
      const double w0 = stage_work(s0);
      const double w1 = stage_work(s1);
      int32_t b_idx = cls.find_bucket_index(s0);
      if (b_idx < 0) b_idx = bp.time_source().resolve_stage_bucket_index(s0, baked.cpu_threads);
      if (std::fabs(w0 - w1) <= 1e-9 && std::fabs(s0.bytes - s1.bytes) <= 1e-9 &&
          std::fabs(s0.flops - s1.flops) <= 1e-9) {
        if (!(w0 > 0.0)) continue;
        const int st_match_rows = s0.measurement_rows > 0 ? s0.measurement_rows : r;
        const StageBound sb =
            bp.time_source().stage_ms_by_bucket_index(b_idx, s0, w0, baked.cpu_threads, st_match_rows, 0, r, false);
        if (!sb.ok) {
          if (s0.stage_id == "kv_writeback" && s0.kernel.empty() && !(s0.flops > 0.0)) continue;
          return;
        }
        if ((s0.bytes > 0 || s0.flops > 0) && !(sb.ms > 0.0)) return;
        if (sb.sample_count < 2) fp.has_estimates = true;
        c_fixed_ms += sb.ms;
        c_fixed_noise += sb.noise_ms;
      } else if (s0.stage_id == "attn_gpu" && a.gpu_attention_pairs > 0.0 && b.gpu_attention_pairs > 0.0 &&
                 s0.flops > 0.0 && s1.flops > 0.0 && b_idx >= 0) {
        const double fpp0 = s0.flops / a.gpu_attention_pairs;
        const double fpp1 = s1.flops / b.gpu_attention_pairs;
        if (std::fabs(fpp0 - fpp1) > 1e-6 * std::max(1.0, fpp0)) return;
        FusedAttnTerm term;
        term.layer_count = cls.layer_count;
        term.bucket_index = b_idx;
        term.sliding_window = s0.dims.sliding_window;
        term.min_dev_pos = min_dev_per_layer[size_t(rep)];
        term.flops_per_pair = fpp0;
        term.template_stage = s0;
        fp.attn_terms.push_back(std::move(term));
      } else {
        return;
      }
    }
    for (int k = 0; k < cls.layer_count; ++k) {
      fp.fixed_ms += c_fixed_ms;
      fp.fixed_noise_ms += c_fixed_noise;
    }
  }

  // Self-verify exact parity against price_detailed on BOTH boundary points.
  PassPricerScratch ver_sc;
  ver_sc.reserve(1, size_t(n_layers), 0, std::max<size_t>(16, max_stages_out), 1);
  std::vector<PassShape> ver_pbuf;
  for (int test_ctx : {0, hi_ctx}) {
    RequestShape rq{r, 0};
    const SessionKv test_kv[] = {{0, test_ctx}};
    WorkKey wk = make_work_key(std::span<const RequestShape>(&rq, 1));
    const UnitPriceBreakdown ref = price_detailed(baked, entry.plan, wk, {test_kv}, bp, bm, baked.split_rules, false, qc,
                                                  &ver_sc, &ver_pbuf, &entry.move, layer_inputs, &entry.placement_id);
    double f_pass = 0.0, f_noise = 0.0;
    bool f_prov = false;
    if (!ref.total.ok || !eval_fused_fast_profile(fp, bp.time_source(), baked.cpu_threads, wk, {test_kv}, baked, f_pass, f_noise,
                                                  f_prov) ||
        f_prov != ref.total.proven || std::fabs(f_pass - ref.pass_ms) > 1e-9 * std::max(1.0, ref.pass_ms)) {
      return;
    }
  }
  entry.fast = std::move(fp);
}

bool has_cached_graph_shape(const BakedState& baked, const OffloadPlan& target) {
  for (const auto& p : baked.cached_graph_plans) {
    if (same_plan_graph_shape(p, target)) {
      return true;
    }
  }
  return false;
}

bool same_residency_vec(const std::vector<LayerResidency>& res, const OffloadPlan& plan) {
  if (res.empty() || res.size() != plan.layers.size()) return false;
  for (size_t l = 0; l < res.size(); ++l) {
    if (res[l].dense_on_device != plan.layers[l].dense_on_device ||
        res[l].resident_experts != plan.layers[l].resident_experts) {
      return false;
    }
  }
  return true;
}

PrecomputedMove precompute_move(const BakedState& baked, const OffloadPlan& plan, const MoveCost& moves,
                                const PlanTrafficOverlay* quote, const PlanFacts* facts, const PlanState* state,
                                bool allow_ideal_pcie, std::string* missing_out = nullptr) {
  PrecomputedMove pm;
  if (facts && state && (plan.sub_rows || !quote || !quote->use_baked_move_bill)) {
    const PricedTime m_out =
        moves.price_move_list(plan.moves_before, *facts, *state, &plan, true, allow_ideal_pcie);
    if (!m_out.ok) {
      pm.missing = m_out.missing;
      if (missing_out) *missing_out = m_out.missing;
      return pm;
    }
    const PricedTime m_back =
        moves.price_move_list(plan.moves_after, *facts, *state, nullptr, false, allow_ideal_pcie);
    if (!m_back.ok) {
      pm.missing = m_back.missing;
      if (missing_out) *missing_out = m_back.missing;
      return pm;
    }
    pm.ok = true;
    pm.proven = m_out.proven && m_back.proven;
    pm.move_out_ms = m_out.ms;
    pm.move_back_ms = m_back.ms;
    pm.move_out_noise_ms = m_out.noise_ms;
    pm.move_back_noise_ms = m_back.noise_ms;
    const auto changes_dense = [](const MoveList& list) {
      return std::any_of(list.steps.begin(), list.steps.end(), [](const MoveStep& s) {
        return s.action == MoveStep::Action::drop_dense_layer || s.action == MoveStep::Action::bring_in_dense_layer;
      });
    };
    if (plan.sub_rows && (changes_dense(plan.moves_before) || changes_dense(plan.moves_after))) {
      const auto capture = moves.time_source()->graph_capture_ms();
      if (!capture.ok) {
        pm.ok = false;
        pm.missing = capture.missing;
      } else {
        pm.proven = pm.proven && capture.sample_count >= 2;
        pm.move_back_ms += capture.ms;
        pm.move_back_noise_ms += capture.noise_ms;
      }
    }
    return pm;
  }
  const PricedTime m_out = moves.ms(baked, plan, quote);
  if (!m_out.ok) {
    pm.missing = m_out.missing;
    if (missing_out) *missing_out = m_out.missing;
    return pm;
  }
  const PricedTime m_back = moves.ms(plan, baked, quote);
  if (!m_back.ok) {
    pm.missing = m_back.missing;
    if (missing_out) *missing_out = m_back.missing;
    return pm;
  }
  pm.ok = true;
  pm.proven = m_out.proven && m_back.proven;
  pm.move_out_ms = m_out.ms;
  pm.move_back_ms = m_back.ms;
  pm.move_out_noise_ms = m_out.noise_ms;
  pm.move_back_noise_ms = m_back.noise_ms;
  return pm;
}

bool work_stages_equal(const std::vector<interfaces::LayerWork>& a, const std::vector<interfaces::LayerWork>& b) {
  if (a.size() != b.size()) return false;
  for (size_t l = 0; l < a.size(); ++l) {
    if (a[l].valid != b[l].valid || a[l].stages.size() != b[l].stages.size()) return false;
    for (size_t s = 0; s < a[l].stages.size(); ++s) {
      const auto& sa = a[l].stages[s];
      const auto& sb = b[l].stages[s];
      if (sa.stage_id != sb.stage_id || sa.kernel != sb.kernel || sa.device != sb.device ||
          sa.precision != sb.precision || sa.pinned_host != sb.pinned_host ||
          sa.reads_prior_pass_kv != sb.reads_prior_pass_kv ||
          sa.writes_kv_for_next_pass != sb.writes_kv_for_next_pass ||
          sa.waits_for_weight_buffer != sb.waits_for_weight_buffer ||
          sa.releases_weight_buffer != sb.releases_weight_buffer ||
          sa.weight_buffer_slot != sb.weight_buffer_slot || sa.needs_host_bounce != sb.needs_host_bounce ||
          sa.is_head_last_only != sb.is_head_last_only || sa.measurement_rows != sb.measurement_rows ||
          sa.is_expert_hold_upload != sb.is_expert_hold_upload ||
          sa.expert_hold_slot != sb.expert_hold_slot || sa.releases_expert_hold != sb.releases_expert_hold ||
          sa.expert_hold_release_mask != sb.expert_hold_release_mask ||
          sa.needs_copy_start != sb.needs_copy_start || sa.needs_sync != sb.needs_sync ||
          sa.depends_on != sb.depends_on || !(sa.dims == sb.dims) || sa.work_axis != sb.work_axis ||
          std::fabs(sa.bytes - sb.bytes) > 1e-6 || std::fabs(sa.flops - sb.flops) > 1e-6) {
        return false;
      }
    }
  }
  return true;
}

bool layer_inputs_equivalent(const interfaces::LayerPlacementInput& a, const interfaces::LayerPlacementInput& b,
                             int layer_experts) {
  const bool no_cold = (layer_experts <= 0) || (a.cold_expert_indices.empty() && b.cold_expert_indices.empty());
  if (!no_cold && a.cold_path != b.cold_path) return false;
  if (!no_cold && a.cold_access_mode != b.cold_access_mode) return false;
  return a.dense_on_device == b.dense_on_device &&
         a.gpu_experts == b.gpu_experts && a.cold_expert_indices == b.cold_expert_indices &&
         a.gpu_kv_positions == b.gpu_kv_positions && a.cpu_kv_begin == b.cpu_kv_begin &&
         a.cpu_kv_end == b.cpu_kv_end && a.write_kv_to_host == b.write_kv_to_host &&
         a.has_host_kv_copy == b.has_host_kv_copy &&
         std::fabs(a.host_kv_copy_bytes_per_pos - b.host_kv_copy_bytes_per_pos) <= 1e-9 &&
         std::fabs(a.kv_bytes_per_pos - b.kv_bytes_per_pos) <= 1e-9 &&
         a.stream_weights == b.stream_weights && a.weight_on_disk == b.weight_on_disk &&
         a.weight_pageable_host == b.weight_pageable_host && a.weight_buffer_slot == b.weight_buffer_slot &&
         a.has_head_last_only == b.has_head_last_only &&
         a.weight_upload_bytes == b.weight_upload_bytes && a.host_staging_bytes == b.host_staging_bytes &&
         a.disk_read_bytes == b.disk_read_bytes &&
         a.separate_gate_up == b.separate_gate_up &&
         a.cpu_cold_share == b.cpu_cold_share &&
         std::fabs(a.staged_gate_bytes - b.staged_gate_bytes) <= 1e-6 &&
         std::fabs(a.staged_up_bytes - b.staged_up_bytes) <= 1e-6 &&
         std::fabs(a.staged_down_bytes - b.staged_down_bytes) <= 1e-6;
}

std::string build_layer_signature_key(const interfaces::LayerWork& lw, const interfaces::LayerPlacementInput& in,
                                      const LayerStatic& st, std::vector<std::string>* scopes_out) {
  std::string key;
  key.reserve(384);
  key += "k=" + std::to_string(int(st.kind)) + ";sr=" + std::to_string(st.shared_residency_layer) +
         ";dd=" + std::to_string(in.dense_on_device ? 1 : 0) +
         ";exp=" + std::to_string(st.experts) + ";tk=" + std::to_string(st.top_k) +
         ";res=" + std::to_string(in.gpu_experts.size()) +
         ";gkv=" + std::to_string(in.gpu_kv_positions) +
         ";ckv=" + std::to_string(in.cpu_kv_begin) + ":" + std::to_string(in.cpu_kv_end) +
         ";cp=" + std::to_string(int(in.cold_path)) + ";cm=" + std::to_string(int(in.cold_access_mode)) +
         ";sw=" + std::to_string(in.stream_weights ? 1 : 0) +
         ";wd=" + std::to_string(in.weight_on_disk ? 1 : 0) +
         ";wp=" + std::to_string(in.weight_pageable_host ? 1 : 0) +
         ";hk=" + std::to_string(in.has_host_kv_copy ? 1 : 0) +
         ";wk=" + std::to_string(in.write_kv_to_host ? 1 : 0) +
         ";hl=" + std::to_string(in.has_head_last_only ? 1 : 0) + "|";
  if (scopes_out) scopes_out->clear();
  for (const auto& s : lw.stages) {
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "%s:%s:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%d:%.0f:%.0f:%.0f:%.0f:%.0f:%.0f:%.0f:%.0f:%.0f:%.0f:%.0f:%.0f:%.0f;",
        s.stage_id.c_str(), s.kernel.c_str(), int(s.device), int(s.precision),
        s.dims.hidden, s.dims.inter, s.dims.n_heads, s.dims.n_kv, s.dims.head_dim,
        s.dims.sliding_window, s.dims.recurrent ? 1 : 0, s.dims.gdn_nk, s.dims.gdn_nv,
        s.dims.gdn_dk, s.dims.gdn_dv, s.dims.gdn_conv, s.dims.n_experts,
        s.reads_prior_pass_kv ? 1 : 0, s.dims.weight_storage_block, s.measurement_rows, s.bytes,
        s.dims.attn_qkv_bytes, s.dims.attn_o_bytes, s.dims.attn_index_bytes,
        s.dims.dense_ffn_bytes, s.dims.moe_router_bytes, s.dims.moe_expert_one_bytes,
        s.dims.moe_shared_bytes, s.dims.gdn_proj_bytes, s.dims.gdn_conv_bytes,
        s.dims.gdn_out_bytes, s.dims.hc_mix_bytes, s.dims.ple_bytes);
    key += buf;
    if (scopes_out) {
      std::string sc = (s.kernel.empty() ? s.stage_id : s.kernel) + "/" + device_name(s.device) + "/" +
                       dtype_name(s.precision);
      scopes_out->push_back(std::move(sc));
    }
  }
  return key;
}

// Check whether there exists a single source-to-sink path tight at BOTH P0 and P1
// (exact tight-edge intersection T(p0) \cap T(p1) in O(V+E)).
bool find_common_witness_path(const PassAffineProbe& p0, const PassAffineProbe& p1,
                              std::vector<int>& witness_out) {
  witness_out.clear();
  const size_t N = p0.events.size();
  if (N == 0 || p1.events.size() != N || p0.edges.size() != p1.edges.size()) return false;
  std::vector<uint8_t> reach(N, 0);
  std::vector<int> parent(N, -1);
  for (size_t i = 0; i < N; ++i) {
    if (p0.node_is_crit_source[i] && p1.node_is_crit_source[i]) reach[i] = 1;
  }
  // Edges are already sorted by (u, v) with u < v in topo order.
  for (size_t e = 0; e < p0.edges.size(); ++e) {
    if (!p0.edge_tight[e] || !p1.edge_tight[e]) continue;
    const auto [u, v] = p0.edges[e];
    if (reach[size_t(u)] && !reach[size_t(v)]) {
      reach[size_t(v)] = 1;
      parent[size_t(v)] = u;
    }
  }
  int sink = -1;
  for (size_t i = 0; i < N; ++i) {
    if (reach[i] && p0.node_is_crit_sink[i] && p1.node_is_crit_sink[i]) {
      sink = int(i);
      break;
    }
  }
  if (sink < 0) return false;
  int cur = sink;
  while (cur >= 0) {
    witness_out.push_back(cur);
    if (p0.node_is_crit_source[size_t(cur)] && p1.node_is_crit_source[size_t(cur)]) break;
    cur = parent[size_t(cur)];
  }
  std::reverse(witness_out.begin(), witness_out.end());
  return !witness_out.empty();
}

void count_witness_transfers(const PassAffineProbe& probe, const std::vector<int>& witness,
                             int& exposed_out, int& hidden_out) {
  exposed_out = 0;
  hidden_out = 0;
  std::vector<uint8_t> on_witness(probe.events.size(), 0);
  for (int idx : witness) {
    if (idx >= 0 && size_t(idx) < on_witness.size()) on_witness[size_t(idx)] = 1;
  }
  for (size_t i = 0; i < probe.events.size(); ++i) {
    if (!probe.events[i].is_transfer) continue;
    if (on_witness[i] || probe.events[i].is_exposed_transfer) {
      ++exposed_out;
    } else {
      ++hidden_out;
    }
  }
}

bool probes_same_structure_and_affine_leaves(const PassAffineProbe& a, const PassAffineProbe& b,
                                             const PassAffineProbe* mid, double frac_mid) {
  const size_t N = a.events.size();
  if (N == 0 || b.events.size() != N || a.edges != b.edges) return false;
  if (mid && (mid->events.size() != N || mid->edges != a.edges)) return false;
  for (size_t i = 0; i < N; ++i) {
    const auto& ea = a.events[i];
    const auto& eb = b.events[i];
    if (ea.layer != eb.layer || ea.stage_idx != eb.stage_idx || ea.device != eb.device ||
        ea.slot != eb.slot || ea.scope_hash != eb.scope_hash || ea.seg_tag != eb.seg_tag) {
      return false;
    }
    const double w_tol = 1e-8 * std::max(1.0, std::max(std::fabs(ea.work), std::fabs(eb.work)));
    const double d_tol = 1e-8 * std::max(1.0, std::max(std::fabs(ea.dur), std::fabs(eb.dur)));
    if (std::fabs(eb.work - ea.work) > w_tol || std::fabs(eb.dur - ea.dur) > d_tol) {
      // Point-hit segment (seg_tag == 1) or zero-width segment cannot span varying work.
      if (ea.seg_tag == 1 || ea.seg_tag == 4) return false;
      const double seg_tol = 1e-9 * std::max(1.0, std::max(std::fabs(ea.work), std::fabs(eb.work)));
      if (eb.work < ea.seg_w_lo - seg_tol || eb.work > ea.seg_w_hi + seg_tol ||
          ea.work < eb.seg_w_lo - seg_tol || ea.work > eb.seg_w_hi + seg_tol) {
        return false;
      }
    }
    if (mid) {
      const auto& em = mid->events[i];
      if (em.layer != ea.layer || em.stage_idx != ea.stage_idx || em.device != ea.device ||
          em.slot != ea.slot || em.scope_hash != ea.scope_hash || em.seg_tag != ea.seg_tag) {
        return false;
      }
      const double exp_w = ea.work + frac_mid * (eb.work - ea.work);
      const double exp_d = ea.dur + frac_mid * (eb.dur - ea.dur);
      if (std::fabs(em.work - exp_w) > w_tol || std::fabs(em.dur - exp_d) > d_tol) {
        return false;
      }
    }
  }
  return true;
}

// Evaluates a single pass at (p, width) from a CompiledWidthProfile.
// Returns: 1 = priced (ms_out/noise_out set), 0 = needs on_demand pricer call, -1 = unpriceable.
int eval_profile_single(const CompiledWidthProfile& prof, int p, double& ms_out, double& noise_out,
                        int& ops_out, int* exposed_out = nullptr, int* hidden_out = nullptr,
                        std::string* missing_out = nullptr) noexcept {
  if (!prof.valid || p < 0 || p > prof.max_p) {
    if (missing_out && missing_out->empty()) {
      *missing_out = !prof.valid ? "compiled width profile invalid" : "context position out of compiled profile range";
    }
    return -1;
  }
  if (prof.form == RunForm::certified_affine) {
    const auto& pieces = prof.pieces;
    if (pieces.empty()) {
      if (missing_out && missing_out->empty()) *missing_out = "empty certified affine profile";
      return -1;
    }
    const CertifiedAffinePiece* pc = nullptr;
    if (pieces.size() == 1) {
      ++ops_out;
      if (p >= pieces[0].p_lo && p <= pieces[0].p_hi) pc = &pieces[0];
    } else {
      size_t lo = 0, hi = pieces.size();
      while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        ++ops_out;
        if (pieces[mid].p_hi < p) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      if (lo < pieces.size() && p >= pieces[lo].p_lo && p <= pieces[lo].p_hi) {
        pc = &pieces[lo];
      }
    }
    if (!pc) {
      if (missing_out && missing_out->empty()) *missing_out = "missing certified affine piece for context";
      return -1;
    }
    if (pc->on_demand) return 0;
    if (!pc->ok || !pc->proven) {
      if (missing_out && missing_out->empty()) {
        *missing_out = pc->missing.empty() ? "unproven compiled affine piece" : pc->missing;
      }
      return -1;
    }
    ++ops_out;
    ms_out = pc->eval_ms(p);
    noise_out = pc->eval_noise(p);
    if (exposed_out) *exposed_out = pc->exposed_transfers;
    if (hidden_out) *hidden_out = pc->hidden_transfers;
    return 1;
  }
  if (prof.form == RunForm::residue_prefix) {
    const auto& pt = prof.prefix;
    if (pt.empty() || p > pt.max_p) return -1;
    ++ops_out;
    const int prev_p = p - pt.width;
    const int unp = pt.prefix_unpriceable[size_t(p)] - (prev_p >= 0 ? pt.prefix_unpriceable[size_t(prev_p)] : 0);
    if (unp > 0) return -1;
    ms_out = pt.prefix_ms[size_t(p)] - (prev_p >= 0 ? pt.prefix_ms[size_t(prev_p)] : 0.0);
    noise_out = pt.prefix_noise[size_t(p)] - (prev_p >= 0 ? pt.prefix_noise[size_t(prev_p)] : 0.0);
    return 1;
  }
  return 0;
}

// Evaluates a full-width run of `count` passes starting at `start_p` advancing by `prof.width`.
// Returns: 1 = priced, 0 = needs fallback/on-demand evaluation, -1 = unpriceable.
int eval_profile_run(const CompiledWidthProfile& prof, int start_p, int count, double& ms_out,
                     double& noise_out, int& ops_out, int* exposed_out = nullptr,
                     int* hidden_out = nullptr, std::string* missing_out = nullptr) noexcept {
  if (!prof.valid || count <= 0 || start_p < 0) {
    if (missing_out && missing_out->empty()) *missing_out = "compiled width profile invalid";
    return -1;
  }
  const int w = prof.width;
  const int last_p = start_p + (count - 1) * w;
  if (last_p > prof.max_p) {
    if (missing_out && missing_out->empty()) *missing_out = "context position out of compiled profile range";
    return -1;
  }
  if (count == 1) {
    return eval_profile_single(prof, start_p, ms_out, noise_out, ops_out, exposed_out, hidden_out, missing_out);
  }
  if (prof.form == RunForm::residue_prefix) {
    const auto& pt = prof.prefix;
    if (pt.empty() || last_p > pt.max_p) {
      if (missing_out && missing_out->empty()) *missing_out = "residue prefix table out of range";
      return -1;
    }
    ops_out += 2;
    const int prev_p = start_p - w;
    const int unp =
        pt.prefix_unpriceable[size_t(last_p)] - (prev_p >= 0 ? pt.prefix_unpriceable[size_t(prev_p)] : 0);
    if (unp > 0) return -1;
    ms_out = pt.prefix_ms[size_t(last_p)] - (prev_p >= 0 ? pt.prefix_ms[size_t(prev_p)] : 0.0);
    noise_out = pt.prefix_noise[size_t(last_p)] - (prev_p >= 0 ? pt.prefix_noise[size_t(prev_p)] : 0.0);
    return 1;
  }
  if (prof.form == RunForm::certified_affine) {
    const auto& pieces = prof.pieces;
    if (pieces.empty()) {
      if (missing_out && missing_out->empty()) *missing_out = "empty certified affine profile";
      return -1;
    }
    size_t idx = 0;
    if (pieces.size() > 1) {
      size_t lo = 0, hi = pieces.size();
      while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        ++ops_out;
        if (pieces[mid].p_hi < start_p) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      idx = lo;
    } else {
      ++ops_out;
    }
    double sum_ms = 0.0;
    double sum_noise = 0.0;
    int exp_t = 0;
    int hid_t = 0;
    int p_cur = start_p;
    int rem = count;
    while (rem > 0) {
      while (idx < pieces.size() && pieces[idx].p_hi < p_cur) ++idx;
      if (idx >= pieces.size() || p_cur < pieces[idx].p_lo) {
        if (missing_out && missing_out->empty()) *missing_out = "missing certified affine piece for context";
        return -1;
      }
      const auto& pc = pieces[idx];
      if (pc.on_demand) return 0;  // caller handles on-demand straddling pass
      if (!pc.ok || !pc.proven) {
        if (missing_out && missing_out->empty()) {
          *missing_out = pc.missing.empty() ? "unproven compiled affine piece" : pc.missing;
        }
        return -1;
      }
      const int k_in = std::min(rem, (pc.p_hi - p_cur) / w + 1);
      const int p_first = p_cur;
      const int p_last = p_cur + (k_in - 1) * w;
      ++ops_out;
      sum_ms += 0.5 * double(k_in) * (pc.eval_ms(p_first) + pc.eval_ms(p_last));
      sum_noise += 0.5 * double(k_in) * (pc.eval_noise(p_first) + pc.eval_noise(p_last));
      exp_t += k_in * pc.exposed_transfers;
      hid_t += k_in * pc.hidden_transfers;
      p_cur += k_in * w;
      rem -= k_in;
    }
    ms_out = sum_ms;
    noise_out = sum_noise;
    if (exposed_out) *exposed_out = exp_t;
    if (hidden_out) *hidden_out = hid_t;
    return 1;
  }
  return 0;
}

// Compiles a CompiledWidthProfile for one (program, width) pair using either
// Certified Affine Pieces (Section 5 Build Step 3) or Residue Prefix Sums.
CompiledWidthProfile compile_width_profile(
    const OffloadPlan& plan, const PlanTrafficOverlay* quote,
    std::span<const interfaces::LayerPlacementInput> layer_inputs, const std::string& pkey,
    const PassPricer& pricer, const BakedState& baked, int width, int ctx_max,
    bool allow_multi_pass_scalar, PassPricerScratch& scratch) {
  CompiledWidthProfile prof;
  prof.width = width;
  prof.max_p = ctx_max - width;
  if (width <= 0 || prof.max_p < 0) return prof;

  const int max_p = prof.max_p;
  auto probe_at = [&](int p) -> PassAffineProbe {
    PassShape ps;
    ps.context_pos = p;
    ps.rows = width;
    ps.phase = (width <= FLYX_MAX_ROWS) ? WorkPhase::decode : WorkPhase::prefill;
    ps.group_id = 0;
    return pricer.probe_single_pass_affine(plan, ps, quote, scratch, layer_inputs, &pkey);
  };

  // Probe endpoints first to inspect self-containedness and affine eligibility.
  const PassAffineProbe p_first = probe_at(0);
  const PassAffineProbe p_last = (max_p > 0) ? probe_at(max_p) : p_first;

  // For multi-pass full widths of layer_by_layer (when weights stream) or cross-pass-coupled
  // programs, per-pass scalar sums are NOT valid (must price groups via direct schedule).
  bool any_stream_weights = false;
  for (const auto& li : layer_inputs) {
    if (li.stream_weights) {
      any_stream_weights = true;
      break;
    }
  }
  if (allow_multi_pass_scalar &&
      ((plan.order == interfaces::PrefillOrder::layer_by_layer && any_stream_weights) ||
       (p_first.ok && !p_first.self_contained) || (p_last.ok && !p_last.self_contained))) {
    prof.form = RunForm::direct_schedule;
    prof.is_coupled = true;
    prof.valid = true;
    prof.min_pass_ms = 0.0;
    return prof;
  }

  auto build_residue_prefix = [&]() -> CompiledWidthProfile {
    CompiledWidthProfile rp;
    rp.width = width;
    rp.max_p = max_p;
    if (max_p > kMaxResiduePrefixCtx) {
      // Domain too wide for O(ctx_max) prefix table; fall back to direct schedule.
      rp.form = RunForm::direct_schedule;
      rp.valid = true;
      rp.min_pass_ms = 0.0;
      return rp;
    }
    rp.form = RunForm::residue_prefix;
    rp.prefix.width = width;
    rp.prefix.max_p = max_p;
    rp.prefix.prefix_ms.assign(size_t(max_p + 1), 0.0);
    rp.prefix.prefix_noise.assign(size_t(max_p + 1), 0.0);
    rp.prefix.prefix_unpriceable.assign(size_t(max_p + 1), 0);
    double min_ms = std::numeric_limits<double>::infinity();
    bool any_unp = false;
    for (int p = 0; p <= max_p; ++p) {
      PassShape ps;
      ps.context_pos = p;
      ps.rows = width;
      ps.phase = (width <= FLYX_MAX_ROWS) ? WorkPhase::decode : WorkPhase::prefill;
      ps.group_id = 0;
      const PricedTime pt =
          pricer.passes_time(plan, std::span<const PassShape>(&ps, 1), nullptr, quote, &scratch, layer_inputs, &pkey);
      const int prev = p - width;
      const double prev_ms = prev >= 0 ? rp.prefix.prefix_ms[size_t(prev)] : 0.0;
      const double prev_noise = prev >= 0 ? rp.prefix.prefix_noise[size_t(prev)] : 0.0;
      const int prev_unp = prev >= 0 ? rp.prefix.prefix_unpriceable[size_t(prev)] : 0;
      if (pt.ok && pt.proven) {
        rp.prefix.prefix_ms[size_t(p)] = prev_ms + pt.ms;
        rp.prefix.prefix_noise[size_t(p)] = prev_noise + pt.noise_ms;
        rp.prefix.prefix_unpriceable[size_t(p)] = prev_unp;
        min_ms = std::min(min_ms, pt.ms);
      } else {
        rp.prefix.prefix_ms[size_t(p)] = prev_ms;
        rp.prefix.prefix_noise[size_t(p)] = prev_noise;
        rp.prefix.prefix_unpriceable[size_t(p)] = prev_unp + 1;
        any_unp = true;
      }
    }
    rp.prefix.min_pass_ms = std::isfinite(min_ms) ? min_ms : 0.0;
    rp.prefix.has_any_unpriceable = any_unp;
    rp.min_pass_ms = rp.prefix.min_pass_ms;
    rp.has_any_unpriceable = any_unp;
    rp.valid = true;
    return rp;
  };

  // If shared-bandwidth allocation or block overrides disable affine eligibility
  // everywhere, immediately choose residue prefix (if self-contained) or direct schedule.
  if ((p_first.ok && !p_first.affine_eligible) || (p_last.ok && !p_last.affine_eligible)) {
    if (!allow_multi_pass_scalar || (p_first.self_contained && p_last.self_contained)) {
      return build_residue_prefix();
    }
    prof.form = RunForm::direct_schedule;
    prof.is_coupled = true;
    prof.valid = true;
    return prof;
  }

  // Collect all hard domain boundaries where primitives or branch domains can change.
  std::vector<int> split_pts;
  std::vector<std::pair<int, int>> straddle_ranges;
  auto add_pt = [&](int p) {
    if (p >= 0 && p <= max_p) split_pts.push_back(p);
  };
  auto add_boundary = [&](int b) {
    if (b <= 0 || b >= ctx_max) return;
    const int s_lo = std::max(0, b - width + 1);
    const int s_hi = std::min(max_p, b - 1);
    add_pt(b - width);
    add_pt(s_lo);
    add_pt(s_hi);
    add_pt(b);
    if (width > 1 && s_lo <= s_hi) {
      straddle_ranges.emplace_back(s_lo, s_hi);
    }
  };
  add_pt(0);
  add_pt(max_p);
  for (size_t l = 0; l < layer_inputs.size(); ++l) {
    add_boundary(layer_inputs[l].gpu_kv_positions);
  }
  {
    std::vector<interfaces::LayerWork> sw_work;
    PassShape sw_ps{0, 1, WorkPhase::decode, 0, {}};
    if (pricer.build_single_pass_work(plan, sw_ps, quote, sw_work, nullptr, nullptr)) {
      for (const auto& lw : sw_work) {
        for (const auto& st : lw.stages) {
          if (st.dims.sliding_window > 0) add_boundary(st.dims.sliding_window);
          if (st.dims.qsa_sink > 0 || st.dims.qsa_keep > 0) {
            const int qsa_cap = st.dims.qsa_sink + st.dims.qsa_keep * std::max(0, st.dims.qsa_group);
            if (qsa_cap > 0) add_boundary(qsa_cap);
          }
        }
      }
    }
  }
  {
    std::vector<int> row_e;
    std::vector<int64_t> ctx_e;
    pricer.collect_branch_points(plan, quote, width, ctx_max, row_e, ctx_e);
    for (int64_t c : ctx_e) {
      if (c >= 0 && c <= ctx_max) {
        add_boundary(int(c));
        add_pt(int(c) - 1);
        add_pt(int(c) + 1);
      }
    }
  }
  for (const auto& bp : pricer.breakpoints()) {
    if (!bp.is_rows) {
      for (int c : bp.context_lengths) {
        add_pt(c);
        add_pt(c - 1);
        add_pt(c + 1);
      }
    }
  }
  std::sort(split_pts.begin(), split_pts.end());
  split_pts.erase(std::unique(split_pts.begin(), split_pts.end()), split_pts.end());

  auto is_straddling = [&](int p0, int p1) -> bool {
    for (const auto& [slo, shi] : straddle_ranges) {
      if (p0 >= slo && p1 <= shi) return true;
    }
    return false;
  };

  // Build elementary disjoint intervals [a, b] covering [0, max_p].
  std::vector<std::pair<int, int>> intervals;
  if (split_pts.size() == 1) {
    intervals.emplace_back(split_pts[0], split_pts[0]);
  } else {
    for (size_t i = 0; i + 1 < split_pts.size(); ++i) {
      const int a = split_pts[i];
      const int b = split_pts[i + 1];
      if (i == 0) {
        intervals.emplace_back(a, b);
      } else {
        const int next_a = a + 1;
        if (next_a <= b) intervals.emplace_back(next_a, b);
      }
    }
  }

  std::vector<CertifiedAffinePiece> pieces;
  bool affine_failed_nonlinear = false;
  bool any_coupling_detected = false;

  std::unordered_map<int, PassAffineProbe> probe_cache;
  probe_cache.emplace(0, p_first);
  if (max_p > 0) probe_cache.emplace(max_p, p_last);
  auto get_probe = [&](int p) -> const PassAffineProbe& {
    auto it = probe_cache.find(p);
    if (it != probe_cache.end()) return it->second;
    return probe_cache.emplace(p, probe_at(p)).first->second;
  };

  auto emit_single_point = [&](int p) -> bool {
    if (pieces.size() >= kMaxAffinePieces) return false;
    const PassAffineProbe& pr = get_probe(p);
    if (allow_multi_pass_scalar && pr.ok && !pr.self_contained) {
      any_coupling_detected = true;
      return false;
    }
    CertifiedAffinePiece pc;
    pc.p_lo = p;
    pc.p_hi = p;
    pc.ok = pr.ok;
    pc.proven = pr.ok && pr.all_proven && !pr.has_estimates;
    pc.slope = 0.0;
    pc.intercept = pr.ms;
    pc.noise_slope = 0.0;
    pc.noise_intercept = pr.noise_ms;
    pc.min_ms = pr.ms;
    pc.witness_nodes = pr.witness_nodes;
    pc.missing = pr.fail_reason;
    if (pr.ok) count_witness_transfers(pr, pc.witness_nodes, pc.exposed_transfers, pc.hidden_transfers);
    pieces.push_back(std::move(pc));
    return true;
  };

  std::function<bool(int, int, int)> certify = [&](int p0, int p1, int depth) -> bool {
    if (pieces.size() >= kMaxAffinePieces || depth > 24) return false;
    if (p0 == p1) return emit_single_point(p0);

    const PassAffineProbe& pa = get_probe(p0);
    const PassAffineProbe& pb = get_probe(p1);
    if (allow_multi_pass_scalar && ((pa.ok && !pa.self_contained) || (pb.ok && !pb.self_contained))) {
      any_coupling_detected = true;
      return false;
    }

    if (!pa.ok || !pb.ok) {
      if (!pa.ok && !pb.ok) {
        const int mid = p0 + (p1 - p0) / 2;
        const PassAffineProbe& pm = get_probe(mid);
        if (!pm.ok) {
          CertifiedAffinePiece pc;
          pc.p_lo = p0;
          pc.p_hi = p1;
          pc.ok = false;
          pc.proven = false;
          pc.missing = pa.fail_reason.empty() ? pb.fail_reason : pa.fail_reason;
          pieces.push_back(std::move(pc));
          return true;
        }
      }
      const int mid = p0 + (p1 - p0) / 2;
      return certify(p0, mid, depth + 1) && certify(mid + 1, p1, depth + 1);
    }

    if (!pa.affine_eligible || !pb.affine_eligible) {
      affine_failed_nonlinear = true;
      return false;
    }

    const int mid = p0 + (p1 - p0) / 2;
    const PassAffineProbe* pm_ptr = (p1 - p0 >= 2) ? &get_probe(mid) : nullptr;
    if (pm_ptr) {
      if (allow_multi_pass_scalar && pm_ptr->ok && !pm_ptr->self_contained) {
        any_coupling_detected = true;
        return false;
      }
      if (!pm_ptr->ok || !pm_ptr->affine_eligible) {
        return certify(p0, mid, depth + 1) && certify(mid + 1, p1, depth + 1);
      }
    }
    const double frac_mid = (p1 > p0) ? (double(mid - p0) / double(p1 - p0)) : 0.0;

    // Check Condition (i) & (ii): fixed event set, fixed edges, affine leaves in same proved branch domain.
    const bool leaves_ok = probes_same_structure_and_affine_leaves(pa, pb, pm_ptr, frac_mid);
    if (!leaves_ok) {
      // Distinguish interior two-rule kink / regime switch vs genuine smooth nonlinearity:
      if (p1 - p0 == 1) {
        return emit_single_point(p0) && emit_single_point(p1);
      }
      // If all events share seg_tag and segment bounds at p0, pm, p1 yet work/dur is nonlinear
      // (e.g. quadratic leaf), bail to residue prefix immediately instead of burning 256 splits!
      if (pm_ptr && pa.events.size() == pb.events.size() && pm_ptr->events.size() == pa.events.size() &&
          pa.edges == pb.edges && pm_ptr->edges == pa.edges) {
        bool same_tags = true;
        bool nonlinear_leaf = false;
        for (size_t i = 0; i < pa.events.size(); ++i) {
          const auto& ea = pa.events[i];
          const auto& em = pm_ptr->events[i];
          const auto& eb = pb.events[i];
          if (ea.seg_tag != em.seg_tag || ea.seg_tag != eb.seg_tag || ea.scope_hash != eb.scope_hash) {
            same_tags = false;
            break;
          }
          const double w_tol = 1e-8 * std::max(1.0, std::max(std::fabs(ea.work), std::fabs(eb.work)));
          const double d_tol = 1e-8 * std::max(1.0, std::max(std::fabs(ea.dur), std::fabs(eb.dur)));
          const double exp_w = ea.work + frac_mid * (eb.work - ea.work);
          const double exp_d = ea.dur + frac_mid * (eb.dur - ea.dur);
          if (std::fabs(em.work - exp_w) > w_tol || std::fabs(em.dur - exp_d) > d_tol) {
            nonlinear_leaf = true;
          }
        }
        if (same_tags && nonlinear_leaf) {
          affine_failed_nonlinear = true;
          return false;
        }
      }
      // Otherwise split at the earliest two-rule kink exit or midpoint.
      int split = mid;
      if (pa.events.size() == pb.events.size()) {
        for (size_t i = 0; i < pa.events.size(); ++i) {
          const auto& ea = pa.events[i];
          const auto& eb = pb.events[i];
          if (eb.work > ea.work + 1e-9 && ea.seg_w_hi >= ea.work && ea.seg_w_hi < eb.work) {
            const double frac = (ea.seg_w_hi - ea.work) / (eb.work - ea.work);
            const int k_exit = p0 + int(std::floor(frac * double(p1 - p0)));
            if (k_exit >= p0 && k_exit < p1) split = std::min(split, k_exit);
          }
        }
      }
      if (split == p0 && p1 - p0 >= 2) {
        return emit_single_point(p0) && certify(p0 + 1, p1, depth + 1);
      }
      return certify(p0, split, depth + 1) && certify(split + 1, p1, depth + 1);
    }

    // Condition (iii): one whole source-to-sink path attains makespan at BOTH p0 and p1.
    std::vector<int> common_witness;
    if (find_common_witness_path(pa, pb, common_witness)) {
      const double slope = (pb.ms - pa.ms) / double(p1 - p0);
      const double intercept = pa.ms - slope * double(p0);
      const double n_slope = (pb.noise_ms - pa.noise_ms) / double(p1 - p0);
      const double n_intercept = pa.noise_ms - n_slope * double(p0);
      bool mid_matches = true;
      if (pm_ptr) {
        const double exp_ms = slope * double(mid) + intercept;
        const double exp_noise = n_slope * double(mid) + n_intercept;
        const double m_tol = 1e-8 * std::max(1.0, std::max(pa.ms, pb.ms));
        const double n_tol = 1e-8 * std::max(1.0, std::max(pa.noise_ms, pb.noise_ms));
        if (std::fabs(pm_ptr->ms - exp_ms) > m_tol || std::fabs(pm_ptr->noise_ms - exp_noise) > n_tol) {
          mid_matches = false;
        }
      }
      if (mid_matches) {
        CertifiedAffinePiece pc;
        pc.p_lo = p0;
        pc.p_hi = p1;
        pc.ok = true;
        pc.proven = pa.all_proven && pb.all_proven && !pa.has_estimates && !pb.has_estimates &&
                    (!pm_ptr || (pm_ptr->all_proven && !pm_ptr->has_estimates));
        pc.slope = slope;
        pc.intercept = intercept;
        pc.noise_slope = n_slope;
        pc.noise_intercept = n_intercept;
        pc.min_ms = std::min(pa.ms, pb.ms);
        pc.witness_nodes = std::move(common_witness);
        count_witness_transfers(pa, pc.witness_nodes, pc.exposed_transfers, pc.hidden_transfers);
        pieces.push_back(std::move(pc));
        return true;
      }
    }

    // Witnesses differ (e.g. interior third critical path 2-p, 1.4, p):
    // intersect the two endpoint witness lines and recurse on integer neighbors!
    if (p1 - p0 == 1) {
      return emit_single_point(p0) && emit_single_point(p1);
    }
    double a0 = pa.ms;
    double b0 = 0.0;
    for (int v : pa.witness_nodes) b0 += pb.events[size_t(v)].dur;
    double a1 = 0.0;
    for (int v : pb.witness_nodes) a1 += pa.events[size_t(v)].dur;
    double b1 = pb.ms;
    int split = mid;
    const double denom = (a0 - a1) + (b1 - b0);
    if (denom > 1e-12 && a0 >= a1 - 1e-12 && b1 >= b0 - 1e-12) {
      const double lambda = std::clamp((a0 - a1) / denom, 0.0, 1.0);
      const double p_cross = double(p0) + lambda * double(p1 - p0);
      split = std::clamp(int(std::floor(p_cross)), p0, p1 - 1);
      // Evaluate exact integer crossing when p_cross lands strictly inside (p0, p1).
      if (split == p0 && p1 - p0 >= 2) {
        const int p_ceil = int(std::ceil(p_cross));
        if (p_ceil > p0 && p_ceil < p1) split = p_ceil;
      }
    }
    return certify(p0, split, depth + 1) && certify(split + 1, p1, depth + 1);
  };

  bool ok_affine = true;
  for (const auto& [a, b] : intervals) {
    if (is_straddling(a, b) && a < b) {
      // Straddling a KV or sliding-window boundary is quadratic in p: NEVER certify affine!
      if (b - a <= kMaxInlineNonAffineSlice && pieces.size() + size_t(b - a + 1) < kMaxAffinePieces) {
        for (int p = a; p <= b; ++p) {
          if (!emit_single_point(p)) {
            ok_affine = false;
            break;
          }
        }
      } else if (max_p <= kMaxResiduePrefixCtx) {
        ok_affine = false;
        break;
      } else {
        // Wide context straddling slice (> 64 integers): keep exact on-demand pass evaluation
        // (at most 1 straddling pass per full-width run).
        CertifiedAffinePiece pc;
        pc.p_lo = a;
        pc.p_hi = b;
        pc.ok = true;
        pc.proven = true;
        pc.on_demand = true;
        pieces.push_back(std::move(pc));
      }
    } else {
      if (!certify(a, b, 0)) {
        ok_affine = false;
        break;
      }
    }
    if (!ok_affine) break;
  }

  if (any_coupling_detected) {
    prof.form = RunForm::direct_schedule;
    prof.is_coupled = true;
    prof.valid = true;
    prof.min_pass_ms = 0.0;
    return prof;
  }

  if (!ok_affine || affine_failed_nonlinear || pieces.empty()) {
    return build_residue_prefix();
  }

  // Merge adjacent identical collinear certified pieces with identical witness paths.
  std::vector<CertifiedAffinePiece> merged;
  merged.reserve(pieces.size());
  for (auto& pc : pieces) {
    if (!merged.empty()) {
      auto& prev = merged.back();
      if (!prev.on_demand && !pc.on_demand && prev.p_hi + 1 == pc.p_lo && prev.ok == pc.ok &&
          prev.proven == pc.proven) {
        if (!prev.ok && !pc.ok) {
          prev.p_hi = pc.p_hi;
          continue;
        }
        if (prev.ok && prev.witness_nodes == pc.witness_nodes) {
          // Check collinearity at the join endpoints.
          const double d_lo = std::fabs(prev.eval_ms(pc.p_lo) - pc.eval_ms(pc.p_lo));
          const double d_hi = std::fabs(prev.eval_ms(pc.p_hi) - pc.eval_ms(pc.p_hi));
          const double n_lo = std::fabs(prev.eval_noise(pc.p_lo) - pc.eval_noise(pc.p_lo));
          const double n_hi = std::fabs(prev.eval_noise(pc.p_hi) - pc.eval_noise(pc.p_hi));
          const double tol = 1e-8 * std::max(1.0, std::max(prev.min_ms, pc.min_ms));
          if (d_lo <= tol && d_hi <= tol && n_lo <= tol && n_hi <= tol &&
              (prev.p_hi > prev.p_lo || pc.p_hi == pc.p_lo)) {
            if (prev.p_hi == prev.p_lo && pc.p_hi > pc.p_lo) {
              prev.slope = pc.slope;
              prev.intercept = pc.intercept;
              prev.noise_slope = pc.noise_slope;
              prev.noise_intercept = pc.noise_intercept;
            }
            prev.p_hi = pc.p_hi;
            prev.min_ms = std::min(prev.min_ms, pc.min_ms);
            continue;
          }
        }
      }
    }
    merged.push_back(std::move(pc));
  }

  double min_ms = std::numeric_limits<double>::infinity();
  bool any_unp = false;
  for (const auto& pc : merged) {
    if (pc.on_demand) {
      min_ms = 0.0;
    } else if (!pc.ok || !pc.proven) {
      any_unp = true;
    } else {
      min_ms = std::min(min_ms, pc.min_ms);
    }
  }
  prof.form = RunForm::certified_affine;
  prof.pieces = std::move(merged);
  prof.min_pass_ms = std::isfinite(min_ms) ? min_ms : 0.0;
  prof.has_any_unpriceable = any_unp;
  prof.valid = true;
  return prof;
}

// Declares per-segment tail coverage for an interned program (Section 5 Build Step 5).
std::vector<SegmentTailCoverage> compute_tail_coverage(
    const OffloadPlan& plan, const PlanTrafficOverlay* quote,
    std::span<const interfaces::LayerPlacementInput> layer_inputs, const std::string& pkey,
    const PassPricer& pricer, int rows_max, int ctx_max, PassPricerScratch& scratch) {
  std::vector<SegmentTailCoverage> out;
  if (rows_max < 1) return out;
  std::vector<int> edges;
  edges.push_back(1);
  edges.push_back(rows_max);
  {
    std::vector<int64_t> ctx_e;
    pricer.collect_branch_points(plan, quote, rows_max, ctx_max, edges, ctx_e);
  }
  for (const auto& bp : pricer.breakpoints()) {
    if (bp.is_rows) {
      for (int r : bp.rows) {
        if (r >= 1 && r <= rows_max) edges.push_back(r);
      }
    } else if (bp.fixed_rows >= 1 && bp.fixed_rows <= rows_max) {
      edges.push_back(bp.fixed_rows);
    }
  }
  std::sort(edges.begin(), edges.end());
  edges.erase(std::unique(edges.begin(), edges.end()), edges.end());

  auto classify_width = [&](int u) -> std::pair<TailCoverageKind, std::string> {
    if (u > ctx_max) return {TailCoverageKind::refusal, "width exceeds ctx_max"};
    PassShape ps;
    ps.context_pos = 0;
    ps.rows = u;
    ps.phase = (u <= FLYX_MAX_ROWS) ? WorkPhase::decode : WorkPhase::prefill;
    std::vector<StageTimeBound> bounds;
    const PricedTime pt = pricer.passes_time(plan, std::span<const PassShape>(&ps, 1), &bounds, quote, &scratch,
                                             layer_inputs, &pkey);
    if (!pt.ok || !pt.proven) {
      return {TailCoverageKind::refusal, pt.missing.empty() ? "unmeasured scope" : pt.missing};
    }
    for (const auto& b : bounds) {
      if (b.bound_from_samples.find("cross_width") != std::string::npos) {
        return {TailCoverageKind::cross_width_bound, b.scope.empty() ? b.bound_from_samples : b.scope};
      }
    }
    return {TailCoverageKind::width_independent_law, "measured_series"};
  };

  for (size_t i = 0; i < edges.size(); ++i) {
    const int r_anchor = edges[i];
    auto [k_a, sc_a] = classify_width(r_anchor);
    if (!out.empty() && out.back().u_hi + 1 == r_anchor && out.back().kind == k_a && out.back().scope == sc_a) {
      out.back().u_hi = r_anchor;
    } else {
      out.push_back(SegmentTailCoverage{r_anchor, r_anchor, k_a, sc_a});
    }
    if (i + 1 < edges.size() && edges[i + 1] > r_anchor + 1) {
      const int seg_lo = r_anchor + 1;
      const int seg_hi = edges[i + 1] - 1;
      const int seg_mid = seg_lo + (seg_hi - seg_lo) / 2;
      auto [k_m, sc_m] = classify_width(seg_mid);
      if (!out.empty() && out.back().u_hi + 1 == seg_lo && out.back().kind == k_m && out.back().scope == sc_m) {
        out.back().u_hi = seg_hi;
      } else {
        out.push_back(SegmentTailCoverage{seg_lo, seg_hi, k_m, sc_m});
      }
    }
  }
  return out;
}

PickedPlan make_picked_plan(const PlanPrices& prices, const OffloadPlan* plan_ptr, int canonical_index,
                            OptimalityStatus opt, const PickScratch& scratch) {
  PickedPlan out;
  out.plan = plan_ptr;
  out.no_plan = NoPlanReason::none;
  out.optimality = opt;
  out.total_ms = scratch.picked_total_ms;
  out.move_out_ms = scratch.picked_move_out_ms;
  out.pass_ms = scratch.picked_pass_ms;
  out.move_back_ms = scratch.picked_move_back_ms;
  out.noise_ms = scratch.picked_noise_ms;
  if (prices.has_overlays && canonical_index >= 0 && size_t(canonical_index) < prices.overlays.size()) {
    const PlanTrafficOverlay& ov = prices.overlays[size_t(canonical_index)];
    if (ov.outward_quote.valid() || !ov.outward_quote.candidate_id.empty()) {
      out.outward_quote = &ov.outward_quote;
    }
    if (ov.return_quote.valid()) out.return_quote = &ov.return_quote;
    if (ov.return_quote_request.has_value()) out.return_quote_request = &*ov.return_quote_request;
    if (ov.return_plan.has_value()) out.return_plan = &*ov.return_plan;
    out.return_fence_bytes = ov.return_fence_bytes;
  }
  return out;
}

PickedPlan pick_fused_decode_plan(const PlanPrices& prices, const WorkKey& key, PickScratch& scratch, SessionKvState session_kv) {
  if (!prices.valid) return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  if (key.kind != BatchKind::fused_decode) {
    return PickedPlan{nullptr, NoPlanReason::wrong_batch_kind, OptimalityStatus::none};
  }
  if (key.rows > FLYX_MAX_ROWS || key.requests.size() > size_t(FLYX_MAX_ROWS)) {
    return PickedPlan{nullptr, NoPlanReason::launch_too_wide, OptimalityStatus::none};
  }
  if (key.rows < 1 || key.rows > prices.domain.rows_max || key.requests.empty()) {
    return PickedPlan{nullptr, NoPlanReason::rows_out_of_range, OptimalityStatus::none};
  }
  int sum_r = 0;
  for (const auto& req : key.requests) {
    if (req.rows <= 0) return PickedPlan{nullptr, NoPlanReason::rows_out_of_range, OptimalityStatus::none};
    const auto kv = session_kv.get(req.session);
    if (kv.filled < 0 || kv.filled > int64_t(prices.domain.ctx_max) - req.rows) {
      return PickedPlan{nullptr, NoPlanReason::context_out_of_range, OptimalityStatus::none};
    }
    if (!prices.baked.has_session_kv_layout(kv.layout_index.value_or(req.session))) {
      return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
    }
    sum_r += req.rows;
  }
  if (sum_r != key.rows) return PickedPlan{nullptr, NoPlanReason::rows_out_of_range, OptimalityStatus::none};
  if (!prices.lookup_pricer.has_value() || !prices.lookup_moves.has_value() || !prices.lookup_chooser) {
    return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  }

  const auto& stays = prices.fused_unchanged_by_rows[size_t(key.rows)];
  const auto& mv_list = prices.fused_move_by_rows[size_t(key.rows)];
  if (stays.empty() && mv_list.empty()) {
    return PickedPlan{nullptr, NoPlanReason::launch_too_wide, OptimalityStatus::none};
  }

  const BakedState& baked = prices.baked;
  const PassRules& rules = baked.split_rules;
  const PassPricer& pricer = *prices.lookup_pricer;
  double best_stay_ms = std::numeric_limits<double>::infinity();
  bool any_feasible_unpriced = false;
  bool any_used_compiled = false;

  auto eval_entry = [&](const FusedCandidateEntry& entry, bool is_move) {
    ++scratch.steps_taken;
    ++scratch.op_count;
    PickScratch::EvaluatedCandidate ev;
    ev.plan = &entry.plan;
    ev.candidate_index = entry.source_candidate_index;
    const double round_trip = entry.move.move_out_ms + entry.move.move_back_ms;
    ev.lower_bound_ms = round_trip;
    if (!entry.move.ok || !entry.move.proven) {
      ev.feasible_unpriced = true;
      ev.missing = entry.move.missing.empty() ? "unpriced move cost" : entry.move.missing;
      any_feasible_unpriced = true;
      scratch.evaluated.push_back(ev);
      return;
    }
    if (!prices.domain.evaluate_all_candidates && is_move && std::isfinite(best_stay_ms) && round_trip >= best_stay_ms) {
      ++scratch.fused_moves_pruned_by_bound;
      ++scratch.pruned_count;
      ev.pruned = true;
      scratch.evaluated.push_back(ev);
      return;
    }
    double f_pass_ms = 0.0, f_noise_ms = 0.0;
    bool f_proven = false;
    if (!prices.domain.plain_mode && entry.fast.valid &&
        eval_fused_fast_profile(entry.fast, pricer.time_source(), baked.cpu_threads, key, session_kv, baked, f_pass_ms, f_noise_ms,
                                f_proven)) {
      any_used_compiled = true;
      ev.move_out_ms = entry.move.move_out_ms;
      ev.pass_ms = f_pass_ms;
      ev.move_back_ms = entry.move.move_back_ms;
      ev.total_ms = entry.move.move_out_ms + f_pass_ms + entry.move.move_back_ms;
      ev.noise_ms = entry.move.move_out_noise_ms + f_noise_ms + entry.move.move_back_noise_ms;
      ev.ok = f_proven;
      if (!ev.ok) {
        ev.feasible_unpriced = true;
        ev.missing = "unproven compiled fused pass cost";
        any_feasible_unpriced = true;
      } else if (!is_move && ev.total_ms < best_stay_ms) {
        best_stay_ms = ev.total_ms;
      }
      scratch.evaluated.push_back(ev);
      return;
    }

    const PlanTrafficOverlay* qc =
        (prices.has_overlays && entry.source_candidate_index >= 0 &&
         size_t(entry.source_candidate_index) < prices.overlays.size())
            ? &prices.overlays[size_t(entry.source_candidate_index)]
            : nullptr;
    const std::span<const interfaces::LayerPlacementInput> pre_in =
        (entry.source_candidate_index >= 0 &&
         size_t(entry.source_candidate_index) < prices.raw_layer_inputs.size())
            ? std::span<const interfaces::LayerPlacementInput>(
                  prices.raw_layer_inputs[size_t(entry.source_candidate_index)])
            : std::span<const interfaces::LayerPlacementInput>{};

    const int eff_w = effective_width(entry.plan.rows_per_pass, rules);
    if (eff_w < key.rows) {
      ev.feasible_unpriced = true;
      ev.missing = "unmeasured scope: split_passes refuses fused_decode candidate with rows_per_pass < R";
      any_feasible_unpriced = true;
      scratch.evaluated.push_back(ev);
      return;
    }
    if (scratch.passes.passes.size() != 1) scratch.passes.passes.resize(1);
    PassShape& fp = scratch.passes.passes[0];
    fp.context_pos = 0;
    fp.rows = key.rows;
    fp.phase = WorkPhase::decode;
    fp.group_id = 0;
    fp.requests = key.requests;
    fp.session_kv = session_kv;
    const std::span<const PassShape> pspan(&fp, 1);
    const PricedTime pt = pricer.passes_time(entry.plan, pspan, nullptr, qc, &scratch.pricing, pre_in,
                                             &entry.placement_id, &entry.class_cache);
    double ind_ms = 0.0;
    std::string ind_missing;
    const bool ind_ok =
        pt.ok && price_independent_transfers(qc, pspan, BatchKind::fused_decode, pricer.time_source(), false, &ind_ms,
                                             &ind_missing);
    ev.move_out_ms = entry.move.move_out_ms;
    ev.pass_ms = pt.ms + ind_ms;
    ev.move_back_ms = entry.move.move_back_ms;
    ev.total_ms = entry.move.move_out_ms + ev.pass_ms + entry.move.move_back_ms;
    ev.noise_ms = entry.move.move_out_noise_ms + pt.noise_ms + entry.move.move_back_noise_ms;
    ev.ok = pt.ok && pt.proven && ind_ok;
    if (!ev.ok) {
      ev.feasible_unpriced = true;
      if (!pt.ok) {
        ev.missing = pt.missing.empty() ? "unproven pass cost" : pt.missing;
      } else if (!ind_ok) {
        ev.missing = ind_missing.empty() ? "unproven transfer cost" : ind_missing;
      } else {
        ev.missing = pt.missing.empty() ? "unproven move or pass cost" : pt.missing;
      }
      any_feasible_unpriced = true;
    } else if (!is_move && ev.total_ms < best_stay_ms) {
      best_stay_ms = ev.total_ms;
    }
    scratch.evaluated.push_back(ev);
  };

  for (const auto& entry : stays) eval_entry(entry, false);
  if (!prices.domain.fused_no_move_only_at_most_3_cold_paths) {
    for (const auto& entry : mv_list) eval_entry(entry, true);
  }

  int eval_idx = -1;
  if (prices.lookup_chooser == choose) {
    double best_eval_ms = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < scratch.evaluated.size(); ++i) {
      const auto& ev = scratch.evaluated[i];
      if (!ev.ok || !(ev.total_ms >= 0.0) || !std::isfinite(ev.total_ms)) continue;
      if (eval_idx < 0 || ev.total_ms < best_eval_ms) {
        best_eval_ms = ev.total_ms;
        eval_idx = int(i);
      }
    }
  } else {
    for (const auto& ev : scratch.evaluated) {
      if (!ev.ok) continue;
      PricedCandidate pc;
      pc.plan = *ev.plan;
      pc.total_ms = ev.total_ms;
      pc.ok = true;
      scratch.priced_candidates.push_back(std::move(pc));
    }
    if (scratch.priced_candidates.empty()) {
      return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
    }
    const int chosen_priced = prices.lookup_chooser(std::span<const PricedCandidate>(scratch.priced_candidates));
    if (chosen_priced < 0 || size_t(chosen_priced) >= scratch.priced_candidates.size()) {
      return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
    }
    int ok_i = 0;
    for (size_t i = 0; i < scratch.evaluated.size(); ++i) {
      if (!scratch.evaluated[i].ok) continue;
      if (ok_i == chosen_priced) {
        eval_idx = int(i);
        break;
      }
      ++ok_i;
    }
  }
  if (eval_idx < 0) return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  const auto& win = scratch.evaluated[size_t(eval_idx)];
  const OptimalityStatus opt =
      any_feasible_unpriced ? OptimalityStatus::cheapest_priceable : OptimalityStatus::certified_minimum;
  scratch.picked_candidate_index = win.candidate_index;
  scratch.picked_merged_index = eval_idx;
  scratch.optimality = opt;
  scratch.picked_total_ms = win.total_ms;
  scratch.picked_move_out_ms = win.move_out_ms;
  scratch.picked_pass_ms = win.pass_ms;
  scratch.picked_move_back_ms = win.move_back_ms;
  scratch.picked_noise_ms = win.noise_ms;
  scratch.picked_compiled = any_used_compiled;
  return make_picked_plan(prices, win.plan, win.candidate_index, opt, scratch);
}

}  // namespace

const char* no_plan_reason_name(NoPlanReason reason) noexcept {
  switch (reason) {
    case NoPlanReason::none: return "none";
    case NoPlanReason::no_table: return "no_table";
    case NoPlanReason::wrong_batch_kind: return "wrong_batch_kind";
    case NoPlanReason::rows_out_of_range: return "rows_out_of_range";
    case NoPlanReason::context_out_of_range: return "context_out_of_range";
    case NoPlanReason::launch_too_wide: return "launch_too_wide";
  }
  return "unknown";
}

const char* optimality_status_name(OptimalityStatus status) noexcept {
  switch (status) {
    case OptimalityStatus::none: return "none";
    case OptimalityStatus::certified_minimum: return "certified_minimum";
    case OptimalityStatus::cheapest_priceable: return "cheapest_priceable";
  }
  return "none";
}

const char* run_form_name(RunForm form) noexcept {
  switch (form) {
    case RunForm::certified_affine: return "certified_affine";
    case RunForm::residue_prefix: return "residue_prefix";
    case RunForm::direct_schedule: return "direct_schedule";
  }
  return "direct_schedule";
}

const char* tail_coverage_kind_name(TailCoverageKind kind) noexcept {
  switch (kind) {
    case TailCoverageKind::width_independent_law: return "width_independent_law";
    case TailCoverageKind::cross_width_bound: return "cross_width_bound";
    case TailCoverageKind::refusal: return "refusal";
  }
  return "refusal";
}

const char* PlanPrices::implementation_name() { return "compiled_programs_with_certified_runs"; }

PlanPrices::PlanPrices(const PlanPrices& o)
    : valid(o.valid),
      domain(o.domain),
      baked(o.baked),
      seams(o.seams),
      reason(o.reason),
      build_epoch(o.build_epoch),
      candidates(o.candidates),
      overlays(o.overlays),
      has_overlays(o.has_overlays),
      merged_candidates(o.merged_candidates),
      distinct_widths(o.distinct_widths),
      programs(o.programs),
      fused_unchanged_by_rows(o.fused_unchanged_by_rows),
      fused_move_by_rows(o.fused_move_by_rows),
      raw_layer_inputs(o.raw_layer_inputs),
      series(o.series),
      value_bases(o.value_bases),
      scratch_max_passes(o.scratch_max_passes),
      scratch_max_work_passes(o.scratch_max_work_passes),
      scratch_n_layers(o.scratch_n_layers),
      scratch_max_experts(o.scratch_max_experts),
      scratch_max_stages_per_layer(o.scratch_max_stages_per_layer),
      scratch_max_slots(o.scratch_max_slots),
      scratch_max_cpu_stages(o.scratch_max_cpu_stages),
      required_ram_interval_cap(o.required_ram_interval_cap),
      lookup_pricer(o.lookup_pricer),
      lookup_moves(o.lookup_moves),
      lookup_chooser(o.lookup_chooser) {
  if (lookup_pricer.has_value()) lookup_pricer->rebind_baked(baked);
  if (lookup_moves.has_value() && lookup_pricer.has_value()) lookup_moves->rebind(lookup_pricer->time_source());
}

PlanPrices& PlanPrices::operator=(const PlanPrices& o) {
  if (this == &o) return *this;
  PlanPrices copy(o);
  *this = std::move(copy);
  return *this;
}

PlanPrices::PlanPrices(PlanPrices&& o) noexcept
    : valid(o.valid),
      domain(std::move(o.domain)),
      baked(std::move(o.baked)),
      seams(o.seams),
      reason(std::move(o.reason)),
      build_epoch(o.build_epoch),
      candidates(std::move(o.candidates)),
      overlays(std::move(o.overlays)),
      has_overlays(o.has_overlays),
      merged_candidates(std::move(o.merged_candidates)),
      distinct_widths(std::move(o.distinct_widths)),
      programs(std::move(o.programs)),
      fused_unchanged_by_rows(std::move(o.fused_unchanged_by_rows)),
      fused_move_by_rows(std::move(o.fused_move_by_rows)),
      raw_layer_inputs(std::move(o.raw_layer_inputs)),
      series(std::move(o.series)),
      value_bases(std::move(o.value_bases)),
      scratch_max_passes(o.scratch_max_passes),
      scratch_max_work_passes(o.scratch_max_work_passes),
      scratch_n_layers(o.scratch_n_layers),
      scratch_max_experts(o.scratch_max_experts),
      scratch_max_stages_per_layer(o.scratch_max_stages_per_layer),
      scratch_max_slots(o.scratch_max_slots),
      scratch_max_cpu_stages(o.scratch_max_cpu_stages),
      required_ram_interval_cap(o.required_ram_interval_cap),
      lookup_pricer(std::move(o.lookup_pricer)),
      lookup_moves(std::move(o.lookup_moves)),
      lookup_chooser(o.lookup_chooser) {
  if (lookup_pricer.has_value()) lookup_pricer->rebind_baked(baked);
  if (lookup_moves.has_value() && lookup_pricer.has_value()) lookup_moves->rebind(lookup_pricer->time_source());
}

PlanPrices& PlanPrices::operator=(PlanPrices&& o) noexcept {
  if (this == &o) return *this;
  valid = o.valid;
  domain = std::move(o.domain);
  baked = std::move(o.baked);
  seams = o.seams;
  reason = std::move(o.reason);
  build_epoch = o.build_epoch;
  candidates = std::move(o.candidates);
  overlays = std::move(o.overlays);
  has_overlays = o.has_overlays;
  merged_candidates = std::move(o.merged_candidates);
  distinct_widths = std::move(o.distinct_widths);
  programs = std::move(o.programs);
  fused_unchanged_by_rows = std::move(o.fused_unchanged_by_rows);
  fused_move_by_rows = std::move(o.fused_move_by_rows);
  raw_layer_inputs = std::move(o.raw_layer_inputs);
  series = std::move(o.series);
  value_bases = std::move(o.value_bases);
  scratch_max_passes = o.scratch_max_passes;
  scratch_max_work_passes = o.scratch_max_work_passes;
  scratch_n_layers = o.scratch_n_layers;
  scratch_max_experts = o.scratch_max_experts;
  scratch_max_stages_per_layer = o.scratch_max_stages_per_layer;
  scratch_max_slots = o.scratch_max_slots;
  scratch_max_cpu_stages = o.scratch_max_cpu_stages;
  required_ram_interval_cap = o.required_ram_interval_cap;
  lookup_pricer = std::move(o.lookup_pricer);
  lookup_moves = std::move(o.lookup_moves);
  lookup_chooser = o.lookup_chooser;
  if (lookup_pricer.has_value()) lookup_pricer->rebind_baked(baked);
  if (lookup_moves.has_value() && lookup_pricer.has_value()) lookup_moves->rebind(lookup_pricer->time_source());
  return *this;
}

size_t PlanPrices::memory_bytes() const noexcept {
  size_t b = sizeof(PlanPrices);
  b += merged_candidates.capacity() * sizeof(MergedCandidate);
  for (const auto& mc : merged_candidates) b += mc.memory_bytes();
  b += programs.capacity() * sizeof(InternedProgram);
  for (const auto& pr : programs) b += pr.memory_bytes();
  b += distinct_widths.capacity() * sizeof(int);
  b += candidates.capacity() * sizeof(OffloadPlan);
  b += overlays.capacity() * sizeof(PlanTrafficOverlay);
  b += raw_layer_inputs.capacity() * sizeof(std::vector<interfaces::LayerPlacementInput>);
  for (const auto& v : raw_layer_inputs) b += v.capacity() * sizeof(interfaces::LayerPlacementInput);
  for (const auto& f : fused_unchanged_by_rows) b += f.capacity() * sizeof(FusedCandidateEntry);
  for (const auto& f : fused_move_by_rows) b += f.capacity() * sizeof(FusedCandidateEntry);
  return b;
}

std::optional<PlanPrices> PlanPrices::build(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
                                            const PassPricer& pricer, const MoveCost& moves,
                                            int (*chooser)(std::span<const PricedCandidate>),
                                            std::string* missing, const std::string& reason,
                                            const char* chooser_name,
                                            std::span<const LayerResidency> start_residency,
                                            std::span<const LayerResidency> end_residency,
                                            const char* generator_name,
                                            const PlanFacts* facts,
                                            const PlanState* state,
                                            bool allow_ideal_pcie) {
  static const std::vector<PlanTrafficOverlay> empty_overlays;
  return build(domain, plans, empty_overlays, pricer, moves, chooser, missing, reason, chooser_name,
               start_residency, end_residency, generator_name, facts, state, allow_ideal_pcie);
}

std::optional<PlanPrices> PlanPrices::build(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
                                            const std::vector<PlanTrafficOverlay>& overlays,
                                            const PassPricer& pricer, const MoveCost& moves,
                                            int (*chooser)(std::span<const PricedCandidate>),
                                            std::string* missing, const std::string& reason,
                                            const char* chooser_name,
                                            std::span<const LayerResidency> start_residency,
                                            std::span<const LayerResidency> end_residency,
                                            const char* generator_name,
                                            const PlanFacts* facts,
                                            const PlanState* state,
                                            bool allow_ideal_pcie) {
  auto fail = [&](const std::string& msg) -> std::optional<PlanPrices> {
    if (missing) *missing = msg;
    return std::nullopt;
  };
  if (domain.rows_max < 1 || domain.ctx_max < 1) {
    return fail("invalid domain: rows_max and ctx_max must be positive");
  }
  if (domain.kind != pricer.batch_kind()) {
    return fail("batch kind mismatch between PlanDomain and PassPricer");
  }
  if (plans.empty()) {
    return fail("no plans supplied to PlanPrices::build");
  }
  if (!overlays.empty() && overlays.size() != plans.size()) {
    return fail("overlays size mismatch in PlanPrices::build");
  }
  if (!chooser) chooser = choose;

  PlanPrices out;
  out.domain = domain;
  out.baked = pricer.baked();
  if (!start_residency.empty()) {
    out.baked.residency.assign(start_residency.begin(), start_residency.end());
  }
  if (!end_residency.empty()) {
    out.baked.end_residency.assign(end_residency.begin(), end_residency.end());
  }
  std::string res_err;
  if (!out.baked.validate_expert_residency(&res_err)) {
    return fail(res_err.empty() ? "invalid baked expert residency" : res_err);
  }

  out.reason = reason;
  out.seams.work_key = work_key_implementation_name();
  out.seams.layout_generator =
      (generator_name && *generator_name) ? generator_name : "ranked_by_time_saved_per_byte";
  out.seams.layer_inputs = layer_inputs_implementation_name();
  out.seams.split_passes = split_passes_implementation_name();
  out.seams.pricer = PassPricer::implementation_name();
  out.seams.time_source = TimeSource::implementation_name();
  out.seams.expert_touch = ExpertTouchSource::implementation_name();
  out.seams.move_cost = MoveCost::implementation_name();
  out.seams.choose = (chooser_name && *chooser_name) ? chooser_name : choose_implementation_name();
  out.seams.prices = domain.plain_mode ? "plain_plan_prices" : PlanPrices::implementation_name();

  out.lookup_pricer.emplace(pricer);
  out.lookup_pricer->rebind_baked(out.baked);
  out.lookup_moves.emplace(moves);
  out.lookup_moves->rebind(out.lookup_pricer->time_source());
  out.lookup_chooser = chooser;

  out.candidates = plans;
  out.overlays = overlays;
  out.has_overlays = !overlays.empty();

  const PassPricer& bp = *out.lookup_pricer;
  const MoveCost& bm = *out.lookup_moves;
  const int n_layers = out.baked.layer_count();
  out.scratch_n_layers = std::max<size_t>(1, size_t(n_layers));
  out.scratch_max_slots = std::max<size_t>(1, size_t(bp.buffer_count().value_or(1)));
  for (const auto& st : out.baked.layer_static) {
    out.scratch_max_experts = std::max(out.scratch_max_experts, size_t(std::max(0, st.experts)));
  }

  // Precompute per-raw-candidate layer inputs, placement IDs, and moves.
  out.raw_layer_inputs.resize(plans.size());
  std::vector<std::string> raw_pkeys(plans.size());
  std::vector<PrecomputedMove> raw_moves(plans.size());
  std::vector<std::string> raw_move_err(plans.size());
  std::vector<bool> raw_cached(plans.size(), false);
  for (size_t i = 0; i < plans.size(); ++i) {
    const PlanTrafficOverlay* qp = out.has_overlays ? &out.overlays[i] : nullptr;
    out.raw_layer_inputs[i].resize(size_t(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      out.raw_layer_inputs[i][size_t(l)] = bp.resolved_layer_input(plans[i], l, qp);
    }
    raw_pkeys[i] = make_placement_id(plans[i]);
    raw_moves[i] = precompute_move(out.baked, plans[i], bm, qp, facts, state, allow_ideal_pcie, &raw_move_err[i]);
    raw_cached[i] = has_cached_graph_shape(out.baked, plans[i]);
  }

  // ---- BatchKind::fused_decode ----
  if (domain.kind == BatchKind::fused_decode) {
    if (out.baked.session_kv_layouts.empty()) {
      return fail("fused_decode PlanPrices requires non-empty baked session_kv_layouts");
    }
    const int max_r = std::min(domain.rows_max, FLYX_MAX_ROWS);
    std::string first_missing;
    bool any_priceable = false;
    PassPricerScratch probe_sc;
    probe_sc.reserve(1, out.scratch_n_layers, out.scratch_max_experts, 16, out.scratch_max_slots);

    for (size_t i = 0; i < plans.size(); ++i) {
      const OffloadPlan& pl = plans[i];
      const int eff_w = effective_width(pl.rows_per_pass, out.baked.split_rules);
      if (eff_w < 1 || pl.rows_per_pass > FLYX_MAX_ROWS) continue;
      if (pl.rows_per_pass > max_r) continue;
      const int r = pl.rows_per_pass;
      const bool is_unchanged = same_residency_vec(out.baked.residency, pl);
      FusedCandidateEntry entry;
      entry.plan = pl;
      entry.source_candidate_index = int(i);
      entry.placement_id = raw_pkeys[i];
      entry.move = raw_moves[i];
      if (!entry.move.ok && first_missing.empty()) first_missing = raw_move_err[i];
      const PlanTrafficOverlay* qp = out.has_overlays ? &out.overlays[i] : nullptr;
      build_fused_candidate_cache(out.baked, bp, bm, qp, out.raw_layer_inputs[i], entry,
                                  out.scratch_max_stages_per_layer, /*build_fast_profile=*/!domain.plain_mode);
      if (is_unchanged) {
        out.fused_unchanged_by_rows[size_t(r)].push_back(std::move(entry));
      } else {
        out.fused_move_by_rows[size_t(r)].push_back(std::move(entry));
      }
    }

    // Verify at least one fused_decode candidate is priceable using a real baked session.
    const uint64_t sample_sess = 0;
    std::vector<PassShape> pbuf;
    for (int r = 1; r <= max_r; ++r) {
      RequestShape rq{r, sample_sess};
      WorkKey wk = make_work_key(std::span<const RequestShape>(&rq, 1));
      auto check_list = [&](const std::vector<FusedCandidateEntry>& list) {
        for (const auto& entry : list) {
          if (!entry.move.ok || !entry.move.proven) continue;
          const PlanTrafficOverlay* qp =
              out.has_overlays ? &out.overlays[size_t(entry.source_candidate_index)] : nullptr;
          const UnitPriceBreakdown b = price_detailed(
              out.baked, entry.plan, wk, {}, bp, bm, out.baked.split_rules, false, qp, &probe_sc, &pbuf, &entry.move,
              out.raw_layer_inputs[size_t(entry.source_candidate_index)], &entry.placement_id);
          if (b.total.ok && b.total.proven) {
            any_priceable = true;
          } else if (first_missing.empty() && !b.total.missing.empty()) {
            first_missing = b.total.missing;
          }
        }
      };
      check_list(out.fused_unchanged_by_rows[size_t(r)]);
      check_list(out.fused_move_by_rows[size_t(r)]);
    }
    if (!any_priceable) {
      return fail(first_missing.empty()
                      ? "unmeasured scope: no priceable fused_decode candidate with rows_per_pass <= FLYX_MAX_ROWS"
                      : first_missing);
    }
    out.scratch_max_passes = 1;
    out.scratch_max_work_passes = 1;
    if (domain.collect_trace) {
      for (const auto& st : bp.series_traces()) {
        SeriesTrace dst;
        dst.scope = st.scope;
        dst.axis = st.axis;
        for (const auto& pt : st.points)
          dst.points.push_back({pt.work, pt.min_ms, pt.max_ms, pt.sample_count, pt.sm_clock_mhz, pt.mem_clock_mhz});
        out.series.push_back(std::move(dst));
      }
    }
    out.valid = true;
    return out;
  }

  // ---- BatchKind::single ----
  PassPricerScratch build_sc;
  build_sc.reserve(1, out.scratch_n_layers, out.scratch_max_experts, 16, out.scratch_max_slots);

  // Build Step 1: Merge candidates whose lowered program, split, effective
  // residency, graph state, and moves are equal over the whole domain.
  std::vector<std::vector<interfaces::LayerWork>> probe_lw_1(plans.size());
  std::vector<std::vector<interfaces::LayerWork>> probe_lw_w(plans.size());
  std::vector<int> probe_lw_w_rows(plans.size(), 0);
  std::vector<bool> probe_lw_ok(plans.size(), false);
  for (size_t i = 0; i < plans.size(); ++i) {
    const PlanTrafficOverlay* qp = out.has_overlays ? &out.overlays[i] : nullptr;
    const int eff_w = effective_width(plans[i].rows_per_pass, out.baked.split_rules);
    if (eff_w <= 0) continue;
    PassShape ps1{0, 1, WorkPhase::decode, 0, {}};
    bool ok1 = bp.build_single_pass_work(plans[i], ps1, qp, probe_lw_1[i], nullptr, nullptr);
    const int w_chk = std::min(eff_w, std::min(domain.rows_max, domain.ctx_max));
    probe_lw_w_rows[i] = w_chk;
    PassShape psw{0, w_chk, (w_chk <= FLYX_MAX_ROWS ? WorkPhase::decode : WorkPhase::prefill), 0, {}};
    bool okw = (w_chk == 1) ? ok1 : bp.build_single_pass_work(plans[i], psw, qp, probe_lw_w[i], nullptr, nullptr);
    probe_lw_ok[i] = ok1 && okw;
    if (ok1) {
      for (const auto& lw : probe_lw_1[i]) {
        out.scratch_max_stages_per_layer = std::max(out.scratch_max_stages_per_layer, lw.stages.size());
      }
    }
    if (okw && w_chk > 1) {
      for (const auto& lw : probe_lw_w[i]) {
        out.scratch_max_stages_per_layer = std::max(out.scratch_max_stages_per_layer, lw.stages.size());
      }
    }
  }

  for (size_t i = 0; i < plans.size(); ++i) {
    if (out.has_overlays && out.overlays[i].fused_exact_width_only) continue;
    const OffloadPlan& pl = plans[i];
    const int eff_w = effective_width(pl.rows_per_pass, out.baked.split_rules);
    if (eff_w <= 0) continue;
    int merged_into = -1;
    const bool has_blk_i = bp.has_measured_blocks_for(raw_pkeys[i]);
    for (size_t m = 0; m < out.merged_candidates.size(); ++m) {
      const auto& mc = out.merged_candidates[m];
      const int ci = mc.canonical_index;
      bool res_eq = (mc.plan.layers.size() == pl.layers.size());
      for (size_t l = 0; res_eq && l < pl.layers.size(); ++l) {
        if (mc.plan.layers[l].dense_on_device != pl.layers[l].dense_on_device ||
            mc.plan.layers[l].resident_experts != pl.layers[l].resident_experts) {
          res_eq = false;
        }
      }
      if (mc.plan.rows_per_pass != pl.rows_per_pass || mc.plan.order != pl.order || !res_eq ||
          mc.plan.sub_rows != pl.sub_rows || mc.plan.own_row_buffers != pl.own_row_buffers || mc.has_cached_graph != raw_cached[i] ||
          mc.plan.decode_layers != pl.decode_layers || mc.plan.expected_decode_ms != pl.expected_decode_ms ||
          mc.plan.post_decode_restore_ms != pl.post_decode_restore_ms ||
          !(mc.move == raw_moves[i])) {
        continue;
      }
      if (has_blk_i || bp.has_measured_blocks_for(mc.placement_id)) {
        if (raw_pkeys[i] != mc.placement_id) continue;
      }
      bool inputs_eq = (mc.layer_inputs.size() == out.raw_layer_inputs[i].size());
      for (int l = 0; inputs_eq && l < n_layers; ++l) {
        const int lexp = (size_t(l) < out.baked.layer_static.size()) ? out.baked.layer_static[size_t(l)].experts : 0;
        if (!layer_inputs_equivalent(mc.layer_inputs[size_t(l)], out.raw_layer_inputs[i][size_t(l)], lexp)) {
          inputs_eq = false;
        }
      }
      if (!inputs_eq) continue;
      if (!probe_lw_ok[size_t(ci)] || !probe_lw_ok[i]) continue;
      if (!work_stages_equal(probe_lw_1[size_t(ci)], probe_lw_1[i])) continue;
      if (eff_w > 1 && !work_stages_equal(probe_lw_w[size_t(ci)], probe_lw_w[i])) continue;
      merged_into = int(m);
      break;
    }
    if (merged_into >= 0) {
      out.merged_candidates[size_t(merged_into)].merged_from_indices.push_back(int(i));
    } else {
      MergedCandidate mc;
      mc.plan = pl;
      mc.canonical_index = int(i);
      mc.merged_from_indices.push_back(int(i));
      mc.effective_w = eff_w;
      mc.has_cached_graph = raw_cached[i];
      mc.move = raw_moves[i];
      mc.move_total_ms = raw_moves[i].move_out_ms + raw_moves[i].move_back_ms + pl.expected_decode_ms +
                         pl.post_decode_restore_ms;
      mc.move_noise_ms = raw_moves[i].move_out_noise_ms + raw_moves[i].move_back_noise_ms;
      mc.layer_inputs = out.raw_layer_inputs[i];
      mc.placement_id = raw_pkeys[i];
      out.merged_candidates.push_back(std::move(mc));
    }
  }
  if (out.merged_candidates.empty()) {
    return fail("no candidates with positive effective width");
  }

  // Distinct plan widths for one-split-per-policy lookup caching.
  for (const auto& mc : out.merged_candidates) {
    out.distinct_widths.push_back(mc.plan.rows_per_pass);
  }
  std::sort(out.distinct_widths.begin(), out.distinct_widths.end());
  out.distinct_widths.erase(std::unique(out.distinct_widths.begin(), out.distinct_widths.end()),
                            out.distinct_widths.end());

  // Build Step 2: Intern bare programs once preserving layer order, sharing
  // execution-signature leaf handles across identical layer classes.
  std::vector<int> program_rep_merged;  // merged_candidates index representing each program
  for (size_t m = 0; m < out.merged_candidates.size(); ++m) {
    auto& mc = out.merged_candidates[m];
    const bool has_blk_m = bp.has_measured_blocks_for(mc.placement_id);
    int found_prog = -1;
    for (size_t p_idx = 0; p_idx < program_rep_merged.size(); ++p_idx) {
      const auto& rep = out.merged_candidates[size_t(program_rep_merged[p_idx])];
      if (rep.plan.order != mc.plan.order) continue;
      if (has_blk_m || bp.has_measured_blocks_for(rep.placement_id)) {
        if (rep.placement_id != mc.placement_id) continue;
      }
      bool inputs_eq = (rep.layer_inputs.size() == mc.layer_inputs.size());
      for (int l = 0; inputs_eq && l < n_layers; ++l) {
        const int lexp = (size_t(l) < out.baked.layer_static.size()) ? out.baked.layer_static[size_t(l)].experts : 0;
        if (!layer_inputs_equivalent(rep.layer_inputs[size_t(l)], mc.layer_inputs[size_t(l)], lexp)) {
          inputs_eq = false;
        }
      }
      if (!inputs_eq) continue;
      if (!probe_lw_ok[size_t(rep.canonical_index)] || !probe_lw_ok[size_t(mc.canonical_index)]) continue;
      if (!work_stages_equal(probe_lw_1[size_t(rep.canonical_index)], probe_lw_1[size_t(mc.canonical_index)])) {
        continue;
      }
      found_prog = int(p_idx);
      break;
    }
    if (found_prog >= 0) {
      mc.program_id = found_prog;
    } else {
      const int pid = int(out.programs.size());
      mc.program_id = pid;
      program_rep_merged.push_back(int(m));
      InternedProgram prog;
      prog.program_id = pid;
      bool any_stream_m = false;
      for (const auto& li : mc.layer_inputs) {
        if (li.stream_weights) {
          any_stream_m = true;
          break;
        }
      }
      prog.is_fenced_scalar = (!any_stream_m || mc.plan.order == interfaces::PrefillOrder::pass_by_pass) && !has_blk_m;
      prog.layer_signature_class.assign(size_t(n_layers), -1);
      if (probe_lw_ok[size_t(mc.canonical_index)]) {
        const auto& lws = probe_lw_1[size_t(mc.canonical_index)];
        const int w_r = probe_lw_w_rows[size_t(mc.canonical_index)];
        const auto& lww = (w_r == 1) ? lws : probe_lw_w[size_t(mc.canonical_index)];
        bp.build_cached_program_layout(mc.plan, mc.layer_inputs, mc.placement_id, lws, lww, prog.class_cache, w_r);
        if (prog.class_cache.valid && prog.class_cache.layer_to_class.size() == size_t(n_layers)) {
          prog.layer_signature_class = prog.class_cache.layer_to_class;
          for (size_t ci = 0; ci < prog.class_cache.classes.size(); ++ci) {
            const auto& grp = prog.class_cache.classes[ci];
            const int rep_l = grp.representative_layer;
            const LayerStatic st_rep =
                (size_t(rep_l) < out.baked.layer_static.size()) ? out.baked.layer_static[size_t(rep_l)] : LayerStatic{};
            ExecutionSignatureClass cls;
            cls.class_id = int(ci);
            cls.representative_layer = rep_l;
            cls.layer_count = grp.layer_count;
            if (size_t(rep_l) < lws.size() && size_t(rep_l) < mc.layer_inputs.size()) {
              cls.summary = build_layer_signature_key(lws[size_t(rep_l)], mc.layer_inputs[size_t(rep_l)], st_rep,
                                                      &cls.leaf_scopes);
            }
            prog.classes.push_back(std::move(cls));
          }
        }
      }
      out.programs.push_back(std::move(prog));
    }
  }

  // Build Steps 3, 4, 5: Compile hot_decode_profiles when !plain_mode OR compile_hot_decode,
  // while skipping wide width_profiles / tail_coverage whenever domain.plain_mode is true.
  const int max_hot_u = std::min({domain.rows_max, domain.ctx_max, FLYX_MAX_ROWS});
  bool any_direct_multi_pass = false;
  const bool compile_decode = (!domain.plain_mode || domain.compile_hot_decode);
  const bool compile_prefill = !domain.plain_mode;
  if (compile_decode) {
    for (size_t pid = 0; pid < out.programs.size(); ++pid) {
      auto& prog = out.programs[pid];
      const auto& rep = out.merged_candidates[size_t(program_rep_merged[pid])];
      const PlanTrafficOverlay* qp = out.has_overlays ? &out.overlays[size_t(rep.canonical_index)] : nullptr;

      std::vector<int> full_widths;
      for (const auto& mc : out.merged_candidates) {
        if (mc.program_id == int(pid)) {
          const int w = std::min(mc.effective_w, domain.ctx_max);
          if (w >= 1) full_widths.push_back(w);
        }
      }
      std::sort(full_widths.begin(), full_widths.end());
      full_widths.erase(std::unique(full_widths.begin(), full_widths.end()), full_widths.end());

      // Hot scalar profiles for decode widths u = 1 .. max_hot_u (single-pass units!).
      for (int u = 1; u <= max_hot_u; ++u) {
        const bool compile_u = (domain.ctx_max <= 4096) || u == 1 || u == 2 || u == 4 || u == 8 || u == 16 ||
                               std::find(full_widths.begin(), full_widths.end(), u) != full_widths.end();
        if (!compile_u) continue;
        prog.hot_decode_profiles[size_t(u)] = compile_width_profile(
            rep.plan, qp, rep.layer_inputs, rep.placement_id, bp, out.baked, u, domain.ctx_max,
            /*allow_multi_pass_scalar=*/false, build_sc);
      }

      if (compile_prefill) {
        // Full-width run profiles (multi-pass safe: checks self-containedness and layer_by_layer).
        for (int w : full_widths) {
          CompiledWidthProfile wp = compile_width_profile(
              rep.plan, qp, rep.layer_inputs, rep.placement_id, bp, out.baked, w, domain.ctx_max,
              /*allow_multi_pass_scalar=*/true, build_sc);
          if (wp.is_coupled) {
            prog.is_fenced_scalar = false;
            any_direct_multi_pass = true;
          }
          prog.width_profiles.push_back(std::move(wp));
        }

        // Step 5: Declare tail coverage per reachable width segment.
        prog.tail_coverage = compute_tail_coverage(
            rep.plan, qp, rep.layer_inputs, rep.placement_id, bp, domain.rows_max, domain.ctx_max, build_sc);
      }
    }
  }

  // Size lookup scratch cleanly for zero-alloc steady state.
  size_t max_passes_hint = 16;
  size_t max_direct_passes = 1;
  for (const auto& mc : out.merged_candidates) {
    if (mc.effective_w > 0) {
      const size_t p_est = size_t((domain.rows_max + mc.effective_w - 1) / mc.effective_w) + 2;
      max_passes_hint = std::max(max_passes_hint, std::min<size_t>(p_est, 4096));
      if (!out.programs[size_t(mc.program_id)].is_fenced_scalar ||
          (domain.plain_mode && mc.plan.order == interfaces::PrefillOrder::layer_by_layer)) {
        any_direct_multi_pass = true;
        max_direct_passes = std::max(max_direct_passes, std::min<size_t>(p_est, 256));
      }
    }
  }
  out.scratch_max_passes = max_passes_hint;
  out.scratch_max_work_passes = any_direct_multi_pass ? max_direct_passes : 1;

  // Verify at least one candidate is priceable at key domain points; refuse with
  // exact missing scope when NO candidate is priceable (Section 5 / Section 12).
  out.valid = true;
  PickScratch verify_sc;
  out.init_scratch(verify_sc);
  std::string sample_missing;
  auto check_key = [&](int c, int r) -> bool {
    if (r < 1 || r > domain.rows_max || c < 0 || c + r > domain.ctx_max) return true;
    const WorkKey wk = make_single_key(r);
    const SessionKv kv[] = {{0, c}};
    const PickedPlan p = pick_offload_plan(out, wk, verify_sc, {kv});
    if (p.plan != nullptr) return true;
    for (const auto& ev : verify_sc.evaluated) {
      if (!ev.missing.empty() && sample_missing.empty()) sample_missing = ev.missing;
    }
    if (sample_missing.empty()) {
      for (const auto& err : raw_move_err) {
        if (!err.empty()) {
          sample_missing = err;
          break;
        }
      }
    }
    return false;
  };
  bool any_anchor_ok = check_key(0, 1);
  if (!domain.plain_mode && domain.rows_max > 1) any_anchor_ok = check_key(0, domain.rows_max) && any_anchor_ok;
  // Also check any model/series row breakpoints if single-candidate build has an unmeasured gap.
  if (any_anchor_ok && out.merged_candidates.size() == 1) {
    const auto& prog = out.programs[size_t(out.merged_candidates[0].program_id)];
    for (const auto& tc : prog.tail_coverage) {
      if (tc.kind == TailCoverageKind::refusal && tc.u_lo <= domain.rows_max && tc.u_lo <= domain.ctx_max) {
        if (!check_key(0, tc.u_lo)) {
          any_anchor_ok = false;
          if (sample_missing.empty()) sample_missing = tc.scope;
          break;
        }
      }
    }
  }
  if (!any_anchor_ok) {
    if (sample_missing.empty()) sample_missing = "unmeasured scope: no priceable candidate in domain";
    return fail(sample_missing);
  }

  if (domain.collect_trace) {
    for (const auto& st : bp.series_traces()) {
      SeriesTrace dst;
      dst.scope = st.scope;
      dst.axis = st.axis;
      for (const auto& pt : st.points)
        dst.points.push_back({pt.work, pt.min_ms, pt.max_ms, pt.sample_count, pt.sm_clock_mhz, pt.mem_clock_mhz});
      out.series.push_back(std::move(dst));
    }
  }
  return out;
}

PickedPlan pick_offload_plan(const PlanPrices& prices, const WorkKey& key, const SplitInput& split_input,
                             PickScratch& scratch, SessionKvState session_kv) {
  scratch.evaluated.clear();
  scratch.priced_candidates.clear();
  scratch.split_cache_used = 0;
  scratch.pass_geom_cache_used = 0;
  scratch.winner_split.clear();
  scratch.winner_joins.clear();
  scratch.steps_taken = 0;
  scratch.op_count = 0;
  scratch.pruned_count = 0;
  scratch.picked_candidate_index = -1;
  scratch.picked_merged_index = -1;
  scratch.fused_moves_pruned_by_bound = 0;
  scratch.optimality = OptimalityStatus::none;
  scratch.picked_total_ms = 0.0;
  scratch.picked_move_out_ms = 0.0;
  scratch.picked_pass_ms = 0.0;
  scratch.picked_move_back_ms = 0.0;
  scratch.picked_noise_ms = 0.0;
  scratch.winner_exposed_transfers = 0;
  scratch.winner_hidden_transfers = 0;
  scratch.picked_sampled = false;
  scratch.picked_compiled = false;

  if (!prices.valid) return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  if (key.kind != prices.domain.kind) {
    return PickedPlan{nullptr, NoPlanReason::wrong_batch_kind, OptimalityStatus::none};
  }
  if (prices.domain.kind == BatchKind::fused_decode) {
    return pick_fused_decode_plan(prices, key, scratch, session_kv);
  }

  // Exact single-request domain validation (zero clamping, zero fallback).
  if (key.rows < 1 || key.rows > prices.domain.rows_max) {
    return PickedPlan{nullptr, NoPlanReason::rows_out_of_range, OptimalityStatus::none};
  }
  const int64_t filled = session_kv.get(key.session).filled;
  if (filled < 0 || filled > int64_t(prices.domain.ctx_max) - key.rows) {
    return PickedPlan{nullptr, NoPlanReason::context_out_of_range, OptimalityStatus::none};
  }
  if (prices.merged_candidates.empty() || !prices.lookup_pricer.has_value() || !prices.lookup_chooser) {
    return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  }

  // A forced width (SplitInput::only_rows_per_pass) with no candidate at it is refused before any pricing.
  const int only_w = split_input.only_rows_per_pass;
  if (only_w > 0) {
    bool any_at_width = false;
    for (const MergedCandidate& mc : prices.merged_candidates) {
      if (mc.plan.rows_per_pass == only_w) {
        any_at_width = true;
        break;
      }
    }
    if (!any_at_width) return PickedPlan{nullptr, NoPlanReason::rows_out_of_range, OptimalityStatus::none};
  }

  const int c_pos = int(filled);
  const int r_rows = key.rows;
  const bool plain_mode = prices.domain.plain_mode;
  const bool compile_decode = !plain_mode || prices.domain.compile_hot_decode;
  const bool use_default_chooser = (prices.lookup_chooser == choose);
  const PassPricer& pricer = *prices.lookup_pricer;

  // Fast hot-scalar decode path: when hot decode profiles are compiled, no cuts,
  // no fresh-pass split, and r_rows <= FLYX_MAX_ROWS, every candidate whose
  // alignment geometry fits ONE single pass (c_pos, r_rows) evaluates directly
  // from its compiled hot decode profile. When pass boundary layers (embed/head)
  // are present, only explicit decode_round queries may take hot_decode_profiles,
  // because prefill passes of <= FLYX_MAX_ROWS rows use prefill head stages instead.
  bool has_pass_layers = false;
  for (const auto& ls : prices.baked.layer_static) {
    if (ls.kind != interfaces::LayerKind::transformer) {
      has_pass_layers = true;
      break;
    }
  }
  const int rule_align = std::max(1, split_input.rules.align);
  const int align_rem = (rule_align > 1) ? (c_pos % rule_align) : 0;
  const bool simple_single_pass_shape =
      compile_decode && r_rows <= FLYX_MAX_ROWS &&
      (split_input.decode_round ||
       (!has_pass_layers && split_input.cuts.empty() &&
        (split_input.rules.base_chunk <= 0 || split_input.rules.base_chunk >= r_rows) &&
        (split_input.rules.fresh_last < 0 ||
         int64_t(c_pos) + int64_t(r_rows) - int64_t(split_input.rules.fresh_last) <= FLYX_MAX_ROWS)));

  auto get_cached_split_idx = [&](int plan_width, bool explicit_workspace) -> size_t {
    const int cache_width = explicit_workspace ? -plan_width : plan_width;
    for (size_t i = 0; i < scratch.split_cache_used; ++i) {
      if (scratch.split_cache[i].plan_width == cache_width) return i;
    }
    if (scratch.split_cache_used >= scratch.split_cache.size()) {
      scratch.split_cache.emplace_back();
    }
    const size_t idx = scratch.split_cache_used++;
    auto& slot = scratch.split_cache[idx];
    slot.plan_width = cache_width;
    SplitInput geometry = split_input;
    if (explicit_workspace) geometry.rules = explicit_workspace_rules(split_input.rules, plan_width);
    split_passes_compressed_into(key, plan_width, geometry, slot.split, session_kv);
    return idx;
  };
  auto split_runs_equal = [](const CompressedSplit& a, const CompressedSplit& b, bool check_full) {
    if (a.runs.size() != b.runs.size()) return false;
    for (size_t i = 0; i < a.runs.size(); ++i) {
      const auto& x = a.runs[i];
      const auto& y = b.runs[i];
      if (x.start_context != y.start_context || x.width != y.width || x.count != y.count ||
          x.group_id != y.group_id || x.phase != y.phase) {
        return false;
      }
      if (check_full && x.is_full_width != y.is_full_width) return false;
    }
    return true;
  };

  double best_ms = std::numeric_limits<double>::infinity();
  int best_merged_idx = -1;
  bool any_feasible_unpriced = false;
  bool any_sampled = false;

  const size_t n_merged = prices.merged_candidates.size();
  for (size_t mi = 0; mi < n_merged; ++mi) {
    const MergedCandidate& mc = prices.merged_candidates[mi];
    const InternedProgram& prog = prices.programs[size_t(mc.program_id)];
    const int eff_w = mc.plan.sub_rows ? mc.plan.rows_per_pass : effective_width(mc.plan.rows_per_pass, split_input.rules);
    ++scratch.steps_taken;

    PickScratch::EvaluatedCandidate ev;
    ev.plan = &mc.plan;
    ev.candidate_index = mc.canonical_index;
    ev.merged_index = int(mi);
    ev.move_out_ms = mc.move.move_out_ms;
    ev.move_back_ms = mc.move.move_back_ms;
    ev.lower_bound_ms = mc.move_total_ms;

    if (only_w > 0 && mc.plan.rows_per_pass != only_w) {
      // Not at the forced width: excluded before any bound or price, so it never raises or lowers the incumbent
      // (one evaluated entry per merged candidate keeps best_merged_idx an index into `evaluated`).
      ev.pruned = true;
      ev.excluded = true;  // no message: a literal this long would allocate in steady state
      scratch.evaluated.push_back(std::move(ev));
      continue;
    }

    const PlanTrafficOverlay* quote =
        prices.has_overlays ? &prices.overlays[size_t(mc.canonical_index)] : nullptr;
    if (scratch.own_row_room_bytes && mc.plan.own_row_buffers && quote &&
        int64_t(quote->workspace_bytes) > *scratch.own_row_room_bytes &&
        !std::any_of(mc.plan.moves_before.steps.begin(), mc.plan.moves_before.steps.end(), [](const MoveStep& st) {
          return st.action == MoveStep::Action::drop_experts || st.action == MoveStep::Action::bring_in_experts ||
                 st.action == MoveStep::Action::drop_dense_layer || st.action == MoveStep::Action::bring_in_dense_layer;
        })) {
      ev.missing = "own row buffers do not fit the device room now (" + std::to_string(quote->workspace_bytes) +
                   " bytes needed, " + std::to_string(*scratch.own_row_room_bytes) + " bytes available)";
      scratch.evaluated.push_back(ev);
      continue;
    }
    if (eff_w <= 0) {
      ev.feasible_unpriced = true;
      ev.missing = "effective_width <= 0";
      any_feasible_unpriced = true;
      scratch.evaluated.push_back(ev);
      continue;
    }
    if (!mc.move.ok || !mc.move.proven) {
      ev.feasible_unpriced = true;
      ev.missing = mc.move.missing.empty() ? "unpriced move cost" : mc.move.missing;
      any_feasible_unpriced = true;
      scratch.evaluated.push_back(ev);
      continue;
    }

    if (split_input.decode_round && split_input.plain_decode_graph && r_rows == 1) {
      const PlanTrafficOverlay* qc = prices.has_overlays ? &prices.overlays[size_t(mc.canonical_index)] : nullptr;
      const StageBound graph = pricer.resident_decode_graph_time(mc.plan, c_pos, qc, mc.layer_inputs);
      if (graph.ok) {
        ++scratch.op_count;
        ev.ok = true;
        ev.measured_decode_graph = true;
        ev.pass_ms = graph.ms;
        ev.total_ms = mc.move_total_ms + graph.ms;
        ev.noise_ms = mc.move_noise_ms + graph.noise_ms;
        if (ev.total_ms < best_ms - 1e-15) {
          best_ms = ev.total_ms;
          best_merged_idx = int(mi);
        }
        scratch.evaluated.push_back(std::move(ev));
        continue;
      }
    }

    // Fast path: 1-pass decode hot scalar profile.
    const bool single_pass_fits =
        simple_single_pass_shape && eff_w >= r_rows &&
        (split_input.decode_round || rule_align <= 1 || align_rem >= eff_w || align_rem + r_rows <= eff_w);
    if (single_pass_fits) {
      const CompiledWidthProfile& hp = prog.hot_decode_profiles[size_t(r_rows)];
      const double lb = mc.move_total_ms + (hp.valid ? hp.min_pass_ms : 0.0);
      ev.lower_bound_ms = lb;
      if (!prices.domain.evaluate_all_candidates && use_default_chooser && std::isfinite(best_ms) && lb > best_ms + 1e-12) {
        ++scratch.op_count;
        ++scratch.pruned_count;
        ev.pruned = true;
        if (hp.has_any_unpriceable) any_feasible_unpriced = true;
        scratch.evaluated.push_back(ev);
        continue;
      }
      double pass_ms = 0.0, pass_noise = 0.0;
      int exp_t = 0, hid_t = 0;
      int status = hp.valid ? eval_profile_single(hp, c_pos, pass_ms, pass_noise, scratch.op_count, &exp_t, &hid_t,
                                                  &ev.missing)
                            : 0;
      if (status == 0) {
        // On-demand fallback for narrow straddling/direct single pass.
        PassShape ps{c_pos, r_rows, WorkPhase::decode, 0, {}};
        const PlanTrafficOverlay* qc =
            prices.has_overlays ? &prices.overlays[size_t(mc.canonical_index)] : nullptr;
        const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                 &scratch.pricing, mc.layer_inputs, &mc.placement_id,
                                                 &prog.class_cache);
        ++scratch.op_count;
        if (pt.ok && pt.proven) {
          pass_ms = pt.ms;
          pass_noise = pt.noise_ms;
          status = 1;
        } else {
          ev.missing = pt.missing.empty() ? "unproven pass cost" : pt.missing;
          status = -1;
        }
      }
      if (status == 1) {
        ev.ok = true;
        ev.pass_ms = pass_ms;
        ev.total_ms = mc.move_total_ms + pass_ms;
        ev.noise_ms = mc.move_noise_ms + pass_noise;
        ev.exposed_transfers = exp_t;
        ev.hidden_transfers = hid_t;
        if (ev.total_ms < best_ms - 1e-15) {
          best_ms = ev.total_ms;
          best_merged_idx = int(mi);
        }
      } else {
        if (ev.missing.empty()) {
          PassShape ps{c_pos, r_rows, WorkPhase::decode, 0, {}};
          const PlanTrafficOverlay* qc =
              prices.has_overlays ? &prices.overlays[size_t(mc.canonical_index)] : nullptr;
          const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                   &scratch.pricing, mc.layer_inputs, &mc.placement_id,
                                                   &prog.class_cache);
          ev.missing = !pt.missing.empty()
                           ? pt.missing
                           : ("unmeasured scope in compiled profile (width=" + std::to_string(r_rows) +
                              ", start_ctx=" + std::to_string(c_pos) + ")");
        }
        ev.feasible_unpriced = true;
        any_feasible_unpriced = true;
      }
      scratch.evaluated.push_back(ev);
      continue;
    }

    // General path: split once per distinct plan_width.
    const size_t split_idx = get_cached_split_idx(mc.plan.rows_per_pass, mc.plan.sub_rows > 0);
    const CompressedSplit& split = scratch.split_cache[split_idx].split;
    if (!split.valid || split.runs.empty()) {
      ev.feasible_unpriced = true;
      ev.missing = "invalid split";
      any_feasible_unpriced = true;
      scratch.evaluated.push_back(ev);
      continue;
    }

    // Sound lower-bound pruning against incumbent (canonical order breaks ties to earliest).
    const CompiledWidthProfile* full_wp = nullptr;
    for (const auto& wp : prog.width_profiles) {
      if (wp.width == eff_w && wp.valid) {
        full_wp = &wp;
        break;
      }
    }
    double lb = mc.move_total_ms;
    if (prog.is_fenced_scalar && full_wp && full_wp->form != RunForm::direct_schedule) {
      int n_full = 0;
      for (const auto& run : split.runs) {
        if (run.is_full_width && run.width == eff_w) n_full += run.count;
      }
      lb += double(n_full) * full_wp->min_pass_ms;
    }
    ev.lower_bound_ms = lb;
    if (!prices.domain.evaluate_all_candidates && !plain_mode && use_default_chooser && std::isfinite(best_ms) &&
        lb > best_ms + 1e-12) {
      ++scratch.op_count;
      ++scratch.pruned_count;
      ev.pruned = true;
      if (full_wp && full_wp->has_any_unpriceable) any_feasible_unpriced = true;
      for (const auto& run : split.runs) {
        if (!run.is_full_width) {
          for (const auto& tc : prog.tail_coverage) {
            if (run.width >= tc.u_lo && run.width <= tc.u_hi && tc.kind == TailCoverageKind::refusal) {
              any_feasible_unpriced = true;
              break;
            }
          }
        }
      }
      scratch.evaluated.push_back(ev);
      continue;
    }

    const PlanTrafficOverlay* qc =
        prices.has_overlays ? &prices.overlays[size_t(mc.canonical_index)] : nullptr;

    // Evaluate candidate passes:
    // - Fenced scalar (independent pass_by_pass): sum certified runs + hot decode + pre-bound tails!
    // - In plain_mode: replay fenced passes for pass_by_pass, and WHOLE GROUPS (by group_id)
    //   for layer_by_layer (Section 5 line 120: <= 16 equal units 1-by-1, > 16 sampled by unit).
    // - Single-pass non-fenced (e.g. 1-pass layer_by_layer): single pass profile is exact!
    // - Multi-pass group / coupled / layer_by_layer: exact group schedule via lookup_pricer!
    const bool single_pass_unit = (split.total_passes == 1);
    const bool plain_layer_major = plain_mode && (mc.plan.order == interfaces::PrefillOrder::layer_by_layer);
    if ((plain_mode && !plain_layer_major) || (!plain_mode && prog.is_fenced_scalar) || single_pass_unit) {
      const bool can_cache_geom =
          (mc.plan.order == interfaces::PrefillOrder::pass_by_pass) && !prog.class_cache.has_any_measured_blocks &&
          (full_wp == nullptr || full_wp->form == RunForm::direct_schedule);
      const bool check_full = (full_wp != nullptr);
      bool geom_hit = false;
      double total_pass_ms = 0.0;
      double total_pass_noise = 0.0;
      int exp_t = 0;
      int hid_t = 0;
      bool all_ok = true;
      if (can_cache_geom) {
        for (size_t gi = 0; gi < scratch.pass_geom_cache_used; ++gi) {
          const auto& cg = scratch.pass_geom_cache[gi];
          if (cg.program_id != mc.program_id || cg.order != mc.plan.order ||
              cg.cold_path != plan_cold_path(mc.plan) ||
              cg.own_row_buffers != mc.plan.own_row_buffers || cg.check_full_flag != check_full) {
            continue;
          }
          if (!split_runs_equal(split, scratch.split_cache[cg.split_cache_idx].split, check_full)) continue;
          geom_hit = true;
          total_pass_ms = cg.pass_ms;
          total_pass_noise = cg.pass_noise_ms;
          exp_t = cg.exposed_transfers;
          hid_t = cg.hidden_transfers;
          if (cg.sampled) ev.sampled = true;
          break;
        }
      }
      if (!geom_hit) {
        for (const auto& run : split.runs) {
          const bool final_run = &run == &split.runs.back();
        double r_ms = 0.0;
        double r_noise = 0.0;
        int r_exp = 0, r_hid = 0;
        int status = 0;
        if (!has_pass_layers && run.is_full_width && full_wp && full_wp->form != RunForm::direct_schedule) {
          status = eval_profile_run(*full_wp, run.start_context, run.count, r_ms, r_noise, scratch.op_count,
                                    &r_exp, &r_hid, &ev.missing);
        } else if (run.count == 1 && (!has_pass_layers || (run.phase == WorkPhase::decode && final_run)) &&
                   run.width >= 1 && run.width <= FLYX_MAX_ROWS &&
                   prog.hot_decode_profiles[size_t(run.width)].valid) {
          status = eval_profile_single(prog.hot_decode_profiles[size_t(run.width)], run.start_context, r_ms,
                                       r_noise, scratch.op_count, &r_exp, &r_hid, &ev.missing);
        }
        if (status == 0) {
          // Wide non-affine fenced run (count > 16, direct_schedule): Section 5 sampled run
          // (first pass, last pass, and pass nearest each measured context point, straight line between neighbors).
          const bool use_sampled_run = (run.count > 16) && (!full_wp || full_wp->form == RunForm::direct_schedule);
          if (use_sampled_run) {
            int sample_ks[64];
            int n_sk = 0;
            auto add_sk = [&](int k) {
              k = std::clamp(k, 0, run.count - 1);
              for (int i = 0; i < n_sk; ++i) {
                if (sample_ks[i] == k) return;
              }
              if (n_sk < 64) sample_ks[n_sk++] = k;
            };
            add_sk(0);
            add_sk(run.count - 1);
            const int run_end_p = run.start_context + (run.count - 1) * run.width;
            for (int c : pricer.context_breakpoints()) {
              if (c >= run.start_context && c <= run_end_p) {
                add_sk((c - run.start_context + run.width / 2) / run.width);
              }
            }
            std::sort(sample_ks, sample_ks + n_sk);
            double prev_ms = 0.0, prev_noise = 0.0;
            int prev_k = -1;
            for (int si = 0; si < n_sk; ++si) {
              const int k = sample_ks[si];
              const int pk = run.start_context + k * run.width;
              PassShape ps{pk, run.width, run.phase, run.group_id, {}, final_run && k + 1 == run.count};
              const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                       &scratch.pricing, mc.layer_inputs, &mc.placement_id,
                                                       &prog.class_cache);
              ++scratch.op_count;
              if (!pt.ok || !pt.proven) {
                ev.missing = pt.missing;
                all_ok = false;
                break;
              }
              if (si == 0) {
                r_ms += pt.ms;
                r_noise += pt.noise_ms;
              } else {
                const int d = k - prev_k;
                const double first_ms = prev_ms + (pt.ms - prev_ms) / double(d);
                const double first_noise = prev_noise + (pt.noise_ms - prev_noise) / double(d);
                r_ms += 0.5 * double(d) * (first_ms + pt.ms);
                r_noise += 0.5 * double(d) * (first_noise + pt.noise_ms);
              }
              prev_ms = pt.ms;
              prev_noise = pt.noise_ms;
              prev_k = k;
            }
            if (!all_ok) break;
            ev.sampled = true;
            status = 1;
          } else {
            // Irregular tail fragment (e.g. 31-row or 37-row tail), short direct run (<= 16),
            // or wide on-demand straddling pass: replay passes directly via pre-bound program.
            for (int k = 0; k < run.count; ++k) {
              const int pk = run.start_context + k * run.width;
              if (run.count > 1 && run.is_full_width && full_wp && full_wp->form == RunForm::certified_affine) {
                double s_ms = 0.0, s_noise = 0.0;
                int s_exp = 0, s_hid = 0;
                const int s_st =
                    eval_profile_single(*full_wp, pk, s_ms, s_noise, scratch.op_count, &s_exp, &s_hid, &ev.missing);
                if (s_st == 1) {
                  r_ms += s_ms;
                  r_noise += s_noise;
                  r_exp += s_exp;
                  r_hid += s_hid;
                  continue;
                }
                if (s_st == -1) {
                  if (ev.missing.empty()) {
                    PassShape ps{pk, run.width, run.phase, run.group_id, {}, final_run && k + 1 == run.count};
                    const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                             &scratch.pricing, mc.layer_inputs, &mc.placement_id);
                    ev.missing = pt.missing;
                  }
                  all_ok = false;
                  break;
                }
              }
              PassShape ps{pk, run.width, run.phase, run.group_id, {}, final_run && k + 1 == run.count};
              const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                       &scratch.pricing, mc.layer_inputs, &mc.placement_id,
                                                       &prog.class_cache);
              ++scratch.op_count;
              if (!pt.ok || !pt.proven) {
                ev.missing = pt.missing.empty() ? "unproven pass cost" : pt.missing;
                all_ok = false;
                break;
              }
              r_ms += pt.ms;
              r_noise += pt.noise_ms;
            }
            if (!all_ok) break;
            status = 1;
          }
        }
        if (status < 0) {
          if (ev.missing.empty()) {
            int fail_p = run.start_context;
            if (run.is_full_width && full_wp && full_wp->form == RunForm::residue_prefix &&
                !full_wp->prefix.empty()) {
              const auto& pt = full_wp->prefix;
              for (int k = 0; k < run.count; ++k) {
                const int pk = run.start_context + k * run.width;
                if (pk < 0 || pk > pt.max_p) break;
                const int prev = pk - pt.width;
                const int prev_u = prev >= 0 ? pt.prefix_unpriceable[size_t(prev)] : 0;
                if (pt.prefix_unpriceable[size_t(pk)] > prev_u) {
                  fail_p = pk;
                  break;
                }
              }
            }
            PassShape ps{fail_p, run.width, run.phase, run.group_id, {}, false};
            const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                     &scratch.pricing, mc.layer_inputs, &mc.placement_id);
            if (!pt.missing.empty()) {
              ev.missing = pt.missing;
            } else {
              ev.missing = "unmeasured scope in compiled profile (width=" + std::to_string(run.width) +
                           ", start_ctx=" + std::to_string(run.start_context) + ")";
            }
          }
          all_ok = false;
          break;
        }
        total_pass_ms += r_ms;
        total_pass_noise += r_noise;
        exp_t += r_exp;
        hid_t += r_hid;
        }
      }
      if (all_ok) {
        if (!geom_hit && can_cache_geom && scratch.pass_geom_cache_used < scratch.pass_geom_cache.size()) {
          auto& cg = scratch.pass_geom_cache[scratch.pass_geom_cache_used++];
          cg.program_id = mc.program_id;
          cg.order = mc.plan.order;
          cg.cold_path = plan_cold_path(mc.plan);
          cg.own_row_buffers = mc.plan.own_row_buffers;
          cg.check_full_flag = check_full;
          cg.sampled = ev.sampled;
          cg.split_cache_idx = split_idx;
          cg.pass_ms = total_pass_ms;
          cg.pass_noise_ms = total_pass_noise;
          cg.exposed_transfers = exp_t;
          cg.hidden_transfers = hid_t;
        }
        ev.ok = true;
        ev.pass_ms = total_pass_ms;
        ev.total_ms = mc.move_total_ms + total_pass_ms;
        ev.noise_ms = mc.move_noise_ms + total_pass_noise;
        ev.exposed_transfers = exp_t;
        ev.hidden_transfers = hid_t;
        if (ev.total_ms < best_ms - 1e-15) {
          best_ms = ev.total_ms;
          best_merged_idx = int(mi);
        }
      } else {
        if (ev.missing.empty()) ev.missing = "unpriced pass cost";
        ev.feasible_unpriced = true;
        any_feasible_unpriced = true;
      }
    } else if (plain_layer_major) {
      // Plain mode whole-group replay for layer_by_layer (Section 5 line 120):
      // the unit of replay is a WHOLE GROUP taken from split's group_id.
      // <= 16 equal groups are replayed 1-by-1; > 16 equal groups sample first,
      // last, and nearest measured context point with linear interpolation between.
      expand_compressed_split_into(split, scratch.passes.passes);
      for (auto& pass : scratch.passes.passes) pass.emit_head = &pass == &scratch.passes.passes.back();
      const auto& all_passes = scratch.passes.passes;
      auto next_group_end = [&](size_t g_begin) -> size_t {
        const int gid = all_passes[g_begin].group_id;
        size_t g_end = g_begin + 1;
        while (g_end < all_passes.size() && all_passes[g_end].group_id == gid) ++g_end;
        return g_end;
      };
      double total_pass_ms = 0.0;
      double total_pass_noise = 0.0;
      bool all_ok = !all_passes.empty();
      size_t g_pos = 0;
      while (all_ok && g_pos < all_passes.size()) {
        const size_t g0_b = g_pos;
        const size_t g0_e = next_group_end(g0_b);
        const size_t m = g0_e - g0_b;
        size_t run_len = 1;
        int64_t stride_c = 0;
        if (g0_e < all_passes.size()) {
          const size_t g1_b = g0_e;
          const size_t g1_e = next_group_end(g1_b);
          if ((g1_e - g1_b) == m && all_passes[g0_b].requests.empty() && all_passes[g1_b].requests.empty()) {
            stride_c = int64_t(all_passes[g1_b].context_pos) - int64_t(all_passes[g0_b].context_pos);
            if (stride_c > 0) {
              while (g_pos + run_len * m < all_passes.size()) {
                const size_t gk_b = g_pos + run_len * m;
                const size_t gk_e = next_group_end(gk_b);
                if ((gk_e - gk_b) != m) break;
                bool eq = true;
                for (size_t j = 0; j < m; ++j) {
                  const PassShape& p0 = all_passes[g0_b + j];
                  const PassShape& pk = all_passes[gk_b + j];
                  if (pk.rows != p0.rows || pk.phase != p0.phase || !pk.requests.empty() ||
                      int64_t(pk.context_pos) - int64_t(p0.context_pos) != int64_t(run_len) * stride_c) {
                    eq = false;
                    break;
                  }
                }
                if (!eq) break;
                ++run_len;
              }
            }
          }
        }
        if (run_len <= 16) {
          for (size_t k = 0; k < run_len; ++k) {
            const std::span<const PassShape> grp(all_passes.data() + g0_b + k * m, m);
            const PricedTime pt = pricer.passes_time(mc.plan, grp, nullptr, qc, &scratch.pricing, mc.layer_inputs,
                                                     &mc.placement_id, &prog.class_cache);
            ++scratch.op_count;
            if (!pt.ok || !pt.proven) {
              ev.missing = pt.missing;
              all_ok = false;
              break;
            }
            total_pass_ms += pt.ms;
            total_pass_noise += pt.noise_ms;
          }
        } else {
          int sample_ks[64];
          int n_sk = 0;
          const int r_cnt = int(run_len);
          auto add_sk = [&](int k) {
            k = std::clamp(k, 0, r_cnt - 1);
            for (int i = 0; i < n_sk; ++i) {
              if (sample_ks[i] == k) return;
            }
            if (n_sk < 64) sample_ks[n_sk++] = k;
          };
          add_sk(0);
          add_sk(r_cnt - 1);
          const int64_t first_c = int64_t(all_passes[g0_b].context_pos);
          const int64_t last_c = int64_t(all_passes[g0_b + size_t(r_cnt - 1) * m].context_pos);
          for (int c : pricer.context_breakpoints()) {
            if (int64_t(c) >= first_c && int64_t(c) <= last_c && stride_c > 0) {
              add_sk(int((int64_t(c) - first_c + stride_c / 2) / stride_c));
            }
          }
          std::sort(sample_ks, sample_ks + n_sk);
          double prev_ms = 0.0, prev_noise = 0.0;
          int prev_k = -1;
          for (int si = 0; si < n_sk; ++si) {
            const int k = sample_ks[si];
            const std::span<const PassShape> grp(all_passes.data() + g0_b + size_t(k) * m, m);
            const PricedTime pt = pricer.passes_time(mc.plan, grp, nullptr, qc, &scratch.pricing, mc.layer_inputs,
                                                     &mc.placement_id, &prog.class_cache);
            ++scratch.op_count;
            if (!pt.ok || !pt.proven) {
              ev.missing = pt.missing;
              all_ok = false;
              break;
            }
            if (si == 0) {
              total_pass_ms += pt.ms;
              total_pass_noise += pt.noise_ms;
            } else {
              const int d = k - prev_k;
              const double first_ms = prev_ms + (pt.ms - prev_ms) / double(d);
              const double first_noise = prev_noise + (pt.noise_ms - prev_noise) / double(d);
              total_pass_ms += 0.5 * double(d) * (first_ms + pt.ms);
              total_pass_noise += 0.5 * double(d) * (first_noise + pt.noise_ms);
            }
            prev_ms = pt.ms;
            prev_noise = pt.noise_ms;
            prev_k = k;
          }
          if (all_ok) ev.sampled = true;
        }
        g_pos = g0_b + run_len * m;
      }
      if (all_ok) {
        ev.ok = true;
        ev.pass_ms = total_pass_ms;
        ev.total_ms = mc.move_total_ms + total_pass_ms;
        ev.noise_ms = mc.move_noise_ms + total_pass_noise;
        if (ev.total_ms < best_ms - 1e-15) {
          best_ms = ev.total_ms;
          best_merged_idx = int(mi);
        }
      } else {
        ev.feasible_unpriced = true;
        any_feasible_unpriced = true;
      }
    } else {
      // Multi-pass layer_by_layer group, finite-slot vertical ring, or cross-pass coupled schedule:
      // price the complete group sequence once via exact reference scheduler.
      expand_compressed_split_into(split, scratch.passes.passes);
      const PricedTime pt = pricer.passes_time(mc.plan, scratch.passes.passes, nullptr, qc, &scratch.pricing,
                                               mc.layer_inputs, &mc.placement_id, &prog.class_cache);
      ++scratch.op_count;
      if (pt.ok && pt.proven) {
        ev.ok = true;
        ev.pass_ms = pt.ms;
        ev.total_ms = mc.move_total_ms + pt.ms;
        ev.noise_ms = mc.move_noise_ms + pt.noise_ms;
        if (ev.total_ms < best_ms - 1e-15) {
          best_ms = ev.total_ms;
          best_merged_idx = int(mi);
        }
      } else {
        ev.missing = pt.missing.empty() ? "unproven group pass cost" : pt.missing;
        ev.feasible_unpriced = true;
        any_feasible_unpriced = true;
      }
    }
    if (ev.sampled) any_sampled = true;
    scratch.evaluated.push_back(ev);
  }

  // Custom chooser path (when caller overrides default `choose`).
  if (!use_default_chooser) {
    best_merged_idx = -1;
    for (const auto& ev : scratch.evaluated) {
      if (!ev.ok) continue;
      PricedCandidate pc;
      pc.plan = *ev.plan;
      pc.total_ms = ev.total_ms;
      pc.ok = true;
      scratch.priced_candidates.push_back(pc);
    }
    if (!scratch.priced_candidates.empty()) {
      const int chosen_p = prices.lookup_chooser(std::span<const PricedCandidate>(scratch.priced_candidates));
      int ok_i = 0;
      for (size_t i = 0; i < scratch.evaluated.size(); ++i) {
        if (!scratch.evaluated[i].ok) continue;
        if (ok_i == chosen_p) {
          best_merged_idx = scratch.evaluated[i].merged_index;
          break;
        }
        ++ok_i;
      }
    }
  }

  if (best_merged_idx < 0 || size_t(best_merged_idx) >= scratch.evaluated.size()) {
    return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  }

  const auto& win = scratch.evaluated[size_t(best_merged_idx)];
  const OptimalityStatus opt = (any_feasible_unpriced || win.sampled || any_sampled)
                                   ? OptimalityStatus::cheapest_priceable
                                   : OptimalityStatus::certified_minimum;
  scratch.picked_candidate_index = win.candidate_index;
  scratch.picked_merged_index = best_merged_idx;
  scratch.optimality = opt;
  scratch.picked_total_ms = win.total_ms;
  scratch.picked_move_out_ms = win.move_out_ms;
  scratch.picked_pass_ms = win.pass_ms;
  scratch.picked_move_back_ms = win.move_back_ms;
  scratch.picked_noise_ms = win.noise_ms;
  scratch.winner_exposed_transfers = win.exposed_transfers;
  scratch.winner_hidden_transfers = win.hidden_transfers;
  scratch.picked_sampled = win.sampled;

  // Record winner's split for trace inspection (only when not on fast 1-pass scalar decode path,
  // or materialize the 1-pass SplitRun cheaply without allocating!).
  const bool explicit_workspace = win.plan->sub_rows > 0;
  const int win_eff_w = explicit_workspace ? win.plan->rows_per_pass
                                           : effective_width(win.plan->rows_per_pass, split_input.rules);
  const bool win_single_pass =
      win.measured_decode_graph ||
      (simple_single_pass_shape && win_eff_w >= r_rows &&
       (rule_align <= 1 || align_rem >= win_eff_w || align_rem + r_rows <= win_eff_w));
  if (win_single_pass) {
    scratch.winner_split.runs.push_back(SplitRun{c_pos, r_rows, 1, 0, WorkPhase::decode,
                                                 (r_rows == win_eff_w), {}});
    scratch.winner_split.total_passes = 1;
    scratch.winner_split.total_rows = r_rows;
    scratch.winner_split.effective_w = win_eff_w;
    scratch.winner_split.valid = true;
    const auto& win_prog = prices.programs[size_t(prices.merged_candidates[size_t(best_merged_idx)].program_id)];
    scratch.picked_compiled = !plain_mode || (win_prog.hot_decode_profiles[size_t(r_rows)].valid &&
                                              win_prog.hot_decode_profiles[size_t(r_rows)].form !=
                                                  RunForm::direct_schedule);
  } else {
    scratch.picked_compiled = !plain_mode;
    const size_t split_idx = get_cached_split_idx(win.plan->rows_per_pass, explicit_workspace);
    scratch.winner_split = scratch.split_cache[split_idx].split;
  }

  return make_picked_plan(prices, win.plan, win.candidate_index, opt, scratch);
}

}  // namespace flyx::plan
