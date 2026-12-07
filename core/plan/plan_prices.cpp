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

namespace flyx::plan {

namespace {

constexpr size_t kMaxAffinePieces = 48;
constexpr int kMaxInlineNonAffineSlice = 64;

bool has_cached_graph_shape(const BakedState& baked, const OffloadPlan& target) {
  for (const auto& p : baked.cached_graph_plans) {
    if (p.experts_per_layer == target.experts_per_layer && p.rows_per_pass == target.rows_per_pass &&
        p.cold_path == target.cold_path && p.order == target.order) {
      return true;
    }
  }
  return false;
}

bool same_residency_vec(const std::vector<LayerResidency>& res, int experts_per_layer) {
  if (res.empty()) return false;
  for (const auto& r : res) {
    if (r.resident_experts != experts_per_layer) return false;
  }
  return true;
}

PrecomputedMove precompute_move(const BakedState& baked, const OffloadPlan& plan, const MoveCost& moves,
                                const QuotedCandidate* quote, std::string* missing_out = nullptr) {
  PrecomputedMove pm;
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
          sa.is_head_last_only != sb.is_head_last_only ||
          sa.is_expert_hold_upload != sb.is_expert_hold_upload ||
          sa.expert_hold_slot != sb.expert_hold_slot || sa.releases_expert_hold != sb.releases_expert_hold ||
          sa.expert_hold_release_mask != sb.expert_hold_release_mask ||
          sa.needs_copy_start != sb.needs_copy_start || sa.needs_sync != sb.needs_sync ||
          sa.depends_on != sb.depends_on || !(sa.dims == sb.dims) ||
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
  return a.gpu_experts == b.gpu_experts && a.cold_expert_indices == b.cold_expert_indices &&
         a.gpu_kv_positions == b.gpu_kv_positions && a.cpu_kv_begin == b.cpu_kv_begin &&
         a.cpu_kv_end == b.cpu_kv_end && a.write_kv_to_host == b.write_kv_to_host &&
         a.has_host_kv_copy == b.has_host_kv_copy &&
         std::fabs(a.host_kv_copy_bytes_per_pos - b.host_kv_copy_bytes_per_pos) <= 1e-9 &&
         std::fabs(a.kv_bytes_per_pos - b.kv_bytes_per_pos) <= 1e-9 &&
         a.stream_weights == b.stream_weights && a.weight_on_disk == b.weight_on_disk &&
         a.weight_pageable_host == b.weight_pageable_host && a.weight_buffer_slot == b.weight_buffer_slot &&
         a.has_head_last_only == b.has_head_last_only &&
         a.weight_upload_bytes == b.weight_upload_bytes &&
         a.weight_upload_pageable_bytes == b.weight_upload_pageable_bytes &&
         a.host_staging_bytes == b.host_staging_bytes &&
         a.disk_read_bytes == b.disk_read_bytes &&
         a.hold_cold_projections == b.hold_cold_projections &&
         a.separate_gate_up == b.separate_gate_up &&
         a.cpu_cold_share == b.cpu_cold_share &&
         std::fabs(a.staged_gate_bytes - b.staged_gate_bytes) <= 1e-6 &&
         std::fabs(a.staged_up_bytes - b.staged_up_bytes) <= 1e-6 &&
         std::fabs(a.staged_down_bytes - b.staged_down_bytes) <= 1e-6;
}

std::string build_layer_signature_key(const interfaces::LayerWork& lw, const interfaces::LayerPlacementInput& in,
                                      const LayerStatic& st, std::vector<std::string>* scopes_out) {
  std::string key;
  key.reserve(256);
  key += "exp=" + std::to_string(st.experts) + ";tk=" + std::to_string(st.top_k) +
         ";res=" + std::to_string(in.gpu_experts.size()) +
         ";cp=" + std::to_string(int(in.cold_path)) + ";cm=" + std::to_string(int(in.cold_access_mode)) +
         ";sw=" + std::to_string(in.stream_weights ? 1 : 0) +
         ";wd=" + std::to_string(in.weight_on_disk ? 1 : 0) +
         ";wp=" + std::to_string(in.weight_pageable_host ? 1 : 0) +
         ";hk=" + std::to_string(in.has_host_kv_copy ? 1 : 0) +
         ";wk=" + std::to_string(in.write_kv_to_host ? 1 : 0) +
         ";hl=" + std::to_string(in.has_head_last_only ? 1 : 0) + "|";
  if (scopes_out) scopes_out->clear();
  for (const auto& s : lw.stages) {
    char buf[192];
    std::snprintf(buf, sizeof(buf), "%s:%s:%d:%d:%d:%d:%d:%d:%d;",
                  s.stage_id.c_str(), s.kernel.c_str(), int(s.device), int(s.precision),
                  s.dims.hidden, s.dims.n_heads, s.dims.sliding_window,
                  s.dims.recurrent ? 1 : 0, s.reads_prior_pass_kv ? 1 : 0);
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
    if (pt.all_unpriceable) return -1;
    const int prev_p = p - pt.width;
    if (!pt.prefix_unpriceable.empty()) {
      const int unp = pt.prefix_unpriceable[size_t(p)] - (prev_p >= 0 ? pt.prefix_unpriceable[size_t(prev_p)] : 0);
      if (unp > 0) return -1;
    }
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
    if (pt.all_unpriceable) return -1;
    const int prev_p = start_p - w;
    if (!pt.prefix_unpriceable.empty()) {
      const int unp =
          pt.prefix_unpriceable[size_t(last_p)] - (prev_p >= 0 ? pt.prefix_unpriceable[size_t(prev_p)] : 0);
      if (unp > 0) return -1;
    }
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

const ConcurrentRamProfile* fast_find_concurrent_ram_profile(const SpeedTable& speed, int cpu_threads,
                                                             HostMemoryClass mem_class) {
  const ConcurrentRamProfile* fallback = nullptr;
  for (const auto& p : speed.concurrent_ram_profiles) {
    if (p.sample_count < 2) continue;
    const bool has_any_rate = (p.concurrent_cpu_bytes_per_ms > 0 &&
                               (p.concurrent_dma_h2d_bytes_per_ms > 0 || p.concurrent_dma_d2h_bytes_per_ms > 0)) ||
                              (p.concurrent_h2d_with_d2h_bytes_per_ms > 0 && p.concurrent_d2h_with_h2d_bytes_per_ms > 0);
    if (!has_any_rate) continue;
    if (p.cpu_threads == cpu_threads && p.memory_class == mem_class) return &p;
    if (!fallback && p.memory_class == mem_class) fallback = &p;
  }
  return fallback;
}

bool has_healthy_concurrent_ram(const SpeedTable* speed, int cpu_threads) {
  if (!speed) return false;
  return fast_find_concurrent_ram_profile(*speed, cpu_threads, HostMemoryClass::pinned) != nullptr ||
         fast_find_concurrent_ram_profile(*speed, cpu_threads, HostMemoryClass::pageable) != nullptr;
}

bool fast_stage_uses_ram(interfaces::WorkStage::Device d) {
  using Device = interfaces::WorkStage::Device;
  return d == Device::cpu || d == Device::pcie_h2d || d == Device::pcie_d2h || d == Device::disk ||
         d == Device::host_ram_stage;
}

double fast_stage_ram_bytes(const interfaces::WorkStage& st) {
  if (st.device == interfaces::WorkStage::Device::cpu && !st.cpu_items.empty() && !(st.bytes > 0)) {
    double t = 0.0;
    for (const auto& item : st.cpu_items) t += item.bytes;
    return t;
  }
  return st.bytes;
}

bool same_cpu_items_exact(const std::vector<interfaces::WorkStage::CpuWorkItem>& a,
                          const std::vector<interfaces::WorkStage::CpuWorkItem>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].precision != b[i].precision || a[i].bytes != b[i].bytes || a[i].flops != b[i].flops) {
      return false;
    }
  }
  return true;
}

bool layer_work_stages_equal(const std::vector<interfaces::LayerWork>& a,
                             const std::vector<interfaces::LayerWork>& b, bool check_work_values) {
  if (a.size() != b.size()) return false;
  for (size_t l = 0; l < a.size(); ++l) {
    if (a[l].valid != b[l].valid || a[l].layer_index != b[l].layer_index ||
        a[l].routing_counted_by != b[l].routing_counted_by ||
        a[l].access_pattern_counted_by != b[l].access_pattern_counted_by ||
        a[l].stages.size() != b[l].stages.size()) {
      return false;
    }
    for (size_t s = 0; s < a[l].stages.size(); ++s) {
      const auto& x = a[l].stages[s];
      const auto& y = b[l].stages[s];
      if (x.stage_id != y.stage_id || x.device != y.device || x.precision != y.precision ||
          x.kernel != y.kernel || x.pinned_host != y.pinned_host || x.depends_on != y.depends_on ||
          x.waits_for_prev_layer_gpu != y.waits_for_prev_layer_gpu ||
          x.reads_prior_pass_kv != y.reads_prior_pass_kv ||
          x.writes_kv_for_next_pass != y.writes_kv_for_next_pass ||
          x.needs_copy_start != y.needs_copy_start || x.needs_sync != y.needs_sync ||
          x.waits_for_weight_buffer != y.waits_for_weight_buffer ||
          x.releases_weight_buffer != y.releases_weight_buffer ||
          x.weight_buffer_slot != y.weight_buffer_slot || x.needs_host_bounce != y.needs_host_bounce ||
          x.is_weight_upload_group != y.is_weight_upload_group ||
          x.is_expert_hold_upload != y.is_expert_hold_upload || x.expert_hold_slot != y.expert_hold_slot ||
          x.releases_expert_hold != y.releases_expert_hold ||
          x.expert_hold_release_mask != y.expert_hold_release_mask ||
          x.is_head_last_only != y.is_head_last_only || x.cpu_items.size() != y.cpu_items.size()) {
        return false;
      }
      if (check_work_values) {
        if (x.bytes != y.bytes || x.flops != y.flops || !same_cpu_items_exact(x.cpu_items, y.cpu_items)) {
          return false;
        }
      }
    }
  }
  return true;
}

bool work_stage_identical(const interfaces::WorkStage& x, const interfaces::WorkStage& y) {
  return x.stage_id == y.stage_id && x.device == y.device && x.precision == y.precision &&
         x.kernel == y.kernel && x.pinned_host == y.pinned_host && x.depends_on == y.depends_on &&
         x.waits_for_weight_buffer == y.waits_for_weight_buffer &&
         x.releases_weight_buffer == y.releases_weight_buffer && x.weight_buffer_slot == y.weight_buffer_slot &&
         x.needs_host_bounce == y.needs_host_bounce && x.is_weight_upload_group == y.is_weight_upload_group &&
         x.is_expert_hold_upload == y.is_expert_hold_upload && x.releases_expert_hold == y.releases_expert_hold &&
         x.is_head_last_only == y.is_head_last_only && x.needs_copy_start == y.needs_copy_start &&
         x.needs_sync == y.needs_sync && x.bytes == y.bytes && x.flops == y.flops &&
         same_cpu_items_exact(x.cpu_items, y.cpu_items);
}

bool eval_fast_stage(const interfaces::WorkStage& st, const TimeSource& ts, const SpeedTable& speed,
                     int cpu_threads, int width, int p, RamContentionMode ram_mode, double& dur_out,
                     double& noise_out, bool& est_out) {
  using Device = interfaces::WorkStage::Device;
  const double w = stage_work(st);
  dur_out = 0.0;
  noise_out = 0.0;
  if (!(w > 0) && (st.device == Device::gpu || st.device == Device::cpu)) {
    if (st.needs_sync) {
      if (!is_measured_fixed_cost(speed.sync_ms)) return false;
      dur_out = speed.sync_ms.value;
      noise_out = std::max(0.0, speed.sync_ms.spread_ms);
    }
    return true;
  }
  if (st.device == Device::gpu || st.device == Device::cpu) {
    const StageBound sb = ts.stage_ms(st, w, cpu_threads, width, p, p + width, /*collect_basis=*/false);
    if (sb.ok) {
      if ((st.bytes > 0 || st.flops > 0 || !st.cpu_items.empty()) && !(sb.ms > 0)) return false;
      if (ram_mode == RamContentionMode::conservative_serialized && st.device == Device::cpu &&
          fast_stage_ram_bytes(st) > 0 && is_measured_transfer_rate(speed.shared_ram_bytes_per_ms)) {
        const double ram_floor = fast_stage_ram_bytes(st) / speed.shared_ram_bytes_per_ms.value;
        if (sb.ms < ram_floor - 1e-9) return false;
      }
      if (sb.sample_count < 2) est_out = true;
      dur_out = sb.ms;
      noise_out = sb.noise_ms;
      return true;
    }
    if (st.device == Device::gpu && st.stage_id == "kv_writeback" && st.kernel.empty() && !(st.flops > 0)) {
      dur_out = 0.0;
      return true;
    }
    return false;
  }

  // Transfer stages: mirror price_transfer_stage exactly.
  const double bytes = st.bytes;
  if (!(bytes >= 0) || !std::isfinite(bytes)) return false;
  const HostMemoryClass mc = st.pinned_host ? HostMemoryClass::pinned : HostMemoryClass::pageable;
  double ms = 0.0;
  double noise = 0.0;
  auto lookup_tx = [&](Device dev, HostMemoryClass hmc, TransferBound& tb) {
    tb = (dev == Device::pcie_h2d || dev == Device::pcie_d2h) ? ts.pcie_transfer_ms(dev, hmc, bytes, false)
                                                             : ts.transfer_ms(dev, hmc, bytes, false);
  };
  if (st.device == Device::pcie_h2d || st.device == Device::pcie_d2h) {
    if (bytes > 0) {
      TransferBound tb;
      lookup_tx(st.device, mc, tb);
      if (!tb.ok || tb.physical_violation) return false;
      if (tb.has_series && tb.sample_count < 2) est_out = true;
      ms += tb.ms;
      noise += tb.noise_ms;
      if (st.needs_copy_start) {
        if (!is_measured_fixed_cost(speed.copy_start_ms)) return false;
        ms += speed.copy_start_ms.value;
        noise += std::max(0.0, speed.copy_start_ms.spread_ms);
      }
    }
  } else if (st.device == Device::disk) {
    if (bytes > 0) {
      TransferBound tb;
      lookup_tx(Device::disk, HostMemoryClass::pinned, tb);
      if (tb.ok) {
        if (tb.has_series && tb.sample_count < 2) est_out = true;
        ms += tb.ms;
        noise += tb.noise_ms;
      } else if (tb.has_series) {
        return false;
      } else if (is_measured_transfer_rate(speed.disk_read_bytes_per_ms)) {
        ms += bytes / speed.disk_read_bytes_per_ms.value;
      } else {
        return false;
      }
    }
  } else if (st.device == Device::host_ram_stage) {
    if (bytes > 0) {
      TransferBound tb;
      lookup_tx(Device::host_ram_stage, mc, tb);
      if (tb.ok) {
        if (tb.has_series && tb.sample_count < 2) est_out = true;
        ms += tb.ms;
        noise += tb.noise_ms;
      } else if (tb.has_series) {
        return false;
      } else if (is_measured_transfer_rate(speed.shared_ram_bytes_per_ms)) {
        ms += bytes / speed.shared_ram_bytes_per_ms.value;
      } else {
        return false;
      }
    }
  } else {
    return false;
  }
  if (st.needs_sync) {
    if (!is_measured_fixed_cost(speed.sync_ms)) return false;
    ms += speed.sync_ms.value;
    noise += std::max(0.0, speed.sync_ms.spread_ms);
  }
  if (!std::isfinite(ms) || ms < 0.0) return false;
  dur_out = ms;
  noise_out = noise;
  return true;
}

bool has_unpriceable_constant_stage(const std::vector<interfaces::LayerWork>& lw_a,
                                    const std::vector<interfaces::LayerWork>& lw_mid,
                                    const std::vector<interfaces::LayerWork>& lw_b, const TimeSource& ts,
                                    const SpeedTable& speed, int cpu_threads, int width, int p_a,
                                    RamContentionMode ram_mode, bool floor_non_once_only) {
  if (lw_a.size() != lw_mid.size() || lw_a.size() != lw_b.size()) return false;
  for (size_t l = 0; l < lw_a.size(); ++l) {
    if (lw_a[l].stages.size() != lw_mid[l].stages.size() || lw_a[l].stages.size() != lw_b[l].stages.size()) {
      continue;
    }
    for (size_t s = 0; s < lw_a[l].stages.size(); ++s) {
      const auto& st = lw_a[l].stages[s];
      if (floor_non_once_only && (st.is_head_last_only || st.is_weight_upload_group || st.is_expert_hold_upload)) {
        continue;
      }
      if (!work_stage_identical(st, lw_mid[l].stages[s]) || !work_stage_identical(st, lw_b[l].stages[s])) {
        continue;
      }
      double d = 0.0, ns = 0.0;
      bool est = false;
      if (!eval_fast_stage(st, ts, speed, cpu_threads, width, p_a, ram_mode, d, ns, est) || est) {
        return true;
      }
    }
  }
  return false;
}

// Fast zero-alloc prebound single-pass evaluator for intervals [a, b] where all
// varying stage bytes/flops are verified linear and no context breakpoints lie inside (a, b).
struct FastSinglePassRunner {
  struct Node {
    interfaces::WorkStage stage;
    int layer = 0;
    int stage_idx = 0;
    int seq = 0;
    int assigned_slot = -1;
    int device = 0;
    bool is_last_subpass = true;
    bool is_once_stage = false;
    bool is_const = true;
    int var_class = -1;
    double const_dur = 0.0;
    double const_noise = 0.0;
    double ram_bytes = 0.0;
  };
  struct VarClass {
    interfaces::WorkStage proto;
    double flops_a = 0.0;
    double flops_slope = 0.0;
    double bytes_a = 0.0;
    double bytes_slope = 0.0;
    bool ok = false;
    double dur = 0.0;
    double noise = 0.0;
    double ram_bytes = 0.0;
    bool est = false;
  };

  int p_a = 0;
  int width = 1;
  int cpu_threads = 1;
  int n_slots = 1;
  int n_layers = 0;
  bool vertical = false;
  bool pure_single_gpu = false;
  bool has_pcie_dev = false;
  int num_active_devs = 0;
  int active_devs[6] = {0, 0, 0, 0, 0, 0};
  bool any_const_est = false;
  bool const_ok = true;
  double const_gpu_ms = 0.0;
  double const_noise_ms = 0.0;
  double const_dev_floor[6] = {0, 0, 0, 0, 0, 0};
  uint8_t active_dev_mask = 0;
  RamContentionMode ram_mode = RamContentionMode::conservative_serialized;
  const ConcurrentRamProfile* ram_prof = nullptr;
  const SpeedTable* speed = nullptr;
  const TimeSource* ts = nullptr;

  std::vector<Node> nodes;
  std::vector<VarClass> var_classes;
  std::vector<int> topo;
  std::vector<int> pred_offsets;
  std::vector<int> pred_edges;
  std::vector<int> succ_offsets;
  std::vector<int> succ_edges;

  // Scratch vectors sized once for zero-alloc per-p evaluation:
  std::vector<double> nom_dur;
  std::vector<double> node_ram_bytes;
  std::vector<double> rem_work;
  std::vector<double> solo_rate;
  std::vector<int> rem_indeg;
  std::vector<double> starts;
  std::vector<double> ends;
  std::vector<double> pred_ready;
  std::vector<double> slot_free;
  std::vector<double> slot_uploaded;
  std::vector<double> layer_gpu_end;
  std::vector<std::vector<int>> ready_q;

  bool init_floor(const std::vector<interfaces::LayerWork>& lw_a, const std::vector<interfaces::LayerWork>& lw_b,
                  int interval_a, int interval_b, int w, int cpu_t, const TimeSource& time_src) {
    p_a = interval_a;
    width = w;
    cpu_threads = cpu_t;
    n_layers = int(lw_a.size());
    ts = &time_src;
    speed = time_src.speed();
    if (!speed) return false;
    ram_prof = nullptr;
    ram_mode = has_healthy_concurrent_ram(speed, cpu_threads) ? RamContentionMode::joint_measured_rates
                                                              : RamContentionMode::conservative_serialized;
    nodes.clear();
    var_classes.clear();
    const double span = double(std::max(1, interval_b - interval_a));
    any_const_est = false;
    const_ok = true;
    const_gpu_ms = 0.0;
    const_noise_ms = 0.0;
    for (int d = 0; d < 6; ++d) const_dev_floor[d] = 0.0;
    active_dev_mask = 0;
    pure_single_gpu = false;

    for (size_t l = 0; l < lw_a.size(); ++l) {
      if (lw_a[l].stages.size() != lw_b[l].stages.size()) return false;
      for (size_t s = 0; s < lw_a[l].stages.size(); ++s) {
        const auto& st_a = lw_a[l].stages[s];
        const auto& st_b = lw_b[l].stages[s];
        if (st_a.is_head_last_only || st_a.is_weight_upload_group || st_a.is_expert_hold_upload) continue;
        Node nd;
        nd.stage = st_a;
        nd.layer = int(l);
        nd.stage_idx = int(s);
        nd.device = static_cast<int>(st_a.device);
        nd.is_once_stage = false;
        if (nd.device >= 0 && nd.device < 6) active_dev_mask |= uint8_t(1u << nd.device);
        if (st_a.flops == st_b.flops && st_a.bytes == st_b.bytes &&
            same_cpu_items_exact(st_a.cpu_items, st_b.cpu_items)) {
          nd.is_const = true;
          bool est = false;
          if (!eval_fast_stage(st_a, *ts, *speed, cpu_threads, width, p_a, ram_mode, nd.const_dur, nd.const_noise,
                               est)) {
            const_ok = false;
            return true;
          }
          if (est) any_const_est = true;
          if (nd.device >= 0 && nd.device < 6) const_dev_floor[nd.device] += nd.const_dur;
        } else {
          if (!same_cpu_items_exact(st_a.cpu_items, st_b.cpu_items)) return false;
          nd.is_const = false;
          const double f_slope = (st_b.flops - st_a.flops) / span;
          const double b_slope = (st_b.bytes - st_a.bytes) / span;
          int found_vc = -1;
          for (size_t c = 0; c < var_classes.size(); ++c) {
            const auto& vc = var_classes[c];
            if (vc.proto.stage_id == st_a.stage_id && vc.proto.device == st_a.device &&
                vc.proto.precision == st_a.precision && vc.proto.kernel == st_a.kernel &&
                vc.proto.pinned_host == st_a.pinned_host && vc.proto.needs_copy_start == st_a.needs_copy_start &&
                vc.proto.needs_sync == st_a.needs_sync && vc.proto.dims == st_a.dims &&
                vc.flops_a == st_a.flops && vc.flops_slope == f_slope && vc.bytes_a == st_a.bytes &&
                vc.bytes_slope == b_slope && same_cpu_items_exact(vc.proto.cpu_items, st_a.cpu_items)) {
              found_vc = int(c);
              break;
            }
          }
          if (found_vc < 0) {
            found_vc = int(var_classes.size());
            VarClass vc;
            vc.proto = st_a;
            vc.flops_a = st_a.flops;
            vc.flops_slope = f_slope;
            vc.bytes_a = st_a.bytes;
            vc.bytes_slope = b_slope;
            var_classes.push_back(std::move(vc));
          }
          nd.var_class = found_vc;
        }
        nodes.push_back(std::move(nd));
      }
    }
    return true;
  }

  bool init(const ScheduleScratch& sc_a, const std::vector<interfaces::LayerWork>& lw_a,
            const std::vector<interfaces::LayerWork>& lw_b, int interval_a, int interval_b, int w,
            bool vert, int cpu_t, const TimeSource& time_src, bool floor_mode) {
    using Device = interfaces::WorkStage::Device;
    p_a = interval_a;
    width = w;
    cpu_threads = cpu_t;
    n_layers = int(lw_a.size());
    vertical = vert;
    ts = &time_src;
    speed = time_src.speed();
    if (!speed) return false;
    const size_t N = sc_a.items.size();
    if (N == 0 || sc_a.topo.size() != N) return false;
    if (!sc_a.blocks.empty()) return false;

    bool any_pageable = false;
    for (const auto& lw : lw_a) {
      for (const auto& st : lw.stages) {
        if (fast_stage_uses_ram(st.device) && !st.pinned_host) any_pageable = true;
      }
    }
    const HostMemoryClass hmc = any_pageable ? HostMemoryClass::pageable : HostMemoryClass::pinned;
    ram_prof = fast_find_concurrent_ram_profile(*speed, cpu_threads, hmc);
    const bool has_shared = is_measured_transfer_rate(speed->shared_ram_bytes_per_ms);
    ram_mode = ram_prof != nullptr
                   ? RamContentionMode::joint_measured_rates
                   : (has_shared ? RamContentionMode::aggregate_bandwidth_cap
                                 : RamContentionMode::conservative_serialized);
    if (!floor_mode && ram_mode == RamContentionMode::aggregate_bandwidth_cap) return false;

    n_slots = int(std::max<size_t>(1, sc_a.slot_free.size()));
    nodes.clear();
    nodes.resize(N);
    var_classes.clear();
    topo = sc_a.topo;
    pred_offsets = sc_a.pred_offsets;
    pred_edges = sc_a.pred_edges;
    succ_offsets = sc_a.succ_offsets;
    succ_edges = sc_a.succ_edges;

    const double span = double(std::max(1, interval_b - interval_a));
    any_const_est = false;
    const_ok = true;
    const_gpu_ms = 0.0;
    const_noise_ms = 0.0;
    for (int d = 0; d < 6; ++d) const_dev_floor[d] = 0.0;
    active_dev_mask = 0;

    bool only_gpu = true;
    for (size_t i = 0; i < N; ++i) {
      const auto& it = sc_a.items[i];
      if (it.layer < 0 || size_t(it.layer) >= lw_a.size() || it.stage_idx < 0 ||
          size_t(it.stage_idx) >= lw_a[size_t(it.layer)].stages.size()) {
        return false;
      }
      const auto& st_a = lw_a[size_t(it.layer)].stages[size_t(it.stage_idx)];
      const auto& st_b = lw_b[size_t(it.layer)].stages[size_t(it.stage_idx)];
      Node& nd = nodes[i];
      nd.stage = st_a;
      nd.layer = it.layer;
      nd.stage_idx = it.stage_idx;
      nd.seq = it.seq;
      nd.assigned_slot = it.assigned_slot;
      nd.device = static_cast<int>(st_a.device);
      nd.is_last_subpass = it.is_last_subpass_in_group;
      nd.is_once_stage = st_a.is_head_last_only || st_a.is_weight_upload_group || st_a.is_expert_hold_upload;
      nd.ram_bytes = fast_stage_uses_ram(st_a.device) ? fast_stage_ram_bytes(st_a) : 0.0;
      if (nd.device != static_cast<int>(Device::gpu) || st_a.waits_for_weight_buffer ||
          st_a.is_expert_hold_upload || st_a.needs_host_bounce) {
        only_gpu = false;
      }
      if (!floor_mode || !nd.is_once_stage) {
        if (nd.device >= 0 && nd.device < 6) active_dev_mask |= uint8_t(1u << nd.device);
      }

      if (floor_mode && nd.is_once_stage) {
        nd.is_const = true;
        nd.const_dur = 0.0;
        nd.const_noise = 0.0;
        continue;
      }

      if (st_a.flops == st_b.flops && st_a.bytes == st_b.bytes && same_cpu_items_exact(st_a.cpu_items, st_b.cpu_items)) {
        nd.is_const = true;
        bool est = false;
        if (!eval_fast_stage(st_a, *ts, *speed, cpu_threads, width, p_a, ram_mode, nd.const_dur, nd.const_noise,
                             est)) {
          const_ok = false;
          return true;
        }
        if (est) any_const_est = true;
        if (nd.device == static_cast<int>(Device::gpu)) const_gpu_ms += nd.const_dur;
        const_noise_ms += nd.const_noise;
        if (!floor_mode || !nd.is_once_stage) {
          if (nd.device >= 0 && nd.device < 6) const_dev_floor[nd.device] += nd.const_dur;
        }
      } else {
        if (!same_cpu_items_exact(st_a.cpu_items, st_b.cpu_items)) return false;
        nd.is_const = false;
        const double f_slope = (st_b.flops - st_a.flops) / span;
        const double b_slope = (st_b.bytes - st_a.bytes) / span;
        int found_vc = -1;
        for (size_t c = 0; c < var_classes.size(); ++c) {
          const auto& vc = var_classes[c];
          if (vc.proto.stage_id == st_a.stage_id && vc.proto.device == st_a.device &&
              vc.proto.precision == st_a.precision && vc.proto.kernel == st_a.kernel &&
              vc.proto.pinned_host == st_a.pinned_host && vc.proto.needs_copy_start == st_a.needs_copy_start &&
              vc.proto.needs_sync == st_a.needs_sync && vc.proto.dims == st_a.dims &&
              vc.flops_a == st_a.flops && vc.flops_slope == f_slope && vc.bytes_a == st_a.bytes &&
              vc.bytes_slope == b_slope) {
            found_vc = int(c);
            break;
          }
        }
        if (found_vc < 0) {
          found_vc = int(var_classes.size());
          VarClass vc;
          vc.proto = st_a;
          vc.flops_a = st_a.flops;
          vc.flops_slope = f_slope;
          vc.bytes_a = st_a.bytes;
          vc.bytes_slope = b_slope;
          var_classes.push_back(std::move(vc));
        }
        nd.var_class = found_vc;
      }
    }

    pure_single_gpu = only_gpu && !floor_mode;
    num_active_devs = 0;
    for (int d = 0; d < 6; ++d) {
      if (active_dev_mask & uint8_t(1u << d)) active_devs[num_active_devs++] = d;
    }
    has_pcie_dev = (active_dev_mask & (uint8_t(1u << static_cast<int>(Device::pcie_h2d)) |
                                       uint8_t(1u << static_cast<int>(Device::pcie_d2h)))) != 0;
    nom_dur.assign(N, 0.0);
    node_ram_bytes.assign(N, 0.0);
    rem_work.assign(N, 0.0);
    solo_rate.assign(N, 1.0);
    rem_indeg.assign(N, 0);
    starts.assign(N, 0.0);
    ends.assign(N, 0.0);
    pred_ready.assign(N, 0.0);
    slot_free.assign(size_t(n_slots), 0.0);
    slot_uploaded.assign(size_t(n_slots), 0.0);
    layer_gpu_end.assign(size_t(std::max(1, n_layers)), 0.0);
    ready_q.resize(6);
    for (int d = 0; d < 6; ++d) ready_q[size_t(d)].reserve(N);
    return true;
  }

  bool eval_point(int p, double& ms_out, double& noise_out, bool& est_out, double* dev_floor_out = nullptr) {
    using Device = interfaces::WorkStage::Device;
    if (!const_ok) return false;
    const double dp = double(p - p_a);
    est_out = any_const_est;
    double var_noise = 0.0;
    double var_gpu = 0.0;
    if (dev_floor_out) {
      for (int d = 0; d < 6; ++d) dev_floor_out[d] = const_dev_floor[d];
    }
    for (auto& vc : var_classes) {
      vc.proto.flops = vc.flops_a + dp * vc.flops_slope;
      vc.proto.bytes = vc.bytes_a + dp * vc.bytes_slope;
      vc.ram_bytes = fast_stage_uses_ram(vc.proto.device) ? fast_stage_ram_bytes(vc.proto) : 0.0;
      vc.est = false;
      vc.ok = eval_fast_stage(vc.proto, *ts, *speed, cpu_threads, width, p, ram_mode, vc.dur, vc.noise, vc.est);
      if (!vc.ok) return false;
      if (vc.est) est_out = true;
    }

    if (dev_floor_out) {
      for (const auto& nd : nodes) {
        if (nd.is_const || nd.is_once_stage) continue;
        const auto& vc = var_classes[size_t(nd.var_class)];
        if (nd.device >= 0 && nd.device < 6) dev_floor_out[nd.device] += vc.dur;
      }
      ms_out = 0.0;
      for (int d = 0; d < 6; ++d) ms_out = std::max(ms_out, dev_floor_out[d]);
      noise_out = 0.0;
      return true;
    }

    if (pure_single_gpu) {
      for (const auto& nd : nodes) {
        if (!nd.is_const) {
          const auto& vc = var_classes[size_t(nd.var_class)];
          var_gpu += vc.dur;
          var_noise += vc.noise;
        }
      }
      ms_out = const_gpu_ms + var_gpu;
      noise_out = const_noise_ms + var_noise;
      return true;
    }

    const size_t N = nodes.size();
    for (size_t i = 0; i < N; ++i) {
      const auto& nd = nodes[i];
      const double dur = nd.is_const ? nd.const_dur : var_classes[size_t(nd.var_class)].dur;
      const double rb = nd.is_const ? nd.ram_bytes : var_classes[size_t(nd.var_class)].ram_bytes;
      if (!nd.is_const) var_noise += var_classes[size_t(nd.var_class)].noise;
      nom_dur[i] = dur;
      node_ram_bytes[i] = rb;
      if (ram_mode == RamContentionMode::joint_measured_rates) {
        if (fast_stage_uses_ram(nd.stage.device) && rb > 0.0 && dur > 0.0) {
          rem_work[i] = rb;
          solo_rate[i] = rb / dur;
        } else {
          rem_work[i] = dur;
          solo_rate[i] = 1.0;
        }
      }
    }
    noise_out = const_noise_ms + var_noise;

    std::fill(slot_free.begin(), slot_free.end(), 0.0);
    std::fill(slot_uploaded.begin(), slot_uploaded.end(), 0.0);
    double expert_slot_free[3] = {0.0, 0.0, 0.0};

    if (ram_mode != RamContentionMode::joint_measured_rates) {
      // Conservative serialized single-pass topological DP (zero heap allocs).
      std::fill(layer_gpu_end.begin(), layer_gpu_end.end(), 0.0);
      double dev_t[6] = {0, 0, 0, 0, 0, 0};
      double t_ram = 0.0;
      double finish = 0.0;
      for (int n : topo) {
        const auto& nd = nodes[size_t(n)];
        const auto& st = nd.stage;
        const bool uses_ram = fast_stage_uses_ram(st.device);
        double start = uses_ram ? t_ram : dev_t[nd.device];
        for (int k = pred_offsets[size_t(n)]; k < pred_offsets[size_t(n) + 1]; ++k) {
          start = std::max(start, ends[size_t(pred_edges[size_t(k)])]);
        }
        if (st.waits_for_prev_layer_gpu && nd.layer > 0) {
          start = std::max(start, layer_gpu_end[size_t(nd.layer - 1)]);
        }
        auto resolve_slot = [](const Node& node, size_t cap) -> size_t {
          if (node.assigned_slot >= 0) return size_t(node.assigned_slot) % cap;
          if (node.stage.weight_buffer_slot >= 0) return size_t(node.stage.weight_buffer_slot) % cap;
          return 0u;
        };
        if (st.needs_host_bounce && st.device == Device::host_ram_stage && !slot_uploaded.empty()) {
          const size_t sl = resolve_slot(nd, slot_uploaded.size());
          start = std::max(start, slot_uploaded[sl]);
        }
        if (st.waits_for_weight_buffer && !slot_free.empty()) {
          const size_t sl = resolve_slot(nd, slot_free.size());
          start = std::max(start, slot_free[sl]);
          if (st.needs_host_bounce) start = std::max(start, slot_uploaded[sl]);
        }
        if (st.is_expert_hold_upload && st.expert_hold_slot >= 0 && st.expert_hold_slot < 3) {
          start = std::max(start, expert_slot_free[st.expert_hold_slot]);
        }
        const double end = start + nom_dur[size_t(n)];
        ends[size_t(n)] = end;
        finish = std::max(finish, end);
        if (st.waits_for_weight_buffer && !slot_uploaded.empty()) {
          const size_t sl = resolve_slot(nd, slot_uploaded.size());
          slot_uploaded[sl] = std::max(slot_uploaded[sl], end);
        } else {
          if (nd.device == static_cast<int>(Device::gpu) && nd.layer >= 0 && size_t(nd.layer) < layer_gpu_end.size()) {
            layer_gpu_end[size_t(nd.layer)] = std::max(layer_gpu_end[size_t(nd.layer)], end);
          }
          if (st.releases_weight_buffer && nd.is_last_subpass && !slot_free.empty()) {
            const size_t sl = resolve_slot(nd, slot_free.size());
            slot_free[sl] = std::max(slot_free[sl], end);
          }
          if (st.releases_expert_hold && nd.is_last_subpass) {
            for (int b = 0; b < 3; ++b) {
              if (st.expert_hold_release_mask & (1u << b)) expert_slot_free[b] = std::max(expert_slot_free[b], end);
            }
          }
        }
        if (uses_ram) t_ram = end;
        else dev_t[nd.device] = end;
      }
      ms_out = finish;
      return true;
    }

    // Joint measured RAM contention rates discrete-event simulation (mirrors Scheduler::schedule 100%).
    const auto& prof = *ram_prof;
    for (int di = 0; di < num_active_devs; ++di) ready_q[size_t(active_devs[di])].clear();
    std::fill(pred_ready.begin(), pred_ready.end(), 0.0);
    int active[6] = {-1, -1, -1, -1, -1, -1};
    double dev_ready_t[6] = {0, 0, 0, 0, 0, 0};
    for (size_t i = 0; i < N; ++i) {
      rem_indeg[i] = pred_offsets[i + 1] - pred_offsets[i];
      if (rem_indeg[i] == 0) ready_q[size_t(nodes[i].device)].push_back(int(i));
    }
    auto resolve_slot_idx = [](const Node& node, size_t cap) -> size_t {
      if (node.assigned_slot >= 0) return size_t(node.assigned_slot) % cap;
      if (node.stage.weight_buffer_slot >= 0) return size_t(node.stage.weight_buffer_slot) % cap;
      return 0u;
    };
    auto node_release_t = [&](int idx) -> double {
      const auto& nd = nodes[size_t(idx)];
      const auto& st = nd.stage;
      double r = std::max(dev_ready_t[nd.device], pred_ready[size_t(idx)]);
      if (st.waits_for_weight_buffer && !slot_free.empty()) {
        const size_t sl = resolve_slot_idx(nd, slot_free.size());
        r = std::max(r, slot_free[sl]);
        if (st.needs_host_bounce && sl < slot_uploaded.size()) r = std::max(r, slot_uploaded[sl]);
      }
      if (st.is_expert_hold_upload && st.expert_hold_slot >= 0 && st.expert_hold_slot < 3) {
        r = std::max(r, expert_slot_free[st.expert_hold_slot]);
      }
      return r;
    };
    auto complete_node = [&](int idx, double end_t) {
      const auto& nd = nodes[size_t(idx)];
      const auto& st = nd.stage;
      ends[size_t(idx)] = end_t;
      dev_ready_t[nd.device] = std::max(dev_ready_t[nd.device], end_t);
      if (st.waits_for_weight_buffer && !slot_uploaded.empty()) {
        const size_t sl = resolve_slot_idx(nd, slot_uploaded.size());
        slot_uploaded[sl] = std::max(slot_uploaded[sl], end_t);
      }
      if (st.releases_weight_buffer && nd.is_last_subpass && !slot_free.empty()) {
        const size_t sl = resolve_slot_idx(nd, slot_free.size());
        slot_free[sl] = std::max(slot_free[sl], end_t);
      }
      if (st.releases_expert_hold && nd.is_last_subpass) {
        for (int b = 0; b < 3; ++b) {
          if (st.expert_hold_release_mask & (1u << b)) expert_slot_free[b] = std::max(expert_slot_free[b], end_t);
        }
      }
      for (int k = succ_offsets[size_t(idx)]; k < succ_offsets[size_t(idx) + 1]; ++k) {
        const int v = succ_edges[size_t(k)];
        if (end_t > pred_ready[size_t(v)]) pred_ready[size_t(v)] = end_t;
        if (--rem_indeg[size_t(v)] == 0) ready_q[size_t(nodes[size_t(v)].device)].push_back(v);
      }
    };

    double t = 0.0;
    size_t completed = 0;
    while (completed < N) {
      double next_rel = std::numeric_limits<double>::infinity();
      bool started_any_zero = true;
      while (started_any_zero) {
        started_any_zero = false;
        next_rel = std::numeric_limits<double>::infinity();
        for (int di = 0; di < num_active_devs; ++di) {
          const int d = active_devs[di];
          if (active[d] >= 0 || ready_q[size_t(d)].empty()) continue;
          auto& rq = ready_q[size_t(d)];
          size_t best_pos = 0;
          double best_r = node_release_t(rq[0]);
          int best_seq = nodes[size_t(rq[0])].seq;
          for (size_t q = 1; q < rq.size(); ++q) {
            const int cand = rq[q];
            const double cr = node_release_t(cand);
            const int cseq = nodes[size_t(cand)].seq;
            if (cr < best_r - 1e-12 || (std::fabs(cr - best_r) <= 1e-12 && cseq < best_seq)) {
              best_pos = q;
              best_r = cr;
              best_seq = cseq;
            }
          }
          if (best_r <= t + 1e-12) {
            const int u = rq[best_pos];
            rq[best_pos] = rq.back();
            rq.pop_back();
            starts[size_t(u)] = t;
            if (rem_work[size_t(u)] <= 1e-12) {
              complete_node(u, t);
              ++completed;
              started_any_zero = true;
            } else {
              active[d] = u;
            }
          } else {
            next_rel = std::min(next_rel, best_r);
          }
        }
      }
      if (completed >= N) break;
      const bool cpu_on = has_pcie_dev && (active[static_cast<int>(Device::cpu)] >= 0);
      const bool h2d_on = has_pcie_dev && (active[static_cast<int>(Device::pcie_h2d)] >= 0);
      const bool d2h_on = has_pcie_dev && (active[static_cast<int>(Device::pcie_d2h)] >= 0);
      bool any_active = false;
      double eff_rate[6] = {1, 1, 1, 1, 1, 1};
      double min_dt = std::isfinite(next_rel) ? std::max(0.0, next_rel - t) : std::numeric_limits<double>::infinity();
      for (int di = 0; di < num_active_devs; ++di) {
        const int d = active_devs[di];
        const int u = active[d];
        if (u < 0) continue;
        any_active = true;
        double rate = solo_rate[size_t(u)];
        if (has_pcie_dev) {
          const double u_rb = node_ram_bytes[size_t(u)];
          const bool has_bytes = u_rb > 0.0 && nom_dur[size_t(u)] > 0.0;
          if (d == static_cast<int>(Device::cpu) && (h2d_on || d2h_on)) {
            if (has_bytes && prof.concurrent_cpu_bytes_per_ms > 0.0) {
              rate = std::min(rate, prof.concurrent_cpu_bytes_per_ms);
            } else if (!has_bytes && prof.cpu_solo_bytes_per_ms > 0.0 && prof.concurrent_cpu_bytes_per_ms > 0.0) {
              rate = std::min(1.0, prof.concurrent_cpu_bytes_per_ms / prof.cpu_solo_bytes_per_ms);
            }
          } else if (d == static_cast<int>(Device::pcie_h2d)) {
            if (cpu_on && prof.concurrent_dma_h2d_bytes_per_ms > 0.0) {
              rate = has_bytes ? std::min(rate, prof.concurrent_dma_h2d_bytes_per_ms)
                               : (prof.dma_h2d_solo_bytes_per_ms > 0.0
                                      ? std::min(rate, prof.concurrent_dma_h2d_bytes_per_ms / prof.dma_h2d_solo_bytes_per_ms)
                                      : rate);
            }
            if (d2h_on && prof.concurrent_h2d_with_d2h_bytes_per_ms > 0.0) {
              rate = has_bytes
                         ? std::min(rate, prof.concurrent_h2d_with_d2h_bytes_per_ms)
                         : (prof.dma_h2d_solo_bytes_per_ms > 0.0
                                ? std::min(rate, prof.concurrent_h2d_with_d2h_bytes_per_ms / prof.dma_h2d_solo_bytes_per_ms)
                                : rate);
            }
          } else if (d == static_cast<int>(Device::pcie_d2h)) {
            if (cpu_on && prof.concurrent_dma_d2h_bytes_per_ms > 0.0) {
              rate = has_bytes ? std::min(rate, prof.concurrent_dma_d2h_bytes_per_ms)
                               : (prof.dma_d2h_solo_bytes_per_ms > 0.0
                                      ? std::min(rate, prof.concurrent_dma_d2h_bytes_per_ms / prof.dma_d2h_solo_bytes_per_ms)
                                      : rate);
            }
            if (h2d_on && prof.concurrent_d2h_with_h2d_bytes_per_ms > 0.0) {
              rate = has_bytes
                         ? std::min(rate, prof.concurrent_d2h_with_h2d_bytes_per_ms)
                         : (prof.dma_d2h_solo_bytes_per_ms > 0.0
                                ? std::min(rate, prof.concurrent_d2h_with_h2d_bytes_per_ms / prof.dma_d2h_solo_bytes_per_ms)
                                : rate);
            }
          }
          if (!(rate > 0.0)) rate = solo_rate[size_t(u)];
        }
        eff_rate[d] = rate;
        min_dt = std::min(min_dt, rem_work[size_t(u)] / rate);
      }
      if (!any_active) {
        if (!std::isfinite(next_rel)) return false;
        t = next_rel;
        continue;
      }
      t += min_dt;
      for (int di = 0; di < num_active_devs; ++di) {
        const int d = active_devs[di];
        const int u = active[d];
        if (u < 0) continue;
        rem_work[size_t(u)] -= eff_rate[d] * min_dt;
        const double u_rb = node_ram_bytes[size_t(u)];
        if (rem_work[size_t(u)] <=
            1e-9 * std::max(1.0, u_rb > 0.0 ? u_rb : nom_dur[size_t(u)])) {
          active[d] = -1;
          complete_node(u, t);
          ++completed;
        }
      }
    }
    double finish = 0.0;
    for (size_t i = 0; i < N; ++i) finish = std::max(finish, ends[i]);
    ms_out = finish;
    return true;
  }
};

// Populates ResiduePrefixTable OR CoupledFloorPrefix across [0..max_p] using
// exact reference pricing, constant-interval fast fill, unpriceable constant-stage
// short-circuits, and zero-alloc prebound interval runners.
void populate_prefix_intervals(
    const OffloadPlan& plan, const QuotedCandidate* quote,
    std::span<const interfaces::LayerPlacementInput> layer_inputs, const std::string& pkey,
    const PassPricer& pricer, int width, int max_p, const std::vector<std::pair<int, int>>& intervals,
    const std::function<bool(int, int)>& is_straddling, PassPricerScratch& scratch, bool floor_mode,
    ResiduePrefixTable* rp_out, CoupledFloorPrefix* fp_out) {
  const TimeSource& ts = pricer.time_source();
  const SpeedTable* spd = ts.speed();
  const int cpu_t = pricer.baked().cpu_threads;
  const bool vertical = (plan.order == interfaces::PrefillOrder::layer_by_layer);
  const WorkPhase wphase = (width <= FLYX_MAX_ROWS) ? WorkPhase::decode : WorkPhase::prefill;
  const bool has_blk_m = pricer.has_measured_blocks_for(pkey);

  // Per-point dense workspace [0..max_p] before deciding unpriceable vector allocation:
  const size_t n_pts = size_t(max_p + 1);
  std::vector<uint8_t> pt_ok(n_pts, 0);
  std::vector<uint8_t> pt_written(n_pts, 0);
  std::vector<double> pt_ms(floor_mode ? 0 : n_pts, 0.0);
  std::vector<double> pt_noise(floor_mode ? 0 : n_pts, 0.0);
  std::array<std::vector<double>, 6> pt_dev;
  if (floor_mode) {
    for (int d = 0; d < 6; ++d) pt_dev[size_t(d)].assign(n_pts, 0.0);
  }
  uint8_t used_dev_mask = 0;

  std::vector<interfaces::LayerWork> lw_a, lw_q3, lw_mid, lw_b;
  FastSinglePassRunner runner;

  auto copy_per_pass_work = [&](std::vector<interfaces::LayerWork>& dst) {
    if (!scratch.per_pass_work.empty() && scratch.per_pass_work[0].size() == layer_inputs.size()) {
      for (const auto& lw : scratch.per_pass_work[0]) {
        if (!lw.valid) {
          dst.clear();
          return;
        }
      }
      dst = scratch.per_pass_work[0];
    } else {
      dst.clear();
    }
  };

  auto resolve_ram_mode = [&](const std::vector<interfaces::LayerWork>& lws) -> RamContentionMode {
    if (!spd) return RamContentionMode::conservative_serialized;
    bool any_pageable = false;
    for (const auto& lw : lws) {
      for (const auto& st : lw.stages) {
        if (fast_stage_uses_ram(st.device) && !st.pinned_host) any_pageable = true;
      }
    }
    const HostMemoryClass hmc = any_pageable ? HostMemoryClass::pageable : HostMemoryClass::pinned;
    if (fast_find_concurrent_ram_profile(*spd, cpu_t, hmc) != nullptr) {
      return RamContentionMode::joint_measured_rates;
    }
    return is_measured_transfer_rate(spd->shared_ram_bytes_per_ms)
               ? RamContentionMode::aggregate_bandwidth_cap
               : RamContentionMode::conservative_serialized;
  };

  auto eval_ref = [&](int p, double& ms_o, double& ns_o, double* dev_o) -> bool {
    PassShape ps{p, width, wphase, 0, {}};
    const PricedTime pt =
        pricer.passes_time(plan, std::span<const PassShape>(&ps, 1), nullptr, quote, &scratch, layer_inputs, &pkey);
    if (!floor_mode) {
      if (pt.ok && pt.proven) {
        ms_o = pt.ms;
        ns_o = pt.noise_ms;
        return true;
      }
      return false;
    }
    // In floor_mode, require formal PassPricer replay (same scalar/per-expert workload
    // representation and measurement domain) to succeed and prove the single pass, then
    // sum non-once stage solo durations per device cleanly.
    if (!pt.ok || !pt.proven) return false;
    if (scratch.per_pass_work.empty() || scratch.per_pass_work[0].size() != layer_inputs.size()) return false;
    bool est = false;
    for (const auto& lw : scratch.per_pass_work[0]) {
      if (!lw.valid || lw.routing_counted_by == interfaces::BytesCountedBy::estimate ||
          lw.access_pattern_counted_by == interfaces::BytesCountedBy::estimate) {
        est = true;
      }
    }
    if (est) return false;
    for (int d = 0; d < 6; ++d) dev_o[d] = 0.0;
    const RamContentionMode rm = resolve_ram_mode(scratch.per_pass_work[0]);
    for (const auto& lw : scratch.per_pass_work[0]) {
      for (const auto& st : lw.stages) {
        if (st.is_head_last_only || st.is_weight_upload_group || st.is_expert_hold_upload) continue;
        double d_ms = 0.0, d_ns = 0.0;
        if (!spd || !eval_fast_stage(st, ts, *spd, cpu_t, width, p, rm, d_ms, d_ns, est)) return false;
        const int di = static_cast<int>(st.device);
        if (di >= 0 && di < 6) {
          dev_o[di] += d_ms;
          used_dev_mask |= uint8_t(1u << di);
        }
      }
    }
    return !est;
  };

  auto set_point = [&](int p, bool ok, double ms, double ns, const double* dev_o) {
    pt_written[size_t(p)] = 1;
    pt_ok[size_t(p)] = ok ? 1 : 0;
    if (!floor_mode) {
      if (ok) {
        pt_ms[size_t(p)] = ms;
        pt_noise[size_t(p)] = ns;
      }
    } else if (ok && dev_o) {
      for (int d = 0; d < 6; ++d) {
        if (dev_o[d] > 0.0) {
          pt_dev[size_t(d)][size_t(p)] = dev_o[d];
          used_dev_mask |= uint8_t(1u << d);
        }
      }
    }
  };

  for (const auto& [a, b] : intervals) {
    if (a > b) continue;
    double ms_a = 0.0, ns_a = 0.0, dev_a[6] = {0, 0, 0, 0, 0, 0};
    const bool ok_a = eval_ref(a, ms_a, ns_a, dev_a);
    set_point(a, ok_a, ms_a, ns_a, dev_a);
    if (a == b) continue;
    if (b == a + 1) {
      double ms_b = 0.0, ns_b = 0.0, dev_b[6] = {0, 0, 0, 0, 0, 0};
      const bool ok_b = eval_ref(b, ms_b, ns_b, dev_b);
      set_point(b, ok_b, ms_b, ns_b, dev_b);
      continue;
    }

    copy_per_pass_work(lw_a);

    const int mid = a + (b - a + 1) / 2;
    const int q3 = (b - a >= 3) ? (a + (b - a) / 3) : mid;
    double ms_b = 0.0, ns_b = 0.0, dev_b[6] = {0, 0, 0, 0, 0, 0};
    const bool ok_b = eval_ref(b, ms_b, ns_b, dev_b);
    copy_per_pass_work(lw_b);

    double ms_m = 0.0, ns_m = 0.0, dev_m[6] = {0, 0, 0, 0, 0, 0};
    const bool ok_m = eval_ref(mid, ms_m, ns_m, dev_m);
    copy_per_pass_work(lw_mid);

    set_point(mid, ok_m, ms_m, ns_m, dev_m);
    set_point(b, ok_b, ms_b, ns_b, dev_b);

    // 1. Exact constant interval fill (e.g. Qwen4 [2049, 32783], unpriceable runs).
    // Never bypass measured_block_ms overrides that may cover interior points.
    const bool strad = is_straddling(a, b);
    if (!strad && !has_blk_m && ok_a == ok_m && ok_a == ok_b && !lw_a.empty() &&
        layer_work_stages_equal(lw_a, lw_mid, true) && layer_work_stages_equal(lw_mid, lw_b, true)) {
      bool values_eq = true;
      if (ok_a) {
        if (!floor_mode) {
          values_eq = std::fabs(ms_a - ms_m) <= 1e-12 && std::fabs(ms_a - ms_b) <= 1e-12 &&
                      std::fabs(ns_a - ns_m) <= 1e-12 && std::fabs(ns_a - ns_b) <= 1e-12;
        } else {
          for (int d = 0; d < 6 && values_eq; ++d) {
            if (std::fabs(dev_a[d] - dev_m[d]) > 1e-12 || std::fabs(dev_a[d] - dev_b[d]) > 1e-12) values_eq = false;
          }
        }
      }
      if (values_eq) {
        for (int p = a + 1; p < b; ++p) {
          if (!pt_written[size_t(p)]) set_point(p, ok_a, ms_a, ns_a, dev_a);
        }
        continue;
      }
    }

    // 2. Constant-stage unpriceable proof across entire interval [a, b].
    if (!has_blk_m && !ok_a && !ok_m && !ok_b && spd && lw_a.size() == layer_inputs.size()) {
      const RamContentionMode rm = resolve_ram_mode(lw_a);
      if (has_unpriceable_constant_stage(lw_a, lw_mid, lw_b, ts, *spd, cpu_t, width, a, rm, floor_mode)) {
        for (int p = a + 1; p < b; ++p) {
          if (!pt_written[size_t(p)]) {
            pt_ok[size_t(p)] = 0;
            pt_written[size_t(p)] = 1;
          }
        }
        continue;
      }
    }

    // 3. Fast prebound interval runner whenever graph topology is fixed, not straddling,
    //    no block overrides apply, and all varying stage flops/bytes/RAM-bytes are
    //    verified strictly affine across (a, q3, mid, b).
    bool use_runner = !strad && (spd != nullptr) && !has_blk_m && !lw_a.empty() &&
                      layer_work_stages_equal(lw_a, lw_mid, false) && layer_work_stages_equal(lw_mid, lw_b, false);
    if (use_runner) {
      if (q3 != mid) {
        double ms_q = 0.0, ns_q = 0.0, dev_q[6] = {0, 0, 0, 0, 0, 0};
        const bool ok_q = eval_ref(q3, ms_q, ns_q, dev_q);
        set_point(q3, ok_q, ms_q, ns_q, dev_q);
        copy_per_pass_work(lw_q3);
        if (lw_q3.empty() || !layer_work_stages_equal(lw_a, lw_q3, false)) {
          use_runner = false;
        }
      } else {
        lw_q3 = lw_mid;
      }
    }
    if (use_runner) {
      const double denom = double(b - a);
      const double f_m = double(mid - a) / denom;
      const double f_q = double(q3 - a) / denom;
      for (size_t l = 0; l < lw_a.size() && use_runner; ++l) {
        if (lw_a[l].routing_counted_by == interfaces::BytesCountedBy::estimate ||
            lw_q3[l].routing_counted_by == interfaces::BytesCountedBy::estimate ||
            lw_mid[l].routing_counted_by == interfaces::BytesCountedBy::estimate ||
            lw_b[l].routing_counted_by == interfaces::BytesCountedBy::estimate ||
            lw_a[l].access_pattern_counted_by == interfaces::BytesCountedBy::estimate ||
            lw_q3[l].access_pattern_counted_by == interfaces::BytesCountedBy::estimate ||
            lw_mid[l].access_pattern_counted_by == interfaces::BytesCountedBy::estimate ||
            lw_b[l].access_pattern_counted_by == interfaces::BytesCountedBy::estimate) {
          use_runner = false;
          break;
        }
        for (size_t s = 0; s < lw_a[l].stages.size(); ++s) {
          const auto& sa = lw_a[l].stages[s];
          const auto& sq = lw_q3[l].stages[s];
          const auto& sm = lw_mid[l].stages[s];
          const auto& sb = lw_b[l].stages[s];
          if (!same_cpu_items_exact(sa.cpu_items, sq.cpu_items) ||
              !same_cpu_items_exact(sa.cpu_items, sm.cpu_items) ||
              !same_cpu_items_exact(sa.cpu_items, sb.cpu_items)) {
            use_runner = false;
            break;
          }
          if (sa.flops == sb.flops && sa.bytes == sb.bytes) {
            if (sm.flops != sa.flops || sm.bytes != sa.bytes || sq.flops != sa.flops || sq.bytes != sa.bytes) {
              use_runner = false;
              break;
            }
            continue;
          }
          const double tol_f = 1e-8 * std::max({1.0, std::fabs(sa.flops), std::fabs(sb.flops)});
          const double tol_b = 1e-8 * std::max({1.0, std::fabs(sa.bytes), std::fabs(sb.bytes)});
          const double ef_m = sa.flops + f_m * (sb.flops - sa.flops);
          const double ef_q = sa.flops + f_q * (sb.flops - sa.flops);
          const double eb_m = sa.bytes + f_m * (sb.bytes - sa.bytes);
          const double eb_q = sa.bytes + f_q * (sb.bytes - sa.bytes);
          const double rb_a = fast_stage_uses_ram(sa.device) ? fast_stage_ram_bytes(sa) : 0.0;
          const double rb_q = fast_stage_uses_ram(sq.device) ? fast_stage_ram_bytes(sq) : 0.0;
          const double rb_m = fast_stage_uses_ram(sm.device) ? fast_stage_ram_bytes(sm) : 0.0;
          const double rb_b = fast_stage_uses_ram(sb.device) ? fast_stage_ram_bytes(sb) : 0.0;
          const double erb_m = rb_a + f_m * (rb_b - rb_a);
          const double erb_q = rb_a + f_q * (rb_b - rb_a);
          const double tol_rb = 1e-8 * std::max({1.0, std::fabs(rb_a), std::fabs(rb_b)});
          if (std::fabs(sm.flops - ef_m) > tol_f || std::fabs(sq.flops - ef_q) > tol_f ||
              std::fabs(sm.bytes - eb_m) > tol_b || std::fabs(sq.bytes - eb_q) > tol_b ||
              std::fabs(rb_m - erb_m) > tol_rb || std::fabs(rb_q - erb_q) > tol_rb) {
            use_runner = false;
            break;
          }
        }
      }
    }
    if (use_runner) {
      bool runner_ok = false;
      if (floor_mode) {
        runner_ok = runner.init_floor(lw_a, lw_b, a, b, width, cpu_t, ts);
      } else {
        // Rebuild schedule graph ONCE at p = a so scratch.schedule matches lw_a identically.
        PassShape ps_a{a, width, wphase, 0, {}};
        (void)pricer.passes_time(plan, std::span<const PassShape>(&ps_a, 1), nullptr, quote, &scratch, layer_inputs,
                                 &pkey);
        copy_per_pass_work(lw_a);
        runner_ok = !lw_a.empty() && runner.init(scratch.schedule, lw_a, lw_b, a, b, width, vertical, cpu_t, ts, false);
      }
      if (runner_ok) {
        used_dev_mask |= runner.active_dev_mask;
        for (int p = a + 1; p < b; ++p) {
          if (pt_written[size_t(p)]) continue;
          double m_p = 0.0, n_p = 0.0, d_p[6] = {0, 0, 0, 0, 0, 0};
          bool est_p = false;
          const bool r_ok = runner.eval_point(p, m_p, n_p, est_p, floor_mode ? d_p : nullptr);
          set_point(p, r_ok && !est_p, m_p, n_p, floor_mode ? d_p : nullptr);
        }
        continue;
      }
    }

    // 4. Exact point-by-point fallback for straddling or nonlinear intervals.
    for (int p = a + 1; p < b; ++p) {
      if (pt_written[size_t(p)]) continue;
      double m_p = 0.0, n_p = 0.0, d_p[6] = {0, 0, 0, 0, 0, 0};
      const bool r_ok = eval_ref(p, m_p, n_p, d_p);
      set_point(p, r_ok, m_p, n_p, d_p);
    }
  }

  // Materialize residue prefix chains P(p) = P(p - width) + val(p) cleanly.
  bool any_ok = false;
  bool any_unp = false;
  for (size_t i = 0; i < n_pts; ++i) {
    if (pt_ok[i]) any_ok = true;
    else any_unp = true;
  }

  if (rp_out) {
    rp_out->width = width;
    rp_out->max_p = max_p;
    rp_out->has_any_unpriceable = any_unp;
    rp_out->all_unpriceable = !any_ok;
    if (!any_ok) {
      rp_out->min_pass_ms = 0.0;
      rp_out->prefix_ms.clear();
      rp_out->prefix_noise.clear();
      rp_out->prefix_unpriceable.clear();
      return;
    }
    rp_out->prefix_ms.assign(n_pts, 0.0);
    rp_out->prefix_noise.assign(n_pts, 0.0);
    if (any_unp) rp_out->prefix_unpriceable.assign(n_pts, 0);
    else rp_out->prefix_unpriceable.clear();
    double min_ms = std::numeric_limits<double>::infinity();
    for (int p = 0; p <= max_p; ++p) {
      const int prev = p - width;
      const double prev_ms = prev >= 0 ? rp_out->prefix_ms[size_t(prev)] : 0.0;
      const double prev_ns = prev >= 0 ? rp_out->prefix_noise[size_t(prev)] : 0.0;
      if (pt_ok[size_t(p)]) {
        rp_out->prefix_ms[size_t(p)] = prev_ms + pt_ms[size_t(p)];
        rp_out->prefix_noise[size_t(p)] = prev_ns + pt_noise[size_t(p)];
        if (any_unp) rp_out->prefix_unpriceable[size_t(p)] = prev >= 0 ? rp_out->prefix_unpriceable[size_t(prev)] : 0;
        min_ms = std::min(min_ms, pt_ms[size_t(p)]);
      } else {
        rp_out->prefix_ms[size_t(p)] = prev_ms;
        rp_out->prefix_noise[size_t(p)] = prev_ns;
        if (any_unp) {
          rp_out->prefix_unpriceable[size_t(p)] = (prev >= 0 ? rp_out->prefix_unpriceable[size_t(prev)] : 0) + 1;
        }
      }
    }
    rp_out->min_pass_ms = std::isfinite(min_ms) ? min_ms : 0.0;
  }

  if (fp_out) {
    fp_out->width = width;
    fp_out->max_p = max_p;
    fp_out->valid = true;
    fp_out->has_any_unpriceable = any_unp;
    fp_out->all_unpriceable = !any_ok;
    fp_out->active_dev_mask = used_dev_mask;
    for (int d = 0; d < 6; ++d) fp_out->dev_prefix_ms[size_t(d)].clear();
    fp_out->prefix_unpriceable.clear();
    if (!any_ok) return;
    if (any_unp) fp_out->prefix_unpriceable.assign(n_pts, 0);
    for (int d = 0; d < 6; ++d) {
      if (used_dev_mask & uint8_t(1u << d)) fp_out->dev_prefix_ms[size_t(d)].assign(n_pts, 0.0);
    }
    for (int p = 0; p <= max_p; ++p) {
      const int prev = p - width;
      if (pt_ok[size_t(p)]) {
        for (int d = 0; d < 6; ++d) {
          if (!(used_dev_mask & uint8_t(1u << d))) continue;
          const double prev_d = prev >= 0 ? fp_out->dev_prefix_ms[size_t(d)][size_t(prev)] : 0.0;
          fp_out->dev_prefix_ms[size_t(d)][size_t(p)] = prev_d + pt_dev[size_t(d)][size_t(p)];
        }
        if (any_unp) fp_out->prefix_unpriceable[size_t(p)] = prev >= 0 ? fp_out->prefix_unpriceable[size_t(prev)] : 0;
      } else {
        for (int d = 0; d < 6; ++d) {
          if (!(used_dev_mask & uint8_t(1u << d))) continue;
          fp_out->dev_prefix_ms[size_t(d)][size_t(p)] = prev >= 0 ? fp_out->dev_prefix_ms[size_t(d)][size_t(prev)] : 0.0;
        }
        if (any_unp) {
          fp_out->prefix_unpriceable[size_t(p)] = (prev >= 0 ? fp_out->prefix_unpriceable[size_t(prev)] : 0) + 1;
        }
      }
    }
  }
}

// Evaluates sound per-device resource floor across all full-width runs in `split`.
// Returns: 1 = floor_ms_out valid, -1 = provably unpriceable non-once stage in a run.
int eval_coupled_floor_split(const CoupledFloorPrefix& fp, const CompressedSplit& split, double& floor_ms_out,
                             int& ops_out) noexcept {
  if (fp.empty()) {
    floor_ms_out = 0.0;
    return 0;
  }
  ++ops_out;
  double dev_tot[6] = {0, 0, 0, 0, 0, 0};
  const int w = fp.width;
  for (const auto& run : split.runs) {
    if (!run.is_full_width || run.width != w || run.count <= 0) continue;
    if (fp.all_unpriceable) return -1;
    const int last_p = run.start_context + (run.count - 1) * w;
    if (last_p > fp.max_p || run.start_context < 0) return -1;
    const int prev_p = run.start_context - w;
    ++ops_out;
    if (!fp.prefix_unpriceable.empty()) {
      const int unp = fp.prefix_unpriceable[size_t(last_p)] - (prev_p >= 0 ? fp.prefix_unpriceable[size_t(prev_p)] : 0);
      if (unp > 0) return -1;
    }
    for (int d = 0; d < 6; ++d) {
      if (!(fp.active_dev_mask & uint8_t(1u << d))) continue;
      const double add =
          fp.dev_prefix_ms[size_t(d)][size_t(last_p)] - (prev_p >= 0 ? fp.dev_prefix_ms[size_t(d)][size_t(prev_p)] : 0.0);
      dev_tot[d] += add;
    }
  }
  double max_d = 0.0;
  for (int d = 0; d < 6; ++d) max_d = std::max(max_d, dev_tot[d]);
  floor_ms_out = std::max(0.0, max_d - 1e-9 * double(std::max(1, split.total_passes)));
  return 1;
}

// Compiles a CompiledWidthProfile for one (program, width) pair using either
// Certified Affine Pieces (Section 5 Build Step 3) or Residue Prefix Sums.
CompiledWidthProfile compile_width_profile(
    const OffloadPlan& plan, const QuotedCandidate* quote,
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

  // Collect all hard domain boundaries where primitives or branch domains can change
  // up front so both certified_affine and residue_prefix share exact elementary intervals.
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
    add_boundary(layer_inputs[l].cpu_kv_begin);
    add_boundary(layer_inputs[l].cpu_kv_end);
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
        add_pt(c - width);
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

  const bool has_blk_m = pricer.has_measured_blocks_for(pkey);
  const SpeedTable* spd_ptr = pricer.time_source().speed();
  const bool has_concurrent_ram = has_healthy_concurrent_ram(spd_ptr, baked.cpu_threads);
  bool any_stream_weights = false;
  for (const auto& li : layer_inputs) {
    if (li.stream_weights) {
      any_stream_weights = true;
      break;
    }
  }

  auto build_coupled_profile = [&]() -> CompiledWidthProfile {
    CompiledWidthProfile cp;
    cp.width = width;
    cp.max_p = max_p;
    cp.form = RunForm::direct_schedule;
    cp.is_coupled = true;
    cp.valid = true;
    cp.min_pass_ms = 0.0;
    if (!has_blk_m) {
      populate_prefix_intervals(plan, quote, layer_inputs, pkey, pricer, width, max_p, intervals, is_straddling,
                                scratch, /*floor_mode=*/true, nullptr, &cp.coupled_floor);
    }
    return cp;
  };

  auto check_multi_pass_coupled = [&]() -> bool {
    if (!allow_multi_pass_scalar) return false;
    if (has_blk_m) return true;
    if (plan.order == interfaces::PrefillOrder::layer_by_layer) {
      if (any_stream_weights) return true;
      if (!has_concurrent_ram) {
        return (p_first.ok && !p_first.self_contained) || (p_last.ok && !p_last.self_contained);
      }
      // Under concurrent RAM profiles, test whether 2 consecutive passes actually couple.
      if (max_p >= width) {
        const WorkPhase wp_phase = (width <= FLYX_MAX_ROWS) ? WorkPhase::decode : WorkPhase::prefill;
        const PassShape ps0{0, width, wp_phase, 0, {}};
        const PassShape ps1{width, width, wp_phase, 0, {}};
        const PassShape ps01[2] = {ps0, ps1};
        const PricedTime pt0 =
            pricer.passes_time(plan, std::span<const PassShape>(&ps0, 1), nullptr, quote, &scratch, layer_inputs,
                               &pkey);
        const PricedTime pt1 =
            pricer.passes_time(plan, std::span<const PassShape>(&ps1, 1), nullptr, quote, &scratch, layer_inputs,
                               &pkey);
        const PricedTime pt01 =
            pricer.passes_time(plan, std::span<const PassShape>(ps01, 2), nullptr, quote, &scratch, layer_inputs,
                               &pkey);
        if (pt0.ok && pt1.ok && pt01.ok) {
          return std::fabs(pt01.ms - (pt0.ms + pt1.ms)) > 1e-6 * std::max(1.0, pt01.ms);
        }
        // If unpriceable, couple iff any stage uses a non-GPU device.
        std::vector<interfaces::LayerWork> sw;
        if (pricer.build_single_pass_work(plan, ps0, quote, sw, nullptr, nullptr)) {
          for (const auto& lw : sw) {
            for (const auto& st : lw.stages) {
              if (st.device != interfaces::WorkStage::Device::gpu) return true;
            }
          }
        }
        return false;
      }
      return true;
    }
    // pass_by_pass is fenced per pass whenever concurrent_ram_profiles is active (Section 5);
    // without concurrent_ram_profiles, preserve exact LayerRing coupling detection.
    if (!has_concurrent_ram) {
      return (p_first.ok && !p_first.self_contained) || (p_last.ok && !p_last.self_contained);
    }
    return false;
  };

  if (check_multi_pass_coupled()) {
    return build_coupled_profile();
  }

  auto build_residue_prefix = [&]() -> CompiledWidthProfile {
    CompiledWidthProfile rp;
    rp.width = width;
    rp.max_p = max_p;
    rp.form = RunForm::residue_prefix;
    populate_prefix_intervals(plan, quote, layer_inputs, pkey, pricer, width, max_p, intervals, is_straddling,
                              scratch, /*floor_mode=*/false, &rp.prefix, nullptr);
    rp.min_pass_ms = rp.prefix.min_pass_ms;
    rp.has_any_unpriceable = rp.prefix.has_any_unpriceable;
    rp.valid = true;
    return rp;
  };

  // If shared-bandwidth allocation, QSA estimate, or block overrides disable affine
  // eligibility at endpoints, immediately build O(1) residue prefix sums!
  if ((p_first.ok && !p_first.affine_eligible) || (p_last.ok && !p_last.affine_eligible)) {
    return build_residue_prefix();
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
      } else if (max_p <= 8192) {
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
    return build_coupled_profile();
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
    const OffloadPlan& plan, const QuotedCandidate* quote,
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
                            OptimalityStatus opt) {
  PickedPlan out;
  out.plan = plan_ptr;
  out.no_plan = NoPlanReason::none;
  out.optimality = opt;
  if (prices.has_quoted_candidates && canonical_index >= 0 && size_t(canonical_index) < prices.candidates.size()) {
    const QuotedCandidate& qc = prices.candidates[size_t(canonical_index)];
    out.outward_quote = &qc.outward_quote;
    if (qc.return_quote.valid()) out.return_quote = &qc.return_quote;
    if (qc.return_quote_request.has_value()) out.return_quote_request = &*qc.return_quote_request;
    if (qc.return_plan.has_value()) out.return_plan = &*qc.return_plan;
    out.return_fence_bytes = qc.return_fence_bytes;
  }
  return out;
}

void reset_eval_candidate(PickScratch::EvaluatedCandidate& ev, const OffloadPlan* plan, int cand_idx,
                          int merged_idx, double move_out_ms, double move_back_ms, double lb_ms) noexcept {
  ev.plan = plan;
  ev.candidate_index = cand_idx;
  ev.merged_index = merged_idx;
  ev.total_ms = 0.0;
  ev.move_out_ms = move_out_ms;
  ev.pass_ms = 0.0;
  ev.move_back_ms = move_back_ms;
  ev.noise_ms = 0.0;
  ev.lower_bound_ms = lb_ms;
  ev.ok = false;
  ev.pruned = false;
  ev.feasible_unpriced = false;
  ev.sampled = false;
  ev.exposed_transfers = 0;
  ev.hidden_transfers = 0;
  ev.missing.clear();
}

void assign_missing_fallback(std::string& dst, const char* fmt, int a, int b) {
  char buf[192];
  const int n = std::snprintf(buf, sizeof(buf), fmt, a, b);
  if (n > 0) {
    dst.assign(buf, size_t(std::min<int>(n, int(sizeof(buf) - 1))));
  } else {
    dst.assign("unmeasured scope");
  }
}

PickedPlan pick_fused_decode_plan(const PlanPrices& prices, const WorkKey& key, PickScratch& scratch) {
  auto early_refuse = [&](NoPlanReason reason) -> PickedPlan {
    scratch.evaluated.clear();
    return PickedPlan{nullptr, reason, OptimalityStatus::none};
  };
  if (!prices.valid) return early_refuse(NoPlanReason::no_table);
  if (key.kind != BatchKind::fused_decode) return early_refuse(NoPlanReason::wrong_batch_kind);
  if (key.rows > FLYX_MAX_ROWS || key.requests.size() > size_t(FLYX_MAX_ROWS)) {
    return early_refuse(NoPlanReason::launch_too_wide);
  }
  if (key.rows < 1 || key.rows > prices.domain.rows_max || key.requests.empty()) {
    return early_refuse(NoPlanReason::rows_out_of_range);
  }
  int sum_r = 0;
  for (const auto& req : key.requests) {
    if (req.rows <= 0) return early_refuse(NoPlanReason::rows_out_of_range);
    if (req.context_length < 0 || req.context_length + int64_t(req.rows) > int64_t(prices.domain.ctx_max)) {
      return early_refuse(NoPlanReason::context_out_of_range);
    }
    if (!prices.baked.has_session_kv_layout(req.session)) {
      return early_refuse(NoPlanReason::no_table);
    }
    sum_r += req.rows;
  }
  if (sum_r != key.rows) return early_refuse(NoPlanReason::rows_out_of_range);
  if (!prices.lookup_pricer.has_value() || !prices.lookup_moves.has_value() || !prices.lookup_chooser) {
    return early_refuse(NoPlanReason::no_table);
  }

  const auto& stays = prices.fused_stay_by_rows[size_t(key.rows)];
  const auto& mv_list = prices.fused_move_by_rows[size_t(key.rows)];
  if (stays.empty() && mv_list.empty()) {
    return early_refuse(NoPlanReason::launch_too_wide);
  }

  const PassRules& rules = prices.baked.split_rules;
  const PassPricer& pricer = *prices.lookup_pricer;
  double best_stay_ms = std::numeric_limits<double>::infinity();
  bool any_feasible_unpriced = false;

  // Reuse pre-allocated fused_passes[0] so `requests` capacity persists with zero allocations.
  if (scratch.fused_passes.empty()) scratch.fused_passes.resize(1);
  PassShape& fused_ps = scratch.fused_passes[0];
  fused_ps.context_pos = 0;
  fused_ps.rows = key.rows;
  fused_ps.phase = WorkPhase::decode;
  fused_ps.group_id = 0;
  fused_ps.requests = key.requests;
  const std::span<const PassShape> fused_span(scratch.fused_passes.data(), 1);

  const size_t total_eval =
      stays.size() + (prices.domain.fused_stay_only_at_most_3_cold_paths ? size_t(0) : mv_list.size());
  scratch.evaluated.resize(total_eval);
  size_t eval_pos = 0;

  auto eval_entry = [&](const FusedCandidateEntry& entry, bool is_move) {
    ++scratch.steps_taken;
    ++scratch.op_count;
    const double round_trip = entry.move.move_out_ms + entry.move.move_back_ms;
    auto& ev = scratch.evaluated[eval_pos++];
    reset_eval_candidate(ev, &entry.plan, entry.source_candidate_index, -1, entry.move.move_out_ms,
                         entry.move.move_back_ms, round_trip);
    if (!entry.move.ok || !entry.move.proven) {
      ev.feasible_unpriced = true;
      if (entry.move.missing.empty()) ev.missing.assign("unpriced move cost");
      else ev.missing.assign(entry.move.missing);
      any_feasible_unpriced = true;
      return;
    }
    if (is_move && std::isfinite(best_stay_ms) && round_trip >= best_stay_ms) {
      ++scratch.fused_moves_pruned_by_bound;
      ++scratch.pruned_count;
      ev.pruned = true;
      return;
    }
    if (effective_width(entry.plan.rows_per_pass, rules) < key.rows) {
      ev.feasible_unpriced = true;
      ev.missing.assign("unmeasured scope: split_passes refuses fused_decode candidate with rows_per_pass < R");
      any_feasible_unpriced = true;
      return;
    }
    const QuotedCandidate* qc =
        (prices.has_quoted_candidates && entry.source_candidate_index >= 0 &&
         size_t(entry.source_candidate_index) < prices.candidates.size())
            ? &prices.candidates[size_t(entry.source_candidate_index)]
            : nullptr;
    const std::span<const interfaces::LayerPlacementInput> pre_in =
        (entry.source_candidate_index >= 0 &&
         size_t(entry.source_candidate_index) < prices.raw_layer_inputs.size())
            ? std::span<const interfaces::LayerPlacementInput>(
                  prices.raw_layer_inputs[size_t(entry.source_candidate_index)])
            : std::span<const interfaces::LayerPlacementInput>{};
    const PricedTime passes_time =
        pricer.passes_time(entry.plan, fused_span, nullptr, qc, &scratch.pricing, pre_in, &entry.placement_id);
    if (!passes_time.ok) {
      ev.feasible_unpriced = true;
      if (passes_time.missing.empty()) ev.missing.assign("unproven pass cost");
      else ev.missing.assign(passes_time.missing);
      any_feasible_unpriced = true;
      return;
    }
    double ind_ms = 0.0;
    scratch.tmp_missing.clear();
    if (!price_independent_transfers(qc, fused_span, BatchKind::fused_decode, pricer.time_source(),
                                     /*include_decode=*/false, &ind_ms, &scratch.tmp_missing)) {
      ev.feasible_unpriced = true;
      if (scratch.tmp_missing.empty()) ev.missing.assign("unpriced independent transfer");
      else ev.missing.assign(scratch.tmp_missing);
      any_feasible_unpriced = true;
      return;
    }
    ev.pass_ms = passes_time.ms + ind_ms;
    ev.total_ms = round_trip + ev.pass_ms;
    ev.noise_ms = entry.move.move_out_noise_ms + passes_time.noise_ms + entry.move.move_back_noise_ms;
    ev.ok = passes_time.proven;
    if (!ev.ok) {
      ev.feasible_unpriced = true;
      if (passes_time.missing.empty()) ev.missing.assign("unproven move or pass cost");
      else ev.missing.assign(passes_time.missing);
      any_feasible_unpriced = true;
    } else if (!is_move && ev.total_ms < best_stay_ms) {
      best_stay_ms = ev.total_ms;
    }
  };

  for (const auto& entry : stays) eval_entry(entry, false);
  if (!prices.domain.fused_stay_only_at_most_3_cold_paths) {
    for (const auto& entry : mv_list) eval_entry(entry, true);
  }

  for (const auto& ev : scratch.evaluated) {
    if (!ev.ok) continue;
    PricedCandidate pc;
    pc.plan = *ev.plan;
    pc.total_ms = ev.total_ms;
    pc.ok = true;
    scratch.priced_candidates.push_back(pc);
  }
  if (scratch.priced_candidates.empty()) {
    return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  }
  const int chosen_priced = prices.lookup_chooser(std::span<const PricedCandidate>(scratch.priced_candidates));
  if (chosen_priced < 0 || size_t(chosen_priced) >= scratch.priced_candidates.size()) {
    return PickedPlan{nullptr, NoPlanReason::no_table, OptimalityStatus::none};
  }
  // Map chosen priced index back to evaluated entry.
  int ok_i = 0;
  int eval_idx = -1;
  for (size_t i = 0; i < scratch.evaluated.size(); ++i) {
    if (!scratch.evaluated[i].ok) continue;
    if (ok_i == chosen_priced) {
      eval_idx = int(i);
      break;
    }
    ++ok_i;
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
  return make_picked_plan(prices, win.plan, win.candidate_index, opt);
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
      has_quoted_candidates(o.has_quoted_candidates),
      merged_candidates(o.merged_candidates),
      distinct_widths(o.distinct_widths),
      programs(o.programs),
      fused_stay_by_rows(o.fused_stay_by_rows),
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
      has_quoted_candidates(o.has_quoted_candidates),
      merged_candidates(std::move(o.merged_candidates)),
      distinct_widths(std::move(o.distinct_widths)),
      programs(std::move(o.programs)),
      fused_stay_by_rows(std::move(o.fused_stay_by_rows)),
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
  has_quoted_candidates = o.has_quoted_candidates;
  merged_candidates = std::move(o.merged_candidates);
  distinct_widths = std::move(o.distinct_widths);
  programs = std::move(o.programs);
  fused_stay_by_rows = std::move(o.fused_stay_by_rows);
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
  b += candidates.capacity() * sizeof(QuotedCandidate);
  b += raw_layer_inputs.capacity() * sizeof(std::vector<interfaces::LayerPlacementInput>);
  for (const auto& v : raw_layer_inputs) b += v.capacity() * sizeof(interfaces::LayerPlacementInput);
  for (const auto& f : fused_stay_by_rows) b += f.capacity() * sizeof(FusedCandidateEntry);
  for (const auto& f : fused_move_by_rows) b += f.capacity() * sizeof(FusedCandidateEntry);
  return b;
}

std::optional<PlanPrices> PlanPrices::build(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
                                            const PassPricer& pricer, const MoveCost& moves,
                                            int (*chooser)(std::span<const PricedCandidate>),
                                            std::string* missing, const std::string& reason,
                                            const char* chooser_name,
                                            std::span<const LayerResidency> start_residency,
                                            std::span<const LayerResidency> end_residency) {
  std::vector<QuotedCandidate> wrapped;
  wrapped.reserve(plans.size());
  for (const auto& p : plans) {
    QuotedCandidate qc;
    qc.plan = p;
    wrapped.push_back(std::move(qc));
  }
  auto res = build(domain, wrapped, pricer, moves, chooser, missing, reason, chooser_name, start_residency,
                   end_residency);
  if (res.has_value()) res->has_quoted_candidates = false;
  return res;
}

std::optional<PlanPrices> PlanPrices::build(const PlanDomain& domain, const MemoryTable& memory_table,
                                            const PassPricer& pricer, const MoveCost& moves,
                                            int (*chooser)(std::span<const PricedCandidate>),
                                            std::string* missing, const std::string& reason,
                                            const char* chooser_name,
                                            std::span<const LayerResidency> start_residency,
                                            std::span<const LayerResidency> end_residency) {
  std::string enum_err;
  const std::vector<QuotedCandidate> quoted = CandidateSource::enumerate(pricer.baked(), memory_table, &enum_err);
  if (quoted.empty()) {
    if (missing) *missing = enum_err.empty() ? "CandidateSource returned no candidates" : enum_err;
    return std::nullopt;
  }
  return build(domain, quoted, pricer, moves, chooser, missing, reason, chooser_name, start_residency, end_residency);
}

std::optional<PlanPrices> PlanPrices::build(const PlanDomain& domain, const std::vector<QuotedCandidate>& quoted,
                                            const PassPricer& pricer, const MoveCost& moves,
                                            int (*chooser)(std::span<const PricedCandidate>),
                                            std::string* missing, const std::string& reason,
                                            const char* chooser_name,
                                            std::span<const LayerResidency> start_residency,
                                            std::span<const LayerResidency> end_residency) {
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
  if (quoted.empty()) {
    return fail("no candidates supplied to PlanPrices::build");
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
  out.seams.candidate_source = CandidateSource::implementation_name();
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

  out.candidates = quoted;
  out.has_quoted_candidates = true;
  // Detect unwrapped quoted candidates (when built from vector<OffloadPlan>, quote_id is empty).
  bool any_quote_meta = false;
  for (const auto& qc : quoted) {
    if (!qc.outward_quote.candidate_id.empty() || !qc.layer_overlays.empty() ||
        qc.return_evict_bytes.has_value() || qc.return_reload_bytes.has_value() ||
        qc.evict_bytes > 0 || qc.reload_bytes > 0 || qc.invalidates_graph) {
      any_quote_meta = true;
      break;
    }
  }
  out.has_quoted_candidates = any_quote_meta;

  const PassPricer& bp = *out.lookup_pricer;
  const MoveCost& bm = *out.lookup_moves;
  const int n_layers = int(out.baked.residency.size());
  out.scratch_n_layers = std::max<size_t>(1, size_t(n_layers));
  out.scratch_max_slots = std::max<size_t>(1, size_t(bp.buffer_count().value_or(1)));
  for (const auto& st : out.baked.layer_static) {
    out.scratch_max_experts = std::max(out.scratch_max_experts, size_t(std::max(0, st.experts)));
  }

  // Precompute per-raw-candidate layer inputs, placement IDs, and moves.
  out.raw_layer_inputs.resize(quoted.size());
  std::vector<std::string> raw_pkeys(quoted.size());
  std::vector<PrecomputedMove> raw_moves(quoted.size());
  std::vector<std::string> raw_move_err(quoted.size());
  std::vector<bool> raw_cached(quoted.size(), false);
  for (size_t i = 0; i < quoted.size(); ++i) {
    const QuotedCandidate* qp = out.has_quoted_candidates ? &out.candidates[i] : nullptr;
    out.raw_layer_inputs[i].resize(size_t(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      out.raw_layer_inputs[i][size_t(l)] = bp.resolved_layer_input(quoted[i].plan, l, qp);
    }
    raw_pkeys[i] = make_placement_id(quoted[i].plan);
    raw_moves[i] = precompute_move(out.baked, quoted[i].plan, bm, qp, &raw_move_err[i]);
    raw_cached[i] = has_cached_graph_shape(out.baked, quoted[i].plan);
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

    for (size_t i = 0; i < quoted.size(); ++i) {
      const OffloadPlan& pl = quoted[i].plan;
      const int eff_w = effective_width(pl.rows_per_pass, out.baked.split_rules);
      if (eff_w < 1 || pl.rows_per_pass > FLYX_MAX_ROWS) continue;
      if (pl.rows_per_pass > max_r) continue;
      const int r = pl.rows_per_pass;
      const bool is_stay = same_residency_vec(out.baked.residency, pl.experts_per_layer);
      FusedCandidateEntry entry;
      entry.plan = pl;
      entry.source_candidate_index = int(i);
      entry.placement_id = raw_pkeys[i];
      entry.move = raw_moves[i];
      if (!entry.move.ok && first_missing.empty()) first_missing = raw_move_err[i];
      if (is_stay) {
        out.fused_stay_by_rows[size_t(r)].push_back(std::move(entry));
      } else {
        out.fused_move_by_rows[size_t(r)].push_back(std::move(entry));
      }
    }

    // Verify at least one fused_decode candidate is priceable using a real baked session.
    const uint64_t sample_sess = 0;
    std::vector<PassShape> pbuf;
    for (int r = 1; r <= max_r; ++r) {
      RequestShape rq{0, r, sample_sess};
      WorkKey wk = make_work_key(std::span<const RequestShape>(&rq, 1));
      auto check_list = [&](const std::vector<FusedCandidateEntry>& list) {
        for (const auto& entry : list) {
          if (!entry.move.ok || !entry.move.proven) continue;
          const QuotedCandidate* qp =
              out.has_quoted_candidates ? &out.candidates[size_t(entry.source_candidate_index)] : nullptr;
          const UnitPriceBreakdown b = price_detailed(
              out.baked, entry.plan, wk, bp, bm, out.baked.split_rules, false, qp, &probe_sc, &pbuf, &entry.move,
              out.raw_layer_inputs[size_t(entry.source_candidate_index)], &entry.placement_id);
          if (!probe_sc.per_pass_work.empty()) {
            for (const auto& lw : probe_sc.per_pass_work[0]) {
              out.scratch_max_stages_per_layer = std::max(out.scratch_max_stages_per_layer, lw.stages.size());
            }
          }
          if (b.total.ok && b.total.proven) {
            any_priceable = true;
          } else if (first_missing.empty() && !b.total.missing.empty()) {
            first_missing = b.total.missing;
          }
        }
      };
      check_list(out.fused_stay_by_rows[size_t(r)]);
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
        for (const auto& pt : st.points) dst.points.push_back({pt.work, pt.min_ms, pt.max_ms, pt.sample_count});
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
  std::vector<std::vector<interfaces::LayerWork>> probe_lw_1(quoted.size());
  std::vector<std::vector<interfaces::LayerWork>> probe_lw_w(quoted.size());
  std::vector<bool> probe_lw_ok(quoted.size(), false);
  for (size_t i = 0; i < quoted.size(); ++i) {
    const QuotedCandidate* qp = out.has_quoted_candidates ? &out.candidates[i] : nullptr;
    const int eff_w = effective_width(quoted[i].plan.rows_per_pass, out.baked.split_rules);
    if (eff_w <= 0) continue;
    PassShape ps1{0, 1, WorkPhase::decode, 0, {}};
    bool ok1 = bp.build_single_pass_work(quoted[i].plan, ps1, qp, probe_lw_1[i], nullptr, nullptr);
    const int w_chk = std::min(eff_w, std::min(domain.rows_max, domain.ctx_max));
    PassShape psw{0, w_chk, (w_chk <= FLYX_MAX_ROWS ? WorkPhase::decode : WorkPhase::prefill), 0, {}};
    bool okw = (w_chk == 1) ? ok1 : bp.build_single_pass_work(quoted[i].plan, psw, qp, probe_lw_w[i], nullptr, nullptr);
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

  for (size_t i = 0; i < quoted.size(); ++i) {
    if (quoted[i].fused_exact_width_only) continue;
    const OffloadPlan& pl = quoted[i].plan;
    const int eff_w = effective_width(pl.rows_per_pass, out.baked.split_rules);
    if (eff_w <= 0) continue;
    int merged_into = -1;
    const bool has_blk_i = bp.has_measured_blocks_for(raw_pkeys[i]);
    for (size_t m = 0; m < out.merged_candidates.size(); ++m) {
      const auto& mc = out.merged_candidates[m];
      const int ci = mc.canonical_index;
      if (mc.plan.rows_per_pass != pl.rows_per_pass || mc.plan.order != pl.order ||
          mc.plan.experts_per_layer != pl.experts_per_layer ||
          mc.plan.own_row_buffers != pl.own_row_buffers || mc.has_cached_graph != raw_cached[i] ||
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
      mc.move_total_ms = raw_moves[i].move_out_ms + raw_moves[i].move_back_ms;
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
        std::unordered_map<std::string, int> sig_map;
        for (int l = 0; l < n_layers && size_t(l) < lws.size(); ++l) {
          const LayerStatic st = (size_t(l) < out.baked.layer_static.size()) ? out.baked.layer_static[size_t(l)]
                                                                             : LayerStatic{};
          std::vector<std::string> scopes;
          const std::string skey = build_layer_signature_key(lws[size_t(l)], mc.layer_inputs[size_t(l)], st, &scopes);
          auto it = sig_map.find(skey);
          if (it != sig_map.end()) {
            prog.layer_signature_class[size_t(l)] = it->second;
            prog.classes[size_t(it->second)].layer_count += 1;
          } else {
            const int cid = int(prog.classes.size());
            sig_map.emplace(skey, cid);
            prog.layer_signature_class[size_t(l)] = cid;
            ExecutionSignatureClass cls;
            cls.class_id = cid;
            cls.representative_layer = l;
            cls.layer_count = 1;
            cls.summary = skey;
            cls.leaf_scopes = std::move(scopes);
            prog.classes.push_back(std::move(cls));
          }
        }
      }
      out.programs.push_back(std::move(prog));
    }
  }

  // Build Steps 3, 4, 5: In plain_mode ("Run first" seam), skip compiled width profiles,
  // certificates, and tail coverage tables; lookup replays each pass directly (<=16 1-by-1, >16 sampled).
  const int max_hot_u = std::min({domain.rows_max, domain.ctx_max, FLYX_MAX_ROWS});
  bool any_direct_multi_pass = false;
  if (!domain.plain_mode) {
  for (size_t pid = 0; pid < out.programs.size(); ++pid) {
    auto& prog = out.programs[pid];
    const auto& rep = out.merged_candidates[size_t(program_rep_merged[pid])];
    const QuotedCandidate* qp = out.has_quoted_candidates ? &out.candidates[size_t(rep.canonical_index)] : nullptr;

    // Collect every full width w used by any merged candidate sharing this program,
    // and check whether layer_work is invariant to rows_per_pass at prefill width.
    std::vector<int> full_widths;
    bool same_rpp_work = true;
    const int chk_r = std::min({domain.rows_max, domain.ctx_max, 128});
    std::vector<interfaces::LayerWork> ref_rpp_lw;
    bool have_ref_rpp = false;
    for (const auto& mc : out.merged_candidates) {
      if (mc.program_id == int(pid)) {
        const int w = std::min(mc.effective_w, domain.ctx_max);
        if (w >= 1) full_widths.push_back(w);
        if (same_rpp_work && chk_r > 1) {
          const QuotedCandidate* mc_qp = out.has_quoted_candidates ? &out.candidates[size_t(mc.canonical_index)] : nullptr;
          PassShape rps{0, chk_r, (chk_r <= FLYX_MAX_ROWS ? WorkPhase::decode : WorkPhase::prefill), 0, {}};
          std::vector<interfaces::LayerWork> cur_lw;
          if (!bp.build_single_pass_work(mc.plan, rps, mc_qp, cur_lw, nullptr, nullptr)) {
            same_rpp_work = false;
          } else if (!have_ref_rpp) {
            ref_rpp_lw = std::move(cur_lw);
            have_ref_rpp = true;
          } else if (!work_stages_equal(ref_rpp_lw, cur_lw)) {
            same_rpp_work = false;
          }
        }
      }
    }
    prog.rows_per_pass_independent = same_rpp_work;
    {
      bool rep_stream = false;
      for (const auto& li : rep.layer_inputs) {
        if (li.stream_weights || li.hold_cold_projections) rep_stream = true;
      }
      if (!rep_stream && !bp.has_measured_blocks_for(rep.placement_id) &&
          rep.plan.order == interfaces::PrefillOrder::layer_by_layer) {
        bool any_group_up = false;
        if (probe_lw_ok[size_t(rep.canonical_index)]) {
          for (const auto& lw : probe_lw_1[size_t(rep.canonical_index)]) {
            for (const auto& st : lw.stages) {
              if (st.is_weight_upload_group || st.is_expert_hold_upload) any_group_up = true;
            }
          }
        }
        if (!any_group_up) {
          for (size_t qid = 0; qid < pid; ++qid) {
            const auto& qrep = out.merged_candidates[size_t(program_rep_merged[qid])];
            if (qrep.plan.order != interfaces::PrefillOrder::pass_by_pass) continue;
            if (bp.has_measured_blocks_for(qrep.placement_id)) continue;
            bool q_stream = false;
            for (const auto& li : qrep.layer_inputs) {
              if (li.stream_weights || li.hold_cold_projections) q_stream = true;
            }
            if (q_stream) continue;
            bool inputs_eq = (qrep.layer_inputs.size() == rep.layer_inputs.size());
            for (int l = 0; inputs_eq && l < n_layers; ++l) {
              const int lexp =
                  (size_t(l) < out.baked.layer_static.size()) ? out.baked.layer_static[size_t(l)].experts : 0;
              if (!layer_inputs_equivalent(qrep.layer_inputs[size_t(l)], rep.layer_inputs[size_t(l)], lexp)) {
                inputs_eq = false;
              }
            }
            if (!inputs_eq) continue;
            if (probe_lw_ok[size_t(qrep.canonical_index)] && probe_lw_ok[size_t(rep.canonical_index)] &&
                work_stages_equal(probe_lw_1[size_t(qrep.canonical_index)], probe_lw_1[size_t(rep.canonical_index)])) {
              prog.single_pass_equiv_prog_id = int(qid);
              break;
            }
          }
        }
      }
    }
    std::sort(full_widths.begin(), full_widths.end());
    full_widths.erase(std::unique(full_widths.begin(), full_widths.end()), full_widths.end());

    // Hot scalar profiles for decode widths u = 1 .. max_hot_u (single-pass units!).
    // On wide real domains (> 4096 ctx), precompile standard decode widths {1,2,4,8,16}
    // plus any candidate width <= FLYX_MAX_ROWS; other decode widths evaluate 1 pass directly.
    if (prog.single_pass_equiv_prog_id >= 0) {
      prog.hot_decode_profiles = out.programs[size_t(prog.single_pass_equiv_prog_id)].hot_decode_profiles;
    } else {
      for (int u = 1; u <= max_hot_u; ++u) {
        const bool compile_u = (domain.ctx_max <= 4096) || u == 1 || u == 2 || u == 4 || u == 8 || u == 16 ||
                               std::find(full_widths.begin(), full_widths.end(), u) != full_widths.end();
        if (!compile_u) continue;
        prog.hot_decode_profiles[size_t(u)] = compile_width_profile(
            rep.plan, qp, rep.layer_inputs, rep.placement_id, bp, out.baked, u, domain.ctx_max,
            /*allow_multi_pass_scalar=*/false, build_sc);
      }
    }

    // Full-width run profiles (multi-pass safe: checks self-containedness and layer_by_layer).
    const bool pbp_fenced_ok = (rep.plan.order == interfaces::PrefillOrder::pass_by_pass) &&
                               !bp.has_measured_blocks_for(rep.placement_id) &&
                               has_healthy_concurrent_ram(bp.time_source().speed(), out.baked.cpu_threads);
    for (int w : full_widths) {
      CompiledWidthProfile wp;
      if (w >= 1 && w <= FLYX_MAX_ROWS && prog.hot_decode_profiles[size_t(w)].valid &&
          (pbp_fenced_ok || prog.hot_decode_profiles[size_t(w)].form == RunForm::certified_affine)) {
        // Reuse identical compiled decode profile without re-running interval compilation.
        wp = prog.hot_decode_profiles[size_t(w)];
      } else {
        wp = compile_width_profile(rep.plan, qp, rep.layer_inputs, rep.placement_id, bp, out.baked, w, domain.ctx_max,
                                   /*allow_multi_pass_scalar=*/true, build_sc);
      }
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
  }  // if (!domain.plain_mode)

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
    const WorkKey wk = make_single_key(r, c);
    const PickedPlan p = pick_offload_plan(out, wk, verify_sc);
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
      for (const auto& pt : st.points) dst.points.push_back({pt.work, pt.min_ms, pt.max_ms, pt.sample_count});
      out.series.push_back(std::move(dst));
    }
  }
  return out;
}

PickedPlan pick_offload_plan(const PlanPrices& prices, const WorkKey& key, const SplitInput& split_input,
                             PickScratch& scratch) {
  scratch.priced_candidates.clear();
  scratch.split_cache_used = 0;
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

  auto early_refuse = [&](NoPlanReason reason) -> PickedPlan {
    scratch.evaluated.clear();
    return PickedPlan{nullptr, reason, OptimalityStatus::none};
  };

  if (!prices.valid) return early_refuse(NoPlanReason::no_table);
  if (key.kind != prices.domain.kind) {
    return early_refuse(NoPlanReason::wrong_batch_kind);
  }
  if (prices.domain.kind == BatchKind::fused_decode) {
    return pick_fused_decode_plan(prices, key, scratch);
  }

  // Exact single-request domain validation (zero clamping, zero fallback).
  if (key.rows < 1 || key.rows > prices.domain.rows_max) {
    return early_refuse(NoPlanReason::rows_out_of_range);
  }
  if (key.context_length < 0 || key.context_length + int64_t(key.rows) > int64_t(prices.domain.ctx_max)) {
    return early_refuse(NoPlanReason::context_out_of_range);
  }
  if (prices.merged_candidates.empty() || !prices.lookup_pricer.has_value() || !prices.lookup_chooser) {
    return early_refuse(NoPlanReason::no_table);
  }

  const int c_pos = int(key.context_length);
  const int r_rows = key.rows;
  const bool plain_mode = prices.domain.plain_mode;
  const bool use_default_chooser = (prices.lookup_chooser == choose);
  const PassPricer& pricer = *prices.lookup_pricer;

  // Fast hot-scalar decode path: when not in plain_mode, no cuts, align == 1, no fresh-pass split,
  // and r_rows <= FLYX_MAX_ROWS, every candidate with effective_w >= r_rows runs
  // ONE single pass (c_pos, r_rows), evaluated purely from its compiled HotScalarProfile.
  const bool simple_single_pass_shape =
      !plain_mode && split_input.cuts.empty() && r_rows <= FLYX_MAX_ROWS && split_input.rules.align <= 1 &&
      (split_input.rules.base_chunk <= 0 || split_input.rules.base_chunk >= r_rows) &&
      (split_input.rules.fresh_last < 0 ||
       int64_t(c_pos) + int64_t(r_rows) - int64_t(split_input.rules.fresh_last) <= FLYX_MAX_ROWS);

  auto get_cached_split = [&](int plan_width) -> const CompressedSplit& {
    for (size_t i = 0; i < scratch.split_cache_used; ++i) {
      if (scratch.split_cache[i].plan_width == plan_width) return scratch.split_cache[i].split;
    }
    if (scratch.split_cache_used >= scratch.split_cache.size()) {
      scratch.split_cache.emplace_back();
    }
    auto& slot = scratch.split_cache[scratch.split_cache_used++];
    slot.plan_width = plan_width;
    split_passes_compressed_into(key, plan_width, split_input, slot.split);
    return slot.split;
  };

  double best_ms = std::numeric_limits<double>::infinity();
  int best_merged_idx = -1;
  bool any_feasible_unpriced = false;
  bool any_sampled = false;

  auto update_best = [&](size_t mi, double tot) {
    if (best_merged_idx < 0 || tot < best_ms - 1e-15 ||
        (std::fabs(tot - best_ms) <= 1e-15 && int(mi) < best_merged_idx)) {
      best_ms = tot;
      best_merged_idx = int(mi);
    }
  };

  const size_t n_merged = prices.merged_candidates.size();
  scratch.evaluated.resize(n_merged);
  const bool two_phase = use_default_chooser && !plain_mode;
  for (int eval_phase = 0; eval_phase < (two_phase ? 2 : 1); ++eval_phase) {
  for (size_t mi = 0; mi < n_merged; ++mi) {
    const MergedCandidate& mc = prices.merged_candidates[mi];
    const InternedProgram& prog = prices.programs[size_t(mc.program_id)];
    const int eff_w = effective_width(mc.plan.rows_per_pass, split_input.rules);
    if (two_phase) {
      const bool is_fast_first = (simple_single_pass_shape && eff_w >= r_rows) || prog.is_fenced_scalar;
      if ((eval_phase == 0) != is_fast_first) continue;
    }
    ++scratch.steps_taken;

    auto& ev = scratch.evaluated[mi];
    reset_eval_candidate(ev, &mc.plan, mc.canonical_index, int(mi), mc.move.move_out_ms, mc.move.move_back_ms,
                         mc.move_total_ms);

    if (eff_w <= 0) {
      ev.feasible_unpriced = true;
      ev.missing.assign("effective_width <= 0");
      any_feasible_unpriced = true;
      continue;
    }
    if (!mc.move.ok || !mc.move.proven) {
      ev.feasible_unpriced = true;
      if (mc.move.missing.empty()) ev.missing.assign("unpriced move cost");
      else ev.missing.assign(mc.move.missing);
      any_feasible_unpriced = true;
      continue;
    }

    // Fast path: 1-pass decode hot scalar profile.
    if (simple_single_pass_shape && eff_w >= r_rows) {
      const CompiledWidthProfile& hp = prog.hot_decode_profiles[size_t(r_rows)];
      const double lb = mc.move_total_ms + (hp.valid ? hp.min_pass_ms : 0.0);
      ev.lower_bound_ms = lb;
      if (use_default_chooser && std::isfinite(best_ms) && lb > best_ms + 1e-12) {
        ++scratch.op_count;
        ++scratch.pruned_count;
        ev.pruned = true;
        if (hp.has_any_unpriceable) any_feasible_unpriced = true;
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
        const QuotedCandidate* qc =
            prices.has_quoted_candidates ? &prices.candidates[size_t(mc.canonical_index)] : nullptr;
        const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                 &scratch.pricing, mc.layer_inputs, &mc.placement_id);
        ++scratch.op_count;
        if (pt.ok && pt.proven) {
          pass_ms = pt.ms;
          pass_noise = pt.noise_ms;
          status = 1;
        } else {
          if (pt.missing.empty()) ev.missing.assign("unproven pass cost");
          else ev.missing.assign(pt.missing);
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
        update_best(mi, ev.total_ms);
      } else {
        if (ev.missing.empty()) {
          PassShape ps{c_pos, r_rows, WorkPhase::decode, 0, {}};
          const QuotedCandidate* qc =
              prices.has_quoted_candidates ? &prices.candidates[size_t(mc.canonical_index)] : nullptr;
          const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                   &scratch.pricing, mc.layer_inputs, &mc.placement_id);
          if (!pt.missing.empty()) {
            ev.missing.assign(pt.missing);
          } else {
            assign_missing_fallback(ev.missing, "unmeasured scope in compiled profile (width=%d, start_ctx=%d)",
                                    r_rows, c_pos);
          }
        }
        ev.feasible_unpriced = true;
        any_feasible_unpriced = true;
      }
      continue;
    }

    // General path: split once per distinct plan_width.
    const CompressedSplit& split = get_cached_split(mc.plan.rows_per_pass);
    if (!split.valid || split.runs.empty()) {
      ev.feasible_unpriced = true;
      ev.missing.assign("invalid split");
      any_feasible_unpriced = true;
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
    bool floor_unprovable = false;
    if (prog.is_fenced_scalar && full_wp && full_wp->form != RunForm::direct_schedule) {
      int n_full = 0;
      for (const auto& run : split.runs) {
        if (run.is_full_width && run.width == eff_w) n_full += run.count;
      }
      lb += double(n_full) * full_wp->min_pass_ms;
    } else if (!plain_mode && !prog.is_fenced_scalar && full_wp && !full_wp->coupled_floor.empty()) {
      double floor_ms = 0.0;
      const int floor_st = eval_coupled_floor_split(full_wp->coupled_floor, split, floor_ms, scratch.op_count);
      if (floor_st > 0) {
        lb = std::max(lb, mc.move_total_ms + floor_ms);
      } else {
        // Unprovable/unknown floor: never refuse here; fall through to whole-group replay
        // so formal PassPricer produces the exact price or missing reason.
        floor_unprovable = true;
      }
    }
    ev.lower_bound_ms = lb;
    if (!plain_mode && use_default_chooser && !floor_unprovable && std::isfinite(best_ms) && lb > best_ms + 1e-12) {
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
      continue;
    }

    const QuotedCandidate* qc =
        prices.has_quoted_candidates ? &prices.candidates[size_t(mc.canonical_index)] : nullptr;

    // Evaluate candidate passes:
    // - Fenced scalar (independent pass_by_pass): sum certified runs + hot decode + pre-bound tails!
    // - In plain_mode: replay fenced passes for pass_by_pass, and WHOLE GROUPS (by group_id)
    //   for layer_by_layer (Section 5 line 120: <= 16 equal units 1-by-1, > 16 sampled by unit).
    // - Single-pass non-fenced (e.g. 1-pass layer_by_layer): single pass profile is exact!
    // - Multi-pass group / coupled / layer_by_layer: exact group schedule via lookup_pricer!
    const bool single_pass_unit = (split.total_passes == 1);
    const bool plain_layer_major = plain_mode && (mc.plan.order == interfaces::PrefillOrder::layer_by_layer);
    if ((plain_mode && !plain_layer_major) || (!plain_mode && prog.is_fenced_scalar) || single_pass_unit) {
      double total_pass_ms = 0.0;
      double total_pass_noise = 0.0;
      int exp_t = 0;
      int hid_t = 0;
      bool all_ok = true;
      for (const auto& run : split.runs) {
        double r_ms = 0.0;
        double r_noise = 0.0;
        int r_exp = 0, r_hid = 0;
        int status = 0;
        if (run.is_full_width && full_wp && full_wp->form != RunForm::direct_schedule) {
          status = eval_profile_run(*full_wp, run.start_context, run.count, r_ms, r_noise, scratch.op_count,
                                    &r_exp, &r_hid, &ev.missing);
        } else if (run.count == 1 && run.width >= 1 && run.width <= FLYX_MAX_ROWS &&
                   prog.hot_decode_profiles[size_t(run.width)].valid) {
          status = eval_profile_single(prog.hot_decode_profiles[size_t(run.width)], run.start_context, r_ms,
                                       r_noise, scratch.op_count, &r_exp, &r_hid, &ev.missing);
        } else if (!plain_mode && run.count == 1 && prog.rows_per_pass_independent) {
          const CompiledWidthProfile* rwp = prog.find_width_profile(run.width);
          if ((!rwp || rwp->form == RunForm::direct_schedule) && prog.single_pass_equiv_prog_id >= 0) {
            rwp = prices.programs[size_t(prog.single_pass_equiv_prog_id)].find_width_profile(run.width);
          }
          if (rwp && rwp->form != RunForm::direct_schedule) {
            status = eval_profile_single(*rwp, run.start_context, r_ms, r_noise, scratch.op_count, &r_exp, &r_hid,
                                         &ev.missing);
          }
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
            for (const auto& bp : pricer.breakpoints()) {
              if (bp.is_rows) continue;
              for (int c : bp.context_lengths) {
                if (c >= run.start_context && c <= run_end_p) {
                  add_sk((c - run.start_context + run.width / 2) / run.width);
                }
              }
            }
            std::sort(sample_ks, sample_ks + n_sk);
            double prev_ms = 0.0, prev_noise = 0.0;
            int prev_k = -1;
            for (int si = 0; si < n_sk; ++si) {
              const int k = sample_ks[si];
              const int pk = run.start_context + k * run.width;
              PassShape ps{pk, run.width, run.phase, run.group_id, {}};
              const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                       &scratch.pricing, mc.layer_inputs, &mc.placement_id);
              ++scratch.op_count;
              if (!pt.ok || !pt.proven) {
                if (pt.missing.empty()) ev.missing.assign("unproven pass cost");
                else ev.missing.assign(pt.missing);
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
                    PassShape ps{pk, run.width, run.phase, run.group_id, {}};
                    const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                             &scratch.pricing, mc.layer_inputs, &mc.placement_id);
                    ev.missing.assign(pt.missing);
                  }
                  all_ok = false;
                  break;
                }
              }
              PassShape ps{pk, run.width, run.phase, run.group_id, {}};
              const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                       &scratch.pricing, mc.layer_inputs, &mc.placement_id);
              ++scratch.op_count;
              if (!pt.ok || !pt.proven) {
                if (pt.missing.empty()) ev.missing.assign("unproven pass cost");
                else ev.missing.assign(pt.missing);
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
                !full_wp->prefix.empty() && !full_wp->prefix.all_unpriceable &&
                !full_wp->prefix.prefix_unpriceable.empty()) {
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
            PassShape ps{fail_p, run.width, run.phase, run.group_id, {}};
            const PricedTime pt = pricer.passes_time(mc.plan, std::span<const PassShape>(&ps, 1), nullptr, qc,
                                                     &scratch.pricing, mc.layer_inputs, &mc.placement_id);
            if (!pt.missing.empty()) {
              ev.missing.assign(pt.missing);
            } else {
              assign_missing_fallback(ev.missing, "unmeasured scope in compiled profile (width=%d, start_ctx=%d)",
                                      run.width, run.start_context);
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
      if (all_ok) {
        ev.ok = true;
        ev.pass_ms = total_pass_ms;
        ev.total_ms = mc.move_total_ms + total_pass_ms;
        ev.noise_ms = mc.move_noise_ms + total_pass_noise;
        ev.exposed_transfers = exp_t;
        ev.hidden_transfers = hid_t;
        if (ev.total_ms < best_ms - 1e-15 ||
            (std::fabs(ev.total_ms - best_ms) <= 1e-15 && int(mi) < best_merged_idx)) {
          update_best(mi, ev.total_ms);
        }
      } else {
        if (ev.missing.empty()) ev.missing.assign("unpriced pass cost");
        ev.feasible_unpriced = true;
        any_feasible_unpriced = true;
      }
    } else if (plain_layer_major) {
      // Plain mode whole-group replay for layer_by_layer (Section 5 line 120):
      // the unit of replay is a WHOLE GROUP taken from split's group_id.
      // <= 16 equal groups are replayed 1-by-1; > 16 equal groups sample first,
      // last, and nearest measured context point with linear interpolation between.
      expand_compressed_split_into(split, scratch.passes.passes);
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
                                                     &mc.placement_id);
            ++scratch.op_count;
            if (!pt.ok || !pt.proven) {
              if (pt.missing.empty()) ev.missing.assign("unproven group pass cost");
              else ev.missing.assign(pt.missing);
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
          for (const auto& bp : pricer.breakpoints()) {
            if (bp.is_rows) continue;
            for (int c : bp.context_lengths) {
              if (int64_t(c) >= first_c && int64_t(c) <= last_c && stride_c > 0) {
                add_sk(int((int64_t(c) - first_c + stride_c / 2) / stride_c));
              }
            }
          }
          std::sort(sample_ks, sample_ks + n_sk);
          double prev_ms = 0.0, prev_noise = 0.0;
          int prev_k = -1;
          for (int si = 0; si < n_sk; ++si) {
            const int k = sample_ks[si];
            const std::span<const PassShape> grp(all_passes.data() + g0_b + size_t(k) * m, m);
            const PricedTime pt = pricer.passes_time(mc.plan, grp, nullptr, qc, &scratch.pricing, mc.layer_inputs,
                                                     &mc.placement_id);
            ++scratch.op_count;
            if (!pt.ok || !pt.proven) {
              if (pt.missing.empty()) ev.missing.assign("unproven group pass cost");
              else ev.missing.assign(pt.missing);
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
        update_best(mi, ev.total_ms);
      } else {
        if (ev.missing.empty()) ev.missing.assign("unpriced group pass cost");
        ev.feasible_unpriced = true;
        any_feasible_unpriced = true;
      }
    } else {
      // Multi-pass layer_by_layer group, finite-slot vertical ring, or cross-pass coupled schedule:
      // price the complete group sequence once via exact reference scheduler.
      expand_compressed_split_into(split, scratch.passes.passes);
      const PricedTime pt = pricer.passes_time(mc.plan, scratch.passes.passes, nullptr, qc, &scratch.pricing,
                                               mc.layer_inputs, &mc.placement_id);
      ++scratch.op_count;
      if (pt.ok && pt.proven) {
        ev.ok = true;
        ev.pass_ms = pt.ms;
        ev.total_ms = mc.move_total_ms + pt.ms;
        ev.noise_ms = mc.move_noise_ms + pt.noise_ms;
        update_best(mi, ev.total_ms);
      } else {
        if (pt.missing.empty()) ev.missing.assign("unproven group pass cost");
        else ev.missing.assign(pt.missing);
        ev.feasible_unpriced = true;
        any_feasible_unpriced = true;
      }
    }
    if (ev.sampled) any_sampled = true;
  }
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
  if (simple_single_pass_shape && effective_width(win.plan->rows_per_pass, split_input.rules) >= r_rows) {
    scratch.winner_split.runs.push_back(SplitRun{c_pos, r_rows, 1, 0, WorkPhase::decode,
                                                 (r_rows == effective_width(win.plan->rows_per_pass, split_input.rules)),
                                                 {}});
    scratch.winner_split.total_passes = 1;
    scratch.winner_split.total_rows = r_rows;
    scratch.winner_split.effective_w = effective_width(win.plan->rows_per_pass, split_input.rules);
    scratch.winner_split.valid = true;
  } else {
    for (size_t i = 0; i < scratch.split_cache_used; ++i) {
      if (scratch.split_cache[i].plan_width == win.plan->rows_per_pass) {
        scratch.winner_split = scratch.split_cache[i].split;
        break;
      }
    }
  }

  return make_picked_plan(prices, win.plan, win.candidate_index, opt);
}

}  // namespace flyx::plan
