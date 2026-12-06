// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Candidate source (2D offload): definitions. See candidate_source.h.
#include "core/plan/candidate_source.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace flyx::plan {

namespace {

int uniform_residency_experts(const std::vector<LayerResidency>& res) {
  int experts = -1;
  for (const auto& r : res) {
    if (experts < 0) experts = r.resident_experts;
    else if (experts != r.resident_experts) return -1;
  }
  return experts;
}

const MoveByteQuote* find_baked_move(const BakedState& baked, int from_e, int to_e) {
  for (const auto& m : baked.move_bytes) {
    if (m.from_experts == from_e && m.to_experts == to_e) return &m;
  }
  return nullptr;
}

}  // namespace

const char* CandidateSource::implementation_name() { return "width_grid_x_expert_eviction_x_cold_path_x_order"; }

std::vector<QuotedCandidate> CandidateSource::enumerate(const BakedState& baked, const MemoryTable& table,
                                                       std::string* refuse_reason) {
  auto refuse = [&](const std::string& why) {
    if (refuse_reason) *refuse_reason = why;
    return std::vector<QuotedCandidate>{};
  };
  if (baked.shared_row_buffers <= 0) return refuse("unknown shared buffer width: shared_row_buffers not baked");
  const std::optional<MemoryTable::AvailableMemory> snap = table.cached_resources();
  if (!snap.has_value()) return refuse("unknown free VRAM: no resource snapshot cached");
  const uint64_t free_vram = snap->free_vram;
  // Steady-state residencies only: borrow targets are transient loans and
  // pre-open quotes are admission variants. Shadow tables mark bills
  // shadow_only (which only bars apply_plan/settle, never enumeration).
  std::vector<MemoryNeeded::CandidateQuote> bills;
  for (const auto& b : table.issued_bills()) {
    if (b.borrow_target.has_value() || b.pre_open) continue;
    bills.push_back(b);
  }
  if (bills.empty()) return refuse("no authoritative steady-state bills issued");

  // Use L2's shared admission rule: cold opens check device_admission + return_fence;
  // loaded stays check incremental delta (0) + return_fence; post-open transitions
  // check incremental upload + new workspace + session growth + return_fence.
  auto fits = [&](const MemoryNeeded::CandidateQuote& b) { return b.fits_vram(free_vram); };
  auto is_stay_bill = [](const MemoryNeeded::CandidateQuote& b) {
    return b.prior_candidate_id.has_value() && *b.prior_candidate_id == b.candidate_id;
  };

  // w_max: the largest width whose row buffers fit with every routed expert
  // evicted (or over all fitting bills when no 0-expert bill fits, e.g. a
  // loaded stay whose incremental VRAM delta is 0 while cold/evicted transitions
  // need fresh workspace).
  bool has_zero_expert_bill = false;
  for (const auto& b : bills) {
    if (b.gpu_experts_per_layer == 0) {
      has_zero_expert_bill = true;
      break;
    }
  }
  int w_max = 0;
  for (const auto& b : bills) {
    if (!b.workspace_quoted || !fits(b)) continue;
    if (!has_zero_expert_bill || b.gpu_experts_per_layer == 0 || is_stay_bill(b)) {
      w_max = std::max(w_max, b.rows_per_pass);
    }
  }
  if (w_max <= 0) {
    for (const auto& b : bills) {
      if (b.workspace_quoted && fits(b)) w_max = std::max(w_max, b.rows_per_pass);
    }
  }
  if (w_max <= 0) return refuse("no evicted or stay width fits: workspace plus reserved state exceed free VRAM");

  // Width grid W = {1, 2, 4, ..., w_max} over quoted widths, plus any fitting
  // loaded-stay width so an already-loaded non-power-of-two stay is never lost.
  std::vector<int> widths;
  for (int w = 1; w <= w_max; w *= 2) widths.push_back(w);
  if (widths.empty() || widths.back() != w_max) widths.push_back(w_max);
  for (const auto& b : bills) {
    if (b.workspace_quoted && is_stay_bill(b) && fits(b)) {
      if (std::find(widths.begin(), widths.end(), b.rows_per_pass) == widths.end()) {
        widths.push_back(b.rows_per_pass);
      }
    }
  }
  std::sort(widths.begin(), widths.end());
  widths.erase(std::unique(widths.begin(), widths.end()), widths.end());

  const int r_start = uniform_residency_experts(baked.residency);
  const int r_end = uniform_residency_experts(baked.effective_end_residency());

  // Determine whether the matrix carries explicit per-layer kv_part entries.
  bool has_kv_part_entries = false;
  int max_layer = int(std::max(baked.residency.size(), baked.layer_static.size())) - 1;
  for (const auto& e : table.entries()) {
    if (e.drafter_id < 0 && e.layer > max_layer) max_layer = e.layer;
    if (e.kind == MemoryEntry::Kind::kv_part) has_kv_part_entries = true;
  }

  // Locate a stay/end_residency bill for default return_plan identity when
  // BakedState::return_graph_plan is not explicitly set.
  std::optional<OffloadPlan> default_return_plan = baked.return_graph_plan;
  if (!default_return_plan.has_value()) {
    for (const auto& b : bills) {
      if (is_stay_bill(b) && (r_end < 0 || b.gpu_experts_per_layer == r_end)) {
        OffloadPlan rp;
        rp.experts_per_layer = b.gpu_experts_per_layer;
        rp.rows_per_pass = b.rows_per_pass;
        rp.cold_path = b.cold_path;
        rp.order = b.order;
        rp.own_row_buffers = b.rows_per_pass > baked.shared_row_buffers;
        default_return_plan = rp;
        break;
      }
    }
  }

  std::vector<QuotedCandidate> out;
  bool any_unquoted_move = false;
  for (int w : widths) {
    // Per (order, cold path): the largest fitting experts_per_layer.
    struct Axis {
      interfaces::PrefillOrder order;
      interfaces::ColdExpertPath cold_path;
    };
    std::vector<Axis> axes;
    for (const auto& b : bills) {
      if (b.rows_per_pass != w || !b.workspace_quoted) continue;
      Axis a{b.order, b.cold_path};
      if (std::find_if(axes.begin(), axes.end(), [&](const Axis& x) {
            return x.order == a.order && x.cold_path == a.cold_path;
          }) == axes.end())
        axes.push_back(a);
    }
    for (const auto& axis : axes) {
      const MemoryNeeded::CandidateQuote* best = nullptr;
      for (const auto& b : bills) {
        if (b.rows_per_pass != w || b.order != axis.order || b.cold_path != axis.cold_path) continue;
        if (!b.workspace_quoted) continue;
        if (!fits(b)) continue;
        if (!best || b.gpu_experts_per_layer > best->gpu_experts_per_layer) best = &b;
      }
      if (!best) continue;  // even zero resident experts do not fit: w dropped on this axis
      if (!best->download_bytes.has_value() || !best->upload_bytes.has_value()) {
        any_unquoted_move = true;
        continue;  // unquoted move: refuse
      }
      QuotedCandidate q;
      q.plan.experts_per_layer = best->gpu_experts_per_layer;
      q.plan.rows_per_pass = w;
      q.plan.cold_path = best->cold_path;
      q.plan.order = best->order;
      q.plan.own_row_buffers = w > baked.shared_row_buffers;
      q.candidate_id = best->candidate_id;
      q.quote_id = best->quote_id;
      q.quote_version = best->quote_version;
      q.fits = true;
      q.workspace_bytes = best->workspace_bytes;
      q.return_fence_bytes = best->return_bytes.value_or(0);
      // Outward move: baked start_residency -> plan.
      if (r_start >= 0 && q.plan.experts_per_layer == r_start) {
        q.evict_bytes = 0;
        q.reload_bytes = 0;
      } else {
        q.evict_bytes = *best->download_bytes;
        q.reload_bytes = *best->upload_bytes;
      }
      q.invalidates_graph = false;

      // Return move: plan -> baked end_residency.
      if (r_end >= 0 && q.plan.experts_per_layer == r_end) {
        q.return_evict_bytes = 0;
        q.return_reload_bytes = 0;
        q.return_invalidates_graph = false;
      } else if (r_end >= 0) {
        // Check for an explicit return bill in L2 first (prior_candidate_id == best->candidate_id),
        // then fall back to baked.move_bytes for (plan.experts -> r_end). Never invent bytes.
        const MemoryNeeded::CandidateQuote* ret_bill = nullptr;
        for (const auto& rb : bills) {
          if (rb.gpu_experts_per_layer == r_end && rb.prior_candidate_id.has_value() &&
              *rb.prior_candidate_id == best->candidate_id && rb.download_bytes.has_value() &&
              rb.upload_bytes.has_value()) {
            ret_bill = &rb;
            break;
          }
        }
        if (ret_bill) {
          q.return_evict_bytes = *ret_bill->download_bytes;
          q.return_reload_bytes = *ret_bill->upload_bytes;
          q.return_invalidates_graph = false;
          OffloadPlan rp;
          rp.experts_per_layer = ret_bill->gpu_experts_per_layer;
          rp.rows_per_pass = ret_bill->rows_per_pass;
          rp.cold_path = ret_bill->cold_path;
          rp.order = ret_bill->order;
          rp.own_row_buffers = ret_bill->rows_per_pass > baked.shared_row_buffers;
          q.return_plan = rp;
        } else if (const MoveByteQuote* bm = find_baked_move(baked, q.plan.experts_per_layer, r_end)) {
          q.return_evict_bytes = bm->evict_bytes;
          q.return_reload_bytes = bm->reload_bytes;
          q.return_invalidates_graph = bm->invalidates_graph;
        }
      }
      if (!q.return_plan.has_value()) q.return_plan = default_return_plan;

      const bool bill_has_host_kv = best->hosted_copies > 0 || best->session.pinned_ram_bytes > 0 ||
                                    best->session.pageable_ram_bytes > 0;
      bool any_layer_host_kv = false;
      // Populate per-layer L2 streaming bytes, memory classes, and per-layer KV
      // write-back strictly bound to THIS candidate (never merged by expert count).
      for (int l = 0; l <= max_layer; ++l) {
        double whole_pinned = 0, whole_pageable = 0, whole_disk = 0;
        int n_exp = 0;
        bool cold_pageable = false, cold_disk = false;
        bool layer_kv_to_host = false;
        for (const auto& e : table.entries()) {
          if (e.drafter_id >= 0 || e.layer != l) continue;
          if (e.kind == MemoryEntry::Kind::kv_part) {
            if (e.location != MemoryLocation::gpu && e.bytes > 0) layer_kv_to_host = true;
          } else if (e.kind == MemoryEntry::Kind::whole_layer) {
            if (e.location == MemoryLocation::pinned_ram) whole_pinned += double(e.bytes);
            else if (e.location == MemoryLocation::pageable_ram) whole_pageable += double(e.bytes);
            else if (e.location == MemoryLocation::disk) whole_disk += double(e.bytes);
          } else if (e.kind == MemoryEntry::Kind::moe_expert) {
            n_exp = std::max(n_exp, e.expert + 1);
            if (e.expert >= best->gpu_experts_per_layer) {
              if (e.location == MemoryLocation::pageable_ram) cold_pageable = true;
              else if (e.location == MemoryLocation::disk) cold_disk = true;
            }
          }
        }
        // Only fall back to this bill's session-level host KV flag when the
        // matrix carries no per-layer kv_part cells (never blanket from other bills).
        if (!has_kv_part_entries && bill_has_host_kv) layer_kv_to_host = true;
        if (layer_kv_to_host) any_layer_host_kv = true;
        const double whole_off = whole_pinned + whole_pageable + whole_disk;
        if (whole_off > 0 || (n_exp > 0 && best->gpu_experts_per_layer < n_exp) || layer_kv_to_host) {
          LayerTrafficOverlay u;
          u.layer = l;
          u.write_kv_to_host = layer_kv_to_host;
          u.weight_on_disk = whole_disk > 0 || cold_disk;
          u.weight_pageable_host = (whole_pageable > 0 && whole_pinned == 0) || cold_pageable;
          u.weight_upload_bytes = whole_off;
          if (u.weight_on_disk) {
            u.disk_read_bytes = whole_disk;
            u.host_staging_bytes = whole_disk;
          }
          q.layer_overlays.push_back(u);
        }
      }
      q.write_kv_to_host = any_layer_host_kv;
      out.push_back(std::move(q));
    }
  }
  if (out.empty()) {
    return refuse(any_unquoted_move ? "unquoted move bytes: download_bytes or upload_bytes missing"
                                    : "no width fits any resident count");
  }
  return out;
}

}  // namespace flyx::plan
