// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Candidate source (2D offload): definitions. See candidate_source.h.
#include "core/plan/candidate_source.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace flyx::plan {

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

  auto fits = [&](const MemoryNeeded::CandidateQuote& b) {
    const auto res = b.memory_to_reserve();
    return res.has_value() && res->device_admission <= free_vram;
  };
  // w_max: the largest width whose row buffers fit with every routed expert
  // evicted (or over all steady-state bills when no 0-expert bill was quoted,
  // e.g. a single-placement shadow table).
  bool has_zero_expert_bill = false;
  for (const auto& b : bills) {
    if (b.gpu_experts_per_layer == 0) {
      has_zero_expert_bill = true;
      break;
    }
  }
  int w_max = 0;
  for (const auto& b : bills) {
    if (has_zero_expert_bill && b.gpu_experts_per_layer != 0) continue;
    if (!b.workspace_quoted) continue;
    if (fits(b)) w_max = std::max(w_max, b.rows_per_pass);
  }
  if (w_max <= 0) return refuse("no evicted width fits: workspace plus reserved state exceed free VRAM");

  // Width grid W = {1, 2, 4, ..., w_max} over quoted widths.
  std::vector<int> widths;
  for (int w = 1; w <= w_max; w *= 2) widths.push_back(w);
  if (widths.empty() || widths.back() != w_max) widths.push_back(w_max);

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
      q.fits = true;
      q.workspace_bytes = best->workspace_bytes;
      // Bill direction (see apply_plan's admission check: upload_bytes is what
      // the device must absorb): evict = device to host, reload = host to
      // device. Zero where the host copy exists is the backend's answer.
      q.evict_bytes = *best->download_bytes;
      q.reload_bytes = *best->upload_bytes;
      // No backend invalidation signal exists today (residency moves keep
      // captured graphs valid); a backend that invalidates would surface it
      // here. The uncached-graph capture is priced from BakedState instead.
      q.invalidates_graph = false;
      q.write_kv_to_host = best->hosted_copies > 0 || best->session.pinned_ram_bytes > 0 ||
                           best->session.pageable_ram_bytes > 0;
      // Populate per-layer L2 streaming bytes and memory classes from matrix entries.
      int max_layer = -1;
      for (const auto& e : table.entries()) {
        if (e.drafter_id < 0 && e.layer > max_layer) max_layer = e.layer;
        if (e.kind == MemoryEntry::Kind::kv_part && e.location != MemoryLocation::gpu && e.bytes > 0) {
          q.write_kv_to_host = true;
        }
      }
      for (int l = 0; l <= max_layer; ++l) {
        double whole_pinned = 0, whole_pageable = 0, whole_disk = 0;
        int n_exp = 0;
        bool cold_pageable = false, cold_disk = false;
        for (const auto& e : table.entries()) {
          if (e.drafter_id >= 0 || e.layer != l) continue;
          if (e.kind == MemoryEntry::Kind::whole_layer) {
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
        const double whole_off = whole_pinned + whole_pageable + whole_disk;
        if (whole_off > 0 || (n_exp > 0 && best->gpu_experts_per_layer < n_exp)) {
          LayerUploadQuote u;
          u.experts_per_layer = best->gpu_experts_per_layer;
          u.layer = l;
          u.weight_on_disk = whole_disk > 0 || cold_disk;
          u.weight_pageable_host = (whole_pageable > 0 && whole_pinned == 0) || cold_pageable;
          u.weight_upload_bytes = whole_off;
          if (u.weight_on_disk) {
            u.disk_read_bytes = whole_disk;
            u.host_staging_bytes = whole_disk;
          }
          q.layer_uploads.push_back(u);
        }
      }
      out.push_back(q);
    }
  }
  if (out.empty()) {
    return refuse(any_unquoted_move ? "unquoted move bytes: download_bytes or upload_bytes missing"
                                    : "no width fits any resident count");
  }
  return out;
}

}  // namespace flyx::plan
