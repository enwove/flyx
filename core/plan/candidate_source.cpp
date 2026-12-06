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

void collect_independent_transfers(const MemoryNeeded::CandidateQuote& b, bool dense_covered_by_layers,
                                   std::vector<IndependentTransferTerm>& out) {
  out.clear();
  const bool has_dense_pinned_staging =
      b.dense_pinned_staging_bytes.has_value() && *b.dense_pinned_staging_bytes > 0;
  const HostMemoryClass fallback_session_mc =
      (b.session.pageable_ram_bytes > 0) ? HostMemoryClass::pageable : HostMemoryClass::pinned;
  const HostMemoryClass fallback_host_mc =
      (!has_dense_pinned_staging && b.pageable_ram_bytes > 0 && b.pinned_ram_bytes == 0)
          ? HostMemoryClass::pageable
          : HostMemoryClass::pinned;
  auto push_pcie = [&](const char* name, const std::optional<MemoryNeeded::CandidateQuote::PcieTraffic>& term,
                       HostMemoryClass fallback_mc, bool from_drafter) {
    if (!term.has_value() || !term->applies) return;
    const HostMemoryClass mc =
        (b.memory_table_id != 0 || term->host_memory_class == HostMemoryClass::pageable)
            ? term->host_memory_class
            : fallback_mc;
    out.push_back(IndependentTransferTerm{name, IndependentTransferTerm::Kind::pcie_h2d, mc, term->bytes, term->phase,
                                          term->unit, term->counted_by, term->scope, from_drafter, true});
  };
  auto push_disk = [&](const char* name, const std::optional<MemoryNeeded::CandidateQuote::DiskRead>& term) {
    if (!term.has_value() || !term->applies) return;
    out.push_back(IndependentTransferTerm{name, IndependentTransferTerm::Kind::disk_read, HostMemoryClass::pinned,
                                          term->bytes, term->phase, term->unit, term->counted_by, term->scope, false,
                                          true});
  };
  push_pcie("qsa_prefill_pcie_traffic", b.qsa_prefill_pcie_traffic, fallback_session_mc, false);
  push_pcie("qsa_decode_pcie_traffic", b.qsa_decode_pcie_traffic, fallback_session_mc, false);
  push_pcie("mtp_prefill_context_pcie_traffic", b.mtp_prefill_context_pcie_traffic, fallback_host_mc, false);
  push_pcie("mtp_decode_context_pcie_traffic", b.mtp_decode_context_pcie_traffic, fallback_host_mc, false);
  push_pcie("mtp_decode_predict_pcie_traffic", b.mtp_decode_predict_pcie_traffic, fallback_host_mc, false);
  if (!dense_covered_by_layers) {
    push_pcie("main_model_non_expert_prefill_pcie_traffic", b.main_model_non_expert_prefill_pcie_traffic,
              fallback_host_mc, false);
    push_pcie("main_model_non_expert_decode_pcie_traffic", b.main_model_non_expert_decode_pcie_traffic,
              fallback_host_mc, false);
  }
  push_pcie("ple_prefill_pcie_traffic", b.ple_prefill_pcie_traffic, fallback_host_mc, false);
  push_pcie("ple_decode_pcie_traffic", b.ple_decode_pcie_traffic, fallback_host_mc, false);
  push_disk("ple_prefill_disk_reads", b.ple_prefill_disk_reads);
  push_disk("ple_decode_disk_reads", b.ple_decode_disk_reads);
  push_pcie("vision_prefill_pcie_traffic", b.vision_prefill_pcie_traffic, fallback_host_mc, false);
  for (const auto& d : b.drafter_pcie_traffic) {
    if (d.prefill_pcie_traffic.applies) {
      const HostMemoryClass mc =
          (b.memory_table_id != 0 || d.prefill_pcie_traffic.host_memory_class == HostMemoryClass::pageable)
              ? d.prefill_pcie_traffic.host_memory_class
              : fallback_host_mc;
      out.push_back(IndependentTransferTerm{
          "drafter_prefill_pcie_traffic", IndependentTransferTerm::Kind::pcie_h2d, mc, d.prefill_pcie_traffic.bytes,
          d.prefill_pcie_traffic.phase, d.prefill_pcie_traffic.unit, d.prefill_pcie_traffic.counted_by,
          d.prefill_pcie_traffic.scope, true, true});
    }
    if (d.decode_pcie_traffic.applies) {
      const HostMemoryClass mc =
          (b.memory_table_id != 0 || d.decode_pcie_traffic.host_memory_class == HostMemoryClass::pageable)
              ? d.decode_pcie_traffic.host_memory_class
              : fallback_host_mc;
      out.push_back(IndependentTransferTerm{
          "drafter_decode_pcie_traffic", IndependentTransferTerm::Kind::pcie_h2d, mc, d.decode_pcie_traffic.bytes,
          d.decode_pcie_traffic.phase, d.decode_pcie_traffic.unit, d.decode_pcie_traffic.counted_by,
          d.decode_pcie_traffic.scope, true, true});
    }
  }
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
  if (!baked.start_candidate_id.has_value() || baked.start_candidate_id->empty()) {
    return refuse("missing start_candidate_id: outward L2 quotes require exact start residency identity");
  }
  const std::string& start_id = *baked.start_candidate_id;
  const std::optional<std::string>& end_id_opt = baked.effective_end_candidate_id();
  if (!end_id_opt.has_value() || end_id_opt->empty()) {
    return refuse("missing end_candidate_id: return L2 quotes require exact end residency identity");
  }
  const std::string& end_id = *end_id_opt;

  const std::optional<MemoryTable::AvailableMemory> snap = table.cached_resources();
  if (!snap.has_value()) return refuse("unknown free VRAM: no resource snapshot cached");
  const uint64_t free_vram = snap->free_vram;

  // Steady-state residencies only: borrow targets are transient loans and
  // pre-open quotes are admission variants. Shadow tables mark bills
  // shadow_only (which only bars apply_plan/settle, never enumeration).
  std::vector<MemoryNeeded::CandidateQuote> all_bills;
  std::vector<MemoryNeeded::CandidateQuote> outward_bills;
  for (const auto& b : table.issued_bills()) {
    if (b.borrow_target.has_value() || b.pre_open) continue;
    all_bills.push_back(b);
    // Exact outward edge binding: prior_candidate_id MUST match start_id.
    if (b.prior_candidate_id.has_value() && *b.prior_candidate_id == start_id) {
      outward_bills.push_back(b);
    }
  }
  if (all_bills.empty()) return refuse("no authoritative steady-state bills issued");
  if (outward_bills.empty()) {
    return refuse("no outward L2 bills bound to start_candidate_id (" + start_id + ")");
  }

  // Use L2's shared admission rule: cold opens check device_admission + return_fence;
  // loaded stays check incremental delta (0) + return_fence; post-open transitions
  // check incremental upload + new workspace + session growth + return_fence.
  auto fits = [&](const MemoryNeeded::CandidateQuote& b) { return b.fits_vram(free_vram); };
  auto is_stay_bill = [&](const MemoryNeeded::CandidateQuote& b) {
    return b.prior_candidate_id.has_value() && *b.prior_candidate_id == start_id && b.candidate_id == start_id;
  };

  // w_max: the largest width whose row buffers fit with every routed expert
  // evicted (or over all fitting outward bills when no 0-expert bill fits, e.g.
  // a loaded stay whose incremental VRAM delta is 0).
  bool has_zero_expert_bill = false;
  for (const auto& b : outward_bills) {
    if (b.gpu_experts_per_layer == 0) {
      has_zero_expert_bill = true;
      break;
    }
  }
  int w_max = 0;
  for (const auto& b : outward_bills) {
    if (!b.workspace_quoted || !fits(b)) continue;
    if (!has_zero_expert_bill || b.gpu_experts_per_layer == 0 || is_stay_bill(b)) {
      w_max = std::max(w_max, b.rows_per_pass);
    }
  }
  if (w_max <= 0) {
    for (const auto& b : outward_bills) {
      if (b.workspace_quoted && fits(b)) w_max = std::max(w_max, b.rows_per_pass);
    }
  }
  if (w_max <= 0) return refuse("no evicted or stay width fits: workspace plus reserved state exceed free VRAM");

  // Width grid W = {1, 2, 4, ..., w_max} over quoted outward widths, plus any
  // fitting loaded-stay width, PLUS every fitting outward width in
  // [1, FLYX_MAX_ROWS] so non-power-of-two exact fused_decode launch widths
  // (e.g. 3, 5, 6, 7, 9..15) are never dropped before fused pricing.
  std::vector<int> widths;
  for (int w = 1; w <= w_max; w *= 2) widths.push_back(w);
  if (widths.empty() || widths.back() != w_max) widths.push_back(w_max);
  for (const auto& b : outward_bills) {
    if (!b.workspace_quoted || !fits(b)) continue;
    const bool keep_exact_fused_width = (b.rows_per_pass >= 1 && b.rows_per_pass <= FLYX_MAX_ROWS);
    if (is_stay_bill(b) || keep_exact_fused_width) {
      if (std::find(widths.begin(), widths.end(), b.rows_per_pass) == widths.end()) {
        widths.push_back(b.rows_per_pass);
      }
    }
  }
  std::sort(widths.begin(), widths.end());
  widths.erase(std::unique(widths.begin(), widths.end()), widths.end());

  // Determine whether the matrix carries explicit per-layer kv_part entries.
  bool has_kv_part_entries = false;
  int max_layer = int(std::max(baked.residency.size(), baked.layer_static.size())) - 1;
  for (const auto& e : table.entries()) {
    if (e.drafter_id < 0 && e.layer > max_layer) max_layer = e.layer;
    if (e.kind == MemoryEntry::Kind::kv_part) has_kv_part_entries = true;
  }

  std::vector<QuotedCandidate> out;
  bool any_unquoted_move = false;
  bool any_missing_return_quote = false;
  bool any_missing_per_layer_kv = false;
  for (int w : widths) {
    // Per (order, cold path): the largest fitting experts_per_layer from exact outward bills.
    struct Axis {
      interfaces::PrefillOrder order;
      interfaces::ColdExpertPath cold_path;
    };
    std::vector<Axis> axes;
    for (const auto& b : outward_bills) {
      if (b.rows_per_pass != w || !b.workspace_quoted) continue;
      Axis a{b.order, b.cold_path};
      if (std::find_if(axes.begin(), axes.end(), [&](const Axis& x) {
            return x.order == a.order && x.cold_path == a.cold_path;
          }) == axes.end())
        axes.push_back(a);
    }
    for (const auto& axis : axes) {
      const MemoryNeeded::CandidateQuote* best = nullptr;
      for (const auto& b : outward_bills) {
        if (b.rows_per_pass != w || b.order != axis.order || b.cold_path != axis.cold_path) continue;
        if (!b.workspace_quoted) continue;
        if (!fits(b)) continue;
        if (!best || b.gpu_experts_per_layer > best->gpu_experts_per_layer) best = &b;
      }
      if (!best) continue;  // even zero resident experts do not fit: w dropped on this axis
      if (!best->download_bytes.has_value() || !best->upload_bytes.has_value()) {
        any_unquoted_move = true;
        continue;  // unquoted outward move: refuse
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
      q.outward_quote = QuoteRef{best->candidate_id, best->quote_id, best->quote_version};
      const bool is_pow2 = (w > 0) && ((w & (w - 1)) == 0);
      q.fused_exact_width_only = (w >= 1 && w <= FLYX_MAX_ROWS && !is_pow2 && w != w_max && !is_stay_bill(*best));
      q.fits = true;
      q.workspace_bytes = best->workspace_bytes;
      q.return_fence_bytes = best->return_bytes.value_or(0);

      // Outward move: exact L2 bill bound to start_id -> best->candidate_id.
      if (best->candidate_id == start_id) {
        q.evict_bytes = 0;
        q.reload_bytes = 0;
      } else {
        q.evict_bytes = *best->download_bytes;
        q.reload_bytes = *best->upload_bytes;
      }
      q.invalidates_graph = false;

      // Return move: exact L2 bill bound to best->candidate_id -> end_id.
      // Never falls back to expert-count-only baked.move_bytes!
      if (best->candidate_id == end_id) {
        q.return_quote = q.outward_quote;
        q.return_evict_bytes = 0;
        q.return_reload_bytes = 0;
        q.return_invalidates_graph = false;
        q.return_plan = baked.return_graph_plan.has_value() ? baked.return_graph_plan : std::optional<OffloadPlan>(q.plan);
      } else {
        const MemoryNeeded::CandidateQuote* ret_bill = nullptr;
        for (const auto& rb : all_bills) {
          if (rb.candidate_id == end_id && rb.prior_candidate_id.has_value() &&
              *rb.prior_candidate_id == best->candidate_id && rb.download_bytes.has_value() &&
              rb.upload_bytes.has_value() && rb.fits_vram(free_vram)) {
            ret_bill = &rb;
            break;
          }
        }
        if (!ret_bill) {
          any_missing_return_quote = true;
          continue;  // missing exact L2 return quote: refuse candidate
        }
        q.return_quote = QuoteRef{ret_bill->candidate_id, ret_bill->quote_id, ret_bill->quote_version};
        q.return_evict_bytes = *ret_bill->download_bytes;
        q.return_reload_bytes = *ret_bill->upload_bytes;
        q.return_invalidates_graph = false;
        if (baked.return_graph_plan.has_value()) {
          q.return_plan = baked.return_graph_plan;
        } else {
          OffloadPlan rp;
          rp.experts_per_layer = ret_bill->gpu_experts_per_layer;
          rp.rows_per_pass = ret_bill->rows_per_pass;
          rp.cold_path = ret_bill->cold_path;
          rp.order = ret_bill->order;
          rp.own_row_buffers = ret_bill->rows_per_pass > baked.shared_row_buffers;
          q.return_plan = rp;
        }
      }
      q.return_quote_request = table.issued_request(q.return_quote.quote_id);

      // Separate primary KV host split (already accounted by gpu_kv_positions)
      // from an active separate hosted KV copy (active_hosted_copies() > 0).
      // Primary host KV (pinned_ram_bytes/pageable_ram_bytes with 0 hosted copies)
      // NEVER sets has_host_kv_copy or write_kv_to_host!
      const bool bill_has_hosted_kv_copy = (best->active_hosted_copies() > 0);
      bool bill_has_per_layer_copy_widths = false;
      for (double w : best->layer_host_kv_copy_bytes_per_pos) {
        if (w > 0.0) {
          bill_has_per_layer_copy_widths = true;
          break;
        }
      }
      bool baked_has_explicit_per_layer_hosted_copy = false;
      if (max_layer >= 0 && int(baked.layer_static.size()) > max_layer) {
        for (int l = 0; l <= max_layer; ++l) {
          if (baked.layer_static[size_t(l)].has_host_kv_copy) {
            baked_has_explicit_per_layer_hosted_copy = true;
            break;
          }
        }
      }
      // Never broadcast a candidate-level hosted-copy flag across all layers:
      // require explicit per-layer copy widths or explicit per-layer
      // baked.layer_static.has_host_kv_copy when hosted copies exist (never
      // infer write-back or hosted copy presence from kv_part capacity entries).
      if (bill_has_hosted_kv_copy && !bill_has_per_layer_copy_widths &&
          !baked_has_explicit_per_layer_hosted_copy) {
        any_missing_per_layer_kv = true;
        continue;
      }

      bool any_layer_host_kv = false;
      bool any_layer_hosted_copy = false;
      double total_whole_off = 0.0;
      // Populate per-layer L2 streaming bytes, memory classes, and per-layer KV
      // write-back strictly bound to THIS candidate (never merged by expert count).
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
        const bool baked_write_kv_to_host =
            (size_t(l) < baked.layer_static.size()) && baked.layer_static[size_t(l)].write_kv_to_host;
        const bool baked_has_copy =
            (size_t(l) < baked.layer_static.size()) && baked.layer_static[size_t(l)].has_host_kv_copy;
        double copy_bpp = (size_t(l) < best->layer_host_kv_copy_bytes_per_pos.size())
                              ? std::max(0.0, best->layer_host_kv_copy_bytes_per_pos[size_t(l)])
                              : 0.0;
        if (!(copy_bpp > 0.0) && size_t(l) < baked.layer_static.size()) {
          copy_bpp = std::max(0.0, baked.layer_static[size_t(l)].host_kv_copy_bytes_per_pos);
        }
        // Separate hosted KV copy presence & width come ONLY from explicit
        // per-layer hosted-copy state (never inferred from kv_part capacity).
        const bool layer_has_hosted_copy =
            bill_has_hosted_kv_copy ? (copy_bpp > 0.0 || baked_has_copy) : baked_has_copy;
        // Primary KV splits strictly by gpu_kv_positions; write_kv_to_host stays
        // strictly explicit baked_write_kv_to_host (never inferred from kv_part).
        const bool layer_kv_to_host = baked_write_kv_to_host;
        if (layer_kv_to_host) any_layer_host_kv = true;
        if (layer_has_hosted_copy) any_layer_hosted_copy = true;
        const double whole_off = whole_pinned + whole_pageable + whole_disk;
        total_whole_off += whole_off;
        if (whole_off > 0 || (n_exp > 0 && best->gpu_experts_per_layer < n_exp) || layer_kv_to_host ||
            layer_has_hosted_copy) {
          LayerTrafficOverlay u;
          u.layer = l;
          u.write_kv_to_host = layer_kv_to_host;
          u.has_host_kv_copy = layer_has_hosted_copy;
          u.host_kv_copy_bytes_per_pos = layer_has_hosted_copy ? copy_bpp : 0.0;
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
      q.has_host_kv_copy = any_layer_hosted_copy;
      collect_independent_transfers(*best, total_whole_off > 0.0, q.independent_transfers);
      out.push_back(std::move(q));
    }
  }
  if (out.empty()) {
    if (any_missing_per_layer_kv) {
      return refuse("missing per-layer KV placement: hosted KV copy bill without per-layer copy widths");
    }
    if (any_missing_return_quote) {
      return refuse("missing exact L2 return quote to end_candidate_id (" + end_id + ")");
    }
    return refuse(any_unquoted_move ? "unquoted move bytes: download_bytes or upload_bytes missing"
                                    : "no width fits any resident count");
  }
  return out;
}

std::vector<QuotedCandidate> CandidateSource::enumerate_for_load(const BakedState& baked, const MemoryTable& table,
                                                               const MemoryNeeded& load_quote,
                                                               std::string* refuse_reason) {
  auto refuse = [&](const std::string& why) {
    if (refuse_reason) *refuse_reason = why;
    return std::vector<QuotedCandidate>{};
  };
  if (load_quote.candidates.empty()) return refuse("feasible set quoted zero candidates");

  int max_layer = int(std::max(baked.residency.size(), baked.layer_static.size())) - 1;
  for (const auto& e : table.entries()) {
    if (e.drafter_id < 0 && e.layer > max_layer) max_layer = e.layer;
  }

  std::vector<QuotedCandidate> out;
  std::string last_fit_err;
  for (const auto& b : load_quote.candidates) {
    if (!b.workspace_quoted) continue;
    std::string fit_err;
    bool fits = false;
    if (!load_quote.free_vram_known) {
      fits = !b.pre_open && b.device_bytes == 0 && b.session.device_bytes == 0 && b.workspace_bytes == 0;
      if (!fits) fit_err = "free_vram unknown for device-resident load candidate";
    } else {
      fits = b.fits_vram(load_quote.free_vram, std::nullopt, std::nullopt, &fit_err);
    }
    if (!fits) {
      if (!fit_err.empty()) last_fit_err = fit_err;
      continue;
    }

    QuotedCandidate q;
    q.plan.experts_per_layer = b.gpu_experts_per_layer;
    q.plan.rows_per_pass = b.rows_per_pass;
    q.plan.cold_path = b.cold_path;
    q.plan.order = b.order;
    q.plan.own_row_buffers = baked.shared_row_buffers > 0 && b.rows_per_pass > baked.shared_row_buffers;
    q.candidate_id = b.candidate_id;
    q.quote_id = b.quote_id;
    q.quote_version = b.quote_version;
    q.outward_quote = QuoteRef{b.candidate_id, b.quote_id, b.quote_version};
    q.return_quote = q.outward_quote;
    q.is_load_candidate = true;
    q.fits = true;
    q.workspace_bytes = b.workspace_bytes;
    q.return_fence_bytes = b.return_bytes.value_or(0);
    q.evict_bytes = 0;
    q.reload_bytes = 0;
    q.invalidates_graph = false;
    q.return_evict_bytes = 0;
    q.return_reload_bytes = 0;
    q.return_invalidates_graph = false;
    q.return_plan = q.plan;

    const bool bill_has_hosted_kv_copy = (b.active_hosted_copies() > 0);
    bool any_layer_host_kv = false;
    bool any_layer_hosted_copy = false;
    double total_whole_off = 0.0;
    for (int l = 0; l <= max_layer; ++l) {
      double whole_pinned = 0, whole_pageable = 0, whole_disk = 0;
      int n_exp = 0;
      bool cold_pageable = false, cold_disk = false;
      const int layer_res_exp = (size_t(l) < b.layer_residency.size())
                                    ? b.layer_residency[size_t(l)].resident_experts
                                    : b.gpu_experts_per_layer;
      if (b.dense_host_cells.has_value()) {
        for (const auto& cell : *b.dense_host_cells) {
          if (cell.layer != l || cell.kind != MemoryEntry::Kind::whole_layer) continue;
          if (cell.location == MemoryLocation::pinned_ram) whole_pinned += double(cell.bytes);
          else if (cell.location == MemoryLocation::pageable_ram) whole_pageable += double(cell.bytes);
          else if (cell.location == MemoryLocation::disk) whole_disk += double(cell.bytes);
        }
      }
      for (const auto& e : table.entries()) {
        if (e.drafter_id >= 0 || e.layer != l) continue;
        if (e.kind == MemoryEntry::Kind::whole_layer && !b.dense_host_cells.has_value() && l >= b.gpu_layers) {
          if (e.location == MemoryLocation::pinned_ram) whole_pinned += double(e.bytes);
          else if (e.location == MemoryLocation::pageable_ram) whole_pageable += double(e.bytes);
          else if (e.location == MemoryLocation::disk) whole_disk += double(e.bytes);
        } else if (e.kind == MemoryEntry::Kind::moe_expert) {
          n_exp = std::max(n_exp, e.expert + 1);
          if (e.expert >= layer_res_exp) {
            if (e.location == MemoryLocation::pageable_ram) cold_pageable = true;
            else if (e.location == MemoryLocation::disk) cold_disk = true;
          }
        }
      }
      const bool baked_write_kv_to_host =
          (size_t(l) < baked.layer_static.size()) && baked.layer_static[size_t(l)].write_kv_to_host;
      const bool baked_has_copy =
          (size_t(l) < baked.layer_static.size()) && baked.layer_static[size_t(l)].has_host_kv_copy;
      double copy_bpp = (size_t(l) < b.layer_host_kv_copy_bytes_per_pos.size())
                            ? std::max(0.0, b.layer_host_kv_copy_bytes_per_pos[size_t(l)])
                            : 0.0;
      if (!(copy_bpp > 0.0) && size_t(l) < baked.layer_static.size()) {
        copy_bpp = std::max(0.0, baked.layer_static[size_t(l)].host_kv_copy_bytes_per_pos);
      }
      const bool layer_has_hosted_copy =
          bill_has_hosted_kv_copy ? (copy_bpp > 0.0 || baked_has_copy) : baked_has_copy;
      if (baked_write_kv_to_host) any_layer_host_kv = true;
      if (layer_has_hosted_copy) any_layer_hosted_copy = true;
      const double whole_off = whole_pinned + whole_pageable + whole_disk;
      total_whole_off += whole_off;
      const bool non_uniform_exp = (n_exp > 0 && layer_res_exp != b.gpu_experts_per_layer);
      if (whole_off > 0 || (n_exp > 0 && layer_res_exp < n_exp) || baked_write_kv_to_host ||
          layer_has_hosted_copy || non_uniform_exp) {
        LayerTrafficOverlay u;
        u.layer = l;
        u.write_kv_to_host = baked_write_kv_to_host;
        u.has_host_kv_copy = layer_has_hosted_copy;
        u.host_kv_copy_bytes_per_pos = layer_has_hosted_copy ? copy_bpp : 0.0;
        u.weight_on_disk = whole_disk > 0 || cold_disk;
        u.weight_pageable_host = (whole_pageable > 0 && whole_pinned == 0) || cold_pageable;
        u.weight_upload_bytes = whole_off;
        if (whole_pinned > 0 && whole_pageable > 0 && whole_off > 0) {
          u.weight_upload_pageable_bytes = whole_pageable;
        }
        if (u.weight_on_disk) {
          u.disk_read_bytes = whole_disk;
          u.host_staging_bytes = whole_disk;
        }
        if (size_t(l) < b.layer_residency.size()) {
          u.resident_experts = b.layer_residency[size_t(l)].resident_experts;
        }
        q.layer_overlays.push_back(u);
      }
    }
    q.write_kv_to_host = any_layer_host_kv;
    q.has_host_kv_copy = any_layer_hosted_copy;
    collect_independent_transfers(b, total_whole_off > 0.0, q.independent_transfers);
    out.push_back(std::move(q));
  }
  if (out.empty()) {
    return refuse(last_fit_err.empty() ? "no quoted load candidate fits VRAM admission + return fence" : last_fit_err);
  }
  return out;
}

}  // namespace flyx::plan
