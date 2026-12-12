// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/post_open_quotes.h"

#include "core/plan/plan_facts.h"

#include <algorithm>
#include <climits>

namespace flyx::exec {
namespace {

void rebind_layout_arrays(flyx_seq_layout* layout, const std::vector<int32_t>& dev_pos,
                          const std::vector<int32_t>& copy_host) {
  if (!layout) return;
  layout->n_device_positions = int32_t(dev_pos.size());
  layout->device_positions_per_cache = dev_pos.empty() ? nullptr : dev_pos.data();
  layout->n_copy_host = int32_t(copy_host.size());
  layout->copy_host_per_cache = copy_host.empty() ? nullptr : copy_host.data();
}

std::vector<plan::LayerResidency> build_layer_residency(const PostOpenQuoteGrid& grid, int target_experts) {
  std::vector<plan::LayerResidency> res = grid.r0_layer_residency;
  for (size_t l = 0; l < res.size(); ++l) {
    res[l].dense_on_device = (int(l) < grid.gpu_layers);
    // A stay (the target is R0's most or more) is the layout the model holds: no layer moves.
    if (target_experts >= grid.r0_experts) continue;
    if (grid.keep_whole_layers && l < grid.layer_expert_counts.size() && grid.layer_expert_counts[l] > 0 &&
        grid.r0_layer_residency[l].resident_experts >= grid.layer_expert_counts[l]) {
      continue;  // kept whole at load: its experts stay
    }
    if (l < grid.layer_expert_counts.size() && grid.layer_expert_counts[l] > 0) {
      // A quote at or below R0 only gives experts up, never takes more than the layer holds at R0: the count a layer
      // keeps at R0 stays unless the target is below it.
      res[l].resident_experts = std::min(
          grid.r0_layer_residency[l].resident_experts,
          plan::expert_count_on_unit(target_experts, grid.layer_expert_counts[l],
                                     l < grid.layer_expert_quantum.size() ? grid.layer_expert_quantum[l] : 1));
    } else if (grid.layer_expert_counts.empty()) {
      res[l].resident_experts = std::max(0, target_experts);
    } else {
      res[l].resident_experts = 0;
    }
  }
  return res;
}

}  // namespace

PostOpenQuoteReport issue_post_open_quotes(const plan::MemoryTable& table, const PostOpenQuoteGrid& grid,
                                           const std::optional<plan::MemoryTable::AvailableMemory>& live_snap) {
  PostOpenQuoteReport rep;
  auto note_refusal = [&](const std::string& msg) {
    if (rep.first_refusal.empty() && !msg.empty()) rep.first_refusal = msg;
  };

  const std::optional<plan::MemoryTable::AvailableMemory> snap =
      live_snap.has_value() ? live_snap : table.cached_resources();
  if (!snap.has_value()) {
    note_refusal("issue_post_open_quotes: no live resource snapshot available");
    return rep;
  }
  if (grid.start_candidate_id.empty()) {
    note_refusal("issue_post_open_quotes: empty start_candidate_id");
    return rep;
  }
  const std::string& start_id = grid.start_candidate_id;
  const std::string& end_id = grid.end_candidate_id.empty() ? start_id : grid.end_candidate_id;
  const int shared_w = std::max(1, grid.shared_row_buffers);
  const int sessions = std::max(1, grid.committed_sessions);

  std::vector<int> raw_widths;
  raw_widths.reserve(grid.legal_widths.size() + 1);
  for (int w : grid.legal_widths) {
    if (w > 0) raw_widths.push_back(w);
  }
  if (raw_widths.empty()) raw_widths.push_back(shared_w);
  std::sort(raw_widths.begin(), raw_widths.end());
  raw_widths.erase(std::unique(raw_widths.begin(), raw_widths.end()), raw_widths.end());

  // Filter legal widths to the exact set CandidateSource::enumerate uses:
  // power-of-2 ladder, aligned power-of-2 ladder from min_w, [1..FLYX_MAX_ROWS],
  // shared_row_buffers, and max legal width (avoids quoting hundreds of redundant linear steps).
  const int min_legal_w = raw_widths.front();
  const int max_legal_w = raw_widths.back();
  auto is_pow2 = [](int v) -> bool { return v > 0 && (v & (v - 1)) == 0; };
  std::vector<int> widths;
  widths.reserve(32);
  for (int w : raw_widths) {
    const bool keep_aligned_pow2 = (min_legal_w > 0) && (w % min_legal_w == 0) && is_pow2(w / min_legal_w);
    if (w == shared_w || w == max_legal_w || (w >= 1 && w <= FLYX_MAX_ROWS) || is_pow2(w) || keep_aligned_pow2) {
      widths.push_back(w);
    }
  }
  if (widths.empty()) widths.push_back(shared_w);

  std::vector<int> experts = grid.expert_grid;
  if (experts.empty()) experts.push_back(std::max(0, grid.r0_experts));
  std::sort(experts.begin(), experts.end());
  experts.erase(std::unique(experts.begin(), experts.end()), experts.end());

  std::vector<interfaces::ColdExpertPath> paths;
  paths.reserve(grid.cold_paths.size() + 1);
  for (interfaces::ColdExpertPath cp : grid.cold_paths) {
    if (std::find(paths.begin(), paths.end(), cp) == paths.end()) paths.push_back(cp);
  }
  if (paths.empty()) paths.push_back(grid.end_cold_path);

  std::vector<interfaces::PrefillOrder> orders;
  orders.reserve(grid.orders.size() + 1);
  for (interfaces::PrefillOrder ord : grid.orders) {
    if (std::find(orders.begin(), orders.end(), ord) == orders.end()) orders.push_back(ord);
  }
  if (orders.empty()) orders.push_back(grid.end_order);

  const plan::MemoryTable::SizingInputs sizing_inputs = snap->sizing_inputs();

  auto quote_one = [&](const plan::QuoteRequest& qr, int prior_e, int prior_w, std::string* err)
      -> std::optional<plan::MemoryNeeded::CandidateQuote> {
    std::optional<plan::MemoryTable::ObservedCandidateSizing> obs_storage;
    const plan::MemoryTable::ObservedCandidateSizing* obs_ptr = nullptr;
    if (grid.observe_sizing) {
      obs_storage = grid.observe_sizing(qr, sizing_inputs, prior_e, prior_w);
      obs_ptr = &*obs_storage;
    }
    auto res = table.memory_needed(qr, snap, err, nullptr, obs_ptr);
    if (!res || res->candidates.empty()) return std::nullopt;
    return res->candidates.front();
  };

  auto make_base_req = [&](int e, int w, interfaces::ColdExpertPath cp, interfaces::PrefillOrder ord) {
    plan::QuoteRequest qr;
    qr.gpu_layers = grid.gpu_layers;
    qr.gpu_experts_per_layer = e;
    qr.rows_per_pass = w;
    qr.kv_full_precision_rows = grid.kv_full_precision_rows;
    qr.order = ord;
    qr.cold_path = cp;
    qr.committed_sessions = sessions;
    qr.pre_open = false;
    qr.device_positions_per_cache = grid.device_positions_per_cache;
    qr.copy_host_per_cache = grid.copy_host_per_cache;
    qr.layout = grid.layout;
    qr.source_layout = grid.layout;
    rebind_layout_arrays(&qr.layout, qr.device_positions_per_cache, qr.copy_host_per_cache);
    rebind_layout_arrays(&*qr.source_layout, qr.device_positions_per_cache, qr.copy_host_per_cache);
    qr.layer_residency = build_layer_residency(grid, e);
    return qr;
  };

  for (int e : experts) {
    if (e > grid.r0_experts) continue;  // post-open candidates stay at R0 or shrink for a loan
    const bool is_stay = (e == grid.r0_experts);
    const bool is_loan = (e < grid.r0_experts);
    for (int w : widths) {
      if (w <= 0) continue;
      if (is_loan && w <= shared_w) continue;  // Section 3: loans require e < R0 and w > shared_row_buffers
      for (interfaces::ColdExpertPath cp : paths) {
        for (interfaces::PrefillOrder ord : orders) {
          plan::QuoteRequest qr = make_base_req(e, w, cp, ord);
          qr.current_candidate_id = start_id;
          if (is_stay) {
            qr.borrow_target = std::nullopt;
            qr.return_bytes = 0;
            std::string qerr;
            const auto outward = quote_one(qr, grid.r0_experts, shared_w, &qerr);
            if (!outward.has_value()) {
              ++rep.stay_refused;
              note_refusal(qerr);
              continue;
            }
            ++rep.stay_quoted;
            // CandidateSource::enumerate requires an exact return bill bound to
            // (outward->candidate_id -> end_id) whenever outward->candidate_id != end_id
            // (wider/narrower stay width, different cold_path, or layer_by_layer order).
            if (outward->candidate_id != end_id) {
              plan::QuoteRequest ret_qr = make_base_req(grid.r0_experts, shared_w, grid.end_cold_path, grid.end_order);
              ret_qr.layer_residency = grid.r0_layer_residency;
              ret_qr.borrow_target = std::nullopt;
              ret_qr.current_candidate_id = outward->candidate_id;
              ret_qr.return_bytes = 0;
              std::string rerr;
              const auto ret_q = quote_one(ret_qr, grid.r0_experts, w, &rerr);
              if (ret_q.has_value()) {
                ++rep.stay_return_quoted;
              } else {
                ++rep.stay_refused;
                note_refusal(rerr);
              }
            }
          } else {
            // Loan outward quote: matches request_plans.cpp:3856 ("borrow" tag + positive return fence).
            qr.borrow_target = std::string("borrow");
            uint64_t rb = 0;
            if (grid.layer_expert_range_bytes) {
              for (size_t l = 0; l < qr.layer_residency.size() && l < grid.r0_layer_residency.size(); ++l) {
                const int home = grid.r0_layer_residency[l].resident_experts;
                const int target = qr.layer_residency[l].resident_experts;
                if (target >= home) continue;
                const uint64_t b = grid.layer_expert_range_bytes(l, target, home);
                rb = b > UINT64_MAX - rb ? UINT64_MAX : rb + b;
              }
            }
            qr.return_bytes = std::max(grid.min_loan_return_bytes, rb);
            std::string qerr;
            const auto outward = quote_one(qr, grid.r0_experts, shared_w, &qerr);
            if (!outward.has_value()) {
              ++rep.loan_refused;
              note_refusal(qerr);
              continue;
            }
            ++rep.loan_outward_quoted;

            // Matching return quote bound to (loan_candidate_id -> end_id).
            plan::QuoteRequest ret_qr = make_base_req(grid.r0_experts, shared_w, grid.end_cold_path, grid.end_order);
            ret_qr.layer_residency = grid.r0_layer_residency;
            ret_qr.borrow_target = std::nullopt;
            ret_qr.current_candidate_id = outward->candidate_id;
            ret_qr.return_bytes = 0;
            (void)end_id;
            std::string rerr;
            const auto ret_q = quote_one(ret_qr, e, w, &rerr);
            if (ret_q.has_value()) {
              ++rep.loan_return_quoted;
            } else {
              ++rep.loan_refused;
              note_refusal(rerr);
            }
          }
        }
      }
    }
  }
  return rep;
}

}  // namespace flyx::exec
