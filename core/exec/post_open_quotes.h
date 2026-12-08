// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared post-open L2 quote-issuing helper (2D offload Section 3: "Two kinds of
// candidate, two admission rules"). Callable by both Engine and
// tests/e2e/step4_startup_probe so stay and loan quotes are built identically
// against live free VRAM from MemoryTable's snapshot.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/plan/memory_table.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

struct PostOpenQuoteGrid {
  int gpu_layers = 0;
  int r0_experts = 0;          // home experts_per_layer at start_candidate_id
  int shared_row_buffers = 0;  // active shared row buffer width (e.g. prefill_chunk_)
  int committed_sessions = 1;
  std::string start_candidate_id;  // exact R0 candidate_id (prior_candidate_id for outward quotes)
  std::string end_candidate_id;    // return target candidate_id (defaults to start_candidate_id)
  interfaces::PrefillOrder end_order = interfaces::PrefillOrder::pass_by_pass;
  interfaces::ColdExpertPath end_cold_path = interfaces::ColdExpertPath::gpu_reads_ram;

  flyx_seq_layout layout{};
  std::vector<int32_t> device_positions_per_cache;
  std::vector<int32_t> copy_host_per_cache;
  int kv_full_precision_rows = 0;

  std::vector<plan::LayerResidency> r0_layer_residency;
  std::vector<int> layer_expert_counts;  // per-layer expert upper bound (0 on dense layers)
  std::vector<int> layer_expert_quantum;  // per-layer experts per move unit (empty: 1)
  // A layer that holds all its experts at R0 was mapped to none by an exact load, so no quote may change its count.
  bool keep_whole_layers = false;

  std::vector<int> legal_widths;  // engine's legal widths (no hardcoded list)
  std::vector<int> expert_grid;   // expert counts to quote (r0_experts -> stay, < r0_experts -> loan)
  // Caller-supplied executable sets reflecting what the loaded backend can lower.
  // Never hardcoded inside post_open_quotes: empty defaults solely to {end_cold_path} / {end_order}.
  std::vector<interfaces::ColdExpertPath> cold_paths;
  std::vector<interfaces::PrefillOrder> orders;

  // Optional per-request ObservedCandidateSizing provider (passed as override_obs to
  // MemoryTable::memory_needed so live backend sizing is used without mutating table state).
  // `prior_experts` and `prior_rows` identify the source residency/width for this transition
  // (r0_experts / shared_row_buffers for stay & outward loan; loan_experts / loan_width for return).
  std::function<plan::MemoryTable::ObservedCandidateSizing(
      const plan::QuoteRequest&, const plan::MemoryTable::SizingInputs&, int prior_experts, int prior_rows)>
      observe_sizing;

  // Optional callback giving the bytes of one layer's experts [from_expert, to_expert): what a move gives up or takes back
  // there. A loan's return fence is the sum of it over every layer the loan shrinks, each from its own target to the count
  // the layer holds at R0 (build_layer_residency), so a layer the loan cannot move (kept whole) adds nothing and the fence
  // never exceeds what the backend can be asked to give back. When null or the sum is 0, min_loan_return_bytes stands.
  std::function<uint64_t(size_t layer, int from_expert, int to_expert)> layer_expert_range_bytes;
  uint64_t min_loan_return_bytes = uint64_t{1} << 20;
};

struct PostOpenQuoteReport {
  int stay_quoted = 0;
  int stay_return_quoted = 0;
  int stay_refused = 0;
  int loan_outward_quoted = 0;
  int loan_return_quoted = 0;
  int loan_refused = 0;
  std::string first_refusal;
};

// Issues post-open (pre_open = false) L2 bills on `table` for
// (filtered legal_widths) x (expert_grid) x (cold_paths) x (orders) using live free_vram
// from `live_snap` (or table.cached_resources() when nullopt; never free + weights):
//   - Width filter keeps every width CandidateSource::enumerate can select: power-of-2 ladder,
//     aligned power-of-2 multiples, [1..FLYX_MAX_ROWS], shared_row_buffers, and max legal width.
//   - Stay (e == r0_experts): steady-state borrow_target = nullopt, prior_candidate_id = start_id,
//     PLUS matching return quote bound to (outward->candidate_id -> end_id) whenever
//     outward->candidate_id != end_id (e.g. w != shared_row_buffers, different cold_path or order).
//   - Loan (e < r0_experts && w > shared_row_buffers): borrow_target = "borrow",
//     prior_candidate_id = start_id, return_bytes > 0, PLUS matching return quote bound to
//     (loan_candidate_id -> end_id) with borrow_target = nullopt and rows_per_pass = shared_row_buffers.
PostOpenQuoteReport issue_post_open_quotes(
    const plan::MemoryTable& table, const PostOpenQuoteGrid& grid,
    const std::optional<plan::MemoryTable::AvailableMemory>& live_snap = std::nullopt);

}  // namespace flyx::exec
