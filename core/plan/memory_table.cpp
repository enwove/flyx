// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Frozen conservative interim byte-quote builder (see memory_table.h).
//
// What this file guarantees today: the interim builder never guesses a
// missing backend quote (estimate, session size, memory, workspace, host
// budget, or link rate where a move needs it) and keeps capacity bytes and
// QSA traffic in separate books. Stage 2 Track B guarantees the full matrix
// + MemorySizeCalculator byte truth behind the same MemoryTable /
// MemoryNeeded contract.
#include "core/plan/memory_table.h"

#include <algorithm>
#include <numeric>

namespace flyx::plan {
namespace {

// Placement identity prefix: the L/E/D/H/S part of a candidate_id (no /R
// rows suffix; rows bind via rows_per_pass). Matches rank_candidates'
// level_id_of so the bridge needs no timing-code edits.
std::string level_id_of(int gpu_layers, int gpu_experts, int device_positions, int hosted_copies,
                        int kv_full_precision_rows) {
  char buf[160];
  std::snprintf(buf, sizeof(buf), "L%d/E%d/D%d/H%d/S%d", gpu_layers, gpu_experts, device_positions, hosted_copies,
                kv_full_precision_rows);
  return buf;
}

}  // namespace

std::optional<MemoryNeeded> interim_memory_needed(uint64_t epoch, const InterimBackend& backend,
                                                  const InterimQuoteRequest& req, std::string* refuse_reason) {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (!backend.estimate_load || !backend.seq_size || !backend.memory) return refuse("no backend quote entry");
  const std::optional<flyx_load_estimate> est = backend.estimate_load();
  if (!est) return refuse("no estimate_load quote: weights bytes unknown, never guessed");
  const std::optional<flyx_seq_size> seq = backend.seq_size(req.layout);
  if (!seq) return refuse("no seq_size quote: session bytes unknown, never guessed");
  const std::optional<flyx_memory_info> mem = backend.memory();
  if (!mem) return refuse("no memory quote: device room unknown, never unbounded");
  // Explicit workspace quotes only: a row missing here is unknown, never 0.
  // VRAM feasibility cannot be verified without it, so its candidates are
  // refused (rank_candidates refuses them again at pricing; refusing here
  // keeps the interim table conservative).
  std::vector<LedgerQuote::Workspace> workspace;
  if (backend.workspace_quotes) {
    const auto quotes = backend.workspace_quotes();
    if (!quotes) return refuse("no workspace quote: pass buffers unknown, never 0");
    workspace = *quotes;
  } else {
    return refuse("no workspace quote: pass buffers unknown, never 0");
  }
  if (req.rows_per_pass > 0) {
    const bool quoted =
        std::any_of(workspace.begin(), workspace.end(),
                    [&](const LedgerQuote::Workspace& w) { return w.rows_per_pass == req.rows_per_pass; });
    if (!quoted) return refuse("no workspace quote for requested rows: unknown, never 0");
  }
  // Host budget from the page-locked room only: nullopt is unknown (never
  // unbounded). A measured zero room is real (a cgroup limit): candidates
  // with no host need still fit. Observed via host_pinned; never defaulted.
  std::optional<uint64_t> host_budget;
  if (backend.host_pinned) {
    if (const auto pinned = backend.host_pinned()) {
      const uint64_t usage = pinned->first, cap = pinned->second;
      host_budget = cap > usage ? cap - usage : 0;
    }
  }
  if (seq->host > 0 && !host_budget) return refuse("no host budget quote: host room unknown, never unbounded");
  // Link rate where a move needs it: a move prices only quoted bytes each
  // way at their directional measured rates. Without a measured rate the
  // transfer cannot be priced, so a candidate that moves bytes refuses
  // instead of taking a fallback rate.
  std::optional<double> link_rate;
  if (backend.link_rate_bytes_per_ms) link_rate = backend.link_rate_bytes_per_ms();
  // The request's move bytes live in req.layout's placement vs the current
  // one; the interim single-level quote carries explicit zero where the
  // direction genuinely moves nothing. Where the caller left move bytes
  // unknown the quote cannot price them: refuse. Here the interim builder
  // quotes zero moves (first quote, no current placement to move from); a
  // non-zero move without a measured rate refuses below.
  const bool moves_bytes = false;  // interim single-level quote: explicit zero move
  if (moves_bytes && (!link_rate || !(*link_rate > 0))) return refuse("no measured link rate: transfer unknown");
  // Observe plan_facts / expert_cold_routes without substituting them for
  // capacity or traffic. Missing observation is fine (telemetry only).
  if (backend.plan_facts) (void)backend.plan_facts();
  if (backend.expert_cold_routes && req.rows_per_pass > 0) (void)backend.expert_cold_routes(req.rows_per_pass);

  MemoryNeeded out;
  out.epoch = epoch;
  LedgerQuote::Level level;
  level.gpu_layers = req.gpu_layers;
  level.gpu_experts_per_layer = req.gpu_experts_per_layer;
  // Capacity bytes are the backend's: weights + runtime beside the session's
  // own device/host bills. QSA traffic (below) is a separate book.
  level.device_bytes = est->weights_bytes + seq->device;
  level.host_bytes = seq->host + est->offload_pinned_bytes + est->offload_pageable_bytes;
  level.device_positions = seq->device_positions;
  level.hosted_copies = seq->copies;
  // kv_full_precision_rows is the new name; strata_from keeps working as the
  // compatibility alias (§11.1). The quote carries both spellings with the
  // same value so old readers keep their semantics.
  level.strata_from = req.kv_full_precision_rows;
  level.download_bytes = 0;  // explicit zero move (no current placement to move from)
  level.upload_bytes = 0;
  out.ledger.levels = {level};
  out.ledger.session = {seq->device, seq->host};
  out.ledger.free_vram = mem->free;
  out.ledger.host_budget = host_budget;
  out.ledger.workspace = workspace;
  // Shape stays default in Stage 1; Stage 2 Track B fills the byte model
  // (MemorySizeCalculator) behind this same contract.
  out.order = {req.order};
  out.cold_path = {req.cold_path};
  out.kv_full_precision_rows = {req.kv_full_precision_rows};
  out.candidate_ids = {
      level_id_of(req.gpu_layers, req.gpu_experts_per_layer, seq->device_positions, seq->copies,
                  req.kv_full_precision_rows)};
  out.borrow_target = req.borrow_target;
  // QSA traffic book: expected host-read bytes per decode/prompt row, kept
  // apart from the capacity bytes above.
  out.qsa_round_bytes = seq->qsa_round_bytes;
  out.qsa_prompt_bytes = seq->qsa_prompt_bytes;
  return out;
}

std::optional<MemoryNeeded> InterimMemoryTable::memory_needed(const InterimQuoteRequest& req,
                                                              std::string* refuse_reason) const {
  return interim_memory_needed(epoch_, backend_, req, refuse_reason);
}

int new_planner_prefill_cap(int backend_max_rows, int fit_ctx, int base_rows, int align_rows) {
  const int backend_cap = backend_max_rows > 0 ? backend_max_rows : INT32_MAX;
  if (fit_ctx <= 0) return 0;
  const int64_t a = std::max(1, align_rows);
  const int64_t b = base_rows > 0 ? int64_t(base_rows) : a;
  const int64_t g = std::gcd(a, b);
  const int64_t step = a / g * b;
  if (step <= 0 || step > INT32_MAX) return 0;
  const int64_t cap = std::min<int64_t>(backend_cap, fit_ctx);
  if (cap < step) return int(cap);
  return int(cap / step * step);
}

}  // namespace flyx::plan
