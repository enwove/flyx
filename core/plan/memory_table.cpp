// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Frozen conservative interim byte-quote builder (see memory_table.h).
//
// What this file guarantees today: the interim builder never guesses a
// missing backend quote (estimate, session size, memory, workspace, host
// budget, or link rate where a move needs it), keeps capacity bytes and QSA
// traffic in separate books, counts money once (candidate weights carry only
// weights plus non-session runtime, never session bytes), keeps pinned and
// pageable host bytes apart against their own rooms, treats host_pinned
// cap == 0 as uncapped, and quotes real directional move bytes. Stage 2
// Track B guarantees the full matrix + MemorySizeCalculator byte truth behind
// the same MemoryTable / MemoryNeeded contract.
#include "core/plan/memory_table.h"

#include <algorithm>
#include <numeric>

namespace flyx::plan {
namespace {

// Sanitizes a borrow target for candidate_id: '/' would split the id, so it
// becomes '_'. Empty stays empty (no /B suffix).
std::string sanitize_borrow(const std::string& b) {
  std::string out = b;
  for (char& c : out)
    if (c == '/') c = '_';
  return out;
}

// Placement identity prefix: the L/E/D/H/S part plus non-default axes, no /R
// rows suffix; rows bind via rows_per_pass. Default axes
// (pass_by_pass, gpu_reads_ram, no borrow) keep exact L/E/D/H/S for PR1
// compatibility; any non-default axis appends /O, /P, /B before /R so
// (L, E, D, H, S, order, cold_path, borrow_target, R) <-> id stays 1-to-1.
std::string level_id_of(int gpu_layers, int gpu_experts, int device_positions, int hosted_copies,
                         int kv_full_precision_rows,
                         PrefillOrder order = PrefillOrder::pass_by_pass,
                         ColdExpertPath cold_path = ColdExpertPath::gpu_reads_ram,
                         const std::optional<std::string>& borrow_target = std::nullopt) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "L%d/E%d/D%d/H%d/S%d", gpu_layers, gpu_experts, device_positions, hosted_copies,
                kv_full_precision_rows);
  std::string out = buf;
  if (order == PrefillOrder::layer_by_layer) out += "/Olayer_by_layer";
  if (cold_path == ColdExpertPath::gpu_and_cpu) {
    out += "/Pgpu_and_cpu";
  } else if (cold_path == ColdExpertPath::cpu) {
    out += "/Pcpu";
  }
  if (borrow_target && !borrow_target->empty()) out += "/B" + sanitize_borrow(*borrow_target);
  return out;
}

std::string full_id_of(int gpu_layers, int gpu_experts, int device_positions, int hosted_copies,
                        int kv_full_precision_rows, int rows_per_pass,
                        PrefillOrder order = PrefillOrder::pass_by_pass,
                        ColdExpertPath cold_path = ColdExpertPath::gpu_reads_ram,
                        const std::optional<std::string>& borrow_target = std::nullopt) {
  std::string base = level_id_of(gpu_layers, gpu_experts, device_positions, hosted_copies, kv_full_precision_rows,
                                 order, cold_path, borrow_target);
  char suffix[64];
  std::snprintf(suffix, sizeof(suffix), "/R%d", rows_per_pass);
  return base + suffix;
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
  uint64_t workspace_bytes = 0;
  bool have_workspace = false;
  if (req.rows_per_pass > 0) {
    for (const auto& w : workspace) {
      if (w.rows_per_pass == req.rows_per_pass) {
        workspace_bytes = w.bytes;
        have_workspace = true;
        break;
      }
    }
    if (!have_workspace) return refuse("no workspace quote for requested rows: unknown, never 0");
  } else {
    // No rows requested: no workspace need, but keep the table's quotes for
    // the batch path. Per-candidate workspace stays 0 until rows bind.
    have_workspace = true;
  }
  // Host budgets, split by kind. Pinned room comes from the page-locked
  // {usage, cap} only: nullopt is unknown (never unbounded). Per ABI
  // backend_abi.h:1880, cap == 0 means nothing caps pinned host memory, so
  // the room is uncapped (OS room where explicitly provided, else
  // UINT64_MAX), never 0 - usage = 0. Only cap > 0 computes cap - usage.
  // Pageable room comes only from an explicit pageable callback: nullopt is
  // unknown, never unbounded. total_host_budget is the OS combined ceiling
  // (os_host_room) distinct from the CUDA pinned cap.
  std::optional<uint64_t> pinned_budget;
  std::optional<uint64_t> total_host_budget;
  if (backend.host_pinned) {
    if (const auto pinned = backend.host_pinned()) {
      const uint64_t usage = pinned->first, cap = pinned->second;
      std::optional<uint64_t> os_room;
      if (backend.os_host_room) os_room = backend.os_host_room();
      if (cap == 0) {
        if (os_room) {
          pinned_budget = *os_room;
          total_host_budget = *os_room;
        } else {
          pinned_budget = UINT64_MAX;  // uncapped, OS-bounded
          total_host_budget = std::nullopt;
        }
      } else {
        const uint64_t cap_room = cap > usage ? cap - usage : 0;
        if (os_room) {
          pinned_budget = std::min(cap_room, *os_room);
          total_host_budget = *os_room;
        } else {
          pinned_budget = cap_room;
          total_host_budget = std::nullopt;
        }
      }
    }
  }
  std::optional<uint64_t> pageable_budget;
  if (backend.host_pageable_room) {
    if (const auto pg = backend.host_pageable_room()) pageable_budget = *pg;
  }
  // Money is counted once: the candidate carries only weights plus
  // non-session runtime (estimate's own bills), never session bytes. Session
  // bytes live only in the session line item.
  const uint64_t cand_device = est->weights_bytes;
  const uint64_t cand_pinned = est->offload_pinned_bytes;
  const uint64_t cand_pageable = est->offload_pageable_bytes;
  // Session split: page-locked part vs remainder. seq->pinned is the
  // page-locked bytes the session takes; the rest of host is pageable.
  const uint64_t sess_device = seq->device;
  const uint64_t sess_pinned = std::min(seq->pinned, seq->host);
  const uint64_t sess_pageable = seq->host > sess_pinned ? seq->host - sess_pinned : 0;
  // A session that needs host room without a quoted room refuses: unknown is
  // never unbounded. Zero need fits even unknown or zero room.
  if (sess_pinned > 0 && !pinned_budget)
    return refuse("no host budget quote: pinned host room unknown, never unbounded");
  if (sess_pageable > 0 && !pageable_budget)
    return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
  if ((cand_pinned > 0 || sess_pinned > 0) && !pinned_budget)
    return refuse("no host budget quote: pinned host room unknown, never unbounded");
  if ((cand_pageable > 0 || sess_pageable > 0) && !pageable_budget)
    return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
  // Link rate where a move needs it: a move prices only quoted bytes each
  // way at their directional measured rates. Without a measured rate the
  // transfer cannot be priced, so a candidate that moves bytes refuses
  // instead of taking a fallback rate.
  std::optional<double> link_rate;
  if (backend.link_rate_bytes_per_ms) link_rate = backend.link_rate_bytes_per_ms();
  // Directional move bytes: real quotes only, never hardcoded 0. Identical
  // verified placement quotes explicit 0; any other placement without a
  // backend move-bytes quote stays nullopt per direction so L3 refuses
  // cleanly. Explicit 0 only for verified identical placement.
  const std::string new_id = full_id_of(req.gpu_layers, req.gpu_experts_per_layer, seq->device_positions,
                                        seq->copies, req.kv_full_precision_rows, req.rows_per_pass, req.order,
                                        req.cold_path, req.borrow_target);
  std::optional<uint64_t> download_bytes;
  std::optional<uint64_t> upload_bytes;
  const bool identical =
      req.current_candidate_id && !req.current_candidate_id->empty() && *req.current_candidate_id == new_id;
  if (identical) {
    download_bytes = 0;
    upload_bytes = 0;
  } else if (backend.move_bytes) {
    if (const auto quoted = backend.move_bytes(req)) {
      download_bytes = quoted->first;
      upload_bytes = quoted->second;
    } else {
      download_bytes = std::nullopt;
      upload_bytes = std::nullopt;
    }
  } else {
    download_bytes = std::nullopt;
    upload_bytes = std::nullopt;
  }
  // A move that must copy bytes needs a measured rate; without one it
  // refuses instead of taking the old 16 GB/s fallback. Unknown directions
  // (nullopt) are left for L3 to refuse per-kind; only known nonzero moves
  // need the rate here.
  const bool known_move = (download_bytes && *download_bytes > 0) || (upload_bytes && *upload_bytes > 0);
  if (known_move && (!link_rate || !(*link_rate > 0))) return refuse("no measured link rate: transfer unknown");
  // Observe plan_facts / expert_cold_routes without substituting them for
  // capacity or traffic. Missing observation is fine (telemetry only).
  if (backend.plan_facts) (void)backend.plan_facts();
  if (backend.expert_cold_routes && req.rows_per_pass > 0) (void)backend.expert_cold_routes(req.rows_per_pass);

  MemoryNeeded out;
  out.epoch = epoch;
  LedgerQuote::Level level;
  level.gpu_layers = req.gpu_layers;
  level.gpu_experts_per_layer = req.gpu_experts_per_layer;
  // Capacity is the backend's: candidate weights plus runtime beside the
  // session's own bills. Money counted once: no session bytes here.
  level.device_bytes = cand_device;
  level.host_pinned_bytes = cand_pinned;
  level.host_pageable_bytes = cand_pageable;
  level.host_bytes = cand_pinned + cand_pageable;  // legacy sum for the PR1 bridge
  level.device_positions = seq->device_positions;
  level.hosted_copies = seq->copies;
  // kv_full_precision_rows is the new name; strata_from keeps working as the
  // compatibility alias (§11.1). The quote carries both spellings with the
  // same value so old readers keep their semantics.
  level.strata_from = req.kv_full_precision_rows;
  level.download_bytes = download_bytes;
  level.upload_bytes = upload_bytes;
  out.ledger.levels = {level};
  out.ledger.session.device_bytes = sess_device;
  out.ledger.session.host_bytes = seq->host;  // legacy sum
  out.ledger.session.host_pinned_bytes = sess_pinned;
  out.ledger.session.host_pageable_bytes = sess_pageable;
  out.ledger.free_vram = mem->free;
  out.ledger.host_budget = pinned_budget;
  out.ledger.workspace = workspace;
  // Shape stays default in Stage 1; Stage 2 Track B fills the byte model
  // (MemorySizeCalculator) behind this same contract.
  out.order = {req.order};
  out.cold_path = {req.cold_path};
  out.kv_full_precision_rows = {req.kv_full_precision_rows};
  out.candidate_ids = {level_id_of(req.gpu_layers, req.gpu_experts_per_layer, seq->device_positions, seq->copies,
                                   req.kv_full_precision_rows, req.order, req.cold_path, req.borrow_target)};
  out.borrow_target = req.borrow_target;
  // QSA traffic book: expected host-read bytes per decode/prompt row, kept
  // apart from the capacity bytes above.
  out.qsa_round_bytes = seq->qsa_round_bytes;
  out.qsa_prompt_bytes = seq->qsa_prompt_bytes;
  // Frozen per-candidate quote: one unique full candidate_id plus the table
  // epoch, with split capacity, traffic, and directional moves.
  MemoryNeeded::CandidateQuote qc;
  qc.candidate_id = new_id;
  qc.epoch = epoch;
  qc.rows_per_pass = req.rows_per_pass;
  qc.workspace_bytes = have_workspace ? workspace_bytes : 0;
  qc.device_bytes = cand_device;
  qc.host_pinned_bytes = cand_pinned;
  qc.host_pageable_bytes = cand_pageable;
  qc.qsa_round_bytes = seq->qsa_round_bytes;
  qc.qsa_prompt_bytes = seq->qsa_prompt_bytes;
  qc.download_bytes = download_bytes;
  qc.upload_bytes = upload_bytes;
  qc.gpu_layers = req.gpu_layers;
  qc.gpu_experts_per_layer = req.gpu_experts_per_layer;
  qc.device_positions = seq->device_positions;
  qc.hosted_copies = seq->copies;
  qc.kv_full_precision_rows = req.kv_full_precision_rows;
  qc.order = req.order;
  qc.cold_path = req.cold_path;
  qc.borrow_target = req.borrow_target;
  out.candidates = {qc};
  out.pinned_host_budget = pinned_budget;
  out.pageable_host_budget = pageable_budget;
  out.total_host_budget = total_host_budget;
  return out;
}

std::optional<MemoryNeeded> InterimMemoryTable::memory_needed(const InterimQuoteRequest& req,
                                                              std::string* refuse_reason) const {
  return interim_memory_needed(epoch_, backend_, req, refuse_reason);
}

std::optional<MemoryNeeded> InterimMemoryTable::memory_needed_many(const std::vector<InterimQuoteRequest>& reqs,
                                                                   std::string* refuse_reason) const {
  if (reqs.empty()) {
    if (refuse_reason) *refuse_reason = "no candidate requests to quote";
    return std::nullopt;
  }
  MemoryNeeded merged;
  merged.epoch = epoch_;
  std::string last_reason;
  bool any = false;
  for (const auto& req : reqs) {
    std::string reason;
    auto one = interim_memory_needed(epoch_, backend_, req, &reason);
    if (!one) {
      last_reason = reason;
      continue;
    }
    if (!any) {
      merged = std::move(*one);
      any = true;
    } else {
      // Merge one legal candidate's level and axes into the shared epoch.
      // Each keeps its own full candidate_id plus this table epoch.
      merged.ledger.levels.push_back(one->ledger.levels.front());
      merged.order.push_back(one->order.front());
      merged.cold_path.push_back(one->cold_path.front());
      merged.kv_full_precision_rows.push_back(one->kv_full_precision_rows.front());
      merged.candidate_ids.push_back(one->candidate_ids.front());
      merged.candidates.push_back(one->candidates.front());
      // Workspace quotes union by rows (explicit only).
      for (const auto& w : one->ledger.workspace) {
        const bool known = std::any_of(merged.ledger.workspace.begin(), merged.ledger.workspace.end(),
                                       [&](const LedgerQuote::Workspace& v) { return v.rows_per_pass == w.rows_per_pass; });
        if (!known) merged.ledger.workspace.push_back(w);
      }
    }
  }
  if (!any) {
    if (refuse_reason) *refuse_reason = last_reason.empty() ? "no quotable candidate" : last_reason;
    return std::nullopt;
  }
  return merged;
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
  if (cap < step) return 0;
  return int(cap / step * step);
}

}  // namespace flyx::plan
