// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L2 MemoryTable interface contract (2D offload, frozen for Stage 2 parallel work).
//
// Layer map: L1 StartupMeasurements -> L2 MemoryTable/MemoryNeeded -> L3
// rank_candidates (pure function) -> L4 apply_candidate (execution). This
// header defines L2's frozen contract that Stage 2 Track B (MemoryTable +
// MemorySizeCalculator byte truth) and Track A2 (P4-P6 shadow) both build
// against. Stage 1 ships a frozen conservative interim byte-quote builder
// (interim_memory_needed) whose internals Stage 2 replaces while keeping
// this MemoryTable / MemoryNeeded contract stable.
//
// What this file guarantees today: nothing the default path runs. It only
// declares new types and a default-OFF interim builder; the default load
// path does not include it. Stage 2 Track B guarantees the full matrix +
// MemorySizeCalculator backend byte truth behind this same contract.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/os/env.h"
#include "core/os/os.h"
#include "core/plan/rank_candidates.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

// FLYX_USE_NEW_PLANNER: default OFF. When unset/off the engine runs the old
// load path unchanged; when 1/true/on the load additionally builds interim
// MemoryNeeded quotes, runs rank_candidates in shadow, and exercises the
// apply_candidate handoff skeleton without changing the chosen placement.
// Reads through the env registry (core/os/env.h) so tools/check_docs.py stays
// satisfied; docs/server.md documents it and CMakePresets.json test-base
// clears it.
inline bool use_new_planner() {
  const auto v = os::env_bool(env::kUseNewPlanner);
  return v.value_or(false);
}

// Where a cell lives. Pinned RAM is page-locked host memory the GPU reads
// over the bus (same bits, slower past the device part); pageable RAM is the
// host K/V the staging path copies through; disk is the PLE/vision tier
// streamed through a row cache. Derived from the physical placement the
// backend reports, not from a policy preference.
enum class MemoryLocation { gpu, pinned_ram, pageable_ram, disk };

// Pass order axis. pass_by_pass streams every layer's weights once per pass
// (fewer passes read host weights fewer times); layer_by_layer runs each
// layer's MoE once over the whole prompt (its cold banks read once). The
// shadow telemetry keeps the old strings "passes" / "layer_major" for
// compatibility; new code uses these enum values.
enum class PrefillOrder { pass_by_pass, layer_by_layer };

// Cold-expert path axis. gpu_reads_ram is the mapped path (GPU reads host
// pages over the link); gpu_and_cpu is the hybrid path (GPU + CPU share a
// visit); cpu computes cold experts on the host. Derived from the backend's
// measured cold_path / link and CPU rates, never from a tunable default.
enum class ColdExpertPath { gpu_reads_ram, gpu_and_cpu, cpu };

// One matrix cell's identity and backend-reported bytes. Bytes are the
// backend's own (estimate_load / seq_size); core never sums weights itself.
struct MemoryEntry {
  int layer = -1;          // matrix row; -1 for non-layer tables (PLE, vision)
  int expert = -1;         // matrix column; -1 for dense layers / tables
  int table = -1;          // PLE/vision table id; -1 where not a table cell
  MemoryLocation location = MemoryLocation::gpu;
  uint64_t bytes = 0;      // backend-reported capacity bytes for this cell
  // Compute/read path metadata as needed: which path reads it (mapped read
  // over the link, CPU compute, GPU-resident). Kept beside the bytes so L3
  // never infers a path from a location alone.
  ColdExpertPath path = ColdExpertPath::gpu_reads_ram;
  bool operator==(const MemoryEntry&) const = default;
};

// L2 quote returned by memory_needed(...). Carries the full level/session /
// workspace / host-budget quote data plus per-level order, cold path,
// kv_full_precision_rows, optional borrow target metadata, and the full
// candidate_id issued with epoch and full placement identity.
//
// Epoch: the MemoryTable epoch the quote was priced at. A quote that goes
// stale (resource or state change) is re-quoted by L2 on demand -- refreshed
// or refused -- never patched by L3. L4 rejects stale quote_epoch !=
// current_epoch and L2 re-quotes; L3 never edits an epoch.
struct MemoryNeeded {
  uint64_t epoch = 0;  // quote epoch; stale quotes are rejected at L4
  LedgerQuote ledger;  // capacity quotes: per-level device/host bytes, move
                       // bytes each way, session, free_vram, host_budget,
                       // explicit workspace quotes
  JointShape shape;    // the byte model this quote was sized with (Stage 1:
                       // default; Stage 2 Track B migrates JointShape ->
                       // MemorySizeCalculator behind this same contract)
  // Per-level axes parallel to ledger.levels.
  std::vector<PrefillOrder> order;
  std::vector<ColdExpertPath> cold_path;
  // Quote-time switch per new sequence (§11.1): the new name for what
  // LedgerQuote::Level::strata_from holds. Kept parallel to ledger.levels so
  // the old strata_from user option keeps working as a compatibility alias.
  std::vector<int> kv_full_precision_rows;
  // Full placement identity per level, in rank_candidates candidate_id form
  // ("L#/E#/D#/H#/S#" prefix; rows bind separately via rows_per_pass).
  // Issued with the epoch above; Stage 2 makes IDs MemoryTable-issued with
  // the epoch folded in while keeping this string form stable.
  std::vector<std::string> candidate_ids;
  // Optional borrow target metadata (which resident pages a borrow would
  // lend); nullopt where the candidate borrows nothing. L4 needs the actual
  // borrow targets and return state; L3 never sees them.
  std::optional<std::string> borrow_target;
  // QSA traffic book (flyx_seq_size qsa_round/prompt bytes): expected
  // host-read bytes per decode/prompt row. A separate book from KV capacity
  // (ledger device/host bytes); the planner never substitutes one for the
  // other.
  uint64_t qsa_round_bytes = 0;
  uint64_t qsa_prompt_bytes = 0;
};

// Clean conversion/bridge to CandidateInputs so rank_candidates.cpp's
// timing-matching code does NOT need edits in Stage 1. Fills inputs.ledger
// and inputs.shape from the quote; the caller supplies the L1 measurements,
// workload, grid, and current placement (execution state, not a quote).
inline CandidateInputs to_candidate_inputs(const MemoryNeeded& needed, const StartupMeasurements& measured,
                                           const CandidateWorkload& workload, const GridSpec& grid,
                                           const ChosenCandidate& current) {
  CandidateInputs in;
  in.shape = needed.shape;
  in.ledger = needed.ledger;
  in.measured = measured;
  in.workload = workload;
  in.grid = grid;
  in.current = current;
  return in;
}

// Narrow L2 interface. The backend owns the matrix, pages, layer groups,
// per-sequence KV, and actual usage; this serves the read entry
// (memory_needed). No sorting, no ranking, no scheduler admission.
class MemoryTable {
 public:
  virtual ~MemoryTable() = default;
  uint64_t epoch() const { return epoch_; }
  void bump_epoch() { ++epoch_; }
  // Clean query entry: quote the given placement request at the current
  // epoch, or refuse (nullopt) with a reason where any required backend
  // quote is missing. Never guesses.
  virtual std::optional<MemoryNeeded> memory_needed(const struct InterimQuoteRequest& req,
                                                    std::string* refuse_reason) const = 0;
  virtual std::vector<MemoryEntry> entries() const = 0;

 protected:
  uint64_t epoch_ = 0;
};

// What the frozen conservative interim builder reads from the backend.
// Each entry is an explicit quote; a missing entry is unknown, never zero.
// Capacity bytes (estimate_load / seq_size / memory) and QSA traffic bytes
// (seq_size qsa_*_bytes) are separate books from the first call.
struct InterimBackend {
  std::function<std::optional<flyx_load_estimate>()> estimate_load;
  std::function<std::optional<flyx_seq_size>(const flyx_seq_layout&)> seq_size;
  std::function<std::optional<flyx_memory_info>()> memory;
  // Page-locked room: {usage, cap}. Nullopt is unknown (never unbounded); a
  // measured zero cap with zero usage is real room for zero need.
  std::function<std::optional<std::pair<uint64_t, uint64_t>>()> host_pinned;
  // Measured pinned host-to-device rate in bytes/ms. Nullopt is unknown
  // (never the old 16 GB/s fallback); moves needing it refuse without it.
  std::function<std::optional<double>()> link_rate_bytes_per_ms;
  // Explicit workspace quotes only; a row missing here is unknown, never 0.
  std::function<std::optional<std::vector<LedgerQuote::Workspace>>()> workspace_quotes;
  // Observed only (telemetry / cold-path attribution); never a capacity or
  // traffic substitute.
  std::function<std::optional<flyx_plan_facts>()> plan_facts;
  std::function<std::optional<std::vector<double>>(int rows)> expert_cold_routes;
};

// What the interim builder quotes: one placement at one K/V layout.
// kv_full_precision_rows is the quote-time switch per new sequence (§11.1);
// it mirrors layout.strata_from under the new name so both spellings parse.
struct InterimQuoteRequest {
  flyx_seq_layout layout{};
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  int rows_per_pass = 0;
  PrefillOrder order = PrefillOrder::pass_by_pass;
  ColdExpertPath cold_path = ColdExpertPath::gpu_reads_ram;
  int kv_full_precision_rows = 0;
  std::optional<std::string> borrow_target;
};

// Frozen conservative interim byte-quote builder. Uses estimate_load,
// seq_size, memory, host_pinned, plan_facts, and expert_cold_routes as
// above, keeping capacity bytes and QSA traffic separate, never guessing a
// missing link rate / workspace / host budget: a missing quote refuses
// cleanly with a reason instead of defaulting. Stage 2 Track B replaces
// these internals with the full matrix + MemorySizeCalculator backend byte
// truth while keeping the MemoryTable / MemoryNeeded contract stable.
std::optional<MemoryNeeded> interim_memory_needed(uint64_t epoch, const InterimBackend& backend,
                                                  const InterimQuoteRequest& req, std::string* refuse_reason);

// Initial MemoryTable backend-ABI adapter over the interim builder: holds
// the backend callbacks and serves memory_needed at the table's epoch.
// Stage 2 Track B swaps the internals for the full matrix while keeping
// epoch()/bump_epoch()/memory_needed()/entries() stable.
class InterimMemoryTable : public MemoryTable {
 public:
  explicit InterimMemoryTable(InterimBackend backend) : backend_(std::move(backend)) {}
  std::optional<MemoryNeeded> memory_needed(const InterimQuoteRequest& req,
                                            std::string* refuse_reason) const override;
  std::vector<MemoryEntry> entries() const override { return entries_; }
  void set_entries(std::vector<MemoryEntry> entries) { entries_ = std::move(entries); }

 private:
  InterimBackend backend_;
  std::vector<MemoryEntry> entries_;
};

// Probe upper-bound fix (Track A P3): pure resource/physical cap for
// automatic prefill passes behind FLYX_USE_NEW_PLANNER.
//
// Derivation (first principles, no guessed thresholds):
// - backend_max_rows: the backend's own pass cap (flyx_device_info::
//   max_prefill_rows, INT32_MAX where unlimited) is a hardware/kernel
//   capability: passes wider than it fail, narrower ones run.
// - fit_ctx: the session context cap is a correctness ceiling (engine.h
//   session-safety caps): prefill past it corrupts state, so passes stop
//   there.
// - lcm(base, align) legal grid: Class K (GDN checkpoint geometry) needs
//   passes to start at alignment multiples and join whole base passes;
//   widths off that grid re-cut the tails the session was sized for.
// Real memory room is verified separately by the backend's own bills
// (seq_size / memory at apply time), never by guessing rows from free-VRAM
// GB thresholds. The old prefill_chunk_for free-GB ladder (4096 from 16 GB,
// 2048 from 8 GB, else 1024) confused capacity with capability: a tight-VRAM
// model whose backend allows 4096-row passes was capped at 1024 even where
// the bills fit. This helper returns min(backend_max, fit_ctx) rounded down
// to the legal grid (at least the grid step where positive); 0 where no
// legal width exists.
// Marked `// to be derived` where a constant still needs GPU measurement:
// none here -- every term is a capability or correctness ceiling.
int new_planner_prefill_cap(int backend_max_rows, int fit_ctx, int base_rows, int align_rows);

}  // namespace flyx::plan
