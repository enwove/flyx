// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L2 MemoryTable interface contract (2D offload, frozen for Stage 2 parallel work).
//
// Layer map: L1 StartupMeasurements -> L2 MemoryTable/MemoryNeeded -> L3
// rank_candidates (pure function) -> L4 apply_candidate (execution). This
// header defines L1's measurement types and L2's frozen contract that Stage 2
// Track B (MemoryTable + MemorySizeCalculator byte truth) and Track A2 (P4-P6
// shadow) both build against. Stage 1 ships a frozen conservative interim byte
// quote builder (interim_memory_needed) whose internals Stage 2 replaces while
// keeping this MemoryTable / MemoryNeeded contract stable. Dependencies point
// strictly downward: this header includes only joint/request shapes and the
// ABI, never rank_candidates.h; rank_candidates.h includes this header.
//
// What this file guarantees today: the interim builder never guesses a
// missing backend quote (estimate, session size, memory, workspace, host
// budget, or link rate where a move needs it), keeps capacity bytes and QSA
// traffic in separate books, counts money once (candidate weights carry only
// weights plus non-session runtime, never session bytes), keeps pinned and
// pageable host bytes apart against their own rooms, treats host_pinned
// cap == 0 as uncapped, and quotes real directional move bytes. Stage 2
// Track B guarantees the full matrix + MemorySizeCalculator backend byte truth
// behind the same contract.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/os/env.h"
#include "core/os/os.h"
#include "core/plan/joint_fit.h"
#include "core/plan/request_plan.h"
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

// One session's bill at the workload's context (backend seq_size). Money is
// counted once: device_bytes plus host_pinned_bytes plus host_pageable_bytes
// are mutually exclusive line items. host_bytes is the legacy sum
// (pinned + pageable) kept so PR1 CandidateInputs evidence keeps reading the
// same total; new code compares pinned against the pinned room and pageable
// against the pageable room, never the sum against one room.
struct SessionMemoryUse {
  uint64_t device_bytes = 0;
  uint64_t host_bytes = 0;  // legacy sum: pinned + pageable (PR1 compat)
  uint64_t host_pinned_bytes = 0;    // page-locked part (seq_size::pinned)
  uint64_t host_pageable_bytes = 0;  // remainder (seq_size::host - pinned)
  bool operator==(const SessionMemoryUse&) const = default;
};

// The backend ledger's resource quote: per-candidate device/host bytes and the
// K/V placement the quote was sized with. Bytes are the backend's; the
// selector never sums weights itself. host_bytes is the legacy sum kept for
// PR1 evidence; host_pinned_bytes / host_pageable_bytes carry the split that
// the frozen contract compares against its own room.
struct LedgerQuote {
  struct Level {
    int gpu_layers = 0;              // MoE layers this level covers
    int gpu_experts_per_layer = 0;   // resident experts per layer
    uint64_t device_bytes = 0;       // weights + runtime on the device
    uint64_t host_bytes = 0;  // legacy sum: pinned + pageable (PR1 compat)
    uint64_t host_pinned_bytes = 0;     // weights + runtime pinned host
    uint64_t host_pageable_bytes = 0;   // weights + runtime pageable host
    int device_positions = 0;             // exact K/V positions on the device
    int hosted_copies = 0;                // low-bit copies in host memory
    int strata_from = 0;                  // AUTO switch (the context or past: all exact)
    // The move's bytes each way from the call's current placement to this level,
    // quoted by the ledger, never derived from the net device-byte change
    // (a same-size page exchange moves both ways on a zero net change).
    // Nullopt where the ledger did not quote that direction; an explicit 0
    // where the direction genuinely moves nothing.
    std::optional<uint64_t> download_bytes;  // device -> host pages the move writes out
    std::optional<uint64_t> upload_bytes;    // host -> device pages the move reads in
    bool operator==(const Level&) const = default;
  };
  std::vector<Level> levels;  // distinct placements; duplicates collapse by candidate_id
  SessionMemoryUse session;
  uint64_t free_vram = 0;   // device room for weights + session + workspace
  // Host room for weights + session, measured; explicit presence only:
  // nullopt is unknown (refuse), never unbounded. A measured 0 is real (a
  // cgroup limit): candidates with no host need still fit. Legacy single
  // ceiling kept for PR1 evidence; new code uses MemoryNeeded's split
  // pinned_host_budget / pageable_host_budget.
  std::optional<uint64_t> host_budget;
  struct Workspace {
    int rows_per_pass = 0;
    uint64_t bytes = 0;
    bool operator==(const Workspace&) const = default;
  };
  // Explicit quotes only: a row missing here is unknown, never 0.
  std::vector<Workspace> workspace;
};

// The boot measurements (L1): link bandwidth plus per-width timing quotes.
// Wall time, compute, and overlap are separate inputs that never stand in for
// each other across entries: each quote carries its own kind and scope.
struct StartupMeasurements {
  LinkModel link;
  // The comparable workload scope of this call: what timed the quotes it
  // uses and under which placement geometry. A quote applies to a candidate
  // only where the quote's scope matches this scope; other-scope entries
  // are invisible to pricing and anomaly checks alike.
  std::string scope = "prefill_pass_compute";
  // One timing entry's kind. Wall samples hold whatever the transfer cost;
  // compute-only samples (or approved lower bounds) establish compute alone.
  enum class Kind { wall_end_to_end, compute_only, compute_lower_bound };
  struct Quote {
    int rows = 0;
    double ms = 0;
    Kind kind = Kind::wall_end_to_end;
    // The comparable workload scope this entry was measured in (placement
    // and workload match info). Applies only where it equals the call's
    // scope: a wall sample is a candidate's pass price only on a scope
    // match, and anomaly checks never compare across scopes.
    std::string scope;
    // The full candidate identity this entry was measured for
    // (L/E/D/H/S/R<rows_per_pass>). Empty (or missing /R) never matches wall
    // time and never grants overlap credit (unknown identity is a miss).
    std::string candidate_id;
    // The pass start position this entry was measured for (the pass's `at`
    // in [reused, begin)). Nullopt means unidentified: never matches wall
    // time and never grants overlap credit.
    std::optional<int> pass_pos;
    // Explicit overlap evidence for this width, placement and position: the
    // transfer was shown able to run alongside compute here. Granted only
    // from the single selected sample carrying it with exact identity.
    bool overlap_evidenced = false;
    bool operator==(const Quote&) const = default;
  };
  std::vector<Quote> quotes;
};

// L2 quote returned by memory_needed(...). Carries the full level/session /
// workspace / host-budget quote data plus per-level order, cold path,
// kv_full_precision_rows, optional borrow target metadata, and the full
// candidate_id issued with epoch and full placement identity. Legacy ledger /
// shape / order / candidate_ids fields stay for the PR1 bridge; the frozen
// contract's per-candidate quotes live in candidates with split budgets.
//
// Epoch: the MemoryTable epoch the quote was priced at. A quote that goes
// stale (resource or state change) is re-quoted by L2 on demand -- refreshed
// or refused -- never patched by L3. L4 rejects stale quote_epoch !=
// current_epoch and L2 re-quotes; L3 never edits an epoch.
struct MemoryNeeded {
  // One L2-enumerated legal candidate: its L2-issued full candidate_id (which
  // encodes the placement identity including rows_per_pass, gpu_layers,
  // gpu_experts_per_layer, KV layout and kv_full_precision_rows, PrefillOrder,
  // ColdExpertPath, and optional borrow target), the quote epoch, explicit
  // rows and workspace, separate capacity bytes (mutually exclusive with the
  // session's), separate traffic bytes, and separate directional move bytes.
  // A nested member so no new top-level name is introduced.
  struct CandidateQuote {
    std::string candidate_id;
    uint64_t epoch = 0;
    int rows_per_pass = 0;
    uint64_t workspace_bytes = 0;
    uint64_t device_bytes = 0;         // weights + runtime on the device
    uint64_t host_pinned_bytes = 0;    // weights + runtime pinned host
    uint64_t host_pageable_bytes = 0;  // weights + runtime pageable host
    uint64_t qsa_round_bytes = 0;      // traffic book, never capacity
    uint64_t qsa_prompt_bytes = 0;
    std::optional<uint64_t> download_bytes;  // nullopt: backend quoted no direction
    std::optional<uint64_t> upload_bytes;
    int gpu_layers = 0;
    int gpu_experts_per_layer = 0;
    int device_positions = 0;
    int hosted_copies = 0;
    int kv_full_precision_rows = 0;
    PrefillOrder order = PrefillOrder::pass_by_pass;
    ColdExpertPath cold_path = ColdExpertPath::gpu_reads_ram;
    std::optional<std::string> borrow_target;
    bool operator==(const CandidateQuote&) const = default;
  };
  uint64_t epoch = 0;  // quote epoch; stale quotes are rejected at L4
  LedgerQuote ledger;  // legacy capacity quotes: per-level device/host bytes, move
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
  // Frozen contract's per-candidate quotes: one entry per legal candidate L2
  // enumerated, each with its own full candidate_id and epoch. L3 ranks only
  // these, passing id and epoch through unchanged, never inventing IDs or
  // expanding widths.
  std::vector<CandidateQuote> candidates;
  // Split host budgets for the frozen path: nullopt is unknown (refuse where
  // the kind needs room), UINT64_MAX is uncapped (pinned cap == 0, or an OS
  // room the backend left unbounded). A measured 0 is real room for zero
  // need. Legacy ledger.host_budget mirrors the pinned budget for the PR1
  // bridge.
  std::optional<uint64_t> pinned_host_budget;
  std::optional<uint64_t> pageable_host_budget;
  // OS combined host ceiling (os_host_room) distinct from the CUDA pinned cap.
  // Nullopt where the backend reports no OS room. L3 checks the combined
  // HostRoom ceiling only where this is present.
  std::optional<uint64_t> total_host_budget;
};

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
  // Batch entry: quote each legal request in one epoch, merging their
  // per-candidate quotes into a single MemoryNeeded. One unique full
  // candidate_id plus the table epoch per enumerated candidate; L3 ranks
  // only these. Refusals for individual requests are skipped (their reasons
  // name the missing quote); nullopt only where no request quotes.
  virtual std::optional<MemoryNeeded> memory_needed_many(const std::vector<struct InterimQuoteRequest>& reqs,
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
  // measured zero cap with zero usage is real room for zero need. Per ABI
  // backend_abi.h:1880, *cap == 0 means nothing caps pinned host memory
  // (pinned_short is then always 0): the builder treats it as uncapped,
  // falling back to os_host_room where the backend provides one, else
  // UINT64_MAX, never 0 - usage = 0.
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
  // Directional move bytes for a request: {download, upload} where each is
  // nullopt where the backend cannot quote that direction (L3 then refuses
  // cleanly) and explicit 0 only where the direction genuinely moves nothing.
  // Null callback means unknown moves: non-identical placements quote
  // nullopt per direction, identical placements quote explicit 0.
  std::function<std::optional<std::pair<std::optional<uint64_t>, std::optional<uint64_t>>>(
      const struct InterimQuoteRequest&)>
      move_bytes;
  // OS host room explicitly provided via a backend/OS callback, used only as
  // the pinned-uncapped (cap == 0) fallback. Nullopt leaves the pinned budget
  // uncapped (UINT64_MAX, OS-bounded), never 0.
  std::function<std::optional<uint64_t>()> os_host_room;
  // Explicit pageable host room where the backend reports one. Nullopt is
  // unknown (refuse where pageable need exists), never unbounded.
  std::function<std::optional<uint64_t>()> host_pageable_room;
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
  // Current placement identity where the caller verified it (empty:
  // unverified). Verified identical identity is the only case that quotes
  // explicit zero moves without a backend move-bytes callback; any other
  // placement without a quoted direction stays nullopt so L3 refuses cleanly.
  std::optional<std::string> current_candidate_id;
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
  std::optional<MemoryNeeded> memory_needed_many(const std::vector<InterimQuoteRequest>& reqs,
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
// to the legal grid; 0 where no legal width exists (never an off-grid value
// below the step).
// Marked `// to be derived` where a constant still needs GPU measurement:
// none here -- every term is a capability or correctness ceiling.
int new_planner_prefill_cap(int backend_max_rows, int fit_ctx, int base_rows, int align_rows);

}  // namespace flyx::plan
