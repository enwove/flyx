// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L2 MemoryTable interface contract (2D offload, frozen for Stage 2 parallel work).
//
// Layer map: L1 StartupMeasurements -> L2 MemoryTable/MemoryNeeded -> L3
// rank_candidates (pure function) -> L4 apply_candidate (execution). This
// header defines L1's measurement types and L2's frozen contract that Stage 2
// Track B (MemoryTable + MemorySizeCalculator byte truth) and Track A2 (P4-P6
// shadow) both build against. Dependencies point strictly downward: this
// header includes only joint/request shapes and the ABI, never
// rank_candidates.h; rank_candidates.h includes this header.
//
// What this file guarantees today: the interim builder never guesses a
// missing backend quote, keeps capacity bytes and QSA traffic in separate
// books, counts money once per candidate (each CandidateQuote carries its own
// session bill, never shared across a batch), keeps pinned and pageable host
// bytes apart against their own rooms, treats host_pinned cap == 0 as
// uncapped, and quotes real directional move bytes.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/os/env.h"
#include "core/os/os.h"
#include "core/plan/joint_fit.h"
#include "core/plan/memory_size_calculator.h"
#include "core/plan/request_plan.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

// FLYX_USE_NEW_PLANNER: default OFF. When unset/off the engine runs the old
// load path unchanged; when 1/true/on the load additionally builds interim
// MemoryNeeded quotes, runs rank_candidates in shadow, and exercises the
// apply_candidate handoff skeleton without changing the chosen placement.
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
// layer's MoE once over the whole prompt (its cold banks read once).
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
  ColdExpertPath path = ColdExpertPath::gpu_reads_ram;
  bool operator==(const MemoryEntry&) const = default;
};

// One session's bill at the workload's context (backend seq_size). Money is
// counted once per candidate: device_bytes plus host_pinned_bytes plus
// host_pageable_bytes are mutually exclusive line items with no combined
// host_bytes field to misread.
struct SessionMemoryUse {
  uint64_t device_bytes = 0;
  uint64_t host_pinned_bytes = 0;    // page-locked part (seq_size::pinned)
  uint64_t host_pageable_bytes = 0;  // remainder (seq_size::host - pinned)
  bool operator==(const SessionMemoryUse&) const = default;
};

// The boot measurements (L1): link bandwidth plus per-width timing quotes.
// Wall time, compute, and overlap are separate inputs that never stand in for
// each other across entries: each quote carries its own kind and scope.
struct StartupMeasurements {
  LinkModel link;
  std::string scope = "prefill_pass_compute";
  enum class Kind { wall_end_to_end, compute_only, compute_lower_bound };
  struct Quote {
    int rows = 0;
    double ms = 0;
    Kind kind = Kind::wall_end_to_end;
    std::string scope;
    // The full candidate identity this entry was measured for
    // (lossless L/E/D/H/S/O/P/B/R form). Empty (or missing /R) never matches
    // wall time and never grants overlap credit (unknown identity is a miss).
    std::string candidate_id;
    std::optional<int> pass_pos;
    bool overlap_evidenced = false;
    bool operator==(const Quote&) const = default;
  };
  std::vector<Quote> quotes;
};

// Lossless percent-encoding for borrow_target inside candidate_id: '%' ->
// '%25', '/' -> '%2F', any byte < 0x20 or >= 0x7F -> '%XX' uppercase hex.
// The encoded form contains zero '/' so (L, E, D, H, S, order, cold_path,
// borrow_target, R) <-> id stays strictly 1-to-1.
std::string percent_encode_borrow(const std::string& raw);
std::optional<std::string> percent_decode_borrow(const std::string& encoded);

// Lossless L2-issued candidate identity. Default axes
// (pass_by_pass, gpu_reads_ram, nullopt) keep exact L/E/D/H/S/R for PR 1
// compatibility; any non-default axis appends /O, /P, /B before trailing /R.
std::string format_candidate_id(int gpu_layers, int gpu_experts_per_layer, int device_positions,
                                int hosted_copies, int kv_full_precision_rows, PrefillOrder order,
                                ColdExpertPath cold_path, const std::optional<std::string>& borrow_target,
                                int rows_per_pass);

// L2 quote: one clean source of truth with zero duplication. Each legal
// candidate carries its own session bill, traffic, workspace, capacity, moves,
// return bytes, and context; shared machine state (epoch, shape, free VRAM,
// budgets, workspace table) stays top-level with no duplicated parallel
// vectors and no combined host bytes.
struct MemoryNeeded {
  struct Workspace {
    int rows_per_pass = 0;
    uint64_t bytes = 0;
    bool operator==(const Workspace&) const = default;
  };
  struct CandidateQuote {
    std::string candidate_id;
    uint64_t epoch = 0;
    int rows_per_pass = 0;
    uint64_t workspace_bytes = 0;
    uint64_t device_bytes = 0;         // weights + runtime on the device
    uint64_t host_pinned_bytes = 0;    // weights + runtime pinned host
    uint64_t host_pageable_bytes = 0;  // weights + runtime pageable host
    SessionMemoryUse session;          // this candidate's own session bill
    std::optional<uint64_t> qsa_round_bytes;   // traffic book, never capacity
    std::optional<uint64_t> qsa_prompt_bytes;  // nullopt where unquoted
    std::optional<uint64_t> download_bytes;    // nullopt where unquoted
    std::optional<uint64_t> upload_bytes;
    std::optional<uint64_t> return_bytes;  // fenced return space quote
    int max_ctx = 0;                       // layout max_ctx for pre-open math
    int committed_sessions = 0;            // committed session count for pre-open math
    bool pre_open = false;                 // pre-open multi-session + return-fence quote
    int gpu_layers = 0;
    int gpu_experts_per_layer = 0;
    int device_positions = 0;
    int hosted_copies = 0;
    int kv_full_precision_rows = 0;
    PrefillOrder order = PrefillOrder::pass_by_pass;
    ColdExpertPath cold_path = ColdExpertPath::gpu_reads_ram;
    std::optional<std::string> borrow_target;
    struct AdmissionNeed {
      uint64_t device_admission = 0;
      uint64_t device_total = 0;  // admission + return fence
      uint64_t pinned = 0;
      uint64_t pageable = 0;
      uint64_t session_device = 0;
      uint64_t session_pinned = 0;
      uint64_t session_pageable = 0;
      uint64_t quoted_context_bytes = 0;
      uint64_t return_fence = 0;
    };
    std::optional<AdmissionNeed> required_admission(std::string* refuse_reason = nullptr,
                                                    std::optional<int> override_sessions = std::nullopt) const;
    bool operator==(const CandidateQuote&) const = default;
  };
  uint64_t epoch = 0;
  MemorySizeCalculator shape;
  uint64_t free_vram = 0;  // device room for weights + session + workspace
  std::optional<uint64_t> pinned_host_budget;    // nullopt unknown, UINT64_MAX uncapped
  std::optional<uint64_t> pageable_host_budget;  // nullopt unknown, UINT64_MAX uncapped
  std::optional<uint64_t> total_host_budget;     // OS combined ceiling, nullopt where unreported
  std::vector<Workspace> workspace;              // explicit quotes only
  std::vector<CandidateQuote> candidates;        // one per legal candidate
};

// Narrow L2 interface. The backend owns the matrix, pages, layer groups,
// per-sequence KV, and actual usage; this serves the read entry
// (memory_needed). No sorting, no ranking, no scheduler admission.
class MemoryTable {
 public:
  virtual ~MemoryTable() = default;
  uint64_t epoch() const { return epoch_; }
  void bump_epoch() { ++epoch_; }
  virtual std::optional<MemoryNeeded> memory_needed(const struct InterimQuoteRequest& req,
                                                    std::string* refuse_reason) const = 0;
  virtual std::optional<MemoryNeeded> memory_needed_many(const std::vector<struct InterimQuoteRequest>& reqs,
                                                         std::string* refuse_reason) const = 0;
  virtual std::vector<MemoryEntry> entries() const = 0;

 protected:
  uint64_t epoch_ = 0;
};

// What the frozen conservative interim builder reads from the backend.
// Each entry is an explicit quote; a missing entry is unknown, never zero.
struct InterimBackend {
  std::function<std::optional<flyx_load_estimate>()> estimate_load;
  std::function<std::optional<flyx_seq_size>(const flyx_seq_layout&)> seq_size;
  std::function<std::optional<flyx_memory_info>()> memory;
  std::function<std::optional<std::pair<uint64_t, uint64_t>>()> host_pinned;
  std::function<std::optional<double>()> link_rate_bytes_per_ms;
  std::function<std::optional<std::vector<MemoryNeeded::Workspace>>()> workspace_quotes;
  std::function<std::optional<flyx_plan_facts>()> plan_facts;
  std::function<std::optional<std::vector<double>>(int rows)> expert_cold_routes;
  std::function<std::optional<std::pair<std::optional<uint64_t>, std::optional<uint64_t>>>(
      const struct InterimQuoteRequest&)>
      move_bytes;
  std::function<std::optional<uint64_t>()> os_host_room;
  std::function<std::optional<uint64_t>()> host_pageable_room;
};

// What the interim builder quotes: one placement at one K/V layout.
struct InterimQuoteRequest {
  flyx_seq_layout layout{};
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  int rows_per_pass = 0;
  PrefillOrder order = PrefillOrder::pass_by_pass;
  ColdExpertPath cold_path = ColdExpertPath::gpu_reads_ram;
  int kv_full_precision_rows = 0;
  int committed_sessions = 0;
  bool pre_open = false;
  std::optional<std::string> borrow_target;
  std::optional<std::string> current_candidate_id;
  std::optional<uint64_t> return_bytes;  // fenced return space quote for L4
};

std::optional<MemoryNeeded> interim_memory_needed(uint64_t epoch, const InterimBackend& backend,
                                                  const InterimQuoteRequest& req, std::string* refuse_reason);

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

int new_planner_prefill_cap(int backend_max_rows, int fit_ctx, int base_rows, int align_rows);

}  // namespace flyx::plan
