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
// uncapped, and quotes real directional move bytes. The full matrix below
// adds the unified layer-by-expert representation, MTP tail rows with
// two-bill accounting, independent external-drafter sub-matrices, KV cells
// that are never borrowable, PLE/vision tables across all four tiers, and
// on-demand re-quoting, all from the same backend quotes with the same
// separate-books rule.
#pragma once

#include <cstdint>
#include <functional>
#include <map>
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
//
// L2 full-matrix extensions keep Stage 1e defaults identical: a default
// entry is a target MoE cell, borrowable, in group 0, with no drafter.
struct MemoryEntry {
  int layer = -1;          // matrix row; -1 for non-layer tables (PLE, vision)
  int expert = -1;         // matrix column; -1 for dense layers / tables
  int table = -1;          // PLE/vision table id; -1 where not a table cell
  MemoryLocation location = MemoryLocation::gpu;
  uint64_t bytes = 0;      // backend-reported capacity bytes for this cell
  ColdExpertPath path = ColdExpertPath::gpu_reads_ram;
  // Cell role in the unified matrix. moe_expert and dense_row are target
  // weights; mtp_tail are the matrix last rows; drafter_cell is an external
  // drafter sub-matrix cell; kv_cell is K/V attributed to its layer;
  // table_cell is PLE/vision/embed.
  enum class Kind { moe_expert, dense_row, mtp_tail, drafter_cell, kv_cell, table_cell };
  Kind kind = Kind::moe_expert;
  bool borrowable = true;   // prefill may temporarily lend resident experts; KV never
  int layer_group = 0;      // (n_experts, top_k) group from the backend plan
  int drafter_id = -1;      // -1: target matrix, >= 0: external drafter sub-matrix
  bool demotable = false;   // external drafters may be refused/demoted; target never
  bool operator==(const MemoryEntry&) const = default;
  bool is_target() const { return drafter_id < 0; }
  bool is_drafter() const { return kind == Kind::drafter_cell || drafter_id >= 0; }
  bool is_mtp() const { return kind == Kind::mtp_tail; }
  bool is_kv() const { return kind == Kind::kv_cell; }
  bool is_table() const { return kind == Kind::table_cell; }
  bool can_borrow() const { return borrowable && kind != Kind::kv_cell; }
  // Structural invariant: KV never borrowable, drafter cells carry a
  // drafter id and never share target cells, target cells never demotable.
  bool valid(std::string* reason = nullptr) const;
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
    enum class TrafficPhase { prefill, decode };
    enum class TrafficUnit { bytes_per_pass, bytes_per_row, bytes_per_round, bytes_per_token, bytes_per_step };
    enum class TrafficSource { backend_exact, measured, estimate };

    struct TrafficTerm {
      uint64_t bytes = 0;
      TrafficPhase phase = TrafficPhase::decode;
      TrafficUnit unit = TrafficUnit::bytes_per_round;
      TrafficSource source = TrafficSource::estimate;
      std::string scope;  // measured scope this term came from (required non-empty for measured)
      bool applies = true;
      static TrafficTerm not_applicable(TrafficPhase p) {
        TrafficTerm t;
        t.bytes = 0;
        t.phase = p;
        t.unit = p == TrafficPhase::prefill ? TrafficUnit::bytes_per_pass : TrafficUnit::bytes_per_round;
        t.source = TrafficSource::backend_exact;
        t.applies = false;
        return t;
      }
      bool operator==(const TrafficTerm&) const = default;
    };

    struct DiskReadTerm {
      uint64_t bytes = 0;
      TrafficPhase phase = TrafficPhase::decode;
      TrafficUnit unit = TrafficUnit::bytes_per_round;
      TrafficSource source = TrafficSource::estimate;
      std::string scope;  // measured scope or storage evidence scope
      std::optional<double> read_bytes_per_ms;  // measured disk read rate for this scope, nullopt if unknown
      bool applies = true;
      static DiskReadTerm not_applicable(TrafficPhase p) {
        DiskReadTerm t;
        t.bytes = 0;
        t.phase = p;
        t.unit = p == TrafficPhase::prefill ? TrafficUnit::bytes_per_pass : TrafficUnit::bytes_per_round;
        t.source = TrafficSource::backend_exact;
        t.applies = false;
        return t;
      }
      bool operator==(const DiskReadTerm&) const = default;
    };

    struct DrafterTraffic {
      int drafter_id = -1;
      TrafficTerm prefill;
      TrafficTerm decode;
      bool operator==(const DrafterTraffic&) const = default;
    };

    static bool unit_valid_for_phase(TrafficUnit unit, TrafficPhase phase) {
      if (phase == TrafficPhase::prefill) {
        return unit == TrafficUnit::bytes_per_pass || unit == TrafficUnit::bytes_per_row;
      }
      return unit == TrafficUnit::bytes_per_row || unit == TrafficUnit::bytes_per_round ||
             unit == TrafficUnit::bytes_per_token || unit == TrafficUnit::bytes_per_step;
    }

    std::string candidate_id;
    std::string quote_id;  // immutable canonical quote identity encoding placement and bill-sizing inputs
    uint64_t epoch = 0;
    int rows_per_pass = 0;
    uint64_t workspace_bytes = 0;
    uint64_t device_bytes = 0;         // weights + runtime on the device
    uint64_t host_pinned_bytes = 0;    // weights + runtime pinned host
    uint64_t host_pageable_bytes = 0;  // weights + runtime pageable host
    SessionMemoryUse session;          // this candidate's own session bill
    std::optional<uint64_t> qsa_round_bytes;   // traffic book, never capacity
    std::optional<uint64_t> qsa_prompt_bytes;  // nullopt where unquoted
    std::optional<TrafficTerm> qsa_decode_traffic;
    std::optional<TrafficTerm> qsa_prefill_traffic;
    std::optional<TrafficTerm> mtp_prefill_context_traffic;
    std::optional<TrafficTerm> mtp_decode_context_traffic;
    std::optional<TrafficTerm> mtp_decode_predict_traffic;
    std::vector<DrafterTraffic> drafter_traffic;  // one entry per active external drafter, sorted by drafter_id
    std::optional<TrafficTerm> ple_prefill_traffic;
    std::optional<TrafficTerm> ple_decode_traffic;
    std::optional<DiskReadTerm> ple_prefill_disk_reads;
    std::optional<DiskReadTerm> ple_decode_disk_reads;
    std::optional<uint64_t> download_bytes;    // nullopt where unquoted
    std::optional<uint64_t> upload_bytes;
    std::optional<uint64_t> return_bytes;  // fenced return space quote
    int max_ctx = 0;                       // layout max_ctx for pre-open math
    int kv_storage_method = 0;             // KV storage method (req.layout.method) that sized this session bill
    int kv_storage_method_argument = 0;    // KV storage method argument (req.layout.method_arg)
    int kv_copy_host = 0;                  // KV host copy mode (req.layout.copy_host)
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
    std::optional<std::string> source_candidate_id;  // prior placement ID that sized move_bytes
    std::string canonical_quote_id() const;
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
  std::vector<int> active_drafters;
  MemorySizeCalculator shape;
  uint64_t free_vram = 0;  // device room for weights + session + workspace
  std::optional<uint64_t> pinned_host_budget;    // nullopt unknown, UINT64_MAX uncapped
  std::optional<uint64_t> pageable_host_budget;  // nullopt unknown, UINT64_MAX uncapped
  std::optional<uint64_t> total_host_budget;     // OS combined ceiling, nullopt where unreported
  std::vector<Workspace> workspace;              // explicit quotes only
  std::vector<CandidateQuote> candidates;        // one per legal candidate
};

struct InterimBackend;
struct InterimQuoteRequest;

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

  // L2 full-matrix views (nested, plain English): layer groups per
  // (n_experts, top_k), external drafters, MTP two-bill accounting, KV cells,
  // and PLE/vision tables. All bytes they carry are backend-reported; core
  // never sums raw weights itself.
  struct LayerGroup {
    int group = 0;
    int n_experts = 0;
    int top_k = 0;
    std::vector<int> layers;
    bool operator==(const LayerGroup&) const = default;
  };
  struct DrafterView {
    int drafter_id = -1;
    bool demotable = true;
    uint64_t link_bytes = 0;  // shares the load link budget, backend-quoted
    bool operator==(const DrafterView&) const = default;
  };
  // MTP two bills: prefill prices KV/context updates with zero predict work
  // (no DRAFT nodes in the prefill program); decode prices both KV/context
  // and draft-predict work at the speculative depth.
  struct MtpBills {
    uint64_t prefill_kv_bytes = 0;
    uint64_t prefill_predict_bytes = 0;  // always zero in prefill
    uint64_t decode_kv_bytes = 0;
    uint64_t decode_predict_bytes = 0;
    bool operator==(const MtpBills&) const = default;
  };
  struct KvView {
    int layer = -1;
    int device_positions = 0;
    int hosted_copies = 0;
    int kv_full_precision_rows = 0;
    uint64_t pinned_bytes = 0;
    uint64_t pageable_bytes = 0;
    bool operator==(const KvView&) const = default;
  };
  struct TableView {
    int table = -1;
    MemoryLocation location = MemoryLocation::gpu;
    uint64_t bytes = 0;
    bool pageable = false;  // true where the table may use pageable host
    bool operator==(const TableView&) const = default;
  };
  // What the full table enumerates: layer-group and expert choices, the
  // legal lcm(base, align) width grid, pass order and cold path axes, and
  // the K/V switch. Product covers pure layer-group moves, pure expert
  // moves, joint 2D moves, and single-axis degradations as ordinary
  // candidates; L3 never invents shapes or expands widths.
  struct EnumerateOptions {
    std::vector<int> gpu_layers;
    std::vector<int> gpu_experts;
    int base_rows = 1024;
    int align_rows = 16;
    int max_rows = 1024;
    std::vector<PrefillOrder> orders = {PrefillOrder::pass_by_pass};
    std::vector<ColdExpertPath> paths = {ColdExpertPath::gpu_reads_ram};
    std::vector<int> kv_rows = {0};
    int committed_sessions = 0;
    bool pre_open = false;
    std::optional<uint64_t> return_bytes;
    std::optional<std::string> borrow_target;
    std::vector<int> demoted_drafters;  // external drafters to skip (demoted under pressure)
    bool operator==(const EnumerateOptions&) const = default;
  };

  // Quote epochs: a bump invalidates prior quotes; re-quote refreshes at the
  // new epoch or refuses explicitly, never patched by L3.
  virtual bool refresh_epoch(std::string* refuse_reason = nullptr) const {
    (void)refuse_reason;
    return true;
  }
  virtual std::optional<MemoryNeeded::CandidateQuote> resolve_quote(
      uint64_t quote_epoch, const std::string& quote_id, std::string* refuse_reason = nullptr) const = 0;
  bool is_current(uint64_t quote_epoch) const { return refresh_epoch() && quote_epoch == epoch_; }
  bool is_current(const MemoryNeeded::CandidateQuote& presented) const {
    const auto authoritative = resolve_quote(presented.epoch, presented.quote_id);
    return authoritative.has_value() && *authoritative == presented;
  }
  std::optional<MemoryNeeded> requote_if_stale(uint64_t quote_epoch, const InterimQuoteRequest& req,
                                               std::string* refuse_reason) const;
  std::optional<MemoryNeeded> requote_many_if_stale(uint64_t quote_epoch,
                                                    const std::vector<InterimQuoteRequest>& reqs,
                                                    std::string* refuse_reason) const;
  // Legal pass widths: multiples of lcm(base, align) up to max_rows.
  static std::vector<int> legal_widths(int base_rows, int align_rows, int max_rows);
  // Build quote requests from the matrix options and a base K/V layout.
  std::vector<InterimQuoteRequest> enumerate_requests(const EnumerateOptions& opts,
                                                     const flyx_seq_layout& base_layout) const;
  // Matrix validation: KV never borrowable, drafter independence, MTP tail
  // placement, demotable flags, dual host ceilings.
  static std::optional<std::string> check_entry(const MemoryEntry& entry);
  static std::optional<std::string> check_entries(const std::vector<MemoryEntry>& entries);
  // Two-bill MTP accounting from backend-quoted bytes (never summed here).
  static MtpBills mtp_bills(uint64_t context_bytes, uint64_t predict_bytes_per_depth, int speculative_depth);
  // External drafters share link and session room but never target cells.
  static bool drafter_independent(const std::vector<MemoryEntry>& entries, std::string* reason = nullptr);
  // PLE/vision table room: a non-pageable table is bounded by both pinned
  // and pageable ceilings (ResidencyFitter HostRoom); unknown room refuses
  // where bytes are needed, uncapped (UINT64_MAX) never counts as zero room.
  static bool ple_fits(uint64_t bytes, bool pageable, std::optional<uint64_t> pinned_room,
                       std::optional<uint64_t> pageable_room, std::optional<uint64_t> total_room,
                       std::string* reason = nullptr);

  // Concrete full matrix table (Stage 3 swaps InterimMemoryTable to this).
  class Full;

 protected:
  mutable uint64_t epoch_ = 0;
  void advance_epoch() const { ++epoch_; }
  virtual bool default_model_set_matches() const { return true; }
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
  std::optional<MemoryNeeded::CandidateQuote> resolve_quote(
      uint64_t quote_epoch, const std::string& quote_id, std::string* refuse_reason = nullptr) const override;
  std::optional<MemoryNeeded> memory_needed(const InterimQuoteRequest& req,
                                            std::string* refuse_reason) const override;
  std::optional<MemoryNeeded> memory_needed_many(const std::vector<InterimQuoteRequest>& reqs,
                                                 std::string* refuse_reason) const override;
  std::vector<MemoryEntry> entries() const override { return entries_; }
  void set_entries(std::vector<MemoryEntry> entries) {
    entries_ = std::move(entries);
    advance_epoch();
    issued_quotes_.clear();
    issued_quotes_epoch_ = epoch_;
  }

 private:
  void sync_issued_quotes_epoch() const;
  InterimBackend backend_;
  std::vector<MemoryEntry> entries_;
  mutable uint64_t issued_quotes_epoch_ = UINT64_MAX;
  mutable std::map<std::string, MemoryNeeded::CandidateQuote> issued_quotes_;
};

// Concrete backend-driven full matrix table. Every bill comes from the
// candidate-parameterized backend (target_capacity, seq_size, workspace_quote,
// move_bytes, mtp_quote, drafter_quote, ple_quote, resource_snapshot);
// core never sums raw weight bytes and never double-counts aggregate load
// estimates. The matrix is validated (model-scoped cells, KV never
// borrowable, drafter independence, MTP tail rows last, PLE dual ceilings,
// structural layer/expert bounds) before quoting; missing quotes refuse
// naming the missing resource. Earlier quotes invalidate on any matrix,
// model-set, shape, or resource change via the epoch.
class MemoryTable::Full : public MemoryTable {
 public:
  // Coherent machine room snapshot per epoch: free VRAM, split host budgets,
  // disk staging budget, measured link rate, and backend resource generation.
  // Missing entries are unknown, never zero; uncapped (UINT64_MAX) never
  // counts as zero room.
  struct ResourceSnapshot {
    uint64_t free_vram = 0;
    std::optional<uint64_t> pinned_host_budget;
    std::optional<uint64_t> pageable_host_budget;
    std::optional<uint64_t> total_host_budget;
    std::optional<uint64_t> disk_staging_budget;
    std::optional<double> link_rate_bytes_per_ms;
    uint64_t resource_generation = 0;
    bool operator==(const ResourceSnapshot&) const = default;
  };
  // Disjoint target-only capacity (excludes MTP, external drafters, PLE/vision).
  struct TargetCapacity {
    uint64_t device_bytes = 0;         // target weights + target runtime ONLY (excludes MTP, external drafters, PLE/vision)
    uint64_t host_pinned_bytes = 0;    // target offloaded pinned weights ONLY (excludes MTP, external drafters, PLE/vision)
    uint64_t host_pageable_bytes = 0;  // target offloaded pageable weights ONLY (excludes MTP, external drafters, PLE/vision)
    bool operator==(const TargetCapacity&) const = default;
  };
  struct MtpQuote {
    uint64_t device_bytes = 0;
    uint64_t host_pinned_bytes = 0;
    uint64_t host_pageable_bytes = 0;
    SessionMemoryUse session;
    MtpBills bills;
    std::optional<MemoryNeeded::CandidateQuote::TrafficTerm> prefill_context_traffic;
    std::optional<MemoryNeeded::CandidateQuote::TrafficTerm> decode_context_traffic;
    std::optional<MemoryNeeded::CandidateQuote::TrafficTerm> decode_predict_traffic;
    bool operator==(const MtpQuote&) const = default;
  };
  struct DrafterQuote {
    uint64_t device_bytes = 0;
    uint64_t host_pinned_bytes = 0;
    uint64_t host_pageable_bytes = 0;
    SessionMemoryUse session;
    std::optional<MemoryNeeded::CandidateQuote::TrafficTerm> prefill_traffic;
    std::optional<MemoryNeeded::CandidateQuote::TrafficTerm> decode_traffic;
    bool operator==(const DrafterQuote&) const = default;
  };
  struct PleQuote {
    uint64_t device_bytes = 0;
    uint64_t host_pinned_bytes = 0;
    uint64_t host_pageable_bytes = 0;
    uint64_t disk_bytes = 0;
    uint64_t disk_staging_device_bytes = 0;
    uint64_t disk_staging_pinned_bytes = 0;
    uint64_t disk_staging_pageable_bytes = 0;
    bool non_pageable_host = false;
    std::optional<MemoryNeeded::CandidateQuote::TrafficTerm> prefill_link_traffic;
    std::optional<MemoryNeeded::CandidateQuote::TrafficTerm> decode_link_traffic;
    std::optional<MemoryNeeded::CandidateQuote::DiskReadTerm> prefill_disk_reads;
    std::optional<MemoryNeeded::CandidateQuote::DiskReadTerm> decode_disk_reads;
    bool operator==(const PleQuote&) const = default;
  };
  // Candidate-parameterized backend: every query takes the actual candidate.
  // A nullopt return means unsupported or missing and refuses (never zero).
  // target_capacity and seq_size are target-only (disjoint from MtpQuote,
  // DrafterQuote, and PleQuote).
  struct Backend {
    struct QsaTrafficProvenance {
      MemoryNeeded::CandidateQuote::TrafficSource decode_source =
          MemoryNeeded::CandidateQuote::TrafficSource::estimate;
      MemoryNeeded::CandidateQuote::TrafficSource prefill_source =
          MemoryNeeded::CandidateQuote::TrafficSource::estimate;
      std::string decode_scope;
      std::string prefill_scope;
      bool operator==(const QsaTrafficProvenance&) const = default;
    };
    std::function<std::optional<ResourceSnapshot>()> resource_snapshot;
    std::function<std::optional<std::vector<InterimQuoteRequest>>(const flyx_seq_layout&)> supported_candidates;
    std::function<std::optional<TargetCapacity>(const InterimQuoteRequest&)> target_capacity;
    // Target-only session KV (disjoint from MtpQuote::session and DrafterQuote::session).
    std::function<std::optional<flyx_seq_size>(const InterimQuoteRequest&)> seq_size;
    std::function<std::optional<QsaTrafficProvenance>(const InterimQuoteRequest&)> qsa_traffic_provenance;
    std::function<std::optional<uint64_t>(const InterimQuoteRequest&)> workspace_quote;
    std::function<std::optional<std::pair<std::optional<uint64_t>, std::optional<uint64_t>>>(
        const InterimQuoteRequest&)>
        move_bytes;
    std::function<std::optional<MtpQuote>(const InterimQuoteRequest&)> mtp_quote;
    std::function<std::optional<DrafterQuote>(int, const InterimQuoteRequest&)> drafter_quote;
    std::function<std::optional<PleQuote>(const InterimQuoteRequest&)> ple_quote;
    std::function<std::optional<flyx_plan_facts>()> plan_facts;
    std::function<std::optional<std::vector<double>>(int)> expert_cold_routes;
  };
  explicit Full(Backend backend) : backend_(std::move(backend)) {}
  static std::optional<TargetCapacity> disjoint_from_load_estimate(
      const flyx_load_estimate& est,
      uint64_t mtp_device, uint64_t mtp_pinned, uint64_t mtp_pageable,
      uint64_t active_drafter_device, uint64_t active_drafter_pinned, uint64_t active_drafter_pageable,
      uint64_t ple_device, uint64_t ple_pinned, uint64_t ple_pageable,
      std::string* refuse_reason = nullptr);
  using MemoryTable::is_current;
  bool refresh_epoch(std::string* refuse_reason = nullptr) const override;
  std::optional<MemoryNeeded::CandidateQuote> resolve_quote(
      uint64_t quote_epoch, const std::string& quote_id, std::string* refuse_reason = nullptr) const override;
  bool is_current(const MemoryNeeded& quote) const;
  std::optional<MemoryNeeded> memory_needed(const InterimQuoteRequest& req,
                                            std::string* refuse_reason) const override;
  std::optional<MemoryNeeded> memory_needed_many(const std::vector<InterimQuoteRequest>& reqs,
                                                 std::string* refuse_reason) const override;
  std::vector<MemoryEntry> entries() const override { return entries_; }
  void set_entries(std::vector<MemoryEntry> entries) {
    entries_ = std::move(entries);
    advance_epoch();
    last_snapshot_.reset();
    last_active_drafters_.reset();
    issued_quotes_.clear();
    issued_quotes_epoch_ = epoch_;
  }
  void set_shape(MemorySizeCalculator shape) {
    shape_ = std::move(shape);
    advance_epoch();
    last_snapshot_.reset();
    last_active_drafters_.reset();
    issued_quotes_.clear();
    issued_quotes_epoch_ = epoch_;
  }
  void set_demoted_drafters(std::vector<int> ids) {
    demoted_ = std::move(ids);
    advance_epoch();
    last_snapshot_.reset();
    last_active_drafters_.reset();
    issued_quotes_.clear();
    issued_quotes_epoch_ = epoch_;
  }
  const MemorySizeCalculator& shape() const { return shape_; }
  std::optional<std::string> check_matrix() const { return check_entries(entries_); }
  std::optional<MemoryNeeded> enumerate(const EnumerateOptions& opts, const flyx_seq_layout& base_layout,
                                        std::string* refuse_reason) const;
  std::optional<MemoryNeeded> enumerate(const flyx_seq_layout& base_layout, std::string* refuse_reason) const;

 private:
  void sync_issued_quotes_epoch() const;
  bool default_model_set_matches() const override;
  std::optional<MemoryNeeded> quote_one(const InterimQuoteRequest& req, const ResourceSnapshot& snapshot,
                                        const std::vector<int>& demoted, std::string* refuse_reason) const;
  std::optional<MemoryNeeded> quote_batch(const std::vector<InterimQuoteRequest>& reqs,
                                          const std::vector<int>& demoted, std::string* refuse_reason) const;
  Backend backend_;
  std::vector<MemoryEntry> entries_;
  MemorySizeCalculator shape_;
  std::vector<int> demoted_;
  mutable std::optional<ResourceSnapshot> last_snapshot_;
  mutable std::optional<std::vector<int>> last_active_drafters_;
  mutable uint64_t issued_quotes_epoch_ = UINT64_MAX;
  mutable std::map<std::string, MemoryNeeded::CandidateQuote> issued_quotes_;
};

int new_planner_prefill_cap(int backend_max_rows, int fit_ctx, int base_rows, int align_rows);

}  // namespace flyx::plan
