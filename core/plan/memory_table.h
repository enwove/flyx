// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L2 MemoryTable contract (2D offload): the single concrete byte-truth table.
//
// Layer map: L1 SpeedTable (core/plan/speed_table.h: measured transfer rates,
// fixed costs, staged kernel/stage samples) -> L2 MemoryTable/MemoryNeeded
// (this header: the concrete byte-truth table and per-candidate byte bills)
// -> L3 rank_candidates (pure function) -> L4 apply_candidate (execution). This
// header defines L2's contract: the unified
// layer-by-expert representation, MTP tail rows with two-bill accounting,
// independent external-drafter sub-matrices, KV cells that are never
// borrowable, PLE lookup tables, vision model parts, and on-demand
// re-quoting, all from the same backend quotes. Rank-time L3 quote building
// (issue_rank_quote) reads core/plan/rank_candidates.h; rank_candidates.h
// itself never includes this header (it only forward-declares MemoryTable).
//
// What this file guarantees: the table never guesses a missing backend quote,
// keeps capacity bytes and QSA PCIe traffic in separate books, counts money
// once per candidate (each CandidateQuote carries its own session bill, never
// shared across a batch), keeps pinned and pageable host bytes apart against
// their own rooms, and quotes real directional move bytes.
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/plan/joint_fit.h"
#include "core/plan/memory_size_calculator.h"
#include "core/plan/rank_candidates.h"
#include "core/plan/request_plan.h"
#include "flyx/backend_abi.h"

namespace flyx {
struct PlanShadowTableAccess;
}  // namespace flyx

namespace flyx::plan {

// FLYX_USE_NEW_PLANNER: default OFF. When unset/off the engine runs the old
// load path unchanged; when 1/true/on the load additionally builds concrete
// MemoryNeeded quotes, runs rank_candidates in shadow, and exercises the
// apply_candidate handoff skeleton without changing the chosen placement.
inline bool use_new_planner() {
  const auto v = os::env_bool(env::kUseNewPlanner);
  return v.value_or(false);
}

// Where a cell lives. Pinned RAM is page-locked host memory the GPU reads
// over the bus (same bits, slower past the device part); pageable RAM is the
// host K/V the staging path copies through; disk is the PLE lookup-table tier
// streamed through a row cache. Derived from the physical placement the
// backend reports, not from a policy preference.
enum class MemoryLocation { gpu, pinned_ram, pageable_ram, disk };

// Pass order and cold-expert path axes live in core/interfaces/layer_work.h
// (interfaces::PrefillOrder, interfaces::ColdExpertPath), shared with L3's
// Placement. This header uses those directly: zero duplicate enums.

// Per-layer residency (offload-plan.md Sections 7 & 14, exact fields & names).
struct LayerResidency {
  bool dense_on_device = false;  // whole-layer weights (gpu_layers), fixed at load
  int resident_experts = 0;      // routed experts on the device (MoE layers)
  int kv_device_positions = 0;   // this layer's K/V positions [0, n) on the device
  bool operator==(const LayerResidency&) const = default;
};

// One matrix cell's identity and backend-reported bytes. Bytes are the
// backend's own (estimate_load / seq_size); core never sums weights itself.
//
// L2 extensions keep Stage 1e defaults identical: a default entry is a target
// MoE cell, borrowable, in group 0, with no drafter.
struct MemoryEntry {
  int layer = -1;          // matrix row; -1 for non-layer entries (PLE lookup tables, vision parts)
  int expert = -1;         // matrix column; -1 for dense layers / tables
  int table = -1;          // PLE table id; -1 where not a PLE cell
  MemoryLocation location = MemoryLocation::gpu;
  uint64_t bytes = 0;      // backend-reported capacity bytes for this cell
  interfaces::ColdExpertPath path = interfaces::ColdExpertPath::gpu_reads_ram;
  // Cell role in the unified matrix. moe_expert and whole_layer are target
  // weights; mtp_layer are the matrix last rows; drafter_part is an external
  // drafter sub-matrix cell; kv_part is K/V attributed to its layer;
  // ple_part is a PLE lookup table (rows read by token id, no matmul);
  // vision_part is the vision encoder model part (weights computed with
  // matmuls, runs at prefill when an image is present).
  enum class Kind { moe_expert, whole_layer, mtp_layer, drafter_part, kv_part, ple_part, vision_part };
  Kind kind = Kind::moe_expert;
  bool borrowable = true;   // prefill may temporarily borrow resident experts; KV never
  int layer_group = 0;      // (n_experts, top_k) group from the backend plan
  int drafter_id = -1;      // -1: target matrix, >= 0: external drafter sub-matrix
  bool demotable = false;   // external drafters may be refused/demoted; target never
  bool operator==(const MemoryEntry&) const = default;
  bool is_main_model() const { return drafter_id < 0; }
  bool is_drafter() const { return kind == Kind::drafter_part || drafter_id >= 0; }
  bool is_mtp() const { return kind == Kind::mtp_layer; }
  bool is_kv() const { return kind == Kind::kv_part; }
  bool is_ple() const { return kind == Kind::ple_part; }
  bool is_vision() const { return kind == Kind::vision_part; }
  bool can_borrow() const { return borrowable && kind != Kind::kv_part; }
  // Structural invariant: KV never borrowable, drafter cells carry a
  // drafter id and never share target cells, target cells never demotable.
  bool valid(std::string* reason = nullptr) const;
};

// One session's bill at the workload's context (backend seq_size). Money is
// counted once per candidate: device_bytes plus pinned_ram_bytes plus
// pageable_ram_bytes are mutually exclusive line items with no combined
// host_bytes field to misread.
struct SessionMemoryUse {
  uint64_t device_bytes = 0;
  uint64_t pinned_ram_bytes = 0;    // page-locked part (seq_size::pinned)
  uint64_t pageable_ram_bytes = 0;  // remainder (seq_size::host - pinned)
  bool operator==(const SessionMemoryUse&) const = default;
};

// L1 SpeedTable (core/plan/speed_table.h) carries the measured transfer
// rates, fixed costs, and staged samples L3 prices with. This header keeps
// no rate or timing tables: zero speed/rate fields live on the L2 side.

// Lossless percent-encoding for borrow_target inside candidate_id: '%' ->
// '%25', '/' -> '%2F', any byte < 0x20 or >= 0x7F -> '%XX' uppercase hex.
// The encoded form contains zero '/' so (L, E, D, H, S, order, cold_path,
// borrow_target, R) <-> id stays strictly 1-to-1.
std::string borrow_target_to_id_text(const std::string& raw);
std::optional<std::string> borrow_target_from_id_text(const std::string& encoded);

// Lossless L2-issued candidate identity. Default axes
// (pass_by_pass, gpu_reads_ram, nullopt) keep exact L/E/D/H/S/R for PR 1
// compatibility; any non-default axis appends /O, /P, /B before trailing /R.
std::string format_candidate_id(int gpu_layers, int gpu_experts_per_layer, int device_positions,
                                int hosted_copies, int kv_full_precision_rows, interfaces::PrefillOrder order,
                                interfaces::ColdExpertPath cold_path, const std::optional<std::string>& borrow_target,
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
    enum class Phase { prefill, decode };
    enum class BytesPer { pass, row, round, token, step };
    enum class BytesCountedBy { backend_formula, measurement, estimate };

    struct PcieTraffic {
      uint64_t bytes = 0;
      Phase phase = Phase::decode;
      BytesPer unit = BytesPer::round;
      BytesCountedBy counted_by = BytesCountedBy::estimate;
      std::string scope;  // measured scope this term came from (required non-empty for measurement)
      bool applies = true;
      static PcieTraffic not_applicable(Phase p) {
        PcieTraffic t;
        t.bytes = 0;
        t.phase = p;
        t.unit = p == Phase::prefill ? BytesPer::pass : BytesPer::round;
        t.counted_by = BytesCountedBy::backend_formula;
        t.applies = false;
        return t;
      }
      bool operator==(const PcieTraffic&) const = default;
    };

    struct DiskRead {
      uint64_t bytes = 0;
      Phase phase = Phase::decode;
      BytesPer unit = BytesPer::round;
      BytesCountedBy counted_by = BytesCountedBy::estimate;
      std::string scope;  // measured scope or storage evidence scope
      bool applies = true;
      static DiskRead not_applicable(Phase p) {
        DiskRead t;
        t.bytes = 0;
        t.phase = p;
        t.unit = p == Phase::prefill ? BytesPer::pass : BytesPer::round;
        t.counted_by = BytesCountedBy::backend_formula;
        t.applies = false;
        return t;
      }
      bool operator==(const DiskRead&) const = default;
    };

    struct DrafterPcieTraffic {
      int drafter_id = -1;
      PcieTraffic prefill_pcie_traffic;
      PcieTraffic decode_pcie_traffic;
      uint64_t ram_bytes = 0;  // this drafter's off-GPU weight bytes (pinned+pageable)
      bool operator==(const DrafterPcieTraffic&) const = default;
    };

    static bool unit_valid_for_phase(BytesPer unit, Phase phase) {
      if (phase == Phase::prefill) {
        return unit == BytesPer::pass || unit == BytesPer::row;
      }
      return unit == BytesPer::row || unit == BytesPer::round ||
             unit == BytesPer::token || unit == BytesPer::step;
    }

    std::string candidate_id;
    std::string quote_id;  // immutable canonical quote identity encoding placement and bill-sizing inputs
    uint64_t quote_version = 0;
    uint64_t memory_table_id = 0;  // issuing MemoryTable's ledger (0: manually built test quote, stamped by quote_one)
    int rows_per_pass = 0;
    uint64_t workspace_bytes = 0;
    uint64_t session_growth_bytes = 0;
    uint64_t session_pinned_growth_bytes = 0;
    std::optional<uint64_t> new_pinned_weight_bytes;
    bool workspace_quoted = false;  // true where backend workspace_quote(req) succeeded for this candidate
    uint64_t device_bytes = 0;         // weights + runtime on the device
    uint64_t pinned_ram_bytes = 0;    // weights + runtime pinned host
    uint64_t pageable_ram_bytes = 0;  // weights + runtime pageable host
    // Disjoint host-weight breakdown (each source priced separately, never cross-covered):
    uint64_t main_model_non_expert_ram_bytes = 0;      // non-expert target weights on host
    uint64_t main_model_cold_expert_ram_bytes = 0;  // cold MoE experts on host
    uint64_t mtp_ram_bytes = 0;
    uint64_t drafter_ram_bytes = 0;
    uint64_t ple_ram_bytes = 0;                 // PLE lookup-table weights on host
    uint64_t vision_ram_bytes = 0;              // vision encoder weights on host (model part, never PLE)
    SessionMemoryUse session;          // this candidate's own session bill
    // QSA transfer is billed ONLY through the typed PCIe terms below (never a
    // scalar byte field): qsa_prefill_pcie_traffic prices prompt QSA fetches,
    // qsa_decode_pcie_traffic prices per-round QSA fetches. No scalar QSA
    // field exists on this quote; L3 refuses missing QSA traffic explicitly.
    std::optional<PcieTraffic> qsa_decode_pcie_traffic;
    std::optional<PcieTraffic> qsa_prefill_pcie_traffic;
    std::optional<PcieTraffic> mtp_prefill_context_pcie_traffic;
    std::optional<PcieTraffic> mtp_decode_context_pcie_traffic;
    std::optional<PcieTraffic> mtp_decode_predict_pcie_traffic;
    // General (non-expert) target host weights, priced per phase through the
    // existing typed-term helper (no new wall-sample gating).
    std::optional<PcieTraffic> main_model_non_expert_prefill_pcie_traffic;
    std::optional<PcieTraffic> main_model_non_expert_decode_pcie_traffic;
    std::vector<DrafterPcieTraffic> drafter_pcie_traffic;  // one entry per active external drafter, sorted by drafter_id
    std::optional<PcieTraffic> ple_prefill_pcie_traffic;
    std::optional<PcieTraffic> ple_decode_pcie_traffic;
    std::optional<DiskRead> ple_prefill_disk_reads;
    std::optional<DiskRead> ple_decode_disk_reads;
    // Vision encoder (model part, runs at prefill when an image is present).
    // Never folded into PLE or general weights; PLE cannot cover vision.
    std::optional<PcieTraffic> vision_prefill_pcie_traffic;
    std::optional<uint64_t> download_bytes;    // nullopt where unquoted
    std::optional<uint64_t> upload_bytes;
    std::optional<uint64_t> return_bytes;  // fenced return space quote
    int max_ctx = 0;                       // layout max_ctx for pre-open math
    int kv_storage_method = 0;             // KV storage method (req.layout.method) that sized this session bill
    int kv_storage_method_value = 0;    // KV storage method argument (req.layout.method_arg)
    int kv_host_copy_mode = 0;                  // KV host copy mode (req.layout.copy_host)
    int committed_sessions = 0;            // committed session count for pre-open math
    bool pre_open = false;                 // pre-open multi-session + return-fence quote
    int gpu_layers = 0;
    int gpu_experts_per_layer = 0;
    int device_positions = 0;
    int hosted_copies = 0;
    int kv_full_precision_rows = 0;
    interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
    interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    std::optional<std::string> borrow_target;
    std::optional<std::string> prior_candidate_id;  // prior placement ID that sized move_bytes
    bool prior_layout_matches = true;               // full source layout equality (all flyx_seq_layout fields)
    uint64_t prior_pinned_ram_bytes = 0;            // prior weights/parts pinned host (post-open incremental debit)
    uint64_t prior_session_pinned_ram_bytes = 0;    // prior per-session pinned host (post-open incremental debit)
    uint64_t prior_pageable_ram_bytes = 0;          // prior weights/parts pageable host (post-open incremental debit)
    uint64_t prior_session_pageable_ram_bytes = 0;  // prior per-session pageable host (post-open incremental debit)
    std::vector<LayerResidency> layer_residency;    // per-layer R0 residency (dense, experts, KV positions)
    // Streamed dense weights, one matrix cell per layer and observed host class.
    std::optional<std::vector<MemoryEntry>> dense_host_cells;
    std::optional<uint64_t> dense_pinned_staging_bytes;
    std::vector<int32_t> device_positions_per_cache;  // ABI 90 per-KV-cache device positions (empty: scalar broadcast)
    std::vector<int32_t> copy_host_per_cache;         // ABI 90 per-KV-cache host copy flags (empty: scalar broadcast)
    bool shadow_only = false;  // frozen shadow quote: never authorizes apply or settle
    std::string make_quote_id() const;
    struct MemoryToReserve {
      uint64_t device_admission = 0;
      uint64_t device_total = 0;  // admission + return fence
      uint64_t new_workspace_bytes = 0;
      uint64_t session_growth_bytes = 0;
      uint64_t pinned = 0;
      uint64_t new_pinned = 0;
      uint64_t pageable = 0;
      uint64_t prior_pinned = 0;
      uint64_t prior_pageable = 0;
      uint64_t new_pinned_bytes = 0;
      uint64_t new_pageable_bytes = 0;
      uint64_t session_device = 0;
      uint64_t session_pinned = 0;
      uint64_t session_pageable = 0;
      uint64_t quoted_context_bytes = 0;
      uint64_t return_fence = 0;
    };
    std::optional<MemoryToReserve> memory_to_reserve(std::string* refuse_reason = nullptr,
                                                    std::optional<int> override_sessions = std::nullopt) const;
    bool operator==(const CandidateQuote&) const = default;
  };
  uint64_t quote_version = 0;
  std::vector<int> active_drafters;
  MemorySizeCalculator shape;
  uint64_t free_vram = 0;  // device room for weights + session + workspace
  bool free_vram_known = true;
  std::optional<uint64_t> pinned_host_budget;    // nullopt unknown, UINT64_MAX uncapped
  std::optional<uint64_t> pageable_host_budget;  // nullopt unknown, UINT64_MAX uncapped
  std::optional<uint64_t> total_host_budget;     // OS combined ceiling, nullopt where unreported
  std::vector<Workspace> workspace;              // explicit quotes only
  std::vector<CandidateQuote> candidates;        // one per legal candidate
};

// What the concrete table quotes: one placement at one K/V layout.
struct QuoteRequest {
  flyx_seq_layout layout{};
  int gpu_layers = 0;
  int gpu_experts_per_layer = 0;
  int rows_per_pass = 0;
  interfaces::PrefillOrder order = interfaces::PrefillOrder::pass_by_pass;
  interfaces::ColdExpertPath cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  int kv_full_precision_rows = 0;
  int committed_sessions = 0;
  bool pre_open = false;
  std::optional<std::string> borrow_target;
  std::optional<std::string> current_candidate_id;
  // Full source layout for prior-session re-quotes (non-identical transitions).
  // Prior seq_size / MTP / drafter bills are quoted on THIS layout (or, where
  // unset, on the observed source bill already issued for current_candidate_id),
  // never on the destination's layout: the destination's copy_host (or any
  // other layout field) must not leak into the prior bill, or session growth
  // bills too small and an over-full move admits. Where neither is known the
  // quote refuses instead of guessing.
  std::optional<flyx_seq_layout> source_layout;
  std::optional<uint64_t> return_bytes;  // fenced return space quote for L4
  std::vector<LayerResidency> layer_residency;      // optional per-layer R0 residency
  std::vector<int32_t> device_positions_per_cache;  // optional ABI 90 per-KV-cache device positions
  std::vector<int32_t> copy_host_per_cache;         // optional ABI 90 per-KV-cache host copy flags
};

// Concrete backend-driven L2 table. The backend owns the matrix, pages,
// layer groups, per-sequence KV, and actual usage; this serves the read entry
// (memory_needed). No sorting, no ranking, no scheduler admission.
//
// Every bill comes from the candidate-parameterized backend
// (main_model_memory, seq_size, workspace_quote, move_bytes, mtp_quote,
// drafter_quote, ple_quote, resource_snapshot); core never sums raw weight
// bytes and never double-counts aggregate load estimates. The matrix is
// validated (model-scoped cells, KV never borrowable, drafter independence,
// MTP tail rows last, PLE dual ceilings, structural layer/expert bounds)
// before quoting; missing quotes refuse naming the missing resource. Earlier
// quotes invalidate on any matrix, model-set, shape, or resource change via
// the epoch.
class MemoryTable {
 public:
  // L2 full-matrix views (nested, plain English): layer groups per
  // (n_experts, top_k), external drafters, MTP two-bill accounting, KV cells,
  // and PLE lookup tables plus vision model parts. All bytes they carry are backend-reported; core
  // never sums raw weights itself.
  struct LayerGroup {
    int group = 0;
    int n_experts = 0;
    int top_k = 0;
    std::vector<int> layers;
    bool operator==(const LayerGroup&) const = default;
  };
  struct DrafterMemoryUse {
    int drafter_id = -1;
    bool demotable = true;
    uint64_t pcie_bytes = 0;  // shares the load PCIe budget, backend-quoted
    bool operator==(const DrafterMemoryUse&) const = default;
  };
  // MTP two bills: prefill prices KV/context updates with zero predict work
  // (no DRAFT nodes in the prefill program); decode prices both KV/context
  // and draft-predict work at the speculative depth.
  struct MtpBytes {
    uint64_t prefill_kv_bytes = 0;
    uint64_t prefill_predict_bytes = 0;  // always zero in prefill
    uint64_t decode_kv_bytes = 0;
    uint64_t decode_predict_bytes = 0;
    bool operator==(const MtpBytes&) const = default;
  };
  struct KvMemoryUse {
    int layer = -1;
    int device_positions = 0;
    int hosted_copies = 0;
    int kv_full_precision_rows = 0;
    uint64_t pinned_bytes = 0;
    uint64_t pageable_bytes = 0;
    bool operator==(const KvMemoryUse&) const = default;
  };
  struct PleMemoryUse {
    int table = -1;
    MemoryLocation location = MemoryLocation::gpu;
    uint64_t bytes = 0;
    bool pageable = false;  // true where the table may use pageable host
    bool operator==(const PleMemoryUse&) const = default;
  };
  // Live arguments supplied to the device estimator, before planner reserves.
  // CPU sizing uses the model and layout alone, so these arguments are absent.
  struct SizingInputs {
    std::optional<uint64_t> device_free;
    std::optional<uint64_t> device_total;
    std::optional<uint64_t> free_pinned_ram_bytes;
    bool same_device_room(const SizingInputs& other) const {
      return device_free == other.device_free && device_total == other.device_total;
    }
    bool operator==(const SizingInputs&) const = default;
  };
  // Coherent machine room snapshot per epoch: free VRAM, split host budgets,
  // disk staging budget, and backend resource version.
  // Missing entries are unknown, never zero; uncapped (UINT64_MAX) never
  // counts as zero room.
  struct AvailableMemory {
    uint64_t free_vram = 0;
    bool free_vram_known = true;
    std::optional<uint64_t> pinned_host_budget;
    std::optional<uint64_t> pageable_host_budget;
    std::optional<uint64_t> total_host_budget;
    std::optional<uint64_t> disk_staging_budget;
    uint64_t resource_version = 0;
    std::optional<uint64_t> device_free_before_reserve;
    std::optional<uint64_t> device_total;
    std::optional<uint64_t> free_pinned_ram_bytes;
    SizingInputs sizing_inputs() const { return {device_free_before_reserve, device_total, free_pinned_ram_bytes}; }
    bool operator==(const AvailableMemory&) const = default;
  };
  // Disjoint target-only capacity (excludes MTP, external drafters, PLE lookup tables, vision parts).
  struct MainModelMemory {
    uint64_t device_bytes = 0;         // target weights + target runtime ONLY (excludes MTP, external drafters, PLE, vision)
    uint64_t pinned_ram_bytes = 0;    // target offloaded pinned weights ONLY (excludes MTP, external drafters, PLE, vision)
    uint64_t pageable_ram_bytes = 0;  // target offloaded pageable weights ONLY (excludes MTP, external drafters, PLE, vision)
    uint64_t cold_expert_ram_bytes = 0;  // portion of target host weights that are cold MoE experts
    // General (non-expert) target weight traffic per phase; required where
    // general host bytes > 0 (L2 validates phase, unit, and scope).
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> main_model_non_expert_prefill_pcie_traffic;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> main_model_non_expert_decode_pcie_traffic;
    bool operator==(const MainModelMemory&) const = default;
  };
  struct MtpQuote {
    uint64_t device_bytes = 0;
    uint64_t pinned_ram_bytes = 0;
    uint64_t pageable_ram_bytes = 0;
    SessionMemoryUse session;
    MtpBytes bills;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> prefill_context_pcie_traffic;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> decode_context_pcie_traffic;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> decode_predict_pcie_traffic;
    bool operator==(const MtpQuote&) const = default;
  };
  struct DrafterQuote {
    uint64_t device_bytes = 0;
    uint64_t pinned_ram_bytes = 0;
    uint64_t pageable_ram_bytes = 0;
    SessionMemoryUse session;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> prefill_pcie_traffic;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> decode_pcie_traffic;
    bool operator==(const DrafterQuote&) const = default;
  };
  struct PleQuote {
    uint64_t device_bytes = 0;
    uint64_t pinned_ram_bytes = 0;
    uint64_t pageable_ram_bytes = 0;
    uint64_t disk_bytes = 0;
    uint64_t disk_staging_device_bytes = 0;
    uint64_t disk_staging_pinned_bytes = 0;
    uint64_t disk_staging_pageable_bytes = 0;
    bool non_pageable_host = false;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> prefill_pcie_traffic;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> decode_pcie_traffic;
    std::optional<MemoryNeeded::CandidateQuote::DiskRead> prefill_disk_reads;
    std::optional<MemoryNeeded::CandidateQuote::DiskRead> decode_disk_reads;
    bool operator==(const PleQuote&) const = default;
  };
  // Vision encoder model part (weights computed with matmuls, runs at prefill
  // when an image is present). Strictly disjoint from MainModelMemory and
  // PleQuote; never folded into PLE or general weights.
  struct VisionQuote {
    uint64_t device_bytes = 0;
    uint64_t pinned_ram_bytes = 0;
    uint64_t pageable_ram_bytes = 0;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> prefill_pcie_traffic;
    bool operator==(const VisionQuote&) const = default;
  };
  // Pure observed sizing data passed from core/exec into core/plan (Section 13 purity):
  // MemoryTable NEVER holds or invokes any backend callback; core/exec queries the backend
  // and passes plain observed structs through this seam.
  struct QsaPcieTrafficCountedBy {
    MemoryNeeded::CandidateQuote::BytesCountedBy decode_counted_by =
        MemoryNeeded::CandidateQuote::BytesCountedBy::estimate;
    MemoryNeeded::CandidateQuote::BytesCountedBy prefill_counted_by =
        MemoryNeeded::CandidateQuote::BytesCountedBy::estimate;
    std::string decode_scope;
    std::string prefill_scope;
    bool operator==(const QsaPcieTrafficCountedBy&) const = default;
  };
  struct ObservedCandidateSizing {
    QuoteRequest request;
    std::optional<MainModelMemory> main_model_memory;
    std::optional<std::vector<MemoryEntry>> dense_host_cells;
    std::optional<uint64_t> dense_pinned_staging_bytes;
    std::optional<flyx_seq_size> seq_size;
    bool has_qsa_pcie_traffic_counted_by = false;
    std::optional<QsaPcieTrafficCountedBy> qsa_pcie_traffic_counted_by;
    std::optional<uint64_t> workspace_quote;
    std::optional<std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> move_bytes;
    std::optional<MtpQuote> mtp_quote;
    std::map<int, DrafterQuote> drafter_quotes;
    std::optional<PleQuote> ple_quote;
    std::optional<VisionQuote> vision_quote;
    // Prior candidate observations for post-open transitions (request.current_candidate_id != self):
    std::optional<MainModelMemory> prior_main_model_memory;
    std::optional<flyx_seq_size> prior_seq_size;
    std::optional<MtpQuote> prior_mtp_quote;
    std::map<int, DrafterQuote> prior_drafter_quotes;
    std::optional<PleQuote> prior_ple_quote;
    std::optional<VisionQuote> prior_vision_quote;
  };
  struct BoundSizing {
    SizingInputs inputs;
    ObservedCandidateSizing sizing;
  };
  struct ObservedSizing {
    bool has_supported_candidates = false;
    std::optional<std::vector<QuoteRequest>> supported_candidates;
    std::vector<ObservedCandidateSizing> candidates;
    std::optional<int> weight_buffer_slots;
  };
  // What the table enumerates: layer-group and expert choices, the
  // legal lcm(base, align) width grid, pass order and cold path axes, and
  // the K/V switch. Product covers pure layer-group moves, pure expert
  // moves, joint 2D moves, and single-axis degradations as ordinary
  // candidates; L3 never invents shapes or expands widths.
  struct CandidatesToQuote {
    std::vector<int> gpu_layers;
    std::vector<int> gpu_experts;
    int base_rows = 1024;
    int align_rows = 16;
    int max_rows = 1024;
    std::vector<interfaces::PrefillOrder> orders = {interfaces::PrefillOrder::pass_by_pass};
    std::vector<interfaces::ColdExpertPath> paths = {interfaces::ColdExpertPath::gpu_reads_ram};
    std::vector<int> kv_rows = {0};
    int committed_sessions = 0;
    bool pre_open = false;
    std::optional<uint64_t> return_bytes;
    std::optional<std::string> borrow_target;
    std::vector<int> demoted_drafters;  // external drafters to skip (demoted under pressure)
    std::vector<LayerResidency> layer_residency;      // optional per-layer R0 residency
    std::vector<int32_t> device_positions_per_cache;  // optional ABI 90 per-KV-cache device positions
    std::vector<int32_t> copy_host_per_cache;         // optional ABI 90 per-KV-cache host copy flags
    bool operator==(const CandidatesToQuote&) const = default;
  };

  explicit MemoryTable(ObservedSizing observed = {}, std::vector<MemoryEntry> entries = {},
                       MemorySizeCalculator shape = {}, std::vector<int> demoted = {},
                       bool shadow_only = false)
      : memory_table_id_(next_memory_table_id()),
        shadow_only_(shadow_only),
        observed_(std::move(observed)),
        entries_(std::move(entries)),
        shape_(std::move(shape)),
        demoted_(std::move(demoted)) {}
  MemoryTable(const MemoryTable&) = delete;
  MemoryTable& operator=(const MemoryTable&) = delete;
  MemoryTable(MemoryTable&&) = default;
  MemoryTable& operator=(MemoryTable&&) = default;
  static std::vector<int> legal_widths(int base_rows, int align_rows, int max_rows);
  static std::vector<QuoteRequest> make_quote_requests(const CandidatesToQuote& opts,
                                                       const flyx_seq_layout& base_layout);
  std::optional<MemoryNeeded> memory_needed(
      const QuoteRequest& req,
      const std::optional<AvailableMemory>& live_snapshot,
      std::string* refuse_reason = nullptr,
      const std::optional<AvailableMemory>* post_quote_snapshot = nullptr) const;
  // Validate ONLY: barrier, issued-quote binding with caller-supplied live
  // re-verification, and the full admission peak (upload + new workspace +
  // session growth + return fence) against live budgets, plus host headroom.
  // Takes NO move callback and NO backend move handle, so by its C++ type
  // signature it CANNOT move anything: the pass-boundary pre-check entry.
  // The actual move goes through apply_plan, which re-validates fully at
  // move time (state may have changed since this pre-check).
  // Pure validation: no move or backend callbacks exist on this entry.
  bool check_plan(
      uint64_t quote_version, const std::string& quote_id,
      bool barrier_held,
      const std::optional<AvailableMemory>& snap_before,
      std::string* refuse_reason = nullptr,
      bool is_settle = false,
      std::optional<uint64_t> return_fence_override = std::nullopt,
      std::optional<uint64_t> live_device_free = std::nullopt,
      std::optional<uint64_t> live_pinned_free = std::nullopt,
      std::optional<uint64_t> live_pageable_free = std::nullopt,
      std::optional<int> override_sessions = std::nullopt,
      const std::optional<AvailableMemory>* snap_after = nullptr,
      const BoundSizing* revalidated_sizing = nullptr) const;
  std::optional<MemoryNeeded> quote_for_load(
      const CandidatesToQuote& opts,
      const flyx_seq_layout& base_layout,
      const std::optional<AvailableMemory>& live_snapshot,
      std::string* refuse_reason = nullptr,
      const std::optional<AvailableMemory>* post_quote_snapshot = nullptr) const;
  bool check_layer_ready(const MemoryNeeded::CandidateQuote& winner,
                         const std::optional<AvailableMemory>& snap,
                         const std::vector<bool>& layer_ready,
                         const std::optional<int>& buffer_slots,
                         std::string* refuse_reason) const;
  // Pure matrix inspection for L1/core/exec (no backend calls).
  const std::vector<MemoryEntry>& entries() const { return entries_; }
  int target_layer_count() const;
  // Current quote ledger epoch on this table (live, never cached by callers).
  uint64_t current_quote_version() const { return epoch_; }
  void advance_quote_version();
  std::optional<QuoteRequest> issued_request_for(const std::string& quote_id) const;
  void set_observed_sizing(ObservedSizing observed) const { observed_ = std::move(observed); }
  // Validate at move time: re-validates fully against barrier state, snapshots,
  // and admission peaks (never trusts the pass-boundary check_plan result) and
  // returns the validated CandidateQuote as pure plain data; core/exec runs the move.
  std::optional<MemoryNeeded::CandidateQuote> apply_plan(
      uint64_t quote_version, const std::string& quote_id,
      bool barrier_held,
      const std::optional<AvailableMemory>& snap_before,
      std::string* refuse_reason = nullptr,
      bool is_settle = false,
      std::optional<uint64_t> return_fence_override = std::nullopt,
      std::optional<uint64_t> live_device_free = std::nullopt,
      std::optional<uint64_t> live_pinned_free = std::nullopt,
      std::optional<uint64_t> live_pageable_free = std::nullopt,
      std::optional<int> override_sessions = std::nullopt,
      const std::optional<AvailableMemory>* snap_after = nullptr,
      const BoundSizing* revalidated_sizing = nullptr) const;
  std::optional<MemoryNeeded::CandidateQuote> admit_plan(
      uint64_t quote_version, const std::string& quote_id,
      const std::optional<AvailableMemory>& snap_before,
      std::string* refuse_reason = nullptr,
      bool is_settle = false,
      std::optional<uint64_t> return_fence_override = std::nullopt,
      std::optional<uint64_t> live_device_free = std::nullopt,
      std::optional<uint64_t> live_pinned_free = std::nullopt,
      std::optional<uint64_t> live_pageable_free = std::nullopt,
      std::optional<int> override_sessions = std::nullopt,
      bool perform_move = true,
      const std::optional<AvailableMemory>* snap_after = nullptr,
      const BoundSizing* revalidated_sizing = nullptr) const;

  enum class ApplyObservation { verified, stale_epoch, wrong_candidate, wrong_quote, unknown_room };
  static ApplyObservation verify_applied_plan(const MemoryNeeded::CandidateQuote& admitted,
                                              uint64_t observed_epoch, const std::string& candidate_id,
                                              const std::string& quote_id, const AvailableMemory& room,
                                              bool require_pinned_room = true);

 private:
  friend struct MemoryTableTestAccess;
  friend struct MemoryEntry;
  friend struct ::flyx::PlanShadowTableAccess;
  static MemoryTable make_shadow(ObservedSizing observed) {
    return MemoryTable(std::move(observed), {}, {}, {}, /*shadow_only=*/true);
  }
  void set_shadow_only(bool v) { shadow_only_ = v; }
  bool shadow_only() const { return shadow_only_; }
  uint64_t quote_version() const { return epoch_; }
  uint64_t table_id() const { return memory_table_id_; }
  std::optional<MemoryNeeded> memory_needed_many(
      const std::vector<QuoteRequest>& reqs,
      const std::optional<AvailableMemory>& live_snapshot,
      std::string* refuse_reason = nullptr,
      const std::optional<AvailableMemory>* post_quote_snapshot = nullptr) const;
  void set_entries(std::vector<MemoryEntry> entries) {
    entries_ = std::move(entries);
    advance_epoch();
    last_snapshot_.reset();
    last_active_drafters_.reset();
    issued_quotes_.clear();
    issued_requests_.clear();
    issued_demoted_.clear();
    issued_rank_history_.clear();
    issued_quotes_epoch_ = epoch_;
  }
  void set_size_calculator(MemorySizeCalculator shape) {
    shape_ = std::move(shape);
    advance_epoch();
    last_snapshot_.reset();
    last_active_drafters_.reset();
    issued_quotes_.clear();
    issued_requests_.clear();
    issued_demoted_.clear();
    issued_rank_history_.clear();
    issued_quotes_epoch_ = epoch_;
  }
  void set_demoted_drafters(std::vector<int> ids) {
    demoted_ = std::move(ids);
    advance_epoch();
    last_snapshot_.reset();
    last_active_drafters_.reset();
    issued_quotes_.clear();
    issued_requests_.clear();
    issued_demoted_.clear();
    issued_quotes_epoch_ = epoch_;
  }
  const MemorySizeCalculator& size_calculator() const { return shape_; }
  std::optional<std::string> check_saved_entries() const { return check_entries(entries_); }

  std::optional<MemoryNeeded::CandidateQuote> read_issued_quote_checked(
      uint64_t quote_version, const std::string& quote_id,
      const std::optional<AvailableMemory>& snap_before,
      const std::optional<AvailableMemory>* snap_after_in,
      AvailableMemory* snap_after_out,
      std::string* refuse_reason = nullptr,
      const ObservedCandidateSizing* revalidated_sizing = nullptr) const;
  // Full move-time validation shared by check_plan (pass-boundary pre-check)
  // and apply_plan (move): barrier, quote re-verification against caller
  // snapshots, full admission peaks, and host headroom. Returns the validated
  // quote for apply_plan's move callback.
  std::optional<MemoryNeeded::CandidateQuote> validated_plan_for_apply(
      uint64_t quote_version, const std::string& quote_id,
      bool barrier_held,
      const std::optional<AvailableMemory>& snap_before,
      const std::optional<AvailableMemory>* snap_after_in,
      bool is_settle,
      std::optional<uint64_t> return_fence_override, std::optional<uint64_t> live_device_free,
      std::optional<uint64_t> live_pinned_free, std::optional<uint64_t> live_pageable_free,
      std::optional<int> override_sessions, std::string* refuse_reason,
      const BoundSizing* revalidated_sizing) const;
  // Apply lookup: verify an issued quote against caller-supplied live snapshot state.
  std::optional<MemoryNeeded::CandidateQuote> read_issued_quote(
      uint64_t quote_version, const std::string& quote_id,
      const std::optional<AvailableMemory>& snap_before,
      std::string* refuse_reason = nullptr,
      const ObservedCandidateSizing* revalidated_sizing = nullptr) const;
  static std::optional<MainModelMemory> split_load_estimate(
      const flyx_load_estimate& est,
      uint64_t mtp_device, uint64_t mtp_pinned, uint64_t mtp_pageable,
      uint64_t active_drafter_device, uint64_t active_drafter_pinned, uint64_t active_drafter_pageable,
      uint64_t ple_device, uint64_t ple_pinned, uint64_t ple_pageable,
      uint64_t vision_device, uint64_t vision_pinned, uint64_t vision_pageable,
      std::string* refuse_reason = nullptr);
  static std::optional<std::string> check_entry(const MemoryEntry& entry);
  static std::optional<std::string> check_entries(const std::vector<MemoryEntry>& entries);
  static MtpBytes mtp_bytes(uint64_t context_bytes, uint64_t predict_bytes_per_depth, int speculative_depth);
  static bool drafter_uses_own_entries(const std::vector<MemoryEntry>& entries, std::string* reason = nullptr);
  static bool ple_fits(uint64_t bytes, bool pageable, std::optional<uint64_t> pinned_room,
                       std::optional<uint64_t> pageable_room, std::optional<uint64_t> total_room,
                       std::string* reason = nullptr);
  bool check_for_memory_changes(const std::optional<AvailableMemory>& snap,
                                std::string* refuse_reason = nullptr) const;
  bool is_current(uint64_t quote_version, const std::optional<AvailableMemory>& snap) const {
    return check_for_memory_changes(snap) && quote_version == epoch_;
  }
  bool is_current(const MemoryNeeded::CandidateQuote& presented, const std::optional<AvailableMemory>& snap) const {
    const auto authoritative = read_issued_quote(presented.quote_version, presented.quote_id, snap);
    return authoritative.has_value() && *authoritative == presented;
  }
  bool is_current(const MemoryNeeded& quote, const std::optional<AvailableMemory>& snap) const;
  std::optional<MemoryNeeded> quote_again_if_outdated(
      uint64_t quote_version, const QuoteRequest& req,
      const std::optional<AvailableMemory>& live_snapshot, std::string* refuse_reason = nullptr,
      const std::optional<AvailableMemory>* post_quote_snapshot = nullptr) const;
  std::optional<MemoryNeeded> quote_all_again_if_outdated(
      uint64_t quote_version, const std::vector<QuoteRequest>& reqs,
      const std::optional<AvailableMemory>& live_snapshot, std::string* refuse_reason = nullptr,
      const std::optional<AvailableMemory>* post_quote_snapshot = nullptr) const;
  std::optional<MemoryNeeded> quote_supported_candidates(
      const CandidatesToQuote& opts, const flyx_seq_layout& base_layout,
      const std::optional<AvailableMemory>& live_snapshot, std::string* refuse_reason = nullptr,
      const std::optional<AvailableMemory>* post_quote_snapshot = nullptr) const;
  std::optional<MemoryNeeded> quote_supported_candidates(
      const flyx_seq_layout& base_layout, const std::optional<AvailableMemory>& live_snapshot,
      std::string* refuse_reason = nullptr,
      const std::optional<AvailableMemory>* post_quote_snapshot = nullptr) const;
  static uint64_t next_memory_table_id();
  void sync_issued_quotes_epoch() const;
  bool default_model_set_matches() const;
  const ObservedCandidateSizing* find_observed_sizing(const QuoteRequest& req) const;
  std::optional<MemoryNeeded> quote_one(const QuoteRequest& req, const AvailableMemory& snapshot,
                                        const std::vector<int>& demoted, std::string* refuse_reason,
                                        const ObservedCandidateSizing* override_obs = nullptr) const;
  std::optional<MemoryNeeded> quote_batch(
      const std::vector<QuoteRequest>& reqs, const std::vector<int>& demoted,
      const std::optional<AvailableMemory>& live_snapshot,
      const std::optional<AvailableMemory>* post_quote_snapshot, std::string* refuse_reason) const;

 public:
  struct RankQuoteGeometry {
    int prompt_rows = 0;
    int reused_prefix = 0;
    int remaining_decode_tokens = 0;
    int decode_rows = 0;        // rows a decode round (1 + drafts)
    double tokens_per_round = 0;  // measured yield a round
    int cpu_threads = 1;        // CPU pool sharing parallel expert items
    std::optional<Placement> current_placement;  // L3 Placement; nullopt: unknown
    std::vector<std::pair<std::string, std::string>> stage_kernels;  // (stage_id, kernel) from backend/model
    std::optional<interfaces::ExpertRowCounts> observed_expert_rows;  // optional measured router counts
  };
  // One layer's work for an execution shape + L2 placement. Production passes
  // interfaces::Model::layer_work (the model's real per-layer descriptor);
  // tests pass models::build_layer_work with fixed LayerDims. Core never
  // includes models/: the caller injects the source.
  using LayerWorkSource =
      std::function<std::optional<interfaces::LayerWork>(const interfaces::LayerWorkInput&)>;
  // Builds the L3 CandidateQuote for an AUTHORITATIVE bill (must equal the
  // stored issued bill at this epoch, else refused) and mints its real L2
  // IssuedQuote through the checked issue() factory. The
  // issued reference is bound to the exact bill inputs through the canonical
  // quote_id (placement, K/V layout incl. pinned/pageable host class, move
  // bytes, drafters) plus the authoritative stored bill this method
  // re-reads: prefill passes carry their own scoped LayerWork, decode
  // intervals their own with the interval's rows and tokens_per_round, and
  // both PhaseQuotes carry the L2 byte bills. Prefill and decode share one
  // placement in PR 2, so prefill_to_decode stays absent; post-prefill
  // re-quotes use issue_rank_replacement_quote below, whose replacement
  // quote binds the new edge, intervals, rows, tokens, and stage bills.
  std::optional<CandidateQuote> issue_rank_quote(const MemoryNeeded::CandidateQuote& bills,
                                                 const RankQuoteGeometry& geo,
                                                 const LayerWorkSource& work,
                                                 std::string* refuse_reason = nullptr) const;
  // Post-prefill re-quote: builds the new decode phase from the new
  // authoritative bills, mints the replacement IssuedQuote bound to the new
  // decode placement's edge, intervals, rows, tokens, and PhaseQuote/stage
  // bills, and returns the updated CandidateQuote. The old quote is never
  // mutated; a stale, unissued, or mismatched reissue refuses.
  // Post-prefill lifecycle for authenticated rank replacement quotes: only a
  // quote whose prefill actually completed is recorded, keyed per live request
  // (epoch, quote_id, request_id) with an explicit non-zero request_id so
  // concurrent requests sharing one issued quote never collide on a default key,
  // and finished/replaced entries are explicitly expired so history does not
  // accumulate across epochs.
  void record_completed_prefill(const CandidateQuote& quote, uint64_t request_id) const;
  void expire_completed_prefill(uint64_t epoch, const std::string& quote_id, uint64_t request_id) const;
  size_t completed_prefill_history_size() const { return issued_rank_history_.size(); }

  std::optional<CandidateQuote> issue_rank_replacement_quote(
      const CandidateQuote& old, const MemoryNeeded::CandidateQuote& new_bills,
      const RankQuoteGeometry& geo, std::optional<PlacementChangeQuote> new_edge,
      const LayerWorkSource& work, uint64_t request_id, std::string* refuse_reason = nullptr) const;

 private:
  mutable uint64_t epoch_ = 1;  // epochs start at 1: epoch 0 is never issued (matches IssuedQuote)
  uint64_t memory_table_id_ = 0;
  bool shadow_only_ = false;
  void advance_epoch() const { ++epoch_; }
  mutable ObservedSizing observed_;
  std::vector<MemoryEntry> entries_;
  MemorySizeCalculator shape_;
  std::vector<int> demoted_;
  mutable std::optional<AvailableMemory> last_snapshot_;
  mutable std::optional<std::vector<int>> last_active_drafters_;
  mutable uint64_t issued_quotes_epoch_ = UINT64_MAX;
  mutable std::map<std::string, MemoryNeeded::CandidateQuote> issued_quotes_;
  mutable std::map<std::string, QuoteRequest> issued_requests_;
  mutable std::map<std::string, std::vector<int>> issued_demoted_;
  struct CompletedPrefillKey {
    uint64_t epoch = 0;
    std::string quote_id;
    uint64_t request_id = 0;
    bool operator<(const CompletedPrefillKey& o) const {
      if (epoch != o.epoch) return epoch < o.epoch;
      if (quote_id != o.quote_id) return quote_id < o.quote_id;
      return request_id < o.request_id;
    }
  };
  struct IssuedRankRecord {
    std::string prefill_placement_id;
    uint64_t completed_prefill_epoch = 0;
    std::string completed_prefill_quote_id;
  };
  mutable std::map<CompletedPrefillKey, IssuedRankRecord> issued_rank_history_;
};

int new_planner_max_prefill_rows(int backend_max_rows, int fit_ctx, int base_rows, int align_rows);

}  // namespace flyx::plan
