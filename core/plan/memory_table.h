// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L2 MemoryTable contract (2D offload): the single concrete byte-truth table.
//
// Layer map: L1 SpeedTable (core/plan/speed_table.h: measured transfer rates,
// fixed costs, staged kernel/stage samples) -> L2 MemoryTable/MemoryNeeded
// (this header: the concrete byte-truth table and per-candidate byte bills)
// -> L3 LayoutGenerator/PassPricer/MoveCost/OffloadPlanner -> L4 apply_candidate
// (execution). This header defines L2's contract: the unified
// layer-by-expert representation, MTP tail rows with two-bill accounting,
// independent external-drafter sub-matrices, KV cells that are never
// borrowable, PLE lookup tables, vision model parts, and on-demand
// re-quoting, all from the same observed/backend-sourced sizing.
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
#include "core/plan/baked_state.h"
#include "core/plan/joint_fit.h"
#include "core/plan/memory_size_calculator.h"
#include "core/plan/offload_plan.h"
#include "core/plan/request_plan.h"
#include "core/plan/speed_table.h"
#include "flyx/backend_abi.h"

namespace flyx {
struct PlanShadowTableAccess;
}  // namespace flyx

namespace flyx::plan {

// FLYX_USE_NEW_PLANNER: default OFF. When unset/off the engine runs the old
// load path unchanged; when 1/true/on the load chooses placement via
// decode_layout/OffloadPlanner, and exercises execution through apply_candidate.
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
// OffloadPlan. This header uses those directly: zero duplicate enums.
// LayerResidency lives in core/plan/baked_state.h (one definition, zero copy).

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
  enum class Kind { moe_expert, whole_layer, mtp_layer, drafter_part, kv_part, ple_part, vision_part, pass_weight };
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
      // Producer-supplied lane, or unknown until a single host class is established.
      std::optional<HostMemoryClass> host_memory_class = std::nullopt;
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
    std::optional<PcieTraffic> ple_prefill_pcie_pinned_traffic;
    std::optional<PcieTraffic> ple_prefill_pcie_pageable_traffic;
    std::optional<PcieTraffic> ple_decode_pcie_traffic;
    std::optional<PcieTraffic> ple_decode_pcie_pinned_traffic;
    std::optional<PcieTraffic> ple_decode_pcie_pageable_traffic;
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
    // Per-layer byte width per position for an active separate hosted KV copy
    // (> 0 on layers with a hosted copy, 0 on layers without; empty when the
    // backend did not quote per-layer hosted copy widths). Distinct from primary
    // KV host spill!
    std::vector<double> layer_host_kv_copy_bytes_per_pos;
    int active_hosted_copies() const {
      if (kv_storage_method == FLYX_KV_READ_ALL) return 0;
      return std::max(0, std::min(kv_host_copy_mode, hosted_copies));
    }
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
    // Shared L2 VRAM admission check distinguishing cold opens (full device_admission
    // + return fence) from already-loaded stays (zero incremental delta + return fence)
    // and post-open transitions (incremental upload + new workspace + session growth
    // + return fence).
    // Whether a move out of the open model's layout into this candidate fits `room` device bytes: the move-time peaks
    // admission enforces (upload + session growth, then that + the new workspace after the bytes a loan's shrink gives
    // back). A pre-open candidate or a stay moves nothing and fits.
    bool fits_room_for_move(uint64_t room, std::string* refuse_reason = nullptr) const;
    bool fits_vram(uint64_t free_vram, std::optional<uint64_t> return_fence_override = std::nullopt,
                   std::optional<int> override_sessions = std::nullopt,
                   std::string* refuse_reason = nullptr) const;
    // Shared L2 VRAM admission check for return/settle transitions: validates
    // the non-zero return-reservation fence proof and checks the return leg's
    // own incremental peak (upload + new workspace + session growth <= free_vram)
    // WITHOUT stacking a second return fence on top of the return peak.
    bool fits_settle_vram(uint64_t free_vram, std::optional<uint64_t> return_fence_override = std::nullopt,
                          std::string* refuse_reason = nullptr) const;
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
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> prefill_pcie_pinned_traffic;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> prefill_pcie_pageable_traffic;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> decode_pcie_traffic;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> decode_pcie_pinned_traffic;
    std::optional<MemoryNeeded::CandidateQuote::PcieTraffic> decode_pcie_pageable_traffic;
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
    // Why main_model_memory is absent (the backend estimate refused this placement, or its dense cells could not be
    // priced): the load refusal names it instead of only saying a quote is missing.
    std::string main_model_memory_missing;
    std::optional<std::vector<MemoryEntry>> dense_host_cells;
    std::optional<uint64_t> dense_pinned_staging_bytes;
    std::optional<flyx_seq_size> seq_size;
    std::optional<HostMemoryClass> qsa_host_memory_class;
    // Optional per-layer hosted KV copy byte width per position (> 0 where a
    // separate hosted copy exists, 0 otherwise).
    std::optional<std::vector<double>> host_kv_copy_bytes_per_pos;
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
    std::optional<std::string> current_candidate_id;  // prior placement ID for exact outward move quotes
    std::optional<flyx_seq_layout> source_layout;     // prior session layout matching current_candidate_id
    std::vector<int> demoted_drafters;  // external drafters to skip (demoted under pressure)
    std::vector<LayerResidency> layer_residency;      // optional per-layer R0 residency
    std::vector<int32_t> device_positions_per_cache;  // optional ABI 90 per-KV-cache device positions
    std::vector<int32_t> copy_host_per_cache;         // optional ABI 90 per-KV-cache host copy flags
    bool operator==(const CandidatesToQuote&) const = default;
  };

  MemoryTable() : memory_table_id_(next_memory_table_id()) {}
  explicit MemoryTable(ObservedSizing observed, std::vector<MemoryEntry> entries = {},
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
      const std::optional<AvailableMemory>* post_quote_snapshot = nullptr,
      const ObservedCandidateSizing* override_obs = nullptr) const;
  // Authoritative L2 bills for the candidate source (section 13): the stored
  // issued bills (quote_id -> bill) this table quoted from backend facts, plus
  // the last coherent resource snapshot. Backend-free reads over cached facts;
  // no backend calls, no clocks.
  std::vector<MemoryNeeded::CandidateQuote> issued_bills() const;
  std::optional<QuoteRequest> issued_request(const std::string& quote_id) const;
  std::optional<AvailableMemory> cached_resources() const;
  std::optional<int> weight_buffer_slots() const { return observed_.weight_buffer_slots; }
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
  // The observed target aggregate already includes these weights. Record
  // their actual placement without adding another charge.
  void record_pass_weight(int block, uint64_t bytes, MemoryLocation location);
  int target_layer_count() const;
  // Current quote ledger epoch on this table (live, never cached by callers).
  uint64_t current_quote_version() const { return epoch_; }
  void advance_quote_version();
  std::optional<QuoteRequest> issued_request_for(const std::string& quote_id) const;
  const std::map<std::string, MemoryNeeded::CandidateQuote>& issued_quotes() const {
    sync_issued_quotes_epoch();
    return issued_quotes_;
  }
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
  // Per-candidate L2 move bytes plus residency_change_ms price moves.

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
};

// Per-layer L2 traffic overlay bound to ONE specific candidate quote.
struct LayerTrafficOverlay {
  int layer = 0;
  bool write_kv_to_host = false;
  bool weight_on_disk = false;
  bool weight_pageable_host = false;
  double weight_upload_bytes = 0;
  std::optional<double> weight_upload_pageable_bytes;
  std::optional<double> host_staging_bytes;
  std::optional<double> disk_read_bytes;
  bool has_host_kv_copy = false;
  double host_kv_copy_bytes_per_pos = 0;
  std::optional<int> resident_experts;
  bool operator==(const LayerTrafficOverlay&) const = default;
};

// Independent L2 transfer term (PCIe H2D or disk read) carried straight
// from MemoryNeeded::CandidateQuote into pricing & execution authorization.
struct IndependentTransferTerm {
  enum class Kind { pcie_h2d, disk_read };
  std::string name;
  Kind kind = Kind::pcie_h2d;
  std::optional<HostMemoryClass> host_memory_class = std::nullopt;
  uint64_t bytes = 0;
  MemoryNeeded::CandidateQuote::Phase phase = MemoryNeeded::CandidateQuote::Phase::prefill;
  MemoryNeeded::CandidateQuote::BytesPer unit = MemoryNeeded::CandidateQuote::BytesPer::pass;
  MemoryNeeded::CandidateQuote::BytesCountedBy counted_by =
      MemoryNeeded::CandidateQuote::BytesCountedBy::estimate;
  std::string scope;
  bool from_drafter = false;
  bool applies = false;
  bool operator==(const IndependentTransferTerm&) const = default;
};

// Live L2 quote reference for one residency transition edge (outward or return).
struct QuoteRef {
  std::string candidate_id;
  std::string quote_id;
  uint64_t quote_version = 0;
  bool valid() const { return !candidate_id.empty() && !quote_id.empty() && quote_version > 0; }
  bool operator==(const QuoteRef&) const = default;
};

// Optional L2 traffic & move-byte overlay for PassPricer / MoveCost when
// pricing a quote-backed layout.
struct PlanTrafficOverlay {
  bool is_load_candidate = false;
  bool fused_exact_width_only = false;
  uint64_t workspace_bytes = 0;
  uint64_t evict_bytes = 0;
  uint64_t reload_bytes = 0;
  bool invalidates_graph = false;
  std::optional<uint64_t> return_evict_bytes;
  std::optional<uint64_t> return_reload_bytes;
  bool return_invalidates_graph = false;
  std::optional<OffloadPlan> return_plan;
  QuoteRef outward_quote;
  QuoteRef return_quote;
  std::optional<QuoteRequest> return_quote_request;
  uint64_t return_fence_bytes = 0;
  std::vector<LayerTrafficOverlay> layer_overlays;
  std::vector<IndependentTransferTerm> independent_transfers;
  bool use_baked_move_bill = false;
  bool operator==(const PlanTrafficOverlay&) const = default;
};

}  // namespace flyx::plan
