// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Candidate source (2D offload): which plans exist. Section 3 of
// docs/design/offload-plan.md: L2 enumerates a small, finite set from memory
// facts only. Section 13 seam: one small interface, exactly one
// implementation today (width grid x expert eviction x cold path x order),
// dedicated unit tests in tests/core/plan/candidate_source_test.cpp. Whole-layer
// runtime residency for dense models, CPU attention, or a new backend primitive
// would add candidates here only. Pure plain data in and out: reads only the
// table's cached authoritative bills and resource snapshot (no backend calls,
// no clocks).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/baked_state.h"
#include "core/plan/memory_table.h"
#include "core/plan/offload_plan.h"
#include "core/plan/speed_table.h"

namespace flyx::plan {

// Per-layer L2 traffic overlay bound to ONE specific QuotedCandidate (never
// merged across plans by experts_per_layer alone, and never blanket-applied
// across layers).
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
  // Optional per-layer resident expert override (for non-uniform B7 exact splits).
  std::optional<int> resident_experts;
  bool operator==(const LayerTrafficOverlay&) const = default;
};

// Independent L2 transfer term (PCIe H2D or disk read) carried straight
// from MemoryNeeded::CandidateQuote into pricing & execution authorization
// (QSA, MTP, PLE, vision, drafter, or main-model transfers not already mapped
// onto LayerTrafficOverlay).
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

// Live L2 quote reference for one residency transition edge (outward or return),
// carried through PlanTable and exposed on PickedPlan so L4 apply_plan binds
// directly to the exact quoted bills without re-deriving identities.
struct QuoteRef {
  std::string candidate_id;
  std::string quote_id;
  uint64_t quote_version = 0;  // L2 quote epoch
  bool valid() const { return !candidate_id.empty() && !quote_id.empty() && quote_version > 0; }
  bool operator==(const QuoteRef&) const = default;
};

// One quoted candidate: the plan plus ALL L2 request-bound facts threaded
// straight into PlanTable::build, price, lookup, and plan_shadow with zero
// discarded fields.
struct QuotedCandidate {
  OffloadPlan plan;
  std::string candidate_id;        // L2-issued candidate identity (matches outward_quote.candidate_id)
  std::string quote_id;            // L2-issued quote identity (matches outward_quote.quote_id)
  uint64_t quote_version = 0;      // L2 quote epoch (matches outward_quote.quote_version)
  QuoteRef outward_quote;          // exact L2 quote for baked.start_candidate_id -> candidate
  QuoteRef return_quote;           // exact L2 quote for candidate -> baked.effective_end_candidate_id()
  // Authoritative QuoteRequest that produced return_quote (carried through
  // PickedPlan so L4's post-outward return handoff can re-quote on the new epoch).
  std::optional<QuoteRequest> return_quote_request;
  // True for non-power-of-two exact fused launch widths in [1, FLYX_MAX_ROWS]
  // (e.g. 3, 5, 6, 7, 9..15) so fused_decode keeps every supported launch width
  // while single-request tables stay on the power-of-two grid + stay.
  bool fused_exact_width_only = false;
  bool is_load_candidate = false;  // initial pre-open load candidate (zero runtime move cost)
  bool fits = false;               // L2 shared admission (cold open vs loaded stay vs incremental peak + fence)
  uint64_t workspace_bytes = 0;    // workspace_bytes(w)
  uint64_t return_fence_bytes = 0; // round-trip return fence
  // Outward move: baked start_residency -> plan
  uint64_t evict_bytes = 0;        // device to host (0 where the host copy exists: the backend's answer)
  uint64_t reload_bytes = 0;       // host to device
  bool invalidates_graph = false;  // outward move invalidates captured graphs
  // Return move: plan -> baked end_residency (nullopt where unquoted)
  std::optional<uint64_t> return_evict_bytes;
  std::optional<uint64_t> return_reload_bytes;
  bool return_invalidates_graph = false;
  // Exact destination graph plan at end_residency for return graph-capture checks.
  std::optional<OffloadPlan> return_plan;
  // Per-candidate summary flags (write_kv_to_host: primary-on-host override;
  // has_host_kv_copy: separate hosted KV copy active on at least one layer)
  // and exact per-layer traffic overlays.
  bool write_kv_to_host = false;
  bool has_host_kv_copy = false;
  std::vector<LayerTrafficOverlay> layer_overlays;
  std::vector<IndependentTransferTerm> independent_transfers;
  bool operator==(const QuotedCandidate&) const = default;
};

// Candidate source seam (section 13). Today's implementation:
// - Width grid W = {1, 2, 4, ..., w_max}. w_max is the largest width whose row
//   buffers fit when every routed expert is evicted (derives from workspace
//   bytes vs free VRAM, never from a constant).
// - For each w in W, the largest fitting experts_per_layer (resident weights +
//   workspace(w) + reserved KV fit the VRAM budget). When even zero resident
//   experts do not fit, w is dropped.
// - cold_path in the paths the backend reported (the issued bills' paths);
//   order in {pass_by_pass, layer_by_layer}; own_row_buffers = (w >
//   shared_row_buffers).
// Unknown (no authoritative bills, no resource snapshot, no shared width,
// unquoted move bytes) refuses: enumerate yields no candidates and names the
// gap in refuse_reason. Borrow-target and pre-open bills are not steady-state
// unit residencies and are skipped.
class CandidateSource {
 public:
  static const char* implementation_name();  // recorded in PlanTable, printed in logs/trace

  static std::vector<QuotedCandidate> enumerate(const BakedState& baked, const MemoryTable& table,
                                               std::string* refuse_reason = nullptr);

  // Build load-time QuotedCandidates directly from MemoryTable::quote_for_load
  // output (pre-open cold admission bills, zero runtime residency moves).
  static std::vector<QuotedCandidate> enumerate_for_load(const BakedState& baked, const MemoryTable& table,
                                                        const MemoryNeeded& load_quote,
                                                        std::string* refuse_reason = nullptr);
};

}  // namespace flyx::plan
