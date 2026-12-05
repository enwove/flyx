// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L2 byte model (2D offload): the MemoryTable's byte truth, renamed from
// JointShape on its move into L2 (docs/design/2d-offload.md section 2 names
// it MemorySizeCalculator; today JointShape in core/plan/joint_fit.h).
//
// What lives here: the pure byte-model shape (MoE visits, expert bytes,
// low-bit copies, exact K/V, QSA arenas, routing profile, tiered rows) and
// its pure byte-sizing helpers (joint_cache_shape, joint_host_bill,
// qsa_prior_row_bytes). Every rule derives from physical resources (VRAM,
// CUDA pinned cap, OS HostRoom, disk, bus bandwidth): capacity bytes and QSA
// traffic stay in separate books, never substituted, never guessed.
//
// Ownership: this header is the new L2 owner of the pure shape. Hysteresis
// and selection (kJointMinContext, kJointTie, kJointGain, joint_lengths,
// joint_bytes, joint_candidate, joint_fit, JointRequest, JointWeights,
// JointCandidate) stay in core/plan/joint_fit.h with the default-path
// decision code. core/plan/joint_fit.h keeps `using JointShape =
// MemorySizeCalculator;` as a temporary compatibility alias for untouched
// default-path callers in core/plan/ and core/exec/ until PR 3/4 removes
// those old callers.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::plan {

// What the byte model reads of the model (the plan chooser's Shape: its MoE
// visits a token and experts a visit, an expert's mean bytes, the low-bit
// copy's bytes a position and state and the full-attention states that hold
// one). Renamed from JointShape; source- and ABI-identical via the alias in
// joint_fit.h so Track A2 needs zero changes.
struct MemorySizeCalculator {
  int moe_visits = 0, topk = 0, experts = 0;  // experts: a layer's routed experts (E)
  double expert_bytes = 0;
  uint64_t copy_bytes = 0;  // one state's low-bit copy, a position (0: no copy, --kv-method exact)
  int states = 0;           // full-attention states with a copy
  uint64_t kv_bytes = 0;    // the exact target K/V a position on the device, every full-attention state
  int capacity_padding = 2 * FLYX_MAX_ROWS;  // speculative positions known before the open
  int qsa_states = 0;       // QSA layers (full-attention states with an indexer)
  int qsa_keep = 0;         // groups a QSA row keeps (budget / group)
  int qsa_group = 0;        // positions per QSA group
  uint64_t qsa_kv_bytes = 0;  // one QSA layer's K/V (+ FP8 scales) bytes per position
  int qsa_tile_rows = 0;      // a prompt pass's rows a host fetch serves (flyx_load_estimate; 0: one a row)
  enum class QsaHost { automatic, off, on };
  QsaHost qsa_host = QsaHost::automatic;
  bool qsa_stage = false;    // the opened backend stages history during wide passes
  int qsa_sink() const { return qsa_keep > 0 && qsa_group > 0 ? (qsa_keep + 1) * qsa_group : 0; }
  bool hosts_qsa(int device_positions, int ctx) const {
    return qsa_host != QsaHost::off && qsa_sink() > 0 && ctx > qsa_sink() &&
           (qsa_host == QsaHost::on || device_positions < ctx);
  }
  struct QsaArena {
    int sink = 0;
    uint64_t key_row = 0, value_row = 0, scale_row = 0, checkpoints = 0;
  };
  struct CopyRows {
    uint64_t codes = 0, scales = 0;  // one plane of a low-bit copy
  };
  std::vector<QsaArena> qsa_arenas;
  std::vector<CopyRows> copy_rows;
  // Of kv_bytes, the QSA layers' K/V and index keys: never read over the link a position at a time (the K/V a
  // layout puts in host memory comes to a device cache by selection: PlanPoint::qsa_round, the index keys stay).
  uint64_t qsa_bytes = 0;
  // Before any measurement (the load's joint fit), the QSA caches' reads as if each row's `qsa_keep` groups of
  // `qsa_group` positions were drawn at random from the context's: qsa_layers of them, qsa_group_bytes a group.
  int qsa_layers = 0;
  double qsa_group_bytes = 0;
  // The backend's routing profile (flyx_backend_api::expert_cold_routes): for each count of rows in cold_rows
  // (ascending), the distinct experts off the device that many rows route to at n experts a layer (cold_touched[i][n],
  // n = 0 .. experts, every visit's), as the placement ranks the experts; empty: uniform routing.
  std::vector<int> cold_rows;
  std::vector<std::vector<double>> cold_touched;
  std::vector<uint64_t> tiered_scale_rows;  // FP8 scale bytes per position, per plane of each tierable cache
  std::vector<size_t> tiered_rows;  // K or V bytes per position in each tierable cache
  bool pageable_kv = false;
  int pageable_heads = 0, pageable_head_dim = 0, pageable_element_bytes = 0;
  int strata_denom = 0, strata_least = 0, strata_recent = 0, strata_most = 0;

  // L2 byte-truth view (new owner, plain-English nested helpers): capacity
  // bytes a position excluding QSA index keys (capacity book, never traffic).
  // kv_full_precision_rows (new name for strata_from) selects the exact prefix;
  // positions at or past it read through the low-bit copy.
  uint64_t exact_bytes_per_position() const;
  // First-principles validation: non-negative dimensions, QSA keep/group
  // consistency, finite rates, capacity vs traffic separation. Never guesses:
  // false names the bad field in reason.
  bool valid(std::string* reason = nullptr) const;
  // Dual host bill split: pinned vs pageable ceilings stay separate (CUDA
  // host_pinned cap vs OS combined room). Mapped ordinary K/V reuses
  // driver-pool pages; the rest must fit both ceilings via HostRoom.
  struct DualBill {
    uint64_t pinned = 0;
    uint64_t pageable = 0;
    bool operator==(const DualBill&) const = default;
  };
};

// That prior: a row's reads into the caches of a layout with `device_positions` on the device at context `ctx`.
double qsa_prior_row_bytes(const MemorySizeCalculator& shape, int device_positions, int ctx);

// The cache part of the pre-open shape and its host bill, beside the candidate's offloaded weights.
MemorySizeCalculator joint_cache_shape(const flyx_model_desc& model, const flyx_load_estimate& est, int method,
                                       int bits, bool kv_fp8, std::string_view options);
struct JointCandidate;
struct JointHostBill {
  uint64_t ordinary = 0, qsa = 0, copies = 0;
  uint64_t ordinary_mapped = 0;  // the part of ordinary that can reuse driver-pool pages
};
JointHostBill joint_host_bill(const MemorySizeCalculator& shape, const flyx_load_estimate& est, int ctx,
                              const JointCandidate& candidate);

}  // namespace flyx::plan
