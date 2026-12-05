// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The load's joint fit of expert residency and the session's K/V (unified planner RFC, sections 3.4 and 3.5): of the
// splits whose weights fit, the one whose rounds move the fewest bytes over the link at the requested context.
//
// The elastic fit keeps as many experts on the GPU as fit beside the runtime, and the session then takes the rest:
// at a long context its low-bit copies go to host memory, and every round past the AUTO switch scans each hosted copy
// whole over PCIe (576 B a position a state: 576 MiB a copy a round at 1M).  An expert a layer less on the GPU costs
// the rounds its routed rows' cold reads.  This file weighs the two: for each candidate split it places one session
// as account() would (every copy on the GPU first, then the most exact positions; the fewest copies in host memory
// where not even the least positions fit beside every copy), and counts a decode round's link bytes at the start,
// middle and end of the context:
//   cold experts   moe_visits x (E - N) x (1 - (1 - topk / E)^R) x expert bytes  (distinct cold experts a visit,
//                  uniform routing, R rows a round: RFC 3.4's P = 1 - (1 - s)^R)
//   hosted copies  hosted x copy bytes x L, past the switch (one scan a round whatever its rows)
//   exact host     positions in [D, min(L, S)) x exact bytes a position (S at least kExactFloor, at most the device's
//                  part otherwise: #104's host bound)
// Both are bytes over the same link on the mapped path, so no rate enters the choice there; the CPU path computes its
// cold experts on the host instead, priced here at the link's bytes too (the calibrated rates are the planner's).
// The fit keeps the split with the most experts unless the least bytes are at least kJointGain fewer than its own (the
// placement is a model: a short context's margin is within its error, and a split it lowers for little gives the room to
// a wider prompt pass instead); it then keeps the most experts within kJointTie of the least.  Equal inputs give the
// same split.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::plan {

// What the joint fit reads of the model (the plan chooser's Shape: its MoE visits a token and experts a visit, an
// expert's mean bytes, the low-bit copy's bytes a position and state and the full-attention states that hold one).
struct JointShape {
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
};

// That prior: a row's reads into the caches of a layout with `device_positions` on the device at context `ctx`.
double qsa_prior_row_bytes(const JointShape& shape, int device_positions, int ctx);

struct JointRequest {
  int ctx = 0;            // the session's context
  int rows = 1;           // a decode round's rows (1 + drafts)
  uint64_t room = 0;      // the device's free memory less its reserve
  int min_positions = 0;  // the least device positions a session keeps
  int exact_floor = 0;    // positions AUTO reads exactly however few the device holds (kExactFloor)
  int max_positions = -1; // an explicit cap on device positions
  int max_device_copies = -1;  // an explicit cap on device copies
};

// One split: its weights and the minimum runtime beside them (the backend's estimate at that split).
struct JointWeights {
  uint64_t weights = 0, runtime = 0;
};

struct JointCandidate {
  int experts = 0;  // resident experts a layer
  bool fits = false;
  uint64_t room_left = 0;  // the session's device room
  int device_positions = 0, copies_gpu = 0, copies_host = 0;
  double bytes[3] = {};  // a round's link bytes at the start, middle and end of the context
  double mean_bytes = 0;
};

// The cache part of the pre-open shape and its host bill, beside the candidate's offloaded weights.
JointShape joint_cache_shape(const flyx_model_desc& model, const flyx_load_estimate& est, int method, int bits,
                             bool kv_fp8, std::string_view options);
struct JointHostBill {
  uint64_t ordinary = 0, qsa = 0, copies = 0;
  uint64_t ordinary_mapped = 0;  // the part of ordinary that can reuse driver-pool pages
};
JointHostBill joint_host_bill(const JointShape& shape, const flyx_load_estimate& est, int ctx,
                             const JointCandidate& candidate);

// Pre-request heuristics for the load-time link-byte model (docs/design/weight-offload.md, "The joint fit"):
// - kJointMinContext: shortest reference conversation length (matches the 4K minimum session tier / AUTO's exact floor).
// - kJointGain / kJointTie: dimensionless hysteresis and tie margins so noisy pre-request estimates do not give up
//   resident experts for marginal predicted savings.
// Once requests run, per-request plans (core/plan/request_plan.h) replace this static model with actual prompt/reply
// spans and online-fitted round costs (fit_rounds, SwitchPolicy).
inline constexpr int kJointMinContext = 4096;
inline constexpr double kJointTie = 0.005;  // within 0.5% of least bytes: prefer the candidate with more experts
inline constexpr double kJointGain = 0.10;  // lower experts below elastic max only for >= 10% fewer link bytes

// The three lengths a round is priced at: the start of a conversation (kJointMinContext), the middle and the end of the context.
void joint_lengths(int ctx, int lengths[3]);

// A round's link bytes at the three lengths with `experts` resident a layer and a session placed with
// `device_positions` exact positions on the device, `hosted` copies in host memory and AUTO's switch at `strata_from`
// (the context or past it: exact everywhere); returns their mean.
double joint_bytes(const JointShape& shape, const JointRequest& req, int experts, int device_positions, int hosted,
                   int strata_from, double bytes[3]);

// Where one session would sit beside `w` (account()'s rule, from the shape's bytes a position) and what its rounds move.
JointCandidate joint_candidate(const JointShape& shape, const JointRequest& req, int experts, const JointWeights& w);

// Select from already placed candidates, so the caller can check host room against each placement.
std::optional<JointCandidate> joint_fit(int low, int high,
                                       const std::function<std::optional<JointCandidate>(int)>& candidate_at,
                                       std::vector<JointCandidate>* all = nullptr);

// The split, from `low` to `high` resident experts a layer, whose rounds move the least (kJointGain, kJointTie): the
// candidates in *all when given (high first); nullopt where none fits.  `weights_at(n)` gives a split's estimate, nullopt where it has none.
std::optional<JointCandidate> joint_fit(const JointShape& shape, const JointRequest& req, int low, int high,
                                        const std::function<std::optional<JointWeights>(int)>& weights_at,
                                        std::vector<JointCandidate>* all = nullptr);

// Fraction of remaining warm-placed cold MoE traffic eliminated by raising residency from `resident_experts` to
// `cand_experts` per layer, weighted by each visited physical MoE block's `expert_prior` and round program visits
// (matching global hottest-first placement). Returns nullopt when no visited MoE block supplies a non-zero prior
// (or remaining cold prior mass is zero while cold experts remain), so callers fall back to the uniform tail ratio.
std::optional<double> prior_cold_reclaim_fraction(const flyx_model_desc& desc,
                                                  const std::vector<flyx_node>& round_program, int resident_experts,
                                                  int cand_experts);

}  // namespace flyx::plan
