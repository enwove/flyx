// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Compatibility bridge plus the default-path joint fit (unified planner RFC,
// sections 3.4 and 3.5): of the splits whose weights fit, the one whose
// rounds move the fewest bytes over the link at the requested context.
//
// What this file guarantees today: the default-path decision code (elastic
// fit beside the runtime, account()'s session placement, decode-round link
// bytes at the start/middle/end of the context, kJointGain/kJointTie
// selection with deterministic ties) keeps running unchanged for the old
// load path while FLYX_USE_NEW_PLANNER stays OFF. The byte-model math it
// prices with (cold experts, hosted copies, exact host positions, QSA
// arenas) is first-principles link bytes over the same mapped path, priced
// without rates in the choice. The pure shape lives in
// core/plan/memory_size_calculator.h (MemorySizeCalculator, renamed from
// JointShape); the hysteresis and selection below stay here with the
// default-path decision code.
//
// Who guarantees it after: MemorySizeCalculator is the L2 owner of the pure
// shape. This header keeps `using JointShape = MemorySizeCalculator;` as a
// temporary compatibility alias for untouched default-path callers in
// core/plan/ and core/exec/ until PR 3/4 removes those old callers, so ZERO
// existing callers break and ZERO default behavior changes.
#pragma once

#include <functional>
#include <optional>
#include <string_view>
#include <vector>

#include "core/plan/memory_size_calculator.h"

namespace flyx::plan {

// Temporary compatibility alias (source- and ABI-identical): old default-path
// callers keep naming JointShape while L2 owns MemorySizeCalculator.
using JointShape = MemorySizeCalculator;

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
// `device_positions` exact positions on the device, `hosted` copies in host memory and AUTO's switch at
// `strata_from` (kv_full_precision_rows: the context or past it means exact everywhere); returns their mean.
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

// That prior: a row's reads into the caches of a layout with `device_positions` on the device at context `ctx`.
double qsa_prior_row_bytes(const MemorySizeCalculator& shape, int device_positions, int ctx);

// The cache part of the pre-open shape and its host bill, beside the candidate's offloaded weights.
MemorySizeCalculator joint_cache_shape(const flyx_model_desc& model, const flyx_load_estimate& est, int method,
                                       int bits, bool kv_fp8, std::string_view options);
struct JointHostBill {
  uint64_t ordinary = 0, qsa = 0, copies = 0;
  uint64_t ordinary_mapped = 0;  // the part of ordinary that can reuse driver-pool pages
};
JointHostBill joint_host_bill(const MemorySizeCalculator& shape, const flyx_load_estimate& est, int ctx,
                              const JointCandidate& candidate);

}  // namespace flyx::plan
