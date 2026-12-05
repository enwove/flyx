// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L4 apply_candidate execution entry skeleton (2D offload, §7).
//
// Layer map: L1 measurements -> L2 MemoryTable/MemoryNeeded -> L3 pure
// selector -> L4 this entry. Core holds admission (MemoryReservation); the
// backend holds moves and rollback; the apply_candidate return is the single
// publication point. Core publishes nothing before the physical move and the
// table update succeed.
//
// What this file guarantees today: the four verifiable states (applied,
// rejected, return_later, isolated) with atomic publication on applied,
// verified-old on retryable refusal, and return-reservation conservation on
// return_later. Today's loan/return paths (request_plans.cpp borrow
// orchestration, engine.cpp probe fits) keep their guarantees; this skeleton
// runs only behind FLYX_USE_NEW_PLANNER and moves nothing on the default
// path. Track D guarantees the full atomic move + rollback behind this same
// contract.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "core/plan/rank_candidates.h"

namespace flyx::plan {

// Core-held admission credential: device bytes reserved, host
// pinned/pageable bytes reserved, return-space bytes reserved, the quote
// epoch it was admitted at, and validity. Admission never spends return
// space: return_bytes are fenced apart from device/host admission, and a
// reservation that would spend them is invalid.
struct MemoryReservation {
  uint64_t device_bytes = 0;
  uint64_t host_pinned_bytes = 0;
  uint64_t host_pageable_bytes = 0;
  uint64_t return_bytes = 0;  // fenced return space; never spent by admission
  uint64_t quote_epoch = 0;  // the MemoryNeeded epoch this reserves against
  bool valid = false;
  bool operator==(const MemoryReservation&) const = default;
};

enum class ApplyStatus { applied, rejected, return_later, isolated };

struct ApplyResult {
  ApplyStatus status = ApplyStatus::rejected;
  std::string reason;
  ChosenCandidate active;              // placement to serve on (applied: new; else: unchanged)
  uint64_t published_epoch = 0;        // table epoch published with this result
  uint64_t published_device_free = 0;  // post-move device budget (applied only)
  std::optional<uint64_t> published_host_free;  // post-move host budget where the backend reports one
  bool return_reserved = false;  // return space still fenced (return_later: true)
};

// Backend move + verification hooks. The backend owns pages, moves, and
// rollback; core owns admission and publication. Return codes follow the ABI:
// 0 moved, 1/2 retryable refusal (nothing moved), negative ABI error
// (possibly torn/unverifiable, e.g. device loss).
struct ApplyBackend {
  std::function<int()> move;
  // Old placement and memory state still intact after a refusal or failure.
  std::function<bool()> verify_old;
  // New placement verifiable after a reported success (false: torn).
  std::function<bool()> verify_new;
  // Post-move budgets for atomic publication (read only after verify_new).
  std::function<uint64_t()> device_free;
  std::function<std::optional<uint64_t>()> host_free;
};

// What L4 is asked to apply: the desired candidate, the admission credential
// for it, the current table epoch, and the quiescence / request state §7
// needs. move_requested distinguishes a placement move (needs the
// sole-request barrier) from a return settlement (waits for the last close).
struct ApplyRequest {
  ChosenCandidate current;
  ChosenCandidate desired;
  MemoryReservation reservation;
  uint64_t current_epoch = 0;
  bool move_requested = false;
  bool quiescent = true;  // sole-request barrier held (no other request open on the move's scope)
  bool another_request_open = false;
};

// L4 write entry skeleton enforcing §7's four verifiable states:
// - rejected (nothing moved): stale quote_epoch != current_epoch, invalid or
//   insufficient MemoryReservation (admission never spends return space),
//   non-quiescent move without the sole-request barrier, or backend
//   retryable refusal (rc 1/2) with old placement and memory verified intact.
// - applied: publishes atomically (new ChosenCandidate, published_epoch,
//   post-move budget in the single return; core publishes nothing before the
//   physical move + table update succeed).
// - return_later: lent pages stay at the recorded split when another request
//   is open, keeping the return reservation intact until the last request
//   closes and settles.
// - isolated: any negative ABI error or torn/unverifiable move (nothing
//   committable; the caller fails cleanly and resets/discards the partial
//   sequence).
ApplyResult apply_candidate(const ApplyRequest& req, const ApplyBackend& backend);

}  // namespace flyx::plan
