// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L4 apply_candidate execution entry (2D offload, sections 7 and 8).
//
// Layer map: L1 measurements -> L2 MemoryTable/MemoryNeeded -> L3 pure
// selector -> L4 this entry. Core holds admission (MemoryReservation); the
// backend holds moves and rollback; the apply_candidate return is the single
// publication point. Core publishes nothing before the physical move and the
// table update succeed. Dependencies point down only: this header includes
// rank_candidates.h for the L2 and L3 quote and identity types, never the
// reverse.
//
// What this file guarantees today: the four verifiable states (applied,
// rejected, return_later, isolated) with quote-bound admission, mandatory
// verification, atomic publication of backend-confirmed state, and physical
// return settlement before reservation release. Today's loan and return paths
// (request_plans.cpp borrow orchestration, engine.cpp probe fits) keep their
// guarantees; this entry runs only behind FLYX_USE_NEW_PLANNER and moves
// nothing on the default path. Track D guarantees the full atomic move plus
// rollback behind this same contract.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "core/plan/rank_candidates.h"

namespace flyx::plan {

// Core-held admission credential, bound to one L2 quote. The candidate_id and
// quote_epoch bind it to the MemoryNeeded candidate it reserves against; L4
// rejects where either mismatches the backend's authoritative epoch and
// placement. Admission never spends return space: return_bytes are fenced
// apart from device and host admission. Pre-open reservations (before the
// model opens, section 8) carry the full decode-steady-state context cap and
// the committed session count beside the fenced return space; post-open
// shadow quotes are telemetry-only, never masquerading as pre-open load
// reservations.
struct MemoryReservation {
  std::string candidate_id;         // quoted candidate this reserves against
  uint64_t quote_epoch = 0;         // the MemoryNeeded epoch this reserves against
  uint64_t device_bytes = 0;        // admitted device bytes (weights plus runtime)
  uint64_t host_pinned_bytes = 0;   // admitted pinned host bytes
  uint64_t host_pageable_bytes = 0;  // admitted pageable host bytes
  uint64_t return_bytes = 0;        // fenced return space; never spent by admission
  int committed_sessions = 0;       // pre-open: sessions committed at load
  int full_context_tokens = 0;      // pre-open: full context cap in tokens
  uint64_t full_context_bytes = 0;  // pre-open: full decode-steady-state cap in bytes
  bool pre_open = false;  // true: pre-open load reservation; false: post-open in-place move
  bool valid = false;
  bool operator==(const MemoryReservation&) const = default;
};

enum class ApplyStatus { applied, rejected, return_later, isolated };

struct ApplyResult {
  ApplyStatus status = ApplyStatus::rejected;
  std::string reason;
  ChosenCandidate active;              // backend-confirmed placement to serve on
  uint64_t published_epoch = 0;        // backend-confirmed table epoch
  uint64_t published_device_free = 0;  // backend-confirmed post-move device budget
  std::optional<uint64_t> published_host_free;  // legacy host budget where reported
  std::optional<uint64_t> published_host_pinned_free;    // backend-confirmed pinned host budget
  std::optional<uint64_t> published_host_pageable_free;  // backend-confirmed pageable host budget
  bool return_reserved = false;  // return space still fenced (return_later: true)
};

// Backend move plus verification and authoritative state hooks. The backend
// owns pages, moves, and rollback; core owns admission and publication. Return
// codes follow the ABI: 0 moved, 1/2 retryable refusal (nothing moved),
// negative ABI error (possibly torn or unverifiable, e.g. device loss).
// Verification is mandatory: a missing verifier is a failure, never a silent
// true. Authoritative readbacks are mandatory too: core never trusts
// caller-supplied placement or epoch, reading the backend's epoch and
// placement before moving and publishing only backend-confirmed state after.
struct ApplyBackend {
  std::function<int()> move;
  // Old placement and memory state still intact after a refusal or failure.
  // Required: missing or false after a retryable refusal isolates.
  std::function<bool()> verify_old;
  // New placement verifiable after a reported success. Required: missing or
  // false after rc 0 isolates, never publishes unverified state.
  std::function<bool()> verify_new;
  // Authoritative backend state, read before moving and after. Required:
  // missing pre-move state rejects without moving; missing post-move state
  // after rc 0 isolates.
  std::function<std::optional<uint64_t>()> current_epoch;
  std::function<std::optional<ChosenCandidate>()> current_candidate;
  // Post-move budgets for atomic publication (read only after verify_new).
  // Device is required for applied; host budgets publish where reported.
  std::function<std::optional<uint64_t>()> device_free;
  std::function<std::optional<uint64_t>()> host_free;
  std::function<std::optional<uint64_t>()> host_pinned_free;
  std::function<std::optional<uint64_t>()> host_pageable_free;
};

// What L4 is asked to apply: the desired candidate, the admission credential
// for it, and the quiescence and request state section 7 needs.
// move_requested distinguishes a placement move (needs the sole-request
// barrier) from a return settlement (waits for the last close).
// current and current_epoch are caller-supplied hints only; the backend's
// authoritative readbacks decide.
struct ApplyRequest {
  ChosenCandidate current;
  ChosenCandidate desired;
  MemoryReservation reservation;
  uint64_t current_epoch = 0;  // hint only; the backend's epoch decides
  bool move_requested = false;
  bool quiescent = true;  // sole-request barrier held (no other request open on the move's scope)
  bool another_request_open = false;
};

// L4 write entry enforcing sections 7 and 8's verifiable states:
// - rejected (nothing moved): invalid or unbound MemoryReservation
//   (candidate_id empty or mismatched, stale quote_epoch against the
//   backend's authoritative epoch, under-reserved pre-open), missing
//   verifiers or authoritative state, insufficient admission, non-quiescent
//   move without the sole-request barrier, or backend retryable refusal
//   (rc 1/2) with old placement and memory verified intact.
// - applied: publishes atomically the backend-confirmed candidate, epoch,
//   and device plus pinned and pageable host budgets in one return; core
//   publishes nothing before the physical move plus table update succeed.
// - return_later: lent pages stay at the recorded split when another request
//   is open, keeping the return reservation intact until the last request
//   closes and settles physically.
// - isolated: any negative ABI error or torn or unverifiable move (nothing
//   committable; the caller fails cleanly and resets or discards the partial
//   sequence).
ApplyResult apply_candidate(const ApplyRequest& req, const ApplyBackend& backend);

// Explicit return settlement (section 7): while another_request_open holds
// (or the backend returns rc 1) this returns return_later with
// return_reserved true and the reservation unreleased. Only when the last
// request has closed and the backend physically returns the lent pages
// (rc 0) with verify_new confirming the restored placement plus backend
// confirmation of restored epoch and budgets does it return applied with
// return_reserved false. Negative ABI errors or failed verification during
// settlement isolate.
ApplyResult settle_return(const ApplyRequest& req, const ApplyBackend& backend);

}  // namespace flyx::plan
