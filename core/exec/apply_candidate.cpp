// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L4 apply_candidate skeleton enforcing §7's four verifiable states.
// See apply_candidate.h for the contract.
#include "core/exec/apply_candidate.h"

namespace flyx::plan {

ApplyResult apply_candidate(const ApplyRequest& req, const ApplyBackend& backend) {
  ApplyResult out;
  out.active = req.current;
  out.published_epoch = req.current_epoch;
  out.return_reserved = req.reservation.return_bytes > 0 && req.reservation.valid;
  auto rejected = [&](const std::string& reason) {
    out.status = ApplyStatus::rejected;
    out.reason = reason;
    // Rejected moves nothing: the old candidate and MemoryTable verify as
    // they were (the caller verifies; this return carries the unchanged
    // active placement). Return space stays fenced where it was reserved.
    return out;
  };
  // Stale quotes are rejected at L4 and re-quoted by L2, never patched by
  // L3: the admission token belongs to exactly one epoch.
  if (!req.reservation.valid) return rejected("invalid MemoryReservation: admission credential not valid");
  if (req.reservation.quote_epoch != req.current_epoch)
    return rejected("stale quote epoch: reservation at " + std::to_string(req.reservation.quote_epoch) +
                    ", table at " + std::to_string(req.current_epoch) + "; L2 re-quotes");
  // Admission never spends return space: the return fence is separate from
  // device/host admission. A reservation without fenced return space where
  // another request is open cannot settle a return.
  if (req.another_request_open && !req.move_requested && req.reservation.return_bytes == 0)
    return rejected("no return space fenced: admission never spends return space");
  // Insufficient admission refuses cleanly: the device/host reservation must
  // cover the desired placement's bytes (the backend's seq_size bills, never
  // a step-by-step recompute). Return bytes are not spendable here.
  if (req.move_requested && req.reservation.device_bytes < req.desired.device_bytes)
    return rejected("insufficient device reservation: admitted " + std::to_string(req.reservation.device_bytes) +
                    " < needed " + std::to_string(req.desired.device_bytes));
  // Non-quiescent moves need the sole-request barrier: admission waits for
  // the pass/batch boundary, and a cancelled borrow settles when the last
  // request closes. Without quiescence nothing moves.
  if (req.move_requested && !req.quiescent) return rejected("non-quiescent move without sole-request barrier");
  // Lent pages stay at the recorded split when another request is open: the
  // return stays due with the workspace lease retained and settles only
  // after the last request closes. Keep the return reservation intact.
  if (!req.move_requested && req.another_request_open) {
    out.status = ApplyStatus::return_later;
    out.reason = "lent pages stay at recorded split: another request open, return due after last close";
    out.return_reserved = true;
    return out;
  }
  if (!req.move_requested) {
    // No move and no other request: nothing to do (idempotent no-op).
    // Publish the unchanged placement so the caller can settle cheaply.
    out.status = ApplyStatus::applied;
    out.reason = "no move requested and no request open: placement unchanged";
    if (backend.device_free) out.published_device_free = backend.device_free();
    if (backend.host_free) out.published_host_free = backend.host_free();
    return out;
  }
  if (!backend.move) return rejected("no backend move entry: nothing moved");
  const int rc = backend.move();
  if (rc == 1 || rc == 2) {
    // Backend retryable refusal: verify the old placement and memory state
    // are intact, then take the next candidate. Transient refusals are
    // deduped per round, not learned across rounds.
    const bool intact = backend.verify_old ? backend.verify_old() : true;
    if (intact) return rejected("backend retryable refusal rc=" + std::to_string(rc) + ": old placement intact");
    out.status = ApplyStatus::isolated;
    out.reason = "backend refusal with old placement unverifiable: nothing committable";
    out.return_reserved = false;
    return out;
  }
  if (rc < 0) {
    // Any negative ABI error may leave moved pages standing (device loss is
    // one example): unverifiable, nothing committable. The caller fails
    // cleanly and resets/discards the partial sequence.
    out.status = ApplyStatus::isolated;
    out.reason = "backend ABI error rc=" + std::to_string(rc) + ": possibly torn, nothing committable";
    out.return_reserved = false;
    return out;
  }
  // Reported success still verifies: split-unknown and torn moves must never
  // publish. Verify the new placement before publishing anything.
  const bool verifiable = backend.verify_new ? backend.verify_new() : true;
  if (!verifiable) {
    out.status = ApplyStatus::isolated;
    out.reason = "torn/unverifiable move: success reported but new placement does not verify";
    out.return_reserved = false;
    return out;
  }
  // Applied: the new candidate wholly moved, leases re-based, budget
  // published together in this single return. Core publishes nothing of its
  // own before this point.
  out.status = ApplyStatus::applied;
  out.reason = "moved and verified";
  out.active = req.desired;
  out.published_epoch = req.current_epoch;
  if (backend.device_free) out.published_device_free = backend.device_free();
  if (backend.host_free) out.published_host_free = backend.host_free();
  out.return_reserved = false;
  return out;
}

}  // namespace flyx::plan
