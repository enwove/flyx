// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L4 apply_candidate entry enforcing sections 7 and 8's verifiable states.
// See apply_candidate.h for the contract.
#include "core/exec/apply_candidate.h"

namespace flyx::plan {
namespace {

// Read the backend's authoritative epoch, or nullopt where it cannot report.
std::optional<uint64_t> backend_epoch_of(const ApplyBackend& backend) {
  if (!backend.current_epoch) return std::nullopt;
  return backend.current_epoch();
}

std::optional<ChosenCandidate> backend_candidate_of(const ApplyBackend& backend) {
  if (!backend.current_candidate) return std::nullopt;
  return backend.current_candidate();
}

}  // namespace

ApplyResult apply_candidate(const ApplyRequest& req, const ApplyBackend& backend) {
  ApplyResult out;
  // Never trust caller hints: leave active and epoch empty until the
  // backend's authoritative state is read. Early rejects carry empty state;
  // post-readback rejects carry authoritative state, never caller values.
  out.active = ChosenCandidate{};
  out.published_epoch = 0;
  out.return_reserved = req.reservation.return_bytes > 0 && req.reservation.valid;
  auto rejected = [&](const std::string& reason) {
    out.status = ApplyStatus::rejected;
    out.reason = reason;
    return out;
  };
  auto isolated = [&](const std::string& reason) {
    out.status = ApplyStatus::isolated;
    out.reason = reason;
    out.return_reserved = false;
    return out;
  };
  // Quote binding: the reservation belongs to exactly one L2 quote.
  if (!req.reservation.valid) return rejected("invalid MemoryReservation: admission credential not valid");
  if (req.reservation.candidate_id.empty())
    return rejected("unbound MemoryReservation: no quoted candidate_id");
  if (req.reservation.candidate_id != req.desired.candidate_id)
    return rejected("reservation candidate_id '" + req.reservation.candidate_id + "' != desired '" +
                    req.desired.candidate_id + "'");
  // Pre-open validation (section 8): a pre-open load reservation quotes and
  // fences the full context, the committed sessions, and the return space.
  if (req.reservation.pre_open) {
    if (req.reservation.committed_sessions <= 0 || req.reservation.full_context_tokens <= 0 ||
        req.reservation.full_context_bytes == 0)
      return rejected("under-reserved pre-open: full context and committed sessions required");
    if (req.reservation.return_bytes == 0)
      return rejected("under-reserved pre-open: fenced return space required");
    if (req.reservation.device_bytes < req.desired.device_bytes)
      return rejected("under-reserved pre-open: admitted device bytes below desired placement");
  }
  // Verification is mandatory: missing verifiers refuse before moving,
  // never a silent true or quiet retry.
  if (!backend.verify_old || !backend.verify_new)
    return rejected("no backend verifiers: refusing to move without verify_old and verify_new");
  if (!backend.current_epoch || !backend.current_candidate)
    return rejected("no backend authoritative state: refusing without epoch and placement readbacks");
  if (!backend.device_free) return rejected("no backend budget readback: refusing without device_free");
  // Authoritative pre-move state: core never trusts caller placement or epoch.
  const std::optional<uint64_t> backend_epoch = backend_epoch_of(backend);
  const std::optional<ChosenCandidate> backend_before = backend_candidate_of(backend);
  if (!backend_epoch || !backend_before) return rejected("backend cannot report authoritative pre-move state");
  // Populate authoritative state now so even post-readback rejects carry it.
  out.active = *backend_before;
  out.published_epoch = *backend_epoch;
  if (req.reservation.quote_epoch != *backend_epoch)
    return rejected("stale quote epoch: reservation at " + std::to_string(req.reservation.quote_epoch) +
                    ", backend at " + std::to_string(*backend_epoch) + "; L2 re-quotes");
  // Admission never spends return space: the return fence is separate from
  // device and host admission. A reservation without fenced return space
  // where another request is open cannot settle a return.
  if (req.another_request_open && !req.move_requested && req.reservation.return_bytes == 0)
    return rejected("no return space fenced: admission never spends return space");
  // Insufficient admission refuses cleanly: the device reservation must cover
  // the desired placement's bytes. Return bytes are not spendable here.
  if (req.move_requested && req.reservation.device_bytes < req.desired.device_bytes)
    return rejected("insufficient device reservation: admitted " + std::to_string(req.reservation.device_bytes) +
                    " < needed " + std::to_string(req.desired.device_bytes));
  // Non-quiescent moves need the sole-request barrier: admission waits for
  // the pass and batch boundary, and a cancelled borrow settles when the
  // last request closes. Without quiescence nothing moves.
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
    // No move and no other request: delegate fenced returns to the explicit
    // settler so physical return plus verification are mandatory before the
    // fence releases. Unfenced no-ops require the backend's active placement
    // to already match desired.
    if (req.reservation.return_bytes > 0 && !req.reservation.pre_open) {
      return settle_return(req, backend);
    }
    if (!backend_before->present || backend_before->candidate_id != req.desired.candidate_id)
      return rejected("no move requested but backend active candidate != desired");
    // Idempotent no-op publishing the backend-confirmed placement, epoch, and
    // budgets.
    const std::optional<uint64_t> dev = backend.device_free ? backend.device_free() : std::nullopt;
    if (!dev) return isolated("post-move budget missing: backend confirms no device budget");
    out.status = ApplyStatus::applied;
    out.reason = "no move requested and no request open: placement unchanged";
    out.active = *backend_before;
    out.published_epoch = *backend_epoch;
    out.published_device_free = *dev;
    if (backend.host_free) out.published_host_free = backend.host_free();
    if (backend.host_pinned_free) out.published_host_pinned_free = backend.host_pinned_free();
    if (backend.host_pageable_free) out.published_host_pageable_free = backend.host_pageable_free();
    out.return_reserved = false;
    return out;
  }
  if (!backend.move) return rejected("no backend move entry: nothing moved");
  const int rc = backend.move();
  if (rc == 1 || rc == 2) {
    // Backend retryable refusal: verify the old placement and memory state
    // are intact, then take the next candidate. Unverifiable state isolates.
    if (!backend.verify_old) return isolated("backend refusal with no verifier: nothing committable");
    const bool intact = backend.verify_old();
    if (!intact) return isolated("backend refusal with old placement unverifiable: nothing committable");
    return rejected("backend retryable refusal rc=" + std::to_string(rc) + ": old placement intact");
  }
  if (rc != 0) {
    // Any other non-zero (negative ABI errors, device loss, or unexpected
    // positive codes) may leave pages standing: unverifiable, isolate rather
    // than falling through into the success path.
    return isolated("backend move rc=" + std::to_string(rc) + ": possibly torn, nothing committable");
  }
  // Reported success still verifies: split-unknown and torn moves must never
  // publish. Missing or false verification isolates, never publishes.
  if (!backend.verify_new) return isolated("no verify_new after move: nothing committable");
  if (!backend.verify_new()) return isolated("torn or unverifiable move: success reported but state does not verify");
  // Atomic single publication of backend-confirmed candidate, epoch, and
  // budgets. Missing or mismatched post-move confirmation isolates.
  const std::optional<uint64_t> after_epoch = backend_epoch_of(backend);
  const std::optional<ChosenCandidate> after_candidate = backend_candidate_of(backend);
  if (!after_epoch || !after_candidate) return isolated("post-move backend confirmation missing");
  if (!after_candidate->present || after_candidate->candidate_id != req.desired.candidate_id)
    return isolated("post-move backend candidate mismatch: possibly torn, nothing committable");
  const std::optional<uint64_t> after_dev = backend.device_free ? backend.device_free() : std::nullopt;
  if (!after_dev) return isolated("post-move device budget missing");
  out.status = ApplyStatus::applied;
  out.reason = "moved and verified";
  out.active = *after_candidate;
  out.published_epoch = *after_epoch;
  out.published_device_free = *after_dev;
  if (backend.host_free) out.published_host_free = backend.host_free();
  if (backend.host_pinned_free) out.published_host_pinned_free = backend.host_pinned_free();
  if (backend.host_pageable_free) out.published_host_pageable_free = backend.host_pageable_free();
  out.return_reserved = false;
  return out;
}

ApplyResult settle_return(const ApplyRequest& req, const ApplyBackend& backend) {
  ApplyResult out;
  out.active = ChosenCandidate{};
  out.published_epoch = 0;
  out.return_reserved = true;
  auto rejected = [&](const std::string& reason) {
    out.status = ApplyStatus::rejected;
    out.reason = reason;
    return out;
  };
  auto isolated = [&](const std::string& reason) {
    out.status = ApplyStatus::isolated;
    out.reason = reason;
    out.return_reserved = false;
    return out;
  };
  if (!req.reservation.valid) return rejected("invalid MemoryReservation: admission credential not valid");
  if (req.reservation.candidate_id.empty())
    return rejected("unbound MemoryReservation: no quoted candidate_id");
  if (req.reservation.candidate_id != req.desired.candidate_id)
    return rejected("reservation candidate_id '" + req.reservation.candidate_id + "' != desired '" +
                    req.desired.candidate_id + "'");
  if (req.reservation.return_bytes == 0) return rejected("no return space fenced: nothing to settle");
  if (!backend.verify_old || !backend.verify_new)
    return rejected("no backend verifiers: refusing to settle without verify_old and verify_new");
  if (!backend.current_epoch || !backend.current_candidate)
    return rejected("no backend authoritative state: refusing without epoch and placement readbacks");
  if (!backend.device_free) return rejected("no backend budget readback: refusing without device_free");
  const std::optional<uint64_t> backend_epoch = backend_epoch_of(backend);
  const std::optional<ChosenCandidate> backend_before = backend_candidate_of(backend);
  if (!backend_epoch || !backend_before) return rejected("backend cannot report authoritative pre-settle state");
  out.active = *backend_before;
  out.published_epoch = *backend_epoch;
  if (req.reservation.quote_epoch != *backend_epoch)
    return rejected("stale quote epoch at settle: reservation at " + std::to_string(req.reservation.quote_epoch) +
                    ", backend at " + std::to_string(*backend_epoch) + "; L2 re-quotes");
  // While another request is open the return stays due: keep the fence.
  if (req.another_request_open) {
    out.status = ApplyStatus::return_later;
    out.reason = "lent pages stay at recorded split: another request open, return due after last close";
    out.return_reserved = true;
    out.active = *backend_before;
    out.published_epoch = *backend_epoch;
    return out;
  }
  if (!backend.move) return rejected("no backend move entry: nothing settled");
  const int rc = backend.move();
  if (rc == 1 || rc == 2) {
    // Backend still holds the pages (another request opened, or a transient
    // refusal): the return stays due with the fence intact.
    if (!backend.verify_old) return isolated("settle refusal with no verifier: nothing committable");
    if (!backend.verify_old()) return isolated("settle refusal with old placement unverifiable");
    out.status = ApplyStatus::return_later;
    out.reason = "return still due: backend holds lent pages (rc=" + std::to_string(rc) + ")";
    out.return_reserved = true;
    return out;
  }
  if (rc != 0) return isolated("settle move rc=" + std::to_string(rc) + ": possibly torn, nothing committable");
  if (!backend.verify_new()) return isolated("torn return: restored placement does not verify");
  const std::optional<uint64_t> after_epoch = backend_epoch_of(backend);
  const std::optional<ChosenCandidate> after_candidate = backend_candidate_of(backend);
  if (!after_epoch || !after_candidate) return isolated("settle confirmation missing");
  if (!after_candidate->present || after_candidate->candidate_id != req.desired.candidate_id)
    return isolated("settle backend candidate mismatch: possibly torn, nothing committable");
  const std::optional<uint64_t> after_dev = backend.device_free ? backend.device_free() : std::nullopt;
  if (!after_dev) return isolated("settle device budget missing");
  out.status = ApplyStatus::applied;
  out.reason = "return settled and verified";
  out.active = *after_candidate;
  out.published_epoch = *after_epoch;
  out.published_device_free = *after_dev;
  if (backend.host_free) out.published_host_free = backend.host_free();
  if (backend.host_pinned_free) out.published_host_pinned_free = backend.host_pinned_free();
  if (backend.host_pageable_free) out.published_host_pageable_free = backend.host_pageable_free();
  out.return_reserved = false;
  return out;
}

}  // namespace flyx::plan
