// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/apply_candidate.h"

#include <algorithm>

namespace flyx::plan {
namespace {

uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

bool validate_request_and_backend(const ApplyRequest& req, const ApplyBackend& backend, bool allow_borrow,
                                  MemoryNeeded::CandidateQuote* resolved_quote, std::string* reason) {
  auto fail = [&](const std::string& msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (!req.reservation.valid) return fail("invalid MemoryReservation: admission credential not valid");
  if (req.reservation.candidate_id.empty())
    return fail("unbound MemoryReservation: no quoted candidate_id");
  if (req.reservation.quote_id.empty()) return fail("unbound MemoryReservation: missing quote_id");
  if (!backend.resolve_quote)
    return fail("no backend L2 resolve_quote entry: refusing without authoritative L2 bill lookup");
  if (!backend.verify_old || !backend.verify_new)
    return fail("no backend verifiers: refusing without verify_old and verify_new");
  if (!backend.snapshot) return fail("no backend authoritative snapshot: refusing without snapshot readback");
  if (!backend.barrier_held)
    return fail("no backend barrier_held callback: refusing without explicit sole-request barrier");
  std::string resolve_err;
  const auto resolved = backend.resolve_quote(req.reservation.quote_epoch, req.reservation.quote_id, &resolve_err);
  if (!resolved) {
    return fail(resolve_err.empty()
                    ? "unknown or stale quote reference: L2 could not resolve (quote_epoch, quote_id)"
                    : resolve_err);
  }
  const auto& q = *resolved;
  if (q.candidate_id.empty()) return fail("unbound quote: no quoted candidate_id");
  if (q.quote_id.empty()) return fail("unbound quote: missing immutable quote_id");
  if (q.quote_id != q.canonical_quote_id())
    return fail("inconsistent or mutated quote_id: does not match quote placement and capacity scope");
  if (q.epoch != req.reservation.quote_epoch) return fail("reservation quote_epoch != quote epoch");
  if (q.quote_id != req.reservation.quote_id)
    return fail("reservation quote_id '" + req.reservation.quote_id + "' != quote '" + q.quote_id + "'");
  if (q.candidate_id != req.reservation.candidate_id)
    return fail("reservation candidate_id '" + req.reservation.candidate_id + "' != quote '" + q.candidate_id + "'");
  if (req.desired.candidate_id != q.candidate_id)
    return fail("desired candidate_id '" + req.desired.candidate_id + "' != quote '" + q.candidate_id + "'");
  if (q.pre_open != req.reservation.pre_open)
    return fail("pre-open mismatch between quote and reservation");
  if (!allow_borrow && q.borrow_target.has_value())
    return fail("borrowing is not supported in PR 2 (deferred to PR 3 Track D): candidate carries borrow_target");
  if (req.quote.has_value() && *req.quote != q)
    return fail("caller-supplied quote differs from L2 issued bill: tampered or stale bill refused");
  if (resolved_quote) *resolved_quote = q;
  return true;
}

bool source_matches_snapshot(const MemoryNeeded::CandidateQuote& q, const ApplyBackend::Snapshot& before,
                             std::string* reason) {
  auto fail = [&](const std::string& msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (before.candidate.present && before.candidate.candidate_id.empty())
    return fail("backend pre-move snapshot reports present candidate with empty candidate_id");
  if (q.source_candidate_id.has_value() && q.source_candidate_id->empty())
    return fail("invalid quote source_candidate_id: empty string");
  const std::optional<std::string> actual_source =
      before.candidate.present ? std::optional<std::string>(before.candidate.candidate_id) : std::nullopt;
  if (q.source_candidate_id != actual_source) {
    return fail("quoted source placement '" + q.source_candidate_id.value_or("<none>") +
                "' != authoritative backend source '" + actual_source.value_or("<none>") + "'");
  }
  return true;
}

void publish_from_snapshot(const ApplyBackend::Snapshot& snap, const std::string& reason, ApplyResult* out) {
  out->status = ApplyStatus::applied;
  out->reason = reason;
  out->active = snap.candidate;
  out->published_quote_id = snap.quote_id;
  out->published_epoch = snap.epoch;
  out->published_device_free = *snap.device_free;
  out->published_host_free = std::nullopt;
  out->published_host_pinned_free = *snap.host_pinned_free;
  out->published_host_pageable_free = *snap.host_pageable_free;
  out->return_reserved = false;
}

}  // namespace

ApplyResult apply_candidate(const ApplyRequest& req, const ApplyBackend& backend) {
  ApplyResult out;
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
    out.return_reserved = req.reservation.return_bytes > 0 && req.reservation.valid;
    return out;
  };

  MemoryNeeded::CandidateQuote q;
  std::string err;
  if (!validate_request_and_backend(req, backend, /*allow_borrow=*/false, &q, &err)) return rejected(err);
  if (req.reservation.pre_open && !req.move_requested)
    return rejected("pre-open reservation requires move_requested to open and publish");
  if (!req.move_requested && !req.another_request_open && req.reservation.return_bytes > 0)
    return settle_return(req, backend);

  const bool applying_path = req.move_requested || !req.another_request_open;
  if (applying_path && (!req.quiescent || !backend.barrier_held()))
    return rejected("non-quiescent apply without held sole-request barrier");

  const std::optional<ApplyBackend::Snapshot> before = backend.snapshot();
  if (!before) return rejected("backend cannot report authoritative pre-move state");
  out.active = before->candidate;
  out.published_epoch = before->epoch;
  if (applying_path && !backend.barrier_held())
    return rejected("sole-request barrier lost during pre-move snapshot: nothing moved");
  if (req.reservation.quote_epoch != before->epoch)
    return rejected("stale quote epoch: reservation at " + std::to_string(req.reservation.quote_epoch) +
                    ", backend at " + std::to_string(before->epoch) + "; L2 re-quotes");
  {
    std::string recheck_err;
    const auto rechecked =
        backend.resolve_quote(req.reservation.quote_epoch, req.reservation.quote_id, &recheck_err);
    if (!rechecked || *rechecked != q) {
      return rejected(rechecked
                          ? "L2 issued bill changed before move: nothing moved"
                          : (recheck_err.empty() ? "L2 quote became stale before move: nothing moved" : recheck_err));
    }
  }
  if (applying_path && !backend.barrier_held())
    return rejected("sole-request barrier lost during quote re-verification: nothing moved");
  if (!source_matches_snapshot(q, *before, &err)) return rejected(err);
  if (!before->device_free || !before->host_pinned_free || !before->host_pageable_free)
    return rejected("backend cannot report pre-move budgets");

  // Quote-bound admission amounts from the shared L2/L3 calculation, never caller hints.
  std::optional<MemoryNeeded::CandidateQuote::AdmissionNeed> need;
  if (req.reservation.pre_open) {
    const int required_sessions = before->committed_sessions;
    if (required_sessions < 1) return rejected("pre-open missing committed load session requirement");
    if (q.committed_sessions < required_sessions)
      return rejected("quote committed_sessions below committed load requirement");
    if (req.reservation.committed_sessions < required_sessions ||
        req.reservation.committed_sessions < q.committed_sessions)
      return rejected("reservation committed_sessions below committed load requirement");
    need = q.required_admission(&err, std::max(required_sessions, q.committed_sessions));
    if (!need) return rejected(err);
    if (req.reservation.full_context_tokens != q.max_ctx)
      return rejected("under-reserved pre-open: full_context_tokens != quote max_ctx");
    if (req.reservation.full_context_bytes < need->quoted_context_bytes)
      return rejected("under-reserved pre-open: full_context_bytes below quoted context");
    if (req.reservation.return_bytes < need->return_fence)
      return rejected("under-reserved pre-open: return_bytes below quote");
  } else {
    need = q.required_admission(&err);
    if (!need) return rejected(err);
    if (q.return_bytes.has_value() && req.reservation.return_bytes < need->return_fence)
      return rejected("insufficient return reservation: below quote return_bytes");
  }
  if (req.reservation.device_bytes < need->device_admission)
    return rejected("insufficient device reservation: admitted below quote need");
  if (req.reservation.host_pinned_bytes < need->pinned)
    return rejected("insufficient pinned reservation: admitted below quote need");
  if (req.reservation.host_pageable_bytes < need->pageable)
    return rejected("insufficient pageable reservation: admitted below quote need");
  if (req.another_request_open && !req.move_requested && req.reservation.return_bytes == 0)
    return rejected("no return space fenced: admission never spends return space");
  if (!req.move_requested && req.another_request_open) {
    out.status = ApplyStatus::return_later;
    out.reason = "lent pages stay at recorded split: another request open, return due after last close";
    out.return_reserved = true;
    return out;
  }
  if (!req.move_requested) {
    if (!before->candidate.present || before->candidate.candidate_id != req.desired.candidate_id)
      return rejected("no move requested but backend active candidate != desired");
    if (before->quote_id != q.quote_id)
      return rejected("no move requested but backend active quote_id != quote");
    if (!(*before->host_pinned_free == UINT64_MAX || req.reservation.host_pinned_bytes <= *before->host_pinned_free))
      return rejected("pinned headroom short: reservation exceeds backend");
    if (!(*before->host_pageable_free == UINT64_MAX ||
          req.reservation.host_pageable_bytes <= *before->host_pageable_free))
      return rejected("pageable headroom short: reservation exceeds backend");
    if (!backend.barrier_held())
      return rejected("sole-request barrier lost during apply: nothing moved");
    publish_from_snapshot(*before, "no move requested and no request open: placement unchanged", &out);
    return out;
  }
  if (req.reservation.pre_open) {
    if (sat_add(req.reservation.device_bytes, req.reservation.return_bytes) > *before->device_free)
      return rejected("pre-open device headroom short: admission plus return exceeds backend");
    if (!(*before->host_pinned_free == UINT64_MAX || req.reservation.host_pinned_bytes <= *before->host_pinned_free))
      return rejected("pre-open pinned headroom short");
    if (!(*before->host_pageable_free == UINT64_MAX ||
          req.reservation.host_pageable_bytes <= *before->host_pageable_free))
      return rejected("pre-open pageable headroom short");
  } else {
    if (!q.upload_bytes.has_value())
      return rejected("unknown upload_bytes: non-pre-open move requires explicit quoted upload_bytes");
    if (sat_add(*q.upload_bytes, req.reservation.return_bytes) > *before->device_free)
      return rejected("device headroom short: upload plus return exceeds backend");
    if (!(*before->host_pinned_free == UINT64_MAX || req.reservation.host_pinned_bytes <= *before->host_pinned_free))
      return rejected("pinned headroom short");
    if (!(*before->host_pageable_free == UINT64_MAX ||
          req.reservation.host_pageable_bytes <= *before->host_pageable_free))
      return rejected("pageable headroom short");
  }
  if (!backend.move) return rejected("no backend move entry: nothing moved");
  if (!backend.barrier_held()) return rejected("sole-request barrier lost before move: nothing moved");
  const int rc = backend.move();
  if (rc == 1 || rc == 2) {
    const bool intact = backend.verify_old();
    if (!intact || !backend.barrier_held())
      return isolated("backend refusal with old placement unverifiable or barrier lost: nothing committable");
    return rejected("backend retryable refusal rc=" + std::to_string(rc) + ": old placement intact");
  }
  if (rc != 0) {
    return isolated("backend move rc=" + std::to_string(rc) + ": possibly torn, nothing committable");
  }
  if (!backend.verify_new()) return isolated("torn or unverifiable move: success reported but state does not verify");
  if (!backend.barrier_held()) return isolated("sole-request barrier lost during apply: nothing committable");
  const std::optional<ApplyBackend::Snapshot> after = backend.snapshot();
  if (!backend.barrier_held())
    return isolated("sole-request barrier lost during post-move snapshot: nothing committable");
  if (!after) return isolated("post-move snapshot missing: possibly torn, nothing committable");
  if (!(after->epoch > before->epoch))
    return isolated("post-move epoch not strictly advanced: possibly torn, nothing committable");
  if (!after->candidate.present || after->candidate.candidate_id != req.desired.candidate_id)
    return isolated("post-move backend candidate mismatch: possibly torn, nothing committable");
  if (after->quote_id != q.quote_id)
    return isolated("post-move backend quote_id mismatch: possibly torn, nothing committable");
  if (!after->device_free || !after->host_pinned_free || !after->host_pageable_free)
    return isolated("post-move budget missing");
  publish_from_snapshot(*after, "moved and verified", &out);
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
    out.return_reserved = req.reservation.return_bytes > 0 && req.reservation.valid;
    return out;
  };

  MemoryNeeded::CandidateQuote q;
  std::string err;
  if (!validate_request_and_backend(req, backend, /*allow_borrow=*/true, &q, &err)) return rejected(err);
  if (req.reservation.pre_open || q.pre_open) return rejected("pre-open reservation cannot call settle_return");

  const bool settling_physically = !req.another_request_open;
  if (settling_physically && (!req.quiescent || !backend.barrier_held()))
    return rejected("non-quiescent return settlement without held sole-request barrier");

  const std::optional<ApplyBackend::Snapshot> before = backend.snapshot();
  if (!before) return rejected("backend cannot report authoritative pre-settle state");
  out.active = before->candidate;
  out.published_epoch = before->epoch;
  if (settling_physically && !backend.barrier_held())
    return rejected("sole-request barrier lost during pre-settle snapshot: nothing moved");
  if (req.reservation.quote_epoch != before->epoch)
    return rejected("stale quote epoch at settle: reservation at " + std::to_string(req.reservation.quote_epoch) +
                    ", backend at " + std::to_string(before->epoch) + "; L2 re-quotes");
  {
    std::string recheck_err;
    const auto rechecked =
        backend.resolve_quote(req.reservation.quote_epoch, req.reservation.quote_id, &recheck_err);
    if (!rechecked || *rechecked != q) {
      return rejected(rechecked ? "L2 issued bill changed before settle: nothing settled"
                                : (recheck_err.empty() ? "L2 quote became stale before settle: nothing settled"
                                                       : recheck_err));
    }
  }
  if (settling_physically && !backend.barrier_held())
    return rejected("sole-request barrier lost during quote re-verification: nothing settled");
  if (!source_matches_snapshot(q, *before, &err)) return rejected(err);
  if (!before->candidate.present) return rejected("no active placement in backend snapshot to settle return from");
  if (!before->device_free || !before->host_pinned_free || !before->host_pageable_free)
    return rejected("backend cannot report pre-settle budgets");
  if (!q.return_bytes.has_value())
    return rejected("unknown return_bytes: settle_return requires explicit quoted return_bytes");
  if (req.reservation.return_bytes == 0) return rejected("no return space fenced: nothing to settle");

  const auto need = q.required_admission(&err);
  if (!need) return rejected(err);
  if (q.return_bytes.has_value() && req.reservation.return_bytes < need->return_fence)
    return rejected("insufficient return reservation: below quote return_bytes");
  if (req.reservation.device_bytes < need->device_admission)
    return rejected("insufficient device reservation: admitted below quote need");
  if (req.reservation.host_pinned_bytes < need->pinned)
    return rejected("insufficient pinned reservation: admitted below quote need");
  if (req.reservation.host_pageable_bytes < need->pageable)
    return rejected("insufficient pageable reservation: admitted below quote need");

  if (req.another_request_open) {
    out.status = ApplyStatus::return_later;
    out.reason = "lent pages stay at recorded split: another request open, return due after last close";
    out.return_reserved = true;
    return out;
  }
  if (!q.upload_bytes.has_value())
    return rejected("unknown upload_bytes: settle_return requires explicit quoted upload_bytes");
  if (*q.upload_bytes > *before->device_free)
    return rejected("settle device headroom short: upload exceeds backend");
  if (!(*before->host_pinned_free == UINT64_MAX || req.reservation.host_pinned_bytes <= *before->host_pinned_free))
    return rejected("settle pinned headroom short");
  if (!(*before->host_pageable_free == UINT64_MAX ||
        req.reservation.host_pageable_bytes <= *before->host_pageable_free))
    return rejected("settle pageable headroom short");
  if (!backend.move) return rejected("no backend move entry: nothing settled");
  if (!backend.barrier_held()) return rejected("sole-request barrier lost before settle move: nothing settled");
  const int rc = backend.move();
  if (rc == 1 || rc == 2) {
    if (!backend.verify_old() || !backend.barrier_held())
      return isolated("settle refusal with old placement unverifiable or barrier lost");
    out.status = ApplyStatus::return_later;
    out.reason = "return still due: backend holds lent pages (rc=" + std::to_string(rc) + ")";
    out.return_reserved = true;
    return out;
  }
  if (rc != 0) return isolated("settle move rc=" + std::to_string(rc) + ": possibly torn, nothing committable");
  if (!backend.verify_new()) return isolated("torn return: restored placement does not verify");
  if (!backend.barrier_held()) return isolated("sole-request barrier lost during apply: nothing committable");
  const std::optional<ApplyBackend::Snapshot> after = backend.snapshot();
  if (!backend.barrier_held())
    return isolated("sole-request barrier lost during post-move snapshot: nothing committable");
  if (!after) return isolated("settle post-move snapshot missing: possibly torn, nothing committable");
  if (!(after->epoch > before->epoch))
    return isolated("settle epoch not strictly advanced: possibly torn, nothing committable");
  if (!after->candidate.present || after->candidate.candidate_id != req.desired.candidate_id)
    return isolated("settle backend candidate mismatch: possibly torn, nothing committable");
  if (after->quote_id != q.quote_id)
    return isolated("settle backend quote_id mismatch: possibly torn, nothing committable");
  if (!after->device_free || !after->host_pinned_free || !after->host_pageable_free)
    return isolated("settle budget missing");
  publish_from_snapshot(*after, "return settled and verified", &out);
  return out;
}

}  // namespace flyx::plan
