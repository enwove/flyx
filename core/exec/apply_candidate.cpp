// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/apply_candidate.h"

#include <algorithm>

namespace flyx::plan {
namespace {

uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

uint64_t sat_mul(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) return 0;
  return a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

bool validate_request_and_backend(const ApplyRequest& req, const ApplyBackend& backend, bool allow_borrow,
                                  std::string* reason) {
  auto fail = [&](const std::string& msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (!req.quote.has_value()) return fail("missing L2 quote: admission binds to a CandidateQuote");
  const auto& q = *req.quote;
  if (q.candidate_id.empty()) return fail("unbound quote: no quoted candidate_id");
  if (!allow_borrow && q.borrow_target.has_value())
    return fail("borrowing is not supported in PR 2 (deferred to PR 3 Track D): candidate carries borrow_target");
  if (!req.reservation.valid) return fail("invalid MemoryReservation: admission credential not valid");
  if (req.reservation.candidate_id.empty())
    return fail("unbound MemoryReservation: no quoted candidate_id");
  if (req.reservation.candidate_id != q.candidate_id)
    return fail("reservation candidate_id '" + req.reservation.candidate_id + "' != quote '" + q.candidate_id + "'");
  if (req.desired.candidate_id != q.candidate_id)
    return fail("desired candidate_id '" + req.desired.candidate_id + "' != quote '" + q.candidate_id + "'");
  if (req.reservation.quote_epoch != q.epoch) return fail("reservation quote_epoch != quote epoch");
  if (!backend.verify_old || !backend.verify_new)
    return fail("no backend verifiers: refusing without verify_old and verify_new");
  if (!backend.snapshot) return fail("no backend authoritative snapshot: refusing without snapshot readback");
  if (!backend.barrier_held)
    return fail("no backend barrier_held callback: refusing without explicit sole-request barrier");
  return true;
}

void publish_from_snapshot(const ApplyBackend::Snapshot& snap, const std::string& reason, ApplyResult* out) {
  out->status = ApplyStatus::applied;
  out->reason = reason;
  out->active = snap.candidate;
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

  std::string err;
  if (!validate_request_and_backend(req, backend, /*allow_borrow=*/false, &err)) return rejected(err);
  const auto& q = *req.quote;

  const std::optional<ApplyBackend::Snapshot> before = backend.snapshot();
  if (!before) return rejected("backend cannot report authoritative pre-move state");
  out.active = before->candidate;
  out.published_epoch = before->epoch;
  if (req.reservation.quote_epoch != before->epoch)
    return rejected("stale quote epoch: reservation at " + std::to_string(req.reservation.quote_epoch) +
                    ", backend at " + std::to_string(before->epoch) + "; L2 re-quotes");
  if (!before->device_free || !before->host_pinned_free || !before->host_pageable_free)
    return rejected("backend cannot report pre-move budgets");

  // Quote-bound admission amounts from the actual L2 quote, never caller hints.
  uint64_t need_dev = 0, need_pin = 0, need_pg = 0;
  if (req.reservation.pre_open) {
    if (!req.move_requested) return rejected("pre-open reservation requires move_requested to open and publish");
    const int required_sessions = before->committed_sessions;
    if (required_sessions < 1) return rejected("pre-open missing committed load session requirement");
    if (q.committed_sessions < required_sessions)
      return rejected("quote committed_sessions below committed load requirement");
    if (req.reservation.committed_sessions < required_sessions ||
        req.reservation.committed_sessions < q.committed_sessions)
      return rejected("reservation committed_sessions below committed load requirement");
    if (q.max_ctx <= 0) return rejected("under-reserved pre-open: quote max_ctx missing");
    if (req.reservation.full_context_tokens != q.max_ctx)
      return rejected("under-reserved pre-open: full_context_tokens != quote max_ctx");
    const uint64_t sessions = uint64_t(std::max(required_sessions, q.committed_sessions));
    const uint64_t sess_dev = sat_mul(q.session.device_bytes, sessions);
    const uint64_t sess_pin = sat_mul(q.session.host_pinned_bytes, sessions);
    const uint64_t sess_pg = sat_mul(q.session.host_pageable_bytes, sessions);
    const uint64_t quoted_ctx_bytes = sat_add(sat_add(sess_dev, sess_pin), sess_pg);
    if (quoted_ctx_bytes == 0) return rejected("under-reserved pre-open: quoted context bytes empty");
    if (req.reservation.full_context_bytes < quoted_ctx_bytes)
      return rejected("under-reserved pre-open: full_context_bytes below quoted context");
    if (!q.return_bytes.has_value() || *q.return_bytes == 0)
      return rejected("under-reserved pre-open: quote return_bytes missing");
    if (req.reservation.return_bytes < *q.return_bytes)
      return rejected("under-reserved pre-open: return_bytes below quote");
    need_dev = sat_add(sat_add(q.device_bytes, sess_dev), q.workspace_bytes);
    need_pin = sat_add(q.host_pinned_bytes, sess_pin);
    need_pg = sat_add(q.host_pageable_bytes, sess_pg);
  } else {
    need_dev = sat_add(sat_add(q.device_bytes, q.session.device_bytes), q.workspace_bytes);
    need_pin = sat_add(q.host_pinned_bytes, q.session.host_pinned_bytes);
    need_pg = sat_add(q.host_pageable_bytes, q.session.host_pageable_bytes);
    if (q.return_bytes.has_value() && req.reservation.return_bytes < *q.return_bytes)
      return rejected("insufficient return reservation: below quote return_bytes");
  }
  if (req.reservation.device_bytes < need_dev)
    return rejected("insufficient device reservation: admitted below quote need");
  if (req.reservation.host_pinned_bytes < need_pin)
    return rejected("insufficient pinned reservation: admitted below quote need");
  if (req.reservation.host_pageable_bytes < need_pg)
    return rejected("insufficient pageable reservation: admitted below quote need");
  if (req.another_request_open && !req.move_requested && req.reservation.return_bytes == 0)
    return rejected("no return space fenced: admission never spends return space");
  if (!req.move_requested && req.another_request_open) {
    out.status = ApplyStatus::return_later;
    out.reason = "lent pages stay at recorded split: another request open, return due after last close";
    out.return_reserved = true;
    return out;
  }
  if (!req.quiescent || !backend.barrier_held())
    return rejected("non-quiescent apply without held sole-request barrier");
  if (!req.move_requested) {
    if (req.reservation.return_bytes > 0 && !req.reservation.pre_open) {
      return settle_return(req, backend);
    }
    if (!before->candidate.present || before->candidate.candidate_id != req.desired.candidate_id)
      return rejected("no move requested but backend active candidate != desired");
    if (!(*before->host_pinned_free == UINT64_MAX || req.reservation.host_pinned_bytes <= *before->host_pinned_free))
      return rejected("pinned headroom short: reservation exceeds backend");
    if (!(*before->host_pageable_free == UINT64_MAX ||
          req.reservation.host_pageable_bytes <= *before->host_pageable_free))
      return rejected("pageable headroom short: reservation exceeds backend");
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
    bool dev_ok = false;
    if (q.upload_bytes) {
      dev_ok = sat_add(*q.upload_bytes, req.reservation.return_bytes) <= *before->device_free;
    } else {
      dev_ok = sat_add(req.reservation.device_bytes, req.reservation.return_bytes) <= *before->device_free;
    }
    if (!dev_ok) return rejected("device headroom short: reservation plus return exceeds backend");
    if (!(*before->host_pinned_free == UINT64_MAX || req.reservation.host_pinned_bytes <= *before->host_pinned_free))
      return rejected("pinned headroom short");
    if (!(*before->host_pageable_free == UINT64_MAX ||
          req.reservation.host_pageable_bytes <= *before->host_pageable_free))
      return rejected("pageable headroom short");
  }
  if (!backend.move) return rejected("no backend move entry: nothing moved");
  const int rc = backend.move();
  if (rc == 1 || rc == 2) {
    const bool intact = backend.verify_old();
    if (!intact) return isolated("backend refusal with old placement unverifiable: nothing committable");
    return rejected("backend retryable refusal rc=" + std::to_string(rc) + ": old placement intact");
  }
  if (rc != 0) {
    return isolated("backend move rc=" + std::to_string(rc) + ": possibly torn, nothing committable");
  }
  if (!backend.verify_new()) return isolated("torn or unverifiable move: success reported but state does not verify");
  if (!backend.barrier_held()) return isolated("sole-request barrier lost during apply: nothing committable");
  const std::optional<ApplyBackend::Snapshot> after = backend.snapshot();
  if (!after) return isolated("post-move snapshot missing: possibly torn, nothing committable");
  if (!(after->epoch > before->epoch))
    return isolated("post-move epoch not strictly advanced: possibly torn, nothing committable");
  if (!after->candidate.present || after->candidate.candidate_id != req.desired.candidate_id)
    return isolated("post-move backend candidate mismatch: possibly torn, nothing committable");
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

  std::string err;
  if (!validate_request_and_backend(req, backend, /*allow_borrow=*/true, &err)) return rejected(err);
  const auto& q = *req.quote;

  const std::optional<ApplyBackend::Snapshot> before = backend.snapshot();
  if (!before) return rejected("backend cannot report authoritative pre-settle state");
  out.active = before->candidate;
  out.published_epoch = before->epoch;
  if (req.reservation.quote_epoch != before->epoch)
    return rejected("stale quote epoch at settle: reservation at " + std::to_string(req.reservation.quote_epoch) +
                    ", backend at " + std::to_string(before->epoch) + "; L2 re-quotes");
  if (!before->device_free || !before->host_pinned_free || !before->host_pageable_free)
    return rejected("backend cannot report pre-settle budgets");
  if (req.reservation.return_bytes == 0) return rejected("no return space fenced: nothing to settle");
  if (req.reservation.pre_open) return rejected("pre-open reservation cannot call settle_return");

  const uint64_t need_dev = sat_add(sat_add(q.device_bytes, q.session.device_bytes), q.workspace_bytes);
  const uint64_t need_pin = sat_add(q.host_pinned_bytes, q.session.host_pinned_bytes);
  const uint64_t need_pg = sat_add(q.host_pageable_bytes, q.session.host_pageable_bytes);
  if (q.return_bytes.has_value() && req.reservation.return_bytes < *q.return_bytes)
    return rejected("insufficient return reservation: below quote return_bytes");
  if (req.reservation.device_bytes < need_dev)
    return rejected("insufficient device reservation: admitted below quote need");
  if (req.reservation.host_pinned_bytes < need_pin)
    return rejected("insufficient pinned reservation: admitted below quote need");
  if (req.reservation.host_pageable_bytes < need_pg)
    return rejected("insufficient pageable reservation: admitted below quote need");

  if (req.another_request_open) {
    out.status = ApplyStatus::return_later;
    out.reason = "lent pages stay at recorded split: another request open, return due after last close";
    out.return_reserved = true;
    return out;
  }
  if (!req.quiescent || !backend.barrier_held())
    return rejected("non-quiescent return settlement without held sole-request barrier");
  if (q.upload_bytes) {
    if (*q.upload_bytes > *before->device_free)
      return rejected("settle device headroom short: upload exceeds backend");
  }
  if (!(*before->host_pinned_free == UINT64_MAX || req.reservation.host_pinned_bytes <= *before->host_pinned_free))
    return rejected("settle pinned headroom short");
  if (!(*before->host_pageable_free == UINT64_MAX ||
        req.reservation.host_pageable_bytes <= *before->host_pageable_free))
    return rejected("settle pageable headroom short");
  if (!backend.move) return rejected("no backend move entry: nothing settled");
  const int rc = backend.move();
  if (rc == 1 || rc == 2) {
    if (!backend.verify_old()) return isolated("settle refusal with old placement unverifiable");
    out.status = ApplyStatus::return_later;
    out.reason = "return still due: backend holds lent pages (rc=" + std::to_string(rc) + ")";
    out.return_reserved = true;
    return out;
  }
  if (rc != 0) return isolated("settle move rc=" + std::to_string(rc) + ": possibly torn, nothing committable");
  if (!backend.verify_new()) return isolated("torn return: restored placement does not verify");
  if (!backend.barrier_held()) return isolated("sole-request barrier lost during apply: nothing committable");
  const std::optional<ApplyBackend::Snapshot> after = backend.snapshot();
  if (!after) return isolated("settle post-move snapshot missing: possibly torn, nothing committable");
  if (!(after->epoch > before->epoch))
    return isolated("settle epoch not strictly advanced: possibly torn, nothing committable");
  if (!after->candidate.present || after->candidate.candidate_id != req.desired.candidate_id)
    return isolated("settle backend candidate mismatch: possibly torn, nothing committable");
  if (!after->device_free || !after->host_pinned_free || !after->host_pageable_free)
    return isolated("settle budget missing");
  publish_from_snapshot(*after, "return settled and verified", &out);
  return out;
}

}  // namespace flyx::plan
