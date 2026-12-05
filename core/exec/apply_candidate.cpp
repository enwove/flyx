// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/apply_candidate.h"

namespace flyx::plan {
namespace {

uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

uint64_t sat_mul(uint64_t a, uint64_t b) {
  if (a == 0 || b == 0) return 0;
  return a > UINT64_MAX / b ? UINT64_MAX : a * b;
}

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
  if (!req.quote.has_value()) return rejected("missing L2 quote: admission binds to a CandidateQuote");
  const auto& q = *req.quote;
  if (q.candidate_id.empty()) return rejected("unbound quote: no quoted candidate_id");
  if (!req.reservation.valid) return rejected("invalid MemoryReservation: admission credential not valid");
  if (req.reservation.candidate_id.empty())
    return rejected("unbound MemoryReservation: no quoted candidate_id");
  if (req.reservation.candidate_id != q.candidate_id)
    return rejected("reservation candidate_id '" + req.reservation.candidate_id + "' != quote '" + q.candidate_id + "'");
  if (req.desired.candidate_id != q.candidate_id)
    return rejected("desired candidate_id '" + req.desired.candidate_id + "' != quote '" + q.candidate_id + "'");
  if (req.reservation.quote_epoch != q.epoch)
    return rejected("reservation quote_epoch != quote epoch");
  if (!backend.verify_old || !backend.verify_new)
    return rejected("no backend verifiers: refusing to move without verify_old and verify_new");
  if (!backend.current_epoch || !backend.current_candidate)
    return rejected("no backend authoritative state: refusing without epoch and placement readbacks");
  if (!backend.device_free || !backend.host_pinned_free || !backend.host_pageable_free)
    return rejected("no backend budget readbacks: refusing without device and host budgets");
  const std::optional<uint64_t> backend_epoch = backend_epoch_of(backend);
  const std::optional<ChosenCandidate> backend_before = backend_candidate_of(backend);
  if (!backend_epoch || !backend_before) return rejected("backend cannot report authoritative pre-move state");
  out.active = *backend_before;
  out.published_epoch = *backend_epoch;
  if (req.reservation.quote_epoch != *backend_epoch)
    return rejected("stale quote epoch: reservation at " + std::to_string(req.reservation.quote_epoch) +
                    ", backend at " + std::to_string(*backend_epoch) + "; L2 re-quotes");
  // Quote-bound admission amounts from the actual L2 quote, never caller hints.
  uint64_t need_dev = 0, need_pin = 0, need_pg = 0;
  if (req.reservation.pre_open) {
    if (!req.move_requested) return rejected("pre-open reservation requires move_requested to open and publish");
    if (req.reservation.committed_sessions < 1)
      return rejected("under-reserved pre-open: committed_sessions >= 1 required");
    if (q.max_ctx <= 0) return rejected("under-reserved pre-open: quote max_ctx missing");
    if (req.reservation.full_context_tokens != q.max_ctx)
      return rejected("under-reserved pre-open: full_context_tokens != quote max_ctx");
    const uint64_t sessions = uint64_t(req.reservation.committed_sessions);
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
  if (req.move_requested && !req.quiescent) return rejected("non-quiescent move without sole-request barrier");
  if (!req.move_requested && req.another_request_open) {
    out.status = ApplyStatus::return_later;
    out.reason = "lent pages stay at recorded split: another request open, return due after last close";
    out.return_reserved = true;
    return out;
  }
  if (!req.move_requested) {
    if (req.reservation.return_bytes > 0 && !req.reservation.pre_open) {
      return settle_return(req, backend);
    }
    if (!backend_before->present || backend_before->candidate_id != req.desired.candidate_id)
      return rejected("no move requested but backend active candidate != desired");
    const std::optional<uint64_t> dev = backend.device_free ? backend.device_free() : std::nullopt;
    const std::optional<uint64_t> ppin = backend.host_pinned_free ? backend.host_pinned_free() : std::nullopt;
    const std::optional<uint64_t> ppg = backend.host_pageable_free ? backend.host_pageable_free() : std::nullopt;
    if (!dev || !ppin || !ppg) return rejected("backend cannot report budgets: nothing moved");
    if (!(*ppin == UINT64_MAX || req.reservation.host_pinned_bytes <= *ppin))
      return rejected("pinned headroom short: reservation exceeds backend");
    if (!(*ppg == UINT64_MAX || req.reservation.host_pageable_bytes <= *ppg))
      return rejected("pageable headroom short: reservation exceeds backend");
    out.status = ApplyStatus::applied;
    out.reason = "no move requested and no request open: placement unchanged";
    out.published_device_free = *dev;
    out.published_host_free = std::nullopt;
    out.published_host_pinned_free = *ppin;
    out.published_host_pageable_free = *ppg;
    out.return_reserved = false;
    return out;
  }
  // Mandatory pre-move budget readbacks.
  const std::optional<uint64_t> pre_dev = backend.device_free ? backend.device_free() : std::nullopt;
  const std::optional<uint64_t> pre_pinned = backend.host_pinned_free ? backend.host_pinned_free() : std::nullopt;
  const std::optional<uint64_t> pre_pageable =
      backend.host_pageable_free ? backend.host_pageable_free() : std::nullopt;
  if (!pre_dev || !pre_pinned || !pre_pageable)
    return rejected("backend cannot report pre-move budgets");
  if (req.reservation.pre_open) {
    if (sat_add(req.reservation.device_bytes, req.reservation.return_bytes) > *pre_dev)
      return rejected("pre-open device headroom short: admission plus return exceeds backend");
    if (!(*pre_pinned == UINT64_MAX || req.reservation.host_pinned_bytes <= *pre_pinned))
      return rejected("pre-open pinned headroom short");
    if (!(*pre_pageable == UINT64_MAX || req.reservation.host_pageable_bytes <= *pre_pageable))
      return rejected("pre-open pageable headroom short");
  } else {
    bool dev_ok = false;
    if (q.upload_bytes) {
      dev_ok = sat_add(*q.upload_bytes, req.reservation.return_bytes) <= *pre_dev;
    } else {
      dev_ok = sat_add(req.reservation.device_bytes, req.reservation.return_bytes) <= *pre_dev;
    }
    if (!dev_ok) return rejected("device headroom short: reservation plus return exceeds backend");
    if (!(*pre_pinned == UINT64_MAX || req.reservation.host_pinned_bytes <= *pre_pinned))
      return rejected("pinned headroom short");
    if (!(*pre_pageable == UINT64_MAX || req.reservation.host_pageable_bytes <= *pre_pageable))
      return rejected("pageable headroom short");
  }
  if (!backend.move) return rejected("no backend move entry: nothing moved");
  const int rc = backend.move();
  if (rc == 1 || rc == 2) {
    if (!backend.verify_old) return isolated("backend refusal with no verifier: nothing committable");
    const bool intact = backend.verify_old();
    if (!intact) return isolated("backend refusal with old placement unverifiable: nothing committable");
    return rejected("backend retryable refusal rc=" + std::to_string(rc) + ": old placement intact");
  }
  if (rc != 0) {
    return isolated("backend move rc=" + std::to_string(rc) + ": possibly torn, nothing committable");
  }
  if (!backend.verify_new) return isolated("no verify_new after move: nothing committable");
  if (!backend.verify_new()) return isolated("torn or unverifiable move: success reported but state does not verify");
  const std::optional<uint64_t> after_epoch = backend_epoch_of(backend);
  const std::optional<ChosenCandidate> after_candidate = backend_candidate_of(backend);
  const std::optional<uint64_t> after_dev = backend.device_free ? backend.device_free() : std::nullopt;
  const std::optional<uint64_t> after_pinned =
      backend.host_pinned_free ? backend.host_pinned_free() : std::nullopt;
  const std::optional<uint64_t> after_pageable =
      backend.host_pageable_free ? backend.host_pageable_free() : std::nullopt;
  if (!after_epoch || !(*after_epoch > *backend_epoch))
    return isolated("post-move epoch not strictly advanced: possibly torn, nothing committable");
  if (!after_candidate || !after_candidate->present || after_candidate->candidate_id != req.desired.candidate_id)
    return isolated("post-move backend candidate mismatch: possibly torn, nothing committable");
  if (!after_dev || !after_pinned || !after_pageable) return isolated("post-move budget missing");
  out.status = ApplyStatus::applied;
  out.reason = "moved and verified";
  out.active = *after_candidate;
  out.published_epoch = *after_epoch;
  out.published_device_free = *after_dev;
  out.published_host_free = std::nullopt;
  out.published_host_pinned_free = *after_pinned;
  out.published_host_pageable_free = *after_pageable;
  if (q.borrow_target.has_value() && req.reservation.return_bytes > 0) {
    out.return_reserved = true;
  } else {
    out.return_reserved = false;
  }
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
  if (!req.quote.has_value()) return rejected("missing L2 quote: admission binds to a CandidateQuote");
  const auto& q = *req.quote;
  if (q.candidate_id.empty()) return rejected("unbound quote: no quoted candidate_id");
  if (!req.reservation.valid) return rejected("invalid MemoryReservation: admission credential not valid");
  if (req.reservation.candidate_id.empty())
    return rejected("unbound MemoryReservation: no quoted candidate_id");
  if (req.reservation.candidate_id != q.candidate_id)
    return rejected("reservation candidate_id '" + req.reservation.candidate_id + "' != quote '" + q.candidate_id +
                    "'");
  if (req.desired.candidate_id != q.candidate_id)
    return rejected("desired candidate_id '" + req.desired.candidate_id + "' != quote '" + q.candidate_id + "'");
  if (req.reservation.quote_epoch != q.epoch)
    return rejected("reservation quote_epoch != quote epoch");
  if (!backend.verify_old || !backend.verify_new)
    return rejected("no backend verifiers: refusing to settle without verify_old and verify_new");
  if (!backend.current_epoch || !backend.current_candidate)
    return rejected("no backend authoritative state: refusing without epoch and placement readbacks");
  if (!backend.device_free || !backend.host_pinned_free || !backend.host_pageable_free)
    return rejected("no backend budget readbacks: refusing without device and host budgets");
  const std::optional<uint64_t> backend_epoch = backend_epoch_of(backend);
  const std::optional<ChosenCandidate> backend_before = backend_candidate_of(backend);
  if (!backend_epoch || !backend_before) return rejected("backend cannot report authoritative pre-settle state");
  out.active = *backend_before;
  out.published_epoch = *backend_epoch;
  if (req.reservation.quote_epoch != *backend_epoch)
    return rejected("stale quote epoch at settle: reservation at " + std::to_string(req.reservation.quote_epoch) +
                    ", backend at " + std::to_string(*backend_epoch) + "; L2 re-quotes");
  if (req.reservation.return_bytes == 0) return rejected("no return space fenced: nothing to settle");
  // Quote-bound admission for settlement: same needs as apply, never caller hints.
  {
    uint64_t need_dev = 0, need_pin = 0, need_pg = 0;
    if (req.reservation.pre_open) {
      if (!req.move_requested) return rejected("pre-open settlement requires move_requested");
      if (req.reservation.committed_sessions < 1)
        return rejected("under-reserved pre-open: committed_sessions >= 1 required");
      if (q.max_ctx <= 0) return rejected("under-reserved pre-open: quote max_ctx missing");
      if (req.reservation.full_context_tokens != q.max_ctx)
        return rejected("under-reserved pre-open: full_context_tokens != quote max_ctx");
      const uint64_t sessions = uint64_t(req.reservation.committed_sessions);
      const uint64_t sess_dev = sat_mul(q.session.device_bytes, sessions);
      const uint64_t sess_pin = sat_mul(q.session.host_pinned_bytes, sessions);
      const uint64_t sess_pg = sat_mul(q.session.host_pageable_bytes, sessions);
      const uint64_t quoted_ctx = sat_add(sat_add(sess_dev, sess_pin), sess_pg);
      if (quoted_ctx == 0) return rejected("under-reserved pre-open: quoted context empty");
      if (req.reservation.full_context_bytes < quoted_ctx)
        return rejected("under-reserved pre-open: full_context_bytes below quote");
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
  }
  if (req.another_request_open) {
    out.status = ApplyStatus::return_later;
    out.reason = "lent pages stay at recorded split: another request open, return due after last close";
    out.return_reserved = true;
    return out;
  }
  if (!req.quiescent)
    return rejected("non-quiescent return settlement without sole-request barrier");
  const std::optional<uint64_t> pre_dev = backend.device_free ? backend.device_free() : std::nullopt;
  const std::optional<uint64_t> pre_pinned = backend.host_pinned_free ? backend.host_pinned_free() : std::nullopt;
  const std::optional<uint64_t> pre_pageable =
      backend.host_pageable_free ? backend.host_pageable_free() : std::nullopt;
  if (!pre_dev || !pre_pinned || !pre_pageable)
    return rejected("backend cannot report pre-settle budgets");
  if (q.upload_bytes) {
    if (*q.upload_bytes > *pre_dev) return rejected("settle device headroom short: upload exceeds backend");
  }
  if (!(*pre_pinned == UINT64_MAX || req.reservation.host_pinned_bytes <= *pre_pinned))
    return rejected("settle pinned headroom short");
  if (!(*pre_pageable == UINT64_MAX || req.reservation.host_pageable_bytes <= *pre_pageable))
    return rejected("settle pageable headroom short");
  if (!backend.move) return rejected("no backend move entry: nothing settled");
  const int rc = backend.move();
  if (rc == 1 || rc == 2) {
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
  const std::optional<uint64_t> after_dev = backend.device_free ? backend.device_free() : std::nullopt;
  const std::optional<uint64_t> after_pinned =
      backend.host_pinned_free ? backend.host_pinned_free() : std::nullopt;
  const std::optional<uint64_t> after_pageable =
      backend.host_pageable_free ? backend.host_pageable_free() : std::nullopt;
  if (!after_epoch || !(*after_epoch > *backend_epoch))
    return isolated("settle epoch not strictly advanced: possibly torn, nothing committable");
  if (!after_candidate || !after_candidate->present || after_candidate->candidate_id != req.desired.candidate_id)
    return isolated("settle backend candidate mismatch: possibly torn, nothing committable");
  if (!after_dev || !after_pinned || !after_pageable) return isolated("settle budget missing");
  out.status = ApplyStatus::applied;
  out.reason = "return settled and verified";
  out.active = *after_candidate;
  out.published_epoch = *after_epoch;
  out.published_device_free = *after_dev;
  out.published_host_free = std::nullopt;
  out.published_host_pinned_free = *after_pinned;
  out.published_host_pageable_free = *after_pageable;
  out.return_reserved = false;
  return out;
}

}  // namespace flyx::plan
