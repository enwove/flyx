// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/apply_candidate.h"

#include <algorithm>

namespace flyx::plan {
namespace {

bool validate_request_and_backend(const ApplyRequest& req, const ApplyBackend& backend, std::string* reason) {
  auto fail = [&](const std::string& msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (!req.reservation.valid) return fail("invalid MemoryReservation: admission credential not valid");
  if (req.reservation.candidate_id.empty())
    return fail("unbound MemoryReservation: no quoted candidate_id");
  if (req.reservation.quote_id.empty()) return fail("unbound MemoryReservation: missing quote_id");
  if (!backend.memory_table)
    return fail("no backend L2 MemoryTable: refusing without authoritative L2 bill lookup");
  if (!backend.verify_old || !backend.verify_new)
    return fail("no backend verifiers: refusing without verify_old and verify_new");
  if (!backend.snapshot) return fail("no backend authoritative snapshot: refusing without snapshot readback");
  if (!backend.barrier_held)
    return fail("no backend barrier_held callback: refusing without explicit sole-request barrier");
  return true;
}

bool validate_quote_binding(const ApplyRequest& req, const MemoryNeeded::CandidateQuote& q,
                            std::string* reason) {
  auto fail = [&](const std::string& msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (q.candidate_id.empty()) return fail("unbound quote: no quoted candidate_id");
  if (q.quote_id.empty()) return fail("unbound quote: missing immutable quote_id");
  if (q.quote_id != q.make_quote_id())
    return fail("inconsistent or mutated quote_id: does not match quote placement and capacity scope");
  if (q.quote_version != req.reservation.quote_version) return fail("reservation quote_version != quote version");
  if (q.quote_id != req.reservation.quote_id)
    return fail("reservation quote_id '" + req.reservation.quote_id + "' != quote '" + q.quote_id + "'");
  if (q.candidate_id != req.reservation.candidate_id)
    return fail("reservation candidate_id '" + req.reservation.candidate_id + "' != quote '" + q.candidate_id + "'");
  if (req.desired.candidate_id != q.candidate_id)
    return fail("desired candidate_id '" + req.desired.candidate_id + "' != quote '" + q.candidate_id + "'");
  if (q.pre_open != req.reservation.pre_open)
    return fail("pre-open mismatch between quote and reservation");
  // Track D: borrowing now executes through L4. L2-issued borrow quotes
  // (borrow_target present) are admitted or refused atomically here; the old
  // PR 2 refusal ("borrowing is not supported") is deleted.
  if (q.shadow_only)
    return fail("frozen shadow quote cannot authorize apply or settle: live authority ledger required");
  if (req.quote.has_value() && *req.quote != q)
    return fail("caller-supplied quote differs from L2 issued bill: tampered or stale bill refused");
  return true;
}

// Shared deferred-return source check for apply_candidate (before return_later)
// and settle_return: the quote must name an explicit positive return fence
// from a present, non-empty prior placement matching the authoritative source.
bool validate_deferred_return_source(const MemoryNeeded::CandidateQuote& q,
                                     const ApplyBackend::Snapshot& before, std::string* reason) {
  auto fail = [&](const std::string& msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (!before.candidate.present || before.candidate.candidate_id.empty())
    return fail("deferred return has no active placement: backend reports no present candidate");
  if (!q.prior_candidate_id.has_value() || q.prior_candidate_id->empty())
    return fail("missing prior_candidate_id: deferred return needs an explicit verified prior placement");
  if (before.candidate.candidate_id != *q.prior_candidate_id)
    return fail("quoted source placement '" + *q.prior_candidate_id + "' != authoritative backend source '" +
                before.candidate.candidate_id + "'");
  if (!q.return_bytes.has_value() || *q.return_bytes == 0)
    return fail("unknown return_bytes: deferred return requires an explicit positive L2-quoted return fence");
  return true;
}

bool prior_matches_snapshot(const MemoryNeeded::CandidateQuote& q, const ApplyBackend::Snapshot& before,
                             std::string* reason) {
  auto fail = [&](const std::string& msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (before.candidate.present && before.candidate.candidate_id.empty())
    return fail("backend pre-move snapshot reports present candidate with empty candidate_id");
  if (q.prior_candidate_id.has_value() && q.prior_candidate_id->empty())
    return fail("invalid quote prior_candidate_id: empty string");
  const std::optional<std::string> actual_prior =
      before.candidate.present ? std::optional<std::string>(before.candidate.candidate_id) : std::nullopt;
  if (q.prior_candidate_id != actual_prior) {
    return fail("quoted source placement '" + q.prior_candidate_id.value_or("<none>") +
                "' != authoritative backend source '" + actual_prior.value_or("<none>") + "'");
  }
  return true;
}

bool check_host_headroom(const ApplyBackend::Snapshot& snap, uint64_t check_pinned, uint64_t pageable_bytes,
                         const char* pinned_unknown_msg, const char* pinned_short_msg,
                         const char* pageable_short_msg, std::string* refuse_reason) {
  if (check_pinned > 0) {
    if (!snap.host_pinned_free) {
      if (refuse_reason) *refuse_reason = pinned_unknown_msg;
      return false;
    }
    if (*snap.host_pinned_free != UINT64_MAX && check_pinned > *snap.host_pinned_free) {
      if (refuse_reason) *refuse_reason = pinned_short_msg;
      return false;
    }
  }
  if (*snap.host_pageable_free != UINT64_MAX && pageable_bytes > *snap.host_pageable_free) {
    if (refuse_reason) *refuse_reason = pageable_short_msg;
    return false;
  }
  return true;
}

void publish_from_snapshot(const ApplyBackend::Snapshot& snap, const std::string& reason, ApplyResult* out) {
  out->status = ApplyStatus::applied;
  out->reason = reason;
  out->active = snap.candidate;
  out->published_quote_id = snap.quote_id;
  out->published_quote_version = snap.quote_version;
  out->published_device_free = *snap.device_free;
  out->published_host_free = std::nullopt;
  out->published_host_pinned_free = snap.host_pinned_free;
  out->published_host_pageable_free = *snap.host_pageable_free;
  out->return_reserved = false;
}

ApplyResult run_apply_or_settle(const ApplyRequest& req, const ApplyBackend& backend, bool is_settle) {
  ApplyResult out;
  out.active = ChosenCandidate{};
  out.published_quote_version = 0;
  out.return_reserved = is_settle ? true : (req.reservation.return_bytes > 0 && req.reservation.valid);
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
  if (!validate_request_and_backend(req, backend, &err)) return rejected(err);
  if (is_settle && req.reservation.pre_open) return rejected("pre-open reservation cannot call settle_return");
  if (!is_settle && req.reservation.pre_open && !req.move_requested)
    return rejected("pre-open reservation requires move_requested to open and publish");
  if (!is_settle && !req.move_requested && !req.another_request_open && req.reservation.return_bytes > 0)
    return settle_return(req, backend);

  const bool applying_path = is_settle ? !req.another_request_open : (req.move_requested || !req.another_request_open);
  if (applying_path && (!req.quiescent || !backend.barrier_held())) {
    return rejected(is_settle ? "non-quiescent return settlement without held sole-request barrier"
                              : "non-quiescent apply without held sole-request barrier");
  }

  const std::optional<ApplyBackend::Snapshot> before = backend.snapshot();
  if (!before) {
    return rejected(is_settle ? "backend cannot report authoritative pre-settle state"
                              : "backend cannot report authoritative pre-move state");
  }
  out.active = before->candidate;
  out.published_quote_version = before->quote_version;
  if (req.reservation.quote_version != before->quote_version) {
    return rejected(std::string(is_settle ? "stale quote epoch at settle: reservation at "
                                          : "stale quote epoch: reservation at ") +
                    std::to_string(req.reservation.quote_version) + ", backend at " +
                    std::to_string(before->quote_version) + "; L2 re-quotes");
  }
  if (!before->device_free || !before->host_pageable_free) {
    return rejected(is_settle ? "backend cannot report pre-settle budgets"
                              : "backend cannot report pre-move budgets");
  }

  std::optional<int> override_sessions;
  if (!is_settle && req.reservation.pre_open) {
    if (before->committed_sessions < 1) return rejected("pre-open missing committed load session requirement");
    override_sessions = before->committed_sessions;
  }

  const std::function<bool()> barrier_cb =
      applying_path ? backend.barrier_held : std::function<bool()>([] { return true; });

  bool handled = false;
  std::string apply_err;
  const bool applied_ok = backend.memory_table->apply_plan(
      req.reservation.quote_version, req.reservation.quote_id, barrier_cb,
      [&](const MemoryNeeded::CandidateQuote& q, std::string* refuse_reason) -> bool {
        if (!validate_quote_binding(req, q, refuse_reason)) {
          out.active = ChosenCandidate{};
          out.published_quote_version = 0;
          return false;
        }
        if (is_settle && q.pre_open) {
          if (refuse_reason) *refuse_reason = "pre-open reservation cannot call settle_return";
          return false;
        }
        if (!prior_matches_snapshot(q, *before, refuse_reason)) return false;
        if (is_settle && !validate_deferred_return_source(q, *before, refuse_reason)) return false;
        if (is_settle && req.reservation.return_bytes == 0) {
          if (refuse_reason) *refuse_reason = "no return space fenced: nothing to settle";
          return false;
        }

        // Quote-bound admission amounts from L2, never caller hints.
        std::optional<MemoryNeeded::CandidateQuote::MemoryToReserve> need;
        if (!is_settle && req.reservation.pre_open) {
          const int required_sessions = before->committed_sessions;
          if (q.committed_sessions < required_sessions) {
            if (refuse_reason) *refuse_reason = "quote committed_sessions below committed load requirement";
            return false;
          }
          if (req.reservation.committed_sessions < required_sessions ||
              req.reservation.committed_sessions < q.committed_sessions) {
            if (refuse_reason) *refuse_reason = "reservation committed_sessions below committed load requirement";
            return false;
          }
          need = q.memory_to_reserve(refuse_reason, std::max(required_sessions, q.committed_sessions));
          if (!need) return false;
          if (req.reservation.full_context_tokens != q.max_ctx) {
            if (refuse_reason) *refuse_reason = "under-reserved pre-open: full_context_tokens != quote max_ctx";
            return false;
          }
          if (req.reservation.full_context_bytes < need->quoted_context_bytes) {
            if (refuse_reason) *refuse_reason = "under-reserved pre-open: full_context_bytes below quoted context";
            return false;
          }
          if (req.reservation.return_bytes < need->return_fence) {
            if (refuse_reason) *refuse_reason = "under-reserved pre-open: return_bytes below quote";
            return false;
          }
        } else {
          need = q.memory_to_reserve(refuse_reason);
          if (!need) return false;
          if (q.return_bytes.has_value() && req.reservation.return_bytes < need->return_fence) {
            if (refuse_reason) *refuse_reason = "insufficient return reservation: below quote return_bytes";
            return false;
          }
        }
        if (req.reservation.device_bytes < need->device_admission) {
          if (refuse_reason) *refuse_reason = "insufficient device reservation: admitted below quote need";
          return false;
        }
        if (req.reservation.pinned_ram_bytes < need->pinned) {
          if (refuse_reason) *refuse_reason = "insufficient pinned reservation: admitted below quote need";
          return false;
        }
        if (req.reservation.pageable_ram_bytes < need->pageable) {
          if (refuse_reason) *refuse_reason = "insufficient pageable reservation: admitted below quote need";
          return false;
        }
        const uint64_t extra_pinned_res =
            req.reservation.pinned_ram_bytes > need->pinned ? req.reservation.pinned_ram_bytes - need->pinned : 0;
        const uint64_t check_pinned =
            need->new_pinned > UINT64_MAX - extra_pinned_res ? UINT64_MAX : need->new_pinned + extra_pinned_res;
        const char* pinned_unknown_msg =
            is_settle ? "settle pinned headroom unknown"
                      : (req.reservation.pre_open ? "pre-open pinned headroom unknown" : "pinned headroom unknown");
        const char* pinned_short_msg =
            is_settle ? "settle pinned headroom short"
                      : (req.reservation.pre_open ? "pre-open pinned headroom short" : "pinned headroom short");
        const char* pageable_short_msg =
            is_settle ? "settle pageable headroom short"
                      : (req.reservation.pre_open ? "pre-open pageable headroom short" : "pageable headroom short");
        if (!check_host_headroom(*before, check_pinned, req.reservation.pageable_ram_bytes, pinned_unknown_msg,
                                 pinned_short_msg, pageable_short_msg, refuse_reason)) {
          return false;
        }

        if (!is_settle && req.another_request_open && !req.move_requested && req.reservation.return_bytes == 0) {
          if (refuse_reason) *refuse_reason = "no return space fenced: admission never spends return space";
          return false;
        }
        if ((is_settle && req.another_request_open) ||
            (!is_settle && !req.move_requested && req.another_request_open)) {
          if (!is_settle && !validate_deferred_return_source(q, *before, refuse_reason)) return false;
          out.status = ApplyStatus::return_later;
          out.reason = "borrowed pages stay at recorded split: another request open, return due after last close";
          out.return_reserved = true;
          handled = true;
          return true;
        }
        if (!is_settle && !req.move_requested) {
          if (!before->candidate.present || before->candidate.candidate_id != req.desired.candidate_id) {
            if (refuse_reason) *refuse_reason = "no move requested but backend active candidate != desired";
            return false;
          }
          if (before->quote_id != q.quote_id) {
            if (refuse_reason) *refuse_reason = "no move requested but backend active quote_id != quote";
            return false;
          }
          if (!backend.barrier_held()) {
            if (refuse_reason) *refuse_reason = "sole-request barrier lost during apply: nothing moved";
            return false;
          }
          publish_from_snapshot(*before, "no move requested and no request open: placement unchanged", &out);
          handled = true;
          return true;
        }

        // Coherent admission snapshot at the move: live headroom must still
        // equal the pre-move readback. Any drift refuses before move.
        {
          const std::optional<ApplyBackend::Snapshot> confirm = backend.snapshot();
          if (!backend.barrier_held()) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "sole-request barrier lost before settle move: nothing settled"
                                         : "sole-request barrier lost before move: nothing moved";
            }
            return false;
          }
          if (!confirm.has_value() || *confirm != *before) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "live headroom changed before settle: nothing settled"
                                         : "live headroom changed before move: nothing moved";
            }
            return false;
          }
        }
        if (!backend.move) {
          if (refuse_reason) {
            *refuse_reason =
                is_settle ? "no backend move entry: nothing settled" : "no backend move entry: nothing moved";
          }
          return false;
        }
        if (!backend.barrier_held()) {
          if (refuse_reason) {
            *refuse_reason = is_settle ? "sole-request barrier lost before settle move: nothing settled"
                                       : "sole-request barrier lost before move: nothing moved";
          }
          return false;
        }

        const int rc = backend.move();
        if (rc == 1 || rc == 2) {
          const bool intact = backend.verify_old();
          if (!intact || !backend.barrier_held()) {
            out = isolated(is_settle ? "settle refusal with old placement unverifiable or barrier lost"
                                     : "backend refusal with old placement unverifiable or barrier lost: nothing committable");
            handled = true;
            return true;
          }
          if (is_settle) {
            out.status = ApplyStatus::return_later;
            out.reason = "return still due: backend holds borrowed pages (rc=" + std::to_string(rc) + ")";
            out.return_reserved = true;
            handled = true;
            return true;
          }
          if (refuse_reason) {
            *refuse_reason = "backend retryable refusal rc=" + std::to_string(rc) + ": old placement intact";
          }
          return false;
        }
        if (rc != 0) {
          out = isolated(std::string(is_settle ? "settle move rc=" : "backend move rc=") + std::to_string(rc) +
                         ": possibly torn, nothing committable");
          handled = true;
          return true;
        }
        if (!backend.verify_new()) {
          out = isolated(is_settle ? "torn return: restored placement does not verify"
                                   : "torn or unverifiable move: success reported but state does not verify");
          handled = true;
          return true;
        }
        if (!backend.barrier_held()) {
          out = isolated("sole-request barrier lost during apply: nothing committable");
          handled = true;
          return true;
        }
        const std::optional<ApplyBackend::Snapshot> after = backend.snapshot();
        if (!backend.barrier_held()) {
          out = isolated("sole-request barrier lost during post-move snapshot: nothing committable");
          handled = true;
          return true;
        }
        if (!after) {
          out = isolated(is_settle ? "settle post-move snapshot missing: possibly torn, nothing committable"
                                   : "post-move snapshot missing: possibly torn, nothing committable");
          handled = true;
          return true;
        }
        if (!(after->quote_version > before->quote_version)) {
          out = isolated(is_settle ? "settle epoch not strictly advanced: possibly torn, nothing committable"
                                   : "post-move epoch not strictly advanced: possibly torn, nothing committable");
          handled = true;
          return true;
        }
        if (!after->candidate.present || after->candidate.candidate_id != req.desired.candidate_id) {
          out = isolated(is_settle ? "settle backend candidate mismatch: possibly torn, nothing committable"
                                   : "post-move backend candidate mismatch: possibly torn, nothing committable");
          handled = true;
          return true;
        }
        if (after->quote_id != q.quote_id) {
          out = isolated(is_settle ? "settle backend quote_id mismatch: possibly torn, nothing committable"
                                   : "post-move backend quote_id mismatch: possibly torn, nothing committable");
          handled = true;
          return true;
        }
        if (!after->device_free || !after->host_pageable_free ||
            (before->host_pinned_free.has_value() && !after->host_pinned_free.has_value())) {
          out = isolated(is_settle ? "settle budget missing" : "post-move budget missing");
          handled = true;
          return true;
        }
        publish_from_snapshot(*after, is_settle ? "return settled and verified" : "moved and verified", &out);
        handled = true;
        return true;
      },
      &apply_err,
      is_settle,
      req.reservation.return_bytes,
      *before->device_free,
      before->host_pinned_free,
      *before->host_pageable_free,
      override_sessions);

  if (!applied_ok) return rejected(apply_err);
  if (!handled) return rejected("apply_plan did not produce an outcome");
  return out;
}

}  // namespace

ApplyResult apply_candidate(const ApplyRequest& req, const ApplyBackend& backend) {
  return run_apply_or_settle(req, backend, /*is_settle=*/false);
}

ApplyResult settle_return(const ApplyRequest& req, const ApplyBackend& backend) {
  return run_apply_or_settle(req, backend, /*is_settle=*/true);
}

PreparedReturnApply prepare_return_apply_request(const ReturnHandoffInput& in, const ApplyBackend& backend) {
  PreparedReturnApply out;
  auto fail = [&](const std::string& msg) {
    out.ok = false;
    out.reason = msg;
    return out;
  };
  if (in.outward_result.status != ApplyStatus::applied) {
    return fail("outward apply did not succeed: no active move to return from");
  }
  if (!in.outward_result.active.present || in.outward_result.active.candidate_id.empty()) {
    return fail("outward apply reported no active candidate_id");
  }
  if (!in.planned_return_quote.valid()) {
    return fail("planned_return_quote is invalid: exact return destination required");
  }
  if (!backend.memory_table) return fail("no backend L2 MemoryTable for return re-quote");
  if (!backend.snapshot) return fail("no backend snapshot callback for return re-quote");

  const std::optional<ApplyBackend::Snapshot> snap = backend.snapshot();
  if (!snap) return fail("backend cannot report post-outward snapshot for return handoff");
  if (!snap->candidate.present || snap->candidate.candidate_id != in.outward_result.active.candidate_id) {
    return fail("backend active candidate drifted after outward apply: expected '" +
                in.outward_result.active.candidate_id + "', got '" +
                (snap->candidate.present ? snap->candidate.candidate_id : std::string("<none>")) + "'");
  }
  if (snap->quote_version != in.outward_result.published_quote_version) {
    return fail("backend quote_version drifted after outward apply: expected " +
                std::to_string(in.outward_result.published_quote_version) + ", got " +
                std::to_string(snap->quote_version));
  }
  if (!snap->device_free || !snap->host_pageable_free) {
    return fail("backend post-outward snapshot missing live memory headroom");
  }

  QuoteRequest req = in.return_quote_request;
  req.pre_open = false;
  req.current_candidate_id = snap->candidate.candidate_id;
  if (in.return_fence_bytes > 0) req.return_bytes = in.return_fence_bytes;

  std::string quote_err;
  const std::optional<MemoryNeeded> fresh = backend.memory_table->memory_needed(req, &quote_err);
  if (!fresh || fresh->candidates.empty()) {
    return fail("post-outward return re-quote failed: " +
                (quote_err.empty() ? std::string("no return bill issued") : quote_err));
  }
  const MemoryNeeded::CandidateQuote& q = fresh->candidates.front();
  if (q.candidate_id != in.planned_return_quote.candidate_id) {
    return fail("re-quoted return candidate_id '" + q.candidate_id + "' != planned return destination '" +
                in.planned_return_quote.candidate_id + "'");
  }
  if (q.quote_version != snap->quote_version) {
    return fail("re-quoted return quote_version (" + std::to_string(q.quote_version) +
                ") != backend live quote_version (" + std::to_string(snap->quote_version) + ")");
  }
  if (!q.prior_candidate_id.has_value() || *q.prior_candidate_id != snap->candidate.candidate_id) {
    return fail("re-quoted return prior_candidate_id does not bind active post-outward candidate");
  }
  std::string fit_err;
  if (!validate_deferred_return_source(q, *snap, &fit_err)) {
    return fail("post-outward return source invalid: " + fit_err);
  }
  const uint64_t fence = std::max(in.return_fence_bytes, q.return_bytes.value_or(0));
  if (!q.fits_settle_vram(*snap->device_free, fence, &fit_err)) {
    return fail("post-outward return VRAM headroom short: " + fit_err);
  }
  const auto need = q.memory_to_reserve(&fit_err);
  if (!need) return fail("post-outward return reservation invalid: " + fit_err);
  std::string host_err;
  if (!check_host_headroom(*snap, need->new_pinned, need->pageable, "post-outward return pinned headroom unknown",
                           "post-outward return pinned headroom short",
                           "post-outward return pageable headroom short", &host_err)) {
    return fail(host_err);
  }

  out.quote = q;
  out.request.current = snap->candidate;
  out.request.desired = ChosenCandidate{true, q.candidate_id, in.return_plan, need->device_admission};
  out.request.reservation.candidate_id = q.candidate_id;
  out.request.reservation.quote_id = q.quote_id;
  out.request.reservation.quote_version = q.quote_version;
  out.request.reservation.device_bytes = need->device_admission;
  out.request.reservation.pinned_ram_bytes = need->pinned;
  out.request.reservation.pageable_ram_bytes = need->pageable;
  out.request.reservation.return_bytes = fence;
  out.request.reservation.committed_sessions = q.committed_sessions;
  out.request.reservation.pre_open = false;
  out.request.reservation.valid = true;
  out.request.quote = q;
  out.request.current_epoch = q.quote_version;
  out.request.move_requested = (q.candidate_id != snap->candidate.candidate_id);
  out.request.quiescent = in.quiescent;
  out.request.another_request_open = in.another_request_open;
  out.ok = true;
  return out;
}

}  // namespace flyx::plan
