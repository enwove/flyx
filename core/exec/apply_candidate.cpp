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
  out->published_host_free = snap.host_total_free;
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

  const bool perform_move = is_settle ? !req.another_request_open : req.move_requested;
  const std::function<bool()> barrier_cb =
      applying_path ? backend.barrier_held : std::function<bool()>([] { return true; });

  std::string apply_err;
  bool handled = false;
  const auto available = [](const ApplyBackend::Snapshot& snap) {
    MemoryTable::AvailableMemory room;
    room.free_vram_known = snap.device_free.has_value();
    room.free_vram = snap.device_free.value_or(0);
    room.pinned_host_budget = snap.host_pinned_free;
    room.pageable_host_budget = snap.host_pageable_free;
    room.total_host_budget = snap.host_total_free;
    room.resource_version = snap.resource_version;
    room.device_free_before_reserve = snap.device_free_before_reserve;
    room.device_total = snap.device_total;
    room.disk_staging_budget = snap.disk_staging_budget;
    room.free_pinned_ram_bytes = snap.free_pinned_ram_bytes;
    return room;
  };
  std::optional<QuoteRequest> sizing_request;
  std::optional<MemoryTable::BoundSizing> sizing;
  const auto size_at = [&](const ApplyBackend::Snapshot& snap) {
    const auto inputs = available(snap).sizing_inputs();
    sizing = MemoryTable::BoundSizing{inputs, backend.observe_sizing(*sizing_request, inputs)};
  };
  if (perform_move && backend.observe_sizing) {
    sizing_request = backend.memory_table->issued_request_for(req.reservation.quote_id);
    if (!sizing_request) return rejected("unknown quote_id: not issued by L2 at current epoch");
    size_at(*before);
  }

  const auto admit = [&](const ApplyBackend::Snapshot& snap) {
    return backend.memory_table->admit_plan(
        req.reservation.quote_version, req.reservation.quote_id, available(snap), &apply_err,
        is_settle, req.reservation.return_bytes, snap.device_free, snap.host_pinned_free,
        snap.host_pageable_free, override_sessions, perform_move, nullptr, sizing ? &*sizing : nullptr);
  };
  const MemoryTable::AvailableMemory avail_before = available(*before);
  const auto execute_validated_apply = [&](const MemoryNeeded::CandidateQuote& q,
                                           std::string* refuse_reason) -> bool {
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
        const bool is_incremental_host = !req.reservation.pre_open && q.prior_candidate_id.has_value();
        const uint64_t before_pinned_debit =
            need->new_pinned > UINT64_MAX - extra_pinned_res ? UINT64_MAX : need->new_pinned + extra_pinned_res;
        const uint64_t before_pageable_debit =
            is_incremental_host ? (req.reservation.pageable_ram_bytes > need->prior_pageable
                                       ? req.reservation.pageable_ram_bytes - need->prior_pageable
                                       : 0)
                                : req.reservation.pageable_ram_bytes;
        if (before_pinned_debit > 0) {
          if (!before->host_pinned_free) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "settle pinned headroom unknown"
                                         : (req.reservation.pre_open ? "pre-open pinned headroom unknown"
                                                                     : "pinned headroom unknown");
            }
            return false;
          }
          if (*before->host_pinned_free != UINT64_MAX && before_pinned_debit > *before->host_pinned_free) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "settle pinned headroom short"
                                         : (req.reservation.pre_open ? "pre-open pinned headroom short"
                                                                     : "pinned headroom short");
            }
            return false;
          }
        }
        if (*before->host_pageable_free != UINT64_MAX && before_pageable_debit > *before->host_pageable_free) {
          if (refuse_reason) {
            *refuse_reason = is_settle ? "settle pageable headroom short"
                                       : (req.reservation.pre_open ? "pre-open pageable headroom short"
                                                                   : "pageable headroom short");
          }
          return false;
        }
        if (before->host_total_free.has_value() && *before->host_total_free != UINT64_MAX) {
          const uint64_t before_combined =
              before_pinned_debit > UINT64_MAX - before_pageable_debit
                  ? UINT64_MAX
                  : before_pinned_debit + before_pageable_debit;
          if (before_combined > *before->host_total_free) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "settle combined host headroom short"
                                         : (req.reservation.pre_open ? "pre-open combined host headroom short"
                                                                     : "combined host headroom short");
            }
            return false;
          }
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

        // Coherent admission snapshot at the move: enforce the EXACT same quote-derived peak, fence, and session
        // checks against the final confirmed snapshot (pre-open: admission + return fence & committed_sessions;
        // post-open move: incremental bill upload + new_workspace + session_growth + fence; settle: incremental
        // without fence). Any unknown budget, session escalation, or peak shortfall refuses BEFORE moving.
        {
          auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
            return a > UINT64_MAX - b ? UINT64_MAX : a + b;
          };
          std::optional<ApplyBackend::Snapshot> confirm = backend.snapshot();
          if (!backend.barrier_held()) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "sole-request barrier lost before settle move: nothing settled"
                                         : "sole-request barrier lost before move: nothing moved";
            }
            return false;
          }
          if (!confirm.has_value()) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "live headroom changed before settle: nothing settled"
                                         : "live headroom changed before move: nothing moved";
            }
            return false;
          }
          const auto same_source = [&](const ApplyBackend::Snapshot& snap) {
            return snap.quote_version == before->quote_version && snap.quote_id == before->quote_id &&
                   snap.candidate == before->candidate && snap.resource_version == before->resource_version;
          };
          if (!same_source(*confirm)) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "live headroom changed before settle: nothing settled"
                                         : "live headroom changed before move: nothing moved";
            }
            return false;
          }
          if (sizing && available(*confirm).sizing_inputs() != sizing->inputs) {
            size_at(*confirm);
            auto after_sizing = backend.snapshot();
            if (!backend.barrier_held() || !after_sizing || !same_source(*after_sizing)) {
              if (refuse_reason) *refuse_reason = "live headroom changed during final sizing: nothing moved";
              return false;
            }
            const auto after_inputs = available(*after_sizing).sizing_inputs();
            if (!after_inputs.same_device_room(sizing->inputs)) {
              // Device room moved between confirm sizing and now. Derivation: the sized need was computed
              // against room R0 (sizing->inputs). Growth (R1 >= R0 free bytes, same total) can never make
              // that need unsafe — it fits a fortiori — so growth must not refuse. A shrink (or a total
              // change) may invalidate it: re-admit the sized need against the new room and refuse only if
              // it no longer fits there. (Desktop free VRAM fluctuates by tens of MiB at any time; exact
              // equality refused growth and tiny shrinks alike, for no physical reason.) The sized bill is
              // layout-derived, not room-derived, so it is kept; only the bound sizing inputs are
              // re-pointed at the new room for the re-admission equality checks.
              const std::optional<uint64_t> before_room = sizing->inputs.device_free;
              const std::optional<uint64_t> after_room = after_inputs.device_free;
              const bool grew = before_room && after_room && *after_room >= *before_room &&
                                after_inputs.device_total == sizing->inputs.device_total;
              sizing->inputs = after_inputs;
              if (!grew && !admit(*after_sizing)) {
                if (refuse_reason)
                  *refuse_reason = "live headroom changed during final sizing (device room " +
                                   std::to_string(before_room.value_or(0)) + " -> " +
                                   std::to_string(after_room.value_or(0)) +
                                   " B free) and the sized need no longer fits: " + apply_err;
                return false;
              }
            } else if (after_inputs != sizing->inputs) {
              if (!admit(*confirm)) {
                if (refuse_reason) *refuse_reason = apply_err;
                return false;
              }
              size_at(*after_sizing);
            }
            confirm = std::move(after_sizing);
          }
          if (!confirm->device_free.has_value() || !confirm->host_pageable_free.has_value() ||
              (before->host_pinned_free.has_value() && !confirm->host_pinned_free.has_value()) ||
              (before->host_total_free.has_value() && !confirm->host_total_free.has_value())) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "confirmed pre-settle budgets became unknown: nothing settled"
                                         : "confirmed pre-move budgets became unknown: nothing moved";
            }
            return false;
          }
          if (sizing && !admit(*confirm)) {
            if (refuse_reason) *refuse_reason = apply_err;
            return false;
          }
          std::optional<MemoryNeeded::CandidateQuote::MemoryToReserve> confirm_need;
          uint64_t peak_device_need = 0;
          uint64_t pre_shrink_need = 0;
          uint64_t post_shrink_avail = *confirm->device_free;
          if (!is_settle && req.reservation.pre_open) {
            if (confirm->committed_sessions < 1) {
              if (refuse_reason) *refuse_reason = "pre-open confirmed snapshot missing committed load session";
              return false;
            }
            if (q.committed_sessions < confirm->committed_sessions) {
              if (refuse_reason) {
                *refuse_reason = "quote committed_sessions below confirmed committed load requirement";
              }
              return false;
            }
            if (req.reservation.committed_sessions < confirm->committed_sessions) {
              if (refuse_reason) {
                *refuse_reason = "reservation committed_sessions below confirmed committed load requirement";
              }
              return false;
            }
            confirm_need =
                q.memory_to_reserve(refuse_reason, std::max(confirm->committed_sessions, q.committed_sessions));
            if (!confirm_need) return false;
            if (req.reservation.full_context_bytes < confirm_need->quoted_context_bytes) {
              if (refuse_reason) {
                *refuse_reason = "under-reserved confirmed pre-open: full_context_bytes below quoted context";
              }
              return false;
            }
            if (req.reservation.return_bytes < confirm_need->return_fence) {
              if (refuse_reason) *refuse_reason = "under-reserved confirmed pre-open: return_bytes below quote";
              return false;
            }
            if (req.reservation.device_bytes < confirm_need->device_admission) {
              if (refuse_reason) *refuse_reason = "insufficient confirmed device reservation: below quote need";
              return false;
            }
            if (req.reservation.pinned_ram_bytes < confirm_need->pinned ||
                req.reservation.pageable_ram_bytes < confirm_need->pageable) {
              if (refuse_reason) *refuse_reason = "insufficient confirmed host reservation: below quote need";
              return false;
            }
            const uint64_t fence = std::max(req.reservation.return_bytes, confirm_need->return_fence);
            const uint64_t dev_adm = std::max(req.reservation.device_bytes, confirm_need->device_admission);
            peak_device_need = sat_add(dev_adm, fence);
            pre_shrink_need = peak_device_need;
          } else {
            if (!q.upload_bytes.has_value()) {
              if (refuse_reason) {
                *refuse_reason = is_settle ? "unknown upload_bytes at confirm: nothing settled"
                                           : "unknown upload_bytes at confirm: nothing moved";
              }
              return false;
            }
            confirm_need = q.memory_to_reserve(refuse_reason);
            if (!confirm_need) return false;
            pre_shrink_need = sat_add(*q.upload_bytes, confirm_need->session_growth_bytes);
            const uint64_t inc = sat_add(pre_shrink_need, confirm_need->new_workspace_bytes);
            const uint64_t fence =
                is_settle ? 0 : std::max(req.reservation.return_bytes, confirm_need->return_fence);
            if (is_settle) pre_shrink_need = inc;
            // A borrow's wide plan is freed before its experts come back: its fence coexists with the upload and the
            // session growth, not with the borrowed workspace (the memory table's own rule, fence_coexisting_peak).
            const uint64_t fence_base = q.borrow_target.has_value() ? pre_shrink_need : inc;
            peak_device_need = std::max(inc, sat_add(fence_base, fence));
            if (!is_settle && q.borrow_target.has_value() && *confirm->device_free != UINT64_MAX) {
              post_shrink_avail = sat_add(*confirm->device_free, q.download_bytes.value_or(0));
            }
          }
          if (*confirm->device_free != UINT64_MAX &&
              (pre_shrink_need > *confirm->device_free || peak_device_need > post_shrink_avail)) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "settle confirmed incremental peak device headroom short"
                                         : (req.reservation.pre_open
                                                ? "pre-open confirmed device headroom short for peak + return fence"
                                                : "confirmed incremental peak device headroom short");
            }
            return false;
          }
          const uint64_t extra_confirm_pinned =
              req.reservation.pinned_ram_bytes > confirm_need->pinned
                  ? req.reservation.pinned_ram_bytes - confirm_need->pinned
                  : 0;
          const uint64_t need_pinned =
              confirm_need->new_pinned > UINT64_MAX - extra_confirm_pinned
                  ? UINT64_MAX
                  : confirm_need->new_pinned + extra_confirm_pinned;
          const uint64_t total_need_pageable = std::max(req.reservation.pageable_ram_bytes, confirm_need->pageable);
          const uint64_t need_pageable =
              is_incremental_host ? (total_need_pageable > confirm_need->prior_pageable
                                         ? total_need_pageable - confirm_need->prior_pageable
                                         : 0)
                                  : total_need_pageable;
          if (need_pinned > 0) {
            if (!confirm->host_pinned_free) {
              if (refuse_reason) {
                *refuse_reason = is_settle ? "settle pinned headroom unknown"
                                           : (req.reservation.pre_open ? "pre-open pinned headroom unknown"
                                                                       : "pinned headroom unknown");
              }
              return false;
            }
            if (*confirm->host_pinned_free != UINT64_MAX && need_pinned > *confirm->host_pinned_free) {
              if (refuse_reason) {
                *refuse_reason = is_settle ? "settle pinned headroom short"
                                           : (req.reservation.pre_open ? "pre-open pinned headroom short"
                                                                       : "pinned headroom short");
              }
              return false;
            }
          }
          if (*confirm->host_pageable_free != UINT64_MAX && need_pageable > *confirm->host_pageable_free) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "settle pageable headroom short"
                                         : (req.reservation.pre_open ? "pre-open pageable headroom short"
                                                                     : "pageable headroom short");
            }
            return false;
          }
          if (confirm->host_total_free.has_value() && *confirm->host_total_free != UINT64_MAX &&
              sat_add(need_pinned, need_pageable) > *confirm->host_total_free) {
            if (refuse_reason) {
              *refuse_reason = is_settle ? "settle combined host headroom short"
                                         : (req.reservation.pre_open ? "pre-open combined host headroom short"
                                                                     : "combined host headroom short");
            }
            return false;
          }
        }
        if (!backend.move && !backend.move_with_sizing) {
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

        const int rc = backend.move_with_sizing
                           ? backend.move_with_sizing(sizing ? sizing->inputs : MemoryTable::SizingInputs{})
                           : backend.move();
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
        using Observation = MemoryTable::ApplyObservation;
        const std::string candidate_id = after->candidate.present ? after->candidate.candidate_id : std::string{};
        switch (MemoryTable::verify_applied_plan(q, after->quote_version, candidate_id, after->quote_id,
                                                 available(*after), before->host_pinned_free.has_value())) {
          case Observation::stale_epoch:
            out = isolated(is_settle ? "settle epoch not strictly advanced: possibly torn, nothing committable"
                                     : "post-move epoch not strictly advanced: possibly torn, nothing committable");
            handled = true;
            return true;
          case Observation::wrong_candidate:
            out = isolated(is_settle ? "settle backend candidate mismatch: possibly torn, nothing committable"
                                     : "post-move backend candidate mismatch: possibly torn, nothing committable");
            handled = true;
            return true;
          case Observation::wrong_quote:
            out = isolated(is_settle ? "settle backend quote_id mismatch: possibly torn, nothing committable"
                                     : "post-move backend quote_id mismatch: possibly torn, nothing committable");
            handled = true;
            return true;
          case Observation::unknown_room:
            out = isolated(is_settle ? "settle budget missing" : "post-move budget missing");
            handled = true;
            return true;
          case Observation::verified:
            break;
        }
        publish_from_snapshot(*after, is_settle ? "return settled and verified" : "moved and verified", &out);
        handled = true;
        return true;
      };

  const std::optional<MemoryNeeded::CandidateQuote> resolved = backend.memory_table->apply_plan(
      req.reservation.quote_version, req.reservation.quote_id, barrier_cb(), avail_before, &apply_err,
      is_settle, req.reservation.return_bytes, before->device_free, before->host_pinned_free,
      before->host_pageable_free, override_sessions, nullptr, sizing ? &*sizing : nullptr);
  if (!resolved) return rejected(apply_err);
  if (!barrier_cb()) return rejected("sole-request barrier lost during quote re-verification: nothing moved");
  if (!execute_validated_apply(*resolved, &apply_err)) return rejected(apply_err);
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
  MemoryTable::AvailableMemory avail;
  avail.free_vram_known = snap->device_free.has_value();
  avail.free_vram = snap->device_free.value_or(0);
  avail.pinned_host_budget = snap->host_pinned_free;
  avail.pageable_host_budget = snap->host_pageable_free;
  avail.total_host_budget = snap->host_total_free;
  avail.resource_version = snap->resource_version;
  avail.device_free_before_reserve = snap->device_free_before_reserve;
  avail.device_total = snap->device_total;
  avail.disk_staging_budget = snap->disk_staging_budget;
  avail.free_pinned_ram_bytes = snap->free_pinned_ram_bytes;
  std::optional<MemoryTable::ObservedCandidateSizing> dyn_obs;
  if (backend.observe_sizing) {
    dyn_obs = backend.observe_sizing(req, avail.sizing_inputs());
  }
  const std::optional<MemoryNeeded> fresh =
      backend.memory_table->memory_needed(req, avail, &quote_err, nullptr, dyn_obs ? &*dyn_obs : nullptr);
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

bool check_borrow_target_for_step_b(const std::optional<std::string>& borrow_target,
                                    std::string* refuse_reason) {
  auto refuse = [&](const std::string& reason) {
    if (refuse_reason) *refuse_reason = reason;
    return false;
  };
  if (!borrow_target.has_value()) return true;
  if (borrow_target->empty()) return refuse("borrow_target must not be empty");
  const std::string encoded = borrow_target_to_id_text(*borrow_target);
  const auto decoded = borrow_target_from_id_text(encoded);
  if (!decoded.has_value() || *decoded != *borrow_target)
    return refuse("borrow_target encoding not round-trip clean");
  return true;
}

}  // namespace flyx::plan
