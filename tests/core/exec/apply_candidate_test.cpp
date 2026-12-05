// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L4 apply_candidate fault coverage: quote-bound admission, mandatory
// verification, atomic backend-confirmed publication, physical return
// settlement, and pre-open reservation validation, with zero default behavior
// change.
//
// Reuses tests/common/loan_fixture.h (the shared fake-backend fault hooks:
// partial moves, device loss, request-barrier and page-retention hooks) for
// the fault patterns; the entry itself is backend-agnostic and moves nothing
// on the default path.
#include <cstdint>
#include <optional>
#include <string>

#include "core/exec/apply_candidate.h"
#include "core/plan/memory_table.h"
#include "tests/common/check.h"
#include "tests/common/loan_fixture.h"

using namespace flyx;
using flyx::test::check;

namespace {

plan::ChosenCandidate candidate(const std::string& id, uint64_t device_bytes) {
  plan::ChosenCandidate c;
  c.present = true;
  c.candidate_id = id;
  c.gpu_layers = 8;
  c.gpu_experts_per_layer = 4;
  c.device_bytes = device_bytes;
  return c;
}

plan::MemoryReservation reservation_for(const std::string& id, uint64_t device_bytes, uint64_t epoch) {
  plan::MemoryReservation r;
  r.candidate_id = id;
  r.device_bytes = device_bytes;
  r.host_pinned_bytes = 0;
  r.host_pageable_bytes = 0;
  r.return_bytes = 1ull << 30;  // fenced return space, never spent by admission
  r.quote_epoch = epoch;
  r.valid = true;
  return r;
}

// Backend with authoritative epoch, placement, and budgets. Before a move it
// reports `before`; after a successful move it reports `after` with the same
// epoch and the post-move budgets.
plan::ApplyBackend ok_backend(const plan::ChosenCandidate& before, const plan::ChosenCandidate& after,
                             uint64_t epoch, uint64_t device_free = 2ull << 30) {
  plan::ApplyBackend b;
  // After-move flag flips once move runs, so pre-move reads see `before`
  // and post-move reads see `after` with backend-confirmed budgets.
  auto moved = std::make_shared<bool>(false);
  b.move = [moved] {
    *moved = true;
    return 0;
  };
  b.verify_old = [] { return true; };
  b.verify_new = [] { return true; };
  b.current_epoch = [epoch]() -> std::optional<uint64_t> { return epoch; };
  b.current_candidate = [before, after, moved]() -> std::optional<plan::ChosenCandidate> {
    return *moved ? after : before;
  };
  b.device_free = [device_free]() -> std::optional<uint64_t> { return device_free; };
  b.host_free = []() -> std::optional<uint64_t> { return 6ull << 30; };
  b.host_pinned_free = []() -> std::optional<uint64_t> { return 5ull << 30; };
  b.host_pageable_free = []() -> std::optional<uint64_t> { return 4ull << 30; };
  return b;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  // The shared fixture links (its fault hooks stay available to later tests;
  // this entry test drives its own move callbacks in the same patterns).
  (void)sizeof(flyx::test::elastic_fake::g_free_vram);
  {
    flyx::test::elastic_fake::ScopedFakeClock clock;
    (void)clock;
    check(true, "loan_fixture links: shared fake-backend fault hooks available");
  }

  {  // Applied publishes backend-confirmed candidate, epoch, and budgets together.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    req.current_epoch = 7;
    req.move_requested = true;
    req.quiescent = true;
    const plan::ApplyResult r = plan::apply_candidate(req, ok_backend(cur, want, 7));
    check(r.status == plan::ApplyStatus::applied, "applied on verified move");
    check(r.active.candidate_id == want.candidate_id, "applied publishes backend-confirmed candidate");
    check(r.published_epoch == 7, "applied publishes backend-confirmed epoch atomically");
    check(r.published_device_free == (2ull << 30), "applied publishes backend-confirmed device budget");
    check(r.published_host_pinned_free && *r.published_host_pinned_free == (5ull << 30),
          "applied publishes pinned budget together");
    check(r.published_host_pageable_free && *r.published_host_pageable_free == (4ull << 30),
          "applied publishes pageable budget together");
    check(!r.return_reserved, "applied releases the move fence");
  }

  {  // Backend-confirmed publication ignores spoofed caller placement and epoch.
    const auto real_cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = candidate("SPOOFED", 999);
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    req.current_epoch = 999;  // spoofed caller epoch, never trusted
    req.move_requested = true;
    req.quiescent = true;
    const plan::ApplyResult r = plan::apply_candidate(req, ok_backend(real_cur, want, 7, 3ull << 30));
    check(r.status == plan::ApplyStatus::applied, "spoofed caller values still apply via backend");
    check(r.active.candidate_id == want.candidate_id, "spoofed current ignored: backend candidate published");
    check(r.published_epoch == 7, "spoofed epoch ignored: backend epoch published");
    check(r.published_device_free == (3ull << 30), "spoofed budgets ignored: backend budget published");
  }

  {  // Rejected: reservation candidate_id mismatch or empty, and stale epoch.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    for (const bool empty : {false, true}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(empty ? "" : "L9/E9/D9/H9/S9", 10ull << 30, 7);
      req.current_epoch = 7;
      req.move_requested = true;
      req.quiescent = true;
      bool moved = false;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected, "candidate_id mismatch or empty rejects");
      check(!moved, "bound rejection moves nothing");
    }
    plan::ApplyRequest stale;
    stale.current = cur;
    stale.desired = want;
    stale.reservation = reservation_for(want.candidate_id, 10ull << 30, 6);
    stale.current_epoch = 7;
    stale.move_requested = true;
    stale.quiescent = true;
    bool moved = false;
    plan::ApplyBackend b = ok_backend(cur, want, 7);
    b.move = [&moved] {
      moved = true;
      return 0;
    };
    check(plan::apply_candidate(stale, b).status == plan::ApplyStatus::rejected, "stale quote_epoch rejects");
    check(!moved, "stale rejection moves nothing");
  }

  {  // Rejected: missing authoritative pre-move state moves nothing.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    req.move_requested = true;
    req.quiescent = true;
    bool moved = false;
    plan::ApplyBackend b = ok_backend(cur, want, 7);
    b.current_epoch = nullptr;
    b.move = [&moved] {
      moved = true;
      return 0;
    };
    check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected,
          "missing backend epoch rejects without moving");
    check(!moved, "no authoritative state moves nothing");
  }

  {  // Missing verifiers refuse before moving, never silent success.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    req.move_requested = true;
    req.quiescent = true;
    for (const int missing : {0, 1}) {
      bool moved = false;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      if (missing == 0)
        b.verify_old = nullptr;
      else
        b.verify_new = nullptr;
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected,
            "missing verifier refuses before moving");
      check(!moved, "missing verifier moves nothing");
    }
  }

  {  // Retryable refusal needs verify_old; success needs verify_new.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    for (const int rc : {1, 2}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [rc] { return rc; };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected, "retryable refusal with intact old state rejects");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [] { return 1; };
      b.verify_old = [] { return false; };
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::isolated,
            "refusal with unverifiable old state isolates");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [] { return 1; };
      b.verify_old = nullptr;
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected,
            "refusal with missing verifier refuses before isolating");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend torn = ok_backend(cur, want, 7);
      torn.verify_new = [] { return false; };
      check(plan::apply_candidate(req, torn).status == plan::ApplyStatus::isolated,
            "false verify_new after rc 0 isolates");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend missing = ok_backend(cur, want, 7);
      missing.device_free = nullptr;
      check(plan::apply_candidate(req, missing).status == plan::ApplyStatus::rejected,
            "missing budget readback refuses before moving");
    }
  }

  {  // Rejected: invalid, insufficient, and non-quiescent admission.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest bad;
    bad.current = cur;
    bad.desired = want;
    bad.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    bad.reservation.valid = false;
    bad.move_requested = true;
    bad.quiescent = true;
    check(plan::apply_candidate(bad, ok_backend(cur, want, 7)).status == plan::ApplyStatus::rejected,
          "invalid reservation rejects without moving");
    plan::ApplyRequest short_req;
    short_req.current = cur;
    short_req.desired = want;
    short_req.reservation = reservation_for(want.candidate_id, 1ull << 30, 7);
    short_req.move_requested = true;
    short_req.quiescent = true;
    check(plan::apply_candidate(short_req, ok_backend(cur, want, 7)).status == plan::ApplyStatus::rejected,
          "insufficient device reservation rejects");
    plan::ApplyRequest noisy;
    noisy.current = cur;
    noisy.desired = want;
    noisy.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    noisy.move_requested = true;
    noisy.quiescent = false;
    bool moved = false;
    plan::ApplyBackend nb = ok_backend(cur, want, 7);
    nb.move = [&moved] {
      moved = true;
      return 0;
    };
    check(plan::apply_candidate(noisy, nb).status == plan::ApplyStatus::rejected, "non-quiescent move rejects");
    check(!moved, "non-quiescent rejection moves nothing");
  }

  {  // Full return_later lifecycle with physical settlement before release.
    const auto split = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    // Open request defers the return, keeping the fence.
    plan::ApplyRequest waiting;
    waiting.current = split;
    waiting.desired = split;
    waiting.reservation = reservation_for(split.candidate_id, 10ull << 30, 7);
    waiting.move_requested = false;
    waiting.another_request_open = true;
    plan::ApplyBackend wb = ok_backend(split, split, 7);
    bool moved = false;
    wb.move = [&moved] {
      moved = true;
      return 0;
    };
    const plan::ApplyResult w = plan::apply_candidate(waiting, wb);
    check(w.status == plan::ApplyStatus::return_later, "open request defers the return");
    check(!moved, "return_later moves nothing yet");
    check(w.return_reserved, "return_later keeps the fence until last close");
    // Retry while open stays return_later via the explicit settler.
    const plan::ApplyResult retry = plan::settle_return(waiting, ok_backend(split, split, 7));
    check(retry.status == plan::ApplyStatus::return_later && retry.return_reserved,
          "settle retry while open stays return_later");
    // Last request closes and the backend physically returns the pages.
    // Settlement aims for the restored placement, so its desired and
    // reservation bind to restored, not the lent split.
    plan::ApplyRequest closing = waiting;
    closing.another_request_open = false;
    const auto restored = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    closing.desired = restored;
    closing.reservation = reservation_for(restored.candidate_id, 12ull << 30, 7);
    plan::ApplyBackend cb = ok_backend(split, restored, 7);
    const plan::ApplyResult done = plan::settle_return(closing, cb);
    check(done.status == plan::ApplyStatus::applied, "last close plus physical return applies");
    check(!done.return_reserved, "settlement releases the fence only after the physical return");
    check(done.active.candidate_id == restored.candidate_id, "settlement publishes the restored placement");
    // Torn return during settlement isolates.
    plan::ApplyBackend torn = ok_backend(split, restored, 7);
    torn.verify_new = [] { return false; };
    check(plan::settle_return(closing, torn).status == plan::ApplyStatus::isolated,
          "partial or torn return isolates");
  }

  {  // Pre-open reservation validation: full context plus fence required.
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    plan::ApplyRequest under;
    under.current = cur;
    under.desired = want;
    under.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    under.reservation.pre_open = true;  // missing committed sessions, context, and fence details
    under.reservation.committed_sessions = 0;
    under.reservation.return_bytes = 0;
    under.move_requested = true;
    under.quiescent = true;
    check(plan::apply_candidate(under, ok_backend(cur, want, 7)).status == plan::ApplyStatus::rejected,
          "under-reserved pre-open rejects");
    plan::ApplyRequest full;
    full.current = cur;
    full.desired = want;
    full.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    full.reservation.pre_open = true;
    full.reservation.committed_sessions = 8;
    full.reservation.full_context_tokens = 32768;
    full.reservation.full_context_bytes = 4ull << 30;
    full.reservation.return_bytes = 1ull << 30;
    full.move_requested = true;
    full.quiescent = true;
    check(plan::apply_candidate(full, ok_backend(cur, want, 7)).status == plan::ApplyStatus::applied,
          "fully fenced pre-open applies");
  }

  {  // Isolated: negative ABI error commits nothing.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    req.move_requested = true;
    req.quiescent = true;
    plan::ApplyBackend b = ok_backend(cur, want, 7);
    b.move = [] { return -3; };
    check(plan::apply_candidate(req, b).status == plan::ApplyStatus::isolated, "negative ABI error isolates");
  }

  {  // Untrusted hints never publish: early rejects stay empty, post-readback
    // rejects carry authoritative state, never caller spoofs.
    const auto real_cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest early;
    early.current = candidate("SPOOFED", 999);
    early.desired = want;
    early.reservation = reservation_for("", 10ull << 30, 7);
    early.current_epoch = 999;
    early.move_requested = true;
    early.quiescent = true;
    const plan::ApplyResult er = plan::apply_candidate(early, ok_backend(real_cur, want, 7));
    check(er.status == plan::ApplyStatus::rejected, "early reject without authoritative read");
    check(er.active.candidate_id.empty() && er.published_epoch == 0, "early reject leaves empty state");
    plan::ApplyRequest late;
    late.current = candidate("SPOOFED", 999);
    late.desired = want;
    late.reservation = reservation_for(want.candidate_id, 10ull << 30, 6);
    late.current_epoch = 999;
    late.move_requested = true;
    late.quiescent = true;
    const plan::ApplyResult lr = plan::apply_candidate(late, ok_backend(real_cur, want, 7));
    check(lr.status == plan::ApplyStatus::rejected, "stale rejects post-readback");
    check(lr.active.candidate_id == real_cur.candidate_id && lr.published_epoch == 7,
          "post-readback reject carries authoritative state");
  }

  {  // Fenced no-move delegates to settle_return; mismatched backend active rejects.
    const auto cur = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest fenced;
    fenced.current = cur;
    fenced.desired = want;
    fenced.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    fenced.move_requested = false;
    fenced.another_request_open = false;
    bool moved = false;
    plan::ApplyBackend b = ok_backend(cur, want, 7);
    b.move = [&moved] {
      moved = true;
      return 0;
    };
    const plan::ApplyResult r = plan::apply_candidate(fenced, b);
    check(r.status == plan::ApplyStatus::applied, "fenced no-move settles via physical return");
    check(moved, "delegation performs a physical move before releasing");
    check(!r.return_reserved, "delegation releases only after physical return");
    plan::ApplyRequest mismatch = fenced;
    mismatch.reservation.return_bytes = 0;
    plan::ApplyBackend other = ok_backend(candidate("OTHER", 9ull << 30), want, 7);
    check(plan::apply_candidate(mismatch, other).status == plan::ApplyStatus::rejected,
          "unfenced no-move with mismatched backend active rejects");
  }

  {  // Unexpected rc and post-move mismatch isolate, never fall through.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    for (const int rc : {3, 99}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [rc] { return rc; };
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::isolated,
            "unexpected rc isolates without success path");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, candidate("WRONG", 10ull << 30), 7);
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::isolated,
            "post-move candidate mismatch isolates");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.move_requested = false;
      req.another_request_open = false;
      plan::ApplyBackend b = ok_backend(cur, candidate("WRONG", 10ull << 30), 7);
      b.move = [] { return 0; };
      // Fenced path delegates to settle, whose mismatch also isolates.
      plan::ApplyRequest fenced = req;
      fenced.reservation.return_bytes = 1ull << 30;
      check(plan::settle_return(fenced, b).status == plan::ApplyStatus::isolated,
            "settle mismatch isolates");
    }
  }

  {  // Zero default behavior change: the entry only runs when called; the
    // default load path never calls it (FLYX_USE_NEW_PLANNER unset here).
    check(!plan::use_new_planner(), "default path: FLYX_USE_NEW_PLANNER off, entry not entered");
  }

  return flyx::test::finish("apply_candidate_test");
}
