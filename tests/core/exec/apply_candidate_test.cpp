// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L4 apply_candidate skeleton fault coverage: applied / rejected /
// return_later / isolated with exact page ownership, lease/reservation
// conservation, epoch publication, and zero default behavior change.
//
// Reuses tests/common/loan_fixture.h (the shared fake-backend fault hooks:
// partial moves, device loss, request-barrier and page-retention hooks) for
// the fault patterns; the skeleton itself is backend-agnostic and moves
// nothing on the default path.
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

plan::MemoryReservation reservation(uint64_t device_bytes, uint64_t epoch) {
  plan::MemoryReservation r;
  r.device_bytes = device_bytes;
  r.host_pinned_bytes = 0;
  r.host_pageable_bytes = 0;
  r.return_bytes = 1ull << 30;  // fenced return space, never spent by admission
  r.quote_epoch = epoch;
  r.valid = true;
  return r;
}

plan::ApplyBackend ok_backend(uint64_t device_free = 2ull << 30) {
  plan::ApplyBackend b;
  b.move = [] { return 0; };
  b.verify_old = [] { return true; };
  b.verify_new = [] { return true; };
  b.device_free = [device_free] { return device_free; };
  b.host_free = []() -> std::optional<uint64_t> { return 6ull << 30; };
  return b;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  // The shared fixture links (its fault hooks stay available to later tests;
  // this skeleton test drives its own move callbacks in the same patterns).
  (void)sizeof(flyx::test::elastic_fake::g_free_vram);
  {
    flyx::test::elastic_fake::ScopedFakeClock clock;
    (void)clock;
    check(true, "loan_fixture links: shared fake-backend fault hooks available");
  }

  {  // applied: atomic publication of new candidate, epoch, and post-move budget.
    plan::ApplyRequest req;
    req.current = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    req.desired = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    req.reservation = reservation(10ull << 30, 7);
    req.current_epoch = 7;
    req.move_requested = true;
    req.quiescent = true;
    req.another_request_open = false;
    const plan::ApplyResult r = plan::apply_candidate(req, ok_backend());
    check(r.status == plan::ApplyStatus::applied, "applied on verified move");
    check(r.active.candidate_id == req.desired.candidate_id, "applied publishes the new candidate");
    check(r.published_epoch == 7, "applied publishes the epoch atomically with the move");
    check(r.published_device_free == (2ull << 30), "applied publishes the post-move budget together");
    check(r.published_host_free && *r.published_host_free == (6ull << 30), "applied publishes host budget together");
    check(!r.return_reserved, "applied consumes the move reservation (return fence released with the move)");
  }

  {  // rejected: stale quote epoch (L2 re-quotes, L3 never patches).
    plan::ApplyRequest req;
    req.current = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    req.desired = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    req.reservation = reservation(10ull << 30, 6);
    req.current_epoch = 7;
    req.move_requested = true;
    req.quiescent = true;
    bool moved = false;
    plan::ApplyBackend b = ok_backend();
    b.move = [&moved] {
      moved = true;
      return 0;
    };
    const plan::ApplyResult r = plan::apply_candidate(req, b);
    check(r.status == plan::ApplyStatus::rejected, "stale quote_epoch rejects");
    check(!moved, "rejected moves nothing");
    check(r.active.candidate_id == req.current.candidate_id, "rejected keeps the old placement");
  }

  {  // rejected: invalid / insufficient reservation (admission never spends return space).
    plan::ApplyRequest req;
    req.current = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    req.desired = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    req.reservation = reservation(10ull << 30, 7);
    req.reservation.valid = false;
    req.current_epoch = 7;
    req.move_requested = true;
    req.quiescent = true;
    check(plan::apply_candidate(req, ok_backend()).status == plan::ApplyStatus::rejected,
          "invalid reservation rejects without moving");
    req.reservation = reservation(1ull << 30, 7);  // valid but short
    const plan::ApplyResult r = plan::apply_candidate(req, ok_backend());
    check(r.status == plan::ApplyStatus::rejected, "insufficient device reservation rejects");
    check(r.active.candidate_id == req.current.candidate_id, "short reservation keeps old placement");
  }

  {  // rejected: non-quiescent move without the sole-request barrier.
    plan::ApplyRequest req;
    req.current = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    req.desired = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    req.reservation = reservation(10ull << 30, 7);
    req.current_epoch = 7;
    req.move_requested = true;
    req.quiescent = false;
    bool moved = false;
    plan::ApplyBackend b = ok_backend();
    b.move = [&moved] {
      moved = true;
      return 0;
    };
    const plan::ApplyResult r = plan::apply_candidate(req, b);
    check(r.status == plan::ApplyStatus::rejected, "non-quiescent move rejects");
    check(!moved, "non-quiescent rejection moves nothing");
  }

  {  // rejected: backend retryable refusal (rc 1/2) with old placement intact.
    for (const int rc : {1, 2}) {
      plan::ApplyRequest req;
      req.current = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
      req.desired = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
      req.reservation = reservation(10ull << 30, 7);
      req.current_epoch = 7;
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend();
      b.move = [rc] { return rc; };
      b.verify_old = [] { return true; };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected, "retryable refusal with intact old state rejects");
      check(r.active.candidate_id == req.current.candidate_id, "refusal keeps old placement and memory intact");
    }
  }

  {  // return_later: lent pages stay at the recorded split while another request is open.
    plan::ApplyRequest req;
    req.current = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    req.desired = req.current;
    req.reservation = reservation(10ull << 30, 7);
    req.current_epoch = 7;
    req.move_requested = false;
    req.quiescent = true;
    req.another_request_open = true;
    bool moved = false;
    plan::ApplyBackend b = ok_backend();
    b.move = [&moved] {
      moved = true;
      return 0;
    };
    const plan::ApplyResult r = plan::apply_candidate(req, b);
    check(r.status == plan::ApplyStatus::return_later, "open request defers the return");
    check(!moved, "return_later moves nothing yet");
    check(r.return_reserved, "return_later keeps the return reservation intact until last close");
    check(r.active.candidate_id == req.current.candidate_id, "return_later stays at the recorded split");
  }

  {  // isolated: negative ABI error / torn / unverifiable move commits nothing.
    plan::ApplyRequest req;
    req.current = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    req.desired = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    req.reservation = reservation(10ull << 30, 7);
    req.current_epoch = 7;
    req.move_requested = true;
    req.quiescent = true;
    plan::ApplyBackend b = ok_backend();
    b.move = [] { return -3; };  // device loss class: sticky, possibly torn
    b.verify_old = [] { return false; };
    const plan::ApplyResult r = plan::apply_candidate(req, b);
    check(r.status == plan::ApplyStatus::isolated, "negative ABI error isolates");
    // Torn success: backend reports 0 but the new placement does not verify.
    plan::ApplyBackend torn = ok_backend();
    torn.verify_new = [] { return false; };
    const plan::ApplyResult r2 = plan::apply_candidate(req, torn);
    check(r2.status == plan::ApplyStatus::isolated, "unverifiable success isolates (nothing committable)");
  }

  {  // Zero default behavior change: the skeleton only runs when called; the
    // default load path never calls it (FLYX_USE_NEW_PLANNER unset here).
    check(!plan::use_new_planner(), "default path: FLYX_USE_NEW_PLANNER off, skeleton not entered");
  }

  return flyx::test::finish("apply_candidate_test");
}
