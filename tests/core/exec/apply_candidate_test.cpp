// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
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

plan::MemoryNeeded::CandidateQuote quote_for(const std::string& id, uint64_t epoch, uint64_t device_bytes) {
  plan::MemoryNeeded::CandidateQuote q;
  q.candidate_id = id;
  q.epoch = epoch;
  q.rows_per_pass = 1024;
  q.workspace_bytes = 0;
  q.device_bytes = device_bytes;
  q.host_pinned_bytes = 0;
  q.host_pageable_bytes = 0;
  q.session.device_bytes = 0;
  q.session.host_pinned_bytes = 0;
  q.session.host_pageable_bytes = 0;
  q.qsa_round_bytes = 0;
  q.qsa_prompt_bytes = 0;
  q.download_bytes = 0;
  q.upload_bytes = 0;
  q.return_bytes = 1ull << 30;
  q.max_ctx = 8192;
  q.gpu_layers = 8;
  q.gpu_experts_per_layer = 4;
  q.quote_id = q.canonical_quote_id();
  return q;
}

plan::MemoryReservation reservation_for(const std::string& id, uint64_t device_bytes, uint64_t epoch) {
  plan::MemoryReservation r;
  r.candidate_id = id;
  r.quote_id = quote_for(id, epoch, device_bytes).quote_id;
  r.device_bytes = device_bytes;
  r.host_pinned_bytes = 0;
  r.host_pageable_bytes = 0;
  r.return_bytes = 1ull << 30;
  r.quote_epoch = epoch;
  r.valid = true;
  return r;
}

void bind_canonical_quote(plan::ApplyRequest* req) {
  if (!req || !req->quote) return;
  req->quote->quote_id = req->quote->canonical_quote_id();
  req->reservation.quote_id = req->quote->quote_id;
}

// Backend with advancing epoch: pre-move reports pre_epoch/before, post-move
// reports pre_epoch+1/after with large budgets so headroom checks pass.
plan::ApplyBackend ok_backend(const plan::ChosenCandidate& before, const plan::ChosenCandidate& after,
                             uint64_t pre_epoch, uint64_t device_free = 32ull << 30,
                             int committed_sessions = 1,
                             std::optional<std::string> after_quote_id = std::nullopt,
                             std::optional<std::string> before_quote_id = std::nullopt) {
  plan::ApplyBackend b;
  auto moved = std::make_shared<bool>(false);
  b.move = [moved] {
    *moved = true;
    return 0;
  };
  b.verify_old = [] { return true; };
  b.verify_new = [] { return true; };
  b.snapshot = [before, after, pre_epoch, device_free, committed_sessions,
                moved, after_quote_id, before_quote_id]() -> std::optional<plan::ApplyBackend::Snapshot> {
    plan::ApplyBackend::Snapshot s;
    s.epoch = *moved ? pre_epoch + 1 : pre_epoch;
    s.candidate = *moved ? after : before;
    s.quote_id = *moved ? after_quote_id.value_or(quote_for(after.candidate_id, s.epoch, after.device_bytes).quote_id)
                        : before_quote_id.value_or(quote_for(before.candidate_id, s.epoch, before.device_bytes).quote_id);
    s.device_free = device_free;
    s.host_pinned_free = 16ull << 30;
    s.host_pageable_free = 16ull << 30;
    s.committed_sessions = committed_sessions;
    return s;
  };
  b.barrier_held = [] { return true; };
  return b;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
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
    req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    req.current_epoch = 7;
    req.move_requested = true;
    req.quiescent = true;
    const plan::ApplyResult r = plan::apply_candidate(req, ok_backend(cur, want, 7));
    check(r.status == plan::ApplyStatus::applied, "applied on verified move");
    check(r.active.candidate_id == want.candidate_id, "applied publishes backend-confirmed candidate");
    check(r.published_epoch == 8, "applied publishes strictly advanced epoch");
    check(r.published_device_free == (32ull << 30), "applied publishes backend-confirmed device budget");
    check(!r.return_reserved, "applied releases the move fence");
  }

  {  // Backend-confirmed publication ignores spoofed caller placement and epoch.
    const auto real_cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = candidate("SPOOFED", 999);
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    req.current_epoch = 999;
    req.move_requested = true;
    req.quiescent = true;
    const plan::ApplyResult r = plan::apply_candidate(req, ok_backend(real_cur, want, 7));
    check(r.status == plan::ApplyStatus::applied, "spoofed caller values still apply via backend");
    check(r.active.candidate_id == want.candidate_id, "spoofed current ignored");
    check(r.published_epoch == 8, "spoofed epoch ignored");
  }

  {  // Missing quote rejects without moving.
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
    b.move = [&moved] {
      moved = true;
      return 0;
    };
    check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected, "missing quote rejects");
    check(!moved, "missing quote moves nothing");
  }

  {  // Rejected: reservation candidate_id mismatch or empty, and stale epoch.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    for (const bool empty : {false, true}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(empty ? "" : "L9/E9/D9/H9/S9", 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.current_epoch = 7;
      req.move_requested = true;
      req.quiescent = true;
      bool moved = false;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected, "candidate_id mismatch rejects");
      check(!moved, "bound rejection moves nothing");
    }
    plan::ApplyRequest stale;
    stale.current = cur;
    stale.desired = want;
    stale.reservation = reservation_for(want.candidate_id, 10ull << 30, 6);
    stale.quote = quote_for(want.candidate_id, 6, 10ull << 30);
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

  {  // Missing authoritative pre-move state moves nothing.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    req.move_requested = true;
    req.quiescent = true;
    bool moved = false;
    plan::ApplyBackend b = ok_backend(cur, want, 7);
    b.snapshot = nullptr;
    b.move = [&moved] {
      moved = true;
      return 0;
    };
    check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected, "missing backend snapshot rejects");
    check(!moved, "no authoritative state moves nothing");
  }

  {  // Missing verifiers refuse before moving.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    for (const int missing : {0, 1}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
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
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected, "missing verifier refuses");
      check(!moved, "missing verifier moves nothing");
    }
  }

  {  // Retryable refusal, unverifiable old, missing budget.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    for (const int rc : {1, 2}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [rc] { return rc; };
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected, "retryable refusal rejects");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [] { return 1; };
      b.verify_old = [] { return false; };
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::isolated, "unverifiable old isolates");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend missing = ok_backend(cur, want, 7);
      missing.snapshot = [cur]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.epoch = 7;
        s.quote_id = quote_for(cur.candidate_id, 7, cur.device_bytes).quote_id;
        s.candidate = cur;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
        return s;
      };
      check(plan::apply_candidate(req, missing).status == plan::ApplyStatus::rejected, "missing budget refuses");
    }
  }

  {  // Invalid, insufficient, non-quiescent.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest bad;
    bad.current = cur;
    bad.desired = want;
    bad.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    bad.reservation.valid = false;
    bad.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    bad.move_requested = true;
    bad.quiescent = true;
    check(plan::apply_candidate(bad, ok_backend(cur, want, 7)).status == plan::ApplyStatus::rejected,
          "invalid reservation rejects");
    plan::ApplyRequest short_req;
    short_req.current = cur;
    short_req.desired = want;
    short_req.reservation = reservation_for(want.candidate_id, 1ull << 30, 7);
    short_req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    short_req.move_requested = true;
    short_req.quiescent = true;
    check(plan::apply_candidate(short_req, ok_backend(cur, want, 7)).status == plan::ApplyStatus::rejected,
          "insufficient device rejects");
    plan::ApplyRequest noisy;
    noisy.current = cur;
    noisy.desired = want;
    noisy.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    noisy.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    noisy.move_requested = true;
    noisy.quiescent = false;
    bool moved = false;
    plan::ApplyBackend nb = ok_backend(cur, want, 7);
    nb.move = [&moved] {
      moved = true;
      return 0;
    };
    check(plan::apply_candidate(noisy, nb).status == plan::ApplyStatus::rejected, "non-quiescent rejects");
    check(!moved, "non-quiescent moves nothing");
  }

  {  // Full return_later lifecycle.
    const auto split = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest waiting;
    waiting.current = split;
    waiting.desired = split;
    waiting.reservation = reservation_for(split.candidate_id, 10ull << 30, 7);
    waiting.quote = quote_for(split.candidate_id, 7, 10ull << 30);
    waiting.move_requested = false;
    waiting.another_request_open = true;
    plan::ApplyBackend wb = ok_backend(split, split, 7);
    bool moved = false;
    wb.move = [&moved] {
      moved = true;
      return 0;
    };
    const plan::ApplyResult w = plan::apply_candidate(waiting, wb);
    check(w.status == plan::ApplyStatus::return_later, "open request defers return");
    check(!moved, "return_later moves nothing yet");
    check(w.return_reserved, "return_later keeps fence");
    const plan::ApplyResult retry = plan::settle_return(waiting, ok_backend(split, split, 7));
    check(retry.status == plan::ApplyStatus::return_later && retry.return_reserved, "settle retry stays return_later");
    plan::ApplyRequest closing = waiting;
    closing.another_request_open = false;
    closing.quiescent = true;
    const auto restored = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    closing.desired = restored;
    closing.reservation = reservation_for(restored.candidate_id, 12ull << 30, 7);
    closing.quote = quote_for(restored.candidate_id, 7, 12ull << 30);
    plan::ApplyBackend cb = ok_backend(split, restored, 7);
    const plan::ApplyResult done = plan::settle_return(closing, cb);
    check(done.status == plan::ApplyStatus::applied, "last close plus physical return applies");
    check(!done.return_reserved, "settlement releases fence");
    check(done.active.candidate_id == restored.candidate_id, "settlement publishes restored");
    plan::ApplyBackend torn = ok_backend(split, restored, 7);
    torn.verify_new = [] { return false; };
    check(plan::settle_return(closing, torn).status == plan::ApplyStatus::isolated, "torn return isolates");
  }

  {  // Pre-open validation.
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    plan::ApplyRequest under;
    under.current = cur;
    under.desired = want;
    under.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    under.reservation.pre_open = true;
    under.reservation.committed_sessions = 0;
    under.reservation.return_bytes = 0;
    under.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    under.quote->pre_open = true;
    under.quote->max_ctx = 8192;
    under.quote->return_bytes = 1ull << 30;
    bind_canonical_quote(&under);
    under.move_requested = true;
    under.quiescent = true;
    check(plan::apply_candidate(under, ok_backend(cur, want, 7, 32ull << 30, 1, under.quote->quote_id)).status ==
              plan::ApplyStatus::rejected,
          "under-reserved pre-open rejects");
    plan::ApplyRequest full;
    full.current = cur;
    full.desired = want;
    full.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    full.reservation.pre_open = true;
    full.reservation.committed_sessions = 1;
    full.reservation.full_context_tokens = 8192;
    full.reservation.full_context_bytes = 4ull << 30;
    full.reservation.return_bytes = 1ull << 30;
    full.reservation.device_bytes = 20ull << 30;
    full.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    full.quote->pre_open = true;
    full.quote->max_ctx = 8192;
    full.quote->committed_sessions = 1;
    full.quote->return_bytes = 1ull << 30;
    full.quote->session.device_bytes = 1ull << 30;
    full.quote->workspace_bytes = 0;
    bind_canonical_quote(&full);
    full.move_requested = true;
    full.quiescent = true;
    check(plan::apply_candidate(full, ok_backend(cur, want, 7, 32ull << 30, 1, full.quote->quote_id)).status ==
              plan::ApplyStatus::applied,
          "fully fenced pre-open applies");
  }

  {  // Isolated: negative ABI error.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    req.move_requested = true;
    req.quiescent = true;
    plan::ApplyBackend b = ok_backend(cur, want, 7);
    b.move = [] { return -3; };
    check(plan::apply_candidate(req, b).status == plan::ApplyStatus::isolated, "negative ABI error isolates");
  }

  {  // Untrusted hints never publish: early rejects stay empty, post-readback rejects carry authoritative state.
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
    late.quote = quote_for(want.candidate_id, 6, 10ull << 30);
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
    fenced.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    fenced.move_requested = false;
    fenced.quiescent = true;
    fenced.another_request_open = false;
    plan::ApplyBackend b = ok_backend(cur, want, 7);
    const plan::ApplyResult r = plan::apply_candidate(fenced, b);
    check(r.status == plan::ApplyStatus::applied, "fenced no-move settles via physical return");
    check(r.published_epoch == 8, "delegation performs physical move (epoch strictly advances)");
    check(!r.return_reserved, "delegation releases only after physical return");
    plan::ApplyRequest mismatch = fenced;
    mismatch.reservation.return_bytes = 0;
    plan::ApplyBackend other = ok_backend(candidate("OTHER", 9ull << 30), want, 7);
    check(plan::apply_candidate(mismatch, other).status == plan::ApplyStatus::rejected,
          "unfenced no-move with mismatched backend active rejects");
  }

  {  // Unexpected rc and post-move mismatch isolate.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    for (const int rc : {3, 99}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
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
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, candidate("WRONG", 10ull << 30), 7);
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::isolated,
            "post-move candidate mismatch isolates");
    }
  }

  {  // Pre-open with 1 byte for full_context_bytes or return_bytes when quote requires real sizes.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest tiny_ctx;
    tiny_ctx.current = cur;
    tiny_ctx.desired = want;
    tiny_ctx.reservation = reservation_for(want.candidate_id, 20ull << 30, 7);
    tiny_ctx.reservation.pre_open = true;
    tiny_ctx.reservation.committed_sessions = 1;
    tiny_ctx.reservation.full_context_tokens = 8192;
    tiny_ctx.reservation.full_context_bytes = 1;
    tiny_ctx.reservation.return_bytes = 1ull << 30;
    tiny_ctx.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    tiny_ctx.quote->pre_open = true;
    tiny_ctx.quote->max_ctx = 8192;
    tiny_ctx.quote->committed_sessions = 1;
    tiny_ctx.quote->return_bytes = 1ull << 30;
    tiny_ctx.quote->session.device_bytes = 1ull << 30;
    bind_canonical_quote(&tiny_ctx);
    tiny_ctx.move_requested = true;
    tiny_ctx.quiescent = true;
    check(plan::apply_candidate(tiny_ctx, ok_backend(cur, want, 7, 32ull << 30, 1, tiny_ctx.quote->quote_id)).status ==
              plan::ApplyStatus::rejected,
          "1-byte full_context_bytes rejects");
    plan::ApplyRequest tiny_ret;
    tiny_ret.current = cur;
    tiny_ret.desired = want;
    tiny_ret.reservation = reservation_for(want.candidate_id, 20ull << 30, 7);
    tiny_ret.reservation.pre_open = true;
    tiny_ret.reservation.committed_sessions = 1;
    tiny_ret.reservation.full_context_tokens = 8192;
    tiny_ret.reservation.full_context_bytes = 4ull << 30;
    tiny_ret.reservation.return_bytes = 1;
    tiny_ret.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    tiny_ret.quote->pre_open = true;
    tiny_ret.quote->max_ctx = 8192;
    tiny_ret.quote->committed_sessions = 1;
    tiny_ret.quote->return_bytes = 1ull << 30;
    tiny_ret.quote->session.device_bytes = 1ull << 30;
    bind_canonical_quote(&tiny_ret);
    tiny_ret.move_requested = true;
    tiny_ret.quiescent = true;
    check(plan::apply_candidate(tiny_ret, ok_backend(cur, want, 7, 32ull << 30, 1, tiny_ret.quote->quote_id)).status ==
              plan::ApplyStatus::rejected,
          "1-byte return_bytes rejects");
  }

  {  // Missing host readbacks, host shortfall, unchanged epoch, quiescent barrier, missing post-move budgets.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.reservation.host_pinned_bytes = 8ull << 30;
      req.quote = quote_for(want.candidate_id, 7, 1ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.snapshot = [cur]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.epoch = 7;
        s.quote_id = quote_for(cur.candidate_id, 7, cur.device_bytes).quote_id;
        s.candidate = cur;
        s.device_free = 32ull << 30;
        s.host_pageable_free = 16ull << 30;
        return s;
      };
      bool moved = false;
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected, "missing pinned readback rejects");
      check(!moved, "missing pinned moves nothing");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.reservation.host_pinned_bytes = 20ull << 30;
      req.quote = quote_for(want.candidate_id, 7, 1ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      check(plan::apply_candidate(req, ok_backend(cur, want, 7)).status == plan::ApplyStatus::rejected,
            "pinned exceeding backend rejects");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      // Force unchanged epoch: after reports same pre epoch.
      b.snapshot = [cur, want, moved = std::make_shared<bool>(false)]() mutable
          -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.epoch = 7;
        s.quote_id = quote_for(want.candidate_id, 7, want.device_bytes).quote_id;
        s.candidate = *moved ? want : cur;
        s.device_free = 32ull << 30;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
        return s;
      };
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::isolated,
            "unchanged epoch after move isolates");
    }
    {
      const auto split = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
      plan::ApplyRequest req;
      req.current = split;
      req.desired = split;
      req.reservation = reservation_for(split.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(split.candidate_id, 7, 10ull << 30);
      req.move_requested = false;
      req.another_request_open = false;
      req.quiescent = false;
      bool moved = false;
      plan::ApplyBackend b = ok_backend(split, split, 7);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      const plan::ApplyResult r = plan::settle_return(req, b);
      check(r.status == plan::ApplyStatus::rejected, "non-quiescent settle rejects");
      check(!moved, "non-quiescent settle moves nothing");
      check(r.return_reserved, "non-quiescent settle keeps fence");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b2 = ok_backend(cur, want, 7);
      bool first = true;
      b2.snapshot = [cur, want, &first]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        if (first) {
          first = false;
          s.epoch = 7;
          s.quote_id = quote_for(cur.candidate_id, 7, cur.device_bytes).quote_id;
          s.candidate = cur;
          s.device_free = 32ull << 30;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
        } else {
          s.epoch = 8;
          s.quote_id = quote_for(want.candidate_id, 8, want.device_bytes).quote_id;
          s.candidate = want;
          s.device_free = 32ull << 30;
          s.host_pinned_free = std::nullopt;
          s.host_pageable_free = 16ull << 30;
        }
        return s;
      };
      const plan::ApplyResult r = plan::apply_candidate(req, b2);
      check(r.status == plan::ApplyStatus::isolated, "post-move missing host budget isolates");
      check(r.return_reserved, "isolated keeps fence");
    }
    {
      // settle_return rejects under-reserved host/quote without moving.
      const auto split = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
      plan::ApplyRequest req;
      req.current = split;
      req.desired = split;
      req.reservation = reservation_for(split.candidate_id, 1ull << 30, 7);
      req.quote = quote_for(split.candidate_id, 7, 10ull << 30);
      req.move_requested = false;
      req.another_request_open = false;
      req.quiescent = true;
      bool moved = false;
      plan::ApplyBackend b = ok_backend(split, split, 7);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      check(plan::settle_return(req, b).status == plan::ApplyStatus::rejected,
            "settle under-reserved device rejects without moving");
      check(!moved, "settle under-reserved moves nothing");
    }
    {
      // settle_return rejects host-readback shortfall without moving.
      const auto split = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
      plan::ApplyRequest req;
      req.current = split;
      req.desired = split;
      req.reservation = reservation_for(split.candidate_id, 10ull << 30, 7);
      req.reservation.host_pinned_bytes = 20ull << 30;
      req.quote = quote_for(split.candidate_id, 7, 1ull << 30);
      req.move_requested = false;
      req.another_request_open = false;
      req.quiescent = true;
      bool moved = false;
      plan::ApplyBackend b = ok_backend(split, split, 7);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      check(plan::settle_return(req, b).status == plan::ApplyStatus::rejected,
            "settle pinned shortfall rejects without moving");
      check(!moved, "settle shortfall moves nothing");
    }
    {
      // Unfenced no-move missing budget rejects (not isolates), nothing moved.
      const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
      const auto want = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 12ull << 30, 7);
      req.reservation.return_bytes = 0;
      req.quote = quote_for(want.candidate_id, 7, 12ull << 30);
      req.quote->return_bytes = std::nullopt;
      bind_canonical_quote(&req);
      req.move_requested = false;
      req.another_request_open = false;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.snapshot = [cur, qid = req.quote->quote_id]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.epoch = 7;
        s.quote_id = qid;
        s.candidate = cur;
        s.device_free = std::nullopt;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
        return s;
      };
      bool moved = false;
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected, "unfenced no-move missing budget rejects");
      check(!moved, "unfenced missing budget moves nothing");
    }
  }

  {  // Scope decision: borrowing is refused in PR 2 before moving anything.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    for (const std::string& target : {std::string("experts:0"), std::string("")}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.quote->borrow_target = target;
      req.move_requested = true;
      req.quiescent = true;
      bool moved = false;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected, "borrowing candidate rejects in PR 2");
      check(r.reason.find("borrowing is not supported in PR 2") != std::string::npos,
            "borrow rejection names PR 2 deferral");
      check(!moved, "borrow rejection moves nothing");
      check(r.active.candidate_id.empty() && r.published_epoch == 0,
            "borrow rejection leaves published state clean");
    }
  }

  {  // Explicit sole-request barrier: quiescent defaults false, barrier_held mandatory pre & post move.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    {  // Default-constructed ApplyRequest has quiescent == false -> rejected, moves nothing.
      plan::ApplyRequest def;
      check(!def.quiescent, "ApplyRequest::quiescent defaults to false");
      def.current = cur;
      def.desired = want;
      def.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      def.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      def.move_requested = true;
      bool moved = false;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      check(plan::apply_candidate(def, b).status == plan::ApplyStatus::rejected,
            "default ApplyRequest (quiescent=false) rejects");
      check(!moved, "default ApplyRequest moves nothing");
    }
    {  // Missing barrier_held callback -> rejected, moves nothing.
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      bool moved = false;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.barrier_held = nullptr;
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected,
            "missing barrier_held callback rejects");
      check(!moved, "missing barrier_held moves nothing");
    }
    {  // barrier_held() == false pre-move -> rejected, moves nothing.
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      bool moved = false;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.barrier_held = [] { return false; };
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected,
            "unheld barrier pre-move rejects");
      check(!moved, "unheld barrier pre-move moves nothing");
    }
    {  // barrier_held() drops mid-move (true before move, false after move) -> isolated, fence intact.
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      auto moved = std::make_shared<bool>(false);
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.move = [moved] {
        *moved = true;
        return 0;
      };
      b.barrier_held = [moved] { return !*moved; };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::isolated, "barrier dropped mid-move isolates");
      check(r.return_reserved, "barrier dropped mid-move keeps fence intact");
    }
    {  // Same mid-move barrier drop in settle_return -> isolated, fence intact.
      const auto split = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
      const auto restored = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
      plan::ApplyRequest closing;
      closing.current = split;
      closing.desired = restored;
      closing.reservation = reservation_for(restored.candidate_id, 12ull << 30, 7);
      closing.quote = quote_for(restored.candidate_id, 7, 12ull << 30);
      closing.move_requested = false;
      closing.another_request_open = false;
      closing.quiescent = true;
      auto moved = std::make_shared<bool>(false);
      plan::ApplyBackend b = ok_backend(split, restored, 7);
      b.move = [moved] {
        *moved = true;
        return 0;
      };
      b.barrier_held = [moved] { return !*moved; };
      const plan::ApplyResult r = plan::settle_return(closing, b);
      check(r.status == plan::ApplyStatus::isolated, "barrier dropped mid-settle isolates");
      check(r.return_reserved, "barrier dropped mid-settle keeps fence intact");
    }
  }

  {  // Pre-open committed session count bound to backend snapshot load requirement + settle_return rejects pre_open.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    auto make_preopen = [&](int quote_sessions, int res_sessions, uint64_t ctx_bytes, uint64_t dev_bytes) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, dev_bytes, 7);
      req.reservation.pre_open = true;
      req.reservation.committed_sessions = res_sessions;
      req.reservation.full_context_tokens = 8192;
      req.reservation.full_context_bytes = ctx_bytes;
      req.reservation.return_bytes = 1ull << 30;
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.quote->pre_open = true;
      req.quote->max_ctx = 8192;
      req.quote->committed_sessions = quote_sessions;
      req.quote->return_bytes = 1ull << 30;
      req.quote->session.device_bytes = 1ull << 30;
      bind_canonical_quote(&req);
      req.move_requested = true;
      req.quiescent = true;
      return req;
    };
    {  // Snapshot requires 4 sessions; caller claims 1 (quote=1 or quote=4) -> rejected, moves nothing.
      for (const int q_sess : {1, 4}) {
        plan::ApplyRequest under = make_preopen(q_sess, 1, 1ull << 30, 11ull << 30);
        bool moved = false;
        plan::ApplyBackend b = ok_backend(cur, want, 7, 32ull << 30, /*committed_sessions=*/4, under.quote->quote_id);
        b.move = [&moved] {
          moved = true;
          return 0;
        };
        check(plan::apply_candidate(under, b).status == plan::ApplyStatus::rejected,
              "pre-open under-reserved below snapshot committed_sessions=4 rejects");
        check(!moved, "under-reserved pre-open moves nothing");
      }
      // Reserving for all 4 sessions applies cleanly.
      plan::ApplyRequest full4 = make_preopen(4, 4, 4ull << 30, 14ull << 30);
      const plan::ApplyResult r =
          plan::apply_candidate(full4, ok_backend(cur, want, 7, 32ull << 30, /*committed_sessions=*/4,
                                                  full4.quote->quote_id));
      check(r.status == plan::ApplyStatus::applied, "pre-open reserving all 4 required sessions applies");
    }
    {  // settle_return rejects pre_open.
      plan::ApplyRequest pre = make_preopen(1, 1, 1ull << 30, 11ull << 30);
      check(plan::settle_return(pre, ok_backend(cur, want, 7, 32ull << 30, 1, pre.quote->quote_id)).status ==
                plan::ApplyStatus::rejected,
            "settle_return rejects pre_open reservation");
    }
    {  // L4 rejects pre_open mismatch between quote and reservation.
      plan::ApplyRequest q_false_r_true = make_preopen(4, 4, 4ull << 30, 14ull << 30);
      q_false_r_true.quote->pre_open = false;
      bind_canonical_quote(&q_false_r_true);
      check(plan::apply_candidate(q_false_r_true, ok_backend(cur, want, 7, 32ull << 30, 4, q_false_r_true.quote->quote_id))
                    .status == plan::ApplyStatus::rejected,
            "L4 rejects reservation.pre_open=true with quote.pre_open=false");

      plan::ApplyRequest q_true_r_false;
      q_true_r_false.current = cur;
      q_true_r_false.desired = want;
      q_true_r_false.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      q_true_r_false.reservation.pre_open = false;
      q_true_r_false.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      q_true_r_false.quote->pre_open = true;
      q_true_r_false.quote->committed_sessions = 4;
      bind_canonical_quote(&q_true_r_false);
      q_true_r_false.move_requested = true;
      q_true_r_false.quiescent = true;
      check(plan::apply_candidate(q_true_r_false, ok_backend(cur, want, 7, 32ull << 30, 4, q_true_r_false.quote->quote_id))
                    .status == plan::ApplyStatus::rejected,
            "L4 rejects reservation.pre_open=false with quote.pre_open=true");
    }
  }

  {  // Full-span barrier verification: barrier released inside pre-move, post-move, or unfenced snapshot.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    {  // Barrier released inside pre-move snapshot() -> rejected, move() never called.
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      bool held = true;
      bool moved = false;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      b.barrier_held = [&held] { return held; };
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      auto orig_snap = b.snapshot;
      b.snapshot = [&held, orig_snap]() {
        held = false;
        return orig_snap();
      };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected,
            "barrier released inside pre-move snapshot rejects");
      check(!moved, "barrier lost during pre-move snapshot never calls move");
    }
    {  // Barrier released inside post-move snapshot() on apply_candidate -> isolated, keeps fence, never applied.
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      bool held = true;
      bool moved = false;
      plan::ApplyBackend b;
      b.verify_old = [] { return true; };
      b.verify_new = [] { return true; };
      b.barrier_held = [&held] { return held; };
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      b.snapshot = [cur, want, &held, &moved]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.epoch = moved ? 8 : 7;
        s.candidate = moved ? want : cur;
        s.quote_id = quote_for(s.candidate.candidate_id, s.epoch, s.candidate.device_bytes).quote_id;
        s.device_free = 32ull << 30;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
        if (moved) held = false;  // release barrier inside post-move snapshot()
        return s;
      };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::isolated,
            "barrier released inside post-move snapshot isolates (never publishes applied)");
      check(r.return_reserved, "post-move snapshot barrier loss keeps return fence intact");
    }
    {  // Barrier released inside post-move snapshot() on settle_return -> isolated, keeps fence.
      const auto split = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
      const auto restored = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
      plan::ApplyRequest closing;
      closing.current = split;
      closing.desired = restored;
      closing.reservation = reservation_for(restored.candidate_id, 12ull << 30, 7);
      closing.quote = quote_for(restored.candidate_id, 7, 12ull << 30);
      closing.move_requested = false;
      closing.another_request_open = false;
      closing.quiescent = true;
      bool held = true;
      bool moved = false;
      plan::ApplyBackend b;
      b.verify_old = [] { return true; };
      b.verify_new = [] { return true; };
      b.barrier_held = [&held] { return held; };
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      b.snapshot = [split, restored, &held, &moved]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.epoch = moved ? 8 : 7;
        s.candidate = moved ? restored : split;
        s.quote_id = quote_for(s.candidate.candidate_id, s.epoch, s.candidate.device_bytes).quote_id;
        s.device_free = 32ull << 30;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
        if (moved) held = false;  // release barrier inside post-move snapshot()
        return s;
      };
      const plan::ApplyResult r = plan::settle_return(closing, b);
      check(r.status == plan::ApplyStatus::isolated,
            "settle_return: barrier released inside post-move snapshot isolates");
      check(r.return_reserved, "settle_return: post-move snapshot barrier loss keeps fence intact");
    }
    {  // Barrier released inside unfenced no-move snapshot() -> rejected, never applied.
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = cur;
      req.reservation = reservation_for(cur.candidate_id, 12ull << 30, 7);
      req.reservation.return_bytes = 0;
      req.quote = quote_for(cur.candidate_id, 7, 12ull << 30);
      req.quote->return_bytes = std::nullopt;
      bind_canonical_quote(&req);
      req.move_requested = false;
      req.another_request_open = false;
      req.quiescent = true;
      bool held = true;
      plan::ApplyBackend b = ok_backend(cur, cur, 7, 32ull << 30, 1, req.quote->quote_id, req.quote->quote_id);
      b.barrier_held = [&held] { return held; };
      auto orig_snap = b.snapshot;
      b.snapshot = [&held, orig_snap]() {
        held = false;
        return orig_snap();
      };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected,
            "unfenced no-move: barrier released inside snapshot rejects (never applies)");
    }
  }

  {  // Single coherent snapshot: post-move snapshot publishes all fields atomically from one snapshot.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
    req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
    req.move_requested = true;
    req.quiescent = true;
    auto moved = std::make_shared<bool>(false);
    int snapshot_calls = 0;
    plan::ApplyBackend b;
    b.move = [moved] {
      *moved = true;
      return 0;
    };
    b.verify_old = [] { return true; };
    b.verify_new = [] { return true; };
    b.barrier_held = [] { return true; };
    b.snapshot = [cur, want, moved, &snapshot_calls]() -> std::optional<plan::ApplyBackend::Snapshot> {
      ++snapshot_calls;
      plan::ApplyBackend::Snapshot s;
      if (!*moved) {
        s.epoch = 7;
        s.candidate = cur;
        s.quote_id = quote_for(cur.candidate_id, 7, cur.device_bytes).quote_id;
        s.device_free = 32ull << 30;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
      } else {
        s.epoch = 9;
        s.candidate = want;
        s.quote_id = quote_for(want.candidate_id, 9, want.device_bytes).quote_id;
        s.device_free = 21ull << 30;
        s.host_pinned_free = 11ull << 30;
        s.host_pageable_free = 13ull << 30;
      }
      return s;
    };
    const plan::ApplyResult r = plan::apply_candidate(req, b);
    check(r.status == plan::ApplyStatus::applied, "single coherent snapshot applies");
    check(snapshot_calls == 2, "exactly one snapshot before move and one after move");
    check(r.published_epoch == 9 && r.active.candidate_id == want.candidate_id &&
              r.published_device_free == (21ull << 30) && r.published_host_pinned_free &&
              *r.published_host_pinned_free == (11ull << 30) && r.published_host_pageable_free &&
              *r.published_host_pageable_free == (13ull << 30),
          "all published fields come atomically from the single post-move snapshot");
  }

  {  // Round 4: Immutable quote_id binding across L2->L4 apply_candidate and settle_return.
    const auto cur = candidate("L8/E4/D2048/H0/S1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024", 10ull << 30);

    // 1. Missing q.quote_id or missing reservation.quote_id refuses before moving.
    {
      plan::ApplyRequest no_qq;
      no_qq.current = cur;
      no_qq.desired = want;
      no_qq.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      no_qq.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      no_qq.quote->quote_id.clear();
      no_qq.move_requested = true;
      no_qq.quiescent = true;
      bool moved = false;
      auto b = ok_backend(cur, want, 7);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      check(plan::apply_candidate(no_qq, b).status == plan::ApplyStatus::rejected && !moved,
            "missing quote.quote_id refuses without moving");

      plan::ApplyRequest no_rq;
      no_rq.current = cur;
      no_rq.desired = want;
      no_rq.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      no_rq.reservation.quote_id.clear();
      no_rq.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      no_rq.move_requested = true;
      no_rq.quiescent = true;
      check(plan::apply_candidate(no_rq, b).status == plan::ApplyStatus::rejected && !moved,
            "missing reservation.quote_id refuses without moving");
    }

    // 2. Mutated max_ctx / committed_sessions / kv_copy_host breaking canonical quote_id refuses.
    {
      for (int which : {0, 1, 2}) {
        plan::ApplyRequest mut;
        mut.current = cur;
        mut.desired = want;
        mut.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
        mut.quote = quote_for(want.candidate_id, 7, 10ull << 30);
        if (which == 0) mut.quote->max_ctx = 16384;
        if (which == 1) mut.quote->committed_sessions = 3;
        if (which == 2) mut.quote->kv_copy_host = 2;
        mut.move_requested = true;
        mut.quiescent = true;
        bool moved = false;
        auto b = ok_backend(cur, want, 7);
        b.move = [&moved] {
          moved = true;
          return 0;
        };
        const auto res = plan::apply_candidate(mut, b);
        check(res.status == plan::ApplyStatus::rejected && !moved &&
                  res.reason.find("mutated quote_id") != std::string::npos,
              "mutating quote capacity scope without updating quote_id refuses");
      }
    }

    // 3. Reservation bound to 256B (4096-ctx) quote_id applied against 512B (8192-ctx) quote
    // with the same candidate_id and epoch refuses.
    {
      auto q_4k = quote_for(want.candidate_id, 7, 10ull << 30);
      q_4k.max_ctx = 4096;
      q_4k.session.device_bytes = 256;
      q_4k.quote_id = q_4k.canonical_quote_id();

      auto q_8k = quote_for(want.candidate_id, 7, 10ull << 30);
      q_8k.max_ctx = 8192;
      q_8k.session.device_bytes = 512;
      q_8k.quote_id = q_8k.canonical_quote_id();

      plan::ApplyRequest cross;
      cross.current = cur;
      cross.desired = want;
      cross.reservation = reservation_for(want.candidate_id, (10ull << 30) + 512, 7);
      cross.reservation.quote_id = q_4k.quote_id;
      cross.quote = q_8k;
      cross.move_requested = true;
      cross.quiescent = true;
      bool moved = false;
      auto b = ok_backend(cur, want, 7, 32ull << 30, 1, q_8k.quote_id);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      const auto res = plan::apply_candidate(cross, b);
      check(res.status == plan::ApplyStatus::rejected && !moved &&
                res.reason.find("reservation quote_id") != std::string::npos,
            "cross-bill reservation quote_id with same candidate_id and epoch refuses");
    }

    // 4. No-move path with mismatched before->quote_id refuses.
    {
      plan::ApplyRequest nomove;
      nomove.current = want;
      nomove.desired = want;
      nomove.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      nomove.reservation.return_bytes = 0;
      nomove.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      nomove.quote->return_bytes = std::nullopt;
      bind_canonical_quote(&nomove);
      nomove.move_requested = false;
      nomove.another_request_open = false;
      nomove.quiescent = true;
      auto b = ok_backend(want, want, 7, 32ull << 30, 1, nomove.quote->quote_id, std::string("Q|WRONG"));
      const auto res = plan::apply_candidate(nomove, b);
      check(res.status == plan::ApplyStatus::rejected &&
                res.reason.find("active quote_id") != std::string::npos,
            "no-move path with mismatched backend quote_id refuses");
    }

    // 5. Post-move and post-settle snapshot with mismatched or empty after->quote_id isolates.
    {
      for (const std::string& bad_after : {std::string(""), std::string("Q|STALE")}) {
        plan::ApplyRequest req;
        req.current = cur;
        req.desired = want;
        req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
        req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
        req.move_requested = true;
        req.quiescent = true;
        const auto r_move = plan::apply_candidate(req, ok_backend(cur, want, 7, 32ull << 30, 1, bad_after));
        check(r_move.status == plan::ApplyStatus::isolated &&
                  r_move.reason.find("post-move backend quote_id mismatch") != std::string::npos,
              "post-move mismatched or empty quote_id isolates");

        req.move_requested = false;
        req.another_request_open = false;
        const auto r_settle = plan::settle_return(req, ok_backend(cur, want, 7, 32ull << 30, 1, bad_after));
        check(r_settle.status == plan::ApplyStatus::isolated &&
                  r_settle.reason.find("settle backend quote_id mismatch") != std::string::npos,
              "post-settle mismatched or empty quote_id isolates");
      }
    }

    // 6. Verified apply publishes published_quote_id == q.quote_id.
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30);
      req.move_requested = true;
      req.quiescent = true;
      const auto r = plan::apply_candidate(req, ok_backend(cur, want, 7, 32ull << 30, 1, req.quote->quote_id));
      check(r.status == plan::ApplyStatus::applied && r.published_quote_id == req.quote->quote_id,
            "verified apply publishes authoritative published_quote_id == q.quote_id");
    }
  }

  {  // Zero default behavior change.
    check(!plan::use_new_planner(), "default path: FLYX_USE_NEW_PLANNER off, entry not entered");
  }

  return flyx::test::finish("apply_candidate_test");
}
