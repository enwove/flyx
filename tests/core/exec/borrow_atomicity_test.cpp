// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Borrow/return atomicity fault matrix (Track D, CPU-only): every borrow or
// return placement change runs through L4 check_plan (pass-boundary
// pre-check) and apply_plan (move + full re-validation), ending in exactly
// one of applied / rejected / return_later / isolated. Each test injects one
// fault through the CPU fake backend and fails without its fix (the asserted
// reason strings exist only on the Track D paths).
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/exec/apply_candidate.h"
#include "core/exec/engine.h"
#include "core/plan/memory_table.h"
#include "core/session/session.h"
#include "tests/common/check.h"
#include "tests/common/borrow_test_helpers.h"
#include "tests/common/memory_table_test_adapter.h"

using namespace flyx;
using flyx::test::check;

// Links the shared CPU fake-backend fault hooks into this binary (same union
// the pre-rewrite borrow tests drove: fake_backend + fake_borrow).
namespace {
bool link_fake_backend_hooks() {
  flyx::test::fake_backend::ScopedFakeClock clock;
  (void)clock;
  (void)sizeof(flyx::test::fake_backend::g_free_vram);
  return true;
}
}  // namespace

namespace {

// One borrow round-trip on a CPU fake backend: base (resident) <-> borrowed
// (borrowed) splits, billed from live backend quotes. Mutable live state injects
// one fault per test; the L4 backend reports it through move / verify /
// barrier / snapshot exactly as the CUDA backend would.
struct BorrowRig {
  const std::string base_id;
  const std::string borrowed_id;
  const uint64_t upload = 100;
  const uint64_t workspace = 20;
  const uint64_t fence = 200;
  const uint64_t session = 50;
  std::shared_ptr<uint64_t> free_vram = std::make_shared<uint64_t>(1ull << 30);
  std::shared_ptr<uint64_t> version = std::make_shared<uint64_t>(0);
  // Live backend state (the fake device).
  std::string placement;
  uint64_t epoch = 1;
  std::string active_quote;
  bool barrier = true;
  int move_rc = 0;
  bool verify_new_ok = true;
  bool post_snapshot_ok = true;
  bool post_advance_epoch = true;
  int moves = 0;
  std::vector<std::string> log;
  test::FakeSizingProvider provider;
  plan::MemoryTable table;

  static std::string base_candidate() {
    return plan::format_candidate_id(2, 4, 2048, 0, 0, interfaces::PrefillOrder::pass_by_pass,
                                     interfaces::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
  }
  static std::string borrowed_candidate() {
    return plan::format_candidate_id(2, 2, 2048, 0, 0, interfaces::PrefillOrder::pass_by_pass,
                                     interfaces::ColdExpertPath::gpu_reads_ram,
                                     std::optional<std::string>("borrow"), 1024);
  }

  BorrowRig()
      : base_id(base_candidate()),
        borrowed_id(borrowed_candidate()),
        provider(make_provider()),
        table(make_table()) {
    placement = base_id;
  }

  test::FakeSizingProvider make_provider() const {
    test::FakeSizingProvider be;
    be.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = 600;
      return m;
    };
    be.seq_size = [this](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s{};
      s.device = session;
      s.device_positions = 2048;
      return s;
    };
    be.workspace_quote = [this](const plan::QuoteRequest& rq) -> std::optional<uint64_t> {
      return rq.rows_per_pass == 1024 ? workspace : uint64_t{0};
    };
    be.move_bytes = [this](const plan::QuoteRequest& rq) {
      using Out = std::pair<std::optional<uint64_t>, std::optional<uint64_t>>;
      if (!rq.current_candidate_id.has_value()) return Out{std::nullopt, std::nullopt};
      return Out{uint64_t{0}, upload};
    };
    return be;
  }

  std::optional<plan::MemoryTable::AvailableMemory> snap() const {
    plan::MemoryTable::AvailableMemory s;
    s.free_vram = *free_vram;
    s.pinned_host_budget = 16ull << 30;
    s.pageable_host_budget = 16ull << 30;
    s.total_host_budget = 32ull << 30;
    s.resource_version = *version;
    return s;
  }

  plan::MemoryTable make_table() const {
    plan::MemoryEntry e;
    e.layer = 0;
    e.expert = 0;
    e.kind = plan::MemoryEntry::Kind::moe_expert;
    // Two layers by five experts: covers the base (E4) and borrowed (E2)
    // quotes' bounds (gpu_layers = 2, experts <= 4).
    std::vector<plan::MemoryEntry> entries;
    for (int l = 0; l < 2; ++l) {
      for (int ex = 0; ex < 5; ++ex) {
        e.layer = l;
        e.expert = ex;
        entries.push_back(e);
      }
    }
    return plan::MemoryTable(plan::MemoryTable::ObservedSizing{}, std::move(entries));
  }

  flyx_seq_layout layout() const { return flyx_seq_layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0}; }

  // Issues a live L2 quote for the borrow (borrow_target set) or the settle
  // (borrow_target null, current = borrowed split).
  std::optional<plan::MemoryNeeded::CandidateQuote> quote(bool borrow) {
    plan::QuoteRequest rq;
    rq.layout = layout();
    rq.source_layout = layout();
    rq.gpu_layers = 2;
    rq.gpu_experts_per_layer = borrow ? 2 : 4;
    rq.rows_per_pass = borrow ? 1024 : 512;
    rq.kv_full_precision_rows = 0;
    rq.committed_sessions = 1;
    rq.borrow_target = borrow ? std::optional<std::string>("borrow") : std::nullopt;
    rq.current_candidate_id = borrow ? base_id : borrowed_id;
    rq.return_bytes = fence;
    table.set_observed_sizing(test::observe_for_requests(provider, {rq}, table.entries()));
    std::string err;
    const auto s1 = snap();
    const auto s2 = snap();
    auto q = table.memory_needed(rq, s1, &err, s2 ? &s2 : nullptr);
    if (!q || q->candidates.empty()) return std::nullopt;
    return q->candidates.front();
  }

  plan::MemoryReservation reserve(const plan::MemoryNeeded::CandidateQuote& q) const {
    const auto need = q.memory_to_reserve(nullptr, std::nullopt);
    plan::MemoryReservation r;
    r.candidate_id = q.candidate_id;
    r.quote_id = q.quote_id;
    r.quote_version = q.quote_version;
    r.device_bytes = need ? need->device_admission : 0;
    r.pinned_ram_bytes = need ? need->pinned : 0;
    r.pageable_ram_bytes = need ? need->pageable : 0;
    r.return_bytes = need ? need->return_fence : 0;
    r.committed_sessions = 1;
    r.valid = true;
    return r;
  }

  // L4 wiring over the fake device. another_open models a second request
  // holding the barrier; is_settle selects settle_return.
  plan::ApplyBackend l4(const plan::MemoryNeeded::CandidateQuote& q, const std::string& before_id, bool moved_state,
                        bool another_open) {
    plan::ApplyBackend b;
    b.memory_table = &table;
    b.verify_old = [this, before_id] { return placement == before_id; };
    b.verify_new = [this, q] { return verify_new_ok && placement == q.candidate_id; };
    b.barrier_held = [this] { return barrier; };
    auto moved = std::make_shared<bool>(moved_state);
    const std::string want = q.candidate_id;
    const std::string have = before_id;
    b.move = [this, moved, want] {
      log.push_back(std::string("move:") + placement + "->" + want);
      if (move_rc != 0) return move_rc;
      placement = want;
      *moved = true;
      ++moves;
      return 0;
    };
    b.snapshot = [this, moved, q, have, want]() -> std::optional<plan::ApplyBackend::Snapshot> {
      if (!post_snapshot_ok && *moved) return std::nullopt;
      plan::ApplyBackend::Snapshot s;
      s.quote_version = (*moved && post_advance_epoch) ? epoch + 1 : epoch;
      s.quote_id = q.quote_id;
      s.candidate.present = true;
      s.candidate.candidate_id = *moved ? want : have;
      s.candidate.device_bytes = q.device_bytes;
      s.device_free = *free_vram;
      s.host_pinned_free = 16ull << 30;
      s.host_pageable_free = 16ull << 30;
      s.host_total_free = 32ull << 30;
      s.committed_sessions = 1;
      return s;
    };
    return b;
  }

  plan::ApplyRequest ask(const plan::MemoryNeeded::CandidateQuote& q, const std::string& before_id, bool is_move,
                         bool another_open, bool quiescent = true) {
    plan::ApplyRequest r;
    r.current.present = true;
    r.current.candidate_id = before_id;
    r.current.device_bytes = 600;
    r.desired.present = true;
    r.desired.candidate_id = q.candidate_id;
    r.desired.device_bytes = q.device_bytes;
    r.reservation = reserve(q);
    r.quote = q;
    r.current_epoch = q.quote_version;
    r.move_requested = is_move;
    r.quiescent = quiescent;
    r.another_request_open = another_open;
    return r;
  }

  void sync_epoch(const plan::MemoryNeeded::CandidateQuote& q) {
    epoch = q.quote_version;
    active_quote = q.quote_id;
  }
};

}  // namespace

int main() {
  flyx::test::print_passes = true;
  check(link_fake_backend_hooks(), "borrow fault matrix links the shared CPU fake-backend hooks");

  {  // T-applied-borrow: full borrow + in-place return at the sole barrier.
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-applied: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    check(borrow->borrow_target.has_value(), "T-applied: borrow carries a borrow target");
    std::string err;
    check(rig.table.check_plan(borrow->quote_version, borrow->quote_id, rig.barrier, rig.snap(),
                               &err),
          "T-applied: pass-boundary check_plan pre-checks the borrow (" + err + ")");
    const auto res =
        plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false));
    check(res.status == plan::ApplyStatus::applied, "T-applied: borrow applies (" + res.reason + ")");
    check(res.active.candidate_id == rig.borrowed_id, "T-applied: exact borrowed split published");
    check(res.published_quote_version == borrow->quote_version + 1, "T-applied: epoch strictly advances");
    check((rig.log == std::vector<std::string>{"move:" + rig.base_id + "->" + rig.borrowed_id}),
          "T-applied: exactly one borrow move ran");
    check(!res.return_reserved, "T-applied: borrow releases the move fence");

    const auto back = rig.quote(false);
    check(back.has_value(), "T-applied: return quotes against the recorded split");
    if (back) {
      rig.sync_epoch(*back);
      const auto done =
          plan::settle_return(rig.ask(*back, rig.borrowed_id, true, false), rig.l4(*back, rig.borrowed_id, false, false));
      check(done.status == plan::ApplyStatus::applied, "T-applied: in-place return settles (" + done.reason + ")");
      check(done.active.candidate_id == rig.base_id, "T-applied: exact recorded split restored");
      check(!done.return_reserved, "T-applied: return releases its fence");
    }
  }

  {  // T-rejected-stale: the reservation epoch moved past the quote.
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-rejected-stale: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.epoch = borrow->quote_version + 1;  // backend moved on without L2
    const auto res =
        plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false));
    check(res.status == plan::ApplyStatus::rejected, "T-rejected-stale: stale epoch refuses");
    check(res.reason.find("stale quote epoch") != std::string::npos,
          "T-rejected-stale: refusal names the stale epoch (" + res.reason + ")");
    check(rig.moves == 0 && rig.placement == rig.base_id, "T-rejected-stale: nothing moved, old split verified intact");
  }

  {  // T-rejected-headroom: the settle peak exceeds live free.
    BorrowRig rig;
    *rig.free_vram = 150;  // upload 100 + workspace 20 + fence 200 = 320 > 150
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-rejected-headroom: borrow quotes (quoting is not admission)");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    const auto res =
        plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false));
    check(res.status == plan::ApplyStatus::rejected, "T-rejected-headroom: short peak refuses before moving");
    check(res.reason.find("device headroom short") != std::string::npos,
          "T-rejected-headroom: refusal names headroom, upload, workspace, growth, and return (" + res.reason + ")");
    check(rig.moves == 0, "T-rejected-headroom: nothing moved");
  }

  {  // T-rejected-stopped: the backend stopped moving mid-borrow (rc == 2).
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-rejected-stopped: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    rig.move_rc = 2;
    const auto res =
        plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false));
    check(res.status == plan::ApplyStatus::rejected, "T-rejected-stopped: stopped backend refuses per-decision");
    check(res.reason.find("rc=2") != std::string::npos,
          "T-rejected-stopped: refusal names the retryable refusal (" + res.reason + ")");
    check(rig.placement == rig.base_id, "T-rejected-stopped: old placement intact and verified");
    // No global kill: the table still quotes and validates the next candidate.
    rig.move_rc = 0;
    std::string err;
    check(rig.table.check_plan(borrow->quote_version, borrow->quote_id, rig.barrier, rig.snap(),
                               &err),
          "T-rejected-stopped: dyn stays on, the next candidate still validates (" + err + ")");
  }

  {  // T-refused-copy: a refused copy stops the move, pages as the tables say.
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-refused-copy: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    rig.move_rc = 1;  // request-open-style refusal: nothing moved
    const auto res =
        plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false));
    check(res.status == plan::ApplyStatus::rejected, "T-refused-copy: refused copy stops the move");
    check(res.reason.find("retryable refusal rc=1") != std::string::npos,
          "T-refused-copy: refusal names the refusal (" + res.reason + ")");
    check(rig.placement == rig.base_id && rig.moves == 0, "T-refused-copy: pages stay where the tables say");
  }

  {  // T-return-open: the return stays due while another request is open.
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-return-open: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    check(plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false))
                  .status == plan::ApplyStatus::applied,
          "T-return-open: borrow applies");
    const auto back = rig.quote(false);
    check(back.has_value(), "T-return-open: return quotes");
    if (!back) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*back);
    const auto res =
        plan::settle_return(rig.ask(*back, rig.borrowed_id, true, true), rig.l4(*back, rig.borrowed_id, false, true));
    check(res.status == plan::ApplyStatus::return_later, "T-return-open: open request defers the return");
    check(res.reason.find("another request open") != std::string::npos,
          "T-return-open: deferral names the open request (" + res.reason + ")");
    check(res.return_reserved, "T-return-open: return space stays reserved");
    check(rig.placement == rig.borrowed_id, "T-return-open: pages stay borrowed at the recorded split");
  }

  {  // T-settle-after-close: due while open, applied only after the last close.
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-settle-after-close: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    check(plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false))
                  .status == plan::ApplyStatus::applied,
          "T-settle-after-close: borrow applies");
    const auto back = rig.quote(false);
    check(back.has_value(), "T-settle-after-close: return quotes");
    if (!back) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*back);
    const auto due =
        plan::settle_return(rig.ask(*back, rig.borrowed_id, true, true), rig.l4(*back, rig.borrowed_id, false, true));
    check(due.status == plan::ApplyStatus::return_later, "T-settle-after-close: still due while open");
    const auto done =
        plan::settle_return(rig.ask(*back, rig.borrowed_id, true, false), rig.l4(*back, rig.borrowed_id, false, false));
    check(done.status == plan::ApplyStatus::applied, "T-settle-after-close: applied after the last close");
    check(done.active.candidate_id == rig.base_id, "T-settle-after-close: exact recorded split restored");
    check(!done.return_reserved, "T-settle-after-close: fence released on settle");
  }

  {  // T-no-spend: admission sized into fenced return space refuses while due.
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-no-spend: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    check(plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false))
                  .status == plan::ApplyStatus::applied,
          "T-no-spend: borrow applies");
    // A new admission while the return is due: no move requested, another
    // request open, no return fenced for it.
    plan::QuoteRequest adm;
    adm.layout = rig.layout();
    adm.source_layout = rig.layout();
    adm.gpu_layers = 2;
    adm.gpu_experts_per_layer = 4;
    adm.rows_per_pass = 512;
    adm.committed_sessions = 1;
    adm.borrow_target = std::nullopt;
    adm.current_candidate_id = rig.borrowed_id;
    adm.return_bytes = 0;
    rig.table.set_observed_sizing(test::observe_for_requests(rig.provider, {adm}, rig.table.entries()));
    std::string adm_err;
    auto adm_q = rig.table.memory_needed(adm, rig.snap(), &adm_err);
    check(adm_q.has_value(), "T-no-spend: admission quotes (" + adm_err + ")");
    if (adm_q) {
      const auto& q = adm_q->candidates.front();
      plan::ApplyRequest areq = rig.ask(q, rig.borrowed_id, false, true);
      areq.reservation.return_bytes = 0;
      const auto res = plan::apply_candidate(areq, rig.l4(q, rig.borrowed_id, false, true));
      check(res.status == plan::ApplyStatus::rejected, "T-no-spend: admission into the fence refuses");
      check(res.reason.find("never spends return space") != std::string::npos,
            "T-no-spend: refusal names return space (" + res.reason + ")");
    }
  }

  {  // T-combo-deferral: a partial return during deferral keeps the recorded split.
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-combo-deferral: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    check(plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false))
                  .status == plan::ApplyStatus::applied,
          "T-combo-deferral: borrow applies");
    const auto back = rig.quote(false);
    check(back.has_value(), "T-combo-deferral: return quotes");
    if (!back) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*back);
    // First settle attempt: the backend holds the pages (partial return).
    rig.move_rc = 1;
    const auto partial =
        plan::settle_return(rig.ask(*back, rig.borrowed_id, true, true), rig.l4(*back, rig.borrowed_id, false, true));
    check(partial.status == plan::ApplyStatus::return_later, "T-combo-deferral: partial return stays due");
    check(partial.return_reserved && rig.placement == rig.borrowed_id,
          "T-combo-deferral: recorded split and fence survive the partial return");
    // Second attempt after the last close: the recorded split settles whole.
    rig.move_rc = 0;
    const auto done =
        plan::settle_return(rig.ask(*back, rig.borrowed_id, true, false), rig.l4(*back, rig.borrowed_id, false, false));
    check(done.status == plan::ApplyStatus::applied, "T-combo-deferral: recorded split settles after close");
    check(done.active.candidate_id == rig.base_id, "T-combo-deferral: exact split restored");
  }

  {  // T-yield: no mid-pass preemption; waiters admit only after the yield at
    // the next pass boundary (here: after the borrow settles).
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-yield: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    check(plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false))
                  .status == plan::ApplyStatus::applied,
          "T-yield: borrow applies");
    // A waiter arriving mid-borrow holds no barrier (the borrow owns it):
    // admission waits (another request open). After the settle, the waiter
    // holds the barrier and admits at the next pass boundary.
    plan::QuoteRequest waiter;
    waiter.layout = rig.layout();
    waiter.source_layout = rig.layout();
    waiter.gpu_layers = 2;
    waiter.gpu_experts_per_layer = 4;
    waiter.rows_per_pass = 512;
    waiter.committed_sessions = 1;
    waiter.borrow_target = std::nullopt;
    waiter.current_candidate_id = rig.borrowed_id;
    waiter.return_bytes = rig.fence;
    rig.table.set_observed_sizing(test::observe_for_requests(rig.provider, {waiter}, rig.table.entries()));
    auto waiter_q = rig.table.memory_needed(waiter, rig.snap(), nullptr);
    check(waiter_q.has_value(), "T-yield: waiter quotes");
    if (waiter_q) {
      const auto& q = waiter_q->candidates.front();
      rig.barrier = false;  // the borrow owns the barrier: the waiter holds none
      const auto early =
          plan::apply_candidate(rig.ask(q, rig.borrowed_id, true, true), rig.l4(q, rig.borrowed_id, false, true));
      check(early.status != plan::ApplyStatus::applied, "T-yield: no mid-pass preemption while borrowed");
      check(early.reason.find("barrier") != std::string::npos,
            "T-yield: waiter refusal names the barrier (" + early.reason + ")");
      rig.barrier = true;
      const auto back = rig.quote(false);
      check(back.has_value(), "T-yield: return quotes");
      if (back) {
        rig.sync_epoch(*back);
        check(plan::settle_return(rig.ask(*back, rig.borrowed_id, true, false),
                                  rig.l4(*back, rig.borrowed_id, false, false))
                      .status == plan::ApplyStatus::applied,
              "T-yield: borrow settles at the boundary");
        // Re-quoted in the settled world (current = base): admits, no move.
        plan::QuoteRequest late_req = waiter;
        late_req.current_candidate_id = rig.base_id;
        rig.table.set_observed_sizing(test::observe_for_requests(rig.provider, {late_req}, rig.table.entries()));
        auto late_q = rig.table.memory_needed(late_req, rig.snap(), nullptr);
        check(late_q.has_value(), "T-yield: waiter re-quotes after the yield");
        if (late_q) {
          const auto& lq = late_q->candidates.front();
          const auto late =
              plan::apply_candidate(rig.ask(lq, rig.base_id, false, false), rig.l4(lq, rig.base_id, false, false));
          check(late.status == plan::ApplyStatus::applied,
                "T-yield: waiter admits after the yield (" + late.reason + ")");
        }
      }
    }
  }

  {  // T-drain: submitted prefill work drains before a move.
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-drain: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    const auto res = plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false, false),
                                           rig.l4(*borrow, rig.base_id, false, false));
    check(res.status == plan::ApplyStatus::rejected, "T-drain: work in flight refuses the move");
    check(res.reason.find("quiescent") != std::string::npos, "T-drain: refusal names quiescence (" + res.reason + ")");
    check(rig.moves == 0, "T-drain: nothing moved before the drain");
  }

  {  // T-torn-move: copies_done fault mid-copy isolates (nothing committable).
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-torn-move: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    rig.move_rc = -5;  // mid-copy failure with pages standing
    rig.verify_new_ok = false;
    const auto res =
        plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false));
    check(res.status == plan::ApplyStatus::isolated, "T-torn-move: torn move isolates");
    check(res.reason.find("torn") != std::string::npos || res.reason.find("rc=") != std::string::npos,
          "T-torn-move: isolation names the torn move (" + res.reason + ")");
    check(rig.placement == rig.base_id, "T-torn-move: pages stay where the tables say");
  }

  {  // T-device-loss: context loss mid-move isolates; the load fails cleanly.
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-device-loss: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    rig.verify_new_ok = false;  // the device reports success but the state does not verify
    const auto res =
        plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false));
    check(res.status == plan::ApplyStatus::isolated, "T-device-loss: unverifiable state isolates");
    check(res.reason.find("torn or unverifiable") != std::string::npos,
          "T-device-loss: isolation names the unverifiable state (" + res.reason + ")");
  }

  {  // T-barrier-lost: the barrier drops between the move and the post-snapshot.
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-barrier-lost: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    auto backend = rig.l4(*borrow, rig.base_id, false, false);
    auto base_move = backend.move;
    auto tripped = std::make_shared<bool>(false);
    backend.move = [base_move, tripped] {
      const int rc = base_move();
      if (rc == 0) *tripped = true;
      return rc;
    };
    // Held through the move; lost at the post-move snapshot.
    backend.barrier_held = [tripped] { return !*tripped; };
    const auto res = plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), backend);
    check(res.status == plan::ApplyStatus::isolated, "T-barrier-lost: lost barrier isolates");
    check(res.reason.find("barrier lost") != std::string::npos,
          "T-barrier-lost: isolation names the lost barrier (" + res.reason + ")");
  }

  {  // T-split-unknown: pages match no candidate (negative rc, pages out).
    BorrowRig rig;
    const auto borrow = rig.quote(true);
    check(borrow.has_value(), "T-split-unknown: borrow quotes");
    if (!borrow) return flyx::test::finish("borrow_atomicity_test");
    rig.sync_epoch(*borrow);
    rig.move_rc = -3;  // landed at no split a count names
    const auto res =
        plan::apply_candidate(rig.ask(*borrow, rig.base_id, true, false), rig.l4(*borrow, rig.base_id, false, false));
    check(res.status == plan::ApplyStatus::isolated, "T-split-unknown: unknown split isolates, never plans_off");
    check(rig.placement == rig.base_id, "T-split-unknown: partial sequence resets to the verified split");
  }

  {  // T-lock-order (MANDATORY, deterministic): lock acquisition order is
    // borrow-then-session across open/admit/end/settle paths. No timing, no
    // stress: the order is recorded into bounded thread-local storage and
    // asserted exactly.
    // Note: Engine lives on the heap here (it is far too large for the
    // default 1 MB stack; elastic_load_test links /STACK:8MB for the same
    // reason).
    auto e = std::make_unique<Engine>();  // fresh, unloaded: mutexes usable with no backend
    {
      auto locks = e->acquire_borrow_session_locks(true);
      check(locks.borrow.owns_lock() && locks.session.owns_lock(), "T-lock-order: blocking acquire takes both");
      check(Engine::recorded_lock_order_for_test() == std::vector<std::string>{"borrow", "session"},
            "T-lock-order: blocking acquire orders borrow-then-session");
    }
    {
      auto locks = e->acquire_borrow_session_locks(false);
      check(locks.borrow.owns_lock() && locks.session.owns_lock(), "T-lock-order: try acquire takes both");
      check(Engine::recorded_lock_order_for_test() == std::vector<std::string>{"borrow", "session"},
            "T-lock-order: try acquire orders borrow-then-session");
    }
    {  // The full open_request admission path takes the same order (returns 0
      // unloaded: no borrow is priced, but the locks were taken in order).
      Session s(e.get());
      bool borrowed = false;
      std::string note;
      const auto rc = e->open_request(s, 0, 4096, true, &borrowed, &note);
      check(rc.has_value() && *rc == 0 && !borrowed, "T-lock-order: open_request runs unloaded without a borrow");
      check(Engine::recorded_lock_order_for_test() == std::vector<std::string>{"borrow", "session"},
            "T-lock-order: open_request orders borrow-then-session");
    }
    {  // Auto-shape path with a hand plan (including pass_rows < rows) and no --shape-*
      // runs under open_request's held borrow_mu_ without self-deadlocking.
      plan::HandPlan hp;
      hp.shape.rows = 32768;
      hp.shape.pass_rows = 8192;
      hp.shape.order = interfaces::ManifestOrder::layer_by_layer;
      hp.shape.sub_rows = 4096;
      e->set_hand_plan_for_test(hp);
      Session s(e.get());
      bool borrowed = false;
      std::string note;
      const auto rc = e->open_request(s, 0, 4096, true, &borrowed, &note);
      check(rc.has_value() && *rc == -1 && !note.empty(),
            "T-lock-order: open_request auto-shape without --shape-* runs without borrow_mu_ deadlock (" + note + ")");
      check(e->forced_shape_active(), "T-lock-order: auto-shape activated forced shape");
      const auto rep = e->forced_shape_report();
      check(rep.shape.width == 8192 && rep.shape.order == interfaces::PrefillOrder::layer_by_layer &&
                rep.shape.sub_rows == 4096 && rep.shape.decode == DecodeLayout::return_to_default,
            "T-lock-order: auto-shape adopted pass_rows=8192, order=layer_by_layer, sub_rows=4096");
      check(Engine::recorded_lock_order_for_test() == std::vector<std::string>{"borrow", "session"},
            "T-lock-order: auto-shape open_request preserved borrow-then-session lock order");
    }
  }

  {  // Track D backlog #5: per-layer cold-byte estimate on heterogeneous MoE layers (4 vs 8 experts).
    std::vector<uint8_t> buf0(400, 1);
    std::vector<uint8_t> buf1(800, 1);
    flyx_tensor_view t0{};
    t0.data = buf0.data();
    t0.nbytes = 400;
    flyx_tensor_view t1{};
    t1.data = buf1.data();
    t1.nbytes = 800;
    flyx_weight weights[2]{};
    weights[0].t = &t0;
    weights[1].t = &t1;
    flyx_block blocks[2]{};
    blocks[0].kind = FLYX_BLOCK_MOE;
    blocks[0].moe.n_experts = 4;
    blocks[0].moe.gate_up = 0;
    blocks[0].moe.down = -1;
    blocks[0].moe.gate = -1;
    blocks[0].moe.up = -1;
    blocks[1].kind = FLYX_BLOCK_MOE;
    blocks[1].moe.n_experts = 8;
    blocks[1].moe.gate_up = 1;
    blocks[1].moe.down = -1;
    blocks[1].moe.gate = -1;
    blocks[1].moe.up = -1;
    flyx_model_desc d{};
    d.blocks = blocks;
    d.n_blocks = 2;
    d.weights = weights;
    d.n_weights = 2;

    // Layer 0 has 4 experts (100 B/expert), Layer 1 has 8 experts (100 B/expert).
    // At gpu_experts_per_layer=4, ONLY layer 1 has cold experts: (8 - 4) * 100 = 400 B (NOT 800 B).
    check(estimate_borrow_cold_expert_bytes(d, 4, 2000) == 400,
          "heterogeneous 4-vs-8 MoE layers at gpu_experts=4 sums 400 cold bytes per layer");
    // At gpu_experts_per_layer=2: layer 0 contributes (4-2)*100=200 B + layer 1 (8-2)*100=600 B => 800 B.
    check(estimate_borrow_cold_expert_bytes(d, 2, 2000) == 800,
          "heterogeneous 4-vs-8 MoE layers at gpu_experts=2 sums 200 + 600 = 800 cold bytes");
    // Clamped to offload_total when offload_total < cold sum.
    check(estimate_borrow_cold_expert_bytes(d, 2, 500) == 500,
          "per-layer cold-byte estimate clamps at offload_total");
    // All experts resident or < 0 returns 0.
    check(estimate_borrow_cold_expert_bytes(d, 8, 2000) == 0 &&
              estimate_borrow_cold_expert_bytes(d, -1, 2000) == 0,
          "all experts resident or negative cap produces 0 cold bytes");
  }

  return flyx::test::finish("borrow_atomicity_test");
}
