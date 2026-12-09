// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <optional>
#include <string>

#include "core/exec/apply_candidate.h"
#include "core/exec/post_open_quotes.h"
#include "core/plan/plan_prices.h"
#include "core/plan/memory_table.h"
#include "tests/common/check.h"
#include "tests/common/borrow_test_helpers.h"
#include "tests/common/memory_table_test_adapter.h"

using namespace flyx;
using flyx::test::check;

namespace flyx::plan {
struct MemoryTableTestAccess {
  static MemoryTable make_shadow(MemoryTable::ObservedSizing obs, std::vector<MemoryEntry> entries = {}) {
    auto m = MemoryTable::make_shadow(std::move(obs));
    m.set_entries(std::move(entries));
    return m;
  }
  static bool shadow_only(const MemoryTable& t) { return t.shadow_only(); }
  static void advance_quote_version(MemoryTable& t) { t.advance_quote_version(); }
  static void set_epoch(MemoryTable& t, uint64_t v) {
    t.epoch_ = v;
    t.last_snapshot_.reset();
    t.issued_quotes_.clear();
    t.issued_requests_.clear();
    t.issued_quotes_epoch_ = v;
  }
  static void set_table_id(MemoryTable& t, uint64_t id) { t.memory_table_id_ = id; }
};
}  // namespace flyx::plan

namespace {

std::shared_ptr<test::ObservedMemoryTable> keep_table(std::shared_ptr<test::ObservedMemoryTable> tbl) {
  static std::vector<std::shared_ptr<test::ObservedMemoryTable>> pool;
  pool.push_back(tbl);
  return tbl;
}

plan::MemoryTable::AvailableMemory avail_snap(uint64_t dev, uint64_t pin, uint64_t page) {
  plan::MemoryTable::AvailableMemory s;
  s.free_vram = dev;
  s.free_vram_known = true;
  s.pinned_host_budget = pin;
  s.pageable_host_budget = page;
  s.total_host_budget = std::max(pin, page);
  return s;
}

plan::ChosenCandidate candidate(const std::string& id, uint64_t device_bytes) {
  plan::ChosenCandidate c;
  c.present = true;
  c.candidate_id = id;
  c.placement = plan::make_uniform_plan(1, true, 4, 1024);
  c.device_bytes = device_bytes;
  return c;
}

plan::MemoryNeeded::CandidateQuote quote_for(const std::string& id, uint64_t epoch, uint64_t device_bytes,
                                             std::optional<std::string> prior_candidate_id = std::nullopt) {
  plan::MemoryNeeded::CandidateQuote q;
  q.candidate_id = id;
  q.quote_version = epoch;
  int l = 8, e = 4, d = 2048, h = 0, s = 1024, r = 1024;
  if (std::sscanf(id.c_str(), "L%d/E%d/D%d/H%d/S%d/R%d", &l, &e, &d, &h, &s, &r) < 5) {
    l = 8;
    e = 4;
    d = 2048;
    h = 0;
    s = 1024;
    r = 1024;
  }
  q.rows_per_pass = r > 0 ? r : 1024;
  q.workspace_bytes = 0;
  q.workspace_quoted = true;
  q.qsa_decode_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic{
      0, plan::MemoryNeeded::CandidateQuote::Phase::decode,
      plan::MemoryNeeded::CandidateQuote::BytesPer::row,
      plan::MemoryNeeded::CandidateQuote::BytesCountedBy::estimate, ""};
  q.qsa_prefill_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic{
      0, plan::MemoryNeeded::CandidateQuote::Phase::prefill,
      plan::MemoryNeeded::CandidateQuote::BytesPer::row,
      plan::MemoryNeeded::CandidateQuote::BytesCountedBy::estimate, ""};
  q.device_bytes = device_bytes;
  q.pinned_ram_bytes = 0;
  q.pageable_ram_bytes = 0;
  q.session.device_bytes = 0;
  q.session.pinned_ram_bytes = 0;
  q.session.pageable_ram_bytes = 0;
  q.committed_sessions = 1;
  q.download_bytes = 0;
  q.upload_bytes = 0;
  q.return_bytes = 1ull << 30;
  q.max_ctx = 8192;
  q.gpu_layers = l;
  q.gpu_experts_per_layer = e;
  q.device_positions = d;
  q.hosted_copies = h;
  q.kv_full_precision_rows = s;
  q.prior_candidate_id = std::move(prior_candidate_id);
  q.quote_id = q.make_quote_id();
  return q;
}

const plan::MemoryTable* make_table_for_quote(const plan::MemoryNeeded::CandidateQuote& auth_q,
                                              uint64_t device_free = 32ull << 30) {
  test::FakeSizingProvider be;
  be.resource_snapshot = [device_free]() -> std::optional<plan::MemoryTable::AvailableMemory> {
    plan::MemoryTable::AvailableMemory s;
    s.free_vram = device_free;
    s.pinned_host_budget = 16ull << 30;
    s.pageable_host_budget = 16ull << 30;
    s.total_host_budget = 32ull << 30;
    return s;
  };
  be.main_model_memory = [auth_q](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
    plan::MemoryTable::MainModelMemory m;
    m.device_bytes = auth_q.device_bytes;
    m.pinned_ram_bytes = auth_q.pinned_ram_bytes;
    m.pageable_ram_bytes = auth_q.pageable_ram_bytes;
    return m;
  };
  be.seq_size = [auth_q](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
    flyx_seq_size s{};
    const bool is_prior = !req.current_candidate_id.has_value() && auth_q.prior_candidate_id.has_value() &&
                          *auth_q.prior_candidate_id != auth_q.candidate_id;
    s.device = is_prior ? (auth_q.session.device_bytes >= auth_q.session_growth_bytes
                               ? auth_q.session.device_bytes - auth_q.session_growth_bytes
                               : 0)
                        : auth_q.session.device_bytes;
    const uint64_t sess_pinned = is_prior ? 0 : auth_q.session.pinned_ram_bytes;
    const uint64_t sess_pageable = is_prior ? 0 : auth_q.session.pageable_ram_bytes;
    s.host = sess_pinned + sess_pageable;
    s.host_mapped = sess_pageable;
    s.device_positions = auth_q.device_positions;
    s.copies = auth_q.hosted_copies;
    s.strata_from = auth_q.kv_full_precision_rows;
    return s;
  };
  be.workspace_quote = [auth_q](const plan::QuoteRequest&) -> std::optional<uint64_t> {
    return auth_q.workspace_bytes;
  };
  be.move_bytes = [auth_q](const plan::QuoteRequest&) {
    return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{auth_q.download_bytes, auth_q.upload_bytes};
  };
  std::vector<plan::MemoryEntry> entries;
  const int n_layers = std::max(1, auth_q.gpu_layers);
  const int n_experts = std::max(0, auth_q.gpu_experts_per_layer);
  for (int l = 0; l < n_layers; ++l) {
    if (n_experts > 0) {
      for (int e = 0; e < n_experts; ++e) {
        plan::MemoryEntry me;
        me.layer = l;
        me.expert = e;
        me.kind = plan::MemoryEntry::Kind::moe_expert;
        me.location = plan::MemoryLocation::gpu;
        me.bytes = 1;
        entries.push_back(me);
      }
    } else {
      plan::MemoryEntry wl;
      wl.layer = l;
      wl.expert = -1;
      wl.kind = plan::MemoryEntry::Kind::whole_layer;
      wl.location = plan::MemoryLocation::gpu;
      wl.bytes = 1;
      entries.push_back(wl);
    }
  }
  std::shared_ptr<test::ObservedMemoryTable> tbl;
  if (auth_q.shadow_only) {
    plan::QuoteRequest sqr;
    sqr.layout = {auth_q.max_ctx, auth_q.device_positions, auth_q.kv_storage_method,
                  auth_q.kv_storage_method_value, auth_q.kv_host_copy_mode, auth_q.kv_full_precision_rows};
    sqr.gpu_layers = auth_q.gpu_layers;
    sqr.gpu_experts_per_layer = auth_q.gpu_experts_per_layer;
    sqr.rows_per_pass = auth_q.rows_per_pass;
    sqr.kv_full_precision_rows = auth_q.kv_full_precision_rows;
    sqr.order = auth_q.order;
    sqr.cold_path = auth_q.cold_path;
    sqr.committed_sessions = auth_q.committed_sessions;
    sqr.pre_open = auth_q.pre_open;
    sqr.return_bytes = auth_q.return_bytes;
    sqr.borrow_target = auth_q.borrow_target;
    sqr.current_candidate_id = auth_q.prior_candidate_id;
    sqr.source_layout = sqr.layout;
    auto obs = test::observe_for_requests(be, {sqr}, entries);
    tbl = std::make_shared<test::ObservedMemoryTable>(std::move(be), entries, plan::MemorySizeCalculator{},
                                                      std::vector<int>{}, /*shadow_only=*/true);
    tbl->mt.set_observed_sizing(obs);
  } else {
    tbl = std::make_shared<test::ObservedMemoryTable>(std::move(be), std::move(entries));
  }
  plan::MemoryTableTestAccess::set_table_id(tbl->mt, auth_q.memory_table_id);
  plan::MemoryTableTestAccess::set_epoch(tbl->mt, auth_q.quote_version);
  plan::QuoteRequest qr;
  qr.layout = {auth_q.max_ctx, auth_q.device_positions, auth_q.kv_storage_method,
               auth_q.kv_storage_method_value, auth_q.kv_host_copy_mode, auth_q.kv_full_precision_rows};
  qr.gpu_layers = auth_q.gpu_layers;
  qr.gpu_experts_per_layer = auth_q.gpu_experts_per_layer;
  qr.rows_per_pass = auth_q.rows_per_pass;
  qr.kv_full_precision_rows = auth_q.kv_full_precision_rows;
  qr.order = auth_q.order;
  qr.cold_path = auth_q.cold_path;
  qr.committed_sessions = auth_q.committed_sessions;
  qr.pre_open = auth_q.pre_open;
  qr.return_bytes = auth_q.return_bytes;
  qr.borrow_target = auth_q.borrow_target;
  qr.current_candidate_id = auth_q.prior_candidate_id;
  qr.source_layout = qr.layout;  // Track D Backlog #1: same-layout prior, named explicitly
  (void)tbl->memory_needed(qr, nullptr);
  return keep_table(tbl)->get();
}

plan::MemoryReservation reservation_for(const std::string& id, uint64_t device_bytes, uint64_t epoch,
                                        std::optional<std::string> prior_candidate_id = std::nullopt) {
  plan::MemoryReservation r;
  r.candidate_id = id;
  r.quote_id = quote_for(id, epoch, device_bytes, std::move(prior_candidate_id)).quote_id;
  r.device_bytes = device_bytes;
  r.pinned_ram_bytes = 0;
  r.pageable_ram_bytes = 0;
  r.return_bytes = 1ull << 30;
  r.quote_version = epoch;
  r.valid = true;
  return r;
}

void bind_canonical_quote(plan::ApplyRequest* req) {
  if (!req || !req->quote) return;
  req->quote->quote_id = req->quote->make_quote_id();
  req->reservation.quote_id = req->quote->quote_id;
}

// Backend with advancing epoch: pre-move reports pre_epoch/before, post-move
// reports pre_epoch+1/after with large budgets so headroom checks pass.
plan::ApplyBackend ok_backend(const plan::ChosenCandidate& before, const plan::ChosenCandidate& after,
                             uint64_t pre_epoch, uint64_t device_free = 32ull << 30,
                             int committed_sessions = 1,
                             std::optional<std::string> after_quote_id = std::nullopt,
                             std::optional<std::string> before_quote_id = std::nullopt,
                             std::optional<plan::MemoryNeeded::CandidateQuote> resolved_quote = std::nullopt) {
  plan::ApplyBackend b;
  auto moved = std::make_shared<bool>(false);
  b.move = [moved] {
    *moved = true;
    return 0;
  };
  b.verify_old = [] { return true; };
  b.verify_new = [] { return true; };
  const std::optional<std::string> default_source =
      before.present ? std::optional<std::string>(before.candidate_id) : std::nullopt;
  b.snapshot = [before, after, pre_epoch, device_free, committed_sessions,
                moved, after_quote_id, before_quote_id,
                default_source]() -> std::optional<plan::ApplyBackend::Snapshot> {
    plan::ApplyBackend::Snapshot s;
    s.quote_version = *moved ? pre_epoch + 1 : pre_epoch;
    s.candidate = *moved ? after : before;
    s.quote_id = *moved ? after_quote_id.value_or(quote_for(after.candidate_id, s.quote_version, after.device_bytes,
                                                            default_source).quote_id)
                        : before_quote_id.value_or(quote_for(before.candidate_id, s.quote_version, before.device_bytes,
                                                             default_source).quote_id);
    s.device_free = device_free;
    s.host_pinned_free = 16ull << 30;
    s.host_pageable_free = 16ull << 30;
    s.committed_sessions = committed_sessions;
    return s;
  };
  b.barrier_held = [] { return true; };
  plan::MemoryNeeded::CandidateQuote auth_q =
      resolved_quote.value_or(quote_for(after.candidate_id, pre_epoch, after.device_bytes, default_source));
  b.memory_table = make_table_for_quote(auth_q, device_free);
  return b;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  (void)sizeof(flyx::test::fake_backend::g_free_vram);
  {
    flyx::test::fake_backend::ScopedFakeClock clock;
    (void)clock;
    check(true, "borrow_test_helpers links: shared fake-backend fault hooks available");
  }

  {  // Applied publishes backend-confirmed candidate, epoch, and budgets together.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
    req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
    req.current_epoch = 7;
    req.move_requested = true;
    req.quiescent = true;
    const plan::ApplyResult r = plan::apply_candidate(req, ok_backend(cur, want, 7));
    check(r.status == plan::ApplyStatus::applied, "applied on verified move (" + r.reason + ")");
    check(r.active.candidate_id == want.candidate_id, "applied publishes backend-confirmed candidate");
    check(r.published_quote_version == 8, "applied publishes strictly advanced epoch");
    check(r.published_device_free == (32ull << 30), "applied publishes backend-confirmed device budget");
    check(!r.return_reserved, "applied releases the move fence");
  }

  {  // Backend-confirmed publication ignores spoofed caller placement and epoch.
    const auto real_cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = candidate("SPOOFED", 999);
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, real_cur.candidate_id);
    req.quote = quote_for(want.candidate_id, 7, 10ull << 30, real_cur.candidate_id);
    req.current_epoch = 999;
    req.move_requested = true;
    req.quiescent = true;
    const plan::ApplyResult r = plan::apply_candidate(req, ok_backend(real_cur, want, 7));
    check(r.status == plan::ApplyStatus::applied, "spoofed caller values still apply via backend");
    check(r.active.candidate_id == want.candidate_id, "spoofed current ignored");
    check(r.published_quote_version == 8, "spoofed epoch ignored");
  }

  {  // Missing L2 MemoryTable rejects without moving.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
    req.move_requested = true;
    req.quiescent = true;
    bool moved = false;
    plan::ApplyBackend b = ok_backend(cur, want, 7);
    b.memory_table = nullptr;
    b.move = [&moved] {
      moved = true;
      return 0;
    };
    check(plan::apply_candidate(req, b).status == plan::ApplyStatus::rejected, "missing memory_table rejects");
    check(!moved, "missing memory_table moves nothing");
  }

  {  // Rejected: reservation candidate_id mismatch or empty, and stale epoch.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    for (const bool empty : {false, true}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(empty ? "" : "L9/E9/D9/H9/S9/R1024", 10ull << 30, 7);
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
    check(plan::apply_candidate(stale, b).status == plan::ApplyStatus::rejected, "stale quote_version rejects");
    check(!moved, "stale rejection moves nothing");
  }

  {  // Missing authoritative pre-move state moves nothing.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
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
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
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
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    for (const int rc : {1, 2}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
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
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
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
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend missing = ok_backend(cur, want, 7);
      missing.snapshot = [cur]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.quote_version = 7;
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
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::ApplyRequest bad;
    bad.current = cur;
    bad.desired = want;
    bad.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
    bad.reservation.valid = false;
    bad.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
    bad.move_requested = true;
    bad.quiescent = true;
    check(plan::apply_candidate(bad, ok_backend(cur, want, 7)).status == plan::ApplyStatus::rejected,
          "invalid reservation rejects");
    plan::ApplyRequest short_req;
    short_req.current = cur;
    short_req.desired = want;
    short_req.reservation = reservation_for(want.candidate_id, 1ull << 30, 7, cur.candidate_id);
    short_req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
    short_req.move_requested = true;
    short_req.quiescent = true;
    check(plan::apply_candidate(short_req, ok_backend(cur, want, 7)).status == plan::ApplyStatus::rejected,
          "insufficient device rejects");
    plan::ApplyRequest noisy;
    noisy.current = cur;
    noisy.desired = want;
    noisy.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
    noisy.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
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
    const auto split = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::ApplyRequest waiting;
    waiting.current = split;
    waiting.desired = split;
    waiting.reservation = reservation_for(split.candidate_id, 10ull << 30, 7, split.candidate_id);
    waiting.quote = quote_for(split.candidate_id, 7, 10ull << 30, split.candidate_id);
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
    const auto restored = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    closing.desired = restored;
    closing.reservation = reservation_for(restored.candidate_id, 12ull << 30, 7, split.candidate_id);
    closing.quote = quote_for(restored.candidate_id, 7, 12ull << 30, split.candidate_id);
    plan::ApplyBackend cb = ok_backend(split, restored, 7);
    const plan::ApplyResult done = plan::settle_return(closing, cb);
    check(done.status == plan::ApplyStatus::applied, "last close plus physical return applies");
    check(!done.return_reserved, "settlement releases fence");
    check(done.active.candidate_id == restored.candidate_id, "settlement publishes restored");
    plan::ApplyBackend torn = ok_backend(split, restored, 7);
    torn.verify_new = [] { return false; };
    check(plan::settle_return(closing, torn).status == plan::ApplyStatus::isolated, "torn return isolates");
  }

  {  // return_later requires a positive L2-quoted return fence (never from an
    // unfenced L2 quote that only had a caller-supplied reservation).
    const auto split = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::MemoryNeeded::CandidateQuote unfenced =
        quote_for(split.candidate_id, 7, 10ull << 30, split.candidate_id);
    unfenced.return_bytes = std::nullopt;
    unfenced.quote_id = unfenced.make_quote_id();
    plan::ApplyRequest waiting;
    waiting.current = split;
    waiting.desired = split;
    waiting.reservation = reservation_for(split.candidate_id, 10ull << 30, 7, split.candidate_id);
    waiting.reservation.quote_id = unfenced.quote_id;
    waiting.quote = unfenced;
    waiting.move_requested = false;
    waiting.another_request_open = true;
    plan::ApplyBackend wb = ok_backend(split, split, 7, 32ull << 30, 1, std::nullopt, std::nullopt, unfenced);
    const plan::ApplyResult w = plan::apply_candidate(waiting, wb);
    check(w.status == plan::ApplyStatus::rejected, "unfenced L2 quote refuses instead of return_later");
    // Fenced L2 quote (return_bytes > 0) with another request open defers.
    plan::ApplyRequest fenced_waiting = waiting;
    const auto fenced_quote = quote_for(split.candidate_id, 7, 10ull << 30, split.candidate_id);
    fenced_waiting.reservation.quote_id = fenced_quote.quote_id;
    fenced_waiting.quote = fenced_quote;
    plan::ApplyBackend fb = ok_backend(split, split, 7);
    const plan::ApplyResult f = plan::apply_candidate(fenced_waiting, fb);
    check(f.status == plan::ApplyStatus::return_later, "fenced L2 quote returns return_later");
  }

  {  // Pre-open validation.
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    plan::ApplyRequest under;
    under.current = cur;
    under.desired = want;
    under.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
    under.reservation.pre_open = true;
    under.reservation.committed_sessions = 0;
    under.reservation.return_bytes = 0;
    under.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
    under.quote->pre_open = true;
    under.quote->max_ctx = 8192;
    under.quote->return_bytes = 1ull << 30;
    bind_canonical_quote(&under);
    under.move_requested = true;
    under.quiescent = true;
    check(plan::apply_candidate(under, ok_backend(cur, want, 7, 32ull << 30, 1, under.quote->quote_id,
                                                  std::nullopt, under.quote)).status ==
              plan::ApplyStatus::rejected,
          "under-reserved pre-open rejects");
    plan::ApplyRequest full;
    full.current = cur;
    full.desired = want;
    full.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
    full.reservation.pre_open = true;
    full.reservation.committed_sessions = 1;
    full.reservation.full_context_tokens = 8192;
    full.reservation.full_context_bytes = 4ull << 30;
    full.reservation.return_bytes = 1ull << 30;
    full.reservation.device_bytes = 20ull << 30;
    full.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
    full.quote->pre_open = true;
    full.quote->max_ctx = 8192;
    full.quote->committed_sessions = 1;
    full.quote->return_bytes = 1ull << 30;
    full.quote->session.device_bytes = 1ull << 30;
    full.quote->workspace_bytes = 0;
    bind_canonical_quote(&full);
    full.move_requested = true;
    full.quiescent = true;
    check(plan::apply_candidate(full, ok_backend(cur, want, 7, 32ull << 30, 1, full.quote->quote_id,
                                                 std::nullopt, full.quote)).status ==
              plan::ApplyStatus::applied,
          "fully fenced pre-open applies");
  }

  {  // Isolated: negative ABI error.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
    req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
    req.move_requested = true;
    req.quiescent = true;
    plan::ApplyBackend b = ok_backend(cur, want, 7);
    b.move = [] { return -3; };
    check(plan::apply_candidate(req, b).status == plan::ApplyStatus::isolated, "negative ABI error isolates");
  }

  {  // Untrusted hints never publish: early rejects stay empty, post-readback rejects carry authoritative state.
    const auto real_cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::ApplyRequest early;
    early.current = candidate("SPOOFED", 999);
    early.desired = want;
    early.reservation = reservation_for("", 10ull << 30, 7);
    early.current_epoch = 999;
    early.move_requested = true;
    early.quiescent = true;
    const plan::ApplyResult er = plan::apply_candidate(early, ok_backend(real_cur, want, 7));
    check(er.status == plan::ApplyStatus::rejected, "early reject without authoritative read");
    check(er.active.candidate_id.empty() && er.published_quote_version == 0, "early reject leaves empty state");
    plan::ApplyRequest late;
    late.current = candidate("SPOOFED", 999);
    late.desired = want;
    late.reservation = reservation_for(want.candidate_id, 10ull << 30, 6, real_cur.candidate_id);
    late.quote = quote_for(want.candidate_id, 6, 10ull << 30, real_cur.candidate_id);
    late.current_epoch = 999;
    late.move_requested = true;
    late.quiescent = true;
    const plan::ApplyResult lr =
        plan::apply_candidate(late, ok_backend(real_cur, want, 7, 32ull << 30, 1, std::nullopt, std::nullopt,
                                               late.quote));
    check(lr.status == plan::ApplyStatus::rejected, "stale rejects post-readback");
    check(lr.active.candidate_id == real_cur.candidate_id && lr.published_quote_version == 7,
          "post-readback reject carries authoritative state");
  }

  {  // Fenced no-move delegates to settle_return; mismatched backend active rejects.
    const auto cur = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::ApplyRequest fenced;
    fenced.current = cur;
    fenced.desired = want;
    fenced.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
    fenced.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
    fenced.move_requested = false;
    fenced.quiescent = true;
    fenced.another_request_open = false;
    plan::ApplyBackend b = ok_backend(cur, want, 7);
    const plan::ApplyResult r = plan::apply_candidate(fenced, b);
    check(r.status == plan::ApplyStatus::applied, "fenced no-move settles via physical return");
    check(r.published_quote_version == 8, "delegation performs physical move (epoch strictly advances)");
    check(!r.return_reserved, "delegation releases only after physical return");
    plan::ApplyRequest mismatch = fenced;
    mismatch.reservation.return_bytes = 0;
    plan::ApplyBackend other =
        ok_backend(candidate("OTHER", 9ull << 30), want, 7, 32ull << 30, 1, std::nullopt, std::nullopt, fenced.quote);
    check(plan::apply_candidate(mismatch, other).status == plan::ApplyStatus::rejected,
          "unfenced no-move with mismatched backend active rejects");
  }

  {  // Unexpected rc and post-move mismatch isolate.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    for (const int rc : {3, 99}) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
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
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b =
          ok_backend(cur, candidate("WRONG", 10ull << 30), 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote);
      check(plan::apply_candidate(req, b).status == plan::ApplyStatus::isolated,
            "post-move candidate mismatch isolates");
    }
  }

  {  // Pre-open with 1 byte for full_context_bytes or return_bytes when quote requires real sizes.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::ApplyRequest tiny_ctx;
    tiny_ctx.current = cur;
    tiny_ctx.desired = want;
    tiny_ctx.reservation = reservation_for(want.candidate_id, 20ull << 30, 7, cur.candidate_id);
    tiny_ctx.reservation.pre_open = true;
    tiny_ctx.reservation.committed_sessions = 1;
    tiny_ctx.reservation.full_context_tokens = 8192;
    tiny_ctx.reservation.full_context_bytes = 1;
    tiny_ctx.reservation.return_bytes = 1ull << 30;
    tiny_ctx.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
    tiny_ctx.quote->pre_open = true;
    tiny_ctx.quote->max_ctx = 8192;
    tiny_ctx.quote->committed_sessions = 1;
    tiny_ctx.quote->return_bytes = 1ull << 30;
    tiny_ctx.quote->session.device_bytes = 1ull << 30;
    bind_canonical_quote(&tiny_ctx);
    tiny_ctx.move_requested = true;
    tiny_ctx.quiescent = true;
    check(plan::apply_candidate(tiny_ctx, ok_backend(cur, want, 7, 32ull << 30, 1, tiny_ctx.quote->quote_id,
                                                     std::nullopt, tiny_ctx.quote)).status ==
              plan::ApplyStatus::rejected,
          "1-byte full_context_bytes rejects");
    plan::ApplyRequest tiny_ret;
    tiny_ret.current = cur;
    tiny_ret.desired = want;
    tiny_ret.reservation = reservation_for(want.candidate_id, 20ull << 30, 7, cur.candidate_id);
    tiny_ret.reservation.pre_open = true;
    tiny_ret.reservation.committed_sessions = 1;
    tiny_ret.reservation.full_context_tokens = 8192;
    tiny_ret.reservation.full_context_bytes = 4ull << 30;
    tiny_ret.reservation.return_bytes = 1;
    tiny_ret.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
    tiny_ret.quote->pre_open = true;
    tiny_ret.quote->max_ctx = 8192;
    tiny_ret.quote->committed_sessions = 1;
    tiny_ret.quote->return_bytes = 1ull << 30;
    tiny_ret.quote->session.device_bytes = 1ull << 30;
    bind_canonical_quote(&tiny_ret);
    tiny_ret.move_requested = true;
    tiny_ret.quiescent = true;
    check(plan::apply_candidate(tiny_ret, ok_backend(cur, want, 7, 32ull << 30, 1, tiny_ret.quote->quote_id,
                                                     std::nullopt, tiny_ret.quote)).status ==
              plan::ApplyStatus::rejected,
          "1-byte return_bytes rejects");
  }

  {  // Missing host readbacks, host shortfall, unchanged epoch, quiescent barrier, missing post-move budgets.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.reservation.pinned_ram_bytes = 8ull << 30;
      req.quote = quote_for(want.candidate_id, 7, 1ull << 30, cur.candidate_id);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b =
          ok_backend(cur, want, 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote);
      b.snapshot = [cur]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.quote_version = 7;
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
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.reservation.pinned_ram_bytes = 20ull << 30;
      req.quote = quote_for(want.candidate_id, 7, 1ull << 30, cur.candidate_id);
      req.move_requested = true;
      req.quiescent = true;
      check(plan::apply_candidate(req, ok_backend(cur, want, 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote))
                    .status == plan::ApplyStatus::rejected,
            "pinned exceeding backend rejects");
    }
    {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b = ok_backend(cur, want, 7);
      // Force unchanged epoch: after reports same pre epoch.
      b.snapshot = [cur, want, moved = std::make_shared<bool>(false)]() mutable
          -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.quote_version = 7;
        s.quote_id = quote_for(want.candidate_id, 7, want.device_bytes, cur.candidate_id).quote_id;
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
      const auto split = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
      plan::ApplyRequest req;
      req.current = split;
      req.desired = split;
      req.reservation = reservation_for(split.candidate_id, 10ull << 30, 7, split.candidate_id);
      req.quote = quote_for(split.candidate_id, 7, 10ull << 30, split.candidate_id);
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
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      req.move_requested = true;
      req.quiescent = true;
      plan::ApplyBackend b2 = ok_backend(cur, want, 7);
      int snap_calls = 0;
      b2.snapshot = [cur, want, &snap_calls]() -> std::optional<plan::ApplyBackend::Snapshot> {
        ++snap_calls;
        plan::ApplyBackend::Snapshot s;
        if (snap_calls <= 2) {
          s.quote_version = 7;
          s.quote_id = quote_for(cur.candidate_id, 7, cur.device_bytes).quote_id;
          s.candidate = cur;
          s.device_free = 32ull << 30;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
        } else {
          s.quote_version = 8;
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
      const auto split = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
      plan::ApplyRequest req;
      req.current = split;
      req.desired = split;
      req.reservation = reservation_for(split.candidate_id, 1ull << 30, 7, split.candidate_id);
      req.quote = quote_for(split.candidate_id, 7, 10ull << 30, split.candidate_id);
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
      const auto split = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
      plan::ApplyRequest req;
      req.current = split;
      req.desired = split;
      req.reservation = reservation_for(split.candidate_id, 10ull << 30, 7, split.candidate_id);
      req.reservation.pinned_ram_bytes = 20ull << 30;
      req.quote = quote_for(split.candidate_id, 7, 1ull << 30, split.candidate_id);
      req.move_requested = false;
      req.another_request_open = false;
      req.quiescent = true;
      bool moved = false;
      plan::ApplyBackend b =
          ok_backend(split, split, 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote);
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
      const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
      const auto want = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 12ull << 30, 7, cur.candidate_id);
      req.reservation.return_bytes = 0;
      req.quote = quote_for(want.candidate_id, 7, 12ull << 30, cur.candidate_id);
      req.quote->return_bytes = std::nullopt;
      bind_canonical_quote(&req);
      req.move_requested = false;
      req.another_request_open = false;
      req.quiescent = true;
      plan::ApplyBackend b =
          ok_backend(cur, want, 7, 32ull << 30, 1, req.quote->quote_id, req.quote->quote_id, req.quote);
      b.snapshot = [cur, qid = req.quote->quote_id]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.quote_version = 7;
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

  {  // Track D: L2-issued borrow quotes execute through L4 (the PR 2 refusal
    // is deleted). A borrow with a verified old placement and headroom
    // applies and publishes the borrowed split; the settle restores it.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    for (const std::string& target : {std::string("experts:0"), std::string("")}) {
      const std::string borrow_id =
          plan::format_candidate_id(8, 2, 2048, 0, 1024, interfaces::PrefillOrder::pass_by_pass,
                                    interfaces::ColdExpertPath::gpu_reads_ram, target, 1024);
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = candidate(borrow_id, 10ull << 30);
      req.reservation = reservation_for(borrow_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(borrow_id, 7, 10ull << 30, cur.candidate_id);
      req.quote->borrow_target = target;
      req.move_requested = true;
      req.quiescent = true;
      // Note: ok_backend's own move flips its snapshot to the post-move
      // state; overriding it here would freeze the snapshot pre-move and
      // falsely isolate. Applied + published borrowed id proves the move ran.
      plan::ApplyBackend b =
          ok_backend(cur, req.desired, 7, 32ull << 30, 1, req.quote->quote_id, std::nullopt, req.quote);
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::applied, "borrowing candidate applies in Track D (" + r.reason + ")");
      check(r.active.candidate_id == borrow_id, "borrow apply publishes the borrowed split");
    }
    // settle_return restores the recorded split (the restore quote carries no
    // borrow target: the base placement is not borrowed).
    {
      const auto split = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
      const std::string borrow_restore_id =
          plan::format_candidate_id(8, 4, 2048, 0, 1024, interfaces::PrefillOrder::pass_by_pass,
                                    interfaces::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
      const auto restored = candidate(borrow_restore_id, 12ull << 30);
      plan::ApplyRequest closing;
      closing.current = split;
      closing.desired = restored;
      closing.reservation = reservation_for(restored.candidate_id, 12ull << 30, 7, split.candidate_id);
      closing.quote = quote_for(restored.candidate_id, 7, 12ull << 30, split.candidate_id);
      closing.move_requested = false;
      closing.another_request_open = false;
      closing.quiescent = true;
      plan::ApplyBackend b = ok_backend(split, restored, 7, 32ull << 30, 1, closing.quote->quote_id,
                                        std::nullopt, closing.quote);
      const plan::ApplyResult r = plan::settle_return(closing, b);
      check(r.status == plan::ApplyStatus::applied, "settle_return restores the borrowed split (" + r.reason + ")");
      check(r.active.candidate_id == borrow_restore_id, "settle publishes the restored split");
    }
  }

  {  // Explicit sole-request barrier: quiescent defaults false, barrier_held mandatory pre & post move.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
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
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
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
      const auto split = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
      const auto restored = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
      plan::ApplyRequest closing;
      closing.current = split;
      closing.desired = restored;
      closing.reservation = reservation_for(restored.candidate_id, 12ull << 30, 7, split.candidate_id);
      closing.quote = quote_for(restored.candidate_id, 7, 12ull << 30, split.candidate_id);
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
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    auto make_preopen = [&](int quote_sessions, int res_sessions, uint64_t ctx_bytes, uint64_t dev_bytes) {
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, dev_bytes, 7, cur.candidate_id);
      req.reservation.pre_open = true;
      req.reservation.committed_sessions = res_sessions;
      req.reservation.full_context_tokens = 8192;
      req.reservation.full_context_bytes = ctx_bytes;
      req.reservation.return_bytes = 1ull << 30;
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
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
        plan::ApplyBackend b = ok_backend(cur, want, 7, 32ull << 30, /*committed_sessions=*/4, under.quote->quote_id,
                                          std::nullopt, under.quote);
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
                                                  full4.quote->quote_id, std::nullopt, full4.quote));
      check(r.status == plan::ApplyStatus::applied, "pre-open reserving all 4 required sessions applies");
    }
    {  // settle_return rejects pre_open.
      plan::ApplyRequest pre = make_preopen(1, 1, 1ull << 30, 11ull << 30);
      check(plan::settle_return(pre, ok_backend(cur, want, 7, 32ull << 30, 1, pre.quote->quote_id,
                                                std::nullopt, pre.quote)).status ==
                plan::ApplyStatus::rejected,
            "settle_return rejects pre_open reservation");
    }
    {  // L4 rejects pre_open mismatch between quote and reservation.
      plan::ApplyRequest q_false_r_true = make_preopen(4, 4, 4ull << 30, 14ull << 30);
      q_false_r_true.quote->pre_open = false;
      bind_canonical_quote(&q_false_r_true);
      check(plan::apply_candidate(q_false_r_true, ok_backend(cur, want, 7, 32ull << 30, 4,
                                                             q_false_r_true.quote->quote_id, std::nullopt,
                                                             q_false_r_true.quote))
                    .status == plan::ApplyStatus::rejected,
            "L4 rejects reservation.pre_open=true with quote.pre_open=false");

      plan::ApplyRequest q_true_r_false;
      q_true_r_false.current = cur;
      q_true_r_false.desired = want;
      q_true_r_false.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      q_true_r_false.reservation.pre_open = false;
      q_true_r_false.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      q_true_r_false.quote->pre_open = true;
      q_true_r_false.quote->committed_sessions = 4;
      bind_canonical_quote(&q_true_r_false);
      q_true_r_false.move_requested = true;
      q_true_r_false.quiescent = true;
      check(plan::apply_candidate(q_true_r_false, ok_backend(cur, want, 7, 32ull << 30, 4,
                                                             q_true_r_false.quote->quote_id, std::nullopt,
                                                             q_true_r_false.quote))
                    .status == plan::ApplyStatus::rejected,
            "L4 rejects reservation.pre_open=false with quote.pre_open=true");
    }
  }

  {  // Full-span barrier verification: barrier released inside pre-move, post-move, or unfenced snapshot.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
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
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      req.move_requested = true;
      req.quiescent = true;
      bool held = true;
      bool moved = false;
      plan::ApplyBackend b;
      b.verify_old = [] { return true; };
      b.verify_new = [] { return true; };
      b.barrier_held = [&held] { return held; };
      b.memory_table = make_table_for_quote(*req.quote);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      b.snapshot = [cur, want, &held, &moved]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.quote_version = moved ? 8 : 7;
        s.candidate = moved ? want : cur;
        s.quote_id = quote_for(s.candidate.candidate_id, s.quote_version, s.candidate.device_bytes).quote_id;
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
      const auto split = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
      const auto restored = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
      plan::ApplyRequest closing;
      closing.current = split;
      closing.desired = restored;
      closing.reservation = reservation_for(restored.candidate_id, 12ull << 30, 7, split.candidate_id);
      closing.quote = quote_for(restored.candidate_id, 7, 12ull << 30, split.candidate_id);
      closing.move_requested = false;
      closing.another_request_open = false;
      closing.quiescent = true;
      bool held = true;
      bool moved = false;
      plan::ApplyBackend b;
      b.verify_old = [] { return true; };
      b.verify_new = [] { return true; };
      b.barrier_held = [&held] { return held; };
      b.memory_table = make_table_for_quote(*closing.quote);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      b.snapshot = [split, restored, &held, &moved]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.quote_version = moved ? 8 : 7;
        s.candidate = moved ? restored : split;
        s.quote_id = quote_for(s.candidate.candidate_id, s.quote_version, s.candidate.device_bytes).quote_id;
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
      req.reservation = reservation_for(cur.candidate_id, 12ull << 30, 7, cur.candidate_id);
      req.reservation.return_bytes = 0;
      req.quote = quote_for(cur.candidate_id, 7, 12ull << 30, cur.candidate_id);
      req.quote->return_bytes = std::nullopt;
      bind_canonical_quote(&req);
      req.move_requested = false;
      req.another_request_open = false;
      req.quiescent = true;
      bool held = true;
      plan::ApplyBackend b =
          ok_backend(cur, cur, 7, 32ull << 30, 1, req.quote->quote_id, req.quote->quote_id, req.quote);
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
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    plan::ApplyRequest req;
    req.current = cur;
    req.desired = want;
    req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
    req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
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
    b.memory_table = make_table_for_quote(*req.quote);
    b.snapshot = [cur, want, moved, &snapshot_calls]() -> std::optional<plan::ApplyBackend::Snapshot> {
      ++snapshot_calls;
      plan::ApplyBackend::Snapshot s;
      if (!*moved) {
        s.quote_version = 7;
        s.candidate = cur;
        s.quote_id = quote_for(cur.candidate_id, 7, cur.device_bytes).quote_id;
        s.device_free = 32ull << 30;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
      } else {
        s.quote_version = 9;
        s.candidate = want;
        s.quote_id = quote_for(want.candidate_id, 9, want.device_bytes, cur.candidate_id).quote_id;
        s.device_free = 21ull << 30;
        s.host_pinned_free = 11ull << 30;
        s.host_pageable_free = 13ull << 30;
      }
      return s;
    };
    const plan::ApplyResult r = plan::apply_candidate(req, b);
    check(r.status == plan::ApplyStatus::applied, "single coherent snapshot applies");
    check(snapshot_calls == 3, "exactly one snapshot before move plus confirm and one after move");
    check(r.published_quote_version == 9 && r.active.candidate_id == want.candidate_id &&
              r.published_device_free == (21ull << 30) && r.published_host_pinned_free &&
              *r.published_host_pinned_free == (11ull << 30) && r.published_host_pageable_free &&
              *r.published_host_pageable_free == (13ull << 30),
          "all published fields come atomically from the single post-move snapshot");
  }

  {  // Round 4: Immutable quote_id binding across L2->L4 apply_candidate and settle_return.
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);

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

    // 2. Mutated max_ctx / committed_sessions / kv_host_copy_mode refuses whether tampered at caller or corrupted in resolver.
    {
      for (int which : {0, 1, 2}) {
        plan::ApplyRequest mut;
        mut.current = cur;
        mut.desired = want;
        mut.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
        mut.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
        if (which == 0) mut.quote->max_ctx = 16384;
        if (which == 1) mut.quote->committed_sessions = 3;
        if (which == 2) mut.quote->kv_host_copy_mode = 2;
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
                  res.reason.find("differs from L2 issued bill") != std::string::npos,
              "mutating caller quote capacity scope refuses against authoritative L2 bill");

        auto corrupted = *mut.quote;
        auto b_corrupt = ok_backend(cur, want, 7, 32ull << 30, 1, std::nullopt, std::nullopt, corrupted);
        b_corrupt.move = [&moved] {
          moved = true;
          return 0;
        };
        const auto res_corrupt = plan::apply_candidate(mut, b_corrupt);
        check(res_corrupt.status == plan::ApplyStatus::rejected && !moved &&
                  res_corrupt.reason.find("unknown quote_id") != std::string::npos,
              "non-canonical quote_id never resolves from L2 and refuses (" + res_corrupt.reason + ")");
      }
    }

    // 3. Reservation bound to 256B (4096-ctx) quote_id applied against 512B (8192-ctx) quote
    // with the same candidate_id and epoch refuses.
    {
      auto q_4k = quote_for(want.candidate_id, 7, 10ull << 30);
      q_4k.max_ctx = 4096;
      q_4k.session.device_bytes = 256;
      q_4k.quote_id = q_4k.make_quote_id();

      auto q_8k = quote_for(want.candidate_id, 7, 10ull << 30);
      q_8k.max_ctx = 8192;
      q_8k.session.device_bytes = 512;
      q_8k.quote_id = q_8k.make_quote_id();

      plan::ApplyRequest cross;
      cross.current = cur;
      cross.desired = want;
      cross.reservation = reservation_for(want.candidate_id, (10ull << 30) + 512, 7);
      cross.reservation.quote_id = q_4k.quote_id;
      cross.quote = q_8k;
      cross.move_requested = true;
      cross.quiescent = true;
      bool moved = false;
      auto b = ok_backend(cur, want, 7, 32ull << 30, 1, q_8k.quote_id, std::nullopt, q_4k);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      const auto res = plan::apply_candidate(cross, b);
      check(res.status == plan::ApplyStatus::rejected && !moved &&
                res.reason.find("differs from L2 issued bill") != std::string::npos,
            "cross-bill reservation quote_id with same candidate_id and epoch refuses");
    }

    // 4. No-move path with mismatched before->quote_id refuses.
    {
      plan::ApplyRequest nomove;
      nomove.current = want;
      nomove.desired = want;
      nomove.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, want.candidate_id);
      nomove.reservation.return_bytes = 0;
      nomove.quote = quote_for(want.candidate_id, 7, 10ull << 30, want.candidate_id);
      nomove.quote->return_bytes = std::nullopt;
      bind_canonical_quote(&nomove);
      nomove.move_requested = false;
      nomove.another_request_open = false;
      nomove.quiescent = true;
      auto b = ok_backend(want, want, 7, 32ull << 30, 1, nomove.quote->quote_id, std::string("Q|WRONG"), nomove.quote);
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
        req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
        req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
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
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      req.move_requested = true;
      req.quiescent = true;
      const auto r = plan::apply_candidate(req, ok_backend(cur, want, 7, 32ull << 30, 1, req.quote->quote_id));
      check(r.status == plan::ApplyStatus::applied && r.published_quote_id == req.quote->quote_id,
            "verified apply publishes authoritative published_quote_id == q.quote_id");
    }
  }

  {  // Round 5: L2 MemoryTable -> L4 apply_candidate & settle_return authoritative bill enforcement.
    auto make_l2_table = [](std::shared_ptr<uint64_t> qsa_round_bytes) {
      test::FakeSizingProvider be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 100;
        return tc;
      };
      be.seq_size = [qsa_round_bytes](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 10;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 0;
        s.strata_from = 0;
        s.qsa_round_bytes = *qsa_round_bytes;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0, 0};
      };
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      return std::make_unique<test::ObservedMemoryTable>(std::move(be), std::vector<plan::MemoryEntry>{e});
    };

    auto make_req = []() {
      plan::QuoteRequest req;
      req.layout = flyx_seq_layout{8192, 0, FLYX_KV_READ_ALL, 0, 0, 0};
      req.gpu_layers = 1;
      req.gpu_experts_per_layer = 1;
      req.rows_per_pass = 1024;
      req.kv_full_precision_rows = 0;
      req.committed_sessions = 1;
      req.current_candidate_id = std::string("L1/E0/D0/H0/S0/R1024");
      req.source_layout = req.layout;  // Track D Backlog #1: same-layout prior, named explicitly
      req.return_bytes = 64;
      return req;
    };

    // Case A end-to-end: device_bytes=100, session=10 (need 110); tampered device_bytes=1 with 11B reservation refuses;
    // reference-only (req.quote=std::nullopt) with 11B refuses; reference-only with 110B applies.
    {
      auto qsa = std::make_shared<uint64_t>(4096);
      auto table = make_l2_table(qsa);
      auto needed = table->memory_needed(make_req(), nullptr);
      check(needed.has_value() && needed->candidates[0].device_bytes == 100 &&
                needed->candidates[0].session.device_bytes == 10,
            "Round 5 L2->L4 Case A baseline quotes 100 + 10 = 110 bytes");
      if (needed) {
        const auto& auth = needed->candidates[0];
        const auto cur = candidate("L1/E0/D0/H0/S0/R1024", 50);
        const auto want = candidate(auth.candidate_id, auth.device_bytes);

        auto wire_table_backend = [&](std::shared_ptr<bool> moved, std::optional<std::string> after_qid) {
          plan::ApplyBackend b;
          b.verify_old = [] { return true; };
          b.verify_new = [] { return true; };
          b.barrier_held = [] { return true; };
          b.memory_table = table->get();
          b.move = [moved] {
            *moved = true;
            return 0;
          };
          b.snapshot = [cur, want, moved, e = auth.quote_version, cur_qid = cur.candidate_id,
                        qid = after_qid.value_or(auth.quote_id)]() -> std::optional<plan::ApplyBackend::Snapshot> {
            plan::ApplyBackend::Snapshot s;
            s.quote_version = *moved ? e + 1 : e;
            s.candidate = *moved ? want : cur;
            s.quote_id = qid;
            s.device_free = 32ull << 30;
            s.host_pinned_free = 16ull << 30;
            s.host_pageable_free = 16ull << 30;
            return s;
          };
          return b;
        };

        // 1. Caller mutates device_bytes 100 -> 1 and passes 11-byte reservation -> refused.
        {
          auto moved = std::make_shared<bool>(false);
          plan::ApplyRequest tampered;
          tampered.current = cur;
          tampered.desired = want;
          tampered.reservation = reservation_for(want.candidate_id, 11, auth.quote_version);
          tampered.reservation.quote_id = auth.quote_id;
          tampered.reservation.return_bytes = 64;
          tampered.quote = auth;
          tampered.quote->device_bytes = 1;
          tampered.move_requested = true;
          tampered.quiescent = true;
          const auto r = plan::apply_candidate(tampered, wire_table_backend(moved, std::nullopt));
          check(r.status == plan::ApplyStatus::rejected && !*moved &&
                    r.reason.find("differs from L2 issued bill") != std::string::npos,
                "Case A L2->L4: mutated device_bytes=1 + 11B reservation refuses without moving");
        }

        // 2. Reference-only (req.quote = std::nullopt) with 11B reservation refuses against L2's 110B bill.
        {
          auto moved = std::make_shared<bool>(false);
          plan::ApplyRequest ref_short;
          ref_short.current = cur;
          ref_short.desired = want;
          ref_short.reservation = reservation_for(want.candidate_id, 11, auth.quote_version);
          ref_short.reservation.quote_id = auth.quote_id;
          ref_short.reservation.return_bytes = 64;
          ref_short.quote = std::nullopt;
          ref_short.move_requested = true;
          ref_short.quiescent = true;
          const auto r = plan::apply_candidate(ref_short, wire_table_backend(moved, std::nullopt));
          check(r.status == plan::ApplyStatus::rejected && !*moved &&
                    r.reason.find("insufficient device reservation") != std::string::npos,
                "Case A L2->L4: reference-only req.quote=nullopt enforces L2 authoritative 110B bill");
        }

        // 3. Reference-only (req.quote = std::nullopt) with 110B reservation applies cleanly.
        {
          auto moved = std::make_shared<bool>(false);
          plan::ApplyRequest ref_ok;
          ref_ok.current = cur;
          ref_ok.desired = want;
          ref_ok.reservation = reservation_for(want.candidate_id, 110, auth.quote_version);
          ref_ok.reservation.quote_id = auth.quote_id;
          ref_ok.reservation.return_bytes = 64;
          ref_ok.quote = std::nullopt;
          ref_ok.move_requested = true;
          ref_ok.quiescent = true;
          const auto r = plan::apply_candidate(ref_ok, wire_table_backend(moved, std::nullopt));
          check(r.status == plan::ApplyStatus::applied && *moved && r.published_quote_id == auth.quote_id,
                "L2->L4: reference-only req.quote=nullopt with valid reservation applies cleanly");
        }

        // 4. Unknown quote_id against real MemoryTable refuses.
        {
          auto moved = std::make_shared<bool>(false);
          plan::ApplyRequest unknown_qid;
          unknown_qid.current = cur;
          unknown_qid.desired = want;
          unknown_qid.reservation = reservation_for(want.candidate_id, 110, auth.quote_version);
          unknown_qid.reservation.quote_id = "Q|UNKNOWN";
          unknown_qid.reservation.return_bytes = 64;
          unknown_qid.move_requested = true;
          unknown_qid.quiescent = true;
          const auto r = plan::apply_candidate(unknown_qid, wire_table_backend(moved, std::nullopt));
          check(r.status == plan::ApplyStatus::rejected && !*moved &&
                    r.reason.find("unknown quote_id") != std::string::npos,
                "L2->L4: unknown quote_id refuses without moving");
        }

        // 5. settle_return with tampered req.quote refuses without moving.
        {
          auto moved = std::make_shared<bool>(false);
          plan::ApplyRequest settle_tamper;
          settle_tamper.current = cur;
          settle_tamper.desired = want;
          settle_tamper.reservation = reservation_for(want.candidate_id, 110, auth.quote_version);
          settle_tamper.reservation.quote_id = auth.quote_id;
          settle_tamper.reservation.return_bytes = 64;
          settle_tamper.quote = auth;
          settle_tamper.quote->qsa_decode_pcie_traffic->bytes = 1;
          settle_tamper.move_requested = false;
          settle_tamper.another_request_open = false;
          settle_tamper.quiescent = true;
          const auto r = plan::settle_return(settle_tamper, wire_table_backend(moved, std::nullopt));
          check(r.status == plan::ApplyStatus::rejected && !*moved &&
                    r.reason.find("differs from L2 issued bill") != std::string::npos,
                "L2->L4: settle_return with tampered caller quote refuses without moving");
        }

        // 6. Concurrent L2 epoch advance before move() (inside snapshot()) is caught before moving.
        {
          auto moved = std::make_shared<bool>(false);
          plan::ApplyRequest race_req;
          race_req.current = cur;
          race_req.desired = want;
          race_req.reservation = reservation_for(want.candidate_id, 110, auth.quote_version);
          race_req.reservation.quote_id = auth.quote_id;
          race_req.reservation.return_bytes = 64;
          race_req.move_requested = true;
          race_req.quiescent = true;
          auto b = wire_table_backend(moved, std::nullopt);
          auto orig_snap = b.snapshot;
          b.snapshot = [orig_snap, &table]() {
            plan::MemoryTableTestAccess::advance_quote_version(table->mt);
            return orig_snap();
          };
          const auto r = plan::apply_candidate(race_req, b);
          check(r.status == plan::ApplyStatus::rejected && !*moved &&
                    r.reason.find("stale quote epoch") != std::string::npos,
                "L2->L4: concurrent L2 epoch advance caught before move");
        }
      }
    }

    // Case B end-to-end: backend QSA drift 4096 -> 8192 advances L2 epoch; old (E, quote_id) refuses in L4 and settle_return.
    {
      auto qsa = std::make_shared<uint64_t>(4096);
      auto table = make_l2_table(qsa);
      auto q1 = table->memory_needed(make_req(), nullptr);
      check(q1.has_value(), "Case B L2->L4 baseline succeeds");
      if (q1) {
        const auto& auth = q1->candidates[0];
        *qsa = 8192;
        check(!table->memory_needed(make_req(), nullptr).has_value(), "Case B L2 drift advances epoch");
        const auto cur = candidate("L1/E0/D0/H0/S0/R1024", 50);
        const auto want = candidate(auth.candidate_id, auth.device_bytes);
        bool moved = false;
        plan::ApplyBackend b;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.memory_table = table->get();
        b.move = [&moved] {
          moved = true;
          return 0;
        };
        b.snapshot = [cur, e = auth.quote_version, qid = auth.quote_id]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = e;
          s.candidate = cur;
          s.quote_id = qid;
          s.device_free = 32ull << 30;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          return s;
        };

        plan::ApplyRequest req;
        req.current = cur;
        req.desired = want;
        req.reservation = reservation_for(want.candidate_id, 110, auth.quote_version);
        req.reservation.quote_id = auth.quote_id;
        req.reservation.return_bytes = 64;
        req.move_requested = true;
        req.quiescent = true;
        const auto r_apply = plan::apply_candidate(req, b);
        check(r_apply.status == plan::ApplyStatus::rejected && !moved &&
                  r_apply.reason.find("stale quote epoch") != std::string::npos,
              "Case B L2->L4: apply_candidate refuses stale (E, quote_id) after QSA drift");

        req.move_requested = false;
        const auto r_settle = plan::settle_return(req, b);
        check(r_settle.status == plan::ApplyStatus::rejected && !moved &&
                  r_settle.reason.find("stale quote epoch") != std::string::npos,
              "Case B L2->L4: settle_return refuses stale (E, quote_id) after QSA drift");
      }
    }
  }

  {  // Round 6: Bind prior_candidate_id to authoritative before->candidate & close barrier windows.
    // 1. End-to-end MemoryTable -> apply_candidate AND settle_return:
    // Same epoch E, loaded backend holds cur with device_free=50.
    // Wrong-source quote (current_candidate_id = want -> upload=0) and unbound quote (nullopt -> upload=0)
    // must BOTH refuse BEFORE headroom/move; correct-source quote (upload=100) refuses headroom at 50 and
    // applies at sufficient device_free; unquoted upload in settle_return falls back to reservation.device_bytes;
    // !before->candidate.present refuses settle_return; cold load applies with nullopt and refuses non-empty source.
    {
      const std::string cur_id = "L1/E0/D2048/H0/S0/R1024";
      const std::string want_id = "L1/E1/D2048/H0/S0/R1024";
      const auto cur = candidate(cur_id, 50);
      const auto want = candidate(want_id, 40);

      test::FakeSizingProvider be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 40;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 10;
        s.device_positions = 2048;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.move_bytes = [cur_id](const plan::QuoteRequest& req) {
        if (req.current_candidate_id && *req.current_candidate_id == cur_id) {
          return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0, 100};
        }
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0, 0};
      };
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      test::ObservedMemoryTable table(std::move(be), {e});

      auto quote_from = [&](std::optional<std::string> current_src) {
        plan::QuoteRequest r;
        r.layout = flyx_seq_layout{8192, 0, FLYX_KV_READ_ALL, 0, 0, 0};
        r.gpu_layers = 1;
        r.gpu_experts_per_layer = 1;
        r.rows_per_pass = 1024;
        r.kv_full_precision_rows = 0;
        r.committed_sessions = 1;
        r.current_candidate_id = std::move(current_src);
        r.source_layout = r.layout;  // Track D Backlog #1: same-layout prior, named explicitly
        r.return_bytes = 20;
        return table.memory_needed(r, nullptr)->candidates[0];
      };

      const auto q_wrong_src = quote_from(want_id);   // upload=0, source=want_id
      const auto q_unbound = quote_from(std::nullopt);  // upload=0, source=nullopt
      const auto q_right_src = quote_from(cur_id);    // upload=100, source=cur_id
      check(q_wrong_src.quote_version == q_right_src.quote_version && q_unbound.quote_version == q_right_src.quote_version &&
                q_wrong_src.upload_bytes == 0 && q_unbound.upload_bytes == 0 && q_right_src.upload_bytes == 100,
            "Round 6 baseline quotes share epoch E with upload=0 (wrong/unbound) and upload=100 (cur)");

      auto make_l2_backend = [&](std::shared_ptr<bool> moved, uint64_t dev_free,
                                 const plan::ChosenCandidate& before_cand,
                                 const std::string& after_qid) {
        plan::ApplyBackend b;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.memory_table = &table;
        b.move = [moved] {
          *moved = true;
          return 0;
        };
        b.snapshot = [before_cand, want, moved, e = q_right_src.quote_version, dev_free,
                      after_qid]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = *moved ? e + 1 : e;
          s.candidate = *moved ? want : before_cand;
          s.quote_id = after_qid;
          s.device_free = dev_free;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          return s;
        };
        return b;
      };

      auto build_req = [&](const plan::MemoryNeeded::CandidateQuote& q, bool move_requested) {
        plan::ApplyRequest req;
        req.current = cur;
        req.desired = want;
        req.reservation = reservation_for(want_id, 50, q.quote_version, q.prior_candidate_id);
        req.reservation.quote_id = q.quote_id;
        req.reservation.return_bytes = 20;
        req.quote = q;
        req.move_requested = move_requested;
        req.another_request_open = false;
        req.quiescent = true;
        return req;
      };

      // Wrong-source quote against loaded backend cur refuses in BOTH apply_candidate and settle_return.
      for (bool is_move : {true, false}) {
        auto moved = std::make_shared<bool>(false);
        auto b = make_l2_backend(moved, 50, cur, q_wrong_src.quote_id);
        const auto r = is_move ? plan::apply_candidate(build_req(q_wrong_src, true), b)
                               : plan::settle_return(build_req(q_wrong_src, false), b);
        check(r.status == plan::ApplyStatus::rejected && !*moved &&
                  r.reason.find(want_id) != std::string::npos && r.reason.find(cur_id) != std::string::npos,
              is_move ? "Round 6 wrong-source apply_candidate refuses before moving"
                      : "Round 6 wrong-source settle_return refuses before moving");
      }

      // Unbound-source quote (source=nullopt) against loaded backend cur refuses in BOTH apply_candidate and settle_return.
      for (bool is_move : {true, false}) {
        auto moved = std::make_shared<bool>(false);
        auto b = make_l2_backend(moved, 50, cur, q_unbound.quote_id);
        const auto r = is_move ? plan::apply_candidate(build_req(q_unbound, true), b)
                               : plan::settle_return(build_req(q_unbound, false), b);
        check(r.status == plan::ApplyStatus::rejected && !*moved &&
                  r.reason.find("<none>") != std::string::npos && r.reason.find(cur_id) != std::string::npos,
              is_move ? "Round 6 unbound-source apply_candidate against loaded backend refuses"
                      : "Round 6 unbound-source settle_return against loaded backend refuses");
      }

      // Correct-source quote (upload=100) with device_free=50 refuses device headroom in BOTH apply_candidate & settle_return.
      for (bool is_move : {true, false}) {
        auto moved = std::make_shared<bool>(false);
        auto b = make_l2_backend(moved, 50, cur, q_right_src.quote_id);
        const auto r = is_move ? plan::apply_candidate(build_req(q_right_src, true), b)
                               : plan::settle_return(build_req(q_right_src, false), b);
        check(r.status == plan::ApplyStatus::rejected && !*moved &&
                  (r.reason.find("headroom short") != std::string::npos ||
                   r.reason.find("incremental peak exceeds live free_vram") != std::string::npos),
              is_move ? "Round 6 correct-source apply_candidate refuses headroom 100+20 > 50"
                      : "Round 6 correct-source settle_return refuses headroom 100 > 50");
      }

      // Correct-source quote applies cleanly when device_free covers upload (+ return for apply_candidate).
      {
        auto moved = std::make_shared<bool>(false);
        const auto r_apply =
            plan::apply_candidate(build_req(q_right_src, true), make_l2_backend(moved, 120, cur, q_right_src.quote_id));
        check(r_apply.status == plan::ApplyStatus::applied && *moved,
              "Round 6 correct-source apply_candidate applies when device_free == 100 + 20");
      }
      {
        auto moved = std::make_shared<bool>(false);
        const auto r_settle =
            plan::settle_return(build_req(q_right_src, false), make_l2_backend(moved, 100, cur, q_right_src.quote_id));
        check(r_settle.status == plan::ApplyStatus::applied && *moved,
              "Round 6 correct-source settle_return applies when device_free == 100");
      }

      // settle_return refuses !before->candidate.present (even when prior_candidate_id == nullopt).
      {
        plan::ChosenCandidate cold_before{};
        cold_before.present = false;
        auto moved = std::make_shared<bool>(false);
        const auto r =
            plan::settle_return(build_req(q_unbound, false), make_l2_backend(moved, 500, cold_before, q_unbound.quote_id));
        check(r.status == plan::ApplyStatus::rejected && !*moved &&
                  r.reason.find("no active placement") != std::string::npos,
              "Round 6 settle_return rejects cold !before->candidate.present");
      }

      // Cold backend (before->candidate.present = false) on apply_candidate: non-empty source refuses, nullopt pre_open applies.
      {
        plan::ChosenCandidate cold_before{};
        cold_before.present = false;
        auto moved = std::make_shared<bool>(false);
        const auto r_cold_bad =
            plan::apply_candidate(build_req(q_right_src, true), make_l2_backend(moved, 500, cold_before, q_right_src.quote_id));
        check(r_cold_bad.status == plan::ApplyStatus::rejected && !*moved &&
                  r_cold_bad.reason.find("<none>") != std::string::npos,
              "Round 6 cold-backend apply_candidate refuses non-empty prior_candidate_id");

        auto q_cold_pre = quote_for(want_id, 7, 100, std::nullopt);
        q_cold_pre.pre_open = true;
        q_cold_pre.max_ctx = 8192;
        q_cold_pre.committed_sessions = 1;
        q_cold_pre.session.device_bytes = 20;
        q_cold_pre.return_bytes = 30;
        q_cold_pre.quote_id = q_cold_pre.make_quote_id();
        plan::ApplyRequest cold_req;
        cold_req.current = cold_before;
        cold_req.desired = want;
        cold_req.reservation = reservation_for(want_id, 120, 7, std::nullopt);
        cold_req.reservation.quote_id = q_cold_pre.quote_id;
        cold_req.reservation.pre_open = true;
        cold_req.reservation.committed_sessions = 1;
        cold_req.reservation.full_context_tokens = 8192;
        cold_req.reservation.full_context_bytes = 20;
        cold_req.reservation.return_bytes = 30;
        cold_req.quote = q_cold_pre;
        cold_req.move_requested = true;
        cold_req.quiescent = true;
        const auto r_cold_ok = plan::apply_candidate(
            cold_req, ok_backend(cold_before, want, 7, 200, 1, q_cold_pre.quote_id, std::nullopt, q_cold_pre));
        check(r_cold_ok.status == plan::ApplyStatus::applied,
              "Round 6 cold-backend pre_open apply_candidate with prior_candidate_id=nullopt applies");
      }

      // Empty prior_candidate_id string ("") and present snapshot with empty candidate_id both refuse.
      {
        auto q_empty_src = quote_for(want_id, 7, 100, std::string(""));
        plan::ApplyRequest req;
        req.current = cur;
        req.desired = want;
        req.reservation = reservation_for(want_id, 100, 7, std::string(""));
        req.quote = q_empty_src;
        req.move_requested = true;
        req.quiescent = true;
        bool moved = false;
        auto b = ok_backend(cur, want, 7, 32ull << 30, 1, q_empty_src.quote_id, std::nullopt, q_empty_src);
        b.move = [&moved] {
          moved = true;
          return 0;
        };
        const auto r = plan::apply_candidate(req, b);
        check(r.status == plan::ApplyStatus::rejected && !moved && !r.reason.empty(),
              "Round 6 empty string prior_candidate_id never issues/applies before moving (" + r.reason + ")");

        plan::ChosenCandidate empty_cur = cur;
        empty_cur.candidate_id.clear();
        auto q_norm = quote_for(want_id, 7, 100, cur_id);
        req.reservation = reservation_for(want_id, 100, 7, cur_id);
        req.quote = q_norm;
        auto b_empty_snap = ok_backend(empty_cur, want, 7, 32ull << 30, 1, q_norm.quote_id, std::nullopt, q_norm);
        b_empty_snap.move = [&moved] {
          moved = true;
          return 0;
        };
        const auto r2 = plan::apply_candidate(req, b_empty_snap);
        check(r2.status == plan::ApplyStatus::rejected && !moved &&
                  r2.reason.find("empty candidate_id") != std::string::npos,
              "Round 6 present backend snapshot with empty candidate_id refuses before moving");
      }

      // Unknown upload_bytes == std::nullopt in non-pre-open apply_candidate and settle_return MUST refuse (never fall back).
      {
        auto q_unquoted_up = quote_for(want_id, 7, 100, cur_id);
        q_unquoted_up.upload_bytes = std::nullopt;
        q_unquoted_up.quote_id = q_unquoted_up.make_quote_id();
        plan::ApplyRequest sreq;
        sreq.current = cur;
        sreq.desired = want;
        sreq.reservation = reservation_for(want_id, 200, 7, cur_id);
        sreq.reservation.quote_id = q_unquoted_up.quote_id;
        sreq.quote = q_unquoted_up;
        sreq.another_request_open = false;
        sreq.quiescent = true;
        bool moved = false;
        auto b_ok = ok_backend(cur, want, 7, /*device_free=*/1000, 1, q_unquoted_up.quote_id, std::nullopt, q_unquoted_up);
        b_ok.move = [&moved] {
          moved = true;
          return 0;
        };
        sreq.move_requested = true;
        const auto ra = plan::apply_candidate(sreq, b_ok);
        check(ra.status == plan::ApplyStatus::rejected && !moved &&
                  ra.reason.find("unknown upload_bytes") != std::string::npos,
              "Round 7 apply_candidate with unquoted upload_bytes refuses even with ample device_free");

        sreq.move_requested = false;
        const auto rs = plan::settle_return(sreq, b_ok);
        check(rs.status == plan::ApplyStatus::rejected && !moved &&
                  rs.reason.find("unknown upload_bytes") != std::string::npos,
              "Round 7 settle_return with unquoted upload_bytes refuses even with ample device_free");
      }
    }

    // 2. Barrier loss during L2 revalidation and immediately before backend.move() in BOTH apply_candidate & settle_return.
    {
      const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
      const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);

      for (bool is_settle : {false, true}) {
        // 2a. Barrier drops inside L2 revalidation inside apply_plan.
        {
          bool held = true;
          bool moved = false;
          int snap_calls = 0;
          auto auth_q = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
          test::FakeSizingProvider l2_be;
          l2_be.resource_snapshot = [&held, &snap_calls]() -> std::optional<plan::MemoryTable::AvailableMemory> {
            ++snap_calls;
            // Issue uses calls 1-2; apply_plan revalidation calls 3-4. Drop barrier during revalidation.
            if (snap_calls >= 3) held = false;
            plan::MemoryTable::AvailableMemory s;
            s.free_vram = 32ull << 30;
            s.pinned_host_budget = 16ull << 30;
            s.pageable_host_budget = 16ull << 30;
            s.total_host_budget = 32ull << 30;
            return s;
          };
          l2_be.main_model_memory = [auth_q](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
            plan::MemoryTable::MainModelMemory m;
            m.device_bytes = auth_q.device_bytes;
            return m;
          };
          l2_be.seq_size = [](const plan::QuoteRequest& qr) -> std::optional<flyx_seq_size> {
            flyx_seq_size s{};
            s.device_positions = qr.layout.device_positions;
            return s;
          };
          l2_be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
          l2_be.move_bytes = [](const plan::QuoteRequest&) {
            return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
          };
          std::vector<plan::MemoryEntry> entries;
          for (int l = 0; l < 8; ++l) {
            for (int e = 0; e < 2; ++e) {
              plan::MemoryEntry me;
              me.layer = l;
              me.expert = e;
              me.kind = plan::MemoryEntry::Kind::moe_expert;
              me.location = plan::MemoryLocation::gpu;
              me.bytes = 1;
              entries.push_back(me);
            }
          }
          test::ObservedMemoryTable reval_tbl(std::move(l2_be), std::move(entries));
          plan::MemoryTableTestAccess::set_table_id(reval_tbl.mt, 0);
          plan::MemoryTableTestAccess::set_epoch(reval_tbl.mt, 7);
          plan::QuoteRequest qr;
          qr.layout = {8192, 2048, FLYX_KV_READ_ALL, 0, 0, 1024};
          qr.gpu_layers = 8;
          qr.gpu_experts_per_layer = 2;
          qr.rows_per_pass = 1024;
          qr.kv_full_precision_rows = 1024;
          qr.committed_sessions = 1;
          qr.return_bytes = 1ull << 30;
          qr.current_candidate_id = cur.candidate_id;
          qr.source_layout = qr.layout;  // Track D Backlog #1: same-layout prior, named explicitly
          const auto issued = reval_tbl.memory_needed(qr, nullptr);
          check(issued.has_value(), "Round 6 2a setup quote issues");

          plan::ApplyRequest req;
          req.current = cur;
          req.desired = want;
          req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
          req.quote = issued ? std::optional<plan::MemoryNeeded::CandidateQuote>(issued->candidates[0]) : auth_q;
          req.reservation.quote_id = req.quote->quote_id;
          req.move_requested = !is_settle;
          req.another_request_open = false;
          req.quiescent = true;
          auto b = ok_backend(cur, want, 7, 32ull << 30, 1, req.quote->quote_id);
          b.memory_table = &reval_tbl;
          b.observe_sizing = [&reval_tbl, &held, &snap_calls](
                                 const plan::QuoteRequest& qreq, const plan::MemoryTable::SizingInputs&) {
            ++snap_calls;
            held = false;
            return test::observe_candidate(reval_tbl.prov, qreq, reval_tbl.entries(), reval_tbl.demoted_ids);
          };
          b.barrier_held = [&held] { return held; };
          b.move = [&moved] {
            moved = true;
            return 0;
          };
          const auto res = is_settle ? plan::settle_return(req, b) : plan::apply_candidate(req, b);
          check(res.status == plan::ApplyStatus::rejected && !moved &&
                    (res.reason.find("barrier lost during quote re-verification") != std::string::npos ||
                     res.reason.find("sole-request barrier lost") != std::string::npos),
                is_settle ? "Round 6 settle_return rejects when barrier drops during apply_plan revalidation"
                          : "Round 6 apply_candidate rejects when barrier drops during apply_plan revalidation");
        }

        // 2b. Barrier drops after post-resolve check, right before backend.move().
        {
          plan::ApplyRequest req;
          req.current = cur;
          req.desired = want;
          req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
          req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
          req.move_requested = !is_settle;
          req.another_request_open = false;
          req.quiescent = true;
          int barrier_calls = 0;
          bool moved = false;
          auto b = ok_backend(cur, want, 7, 32ull << 30, 1, req.quote->quote_id);
          // barrier_held call 1: initial quiescent check
          // barrier_held call 2: after pre-move snapshot
          // barrier_held call 3: after 2nd read_issued_quote
          // barrier_held call 4: immediately before backend.move() -> returns false!
          b.barrier_held = [&barrier_calls] {
            ++barrier_calls;
            return barrier_calls < 4;
          };
          b.move = [&moved] {
            moved = true;
            return 0;
          };
          const auto res = is_settle ? plan::settle_return(req, b) : plan::apply_candidate(req, b);
          check(res.status == plan::ApplyStatus::rejected && !moved &&
                    res.reason.find("barrier lost before") != std::string::npos,
                is_settle ? "Round 6 settle_return rejects when barrier drops immediately before move"
                          : "Round 6 apply_candidate rejects when barrier drops immediately before move");
        }
      }
    }
  }

  {  // Round 7: Unknown upload_bytes and unknown return_bytes refuse; explicit 0 upload and cold pre_open apply.
    const std::string cur_id = "L1/E0/D2048/H0/S0/R1024";
    const std::string want_id = "L1/E1/D2048/H0/S0/R1024";
    const auto cur = candidate(cur_id, 50);
    const auto want = candidate(want_id, 40);

    // 1. End-to-end MemoryTable -> apply_candidate and settle_return with move_bytes={0, nullopt} vs {0, 0}.
    for (bool return_null_quote : {false, true}) {
      test::FakeSizingProvider be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 40;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 10;
        s.device_positions = 2048;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.move_bytes = [return_null_quote](const plan::QuoteRequest&)
          -> std::optional<std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        if (return_null_quote) return std::nullopt;
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, std::nullopt};
      };
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      test::ObservedMemoryTable table(std::move(be), {e});

      plan::QuoteRequest r;
      r.layout = flyx_seq_layout{8192, 0, FLYX_KV_READ_ALL, 0, 0, 0};
      r.gpu_layers = 1;
      r.gpu_experts_per_layer = 1;
      r.rows_per_pass = 1024;
      r.kv_full_precision_rows = 0;
      r.committed_sessions = 1;
      r.current_candidate_id = cur_id;
      r.source_layout = r.layout;  // Track D Backlog #1: same-layout prior, named explicitly
      r.return_bytes = 20;
      const auto q = table.memory_needed(r, nullptr)->candidates[0];
      check(!q.upload_bytes.has_value(), "Round 7 L2 preserves upload_bytes == nullopt");

      for (bool is_move : {true, false}) {
        auto moved = std::make_shared<bool>(false);
        plan::ApplyBackend b;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.memory_table = &table;
        b.move = [moved] {
          *moved = true;
          return 0;
        };
        b.snapshot = [cur, want, moved, e = q.quote_version, qid = q.quote_id]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = *moved ? e + 1 : e;
          s.candidate = *moved ? want : cur;
          s.quote_id = qid;
          s.device_free = 200;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          return s;
        };
        plan::ApplyRequest req;
        req.current = cur;
        req.desired = want;
        req.reservation = reservation_for(want_id, 50, q.quote_version, cur_id);
        req.reservation.quote_id = q.quote_id;
        req.reservation.return_bytes = 20;
        req.quote = q;
        req.move_requested = is_move;
        req.another_request_open = false;
        req.quiescent = true;
        const auto res = is_move ? plan::apply_candidate(req, b) : plan::settle_return(req, b);
        check(res.status == plan::ApplyStatus::rejected && !*moved &&
                  res.reason.find("unknown upload_bytes") != std::string::npos,
              is_move ? "Round 7 L2->L4 apply_candidate refuses unknown upload_bytes"
                      : "Round 7 L2->L4 settle_return refuses unknown upload_bytes");
      }
    }

    // 2. Explicit upload_bytes == 0 applies cleanly in BOTH apply_candidate and settle_return.
    {
      test::FakeSizingProvider be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 40;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 10;
        s.device_positions = 2048;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      test::ObservedMemoryTable table(std::move(be), {e});

      plan::QuoteRequest r;
      r.layout = flyx_seq_layout{8192, 0, FLYX_KV_READ_ALL, 0, 0, 0};
      r.gpu_layers = 1;
      r.gpu_experts_per_layer = 1;
      r.rows_per_pass = 1024;
      r.kv_full_precision_rows = 0;
      r.committed_sessions = 1;
      r.current_candidate_id = cur_id;
      r.source_layout = r.layout;  // Track D Backlog #1: same-layout prior, named explicitly
      r.return_bytes = 20;
      const auto q = table.memory_needed(r, nullptr)->candidates[0];
      check(q.upload_bytes.has_value() && *q.upload_bytes == 0, "Round 7 L2 quotes explicit 0 upload_bytes");

      for (bool is_move : {true, false}) {
        auto moved = std::make_shared<bool>(false);
        plan::ApplyBackend b;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.memory_table = &table;
        b.move = [moved] {
          *moved = true;
          return 0;
        };
        b.snapshot = [cur, want, moved, e = q.quote_version, qid = q.quote_id]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = *moved ? e + 1 : e;
          s.candidate = *moved ? want : cur;
          s.quote_id = qid;
          s.device_free = 200;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          return s;
        };
        plan::ApplyRequest req;
        req.current = cur;
        req.desired = want;
        req.reservation = reservation_for(want_id, 50, q.quote_version, cur_id);
        req.reservation.quote_id = q.quote_id;
        req.reservation.return_bytes = 20;
        req.quote = q;
        req.move_requested = is_move;
        req.another_request_open = false;
        req.quiescent = true;
        const auto res = is_move ? plan::apply_candidate(req, b) : plan::settle_return(req, b);
        check(res.status == plan::ApplyStatus::applied && *moved,
              is_move ? "Round 7 L2->L4 apply_candidate applies with explicit upload_bytes == 0"
                      : "Round 7 L2->L4 settle_return applies with explicit upload_bytes == 0");
      }
    }

    // 3. Cold pre_open with upload_bytes == std::nullopt still applies via full-load admission bill.
    {
      plan::ChosenCandidate cold_before{};
      cold_before.present = false;
      auto q_cold_pre = quote_for(want_id, 7, 100, std::nullopt);
      q_cold_pre.upload_bytes = std::nullopt;
      q_cold_pre.pre_open = true;
      q_cold_pre.max_ctx = 8192;
      q_cold_pre.committed_sessions = 1;
      q_cold_pre.session.device_bytes = 20;
      q_cold_pre.return_bytes = 30;
      q_cold_pre.quote_id = q_cold_pre.make_quote_id();
      plan::ApplyRequest cold_req;
      cold_req.current = cold_before;
      cold_req.desired = want;
      cold_req.reservation = reservation_for(want_id, 120, 7, std::nullopt);
      cold_req.reservation.quote_id = q_cold_pre.quote_id;
      cold_req.reservation.pre_open = true;
      cold_req.reservation.committed_sessions = 1;
      cold_req.reservation.full_context_tokens = 8192;
      cold_req.reservation.full_context_bytes = 20;
      cold_req.reservation.return_bytes = 30;
      cold_req.quote = q_cold_pre;
      cold_req.move_requested = true;
      cold_req.quiescent = true;
      const auto r = plan::apply_candidate(
          cold_req, ok_backend(cold_before, want, 7, 200, 1, q_cold_pre.quote_id, std::nullopt, q_cold_pre));
      check(r.status == plan::ApplyStatus::applied,
            "Round 7 cold pre_open with upload_bytes=nullopt applies via admission bill");
    }

    // 4. settle_return with missing q.return_bytes (std::nullopt) refuses before moving.
    {
      auto q_no_ret = quote_for(want_id, 7, 100, cur_id);
      q_no_ret.return_bytes = std::nullopt;
      q_no_ret.quote_id = q_no_ret.make_quote_id();
      plan::ApplyRequest sreq;
      sreq.current = cur;
      sreq.desired = want;
      sreq.reservation = reservation_for(want_id, 100, 7, cur_id);
      sreq.reservation.quote_id = q_no_ret.quote_id;
      sreq.reservation.return_bytes = 20;
      sreq.quote = q_no_ret;
      sreq.move_requested = false;
      sreq.another_request_open = false;
      sreq.quiescent = true;
      bool moved = false;
      auto b = ok_backend(cur, want, 7, 1000, 1, q_no_ret.quote_id, std::nullopt, q_no_ret);
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      const auto rs = plan::settle_return(sreq, b);
      check(rs.status == plan::ApplyStatus::rejected && !moved &&
                rs.reason.find("unknown return_bytes") != std::string::npos,
            "Round 7 settle_return refuses unknown return_bytes before moving");
    }
  }

  {  // Integrated MemoryTable -> rank_candidates -> apply_candidate.
    auto make_table = []() {
      test::FakeSizingProvider be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 100;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 10;
        s.device_positions = 2048;
        s.strata_from = 0;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.move_bytes = [](const plan::QuoteRequest& req) {
        // Explicit {0,0} on a verified same-placement stay; unquoted otherwise.
        if (req.current_candidate_id.has_value()) {
          return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
        }
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{std::nullopt, std::nullopt};
      };
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      return test::ObservedMemoryTable(std::move(be), {e});
    };

    // 1. Quote -> apply via the table succeeds; a bill change after issue
    // (table epoch bump) refuses before moving. Authority lives on the L2
    // (quote_version, quote_id) binding; L3 issuance is gone (Commit 3).
    test::ObservedMemoryTable table = make_table();
    plan::QuoteRequest req;
    req.layout = flyx_seq_layout{8192, 0, FLYX_KV_READ_ALL, 0, 0, 0};
    req.gpu_layers = 1;
    req.gpu_experts_per_layer = 1;
    req.rows_per_pass = 1024;
    req.kv_full_precision_rows = 0;
    req.committed_sessions = 1;
    req.return_bytes = 64;
    const auto first = table.memory_needed(req, nullptr);
    check(first.has_value(), "integrated L2 quotes the live placement");
    const std::string live_id = first->candidates[0].candidate_id;
    req.current_candidate_id = live_id;
    const auto need = table.memory_needed(req, nullptr);
    check(need.has_value() && need->candidates[0].upload_bytes.has_value() &&
              *need->candidates[0].upload_bytes == 0,
          "integrated L2 quotes explicit zero move on the verified stay");
    const plan::MemoryNeeded::CandidateQuote& auth = need->candidates[0];
    plan::ChosenCandidate cur;
    cur.present = true;
    cur.candidate_id = live_id;
    cur.placement = plan::make_uniform_plan(1, true, auth.gpu_experts_per_layer, auth.rows_per_pass,
                                            auth.cold_path, auth.order);
    cur.device_bytes = auth.device_bytes;
    bool moved = false;
    plan::ApplyBackend b;
    b.verify_old = [] { return true; };
    b.verify_new = [] { return true; };
    b.barrier_held = [] { return true; };
    b.memory_table = &table;
    b.move = [&moved] {
      moved = true;
      return 0;
    };
    const uint64_t eq = need->quote_version;
    const std::string qid = auth.quote_id;
    b.snapshot = [live_id, &moved, eq, qid]() -> std::optional<plan::ApplyBackend::Snapshot> {
      plan::ApplyBackend::Snapshot s;
      s.quote_version = moved ? eq + 1 : eq;
      plan::ChosenCandidate c;
      c.present = true;
      c.candidate_id = live_id;
      s.candidate = c;
      s.quote_id = qid;
      s.device_free = 32ull << 30;
      s.host_pinned_free = 16ull << 30;
      s.host_pageable_free = 16ull << 30;
      return s;
    };
    plan::ApplyRequest areq;
    areq.current = cur;
    areq.desired = cur;
    areq.reservation.candidate_id = live_id;
    areq.reservation.quote_id = qid;
    areq.reservation.quote_version = eq;
    areq.reservation.device_bytes = 110;
    areq.reservation.return_bytes = 64;
    areq.reservation.valid = true;
    areq.quote = auth;
    areq.current_epoch = eq;
    areq.move_requested = false;
    areq.another_request_open = false;
    areq.quiescent = true;
    const auto applied = plan::apply_candidate(areq, b);
    check(applied.status == plan::ApplyStatus::applied,
          "integrated apply_candidate succeeds via L2 make_quote_reader (" + applied.reason + ")");
    // Mutate the bill after issue: bump the table epoch and verify apply
    // refuses before moving.
    plan::MemoryTableTestAccess::advance_quote_version(table.mt);
    moved = false;
    const auto stale = plan::apply_candidate(areq, b);
    check(stale.status == plan::ApplyStatus::rejected && !moved,
          "integrated apply_candidate refuses after L2 bill change before moving");

    // 2. An estimate-counted term labels the bill estimate: L4 apply still
    // verifies the (quote_version, quote_id) authority binding.
    test::ObservedMemoryTable qtable = make_table();
    plan::QuoteRequest qreq = req;
    qreq.current_candidate_id = std::nullopt;
    // (Re-quote without a current placement: move stays unquoted, which the
    // decode-free geometry below never prices.)
    const auto qneed = qtable.memory_needed(qreq, nullptr);
    check(qneed.has_value(), "integrated estimate-term quote issues");
    if (qneed) {
      // Estimate-counted QSA decode term with nonzero bytes (backend-quoted
      // session QSA, no covering measurement anywhere).
      auto mutated = *qneed;
      auto& qc = mutated.candidates[0];
      qc.qsa_decode_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic{
          4096, plan::MemoryNeeded::CandidateQuote::Phase::decode,
          plan::MemoryNeeded::CandidateQuote::BytesPer::row,
          plan::MemoryNeeded::CandidateQuote::BytesCountedBy::estimate, ""};
      check(qc.make_quote_id() == qc.quote_id, "mutated bill keeps its canonical quote_id");
      // The mutated bill is no longer the table's authoritative bill, so L4
      // apply refuses it (never forges): the reservation binds the
      // authoritative (quote_version, quote_id), and the caller-supplied
      // mutated quote differs from the L2-issued bill.
      {
        plan::ChosenCandidate forged;
        forged.present = true;
        forged.candidate_id = qc.candidate_id;
        forged.placement = plan::make_uniform_plan(1, true, qc.gpu_experts_per_layer, qc.rows_per_pass,
                                                   qc.cold_path, qc.order);
        plan::ApplyRequest mut_req;
        mut_req.current = forged;
        mut_req.desired = forged;
        mut_req.reservation.candidate_id = qc.candidate_id;
        mut_req.reservation.quote_id = qc.quote_id;
        mut_req.reservation.quote_version = qneed->quote_version;
        mut_req.reservation.device_bytes = qc.device_bytes;
        mut_req.reservation.valid = true;
        mut_req.quote = qc;
        mut_req.current_epoch = qneed->quote_version;
        mut_req.move_requested = false;
        mut_req.quiescent = true;
        mut_req.another_request_open = false;
        plan::ApplyBackend mut_b;
        mut_b.verify_old = [] { return true; };
        mut_b.verify_new = [] { return true; };
        mut_b.barrier_held = [] { return true; };
        mut_b.memory_table = &qtable;
        bool mut_moved = false;
        mut_b.move = [&mut_moved] {
          mut_moved = true;
          return 0;
        };
        const uint64_t mut_eq = qneed->quote_version;
        const std::string mut_qid = qc.quote_id;
        const std::string mut_live = qc.candidate_id;
        mut_b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = mut_eq;
          s.quote_id = mut_qid;
          plan::ChosenCandidate c;
          c.present = true;
          c.candidate_id = mut_live;
          s.candidate = c;
          s.device_free = 32ull << 30;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          return s;
        };
        const auto mut_applied = plan::apply_candidate(mut_req, mut_b);
        check(mut_applied.status == plan::ApplyStatus::rejected && !mut_moved,
              "forged bill refuses apply naming the mismatch (" + mut_applied.reason + ")");
      }
    }
  }

  {  // P1 #1c: stale headroom between before and confirm refuses before move (zero moves).
    // Headroom drops between before and confirm.
    for (const bool is_settle : {false, true}) {
      const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
      const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
      const auto q = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = is_settle ? cur : want;
      if (is_settle) {
        // settle_return restores want from cur? Use split->restored pattern.
        req.current = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
        req.desired = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
      }
      // Build quotes matching the settle/apply direction.
      plan::MemoryNeeded::CandidateQuote qq;
      plan::MemoryReservation rr;
      if (!is_settle) {
        req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
        req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      } else {
        const auto split = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
        const auto restored = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
        req.current = split;
        req.desired = restored;
        qq = quote_for(restored.candidate_id, 7, 12ull << 30, split.candidate_id);
        qq.upload_bytes = 2ull << 30;
        qq.quote_id = qq.make_quote_id();
        req.reservation = reservation_for(restored.candidate_id, 12ull << 30, 7, split.candidate_id);
        req.reservation.quote_id = qq.quote_id;
        req.quote = qq;
        req.another_request_open = false;
      }
      req.move_requested = !is_settle ? true : false;
      req.quiescent = true;
      int snap_calls = 0;
      plan::ApplyBackend b = ok_backend(req.current, req.desired, 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote);
      // Override snapshot: before (call 1) has full headroom, confirm (call 2) drops device_free.
      auto base_snap = b.snapshot;
      b.snapshot = [base_snap, &snap_calls]() -> std::optional<plan::ApplyBackend::Snapshot> {
        ++snap_calls;
        auto s = base_snap();
        if (snap_calls == 2 && s.has_value()) {
          s->device_free = 1;  // headroom collapse between before and confirm
        }
        return s;
      };
      bool moved = false;
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      const plan::ApplyResult r = is_settle ? plan::settle_return(req, b) : plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected, is_settle ? "settle confirm headroom drop refuses" : "apply confirm headroom drop refuses");
      check(!moved, is_settle ? "settle confirm drop moves nothing" : "apply confirm drop moves nothing");
    }
    // Epoch advances between before and confirm.
    {
      const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
      const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      req.move_requested = true;
      req.quiescent = true;
      int snap_calls = 0;
      plan::ApplyBackend b = ok_backend(cur, want, 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote);
      auto base_snap = b.snapshot;
      b.snapshot = [base_snap, &snap_calls]() -> std::optional<plan::ApplyBackend::Snapshot> {
        ++snap_calls;
        auto s = base_snap();
        if (snap_calls == 2 && s.has_value()) s->quote_version = 999;  // epoch advance between before and confirm
        return s;
      };
      bool moved = false;
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected, "apply confirm epoch advance refuses");
      check(!moved, "apply confirm epoch advance moves nothing");
    }
  }

  {  // P1 #1b reviewer exact: free_vram 200->0 + version bump inside re-quote, bill unchanged.
    // Stable control provably reaches move() and applies; ONLY the injected headroom drop refuses.
    for (const bool is_settle : {false, true}) {
      for (const bool inject_drop : {false, true}) {
        auto free_vram = std::make_shared<uint64_t>(200);
        auto res_ver = std::make_shared<uint64_t>(0);
        auto main_calls = std::make_shared<int>(0);
        test::FakeSizingProvider be;
        be.resource_snapshot = [free_vram, res_ver]() -> std::optional<plan::MemoryTable::AvailableMemory> {
          plan::MemoryTable::AvailableMemory s;
          s.free_vram = *free_vram;
          s.pinned_host_budget = 16ull << 30;
          s.pageable_host_budget = 16ull << 30;
          s.resource_version = *res_ver;
          return s;
        };
        be.main_model_memory = [main_calls, free_vram, res_ver, inject_drop](const plan::QuoteRequest&)
            -> std::optional<plan::MemoryTable::MainModelMemory> {
          ++*main_calls;
          if (inject_drop && *main_calls > 1) {
            *free_vram = 0;
            *res_ver = 1;
          }
          plan::MemoryTable::MainModelMemory m;
          m.device_bytes = 1ull << 20;
          return m;
        };
        be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
          flyx_seq_size s{};
          s.device = 1ull << 20;
          s.host = 0;
          s.pinned = 0;
          s.device_positions = 2048;
          s.copies = 0;
          s.strata_from = 0;
          return s;
        };
        be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 32; };
        be.move_bytes = [](const plan::QuoteRequest&) -> std::optional<
            std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
          return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
        };
        plan::MemoryEntry w;
        w.layer = 0;
        w.expert = -1;
        w.kind = plan::MemoryEntry::Kind::whole_layer;
        plan::MemorySizeCalculator shape;
        test::ObservedMemoryTable tbl(std::move(be), {w}, shape);
        const std::string prior_id = "L1/E0/D2048/H0/S0/R512";
        plan::QuoteRequest qr;
        qr.layout = {8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
        qr.gpu_layers = 1;
        qr.gpu_experts_per_layer = 0;
        qr.rows_per_pass = 1024;
        qr.kv_full_precision_rows = 0;
        qr.committed_sessions = 1;
        qr.current_candidate_id = prior_id;
        qr.source_layout = qr.layout;  // Track D Backlog #1: same-layout prior, named explicitly
        qr.return_bytes = 64;
        auto quoted = tbl.memory_needed(qr, nullptr);
        check(quoted.has_value(), is_settle ? "settle P1#1b baseline quotes" : "apply P1#1b baseline quotes");
        if (!quoted) continue;
        const auto& qc = quoted->candidates[0];
        // Reset mutation counter so revalidation (inside apply/settle) runs from a clean baseline.
        *main_calls = 1;
        *free_vram = 200;
        *res_ver = 0;
        auto moved = std::make_shared<bool>(false);
        plan::ApplyBackend b;
        b.snapshot = [moved, prior_id, qc, free_vram, res_ver]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = *moved ? qc.quote_version + 1 : qc.quote_version;
          s.quote_id = qc.quote_id;
          s.candidate.present = true;
          s.candidate.candidate_id = *moved ? qc.candidate_id : prior_id;
          s.device_free = *free_vram;
          s.resource_version = *res_ver;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          s.committed_sessions = 1;
          return s;
        };
        b.barrier_held = [] { return true; };
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.memory_table = &tbl;
        b.observe_sizing = [&tbl](const plan::QuoteRequest& r, const plan::MemoryTable::SizingInputs&) {
          return test::observe_candidate(tbl.prov, r, tbl.entries(), tbl.demoted_ids);
        };
        b.move = [moved] {
          *moved = true;
          return 0;
        };
        plan::ApplyRequest req;
        req.reservation.candidate_id = qc.candidate_id;
        req.reservation.quote_id = qc.quote_id;
        req.reservation.quote_version = qc.quote_version;
        req.reservation.device_bytes = 32ull << 30;
        req.reservation.pinned_ram_bytes = 0;
        req.reservation.pageable_ram_bytes = 0;
        req.reservation.return_bytes = qc.return_bytes.value_or(0);
        req.reservation.committed_sessions = 1;
        req.reservation.valid = true;
        req.desired.candidate_id = qc.candidate_id;
        req.desired.present = true;
        req.current.present = true;
        req.current.candidate_id = prior_id;
        req.quiescent = true;
        req.another_request_open = false;
        req.move_requested = !is_settle;
        const plan::ApplyResult r = is_settle ? plan::settle_return(req, b) : plan::apply_candidate(req, b);
        if (!inject_drop) {
          check(r.status == plan::ApplyStatus::applied && *moved,
                is_settle ? "settle P1#1b stable control reaches move and applies"
                          : "apply P1#1b stable control reaches move and applies");
        } else {
          check(r.status == plan::ApplyStatus::rejected && !*moved &&
                    (r.reason.find("mid-revalidation") != std::string::npos ||
                     r.reason.find("live headroom changed") != std::string::npos),
                is_settle ? "settle P1#1b mid-quote drop refuses at revalidation"
                          : "apply P1#1b mid-quote drop refuses at revalidation");
        }
      }
    }
  }

  {  // Round 3 Item 1: 900 resident, 200 free, 0 upload stay accepted by apply_candidate; cold open 900 > 200 rejected.
    test::FakeSizingProvider be;
    be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
      plan::MemoryTable::AvailableMemory s;
      s.free_vram = 200;
      s.pinned_host_budget = 16ull << 30;
      s.pageable_host_budget = 16ull << 30;
      return s;
    };
    be.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = 600;
      return m;
    };
    be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s{};
      s.device = 200;
      s.device_positions = 2048;
      return s;
    };
    be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 100; };
    be.move_bytes = [](const plan::QuoteRequest&) {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
    };
    plan::MemoryEntry w;
    w.layer = 0;
    w.expert = -1;
    w.kind = plan::MemoryEntry::Kind::whole_layer;
    test::ObservedMemoryTable tbl(std::move(be), {w});
    const std::string stay_id = "L1/E0/D2048/H0/S0/R1024";
    plan::QuoteRequest stay_qr;
    stay_qr.layout = {8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
    stay_qr.gpu_layers = 1;
    stay_qr.rows_per_pass = 1024;
    stay_qr.committed_sessions = 1;
    stay_qr.current_candidate_id = stay_id;
    stay_qr.source_layout = stay_qr.layout;
    auto stay_q = tbl.memory_needed(stay_qr, nullptr);
    check(stay_q.has_value(), "Round 3 Item 1 apply stay quote issues");
    if (stay_q) {
      const auto& qc = stay_q->candidates[0];
      bool moved = false;
      plan::ApplyBackend b;
      b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.quote_version = qc.quote_version;
        s.quote_id = qc.quote_id;
        s.candidate.present = true;
        s.candidate.candidate_id = stay_id;
        s.device_free = 200;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
        return s;
      };
      b.barrier_held = [] { return true; };
      b.verify_old = [] { return true; };
      b.verify_new = [] { return true; };
      b.memory_table = &tbl;
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      plan::ApplyRequest req;
      req.current.present = true;
      req.current.candidate_id = stay_id;
      req.desired = req.current;
      req.reservation.candidate_id = qc.candidate_id;
      req.reservation.quote_id = qc.quote_id;
      req.reservation.quote_version = qc.quote_version;
      req.reservation.device_bytes = 900;
      req.reservation.committed_sessions = 1;
      req.reservation.valid = true;
      req.move_requested = false;
      req.quiescent = true;
      const auto r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::applied && !moved,
            "Round 3 Item 1 stay (900 resident, 200 free, 0 upload) accepted by apply_candidate");
    }

    plan::QuoteRequest cold_qr = stay_qr;
    cold_qr.current_candidate_id = std::nullopt;
    cold_qr.pre_open = true;
    cold_qr.return_bytes = 1;
    auto cold_q = tbl.memory_needed(cold_qr, nullptr);
    check(cold_q.has_value(), "Round 3 Item 1 apply cold open quote issues");
    if (cold_q) {
      const auto& qc = cold_q->candidates[0];
      bool moved = false;
      plan::ApplyBackend b;
      b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.quote_version = qc.quote_version;
        s.candidate.present = false;
        s.device_free = 200;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
        s.committed_sessions = 1;
        return s;
      };
      b.barrier_held = [] { return true; };
      b.verify_old = [] { return true; };
      b.verify_new = [] { return true; };
      b.memory_table = &tbl;
      b.move = [&moved] {
        moved = true;
        return 0;
      };
      plan::ApplyRequest req;
      req.desired.present = true;
      req.desired.candidate_id = qc.candidate_id;
      req.reservation.candidate_id = qc.candidate_id;
      req.reservation.quote_id = qc.quote_id;
      req.reservation.quote_version = qc.quote_version;
      req.reservation.device_bytes = 900;
      req.reservation.return_bytes = 1;
      req.reservation.committed_sessions = 1;
      req.reservation.full_context_tokens = 8192;
      req.reservation.full_context_bytes = 200;
      req.reservation.pre_open = true;
      req.reservation.valid = true;
      req.move_requested = true;
      req.quiescent = true;
      const auto r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected && !moved &&
                r.reason.find("insufficient live VRAM") != std::string::npos,
            "Round 3 Item 1 cold open (900 > 200) still rejected by apply_candidate");
    }
  }

  {  // P1 #3: deferred return consistency between apply_candidate and settle_return.
    const auto split = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    auto base_req = [&]() {
      plan::ApplyRequest req;
      req.current = split;
      req.desired = split;
      req.reservation = reservation_for(split.candidate_id, 10ull << 30, 7, split.candidate_id);
      req.quote = quote_for(split.candidate_id, 7, 10ull << 30, split.candidate_id);
      req.move_requested = false;
      req.another_request_open = true;
      return req;
    };
    // Missing active placement (present=false) -> REJECTED, never return_later.
    {
      plan::ApplyRequest req = base_req();
      plan::ApplyBackend b = ok_backend(split, split, 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote);
      b.snapshot = []() -> std::optional<plan::ApplyBackend::Snapshot> {
        plan::ApplyBackend::Snapshot s;
        s.quote_version = 7;
        s.quote_id = "q";
        s.candidate.present = false;  // no active placement
        s.device_free = 32ull << 30;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
        return s;
      };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected, "P1#3 apply missing active placement rejects (no return_later)");
    }
    // Missing prior_candidate_id -> REJECTED.
    {
      plan::ApplyRequest req = base_req();
      req.quote->prior_candidate_id = std::nullopt;
      req.reservation.quote_id = req.quote->quote_id;
      plan::ApplyBackend b = ok_backend(split, split, 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote);
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected, "P1#3 apply missing prior_candidate_id rejects");
    }
    // Mismatched prior_candidate_id -> REJECTED.
    {
      plan::ApplyRequest req = base_req();
      req.quote->prior_candidate_id = std::string("OTHER");
      req.reservation.quote_id = req.quote->quote_id;
      plan::ApplyBackend b = ok_backend(split, split, 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote);
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      check(r.status == plan::ApplyStatus::rejected, "P1#3 apply mismatched prior_candidate_id rejects");
    }
    // Round 3 Item 3: settle_return (both another_request_open=true and false) shares validate_deferred_return_source.
    for (const bool other_open : {true, false}) {
      // Missing active placement -> REJECTED with shared predicate message.
      {
        plan::ApplyRequest req = base_req();
        req.another_request_open = other_open;
        req.quiescent = !other_open;
        req.quote->prior_candidate_id = std::nullopt;
        req.quote->quote_id = req.quote->make_quote_id();
        req.reservation.quote_id = req.quote->quote_id;
        plan::ApplyBackend b = ok_backend(split, split, 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote);
        b.snapshot = [qid = req.quote->quote_id]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = 7;
          s.quote_id = qid;
          s.candidate.present = false;
          s.device_free = 32ull << 30;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          return s;
        };
        const plan::ApplyResult r = plan::settle_return(req, b);
        check(r.status == plan::ApplyStatus::rejected &&
                  r.reason.find("deferred return has no active placement") != std::string::npos,
              "Item 3 settle_return shares validate_deferred_return_source for absent placement");
      }
      // return_bytes == 0 -> REJECTED with shared predicate message.
      {
        plan::ApplyRequest req = base_req();
        req.another_request_open = other_open;
        req.quiescent = !other_open;
        req.quote->return_bytes = 0;
        req.quote->quote_id = req.quote->make_quote_id();
        req.reservation.quote_id = req.quote->quote_id;
        plan::ApplyBackend b = ok_backend(split, split, 7, 32ull << 30, 1, std::nullopt, std::nullopt, req.quote);
        const plan::ApplyResult r = plan::settle_return(req, b);
        check(r.status == plan::ApplyStatus::rejected &&
                  r.reason.find("deferred return requires an explicit positive L2-quoted return fence") !=
                      std::string::npos,
              "Item 3 settle_return shares validate_deferred_return_source for zero return_bytes");
      }
    }
  }

  {  // P1 #4c: frozen shadow quotes never authorize apply or settle (zero moves).
    test::FakeSizingProvider be;
    be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
      plan::MemoryTable::AvailableMemory s;
      s.free_vram = 32ull << 30;
      s.pinned_host_budget = 16ull << 30;
      s.pageable_host_budget = 16ull << 30;
      return s;
    };
    be.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = 1ull << 20;
      return m;
    };
    be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s{};
      s.device = 1ull << 20;
      s.device_positions = 2048;
      s.copies = 0;
      s.strata_from = 0;
      return s;
    };
    be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 64ull << 20; };
    be.move_bytes = [](const plan::QuoteRequest&) -> std::optional<
        std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
    };
    plan::MemoryEntry w;
    w.layer = 0;
    w.expert = -1;
    w.kind = plan::MemoryEntry::Kind::whole_layer;
    plan::QuoteRequest qr;
    qr.layout = {8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
    qr.gpu_layers = 1;
    qr.rows_per_pass = 1024;
    qr.committed_sessions = 1;
    test::ObservedMemoryTable shadow(std::move(be), {w}, plan::MemorySizeCalculator{}, {}, /*shadow_only=*/true);
    check(plan::MemoryTableTestAccess::shadow_only(shadow.mt), "P1#4c make_shadow stamps shadow_only");
    auto sq = shadow.memory_needed(qr, nullptr);
    check(sq.has_value() && sq->candidates[0].shadow_only, "P1#4c shadow quote carries shadow_only");
    if (sq) {
      const auto& qc = sq->candidates[0];
      check(qc.quote_id.find("|SH1") != std::string::npos, "P1#4c shadow quote_id carries |SH1");
      for (const bool is_settle : {false, true}) {
        plan::ApplyBackend b;
        b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = sq->quote_version;
          s.candidate.present = true;
          s.candidate.candidate_id = qc.candidate_id;
          s.device_free = 32ull << 30;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          return s;
        };
        b.barrier_held = [] { return true; };
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.memory_table = &shadow;
        bool moved = false;
        b.move = [&moved] {
          moved = true;
          return 0;
        };
        plan::ApplyRequest req;
        req.reservation.candidate_id = qc.candidate_id;
        req.reservation.quote_id = qc.quote_id;
        req.reservation.quote_version = qc.quote_version;
        req.reservation.device_bytes = 32ull << 30;
        req.reservation.valid = true;
        req.reservation.return_bytes = qc.return_bytes.value_or(0);
        req.desired.candidate_id = qc.candidate_id;
        req.desired.present = true;
        req.quiescent = true;
        req.move_requested = true;
        req.another_request_open = false;
        const plan::ApplyResult r = is_settle ? plan::settle_return(req, b) : plan::apply_candidate(req, b);
        check(r.status == plan::ApplyStatus::rejected, is_settle ? "P1#4c shadow quote refuses settle" : "P1#4c shadow quote refuses apply");
        check(r.reason.find("shadow") != std::string::npos, "P1#4c refusal names shadow/frozen");
        check(!moved, is_settle ? "P1#4c settle moves nothing" : "P1#4c apply moves nothing");
      }
    }
  }

  {  // Finding 1: Post-open incremental peak admission (200 free / 100 upload / 300 new workspace)
     // refuses before move() in BOTH apply_candidate and settle_return, and session growth rejects too.
    const std::string cur_id = "L1/E0/D2048/H0/S0/R512";
    const std::string want_id = "L1/E0/D2048/H0/S0/R1024";
    const auto cur = candidate(cur_id, 600);
    const auto want = candidate(want_id, 700);
    auto make_transition_table = [&](uint64_t new_ws, uint64_t d2048_sess, uint64_t d4096_sess) {
      test::FakeSizingProvider be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 200;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&) {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 600;
        return m;
      };
      be.seq_size = [d2048_sess, d4096_sess](const plan::QuoteRequest& r) {
        flyx_seq_size s{};
        s.device = (r.layout.device_positions >= 4096) ? d4096_sess : d2048_sess;
        s.device_positions = r.layout.device_positions;
        return s;
      };
      be.workspace_quote = [new_ws](const plan::QuoteRequest& r) -> std::optional<uint64_t> {
        return r.rows_per_pass == 1024 ? new_ws : 0;
      };
      be.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 100ull};
      };
      plan::MemoryEntry w;
      w.layer = 0;
      w.expert = -1;
      w.kind = plan::MemoryEntry::Kind::whole_layer;
      return test::ObservedMemoryTable(std::move(be), {w});
    };

    // (a) 200 free / 100 upload / 300 new workspace -> 400 > 200 refuses in BOTH apply_candidate & settle_return
    // (verified directly at L4 headroom check as well as end-to-end through MemoryTable::apply_plan).
    test::ObservedMemoryTable tbl = make_transition_table(/*new_ws=*/300, /*d2048_sess=*/200, /*d4096_sess=*/200);
    plan::QuoteRequest qr;
    qr.layout = {8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
    qr.gpu_layers = 1;
    qr.rows_per_pass = 1024;
    qr.committed_sessions = 1;
    qr.return_bytes = 20;
    qr.source_layout = qr.layout;  // Track D Backlog #1: same-layout prior, named explicitly
    qr.current_candidate_id = cur_id;
    const auto qres = tbl.memory_needed(qr, nullptr);
    check(qres.has_value(), "Finding 1: 200 free / 100 upload / 300 new workspace quotes cleanly");
    if (qres) {
      const auto& qc = qres->candidates[0];
      check(qc.memory_to_reserve()->new_workspace_bytes == 300 && qc.memory_to_reserve()->session_growth_bytes == 0,
            "Finding 1: memory_to_reserve separates new_workspace_bytes=300 and session_growth_bytes=0");
      for (const bool is_settle : {false, true}) {
        bool moved = false;
        plan::ApplyBackend b;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.memory_table = &tbl;
        b.move = [&moved] {
          moved = true;
          return 0;
        };
        b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = qc.quote_version;
          s.quote_id = qc.quote_id;
          s.candidate = cur;
          s.device_free = 200;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          return s;
        };
        plan::ApplyRequest req;
        req.current = cur;
        req.desired = want;
        req.reservation = reservation_for(qc.candidate_id, qc.memory_to_reserve()->device_admission, qc.quote_version, cur_id);
        req.reservation.quote_id = qc.quote_id;
        req.reservation.return_bytes = 20;
        req.quote = qc;
        req.move_requested = !is_settle;
        req.quiescent = true;
        const plan::ApplyResult r = is_settle ? plan::settle_return(req, b) : plan::apply_candidate(req, b);
        check(r.status == plan::ApplyStatus::rejected && !moved && r.reason.find("incremental peak") != std::string::npos,
              is_settle ? "Finding 1 single-path settle_return refuses 200 free / 100 upload / 300 new workspace"
                        : "Finding 1 single-path apply_candidate refuses 200 free / 100 upload / 300 new workspace");
      }
    }

    // Finding 2 (Round 5): Single-path L4 -> MemoryTable::apply_plan enforces full
    // return fence on top of upload + new workspace: 200 free, 100 upload, 20 workspace,
    // 100 return fence (220 > 200) -> refused before backend.move().
    {
      test::ObservedMemoryTable tbl_ret = make_transition_table(/*new_ws=*/20, /*d2048_sess=*/200, /*d4096_sess=*/200);
      plan::QuoteRequest qr_ret;
      qr_ret.layout = {8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
      qr_ret.gpu_layers = 1;
      qr_ret.rows_per_pass = 1024;
      qr_ret.committed_sessions = 1;
      qr_ret.return_bytes = 100;
      qr_ret.source_layout = qr_ret.layout;  // Track D Backlog #1: same-layout prior, named explicitly
      qr_ret.current_candidate_id = cur_id;
      const auto qret = tbl_ret.memory_needed(qr_ret, nullptr);
      check(qret.has_value(), "Round 5 Finding 2: 200 free / 100 upload / 20 new workspace / 100 return fence quotes cleanly");
      if (qret) {
        const auto& qc = qret->candidates[0];
        bool moved = false;
        plan::ApplyBackend b;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.memory_table = &tbl_ret;
        b.move = [&moved] {
          moved = true;
          return 0;
        };
        b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = qc.quote_version;
          s.quote_id = qc.quote_id;
          s.candidate = cur;
          s.device_free = 200;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          return s;
        };
        plan::ApplyRequest req;
        req.current = cur;
        req.desired = want;
        req.reservation = reservation_for(qc.candidate_id, qc.memory_to_reserve()->device_admission, qc.quote_version, cur_id);
        req.reservation.quote_id = qc.quote_id;
        req.reservation.return_bytes = 100;
        req.quote = qc;
        req.move_requested = true;
        req.quiescent = true;
        const plan::ApplyResult r = plan::apply_candidate(req, b);
        check(r.status == plan::ApplyStatus::rejected && !moved &&
                  r.reason.find("return exceed backend") != std::string::npos,
              "Round 5 Finding 2: 100 upload + 20 new workspace + 100 return fence = 220 > 200 refuses in apply_candidate before move");
      }
    }

    // (b) Session growth (200 free / 100 upload / 0 workspace / 150 session_growth_bytes -> 250 > 200) refuses before move.
    test::ObservedMemoryTable tbl_sg = make_transition_table(/*new_ws=*/0, /*d2048_sess=*/200, /*d4096_sess=*/350);
    plan::QuoteRequest qr_sg = qr;
    qr_sg.layout = {8192, 4096, FLYX_KV_AUTO, 2, 0, 0};
    qr_sg.current_candidate_id = cur_id;
    const auto qsg = tbl_sg.memory_needed(qr_sg, nullptr);
    check(qsg.has_value() && qsg->candidates[0].session_growth_bytes == 150 &&
              qsg->candidates[0].memory_to_reserve()->session_growth_bytes == 150,
          "Finding 1: transition from D2048(200) to D4096(350) quotes session_growth_bytes == 150");
    if (qsg) {
      const auto& qc = qsg->candidates[0];
      for (const bool is_settle : {false, true}) {
        bool moved = false;
        plan::ApplyBackend b;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.memory_table = &tbl_sg;
        b.move = [&moved] {
          moved = true;
          return 0;
        };
        b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = qc.quote_version;
          s.quote_id = qc.quote_id;
          s.candidate = cur;
          s.device_free = 200;
          s.host_pinned_free = 16ull << 30;
          s.host_pageable_free = 16ull << 30;
          return s;
        };
        plan::ApplyRequest req;
        req.current = cur;
        req.desired = candidate(qc.candidate_id, 700);
        req.reservation = reservation_for(qc.candidate_id, qc.memory_to_reserve()->device_admission, qc.quote_version, cur_id);
        req.reservation.quote_id = qc.quote_id;
        req.reservation.return_bytes = 20;
        req.quote = qc;
        req.move_requested = !is_settle;
        req.quiescent = true;
        const plan::ApplyResult r = is_settle ? plan::settle_return(req, b) : plan::apply_candidate(req, b);
        check(r.status == plan::ApplyStatus::rejected && !moved && r.reason.find("incremental peak") != std::string::npos,
              is_settle ? "Finding 1: session growth peak refuses before move in settle_return"
                        : "Finding 1: session growth peak refuses before move in apply_candidate");
      }
    }
  }

  {  // Blocking 6 (L2 == L4 agreement on incremental pinned bill for an existing
     // 100-byte pinned session with 0 pinned weights, where
     // new_pinned_weight_bytes is nullopt):
     //   (1) 0 new pins + unknown free room -> BOTH L2 and L4 PASS
     //   (2) 0 new pins + 50 known free (< 100 held) -> BOTH L2 and L4 PASS
     //   (3) 60 new pins + unknown free room -> BOTH L2 and L4 REFUSE
     //   (4) 60 new pins + 50 known free -> BOTH L2 and L4 REFUSE
    struct B6Case {
      const char* name;
      uint64_t new_pins;
      std::optional<uint64_t> free_pinned;
      bool expect_pass;
    };
    const B6Case cases[] = {
        {"0 new pins, unknown room", 0, std::nullopt, true},
        {"0 new pins, 50 free < 100 held", 0, uint64_t{50}, true},
        {"60 new pins, unknown room", 60, std::nullopt, false},
        {"60 new pins, 50 free", 60, uint64_t{50}, false},
    };
    for (const auto& tc : cases) {
      // To exercise BOTH quote-time L2 AND apply-time L2/L4 even for the
      // refusing cases, first verify L2 quote_one under tc.free_pinned, and
      // when tc.expect_pass is false also quote under generous room then
      // tighten live host_pinned_free to tc.free_pinned so L2 check_plan and
      // L4 apply_candidate are both directly exercised!
      auto make_b6_table = [&](std::optional<uint64_t> snap_pinned_room) {
        test::FakeSizingProvider be;
        be.resource_snapshot = [snap_pinned_room]() -> std::optional<plan::MemoryTable::AvailableMemory> {
          plan::MemoryTable::AvailableMemory s;
          s.free_vram = 1000;
          s.pinned_host_budget = snap_pinned_room;
          s.pageable_host_budget = 16ull << 30;
          return s;
        };
        be.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
          plan::MemoryTable::MainModelMemory m;
          m.device_bytes = 200;
          m.pinned_ram_bytes = 0;  // 0 pinned weights -> new_pinned_weight_bytes stays nullopt
          return m;
        };
        be.seq_size = [tc](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
          flyx_seq_size s{};
          s.device = 100;
          const uint64_t pinned = req.rows_per_pass == 1024 ? (100 + tc.new_pins) : 100;
          s.host = pinned;
          s.pinned = pinned;
          s.device_positions = req.layout.device_positions;
          return s;
        };
        be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 50; };
        be.move_bytes = [](const plan::QuoteRequest&) {
          return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
        };
        plan::MemoryEntry w;
        w.layer = 0;
        w.expert = -1;
        w.kind = plan::MemoryEntry::Kind::whole_layer;
        return test::ObservedMemoryTable(std::move(be), {w});
      };

      const std::string cur_id = "L1/E0/D2048/H0/S0/R512";
      plan::QuoteRequest qr;
      qr.layout = {8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
      qr.source_layout = qr.layout;
      qr.gpu_layers = 1;
      qr.gpu_experts_per_layer = 0;
      qr.rows_per_pass = 1024;
      qr.kv_full_precision_rows = 0;
      qr.committed_sessions = 1;
      qr.current_candidate_id = cur_id;
      qr.return_bytes = 50;

      // Direct quote-time L2 check under tc.free_pinned.
      test::ObservedMemoryTable tbl_direct = make_b6_table(tc.free_pinned);
      std::string qerr;
      const auto q_direct = tbl_direct.memory_needed(qr, &qerr);
      check(q_direct.has_value() == tc.expect_pass,
            std::string("Blocking 6 L2 quote (") + tc.name + "): " +
                (tc.expect_pass ? "passes" : "refuses") + " (" + qerr + ")");

      // Apply-time L2 check_plan + L4 apply_candidate under tc.free_pinned.
      test::ObservedMemoryTable tbl_apply = make_b6_table(tc.expect_pass ? tc.free_pinned : std::optional<uint64_t>(200));
      const auto q_apply = tbl_apply.memory_needed(qr, &qerr);
      check(q_apply.has_value(), std::string("Blocking 6 setup quote (") + tc.name + "): " + qerr);
      if (q_apply) {
        const auto& qc = q_apply->candidates[0];
        const auto need = qc.memory_to_reserve(nullptr);
        check(need.has_value() && !qc.new_pinned_weight_bytes.has_value() &&
                  need->pinned == (100 + tc.new_pins) && need->new_pinned == tc.new_pins,
              std::string("Blocking 6 (") + tc.name + "): incremental new_pinned matches delta");

        std::string cerr;
        plan::MemoryTable::AvailableMemory chk_snap;
        chk_snap.free_vram = 1000;
        chk_snap.free_vram_known = true;
        chk_snap.pinned_host_budget = tc.free_pinned;
        chk_snap.pageable_host_budget = 16ull << 30;
        const bool l2_check_ok = tbl_apply.mt.check_plan(
            qc.quote_version, qc.quote_id, /*barrier_held=*/true, chk_snap, &cerr, /*is_settle=*/false,
            /*return_fence_override=*/std::optional<uint64_t>(50), /*live_device_free=*/std::optional<uint64_t>(1000),
            /*live_pinned_free=*/tc.free_pinned, /*live_pageable_free=*/std::optional<uint64_t>(16ull << 30));
        if (tc.expect_pass || tc.free_pinned.has_value()) {
          check(l2_check_ok == tc.expect_pass,
                std::string("Blocking 6 L2 check_plan (") + tc.name + "): " +
                    (tc.expect_pass ? "passes" : "refuses") + " (" + cerr + ")");
        }

        bool moved = false;
        plan::ApplyBackend b;
        b.memory_table = &tbl_apply;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.move = [&moved] {
          moved = true;
          return 0;
        };
        b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = moved ? qc.quote_version + 1 : qc.quote_version;
          s.quote_id = qc.quote_id;
          s.candidate = candidate(moved ? qc.candidate_id : cur_id, 200);
          s.device_free = 1000;
          s.host_pinned_free = tc.free_pinned;
          s.host_pageable_free = 16ull << 30;
          s.committed_sessions = 1;
          return s;
        };
        plan::ApplyRequest req;
        req.current = candidate(cur_id, 200);
        req.desired = candidate(qc.candidate_id, 200);
        req.reservation.candidate_id = qc.candidate_id;
        req.reservation.quote_id = qc.quote_id;
        req.reservation.quote_version = qc.quote_version;
        req.reservation.device_bytes = need->device_admission;
        req.reservation.pinned_ram_bytes = need->pinned;
        req.reservation.pageable_ram_bytes = need->pageable;
        req.reservation.return_bytes = need->return_fence;
        req.reservation.committed_sessions = 1;
        req.reservation.valid = true;
        req.quote = qc;
        req.move_requested = true;
        req.quiescent = true;
        const plan::ApplyResult r = plan::apply_candidate(req, b);
        check((r.status == plan::ApplyStatus::applied) == tc.expect_pass && moved == tc.expect_pass,
              std::string("Blocking 6 L4 apply_candidate (") + tc.name + "): " +
                  (tc.expect_pass ? "applied" : "refused") + " (" + r.reason + ")");
      }
    }
  }

  {  // Outward -> return version handoff integration test:
    // CandidateSource::enumerate -> PlanTable::build -> pick_offload_plan ->
    // apply_candidate(outward, v0 -> v1) -> stale v0 return_quote rejected ->
    // prepare_return_apply_request (re-quotes on v1) -> settle_return (v1 -> v2) ->
    // lands back on exact end_candidate_id! Plus VRAM-drop refusal check.
    const std::string start_id = plan::format_candidate_id(
        1, 8, 2048, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
        std::nullopt, 128);
    const std::string target_id = plan::format_candidate_id(
        1, 4, 2048, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
        std::nullopt, 256);

    uint64_t live_free_vram = 6ull << 30;
    uint64_t live_res_ver = 1;
    uint64_t live_epoch = 1;  // MemoryTable starts at epoch 1; advances to 2 on live_res_ver bump!
    std::string live_cand_id = start_id;
    std::string live_quote_id = "initial_start_q";

    test::FakeSizingProvider be;
    be.resource_snapshot = [&]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      plan::MemoryTable::AvailableMemory m;
      m.free_vram = live_free_vram;
      m.pinned_host_budget = 16ull << 30;
      m.pageable_host_budget = 16ull << 30;
      m.total_host_budget = 32ull << 30;
      m.resource_version = live_res_ver;
      return m;
    };
    be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
      std::vector<plan::QuoteRequest> out;
      for (auto [e, w] : std::array<std::pair<int, int>, 2>{{{8, 128}, {4, 256}}}) {
        plan::QuoteRequest r;
        r.layout = layout;
        r.layout.strata_from = 0;
        r.gpu_layers = 1;
        r.gpu_experts_per_layer = e;
        r.rows_per_pass = w;
        r.order = interfaces::PrefillOrder::pass_by_pass;
        r.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
        r.kv_full_precision_rows = 0;
        r.committed_sessions = 1;
        out.push_back(r);
      }
      return out;
    };
    be.main_model_memory = [](const plan::QuoteRequest& r) -> std::optional<plan::MemoryTable::MainModelMemory> {
      plan::MemoryTable::MainModelMemory mm;
      mm.device_bytes = r.gpu_experts_per_layer >= 8 ? (8ull << 30) : (4ull << 30);
      return mm;
    };
    be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s{};
      s.device = 512ull << 20;
      s.device_positions = 2048;
      s.strata_from = 0;
      return s;
    };
    be.workspace_quote = [](const plan::QuoteRequest& r) -> std::optional<uint64_t> {
      return uint64_t(r.rows_per_pass) * (2ull << 20);  // 128 -> 256 MiB, 256 -> 512 MiB
    };
    be.move_bytes = [](const plan::QuoteRequest& r) {
      if (r.gpu_experts_per_layer == 4) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t(4ull << 30), uint64_t(0)};
      }
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t(0), uint64_t(1ull << 30)};
    };

    std::vector<plan::MemoryEntry> entries;
    for (int e = 0; e < 8; ++e) {
      plan::MemoryEntry en;
      en.layer = 0;
      en.expert = e;
      en.kind = plan::MemoryEntry::Kind::moe_expert;
      entries.push_back(en);
    }
    plan::MemorySizeCalculator shape;
    shape.moe_visits = 1;
    shape.topk = 2;
    shape.experts = 8;
    shape.expert_bytes = 1e6;
    test::ObservedMemoryTable mt(std::move(be), entries, shape);
    flyx_seq_layout layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};

    // Quote outward (start -> target) with explicit return fence (1.5 GiB) AND return (target -> start) on epoch v0=1.
    const uint64_t kFence = 1536ull << 20;
    plan::QuoteRequest req_out;
    req_out.layout = layout;
    req_out.layout.strata_from = 0;
    req_out.gpu_layers = 1;
    req_out.gpu_experts_per_layer = 4;
    req_out.rows_per_pass = 256;
    req_out.order = interfaces::PrefillOrder::pass_by_pass;
    req_out.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    req_out.kv_full_precision_rows = 0;
    req_out.committed_sessions = 1;
    req_out.current_candidate_id = start_id;
    req_out.source_layout = req_out.layout;
    req_out.return_bytes = kFence;

    plan::QuoteRequest req_ret;
    req_ret.layout = layout;
    req_ret.layout.strata_from = 0;
    req_ret.gpu_layers = 1;
    req_ret.gpu_experts_per_layer = 8;
    req_ret.rows_per_pass = 128;
    req_ret.order = interfaces::PrefillOrder::pass_by_pass;
    req_ret.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    req_ret.kv_full_precision_rows = 0;
    req_ret.committed_sessions = 1;
    req_ret.current_candidate_id = target_id;
    req_ret.source_layout = req_ret.layout;
    req_ret.return_bytes = kFence;

    std::string qerr;
    auto out_mn = mt.memory_needed(req_out, &qerr);
    auto ret_mn = mt.memory_needed(req_ret, &qerr);
    check(out_mn.has_value() && ret_mn.has_value(), "outward and return L2 bills quote at v0 (" + qerr + ")");
    if (out_mn && ret_mn) {
      const auto& out_q = out_mn->candidates.front();
      const auto& ret_q_v0 = ret_mn->candidates.front();
      live_epoch = out_q.quote_version;

      // Enumerate -> PlanTable::build -> pick_offload_plan to obtain PickedPlan with both QuoteRefs + return_quote_request.
      plan::BakedState bk;
      bk.residency = {plan::LayerResidency{true, 8, 2048}};
      bk.layer_static = {plan::LayerStatic{8, 2, 0.0}};
      bk.shared_row_buffers = 256;
      bk.start_candidate_id = start_id;
      bk.end_candidate_id = start_id;
      const plan::OffloadPlan p_tgt = plan::make_uniform_plan(1, true, 4, 256);
      const plan::OffloadPlan p_start = plan::make_uniform_plan(1, true, 8, 128);
      bk.cached_graph_plans = {p_tgt, p_start};
      bk.return_graph_plan = p_start;

      interfaces::LayerDims ld;
      ld.hidden = 64;
      plan::SpeedTable sp;
      sp.version = 1;
      std::string diag;
      for (int ctx = 0; ctx <= 256; ++ctx) {
        plan::MeasurementSeries ms;
        ms.varies = plan::MeasurementSeries::Varies::rows;
        ms.precision = FLYX_DT_BF16;
        ms.device = interfaces::WorkStage::Device::gpu;
        ms.kernel = "kh";
        ms.dims = ld;
        ms.cpu_threads = 1;
        ms.fixed_context_pos = ctx;
        for (int r : {1, 256}) {
          ms.points.push_back(plan::MeasurementSeries::Point{r, ctx, ctx, double(r) * 10.0, 0.1 * r, 0.1 * r, 4, 0});
        }
        check(plan::insert_measurement_series(sp, ms, &diag), "handoff gpu series inserts");
      }
      check(plan::record_residency_point(sp, plan::ResidencySeries::Direction::shrink, 1ull << 30, 1.0, 1.0, 4, &diag),
            "handoff shrink 1");
      check(plan::record_residency_point(sp, plan::ResidencySeries::Direction::shrink, 8ull << 30, 8.0, 8.0, 4, &diag),
            "handoff shrink 2");
      check(plan::record_residency_point(sp, plan::ResidencySeries::Direction::grow, 1ull << 30, 1.0, 1.0, 4, &diag),
            "handoff grow 1");
      check(plan::record_residency_point(sp, plan::ResidencySeries::Direction::grow, 8ull << 30, 8.0, 8.0, 4, &diag),
            "handoff grow 2");
      sp.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "gc", false};

      auto lfn = [ld](int, const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
        interfaces::LayerWork w;
        w.rows = in.shape.rows;
        w.context_pos = in.shape.context_pos;
        interfaces::WorkStage g;
        g.stage_id = "g";
        g.device = interfaces::WorkStage::Device::gpu;
        g.precision = FLYX_DT_BF16;
        g.kernel = "kh";
        g.flops = double(in.shape.rows) * 10.0;
        g.dims = ld;
        w.stages.push_back(g);
        return w;
      };
      plan::TimeSource ts(sp, plan::BatchKind::single);
      plan::PassPricer pricer(bk, sp, plan::BatchKind::single, lfn, 1);
      plan::MoveCost moves(ts);
      plan::PlanTrafficOverlay ov;
      ov.evict_bytes = out_q.download_bytes.value_or(0);
      ov.reload_bytes = out_q.upload_bytes.value_or(0);
      ov.return_evict_bytes = ret_q_v0.download_bytes;
      ov.return_reload_bytes = ret_q_v0.upload_bytes;
      ov.outward_quote = plan::QuoteRef{out_q.candidate_id, out_q.quote_id, out_q.quote_version};
      ov.return_quote = plan::QuoteRef{ret_q_v0.candidate_id, ret_q_v0.quote_id, ret_q_v0.quote_version};
      ov.return_quote_request = req_ret;
      ov.return_plan = p_start;
      ov.return_fence_bytes = kFence;
      auto ptbl = plan::PlanPrices::build(plan::PlanDomain{plan::BatchKind::single, 256, 256},
                                          std::vector<plan::OffloadPlan>{p_tgt},
                                          std::vector<plan::PlanTrafficOverlay>{ov},
                                          pricer, moves, plan::choose, &qerr, "handoff-e2e");
      check(ptbl.has_value() && ptbl->valid, "handoff PlanPrices builds (" + qerr + ")");
      if (ptbl) {
        plan::PickScratch sc;
        ptbl->init_scratch(sc);
        const auto picked = plan::pick_offload_plan(*ptbl, plan::make_single_key(256), sc);
        check(picked.plan && picked.outward_quote && picked.return_quote && picked.return_quote_request &&
                  picked.return_plan,
              "PickedPlan carries outward_quote, return_quote, return_quote_request, and return_plan");

        if (picked.outward_quote && picked.return_quote && picked.return_quote_request && picked.return_plan) {
          std::string pending_next_cand;
          std::string pending_next_qid;
          std::optional<uint64_t> live_host_pinned = 16ull << 30;
          plan::ApplyBackend ab;
          ab.memory_table = &mt;
          ab.verify_old = [] { return true; };
          ab.verify_new = [] { return true; };
          ab.barrier_held = [] { return true; };
          ab.move = [&]() {
            live_cand_id = pending_next_cand;
            live_quote_id = pending_next_qid;
            ++live_res_ver;
            ++live_epoch;
            return 0;
          };
          ab.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
            plan::ApplyBackend::Snapshot s;
            s.quote_version = live_epoch;
            s.quote_id = live_quote_id;
            s.candidate = candidate(live_cand_id, 4ull << 30);
            s.device_free = live_free_vram;
            s.resource_version = live_res_ver;
            s.host_pinned_free = live_host_pinned;
            s.host_pageable_free = 16ull << 30;
            return s;
          };

          // Step 1: Outward apply_candidate (v0 -> v1), landing on target_id with return fenced.
          const auto out_need = out_q.memory_to_reserve();
          plan::ApplyRequest apply_out;
          apply_out.current = candidate(start_id, 8ull << 30);
          apply_out.desired = candidate(out_q.candidate_id, out_need->device_admission);
          apply_out.reservation.candidate_id = out_q.candidate_id;
          apply_out.reservation.quote_id = out_q.quote_id;
          apply_out.reservation.quote_version = out_q.quote_version;
          apply_out.reservation.device_bytes = out_need->device_admission;
          apply_out.reservation.pinned_ram_bytes = out_need->pinned;
          apply_out.reservation.pageable_ram_bytes = out_need->pageable;
          apply_out.reservation.return_bytes = kFence;
          apply_out.reservation.committed_sessions = 1;
          apply_out.reservation.valid = true;
          apply_out.quote = out_q;
          apply_out.move_requested = true;
          apply_out.quiescent = true;
          pending_next_cand = target_id;
          pending_next_qid = out_q.quote_id;

          const plan::ApplyResult res_out = plan::apply_candidate(apply_out, ab);
          check(res_out.status == plan::ApplyStatus::applied && res_out.active.candidate_id == target_id &&
                    res_out.published_quote_version == out_q.quote_version + 1,
                "outward apply_candidate succeeds (v0 -> v1) and lands on target_id (" + res_out.reason + ")");

          // Step 2: Directly feeding stale pre-apply v0 return_quote MUST be rejected as stale!
          const auto ret_need_v0 = ret_q_v0.memory_to_reserve();
          plan::ApplyRequest stale_ret;
          stale_ret.current = res_out.active;
          stale_ret.desired = candidate(ret_q_v0.candidate_id, ret_need_v0->device_admission);
          stale_ret.reservation.candidate_id = ret_q_v0.candidate_id;
          stale_ret.reservation.quote_id = ret_q_v0.quote_id;
          stale_ret.reservation.quote_version = ret_q_v0.quote_version;  // stale v0!
          stale_ret.reservation.device_bytes = ret_need_v0->device_admission;
          stale_ret.reservation.pinned_ram_bytes = ret_need_v0->pinned;
          stale_ret.reservation.pageable_ram_bytes = ret_need_v0->pageable;
          stale_ret.reservation.return_bytes = kFence;
          stale_ret.reservation.committed_sessions = 1;
          stale_ret.reservation.valid = true;
          stale_ret.quote = ret_q_v0;
          stale_ret.quiescent = true;
          const plan::ApplyResult res_stale = plan::settle_return(stale_ret, ab);
          check(res_stale.status == plan::ApplyStatus::rejected &&
                    res_stale.reason.find("stale quote epoch") != std::string::npos,
                "directly submitting pre-apply v0 return_quote on v1 is rejected as stale");

          // Step 3: Post-outward VRAM below return_peak (< 1 GiB reload + 256 MiB ws = 1280 MiB)
          // MUST be refused by BOTH prepare_return_apply_request AND settle_return!
          const uint64_t saved_vram = live_free_vram;
          const uint64_t kReturnPeak = (1ull << 30) + (256ull << 20);  // 1280 MiB
          live_free_vram = kReturnPeak - (1ull << 20);  // 1279 MiB < return_peak
          plan::ReturnHandoffInput hi;
          hi.outward_result = res_out;
          hi.planned_return_quote = *picked.return_quote;
          hi.return_quote_request = *picked.return_quote_request;
          hi.return_plan = *picked.return_plan;
          hi.return_fence_bytes = picked.return_fence_bytes;
          hi.quiescent = true;
          const auto bad_prep = plan::prepare_return_apply_request(hi, ab);
          check(!bad_prep.ok && !bad_prep.reason.empty(),
                "prepare_return_apply_request refuses cleanly when VRAM < return_peak");
          // Also verify settle_return refuses a freshly quoted return bill under that same < return_peak VRAM.
          {
            plan::QuoteRequest direct_ret = *picked.return_quote_request;
            direct_ret.pre_open = false;
            direct_ret.current_candidate_id = target_id;
            direct_ret.return_bytes = kFence;
            std::string dq_err;
            const auto dq_mn = mt.memory_needed(direct_ret, &dq_err);
            check(dq_mn.has_value() && !dq_mn->candidates.empty(), "direct tight-fail return bill quotes");
            if (dq_mn && !dq_mn->candidates.empty()) {
              const auto& dq = dq_mn->candidates.front();
              const auto dneed = dq.memory_to_reserve();
              live_epoch = dq.quote_version;
              plan::ApplyRequest direct_req;
              direct_req.current = res_out.active;
              direct_req.desired = candidate(dq.candidate_id, dneed->device_admission);
              direct_req.reservation.candidate_id = dq.candidate_id;
              direct_req.reservation.quote_id = dq.quote_id;
              direct_req.reservation.quote_version = dq.quote_version;
              direct_req.reservation.device_bytes = dneed->device_admission;
              direct_req.reservation.pinned_ram_bytes = dneed->pinned;
              direct_req.reservation.pageable_ram_bytes = dneed->pageable;
              direct_req.reservation.return_bytes = kFence;
              direct_req.reservation.committed_sessions = 1;
              direct_req.reservation.valid = true;
              direct_req.quote = dq;
              direct_req.move_requested = true;
              direct_req.quiescent = true;
              const plan::ApplyResult direct_res = plan::settle_return(direct_req, ab);
              check(direct_res.status == plan::ApplyStatus::rejected,
                    "settle_return also refuses when VRAM < return_peak (" + direct_res.reason + ")");
            }
          }

          // Step 4: Tight post-outward VRAM = 2 GiB (>= return_peak 1280 MiB, STRICTLY < return_peak + kFence 2816 MiB).
          // Outward apply already fenced return space, so prepare_return_apply_request MUST NOT double-count
          // return_fence_bytes: BOTH prepare_return_apply_request AND settle_return MUST succeed and land on start_id!
          live_free_vram = 2ull << 30;  // 2 GiB: >= 1.25 GiB return_peak, < 2.75 GiB (return_peak + fence)
          check(live_free_vram >= kReturnPeak && live_free_vram < kReturnPeak + kFence,
                "tight-VRAM probe sits strictly between return_peak and return_peak + return_fence");
          ++live_res_ver;
          // Align live_epoch with MemoryTable's next epoch advance on the updated 2 GiB snapshot.
          live_epoch = 4;
          hi.outward_result.published_quote_version = 4;

          // Backlog (a): prepare_return_apply_request matches settle_return's incremental
          // pinned rule — with new_pinned == 0 on return, host_pinned_free may be unknown!
          live_host_pinned = std::nullopt;
          const auto prep_no_pin = plan::prepare_return_apply_request(hi, ab);
          check(prep_no_pin.ok && prep_no_pin.quote.candidate_id == start_id,
                "prepare_return_apply_request accepts unknown host_pinned_free when new_pinned == 0 (" +
                    prep_no_pin.reason + ")");

          live_host_pinned = 16ull << 30;
          ++live_epoch;
          hi.outward_result.published_quote_version = live_epoch;
          const auto prep = plan::prepare_return_apply_request(hi, ab);
          check(prep.ok && prep.quote.candidate_id == start_id && prep.quote.quote_version == live_epoch,
                "prepare_return_apply_request succeeds at tight 2 GiB VRAM without double-counting fence (" +
                    prep.reason + ")");
          if (prep.ok) {
            pending_next_cand = start_id;
            pending_next_qid = prep.quote.quote_id;
            const plan::ApplyResult res_back = plan::settle_return(prep.request, ab);
            check(res_back.status == plan::ApplyStatus::applied && res_back.active.candidate_id == start_id &&
                      res_back.published_quote_version == live_epoch && !res_back.return_reserved,
                  "settle_return succeeds at tight 2 GiB VRAM and lands back on exact end_candidate_id (" +
                      res_back.reason + ")");
          }
          live_free_vram = saved_vram;
        }
      }
    }
  }

  // PR4 Blocking 1 regression probes: final live snapshot (`confirm`) enforces quote-derived peak, fence,
  // unknown-VRAM, committed_sessions, and post-open incremental bill BEFORE any move callback fires.
  {
    const uint64_t gib = 1ull << 30;
    const uint64_t adm_11g = 11ull * gib;
    const uint64_t fence_1g = 1ull * gib;
    auto build_pre_open_table = [&](uint64_t session_dev_bytes) {
      test::FakeSizingProvider be;
      be.main_model_memory = [adm_11g, session_dev_bytes](const plan::QuoteRequest&) {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = adm_11g - session_dev_bytes;
        return m;
      };
      be.seq_size = [session_dev_bytes](const plan::QuoteRequest&) {
        flyx_seq_size s{};
        s.device = session_dev_bytes;
        s.device_positions = 2048;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      plan::MemoryEntry w;
      w.layer = 0;
      w.kind = plan::MemoryEntry::Kind::whole_layer;
      w.bytes = 1;
      return std::make_shared<test::ObservedMemoryTable>(std::move(be), std::vector<plan::MemoryEntry>{w});
    };

    plan::MemoryTable::AvailableMemory snap16;
    snap16.free_vram = 16ull * gib;
    snap16.pinned_host_budget = 16ull * gib;
    snap16.pageable_host_budget = 16ull * gib;
    snap16.total_host_budget = 32ull * gib;
    auto tbl_pre = build_pre_open_table(1ull * gib);

    plan::QuoteRequest r_pre;
    r_pre.pre_open = true;
    r_pre.gpu_layers = 1;
    r_pre.gpu_experts_per_layer = 0;
    r_pre.rows_per_pass = 1024;
    r_pre.committed_sessions = 1;
    r_pre.return_bytes = fence_1g;
    r_pre.layout.max_ctx = 8192;
    r_pre.layout.device_positions = 2048;
    r_pre.layout.strata_from = 0;
    std::string pre_err;
    const auto q_pre = tbl_pre->memory_needed(r_pre, snap16, &pre_err);
    check(q_pre.has_value() && !q_pre->candidates.empty(),
          "Blocking 1 setup: pre-open 11G+1G quotes cleanly (" + pre_err + ")");
    if (q_pre && !q_pre->candidates.empty()) {
      const auto& qc = q_pre->candidates[0];
      const auto need = qc.memory_to_reserve();
      check(need.has_value() && need->device_admission == adm_11g && need->return_fence == fence_1g,
            "Blocking 1 setup: 11 GiB admission + 1 GiB return fence");

      struct ProbeCase {
        const char* name;
        std::optional<uint64_t> confirm_free;
        int confirm_sessions;
      };
      const ProbeCase probes[] = {
          {"confirmed VRAM unknown before move -> 0 moves", std::nullopt, 1},
          {"confirmed 11.5 GiB for 11 GiB + 1 GiB fence -> 0 moves", 11ull * gib + (512ull << 20), 1},
          {"confirmed committed_sessions changed 1 -> 4 -> 0 moves", 16ull * gib, 4},
      };
      for (const auto& p : probes) {
        int calls = 0;
        int move_count = 0;
        plan::ApplyBackend b;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.memory_table = tbl_pre->get();
        b.move = [&move_count] {
          ++move_count;
          return 0;
        };
        b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
          ++calls;
          plan::ApplyBackend::Snapshot s;
          s.quote_version = qc.quote_version;
          s.quote_id = qc.quote_id;
          s.candidate = plan::ChosenCandidate{};
          s.device_free = (calls == 1) ? std::optional<uint64_t>(16ull * gib) : p.confirm_free;
          s.host_pinned_free = 16ull * gib;
          s.host_pageable_free = 16ull * gib;
          s.committed_sessions = (calls == 1) ? 1 : p.confirm_sessions;
          return s;
        };
        plan::ApplyRequest req;
        req.desired = candidate(qc.candidate_id, adm_11g);
        req.reservation.valid = true;
        req.reservation.pre_open = true;
        req.reservation.quote_version = qc.quote_version;
        req.reservation.quote_id = qc.quote_id;
        req.reservation.candidate_id = qc.candidate_id;
        req.reservation.full_context_tokens = qc.max_ctx;
        req.reservation.full_context_bytes = need->quoted_context_bytes;
        req.reservation.device_bytes = need->device_admission;
        req.reservation.return_bytes = fence_1g;
        req.reservation.committed_sessions = 1;
        req.quote = qc;
        req.move_requested = true;
        req.quiescent = true;
        const plan::ApplyResult r = plan::apply_candidate(req, b);
        check(r.status == plan::ApplyStatus::rejected && move_count == 0,
              std::string("Blocking 1 probe (") + p.name + "): reason=" + r.reason);
      }
    }

    // Post-open move: confirm checks incremental bill (upload + new_workspace + session_growth + fence),
    // never total loaded device_bytes.
    const uint64_t mib = 1ull << 20;
    const uint64_t upload_256 = 256ull * mib;
    const uint64_t ws_256 = 256ull * mib;
    const uint64_t growth_256 = 256ull * mib;
    const uint64_t fence_512 = 512ull * mib;  // incremental peak = 1.25 GiB while total device_bytes = 12 GiB
    plan::MemoryTable::AvailableMemory snap_post;
    snap_post.free_vram = 2ull * gib;
    snap_post.pinned_host_budget = 16ull * gib;
    snap_post.pageable_host_budget = 16ull * gib;
    snap_post.total_host_budget = 32ull * gib;
    test::FakeSizingProvider be_post;
    be_post.main_model_memory = [&](const plan::QuoteRequest& qr) {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = (qr.gpu_layers == 1) ? (12ull * gib - ws_256 - 256ull * mib) : (11ull * gib);
      return m;
    };
    be_post.seq_size = [&](const plan::QuoteRequest& qr) {
      flyx_seq_size s{};
      s.device = (qr.gpu_layers == 1) ? growth_256 : 0;
      s.device_positions = 2048;
      return s;
    };
    be_post.workspace_quote = [&](const plan::QuoteRequest&) -> std::optional<uint64_t> { return ws_256; };
    be_post.move_bytes = [&](const plan::QuoteRequest&) {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, upload_256};
    };
    plan::MemoryEntry wp;
    wp.layer = 0;
    wp.kind = plan::MemoryEntry::Kind::whole_layer;
    wp.bytes = 1;
    test::ObservedMemoryTable tbl_post(std::move(be_post), {wp});
    const std::string cur_id = "L0/E0/D2048/H0/S0/R1024";
    plan::QuoteRequest r_post;
    r_post.gpu_layers = 1;
    r_post.gpu_experts_per_layer = 0;
    r_post.rows_per_pass = 1024;
    r_post.committed_sessions = 1;
    r_post.current_candidate_id = cur_id;
    r_post.source_layout = r_post.layout;
    r_post.return_bytes = fence_512;
    r_post.layout.max_ctx = 8192;
    r_post.layout.device_positions = 2048;
    r_post.layout.strata_from = 0;
    std::string post_err;
    const auto q_post = tbl_post.memory_needed(r_post, snap_post, &post_err);
    check(q_post.has_value() && !q_post->candidates.empty(),
          "Blocking 1 post-open setup quotes cleanly (" + post_err + ")");
    if (q_post && !q_post->candidates.empty()) {
      const auto& qc = q_post->candidates[0];
      const auto need = qc.memory_to_reserve();
      check(need.has_value(), "Blocking 1 post-open memory_to_reserve valid");
      const auto run_post_probe = [&](uint64_t confirm_free_bytes) {
        int calls = 0;
        int move_count = 0;
        plan::ApplyBackend b;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.memory_table = &tbl_post;
        b.move = [&move_count] {
          ++move_count;
          return 0;
        };
        b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
          ++calls;
          plan::ApplyBackend::Snapshot s;
          s.quote_version = move_count > 0 ? qc.quote_version + 1 : qc.quote_version;
          s.quote_id = qc.quote_id;
          s.candidate = move_count > 0 ? candidate(qc.candidate_id, qc.device_bytes)
                                       : candidate(cur_id, 11ull * gib);
          s.device_free = (calls == 1) ? 2ull * gib : confirm_free_bytes;
          s.host_pinned_free = 16ull * gib;
          s.host_pageable_free = 16ull * gib;
          return s;
        };
        plan::ApplyRequest req;
        req.current = candidate(cur_id, 11ull * gib);
        req.desired = candidate(qc.candidate_id, qc.device_bytes);
        req.reservation = reservation_for(qc.candidate_id, need->device_admission, qc.quote_version, cur_id);
        req.reservation.quote_id = qc.quote_id;
        req.reservation.return_bytes = fence_512;
        req.quote = qc;
        req.move_requested = true;
        req.quiescent = true;
        return std::pair<plan::ApplyResult, int>(plan::apply_candidate(req, b), move_count);
      };
      const auto [res_fail, moves_fail] = run_post_probe(1024ull * mib);  // < 1.25 GiB incremental peak
      check(res_fail.status == plan::ApplyStatus::rejected && moves_fail == 0,
            "Blocking 1 post-open confirm 1.0 GiB < 1.25 GiB incremental peak refuses (0 moves)");
      const auto [res_ok, moves_ok] = run_post_probe(1536ull * mib);  // > 1.25 GiB peak, < 12 GiB total
      check(res_ok.status == plan::ApplyStatus::applied && moves_ok == 1,
            "Blocking 1 post-open confirm 1.5 GiB >= 1.25 GiB incremental peak succeeds despite 12 GiB total (" +
                res_ok.reason + ")");
    }
  }

  // PR4 Fix Round 2 Blocking 1 regression probes:
  // (A) Real combined host budget (never copied from free pinned RAM):
  //     0 new pins, 2 GiB pageable demand, 4 GiB free pageable + 4 GiB free combined host room,
  //     0 free pinned room -> MUST APPLY cleanly! Combined host shortfall on confirm -> MUST REFUSE!
  // (B) Post-open incremental pinned debit (not full already-held pinned reservation):
  //     100 already-pinned bytes, 50 free pinned room -> 0 new pins MUST APPLY; 60 new pins MUST REFUSE!
  {
    const uint64_t gib = 1ull << 30;
    const uint64_t pageable_2g = 2ull * gib;
    const uint64_t room_4g = 4ull * gib;

    // Probe 1A: 0 new pins, 2 GiB pageable demand, 4 GiB free pageable & combined host room, 0 free pinned room.
    test::FakeSizingProvider be_pageable;
    be_pageable.main_model_memory = [pageable_2g](const plan::QuoteRequest&) {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = 512ull << 20;
      m.pinned_ram_bytes = 0;
      m.pageable_ram_bytes = pageable_2g;
      using Traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic;
      using Phase = plan::MemoryNeeded::CandidateQuote::Phase;
      using BytesPer = plan::MemoryNeeded::CandidateQuote::BytesPer;
      using CountedBy = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
      m.main_model_non_expert_prefill_pcie_traffic =
          Traffic{pageable_2g, Phase::prefill, BytesPer::pass, CountedBy::backend_formula, ""};
      m.main_model_non_expert_decode_pcie_traffic =
          Traffic{pageable_2g, Phase::decode, BytesPer::round, CountedBy::backend_formula, ""};
      return m;
    };
    be_pageable.seq_size = [](const plan::QuoteRequest&) {
      flyx_seq_size s{};
      s.device = 128ull << 20;
      s.device_positions = 2048;
      return s;
    };
    be_pageable.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
    be_pageable.move_bytes = [](const plan::QuoteRequest&) {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
    };
    plan::MemoryEntry we;
    we.layer = 0;
    we.kind = plan::MemoryEntry::Kind::whole_layer;
    we.bytes = 1;
    test::ObservedMemoryTable tbl_pageable(std::move(be_pageable), {we});
    plan::MemoryTable::AvailableMemory snap_pageable;
    snap_pageable.free_vram = 16ull * gib;
    snap_pageable.pinned_host_budget = 0;  // 0 free pinned room!
    snap_pageable.pageable_host_budget = room_4g;
    snap_pageable.total_host_budget = room_4g;
    plan::QuoteRequest qr_p;
    qr_p.pre_open = true;
    qr_p.gpu_layers = 1;
    qr_p.rows_per_pass = 1024;
    qr_p.committed_sessions = 1;
    qr_p.return_bytes = 64ull << 20;
    qr_p.layout.max_ctx = 8192;
    qr_p.layout.device_positions = 2048;
    std::string p_err;
    const auto q_p = tbl_pageable.memory_needed(qr_p, snap_pageable, &p_err);
    check(q_p.has_value() && !q_p->candidates.empty(),
          "Round 2 Blocking 1A: 0 pins + 2 GiB pageable with 0 pinned free quotes (" + p_err + ")");
    if (q_p && !q_p->candidates.empty()) {
      const auto& qc = q_p->candidates[0];
      const auto need = qc.memory_to_reserve();
      check(need.has_value() && need->pinned == 0 && need->pageable == pageable_2g,
            "Round 2 Blocking 1A: quote reserves 0 pinned, 2 GiB pageable");
      auto run_1a = [&](std::optional<uint64_t> before_total, std::optional<uint64_t> confirm_total) {
        int calls = 0;
        int moves = 0;
        plan::ApplyBackend b;
        b.verify_old = [] { return true; };
        b.verify_new = [] { return true; };
        b.barrier_held = [] { return true; };
        b.memory_table = &tbl_pageable;
        b.move = [&moves] {
          ++moves;
          return 0;
        };
        b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
          ++calls;
          plan::ApplyBackend::Snapshot s;
          s.quote_version = moves > 0 ? qc.quote_version + 1 : qc.quote_version;
          s.quote_id = qc.quote_id;
          s.candidate = moves > 0 ? candidate(qc.candidate_id, qc.device_bytes) : plan::ChosenCandidate{};
          s.device_free = 16ull * gib;
          s.host_pinned_free = 0;          // 0 free pinned RAM!
          s.host_pageable_free = room_4g;  // 4 GiB free pageable room!
          s.host_total_free = (calls == 1) ? before_total : confirm_total;
          s.committed_sessions = 1;
          return s;
        };
        plan::ApplyRequest req;
        req.desired = candidate(qc.candidate_id, need->device_admission);
        req.reservation.valid = true;
        req.reservation.pre_open = true;
        req.reservation.quote_version = qc.quote_version;
        req.reservation.quote_id = qc.quote_id;
        req.reservation.candidate_id = qc.candidate_id;
        req.reservation.full_context_tokens = qc.max_ctx;
        req.reservation.full_context_bytes = need->quoted_context_bytes;
        req.reservation.device_bytes = need->device_admission;
        req.reservation.pinned_ram_bytes = 0;
        req.reservation.pageable_ram_bytes = pageable_2g;
        req.reservation.return_bytes = need->return_fence;
        req.reservation.committed_sessions = 1;
        req.quote = qc;
        req.move_requested = true;
        req.quiescent = true;
        return std::pair<plan::ApplyResult, int>(plan::apply_candidate(req, b), moves);
      };
      const auto [r_ok, m_ok] = run_1a(room_4g, room_4g);
      check(r_ok.status == plan::ApplyStatus::applied && m_ok == 1,
            "Round 2 Blocking 1A: 0 new pins + 2 GiB pageable + 4 GiB combined room + 0 pinned free APPLIES (" +
                r_ok.reason + ")");
      check(r_ok.published_host_free.has_value() && *r_ok.published_host_free == room_4g,
            "Round 2 Blocking 1A: publishes real combined host free budget");
      const auto [r_confirm_short, m_confirm_short] = run_1a(room_4g, 1ull * gib);
      check(r_confirm_short.status == plan::ApplyStatus::rejected && m_confirm_short == 0,
            "Round 2 Blocking 1A: combined host drop to 1 GiB on confirm refuses (0 moves)");
      const auto [r_confirm_unknown, m_confirm_unknown] = run_1a(room_4g, std::nullopt);
      check(r_confirm_unknown.status == plan::ApplyStatus::rejected && m_confirm_unknown == 0,
            "Round 2 Blocking 1A: combined host becoming unknown on confirm refuses (0 moves)");
    }

    // Probe 1B: Post-open move with 100 already-pinned bytes, 50 free pinned room:
    //   0 new pins (total 100) -> MUST APPLY cleanly!
    //   60 new pins (total 160) -> MUST REFUSE (0 moves)!
    const std::string prior_pin_id = "L1/E0/D2048/H0/S0/R512";
    auto run_1b = [&](uint64_t new_pins, uint64_t before_pinned_free, uint64_t confirm_pinned_free) {
      test::FakeSizingProvider be_pin;
      be_pin.main_model_memory = [new_pins](const plan::QuoteRequest& qr) {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 500;
        // Prior (R512) holds 100 pinned bytes; target (R1024) holds 100 + new_pins.
        m.pinned_ram_bytes = (qr.rows_per_pass == 512) ? 100ull : (100ull + new_pins);
        m.pageable_ram_bytes = 0;
        using Traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic;
        using Phase = plan::MemoryNeeded::CandidateQuote::Phase;
        using BytesPer = plan::MemoryNeeded::CandidateQuote::BytesPer;
        using CountedBy = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
        m.main_model_non_expert_prefill_pcie_traffic =
            Traffic{m.pinned_ram_bytes, Phase::prefill, BytesPer::pass, CountedBy::backend_formula, ""};
        m.main_model_non_expert_decode_pcie_traffic =
            Traffic{m.pinned_ram_bytes, Phase::decode, BytesPer::round, CountedBy::backend_formula, ""};
        return m;
      };
      be_pin.seq_size = [](const plan::QuoteRequest&) {
        flyx_seq_size s{};
        s.device = 100;
        s.device_positions = 2048;
        return s;
      };
      be_pin.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be_pin.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      test::ObservedMemoryTable tbl_pin(std::move(be_pin), {we});
      plan::MemoryTable::AvailableMemory snap_pin;
      snap_pin.free_vram = 10000;
      snap_pin.pinned_host_budget = 10000;  // quote cleanly; live pinned room is checked at before & confirm in L4!
      snap_pin.pageable_host_budget = 10000;
      snap_pin.total_host_budget = 10000;
      plan::QuoteRequest qr_pin;
      qr_pin.gpu_layers = 1;
      qr_pin.rows_per_pass = 1024;
      qr_pin.committed_sessions = 1;
      qr_pin.current_candidate_id = prior_pin_id;
      qr_pin.source_layout = qr_pin.layout;
      qr_pin.return_bytes = 20;
      qr_pin.layout.max_ctx = 8192;
      qr_pin.layout.device_positions = 2048;
      const auto q_pin = tbl_pin.memory_needed(qr_pin, snap_pin, nullptr);
      check(q_pin.has_value() && !q_pin->candidates.empty(), "Round 2 Blocking 1B setup quotes");
      if (!q_pin || q_pin->candidates.empty()) return std::pair<plan::ApplyResult, int>{plan::ApplyResult{}, 0};
      const auto& qc = q_pin->candidates[0];
      const auto need = qc.memory_to_reserve();
      check(need.has_value() && need->prior_pinned == 100 && need->pinned == 100 + new_pins &&
                need->new_pinned_bytes == new_pins,
            "Round 2 Blocking 1B: memory_to_reserve tracks prior_pinned=100 and incremental new_pinned_bytes");
      int calls = 0;
      int moves = 0;
      plan::ApplyBackend b;
      b.verify_old = [] { return true; };
      b.verify_new = [] { return true; };
      b.barrier_held = [] { return true; };
      b.memory_table = &tbl_pin;
      b.move = [&moves] {
        ++moves;
        return 0;
      };
      b.snapshot = [&]() -> std::optional<plan::ApplyBackend::Snapshot> {
        ++calls;
        plan::ApplyBackend::Snapshot s;
        s.quote_version = moves > 0 ? qc.quote_version + 1 : qc.quote_version;
        s.quote_id = qc.quote_id;
        s.candidate = moves > 0 ? candidate(qc.candidate_id, qc.device_bytes) : candidate(prior_pin_id, 600);
        s.device_free = 10000;
        s.host_pinned_free = (calls == 1) ? before_pinned_free : confirm_pinned_free;
        s.host_pageable_free = 10000;
        s.host_total_free = 10000;
        return s;
      };
      plan::ApplyRequest req;
      req.current = candidate(prior_pin_id, 600);
      req.desired = candidate(qc.candidate_id, qc.device_bytes);
      req.reservation = reservation_for(qc.candidate_id, need->device_admission, qc.quote_version, prior_pin_id);
      req.reservation.quote_id = qc.quote_id;
      req.reservation.pinned_ram_bytes = need->pinned;
      req.reservation.pageable_ram_bytes = need->pageable;
      req.reservation.return_bytes = 20;
      req.quote = qc;
      req.move_requested = true;
      req.quiescent = true;
      return std::pair<plan::ApplyResult, int>(plan::apply_candidate(req, b), moves);
    };
    const auto [r_zero_new, m_zero_new] = run_1b(/*new_pins=*/0, /*before=*/50, /*confirm=*/50);
    check(r_zero_new.status == plan::ApplyStatus::applied && m_zero_new == 1,
          "Round 2 Blocking 1B: 100 already-pinned + 0 new pins + 50 free pinned APPLIES cleanly (" +
              r_zero_new.reason + ")");
    const auto [r_sixty_new, m_sixty_new] = run_1b(/*new_pins=*/60, /*before=*/50, /*confirm=*/50);
    check(r_sixty_new.status == plan::ApplyStatus::rejected && m_sixty_new == 0,
          "Round 2 Blocking 1B: 100 already-pinned + 60 new pins + 50 free pinned REFUSES (0 moves)");
    const auto [r_confirm_drop, m_confirm_drop] = run_1b(/*new_pins=*/60, /*before=*/80, /*confirm=*/50);
    check(r_confirm_drop.status == plan::ApplyStatus::rejected && m_confirm_drop == 0,
          "Round 2 Blocking 1B: 60 new pins passes before(80) but REFUSES on confirm(50) (0 moves)");
  }

  {  // Zero default behavior change.
    check(!plan::use_new_planner(), "default path: FLYX_USE_NEW_PLANNER off, entry not entered");
  }

  {  // The final headroom read changes after initial fresh sizing.
    constexpr uint64_t mib = 1ull << 20;
    test::FakeSizingProvider provider;
    provider.main_model_memory = [](const plan::QuoteRequest&) {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = 512 * mib;
      return m;
    };
    provider.seq_size = [](const plan::QuoteRequest& request) {
      flyx_seq_size s{};
      s.device = 64 * mib;
      s.device_positions = request.layout.device_positions;
      return s;
    };
    provider.workspace_quote = [](const plan::QuoteRequest&) { return std::optional<uint64_t>(16 * mib); };
    provider.move_bytes = [](const plan::QuoteRequest&) {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0, 0};
    };
    plan::MemoryEntry layer;
    layer.layer = 0;
    layer.kind = plan::MemoryEntry::Kind::whole_layer;
    layer.bytes = 512 * mib;
    constexpr uint64_t host_room = 16ull << 30;
    auto room = avail_snap(768 * mib, host_room, host_room);
    plan::QuoteRequest request;
    request.gpu_layers = 1;
    request.rows_per_pass = 64;
    request.pre_open = true;
    request.return_bytes = mib;
    request.committed_sessions = 1;
    request.layout.max_ctx = 128;
    request.layout.device_positions = 128;
    for (bool drift_again : {false, true}) {
      test::ObservedMemoryTable table(provider, {layer});
      const auto quoted = table.memory_needed(request, room);
      check(quoted.has_value(), "B6: issue load quote at 768 MiB free and 16 MiB workspace");
      if (!quoted) continue;
      const auto& q = quoted->candidates.front();
      const auto need = q.memory_to_reserve();
      plan::ApplyRequest req;
      req.desired = candidate(q.candidate_id, q.device_bytes);
      req.quote = q;
      req.quiescent = req.move_requested = true;
      auto& reserve = req.reservation;
      reserve = reservation_for(q.candidate_id, need->device_admission, q.quote_version);
      reserve.quote_id = q.quote_id;
      reserve.pre_open = true;
      reserve.committed_sessions = 1;
      reserve.full_context_tokens = q.max_ctx;
      reserve.full_context_bytes = need->quoted_context_bytes;
      reserve.return_bytes = mib;
      int snapshots = 0, moves = 0;
      std::vector<uint64_t> sized_at;
      plan::ApplyBackend b;
      b.memory_table = &table;
      b.barrier_held = b.verify_old = b.verify_new = [] { return true; };
      b.move = [&] { ++moves; return FLYX_ERR_OOM; };
      b.snapshot = [&] {
        ++snapshots;
        plan::ApplyBackend::Snapshot s;
        s.quote_version = q.quote_version;
        s.committed_sessions = 1;
        s.device_free = (snapshots == 1 ? 768 : (drift_again && snapshots > 2 ? 672 : 704)) * mib;
        s.device_free_before_reserve = s.device_free;
        s.device_total = 1536 * mib;
        s.host_pinned_free = *room.pinned_host_budget;
        s.host_pageable_free = s.host_total_free = host_room - 4096 * snapshots;
        return s;
      };
      b.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs& inputs) {
        sized_at.push_back(*inputs.device_free);
        auto observed = test::observe_candidate(provider, qr, table.entries(), {});
        if (inputs.device_free == 704 * mib) observed.workspace_quote = 640 * mib;
        return observed;
      };
      const auto result = plan::apply_candidate(req, b);
      check(result.status == plan::ApplyStatus::rejected && moves == 0 && snapshots == 3 &&
                sized_at == std::vector<uint64_t>{768 * mib, 704 * mib} &&
                result.reason.find(drift_again ? "changed during final sizing" : "live bill state changed") !=
                    std::string::npos,
            "B6: finalize fresh sizing at 704 MiB and refuse before opening (" + result.reason + ")");
    }

    // The CPU bill has no live sizing inputs. Host RAM changes on every read, including the final confirmation.
    provider.main_model_memory = [](const plan::QuoteRequest&) {
      using Quote = plan::MemoryNeeded::CandidateQuote;
      plan::MemoryTable::MainModelMemory m;
      m.pageable_ram_bytes = mib;
      m.main_model_non_expert_prefill_pcie_traffic = Quote::PcieTraffic::not_applicable(Quote::Phase::prefill);
      m.main_model_non_expert_decode_pcie_traffic = Quote::PcieTraffic::not_applicable(Quote::Phase::decode);
      return m;
    };
    provider.seq_size = [](const plan::QuoteRequest& request) {
      flyx_seq_size s{};
      s.host = 64 * mib;
      s.device_positions = request.layout.device_positions;
      return s;
    };
    provider.workspace_quote = [](const plan::QuoteRequest&) { return std::optional<uint64_t>(0); };
    request.gpu_layers = 0;
    request.pre_open = false;
    request.return_bytes.reset();
    request.layout.device_positions = 0;
    layer.location = plan::MemoryLocation::pageable_ram;
    layer.bytes = mib;
    room = avail_snap(0, host_room, host_room);
    room.total_host_budget = host_room;
    for (bool host_shortfall : {false, true}) {
      test::ObservedMemoryTable table(provider, {layer});
      std::string reason;
      const auto quoted = table.memory_needed(request, room, &reason);
      check(quoted.has_value(), "B6: issue CPU load quote with 16 GiB free host memory (" + reason + ")");
      if (!quoted) continue;
      const auto& q = quoted->candidates.front();
      const auto need = q.memory_to_reserve();
      plan::ApplyRequest req;
      req.desired = candidate(q.candidate_id, q.device_bytes);
      req.quote = q;
      req.quiescent = req.move_requested = true;
      req.reservation = reservation_for(q.candidate_id, need->device_admission, q.quote_version);
      req.reservation.quote_id = q.quote_id;
      req.reservation.pinned_ram_bytes = need->pinned;
      req.reservation.pageable_ram_bytes = need->pageable;
      req.reservation.return_bytes = need->return_fence;
      int snapshots = 0, moves = 0, sizing_calls = 0;
      plan::ApplyBackend b;
      b.memory_table = &table;
      b.barrier_held = b.verify_old = b.verify_new = [] { return true; };
      b.move = [&] { ++moves; return 0; };
      b.snapshot = [&] {
        ++snapshots;
        plan::ApplyBackend::Snapshot s;
        s.quote_version = q.quote_version;
        s.device_free = 0;
        s.host_pinned_free = host_room;
        s.host_pageable_free = s.host_total_free = host_room - 4096 * snapshots;
        if (host_shortfall && snapshots == 2) s.host_total_free = 32 * mib;
        if (moves) {
          ++s.quote_version;
          s.quote_id = q.quote_id;
          s.candidate = req.desired;
        }
        return s;
      };
      b.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs& inputs) {
        check(inputs == plan::MemoryTable::SizingInputs{}, "B6: CPU sizing receives no live memory inputs");
        ++sizing_calls;
        return test::observe_candidate(provider, qr, table.entries(), {});
      };
      const auto result = plan::apply_candidate(req, b);
      if (host_shortfall) {
        check(result.status == plan::ApplyStatus::rejected && moves == 0 && sizing_calls == 1 &&
                  result.reason.find("host") != std::string::npos,
              "B6: CPU admission refuses when the final combined host ceiling falls below the bill (" +
                  result.reason + ")");
      } else {
        check(result.status == plan::ApplyStatus::applied && moves == 1 && sizing_calls == 1 && snapshots == 3,
              "B6: CPU admission tolerates 4 KiB of host jitter on every read (" + result.reason + ")");
      }
    }
  }

  {
    // Width and placement are chosen together: after a load that leaves little room (the 5070 Ti run at 32K: 1076 MiB
    // free, 766 MiB of it for the session still to open, 310 MiB for a move), every wider pass is quoted with the
    // experts its loan gives back, and the quotes whose workspace the dropped experts pay for pass the room. The pass
    // widths 512 to 4096 come with 16..48 experts a layer given up, none of them held to the widths that fit beside
    // the experts the load kept.
    constexpr uint64_t mib = 1ull << 20;
    constexpr uint64_t gib = 1ull << 30;
    constexpr uint64_t expert_bytes = 48 * mib;
    const uint64_t free_vram = 1076 * mib, session = 766 * mib, room = free_vram - session;
    test::FakeSizingProvider provider;
    provider.resource_snapshot = [=]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      return avail_snap(free_vram, 16 * gib, 16 * gib);
    };
    provider.main_model_memory = [=](const plan::QuoteRequest& qr) {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = uint64_t(std::max(0, qr.gpu_experts_per_layer)) * expert_bytes + 1 * gib;
      return m;
    };
    provider.seq_size = [=](const plan::QuoteRequest& qr) {
      flyx_seq_size s{};
      s.device = session;
      s.device_positions = qr.layout.device_positions;
      s.copies = qr.layout.copy_host;
      s.strata_from = qr.layout.strata_from;
      return s;
    };
    provider.workspace_quote = [=](const plan::QuoteRequest& qr) -> std::optional<uint64_t> {
      if (!qr.borrow_target.has_value() && qr.rows_per_pass <= 256) return uint64_t{0};
      return 26 * mib + 606208ull * uint64_t(qr.rows_per_pass);  // the Inkling file's 606,208 bytes a row
    };
    provider.move_bytes = [=](const plan::QuoteRequest& qr) {
      uint64_t src = 64;
      if (qr.current_candidate_id.has_value()) {
        int l = 0, e = 0;
        if (std::sscanf(qr.current_candidate_id->c_str(), "L%d/E%d/", &l, &e) == 2) src = uint64_t(std::max(0, e));
      }
      const uint64_t dst = uint64_t(std::max(0, qr.gpu_experts_per_layer));
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{
          src > dst ? (src - dst) * expert_bytes : 0, dst > src ? (dst - src) * expert_bytes : 0};
    };
    std::vector<plan::MemoryEntry> entries;
    for (int e = 0; e < 128; ++e) {
      plan::MemoryEntry me;
      me.layer = 0;
      me.expert = e;
      me.kind = plan::MemoryEntry::Kind::moe_expert;
      me.location = plan::MemoryLocation::gpu;
      me.bytes = expert_bytes;
      entries.push_back(me);
    }
    test::ObservedMemoryTable table(provider, entries);
    const flyx_seq_layout lay{8192, 8192, 0, 0, 0, 0};
    const auto order = interfaces::PrefillOrder::pass_by_pass;
    const auto cold = interfaces::ColdExpertPath::gpu_reads_ram;
    const std::string start_id = plan::format_candidate_id(1, 64, 8192, 0, 0, order, cold, std::nullopt, 256);

    exec::PostOpenQuoteGrid grid;
    grid.gpu_layers = 1;
    grid.r0_experts = 64;
    grid.shared_row_buffers = 256;
    grid.committed_sessions = 1;
    grid.start_candidate_id = start_id;
    grid.end_candidate_id = start_id;
    grid.layout = lay;
    grid.r0_layer_residency = {plan::LayerResidency{true, 64, 8192}};
    grid.layer_expert_counts = {128};
    grid.legal_widths = {256, 512, 1024, 2048, 4096};
    grid.expert_grid = {0, 16, 32, 48, 64};
    grid.cold_paths = {cold};
    grid.orders = {order};
    grid.layer_expert_range_bytes = [=](size_t, int from, int to) { return uint64_t(std::max(0, to - from)) * expert_bytes; };
    grid.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs&, int, int) {
      return test::observe_candidate(provider, qr, table.entries(), {});
    };
    const auto rep = exec::issue_post_open_quotes(table, grid, avail_snap(free_vram, 16 * gib, 16 * gib));
    check(rep.loan_outward_quoted == 16 && rep.loan_refused == 0,
          "joint widths: every width above the shared 256 is quoted with each expert drop (16 loan quotes, got " +
              std::to_string(rep.loan_outward_quoted) + "; " + rep.first_refusal + ")");

    auto loan_fits = [&](int e, int w, std::string* why = nullptr) {
      const std::string id = plan::format_candidate_id(1, e, 8192, 0, 0, order, cold, std::string("borrow"), w);
      const auto& issued = table.mt.issued_quotes();
      for (const auto& issued_quote : issued)
        if (issued_quote.second.candidate_id == id) return issued_quote.second.fits_room_for_move(room, why);
      if (why) *why = "no quote " + id;
      return false;
    };
    std::string why;
    const bool wide_fit = loan_fits(48, 512, &why) && loan_fits(48, 1024) && loan_fits(32, 2048) && loan_fits(16, 4096);
    check(wide_fit, "joint widths: 512, 1024, 2048 and 4096 rows each pass the 310 MiB room with the drop that pays for them (" +
                        why + ")");
    check(loan_fits(0, 4096), "joint widths: giving every expert up pays for 4096 rows");
    check(!loan_fits(48, 2048, &why) && why.find("workspace 1268776960") != std::string::npos &&
              why.find("return 805306368") != std::string::npos,
          "joint widths: a drop too small for its workspace is refused naming upload, workspace, growth and return (" + why +
              ")");
    check(!loan_fits(32, 4096), "joint widths: 32 dropped experts (1536 MiB) cannot pay a 2394 MiB workspace");
  }

  {
    // A loan's return fence is what the loan gives up where it can move experts, layer by layer: a layer the load kept
    // whole adds nothing (the 5070 Ti run: fences of 13.6 to 24.2 GB beside the 3.5 GB the device offered refused every
    // loan wider than 512 rows, because the fence summed the whole layers' experts the loan never moves).
    constexpr uint64_t mib = 1ull << 20;
    constexpr uint64_t gib = 1ull << 30;
    constexpr uint64_t expert_bytes = 48 * mib;
    test::FakeSizingProvider provider;
    provider.resource_snapshot = [=]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      return avail_snap(8 * gib, 16 * gib, 16 * gib);
    };
    provider.main_model_memory = [=](const plan::QuoteRequest& qr) {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = uint64_t(std::max(0, qr.gpu_experts_per_layer)) * expert_bytes + 1 * gib;
      return m;
    };
    provider.seq_size = [=](const plan::QuoteRequest& qr) {
      flyx_seq_size s{};
      s.device = 128 * mib;
      s.device_positions = qr.layout.device_positions;
      s.copies = qr.layout.copy_host;
      s.strata_from = qr.layout.strata_from;
      return s;
    };
    provider.workspace_quote = [=](const plan::QuoteRequest& qr) -> std::optional<uint64_t> {
      return qr.rows_per_pass <= 256 ? uint64_t{0} : 26 * mib + 606208ull * uint64_t(qr.rows_per_pass);
    };
    std::vector<plan::MemoryEntry> entries;
    for (int l = 0; l < 3; ++l)
      for (int e = 0; e < 128; ++e) {
        plan::MemoryEntry me;
        me.layer = l;
        me.expert = e;
        me.kind = plan::MemoryEntry::Kind::moe_expert;
        me.location = plan::MemoryLocation::gpu;
        me.bytes = expert_bytes;
        entries.push_back(me);
      }
    test::ObservedMemoryTable table(provider, entries);
    const flyx_seq_layout lay{8192, 8192, 0, 0, 0, 0};
    const auto order = interfaces::PrefillOrder::pass_by_pass;
    const auto cold = interfaces::ColdExpertPath::gpu_reads_ram;
    const std::string start_id = plan::format_candidate_id(3, 64, 8192, 0, 0, order, cold, std::nullopt, 256);
    exec::PostOpenQuoteGrid grid;
    grid.gpu_layers = 3;
    grid.r0_experts = 64;
    grid.shared_row_buffers = 256;
    grid.committed_sessions = 1;
    grid.start_candidate_id = start_id;
    grid.end_candidate_id = start_id;
    grid.layout = lay;
    grid.keep_whole_layers = true;
    grid.r0_layer_residency = {plan::LayerResidency{true, 64, 8192}, plan::LayerResidency{true, 64, 8192},
                               plan::LayerResidency{true, 128, 8192}};  // layer 2 kept whole at load
    grid.layer_expert_counts = {128, 128, 128};
    grid.legal_widths = {256, 1024};
    grid.expert_grid = {16, 64};
    grid.cold_paths = {cold};
    grid.orders = {order};
    grid.layer_expert_range_bytes = [=](size_t layer, int from, int to) {
      uint64_t sum = 0;
      for (const auto& en : entries)
        if (size_t(en.layer) == layer && en.expert >= from && en.expert < to) sum += en.bytes;
      return sum;
    };
    grid.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs&, int, int) {
      return test::observe_candidate(provider, qr, table.entries(), {});
    };
    const auto rep = exec::issue_post_open_quotes(table, grid, avail_snap(8 * gib, 16 * gib, 16 * gib));
    check(rep.loan_outward_quoted == 1 && rep.loan_refused == 0,
          "loan fence: the 1024-row loan with 16 experts a layer is quoted (" + rep.first_refusal + ")");
    const std::string id = plan::format_candidate_id(3, 16, 8192, 0, 0, order, cold, std::string("borrow"), 1024);
    std::optional<uint64_t> fence;
    for (const auto& issued : table.mt.issued_quotes())
      if (issued.second.candidate_id == id) fence = issued.second.return_bytes;
    check(fence.has_value() && *fence == 2 * uint64_t(64 - 16) * expert_bytes,
          "loan fence: two shrinkable layers' 48 dropped experts each (" + std::to_string(2 * 48 * 48) +
              " MiB), the whole layer adds none (got " + (fence ? std::to_string(*fence / mib) : std::string("no quote")) +
              " MiB)");
  }

  {
    // Section 3 / Step B: borrow_target validation accepts valid non-empty
    // round-trip targets and rejects empty ones; shared post_open_quotes helper
    // issues stay + loan outward + loan return quotes using live free_vram, and
    // a borrow-tagged loan executes through apply_candidate + settle_return.
    std::string reason;
    check(plan::check_borrow_target_for_step_b(std::nullopt, &reason),
          "Step B: absent borrow_target passes");
    check(plan::check_borrow_target_for_step_b(std::string("borrow"), &reason),
          "Step B: valid borrow_target 'borrow' passes");
    check(plan::check_borrow_target_for_step_b(std::string("e0/1%25"), &reason),
          "Step B: special-char borrow_target round-trips cleanly and passes");
    reason.clear();
    check(!plan::check_borrow_target_for_step_b(std::string(""), &reason),
          "Step B: empty borrow_target refuses");
    check(reason.find("borrow_target") != std::string::npos,
          "Step B: empty borrow_target refusal names borrow_target (" + reason + ")");

    // Post-open quote helper + Track D loan round-trip (shrink -> wide -> settle back).
    constexpr uint64_t gib = 1ull << 30;
    constexpr uint64_t mib = 1ull << 20;
    const uint64_t live_free_vram = 2 * gib;  // tight free VRAM: wide 2048 ws (2 GiB) + 4 GiB fence = 6 GiB needs shrink (4 GiB)!
    const uint64_t expert_step_bytes = 2 * gib;  // 4 experts = 8 GiB, 2 experts = 4 GiB (shrink frees 4 GiB)

    test::FakeSizingProvider provider;
    provider.resource_snapshot = [=]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      return avail_snap(live_free_vram, 16 * gib, 16 * gib);
    };
    provider.main_model_memory = [=](const plan::QuoteRequest& qr) {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = uint64_t(std::max(0, qr.gpu_experts_per_layer)) * expert_step_bytes + 1 * gib;
      m.pinned_ram_bytes = 0;
      m.pageable_ram_bytes = 0;
      return m;
    };
    provider.seq_size = [](const plan::QuoteRequest& qr) {
      flyx_seq_size s{};
      s.device = 512 * mib;
      s.device_positions = qr.layout.device_positions;
      s.copies = qr.layout.copy_host;
      s.strata_from = qr.layout.strata_from;
      return s;
    };
    provider.workspace_quote = [=](const plan::QuoteRequest& qr) -> std::optional<uint64_t> {
      if (!qr.borrow_target.has_value() && qr.rows_per_pass <= 256) return uint64_t{0};
      if (qr.rows_per_pass >= 2048) return 2 * gib;
      return 256 * mib;
    };
    provider.move_bytes = [=](const plan::QuoteRequest& qr) {
      const uint64_t dst_w = uint64_t(std::max(0, qr.gpu_experts_per_layer)) * expert_step_bytes + 1 * gib;
      uint64_t src_w = dst_w;
      if (qr.current_candidate_id.has_value()) {
        int l = 0, e = 0;
        if (std::sscanf(qr.current_candidate_id->c_str(), "L%d/E%d/", &l, &e) == 2) {
          src_w = uint64_t(std::max(0, e)) * expert_step_bytes + 1 * gib;
        }
      }
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{
          src_w > dst_w ? src_w - dst_w : 0, dst_w > src_w ? dst_w - src_w : 0};
    };

    std::vector<plan::MemoryEntry> entries;
    for (int e = 0; e < 4; ++e) {
      plan::MemoryEntry me;
      me.layer = 0;
      me.expert = e;
      me.kind = plan::MemoryEntry::Kind::moe_expert;
      me.location = plan::MemoryLocation::gpu;
      me.bytes = expert_step_bytes;
      entries.push_back(me);
    }
    test::ObservedMemoryTable table(provider, entries);
    const flyx_seq_layout lay{8192, 8192, 0, 0, 0, 0};
    const std::string start_id = plan::format_candidate_id(
        1, 4, 8192, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
        std::nullopt, 256);

    exec::PostOpenQuoteGrid grid;
    grid.gpu_layers = 1;
    grid.r0_experts = 4;
    grid.shared_row_buffers = 256;
    grid.committed_sessions = 1;
    grid.start_candidate_id = start_id;
    grid.end_candidate_id = start_id;
    grid.layout = lay;
    grid.r0_layer_residency = {plan::LayerResidency{true, 4, 8192}};
    grid.layer_expert_counts = {4};
    grid.legal_widths = {256, 2048};
    grid.expert_grid = {2, 4};
    grid.cold_paths = {interfaces::ColdExpertPath::gpu_reads_ram};
    grid.orders = {interfaces::PrefillOrder::pass_by_pass};
    grid.layer_expert_range_bytes = [=](size_t, int from, int to) { return uint64_t(std::max(0, to - from)) * expert_step_bytes; };
    grid.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs& si, int, int) {
      return test::observe_candidate(provider, qr, table.entries(), {});
    };

    const auto qrep = exec::issue_post_open_quotes(table, grid, avail_snap(live_free_vram, 16 * gib, 16 * gib));
    check(qrep.stay_quoted == 2 && qrep.stay_return_quoted == 1 && qrep.loan_outward_quoted == 1 &&
              qrep.loan_return_quoted == 1 && qrep.loan_refused == 0,
          "Step B: shared issue_post_open_quotes issues stay + stay return + loan outward + matching return quotes (" +
              qrep.first_refusal + ")");

    // Pick the loan outward quote (e=2, w=2048, borrow_target="borrow") and execute via apply_candidate + settle_return.
    const std::string loan_id = plan::format_candidate_id(
        1, 2, 8192, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
        std::string("borrow"), 2048);
    plan::QuoteRequest out_qr;
    out_qr.gpu_layers = 1;
    out_qr.gpu_experts_per_layer = 2;
    out_qr.rows_per_pass = 2048;
    out_qr.layout = lay;
    out_qr.source_layout = lay;
    out_qr.layer_residency = {plan::LayerResidency{true, 2, 8192}};
    out_qr.current_candidate_id = start_id;
    out_qr.borrow_target = std::string("borrow");
    out_qr.return_bytes = 2 * expert_step_bytes;
    out_qr.committed_sessions = 1;
    out_qr.pre_open = false;
    std::string qerr;
    const auto out_q = table.memory_needed(out_qr, avail_snap(live_free_vram, 16 * gib, 16 * gib), &qerr);
    check(out_q.has_value() && !out_q->candidates.empty(),
          "Step B: loan outward quote issued (" + qerr + ")");
    if (out_q && !out_q->candidates.empty()) {
      const auto& lq = out_q->candidates.front();
      check(lq.candidate_id == loan_id && lq.borrow_target == std::optional<std::string>("borrow") &&
                lq.download_bytes.value_or(0) == 2 * expert_step_bytes,
            "Step B: loan outward quote carries borrow_target and shrink download_bytes");
      const auto need = lq.memory_to_reserve(&qerr);
      check(need.has_value(), "Step B: loan outward memory_to_reserve ok (" + qerr + ")");
      if (need) {
        plan::ApplyRequest areq;
        areq.current = candidate(start_id, 9 * gib);
        areq.desired = candidate(lq.candidate_id, lq.device_bytes);
        areq.desired.placement = plan::make_uniform_plan(1, true, 2, 2048,
                                                         interfaces::ColdExpertPath::gpu_reads_ram,
                                                         interfaces::PrefillOrder::pass_by_pass, true);
        areq.quote = lq;
        areq.current_epoch = lq.quote_version;
        areq.quiescent = areq.move_requested = true;
        areq.reservation = reservation_for(lq.candidate_id, need->device_admission, lq.quote_version);
        areq.reservation.quote_id = lq.quote_id;
        areq.reservation.return_bytes = need->return_fence;
        bool moved = false;
        plan::ApplyBackend b;
        b.memory_table = &table;
        b.barrier_held = b.verify_old = b.verify_new = [] { return true; };
        b.move = [&] {
          moved = true;
          return 0;
        };
        b.snapshot = [&] {
          plan::ApplyBackend::Snapshot s;
          s.quote_version = moved ? (lq.quote_version + 1) : lq.quote_version;
          s.quote_id = lq.quote_id;
          s.candidate = moved ? areq.desired : areq.current;
          // After shrink (-4 GiB) + wide ws (+2 GiB), free VRAM is 2 + 4 - 2 = 4 GiB.
          s.device_free = moved ? (4 * gib) : live_free_vram;
          s.host_pinned_free = 16 * gib;
          s.host_pageable_free = s.host_total_free = 16 * gib;
          s.committed_sessions = 1;
          return s;
        };
        b.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs& si) {
          return test::observe_candidate(provider, qr, table.entries(), {});
        };
        const auto ares = plan::apply_candidate(areq, b);
        check(ares.status == plan::ApplyStatus::applied && moved,
              "Step B: borrow-tagged loan applies via apply_candidate under ordered peak check (" + ares.reason + ")");

        // Now free wide workspace (free VRAM jumps from 3 GiB to 6 GiB) and settle back via settle_return.
        plan::QuoteRequest ret_qr;
        ret_qr.gpu_layers = 1;
        ret_qr.gpu_experts_per_layer = 4;
        ret_qr.rows_per_pass = 256;
        ret_qr.layout = lay;
        ret_qr.source_layout = lay;
        ret_qr.layer_residency = {plan::LayerResidency{true, 4, 8192}};
        ret_qr.current_candidate_id = lq.candidate_id;
        ret_qr.return_bytes = 2 * expert_step_bytes;
        ret_qr.committed_sessions = 1;
        ret_qr.pre_open = false;
        const uint64_t post_free_ws_vram = 6 * gib;
        const auto ret_q = table.memory_needed(ret_qr, avail_snap(post_free_ws_vram, 16 * gib, 16 * gib), &qerr);
        check(ret_q.has_value() && !ret_q->candidates.empty(),
              "Step B: loan return quote issued (" + qerr + ")");
        if (ret_q && !ret_q->candidates.empty()) {
          const auto& sq = ret_q->candidates.front();
          const auto sneed = sq.memory_to_reserve(&qerr);
          check(sneed.has_value(), "Step B: loan return memory_to_reserve ok (" + qerr + ")");
          if (sneed) {
            plan::ApplyRequest sreq;
            sreq.current = areq.desired;
            sreq.desired = areq.current;
            sreq.desired.candidate_id = sq.candidate_id;
            sreq.quote = sq;
            sreq.current_epoch = sq.quote_version;
            sreq.quiescent = true;
            sreq.move_requested = false;
            sreq.reservation = reservation_for(sq.candidate_id, sneed->device_admission, sq.quote_version);
            sreq.reservation.quote_id = sq.quote_id;
            sreq.reservation.return_bytes = sneed->return_fence;
            bool settled = false;
            plan::ApplyBackend sb;
            sb.memory_table = &table;
            sb.barrier_held = sb.verify_old = sb.verify_new = [] { return true; };
            sb.move = [&] {
              settled = true;
              return 0;
            };
            sb.snapshot = [&] {
              plan::ApplyBackend::Snapshot s;
              s.quote_version = settled ? (sq.quote_version + 1) : sq.quote_version;
              s.quote_id = sq.quote_id;
              s.candidate = settled ? sreq.desired : sreq.current;
              s.device_free = settled ? live_free_vram : post_free_ws_vram;
              s.host_pinned_free = 16 * gib;
              s.host_pageable_free = s.host_total_free = 16 * gib;
              s.committed_sessions = 1;
              return s;
            };
            sb.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs& si) {
              return test::observe_candidate(provider, qr, table.entries(), {});
            };
            const auto sres = plan::settle_return(sreq, sb);
            check(sres.status == plan::ApplyStatus::applied && settled && !sres.return_reserved,
                  "Step B: loan return settles back to R0 via settle_return (" + sres.reason + ")");
          }
        }
      }
    }
  }

  {
    // Audit fix regression: stay candidates with w != shared_w (including w > shared_w when VRAM
    // has room, e.g. Qwen3.8 w=1024/2048), different cold_path (gpu_and_cpu, cpu), and layer_by_layer
    // order MUST all receive matching return quotes and survive CandidateSource::enumerate; AND a
    // dense linear legal_widths grid must be filtered to the canonical ladder (no hundreds of redundant quotes).
    constexpr uint64_t gib = 1ull << 30;
    constexpr uint64_t mib = 1ull << 20;
    const uint64_t free_vram = 4 * gib;  // roomy like Qwen3.8: stay w=1024/2048 fits without shrinking!
    const uint64_t exp_bytes = 512 * mib;

    test::FakeSizingProvider provider;
    provider.resource_snapshot = [=]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      return avail_snap(free_vram, 16 * gib, 16 * gib);
    };
    provider.main_model_memory = [=](const plan::QuoteRequest& qr) {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = uint64_t(std::max(0, qr.gpu_experts_per_layer)) * exp_bytes + 1 * gib;
      m.pinned_ram_bytes = uint64_t(std::max(0, 8 - qr.gpu_experts_per_layer)) * exp_bytes;
      m.cold_expert_ram_bytes = m.pinned_ram_bytes;
      m.pageable_ram_bytes = 0;
      return m;
    };
    provider.seq_size = [](const plan::QuoteRequest& qr) {
      flyx_seq_size s{};
      s.device = 512 * mib;
      s.device_positions = qr.layout.device_positions;
      s.copies = qr.layout.copy_host;
      s.strata_from = qr.layout.strata_from;
      return s;
    };
    provider.workspace_quote = [=](const plan::QuoteRequest& qr) -> std::optional<uint64_t> {
      if (qr.rows_per_pass <= 256) return uint64_t{0};
      // 1 MiB per row above shared 256 -> w=1024 needs 768 MiB, w=2048 needs 1792 MiB, w=4096 needs 3840 MiB (all <= 4 GiB).
      return uint64_t(qr.rows_per_pass - 256) * mib;
    };
    provider.move_bytes = [=](const plan::QuoteRequest& qr) {
      const uint64_t dst_w = uint64_t(std::max(0, qr.gpu_experts_per_layer)) * exp_bytes + 1 * gib;
      uint64_t src_w = dst_w;
      if (qr.current_candidate_id.has_value()) {
        int l = 0, e = 0;
        if (std::sscanf(qr.current_candidate_id->c_str(), "L%d/E%d/", &l, &e) == 2) {
          src_w = uint64_t(std::max(0, e)) * exp_bytes + 1 * gib;
        }
      }
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{
          src_w > dst_w ? src_w - dst_w : 0, dst_w > src_w ? dst_w - src_w : 0};
    };

    std::vector<plan::MemoryEntry> entries;
    for (int e = 0; e < 8; ++e) {
      plan::MemoryEntry me;
      me.layer = 0;
      me.expert = e;
      me.kind = plan::MemoryEntry::Kind::moe_expert;
      me.location = e < 4 ? plan::MemoryLocation::gpu : plan::MemoryLocation::pinned_ram;
      me.bytes = exp_bytes;
      entries.push_back(me);
    }
    test::ObservedMemoryTable table(provider, entries);
    const flyx_seq_layout lay{8192, 8192, 0, 0, 0, 0};
    const std::string start_id = plan::format_candidate_id(
        1, 4, 8192, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_reads_ram,
        std::nullopt, 256);

    exec::PostOpenQuoteGrid grid;
    grid.gpu_layers = 1;
    grid.r0_experts = 4;
    grid.shared_row_buffers = 256;
    grid.committed_sessions = 1;
    grid.start_candidate_id = start_id;
    grid.end_candidate_id = start_id;
    grid.end_order = interfaces::PrefillOrder::pass_by_pass;
    grid.end_cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
    grid.layout = lay;
    grid.r0_layer_residency = {plan::LayerResidency{true, 4, 8192}};
    grid.layer_expert_counts = {8};
    // Feed a dense linear 256-width list (multiples of 16 up to 4096) to prove width filtering works.
    for (int w = 16; w <= 4096; w += 16) grid.legal_widths.push_back(w);
    grid.expert_grid = {4};
    grid.cold_paths = {interfaces::ColdExpertPath::gpu_reads_ram, interfaces::ColdExpertPath::gpu_and_cpu,
                       interfaces::ColdExpertPath::cpu};
    grid.orders = {interfaces::PrefillOrder::pass_by_pass, interfaces::PrefillOrder::layer_by_layer};
    grid.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs&, int, int) {
      return test::observe_candidate(provider, qr, table.entries(), {});
    };

    const auto snap = avail_snap(free_vram, 16 * gib, 16 * gib);
    const auto qrep = exec::issue_post_open_quotes(table, grid, snap);
    // 9 filtered power-of-2 widths {16, 32, 64, 128, 256, 512, 1024, 2048, 4096} x 3 cold_paths x 2 orders = 54 stay quotes
    // (NOT 256 x 6 = 1536!), and 53 of them have candidate_id != end_id -> 53 return quotes.
    check(qrep.stay_quoted == 54 && qrep.stay_return_quoted == 53 && qrep.stay_refused == 0,
          "Stay return + width filter: 9 filtered widths x 6 axes = 54 stay, 53 return quotes, 0 refused (got stay=" +
              std::to_string(qrep.stay_quoted) + ", ret=" + std::to_string(qrep.stay_return_quoted) +
              ", ref=" + std::to_string(qrep.stay_refused) + " " + qrep.first_refusal + ")");

    plan::BakedState baked;
    baked.residency = {plan::LayerResidency{true, 4, 8192}};
    baked.session_kv_layouts = {{8192}};
    baked.shared_row_buffers = 256;
    baked.start_candidate_id = start_id;
    baked.end_candidate_id = start_id;
    baked.memory_table_version = table.current_quote_version();
    const auto& quotes = table.mt.issued_quotes();
    check(!quotes.empty(), "Stay return + width filter: MemoryTable records stay quotes");

    auto has_cand = [&](int e, int w, interfaces::ColdExpertPath cp, interfaces::PrefillOrder ord) {
      bool saw_stay = false;
      std::string cid;
      for (const auto& [cid_key, q] : quotes) {
        (void)cid_key;
        if (!q.borrow_target.has_value() && q.gpu_experts_per_layer == e && q.rows_per_pass == w &&
            q.cold_path == cp && q.order == ord &&
            (!q.prior_candidate_id.has_value() || *q.prior_candidate_id == start_id)) {
          saw_stay = true;
          cid = q.candidate_id;
          break;
        }
      }
      if (!saw_stay) return false;
      if (cid == start_id) return true;
      for (const auto& [cid_key, q] : quotes) {
        (void)cid_key;
        if (q.prior_candidate_id.has_value() && *q.prior_candidate_id == cid && !q.borrow_target.has_value()) {
          return true;
        }
      }
      return false;
    };
    check(has_cand(4, 256, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass),
          "Stay return: R0 home (E4/R256/pass_by_pass/gpu_reads_ram) survives enumerate");
    check(has_cand(4, 1024, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass),
          "Stay return: wider stay w=1024 (> shared_w) survives enumerate");
    check(has_cand(4, 2048, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass),
          "Stay return: wider stay w=2048 (> shared_w) survives enumerate");
    check(has_cand(4, 16, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::pass_by_pass),
          "Stay return: narrower stay w=16 (< shared_w) survives enumerate");
    check(has_cand(4, 256, interfaces::ColdExpertPath::gpu_and_cpu, interfaces::PrefillOrder::pass_by_pass),
          "Stay return: cold_path=gpu_and_cpu stay survives enumerate");
    check(has_cand(4, 256, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::pass_by_pass),
          "Stay return: cold_path=cpu stay survives enumerate");
    check(has_cand(4, 1024, interfaces::ColdExpertPath::gpu_reads_ram, interfaces::PrefillOrder::layer_by_layer),
          "Stay return: order=layer_by_layer wider stay survives enumerate");
    check(has_cand(4, 2048, interfaces::ColdExpertPath::cpu, interfaces::PrefillOrder::layer_by_layer),
          "Stay return: combined wider + cpu + layer_by_layer stay survives enumerate");
  }

  {
    // Lane 1: issue_post_open_quotes ONLY emits caller-provided orders and cold_paths,
    // and when empty defaults strictly to {grid.end_order} / {grid.end_cold_path} (never
    // hardcoding {gpu_reads_ram, gpu_and_cpu, cpu} or layer_by_layer).
    constexpr uint64_t gib = 1ull << 30;
    constexpr uint64_t mib = 1ull << 20;
    test::FakeSizingProvider provider;
    provider.resource_snapshot = [=]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      return avail_snap(4 * gib, 16 * gib, 16 * gib);
    };
    provider.main_model_memory = [=](const plan::QuoteRequest& qr) {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = uint64_t(std::max(0, qr.gpu_experts_per_layer)) * (256 * mib) + 1 * gib;
      m.pinned_ram_bytes = uint64_t(std::max(0, 8 - qr.gpu_experts_per_layer)) * (256 * mib);
      m.cold_expert_ram_bytes = m.pinned_ram_bytes;
      return m;
    };
    provider.seq_size = [](const plan::QuoteRequest& qr) {
      flyx_seq_size s{};
      s.device = 256 * mib;
      s.device_positions = qr.layout.device_positions;
      s.copies = qr.layout.copy_host;
      s.strata_from = qr.layout.strata_from;
      return s;
    };
    provider.workspace_quote = [=](const plan::QuoteRequest& qr) -> std::optional<uint64_t> {
      return qr.rows_per_pass <= 256 ? uint64_t{0} : uint64_t(qr.rows_per_pass - 256) * mib;
    };
    provider.move_bytes = [](const plan::QuoteRequest&) {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0, 0};
    };

    std::vector<plan::MemoryEntry> entries;
    for (int e = 0; e < 8; ++e) {
      plan::MemoryEntry me;
      me.layer = 0;
      me.expert = e;
      me.kind = plan::MemoryEntry::Kind::moe_expert;
      me.location = e < 4 ? plan::MemoryLocation::gpu : plan::MemoryLocation::pinned_ram;
      me.bytes = 256 * mib;
      entries.push_back(me);
    }

    const flyx_seq_layout lay{8192, 8192, 0, 0, 0, 0};
    const auto snap = avail_snap(4 * gib, 16 * gib, 16 * gib);

    // Case 1: explicit single caller-supplied cold_path=gpu_and_cpu and order=pass_by_pass (with duplicates).
    {
      test::ObservedMemoryTable table(provider, entries);
      const std::string home_id = plan::format_candidate_id(
          1, 4, 8192, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::gpu_and_cpu,
          std::nullopt, 256);
      exec::PostOpenQuoteGrid grid;
      grid.gpu_layers = 1;
      grid.r0_experts = 4;
      grid.shared_row_buffers = 256;
      grid.committed_sessions = 1;
      grid.start_candidate_id = home_id;
      grid.end_candidate_id = home_id;
      grid.end_order = interfaces::PrefillOrder::pass_by_pass;
      grid.end_cold_path = interfaces::ColdExpertPath::gpu_and_cpu;
      grid.layout = lay;
      grid.r0_layer_residency = {plan::LayerResidency{true, 4, 8192}};
      grid.layer_expert_counts = {8};
      grid.legal_widths = {128, 256, 512};
      grid.expert_grid = {4};
      grid.cold_paths = {interfaces::ColdExpertPath::gpu_and_cpu, interfaces::ColdExpertPath::gpu_and_cpu};
      grid.orders = {interfaces::PrefillOrder::pass_by_pass, interfaces::PrefillOrder::pass_by_pass};
      grid.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs&, int, int) {
        return test::observe_candidate(provider, qr, table.entries(), {});
      };

      const auto rep = exec::issue_post_open_quotes(table, grid, snap);
      check(rep.stay_quoted == 3 && rep.stay_return_quoted == 2 && rep.stay_refused == 0,
            "PostOpen caller filter: explicit {gpu_and_cpu}x{pass_by_pass} quotes exactly 3 widths (got " +
                std::to_string(rep.stay_quoted) + ")");
      plan::BakedState baked;
      baked.residency = {plan::LayerResidency{true, 4, 8192}};
      baked.session_kv_layouts = {{8192}};
      baked.shared_row_buffers = 256;
      baked.start_candidate_id = home_id;
      baked.end_candidate_id = home_id;
      baked.memory_table_version = table.current_quote_version();
      std::vector<plan::MemoryNeeded::CandidateQuote> stay_cands;
      for (const auto& [cid_key, q] : table.mt.issued_quotes()) {
        (void)cid_key;
        if (q.prior_candidate_id.has_value() && *q.prior_candidate_id == home_id && !q.borrow_target.has_value()) {
          stay_cands.push_back(q);
        }
      }
      check(stay_cands.size() == 3, "PostOpen caller filter: table records 3 stay candidates");
      for (const auto& qc : stay_cands) {
        check(qc.cold_path == interfaces::ColdExpertPath::gpu_and_cpu &&
                  qc.order == interfaces::PrefillOrder::pass_by_pass,
              "PostOpen caller filter: only caller-supplied cold_path and order issued");
      }
    }

    // Case 2: empty cold_paths and empty orders default strictly to {end_cold_path} and {end_order}.
    {
      test::ObservedMemoryTable table(provider, entries);
      const std::string home_id = plan::format_candidate_id(
          1, 4, 8192, 0, 0, interfaces::PrefillOrder::pass_by_pass, interfaces::ColdExpertPath::cpu,
          std::nullopt, 256);
      exec::PostOpenQuoteGrid grid;
      grid.gpu_layers = 1;
      grid.r0_experts = 4;
      grid.shared_row_buffers = 256;
      grid.committed_sessions = 1;
      grid.start_candidate_id = home_id;
      grid.end_candidate_id = home_id;
      grid.end_order = interfaces::PrefillOrder::pass_by_pass;
      grid.end_cold_path = interfaces::ColdExpertPath::cpu;
      grid.layout = lay;
      grid.r0_layer_residency = {plan::LayerResidency{true, 4, 8192}};
      grid.layer_expert_counts = {8};
      grid.legal_widths = {128, 256, 512};
      grid.expert_grid = {4};
      // Leave grid.cold_paths and grid.orders empty!
      grid.observe_sizing = [&](const plan::QuoteRequest& qr, const plan::MemoryTable::SizingInputs&, int, int) {
        return test::observe_candidate(provider, qr, table.entries(), {});
      };

      const auto rep = exec::issue_post_open_quotes(table, grid, snap);
      check(rep.stay_quoted == 3 && rep.stay_return_quoted == 2 && rep.stay_refused == 0,
            "PostOpen empty defaults: defaults strictly to {end_cold_path}x{end_order} -> 3 widths (got " +
                std::to_string(rep.stay_quoted) + ")");
      plan::BakedState baked;
      baked.residency = {plan::LayerResidency{true, 4, 8192}};
      baked.session_kv_layouts = {{8192}};
      baked.shared_row_buffers = 256;
      baked.start_candidate_id = home_id;
      baked.end_candidate_id = home_id;
      baked.memory_table_version = table.current_quote_version();
      std::vector<plan::MemoryNeeded::CandidateQuote> stay_cands;
      for (const auto& [cid_key, q] : table.mt.issued_quotes()) {
        (void)cid_key;
        if (q.prior_candidate_id.has_value() && *q.prior_candidate_id == home_id && !q.borrow_target.has_value()) {
          stay_cands.push_back(q);
        }
      }
      check(stay_cands.size() == 3, "PostOpen empty defaults: table records 3 stay candidates");
      for (const auto& qc : stay_cands) {
        check(qc.cold_path == interfaces::ColdExpertPath::cpu &&
                  qc.order == interfaces::PrefillOrder::pass_by_pass,
              "PostOpen empty defaults: never hardcodes other cold_paths or layer_by_layer");
      }
    }
  }

  {  // Final-sizing headroom: device-room growth proceeds, a shrink that still fits re-admits and proceeds,
     // a shrink below the sized need refuses with both rooms named. (Sized need here is the 10 GiB quote.)
    const auto cur = candidate("L8/E4/D2048/H0/S1024/R1024", 12ull << 30);
    const auto want = candidate("L8/E2/D2048/H0/S1024/R1024", 10ull << 30);
    const uint64_t GIB = 1ull << 30;
    for (const auto& tc : {std::tuple<uint64_t, bool>{24 * GIB, true}, {18 * GIB, true}, {(512ull << 20), false}}) {
      const uint64_t after_room = std::get<0>(tc);
      const bool expect_applied = std::get<1>(tc);
      auto auth_q = quote_for(want.candidate_id, 7, 10ull << 30, cur.candidate_id);
      test::FakeSizingProvider l2_be;
      l2_be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        return s;
      };
      l2_be.main_model_memory = [auth_q](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = auth_q.device_bytes;
        m.pinned_ram_bytes = auth_q.pinned_ram_bytes;
        m.pageable_ram_bytes = auth_q.pageable_ram_bytes;
        return m;
      };
      l2_be.seq_size = [](const plan::QuoteRequest& qr) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device_positions = qr.layout.device_positions;
        s.strata_from = qr.kv_full_precision_rows;
        return s;
      };
      l2_be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      l2_be.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      std::vector<plan::MemoryEntry> entries;
      for (int l = 0; l < 8; ++l)
        for (int e = 0; e < 2; ++e) {
          plan::MemoryEntry me;
          me.layer = l;
          me.expert = e;
          me.kind = plan::MemoryEntry::Kind::moe_expert;
          me.location = plan::MemoryLocation::gpu;
          me.bytes = 1;
          entries.push_back(me);
        }
      test::ObservedMemoryTable reval_tbl(std::move(l2_be), std::move(entries));
      plan::MemoryTableTestAccess::set_table_id(reval_tbl.mt, 0);
      plan::MemoryTableTestAccess::set_epoch(reval_tbl.mt, 7);
      plan::QuoteRequest qr;
      qr.layout = {8192, 2048, FLYX_KV_READ_ALL, 0, 0, 1024};
      qr.gpu_layers = 8;
      qr.gpu_experts_per_layer = 2;
      qr.rows_per_pass = 1024;
      qr.kv_full_precision_rows = 1024;
      qr.committed_sessions = 1;
      qr.return_bytes = 1ull << 30;
      qr.current_candidate_id = cur.candidate_id;
      qr.source_layout = qr.layout;
      const auto issued = reval_tbl.memory_needed(qr, nullptr);
      check(issued.has_value(), "headroom setup quote issues");
      const plan::MemoryNeeded::CandidateQuote* issued_want = nullptr;
      if (issued)
        for (const auto& c : issued->candidates)
          if (c.candidate_id == want.candidate_id) issued_want = &c;
      check(issued_want != nullptr, "headroom setup: issued quote contains the wanted candidate");

      plan::ApplyRequest req;
      req.current = cur;
      req.desired = want;
      req.reservation = reservation_for(want.candidate_id, 10ull << 30, 7, cur.candidate_id);
      req.quote = issued_want ? std::optional<plan::MemoryNeeded::CandidateQuote>(*issued_want) : auth_q;
      req.reservation.quote_id = req.quote->quote_id;
      req.move_requested = true;
      req.another_request_open = false;
      req.quiescent = true;

      auto b = ok_backend(cur, want, 7, 64ull << 30, 1, req.quote->quote_id);
      b.memory_table = &reval_tbl;
      b.observe_sizing = [&reval_tbl](const plan::QuoteRequest& qreq, const plan::MemoryTable::SizingInputs&) {
        return test::observe_candidate(reval_tbl.prov, qreq, reval_tbl.entries(), reval_tbl.demoted_ids);
      };
      auto moved = std::make_shared<bool>(false);
      int snap_calls = 0;
      const std::optional<std::string> default_source = cur.candidate_id;
      b.snapshot = [cur, want, after_room, moved, &snap_calls, default_source]() -> std::optional<plan::ApplyBackend::Snapshot> {
        ++snap_calls;
        // snap1 (before): 20 GiB room, no free-pinned read. snap2 (confirm): same 20 GiB room but a
        // free-pinned read appears, so sizing inputs differ and final sizing runs at 20 GiB.
        // snap3 (after final sizing): room becomes after_room (growth / fitting shrink / refusing shrink).
        const uint64_t room = *moved ? (64ull << 30) : (snap_calls <= 2 ? (20ull << 30) : after_room);
        plan::ApplyBackend::Snapshot s;
        s.quote_version = *moved ? 8 : 7;
        s.candidate = *moved ? want : cur;
        s.quote_id = quote_for(s.candidate.candidate_id, s.quote_version, s.candidate.device_bytes, default_source).quote_id;
        s.device_free = room;
        s.device_free_before_reserve = room;
        s.device_total = 64ull << 30;
        s.host_pinned_free = 16ull << 30;
        s.host_pageable_free = 16ull << 30;
        if (snap_calls >= 2) s.free_pinned_ram_bytes = 16ull << 30;
        s.committed_sessions = 1;
        return s;
      };
      b.move = [moved] {
        *moved = true;
        return 0;
      };
      const plan::ApplyResult r = plan::apply_candidate(req, b);
      const std::string tag = "headroom after=" + std::to_string(after_room / (1ull << 20)) + "MiB";
      if (expect_applied) {
        check(r.status == plan::ApplyStatus::applied && *moved, tag + ": proceeds (" + r.reason + ")");
      } else {
        check(r.status == plan::ApplyStatus::rejected && !*moved, tag + ": refuses without moving");
        check(r.reason.find("changed during final sizing") != std::string::npos &&
                  r.reason.find(std::to_string(20ull << 30)) != std::string::npos &&
                  r.reason.find(std::to_string(512ull << 20)) != std::string::npos,
              tag + ": refusal names both rooms: " + r.reason);
      }
    }
  }

  return flyx::test::finish("apply_candidate_test");

}
