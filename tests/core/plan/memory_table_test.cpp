// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Frozen MemoryNeeded contract + conservative interim quote builder invariants (pure CPU, no CUDA).
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/options.h"
#include "core/plan/memory_table.h"
#include "core/plan/rank_candidates.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

// Canned backend quotes for tests: every quote explicit, nothing guessed.
flyx_load_estimate canned_estimate() {
  flyx_load_estimate e{};
  e.weights_bytes = 12ull << 30;
  e.min_runtime_bytes = 512ull << 20;
  e.session_bytes = 1ull << 30;
  e.offload_pinned_bytes = 0;
  e.offload_pageable_bytes = 2ull << 30;
  return e;
}

flyx_seq_size canned_seq() {
  flyx_seq_size s{};
  s.device = 1ull << 30;
  s.host = 2ull << 30;
  s.device_positions = 2048;
  s.strata_from = 1024;
  s.copies = 2;
  s.host_mapped = 0;
  s.qsa_round_bytes = 4096;
  s.qsa_prompt_bytes = 8192;
  s.pinned_short = 0;
  s.pinned = 0;
  return s;
}

flyx_memory_info canned_mem() {
  flyx_memory_info m{};
  m.total = 16ull << 30;
  m.free = 4ull << 30;
  m.weights = 12ull << 30;
  m.workspace = 256ull << 20;
  return m;
}

plan::InterimBackend canned_backend() {
  plan::InterimBackend b;
  b.estimate_load = []() -> std::optional<flyx_load_estimate> { return canned_estimate(); };
  b.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> { return canned_seq(); };
  b.memory = []() -> std::optional<flyx_memory_info> { return canned_mem(); };
  b.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> {
    return std::pair<uint64_t, uint64_t>{1ull << 30, 8ull << 30};
  };
  b.host_pageable_room = []() -> std::optional<uint64_t> { return 16ull << 30; };
  b.link_rate_bytes_per_ms = []() -> std::optional<double> { return 3000.0; };
  b.workspace_quotes = []() -> std::optional<std::vector<plan::LedgerQuote::Workspace>> {
    return std::vector<plan::LedgerQuote::Workspace>{{1024, 256ull << 20}, {4096, 1ull << 30}};
  };
  b.plan_facts = []() -> std::optional<flyx_plan_facts> { return flyx_plan_facts{}; };
  b.expert_cold_routes = [](int) -> std::optional<std::vector<double>> { return std::vector<double>{}; };
  return b;
}

plan::InterimQuoteRequest canned_request() {
  plan::InterimQuoteRequest r;
  r.layout = {8192, 2048, FLYX_KV_AUTO, 2, 0, 1024};
  r.gpu_layers = 8;
  r.gpu_experts_per_layer = 4;
  r.rows_per_pass = 1024;
  r.order = plan::PrefillOrder::pass_by_pass;
  r.cold_path = plan::ColdExpertPath::gpu_reads_ram;
  r.kv_full_precision_rows = 1024;
  return r;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;

  {  // Frozen contract: epoch stamping, per-level axes, borrow metadata, QSA separate from capacity.
    auto backend = canned_backend();
    plan::InterimMemoryTable table(std::move(backend));
    check(table.epoch() == 0, "table starts at epoch 0");
    table.bump_epoch();
    check(table.epoch() == 1, "bump_epoch advances the epoch");
    std::string reason;
    auto quote = table.memory_needed(canned_request(), &reason);
    check(quote.has_value(), "interim builder quotes with all backend quotes present");
    check(quote->epoch == 1, "quote is stamped with the table epoch at quote time");
    check(quote->ledger.levels.size() == 1, "single-level interim quote carries one level");
    check(quote->order.size() == 1 && quote->order[0] == plan::PrefillOrder::pass_by_pass,
          "per-level PrefillOrder carried");
    check(quote->cold_path.size() == 1 && quote->cold_path[0] == plan::ColdExpertPath::gpu_reads_ram,
          "per-level ColdExpertPath carried");
    check(quote->kv_full_precision_rows.size() == 1 && quote->kv_full_precision_rows[0] == 1024,
          "kv_full_precision_rows carried beside strata_from");
    check(quote->ledger.levels[0].strata_from == 1024, "strata_from mirrors kv_full_precision_rows value");
    check(!quote->candidate_ids.empty(), "full candidate_id issued with placement identity");
    check(quote->ledger.free_vram == (4ull << 30), "free_vram from backend memory quote");
    check(quote->ledger.host_budget.has_value(), "host budget from explicit host_pinned quote");
    // Capacity vs QSA separate books: capacity in ledger device/host, traffic in qsa_*_bytes.
    check(quote->qsa_round_bytes == 4096 && quote->qsa_prompt_bytes == 8192,
          "QSA traffic kept in its own book, not folded into capacity");
    check(quote->ledger.session.device_bytes == (1ull << 30), "session capacity from seq_size, not QSA");
    // Bridge to CandidateInputs keeps timing-matching code untouched.
    plan::StartupMeasurements m;
    m.link.bytes_per_ms = 3000.0;
    plan::CandidateWorkload w;
    w.ctx = 8192;
    w.prompt_rows = 1024;
    plan::GridSpec grid;
    grid.align = 16;
    grid.base_rows = 1024;
    grid.max_rows = 4096;
    plan::ChosenCandidate cur;
    const plan::CandidateInputs in = plan::to_candidate_inputs(*quote, m, w, grid, cur);
    check(in.ledger.levels.size() == 1, "bridge carries ledger into CandidateInputs");
    check(in.measured.link.bytes_per_ms == 3000.0, "bridge keeps L1 measurements separate from L2 quote");
    // Stale epoch: bump the table, the old quote's epoch no longer matches.
    table.bump_epoch();
    check(quote->epoch != table.epoch(), "old quote epoch is stale after bump_epoch (L4 must reject, L2 re-quotes)");
  }

  {  // Conservative refusals: missing quotes refuse, never guess.
    // Missing workspace quote for the requested rows.
    auto backend = canned_backend();
    backend.workspace_quotes = []() -> std::optional<std::vector<plan::LedgerQuote::Workspace>> {
      return std::vector<plan::LedgerQuote::Workspace>{{512, 128ull << 20}};
    };
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    check(!table.memory_needed(canned_request(), &reason), "missing workspace quote for rows refuses");
    check(!reason.empty(), "refusal names the missing quote");
  }

  {  // Missing host budget where the session needs host refuses; zero need still fits a measured zero.
    auto backend = canned_backend();
    backend.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> { return std::nullopt; };
    backend.host_pageable_room = []() -> std::optional<uint64_t> { return std::nullopt; };
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    check(!table.memory_needed(canned_request(), &reason), "host-needing quote without host budget refuses");
    // Zero host need with unknown budget: craft a zero-host seq_size.
    auto backend2 = canned_backend();
    backend2.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s = canned_seq();
      s.host = 0;
      s.pinned = 0;
      return s;
    };
    backend2.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> { return std::nullopt; };
    backend2.host_pageable_room = []() -> std::optional<uint64_t> { return std::nullopt; };
    plan::InterimMemoryTable table2(std::move(backend2));
    // The interim builder still needs a host budget decision: with zero host
    // need it may quote with nullopt host_budget (rank_candidates then fits
    // zero need against it). Accept either a quote with nullopt budget or a
    // refusal that names the budget; never a fabricated unbounded budget.
    std::string reason2;
    auto q2 = table2.memory_needed(canned_request(), &reason2);
    if (q2) {
      check(!q2->ledger.host_budget.has_value(), "unknown host budget stays unknown, never unbounded");
    } else {
      check(reason2.find("host") != std::string::npos, "zero-host refusal still names the host quote");
    }
  }

  {  // Missing estimate / seq_size / memory refuse.
    auto backend = canned_backend();
    backend.estimate_load = []() -> std::optional<flyx_load_estimate> { return std::nullopt; };
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    check(!table.memory_needed(canned_request(), &reason), "missing estimate_load refuses");
    auto backend2 = canned_backend();
    backend2.memory = []() -> std::optional<flyx_memory_info> { return std::nullopt; };
    plan::InterimMemoryTable table2(std::move(backend2));
    check(!table2.memory_needed(canned_request(), &reason), "missing memory quote refuses (never unbounded)");
  }

  {  // Capacity vs QSA accounting: host_pinned usage does not change QSA traffic.
    auto backend = canned_backend();
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    auto q = table.memory_needed(canned_request(), &reason);
    check(q.has_value(), "canned quote present for accounting check");
    if (q) {
      const uint64_t capacity = q->ledger.levels[0].device_bytes + q->ledger.levels[0].host_bytes;
      check(capacity != q->qsa_round_bytes && capacity != q->qsa_prompt_bytes,
            "capacity bytes and QSA traffic are separate books");
    }
  }

  {  // Probe upper-bound fix: tight VRAM no longer caps a capable backend at 1024.
    // Old path: prefill_chunk_for free-GB ladder (4096 from 16 GB, 2048 from
    // 8 GB, else 1024) caps 4 GiB free after weights at 1024 even where the
    // backend allows 4096. New planner bound uses capability ceilings only.
    // The old ladder's value for 4 GiB free (engine.cpp prefill_chunk_for):
    const int old_capped = 1024;  // free_gb=4 < 8, so the else branch
    (void)old_capped;
    const int fixed = plan::new_planner_prefill_cap(4096, 32768, 1024, 16);
    check(fixed == 4096, "new planner bound allows the backend's 4096-row passes on the legal grid");
    check(fixed > old_capped, "new bound is not artificially capped by the free-GB ladder");
    // Physical ceilings still hold: backend cap and fit_ctx bind, grid legalizes.
    check(plan::new_planner_prefill_cap(2048, 32768, 1024, 16) == 2048, "backend cap binds");
    check(plan::new_planner_prefill_cap(4096, 2048, 1024, 16) == 2048, "fit_ctx binds (correctness ceiling)");
    check(plan::new_planner_prefill_cap(4096, 32768, 1024, 16) % 1024 == 0, "legal lcm(base, align) grid");
    check(plan::new_planner_prefill_cap(0, 0, 1024, 16) == 0, "no context: no width");
    // Off-grid below the step is no legal width, never a fabricated off-grid value.
    check(plan::new_planner_prefill_cap(4096, 1000, 1024, 1) == 0, "below-step cap is no width, never off-grid");
    check(plan::new_planner_prefill_cap(4096, 1024, 1024, 1) == 1024, "at-step cap holds the step");
    check(plan::new_planner_prefill_cap(4096, 3000, 1024, 1) == 2048, "rounds down to the legal grid");
    check(plan::new_planner_prefill_cap(4096, 4096, 256, 64) == 4096, "lcm grid holds the backend cap");
  }

  {  // use_new_planner defaults OFF and reads the environment cleanly.
    check(!plan::use_new_planner(), "FLYX_USE_NEW_PLANNER unset: default OFF, zero behavior change");
  }

  {  // Session is not double-counted: candidate weights carry only weights
    // plus non-session runtime, never session bytes. Money is counted once.
    auto backend = canned_backend();
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    auto q = table.memory_needed(canned_request(), &reason);
    check(q.has_value(), "double-count check quotes");
    if (q) {
      // est weights 12 GiB, seq device 1 GiB, offload pinned 0, pageable 2 GiB.
      check(q->ledger.levels[0].device_bytes == (12ull << 30),
            "candidate device carries weights only, never session device");
      check(q->ledger.levels[0].host_pinned_bytes == 0, "candidate pinned is estimate only");
      check(q->ledger.levels[0].host_pageable_bytes == (2ull << 30),
            "candidate pageable is estimate only");
      check(q->ledger.session.device_bytes == (1ull << 30), "session device lives only in session");
      check(q->candidates[0].device_bytes == (12ull << 30), "per-candidate device excludes session");
      // Legacy sum bridges PR1 evidence; split fields carry the frozen truth.
      check(q->ledger.levels[0].host_bytes ==
                q->ledger.levels[0].host_pinned_bytes + q->ledger.levels[0].host_pageable_bytes,
            "legacy host sum equals split parts");
    }
  }

  {  // Pinned vs pageable bytes compare against their own rooms, never lumped.
    auto backend = canned_backend();
    backend.estimate_load = []() -> std::optional<flyx_load_estimate> {
      flyx_load_estimate e = canned_estimate();
      e.weights_bytes = 10ull << 30;
      e.offload_pinned_bytes = 1ull << 30;
      e.offload_pageable_bytes = 6ull << 30;
      return e;
    };
    backend.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s = canned_seq();
      s.device = 1ull << 30;
      s.host = 1ull << 30;
      s.pinned = 0;
      return s;
    };
    backend.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> {
      return std::pair<uint64_t, uint64_t>{1ull << 30, 16ull << 30};  // room 15 GiB pinned
    };
    backend.host_pageable_room = []() -> std::optional<uint64_t> { return 10ull << 30; };
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      m.total = 48ull << 30;
      return m;
    };
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    auto q = table.memory_needed(canned_request(), &reason);
    check(q.has_value(), "split-room quote succeeds");
    if (q) {
      check(q->pinned_host_budget && *q->pinned_host_budget == (15ull << 30), "pinned room is cap minus usage");
      check(q->pageable_host_budget && *q->pageable_host_budget == (10ull << 30), "pageable room explicit");
      check(q->candidates[0].host_pinned_bytes == (1ull << 30), "candidate pinned split");
      check(q->candidates[0].host_pageable_bytes == (6ull << 30), "candidate pageable split");
      // L3 split path: high pageable plus low pinned passes strictly per its own room.
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      auto ranked = plan::rank_candidates(*q, m, w, cur, &refused);
      check(!ranked.empty(), "split rooms fit: pinned 1 GiB in 15 GiB and pageable 7 GiB in 10 GiB ranks");
      // Tighten pageable below need: same pinned room, pageable short.
      plan::MemoryNeeded tight = *q;
      tight.pageable_host_budget = 6ull << 30;  // need 7 GiB (6 + 1 session) exceeds 6
      auto ranked2 = plan::rank_candidates(tight, m, w, cur, &refused);
      check(ranked2.empty(), "pageable short refuses even where pinned room suffices");
    }
  }

  {  // host_pinned cap == 0 is uncapped, never 0 room; cap == usage is real 0 room.
    auto uncapped = canned_backend();
    uncapped.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> {
      return std::pair<uint64_t, uint64_t>{2ull << 30, 0};  // ABI: cap 0 caps nothing
    };
    plan::InterimMemoryTable t1(std::move(uncapped));
    std::string r1;
    auto q1 = t1.memory_needed(canned_request(), &r1);
    check(q1.has_value(), "cap 0 quotes (uncapped, never 0 room)");
    if (q1) {
      check(q1->pinned_host_budget && *q1->pinned_host_budget == UINT64_MAX,
            "cap 0 leaves pinned uncapped, never 0 - usage");
    }
    auto capped = canned_backend();
    capped.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> {
      return std::pair<uint64_t, uint64_t>{100, 100};  // room 0, real cgroup limit
    };
    // Zero host need still fits measured zero room.
    capped.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s = canned_seq();
      s.device = 1ull << 30;
      s.host = 0;
      s.pinned = 0;
      return s;
    };
    capped.estimate_load = []() -> std::optional<flyx_load_estimate> {
      flyx_load_estimate e = canned_estimate();
      e.offload_pinned_bytes = 0;
      e.offload_pageable_bytes = 0;
      return e;
    };
    plan::InterimMemoryTable t2(std::move(capped));
    std::string r2;
    auto q2 = t2.memory_needed(canned_request(), &r2);
    check(q2.has_value(), "measured zero room fits zero host need");
    if (q2) check(q2->pinned_host_budget && *q2->pinned_host_budget == 0, "cap == usage is real 0 room");
  }

  {  // Directional move bytes are quoted, never hardcoded 0.
    // Non-identical placement without a move-bytes quote stays nullopt.
    auto backend = canned_backend();
    plan::InterimMemoryTable table(std::move(backend));
    auto req = canned_request();
    req.current_candidate_id = std::string("L0/E0/D0/H0/S0/R512");  // different placement
    std::string reason;
    auto q = table.memory_needed(req, &reason);
    check(q.has_value(), "non-identical without move quote still quotes (L3 refuses per direction)");
    if (q) {
      check(!q->candidates[0].download_bytes && !q->candidates[0].upload_bytes,
            "unknown move directions stay nullopt, never fabricated 0");
      check(!q->ledger.levels[0].download_bytes && !q->ledger.levels[0].upload_bytes,
            "legacy move directions stay nullopt too");
    }
    // Verified identical placement quotes explicit 0 without a callback.
    auto backend2 = canned_backend();
    plan::InterimMemoryTable table2(std::move(backend2));
    auto req2 = canned_request();
    // Compute the new id by quoting once without identity, then requote as identical.
    std::string tmp_reason;
    auto tmp = table2.memory_needed(canned_request(), &tmp_reason);
    check(tmp.has_value(), "baseline quote for identical check");
    if (tmp) {
      req2.current_candidate_id = tmp->candidates[0].candidate_id;
      std::string reason2;
      auto q2 = table2.memory_needed(req2, &reason2);
      check(q2.has_value(), "identical placement quotes");
      if (q2) {
        check(q2->candidates[0].download_bytes && *q2->candidates[0].download_bytes == 0,
              "identical placement quotes explicit 0 download");
        check(q2->candidates[0].upload_bytes && *q2->candidates[0].upload_bytes == 0,
              "identical placement quotes explicit 0 upload");
      }
    }
    // Backend move-bytes callback quotes real directional bytes.
    auto backend3 = canned_backend();
    backend3.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
        std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{1ull << 20, 2ull << 20};
    };
    plan::InterimMemoryTable table3(std::move(backend3));
    auto req3 = canned_request();
    req3.current_candidate_id = std::string("L0/E0/D0/H0/S0/R512");
    std::string reason3;
    auto q3 = table3.memory_needed(req3, &reason3);
    check(q3.has_value(), "move-bytes callback quotes");
    if (q3) {
      check(q3->candidates[0].download_bytes && *q3->candidates[0].download_bytes == (1ull << 20),
            "real download bytes quoted");
      check(q3->candidates[0].upload_bytes && *q3->candidates[0].upload_bytes == (2ull << 20),
            "real upload bytes quoted");
    }
  }

  {  // L2 enumerates legal candidates with full id plus epoch; L3 passes them
    // through unchanged without inventing IDs or expanding widths.
    auto backend = canned_backend();
    backend.host_pageable_room = []() -> std::optional<uint64_t> { return 16ull << 30; };
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      m.total = 48ull << 30;
      return m;
    };
    plan::InterimMemoryTable table(std::move(backend));
    table.bump_epoch();
    table.bump_epoch();
    const uint64_t at_epoch = table.epoch();
    plan::InterimQuoteRequest r1 = canned_request();
    r1.gpu_layers = 8;
    r1.rows_per_pass = 1024;
    plan::InterimQuoteRequest r2 = canned_request();
    r2.gpu_layers = 4;
    r2.rows_per_pass = 1024;
    std::string reason;
    auto q = table.memory_needed_many({r1, r2}, &reason);
    check(q.has_value(), "batch enumerates legal candidates");
    if (q) {
      check(q->candidates.size() == 2, "two legal candidates enumerated, not hard-coded to 1");
      check(q->candidates[0].candidate_id != q->candidates[1].candidate_id,
            "each enumerated candidate carries a unique full candidate_id");
      check(q->candidates[0].epoch == at_epoch && q->candidates[1].epoch == at_epoch,
            "each carries the table epoch");
      check(q->epoch == at_epoch, "quote carries the table epoch");
      // L3 ranks only these, passing id and epoch through unchanged.
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      // Wall quotes bound to each full id so both price without GridSpec.
      for (const auto& c : q->candidates) {
        plan::StartupMeasurements::Quote wq;
        wq.rows = 1024;
        wq.ms = 10.0;
        wq.kind = plan::StartupMeasurements::Kind::wall_end_to_end;
        wq.scope = m.scope;
        wq.candidate_id = c.candidate_id;
        wq.pass_pos = 0;
        m.quotes.push_back(wq);
      }
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 1024;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      std::vector<plan::WiderIsSlower> anomalies;
      auto ranked = plan::rank_candidates(*q, m, w, cur, &refused, &anomalies);
      check(ranked.size() == 2, "L3 ranks exactly the enumerated candidates, never expanding widths");
      if (ranked.size() == 2) {
        bool first_ok = (ranked[0].candidate_id == q->candidates[0].candidate_id ||
                         ranked[0].candidate_id == q->candidates[1].candidate_id);
        bool second_ok = (ranked[1].candidate_id == q->candidates[0].candidate_id ||
                          ranked[1].candidate_id == q->candidates[1].candidate_id);
        check(first_ok && second_ok, "L3 passes L2 candidate_ids through unchanged");
        check(ranked[0].quote_epoch == at_epoch && ranked[1].quote_epoch == at_epoch,
              "L3 passes L2 epoch through unchanged");
      }
    }
  }

  {  // Axes in the id: order, path, and borrow target make distinct ids.
    auto backend = canned_backend();
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      m.total = 48ull << 30;
      return m;
    };
    plan::InterimMemoryTable table(std::move(backend));
    plan::InterimQuoteRequest base = canned_request();
    plan::InterimQuoteRequest o_layer = base;
    o_layer.order = plan::PrefillOrder::layer_by_layer;
    plan::InterimQuoteRequest p_hybrid = base;
    p_hybrid.cold_path = plan::ColdExpertPath::gpu_and_cpu;
    plan::InterimQuoteRequest p_cpu = base;
    p_cpu.cold_path = plan::ColdExpertPath::cpu;
    plan::InterimQuoteRequest with_borrow = base;
    with_borrow.borrow_target = std::string("pages/0");
    std::string r0, r1, r2, r3, r4;
    auto q0 = table.memory_needed(base, &r0);
    auto q1 = table.memory_needed(o_layer, &r1);
    auto q2 = table.memory_needed(p_hybrid, &r2);
    auto q3 = table.memory_needed(p_cpu, &r3);
    auto q4 = table.memory_needed(with_borrow, &r4);
    check(q0 && q1 && q2 && q3 && q4, "axis-varying quotes succeed");
    if (q0 && q1 && q2 && q3 && q4) {
      const std::string id0 = q0->candidates[0].candidate_id;
      const std::string id1 = q1->candidates[0].candidate_id;
      const std::string id2 = q2->candidates[0].candidate_id;
      const std::string id3 = q3->candidates[0].candidate_id;
      const std::string id4 = q4->candidates[0].candidate_id;
      check(id0 != id1 && id0 != id2 && id0 != id3 && id0 != id4, "non-default axes change the id");
      check(id1.find("/Olayer_by_layer") != std::string::npos, "layer_by_layer encodes as /Olayer_by_layer");
      check(id1.find("/R1024") != std::string::npos, "suffix stays trailing /R rows");
      check(id2.find("/Pgpu_and_cpu") != std::string::npos, "hybrid encodes as /Pgpu_and_cpu");
      check(id3.find("/Pcpu") != std::string::npos, "cpu encodes as /Pcpu");
      check(id4.find("/Bpages_0") != std::string::npos, "borrow slash sanitizes to underscore");
      check(id0.find("/O") == std::string::npos && id0.find("/P") == std::string::npos &&
                id0.find("/B") == std::string::npos,
            "default axes keep exact PR1 L/E/D/H/S/R form");
      // L3 must not collapse axis-differing candidates as duplicates.
      plan::MemoryNeeded both = *q0;
      both.candidates.push_back(q1->candidates[0]);
      both.ledger.levels.push_back(q1->ledger.levels[0]);
      both.order.push_back(q1->order[0]);
      both.cold_path.push_back(q1->cold_path[0]);
      both.kv_full_precision_rows.push_back(q1->kv_full_precision_rows[0]);
      both.candidate_ids.push_back(q1->candidate_ids[0]);
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      for (const auto& c : both.candidates) {
        plan::StartupMeasurements::Quote wq;
        wq.rows = 1024;
        wq.ms = 10.0;
        wq.kind = plan::StartupMeasurements::Kind::wall_end_to_end;
        wq.scope = m.scope;
        wq.candidate_id = c.candidate_id;
        wq.pass_pos = 0;
        m.quotes.push_back(wq);
      }
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 1024;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      auto ranked = plan::rank_candidates(both, m, w, cur, nullptr, nullptr);
      check(ranked.size() == 2, "axis-differing candidates do not collapse");
    }
  }

  {  // CUDA pinned cap vs OS combined room: pinned cap never stands in for OS RAM.
    // (a) 2 GiB CUDA cap + 32 GiB OS + 32 GiB pageable admits 1+4, rejects 3+1.
    auto backend = canned_backend();
    backend.estimate_load = []() -> std::optional<flyx_load_estimate> {
      flyx_load_estimate e = canned_estimate();
      e.weights_bytes = 1ull << 30;
      e.offload_pinned_bytes = 1ull << 30;
      e.offload_pageable_bytes = 4ull << 30;
      return e;
    };
    backend.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s = canned_seq();
      s.device = 1ull << 30;
      s.host = 0;
      s.pinned = 0;
      return s;
    };
    backend.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> {
      return std::pair<uint64_t, uint64_t>{0, 2ull << 30};  // CUDA cap 2 GiB, empty
    };
    backend.os_host_room = []() -> std::optional<uint64_t> { return 32ull << 30; };
    backend.host_pageable_room = []() -> std::optional<uint64_t> { return 32ull << 30; };
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      m.total = 48ull << 30;
      return m;
    };
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    auto q = table.memory_needed(canned_request(), &reason);
    check(q.has_value(), "small pinned plus large pageable quotes with OS room");
    if (q) {
      check(q->pinned_host_budget && *q->pinned_host_budget == (2ull << 30), "pinned is min of CUDA cap and OS");
      check(q->total_host_budget && *q->total_host_budget == (32ull << 30), "total is OS room, not CUDA cap");
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      auto ranked = plan::rank_candidates(*q, m, w, cur, nullptr, nullptr);
      check(!ranked.empty(), "1 GiB pinned + 4 GiB pageable fits 2 GiB cap with 32 GiB OS");
      plan::MemoryNeeded tight = *q;
      tight.candidates[0].host_pinned_bytes = 3ull << 30;
      auto ranked2 = plan::rank_candidates(tight, m, w, cur, nullptr, nullptr);
      check(ranked2.empty(), "3 GiB pinned over 2 GiB CUDA cap rejects even with 32 GiB OS");
    }
    // (b) 16 GiB CUDA cap + 8 GiB OS + 8 GiB pageable rejects 6+4 via OS room.
    auto backend2 = canned_backend();
    backend2.estimate_load = []() -> std::optional<flyx_load_estimate> {
      flyx_load_estimate e = canned_estimate();
      e.weights_bytes = 1ull << 30;
      e.offload_pinned_bytes = 6ull << 30;
      e.offload_pageable_bytes = 4ull << 30;
      return e;
    };
    backend2.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s = canned_seq();
      s.device = 1ull << 30;
      s.host = 0;
      s.pinned = 0;
      return s;
    };
    backend2.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> {
      return std::pair<uint64_t, uint64_t>{0, 16ull << 30};
    };
    backend2.os_host_room = []() -> std::optional<uint64_t> { return 8ull << 30; };
    backend2.host_pageable_room = []() -> std::optional<uint64_t> { return 8ull << 30; };
    backend2.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      m.total = 48ull << 30;
      return m;
    };
    plan::InterimMemoryTable table2(std::move(backend2));
    std::string reason2;
    auto q2 = table2.memory_needed(canned_request(), &reason2);
    check(q2.has_value(), "OS-capped quote succeeds at L2");
    if (q2) {
      check(q2->pinned_host_budget && *q2->pinned_host_budget == (8ull << 30),
            "pinned is min of 16 GiB cap and 8 GiB OS");
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      auto ranked = plan::rank_candidates(*q2, m, w, cur, nullptr, nullptr);
      check(ranked.empty(), "6 GiB pinned + 4 GiB pageable rejects via 8 GiB OS room");
    }
  }

  {  // Frozen overload small fixes: empty id, unsplit session, and no silent skips.
    plan::MemoryNeeded need;
    need.epoch = 5;
    need.ledger.free_vram = 32ull << 30;
    need.ledger.session.device_bytes = 1ull << 30;
    need.ledger.session.host_pinned_bytes = 0;
    need.ledger.session.host_pageable_bytes = 1ull << 30;
    need.pinned_host_budget = 16ull << 30;
    need.pageable_host_budget = 16ull << 30;
    need.total_host_budget = 32ull << 30;
    plan::MemoryNeeded::CandidateQuote bad;
    bad.candidate_id = "";
    bad.epoch = 5;
    bad.rows_per_pass = 1024;
    bad.workspace_bytes = 0;
    bad.device_bytes = 1ull << 30;
    need.candidates = {bad};
    plan::StartupMeasurements m;
    m.link.bytes_per_ms = 3000.0;
    plan::CandidateWorkload w;
    w.ctx = 8192;
    plan::ChosenCandidate cur;
    std::vector<plan::RejectedCandidate> refused;
    check(plan::rank_candidates(need, m, w, cur, &refused).empty(), "empty candidate_id ranks nothing");
    check(!refused.empty() && refused[0].reason.find("empty candidate_id") != std::string::npos,
          "empty id refuses explicitly");
    plan::MemoryNeeded unsplit;
    unsplit.epoch = 5;
    unsplit.ledger.free_vram = 32ull << 30;
    unsplit.ledger.session.device_bytes = 1ull << 30;
    unsplit.ledger.session.host_bytes = 2ull << 30;
    unsplit.ledger.session.host_pinned_bytes = 0;
    unsplit.ledger.session.host_pageable_bytes = 0;
    unsplit.pinned_host_budget = 16ull << 30;
    unsplit.pageable_host_budget = 16ull << 30;
    plan::MemoryNeeded::CandidateQuote good;
    good.candidate_id = "L8/E4/D2048/H0/S1024/R1024";
    good.epoch = 5;
    good.rows_per_pass = 1024;
    good.device_bytes = 1ull << 30;
    unsplit.candidates = {good};
    std::vector<plan::RejectedCandidate> refused2;
    check(plan::rank_candidates(unsplit, m, w, cur, &refused2).empty(), "unsplit session ranks nothing");
    check(!refused2.empty() && refused2[0].reason.find("unsplit") != std::string::npos,
          "unsplit session refuses explicitly");
  }

  {  // kv_full_precision_rows alias: both spellings parse to the same switch,
    // last value wins across both, unknown keys stay distinct (backend fails
    // them loudly; the alias helpers never swallow them).
    using interfaces::backend_opt_get;
    using interfaces::backend_opt_get_switch;
    using interfaces::backend_opt_strip_switch;
    check(backend_opt_get_switch("strata_from=1024") == "1024", "strata_from parses as the switch");
    check(backend_opt_get_switch("kv_full_precision_rows=1024") == "1024",
          "kv_full_precision_rows parses as the same switch");
    check(backend_opt_get_switch("strata_from=512,kv_full_precision_rows=1024") == "1024",
          "last value wins across both spellings (new spelling last)");
    check(backend_opt_get_switch("kv_full_precision_rows=512,strata_from=1024") == "1024",
          "last value wins across both spellings (old spelling last)");
    check(backend_opt_get_switch("").empty(), "no switch: empty, never a default");
    check(backend_opt_get_switch("unknown_key=1").empty(), "unknown keys are not a switch (backend fails them)");
    check(backend_opt_get("unknown_key=1", "unknown_key") == "1", "unknown keys still parse distinctly");
    check(backend_opt_strip_switch("strata_from=1024,other=1") == "other=1", "strip removes old spelling");
    check(backend_opt_strip_switch("kv_full_precision_rows=1024,other=1") == "other=1",
          "strip removes new spelling");
    check(backend_opt_strip_switch("strata_from=1,kv_full_precision_rows=2,other=1") == "other=1",
          "strip removes both spellings");
  }

  return flyx::test::finish("memory_table_test");
}
