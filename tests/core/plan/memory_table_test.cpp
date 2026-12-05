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
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    check(!table.memory_needed(canned_request(), &reason), "host-needing quote without host budget refuses");
    // Zero host need with unknown budget: craft a zero-host seq_size.
    auto backend2 = canned_backend();
    backend2.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s = canned_seq();
      s.host = 0;
      return s;
    };
    backend2.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> { return std::nullopt; };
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
  }

  {  // use_new_planner defaults OFF and reads the environment cleanly.
    check(!plan::use_new_planner(), "FLYX_USE_NEW_PLANNER unset: default OFF, zero behavior change");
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
