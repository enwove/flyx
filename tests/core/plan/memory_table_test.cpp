// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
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
  b.workspace_quotes = []() -> std::optional<std::vector<plan::MemoryNeeded::Workspace>> {
    return std::vector<plan::MemoryNeeded::Workspace>{{1024, 256ull << 20}, {4096, 1ull << 30}};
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
  r.return_bytes = 1ull << 30;
  return r;
}

}  // namespace

bool refused_with(const std::vector<plan::RejectedCandidate>& refused, const std::string& want) {
  for (const auto& f : refused)
    if (f.reason.find(want) != std::string::npos) return true;
  return false;
}

int main() {
  flyx::test::print_passes = true;

  {  // Frozen contract.
    auto backend = canned_backend();
    plan::InterimMemoryTable table(std::move(backend));
    check(table.epoch() == 0, "table starts at epoch 0");
    table.bump_epoch();
    check(table.epoch() == 1, "bump_epoch advances the epoch");
    std::string reason;
    auto quote = table.memory_needed(canned_request(), &reason);
    check(quote.has_value(), "interim builder quotes with all backend quotes present");
    check(quote->epoch == 1, "quote is stamped with the table epoch at quote time");
    check(quote->candidates.size() == 1, "single candidate enumerated");
    check(quote->candidates[0].order == plan::PrefillOrder::pass_by_pass, "per-candidate order carried");
    check(quote->candidates[0].cold_path == plan::ColdExpertPath::gpu_reads_ram, "per-candidate path carried");
    check(quote->candidates[0].kv_full_precision_rows == 1024, "kv_full_precision_rows carried");
    check(!quote->candidates[0].candidate_id.empty(), "full candidate_id issued");
    check(quote->free_vram == (4ull << 30), "free_vram from backend memory quote");
    check(quote->pinned_host_budget.has_value(), "pinned budget from explicit host_pinned quote");
    check(quote->candidates[0].qsa_round_bytes && *quote->candidates[0].qsa_round_bytes == 4096 &&
              quote->candidates[0].qsa_prompt_bytes && *quote->candidates[0].qsa_prompt_bytes == 8192,
          "QSA traffic kept in its own optional book");
    check(quote->candidates[0].session.device_bytes == (1ull << 30), "per-candidate session bill");
    check(quote->candidates[0].max_ctx == 8192, "per-candidate max_ctx from layout");
    check(quote->candidates[0].return_bytes && *quote->candidates[0].return_bytes == (1ull << 30),
          "per-candidate return_bytes quoted");
    table.bump_epoch();
    check(quote->epoch != table.epoch(), "old quote epoch is stale after bump_epoch");
  }

  {  // Conservative refusals.
    auto backend = canned_backend();
    backend.workspace_quotes = []() -> std::optional<std::vector<plan::MemoryNeeded::Workspace>> {
      return std::vector<plan::MemoryNeeded::Workspace>{{512, 128ull << 20}};
    };
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    check(!table.memory_needed(canned_request(), &reason), "missing workspace quote for rows refuses");
    check(!reason.empty(), "refusal names the missing quote");
  }

  {  // Missing host budget refuses; zero need fits.
    auto backend = canned_backend();
    backend.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> { return std::nullopt; };
    backend.host_pageable_room = []() -> std::optional<uint64_t> { return std::nullopt; };
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    check(!table.memory_needed(canned_request(), &reason), "host-needing quote without host budget refuses");
    auto backend2 = canned_backend();
    backend2.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s = canned_seq();
      s.host = 0;
      s.pinned = 0;
      return s;
    };
    backend2.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> { return std::nullopt; };
    backend2.host_pageable_room = []() -> std::optional<uint64_t> { return std::nullopt; };
    backend2.estimate_load = []() -> std::optional<flyx_load_estimate> {
      flyx_load_estimate e = canned_estimate();
      e.offload_pinned_bytes = 0;
      e.offload_pageable_bytes = 0;
      return e;
    };
    plan::InterimMemoryTable table2(std::move(backend2));
    std::string reason2;
    auto q2 = table2.memory_needed(canned_request(), &reason2);
    if (q2) {
      check(!q2->pinned_host_budget.has_value(), "unknown host budget stays unknown");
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
    check(!table2.memory_needed(canned_request(), &reason), "missing memory quote refuses");
  }

  {  // Probe upper-bound fix.
    check(plan::new_planner_prefill_cap(4096, 32768, 1024, 16) == 4096, "new planner bound allows 4096-row passes");
    check(plan::new_planner_prefill_cap(2048, 32768, 1024, 16) == 2048, "backend cap binds");
    check(plan::new_planner_prefill_cap(4096, 2048, 1024, 16) == 2048, "fit_ctx binds");
    check(plan::new_planner_prefill_cap(4096, 32768, 1024, 16) % 1024 == 0, "legal lcm grid");
    check(plan::new_planner_prefill_cap(0, 0, 1024, 16) == 0, "no context: no width");
    check(plan::new_planner_prefill_cap(4096, 1000, 1024, 1) == 0, "below-step cap is no width");
    check(plan::new_planner_prefill_cap(4096, 1024, 1024, 1) == 1024, "at-step cap holds the step");
    check(plan::new_planner_prefill_cap(4096, 3000, 1024, 1) == 2048, "rounds down to the legal grid");
    check(plan::new_planner_prefill_cap(4096, 4096, 256, 64) == 4096, "lcm grid holds the backend cap");
  }

  {  // use_new_planner defaults OFF.
    check(!plan::use_new_planner(), "FLYX_USE_NEW_PLANNER unset: default OFF");
  }

  {  // Money counted once per candidate.
    auto backend = canned_backend();
    plan::InterimMemoryTable table(std::move(backend));
    std::string reason;
    auto q = table.memory_needed(canned_request(), &reason);
    check(q.has_value(), "double-count check quotes");
    if (q) {
      check(q->candidates[0].device_bytes == (12ull << 30), "candidate device carries weights only");
      check(q->candidates[0].host_pinned_bytes == 0, "candidate pinned is estimate only");
      check(q->candidates[0].host_pageable_bytes == (2ull << 30), "candidate pageable is estimate only");
      check(q->candidates[0].session.device_bytes == (1ull << 30), "session device lives only in session");
    }
  }

  {  // Split rooms.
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
      return std::pair<uint64_t, uint64_t>{1ull << 30, 16ull << 30};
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
      // Fresh load with no current: explicit zero moves to rank (unknown would refuse).
      for (auto& c : q->candidates) {
        c.download_bytes = 0;
        c.upload_bytes = 0;
      }
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> split_refused;
      auto ranked = plan::rank_candidates(*q, m, w, cur, &split_refused, nullptr);
      if (ranked.empty()) {
        std::string why;
        for (const auto& f : split_refused) why += f.reason + " | ";
        check(false, std::string("split rooms fit and rank (refused: ") + why + ")");
      } else {
        check(true, "split rooms fit and rank");
      }
      plan::MemoryNeeded tight = *q;
      tight.pageable_host_budget = 6ull << 30;
      auto ranked2 = plan::rank_candidates(tight, m, w, cur, nullptr, nullptr);
      check(ranked2.empty(), "pageable short refuses");
    }
  }

  {  // Cap 0 uncapped, cap==usage zero.
    auto uncapped = canned_backend();
    uncapped.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> {
      return std::pair<uint64_t, uint64_t>{2ull << 30, 0};
    };
    uncapped.host_pageable_room = []() -> std::optional<uint64_t> { return 16ull << 30; };
    uncapped.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s = canned_seq();
      s.host = 0;
      s.pinned = 0;
      return s;
    };
    uncapped.estimate_load = []() -> std::optional<flyx_load_estimate> {
      flyx_load_estimate e = canned_estimate();
      e.offload_pinned_bytes = 0;
      e.offload_pageable_bytes = 0;
      return e;
    };
    plan::InterimMemoryTable t1(std::move(uncapped));
    std::string r1;
    auto q1 = t1.memory_needed(canned_request(), &r1);
    check(q1.has_value(), "cap 0 quotes uncapped");
    if (q1) check(q1->pinned_host_budget && *q1->pinned_host_budget == UINT64_MAX, "cap 0 uncapped");
    auto capped = canned_backend();
    capped.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> {
      return std::pair<uint64_t, uint64_t>{100, 100};
    };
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
    check(q2.has_value(), "measured zero room fits zero need");
  }

  {  // Directional move bytes.
    auto backend = canned_backend();
    plan::InterimMemoryTable table(std::move(backend));
    auto req = canned_request();
    req.current_candidate_id = std::string("L0/E0/D0/H0/S0/R512");
    std::string reason;
    auto q = table.memory_needed(req, &reason);
    check(q.has_value(), "non-identical without move quote still quotes");
    if (q) check(!q->candidates[0].download_bytes && !q->candidates[0].upload_bytes, "unknown stays nullopt");
    auto backend2 = canned_backend();
    plan::InterimMemoryTable table2(std::move(backend2));
    std::string tmp_reason;
    auto tmp = table2.memory_needed(canned_request(), &tmp_reason);
    check(tmp.has_value(), "baseline quote for identical check");
    if (tmp) {
      auto req2 = canned_request();
      req2.current_candidate_id = tmp->candidates[0].candidate_id;
      auto q2 = table2.memory_needed(req2, nullptr);
      check(q2.has_value(), "identical placement quotes");
      if (q2) {
        check(q2->candidates[0].download_bytes && *q2->candidates[0].download_bytes == 0, "identical 0 download");
        check(q2->candidates[0].upload_bytes && *q2->candidates[0].upload_bytes == 0, "identical 0 upload");
      }
    }
    auto backend3 = canned_backend();
    backend3.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
        std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{1ull << 20, 2ull << 20};
    };
    plan::InterimMemoryTable table3(std::move(backend3));
    auto req3 = canned_request();
    req3.current_candidate_id = std::string("L0/E0/D0/H0/S0/R512");
    auto q3 = table3.memory_needed(req3, nullptr);
    check(q3.has_value(), "move-bytes callback quotes");
    if (q3) {
      check(q3->candidates[0].download_bytes && *q3->candidates[0].download_bytes == (1ull << 20),
            "real download quoted");
      check(q3->candidates[0].upload_bytes && *q3->candidates[0].upload_bytes == (2ull << 20),
            "real upload quoted");
    }
  }

  {  // Batch enumeration.
    auto backend = canned_backend();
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
    r1.order = plan::PrefillOrder::pass_by_pass;
    plan::InterimQuoteRequest r2 = canned_request();
    r2.gpu_layers = 8;
    r2.order = plan::PrefillOrder::layer_by_layer;
    std::string reason;
    auto q = table.memory_needed_many({r1, r2}, &reason);
    check(q.has_value(), "batch enumerates legal candidates");
    if (q) {
      check(q->candidates.size() == 2, "two legal candidates enumerated");
      check(q->candidates[0].candidate_id != q->candidates[1].candidate_id, "unique full ids");
      check(q->candidates[0].epoch == at_epoch, "each carries the table epoch");
      for (auto& c : q->candidates) {
        c.download_bytes = 0;
        c.upload_bytes = 0;
      }
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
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
      auto ranked = plan::rank_candidates(*q, m, w, cur, nullptr, nullptr);
      check(ranked.size() == 2, "L3 ranks exactly the enumerated candidates");
    }
  }

  {  // Per-candidate session bills: 1 vs 100 with free 50.
    plan::MemoryNeeded need;
    need.epoch = 0;
    need.free_vram = 50;
    need.pinned_host_budget = 16ull << 30;
    need.pageable_host_budget = 16ull << 30;
    need.workspace = {{1024, 0}};
    plan::MemoryNeeded::CandidateQuote ca;
    ca.candidate_id = plan::format_candidate_id(8, 4, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
    ca.epoch = 0;
    ca.rows_per_pass = 1024;
    ca.max_ctx = 8192;
    ca.session.device_bytes = 1;
    ca.qsa_round_bytes = 0;
    ca.qsa_prompt_bytes = 0;
    ca.download_bytes = 0;
    ca.upload_bytes = 0;
    plan::MemoryNeeded::CandidateQuote cb = ca;
    cb.candidate_id = plan::format_candidate_id(4, 4, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
    cb.session.device_bytes = 100;
    need.candidates = {ca, cb};
    plan::StartupMeasurements m;
    m.link.bytes_per_ms = 3000.0;
    m.link.shrink.bytes_per_ms = 3000.0;
    m.link.grow.bytes_per_ms = 3000.0;
    plan::CandidateWorkload w;
    w.ctx = 8192;
    w.prompt_rows = 0;
    w.decode_tokens = 0;
    plan::ChosenCandidate cur;
    auto ranked = plan::rank_candidates(need, m, w, cur, nullptr, nullptr);
    check(ranked.size() == 1 && ranked[0].candidate_id == ca.candidate_id,
          "per-candidate session: 1-byte fits 50 free, 100-byte does not");
  }

  {  // End-to-end per-candidate session via memory_needed_many: seq_size varies per request.
    auto backend = canned_backend();
    backend.estimate_load = []() -> std::optional<flyx_load_estimate> {
      flyx_load_estimate e = canned_estimate();
      e.weights_bytes = 0;
      e.offload_pinned_bytes = 0;
      e.offload_pageable_bytes = 0;
      return e;
    };
    backend.seq_size = [](const flyx_seq_layout& layout) -> std::optional<flyx_seq_size> {
      flyx_seq_size s = canned_seq();
      s.host = 0;
      s.pinned = 0;
      s.qsa_round_bytes = 0;
      s.qsa_prompt_bytes = 0;
      if (layout.max_ctx == 8192) {
        s.device = 1;
      } else {
        s.device = 100;
      }
      return s;
    };
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 50;
      m.total = 64;
      return m;
    };
    backend.workspace_quotes = []() -> std::optional<std::vector<plan::MemoryNeeded::Workspace>> {
      return std::vector<plan::MemoryNeeded::Workspace>{{1024, 0}};
    };
    backend.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
        std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0, 0};
    };
    plan::InterimMemoryTable table(std::move(backend));
    plan::InterimQuoteRequest ra = canned_request();
    ra.layout.max_ctx = 8192;
    ra.rows_per_pass = 1024;
    ra.return_bytes = std::nullopt;
    plan::InterimQuoteRequest rb = canned_request();
    rb.layout.max_ctx = 16384;
    rb.rows_per_pass = 1024;
    rb.return_bytes = std::nullopt;
    std::string reason;
    auto q = table.memory_needed_many({ra, rb}, &reason);
    check(q.has_value(), "memory_needed_many quotes per-candidate sessions end-to-end");
    if (q) {
      check(q->candidates.size() == 2, "two per-candidate sessions enumerated");
      check(q->candidates[0].session.device_bytes == 1 && q->candidates[1].session.device_bytes == 100,
            "each candidate carries its own session bill, never shared");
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
      check(ranked.size() == 1 && ranked[0].candidate_id == q->candidates[0].candidate_id,
            "end-to-end: 1-byte session ranks, 100-byte refused as over device budget");
      check(refused_with(refused, "over device budget"), "over-budget session refused explicitly");
    }
    // Per-candidate pinned vs pageable differing across two requests.
    auto backend2 = canned_backend();
    backend2.estimate_load = []() -> std::optional<flyx_load_estimate> {
      flyx_load_estimate e = canned_estimate();
      e.weights_bytes = 0;
      e.offload_pinned_bytes = 0;
      e.offload_pageable_bytes = 0;
      return e;
    };
    backend2.seq_size = [](const flyx_seq_layout& layout) -> std::optional<flyx_seq_size> {
      flyx_seq_size s = canned_seq();
      s.device = 0;
      s.qsa_round_bytes = 0;
      s.qsa_prompt_bytes = 0;
      if (layout.max_ctx == 8192) {
        s.host = 2ull << 30;
        s.pinned = 1ull << 30;
      } else {
        s.host = 20ull << 30;
        s.pinned = 1ull << 30;
      }
      return s;
    };
    backend2.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      m.total = 48ull << 30;
      return m;
    };
    backend2.workspace_quotes = []() -> std::optional<std::vector<plan::MemoryNeeded::Workspace>> {
      return std::vector<plan::MemoryNeeded::Workspace>{{1024, 0}};
    };
    backend2.host_pinned = []() -> std::optional<std::pair<uint64_t, uint64_t>> {
      return std::pair<uint64_t, uint64_t>{0, 16ull << 30};
    };
    backend2.host_pageable_room = []() -> std::optional<uint64_t> { return 10ull << 30; };
    backend2.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
        std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0, 0};
    };
    plan::InterimMemoryTable table2(std::move(backend2));
    plan::InterimQuoteRequest pa = canned_request();
    pa.layout.max_ctx = 8192;
    plan::InterimQuoteRequest pb = canned_request();
    pb.layout.max_ctx = 16384;
    std::string reason2;
    auto q2 = table2.memory_needed_many({pa, pb}, &reason2);
    check(q2.has_value(), "pinned vs pageable per-candidate sessions quote");
    if (q2) {
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      auto ranked2 = plan::rank_candidates(*q2, m, w, cur, nullptr, nullptr);
      check(ranked2.size() == 1, "pageable differing sessions rank only the fitting one");
    }
  }

  {  // Lossless borrow encoding: a/b vs a_b vs a%2Fb are three distinct ids.
    auto backend = canned_backend();
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      m.total = 48ull << 30;
      return m;
    };
    plan::InterimMemoryTable t(std::move(backend));
    plan::InterimQuoteRequest ra = canned_request();
    ra.borrow_target = std::string("a/b");
    plan::InterimQuoteRequest rb = canned_request();
    rb.borrow_target = std::string("a_b");
    plan::InterimQuoteRequest rc = canned_request();
    rc.borrow_target = std::string("a%2Fb");
    std::string xa, xb, xc;
    auto qa = t.memory_needed(ra, &xa);
    auto qb = t.memory_needed(rb, &xb);
    auto qc = t.memory_needed(rc, &xc);
    check(qa && qb && qc, "borrow-varying quotes succeed");
    if (qa && qb && qc) {
      const std::string ida = qa->candidates[0].candidate_id;
      const std::string idb = qb->candidates[0].candidate_id;
      const std::string idc = qc->candidates[0].candidate_id;
      check(ida.find("/Ba%2Fb/") != std::string::npos, "a/b encodes as /Ba%2Fb/");
      check(idb.find("/Ba_b/") != std::string::npos, "a_b encodes as /Ba_b/");
      check(idc.find("/Ba%252Fb/") != std::string::npos, "a%2Fb encodes as /Ba%252Fb/");
      check(ida != idb && ida != idc && idb != idc, "borrow variants are three distinct ids");
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.workspace = {{1024, 256ull << 20}};
      need.candidates = {qa->candidates[0], qb->candidates[0], qc->candidates[0]};
      for (auto& c : need.candidates) {
        c.download_bytes = 0;
        c.upload_bytes = 0;
      }
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      for (const auto& c : need.candidates) {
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
      std::vector<plan::RejectedCandidate> borrow_refused;
      auto ranked = plan::rank_candidates(need, m, w, cur, &borrow_refused, nullptr);
      if (ranked.size() != 3) {
        std::string why;
        for (const auto& f : borrow_refused) why += f.candidate_id + ":" + f.reason + " | ";
        check(false, std::string("borrow variants preserve all three with zero dedup (refused: ") + why + ")");
      } else {
        check(true, "borrow variants preserve all three with zero dedup");
      }
    }
  }

  {  // CUDA pinned cap vs OS combined room.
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
      return std::pair<uint64_t, uint64_t>{0, 2ull << 30};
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
      check(q->total_host_budget && *q->total_host_budget == (32ull << 30), "total is OS room");
      for (auto& c : q->candidates) {
        c.download_bytes = 0;
        c.upload_bytes = 0;
      }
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
      check(ranked2.empty(), "3 GiB pinned over 2 GiB CUDA cap rejects");
    }
  }

  {  // Empty candidate_id refuses.
    plan::MemoryNeeded need;
    need.epoch = 5;
    need.free_vram = 32ull << 30;
    need.pinned_host_budget = 16ull << 30;
    need.pageable_host_budget = 16ull << 30;
    need.workspace = {{1024, 0}};
    plan::MemoryNeeded::CandidateQuote bad;
    bad.candidate_id = "";
    bad.epoch = 5;
    bad.rows_per_pass = 1024;
    bad.max_ctx = 8192;
    bad.device_bytes = 1ull << 30;
    bad.session.device_bytes = 0;
    bad.qsa_round_bytes = 0;
    bad.qsa_prompt_bytes = 0;
    bad.download_bytes = 0;
    bad.upload_bytes = 0;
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
  }

  {  // QSA unknown vs explicit zero (shape with sink > 0).
    // Craft a shape with sink>0 via qsa_keep/group: sink = (1+1)*8 = 16.
    plan::JointShape qs;
    qs.qsa_keep = 1;
    qs.qsa_group = 8;
    qs.qsa_sink();  // 16 > 0
    auto make_qsa_need = [&](std::optional<uint64_t> qr, std::optional<uint64_t> qp) {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.shape = qs;
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.workspace = {{1024, 0}};
      plan::MemoryNeeded::CandidateQuote c;
      c.candidate_id = plan::format_candidate_id(8, 4, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
      c.epoch = 0;
      c.rows_per_pass = 1024;
      c.max_ctx = 8192;
      c.workspace_bytes = 0;
      c.device_bytes = 1ull << 30;
      c.session.device_bytes = 0;
      c.qsa_round_bytes = qr;
      c.qsa_prompt_bytes = qp;
      c.download_bytes = 0;
      c.upload_bytes = 0;
      need.candidates = {c};
      return need;
    };
    {
      plan::MemoryNeeded need = make_qsa_need(std::nullopt, std::nullopt);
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
      check(plan::rank_candidates(need, m, w, cur, &refused).empty(), "QSA nullopt with sink refuses");
      check(!refused.empty() && refused[0].reason.find("no QSA traffic quote") != std::string::npos,
            "QSA unknown refuses explicitly");
    }
    {
      plan::MemoryNeeded need = make_qsa_need(uint64_t{0}, uint64_t{0});
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      auto ranked = plan::rank_candidates(need, m, w, cur, nullptr, nullptr);
      check(!ranked.empty(), "explicit QSA zero uses 0 traffic and ranks");
    }
  }

  {  // Absent current must not skip move pricing.
    auto make_move_need = [&](std::optional<uint64_t> down, std::optional<uint64_t> up) {
      plan::MemoryNeeded need;
      need.epoch = 0;
      need.shape = plan::JointShape{};
      need.free_vram = 32ull << 30;
      need.pinned_host_budget = 16ull << 30;
      need.pageable_host_budget = 16ull << 30;
      need.workspace = {{1024, 0}};
      plan::MemoryNeeded::CandidateQuote c;
      c.candidate_id = plan::format_candidate_id(8, 4, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
      c.epoch = 0;
      c.rows_per_pass = 1024;
      c.max_ctx = 8192;
      c.workspace_bytes = 0;
      c.device_bytes = 1ull << 30;
      c.qsa_round_bytes = 0;
      c.qsa_prompt_bytes = 0;
      c.download_bytes = down;
      c.upload_bytes = up;
      need.candidates = {c};
      return need;
    };
    {
      plan::MemoryNeeded need = make_move_need(std::nullopt, std::nullopt);
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;  // absent
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(need, m, w, cur, &refused).empty(), "absent current with nullopt refuses");
      check(!refused.empty() && refused[0].reason.find("no transition quote") != std::string::npos,
            "absent current nullopt refuses explicitly");
    }
    {
      plan::MemoryNeeded need = make_move_need(uint64_t{0}, uint64_t{0});
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      auto ranked = plan::rank_candidates(need, m, w, cur, nullptr, nullptr);
      check(!ranked.empty() && ranked[0].switch_ms == 0, "absent current with explicit 0 prices 0 and ranks");
    }
    {
      plan::MemoryNeeded need = make_move_need(uint64_t{1ull << 20}, uint64_t{2ull << 20});
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      auto ranked = plan::rank_candidates(need, m, w, cur, nullptr, nullptr);
      check(!ranked.empty() && ranked[0].switch_ms > 0, "absent current with nonzero quotes prices moves");
    }
    {
      plan::MemoryNeeded need = make_move_need(uint64_t{1ull << 20}, uint64_t{2ull << 20});
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 0;  // missing shrink rate
      m.link.grow.bytes_per_ms = 3000.0;
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      std::vector<plan::RejectedCandidate> refused;
      check(plan::rank_candidates(need, m, w, cur, &refused).empty(), "missing direction rate refuses");
      check(!refused.empty() && refused[0].reason.find("no measured page rate") != std::string::npos,
            "missing rate refuses explicitly");
    }
  }

  {  // kv_full_precision_rows alias.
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
    check(backend_opt_get_switch("unknown_key=1").empty(), "unknown keys are not a switch");
    check(backend_opt_get("unknown_key=1", "unknown_key") == "1", "unknown keys still parse distinctly");
    check(backend_opt_strip_switch("strata_from=1024,other=1") == "other=1", "strip removes old spelling");
    check(backend_opt_strip_switch("kv_full_precision_rows=1024,other=1") == "other=1",
          "strip removes new spelling");
  }

  {  // L2 layout max_ctx <= 0 refuses; L3 quote coverage & epoch match.
    auto backend = canned_backend();
    plan::InterimMemoryTable table(std::move(backend));
    auto bad_req = canned_request();
    bad_req.layout.max_ctx = 0;
    std::string bad_reason;
    check(!table.memory_needed(bad_req, &bad_reason), "L2 refuses layout.max_ctx <= 0");
    check(bad_reason.find("max_ctx <= 0") != std::string::npos, "L2 max_ctx <= 0 refusal explains why");

    plan::MemoryNeeded need;
    need.epoch = 5;
    need.free_vram = 32ull << 30;
    need.pinned_host_budget = 16ull << 30;
    need.pageable_host_budget = 16ull << 30;
    need.workspace = {{512, 0}};
    plan::MemoryNeeded::CandidateQuote qa;
    qa.candidate_id = plan::format_candidate_id(8, 4, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
    qa.epoch = 5;
    qa.rows_per_pass = 512;
    qa.max_ctx = 512;
    qa.download_bytes = 0;
    qa.upload_bytes = 0;
    plan::MemoryNeeded::CandidateQuote qb = qa;
    qb.candidate_id = plan::format_candidate_id(4, 4, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
    qb.epoch = 4;
    need.candidates = {qa, qb};
    plan::StartupMeasurements m;
    m.link.bytes_per_ms = 3000.0;
    plan::CandidateWorkload w;
    w.ctx = 512;
    plan::ChosenCandidate cur;
    std::vector<plan::RejectedCandidate> refused;
    auto ranked = plan::rank_candidates(need, m, w, cur, &refused);
    check(ranked.size() == 1 && ranked[0].candidate_id == qa.candidate_id,
          "epoch-matched candidate A ranks while stale candidate B is refused");
    check(refused_with(refused, "candidate epoch != MemoryNeeded snapshot epoch"),
          "epoch mismatch refuses with clear reason");
  }

  {  // Wall sample tagged with executed plan width /R1024 and rows=512 at pass_pos=0:
    // never prices /R512 (missing timing evidence) and does price /R1024 on a 512-row prompt.
    plan::MemoryNeeded need;
    need.epoch = 1;
    need.free_vram = 32ull << 30;
    need.pinned_host_budget = 16ull << 30;
    need.pageable_host_budget = 16ull << 30;
    need.workspace = {{512, 0}, {1024, 0}};
    plan::MemoryNeeded::CandidateQuote c512;
    c512.candidate_id = plan::format_candidate_id(8, 4, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                  plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 512);
    c512.epoch = 1;
    c512.rows_per_pass = 512;
    c512.max_ctx = 8192;
    c512.download_bytes = 0;
    c512.upload_bytes = 0;
    plan::MemoryNeeded::CandidateQuote c1024 = c512;
    c1024.candidate_id = plan::format_candidate_id(8, 4, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                   plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
    c1024.rows_per_pass = 1024;
    need.candidates = {c512, c1024};

    plan::StartupMeasurements m;
    m.link.bytes_per_ms = 3000.0;
    m.link.shrink.bytes_per_ms = 3000.0;
    m.link.grow.bytes_per_ms = 3000.0;
    plan::StartupMeasurements::Quote wq;
    wq.rows = 512;
    wq.ms = 12.5;
    wq.kind = plan::StartupMeasurements::Kind::wall_end_to_end;
    wq.scope = m.scope;
    wq.candidate_id = c1024.candidate_id;  // /R1024 (executed plan width)
    wq.pass_pos = 0;
    m.quotes.push_back(wq);

    plan::CandidateWorkload w;
    w.ctx = 8192;
    w.prompt_start = 0;
    w.prompt_rows = 512;
    w.decode_tokens = 0;
    plan::ChosenCandidate cur;
    std::vector<plan::RejectedCandidate> refused;
    auto ranked = plan::rank_candidates(need, m, w, cur, &refused);
    check(ranked.size() == 1 && ranked[0].candidate_id == c1024.candidate_id && ranked[0].prefill_ms &&
              *ranked[0].prefill_ms == 12.5,
          "/R1024 wall sample with rows=512 prices /R1024 on a 512-row prompt");
    check(refused.size() == 1 && refused[0].candidate_id == c512.candidate_id &&
              refused[0].reason.find("no timing evidence") != std::string::npos,
          "/R1024 wall sample never prices /R512");
  }

  {  // L3/L4 shared pre-open & return-fence feasibility rule.
    auto make_preopen_need = [&](uint64_t free_vram, int committed_sessions, uint64_t sess_dev, uint64_t sess_pin,
                                 uint64_t sess_pg, std::optional<uint64_t> return_bytes, bool pre_open = true) {
      plan::MemoryNeeded need;
      need.epoch = 1;
      need.free_vram = free_vram;
      need.pinned_host_budget = 1000;
      need.pageable_host_budget = 1000;
      need.workspace = {{1024, 0}};
      plan::MemoryNeeded::CandidateQuote q;
      q.candidate_id = plan::format_candidate_id(8, 4, 0, 0, 0, plan::PrefillOrder::pass_by_pass,
                                                 plan::ColdExpertPath::gpu_reads_ram, std::nullopt, 1024);
      q.epoch = 1;
      q.rows_per_pass = 1024;
      q.max_ctx = 8192;
      q.pre_open = pre_open;
      q.committed_sessions = committed_sessions;
      q.session.device_bytes = sess_dev;
      q.session.host_pinned_bytes = sess_pin;
      q.session.host_pageable_bytes = sess_pg;
      q.return_bytes = return_bytes;
      q.download_bytes = 0;
      q.upload_bytes = 0;
      need.candidates = {q};
      return need;
    };
    plan::StartupMeasurements m;
    m.link.bytes_per_ms = 3000.0;
    m.link.shrink.bytes_per_ms = 3000.0;
    m.link.grow.bytes_per_ms = 3000.0;
    plan::CandidateWorkload w;
    w.ctx = 8192;
    w.prompt_rows = 0;
    w.decode_tokens = 0;
    plan::ChosenCandidate cur;

    // Exact reviewer reproduction: 4 sessions x 15 bytes + 10 return fence = 70 bytes.
    {
      std::vector<plan::RejectedCandidate> r50;
      check(plan::rank_candidates(make_preopen_need(50, 4, 15, 0, 0, 10), m, w, cur, &r50).empty() &&
                refused_with(r50, "over device budget"),
            "pre-open 4x15 + 10 return fence refuses at 50 free_vram");
      std::vector<plan::RejectedCandidate> r69;
      check(plan::rank_candidates(make_preopen_need(69, 4, 15, 0, 0, 10), m, w, cur, &r69).empty() &&
                refused_with(r69, "over device budget"),
            "pre-open 4x15 + 10 return fence refuses at 69 free_vram (return fence charged)");
      check(plan::rank_candidates(make_preopen_need(70, 4, 15, 0, 0, 10), m, w, cur).size() == 1,
            "pre-open 4x15 + 10 return fence ranks at 70 free_vram");
    }
    // Multi-session host pinned, pageable, and OS combined HostRoom budgets.
    {
      plan::MemoryNeeded n_pin = make_preopen_need(1000, 4, 0, 15, 0, 10);
      n_pin.pinned_host_budget = 50;
      std::vector<plan::RejectedCandidate> ref_pin;
      check(plan::rank_candidates(n_pin, m, w, cur, &ref_pin).empty() &&
                refused_with(ref_pin, "over pinned host budget"),
            "pre-open 4x15 pinned sessions refuses at 50 pinned room");

      plan::MemoryNeeded n_pg = make_preopen_need(1000, 4, 0, 0, 15, 10);
      n_pg.pageable_host_budget = 50;
      std::vector<plan::RejectedCandidate> ref_pg;
      check(plan::rank_candidates(n_pg, m, w, cur, &ref_pg).empty() &&
                refused_with(ref_pg, "over pageable host budget"),
            "pre-open 4x15 pageable sessions refuses at 50 pageable room");

      plan::MemoryNeeded n_os = make_preopen_need(1000, 4, 0, 10, 10, 10);
      n_os.pinned_host_budget = 100;
      n_os.pageable_host_budget = 100;
      n_os.total_host_budget = 70;  // 4*10 + 4*10 = 80 > 70
      std::vector<plan::RejectedCandidate> ref_os;
      check(plan::rank_candidates(n_os, m, w, cur, &ref_os).empty() &&
                refused_with(ref_os, "over OS combined host budget"),
            "pre-open 4x(10+10) host sessions refuses at 70 OS combined room");
    }
    // Pre-open missing return_bytes or committed_sessions < 1 refuses in L3.
    {
      std::vector<plan::RejectedCandidate> ref_ret;
      check(plan::rank_candidates(make_preopen_need(1000, 4, 15, 0, 0, std::nullopt), m, w, cur, &ref_ret)
                    .empty() &&
                refused_with(ref_ret, "missing return_bytes"),
            "pre-open missing return_bytes refuses in L3");
      std::vector<plan::RejectedCandidate> ref_sess;
      check(plan::rank_candidates(make_preopen_need(1000, 0, 15, 0, 0, 10), m, w, cur, &ref_sess).empty() &&
                refused_with(ref_sess, "missing committed_sessions"),
            "pre-open committed_sessions < 1 refuses in L3");
    }
    // Non-pre-open quote with committed_sessions=4 and return_bytes=10 also charges all sessions + return fence.
    {
      std::vector<plan::RejectedCandidate> ref_post;
      check(plan::rank_candidates(make_preopen_need(69, 4, 15, 0, 0, 10, /*pre_open=*/false), m, w, cur,
                                  &ref_post)
                    .empty() &&
                refused_with(ref_post, "over device budget"),
            "non-pre-open 4x15 + 10 return fence refuses at 69 free_vram");
      check(plan::rank_candidates(make_preopen_need(70, 4, 15, 0, 0, 10, /*pre_open=*/false), m, w, cur)
                    .size() == 1,
            "non-pre-open 4x15 + 10 return fence ranks at 70 free_vram");
    }
    // Interim builder copies pre_open and committed_sessions.
    {
      auto backend = canned_backend();
      backend.memory = []() -> std::optional<flyx_memory_info> {
        flyx_memory_info mi = canned_mem();
        mi.free = 32ull << 30;
        return mi;
      };
      plan::InterimMemoryTable table(std::move(backend));
      plan::InterimQuoteRequest req = canned_request();
      req.pre_open = true;
      req.committed_sessions = 4;
      auto q = table.memory_needed(req, nullptr);
      check(q.has_value() && q->candidates[0].pre_open && q->candidates[0].committed_sessions == 4,
            "interim_memory_needed copies pre_open and committed_sessions");
    }
  }

  {  // Full model-scoped cells: target, drafter, MTP row with its own KV.
    plan::MemoryEntry target;
    target.layer = 0;
    target.expert = 0;
    target.kind = plan::MemoryEntry::Kind::moe_expert;
    target.drafter_id = -1;
    plan::MemoryEntry drafter_same;
    drafter_same.layer = 0;
    drafter_same.expert = 0;
    drafter_same.kind = plan::MemoryEntry::Kind::drafter_cell;
    drafter_same.drafter_id = 0;
    drafter_same.demotable = true;
    plan::MemoryEntry mtp;
    mtp.layer = 8;
    mtp.expert = -1;
    mtp.kind = plan::MemoryEntry::Kind::mtp_tail;
    plan::MemoryEntry mtp_kv;
    mtp_kv.layer = 8;
    mtp_kv.expert = -1;
    mtp_kv.kind = plan::MemoryEntry::Kind::kv_cell;
    mtp_kv.borrowable = false;
    check(plan::MemoryTable::check_entries({target, drafter_same, mtp, mtp_kv}) == std::nullopt,
          "target (0,0) plus drafter 0 (0,0) plus MTP row with its own KV validate");
    plan::MemoryEntry dup = target;
    check(plan::MemoryTable::check_entries({target, dup}) != std::nullopt, "duplicate in one scope refuses");
    plan::MemoryEntry bad_scope;
    bad_scope.layer = 0;
    bad_scope.expert = 0;
    bad_scope.kind = plan::MemoryEntry::Kind::drafter_cell;
    bad_scope.drafter_id = -1;
    bad_scope.demotable = true;
    check(!bad_scope.valid(), "drafter cell in target scope is invalid");
    plan::MemoryEntry bad_weight;
    bad_weight.layer = 1;
    bad_weight.expert = 1;
    bad_weight.kind = plan::MemoryEntry::Kind::moe_expert;
    bad_weight.drafter_id = 2;
    bad_weight.demotable = true;
    check(!bad_weight.valid(), "target weight in drafter scope is invalid");
    check(plan::MemoryTable::drafter_independent({target, drafter_same}), "distinct scopes are independent");
  }

  {  // Full Fix 1: empty matrix, structural bounds, distinct bills, effective switch.
    auto make_backend = [](int effective_switch) {
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        s.disk_staging_budget = 4ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.supported_candidates = [](const flyx_seq_layout&) -> std::optional<std::vector<plan::InterimQuoteRequest>> {
        return std::nullopt;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest& req)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 80 + uint64_t(req.gpu_layers) * 10 + uint64_t(req.gpu_experts_per_layer);
        return tc;
      };
      be.seq_size = [effective_switch](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 1ull << 20;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 2;
        s.strata_from = effective_switch;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest& req) -> std::optional<uint64_t> {
        if (req.rows_per_pass == 256) return 64ull << 20;
        if (req.rows_per_pass == 512) return 128ull << 20;
        if (req.rows_per_pass == 1024) return 256ull << 20;
        return std::nullopt;
      };
      be.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{std::nullopt, std::nullopt};
      };
      be.plan_facts = []() -> std::optional<flyx_plan_facts> { return flyx_plan_facts{}; };
      be.expert_cold_routes = [](int) -> std::optional<std::vector<double>> { return std::vector<double>{}; };
      return be;
    };
    // Empty matrix refuses.
    {
      plan::MemoryTable::Full empty(make_backend(1024));
      std::string reason;
      check(!empty.memory_needed(canned_request(), &reason), "empty matrix refuses");
      check(reason.find("empty memory table") != std::string::npos, "empty refusal names the matrix");
    }
    // 8-layer matrix with 4 experts per MoE layer.
    auto eight_layers = []() {
      std::vector<plan::MemoryEntry> out;
      for (int layer = 0; layer < 8; ++layer) {
        for (int expert = 0; expert < 4; ++expert) {
          plan::MemoryEntry e;
          e.layer = layer;
          e.expert = expert;
          e.kind = plan::MemoryEntry::Kind::moe_expert;
          out.push_back(e);
        }
      }
      return out;
    };
    // gpu_layers 999 on an 8-layer matrix refuses.
    {
      plan::MemoryTable::Full full(make_backend(1024));
      full.set_entries(eight_layers());
      auto req = canned_request();
      req.gpu_layers = 999;
      req.rows_per_pass = 256;
      std::string reason;
      check(!full.memory_needed(req, &reason), "gpu_layers 999 on 8-layer matrix refuses");
      check(reason.find("exceeds target matrix") != std::string::npos, "bound refusal names the matrix");
    }
    // gpu_layers 1 vs 4 give genuinely distinct backend-quoted bytes.
    {
      plan::MemoryTable::Full full(make_backend(1024));
      full.set_entries(eight_layers());
      auto ra = canned_request();
      ra.gpu_layers = 1;
      ra.gpu_experts_per_layer = 2;
      ra.rows_per_pass = 256;
      auto rb = canned_request();
      rb.gpu_layers = 4;
      rb.gpu_experts_per_layer = 2;
      rb.rows_per_pass = 256;
      std::string xa, xb;
      auto qa = full.memory_needed(ra, &xa);
      auto qb = full.memory_needed(rb, &xb);
      check(qa.has_value() && qb.has_value(), "both layer placements quote");
      if (qa && qb) {
        check(qa->candidates[0].device_bytes != qb->candidates[0].device_bytes,
              "layer placements carry distinct backend bytes, never identical");
      }
    }
    // Request switch 0 with backend strata 64 binds S64.
    {
      plan::MemoryTable::Full full(make_backend(64));
      full.set_entries(eight_layers());
      auto req = canned_request();
      req.kv_full_precision_rows = 0;
      req.layout.strata_from = 0;
      req.gpu_layers = 4;
      req.rows_per_pass = 256;
      std::string reason;
      auto q = full.memory_needed(req, &reason);
      check(q.has_value(), "switch 0 with backend 64 quotes");
      if (q) {
        check(q->candidates[0].kv_full_precision_rows == 64, "quote carries backend effective switch 64");
        check(q->candidates[0].candidate_id.find("/S64/") != std::string::npos,
              "candidate_id carries /S64/, never /S0/");
      }
      // Interim binds the same effective switch.
      {
        plan::InterimBackend ib = canned_backend();
        ib.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
          flyx_seq_size s = canned_seq();
          s.strata_from = 64;
          return s;
        };
        ib.memory = []() -> std::optional<flyx_memory_info> {
          flyx_memory_info m = canned_mem();
          m.free = 32ull << 30;
          m.total = 48ull << 30;
          return m;
        };
        plan::InterimMemoryTable interim(std::move(ib));
        auto ireq = canned_request();
        ireq.kv_full_precision_rows = 0;
        ireq.layout.strata_from = 0;
        ireq.rows_per_pass = 1024;
        std::string ireason;
        auto iq = interim.memory_needed(ireq, &ireason);
        check(iq.has_value(), "interim binds effective switch too");
        if (iq) {
          check(iq->candidates[0].kv_full_precision_rows == 64, "interim carries backend 64");
          check(iq->candidates[0].candidate_id.find("/S64/") != std::string::npos,
                "interim id carries /S64/");
        }
      }
    }
    // Real batch through rank_candidates.
    {
      plan::MemoryTable::Full::Backend be = make_backend(64);
      be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::InterimQuoteRequest>> {
        std::vector<plan::InterimQuoteRequest> out;
        for (int experts : {4, 2}) {
          for (int rows : {256, 512}) {
            for (auto order : {plan::PrefillOrder::pass_by_pass, plan::PrefillOrder::layer_by_layer}) {
              for (auto path : {plan::ColdExpertPath::gpu_reads_ram, plan::ColdExpertPath::cpu}) {
                plan::InterimQuoteRequest r;
                r.layout = layout;
                r.layout.strata_from = 0;
                r.gpu_layers = 8;
                r.gpu_experts_per_layer = experts;
                r.rows_per_pass = rows;
                r.order = order;
                r.cold_path = path;
                r.kv_full_precision_rows = 0;
                out.push_back(r);
              }
            }
          }
        }
        return out;
      };
      be.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(eight_layers());
      plan::MemorySizeCalculator shape;
      shape.moe_visits = 4;
      shape.topk = 2;
      shape.experts = 8;
      shape.expert_bytes = 1e6;
      full.set_shape(shape);
      flyx_seq_layout base_layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
      plan::MemoryTable::EnumerateOptions opts;
      opts.gpu_layers = {8};
      opts.gpu_experts = {4, 2};
      opts.base_rows = 256;
      opts.align_rows = 16;
      opts.max_rows = 512;
      opts.orders = {plan::PrefillOrder::pass_by_pass, plan::PrefillOrder::layer_by_layer};
      opts.paths = {plan::ColdExpertPath::gpu_reads_ram, plan::ColdExpertPath::cpu};
      opts.kv_rows = {0};
      std::string reason;
      auto need = full.enumerate(opts, base_layout, &reason);
      check(need.has_value(), "real batch enumerates and quotes");
      if (need) {
        check(need->candidates.size() == 16, "single-scope batch holds 16 candidates");
        for (const auto& c : need->candidates) {
          check(c.kv_full_precision_rows == 64, "every quote binds effective 64");
          check(c.candidate_id.find("/S64/") != std::string::npos, "every id carries /S64/");
        }
        plan::StartupMeasurements m;
        m.link.bytes_per_ms = 3000.0;
        m.link.shrink.bytes_per_ms = 3000.0;
        m.link.grow.bytes_per_ms = 3000.0;
        for (const auto& c : need->candidates) {
          if (c.rows_per_pass == 256) {
            for (int pos : {0, 256}) {
              plan::StartupMeasurements::Quote wq;
              wq.rows = 256;
              wq.ms = 10.0;
              wq.kind = plan::StartupMeasurements::Kind::wall_end_to_end;
              wq.scope = m.scope;
              wq.candidate_id = c.candidate_id;
              wq.pass_pos = pos;
              m.quotes.push_back(wq);
            }
          } else {
            plan::StartupMeasurements::Quote wq;
            wq.rows = 512;
            wq.ms = 15.0;
            wq.kind = plan::StartupMeasurements::Kind::wall_end_to_end;
            wq.scope = m.scope;
            wq.candidate_id = c.candidate_id;
            wq.pass_pos = 0;
            m.quotes.push_back(wq);
          }
        }
        plan::CandidateWorkload w;
        w.ctx = 8192;
        w.prompt_rows = 512;
        w.decode_tokens = 64;
        w.plain_decode = true;
        plan::ChosenCandidate cur;
        auto ranked = plan::rank_candidates(*need, m, w, cur, nullptr, nullptr);
        check(ranked.size() == 16, "all 16 enumerate and rank");
        if (ranked.size() == 16) {
          for (const auto& p : ranked) {
            check(p.whole_ms.has_value() && *p.whole_ms > 0, "every ranked candidate has non-zero whole_ms");
            check(p.candidate_id.find("/S64/") != std::string::npos, "ranked id carries /S64/");
            check(p.quote_epoch == need->epoch, "ranked quote epoch matches the snapshot");
          }
          check(ranked.front().rows_per_pass == 512, "wider pass wins overall (15 vs 20)");
          check(*ranked.front().whole_ms < *ranked.back().whole_ms, "front is strictly the cheapest");
        }
      }
    }
  }

  {  // Full Fix 2: MTP, drafter, KV, and PLE bills feed every quote.
    auto base_backend = []() {
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        s.disk_staging_budget = 4ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.supported_candidates = [](const flyx_seq_layout&) -> std::optional<std::vector<plan::InterimQuoteRequest>> {
        return std::nullopt;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 1ull << 20;
        return tc;
      };
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 1ull << 20;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 0;
        s.strata_from = 64;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 64ull << 20; };
      be.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
      };
      be.plan_facts = []() -> std::optional<flyx_plan_facts> { return flyx_plan_facts{}; };
      be.expert_cold_routes = [](int) -> std::optional<std::vector<double>> { return std::vector<double>{}; };
      return be;
    };
    // MTP bill visibly changes the quote; missing MTP refuses; nonzero prefill predict refuses.
    {
      std::vector<plan::MemoryEntry> entries;
      for (int layer = 0; layer < 4; ++layer) {
        plan::MemoryEntry e;
        e.layer = layer;
        e.expert = 0;
        e.kind = plan::MemoryEntry::Kind::moe_expert;
        entries.push_back(e);
      }
      plan::MemoryEntry mtp;
      mtp.layer = 4;
      mtp.kind = plan::MemoryEntry::Kind::mtp_tail;
      entries.push_back(mtp);
      auto be = base_backend();
      be.mtp_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::MtpQuote> {
        plan::MemoryTable::Full::MtpQuote q;
        q.device_bytes = 7ull << 20;
        q.host_pinned_bytes = 1ull << 20;
        q.session.device_bytes = 3ull << 20;
        q.bills = plan::MemoryTable::mtp_bills(5ull << 20, 2ull << 20, 2);
        using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
        using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
        using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
        q.prefill_context_traffic = {5ull << 20, TP::prefill, TU::bytes_per_pass, TS::backend_exact, ""};
        q.decode_context_traffic = {5ull << 20, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
        q.decode_predict_traffic = {4ull << 20, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
        return q;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(entries);
      auto req = canned_request();
      req.gpu_layers = 4;
      req.gpu_experts_per_layer = 1;
      req.rows_per_pass = 1024;
      req.kv_full_precision_rows = 0;
      req.layout.strata_from = 0;
      std::string reason;
      auto q = full.memory_needed(req, &reason);
      check(q.has_value(), "MTP quote folds into the candidate");
      if (q) {
        check(q->candidates[0].device_bytes == (1ull << 20) + (7ull << 20), "MTP capacity folds into device bytes");
        check(q->candidates[0].session.device_bytes == (1ull << 20) + (3ull << 20),
              "MTP session folds into the session bill");
      }
      // Missing MTP refuses.
      {
        auto be2 = base_backend();
        plan::MemoryTable::Full missing(std::move(be2));
        missing.set_entries(entries);
        std::string r2;
        check(!missing.memory_needed(req, &r2), "missing MTP quote refuses");
        check(r2.find("MTP") != std::string::npos, "MTP refusal names the resource");
      }
      // Nonzero prefill predict refuses.
      {
        auto be3 = base_backend();
        be3.mtp_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::MtpQuote> {
          plan::MemoryTable::Full::MtpQuote q;
          q.bills.prefill_predict_bytes = 1;
          using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
          using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
          using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
          q.prefill_context_traffic = {0, TP::prefill, TU::bytes_per_pass, TS::backend_exact, ""};
          q.decode_context_traffic = {0, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
          q.decode_predict_traffic = {0, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
          return q;
        };
        plan::MemoryTable::Full bad(std::move(be3));
        bad.set_entries(entries);
        std::string r3;
        check(!bad.memory_needed(req, &r3), "nonzero MTP prefill predict refuses");
      }
    }
    // Drafter bill folds; missing refuses; demotion removes the bill.
    {
      plan::MemoryEntry target;
      target.layer = 0;
      target.expert = 0;
      target.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry drafter;
      drafter.layer = 0;
      drafter.expert = 0;
      drafter.kind = plan::MemoryEntry::Kind::drafter_cell;
      drafter.drafter_id = 0;
      drafter.demotable = true;
      auto be = base_backend();
      be.drafter_quote = [](int id, const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::DrafterQuote> {
        plan::MemoryTable::Full::DrafterQuote q;
        q.device_bytes = 11ull << 20;
        q.session.device_bytes = 5ull << 20;
        q.prefill_traffic = plan::MemoryNeeded::CandidateQuote::TrafficTerm::not_applicable(
            plan::MemoryNeeded::CandidateQuote::TrafficPhase::prefill);
        q.decode_traffic = {1ull << 20, plan::MemoryNeeded::CandidateQuote::TrafficPhase::decode,
                            plan::MemoryNeeded::CandidateQuote::TrafficUnit::bytes_per_round,
                            plan::MemoryNeeded::CandidateQuote::TrafficSource::measured, "drafter_0"};
        (void)id;
        return q;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries({target, drafter});
      auto req = canned_request();
      req.gpu_layers = 1;
      req.gpu_experts_per_layer = 1;
      req.rows_per_pass = 1024;
      req.kv_full_precision_rows = 0;
      req.layout.strata_from = 0;
      std::string reason;
      auto q = full.memory_needed(req, &reason);
      check(q.has_value(), "drafter quote folds into the candidate");
      if (q) check(q->candidates[0].device_bytes == (1ull << 20) + (11ull << 20), "drafter capacity folds");
      // Missing refuses.
      {
        auto be2 = base_backend();
        plan::MemoryTable::Full missing(std::move(be2));
        missing.set_entries({target, drafter});
        std::string r2;
        check(!missing.memory_needed(req, &r2), "missing drafter quote refuses");
      }
      // Demotion removes the bill while keeping target.
      {
        auto be3 = base_backend();
        be3.drafter_quote = [](int, const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::DrafterQuote> {
          plan::MemoryTable::Full::DrafterQuote q;
          q.device_bytes = 11ull << 20;
          return q;
        };
        plan::MemoryTable::Full demoted(std::move(be3));
        demoted.set_entries({target, drafter});
        demoted.set_demoted_drafters({0});
        std::string r3;
        auto qd = demoted.memory_needed(req, &r3);
        check(qd.has_value(), "demoted drafter still quotes the target");
        if (qd) check(qd->candidates[0].device_bytes == (1ull << 20), "demotion removes drafter capacity");
      }
    }
    // KV inconsistency refuses; PLE total plus staging folds and refuses over budget.
    {
      plan::MemoryEntry weight;
      weight.layer = 0;
      weight.expert = 0;
      weight.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry kv;
      kv.layer = 2;
      kv.kind = plan::MemoryEntry::Kind::kv_cell;
      kv.borrowable = false;
      kv.bytes = 1ull << 20;
      auto be = base_backend();
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 0;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 0;
        s.copies = 0;
        s.strata_from = 64;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      plan::MemoryTable::Full inconsistent(std::move(be));
      inconsistent.set_entries({weight, kv});
      auto req = canned_request();
      req.gpu_layers = 1;
      req.gpu_experts_per_layer = 1;
      req.rows_per_pass = 1024;
      req.kv_full_precision_rows = 0;
      req.layout.strata_from = 0;
      std::string reason;
      check(!inconsistent.memory_needed(req, &reason), "KV present yet zero session refuses as inconsistent");
    }
    {
      plan::MemoryEntry weight;
      weight.layer = 0;
      weight.expert = 0;
      weight.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry table;
      table.layer = -1;
      table.table = 3;
      table.kind = plan::MemoryEntry::Kind::table_cell;
      table.location = plan::MemoryLocation::pinned_ram;
      table.bytes = 1ull << 20;
      auto be = base_backend();
      be.ple_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::PleQuote> {
        plan::MemoryTable::Full::PleQuote q;
        q.device_bytes = 2ull << 20;
        q.host_pinned_bytes = 3ull << 20;
        using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
        using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
        using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
        q.prefill_link_traffic = {9ull << 20, TP::prefill, TU::bytes_per_pass, TS::measured, "ple"};
        q.decode_link_traffic = {1ull << 20, TP::decode, TU::bytes_per_round, TS::measured, "ple"};
        return q;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries({weight, table});
      auto req = canned_request();
      req.gpu_layers = 1;
      req.gpu_experts_per_layer = 1;
      req.rows_per_pass = 1024;
      req.kv_full_precision_rows = 0;
      req.layout.strata_from = 0;
      std::string reason;
      auto q = full.memory_needed(req, &reason);
      check(q.has_value(), "PLE total folds into the quote");
      if (q) check(q->candidates[0].device_bytes == (1ull << 20) + (2ull << 20), "PLE device folds");
      // Missing PLE refuses.
      {
        auto be2 = base_backend();
        plan::MemoryTable::Full missing(std::move(be2));
        missing.set_entries({weight, table});
        std::string r2;
        check(!missing.memory_needed(req, &r2), "missing PLE quote refuses");
      }
      // Missing off-GPU traffic refuses.
      {
        auto be3 = base_backend();
        be3.ple_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::PleQuote> {
          plan::MemoryTable::Full::PleQuote q;
          return q;
        };
        plan::MemoryTable::Full no_traffic(std::move(be3));
        no_traffic.set_entries({weight, table});
        std::string r3;
        check(!no_traffic.memory_needed(req, &r3), "missing off-GPU PLE traffic refuses");
        check(r3.find("traffic") != std::string::npos, "traffic refusal names the resource");
      }
      // Total plus staging over budget refuses even when one cell fits.
      {
        auto be4 = base_backend();
        be4.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
          plan::MemoryTable::Full::ResourceSnapshot s;
          s.free_vram = 32ull << 30;
          s.pinned_host_budget = 1ull << 20;
          s.pageable_host_budget = 1ull << 20;
          s.total_host_budget = 2ull << 20;
          s.disk_staging_budget = 4ull << 30;
          s.link_rate_bytes_per_ms = 3000.0;
          return s;
        };
        be4.ple_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::PleQuote> {
          plan::MemoryTable::Full::PleQuote q;
          q.host_pinned_bytes = 3ull << 20;
          q.non_pageable_host = true;
          using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
          using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
          using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
          q.prefill_link_traffic = {1ull, TP::prefill, TU::bytes_per_pass, TS::measured, "ple"};
          q.decode_link_traffic = {1ull, TP::decode, TU::bytes_per_round, TS::measured, "ple"};
          return q;
        };
        plan::MemoryTable::Full tight(std::move(be4));
        tight.set_entries({weight, table});
        std::string r4;
        check(!tight.memory_needed(req, &r4), "PLE total over host budget refuses");
      }
    }
  }

  {  // Full Fix 3: one coherent snapshot per epoch.
    // set_entries advances the epoch.
    {
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 1ull << 20;
        return tc;
      };
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 0;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 0;
        s.copies = 0;
        s.strata_from = 0;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 0; };
      plan::MemoryTable::Full full(std::move(be));
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      full.set_entries({e});
      auto req = canned_request();
      req.gpu_layers = 1;
      req.gpu_experts_per_layer = 1;
      req.rows_per_pass = 1024;
      req.kv_full_precision_rows = 0;
      req.layout.strata_from = 0;
      req.layout.max_ctx = 8192;
      std::string reason;
      auto q0 = full.memory_needed(req, &reason);
      check(q0.has_value(), "epoch-0 quote succeeds");
      const uint64_t e0 = q0 ? q0->epoch : 9999;
      full.set_entries({e});
      check(!full.is_current(e0), "set_entries advances the epoch");
    }
    // Resource drop between quotes advances the epoch.
    {
      auto free_state = std::make_shared<uint64_t>(100);
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = [free_state]() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = *free_state;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 10;
        return tc;
      };
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 0;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 0;
        s.copies = 0;
        s.strata_from = 0;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 0; };
      plan::MemoryTable::Full full(std::move(be));
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      full.set_entries({e});
      auto req = canned_request();
      req.gpu_layers = 1;
      req.gpu_experts_per_layer = 1;
      req.rows_per_pass = 1024;
      req.kv_full_precision_rows = 0;
      req.layout.strata_from = 0;
      req.layout.max_ctx = 8192;
      std::string r0;
      auto q100 = full.memory_needed(req, &r0);
      check(q100.has_value() && q100->free_vram == 100, "first quote sees 100 free");
      const uint64_t old_epoch = q100 ? q100->epoch : 9999;
      *free_state = 50;
      std::string r1;
      auto q50 = full.memory_needed(req, &r1);
      check(q50.has_value() && q50->free_vram == 50, "second quote sees 50 free coherently");
      if (q50) {
        check(q50->epoch != old_epoch, "resource drop advances the epoch");
        check(!full.is_current(old_epoch), "old epoch is stale after the drop");
      }
    }
    // Mid-batch drop refuses the batch; re-quote succeeds coherently.
    {
      auto calls = std::make_shared<int>(0);
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = [calls]() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = (*calls == 0) ? 100 : 50;
        ++(*calls);
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 10;
        return tc;
      };
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 0;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 0;
        s.copies = 0;
        s.strata_from = 0;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 0; };
      plan::MemoryTable::Full full(std::move(be));
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      full.set_entries({e});
      auto ra = canned_request();
      ra.gpu_layers = 1;
      ra.gpu_experts_per_layer = 1;
      ra.rows_per_pass = 1024;
      ra.gpu_experts_per_layer = 1;
      ra.kv_full_precision_rows = 0;
      ra.layout.strata_from = 0;
      ra.layout.max_ctx = 8192;
      auto rb = ra;
      std::string r0;
      auto refused = full.memory_needed_many({ra, rb}, &r0);
      check(!refused.has_value(), "mid-batch drop refuses the batch");
      check(r0.find("mid-batch") != std::string::npos, "mid-batch refusal names the epoch advance");
      const uint64_t after_refuse = full.epoch();
      std::string r1;
      auto q50 = full.memory_needed_many({ra, rb}, &r1);
      check(q50.has_value() && q50->free_vram == 50, "re-quote succeeds coherently with 50 free");
      if (q50) check(q50->epoch == after_refuse, "re-quote carries the new epoch");
    }
  }

  {  // Polish: host budgets checked after folding, link rates, bounds, batch hygiene.
    auto weight_only = []() {
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      return std::vector<plan::MemoryEntry>{e};
    };
    auto base_be = []() {
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 1ull << 20;
        return tc;
      };
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 0;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 0;
        s.copies = 0;
        s.strata_from = 0;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 0; };
      return be;
    };
    auto single_req = []() {
      auto r = canned_request();
      r.gpu_layers = 1;
      r.gpu_experts_per_layer = 1;
      r.rows_per_pass = 1024;
      r.kv_full_precision_rows = 0;
      r.layout.strata_from = 0;
      r.layout.max_ctx = 8192;
      return r;
    };
    // Missing pinned budget when ONLY MTP carries pinned host bytes.
    {
      plan::MemoryEntry mtp;
      mtp.layer = 1;
      mtp.kind = plan::MemoryEntry::Kind::mtp_tail;
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = std::nullopt;
        s.pageable_host_budget = 16ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.mtp_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::MtpQuote> {
        plan::MemoryTable::Full::MtpQuote q;
        q.host_pinned_bytes = 1ull << 20;
        using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
        using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
        using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
        q.prefill_context_traffic = {0, TP::prefill, TU::bytes_per_pass, TS::backend_exact, ""};
        q.decode_context_traffic = {0, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
        q.decode_predict_traffic = {0, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
        return q;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries([&]() {
        auto v = weight_only();
        v.push_back(mtp);
        return v;
      }());
      std::string reason;
      check(!full.memory_needed(single_req(), &reason), "MTP-only pinned need with missing pinned budget refuses");
    }
    // Missing pageable budget when ONLY PLE carries pageable host bytes.
    {
      plan::MemoryEntry table;
      table.layer = -1;
      table.table = 1;
      table.kind = plan::MemoryEntry::Kind::table_cell;
      table.location = plan::MemoryLocation::pageable_ram;
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = std::nullopt;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.ple_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::PleQuote> {
        plan::MemoryTable::Full::PleQuote q;
        q.host_pageable_bytes = 1ull << 20;
        using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
        using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
        using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
        q.prefill_link_traffic = {1ull, TP::prefill, TU::bytes_per_pass, TS::measured, "ple"};
        q.decode_link_traffic = {1ull, TP::decode, TU::bytes_per_round, TS::measured, "ple"};
        return q;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries([&]() {
        auto v = weight_only();
        v.push_back(table);
        return v;
      }());
      std::string reason;
      check(!full.memory_needed(single_req(), &reason), "PLE-only pageable need with missing pageable budget refuses");
    }
    // Non-pageable 2MB plus other 3MB pageable vs 4MB pageable ceiling refuses.
    {
      auto be = base_be();
      be.ple_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::PleQuote> {
        plan::MemoryTable::Full::PleQuote q;
        q.host_pinned_bytes = 2ull << 20;
        q.non_pageable_host = true;
        using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
        using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
        using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
        q.prefill_link_traffic = {1ull, TP::prefill, TU::bytes_per_pass, TS::measured, "ple"};
        q.decode_link_traffic = {1ull, TP::decode, TU::bytes_per_round, TS::measured, "ple"};
        return q;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 1ull << 20;
        tc.host_pageable_bytes = 3ull << 20;
        return tc;
      };
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 4ull << 20;
        s.total_host_budget = 48ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      plan::MemoryEntry table;
      table.layer = -1;
      table.table = 2;
      table.kind = plan::MemoryEntry::Kind::table_cell;
      table.location = plan::MemoryLocation::pinned_ram;
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries([&]() {
        auto v = weight_only();
        v.push_back(table);
        return v;
      }());
      std::string reason;
      check(!full.memory_needed(single_req(), &reason), "non-pageable 2MB plus 3MB over 4MB pageable refuses");
    }
    // Multi-session combined host exceeding total_host_budget refuses.
    {
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 100ull << 20;
        s.pageable_host_budget = 100ull << 20;
        s.total_host_budget = 10ull << 20;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 0;
        s.host = 4ull << 20;
        s.pinned = 0;
        s.device_positions = 0;
        s.copies = 0;
        s.strata_from = 0;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(weight_only());
      auto req = single_req();
      req.committed_sessions = 4;
      std::string reason;
      check(!full.memory_needed(req, &reason), "4 sessions over combined OS room refuses");
    }
    // Off-GPU PLE traffic and drafter link need a measured link rate.
    {
      plan::MemoryEntry table;
      table.layer = -1;
      table.table = 5;
      table.kind = plan::MemoryEntry::Kind::table_cell;
      table.location = plan::MemoryLocation::pinned_ram;
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.link_rate_bytes_per_ms = std::nullopt;
        return s;
      };
      be.ple_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::PleQuote> {
        plan::MemoryTable::Full::PleQuote q;
        using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
        using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
        using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
        q.prefill_link_traffic = {1ull << 20, TP::prefill, TU::bytes_per_pass, TS::measured, "ple"};
        q.decode_link_traffic = {1ull << 20, TP::decode, TU::bytes_per_round, TS::measured, "ple"};
        return q;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries([&]() {
        auto v = weight_only();
        v.push_back(table);
        return v;
      }());
      std::string reason;
      check(!full.memory_needed(single_req(), &reason), "off-GPU PLE traffic without link rate refuses");
      check(reason.find("link rate") != std::string::npos, "link refusal names the rate");
    }
    {
      plan::MemoryEntry target;
      target.layer = 0;
      target.expert = 0;
      target.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry drafter;
      drafter.layer = 0;
      drafter.expert = 0;
      drafter.kind = plan::MemoryEntry::Kind::drafter_cell;
      drafter.drafter_id = 0;
      drafter.demotable = true;
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.link_rate_bytes_per_ms = std::nullopt;
        return s;
      };
      be.drafter_quote = [](int, const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::DrafterQuote> {
        plan::MemoryTable::Full::DrafterQuote q;
        q.prefill_traffic = plan::MemoryNeeded::CandidateQuote::TrafficTerm::not_applicable(
            plan::MemoryNeeded::CandidateQuote::TrafficPhase::prefill);
        q.decode_traffic = {1ull << 20, plan::MemoryNeeded::CandidateQuote::TrafficPhase::decode,
                            plan::MemoryNeeded::CandidateQuote::TrafficUnit::bytes_per_round,
                            plan::MemoryNeeded::CandidateQuote::TrafficSource::measured, "drafter_0"};
        return q;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries({target, drafter});
      std::string reason;
      check(!full.memory_needed(single_req(), &reason), "drafter link without link rate refuses");
    }
    {
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.link_rate_bytes_per_ms = -1.0;
        return s;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(weight_only());
      std::string reason;
      check(!full.memory_needed(single_req(), &reason), "negative link rate refuses");
      check(reason.find("link_rate") != std::string::npos, "snapshot link refusal names the rate");
    }
    // Negative bounds and layer-indexed validation.
    {
      auto be = base_be();
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(weight_only());
      auto bad_layers = single_req();
      bad_layers.gpu_layers = -1;
      std::string r1;
      check(!full.memory_needed(bad_layers, &r1), "negative gpu_layers refuses");
      auto bad_experts = single_req();
      bad_experts.gpu_experts_per_layer = -1;
      std::string r2;
      check(!full.memory_needed(bad_experts, &r2), "negative gpu_experts refuses");
      plan::MemoryEntry bad_layer;
      bad_layer.layer = -1;
      bad_layer.expert = 0;
      bad_layer.kind = plan::MemoryEntry::Kind::moe_expert;
      check(!bad_layer.valid(), "moe with layer -1 is invalid");
      plan::MemoryEntry bad_expert;
      bad_expert.layer = 0;
      bad_expert.expert = -1;
      bad_expert.kind = plan::MemoryEntry::Kind::moe_expert;
      check(!bad_expert.valid(), "moe with expert -1 is invalid");
    }
    // 2-arg enumerate, demoted respect, workspace conflict hygiene.
    {
      auto be = base_be();
      be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::InterimQuoteRequest>> {
        plan::InterimQuoteRequest r;
        r.layout = layout;
        r.gpu_layers = 1;
        r.gpu_experts_per_layer = 1;
        r.rows_per_pass = 1024;
        r.kv_full_precision_rows = 0;
        return std::vector<plan::InterimQuoteRequest>{r};
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(weight_only());
      flyx_seq_layout layout{8192, 0, FLYX_KV_AUTO, 2, 0, 0};
      std::string reason;
      auto q = full.enumerate(layout, &reason);
      check(q.has_value() && q->candidates.size() == 1, "2-arg enumerate quotes backend-supported candidates");
      // Demoted list from set_demoted_drafters is respected alongside opts.
      plan::MemoryEntry target;
      target.layer = 0;
      target.expert = 0;
      target.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry drafter;
      drafter.layer = 0;
      drafter.expert = 0;
      drafter.kind = plan::MemoryEntry::Kind::drafter_cell;
      drafter.drafter_id = 7;
      drafter.demotable = true;
      auto be2 = base_be();
      int drafter_calls = 0;
      be2.drafter_quote = [&drafter_calls](int, const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::DrafterQuote> {
        ++drafter_calls;
        plan::MemoryTable::Full::DrafterQuote qq;
        return qq;
      };
      be2.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::InterimQuoteRequest>> {
        plan::InterimQuoteRequest r;
        r.layout = layout;
        r.gpu_layers = 1;
        r.gpu_experts_per_layer = 1;
        r.rows_per_pass = 1024;
        r.kv_full_precision_rows = 0;
        return std::vector<plan::InterimQuoteRequest>{r};
      };
      plan::MemoryTable::Full with_demoted(std::move(be2));
      with_demoted.set_entries({target, drafter});
      with_demoted.set_demoted_drafters({7});
      plan::MemoryTable::EnumerateOptions opts;
      opts.gpu_layers = {1};
      opts.gpu_experts = {1};
      opts.base_rows = 1024;
      opts.align_rows = 16;
      opts.max_rows = 1024;
      opts.kv_rows = {0};
      std::string r2;
      auto q2 = with_demoted.enumerate(opts, layout, &r2);
      check(q2.has_value() && drafter_calls == 0, "member demoted list skips the drafter quote");
    }
    {
      // Conflicting workspace bytes for the same rows do not emit a corrupt MemoryNeeded.
      auto be = base_be();
      int calls = 0;
      be.workspace_quote = [&calls](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> {
        ++calls;
        return (calls == 1) ? 100ull : 200ull;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(weight_only());
      auto ra = single_req();
      ra.gpu_experts_per_layer = 1;
      auto rb = single_req();
      rb.gpu_experts_per_layer = 0;
      // Force same rows with different bytes by varying nothing but call order:
      // first candidate quotes 100, second quotes 200 for rows 1024.
      std::string reason;
      auto q = full.memory_needed_many({ra, rb}, &reason);
      // Both quote the same rows with conflicting bytes; the second is skipped,
      // the batch stays consistent (single candidate, no corrupt workspace table).
      if (q) {
        check(q->candidates.size() == 1, "workspace conflict skips the conflicting candidate");
        check(q->workspace.size() == 1 && q->workspace[0].bytes == 100ull, "kept workspace stays coherent");
      } else {
        check(reason.find("conflicting workspace") != std::string::npos,
              "conflict refuses with an explicit reason when nothing remains");
      }
    }
  }

  {  // Round 3: Traffic & Disk-Read Contract + Provenance + Findings 1 & 2.
    using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
    using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
    using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;

    auto base_be = []() {
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        s.disk_staging_budget = 4ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 1ull << 20;
        return tc;
      };
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 1ull << 20;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 2;
        s.strata_from = 64;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 64ull << 20; };
      be.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
      };
      return be;
    };
    auto single_req = []() {
      auto r = canned_request();
      r.gpu_layers = 1;
      r.gpu_experts_per_layer = 1;
      r.rows_per_pass = 1024;
      r.kv_full_precision_rows = 0;
      r.layout.strata_from = 0;
      r.layout.max_ctx = 8192;
      return r;
    };
    auto weight_only = []() {
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      return std::vector<plan::MemoryEntry>{e};
    };

    // 1. QSA provenance: interim tags estimate; Full defaults to estimate; measured requires scope.
    {
      plan::InterimMemoryTable interim(canned_backend());
      auto iq = interim.memory_needed(canned_request(), nullptr);
      check(iq.has_value() && iq->candidates[0].qsa_decode_traffic && iq->candidates[0].qsa_prefill_traffic,
            "interim populates QSA decode and prefill traffic terms");
      if (iq && iq->candidates[0].qsa_decode_traffic && iq->candidates[0].qsa_prefill_traffic) {
        check(iq->candidates[0].qsa_decode_traffic->bytes == 4096 &&
                  iq->candidates[0].qsa_decode_traffic->phase == TP::decode &&
                  iq->candidates[0].qsa_decode_traffic->unit == TU::bytes_per_row &&
                  iq->candidates[0].qsa_decode_traffic->source == TS::estimate &&
                  iq->candidates[0].qsa_decode_traffic->scope.empty(),
              "interim QSA decode traffic tagged estimate bytes_per_row with empty scope");
        check(iq->candidates[0].qsa_prefill_traffic->bytes == 8192 &&
                  iq->candidates[0].qsa_prefill_traffic->phase == TP::prefill &&
                  iq->candidates[0].qsa_prefill_traffic->unit == TU::bytes_per_row &&
                  iq->candidates[0].qsa_prefill_traffic->source == TS::estimate &&
                  iq->candidates[0].qsa_prefill_traffic->scope.empty(),
              "interim QSA prefill traffic tagged estimate with empty scope");
      }

      plan::MemoryTable::Full full_default(base_be());
      full_default.set_entries(weight_only());
      auto fq = full_default.memory_needed(single_req(), nullptr);
      check(fq.has_value() && fq->candidates[0].qsa_decode_traffic &&
                fq->candidates[0].qsa_decode_traffic->unit == TU::bytes_per_row &&
                fq->candidates[0].qsa_decode_traffic->source == TS::estimate &&
                fq->candidates[0].qsa_prefill_traffic &&
                fq->candidates[0].qsa_prefill_traffic->source == TS::estimate,
            "Full without qsa_traffic_provenance tags QSA decode bytes_per_row estimate");

      auto be_meas = base_be();
      be_meas.qsa_traffic_provenance = [](const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::Backend::QsaTrafficProvenance p;
        p.decode_source = TS::measured;
        p.prefill_source = TS::measured;
        p.decode_scope = "qsa_decode_tile";
        p.prefill_scope = "qsa_prefill_tile";
        return p;
      };
      plan::MemoryTable::Full full_meas(std::move(be_meas));
      full_meas.set_entries(weight_only());
      auto mq = full_meas.memory_needed(single_req(), nullptr);
      check(mq.has_value() && mq->candidates[0].qsa_decode_traffic &&
                mq->candidates[0].qsa_decode_traffic->source == TS::measured &&
                mq->candidates[0].qsa_decode_traffic->scope == "qsa_decode_tile" &&
                mq->candidates[0].qsa_prefill_traffic &&
                mq->candidates[0].qsa_prefill_traffic->source == TS::measured &&
                mq->candidates[0].qsa_prefill_traffic->scope == "qsa_prefill_tile",
            "Full passes measured QSA provenance and scope through");

      auto be_bad = base_be();
      be_bad.qsa_traffic_provenance = [](const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::Backend::QsaTrafficProvenance p;
        p.decode_source = TS::measured;
        p.decode_scope = "";
        return p;
      };
      plan::MemoryTable::Full full_bad(std::move(be_bad));
      full_bad.set_entries(weight_only());
      std::string bad_reason;
      check(!full_bad.memory_needed(single_req(), &bad_reason) &&
                bad_reason.find("measured QSA traffic missing scope") != std::string::npos,
            "measured QSA traffic without scope refuses");
    }

    // 2. MTP link traffic validation & passthrough.
    {
      auto mtp_entries = [&]() {
        auto v = weight_only();
        plan::MemoryEntry mtp;
        mtp.layer = 1;
        mtp.kind = plan::MemoryEntry::Kind::mtp_tail;
        v.push_back(mtp);
        return v;
      };
      // Missing traffic terms refuse.
      {
        auto be = base_be();
        be.mtp_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::MtpQuote q;
          q.bills = plan::MemoryTable::mtp_bills(100, 50, 2);
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("missing MTP traffic quote") != std::string::npos,
              "MTP without traffic terms refuses");
      }
      // Wrong phase refuses.
      {
        auto be = base_be();
        be.mtp_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::MtpQuote q;
          q.prefill_context_traffic = {100, TP::decode, TU::bytes_per_pass, TS::backend_exact, ""};
          q.decode_context_traffic = {100, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
          q.decode_predict_traffic = {100, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r), "MTP wrong phase refuses");
      }
      // Inconsistent with bills refuses.
      {
        auto be = base_be();
        be.mtp_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::MtpQuote q;
          q.bills = plan::MemoryTable::mtp_bills(100, 50, 2);
          q.prefill_context_traffic = {99, TP::prefill, TU::bytes_per_pass, TS::backend_exact, ""};
          q.decode_context_traffic = {100, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
          q.decode_predict_traffic = {100, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("inconsistent MTP traffic") != std::string::npos,
              "MTP traffic inconsistent with bills refuses");
      }
      // Nonzero MTP traffic without link rate refuses.
      {
        auto be = base_be();
        be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
          plan::MemoryTable::Full::ResourceSnapshot s;
          s.free_vram = 32ull << 30;
          s.pinned_host_budget = 16ull << 30;
          s.pageable_host_budget = 16ull << 30;
          s.link_rate_bytes_per_ms = std::nullopt;
          return s;
        };
        be.mtp_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::MtpQuote q;
          q.bills = plan::MemoryTable::mtp_bills(100, 50, 2);
          q.prefill_context_traffic = {100, TP::prefill, TU::bytes_per_pass, TS::measured, "mtp"};
          q.decode_context_traffic = {100, TP::decode, TU::bytes_per_round, TS::measured, "mtp"};
          q.decode_predict_traffic = {100, TP::decode, TU::bytes_per_round, TS::measured, "mtp"};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("link rate") != std::string::npos,
              "nonzero MTP traffic without link rate refuses");
      }
      // Valid MTP terms pass through.
      {
        auto be = base_be();
        be.mtp_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::MtpQuote q;
          q.bills = plan::MemoryTable::mtp_bills(100, 50, 2);
          q.prefill_context_traffic = {100, TP::prefill, TU::bytes_per_pass, TS::measured, "mtp_p"};
          q.decode_context_traffic = {100, TP::decode, TU::bytes_per_round, TS::measured, "mtp_dc"};
          q.decode_predict_traffic = {100, TP::decode, TU::bytes_per_round, TS::measured, "mtp_dp"};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(mtp_entries());
        auto q = full.memory_needed(single_req(), nullptr);
        check(q.has_value() && q->candidates[0].mtp_prefill_context_traffic &&
                  q->candidates[0].mtp_prefill_context_traffic->bytes == 100 &&
                  q->candidates[0].mtp_decode_context_traffic &&
                  q->candidates[0].mtp_decode_context_traffic->scope == "mtp_dc" &&
                  q->candidates[0].mtp_decode_predict_traffic &&
                  q->candidates[0].mtp_decode_predict_traffic->bytes == 100,
              "valid MTP traffic terms pass through to CandidateQuote");
      }
    }

    // 3. External drafter link traffic: one term per drafter and phase (never merged).
    {
      auto two_drafters = [&]() {
        auto v = weight_only();
        for (int id : {0, 1}) {
          plan::MemoryEntry d;
          d.layer = 0;
          d.expert = 0;
          d.kind = plan::MemoryEntry::Kind::drafter_cell;
          d.drafter_id = id;
          d.demotable = true;
          v.push_back(d);
        }
        return v;
      };
      // Unmerged per-drafter terms preserve distinct units, sources, and scopes.
      {
        auto be = base_be();
        be.drafter_quote = [](int id, const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::DrafterQuote q;
          if (id == 0) {
            q.prefill_traffic = {100, TP::prefill, TU::bytes_per_pass, TS::measured, "scope_b"};
            q.decode_traffic = {200, TP::decode, TU::bytes_per_round, TS::backend_exact, "exact_s"};
          } else {
            q.prefill_traffic = {50, TP::prefill, TU::bytes_per_row, TS::estimate, "scope_a"};
            q.decode_traffic = {300, TP::decode, TU::bytes_per_step, TS::measured, "scope_c"};
          }
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(two_drafters());
        std::string r;
        auto q = full.memory_needed(single_req(), &r);
        check(q.has_value(), "two active drafters with distinct units keep separate terms");
        if (q) {
          check(q->candidates[0].drafter_traffic.size() == 2 &&
                    q->candidates[0].drafter_traffic[0].drafter_id == 0 &&
                    q->candidates[0].drafter_traffic[0].prefill.bytes == 100 &&
                    q->candidates[0].drafter_traffic[0].prefill.source == TS::measured &&
                    q->candidates[0].drafter_traffic[0].prefill.scope == "scope_b" &&
                    q->candidates[0].drafter_traffic[0].decode.bytes == 200 &&
                    q->candidates[0].drafter_traffic[0].decode.source == TS::backend_exact &&
                    q->candidates[0].drafter_traffic[1].drafter_id == 1 &&
                    q->candidates[0].drafter_traffic[1].prefill.bytes == 50 &&
                    q->candidates[0].drafter_traffic[1].prefill.unit == TU::bytes_per_row &&
                    q->candidates[0].drafter_traffic[1].prefill.source == TS::estimate &&
                    q->candidates[0].drafter_traffic[1].decode.bytes == 300 &&
                    q->candidates[0].drafter_traffic[1].decode.unit == TU::bytes_per_step &&
                    q->candidates[0].drafter_traffic[1].decode.scope == "scope_c",
                "each active drafter keeps its own sorted DrafterTraffic prefill and decode terms");
        }
      }
      // Missing one phase refuses.
      {
        auto be = base_be();
        be.drafter_quote = [](int, const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::DrafterQuote q;
          q.prefill_traffic = {100, TP::prefill, TU::bytes_per_pass, TS::measured, "d"};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(two_drafters());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("missing drafter traffic") != std::string::npos,
              "drafter missing decode phase refuses");
      }
      // Missing both traffic terms refuses.
      {
        auto be = base_be();
        be.drafter_quote = [](int, const plan::InterimQuoteRequest&) {
          return plan::MemoryTable::Full::DrafterQuote{};
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(two_drafters());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("missing drafter traffic") != std::string::npos,
              "drafter missing both prefill and decode traffic refuses");
      }
    }

    // 4. PLE RAM link traffic vs separate Disk Reads.
    {
      auto disk_entries = [&]() {
        auto v = weight_only();
        plan::MemoryEntry tbl;
        tbl.layer = -1;
        tbl.table = 9;
        tbl.kind = plan::MemoryEntry::Kind::table_cell;
        tbl.location = plan::MemoryLocation::disk;
        v.push_back(tbl);
        return v;
      };
      // Disk table without disk reads refuses.
      {
        auto be = base_be();
        be.ple_quote = [](const plan::InterimQuoteRequest&) { return plan::MemoryTable::Full::PleQuote{}; };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(disk_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("disk read") != std::string::npos,
              "disk table missing disk reads refuses");
      }
      // Disk table with non-estimate nonzero bytes and missing read_bytes_per_ms refuses.
      {
        auto be = base_be();
        be.ple_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::PleQuote q;
          q.prefill_disk_reads = {1024, TP::prefill, TU::bytes_per_pass, TS::measured, "nvme", std::nullopt};
          q.decode_disk_reads = {256, TP::decode, TU::bytes_per_round, TS::measured, "nvme", 500.0};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(disk_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("read_bytes_per_ms") != std::string::npos,
              "non-estimate nonzero disk read missing read_bytes_per_ms refuses");
      }
      // Disk table with valid disk reads passes through separately from PCIe link traffic and works without PCIe link rate!
      {
        auto be = base_be();
        be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
          plan::MemoryTable::Full::ResourceSnapshot s;
          s.free_vram = 32ull << 30;
          s.pinned_host_budget = 16ull << 30;
          s.pageable_host_budget = 16ull << 30;
          s.disk_staging_budget = 64ull << 20;
          s.link_rate_bytes_per_ms = std::nullopt;  // no PCIe link traffic, so PCIe link rate not needed
          return s;
        };
        be.ple_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::PleQuote q;
          q.disk_bytes = 4ull << 30;
          q.disk_staging_pinned_bytes = 32ull << 20;
          q.prefill_disk_reads = {8192, TP::prefill, TU::bytes_per_pass, TS::measured, "nvme0", 1200.0};
          q.decode_disk_reads = {4096, TP::decode, TU::bytes_per_round, TS::estimate, "nvme0", std::nullopt};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(disk_entries());
        std::string r;
        auto q = full.memory_needed(single_req(), &r);
        check(q.has_value(), "disk-only PLE with valid disk reads quotes without PCIe link rate");
        if (q) {
          check(!q->candidates[0].ple_prefill_traffic && !q->candidates[0].ple_decode_traffic,
                "disk reads kept strictly separate from PCIe link traffic");
          check(q->candidates[0].ple_prefill_disk_reads &&
                    q->candidates[0].ple_prefill_disk_reads->bytes == 8192 &&
                    q->candidates[0].ple_prefill_disk_reads->read_bytes_per_ms &&
                    *q->candidates[0].ple_prefill_disk_reads->read_bytes_per_ms == 1200.0 &&
                    q->candidates[0].ple_decode_disk_reads &&
                    q->candidates[0].ple_decode_disk_reads->bytes == 4096 &&
                    q->candidates[0].ple_decode_disk_reads->source == TS::estimate,
                "disk read terms pass through intact");
        }
      }
      // Disk staging over budget refuses.
      {
        auto be = base_be();
        be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
          plan::MemoryTable::Full::ResourceSnapshot s;
          s.free_vram = 32ull << 30;
          s.pinned_host_budget = 16ull << 30;
          s.pageable_host_budget = 16ull << 30;
          s.disk_staging_budget = 16ull << 20;
          return s;
        };
        be.ple_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::PleQuote q;
          q.disk_staging_pinned_bytes = 32ull << 20;
          q.prefill_disk_reads = {8192, TP::prefill, TU::bytes_per_pass, TS::measured, "nvme0", 1200.0};
          q.decode_disk_reads = {4096, TP::decode, TU::bytes_per_round, TS::estimate, "nvme0", std::nullopt};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(disk_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("disk staging over budget") != std::string::npos,
              "disk staging exceeding budget refuses");
      }
    }

    // 5. Finding 1: Disjoint capacity (zero double-counting) + two-layer + varying-KV batch ranks end-to-end.
    {
      flyx_load_estimate est{};
      est.weights_bytes = 1000;
      est.draft_weights_bytes = 200;
      est.offload_pinned_bytes = 500;
      est.offload_pageable_bytes = 300;
      std::string err;
      auto tc = plan::MemoryTable::Full::disjoint_from_load_estimate(
          est, 100, 50, 20, 150, 30, 40, 250, 20, 80, &err);
      check(tc.has_value(), "disjoint_from_load_estimate subtracts component bills cleanly");
      if (tc) {
        check(tc->device_bytes == 500 && tc->host_pinned_bytes == 400 && tc->host_pageable_bytes == 160,
              "disjoint target + mtp + drafter + ple == aggregate (zero double-counting)");
      }
      // Underflow / inconsistent draft_weights_bytes refuses (never saturates to 0).
      check(!plan::MemoryTable::Full::disjoint_from_load_estimate(
                est, 0, 0, 0, 250, 0, 0, 0, 0, 0, &err).has_value(),
            "active_drafter_device > draft_weights_bytes refuses");
      check(!plan::MemoryTable::Full::disjoint_from_load_estimate(
                est, 600, 0, 0, 150, 0, 0, 300, 0, 0, &err).has_value(),
            "component device sum > weights_bytes refuses without saturation");
      check(!plan::MemoryTable::Full::disjoint_from_load_estimate(
                est, 0, UINT64_MAX, 0, 0, 1, 0, 0, 0, 0, &err).has_value(),
            "component overflow refuses explicitly");

      // Supported two-layer + varying-KV batch from MemoryTable::Full ranks cleanly through rank_candidates.
      std::vector<plan::MemoryEntry> entries;
      for (int layer = 0; layer < 8; ++layer) {
        for (int expert = 0; expert < 4; ++expert) {
          plan::MemoryEntry e;
          e.layer = layer;
          e.expert = expert;
          e.kind = plan::MemoryEntry::Kind::moe_expert;
          entries.push_back(e);
        }
      }
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::InterimQuoteRequest>> {
        plan::InterimQuoteRequest r2 = canned_request();
        r2.layout = layout;
        r2.gpu_layers = 2;
        r2.gpu_experts_per_layer = 2;
        r2.rows_per_pass = 512;
        r2.kv_full_precision_rows = 64;
        plan::InterimQuoteRequest r6 = canned_request();
        r6.layout = layout;
        r6.gpu_layers = 6;
        r6.gpu_experts_per_layer = 2;
        r6.rows_per_pass = 512;
        r6.kv_full_precision_rows = 128;
        return std::vector<plan::InterimQuoteRequest>{r2, r6};
      };
      be.target_capacity = [](const plan::InterimQuoteRequest& req)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity cap;
        cap.device_bytes = uint64_t(req.gpu_layers) * (100ull << 20);
        cap.host_pageable_bytes = uint64_t(8 - req.gpu_layers) * (100ull << 20);
        return cap;
      };
      be.seq_size = [](const plan::InterimQuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        if (req.gpu_layers == 2) {
          s.device = 64ull << 20;
          s.host = 32ull << 20;
          s.device_positions = 2048;
          s.copies = 2;
          s.strata_from = 64;
        } else {
          s.device = 32ull << 20;
          s.host = 64ull << 20;
          s.device_positions = 1024;
          s.copies = 4;
          s.strata_from = 128;
        }
        s.qsa_round_bytes = 4096;
        s.qsa_prompt_bytes = 8192;
        return s;
      };
      be.qsa_traffic_provenance = [](const plan::InterimQuoteRequest& req) {
        plan::MemoryTable::Full::Backend::QsaTrafficProvenance p;
        p.decode_source = TS::measured;
        p.prefill_source = TS::estimate;
        p.decode_scope = req.gpu_layers == 2 ? "l2_qsa_decode" : "l6_qsa_decode";
        return p;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest& req) -> std::optional<uint64_t> {
        return uint64_t(req.rows_per_pass) * (1ull << 20);
      };
      be.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(entries);
      plan::MemorySizeCalculator shape;
      shape.moe_visits = 4;
      shape.topk = 2;
      shape.experts = 8;
      shape.expert_bytes = 1e6;
      shape.copy_bytes = 576;
      shape.states = 4;
      shape.kv_bytes = 16896;
      full.set_shape(shape);
      flyx_seq_layout base_layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
      std::string enum_reason;
      auto need = full.enumerate(base_layout, &enum_reason);
      check(need.has_value(), "two-layer + varying-KV batch enumerates from Full");
      if (need) {
        check(need->candidates.size() == 2, "two distinct layer+KV candidates emitted");
        const auto& c2 = need->candidates[0];
        const auto& c6 = need->candidates[1];
        check(c2.epoch == need->epoch && c6.epoch == need->epoch,
              "both candidates carry the same coherent snapshot epoch");
        check(c2.gpu_layers == 2 && c2.device_positions == 2048 && c2.hosted_copies == 2 &&
                  c2.kv_full_precision_rows == 64 && c2.device_bytes == (200ull << 20) &&
                  c2.host_pageable_bytes == (600ull << 20) && c2.session.device_bytes == (64ull << 20) &&
                  c2.session.host_pageable_bytes == (32ull << 20) &&
                  c2.candidate_id.find("L2/E2/D2048/H2/S64/") != std::string::npos &&
                  c2.qsa_decode_traffic && c2.qsa_decode_traffic->source == TS::measured &&
                  c2.qsa_decode_traffic->scope == "l2_qsa_decode" &&
                  c2.qsa_prefill_traffic && c2.qsa_prefill_traffic->source == TS::estimate,
              "L2 candidate carries its own disjoint bills, KV layout, traffic provenance, and lossless id");
        check(c6.gpu_layers == 6 && c6.device_positions == 1024 && c6.hosted_copies == 4 &&
                  c6.kv_full_precision_rows == 128 && c6.device_bytes == (600ull << 20) &&
                  c6.host_pageable_bytes == (200ull << 20) && c6.session.device_bytes == (32ull << 20) &&
                  c6.session.host_pageable_bytes == (64ull << 20) &&
                  c6.candidate_id.find("L6/E2/D1024/H4/S128/") != std::string::npos &&
                  c6.qsa_decode_traffic && c6.qsa_decode_traffic->source == TS::measured &&
                  c6.qsa_decode_traffic->scope == "l6_qsa_decode" &&
                  c6.qsa_prefill_traffic && c6.qsa_prefill_traffic->source == TS::estimate,
              "L6 candidate carries its own disjoint bills, KV layout, traffic provenance, and lossless id");
      }
    }

    // 6. Finding 2: Requote reads backend first + resource_generation + per-enumeration drafter demotion.
    {
      auto free_state = std::make_shared<uint64_t>(100);
      auto gen_state = std::make_shared<uint64_t>(0);
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = [free_state, gen_state]() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = *free_state;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        s.resource_generation = *gen_state;
        return s;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 10;
        return tc;
      };
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 0;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 0;
        s.copies = 0;
        s.strata_from = 0;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 0; };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(weight_only());
      auto req = single_req();
      auto q0 = full.memory_needed(req, nullptr);
      check(q0.has_value() && q0->free_vram == 100,
            "initial quote stamps free_vram");
      if (q0) {
        std::string stale_reason = "dirty";
        check(!full.requote_if_stale(q0->epoch, req, &stale_reason).has_value() && stale_reason.empty(),
              "same room returns nullopt and clears refuse_reason");
        check(full.is_current(q0->epoch) && full.is_current(*q0), "unchanged quote stays current");

        // Drop room 100 -> 50 and immediately call requote_if_stale.
        *free_state = 50;
        check(!full.is_current(q0->epoch) && !full.is_current(*q0),
              "is_current reads backend first and detects room drop");
        std::string r1;
        auto q1 = full.requote_if_stale(q0->epoch, req, &r1);
        check(q1.has_value() && q1->epoch > q0->epoch && q1->free_vram == 50,
              "requote_if_stale refreshes at strictly higher epoch after room drop");
        if (q1) {
          // Bump resource_generation with unchanged free_vram and immediately call requote_many_if_stale.
          *gen_state = 7;
          std::string r2;
          auto q2 = full.requote_many_if_stale(q1->epoch, {req}, &r2);
          check(q2.has_value() && q2->epoch > q1->epoch &&
                    !full.resolve_quote(q1->epoch, q1->candidates[0].quote_id).has_value(),
                "requote_many_if_stale reads backend first and detects resource_generation bump");
          check(!full.is_current(*q1), "is_current(quote) rejects stale resource_generation");
        }
      }
    }

    // Per-enumeration drafter demotion advances epoch and stamps distinct active_drafters.
    {
      plan::MemoryEntry target;
      target.layer = 0;
      target.expert = 0;
      target.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry drafter;
      drafter.layer = 0;
      drafter.expert = 0;
      drafter.kind = plan::MemoryEntry::Kind::drafter_cell;
      drafter.drafter_id = 0;
      drafter.demotable = true;
      auto be = base_be();
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 80;
        return tc;
      };
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 0;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 0;
        s.copies = 0;
        s.strata_from = 0;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.drafter_quote = [](int, const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::DrafterQuote q;
        q.device_bytes = 20;
        q.prefill_traffic = plan::MemoryNeeded::CandidateQuote::TrafficTerm::not_applicable(TP::prefill);
        q.decode_traffic = {0, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
        return q;
      };
      be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::InterimQuoteRequest>> {
        plan::InterimQuoteRequest r;
        r.layout = layout;
        r.gpu_layers = 1;
        r.gpu_experts_per_layer = 1;
        r.rows_per_pass = 1024;
        r.kv_full_precision_rows = 0;
        return std::vector<plan::InterimQuoteRequest>{r};
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries({target, drafter});
      flyx_seq_layout layout{8192, 0, FLYX_KV_AUTO, 2, 0, 0};
      plan::MemoryTable::EnumerateOptions opts_all;
      opts_all.gpu_layers = {1};
      opts_all.gpu_experts = {1};
      opts_all.base_rows = 1024;
      opts_all.align_rows = 16;
      opts_all.max_rows = 1024;
      opts_all.kv_rows = {0};
      plan::MemoryTable::EnumerateOptions opts_demoted = opts_all;
      opts_demoted.demoted_drafters = {0};

      auto q_all = full.enumerate(opts_all, layout, nullptr);
      auto q_demoted = full.enumerate(opts_demoted, layout, nullptr);
      check(q_all.has_value() && q_demoted.has_value(), "both all-drafter and demoted enumerations quote");
      if (q_all && q_demoted) {
        check(q_all->candidates[0].device_bytes == 100 && q_demoted->candidates[0].device_bytes == 80,
              "demotion drops drafter bill from 100 to 80");
        check(q_all->active_drafters == std::vector<int>{0} && q_demoted->active_drafters.empty(),
              "active_drafters tracks effective drafter set");
        check(q_demoted->epoch > q_all->epoch, "per-enumeration drafter demotion advances epoch");
        check(!full.is_current(*q_all) && !full.is_current(q_all->epoch),
              "old all-drafter quote fails is_current after demoted enumeration");
        check(full.is_current(*q_demoted), "latest demoted quote is current");

        // Requoting with full.demoted_ ({0} active) after a demoted enumeration ({} active)
        // must detect the model-set mismatch and refresh at a strictly higher epoch.
        plan::InterimQuoteRequest req;
        req.layout = layout;
        req.gpu_layers = 1;
        req.gpu_experts_per_layer = 1;
        req.rows_per_pass = 1024;
        req.kv_full_precision_rows = 0;
        std::string requote_reason;
        auto q_refreshed = full.requote_if_stale(q_demoted->epoch, req, &requote_reason);
        check(q_refreshed.has_value(),
              "requote_if_stale refreshes after per-enumeration demotion vs default demoted_");
        if (q_refreshed) {
          check(q_refreshed->epoch > q_demoted->epoch &&
                    q_refreshed->active_drafters == std::vector<int>{0} &&
                    q_refreshed->candidates[0].device_bytes == 100,
                "refreshed quote advances epoch and restores default drafter bill (100 bytes)");
          check(!full.is_current(*q_demoted),
                "demoted quote fails is_current after default-set requote");
          plan::MemoryNeeded mixed_epoch_quote = *q_refreshed;
          mixed_epoch_quote.candidates.push_back(q_demoted->candidates[0]);
          check(!full.is_current(mixed_epoch_quote),
                "is_current rejects MemoryNeeded carrying a stale candidate epoch");
        }
      }
    }
  }

  {  // Round 4: one term per drafter+phase, phase-unit checks, estimate pass-through, immutable quote_id.
    using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
    using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
    using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
    using TT = plan::MemoryNeeded::CandidateQuote::TrafficTerm;
    using DRT = plan::MemoryNeeded::CandidateQuote::DiskReadTerm;

    auto base_be = []() {
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        s.disk_staging_budget = 4ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 1ull << 20;
        return tc;
      };
      be.seq_size = [](const plan::InterimQuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = (req.layout.max_ctx == 8192) ? 512ull : 256ull;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 2;
        s.strata_from = 64;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 64ull << 20; };
      be.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
      };
      return be;
    };
    auto single_req = []() {
      auto r = canned_request();
      r.gpu_layers = 1;
      r.gpu_experts_per_layer = 1;
      r.rows_per_pass = 1024;
      r.kv_full_precision_rows = 0;
      r.layout.strata_from = 0;
      r.layout.max_ctx = 4096;
      return r;
    };
    auto weight_only = []() {
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      return std::vector<plan::MemoryEntry>{e};
    };

    // 1. [a+b, c] vs [a, b+c] external drafters stay distinct and never collapse into a+b+c.
    {
      auto two_drafters = [&]() {
        auto v = weight_only();
        for (int id : {0, 1}) {
          plan::MemoryEntry d;
          d.layer = 0;
          d.expert = 0;
          d.kind = plan::MemoryEntry::Kind::drafter_cell;
          d.drafter_id = id;
          d.demotable = true;
          v.push_back(d);
        }
        return v;
      };
      auto run_pair = [&](const std::string& s0, const std::string& s1) {
        auto be = base_be();
        be.drafter_quote = [s0, s1](int id, const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::DrafterQuote q;
          q.prefill_traffic = TT::not_applicable(TP::prefill);
          q.decode_traffic = {100, TP::decode, TU::bytes_per_round, TS::measured, id == 0 ? s0 : s1};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(two_drafters());
        return full.memory_needed(single_req(), nullptr);
      };
      auto qa = run_pair("a+b", "c");
      auto qb = run_pair("a", "b+c");
      check(qa.has_value() && qb.has_value(), "both drafter scope pairs quote cleanly");
      if (qa && qb) {
        check(qa->candidates[0].drafter_traffic != qb->candidates[0].drafter_traffic &&
                  qa->candidates[0].drafter_traffic[0].decode.scope == "a+b" &&
                  qa->candidates[0].drafter_traffic[1].decode.scope == "c" &&
                  qb->candidates[0].drafter_traffic[0].decode.scope == "a" &&
                  qb->candidates[0].drafter_traffic[1].decode.scope == "b+c",
              "[a+b, c] and [a, b+c] stay distinct and never collapse into a+b+c");
      }
    }

    // 2. Phase-unit validation, missing phase, and applies=false rules.
    {
      auto mtp_entries = [&]() {
        auto v = weight_only();
        plan::MemoryEntry mtp;
        mtp.layer = 1;
        mtp.kind = plan::MemoryEntry::Kind::mtp_tail;
        v.push_back(mtp);
        return v;
      };
      // Prefill rejects decode-only units (bytes_per_round, bytes_per_token, bytes_per_step).
      for (TU bad_unit : {TU::bytes_per_round, TU::bytes_per_token, TU::bytes_per_step}) {
        auto be = base_be();
        be.mtp_quote = [bad_unit](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::MtpQuote q;
          q.prefill_context_traffic = {10, TP::prefill, bad_unit, TS::backend_exact, ""};
          q.decode_context_traffic = {10, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
          q.decode_predict_traffic = {10, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("unit invalid for prefill") != std::string::npos,
              "prefill rejects non-prefill TrafficUnit");
      }
      // Decode rejects prefill-only unit (bytes_per_pass).
      {
        auto be = base_be();
        be.mtp_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::MtpQuote q;
          q.prefill_context_traffic = {10, TP::prefill, TU::bytes_per_row, TS::backend_exact, ""};
          q.decode_context_traffic = {10, TP::decode, TU::bytes_per_pass, TS::backend_exact, ""};
          q.decode_predict_traffic = {10, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("unit invalid for decode") != std::string::npos,
              "decode rejects bytes_per_pass TrafficUnit");
      }
      // bytes_per_row is valid for both prefill and decode.
      {
        auto be = base_be();
        be.mtp_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::MtpQuote q;
          q.bills.prefill_kv_bytes = 10;
          q.bills.decode_kv_bytes = 20;
          q.prefill_context_traffic = {10, TP::prefill, TU::bytes_per_row, TS::backend_exact, ""};
          q.decode_context_traffic = {20, TP::decode, TU::bytes_per_row, TS::backend_exact, ""};
          q.decode_predict_traffic = TT::not_applicable(TP::decode);
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(mtp_entries());
        check(full.memory_needed(single_req(), nullptr).has_value(),
              "bytes_per_row passes for both prefill and decode and not_applicable passes");
      }
      // applies=false with nonzero bytes refuses.
      {
        auto be = base_be();
        be.mtp_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::MtpQuote q;
          q.prefill_context_traffic = TT::not_applicable(TP::prefill);
          q.prefill_context_traffic->bytes = 1;
          q.decode_context_traffic = {20, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
          q.decode_predict_traffic = TT::not_applicable(TP::decode);
          return q;
        };
        plan::MemoryTable::Full full(std::move(be));
        full.set_entries(mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("applies is false with nonzero bytes") != std::string::npos,
              "applies=false with nonzero bytes refuses");
      }
      // Partial PLE link or disk phases refuse even on GPU-only table.
      {
        auto tbl_entries = [&]() {
          auto v = weight_only();
          plan::MemoryEntry tbl;
          tbl.layer = -1;
          tbl.table = 1;
          tbl.kind = plan::MemoryEntry::Kind::table_cell;
          tbl.location = plan::MemoryLocation::gpu;
          v.push_back(tbl);
          return v;
        };
        auto be1 = base_be();
        be1.ple_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::PleQuote q;
          q.prefill_link_traffic = TT::not_applicable(TP::prefill);
          return q;
        };
        plan::MemoryTable::Full f1(std::move(be1));
        f1.set_entries(tbl_entries());
        std::string r1;
        check(!f1.memory_needed(single_req(), &r1) && r1.find("incomplete PLE traffic quote") != std::string::npos,
              "partial PLE link traffic refuses");

        auto be2 = base_be();
        be2.ple_quote = [](const plan::InterimQuoteRequest&) {
          plan::MemoryTable::Full::PleQuote q;
          q.decode_disk_reads = DRT::not_applicable(TP::decode);
          return q;
        };
        plan::MemoryTable::Full f2(std::move(be2));
        f2.set_entries(tbl_entries());
        std::string r2;
        check(!f2.memory_needed(single_req(), &r2) && r2.find("incomplete PLE traffic quote") != std::string::npos,
              "partial PLE disk reads refuses");
      }
    }

    // 3. Estimate terms pass through L2 without standalone rate; non-estimate still refuses; invalid estimate refuses.
    {
      auto all_entries = [&]() {
        auto v = weight_only();
        plan::MemoryEntry mtp;
        mtp.layer = 1;
        mtp.kind = plan::MemoryEntry::Kind::mtp_tail;
        v.push_back(mtp);
        plan::MemoryEntry d;
        d.layer = 0;
        d.expert = 0;
        d.kind = plan::MemoryEntry::Kind::drafter_cell;
        d.drafter_id = 0;
        d.demotable = true;
        v.push_back(d);
        plan::MemoryEntry tbl_ram;
        tbl_ram.layer = -1;
        tbl_ram.table = 1;
        tbl_ram.kind = plan::MemoryEntry::Kind::table_cell;
        tbl_ram.location = plan::MemoryLocation::pinned_ram;
        v.push_back(tbl_ram);
        plan::MemoryEntry tbl_disk;
        tbl_disk.layer = -1;
        tbl_disk.table = 2;
        tbl_disk.kind = plan::MemoryEntry::Kind::table_cell;
        tbl_disk.location = plan::MemoryLocation::disk;
        v.push_back(tbl_disk);
        return v;
      };
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.disk_staging_budget = 4ull << 30;
        s.link_rate_bytes_per_ms = std::nullopt;
        return s;
      };
      be.mtp_quote = [](const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::MtpQuote q;
        q.bills = plan::MemoryTable::mtp_bills(100, 50, 2);
        q.prefill_context_traffic = {100, TP::prefill, TU::bytes_per_pass, TS::estimate, ""};
        q.decode_context_traffic = {100, TP::decode, TU::bytes_per_round, TS::estimate, ""};
        q.decode_predict_traffic = {100, TP::decode, TU::bytes_per_round, TS::estimate, ""};
        return q;
      };
      be.drafter_quote = [](int, const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::DrafterQuote q;
        q.prefill_traffic = {50, TP::prefill, TU::bytes_per_row, TS::estimate, ""};
        q.decode_traffic = {200, TP::decode, TU::bytes_per_round, TS::estimate, ""};
        return q;
      };
      be.ple_quote = [](const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::PleQuote q;
        q.prefill_link_traffic = {300, TP::prefill, TU::bytes_per_pass, TS::estimate, ""};
        q.decode_link_traffic = {400, TP::decode, TU::bytes_per_round, TS::estimate, ""};
        q.prefill_disk_reads = {500, TP::prefill, TU::bytes_per_pass, TS::estimate, "", std::nullopt};
        q.decode_disk_reads = {600, TP::decode, TU::bytes_per_round, TS::estimate, "", std::nullopt};
        return q;
      };
      plan::MemoryTable::Full est_ok(be);
      est_ok.set_entries(all_entries());
      std::string r;
      auto q = est_ok.memory_needed(single_req(), &r);
      check(q.has_value(), "estimate traffic and disk terms pass through L2 when standalone rates are nullopt");
      if (q) {
        check(q->candidates[0].mtp_decode_predict_traffic->source == TS::estimate &&
                  q->candidates[0].drafter_traffic[0].decode.source == TS::estimate &&
                  q->candidates[0].ple_decode_traffic->source == TS::estimate &&
                  q->candidates[0].ple_decode_disk_reads->source == TS::estimate &&
                  !q->candidates[0].ple_decode_disk_reads->read_bytes_per_ms.has_value(),
              "passed-through terms stay explicitly tagged estimate with nullopt disk rate");
      }
      // Invalid unit on an estimate term still refuses.
      auto be_bad_est = be;
      be_bad_est.drafter_quote = [](int, const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::DrafterQuote q;
        q.prefill_traffic = {50, TP::prefill, TU::bytes_per_round, TS::estimate, ""};
        q.decode_traffic = {200, TP::decode, TU::bytes_per_round, TS::estimate, ""};
        return q;
      };
      plan::MemoryTable::Full est_bad(std::move(be_bad_est));
      est_bad.set_entries(all_entries());
      std::string r_bad;
      check(!est_bad.memory_needed(single_req(), &r_bad), "invalid unit on estimate term still refuses");
    }

    // 4. One quote_id per bill: distinct capacity scopes -> distinct quote_id; silent drift caught; mutation fails is_current.
    {
      auto be = base_be();
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(weight_only());
      auto r_4k = single_req();
      r_4k.layout.max_ctx = 4096;
      auto r_8k = single_req();
      r_8k.layout.max_ctx = 8192;
      auto q_4k = full.memory_needed(r_4k, nullptr);
      auto q_8k = full.memory_needed(r_8k, nullptr);
      check(q_4k.has_value() && q_8k.has_value(), "both max_ctx scopes quote");
      if (q_4k && q_8k) {
        check(q_4k->candidates[0].candidate_id == q_8k->candidates[0].candidate_id &&
                  q_4k->epoch == q_8k->epoch &&
                  q_4k->candidates[0].session.device_bytes == 256 &&
                  q_8k->candidates[0].session.device_bytes == 512 &&
                  q_4k->candidates[0].quote_id != q_8k->candidates[0].quote_id,
              "different max_ctx / session bills under same candidate_id+epoch get distinct quote_ids");
      }
      // Check every bill-sizing knob changes quote_id.
      auto q_base = full.memory_needed(r_4k, nullptr);
      auto req_sess = r_4k;
      req_sess.committed_sessions = 2;
      auto req_pre = r_4k;
      req_pre.pre_open = true;
      auto req_ret = r_4k;
      req_ret.return_bytes = 2ull << 30;
      auto req_m = r_4k;
      req_m.layout.method = FLYX_KV_STRATA;
      auto req_ma = r_4k;
      req_ma.layout.method_arg = 4;
      auto req_kt = r_4k;
      req_kt.layout.copy_host = 1;
      auto q_sess = full.memory_needed(req_sess, nullptr);
      auto q_pre = full.memory_needed(req_pre, nullptr);
      auto q_ret = full.memory_needed(req_ret, nullptr);
      auto q_m = full.memory_needed(req_m, nullptr);
      auto q_ma = full.memory_needed(req_ma, nullptr);
      auto q_kt = full.memory_needed(req_kt, nullptr);
      check(q_base && q_sess && q_pre && q_ret && q_m && q_ma && q_kt &&
                q_base->candidates[0].quote_id != q_sess->candidates[0].quote_id &&
                q_base->candidates[0].quote_id != q_pre->candidates[0].quote_id &&
                q_base->candidates[0].quote_id != q_ret->candidates[0].quote_id &&
                q_base->candidates[0].quote_id != q_m->candidates[0].quote_id &&
                q_base->candidates[0].quote_id != q_ma->candidates[0].quote_id &&
                q_base->candidates[0].quote_id != q_kt->candidates[0].quote_id,
            "committed_sessions, pre_open, return_bytes, method, method_arg, copy_host each vary quote_id");

      // Mutating max_ctx without updating quote_id fails is_current.
      if (q_kt) {
        auto mutated = *q_kt;
        mutated.candidates[0].max_ctx = 99999;
        check(!full.is_current(mutated), "is_current rejects mutated CandidateQuote whose quote_id != canonical");
      }

      // Silent backend bill drift (256 -> 512 for identical inputs without snapshot change) advances epoch & refuses collision.
      auto drift_bytes = std::make_shared<uint64_t>(256);
      auto be_drift = base_be();
      be_drift.seq_size = [drift_bytes](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = *drift_bytes;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 2;
        s.strata_from = 64;
        return s;
      };
      plan::MemoryTable::Full drift_table(std::move(be_drift));
      drift_table.set_entries(weight_only());
      auto qd1 = drift_table.memory_needed(r_4k, nullptr);
      check(qd1.has_value() && qd1->candidates[0].session.device_bytes == 256, "first drift baseline quotes 256");
      *drift_bytes = 512;
      std::string drift_reason;
      auto qd_refused = drift_table.memory_needed(r_4k, &drift_reason);
      check(!qd_refused.has_value() &&
                drift_reason.find("bill content changed for identical quote_id") != std::string::npos,
            "silent backend bill drift for same quote_id+epoch refuses and advances epoch");
      auto qd2 = drift_table.memory_needed(r_4k, nullptr);
      check(qd2.has_value() && qd1 && qd2->epoch > qd1->epoch &&
                qd2->candidates[0].session.device_bytes == 512,
            "re-quote after silent drift succeeds at strictly higher epoch with new bill");
    }
  }

  {  // Round 5: L2 immutable issued bill + resolve_quote + Reviewer Cases A & B.
    using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
    using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
    using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
    using TT = plan::MemoryNeeded::CandidateQuote::TrafficTerm;
    using DRT = plan::MemoryNeeded::CandidateQuote::DiskReadTerm;

    auto make_rich_table = [](std::shared_ptr<uint64_t> qsa_round_bytes,
                              std::shared_ptr<uint64_t> free_vram,
                              std::shared_ptr<uint64_t> gen_state) {
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = [free_vram, gen_state]() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = *free_vram;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        s.disk_staging_budget = 8ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        s.resource_generation = *gen_state;
        return s;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        plan::MemoryTable::Full::TargetCapacity tc;
        tc.device_bytes = 100;
        return tc;
      };
      be.seq_size = [qsa_round_bytes](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 10;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 0;
        s.strata_from = 0;
        s.qsa_round_bytes = *qsa_round_bytes;
        s.qsa_prompt_bytes = 512;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.move_bytes = [](const plan::InterimQuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{128, 64};
      };
      be.mtp_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::MtpQuote> {
        plan::MemoryTable::Full::MtpQuote m;
        m.bills.decode_kv_bytes = 64;
        m.bills.decode_predict_bytes = 128;
        m.prefill_context_traffic = TT{0, TP::prefill, TU::bytes_per_pass, TS::backend_exact, ""};
        m.decode_context_traffic = TT{64, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
        m.decode_predict_traffic = TT{128, TP::decode, TU::bytes_per_step, TS::backend_exact, ""};
        return m;
      };
      be.drafter_quote = [](int, const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::DrafterQuote> {
        plan::MemoryTable::Full::DrafterQuote d;
        d.prefill_traffic = TT{0, TP::prefill, TU::bytes_per_pass, TS::backend_exact, ""};
        d.decode_traffic = TT{32, TP::decode, TU::bytes_per_step, TS::backend_exact, ""};
        return d;
      };
      be.ple_quote = [](const plan::InterimQuoteRequest&) -> std::optional<plan::MemoryTable::Full::PleQuote> {
        plan::MemoryTable::Full::PleQuote p;
        p.disk_bytes = 256;
        p.prefill_link_traffic = TT::not_applicable(TP::prefill);
        p.decode_link_traffic = TT::not_applicable(TP::decode);
        p.prefill_disk_reads = DRT{512, TP::prefill, TU::bytes_per_pass, TS::measured, "ple", 500.0};
        p.decode_disk_reads = DRT::not_applicable(TP::decode);
        return p;
      };
      return be;
    };

    auto rich_entries = []() {
      plan::MemoryEntry w;
      w.layer = 0;
      w.expert = 0;
      w.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry m;
      m.layer = 1;
      m.kind = plan::MemoryEntry::Kind::mtp_tail;
      plan::MemoryEntry d;
      d.layer = 0;
      d.kind = plan::MemoryEntry::Kind::drafter_cell;
      d.drafter_id = 1;
      d.demotable = true;
      plan::MemoryEntry p;
      p.layer = -1;
      p.table = 0;
      p.kind = plan::MemoryEntry::Kind::table_cell;
      p.location = plan::MemoryLocation::disk;
      return std::vector<plan::MemoryEntry>{w, m, d, p};
    };

    auto rich_req = []() {
      auto r = canned_request();
      r.gpu_layers = 1;
      r.gpu_experts_per_layer = 1;
      r.rows_per_pass = 1024;
      r.kv_full_precision_rows = 0;
      r.layout.strata_from = 0;
      r.layout.max_ctx = 8192;
      return r;
    };

    // Reviewer Case A: Mutated bill copy (device_bytes 100 -> 1 or ANY bill field) fails is_current.
    {
      auto qsa = std::make_shared<uint64_t>(4096);
      auto free_vram = std::make_shared<uint64_t>(32ull << 30);
      auto gen = std::make_shared<uint64_t>(0);
      plan::MemoryTable::Full full(make_rich_table(qsa, free_vram, gen));
      full.set_entries(rich_entries());
      auto req = rich_req();
      auto quoted = full.memory_needed(req, nullptr);
      check(quoted.has_value() && quoted->candidates.size() == 1 && quoted->candidates[0].device_bytes == 100,
            "Round 5 rich baseline quotes device_bytes = 100");
      if (quoted) {
        const auto& orig = quoted->candidates[0];
        check(full.is_current(*quoted) && full.is_current(orig), "unmodified issued quote passes both is_current overloads");
        auto resolved = full.resolve_quote(quoted->epoch, orig.quote_id, nullptr);
        check(resolved.has_value() && *resolved == orig, "resolve_quote returns exact authoritative CandidateQuote");
        std::string bad_reason;
        check(!full.resolve_quote(quoted->epoch, "Q|UNKNOWN", &bad_reason).has_value() &&
                  bad_reason.find("unknown quote_id") != std::string::npos,
              "resolve_quote refuses unknown quote_id");

        // Case A exact mutation: device_bytes 100 -> 1.
        auto mut_dev = *quoted;
        mut_dev.candidates[0].device_bytes = 1;
        check(!full.is_current(mut_dev) && !full.is_current(mut_dev.candidates[0]),
              "Case A: mutating device_bytes 100->1 fails both is_current(MemoryNeeded) and is_current(CandidateQuote)");

        // Mutating session, download_bytes, QSA decode traffic, MTP, drafter traffic, PLE disk reads, or free_vram.
        auto check_cand_mutation = [&](auto mutate_fn, const char* label) {
          auto copy_needed = *quoted;
          mutate_fn(copy_needed.candidates[0]);
          check(!full.is_current(copy_needed) && !full.is_current(copy_needed.candidates[0]), label);
        };
        check_cand_mutation([](auto& c) { c.session.device_bytes = 1; }, "mutating session fails is_current");
        check_cand_mutation([](auto& c) { c.download_bytes = 0; }, "mutating download_bytes fails is_current");
        check_cand_mutation([](auto& c) { c.qsa_decode_traffic->bytes = 1; },
                            "mutating qsa_decode_traffic fails is_current");
        check_cand_mutation([](auto& c) { c.mtp_decode_predict_traffic->bytes = 1; },
                            "mutating mtp_decode_predict_traffic fails is_current");
        check_cand_mutation([](auto& c) { c.drafter_traffic[0].decode.bytes = 1; },
                            "mutating drafter_traffic fails is_current");
        check_cand_mutation([](auto& c) { c.ple_prefill_disk_reads->bytes = 1; },
                            "mutating ple_prefill_disk_reads fails is_current");

        auto mut_vram = *quoted;
        mut_vram.free_vram = 1;
        check(!full.is_current(mut_vram), "mutating top-level free_vram fails is_current(MemoryNeeded)");

        // Bumping resource_generation invalidates resolve_quote for old epoch.
        *gen = 1;
        std::string stale_err;
        check(!full.resolve_quote(quoted->epoch, orig.quote_id, &stale_err).has_value() &&
                  stale_err.find("stale quote epoch") != std::string::npos,
              "resolve_quote refuses stale epoch after resource_generation bump");
      }
    }

    // Reviewer Case B: Backend QSA traffic changes 4,096 -> 8,192 without snapshot change.
    {
      auto qsa = std::make_shared<uint64_t>(4096);
      auto free_vram = std::make_shared<uint64_t>(32ull << 30);
      auto gen = std::make_shared<uint64_t>(0);
      plan::MemoryTable::Full full(make_rich_table(qsa, free_vram, gen));
      full.set_entries(rich_entries());
      auto req = rich_req();
      auto q1 = full.memory_needed(req, nullptr);
      check(q1.has_value() && q1->candidates[0].qsa_round_bytes == 4096 &&
                q1->candidates[0].qsa_decode_traffic && q1->candidates[0].qsa_decode_traffic->bytes == 4096,
            "Case B baseline quotes qsa_round_bytes = 4096");
      if (q1) {
        const uint64_t E = q1->epoch;
        const std::string qid = q1->candidates[0].quote_id;
        *qsa = 8192;
        std::string why;
        auto q_collision = full.memory_needed(req, &why);
        check(!q_collision.has_value() &&
                  why.find("bill content changed for identical quote_id") != std::string::npos,
              "Case B: 4096->8192 QSA drift at same (epoch, quote_id) refuses instead of emitting conflicting bill");
        check(!full.is_current(*q1) && !full.is_current(q1->candidates[0]),
              "Case B: old 4096 quote is no longer current after drift refusal");
        check(!full.resolve_quote(E, qid).has_value(),
              "Case B: resolve_quote refuses old (E, quote_id) after epoch advance");
        auto q2 = full.memory_needed(req, nullptr);
        check(q2.has_value() && q2->epoch == E + 1 && q2->candidates[0].qsa_round_bytes == 8192 &&
                  q2->candidates[0].qsa_decode_traffic && q2->candidates[0].qsa_decode_traffic->bytes == 8192 &&
                  full.resolve_quote(q2->epoch, q2->candidates[0].quote_id) == q2->candidates[0],
              "Case B: next quote at E+1 succeeds with 8192 and updates resolve_quote");
      }
    }

    // InterimMemoryTable resolve_quote + is_current(CandidateQuote) + drift enforcement.
    {
      auto ib_qsa = std::make_shared<uint64_t>(4096);
      auto ib = canned_backend();
      ib.seq_size = [ib_qsa](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.qsa_round_bytes = *ib_qsa;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      plan::InterimMemoryTable interim(std::move(ib));
      auto qi1 = interim.memory_needed(canned_request(), nullptr);
      check(qi1.has_value(), "InterimMemoryTable baseline quote succeeds");
      if (qi1) {
        const auto& c = qi1->candidates[0];
        check(interim.is_current(c), "InterimMemoryTable::is_current(CandidateQuote) accepts authoritative bill");
        auto mut_c = c;
        mut_c.device_bytes = 1;
        check(!interim.is_current(mut_c), "InterimMemoryTable::is_current rejects mutated CandidateQuote");
        auto r = interim.resolve_quote(qi1->epoch, c.quote_id, nullptr);
        check(r.has_value() && *r == c, "InterimMemoryTable::resolve_quote returns exact issued bill");

        *ib_qsa = 8192;
        std::string why;
        auto qi_drift = interim.memory_needed(canned_request(), &why);
        check(!qi_drift.has_value() &&
                  why.find("bill content changed for identical quote_id") != std::string::npos,
              "InterimMemoryTable refuses QSA traffic drift under same (epoch, quote_id) and advances epoch");
        check(!interim.resolve_quote(qi1->epoch, c.quote_id).has_value(),
              "InterimMemoryTable::resolve_quote refuses stale epoch after drift");
      }
    }
  }

  {  // Round 7: Fallback sweep refusals across interim_memory_needed and MemoryTable::Full.
    using TP = plan::MemoryNeeded::CandidateQuote::TrafficPhase;
    using TU = plan::MemoryNeeded::CandidateQuote::TrafficUnit;
    using TS = plan::MemoryNeeded::CandidateQuote::TrafficSource;
    using DRT = plan::MemoryNeeded::CandidateQuote::DiskReadTerm;

    // Interim: rows_per_pass <= 0, seq->pinned > seq->host, committed_sessions < 0, empty current_candidate_id.
    {
      plan::InterimMemoryTable interim(canned_backend());
      auto bad_rows = canned_request();
      bad_rows.rows_per_pass = 0;
      std::string r_rows;
      check(!interim.memory_needed(bad_rows, &r_rows).has_value() &&
                r_rows.find("rows_per_pass") != std::string::npos,
            "interim_memory_needed refuses rows_per_pass <= 0");

      auto neg_sess = canned_request();
      neg_sess.committed_sessions = -1;
      std::string r_sess;
      check(!interim.memory_needed(neg_sess, &r_sess).has_value() &&
                r_sess.find("committed_sessions") != std::string::npos,
            "interim_memory_needed refuses negative committed_sessions");

      auto empty_cur = canned_request();
      empty_cur.current_candidate_id = std::string("");
      std::string r_cur;
      check(!interim.memory_needed(empty_cur, &r_cur).has_value() &&
                r_cur.find("current_candidate_id") != std::string::npos,
            "interim_memory_needed refuses empty current_candidate_id");

      auto bad_seq_be = canned_backend();
      bad_seq_be.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.host = 100;
        s.pinned = 200;
        return s;
      };
      plan::InterimMemoryTable bad_seq(std::move(bad_seq_be));
      std::string r_pin;
      check(!bad_seq.memory_needed(canned_request(), &r_pin).has_value() &&
                r_pin.find("pinned exceeds host") != std::string::npos,
            "interim_memory_needed refuses seq->pinned > seq->host");
    }

    // Full: pinned > host, qsa_traffic_provenance nullopt, negative committed_sessions, empty current_candidate_id,
    // MTP zero bill vs nonzero traffic, PLE host bytes without RAM tag, PLE disk_staging without disk tag.
    auto make_full_base = []() {
      plan::MemoryTable::Full::Backend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        s.disk_staging_budget = 8ull << 30;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be.target_capacity = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::TargetCapacity> {
        return plan::MemoryTable::Full::TargetCapacity{100, 0, 0};
      };
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device_positions = 2048;
        return s;
      };
      be.workspace_quote = [](const plan::InterimQuoteRequest&) -> std::optional<uint64_t> { return 0; };
      return be;
    };
    auto base_entries = []() {
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      return std::vector<plan::MemoryEntry>{e};
    };
    auto base_req = []() {
      auto r = canned_request();
      r.gpu_layers = 1;
      r.gpu_experts_per_layer = 1;
      r.rows_per_pass = 1024;
      r.kv_full_precision_rows = 0;
      return r;
    };

    {
      auto be = make_full_base();
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(base_entries());
      auto neg_sess = base_req();
      neg_sess.committed_sessions = -2;
      std::string r1;
      check(!full.memory_needed(neg_sess, &r1).has_value() && r1.find("committed_sessions") != std::string::npos,
            "Full refuses negative committed_sessions");

      auto empty_cur = base_req();
      empty_cur.current_candidate_id = std::string("");
      std::string r2;
      check(!full.memory_needed(empty_cur, &r2).has_value() && r2.find("current_candidate_id") != std::string::npos,
            "Full refuses empty current_candidate_id");
    }
    {
      auto be = make_full_base();
      be.seq_size = [](const plan::InterimQuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.host = 50;
        s.pinned = 100;
        s.device_positions = 2048;
        return s;
      };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(base_entries());
      std::string r;
      check(!full.memory_needed(base_req(), &r).has_value() && r.find("pinned exceeds host") != std::string::npos,
            "Full refuses seq->pinned > seq->host");
    }
    {
      auto be = make_full_base();
      be.qsa_traffic_provenance = [](const plan::InterimQuoteRequest&)
          -> std::optional<plan::MemoryTable::Full::Backend::QsaTrafficProvenance> { return std::nullopt; };
      plan::MemoryTable::Full full(std::move(be));
      full.set_entries(base_entries());
      std::string r;
      check(!full.memory_needed(base_req(), &r).has_value() && r.find("QSA traffic provenance") != std::string::npos,
            "Full refuses when installed qsa_traffic_provenance returns nullopt");
    }
    {
      auto be = make_full_base();
      be.mtp_quote = [](const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::MtpQuote m;
        // bills left 0, yet decode_predict_traffic carries nonzero bytes!
        m.prefill_context_traffic = {0, TP::prefill, TU::bytes_per_pass, TS::backend_exact, ""};
        m.decode_context_traffic = {0, TP::decode, TU::bytes_per_round, TS::backend_exact, ""};
        m.decode_predict_traffic = {64, TP::decode, TU::bytes_per_step, TS::backend_exact, ""};
        return m;
      };
      plan::MemoryTable::Full full(std::move(be));
      auto entries = base_entries();
      plan::MemoryEntry mtp;
      mtp.layer = 1;
      mtp.kind = plan::MemoryEntry::Kind::mtp_tail;
      entries.push_back(mtp);
      full.set_entries(entries);
      std::string r;
      check(!full.memory_needed(base_req(), &r).has_value() &&
                r.find("inconsistent MTP traffic") != std::string::npos,
            "Full refuses MTP bills == 0 paired with nonzero traffic");
    }
    {
      // PLE reports host_pinned_bytes > 0 on a GPU-tagged table entry without link traffic -> must refuse!
      auto be = make_full_base();
      be.ple_quote = [](const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::PleQuote p;
        p.host_pinned_bytes = 64;
        return p;
      };
      plan::MemoryTable::Full full(std::move(be));
      auto entries = base_entries();
      plan::MemoryEntry tbl;
      tbl.layer = -1;
      tbl.table = 0;
      tbl.kind = plan::MemoryEntry::Kind::table_cell;
      tbl.location = plan::MemoryLocation::gpu;
      entries.push_back(tbl);
      full.set_entries(entries);
      std::string r;
      check(!full.memory_needed(base_req(), &r).has_value() &&
                r.find("missing PLE link traffic") != std::string::npos,
            "Full refuses PLE host bytes without link traffic even without RAM table tag");
    }
    {
      // PLE reports disk_staging_device_bytes > 0 on a GPU-tagged table entry without disk reads -> must refuse!
      auto be = make_full_base();
      be.ple_quote = [](const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::PleQuote p;
        p.disk_staging_device_bytes = 64;
        return p;
      };
      plan::MemoryTable::Full full(std::move(be));
      auto entries = base_entries();
      plan::MemoryEntry tbl;
      tbl.layer = -1;
      tbl.table = 0;
      tbl.kind = plan::MemoryEntry::Kind::table_cell;
      tbl.location = plan::MemoryLocation::gpu;
      entries.push_back(tbl);
      full.set_entries(entries);
      std::string r;
      check(!full.memory_needed(base_req(), &r).has_value() &&
                r.find("missing PLE disk read") != std::string::npos,
            "Full refuses PLE disk staging bytes without disk reads even without disk table tag");

      // And with disk reads present but missing disk_staging_budget -> must refuse!
      auto be2 = make_full_base();
      be2.resource_snapshot = []() -> std::optional<plan::MemoryTable::Full::ResourceSnapshot> {
        plan::MemoryTable::Full::ResourceSnapshot s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        s.disk_staging_budget = std::nullopt;
        s.link_rate_bytes_per_ms = 3000.0;
        return s;
      };
      be2.ple_quote = [](const plan::InterimQuoteRequest&) {
        plan::MemoryTable::Full::PleQuote p;
        p.disk_staging_device_bytes = 64;
        p.prefill_disk_reads = DRT::not_applicable(TP::prefill);
        p.decode_disk_reads = DRT::not_applicable(TP::decode);
        return p;
      };
      plan::MemoryTable::Full full2(std::move(be2));
      full2.set_entries(entries);
      std::string r2;
      check(!full2.memory_needed(base_req(), &r2).has_value() &&
                r2.find("missing disk staging budget") != std::string::npos,
            "Full refuses PLE disk staging bytes when disk_staging_budget is nullopt");
    }
  }

  return flyx::test::finish("memory_table_test");
}
