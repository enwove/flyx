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

  {  // Full unified matrix: MoE cells by layer group and dense single-column rows.
    plan::MemoryEntry moe;
    moe.layer = 2;
    moe.expert = 3;
    moe.location = plan::MemoryLocation::pinned_ram;
    moe.bytes = 1ull << 20;
    moe.kind = plan::MemoryEntry::Kind::moe_expert;
    moe.layer_group = 1;
    check(moe.valid(), "MoE cell validates");
    check(moe.is_target() && !moe.is_drafter() && moe.can_borrow(), "MoE target borrowable");
    plan::MemoryEntry dense;
    dense.layer = 0;
    dense.expert = -1;
    dense.kind = plan::MemoryEntry::Kind::dense_row;
    dense.layer_group = 0;
    check(dense.valid(), "dense single-column row validates");
    plan::MemoryEntry bad_dense = dense;
    bad_dense.expert = 1;
    check(!bad_dense.valid(), "dense row with expert != -1 is invalid");
    check(plan::MemoryTable::check_entries({moe, dense}) == std::nullopt, "MoE plus dense matrix validates");
    auto backend = canned_backend();
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      return m;
    };
    plan::MemoryTable::Full full(std::move(backend));
    full.set_entries({moe, dense});
    std::string reason;
    auto q = full.memory_needed(canned_request(), &reason);
    check(q.has_value(), "full matrix with MoE and dense quotes");
    if (q) {
      check(q->epoch == full.epoch(), "full quote stamped with table epoch");
      check(q->candidates[0].epoch == full.epoch(), "full candidate carries table epoch");
    }
  }

  {  // Full MTP tail rows: last rows with two-bill accounting.
    plan::MemoryEntry w0;
    w0.layer = 0;
    w0.expert = 0;
    w0.kind = plan::MemoryEntry::Kind::moe_expert;
    plan::MemoryEntry mtp;
    mtp.layer = 8;
    mtp.expert = -1;
    mtp.kind = plan::MemoryEntry::Kind::mtp_tail;
    check(plan::MemoryTable::check_entries({w0, mtp}) == std::nullopt, "MTP tail as last row validates");
    plan::MemoryEntry early_mtp = mtp;
    early_mtp.layer = 0;
    plan::MemoryEntry late_w = w0;
    late_w.layer = 9;
    check(plan::MemoryTable::check_entries({early_mtp, late_w}) != std::nullopt,
          "MTP tail not last refuses");
    const auto bills = plan::MemoryTable::mtp_bills(1ull << 20, 1ull << 18, 4);
    check(bills.prefill_kv_bytes == (1ull << 20) && bills.prefill_predict_bytes == 0,
          "prefill bills MTP KV/context with zero predict work");
    check(bills.decode_kv_bytes == (1ull << 20) && bills.decode_predict_bytes == (4ull << 18),
          "decode bills both KV/context and predict at speculative depth");
    const auto zero = plan::MemoryTable::mtp_bills(100, 50, 0);
    check(zero.prefill_predict_bytes == 0 && zero.decode_predict_bytes == 0,
          "zero depth predicts nothing");
  }

  {  // Full external drafters: independent sub-matrices, demotable while target is not.
    plan::MemoryEntry target;
    target.layer = 0;
    target.expert = 0;
    target.kind = plan::MemoryEntry::Kind::moe_expert;
    target.drafter_id = -1;
    target.demotable = false;
    plan::MemoryEntry drafter;
    drafter.layer = 0;
    drafter.expert = 0;
    drafter.kind = plan::MemoryEntry::Kind::drafter_cell;
    drafter.drafter_id = 0;
    drafter.demotable = true;
    drafter.bytes = 1ull << 20;
    // Same coordinates but different sub-matrices: independent check sees
    // sharing and refuses (never share target cells).
    check(!plan::MemoryTable::drafter_independent({target, drafter}), "shared coordinates are not independent");
    plan::MemoryEntry drafter_elsewhere = drafter;
    drafter_elsewhere.layer = 99;
    check(plan::MemoryTable::drafter_independent({target, drafter_elsewhere}),
          "disjoint drafter sub-matrix is independent");
    check(!target.demotable && drafter_elsewhere.demotable, "drafter demotable while target never is");
    plan::MemoryEntry bad_drafter = drafter_elsewhere;
    bad_drafter.demotable = false;
    check(!bad_drafter.valid(), "drafter cell without demotable is invalid");
    plan::MemoryEntry bad_target = target;
    bad_target.demotable = true;
    check(!bad_target.valid(), "target cell marked demotable is invalid");
    auto backend = canned_backend();
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      return m;
    };
    plan::MemoryTable::Full sharing(std::move(backend));
    sharing.set_entries({target, drafter});
    std::string reason;
    check(!sharing.memory_needed(canned_request(), &reason), "shared drafter/target cells refuse");
    check(!reason.empty(), "sharing refusal names the resource");
  }

  {  // Full KV cells: attributed to layer, separate ceilings, never borrowable.
    plan::MemoryEntry kv;
    kv.layer = 3;
    kv.expert = -1;
    kv.kind = plan::MemoryEntry::Kind::kv_cell;
    kv.borrowable = false;
    kv.location = plan::MemoryLocation::pinned_ram;
    kv.bytes = 1ull << 20;
    check(kv.valid() && kv.is_kv() && !kv.can_borrow(), "KV cell validates and never borrows");
    plan::MemoryEntry bad_kv = kv;
    bad_kv.borrowable = true;
    check(!bad_kv.valid(), "borrowable KV is invalid by construction");
    check(plan::MemoryTable::check_entry(bad_kv).has_value(), "borrowable KV names the invariant");
    auto backend = canned_backend();
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      return m;
    };
    plan::MemoryTable::Full full(std::move(backend));
    full.set_entries({kv});
    std::string reason;
    check(full.memory_needed(canned_request(), &reason).has_value(), "valid KV matrix quotes");
    plan::MemoryTable::Full bad(std::move(canned_backend()));
    // canned backend needs large free for the quote below; fix it up.
    bad.set_entries({bad_kv});
    std::string bad_reason;
    // Replace backend memory via a fresh table with large free: rebuild.
    auto backend2 = canned_backend();
    backend2.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      return m;
    };
    plan::MemoryTable::Full bad2(std::move(backend2));
    bad2.set_entries({bad_kv});
    check(!bad2.memory_needed(canned_request(), &bad_reason), "borrowable KV matrix refuses");
    check(bad_reason.find("borrowable") != std::string::npos, "KV refusal names borrowable invariant");
  }

  {  // Full PLE/vision tables across four tiers with dual host ceilings.
    for (auto loc :
         {plan::MemoryLocation::gpu, plan::MemoryLocation::pinned_ram, plan::MemoryLocation::pageable_ram,
          plan::MemoryLocation::disk}) {
      plan::MemoryEntry t;
      t.layer = -1;
      t.table = 7;
      t.kind = plan::MemoryEntry::Kind::table_cell;
      t.location = loc;
      t.bytes = 1ull << 20;
      check(t.valid() && t.is_table(), "PLE table cell validates at every tier");
    }
    plan::MemoryEntry bad_table;
    bad_table.kind = plan::MemoryEntry::Kind::table_cell;
    bad_table.table = -1;
    check(!bad_table.valid(), "table cell without table id is invalid");
    // Non-pageable PLE bounded by both ceilings.
    check(plan::MemoryTable::ple_fits(1ull << 30, false, 2ull << 30, 2ull << 30, 4ull << 30),
          "1 GiB non-pageable table fits 2 GiB pinned and pageable");
    std::string why;
    check(!plan::MemoryTable::ple_fits(3ull << 30, false, 2ull << 30, 4ull << 30, 8ull << 30, &why),
          "3 GiB non-pageable table over 2 GiB pinned refuses");
    check(why.find("pinned") != std::string::npos, "pinned refusal names the ceiling");
    check(!plan::MemoryTable::ple_fits(3ull << 30, false, 4ull << 30, 2ull << 30, 8ull << 30, &why),
          "3 GiB non-pageable table over 2 GiB pageable refuses");
    check(why.find("pageable") != std::string::npos, "pageable refusal names the ceiling");
    check(!plan::MemoryTable::ple_fits(1ull << 30, false, std::nullopt, 2ull << 30, 4ull << 30, &why),
          "unknown pinned room refuses");
    check(why.find("pinned") != std::string::npos, "unknown pinned refusal names the budget");
    check(plan::MemoryTable::ple_fits(0, false, std::nullopt, std::nullopt, std::nullopt),
          "zero bytes fit unknown room");
    check(plan::MemoryTable::ple_fits(1ull << 30, false, UINT64_MAX, UINT64_MAX, UINT64_MAX),
          "uncapped host room fits (cap 0 means uncapped, never zero room)");
  }

  {  // Full backend byte truth: separate books, per-candidate sessions, explicit refusals.
    auto backend = canned_backend();
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      m.total = 48ull << 30;
      return m;
    };
    plan::MemoryTable::Full full(std::move(backend));
    plan::MemoryEntry kv;
    kv.layer = 1;
    kv.kind = plan::MemoryEntry::Kind::kv_cell;
    kv.borrowable = false;
    full.set_entries({kv});
    full.set_shape(plan::MemorySizeCalculator{});
    std::string reason;
    auto q = full.memory_needed(canned_request(), &reason);
    check(q.has_value(), "full byte-truth quote succeeds");
    if (q) {
      check(q->candidates[0].device_bytes == (12ull << 30), "weights bytes from estimate_load only");
      check(q->candidates[0].session.device_bytes == (1ull << 30), "session bytes from seq_size only");
      check(q->candidates[0].qsa_round_bytes && q->candidates[0].qsa_prompt_bytes,
            "QSA traffic in its own optional book, never capacity");
      check(q->candidates[0].qsa_round_bytes != q->candidates[0].session.device_bytes,
            "traffic never substituted for capacity");
      check(q->shape.valid(), "full shape validates via L2 owner");
    }
    // Missing backend quotes refuse naming the resource.
    for (int missing = 0; missing < 4; ++missing) {
      auto b = canned_backend();
      b.memory = []() -> std::optional<flyx_memory_info> {
        flyx_memory_info m = canned_mem();
        m.free = 32ull << 30;
        return m;
      };
      if (missing == 0)
        b.estimate_load = []() -> std::optional<flyx_load_estimate> { return std::nullopt; };
      else if (missing == 1)
        b.seq_size = [](const flyx_seq_layout&) -> std::optional<flyx_seq_size> { return std::nullopt; };
      else if (missing == 2)
        b.memory = []() -> std::optional<flyx_memory_info> { return std::nullopt; };
      else
        b.workspace_quotes = []() -> std::optional<std::vector<plan::MemoryNeeded::Workspace>> {
          return std::nullopt;
        };
      plan::MemoryTable::Full t(std::move(b));
      std::string r;
      check(!t.memory_needed(canned_request(), &r), "missing backend quote refuses");
      check(!r.empty(), "refusal names the missing resource");
    }
    // Per-candidate sessions never shared across a batch.
    {
      auto b = canned_backend();
      b.estimate_load = []() -> std::optional<flyx_load_estimate> {
        flyx_load_estimate e = canned_estimate();
        e.weights_bytes = 0;
        e.offload_pinned_bytes = 0;
        e.offload_pageable_bytes = 0;
        return e;
      };
      b.seq_size = [](const flyx_seq_layout& layout) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.host = 0;
        s.pinned = 0;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        s.device = (layout.max_ctx == 8192) ? 1 : 100;
        return s;
      };
      b.memory = []() -> std::optional<flyx_memory_info> {
        flyx_memory_info m = canned_mem();
        m.free = 50;
        m.total = 64;
        return m;
      };
      b.workspace_quotes = []() -> std::optional<std::vector<plan::MemoryNeeded::Workspace>> {
        return std::vector<plan::MemoryNeeded::Workspace>{{1024, 0}};
      };
      b.move_bytes = [](const plan::InterimQuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0, 0};
      };
      plan::MemoryTable::Full t(std::move(b));
      plan::InterimQuoteRequest ra = canned_request();
      ra.layout.max_ctx = 8192;
      ra.return_bytes = std::nullopt;
      plan::InterimQuoteRequest rb = canned_request();
      rb.layout.max_ctx = 16384;
      rb.return_bytes = std::nullopt;
      std::string r;
      auto qq = t.memory_needed_many({ra, rb}, &r);
      check(qq.has_value() && qq->candidates.size() == 2, "full batch quotes two per-candidate sessions");
      if (qq) {
        check(qq->candidates[0].session.device_bytes == 1 && qq->candidates[1].session.device_bytes == 100,
              "each full candidate carries its own session bill, never shared");
      }
    }
  }

  {  // Full enumeration, lossless ids, epochs, and on-demand re-quote end to end.
    check(plan::MemoryTable::legal_widths(1024, 16, 1024) == std::vector<int>{1024},
          "legal widths hold the backend cap on the lcm grid");
    check(plan::MemoryTable::legal_widths(256, 16, 1024) == std::vector<int>({256, 512, 768, 1024}),
          "legal widths cover base multiples up to the cap");
    check(plan::MemoryTable::legal_widths(1024, 16, 512).empty(), "below-step cap is no width");
    auto backend = canned_backend();
    backend.memory = []() -> std::optional<flyx_memory_info> {
      flyx_memory_info m = canned_mem();
      m.free = 32ull << 30;
      m.total = 48ull << 30;
      return m;
    };
    backend.workspace_quotes = []() -> std::optional<std::vector<plan::MemoryNeeded::Workspace>> {
      return std::vector<plan::MemoryNeeded::Workspace>{{256, 64ull << 20}, {512, 128ull << 20}};
    };
    plan::MemoryTable::Full full(std::move(backend));
    plan::MemoryEntry moe;
    moe.layer = 0;
    moe.expert = 0;
    moe.kind = plan::MemoryEntry::Kind::moe_expert;
    full.set_entries({moe});
    plan::MemoryTable::EnumerateOptions opts;
    opts.gpu_layers = {8, 4};   // pure layer-group axis
    opts.gpu_experts = {4, 2};  // pure expert axis; product is joint 2D
    opts.base_rows = 256;
    opts.align_rows = 16;
    opts.max_rows = 512;  // {256, 512}
    opts.orders = {plan::PrefillOrder::pass_by_pass, plan::PrefillOrder::layer_by_layer};
    opts.paths = {plan::ColdExpertPath::gpu_reads_ram, plan::ColdExpertPath::cpu};
    opts.kv_rows = {0, 1024};
    flyx_seq_layout base_layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 1024};
    const auto reqs = full.enumerate_requests(opts, base_layout);
    check(reqs.size() == 2 * 2 * 2 * 2 * 2 * 2, "enumeration covers 2D joint plus single-axis degradations");
    for (const auto& r : reqs) {
      check(r.rows_per_pass == 256 || r.rows_per_pass == 512, "enumerated widths stay on the legal grid");
      check(r.kv_full_precision_rows == 0 || r.kv_full_precision_rows == 1024, "enumerated K/V switches quoted");
    }
    // Single-axis degradations appear as ordinary requests: layer-only and
    // expert-only moves beside the joint move in the generated grid.
    {
      bool layer_only = false, expert_only = false, joint = false;
      for (const auto& r : reqs) {
        if (r.gpu_layers == 4 && r.gpu_experts_per_layer == 4) layer_only = true;
        if (r.gpu_layers == 8 && r.gpu_experts_per_layer == 2) expert_only = true;
        if (r.gpu_layers == 4 && r.gpu_experts_per_layer == 2) joint = true;
      }
      check(layer_only && expert_only && joint, "layer-group, expert, and joint 2D moves enumerated");
    }
    std::string reason;
    auto need = full.enumerate(opts, base_layout, &reason);
    check(need.has_value(), "full enumeration quotes");
    if (need) {
      check(need->epoch == full.epoch(), "enumerated snapshot carries the table epoch");
      for (const auto& c : need->candidates) check(c.epoch == full.epoch(), "each enumerated quote carries epoch");
      for (size_t i = 0; i < need->candidates.size(); ++i) {
        for (size_t j = i + 1; j < need->candidates.size(); ++j)
          check(need->candidates[i].candidate_id != need->candidates[j].candidate_id,
                "enumerated candidate_ids are lossless and unique");
      }
      check(need->candidates[0].max_ctx == 8192, "enumerated quotes carry max_ctx");
    }
    // One L3 scope per call: fix layers and K/V for end-to-end ranking
    // (experts, rows, order, and path vary inside the scope).
    plan::MemoryTable::EnumerateOptions rank_opts;
    rank_opts.gpu_layers = {8};
    rank_opts.gpu_experts = {4, 2};
    rank_opts.base_rows = 256;
    rank_opts.align_rows = 16;
    rank_opts.max_rows = 512;
    rank_opts.orders = {plan::PrefillOrder::pass_by_pass, plan::PrefillOrder::layer_by_layer};
    rank_opts.paths = {plan::ColdExpertPath::gpu_reads_ram, plan::ColdExpertPath::cpu};
    rank_opts.kv_rows = {1024};
    const auto rank_reqs = full.enumerate_requests(rank_opts, base_layout);
    check(rank_reqs.size() == 1 * 2 * 2 * 2 * 2 * 1, "single-scope enumeration keeps layers and K/V fixed");
    auto rank_need = full.enumerate(rank_opts, base_layout, &reason);
    check(rank_need.has_value(), "single-scope enumeration quotes");
    if (rank_need) {
      for (auto& c : rank_need->candidates) {
        c.download_bytes = 0;
        c.upload_bytes = 0;
      }
      plan::StartupMeasurements m;
      m.link.bytes_per_ms = 3000.0;
      m.link.shrink.bytes_per_ms = 3000.0;
      m.link.grow.bytes_per_ms = 3000.0;
      for (const auto& c : rank_need->candidates) {
        plan::StartupMeasurements::Quote wq;
        wq.rows = c.rows_per_pass;
        wq.ms = 10.0;
        wq.kind = plan::StartupMeasurements::Kind::wall_end_to_end;
        wq.scope = m.scope;
        wq.candidate_id = c.candidate_id;
        wq.pass_pos = 0;
        m.quotes.push_back(wq);
      }
      plan::CandidateWorkload w;
      w.ctx = 8192;
      w.prompt_rows = 0;
      w.decode_tokens = 0;
      plan::ChosenCandidate cur;
      auto ranked = plan::rank_candidates(*rank_need, m, w, cur, nullptr, nullptr);
      check(!ranked.empty(), "enumerated MemoryNeeded ranks end to end in L3");
      // Epoch invalidation and clean on-demand re-quote.
      const uint64_t stale = rank_need->epoch;
      full.bump_epoch();
      check(!full.is_current(stale), "bump invalidates prior quotes");
      check(full.is_current(full.epoch()), "current epoch matches");
      check(full.requote_if_stale(full.epoch(), rank_reqs.front(), nullptr) == std::nullopt,
            "current quote needs no re-quote");
      std::string re_reason;
      auto refreshed = full.requote_if_stale(stale, rank_reqs.front(), &re_reason);
      check(refreshed.has_value() && refreshed->epoch == full.epoch(),
            "stale quote refreshes at the new epoch");
      if (refreshed) check(refreshed->candidates[0].epoch == full.epoch(), "refreshed candidate carries new epoch");
      // A stale batch re-quotes too.
      auto refreshed_many = full.requote_many_if_stale(stale, rank_reqs, &re_reason);
      check(refreshed_many.has_value() && refreshed_many->epoch == full.epoch(),
            "stale batch refreshes at the new epoch");
    }
    // Interim stays compiling for Stage 3's swap.
    {
      plan::InterimMemoryTable interim(canned_backend());
      check(interim.epoch() == 0, "interim still starts at epoch 0");
    }
  }

  return flyx::test::finish("memory_table_test");
}
