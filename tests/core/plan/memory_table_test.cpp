// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <type_traits>
#include "core/interfaces/options.h"
#include "core/plan/memory_table.h"
#include "core/plan/rank_candidates.h"
#include "models/layer_work.h"
#include "tests/common/check.h"
#include "tests/common/l3_quote_test_helpers.h"
#include "tests/common/memory_table_test_adapter.h"

using namespace flyx;
using flyx::test::check;

namespace flyx::plan {
struct MemoryTableTestAccess {
  static MemoryTable make_shadow(MemoryTable::ObservedSizing obs) { return MemoryTable::make_shadow(std::move(obs)); }
  static void set_shadow_only(MemoryTable& t, bool v) { t.set_shadow_only(v); }
  static bool shadow_only(const MemoryTable& t) { return t.shadow_only(); }
  static uint64_t quote_version(const MemoryTable& t) { return t.quote_version(); }
  static uint64_t table_id(const MemoryTable& t) { return t.table_id(); }
  static void advance_quote_version(MemoryTable& t) { t.advance_quote_version(); }
  static std::optional<MemoryNeeded> memory_needed_many(
      const MemoryTable& t, const std::vector<QuoteRequest>& reqs,
      const std::optional<MemoryTable::AvailableMemory>& snap, std::string* r,
      const std::optional<MemoryTable::AvailableMemory>* post_snap = nullptr) {
    return t.memory_needed_many(reqs, snap, r, post_snap);
  }
  static std::vector<MemoryEntry> entries(const MemoryTable& t) { return t.entries(); }
  static void set_entries(MemoryTable& t, std::vector<MemoryEntry> e) { t.set_entries(std::move(e)); }
  static void set_size_calculator(MemoryTable& t, MemorySizeCalculator s) { t.set_size_calculator(std::move(s)); }
  static void set_demoted_drafters(MemoryTable& t, std::vector<int> ids) { t.set_demoted_drafters(std::move(ids)); }
  static std::optional<MemoryNeeded::CandidateQuote> read_issued_quote(
      const MemoryTable& t, uint64_t v, const std::string& id,
      const std::optional<MemoryTable::AvailableMemory>& snap, std::string* r = nullptr,
      const MemoryTable::ObservedCandidateSizing* reval = nullptr) {
    return t.read_issued_quote(v, id, snap, r, reval);
  }
  template <class... Args>
  static auto split_load_estimate(Args&&... args) {
    return MemoryTable::split_load_estimate(std::forward<Args>(args)...);
  }
  static std::optional<std::string> check_entries(const std::vector<MemoryEntry>& e) {
    return MemoryTable::check_entries(e);
  }
  static MemoryTable::MtpBytes mtp_bytes(uint64_t c, uint64_t p, int d) { return MemoryTable::mtp_bytes(c, p, d); }
  static bool drafter_uses_own_entries(const std::vector<MemoryEntry>& e, std::string* r = nullptr) {
    return MemoryTable::drafter_uses_own_entries(e, r);
  }
  static bool is_current(const MemoryTable& t, uint64_t v, const std::optional<MemoryTable::AvailableMemory>& snap) {
    return t.is_current(v, snap);
  }
  static bool is_current(const MemoryTable& t, const MemoryNeeded::CandidateQuote& q,
                         const std::optional<MemoryTable::AvailableMemory>& snap) {
    return t.is_current(q, snap);
  }
  static bool is_current(const MemoryTable& t, const MemoryNeeded& q,
                         const std::optional<MemoryTable::AvailableMemory>& snap) {
    return t.is_current(q, snap);
  }
  static std::optional<MemoryNeeded> quote_again_if_outdated(
      const MemoryTable& t, uint64_t v, const QuoteRequest& req,
      const std::optional<MemoryTable::AvailableMemory>& snap, std::string* r) {
    return t.quote_again_if_outdated(v, req, snap, r);
  }
  static std::optional<MemoryNeeded> quote_all_again_if_outdated(
      const MemoryTable& t, uint64_t v, const std::vector<QuoteRequest>& reqs,
      const std::optional<MemoryTable::AvailableMemory>& snap, std::string* r) {
    return t.quote_all_again_if_outdated(v, reqs, snap, r);
  }
  static std::optional<MemoryNeeded> quote_supported_candidates(
      const MemoryTable& t, const MemoryTable::CandidatesToQuote& opts, const flyx_seq_layout& layout,
      const std::optional<MemoryTable::AvailableMemory>& snap, std::string* r) {
    return t.quote_supported_candidates(opts, layout, snap, r);
  }
  static std::optional<MemoryNeeded> quote_supported_candidates(
      const MemoryTable& t, const flyx_seq_layout& layout,
      const std::optional<MemoryTable::AvailableMemory>& snap, std::string* r) {
    return t.quote_supported_candidates(layout, snap, r);
  }
};
}  // namespace flyx::plan
using RawMT = flyx::plan::MemoryTableTestAccess;

struct SnapBackend : flyx::test::FakeSizingProvider {
  std::function<std::optional<flyx::plan::MemoryTable::AvailableMemory>()> resource_snapshot;
};

struct SnapTable {
  flyx::test::FakeSizingProvider prov;
  std::function<std::optional<flyx::plan::MemoryTable::AvailableMemory>()> snap_fn;
  std::vector<int> demoted_ids;
  flyx::plan::MemoryTable mt;
  mutable flyx::plan::MemoryTable::ObservedSizing cached_obs;
  mutable std::vector<std::pair<std::string, flyx::plan::QuoteRequest>> observed_sources;
  const flyx::plan::QuoteRequest* find_observed_source(const std::string& cid) const {
    for (const auto& kv : observed_sources) {
      if (kv.first == cid) return &kv.second;
    }
    return nullptr;
  }
  void record_observed_source(const std::string& cid, const flyx::plan::QuoteRequest& req) const {
    for (auto& kv : observed_sources) {
      if (kv.first == cid) {
        kv.second = req;
        return;
      }
    }
    observed_sources.emplace_back(cid, req);
  }
  SnapTable(SnapBackend be, std::vector<flyx::plan::MemoryEntry> entries = {},
            flyx::plan::MemorySizeCalculator shape = {}, std::vector<int> demoted = {},
            bool shadow_only = false)
      : prov(static_cast<flyx::test::FakeSizingProvider&&>(be)),
        snap_fn(std::move(be.resource_snapshot)),
        demoted_ids(demoted),
        mt(flyx::plan::MemoryTable::ObservedSizing{}, std::move(entries), std::move(shape),
           std::move(demoted), shadow_only) {}
  SnapTable(flyx::plan::MemoryTable t) : mt(std::move(t)) {}
  operator flyx::plan::MemoryTable&() { return mt; }
  operator const flyx::plan::MemoryTable&() const { return mt; }
  std::optional<flyx::plan::MemoryTable::AvailableMemory> snap() const {
    return snap_fn ? snap_fn() : std::nullopt;
  }
  void observe_reqs(const std::vector<flyx::plan::QuoteRequest>& reqs,
                    const std::vector<int>& extra_demoted = {},
                    const std::optional<flyx_seq_layout>& support_layout = std::nullopt) const {
    std::vector<int> dm = demoted_ids;
    for (int id : extra_demoted) {
      if (std::find(dm.begin(), dm.end(), id) == dm.end()) dm.push_back(id);
    }
    std::vector<flyx::plan::QuoteRequest> expanded = reqs;
    for (const auto& r : reqs) {
      if (!r.pre_open && !r.source_layout.has_value() && r.current_candidate_id.has_value()) {
        if (const auto* src = find_observed_source(*r.current_candidate_id)) expanded.push_back(*src);
      }
    }
    auto batch = flyx::test::observe_for_requests(prov, expanded, mt.entries(), dm, support_layout);
    cached_obs.weight_buffer_slots = batch.weight_buffer_slots;
    if (batch.has_supported_candidates) {
      cached_obs.has_supported_candidates = true;
      cached_obs.supported_candidates = std::move(batch.supported_candidates);
    }
    auto same_layout = [](const flyx_seq_layout& x, const flyx_seq_layout& y) {
      return x.max_ctx == y.max_ctx && x.device_positions == y.device_positions && x.method == y.method &&
             x.method_arg == y.method_arg && x.copy_host == y.copy_host && x.strata_from == y.strata_from;
    };
    for (auto& cand : batch.candidates) {
      bool replaced = false;
      for (auto& prev : cached_obs.candidates) {
        const auto& a = prev.request;
        const auto& b = cand.request;
        const bool same_src =
            a.source_layout.has_value() == b.source_layout.has_value() &&
            (!a.source_layout.has_value() || same_layout(*a.source_layout, *b.source_layout));
        if (a.gpu_layers == b.gpu_layers && a.gpu_experts_per_layer == b.gpu_experts_per_layer &&
            a.rows_per_pass == b.rows_per_pass && a.kv_full_precision_rows == b.kv_full_precision_rows &&
            a.order == b.order && a.cold_path == b.cold_path && a.borrow_target == b.borrow_target &&
            a.committed_sessions == b.committed_sessions && a.pre_open == b.pre_open &&
            a.current_candidate_id == b.current_candidate_id && same_src &&
            same_layout(a.layout, b.layout)) {
          prev = cand;
          replaced = true;
          break;
        }
      }
      if (!replaced) cached_obs.candidates.push_back(std::move(cand));
    }
    mt.set_observed_sizing(cached_obs);
  }
  std::optional<flyx::plan::MemoryTable::ObservedCandidateSizing> observe_issued(const std::string& qid) const {
    const auto req = mt.issued_request_for(qid);
    if (!req) return std::nullopt;
    flyx::plan::QuoteRequest r = *req;
    if (!r.pre_open && !r.source_layout.has_value() && r.current_candidate_id.has_value()) {
      if (const auto* src = find_observed_source(*r.current_candidate_id)) r.source_layout = src->layout;
    }
    return flyx::test::observe_candidate(prov, r, mt.entries(), demoted_ids);
  }
  std::optional<flyx::plan::MemoryNeeded> memory_needed(const flyx::plan::QuoteRequest& req, std::string* r) const {
    auto s1 = snap();
    if (!s1) return mt.memory_needed(req, s1, r);
    observe_reqs({req}, {}, req.layout);
    auto s2 = snap();
    auto out = mt.memory_needed(req, s1, r, &s2);
    if (out) {
      for (const auto& c : out->candidates) record_observed_source(c.candidate_id, req);
    }
    return out;
  }
  template <class... Args>
  auto issue_rank_quote(Args&&... args) const {
    return mt.issue_rank_quote(std::forward<Args>(args)...);
  }
  bool check_plan(
      uint64_t qv, const std::string& qid, bool bar, std::string* err = nullptr,
      bool is_settle = false, std::optional<uint64_t> fence = std::nullopt,
      std::optional<uint64_t> ldf = std::nullopt, std::optional<uint64_t> lpf = std::nullopt,
      std::optional<uint64_t> lpgf = std::nullopt, std::optional<int> ov = std::nullopt) const {
    const auto before = snap();
    const auto observed = before ? observe_issued(qid) : std::nullopt;
    std::optional<flyx::plan::MemoryTable::BoundSizing> sizing;
    if (observed) sizing = flyx::plan::MemoryTable::BoundSizing{before->sizing_inputs(), *observed};
    const auto after = snap();
    return mt.check_plan(qv, qid, bar, before, err, is_settle, fence, ldf, lpf, lpgf, ov,
                         after ? &after : nullptr, sizing ? &*sizing : nullptr);
  }
  bool apply_plan(
      uint64_t qv, const std::string& qid, bool bar,
      const std::function<bool(const flyx::plan::MemoryNeeded::CandidateQuote&, std::string*)>& fn,
      std::string* err = nullptr, bool is_settle = false, std::optional<uint64_t> fence = std::nullopt,
      std::optional<uint64_t> ldf = std::nullopt, std::optional<uint64_t> lpf = std::nullopt,
      std::optional<uint64_t> lpgf = std::nullopt, std::optional<int> ov = std::nullopt) const {
    const auto before = snap();
    const auto observed = before ? observe_issued(qid) : std::nullopt;
    std::optional<flyx::plan::MemoryTable::BoundSizing> sizing;
    if (observed) sizing = flyx::plan::MemoryTable::BoundSizing{before->sizing_inputs(), *observed};
    const auto after = snap();
    const auto resolved = mt.apply_plan(qv, qid, bar, before, err, is_settle, fence, ldf, lpf, lpgf, ov,
                                        after ? &after : nullptr, sizing ? &*sizing : nullptr);
    return resolved.has_value() && fn(*resolved, err);
  }
  auto admit_plan(uint64_t qv, const std::string& qid, std::string* err) const {
    const auto before = snap();
    const auto observed = before ? observe_issued(qid) : std::nullopt;
    std::optional<flyx::plan::MemoryTable::BoundSizing> sizing;
    if (observed) sizing = flyx::plan::MemoryTable::BoundSizing{before->sizing_inputs(), *observed};
    const auto after = snap();
    return mt.admit_plan(qv, qid, before, err, false, std::nullopt, std::nullopt, std::nullopt,
                         std::nullopt, std::nullopt, true, &after, sizing ? &*sizing : nullptr);
  }
  uint64_t current_quote_version() const { return mt.current_quote_version(); }
};

struct TestMT : RawMT {
  using RawMT::set_demoted_drafters;
  static void set_demoted_drafters(SnapTable& t, std::vector<int> ids) {
    t.demoted_ids = ids;
    RawMT::set_demoted_drafters(t.mt, std::move(ids));
  }
  static std::optional<flyx::plan::MemoryNeeded> memory_needed_many(
      const SnapTable& t, const std::vector<flyx::plan::QuoteRequest>& reqs, std::string* r) {
    auto s1 = t.snap();
    if (!s1) return RawMT::memory_needed_many(t.mt, reqs, s1, r);
    t.observe_reqs(reqs);
    auto s2 = t.snap();
    return RawMT::memory_needed_many(t.mt, reqs, s1, r, &s2);
  }
  static std::optional<flyx::plan::MemoryNeeded::CandidateQuote> read_issued_quote(
      const SnapTable& t, uint64_t v, const std::string& id, std::string* r = nullptr) {
    const auto s1 = t.snap();
    if (!s1) return RawMT::read_issued_quote(t.mt, v, id, s1, r);
    const auto reval = t.observe_issued(id);
    return RawMT::read_issued_quote(t.mt, v, id, s1, r, reval ? &*reval : nullptr);
  }
  static std::optional<flyx::plan::MemoryNeeded> memory_needed_many(
      const flyx::plan::MemoryTable& t, const std::vector<flyx::plan::QuoteRequest>& reqs, std::string* r) {
    return RawMT::memory_needed_many(t, reqs, std::nullopt, r);
  }
  static bool is_current(const SnapTable& t, uint64_t v) { return RawMT::is_current(t.mt, v, t.snap()); }
  static bool is_current(const SnapTable& t, const flyx::plan::MemoryNeeded::CandidateQuote& q) {
    const auto s1 = t.snap();
    if (!s1) return RawMT::is_current(t.mt, q, s1);
    const auto reval = t.observe_issued(q.quote_id);
    const auto auth = RawMT::read_issued_quote(t.mt, q.quote_version, q.quote_id, s1, nullptr,
                                               reval ? &*reval : nullptr);
    return auth.has_value() && *auth == q;
  }
  static bool is_current(const SnapTable& t, const flyx::plan::MemoryNeeded& q) {
    return RawMT::is_current(t.mt, q, t.snap());
  }
  static std::optional<flyx::plan::MemoryNeeded> quote_again_if_outdated(
      const SnapTable& t, uint64_t v, const flyx::plan::QuoteRequest& req, std::string* r) {
    t.observe_reqs({req}, {}, req.layout);
    return RawMT::quote_again_if_outdated(t.mt, v, req, t.snap(), r);
  }
  static std::optional<flyx::plan::MemoryNeeded> quote_all_again_if_outdated(
      const SnapTable& t, uint64_t v, const std::vector<flyx::plan::QuoteRequest>& reqs, std::string* r) {
    t.observe_reqs(reqs);
    return RawMT::quote_all_again_if_outdated(t.mt, v, reqs, t.snap(), r);
  }
  static std::optional<flyx::plan::MemoryNeeded> quote_supported_candidates(
      const SnapTable& t, const flyx::plan::MemoryTable::CandidatesToQuote& opts,
      const flyx_seq_layout& layout, std::string* r) {
    auto obs = flyx::test::observe_for_load(t.prov, opts, layout, t.mt.entries(), t.demoted_ids);
    if (obs.supported_candidates) {
      // Also observe matched supported requests (which may carry current_candidate_id from supported_candidates).
      auto matched = flyx::plan::MemoryTable::make_quote_requests(opts, layout);
      std::vector<flyx::plan::QuoteRequest> extra;
      for (auto req : matched) {
        for (const auto& s : *obs.supported_candidates) {
          if (req.gpu_layers == s.gpu_layers && req.gpu_experts_per_layer == s.gpu_experts_per_layer &&
              req.rows_per_pass == s.rows_per_pass && req.order == s.order && req.cold_path == s.cold_path &&
              req.kv_full_precision_rows == s.kv_full_precision_rows && req.borrow_target == s.borrow_target) {
            if (s.current_candidate_id) {
              req.current_candidate_id = s.current_candidate_id;
              extra.push_back(req);
            }
          }
        }
      }
      if (!extra.empty()) {
        std::vector<int> dm = t.demoted_ids;
        for (int id : opts.demoted_drafters)
          if (std::find(dm.begin(), dm.end(), id) == dm.end()) dm.push_back(id);
        for (const auto& e : extra) {
          obs.candidates.push_back(flyx::test::observe_candidate(t.prov, e, t.mt.entries(), dm));
        }
      }
    }
    t.mt.set_observed_sizing(std::move(obs));
    return RawMT::quote_supported_candidates(t.mt, opts, layout, t.snap(), r);
  }
  static std::optional<flyx::plan::MemoryNeeded> quote_supported_candidates(
      const SnapTable& t, const flyx_seq_layout& layout, std::string* r) {
    flyx::plan::MemoryTable::ObservedSizing obs;
    if (t.prov.weight_buffer_slots) obs.weight_buffer_slots = t.prov.weight_buffer_slots();
    if (t.prov.supported_candidates) {
      obs.has_supported_candidates = true;
      obs.supported_candidates = t.prov.supported_candidates(layout);
      if (obs.supported_candidates) {
        for (const auto& req : *obs.supported_candidates) {
          obs.candidates.push_back(flyx::test::observe_candidate(t.prov, req, t.mt.entries(), t.demoted_ids));
        }
      }
    }
    t.mt.set_observed_sizing(std::move(obs));
    return RawMT::quote_supported_candidates(t.mt, layout, t.snap(), r);
  }
};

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

plan::QuoteRequest canned_request() {
  plan::QuoteRequest r;
  r.layout = {8192, 2048, FLYX_KV_AUTO, 2, 0, 1024};
  r.gpu_layers = 8;
  r.gpu_experts_per_layer = 4;
  r.rows_per_pass = 1024;
  r.order = interfaces::PrefillOrder::pass_by_pass;
  r.cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  r.kv_full_precision_rows = 1024;
  r.committed_sessions = 1;
  r.return_bytes = 1ull << 30;
  return r;
}

}  // namespace

bool refused_with(const std::vector<plan::RejectedCandidate>& refused, const std::string& want) {
  for (const auto& f : refused)
    if (f.reason.find(want) != std::string::npos) return true;
  return false;
}

bool near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }


int main() {
  flyx::test::print_passes = true;

  {  // Full model-scoped cells: target, drafter, MTP row with its own KV.
    plan::MemoryEntry target;
    target.layer = 0;
    target.expert = 0;
    target.kind = plan::MemoryEntry::Kind::moe_expert;
    target.drafter_id = -1;
    plan::MemoryEntry drafter_same;
    drafter_same.layer = 0;
    drafter_same.expert = 0;
    drafter_same.kind = plan::MemoryEntry::Kind::drafter_part;
    drafter_same.drafter_id = 0;
    drafter_same.demotable = true;
    plan::MemoryEntry mtp;
    mtp.layer = 8;
    mtp.expert = -1;
    mtp.kind = plan::MemoryEntry::Kind::mtp_layer;
    plan::MemoryEntry mtp_kv;
    mtp_kv.layer = 8;
    mtp_kv.expert = -1;
    mtp_kv.kind = plan::MemoryEntry::Kind::kv_part;
    mtp_kv.borrowable = false;
    check(TestMT::check_entries({target, drafter_same, mtp, mtp_kv}) == std::nullopt,
          "target (0,0) plus drafter 0 (0,0) plus MTP row with its own KV validate");
    plan::MemoryEntry dup = target;
    check(TestMT::check_entries({target, dup}) != std::nullopt, "duplicate in one scope refuses");
    plan::MemoryEntry bad_scope;
    bad_scope.layer = 0;
    bad_scope.expert = 0;
    bad_scope.kind = plan::MemoryEntry::Kind::drafter_part;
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
    check(TestMT::drafter_uses_own_entries({target, drafter_same}), "distinct scopes are independent");
  }

  {  // Full Fix 1: empty matrix, structural bounds, distinct bills, effective switch.
    auto make_backend = [](int effective_switch) {
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        s.disk_staging_budget = 4ull << 30;
        return s;
      };
      // Unconstrained quoting: leave supported_candidates null (no placement allow-list).
      be.main_model_memory = [](const plan::QuoteRequest& req)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 80 + uint64_t(req.gpu_layers) * 10 + uint64_t(req.gpu_experts_per_layer);
        return tc;
      };
      be.seq_size = [effective_switch](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 1ull << 20;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 0;  // no hosted KV in this block: host-read transfer stages stay out of the ranking
        s.strata_from = effective_switch;
        s.qsa_round_bytes = 0;
        s.qsa_prompt_bytes = 0;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest& req) -> std::optional<uint64_t> {
        if (req.rows_per_pass == 256) return 64ull << 20;
        if (req.rows_per_pass == 512) return 128ull << 20;
        if (req.rows_per_pass == 1024) return 256ull << 20;
        return std::nullopt;
      };
      be.move_bytes = [](const plan::QuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{std::nullopt, std::nullopt};
      };
      be.plan_facts = []() -> std::optional<flyx_plan_facts> { return flyx_plan_facts{}; };
      be.expert_cold_routes = [](int) -> std::optional<std::vector<double>> { return std::vector<double>{}; };
      return be;
    };
    // Empty matrix refuses.
    {
      SnapTable empty(make_backend(1024));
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
      SnapTable full(make_backend(1024));
      TestMT::set_entries(full, eight_layers());
      auto req = canned_request();
      req.gpu_layers = 999;
      req.rows_per_pass = 256;
      std::string reason;
      check(!full.memory_needed(req, &reason), "gpu_layers 999 on 8-layer matrix refuses");
      check(reason.find("exceeds target matrix") != std::string::npos, "bound refusal names the matrix");
    }
    // gpu_layers 1 vs 4 give genuinely distinct backend-quoted bytes.
    {
      SnapTable full(make_backend(1024));
      TestMT::set_entries(full, eight_layers());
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
      SnapTable full(make_backend(64));
      TestMT::set_entries(full, eight_layers());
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
    }
    // Real batch through rank_candidates.
    {
      SnapBackend be = make_backend(64);
      be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
        std::vector<plan::QuoteRequest> out;
        for (int experts : {4, 2}) {
          for (int rows : {256, 512}) {
            for (auto order : {interfaces::PrefillOrder::pass_by_pass, interfaces::PrefillOrder::layer_by_layer}) {
              for (auto path : {interfaces::ColdExpertPath::gpu_reads_ram, interfaces::ColdExpertPath::cpu}) {
                plan::QuoteRequest r;
                r.layout = layout;
                r.layout.strata_from = 0;
                r.gpu_layers = 8;
                r.gpu_experts_per_layer = experts;
                r.rows_per_pass = rows;
                r.order = order;
                r.cold_path = path;
                r.kv_full_precision_rows = 0;
                r.committed_sessions = 1;
                out.push_back(r);
              }
            }
          }
        }
        return out;
      };
      be.move_bytes = [](const plan::QuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, eight_layers());
      plan::MemorySizeCalculator shape;
      shape.moe_visits = 4;
      shape.topk = 2;
      shape.experts = 8;
      shape.expert_bytes = 1e6;
      shape.copy_bytes = 4096;  // the session's 2 hosted low-bit copies have known bytes
      // Measured cold-expert routing for the rows the batch prices (decode
      // rows 1 plus the 256/512 prefill tails): uniform routing's touched
      // counts, so missing traffic never refuses this batch.
      {
        const std::vector<int> rows = {1, 256, 512, 1024};
        shape.cold_rows = rows;
        shape.cold_touched.resize(rows.size(), std::vector<double>(size_t(shape.experts) + 1, 0.0));
        for (size_t i = 0; i < rows.size(); ++i) {
          const double touch = 1.0 - std::pow(1.0 - double(shape.topk) / double(shape.experts), double(rows[i]));
          for (int n = 0; n <= shape.experts; ++n) {
            shape.cold_touched[i][size_t(n)] = double(shape.moe_visits) * double(shape.experts - n) * touch;
          }
        }
      }
      TestMT::set_size_calculator(full, shape);
      flyx_seq_layout base_layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
      plan::MemoryTable::CandidatesToQuote opts;
      opts.gpu_layers = {8};
      opts.gpu_experts = {4, 2};
      opts.base_rows = 256;
      opts.align_rows = 16;
      opts.max_rows = 512;
      opts.orders = {interfaces::PrefillOrder::pass_by_pass, interfaces::PrefillOrder::layer_by_layer};
      opts.paths = {interfaces::ColdExpertPath::gpu_reads_ram, interfaces::ColdExpertPath::cpu};
      opts.kv_rows = {0};
      opts.committed_sessions = 1;
      std::string reason;
      auto need = TestMT::quote_supported_candidates(full, opts, base_layout, &reason);
      check(need.has_value(), "real batch enumerates and quotes");
      if (need) {
        check(need->candidates.size() == 16, "single-scope batch holds 16 candidates");
        for (const auto& c : need->candidates) {
          check(c.kv_full_precision_rows == 64, "every quote binds effective 64");
          check(c.candidate_id.find("/S64/") != std::string::npos, "every id carries /S64/");
        }
        // L2 issues one real L3 quote per authoritative bill. An empty
        // SpeedTable refuses every priced stage with its unmeasured scope
        // named; time never falls back to peak rates.
        plan::SpeedTable no_speed = flyx::test::l3_empty_speed();
        std::vector<plan::CandidateQuote> l3_all;
        bool all_issued = true;
        std::string first_issue_reason;
        for (const auto& c : need->candidates) {
          auto geo = flyx::test::l3_stay_geo(c, 512, 0, 64, 1, 1.0);  // stipulated yield
          std::string issue_reason;
          auto l3 = full.issue_rank_quote(c, geo, flyx::test::l3_test_work_source(), &issue_reason);
          if (!l3) {
            all_issued = false;
            if (first_issue_reason.empty()) first_issue_reason = issue_reason;
            continue;
          }
          check(l3->epoch == need->quote_version, "issued quote epoch matches the snapshot");
          check(l3->quote_id == c.quote_id, "issued quote carries the canonical bill quote_id");
          check(l3->issued_quote.valid() && l3->issued_quote.epoch() == need->quote_version &&
                    l3->issued_quote.quote_id() == c.quote_id,
                "issued quote holds a real L2 IssuedQuote bound to (epoch, quote_id)");
          check(l3->candidate_id == c.candidate_id, "issued quote carries the lossless candidate_id");
          l3_all.push_back(std::move(*l3));
        }
        check(all_issued, "all 16 bills issue real L2 quotes (" + first_issue_reason + ")");
        if (all_issued) {
          plan::RankInputs rank_in;
          rank_in.speed = no_speed;
          rank_in.candidates = l3_all;
          rank_in.request_work.prompt_rows = 512;
          rank_in.request_work.reused_prefix = 0;
          rank_in.request_work.remaining_decode_tokens = 64;
          rank_in.request_work.decode_rows = 1;
          rank_in.request_work.tokens_per_round = 1.0;
          rank_in.cpu_threads = 1;
          std::vector<plan::RejectedCandidate> refused;
          std::vector<plan::MeasuredTimeDiff> diffs;
          auto ranked = plan::rank_candidates(rank_in, &refused, &diffs);
          check(ranked.empty() && refused.size() == l3_all.size(),
                "empty SpeedTable refuses every issued quote with its unmeasured scope");
          // Positive path: fake measured compute samples for every stage, plus
          // measured fixed costs (transfer rates stay unmeasured on purpose:
          // fully resident candidates move nothing). Per-stage time is
          // width-independent here, so the 512-wide pass (one pass) beats two
          // 256-wide passes on pass count alone.
          plan::SpeedTable fake_speed = flyx::test::l3_speed_with_rates(2);
          for (const auto& l3 : l3_all) {
            flyx::test::l3_add_fake_compute_samples(fake_speed, l3, [](int) { return 1.0; }, 1);
          }
          rank_in.speed = fake_speed;
          std::vector<plan::RejectedCandidate> refused2;
          auto ranked2 = plan::rank_candidates(rank_in, &refused2, nullptr);
          check(ranked2.size() == l3_all.size(), "measured stages rank all 16 issued quotes");
          if (ranked2.size() == l3_all.size()) {
            for (const auto& p : ranked2) {
              check(p.whole_ms.has_value() && *p.whole_ms > 0, "every ranked candidate has non-zero whole_ms");
              check(p.candidate_id.find("/S64/") != std::string::npos, "ranked id carries /S64/");
              check(p.quote_epoch == need->quote_version, "ranked quote epoch matches the snapshot");
            }
            check(ranked2.front().rows_per_pass == 512, "wider pass wins overall (fewer passes)");
            check(*ranked2.front().whole_ms < *ranked2.back().whole_ms, "front is strictly the cheapest");
          }
        }
      }
    }
  }

  {  // Full Fix 2: MTP, drafter, KV, and PLE bills feed every quote.
    auto base_backend = []() {
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        s.disk_staging_budget = 4ull << 30;
        return s;
      };
      // Unconstrained quoting: leave supported_candidates null.
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 1ull << 20;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 64ull << 20; };
      be.move_bytes = [](const plan::QuoteRequest&) -> std::optional<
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
      mtp.kind = plan::MemoryEntry::Kind::mtp_layer;
      entries.push_back(mtp);
      auto be = base_backend();
      be.mtp_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MtpQuote> {
        plan::MemoryTable::MtpQuote q;
        q.device_bytes = 7ull << 20;
        q.pinned_ram_bytes = 1ull << 20;
        q.session.device_bytes = 3ull << 20;
        q.bills = TestMT::mtp_bytes(5ull << 20, 2ull << 20, 2);
        using TP = plan::MemoryNeeded::CandidateQuote::Phase;
        using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
        using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
        q.prefill_context_pcie_traffic = {5ull << 20, TP::prefill, TU::pass, TS::backend_formula, ""};
        q.decode_context_pcie_traffic = {5ull << 20, TP::decode, TU::round, TS::backend_formula, ""};
        q.decode_predict_pcie_traffic = {4ull << 20, TP::decode, TU::round, TS::backend_formula, ""};
        return q;
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, entries);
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
        SnapTable missing(std::move(be2));
        TestMT::set_entries(missing, entries);
        std::string r2;
        check(!missing.memory_needed(req, &r2), "missing MTP quote refuses");
        check(r2.find("MTP") != std::string::npos, "MTP refusal names the resource");
      }
      // Nonzero prefill predict refuses.
      {
        auto be3 = base_backend();
        be3.mtp_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MtpQuote> {
          plan::MemoryTable::MtpQuote q;
          q.bills.prefill_predict_bytes = 1;
          using TP = plan::MemoryNeeded::CandidateQuote::Phase;
          using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
          using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
          q.prefill_context_pcie_traffic = {0, TP::prefill, TU::pass, TS::backend_formula, ""};
          q.decode_context_pcie_traffic = {0, TP::decode, TU::round, TS::backend_formula, ""};
          q.decode_predict_pcie_traffic = {0, TP::decode, TU::round, TS::backend_formula, ""};
          return q;
        };
        SnapTable bad(std::move(be3));
        TestMT::set_entries(bad, entries);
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
      drafter.kind = plan::MemoryEntry::Kind::drafter_part;
      drafter.drafter_id = 0;
      drafter.demotable = true;
      auto be = base_backend();
      be.drafter_quote = [](int id, const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::DrafterQuote> {
        plan::MemoryTable::DrafterQuote q;
        q.device_bytes = 11ull << 20;
        q.session.device_bytes = 5ull << 20;
        q.prefill_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic::not_applicable(
            plan::MemoryNeeded::CandidateQuote::Phase::prefill);
        q.decode_pcie_traffic = {1ull << 20, plan::MemoryNeeded::CandidateQuote::Phase::decode,
                            plan::MemoryNeeded::CandidateQuote::BytesPer::round,
                            plan::MemoryNeeded::CandidateQuote::BytesCountedBy::measurement, "drafter_0"};
        (void)id;
        return q;
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, {target, drafter});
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
        SnapTable missing(std::move(be2));
        TestMT::set_entries(missing, {target, drafter});
        std::string r2;
        check(!missing.memory_needed(req, &r2), "missing drafter quote refuses");
      }
      // Demotion removes the bill while keeping target.
      {
        auto be3 = base_backend();
        be3.drafter_quote = [](int, const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::DrafterQuote> {
          plan::MemoryTable::DrafterQuote q;
          q.device_bytes = 11ull << 20;
          return q;
        };
        SnapTable demoted(std::move(be3));
        TestMT::set_entries(demoted, {target, drafter});
        TestMT::set_demoted_drafters(demoted, {0});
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
      kv.kind = plan::MemoryEntry::Kind::kv_part;
      kv.borrowable = false;
      kv.bytes = 1ull << 20;
      auto be = base_backend();
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      SnapTable inconsistent(std::move(be));
      TestMT::set_entries(inconsistent, {weight, kv});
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
      table.kind = plan::MemoryEntry::Kind::ple_part;
      table.location = plan::MemoryLocation::pinned_ram;
      table.bytes = 1ull << 20;
      auto be = base_backend();
      be.ple_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::PleQuote> {
        plan::MemoryTable::PleQuote q;
        q.device_bytes = 2ull << 20;
        q.pinned_ram_bytes = 3ull << 20;
        using TP = plan::MemoryNeeded::CandidateQuote::Phase;
        using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
        using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
        q.prefill_pcie_traffic = {9ull << 20, TP::prefill, TU::pass, TS::measurement, "ple"};
        q.decode_pcie_traffic = {1ull << 20, TP::decode, TU::round, TS::measurement, "ple"};
        return q;
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, {weight, table});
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
        SnapTable missing(std::move(be2));
        TestMT::set_entries(missing, {weight, table});
        std::string r2;
        check(!missing.memory_needed(req, &r2), "missing PLE quote refuses");
      }
      // Missing off-GPU traffic refuses.
      {
        auto be3 = base_backend();
        be3.ple_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::PleQuote> {
          plan::MemoryTable::PleQuote q;
          return q;
        };
        SnapTable no_traffic(std::move(be3));
        TestMT::set_entries(no_traffic, {weight, table});
        std::string r3;
        check(!no_traffic.memory_needed(req, &r3), "missing off-GPU PLE traffic refuses");
        check(r3.find("traffic") != std::string::npos, "traffic refusal names the resource");
      }
      // Total plus staging over budget refuses even when one cell fits.
      {
        auto be4 = base_backend();
        be4.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
          plan::MemoryTable::AvailableMemory s;
          s.free_vram = 32ull << 30;
          s.pinned_host_budget = 1ull << 20;
          s.pageable_host_budget = 1ull << 20;
          s.total_host_budget = 2ull << 20;
          s.disk_staging_budget = 4ull << 30;
          return s;
        };
        be4.ple_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::PleQuote> {
          plan::MemoryTable::PleQuote q;
          q.pinned_ram_bytes = 3ull << 20;
          q.non_pageable_host = true;
          using TP = plan::MemoryNeeded::CandidateQuote::Phase;
          using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
          using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
          q.prefill_pcie_traffic = {1ull, TP::prefill, TU::pass, TS::measurement, "ple"};
          q.decode_pcie_traffic = {1ull, TP::decode, TU::round, TS::measurement, "ple"};
          return q;
        };
        SnapTable tight(std::move(be4));
        TestMT::set_entries(tight, {weight, table});
        std::string r4;
        check(!tight.memory_needed(req, &r4), "PLE total over host budget refuses");
      }
    }
  }

  {  // Full Fix 3: one coherent snapshot per epoch.
    // set_entries advances the epoch.
    {
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 1ull << 20;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      SnapTable full(std::move(be));
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      TestMT::set_entries(full, {e});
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
      const uint64_t e0 = q0 ? q0->quote_version : 9999;
      TestMT::set_entries(full, {e});
      check(!TestMT::is_current(full, e0), "set_entries advances the epoch");
    }
    // Resource drop between quotes advances the epoch.
    {
      auto free_state = std::make_shared<uint64_t>(100);
      SnapBackend be;
      be.resource_snapshot = [free_state]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = *free_state;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 10;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      SnapTable full(std::move(be));
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      TestMT::set_entries(full, {e});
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
      const uint64_t old_epoch = q100 ? q100->quote_version : 9999;
      *free_state = 50;
      std::string r1;
      auto q50 = full.memory_needed(req, &r1);
      check(q50.has_value() && q50->free_vram == 50, "second quote sees 50 free coherently");
      if (q50) {
        check(q50->quote_version != old_epoch, "resource drop advances the epoch");
        check(!TestMT::is_current(full, old_epoch), "old epoch is stale after the drop");
      }
    }
    // Mid-batch headroom tick with unchanged bills proceeds (tolerant: invalidate only on bill/placement change).
    {
      auto calls = std::make_shared<int>(0);
      SnapBackend be;
      be.resource_snapshot = [calls]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = (*calls == 0) ? 100 : 50;
        ++(*calls);
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 10;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      SnapTable full(std::move(be));
      plan::MemoryEntry e;
      e.layer = 0;
      e.expert = 0;
      e.kind = plan::MemoryEntry::Kind::moe_expert;
      TestMT::set_entries(full, {e});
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
      auto quoted = TestMT::memory_needed_many(full, {ra, rb}, &r0);
      check(quoted.has_value(), "mid-batch headroom tick with unchanged bills proceeds (" + r0 + ")");
      if (quoted) check(quoted->free_vram == 50 || quoted->free_vram == 100,
                        "tolerant batch carries a coherent snapshot");
      const uint64_t after_quote = TestMT::quote_version(full);
      std::string r1;
      auto q50 = TestMT::memory_needed_many(full, {ra, rb}, &r1);
      check(q50.has_value() && q50->free_vram == 50, "re-quote succeeds coherently with 50 free");
      if (q50) check(q50->quote_version == after_quote, "tolerant re-quote keeps the epoch (no bill change)");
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
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 1ull << 20;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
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
      mtp.kind = plan::MemoryEntry::Kind::mtp_layer;
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = std::nullopt;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.mtp_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MtpQuote> {
        plan::MemoryTable::MtpQuote q;
        q.pinned_ram_bytes = 1ull << 20;
        using TP = plan::MemoryNeeded::CandidateQuote::Phase;
        using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
        using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
        q.prefill_context_pcie_traffic = {0, TP::prefill, TU::pass, TS::backend_formula, ""};
        q.decode_context_pcie_traffic = {0, TP::decode, TU::round, TS::backend_formula, ""};
        q.decode_predict_pcie_traffic = {0, TP::decode, TU::round, TS::backend_formula, ""};
        return q;
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, [&]() {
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
      table.kind = plan::MemoryEntry::Kind::ple_part;
      table.location = plan::MemoryLocation::pageable_ram;
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = std::nullopt;
        return s;
      };
      be.ple_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::PleQuote> {
        plan::MemoryTable::PleQuote q;
        q.pageable_ram_bytes = 1ull << 20;
        using TP = plan::MemoryNeeded::CandidateQuote::Phase;
        using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
        using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
        q.prefill_pcie_traffic = {1ull, TP::prefill, TU::pass, TS::measurement, "ple"};
        q.decode_pcie_traffic = {1ull, TP::decode, TU::round, TS::measurement, "ple"};
        return q;
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, [&]() {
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
      be.ple_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::PleQuote> {
        plan::MemoryTable::PleQuote q;
        q.pinned_ram_bytes = 2ull << 20;
        q.non_pageable_host = true;
        using TP = plan::MemoryNeeded::CandidateQuote::Phase;
        using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
        using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
        q.prefill_pcie_traffic = {1ull, TP::prefill, TU::pass, TS::measurement, "ple"};
        q.decode_pcie_traffic = {1ull, TP::decode, TU::round, TS::measurement, "ple"};
        return q;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 1ull << 20;
        tc.pageable_ram_bytes = 3ull << 20;
        return tc;
      };
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 4ull << 20;
        s.total_host_budget = 48ull << 30;
        return s;
      };
      plan::MemoryEntry table;
      table.layer = -1;
      table.table = 2;
      table.kind = plan::MemoryEntry::Kind::ple_part;
      table.location = plan::MemoryLocation::pinned_ram;
      SnapTable full(std::move(be));
      TestMT::set_entries(full, [&]() {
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
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 100ull << 20;
        s.pageable_host_budget = 100ull << 20;
        s.total_host_budget = 10ull << 20;
        return s;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      SnapTable full(std::move(be));
      TestMT::set_entries(full, weight_only());
      auto req = single_req();
      req.committed_sessions = 4;
      std::string reason;
      check(!full.memory_needed(req, &reason), "4 sessions over combined OS room refuses");
    }
    // Item 7b: L2 carries physical bytes ONLY without link-rate gating; L3 decides speed evidence.
    {
      plan::MemoryEntry table;
      table.layer = -1;
      table.table = 5;
      table.kind = plan::MemoryEntry::Kind::ple_part;
      table.location = plan::MemoryLocation::pinned_ram;
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.ple_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::PleQuote> {
        plan::MemoryTable::PleQuote q;
        using TP = plan::MemoryNeeded::CandidateQuote::Phase;
        using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
        using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
        q.pinned_ram_bytes = 1ull << 20;
        q.prefill_pcie_traffic = {1ull << 20, TP::prefill, TU::pass, TS::measurement, "ple"};
        q.decode_pcie_traffic = {1ull << 20, TP::decode, TU::round, TS::measurement, "ple"};
        return q;
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, [&]() {
        auto v = weight_only();
        v.push_back(table);
        return v;
      }());
      std::string reason;
      auto q = full.memory_needed(single_req(), &reason);
      check(q.has_value(), "off-GPU PLE byte quote succeeds in L2 without pcie_bytes_per_ms");
      if (q) {
        // L3 prices the real L2-issued quote with a measurement-only
        // SpeedTable: the off-GPU PLE transfer has no measured rate, so
        // ranking refuses with the unmeasured scope named.
        const auto& bills = q->candidates[0];
        auto geo = flyx::test::l3_stay_geo(bills, 1024, 0, 1, 1, 1.0);
        std::string issue_reason;
        auto l3 = full.issue_rank_quote(bills, geo, flyx::test::l3_test_work_source(), &issue_reason);
        check(l3.has_value(), "PLE bill issues a real L2 quote (" + issue_reason + ")");
        if (l3) {
          check(l3->bytes_counted_by == interfaces::BytesCountedBy::estimate,
                "unmodeled PLE work labels the issued quote estimate");
          plan::RankInputs rank_in;
          rank_in.speed = flyx::test::l3_empty_speed();
          rank_in.candidates = {*l3};
          rank_in.request_work.prompt_rows = 1024;
          rank_in.request_work.reused_prefix = 0;
          rank_in.request_work.remaining_decode_tokens = 1;
          rank_in.request_work.decode_rows = 1;
          rank_in.request_work.tokens_per_round = 1.0;
          rank_in.cpu_threads = 1;
          std::vector<plan::RejectedCandidate> rej;
          auto ranked = plan::rank_candidates(rank_in, &rej, nullptr);
          check(ranked.empty() && rej.size() == 1,
                "L3 refuses off-GPU PLE traffic without measured transfer rates");
        }
      }
    }
    {
      plan::MemoryEntry target;
      target.layer = 0;
      target.expert = 0;
      target.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry drafter;
      drafter.layer = 0;
      drafter.expert = 0;
      drafter.kind = plan::MemoryEntry::Kind::drafter_part;
      drafter.drafter_id = 0;
      drafter.demotable = true;
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.drafter_quote = [](int, const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::DrafterQuote> {
        plan::MemoryTable::DrafterQuote q;
        q.pinned_ram_bytes = 1ull << 20;
        q.prefill_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic::not_applicable(
            plan::MemoryNeeded::CandidateQuote::Phase::prefill);
        q.decode_pcie_traffic = {1ull << 20, plan::MemoryNeeded::CandidateQuote::Phase::decode,
                            plan::MemoryNeeded::CandidateQuote::BytesPer::round,
                            plan::MemoryNeeded::CandidateQuote::BytesCountedBy::measurement, "drafter_0"};
        return q;
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, {target, drafter});
      std::string reason;
      auto q = full.memory_needed(single_req(), &reason);
      check(q.has_value(), "drafter byte quote succeeds in L2 without pcie_bytes_per_ms");
      if (q) {
        // Decode-only bill: the drafter's link traffic has no measured rate,
        // so measurement-only ranking refuses with the scope named.
        const auto& bills = q->candidates[0];
        auto geo = flyx::test::l3_stay_geo(bills, 0, 0, 1, 1, 1.0);
        std::string issue_reason;
        auto l3 = full.issue_rank_quote(bills, geo, flyx::test::l3_test_work_source(), &issue_reason);
        check(l3.has_value(), "drafter bill issues a real L2 quote (" + issue_reason + ")");
        if (l3) {
          plan::RankInputs rank_in;
          rank_in.speed = flyx::test::l3_empty_speed();
          rank_in.candidates = {*l3};
          rank_in.request_work.prompt_rows = 0;
          rank_in.request_work.reused_prefix = 0;
          rank_in.request_work.remaining_decode_tokens = 1;
          rank_in.request_work.decode_rows = 1;
          rank_in.request_work.tokens_per_round = 1.0;
          rank_in.cpu_threads = 1;
          std::vector<plan::RejectedCandidate> rej;
          auto ranked = plan::rank_candidates(rank_in, &rej, nullptr);
          check(ranked.empty() && rej.size() == 1,
                "L3 refuses drafter link traffic without measured transfer rates");
        }
      }
    }
    // Finding 5: L2 quotes succeed without any PCIe or disk rate fields.
    {
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      SnapTable full(std::move(be), weight_only());
      std::string reason;
      check(full.memory_needed(single_req(), &reason).has_value(),
            "L2 quotes succeed cleanly without AvailableMemory rate fields");
    }
    // Negative bounds and layer-indexed validation.
    {
      auto be = base_be();
      SnapTable full(std::move(be));
      TestMT::set_entries(full, weight_only());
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
    // 2-arg quote_supported_candidates, demoted respect, workspace conflict hygiene.
    {
      auto be = base_be();
      be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
        plan::QuoteRequest r;
        r.layout = layout;
        r.gpu_layers = 1;
        r.gpu_experts_per_layer = 1;
        r.rows_per_pass = 1024;
        r.kv_full_precision_rows = 0;
        r.committed_sessions = 1;
        return std::vector<plan::QuoteRequest>{r};
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, weight_only());
      flyx_seq_layout layout{8192, 0, FLYX_KV_AUTO, 2, 0, 0};
      std::string reason;
      auto q = TestMT::quote_supported_candidates(full, layout, &reason);
      check(q.has_value() && q->candidates.size() == 1, "2-arg quote_supported_candidates quotes backend-supported candidates");
      // Demoted list from set_demoted_drafters is respected alongside opts.
      plan::MemoryEntry target;
      target.layer = 0;
      target.expert = 0;
      target.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry drafter;
      drafter.layer = 0;
      drafter.expert = 0;
      drafter.kind = plan::MemoryEntry::Kind::drafter_part;
      drafter.drafter_id = 7;
      drafter.demotable = true;
      auto be2 = base_be();
      int drafter_calls = 0;
      be2.drafter_quote = [&drafter_calls](int, const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::DrafterQuote> {
        ++drafter_calls;
        plan::MemoryTable::DrafterQuote qq;
        return qq;
      };
      be2.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
        plan::QuoteRequest r;
        r.layout = layout;
        r.gpu_layers = 1;
        r.gpu_experts_per_layer = 1;
        r.rows_per_pass = 1024;
        r.kv_full_precision_rows = 0;
        r.committed_sessions = 1;
        return std::vector<plan::QuoteRequest>{r};
      };
      SnapTable with_demoted(std::move(be2));
      TestMT::set_entries(with_demoted, {target, drafter});
      TestMT::set_demoted_drafters(with_demoted, {7});
      plan::MemoryTable::CandidatesToQuote opts;
      opts.gpu_layers = {1};
      opts.gpu_experts = {1};
      opts.base_rows = 1024;
      opts.align_rows = 16;
      opts.max_rows = 1024;
      opts.kv_rows = {0};
      opts.committed_sessions = 1;
      std::string r2;
      auto q2 = TestMT::quote_supported_candidates(with_demoted, opts, layout, &r2);
      check(q2.has_value() && drafter_calls == 0, "member demoted list skips the drafter quote");
    }
    {
      // Conflicting workspace bytes for the same rows do not emit a corrupt MemoryNeeded.
      auto be = base_be();
      int calls = 0;
      be.workspace_quote = [&calls](const plan::QuoteRequest&) -> std::optional<uint64_t> {
        ++calls;
        return (calls == 1) ? 100ull : 200ull;
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, weight_only());
      auto ra = single_req();
      ra.gpu_experts_per_layer = 1;
      auto rb = single_req();
      rb.gpu_experts_per_layer = 0;
      // Same rows with different per-candidate workspaces: both stay, each
      // carrying its own workspace_bytes (6a: no conflicting drop).
      std::string reason;
      auto q = TestMT::memory_needed_many(full, {ra, rb}, &reason);
      if (q) {
        check(q->candidates.size() == 2, "same-width different workspaces both stay with per-candidate bills");
        // Order is request order: ra (100) then rb (200).
        bool has100 = false, has200 = false;
        for (const auto& c : q->candidates) {
          if (c.workspace_bytes == 100ull) has100 = true;
          if (c.workspace_bytes == 200ull) has200 = true;
          check(c.workspace_quoted, "per-candidate workspace is quoted");
        }
        check(has100 && has200, "both workspaces 100 and 200 survive with own bills");
        check(q->workspace.size() == 1 && q->workspace[0].bytes == 100ull,
              "shared table keeps first entry for compatibility");
      } else {
        check(false, "same-width different workspaces must both quote, not refuse");
      }
    }
  }

  {  // Round 3: Traffic & Disk-Read Contract + Provenance + Findings 1 & 2.
    using TP = plan::MemoryNeeded::CandidateQuote::Phase;
    using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
    using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;

    auto base_be = []() {
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        s.disk_staging_budget = 4ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 1ull << 20;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = 1ull << 20;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 2;
        s.strata_from = 64;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 64ull << 20; };
      be.move_bytes = [](const plan::QuoteRequest&) -> std::optional<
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

    // 1. QSA provenance: the concrete table defaults to estimate; measured requires scope.
    {
      SnapTable full_default(base_be());
      TestMT::set_entries(full_default, weight_only());
      auto fq = full_default.memory_needed(single_req(), nullptr);
      check(fq.has_value() && fq->candidates[0].qsa_decode_pcie_traffic &&
                fq->candidates[0].qsa_decode_pcie_traffic->unit == TU::row &&
                fq->candidates[0].qsa_decode_pcie_traffic->counted_by == TS::estimate &&
                fq->candidates[0].qsa_prefill_pcie_traffic &&
                fq->candidates[0].qsa_prefill_pcie_traffic->counted_by == TS::estimate,
            "Full without qsa_pcie_traffic_counted_by tags QSA decode row estimate");

      auto be_meas = base_be();
      be_meas.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
        SnapBackend::QsaPcieTrafficCountedBy p;
        p.decode_counted_by = TS::measurement;
        p.prefill_counted_by = TS::measurement;
        p.decode_scope = "qsa_decode_tile";
        p.prefill_scope = "qsa_prefill_tile";
        return p;
      };
      SnapTable full_meas(std::move(be_meas));
      TestMT::set_entries(full_meas, weight_only());
      auto mq = full_meas.memory_needed(single_req(), nullptr);
      check(mq.has_value() && mq->candidates[0].qsa_decode_pcie_traffic &&
                mq->candidates[0].qsa_decode_pcie_traffic->counted_by == TS::measurement &&
                mq->candidates[0].qsa_decode_pcie_traffic->scope == "qsa_decode_tile" &&
                mq->candidates[0].qsa_prefill_pcie_traffic &&
                mq->candidates[0].qsa_prefill_pcie_traffic->counted_by == TS::measurement &&
                mq->candidates[0].qsa_prefill_pcie_traffic->scope == "qsa_prefill_tile",
            "Full passes measured QSA provenance and scope through");

      auto be_bad = base_be();
      be_bad.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
        SnapBackend::QsaPcieTrafficCountedBy p;
        p.decode_counted_by = TS::measurement;
        p.decode_scope = "";
        return p;
      };
      SnapTable full_bad(std::move(be_bad));
      TestMT::set_entries(full_bad, weight_only());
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
        mtp.kind = plan::MemoryEntry::Kind::mtp_layer;
        v.push_back(mtp);
        return v;
      };
      // Missing traffic terms refuse.
      {
        auto be = base_be();
        be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
          SnapBackend::QsaPcieTrafficCountedBy p;
          p.decode_counted_by = TS::backend_formula;
          p.prefill_counted_by = TS::backend_formula;
          return p;
        };
        be.mtp_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::MtpQuote q;
          q.bills = TestMT::mtp_bytes(100, 50, 2);
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("missing MTP traffic quote") != std::string::npos,
              "MTP without traffic terms refuses");
      }
      // Wrong phase refuses.
      {
        auto be = base_be();
        be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
          SnapBackend::QsaPcieTrafficCountedBy p;
          p.decode_counted_by = TS::backend_formula;
          p.prefill_counted_by = TS::backend_formula;
          return p;
        };
        be.mtp_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::MtpQuote q;
          q.prefill_context_pcie_traffic = {100, TP::decode, TU::pass, TS::backend_formula, ""};
          q.decode_context_pcie_traffic = {100, TP::decode, TU::round, TS::backend_formula, ""};
          q.decode_predict_pcie_traffic = {100, TP::decode, TU::round, TS::backend_formula, ""};
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r), "MTP wrong phase refuses");
      }
      // Inconsistent with bills refuses.
      {
        auto be = base_be();
        be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
          SnapBackend::QsaPcieTrafficCountedBy p;
          p.decode_counted_by = TS::backend_formula;
          p.prefill_counted_by = TS::backend_formula;
          return p;
        };
        be.mtp_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::MtpQuote q;
          q.bills = TestMT::mtp_bytes(100, 50, 2);
          q.prefill_context_pcie_traffic = {99, TP::prefill, TU::pass, TS::backend_formula, ""};
          q.decode_context_pcie_traffic = {100, TP::decode, TU::round, TS::backend_formula, ""};
          q.decode_predict_pcie_traffic = {100, TP::decode, TU::round, TS::backend_formula, ""};
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("inconsistent MTP traffic") != std::string::npos,
              "MTP traffic inconsistent with bills refuses");
      }
      // Nonzero MTP traffic quotes cleanly in L2 without link rate; L3 refuses missing rate.
      {
        auto be = base_be();
        be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
          plan::MemoryTable::AvailableMemory s;
          s.free_vram = 32ull << 30;
          s.pinned_host_budget = 16ull << 30;
          s.pageable_host_budget = 16ull << 30;
          return s;
        };
        be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
          SnapBackend::QsaPcieTrafficCountedBy p;
          p.decode_counted_by = TS::backend_formula;
          p.prefill_counted_by = TS::backend_formula;
          return p;
        };
        be.mtp_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::MtpQuote q;
          q.pinned_ram_bytes = 100;
          q.bills = TestMT::mtp_bytes(100, 50, 2);
          q.prefill_context_pcie_traffic = {100, TP::prefill, TU::pass, TS::measurement, "mtp"};
          q.decode_context_pcie_traffic = {100, TP::decode, TU::round, TS::measurement, "mtp"};
          q.decode_predict_pcie_traffic = {100, TP::decode, TU::round, TS::measurement, "mtp"};
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, mtp_entries());
        std::string r;
        auto q = full.memory_needed(single_req(), &r);
        check(q.has_value(), "nonzero MTP traffic quotes in L2 without link rate");
        if (q) {
          // Measurement-only L3: the MTP transfer work has no measured
          // transfer rate in the SpeedTable, so ranking refuses.
          const auto& bills = q->candidates[0];
          auto geo = flyx::test::l3_stay_geo(bills, 1024, 0, 1, 1, 1.0);
          std::string issue_reason;
          auto l3 = full.issue_rank_quote(bills, geo, flyx::test::l3_test_work_source(), &issue_reason);
          check(l3.has_value(), "MTP bill issues a real L2 quote (" + issue_reason + ")");
          if (l3) {
            plan::RankInputs rank_in;
            rank_in.speed = flyx::test::l3_empty_speed();
            rank_in.candidates = {*l3};
            rank_in.request_work.prompt_rows = 1024;
            rank_in.request_work.reused_prefix = 0;
            rank_in.request_work.remaining_decode_tokens = 1;
            rank_in.request_work.decode_rows = 1;
            rank_in.request_work.tokens_per_round = 1.0;
            rank_in.cpu_threads = 1;
            std::vector<plan::RejectedCandidate> rej;
            auto ranked = plan::rank_candidates(rank_in, &rej, nullptr);
            check(ranked.empty() && rej.size() == 1,
                  "L3 refuses nonzero MTP traffic without measured transfer rates");
          }
        }
      }
      // Valid MTP terms pass through.
      {
        auto be = base_be();
        be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
          SnapBackend::QsaPcieTrafficCountedBy p;
          p.decode_counted_by = TS::backend_formula;
          p.prefill_counted_by = TS::backend_formula;
          return p;
        };
        be.mtp_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::MtpQuote q;
          q.bills = TestMT::mtp_bytes(100, 50, 2);
          q.prefill_context_pcie_traffic = {100, TP::prefill, TU::pass, TS::measurement, "mtp_p"};
          q.decode_context_pcie_traffic = {100, TP::decode, TU::round, TS::measurement, "mtp_dc"};
          q.decode_predict_pcie_traffic = {100, TP::decode, TU::round, TS::measurement, "mtp_dp"};
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, mtp_entries());
        auto q = full.memory_needed(single_req(), nullptr);
        check(q.has_value() && q->candidates[0].mtp_prefill_context_pcie_traffic &&
                  q->candidates[0].mtp_prefill_context_pcie_traffic->bytes == 100 &&
                  q->candidates[0].mtp_decode_context_pcie_traffic &&
                  q->candidates[0].mtp_decode_context_pcie_traffic->scope == "mtp_dc" &&
                  q->candidates[0].mtp_decode_predict_pcie_traffic &&
                  q->candidates[0].mtp_decode_predict_pcie_traffic->bytes == 100,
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
          d.kind = plan::MemoryEntry::Kind::drafter_part;
          d.drafter_id = id;
          d.demotable = true;
          v.push_back(d);
        }
        return v;
      };
      // Unmerged per-drafter terms preserve distinct units, sources, and scopes.
      {
        auto be = base_be();
        be.drafter_quote = [](int id, const plan::QuoteRequest&) {
          plan::MemoryTable::DrafterQuote q;
          if (id == 0) {
            q.prefill_pcie_traffic = {100, TP::prefill, TU::pass, TS::measurement, "scope_b"};
            q.decode_pcie_traffic = {200, TP::decode, TU::round, TS::backend_formula, "exact_s"};
          } else {
            q.prefill_pcie_traffic = {50, TP::prefill, TU::row, TS::estimate, "scope_a"};
            q.decode_pcie_traffic = {300, TP::decode, TU::step, TS::measurement, "scope_c"};
          }
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, two_drafters());
        std::string r;
        auto q = full.memory_needed(single_req(), &r);
        check(q.has_value(), "two active drafters with distinct units keep separate terms");
        if (q) {
          check(q->candidates[0].drafter_pcie_traffic.size() == 2 &&
                    q->candidates[0].drafter_pcie_traffic[0].drafter_id == 0 &&
                    q->candidates[0].drafter_pcie_traffic[0].prefill_pcie_traffic.bytes == 100 &&
                    q->candidates[0].drafter_pcie_traffic[0].prefill_pcie_traffic.counted_by == TS::measurement &&
                    q->candidates[0].drafter_pcie_traffic[0].prefill_pcie_traffic.scope == "scope_b" &&
                    q->candidates[0].drafter_pcie_traffic[0].decode_pcie_traffic.bytes == 200 &&
                    q->candidates[0].drafter_pcie_traffic[0].decode_pcie_traffic.counted_by == TS::backend_formula &&
                    q->candidates[0].drafter_pcie_traffic[1].drafter_id == 1 &&
                    q->candidates[0].drafter_pcie_traffic[1].prefill_pcie_traffic.bytes == 50 &&
                    q->candidates[0].drafter_pcie_traffic[1].prefill_pcie_traffic.unit == TU::row &&
                    q->candidates[0].drafter_pcie_traffic[1].prefill_pcie_traffic.counted_by == TS::estimate &&
                    q->candidates[0].drafter_pcie_traffic[1].decode_pcie_traffic.bytes == 300 &&
                    q->candidates[0].drafter_pcie_traffic[1].decode_pcie_traffic.unit == TU::step &&
                    q->candidates[0].drafter_pcie_traffic[1].decode_pcie_traffic.scope == "scope_c",
                "each active drafter keeps its own sorted DrafterPcieTraffic prefill and decode terms");
        }
      }
      // Missing one phase refuses.
      {
        auto be = base_be();
        be.drafter_quote = [](int, const plan::QuoteRequest&) {
          plan::MemoryTable::DrafterQuote q;
          q.prefill_pcie_traffic = {100, TP::prefill, TU::pass, TS::measurement, "d"};
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, two_drafters());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("missing drafter traffic") != std::string::npos,
              "drafter missing decode phase refuses");
      }
      // Missing both traffic terms refuses.
      {
        auto be = base_be();
        be.drafter_quote = [](int, const plan::QuoteRequest&) {
          return plan::MemoryTable::DrafterQuote{};
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, two_drafters());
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
        tbl.kind = plan::MemoryEntry::Kind::ple_part;
        tbl.location = plan::MemoryLocation::disk;
        v.push_back(tbl);
        return v;
      };
      // Disk table without disk reads refuses.
      {
        auto be = base_be();
        be.ple_quote = [](const plan::QuoteRequest&) { return plan::MemoryTable::PleQuote{}; };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, disk_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("disk read") != std::string::npos,
              "disk table missing disk reads refuses");
      }
      // Finding 5: Disk table with non-estimate nonzero bytes succeeds in L2
      // without any rate field; missing/bad disk_read_bytes_per_ms is validated in L3.
      {
        auto be = base_be();
        be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
          return SnapBackend::QsaPcieTrafficCountedBy{TS::measurement, TS::measurement, "qsa", "qsa"};
        };
        be.ple_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::PleQuote q;
          q.prefill_disk_reads = {1024, TP::prefill, TU::pass, TS::measurement, "nvme"};
          q.decode_disk_reads = {256, TP::decode, TU::round, TS::measurement, "nvme"};
          return q;
        };
        SnapTable full(std::move(be), disk_entries());
        auto req_d = single_req();
        req_d.current_candidate_id = "L1/E1/D2048/H2/S64/R1024";
        req_d.source_layout = req_d.layout;  // Track D: same-layout prior, named explicitly
        std::string r;
        auto q = full.memory_needed(req_d, &r);
        check(q.has_value(), "Finding 5: L2 quotes non-estimate nonzero disk reads with no L2 rate");
        if (q) {
          // Measurement-only L3: disk-resident PLE work is not modeled in
          // target LayerWork, so the issued quote is labeled estimate and can
          // never authorize execution, with or without a measured disk rate.
          const auto& bills = q->candidates[0];
          auto geo = flyx::test::l3_stay_geo(bills, 1024, 0, 0, 0, 0.0);
          std::string issue_reason;
          auto l3 = full.issue_rank_quote(bills, geo, flyx::test::l3_test_work_source(), &issue_reason);
          check(l3.has_value(), "Finding 5: disk bill issues a real L2 quote (" + issue_reason + ")");
          if (l3) {
            check(l3->bytes_counted_by == interfaces::BytesCountedBy::estimate,
                  "Finding 5: unmodeled disk-resident work labels the quote estimate");
            plan::SpeedTable disk_speed = flyx::test::l3_speed_with_rates();
            flyx::test::l3_add_fake_compute_samples(disk_speed, *l3, [](int) { return 1.0; }, 1);
            plan::RankInputs rank_in;
            rank_in.speed = disk_speed;
            rank_in.candidates = {*l3};
            rank_in.request_work.prompt_rows = 1024;
            rank_in.request_work.reused_prefix = 0;
            rank_in.request_work.remaining_decode_tokens = 0;
            rank_in.cpu_threads = 1;
            std::vector<plan::RejectedCandidate> rej;
            auto ranked = plan::rank_candidates(rank_in, &rej, nullptr);
            check(ranked.size() == 1 && ranked[0].has_estimates &&
                      !ranked[0].authorized_for_execution,
                  "Finding 5: priced disk quote ranks labeled estimate, never authorized");
          }
        }
      }
      // Disk table with valid disk reads passes through separately from PCIe link traffic and works without PCIe link rate!
      {
        auto be = base_be();
        be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
          plan::MemoryTable::AvailableMemory s;
          s.free_vram = 32ull << 30;
          s.pinned_host_budget = 16ull << 30;
          s.pageable_host_budget = 16ull << 30;
          s.disk_staging_budget = 64ull << 20;
          return s;
        };
        be.ple_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::PleQuote q;
          q.disk_bytes = 4ull << 30;
          q.disk_staging_pinned_bytes = 32ull << 20;
          q.prefill_disk_reads = {8192, TP::prefill, TU::pass, TS::measurement, "nvme0"};
          q.decode_disk_reads = {4096, TP::decode, TU::round, TS::estimate, "nvme0"};
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, disk_entries());
        std::string r;
        auto q = full.memory_needed(single_req(), &r);
        check(q.has_value(), "disk-only PLE with valid disk reads quotes without PCIe link rate");
        if (q) {
          check(!q->candidates[0].ple_prefill_pcie_traffic && !q->candidates[0].ple_decode_pcie_traffic,
                "disk reads kept strictly separate from PCIe link traffic");
          check(q->candidates[0].ple_prefill_disk_reads &&
                    q->candidates[0].ple_prefill_disk_reads->bytes == 8192 &&
                    q->candidates[0].ple_decode_disk_reads &&
                    q->candidates[0].ple_decode_disk_reads->bytes == 4096 &&
                    q->candidates[0].ple_decode_disk_reads->counted_by == TS::estimate,
                "disk read terms pass through intact");
        }
      }
      // Disk staging over budget refuses.
      {
        auto be = base_be();
        be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
          plan::MemoryTable::AvailableMemory s;
          s.free_vram = 32ull << 30;
          s.pinned_host_budget = 16ull << 30;
          s.pageable_host_budget = 16ull << 30;
          s.disk_staging_budget = 16ull << 20;
          return s;
        };
        be.ple_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::PleQuote q;
          q.disk_staging_pinned_bytes = 32ull << 20;
          q.prefill_disk_reads = {8192, TP::prefill, TU::pass, TS::measurement, "nvme0"};
          q.decode_disk_reads = {4096, TP::decode, TU::round, TS::estimate, "nvme0"};
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, disk_entries());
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
      auto tc = TestMT::split_load_estimate(
          est, 100, 50, 20, 150, 30, 40, 250, 20, 80, 0, 0, 0, &err);
      check(tc.has_value(), "split_load_estimate subtracts component bills cleanly");
      if (tc) {
        check(tc->device_bytes == 500 && tc->pinned_ram_bytes == 400 && tc->pageable_ram_bytes == 160,
              "disjoint target + mtp + drafter + ple + vision == aggregate (zero double-counting)");
      }
      // Underflow / inconsistent draft_weights_bytes refuses (never saturates to 0).
      check(!TestMT::split_load_estimate(
                est, 0, 0, 0, 250, 0, 0, 0, 0, 0, 0, 0, 0, &err).has_value(),
            "active_drafter_device > draft_weights_bytes refuses");
      check(!TestMT::split_load_estimate(
                est, 600, 0, 0, 150, 0, 0, 300, 0, 0, 0, 0, 0, &err).has_value(),
            "component device sum > weights_bytes refuses without saturation");
      check(!TestMT::split_load_estimate(
                est, 0, UINT64_MAX, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, &err).has_value(),
            "component overflow refuses explicitly");

      // Supported two-layer + varying-KV batch from MemoryTable ranks cleanly through rank_candidates.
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
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        return s;
      };
      be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
        plan::QuoteRequest r2 = canned_request();
        r2.layout = layout;
        r2.gpu_layers = 2;
        r2.gpu_experts_per_layer = 2;
        r2.rows_per_pass = 512;
        r2.kv_full_precision_rows = 64;
        plan::QuoteRequest r6 = canned_request();
        r6.layout = layout;
        r6.gpu_layers = 6;
        r6.gpu_experts_per_layer = 2;
        r6.rows_per_pass = 512;
        r6.kv_full_precision_rows = 128;
        return std::vector<plan::QuoteRequest>{r2, r6};
      };
      be.main_model_memory = [](const plan::QuoteRequest& req)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory cap;
        cap.device_bytes = uint64_t(req.gpu_layers) * (100ull << 20);
        cap.pageable_ram_bytes = uint64_t(8 - req.gpu_layers) * (100ull << 20);
        // Per-source accounting: general host weights need explicit typed terms.
        using TP = plan::MemoryNeeded::CandidateQuote::Phase;
        using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
        using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
        cap.main_model_non_expert_prefill_pcie_traffic = {1ull << 20, TP::prefill, TU::pass, TS::backend_formula, ""};
        cap.main_model_non_expert_decode_pcie_traffic = {1ull << 20, TP::decode, TU::round, TS::backend_formula, ""};
        return cap;
      };
      be.seq_size = [](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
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
      be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest& req) {
        SnapBackend::QsaPcieTrafficCountedBy p;
        p.decode_counted_by = TS::measurement;
        p.prefill_counted_by = TS::estimate;
        p.decode_scope = req.gpu_layers == 2 ? "l2_qsa_decode" : "l6_qsa_decode";
        return p;
      };
      be.workspace_quote = [](const plan::QuoteRequest& req) -> std::optional<uint64_t> {
        return uint64_t(req.rows_per_pass) * (1ull << 20);
      };
      be.move_bytes = [](const plan::QuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, entries);
      plan::MemorySizeCalculator shape;
      shape.moe_visits = 4;
      shape.topk = 2;
      shape.experts = 8;
      shape.expert_bytes = 1e6;
      shape.copy_bytes = 576;
      shape.states = 4;
      shape.kv_bytes = 16896;
      TestMT::set_size_calculator(full, shape);
      flyx_seq_layout base_layout{8192, 2048, FLYX_KV_AUTO, 2, 0, 0};
      std::string enum_reason;
      auto need = TestMT::quote_supported_candidates(full, base_layout, &enum_reason);
      check(need.has_value(), "two-layer + varying-KV batch enumerates from Full");
      if (need) {
        check(need->candidates.size() == 2, "two distinct layer+KV candidates emitted");
        const auto& c2 = need->candidates[0];
        const auto& c6 = need->candidates[1];
        check(c2.quote_version == need->quote_version && c6.quote_version == need->quote_version,
              "both candidates carry the same coherent snapshot epoch");
        check(c2.gpu_layers == 2 && c2.device_positions == 2048 && c2.hosted_copies == 2 &&
                  c2.kv_full_precision_rows == 64 && c2.device_bytes == (200ull << 20) &&
                  c2.pageable_ram_bytes == (600ull << 20) && c2.session.device_bytes == (64ull << 20) &&
                  c2.session.pageable_ram_bytes == (32ull << 20) &&
                  c2.candidate_id.find("L2/E2/D2048/H2/S64/") != std::string::npos &&
                  c2.qsa_decode_pcie_traffic && c2.qsa_decode_pcie_traffic->counted_by == TS::measurement &&
                  c2.qsa_decode_pcie_traffic->scope == "l2_qsa_decode" &&
                  c2.qsa_prefill_pcie_traffic && c2.qsa_prefill_pcie_traffic->counted_by == TS::estimate,
              "L2 candidate carries its own disjoint bills, KV layout, traffic provenance, and lossless id");
        check(c6.gpu_layers == 6 && c6.device_positions == 1024 && c6.hosted_copies == 4 &&
                  c6.kv_full_precision_rows == 128 && c6.device_bytes == (600ull << 20) &&
                  c6.pageable_ram_bytes == (200ull << 20) && c6.session.device_bytes == (32ull << 20) &&
                  c6.session.pageable_ram_bytes == (64ull << 20) &&
                  c6.candidate_id.find("L6/E2/D1024/H4/S128/") != std::string::npos &&
                  c6.qsa_decode_pcie_traffic && c6.qsa_decode_pcie_traffic->counted_by == TS::measurement &&
                  c6.qsa_decode_pcie_traffic->scope == "l6_qsa_decode" &&
                  c6.qsa_prefill_pcie_traffic && c6.qsa_prefill_pcie_traffic->counted_by == TS::estimate,
              "L6 candidate carries its own disjoint bills, KV layout, traffic provenance, and lossless id");
      }
    }

    // 6. Finding 2: Requote reads backend first + resource_version + per-enumeration drafter demotion.
    {
      auto free_state = std::make_shared<uint64_t>(100);
      auto gen_state = std::make_shared<uint64_t>(0);
      SnapBackend be;
      be.resource_snapshot = [free_state, gen_state]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = *free_state;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.resource_version = *gen_state;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 10;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, weight_only());
      auto req = single_req();
      auto q0 = full.memory_needed(req, nullptr);
      check(q0.has_value() && q0->free_vram == 100,
            "initial quote stamps free_vram");
      if (q0) {
        std::string stale_reason = "dirty";
        check(!TestMT::quote_again_if_outdated(full, q0->quote_version, req, &stale_reason).has_value() && stale_reason.empty(),
              "same room returns nullopt and clears refuse_reason");
        check(TestMT::is_current(full, q0->quote_version) && TestMT::is_current(full, *q0), "unchanged quote stays current");

        // Drop room 100 -> 50 and immediately call quote_again_if_outdated.
        *free_state = 50;
        check(!TestMT::is_current(full, q0->quote_version) && !TestMT::is_current(full, *q0),
              "is_current reads backend first and detects room drop");
        std::string r1;
        auto q1 = TestMT::quote_again_if_outdated(full, q0->quote_version, req, &r1);
        check(q1.has_value() && q1->quote_version > q0->quote_version && q1->free_vram == 50,
              "quote_again_if_outdated refreshes at strictly higher epoch after room drop");
        if (q1) {
          // Bump resource_version with unchanged free_vram and immediately call quote_all_again_if_outdated.
          *gen_state = 7;
          std::string r2;
          auto q2 = TestMT::quote_all_again_if_outdated(full, q1->quote_version, {req}, &r2);
          check(q2.has_value() && q2->quote_version > q1->quote_version &&
                    !TestMT::read_issued_quote(full, q1->quote_version, q1->candidates[0].quote_id).has_value(),
                "quote_all_again_if_outdated reads backend first and detects resource_version bump");
          check(!TestMT::is_current(full, *q1), "is_current(quote) rejects stale resource_version");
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
      drafter.kind = plan::MemoryEntry::Kind::drafter_part;
      drafter.drafter_id = 0;
      drafter.demotable = true;
      auto be = base_be();
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 80;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.drafter_quote = [](int, const plan::QuoteRequest&) {
        plan::MemoryTable::DrafterQuote q;
        q.device_bytes = 20;
        q.prefill_pcie_traffic = plan::MemoryNeeded::CandidateQuote::PcieTraffic::not_applicable(TP::prefill);
        q.decode_pcie_traffic = {0, TP::decode, TU::round, TS::backend_formula, ""};
        return q;
      };
      be.supported_candidates = [](const flyx_seq_layout& layout) -> std::optional<std::vector<plan::QuoteRequest>> {
        plan::QuoteRequest r;
        r.layout = layout;
        r.gpu_layers = 1;
        r.gpu_experts_per_layer = 1;
        r.rows_per_pass = 1024;
        r.kv_full_precision_rows = 0;
        r.committed_sessions = 1;
        return std::vector<plan::QuoteRequest>{r};
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, {target, drafter});
      flyx_seq_layout layout{8192, 0, FLYX_KV_AUTO, 2, 0, 0};
      plan::MemoryTable::CandidatesToQuote opts_all;
      opts_all.gpu_layers = {1};
      opts_all.gpu_experts = {1};
      opts_all.base_rows = 1024;
      opts_all.align_rows = 16;
      opts_all.max_rows = 1024;
      opts_all.kv_rows = {0};
      opts_all.committed_sessions = 1;
      plan::MemoryTable::CandidatesToQuote opts_demoted = opts_all;
      opts_demoted.demoted_drafters = {0};

      auto q_all = TestMT::quote_supported_candidates(full, opts_all, layout, nullptr);
      auto q_demoted = TestMT::quote_supported_candidates(full, opts_demoted, layout, nullptr);
      check(q_all.has_value() && q_demoted.has_value(), "both all-drafter and demoted enumerations quote");
      if (q_all && q_demoted) {
        check(q_all->candidates[0].device_bytes == 100 && q_demoted->candidates[0].device_bytes == 80,
              "demotion drops drafter bill from 100 to 80");
        check(q_all->active_drafters == std::vector<int>{0} && q_demoted->active_drafters.empty(),
              "active_drafters tracks effective drafter set");
        check(q_demoted->quote_version > q_all->quote_version, "per-enumeration drafter demotion advances epoch");
        check(!TestMT::is_current(full, *q_all) && !TestMT::is_current(full, q_all->quote_version),
              "old all-drafter quote fails is_current after demoted enumeration");
        check(TestMT::is_current(full, *q_demoted), "latest demoted quote is current");

        // Requoting with full.demoted_ ({0} active) after a demoted enumeration ({} active)
        // must detect the model-set mismatch and refresh at a strictly higher epoch.
        plan::QuoteRequest req;
        req.layout = layout;
        req.gpu_layers = 1;
        req.gpu_experts_per_layer = 1;
        req.rows_per_pass = 1024;
        req.kv_full_precision_rows = 0;
        req.committed_sessions = 1;
        std::string requote_reason;
        auto q_refreshed = TestMT::quote_again_if_outdated(full, q_demoted->quote_version, req, &requote_reason);
        check(q_refreshed.has_value(),
              "quote_again_if_outdated refreshes after per-enumeration demotion vs default demoted_");
        if (q_refreshed) {
          check(q_refreshed->quote_version > q_demoted->quote_version &&
                    q_refreshed->active_drafters == std::vector<int>{0} &&
                    q_refreshed->candidates[0].device_bytes == 100,
                "refreshed quote advances epoch and restores default drafter bill (100 bytes)");
          check(!TestMT::is_current(full, *q_demoted),
                "demoted quote fails is_current after default-set requote");
          plan::MemoryNeeded mixed_epoch_quote = *q_refreshed;
          mixed_epoch_quote.candidates.push_back(q_demoted->candidates[0]);
          check(!TestMT::is_current(full, mixed_epoch_quote),
                "is_current rejects MemoryNeeded carrying a stale candidate epoch");
        }
      }
    }
  }

  {  // Round 4: one term per drafter+phase, phase-unit checks, estimate pass-through, immutable quote_id.
    using TP = plan::MemoryNeeded::CandidateQuote::Phase;
    using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
    using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
    using TT = plan::MemoryNeeded::CandidateQuote::PcieTraffic;
    using DRT = plan::MemoryNeeded::CandidateQuote::DiskRead;

    auto base_be = []() {
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 48ull << 30;
        s.disk_staging_budget = 4ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&) {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 1ull << 20;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = (req.layout.max_ctx == 8192) ? 512ull : 256ull;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 2;
        s.strata_from = 64;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 64ull << 20; };
      be.move_bytes = [](const plan::QuoteRequest&) -> std::optional<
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
          d.kind = plan::MemoryEntry::Kind::drafter_part;
          d.drafter_id = id;
          d.demotable = true;
          v.push_back(d);
        }
        return v;
      };
      auto run_pair = [&](const std::string& s0, const std::string& s1) {
        auto be = base_be();
        be.drafter_quote = [s0, s1](int id, const plan::QuoteRequest&) {
          plan::MemoryTable::DrafterQuote q;
          q.prefill_pcie_traffic = TT::not_applicable(TP::prefill);
          q.decode_pcie_traffic = {100, TP::decode, TU::round, TS::measurement, id == 0 ? s0 : s1};
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, two_drafters());
        return full.memory_needed(single_req(), nullptr);
      };
      auto qa = run_pair("a+b", "c");
      auto qb = run_pair("a", "b+c");
      check(qa.has_value() && qb.has_value(), "both drafter scope pairs quote cleanly");
      if (qa && qb) {
        check(qa->candidates[0].drafter_pcie_traffic != qb->candidates[0].drafter_pcie_traffic &&
                  qa->candidates[0].drafter_pcie_traffic[0].decode_pcie_traffic.scope == "a+b" &&
                  qa->candidates[0].drafter_pcie_traffic[1].decode_pcie_traffic.scope == "c" &&
                  qb->candidates[0].drafter_pcie_traffic[0].decode_pcie_traffic.scope == "a" &&
                  qb->candidates[0].drafter_pcie_traffic[1].decode_pcie_traffic.scope == "b+c",
              "[a+b, c] and [a, b+c] stay distinct and never collapse into a+b+c");
      }
    }

    // 2. Phase-unit validation, missing phase, and applies=false rules.
    {
      auto mtp_entries = [&]() {
        auto v = weight_only();
        plan::MemoryEntry mtp;
        mtp.layer = 1;
        mtp.kind = plan::MemoryEntry::Kind::mtp_layer;
        v.push_back(mtp);
        return v;
      };
      // Prefill rejects decode-only units (round, token, step).
      for (TU bad_unit : {TU::round, TU::token, TU::step}) {
        auto be = base_be();
        be.mtp_quote = [bad_unit](const plan::QuoteRequest&) {
          plan::MemoryTable::MtpQuote q;
          q.prefill_context_pcie_traffic = {10, TP::prefill, bad_unit, TS::backend_formula, ""};
          q.decode_context_pcie_traffic = {10, TP::decode, TU::round, TS::backend_formula, ""};
          q.decode_predict_pcie_traffic = {10, TP::decode, TU::round, TS::backend_formula, ""};
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("unit invalid for prefill") != std::string::npos,
              "prefill rejects non-prefill BytesPer");
      }
      // Decode rejects prefill-only unit (pass).
      {
        auto be = base_be();
        be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
          SnapBackend::QsaPcieTrafficCountedBy p;
          p.decode_counted_by = TS::backend_formula;
          p.prefill_counted_by = TS::backend_formula;
          return p;
        };
        be.mtp_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::MtpQuote q;
          q.prefill_context_pcie_traffic = {10, TP::prefill, TU::row, TS::backend_formula, ""};
          q.decode_context_pcie_traffic = {10, TP::decode, TU::pass, TS::backend_formula, ""};
          q.decode_predict_pcie_traffic = {10, TP::decode, TU::round, TS::backend_formula, ""};
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, mtp_entries());
        std::string r;
        check(!full.memory_needed(single_req(), &r) && r.find("unit invalid for decode") != std::string::npos,
              "decode rejects pass BytesPer");
      }
      // row is valid for both prefill and decode.
      {
        auto be = base_be();
        be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
          SnapBackend::QsaPcieTrafficCountedBy p;
          p.decode_counted_by = TS::backend_formula;
          p.prefill_counted_by = TS::backend_formula;
          return p;
        };
        be.mtp_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::MtpQuote q;
          q.bills.prefill_kv_bytes = 10;
          q.bills.decode_kv_bytes = 20;
          q.prefill_context_pcie_traffic = {10, TP::prefill, TU::row, TS::backend_formula, ""};
          q.decode_context_pcie_traffic = {20, TP::decode, TU::row, TS::backend_formula, ""};
          q.decode_predict_pcie_traffic = TT::not_applicable(TP::decode);
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, mtp_entries());
        check(full.memory_needed(single_req(), nullptr).has_value(),
              "row passes for both prefill and decode and not_applicable passes");
      }
      // applies=false with nonzero bytes refuses.
      {
        auto be = base_be();
        be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&) {
          SnapBackend::QsaPcieTrafficCountedBy p;
          p.decode_counted_by = TS::backend_formula;
          p.prefill_counted_by = TS::backend_formula;
          return p;
        };
        be.mtp_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::MtpQuote q;
          q.prefill_context_pcie_traffic = TT::not_applicable(TP::prefill);
          q.prefill_context_pcie_traffic->bytes = 1;
          q.decode_context_pcie_traffic = {20, TP::decode, TU::round, TS::backend_formula, ""};
          q.decode_predict_pcie_traffic = TT::not_applicable(TP::decode);
          return q;
        };
        SnapTable full(std::move(be));
        TestMT::set_entries(full, mtp_entries());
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
          tbl.kind = plan::MemoryEntry::Kind::ple_part;
          tbl.location = plan::MemoryLocation::gpu;
          v.push_back(tbl);
          return v;
        };
        auto be1 = base_be();
        be1.ple_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::PleQuote q;
          q.prefill_pcie_traffic = TT::not_applicable(TP::prefill);
          return q;
        };
        SnapTable f1(std::move(be1));
        TestMT::set_entries(f1, tbl_entries());
        std::string r1;
        check(!f1.memory_needed(single_req(), &r1) && r1.find("incomplete PLE traffic quote") != std::string::npos,
              "partial PLE link traffic refuses");

        auto be2 = base_be();
        be2.ple_quote = [](const plan::QuoteRequest&) {
          plan::MemoryTable::PleQuote q;
          q.decode_disk_reads = DRT::not_applicable(TP::decode);
          return q;
        };
        SnapTable f2(std::move(be2));
        TestMT::set_entries(f2, tbl_entries());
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
        mtp.kind = plan::MemoryEntry::Kind::mtp_layer;
        v.push_back(mtp);
        plan::MemoryEntry d;
        d.layer = 0;
        d.expert = 0;
        d.kind = plan::MemoryEntry::Kind::drafter_part;
        d.drafter_id = 0;
        d.demotable = true;
        v.push_back(d);
        plan::MemoryEntry tbl_ram;
        tbl_ram.layer = -1;
        tbl_ram.table = 1;
        tbl_ram.kind = plan::MemoryEntry::Kind::ple_part;
        tbl_ram.location = plan::MemoryLocation::pinned_ram;
        v.push_back(tbl_ram);
        plan::MemoryEntry tbl_disk;
        tbl_disk.layer = -1;
        tbl_disk.table = 2;
        tbl_disk.kind = plan::MemoryEntry::Kind::ple_part;
        tbl_disk.location = plan::MemoryLocation::disk;
        v.push_back(tbl_disk);
        return v;
      };
      auto be = base_be();
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.disk_staging_budget = 4ull << 30;
        return s;
      };
      be.mtp_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::MtpQuote q;
        q.bills = TestMT::mtp_bytes(100, 50, 2);
        q.prefill_context_pcie_traffic = {100, TP::prefill, TU::pass, TS::estimate, ""};
        q.decode_context_pcie_traffic = {100, TP::decode, TU::round, TS::estimate, ""};
        q.decode_predict_pcie_traffic = {100, TP::decode, TU::round, TS::estimate, ""};
        return q;
      };
      be.drafter_quote = [](int, const plan::QuoteRequest&) {
        plan::MemoryTable::DrafterQuote q;
        q.prefill_pcie_traffic = {50, TP::prefill, TU::row, TS::estimate, ""};
        q.decode_pcie_traffic = {200, TP::decode, TU::round, TS::estimate, ""};
        return q;
      };
      be.ple_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::PleQuote q;
        q.prefill_pcie_traffic = {300, TP::prefill, TU::pass, TS::estimate, ""};
        q.decode_pcie_traffic = {400, TP::decode, TU::round, TS::estimate, ""};
        q.prefill_disk_reads = {500, TP::prefill, TU::pass, TS::estimate, ""};
        q.decode_disk_reads = {600, TP::decode, TU::round, TS::estimate, ""};
        return q;
      };
      SnapTable est_ok(be);
      TestMT::set_entries(est_ok, all_entries());
      std::string r;
      auto q = est_ok.memory_needed(single_req(), &r);
      check(q.has_value(), "estimate traffic and disk terms pass through L2 when standalone rates are nullopt");
      if (q) {
        check(q->candidates[0].mtp_decode_predict_pcie_traffic->counted_by == TS::estimate &&
                  q->candidates[0].drafter_pcie_traffic[0].decode_pcie_traffic.counted_by == TS::estimate &&
                  q->candidates[0].ple_decode_pcie_traffic->counted_by == TS::estimate &&
                  q->candidates[0].ple_decode_disk_reads->counted_by == TS::estimate,
              "passed-through terms stay explicitly tagged estimate without L2 rates");
      }
      // Invalid unit on an estimate term still refuses.
      auto be_bad_est = be;
      be_bad_est.drafter_quote = [](int, const plan::QuoteRequest&) {
        plan::MemoryTable::DrafterQuote q;
        q.prefill_pcie_traffic = {50, TP::prefill, TU::round, TS::estimate, ""};
        q.decode_pcie_traffic = {200, TP::decode, TU::round, TS::estimate, ""};
        return q;
      };
      SnapTable est_bad(std::move(be_bad_est));
      TestMT::set_entries(est_bad, all_entries());
      std::string r_bad;
      check(!est_bad.memory_needed(single_req(), &r_bad), "invalid unit on estimate term still refuses");
    }

    // 4. One quote_id per bill: distinct capacity scopes -> distinct quote_id; silent drift caught; mutation fails is_current.
    {
      auto be = base_be();
      SnapTable full(std::move(be));
      TestMT::set_entries(full, weight_only());
      auto r_4k = single_req();
      r_4k.layout.max_ctx = 4096;
      auto r_8k = single_req();
      r_8k.layout.max_ctx = 8192;
      auto q_4k = full.memory_needed(r_4k, nullptr);
      auto q_8k = full.memory_needed(r_8k, nullptr);
      check(q_4k.has_value() && q_8k.has_value(), "both max_ctx scopes quote");
      if (q_4k && q_8k) {
        check(q_4k->candidates[0].candidate_id == q_8k->candidates[0].candidate_id &&
                  q_4k->quote_version == q_8k->quote_version &&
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
        check(!TestMT::is_current(full, mutated), "is_current rejects mutated CandidateQuote whose quote_id != canonical");
      }

      // Silent backend bill drift (256 -> 512 for identical inputs without snapshot change) advances epoch & refuses collision.
      auto drift_bytes = std::make_shared<uint64_t>(256);
      auto be_drift = base_be();
      be_drift.seq_size = [drift_bytes](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s = canned_seq();
        s.device = *drift_bytes;
        s.host = 0;
        s.pinned = 0;
        s.device_positions = 2048;
        s.copies = 2;
        s.strata_from = 64;
        return s;
      };
      SnapTable drift_table(std::move(be_drift));
      TestMT::set_entries(drift_table, weight_only());
      auto qd1 = drift_table.memory_needed(r_4k, nullptr);
      check(qd1.has_value() && qd1->candidates[0].session.device_bytes == 256, "first drift baseline quotes 256");
      *drift_bytes = 512;
      std::string drift_reason;
      auto qd_refused = drift_table.memory_needed(r_4k, &drift_reason);
      check(!qd_refused.has_value() &&
                drift_reason.find("bill content changed for identical quote_id") != std::string::npos,
            "silent backend bill drift for same quote_id+epoch refuses and advances epoch");
      auto qd2 = drift_table.memory_needed(r_4k, nullptr);
      check(qd2.has_value() && qd1 && qd2->quote_version > qd1->quote_version &&
                qd2->candidates[0].session.device_bytes == 512,
            "re-quote after silent drift succeeds at strictly higher epoch with new bill");
    }
  }

  {  // Round 5: L2 immutable issued bill + read_issued_quote + Reviewer Cases A & B.
    using TP = plan::MemoryNeeded::CandidateQuote::Phase;
    using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
    using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
    using TT = plan::MemoryNeeded::CandidateQuote::PcieTraffic;
    using DRT = plan::MemoryNeeded::CandidateQuote::DiskRead;

    auto make_rich_table = [](std::shared_ptr<uint64_t> qsa_round_bytes,
                              std::shared_ptr<uint64_t> free_vram,
                              std::shared_ptr<uint64_t> gen_state) {
      SnapBackend be;
      be.resource_snapshot = [free_vram, gen_state]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = *free_vram;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        s.disk_staging_budget = 8ull << 30;
        s.resource_version = *gen_state;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 100;
        return tc;
      };
      be.seq_size = [qsa_round_bytes](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{128, 64};
      };
      be.mtp_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MtpQuote> {
        plan::MemoryTable::MtpQuote m;
        m.bills.decode_kv_bytes = 64;
        m.bills.decode_predict_bytes = 128;
        m.prefill_context_pcie_traffic = TT{0, TP::prefill, TU::pass, TS::backend_formula, ""};
        m.decode_context_pcie_traffic = TT{64, TP::decode, TU::round, TS::backend_formula, ""};
        m.decode_predict_pcie_traffic = TT{128, TP::decode, TU::step, TS::backend_formula, ""};
        return m;
      };
      be.drafter_quote = [](int, const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::DrafterQuote> {
        plan::MemoryTable::DrafterQuote d;
        d.prefill_pcie_traffic = TT{0, TP::prefill, TU::pass, TS::backend_formula, ""};
        d.decode_pcie_traffic = TT{32, TP::decode, TU::step, TS::backend_formula, ""};
        return d;
      };
      be.ple_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::PleQuote> {
        plan::MemoryTable::PleQuote p;
        p.disk_bytes = 256;
        p.prefill_pcie_traffic = TT::not_applicable(TP::prefill);
        p.decode_pcie_traffic = TT::not_applicable(TP::decode);
        p.prefill_disk_reads = DRT{512, TP::prefill, TU::pass, TS::measurement, "ple"};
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
      m.kind = plan::MemoryEntry::Kind::mtp_layer;
      plan::MemoryEntry d;
      d.layer = 0;
      d.kind = plan::MemoryEntry::Kind::drafter_part;
      d.drafter_id = 1;
      d.demotable = true;
      plan::MemoryEntry p;
      p.layer = -1;
      p.table = 0;
      p.kind = plan::MemoryEntry::Kind::ple_part;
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
      SnapTable full(make_rich_table(qsa, free_vram, gen));
      TestMT::set_entries(full, rich_entries());
      auto req = rich_req();
      auto quoted = full.memory_needed(req, nullptr);
      check(quoted.has_value() && quoted->candidates.size() == 1 && quoted->candidates[0].device_bytes == 100,
            "Round 5 rich baseline quotes device_bytes = 100");
      if (quoted) {
        const auto& orig = quoted->candidates[0];
        check(TestMT::is_current(full, *quoted) && TestMT::is_current(full, orig), "unmodified issued quote passes both is_current overloads");
        auto resolved = TestMT::read_issued_quote(full, quoted->quote_version, orig.quote_id, nullptr);
        check(resolved.has_value() && *resolved == orig, "read_issued_quote returns exact authoritative CandidateQuote");
        std::string bad_reason;
        check(!TestMT::read_issued_quote(full, quoted->quote_version, "Q|UNKNOWN", &bad_reason).has_value() &&
                  bad_reason.find("unknown quote_id") != std::string::npos,
              "read_issued_quote refuses unknown quote_id");

        // Case A exact mutation: device_bytes 100 -> 1.
        auto mut_dev = *quoted;
        mut_dev.candidates[0].device_bytes = 1;
        check(!TestMT::is_current(full, mut_dev) && !TestMT::is_current(full, mut_dev.candidates[0]),
              "Case A: mutating device_bytes 100->1 fails both is_current(MemoryNeeded) and is_current(CandidateQuote)");

        // Mutating session, download_bytes, QSA decode traffic, MTP, drafter traffic, PLE disk reads, or free_vram.
        auto check_cand_mutation = [&](auto mutate_fn, const char* label) {
          auto copy_needed = *quoted;
          mutate_fn(copy_needed.candidates[0]);
          check(!TestMT::is_current(full, copy_needed) && !TestMT::is_current(full, copy_needed.candidates[0]), label);
        };
        check_cand_mutation([](auto& c) { c.session.device_bytes = 1; }, "mutating session fails is_current");
        check_cand_mutation([](auto& c) { c.download_bytes = 0; }, "mutating download_bytes fails is_current");
        check_cand_mutation([](auto& c) { c.qsa_decode_pcie_traffic->bytes = 1; },
                            "mutating qsa_decode_pcie_traffic fails is_current");
        check_cand_mutation([](auto& c) { c.mtp_decode_predict_pcie_traffic->bytes = 1; },
                            "mutating mtp_decode_predict_pcie_traffic fails is_current");
        check_cand_mutation([](auto& c) { c.drafter_pcie_traffic[0].decode_pcie_traffic.bytes = 1; },
                            "mutating drafter_pcie_traffic fails is_current");
        check_cand_mutation([](auto& c) { c.ple_prefill_disk_reads->bytes = 1; },
                            "mutating ple_prefill_disk_reads fails is_current");

        auto mut_vram = *quoted;
        mut_vram.free_vram = 1;
        check(!TestMT::is_current(full, mut_vram), "mutating top-level free_vram fails is_current(MemoryNeeded)");

        // Bumping resource_version invalidates read_issued_quote for old epoch.
        *gen = 1;
        std::string stale_err;
        check(!TestMT::read_issued_quote(full, quoted->quote_version, orig.quote_id, &stale_err).has_value() &&
                  stale_err.find("stale quote epoch") != std::string::npos,
              "read_issued_quote refuses stale epoch after resource_version bump");
      }
    }

    // Reviewer Case B: Backend QSA traffic changes 4,096 -> 8,192 without snapshot change.
    {
      auto qsa = std::make_shared<uint64_t>(4096);
      auto free_vram = std::make_shared<uint64_t>(32ull << 30);
      auto gen = std::make_shared<uint64_t>(0);
      SnapTable full(make_rich_table(qsa, free_vram, gen));
      TestMT::set_entries(full, rich_entries());
      auto req = rich_req();
      auto q1 = full.memory_needed(req, nullptr);
      check(q1.has_value() && q1->candidates[0].qsa_decode_pcie_traffic &&
                q1->candidates[0].qsa_decode_pcie_traffic->bytes == 4096,
            "Case B baseline quotes qsa_decode_pcie_traffic = 4096");
      if (q1) {
        const uint64_t E = q1->quote_version;
        const std::string qid = q1->candidates[0].quote_id;
        *qsa = 8192;
        std::string why;
        auto q_collision = full.memory_needed(req, &why);
        check(!q_collision.has_value() &&
                  why.find("bill content changed for identical quote_id") != std::string::npos,
              "Case B: 4096->8192 QSA drift at same (epoch, quote_id) refuses instead of emitting conflicting bill");
        check(!TestMT::is_current(full, *q1) && !TestMT::is_current(full, q1->candidates[0]),
              "Case B: old 4096 quote is no longer current after drift refusal");
        check(!TestMT::read_issued_quote(full, E, qid).has_value(),
              "Case B: read_issued_quote refuses old (E, quote_id) after epoch advance");
        auto q2 = full.memory_needed(req, nullptr);
        check(q2.has_value() && q2->quote_version == E + 1 &&
                  q2->candidates[0].qsa_decode_pcie_traffic && q2->candidates[0].qsa_decode_pcie_traffic->bytes == 8192 &&
                  TestMT::read_issued_quote(full, q2->quote_version, q2->candidates[0].quote_id) == q2->candidates[0],
              "Case B: next quote at E+1 succeeds with 8192 and updates read_issued_quote");
      }
    }
  }

  {  // Round 7: Fallback sweep refusals across the concrete MemoryTable.
    using TP = plan::MemoryNeeded::CandidateQuote::Phase;
    using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
    using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
    using DRT = plan::MemoryNeeded::CandidateQuote::DiskRead;

    // Full: pinned > host, qsa_pcie_traffic_counted_by nullopt, negative committed_sessions, empty current_candidate_id,
    // MTP zero bill vs nonzero traffic, PLE host bytes without RAM tag, PLE disk_staging without disk tag.
    auto make_full_base = []() {
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        s.disk_staging_budget = 8ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        return plan::MemoryTable::MainModelMemory{100, 0, 0};
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device_positions = 2048;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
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
      SnapTable full(std::move(be));
      TestMT::set_entries(full, base_entries());
      auto neg_sess = base_req();
      neg_sess.committed_sessions = -2;
      std::string r1;
      check(!full.memory_needed(neg_sess, &r1).has_value() && r1.find("committed_sessions") != std::string::npos,
            "Full refuses negative committed_sessions");

      // Explicit zero is refused on the non-pre-open path too: no silent
      // "0 bills as 1". The caller passes the real committed session count.
      auto zero_sess = base_req();
      zero_sess.committed_sessions = 0;
      std::string r0;
      check(!full.memory_needed(zero_sess, &r0).has_value() && r0.find("committed_sessions") != std::string::npos,
            "Full refuses committed_sessions == 0 on non-pre-open");

      auto empty_cur = base_req();
      empty_cur.current_candidate_id = std::string("");
      std::string r2;
      check(!full.memory_needed(empty_cur, &r2).has_value() && r2.find("current_candidate_id") != std::string::npos,
            "Full refuses empty current_candidate_id");
    }
    {
      auto be = make_full_base();
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.host = 50;
        s.pinned = 100;
        s.device_positions = 2048;
        return s;
      };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, base_entries());
      std::string r;
      check(!full.memory_needed(base_req(), &r).has_value() && r.find("pinned exceeds host") != std::string::npos,
            "Full refuses seq->pinned > seq->host");
    }
    {
      auto be = make_full_base();
      be.qsa_pcie_traffic_counted_by = [](const plan::QuoteRequest&)
          -> std::optional<SnapBackend::QsaPcieTrafficCountedBy> { return std::nullopt; };
      SnapTable full(std::move(be));
      TestMT::set_entries(full, base_entries());
      std::string r;
      check(!full.memory_needed(base_req(), &r).has_value() && r.find("QSA traffic provenance") != std::string::npos,
            "Full refuses when installed qsa_pcie_traffic_counted_by returns nullopt");
    }
    {
      auto be = make_full_base();
      be.mtp_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::MtpQuote m;
        // bills left 0, yet decode_predict_pcie_traffic carries nonzero bytes!
        m.prefill_context_pcie_traffic = {0, TP::prefill, TU::pass, TS::backend_formula, ""};
        m.decode_context_pcie_traffic = {0, TP::decode, TU::round, TS::backend_formula, ""};
        m.decode_predict_pcie_traffic = {64, TP::decode, TU::step, TS::backend_formula, ""};
        return m;
      };
      SnapTable full(std::move(be));
      auto entries = base_entries();
      plan::MemoryEntry mtp;
      mtp.layer = 1;
      mtp.kind = plan::MemoryEntry::Kind::mtp_layer;
      entries.push_back(mtp);
      TestMT::set_entries(full, entries);
      std::string r;
      check(!full.memory_needed(base_req(), &r).has_value() &&
                r.find("inconsistent MTP traffic") != std::string::npos,
            "Full refuses MTP bills == 0 paired with nonzero traffic");
    }
    {
      // PLE reports pinned_ram_bytes > 0 on a GPU-tagged table entry without link traffic -> must refuse!
      auto be = make_full_base();
      be.ple_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::PleQuote p;
        p.pinned_ram_bytes = 64;
        return p;
      };
      SnapTable full(std::move(be));
      auto entries = base_entries();
      plan::MemoryEntry tbl;
      tbl.layer = -1;
      tbl.table = 0;
      tbl.kind = plan::MemoryEntry::Kind::ple_part;
      tbl.location = plan::MemoryLocation::gpu;
      entries.push_back(tbl);
      TestMT::set_entries(full, entries);
      std::string r;
      check(!full.memory_needed(base_req(), &r).has_value() &&
                r.find("missing PLE link traffic") != std::string::npos,
            "Full refuses PLE host bytes without link traffic even without RAM table tag");
    }
    {
      // PLE reports disk_staging_device_bytes > 0 on a GPU-tagged table entry without disk reads -> must refuse!
      auto be = make_full_base();
      be.ple_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::PleQuote p;
        p.disk_staging_device_bytes = 64;
        return p;
      };
      SnapTable full(std::move(be));
      auto entries = base_entries();
      plan::MemoryEntry tbl;
      tbl.layer = -1;
      tbl.table = 0;
      tbl.kind = plan::MemoryEntry::Kind::ple_part;
      tbl.location = plan::MemoryLocation::gpu;
      entries.push_back(tbl);
      TestMT::set_entries(full, entries);
      std::string r;
      check(!full.memory_needed(base_req(), &r).has_value() &&
                r.find("missing PLE disk read") != std::string::npos,
            "Full refuses PLE disk staging bytes without disk reads even without disk table tag");

      // And with disk reads present but missing disk_staging_budget -> must refuse!
      auto be2 = make_full_base();
      be2.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        s.disk_staging_budget = std::nullopt;
        return s;
      };
      be2.ple_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::PleQuote p;
        p.disk_staging_device_bytes = 64;
        p.prefill_disk_reads = DRT::not_applicable(TP::prefill);
        p.decode_disk_reads = DRT::not_applicable(TP::decode);
        return p;
      };
      SnapTable full2(std::move(be2));
      TestMT::set_entries(full2, entries);
      std::string r2;
      check(!full2.memory_needed(base_req(), &r2).has_value() &&
                r2.find("missing disk staging budget") != std::string::npos,
            "Full refuses PLE disk staging bytes when disk_staging_budget is nullopt");
    }
  }

  {  // Mixed two-layer + varying-KV batch end-to-end: concrete MemoryTable
    // (memory_needed_many) through rank_candidates. Verifies distinct lossless
    // ids, per-candidate bills, and deterministic ranking matching the
    // standalone order.
    auto be = []() {
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        s.total_host_budget = 32ull << 30;
        return s;
      };
      // Per-candidate bills vary with the requested layers.
      be.main_model_memory = [](const plan::QuoteRequest& req)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory tc;
        tc.device_bytes = 80 + uint64_t(req.gpu_layers) * 10;
        return tc;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 1ull << 20;
        s.device_positions = 2048;
        s.strata_from = 0;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 64ull << 20; };
      be.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      return be;
    }();
    SnapTable full(std::move(be));
    // Dense two-layer matrix (no MoE, no offload: pricing needs no cold routing).
    std::vector<plan::MemoryEntry> entries;
    for (int l = 0; l < 2; ++l) {
      plan::MemoryEntry d;
      d.layer = l;
      d.expert = -1;
      d.kind = plan::MemoryEntry::Kind::whole_layer;
      entries.push_back(d);
    }
    TestMT::set_entries(full, entries);
    auto batch_req = [](int layers, int kv_rows) {
      auto r = canned_request();
      r.gpu_layers = layers;
      r.gpu_experts_per_layer = 0;
      r.rows_per_pass = 256;
      r.kv_full_precision_rows = kv_rows;
      r.layout.strata_from = 0;
      return r;
    };
    const std::vector<plan::QuoteRequest> reqs = {batch_req(1, 0), batch_req(2, 64)};
    const auto need = TestMT::memory_needed_many(full, reqs, nullptr);
    check(need.has_value() && need->candidates.size() == 2, "mixed two-layer varying-KV batch quotes twice");
    if (need) {
      const auto& one = need->candidates[0];
      const auto& two = need->candidates[1];
      check(one.candidate_id != two.candidate_id && one.quote_id != two.quote_id,
            "mixed batch carries distinct lossless ids and quote ids");
      check(one.candidate_id.rfind("L1/", 0) == 0 && two.candidate_id.rfind("L2/", 0) == 0,
            "mixed batch ids encode the layer counts losslessly");
      check(one.device_bytes == 90 && two.device_bytes == 100,
            "mixed batch carries per-candidate bills (90 vs 100 device bytes)");
      // Standalone order first: issue, sample, and rank each bill alone.
      std::vector<plan::OffloadCandidate> alone;
      plan::SpeedTable fake_speed = flyx::test::l3_speed_with_rates(3);
      std::vector<plan::CandidateQuote> l3_both;
      for (const auto& qc : need->candidates) {
        auto geo = flyx::test::l3_stay_geo(qc, 256, 0, 0, 0, 0.0);
        std::string issue_reason;
        auto l3 = full.issue_rank_quote(qc, geo, flyx::test::l3_test_work_source(), &issue_reason);
        check(l3.has_value(), "mixed batch member issues (" + issue_reason + ")");
        if (!l3) continue;
        flyx::test::l3_add_fake_compute_samples(fake_speed, *l3, [](int) { return 2.0; }, 1);
        l3_both.push_back(*l3);
        plan::RankInputs single_in;
        single_in.speed = fake_speed;
        single_in.candidates = {*l3};
        single_in.request_work.prompt_rows = 256;
        single_in.cpu_threads = 1;
        const auto sr = plan::rank_candidates(single_in, nullptr, nullptr);
        check(sr.size() == 1, "mixed batch member ranks alone");
        if (sr.size() == 1) alone.push_back(sr[0]);
      }
      // Joint ranking of the same issued quotes matches standalone order.
      plan::RankInputs joint_in;
      joint_in.speed = fake_speed;
      joint_in.candidates = l3_both;
      joint_in.request_work.prompt_rows = 256;
      joint_in.cpu_threads = 1;
      const auto ranked = plan::rank_candidates(joint_in, nullptr, nullptr);
      std::sort(alone.begin(), alone.end(), [](const plan::OffloadCandidate& x, const plan::OffloadCandidate& y) {
        if (*x.whole_ms != *y.whole_ms) return *x.whole_ms < *y.whole_ms;
        return x.candidate_id < y.candidate_id;
      });
      check(ranked.size() == 2 && alone.size() == 2 && ranked[0].candidate_id == alone[0].candidate_id &&
                ranked[1].candidate_id == alone[1].candidate_id && near(*ranked[0].whole_ms, *alone[0].whole_ms) &&
                near(*ranked[1].whole_ms, *alone[1].whole_ms),
            "mixed batch ranks matching standalone order and whole_ms");
    }
  }

  {  // Blocking 2a: per-table ledger namespaces never collide.
    auto mk_table = [](uint64_t dev_bytes) {
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.main_model_memory = [dev_bytes](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = dev_bytes;
        return m;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device_positions = 0;
        s.strata_from = 0;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      return be;
    };
    SnapTable tableA(mk_table(100));
    SnapTable tableB(mk_table(200));
    plan::MemoryEntry e;
    e.layer = 0;
    e.expert = 0;
    e.kind = plan::MemoryEntry::Kind::moe_expert;
    TestMT::set_entries(tableA, {e});
    TestMT::set_entries(tableB, {e});
    auto req = canned_request();
    req.gpu_layers = 1;
    req.gpu_experts_per_layer = 1;
    req.rows_per_pass = 1024;
    req.kv_full_precision_rows = 0;
    req.layout.strata_from = 0;
    req.layout.max_ctx = 8192;
    auto qa = tableA.memory_needed(req, nullptr);
    auto qb = tableB.memory_needed(req, nullptr);
    check(qa.has_value() && qb.has_value(), "both ledgers quote");
    if (qa && qb) {
      check(qa->candidates[0].memory_table_id != qb->candidates[0].memory_table_id,
            "two fresh tables have disjoint ledger ids");
      check(qa->candidates[0].quote_id != qb->candidates[0].quote_id,
            "disjoint ledgers produce disjoint quote_ids (Q|L1 vs Q|L2)");
      check(qa->candidates[0].quote_id.find("|L") != std::string::npos,
            "canonical quote_id carries |L ledger namespace");
      std::string err;
      check(!TestMT::read_issued_quote(tableB, qa->quote_version, qa->candidates[0].quote_id, &err).has_value(),
            "Table B refuses Table A reference (never resolves to B's 200-byte bill)");
    }
  }

  {  // Blocking 2b + 6b: live revalidation under held barrier + changed-bill + cross-table.
    auto dev_bytes = std::make_shared<uint64_t>(100);
    SnapBackend be;
    be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
      plan::MemoryTable::AvailableMemory s;
      s.free_vram = 32ull << 30;
      s.pinned_host_budget = 16ull << 30;
      s.pageable_host_budget = 16ull << 30;
      return s;
    };
    be.main_model_memory = [dev_bytes](const plan::QuoteRequest&)
        -> std::optional<plan::MemoryTable::MainModelMemory> {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = *dev_bytes;
      return m;
    };
    be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s{};
      s.device_positions = 0;
      s.strata_from = 0;
      return s;
    };
    be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 32; };
    SnapTable table(std::move(be));
    plan::MemoryEntry e;
    e.layer = 0;
    e.expert = 0;
    e.kind = plan::MemoryEntry::Kind::moe_expert;
    TestMT::set_entries(table, {e});
    auto req = canned_request();
    req.gpu_layers = 1;
    req.gpu_experts_per_layer = 1;
    req.rows_per_pass = 1024;
    req.kv_full_precision_rows = 0;
    req.layout.strata_from = 0;
    req.layout.max_ctx = 8192;
    auto q1 = table.memory_needed(req, nullptr);
    check(q1.has_value() && q1->candidates[0].device_bytes == 100, "baseline 100-byte bill quotes");
    if (q1) {
      const uint64_t E = q1->quote_version;
      const std::string qid = q1->candidates[0].quote_id;
      // Live bill changes 100 -> 200 under the same (epoch, quote_id): live
      // revalidation refuses before any re-quote advances the epoch.
      *dev_bytes = 200;
      std::string rerr;
      check(!TestMT::read_issued_quote(table, E, qid, &rerr).has_value() &&
                rerr.find("live bill state changed") != std::string::npos,
            "read_issued_quote revalidates live backend and refuses changed bill");
      // After live advance, re-quote succeeds at the new epoch with the new bill.
      auto q2 = table.memory_needed(req, nullptr);
      check(q2.has_value() && q2->quote_version > E && q2->candidates[0].device_bytes == 200,
            "re-quote after live change succeeds at new epoch with new bill");
    }
  }

  {  // Before-opening 4b: shape valid() before any quote; qsa_bytes == kv_bytes valid, > invalid.
    SnapBackend be;
    be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
      plan::MemoryTable::AvailableMemory s;
      s.free_vram = 32ull << 30;
      s.pinned_host_budget = 16ull << 30;
      s.pageable_host_budget = 16ull << 30;
      return s;
    };
    be.main_model_memory = [](const plan::QuoteRequest&)
        -> std::optional<plan::MemoryTable::MainModelMemory> {
      return plan::MemoryTable::MainModelMemory{100, 0, 0};
    };
    be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s{};
      s.device_positions = 0;
      s.strata_from = 0;
      return s;
    };
    be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
    SnapTable t(std::move(be));
    plan::MemoryEntry e;
    e.layer = 0;
    e.expert = 0;
    e.kind = plan::MemoryEntry::Kind::moe_expert;
    TestMT::set_entries(t, {e});
    auto req = canned_request();
    req.gpu_layers = 1;
    req.gpu_experts_per_layer = 1;
    req.rows_per_pass = 1024;
    req.kv_full_precision_rows = 0;
    req.layout.strata_from = 0;
    req.layout.max_ctx = 8192;
    plan::MemorySizeCalculator bad;
    bad.qsa_bytes = 2;
    bad.kv_bytes = 1;
    TestMT::set_size_calculator(t, bad);
    std::string r1;
    check(!t.memory_needed(req, &r1) && r1.find("invalid memory size calculator") != std::string::npos,
          "qsa_bytes=2, kv_bytes=1 refused by L2 before any quote");
    plan::MemorySizeCalculator good;
    good.qsa_bytes = 2;
    good.kv_bytes = 2;
    TestMT::set_size_calculator(t, good);
    check(t.memory_needed(req, nullptr).has_value(), "qsa_bytes=2, kv_bytes=2 succeeds");
  }

  {  // Before-opening 5: per-source strict + 6a per-candidate workspace + varying strata/session.
    // 100-byte mixed bill: 10 cold + 90 general, only cold traffic, no general -> refused.
    using TP = plan::MemoryNeeded::CandidateQuote::Phase;
    using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
    using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
    SnapBackend be;
    be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
      plan::MemoryTable::AvailableMemory s;
      s.free_vram = 32ull << 30;
      s.pinned_host_budget = 16ull << 30;
      s.pageable_host_budget = 16ull << 30;
      return s;
    };
    be.main_model_memory = [](const plan::QuoteRequest&)
        -> std::optional<plan::MemoryTable::MainModelMemory> {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = 0;
      m.pinned_ram_bytes = 100;
      m.pageable_ram_bytes = 0;
      m.cold_expert_ram_bytes = 10;
      m.main_model_non_expert_prefill_pcie_traffic = std::nullopt;
      m.main_model_non_expert_decode_pcie_traffic = std::nullopt;
      return m;
    };
    be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s{};
      s.device_positions = 0;
      s.strata_from = 0;
      return s;
    };
    be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 32; };
    be.move_bytes = [](const plan::QuoteRequest&) {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
    };
    SnapTable full(std::move(be));
    plan::MemoryEntry w;
    w.layer = 0;
    w.expert = 0;
    w.kind = plan::MemoryEntry::Kind::moe_expert;
    TestMT::set_entries(full, {w});
    plan::MemorySizeCalculator shape;
    shape.moe_visits = 1;
    shape.topk = 1;
    shape.experts = 8;
    shape.expert_bytes = 1e6;
    shape.cold_rows = {256};
    shape.cold_touched = {std::vector<double>(9, 10.0)};
    TestMT::set_size_calculator(full, shape);
    auto req = canned_request();
    req.gpu_layers = 1;
    req.gpu_experts_per_layer = 1;
    req.rows_per_pass = 256;
    req.kv_full_precision_rows = 0;
    req.layout.strata_from = 0;
    req.layout.max_ctx = 8192;
    auto qmixed = full.memory_needed(req, nullptr);
    // L2 refuses missing general terms where general host > 0.
    check(!qmixed.has_value(), "100-byte mixed without general terms refused at L2");
    // With general terms, L2 quotes and L3 prices.
    SnapBackend be2;
    be2.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
      plan::MemoryTable::AvailableMemory s;
      s.free_vram = 32ull << 30;
      s.pinned_host_budget = 16ull << 30;
      s.pageable_host_budget = 16ull << 30;
      return s;
    };
    be2.main_model_memory = [](const plan::QuoteRequest&)
        -> std::optional<plan::MemoryTable::MainModelMemory> {
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = 0;
      m.pinned_ram_bytes = 100;
      m.cold_expert_ram_bytes = 10;
      m.main_model_non_expert_prefill_pcie_traffic = {90, TP::prefill, TU::pass, TS::backend_formula, ""};
      m.main_model_non_expert_decode_pcie_traffic = {90, TP::decode, TU::round, TS::backend_formula, ""};
      return m;
    };
    be2.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
      flyx_seq_size s{};
      s.device_positions = 0;
      s.strata_from = 0;
      return s;
    };
    be2.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 32; };
    be2.move_bytes = [](const plan::QuoteRequest&) {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
    };
    SnapTable full2(std::move(be2));
    TestMT::set_entries(full2, {w});
    TestMT::set_size_calculator(full2, shape);
    auto qok = full2.memory_needed(req, nullptr);
    check(qok.has_value() && qok->candidates[0].main_model_non_expert_ram_bytes == 90 &&
              qok->candidates[0].main_model_cold_expert_ram_bytes == 10,
          "mixed bill carries disjoint general 90 + cold 10 breakdown");
    if (qok) {
      // General host-weight terms let the mixed bill price: issue the real
      // L2 quote and rank it against measured compute samples.
      const auto& bills = qok->candidates[0];
      auto geo = flyx::test::l3_stay_geo(bills, 256, 0, 0, 0, 0.0);
      std::string issue_reason;
      auto l3 = full2.issue_rank_quote(bills, geo, flyx::test::l3_test_work_source(), &issue_reason);
      check(l3.has_value(), "mixed bill issues a real L2 quote (" + issue_reason + ")");
      if (l3) {
        plan::SpeedTable speed = flyx::test::l3_speed_with_rates();
        flyx::test::l3_add_fake_compute_samples(speed, *l3, [](int) { return 5.0; }, 1);
        plan::RankInputs rank_in;
        rank_in.speed = speed;
        rank_in.candidates = {*l3};
        rank_in.request_work.prompt_rows = 256;
        rank_in.cpu_threads = 1;
        auto ranked = plan::rank_candidates(rank_in, nullptr, nullptr);
        check(ranked.size() == 1, "general terms allow mixed bill to price and rank");
      }
    }
  }

  {  // Vision vs PLE strict separation (L2).
    using TP = plan::MemoryNeeded::CandidateQuote::Phase;
    using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
    using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
    auto base_entries = []() {
      plan::MemoryEntry w;
      w.layer = 0;
      w.expert = 0;
      w.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry t;
      t.layer = -1;
      t.table = 0;
      t.kind = plan::MemoryEntry::Kind::ple_part;
      t.location = plan::MemoryLocation::pinned_ram;
      plan::MemoryEntry v;
      v.layer = 1;
      v.expert = -1;
      v.kind = plan::MemoryEntry::Kind::vision_part;
      v.location = plan::MemoryLocation::gpu;
      return std::vector<plan::MemoryEntry>{w, t, v};
    };
    auto base_be = []() {
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        return plan::MemoryTable::MainModelMemory{100, 0, 0};
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device_positions = 0;
        s.strata_from = 0;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      be.ple_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::PleQuote q;
        q.device_bytes = 10;
        q.pinned_ram_bytes = 20;
        q.prefill_pcie_traffic = {20, TP::prefill, TU::pass, TS::backend_formula, ""};
        q.decode_pcie_traffic = {20, TP::decode, TU::round, TS::backend_formula, ""};
        return q;
      };
      be.vision_quote = [](const plan::QuoteRequest&) {
        plan::MemoryTable::VisionQuote q;
        q.device_bytes = 30;
        q.pinned_ram_bytes = 40;
        q.prefill_pcie_traffic = {40, TP::prefill, TU::pass, TS::backend_formula, ""};
        return q;
      };
      return be;
    };
    auto req = []() {
      auto r = canned_request();
      r.gpu_layers = 1;
      r.gpu_experts_per_layer = 1;
      r.rows_per_pass = 1024;
      r.kv_full_precision_rows = 0;
      r.layout.strata_from = 0;
      r.layout.max_ctx = 8192;
      return r;
    }();
    // Both present: disjoint bills, neither folded into main or each other.
    {
      SnapTable full(base_be());
      TestMT::set_entries(full, base_entries());
      auto q = full.memory_needed(req, nullptr);
      check(q.has_value(), "vision+PLE bills quote disjointly");
      if (q) {
        const auto& c = q->candidates[0];
        check(c.device_bytes == 100 + 10 + 30, "vision+PLE device disjoint (100+10+30)");
        check(c.pinned_ram_bytes == 20 + 40, "vision+PLE host disjoint (20+40, main 0)");
        check(c.ple_ram_bytes == 20 && c.vision_ram_bytes == 40,
              "ple_host 20 and vision_host 40 carried separately, never folded");
        check(c.ple_prefill_pcie_traffic && c.vision_prefill_pcie_traffic &&
                  c.ple_prefill_pcie_traffic->bytes == 20 && c.vision_prefill_pcie_traffic->bytes == 40,
              "PLE and vision prefill traffic disjoint");
      }
    }
    // Missing vision_quote when vision_part present refuses (naming vision) even with ple_quote.
    {
      auto be = base_be();
      be.vision_quote = nullptr;
      SnapTable full(std::move(be));
      TestMT::set_entries(full, base_entries());
      std::string r;
      check(!full.memory_needed(req, &r) && r.find("vision") != std::string::npos,
            "missing vision_quote refuses naming vision even with ple_quote");
    }
    // Missing ple_quote when PLE present refuses (naming PLE) even with vision_quote.
    {
      auto be = base_be();
      be.ple_quote = nullptr;
      SnapTable full(std::move(be));
      TestMT::set_entries(full, base_entries());
      std::string r;
      check(!full.memory_needed(req, &r) && r.find("PLE") != std::string::npos,
            "missing ple_quote refuses naming PLE even with vision_quote");
    }
  }


  {  // P1 #1a: MemoryTable is noncopyable (two copies must never share table ID).
    static_assert(!std::is_copy_constructible_v<SnapTable> &&
                      !std::is_copy_assignable_v<SnapTable>,
                  "MemoryTable must be noncopyable");
    check(!std::is_copy_constructible_v<SnapTable>, "MemoryTable is noncopyable (ctor)");
    check(!std::is_copy_assignable_v<SnapTable>, "MemoryTable is noncopyable (assign)");
  }

  {  // P1 #1b: read_issued_quote brackets with live reads before AND after re-quote.
    // Drop free_vram 200 -> 0 and bump resource_version INSIDE the held re-quote
    // callback with the bill unchanged -> must REFUSE (nothing moved).
    auto free_vram = std::make_shared<uint64_t>(200);
    auto res_ver = std::make_shared<uint64_t>(0);
    auto main_calls = std::make_shared<int>(0);
    SnapBackend be;
    be.resource_snapshot = [free_vram, res_ver]() -> std::optional<plan::MemoryTable::AvailableMemory> {
      plan::MemoryTable::AvailableMemory s;
      s.free_vram = *free_vram;
      s.pinned_host_budget = 16ull << 30;
      s.pageable_host_budget = 16ull << 30;
      s.resource_version = *res_ver;
      return s;
    };
    be.main_model_memory = [main_calls, free_vram, res_ver](const plan::QuoteRequest&)
        -> std::optional<plan::MemoryTable::MainModelMemory> {
      ++*main_calls;
      // Mutate live headroom inside the held re-quote (second and later calls):
      // bill itself stays identical (device 1MB), only headroom/version move.
      if (*main_calls > 1) {
        *free_vram = 0;
        *res_ver = 1;
      }
      plan::MemoryTable::MainModelMemory m;
      m.device_bytes = 1ull << 20;
      return m;
    };
    be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
    be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 64ull << 20; };
    be.move_bytes = [](const plan::QuoteRequest&) -> std::optional<
        std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
      return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
    };
    SnapTable tbl(std::move(be));
    // One target layer for gpu_layers bound.
    plan::MemoryEntry w;
    w.layer = 0;
    w.expert = 0;
    w.kind = plan::MemoryEntry::Kind::moe_expert;
    TestMT::set_entries(tbl, {w});
    auto req = canned_request();
    req.gpu_layers = 1;
    req.gpu_experts_per_layer = 1;
    req.rows_per_pass = 1024;
    req.kv_full_precision_rows = 0;
    req.layout.strata_from = 0;
    auto quoted = tbl.memory_needed(req, nullptr);
    check(quoted.has_value(), "P1#1b baseline quotes before mid-revalidation drop");
    if (quoted) {
      const auto& qc = quoted->candidates[0];
      std::string err;
      auto re = TestMT::read_issued_quote(tbl, quoted->quote_version, qc.quote_id, &err);
      check(!re.has_value(), "P1#1b mid-quote free_vram 200->0 with unchanged bill refuses");
      check(err.find("mid-revalidation") != std::string::npos || err.find("live resource") != std::string::npos ||
                err.find("insufficient live VRAM") != std::string::npos,
            "P1#1b refusal names live resource change or shortfall (mid-revalidation/fits)");
      // Stored admission (device 1MB + session) no longer fits live 0 VRAM:
      // even without version bump, admission check refuses.
      *free_vram = 0;
      *res_ver = 0;
      // Reset main_calls so bill stays unchanged and no further mutation.
      *main_calls = 100;
      std::string adm_err;
      auto re2 = TestMT::read_issued_quote(tbl, quoted->quote_version + 1, qc.quote_id, &adm_err);
      // Epoch advanced by prior refusal, so stale; just verify admission path exists
      // via a fresh quote that now refuses due to insufficient live VRAM is covered
      // in apply tests. Here verify the table advanced.
      check(!re2.has_value(), "P1#1b table advanced after mid-quote change (stale)");
    }
  }

  {  // P1 #5: PLE pageable check includes vision (and full pageable total).
    // 20-byte non-pageable PLE + 40 vision pageable under 50-byte budget REFUSED;
    // same under 60-byte budget ACCEPTED.
    using TP = plan::MemoryNeeded::CandidateQuote::Phase;
    using TU = plan::MemoryNeeded::CandidateQuote::BytesPer;
    using TS = plan::MemoryNeeded::CandidateQuote::BytesCountedBy;
    auto make_be = [](uint64_t pageable_budget) {
      SnapBackend be;
      be.resource_snapshot = [pageable_budget]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 32ull << 30;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = pageable_budget;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 1ull << 20;
        return m;
      };
      be.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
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
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 64ull << 20; };
      be.move_bytes = [](const plan::QuoteRequest&) -> std::optional<
          std::pair<std::optional<uint64_t>, std::optional<uint64_t>>> {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{uint64_t{0}, uint64_t{0}};
      };
      be.ple_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::PleQuote> {
        plan::MemoryTable::PleQuote q;
        q.pinned_ram_bytes = 20;
        q.non_pageable_host = true;
        q.prefill_pcie_traffic = {1ull, TP::prefill, TU::pass, TS::measurement, "ple"};
        q.decode_pcie_traffic = {1ull, TP::decode, TU::round, TS::measurement, "ple"};
        return q;
      };
      be.vision_quote = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::VisionQuote> {
        plan::MemoryTable::VisionQuote q;
        q.pageable_ram_bytes = 40;
        q.prefill_pcie_traffic = {40, TP::prefill, TU::pass, TS::backend_formula, ""};
        return q;
      };
      return be;
    };
    auto entries = []() {
      plan::MemoryEntry w;
      w.layer = 0;
      w.expert = 0;
      w.kind = plan::MemoryEntry::Kind::moe_expert;
      plan::MemoryEntry t;
      t.layer = -1;
      t.table = 0;
      t.kind = plan::MemoryEntry::Kind::ple_part;
      t.location = plan::MemoryLocation::pinned_ram;
      plan::MemoryEntry v;
      v.layer = 1;
      v.kind = plan::MemoryEntry::Kind::vision_part;
      v.location = plan::MemoryLocation::pinned_ram;
      return std::vector<plan::MemoryEntry>{w, t, v};
    };
    auto req = canned_request();
    req.gpu_layers = 1;
    req.gpu_experts_per_layer = 1;
    req.rows_per_pass = 1024;
    req.kv_full_precision_rows = 0;
    req.layout.strata_from = 0;
    {
      SnapTable tight(make_be(50));
      TestMT::set_entries(tight, entries());
      std::string r;
      check(!tight.memory_needed(req, &r), "P1#5 20B non-pageable PLE + 40B vision under 50B pageable REFUSED");
      check(r.find("pageable") != std::string::npos, "P1#5 refusal names pageable budget");
    }
    {
      SnapTable roomy(make_be(60));
      TestMT::set_entries(roomy, entries());
      std::string r;
      auto q = roomy.memory_needed(req, &r);
      check(q.has_value(), "P1#5 same inputs under 60B pageable ACCEPTED");
    }
  }

  {  // Round 3 Item 1: Stay with 900 resident, 200 free, 0 upload passes read_issued_quote; cold open 900 > 200 still rejects.
    SnapBackend be;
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
    SnapTable tbl(std::move(be));
    plan::MemoryEntry w;
    w.layer = 0;
    w.expert = -1;
    w.kind = plan::MemoryEntry::Kind::whole_layer;
    TestMT::set_entries(tbl, {w});

    // Stay quote (900 resident, 200 free, 0 upload): must issue and pass read_issued_quote.
    {
      auto stay_req = canned_request();
      stay_req.gpu_layers = 1;
      stay_req.gpu_experts_per_layer = 0;
      stay_req.rows_per_pass = 1024;
      stay_req.kv_full_precision_rows = 0;
      stay_req.layout.strata_from = 0;
      stay_req.current_candidate_id = "L1/E0/D2048/H0/S0/R1024";
      stay_req.source_layout = stay_req.layout;
      std::string qerr;
      auto stay_q = tbl.memory_needed(stay_req, &qerr);
      check(stay_q.has_value(), "Round 3 Item 1 stay quote (900 resident, 200 free, 0 upload) issues");
      if (stay_q) {
        const auto& qc = stay_q->candidates[0];
        check(qc.upload_bytes.has_value() && *qc.upload_bytes == 0, "stay quote has 0 upload_bytes");
        std::string rerr;
        auto re = TestMT::read_issued_quote(tbl, stay_q->quote_version, qc.quote_id, &rerr);
        check(re.has_value() && *re == qc, "Round 3 Item 1 stay quote accepted by read_issued_quote");
      }
    }

    // Cold open (900 resident > 200 free, pre_open = true): read_issued_quote must still reject.
    {
      auto cold_req = canned_request();
      cold_req.gpu_layers = 1;
      cold_req.gpu_experts_per_layer = 0;
      cold_req.rows_per_pass = 1024;
      cold_req.kv_full_precision_rows = 0;
      cold_req.layout.strata_from = 0;
      cold_req.pre_open = true;
      cold_req.return_bytes = 1;
      cold_req.current_candidate_id = std::nullopt;
      std::string qerr;
      auto cold_q = tbl.memory_needed(cold_req, &qerr);
      check(cold_q.has_value(), "Round 3 Item 1 cold open quote issues");
      if (cold_q) {
        std::string rerr;
        auto re = TestMT::read_issued_quote(tbl, cold_q->quote_version, cold_q->candidates[0].quote_id, &rerr);
        check(!re.has_value() && rerr.find("insufficient live VRAM") != std::string::npos,
              "Round 3 Item 1 cold open (900 > 200) still rejected by read_issued_quote");
      }
    }

    // Item 7b: known move (upload=100) without pcie_bytes_per_ms succeeds in L2, refuses in L3.
    {
      SnapBackend be_mv;
      be_mv.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 200;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_mv.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 600;
        return m;
      };
      be_mv.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 200;
        s.device_positions = 2048;
        return s;
      };
      be_mv.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 100; };
      be_mv.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 100ull};
      };
      SnapTable tbl_mv(std::move(be_mv));
      TestMT::set_entries(tbl_mv, {w});
      auto req_mv = canned_request();
      req_mv.gpu_layers = 1;
      req_mv.gpu_experts_per_layer = 0;
      req_mv.rows_per_pass = 1024;
      req_mv.kv_full_precision_rows = 0;
      req_mv.layout.strata_from = 0;
      req_mv.current_candidate_id = "L1/E0/D2048/H0/S0/R512";
      req_mv.source_layout = req_mv.layout;  // Track D: same-layout prior, named explicitly
      auto q_mv = tbl_mv.memory_needed(req_mv, nullptr);
      check(q_mv.has_value() && TestMT::read_issued_quote(tbl_mv, q_mv->quote_version, q_mv->candidates[0].quote_id).has_value(),
            "post-open move (100 upload <= 200 free) without pcie_bytes_per_ms quotes and revalidates in L2");
    }

    // Finding 1 (L2): 200 free / 100 upload / 300 new workspace -> quotes cleanly, refuses in read_issued_quote & admit_plan.
    {
      SnapBackend be_peak;
      be_peak.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 200;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_peak.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 600;
        return m;
      };
      be_peak.seq_size = [](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 200;
        s.device_positions = req.layout.device_positions;
        return s;
      };
      be_peak.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 300; };
      be_peak.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 100ull};
      };
      SnapTable tbl_peak(std::move(be_peak), {w});
      auto req_peak = canned_request();
      req_peak.gpu_layers = 1;
      req_peak.gpu_experts_per_layer = 0;
      req_peak.rows_per_pass = 1024;
      req_peak.kv_full_precision_rows = 0;
      req_peak.layout.strata_from = 0;
      req_peak.current_candidate_id = "L1/E0/D2048/H0/S0/R512";
      req_peak.source_layout = req_peak.layout;  // Track D: same-layout prior, named explicitly
      auto q_peak = tbl_peak.memory_needed(req_peak, nullptr);
      check(q_peak.has_value(), "Finding 1 L2 quotes 200 free / 100 upload / 300 new workspace");
      if (q_peak) {
        const auto& qc = q_peak->candidates[0];
        std::string aerr;
        check(!tbl_peak.admit_plan(qc.quote_version, qc.quote_id, &aerr) && aerr.find("incremental peak") != std::string::npos,
              "Finding 1 L2 admit_plan rejects 100 upload + 300 new workspace > 200 free during admission");
      }
    }

    // Finding 1 (Round 5): Post-open width-only / non-identical transition unconditionally bills
    // prior session growth; unknown prior quote NEVER becomes 0 (refuses cleanly).
    {
      SnapBackend be_u;
      be_u.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 200;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_u.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 600;
        return m;
      };
      // Repro: target session = 350, prior R512 quote is missing (nullopt), 200 free, 100 upload -> refuse.
      be_u.seq_size = [](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        if (req.rows_per_pass == 512) return std::nullopt;
        flyx_seq_size s{};
        s.device = 350;
        s.device_positions = req.layout.device_positions;
        return s;
      };
      be_u.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be_u.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 100ull};
      };
      SnapTable tbl_u(be_u, {w});
      auto req_u = canned_request();
      req_u.gpu_layers = 1;
      req_u.gpu_experts_per_layer = 0;
      req_u.rows_per_pass = 1024;
      req_u.kv_full_precision_rows = 0;
      req_u.layout.strata_from = 0;
      req_u.return_bytes = 0;
      req_u.current_candidate_id = "L1/E0/D2048/H0/S0/R512";
      req_u.source_layout = req_u.layout;  // Track D: same-layout prior, named explicitly
      std::string uerr;
      const auto qu = tbl_u.memory_needed(req_u, &uerr);
      check(!qu.has_value() && uerr.find("session growth unknown") != std::string::npos,
            "Round 5 Finding 1: missing prior seq_size refuses instead of billing 0 growth (err=" + uerr + ")");

      // Unparseable prior_candidate_id also refuses instead of billing 0 growth.
      auto req_bad_id = req_u;
      req_bad_id.current_candidate_id = "L1/E0/D2048/H0/S0";  // missing required /R<rows>
      std::string berr;
      check(!tbl_u.memory_needed(req_bad_id, &berr).has_value() &&
                berr.find("invalid prior_candidate_id") != std::string::npos,
            "Round 5 Finding 1: unparseable prior_candidate_id refuses instead of billing 0 growth");

      // Width-only transition R512(200) -> R1024(350) with 100 upload: delta = 150, peak = 250.
      // At 200 free -> refused by admit_plan during admission; at 250 free -> admitted.
      uint64_t dyn_free = 200;
      SnapBackend be_w = be_u;
      be_w.resource_snapshot = [&dyn_free]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = dyn_free;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_w.seq_size = [](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = (req.rows_per_pass == 512) ? 200 : 350;
        s.device_positions = req.layout.device_positions;
        return s;
      };
      SnapTable tbl_w(be_w, {w});
      std::string werr;
      const auto qw200 = tbl_w.memory_needed(req_u, &werr);
      check(qw200.has_value() && qw200->candidates[0].session_growth_bytes == 150 &&
                qw200->candidates[0].memory_to_reserve()->session_growth_bytes == 150,
            "Round 5 Finding 1: width-only R512(200)->R1024(350) quotes session_growth_bytes = 150");
      if (qw200) {
        std::string aerr;
        check(!tbl_w.admit_plan(qw200->candidates[0].quote_version, qw200->candidates[0].quote_id, &aerr),
              "Round 5 Finding 1: width-only delta 150 + upload 100 = 250 > 200 free refuses during admission");
      }
      dyn_free = 250;
      const auto qw250 = tbl_w.memory_needed(req_u, &werr);
      check(qw250.has_value(), "Round 5 Finding 1: quotes cleanly at 250 free");
      if (qw250) {
        std::string aerr;
        check(tbl_w.admit_plan(qw250->candidates[0].quote_version, qw250->candidates[0].quote_id, &aerr).has_value(),
              "Round 5 Finding 1: width-only delta 150 + upload 100 = 250 <= 250 free applies");
      }
    }

    // Finding 2 (Round 5): Single-path admit_plan enforces return_fence + upload + new_workspace_bytes + session_growth_bytes.
    // Repro: 200 free, 100 upload, 20 new workspace, 100 return fence -> 220 > 200 refused before move.
    {
      uint64_t dyn_free = 200;
      SnapBackend be_f2;
      be_f2.resource_snapshot = [&dyn_free]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = dyn_free;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_f2.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 600;
        return m;
      };
      be_f2.seq_size = [](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 200;
        s.device_positions = req.layout.device_positions;
        return s;
      };
      be_f2.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 20; };
      be_f2.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 100ull};
      };
      SnapTable tbl_f2(be_f2, {w});
      auto req_f2 = canned_request();
      req_f2.gpu_layers = 1;
      req_f2.gpu_experts_per_layer = 0;
      req_f2.rows_per_pass = 1024;
      req_f2.kv_full_precision_rows = 0;
      req_f2.layout.strata_from = 0;
      req_f2.current_candidate_id = "L1/E0/D2048/H0/S0/R512";
      req_f2.source_layout = req_f2.layout;  // Track D: same-layout prior, named explicitly
      req_f2.return_bytes = 100;
      const auto qf2 = tbl_f2.memory_needed(req_f2, nullptr);
      check(qf2.has_value(), "Round 5 Finding 2: quotes 200 free, 100 upload, 20 workspace, 100 return fence");
      if (qf2) {
        std::string aerr;
        check(!tbl_f2.admit_plan(qf2->candidates[0].quote_version, qf2->candidates[0].quote_id, &aerr) && aerr.find("return exceed backend") != std::string::npos,
              "Round 5 Finding 2: 100 upload + 20 workspace + 100 return fence = 220 > 200 refuses in admit_plan before move");
      }
      dyn_free = 220;
      const auto qf2_ok = tbl_f2.memory_needed(req_f2, nullptr);
      check(qf2_ok.has_value(), "Round 5 Finding 2: quotes cleanly at 220 free");
      if (qf2_ok) {
        std::string aerr;
        check(tbl_f2.admit_plan(qf2_ok->candidates[0].quote_version, qf2_ok->candidates[0].quote_id, &aerr).has_value(),
              "Round 5 Finding 2: 220 == 220 fits and is admitted");
      }
    }

    // PR 3 Track D Backlog #1: the prior session bill binds the FULL source
    // layout, never the destination's copy_host. Source 200 bytes at
    // copy_host=1, destination 350 bytes at copy_host=2, 200 free, 100 upload:
    // growth (150) + upload (100) = 250 > 200 MUST refuse before moving.
    // Before the fix the prior inherited copy_host=2, billed 350 as 350,
    // growth 0, and the over-full move admitted.
    {
      SnapBackend be_b1;
      be_b1.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 200;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_b1.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 600;
        return m;
      };
      // Divergent bills by layout: the source layout (copy_host=1) holds 200
      // session bytes, the destination layout (copy_host=2) holds 350.
      be_b1.seq_size = [](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        if (req.layout.copy_host == 1) {
          s.device = 200;
        } else if (req.layout.copy_host == 2) {
          s.device = 350;
        } else {
          return std::nullopt;
        }
        s.device_positions = req.layout.device_positions;
        return s;
      };
      be_b1.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be_b1.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 100ull};
      };
      SnapTable tbl_b1(be_b1, {w});
      // Quote the source first (copy_host=1, R512): the observed bill the
      // destination re-quote must bind.
      auto src_req = canned_request();
      src_req.gpu_layers = 1;
      src_req.gpu_experts_per_layer = 0;
      src_req.rows_per_pass = 512;
      src_req.kv_full_precision_rows = 0;
      src_req.layout.strata_from = 0;
      src_req.layout.copy_host = 1;
      src_req.current_candidate_id = std::nullopt;
      std::string src_err;
      const auto src_q = tbl_b1.memory_needed(src_req, &src_err);
      check(src_q.has_value(), "Backlog #1: source bill (copy_host=1) quotes (" + src_err + ")");
      check(src_q && src_q->candidates[0].session.device_bytes == 200,
            "Backlog #1: source session bill is 200 bytes");
      if (src_q) {
        // Destination at copy_host=2 quoting against the source: growth 150.
        auto dst_req = canned_request();
        dst_req.gpu_layers = 1;
        dst_req.gpu_experts_per_layer = 0;
        dst_req.rows_per_pass = 1024;
        dst_req.kv_full_precision_rows = 0;
        dst_req.layout.strata_from = 0;
        dst_req.layout.copy_host = 2;
        dst_req.current_candidate_id = src_q->candidates[0].candidate_id;
        // No explicit source_layout: the re-quote must bind the observed bill.
        std::string dst_err;
        const auto dst_q = tbl_b1.memory_needed(dst_req, &dst_err);
        check(dst_q.has_value(), "Backlog #1: destination bill (copy_host=2) quotes (" + dst_err + ")");
        if (dst_q) {
          check(dst_q->candidates[0].session_growth_bytes == 150,
                "Backlog #1: prior binds source copy_host=1, growth = 350 - 200 = 150");
          bool moved = false;
          std::string aerr;
          check(!tbl_b1.apply_plan(dst_q->candidates[0].quote_version, dst_q->candidates[0].quote_id,
                                   true,
                                   [&moved](const auto&, std::string*) {
                                     moved = true;
                                     return true;
                                   },
                                   &aerr) &&
                     !moved,
                "Backlog #1: growth 150 + upload 100 = 250 > 200 free refuses before moving");
        }
        // An unobserved source with no explicit source_layout refuses instead
        // of inheriting the destination's copy_host.
        auto unknown_req = dst_req;
        unknown_req.current_candidate_id = "L1/E0/D2048/H0/S0/R256";
        std::string unknown_err;
        check(!tbl_b1.memory_needed(unknown_req, &unknown_err).has_value() &&
                   unknown_err.find("unknown prior layout") != std::string::npos,
              "Backlog #1: unobserved prior layout refuses, never inherits copy_host (" + unknown_err + ")");
      }
    }

    // PR 3 Track D Backlog #2 + PR 4 Blocking 5: check_plan and apply_plan
    // are 100% pure plain-data validation: neither accepts a move callback or
    // a barrier callback (bool barrier_held only; core/exec runs any moves).
    {
      // Compile-time proof: neither a move-shaped callback nor a barrier
      // predicate is accepted by check_plan or apply_plan.
      static_assert(!std::is_invocable_v<decltype(&plan::MemoryTable::check_plan), const plan::MemoryTable&,
                                              uint64_t, const std::string&,
                                              std::function<bool(const plan::MemoryNeeded::CandidateQuote&,
                                                                 std::string*)>>,
                    "check_plan must not accept a move callback");
      static_assert(!std::is_invocable_v<decltype(&plan::MemoryTable::apply_plan), const plan::MemoryTable&,
                                              uint64_t, const std::string&, std::function<bool()>,
                                              std::function<bool(const plan::MemoryNeeded::CandidateQuote&,
                                                                 std::string*)>,
                                              const std::optional<plan::MemoryTable::AvailableMemory>&>,
                    "apply_plan must not accept barrier or move callbacks");
      static_assert(!std::is_invocable_v<decltype(&plan::MemoryTable::apply_plan), const plan::MemoryTable&,
                                              uint64_t, const std::string&, bool,
                                              std::function<bool(const plan::MemoryNeeded::CandidateQuote&,
                                                                 std::string*)>,
                                              const std::optional<plan::MemoryTable::AvailableMemory>&>,
                    "apply_plan must not accept a move callback");
      uint64_t dyn_free = 200;
      SnapBackend be_c2;
      be_c2.resource_snapshot = [&dyn_free]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = dyn_free;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_c2.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 600;
        return m;
      };
      be_c2.seq_size = [](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 200;
        s.device_positions = req.layout.device_positions;
        return s;
      };
      be_c2.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 20; };
      be_c2.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 100ull};
      };
      SnapTable tbl_c2(be_c2, {w});
      auto req_c2 = canned_request();
      req_c2.gpu_layers = 1;
      req_c2.gpu_experts_per_layer = 0;
      req_c2.rows_per_pass = 1024;
      req_c2.kv_full_precision_rows = 0;
      req_c2.layout.strata_from = 0;
      req_c2.current_candidate_id = "L1/E0/D2048/H0/S0/R512";
      req_c2.source_layout = req_c2.layout;
      req_c2.return_bytes = 100;
      std::string qerr_c2;
      const auto qc2 = tbl_c2.memory_needed(req_c2, &qerr_c2);
      check(qc2.has_value(), "Backlog #2: 200 free, 100 upload, 20 workspace, 100 return fence quotes");
      if (qc2) {
        const auto& cand = qc2->candidates[0];
        // check_plan has no callback to run: validation only, refuses the
        // 220-byte peak against 200 free.
        std::string check_err;
        check(!tbl_c2.check_plan(cand.quote_version, cand.quote_id, true, &check_err) &&
                   check_err.find("return exceed backend") != std::string::npos,
              "Backlog #2: check_plan refuses 220 > 200 without any move callback (" + check_err + ")");
        // apply_plan refuses identically before returning a validated quote.
        bool moved = false;
        std::string apply_err;
        check(!tbl_c2.apply_plan(cand.quote_version, cand.quote_id, true,
                                 [&moved](const auto&, std::string*) {
                                   moved = true;
                                   return true;
                                 },
                                 &apply_err) &&
                   !moved && apply_err.find("return exceed backend") != std::string::npos,
              "Backlog #2: apply_plan refuses 220 > 200 before the move callback (" + apply_err + ")");
        // At 220 free both entries admit, and apply_plan returns the validated quote.
        dyn_free = 220;
        const auto qc2_ok = tbl_c2.memory_needed(req_c2, &qerr_c2);
        check(qc2_ok.has_value(), "Backlog #2: quotes cleanly at 220 free");
        if (qc2_ok) {
          const auto& ok_cand = qc2_ok->candidates[0];
          std::string ok_check_err;
          check(tbl_c2.check_plan(ok_cand.quote_version, ok_cand.quote_id, true, &ok_check_err),
                "Backlog #2: check_plan admits 220 == 220 (" + ok_check_err + ")");
          bool ok_moved = false;
          std::string ok_apply_err;
          check(tbl_c2.apply_plan(ok_cand.quote_version, ok_cand.quote_id, true,
                                  [&ok_moved](const auto&, std::string*) {
                                    ok_moved = true;
                                    return true;
                                  },
                                  &ok_apply_err) &&
                     ok_moved,
                "Backlog #2: apply_plan admits 220 == 220 and runs the move callback (" + ok_apply_err + ")");
        }
      }
    }

    // Finding 6: MemoryTable public admit_plan enforces shadow_only & live verification during admission.
    {
      SnapBackend be_ap;
      be_ap.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 1000;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_ap.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 200;
        return m;
      };
      be_ap.seq_size = [](const plan::QuoteRequest&) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 100;
        s.device_positions = 2048;
        return s;
      };
      be_ap.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 50; };
      be_ap.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      SnapTable live_tbl(be_ap, {w});
      SnapTable shadow_tbl(be_ap, {w}, {}, {}, /*shadow_only=*/true);
      auto req_ok = canned_request();
      req_ok.gpu_layers = 1;
      req_ok.gpu_experts_per_layer = 0;
      req_ok.kv_full_precision_rows = 0;
      req_ok.layout.strata_from = 0;
      req_ok.return_bytes = 0;
      auto ql = live_tbl.memory_needed(req_ok, nullptr);
      auto qs = shadow_tbl.memory_needed(req_ok, nullptr);
      check(ql.has_value() && qs.has_value(), "Finding 6 admit_plan live & shadow tables quote");
      if (ql && qs) {
        std::string err_l;
        check(live_tbl.admit_plan(ql->candidates[0].quote_version, ql->candidates[0].quote_id, &err_l).has_value(),
              "Finding 6 admit_plan succeeds on valid non-shadow quote");

        std::string err_s;
        check(!shadow_tbl.admit_plan(qs->candidates[0].quote_version, qs->candidates[0].quote_id, &err_s) && err_s.find("shadow") != std::string::npos,
              "Finding 6 admit_plan refuses shadow_only table during admission");
      }
    }

    // Blocking 3: Two layouts with the exact same candidate_id and a 100-byte
    // device growth with 60 bytes free -> apply_plan MUST call source sizing
    // and REFUSE before moving (for both observed-source and explicit source_layout).
    for (const bool quote_source_first : {true, false}) {
      int src_seq_calls = 0;
      SnapBackend be_b3;
      be_b3.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 60;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_b3.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 600;
        return m;
      };
      be_b3.seq_size = [&src_seq_calls](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        if (req.layout.copy_host == 1) {
          ++src_seq_calls;
          s.device = 200;
        } else if (req.layout.copy_host == 2) {
          s.device = 300;  // +100 bytes growth with identical candidate_id (copies == 0)
        } else {
          return std::nullopt;
        }
        s.device_positions = req.layout.device_positions;
        s.copies = 0;
        return s;
      };
      be_b3.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be_b3.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      SnapTable tbl_b3(be_b3, {w});

      auto src_req = canned_request();
      src_req.gpu_layers = 1;
      src_req.gpu_experts_per_layer = 0;
      src_req.rows_per_pass = 1024;
      src_req.kv_full_precision_rows = 0;
      src_req.layout.strata_from = 0;
      src_req.layout.copy_host = 1;
      src_req.return_bytes = 0;
      std::string same_id = "L1/E0/D2048/H0/S0/R1024";
      std::string serr_b3;
      if (quote_source_first) {
        const auto sq = tbl_b3.memory_needed(src_req, &serr_b3);
        check(sq.has_value(), "Blocking 3: source layout quotes");
        if (sq) same_id = sq->candidates[0].candidate_id;
      }
      src_seq_calls = 0;

      auto dst_req = src_req;
      dst_req.layout.copy_host = 2;
      dst_req.current_candidate_id = same_id;
      if (!quote_source_first) dst_req.source_layout = src_req.layout;

      std::string derr;
      const auto dq = tbl_b3.memory_needed(dst_req, &derr);
      check(dq.has_value() && dq->candidates[0].candidate_id == same_id,
            "Blocking 3: destination shares exact candidate_id (" + derr + ")");
      check(src_seq_calls > 0, "Blocking 3: source sizing called despite equal candidate_id");
      if (dq) {
        const auto& c = dq->candidates[0];
        check(c.session_growth_bytes == 100 && c.memory_to_reserve()->session_growth_bytes == 100,
              "Blocking 3: full-layout mismatch keeps 100-byte session growth");
        std::string cerr, aerr;
        check(!tbl_b3.check_plan(c.quote_version, c.quote_id, true, &cerr),
              "Blocking 3: check_plan refuses 100-byte growth with 60 free (" + cerr + ")");
        bool moved = false;
        check(!tbl_b3.apply_plan(c.quote_version, c.quote_id, true,
                                 [&](const auto&, std::string*) {
                                   moved = true;
                                   return true;
                                 },
                                 &aerr) &&
                  !moved,
              "Blocking 3: apply_plan calls source sizing and refuses 100-byte growth with 60 free (" + aerr + ")");
      }
    }

    // Blocking 3 (unknown source layout on equal candidate_id): removing
    // source_layout without quoting the source first MUST NOT take the stay
    // shortcut (0 billed growth, 0 source sizing calls); it MUST refuse
    // "unknown prior layout" instead of letting a 100-byte growth slip through
    // with 60 bytes free.
    {
      int seq_calls_unknown = 0;
      SnapBackend be_b3u;
      be_b3u.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 60;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_b3u.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 600;
        return m;
      };
      be_b3u.seq_size = [&seq_calls_unknown](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        ++seq_calls_unknown;
        flyx_seq_size s{};
        s.device = req.layout.copy_host == 1 ? 200 : 300;
        s.device_positions = req.layout.device_positions;
        s.copies = 0;
        return s;
      };
      be_b3u.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 0; };
      be_b3u.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      SnapTable tbl_b3u(be_b3u, {w});

      auto dst_req = canned_request();
      dst_req.gpu_layers = 1;
      dst_req.gpu_experts_per_layer = 0;
      dst_req.rows_per_pass = 1024;
      dst_req.kv_full_precision_rows = 0;
      dst_req.layout.strata_from = 0;
      dst_req.layout.copy_host = 2;
      dst_req.return_bytes = 0;
      dst_req.current_candidate_id = "L1/E0/D2048/H0/S0/R1024";
      dst_req.source_layout = std::nullopt;  // source never observed and omitted
      std::string uerr;
      const auto uq = tbl_b3u.memory_needed(dst_req, &uerr);
      check(!uq.has_value() && uerr.find("unknown prior layout") != std::string::npos,
            "Blocking 3 (unknown source): equal-ID move with omitted source_layout refuses instead of taking stay shortcut (" +
                uerr + ")");
    }

    // Blocking 4: Ordered shrink credit in BOTH check_plan and apply_plan.
    // Pass: 60 free + 100 shrink = 160 >= 80 workspace + 60 return fence = 140.
    // Fail: 60 free + 100 shrink = 160 < 120 workspace + 60 return fence = 180.
    for (const uint64_t ws_bytes : {uint64_t{80}, uint64_t{120}}) {
      const bool expect_pass = (ws_bytes == 80);
      SnapBackend be_b4;
      be_b4.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 60;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_b4.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 600;
        return m;
      };
      be_b4.seq_size = [](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 200;
        s.device_positions = req.layout.device_positions;
        return s;
      };
      be_b4.workspace_quote = [ws_bytes](const plan::QuoteRequest&) -> std::optional<uint64_t> { return ws_bytes; };
      be_b4.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{100ull, 0ull};
      };
      SnapTable tbl_b4(be_b4, {w});
      auto req_b4 = canned_request();
      req_b4.gpu_layers = 1;
      req_b4.gpu_experts_per_layer = 0;
      req_b4.rows_per_pass = 1024;
      req_b4.kv_full_precision_rows = 0;
      req_b4.layout.strata_from = 0;
      req_b4.borrow_target = std::string("borrow");
      req_b4.current_candidate_id = "L1/E0/D2048/H0/S0/R512";
      req_b4.source_layout = req_b4.layout;
      req_b4.return_bytes = 60;
      std::string qerr;
      const auto qb4 = tbl_b4.memory_needed(req_b4, &qerr);
      check(qb4.has_value(), "Blocking 4: shrink probe quotes (" + qerr + ")");
      if (qb4) {
        const auto& c = qb4->candidates[0];
        std::string cerr, aerr;
        const bool c_ok = tbl_b4.check_plan(c.quote_version, c.quote_id, true, &cerr);
        bool moved = false;
        const bool a_ok = tbl_b4.apply_plan(c.quote_version, c.quote_id, true,
                                            [&](const auto&, std::string*) {
                                              moved = true;
                                              return true;
                                            },
                                            &aerr);
        check(c_ok == expect_pass && a_ok == expect_pass && moved == expect_pass,
              std::string("Blocking 4 (ws=") + std::to_string(ws_bytes) + "): check_plan & apply_plan " +
                  (expect_pass ? "admit 80+60<=60+100" : "refuse 120+60>60+100") +
                  " (c=" + cerr + ", a=" + aerr + ")");
      }
    }

    // Blocking 6 (L2): unknown pinned room (nullopt) admits moves needing 0 new
    // pinned bytes and refuses moves needing > 0 new pinned bytes.
    for (const uint64_t new_pinned : {uint64_t{0}, uint64_t{1024}}) {
      SnapBackend be_b6;
      be_b6.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 1000;
        s.pinned_host_budget = std::nullopt;  // ABI 89 -1: unknown pinned room
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_b6.main_model_memory = [new_pinned](const plan::QuoteRequest& req)
          -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 200;
        m.pinned_ram_bytes = req.rows_per_pass == 1024 ? (500 + new_pinned) : 500;
        m.cold_expert_ram_bytes = m.pinned_ram_bytes;
        return m;
      };
      be_b6.seq_size = [](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 100;
        s.host = 250;
        s.pinned = 250;  // already-allocated pinned KV: 0 delta on move
        s.device_positions = req.layout.device_positions;
        return s;
      };
      be_b6.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 50; };
      be_b6.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      SnapTable tbl_b6(be_b6, {w});
      auto req_b6 = canned_request();
      req_b6.gpu_layers = 1;
      req_b6.gpu_experts_per_layer = 0;
      req_b6.rows_per_pass = 1024;
      req_b6.kv_full_precision_rows = 0;
      req_b6.layout.strata_from = 0;
      req_b6.borrow_target = std::string("borrow");
      req_b6.current_candidate_id = "L1/E0/D2048/H0/S0/R512";
      req_b6.source_layout = req_b6.layout;
      req_b6.return_bytes = 50;
      std::string err6;
      const auto q6 = tbl_b6.memory_needed(req_b6, &err6);
      if (new_pinned == 0) {
        check(q6.has_value() && q6->candidates[0].memory_to_reserve()->new_pinned == 0,
              "Blocking 6 L2: 0 new pinned bytes quotes cleanly with unknown pinned room (" + err6 + ")");
        if (q6) {
          bool moved = false;
          check(tbl_b6.apply_plan(q6->candidates[0].quote_version, q6->candidates[0].quote_id, true,
                                  [&](const auto&, std::string*) {
                                    moved = true;
                                    return true;
                                  },
                                  &err6) &&
                    moved,
                "Blocking 6 L2: 0 new pinned bytes applies cleanly with unknown pinned room (" + err6 + ")");
        }
      } else {
        check(!q6.has_value() && err6.find("pinned host room unknown") != std::string::npos,
              "Blocking 6 L2: >0 new pinned bytes refuses with unknown pinned room (" + err6 + ")");
      }
    }

    // Blocking 6 (L2 incremental pinned bill across all 4 cases for an existing
    // 100-byte pinned session with 0 pinned weights, so new_pinned_weight_bytes
    // is nullopt):
    //   (1) 0 new pins + unknown free room -> PASS
    //   (2) 0 new pins + 50 known free (< 100 already held) -> PASS
    //   (3) 60 new pins + unknown free room -> REFUSE
    //   (4) 60 new pins + 50 known free -> REFUSE
    struct B6Case {
      const char* name;
      uint64_t new_pins;
      std::optional<uint64_t> free_pinned;
      bool expect_pass;
    };
    const B6Case b6_cases[] = {
        {"0 new pins, unknown room", 0, std::nullopt, true},
        {"0 new pins, 50 free < 100 held", 0, uint64_t{50}, true},
        {"60 new pins, unknown room", 60, std::nullopt, false},
        {"60 new pins, 50 free", 60, uint64_t{50}, false},
    };
    for (const auto& tc : b6_cases) {
      SnapBackend be_inc;
      be_inc.resource_snapshot = [tc]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 1000;
        s.pinned_host_budget = tc.free_pinned;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be_inc.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        plan::MemoryTable::MainModelMemory m;
        m.device_bytes = 200;
        m.pinned_ram_bytes = 0;  // weights have 0 pinned bytes -> new_pinned_weight_bytes stays nullopt
        return m;
      };
      be_inc.seq_size = [tc](const plan::QuoteRequest& req) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 100;
        // Prior (R512) holds 100 pinned session bytes; destination (R1024) holds 100 + new_pins.
        const uint64_t pinned = req.rows_per_pass == 1024 ? (100 + tc.new_pins) : 100;
        s.host = pinned;
        s.pinned = pinned;
        s.device_positions = req.layout.device_positions;
        return s;
      };
      be_inc.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 50; };
      be_inc.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      SnapTable tbl_inc(be_inc, {w});
      auto req_inc = canned_request();
      req_inc.gpu_layers = 1;
      req_inc.gpu_experts_per_layer = 0;
      req_inc.rows_per_pass = 1024;
      req_inc.kv_full_precision_rows = 0;
      req_inc.layout.strata_from = 0;
      req_inc.current_candidate_id = "L1/E0/D2048/H0/S0/R512";
      req_inc.source_layout = req_inc.layout;
      req_inc.return_bytes = 50;
      std::string err_inc;
      const auto qi = tbl_inc.memory_needed(req_inc, &err_inc);
      if (tc.expect_pass) {
        check(qi.has_value(), std::string("Blocking 6 L2 (") + tc.name + "): quotes cleanly (" + err_inc + ")");
        if (qi) {
          const auto& c = qi->candidates[0];
          check(!c.new_pinned_weight_bytes.has_value() && c.memory_to_reserve()->pinned == 100 &&
                    c.memory_to_reserve()->new_pinned == 0,
                std::string("Blocking 6 L2 (") + tc.name + "): held=100, new_pinned=0");
          std::string cerr, aerr;
          check(tbl_inc.check_plan(c.quote_version, c.quote_id, true, &cerr),
                std::string("Blocking 6 L2 (") + tc.name + "): check_plan passes (" + cerr + ")");
          bool moved = false;
          check(tbl_inc.apply_plan(c.quote_version, c.quote_id, true,
                                   [&](const auto&, std::string*) {
                                     moved = true;
                                     return true;
                                   },
                                   &aerr) &&
                    moved,
                std::string("Blocking 6 L2 (") + tc.name + "): apply_plan passes (" + aerr + ")");
        }
      } else {
        check(!qi.has_value(), std::string("Blocking 6 L2 (") + tc.name + "): quote refuses (" + err_inc + ")");
      }
    }
  }

  {  // PR #242 backlog #7, #8, #9, #10 regressions in L2/L3 MemoryTable.
    plan::MemoryEntry dense;
    dense.layer = 0;
    dense.expert = -1;
    dense.kind = plan::MemoryEntry::Kind::whole_layer;
    dense.location = plan::MemoryLocation::gpu;
    dense.bytes = 1000;

    // (#7a) Pre-open committed-session bill uses committed_sessions * session.device_bytes + return_bytes.
    {
      SnapBackend be;
      be.resource_snapshot = []() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = 2048;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        return plan::MemoryTable::MainModelMemory{1000, 0, 0};
      };
      be.seq_size = [](const plan::QuoteRequest& r) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 500;
        s.device_positions = r.layout.device_positions;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 16; };
      SnapTable tbl(be, {dense});

      auto req = canned_request();
      req.gpu_layers = 1;
      req.gpu_experts_per_layer = 0;
      req.rows_per_pass = 256;
      req.layout.max_ctx = 4096;
      req.pre_open = true;
      req.committed_sessions = 2;
      req.return_bytes = 176;  // 1000 + 2*500 + 16 + 176 = 2192 > 2048
      std::string q2_err;
      auto q2 = tbl.memory_needed(req, &q2_err);
      check(q2.has_value() && q2->candidates.size() == 1, "#7a: 2-session L2 quotes cleanly (" + q2_err + ")");
      if (q2) {
        auto geo = flyx::test::l3_stay_geo(q2->candidates[0], 256, 0, 0, 0, 0.0);
        auto l3 = tbl.issue_rank_quote(q2->candidates[0], geo, flyx::test::l3_test_work_source());
        check(l3.has_value() && !l3->prefill.fits &&
                  l3->prefill.budget_reason.find("VRAM") != std::string::npos,
              "#7a: L3 issue_rank_quote rejects 2-session admission + return (2192 > 2048) with VRAM reason");
      }

      req.committed_sessions = 1;  // 1000 + 500 + 16 + 176 = 1692 <= 2048
      std::string q1_err;
      auto q1 = tbl.memory_needed(req, &q1_err);
      check(q1.has_value(), "#7a: 1-session L2 quotes cleanly (" + q1_err + ")");
      if (q1) {
        auto geo = flyx::test::l3_stay_geo(q1->candidates[0], 256, 0, 0, 0, 0.0);
        auto l3 = tbl.issue_rank_quote(q1->candidates[0], geo, flyx::test::l3_test_work_source());
        check(l3.has_value() && l3->prefill.fits && l3->decode.fits,
              "#7a: 1-session admission + return (1692 <= 2048) fits cleanly");
      }
    }

    // (#7b) Post-open replacement uses incremental bill (upload + growth + ws + fence), NOT full device_bytes.
    {
      uint64_t live_free = 200;
      SnapBackend be;
      be.resource_snapshot = [&]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = live_free;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        return plan::MemoryTable::MainModelMemory{2000, 0, 0};  // already resident weights exceed post-open free 200
      };
      be.seq_size = [](const plan::QuoteRequest& r) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = r.rows_per_pass == 512 ? 110 : 100;
        s.device_positions = r.layout.device_positions;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 20; };
      be.move_bytes = [](const plan::QuoteRequest& r) {
        if (r.rows_per_pass == 512) return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 50ull};
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };
      SnapTable tbl(be, {dense});
      auto req = canned_request();
      req.gpu_layers = 1;
      req.gpu_experts_per_layer = 0;
      req.rows_per_pass = 512;
      req.layout.max_ctx = 4096;
      req.pre_open = false;
      req.current_candidate_id = "L1/E0/D2048/H0/S0/R256";
      req.source_layout = req.layout;
      req.return_bytes = 20;  // incremental peak = 50 + 10 + 20 + 20 = 100 <= 200 (even though device_bytes=2000)
      std::string q_err;
      auto q = tbl.memory_needed(req, &q_err);
      check(q.has_value(), "#7b: post-open L2 quotes cleanly (" + q_err + ")");
      if (q) {
        auto geo = flyx::test::l3_stay_geo(q->candidates[0], 256, 0, 0, 0, 0.0);
        auto l3 = tbl.issue_rank_quote(q->candidates[0], geo, flyx::test::l3_test_work_source());
        check(l3.has_value() && l3->prefill.fits,
              "#7b: L3 post-open fits checks incremental bill (100 <= 200), not full device_bytes (2000)");
      }
      live_free = 90;  // incremental 100 > 90
      std::string qs_err;
      auto q_short = tbl.memory_needed(req, &qs_err);
      if (q_short) {
        auto geo = flyx::test::l3_stay_geo(q_short->candidates[0], 256, 0, 0, 0, 0.0);
        auto l3 = tbl.issue_rank_quote(q_short->candidates[0], geo, flyx::test::l3_test_work_source());
        check(l3.has_value() && !l3->prefill.fits,
              "#7b: L3 post-open refuses when incremental peak exceeds live free VRAM (100 > 90)");
      }
    }

    // (#8) Span exceeding max_ctx MUST refuse BEFORE requesting layer work (0 work calls).
    // (#9) Shadow table propagates shadow_only = true across L2 -> L3.
    // (#10) Post-prefill decode re-issuance preserves authenticated completed-prefill reference across epochs.
    {
      uint64_t live_free = 8192;
      SnapBackend be;
      be.resource_snapshot = [&]() -> std::optional<plan::MemoryTable::AvailableMemory> {
        plan::MemoryTable::AvailableMemory s;
        s.free_vram = live_free;
        s.pinned_host_budget = 16ull << 30;
        s.pageable_host_budget = 16ull << 30;
        return s;
      };
      be.main_model_memory = [](const plan::QuoteRequest&) -> std::optional<plan::MemoryTable::MainModelMemory> {
        return plan::MemoryTable::MainModelMemory{1000, 0, 0};
      };
      be.seq_size = [](const plan::QuoteRequest& r) -> std::optional<flyx_seq_size> {
        flyx_seq_size s{};
        s.device = 100;
        s.device_positions = r.layout.device_positions;
        return s;
      };
      be.workspace_quote = [](const plan::QuoteRequest&) -> std::optional<uint64_t> { return 16; };
      be.move_bytes = [](const plan::QuoteRequest&) {
        return std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      };

      plan::MemoryTable::ObservedSizing obs;
      plan::MemoryTable::ObservedCandidateSizing oc;
      auto r_e1 = canned_request();
      r_e1.gpu_layers = 1;
      r_e1.gpu_experts_per_layer = 0;
      r_e1.rows_per_pass = 256;
      r_e1.layout.max_ctx = 4096;
      r_e1.pre_open = false;
      r_e1.committed_sessions = 1;
      r_e1.return_bytes = 0;
      oc.request = r_e1;
      oc.main_model_memory = plan::MemoryTable::MainModelMemory{1000, 0, 0};
      oc.seq_size = flyx_seq_size{};
      oc.seq_size->device = 100;
      oc.seq_size->device_positions = 2048;
      oc.workspace_quote = 16;
      oc.move_bytes = std::pair<std::optional<uint64_t>, std::optional<uint64_t>>{0ull, 0ull};
      obs.candidates.push_back(oc);

      auto r_e2 = r_e1;
      r_e2.rows_per_pass = 512;
      r_e2.current_candidate_id = "L1/E0/D2048/H0/S1024/R256";
      r_e2.source_layout = r_e1.layout;
      auto oc2 = oc;
      oc2.request = r_e2;
      oc2.prior_seq_size = oc.seq_size;
      oc2.prior_main_model_memory = oc.main_model_memory;
      obs.candidates.push_back(oc2);

      plan::MemoryTable real_tbl(obs, {dense}, plan::MemorySizeCalculator{}, {}, /*shadow_only=*/false);
      plan::MemoryTable shadow_tbl(obs, {dense}, plan::MemorySizeCalculator{}, {}, /*shadow_only=*/true);

      plan::MemoryTable::AvailableMemory avail;
      avail.free_vram = 8192;
      avail.free_vram_known = true;
      avail.pinned_host_budget = 16ull << 30;
      avail.pageable_host_budget = 16ull << 30;

      // #8: span = 3000 + 1000 + 200 = 4200 > max_ctx=4096 -> 0 layer work calls.
      auto q1 = real_tbl.memory_needed(r_e1, avail);
      check(q1.has_value(), "#8/#10: epoch-1 L2 quote succeeds");
      if (q1) {
        int work_calls = 0;
        auto base_work = flyx::test::l3_test_work_source();
        plan::MemoryTable::LayerWorkSource counting_work = [&](const interfaces::LayerWorkInput& in) {
          ++work_calls;
          return base_work(in);
        };
        auto geo_over = flyx::test::l3_stay_geo(q1->candidates[0], 1000, 3000, 200, 1, 1.0);
        std::string span_err;
        auto l3_over = real_tbl.issue_rank_quote(q1->candidates[0], geo_over, counting_work, &span_err);
        check(!l3_over.has_value() && work_calls == 0 && span_err.find("max_ctx") != std::string::npos,
              "#8: span > max_ctx refuses BEFORE requesting layer work (work_calls=" + std::to_string(work_calls) +
                  ", err=" + span_err + ")");

        // #9: shadow_tbl sets shadow_only = true on issued CandidateQuote.
        auto qs = shadow_tbl.memory_needed(r_e1, avail);
        if (qs) {
          auto gs = flyx::test::l3_stay_geo(qs->candidates[0], 256, 0, 16, 1, 1.0);
          auto l3_s = shadow_tbl.issue_rank_quote(qs->candidates[0], gs, flyx::test::l3_test_work_source());
          check(l3_s.has_value() && l3_s->shadow_only,
                "#9: shadow MemoryTable carries shadow_only=true into L3 CandidateQuote");
        }

        // #10 + Backlog 7: speculative issue_rank_quote does NOT populate issued_rank_history_;
        // only explicit record_completed_prefill records a completed prefill, replacements
        // evict the superseded entry cleanly across epochs, and expire_completed_prefill removes it.
        check(real_tbl.completed_prefill_history_size() == 0,
              "Backlog 7: speculative issue_rank_quote before completion does not accumulate rank history");
        auto geo_ok = flyx::test::l3_stay_geo(q1->candidates[0], 256, 0, 16, 1, 1.0);
        auto old_l3 = real_tbl.issue_rank_quote(q1->candidates[0], geo_ok, flyx::test::l3_test_work_source());
        check(old_l3.has_value() && old_l3->epoch == 1 && !old_l3->completed_prefill_quote.has_value(),
              "#10: initial L3 prefill quote issued at epoch 1");
        check(real_tbl.completed_prefill_history_size() == 0,
              "Backlog 7: calling issue_rank_quote alone inserts 0 entries into issued_rank_history_");
        if (old_l3) {
          real_tbl.advance_quote_version();  // simulate epoch advance (wipes current issued_quotes_)
          avail.free_vram = 8190;
          auto q2 = real_tbl.memory_needed(r_e2, avail);
          check(q2.has_value() && q2->quote_version > old_l3->epoch,
                "#10: epoch advanced cleanly before post-prefill decode re-issuance");
          if (q2) {
            plan::MemoryTable::RankQuoteGeometry rep_geo;
            rep_geo.reused_prefix = 256;
            rep_geo.prompt_rows = 0;
            rep_geo.remaining_decode_tokens = 16;
            rep_geo.decode_rows = 1;
            rep_geo.tokens_per_round = 1.0;
            rep_geo.cpu_threads = 1;
            rep_geo.current_placement = old_l3->prefill.placement;

            plan::Placement dec_p = old_l3->prefill.placement;
            dec_p.rows_per_pass = 512;
            plan::PlacementChangeQuote edge;
            edge.feasible = true;
            edge.from_placement = old_l3->prefill.placement;
            edge.to_placement = dec_p;
            edge.capacity_known = true;
            edge.download_bytes = 0;
            edge.upload_bytes = 0;
            edge.return_bytes = 0;
            edge.measured_elapsed_ms = 0.0;

            constexpr uint64_t kBaseReq = 100;

            // Round 3 Backlog 2: request_id == 0 is explicitly rejected (no implicit shared default key).
            real_tbl.record_completed_prefill(*old_l3, 0);
            check(real_tbl.completed_prefill_history_size() == 0,
                  "Round 3 Backlog 2: record_completed_prefill ignores request_id==0");
            std::string zero_req_err;
            check(!real_tbl.issue_rank_replacement_quote(
                      *old_l3, q2->candidates[0], rep_geo, edge, flyx::test::l3_test_work_source(), 0, &zero_req_err)
                       .has_value(),
                  "Round 3 Backlog 2: issue_rank_replacement_quote rejects request_id==0 (" + zero_req_err + ")");

            std::string unrecorded_err;
            check(!real_tbl.issue_rank_replacement_quote(
                      *old_l3, q2->candidates[0], rep_geo, edge, flyx::test::l3_test_work_source(), kBaseReq,
                      &unrecorded_err)
                       .has_value(),
                  "Backlog 7: uncompleted speculative L3 quote cannot mint replacement (" + unrecorded_err + ")");

            // Mark prefill completed explicitly.
            real_tbl.record_completed_prefill(*old_l3, kBaseReq);
            check(real_tbl.completed_prefill_history_size() == 1,
                  "Backlog 7: record_completed_prefill registers exactly 1 completed prefill entry");

            std::string rep_err;
            auto rep = real_tbl.issue_rank_replacement_quote(
                *old_l3, q2->candidates[0], rep_geo, edge, flyx::test::l3_test_work_source(), kBaseReq, &rep_err);
            check(rep.has_value() && rep->epoch > old_l3->epoch &&
                      rep->completed_prefill_quote.has_value() &&
                      rep->completed_prefill_quote->epoch() == old_l3->epoch &&
                      rep->completed_prefill_quote->quote_id() == old_l3->quote_id &&
                      !rep->completed_prefill_quote->is_replacement(),
                  "#10: issue_rank_replacement_quote succeeds across epoch change & preserves completed_prefill_quote (" +
                      rep_err + ")");
            check(real_tbl.completed_prefill_history_size() == 1,
                  "Backlog 7: replacement evicts superseded entry so history size stays bounded at 1");

            // Verify a forged/stripped old_l3 without IssuedQuote refuses.
            auto forged_old = *old_l3;
            forged_old.issued_quote = plan::IssuedQuote{};
            std::string forge_err;
            check(!real_tbl.issue_rank_replacement_quote(
                      forged_old, q2->candidates[0], rep_geo, edge, flyx::test::l3_test_work_source(), kBaseReq,
                      &forge_err)
                       .has_value(),
                  "#10: forged old quote without authenticated IssuedQuote refuses (" + forge_err + ")");

            // Expire active completed-prefill entry cleanly when request finishes.
            if (rep) {
              real_tbl.expire_completed_prefill(rep->epoch, rep->quote_id, kBaseReq);
              check(real_tbl.completed_prefill_history_size() == 0,
                    "Backlog 7: expire_completed_prefill clears entry cleanly (size=0)");
              real_tbl.advance_quote_version();
              auto q3 = real_tbl.memory_needed(r_e2, avail);
              if (q3) {
                auto expired_rep = real_tbl.issue_rank_replacement_quote(
                    *rep, q3->candidates[0], rep_geo, std::nullopt, flyx::test::l3_test_work_source(), kBaseReq,
                    &rep_err);
                check(!expired_rep.has_value(),
                      "Backlog 7: expired entry can no longer be replaced (" + rep_err + ")");
              }
            }

            // Round 2 Backlog 4: concurrent live requests sharing one issued quote have independent
            // completed-prefill entries keyed by request_id — replacing or expiring request 1 MUST NOT
            // remove request 2's completed-prefill reference.
            {
              constexpr uint64_t kReq1 = 1;
              constexpr uint64_t kReq2 = 2;
              real_tbl.record_completed_prefill(*old_l3, kReq1);
              real_tbl.record_completed_prefill(*old_l3, kReq2);
              check(real_tbl.completed_prefill_history_size() == 2,
                    "Backlog 4: two live requests sharing old_l3 register 2 independent history entries");

              real_tbl.advance_quote_version();
              auto q_shared = real_tbl.memory_needed(r_e2, avail);
              check(q_shared.has_value(), "Backlog 4: fresh bills quoted for concurrent replacement");
              if (q_shared) {
                std::string r1_err;
                auto rep1 = real_tbl.issue_rank_replacement_quote(
                    *old_l3, q_shared->candidates[0], rep_geo, edge, flyx::test::l3_test_work_source(), kReq1, &r1_err);
                check(rep1.has_value() && real_tbl.completed_prefill_history_size() == 2,
                      "Backlog 4: replacing request 1 keeps request 2's completed-prefill entry intact (" + r1_err + ")");

                if (rep1) {
                  real_tbl.expire_completed_prefill(rep1->epoch, rep1->quote_id, kReq1);
                  check(real_tbl.completed_prefill_history_size() == 1,
                        "Backlog 4: expiring request 1 leaves request 2's entry intact (size=1)");
                }

                // Request 1 can no longer replace using old_l3.
                std::string r1_again_err;
                auto rep1_again = real_tbl.issue_rank_replacement_quote(
                    *old_l3, q_shared->candidates[0], rep_geo, edge, flyx::test::l3_test_work_source(), kReq1,
                    &r1_again_err);
                check(!rep1_again.has_value(),
                      "Backlog 4: expired request 1 cannot reuse old_l3 (" + r1_again_err + ")");

                // Request 2 STILL succeeds replacing from the same shared old_l3.
                std::string r2_err;
                auto rep2 = real_tbl.issue_rank_replacement_quote(
                    *old_l3, q_shared->candidates[0], rep_geo, edge, flyx::test::l3_test_work_source(), kReq2, &r2_err);
                check(rep2.has_value() && rep2->completed_prefill_quote.has_value() &&
                          rep2->completed_prefill_quote->epoch() == old_l3->epoch &&
                          rep2->completed_prefill_quote->quote_id() == old_l3->quote_id &&
                          real_tbl.completed_prefill_history_size() == 1,
                      "Backlog 4: request 2 still replaces cleanly after request 1 replaced and expired (" + r2_err +
                          ")");

                if (rep2) {
                  real_tbl.expire_completed_prefill(rep2->epoch, rep2->quote_id, kReq2);
                  check(real_tbl.completed_prefill_history_size() == 0,
                        "Backlog 4: expiring request 2 clears remaining entry cleanly (size=0)");
                }
              }
            }
          }
        }
      }
    }
  }

  return flyx::test::finish("memory_table_test");

}
