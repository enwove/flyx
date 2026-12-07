// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Test-only adapter that materializes plain-data MemoryTable::ObservedSizing from test lambdas
// outside core/plan/ (core/plan::MemoryTable itself holds ZERO callbacks).
#pragma once

#include <algorithm>
#include <cstdio>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/plan/memory_table.h"

namespace flyx::test {

struct FakeSizingProvider {
  using QsaPcieTrafficCountedBy = plan::MemoryTable::QsaPcieTrafficCountedBy;
  std::function<std::optional<plan::MemoryTable::AvailableMemory>()> resource_snapshot;
  std::function<std::optional<std::vector<plan::QuoteRequest>>(const flyx_seq_layout&)> supported_candidates;
  std::function<std::optional<plan::MemoryTable::MainModelMemory>(const plan::QuoteRequest&)> main_model_memory;
  std::function<std::optional<flyx_seq_size>(const plan::QuoteRequest&)> seq_size;
  std::optional<plan::HostMemoryClass> qsa_host_memory_class;
  std::function<std::optional<std::vector<double>>(const plan::QuoteRequest&)> layer_host_kv_copy_bytes_per_pos;
  std::function<std::optional<QsaPcieTrafficCountedBy>(const plan::QuoteRequest&)> qsa_pcie_traffic_counted_by;
  std::function<std::optional<uint64_t>(const plan::QuoteRequest&)> workspace_quote;
  std::function<std::optional<int>()> weight_buffer_slots;
  std::function<std::optional<std::pair<std::optional<uint64_t>, std::optional<uint64_t>>>(const plan::QuoteRequest&)>
      move_bytes;
  std::function<std::optional<plan::MemoryTable::MtpQuote>(const plan::QuoteRequest&)> mtp_quote;
  std::function<std::optional<plan::MemoryTable::DrafterQuote>(int, const plan::QuoteRequest&)> drafter_quote;
  std::function<std::optional<plan::MemoryTable::PleQuote>(const plan::QuoteRequest&)> ple_quote;
  std::function<std::optional<plan::MemoryTable::VisionQuote>(const plan::QuoteRequest&)> vision_quote;
  std::function<std::optional<flyx_plan_facts>()> plan_facts;
  std::function<std::optional<std::vector<double>>(int)> expert_cold_routes;
  std::function<bool(int layer, std::string* reason)> layer_ready;
};

namespace detail {

inline bool parse_prior_candidate_id(const std::string& id, int* gpu_layers, int* gpu_experts, int* dev_pos,
                                     int* hosted_copies, int* kv_full_rows, interfaces::PrefillOrder* order,
                                     interfaces::ColdExpertPath* cold_path, std::optional<std::string>* borrow_target,
                                     int* rows_per_pass) {
  int l = 0, e = 0, d = 0, h = 0, s = 0, n = 0;
  if (std::sscanf(id.c_str(), "L%d/E%d/D%d/H%d/S%d%n", &l, &e, &d, &h, &s, &n) != 5 || n <= 0) return false;
  if (l < 0 || e < 0 || d < 0 || h < 0 || s < 0) return false;
  size_t pos = size_t(n);
  if (pos >= id.size() || id[pos] != '/') return false;
  interfaces::PrefillOrder parsed_order = interfaces::PrefillOrder::pass_by_pass;
  interfaces::ColdExpertPath parsed_cold = interfaces::ColdExpertPath::gpu_reads_ram;
  std::optional<std::string> parsed_borrow;
  int parsed_rows = 0;
  bool got_rows = false;
  while (pos < id.size()) {
    if (id[pos] != '/') return false;
    ++pos;
    const size_t next = id.find('/', pos);
    const std::string tok = (next == std::string::npos) ? id.substr(pos) : id.substr(pos, next - pos);
    if (tok.empty()) return false;
    if (tok == "Olayer_by_layer") {
      parsed_order = interfaces::PrefillOrder::layer_by_layer;
    } else if (tok == "Pgpu_and_cpu") {
      parsed_cold = interfaces::ColdExpertPath::gpu_and_cpu;
    } else if (tok == "Pcpu") {
      parsed_cold = interfaces::ColdExpertPath::cpu;
    } else if (tok[0] == 'B') {
      const auto decoded = plan::borrow_target_from_id_text(tok.substr(1));
      if (!decoded) return false;
      parsed_borrow = *decoded;
    } else if (tok[0] == 'R') {
      int r = 0, rn = 0;
      if (std::sscanf(tok.c_str(), "R%d%n", &r, &rn) != 1 || size_t(rn) != tok.size() || r <= 0) return false;
      parsed_rows = r;
      got_rows = true;
    } else {
      return false;
    }
    pos = (next == std::string::npos) ? id.size() : next;
  }
  if (!got_rows) return false;
  *gpu_layers = l;
  *gpu_experts = e;
  *dev_pos = d;
  *hosted_copies = h;
  *kv_full_rows = s;
  *order = parsed_order;
  *cold_path = parsed_cold;
  *borrow_target = std::move(parsed_borrow);
  *rows_per_pass = parsed_rows;
  return true;
}

inline std::vector<int> active_drafter_ids(const std::vector<plan::MemoryEntry>& entries,
                                           const std::vector<int>& demoted) {
  std::vector<int> ids;
  for (const auto& e : entries) {
    if (e.drafter_id < 0) continue;
    if (std::find(demoted.begin(), demoted.end(), e.drafter_id) != demoted.end()) continue;
    ids.push_back(e.drafter_id);
  }
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  return ids;
}

}  // namespace detail

inline plan::MemoryTable::ObservedCandidateSizing observe_candidate(
    const FakeSizingProvider& prov, const plan::QuoteRequest& req,
    const std::vector<plan::MemoryEntry>& entries = {}, const std::vector<int>& demoted = {}) {
  plan::MemoryTable::ObservedCandidateSizing obs;
  obs.request = req;
  if (prov.main_model_memory) obs.main_model_memory = prov.main_model_memory(req);
  if (prov.seq_size) obs.seq_size = prov.seq_size(req);
  obs.qsa_host_memory_class = prov.qsa_host_memory_class;
  if (prov.layer_host_kv_copy_bytes_per_pos) {
    obs.host_kv_copy_bytes_per_pos = prov.layer_host_kv_copy_bytes_per_pos(req);
  }
  if (prov.qsa_pcie_traffic_counted_by) {
    obs.has_qsa_pcie_traffic_counted_by = true;
    obs.qsa_pcie_traffic_counted_by = prov.qsa_pcie_traffic_counted_by(req);
  }
  if (prov.workspace_quote) obs.workspace_quote = prov.workspace_quote(req);
  if (prov.move_bytes) obs.move_bytes = prov.move_bytes(req);
  bool has_mtp = false, has_ple = false, has_vision = false;
  for (const auto& e : entries) {
    if (e.kind == plan::MemoryEntry::Kind::mtp_layer && e.drafter_id < 0) has_mtp = true;
    if (e.kind == plan::MemoryEntry::Kind::ple_part) has_ple = true;
    if (e.kind == plan::MemoryEntry::Kind::vision_part) has_vision = true;
  }
  if (has_mtp && prov.mtp_quote) obs.mtp_quote = prov.mtp_quote(req);
  const std::vector<int> drafters = detail::active_drafter_ids(entries, demoted);
  if (prov.drafter_quote) {
    for (int id : drafters) {
      if (auto dq = prov.drafter_quote(id, req)) obs.drafter_quotes[id] = std::move(*dq);
    }
  }
  if (has_ple && prov.ple_quote) obs.ple_quote = prov.ple_quote(req);
  if (has_vision && prov.vision_quote) obs.vision_quote = prov.vision_quote(req);

  if (!req.pre_open && req.source_layout.has_value() && req.current_candidate_id.has_value() &&
      !req.current_candidate_id->empty()) {
    int pl = 0, pe = 0, pd = 0, ph = 0, ps = 0, pr = 0;
    interfaces::PrefillOrder po = interfaces::PrefillOrder::pass_by_pass;
    interfaces::ColdExpertPath pc = interfaces::ColdExpertPath::gpu_reads_ram;
    std::optional<std::string> pb;
    if (detail::parse_prior_candidate_id(*req.current_candidate_id, &pl, &pe, &pd, &ph, &ps, &po, &pc, &pb, &pr)) {
      plan::QuoteRequest prior_req = req;
      prior_req.layout = *req.source_layout;
      prior_req.gpu_layers = pl;
      prior_req.gpu_experts_per_layer = pe;
      prior_req.kv_full_precision_rows = ps;
      prior_req.order = po;
      prior_req.cold_path = pc;
      prior_req.borrow_target = pb;
      prior_req.rows_per_pass = pr;
      prior_req.current_candidate_id = std::nullopt;
      prior_req.source_layout = std::nullopt;
      if (prov.main_model_memory) obs.prior_main_model_memory = prov.main_model_memory(prior_req);
      if (prov.seq_size) obs.prior_seq_size = prov.seq_size(prior_req);
      if (has_mtp && prov.mtp_quote) obs.prior_mtp_quote = prov.mtp_quote(prior_req);
      if (prov.drafter_quote) {
        for (int id : drafters) {
          if (auto dq = prov.drafter_quote(id, prior_req)) obs.prior_drafter_quotes[id] = std::move(*dq);
        }
      }
      if (has_ple && prov.ple_quote) obs.prior_ple_quote = prov.ple_quote(prior_req);
      if (has_vision && prov.vision_quote) obs.prior_vision_quote = prov.vision_quote(prior_req);
    }
  }
  return obs;
}

inline plan::MemoryTable::ObservedSizing observe_for_requests(
    const FakeSizingProvider& prov, const std::vector<plan::QuoteRequest>& reqs,
    const std::vector<plan::MemoryEntry>& entries = {}, const std::vector<int>& demoted = {},
    const std::optional<flyx_seq_layout>& support_layout = std::nullopt) {
  plan::MemoryTable::ObservedSizing out;
  if (prov.weight_buffer_slots) out.weight_buffer_slots = prov.weight_buffer_slots();
  if (prov.supported_candidates) {
    out.has_supported_candidates = true;
    const flyx_seq_layout lay =
        support_layout.has_value() ? *support_layout : (reqs.empty() ? flyx_seq_layout{} : reqs.front().layout);
    out.supported_candidates = prov.supported_candidates(lay);
  }
  out.candidates.reserve(reqs.size());
  for (const auto& r : reqs) {
    out.candidates.push_back(observe_candidate(prov, r, entries, demoted));
  }
  return out;
}

inline plan::MemoryTable::ObservedSizing observe_for_load(
    const FakeSizingProvider& prov, const plan::MemoryTable::CandidatesToQuote& opts,
    const flyx_seq_layout& base_layout, const std::vector<plan::MemoryEntry>& entries = {},
    const std::vector<int>& demoted = {}) {
  std::vector<int> merged_demoted = demoted;
  for (int id : opts.demoted_drafters) {
    if (std::find(merged_demoted.begin(), merged_demoted.end(), id) == merged_demoted.end()) {
      merged_demoted.push_back(id);
    }
  }
  auto reqs = plan::MemoryTable::make_quote_requests(opts, base_layout);
  if (prov.supported_candidates) {
    if (const auto sup = prov.supported_candidates(base_layout)) {
      for (const auto& s : *sup) {
        reqs.push_back(s);
        plan::QuoteRequest overlaid = s;
        overlaid.committed_sessions = opts.committed_sessions;
        overlaid.pre_open = opts.pre_open;
        overlaid.return_bytes = opts.return_bytes;
        overlaid.borrow_target = opts.borrow_target;
        overlaid.current_candidate_id = opts.current_candidate_id;
        overlaid.source_layout = opts.source_layout;
        overlaid.layer_residency = opts.layer_residency;
        overlaid.device_positions_per_cache = opts.device_positions_per_cache;
        overlaid.copy_host_per_cache = opts.copy_host_per_cache;
        reqs.push_back(std::move(overlaid));
      }
    }
  }
  return observe_for_requests(prov, reqs, entries, merged_demoted, base_layout);
}

// Test-only wrapper around pure plan::MemoryTable that materializes plain-data
// ObservedSizing from FakeSizingProvider before invoking MemoryTable methods.
struct ObservedMemoryTable {
  FakeSizingProvider prov;
  std::vector<int> demoted_ids;
  plan::MemoryTable mt;
  mutable plan::MemoryTable::ObservedSizing cached_obs;

  explicit ObservedMemoryTable(FakeSizingProvider p = {}, std::vector<plan::MemoryEntry> entries = {},
                               plan::MemorySizeCalculator shape = {}, std::vector<int> demoted = {},
                               bool shadow_only = false)
      : prov(std::move(p)),
        demoted_ids(demoted),
        mt(plan::MemoryTable::ObservedSizing{}, std::move(entries), std::move(shape), std::move(demoted),
           shadow_only) {}

  operator plan::MemoryTable&() { return mt; }
  operator const plan::MemoryTable&() const { return mt; }
  plan::MemoryTable* operator&() { return &mt; }
  const plan::MemoryTable* operator&() const { return &mt; }
  plan::MemoryTable* get() { return &mt; }
  const plan::MemoryTable* get() const { return &mt; }

  std::optional<plan::MemoryNeeded> memory_needed(
      const plan::QuoteRequest& req, const std::optional<plan::MemoryTable::AvailableMemory>& snap,
      std::string* refuse_reason = nullptr,
      const std::optional<plan::MemoryTable::AvailableMemory>* post_snap = nullptr) const {
    auto fresh = observe_for_requests(prov, {req}, mt.entries(), demoted_ids, req.layout);
    cached_obs.weight_buffer_slots = fresh.weight_buffer_slots;
    cached_obs.has_supported_candidates = fresh.has_supported_candidates;
    cached_obs.supported_candidates = fresh.supported_candidates;
    for (auto& cand : fresh.candidates) {
      bool replaced = false;
      for (auto& existing : cached_obs.candidates) {
        const auto& a = existing.request;
        const auto& b = cand.request;
        if (a.gpu_layers == b.gpu_layers && a.gpu_experts_per_layer == b.gpu_experts_per_layer &&
            a.rows_per_pass == b.rows_per_pass && a.kv_full_precision_rows == b.kv_full_precision_rows &&
            a.order == b.order && a.cold_path == b.cold_path && a.borrow_target == b.borrow_target &&
            a.committed_sessions == b.committed_sessions && a.pre_open == b.pre_open &&
            a.current_candidate_id == b.current_candidate_id && a.layout.max_ctx == b.layout.max_ctx &&
            a.layout.device_positions == b.layout.device_positions && a.layout.method == b.layout.method &&
            a.layout.method_arg == b.layout.method_arg && a.layout.copy_host == b.layout.copy_host &&
            a.layout.strata_from == b.layout.strata_from) {
          existing = std::move(cand);
          replaced = true;
          break;
        }
      }
      if (!replaced) cached_obs.candidates.push_back(std::move(cand));
    }
    mt.set_observed_sizing(cached_obs);
    return mt.memory_needed(req, snap, refuse_reason, post_snap);
  }
  std::optional<plan::MemoryNeeded> memory_needed(const plan::QuoteRequest& req,
                                                  std::string* refuse_reason = nullptr) const {
    const auto snap = prov.resource_snapshot ? prov.resource_snapshot() : std::nullopt;
    return memory_needed(req, snap, refuse_reason, nullptr);
  }
  std::optional<plan::MemoryNeeded> quote_for_load(
      const plan::MemoryTable::CandidatesToQuote& opts, const flyx_seq_layout& base_layout,
      const std::optional<plan::MemoryTable::AvailableMemory>& snap, std::string* refuse_reason = nullptr,
      const std::optional<plan::MemoryTable::AvailableMemory>* post_snap = nullptr) const {
    cached_obs = observe_for_load(prov, opts, base_layout, mt.entries(), demoted_ids);
    mt.set_observed_sizing(cached_obs);
    return mt.quote_for_load(opts, base_layout, snap, refuse_reason, post_snap);
  }
  void prepare_load_sizing(const plan::MemoryTable::CandidatesToQuote& opts,
                           const flyx_seq_layout& base_layout) const {
    cached_obs = observe_for_load(prov, opts, base_layout, mt.entries(), demoted_ids);
    mt.set_observed_sizing(cached_obs);
  }
  std::optional<int> weight_buffer_slots() const { return mt.weight_buffer_slots(); }
  bool check_layer_ready(const plan::MemoryNeeded::CandidateQuote& winner,
                         const std::optional<plan::MemoryTable::AvailableMemory>& live_snap,
                         const std::vector<bool>& layer_ready_facts,
                         std::optional<int> staging_buffer_slots,
                         std::string* refuse_reason = nullptr) const {
    return mt.check_layer_ready(winner, live_snap, layer_ready_facts, staging_buffer_slots, refuse_reason);
  }
  bool check_layer_ready(const plan::MemoryNeeded::CandidateQuote& winner,
                         const std::optional<plan::MemoryTable::AvailableMemory>& live_snap,
                         const std::vector<bool>& layer_ready_facts,
                         std::string* refuse_reason = nullptr) const {
    return mt.check_layer_ready(winner, live_snap, layer_ready_facts,
                                prov.weight_buffer_slots ? prov.weight_buffer_slots() : std::nullopt,
                                refuse_reason);
  }
  template <class... Args>
  auto admit_plan(Args&&... args) const {
    return mt.admit_plan(std::forward<Args>(args)...);
  }
  uint64_t current_quote_version() const { return mt.current_quote_version(); }
  const std::vector<plan::MemoryEntry>& entries() const { return mt.entries(); }
};

}  // namespace flyx::test
