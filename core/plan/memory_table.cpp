// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Frozen conservative interim byte-quote builder plus the full L2 matrix
// (see memory_table.h): unified layer-by-expert cells, MTP tail rows with
// two-bill accounting, independent external-drafter sub-matrices, KV cells
// that are never borrowable, PLE/vision tables across all four tiers, and
// on-demand re-quoting. All capacity bytes come from backend ABI quotes;
// core never sums raw weight bytes.
#include "core/plan/memory_table.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace flyx::plan {

std::string percent_encode_borrow(const std::string& raw) {
  std::string out;
  out.reserve(raw.size());
  char hex[4];
  for (unsigned char c : raw) {
    if (c == '%') {
      out += "%25";
    } else if (c == '/') {
      out += "%2F";
    } else if (c < 0x20 || c >= 0x7F) {
      std::snprintf(hex, sizeof(hex), "%%%02X", c);
      out += hex;
    } else {
      out += char(c);
    }
  }
  return out;
}

std::optional<std::string> percent_decode_borrow(const std::string& encoded) {
  std::string out;
  for (size_t i = 0; i < encoded.size();) {
    if (encoded[i] == '%') {
      if (i + 2 >= encoded.size()) return std::nullopt;
      auto hexval = [](char h) -> int {
        if (h >= '0' && h <= '9') return h - '0';
        if (h >= 'A' && h <= 'F') return h - 'A' + 10;
        if (h >= 'a' && h <= 'f') return h - 'a' + 10;
        return -1;
      };
      const int hi = hexval(encoded[i + 1]), lo = hexval(encoded[i + 2]);
      if (hi < 0 || lo < 0) return std::nullopt;
      out += char(hi * 16 + lo);
      i += 3;
    } else {
      out += encoded[i++];
    }
  }
  return out;
}

std::string format_candidate_id(int gpu_layers, int gpu_experts_per_layer, int device_positions,
                                int hosted_copies, int kv_full_precision_rows, PrefillOrder order,
                                ColdExpertPath cold_path, const std::optional<std::string>& borrow_target,
                                int rows_per_pass) {
  char base[160];
  std::snprintf(base, sizeof(base), "L%d/E%d/D%d/H%d/S%d", gpu_layers, gpu_experts_per_layer, device_positions,
                hosted_copies, kv_full_precision_rows);
  std::string out = base;
  if (order == PrefillOrder::layer_by_layer) out += "/Olayer_by_layer";
  if (cold_path == ColdExpertPath::gpu_and_cpu) {
    out += "/Pgpu_and_cpu";
  } else if (cold_path == ColdExpertPath::cpu) {
    out += "/Pcpu";
  }
  if (borrow_target) out += "/B" + percent_encode_borrow(*borrow_target);
  char suffix[64];
  std::snprintf(suffix, sizeof(suffix), "/R%d", rows_per_pass);
  return out + suffix;
}

namespace {

bool split_seq_host_bytes(const flyx_seq_size& seq, uint64_t* sess_pinned, uint64_t* sess_pageable,
                          std::string* refuse_reason) {
  if (seq.pinned > seq.host) {
    if (refuse_reason) *refuse_reason = "inconsistent backend seq_size: pinned exceeds host";
    return false;
  }
  *sess_pinned = seq.pinned;
  *sess_pageable = seq.host - seq.pinned;
  return true;
}

bool validate_quote_request_common(const InterimQuoteRequest& req, std::string* refuse_reason) {
  auto fail = [&](const char* msg) {
    if (refuse_reason) *refuse_reason = msg;
    return false;
  };
  if (req.layout.max_ctx <= 0) return fail("invalid layout max_ctx <= 0: session context must be positive");
  if (req.committed_sessions < 0) return fail("negative committed_sessions");
  if (req.current_candidate_id && req.current_candidate_id->empty()) return fail("invalid empty current_candidate_id");
  return true;
}

}  // namespace

std::optional<MemoryNeeded> interim_memory_needed(uint64_t epoch, const InterimBackend& backend,
                                                  const InterimQuoteRequest& req, std::string* refuse_reason) {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (!validate_quote_request_common(req, refuse_reason)) return std::nullopt;
  if (req.rows_per_pass <= 0) return refuse("no legal rows_per_pass enumerated for candidate");
  if (!backend.estimate_load || !backend.seq_size || !backend.memory) return refuse("no backend quote entry");
  const std::optional<flyx_load_estimate> est = backend.estimate_load();
  if (!est) return refuse("no estimate_load quote: weights bytes unknown, never guessed");
  const std::optional<flyx_seq_size> seq = backend.seq_size(req.layout);
  if (!seq) return refuse("no seq_size quote: session bytes unknown, never guessed");
  const std::optional<flyx_memory_info> mem = backend.memory();
  if (!mem) return refuse("no memory quote: device room unknown, never unbounded");
  std::vector<MemoryNeeded::Workspace> workspace;
  if (backend.workspace_quotes) {
    const auto quotes = backend.workspace_quotes();
    if (!quotes) return refuse("no workspace quote: pass buffers unknown, never 0");
    workspace = *quotes;
  } else {
    return refuse("no workspace quote: pass buffers unknown, never 0");
  }
  uint64_t workspace_bytes = 0;
  bool have_workspace = false;
  for (const auto& w : workspace) {
    if (w.rows_per_pass == req.rows_per_pass) {
      workspace_bytes = w.bytes;
      have_workspace = true;
      break;
    }
  }
  if (!have_workspace) return refuse("no workspace quote for requested rows: unknown, never 0");
  std::optional<uint64_t> pinned_budget;
  std::optional<uint64_t> total_host_budget;
  if (backend.host_pinned) {
    if (const auto pinned = backend.host_pinned()) {
      const uint64_t usage = pinned->first, cap = pinned->second;
      std::optional<uint64_t> os_room;
      if (backend.os_host_room) os_room = backend.os_host_room();
      if (cap == 0) {
        if (os_room) {
          pinned_budget = *os_room;
          total_host_budget = *os_room;
        } else {
          pinned_budget = UINT64_MAX;
          total_host_budget = std::nullopt;
        }
      } else {
        const uint64_t cap_room = cap > usage ? cap - usage : 0;
        if (os_room) {
          pinned_budget = std::min(cap_room, *os_room);
          total_host_budget = *os_room;
        } else {
          pinned_budget = cap_room;
          total_host_budget = std::nullopt;
        }
      }
    }
  }
  std::optional<uint64_t> pageable_budget;
  if (backend.host_pageable_room) {
    if (const auto pg = backend.host_pageable_room()) pageable_budget = *pg;
  }
  const uint64_t cand_device = est->weights_bytes;
  const uint64_t cand_pinned = est->offload_pinned_bytes;
  const uint64_t cand_pageable = est->offload_pageable_bytes;
  const uint64_t sess_device = seq->device;
  uint64_t sess_pinned = 0;
  uint64_t sess_pageable = 0;
  if (!split_seq_host_bytes(*seq, &sess_pinned, &sess_pageable, refuse_reason)) return std::nullopt;
  if (sess_pinned > 0 && !pinned_budget)
    return refuse("no host budget quote: pinned host room unknown, never unbounded");
  if (sess_pageable > 0 && !pageable_budget)
    return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
  if ((cand_pinned > 0 || sess_pinned > 0) && !pinned_budget)
    return refuse("no host budget quote: pinned host room unknown, never unbounded");
  if ((cand_pageable > 0 || sess_pageable > 0) && !pageable_budget)
    return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
  std::optional<double> link_rate;
  if (backend.link_rate_bytes_per_ms) link_rate = backend.link_rate_bytes_per_ms();
  const int effective_switch = seq->strata_from;
  if (effective_switch < 0) return refuse("invalid backend seq_size strata_from < 0");
  const std::string new_id =
      format_candidate_id(req.gpu_layers, req.gpu_experts_per_layer, seq->device_positions, seq->copies,
                          effective_switch, req.order, req.cold_path, req.borrow_target, req.rows_per_pass);
  std::optional<uint64_t> download_bytes;
  std::optional<uint64_t> upload_bytes;
  const bool identical = req.current_candidate_id.has_value() && *req.current_candidate_id == new_id;
  if (identical) {
    download_bytes = 0;
    upload_bytes = 0;
  } else if (backend.move_bytes) {
    if (const auto quoted = backend.move_bytes(req)) {
      download_bytes = quoted->first;
      upload_bytes = quoted->second;
    } else {
      download_bytes = std::nullopt;
      upload_bytes = std::nullopt;
    }
  } else {
    download_bytes = std::nullopt;
    upload_bytes = std::nullopt;
  }
  const bool known_move = (download_bytes && *download_bytes > 0) || (upload_bytes && *upload_bytes > 0);
  if (known_move && (!link_rate || !(*link_rate > 0))) return refuse("no measured link rate: transfer unknown");
  if (backend.plan_facts) (void)backend.plan_facts();
  if (backend.expert_cold_routes) (void)backend.expert_cold_routes(req.rows_per_pass);

  MemoryNeeded out;
  out.epoch = epoch;
  out.free_vram = mem->free;
  out.pinned_host_budget = pinned_budget;
  out.pageable_host_budget = pageable_budget;
  out.total_host_budget = total_host_budget;
  out.workspace = workspace;
  MemoryNeeded::CandidateQuote qc;
  qc.candidate_id = new_id;
  qc.epoch = epoch;
  qc.rows_per_pass = req.rows_per_pass;
  qc.workspace_bytes = workspace_bytes;
  qc.device_bytes = cand_device;
  qc.host_pinned_bytes = cand_pinned;
  qc.host_pageable_bytes = cand_pageable;
  qc.session.device_bytes = sess_device;
  qc.session.host_pinned_bytes = sess_pinned;
  qc.session.host_pageable_bytes = sess_pageable;
  qc.qsa_round_bytes = seq->qsa_round_bytes;
  qc.qsa_prompt_bytes = seq->qsa_prompt_bytes;
  qc.qsa_decode_traffic = MemoryNeeded::CandidateQuote::TrafficTerm{
      seq->qsa_round_bytes, MemoryNeeded::CandidateQuote::TrafficPhase::decode,
      MemoryNeeded::CandidateQuote::TrafficUnit::bytes_per_row,
      MemoryNeeded::CandidateQuote::TrafficSource::estimate, ""};
  qc.qsa_prefill_traffic = MemoryNeeded::CandidateQuote::TrafficTerm{
      seq->qsa_prompt_bytes, MemoryNeeded::CandidateQuote::TrafficPhase::prefill,
      MemoryNeeded::CandidateQuote::TrafficUnit::bytes_per_row,
      MemoryNeeded::CandidateQuote::TrafficSource::estimate, ""};
  qc.download_bytes = download_bytes;
  qc.upload_bytes = upload_bytes;
  qc.return_bytes = req.return_bytes;
  qc.max_ctx = req.layout.max_ctx;
  qc.kv_storage_method = req.layout.method;
  qc.kv_storage_method_argument = req.layout.method_arg;
  qc.kv_copy_host = req.layout.copy_host;
  qc.committed_sessions = req.committed_sessions;
  qc.pre_open = req.pre_open;
  qc.gpu_layers = req.gpu_layers;
  qc.gpu_experts_per_layer = req.gpu_experts_per_layer;
  qc.device_positions = seq->device_positions;
  qc.hosted_copies = seq->copies;
  qc.kv_full_precision_rows = effective_switch;
  qc.order = req.order;
  qc.cold_path = req.cold_path;
  qc.borrow_target = req.borrow_target;
  qc.source_candidate_id = req.current_candidate_id;
  qc.quote_id = qc.canonical_quote_id();
  out.candidates = {qc};
  return out;
}

std::string MemoryNeeded::CandidateQuote::canonical_quote_id() const {
  std::vector<int> sorted_drafters;
  sorted_drafters.reserve(drafter_traffic.size());
  for (const auto& d : drafter_traffic) sorted_drafters.push_back(d.drafter_id);
  std::sort(sorted_drafters.begin(), sorted_drafters.end());
  sorted_drafters.erase(std::unique(sorted_drafters.begin(), sorted_drafters.end()), sorted_drafters.end());
  std::string out = "Q|C" + std::to_string(max_ctx) + "|KV" + std::to_string(kv_storage_method) + ":" +
                    std::to_string(kv_storage_method_argument) + ":" + std::to_string(kv_copy_host) + "|N" +
                    std::to_string(committed_sessions) + "|PO" + (pre_open ? "1" : "0") + "|RF" +
                    (return_bytes.has_value() ? std::to_string(*return_bytes) : std::string("none")) + "|M";
  if (sorted_drafters.empty()) {
    out += "none";
  } else {
    for (size_t i = 0; i < sorted_drafters.size(); ++i) {
      if (i > 0) out += ',';
      out += std::to_string(sorted_drafters[i]);
    }
  }
  out += "|SRC" + (source_candidate_id.has_value() ? ("v:" + percent_encode_borrow(*source_candidate_id))
                                                 : std::string("none"));
  out += "|ID" + candidate_id;
  return out;
}

std::optional<MemoryNeeded::CandidateQuote::AdmissionNeed> MemoryNeeded::CandidateQuote::required_admission(
    std::string* refuse_reason, std::optional<int> override_sessions) const {
  auto refuse = [&](const std::string& msg) -> std::optional<AdmissionNeed> {
    if (refuse_reason) *refuse_reason = msg;
    return std::nullopt;
  };
  auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
  };
  auto sat_mul = [](uint64_t a, uint64_t b) -> uint64_t {
    if (a == 0 || b == 0) return 0;
    return a > UINT64_MAX / b ? UINT64_MAX : a * b;
  };
  if (committed_sessions < 0) return refuse("negative quote committed_sessions");
  if (override_sessions && *override_sessions < 0) return refuse("negative override_sessions");
  const int effective_sessions = override_sessions.value_or(committed_sessions);
  AdmissionNeed out;
  if (pre_open) {
    if (effective_sessions < 1) return refuse("pre-open quote missing committed_sessions >= 1");
    if (max_ctx <= 0) return refuse("pre-open quote missing max_ctx");
    if (!return_bytes.has_value() || *return_bytes == 0)
      return refuse("pre-open quote missing return_bytes fence");
    const uint64_t sessions = uint64_t(effective_sessions);
    out.session_device = sat_mul(session.device_bytes, sessions);
    out.session_pinned = sat_mul(session.host_pinned_bytes, sessions);
    out.session_pageable = sat_mul(session.host_pageable_bytes, sessions);
    out.quoted_context_bytes = sat_add(sat_add(out.session_device, out.session_pinned), out.session_pageable);
    if (out.quoted_context_bytes == 0) return refuse("pre-open quote missing session context bytes");
    out.return_fence = *return_bytes;
  } else {
    const uint64_t sessions = effective_sessions == 0 ? 1ull : uint64_t(effective_sessions);
    out.session_device = sat_mul(session.device_bytes, sessions);
    out.session_pinned = sat_mul(session.host_pinned_bytes, sessions);
    out.session_pageable = sat_mul(session.host_pageable_bytes, sessions);
    out.quoted_context_bytes = sat_add(sat_add(out.session_device, out.session_pinned), out.session_pageable);
    out.return_fence = return_bytes.value_or(0);
  }
  out.device_admission = sat_add(sat_add(device_bytes, out.session_device), workspace_bytes);
  out.device_total = sat_add(out.device_admission, out.return_fence);
  out.pinned = sat_add(host_pinned_bytes, out.session_pinned);
  out.pageable = sat_add(host_pageable_bytes, out.session_pageable);
  return out;
}

namespace {

void sync_ledger_epoch(uint64_t current_epoch, uint64_t* ledger_epoch,
                       std::map<std::string, MemoryNeeded::CandidateQuote>* ledger) {
  if (*ledger_epoch != current_epoch) {
    ledger->clear();
    *ledger_epoch = current_epoch;
  }
}

std::optional<MemoryNeeded::CandidateQuote> resolve_from_ledger(
    const MemoryTable& table, uint64_t quote_epoch, const std::string& quote_id, uint64_t* ledger_epoch,
    std::map<std::string, MemoryNeeded::CandidateQuote>* ledger, std::string* refuse_reason) {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded::CandidateQuote> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (!table.refresh_epoch(refuse_reason)) return std::nullopt;
  sync_ledger_epoch(table.epoch(), ledger_epoch, ledger);
  if (quote_epoch != table.epoch()) {
    return refuse("stale quote epoch: quote at " + std::to_string(quote_epoch) + ", table at " +
                  std::to_string(table.epoch()));
  }
  if (quote_id.empty()) return refuse("empty quote_id");
  const auto it = ledger->find(quote_id);
  if (it == ledger->end()) return refuse("unknown quote_id: not issued by L2 at current epoch");
  return it->second;
}

}  // namespace

void InterimMemoryTable::sync_issued_quotes_epoch() const {
  sync_ledger_epoch(epoch_, &issued_quotes_epoch_, &issued_quotes_);
}

std::optional<MemoryNeeded::CandidateQuote> InterimMemoryTable::resolve_quote(
    uint64_t quote_epoch, const std::string& quote_id, std::string* refuse_reason) const {
  return resolve_from_ledger(*this, quote_epoch, quote_id, &issued_quotes_epoch_, &issued_quotes_, refuse_reason);
}

std::optional<MemoryNeeded> InterimMemoryTable::memory_needed(const InterimQuoteRequest& req,
                                                              std::string* refuse_reason) const {
  sync_issued_quotes_epoch();
  auto quoted = interim_memory_needed(epoch_, backend_, req, refuse_reason);
  if (!quoted) return std::nullopt;
  const auto& qc = quoted->candidates.front();
  if (const auto it = issued_quotes_.find(qc.quote_id); it != issued_quotes_.end() && it->second != qc) {
    advance_epoch();
    sync_issued_quotes_epoch();
    if (refuse_reason)
      *refuse_reason = "bill content changed for identical quote_id at same epoch: epoch advanced, re-quote required";
    return std::nullopt;
  }
  issued_quotes_[qc.quote_id] = qc;
  return quoted;
}

std::optional<MemoryNeeded> InterimMemoryTable::memory_needed_many(const std::vector<InterimQuoteRequest>& reqs,
                                                                   std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (reqs.empty()) return refuse("no candidate requests to quote");
  sync_issued_quotes_epoch();
  MemoryNeeded merged;
  merged.epoch = epoch_;
  std::map<std::string, MemoryNeeded::CandidateQuote> batch_quotes;
  std::string last_reason;
  bool any = false;
  for (const auto& req : reqs) {
    std::string reason;
    auto one = interim_memory_needed(epoch_, backend_, req, &reason);
    if (!one) {
      last_reason = reason;
      continue;
    }
    const auto& qc = one->candidates.front();
    if (const auto it = issued_quotes_.find(qc.quote_id); it != issued_quotes_.end() && it->second != qc) {
      advance_epoch();
      sync_issued_quotes_epoch();
      return refuse("bill content changed for identical quote_id at same epoch: epoch advanced, re-quote required");
    }
    if (const auto it = batch_quotes.find(qc.quote_id); it != batch_quotes.end() && it->second != qc) {
      advance_epoch();
      sync_issued_quotes_epoch();
      return refuse("bill content changed for identical quote_id at same epoch: epoch advanced, re-quote required");
    }
    batch_quotes[qc.quote_id] = qc;
    if (!any) {
      merged = std::move(*one);
      any = true;
    } else {
      merged.candidates.push_back(qc);
      for (const auto& w : one->workspace) {
        const bool known = std::any_of(merged.workspace.begin(), merged.workspace.end(),
                                       [&](const MemoryNeeded::Workspace& v) {
                                         return v.rows_per_pass == w.rows_per_pass;
                                       });
        if (!known) merged.workspace.push_back(w);
      }
    }
  }
  if (!any) return refuse(last_reason.empty() ? "no quotable candidate" : last_reason);
  for (const auto& c : merged.candidates) {
    issued_quotes_[c.quote_id] = c;
  }
  return merged;
}

int new_planner_prefill_cap(int backend_max_rows, int fit_ctx, int base_rows, int align_rows) {
  const int backend_cap = backend_max_rows > 0 ? backend_max_rows : INT32_MAX;
  if (fit_ctx <= 0) return 0;
  const int64_t a = std::max(1, align_rows);
  const int64_t b = base_rows > 0 ? int64_t(base_rows) : a;
  const int64_t g = std::gcd(a, b);
  const int64_t step = a / g * b;
  if (step <= 0 || step > INT32_MAX) return 0;
  const int64_t cap = std::min<int64_t>(backend_cap, fit_ctx);
  if (cap < step) return 0;
  return int(cap / step * step);
}

// Full L2 matrix: structural checks, two-bill MTP, drafter independence,
// dual host ceilings, legal widths, enumeration, and on-demand re-quoting.
// All bytes are backend-quoted; missing quotes refuse naming the resource.

std::optional<std::string> MemoryTable::check_entry(const MemoryEntry& e) {
  if (e.kind == MemoryEntry::Kind::kv_cell && e.borrowable)
    return std::string("KV cells are never borrowable: layer ") + std::to_string(e.layer);
  if (e.kind == MemoryEntry::Kind::drafter_cell && e.drafter_id < 0)
    return std::string("external drafter cell must carry a drafter id");
  if ((e.kind == MemoryEntry::Kind::moe_expert || e.kind == MemoryEntry::Kind::dense_row ||
       e.kind == MemoryEntry::Kind::mtp_tail) &&
      e.drafter_id >= 0)
    return std::string("target weight roles never live in a drafter scope");
  if (e.drafter_id >= 0 && !e.demotable)
    return std::string("external drafter cell must be marked demotable while target layers never are");
  if (e.drafter_id < 0 && e.demotable) return std::string("target layers are never demoted or dropped");
  if (e.kind == MemoryEntry::Kind::dense_row && e.expert != -1)
    return std::string("dense layers are single-column rows (expert == -1)");
  if (e.kind == MemoryEntry::Kind::table_cell && e.table < 0)
    return std::string("PLE/vision table cell must carry a table id");
  if (e.kind == MemoryEntry::Kind::mtp_tail && e.drafter_id >= 0)
    return std::string("MTP tail rows belong to the target matrix, never a drafter");
  if (e.layer_group < 0) return std::string("negative layer group");
  if ((e.kind == MemoryEntry::Kind::moe_expert || e.kind == MemoryEntry::Kind::dense_row ||
       e.kind == MemoryEntry::Kind::mtp_tail || e.kind == MemoryEntry::Kind::kv_cell ||
       e.kind == MemoryEntry::Kind::drafter_cell) &&
      e.layer < 0)
    return std::string("layer-indexed cell must carry layer >= 0");
  if (e.kind == MemoryEntry::Kind::moe_expert && e.expert < 0)
    return std::string("MoE expert cell must carry expert >= 0");
  return std::nullopt;
}

bool MemoryEntry::valid(std::string* reason) const {
  if (const auto bad = MemoryTable::check_entry(*this)) {
    if (reason) *reason = *bad;
    return false;
  }
  return true;
}

std::optional<std::string> MemoryTable::check_entries(const std::vector<MemoryEntry>& entries) {
  for (const auto& e : entries) {
    if (const auto bad = check_entry(e)) return bad;
  }
  std::string why;
  if (!drafter_independent(entries, &why)) return why;
  // MTP tail rows are the target matrix last rows: no target non-MTP *weight*
  // row past the first MTP row. A kv_cell on an MTP row is explicitly allowed.
  int mtp_first = INT32_MAX;
  for (const auto& e : entries) {
    if (e.drafter_id >= 0) continue;
    if (e.kind == MemoryEntry::Kind::mtp_tail) mtp_first = std::min(mtp_first, e.layer);
  }
  if (mtp_first != INT32_MAX) {
    for (const auto& e : entries) {
      if (e.drafter_id >= 0) continue;
      if (e.layer < mtp_first) continue;
      if (e.kind == MemoryEntry::Kind::mtp_tail) continue;
      if (e.kind == MemoryEntry::Kind::kv_cell) continue;
      return std::string("MTP tail rows must be the matrix last rows");
    }
  }
  // Duplicate coordinates within one model scope are rejected; distinct
  // scopes (different drafter_id) may each hold their own (layer, expert).
  for (size_t i = 0; i < entries.size(); ++i) {
    for (size_t j = i + 1; j < entries.size(); ++j) {
      const auto& a = entries[i];
      const auto& b = entries[j];
      if (a.drafter_id != b.drafter_id) continue;
      if (a.kind == b.kind && a.layer == b.layer && a.expert == b.expert && a.table == b.table)
        return std::string("duplicate matrix cell in one model scope");
    }
  }
  return std::nullopt;
}

MemoryTable::MtpBills MemoryTable::mtp_bills(uint64_t context_bytes, uint64_t predict_bytes_per_depth,
                                             int speculative_depth) {
  MtpBills out;
  // Prefill runs MTP context/KV updates after every pass and no draft-predict
  // steps (no DRAFT nodes in the prefill program): zero predict work.
  out.prefill_kv_bytes = context_bytes;
  out.prefill_predict_bytes = 0;
  // Decode runs both at the speculative depth.
  out.decode_kv_bytes = context_bytes;
  const int depth = std::max(0, speculative_depth);
  out.decode_predict_bytes =
      depth > 0 && predict_bytes_per_depth > 0
          ? (predict_bytes_per_depth > UINT64_MAX / uint64_t(depth) ? UINT64_MAX
                                                                     : predict_bytes_per_depth * uint64_t(depth))
          : 0;
  return out;
}

bool MemoryTable::drafter_independent(const std::vector<MemoryEntry>& entries, std::string* reason) {
  // Model-scoped independence: distinct models (different drafter_id) each
  // hold their own coordinates. Only scope violations are rejected here:
  // drafter cells in the target scope and target weights in a drafter scope.
  (void)reason;
  for (const auto& e : entries) {
    if (e.kind == MemoryEntry::Kind::drafter_cell && e.drafter_id < 0) return false;
    if ((e.kind == MemoryEntry::Kind::moe_expert || e.kind == MemoryEntry::Kind::dense_row ||
         e.kind == MemoryEntry::Kind::mtp_tail) &&
        e.drafter_id >= 0)
      return false;
  }
  return true;
}

bool MemoryTable::ple_fits(uint64_t bytes, bool is_pageable, std::optional<uint64_t> pinned_room,
                            std::optional<uint64_t> pageable_room, std::optional<uint64_t> total_room,
                            std::string* reason) {
  auto refuse = [&](const std::string& msg) {
    if (reason) *reason = msg;
    return false;
  };
  if (bytes == 0) return true;
  if (!is_pageable) {
    // A non-pageable PLE table is bounded by both pinned and pageable
    // ceilings (ResidencyFitter HostRoom): pageable RAM cannot take back what
    // a pinned spill needs, and a cgroup reclaim ceiling binds both.
    if (!pinned_room) return refuse("no host budget quote: pinned host room unknown, never unbounded");
    if (!pageable_room)
      return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
    if (*pinned_room != UINT64_MAX && bytes > *pinned_room)
      return refuse("PLE table over pinned host budget: non-pageable table bounded by pinned ceiling");
    if (*pageable_room != UINT64_MAX && bytes > *pageable_room)
      return refuse("PLE table over pageable host budget: non-pageable table bounded by pageable ceiling");
    if (total_room && *total_room != UINT64_MAX && bytes > *total_room)
      return refuse("PLE table over OS combined host budget");
    return true;
  }
  if (!pageable_room) return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
  if (*pageable_room != UINT64_MAX && bytes > *pageable_room)
    return refuse("PLE table over pageable host budget");
  if (total_room && *total_room != UINT64_MAX && bytes > *total_room)
    return refuse("PLE table over OS combined host budget");
  return true;
}

std::vector<int> MemoryTable::legal_widths(int base_rows, int align_rows, int max_rows) {
  if (base_rows <= 0 || max_rows <= 0) return {};
  const int64_t a = std::max<int64_t>(1, align_rows);
  const int64_t b = base_rows;
  const int64_t g = std::gcd(a, b);
  const int64_t step = a / g * b;
  if (step <= 0 || step > INT32_MAX || step > max_rows) return {};
  std::vector<int> out;
  for (int64_t r = step; r <= max_rows; r += step) out.push_back(int(r));
  return out;
}

std::vector<InterimQuoteRequest> MemoryTable::enumerate_requests(const EnumerateOptions& opts,
                                                                 const flyx_seq_layout& base_layout) const {
  std::vector<InterimQuoteRequest> out;
  if (opts.gpu_layers.empty() || opts.gpu_experts.empty()) return out;
  if (opts.orders.empty() || opts.paths.empty() || opts.kv_rows.empty()) return out;
  const std::vector<int> widths = legal_widths(opts.base_rows, opts.align_rows, opts.max_rows);
  if (widths.empty()) return out;
  for (int gl : opts.gpu_layers) {
    for (int ge : opts.gpu_experts) {
      for (int rows : widths) {
        for (PrefillOrder order : opts.orders) {
          for (ColdExpertPath path : opts.paths) {
            for (int kv : opts.kv_rows) {
              if (gl < 0 || ge < 0 || rows <= 0 || kv < 0) continue;
              InterimQuoteRequest req;
              req.layout = base_layout;
              req.layout.strata_from = kv;
              req.gpu_layers = gl;
              req.gpu_experts_per_layer = ge;
              req.rows_per_pass = rows;
              req.order = order;
              req.cold_path = path;
              req.kv_full_precision_rows = kv;
              req.committed_sessions = opts.committed_sessions;
              req.pre_open = opts.pre_open;
              req.borrow_target = opts.borrow_target;
              req.return_bytes = opts.return_bytes;
              out.push_back(req);
            }
          }
        }
      }
    }
  }
  return out;
}

std::optional<MemoryNeeded> MemoryTable::requote_if_stale(uint64_t quote_epoch, const InterimQuoteRequest& req,
                                                           std::string* refuse_reason) const {
  if (refuse_reason) refuse_reason->clear();
  if (is_current(quote_epoch) && default_model_set_matches()) return std::nullopt;
  return memory_needed(req, refuse_reason);
}

std::optional<MemoryNeeded> MemoryTable::requote_many_if_stale(
    uint64_t quote_epoch, const std::vector<InterimQuoteRequest>& reqs, std::string* refuse_reason) const {
  if (refuse_reason) refuse_reason->clear();
  if (is_current(quote_epoch) && default_model_set_matches()) return std::nullopt;
  return memory_needed_many(reqs, refuse_reason);
}

namespace {
// Structural bounds from the populated target matrix.
int target_weight_layers(const std::vector<MemoryEntry>& entries) {
  int top = -1;
  for (const auto& e : entries) {
    if (e.drafter_id >= 0) continue;
    if (e.kind != MemoryEntry::Kind::moe_expert && e.kind != MemoryEntry::Kind::dense_row &&
        e.kind != MemoryEntry::Kind::mtp_tail)
      continue;
    top = std::max(top, e.layer);
  }
  return top < 0 ? 0 : top + 1;
}
int target_max_experts(const std::vector<MemoryEntry>& entries) {
  int top = 0;
  for (const auto& e : entries) {
    if (e.drafter_id >= 0) continue;
    if (e.kind != MemoryEntry::Kind::moe_expert) continue;
    top = std::max(top, e.expert + 1);
  }
  return top;
}
uint64_t sat_add_u64(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
bool checked_add3_u64(uint64_t a, uint64_t b, uint64_t c, uint64_t* out) {
  if (a > UINT64_MAX - b) return false;
  const uint64_t ab = a + b;
  if (ab > UINT64_MAX - c) return false;
  *out = ab + c;
  return true;
}
std::vector<int> compute_active_drafters(const std::vector<MemoryEntry>& entries,
                                         const std::vector<int>& demoted) {
  std::vector<int> active;
  for (const auto& e : entries) {
    if (e.drafter_id < 0) continue;
    if (std::find(demoted.begin(), demoted.end(), e.drafter_id) != demoted.end()) continue;
    active.push_back(e.drafter_id);
  }
  std::sort(active.begin(), active.end());
  active.erase(std::unique(active.begin(), active.end()), active.end());
  return active;
}
bool has_positive_link_rate(const MemoryTable::Full::ResourceSnapshot& snapshot) {
  return snapshot.link_rate_bytes_per_ms.has_value() && std::isfinite(*snapshot.link_rate_bytes_per_ms) &&
         *snapshot.link_rate_bytes_per_ms > 0.0;
}
bool validate_traffic_term(const MemoryNeeded::CandidateQuote::TrafficTerm& term,
                           MemoryNeeded::CandidateQuote::TrafficPhase expected_phase, const char* wrong_phase_msg,
                           const char* wrong_unit_msg, const char* missing_scope_msg, std::string* refuse_reason) {
  if (term.phase != expected_phase) {
    if (refuse_reason) *refuse_reason = wrong_phase_msg;
    return false;
  }
  if (!term.applies) {
    if (term.bytes != 0) {
      if (refuse_reason) *refuse_reason = "contradictory traffic term: applies is false with nonzero bytes";
      return false;
    }
    if (term.source == MemoryNeeded::CandidateQuote::TrafficSource::measured && term.scope.empty()) {
      if (refuse_reason) *refuse_reason = missing_scope_msg;
      return false;
    }
    return true;
  }
  if (!MemoryNeeded::CandidateQuote::unit_valid_for_phase(term.unit, term.phase)) {
    if (refuse_reason) *refuse_reason = wrong_unit_msg;
    return false;
  }
  if (term.source == MemoryNeeded::CandidateQuote::TrafficSource::measured && term.scope.empty()) {
    if (refuse_reason) *refuse_reason = missing_scope_msg;
    return false;
  }
  return true;
}
bool validate_disk_read_term(const MemoryNeeded::CandidateQuote::DiskReadTerm& term,
                             MemoryNeeded::CandidateQuote::TrafficPhase expected_phase, const char* wrong_phase_msg,
                             const char* wrong_unit_msg, const char* missing_scope_msg, std::string* refuse_reason) {
  if (term.phase != expected_phase) {
    if (refuse_reason) *refuse_reason = wrong_phase_msg;
    return false;
  }
  if (term.read_bytes_per_ms.has_value() &&
      (!std::isfinite(*term.read_bytes_per_ms) || *term.read_bytes_per_ms <= 0.0)) {
    if (refuse_reason) *refuse_reason = "invalid PLE disk read rate: read_bytes_per_ms must be positive finite";
    return false;
  }
  if (!term.applies) {
    if (term.bytes != 0) {
      if (refuse_reason) *refuse_reason = "contradictory traffic term: applies is false with nonzero bytes";
      return false;
    }
    if (term.source == MemoryNeeded::CandidateQuote::TrafficSource::measured && term.scope.empty()) {
      if (refuse_reason) *refuse_reason = missing_scope_msg;
      return false;
    }
    return true;
  }
  if (!MemoryNeeded::CandidateQuote::unit_valid_for_phase(term.unit, term.phase)) {
    if (refuse_reason) *refuse_reason = wrong_unit_msg;
    return false;
  }
  if (term.source == MemoryNeeded::CandidateQuote::TrafficSource::measured && term.scope.empty()) {
    if (refuse_reason) *refuse_reason = missing_scope_msg;
    return false;
  }
  if (term.bytes > 0 && term.source != MemoryNeeded::CandidateQuote::TrafficSource::estimate &&
      (!term.read_bytes_per_ms.has_value() || !std::isfinite(*term.read_bytes_per_ms) ||
       *term.read_bytes_per_ms <= 0.0)) {
    if (refuse_reason)
      *refuse_reason = "missing PLE disk read rate: non-estimate disk reads require positive finite read_bytes_per_ms";
    return false;
  }
  return true;
}
bool needs_measured_link_rate(const MemoryNeeded::CandidateQuote::TrafficTerm& term) {
  return term.applies && term.bytes > 0 && term.source != MemoryNeeded::CandidateQuote::TrafficSource::estimate;
}
}  // namespace

std::optional<MemoryTable::Full::TargetCapacity> MemoryTable::Full::disjoint_from_load_estimate(
    const flyx_load_estimate& est, uint64_t mtp_device, uint64_t mtp_pinned, uint64_t mtp_pageable,
    uint64_t active_drafter_device, uint64_t active_drafter_pinned, uint64_t active_drafter_pageable,
    uint64_t ple_device, uint64_t ple_pinned, uint64_t ple_pageable, std::string* refuse_reason) {
  auto refuse = [&](const std::string& reason) -> std::optional<TargetCapacity> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (est.draft_weights_bytes > est.weights_bytes)
    return refuse("inconsistent load estimate: draft_weights_bytes exceeds weights_bytes");
  if (est.draft_weights_bytes > 0 && active_drafter_device > est.draft_weights_bytes)
    return refuse("inconsistent load estimate: active_drafter_device exceeds draft_weights_bytes");
  uint64_t non_target_device = 0;
  if (!checked_add3_u64(mtp_device, active_drafter_device, ple_device, &non_target_device))
    return refuse("inconsistent load estimate: non-target device components overflow uint64_t");
  if (non_target_device > est.weights_bytes)
    return refuse("inconsistent load estimate: non-target device components exceed weights_bytes");
  uint64_t non_target_pinned = 0;
  if (!checked_add3_u64(mtp_pinned, active_drafter_pinned, ple_pinned, &non_target_pinned))
    return refuse("inconsistent load estimate: non-target pinned components overflow uint64_t");
  if (non_target_pinned > est.offload_pinned_bytes)
    return refuse("inconsistent load estimate: non-target pinned components exceed offload_pinned_bytes");
  uint64_t non_target_pageable = 0;
  if (!checked_add3_u64(mtp_pageable, active_drafter_pageable, ple_pageable, &non_target_pageable))
    return refuse("inconsistent load estimate: non-target pageable components overflow uint64_t");
  if (non_target_pageable > est.offload_pageable_bytes)
    return refuse("inconsistent load estimate: non-target pageable components exceed offload_pageable_bytes");
  TargetCapacity out;
  out.device_bytes = est.weights_bytes - non_target_device;
  out.host_pinned_bytes = est.offload_pinned_bytes - non_target_pinned;
  out.host_pageable_bytes = est.offload_pageable_bytes - non_target_pageable;
  return out;
}

bool MemoryTable::Full::refresh_epoch(std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) {
    if (refuse_reason) *refuse_reason = reason;
    return false;
  };
  if (!backend_.resource_snapshot) {
    if (last_snapshot_) {
      advance_epoch();
      last_snapshot_.reset();
      sync_issued_quotes_epoch();
    }
    return refuse("no resource snapshot quote: machine room unknown, never unbounded");
  }
  auto snap = backend_.resource_snapshot();
  if (!snap) {
    if (last_snapshot_) {
      advance_epoch();
      last_snapshot_.reset();
      sync_issued_quotes_epoch();
    }
    return refuse("no resource snapshot quote: machine room unknown, never unbounded");
  }
  if (last_snapshot_ && *last_snapshot_ != *snap) {
    advance_epoch();
    last_snapshot_ = snap;
    sync_issued_quotes_epoch();
  } else if (!last_snapshot_) {
    last_snapshot_ = snap;
  }
  return true;
}

bool MemoryTable::Full::default_model_set_matches() const {
  return !last_active_drafters_ || *last_active_drafters_ == compute_active_drafters(entries_, demoted_);
}

void MemoryTable::Full::sync_issued_quotes_epoch() const {
  sync_ledger_epoch(epoch_, &issued_quotes_epoch_, &issued_quotes_);
}

std::optional<MemoryNeeded::CandidateQuote> MemoryTable::Full::resolve_quote(
    uint64_t quote_epoch, const std::string& quote_id, std::string* refuse_reason) const {
  return resolve_from_ledger(*this, quote_epoch, quote_id, &issued_quotes_epoch_, &issued_quotes_, refuse_reason);
}

bool MemoryTable::Full::is_current(const MemoryNeeded& quote) const {
  if (!refresh_epoch()) return false;
  sync_issued_quotes_epoch();
  if (quote.epoch != epoch_) return false;
  if (quote.candidates.empty()) return false;
  if (!last_active_drafters_ || quote.active_drafters != *last_active_drafters_) return false;
  if (!last_snapshot_ || quote.free_vram != last_snapshot_->free_vram ||
      quote.pinned_host_budget != last_snapshot_->pinned_host_budget ||
      quote.pageable_host_budget != last_snapshot_->pageable_host_budget ||
      quote.total_host_budget != last_snapshot_->total_host_budget)
    return false;
  for (const auto& c : quote.candidates) {
    const auto it = issued_quotes_.find(c.quote_id);
    if (it == issued_quotes_.end() || it->second != c) return false;
  }
  return true;
}

std::optional<MemoryNeeded> MemoryTable::Full::quote_one(const InterimQuoteRequest& req,
                                                         const ResourceSnapshot& snapshot,
                                                         const std::vector<int>& demoted,
                                                         std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (!validate_quote_request_common(req, refuse_reason)) return std::nullopt;
  if (req.gpu_layers < 0) return refuse("negative gpu_layers");
  if (req.gpu_experts_per_layer < 0) return refuse("negative gpu_experts_per_layer");
  const int layers = target_weight_layers(entries_);
  const int max_experts = target_max_experts(entries_);
  if (req.gpu_layers > layers)
    return refuse("gpu_layers exceeds target matrix weight layers: candidate not in the populated matrix");
  if (req.gpu_experts_per_layer > max_experts)
    return refuse("gpu_experts_per_layer exceeds target matrix experts: candidate not in the populated matrix");
  if (snapshot.link_rate_bytes_per_ms.has_value()) {
    const double rate = *snapshot.link_rate_bytes_per_ms;
    if (!std::isfinite(rate) || rate < 0) return refuse("invalid resource snapshot link_rate_bytes_per_ms");
  }
  if (!backend_.target_capacity) return refuse("no target_capacity quote entry");
  auto target_cap = backend_.target_capacity(req);
  if (!target_cap) return refuse("no target_capacity quote for candidate: target bytes unknown, never guessed");
  if (!backend_.seq_size) return refuse("no seq_size quote entry");
  auto seq = backend_.seq_size(req);
  if (!seq) return refuse("no seq_size quote for candidate: session bytes unknown, never guessed");
  if (seq->strata_from < 0) return refuse("invalid backend seq_size strata_from < 0");
  const int effective_switch = seq->strata_from;
  if (!backend_.workspace_quote) return refuse("no workspace quote entry");
  auto workspace_bytes = backend_.workspace_quote(req);
  if (!workspace_bytes) return refuse("no workspace quote for candidate: pass buffers unknown, never 0");
  if (req.rows_per_pass <= 0) return refuse("no legal rows_per_pass enumerated for candidate");
  const uint64_t cand_device = target_cap->device_bytes;
  const uint64_t cand_pinned = target_cap->host_pinned_bytes;
  const uint64_t cand_pageable = target_cap->host_pageable_bytes;
  const uint64_t sess_device = seq->device;
  uint64_t sess_pinned = 0;
  uint64_t sess_pageable = 0;
  if (!split_seq_host_bytes(*seq, &sess_pinned, &sess_pageable, refuse_reason)) return std::nullopt;
  using TrafficPhase = MemoryNeeded::CandidateQuote::TrafficPhase;
  using TrafficUnit = MemoryNeeded::CandidateQuote::TrafficUnit;
  using TrafficSource = MemoryNeeded::CandidateQuote::TrafficSource;
  using TrafficTerm = MemoryNeeded::CandidateQuote::TrafficTerm;
  using DiskReadTerm = MemoryNeeded::CandidateQuote::DiskReadTerm;
  TrafficSource qsa_decode_source = TrafficSource::estimate;
  TrafficSource qsa_prefill_source = TrafficSource::estimate;
  std::string qsa_decode_scope;
  std::string qsa_prefill_scope;
  if (backend_.qsa_traffic_provenance) {
    auto prov = backend_.qsa_traffic_provenance(req);
    if (!prov)
      return refuse("no QSA traffic provenance quote: backend qsa_traffic_provenance returned nullopt");
    if (prov->decode_source == TrafficSource::measured && prov->decode_scope.empty())
      return refuse("measured QSA traffic missing scope");
    if (prov->prefill_source == TrafficSource::measured && prov->prefill_scope.empty())
      return refuse("measured QSA traffic missing scope");
    qsa_decode_source = prov->decode_source;
    qsa_prefill_source = prov->prefill_source;
    qsa_decode_scope = prov->decode_scope;
    qsa_prefill_scope = prov->prefill_scope;
  }
  const std::string new_id =
      format_candidate_id(req.gpu_layers, req.gpu_experts_per_layer, seq->device_positions, seq->copies,
                          effective_switch, req.order, req.cold_path, req.borrow_target, req.rows_per_pass);
  std::optional<uint64_t> download_bytes;
  std::optional<uint64_t> upload_bytes;
  const bool identical = req.current_candidate_id.has_value() && *req.current_candidate_id == new_id;
  if (identical) {
    download_bytes = 0;
    upload_bytes = 0;
  } else if (backend_.move_bytes) {
    if (const auto quoted = backend_.move_bytes(req)) {
      download_bytes = quoted->first;
      upload_bytes = quoted->second;
    } else {
      download_bytes = std::nullopt;
      upload_bytes = std::nullopt;
    }
  } else {
    download_bytes = std::nullopt;
    upload_bytes = std::nullopt;
  }
  const bool known_move = (download_bytes && *download_bytes > 0) || (upload_bytes && *upload_bytes > 0);
  if (known_move && !has_positive_link_rate(snapshot)) return refuse("no measured link rate: transfer unknown");
  if (backend_.plan_facts) (void)backend_.plan_facts();
  if (backend_.expert_cold_routes && req.rows_per_pass > 0) (void)backend_.expert_cold_routes(req.rows_per_pass);
  // Per-candidate MTP, drafter, KV, and PLE bills feed every quote.
  bool has_mtp = false, has_kv = false, has_table = false, has_ram_offgpu_table = false, has_disk_table = false;
  for (const auto& e : entries_) {
    if (e.kind == MemoryEntry::Kind::mtp_tail && e.drafter_id < 0) has_mtp = true;
    if (e.kind == MemoryEntry::Kind::kv_cell) has_kv = true;
    if (e.kind == MemoryEntry::Kind::table_cell) {
      has_table = true;
      if (e.location == MemoryLocation::pinned_ram || e.location == MemoryLocation::pageable_ram)
        has_ram_offgpu_table = true;
      if (e.location == MemoryLocation::disk) has_disk_table = true;
    }
  }
  const std::vector<int> active_drafters = compute_active_drafters(entries_, demoted);
  uint64_t extra_device = 0, extra_pinned = 0, extra_pageable = 0;
  SessionMemoryUse extra_session;
  std::optional<TrafficTerm> mtp_prefill_context_traffic;
  std::optional<TrafficTerm> mtp_decode_context_traffic;
  std::optional<TrafficTerm> mtp_decode_predict_traffic;
  if (has_mtp) {
    if (!backend_.mtp_quote) return refuse("no MTP quote: MTP tail rows present, backend mtp_quote missing");
    auto mtp = backend_.mtp_quote(req);
    if (!mtp) return refuse("no MTP quote for candidate: MTP bytes unknown, never guessed");
    if (mtp->bills.prefill_predict_bytes != 0)
      return refuse("MTP prefill must bill zero draft-predict work");
    if (!mtp->prefill_context_traffic || !mtp->decode_context_traffic || !mtp->decode_predict_traffic)
      return refuse("missing MTP traffic quote");
    std::string term_reason;
    if (!validate_traffic_term(*mtp->prefill_context_traffic, TrafficPhase::prefill,
                               "MTP prefill_context_traffic must have prefill phase",
                               "MTP prefill_context_traffic unit invalid for prefill phase",
                               "measured MTP traffic missing scope", &term_reason) ||
        !validate_traffic_term(*mtp->decode_context_traffic, TrafficPhase::decode,
                               "MTP decode_context_traffic must have decode phase",
                               "MTP decode_context_traffic unit invalid for decode phase",
                               "measured MTP traffic missing scope", &term_reason) ||
        !validate_traffic_term(*mtp->decode_predict_traffic, TrafficPhase::decode,
                               "MTP decode_predict_traffic must have decode phase",
                               "MTP decode_predict_traffic unit invalid for decode phase",
                               "measured MTP traffic missing scope", &term_reason))
      return refuse(term_reason);
    auto mtp_term_consistent = [](uint64_t bill_bytes, const TrafficTerm& term) {
      if (bill_bytes > 0) return term.applies && term.bytes == bill_bytes;
      return !term.applies || term.bytes == 0;
    };
    if (!mtp_term_consistent(mtp->bills.prefill_kv_bytes, *mtp->prefill_context_traffic))
      return refuse("inconsistent MTP traffic: prefill_context_traffic inconsistent with bills.prefill_kv_bytes");
    if (!mtp_term_consistent(mtp->bills.decode_kv_bytes, *mtp->decode_context_traffic))
      return refuse("inconsistent MTP traffic: decode_context_traffic inconsistent with bills.decode_kv_bytes");
    if (!mtp_term_consistent(mtp->bills.decode_predict_bytes, *mtp->decode_predict_traffic))
      return refuse("inconsistent MTP traffic: decode_predict_traffic inconsistent with bills.decode_predict_bytes");
    const bool mtp_needs_rate = needs_measured_link_rate(*mtp->prefill_context_traffic) ||
                                needs_measured_link_rate(*mtp->decode_context_traffic) ||
                                needs_measured_link_rate(*mtp->decode_predict_traffic);
    if (mtp_needs_rate && !has_positive_link_rate(snapshot))
      return refuse("no measured link rate: MTP traffic unknown");
    mtp_prefill_context_traffic = mtp->prefill_context_traffic;
    mtp_decode_context_traffic = mtp->decode_context_traffic;
    mtp_decode_predict_traffic = mtp->decode_predict_traffic;
    extra_device = sat_add_u64(extra_device, mtp->device_bytes);
    extra_pinned = sat_add_u64(extra_pinned, mtp->host_pinned_bytes);
    extra_pageable = sat_add_u64(extra_pageable, mtp->host_pageable_bytes);
    extra_session.device_bytes = sat_add_u64(extra_session.device_bytes, mtp->session.device_bytes);
    extra_session.host_pinned_bytes =
        sat_add_u64(extra_session.host_pinned_bytes, mtp->session.host_pinned_bytes);
    extra_session.host_pageable_bytes =
        sat_add_u64(extra_session.host_pageable_bytes, mtp->session.host_pageable_bytes);
  }
  std::vector<MemoryNeeded::CandidateQuote::DrafterTraffic> drafter_traffic;
  bool drafter_needs_rate = false;
  for (int id : active_drafters) {
    if (!backend_.drafter_quote) return refuse("no drafter quote: external drafter present, backend drafter_quote missing");
    auto dq = backend_.drafter_quote(id, req);
    if (!dq) return refuse("no drafter quote for candidate: drafter bytes unknown, never guessed");
    if (!dq->prefill_traffic || !dq->decode_traffic)
      return refuse("missing drafter traffic quote: both prefill and decode phases must be stated explicitly");
    std::string term_reason;
    if (!validate_traffic_term(*dq->prefill_traffic, TrafficPhase::prefill,
                               "drafter prefill_traffic must have prefill phase",
                               "drafter prefill_traffic unit invalid for prefill phase",
                               "measured drafter traffic missing scope", &term_reason) ||
        !validate_traffic_term(*dq->decode_traffic, TrafficPhase::decode,
                               "drafter decode_traffic must have decode phase",
                               "drafter decode_traffic unit invalid for decode phase",
                               "measured drafter traffic missing scope", &term_reason))
      return refuse(term_reason);
    if (needs_measured_link_rate(*dq->prefill_traffic) || needs_measured_link_rate(*dq->decode_traffic))
      drafter_needs_rate = true;
    drafter_traffic.push_back(MemoryNeeded::CandidateQuote::DrafterTraffic{id, *dq->prefill_traffic, *dq->decode_traffic});
    extra_device = sat_add_u64(extra_device, dq->device_bytes);
    extra_pinned = sat_add_u64(extra_pinned, dq->host_pinned_bytes);
    extra_pageable = sat_add_u64(extra_pageable, dq->host_pageable_bytes);
    extra_session.device_bytes = sat_add_u64(extra_session.device_bytes, dq->session.device_bytes);
    extra_session.host_pinned_bytes =
        sat_add_u64(extra_session.host_pinned_bytes, dq->session.host_pinned_bytes);
    extra_session.host_pageable_bytes =
        sat_add_u64(extra_session.host_pageable_bytes, dq->session.host_pageable_bytes);
  }
  if (has_kv) {
    bool target_kv_bytes = false;
    for (const auto& e : entries_) {
      if (e.kind == MemoryEntry::Kind::kv_cell && e.drafter_id < 0 && e.bytes > 0) {
        target_kv_bytes = true;
        break;
      }
    }
    if (target_kv_bytes && seq->device == 0 && seq->host == 0)
      return refuse("inconsistent KV session bill: KV cells present yet seq_size reports no session bytes");
  }
  uint64_t ple_device = 0, ple_pinned = 0, ple_pageable = 0;
  bool ple_non_pageable = false;
  std::optional<TrafficTerm> ple_prefill_traffic;
  std::optional<TrafficTerm> ple_decode_traffic;
  std::optional<DiskReadTerm> ple_prefill_disk_reads;
  std::optional<DiskReadTerm> ple_decode_disk_reads;
  if (has_table) {
    if (!backend_.ple_quote) return refuse("no PLE quote: table cells present, backend ple_quote missing");
    auto ple = backend_.ple_quote(req);
    if (!ple) return refuse("no PLE quote for candidate: table bytes unknown, never guessed");
    const bool needs_ram_link_traffic =
        has_ram_offgpu_table || ple->host_pinned_bytes > 0 || ple->host_pageable_bytes > 0;
    if (needs_ram_link_traffic && (!ple->prefill_link_traffic || !ple->decode_link_traffic))
      return refuse("missing PLE link traffic quote: off-GPU RAM tables need prefill and decode link traffic");
    if (ple->prefill_link_traffic.has_value() != ple->decode_link_traffic.has_value())
      return refuse("incomplete PLE traffic quote: both prefill and decode phases must be stated explicitly");
    std::string term_reason;
    if (ple->prefill_link_traffic) {
      if (!validate_traffic_term(*ple->prefill_link_traffic, TrafficPhase::prefill,
                                 "PLE prefill_link_traffic must have prefill phase",
                                 "PLE prefill_link_traffic unit invalid for prefill phase",
                                 "measured PLE link traffic missing scope", &term_reason))
        return refuse(term_reason);
      ple_prefill_traffic = ple->prefill_link_traffic;
    }
    if (ple->decode_link_traffic) {
      if (!validate_traffic_term(*ple->decode_link_traffic, TrafficPhase::decode,
                                 "PLE decode_link_traffic must have decode phase",
                                 "PLE decode_link_traffic unit invalid for decode phase",
                                 "measured PLE link traffic missing scope", &term_reason))
        return refuse(term_reason);
      ple_decode_traffic = ple->decode_link_traffic;
    }
    const bool needs_disk_reads = has_disk_table || ple->disk_bytes > 0 ||
                                  ple->disk_staging_device_bytes > 0 || ple->disk_staging_pinned_bytes > 0 ||
                                  ple->disk_staging_pageable_bytes > 0;
    if (needs_disk_reads) {
      if (!ple->prefill_disk_reads || !ple->decode_disk_reads)
        return refuse("missing PLE disk read quote: disk tables need prefill and decode disk reads");
      if (!snapshot.disk_staging_budget)
        return refuse("missing disk staging budget: disk tables need staging room, never unbounded");
      const uint64_t staging = sat_add_u64(
          sat_add_u64(ple->disk_staging_device_bytes, ple->disk_staging_pinned_bytes),
          ple->disk_staging_pageable_bytes);
      if (staging > *snapshot.disk_staging_budget)
        return refuse("disk staging over budget: PLE disk staging exceeds staging room");
    }
    if (ple->prefill_disk_reads.has_value() != ple->decode_disk_reads.has_value())
      return refuse("incomplete PLE traffic quote: both prefill and decode disk read phases must be stated explicitly");
    if (ple->prefill_disk_reads) {
      if (!validate_disk_read_term(*ple->prefill_disk_reads, TrafficPhase::prefill,
                                   "PLE prefill_disk_reads must have prefill phase",
                                   "PLE prefill_disk_reads unit invalid for prefill phase",
                                   "measured PLE disk reads missing scope", &term_reason))
        return refuse(term_reason);
      ple_prefill_disk_reads = ple->prefill_disk_reads;
    }
    if (ple->decode_disk_reads) {
      if (!validate_disk_read_term(*ple->decode_disk_reads, TrafficPhase::decode,
                                   "PLE decode_disk_reads must have decode phase",
                                   "PLE decode_disk_reads unit invalid for decode phase",
                                   "measured PLE disk reads missing scope", &term_reason))
        return refuse(term_reason);
      ple_decode_disk_reads = ple->decode_disk_reads;
    }
    ple_non_pageable = ple->non_pageable_host;
    ple_device = sat_add_u64(ple->device_bytes, ple->disk_staging_device_bytes);
    ple_pinned = sat_add_u64(ple->host_pinned_bytes, ple->disk_staging_pinned_bytes);
    ple_pageable = sat_add_u64(ple->host_pageable_bytes, ple->disk_staging_pageable_bytes);
  }
  MemoryNeeded out;
  out.epoch = epoch_;
  out.active_drafters = active_drafters;
  out.free_vram = snapshot.free_vram;
  out.pinned_host_budget = snapshot.pinned_host_budget;
  out.pageable_host_budget = snapshot.pageable_host_budget;
  out.total_host_budget = snapshot.total_host_budget;
  out.shape = shape_;
  out.workspace = {{req.rows_per_pass, *workspace_bytes}};
  MemoryNeeded::CandidateQuote qc;
  qc.candidate_id = new_id;
  qc.epoch = epoch_;
  qc.rows_per_pass = req.rows_per_pass;
  qc.workspace_bytes = *workspace_bytes;
  qc.device_bytes = sat_add_u64(sat_add_u64(cand_device, extra_device), ple_device);
  qc.host_pinned_bytes = sat_add_u64(sat_add_u64(cand_pinned, extra_pinned), ple_pinned);
  qc.host_pageable_bytes = sat_add_u64(sat_add_u64(cand_pageable, extra_pageable), ple_pageable);
  qc.session.device_bytes = sat_add_u64(sess_device, extra_session.device_bytes);
  qc.session.host_pinned_bytes = sat_add_u64(sess_pinned, extra_session.host_pinned_bytes);
  qc.session.host_pageable_bytes = sat_add_u64(sess_pageable, extra_session.host_pageable_bytes);
  qc.qsa_round_bytes = seq->qsa_round_bytes;
  qc.qsa_prompt_bytes = seq->qsa_prompt_bytes;
  qc.qsa_decode_traffic = TrafficTerm{seq->qsa_round_bytes, TrafficPhase::decode, TrafficUnit::bytes_per_row,
                                      qsa_decode_source, qsa_decode_scope};
  qc.qsa_prefill_traffic = TrafficTerm{seq->qsa_prompt_bytes, TrafficPhase::prefill, TrafficUnit::bytes_per_row,
                                       qsa_prefill_source, qsa_prefill_scope};
  qc.mtp_prefill_context_traffic = mtp_prefill_context_traffic;
  qc.mtp_decode_context_traffic = mtp_decode_context_traffic;
  qc.mtp_decode_predict_traffic = mtp_decode_predict_traffic;
  qc.drafter_traffic = std::move(drafter_traffic);
  qc.ple_prefill_traffic = ple_prefill_traffic;
  qc.ple_decode_traffic = ple_decode_traffic;
  qc.ple_prefill_disk_reads = ple_prefill_disk_reads;
  qc.ple_decode_disk_reads = ple_decode_disk_reads;
  qc.download_bytes = download_bytes;
  qc.upload_bytes = upload_bytes;
  qc.return_bytes = req.return_bytes;
  qc.max_ctx = req.layout.max_ctx;
  qc.kv_storage_method = req.layout.method;
  qc.kv_storage_method_argument = req.layout.method_arg;
  qc.kv_copy_host = req.layout.copy_host;
  qc.committed_sessions = req.committed_sessions;
  qc.pre_open = req.pre_open;
  qc.gpu_layers = req.gpu_layers;
  qc.gpu_experts_per_layer = req.gpu_experts_per_layer;
  qc.device_positions = seq->device_positions;
  qc.hosted_copies = seq->copies;
  qc.kv_full_precision_rows = effective_switch;
  qc.order = req.order;
  qc.cold_path = req.cold_path;
  qc.borrow_target = req.borrow_target;
  qc.source_candidate_id = req.current_candidate_id;
  qc.quote_id = qc.canonical_quote_id();
  out.candidates = {qc};
  // Full host totals AFTER folding every target, MTP, drafter, PLE, and disk
  // staging byte (capacity and session). Missing pinned/pageable rooms refuse
  // where the folded need is nonzero; non-pageable PLE and combined OS room
  // are checked with the multi-session multiplier.
  const uint64_t sessions = req.committed_sessions == 0 ? 1ull : uint64_t(req.committed_sessions);
  auto sat_mul_u64 = [](uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return uint64_t{0};
    return a > UINT64_MAX / b ? UINT64_MAX : a * b;
  };
  const uint64_t sess_pinned_total = sat_mul_u64(qc.session.host_pinned_bytes, sessions);
  const uint64_t sess_pageable_total = sat_mul_u64(qc.session.host_pageable_bytes, sessions);
  if ((qc.host_pinned_bytes > 0 || qc.session.host_pinned_bytes > 0) && !snapshot.pinned_host_budget)
    return refuse("no host budget quote: pinned host room unknown, never unbounded");
  if ((qc.host_pageable_bytes > 0 || qc.session.host_pageable_bytes > 0) && !snapshot.pageable_host_budget)
    return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
  if (ple_non_pageable) {
    const uint64_t ple_host = sat_add_u64(ple_pinned, ple_pageable);
    if (ple_host > 0) {
      if (!snapshot.pinned_host_budget)
        return refuse("no host budget quote: pinned host room unknown, never unbounded");
      if (!snapshot.pageable_host_budget)
        return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
    }
    const uint64_t non_ple_pageable = sat_add_u64(cand_pageable, extra_pageable);
    const uint64_t total_pinned_need = sat_add_u64(
        sat_add_u64(qc.host_pinned_bytes, sess_pinned_total), ple_pageable);
    if (snapshot.pinned_host_budget && *snapshot.pinned_host_budget != UINT64_MAX &&
        total_pinned_need > *snapshot.pinned_host_budget)
      return refuse("PLE table over pinned host budget: non-pageable table bounded by pinned ceiling");
    const uint64_t total_pageable_need =
        sat_add_u64(ple_host, sat_add_u64(non_ple_pageable, sess_pageable_total));
    if (snapshot.pageable_host_budget && *snapshot.pageable_host_budget != UINT64_MAX &&
        total_pageable_need > *snapshot.pageable_host_budget)
      return refuse("PLE table over pageable host budget: non-pageable table bounded by pageable ceiling");
  }
  if (snapshot.total_host_budget && *snapshot.total_host_budget != UINT64_MAX) {
    const uint64_t total_pinned_need = sat_add_u64(qc.host_pinned_bytes, sess_pinned_total);
    const uint64_t total_pageable_need = sat_add_u64(qc.host_pageable_bytes, sess_pageable_total);
    const uint64_t total_need = sat_add_u64(total_pinned_need, total_pageable_need);
    if (total_need > *snapshot.total_host_budget)
      return refuse("over OS combined host budget: weights, session, PLE and staging exceed total room");
  }
  const bool ple_needs_rate =
      (ple_prefill_traffic && needs_measured_link_rate(*ple_prefill_traffic)) ||
      (ple_decode_traffic && needs_measured_link_rate(*ple_decode_traffic));
  if ((drafter_needs_rate || ple_needs_rate) && !has_positive_link_rate(snapshot))
    return refuse("no measured link rate: off-GPU PLE or drafter transfer unknown");
  return out;
}

std::optional<MemoryNeeded> MemoryTable::Full::memory_needed(const InterimQuoteRequest& req,
                                                             std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (entries_.empty()) return refuse("empty memory table: backend matrix not populated");
  if (const auto bad = check_entries(entries_))
    return refuse(std::string("full matrix invalid: ") + *bad);
  if (!backend_.resource_snapshot) return refuse("no resource snapshot quote: machine room unknown, never unbounded");
  auto snapshot_before = backend_.resource_snapshot();
  if (!snapshot_before) {
    if (last_snapshot_) {
      advance_epoch();
      last_snapshot_.reset();
    }
    return refuse("no resource snapshot quote: machine room unknown, never unbounded");
  }
  bool epoch_advanced = false;
  if (last_snapshot_ && *last_snapshot_ != *snapshot_before) {
    advance_epoch();
    epoch_advanced = true;
    last_snapshot_ = snapshot_before;
  } else if (!last_snapshot_) {
    last_snapshot_ = snapshot_before;
  }
  const std::vector<int> active_drafters = compute_active_drafters(entries_, demoted_);
  if (last_active_drafters_ && *last_active_drafters_ != active_drafters) {
    if (!epoch_advanced) advance_epoch();
    last_active_drafters_ = active_drafters;
  } else if (!last_active_drafters_) {
    last_active_drafters_ = active_drafters;
  }
  sync_issued_quotes_epoch();
  std::string reason;
  auto quoted = quote_one(req, *snapshot_before, demoted_, &reason);
  if (!quoted) {
    auto snapshot_after = backend_.resource_snapshot();
    if (!snapshot_after || *snapshot_after != *snapshot_before) {
      advance_epoch();
      last_snapshot_ = snapshot_after;
      sync_issued_quotes_epoch();
      return refuse("resource snapshot changed during quote: epoch advanced, re-quote required");
    }
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  }
  auto snapshot_after = backend_.resource_snapshot();
  if (!snapshot_after || *snapshot_after != *snapshot_before) {
    advance_epoch();
    last_snapshot_ = snapshot_after;
    sync_issued_quotes_epoch();
    return refuse("resource snapshot changed during quote: epoch advanced, re-quote required");
  }
  const auto& qc = quoted->candidates.front();
  if (const auto it = issued_quotes_.find(qc.quote_id); it != issued_quotes_.end() && it->second != qc) {
    advance_epoch();
    sync_issued_quotes_epoch();
    return refuse("bill content changed for identical quote_id at same epoch: epoch advanced, re-quote required");
  }
  issued_quotes_[qc.quote_id] = qc;
  return quoted;
}

std::optional<MemoryNeeded> MemoryTable::Full::quote_batch(const std::vector<InterimQuoteRequest>& reqs,
                                                           const std::vector<int>& demoted,
                                                           std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (entries_.empty()) return refuse("empty memory table: backend matrix not populated");
  if (const auto bad = check_entries(entries_))
    return refuse(std::string("full matrix invalid: ") + *bad);
  if (reqs.empty()) return refuse("no candidate requests to quote");
  if (!backend_.resource_snapshot) return refuse("no resource snapshot quote: machine room unknown, never unbounded");
  auto snapshot_before = backend_.resource_snapshot();
  if (!snapshot_before) {
    if (last_snapshot_) {
      advance_epoch();
      last_snapshot_.reset();
    }
    return refuse("no resource snapshot quote: machine room unknown, never unbounded");
  }
  bool epoch_advanced = false;
  if (last_snapshot_ && *last_snapshot_ != *snapshot_before) {
    advance_epoch();
    epoch_advanced = true;
    last_snapshot_ = snapshot_before;
  } else if (!last_snapshot_) {
    last_snapshot_ = snapshot_before;
  }
  const std::vector<int> active_drafters = compute_active_drafters(entries_, demoted);
  if (last_active_drafters_ && *last_active_drafters_ != active_drafters) {
    if (!epoch_advanced) advance_epoch();
    last_active_drafters_ = active_drafters;
  } else if (!last_active_drafters_) {
    last_active_drafters_ = active_drafters;
  }
  sync_issued_quotes_epoch();
  MemoryNeeded merged;
  merged.epoch = epoch_;
  merged.active_drafters = active_drafters;
  merged.shape = shape_;
  merged.free_vram = snapshot_before->free_vram;
  merged.pinned_host_budget = snapshot_before->pinned_host_budget;
  merged.pageable_host_budget = snapshot_before->pageable_host_budget;
  merged.total_host_budget = snapshot_before->total_host_budget;
  std::map<std::string, MemoryNeeded::CandidateQuote> batch_quotes;
  std::string last_reason;
  bool any = false;
  for (const auto& req : reqs) {
    std::string reason;
    auto one = quote_one(req, *snapshot_before, demoted, &reason);
    if (!one) {
      last_reason = reason;
      continue;
    }
    const auto& qc = one->candidates.front();
    if (const auto it = issued_quotes_.find(qc.quote_id); it != issued_quotes_.end() && it->second != qc) {
      advance_epoch();
      sync_issued_quotes_epoch();
      return refuse("bill content changed for identical quote_id at same epoch: epoch advanced, re-quote required");
    }
    if (const auto it = batch_quotes.find(qc.quote_id); it != batch_quotes.end() && it->second != qc) {
      advance_epoch();
      sync_issued_quotes_epoch();
      return refuse("bill content changed for identical quote_id at same epoch: epoch advanced, re-quote required");
    }
    if (!any) {
      batch_quotes[qc.quote_id] = qc;
      merged = std::move(*one);
      any = true;
    } else {
      bool conflict = false;
      for (const auto& w : one->workspace) {
        for (const auto& v : merged.workspace) {
          if (v.rows_per_pass == w.rows_per_pass && v.bytes != w.bytes) {
            conflict = true;
            break;
          }
        }
        if (conflict) break;
      }
      if (conflict) {
        last_reason = "conflicting workspace bytes for same rows_per_pass in batch";
        continue;
      }
      batch_quotes[qc.quote_id] = qc;
      merged.candidates.push_back(qc);
      for (const auto& w : one->workspace) {
        bool known = false;
        for (const auto& v : merged.workspace) {
          if (v.rows_per_pass == w.rows_per_pass) {
            known = true;
            break;
          }
        }
        if (!known) merged.workspace.push_back(w);
      }
    }
  }
  if (!any) {
    auto snapshot_after = backend_.resource_snapshot();
    if (!snapshot_after || *snapshot_after != *snapshot_before) {
      advance_epoch();
      last_snapshot_ = snapshot_after;
      sync_issued_quotes_epoch();
      return refuse("resource snapshot changed during quote: epoch advanced, re-quote required");
    }
    if (refuse_reason) *refuse_reason = last_reason.empty() ? "no quotable candidate" : last_reason;
    return std::nullopt;
  }
  auto snapshot_after = backend_.resource_snapshot();
  if (!snapshot_after || *snapshot_after != *snapshot_before) {
    advance_epoch();
    last_snapshot_ = snapshot_after;
    sync_issued_quotes_epoch();
    return refuse("resource snapshot changed mid-batch: epoch advanced, re-quote required");
  }
  for (const auto& c : merged.candidates) {
    issued_quotes_[c.quote_id] = c;
  }
  return merged;
}

std::optional<MemoryNeeded> MemoryTable::Full::memory_needed_many(const std::vector<InterimQuoteRequest>& reqs,
                                                                  std::string* refuse_reason) const {
  return quote_batch(reqs, demoted_, refuse_reason);
}

std::optional<MemoryNeeded> MemoryTable::Full::enumerate(const EnumerateOptions& opts,
                                                         const flyx_seq_layout& base_layout,
                                                         std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (entries_.empty()) return refuse("empty memory table: backend matrix not populated");
  if (const auto bad = check_entries(entries_))
    return refuse(std::string("full matrix invalid: ") + *bad);
  if (!backend_.supported_candidates)
    return refuse("no supported candidates quote: backend placement list unknown, never guessed");
  auto supported = backend_.supported_candidates(base_layout);
  if (!supported || supported->empty())
    return refuse("no supported candidates quote: backend placement list unknown, never guessed");
  const std::vector<InterimQuoteRequest> generated = enumerate_requests(opts, base_layout);
  if (generated.empty())
    return refuse("no legal candidates to enumerate: empty options or no lcm(base, align) width in range");
  auto same_placement = [](const InterimQuoteRequest& a, const InterimQuoteRequest& b) {
    return a.gpu_layers == b.gpu_layers && a.gpu_experts_per_layer == b.gpu_experts_per_layer &&
           a.rows_per_pass == b.rows_per_pass && a.order == b.order && a.cold_path == b.cold_path &&
           a.kv_full_precision_rows == b.kv_full_precision_rows && a.borrow_target == b.borrow_target;
  };
  std::vector<InterimQuoteRequest> filtered;
  for (const auto& req : generated) {
    bool known = false;
    const InterimQuoteRequest* match = nullptr;
    for (const auto& s : *supported) {
      if (same_placement(req, s)) {
        known = true;
        match = &s;
        break;
      }
    }
    if (!known) continue;
    InterimQuoteRequest with_opts = req;
    with_opts.committed_sessions = opts.committed_sessions;
    with_opts.pre_open = opts.pre_open;
    with_opts.return_bytes = opts.return_bytes;
    with_opts.borrow_target = opts.borrow_target;
    if (match && match->current_candidate_id) with_opts.current_candidate_id = match->current_candidate_id;
    filtered.push_back(with_opts);
  }
  if (filtered.empty())
    return refuse("no supported candidates quote: enumerated placements unsupported by the backend");
  std::vector<int> merged_demoted = demoted_;
  for (int id : opts.demoted_drafters) {
    if (std::find(merged_demoted.begin(), merged_demoted.end(), id) == merged_demoted.end())
      merged_demoted.push_back(id);
  }
  return quote_batch(filtered, merged_demoted, refuse_reason);
}

std::optional<MemoryNeeded> MemoryTable::Full::enumerate(const flyx_seq_layout& base_layout,
                                                        std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (entries_.empty()) return refuse("empty memory table: backend matrix not populated");
  if (const auto bad = check_entries(entries_))
    return refuse(std::string("full matrix invalid: ") + *bad);
  if (!backend_.supported_candidates)
    return refuse("no supported candidates quote: backend placement list unknown, never guessed");
  auto supported = backend_.supported_candidates(base_layout);
  if (!supported || supported->empty())
    return refuse("no supported candidates quote: backend placement list unknown, never guessed");
  return memory_needed_many(*supported, refuse_reason);
}

}  // namespace flyx::plan
