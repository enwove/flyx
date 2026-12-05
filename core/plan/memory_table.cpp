// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Frozen conservative interim byte-quote builder (see memory_table.h).
#include "core/plan/memory_table.h"

#include <algorithm>
#include <cctype>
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

std::optional<MemoryNeeded> interim_memory_needed(uint64_t epoch, const InterimBackend& backend,
                                                  const InterimQuoteRequest& req, std::string* refuse_reason) {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (req.layout.max_ctx <= 0)
    return refuse("invalid layout max_ctx <= 0: session context must be positive");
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
  if (req.rows_per_pass > 0) {
    for (const auto& w : workspace) {
      if (w.rows_per_pass == req.rows_per_pass) {
        workspace_bytes = w.bytes;
        have_workspace = true;
        break;
      }
    }
    if (!have_workspace) return refuse("no workspace quote for requested rows: unknown, never 0");
  } else {
    have_workspace = true;
  }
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
  const uint64_t sess_pinned = std::min(seq->pinned, seq->host);
  const uint64_t sess_pageable = seq->host > sess_pinned ? seq->host - sess_pinned : 0;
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
  const std::string new_id =
      format_candidate_id(req.gpu_layers, req.gpu_experts_per_layer, seq->device_positions, seq->copies,
                          req.kv_full_precision_rows, req.order, req.cold_path, req.borrow_target,
                          req.rows_per_pass);
  std::optional<uint64_t> download_bytes;
  std::optional<uint64_t> upload_bytes;
  const bool identical =
      req.current_candidate_id && !req.current_candidate_id->empty() && *req.current_candidate_id == new_id;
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
  if (backend.expert_cold_routes && req.rows_per_pass > 0) (void)backend.expert_cold_routes(req.rows_per_pass);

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
  qc.workspace_bytes = have_workspace ? workspace_bytes : 0;
  qc.device_bytes = cand_device;
  qc.host_pinned_bytes = cand_pinned;
  qc.host_pageable_bytes = cand_pageable;
  qc.session.device_bytes = sess_device;
  qc.session.host_pinned_bytes = sess_pinned;
  qc.session.host_pageable_bytes = sess_pageable;
  qc.qsa_round_bytes = seq->qsa_round_bytes;
  qc.qsa_prompt_bytes = seq->qsa_prompt_bytes;
  qc.download_bytes = download_bytes;
  qc.upload_bytes = upload_bytes;
  qc.return_bytes = req.return_bytes;
  qc.max_ctx = req.layout.max_ctx;
  qc.committed_sessions = req.committed_sessions;
  qc.pre_open = req.pre_open;
  qc.gpu_layers = req.gpu_layers;
  qc.gpu_experts_per_layer = req.gpu_experts_per_layer;
  qc.device_positions = seq->device_positions;
  qc.hosted_copies = seq->copies;
  qc.kv_full_precision_rows = req.kv_full_precision_rows;
  qc.order = req.order;
  qc.cold_path = req.cold_path;
  qc.borrow_target = req.borrow_target;
  out.candidates = {qc};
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
    const uint64_t sessions = effective_sessions > 0 ? uint64_t(effective_sessions) : 1ull;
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

std::optional<MemoryNeeded> InterimMemoryTable::memory_needed(const InterimQuoteRequest& req,
                                                              std::string* refuse_reason) const {
  return interim_memory_needed(epoch_, backend_, req, refuse_reason);
}

std::optional<MemoryNeeded> InterimMemoryTable::memory_needed_many(const std::vector<InterimQuoteRequest>& reqs,
                                                                   std::string* refuse_reason) const {
  if (reqs.empty()) {
    if (refuse_reason) *refuse_reason = "no candidate requests to quote";
    return std::nullopt;
  }
  MemoryNeeded merged;
  merged.epoch = epoch_;
  std::string last_reason;
  bool any = false;
  for (const auto& req : reqs) {
    std::string reason;
    auto one = interim_memory_needed(epoch_, backend_, req, &reason);
    if (!one) {
      last_reason = reason;
      continue;
    }
    if (!any) {
      merged = std::move(*one);
      any = true;
    } else {
      merged.candidates.push_back(one->candidates.front());
      for (const auto& w : one->workspace) {
        const bool known = std::any_of(merged.workspace.begin(), merged.workspace.end(),
                                       [&](const MemoryNeeded::Workspace& v) {
                                         return v.rows_per_pass == w.rows_per_pass;
                                       });
        if (!known) merged.workspace.push_back(w);
      }
    }
  }
  if (!any) {
    if (refuse_reason) *refuse_reason = last_reason.empty() ? "no quotable candidate" : last_reason;
    return std::nullopt;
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

}  // namespace flyx::plan
