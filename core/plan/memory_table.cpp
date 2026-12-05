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
  const int effective_switch = seq->strata_from;
  if (effective_switch < 0) return refuse("invalid backend seq_size strata_from < 0");
  const std::string new_id =
      format_candidate_id(req.gpu_layers, req.gpu_experts_per_layer, seq->device_positions, seq->copies,
                          effective_switch, req.order, req.cold_path, req.borrow_target, req.rows_per_pass);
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
  qc.kv_full_precision_rows = effective_switch;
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
  const bool pinned_known = pinned_room.has_value();
  const bool pageable_known = pageable_room.has_value();
  const uint64_t pinned_cap =
      !pinned_known ? 0 : (*pinned_room == UINT64_MAX ? UINT64_MAX : *pinned_room);
  const uint64_t pageable_cap =
      !pageable_known ? 0 : (*pageable_room == UINT64_MAX ? UINT64_MAX : *pageable_room);
  if (!is_pageable) {
    // A non-pageable PLE table is bounded by both pinned and pageable
    // ceilings (ResidencyFitter HostRoom): pageable RAM cannot take back what
    // a pinned spill needs, and a cgroup reclaim ceiling binds both.
    if (!pinned_known) return refuse("no host budget quote: pinned host room unknown, never unbounded");
    if (!pageable_known)
      return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
    if (pinned_cap != UINT64_MAX && bytes > pinned_cap)
      return refuse("PLE table over pinned host budget: non-pageable table bounded by pinned ceiling");
    if (pageable_cap != UINT64_MAX && bytes > pageable_cap)
      return refuse("PLE table over pageable host budget: non-pageable table bounded by pageable ceiling");
    if (total_room && *total_room != UINT64_MAX && bytes > *total_room)
      return refuse("PLE table over OS combined host budget");
    return true;
  }
  if (!pageable_known) return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
  if (pageable_cap != UINT64_MAX && bytes > pageable_cap)
    return refuse("PLE table over pageable host budget");
  if (total_room && *total_room != UINT64_MAX) {
    const uint64_t pinned_need = 0;
    if (pinned_need + bytes > *total_room) return refuse("PLE table over OS combined host budget");
  }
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
  if (is_current(quote_epoch)) return std::nullopt;
  return memory_needed(req, refuse_reason);
}

std::optional<MemoryNeeded> MemoryTable::requote_many_if_stale(
    uint64_t quote_epoch, const std::vector<InterimQuoteRequest>& reqs, std::string* refuse_reason) const {
  if (is_current(quote_epoch)) return std::nullopt;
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
}  // namespace

std::optional<MemoryNeeded> MemoryTable::Full::quote_one(const InterimQuoteRequest& req,
                                                         const ResourceSnapshot& snapshot,
                                                         const std::vector<int>& demoted,
                                                         std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (req.layout.max_ctx <= 0)
    return refuse("invalid layout max_ctx <= 0: session context must be positive");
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
  if (!backend_.estimate_load) return refuse("no estimate_load quote entry");
  auto est = backend_.estimate_load(req);
  if (!est) return refuse("no estimate_load quote for candidate: weights bytes unknown, never guessed");
  if (!backend_.seq_size) return refuse("no seq_size quote entry");
  auto seq = backend_.seq_size(req);
  if (!seq) return refuse("no seq_size quote for candidate: session bytes unknown, never guessed");
  if (seq->strata_from < 0) return refuse("invalid backend seq_size strata_from < 0");
  const int effective_switch = seq->strata_from;
  if (!backend_.workspace_quote) return refuse("no workspace quote entry");
  auto workspace_bytes = backend_.workspace_quote(req);
  if (!workspace_bytes) return refuse("no workspace quote for candidate: pass buffers unknown, never 0");
  if (req.rows_per_pass <= 0) return refuse("no legal rows_per_pass enumerated for candidate");
  const uint64_t cand_device = est->weights_bytes;
  const uint64_t cand_pinned = est->offload_pinned_bytes;
  const uint64_t cand_pageable = est->offload_pageable_bytes;
  const uint64_t sess_device = seq->device;
  const uint64_t sess_pinned = std::min(seq->pinned, seq->host);
  const uint64_t sess_pageable = seq->host > sess_pinned ? seq->host - sess_pinned : 0;
  auto link_rate = snapshot.link_rate_bytes_per_ms;
  const std::string new_id =
      format_candidate_id(req.gpu_layers, req.gpu_experts_per_layer, seq->device_positions, seq->copies,
                          effective_switch, req.order, req.cold_path, req.borrow_target, req.rows_per_pass);
  std::optional<uint64_t> download_bytes;
  std::optional<uint64_t> upload_bytes;
  const bool identical =
      req.current_candidate_id && !req.current_candidate_id->empty() && *req.current_candidate_id == new_id;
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
  if (known_move && (!link_rate || !(*link_rate > 0))) return refuse("no measured link rate: transfer unknown");
  if (backend_.plan_facts) (void)backend_.plan_facts();
  if (backend_.expert_cold_routes && req.rows_per_pass > 0) (void)backend_.expert_cold_routes(req.rows_per_pass);
  // Per-candidate MTP, drafter, KV, and PLE bills feed every quote.
  bool has_mtp = false, has_kv = false, has_table = false, has_offgpu_table = false, has_disk_table = false;
  for (const auto& e : entries_) {
    if (e.kind == MemoryEntry::Kind::mtp_tail && e.drafter_id < 0) has_mtp = true;
    if (e.kind == MemoryEntry::Kind::kv_cell) has_kv = true;
    if (e.kind == MemoryEntry::Kind::table_cell) {
      has_table = true;
      if (e.location != MemoryLocation::gpu) has_offgpu_table = true;
      if (e.location == MemoryLocation::disk) has_disk_table = true;
    }
  }
  std::vector<int> active_drafters;
  for (const auto& e : entries_) {
    if (e.drafter_id < 0) continue;
    if (std::find(demoted.begin(), demoted.end(), e.drafter_id) != demoted.end()) continue;
    if (std::find(active_drafters.begin(), active_drafters.end(), e.drafter_id) == active_drafters.end())
      active_drafters.push_back(e.drafter_id);
  }
  uint64_t extra_device = 0, extra_pinned = 0, extra_pageable = 0;
  SessionMemoryUse extra_session;
  uint64_t drafter_link_total = 0;
  if (has_mtp) {
    if (!backend_.mtp_quote) return refuse("no MTP quote: MTP tail rows present, backend mtp_quote missing");
    auto mtp = backend_.mtp_quote(req);
    if (!mtp) return refuse("no MTP quote for candidate: MTP bytes unknown, never guessed");
    if (mtp->bills.prefill_predict_bytes != 0)
      return refuse("MTP prefill must bill zero draft-predict work");
    extra_device = sat_add_u64(extra_device, mtp->device_bytes);
    extra_pinned = sat_add_u64(extra_pinned, mtp->host_pinned_bytes);
    extra_pageable = sat_add_u64(extra_pageable, mtp->host_pageable_bytes);
    extra_session.device_bytes = sat_add_u64(extra_session.device_bytes, mtp->session.device_bytes);
    extra_session.host_pinned_bytes =
        sat_add_u64(extra_session.host_pinned_bytes, mtp->session.host_pinned_bytes);
    extra_session.host_pageable_bytes =
        sat_add_u64(extra_session.host_pageable_bytes, mtp->session.host_pageable_bytes);
  }
  for (int id : active_drafters) {
    if (!backend_.drafter_quote) return refuse("no drafter quote: external drafter present, backend drafter_quote missing");
    auto dq = backend_.drafter_quote(id, req);
    if (!dq) return refuse("no drafter quote for candidate: drafter bytes unknown, never guessed");
    extra_device = sat_add_u64(extra_device, dq->device_bytes);
    extra_pinned = sat_add_u64(extra_pinned, dq->host_pinned_bytes);
    extra_pageable = sat_add_u64(extra_pageable, dq->host_pageable_bytes);
    extra_session.device_bytes = sat_add_u64(extra_session.device_bytes, dq->session.device_bytes);
    extra_session.host_pinned_bytes =
        sat_add_u64(extra_session.host_pinned_bytes, dq->session.host_pinned_bytes);
    extra_session.host_pageable_bytes =
        sat_add_u64(extra_session.host_pageable_bytes, dq->session.host_pageable_bytes);
    drafter_link_total = sat_add_u64(drafter_link_total, dq->link_bytes);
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
  std::optional<uint64_t> ple_traffic;
  if (has_table) {
    if (!backend_.ple_quote) return refuse("no PLE quote: table cells present, backend ple_quote missing");
    auto ple = backend_.ple_quote(req);
    if (!ple) return refuse("no PLE quote for candidate: table bytes unknown, never guessed");
    if (has_offgpu_table && !ple->traffic_bytes)
      return refuse("missing PLE traffic quote: off-GPU tables need traffic bytes");
    ple_traffic = ple->traffic_bytes;
    if (has_disk_table) {
      if (!snapshot.disk_staging_budget)
        return refuse("missing disk staging budget: disk tables need staging room, never unbounded");
      const uint64_t staging = sat_add_u64(
          sat_add_u64(ple->disk_staging_device_bytes, ple->disk_staging_pinned_bytes),
          ple->disk_staging_pageable_bytes);
      if (staging > *snapshot.disk_staging_budget)
        return refuse("disk staging over budget: PLE disk staging exceeds staging room");
    }
    ple_non_pageable = ple->non_pageable_host;
    ple_device = sat_add_u64(ple->device_bytes, ple->disk_staging_device_bytes);
    ple_pinned = sat_add_u64(ple->host_pinned_bytes, ple->disk_staging_pinned_bytes);
    ple_pageable = sat_add_u64(ple->host_pageable_bytes, ple->disk_staging_pageable_bytes);
  }
  MemoryNeeded out;
  out.epoch = epoch_;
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
  qc.kv_full_precision_rows = effective_switch;
  qc.order = req.order;
  qc.cold_path = req.cold_path;
  qc.borrow_target = req.borrow_target;
  out.candidates = {qc};
  // Full host totals AFTER folding every target, MTP, drafter, PLE, and disk
  // staging byte (capacity and session). Missing pinned/pageable rooms refuse
  // where the folded need is nonzero; non-pageable PLE and combined OS room
  // are checked with the multi-session multiplier.
  const uint64_t sessions = req.committed_sessions > 0 ? uint64_t(req.committed_sessions) : 1ull;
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
  const bool ple_traffic_active = ple_traffic.has_value() && *ple_traffic > 0;
  if ((drafter_link_total > 0 || ple_traffic_active) &&
      (!snapshot.link_rate_bytes_per_ms || !(*snapshot.link_rate_bytes_per_ms > 0)))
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
  if (!snapshot_before) return refuse("no resource snapshot quote: machine room unknown, never unbounded");
  if (last_snapshot_ && *last_snapshot_ != *snapshot_before) {
    advance_epoch();
    last_snapshot_ = snapshot_before;
  }
  if (!last_snapshot_) last_snapshot_ = snapshot_before;
  std::string reason;
  auto quoted = quote_one(req, *snapshot_before, demoted_, &reason);
  if (!quoted) {
    auto snapshot_after = backend_.resource_snapshot();
    if (!snapshot_after || *snapshot_after != *snapshot_before) {
      advance_epoch();
      last_snapshot_ = snapshot_after;
      return refuse("resource snapshot changed during quote: epoch advanced, re-quote required");
    }
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  }
  auto snapshot_after = backend_.resource_snapshot();
  if (!snapshot_after || *snapshot_after != *snapshot_before) {
    advance_epoch();
    last_snapshot_ = snapshot_after;
    return refuse("resource snapshot changed during quote: epoch advanced, re-quote required");
  }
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
  if (!snapshot_before) return refuse("no resource snapshot quote: machine room unknown, never unbounded");
  if (last_snapshot_ && *last_snapshot_ != *snapshot_before) {
    advance_epoch();
    last_snapshot_ = snapshot_before;
  }
  if (!last_snapshot_) last_snapshot_ = snapshot_before;
  MemoryNeeded merged;
  merged.epoch = epoch_;
  merged.shape = shape_;
  merged.free_vram = snapshot_before->free_vram;
  merged.pinned_host_budget = snapshot_before->pinned_host_budget;
  merged.pageable_host_budget = snapshot_before->pageable_host_budget;
  merged.total_host_budget = snapshot_before->total_host_budget;
  std::string last_reason;
  bool any = false;
  for (const auto& req : reqs) {
    std::string reason;
    auto one = quote_one(req, *snapshot_before, demoted, &reason);
    if (!one) {
      last_reason = reason;
      continue;
    }
    if (!any) {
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
      merged.candidates.push_back(one->candidates.front());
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
      return refuse("resource snapshot changed during quote: epoch advanced, re-quote required");
    }
    if (refuse_reason) *refuse_reason = last_reason.empty() ? "no quotable candidate" : last_reason;
    return std::nullopt;
  }
  auto snapshot_after = backend_.resource_snapshot();
  if (!snapshot_after || *snapshot_after != *snapshot_before) {
    advance_epoch();
    last_snapshot_ = snapshot_after;
    return refuse("resource snapshot changed mid-batch: epoch advanced, re-quote required");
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
