// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The single concrete L2 byte-quote builder (see memory_table.h): unified
// layer-by-expert matrix, MTP tail rows with two-bill accounting, independent
// external-drafter sub-matrices, KV cells that are never borrowable,
// PLE lookup tables and vision model parts, and on-demand re-quoting. All
// capacity bytes come from backend ABI quotes; core never sums raw weight
// bytes.
#include "core/plan/memory_table.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace flyx::plan {

std::string borrow_target_to_id_text(const std::string& raw) {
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

std::optional<std::string> borrow_target_from_id_text(const std::string& encoded) {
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
                                int hosted_copies, int kv_full_precision_rows, interfaces::PrefillOrder order,
                                interfaces::ColdExpertPath cold_path, const std::optional<std::string>& borrow_target,
                                int rows_per_pass) {
  char base[160];
  std::snprintf(base, sizeof(base), "L%d/E%d/D%d/H%d/S%d", gpu_layers, gpu_experts_per_layer, device_positions,
                hosted_copies, kv_full_precision_rows);
  std::string out = base;
  if (order == interfaces::PrefillOrder::layer_by_layer) out += "/Olayer_by_layer";
  if (cold_path == interfaces::ColdExpertPath::gpu_and_cpu) {
    out += "/Pgpu_and_cpu";
  } else if (cold_path == interfaces::ColdExpertPath::cpu) {
    out += "/Pcpu";
  }
  if (borrow_target) out += "/B" + borrow_target_to_id_text(*borrow_target);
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

bool validate_quote_request_common(const QuoteRequest& req, std::string* refuse_reason) {
  auto fail = [&](const char* msg) {
    if (refuse_reason) *refuse_reason = msg;
    return false;
  };
  if (req.layout.max_ctx <= 0) return fail("invalid layout max_ctx <= 0: session context must be positive");
  if (req.committed_sessions < 1)
    return fail("quote committed_sessions < 1: caller passes the real committed session count explicitly");
  if (req.current_candidate_id && req.current_candidate_id->empty()) return fail("invalid empty current_candidate_id");
  return true;
}

bool seq_layout_equal(const flyx_seq_layout& a, const flyx_seq_layout& b) {
  return a.max_ctx == b.max_ctx && a.device_positions == b.device_positions && a.method == b.method &&
         a.method_arg == b.method_arg && a.copy_host == b.copy_host && a.strata_from == b.strata_from;
}

bool same_placement_for_support(const QuoteRequest& a, const QuoteRequest& b) {
  return a.gpu_layers == b.gpu_layers && a.gpu_experts_per_layer == b.gpu_experts_per_layer &&
         a.rows_per_pass == b.rows_per_pass && a.order == b.order && a.cold_path == b.cold_path &&
         a.kv_full_precision_rows == b.kv_full_precision_rows && a.borrow_target == b.borrow_target &&
         seq_layout_equal(a.layout, b.layout);
}

bool parse_candidate_id(const std::string& id, int* gpu_layers, int* gpu_experts, int* dev_pos, int* hosted_copies,
                        int* kv_full_rows, interfaces::PrefillOrder* order, interfaces::ColdExpertPath* cold_path,
                        std::optional<std::string>* borrow_target, int* rows_per_pass) {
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
      const auto decoded = borrow_target_from_id_text(tok.substr(1));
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
  if (gpu_layers) *gpu_layers = l;
  if (gpu_experts) *gpu_experts = e;
  if (dev_pos) *dev_pos = d;
  if (hosted_copies) *hosted_copies = h;
  if (kv_full_rows) *kv_full_rows = s;
  if (order) *order = parsed_order;
  if (cold_path) *cold_path = parsed_cold;
  if (borrow_target) *borrow_target = std::move(parsed_borrow);
  if (rows_per_pass) *rows_per_pass = parsed_rows;
  return true;
}

}  // namespace

std::string MemoryNeeded::CandidateQuote::make_quote_id() const {
  std::vector<int> sorted_drafters;
  sorted_drafters.reserve(drafter_pcie_traffic.size());
  for (const auto& d : drafter_pcie_traffic) sorted_drafters.push_back(d.drafter_id);
  std::sort(sorted_drafters.begin(), sorted_drafters.end());
  sorted_drafters.erase(std::unique(sorted_drafters.begin(), sorted_drafters.end()), sorted_drafters.end());
  std::string out = "Q|L" + std::to_string(memory_table_id) + "|C" + std::to_string(max_ctx) + "|KV" +
                    std::to_string(kv_storage_method) + ":" + std::to_string(kv_storage_method_value) + ":" +
                    std::to_string(kv_host_copy_mode) + "|N" + std::to_string(committed_sessions) + "|PO" +
                    (pre_open ? "1" : "0") + "|SH" + (shadow_only ? "1" : "0") + "|RF" +
                    (return_bytes.has_value() ? std::to_string(*return_bytes) : std::string("none")) + "|M";
  if (sorted_drafters.empty()) {
    out += "none";
  } else {
    for (size_t i = 0; i < sorted_drafters.size(); ++i) {
      if (i > 0) out += ',';
      out += std::to_string(sorted_drafters[i]);
    }
  }
  out += "|PRIOR" + (prior_candidate_id.has_value() ? ("v:" + borrow_target_to_id_text(*prior_candidate_id))
                                                 : std::string("none"));
  if (prior_candidate_id.has_value() && !prior_layout_matches) out += "|PLM0";
  if (gpu_experts_per_layer > 0 && !layer_residency.empty()) {
    out += "|EX";
    for (const auto& layer : layer_residency) out += std::to_string(layer.resident_experts) + ",";
  }
  out += "|ID" + candidate_id;
  return out;
}

std::optional<MemoryNeeded::CandidateQuote::MemoryToReserve> MemoryNeeded::CandidateQuote::memory_to_reserve(
    std::string* refuse_reason, std::optional<int> override_sessions) const {
  auto refuse = [&](const std::string& msg) -> std::optional<MemoryToReserve> {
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
  if (committed_sessions < 1) return refuse("quote committed_sessions < 1: caller passes the real count explicitly");
  if (override_sessions && *override_sessions < 1) return refuse("override committed_sessions < 1");
  const int effective_sessions = override_sessions.value_or(committed_sessions);
  MemoryToReserve out;
  if (pre_open) {
    if (max_ctx <= 0) return refuse("pre-open quote missing max_ctx");
    if (!return_bytes.has_value() || *return_bytes == 0)
      return refuse("pre-open quote missing return_bytes fence");
    const uint64_t sessions = uint64_t(effective_sessions);
    out.session_device = sat_mul(session.device_bytes, sessions);
    out.session_pinned = sat_mul(session.pinned_ram_bytes, sessions);
    out.session_pageable = sat_mul(session.pageable_ram_bytes, sessions);
    out.quoted_context_bytes = sat_add(sat_add(out.session_device, out.session_pinned), out.session_pageable);
    if (out.quoted_context_bytes == 0) return refuse("pre-open quote missing session context bytes");
    out.return_fence = *return_bytes;
    out.new_workspace_bytes = workspace_bytes;
    out.session_growth_bytes = out.session_device;
    out.new_pinned = sat_add(pinned_ram_bytes, out.session_pinned);
  } else {
    const uint64_t sessions = uint64_t(effective_sessions);
    out.session_device = sat_mul(session.device_bytes, sessions);
    out.session_pinned = sat_mul(session.pinned_ram_bytes, sessions);
    out.session_pageable = sat_mul(session.pageable_ram_bytes, sessions);
    out.quoted_context_bytes = sat_add(sat_add(out.session_device, out.session_pinned), out.session_pageable);
    out.return_fence = return_bytes.value_or(0);
    const bool is_stay = prior_candidate_id.has_value() && *prior_candidate_id == candidate_id && prior_layout_matches;
    out.new_workspace_bytes = is_stay ? 0 : workspace_bytes;
    out.session_growth_bytes = is_stay ? 0 : sat_mul(session_growth_bytes, sessions);
    if (!prior_candidate_id.has_value()) {
      out.new_pinned = sat_add(pinned_ram_bytes, out.session_pinned);
    } else if (is_stay) {
      out.new_pinned = 0;
    } else {
      const uint64_t weight_new_pinned =
          pinned_ram_bytes == 0 ? 0 : new_pinned_weight_bytes.value_or(pinned_ram_bytes);
      out.new_pinned = sat_add(weight_new_pinned, sat_mul(session_pinned_growth_bytes, sessions));
    }
  }
  out.device_admission = sat_add(sat_add(device_bytes, out.session_device), workspace_bytes);
  out.device_total = sat_add(out.device_admission, out.return_fence);
  out.pinned = sat_add(pinned_ram_bytes, out.session_pinned);
  out.pageable = sat_add(pageable_ram_bytes, out.session_pageable);
  if (pre_open || !prior_candidate_id.has_value()) {
    out.prior_pinned = 0;
    out.prior_pageable = 0;
    out.new_pinned_bytes = out.pinned;
    out.new_pageable_bytes = out.pageable;
  } else {
    const bool is_stay = *prior_candidate_id == candidate_id && prior_layout_matches;
    if (is_stay) {
      out.prior_pinned = out.pinned;
      out.prior_pageable = out.pageable;
      out.new_pinned_bytes = 0;
      out.new_pageable_bytes = 0;
    } else {
      const uint64_t sessions = uint64_t(effective_sessions);
      out.prior_pinned = sat_add(prior_pinned_ram_bytes, sat_mul(prior_session_pinned_ram_bytes, sessions));
      out.prior_pageable = sat_add(prior_pageable_ram_bytes, sat_mul(prior_session_pageable_ram_bytes, sessions));
      out.new_pinned_bytes = out.pinned > out.prior_pinned ? out.pinned - out.prior_pinned : 0;
      out.new_pageable_bytes = out.pageable > out.prior_pageable ? out.pageable - out.prior_pageable : 0;
    }
  }
  return out;
}

namespace {

void sync_ledger_epoch(uint64_t current_epoch, uint64_t* ledger_epoch,
                       std::map<std::string, MemoryNeeded::CandidateQuote>* ledger,
                       std::map<std::string, QuoteRequest>* requests,
                       std::map<std::string, std::vector<int>>* demoted = nullptr) {
  if (*ledger_epoch != current_epoch) {
    ledger->clear();
    if (requests) requests->clear();
    if (demoted) demoted->clear();
    *ledger_epoch = current_epoch;
  }
}

bool same_seq_layout(const flyx_seq_layout& a, const flyx_seq_layout& b) {
  return a.max_ctx == b.max_ctx && a.device_positions == b.device_positions &&
         a.method == b.method && a.method_arg == b.method_arg &&
         a.copy_host == b.copy_host && a.strata_from == b.strata_from;
}

uint64_t sat_add_u64_local(uint64_t a, uint64_t b) {
  return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

bool ordered_device_peak_fits(const MemoryNeeded::CandidateQuote& q,
                              const MemoryNeeded::CandidateQuote::MemoryToReserve& need,
                              std::optional<uint64_t> vram_free, uint64_t fence, bool is_settle,
                              bool include_fence, std::string* refuse_reason) {
  auto refuse = [&](const std::string& msg) {
    if (refuse_reason) *refuse_reason = msg;
    return false;
  };
  if (q.pre_open) {
    if (is_settle) return refuse("pre-open reservation cannot call settle_return");
    const uint64_t total = include_fence ? sat_add_u64_local(need.device_admission, fence) : need.device_admission;
    if (!vram_free.has_value()) {
      if (include_fence || need.device_total > 0 || q.pre_open) {
        return refuse(include_fence ? "unknown_room: live device headroom unknown for pre-open admission"
                                    : "unknown_room: live VRAM unknown for cold open admission, nothing moved");
      }
      return true;
    }
    if (total > *vram_free) {
      return refuse(include_fence ? "pre-open device headroom short: admission plus return exceeds backend"
                                  : "insufficient live VRAM: stored admission exceeds live free_vram, nothing moved");
    }
    return true;
  }
  if (!include_fence && !q.prior_candidate_id.has_value()) {
    if (!vram_free.has_value()) {
      if (need.device_total > 0 || q.pre_open) {
        return refuse("unknown_room: live VRAM unknown for cold open admission, nothing moved");
      }
      return true;
    }
    if (need.device_admission > *vram_free) {
      return refuse("insufficient live VRAM: stored admission exceeds live free_vram, nothing moved");
    }
    return true;
  }
  if (is_settle) {
    if (!q.upload_bytes.has_value()) {
      return refuse("unknown upload_bytes: settle_return requires explicit quoted upload_bytes");
    }
    const uint64_t settle_peak =
        sat_add_u64_local(sat_add_u64_local(*q.upload_bytes, need.new_workspace_bytes), need.session_growth_bytes);
    if (!vram_free.has_value()) {
      if (settle_peak > 0) {
        return refuse("unknown_room: live device headroom unknown for settle");
      }
      return true;
    }
    if (settle_peak > *vram_free) {
      return refuse("settle device headroom short: upload, workspace, and session growth exceed backend");
    }
    return true;
  }
  if (include_fence && !q.upload_bytes.has_value()) {
    return refuse("unknown upload_bytes: non-pre-open move requires explicit quoted upload_bytes");
  }
  const uint64_t upload = q.upload_bytes.value_or(0);
  const uint64_t pre_shrink_peak = sat_add_u64_local(upload, need.session_growth_bytes);
  const uint64_t no_fence_peak = sat_add_u64_local(pre_shrink_peak, need.new_workspace_bytes);
  if (!vram_free.has_value()) {
    const uint64_t req = include_fence ? sat_add_u64_local(no_fence_peak, fence) : no_fence_peak;
    if (req > 0) {
      return refuse(include_fence ? "unknown_room: live device headroom unknown for move"
                                  : "unknown_room: live VRAM unknown for incremental move, nothing moved");
    }
    return true;
  }
  const uint64_t post_shrink_avail =
      q.borrow_target.has_value() ? sat_add_u64_local(*vram_free, q.download_bytes.value_or(0)) : *vram_free;
  if (pre_shrink_peak > *vram_free || no_fence_peak > post_shrink_avail) {
    return refuse(include_fence ? "device headroom short: upload, workspace, session growth, and return exceed backend"
                                : "insufficient live VRAM: incremental peak exceeds live free_vram, nothing moved");
  }
  if (include_fence) {
    const uint64_t with_fence_peak = sat_add_u64_local(no_fence_peak, fence);
    if (with_fence_peak > post_shrink_avail) {
      return refuse("device headroom short: upload, workspace, session growth, and return exceed backend");
    }
  }
  return true;
}

std::vector<int> merge_demoted_drafters(const std::vector<int>& base, const std::vector<int>& extra) {
  std::vector<int> merged = base;
  for (int id : extra) {
    if (std::find(merged.begin(), merged.end(), id) == merged.end()) merged.push_back(id);
  }
  return merged;
}

}  // namespace

int new_planner_max_prefill_rows(int backend_max_rows, int fit_ctx, int base_rows, int align_rows) {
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

// Memory matrix: structural checks, two-bill MTP, drafter independence,
// dual host ceilings, legal widths, enumeration, and on-demand re-quoting.
// All bytes are backend-quoted; missing quotes refuse naming the resource.

std::optional<std::string> MemoryTable::check_entry(const MemoryEntry& e) {
  if (e.kind == MemoryEntry::Kind::kv_part && e.borrowable)
    return std::string("KV cells are never borrowable: layer ") + std::to_string(e.layer);
  if (e.kind == MemoryEntry::Kind::drafter_part && e.drafter_id < 0)
    return std::string("external drafter cell must carry a drafter id");
  if ((e.kind == MemoryEntry::Kind::moe_expert || e.kind == MemoryEntry::Kind::whole_layer ||
       e.kind == MemoryEntry::Kind::mtp_layer) &&
      e.drafter_id >= 0)
    return std::string("target weight roles never live in a drafter scope");
  if (e.drafter_id >= 0 && !e.demotable)
    return std::string("external drafter cell must be marked demotable while target layers never are");
  if (e.drafter_id < 0 && e.demotable) return std::string("target layers are never demoted or dropped");
  if (e.kind == MemoryEntry::Kind::whole_layer && e.expert != -1)
    return std::string("dense layers are single-column rows (expert == -1)");
  if (e.kind == MemoryEntry::Kind::ple_part && e.table < 0)
    return std::string("PLE table cell must carry a table id");
  if (e.kind == MemoryEntry::Kind::mtp_layer && e.drafter_id >= 0)
    return std::string("MTP tail rows belong to the target matrix, never a drafter");
  if (e.layer_group < 0) return std::string("negative layer group");
  if ((e.kind == MemoryEntry::Kind::moe_expert || e.kind == MemoryEntry::Kind::whole_layer ||
       e.kind == MemoryEntry::Kind::mtp_layer || e.kind == MemoryEntry::Kind::kv_part ||
       e.kind == MemoryEntry::Kind::drafter_part) &&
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
  if (!drafter_uses_own_entries(entries, &why)) return why;
  // MTP tail rows are the target matrix last rows: no target non-MTP *weight*
  // row past the first MTP row. A kv_part on an MTP row is explicitly allowed;
  // PLE lookup tables and vision parts are not target weight rows.
  int mtp_first = INT32_MAX;
  for (const auto& e : entries) {
    if (e.drafter_id >= 0) continue;
    if (e.kind == MemoryEntry::Kind::mtp_layer) mtp_first = std::min(mtp_first, e.layer);
  }
  if (mtp_first != INT32_MAX) {
    for (const auto& e : entries) {
      if (e.drafter_id >= 0) continue;
      if (e.layer < mtp_first) continue;
      if (e.kind == MemoryEntry::Kind::mtp_layer) continue;
      if (e.kind == MemoryEntry::Kind::kv_part) continue;
      if (e.kind == MemoryEntry::Kind::ple_part) continue;
      if (e.kind == MemoryEntry::Kind::vision_part) continue;
      return std::string("MTP tail rows must be the matrix last rows");
    }
  }
  // Duplicate coordinates within one model scope are rejected; distinct
  // scopes (different drafter_id) may each hold their own (layer, expert).
  // KV can occupy several tiers. A streamed dense layer can have one cell
  // for its pinned weights and another for its pageable weights.
  for (size_t i = 0; i < entries.size(); ++i) {
    for (size_t j = i + 1; j < entries.size(); ++j) {
      const auto& a = entries[i];
      const auto& b = entries[j];
      if (a.drafter_id != b.drafter_id) continue;
      if (a.kind == b.kind && a.layer == b.layer && a.expert == b.expert && a.table == b.table) {
        if (a.kind == MemoryEntry::Kind::kv_part && a.location != b.location) continue;
        const bool split_host_weights =
            a.kind == MemoryEntry::Kind::whole_layer &&
            ((a.location == MemoryLocation::pinned_ram && b.location == MemoryLocation::pageable_ram) ||
             (a.location == MemoryLocation::pageable_ram && b.location == MemoryLocation::pinned_ram));
        if (split_host_weights) continue;
        return std::string("duplicate matrix cell in one model scope");
      }
    }
  }
  return std::nullopt;
}

MemoryTable::MtpBytes MemoryTable::mtp_bytes(uint64_t context_bytes, uint64_t predict_bytes_per_depth,
                                             int speculative_depth) {
  MtpBytes out;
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

bool MemoryTable::drafter_uses_own_entries(const std::vector<MemoryEntry>& entries, std::string* reason) {
  // Model-scoped independence: distinct models (different drafter_id) each
  // hold their own coordinates. Only scope violations are rejected here:
  // drafter cells in the target scope and target weights in a drafter scope.
  (void)reason;
  for (const auto& e : entries) {
    if (e.kind == MemoryEntry::Kind::drafter_part && e.drafter_id < 0) return false;
    if ((e.kind == MemoryEntry::Kind::moe_expert || e.kind == MemoryEntry::Kind::whole_layer ||
         e.kind == MemoryEntry::Kind::mtp_layer) &&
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

std::vector<QuoteRequest> MemoryTable::make_quote_requests(const CandidatesToQuote& opts,
                                                           const flyx_seq_layout& base_layout) {
  std::vector<QuoteRequest> out;
  if (opts.gpu_layers.empty() || opts.gpu_experts.empty()) return out;
  if (opts.orders.empty() || opts.paths.empty() || opts.kv_rows.empty()) return out;
  const std::vector<int> widths = legal_widths(opts.base_rows, opts.align_rows, opts.max_rows);
  if (widths.empty()) return out;
  for (int gl : opts.gpu_layers) {
    for (int ge : opts.gpu_experts) {
      for (int rows : widths) {
        for (interfaces::PrefillOrder order : opts.orders) {
          for (interfaces::ColdExpertPath path : opts.paths) {
            for (int kv : opts.kv_rows) {
              if (gl < 0 || ge < 0 || rows <= 0 || kv < 0) continue;
              QuoteRequest req;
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
              req.layer_residency = opts.layer_residency;
              req.device_positions_per_cache = opts.device_positions_per_cache;
              req.copy_host_per_cache = opts.copy_host_per_cache;
              out.push_back(req);
            }
          }
        }
      }
    }
  }
  return out;
}

std::optional<MemoryNeeded> MemoryTable::quote_again_if_outdated(
    uint64_t quote_version, const QuoteRequest& req, const std::optional<AvailableMemory>& live_snapshot,
    std::string* refuse_reason, const std::optional<AvailableMemory>* post_quote_snapshot) const {
  if (refuse_reason) refuse_reason->clear();
  if (is_current(quote_version, live_snapshot) && default_model_set_matches()) return std::nullopt;
  return memory_needed(req, live_snapshot, refuse_reason, post_quote_snapshot);
}

std::optional<MemoryNeeded> MemoryTable::quote_all_again_if_outdated(
    uint64_t quote_version, const std::vector<QuoteRequest>& reqs,
    const std::optional<AvailableMemory>& live_snapshot, std::string* refuse_reason,
    const std::optional<AvailableMemory>* post_quote_snapshot) const {
  if (refuse_reason) refuse_reason->clear();
  if (is_current(quote_version, live_snapshot) && default_model_set_matches()) return std::nullopt;
  return memory_needed_many(reqs, live_snapshot, refuse_reason, post_quote_snapshot);
}

namespace {
// Structural bounds from the populated target matrix.
int target_weight_layers(const std::vector<MemoryEntry>& entries) {
  int top = -1;
  for (const auto& e : entries) {
    if (e.drafter_id >= 0) continue;
    if (e.kind != MemoryEntry::Kind::moe_expert && e.kind != MemoryEntry::Kind::whole_layer &&
        e.kind != MemoryEntry::Kind::mtp_layer)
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
bool validate_traffic_term(const MemoryNeeded::CandidateQuote::PcieTraffic& term,
                           MemoryNeeded::CandidateQuote::Phase expected_phase, const char* wrong_phase_msg,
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
    if (term.counted_by == MemoryNeeded::CandidateQuote::BytesCountedBy::measurement && term.scope.empty()) {
      if (refuse_reason) *refuse_reason = missing_scope_msg;
      return false;
    }
    return true;
  }
  if (!MemoryNeeded::CandidateQuote::unit_valid_for_phase(term.unit, term.phase)) {
    if (refuse_reason) *refuse_reason = wrong_unit_msg;
    return false;
  }
  if (term.counted_by == MemoryNeeded::CandidateQuote::BytesCountedBy::measurement && term.scope.empty()) {
    if (refuse_reason) *refuse_reason = missing_scope_msg;
    return false;
  }
  return true;
}
bool validate_disk_read_term(const MemoryNeeded::CandidateQuote::DiskRead& term,
                             MemoryNeeded::CandidateQuote::Phase expected_phase, const char* wrong_phase_msg,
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
    if (term.counted_by == MemoryNeeded::CandidateQuote::BytesCountedBy::measurement && term.scope.empty()) {
      if (refuse_reason) *refuse_reason = missing_scope_msg;
      return false;
    }
    return true;
  }
  if (!MemoryNeeded::CandidateQuote::unit_valid_for_phase(term.unit, term.phase)) {
    if (refuse_reason) *refuse_reason = wrong_unit_msg;
    return false;
  }
  if (term.counted_by == MemoryNeeded::CandidateQuote::BytesCountedBy::measurement && term.scope.empty()) {
    if (refuse_reason) *refuse_reason = missing_scope_msg;
    return false;
  }
  return true;
}
}  // namespace

std::optional<MemoryTable::MainModelMemory> MemoryTable::split_load_estimate(
    const flyx_load_estimate& est, uint64_t mtp_device, uint64_t mtp_pinned, uint64_t mtp_pageable,
    uint64_t active_drafter_device, uint64_t active_drafter_pinned, uint64_t active_drafter_pageable,
    uint64_t ple_device, uint64_t ple_pinned, uint64_t ple_pageable, uint64_t vision_device,
    uint64_t vision_pinned, uint64_t vision_pageable, std::string* refuse_reason) {
  auto refuse = [&](const std::string& reason) -> std::optional<MainModelMemory> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (est.draft_weights_bytes > est.weights_bytes)
    return refuse("inconsistent load estimate: draft_weights_bytes exceeds weights_bytes");
  if (est.draft_weights_bytes > 0 && active_drafter_device > est.draft_weights_bytes)
    return refuse("inconsistent load estimate: active_drafter_device exceeds draft_weights_bytes");
  auto add4 = [](uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint64_t* out) {
    if (a > UINT64_MAX - b) return false;
    const uint64_t ab = a + b;
    if (ab > UINT64_MAX - c) return false;
    const uint64_t abc = ab + c;
    if (abc > UINT64_MAX - d) return false;
    *out = abc + d;
    return true;
  };
  uint64_t non_target_device = 0;
  if (!add4(mtp_device, active_drafter_device, ple_device, vision_device, &non_target_device))
    return refuse("inconsistent load estimate: non-target device components overflow uint64_t");
  if (non_target_device > est.weights_bytes)
    return refuse("inconsistent load estimate: non-target device components exceed weights_bytes");
  uint64_t non_target_pinned = 0;
  if (!add4(mtp_pinned, active_drafter_pinned, ple_pinned, vision_pinned, &non_target_pinned))
    return refuse("inconsistent load estimate: non-target pinned components overflow uint64_t");
  if (non_target_pinned > est.offload_pinned_bytes)
    return refuse("inconsistent load estimate: non-target pinned components exceed offload_pinned_bytes");
  uint64_t non_target_pageable = 0;
  if (!add4(mtp_pageable, active_drafter_pageable, ple_pageable, vision_pageable, &non_target_pageable))
    return refuse("inconsistent load estimate: non-target pageable components overflow uint64_t");
  if (non_target_pageable > est.offload_pageable_bytes)
    return refuse("inconsistent load estimate: non-target pageable components exceed offload_pageable_bytes");
  MainModelMemory out;
  out.device_bytes = est.weights_bytes - non_target_device;
  out.pinned_ram_bytes = est.offload_pinned_bytes - non_target_pinned;
  out.pageable_ram_bytes = est.offload_pageable_bytes - non_target_pageable;
  return out;
}

bool MemoryTable::check_for_memory_changes(const std::optional<AvailableMemory>& snap,
                                           std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) {
    if (refuse_reason) *refuse_reason = reason;
    return false;
  };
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

bool MemoryTable::default_model_set_matches() const {
  return !last_active_drafters_ || *last_active_drafters_ == compute_active_drafters(entries_, demoted_);
}

uint64_t MemoryTable::next_memory_table_id() {
  static std::atomic<uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

void MemoryTable::advance_quote_version() { ++epoch_; }

void MemoryTable::sync_issued_quotes_epoch() const {
  sync_ledger_epoch(epoch_, &issued_quotes_epoch_, &issued_quotes_, &issued_requests_, &issued_demoted_);
}

std::optional<QuoteRequest> MemoryTable::issued_request_for(const std::string& quote_id) const {
  sync_issued_quotes_epoch();
  const auto it = issued_requests_.find(quote_id);
  if (it == issued_requests_.end()) return std::nullopt;
  return it->second;
}

const MemoryTable::ObservedCandidateSizing* MemoryTable::find_observed_sizing(const QuoteRequest& req) const {
  const ObservedCandidateSizing* loose = nullptr;
  for (const auto& c : observed_.candidates) {
    if (!same_placement_for_support(c.request, req)) continue;
    if (c.request.committed_sessions == req.committed_sessions && c.request.pre_open == req.pre_open &&
        c.request.current_candidate_id == req.current_candidate_id) {
      return &c;
    }
    if (!loose) loose = &c;
  }
  return loose;
}

std::optional<MemoryNeeded::CandidateQuote> MemoryTable::read_issued_quote(
    uint64_t quote_version, const std::string& quote_id, const std::optional<AvailableMemory>& snap_before,
    std::string* refuse_reason, const ObservedCandidateSizing* revalidated_sizing) const {
  return read_issued_quote_checked(quote_version, quote_id, snap_before, nullptr, nullptr, refuse_reason,
                                   revalidated_sizing);
}

std::optional<MemoryNeeded::CandidateQuote> MemoryTable::read_issued_quote_checked(
    uint64_t quote_version, const std::string& quote_id, const std::optional<AvailableMemory>& snap_before_in,
    const std::optional<AvailableMemory>* snap_after_in, AvailableMemory* snap_after_out,
    std::string* refuse_reason, const ObservedCandidateSizing* revalidated_sizing) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded::CandidateQuote> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  // Caller-supplied resource snapshots bracket the sizing query and catch stale headroom.
  std::optional<AvailableMemory> snap_before = snap_before_in;
  if (!snap_before) {
    if (last_snapshot_) {
      advance_epoch();
      last_snapshot_.reset();
      sync_issued_quotes_epoch();
    }
    return refuse("no resource snapshot quote: machine room unknown, never unbounded");
  }
  // Headroom ticks do not invalidate issued bills here; the re-quote below compares bills byte-for-byte and the
  // admission checks the bill against live headroom. A resource_version bump (machine change) still invalidates;
  // only a bill/placement change advances the epoch otherwise (below).
  if (last_snapshot_ && snap_before && last_snapshot_->resource_version != snap_before->resource_version) {
    advance_epoch();
    last_snapshot_ = snap_before;
    sync_issued_quotes_epoch();
    return refuse("stale quote epoch: live resource state changed before revalidation (headroom changed), nothing moved");
  }
  last_snapshot_ = snap_before;
  sync_issued_quotes_epoch();
  if (quote_version != epoch_) {
    return refuse("stale quote epoch: quote at " + std::to_string(quote_version) + ", table at " +
                 std::to_string(epoch_));
  }
  if (quote_id.empty()) return refuse("empty quote_id");
  const auto it = issued_quotes_.find(quote_id);
  if (it == issued_quotes_.end()) return refuse("unknown quote_id: not issued by L2 at current epoch");
  const MemoryNeeded::CandidateQuote& stored = it->second;
  if (stored.memory_table_id != memory_table_id_) {
    return refuse("quote ledger mismatch: reference issued on another table (ledger " +
                 std::to_string(stored.memory_table_id) + " != " + std::to_string(memory_table_id_) + ")");
  }
  if (stored.quote_id != quote_id || stored.quote_version != quote_version) {
    return refuse("quote reference mismatch: (quote_version, quote_id) does not match issued bill");
  }
  const auto rit = issued_requests_.find(quote_id);
  if (rit == issued_requests_.end()) {
    return refuse("unknown quote origin: no issued request for quote_id at current epoch");
  }
  if (revalidated_sizing) {
    const auto& fresh_request = revalidated_sizing->request;
    const auto& issued_request = rit->second;
    if (!same_placement_for_support(fresh_request, issued_request) ||
        fresh_request.device_positions_per_cache != issued_request.device_positions_per_cache ||
        fresh_request.copy_host_per_cache != issued_request.copy_host_per_cache ||
        fresh_request.committed_sessions != issued_request.committed_sessions ||
        fresh_request.pre_open != issued_request.pre_open ||
        fresh_request.current_candidate_id != issued_request.current_candidate_id) {
      return refuse("fresh sizing does not match the issued placement");
    }
  }
  // Under the caller's barrier, compare the fresh observation with the issued bill.
  // A live bill change advances the epoch, clears the ledger and refuses the old bill.
  const auto dit = issued_demoted_.find(quote_id);
  const std::vector<int>& quote_demoted = dit != issued_demoted_.end() ? dit->second : demoted_;
  const std::vector<int> active_before = compute_active_drafters(entries_, quote_demoted);
  if (last_active_drafters_ && *last_active_drafters_ != active_before) {
    advance_epoch();
    issued_quotes_.clear();
    issued_requests_.clear();
    issued_demoted_.clear();
    issued_quotes_epoch_ = epoch_;
    return refuse("live bill state changed: active drafter set changed under held barrier");
  }
  std::string recompute_reason;
  auto fresh = quote_one(rit->second, *snap_before, quote_demoted, &recompute_reason, revalidated_sizing);
  // AFTER quote_one, compare post-quote headroom AND active drafters. A genuine bill/placement change (drafter
  // set, weight/session/workspace/traffic/move bytes, or headroom short of the bill) invalidates; a pure headroom
  // tick with the same bill that still fits proceeds (compare the issued bill directly against current headroom).
  const std::optional<AvailableMemory> snap_after = snap_after_in ? *snap_after_in : snap_before;
  const std::vector<int> active_after = compute_active_drafters(entries_, quote_demoted);
  if (active_after != active_before ||
      (last_active_drafters_ && *last_active_drafters_ != active_after)) {
    advance_epoch();
    issued_quotes_.clear();
    issued_requests_.clear();
    issued_demoted_.clear();
    issued_quotes_epoch_ = epoch_;
    last_snapshot_ = snap_after ? snap_after : snap_before;
    return refuse("live resource state changed mid-revalidation: nothing moved");
  }
  if (snap_after && *snap_after != *snap_before) {
    // Headroom ticked: re-quote against the new snapshot; proceed where the bill is unchanged (placement same).
    std::string tick_reason;
    auto ticked = quote_one(rit->second, *snap_after, quote_demoted, &tick_reason, revalidated_sizing);
    if (ticked && !ticked->candidates.empty() && ticked->candidates.front() == stored) {
      last_snapshot_ = snap_after;
      snap_before = snap_after;
      fresh = std::move(ticked);
    } else {
      advance_epoch();
      issued_quotes_.clear();
      issued_requests_.clear();
      issued_demoted_.clear();
      issued_quotes_epoch_ = epoch_;
      last_snapshot_ = snap_after;
      return refuse("live resource state changed mid-revalidation: nothing moved");
    }
  } else if (!snap_after) {
    advance_epoch();
    issued_quotes_.clear();
    issued_requests_.clear();
    issued_demoted_.clear();
    issued_quotes_epoch_ = epoch_;
    last_snapshot_ = snap_before;
    return refuse("live resource state changed mid-revalidation: nothing moved");
  }
  if (!fresh || fresh->candidates.empty()) {
    advance_epoch();
    issued_quotes_.clear();
    issued_requests_.clear();
    issued_demoted_.clear();
    issued_quotes_epoch_ = epoch_;
    last_snapshot_ = snap_after;
    return refuse(std::string("live bill state changed: live backend re-quote refused (") +
                  (recompute_reason.empty() ? "unknown" : recompute_reason) + ")");
  }
  const auto& recomputed = fresh->candidates.front();
  if (recomputed != stored) {
    advance_epoch();
    issued_quotes_.clear();
    issued_requests_.clear();
    issued_demoted_.clear();
    issued_quotes_epoch_ = epoch_;
    last_snapshot_ = snap_after;
    return refuse("live bill state changed: weight, session, workspace, traffic, or move bytes changed");
  }
  // One unified ordered peak check: cold opens fit admission in live VRAM, and
  // post-open borrows credit shrink download_bytes first before checking
  // workspace against post-shrink free VRAM.
  {
    std::string adm_reason;
    const auto need = stored.memory_to_reserve(&adm_reason);
    if (!need) return refuse(adm_reason);
    const std::optional<uint64_t> snap_vram =
        snap_after->free_vram_known ? std::optional<uint64_t>(snap_after->free_vram) : std::nullopt;
    std::string peak_err;
    if (!ordered_device_peak_fits(stored, *need, snap_vram, 0, /*is_settle=*/false,
                                  /*include_fence=*/false, &peak_err)) {
      return refuse(peak_err);
    }
  }
  if (snap_after_out) *snap_after_out = *snap_after;
  return stored;
}

bool MemoryTable::check_plan(
    uint64_t quote_version, const std::string& quote_id,
    bool barrier_held,
    const std::optional<AvailableMemory>& snap_before,
    std::string* refuse_reason,
    bool is_settle,
    std::optional<uint64_t> return_fence_override,
    std::optional<uint64_t> live_device_free,
    std::optional<uint64_t> live_pinned_free,
    std::optional<uint64_t> live_pageable_free,
    std::optional<int> override_sessions,
    const std::optional<AvailableMemory>* snap_after_in,
    const BoundSizing* revalidated_sizing) const {
  // Validate ONLY: no move callback exists on this entry, so by construction
  // nothing here can move. The eventual move re-validates fully inside
  // apply_plan (state may have changed since this pre-check).
  if (refuse_reason) refuse_reason->clear();
  if (shadow_only_) {
    if (refuse_reason) *refuse_reason = "frozen shadow quote cannot authorize apply or settle: live authority ledger required";
    return false;
  }
  return validated_plan_for_apply(quote_version, quote_id, barrier_held, snap_before, snap_after_in,
                                  is_settle, return_fence_override, live_device_free, live_pinned_free,
                                  live_pageable_free, override_sessions, refuse_reason, revalidated_sizing)
      .has_value();
}

std::optional<MemoryNeeded::CandidateQuote> MemoryTable::admit_plan(
    uint64_t quote_version, const std::string& quote_id,
    const std::optional<AvailableMemory>& snap_before,
    std::string* refuse_reason,
    bool is_settle,
    std::optional<uint64_t> return_fence_override,
    std::optional<uint64_t> live_device_free,
    std::optional<uint64_t> live_pinned_free,
    std::optional<uint64_t> live_pageable_free,
    std::optional<int> override_sessions,
    bool /*perform_move*/,
    const std::optional<AvailableMemory>* snap_after_in,
    const BoundSizing* revalidated_sizing) const {
  if (refuse_reason) refuse_reason->clear();
  if (shadow_only_) {
    if (refuse_reason) *refuse_reason = "frozen shadow quote cannot authorize apply or settle: live authority ledger required";
    return std::nullopt;
  }
  return validated_plan_for_apply(quote_version, quote_id, true, snap_before, snap_after_in,
                                  is_settle, return_fence_override, live_device_free, live_pinned_free,
                                  live_pageable_free, override_sessions, refuse_reason, revalidated_sizing);
}

std::optional<MemoryNeeded::CandidateQuote> MemoryTable::apply_plan(
    uint64_t quote_version, const std::string& quote_id,
    bool barrier_held,
    const std::optional<AvailableMemory>& snap_before,
    std::string* refuse_reason,
    bool is_settle,
    std::optional<uint64_t> return_fence_override,
    std::optional<uint64_t> live_device_free,
    std::optional<uint64_t> live_pinned_free,
    std::optional<uint64_t> live_pageable_free,
    std::optional<int> override_sessions,
    const std::optional<AvailableMemory>* snap_after_in,
    const BoundSizing* revalidated_sizing) const {
  if (refuse_reason) refuse_reason->clear();
  if (shadow_only_) {
    if (refuse_reason) {
      *refuse_reason = "frozen shadow quote cannot authorize apply or settle: live authority ledger required";
    }
    return std::nullopt;
  }
  // Re-validate fully at move time: state may have changed since the
  // pass-boundary check_plan pre-check (barrier, bills, headroom).
  // Pure validation only: core/exec owns running the backend move once this returns.
  return validated_plan_for_apply(quote_version, quote_id, barrier_held, snap_before, snap_after_in,
                                  is_settle, return_fence_override, live_device_free, live_pinned_free,
                                  live_pageable_free, override_sessions, refuse_reason, revalidated_sizing);
}

std::optional<MemoryNeeded::CandidateQuote> MemoryTable::validated_plan_for_apply(
    uint64_t quote_version, const std::string& quote_id,
    bool barrier_held,
    const std::optional<AvailableMemory>& snap_before,
    const std::optional<AvailableMemory>* snap_after_in,
    bool is_settle,
    std::optional<uint64_t> return_fence_override, std::optional<uint64_t> live_device_free,
    std::optional<uint64_t> live_pinned_free, std::optional<uint64_t> live_pageable_free,
    std::optional<int> override_sessions, std::string* refuse_reason,
    const BoundSizing* revalidated_sizing) const {
  auto refuse_quote = [&](const std::string& reason) -> std::optional<MemoryNeeded::CandidateQuote> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (!barrier_held) return refuse_quote("sole-request barrier lost during apply: nothing moved");

  const auto& final_headroom = snap_after_in ? *snap_after_in : snap_before;
  if (revalidated_sizing &&
      (!snap_before || !final_headroom || snap_before->sizing_inputs() != revalidated_sizing->inputs ||
       final_headroom->sizing_inputs() != revalidated_sizing->inputs))
    return refuse_quote("fresh sizing inputs differ from admission inputs");
  if (revalidated_sizing && snap_before->resource_version != final_headroom->resource_version)
    return refuse_quote("live resource state changed mid-revalidation: nothing moved");

  AvailableMemory snap_after;
  const auto resolved = read_issued_quote_checked(quote_version, quote_id, snap_before, snap_after_in, &snap_after,
                                                  refuse_reason,
                                                  revalidated_sizing ? &revalidated_sizing->sizing : nullptr);
  if (!resolved) return std::nullopt;
  if (resolved->shadow_only)
    return refuse_quote("frozen shadow quote cannot authorize apply or settle: live authority ledger required");

  const std::optional<int> effective_sessions =
      override_sessions.has_value() ? std::optional<int>(std::max(*override_sessions, resolved->committed_sessions))
                                    : std::nullopt;
  const auto need = resolved->memory_to_reserve(refuse_reason, effective_sessions);
  if (!need) return std::nullopt;
  if (return_fence_override.has_value() && resolved->return_bytes.has_value() &&
      *return_fence_override < need->return_fence) {
    return refuse_quote("insufficient return reservation: below quote return_bytes");
  }

  const std::optional<uint64_t> vram_free =
      !snap_after.free_vram_known
          ? std::nullopt
          : (live_device_free.has_value()
                 ? std::optional<uint64_t>(std::min(*live_device_free, snap_after.free_vram))
                 : std::optional<uint64_t>(snap_after.free_vram));
  const uint64_t fence = return_fence_override.has_value() ? std::max(*return_fence_override, need->return_fence)
                                                            : need->return_fence;
  auto min_host_room = [](std::optional<uint64_t> snap_room, std::optional<uint64_t> caller_room)
      -> std::optional<uint64_t> {
    if (!snap_room.has_value()) return caller_room;
    if (!caller_room.has_value()) return snap_room;
    if (*snap_room == UINT64_MAX) return caller_room;
    if (*caller_room == UINT64_MAX) return snap_room;
    return std::min(*snap_room, *caller_room);
  };
  const auto pinned_room = min_host_room(snap_after.pinned_host_budget, live_pinned_free);
  const auto pageable_room = min_host_room(snap_after.pageable_host_budget, live_pageable_free);

  // Move-time admission peaks, always enforced (no deferred-validation
  // bypass): one ordered peak check shared across check_plan and apply_plan.
  {
    if (is_settle && !resolved->pre_open && fence == 0) {
      return refuse_quote("no return space fenced: nothing to settle");
    }
    std::string peak_err;
    if (!ordered_device_peak_fits(*resolved, *need, vram_free, fence, is_settle, /*include_fence=*/true, &peak_err)) {
      return refuse_quote(peak_err);
    }
  }
  if (need->new_pinned_bytes > 0) {
    if (!pinned_room.has_value()) {
      return refuse_quote("pinned headroom unknown");
    }
    if (*pinned_room != UINT64_MAX && need->new_pinned_bytes > *pinned_room) {
      return refuse_quote(is_settle ? "settle pinned headroom short"
                                    : (resolved->pre_open ? "pre-open pinned headroom short" : "pinned headroom short"));
    }
  }
  if (pageable_room.has_value() && *pageable_room != UINT64_MAX && need->new_pageable_bytes > *pageable_room) {
    return refuse_quote(is_settle ? "settle pageable headroom short"
                                  : (resolved->pre_open ? "pre-open pageable headroom short"
                                                        : "pageable headroom short"));
  }
  if (snap_after.total_host_budget.has_value() && *snap_after.total_host_budget != UINT64_MAX &&
      sat_add_u64(need->new_pinned_bytes, need->new_pageable_bytes) > *snap_after.total_host_budget) {
    return refuse_quote(is_settle ? "settle combined host headroom short"
                                  : (resolved->pre_open ? "pre-open combined host headroom short"
                                                        : "combined host headroom short"));
  }
  return resolved;
}

MemoryTable::ApplyObservation MemoryTable::verify_applied_plan(
    const MemoryNeeded::CandidateQuote& admitted, uint64_t observed_epoch, const std::string& candidate_id,
    const std::string& quote_id, const AvailableMemory& room, bool require_pinned_room) {
  if (observed_epoch <= admitted.quote_version) return ApplyObservation::stale_epoch;
  if (candidate_id != admitted.candidate_id) return ApplyObservation::wrong_candidate;
  if (quote_id != admitted.quote_id) return ApplyObservation::wrong_quote;
  if (!room.free_vram_known || (require_pinned_room && !room.pinned_host_budget) || !room.pageable_host_budget)
    return ApplyObservation::unknown_room;
  return ApplyObservation::verified;
}

bool MemoryTable::is_current(const MemoryNeeded& quote, const std::optional<AvailableMemory>& snap) const {
  if (!check_for_memory_changes(snap)) return false;
  sync_issued_quotes_epoch();
  if (quote.quote_version != epoch_) return false;
  if (quote.candidates.empty()) return false;
  if (!last_active_drafters_ || quote.active_drafters != *last_active_drafters_) return false;
  if (!last_snapshot_ || quote.free_vram != last_snapshot_->free_vram ||
      quote.free_vram_known != last_snapshot_->free_vram_known ||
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

std::optional<MemoryNeeded> MemoryTable::quote_one(const QuoteRequest& req,
                                                   const AvailableMemory& snapshot,
                                                   const std::vector<int>& demoted,
                                                   std::string* refuse_reason,
                                                   const ObservedCandidateSizing* override_obs) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  {
    std::string shape_err;
    if (!shape_.valid(&shape_err)) return refuse("invalid memory size calculator: " + shape_err);
  }
  if (!validate_quote_request_common(req, refuse_reason)) return std::nullopt;
  if (req.gpu_layers < 0) return refuse("negative gpu_layers");
  if (req.gpu_experts_per_layer < 0) return refuse("negative gpu_experts_per_layer");
  if (observed_.has_supported_candidates) {
    if (!observed_.supported_candidates || observed_.supported_candidates->empty())
      return refuse("no supported candidates quote: backend placement list unknown or empty, never guessed");
    bool known = false;
    for (const auto& s : *observed_.supported_candidates) {
      if (same_placement_for_support(req, s)) {
        known = true;
        break;
      }
    }
    if (!known)
      return refuse("unsupported placement: request not in backend supported_candidates for this layout");
  }
  const int layers = target_weight_layers(entries_);
  const int max_experts = target_max_experts(entries_);
  if (req.gpu_layers > layers)
    return refuse("gpu_layers exceeds target matrix weight layers: candidate not in the populated matrix");
  if (req.gpu_experts_per_layer > max_experts)
    return refuse("gpu_experts_per_layer exceeds target matrix experts: candidate not in the populated matrix");
  const ObservedCandidateSizing* obs = override_obs ? override_obs : find_observed_sizing(req);
  if (!obs || !obs->main_model_memory)
    return refuse("no main_model_memory quote for candidate: target bytes unknown, never guessed");
  const auto& main_cap = obs->main_model_memory;
  if (!obs->seq_size) return refuse("no seq_size quote for candidate: session bytes unknown, never guessed");
  const auto& seq = obs->seq_size;
  if (seq->strata_from < 0) return refuse("invalid backend seq_size strata_from < 0");
  const int effective_switch = seq->strata_from;
  if (!obs->workspace_quote) return refuse("no workspace quote for candidate: pass buffers unknown, never 0");
  const auto& workspace_bytes = obs->workspace_quote;
  if (req.rows_per_pass <= 0) return refuse("no legal rows_per_pass enumerated for candidate");
  using Phase = MemoryNeeded::CandidateQuote::Phase;
  using BytesPer = MemoryNeeded::CandidateQuote::BytesPer;
  using BytesCountedBy = MemoryNeeded::CandidateQuote::BytesCountedBy;
  using PcieTraffic = MemoryNeeded::CandidateQuote::PcieTraffic;
  using DiskRead = MemoryNeeded::CandidateQuote::DiskRead;
  const uint64_t cand_device = main_cap->device_bytes;
  const uint64_t cand_pinned = main_cap->pinned_ram_bytes;
  const uint64_t cand_pageable = main_cap->pageable_ram_bytes;
  const uint64_t cand_cold = main_cap->cold_expert_ram_bytes;
  if (cand_cold > sat_add_u64(cand_pinned, cand_pageable))
    return refuse("inconsistent target host bill: cold_expert_ram_bytes exceeds host_pinned+host_pageable");
  const uint64_t target_general_host = sat_add_u64(cand_pinned, cand_pageable) - cand_cold;
  if (target_general_host > 0) {
    if (!main_cap->main_model_non_expert_prefill_pcie_traffic || !main_cap->main_model_non_expert_decode_pcie_traffic)
      return refuse("missing general weight traffic quote: non-zero general target host weights need prefill and decode terms");
    std::string gw_reason;
    if (!validate_traffic_term(*main_cap->main_model_non_expert_prefill_pcie_traffic, Phase::prefill,
                               "main_model_non_expert_prefill_pcie_traffic must have prefill phase",
                               "main_model_non_expert_prefill_pcie_traffic unit invalid for prefill phase",
                               "measured general weight traffic missing scope", &gw_reason))
      return refuse(gw_reason);
    if (!validate_traffic_term(*main_cap->main_model_non_expert_decode_pcie_traffic, Phase::decode,
                               "main_model_non_expert_decode_pcie_traffic must have decode phase",
                               "main_model_non_expert_decode_pcie_traffic unit invalid for decode phase",
                               "measured general weight traffic missing scope", &gw_reason))
      return refuse(gw_reason);
  } else {
    if (main_cap->main_model_non_expert_prefill_pcie_traffic) {
      std::string gw_reason;
      if (!validate_traffic_term(*main_cap->main_model_non_expert_prefill_pcie_traffic, Phase::prefill,
                                 "main_model_non_expert_prefill_pcie_traffic must have prefill phase",
                                 "main_model_non_expert_prefill_pcie_traffic unit invalid for prefill phase",
                                 "measured general weight traffic missing scope", &gw_reason))
        return refuse(gw_reason);
    }
    if (main_cap->main_model_non_expert_decode_pcie_traffic) {
      std::string gw_reason;
      if (!validate_traffic_term(*main_cap->main_model_non_expert_decode_pcie_traffic, Phase::decode,
                                 "main_model_non_expert_decode_pcie_traffic must have decode phase",
                                 "main_model_non_expert_decode_pcie_traffic unit invalid for decode phase",
                                 "measured general weight traffic missing scope", &gw_reason))
        return refuse(gw_reason);
    }
  }
  const uint64_t sess_device = seq->device;
  uint64_t sess_pinned = 0;
  uint64_t sess_pageable = 0;
  if (!split_seq_host_bytes(*seq, &sess_pinned, &sess_pageable, refuse_reason)) return std::nullopt;
  BytesCountedBy qsa_decode_counted_by = BytesCountedBy::estimate;
  BytesCountedBy qsa_prefill_counted_by = BytesCountedBy::estimate;
  std::string qsa_decode_scope;
  std::string qsa_prefill_scope;
  if (obs->has_qsa_pcie_traffic_counted_by) {
    const auto& prov = obs->qsa_pcie_traffic_counted_by;
    if (!prov)
      return refuse("no QSA traffic provenance quote: backend qsa_pcie_traffic_counted_by returned nullopt");
    if (prov->decode_counted_by == BytesCountedBy::measurement && prov->decode_scope.empty())
      return refuse("measured QSA traffic missing scope");
    if (prov->prefill_counted_by == BytesCountedBy::measurement && prov->prefill_scope.empty())
      return refuse("measured QSA traffic missing scope");
    qsa_decode_counted_by = prov->decode_counted_by;
    qsa_prefill_counted_by = prov->prefill_counted_by;
    qsa_decode_scope = prov->decode_scope;
    qsa_prefill_scope = prov->prefill_scope;
  }
  const std::string new_id =
      format_candidate_id(req.gpu_layers, req.gpu_experts_per_layer, seq->device_positions, seq->copies,
                          effective_switch, req.order, req.cold_path, req.borrow_target, req.rows_per_pass);
  // Resolve the prior source layout BEFORE deciding whether this transition is a
  // no-op stay: two distinct layouts (e.g. differing in max_ctx, method,
  // method_arg, or copy_host) can share the exact same candidate_id.
  int prior_l = 0, prior_e = 0, prior_d = 0, prior_h = 0, prior_s = 0, prior_r = 0;
  interfaces::PrefillOrder prior_order = interfaces::PrefillOrder::pass_by_pass;
  interfaces::ColdExpertPath prior_cold = interfaces::ColdExpertPath::gpu_reads_ram;
  std::optional<std::string> prior_borrow;
  flyx_seq_layout resolved_source_layout{};
  bool have_source_layout = false;
  bool same_layout_as_prior = !req.current_candidate_id.has_value() || req.pre_open;
  const MemoryNeeded::CandidateQuote* observed_prior = nullptr;
  if (!req.pre_open && req.current_candidate_id.has_value()) {
    if (!parse_candidate_id(*req.current_candidate_id, &prior_l, &prior_e, &prior_d, &prior_h, &prior_s,
                            &prior_order, &prior_cold, &prior_borrow, &prior_r)) {
      return refuse("invalid prior_candidate_id: cannot determine source session allocation");
    }
    if (req.source_layout.has_value()) {
      resolved_source_layout = *req.source_layout;
      have_source_layout = true;
      same_layout_as_prior = same_seq_layout(resolved_source_layout, req.layout);
    } else {
      flyx_seq_layout first_observed_layout{};
      bool saw_observed = false;
      for (const auto& [qid, bill] : issued_quotes_) {
        if (bill.candidate_id != *req.current_candidate_id) continue;
        const flyx_seq_layout this_layout{
            bill.max_ctx, bill.device_positions, bill.kv_storage_method,
            bill.kv_storage_method_value, bill.kv_host_copy_mode, bill.kv_full_precision_rows};
        if (!saw_observed) {
          observed_prior = &bill;
          first_observed_layout = this_layout;
          saw_observed = true;
        } else if (!same_seq_layout(this_layout, first_observed_layout)) {
          return refuse("ambiguous prior bill: source candidate quoted under more than one layout at this epoch");
        }
      }
      if (observed_prior != nullptr) {
        resolved_source_layout.max_ctx = observed_prior->max_ctx;
        resolved_source_layout.device_positions = prior_d;
        resolved_source_layout.method = observed_prior->kv_storage_method;
        resolved_source_layout.method_arg = observed_prior->kv_storage_method_value;
        resolved_source_layout.copy_host = observed_prior->kv_host_copy_mode;
        resolved_source_layout.strata_from = observed_prior->kv_full_precision_rows;
        have_source_layout = true;
        same_layout_as_prior =
            observed_prior->max_ctx == req.layout.max_ctx &&
            observed_prior->device_positions == seq->device_positions &&
            observed_prior->kv_storage_method == req.layout.method &&
            observed_prior->kv_storage_method_value == req.layout.method_arg &&
            observed_prior->kv_host_copy_mode == req.layout.copy_host &&
            observed_prior->kv_full_precision_rows == effective_switch;
      }
    }
  }
  const bool id_matches = req.current_candidate_id.has_value() && *req.current_candidate_id == new_id;
  const bool identical = !req.pre_open && id_matches && have_source_layout && same_layout_as_prior;
  std::optional<uint64_t> download_bytes;
  std::optional<uint64_t> upload_bytes;
  if (identical) {
    download_bytes = 0;
    upload_bytes = 0;
  } else if (obs->move_bytes.has_value()) {
    download_bytes = obs->move_bytes->first;
    upload_bytes = obs->move_bytes->second;
  } else {
    download_bytes = std::nullopt;
    upload_bytes = std::nullopt;
  }
  // Per-candidate MTP, drafter, KV, PLE, and vision bills feed every quote.
  bool has_mtp = false, has_kv = false, has_table = false, has_ram_offgpu_table = false, has_disk_table = false;
  bool has_vision = false;
  for (const auto& e : entries_) {
    if (e.kind == MemoryEntry::Kind::mtp_layer && e.drafter_id < 0) has_mtp = true;
    if (e.kind == MemoryEntry::Kind::kv_part) has_kv = true;
    if (e.kind == MemoryEntry::Kind::ple_part) {
      has_table = true;
      if (e.location == MemoryLocation::pinned_ram || e.location == MemoryLocation::pageable_ram)
        has_ram_offgpu_table = true;
      if (e.location == MemoryLocation::disk) has_disk_table = true;
    }
    if (e.kind == MemoryEntry::Kind::vision_part) has_vision = true;
  }
  const std::vector<int> active_drafters = compute_active_drafters(entries_, demoted);
  uint64_t extra_device = 0, extra_pinned = 0, extra_pageable = 0;
  uint64_t mtp_ram_bytes = 0, drafter_ram_bytes = 0;
  SessionMemoryUse extra_session;
  std::optional<PcieTraffic> mtp_prefill_context_pcie_traffic;
  std::optional<PcieTraffic> mtp_decode_context_pcie_traffic;
  std::optional<PcieTraffic> mtp_decode_predict_pcie_traffic;
  if (has_mtp) {
    const auto& mtp = obs->mtp_quote;
    if (!mtp) return refuse("no MTP quote for candidate: MTP bytes unknown, never guessed");
    if (mtp->bills.prefill_predict_bytes != 0)
      return refuse("MTP prefill must bill zero draft-predict work");
    if (!mtp->prefill_context_pcie_traffic || !mtp->decode_context_pcie_traffic || !mtp->decode_predict_pcie_traffic)
      return refuse("missing MTP traffic quote");
    std::string term_reason;
    if (!validate_traffic_term(*mtp->prefill_context_pcie_traffic, Phase::prefill,
                               "MTP prefill_context_pcie_traffic must have prefill phase",
                               "MTP prefill_context_pcie_traffic unit invalid for prefill phase",
                               "measured MTP traffic missing scope", &term_reason) ||
        !validate_traffic_term(*mtp->decode_context_pcie_traffic, Phase::decode,
                               "MTP decode_context_pcie_traffic must have decode phase",
                               "MTP decode_context_pcie_traffic unit invalid for decode phase",
                               "measured MTP traffic missing scope", &term_reason) ||
        !validate_traffic_term(*mtp->decode_predict_pcie_traffic, Phase::decode,
                               "MTP decode_predict_pcie_traffic must have decode phase",
                               "MTP decode_predict_pcie_traffic unit invalid for decode phase",
                               "measured MTP traffic missing scope", &term_reason))
      return refuse(term_reason);
    auto mtp_term_consistent = [](uint64_t bill_bytes, const PcieTraffic& term) {
      if (bill_bytes > 0) return term.applies && term.bytes == bill_bytes;
      return !term.applies || term.bytes == 0;
    };
    if (!mtp_term_consistent(mtp->bills.prefill_kv_bytes, *mtp->prefill_context_pcie_traffic))
      return refuse("inconsistent MTP traffic: prefill_context_pcie_traffic inconsistent with bills.prefill_kv_bytes");
    if (!mtp_term_consistent(mtp->bills.decode_kv_bytes, *mtp->decode_context_pcie_traffic))
      return refuse("inconsistent MTP traffic: decode_context_pcie_traffic inconsistent with bills.decode_kv_bytes");
    if (!mtp_term_consistent(mtp->bills.decode_predict_bytes, *mtp->decode_predict_pcie_traffic))
      return refuse("inconsistent MTP traffic: decode_predict_pcie_traffic inconsistent with bills.decode_predict_bytes");
    mtp_prefill_context_pcie_traffic = mtp->prefill_context_pcie_traffic;
    mtp_decode_context_pcie_traffic = mtp->decode_context_pcie_traffic;
    mtp_decode_predict_pcie_traffic = mtp->decode_predict_pcie_traffic;
    mtp_ram_bytes = sat_add_u64(mtp->pinned_ram_bytes, mtp->pageable_ram_bytes);
    extra_device = sat_add_u64(extra_device, mtp->device_bytes);
    extra_pinned = sat_add_u64(extra_pinned, mtp->pinned_ram_bytes);
    extra_pageable = sat_add_u64(extra_pageable, mtp->pageable_ram_bytes);
    extra_session.device_bytes = sat_add_u64(extra_session.device_bytes, mtp->session.device_bytes);
    extra_session.pinned_ram_bytes =
        sat_add_u64(extra_session.pinned_ram_bytes, mtp->session.pinned_ram_bytes);
    extra_session.pageable_ram_bytes =
        sat_add_u64(extra_session.pageable_ram_bytes, mtp->session.pageable_ram_bytes);
  }
  std::vector<MemoryNeeded::CandidateQuote::DrafterPcieTraffic> drafter_pcie_traffic;
  for (int id : active_drafters) {
    const auto dq_it = obs->drafter_quotes.find(id);
    if (dq_it == obs->drafter_quotes.end())
      return refuse("no drafter quote for candidate: drafter bytes unknown, never guessed");
    const std::optional<DrafterQuote> dq = dq_it->second;
    if (!dq->prefill_pcie_traffic || !dq->decode_pcie_traffic)
      return refuse("missing drafter traffic quote: both prefill and decode phases must be stated explicitly");
    std::string term_reason;
    if (!validate_traffic_term(*dq->prefill_pcie_traffic, Phase::prefill,
                               "drafter prefill_pcie_traffic must have prefill phase",
                               "drafter prefill_pcie_traffic unit invalid for prefill phase",
                               "measured drafter traffic missing scope", &term_reason) ||
        !validate_traffic_term(*dq->decode_pcie_traffic, Phase::decode,
                               "drafter decode_pcie_traffic must have decode phase",
                               "drafter decode_pcie_traffic unit invalid for decode phase",
                               "measured drafter traffic missing scope", &term_reason))
      return refuse(term_reason);
    const uint64_t dq_host = sat_add_u64(dq->pinned_ram_bytes, dq->pageable_ram_bytes);
    drafter_ram_bytes = sat_add_u64(drafter_ram_bytes, dq_host);
    drafter_pcie_traffic.push_back(
        MemoryNeeded::CandidateQuote::DrafterPcieTraffic{id, *dq->prefill_pcie_traffic, *dq->decode_pcie_traffic, dq_host});
    extra_device = sat_add_u64(extra_device, dq->device_bytes);
    extra_pinned = sat_add_u64(extra_pinned, dq->pinned_ram_bytes);
    extra_pageable = sat_add_u64(extra_pageable, dq->pageable_ram_bytes);
    extra_session.device_bytes = sat_add_u64(extra_session.device_bytes, dq->session.device_bytes);
    extra_session.pinned_ram_bytes =
        sat_add_u64(extra_session.pinned_ram_bytes, dq->session.pinned_ram_bytes);
    extra_session.pageable_ram_bytes =
        sat_add_u64(extra_session.pageable_ram_bytes, dq->session.pageable_ram_bytes);
  }
  if (has_kv) {
    bool target_kv_bytes = false;
    for (const auto& e : entries_) {
      if (e.kind == MemoryEntry::Kind::kv_part && e.drafter_id < 0 && e.bytes > 0) {
        target_kv_bytes = true;
        break;
      }
    }
    if (target_kv_bytes && seq->device == 0 && seq->host == 0)
      return refuse("inconsistent KV session bill: KV cells present yet seq_size reports no session bytes");
  }
  uint64_t ple_device = 0, ple_pinned = 0, ple_pageable = 0;
  bool ple_non_pageable = false;
  std::optional<PcieTraffic> ple_prefill_pcie_traffic;
  std::optional<PcieTraffic> ple_decode_pcie_traffic;
  std::optional<DiskRead> ple_prefill_disk_reads;
  std::optional<DiskRead> ple_decode_disk_reads;
  if (has_table) {
    const auto& ple = obs->ple_quote;
    if (!ple) return refuse("no PLE quote for candidate: table bytes unknown, never guessed");
    const bool needs_ram_link_traffic =
        has_ram_offgpu_table || ple->pinned_ram_bytes > 0 || ple->pageable_ram_bytes > 0;
    if (needs_ram_link_traffic && (!ple->prefill_pcie_traffic || !ple->decode_pcie_traffic))
      return refuse("missing PLE link traffic quote: off-GPU RAM tables need prefill and decode link traffic");
    if (ple->prefill_pcie_traffic.has_value() != ple->decode_pcie_traffic.has_value())
      return refuse("incomplete PLE traffic quote: both prefill and decode phases must be stated explicitly");
    std::string term_reason;
    if (ple->prefill_pcie_traffic) {
      if (!validate_traffic_term(*ple->prefill_pcie_traffic, Phase::prefill,
                                 "PLE prefill_pcie_traffic must have prefill phase",
                                 "PLE prefill_pcie_traffic unit invalid for prefill phase",
                                 "measured PLE link traffic missing scope", &term_reason))
        return refuse(term_reason);
      ple_prefill_pcie_traffic = ple->prefill_pcie_traffic;
    }
    if (ple->decode_pcie_traffic) {
      if (!validate_traffic_term(*ple->decode_pcie_traffic, Phase::decode,
                                 "PLE decode_pcie_traffic must have decode phase",
                                 "PLE decode_pcie_traffic unit invalid for decode phase",
                                 "measured PLE link traffic missing scope", &term_reason))
        return refuse(term_reason);
      ple_decode_pcie_traffic = ple->decode_pcie_traffic;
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
      if (!validate_disk_read_term(*ple->prefill_disk_reads, Phase::prefill,
                                   "PLE prefill_disk_reads must have prefill phase",
                                   "PLE prefill_disk_reads unit invalid for prefill phase",
                                   "measured PLE disk reads missing scope", &term_reason))
        return refuse(term_reason);
      ple_prefill_disk_reads = ple->prefill_disk_reads;
    }
    if (ple->decode_disk_reads) {
      if (!validate_disk_read_term(*ple->decode_disk_reads, Phase::decode,
                                   "PLE decode_disk_reads must have decode phase",
                                   "PLE decode_disk_reads unit invalid for decode phase",
                                   "measured PLE disk reads missing scope", &term_reason))
        return refuse(term_reason);
      ple_decode_disk_reads = ple->decode_disk_reads;
    }
    ple_non_pageable = ple->non_pageable_host;
    ple_device = sat_add_u64(ple->device_bytes, ple->disk_staging_device_bytes);
    ple_pinned = sat_add_u64(ple->pinned_ram_bytes, ple->disk_staging_pinned_bytes);
    ple_pageable = sat_add_u64(ple->pageable_ram_bytes, ple->disk_staging_pageable_bytes);
  }
  uint64_t vision_device = 0, vision_pinned = 0, vision_pageable = 0;
  uint64_t vision_ram_bytes = 0;
  std::optional<PcieTraffic> vision_prefill_pcie_traffic;
  if (has_vision) {
    const auto& vis = obs->vision_quote;
    if (!vis) return refuse("no vision quote for candidate: vision bytes unknown, never guessed");
    const bool needs_vision_link = vis->pinned_ram_bytes > 0 || vis->pageable_ram_bytes > 0;
    if (needs_vision_link && !vis->prefill_pcie_traffic)
      return refuse("missing vision traffic quote: off-GPU vision needs prefill link traffic");
    if (vis->prefill_pcie_traffic) {
      std::string term_reason;
      if (!validate_traffic_term(*vis->prefill_pcie_traffic, Phase::prefill,
                                 "vision prefill_pcie_traffic must have prefill phase",
                                 "vision prefill_pcie_traffic unit invalid for prefill phase",
                                 "measured vision traffic missing scope", &term_reason))
        return refuse(term_reason);
      vision_prefill_pcie_traffic = vis->prefill_pcie_traffic;
    }
    vision_device = vis->device_bytes;
    vision_pinned = vis->pinned_ram_bytes;
    vision_pageable = vis->pageable_ram_bytes;
    vision_ram_bytes = sat_add_u64(vision_pinned, vision_pageable);
  }
  MemoryNeeded out;
  out.quote_version = epoch_;
  out.active_drafters = active_drafters;
  out.free_vram = snapshot.free_vram;
  out.free_vram_known = snapshot.free_vram_known;
  out.pinned_host_budget = snapshot.pinned_host_budget;
  out.pageable_host_budget = snapshot.pageable_host_budget;
  out.total_host_budget = snapshot.total_host_budget;
  out.shape = shape_;
  out.workspace = {{req.rows_per_pass, *workspace_bytes}};
  MemoryNeeded::CandidateQuote qc;
  qc.candidate_id = new_id;
  qc.quote_version = epoch_;
  qc.memory_table_id = memory_table_id_;
  qc.rows_per_pass = req.rows_per_pass;
  qc.workspace_bytes = *workspace_bytes;
  qc.workspace_quoted = true;
  qc.device_bytes = sat_add_u64(sat_add_u64(sat_add_u64(cand_device, extra_device), ple_device), vision_device);
  qc.pinned_ram_bytes = sat_add_u64(sat_add_u64(sat_add_u64(cand_pinned, extra_pinned), ple_pinned), vision_pinned);
  qc.pageable_ram_bytes =
      sat_add_u64(sat_add_u64(sat_add_u64(cand_pageable, extra_pageable), ple_pageable), vision_pageable);
  qc.main_model_non_expert_ram_bytes = target_general_host;
  qc.main_model_cold_expert_ram_bytes = cand_cold;
  qc.mtp_ram_bytes = mtp_ram_bytes;
  qc.drafter_ram_bytes = drafter_ram_bytes;
  qc.ple_ram_bytes = sat_add_u64(ple_pinned, ple_pageable);
  qc.vision_ram_bytes = vision_ram_bytes;
  qc.main_model_non_expert_prefill_pcie_traffic = main_cap->main_model_non_expert_prefill_pcie_traffic;
  qc.main_model_non_expert_decode_pcie_traffic = main_cap->main_model_non_expert_decode_pcie_traffic;
  qc.session.device_bytes = sat_add_u64(sess_device, extra_session.device_bytes);
  qc.session.pinned_ram_bytes = sat_add_u64(sess_pinned, extra_session.pinned_ram_bytes);
  qc.session.pageable_ram_bytes = sat_add_u64(sess_pageable, extra_session.pageable_ram_bytes);
  uint64_t per_session_growth_bytes = 0;
  uint64_t per_session_pinned_growth_bytes = 0;
  std::optional<uint64_t> new_pinned_weight_bytes;
  uint64_t prior_weights_pinned = 0;
  uint64_t prior_weights_pageable = 0;
  uint64_t prior_sess_pinned = 0;
  uint64_t prior_sess_pageable = 0;
  if (!req.pre_open && req.current_candidate_id.has_value()) {
    if (identical) {
      prior_weights_pinned = qc.pinned_ram_bytes;
      prior_weights_pageable = qc.pageable_ram_bytes;
      prior_sess_pinned = qc.session.pinned_ram_bytes;
      prior_sess_pageable = qc.session.pageable_ram_bytes;
    } else {
      if (!have_source_layout) {
        return refuse(
            "unknown prior layout: source layout never observed for this current_candidate_id "
            "(pass source_layout or quote the source first), never inherited from the destination");
      }
      QuoteRequest prior_req = req;
      prior_req.layout = resolved_source_layout;
      prior_req.gpu_layers = prior_l;
      prior_req.gpu_experts_per_layer = prior_e;
      prior_req.kv_full_precision_rows = prior_s;
      prior_req.order = prior_order;
      prior_req.cold_path = prior_cold;
      prior_req.borrow_target = prior_borrow;
      prior_req.rows_per_pass = prior_r;
      prior_req.current_candidate_id = std::nullopt;
      prior_req.source_layout = std::nullopt;
      const ObservedCandidateSizing* prior_obs = find_observed_sizing(prior_req);
      const std::optional<flyx_seq_size> prior_seq =
          obs->prior_seq_size.has_value() ? obs->prior_seq_size
                                          : (prior_obs ? prior_obs->seq_size : std::nullopt);
      if (!prior_seq) {
        return refuse("no seq_size quote for prior candidate: session growth unknown, never 0");
      }
      uint64_t p_sp = 0, p_spg = 0;
      if (!split_seq_host_bytes(*prior_seq, &p_sp, &p_spg, refuse_reason)) return std::nullopt;
      prior_sess_pinned = p_sp;
      prior_sess_pageable = p_spg;
      bool prior_weight_pinned_known = true;
      const std::optional<MainModelMemory> prior_main =
          obs->prior_main_model_memory.has_value()
              ? obs->prior_main_model_memory
              : (prior_obs ? prior_obs->main_model_memory : std::nullopt);
      if (prior_main) {
        prior_weights_pinned = sat_add_u64(prior_weights_pinned, prior_main->pinned_ram_bytes);
        prior_weights_pageable = sat_add_u64(prior_weights_pageable, prior_main->pageable_ram_bytes);
      } else {
        prior_weight_pinned_known = false;
      }
      uint64_t prior_extra_sess = 0;
      if (has_mtp) {
        const std::optional<MtpQuote> prior_mtp =
            obs->prior_mtp_quote.has_value() ? obs->prior_mtp_quote
                                             : (prior_obs ? prior_obs->mtp_quote : std::nullopt);
        if (!prior_mtp) return refuse("no MTP quote for prior candidate: session growth unknown, never 0");
        prior_extra_sess = sat_add_u64(prior_extra_sess, prior_mtp->session.device_bytes);
        prior_weights_pinned = sat_add_u64(prior_weights_pinned, prior_mtp->pinned_ram_bytes);
        prior_weights_pageable = sat_add_u64(prior_weights_pageable, prior_mtp->pageable_ram_bytes);
        prior_sess_pinned = sat_add_u64(prior_sess_pinned, prior_mtp->session.pinned_ram_bytes);
        prior_sess_pageable = sat_add_u64(prior_sess_pageable, prior_mtp->session.pageable_ram_bytes);
      }
      for (int id : active_drafters) {
        std::optional<DrafterQuote> prior_dq;
        if (auto it = obs->prior_drafter_quotes.find(id); it != obs->prior_drafter_quotes.end()) {
          prior_dq = it->second;
        } else if (prior_obs) {
          if (auto it2 = prior_obs->drafter_quotes.find(id); it2 != prior_obs->drafter_quotes.end()) {
            prior_dq = it2->second;
          }
        }
        if (!prior_dq) return refuse("no drafter quote for prior candidate: session growth unknown, never 0");
        prior_extra_sess = sat_add_u64(prior_extra_sess, prior_dq->session.device_bytes);
        prior_weights_pinned = sat_add_u64(prior_weights_pinned, prior_dq->pinned_ram_bytes);
        prior_weights_pageable = sat_add_u64(prior_weights_pageable, prior_dq->pageable_ram_bytes);
        prior_sess_pinned = sat_add_u64(prior_sess_pinned, prior_dq->session.pinned_ram_bytes);
        prior_sess_pageable = sat_add_u64(prior_sess_pageable, prior_dq->session.pageable_ram_bytes);
      }
      if (has_table) {
        const std::optional<PleQuote> prior_ple =
            obs->prior_ple_quote.has_value() ? obs->prior_ple_quote
                                             : (prior_obs ? prior_obs->ple_quote : std::nullopt);
        if (prior_ple) {
          prior_weights_pinned = sat_add_u64(prior_weights_pinned,
                                             sat_add_u64(prior_ple->pinned_ram_bytes, prior_ple->disk_staging_pinned_bytes));
          prior_weights_pageable = sat_add_u64(
              prior_weights_pageable,
              sat_add_u64(prior_ple->pageable_ram_bytes, prior_ple->disk_staging_pageable_bytes));
        } else {
          prior_weight_pinned_known = false;
        }
      }
      if (has_vision) {
        const std::optional<VisionQuote> prior_vis =
            obs->prior_vision_quote.has_value() ? obs->prior_vision_quote
                                                : (prior_obs ? prior_obs->vision_quote : std::nullopt);
        if (prior_vis) {
          prior_weights_pinned = sat_add_u64(prior_weights_pinned, prior_vis->pinned_ram_bytes);
          prior_weights_pageable = sat_add_u64(prior_weights_pageable, prior_vis->pageable_ram_bytes);
        } else {
          prior_weight_pinned_known = false;
        }
      }
      const uint64_t prior_per_sess = sat_add_u64(prior_seq->device, prior_extra_sess);
      per_session_growth_bytes =
          qc.session.device_bytes > prior_per_sess ? qc.session.device_bytes - prior_per_sess : 0;
      per_session_pinned_growth_bytes =
          qc.session.pinned_ram_bytes > prior_sess_pinned ? qc.session.pinned_ram_bytes - prior_sess_pinned : 0;
      if (qc.pinned_ram_bytes > 0 && prior_weight_pinned_known) {
        new_pinned_weight_bytes =
            qc.pinned_ram_bytes > prior_weights_pinned ? qc.pinned_ram_bytes - prior_weights_pinned : 0;
      }
    }
  }
  qc.session_growth_bytes = per_session_growth_bytes;
  qc.session_pinned_growth_bytes = per_session_pinned_growth_bytes;
  qc.new_pinned_weight_bytes = new_pinned_weight_bytes;
  qc.prior_pinned_ram_bytes = prior_weights_pinned;
  qc.prior_session_pinned_ram_bytes = prior_sess_pinned;
  qc.prior_pageable_ram_bytes = prior_weights_pageable;
  qc.prior_session_pageable_ram_bytes = prior_sess_pageable;
  qc.dense_host_cells = obs->dense_host_cells;
  qc.dense_pinned_staging_bytes = obs->dense_pinned_staging_bytes;
  qc.layer_residency = !obs->request.layer_residency.empty() ? obs->request.layer_residency : req.layer_residency;
  qc.device_positions_per_cache = !obs->request.device_positions_per_cache.empty()
                                      ? obs->request.device_positions_per_cache
                                      : req.device_positions_per_cache;
  qc.copy_host_per_cache = !obs->request.copy_host_per_cache.empty() ? obs->request.copy_host_per_cache
                                                                     : req.copy_host_per_cache;
  qc.qsa_decode_pcie_traffic = PcieTraffic{seq->qsa_round_bytes, Phase::decode, BytesPer::row,
                                      qsa_decode_counted_by, qsa_decode_scope};
  qc.qsa_prefill_pcie_traffic = PcieTraffic{seq->qsa_prompt_bytes, Phase::prefill, BytesPer::row,
                                       qsa_prefill_counted_by, qsa_prefill_scope};
  qc.mtp_prefill_context_pcie_traffic = mtp_prefill_context_pcie_traffic;
  qc.mtp_decode_context_pcie_traffic = mtp_decode_context_pcie_traffic;
  qc.mtp_decode_predict_pcie_traffic = mtp_decode_predict_pcie_traffic;
  qc.drafter_pcie_traffic = std::move(drafter_pcie_traffic);
  qc.ple_prefill_pcie_traffic = ple_prefill_pcie_traffic;
  qc.ple_decode_pcie_traffic = ple_decode_pcie_traffic;
  qc.ple_prefill_disk_reads = ple_prefill_disk_reads;
  qc.ple_decode_disk_reads = ple_decode_disk_reads;
  qc.vision_prefill_pcie_traffic = vision_prefill_pcie_traffic;
  qc.download_bytes = download_bytes;
  qc.upload_bytes = upload_bytes;
  qc.return_bytes = req.return_bytes;
  qc.max_ctx = req.layout.max_ctx;
  qc.kv_storage_method = req.layout.method;
  qc.kv_storage_method_value = req.layout.method_arg;
  qc.kv_host_copy_mode = req.layout.copy_host;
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
  qc.prior_candidate_id = req.current_candidate_id;
  qc.prior_layout_matches = same_layout_as_prior;
  qc.shadow_only = shadow_only_;
  qc.quote_id = qc.make_quote_id();
  out.candidates = {qc};
  // Host totals AFTER folding every target, MTP, drafter, PLE, and disk
  // staging byte (capacity and session). Missing pinned/pageable rooms refuse
  // where NEW pinned bytes (or non-pageable PLE / cold open) are needed;
  // moves needing zero new pinned bytes succeed even when pinned room is unknown.
  const uint64_t sessions = uint64_t(req.committed_sessions);
  auto sat_mul_u64 = [](uint64_t a, uint64_t b) {
    if (a == 0 || b == 0) return uint64_t{0};
    return a > UINT64_MAX / b ? UINT64_MAX : a * b;
  };
  const uint64_t sess_pinned_total = sat_mul_u64(qc.session.pinned_ram_bytes, sessions);
  const uint64_t sess_pageable_total = sat_mul_u64(qc.session.pageable_ram_bytes, sessions);
  const bool is_post_open = !req.pre_open && req.current_candidate_id.has_value();
  const uint64_t all_pinned_need = sat_add_u64(qc.pinned_ram_bytes, sess_pinned_total);
  const uint64_t all_pageable_need = sat_add_u64(qc.pageable_ram_bytes, sess_pageable_total);
  const uint64_t prior_pinned_total =
      is_post_open ? sat_add_u64(prior_weights_pinned, sat_mul_u64(prior_sess_pinned, sessions)) : 0;
  const uint64_t prior_pageable_total =
      is_post_open ? sat_add_u64(prior_weights_pageable, sat_mul_u64(prior_sess_pageable, sessions)) : 0;
  const uint64_t check_pinned_need =
      is_post_open ? (all_pinned_need > prior_pinned_total ? all_pinned_need - prior_pinned_total : 0)
                   : all_pinned_need;
  const uint64_t check_pageable_need =
      is_post_open ? (all_pageable_need > prior_pageable_total ? all_pageable_need - prior_pageable_total : 0)
                   : all_pageable_need;
  if (check_pinned_need > 0 && !snapshot.pinned_host_budget)
    return refuse("no host budget quote: pinned host room unknown, never unbounded");
  if (check_pageable_need > 0 && !snapshot.pageable_host_budget)
    return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
  // Complete host totals (full for cold/pre-open, incremental debit for post-open) against their own rooms.
  {
    if (snapshot.pinned_host_budget && *snapshot.pinned_host_budget != UINT64_MAX &&
        check_pinned_need > *snapshot.pinned_host_budget)
      return refuse("over pinned host budget: weights, session, PLE and vision exceed pinned room");
    if (snapshot.pageable_host_budget && *snapshot.pageable_host_budget != UINT64_MAX &&
        check_pageable_need > *snapshot.pageable_host_budget)
      return refuse("over pageable host budget: weights, session, PLE and vision exceed pageable room");
  }
  if (ple_non_pageable) {
    const uint64_t ple_host = sat_add_u64(ple_pinned, ple_pageable);
    if (ple_host > 0) {
      if (!snapshot.pinned_host_budget &&
          (check_pinned_need > 0 || req.pre_open || !req.current_candidate_id.has_value()))
        return refuse("no host budget quote: pinned host room unknown, never unbounded");
      if (!snapshot.pageable_host_budget)
        return refuse("no pageable host budget quote: pageable room unknown, never unbounded");
    }
    const uint64_t total_pinned_need = sat_add_u64(check_pinned_need, ple_pageable);
    if (snapshot.pinned_host_budget && *snapshot.pinned_host_budget != UINT64_MAX &&
        total_pinned_need > *snapshot.pinned_host_budget)
      return refuse("PLE table over pinned host budget: non-pageable table bounded by pinned ceiling");
    const uint64_t total_pageable_need = sat_add_u64(check_pageable_need, ple_pinned);
    if (snapshot.pageable_host_budget && *snapshot.pageable_host_budget != UINT64_MAX &&
        total_pageable_need > *snapshot.pageable_host_budget)
      return refuse("PLE table over pageable host budget: non-pageable table bounded by pageable ceiling");
  }
  if (snapshot.total_host_budget && *snapshot.total_host_budget != UINT64_MAX) {
    const uint64_t total_need = sat_add_u64(check_pinned_need, check_pageable_need);
    if (total_need > *snapshot.total_host_budget)
      return refuse("over OS combined host budget: weights, session, PLE, vision and staging exceed total room");
  }
  return out;
}

std::optional<MemoryNeeded> MemoryTable::memory_needed(
    const QuoteRequest& req, const std::optional<AvailableMemory>& live_snapshot, std::string* refuse_reason,
    const std::optional<AvailableMemory>* post_quote_snapshot) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  {
    std::string shape_err;
    if (!shape_.valid(&shape_err)) return refuse("invalid memory size calculator: " + shape_err);
  }
  if (entries_.empty()) return refuse("empty memory table: backend matrix not populated");
  if (const auto bad = check_entries(entries_))
    return refuse(std::string("invalid memory matrix: ") + *bad);
  const std::optional<AvailableMemory>& snapshot_before = live_snapshot;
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
  if (post_quote_snapshot) {
    const std::optional<AvailableMemory>& snapshot_after = *post_quote_snapshot;
    if (!snapshot_after || *snapshot_after != *snapshot_before) {
      advance_epoch();
      last_snapshot_ = snapshot_after;
      sync_issued_quotes_epoch();
      return refuse("resource snapshot changed during quote: epoch advanced, re-quote required");
    }
  }
  if (!quoted) {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  }
  const auto& qc = quoted->candidates.front();
  if (const auto it = issued_quotes_.find(qc.quote_id); it != issued_quotes_.end() && it->second != qc) {
    advance_epoch();
    sync_issued_quotes_epoch();
    return refuse("bill content changed for identical quote_id at same epoch: epoch advanced, re-quote required");
  }
  issued_quotes_[qc.quote_id] = qc;
  issued_requests_[qc.quote_id] = req;
  issued_demoted_[qc.quote_id] = demoted_;
  return quoted;
}

std::optional<MemoryNeeded> MemoryTable::quote_batch(const std::vector<QuoteRequest>& reqs,
                                                           const std::vector<int>& demoted,
                                                           const std::optional<AvailableMemory>& live_snapshot,
                                                           const std::optional<AvailableMemory>* post_quote_snapshot,
                                                           std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  {
    std::string shape_err;
    if (!shape_.valid(&shape_err)) return refuse("invalid memory size calculator: " + shape_err);
  }
  if (entries_.empty()) return refuse("empty memory table: backend matrix not populated");
  if (const auto bad = check_entries(entries_))
    return refuse(std::string("invalid memory matrix: ") + *bad);
  if (reqs.empty()) return refuse("no candidate requests to quote");
  const std::optional<AvailableMemory>& snapshot_before = live_snapshot;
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
  merged.quote_version = epoch_;
  merged.active_drafters = active_drafters;
  merged.shape = shape_;
  merged.free_vram = snapshot_before->free_vram;
  merged.free_vram_known = snapshot_before->free_vram_known;
  merged.pinned_host_budget = snapshot_before->pinned_host_budget;
  merged.pageable_host_budget = snapshot_before->pageable_host_budget;
  merged.total_host_budget = snapshot_before->total_host_budget;
  std::map<std::string, MemoryNeeded::CandidateQuote> batch_quotes;
  std::map<std::string, QuoteRequest> batch_requests;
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
      batch_requests[qc.quote_id] = req;
      merged = std::move(*one);
      merged.quote_version = epoch_;
      any = true;
    } else {
      // Per-candidate workspace: each CandidateQuote carries its own
      // workspace_bytes (workspace_quoted). Same-width candidates with
      // different workspaces both stay; the shared table keeps the first
      // entry per width for compatibility, ranking uses per-candidate bytes.
      batch_quotes[qc.quote_id] = qc;
      batch_requests[qc.quote_id] = req;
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
    if (refuse_reason) *refuse_reason = last_reason.empty() ? "no quotable candidate" : last_reason;
    return std::nullopt;
  }
  // Bills are backend quotes (not headroom); a headroom tick during the batch does not invalidate them.
  // Refresh the snapshot marker without advancing the epoch; admission checks the bill against live headroom.
  if (post_quote_snapshot && *post_quote_snapshot) last_snapshot_ = *post_quote_snapshot;
  for (const auto& c : merged.candidates) {
    issued_quotes_[c.quote_id] = c;
  }
  for (const auto& [qid, req] : batch_requests) {
    issued_requests_[qid] = req;
    issued_demoted_[qid] = demoted;
  }
  return merged;
}

std::optional<MemoryNeeded> MemoryTable::memory_needed_many(
    const std::vector<QuoteRequest>& reqs, const std::optional<AvailableMemory>& live_snapshot,
    std::string* refuse_reason, const std::optional<AvailableMemory>* post_quote_snapshot) const {
  return quote_batch(reqs, demoted_, live_snapshot, post_quote_snapshot, refuse_reason);
}

std::optional<MemoryNeeded> MemoryTable::quote_supported_candidates(
    const CandidatesToQuote& opts, const flyx_seq_layout& base_layout,
    const std::optional<AvailableMemory>& live_snapshot, std::string* refuse_reason,
    const std::optional<AvailableMemory>* post_quote_snapshot) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (entries_.empty()) return refuse("empty memory table: backend matrix not populated");
  if (const auto bad = check_entries(entries_))
    return refuse(std::string("invalid memory matrix: ") + *bad);
  if (!observed_.has_supported_candidates || !observed_.supported_candidates || observed_.supported_candidates->empty())
    return refuse("no supported candidates quote: backend placement list unknown or empty, never guessed");
  const auto& supported = observed_.supported_candidates;
  const std::vector<QuoteRequest> generated = make_quote_requests(opts, base_layout);
  if (generated.empty())
    return refuse("no legal candidates to quote_supported_candidates: empty options or no lcm(base, align) width in range");
  auto same_placement = [](const QuoteRequest& a, const QuoteRequest& b) {
    return a.gpu_layers == b.gpu_layers && a.gpu_experts_per_layer == b.gpu_experts_per_layer &&
           a.rows_per_pass == b.rows_per_pass && a.order == b.order && a.cold_path == b.cold_path &&
           a.kv_full_precision_rows == b.kv_full_precision_rows && a.borrow_target == b.borrow_target;
  };
  std::vector<QuoteRequest> filtered;
  for (const auto& req : generated) {
    bool known = false;
    const QuoteRequest* match = nullptr;
    for (const auto& s : *supported) {
      if (same_placement(req, s)) {
        known = true;
        match = &s;
        break;
      }
    }
    if (!known) continue;
    QuoteRequest with_opts = req;
    with_opts.committed_sessions = opts.committed_sessions;
    with_opts.pre_open = opts.pre_open;
    with_opts.return_bytes = opts.return_bytes;
    with_opts.borrow_target = opts.borrow_target;
    if (match && match->current_candidate_id) with_opts.current_candidate_id = match->current_candidate_id;
    filtered.push_back(with_opts);
  }
  if (filtered.empty())
    return refuse("no supported candidates quote: enumerated placements unsupported by the backend");
  return quote_batch(filtered, merge_demoted_drafters(demoted_, opts.demoted_drafters), live_snapshot,
                     post_quote_snapshot, refuse_reason);
}

std::optional<MemoryNeeded> MemoryTable::quote_supported_candidates(
    const flyx_seq_layout& base_layout, const std::optional<AvailableMemory>& live_snapshot,
    std::string* refuse_reason, const std::optional<AvailableMemory>* post_quote_snapshot) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (entries_.empty()) return refuse("empty memory table: backend matrix not populated");
  if (const auto bad = check_entries(entries_))
    return refuse(std::string("invalid memory matrix: ") + *bad);
  if (!observed_.has_supported_candidates || !observed_.supported_candidates || observed_.supported_candidates->empty())
    return refuse("no supported candidates quote: backend placement list unknown or empty, never guessed");
  const auto& supported = observed_.supported_candidates;
  return memory_needed_many(*supported, live_snapshot, refuse_reason, post_quote_snapshot);
}

// Step A straight-line load entry: single up-front feasible-set quote at load
// scope. Generates the whole legal width grid (lcm(base, align) via
// legal_widths), single-axis degradations, and optional-drafter candidates via
// make_quote_requests, then quotes them all once via quote_batch (honoring
// opts.demoted_drafters merged with demoted_). No post-placement widening and
// zero old disk-cache reads.
std::optional<MemoryNeeded> MemoryTable::quote_for_load(
    const CandidatesToQuote& opts, const flyx_seq_layout& base_layout,
    const std::optional<AvailableMemory>& live_snapshot, std::string* refuse_reason,
    const std::optional<AvailableMemory>* post_quote_snapshot) const {
  auto refuse = [&](const std::string& reason) -> std::optional<MemoryNeeded> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (entries_.empty()) return refuse("empty memory table: backend matrix not populated");
  if (const auto bad = check_entries(entries_))
    return refuse(std::string("invalid memory matrix: ") + *bad);
  const std::vector<QuoteRequest> reqs = make_quote_requests(opts, base_layout);
  if (reqs.empty())
    return refuse("no legal candidates for straight-line load: empty options or no lcm(base, align) width in range");
  return quote_batch(reqs, merge_demoted_drafters(demoted_, opts.demoted_drafters), live_snapshot,
                     post_quote_snapshot, refuse_reason);
}

int MemoryTable::target_layer_count() const {
  int top_layer = -1;
  for (const auto& e : entries_) {
    if (e.drafter_id >= 0) continue;
    if (e.kind != MemoryEntry::Kind::moe_expert && e.kind != MemoryEntry::Kind::whole_layer &&
        e.kind != MemoryEntry::Kind::mtp_layer)
      continue;
    top_layer = std::max(top_layer, e.layer);
  }
  return top_layer + 1;
}

// Step A readiness second: every layer the first request touches must be
// resident or staged in the table's entries and backed by explicit per-layer readiness facts observed in
// core/exec (never infers readiness from row counts or cell presence alone, never calls the backend here).
bool MemoryTable::check_layer_ready(const MemoryNeeded::CandidateQuote& winner,
                                    const std::optional<AvailableMemory>& snap,
                                    const std::vector<bool>& layer_ready,
                                    const std::optional<int>& buffer_slots,
                                    std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) {
    if (refuse_reason) *refuse_reason = reason;
    return false;
  };
  if (entries_.empty()) return refuse("not ready: empty memory table, no layer resident or staged");
  if (const auto bad = check_entries(entries_))
    return refuse(std::string("not ready: invalid memory matrix: ") + *bad);
  if (winner.candidate_id.empty()) return refuse("not ready: winning quote has no candidate_id");
  if (winner.quote_id.empty()) return refuse("not ready: winning quote has no quote_id");
  if (!winner.workspace_quoted) return refuse("not ready: pass buffers not quoted for winning candidate");
  if (winner.rows_per_pass <= 0) return refuse("not ready: winning quote has no legal rows_per_pass");
  if (winner.max_ctx <= 0) return refuse("not ready: winning quote has no context");

  auto check_disk_staging_ready = [&](const std::string& what, uint64_t required_bytes) -> bool {
    if (!snap || !snap->disk_staging_budget || *snap->disk_staging_budget == 0) {
      return refuse("not ready: " + what + " is disk-only with no disk staging budget");
    }
    if (!buffer_slots || *buffer_slots <= 0) {
      return refuse("not ready: " + what + " is disk-only with no staging buffer hook");
    }
    if (required_bytes == 0 || *snap->disk_staging_budget < required_bytes) {
      return refuse("not ready: " + what + " disk staging budget (" + std::to_string(*snap->disk_staging_budget) +
                    " bytes) smaller than required staging bytes (" + std::to_string(required_bytes) + " bytes)");
    }
    return true;
  };

  int top_layer = -1;
  for (const auto& e : entries_) {
    if (e.drafter_id >= 0) continue;
    if (e.kind != MemoryEntry::Kind::moe_expert && e.kind != MemoryEntry::Kind::whole_layer &&
        e.kind != MemoryEntry::Kind::mtp_layer)
      continue;
    top_layer = std::max(top_layer, e.layer);
  }
  if (top_layer < 0) return refuse("not ready: no target layer in the memory table");
  std::vector<uint64_t> disk_layer_bytes;
  for (int l = 0; l <= top_layer; ++l) {
    bool has_cell = false;
    bool has_disk = false;
    uint64_t layer_disk_bytes = 0;
    for (const auto& e : entries_) {
      if (e.layer != l || e.drafter_id >= 0) continue;
      if (e.kind == MemoryEntry::Kind::moe_expert || e.kind == MemoryEntry::Kind::whole_layer ||
          e.kind == MemoryEntry::Kind::mtp_layer) {
        has_cell = true;
        if (e.location == MemoryLocation::disk) {
          has_disk = true;
          layer_disk_bytes = sat_add_u64(layer_disk_bytes, e.bytes);
        }
      }
    }
    if (!has_cell) return refuse("not ready: layer " + std::to_string(l) + " neither resident nor staged");
    if (has_disk) {
      if (!check_disk_staging_ready("layer " + std::to_string(l), layer_disk_bytes)) return false;
      disk_layer_bytes.push_back(layer_disk_bytes);
    }
    if (layer_ready.empty()) {
      return refuse("not ready: layer " + std::to_string(l) + " missing per-layer readiness observation");
    }
    if (l < 0 || size_t(l) >= layer_ready.size() || !layer_ready[size_t(l)]) {
      return refuse("not ready: layer " + std::to_string(l) + " not resident or staged on opened backend");
    }
  }
  if (!disk_layer_bytes.empty()) {
    std::sort(disk_layer_bytes.begin(), disk_layer_bytes.end(), std::greater<uint64_t>());
    const size_t active_slots = std::min<size_t>(disk_layer_bytes.size(), size_t(*buffer_slots));
    uint64_t concurrent_need = 0;
    for (size_t i = 0; i < active_slots; ++i) {
      concurrent_need = sat_add_u64(concurrent_need, disk_layer_bytes[i]);
    }
    if (*snap->disk_staging_budget < concurrent_need) {
      return refuse("not ready: disk staging budget (" + std::to_string(*snap->disk_staging_budget) +
                    " bytes) insufficient for " + std::to_string(active_slots) + " concurrent staging slot(s) (" +
                    std::to_string(concurrent_need) + " bytes required)");
    }
  }
  for (const auto& e : entries_) {
    if (e.kind == MemoryEntry::Kind::ple_part && e.location == MemoryLocation::disk) {
      if (!check_disk_staging_ready("PLE table " + std::to_string(e.table), e.bytes)) return false;
    }
  }
  return true;
}

namespace {

// Target-layer LayerWork covers the target matrix only. MTP tail rows,
// external drafters, PLE lookup tables (RAM or disk), and the vision encoder
// carry their own bills: where any of them is present its work is not modeled
// here, so the quote ranks labeled estimate and never authorizes execution.
bool backend_has_non_target_parts(const MemoryNeeded::CandidateQuote& bills) {
  if (bills.mtp_ram_bytes > 0 || bills.drafter_ram_bytes > 0 || bills.ple_ram_bytes > 0 ||
      bills.vision_ram_bytes > 0)
    return true;
  if (bills.mtp_prefill_context_pcie_traffic || bills.mtp_decode_context_pcie_traffic ||
      bills.mtp_decode_predict_pcie_traffic)
    return true;
  if (!bills.drafter_pcie_traffic.empty()) return true;
  if (bills.ple_prefill_pcie_traffic || bills.ple_decode_pcie_traffic || bills.ple_prefill_disk_reads ||
      bills.ple_decode_disk_reads)
    return true;
  if (bills.vision_prefill_pcie_traffic) return true;
  return false;
}

// Worst of the L2 bill provenance tags, mapped onto the L3 vocabulary:
// estimate dominates (anything guessed labels the whole quote estimated and
// never authorizes execution), then measurement, else backend_formula.
interfaces::BytesCountedBy worst_l3_counted(
    const MemoryNeeded::CandidateQuote& bills) {
  using Nested = MemoryNeeded::CandidateQuote::BytesCountedBy;
  auto rank = [](Nested c) {
    switch (c) {
      case Nested::estimate:
        return 2;
      case Nested::measurement:
        return 1;
      case Nested::backend_formula:
        return 0;
    }
    return 0;
  };
  int worst = 0;
  auto note = [&](Nested c) { worst = std::max(worst, rank(c)); };
  auto note_opt = [&](const auto& term) {
    if (term) note(term->counted_by);
  };
  note_opt(bills.qsa_decode_pcie_traffic);
  note_opt(bills.qsa_prefill_pcie_traffic);
  note_opt(bills.mtp_prefill_context_pcie_traffic);
  note_opt(bills.mtp_decode_context_pcie_traffic);
  note_opt(bills.mtp_decode_predict_pcie_traffic);
  for (const auto& d : bills.drafter_pcie_traffic) {
    note(d.prefill_pcie_traffic.counted_by);
    note(d.decode_pcie_traffic.counted_by);
  }
  note_opt(bills.main_model_non_expert_prefill_pcie_traffic);
  note_opt(bills.main_model_non_expert_decode_pcie_traffic);
  note_opt(bills.ple_prefill_pcie_traffic);
  note_opt(bills.ple_decode_pcie_traffic);
  note_opt(bills.ple_prefill_disk_reads);
  note_opt(bills.ple_decode_disk_reads);
  note_opt(bills.vision_prefill_pcie_traffic);
  if (backend_has_non_target_parts(bills)) worst = std::max(worst, 2);
  switch (worst) {
    case 2:
      return interfaces::BytesCountedBy::estimate;
    case 1:
      return interfaces::BytesCountedBy::measurement;
    default:
      return interfaces::BytesCountedBy::backend_formula;
  }
}

// Canonical first-N residency for a candidate: the first gpu_experts experts
// of each MoE layer stay resident (expert bytes are uniform within a layer
// group, so which N is canonical never changes the bill), the first
// gpu_layers dense layers stay resident.
void candidate_residency(const std::vector<MemoryEntry>& entries, int layer, int gpu_layers,
                         int gpu_experts_per_layer, std::vector<int>* gpu_experts,
                         std::vector<int>* cold_experts, bool* dense_resident) {
  gpu_experts->clear();
  cold_experts->clear();
  *dense_resident = layer < gpu_layers;
  int width = 0;
  for (const auto& e : entries) {
    if (e.layer != layer || e.drafter_id >= 0) continue;
    if (e.kind != MemoryEntry::Kind::moe_expert) continue;
    width = std::max(width, e.expert + 1);
  }
  for (int e = 0; e < width; ++e) {
    if (e < gpu_experts_per_layer) {
      gpu_experts->push_back(e);
    } else {
      cold_experts->push_back(e);
    }
  }
}

}  // namespace

std::optional<CandidateQuote> MemoryTable::issue_rank_quote(
    const MemoryNeeded::CandidateQuote& bills, const RankQuoteGeometry& geo, const LayerWorkSource& work,
    std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) -> std::optional<CandidateQuote> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (!work) return refuse("no layer work source: L3 LayerWork comes from the model, never invented in L2");
  if (geo.prompt_rows < 0 || geo.reused_prefix < 0 || geo.remaining_decode_tokens < 0)
    return refuse("negative prompt or decode span");
  if (geo.cpu_threads < 1) return refuse("non-positive cpu_threads");
  const bool needs_decode = geo.remaining_decode_tokens > 0;
  if (needs_decode) {
    if (geo.decode_rows <= 0) return refuse("decode span without positive decode_rows");
    if (!std::isfinite(geo.tokens_per_round) || geo.tokens_per_round <= 0)
      return refuse("decode span without positive measured tokens_per_round");
  }
  if (!bills.workspace_quoted) return refuse("workspace not quoted for candidate: pass buffers unknown, never 0");
  // Authority: the presented bill must equal the stored issued bill at this epoch.
  sync_issued_quotes_epoch();
  if (bills.quote_version != epoch_)
    return refuse("stale quote epoch: bill at " + std::to_string(bills.quote_version) + ", table at " +
                  std::to_string(epoch_));
  const auto stored = issued_quotes_.find(bills.quote_id);
  if (stored == issued_quotes_.end())
    return refuse("unknown quote_id: not issued by L2 at current epoch");
  if (!(stored->second == bills))
    return refuse("quote reference mismatch: presented bill differs from the L2-issued bill");
  if (bills.rows_per_pass <= 0 && geo.prompt_rows > 0)
    return refuse("no legal rows_per_pass enumerated for candidate");
  {
    const int64_t span =
        int64_t(geo.reused_prefix) + int64_t(geo.prompt_rows) + int64_t(geo.remaining_decode_tokens);
    if (bills.max_ctx > 0 && span > int64_t(bills.max_ctx)) {
      return refuse("request span exceeds candidate max_ctx (" + std::to_string(span) + " > " +
                    std::to_string(bills.max_ctx) + ")");
    }
  }

  Placement placement;
  placement.gpu_layers = bills.gpu_layers;
  placement.gpu_experts_per_layer = bills.gpu_experts_per_layer;
  placement.rows_per_pass = bills.rows_per_pass;
  placement.order = bills.order;
  placement.cold_path = bills.cold_path;
  placement.gpu_kv_positions = bills.device_positions;
  placement.cpu_attention_positions = bills.hosted_copies;
  placement.device_positions = bills.device_positions;
  placement.hosted_copies = bills.hosted_copies;
  placement.kv_full_precision_rows = bills.kv_full_precision_rows;

  const auto rank_need = bills.memory_to_reserve(nullptr);
  const bool use_admission_bill = bills.pre_open || !bills.prior_candidate_id.has_value();
  const bool needs_device_vram =
      bills.pre_open ||
      (rank_need ? (use_admission_bill ? rank_need->device_total > 0
                                       : (bills.upload_bytes.value_or(0) > 0 ||
                                          rank_need->new_workspace_bytes > 0 ||
                                          rank_need->session_growth_bytes > 0 || rank_need->return_fence > 0))
                 : (bills.device_bytes > 0 || bills.session.device_bytes > 0 || bills.workspace_bytes > 0));
  const bool capacity_known = last_snapshot_.has_value() && (last_snapshot_->free_vram_known || !needs_device_vram);
  bool fits = false;
  std::string budget_reason;
  if (!capacity_known) {
    budget_reason = "unknown_room: device headroom unknown";
  } else if (!rank_need) {
    budget_reason = "unknown_room: missing quote reservation bill";
  } else {
    const AvailableMemory& snap = *last_snapshot_;
    const std::optional<uint64_t> vram_free =
        snap.free_vram_known ? std::optional<uint64_t>(snap.free_vram) : std::nullopt;
    bool dev_fits = false;
    std::string dev_reason;
    if (use_admission_bill) {
      const uint64_t total_dev = sat_add_u64(rank_need->device_admission, rank_need->return_fence);
      dev_fits = (total_dev == 0 && !bills.pre_open) || (vram_free.has_value() && total_dev <= *vram_free);
      if (!dev_fits) {
        dev_reason = vram_free.has_value()
                         ? "device VRAM headroom short: quoted admission plus return exceeds free VRAM"
                         : "unknown_room: live VRAM unknown for pre-open admission";
      }
    } else {
      const bool include_fence = bills.return_bytes.has_value();
      dev_fits = ordered_device_peak_fits(bills, *rank_need, vram_free, rank_need->return_fence,
                                          /*is_settle=*/false, include_fence, &dev_reason);
    }
    if (!dev_fits) {
      budget_reason = dev_reason;
    } else {
      fits = true;
      const uint64_t pinned_need = rank_need->new_pinned_bytes;
      const uint64_t pageable_need = rank_need->new_pageable_bytes;
      if (pinned_need > 0 &&
          (!snap.pinned_host_budget ||
           (*snap.pinned_host_budget != UINT64_MAX && pinned_need > *snap.pinned_host_budget))) {
        fits = false;
        budget_reason = snap.pinned_host_budget ? "pinned host headroom short" : "pinned headroom unknown";
      } else if (pageable_need > 0 &&
                 (!snap.pageable_host_budget ||
                  (*snap.pageable_host_budget != UINT64_MAX && pageable_need > *snap.pageable_host_budget))) {
        fits = false;
        budget_reason = snap.pageable_host_budget ? "pageable host headroom short" : "pageable headroom unknown";
      } else if (snap.total_host_budget && *snap.total_host_budget != UINT64_MAX &&
                 sat_add_u64(pinned_need, pageable_need) > *snap.total_host_budget) {
        fits = false;
        budget_reason = "combined host headroom short";
      }
    }
  }

  std::optional<int> buffer_count = observed_.weight_buffer_slots;

  // Per-layer L2 placement inputs from the candidate bills + matrix cells.
  const int layers = target_weight_layers(entries_);
  const uint64_t kv_bytes_per_pos = shape_.kv_bytes_per_token();
  const bool streams_to_device =
      !(bills.main_model_non_expert_prefill_pcie_traffic.has_value() &&
        !bills.main_model_non_expert_prefill_pcie_traffic->applies &&
        bills.device_bytes == 0 && bills.pinned_ram_bytes == 0);
  auto layer_is_dense_resident = [&](int l) -> bool {
    if (l >= 0 && size_t(l) < bills.layer_residency.size()) {
      return bills.layer_residency[size_t(l)].dense_on_device;
    }
    return l < bills.gpu_layers;
  };
  auto layer_gpu_experts = [&](int l) -> int {
    if (l >= 0 && size_t(l) < bills.layer_residency.size()) {
      return bills.layer_residency[size_t(l)].resident_experts;
    }
    return bills.gpu_experts_per_layer;
  };
  auto layer_kv_device_positions = [&](int l) -> int {
    if (l >= 0 && size_t(l) < bills.layer_residency.size()) {
      return bills.layer_residency[size_t(l)].kv_device_positions;
    }
    return bills.device_positions;
  };
  uint64_t total_offloaded_dense_entry_bytes = 0;
  if (!bills.dense_host_cells && streams_to_device) {
    for (const auto& e : entries_) {
      if (e.drafter_id >= 0 || layer_is_dense_resident(e.layer)) continue;
      if (e.kind == MemoryEntry::Kind::whole_layer || e.kind == MemoryEntry::Kind::mtp_layer)
        total_offloaded_dense_entry_bytes = sat_add_u64(total_offloaded_dense_entry_bytes, e.bytes);
    }
  }
  auto layer_input = [&](int l, int rows, int context_pos,
                         std::string* why) -> std::optional<interfaces::LayerWorkInput> {
    interfaces::LayerWorkInput in;
    in.layer_index = l;
    in.shape.rows = rows;
    in.shape.context_pos = context_pos;
    in.shape.rows_per_pass = bills.rows_per_pass;
    in.shape.attention_q_tile_rows = 0;  // untiled host-KV fetch; the tiled backend hook lands in PR 3
    in.shape.cpu_threads = geo.cpu_threads;
    in.shape.weight_dtype = FLYX_DT_BF16;
    in.shape.compute_dtype = FLYX_DT_BF16;
    in.shape.kv_dtype = FLYX_DT_BF16;
    in.stage_kernels = geo.stage_kernels;
    in.placement.gpu_kv_positions = layer_kv_device_positions(l);
    in.placement.cpu_kv_begin = 0;
    in.placement.cpu_kv_end = bills.hosted_copies;
    in.placement.write_kv_to_host = bills.hosted_copies > 0;
    in.placement.kv_bytes_per_pos = double(kv_bytes_per_pos);
    std::vector<int> gpu_experts, cold_experts;
    bool dense_resident = layer_is_dense_resident(l);
    {
      bool dummy_dense = true;
      candidate_residency(entries_, l, bills.gpu_layers, layer_gpu_experts(l), &gpu_experts, &cold_experts,
                          &dummy_dense);
    }
    in.placement.gpu_experts = gpu_experts;
    in.placement.cold_expert_indices = cold_experts;
    in.placement.cold_path = bills.cold_path;
    // Derive per-layer weight streaming from the candidate's actual dense/expert residency
    // (never leaving an offloaded dense layer at zero upload bytes because the base matrix was GPU-tagged).
    uint64_t upload = 0, staging = 0, disk = 0;
    bool on_disk = false, streamed = false;
    bool has_dense = false;
    auto note_host_bytes = [&](MemoryLocation loc, uint64_t bytes) {
      if (bytes == 0) return;
      streamed = true;
      upload = sat_add_u64(upload, bytes);
      if (loc == MemoryLocation::pageable_ram) {
        staging = sat_add_u64(staging, bytes);
      } else if (loc == MemoryLocation::disk) {
        on_disk = true;
        disk = sat_add_u64(disk, bytes);
      }
    };
    const MemoryLocation default_offload_loc =
        (bills.pinned_ram_bytes == 0 && bills.pageable_ram_bytes > 0) ? MemoryLocation::pageable_ram
                                                                      : MemoryLocation::pinned_ram;
    const bool candidate_has_non_expert_host =
        streams_to_device &&
        (bills.main_model_non_expert_ram_bytes > 0 ||
         (bills.main_model_cold_expert_ram_bytes == 0 &&
          (bills.pinned_ram_bytes > 0 || bills.pageable_ram_bytes > 0)));
    if (streams_to_device && bills.dense_host_cells) {
      for (const auto& cell : *bills.dense_host_cells) {
        if (cell.layer == l) note_host_bytes(cell.location, cell.bytes);
      }
    }
    for (const auto& e : entries_) {
      if (e.layer != l || e.drafter_id >= 0) continue;
      if (e.kind == MemoryEntry::Kind::moe_expert) {
        const bool exp_resident = e.expert < layer_gpu_experts(l);
        if (e.location == MemoryLocation::disk) {
          note_host_bytes(MemoryLocation::disk, e.bytes);
        } else if (!exp_resident && e.location != MemoryLocation::gpu && streams_to_device) {
          note_host_bytes(e.location, e.bytes);
        }
      } else if (e.kind == MemoryEntry::Kind::whole_layer || e.kind == MemoryEntry::Kind::mtp_layer) {
        has_dense = true;
        if (bills.dense_host_cells && e.kind == MemoryEntry::Kind::whole_layer && e.location != MemoryLocation::disk)
          continue;
        if (!dense_resident && streams_to_device &&
            (e.location != MemoryLocation::gpu || candidate_has_non_expert_host)) {
          const MemoryLocation loc = (e.location != MemoryLocation::gpu) ? e.location : default_offload_loc;
          uint64_t cell_bytes = e.bytes;
          if (bills.main_model_non_expert_ram_bytes > total_offloaded_dense_entry_bytes &&
              total_offloaded_dense_entry_bytes > 0) {
            cell_bytes = uint64_t((long double)e.bytes * (long double)bills.main_model_non_expert_ram_bytes /
                                  (long double)total_offloaded_dense_entry_bytes);
          }
          note_host_bytes(loc, cell_bytes);
        } else if (e.location == MemoryLocation::disk ||
                   (e.location != MemoryLocation::gpu && candidate_has_non_expert_host)) {
          note_host_bytes(e.location, e.bytes);
        }
      }
    }
    if (!has_dense) {
      // No dense/MTP cell and no MoE width: the layer is absent from the matrix.
      bool any_cell = false;
      for (const auto& e : entries_) {
        if (e.layer == l && e.drafter_id < 0 &&
            (e.kind == MemoryEntry::Kind::moe_expert || e.kind == MemoryEntry::Kind::whole_layer ||
             e.kind == MemoryEntry::Kind::mtp_layer)) {
          any_cell = true;
          break;
        }
      }
      if (!any_cell) {
        if (why) *why = "layer " + std::to_string(l) + " has no target weight cell in the L2 matrix";
        return std::nullopt;
      }
    }
    in.placement.stream_weights = streamed;
    in.placement.weight_on_disk = on_disk;
    in.placement.weight_pageable_host = staging > 0 && staging == upload;
    if (staging > 0 && staging < upload) in.placement.weight_upload_pageable_bytes = double(staging);
    in.placement.weight_upload_bytes = streamed ? std::optional<double>(double(upload)) : std::nullopt;
    in.placement.host_staging_bytes = staging > 0 ? std::optional<double>(double(staging)) : std::nullopt;
    in.placement.disk_read_bytes = disk > 0 ? std::optional<double>(double(disk)) : std::nullopt;
    return in;
  };

  auto build_layers = [&](int rows, int context_pos,
                          std::string* why) -> std::optional<std::vector<interfaces::LayerWork>> {
    std::vector<interfaces::LayerWork> out;
    out.reserve(size_t(layers));
    // Section 6 expert routing: measured router counts when supplied, else physical upper bound
    // (distinct <= min(n_non_resident, rows * top_k) and non_resident_rows <= rows * top_k; never uniform 1/E).
    interfaces::ExpertRowCounts routing;
    if (geo.observed_expert_rows.has_value()) {
      routing = *geo.observed_expert_rows;
    } else {
      routing.counted_by = interfaces::BytesCountedBy::backend_formula;
      routing.rows_per_expert.assign(size_t(layers), {});
      for (int l = 0; l < layers; ++l) {
        int width = 0;
        for (const auto& e : entries_) {
          if (e.layer == l && e.drafter_id < 0 && e.kind == MemoryEntry::Kind::moe_expert)
            width = std::max(width, e.expert + 1);
        }
        if (width <= 0) continue;
        const int top_k = shape_.topk > 0 ? shape_.topk : 1;
        const int resident = std::clamp(layer_gpu_experts(l), 0, width);
        const int n_cold = width - resident;
        const int total_routed = rows * top_k;
        routing.rows_per_expert[size_t(l)].assign(size_t(width), 0.0);
        if (n_cold > 0) {
          const int distinct_cold = std::min(n_cold, total_routed);
          const double per_touched = distinct_cold > 0 ? double(total_routed) / double(distinct_cold) : 0.0;
          for (int k = 0; k < distinct_cold; ++k) {
            routing.rows_per_expert[size_t(l)][size_t(resident + k)] = per_touched;
          }
        } else {
          const int distinct_hot = std::min(width, total_routed);
          const double per_touched = distinct_hot > 0 ? double(total_routed) / double(distinct_hot) : 0.0;
          for (int k = 0; k < distinct_hot; ++k) {
            routing.rows_per_expert[size_t(l)][size_t(k)] = per_touched;
          }
        }
      }
    }
    for (int l = 0; l < layers; ++l) {
      std::string layer_why;
      auto in = layer_input(l, rows, context_pos, &layer_why);
      if (!in) {
        if (why) *why = layer_why;
        return std::nullopt;
      }
      in->expert_rows = &routing;
      auto lw = work(*in);
      if (!lw) {
        if (why) *why = "no layer work for layer " + std::to_string(l) + ": model hook unknown, never invented";
        return std::nullopt;
      }
      if (!lw->valid) {
        if (why) *why = "invalid layer work for layer " + std::to_string(l) + ": " + lw->error;
        return std::nullopt;
      }
      if (lw->stages.empty()) {
        if (why) *why = "layer " + std::to_string(l) + " quotes no stage work: refused, never ranked at 0 ms";
        return std::nullopt;
      }
      out.push_back(std::move(*lw));
    }
    return out;
  };

  PhaseQuote prefill;
  prefill.placement = placement;
  prefill.capacity_known = capacity_known;
  prefill.fits = fits;
  prefill.budget_reason = budget_reason;
  prefill.device_bytes = bills.device_bytes;
  prefill.host_pinned_bytes = bills.pinned_ram_bytes;
  prefill.host_pageable_bytes = bills.pageable_ram_bytes;
  prefill.workspace_bytes = bills.workspace_bytes;
  prefill.buffer_count = buffer_count;
  {
    int pos = geo.reused_prefix;
    int left = geo.prompt_rows;
    while (left > 0) {
      const int take = std::min(left, bills.rows_per_pass);
      std::string why;
      auto layers_work = build_layers(take, pos, &why);
      if (!layers_work) return refuse(why);
      PassWorkQuote pass;
      pass.context_pos = pos;
      pass.rows = take;
      pass.layers = std::move(*layers_work);
      prefill.passes.push_back(std::move(pass));
      pos += take;
      left -= take;
    }
  }

  PhaseQuote decode;
  decode.placement = placement;
  decode.capacity_known = capacity_known;
  decode.fits = fits;
  decode.budget_reason = budget_reason;
  decode.device_bytes = bills.device_bytes;
  decode.host_pinned_bytes = bills.pinned_ram_bytes;
  decode.host_pageable_bytes = bills.pageable_ram_bytes;
  decode.workspace_bytes = bills.workspace_bytes;
  decode.buffer_count = buffer_count;
  if (needs_decode) {
    const int begin = geo.reused_prefix + geo.prompt_rows;
    std::string why;
    auto layers_work = build_layers(geo.decode_rows, begin, &why);
    if (!layers_work) return refuse(why);
    DecodeIntervalQuote iv;
    iv.context_begin = begin;
    iv.context_end = begin + geo.remaining_decode_tokens;
    iv.decode_rows = geo.decode_rows;
    iv.tokens_per_round = geo.tokens_per_round;
    iv.layers = std::move(*layers_work);
    decode.decode_intervals.push_back(std::move(iv));
  }

  // Current -> prefill edge: present exactly where the current placement is
  // known and differs. Unknown current with no proven stay refuses: a switch
  // price is never assumed free.
  std::optional<PlacementChangeQuote> current_to_prefill;
  const bool stay = bills.prior_candidate_id.has_value() && *bills.prior_candidate_id == bills.candidate_id &&
                    bills.prior_layout_matches;
  if (!stay) {
    if (!geo.current_placement)
      return refuse("unknown current placement: current->prefill switch unpriced, never assumed free");
    if (!(*geo.current_placement == placement)) {
      PlacementChangeQuote edge;
      edge.feasible = true;
      edge.from_placement = *geo.current_placement;
      edge.to_placement = placement;
      edge.coexistence_peak_bytes = std::nullopt;  // unknown peak: L3 refuses the switch, never runs blind
      edge.download_bytes = bills.download_bytes;
      edge.upload_bytes = bills.upload_bytes;
      // Host memory classes stay at their pinned defaults: PR 2's directional
      // move quotes carry no class, and the shadow only ever prices stays.
      // Classed move quotes land with the backend move-class quote.
      edge.return_bytes = bills.return_bytes;
      edge.kv_stays_in_place = false;
      edge.kv_download_bytes = std::nullopt;
      edge.kv_upload_bytes = std::nullopt;
      edge.kv_staging_bytes = std::nullopt;
      edge.needs_drain = false;
      edge.needs_rebuild = false;
      edge.needs_graph_capture = false;
      edge.capacity_known = capacity_known;
      edge.runs_before_first_token = true;
      edge.measured_elapsed_ms = std::nullopt;
      current_to_prefill = edge;
    }
  }

  IssuedQuote issued = IssuedQuote::issue(epoch_, bills.quote_id);
  if (!issued.valid()) return refuse("L2 quote issue failed: empty quote_id or zero epoch");
  CandidateQuote out;
  out.epoch = epoch_;
  out.quote_id = bills.quote_id;
  out.issued_quote = std::move(issued);
  out.shadow_only = bills.shadow_only || shadow_only_;
  out.candidate_id = bills.candidate_id;
  out.bytes_counted_by = worst_l3_counted(bills);
  out.current_to_prefill = std::move(current_to_prefill);
  out.prefill = std::move(prefill);
  out.prefill_to_decode = std::nullopt;  // PR 2: one placement for both phases
  out.decode = std::move(decode);
  return out;
}

void MemoryTable::record_completed_prefill(const CandidateQuote& quote, uint64_t request_id) const {
  if (request_id == 0 || shadow_only_ || quote.shadow_only || quote.epoch == 0 || quote.quote_id.empty()) return;
  if (!quote.issued_quote.valid() || quote.issued_quote.epoch() != quote.epoch ||
      quote.issued_quote.quote_id() != quote.quote_id) {
    return;
  }
  const IssuedQuote& root_prefill =
      quote.completed_prefill_quote ? *quote.completed_prefill_quote : quote.issued_quote;
  if (!root_prefill.valid() || root_prefill.is_replacement()) return;
  issued_rank_history_[CompletedPrefillKey{quote.epoch, quote.quote_id, request_id}] = {
      make_placement_id(quote.prefill.placement), root_prefill.epoch(), root_prefill.quote_id()};
}

void MemoryTable::expire_completed_prefill(uint64_t epoch, const std::string& quote_id, uint64_t request_id) const {
  if (request_id == 0 || epoch == 0 || quote_id.empty()) return;
  issued_rank_history_.erase(CompletedPrefillKey{epoch, quote_id, request_id});
}

std::optional<CandidateQuote> MemoryTable::issue_rank_replacement_quote(
    const CandidateQuote& old, const MemoryNeeded::CandidateQuote& new_bills, const RankQuoteGeometry& geo,
    std::optional<PlacementChangeQuote> new_edge, const LayerWorkSource& work, uint64_t request_id,
    std::string* refuse_reason) const {
  auto refuse = [&](const std::string& reason) -> std::optional<CandidateQuote> {
    if (refuse_reason) *refuse_reason = reason;
    return std::nullopt;
  };
  if (request_id == 0)
    return refuse("post-prefill replacement requires an explicit non-zero request_id");
  if (geo.remaining_decode_tokens <= 0)
    return refuse("replacement needs a positive remaining decode span");
  // Authenticate the completed-prefill reference across epoch changes against
  // both its IssuedQuote value and the table's preserved quote history.
  if (old.epoch == 0 || old.quote_id.empty() || !old.issued_quote.valid() ||
      old.issued_quote.epoch() != old.epoch || old.issued_quote.quote_id() != old.quote_id) {
    return refuse("old quote lacks authenticated L2 IssuedQuote reference");
  }
  if (old.shadow_only) return refuse("shadow quote cannot authorize post-prefill replacement");
  if (!(old.epoch < epoch_))
    return refuse("post-prefill replacement requires a newer table epoch than old quote");
  const auto hist_it = issued_rank_history_.find(CompletedPrefillKey{old.epoch, old.quote_id, request_id});
  if (hist_it == issued_rank_history_.end())
    return refuse("old quote no longer authoritative: not found in table history");
  const std::string old_prefill_id = make_placement_id(old.prefill.placement);
  if (hist_it->second.prefill_placement_id != old_prefill_id)
    return refuse("old quote prefill placement does not match authenticated history");
  const IssuedQuote& root_prefill =
      old.completed_prefill_quote ? *old.completed_prefill_quote : old.issued_quote;
  if (!root_prefill.valid() || root_prefill.is_replacement() ||
      root_prefill.epoch() != hist_it->second.completed_prefill_epoch ||
      root_prefill.quote_id() != hist_it->second.completed_prefill_quote_id) {
    return refuse("authenticated completed-prefill reference mismatch across epoch change");
  }
  RankQuoteGeometry rep_geo = geo;
  if (!rep_geo.current_placement.has_value()) rep_geo.current_placement = old.prefill.placement;
  // Build the new decode phase from the new authoritative bills.
  auto fresh = issue_rank_quote(new_bills, rep_geo, work, refuse_reason);
  if (!fresh) return std::nullopt;
  if (!(fresh->decode.placement == old.prefill.placement) && !new_edge)
    return refuse("placement changed without a prefill->decode edge");
  if ((fresh->decode.placement == old.prefill.placement) && new_edge)
    return refuse("prefill->decode edge provided when placement is unchanged");
  const std::string rep_quote_id =
      (new_bills.quote_id == old.quote_id || new_bills.quote_id == root_prefill.quote_id())
          ? (new_bills.quote_id + "|E" + std::to_string(epoch_))
          : new_bills.quote_id;
  IssuedQuote replacement = IssuedQuote::issue_replacement(
      epoch_, rep_quote_id, old.prefill.placement, fresh->decode, new_edge, geo.remaining_decode_tokens);
  if (!replacement.valid()) return refuse("L2 replacement issue failed: edge, span, or bills mismatch");
  auto requoted =
      quote_decode_again_after_prefill(old, std::move(fresh->decode), std::move(new_edge),
                                       geo.remaining_decode_tokens, std::move(replacement));
  if (!requoted) {
    if (refuse_reason) *refuse_reason = "replacement quote rejected: edge or span does not bind the new decode";
    return std::nullopt;
  }
  if (new_bills.shadow_only || shadow_only_) requoted->shadow_only = true;
  if (!requoted->shadow_only && requoted->completed_prefill_quote) {
    issued_rank_history_.erase(hist_it);
    issued_rank_history_[CompletedPrefillKey{requoted->epoch, requoted->quote_id, request_id}] = {
        old_prefill_id, requoted->completed_prefill_quote->epoch(),
        requoted->completed_prefill_quote->quote_id()};
  }
  return requoted;
}

}  // namespace flyx::plan
