// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 dependency-ordered pricing: compute and VRAM-bound kernel stages take
// time ONLY from measured samples (exact match, whole-layer match, or
// two-rule work-axis bound), transfer stages take bytes / measured transfer
// rates + measured fixed costs, and unmeasured scopes refuse with their scope
// named. Peak hardware rates live separately in DiagnosticPeakRates for
// roofline diagnosis only and never affect ranking, gates, or authorization.
#include "core/plan/rank_candidates.h"
#include "core/plan/series_bound.h"
#include "core/plan/stage_schedule.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <tuple>
#include <utility>

namespace flyx::plan {
namespace {

bool finite_positive(double v) { return std::isfinite(v) && v > 0; }

std::string order_name(interfaces::PrefillOrder o) {
  return o == interfaces::PrefillOrder::layer_by_layer ? "LBL" : "PBP";
}

std::string cold_name(interfaces::ColdExpertPath c) {
  switch (c) {
    case interfaces::ColdExpertPath::gpu_reads_ram:
      return "R";
    case interfaces::ColdExpertPath::gpu_and_cpu:
      return "B";
    case interfaces::ColdExpertPath::cpu:
      return "C";
  }
  return "?";
}

bool placement_equal(const Placement& a, const Placement& b) { return a == b; }

}  // namespace

std::string make_placement_id(const Placement& p) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "L%d/E%d/R%d/%s/%s/K%d/C%d/D%d/H%d/F%d", p.gpu_layers, p.gpu_experts_per_layer,
                p.rows_per_pass, order_name(p.order).c_str(), cold_name(p.cold_path).c_str(), p.gpu_kv_positions,
                p.cpu_attention_positions, p.device_positions, p.hosted_copies, p.kv_full_precision_rows);
  return buf;
}

std::string offload_candidate_name(const OffloadCandidate& p) { return p.candidate_id; }

double physical_min_transfer_ms(double bytes, const DiagnosticPeakRates& peaks) {
  if (!(bytes > 0) || !std::isfinite(bytes)) return 0.0;
  if (!finite_positive(peaks.pcie_bytes_per_ms)) return 0.0;
  const double floor = bytes / peaks.pcie_bytes_per_ms;
  return (std::isfinite(floor) && floor >= 0) ? floor : 0.0;
}

IssuedQuote::BoundPhaseBills IssuedQuote::summarize_decode(const PhaseQuote& decode) {
  BoundPhaseBills bills;
  bills.capacity_known = decode.capacity_known;
  bills.fits = decode.fits;
  bills.device_bytes = decode.device_bytes;
  bills.host_pinned_bytes = decode.host_pinned_bytes;
  bills.host_pageable_bytes = decode.host_pageable_bytes;
  bills.workspace_bytes = decode.workspace_bytes;
  bills.buffer_count = decode.buffer_count;
  bills.intervals.reserve(decode.decode_intervals.size());
  for (const auto& iv : decode.decode_intervals) {
    BoundDecodeInterval bi;
    bi.context_begin = iv.context_begin;
    bi.context_end = iv.context_end;
    bi.decode_rows = iv.decode_rows;
    bi.tokens_per_round = iv.tokens_per_round;
    bi.layer_count = iv.layers.size();
    for (const auto& lw : iv.layers) {
      bi.total_kv_writeback_bytes += lw.kv_writeback_bytes;
      bi.total_gpu_pcie_kv_bytes += lw.gpu_pcie_kv_bytes;
      bi.total_cpu_ram_kv_bytes += lw.cpu_ram_kv_bytes;
      for (const auto& st : lw.stages) {
        double st_bytes = st.bytes;
        double st_flops = st.flops;
        for (const auto& ci : st.cpu_items) {
          st_bytes += ci.bytes;
          st_flops += ci.flops;
        }
        bi.stages.push_back({lw.layer_index, st.device, st.precision,
                             st.pinned_host ? HostMemoryClass::pinned : HostMemoryClass::pageable, st_bytes,
                             st_flops});
      }
    }
    bills.intervals.push_back(std::move(bi));
  }
  return bills;
}

IssuedQuote QuoteIssuer::issue_quote(uint64_t epoch, std::string quote_id) {
  if (epoch == 0 || quote_id.empty()) return {};
  return IssuedQuote(epoch, std::move(quote_id), false, {}, {}, false, std::nullopt, 0, std::nullopt);
}

IssuedQuote QuoteIssuer::issue_replacement_quote(uint64_t epoch, std::string quote_id,
                                                 const Placement& prefill_placement, const PhaseQuote& new_decode,
                                                 const std::optional<PlacementChangeQuote>& new_edge,
                                                 int remaining_decode_tokens) {
  if (epoch == 0 || quote_id.empty() || remaining_decode_tokens <= 0) return {};
  if (!new_decode.capacity_known || !new_decode.fits) return {};
  if (new_decode.decode_intervals.empty()) return {};
  int span = 0;
  int expect = new_decode.decode_intervals.front().context_begin;
  for (const auto& iv : new_decode.decode_intervals) {
    if (iv.decode_rows <= 0 || !finite_positive(iv.tokens_per_round)) return {};
    if (iv.context_begin != expect || iv.context_end <= iv.context_begin) return {};
    if (iv.layers.empty()) return {};
    for (const auto& lw : iv.layers) {
      if (!lw.valid) return {};
    }
    span += iv.context_end - iv.context_begin;
    expect = iv.context_end;
  }
  if (span != remaining_decode_tokens) return {};
  const bool need_edge = !(new_decode.placement == prefill_placement);
  if (need_edge && !new_edge) return {};
  if (!need_edge && new_edge) return {};
  if (new_edge) {
    if (!new_edge->feasible || !new_edge->capacity_known) return {};
    if (!(new_edge->from_placement == prefill_placement)) return {};
    if (!(new_edge->to_placement == new_decode.placement)) return {};
  }
  return IssuedQuote(epoch, std::move(quote_id), true, make_placement_id(prefill_placement),
                     make_placement_id(new_decode.placement), new_edge.has_value(), new_edge,
                     remaining_decode_tokens, IssuedQuote::summarize_decode(new_decode));
}

bool IssuedQuote::matches_replacement(const Placement& prefill_placement, const PhaseQuote& new_decode,
                                      const std::optional<PlacementChangeQuote>& new_edge,
                                      int remaining_decode_tokens) const {
  if (!valid() || !is_replacement_) return false;
  if (bound_remaining_decode_tokens_ != remaining_decode_tokens) return false;
  if (bound_prefill_id_ != make_placement_id(prefill_placement)) return false;
  if (bound_decode_id_ != make_placement_id(new_decode.placement)) return false;
  if (has_bound_edge_ != new_edge.has_value()) return false;
  if (has_bound_edge_ && !(*bound_edge_ == *new_edge)) return false;
  if (!bound_decode_bills_ || !(*bound_decode_bills_ == summarize_decode(new_decode))) return false;
  return true;
}

std::optional<CandidateQuote> quote_decode_again_after_prefill(const CandidateQuote& old, PhaseQuote new_decode,
                                                           std::optional<PlacementChangeQuote> new_edge,
                                                           int remaining_decode_tokens,
                                                           IssuedQuote replacement_quote) {
  if (!replacement_quote.valid()) return std::nullopt;
  if (!(replacement_quote.epoch() > old.epoch) || replacement_quote.quote_id() == old.quote_id) return std::nullopt;
  if (remaining_decode_tokens <= 0) return std::nullopt;
  // Post-prefill replacement needs an actual L2-issued quote reference bound
  // to the new edge (prefill -> new decode placement) and the remaining decode
  // work: missing, unissued, wrong epoch, or mismatched edge/scope refuses.
  if (!new_decode.capacity_known || !new_decode.fits) return std::nullopt;
  const bool need_edge = !(new_decode.placement == old.prefill.placement);
  if (need_edge && !new_edge) return std::nullopt;
  if (!need_edge && new_edge) return std::nullopt;
  if (new_edge) {
    if (!new_edge->feasible || !new_edge->capacity_known) return std::nullopt;
    if (!(new_edge->from_placement == old.prefill.placement)) return std::nullopt;
    if (!(new_edge->to_placement == new_decode.placement)) return std::nullopt;
  }
  if (new_decode.decode_intervals.empty()) return std::nullopt;
  int span = 0;
  int expect = new_decode.decode_intervals.front().context_begin;
  for (const auto& iv : new_decode.decode_intervals) {
    if (iv.context_begin != expect || iv.context_end <= iv.context_begin) return std::nullopt;
    span += iv.context_end - iv.context_begin;
    expect = iv.context_end;
  }
  if (span != remaining_decode_tokens) return std::nullopt;
  if (!replacement_quote.matches_replacement(old.prefill.placement, new_decode, new_edge, remaining_decode_tokens)) {
    return std::nullopt;
  }
  CandidateQuote out = old;
  out.epoch = replacement_quote.epoch();
  out.quote_id = replacement_quote.quote_id();
  out.issued_quote = std::move(replacement_quote);
  out.decode = std::move(new_decode);
  out.prefill_to_decode = std::move(new_edge);
  // The old (epoch, quote_id) quote is never mutated in place: this returns a
  // new quote; the caller keeps the old one untouched and re-checks gates.
  return out;
}

namespace {

struct SwitchPrice {
  bool ok = false;
  std::string reason;
  double ms = 0;
  bool has_estimates = false;
  bool proven = false;  // measured elapsed time, proven bound, or explicit zero move
};

SwitchPrice price_switch(const PlacementChangeQuote& e, const SpeedTable& speed,
                         const std::vector<LogicalMeasurementSeries>& series_index,
                         std::vector<MeasuredTimeDiff>* diffs_out, const std::string& candidate_id,
                         const DiagnosticPeakRates* peaks = nullptr) {
  SwitchPrice out;
  if (!e.feasible) {
    out.reason = "switch not feasible: L2 proved no legal move";
    return out;
  }
  if (!e.capacity_known) {
    out.reason = "unknown capacity: the switch peak was never quoted";
    return out;
  }
  // Move and return sizes are optional: explicit 0 means no move, while a
  // missing quote is unknown and never silently reads as 0.
  if (!e.coexistence_peak_bytes) {
    out.reason = "unknown switch peak: coexistence_peak_bytes was never quoted";
    return out;
  }
  if (!e.download_bytes) {
    out.reason = "unknown switch move: download_bytes was never quoted";
    return out;
  }
  if (!e.upload_bytes) {
    out.reason = "unknown switch move: upload_bytes was never quoted";
    return out;
  }
  if (!e.return_bytes) {
    out.reason = "unknown switch return: return_bytes was never quoted";
    return out;
  }
  // Directional KV moves: unknown KV is never confused with 0 KV. Where KV
  // does not stay in place, the download, upload, AND staging sizes must all
  // be engaged.
  if (!e.kv_stays_in_place) {
    if (!e.kv_download_bytes) {
      out.reason = "unknown switch KV move: kv_download_bytes was never quoted";
      return out;
    }
    if (!e.kv_upload_bytes) {
      out.reason = "unknown switch KV move: kv_upload_bytes was never quoted";
      return out;
    }
    if (!e.kv_staging_bytes) {
      out.reason = "unknown switch KV move: kv_staging_bytes was never quoted";
      return out;
    }
  }
  if (e.measured_elapsed_ms) {
    if (!std::isfinite(*e.measured_elapsed_ms) || *e.measured_elapsed_ms < 0) {
      out.reason = "invalid switch quote: measured_elapsed_ms is non-finite or negative";
      return out;
    }
    const double m = *e.measured_elapsed_ms;
    double floor = 0;
    bool floor_known = false;
    double phys_floor = 0;
    auto add_pcie_floor = [&](uint64_t bytes, bool h2d, HostMemoryClass mem_class) {
      if (bytes == 0) return;
      const auto dev = h2d ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
      const TransferLookupResult tb =
          resolve_transfer_work_bound(series_index, dev, mem_class, double(bytes), nullptr, "switch", candidate_id,
                                      std::nullopt, h2d ? "switch_h2d" : "switch_d2h");
      if (!tb.found) return;
      floor += tb.ms;
      floor_known = true;
      if (is_measured_fixed_cost(speed.copy_start_ms)) floor += speed.copy_start_ms.value;
      if (peaks) phys_floor += physical_min_transfer_ms(double(bytes), *peaks);
    };
    add_pcie_floor(*e.download_bytes, false, e.download_memory_class);
    add_pcie_floor(*e.upload_bytes, true, e.upload_memory_class);
    if (!e.kv_stays_in_place) {
      add_pcie_floor(*e.kv_download_bytes, false, e.kv_download_memory_class);
      add_pcie_floor(*e.kv_upload_bytes, true, e.kv_upload_memory_class);
      if (*e.kv_staging_bytes > 0 && is_measured_transfer_rate(speed.shared_ram_bytes_per_ms)) {
        floor += double(*e.kv_staging_bytes) / speed.shared_ram_bytes_per_ms.value;
        floor_known = true;
      }
    }
    if ((e.needs_drain || e.needs_rebuild) && is_measured_fixed_cost(speed.sync_ms)) {
      floor += speed.sync_ms.value;
      floor_known = true;
    }
    if (e.needs_graph_capture && is_measured_fixed_cost(speed.graph_capture_ms)) {
      floor += speed.graph_capture_ms.value;
      floor_known = true;
    }
    const bool any_bytes = *e.download_bytes > 0 || *e.upload_bytes > 0 ||
                           (!e.kv_stays_in_place &&
                            (*e.kv_download_bytes > 0 || *e.kv_upload_bytes > 0 || *e.kv_staging_bytes > 0));
    const bool any_work = any_bytes || e.needs_drain || e.needs_rebuild || e.needs_graph_capture;
    if (any_work && !(m > 0)) {
      out.reason = "physics contradiction: measured switch reports zero time for nonzero move";
      return out;
    }
    if (floor_known && m < floor - 1e-9) {
      out.reason = "physics contradiction: measured switch faster than bus floor";
      return out;
    }
    if (phys_floor > 0 && m < phys_floor - 1e-9) {
      emit_physical_min_diff(diffs_out, "switch", candidate_id, std::nullopt, "switch", phys_floor, m, 2);
      out.reason = "physics contradiction: measured switch faster than physical minimum";
      return out;
    }
    out.ms = m;
    out.ok = true;
    out.proven = true;
    return out;
  }
  const struct Dir {
    uint64_t bytes;
    bool h2d;
    HostMemoryClass mem_class;
    const char* what;
  } dirs[] = {{*e.download_bytes, false, e.download_memory_class, "download"},
              {*e.upload_bytes, true, e.upload_memory_class, "upload"}};
  for (const auto& d : dirs) {
    if (d.bytes == 0) continue;
    const auto dev = d.h2d ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
    bool phys_violation = false;
    const TransferLookupResult tb = resolve_transfer_work_bound(series_index, dev, d.mem_class, double(d.bytes),
                                                                diffs_out, "switch", candidate_id, std::nullopt, d.what,
                                                                peaks, &phys_violation);
    if (phys_violation) {
      out.reason = std::string("physics contradiction: measured switch transfer faster than physical minimum for ") +
                   d.what;
      return out;
    }
    if (!tb.found) {
      out.reason = std::string("unmeasured scope: switch ") + (d.h2d ? "pcie_h2d" : "pcie_d2h") + " (" +
                   (d.mem_class == HostMemoryClass::pinned ? "pinned" : "pageable") +
                   ", bytes=" + fmt_scope_num(double(d.bytes)) + ") for " + d.what +
                   (tb.series_broken ? " (MeasurementSeries invalidated by rule (a)/(b) contradiction)" : "");
      return out;
    }
    out.has_estimates = true;
    out.ms += tb.ms;
    if (!is_measured_fixed_cost(speed.copy_start_ms)) {
      out.reason = "unmeasured scope: switch fixed cost copy_start_ms";
      return out;
    }
    out.ms += speed.copy_start_ms.value;
  }
  if (!e.kv_stays_in_place) {
    const struct KDir {
      uint64_t bytes;
      bool h2d;
      HostMemoryClass mem_class;
      const char* what;
    } kdirs[] = {{*e.kv_download_bytes, false, e.kv_download_memory_class, "kv_download"},
                 {*e.kv_upload_bytes, true, e.kv_upload_memory_class, "kv_upload"}};
    for (const auto& d : kdirs) {
      if (d.bytes == 0) continue;
      const auto dev = d.h2d ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
      bool phys_violation = false;
      const TransferLookupResult tb = resolve_transfer_work_bound(series_index, dev, d.mem_class, double(d.bytes),
                                                                  diffs_out, "switch", candidate_id, std::nullopt,
                                                                  d.what, peaks, &phys_violation);
      if (phys_violation) {
        out.reason = std::string("physics contradiction: measured switch transfer faster than physical minimum for ") +
                     d.what;
        return out;
      }
      if (!tb.found) {
        out.reason = std::string("unmeasured scope: switch ") + (d.h2d ? "pcie_h2d" : "pcie_d2h") + " (" +
                     (d.mem_class == HostMemoryClass::pinned ? "pinned" : "pageable") +
                     ", bytes=" + fmt_scope_num(double(d.bytes)) + ") for " + d.what +
                     (tb.series_broken ? " (MeasurementSeries invalidated by rule (a)/(b) contradiction)" : "");
        return out;
      }
      out.has_estimates = true;
      out.ms += tb.ms;
      if (!is_measured_fixed_cost(speed.copy_start_ms)) {
        out.reason = "unmeasured scope: switch fixed cost copy_start_ms";
        return out;
      }
      out.ms += speed.copy_start_ms.value;
    }
    if (*e.kv_staging_bytes > 0) {
      if (!is_measured_transfer_rate(speed.shared_ram_bytes_per_ms)) {
        out.reason = "unmeasured scope: switch kv_staging (shared_ram_bytes_per_ms)";
        return out;
      }
      out.has_estimates = true;
      out.ms += double(*e.kv_staging_bytes) / speed.shared_ram_bytes_per_ms.value;
    }
  }
  if (e.needs_drain || e.needs_rebuild) {
    if (!is_measured_fixed_cost(speed.sync_ms)) {
      out.reason = "unmeasured scope: switch fixed cost sync_ms";
      return out;
    }
    out.has_estimates = true;
    out.ms += speed.sync_ms.value;
  }
  if (e.needs_graph_capture) {
    if (!is_measured_fixed_cost(speed.graph_capture_ms)) {
      out.reason = "unmeasured scope: switch fixed cost graph_capture_ms";
      return out;
    }
    out.has_estimates = true;
    out.ms += speed.graph_capture_ms.value;
  }
  if (!std::isfinite(out.ms) || out.ms < 0) {
    out.reason = "switch price is non-finite";
    return out;
  }
  const bool zero_move = *e.download_bytes == 0 && *e.upload_bytes == 0 &&
                         (e.kv_stays_in_place || (*e.kv_download_bytes == 0 && *e.kv_upload_bytes == 0 &&
                                                  *e.kv_staging_bytes == 0));
  out.proven = zero_move && !e.needs_drain && !e.needs_rebuild && !e.needs_graph_capture;
  out.ok = true;
  return out;
}

struct DecodePrice {
  bool ok = false;
  std::string reason;
  double total_ms = 0;
  double first_round_ms = 0;
  double worst_ms_per_token = 0;
  double avg_ms_per_token = 0;
  bool has_estimates = false;
  bool all_proven = true;
  std::vector<OffloadCandidate::StageTimeBound> stage_time_bounds;
};

// Validates that passes cover the EXACT prompt span [base, base + rows) with
// zero gaps, zero overlaps, and positive widths, then prices each pass's OWN
// layers.
PhasePrice price_prefill(const PhaseQuote& phase, const SpeedTable& speed,
                         const std::vector<LogicalMeasurementSeries>& series_index, const DiagnosticPeakRates* peaks,
                         const std::string& candidate_id, int prompt_rows, int reused_prefix, bool decode_runs,
                         int cpu_threads, std::vector<MeasuredTimeDiff>* measured_time_diffs) {
  PhasePrice out;
  if (!phase.capacity_known) {
    out.reason = "unknown capacity: L2 quoted no fit for this phase";
    return out;
  }
  if (!phase.fits) {
    out.reason = "over budget: this phase does not fit";
    return out;
  }
  const bool cached_reply = (prompt_rows <= 0 && reused_prefix > 0);
  (void)decode_runs;
  if (prompt_rows <= 0 && !cached_reply) {
    if (!phase.passes.empty()) {
      out.reason = "prefill passes quoted but prompt_rows == 0";
      return out;
    }
    out.ok = true;
    out.ms = 0;
    return out;
  }
  if (phase.passes.empty()) {
    out.reason = cached_reply ? "no replay or tail recomputation quoted for cached prompt"
                              : "no layer work quoted for this phase";
    return out;
  }
  // Exact contiguous cover of [reused_prefix, reused_prefix + prompt_rows),
  // or for a fully cached reply (prompt_rows == 0, reused_prefix > 0,
  // decode_runs), the replay_head or tail recomputation span ending at
  // reused_prefix (core/exec/generation.cpp:256-287).
  int expect = cached_reply ? phase.passes.front().context_pos : reused_prefix;
  if (cached_reply && (expect < 0 || expect >= reused_prefix)) {
    out.reason = "invalid cached replay/tail span start";
    return out;
  }
  size_t n_layers = 0;
  for (size_t k = 0; k < phase.passes.size(); ++k) {
    const PassWorkQuote& pass = phase.passes[k];
    if (pass.rows <= 0) {
      out.reason = "prefill pass " + std::to_string(k) + " has non-positive rows";
      return out;
    }
    if (phase.placement.rows_per_pass > 0 && pass.rows > phase.placement.rows_per_pass) {
      out.reason = "prefill pass " + std::to_string(k) + " exceeds rows_per_pass";
      return out;
    }
    if (pass.context_pos != expect) {
      out.reason = "incomplete/gapped/overlapping prefill span at pass " + std::to_string(k);
      return out;
    }
    expect += pass.rows;
    if (pass.layers.empty()) {
      out.reason = "prefill pass " + std::to_string(k) + " quotes no layer work";
      return out;
    }
    if (k == 0) {
      n_layers = pass.layers.size();
    } else if (pass.layers.size() != n_layers) {
      out.reason = "prefill pass " + std::to_string(k) + " quotes a different layer count";
      return out;
    }
    for (size_t l = 0; l < pass.layers.size(); ++l) {
      const auto& lw = pass.layers[l];
      if (!lw.valid) {
        out.reason = "invalid LayerWork at pass " + std::to_string(k) + " layer " + std::to_string(l) + ": " + lw.error;
        return out;
      }
      if (lw.layer_index != int(l)) {
        out.reason = "prefill pass " + std::to_string(k) + " layer " + std::to_string(l) + " carries layer_index " +
                     std::to_string(lw.layer_index);
        return out;
      }
      if (lw.rows != pass.rows || lw.context_pos != pass.context_pos) {
        out.reason = "prefill pass " + std::to_string(k) + " layer " + std::to_string(l) +
                     " carries mismatching rows/context_pos";
        return out;
      }
      std::string why;
      if (!validate_stages(lw.stages, &why)) {
        out.reason = "prefill pass " + std::to_string(k) + " layer " + std::to_string(l) + ": " + why;
        return out;
      }
    }
  }
  if (expect != reused_prefix + prompt_rows) {
    out.reason = "incomplete prefill span: passes cover " + std::to_string(expect - reused_prefix) + " of " +
                 std::to_string(prompt_rows) + " rows";
    return out;
  }
  std::vector<ChunkView> chunks;
  for (size_t k = 0; k < phase.passes.size(); ++k) {
    const PassWorkQuote& pass = phase.passes[k];
    chunks.push_back({pass.context_pos, pass.context_pos + pass.rows, pass.rows, &pass.layers, int(k)});
  }
  return price_chunks(chunks, phase.placement, phase.buffer_count, speed, series_index, peaks, WorkPhase::prefill,
                      candidate_id, "prefill", cpu_threads, measured_time_diffs);
}

// Validates that decode intervals cover the EXACT decode span
// [base, base + remaining) with zero gaps and overlaps, then prices each
// interval's round directly from its own layers.
DecodePrice price_decode(const PhaseQuote& phase, const SpeedTable& speed,
                          const std::vector<LogicalMeasurementSeries>& series_index, const DiagnosticPeakRates* peaks,
                          const std::string& candidate_id, int remaining_decode_tokens, int decode_base,
                          int cpu_threads, std::vector<MeasuredTimeDiff>* measured_time_diffs) {
  DecodePrice out;
  if (remaining_decode_tokens <= 0) {
    out.ok = true;
    return out;
  }
  if (!phase.capacity_known) {
    out.reason = "unknown capacity: L2 quoted no fit for this phase";
    return out;
  }
  if (!phase.fits) {
    out.reason = "over budget: this phase does not fit";
    return out;
  }
  if (phase.decode_intervals.empty()) {
    out.reason = "no layer work quoted for this phase";
    return out;
  }
  int expect = decode_base;
  size_t n_layers = 0;
  for (size_t j = 0; j < phase.decode_intervals.size(); ++j) {
    const DecodeIntervalQuote& iv = phase.decode_intervals[j];
    if (iv.decode_rows <= 0) {
      out.reason = "decode interval " + std::to_string(j) + " has non-positive decode_rows";
      return out;
    }
    if (!std::isfinite(iv.tokens_per_round) || iv.tokens_per_round <= 0) {
      out.reason = "decode interval " + std::to_string(j) + " has non-finite or non-positive tokens_per_round";
      return out;
    }
    if (iv.context_begin != expect || iv.context_end <= iv.context_begin) {
      out.reason = "incomplete/gapped/overlapping decode span at interval " + std::to_string(j);
      return out;
    }
    expect = iv.context_end;
    if (iv.layers.empty()) {
      out.reason = "decode interval " + std::to_string(j) + " quotes no layer work";
      return out;
    }
    if (j == 0) {
      n_layers = iv.layers.size();
    } else if (iv.layers.size() != n_layers) {
      out.reason = "decode interval " + std::to_string(j) + " quotes a different layer count";
      return out;
    }
    for (size_t l = 0; l < iv.layers.size(); ++l) {
      const auto& lw = iv.layers[l];
      if (!lw.valid) {
        out.reason = "invalid LayerWork at decode interval " + std::to_string(j) + " layer " + std::to_string(l) +
                     ": " + lw.error;
        return out;
      }
      if (lw.layer_index != int(l)) {
        out.reason = "decode interval " + std::to_string(j) + " layer " + std::to_string(l) + " carries layer_index " +
                     std::to_string(lw.layer_index);
        return out;
      }
      if (lw.rows != iv.decode_rows || lw.context_pos < iv.context_begin || lw.context_pos >= iv.context_end) {
        out.reason = "decode interval " + std::to_string(j) + " layer " + std::to_string(l) +
                     " carries mismatching rows/context_pos";
        return out;
      }
      std::string why;
      if (!validate_stages(lw.stages, &why)) {
        out.reason = "decode interval " + std::to_string(j) + " layer " + std::to_string(l) + ": " + why;
        return out;
      }
    }
  }
  if (expect != decode_base + remaining_decode_tokens) {
    out.reason = "incomplete decode span: intervals cover " + std::to_string(expect - decode_base) + " of " +
                 std::to_string(remaining_decode_tokens) + " tokens";
    return out;
  }
  double total = 0, worst = 0;
  bool has_estimates = false;
  bool all_proven = true;
  for (size_t j = 0; j < phase.decode_intervals.size(); ++j) {
    const DecodeIntervalQuote& iv = phase.decode_intervals[j];
    const ChunkView chunk{iv.context_begin, iv.context_end, iv.decode_rows, &iv.layers, int(j)};
    PhasePrice round = price_chunks({chunk}, phase.placement, phase.buffer_count, speed, series_index, peaks,
                                    WorkPhase::decode, candidate_id, "decode", cpu_threads, measured_time_diffs);
    if (!round.ok) {
      out.reason = round.reason;
      return out;
    }
    has_estimates = has_estimates || round.has_estimates;
    all_proven = all_proven && round.all_proven;
    const double ms_per_token = round.ms / iv.tokens_per_round;
    if (!std::isfinite(ms_per_token) || ms_per_token < 0) {
      out.reason = "decode round price is non-finite";
      return out;
    }
    total += ms_per_token * double(iv.context_end - iv.context_begin);
    worst = std::max(worst, ms_per_token);
    if (j == 0) out.first_round_ms = round.ms;
    out.stage_time_bounds.insert(out.stage_time_bounds.end(), round.stage_time_bounds.begin(), round.stage_time_bounds.end());
  }
  out.ok = true;
  out.total_ms = total;
  out.worst_ms_per_token = worst;
  out.avg_ms_per_token = total / double(remaining_decode_tokens);
  out.has_estimates = has_estimates;
  out.all_proven = all_proven;
  return out;
}

}  // namespace


SwitchSaving evaluate_switch(int remaining_tokens, double stay_ms, double switch_plan_ms, double switch_ms,
                           double incremental_return_ms, double estimate_error_ms) {
  SwitchSaving out;
  out.remaining_tokens = remaining_tokens;
  out.stay_ms = stay_ms;
  out.switch_plan_ms = switch_plan_ms;
  out.switch_ms = switch_ms;
  out.incremental_return_ms = incremental_return_ms;
  out.estimate_error_ms = estimate_error_ms;
  if (remaining_tokens <= 0 || !std::isfinite(stay_ms) || stay_ms < 0 || !std::isfinite(switch_plan_ms) ||
      switch_plan_ms < 0 || !std::isfinite(switch_ms) || switch_ms < 0 || !std::isfinite(incremental_return_ms) ||
      incremental_return_ms < 0 || !std::isfinite(estimate_error_ms) || estimate_error_ms < 0) {
    // Any negative or non-finite input invalidates the evaluation: a
    // negative estimate_error_ms in particular never makes a losing switch
    // pass.
    out.valid = false;
    out.should_switch = false;
    return out;
  }
  out.valid = true;
  // The return cost already inside switch_ms is never deducted twice:
  // incremental_return_ms carries only the extra, non-double-counted part.
  out.conservative_net_saving = (stay_ms - switch_plan_ms) - switch_ms - incremental_return_ms - estimate_error_ms;
  out.should_switch = out.conservative_net_saving > 0;
  return out;
}

std::vector<OffloadCandidate> rank_candidates(const RankInputs& in, std::vector<RejectedCandidate>* refused,
                                              std::vector<MeasuredTimeDiff>* measured_time_diffs) {
  auto refuse = [&](const std::string& id, const std::string& reason) {
    if (refused) refused->push_back({id, reason});
  };
  if (in.candidates.empty()) {
    refuse("", "no candidates to rank");
    return {};
  }
  if (in.request_work.prompt_rows < 0 || in.request_work.remaining_decode_tokens < 0) {
    refuse("", "negative prompt_rows or remaining_decode_tokens");
    return {};
  }
  if (in.cpu_threads < 1) {
    refuse("", "no CPU pool: cpu_threads is missing or not positive");
    return {};
  }
  // Every gate input must be finite and non-negative, or nothing is ranked.
  if ((!std::isfinite(in.speed_limits.min_tokens_per_second) || in.speed_limits.min_tokens_per_second < 0) ||
      (!std::isfinite(in.speed_limits.chat_decode_ms_per_token) || in.speed_limits.chat_decode_ms_per_token < 0) ||
      (!std::isfinite(in.speed_limits.chat_ttft_ms) || in.speed_limits.chat_ttft_ms < 0)) {
    refuse("", "invalid gate: a gate input is negative or non-finite");
    return {};
  }

  const std::vector<LogicalMeasurementSeries> series_index = build_measurement_series_index(in.speed);
  std::vector<OffloadCandidate> priced;
  for (const CandidateQuote& q : in.candidates) {
    const std::string& id = q.candidate_id.empty() ? std::string("<unnamed>") : q.candidate_id;
    if (q.candidate_id.empty()) {
      refuse(id, "missing candidate_id");
      continue;
    }
    const bool decode_runs = in.request_work.remaining_decode_tokens > 0;
    const bool emits_first_token =
        (in.request_work.prompt_rows > 0 || in.request_work.reused_prefix > 0 || decode_runs);
    const bool pre_delivery_prefill_to_decode =
        (emits_first_token && q.prefill_to_decode && q.prefill_to_decode->runs_before_first_token);
    const bool run_prefill_to_decode = (decode_runs || pre_delivery_prefill_to_decode);
    // Edge presence: a switch edge is quoted whenever the placements differ.
    // A supplied current_to_prefill edge always needs the verified current
    // placement and must run exactly current -> prefill.
    if (q.current_to_prefill) {
      if (!in.has_current_placement) {
        refuse(id, "current_to_prefill edge supplied without verified current_placement");
        continue;
      }
      if (!placement_equal(q.current_to_prefill->from_placement, in.current_placement) ||
          !placement_equal(q.current_to_prefill->to_placement, q.prefill.placement)) {
        refuse(id, "edge mismatch: current_to_prefill runs a different placement change");
        continue;
      }
    } else if (in.has_current_placement && !placement_equal(in.current_placement, q.prefill.placement)) {
      refuse(id, "no transition quote: current_to_prefill is missing for a changed prefill placement");
      continue;
    }
    if (run_prefill_to_decode && q.prefill_to_decode) {
      if (!placement_equal(q.prefill_to_decode->from_placement, q.prefill.placement) ||
          !placement_equal(q.prefill_to_decode->to_placement, q.decode.placement)) {
        refuse(id, "edge mismatch: prefill_to_decode runs a different placement change");
        continue;
      }
    } else if (!placement_equal(q.prefill.placement, q.decode.placement) && decode_runs && !q.prefill_to_decode) {
      refuse(id, "no transition quote: prefill_to_decode is missing for a changed decode placement");
      continue;
    }

    // Bytes counted by formula or measurement start unproven; an estimated
    // byte quote never authorizes execution.
    bool has_estimates = (q.bytes_counted_by == interfaces::BytesCountedBy::estimate);
    bool all_proven = (q.bytes_counted_by != interfaces::BytesCountedBy::estimate);
    // Routing and access-pattern proof: every executed LayerWork must carry
    // measured or formula-counted routing and physical host/CPU access
    // partitions, never guesses. Any estimated partition blocks authorization.
    auto check_layer_tags = [&](const std::vector<interfaces::LayerWork>& layers) -> bool {
      for (const auto& lw : layers) {
        if (lw.routing_counted_by == interfaces::BytesCountedBy::estimate ||
            lw.access_pattern_counted_by == interfaces::BytesCountedBy::estimate ||
            lw.gpu_pcie_kv_counted_by == interfaces::BytesCountedBy::estimate ||
            lw.cpu_ram_kv_counted_by == interfaces::BytesCountedBy::estimate) {
          return false;
        }
      }
      return true;
    };
    bool routing_ok = true;
    for (const auto& pass : q.prefill.passes) {
      if ((in.request_work.prompt_rows > 0 || in.request_work.reused_prefix > 0 || !q.prefill.passes.empty()) &&
          !check_layer_tags(pass.layers))
        routing_ok = false;
    }
    for (const auto& iv : q.decode.decode_intervals) {
      if (decode_runs && !check_layer_tags(iv.layers)) routing_ok = false;
    }
    // Estimated routing or access patterns are estimates too: they clear
    // execution authorization just like any other formula estimate.
    if (!routing_ok) has_estimates = true;
    const DiagnosticPeakRates* diag_peaks = in.diagnostic_peaks ? &*in.diagnostic_peaks : nullptr;
    std::vector<MeasuredTimeDiff> local_diffs;
    std::vector<MeasuredTimeDiff>* diffs_sink = measured_time_diffs ? measured_time_diffs : &local_diffs;
    const size_t diffs_before_prefill = diffs_sink->size();
    double current_to_prefill_ms = 0;
    if (q.current_to_prefill) {
      SwitchPrice s =
          price_switch(*q.current_to_prefill, in.speed, series_index, diffs_sink, q.candidate_id, diag_peaks);
      if (!s.ok) {
        refuse(id, s.reason);
        continue;
      }
      current_to_prefill_ms = s.ms;
      has_estimates = has_estimates || s.has_estimates;
      all_proven = all_proven && s.proven;
    }
    PhasePrice pre = price_prefill(q.prefill, in.speed, series_index, diag_peaks, q.candidate_id,
                                   in.request_work.prompt_rows, in.request_work.reused_prefix, decode_runs,
                                   in.cpu_threads, diffs_sink);
    if (!pre.ok) {
      refuse(id, pre.reason);
      continue;
    }
    has_estimates = has_estimates || pre.has_estimates;
    all_proven = all_proven && pre.all_proven;
    double prefill_to_decode_ms = 0;
    if (run_prefill_to_decode && q.prefill_to_decode) {
      SwitchPrice s2 =
          price_switch(*q.prefill_to_decode, in.speed, series_index, diffs_sink, q.candidate_id, diag_peaks);
      if (!s2.ok) {
        refuse(id, s2.reason);
        continue;
      }
      prefill_to_decode_ms = s2.ms;
      has_estimates = has_estimates || s2.has_estimates;
      all_proven = all_proven && s2.proven;
    }
    DecodePrice dec;
    if (decode_runs) {
      dec = price_decode(q.decode, in.speed, series_index, diag_peaks, q.candidate_id,
                         in.request_work.remaining_decode_tokens,
                         in.request_work.reused_prefix + in.request_work.prompt_rows, in.cpu_threads, diffs_sink);
      if (!dec.ok) {
        refuse(id, dec.reason);
        continue;
      }
      has_estimates = has_estimates || dec.has_estimates;
      all_proven = all_proven && dec.all_proven;
    } else {
      dec.ok = true;
    }
    const double prefill_ms = pre.ms;
    const double switch_ms = current_to_prefill_ms + prefill_to_decode_ms;
    // TTFT is the first-token event per core/exec/generation.cpp:256-287 and
    // :644-663: current_to_prefill + prefill (or replay_head / tail
    // recomputation for cached replies) + any pre-delivery prefill_to_decode
    // transition (e.g. returning the prefill loan before deliver(r), even
    // for a first-token-only reply with no steady decode rounds after it).
    // Post-delivery transitions and steady decode rounds stay excluded.
    const double pre_delivery_prefill_to_decode_ms = pre_delivery_prefill_to_decode ? prefill_to_decode_ms : 0.0;
    const double ttft_ms = current_to_prefill_ms + prefill_ms + pre_delivery_prefill_to_decode_ms;
    const double whole = prefill_ms + switch_ms + (decode_runs ? dec.total_ms : 0);

    // Execution authorization gates: the decode floor and the two relative
    // bars against the same chat baseline. Estimates are ranked (labeled)
    // but never authorized: authorization needs measured elapsed time (or a
    // proven conservative bound) for every executed stage and switch edge,
    // an issued quote reference, and non-estimated bytes, routing, and
    // access patterns.
    if (decode_runs && in.speed_limits.min_tokens_per_second > 0) {
      const double avg_tok_s = dec.avg_ms_per_token > 0 ? 1000.0 / dec.avg_ms_per_token
                                                        : std::numeric_limits<double>::infinity();
      const double worst_tok_s = dec.worst_ms_per_token > 0 ? 1000.0 / dec.worst_ms_per_token
                                                            : std::numeric_limits<double>::infinity();
      if (!(avg_tok_s >= in.speed_limits.min_tokens_per_second && worst_tok_s >= in.speed_limits.min_tokens_per_second)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "below the decode floor: %.1f tok/s under %.1f min_tokens_per_second",
                      std::min(avg_tok_s, worst_tok_s), in.speed_limits.min_tokens_per_second);
        refuse(id, buf);
        continue;
      }
    }
    if (decode_runs && in.speed_limits.chat_decode_ms_per_token > 0) {
      if (dec.avg_ms_per_token > in.speed_limits.chat_decode_ms_per_token * 1.01 ||
          dec.worst_ms_per_token > in.speed_limits.chat_decode_ms_per_token * 1.01) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "chat decode more than 1%% slower: %.4f ms/token over baseline %.4f",
                      std::max(dec.avg_ms_per_token, dec.worst_ms_per_token), in.speed_limits.chat_decode_ms_per_token);
        refuse(id, buf);
        continue;
      }
    }
    // The TTFT bar always binds where set, even with a cached (empty) prompt:
    // a 50 ms TTFT against a 1 ms baseline refuses.
    if (in.speed_limits.chat_ttft_ms > 0) {
      if (ttft_ms > in.speed_limits.chat_ttft_ms * 1.05) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "chat TTFT more than 5%% slower: %.3f ms over baseline %.3f", ttft_ms,
                      in.speed_limits.chat_ttft_ms);
        refuse(id, buf);
        continue;
      }
    }

    OffloadCandidate c;
    c.candidate_id = q.candidate_id;
    c.quote_epoch = q.epoch;
    c.quote_id = q.quote_id;
    c.prefill = q.prefill.placement;
    c.decode = q.decode.placement;
    c.gpu_layers = q.prefill.placement.gpu_layers;
    c.gpu_experts_per_layer = q.prefill.placement.gpu_experts_per_layer;
    c.rows_per_pass = q.prefill.placement.rows_per_pass;
    c.whole_ms = whole;
    c.prefill_ms = prefill_ms;
    c.decode_ms = decode_runs ? dec.total_ms : 0;
    c.switch_ms = switch_ms;
    c.ttft_ms = ttft_ms;
    c.ms_per_token = decode_runs ? dec.avg_ms_per_token : 0;
    c.has_estimates = has_estimates;
    bool quote_ok = q.epoch > 0 && !q.quote_id.empty() && q.issued_quote.valid() &&
                    q.issued_quote.epoch() == q.epoch && q.issued_quote.quote_id() == q.quote_id;
    if (quote_ok && q.issued_quote.is_replacement()) {
      quote_ok = decode_runs && q.issued_quote.matches_replacement(q.prefill.placement, q.decode, q.prefill_to_decode,
                                                                    in.request_work.remaining_decode_tokens);
    }
    c.all_stage_times_measured = all_proven && !has_estimates;
    c.authorized_for_execution = quote_ok && routing_ok && all_proven && !has_estimates;
    c.stage_time_bounds = std::move(pre.stage_time_bounds);
    if (decode_runs) {
      c.stage_time_bounds.insert(c.stage_time_bounds.end(), dec.stage_time_bounds.begin(), dec.stage_time_bounds.end());
    }
    // Stamp the exact originating input key onto the ranked result so no table
    // builder or wrapper can relabel it.
    c.cpu_threads = in.cpu_threads;
    c.speed_table_version = in.speed.version;
    c.speed_limits = in.speed_limits;
    c.request_work = in.request_work;
    c.current_placement = in.current_placement;
    c.has_current_placement = in.has_current_placement;
    // Any wider-is-slower or outside-spread formula gap priced for this
    // candidate marks it for diagnosis. Marking never alters the order.
    for (size_t i = diffs_before_prefill; i < diffs_sink->size(); ++i) {
      const auto& a = (*diffs_sink)[i];
      if (a.candidate_id == q.candidate_id && a.has_enough_samples) {
        c.timing_looks_wrong = true;
        break;
      }
    }
    if (!std::isfinite(whole) || whole < 0) continue;
    priced.push_back(c);
  }

  // Collapse duplicate candidate_ids to the cheapest quote.
  std::sort(priced.begin(), priced.end(), [](const OffloadCandidate& a, const OffloadCandidate& b) {
    if (a.candidate_id != b.candidate_id) return a.candidate_id < b.candidate_id;
    return *a.whole_ms < *b.whole_ms;
  });
  priced.erase(std::unique(priced.begin(), priced.end(),
                           [](const OffloadCandidate& a, const OffloadCandidate& b) {
                             return a.candidate_id == b.candidate_id;
                           }),
               priced.end());

  std::sort(priced.begin(), priced.end(), [](const OffloadCandidate& a, const OffloadCandidate& b) {
    if (*a.whole_ms != *b.whole_ms) return *a.whole_ms < *b.whole_ms;
    return a.candidate_id < b.candidate_id;
  });
  return priced;
}

}  // namespace flyx::plan
