// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit price (2D offload): definitions. See price.h.
#include "core/plan/price.h"

#include <utility>
#include <vector>

#include "core/plan/memory_table.h"

namespace flyx::plan {

UnitPriceBreakdown price_detailed(const BakedState& baked, const OffloadPlan& plan, const WorkKey& key,
                                  SessionKvState session_kv, const PassPricer& pricer, const MoveCost& moves, const PassRules& rules,
                                  bool collect_bounds, const PlanTrafficOverlay* quote, PassPricerScratch* scratch,
                                  std::vector<PassShape>* pass_buf, const PrecomputedMove* precomputed_move,
                                  std::span<const interfaces::LayerPlacementInput> precomputed_inputs,
                                  const std::string* precomputed_pkey) {
  UnitPriceBreakdown out;
  if (key.rows <= 0 || (key.kind == BatchKind::single && session_kv.get(key.session).filled < 0) ||
      (key.kind == BatchKind::fused_decode && key.requests.empty())) {
    out.total.missing = "unmeasured scope: price needs positive rows and valid context/requests";
    return out;
  }
  double move_out_ms = 0;
  double move_back_ms = 0;
  double move_out_noise_ms = 0;
  double move_back_noise_ms = 0;
  bool moves_proven = true;
  if (precomputed_move != nullptr) {
    if (!precomputed_move->ok) {
      out.total.missing = "unmeasured scope: precomputed move refused";
      return out;
    }
    move_out_ms = precomputed_move->move_out_ms;
    move_back_ms = precomputed_move->move_back_ms;
    move_out_noise_ms = precomputed_move->move_out_noise_ms;
    move_back_noise_ms = precomputed_move->move_back_noise_ms;
    moves_proven = precomputed_move->proven;
  } else {
    const PricedTime out_move = moves.ms(baked, plan, quote);
    if (!out_move.ok) {
      out.total = out_move;
      return out;
    }
    const PricedTime back = moves.ms(plan, baked, quote);
    if (!back.ok) {
      out.total = back;
      return out;
    }
    move_out_ms = out_move.ms;
    move_back_ms = back.ms;
    move_out_noise_ms = out_move.noise_ms;
    move_back_noise_ms = back.noise_ms;
    moves_proven = out_move.proven && back.proven;
  }

  PassList local_passes;
  std::vector<PassShape>& passes_vec = pass_buf ? *pass_buf : local_passes.passes;
  split_passes_into(key, plan, rules, passes_vec, session_kv);
  if (passes_vec.empty()) {
    out.total.missing =
        key.kind == BatchKind::fused_decode
            ? "unmeasured scope: split_passes refuses fused_decode candidate with rows_per_pass < R"
            : "unmeasured scope: split_passes refuses this unit (check width and rules)";
    return out;
  }
  const PricedTime passes_time =
      pricer.passes_time(plan, passes_vec, collect_bounds ? &out.bounds : nullptr, quote, scratch,
                         precomputed_inputs, precomputed_pkey);
  if (!passes_time.ok) {
    out.total = passes_time;
    return out;
  }
  double ind_ms = 0.0;
  std::string ind_missing;
  if (!price_independent_transfers(quote, passes_vec, key.kind, pricer.time_source(), /*include_decode=*/false,
                                   &ind_ms, &ind_missing)) {
    out.total.ok = false;
    out.total.ms = 0.0;
    out.total.proven = false;
    out.total.missing = ind_missing;
    return out;
  }
  out.move_out_ms = move_out_ms;
  out.pass_ms = passes_time.ms + ind_ms;
  out.move_back_ms = move_back_ms;
  out.move_out_noise_ms = move_out_noise_ms;
  out.pass_noise_ms = passes_time.noise_ms;
  out.move_back_noise_ms = move_back_noise_ms;
  out.total.ok = true;
  out.total.ms = move_out_ms + out.pass_ms + move_back_ms;
  out.total.noise_ms = move_out_noise_ms + passes_time.noise_ms + move_back_noise_ms;
  out.total.proven = moves_proven && passes_time.proven;
  return out;
}

PricedTime price(const BakedState& baked, const OffloadPlan& plan, int context_pos, int rows,
                const PassPricer& pricer, const MoveCost& moves, const PassRules& rules) {
  const SessionKv kv[] = {{0, context_pos}};
  return price_detailed(baked, plan, make_single_key(rows), {kv}, pricer, moves, rules, false).total;
}

PricedTime price_fused(const BakedState& baked, const OffloadPlan& plan,
                       std::span<const RequestShape> requests, SessionKvState session_kv, const PassPricer& pricer,
                       const MoveCost& moves, const PassRules& rules) {
  if (requests.empty()) {
    PricedTime out;
    out.missing = "unmeasured scope: fused unit needs at least one request";
    return out;
  }
  for (const auto& req : requests) {
    if (req.rows <= 0 || session_kv.get(req.session).filled < 0) {
      PricedTime out;
      out.missing = "unmeasured scope: fused request needs positive rows and non-negative context";
      return out;
    }
  }
  const WorkKey key = make_work_key(BatchKind::fused_decode, requests);
  return price_detailed(baked, plan, key, session_kv, pricer, moves, rules, false).total;
}

bool price_independent_transfers(const PlanTrafficOverlay* quote, std::span<const PassShape> passes, BatchKind kind,
                                 const TimeSource& time, bool include_decode, double* extra_ms,
                                 std::string* missing, bool* contradicted) {
  if (extra_ms) *extra_ms = 0.0;
  if (contradicted) *contradicted = false;
  if (!quote || quote->independent_transfers.empty()) return true;

  using Phase = MemoryNeeded::CandidateQuote::Phase;
  using BytesPer = MemoryNeeded::CandidateQuote::BytesPer;
  using CountedBy = MemoryNeeded::CandidateQuote::BytesCountedBy;
  using Device = interfaces::WorkStage::Device;

  double total_ms = 0.0;
  for (const auto& t : quote->independent_transfers) {
    if (!t.applies || t.bytes == 0) continue;
    if (t.phase == Phase::prefill) {
      if (kind != BatchKind::single) continue;
    } else {
      if (kind != BatchKind::fused_decode && !include_decode) continue;
    }
    const Device dev = (t.kind == IndependentTransferTerm::Kind::disk_read) ? Device::disk : Device::pcie_h2d;
    if (dev == Device::pcie_h2d && !t.host_memory_class) {
      if (missing) *missing = "unmeasured scope: " + t.name + " has unknown PCIe lane (host memory class)";
      return false;
    }
    if (t.counted_by == CountedBy::estimate) {
      if (missing) *missing = "unmeasured scope: " + t.name + " is estimate-labeled";
      return false;
    }
    const HostMemoryClass mc = dev == Device::disk ? HostMemoryClass::pinned : *t.host_memory_class;
    auto eval_bytes = [&](double b) -> bool {
      const TransferBound tb = time.transfer_ms(dev, mc, b, /*collect_basis=*/false);
      if (!tb.ok) {
        if (contradicted && tb.contradicted) *contradicted = true;
        if (missing) {
          const char* lane = (dev == Device::disk)
                                 ? "disk"
                                 : (mc == HostMemoryClass::pageable ? "pcie_h2d(pageable)" : "pcie_h2d(pinned)");
          *missing = tb.contradicted
                         ? ("unmeasured scope: " + t.name + " speed series contradiction (lane=" + lane +
                            ", bytes=" + std::to_string(b) + ")")
                         : ("unmeasured scope: " + t.name + " lacks measured transfer speed (lane=" + lane +
                            ", scope=" + t.scope + ", bytes=" + std::to_string(b) + ")");
        }
        return false;
      }
      total_ms += tb.ms;
      return true;
    };
    const bool use_pass_geometry =
        !passes.empty() && ((t.phase == Phase::prefill && kind == BatchKind::single) ||
                            (t.phase == Phase::decode && kind == BatchKind::fused_decode));
    const bool scale_by_rows = (t.unit == BytesPer::row || t.unit == BytesPer::token);
    if (use_pass_geometry) {
      for (const PassShape& p : passes) {
        const double b = double(t.bytes) * (scale_by_rows ? double(std::max(1, p.rows)) : 1.0);
        if (!eval_bytes(b)) return false;
      }
    } else {
      const double b = double(t.bytes);
      if (!eval_bytes(b)) return false;
    }
  }
  if (extra_ms) *extra_ms = total_ms;
  return true;
}

}  // namespace flyx::plan
