// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a manifest's steps compute and read, for the rates to price.
#include <algorithm>
#include <cmath>
#include <numeric>

#include "core/plan/hardware_speeds.h"
#include "core/plan/manifest_objects.h"

namespace flyx::plan {

StepWorkEstimate estimate_manifest_step_work(const interfaces::ResourceManifest& manifest, int step_index,
                                             int64_t ctx_pos) {
  StepWorkEstimate out;
  if (step_index < 0 || size_t(step_index) >= manifest.steps.size()) return out;
  const auto& st = manifest.steps[size_t(step_index)];
  const int rows = std::max(st.rows, 1);

  // Derived strictly from the manifest's declared ResourceObjects (works for EVERY model family).  Every
  // weight and K/V byte below comes from one use, so the per-use split is exact (use_read_bytes).
  uint64_t dense_bytes = 0;
  uint64_t expert_bytes = 0;
  uint64_t expert_in_place_bytes = 0;
  uint64_t kv_bytes = 0;
  uint64_t row_bytes = 0;
  const bool experts_in_place = rows <= FLYX_MAX_ROWS;  // which expert bytes weight_read_bytes counts, below
  out.use_read_bytes.assign(st.uses.size(), 0.0);
  for (size_t i = 0; i < st.uses.size(); ++i) {
    const auto& u = st.uses[i];
    if (u.object < 0 || size_t(u.object) >= manifest.objects.size()) continue;
    const auto& obj = manifest.objects[size_t(u.object)];
    const uint64_t in_place_or_bytes = u.read_in_place_bytes > 0 ? u.read_in_place_bytes : u.bytes;
    switch (obj.kind) {
      case interfaces::ObjectKind::dense_weights:
      case interfaces::ObjectKind::embed_weights:
        dense_bytes += u.bytes;
        out.use_read_bytes[i] = double(u.bytes);
        break;
      case interfaces::ObjectKind::head_weights:  // a drafter's pick: the rows it scores (read in place)
      case interfaces::ObjectKind::drafter_weights:
        dense_bytes += in_place_or_bytes;
        out.use_read_bytes[i] = double(in_place_or_bytes);
        break;
      case interfaces::ObjectKind::expert_group:
        expert_bytes += u.bytes;
        expert_in_place_bytes += in_place_or_bytes;
        out.use_read_bytes[i] = double(experts_in_place ? in_place_or_bytes : u.bytes);
        break;
      case interfaces::ObjectKind::kv_exact:
        kv_bytes += in_place_or_bytes;
        out.use_read_bytes[i] = double(in_place_or_bytes);
        break;
      case interfaces::ObjectKind::kv_draft:
        kv_bytes += u.bytes;
        out.use_read_bytes[i] = double(u.bytes);
        break;
      case interfaces::ObjectKind::row_result:
      case interfaces::ObjectKind::feature_tap:
        row_bytes += u.bytes;
        break;
      default:
        break;
    }
  }

  // Convert weight bytes to approximate parameter count (assuming ~0.6–1.0 B/param quantized average)
  // so roofline compute scales accurately with rows x weight size.
  const double active_weight_bytes =
      double(dense_bytes) + (experts_in_place ? double(expert_in_place_bytes) : double(expert_bytes));
  out.weight_read_bytes = active_weight_bytes;
  // A drafter's first draft step's read of the K/V it keeps in the sequence (an MTP layer's own).
  out.kv_read_bytes = double(kv_bytes + st.draft_step_kv_bytes);
  out.act_bytes = double(row_bytes);

  if (st.kind == interfaces::StepKind::embed) {
    out.compute_flops = double(rows) * 4096.0;  // table gather is bandwidth-bound
    out.launch_count = 1;
  } else if (st.kind == interfaces::StepKind::head) {
    // Head runs on 1 row in prefill, `rows` in decode; ~2 FLOPs per weight element.
    const double head_rows = step_prices_as_prefill(st, rows) ? 1.0 : double(rows);
    out.compute_flops = 2.0 * head_rows * (double(dense_bytes) * 1.25);
    out.launch_count = 2;
  } else {
    // Synthetic-manifest fallback (real models inject ExactStepWorkModel via PlanRequest::estimate_step_work):
    // scale KV attention FLOPs with effective context length when ctx_pos is provided.
    const double dense_params = double(dense_bytes) * 1.25;
    const double moe_eff_params = double(expert_bytes) * 1.6 * (rows > FLYX_MAX_ROWS ? 0.08 : 0.0625);
    const double gemm_flops = 2.0 * double(rows) * (dense_params + moe_eff_params);
    const double eff_ctx =
        step_prices_as_prefill(st, rows) ? (double(std::max<int64_t>(ctx_pos, 0)) + 0.5 * double(rows))
                                         : double(std::max<int64_t>(ctx_pos, 1));
    const double kv_scale = (kv_bytes > 0) ? double(kv_bytes) : (eff_ctx * 512.0);
    const double attn_flops = (kv_bytes > 0 || ctx_pos > 0) ? (2.0 * double(rows) * kv_scale * 0.5) : 0.0;
    out.compute_flops = gemm_flops + attn_flops;
    out.attn_flops = attn_flops;
    out.launch_count = (expert_bytes > 0) ? 8 : 5;
  }
  return out;
}

namespace {

bool is_kv_read_kind(interfaces::ObjectKind k) {
  return k == interfaces::ObjectKind::kv_exact || k == interfaces::ObjectKind::kv_draft;
}

// Appends step s's in-place credits (PrefillStepSpeeds::hbm_credits) and closes its range.  The link bytes follow the
// walk's Keep::host_read rule (resource_walk.cpp): a step's uses of one piece (object, slice) are one read of the sum
// of their read_in_place_bytes, else of the hull of their non-empty read ranges.  A piece's credit is what the estimate
// counted for those uses (use_read_bytes), at most its link bytes: the bytes both prices would read, once each.
bool append_step_hbm_credits(const interfaces::ResourceManifest& m, const interfaces::ResourceStep& st,
                             const StepWorkEstimate& w, size_t s, std::vector<size_t>* order, PrefillStepSpeeds* out,
                             std::string* err) {
  auto refuse = [&](const std::string& why) {
    if (err) *err = "build_step_speeds_from_hardware: step " + std::to_string(s) + " (" + st.name + "): " + why;
    return false;
  };
  auto kind_of = [&](const interfaces::StepUse& u, interfaces::ObjectKind* k) {
    if (u.object < 0 || size_t(u.object) >= m.objects.size()) return false;
    *k = m.objects[size_t(u.object)].kind;
    return true;
  };
  auto close = [&] {
    out->hbm_credit_begin.push_back(uint32_t(out->hbm_credits.size()));
    return true;
  };
  if (w.use_read_bytes.empty()) {
    for (const auto& u : st.uses) {
      interfaces::ObjectKind k;
      if (kind_of(u, &k) && (is_weight_object_kind(k) || is_kv_read_kind(k))) {
        ++out->hbm_unattributed_steps;
        break;
      }
    }
    return close();
  }
  if (w.use_read_bytes.size() != st.uses.size()) {
    return refuse("use_read_bytes has " + std::to_string(w.use_read_bytes.size()) + " entries for " +
                  std::to_string(st.uses.size()) + " uses");
  }
  double weight_sum = 0.0;
  double kv_sum = 0.0;
  for (size_t i = 0; i < st.uses.size(); ++i) {
    const double b = w.use_read_bytes[i];
    if (!std::isfinite(b) || b < 0.0) return refuse("a use_read_bytes entry is negative or not finite");
    if (b == 0.0) continue;
    interfaces::ObjectKind k;
    if (kind_of(st.uses[i], &k) && is_weight_object_kind(k)) {
      weight_sum += b;
    } else if (kind_of(st.uses[i], &k) && is_kv_read_kind(k)) {
      kv_sum += b;
    } else {
      return refuse("use_read_bytes credits a use that reads neither weights nor K/V");
    }
  }
  auto within = [](double part, double total) {
    const double t = std::max(0.0, total);
    return part <= t + 1e-9 * std::max(1.0, t);
  };
  if (!within(weight_sum, w.weight_read_bytes)) return refuse("use_read_bytes states more than weight_read_bytes");
  if (!within(kv_sum, w.kv_read_bytes)) return refuse("use_read_bytes states more than kv_read_bytes");

  order->clear();
  for (size_t i = 0; i < st.uses.size(); ++i) {
    interfaces::ObjectKind k;
    if (kind_of(st.uses[i], &k)) order->push_back(i);
  }
  const auto earlier = [&](size_t a, size_t b) {
    const auto& x = st.uses[a];
    const auto& y = st.uses[b];
    if (x.object != y.object) return x.object < y.object;
    if (x.slice != y.slice) return x.slice < y.slice;
    return a < b;
  };
  // A layer lists its dense weights and often hundreds of expert groups in order, before its state and rows.
  const auto tail = std::is_sorted_until(order->begin(), order->end(), earlier);
  if (tail - order->begin() < order->end() - tail) {
    std::sort(order->begin(), order->end(), earlier);
  } else if (tail != order->end()) {
    std::sort(tail, order->end(), earlier);
    std::inplace_merge(order->begin(), tail, order->end(), earlier);
  }
  for (size_t j = 0; j < order->size();) {
    const int object = st.uses[(*order)[j]].object;
    PrefillStepSpeeds::HbmCredit c;
    c.object = object;
    c.kv = is_kv_read_kind(m.objects[size_t(object)].kind);
    while (j < order->size() && st.uses[(*order)[j]].object == object) {
      const int slice = st.uses[(*order)[j]].slice;
      uint64_t in_place = 0, lo = 0, hi = 0;
      bool ranged = false;
      double counted = 0.0;
      for (; j < order->size() && st.uses[(*order)[j]].object == object && st.uses[(*order)[j]].slice == slice; ++j) {
        const size_t i = (*order)[j];
        const auto& u = st.uses[i];
        in_place += u.read_in_place_bytes;
        if (u.bytes > 0) {
          lo = ranged ? std::min(lo, u.offset) : u.offset;
          hi = ranged ? std::max(hi, u.offset + u.bytes) : u.offset + u.bytes;
          ranged = true;
        }
        counted += w.use_read_bytes[i];
      }
      const uint64_t link = in_place ? in_place : hi - lo;
      c.mapped_bytes += link;
      c.credit_bytes += std::min(counted, double(link));
    }
    if (c.mapped_bytes > 0) out->hbm_credits.push_back(c);
  }
  return close();
}

}  // namespace

bool build_step_speeds_from_hardware(const interfaces::ResourceManifest& manifest, const HardwareSpeeds& speeds,
                                     const StepWorkEstimateFn& work_fn, PrefillStepSpeeds* out, std::string* err) {
  if (!out) {
    if (err) *err = "build_step_speeds_from_hardware: null output";
    return false;
  }
  *out = {};
  if (!speeds.valid()) {
    if (err) *err = "build_step_speeds_from_hardware: HardwareSpeeds has unmeasured rates";
    return false;
  }
  if (manifest.steps.empty()) {
    if (err) *err = "build_step_speeds_from_hardware: manifest has no steps";
    return false;
  }

  out->pcie_h2d_bytes_per_ms = speeds.pcie_h2d_bytes_per_ms;
  out->pcie_d2h_bytes_per_ms =
      (speeds.pcie_d2h_bytes_per_ms > 0.0) ? speeds.pcie_d2h_bytes_per_ms : speeds.pcie_h2d_bytes_per_ms;
  out->stage_bytes_per_ms =
      (speeds.stage_bytes_per_ms > 0.0) ? speeds.stage_bytes_per_ms : speeds.pcie_h2d_bytes_per_ms;
  out->decode_pageable_copy_bytes_per_ms =
      (speeds.decode_copy_bytes_per_ms > 0.0) ? speeds.decode_copy_bytes_per_ms : out->stage_bytes_per_ms;
  out->host_ddr_bytes_per_ms = speeds.effective_host_ddr_bytes_per_ms();
  out->host_read_bytes_per_ms = speeds.mapped_read_bytes_per_ms();  // price_host_read_ms's rate (H2D when unmeasured)
  out->host_pin_alloc_bytes_per_ms = speeds.host_pin_alloc_bytes_per_ms;
  out->vmm = speeds.vmm;
  out->step_compute_ms.resize(manifest.steps.size(), 0.0);
  out->pass_expert_read_bytes_per_ms.resize(manifest.steps.size(), 0.0);

  // A manifest that states no position: chunk starts from the visit-0 rows (relative to the request, one per chunk).
  std::vector<int> chunk_rows;
  for (const auto& st : manifest.steps) {
    if (st.chunk >= 0 && size_t(st.chunk) >= chunk_rows.size()) chunk_rows.resize(size_t(st.chunk) + 1, 0);
  }
  std::vector<int> seen_slice_max(chunk_rows.size(), -1);
  for (const auto& st : manifest.steps) {
    if (st.kind == interfaces::StepKind::layer && st.visit == 0 && st.chunk >= 0 &&
        st.slice > seen_slice_max[size_t(st.chunk)]) {
      seen_slice_max[size_t(st.chunk)] = st.slice;
      chunk_rows[size_t(st.chunk)] += std::max(st.rows, 0);
    }
  }
  std::vector<int64_t> chunk_base(chunk_rows.size(), 0);
  for (size_t c = 1; c < chunk_rows.size(); ++c) chunk_base[c] = chunk_base[c - 1] + chunk_rows[c - 1];

  out->step_parts.reserve(manifest.steps.size());
  out->hbm_credit_begin.reserve(manifest.steps.size() + 1);
  out->hbm_credit_begin.push_back(0);
  std::vector<size_t> order;  // a step's uses by piece (object, slice), then position
  for (size_t s = 0; s < manifest.steps.size(); ++s) {
    const auto& st = manifest.steps[s];
    const int r = std::max(st.rows, 1);
    const int64_t ctx_pos = step_pricing_position(
        st, (st.chunk >= 0 && size_t(st.chunk) < chunk_base.size()) ? chunk_base[size_t(st.chunk)] : 0);
    const StepWorkEstimate w = work_fn ? work_fn(int(s), r, ctx_pos)
                                       : estimate_manifest_step_work(manifest, int(s), ctx_pos);
    out->step_parts.push_back(speeds.step_compute_parts(w, r));
    out->step_compute_ms[s] = out->step_parts.back().priced_ms;  // == price_step_compute_ms(w, r)
    out->pass_expert_read_bytes_per_ms[s] = speeds.pass_expert_read_bytes_per_ms(st);
    if (!append_step_hbm_credits(manifest, st, w, s, &order, out, err)) return false;
  }
  return true;
}

}  // namespace flyx::plan
