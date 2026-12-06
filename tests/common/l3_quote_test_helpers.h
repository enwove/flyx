// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared L2 -> L3 test helpers (2D offload restack): issue real L2 IssuedQuotes
// from authoritative MemoryTable bills and rank them with a measurement-only
// SpeedTable. Production builds LayerWork from interfaces::Model::layer_work;
// tests build it from models::build_layer_work with input-derived dims.
#pragma once

#include <cmath>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/memory_table.h"
#include "core/plan/rank_candidates.h"
#include "core/plan/series_bound.h"
#include "models/layer_work.h"

namespace flyx::test {

// Test LayerWork source: dense GQA where the candidate streams nothing,
// single-group MoE where it does, with dims derived from the input so the
// hook's structural checks pass. Kernels are stamped from stage ids so fake
// SpeedTable samples can match them exactly.
inline plan::MemoryTable::LayerWorkSource l3_test_work_source() {
  return [](const interfaces::LayerWorkInput& in) -> std::optional<interfaces::LayerWork> {
    interfaces::LayerDims dims;
    dims.hidden = 512;
    dims.n_heads = 8;
    dims.n_kv = 2;
    dims.head_dim = 64;
    int width = 0;
    int top_k = 1;
    if (in.expert_rows != nullptr && in.layer_index >= 0 &&
        size_t(in.layer_index) < in.expert_rows->rows_per_expert.size()) {
      width = int(in.expert_rows->rows_per_expert[size_t(in.layer_index)].size());
      if (width > 0 && in.shape.rows > 0 &&
          !in.expert_rows->rows_per_expert[size_t(in.layer_index)].empty()) {
        const double per = in.expert_rows->rows_per_expert[size_t(in.layer_index)][0];
        top_k = std::max(1, int(std::llround(per * double(width) / double(in.shape.rows))));
      }
    }
    if (width > 0) {
      dims.inter = 0;
      dims.n_experts = width;
      dims.top_k = std::min(top_k, width);
      dims.expert_inter = 256;
    } else {
      dims.inter = 1024;
    }
    interfaces::LayerWork lw = models::build_layer_work(in, dims);
    if (!lw.valid) return std::nullopt;
    for (auto& st : lw.stages) {
      if (st.kernel.empty()) st.kernel = st.stage_id;
    }
    return lw;
  };
}

// SpeedTable with no measured rates or samples: every priced stage refuses
// with its unmeasured scope named; the refusal ladder (never a fallback) is
// what these tests assert.
inline plan::SpeedTable l3_empty_speed(uint64_t version = 1) {
  plan::SpeedTable s;
  s.version = version;
  return s;
}

// Stay placement for a bill: the current placement equals the quoted one, so
// no switch edge is priced.
inline plan::Placement l3_stay_placement_for(const plan::MemoryNeeded::CandidateQuote& c) {
  plan::Placement p;
  p.gpu_layers = c.gpu_layers;
  p.gpu_experts_per_layer = c.gpu_experts_per_layer;
  p.rows_per_pass = c.rows_per_pass;
  p.order = c.order;
  p.cold_path = c.cold_path;
  p.gpu_kv_positions = c.device_positions;
  p.cpu_attention_positions = c.hosted_copies;
  p.device_positions = c.device_positions;
  p.hosted_copies = c.hosted_copies;
  p.kv_full_precision_rows = c.kv_full_precision_rows;
  return p;
}

// Stay geometry for a bill: prompts/decodes the given spans with a stipulated
// measured decode yield, priced against the bill's own placement.
inline plan::MemoryTable::RankQuoteGeometry l3_stay_geo(const plan::MemoryNeeded::CandidateQuote& c, int prompt_rows,
                                                        int reused, int decode_tokens, int decode_rows,
                                                        double tokens_per_round) {
  plan::MemoryTable::RankQuoteGeometry geo;
  geo.prompt_rows = prompt_rows;
  geo.reused_prefix = reused;
  geo.remaining_decode_tokens = decode_tokens;
  geo.decode_rows = decode_rows;
  geo.tokens_per_round = tokens_per_round;
  geo.cpu_threads = 1;
  geo.current_placement = l3_stay_placement_for(c);
  return geo;
}

// Per-stage fake compute samples for one issued L3 quote: every GPU/CPU stage
// of every prefill pass and decode interval gets an exact one-point series
// sample at ms_for(rows) (Fix 5: the flat single-stage store is gone; one
// exact point is a one-point MeasurementSeries in the ONE canonical store).
// Zero-work stages carry no point: stage_schedule prices them at zero.
// Transfer stages are left unmeasured on purpose.
inline void l3_add_fake_compute_samples(plan::SpeedTable& speed, const plan::CandidateQuote& q,
                                        const std::function<double(int)>& ms_for, int cpu_threads = 1) {
  const std::string pre_key = plan::make_placement_id(q.prefill.placement);
  const std::string dec_key = plan::make_placement_id(q.decode.placement);
  auto add_for = [&](const std::vector<interfaces::LayerWork>& layers, const std::string& pkey,
                     plan::WorkPhase phase, int ctx_lo, int ctx_hi, int rows) {
    (void)ctx_hi;
    for (const auto& lw : layers) {
      for (const auto& st : lw.stages) {
        if (st.device != interfaces::WorkStage::Device::gpu &&
            st.device != interfaces::WorkStage::Device::cpu)
          continue;
        if (st.kernel.empty()) continue;
        const double work = plan::stage_work(st);
        if (!(work > 0)) continue;
        plan::MeasurementSeries ms;
        ms.varies = plan::MeasurementSeries::Varies::rows;
        ms.phase = phase;
        ms.precision = st.precision;
        ms.placement_id = pkey;
        ms.device = st.device;
        ms.kernel = st.kernel;
        ms.timing_boundary = st.stage_id;
        ms.layer_index = lw.layer_index;
        ms.cpu_threads = cpu_threads;
        ms.dims = st.dims;
        ms.fixed_context_pos = ctx_lo;
        plan::MeasurementSeries::Point pt;
        pt.rows = rows;
        pt.context_pos = ctx_lo;
        pt.work = work;
        pt.min_ms = ms_for(rows);
        pt.max_ms = pt.min_ms;
        pt.sample_count = 4;
        ms.points.push_back(pt);
        std::string diag;
        plan::insert_measurement_series(speed, ms, &diag);
      }
    }
  };
  for (const auto& pass : q.prefill.passes)
    add_for(pass.layers, pre_key, plan::WorkPhase::prefill, pass.context_pos, pass.context_pos + pass.rows,
            pass.rows);
  for (const auto& iv : q.decode.decode_intervals)
    add_for(iv.layers, dec_key, plan::WorkPhase::decode, iv.context_begin, iv.context_end, iv.decode_rows);
}

// SpeedTable with measured fixed costs but no transfer rates or stage samples:
// compute stages still need their own samples; transfer stages always refuse.
inline plan::SpeedTable l3_speed_with_fixed_costs(uint64_t version = 1) {
  plan::SpeedTable s;
  s.version = version;
  s.copy_start_ms = {0.005, plan::TimeCountedBy::measurement, 4, "copy_start", false};
  s.sync_ms = {0.005, plan::TimeCountedBy::measurement, 4, "sync", false};
  s.graph_capture_ms = {0.5, plan::TimeCountedBy::measurement, 4, "graph_capture", false};
  return s;
}

// SpeedTable with measured fixed costs and measured transfer rates (a
// stipulated measurement for positive ranking tests), but no stage samples:
// compute stages still need their own samples.
inline plan::SpeedTable l3_speed_with_rates(uint64_t version = 1) {
  plan::SpeedTable s = l3_speed_with_fixed_costs(version);
  // Fix 5: transfer points live in the ONE canonical series store (no
  // PcieRates). One 1 MB point per PCIe lane at 1.6e7 bytes/ms (measured, 4
  // samples).
  for (const auto dev : {interfaces::WorkStage::Device::pcie_h2d, interfaces::WorkStage::Device::pcie_d2h}) {
    for (const auto mem : {plan::HostMemoryClass::pinned, plan::HostMemoryClass::pageable}) {
      plan::MeasurementSeries lane;
      lane.varies = plan::MeasurementSeries::Varies::bytes;
      lane.device = dev;
      lane.host_memory_class = mem;
      plan::MeasurementSeries::Point pt;
      pt.bytes = 1.0 * (1 << 20);
      pt.work = pt.bytes;
      pt.min_ms = pt.bytes / 1.6e7;
      pt.max_ms = pt.min_ms;
      pt.sample_count = 4;
      lane.points.push_back(pt);
      std::string diag;
      plan::insert_measurement_series(s, lane, &diag);
    }
  }
  s.disk_read_bytes_per_ms = {3e6, plan::TimeCountedBy::measurement, 4, "disk", false};
  s.shared_ram_bytes_per_ms = {3e7, plan::TimeCountedBy::measurement, 4, "ram", false};
  return s;
}

}  // namespace flyx::test
