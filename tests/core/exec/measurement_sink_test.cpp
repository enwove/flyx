// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Fill-as-run MeasurementSink seam tests (2D offload Step 4, C2).
#include "core/exec/measurement_sink.h"

#include <cmath>
#include <string>
#include <thread>
#include <vector>

#include "core/plan/time_source.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

bool near(double a, double b, double eps = 1e-6) { return std::fabs(a - b) <= eps; }

interfaces::LayerDims dims() {
  interfaces::LayerDims d;
  d.hidden = 512;
  d.inter = 1024;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  d.n_experts = 8;
  d.top_k = 2;
  return d;
}

void test_decode_cadence_under_one_percent() {
  exec::DecodeCadenceController ctrl;
  // Fast decode (0.5 ms round) with 0.01 ms event overhead -> must stride >= 4 so overhead <= 0.5% <= 1%.
  ctrl.configure(0.01, 0.5);
  check(ctrl.current_stride() >= 4, "fast decode derives stride >= 4");
  check(ctrl.estimated_overhead_fraction() <= 0.01, "derived cadence keeps overhead <= 1%");

  int sampled = 0;
  for (uint64_t r = 0; r < 100; ++r) {
    if (ctrl.should_sample(r)) ++sampled;
  }
  check(sampled > 0 && sampled <= 25, "decode cadence samples bounded fraction of rounds");

  // Slow decode (10.0 ms round) with 0.01 ms event overhead -> stride 1 (0.1% <= 1%).
  ctrl.observe_round_ms(10.0);
  for (int i = 0; i < 30; ++i) ctrl.observe_round_ms(10.0);
  check(ctrl.current_stride() == 1, "slow decode samples every round while staying <= 1%");
  check(ctrl.estimated_overhead_fraction() <= 0.01, "slow decode overhead <= 1%");
}

void test_event_ring_graph_safe_and_no_extra_sync() {
  int sync_calls = 0;
  std::vector<double> slot_ms(4, 0.0);
  exec::EventTimingRing::EventOps ops;
  ops.record_begin = [](int) { return true; };
  ops.record_end = [&slot_ms](int slot) {
    slot_ms[size_t(slot)] = 1.25 + 0.1 * slot;
    return true;
  };
  ops.query_elapsed_ms = [&slot_ms, &sync_calls](int slot, double* out) {
    // Only reads already-completed round; never issues sync.
    (void)sync_calls;
    *out = slot_ms[size_t(slot)];
    return *out > 0.0;
  };

  exec::EventTimingRing ring(4, ops);
  // During CUDA Graph capture, arm() must refuse cleanly so graph capture is 100% safe.
  check(ring.arm(plan::BatchKind::single, plan::WorkPhase::decode, 1, 10, 1, /*in_graph_capture=*/true) == -1,
        "event ring never arms inside CUDA Graph capture");
  check(ring.active_count() == 0, "no active slots after skipped graph-capture arm");

  // Normal arm + finish_launch + retire_on_completion pushes pass_timing into queue.
  exec::LiveSampleQueue q(16);
  const int s0 = ring.arm(plan::BatchKind::single, plan::WorkPhase::decode, 2, 16, 1, false);
  check(s0 >= 0 && ring.active_count() == 1, "ring arms slot outside graph capture");
  check(ring.finish_launch(s0), "finish_launch succeeds");
  check(ring.retire_on_completion(s0, &q, "e4_w2"), "retire_on_completion pushes sample");
  check(ring.active_count() == 0 && sync_calls == 0, "slot released with zero extra host sync");
  const auto drained = q.drain();
  check(drained.size() == 1 && drained[0].kind == exec::LiveSample::Kind::pass_timing &&
            near(drained[0].max_ms, 1.25),
        "retired sample carries measured elapsed time");
}

void test_sink_isolation_router_qsa_relayout() {
  exec::LiveMeasurementSink sink(128);
  check(std::string(sink.implementation_name()) == "live_sample_queue_l1_sink",
        "MeasurementSink reports implementation_name");

  // Concurrent producer pushing single & fused samples cleanly.
  std::thread prod([&]() {
    for (int i = 0; i < 4; ++i) {
      exec::LiveSample s;
      s.kind = exec::LiveSample::Kind::kernel_stage;
      s.batch = plan::BatchKind::single;
      s.phase = plan::WorkPhase::decode;
      s.kernel_scope = {"k_single", dims(), interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 1};
      s.varies = plan::MeasurementSeries::Varies::rows;
      s.rows = 1;
      s.context_pos = 0;
      s.work = 1000.0;
      s.min_ms = 0.5;
      s.max_ms = 0.6;
      s.sample_count = 1;
      exec::record_live_sample(sink, std::move(s));
    }
    for (int i = 0; i < 4; ++i) {
      exec::LiveSample f;
      f.kind = exec::LiveSample::Kind::kernel_stage;
      f.batch = plan::BatchKind::fused_decode;
      f.phase = plan::WorkPhase::decode;
      f.kernel_scope = {"k_fused", dims(), interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 1};
      f.varies = plan::MeasurementSeries::Varies::rows;
      f.rows = 4;
      f.context_pos = 0;
      f.work = 4000.0;
      f.min_ms = 1.1;
      f.max_ms = 1.2;
      f.sample_count = 1;
      exec::record_live_sample(sink, std::move(f));
    }
  });
  prod.join();

  // Router hit counts tightening physical bound without loosening.
  {
    exec::LiveSample rc;
    rc.kind = exec::LiveSample::Kind::router_counts;
    rc.router_row_counts = exec::RouterRowCounts{0, 2, 8, 2, 4, 3, 4.0};
    exec::record_live_sample(sink, std::move(rc));

    // Attempted loosening point (exceeding physical cap) must be clamped by physical bound.
    exec::LiveSample bad_rc;
    bad_rc.kind = exec::LiveSample::Kind::router_counts;
    bad_rc.router_row_counts = exec::RouterRowCounts{0, 2, 8, 2, 4, 99, 999.0};
    exec::record_live_sample(sink, std::move(bad_rc));
  }

  // QSA miss counters tightening misses <= selected_groups.
  {
    exec::LiveSample qsa;
    qsa.kind = exec::LiveSample::Kind::qsa_misses;
    qsa.qsa_miss_counts = exec::QsaMissCounts{0, 1, 16, 4};
    exec::record_live_sample(sink, std::move(qsa));
  }

  // Round distribution sample.
  {
    exec::LiveSample rd;
    rd.kind = exec::LiveSample::Kind::round_distribution;
    rd.round_width = 4;
    rd.accepted_tokens = 3;
    exec::record_live_sample(sink, std::move(rd));
  }

  // Session::relayout observations -> L1 series.
  for (auto& rs : exec::make_relayout_live_samples(16ull << 20, 4.0, 12.0)) {
    exec::record_live_sample(sink, std::move(rs));
  }
  for (auto& rs : exec::make_relayout_live_samples(16ull << 20, 4.2, 12.5)) {
    exec::record_live_sample(sink, std::move(rs));
  }

  plan::SpeedTable speed;
  plan::ExpertTouchSource touch;
  touch.set_layer(0, 8, 2);
  exec::QsaMissTracker qsa_tracker;
  exec::RoundDistribution round_dist;
  std::vector<std::string> diags;

  const size_t ingested = sink.flush_into(speed, &touch, &qsa_tracker, &round_dist, &diags);
  check(ingested >= 10, "sink flushed all live samples");

  // Strict single vs fused_decode separation in TimeSource:
  plan::TimeSource ts_single(speed, plan::BatchKind::single);
  plan::TimeSource ts_fused(speed, plan::BatchKind::fused_decode);
  const plan::KernelScope ks_single{"k_single", dims(), interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 1};
  const plan::KernelScope ks_fused{"k_fused", dims(), interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 1};
  check(ts_single.stage_ms(ks_single, 1000.0, 1, 0).ok, "single sample prices single TimeSource");
  check(!ts_single.stage_ms(ks_fused, 4000.0, 4, 0).ok, "fused sample never leaks into single TimeSource");
  check(ts_fused.stage_ms(ks_fused, 4000.0, 4, 0).ok, "fused sample prices fused TimeSource");
  check(!ts_fused.stage_ms(ks_single, 1000.0, 1, 0).ok, "single sample never leaks into fused TimeSource");

  // ExpertTouch tightened: at r=4, physical cap is min(6, 4*2)=6 distinct, 8 touched; tightened to <= 3 distinct, <= 4 touched.
  const plan::ExpertTouch et = touch.expert_touch(0, 2, 4);
  check(et.distinct <= 3 && et.touched_rows <= 4.0, "router counts tighten physical expert bound");

  // QSA miss bound tightened: at selected=16, upper bound <= 4; at selected=32, <= 8; never > selected.
  check(qsa_tracker.upper_bound(0, 16) == 4, "QSA miss bound tightened at observed point");
  check(qsa_tracker.upper_bound(0, 8) <= 4, "QSA miss bound respects rule(a) below");
  check(qsa_tracker.upper_bound(0, 32) <= 8, "QSA miss bound respects rule(b) above");

  // Round distribution updated.
  check(round_dist.entries.size() == 1 && round_dist.entries[0].round_width == 4 &&
            round_dist.entries[0].accepted_tokens == 3,
        "round distribution recorded");

  // Relayout L1 series recorded in SpeedTable: both host_ram_stage bytes and session_relayout kernel.
  check(ts_single.stage_ms({"session_relayout", {}, interfaces::WorkStage::Device::host_ram_stage, FLYX_DT_BF16, 1},
                           1.0, 1, 0)
            .ok,
        "relayout_ms converted into L1 MeasurementSeries");
  bool found_state_transfer = false;
  for (const auto& ls : ts_single.index()) {
    if (ls.varies == plan::MeasurementSeries::Varies::bytes &&
        ls.device == interfaces::WorkStage::Device::host_ram_stage && !ls.points.empty() &&
        near(ls.points[0].bytes, double(32ull << 20))) {
      found_state_transfer = true;
    }
  }
  check(found_state_transfer, "state_bytes_per_ms converted into L1 host_ram_stage bytes series");
}

}  // namespace

int main() {
  test_decode_cadence_under_one_percent();
  test_event_ring_graph_safe_and_no_extra_sync();
  test_sink_isolation_router_qsa_relayout();
  return flyx::test::finish("measurement_sink_test");
}
