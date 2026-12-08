// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::TimeSource (core/plan/time_source.h): thin lookups over the one
// canonical series store. Exact points price at max_ms; between points the
// two-rule bound applies; sample_count < 2 never bounds; unmeasured refuses
// naming the exact scope. single vs fused_decode series never cross-apply.
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "core/plan/time_source.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

bool near(double a, double b, double eps = 1e-9) { return std::fabs(a - b) <= eps; }

interfaces::LayerDims dims() {
  interfaces::LayerDims d;
  d.hidden = 512;
  d.n_heads = 8;
  d.n_kv = 2;
  d.head_dim = 64;
  return d;
}

plan::KernelScope scope() {
  plan::KernelScope s;
  s.kernel = "fake_gemm";
  s.dims = dims();
  s.device = interfaces::WorkStage::Device::gpu;
  s.precision = FLYX_DT_BF16;
  s.cpu_threads = 1;
  return s;
}

plan::MeasurementSeries rows_series(plan::BatchKind batch) {
  plan::MeasurementSeries ms;
  ms.varies = plan::MeasurementSeries::Varies::rows;
  ms.batch = batch;
  ms.precision = FLYX_DT_BF16;
  ms.device = interfaces::WorkStage::Device::gpu;
  ms.kernel = "fake_gemm";
  ms.dims = dims();
  ms.cpu_threads = 1;
  ms.fixed_context_pos = 0;
  plan::MeasurementSeries::Point a, b;
  a.rows = 1;
  a.context_pos = 0;
  a.work = 1000.0;
  a.min_ms = 0.1;
  a.max_ms = 0.1;
  a.sample_count = 4;
  b.rows = 4;
  b.context_pos = 0;
  b.work = 4000.0;
  b.min_ms = 0.3;
  b.max_ms = 0.3;
  b.sample_count = 4;
  ms.points = {a, b};
  return ms;
}

plan::MeasurementSeries bytes_series(plan::BatchKind batch, interfaces::WorkStage::Device dev) {
  plan::MeasurementSeries ms;
  ms.varies = plan::MeasurementSeries::Varies::bytes;
  ms.batch = batch;
  ms.device = dev;
  ms.host_memory_class = plan::HostMemoryClass::pinned;
  plan::MeasurementSeries::Point p;
  p.bytes = 1 << 20;
  p.work = double(1 << 20);
  p.min_ms = 0.05;
  p.max_ms = 0.05;
  p.sample_count = 4;
  ms.points.push_back(p);
  return ms;
}

plan::SpeedTable speed_with(plan::BatchKind batch) {
  plan::SpeedTable s;
  s.version = 1;
  std::string diag;
  check(plan::insert_measurement_series(s, rows_series(batch), &diag), "rows series inserts");
  check(plan::insert_measurement_series(
            s, bytes_series(batch, interfaces::WorkStage::Device::pcie_h2d), &diag),
        "h2d series inserts");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 1 << 20, 0.4, 0.5, 4, &diag),
        "shrink residency point records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::shrink, 4 << 20, 1.2, 1.5, 4, &diag),
        "shrink residency second point records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 1 << 20, 0.6, 0.7, 4, &diag),
        "grow residency point records");
  check(plan::record_residency_point(s, plan::ResidencySeries::Direction::grow, 4 << 20, 1.8, 2.1, 4, &diag),
        "grow residency second point records");;
  return s;
}

void stage_lookups() {
  plan::SpeedTable speed = speed_with(plan::BatchKind::single);
  plan::TimeSource time(speed, plan::BatchKind::single);
  check(time.kind() == plan::BatchKind::single, "time source keeps its kind");
  // Exact point prices at max_ms.
  const plan::StageBound exact = time.stage_ms(scope(), 1000.0, 1, 0);
  check(exact.ok && near(exact.ms, 0.1) && exact.sample_count == 4, "exact point prices at max_ms");
  // Between points: rule (b) ray (0.1 * 2000/1000 = 0.2) beats rule (a) cap (0.3).
  const plan::StageBound bound = time.stage_ms(scope(), 2000.0, 2, 0);
  check(bound.ok && near(bound.ms, 0.2), "between points the tighter two-rule bound applies");
  check(bound.basis.find("rule(b)") != std::string::npos, "basis names the winning rule");
  // Unmeasured kernel names the exact scope.
  plan::KernelScope other = scope();
  other.kernel = "never_measured";
  const plan::StageBound missing = time.stage_ms(other, 1000.0, 1, 0);
  check(!missing.ok && missing.missing.find("never_measured") != std::string::npos,
        "unmeasured kernel refuses naming its scope");
  // Non-positive axis refuses.
  check(!time.stage_ms(scope(), 0.0, 1, 0).ok, "non-positive axis refuses");
  // Wrong fixed coords refuse: the point was measured at context 0.
  check(!time.stage_ms(scope(), 1000.0, 1, 64).ok, "a point never serves another context");
}

void kind_isolation() {
  plan::SpeedTable speed = speed_with(plan::BatchKind::single);
  {
    std::vector<plan::LogicalMeasurementSeries> empty;
    const plan::TransferLookupResult dr = plan::resolve_transfer_work_bound(
        empty, interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned, 1 << 20, nullptr, "", "",
        std::nullopt, "", nullptr);
    check(!dr.found, "empty index refuses");
  }
  plan::TimeSource fused(speed, plan::BatchKind::fused_decode);
  const plan::StageBound fused_missing = fused.stage_ms(scope(), 1000.0, 1, 0);
  check(!fused_missing.ok, "single measurements never price fused batches");
  const plan::TransferBound pcie =
      fused.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned, 1 << 20);
  check(!pcie.ok, "single PCIe measurements never price fused transfers");
  // Fused measurements price fused lookups.
  std::string diag;
  check(plan::insert_measurement_series(speed, rows_series(plan::BatchKind::fused_decode), &diag),
        "fused rows series inserts");
  plan::TimeSource fused2(speed, plan::BatchKind::fused_decode);
  check(fused2.stage_ms(scope(), 1000.0, 1, 0).ok, "fused measurements price fused lookups");
}

void transfer_lookups() {
  plan::SpeedTable speed = speed_with(plan::BatchKind::single);
  plan::TimeSource time(speed, plan::BatchKind::single);
  const plan::TransferBound exact = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d,
                                                          plan::HostMemoryClass::pinned, 1 << 20);
  check(exact.ok && near(exact.ms, 0.05), "exact transfer point prices");
  const plan::TransferBound missing = time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_d2h,
                                                            plan::HostMemoryClass::pinned, 1 << 20);
  check(!missing.ok && missing.missing.find("pcie_d2h") != std::string::npos,
        "unmeasured transfer refuses naming direction and bytes");
  check(!time.pcie_transfer_ms(interfaces::WorkStage::Device::gpu, plan::HostMemoryClass::pinned, 8).ok,
        "non-transfer device refuses");
  const plan::TransferBound zero =
      time.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned, 0);
  check(zero.ok && zero.ms == 0, "zero bytes cost zero");
}

void residency_lookups() {
  plan::SpeedTable speed = speed_with(plan::BatchKind::single);
  plan::TimeSource time(speed, plan::BatchKind::single);
  const plan::TransferBound exact =
      time.residency_change_ms(plan::ResidencySeries::Direction::shrink, 1 << 20);
  check(exact.ok && near(exact.ms, 0.5), "exact residency point prices at max_ms");
  const plan::TransferBound scaled =
      time.residency_change_ms(plan::ResidencySeries::Direction::grow, 2 << 20);
  check(scaled.ok && near(scaled.ms, 1.4), "between points rule (b) applies");
  const plan::TransferBound zero = time.residency_change_ms(plan::ResidencySeries::Direction::shrink, 0);
  check(zero.ok && zero.ms == 0, "zero move bytes cost zero");
  // Single-sample points never bound.
  std::string diag;
  plan::SpeedTable thin;
  check(plan::record_residency_point(thin, plan::ResidencySeries::Direction::shrink, 1 << 20, 0.4, 0.5, 1, &diag),
        "single-sample point records");
  plan::TimeSource thin_time(thin, plan::BatchKind::single);
  check(!thin_time.residency_change_ms(plan::ResidencySeries::Direction::shrink, 1 << 20).ok,
        "a single sample never bounds");
  // No series at all names the direction.
  plan::SpeedTable empty;
  plan::TimeSource empty_time(empty, plan::BatchKind::single);
  const plan::TransferBound missing =
      empty_time.residency_change_ms(plan::ResidencySeries::Direction::grow, 1 << 20);
  check(!missing.ok && missing.missing.find("grow") != std::string::npos,
        "missing residency series refuses naming its direction");
  // Physics validation at record time.
  check(!plan::record_residency_point(thin, plan::ResidencySeries::Direction::shrink, 1 << 20, 0.0, 0.0, 4, &diag),
        "zero-time positive bytes rejected");
  check(!plan::record_residency_point(thin, plan::ResidencySeries::Direction::shrink, -8, 0.1, 0.2, 4, &diag),
        "negative bytes rejected");
  check(!plan::record_residency_point(thin, plan::ResidencySeries::Direction::shrink, 8, 0.1, 0.2, -1, &diag),
        "negative samples rejected");
}

void filters() {
  plan::SpeedTable speed = speed_with(plan::BatchKind::single);
  plan::MeasuredStageSample block;
  block.batch = plan::BatchKind::fused_decode;
  speed.measured_block_ms.push_back(block);
  const auto single_idx = plan::filter_series_for_kind(speed, plan::BatchKind::single);
  const auto fused_idx = plan::filter_series_for_kind(speed, plan::BatchKind::fused_decode);
  check(!single_idx.empty() && fused_idx.empty(), "series filter keeps only the kind");
  check(plan::filter_blocks_for_kind(speed, plan::BatchKind::single).empty() &&
            plan::filter_blocks_for_kind(speed, plan::BatchKind::fused_decode).size() == 1,
        "block filter keeps only the kind");
  check(std::string(plan::TimeSource::implementation_name()) == "two_rule_bound_over_measured_series",
        "the table records which implementation built it");
}

void jump_discontinuity_breaks_monotone_interval() {
  // Exact native probe:
  //   c=0: (work=1, ms=1), (work=3, ms=10) -> rising slope drops rule (b), so at
  //        w = 1.5 c=0 jumps to 10 ms (right-limit at 1+ is 10 ms).
  //   c=1: (work=1, ms=4), (work=3, ms=10) -> rule (b) holds, so at w = 1.5
  //        c=1 prices at 6 ms (< 10 ms!).
  // TimeSource MUST refuse continuous monotone coverage across [0, 1] and split
  // the context interval between c=0 and c=1.
  plan::SpeedTable sp;
  sp.version = 1;
  interfaces::LayerDims d;
  d.hidden = 64;
  std::string diag;

  plan::MeasurementSeries s0;
  s0.varies = plan::MeasurementSeries::Varies::rows;
  s0.precision = FLYX_DT_BF16;
  s0.device = interfaces::WorkStage::Device::gpu;
  s0.kernel = "k_jump";
  s0.dims = d;
  s0.cpu_threads = 1;
  s0.fixed_context_pos = 0;
  s0.points.push_back(plan::MeasurementSeries::Point{1, 0, 0, 1.0, 1.0, 1.0, 4, 0});
  s0.points.push_back(plan::MeasurementSeries::Point{3, 0, 0, 3.0, 10.0, 10.0, 4, 0});
  check(plan::insert_measurement_series(sp, s0, &diag), "c=0 jump series inserts");

  plan::MeasurementSeries s1 = s0;
  s1.fixed_context_pos = 1;
  s1.points.clear();
  s1.points.push_back(plan::MeasurementSeries::Point{1, 1, 1, 1.0, 4.0, 4.0, 4, 0});
  s1.points.push_back(plan::MeasurementSeries::Point{3, 1, 1, 3.0, 10.0, 10.0, 4, 0});
  check(plan::insert_measurement_series(sp, s1, &diag), "c=1 smooth series inserts");

  plan::TimeSource ts(sp, plan::BatchKind::single);
  const plan::KernelScope ks{"k_jump", d, interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 1};
  const auto b0 = ts.stage_ms(ks, 1.5, 2, 0);
  const auto b1 = ts.stage_ms(ks, 1.5, 2, 1);
  check(b0.ok && near(b0.ms, 10.0) && b1.ok && near(b1.ms, 6.0),
        "at w=1.5 c=0 jumps to 10 ms while c=1 prices at 6 ms");
  check(!ts.has_continuous_stage_coverage(ks, 0, 1, 1, 3),
        "jump discontinuity at w=1+ breaks continuous monotone coverage across [0, 1]");
  check(ts.has_continuous_stage_coverage(ks, 0, 0, 1, 3) && ts.has_continuous_stage_coverage(ks, 1, 1, 1, 3),
        "individual contexts c=0 and c=1 remain individually covered");
}

void two_rule_non_extrapolation_regression() {
  plan::SpeedTable sp;
  sp.version = 1;
  interfaces::LayerDims d;
  d.hidden = 64;
  std::string diag;

  plan::MeasurementSeries ks_s;
  ks_s.varies = plan::MeasurementSeries::Varies::rows;
  ks_s.precision = FLYX_DT_BF16;
  ks_s.device = interfaces::WorkStage::Device::gpu;
  ks_s.kernel = "k_bounds";
  ks_s.dims = d;
  ks_s.cpu_threads = 1;
  ks_s.fixed_context_pos = 0;
  ks_s.points.push_back(plan::MeasurementSeries::Point{2, 0, 0, 200.0, 2.0, 2.0, 4, 0});
  ks_s.points.push_back(plan::MeasurementSeries::Point{8, 0, 0, 800.0, 8.0, 8.0, 4, 0});
  check(plan::insert_measurement_series(sp, ks_s, &diag), "non-extrapolation kernel series inserts");

  plan::MeasurementSeries pcie;
  pcie.varies = plan::MeasurementSeries::Varies::bytes;
  pcie.device = interfaces::WorkStage::Device::pcie_h2d;
  pcie.host_memory_class = plan::HostMemoryClass::pinned;
  pcie.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 4096.0, 0.01, 0.01, 4, 4096.0});
  pcie.points.push_back(plan::MeasurementSeries::Point{0, 0, 0, 65536.0, 0.16, 0.16, 4, 65536.0});
  check(plan::insert_measurement_series(sp, pcie, &diag), "non-extrapolation pcie series inserts");

  check(plan::record_residency_point(sp, plan::ResidencySeries::Direction::grow, 1024.0, 1.0, 1.0, 4, &diag),
        "non-extrapolation residency point 1 inserts");
  check(plan::record_residency_point(sp, plan::ResidencySeries::Direction::grow, 8192.0, 8.0, 8.0, 4, &diag),
        "non-extrapolation residency point 2 inserts");

  plan::TimeSource ts(sp, plan::BatchKind::single);
  const plan::KernelScope ks{"k_bounds", d, interfaces::WorkStage::Device::gpu, FLYX_DT_BF16, 1};
  check(!ts.stage_ms(ks, 100.0, 1, 0).ok, "kernel stage_ms strictly refuses work < first_healthy");
  check(ts.stage_ms(ks, 200.0, 2, 0).ok, "kernel stage_ms accepts exact first_healthy");
  check(ts.stage_ms(ks, 400.0, 4, 0).ok, "kernel stage_ms accepts interior point");
  check(ts.stage_ms(ks, 800.0, 8, 0).ok, "kernel stage_ms accepts exact last_healthy");
  check(!ts.stage_ms(ks, 1200.0, 12, 0).ok, "kernel stage_ms strictly refuses work > last_healthy");

  check(!ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned, 1024.0).ok,
        "pcie_transfer_ms strictly refuses bytes < first_healthy");
  check(ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned, 16384.0).ok,
        "pcie_transfer_ms accepts interior bytes");
  check(!ts.pcie_transfer_ms(interfaces::WorkStage::Device::pcie_h2d, plan::HostMemoryClass::pinned, 131072.0).ok,
        "pcie_transfer_ms strictly refuses bytes > last_healthy");

  check(!ts.residency_change_ms(plan::ResidencySeries::Direction::grow, 512.0).ok,
        "residency_change_ms strictly refuses bytes < first_healthy");
  check(ts.residency_change_ms(plan::ResidencySeries::Direction::grow, 4096.0).ok,
        "residency_change_ms accepts interior bytes");
  check(!ts.residency_change_ms(plan::ResidencySeries::Direction::grow, 16384.0).ok,
        "residency_change_ms strictly refuses bytes > last_healthy");
}

void running_attention_needs_positive_measurement() {
  using Varies = plan::MeasurementSeries::Varies;
  interfaces::WorkStage attn;
  attn.stage_id = "attn_gpu";
  attn.kernel = "cuda_attn_gpu_decode";
  attn.device = interfaces::WorkStage::Device::gpu;
  attn.precision = FLYX_DT_F8E4M3;
  plan::MeasurementSeries series;
  series.varies = Varies::context_length;
  series.kernel = attn.kernel;
  series.device = attn.device;
  series.precision = attn.precision;
  series.fixed_rows = 4;
  series.points = {{4, 0, 0, 100, 0.01, 0.02, 3, 0},
                   {4, 64, 64, 1000, 0.06, 0.08, 3, 0}};
  plan::SpeedTable measured;
  check(plan::insert_measurement_series(measured, series, nullptr), "record context-dependent attention");
  const plan::TimeSource time(measured, plan::BatchKind::single);
  const auto running = time.stage_ms(attn, 500, 1, 4, 39, 43);
  check(attn.measurement_rows == 0 && running.ok && running.ms > 0,
        "attention without a row override uses the four-row round and prices above zero");
  check(!time.stage_ms(attn, 500, 1, 0, 39, 43).ok, "a missing round width cannot price a running stage");
  plan::SpeedTable invalid;
  for (auto& point : series.points) point.min_ms = point.max_ms = 0;
  check(plan::insert_measurement_series(invalid, series, nullptr), "retain timer samples for diagnostics");
  const plan::TimeSource zero_timer(invalid, plan::BatchKind::single);
  check(!zero_timer.stage_ms(attn, 500, 1, 4, 39, 43).ok, "a running stage with zero timer samples is unpriced");
}

}  // namespace

// The row-buffer loan series is one condition and one point per size. The measured ladder of serving's loan is linear
// (about 17 ms a GiB, no fixed cost to speak of); a point from a regime with a fixed floor stitched onto its wide end
// (4,978 MiB at 190 ms against 85) made the per-byte rule contradict the points below it and priced the widths between
// at the flat ceiling. A re-measure of a size replaces its point: the newest complete session is the evidence.
void row_buffer_series_is_one_condition_and_replaces() {
  constexpr double kMiB = 1024.0 * 1024.0;
  const double mibs[] = {38, 170, 622, 1244, 2490, 3168, 4978, 9954};
  plan::SpeedTable speed;
  for (double mib : mibs) {
    const double ms = 0.4 + mib / 1024.0 * 17.0;
    check(plan::record_row_buffer_point(speed, false, mib * kMiB, ms, ms * 1.04, 3, nullptr), "alloc point");
    check(plan::record_row_buffer_point(speed, true, mib * kMiB, ms * 0.9, ms * 0.95, 3, nullptr), "free point");
  }
  {
    const plan::TimeSource time(speed, plan::BatchKind::single);
    for (double mib : {50.0, 400.0, 1000.0, 2000.0, 2800.0, 3500.0, 4200.0, 6500.0, 8000.0, 9954.0}) {
      const auto alloc = time.row_buffer_alloc_ms(mib * kMiB, false);
      const auto release = time.row_buffer_free_ms(mib * kMiB, false);
      const double line = 0.4 + mib / 1024.0 * 17.0;
      check(alloc.ok && release.ok, "alloc and free are priced at " + std::to_string(int(mib)) + " MiB");
      check(alloc.ok && alloc.ms >= line * 0.95 && alloc.ms <= (0.4 + 9954.0 / 1024.0 * 17.0) * 1.04,
            "alloc at " + std::to_string(int(mib)) + " MiB stays under the ladder's own ceiling");
    }
    const auto mid = time.row_buffer_alloc_ms(7000 * kMiB, false);
    check(mid.ok && mid.ms < 180.0, "7,000 MiB is not priced at a floored 190 ms");
  }
  // The other regime's wide point, stitched on, contradicts the line below it.
  plan::SpeedTable stitched = speed;
  check(plan::record_row_buffer_point(stitched, false, 4978 * kMiB, 189.0, 197.0, 3, nullptr), "stitched point");
  check(stitched.row_buffer_alloc_points.size() == speed.row_buffer_alloc_points.size(),
        "a point at a size the series holds replaces it, it does not stack");
  const auto replaced = std::find_if(stitched.row_buffer_alloc_points.begin(), stitched.row_buffer_alloc_points.end(),
                                     [&](const auto& p) { return p.bytes == 4978 * kMiB; });
  check(replaced != stitched.row_buffer_alloc_points.end() && replaced->max_ms == 197.0 && replaced->min_ms == 189.0,
        "the latest interval is the point, whole (the max is not taken across sessions)");
  check(plan::record_row_buffer_point(stitched, false, 4978 * kMiB, 84.0, 86.0, 3, nullptr), "newest session point");
  const plan::TimeSource newest(stitched, plan::BatchKind::single);
  const auto at = newest.row_buffer_alloc_ms(4978 * kMiB, false);
  check(at.ok && at.ms == 86.0, "the newest session's max prices the width; the older spike is gone");
}

int main() {
  stage_lookups();
  kind_isolation();
  transfer_lookups();
  residency_lookups();
  filters();
  jump_discontinuity_breaks_monotone_interval();
  two_rule_non_extrapolation_regression();
  running_attention_needs_positive_measurement();
  row_buffer_series_is_one_condition_and_replaces();
  return flyx::test::finish("time_source_test");
}
