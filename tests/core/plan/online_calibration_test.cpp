// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Online speed calibration (core/plan/hardware_speeds.h), pure CPU on synthetic rounds:
//   * provenance: a rate goes prior -> probe -> observed, anchored at its last prior or probe;
//   * the decode round regression (DecodeRoundRegression): on rounds of several regimes (resident, offloaded,
//     CPU-cold, wider rounds) it recovers the rates that made them; a rate whose feature never appears, stays
//     constant, or moves only in step with another stays exactly at its prior or probe; an outlier moves a rate a
//     bounded step, and no observation leaves [0.25x, 4x] of its anchor;
//   * the rates the decode layout key reads live (host_read, cpu_cold) take a fit only at a version bump, and a drain
//     with the bump held (steady decode) moves no version.
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/plan/hardware_speeds.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::plan;
using flyx::test::check;

namespace {

// Deterministic uniform [0, 1) numbers (a 64-bit LCG): the same rounds on every run.
struct Lcg {
  uint64_t s;
  double next() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return double(s >> 11) / double(1ull << 53);
  }
};

constexpr double kGb = 1.0e9;

// The machine that makes the synthetic rounds: t = hbm / 800 MB/ms + host / 25 MB/ms + cpu / 40 MB/ms + 0.5 ms.
constexpr double kTrueHbm = 800.0e6, kTrueHost = 25.0e6, kTrueCpu = 40.0e6, kTrueFloorMs = 0.5;

double round_ms(double hbm, double host, double cpu) {
  return hbm / kTrueHbm + host / kTrueHost + cpu / kTrueCpu + kTrueFloorMs;
}

// Priors the rounds start from: the probe's rates (conservative_defaults' HBM 600 MB/ms, host read 50), CPU cold 25.
HardwareSpeeds speeds_with_priors() {
  HardwareSpeeds sp = HardwareSpeeds::conservative_defaults();
  sp.cpu_cold_bytes_per_ms = 25.0e6;
  sp.stamp_probe(SpeedParam::hbm);
  sp.stamp_probe(SpeedParam::host_read);
  sp.stamp_probe(SpeedParam::cpu_cold);
  return sp;
}

ExecutionMetrics decode_round(double hbm, double host, double cpu, double ms) {
  ExecutionMetrics m;
  m.rows = 1;
  m.is_decode_round = true;
  m.round_reads = ReadBytes{.device_bytes = hbm, .host_bytes = host, .cpu_bytes = cpu};
  m.compute_ms = ms;
  return m;
}

bool near(double a, double b, double rel) { return std::fabs(a - b) <= rel * std::fabs(b); }

ParamProvenance source_of(const HardwareSpeeds& sp, SpeedParam p) { return sp.param_stamps[size_t(p)].source; }

void test_provenance_prior_probe_observed() {
  HardwareSpeeds sp = HardwareSpeeds::conservative_defaults();
  for (size_t i = 0; i < kSpeedParamCount; ++i)
    check(source_of(sp, SpeedParam(i)) == ParamProvenance::kPrior, "the fallback rates are priors");

  sp.pcie_h2d_bytes_per_ms = 30.0e6;
  sp.stamp_probe(SpeedParam::pcie_h2d);
  check(source_of(sp, SpeedParam::pcie_h2d) == ParamProvenance::kProbe &&
            sp.param_anchor(SpeedParam::pcie_h2d) == 30.0e6,
        "a probed rate is kProbe, anchored at its measured value");
  check(source_of(sp, SpeedParam::pcie_d2h) == ParamProvenance::kPrior, "a rate not probed stays a prior");

  // A window that moves nothing stamps nothing.
  ExecutionMetrics idle;
  check(!sp.ingest(idle) && source_of(sp, SpeedParam::pcie_h2d) == ParamProvenance::kProbe,
        "an empty window stamps nothing");

  // A clean H2D window (no staging, no in-place reads) observes the rate.
  ExecutionMetrics m;
  m.h2d_bytes = 64ull << 20;
  m.h2d_ms = 2.0;  // 33.6 MB/ms
  check(sp.ingest(m), "a clean H2D window is ingested");
  check(source_of(sp, SpeedParam::pcie_h2d) == ParamProvenance::kObserved && sp.pcie_h2d_bytes_per_ms > 30.0e6,
        "an observation moves the rate and stamps it kObserved");
  check(sp.param_anchor(SpeedParam::pcie_h2d) == 30.0e6, "the anchor stays at the probe");

  // A probe again anchors it anew.
  sp.stamp_probe(SpeedParam::pcie_h2d);
  check(source_of(sp, SpeedParam::pcie_h2d) == ParamProvenance::kProbe, "a re-probe is kProbe");
  check(sp.param_anchor(SpeedParam::pcie_h2d) == sp.pcie_h2d_bytes_per_ms, "a probe anchors the rate where it is");
}

void test_regression_converges_on_many_regimes() {
  // The regression alone: 600 rounds across resident (host 0), offloaded (host read), CPU-cold and wider rounds
  // (more bytes everywhere), +/-1% noise.  It recovers every rate and the floor.
  DecodeRoundRegression reg;
  const std::array<double, 3> priors = {600.0e6, 50.0e6, 25.0e6};
  Lcg rng{7};
  DecodeRoundRegression::Fit fit;
  for (int i = 0; i < 600; ++i) {
    const int regime = i % 4;
    const double width = 1.0 + 3.0 * rng.next();
    const double hbm = (2.0 + 6.0 * rng.next()) * kGb * (regime == 3 ? width : 1.0);
    const double host = (regime == 1 || regime == 3) ? (0.05 + 0.3 * rng.next()) * kGb : 0.0;
    const double cpu = (regime == 2 || regime == 3) ? (0.02 + 0.2 * rng.next()) * kGb : 0.0;
    const double noise = 1.0 + 0.02 * (rng.next() - 0.5);
    fit = reg.observe({hbm, host, cpu}, round_ms(hbm, host, cpu) * noise, priors);
  }
  check(fit.identified[0] && fit.identified[1] && fit.identified[2], "every rate is identified across regimes");
  check(near(fit.rate_bytes_per_ms[0], kTrueHbm, 0.02), "the HBM rate is recovered within 2%");
  check(near(fit.rate_bytes_per_ms[1], kTrueHost, 0.02), "the host read rate is recovered within 2%");
  check(near(fit.rate_bytes_per_ms[2], kTrueCpu, 0.03), "the CPU cold rate is recovered within 3%");
  check(std::fabs(fit.intercept_ms - kTrueFloorMs) < 0.25, "the round floor is recovered");

  // Through HardwareSpeeds: HBM moves live; host read and CPU cold wait in their fitted values for a version bump,
  // which a drain allowed to bump commits.
  HardwareSpeeds sp = speeds_with_priors();
  const uint64_t v0 = sp.version;
  const double host_live0 = sp.host_read_bytes_per_ms, cpu_live0 = sp.cpu_cold_bytes_per_ms;
  SpeedFeedbackQueue q(4096);
  Lcg rng2{11};
  for (int i = 0; i < 600; ++i) {
    const int regime = i % 4;
    const double hbm = (2.0 + 6.0 * rng2.next()) * kGb;
    const double host = (regime == 1 || regime == 3) ? (0.05 + 0.3 * rng2.next()) * kGb : 0.0;
    const double cpu = (regime == 2 || regime == 3) ? (0.02 + 0.2 * rng2.next()) * kGb : 0.0;
    q.push(decode_round(hbm, host, cpu, round_ms(hbm, host, cpu)));
  }
  // Steady decode drains with the bump held: rates refine in place, the version and the live host rates do not move.
  while (q.pending() > 0) q.drain_into(&sp, 4, /*allow_version_bump=*/false);
  check(sp.version == v0, "a held drain bumps no version");
  check(sp.host_read_bytes_per_ms == host_live0 && sp.cpu_cold_bytes_per_ms == cpu_live0,
        "a held drain leaves the live host read and CPU cold rates the decode key reads");
  check(near(sp.gpu_hbm_bytes_per_ms, kTrueHbm, 0.03), "HBM converges live to the round's rate");
  check(near(sp.fitted_host_read_bytes_per_ms, kTrueHost, 0.03), "the fitted host read rate converges");
  check(near(sp.fitted_cpu_cold_bytes_per_ms, kTrueCpu, 0.04), "the fitted CPU cold rate converges");
  check(source_of(sp, SpeedParam::host_read) == ParamProvenance::kObserved, "a fitted host read is an observation");
  check(sp.decode_regression_samples == 600, "every round entered the regression");

  // The next wide pass's drain (allowed) commits them with one version bump.
  check(q.drain_into(&sp) == 0, "nothing left to drain");
  check(sp.version == v0 + 1, "the deferred drift commits one version bump");
  check(sp.host_read_bytes_per_ms == sp.fitted_host_read_bytes_per_ms &&
            sp.cpu_cold_bytes_per_ms == sp.fitted_cpu_cold_bytes_per_ms,
        "the commit hands the fitted rates to the live ones");
  check(sp.version_anchor_hbm == sp.gpu_hbm_bytes_per_ms, "the commit re-anchors the versioned rates");
  check(!sp.commit_version_if_drifted() && sp.version == v0 + 1, "with no drift left, nothing more commits");
}

void test_unidentified_rates_stay_anchored() {
  Lcg rng{3};
  // 1. Resident only: host read and CPU cold never appear.  HBM varies with context (K/V growth): identified.
  {
    HardwareSpeeds sp = speeds_with_priors();
    const HardwareSpeeds before = sp;
    for (int i = 0; i < 300; ++i) {
      const double hbm = (3.0 + 2.0 * rng.next()) * kGb;
      sp.ingest(decode_round(hbm, 0.0, 0.0, round_ms(hbm, 0.0, 0.0)));
    }
    check(sp.fitted_host_read_bytes_per_ms == 0.0 && sp.host_read_bytes_per_ms == before.host_read_bytes_per_ms,
          "a host read never seen stays at its probe");
    check(sp.fitted_cpu_cold_bytes_per_ms == 0.0 && sp.cpu_cold_bytes_per_ms == before.cpu_cold_bytes_per_ms,
          "a CPU cold rate never seen stays at its probe");
    check(source_of(sp, SpeedParam::host_read) == ParamProvenance::kProbe,
          "an unidentified rate keeps its probe provenance");
    check(near(sp.gpu_hbm_bytes_per_ms, kTrueHbm, 0.05), "HBM is identified where it varies");
  }
  // 2. One placement, one width: the host read bytes are the same every round (collinear with the constant).
  {
    HardwareSpeeds sp = speeds_with_priors();
    const HardwareSpeeds before = sp;
    for (int i = 0; i < 300; ++i) {
      const double hbm = (3.0 + 2.0 * rng.next()) * kGb;
      const double host = 0.2 * kGb;
      sp.ingest(decode_round(hbm, host, 0.0, round_ms(hbm, host, 0.0)));
    }
    const auto fit = sp.decode_regression.fit({600.0e6, 50.0e6, 25.0e6});
    check(!fit.identified[1] && fit.partial_cv[1] < 1.0e-3, "a constant host read is not identified");
    check(sp.fitted_host_read_bytes_per_ms == 0.0 && sp.host_read_bytes_per_ms == before.host_read_bytes_per_ms,
          "a constant host read stays at its probe");
    check(fit.identified[0], "HBM still varies on its own and is identified");
  }
  // 3. Every round the same: nothing varies, nothing is identified, nothing moves.
  {
    HardwareSpeeds sp = speeds_with_priors();
    const HardwareSpeeds before = sp;
    for (int i = 0; i < 300; ++i) sp.ingest(decode_round(4.0 * kGb, 0.1 * kGb, 0.05 * kGb, 9.0));
    check(sp.gpu_hbm_bytes_per_ms == before.gpu_hbm_bytes_per_ms &&
              sp.fitted_host_read_bytes_per_ms == 0.0 && sp.fitted_cpu_cold_bytes_per_ms == 0.0,
          "one regime identifies no rate");
    check(sp.version == before.version && sp.price_revision == before.price_revision, "and revises no price");
  }
  // 4. Host read moving only in step with HBM (one placement, rounds of different widths): neither is separable.
  {
    DecodeRoundRegression reg;
    DecodeRoundRegression::Fit fit;
    for (int i = 0; i < 300; ++i) {
      const double hbm = (2.0 + 6.0 * rng.next()) * kGb;
      const double host = 0.05 * hbm;
      fit = reg.observe({hbm, host, 0.0}, round_ms(hbm, host, 0.0), {600.0e6, 50.0e6, 25.0e6});
    }
    check(!fit.identified[0] && !fit.identified[1], "collinear features identify neither rate");
  }
  // 5. Fewer than kMinSamples rounds: nothing yet, however varied.
  {
    HardwareSpeeds sp = speeds_with_priors();
    const double hbm0 = sp.gpu_hbm_bytes_per_ms;
    for (int i = 0; i < 7; ++i) {
      const double hbm = (1.0 + 8.0 * rng.next()) * kGb;
      const double host = (0.4 * rng.next()) * kGb;
      sp.ingest(decode_round(hbm, host, 0.0, round_ms(hbm, host, 0.0)));
    }
    check(sp.gpu_hbm_bytes_per_ms == hbm0 && sp.fitted_host_read_bytes_per_ms == 0.0,
          "no rate moves before kMinSamples rounds");
  }
}

void test_outliers_and_bounds() {
  Lcg rng{5};
  HardwareSpeeds sp = speeds_with_priors();
  for (int i = 0; i < 400; ++i) {
    const double hbm = (2.0 + 6.0 * rng.next()) * kGb;
    const double host = (i % 2) ? (0.05 + 0.3 * rng.next()) * kGb : 0.0;
    sp.ingest(decode_round(hbm, host, 0.0, round_ms(hbm, host, 0.0)));
  }
  const double hbm = sp.gpu_hbm_bytes_per_ms, host = sp.fitted_host_read_bytes_per_ms;
  // One round 10x slow (a preemption): each rate moves a bounded step.
  sp.ingest(decode_round(5.0 * kGb, 0.2 * kGb, 0.0, 10.0 * round_ms(5.0 * kGb, 0.2 * kGb, 0.0)));
  check(std::fabs(sp.gpu_hbm_bytes_per_ms / hbm - 1.0) < 0.05, "a 10x outlier moves HBM less than 5%");
  check(std::fabs(sp.fitted_host_read_bytes_per_ms / host - 1.0) < 0.05, "and the host read rate less than 5%");
  // Then the noise goes back to normal: the rates come back.
  for (int i = 0; i < 200; ++i) {
    const double h = (2.0 + 6.0 * rng.next()) * kGb;
    const double r = (i % 2) ? (0.05 + 0.3 * rng.next()) * kGb : 0.0;
    sp.ingest(decode_round(h, r, 0.0, round_ms(h, r, 0.0) * (1.0 + 0.1 * (rng.next() - 0.5))));
  }
  check(near(sp.gpu_hbm_bytes_per_ms, kTrueHbm, 0.05) && near(sp.fitted_host_read_bytes_per_ms, kTrueHost, 0.05),
        "with +/-5% noise the rates stay within 5% of the truth");

  // A machine 10x faster than its probe: the observation stops at 4x the anchor, however long it runs.
  HardwareSpeeds fast = speeds_with_priors();
  const double anchor = fast.param_anchor(SpeedParam::hbm);
  for (int i = 0; i < 400; ++i) {
    const double h = (2.0 + 6.0 * rng.next()) * kGb;
    fast.ingest(decode_round(h, 0.0, 0.0, h / (10.0 * anchor) + 0.1));
  }
  check(fast.gpu_hbm_bytes_per_ms <= 4.0 * anchor * (1.0 + 1e-12), "an observed rate is held at 4x its anchor");
  check(fast.gpu_hbm_bytes_per_ms > 3.5 * anchor, "and reaches that bound");
  // And one 10x slower: held at 0.25x.
  HardwareSpeeds slow = speeds_with_priors();
  for (int i = 0; i < 400; ++i) {
    const double h = (2.0 + 6.0 * rng.next()) * kGb;
    slow.ingest(decode_round(h, 0.0, 0.0, h / (0.1 * anchor) + 0.1));
  }
  check(slow.gpu_hbm_bytes_per_ms >= 0.25 * anchor * (1.0 - 1e-12), "an observed rate is held at 0.25x its anchor");

  // Malformed rounds are refused: the regression does not count them.
  HardwareSpeeds bad = speeds_with_priors();
  bad.ingest(decode_round(-1.0, 0.0, 0.0, 5.0));
  bad.ingest(decode_round(1.0 * kGb, 0.0, 0.0, std::nan("")));
  bad.ingest(decode_round(1.0 * kGb, 0.0, 0.0, 0.0));
  check(bad.decode_regression.n_eff() == 0.0, "a negative, NaN or zero-time round adds nothing");
}

}  // namespace

int main() {
  test_provenance_prior_probe_observed();
  test_regression_converges_on_many_regimes();
  test_unidentified_rates_stay_anchored();
  test_outliers_and_bounds();
  return flyx::test::finish("online_calibration_test");
}
