// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Online speed calibration (core/plan/hardware_speeds.h), pure CPU on synthetic rounds:
//   * provenance: a rate's ParamSnapshot entry goes prior -> probe -> observed, its samples count the observations
//     since its probe, and the snapshot's version rises with every stamp;
//   * the decode round regression (DecodeRoundRegression): on rounds of several regimes (resident, offloaded,
//     CPU-cold, wider rounds) it recovers the rates that made them; a rate whose feature never appears, stays
//     constant, or moves only in step with another stays exactly at its prior or probe; an outlier moves a rate a
//     bounded step, and no observation leaves [0.25x, 4x] of its anchor;
//   * the rates the decode layout key reads live (host_read, cpu_cold) take a fit only at a version bump, and a drain
//     with the bump held (steady decode) moves no version;
//   * the prediction reconciler: no drift on noise, drift on a persistent 2x error, none again after a recalibration;
//   * ExactStepWorkModel::decode_round_reads splits a round's bytes by placement and sums to the plain decode read.
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/plan/expert_heat.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/step_work.h"
#include "core/plan/unified_planner.h"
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
  m.decode_features = true;
  m.hbm_bytes = hbm;
  m.host_read_bytes = host;
  m.cpu_cold_bytes = cpu;
  m.host_in_kernels = host > 0.0 || cpu > 0.0;
  m.cpu_in_kernels = cpu > 0.0;
  m.compute_ms = ms;
  return m;
}

bool near(double a, double b, double rel) { return std::fabs(a - b) <= rel * std::fabs(b); }

void test_provenance_prior_probe_observed() {
  HardwareSpeeds sp = HardwareSpeeds::conservative_defaults();
  ParamSnapshot s0 = sp.snapshot();
  for (const auto& p : s0.params) {
    check(p.source == ParamProvenance::kPrior && p.samples == 0, "the fallback rates are priors with no samples");
  }
  check(s0.pcie_h2d().value == sp.pcie_h2d_bytes_per_ms, "a snapshot reports the live H2D rate");

  sp.pcie_h2d_bytes_per_ms = 30.0e6;
  sp.stamp_probe(SpeedParam::pcie_h2d);
  const ParamSnapshot s1 = sp.snapshot();
  check(s1.version > s0.version, "a probe stamp raises the snapshot version");
  check(s1.pcie_h2d().source == ParamProvenance::kProbe && s1.pcie_h2d().samples == 0 &&
            s1.pcie_h2d().value == 30.0e6,
        "a probed rate reports kProbe at its measured value");
  check(s1.pcie_d2h().source == ParamProvenance::kPrior, "a rate not probed stays a prior");

  // A clean H2D window (no staging, no in-place reads) observes the rate.
  ExecutionMetrics m;
  m.h2d_bytes = 64ull << 20;
  m.h2d_ms = 2.0;  // 33.6 MB/ms
  check(sp.ingest(m), "a clean H2D window is ingested");
  const ParamSnapshot s2 = sp.snapshot();
  check(s2.pcie_h2d().source == ParamProvenance::kObserved && s2.pcie_h2d().samples == 1,
        "an observation stamps kObserved with one sample");
  check(s2.pcie_h2d().value > 30.0e6 && s2.version > s1.version, "the observed rate moves, the version rises");
  check(sp.ingest(m), "a second window is ingested");
  const ParamSnapshot s3 = sp.snapshot();
  check(s3.pcie_h2d().samples == 2 && s3.version > s2.version, "samples and version count every observation");

  // A window that moves nothing stamps nothing.
  ExecutionMetrics idle;
  check(!sp.ingest(idle) && sp.snapshot().version == s3.version, "an empty window stamps nothing");

  // A probe again restarts the count from a new anchor.
  sp.stamp_probe(SpeedParam::pcie_h2d);
  const ParamSnapshot s4 = sp.snapshot();
  check(s4.pcie_h2d().source == ParamProvenance::kProbe && s4.pcie_h2d().samples == 0 && s4.version > s3.version,
        "a re-probe is kProbe with no samples");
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
  const ParamSnapshot snap = sp.snapshot();
  check(snap.host_read().source == ParamProvenance::kObserved &&
            snap.host_read().value == sp.fitted_host_read_bytes_per_ms,
        "the snapshot reports the fitted host read estimate as observed");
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
    const ParamSnapshot snap = sp.snapshot();
    check(snap.host_read().source == ParamProvenance::kProbe && snap.host_read().samples == 0,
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

void test_prediction_reconciler() {
  // Low noise: +/-10% around the price, 500 steps, never drift.
  {
    PredictionReconciler r;
    Lcg rng{9};
    bool ever = false;
    for (int i = 0; i < 500; ++i) {
      r.observe(10.0, 10.0 * (1.0 + 0.2 * (rng.next() - 0.5)));
      ever = ever || r.drift_detected();
    }
    check(!ever, "+/-10% noise never reads as drift");
    check(std::fabs(r.ewma_rel_error()) < 0.08 && r.reconciled_count() == 500, "its error stays small");
  }
  // Persistent 2x: drift once kMinSamples steps are in, not before.
  {
    PredictionReconciler r;
    for (uint64_t i = 0; i + 1 < PredictionReconciler::kMinSamples; ++i) r.observe(5.0, 10.0);
    check(!r.drift_detected(), "fewer than kMinSamples steps never drift");
    r.observe(5.0, 10.0);
    check(r.drift_detected() && std::fabs(r.ewma_rel_error() - 1.0) < 1e-9, "a persistent 2x is drift (+100%)");
    r.reset();
    check(!r.drift_detected() && r.samples_since_reset() == 0, "a recalibration clears it");
    for (int i = 0; i < 20; ++i) r.observe(10.0, 10.0);
    check(!r.drift_detected(), "and prices that hold after it read as none");
    // 2x fast is drift too.
    for (int i = 0; i < 40; ++i) r.observe(10.0, 5.0);
    check(r.drift_detected() && r.ewma_rel_error() < -0.25, "a persistent 2x fast is drift too");
  }
  // A stall is clamped: one 100x step after agreement is no drift.
  {
    PredictionReconciler r;
    for (int i = 0; i < 20; ++i) r.observe(10.0, 10.0);
    r.observe(10.0, 1000.0);
    check(!r.drift_detected(), "one stall is no drift");
    check(!r.observe(0.0, 5.0) && !r.observe(5.0, -1.0) && !r.observe(std::nan(""), 5.0), "invalid pairs are refused");
  }
  // Through HardwareSpeeds: decode and prefill apart, both reset by a version bump.
  {
    HardwareSpeeds sp = HardwareSpeeds::conservative_defaults();
    ExecutionMetrics d;
    d.is_decode_round = true;
    d.predicted_ms = 4.0;
    d.actual_ms = 8.0;
    for (int i = 0; i < 10; ++i) sp.ingest(d);
    check(sp.decode_reconciler.drift_detected() && !sp.prefill_reconciler.drift_detected() && sp.drift_detected(),
          "decode rounds reconcile on their own");
    check(sp.prefill_reconciler.reconciled_count() == 0, "no prefill pass was reconciled");
    // A recalibration (a clean H2D window 2x the rate: a version bump) re-prices every plan.
    ExecutionMetrics c;
    c.h2d_bytes = 400ull << 20;
    c.h2d_ms = 4.0;
    const uint64_t v = sp.version;
    for (int i = 0; i < 4 && sp.version == v; ++i) sp.ingest(c);
    check(sp.version > v, "a large enough drift bumps the version");
    check(!sp.drift_detected() && sp.decode_reconciler.samples_since_reset() == 0,
          "a version bump resets the reconcilers");
  }
}

// One attention + MoE layer (8 experts of 8 MiB, top-2, K/V 1 KiB a token) and a 2 MiB head.
std::shared_ptr<ExactStepWorkModel> reads_model(std::vector<flyx_tensor_view>* tensors,
                                                std::vector<flyx_weight>* weights) {
  constexpr uint64_t kMiB = 1ull << 20;
  tensors->assign(4, flyx_tensor_view{});
  (*tensors)[0].nbytes = 1 * kMiB;   // attention q
  (*tensors)[1].nbytes = 64 * kMiB;  // experts gate|up + down, all 8
  (*tensors)[2].nbytes = 2 * kMiB;   // head
  (*tensors)[3].nbytes = 1 * kMiB;   // router
  weights->assign(4, flyx_weight{});
  for (size_t i = 0; i < 4; ++i) (*weights)[i].t = &(*tensors)[i];
  static std::vector<flyx_block> blocks;
  blocks.assign(3, flyx_block{});
  blocks[0].kind = FLYX_BLOCK_ATTN;
  auto& a = blocks[0].attn;
  a.hidden = 256;
  a.n_heads = 4;
  a.n_kv = 4;
  a.head_dim = 64;
  a.q = 0;
  a.k = a.v = a.o = -1;
  a.norm.w = a.q_norm.w = a.k_norm.w = a.post_norm.w = -1;
  blocks[1].kind = FLYX_BLOCK_MOE;
  auto& m = blocks[1].moe;
  m.hidden = 256;
  m.inter = 64;
  m.n_experts = 8;
  m.top_k = 2;
  m.gate_up = 1;
  m.gate = m.up = m.down = -1;
  m.router = 3;
  m.norm.w = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  auto& h = blocks[2].head;
  h.hidden = 256;
  h.vocab = 1000;
  h.vocab_out = 1000;
  h.w = 2;
  h.norm.w = -1;
  flyx_model_desc d{};
  d.hidden = 256;
  d.vocab = 1000;
  d.weights = weights->data();
  d.n_weights = int32_t(weights->size());
  d.blocks = blocks.data();
  d.n_blocks = int32_t(blocks.size());
  return ExactStepWorkModel::from_desc(d, {}, kv_storage::KvFormat::binary16);
}

void test_decode_round_reads_by_placement() {
  std::vector<flyx_tensor_view> tensors;
  std::vector<flyx_weight> weights;
  const auto model = reads_model(&tensors, &weights);
  check(model && model->valid() && model->visit_count() == 1, "the synthetic model has one visit");
  const int64_t ctx = 1000;
  const double plain = model->active_decode_weight_bytes(1) + model->decode_kv_read_bytes(ctx);
  constexpr double kMiB = double(1ull << 20);

  // Embed, the layer, the head (UnifiedPlan::layers' frame).
  std::vector<LayerResidency2D> layers(3);
  layers[1].physical_layer = 0;
  layers[1].total_experts = 8;
  layers[1].resident_experts = 8;
  for (int e = 0; e < 8; ++e) layers[1].resident_expert_ids.push_back(e);

  // All resident: every byte from device memory, the plain decode read.
  DecodeRoundReads all = model->decode_round_reads(1, ctx, layers, nullptr, -1);
  check(near(all.hbm_bytes, plain, 1e-12) && all.host_read_bytes == 0.0 && all.cpu_cold_bytes == 0.0,
        "an all-resident round reads the plain decode bytes from the device");
  check(model->decode_round_reads(1, ctx, {}, nullptr, -1).hbm_bytes == all.hbm_bytes,
        "no placement reads everything from the device");

  // Half the experts on the host (read in place): a single row touches top_k = 2 of 8 experts, half of them cold.
  layers[1].resident_experts = 4;
  layers[1].resident_expert_ids = {0, 1, 2, 3};
  layers[1].host_expert_ids = {4, 5, 6, 7};
  const DecodeRoundReads half = model->decode_round_reads(1, ctx, layers, nullptr, -1);
  check(near(half.host_read_bytes, 8.0 * kMiB, 1e-12), "half the experts cold: one expert's bytes from the host");
  check(near(half.hbm_bytes + half.host_read_bytes, plain, 1e-12), "the split sums to the plain read");
  check(half.cpu_cold_bytes == 0.0, "nothing on the CPU");

  // Their cold experts on the CPU instead.
  layers[1].cold_on_cpu = true;
  const DecodeRoundReads cpu = model->decode_round_reads(1, ctx, layers, nullptr, -1);
  check(cpu.cpu_cold_bytes == half.host_read_bytes && cpu.host_read_bytes == 0.0, "CPU cold experts are CPU bytes");
  layers[1].cold_on_cpu = false;

  // A router that sends every route to the resident experts reads nothing from the host.
  ExpertHeatTable heat;
  const std::vector<double> prior = {0.25, 0.25, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0};
  heat.set_layer_prior(0, prior);
  const DecodeRoundReads hot = model->decode_round_reads(1, ctx, layers, &heat, -1);
  check(hot.host_read_bytes < 0.1 * half.host_read_bytes, "a router skewed to the resident experts reads few cold");

  // Wider rounds touch more experts: more bytes on both sides.
  const DecodeRoundReads wide = model->decode_round_reads(4, ctx, layers, nullptr, -1);
  check(wide.host_read_bytes > half.host_read_bytes && wide.hbm_bytes > half.hbm_bytes, "a wider round reads more");

  // Dense weights and the head on the host.
  layers[1].dense_on_device = false;
  layers[2].dense_on_device = false;
  const DecodeRoundReads dense = model->decode_round_reads(1, ctx, layers, nullptr, -1);
  check(near(dense.host_read_bytes - half.host_read_bytes, (1.0 + 1.0 + 2.0) * kMiB, 1e-12),
        "dense weights, router and head placed on the host are read from it");
  layers[1].dense_on_device = layers[2].dense_on_device = true;

  // K/V past the device's 600 positions is in host memory: 400 of the 1000 read positions.
  const double kv = model->decode_kv_read_bytes(ctx);
  const DecodeRoundReads kvh = model->decode_round_reads(1, ctx, layers, nullptr, 600);
  check(near(kvh.host_read_bytes - half.host_read_bytes, 0.4 * kv, 1e-9), "K/V past the device's part is host read");
  check(near(kvh.hbm_bytes + kvh.host_read_bytes, plain, 1e-12), "and the split still sums to the plain read");
}

}  // namespace

int main() {
  test_provenance_prior_probe_observed();
  test_regression_converges_on_many_regimes();
  test_unidentified_rates_stay_anchored();
  test_outliers_and_bounds();
  test_prediction_reconciler();
  test_decode_round_reads_by_placement();
  return flyx::test::finish("online_calibration_test");
}
