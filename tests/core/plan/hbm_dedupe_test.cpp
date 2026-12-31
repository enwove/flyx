// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU tests: a prefill step's Keep::host_read objects are read over the link (price_walk_pass's mapped lane) and
// not also from device memory.  build_step_speeds_from_hardware keeps each step's roofline terms and per-object credits
// (PrefillStepSpeeds::step_parts / hbm_credits); price_walk_pass re-prices a candidate's step without the weight or
// K/V bytes its estimate counted for those objects, and leaves every other price bit for bit as it was.  The last
// tests drive the real ExactStepWorkModel (from_desc + make_planner_callback) through the same path, the producer
// engine.cpp wires in for real models.
#include "core/plan/hardware_speeds.h"
#include "core/plan/residency_solver.h"
#include "core/plan/step_work.h"
#include "tests/common/check.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace flyx::plan;
using namespace flyx::interfaces;

constexpr double kMiB = double(1ull << 20);
constexpr uint64_t MiB(uint64_t n) { return n << 20; }

bool near(double a, double b, double tol = 1e-9) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)); }

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

bool same_timing(const PassTiming& a, const PassTiming& b) {
  bool same = a.valid == b.valid && same_bits(a.total_ms, b.total_ms) && same_bits(a.pass_ms, b.pass_ms) &&
              same_bits(a.compute_total_ms, b.compute_total_ms) &&
              same_bits(a.exposed_transfer_total_ms, b.exposed_transfer_total_ms) &&
              same_bits(a.h2d_total_ms, b.h2d_total_ms) && same_bits(a.d2h_total_ms, b.d2h_total_ms) &&
              same_bits(a.stage_total_ms, b.stage_total_ms) && a.steps.size() == b.steps.size();
  for (size_t s = 0; same && s < a.steps.size(); ++s) {
    const StepTiming& x = a.steps[s];
    const StepTiming& y = b.steps[s];
    same = same_bits(x.compute_ms, y.compute_ms) && same_bits(x.comp_start_ms, y.comp_start_ms) &&
           same_bits(x.comp_end_ms, y.comp_end_ms) && same_bits(x.pull_end_ms, y.pull_end_ms) &&
           same_bits(x.stage_end_ms, y.stage_end_ms) && same_bits(x.wb_end_ms, y.wb_end_ms);
  }
  return same;
}

// HardwareSpeeds::price_step_compute_ms as it was before the split (verbatim), the reference for bit identity.
double old_price(const HardwareSpeeds& hs, const StepWorkEstimate& work, int rows) {
  constexpr double kMinRate = 1e-6;
  const double hbm_rate = std::max(hs.gpu_hbm_bytes_per_ms, kMinRate);
  const double gemm_rate = std::max(hs.effective_flops_per_ms(rows), kMinRate);
  const double attn_rate = (hs.gpu_attn_flops_per_ms > 0.0) ? hs.gpu_attn_flops_per_ms : gemm_rate;
  const double gemm_flops = std::max(0.0, work.compute_flops - work.attn_flops);
  const double gemm_compute_ms = gemm_flops / gemm_rate;
  const double attn_compute_ms = std::max(0.0, work.attn_flops) / std::max(attn_rate, kMinRate);
  const double kv_mem_ms = std::max(0.0, work.kv_read_bytes) / hbm_rate;
  const double ffn_mem_ms = (std::max(0.0, work.weight_read_bytes) + std::max(0.0, work.act_bytes)) / hbm_rate;
  const double attn_ms = std::max(attn_compute_ms, kv_mem_ms);
  const double ffn_gpu_ms = std::max(gemm_compute_ms, ffn_mem_ms);
  const double floor_ms = std::max(0.0, hs.gpu_launch_overhead_ms) * double(std::max(work.launch_count, 1));
  double ffn_ms = ffn_gpu_ms;
  if (work.cold_weight_bytes > 0.0) {
    const double cpu_ms = hs.price_host_compute_ms(uint64_t(std::ceil(work.cold_weight_bytes)),
                                                   uint64_t(std::ceil(std::max(0.0, work.row_handoff_bytes))),
                                                   std::max(0.0, work.cold_flops));
    ffn_ms = std::max(ffn_gpu_ms, cpu_ms);
  }
  const double step_ms = attn_ms + ffn_ms + floor_ms;
  return std::max(step_ms, 1e-4);
}

// Link 8 MiB/ms both ways, in-place reads 4 MiB/ms, device memory 64 MiB/ms, GEMM 1e9 FLOP/ms at every width,
// attention 5e8 FLOP/ms, 0.01 ms a launch.
HardwareSpeeds clean_hw() {
  HardwareSpeeds hs = HardwareSpeeds::conservative_defaults();
  hs.pcie_h2d_bytes_per_ms = 8.0 * kMiB;
  hs.pcie_d2h_bytes_per_ms = 8.0 * kMiB;
  hs.host_read_bytes_per_ms = 4.0 * kMiB;
  hs.stage_bytes_per_ms = 2.0 * kMiB;
  hs.decode_copy_bytes_per_ms = 2.0 * kMiB;
  hs.gpu_hbm_bytes_per_ms = 64.0 * kMiB;
  hs.gpu_compute_flops_per_ms = 1.0e9;
  hs.gemm_anchors = {{1, 1.0e9}, {1 << 20, 1.0e9}};
  hs.gpu_attn_flops_per_ms = 0.5e9;
  hs.gpu_launch_overhead_ms = 0.01;
  return hs;
}

struct Case {
  ResourceManifest m;
  std::vector<Keep> keep;
  int add(ObjectKind kind, uint64_t bytes, Keep how, int slices = 1) {
    ResourceObject o;
    o.name = "o" + std::to_string(m.objects.size());
    o.kind = kind;
    // State a plan pages is a visit's; the rest a layer's.
    const bool state = kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft || kind == ObjectKind::recurrent_state;
    o.owner = {state ? OwnerKind::visit : OwnerKind::layer, int(m.objects.size())};
    o.bytes = bytes;
    o.slices = slices;
    keep.push_back(how);
    return m.add_object(o);
  }
  void step(StepKind kind, int rows) {
    ResourceStep st;
    st.kind = kind;
    st.name = "s" + std::to_string(m.steps.size());
    st.visit = kind == StepKind::layer ? int(m.steps.size()) : -1;
    st.physical_layer = st.visit;
    st.rows = rows;
    m.steps.push_back(st);
  }
  void use(int object, uint64_t bytes, uint64_t in_place = 0, uint64_t offset = 0, int slice = 0) {
    StepUse u;
    u.object = object;
    u.bytes = bytes;
    u.read_in_place_bytes = in_place;
    u.offset = offset;
    u.slice = slice;
    m.steps.back().uses.push_back(u);
  }
  WalkPlan plan(int pull_ahead = 1) const {
    WalkPlan wp = floor_plan(m);
    wp.keep = keep;
    wp.host_pageable.assign(m.objects.size(), 0);
    wp.pull_ahead = pull_ahead;
    wp.stage_ahead = 0;
    return wp;
  }
};

struct Priced {
  PrefillStepSpeeds sp;
  WalkPlan wp;
  WalkResult wr;
  PassTiming t;
  PassTiming hand;  // the same speeds without their roofline terms: step_compute_ms as given, as before
};

Priced price(const Case& c, const HardwareSpeeds& hs, const StepWorkEstimateFn& work, int pull_ahead = 1) {
  Priced p;
  std::string err;
  CHECK(build_step_speeds_from_hardware(c.m, hs, work, &p.sp, &err));
  if (!err.empty()) std::fprintf(stderr, "build: %s\n", err.c_str());
  p.sp.host_ddr_bytes_per_ms = 0.0;  // no DDR cap: the uncontended read is the additive price
  p.wp = c.plan(pull_ahead);
  p.wr = walk(c.m, p.wp, {});
  CHECK(p.wr.valid);
  p.t = price_walk_pass(c.m, p.wp, p.wr, p.sp);
  PrefillStepSpeeds hand = p.sp;
  hand.step_parts.clear();
  hand.hbm_credits.clear();
  hand.hbm_credit_begin.clear();
  p.hand = price_walk_pass(c.m, p.wp, p.wr, hand);
  CHECK(p.t.valid && p.hand.valid);
  return p;
}

StepWorkEstimateFn fixed_work(const std::vector<StepWorkEstimate>& works) {
  return [works](int s, int, int64_t) { return works[size_t(s)]; };
}

// ---- Zero in-place reads: every price as before, bit for bit ----

void test_price_step_compute_ms_is_the_old_formula() {
  std::mt19937_64 rng(0x68626d2d6465ULL);
  auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
  auto pick = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
  int checked = 0, bad = 0;
  for (int i = 0; i < 20000; ++i) {
    HardwareSpeeds hs = HardwareSpeeds::conservative_defaults();
    hs.gpu_hbm_bytes_per_ms = pick(0, 9) == 0 ? 0.0 : uni(1e5, 2e9);
    hs.gpu_compute_flops_per_ms = uni(1e6, 5e11);
    hs.gpu_attn_flops_per_ms = pick(0, 2) == 0 ? 0.0 : uni(1e6, 5e11);
    hs.gpu_launch_overhead_ms = pick(0, 4) == 0 ? -0.01 : uni(0.0, 0.05);
    hs.cpu_cold_bytes_per_ms = pick(0, 1) ? uni(1e5, 1e8) : 0.0;
    hs.cpu_cold_flops_per_ms = pick(0, 1) ? uni(1e6, 1e10) : 0.0;
    hs.is_cpu_backend = pick(0, 5) == 0;
    if (pick(0, 1)) {
      hs.gemm_anchors = {{1, uni(1e6, 1e9)}, {64, uni(1e9, 5e10)}, {1024, uni(5e10, 2e11)}};
    }
    StepWorkEstimate w;
    w.compute_flops = uni(-1e6, 1e13);
    w.attn_flops = pick(0, 2) == 0 ? 0.0 : uni(-1e6, 2e12);
    w.weight_read_bytes = uni(-1e3, 4e9);
    w.kv_read_bytes = pick(0, 1) ? uni(-1e3, 2e9) : 0.0;
    w.act_bytes = uni(-1e3, 1e8);
    w.launch_count = pick(-1, 12);
    if (pick(0, 2) == 0) {
      w.cold_weight_bytes = uni(0.0, 1e9);
      w.cold_flops = uni(-1.0, 1e11);
      w.row_handoff_bytes = uni(-1.0, 1e7);
    }
    const int rows = pick(1, 16384);
    const double now = hs.price_step_compute_ms(w, rows);
    const PrefillStepSpeeds::StepParts parts = hs.step_compute_parts(w, rows);
    ++checked;
    if (!same_bits(now, old_price(hs, w, rows)) || !same_bits(parts.priced_ms, now) ||
        !same_bits(parts.price_ms(0.0, 0.0), now)) {
      ++bad;
    }
  }
  CHECK(checked == 20000 && bad == 0);
}

// A step of every kind the manifest estimator covers, priced with and without the roofline terms: with no in-place
// object they give the same pass, bit for bit, and step_compute_ms is price_step_compute_ms.
Case mixed_case(Keep expert_keep, Keep kv_keep, Keep embed_keep) {
  Case c;
  const int emb = c.add(ObjectKind::embed_weights, MiB(64), embed_keep);
  const int h0 = c.add(ObjectKind::row_result, MiB(2), Keep::resident);
  const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::resident);
  const int e = c.add(ObjectKind::expert_group, MiB(32), expert_keep);
  const int kv = c.add(ObjectKind::kv_exact, MiB(16), kv_keep);
  const int dr = c.add(ObjectKind::kv_draft, MiB(2), kv_keep);
  const int h1 = c.add(ObjectKind::row_result, MiB(2), Keep::resident);
  const int head = c.add(ObjectKind::head_weights, MiB(24), Keep::streamed);
  c.step(StepKind::embed, 512);
  c.use(emb, MiB(64), MiB(1));
  c.use(h0, MiB(2));
  c.step(StepKind::layer, 512);
  c.use(h0, MiB(2));
  c.use(d, MiB(8));
  c.use(e, MiB(32), MiB(8));
  c.use(kv, MiB(16), MiB(4));
  c.use(dr, MiB(2));
  c.use(h1, MiB(2));
  c.step(StepKind::head, 512);
  c.use(h1, MiB(2));
  c.use(head, MiB(24));
  return c;
}

void test_zero_in_place_is_bit_identical() {
  const HardwareSpeeds hs = clean_hw();
  for (const Keep k : {Keep::resident, Keep::streamed}) {
    const Case c = mixed_case(k, k, k);
    const Priced p = price(c, hs, {});
    CHECK(p.wr.host_read_total == 0);
    CHECK(same_timing(p.t, p.hand));
    for (size_t s = 0; s < c.m.steps.size(); ++s) {
      const StepWorkEstimate w = estimate_manifest_step_work(c.m, int(s), 0);
      CHECK(same_bits(p.sp.step_compute_ms[s], hs.price_step_compute_ms(w, c.m.steps[s].rows)));
      CHECK(same_bits(p.sp.step_compute_ms[s], old_price(hs, w, c.m.steps[s].rows)));
    }
    CHECK(p.sp.step_parts.size() == c.m.steps.size() && p.sp.hbm_credit_begin.size() == c.m.steps.size() + 1 &&
          p.sp.hbm_unattributed_steps == 0);
  }
}

// ---- One step's in-place objects leave its device-memory reads ----

// Step: dense 8 MiB (device), expert A 32 MiB (in place), expert B 24 MiB (device), 4 MiB of activations.
Case mixed_step_case(Keep a_keep, Keep dense_keep = Keep::resident) {
  Case c;
  const int d = c.add(ObjectKind::dense_weights, MiB(8), dense_keep);
  const int a = c.add(ObjectKind::expert_group, MiB(32), a_keep);
  const int b = c.add(ObjectKind::expert_group, MiB(24), Keep::resident);
  const int r = c.add(ObjectKind::row_result, MiB(4), Keep::resident);
  c.step(StepKind::layer, 512);
  c.use(d, MiB(8));
  c.use(a, MiB(32));
  c.use(b, MiB(24));
  c.use(r, MiB(4));
  return c;
}

StepWorkEstimate mixed_step_work(double flops) {
  StepWorkEstimate w;
  w.compute_flops = flops;
  w.weight_read_bytes = double(MiB(64));
  w.act_bytes = double(MiB(4));
  w.launch_count = 4;
  w.use_read_bytes = {double(MiB(8)), double(MiB(32)), double(MiB(24)), 0.0};
  return w;
}

void test_memory_bound_step_mixed_host_and_device() {
  const HardwareSpeeds hs = clean_hw();
  const StepWorkEstimate w = mixed_step_work(1.0e6);
  const Case c = mixed_step_case(Keep::host_read);
  const Priced p = price(c, hs, fixed_work({w}));
  // Before: (64 + 4) MiB at 64 MiB/ms + 4 launches = 1.1025 ms, then the 32 MiB in-place read at 4 MiB/ms on top.
  CHECK(same_bits(p.sp.step_compute_ms[0], old_price(hs, w, 512)) && near(p.sp.step_compute_ms[0], 1.1025));
  CHECK(p.wr.steps[0].host_read_bytes == MiB(32));
  CHECK(near(p.hand.steps[0].compute_ms, 1.1025 + 8.0));
  // Now: expert A leaves device memory only: (8 + 24 + 4) MiB / 64 + 0.04 = 0.6025, then the same read.
  CHECK(near(p.t.steps[0].compute_ms, 0.6025 + 8.0) && near(p.t.pass_ms, 8.6025));
  CHECK(same_bits(p.t.steps[0].compute_ms, p.sp.step_parts[0].price_ms(double(MiB(32)), 0.0) + 8.0));
  // Every object of the step has its credit, at most its link bytes; activations none.
  const auto& cr = p.sp.hbm_credits;
  CHECK(cr.size() == 4 && cr[0].credit_bytes == double(MiB(8)) && cr[1].credit_bytes == double(MiB(32)) &&
        cr[2].credit_bytes == double(MiB(24)) && cr[3].credit_bytes == 0.0 && cr[3].mapped_bytes == MiB(4));
  // A short out-of-order tail and a disorder starting at the first use must both preserve the credit order.
  for (int i : {2, 0}) {
    Case shuffled = c;
    auto work = w;
    std::swap(shuffled.m.steps[0].uses[i], shuffled.m.steps[0].uses[i + 1]);
    std::swap(work.use_read_bytes[i], work.use_read_bytes[i + 1]);
    const Priced q = price(shuffled, hs, fixed_work({work}));
    CHECK(same_timing(p.t, q.t) && q.sp.hbm_credits.size() == cr.size());
    for (size_t j = 0; j < cr.size(); ++j) {
      const auto& other = q.sp.hbm_credits.at(j);
      CHECK(other.object == cr[j].object && other.mapped_bytes == cr[j].mapped_bytes &&
            same_bits(other.credit_bytes, cr[j].credit_bytes));
    }
  }
  // Dense also in place: 40 MiB leave, 40 MiB cross the link.
  const Priced both = price(mixed_step_case(Keep::host_read, Keep::host_read), hs, fixed_work({w}));
  CHECK(both.wr.steps[0].host_read_bytes == MiB(40));
  CHECK(near(both.t.steps[0].compute_ms, (28.0 / 64.0 + 0.04) + 10.0));
  // Nothing in place: the step is priced as before.
  const Priced none = price(mixed_step_case(Keep::resident), hs, fixed_work({w}));
  CHECK(same_timing(none.t, none.hand) && near(none.t.steps[0].compute_ms, 1.1025));
}

// A prompt pass whose layer reads its cold experts inside its GEMM (no FLYX_COLD_CAP_PASS_GATHER) reads them at the
// pass rate (HardwareSpeeds::pass_expert_read_bytes_per_ms) and its other in-place objects at the mapped one; the walk
// keeps the bytes, the price the time.
void test_pass_rate_prices_expert_reads() {
  HardwareSpeeds hs = clean_hw();
  hs.pass_host_read_bytes_per_ms = 1.0 * kMiB;  // a quarter of the 4 MiB/ms mapped rate
  hs.cold_layer_caps = {0u};
  const StepWorkEstimate w = mixed_step_work(1.0e6);
  const Case c = mixed_step_case(Keep::host_read, Keep::host_read);
  const Priced p = price(c, hs, fixed_work({w}));
  CHECK(p.sp.pass_expert_read_bytes_per_ms.size() == 1 && p.sp.pass_expert_read_bytes_per_ms[0] == 1.0 * kMiB);
  CHECK(p.wr.steps[0].host_read_bytes == MiB(40) && p.wr.steps[0].host_read_expert_bytes == MiB(32));
  // (28 MiB / 64 + 0.04) of kernel, then dense 8 MiB at 4 MiB/ms and expert A's 32 MiB at 1 MiB/ms.
  CHECK(near(p.t.steps[0].compute_ms, (28.0 / 64.0 + 0.04) + 2.0 + 32.0));
  // A layer whose passes copy the experts: both read at the mapped rate, as with no caps at all.
  HardwareSpeeds gather = hs;
  gather.cold_layer_caps = {FLYX_COLD_CAP_PASS_GATHER};
  const Priced g = price(c, gather, fixed_work({w}));
  CHECK(g.sp.pass_expert_read_bytes_per_ms[0] == 0.0 && near(g.t.steps[0].compute_ms, (28.0 / 64.0 + 0.04) + 10.0));
  HardwareSpeeds no_caps = hs;
  no_caps.cold_layer_caps.clear();
  CHECK(same_timing(g.t, price(c, no_caps, fixed_work({w})).t));
}

void test_compute_bound_step_keeps_its_compute() {
  // 3e9 FLOPs at 1e9 FLOP/ms: 3 ms of GEMM over 1.0625 ms of reads. Taking expert A's 32 MiB off device memory moves
  // nothing; the read still adds its 8 ms.
  const HardwareSpeeds hs = clean_hw();
  const StepWorkEstimate w = mixed_step_work(3.0e9);
  const Priced p = price(mixed_step_case(Keep::host_read), hs, fixed_work({w}));
  CHECK(near(p.sp.step_compute_ms[0], 3.04));
  CHECK(same_timing(p.t, p.hand) && near(p.t.steps[0].compute_ms, 3.04 + 8.0));
  // Just past the knee: 1e9 FLOPs (1 ms) against 1.0625 ms of reads. Without A the reads take 0.5625: GEMM binds.
  const StepWorkEstimate knee = mixed_step_work(1.0e9);
  const Priced q = price(mixed_step_case(Keep::host_read), hs, fixed_work({knee}));
  CHECK(near(q.hand.steps[0].compute_ms, 1.1025 + 8.0) && near(q.t.steps[0].compute_ms, 1.04 + 8.0));
}

void test_kv_credit_leaves_the_attention_term() {
  // Attention reads a 16 MiB K/V in place (0.25 ms from device memory, over 0.02 ms of SDPA); the GEMM is 1 ms of
  // FLOPs over 0.25 ms of weights. The K/V credit shortens attention (1.27 -> 1.04 ms); were it taken off the weight
  // term it would change nothing (GEMM binds there).
  Case c;
  const int kv = c.add(ObjectKind::kv_exact, MiB(16), Keep::host_read);
  const int d = c.add(ObjectKind::dense_weights, MiB(16), Keep::resident);
  c.step(StepKind::layer, 512);
  c.use(kv, MiB(16));
  c.use(d, MiB(16));
  StepWorkEstimate w;
  w.attn_flops = 1.0e7;
  w.compute_flops = 1.0e9 + 1.0e7;
  w.kv_read_bytes = double(MiB(16));
  w.weight_read_bytes = double(MiB(16));
  w.launch_count = 2;
  w.use_read_bytes = {double(MiB(16)), double(MiB(16))};
  const Priced p = price(c, clean_hw(), fixed_work({w}));
  CHECK(near(p.sp.step_compute_ms[0], 1.27) && near(p.hand.steps[0].compute_ms, 1.27 + 4.0));
  CHECK(p.sp.hbm_credits.size() == 2 && p.sp.hbm_credits[0].kv && !p.sp.hbm_credits[1].kv);
  CHECK(near(p.t.steps[0].compute_ms, 1.04 + 4.0));
  CHECK(near(p.sp.step_parts[0].price_ms(double(MiB(16)), 0.0), 1.27));  // the wrong term: no change
}

void test_cpu_cold_experts_and_launches_stay() {
  // CPU cold experts (64 MiB at 16 MiB/ms + its 0.045 ms wake) overlap the GPU GEMM term: taking the in-place weights
  // off it leaves the CPU's 4.045 ms in place.
  HardwareSpeeds hs = clean_hw();
  hs.cpu_cold_bytes_per_ms = 16.0 * kMiB;
  Case c;
  const int d = c.add(ObjectKind::dense_weights, MiB(32), Keep::host_read);
  c.step(StepKind::layer, 512);
  c.use(d, MiB(32));
  StepWorkEstimate w;
  w.compute_flops = 1.0e6;
  w.weight_read_bytes = double(MiB(32));
  w.cold_weight_bytes = double(MiB(64));
  w.launch_count = 3;
  w.use_read_bytes = {double(MiB(32))};
  const Priced p = price(c, hs, fixed_work({w}));
  CHECK(near(p.sp.step_compute_ms[0], 4.045 + 0.03));
  CHECK(same_timing(p.t, p.hand));
  // Without the CPU part: everything leaves device memory, the launches stay (3 x 0.01 + 1e-3 ms of GEMM).
  w.cold_weight_bytes = 0.0;
  const Priced q = price(c, hs, fixed_work({w}));
  CHECK(near(q.hand.steps[0].compute_ms, 0.5 + 0.03 + 8.0) && near(q.t.steps[0].compute_ms, 0.001 + 0.03 + 8.0));
}

// ---- The manifest estimator's own split: embed rows, routed experts, sparse K/V ----

void test_manifest_estimator_split() {
  const HardwareSpeeds hs = clean_hw();
  const Case c = mixed_case(Keep::host_read, Keep::host_read, Keep::host_read);
  const Priced p = price(c, hs, {});
  CHECK(p.sp.hbm_unattributed_steps == 0);
  const auto range = [&](size_t s) {
    return std::vector<PrefillStepSpeeds::HbmCredit>(p.sp.hbm_credits.begin() + p.sp.hbm_credit_begin[s],
                                                     p.sp.hbm_credits.begin() + p.sp.hbm_credit_begin[s + 1]);
  };
  // Embed: the estimate counts the whole 64 MiB table; the walk reads the prompt's 1 MiB of rows in place: 1 MiB
  // leaves device memory, not the table.
  const auto embed = range(0);
  CHECK(embed.size() == 2 && embed[0].mapped_bytes == MiB(1) && embed[0].credit_bytes == double(MiB(1)));
  CHECK(embed[1].credit_bytes == 0.0);  // its output rows: activations
  CHECK(p.wr.steps[0].host_read_bytes == MiB(1));
  CHECK(near(p.t.steps[0].compute_ms, p.sp.step_parts[0].price_ms(double(MiB(1)), 0.0) + 0.25));
  CHECK(p.t.steps[0].compute_ms < p.hand.steps[0].compute_ms);
  // Layer (512 rows): the estimate counts the expert's 32 MiB, the walk reads its 8 MiB in place: 8 MiB credit. The
  // exact K/V counts its 4 MiB in place, the 2-bit draft its 2 MiB: 6 MiB off attention.
  const auto layer = range(1);
  double w_credit = 0.0, kv_credit = 0.0;
  uint64_t link = 0;
  for (const auto& x : layer) {
    if (p.wp.keep[size_t(x.object)] != Keep::host_read) continue;
    (x.kv ? kv_credit : w_credit) += x.credit_bytes;
    link += x.mapped_bytes;
  }
  CHECK(link == p.wr.steps[1].host_read_bytes && link == MiB(8) + MiB(4) + MiB(2));
  CHECK(w_credit == double(MiB(8)) && kv_credit == double(MiB(6)));
  CHECK(near(p.t.steps[1].compute_ms, p.sp.step_parts[1].price_ms(w_credit, kv_credit) + 14.0 / 4.0));
  // A decode-width step (<= FLYX_MAX_ROWS rows) counts the expert's in-place bytes: the credit is the same 8 MiB.
  Case narrow = c;
  for (auto& st : narrow.m.steps) st.rows = 16;
  const Priced q = price(narrow, hs, {});
  const auto nl = std::vector<PrefillStepSpeeds::HbmCredit>(q.sp.hbm_credits.begin() + q.sp.hbm_credit_begin[1],
                                                            q.sp.hbm_credits.begin() + q.sp.hbm_credit_begin[2]);
  for (const auto& x : nl) {
    if (q.wp.keep[size_t(x.object)] == Keep::host_read && !x.kv) CHECK(x.credit_bytes == double(MiB(8)));
  }
}

void test_counted_share_caps_the_credit() {
  // An estimate that counts 60% of a routed group (touch share) credits those 19.2 MiB, not the group's 32 MiB of
  // link bytes: the 8 MiB of resident dense weights stay in device memory.
  Case c;
  const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::resident);
  const int e = c.add(ObjectKind::expert_group, MiB(32), Keep::host_read);
  c.step(StepKind::layer, 512);
  c.use(d, MiB(8));
  c.use(e, MiB(32));
  StepWorkEstimate w;
  w.compute_flops = 1.0e6;
  w.weight_read_bytes = double(MiB(8)) + 0.6 * double(MiB(32));
  w.launch_count = 1;
  w.use_read_bytes = {double(MiB(8)), 0.6 * double(MiB(32))};
  const Priced p = price(c, clean_hw(), fixed_work({w}));
  CHECK(p.sp.hbm_credits.size() == 2 && p.sp.hbm_credits[1].mapped_bytes == MiB(32) &&
        p.sp.hbm_credits[1].credit_bytes == 0.6 * double(MiB(32)));
  CHECK(near(p.t.steps[0].compute_ms, 8.0 / 64.0 + 0.01 + 8.0));
}

void test_pieces_follow_the_walk() {
  // Two uses of one 16 MiB weight in a step ([0, 4) and [8, 12) MiB) are one in-place read of their hull (12 MiB, the
  // walk's); the estimate counts 8 MiB, the credit. Two slices of one object are two pieces. A read_in_place sum
  // stands for the piece (the walk's rule), whatever its other uses' ranges.
  Case c;
  const int w = c.add(ObjectKind::dense_weights, MiB(16), Keep::host_read);
  const int s2 = c.add(ObjectKind::dense_weights, MiB(8), Keep::host_read, 2);
  const int ip = c.add(ObjectKind::dense_weights, MiB(8), Keep::host_read);
  c.step(StepKind::layer, 512);
  c.use(w, MiB(4), 0, 0);
  c.use(w, MiB(4), 0, MiB(8));
  c.use(s2, MiB(2), 0, 0, 0);
  c.use(s2, MiB(3), 0, MiB(4), 1);
  c.use(ip, MiB(2), MiB(1), 0);
  c.use(ip, MiB(4), 0, MiB(4));
  const Priced p = price(c, clean_hw(), {});
  CHECK(p.wr.steps[0].host_read_bytes == MiB(12) + MiB(5) + MiB(1));
  const auto& cr = p.sp.hbm_credits;
  CHECK(cr.size() == 3 && cr[0].mapped_bytes == MiB(12) && cr[0].credit_bytes == double(MiB(8)) &&
        cr[1].mapped_bytes == MiB(5) && cr[1].credit_bytes == double(MiB(5)) && cr[2].mapped_bytes == MiB(1) &&
        cr[2].credit_bytes == double(MiB(1)));
  CHECK(near(p.t.steps[0].compute_ms, p.sp.step_parts[0].price_ms(double(MiB(14)), 0.0) + 18.0 / 4.0));
}

void test_activations_are_never_credited() {
  // A row result read in place crosses the link but is no weight or K/V read: the step's price stands.
  Case c;
  const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::resident);
  const int r = c.add(ObjectKind::row_result, MiB(8), Keep::host_read);
  c.step(StepKind::layer, 512);
  c.use(d, MiB(8));
  c.use(r, MiB(8));
  const Priced p = price(c, clean_hw(), {});
  CHECK(p.wr.steps[0].host_read_bytes == MiB(8) && same_timing(p.t, p.hand));
  // An estimate that says it counted the row result is refused, not believed.
  StepWorkEstimate w = estimate_manifest_step_work(c.m, 0, 0);
  w.use_read_bytes[1] = double(MiB(8));
  PrefillStepSpeeds sp;
  std::string err;
  CHECK(!build_step_speeds_from_hardware(c.m, clean_hw(), fixed_work({w}), &sp, &err) &&
        err.find("neither weights nor K/V") != std::string::npos);
}

// ---- What the split cannot see stays priced as before ----

void test_unattributed_estimates_keep_both_reads() {
  // A producer that states no per-use split: the step keeps its device-memory reads and the in-place read is added on
  // top, exactly as before.
  const HardwareSpeeds hs = clean_hw();
  StepWorkEstimate w = mixed_step_work(1.0e6);
  w.use_read_bytes.clear();
  const Priced p = price(mixed_step_case(Keep::host_read), hs, fixed_work({w}));
  CHECK(p.sp.hbm_unattributed_steps == 1 && p.sp.hbm_credit_begin.size() == 2 && p.sp.hbm_credits.empty());
  CHECK(same_timing(p.t, p.hand) && near(p.t.steps[0].compute_ms, 1.1025 + 8.0));
}

void test_hand_filled_and_overwritten_times_stand() {
  const HardwareSpeeds hs = clean_hw();
  const StepWorkEstimate w = mixed_step_work(1.0e6);
  const Case c = mixed_step_case(Keep::host_read);
  Priced p = price(c, hs, fixed_work({w}));
  // A time written over the built one: its parts no longer describe it, so it stands as given.
  PrefillStepSpeeds over = p.sp;
  over.step_compute_ms[0] = 2.0;
  PrefillStepSpeeds over_hand = over;
  over_hand.step_parts.clear();
  over_hand.hbm_credits.clear();
  over_hand.hbm_credit_begin.clear();
  CHECK(same_timing(price_walk_pass(c.m, p.wp, p.wr, over), price_walk_pass(c.m, p.wp, p.wr, over_hand)));
  CHECK(near(price_walk_pass(c.m, p.wp, p.wr, over).steps[0].compute_ms, 10.0));
  // Parts that do not match the steps are an error once a step reads in place.
  PrefillStepSpeeds bad = p.sp;
  bad.hbm_credit_begin.pop_back();
  const PassTiming refused = price_walk_pass(c.m, p.wp, p.wr, bad);
  CHECK(!refused.valid && refused.error.find("step_parts") != std::string::npos);
}

void test_malformed_splits_are_refused() {
  const Case c = mixed_step_case(Keep::host_read);
  auto refused = [&](StepWorkEstimate w, const char* why) {
    PrefillStepSpeeds sp;
    std::string err;
    const bool ok = build_step_speeds_from_hardware(c.m, clean_hw(), fixed_work({w}), &sp, &err);
    if (ok || err.find(why) == std::string::npos) std::fprintf(stderr, "expected refusal '%s', got '%s'\n", why, err.c_str());
    return !ok && err.find(why) != std::string::npos;
  };
  StepWorkEstimate w = mixed_step_work(1.0e6);
  w.use_read_bytes.pop_back();
  CHECK(refused(w, "entries for 4 uses"));
  w = mixed_step_work(1.0e6);
  w.use_read_bytes[1] = -1.0;
  CHECK(refused(w, "negative or not finite"));
  w.use_read_bytes[1] = std::nan("");
  CHECK(refused(w, "negative or not finite"));
  w = mixed_step_work(1.0e6);
  w.use_read_bytes[2] += double(MiB(1));  // 65 MiB stated against 64 counted
  CHECK(refused(w, "more than weight_read_bytes"));
  // K/V stated against no K/V read.
  Case k;
  const int kv = k.add(ObjectKind::kv_exact, MiB(4), Keep::host_read);
  k.step(StepKind::layer, 512);
  k.use(kv, MiB(4));
  StepWorkEstimate kw;
  kw.use_read_bytes = {double(MiB(4))};
  PrefillStepSpeeds sp;
  std::string err;
  CHECK(!build_step_speeds_from_hardware(k.m, clean_hw(), fixed_work({kw}), &sp, &err) &&
        err.find("more than kv_read_bytes") != std::string::npos);
}

// ---- With the other lanes: the read still shares the link, the kernel follows it ----

void test_contended_read_then_the_lighter_kernel() {
  // Step 0 reads its 8 MiB weight in place while pulling step 1's 8 MiB over one 8 MiB/ms link (mapped 8 MiB/ms):
  // both end at 2.0 (R2's sharing, unchanged). Step 0's kernel then runs without its weight bytes (0.01 ms of launch
  // against 0.135 before): 2.01; step 1 (0.135 ms, its weight from device memory) ends at 2.145.
  HardwareSpeeds hs = clean_hw();
  hs.host_read_bytes_per_ms = 8.0 * kMiB;
  Case c;
  const int a = c.add(ObjectKind::dense_weights, MiB(8), Keep::host_read);
  const int b = c.add(ObjectKind::dense_weights, MiB(8), Keep::streamed);
  c.step(StepKind::layer, 512);
  c.use(a, MiB(8));
  c.step(StepKind::layer, 512);
  c.use(b, MiB(8));
  StepWorkEstimate w;
  w.weight_read_bytes = double(MiB(8));
  w.launch_count = 1;
  w.use_read_bytes = {double(MiB(8))};
  const Priced p = price(c, hs, fixed_work({w, w}));
  CHECK(p.wr.steps[0].host_read_bytes == MiB(8) && p.wr.steps[0].pull_for_next.size() == 1);
  CHECK(near(p.t.steps[0].pull_end_ms, 2.0) && near(p.t.steps[0].comp_end_ms, 2.01) &&
        near(p.t.steps[1].comp_end_ms, 2.145) && near(p.t.pass_ms, 2.145));
  CHECK(near(p.hand.steps[0].comp_end_ms, 2.135) && near(p.hand.pass_ms, 2.27));
}

// ---- Seeded random manifests: the credit mirrors the walk, never exceeds what was counted, R2's bounds hold ----

void test_random_manifests() {
  std::mt19937_64 rng(0x6862646d2d72ULL);
  auto pick = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); };
  auto uni = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
  const ObjectKind kinds[] = {ObjectKind::dense_weights, ObjectKind::expert_group, ObjectKind::embed_weights,
                              ObjectKind::kv_exact,      ObjectKind::kv_draft,     ObjectKind::row_result,
                              ObjectKind::recurrent_state};
  int priced = 0, with_reads = 0, credited = 0;
  int bad_mirror = 0, bad_credit = 0, bad_bounds = 0, bad_zero = 0, bad_link = 0, bad_causal = 0;
  for (int it = 0; it < 600; ++it) {
    Case c;
    const int n_obj = pick(1, 10);
    for (int i = 0; i < n_obj; ++i) {
      const ObjectKind k = kinds[pick(0, 6)];
      const int r = pick(0, 9);
      const Keep how = r < 4 ? Keep::host_read : (r < 7 ? Keep::streamed : Keep::resident);
      c.add(k, MiB(uint64_t(pick(1, 16))), how, pick(0, 3) == 0 ? 2 : 1);
    }
    const int n_steps = pick(1, 12);
    for (int s = 0; s < n_steps; ++s) {
      c.step(StepKind::layer, pick(0, 3) == 0 ? pick(1, 16) : pick(17, 2048));
      for (int u = pick(0, 5); u > 0; --u) {
        const int id = pick(0, n_obj - 1);
        const ResourceObject& o = c.m.objects[size_t(id)];
        const uint64_t off = uint64_t(pick(0, int(o.bytes >> 20) - 1)) << 20;
        const uint64_t len = uint64_t(pick(0, int((o.bytes - off) >> 20))) << 20;
        const uint64_t ip = pick(0, 2) == 0 ? uint64_t(pick(1, 4)) << 18 : 0;
        c.use(id, len, ip, off, pick(0, std::max(o.slices, 1) - 1));
      }
    }
    HardwareSpeeds hs = clean_hw();
    hs.gpu_hbm_bytes_per_ms = uni(4.0, 128.0) * kMiB;
    hs.host_read_bytes_per_ms = pick(0, 2) == 0 ? 0.0 : uni(1.0, 16.0) * kMiB;
    hs.gpu_compute_flops_per_ms = uni(1e8, 1e11);
    hs.gemm_anchors.clear();
    PrefillStepSpeeds sp;
    std::string err;
    if (!build_step_speeds_from_hardware(c.m, hs, {}, &sp, &err)) {
      std::fprintf(stderr, "random build refused: %s\n", err.c_str());
      ++bad_credit;
      continue;
    }
    const WalkPlan wp = c.plan(pick(1, 3));
    const WalkResult wr = walk(c.m, wp, {});
    if (!wr.valid) continue;
    PrefillStepSpeeds hand = sp;
    hand.step_parts.clear();
    hand.hbm_credits.clear();
    hand.hbm_credit_begin.clear();
    for (const double cap : {0.0, uni(2.0, 20.0) * kMiB}) {
      sp.host_ddr_bytes_per_ms = hand.host_ddr_bytes_per_ms = cap;
      const PassTiming t = price_walk_pass(c.m, wp, wr, sp);
      const PassTiming h = price_walk_pass(c.m, wp, wr, hand);
      if (!t.valid || !h.valid) continue;
      ++priced;
      if (wr.host_read_total == 0 && !same_timing(t, h)) ++bad_zero;
      if (wr.host_read_total > 0) ++with_reads;
      const double eps = 1e-9 * std::max(1.0, t.pass_ms);
      double prev_end = 0.0;
      for (size_t s = 0; s < t.steps.size(); ++s) {
        const StepTiming& st = t.steps[s];
        if (st.comp_start_ms + eps < prev_end || st.comp_end_ms + eps < st.comp_start_ms) ++bad_causal;
        prev_end = st.comp_end_ms;
        double w_credit = 0.0, kv_credit = 0.0;
        uint64_t link = 0;
        for (size_t i = sp.hbm_credit_begin[s]; i < sp.hbm_credit_begin[s + 1]; ++i) {
          const auto& x = sp.hbm_credits[i];
          if (x.credit_bytes > double(x.mapped_bytes)) ++bad_credit;
          if (wp.keep[size_t(x.object)] != Keep::host_read) continue;
          (x.kv ? kv_credit : w_credit) += x.credit_bytes;
          link += x.mapped_bytes;
        }
        if (link != wr.steps[s].host_read_bytes) ++bad_mirror;
        const auto& parts = sp.step_parts[s];
        if (w_credit > parts.weight_bytes * (1 + 1e-12) || kv_credit > parts.kv_bytes * (1 + 1e-12)) ++bad_credit;
        if (w_credit > 0.0 || kv_credit > 0.0) ++credited;
        const double k = parts.price_ms(w_credit, kv_credit);
        const double floor_ms = parts.floor_ms + std::max(parts.attn_compute_ms, 0.0);
        if (k > parts.priced_ms || k + eps < parts.priced_ms - (w_credit + kv_credit) / parts.hbm_bytes_per_ms ||
            k + eps < floor_ms) {
          ++bad_bounds;
        }
        // The read still takes at least its bytes at the mapped rate (capped), the kernel follows it.
        const double r_map = sp.host_read_bytes_per_ms > 0.0 ? sp.host_read_bytes_per_ms : sp.pcie_h2d_bytes_per_ms;
        const double own = k + double(wr.steps[s].host_read_bytes) / (cap > 0.0 ? std::min(r_map, cap) : r_map);
        if (st.compute_ms + eps < own) ++bad_bounds;
      }
      double h2d_b = 0.0;
      for (const Piece& x : wr.pull_before_first) h2d_b += double(x.bytes);
      for (const StepWalk& sw : wr.steps) {
        for (const Piece& x : sw.pull_for_next) h2d_b += double(x.bytes);
      }
      const double r_map = sp.host_read_bytes_per_ms > 0.0 ? sp.host_read_bytes_per_ms : sp.pcie_h2d_bytes_per_ms;
      const double link_rate = std::max(sp.pcie_h2d_bytes_per_ms, r_map);
      if (t.pass_ms + eps < (h2d_b + double(wr.host_read_total)) / link_rate) ++bad_link;
    }
  }
  std::fprintf(stderr, "random: priced=%d with_reads=%d credited_steps=%d mirror=%d credit=%d bounds=%d zero=%d link=%d "
               "causal=%d\n", priced, with_reads, credited, bad_mirror, bad_credit, bad_bounds, bad_zero, bad_link,
               bad_causal);
  CHECK(priced > 800 && with_reads > 300 && credited > 300);
  CHECK(bad_mirror == 0 && bad_credit == 0 && bad_bounds == 0 && bad_zero == 0 && bad_link == 0 && bad_causal == 0);
}

// ---- The real producer: ExactStepWorkModel (from_desc, make_planner_callback) through speeds and the walk ----
// One attention+MoE visit (K/V 1024 B/token at fp16, 8 experts routed 2) and a head, weights -1: the desc carries
// the geometry, the manifest's uses carry the bytes.  exact_hw is memory-bound, so a credit moves the priced
// kernel, not only the roofline parts behind it.  If estimate_step stopped stating its split, these steps come
// back unattributed and every credit/timing check below fails.

HardwareSpeeds exact_hw() {
  HardwareSpeeds hs = clean_hw();
  hs.gpu_compute_flops_per_ms = 1.0e12;
  hs.gemm_anchors = {{1, 1.0e12}, {1 << 20, 1.0e12}};
  hs.gpu_attn_flops_per_ms = 1.0e12;
  return hs;
}

std::shared_ptr<ExactStepWorkModel> exact_model() {
  std::vector<flyx_block> blocks(3);
  blocks[0].kind = FLYX_BLOCK_ATTN;
  auto& a = blocks[0].attn;
  a.hidden = 256;
  a.n_heads = 4;
  a.n_kv = 4;
  a.head_dim = 64;
  a.q = a.k = a.v = a.o = -1;
  a.norm.w = a.q_norm.w = a.k_norm.w = a.post_norm.w = -1;
  blocks[1].kind = FLYX_BLOCK_MOE;
  auto& m = blocks[1].moe;
  m.hidden = 256;
  m.inter = 64;
  m.n_experts = 8;
  m.top_k = 2;
  m.gate_up = m.gate = m.up = m.down = m.router = -1;
  m.norm.w = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  auto& h = blocks[2].head;
  h.hidden = 256;
  h.vocab = 1000;
  h.vocab_out = 1000;
  h.w = -1;
  h.norm.w = -1;
  flyx_model_desc d{};
  d.hidden = 256;
  d.vocab = 1000;
  d.blocks = blocks.data();
  d.n_blocks = int32_t(blocks.size());
  return ExactStepWorkModel::from_desc(d, {}, flyx::kv_storage::KvFormat::binary16);
}

void state_prefill(Case& c, int64_t pos) {
  c.m.steps.back().pos_begin = pos;
  c.m.steps.back().phase = ManifestPhase::prefill;
}

void layer_visit0(Case& c) {
  c.m.steps.back().visit = 0;
  c.m.steps.back().physical_layer = 0;
}

Priced price_exact(const Case& c, const HardwareSpeeds& hs, const std::shared_ptr<ExactStepWorkModel>& model) {
  const EstimateWorkForStepFn cb = model->make_planner_callback();
  const StepWorkEstimateFn work = [&c, cb](int s, int rows, int64_t ctx) { return cb(c.m, s, rows, ctx); };
  return price(c, hs, work);
}

// The credit price_walk_pass actually applies on step s: credits of its Keep::host_read objects, by lane.
double applied_credit(const Priced& p, size_t s, bool kv) {
  double sum = 0.0;
  for (size_t i = p.sp.hbm_credit_begin[s]; i < p.sp.hbm_credit_begin[s + 1]; ++i) {
    const auto& x = p.sp.hbm_credits[i];
    if (x.kv == kv && p.wp.keep[size_t(x.object)] == Keep::host_read) sum += x.credit_bytes;
  }
  return sum;
}

double credit_of(const Priced& p, size_t s, int object) {
  for (size_t i = p.sp.hbm_credit_begin[s]; i < p.sp.hbm_credit_begin[s + 1]; ++i) {
    if (p.sp.hbm_credits[i].object == object) return p.sp.hbm_credits[i].credit_bytes;
  }
  return 0.0;
}

void test_exact_mixed_weights_only_mapped_leave() {
  const auto model = exact_model();
  CHECK(model && model->valid() && model->visit_count() == 1);
  const HardwareSpeeds hs = exact_hw();
  auto build = [](Keep expert_keep, Keep dense2_keep) {
    Case c;
    const int d_res = c.add(ObjectKind::dense_weights, MiB(8), Keep::resident);
    const int exp = c.add(ObjectKind::expert_group, MiB(32), expert_keep);
    const int d_map = c.add(ObjectKind::dense_weights, MiB(8), dense2_keep);
    const int act = c.add(ObjectKind::row_result, MiB(4), Keep::resident);
    c.step(StepKind::layer, 512);
    layer_visit0(c);
    state_prefill(c, 0);
    c.use(d_res, MiB(8));
    c.use(exp, MiB(32));
    c.use(d_map, MiB(8));
    c.use(act, MiB(4));
    return c;
  };
  const Case c = build(Keep::host_read, Keep::host_read);
  const StepWorkEstimate w = model->estimate_step(c.m, 0, 512, 0);
  // Totals as before (dense 16 MiB + experts touched at 512 rows, K/V geometry over 256 of context); the split
  // states each use's part, the activation's nothing.
  CHECK(w.use_read_bytes.size() == 4 && near(w.weight_read_bytes, double(MiB(48))) &&
        near(w.kv_read_bytes, 1024.0 * 256.0));
  if (w.use_read_bytes.size() == 4) {
    CHECK(w.use_read_bytes[0] == double(MiB(8)) && near(w.use_read_bytes[1], double(MiB(32))) &&
          w.use_read_bytes[2] == double(MiB(8)) && w.use_read_bytes[3] == 0.0);
  }
  const Priced p = price_exact(c, hs, model);
  CHECK(p.sp.hbm_unattributed_steps == 0 && p.wr.steps[0].host_read_bytes == MiB(40));
  CHECK(applied_credit(p, 0, false) == double(MiB(40)) && applied_credit(p, 0, true) == 0.0);
  CHECK(near(p.t.steps[0].compute_ms, p.sp.step_parts[0].price_ms(double(MiB(40)), 0.0) + 10.0));
  CHECK(p.t.steps[0].compute_ms < p.hand.steps[0].compute_ms);
  // The resident dense's 8 MiB stay in device memory: deducting them too would price the kernel lower still.
  CHECK(!near(p.sp.step_parts[0].price_ms(double(MiB(48)), 0.0), p.sp.step_parts[0].price_ms(double(MiB(40)), 0.0)));
  // Zero mapped: the pass is the unmapped price bit for bit, and step_compute_ms is the old formula on the estimate.
  const Case z = build(Keep::resident, Keep::resident);
  const Priced zp = price_exact(z, hs, model);
  const StepWorkEstimate zw = model->estimate_step(z.m, 0, 512, 0);
  CHECK(zp.wr.host_read_total == 0 && zp.sp.hbm_unattributed_steps == 0 && same_timing(zp.t, zp.hand));
  CHECK(same_bits(zp.sp.step_compute_ms[0], old_price(hs, zw, 512)));
}

void test_exact_embed_and_head_split() {
  const auto model = exact_model();
  const HardwareSpeeds hs = exact_hw();
  Case c;
  const int emb = c.add(ObjectKind::embed_weights, MiB(64), Keep::host_read);
  const int r0 = c.add(ObjectKind::row_result, MiB(2), Keep::resident);
  const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::resident);
  const int head = c.add(ObjectKind::head_weights, MiB(24), Keep::host_read);
  c.step(StepKind::embed, 512);
  state_prefill(c, 0);
  c.use(emb, MiB(64), MiB(1));  // the prompt's rows cross the link, not the table
  c.use(r0, MiB(2));
  c.step(StepKind::layer, 512);
  layer_visit0(c);
  state_prefill(c, 0);
  c.use(r0, MiB(2));
  c.use(d, MiB(8));
  c.step(StepKind::head, 512);
  state_prefill(c, 0);
  c.use(r0, MiB(2));
  c.use(head, MiB(24));
  // Embed: the gather (512 rows of 256 fp16) is the one table's entry; head: its use's bytes.
  const StepWorkEstimate e = model->estimate_step(c.m, 0, 512, 0);
  const StepWorkEstimate hd = model->estimate_step(c.m, 2, 512, 0);
  CHECK(e.use_read_bytes.size() == 2 && e.use_read_bytes[0] == 512.0 * 256.0 * 2.0 && e.use_read_bytes[1] == 0.0);
  CHECK(hd.use_read_bytes.size() == 2 && hd.use_read_bytes[0] == 0.0 && hd.use_read_bytes[1] == double(MiB(24)));
  const Priced p = price_exact(c, hs, model);
  CHECK(p.sp.hbm_unattributed_steps == 0);
  CHECK(credit_of(p, 0, emb) == 512.0 * 256.0 * 2.0 && credit_of(p, 2, head) == double(MiB(24)));
  CHECK(near(p.t.steps[0].compute_ms, p.sp.step_parts[0].price_ms(512.0 * 256.0 * 2.0, 0.0) + 0.25) &&
        p.t.steps[0].compute_ms < p.hand.steps[0].compute_ms);
  CHECK(near(p.t.steps[2].compute_ms, p.sp.step_parts[2].price_ms(double(MiB(24)), 0.0) + 6.0) &&
        p.t.steps[2].compute_ms < p.hand.steps[2].compute_ms);
  CHECK(same_bits(p.t.steps[1].compute_ms, p.hand.steps[1].compute_ms));  // the unmapped layer, bit for bit
  // Two tables: the gather cannot be split between them - no split is stated.
  Case two;
  const int ea = two.add(ObjectKind::embed_weights, MiB(64), Keep::host_read);
  const int eb = two.add(ObjectKind::embed_weights, MiB(64), Keep::host_read);
  two.step(StepKind::embed, 512);
  state_prefill(two, 0);
  two.use(ea, MiB(64), MiB(1));
  two.use(eb, MiB(64), MiB(1));
  CHECK(model->estimate_step(two.m, 0, 512, 0).use_read_bytes.empty());
}

void test_exact_kv_attribution_boundary() {
  const auto model = exact_model();
  const HardwareSpeeds hs = exact_hw();
  // Single exact use: the whole counted read (geometry: 1024 B/token over 512 of context), not its 4 MiB span.
  {
    Case c;
    const int kv = c.add(ObjectKind::kv_exact, MiB(4), Keep::host_read);
    const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::resident);
    c.step(StepKind::layer, 512);
    layer_visit0(c);
    state_prefill(c, 256);
    c.use(kv, MiB(4));
    c.use(d, MiB(8));
    const StepWorkEstimate w = model->estimate_step(c.m, 0, 512, 256);
    CHECK(w.use_read_bytes.size() == 2 && w.use_read_bytes[0] == 1024.0 * 512.0 && w.kv_read_bytes == 1024.0 * 512.0);
    const Priced p = price_exact(c, hs, model);
    CHECK(p.sp.hbm_unattributed_steps == 0 && applied_credit(p, 0, true) == 1024.0 * 512.0);
    CHECK(near(p.t.steps[0].compute_ms, p.sp.step_parts[0].price_ms(0.0, 1024.0 * 512.0) + 1.0) &&
          p.t.steps[0].compute_ms < p.hand.steps[0].compute_ms);
  }
  // Several exact uses whose stated reads (2 x 1 MiB) do not sum to the counted read (512 KiB): no split is
  // guessed - the K/V credit is 0 and the step prices as before, link read included on both sides.
  {
    Case c;
    const int k1 = c.add(ObjectKind::kv_exact, MiB(4), Keep::host_read);
    const int k2 = c.add(ObjectKind::kv_exact, MiB(4), Keep::host_read);
    const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::resident);
    c.step(StepKind::layer, 512);
    layer_visit0(c);
    state_prefill(c, 256);
    c.use(k1, MiB(4), MiB(1));
    c.use(k2, MiB(4), MiB(1));
    c.use(d, MiB(8));
    const StepWorkEstimate w = model->estimate_step(c.m, 0, 512, 256);
    CHECK(w.use_read_bytes.size() == 3 && w.use_read_bytes[0] == 0.0 && w.use_read_bytes[1] == 0.0 &&
          w.use_read_bytes[2] == double(MiB(8)));
    const Priced p = price_exact(c, hs, model);
    CHECK(p.sp.hbm_unattributed_steps == 0 && applied_credit(p, 0, true) == 0.0 && same_timing(p.t, p.hand));
  }
  // Several exact uses whose stated reads sum to the counted read (2 x 1 MiB over 2048 of context): each
  // use takes its own stated read.
  {
    Case c;
    const int k1 = c.add(ObjectKind::kv_exact, MiB(2), Keep::host_read);
    const int k2 = c.add(ObjectKind::kv_exact, MiB(2), Keep::host_read);
    const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::resident);
    c.step(StepKind::layer, 512);
    layer_visit0(c);
    state_prefill(c, 1792);
    c.use(k1, MiB(2), MiB(1));
    c.use(k2, MiB(2), MiB(1));
    c.use(d, MiB(8));
    const StepWorkEstimate w = model->estimate_step(c.m, 0, 512, 1792);
    CHECK(w.use_read_bytes.size() == 3 && w.use_read_bytes[0] == double(MiB(1)) &&
          w.use_read_bytes[1] == double(MiB(1)) && w.kv_read_bytes == double(MiB(2)));
    const Priced p = price_exact(c, hs, model);
    CHECK(applied_credit(p, 0, true) == double(MiB(2)) && credit_of(p, 0, k1) == double(MiB(1)) &&
          credit_of(p, 0, k2) == double(MiB(1)));
    CHECK(near(p.t.steps[0].compute_ms, p.sp.step_parts[0].price_ms(0.0, double(MiB(2))) + 0.5) &&
          p.t.steps[0].compute_ms < p.hand.steps[0].compute_ms);
  }
  // Strata: the draft's bytes are counted (plus the capped exact slice), so both take their counted part.
  {
    Case c;
    const int kv = c.add(ObjectKind::kv_exact, MiB(4), Keep::host_read);
    const int dr = c.add(ObjectKind::kv_draft, MiB(1), Keep::host_read);
    const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::resident);
    c.step(StepKind::layer, 512);
    layer_visit0(c);
    state_prefill(c, 256);
    c.use(kv, MiB(4), uint64_t(512) << 10);
    c.use(dr, MiB(1));
    c.use(d, MiB(8));
    const StepWorkEstimate w = model->estimate_step(c.m, 0, 512, 256);
    CHECK(w.kv_read_bytes == 1024.0 * 512.0 + double(MiB(1)) && w.use_read_bytes.size() == 3 &&
          w.use_read_bytes[0] == 1024.0 * 512.0 && w.use_read_bytes[1] == double(MiB(1)));
    const Priced p = price_exact(c, hs, model);
    CHECK(applied_credit(p, 0, true) == 1024.0 * 512.0 + double(MiB(1)) && credit_of(p, 0, dr) == double(MiB(1)));
    CHECK(near(p.t.steps[0].compute_ms,
               p.sp.step_parts[0].price_ms(0.0, 1024.0 * 512.0 + double(MiB(1))) + 1.5 / 4.0) &&
          p.t.steps[0].compute_ms < p.hand.steps[0].compute_ms);
  }
  // A draft the counted read never included (no exact in place): its bytes stay in device memory.
  {
    Case c;
    const int dr = c.add(ObjectKind::kv_draft, MiB(1), Keep::host_read);
    const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::resident);
    c.step(StepKind::layer, 512);
    layer_visit0(c);
    state_prefill(c, 256);
    c.use(dr, MiB(1));
    c.use(d, MiB(8));
    const StepWorkEstimate w = model->estimate_step(c.m, 0, 512, 256);
    CHECK(w.kv_read_bytes == 1024.0 * 512.0 && w.use_read_bytes.size() == 2 && w.use_read_bytes[0] == 0.0);
    const Priced p = price_exact(c, hs, model);
    CHECK(applied_credit(p, 0, true) == 0.0 && same_timing(p.t, p.hand));
  }
}

void test_exact_short_prefill_tail_and_decode_gate() {
  const auto model = exact_model();
  const HardwareSpeeds hs = exact_hw();
  Case c;
  const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::host_read);
  const int e = c.add(ObjectKind::expert_group, MiB(32), Keep::host_read);
  const int act = c.add(ObjectKind::row_result, MiB(4), Keep::resident);
  c.step(StepKind::layer, 8);
  layer_visit0(c);
  state_prefill(c, 1000);  // a stated prefill tail: 8 rows priced as prefill, context 1000 + 4
  c.use(d, MiB(8));
  c.use(e, MiB(32));
  c.use(act, MiB(4));
  const double share8 = 1.0 - std::pow(0.75, 8.0);
  const StepWorkEstimate w = model->estimate_step(c.m, 0, 8, 1000);
  CHECK(w.use_read_bytes.size() == 3 && w.use_read_bytes[0] == double(MiB(8)) &&
        near(w.use_read_bytes[1], double(MiB(32)) * share8) && w.use_read_bytes[2] == 0.0);
  CHECK(w.kv_read_bytes == 1024.0 * 1004.0 && near(w.attn_flops, 4.0 * 8.0 * 4.0 * 64.0 * 1004.0));
  const Priced p = price_exact(c, hs, model);
  const double w_credit = double(MiB(8)) + double(MiB(32)) * share8;
  CHECK(p.sp.hbm_unattributed_steps == 0 && near(applied_credit(p, 0, false), w_credit));
  CHECK(near(p.t.steps[0].compute_ms, p.sp.step_parts[0].price_ms(w_credit, 0.0) + 10.0) &&
        p.t.steps[0].compute_ms < p.hand.steps[0].compute_ms);
  // The same 8 rows unstated price as decode: the totals follow the caller's context and no split is allocated.
  Case dec = c;
  dec.m.steps[0].pos_begin = -1;
  const StepWorkEstimate dw = model->estimate_step(dec.m, 0, 8, 5000);
  CHECK(dw.use_read_bytes.empty() && dw.kv_read_bytes == 1024.0 * 5000.0 &&
        near(dw.weight_read_bytes, w.weight_read_bytes));
}

void test_exact_write_only_and_geometry_get_no_split() {
  const auto model = exact_model();
  // Pure write: the total still counts the use (the pre-scan is unchanged), its entry stays 0.
  {
    Case c;
    const int d = c.add(ObjectKind::dense_weights, MiB(8), Keep::host_read);
    const int act = c.add(ObjectKind::row_result, MiB(4), Keep::resident);
    c.step(StepKind::layer, 512);
    layer_visit0(c);
    state_prefill(c, 0);
    c.use(d, MiB(8));
    c.use(act, MiB(4));
    c.m.steps.back().uses[0].access = Access::write;
    const StepWorkEstimate w = model->estimate_step(c.m, 0, 512, 0);
    CHECK(w.weight_read_bytes == double(MiB(8)) && w.use_read_bytes.size() == 2 && w.use_read_bytes[0] == 0.0 &&
          w.use_read_bytes[1] == 0.0);
  }
  // Geometry only: no weight use counted anything, every entry is 0 (the desc's weights are -1, so its dense
  // geometry is 0 too - a real geometry total would likewise carry no entry).
  {
    Case c;
    const int act = c.add(ObjectKind::row_result, MiB(4), Keep::resident);
    c.step(StepKind::layer, 512);
    layer_visit0(c);
    state_prefill(c, 0);
    c.use(act, MiB(4));
    const StepWorkEstimate w = model->estimate_step(c.m, 0, 512, 0);
    CHECK(w.weight_read_bytes == 0.0 && w.use_read_bytes.size() == 1 && w.use_read_bytes[0] == 0.0);
  }
}

}  // namespace

int main() {
  test_price_step_compute_ms_is_the_old_formula();
  test_zero_in_place_is_bit_identical();
  test_memory_bound_step_mixed_host_and_device();
  test_pass_rate_prices_expert_reads();
  test_compute_bound_step_keeps_its_compute();
  test_kv_credit_leaves_the_attention_term();
  test_cpu_cold_experts_and_launches_stay();
  test_manifest_estimator_split();
  test_counted_share_caps_the_credit();
  test_pieces_follow_the_walk();
  test_activations_are_never_credited();
  test_unattributed_estimates_keep_both_reads();
  test_hand_filled_and_overwritten_times_stand();
  test_malformed_splits_are_refused();
  test_contended_read_then_the_lighter_kernel();
  test_random_manifests();
  test_exact_mixed_weights_only_mapped_leave();
  test_exact_embed_and_head_split();
  test_exact_kv_attribution_boundary();
  test_exact_short_prefill_tail_and_decode_gate();
  test_exact_write_only_and_geometry_get_no_split();
  return flyx::test::finish("hbm_dedupe_test");
}
