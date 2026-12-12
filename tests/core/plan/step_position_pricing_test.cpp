// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step pricing reads the absolute positions a manifest states (ResourceStep::pos_begin / phase; OFFLOAD_REFACTOR R3):
//   * both speed paths, build_step_speeds_from_hardware (HardwareSpeeds) and extract_prefill_step_speeds
//     (SpeedTable), hand each stated prefill step its own position: two chunks x two 4096-row slices read
//     [0, 4096, 8192, 12288] fresh and [65536, 69632, 73728, 77824] after 64K, every visit of a slice alike, and the
//     two paths agree step by step (uneven chunks and slices too);
//   * a manifest that states no position keeps each path's former estimate ([0, 0, 8192, 8192] and
//     [0, 4096, 8192, 12288]), and a stated decode step keeps the caller's context, never the manifest's capacity;
//   * an 8-row stated prefill step is priced as prefill (attention over pos + rows/2, one row of logits) by both
//     estimators, while an 8-row decode step and an unstated 8-row step keep the decode pricing.
// CPU only, synthetic inputs.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/residency_solver.h"
#include "core/plan/speed_table.h"
#include "core/plan/step_work.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::Access;
using interfaces::ManifestPhase;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;

namespace {

bool near(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(1.0, std::abs(b)); }

// One dense weight per visit; steps given as (kind, visit, chunk, slice, rows, pos_begin, phase).
struct StepSpec {
  StepKind kind = StepKind::layer;
  int visit = 0;
  int chunk = 0;
  int slice = 0;
  int rows = 0;
  int64_t pos_begin = -1;
  ManifestPhase phase = ManifestPhase::prefill;
};

ResourceManifest make_manifest(const std::vector<StepSpec>& specs, int visits) {
  ResourceManifest m;
  m.visits = visits;
  std::vector<int> dense;
  for (int v = 0; v < visits; ++v) {
    ResourceObject o;
    o.name = "dense " + std::to_string(v);
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, v};
    o.bytes = 1ull << 20;
    dense.push_back(m.add_object(o));
  }
  ResourceObject head;
  head.name = "head";
  head.kind = ObjectKind::head_weights;
  head.bytes = 1ull << 20;
  const int head_id = m.add_object(head);
  for (const StepSpec& sp : specs) {
    ResourceStep st;
    st.kind = sp.kind;
    st.name = "step";
    st.visit = sp.kind == StepKind::layer ? sp.visit : -1;
    st.physical_layer = st.visit;
    st.chunk = sp.chunk;
    st.slice = sp.slice;
    st.rows = sp.rows;
    st.pos_begin = sp.pos_begin;
    st.phase = sp.phase;
    const int w = sp.kind == StepKind::head ? head_id : dense[size_t(std::max(sp.visit, 0))];
    st.uses.push_back({w, 0, m.objects[size_t(w)].bytes, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);
  }
  return m;
}

// Two chunks x two 4096-row slices of one visit (pos -1: unstated).
ResourceManifest r3_manifest(int64_t base, bool stated) {
  std::vector<StepSpec> specs;
  for (int c = 0; c < 2; ++c) {
    for (int s = 0; s < 2; ++s) {
      specs.push_back({StepKind::layer, 0, c, s, 4096, stated ? base + c * 8192 + s * 4096 : -1});
    }
  }
  return make_manifest(specs, 1);
}

std::vector<int64_t> hardware_path_positions(const ResourceManifest& m) {
  std::vector<int64_t> got(m.steps.size(), -2);
  const plan::StepWorkEstimateFn wfn = [&](int s, int, int64_t ctx_pos) {
    got[size_t(s)] = ctx_pos;
    return plan::estimate_manifest_step_work(m, s, ctx_pos, nullptr);
  };
  plan::PrefillStepSpeeds out;
  std::string err;
  const bool ok = plan::build_step_speeds_from_hardware(m, plan::HardwareSpeeds::conservative_defaults(), wfn, &out,
                                                        &err);
  check(ok, "the HardwareSpeeds path prices the manifest (" + err + ")");
  return got;
}

plan::SpeedTable pcie_only_table() {
  plan::SpeedTable t;
  for (auto dev : {interfaces::WorkStage::Device::pcie_h2d, interfaces::WorkStage::Device::pcie_d2h}) {
    plan::MeasurementSeries s;
    s.varies = plan::MeasurementSeries::Varies::bytes;
    s.batch = plan::BatchKind::single;
    s.device = dev;
    s.host_memory_class = plan::HostMemoryClass::pinned;
    for (double bytes : {1.0e6, 1.0e10}) {
      plan::MeasurementSeries::Point p;
      p.work = bytes;
      p.bytes = bytes;
      p.min_ms = p.max_ms = 0.01 + bytes / 25.0e6;
      p.sample_count = 3;
      s.points.push_back(p);
    }
    std::string diag;
    check(plan::insert_measurement_series(t, s, &diag), "install a PCIe series: " + diag);
  }
  return t;
}

std::vector<int64_t> speed_table_path_positions(const ResourceManifest& m) {
  static const plan::SpeedTable table = pcie_only_table();
  std::vector<int64_t> got(m.steps.size(), -2);
  const plan::StepWorkFn step_work = [&](int s, int, int ctx_pos) -> std::optional<interfaces::LayerWork> {
    got[size_t(s)] = ctx_pos;
    interfaces::LayerWork lw;
    lw.valid = true;  // no GPU stage: the step prices at 0 ms, only its position matters here
    return lw;
  };
  plan::PrefillStepSpeeds out;
  std::string err;
  const bool ok = plan::extract_prefill_step_speeds(m, table, step_work, 25.0e6, std::nullopt, &out, &err);
  check(ok, "the SpeedTable path prices the manifest (" + err + ")");
  return got;
}

std::vector<int64_t> stated_positions(const ResourceManifest& m) {
  std::vector<int64_t> out;
  for (const auto& st : m.steps) out.push_back(st.pos_begin);
  return out;
}

void test_r3_two_chunks_two_slices() {
  for (int64_t base : {int64_t(0), int64_t(65536)}) {
    const ResourceManifest m = r3_manifest(base, /*stated=*/true);
    const std::vector<int64_t> want = {base, base + 4096, base + 8192, base + 12288};
    const std::string tag = base == 0 ? "fresh 2x2" : "64K continuation 2x2";
    check(hardware_path_positions(m) == want, tag + ": the HardwareSpeeds path reads [b, b+4096, b+8192, b+12288]");
    check(speed_table_path_positions(m) == want, tag + ": the SpeedTable path reads [b, b+4096, b+8192, b+12288]");
  }
  // Unstated (a hand-built manifest): each path keeps its former estimate, relative to the request.
  const ResourceManifest legacy = r3_manifest(0, /*stated=*/false);
  check(hardware_path_positions(legacy) == std::vector<int64_t>{0, 0, 8192, 8192},
        "unstated 2x2: the HardwareSpeeds path keeps its chunk starts");
  check(speed_table_path_positions(legacy) == std::vector<int64_t>{0, 4096, 8192, 12288},
        "unstated 2x2: the SpeedTable path keeps its summed slice starts");
}

void test_visits_do_not_accumulate() {
  // Layer-by-layer order: every visit walks the same two slices of one 8192-row chunk after 65536 tokens, plus the
  // embedding first and the head on the last slice.
  std::vector<StepSpec> specs;
  specs.push_back({StepKind::embed, -1, 0, 0, 4096, 65536});
  specs.push_back({StepKind::embed, -1, 0, 1, 4096, 69632});
  for (int v = 0; v < 3; ++v) {
    for (int s = 0; s < 2; ++s) specs.push_back({StepKind::layer, v, 0, s, 4096, 65536 + s * 4096});
  }
  specs.push_back({StepKind::head, -1, 0, 1, 4096, 69632});
  const ResourceManifest m = make_manifest(specs, 3);
  const std::vector<int64_t> want = stated_positions(m);
  const std::vector<int64_t> hw = hardware_path_positions(m);
  const std::vector<int64_t> tab = speed_table_path_positions(m);
  check(hw == want, "multi-visit: the HardwareSpeeds path gives each visit of a slice the slice's position");
  check(tab == want, "multi-visit: the SpeedTable path gives each visit of a slice the slice's position");
}

void test_paths_agree_uneven() {
  // 10000 rows after 777 tokens: chunks of 4096 (slices 1500, 1500, 1096), 4096 (same) and 1808 (1500, 308), plus an
  // 8-row prefill tail chunk of its own.
  std::vector<StepSpec> specs;
  int64_t pos = 777;
  int c = 0;
  for (int chunk_rows : {4096, 4096, 1808, 8}) {
    int s = 0;
    for (int in = 0; in < chunk_rows; in += 1500, ++s) {
      const int rows = std::min(1500, chunk_rows - in);
      for (int v = 0; v < 2; ++v) specs.push_back({StepKind::layer, v, c, s, rows, pos});
      pos += rows;
    }
    ++c;
  }
  const ResourceManifest m = make_manifest(specs, 2);
  const std::vector<int64_t> want = stated_positions(m);
  check(hardware_path_positions(m) == want, "uneven: the HardwareSpeeds path reads every stated position");
  check(speed_table_path_positions(m) == want, "uneven: the SpeedTable path reads every stated position");
  check(m.steps.back().pos_begin == 777 + 10000 && m.steps.back().rows == 8,
        "uneven: the 8-row tail starts where the earlier rows end");
}

void test_decode_keeps_callers_context() {
  // A stated decode round at the manifest's capacity: no speed path prices it there.
  const int64_t capacity_pos = 131072 - 8;
  const ResourceManifest m = make_manifest({{StepKind::layer, 0, 0, 0, 8, capacity_pos, ManifestPhase::decode}}, 1);
  check(hardware_path_positions(m) == std::vector<int64_t>{0}, "decode: the HardwareSpeeds path keeps its own start");
  check(speed_table_path_positions(m) == std::vector<int64_t>{0}, "decode: the SpeedTable path keeps its own start");
  check(plan::step_pricing_position(m.steps[0], 5000) == 5000, "decode: the caller's live context is kept");
  check(!plan::step_prices_as_prefill(m.steps[0], 8), "decode: an 8-row round prices as decode");
}

// A synthetic model for ExactStepWorkModel: a full-attention visit, a 2048-window visit, and a head.
std::shared_ptr<plan::ExactStepWorkModel> work_model(int H, int n_heads, int head_dim, int vocab) {
  static std::vector<flyx_block> blocks(3);
  blocks[0] = {};
  blocks[0].kind = FLYX_BLOCK_ATTN;
  blocks[0].attn.hidden = H;
  blocks[0].attn.n_heads = n_heads;
  blocks[0].attn.n_kv = 2;
  blocks[0].attn.head_dim = head_dim;
  blocks[0].attn.window = 0;
  blocks[0].attn.q = blocks[0].attn.k = blocks[0].attn.v = blocks[0].attn.o = -1;
  blocks[0].attn.norm.w = blocks[0].attn.q_norm.w = blocks[0].attn.k_norm.w = blocks[0].attn.post_norm.w = -1;
  blocks[1] = blocks[0];
  blocks[1].attn.window = 2048;
  blocks[2] = {};
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head.w = -1;
  blocks[2].head.hidden = H;
  blocks[2].head.vocab = vocab;
  blocks[2].head.vocab_out = vocab;
  blocks[2].head.norm.w = -1;
  flyx_model_desc d{};
  d.hidden = H;
  d.vocab = vocab;
  d.blocks = blocks.data();
  d.n_blocks = int32_t(blocks.size());
  return plan::ExactStepWorkModel::from_desc(d, {}, /*kv_fp8=*/false);
}

void test_eight_row_steps() {
  constexpr int H = 256, NH = 4, HD = 64, V = 1000;
  const auto wm = work_model(H, NH, HD, V);
  check(wm && wm->visit_count() == 2, "the synthetic work model has two attention visits");
  // 0: stated prefill tail at 1000; 1: stated decode (capacity position); 2: unstated; 3: windowed prefill tail far
  // out; heads: 4 stated prefill, 5 stated decode, 6 unstated.
  const ResourceManifest m = make_manifest(
      {
          {StepKind::layer, 0, 0, 0, 8, 1000, ManifestPhase::prefill},
          {StepKind::layer, 0, 0, 0, 8, 131064, ManifestPhase::decode},
          {StepKind::layer, 0, 0, 0, 8, -1},
          {StepKind::layer, 1, 0, 0, 8, 100000, ManifestPhase::prefill},
          {StepKind::head, -1, 0, 0, 8, 1000, ManifestPhase::prefill},
          {StepKind::head, -1, 0, 0, 8, 131064, ManifestPhase::decode},
          {StepKind::head, -1, 0, 0, 8, -1},
      },
      2);
  const double per_ctx = 4.0 * 8.0 * double(NH) * double(HD);
  // The speed paths hand estimate_step the stated position on prefill and the caller's context on decode.
  const auto prefill = wm->estimate_step(m, 0, 8, plan::step_pricing_position(m.steps[0], 0));
  check(near(prefill.attn_flops, per_ctx * (1000.0 + 4.0)),
        "8-row prefill: exact attention is priced over pos + rows/2 (1004), not as a decode round");
  const auto decode = wm->estimate_step(m, 1, 8, plan::step_pricing_position(m.steps[1], 5000));
  check(near(decode.attn_flops, per_ctx * 5000.0), "8-row decode: exact attention follows the caller's context");
  const auto legacy = wm->estimate_step(m, 2, 8, 5000);
  check(near(legacy.attn_flops, per_ctx * 5000.0), "8-row unstated: exact attention keeps the decode pricing");
  const auto window = wm->estimate_step(m, 3, 8, plan::step_pricing_position(m.steps[3], 0));
  check(near(window.attn_flops, per_ctx * 2048.0), "8-row windowed prefill: context clamps to the window");
  const double head_row = 2.0 * double(H) * double(V);
  check(near(wm->estimate_step(m, 4, 8, 1000).compute_flops, head_row),
        "8-row prefill head: exact logits for one row");
  check(near(wm->estimate_step(m, 5, 8, 5000).compute_flops, 8.0 * head_row), "8-row decode head: logits for 8 rows");
  check(near(wm->estimate_step(m, 6, 8, 5000).compute_flops, 8.0 * head_row), "8-row unstated head: 8 rows as before");

  // The manifest-only estimator makes the same calls (no K/V uses: its context scale is eff_ctx x 512).
  const double head_bytes = double(1ull << 20) * 1.25;
  check(near(plan::estimate_manifest_step_work(m, 4, 1000).compute_flops, 2.0 * head_bytes),
        "8-row prefill head: the manifest estimator prices one row");
  check(near(plan::estimate_manifest_step_work(m, 5, 5000).compute_flops, 2.0 * 8.0 * head_bytes),
        "8-row decode head: the manifest estimator prices 8 rows");
  const auto mp = plan::estimate_manifest_step_work(m, 0, 1000);
  const auto md = plan::estimate_manifest_step_work(m, 1, 1000);
  check(near(mp.attn_flops, 8.0 * (1000.0 + 4.0) * 512.0), "8-row prefill: the manifest estimator averages the slice");
  check(near(md.attn_flops, 8.0 * 1000.0 * 512.0), "8-row decode: the manifest estimator keeps the context");
}

}  // namespace

int main() {
  test_r3_two_chunks_two_slices();
  test_visits_do_not_accumulate();
  test_paths_agree_uneven();
  test_decode_keeps_callers_context();
  test_eight_row_steps();
  return flyx::test::finish("step_position_pricing_test");
}
