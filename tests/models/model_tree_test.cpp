// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Tests for the nested ModelTree (core/interfaces/model_tree.h), shared op sizing (core/interfaces/op_sizing.h),
// Inkling-2 tree builder & Mode A/Mode B manifest generator (models/inkling2/model_tree.{h,cpp}):
//   * typed ports and per-object valid_bytes(request, step) (including KV ring sink/ring_pad & wrap);
//   * shared op_sizing formulas against backend kernel formulas;
//   * loop-node weight sharing, per-expert packed leaves (group size 1 vs 8), and compute-time hook stub;
//   * node-scoped placement with subtree inheritance and host_compute MoE GPU/CPU splitting;
//   * Mode A: models/inkling2/manifest.cpp delegates to the tree, and its manifests walk, at all four required shapes;
//   * Mode B walk with tools/plans/inkling2-32k-ring2.json and decode group-1 vs group-8 placement.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/hand_plan.h"
#include "core/plan/resource_walk.h"
#include "models/common/model_tree_builder.h"
#include "models/inkling2/manifest.h"
#include "models/inkling2/model_tree.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::Access;
using interfaces::ComputeDevice;
using interfaces::GeneratedManifest;
using interfaces::HiddenVector;
using interfaces::KvCache;
using interfaces::LeafComputeShape;
using interfaces::LeafComputeTime;
using interfaces::ManifestGenOptions;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::Probabilities;
using interfaces::RecurrentState;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepContext;
using interfaces::StepGranularity;
using interfaces::StepKind;
using interfaces::StepUse;
using interfaces::TimeCountedBy;
using interfaces::TokenIds;
using interfaces::TreePlacementRule;
using interfaces::TreePlacementSpec;
using interfaces::WeightBlock;
namespace op_sizing = interfaces::op_sizing;
namespace inkling2 = flyx::models::inkling2;

namespace {

// Convert ResolvedTreePlacement into a plan::WalkPlan (host_compute maps to Keep::host_read for host-backing
// accounting while the generator omits host_compute objects from GPU StepUses so walk() never pulls or PCIe-reads them).
plan::WalkPlan to_walk_plan(const interfaces::ResolvedTreePlacement& rp) {
  plan::WalkPlan wp;
  wp.pull_ahead = rp.pull_ahead;
  wp.hold_between_uses = rp.hold_between_uses;
  wp.keep.reserve(rp.locations.size());
  for (ObjectLocation loc : rp.locations) {
    switch (loc) {
      case ObjectLocation::resident: wp.keep.push_back(plan::Keep::resident); break;
      case ObjectLocation::streamed: wp.keep.push_back(plan::Keep::streamed); break;
      case ObjectLocation::lent: wp.keep.push_back(plan::Keep::lent); break;
      case ObjectLocation::host_read:
      case ObjectLocation::host_compute: wp.keep.push_back(plan::Keep::host_read); break;
    }
  }
  return wp;
}

inkling2::Layout small_layout(bool drafter) {
  inkling2::Layout L;
  L.hidden = 64;
  L.vocab = 100;
  L.core_start = 2;
  L.core_end = 4;
  L.n_passes = 3;
  const int physical = 5;
  L.dense_bytes.assign(size_t(physical), 1000);
  L.expert_bytes.assign(size_t(physical), 16000);
  L.embed_bytes = 5000;
  L.head_bytes = 6000;
  auto visit = [&](int layer, int pass, bool push, int window, int loop) {
    inkling2::VisitShape v;
    v.physical_layer = layer;
    v.pass = pass;
    v.res_push = push;
    v.window = window;
    v.loop_rank = loop;
    v.n_heads = 4;
    v.n_kv = 2;
    v.head_dim = 16;
    v.d_rel = 4;
    v.conv = 4;
    v.n_experts = 16;
    v.top_k = 2;
    v.inter = 32;
    L.visits.push_back(v);
  };
  visit(0, 0, true, 8, 0);
  visit(1, 0, false, 0, 0);
  for (int pass = 0; pass < 3; ++pass) {
    visit(2, pass, true, 8, pass > 0 ? 2 : 0);
    visit(3, pass, false, 0, pass > 0 ? 2 : 0);
  }
  visit(4, 0, true, 0, 0);
  if (drafter) {
    L.taps = {{3, false}, {9, true}};
    L.drafter.present = true;
    L.drafter.hidden = 64;
    L.drafter.n_heads = 4;
    L.drafter.n_kv = 2;
    L.drafter.head_dim = 16;
    L.drafter.inter = 64;
    L.drafter.layers = 2;
    L.drafter.block = 8;
    L.drafter.n_taps = 2;
    L.drafter.vocab_out = 100;
    L.drafter.window = {0, 16};
    L.drafter.parts = {{"drafter shared", 3000, true}, {"drafter layer 0", 2000, false}, {"drafter layer 1", 2000, false}};
  }
  return L;
}

const ModuleNode* find_layer_node(const ModuleNode& node, int physical_layer) {
  if (node.kind == ModuleKind::layer && node.physical_layer == physical_layer) return &node;
  for (const auto& c : node.children) {
    if (const auto* f = find_layer_node(c, physical_layer)) return f;
  }
  return nullptr;
}

const ModuleNode* find_kind_node(const ModuleNode& node, ModuleKind kind) {
  if (node.kind == kind) return &node;
  for (const auto& c : node.children) {
    if (const auto* f = find_kind_node(c, kind)) return f;
  }
  return nullptr;
}

void test_typed_ports_and_valid_bytes() {
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.rows = 32768;
  req.pass_rows = 32768;
  req.sub_rows = 8192;
  req.context = 33280;
  req.kv_fp8 = true;

  StepContext step;
  step.phase = ManifestPhase::prefill;
  step.rows = 8192;
  step.slice = 1;
  step.slice_row_begin = 8192;
  step.pos_begin = 8192;
  step.pos_end = 16384;
  step.is_last_slice = false;

  // TokenIds
  TokenIds toks{0, FLYX_DT_I32};
  check(toks.capacity_bytes(req) == 32768ull * 4, "TokenIds capacity = rows * sizeof(int32)");
  check(toks.valid_bytes(req, step) == 8192ull * 4, "TokenIds valid_bytes = step.rows * sizeof(int32)");

  // HiddenVector
  HiddenVector hv{2304, FLYX_DT_F32};
  check(hv.row_bytes() == 2304ull * 4, "HiddenVector row_bytes = dims * sizeof(float)");
  check(hv.capacity_bytes(req) == 32768ull * 2304 * 4, "HiddenVector capacity = chunk_rows * dims * 4");
  check(hv.valid_bytes(req, step) == 8192ull * 2304 * 4, "HiddenVector valid_bytes = slice rows * dims * 4");
  const auto hv_spans = hv.valid_spans(req, step, true);
  check(hv_spans.size() == 1 && hv_spans[0].offset == 8192ull * 2304 * 4 && hv_spans[0].write_bytes == 8192ull * 2304 * 4,
        "HiddenVector valid_spans tracks slice byte offset");

  // KvCache: global FP8
  KvCache gkv;
  gkv.n_kv = 8;
  gkv.head_dim = 128;
  gkv.window = 0;
  check(gkv.row_bytes(req) == 2ull * 8 * 128 + 2ull * 8 * 4, "Global FP8 KV row = 2*kv_dim + 2*n_kv*4");
  check(gkv.valid_bytes(req, step) == 16384ull * gkv.row_bytes(req),
        "Global KV valid_bytes counts only positions filled so far [0, pos_end)");

  // KvCache: SWA-1024 ring (window 1024 + span 256 -> 1280 slots), with and without sink/ring_pad
  KvCache skv;
  skv.n_kv = 8;
  skv.head_dim = 128;
  skv.window = 1024;
  check(skv.is_ring(req) && skv.total_slots(req) == 1280, "SWA-1024 ring has 1280 slots");
  // When step spans > ring period (8192 + 1023 > 1280), valid_spans must emit ONE non-overlapping span [0, 1280),
  // never two overlapping spans that double-count slots.
  const auto swa_spans = skv.valid_spans(req, step);
  check(swa_spans.size() == 1 && swa_spans[0].offset == 0 && swa_spans[0].bytes == 1280ull * skv.row_bytes(req),
        "SWA full-ring wrap emits one non-overlapping span covering the ring once");

  // SWA ring with sink=4 and ring_pad=2: KvRef::slot_of layout
  KvCache sink_kv = skv;
  sink_kv.sink = 4;
  sink_kv.ring_pad = 2;
  check(sink_kv.total_slots(req) == 1344, "sink=4 pushes round64(4+1024+256) to 1344 slots");
  StepContext short_step = step;
  short_step.rows = 10;
  short_step.pos_begin = 100;
  short_step.pos_end = 110;
  const auto sink_spans = sink_kv.valid_spans(req, short_step);
  check(sink_spans.size() == 2, "sink > 0 emits separate sink span [0, 4) and cyclic span [6, ...)");
  check(sink_spans[0].offset == 0 && sink_spans[0].bytes == 4ull * sink_kv.row_bytes(req),
        "sink span covers [0, sink)");
  check(sink_spans[1].offset == 6ull * sink_kv.row_bytes(req) &&
            sink_spans[1].bytes == 106ull * sink_kv.row_bytes(req),
        "ring span starts after sink + ring_pad = slot 6 and covers 106 positions [4, 110)");

  // RecurrentState (ShortConv): the backend window is FLYX_ROUND_SLOTS rounds of (conv - 1) frames
  // (ShortConvBuf::win, state.cpp), and paged binding requires the object to hold exactly that.
  RecurrentState sc{2 * 1024 + 2 * 2304, 4, FLYX_DT_F32};
  check(sc.capacity_bytes(req) == 3ull * 3 * 6656 * 4,
        "ShortConv state = FLYX_ROUND_SLOTS * (conv - 1) * channels * 4 = 239,616 B");

  // Probabilities
  Probabilities prob{200058, FLYX_DT_F32};
  check(prob.valid_bytes(req, step) == 0, "Prefill probabilities valid_bytes is 0 on non-last slice");
  step.is_last_slice = true;
  check(prob.valid_bytes(req, step) == 200058ull * 4, "Prefill probabilities valid_bytes is 1 * vocab_out * 4 on last slice");

  // WeightBlock read_in_place_bytes
  WeightBlock ew;
  ew.kind = ObjectKind::expert_group;
  ew.bytes = 100000;
  ew.n_experts = 128;
  ew.top_k = 8;
  StepContext dec_step;
  dec_step.phase = ManifestPhase::decode;
  dec_step.rows = 1;
  check(ew.read_in_place_bytes(dec_step) == uint64_t(std::ceil(100000.0 * (8.0 / 128.0))),
        "Decode 1-row expert read_in_place_bytes matches top_k / n_experts");
}

void test_op_sizing_formulas() {
  // GEMM scratch: prefill (>16 rows) includes 24 MiB Q8 parts or 2.25 B/elem bf16 + counters;
  // decode (<=16 rows) has NO 24 MiB Q8 parts and NO abuf (uses round_parts + side_parts ~10 MiB).
  const uint64_t prefill_sc = op_sizing::gemm_scratch_bytes(4096, 2304, true);
  const uint64_t decode_sc = op_sizing::gemm_scratch_bytes(8, 2304, true);
  check(prefill_sc > (24ull << 20), "Prefill Q8 GEMM scratch includes 24 MiB kQ8PartsFloats");
  check(decode_sc > (9ull << 20) && decode_sc < (16ull << 20),
        "Decode GEMM scratch uses round staging (~10-11 MiB), not prefill's 24 MiB q8_parts");

  // Attention split-K partials: 8 splits in prefill (flash capped at 16 rows), 64 splits in decode
  const uint64_t pre_part = op_sizing::rel_attention_partial_bytes(32768, 24, 128, 16, true);
  const uint64_t dec_part = op_sizing::rel_attention_partial_bytes(8, 24, 128, 16, false);
  check(pre_part == 16ull * 24 * 8 * (128 + 2) * 4, "Prefill flash partials cap at 16 rows x 8 splits");
  check(dec_part == 8ull * 24 * 64 * (128 + 2) * 4, "Decode partials use 64 splits (kRoundSplits)");

  // MoE pairs & tasks: sizeof(MoeTask) == 12 (not 16) + 3 class counts, each aligned to 256 B (state.cpp:780,936-939)
  check(op_sizing::moe_pairs_and_tasks_bytes(32768, 8) == 32768ull * 8 * (4 + 12) + 256,
        "MoE pairs & tasks uses sizeof(MoeTask) = 12 + kMoeTaskClasses * 4 (256-byte take() alignment)");

  // MoE NVFP4 W4A4 vs Q8 MMQ staging at 32768 rows (Inkling-2-Mini dims)
  const uint64_t nvfp4_stage = op_sizing::moe_stage_bytes(32768, 2304, 8, 1152, true, FLYX_DT_GGML_NVFP4, false);
  const uint64_t q8_stage = op_sizing::moe_stage_bytes(32768, 2304, 8, 1152, true, FLYX_DT_GGML_Q8_0, false);
  check(nvfp4_stage == op_sizing::moe_a4_stage_bytes(32768 * 8, 1152), "NVFP4 MoE stage matches moe_a4_bytes (325 MiB)");
  check(q8_stage > nvfp4_stage && q8_stage == op_sizing::moe_q8_stage_bytes(32768ull * 8 * 1152),
        "Q8_0 MoE stage matches moe_q8_stage_bytes (396 MiB)");

  // Beside an HC MTP the backend stages GEMM inputs for max(rows, streams) (state.cpp scratch_rows): a 3-row prefix
  // extension of a 4-stream trunk carves 4 rows' GEMM staging in its layers and in a block drafter's context.
  op_sizing::GenericWorkspaceDims hc{};
  hc.hidden = 64;
  hc.k_max = 256;
  hc.proj = 512;
  hc.has_mtp = true;
  hc.hc_streams = 4;
  op_sizing::GenericWorkspaceDims flat = hc;
  flat.hc_streams = 0;
  op_sizing::GenericWorkspaceDims no_mtp = hc;
  no_mtp.has_mtp = false;
  check(op_sizing::scratch_rows(3, hc) == 4 && op_sizing::scratch_rows(5, hc) == 5 &&
            op_sizing::scratch_rows(3, flat) == 3 && op_sizing::scratch_rows(3, no_mtp) == 3,
        "GEMM staging rows: max(rows, HC streams) only beside an MTP");
  const auto staged = [&](int rows) {
    return op_sizing::align_up(op_sizing::gemm_scratch_bytes(rows, hc.k_max, false), op_sizing::kBufferAlignBytes);
  };
  const uint64_t gemm_gap = staged(4) - staged(3);
  check(gemm_gap > 0 && op_sizing::drafter_context_workspace_bytes(3, hc, 0) ==
                            op_sizing::drafter_context_workspace_bytes(3, flat, 0) + gemm_gap,
        "a drafter context beside an HC MTP stages 4 rows' GEMM inputs for a 3-row pass");
  check(op_sizing::generic_workspace_bytes(3, hc, true) > op_sizing::generic_workspace_bytes(3, flat, true) &&
            op_sizing::generic_workspace_bytes(4, hc, true) == op_sizing::generic_workspace_bytes(4, flat, true) &&
            op_sizing::generic_workspace_bytes(3, no_mtp, true) ==
                op_sizing::generic_workspace_bytes(3, [&] { auto d = no_mtp; d.hc_streams = 0; return d; }(), true),
        "a layer's workspace widens only for a pass narrower than the HC streams beside an MTP");
}

void test_tree_structure_and_time_hook() {
  const auto spec = inkling2::spec_from_layout(small_layout(true));
  const ModuleNode tree = inkling2::build_inkling_model_tree(spec);
  check(tree.kind == ModuleKind::model, "root is ModuleKind::model");

  const ModuleNode* loop = find_kind_node(tree, ModuleKind::loop);
  check(loop != nullptr && loop->iterations == 3 && loop->children.size() == 2,
        "core_loop node runs 2 physical layers 3 times");

  const ModuleNode* l2 = find_layer_node(tree, 2);
  check(l2 != nullptr && l2->children.size() == 2, "L2 has Attention + MoE children");
  const ModuleNode& l2_moe = l2->children[1];
  check(l2_moe.kind == ModuleKind::moe && l2_moe.children.size() == 16, "L2 MoE has 16 child Expert leaves");
  uint64_t expected_off = 0;
  bool packed_ok = true;
  for (int e = 0; e < 16; ++e) {
    const auto& exp = l2_moe.children[size_t(e)];
    packed_ok = packed_ok && exp.kind == ModuleKind::expert && exp.expert_index == e &&
                exp.weights[0].packed_group_id == 2 && exp.weights[0].packed_offset == expected_off;
    expected_off += exp.weights[0].bytes;
  }
  check(packed_ok && expected_off == 16000, "all 16 Expert leaves pack contiguously into layer 2's expert VA range");

  // Compute-time hook stub returns unknown
  LeafComputeShape sh;
  sh.rows = 8192;
  sh.context_pos = 0;
  sh.prefill = true;
  const LeafComputeTime t_attn = l2->children[0].estimate_compute_time(sh);
  const LeafComputeTime t_exp = l2_moe.children[0].estimate_compute_time(sh);
  check(t_attn.counted_by == TimeCountedBy::unknown && t_exp.counted_by == TimeCountedBy::unknown,
        "compute-time hook stub returns TimeCountedBy::unknown");
}

void test_subtree_placement_and_host_compute() {
  const auto spec = inkling2::spec_from_layout(small_layout(false));
  const ModuleNode tree = inkling2::build_inkling_model_tree(spec);
  const ModuleNode* l2 = find_layer_node(tree, 2);
  check(l2 != nullptr, "found L2 in CoreLoop");

  // 1. Subtree inheritance: moving layer L2 at pass 1 moves L2's weights AND pass-1 KV/state/outputs,
  //    without dragging pass-0 or pass-2 KV/state/outputs!
  ManifestRequest pre_req;
  pre_req.phase = ManifestPhase::prefill;
  pre_req.rows = 512;
  pre_req.pass_rows = 512;
  pre_req.context = 1024;
  TreePlacementSpec pspec;
  pspec.default_location = ObjectLocation::streamed;
  TreePlacementRule l2_p1;
  l2_p1.node_id = l2->id;
  l2_p1.passes = {1};
  l2_p1.location = ObjectLocation::resident;
  pspec.rules.push_back(l2_p1);

  ManifestGenOptions opts;
  opts.granularity = StepGranularity::layer_visit;
  opts.expert_group_size = 1;
  const GeneratedManifest gen = inkling2::generate_manifest(tree, pre_req, opts, &pspec);

  bool l2_weights_res = false, l2_p0_kv_streamed = false, l2_p1_kv_res = false, l2_p2_kv_streamed = false;
  bool l3_p1_kv_streamed = false;
  for (size_t i = 0; i < gen.manifest.objects.size(); ++i) {
    const auto& o = gen.manifest.objects[i];
    const auto& pr = gen.provenance[i];
    const auto loc = gen.placement.locations[i];
    if (o.kind == ObjectKind::dense_weights && pr.physical_layer == 2) l2_weights_res = (loc == ObjectLocation::resident);
    if (o.kind == ObjectKind::kv_exact && pr.physical_layer == 2 && pr.pass == 0)
      l2_p0_kv_streamed = (loc == ObjectLocation::streamed);
    if (o.kind == ObjectKind::kv_exact && pr.physical_layer == 2 && pr.pass == 1)
      l2_p1_kv_res = (loc == ObjectLocation::resident);
    if (o.kind == ObjectKind::kv_exact && pr.physical_layer == 2 && pr.pass == 2)
      l2_p2_kv_streamed = (loc == ObjectLocation::streamed);
    if (o.kind == ObjectKind::kv_exact && pr.physical_layer == 3 && pr.pass == 1)
      l3_p1_kv_streamed = (loc == ObjectLocation::streamed);
  }
  check(l2_weights_res && l2_p1_kv_res && l2_p0_kv_streamed && l2_p2_kv_streamed && l3_p1_kv_streamed,
        "node rule on L2 at pass 1 moves L2 weights + pass-1 KV without dragging pass-0/2 or L3");

  // 2. Decode MoE split with host_compute at group_size = 1 (keep hot experts 0..3 resident on GPU,
  //    compute cold experts 4..15 on CPU via host_compute): walk() must NOT pull or PCIe-read cold experts!
  ManifestRequest dec_req;
  dec_req.phase = ManifestPhase::decode;
  dec_req.round_rows = 4;
  dec_req.context = 1024;

  TreePlacementSpec dec_place;
  dec_place.default_location = ObjectLocation::resident;
  // Cold experts -> host_compute (CPU)
  TreePlacementRule all_exp_cpu;
  all_exp_cpu.object_kind = ObjectKind::expert_group;
  all_exp_cpu.location = ObjectLocation::host_compute;
  dec_place.rules.push_back(all_exp_cpu);
  // Hot experts 0, 1, 2, 3 -> resident on GPU
  TreePlacementRule hot_exp_gpu;
  hot_exp_gpu.object_kind = ObjectKind::expert_group;
  hot_exp_gpu.experts = {0, 1, 2, 3};
  hot_exp_gpu.location = ObjectLocation::resident;
  dec_place.rules.push_back(hot_exp_gpu);

  ManifestGenOptions leaf_g1;
  leaf_g1.granularity = StepGranularity::leaf;
  leaf_g1.expert_group_size = 1;
  const GeneratedManifest dec_gen = inkling2::generate_manifest(tree, dec_req, leaf_g1, &dec_place);

  int split_moe_steps = 0;
  for (size_t s = 0; s < dec_gen.manifest.steps.size(); ++s) {
    const auto& st = dec_gen.manifest.steps[s];
    const auto& sp = dec_gen.step_splits[s];
    if (st.name.find(" moe") != std::string::npos) {
      ++split_moe_steps;
      check(sp.device == ComputeDevice::split_gpu_cpu, "MoE step with 4 GPU + 12 CPU experts is split_gpu_cpu");
      check(sp.cpu_objects.size() == 12, "MoE step lists 12 cold experts in cpu_objects");
      check(sp.cpu_weight_bytes == 12000, "cpu_weight_bytes sums the 12 cold experts");
      check(sp.row_handoff_bytes == 2ull * 4 * 64 * 4, "row_handoff_bytes = 2 * rows * hidden * 4");
      // Verify NO cpu_object appears in GPU StepUses
      std::set<int> cpu_set(sp.cpu_objects.begin(), sp.cpu_objects.end());
      bool leaked_to_gpu = false;
      for (const auto& u : st.uses) leaked_to_gpu |= cpu_set.count(u.object) > 0;
      check(!leaked_to_gpu, "host_compute experts are excluded from GPU StepUses");
    }
  }
  check(split_moe_steps == 9, "all 9 MoE leaf steps split GPU/CPU cleanly");

  const auto wr = plan::walk(dec_gen.manifest, to_walk_plan(dec_gen.placement));
  check(wr.valid, "walk() accepts host_compute split manifest");
  check(wr.h2d_total == 0 && wr.host_read_total == 0,
        "walk() pulls 0 bytes and bills 0 GPU PCIe host_read bytes for host_compute cold experts");
  uint64_t total_weight_host = 0;
  for (const auto& o : dec_gen.manifest.objects) {
    if (o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::expert_group ||
        o.kind == ObjectKind::embed_weights || o.kind == ObjectKind::head_weights ||
        o.kind == ObjectKind::drafter_weights) {
      total_weight_host += o.bytes;
    }
  }
  // Unified host-copy rule: session-resident weights (hot experts + dense + embed + head, no other-phase
  // eviction) get NO host copy, while host_compute cold experts require host backing (counted under needs_host).
  check(wr.host_bytes_ever_needed >= 5ull * 12000 && wr.host_bytes_ever_needed < total_weight_host,
        "walk() accounts for host RAM of host_compute experts while omitting un-evicted resident weights");
}

void test_mode_a_synthetic() {
  const auto L = small_layout(true);
  const auto spec = inkling2::spec_from_layout(L);
  const ModuleNode tree = inkling2::build_inkling_model_tree(spec);

  struct Case {
    const char* name;
    ManifestRequest req;
  };
  std::vector<Case> cases;
  {
    ManifestRequest r;
    r.phase = ManifestPhase::prefill;
    r.order = ManifestOrder::layer_by_layer;
    r.rows = 32768;
    r.pass_rows = 32768;
    r.sub_rows = 8192;
    r.context = 33280;
    cases.push_back({"32768_lbl_sub8192", r});
  }
  {
    ManifestRequest r;
    r.phase = ManifestPhase::prefill;
    r.order = ManifestOrder::layer_by_layer;
    r.rows = 32768;
    r.pass_rows = 32768;
    r.sub_rows = 32768;
    r.context = 33280;
    cases.push_back({"32768_lbl_sub32768", r});
  }
  {
    ManifestRequest r;
    r.phase = ManifestPhase::prefill;
    r.order = ManifestOrder::pass_by_pass;
    r.rows = 32768;
    r.pass_rows = 4096;
    r.context = 33280;
    cases.push_back({"32768_pbp_4096", r});
  }
  {
    ManifestRequest r;
    r.phase = ManifestPhase::decode;
    r.round_rows = 8;
    r.context = 33280;
    r.speculation = true;
    cases.push_back({"decode_8_spec", r});
  }

  ManifestGenOptions mode_a;
  mode_a.granularity = StepGranularity::layer_visit;
  mode_a.expert_group_size = 8;
  mode_a.per_layer_moe_stage_dtype = false;
  for (const auto& c : cases) {
    const ResourceManifest from_entry = inkling2::build_manifest(L, c.req);
    const GeneratedManifest from_tree = inkling2::generate_manifest(tree, c.req, mode_a);
    check(from_entry.objects.size() == from_tree.manifest.objects.size() &&
              from_entry.steps.size() == from_tree.manifest.steps.size(),
          std::string("manifest.cpp entry point delegates solely to tree on ") + c.name);
    const auto wr = plan::walk(from_entry, plan::floor_plan(from_entry));
    check(wr.valid, std::string("walk() valid on Mode A synthetic ") + c.name);
  }
}

void test_mode_b_and_group1_synthetic(const std::string& plans_dir) {
  std::string err;
  plan::HandPlan ring2;
  check(plan::load_hand_plan_file(plans_dir + "/inkling2-32k-ring2.json", &ring2, &err),
        "load inkling2-32k-ring2.json (" + err + ")");
  ManifestRequest base;
  base.context = 33280;
  const ManifestRequest ring_req = plan::hand_plan_request(ring2, base);

  const auto spec = inkling2::spec_from_layout(small_layout(false));
  const ModuleNode tree = inkling2::build_inkling_model_tree(spec);

  ManifestGenOptions opt_a8{StepGranularity::layer_visit, 8};
  ManifestGenOptions opt_b8{StepGranularity::leaf, 8};
  ManifestGenOptions opt_b1{StepGranularity::leaf, 1};
  const auto ga8 = inkling2::generate_manifest(tree, ring_req, opt_a8);
  const auto gb8 = inkling2::generate_manifest(tree, ring_req, opt_b8);
  const auto gb1 = inkling2::generate_manifest(tree, ring_req, opt_b1);

  check(gb8.manifest.steps.size() == 1 + 9 * 2 + 1, "Mode B emits embed + 9*(attn+moe) + head = 20 steps");
  check(gb1.manifest.steps.size() == gb8.manifest.steps.size(), "group size 1 has same step count as group size 8");

  plan::WalkPlan wp_a8, wp_b8, wp_b1;
  check(plan::build_hand_plan_walk(ring2, ga8.manifest, &wp_a8, &err), "ring2 builds on Mode A g8");
  check(plan::build_hand_plan_walk(ring2, gb8.manifest, &wp_b8, &err), "ring2 builds on Mode B g8");
  check(plan::build_hand_plan_walk(ring2, gb1.manifest, &wp_b1, &err), "ring2 builds on Mode B g1");

  plan::WalkOptions wo;
  wo.detail = true;
  const auto wr_a8 = plan::walk(ga8.manifest, wp_a8, wo);
  const auto wr_b8 = plan::walk(gb8.manifest, wp_b8, wo);
  const auto wr_b1 = plan::walk(gb1.manifest, wp_b1, wo);
  check(wr_a8.valid && wr_b8.valid && wr_b1.valid, "ring2 walks valid for Mode A, Mode B g8, Mode B g1");
  check(wr_b8.peak_bytes == wr_b1.peak_bytes, "Mode B g1 logical byte peak equals Mode B g8");
  check(wr_b8.peak_bytes < wr_a8.peak_bytes, "Mode B peak is strictly lower than Mode A on ring-2");

  // Verify Mode B never holds two layers' experts live at once.
  uint64_t max_live_experts_b = 0;
  for (const auto& st : wr_b8.steps) {
    uint64_t exp_live = 0;
    for (const auto& item : st.live)
      if (item.object >= 0 && item.kind == ObjectKind::expert_group) exp_live += item.bytes;
    max_live_experts_b = std::max(max_live_experts_b, exp_live);
  }
  check(max_live_experts_b == 16000, "Mode B holds at most one layer's experts (16000 B) live at any step");

  // Verify ResourceObject::expert_first and expert_count for group sizes 1, 8, and non-divisor 6 (16 experts/layer).
  auto check_expert_ranges = [&](const ResourceManifest& m, uint32_t g, const std::string& label) {
    std::map<int, std::vector<std::pair<uint32_t, uint32_t>>> by_layer;
    bool non_experts_zero = true;
    for (const auto& o : m.objects) {
      if (o.kind == ObjectKind::expert_group) {
        by_layer[o.owner.index].push_back({o.expert_first, o.expert_count});
      } else {
        non_experts_zero = non_experts_zero && o.expert_first == 0 && o.expert_count == 0;
      }
    }
    check(non_experts_zero, label + ": non-expert objects have expert_first == 0 && expert_count == 0");
    bool ranges_ok = (by_layer.size() == 5);
    for (const auto& [layer, spans] : by_layer) {
      uint32_t expected_first = 0;
      for (const auto& [first, count] : spans) {
        const uint32_t want_count = std::min<uint32_t>(g, 16u - expected_first);
        if (first != expected_first || count != want_count) ranges_ok = false;
        expected_first += count;
      }
      if (expected_first != 16u) ranges_ok = false;
    }
    check(ranges_ok, label + ": every layer's expert_group objects cover [0, 16) via expert_first/expert_count");
  };
  check_expert_ranges(ga8.manifest, 8u, "Mode A g=8");
  check_expert_ranges(gb8.manifest, 8u, "Mode B g=8");
  check_expert_ranges(gb1.manifest, 1u, "Mode B g=1");
  ManifestGenOptions opt_b6{StepGranularity::leaf, 6};
  check_expert_ranges(inkling2::generate_manifest(tree, ring_req, opt_b6).manifest, 6u, "Mode B g=6 (partial tail)");
}

void test_kv_slot_size_matches_backend_layout() {
  // Verify every KV object's per-plane slot size matches the CUDA backend's KvBuf layout
  // (row_all = n_kv * head_dim * (fp8 ? 1 : 2) + (fp8 ? n_kv * 4 : 0), backends/cuda/runtime/paged/bind_kv.cpp)
  // for BOTH kv_fp8=true and kv_fp8=false, across global layers, sliding-window layers, and drafter layers.
  auto check_layout = [](const inkling2::Layout& L, const char* tag) {
    const auto spec = inkling2::spec_from_layout(L);
    const ModuleNode tree = inkling2::build_inkling_model_tree(spec);
    for (bool kv_fp8 : {true, false}) {
      ManifestRequest req;
      req.phase = ManifestPhase::prefill;
      req.rows = 1024;
      req.pass_rows = 1024;
      req.context = 4096;
      req.kv_fp8 = kv_fp8;
      req.speculation = L.drafter.present;
      ManifestGenOptions opts;
      opts.granularity = StepGranularity::layer_visit;
      const GeneratedManifest gen = inkling2::generate_manifest(tree, req, opts);
      int target_global_checked = 0, target_window_checked = 0, drafter_checked = 0;
      for (size_t i = 0; i < gen.manifest.objects.size(); ++i) {
        const auto& o = gen.manifest.objects[i];
        if (o.kind != ObjectKind::kv_exact) continue;
        if (o.owner.kind == OwnerKind::visit) {
          const auto& vs = L.visits[size_t(o.owner.index)];
          // RelAttnBlock honors req.kv_fp8 on BOTH global and sliding-window layers (bind.cpp:132,1050).
          const uint64_t plane_row = uint64_t(vs.n_kv) * uint64_t(vs.head_dim) * (kv_fp8 ? 1u : 2u);
          const uint64_t scale_row = kv_fp8 ? uint64_t(vs.n_kv) * sizeof(float) : 0u;
          const uint64_t slot_bytes = plane_row + scale_row;
          check(slot_bytes > 0 && (o.bytes % slot_bytes) == 0,
                std::string(tag) + " kv_fp8=" + (kv_fp8 ? "1" : "0") + " " + o.name +
                    " bytes is an exact multiple of backend slot_bytes=" + std::to_string(slot_bytes));
          if (vs.window > 0) ++target_window_checked;
          else ++target_global_checked;
        } else if (o.name.find("drafter K/V") == 0) {
          // Drafter KV stays binary16 regardless of req.kv_fp8 (bind.cpp:1310).
          const uint64_t slot_bytes = 2ull * uint64_t(L.drafter.n_kv) * uint64_t(L.drafter.head_dim) * 2u;
          check(slot_bytes > 0 && (o.bytes % slot_bytes) == 0,
                std::string(tag) + " kv_fp8=" + (kv_fp8 ? "1" : "0") + " " + o.name +
                    " drafter KV stays bf16 (slot_bytes=" + std::to_string(slot_bytes) + ")");
          ++drafter_checked;
        }
      }
      check(target_global_checked > 0 && target_window_checked > 0,
            std::string(tag) + " checked both global and window KV planes");
      if (L.drafter.present) check(drafter_checked > 0, std::string(tag) + " checked drafter KV");
    }
  };

  check_layout(small_layout(true), "synthetic");

  // Also check Inkling-2-Mini production dimensions (n_kv=8, head_dim=128, window=1024):
  // window K/V plane slot must be 1056 B (fp8) and 2048 B (bf16), with 1280 ring slots at ctx=33280.
  KvCache mini_swa;
  mini_swa.n_kv = 8;
  mini_swa.head_dim = 128;
  mini_swa.window = 1024;
  mini_swa.allow_fp8 = true;
  ManifestRequest r32;
  r32.rows = 32768;
  r32.pass_rows = 32768;
  r32.context = 33280;
  r32.kv_fp8 = true;
  check(mini_swa.uses_fp8(r32), "Inkling-2-Mini SWA-1024 cache uses FP8 when req.kv_fp8=true");
  check(mini_swa.row_bytes(r32) == 2ull * 1056, "Inkling-2-Mini SWA-1024 FP8 K+V row is 2 * 1056 B");
  check(mini_swa.capacity_bytes(r32) / 2 == 1280ull * 1056,
        "Inkling-2-Mini SWA-1024 FP8 plane is 1280 * 1056 = 1351680 B");
  r32.kv_fp8 = false;
  check(!mini_swa.uses_fp8(r32), "Inkling-2-Mini SWA-1024 cache uses BF16 when req.kv_fp8=false");
  check(mini_swa.row_bytes(r32) == 2ull * 2048, "Inkling-2-Mini SWA-1024 BF16 K+V row is 2 * 2048 B");
  check(mini_swa.capacity_bytes(r32) / 2 == 1280ull * 2048,
        "Inkling-2-Mini SWA-1024 BF16 plane is 1280 * 2048 = 2621440 B");
}

void test_generic_hybrid_gdn_attn_tree_and_op_sizing() {
  // Verify ModelTreeBuilder + generate_tree_manifest(hooks=nullptr) on a Qwen3.5/Qwen3.8-style hybrid
  // 3xGDN + 1xGlobalAttn linear-residual architecture, plus generic_workspace_bytes decode-once & split-KV sizing.
  op_sizing::GenericWorkspaceDims ws{};
  ws.hidden = 5120;
  ws.k_max = 17408;
  ws.proj = 2 * 17408;
  ws.act = 17408;
  ws.q = 24 * 256;
  ws.gdn_o = 48 * 128;
  ws.n_heads = 24;
  ws.head_dim = 256;
  ws.gdn_nk = 16;
  ws.gdn_nv = 48;
  ws.gdn_dk = 128;
  ws.gdn_dv = 128;
  ws.q8_parts = true;
  ws.has_global_attn = true;
  check(op_sizing::decode_once_sub(FLYX_DT_GGML_IQ3_XXS) == 32, "IQ3_XXS decode-once sub-block is 32");
  check(op_sizing::decode_once_sub(FLYX_DT_GGML_IQ2_S) == 16, "IQ2_S decode-once sub-block is 16");
  check(op_sizing::decode_once_sub(FLYX_DT_GGML_Q4_K) == 0, "Q4_K has no decode-once weight staging");
  const uint64_t ws_no_do = op_sizing::generic_workspace_bytes(16384, ws, /*prefill=*/true);
  ws.decode_once_codes_bytes = 34816ull * 5120ull;
  ws.decode_once_scales_bytes = 34816ull * (5120ull / 16ull) * sizeof(float);
  const uint64_t ws_with_do = op_sizing::generic_workspace_bytes(16384, ws, /*prefill=*/true);
  check(ws_with_do == ws_no_do + ws.decode_once_codes_bytes + ws.decode_once_scales_bytes,
        "generic_workspace_bytes adds exact decode-once codes + scales staging for prefill (>16 rows)");
  const uint64_t ws_dec = op_sizing::generic_workspace_bytes(1, ws, /*prefill=*/false);
  op_sizing::GenericWorkspaceDims ws_dec_no_do = ws;
  ws_dec_no_do.decode_once_codes_bytes = 0;
  ws_dec_no_do.decode_once_scales_bytes = 0;
  check(ws_dec == op_sizing::generic_workspace_bytes(1, ws_dec_no_do, /*prefill=*/false),
        "generic_workspace_bytes omits decode-once staging on decode rows (<=16)");

  auto layer_ws_fn = [ws](int rows, bool prefill) -> std::vector<interfaces::WorkspaceOp> {
    const uint64_t b = op_sizing::generic_workspace_bytes(rows, ws, prefill);
    return {{"layer workspace", b, {{"layer workspace", b}}}};
  };

  flyx::models::common::ModelTreeBuilder tb;
  ModuleNode root = tb.make_node("qwen35_synth", ModuleKind::model);
  root.dims.hidden = 5120;
  root.children.push_back(tb.make_embed(5120, 248320, 300ull << 20, FLYX_DT_GGML_Q4_K,
                                        [](int, bool) -> std::vector<interfaces::WorkspaceOp> { return {}; }));
  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = 5120;
  for (int p = 0; p < 4; ++p) {
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = 5120;
    if (p < 3) {
      ModuleNode g = tb.make_node(lp + ".gdn", ModuleKind::gdn, p);
      g.dims.hidden = 5120;
      g.dims.gdn_nk = 16;
      g.dims.gdn_nv = 48;
      g.dims.gdn_dk = 128;
      g.dims.gdn_dv = 128;
      g.dims.gdn_conv = 4;
      WeightBlock wb;
      wb.name = lp + " gdn dense";
      wb.kind = ObjectKind::dense_weights;
      wb.bytes = 50ull << 20;
      g.weights.push_back(std::move(wb));
      g.scratch_fn = layer_ws_fn;
      layer.children.push_back(std::move(g));
    } else {
      ModuleNode a = tb.make_node(lp + ".attn", ModuleKind::attention, p);
      a.dims.hidden = 5120;
      a.dims.n_heads = 24;
      a.dims.n_kv = 4;
      a.dims.head_dim = 256;
      WeightBlock wb;
      wb.name = lp + " attn dense";
      wb.kind = ObjectKind::dense_weights;
      wb.bytes = 60ull << 20;
      a.weights.push_back(std::move(wb));
      KvCache kv{};
      kv.n_kv = 4;
      kv.head_dim = 256;
      kv.window = 0;
      flyx::models::common::ModelTreeBuilder::add_kv_states(a, kv, /*attach_rebuildable_draft_2bit=*/true);
      a.scratch_fn = layer_ws_fn;
      layer.children.push_back(std::move(a));
    }
    ModuleNode mlp = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
    mlp.dims.hidden = 5120;
    mlp.dims.inter = 17408;
    WeightBlock mwb;
    mwb.name = lp + " mlp dense";
    mwb.kind = ObjectKind::dense_weights;
    mwb.bytes = 90ull << 20;
    mlp.weights.push_back(std::move(mwb));
    mlp.scratch_fn = layer_ws_fn;
    layer.children.push_back(std::move(mlp));
    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));
  root.children.push_back(tb.make_head(5120, 248320, 350ull << 20, /*tied=*/false, 0, true, FLYX_DT_GGML_Q6_K));

  // 1) Prefill pass-by-pass with zero custom hooks
  ManifestRequest pbp;
  pbp.phase = ManifestPhase::prefill;
  pbp.order = ManifestOrder::pass_by_pass;
  pbp.rows = 1024;
  pbp.pass_rows = 1024;
  pbp.context = 4096;
  pbp.kv_fp8 = true;
  const GeneratedManifest gm_pbp = flyx::models::common::generate_tree_manifest(root, pbp, {}, nullptr, nullptr);
  check(gm_pbp.manifest.visits == 4 && gm_pbp.manifest.steps.size() == 6,
        "hybrid GDN+Attn pbp emits embed + 4 layers + head = 6 steps");
  int kv_objs = 0;
  for (const auto& o : gm_pbp.manifest.objects) {
    if (o.kind == ObjectKind::kv_exact) {
      check(o.owner.kind == OwnerKind::visit && o.owner.index == 3,
            "KV objects bind only to attention visit 3 (not GDN visits 0..2)");
      ++kv_objs;
    }
  }
  check(kv_objs == 2, "single attention layer emits exactly 2 split KV plane objects (K and V)");
  check(plan::walk(gm_pbp.manifest, plan::floor_plan(gm_pbp.manifest)).valid, "hybrid GDN+Attn pbp walk valid");

  // 2) Prefill layer-by-layer (2 slices): linear-residual model emits StepKind::head ONLY on the last slice.
  ManifestRequest lbl = pbp;
  lbl.order = ManifestOrder::layer_by_layer;
  lbl.rows = 4096;
  lbl.pass_rows = 4096;
  lbl.sub_rows = 2048;
  lbl.context = 8192;
  const GeneratedManifest gm_lbl = flyx::models::common::generate_tree_manifest(root, lbl, {}, nullptr, nullptr);
  int head_steps = 0;
  int head_slice = -1;
  for (const auto& st : gm_lbl.manifest.steps) {
    if (st.kind == StepKind::head) {
      ++head_steps;
      head_slice = st.slice;
    }
  }
  check(head_steps == 1 && head_slice == 1,
        "linear-residual lbl emits StepKind::head only on the last slice (slice 1 of 2)");
  check(plan::walk(gm_lbl.manifest, plan::floor_plan(gm_lbl.manifest)).valid, "hybrid GDN+Attn lbl walk valid");

  // 3) Decode round
  ManifestRequest dec;
  dec.phase = ManifestPhase::decode;
  dec.round_rows = 1;
  dec.context = 8192;
  dec.kv_fp8 = true;
  const GeneratedManifest gm_dec = flyx::models::common::generate_tree_manifest(root, dec, {}, nullptr, nullptr);
  check(gm_dec.manifest.steps.size() == 6, "hybrid GDN+Attn decode emits 6 steps");
  check(plan::walk(gm_dec.manifest, plan::floor_plan(gm_dec.manifest)).valid, "hybrid GDN+Attn decode walk valid");
}

// The embedding table read outside the embedding step (WeightBlock::embed_read / context_embed_read: a tied head, a
// drafter's token gather or tied pick): every step that reads it names the one embed object, once, with the rows it
// gathers or the whole table; the objects and every other use are the unflagged tree's (no copy, no bytes added); a
// drafter context that reads no table (DFlash2's) names none; and under a floor plan the table is on the card at every
// step that names it.
void test_shared_embed_reads() {
  using interfaces::EmbedRead;
  constexpr int kH = 64, kVocab = 1000, kBlock = 4;
  constexpr uint64_t kRow = 128, kEmbed = kRow * kVocab;  // the table's vocab_rows rows
  const auto no_ws = [](int, bool) -> std::vector<interfaces::WorkspaceOp> { return {}; };
  struct Reads {
    EmbedRead head = EmbedRead::none, round = EmbedRead::none, context = EmbedRead::none;
  };
  const auto build = [&](Reads r) {
    flyx::models::common::ModelTreeBuilder tb;
    ModuleNode root = tb.make_node("embed_reads", ModuleKind::model);
    root.dims.hidden = kH;
    root.children.push_back(tb.make_embed(kH, kVocab, kEmbed, FLYX_DT_BF16, no_ws));
    ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
    for (int p = 0; p < 2; ++p) {
      ModuleNode layer = tb.make_node("L" + std::to_string(p), ModuleKind::layer, p);
      ModuleNode mlp = tb.make_node("L" + std::to_string(p) + ".mlp", ModuleKind::mlp, p);
      mlp.dims.hidden = kH;
      mlp.dims.inter = 128;
      WeightBlock w;
      w.name = "L" + std::to_string(p) + " mlp dense";
      w.kind = ObjectKind::dense_weights;
      w.bytes = 4096;
      mlp.weights.push_back(std::move(w));
      mlp.scratch_fn = no_ws;
      layer.children.push_back(std::move(mlp));
      body.children.push_back(std::move(layer));
    }
    root.children.push_back(std::move(body));
    ModuleNode dr = tb.make_node("drafter", ModuleKind::drafter);
    dr.dims.hidden = kH, dr.dims.n_heads = 2, dr.dims.n_kv = 1, dr.dims.head_dim = 32, dr.dims.inter = 128;
    dr.dims.top_k = kBlock, dr.dims.shared_inter = kVocab;
    for (int k = 0; k < 2; ++k) {
      WeightBlock w;
      w.name = "drafter part " + std::to_string(k);
      w.kind = ObjectKind::drafter_weights;
      w.bytes = k == 0 ? 8192 : 4096;
      w.part = k;
      w.read_by_context = k == 0;
      w.embed_read = r.round;  // both parts say so: still one use a step
      w.context_embed_read = k == 0 ? r.context : EmbedRead::whole_table;  // part 1 no context part: never counts
      dr.weights.push_back(std::move(w));
    }
    dr.scratch_fn = no_ws;
    root.children.push_back(std::move(dr));
    root.children.push_back(tb.make_head(kH, kVocab, 256, /*tied=*/false, 0, false, FLYX_DT_BF16, no_ws));
    root.children.back().weights[0].embed_read = r.head;
    return root;
  };
  ManifestRequest dec;
  dec.phase = ManifestPhase::decode, dec.round_rows = 5, dec.context = 256, dec.speculation = true;
  ManifestRequest pre;
  pre.phase = ManifestPhase::prefill, pre.order = ManifestOrder::pass_by_pass;
  pre.rows = 48, pre.pass_rows = 16, pre.context = 256, pre.speculation = true;
  const auto gen = [](const ModuleNode& t, const ManifestRequest& r) {
    return flyx::models::common::generate_tree_manifest(t, r, {}, nullptr, nullptr).manifest;
  };
  const auto embed_id = [](const ResourceManifest& m) {
    int id = -1, n = 0;
    for (const auto& o : m.objects)
      if (o.kind == ObjectKind::embed_weights) id = o.id, ++n;
    return n == 1 ? id : -1;
  };
  const auto embed_uses = [](const ResourceManifest&, const ResourceStep& st, int e) {
    std::vector<StepUse> out;
    for (const auto& u : st.uses)
      if (u.object == e) out.push_back(u);
    return out;
  };
  const auto same_use = [](const StepUse& a, const StepUse& b) {
    return a.object == b.object && a.slice == b.slice && a.bytes == b.bytes && a.access == b.access &&
           a.write_bytes == b.write_bytes && a.read_in_place_bytes == b.read_in_place_bytes && a.offset == b.offset &&
           a.write_offset == b.write_offset;
  };
  // The flagged manifest's objects are the plain one's, and each step's uses are the plain step's plus embed uses alone.
  const auto only_embed_added = [&](const ResourceManifest& plain, const ResourceManifest& got) {
    if (plain.objects.size() != got.objects.size() || plain.steps.size() != got.steps.size()) return false;
    for (size_t i = 0; i < plain.objects.size(); ++i) {
      const auto &a = plain.objects[i], &b = got.objects[i];
      if (a.kind != b.kind || a.name != b.name || a.bytes != b.bytes || a.part != b.part || a.key != b.key)
        return false;
    }
    const int e = embed_id(got);
    for (size_t s = 0; s < plain.steps.size(); ++s) {
      const auto &a = plain.steps[s], &b = got.steps[s];
      if (a.kind != b.kind || a.rows != b.rows) return false;
      std::vector<StepUse> rest;
      for (const auto& u : b.uses)
        if (u.object != e || b.kind == StepKind::embed) rest.push_back(u);
      if (rest.size() != a.uses.size()) return false;
      for (size_t k = 0; k < rest.size(); ++k)
        if (!same_use(rest[k], a.uses[k])) return false;
    }
    return true;
  };
  const auto on_card_where_named = [&](const ResourceManifest& m) {
    plan::WalkOptions wo;
    wo.detail = true;
    const plan::WalkResult wr = plan::walk(m, plan::floor_plan(m), wo);
    const int e = embed_id(m);
    if (!wr.valid || wr.steps.size() != m.steps.size() || e < 0) return false;
    for (size_t s = 0; s < m.steps.size(); ++s) {
      if (embed_uses(m, m.steps[s], e).empty()) continue;
      bool live = false;
      for (const auto& li : wr.steps[s].live) live = live || (li.object == e && !li.prefetch);
      if (!live) return false;
    }
    return true;
  };

  const ModuleNode plain = build({});
  const ResourceManifest pd = gen(plain, dec), pp = gen(plain, pre);
  const int pe = embed_id(pd);
  bool plain_ok = pe >= 0 && embed_id(pp) >= 0;
  for (const auto* m : {&pd, &pp})
    for (const auto& st : m->steps)
      plain_ok = plain_ok && embed_uses(*m, st, pe).size() == (st.kind == StepKind::embed ? 1u : 0u);
  check(plain_ok, "shared embed: unflagged, the embedding step alone reads the table (as before)");

  // A tied head, an MTP-like drafter (gather in its round and its context).
  const ModuleNode mtp = build({EmbedRead::whole_table, EmbedRead::token_rows, EmbedRead::token_rows});
  const ResourceManifest md = gen(mtp, dec), mp = gen(mtp, pre);
  check(only_embed_added(pd, md) && only_embed_added(pp, mp),
        "shared embed: the same objects, keys and bytes; every other use unchanged");
  const int e = embed_id(md);
  int heads = 0, rounds = 0, contexts = 0;
  bool reads_ok = e >= 0;
  for (const auto& st : md.steps) {
    const auto us = embed_uses(md, st, e);
    if (st.kind == StepKind::head) {
      ++heads;
      reads_ok = reads_ok && us.size() == 1 && us[0].bytes == kEmbed && us[0].read_in_place_bytes == kEmbed &&
                 us[0].access == Access::read;
    } else if (st.kind == StepKind::drafter_round) {
      ++rounds;
      reads_ok = reads_ok && us.size() == 1 && us[0].bytes == kEmbed &&
                 us[0].read_in_place_bytes == kRow * uint64_t(std::max(kBlock, dec.round_rows));
    } else if (st.kind == StepKind::embed) {
      reads_ok = reads_ok && us.size() == 1 && us[0].read_in_place_bytes == kRow * uint64_t(dec.round_rows);
    } else {
      reads_ok = reads_ok && us.empty();
    }
  }
  check(reads_ok && heads == 1 && rounds == 1,
        "shared embed, a round: the tied head reads the whole table, the drafter's round its rows, each once");
  bool ctx_ok = embed_id(mp) == e;
  for (const auto& st : mp.steps) {
    const auto us = embed_uses(mp, st, e);
    if (st.kind == StepKind::drafter_context) {
      ++contexts;
      ctx_ok = ctx_ok && us.size() == 1 && us[0].bytes == kEmbed && us[0].read_in_place_bytes == kRow * uint64_t(st.rows);
    } else if (st.kind == StepKind::head) {
      ctx_ok = ctx_ok && us.size() == 1 && us[0].read_in_place_bytes == kEmbed;
    } else if (st.kind != StepKind::embed) {
      ctx_ok = ctx_ok && us.empty();
    }
  }
  check(ctx_ok && contexts == 3, "shared embed, a prompt: each context step gathers its rows, the tied head per pass");
  check(on_card_where_named(md) && on_card_where_named(mp),
        "shared embed: streamed, the table is on the card at every step that names it");

  // A DFlash2-like drafter: its round gathers (or, through a tied head, reads whole), its context reads no table.
  const ModuleNode df = build({EmbedRead::none, EmbedRead::whole_table, EmbedRead::none});
  const ResourceManifest dd = gen(df, dec), dp = gen(df, pre);
  bool df_ok = only_embed_added(pd, dd) && only_embed_added(pp, dp);
  for (const auto& st : dd.steps) {
    const auto us = embed_uses(dd, st, embed_id(dd));
    if (st.kind == StepKind::drafter_round) df_ok = df_ok && us.size() == 1 && us[0].read_in_place_bytes == kEmbed;
    else if (st.kind != StepKind::embed) df_ok = df_ok && us.empty();
  }
  for (const auto& st : dp.steps)
    if (st.kind != StepKind::embed) df_ok = df_ok && embed_uses(dp, st, embed_id(dp)).empty();
  check(df_ok, "shared embed: a context that reads no table names none; an untied head none; a tied pick whole");

  // No speculation: no drafter step, the tied head still reads the table.
  ManifestRequest plain_dec = dec;
  plain_dec.speculation = false;
  const ResourceManifest nd = gen(mtp, plain_dec);
  int named = 0;
  for (const auto& st : nd.steps) named += int(embed_uses(nd, st, embed_id(nd)).size());
  check(named == 2, "shared embed, no speculation: the embedding and the tied head alone");
}

// Routed MoE blocks in the generic workspace (gpt-oss-20b's shapes: hidden 2880, 32 experts of 2880, top 4): the parts
// backends/cuda/runtime/state.cpp's generic carve takes for them, each 256-aligned.
void test_generic_moe_workspace() {
  constexpr int H = 2880, E = 32, K = 4, I = 2880;
  // The compacted tasks' room: a task a pair, or the two bf16 classes' caps where they exceed it (many experts, few
  // pairs: 200 pairs over 256 experts, 206 tasks of 32 rows and 2 of 128).
  check(op_sizing::moe_task_room_bound(4096, E) == 4096, "MoE task room: a task a pair");
  check(op_sizing::moe_task_room_bound(200, 256) == 208, "MoE task room: the bf16 passes' two classes past the pairs");

  // The stage: MXFP4 experts take a whole pass's rows; with 8-bit or MXFP8 inputs no bf16 view, with bf16 inputs one.
  const int R = 4096;
  const uint64_t row_elems = uint64_t(K) * I;
  op_sizing::MoeStageFormats mxfp4{};
  mxfp4.mxfp4_only = mxfp4.pass_view = true;
  check(op_sizing::generic_moe_stage_bytes(R, H, K, I, mxfp4) == op_sizing::moe_q8_stage_bytes(R * row_elems),
        "MXFP4 experts' stage: a pass's 8-bit rows");
  op_sizing::MoeStageFormats mxfp4_bf16 = mxfp4;
  mxfp4_bf16.bf16_inputs = true;
  check(op_sizing::generic_moe_stage_bytes(R, H, K, I, mxfp4_bf16) == R * row_elems * 2,
        "MXFP4 experts with bf16 inputs: a pass's bf16 rows, larger than its 8-bit ones");
  op_sizing::MoeStageFormats blocks{};  // GGML block experts: the bf16 view keeps chunks of 256 rows
  check(op_sizing::generic_moe_stage_bytes(R, H, K, I, blocks) ==
            std::max(256 * row_elems * 2, op_sizing::moe_q8_stage_bytes(R * row_elems)),
        "GGML block experts' stage: 256 bf16 rows, a pass's 8-bit rows");

  op_sizing::GenericWorkspaceDims dense{};
  dense.hidden = H;
  dense.k_max = 2 * H;
  dense.proj = 64 * 64 + 2 * 8 * 64;
  dense.act = dense.q = 64 * 64;
  dense.n_heads = 64;
  dense.head_dim = 64;
  dense.q8_parts = true;
  dense.has_global_attn = true;
  op_sizing::GenericWorkspaceDims moe = dense;
  moe.moe_experts = E;
  moe.moe_topk = K;
  moe.moe_inter = I;
  moe.moe_stage = mxfp4;
  const auto a = [](uint64_t b) { return op_sizing::align_up(b, op_sizing::kBufferAlignBytes); };
  const uint64_t pairs = uint64_t(R) * K;
  const uint64_t parts = a(R * uint64_t(H) * 4) + a(pairs * 4) + a(pairs * 4) + a(pairs * std::max(2 * I, H) * 4) +
                         a(pairs * I * 4) + a(pairs * 4) + a(op_sizing::moe_task_room_bound(int(pairs), E) * 12) +
                         a(op_sizing::kMoeTaskClasses * 4) + a(op_sizing::generic_moe_stage_bytes(R, H, K, I, mxfp4));
  check(op_sizing::generic_workspace_bytes(R, moe, true) == op_sizing::generic_workspace_bytes(R, dense, true) + parts,
        "generic workspace: a MoE model's experts' rows, ids, weights, pairs, tasks and stage on top of the layer's");
  moe.moe_lora = true;
  check(op_sizing::generic_workspace_bytes(R, moe, true) ==
            op_sizing::generic_workspace_bytes(R, dense, true) + parts + a(pairs * 4),
        "generic workspace: expert adapters' ids");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string plans_dir = argc > 1 ? argv[1] : "tools/plans";
  test_typed_ports_and_valid_bytes();
  test_kv_slot_size_matches_backend_layout();
  test_op_sizing_formulas();
  test_tree_structure_and_time_hook();
  test_subtree_placement_and_host_compute();
  test_mode_a_synthetic();
  test_mode_b_and_group1_synthetic(plans_dir);
  test_generic_hybrid_gdn_attn_tree_and_op_sizing();
  test_shared_embed_reads();
  test_generic_moe_workspace();
  return flyx::test::finish("model_tree_test");
}
