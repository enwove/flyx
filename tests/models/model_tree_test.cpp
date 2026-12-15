// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Tests for the nested ModelTree (core/interfaces/model_tree.h), shared op sizing (core/interfaces/op_sizing.h),
// Inkling-2 tree builder & Mode A/Mode B manifest generator (models/inkling2/model_tree.{h,cpp}):
//   * typed ports and per-object valid_bytes(request, step) (including KV ring sink/ring_pad & wrap);
//   * shared op_sizing formulas against backend kernel formulas;
//   * loop-node weight sharing, per-expert packed leaves (group size 1 vs 8), and compute-time hook stub;
//   * node-scoped placement with subtree inheritance and host_compute MoE GPU/CPU splitting;
//   * Mode A regression against models/inkling2/manifest.cpp at all four required shapes;
//   * Mode B walk with tools/plans/inkling2-32k-ring2.json and decode group-1 vs group-8 placement.
//
// Pass a real Inkling-2 GGUF path as argv[2] to also print full real-model regression diffs, Mode B 32K ring-2
// numbers, and group-1 vs group-8 decode placement numbers (CPU only; no GPU needed).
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
#include "tests/models/inkling2_legacy_manifest_ref.h"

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
  // A prefill pass also holds the HC norm (rows x streams x hidden) in slot b past h's rows (no MoE overlay here: h
  // inside slot b, which ple_gates and an MTP context's gather read beside the norm); a round keeps it in its arena.
  const auto hc_norm_gap = [&](int rows) {
    const uint64_t r = uint64_t(rows), H = uint64_t(hc.hidden), C = uint64_t(hc.hc_streams);
    return op_sizing::align_up((op_sizing::align_up(r * H, 64) + r * C * H) * sizeof(float), 256) -
           op_sizing::align_up(r * H * sizeof(float), 256);
  };
  const auto no_mtp_flat = [&] { auto d = no_mtp; d.hc_streams = 0; return d; }();
  check(hc_norm_gap(3) == 3072 && hc_norm_gap(4) == 4096, "the HC norm past h's rows in slot b: 3 and 4 rows");
  check(op_sizing::generic_workspace_bytes(3, hc, true) ==
                op_sizing::generic_workspace_bytes(3, flat, true) + gemm_gap + hc_norm_gap(3) &&
            op_sizing::generic_workspace_bytes(4, hc, true) ==
                op_sizing::generic_workspace_bytes(4, flat, true) + hc_norm_gap(4) &&
            op_sizing::generic_workspace_bytes(3, no_mtp, true) ==
                op_sizing::generic_workspace_bytes(3, no_mtp_flat, true) + hc_norm_gap(3),
        "a layer's workspace widens for a pass narrower than the HC streams beside an MTP, and by the HC norm");
  check(op_sizing::generic_workspace_bytes(3, hc, false) ==
                op_sizing::generic_workspace_bytes(3, flat, false) + gemm_gap &&
            op_sizing::generic_workspace_bytes(4, hc, false) == op_sizing::generic_workspace_bytes(4, flat, false) &&
            op_sizing::generic_workspace_bytes(3, no_mtp, false) ==
                op_sizing::generic_workspace_bytes(3, no_mtp_flat, false),
        "a round's workspace widens only for a pass narrower than the HC streams beside an MTP (its HC norm is the "
        "arena's)");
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

// Structured diff summary between manifest.cpp (ref) and tree Mode A (got).
struct RegressionSummary {
  int ref_objects = 0, got_objects = 0;
  int ref_steps = 0, got_steps = 0;
  int pending_objs_removed = 0;
  int shortconv_diffs = 0;
  int kv_split_diffs = 0;
  int kv_ring_overlap_fixes = 0;
  int workspace_diffs = 0;
  // The bd14a5244 round's "round graph" object (graph, region 0, 128 KiB at graph_kernel_nodes 0, read by no step),
  // which the tree no longer states: the session's graph room (seq_size's unpaged_device) pays the round graphs once.
  int round_graph_paid_by_session = 0;
  int unexpected_diffs = 0;
  std::vector<std::string> notes;
};

// The legacy round graph's raw bytes at graph_kernel_nodes 0 (inkling2_legacy_manifest_ref.h's kGraphBase), stated
// here rather than read from either builder, so the class below admits that object alone.
constexpr uint64_t kLegacyRoundGraphBytes = 131072;

RegressionSummary compare_mode_a_vs_manifest_cpp(const std::string& label, const ResourceManifest& ref,
                                                 const ResourceManifest& got, bool prefill, bool verbose) {
  RegressionSummary s;
  s.ref_objects = int(ref.objects.size());
  s.got_objects = int(got.objects.size());
  s.ref_steps = int(ref.steps.size());
  s.got_steps = int(got.steps.size());

  std::map<std::string, const ResourceObject*> ref_by_name, got_by_name;
  for (const auto& o : ref.objects) ref_by_name[o.name] = &o;
  for (const auto& o : got.objects) got_by_name[o.name] = &o;

  for (const auto& [name, ro] : ref_by_name) {
    const auto it = got_by_name.find(name);
    if (it == got_by_name.end()) {
      if (got_by_name.count(name + " K") && got_by_name.count(name + " V")) {
        ++s.kv_split_diffs;  // class-2 split planes: one legacy combined K/V object becomes K and V objects
      } else if (prefill && name.find("pending rows of visit") == 0) {
        ++s.pending_objs_removed;
      } else if (!prefill && name == "round graph" && ro->kind == ObjectKind::graph &&
                 ro->owner.kind == OwnerKind::region && ro->owner.index == 0 && ro->bytes == kLegacyRoundGraphBytes &&
                 std::none_of(ref.steps.begin(), ref.steps.end(), [&](const ResourceStep& st) {
                   return std::any_of(st.uses.begin(), st.uses.end(),
                                      [&](const StepUse& u) { return ref.objects[size_t(u.object)].name == name; });
                 })) {
        ++s.round_graph_paid_by_session;
      } else {
        ++s.unexpected_diffs;
        s.notes.push_back(label + " MISSING object in tree: " + name);
      }
      continue;
    }
    const ResourceObject* go = it->second;
    if (ro->kind != go->kind || ro->owner.kind != go->owner.kind || ro->owner.index != go->owner.index ||
        ro->slices != go->slices || ro->persistent != go->persistent) {
      ++s.unexpected_diffs;
      s.notes.push_back(label + " META diff on " + name);
    }
    if (ro->bytes != go->bytes) {
      if (ro->kind == ObjectKind::recurrent_state) {
        ++s.shortconv_diffs;
      } else if (ro->name.find("drafter K/V") == 0) {
        s.notes.push_back(label + " drafter K/V ring align diff on " + name + ": manifest=" +
                          std::to_string(ro->bytes) + " tree=" + std::to_string(go->bytes));
      } else {
        ++s.unexpected_diffs;
        s.notes.push_back(label + " BYTES diff on " + name + ": manifest=" + std::to_string(ro->bytes) +
                          " tree=" + std::to_string(go->bytes));
      }
    }
  }
  for (const auto& [name, go] : got_by_name) {
    if (ref_by_name.find(name) == ref_by_name.end()) {
      const bool split_plane = (name.ends_with(" K") || name.ends_with(" V")) &&
                               ref_by_name.count(name.substr(0, name.size() - 2));
      if (!split_plane) {
        ++s.unexpected_diffs;
        s.notes.push_back(label + " EXTRA object in tree: " + name);
      }
    }
  }

  if (ref.steps.size() != got.steps.size()) {
    ++s.unexpected_diffs;
    s.notes.push_back(label + " STEP COUNT diff: manifest=" + std::to_string(ref.steps.size()) +
                      " tree=" + std::to_string(got.steps.size()));
    return s;
  }

  for (size_t i = 0; i < ref.steps.size(); ++i) {
    const ResourceStep& rs = ref.steps[i];
    const ResourceStep& gs = got.steps[i];
    if (rs.kind != gs.kind || rs.visit != gs.visit || rs.physical_layer != gs.physical_layer || rs.rows != gs.rows ||
        rs.slice != gs.slice || rs.chunk != gs.chunk || rs.workspace_carry_bytes != gs.workspace_carry_bytes) {
      ++s.unexpected_diffs;
      s.notes.push_back(label + " STEP META diff at step " + std::to_string(i) + " (" + rs.name + ")");
    }
    if (rs.workspace_bytes() != gs.workspace_bytes()) {
      ++s.workspace_diffs;
    }

    // Compare uses by object name (ignoring known fixed bugs: prefill pending, loop-boundary pending[5], ShortConv
    // conv-1, KV ring double-count overlap, embed vocab_padded row stride).
    std::map<std::string, std::vector<StepUse>> ru, gu;
    for (const auto& u : rs.uses) ru[ref.objects[size_t(u.object)].name].push_back(u);
    for (const auto& u : gs.uses) {
      std::string nm = got.objects[size_t(u.object)].name;
      if ((nm.ends_with(" K") || nm.ends_with(" V")) && ref_by_name.count(nm.substr(0, nm.size() - 2)))
        nm = nm.substr(0, nm.size() - 2);  // fold split planes onto the legacy combined name (K/V branch below)
      gu[nm].push_back(u);
    }

    for (const auto& [oname, rlist] : ru) {
      const auto it = gu.find(oname);
      if (it == gu.end()) {
        if (oname.find("pending rows of visit") == 0) continue;  // known fix #1 / #2
        ++s.unexpected_diffs;
        s.notes.push_back(label + " step " + std::to_string(i) + " missing use of " + oname);
        continue;
      }
      const auto& glist = it->second;
      if (oname.find("ShortConv") == 0) continue;  // known fix #3 (conv-1)
      if (oname.find("K/V") == 0 || oname.find("drafter K/V") == 0) {
        if (rlist.size() != glist.size()) {
          ++s.kv_ring_overlap_fixes;
          continue;
        }
        for (size_t k = 0; k < rlist.size(); ++k) {
          if (rlist[k].bytes != glist[k].bytes || rlist[k].offset != glist[k].offset ||
              rlist[k].write_bytes != glist[k].write_bytes || rlist[k].write_offset != glist[k].write_offset ||
              rlist[k].access != glist[k].access) {
            ++s.kv_ring_overlap_fixes;
          }
        }
        continue;
      }
      if (rlist.size() != glist.size()) {
        ++s.unexpected_diffs;
        s.notes.push_back(label + " step " + std::to_string(i) + " use count diff on " + oname);
        continue;
      }
      for (size_t k = 0; k < rlist.size(); ++k) {
        const auto& a = rlist[k];
        const auto& b = glist[k];
        const bool same_span = (a.slice == b.slice && a.bytes == b.bytes && a.access == b.access &&
                                a.write_bytes == b.write_bytes && a.offset == b.offset &&
                                a.write_offset == b.write_offset);
        const bool same_inplace = (a.read_in_place_bytes == b.read_in_place_bytes) || (oname == "embed");
        if (!same_span || !same_inplace) {
          ++s.unexpected_diffs;
          s.notes.push_back(label + " step " + std::to_string(i) + " use diff on " + oname);
        }
      }
    }
    for (const auto& [oname, glist] : gu) {
      if (ru.find(oname) == ru.end()) {
        // Known fix: layer_by_layer head steps with a post-norm tap read head weights (output_norm / output_hc)
        // on every slice, not only the last slice.
        if (gs.kind == StepKind::head && oname == "head") continue;
        ++s.unexpected_diffs;
        s.notes.push_back(label + " step " + std::to_string(i) + " extra use of " + oname);
      }
    }
  }

  if (verbose) {
    std::printf("  [%s] objects ref=%d got=%d (pending_removed=%d, shortconv_conv_minus_1=%d), "
                "steps ref=%d got=%d, kv_ring_fixes=%d, ws_diffs=%d, unexpected=%d\n",
                label.c_str(), s.ref_objects, s.got_objects, s.pending_objs_removed, s.shortconv_diffs, s.ref_steps,
                s.got_steps, s.kv_ring_overlap_fixes, s.workspace_diffs, s.unexpected_diffs);
    if (s.round_graph_paid_by_session)
      std::printf("  [%s] round_graph_paid_by_session=%d (legacy 128 KiB object, not in the tree)\n", label.c_str(),
                  s.round_graph_paid_by_session);
    for (const auto& note : s.notes) std::printf("    NOTE: %s\n", note.c_str());
  }
  return s;
}

// The one deliberate object difference from bd14a5244 on a round: the legacy builder's raw 128 KiB round graph stands
// in the reference (its bytes untouched), and the tree states none, so a round's floor walk keeps exactly that object
// less resident; a prompt pass had none on either side.
bool round_graph_once(const ResourceManifest& legacy, const ResourceManifest& tree, bool prefill,
                      const RegressionSummary& s) {
  int legacy_graphs = 0, tree_graphs = 0;
  uint64_t legacy_graph_bytes = 0;
  for (const auto& o : legacy.objects)
    if (o.kind == ObjectKind::graph) ++legacy_graphs, legacy_graph_bytes += o.bytes;
  for (const auto& o : tree.objects) tree_graphs += o.kind == ObjectKind::graph;
  if (prefill) return legacy_graphs == 0 && tree_graphs == 0 && s.round_graph_paid_by_session == 0;
  const uint64_t legacy_resident = plan::walk(legacy, plan::floor_plan(legacy)).resident_bytes;
  const uint64_t tree_resident = plan::walk(tree, plan::floor_plan(tree)).resident_bytes;
  return legacy_graphs == 1 && legacy_graph_bytes == kLegacyRoundGraphBytes && tree_graphs == 0 &&
         s.round_graph_paid_by_session == 1 && legacy_resident == tree_resident + kLegacyRoundGraphBytes;
}

void test_mode_a_regression_synthetic() {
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
    const ResourceManifest legacy_ref = flyx::test::legacy_inkling2::build_manifest(L, c.req);
    const ResourceManifest from_entry = inkling2::build_manifest(L, c.req);
    const GeneratedManifest from_tree = inkling2::generate_manifest(tree, c.req, mode_a);
    check(from_entry.objects.size() == from_tree.manifest.objects.size() &&
              from_entry.steps.size() == from_tree.manifest.steps.size(),
          std::string("manifest.cpp entry point delegates solely to tree on ") + c.name);
    const auto summary = compare_mode_a_vs_manifest_cpp(c.name, legacy_ref, from_entry,
                                                        c.req.phase == ManifestPhase::prefill, false);
    check(summary.unexpected_diffs == 0, std::string("Mode A synthetic regression clean on ") + c.name);
    check(round_graph_once(legacy_ref, from_entry, c.req.phase == ManifestPhase::prefill, summary),
          std::string("Mode A synthetic: the legacy round graph (128 KiB) alone is gone, paid by the session, on ") +
              c.name);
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

void print_walk_report(const char* tag, const ResourceManifest& m, const plan::WalkResult& wr) {
  std::printf("\n=== %s ===\n", tag);
  std::printf("  objects=%zu steps=%zu peak=%llu B (%.2f MiB) at step %d ('%s')\n", m.objects.size(), m.steps.size(),
              (unsigned long long)wr.peak_bytes, double(wr.peak_bytes) / double(1ull << 20), wr.peak_step,
              wr.peak_step >= 0 ? m.steps[size_t(wr.peak_step)].name.c_str() : "-");
  std::printf("  h2d_total=%.2f MiB  d2h_total=%.2f MiB  host_read_total=%.2f MiB  host_bytes_ever_needed=%.2f MiB\n",
              double(wr.h2d_total) / double(1ull << 20), double(wr.d2h_total) / double(1ull << 20),
              double(wr.host_read_total) / double(1ull << 20), double(wr.host_bytes_ever_needed) / double(1ull << 20));
  if (wr.peak_step >= 0) {
    const auto& w = wr.steps[size_t(wr.peak_step)];
    std::printf("  peak breakdown: resident=%.2f lent=%.2f streamed=%.2f prefetch=%.2f workspace=%.2f MiB\n",
                double(w.resident_bytes) / double(1ull << 20), double(w.lent_bytes) / double(1ull << 20),
                double(w.streamed_bytes) / double(1ull << 20), double(w.prefetch_bytes) / double(1ull << 20),
                double(w.workspace_bytes) / double(1ull << 20));
    std::map<std::string, uint64_t> by_kind;
    std::map<std::string, uint64_t> prefetch_by_kind;
    for (const auto& it : w.live) {
      const std::string k = it.object < 0 ? "workspace" : plan::hand_plan_object_kind_name(it.kind);
      by_kind[k] += it.bytes;
      if (it.prefetch) prefetch_by_kind[k] += it.bytes;
    }
    for (const auto& [k, b] : by_kind) {
      std::printf("    %-18s %12llu B (%8.2f MiB)  [prefetch %.2f MiB]\n", k.c_str(), (unsigned long long)b,
                  double(b) / double(1ull << 20), double(prefetch_by_kind[k]) / double(1ull << 20));
    }
  }
}

void run_real_model_suite(const std::string& plans_dir, const std::string& gguf_path) {
  std::printf("\n================ REAL MODEL SUITE: %s ================\n", gguf_path.c_str());
  ModelFile file;
  std::string err;
  check(file.open(gguf_path, &err), "open real Inkling GGUF (" + err + ")");
  if (!err.empty()) return;

  interfaces::ModelOptions mo;
  mo.speculative = false;
  mo.vision = false;
  auto opened = interfaces::open_model(file, mo, &err);
  check(opened != nullptr, "open_model real Inkling (" + err + ")");
  if (!opened) return;

  inkling2::InklingTreeSpec spec;
  check(inkling2::read_inkling_tree_spec(file, &spec, &err), "read_inkling_tree_spec (" + err + ")");
  const ModuleNode tree = inkling2::build_inkling_model_tree(spec);

  std::printf("Spec: hidden=%d vocab_padded=%d vocab_unpadded=%d phys_layers=%zu core=[%d,%d)x%d gate_rank=%d\n",
              spec.hidden, spec.vocab_padded, spec.vocab_unpadded, spec.layers.size(), spec.core_start, spec.core_end,
              spec.n_passes, spec.gate_rank);
  for (int p : {0, 5, 6, 17, 20, 23}) {
    if (p < int(spec.layers.size())) {
      const auto& l = spec.layers[size_t(p)];
      std::printf("  L%02d: %s attn_dense=%.2f MiB moe_dense=%.2f MiB experts=%.2f MiB (%.2f MiB/exp, dt=%d)\n", p,
                  l.is_swa ? "SWA" : "GLB", double(l.attn_dense_bytes) / double(1ull << 20),
                  double(l.moe_dense_bytes) / double(1ull << 20), double(l.expert_bytes) / double(1ull << 20),
                  double(l.expert_bytes) / double(l.n_experts) / double(1ull << 20), int(l.expert_dtype));
    }
  }

  // Build legacy Layout matching bd14a5244 Inkling2::resource_manifest for regression comparison against the old
  // hand-written builder (tests/models/inkling2_legacy_manifest_ref.h).
  inkling2::Layout legacy_layout;
  legacy_layout.hidden = spec.hidden;
  legacy_layout.vocab = spec.vocab_unpadded;
  legacy_layout.core_start = spec.core_start;
  legacy_layout.core_end = spec.core_end;
  legacy_layout.n_passes = spec.n_passes;
  legacy_layout.embed_bytes = spec.embed_bytes;
  legacy_layout.head_bytes = spec.head_tied ? 0 : spec.head_bytes;
  legacy_layout.taps = spec.taps;
  legacy_layout.drafter = spec.drafter;
  for (const auto& ls : spec.layers) {
    legacy_layout.dense_bytes.push_back(ls.attn_dense_bytes + ls.moe_dense_bytes);
    legacy_layout.expert_bytes.push_back(ls.expert_bytes);
  }
  auto push_legacy_visit = [&](int p, int pass) {
    const auto& ls = spec.layers[size_t(p)];
    inkling2::VisitShape vs;
    vs.physical_layer = p;
    vs.pass = pass;
    vs.res_push = ls.res_push;
    vs.window = ls.window;
    vs.loop_rank = (pass > 0 && p >= spec.core_start && p < spec.core_end) ? spec.gate_rank : 0;
    vs.n_heads = ls.n_heads;
    vs.n_kv = ls.n_kv;
    vs.head_dim = ls.head_dim;
    vs.d_rel = ls.d_rel;
    vs.conv = ls.conv;
    vs.n_experts = ls.n_experts;
    vs.top_k = ls.top_k;
    vs.inter = ls.inter;
    legacy_layout.visits.push_back(vs);
  };
  for (int p = 0; p < spec.core_start; ++p) push_legacy_visit(p, 0);
  for (int pass = 0; pass < spec.n_passes; ++pass)
    for (int p = spec.core_start; p < spec.core_end; ++p) push_legacy_visit(p, pass);
  for (int p = spec.core_end; p < int(spec.layers.size()); ++p) push_legacy_visit(p, 0);

  auto manifests_identical = [](const ResourceManifest& a, const ResourceManifest& b) -> bool {
    if (a.visits != b.visits || a.objects.size() != b.objects.size() || a.steps.size() != b.steps.size()) return false;
    for (size_t i = 0; i < a.objects.size(); ++i) {
      const auto& oa = a.objects[i];
      const auto& ob = b.objects[i];
      if (oa.name != ob.name || oa.kind != ob.kind || oa.owner.kind != ob.owner.kind ||
          oa.owner.index != ob.owner.index || oa.bytes != ob.bytes || oa.slices != ob.slices ||
          oa.persistent != ob.persistent || oa.part != ob.part || oa.key != ob.key ||
          oa.expert_first != ob.expert_first || oa.expert_count != ob.expert_count)
        return false;
    }
    for (size_t i = 0; i < a.steps.size(); ++i) {
      const auto& sa = a.steps[i];
      const auto& sb = b.steps[i];
      if (sa.kind != sb.kind || sa.name != sb.name || sa.visit != sb.visit ||
          sa.physical_layer != sb.physical_layer || sa.chunk != sb.chunk || sa.slice != sb.slice ||
          sa.rows != sb.rows || sa.workspace_carry_bytes != sb.workspace_carry_bytes ||
          sa.workspace_bytes() != sb.workspace_bytes() || sa.uses.size() != sb.uses.size())
        return false;
      for (size_t u = 0; u < sa.uses.size(); ++u) {
        const auto& ua = sa.uses[u];
        const auto& ub = sb.uses[u];
        if (ua.object != ub.object || ua.slice != ub.slice || ua.bytes != ub.bytes || ua.access != ub.access ||
            ua.write_bytes != ub.write_bytes || ua.read_in_place_bytes != ub.read_in_place_bytes ||
            ua.offset != ub.offset || ua.write_offset != ub.write_offset)
          return false;
      }
    }
    return true;
  };

  // ---- 1. Mode A regression on all 4 shapes (production Inkling2::resource_manifest vs bd14a5244 legacy reference)
  std::printf("\n--- Mode A Regression: Tree-backed Inkling2::resource_manifest vs bd14a5244 legacy manifest.cpp ---\n");
  struct ShapeCase {
    const char* name;
    ManifestRequest req;
  };
  std::vector<ShapeCase> shapes;
  {
    ManifestRequest r;
    r.phase = ManifestPhase::prefill;
    r.order = ManifestOrder::layer_by_layer;
    r.rows = 32768;
    r.pass_rows = 32768;
    r.sub_rows = 8192;
    r.context = 33280;
    shapes.push_back({"32768_lbl_sub8192", r});
  }
  {
    ManifestRequest r;
    r.phase = ManifestPhase::prefill;
    r.order = ManifestOrder::layer_by_layer;
    r.rows = 32768;
    r.pass_rows = 32768;
    r.sub_rows = 32768;
    r.context = 33280;
    shapes.push_back({"32768_lbl_sub32768", r});
  }
  {
    ManifestRequest r;
    r.phase = ManifestPhase::prefill;
    r.order = ManifestOrder::pass_by_pass;
    r.rows = 32768;
    r.pass_rows = 4096;
    r.context = 33280;
    shapes.push_back({"32768_pbp_4096", r});
  }
  {
    ManifestRequest r;
    r.phase = ManifestPhase::decode;
    r.round_rows = 8;
    r.context = 33280;
    shapes.push_back({"decode_round8", r});
  }

  ManifestGenOptions mode_a_opts;
  mode_a_opts.granularity = StepGranularity::layer_visit;
  mode_a_opts.expert_group_size = 8;
  mode_a_opts.per_layer_moe_stage_dtype = false;  // matches paged CUDA backend global moe_stage_size
  for (const auto& sc : shapes) {
    const ResourceManifest legacy_ref = flyx::test::legacy_inkling2::build_manifest(legacy_layout, sc.req);
    const ResourceManifest prod_m = opened->resource_manifest(sc.req);
    const GeneratedManifest direct_gen = inkling2::generate_manifest(tree, sc.req, mode_a_opts);
    check(manifests_identical(prod_m, direct_gen.manifest),
          std::string("Inkling2::resource_manifest matches Mode A tree generator identically on ") + sc.name);
    const auto sum = compare_mode_a_vs_manifest_cpp(sc.name, legacy_ref, prod_m,
                                                    sc.req.phase == ManifestPhase::prefill, true);
    check(sum.unexpected_diffs == 0, std::string("Real Mode A regression clean on ") + sc.name);
    check(round_graph_once(legacy_ref, prod_m, sc.req.phase == ManifestPhase::prefill, sum),
          std::string("Real Mode A: the legacy round graph (128 KiB) alone is gone, paid by the session, on ") +
              sc.name);

    // Print detailed workspace item diffs for representative steps (visit 0 SWA, visit 5 Global, visit 18 Looped SWA,
    // visit 29 Looped Global, visit 44 Q8 MoE, head)
    for (int idx : {0, 1, 6, 19, 30, 45, int(legacy_ref.steps.size()) - 1}) {
      if (idx < 0 || size_t(idx) >= legacy_ref.steps.size()) continue;
      const auto& rs = legacy_ref.steps[size_t(idx)];
      const auto& gs = prod_m.steps[size_t(idx)];
      if (rs.workspace_bytes() != gs.workspace_bytes()) {
        std::printf("    ws[%d '%s']: ref=%llu (%.2f MiB) vs tree=%llu (%.2f MiB) delta=%lld B\n", idx, rs.name.c_str(),
                    (unsigned long long)rs.workspace_bytes(), double(rs.workspace_bytes()) / double(1ull << 20),
                    (unsigned long long)gs.workspace_bytes(), double(gs.workspace_bytes()) / double(1ull << 20),
                    (long long)(int64_t(gs.workspace_bytes()) - int64_t(rs.workspace_bytes())));
      }
    }
  }

  // ---- 2. Ring-2 32K & sub-32768 / sub-8192 floor walks: bd14a5244 legacy vs Tree Mode A (global stage) vs Mode B
  plan::HandPlan ring2;
  check(plan::load_hand_plan_file(plans_dir + "/inkling2-32k-ring2.json", &ring2, &err), "load ring2 plan");
  ManifestRequest base;
  base.context = 33280;
  const ManifestRequest ring_req = plan::hand_plan_request(ring2, base);
  plan::WalkOptions wo;
  wo.detail = true;

  auto run_ring2 = [&](const char* tag, const ResourceManifest& m) {
    plan::WalkPlan wp;
    check(plan::build_hand_plan_walk(ring2, m, &wp, &err), std::string("ring2 build ") + tag + " (" + err + ")");
    const auto wr = plan::walk(m, wp, wo);
    check(wr.valid, std::string("ring2 walk valid ") + tag);
    print_walk_report(tag, m, wr);
    return wr;
  };

  const ResourceManifest legacy_ring = flyx::test::legacy_inkling2::build_manifest(legacy_layout, ring_req);
  const ResourceManifest prod_ring = opened->resource_manifest(ring_req);
  run_ring2("bd14a5244 legacy manifest.cpp ring-2 32K", legacy_ring);
  run_ring2("Tree Mode A (production, global moe_stage, g=8) ring-2 32K", prod_ring);

  // Also compare floor placement at 32K sub 32768 (same request as ring-2 under floor_plan)
  print_walk_report("bd14a5244 legacy floor sub-32768 32K", legacy_ring,
                    plan::walk(legacy_ring, plan::floor_plan(legacy_ring), wo));
  print_walk_report("Tree Mode A (production, global moe_stage) floor sub-32768 32K", prod_ring,
                    plan::walk(prod_ring, plan::floor_plan(prod_ring), wo));

  ManifestGenOptions b8{StepGranularity::leaf, 8, true, true, false};
  const auto gb8 = inkling2::generate_manifest(tree, ring_req, b8);
  run_ring2("Tree Mode B (g=8, global moe_stage, split dense, compact loop_msg) ring-2 32K", gb8.manifest);

  ManifestGenOptions b8_fullmsg{StepGranularity::leaf, 8, true, false, false};
  run_ring2("Tree Mode B (g=8, global moe_stage, split dense, 4-slice loop_msg) ring-2 32K",
            inkling2::generate_manifest(tree, ring_req, b8_fullmsg).manifest);

  ManifestGenOptions b1{StepGranularity::leaf, 1, true, true, false};
  const auto gb1 = inkling2::generate_manifest(tree, ring_req, b1);
  run_ring2("Tree Mode B (g=1 per-expert, global moe_stage, compact loop_msg) ring-2 32K", gb1.manifest);

  // Mode B with hold_between_uses=1 on row_result (avoids releasing/re-pulling loop_in across the 1-step MoE gap).
  {
    plan::WalkPlan wp_hold;
    check(plan::build_hand_plan_walk(ring2, gb8.manifest, &wp_hold, &err), "ring2 build hold");
    wp_hold.hold_between_uses.assign(gb8.manifest.objects.size(), 0);
    for (size_t i = 0; i < gb8.manifest.objects.size(); ++i)
      if (gb8.manifest.objects[i].kind == ObjectKind::row_result) wp_hold.hold_between_uses[i] = 1;
    const auto wr_hold = plan::walk(gb8.manifest, wp_hold, wo);
    check(wr_hold.valid, "ring2 Mode B hold row_result walk valid");
    print_walk_report("Tree Mode B (g=8, global moe_stage, compact loop_msg, hold row_result) ring-2 32K", gb8.manifest,
                      wr_hold);
  }

  // Print Mode B per-visit attention vs MoE live bytes around peak (visit 28, 29, 46, 47) to show expert overlap.
  {
    plan::WalkPlan wp_b8;
    check(plan::build_hand_plan_walk(ring2, gb8.manifest, &wp_b8, &err), "ring2 build b8 trace");
    const auto wr_b8 = plan::walk(gb8.manifest, wp_b8, wo);
    std::printf("\n=== Mode B Step Trace Around Peaks (ring-2 32K) ===\n");
    for (int s : {56, 57, 58, 59, 60, 93, 94, 95, 96, 97}) {
      if (s < 0 || size_t(s) >= gb8.manifest.steps.size()) continue;
      const auto& st = gb8.manifest.steps[size_t(s)];
      const auto& sw = wr_b8.steps[size_t(s)];
      uint64_t exp_live = 0, exp_pre = 0;
      for (const auto& it : sw.live) {
        if (it.object >= 0 && it.kind == ObjectKind::expert_group) {
          exp_live += it.bytes;
          if (it.prefetch) exp_pre += it.bytes;
        }
      }
      std::printf("  step %2d %-30s live=%7.2f MiB (ws=%7.2f, exp=%7.2f [pre=%6.2f], h2d=%7.2f)\n", s,
                  st.name.c_str(), double(sw.live_bytes) / double(1ull << 20),
                  double(sw.workspace_bytes) / double(1ull << 20), double(exp_live) / double(1ull << 20),
                  double(exp_pre) / double(1ull << 20), double(sw.h2d_before) / double(1ull << 20));
    }
  }

  // Also compare sub-8192 floor: bd14a5244 legacy vs Tree Mode A (production) vs Tree Mode B
  ManifestRequest sub8192 = ring_req;
  sub8192.sub_rows = 8192;
  const auto sub_legacy = flyx::test::legacy_inkling2::build_manifest(legacy_layout, sub8192);
  const auto sub_prod = opened->resource_manifest(sub8192);
  const auto sub_b8 = inkling2::generate_manifest(tree, sub8192, b8);
  print_walk_report("bd14a5244 legacy floor sub-8192 32K", sub_legacy,
                    plan::walk(sub_legacy, plan::floor_plan(sub_legacy), wo));
  print_walk_report("Tree Mode A (production, global moe_stage) floor sub-8192 32K", sub_prod,
                    plan::walk(sub_prod, plan::floor_plan(sub_prod), wo));
  print_walk_report("Tree Mode B (global moe_stage) floor sub-8192 32K", sub_b8.manifest,
                    plan::walk(sub_b8.manifest, plan::floor_plan(sub_b8.manifest), wo));

  // ---- 3. Packed vs unpacked VMM granule count for g=1 vs g=8
  constexpr uint64_t kGranule = 2ull << 20;
  uint64_t unpacked_granules_g1 = 0, packed_granules_g1 = 0, unpacked_granules_g8 = 0;
  std::map<int, uint64_t> layer_exp_bytes;
  for (size_t i = 0; i < gb1.manifest.objects.size(); ++i) {
    if (gb1.manifest.objects[i].kind != ObjectKind::expert_group) continue;
    unpacked_granules_g1 += (gb1.manifest.objects[i].bytes + kGranule - 1) / kGranule;
    layer_exp_bytes[gb1.provenance[i].packed_group_id] += gb1.manifest.objects[i].bytes;
  }
  for (const auto& [gid, bytes] : layer_exp_bytes) packed_granules_g1 += (bytes + kGranule - 1) / kGranule;
  for (const auto& o : gb8.manifest.objects)
    if (o.kind == ObjectKind::expert_group) unpacked_granules_g8 += (o.bytes + kGranule - 1) / kGranule;
  std::printf("\n=== Expert VA Packing (all 24 physical layers, 2 MiB granules) ===\n");
  std::printf("  g=1 unpacked: %llu granules (%.1f MiB)  |  g=1 packed-VA: %llu granules (%.1f MiB)  |  "
              "g=8 unpacked: %llu granules (%.1f MiB)\n",
              (unsigned long long)unpacked_granules_g1, double(unpacked_granules_g1 * 2),
              (unsigned long long)packed_granules_g1, double(packed_granules_g1 * 2),
              (unsigned long long)unpacked_granules_g8, double(unpacked_granules_g8 * 2));

  // ---- 4. Decode placement: group size 1 vs group size 8 (hot experts resident, cold host_read vs host_compute)
  // Example decode budget: keep exactly the top K hot experts per layer on GPU (e.g. K = 20 or K = 28 out of 128 —
  // not a multiple of 8, plus arbitrary scattered hot expert indices where group size 8 wastes cold siblings!).
  std::printf("\n=== Decode Placement Comparison: group_size=1 vs group_size=8 (round_rows=1, ctx=33280) ===\n");
  ManifestRequest dec1;
  dec1.phase = ManifestPhase::decode;
  dec1.round_rows = 1;
  dec1.context = 33280;

  // Realistic scattered hot expert set: 24 hot experts scattered across 128 indices (e.g., 2 per 10 indices),
  // which at group_size=8 forces keeping far more groups resident (or misses hot experts!).
  // Also test contiguous non-multiple-of-8 count K=20 (g=1 keeps 20/layer; g=8 must round up to 24/layer = +20% VRAM
  // or drop to 16/layer).
  for (int scenario = 0; scenario < 2; ++scenario) {
    std::vector<int> hot_ids;
    const char* sname = nullptr;
    if (scenario == 0) {
      sname = "20 contiguous hot experts/layer (non-multiple of 8)";
      for (int e = 0; e < 20; ++e) hot_ids.push_back(e);
    } else {
      sname = "24 scattered hot experts/layer (stride 5 across 0..119)";
      for (int e = 0; e < 24; ++e) hot_ids.push_back(e * 5);
    }
    for (ObjectLocation cold_loc : {ObjectLocation::host_read, ObjectLocation::host_compute}) {
      TreePlacementSpec dp;
      dp.default_location = ObjectLocation::resident;
      TreePlacementRule cold_r;
      cold_r.object_kind = ObjectKind::expert_group;
      cold_r.location = cold_loc;
      dp.rules.push_back(cold_r);
      TreePlacementRule hot_r;
      hot_r.object_kind = ObjectKind::expert_group;
      hot_r.experts = hot_ids;
      hot_r.location = ObjectLocation::resident;
      dp.rules.push_back(hot_r);
      // Embed read in place from host (matching today's decode)
      TreePlacementRule emb_r;
      emb_r.object_kind = ObjectKind::embed_weights;
      emb_r.location = ObjectLocation::host_read;
      dp.rules.push_back(emb_r);

      for (int g : {1, 8}) {
        ManifestGenOptions dopt;
        dopt.granularity = StepGranularity::leaf;
        dopt.expert_group_size = g;
        const auto dgen = inkling2::generate_manifest(tree, dec1, dopt, &dp);
        const auto dwr = plan::walk(dgen.manifest, to_walk_plan(dgen.placement), wo);
        int res_exp = 0, cold_exp = 0;
        uint64_t res_exp_b = 0, cold_exp_b = 0, cpu_read_total = 0, handoff_total = 0;
        for (size_t i = 0; i < dgen.manifest.objects.size(); ++i) {
          if (dgen.manifest.objects[i].kind != ObjectKind::expert_group) continue;
          if (dgen.placement.locations[i] == ObjectLocation::resident) {
            res_exp += dgen.provenance[i].expert_count;
            res_exp_b += dgen.manifest.objects[i].bytes;
          } else {
            cold_exp += dgen.provenance[i].expert_count;
            cold_exp_b += dgen.manifest.objects[i].bytes;
          }
        }
        for (const auto& sp : dgen.step_splits) {
          cpu_read_total += sp.cpu_expected_read_bytes;
          handoff_total += sp.row_handoff_bytes;
        }
        std::printf("  [%s | cold=%s | g=%d] res_experts=%d/3072 (%.1f MiB)  cold=%d (%.1f MiB)  "
                    "peak=%.1f MiB  pcie_host_read=%.2f MiB  cpu_ram_read=%.2f MiB  row_handoff=%.2f MiB\n",
                    sname, interfaces::object_location_name(cold_loc), g, res_exp,
                    double(res_exp_b) / double(1ull << 20), cold_exp, double(cold_exp_b) / double(1ull << 20),
                    double(dwr.peak_bytes) / double(1ull << 20), double(dwr.host_read_total) / double(1ull << 20),
                    double(cpu_read_total) / double(1ull << 20), double(handoff_total) / double(1ull << 20));
      }
    }
  }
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

// A sliding-window DFlash2-like drafter (drafters::paged_drafter_node's dims.sliding_window): a prompt pass's feature
// taps hold its last ring of rows alone and its context steps read only those -- Qwen4-35B's 32K pass of four 8K
// sub-passes, a window of 2048 and a ring of 2304 -- while a drafter without a window, an unbound request, a pass no
// longer than the ring and decoding keep every row as before.
void test_window_drafter_tail_taps() {
  constexpr int kH = 64, kVocab = 1000, kBlock = 16, kWindow = 2048, kRows = 32768, kSub = 8192;
  const uint64_t row_bytes = uint64_t(kH) * sizeof(float);
  const auto no_ws = [](int, bool) -> std::vector<interfaces::WorkspaceOp> { return {}; };
  const auto build = [&](int sliding_window) {
    flyx::models::common::ModelTreeBuilder tb;
    ModuleNode root = tb.make_node("window_taps", ModuleKind::model);
    root.dims.hidden = kH;
    root.children.push_back(tb.make_embed(kH, kVocab, uint64_t(kVocab) * kH * 2, FLYX_DT_BF16, no_ws));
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
    dr.dims.top_k = kBlock, dr.dims.lora_rank = 2, dr.dims.sliding_window = sliding_window;
    WeightBlock w;
    w.name = "drafter part 0";
    w.kind = ObjectKind::drafter_weights;
    w.bytes = 8192;
    w.part = 0;
    w.read_by_context = true;
    dr.weights.push_back(std::move(w));
    KvCache kv{};
    kv.n_kv = 1, kv.head_dim = 32, kv.window = kWindow, kv.allow_fp8 = false;
    dr.states.push_back({"drafter K/V 0", kv, ObjectKind::kv_exact, true, 0});
    for (int t = 1; t <= 2; ++t)  // after the first layer and after the last
      dr.inputs.push_back({"tap_" + std::to_string(t), HiddenVector{kH, FLYX_DT_F32}, ObjectKind::feature_tap, false,
                           t * 2});
    dr.scratch_fn = [](int rows, bool) -> std::vector<interfaces::WorkspaceOp> {
      return {{"context", uint64_t(rows) * 1024, {}}};
    };
    root.children.push_back(std::move(dr));
    root.children.push_back(tb.make_head(kH, kVocab, 256, /*tied=*/false, 0, false, FLYX_DT_BF16, no_ws));
    return root;
  };
  auto geometry = std::make_shared<interfaces::SessionKvGeometry>();
  geometry->kv_cap = kRows + 256;
  geometry->rows_cap = 256;  // the CUDA session's: a ring of 2048 + 256
  geometry->wide_rows = FLYX_MAX_ROWS;
  const int64_t ring = op_sizing::block_drafter_ring_slots(kWindow, kBlock, geometry->rows_cap, geometry->wide_rows,
                                                           geometry->kv_cap);
  KvCache probe{};
  probe.window = kWindow;
  ManifestRequest bound_probe;
  bound_probe.kv_geometry = geometry;
  check(ring == 2304 && probe.ring_slots(bound_probe) == ring,
        "window taps: the backend's block drafter ring and the bound cache's ring agree (2048 + 256)");
  const auto request = [&](int pass_rows, int sub_rows, bool bound) {
    ManifestRequest r;
    r.phase = ManifestPhase::prefill;
    r.order = sub_rows > 0 ? ManifestOrder::layer_by_layer : ManifestOrder::pass_by_pass;
    r.rows = kRows, r.pass_rows = pass_rows, r.sub_rows = sub_rows, r.context = kRows, r.speculation = true;
    if (bound) r.kv_geometry = geometry;
    return r;
  };
  const auto gen = [](const ModuleNode& t, const ManifestRequest& r) {
    const GeneratedManifest g = flyx::models::common::generate_tree_manifest(t, r, {}, nullptr, nullptr);
    check(g.manifest.refusal.empty(), "window taps: the manifest is made (" + g.manifest.refusal + ")");
    return g.manifest;
  };
  struct TapView {
    std::vector<int> taps;
    std::vector<uint64_t> tap_bytes;
    // per step with a tap use: (kind, slice, rows, offset, bytes, write)
    struct Use {
      StepKind kind;
      int slice, rows;
      uint64_t offset, bytes;
      bool write;
    };
    std::vector<Use> uses;
    std::vector<const ResourceStep*> contexts;
  };
  const auto view = [](const ResourceManifest& m) {
    TapView v;
    for (const auto& o : m.objects)
      if (o.kind == ObjectKind::feature_tap) v.taps.push_back(o.id), v.tap_bytes.push_back(o.bytes);
    for (const auto& st : m.steps) {
      if (st.kind == StepKind::drafter_context) v.contexts.push_back(&st);
      for (const auto& u : st.uses)
        if (std::find(v.taps.begin(), v.taps.end(), u.object) != v.taps.end())
          v.uses.push_back({st.kind, st.slice, st.rows, u.offset, u.bytes, u.access != Access::read});
    }
    return v;
  };

  // 32K in four 8K sub-passes: the taps hold the last 2304 rows, all of them in sub-pass 3, from 6144 rows in.
  const ModuleNode windowed = build(kWindow);
  const ResourceManifest lbl = gen(windowed, request(kRows, kSub, true));
  const TapView w = view(lbl);
  bool sized = w.taps.size() == 2;
  for (uint64_t b : w.tap_bytes) sized = sized && b == uint64_t(ring) * row_bytes;
  check(sized, "window taps: each tap holds the ring's rows (2304 x hidden x 4 bytes), not the pass's 32768");
  bool tail_only = !w.uses.empty();
  int writes = 0, reads = 0;
  for (const auto& u : w.uses) {
    tail_only = tail_only && u.slice == 3 && u.offset == 0 && u.bytes == uint64_t(ring) * row_bytes;
    (u.write ? writes : reads) += 1;
  }
  check(tail_only && writes == 2 && reads == 2,
        "window taps: sub-passes 0..2 name no tap; sub-pass 3 writes and reads each tap's 2304 rows at its start");
  bool ctx_ok = w.contexts.size() == 1;
  if (ctx_ok) {
    const ResourceStep& st = *w.contexts[0];
    ctx_ok = st.slice == 3 && st.rows == ring && st.pos_begin == kRows - ring;
    for (const auto& op : st.workspace_ops) ctx_ok = ctx_ok && op.bytes == uint64_t(ring) * 1024;
  }
  check(ctx_ok, "window taps: one context step, sub-pass 3's last 2304 rows from position 30464, carved for them");

  // A pass by pass prompt past the ring: the same tail; one no longer than the ring keeps every row.
  const ResourceManifest pbp_m = gen(windowed, request(4096, 0, true));  // (view points into it)
  const TapView pbp = view(pbp_m);
  bool pbp_ok = pbp.contexts.size() == 8 && !pbp.tap_bytes.empty();
  for (uint64_t b : pbp.tap_bytes) pbp_ok = pbp_ok && b == uint64_t(ring) * row_bytes;
  for (const ResourceStep* st : pbp.contexts) pbp_ok = pbp_ok && st->rows == ring && st->pos_begin % 4096 == 4096 - ring;
  check(pbp_ok, "window taps, pass by pass: each 4096-row pass taps and contexts its last 2304 rows");
  const ResourceManifest short_m = gen(windowed, request(2048, 0, true));
  const TapView short_pass = view(short_m);
  bool short_ok = short_pass.contexts.size() == 16;
  for (uint64_t b : short_pass.tap_bytes) short_ok = short_ok && b == 2048 * row_bytes;
  for (const ResourceStep* st : short_pass.contexts) short_ok = short_ok && st->rows == 2048;
  check(short_ok, "window taps: a pass no longer than the ring keeps every row");

  // No window, or no bound geometry: every row of every sub-pass, as before.
  const auto untrimmed = [&](const ResourceManifest& m) {
    const TapView v = view(m);
    bool ok = v.taps.size() == 2 && v.contexts.size() == 4;
    for (uint64_t b : v.tap_bytes) ok = ok && b == uint64_t(kRows) * row_bytes;
    for (const auto& u : v.uses) ok = ok && u.offset == uint64_t(u.slice) * kSub * row_bytes && u.bytes == kSub * row_bytes;
    for (size_t s = 0; s < v.contexts.size(); ++s)
      ok = ok && v.contexts[s]->slice == int(s) && v.contexts[s]->rows == kSub &&
           v.contexts[s]->pos_begin == int64_t(s) * kSub;
    return ok && v.uses.size() == 4 * 2 + 4 * 2;
  };
  check(untrimmed(gen(build(0), request(kRows, kSub, true))), "window taps: a drafter without a window taps every row");
  check(untrimmed(gen(windowed, request(kRows, kSub, false))), "window taps: an unbound request taps every row");

  // The same objects and steps but the taps' bytes and the trimmed slices' uses: decoding is untouched.
  ManifestRequest dec;
  dec.phase = ManifestPhase::decode, dec.round_rows = FLYX_MAX_ROWS, dec.context = kRows, dec.speculation = true;
  dec.kv_geometry = geometry;
  const ResourceManifest d0 = gen(build(0), dec), d1 = gen(windowed, dec);
  bool dec_same = d0.objects.size() == d1.objects.size() && d0.steps.size() == d1.steps.size();
  for (size_t i = 0; dec_same && i < d0.objects.size(); ++i)
    dec_same = d0.objects[i].bytes == d1.objects[i].bytes && d0.objects[i].name == d1.objects[i].name;
  check(dec_same, "window taps: a round's manifest is the same with or without the window");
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
  const uint64_t kept = a(R * uint64_t(H) * 4) + a(pairs * 4) + a(pairs * 4);  // post_raw, ids, weights
  const uint64_t exec = a(pairs * std::max(2 * I, H) * 4) + a(pairs * I * 4) + a(pairs * 4) +
                        a(op_sizing::moe_task_room_bound(int(pairs), E) * 12) + a(op_sizing::kMoeTaskClasses * 4) +
                        a(op_sizing::generic_moe_stage_bytes(R, H, K, I, mxfp4));
  check(op_sizing::generic_moe_exec_bytes(R, moe) == exec,
        "MoE execution buffers: gate|up rows, activations, pairs, tasks, task classes and stage, each 256-aligned");

  // A round (and a decode row): every piece in sequence, the experts' on top of the layer's.
  for (const int rows : {1, 16, R}) {
    const uint64_t p = uint64_t(rows) * K;
    const uint64_t seq = a(rows * uint64_t(H) * 4) + a(p * 4) + a(p * 4) + op_sizing::generic_moe_exec_bytes(rows, moe);
    check(op_sizing::generic_workspace_bytes(rows, moe, false) ==
              op_sizing::generic_workspace_bytes(rows, dense, false) + seq,
          "generic round workspace: a MoE model's experts' rows, ids, weights, pairs, tasks and stage on top of the "
          "layer's (no overlay at " + std::to_string(rows) + " rows)");
  }

  // A prefill pass: the experts' execution buffers overlay slots p, a and b, h taken apart from slot b.
  const op_sizing::GenericWorkspaceParts dp = op_sizing::generic_workspace_parts(R, dense, true);
  const op_sizing::GenericWorkspaceParts mp = op_sizing::generic_workspace_parts(R, moe, true);
  check(!dp.overlay && dp.h == 0 && dp.moe_kept == 0 && dp.moe_exec == 0 &&
            dp.total() == op_sizing::generic_workspace_bytes(R, dense, true),
        "a dense prefill pass: no experts, no overlay, h inside slot b");
  check(mp.overlay && mp.prefix == dp.prefix && mp.moe_kept == kept && mp.moe_exec == exec &&
            mp.h == a(uint64_t(R) * H * 4),
        "a MoE prefill pass: post_raw, ids and weights kept, h apart, the experts' buffers overlaid");
  // This layer's slot b is its queries and attention partials (wider than h): slot b without h is all of it.
  check(mp.slots == dp.slots, "slot b without h: the layer's queries and partials, as wide as slot b here");
  check(exec > mp.slots && op_sizing::generic_workspace_bytes(R, moe, true) == dp.prefix + kept + mp.h + exec,
        "experts wider than the slots (gpt-oss's shapes): the overlay takes the experts' bytes");
  const uint64_t sequential = op_sizing::generic_workspace_bytes(R, dense, true) + kept + exec;
  check(op_sizing::generic_workspace_bytes(R, moe, true) == sequential - mp.slots + mp.h &&
            op_sizing::generic_workspace_bytes(R, moe, true) < sequential,
        "the overlay saves the slots' bytes less h's against the sequential layout");

  // Narrow experts (8 of 64 columns, top 1): the slots wider than the experts' buffers, the overlay takes theirs.
  op_sizing::GenericWorkspaceDims narrow = dense;
  narrow.moe_experts = 8;
  narrow.moe_topk = 1;
  narrow.moe_inter = 64;
  narrow.moe_stage = blocks;
  const op_sizing::GenericWorkspaceParts np = op_sizing::generic_workspace_parts(R, narrow, true);
  const uint64_t narrow_exec = op_sizing::generic_moe_exec_bytes(R, narrow);
  check(np.overlay && narrow_exec < np.slots &&
            op_sizing::generic_workspace_bytes(R, narrow, true) ==
                dp.prefix + a(uint64_t(R) * H * 4) + a(uint64_t(R) * 4) + a(uint64_t(R) * 4) + np.h + np.slots,
        "slots wider than the experts' buffers: the overlay takes the slots' bytes, the experts add none");
  check(op_sizing::generic_workspace_bytes(R, narrow, false) ==
            op_sizing::generic_workspace_bytes(R, dense, false) + a(uint64_t(R) * H * 4) + a(uint64_t(R) * 4) +
                a(uint64_t(R) * 4) + narrow_exec,
        "a round of narrow experts keeps them in sequence");

  // A layer without attention partials wider than h (GDN outputs narrower than the hidden rows, no queries): slot b
  // was h, so h apart leaves slot b with the GDN output alone.
  op_sizing::GenericWorkspaceDims gdn = dense;
  gdn.q = gdn.n_heads = gdn.head_dim = 0;
  gdn.has_global_attn = false;
  gdn.gdn_o = 1024;
  op_sizing::GenericWorkspaceDims gdn_moe = gdn;
  gdn_moe.moe_experts = E;
  gdn_moe.moe_topk = K;
  gdn_moe.moe_inter = I;
  gdn_moe.moe_stage = mxfp4;
  const op_sizing::GenericWorkspaceParts gp = op_sizing::generic_workspace_parts(R, gdn, true);
  const op_sizing::GenericWorkspaceParts gmp = op_sizing::generic_workspace_parts(R, gdn_moe, true);
  check(gp.slots - gmp.slots == a(uint64_t(R) * H * 4) - a(uint64_t(R) * 1024 * 4) && gmp.h == a(uint64_t(R) * H * 4),
        "slot b without h: the GDN output's rows alone");

  moe.moe_lora = true;
  check(op_sizing::generic_workspace_bytes(R, moe, true) ==
                dp.prefix + kept + a(pairs * 4) + mp.h + std::max(exec, mp.slots) &&
            op_sizing::generic_workspace_bytes(R, moe, false) ==
                op_sizing::generic_workspace_bytes(R, dense, false) + kept + a(pairs * 4) +
                    op_sizing::generic_moe_exec_bytes(R, moe),
        "generic workspace: expert adapters' ids, kept outside the overlay");
}

// A prefill pass's HC norm and PLE rows in the generic carve (state.cpp's carve_prefill_workspace) at Qwen4-35B-A3B's
// shapes: hidden 2048 over 4 streams (W 8192), proj 12288, act 8192, GDN 16/32 x 128, attention 16 heads (2 K/V) of
// 256, PLE 16 heads x 128 (input W + 1), 256 experts (top 8, inter 512).  Before, the pass carried hc_norm
// (rows x W floats) in its carried buffers and took the PLE embedded and input rows apart from slots p, a and b; now
// the PLE rows share slot a with the activations (and GDN's chunk scratch) and hc_norm sits in slot b, apart from h,
// beside the queries and partials.  At these shapes both fit inside what the slots already held: the step's workspace
// is the bytes it would be without HC or PLE, and the pass saves the carry's hc_norm and both PLE takes outright.
void test_generic_hc_ple_workspace() {
  constexpr int H = 2048, C = 4, W = C * H, Z = 16 * 128;
  op_sizing::GenericWorkspaceDims base{};
  base.hidden = H;
  base.k_max = W;
  base.proj = 12288;
  base.act = W;
  base.q = 16 * 256;
  base.gdn_o = 32 * 128;
  base.n_heads = 16;
  base.head_dim = 256;
  base.gdn_nk = 16;
  base.gdn_nv = 32;
  base.gdn_dk = base.gdn_dv = 128;
  base.q8_parts = true;
  base.has_global_attn = true;
  base.moe_experts = 256;
  base.moe_topk = 8;
  base.moe_inter = 512;
  op_sizing::GenericWorkspaceDims full = base;
  full.hc_streams = C;
  full.ple_embed = Z;
  full.ple_input = W + 1;
  const auto a = [](uint64_t b) { return op_sizing::align_up(b, op_sizing::kBufferAlignBytes); };
  const auto mib = [](uint64_t b) { return double(b) / double(1 << 20); };
  for (const int R : {8192, 16384}) {
    const uint64_t r = uint64_t(R);
    const op_sizing::GenericWorkspaceParts bp = op_sizing::generic_workspace_parts(R, base, true);
    const op_sizing::GenericWorkspaceParts fp = op_sizing::generic_workspace_parts(R, full, true);
    const std::string at = std::to_string(R) + " rows";
    // Slot a already holds GDN's chunk scratch (wider than W + 1 per row), slot b the queries and split partials
    // (wider than W per row): the PLE rows and the HC norm add nothing.
    check(op_sizing::gdn_prefill_floats(R, 16, 32, 128, 128) >= r * uint64_t(W + 1),
          at + ": GDN's chunk scratch is wider than PLE's input rows (slot a)");
    check(fp.prefix == bp.prefix && fp.moe_kept == bp.moe_kept && fp.moe_exec == bp.moe_exec && fp.h == bp.h &&
              fp.slots == bp.slots && fp.overlay && fp.total() == bp.total(),
          at + ": the HC norm in slot b and the PLE rows in slot a fit what the slots held: no workspace bytes added");
    const uint64_t hc_norm = a(r * uint64_t(W) * sizeof(float));                    // the old carry's hc_norm
    const uint64_t ple = a(r * uint64_t(Z) * sizeof(float)) + a(r * uint64_t(W + 1) * sizeof(float));  // old takes
    const uint64_t before = bp.total() + ple + hc_norm, after = fp.total();
    check(before - after == hc_norm + ple, at + ": the pass saves the carried hc_norm and both PLE takes");
    check(hc_norm == (r * 32768) && ple == r * 8192 + a(r * 32772),
          at + ": hc_norm is 32 KiB a row, the PLE rows 8 KiB + 32 KiB + 4 B a row");
    std::printf("  qwen4-35b-a3b shape, %d rows: generic workspace %.1f MiB (unchanged), saved %.1f MiB "
                "(hc_norm %.1f + PLE rows %.1f)\n",
                R, mib(after), mib(before - after), mib(hc_norm), mib(ple));
    // A round: the PLE rows after the GEMM staging, in sequence, and no HC norm (the round's arena holds it).
    for (const int rows : {1, 16}) {
      const uint64_t rr = uint64_t(rows);
      check(op_sizing::generic_workspace_bytes(rows, full, false) ==
                op_sizing::generic_workspace_bytes(rows, base, false) + a(rr * uint64_t(Z) * sizeof(float)) +
                    a(rr * uint64_t(W + 1) * sizeof(float)),
            std::to_string(rows) + "-row round: the PLE rows in sequence, no HC norm in the workspace");
    }
  }
  // Without the MoE overlay (a dense HC model): h stays in slot b, so the HC norm goes past h's rows.  At these shapes
  // slot b's queries and split partials (a global layer's) are wider than h plus the norm: still no bytes added.  (A
  // slot b narrower than that widens to it: test_op_sizing_formulas' HC MTP case.)
  op_sizing::GenericWorkspaceDims dense = full, dense_base = base;
  dense.moe_experts = dense_base.moe_experts = 0;
  const int R = 8192;
  const uint64_t r = uint64_t(R);
  const op_sizing::GenericWorkspaceParts dp = op_sizing::generic_workspace_parts(R, dense, true);
  const op_sizing::GenericWorkspaceParts dbp = op_sizing::generic_workspace_parts(R, dense_base, true);
  const uint64_t slot_b = dbp.slots - a(r * 12288 * 4) - a(op_sizing::gdn_prefill_floats(R, 16, 32, 128, 128) * 4);
  const uint64_t h_and_norm = a((op_sizing::align_up(r * H, 64) + r * uint64_t(W)) * 4);
  check(!dp.overlay && dp.h == 0 && slot_b >= h_and_norm && dp.slots == dbp.slots && dp.total() == dbp.total(),
        "a dense HC pass: h's rows plus the HC norm fit slot b's queries and partials, no bytes added");

  // Part 2 + Part 3: BF16 T/A GDN prefill sizing, index_proj in slot a after R * act, and hc_norm overlaid after
  // non-GDN slot a inside the MoE overlay.
  for (const int rows : {8192, 16384}) {
    const uint64_t rr = uint64_t(rows);
    const uint64_t rg = std::max<uint64_t>(rr, 2 * op_sizing::kGdnChunkSize);
    const uint64_t max_chunks = (rg + 2ull * op_sizing::kGdnChunkSize - 2ull) / op_sizing::kGdnChunkSize;
    const uint64_t gdn_old_o_v = max_chunks * 32ull * (2ull * 32 * 32 + 2ull * 32);
    const uint64_t gdn_new_o_v = max_chunks * 32ull * (32ull * 32 + 2ull * 32);
    const uint64_t gdn_body = rg * (32ull * 128 + 2ull * 16 * 128 + 2ull * 32);
    check(op_sizing::gdn_prefill_floats(rows, 16, 32, 128, 128) == gdn_new_o_v + gdn_body,
          "gdn_prefill_floats sizes BF16 T/A intermediates (1088 floats per chunk-head)");
    check((gdn_old_o_v - gdn_new_o_v) * sizeof(float) == max_chunks * 32ull * 1024ull * sizeof(float),
          "gdn_prefill_floats saves one 32x32 bf16-halved chunk-head matrix (32.1 MiB @ 8K, 64.1 MiB @ 16K)");

    // QSA index_proj = (1 + 4) * 128 = 640 fits inside slot a after R * act (256 + 20 = 276 <= 292.1 MiB @ 8K):
    // prefix shrinks by 20 MiB (40 MiB @ 16K) and total adds 0 bytes beside the MoE overlay.
    op_sizing::GenericWorkspaceDims qsa = full;
    qsa.index_proj = 5 * 128;
    const op_sizing::GenericWorkspaceParts fp = op_sizing::generic_workspace_parts(rows, full, true);
    const op_sizing::GenericWorkspaceParts qp = op_sizing::generic_workspace_parts(rows, qsa, true);
    check(qp.overlay && qp.prefix == fp.prefix && qp.slots == fp.slots && qp.total() == fp.total(),
          "QSA index_proj = 640 fits in slot a after R * act beside MoE overlay: 0 bytes added");
    // Larger index_proj that overflows GDN widens slot a to a(R*act*4) + a(R*index_proj*4), still outside prefix.
    op_sizing::GenericWorkspaceDims wide_ix = full;
    wide_ix.index_proj = 33 * 128;  // 4224 -> 132 MiB @ 8K; 256 + 132 = 388 > 292.1 MiB
    const op_sizing::GenericWorkspaceParts wp = op_sizing::generic_workspace_parts(rows, wide_ix, true);
    const uint64_t gdn_a = a(op_sizing::gdn_prefill_floats(rows, 16, 32, 128, 128) * sizeof(float));
    const uint64_t ix_a = a(rr * uint64_t(W) * sizeof(float)) + a(rr * uint64_t(wide_ix.index_proj) * sizeof(float));
    check(wp.prefix == fp.prefix && wp.slots == fp.slots + (ix_a - gdn_a),
          "wide index_proj widens slot a by (act + index_proj - gdn) while staying out of prefix");
    // Decode rounds and dense prefill keep index_proj in the prefix.
    for (const int dec_r : {1, 16}) {
      check(op_sizing::generic_workspace_bytes(dec_r, qsa, false) ==
                op_sizing::generic_workspace_bytes(dec_r, full, false) +
                    a(uint64_t(dec_r) * uint64_t(qsa.index_proj) * sizeof(float)),
            "decode rounds keep index_proj in prefix");
    }
    op_sizing::GenericWorkspaceDims dense_qsa = qsa;
    dense_qsa.moe_experts = 0;
    const op_sizing::GenericWorkspaceParts dqp = op_sizing::generic_workspace_parts(rows, dense_qsa, true);
    const op_sizing::GenericWorkspaceParts dfp = op_sizing::generic_workspace_parts(rows, dense, true);
    check(!dqp.overlay && dqp.prefix == dfp.prefix + a(rr * uint64_t(qsa.index_proj) * sizeof(float)) &&
              dqp.slots == dfp.slots,
          "dense prefill (no MoE overlay) keeps index_proj in prefix");
  }

  // hc_norm overlaid after non-GDN slot a: when slot b (GDN/attention) is narrower than hc_norm, hc_norm no longer
  // inflates slot b on top of GDN's chunk scratch.
  {
    op_sizing::GenericWorkspaceDims narrow_b = full;
    narrow_b.has_global_attn = false;
    narrow_b.n_heads = 16;
    narrow_b.head_dim = 128;
    narrow_b.q = 16 * 128;  // q (64 MiB) + state (68 MiB) = 132 MiB < hc_norm (256 MiB) @ 8K
    narrow_b.gdn_o = 16 * 128;
    op_sizing::GenericWorkspaceDims narrow_b_no_hc = narrow_b;
    narrow_b_no_hc.hc_streams = 0;
    const int R8 = 8192;
    const uint64_t r8 = uint64_t(R8);
    const op_sizing::GenericWorkspaceParts with_hc = op_sizing::generic_workspace_parts(R8, narrow_b, true);
    const op_sizing::GenericWorkspaceParts no_hc = op_sizing::generic_workspace_parts(R8, narrow_b_no_hc, true);
    const uint64_t p_b = a(r8 * uint64_t(narrow_b.proj) * sizeof(float));
    const uint64_t gdn_a = a(op_sizing::gdn_prefill_floats(R8, 16, 32, 128, 128) * sizeof(float));
    const uint64_t hc_a = a(r8 * uint64_t(narrow_b.ple_input) * sizeof(float));
    const uint64_t hc_n = a(r8 * uint64_t(W) * sizeof(float));
    // With PLE (hc_a = 256.03 MiB), hc_a + hc_norm = 512.03 > a + b (292.13 + 132 = 424.13), saving GDN - hc_a = 36.1 MiB
    // vs putting hc_norm in slot b (292.13 + 256 = 548.13).
    check(with_hc.slots == p_b + hc_a + hc_n && with_hc.slots < p_b + gdn_a + hc_n,
          "hc_norm after non-GDN slot a saves GDN overhang over placing hc_norm in slot b");
    // Without PLE and with act = 4096 (hc_a = 128 MiB): hc_a + hc_norm = 384 <= a + b (424.13), so hc_norm adds 0 bytes!
    op_sizing::GenericWorkspaceDims slim = narrow_b;
    slim.act = 4096;
    slim.ple_embed = slim.ple_input = 0;
    op_sizing::GenericWorkspaceDims slim_no_hc = slim;
    slim_no_hc.hc_streams = 0;
    const op_sizing::GenericWorkspaceParts sp = op_sizing::generic_workspace_parts(R8, slim, true);
    const op_sizing::GenericWorkspaceParts snp = op_sizing::generic_workspace_parts(R8, slim_no_hc, true);
    check(sp.slots == snp.slots && sp.total() == snp.total(),
          "hc_norm after non-GDN slot a adds 0 bytes when hc_a + hc_norm <= GDN + slot_b");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string plans_dir = argc > 1 ? argv[1] : "tools/plans";
  test_typed_ports_and_valid_bytes();
  test_kv_slot_size_matches_backend_layout();
  test_op_sizing_formulas();
  test_tree_structure_and_time_hook();
  test_subtree_placement_and_host_compute();
  test_mode_a_regression_synthetic();
  test_mode_b_and_group1_synthetic(plans_dir);
  test_generic_hybrid_gdn_attn_tree_and_op_sizing();
  test_shared_embed_reads();
  test_window_drafter_tail_taps();
  test_generic_moe_workspace();
  test_generic_hc_ple_workspace();

  if (argc > 2 && argv[2][0] != '\0') {
    run_real_model_suite(plans_dir, argv[2]);
  }
  return flyx::test::finish("model_tree_test");
}
