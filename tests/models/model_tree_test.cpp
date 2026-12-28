// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Tests for the nested ModelTree (core/interfaces/model_tree.h), shared op sizing (core/interfaces/op_sizing.h),
// Inkling-2 tree builder & Mode A/Mode B manifest generator (models/inkling2/model_tree.{h,cpp}):
//   * typed ports and per-object valid_bytes(request, step) (including KV ring sink/ring_pad & wrap);
//   * shared op_sizing formulas against backend kernel formulas;
//   * loop-node weight sharing, per-expert packed leaves (group size 1 vs 8), and compute-time hook stub;
//   * node-scoped placement with subtree inheritance and host_compute MoE GPU/CPU splitting;
//   * Mode A: its manifests walk, at all four required shapes;
//   * Mode B walk with tools/plans/inkling2-32k-ring2.json and decode group-1 vs group-8 placement.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <initializer_list>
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
#include "models/inkling2/model_tree.h"
#include "tests/common/check.h"
#include "tests/models/inkling2_test_layout.h"

using namespace flyx;
using flyx::test::check;
using interfaces::Access;
using interfaces::GeneratedManifest;
using interfaces::HiddenVector;
using interfaces::KvCache;
using interfaces::ManifestGenOptions;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::Probabilities;
using interfaces::RecurrentState;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepContext;
using interfaces::StepKind;
using interfaces::StepUse;
using interfaces::TokenIds;
using interfaces::ValidSpan;
using interfaces::WeightBlock;
namespace op_sizing = interfaces::op_sizing;
namespace inkling2 = flyx::models::inkling2;

namespace {

test::InklingLayout small_layout(bool drafter) { return test::small_inkling_layout(drafter); }

ModuleNode make_mlp_layers(flyx::models::common::ModelTreeBuilder& tb, int hidden, int count) {
  const auto no_ws = [](int, bool) -> std::vector<interfaces::WorkspaceOp> { return {}; };
  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  for (int p = 0; p < count; ++p) {
    ModuleNode layer = tb.make_node("L" + std::to_string(p), ModuleKind::layer, p);
    ModuleNode mlp = tb.make_node("L" + std::to_string(p) + ".mlp", ModuleKind::mlp, p);
    mlp.dims.hidden = hidden;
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
  return body;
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
  req.kv_format = kv_storage::KvFormat::fp8;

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

  // A bind its prompt's passes share (ManifestRequest::prompt_begin) holds what the prompt's earlier passes read: from
  // the window before the prompt's first row, never less than the step's own reads; the writes stay the step's own.
  const auto same_spans = [](const std::vector<ValidSpan>& a, const std::vector<ValidSpan>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].slice != b[i].slice || a[i].offset != b[i].offset || a[i].bytes != b[i].bytes ||
          a[i].has_write != b[i].has_write || a[i].write_offset != b[i].write_offset ||
          a[i].write_bytes != b[i].write_bytes)
        return false;
    }
    return true;
  };
  StepContext later = step;
  later.rows = 100;
  later.pos_begin = 3000;
  later.pos_end = 3100;
  const uint64_t srb = skv.row_bytes(req);
  const auto ring_own = skv.valid_spans(req, later);
  check(ring_own.size() == 2 && ring_own[0].offset == 697 * srb && ring_own[0].bytes == 583 * srb &&
            ring_own[1].offset == 0 && ring_own[1].bytes == 540 * srb,
        "a ring step reads its window and rows [1977, 3100): slots [697, 1280) and [0, 540)");
  ManifestRequest shared = req;
  shared.prompt_begin = 2000;
  const auto ring_shared = skv.valid_spans(shared, later);
  check(ring_shared.size() == 1 && ring_shared[0].offset == 0 && ring_shared[0].bytes == 1280 * srb &&
            ring_shared[0].write_bytes == 100 * srb,
        "a ring its prompt's passes share from 2000 holds [977, 3100), a period and more: the whole ring");
  shared.prompt_begin = 3000;
  check(same_spans(skv.valid_spans(shared, later), ring_own), "a prompt beginning at the step: the step's own reads");
  shared.prompt_begin = 2000;
  check(same_spans(gkv.valid_spans(shared, step), gkv.valid_spans(req, step)),
        "a global cache reads every position before the step anyway");

  ManifestRequest small = req;
  small.context = 480;  // 512 positions: a 256-row window's ring would be no fewer slots, so its cache is linear
  KvCache lkv = skv;
  lkv.window = 256;
  check(!lkv.is_ring(small) && lkv.total_slots(small) == 512, "a 256-row window over 512 positions is linear");
  StepContext mid = step;
  mid.rows = 50;
  mid.pos_begin = 400;
  mid.pos_end = 450;
  const uint64_t lrb = lkv.row_bytes(small);
  const auto lin_own = lkv.valid_spans(small, mid);
  check(lin_own.size() == 1 && lin_own[0].offset == 145 * lrb && lin_own[0].bytes == 305 * lrb,
        "a linear window step reads [145, 450)");
  small.prompt_begin = 300;
  const auto lin_shared = lkv.valid_spans(small, mid);
  check(lin_shared.size() == 1 && lin_shared[0].offset == 45 * lrb && lin_shared[0].bytes == 405 * lrb &&
            lin_shared[0].write_offset == 400 * lrb && lin_shared[0].write_bytes == 50 * lrb,
        "a linear window its prompt's passes share from 300 reads [45, 450) and writes the step's [400, 450)");

  // RecurrentState (ShortConv): the backend window is FLYX_ROUND_SLOTS rounds of (conv - 1) frames
  // (ShortConvBuf::win, session_state.cpp), and paged binding requires the object to hold exactly that.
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
  // A prompt pass of more rows than one MoE slice reads, or copies, the experts each slice routes to: once a slice,
  // three slices here (two whole, one of 1000 rows); MXFP4 experts' passes run in one.
  ew.n_experts = 16384;
  ew.top_k = 1;
  StepContext wide;
  wide.phase = ManifestPhase::prefill;
  wide.rows = 2 * op_sizing::kMoePrefillSliceRows + 1000;
  auto touched = [&](int rows) { return op_sizing::expected_expert_touch_share(rows, 1, 16384); };
  const double sliced = 2 * touched(op_sizing::kMoePrefillSliceRows) + touched(1000);
  check(op_sizing::moe_prefill_slices(wide.rows, true, false) == 3 && sliced > 1.0,
        "a wide pass's slices touch more than the whole group between them");
  check(ew.read_in_place_bytes(wide) == uint64_t(std::ceil(100000.0 * sliced)),
        "a sliced prompt pass reads its experts once a slice");
  ew.dtype = FLYX_DT_GGML_MXFP4;
  check(ew.read_in_place_bytes(wide) == uint64_t(std::ceil(100000.0 * touched(wide.rows))),
        "MXFP4 experts' prompt passes run in one slice");
  ew.dtype = FLYX_DT_BF16;
  wide.rows = op_sizing::kMoePrefillSliceRows;
  check(ew.read_in_place_bytes(wide) == uint64_t(std::ceil(100000.0 * touched(wide.rows))),
        "a pass of one slice reads its experts once");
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
  check(op_sizing::moe_pairs_and_tasks_bytes(32768, 8, 128) == 32768ull * 8 * (4 + 12) + 256,
        "MoE pairs & tasks uses sizeof(MoeTask) = 12 + kMoeTaskClasses * 4 (256-byte take() alignment)");

  // MoE NVFP4 W4A4 vs Q8 MMQ staging at 32768 rows (Inkling-2-Mini dims)
  const uint64_t nvfp4_stage = op_sizing::moe_stage_bytes(32768, 2304, 8, 1152, {.nvfp4 = true});
  const uint64_t q8_stage = op_sizing::moe_stage_bytes(32768, 2304, 8, 1152, {.q8_blocks = true});
  check(nvfp4_stage == op_sizing::moe_a4_stage_bytes(32768 * 8, 1152),
        "NVFP4 MoE stage matches moe_a4_fast_bytes (325 MiB)");
  check(q8_stage > nvfp4_stage && q8_stage == op_sizing::moe_q8_stage_bytes(32768ull * 8 * 1152),
        "Q8_0 MoE stage matches moe_q8_stage_bytes (396 MiB)");
  check(op_sizing::moe_stage_bytes(32768, 2304, 8, 1152, {.nvfp4 = true, .q8_blocks = true}) == q8_stage,
        "NVFP4 experts beside Q8_0 ones: the pass's 8-bit rows too");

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

  // LoRA down-projection partial buffer caps at kLoraEarlyRows (128, matching CUDA kLoraEarlyRows), and
  // head_workspace_bytes scores 1 row in prefill and all rows in decode.
  {
    op_sizing::GenericWorkspaceDims ld{};
    ld.hidden = 1024;
    ld.k_max = 1024;
    ld.proj = 2048;
    ld.act = 1024;
    ld.q = 1024;
    ld.n_heads = 8;
    ld.head_dim = 128;
    ld.lora = 24;
    ld.lora_part = op_sizing::lora_down_part_floats(24, 1024, 1);
    op_sizing::GenericWorkspaceDims no_lp = ld;
    no_lp.lora_part = 0;
    const uint64_t lp_128 = op_sizing::align_up(uint64_t(op_sizing::kLoraEarlyRows) * uint64_t(ld.lora_part) * 4, 256);
    check(op_sizing::kLoraEarlyRows == 128 &&
              op_sizing::generic_workspace_bytes(512, ld, true) ==
                  op_sizing::generic_workspace_bytes(512, no_lp, true) + lp_128,
          "generic_workspace_bytes caps LoRA down partials at kLoraEarlyRows (128)");
    check(op_sizing::head_workspace_bytes(4096, 1024, ld, true) ==
                  op_sizing::head_workspace_bytes(1, 1024, ld, true) &&
              op_sizing::head_workspace_bytes(8, 1024, ld, false) >
                  op_sizing::head_workspace_bytes(1, 1024, ld, false),
          "head_workspace_bytes uses 1 row in prefill and all rows in decode");
  }
}

void test_tree_structure_and_time_hook() {
  const ModuleNode tree = test::inkling_tree(small_layout(true));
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
}

void test_mode_a_synthetic() {
  const ModuleNode tree = test::inkling_tree(small_layout(true));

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
  mode_a.expert_group_size = 8;
  for (const auto& c : cases) {
    const ResourceManifest m = inkling2::generate_manifest(tree, c.req, mode_a).manifest;
    const auto wr = plan::walk(m, plan::floor_plan(m));
    check(wr.valid, std::string("walk() valid on Mode A synthetic ") + c.name);
  }
}

void test_expert_grouping_synthetic(const std::string& plans_dir) {
  std::string err;
  plan::HandPlan ring2;
  check(plan::load_hand_plan_file(plans_dir + "/inkling2-32k-ring2.json", &ring2, &err),
        "load inkling2-32k-ring2.json (" + err + ")");
  ManifestRequest base;
  base.context = 33280;
  const ManifestRequest ring_req = plan::hand_plan_request(ring2, base);

  const ModuleNode tree = test::inkling_tree(small_layout(false));

  ManifestGenOptions opt_a8{8};
  ManifestGenOptions opt_a1{1};
  const auto ga8 = inkling2::generate_manifest(tree, ring_req, opt_a8);
  const auto ga1 = inkling2::generate_manifest(tree, ring_req, opt_a1);
  check(ga1.manifest.steps.size() == ga8.manifest.steps.size(), "group size 1 has same step count as group size 8");

  plan::WalkPlan wp_a8, wp_a1;
  check(plan::build_hand_plan_walk(ring2, ga8.manifest, &wp_a8, &err), "ring2 builds on Mode A g8");
  check(plan::build_hand_plan_walk(ring2, ga1.manifest, &wp_a1, &err), "ring2 builds on Mode A g1");

  plan::WalkOptions wo;
  wo.detail = true;
  const auto wr_a8 = plan::walk(ga8.manifest, wp_a8, wo);
  const auto wr_a1 = plan::walk(ga1.manifest, wp_a1, wo);
  check(wr_a8.valid && wr_a1.valid, "ring2 walks valid for Mode A g8 and g1");
  check(wr_a8.peak_bytes == wr_a1.peak_bytes, "Mode A g1 logical byte peak equals Mode A g8");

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
  check_expert_ranges(ga1.manifest, 1u, "Mode A g=1");
  ManifestGenOptions opt_a6{6};
  check_expert_ranges(inkling2::generate_manifest(tree, ring_req, opt_a6).manifest, 6u, "Mode A g=6 (partial tail)");
}

void test_kv_slot_size_matches_backend_layout() {
  // Verify every KV object's per-plane slot size matches the CUDA backend's KvBuf layout
  // (row_all = n_kv * head_dim * (fp8 ? 1 : 2) + (fp8 ? n_kv * 4 : 0), backends/cuda/runtime/paged/bind_kv.cpp)
  // for BOTH kv_fp8=true and kv_fp8=false, across global layers, sliding-window layers, and drafter layers.
  auto check_layout = [](const test::InklingLayout& L, const char* tag) {
    const ModuleNode tree = test::inkling_tree(L);
    for (bool kv_fp8 : {true, false}) {
      ManifestRequest req;
      req.phase = ManifestPhase::prefill;
      req.rows = 1024;
      req.pass_rows = 1024;
      req.context = 4096;
      req.kv_format = kv_fp8 ? kv_storage::KvFormat::fp8 : kv_storage::KvFormat::binary16;
      req.speculation = L.drafter.present;
      ManifestGenOptions opts;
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
          // Drafter KV stays binary16 regardless of req.kv_fp8 (loader/bind.cpp): a slot of its K or V plane.
          const uint64_t slot_bytes = uint64_t(L.drafter.n_kv) * uint64_t(L.drafter.head_dim) * 2u;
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
  mini_swa.allow_scaled = true;
  ManifestRequest r32;
  r32.rows = 32768;
  r32.pass_rows = 32768;
  r32.context = 33280;
  r32.kv_format = kv_storage::KvFormat::fp8;
  check(mini_swa.format(r32) == kv_storage::KvFormat::fp8, "Inkling-2-Mini SWA-1024 cache uses FP8 when req.kv_format=fp8");
  check(mini_swa.row_bytes(r32) == 2ull * 1056, "Inkling-2-Mini SWA-1024 FP8 K+V row is 2 * 1056 B");
  check(mini_swa.capacity_bytes(r32) / 2 == 1280ull * 1056,
        "Inkling-2-Mini SWA-1024 FP8 plane is 1280 * 1056 = 1351680 B");
  r32.kv_format = kv_storage::KvFormat::binary16;
  check(mini_swa.format(r32) == kv_storage::KvFormat::binary16, "Inkling-2-Mini SWA-1024 cache uses BF16 when req.kv_format=binary16");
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
  check(op_sizing::decode_once_sub(FLYX_DT_GGML_Q4_K) == 0,
        "the manifests quote no Q4_K decode-once staging (the backend's floor sizes it)");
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
  root.children.push_back(tb.make_head(5120, 248320, 350ull << 20, /*tied=*/false, true, FLYX_DT_GGML_Q6_K));

  // 1) Prefill pass-by-pass with zero custom hooks
  ManifestRequest pbp;
  pbp.phase = ManifestPhase::prefill;
  pbp.order = ManifestOrder::pass_by_pass;
  pbp.rows = 1024;
  pbp.pass_rows = 1024;
  pbp.context = 4096;
  pbp.kv_format = kv_storage::KvFormat::fp8;
  const GeneratedManifest gm_pbp = flyx::models::common::generate_tree_manifest(root, pbp, {}, nullptr);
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
  const GeneratedManifest gm_lbl = flyx::models::common::generate_tree_manifest(root, lbl, {}, nullptr);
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
  dec.kv_format = kv_storage::KvFormat::fp8;
  const GeneratedManifest gm_dec = flyx::models::common::generate_tree_manifest(root, dec, {}, nullptr);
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
    root.children.push_back(make_mlp_layers(tb, kH, 2));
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
    root.children.push_back(tb.make_head(kH, kVocab, 256, /*tied=*/false, false, FLYX_DT_BF16, no_ws));
    root.children.back().weights[0].embed_read = r.head;
    return root;
  };
  ManifestRequest dec;
  dec.phase = ManifestPhase::decode, dec.round_rows = 5, dec.context = 256, dec.speculation = true;
  ManifestRequest pre;
  pre.phase = ManifestPhase::prefill, pre.order = ManifestOrder::pass_by_pass;
  pre.rows = 48, pre.pass_rows = 16, pre.context = 256, pre.speculation = true;
  const auto gen = [](const ModuleNode& t, const ManifestRequest& r) {
    return flyx::models::common::generate_tree_manifest(t, r, {}, nullptr).manifest;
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
    root.children.push_back(make_mlp_layers(tb, kH, 2));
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
    kv.n_kv = 1, kv.head_dim = 32, kv.window = kWindow, kv.allow_scaled = false;
    dr.states.push_back({"drafter K/V 0", kv, ObjectKind::kv_exact, true, 0});
    for (int t = 1; t <= 2; ++t)  // after the first layer and after the last
      dr.inputs.push_back({"tap_" + std::to_string(t), HiddenVector{kH, FLYX_DT_F32}, ObjectKind::feature_tap, false,
                           t * 2});
    dr.scratch_fn = [](int rows, bool) -> std::vector<interfaces::WorkspaceOp> {
      return {{"context", uint64_t(rows) * 1024, {}}};
    };
    root.children.push_back(std::move(dr));
    root.children.push_back(tb.make_head(kH, kVocab, 256, /*tied=*/false, false, FLYX_DT_BF16, no_ws));
    return root;
  };
  auto geometry = std::make_shared<interfaces::SessionKvGeometry>();
  geometry->kv_cap = kRows + 256;
  geometry->rows_cap = 256;  // the CUDA session's: a ring of 2048 + 256
  geometry->wide_rows = FLYX_MAX_ROWS;
  const int64_t ring = 2304;
  geometry->draft_ring_slots = int(ring);
  const auto request = [&](int pass_rows, int sub_rows, bool bound) {
    ManifestRequest r;
    r.phase = ManifestPhase::prefill;
    r.order = sub_rows > 0 ? ManifestOrder::layer_by_layer : ManifestOrder::pass_by_pass;
    r.rows = kRows, r.pass_rows = pass_rows, r.sub_rows = sub_rows, r.context = kRows, r.speculation = true;
    if (bound) r.kv_geometry = geometry;
    return r;
  };
  const auto gen = [](const ModuleNode& t, const ManifestRequest& r) {
    const GeneratedManifest g = flyx::models::common::generate_tree_manifest(t, r, {}, nullptr);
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

  // Passes wider than a sliding-window target's session ring holds past its window (the widths a pass ring lets the
  // planner choose: a 4258-row prompt beside a 2.3K ring room), beside a context ring of 2368 slots.  The CUDA
  // backend sizes each context step's need and runs draft_context on the rows its node_rows gives (regions/plan.cpp:
  // the pass's last op_sizing::ring_context_rows, a slice's part of them from its first row, paged taps or not); the
  // manifest's drafter_context steps must name exactly those slices, rows and positions, and quote their workspace at
  // those rows, or the strict paged step preflight refuses the pass (a 4258-row carve past a 2368-row plan).
  {
    constexpr int64_t kMuseRing = 2368;
    auto muse = std::make_shared<interfaces::SessionKvGeometry>(*geometry);
    muse->draft_ring_slots = int(kMuseRing);
    struct Expect {
      int slice, rows;
      int64_t pos;
    };
    // The backend's rule (paged_tap_window's start, tap_slice_rows' slice arithmetic, draft_context's first row).
    const auto backend_rows = [&](int prompt, int pass_rows, int sub_rows) {
      std::vector<Expect> out;
      for (int at = 0; at < prompt; at += pass_rows) {
        const int chunk = std::min(pass_rows, prompt - at);
        const int start = chunk - interfaces::op_sizing::ring_context_rows(chunk, kMuseRing);
        const int sub = sub_rows > 0 ? sub_rows : chunk;
        for (int first = 0, s = 0; first < chunk; first += sub, ++s) {
          const int lo = std::max(first, start), hi = std::min(chunk, first + sub);
          if (lo < hi) out.push_back({s, hi - lo, int64_t(at) + lo});
        }
      }
      return out;
    };
    const auto same = [&](int prompt, int pass_rows, int sub_rows) {
      ManifestRequest r;
      r.phase = ManifestPhase::prefill;
      r.order = sub_rows > 0 ? ManifestOrder::layer_by_layer : ManifestOrder::pass_by_pass;
      r.rows = prompt, r.pass_rows = pass_rows, r.sub_rows = sub_rows, r.context = kRows, r.speculation = true;
      r.kv_geometry = muse;
      const ResourceManifest m = gen(windowed, r);
      const TapView v = view(m);
      const std::vector<Expect> want = backend_rows(prompt, pass_rows, sub_rows);
      bool ok = v.contexts.size() == want.size();
      for (size_t i = 0; ok && i < want.size(); ++i) {
        const ResourceStep& st = *v.contexts[i];
        ok = st.slice == want[i].slice && st.rows == want[i].rows && st.pos_begin == want[i].pos;
        for (const auto& op : st.workspace_ops) ok = ok && op.bytes == uint64_t(want[i].rows) * 1024;
      }
      return ok;
    };
    check(interfaces::op_sizing::ring_context_rows(4258, kMuseRing) == kMuseRing &&
              interfaces::op_sizing::ring_context_rows(2048, kMuseRing) == 2048 &&
              interfaces::op_sizing::ring_context_rows(4258, 0) == 4258,
          "ring context rows: a pass's last ring rows past its ring, every row within it or without a ring");
    check(same(4258, 4258, 0), "wide pass + context ring: one 4258-row pass contexts its last 2368 rows, as the backend");
    check(same(9000, 4258, 0), "wide passes + context ring: 4258, 4258 and 484 rows, each pass's tail, as the backend");
    check(same(4608, 4608, 1536),
          "wide layer-major pass + context ring: sub-pass 0 none, 1 its last 832 rows, 2 all 1536, as the backend");
    check(same(2048, 2048, 0), "a pass within the context ring: every row, as the backend");
  }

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

  // Same model and width, with the actual context cache bound flat.
  auto flat = std::make_shared<interfaces::SessionKvGeometry>(*geometry);
  flat->draft_ring_slots = 0;
  auto flat_req = request(kRows, kSub, true);
  flat_req.kv_geometry = flat;
  const auto linear = gen(windowed, flat_req);
  check(untrimmed(linear), "window taps: a flat context cache keeps every row, even with a sliding window");
  int full_planes = 0;
  for (const auto& o : linear.objects)
    if (o.name == "drafter K/V 0 K" || o.name == "drafter K/V 0 V")
      full_planes += o.bytes == uint64_t(flat->kv_cap) * 32 * sizeof(uint16_t) ? 1 : 0;
  check(full_planes == 2, "window taps: the flat cache is charged for all positions, its K plane and its V");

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
  check(op_sizing::moe_stage_bytes(R, H, K, I, mxfp4) == op_sizing::moe_q8_stage_bytes(R * row_elems),
        "MXFP4 experts' stage: a pass's 8-bit rows");
  op_sizing::MoeStageFormats mxfp4_bf16 = mxfp4;
  mxfp4_bf16.bf16_inputs = true;
  check(op_sizing::moe_stage_bytes(R, H, K, I, mxfp4_bf16) == R * row_elems * 2,
        "MXFP4 experts with bf16 inputs: a pass's bf16 rows, larger than its 8-bit ones");
  op_sizing::MoeStageFormats blocks{};  // GGML block experts: the bf16 view keeps chunks of 256 rows
  check(op_sizing::moe_stage_bytes(R, H, K, I, blocks) ==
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
  moe.moe_pair.take(H, /*latent=*/0, I, /*gateless=*/false, /*stages_up=*/false);
  moe.moe_stage = mxfp4;
  const auto a = [](uint64_t b) { return op_sizing::align_up(b, op_sizing::kBufferAlignBytes); };
  const uint64_t pairs = uint64_t(R) * K;
  const uint64_t kept = a(R * uint64_t(H) * 4) + a(pairs * 4) + a(pairs * 4);  // post_raw, ids, weights
  const uint64_t exec = a(pairs * std::max(2 * I, H) * 4) + a(pairs * I * 4) + a(pairs * 4) +
                        a(op_sizing::moe_task_room_bound(int(pairs), E) * 12) + a(op_sizing::kMoeTaskClasses * 4) +
                        a(op_sizing::generic_moe_stage_bytes(R, H, K, I, mxfp4));
  check(op_sizing::generic_moe_exec_bytes(R, moe, true) == exec,
        "MoE execution buffers: gate|up rows, activations, pairs, tasks, task classes and stage, each 256-aligned");

  // A round (and a decode row): every piece in sequence, the experts' on top of the layer's.
  for (const int rows : {1, 16, R}) {
    const uint64_t p = uint64_t(rows) * K;
    const uint64_t seq = a(rows * uint64_t(H) * 4) + a(p * 4) + a(p * 4) +
                         op_sizing::generic_moe_exec_bytes(rows, moe, false);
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
  narrow.moe_pair.take(H, /*latent=*/0, 64, /*gateless=*/false, /*stages_up=*/false);
  narrow.moe_stage = blocks;
  const op_sizing::GenericWorkspaceParts np = op_sizing::generic_workspace_parts(R, narrow, true);
  const uint64_t narrow_exec = op_sizing::generic_moe_exec_bytes(R, narrow, true);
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
  gdn_moe.moe_pair = moe.moe_pair;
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
                    op_sizing::generic_moe_exec_bytes(R, moe, false),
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
  base.moe_pair.take(H, /*latent=*/0, 512, /*gateless=*/false, /*stages_up=*/false);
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

void test_inkling2_layer_tensor_classification() {
  using inkling2::LayerTensorInfo;
  using inkling2::LayerWeightKind;
  using inkling2::PhysicalLayerSpec;

  LayerTensorInfo info;
  // Rejected names: non-blk prefix, out-of-range layer, malformed layer index, companion prefix, null.
  for (const char* bad : {static_cast<const char*>(nullptr), "", "token_embd.weight", "output.weight",
                          "companion/0/blk.0.attn_q.weight", "blk.-1.attn_q.weight", "blk.6.attn_q.weight",
                          "blk..attn_q.weight", "blk.x.attn_q.weight", "blk.0"}) {
    check(!inkling2::classify_layer_tensor(bad, 6, &info),
          std::string("classify_layer_tensor rejects: ") + (bad ? bad : "<null>"));
  }

  // Attention dense suffixes (including cross-pass loop attention controllers and res queries).
  for (const char* name : {"blk.0.attn_q.weight", "blk.2.attn_res_query.weight", "blk.2.loop_q_ctrl_down.weight",
                           "blk.2.loop_msg_query.weight", "blk.5.attn_sink_proj.weight"}) {
    check(inkling2::classify_layer_tensor(name, 6, &info) && info.kind == LayerWeightKind::attn_dense &&
              !info.is_primary_expert_weight,
          std::string("attention dense classification: ") + name);
  }
  // MoE dense suffixes (ffn_*, exp_probs_*, loop_ffn_*).
  for (const char* name : {"blk.1.ffn_norm.weight", "blk.1.ffn_gate_inp.weight", "blk.1.exp_probs_b.bias",
                           "blk.3.loop_ffn_ctrl_down.weight", "blk.4.ffn_post_conv.weight"}) {
    check(inkling2::classify_layer_tensor(name, 6, &info) && info.kind == LayerWeightKind::moe_dense &&
              !info.is_primary_expert_weight,
          std::string("MoE dense classification: ") + name);
  }
  // Routed expert tensors: only gate_up_exps.weight / gate_exps.weight update expert_dtype.
  PhysicalLayerSpec ls;
  ls.expert_dtype = FLYX_DT_GGML_Q8_0;
  auto apply = [&](const char* name, int32_t dt, uint64_t bytes) {
    check(inkling2::classify_layer_tensor(name, 6, &info), std::string("valid layer tensor: ") + name);
    inkling2::account_layer_tensor(info, dt, bytes, &ls);
  };
  apply("blk.2.attn_q.weight", FLYX_DT_BF16, 100);
  apply("blk.2.loop_q_ctrl_gain.weight", FLYX_DT_BF16, 50);
  apply("blk.2.ffn_gate_inp.weight", FLYX_DT_F32, 200);
  apply("blk.2.exp_probs_b.bias", FLYX_DT_F32, 25);
  apply("blk.2.loop_ffn_ctrl_down.weight", FLYX_DT_BF16, 75);
  apply("blk.2.ffn_gate_up_exps.weight", FLYX_DT_GGML_NVFP4, 4000);
  apply("blk.2.ffn_gate_up_exps.scale", FLYX_DT_F32, 64);
  apply("blk.2.ffn_down_exps.weight", FLYX_DT_GGML_Q8_0, 2000);
  check(info.layer == 2 && std::strcmp(info.suffix, "ffn_down_exps.weight") == 0,
        "parsed layer index and suffix match");
  check(ls.attn_dense_bytes == 150 && ls.moe_dense_bytes == 300 && ls.expert_bytes == 6064,
        "account_layer_tensor sums attention dense, MoE dense, and expert bytes into separate buckets");
  check(ls.expert_dtype == FLYX_DT_GGML_NVFP4,
        "primary expert weight sets expert_dtype without down_exps.weight or .scale overwriting it");
}

void test_inkling2_drafter_tree_delegation() {
  struct MiniDesc {
    int hidden = 64, vocab = 100;
    std::deque<flyx_tensor_view> tensors;
    std::vector<flyx_weight> weights;
    std::vector<flyx_block> blocks;
    std::vector<flyx_state> states;  // the drafters' K/V caches alone
    int w(std::initializer_list<int64_t> shape, flyx_dtype dt = FLYX_DT_BF16) {
      flyx_tensor_view t{};
      t.dtype = dt;
      uint64_t n = 1;
      for (int64_t s : shape) n *= uint64_t(t.shape[t.ndim++] = s);
      t.nbytes = 2 * n;
      tensors.push_back(t);
      weights.push_back({&tensors.back(), nullptr, nullptr, FLYX_ACT_FORMAT, 0});
      return int(weights.size()) - 1;
    }
    flyx_norm norm(int n) { return {w({n}), 0, 0.0, 1e-6}; }
    int add(const flyx_block& b) {
      blocks.push_back(b);
      return int(blocks.size()) - 1;
    }
    int draft_kv(int layers, int n_kv, int head_dim, int window) {
      flyx_state st{};
      st.kind = FLYX_STATE_KV, st.draft = 1, st.layers = layers, st.n_kv = n_kv, st.head_dim = head_dim;
      st.window = window;
      states.push_back(st);
      return int(states.size()) - 1;
    }
    flyx_model_desc view() const {
      flyx_model_desc d{};
      d.hidden = hidden;
      d.vocab = vocab;
      d.n_weights = int(weights.size());
      d.n_states = int(states.size());
      d.n_blocks = int(blocks.size());
      d.weights = weights.data();
      d.states = states.data();
      d.blocks = blocks.data();
      return d;
    }
  };

  auto base_spec = test::inkling_tree_spec(small_layout(false));
  for (auto& ls : base_spec.layers) {
    ls.has_q8_dense = false;
    ls.expert_dtype = FLYX_DT_BF16;
  }
  base_spec.taps = {{3, false}, {9, true}};

  // 1) Plain description (no drafter blocks): no drafter node, zero extra workspace dims.
  MiniDesc plain_d;
  {
    flyx_block eb{};
    eb.kind = FLYX_BLOCK_EMBED;
    eb.embed.hidden = 64, eb.embed.vocab = 100, eb.embed.table = plain_d.w({100, 64});
    plain_d.add(eb);
    flyx_block hb{};
    hb.kind = FLYX_BLOCK_HEAD;
    hb.head.hidden = 64, hb.head.vocab = 100, hb.head.vocab_out = 100;
    hb.head.norm = plain_d.norm(64), hb.head.w = plain_d.w({100, 64});
    plain_d.add(hb);
  }
  const flyx_model_desc plain_view = plain_d.view();
  const ModuleNode plain_tree = inkling2::build_inkling_model_tree(base_spec, plain_view);
  check(find_kind_node(plain_tree, ModuleKind::drafter) == nullptr && plain_tree.workspace->k_max == 64 &&
            plain_tree.workspace->cx == 0 && plain_tree.workspace->ckv == 0 && !plain_tree.workspace->q8_parts,
        "Inkling-2 tree with plain desc has no drafter node and zero drafter workspace widening");

  // 2) DSpark description: paged_drafter_node + widen_workspace populate dims, parts, KV states, taps, and the workspace.
  MiniDesc dspark_d = plain_d;
  {
    const flyx_norm no_norm{-1, 0, 0.0, 0.0};
    flyx_block db{};
    db.kind = FLYX_BLOCK_DSPARK;
    auto& x = db.dspark;
    x.hidden = 64, x.n_heads = 4, x.n_kv = 2, x.head_dim = 16, x.inter = 64;
    x.block = 8, x.n_taps = 2, x.markov_rank = 32, x.vocab_out = 100;
    x.embed = 0, x.head = 1;
    x.tok_norm = dspark_d.norm(64), x.norm = dspark_d.norm(64), x.markov_ctx_norm = dspark_d.norm(64);
    x.mask_embd = dspark_d.w({7, 64}), x.markov_ctx_mix = dspark_d.w({2});
    x.markov_w1 = dspark_d.w({100, 32}), x.markov_w2 = dspark_d.w({100, 32}), x.markov_w2_b = -1;
    x.joint_proj = dspark_d.w({96, 192}), x.joint_proj_b = dspark_d.w({96});
    x.first_layer = int(dspark_d.blocks.size()) + 1, x.layers = 2, x.ring = -1;
    dspark_d.add(db);
    for (int i = 0; i < 2; ++i) {
      flyx_block lb{};
      lb.kind = FLYX_BLOCK_DSPARK_LAYER;
      auto& y = lb.dspark_layer;
      y.window = i == 0 ? 0 : 16, y.kv = dspark_d.draft_kv(1, x.n_kv, x.head_dim, y.window);
      y.norm = dspark_d.norm(64), y.post_norm = dspark_d.norm(64);
      y.q_norm = no_norm, y.k_norm = no_norm, y.k_ctx_norm = dspark_d.norm(16), y.ctx_norm = dspark_d.norm(64);
      y.q = dspark_d.w({64, 64}), y.k = dspark_d.w({32, 64}), y.v = dspark_d.w({32, 64}), y.o = dspark_d.w({64, 64});
      y.k_ctx = dspark_d.w({32, 64}), y.v_ctx = dspark_d.w({32, 64}), y.ctx_mix = dspark_d.w({2});
      y.gate = dspark_d.w({64, 64}), y.up = dspark_d.w({64, 64}), y.down = dspark_d.w({64, 64});
      dspark_d.add(lb);
    }
  }
  const flyx_model_desc dspark_view = dspark_d.view();
  const ModuleNode dspark_tree = inkling2::build_inkling_model_tree(base_spec, dspark_view);
  const ModuleNode* ds_dr = find_kind_node(dspark_tree, ModuleKind::drafter);
  const ModuleNode* plain_head = find_kind_node(plain_tree, ModuleKind::head);
  const ModuleNode* ds_head = find_kind_node(dspark_tree, ModuleKind::head);
  check(ds_dr != nullptr && plain_head != nullptr && ds_head != nullptr && plain_head->id == ds_head->id,
        "Inkling-2 tree via paged_drafter_node keeps head id invariant with and without a drafter");
  check(ds_dr && ds_dr->dims.hidden == 64 && ds_dr->dims.n_experts == 2 && ds_dr->dims.top_k == 8 &&
            ds_dr->dims.shared_inter == 100 && ds_dr->dims.loop_rank == 32 && ds_dr->dims.sliding_window == 0 &&
            ds_dr->weights.size() == 3 && ds_dr->states.size() == 2 && ds_dr->inputs.size() == 2 &&
            ds_dr->outputs.size() == 1,
        "Inkling-2 DSpark drafter node carries exact dims, 1+2 weight parts, 2 KV states, 2 taps, and draft_tokens");
  check(dspark_tree.workspace->k_max == 192 && dspark_tree.workspace->cx == 64 && dspark_tree.workspace->ckv == 64,
        "Inkling-2 DSpark's workspace widens via drafters::widen_workspace");

  // 3) Sliding-window Q8 DFlash2 description: sets sliding_window, shared_inter, q8_parts, and stacked ckv.
  MiniDesc df_d = plain_d;
  {
    const flyx_norm no_norm{-1, 0, 0.0, 0.0};
    flyx_block fb{};
    fb.kind = FLYX_BLOCK_DFLASH2;
    auto& x = fb.dflash2;
    x.hidden = 64, x.n_heads = 4, x.n_kv = 2, x.head_dim = 16, x.inter = 64;
    x.block = 8, x.n_taps = 4, x.sel_rank = 16, x.draft_from = 1, x.window = 16, x.q8_weights = 1;
    x.embed = 0, x.head = 1;
    x.hidden_norm = df_d.norm(64), x.norm = df_d.norm(64), x.fc = df_d.w({64, 256});
    x.sel_pred = x.sel_succ = x.sel_hid = -1;
    x.first_layer = int(df_d.blocks.size()) + 1, x.layers = 2;
    x.kv = df_d.draft_kv(x.layers, x.n_kv, x.head_dim, x.window);
    df_d.add(fb);
    for (int i = 0; i < 2; ++i) {
      flyx_block lb{};
      lb.kind = FLYX_BLOCK_DFLASH2_LAYER;
      auto& y = lb.dflash2_layer;
      y.norm = df_d.norm(64), y.post_norm = df_d.norm(64), y.q_norm = no_norm, y.k_norm = no_norm;
      y.q = df_d.w({64, 64}), y.k = df_d.w({32, 64}), y.v = df_d.w({32, 64}), y.o = df_d.w({64, 64});
      y.gate = df_d.w({64, 64}), y.up = df_d.w({64, 64}), y.down = df_d.w({64, 64});
      y.attn_conv_proj = y.attn_conv_base = y.mlp_conv_proj = y.mlp_conv_base = -1;
      df_d.add(lb);
    }
  }
  const flyx_model_desc df_view = df_d.view();
  const ModuleNode df_tree = inkling2::build_inkling_model_tree(base_spec, df_view);
  const ModuleNode* df_dr = find_kind_node(df_tree, ModuleKind::drafter);
  check(df_dr != nullptr && df_dr->dims.sliding_window == 16 && df_dr->dims.shared_inter == 100 &&
            df_dr->dims.lora_rank == 4 && df_dr->weights.size() == 3 && df_dr->states.size() == 1 &&
            std::get<KvCache>(df_dr->states[0].data).layers == 2,
        "Inkling-2 sliding-window DFlash2 drafter node sets sliding_window, shared_inter, and stage_taps");
  check(df_tree.workspace->q8_parts && df_tree.workspace->k_max == 256 && df_tree.workspace->cx == 64 &&
            df_tree.workspace->ckv == 128,
        "Inkling-2 DFlash2 widens q8_parts, k_max (n_taps*H), cx, and stacked ckv via widen_workspace");
  ManifestRequest dec;
  dec.phase = ManifestPhase::decode, dec.round_rows = 8, dec.context = 256, dec.speculation = true;
  const GeneratedManifest gm = inkling2::generate_manifest(df_tree, dec);
  check(gm.manifest.refusal.empty() && plan::walk(gm.manifest, plan::floor_plan(gm.manifest)).valid,
        "Inkling-2 DFlash2 manifest via paged_drafter_node walks validly");

  // 4) An NVFP4 matrix that takes NVFP4 inputs in prompt passes, and an adapter on the attention: every step's staging
  // holds the float32 rows those inputs are rounded from, and its rows the adapter's projections.
  MiniDesc fp4_d = plain_d;
  {
    flyx_block rb{};
    rb.kind = FLYX_BLOCK_REL_ATTN;
    auto& r = rb.rel_attn;
    r.hidden = 64, r.n_heads = 4, r.n_kv = 2, r.head_dim = 16;
    r.q = fp4_d.w({64, 64}, FLYX_DT_NVFP4);
    fp4_d.weights[size_t(r.q)].activations = FLYX_ACT_NVFP4_BF16;
    r.lora[FLYX_REL_LIN_Q].rank = r.lora[FLYX_REL_LIN_GATE].rank = 8, r.lora[FLYX_REL_LIN_K].rank = 12;
    r.lora[FLYX_REL_LIN_O].rank = 8;
    fp4_d.add(rb);
  }
  const flyx_model_desc fp4_view = fp4_d.view();
  const ModuleNode fp4_tree = inkling2::build_inkling_model_tree(base_spec, fp4_view);
  check(fp4_tree.workspace->f32_rows && !plain_tree.workspace->f32_rows && fp4_tree.workspace->lora == 16,
        "Inkling-2's workspace: float32 rows for NVFP4 inputs, the widest of an adapter's stacked and lone ranks");
  ManifestRequest wide;
  wide.phase = ManifestPhase::prefill, wide.rows = wide.pass_rows = 2048, wide.context = 4096;
  const auto least = [&](const ModuleNode& t) {
    uint64_t b = UINT64_MAX;
    for (const auto& st : inkling2::generate_manifest(t, wide).manifest.steps)
      if (st.kind == interfaces::StepKind::layer) b = std::min(b, st.workspace_bytes());
    return b;
  };
  const uint64_t staged = op_sizing::gemm_scratch_bytes(2048, 64, false, true, false, true) -
                          op_sizing::gemm_scratch_bytes(2048, 64, false);
  check(staged > 0 && least(fp4_tree) >= least(plain_tree) + staged,
        "Inkling-2's prompt steps reserve the staging of NVFP4 inputs");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string plans_dir = argc > 1 ? argv[1] : "tools/plans";
  test_typed_ports_and_valid_bytes();
  test_kv_slot_size_matches_backend_layout();
  test_op_sizing_formulas();
  test_tree_structure_and_time_hook();
  test_mode_a_synthetic();
  test_expert_grouping_synthetic(plans_dir);
  test_generic_hybrid_gdn_attn_tree_and_op_sizing();
  test_shared_embed_reads();
  test_window_drafter_tail_taps();
  test_generic_moe_workspace();
  test_generic_hc_ple_workspace();
  test_inkling2_layer_tensor_classification();
  test_inkling2_drafter_tree_delegation();
  return flyx::test::finish("model_tree_test");
}
