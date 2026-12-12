// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Every step the generic manifest builder emits (models/common/model_tree_builder.cpp) states the absolute KV position
// of its first row and its phase, from the same StepContext its KV spans are cut from (OFFLOAD_REFACTOR R3):
//   * fresh and 64K-continuation prompts of two chunks x two 4096-row slices: [0, 4096, 8192, 12288] and
//     [65536, 69632, 73728, 77824], on every visit of a slice alike (no per-layer accumulation);
//   * a full-attention layer's K/V write offset equals that position (pricing and KV access share one meaning);
//   * chunks and slices that do not divide the prompt, an 8-row prefill tail, pass-by-pass and layer-by-layer orders,
//     one step per layer and one per leaf (attention / MLP), the embedding, head and drafter steps;
//   * decode rounds state phase decode (their position is the manifest's own, priced at the caller's context);
//   * the HardwareSpeeds pricing path hands each prefill step exactly its stated position.
// And a bound session's K/V geometry (SessionKvGeometry, passed by BoundModelTree::make_request):
//   * at kv_cap = context + 32 and + 64, a fresh and a continuation prompt and rounds of 1, 16 and 64 rows declare the
//     same K/V objects (keys and bytes): FP8 data and scale planes, packed 2-bit drafts, rings and the drafter's caches;
//   * the scale plane, the draft's planes and a ring's slots sit where kv_cap puts them, and a prompt and a round at one
//     position read and write the same bytes;
//   * rings follow the backend's window_ring_slots(window, sink, rows_cap, wide_rows, kv_cap), linear where that ring
//     is not fewer slots (a short context, rows_cap INT32_MAX), never every cache linear;
//   * no geometry keeps the static sizing; a geometry without kv_cap, rows_cap or wide_rows, too small for the
//     request, or short of / unknown in cache_home is refused with no objects or steps;
//   * the Inkling-2 tree and a Qwen3.5-style hybrid size the same way.
// CPU only.
#include <algorithm>
#include <climits>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "models/common/model_tree_builder.h"
#include "models/inkling2/model_tree.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::GeneratedManifest;
using interfaces::KvCache;
using interfaces::ManifestGenOptions;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceStep;
using interfaces::StepGranularity;
using interfaces::StepKind;
using interfaces::WeightBlock;
using interfaces::BoundModelTree;
using interfaces::KvHome;
using interfaces::ResourceObject;
using interfaces::SessionBinding;
using interfaces::SessionKvGeometry;
using interfaces::StepUse;
namespace op_sizing = interfaces::op_sizing;

namespace {

constexpr int kHidden = 256;
constexpr int kNkv = 2;
constexpr int kHeadDim = 64;
constexpr int kWindow = 1024;

std::vector<interfaces::WorkspaceOp> no_ws(int, bool) { return {}; }

WeightBlock weight(const std::string& name, ObjectKind kind, uint64_t bytes) {
  WeightBlock wb;
  wb.name = name;
  wb.kind = kind;
  wb.bytes = bytes;
  return wb;
}

// embed, L0 (full attention + MLP), L1 (sliding-window attention + MLP), head, and a drafter.
ModuleNode build_tree() {
  models::common::ModelTreeBuilder tb;
  ModuleNode root = tb.make_node("positions_synth", ModuleKind::model);
  root.dims.hidden = kHidden;
  root.children.push_back(tb.make_embed(kHidden, 1024, 1ull << 20, FLYX_DT_GGML_Q8_0, no_ws));
  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = kHidden;
  for (int p = 0; p < 2; ++p) {
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = kHidden;
    ModuleNode a = tb.make_node(lp + ".attn", ModuleKind::attention, p);
    a.dims.hidden = kHidden;
    a.dims.n_heads = 4;
    a.dims.n_kv = kNkv;
    a.dims.head_dim = kHeadDim;
    a.weights.push_back(weight(lp + " attn dense", ObjectKind::dense_weights, 2ull << 20));
    KvCache kv{};
    kv.n_kv = kNkv;
    kv.head_dim = kHeadDim;
    kv.window = p == 0 ? 0 : kWindow;
    models::common::ModelTreeBuilder::add_kv_states(a, kv, /*attach_rebuildable_draft_2bit=*/false);
    a.scratch_fn = no_ws;
    layer.children.push_back(std::move(a));
    ModuleNode mlp = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
    mlp.dims.hidden = kHidden;
    mlp.dims.inter = 512;
    mlp.weights.push_back(weight(lp + " mlp dense", ObjectKind::dense_weights, 3ull << 20));
    mlp.scratch_fn = no_ws;
    layer.children.push_back(std::move(mlp));
    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));
  root.children.push_back(tb.make_head(kHidden, 1024, 1ull << 20, /*tied=*/false, 0, true, FLYX_DT_GGML_Q8_0, no_ws));
  ModuleNode dr = tb.make_node("drafter", ModuleKind::drafter);
  dr.dims.hidden = kHidden;
  dr.dims.n_heads = 4;
  dr.dims.n_kv = kNkv;
  dr.dims.head_dim = kHeadDim;
  dr.dims.inter = 512;
  dr.dims.top_k = 4;
  dr.dims.shared_inter = 1024;
  dr.weights.push_back(weight("drafter", ObjectKind::drafter_weights, 1ull << 20));
  root.children.push_back(std::move(dr));
  return root;
}

ManifestRequest prefill_request(ManifestOrder order, int rows, int pass_rows, int sub_rows, int64_t pos_begin) {
  ManifestRequest r;
  r.phase = ManifestPhase::prefill;
  r.order = order;
  r.rows = rows;
  r.pass_rows = pass_rows;
  r.sub_rows = sub_rows;
  r.pos_begin = pos_begin;
  r.context = pos_begin + rows;
  r.kv_fp8 = false;  // one K/V plane per object: a write offset is a position times its row
  r.speculation = true;
  return r;
}

// The expected start of (chunk, slice): the request's start, the chunks before it, and the slices before it.
std::map<std::pair<int, int>, int64_t> expected_starts(const ManifestRequest& r) {
  std::map<std::pair<int, int>, int64_t> out;
  const int pass = r.pass_rows > 0 ? std::min(r.pass_rows, r.rows) : r.rows;
  int c = 0;
  for (int at = 0; at < r.rows; at += pass, ++c) {
    const int chunk_rows = std::min(pass, r.rows - at);
    const bool lbl = r.order == ManifestOrder::layer_by_layer && r.sub_rows > 0 && r.sub_rows < chunk_rows;
    const int sub = lbl ? r.sub_rows : chunk_rows;
    int s = 0;
    for (int in = 0; in < chunk_rows; in += sub, ++s) out[{c, s}] = r.pos_begin + at + in;
  }
  return out;
}

// The K/V objects of `visit` and their one-plane row (bf16: n_kv x head_dim x 2 bytes).
std::set<int> kv_objects_of_visit(const ResourceManifest& m, int visit) {
  std::set<int> out;
  for (const auto& o : m.objects) {
    if (o.kind == ObjectKind::kv_exact && o.owner.kind == OwnerKind::visit && o.owner.index == visit) out.insert(o.id);
  }
  return out;
}

struct Seen {
  std::set<StepKind> kinds;
  int steps = 0;
};

// Every step states its slice's start and the prefill phase; visit 0's K/V writes start at that position.
Seen check_prefill_positions(const GeneratedManifest& gm, const ManifestRequest& r, const std::string& tag) {
  const ResourceManifest& m = gm.manifest;
  const auto starts = expected_starts(r);
  const std::set<int> kv0 = kv_objects_of_visit(m, 0);
  const uint64_t plane_row = uint64_t(kNkv) * uint64_t(kHeadDim) * 2;
  Seen seen;
  bool all_stated = true, all_prefill = true, all_match = true, kv_match = true;
  int kv_checked = 0;
  std::map<std::pair<int, int>, std::set<int64_t>> per_slice;
  for (const ResourceStep& st : m.steps) {
    ++seen.steps;
    seen.kinds.insert(st.kind);
    all_stated = all_stated && st.pos_begin >= 0;
    all_prefill = all_prefill && st.phase == ManifestPhase::prefill && st.stated_prefill();
    const auto it = starts.find({st.chunk, st.slice});
    all_match = all_match && it != starts.end() && it->second == st.pos_begin;
    per_slice[{st.chunk, st.slice}].insert(st.pos_begin);
    if (st.kind == StepKind::layer && st.visit == 0) {
      for (const auto& u : st.uses) {
        if (!kv0.count(u.object)) continue;
        ++kv_checked;
        kv_match = kv_match && u.write_bytes == uint64_t(st.rows) * plane_row &&
                   u.write_offset == uint64_t(st.pos_begin) * plane_row;
      }
    }
  }
  check(all_stated, tag + ": every step states a position (0 is a real start)");
  check(all_prefill, tag + ": every step states the prefill phase");
  check(all_match, tag + ": every step starts at its request start + earlier chunks + earlier slices");
  check(per_slice.size() == starts.size(), tag + ": every (chunk, slice) has steps");
  bool one_per_slice = true;
  for (const auto& [key, ps] : per_slice) one_per_slice = one_per_slice && ps.size() == 1;
  check(one_per_slice, tag + ": all visits and steps of one slice share its position");
  check(kv_checked > 0 && kv_match, tag + ": a full-attention layer writes its K/V at the stated position");
  return seen;
}

std::vector<int64_t> visit0_positions(const ResourceManifest& m) {
  std::vector<int64_t> out;
  for (const auto& st : m.steps) {
    if (st.kind == StepKind::layer && st.visit == 0) out.push_back(st.pos_begin);
  }
  return out;
}

void test_two_chunks_two_slices(const ModuleNode& tree) {
  for (int64_t base : {int64_t(0), int64_t(65536)}) {
    const ManifestRequest r = prefill_request(ManifestOrder::layer_by_layer, 16384, 8192, 4096, base);
    const GeneratedManifest gm = models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr);
    const std::string tag = base == 0 ? "fresh 2x2" : "64K continuation 2x2";
    const Seen seen = check_prefill_positions(gm, r, tag);
    check(seen.kinds.count(StepKind::embed) && seen.kinds.count(StepKind::layer) && seen.kinds.count(StepKind::head) &&
              seen.kinds.count(StepKind::drafter_context),
          tag + ": embed, layer, head and drafter-context steps are all covered");
    const std::vector<int64_t> want = {base, base + 4096, base + 8192, base + 12288};
    check(visit0_positions(gm.manifest) == want, tag + ": visit 0 starts at [b, b+4096, b+8192, b+12288]");
    // The R3 counterexample read [0, 0, 8192, 8192]: a chunk's start repeated for its second slice.
    bool second_slice_moves = true;
    for (const auto& st : gm.manifest.steps) {
      if (st.slice == 1) second_slice_moves = second_slice_moves && st.pos_begin == base + st.chunk * 8192 + 4096;
    }
    check(second_slice_moves, tag + ": a chunk's second slice starts 4096 past the chunk");
  }
}

void test_uneven_and_short_tail(const ModuleNode& tree) {
  // 10000 rows: chunks 4096, 4096, 1808; slices of 1500 (the last of each chunk shorter).
  {
    const ManifestRequest r = prefill_request(ManifestOrder::layer_by_layer, 10000, 4096, 1500, 777);
    const GeneratedManifest gm = models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr);
    check_prefill_positions(gm, r, "uneven lbl");
    // The visit-0 steps tile [777, 10777) with no gap or overlap.
    std::vector<std::pair<int64_t, int>> spans;
    for (const auto& st : gm.manifest.steps) {
      if (st.kind == StepKind::layer && st.visit == 0) spans.push_back({st.pos_begin, st.rows});
    }
    std::sort(spans.begin(), spans.end());
    int64_t at = 777;
    bool tiles = !spans.empty();
    for (const auto& [b, n] : spans) {
      tiles = tiles && b == at;
      at = b + n;
    }
    check(tiles && at == 777 + 10000, "uneven lbl: the slices tile the prompt from its start to its end");
  }
  // 8200 rows pass-by-pass: two 4096-row chunks and an 8-row tail that is still prefill.
  {
    const ManifestRequest r = prefill_request(ManifestOrder::pass_by_pass, 8200, 4096, 0, 32768);
    const GeneratedManifest gm = models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr);
    check_prefill_positions(gm, r, "pbp 8-row tail");
    bool tail_seen = false, tail_ok = true;
    for (const auto& st : gm.manifest.steps) {
      if (st.chunk != 2) continue;
      tail_seen = true;
      tail_ok = tail_ok && st.rows == 8 && st.pos_begin == 32768 + 8192 && st.stated_prefill();
    }
    check(tail_seen && tail_ok, "pbp 8-row tail: the 8-row chunk is a stated prefill step at 32768 + 8192");
  }
}

void test_leaf_steps(const ModuleNode& tree) {
  // One step per leaf: the attention and the MLP step of one slice carry the same position.
  ManifestGenOptions opts;
  opts.granularity = StepGranularity::leaf;
  const ManifestRequest r = prefill_request(ManifestOrder::layer_by_layer, 16384, 8192, 4096, 65536);
  const GeneratedManifest gm = models::common::generate_tree_manifest(tree, r, opts, nullptr, nullptr);
  check_prefill_positions(gm, r, "leaf 2x2");
  std::map<std::tuple<int, int, int>, std::set<int64_t>> per_visit_slice;
  int layer_steps = 0;
  for (const auto& st : gm.manifest.steps) {
    if (st.kind != StepKind::layer) continue;
    ++layer_steps;
    per_visit_slice[{st.visit, st.chunk, st.slice}].insert(st.pos_begin);
  }
  bool same = layer_steps == 2 * int(per_visit_slice.size());
  for (const auto& [key, ps] : per_visit_slice) same = same && ps.size() == 1;
  check(same, "leaf 2x2: a visit's attention and MLP steps of one slice share its position");
}

void test_decode(const ModuleNode& tree) {
  ManifestRequest r;
  r.phase = ManifestPhase::decode;
  r.round_rows = 8;
  r.context = 131072;
  r.kv_fp8 = false;
  r.speculation = true;
  const GeneratedManifest gm = models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr);
  bool stated = !gm.manifest.steps.empty(), decode = true, round_seen = false;
  for (const auto& st : gm.manifest.steps) {
    stated = stated && st.pos_begin >= 0;
    decode = decode && st.phase == ManifestPhase::decode && !st.stated_prefill();
    round_seen = round_seen || st.kind == StepKind::drafter_round;
  }
  check(stated && decode, "decode: every step states a position and the decode phase");
  check(round_seen, "decode: the drafter round step is covered");
  // The manifest's own decode position follows its context (capacity); pricing keeps the caller's live context.
  bool at_context = true;
  for (const auto& st : gm.manifest.steps) {
    if (st.kind == StepKind::layer) at_context = at_context && st.pos_begin == 131072 - 8;
  }
  check(at_context, "decode: layer steps sit at the manifest's context end");
  check(plan::step_pricing_position(gm.manifest.steps.back(), 5000) == 5000,
        "decode: pricing keeps the caller's live context, not the manifest's");
}

void test_hardware_path_reads_positions(const ModuleNode& tree) {
  const ManifestRequest r = prefill_request(ManifestOrder::layer_by_layer, 10000, 4096, 1500, 65536);
  const GeneratedManifest gm = models::common::generate_tree_manifest(tree, r, {}, nullptr, nullptr);
  std::vector<int64_t> got(gm.manifest.steps.size(), -2);
  const plan::StepWorkEstimateFn wfn = [&](int s, int rows, int64_t ctx_pos) {
    got[size_t(s)] = ctx_pos;
    return plan::estimate_manifest_step_work(gm.manifest, s, ctx_pos, nullptr);
  };
  plan::PrefillStepSpeeds out;
  std::string err;
  const bool ok =
      plan::build_step_speeds_from_hardware(gm.manifest, plan::HardwareSpeeds::conservative_defaults(), wfn, &out, &err);
  check(ok, "the HardwareSpeeds path prices the builder's manifest (" + err + ")");
  bool same = true;
  for (size_t s = 0; s < gm.manifest.steps.size(); ++s) same = same && got[s] == gm.manifest.steps[s].pos_begin;
  check(same, "the HardwareSpeeds path hands every step its stated position");
}

// ---- a bound session's K/V geometry ----------------------------------------------------------------------------

constexpr int64_t kGeoCtx = 131072;              // the session's max_ctx
constexpr uint64_t kPlaneRow = kNkv * kHeadDim;  // an FP8 data row of one K (or V) plane
constexpr uint64_t kScaleRow = kNkv * 4;         // its per-head float scales
constexpr uint64_t kDrafterRow = 2ull * kNkv * kHeadDim * 2;  // the drafter's binary16 K+V row (one object)
constexpr int kWin1 = 1024, kWin2 = 512, kSink2 = 4, kDrafterWin = 16;

std::shared_ptr<const SessionKvGeometry> geometry(int64_t kv_cap, int rows_cap, int wide_rows, size_t caches,
                                                  KvHome home = KvHome::paged) {
  auto g = std::make_shared<SessionKvGeometry>();
  g->kv_cap = kv_cap;
  g->rows_cap = rows_cap;
  g->wide_rows = wide_rows;
  g->cache_home.assign(caches, home);
  return g;
}

// embed; L0 global with a 2-bit draft every pass writes (not rebuildable), L1 a 1024-window ring, L2 a 512-window ring
// behind a 4-position sink, L3 global with a rebuildable draft, each with an MLP; head; a drafter with a global and a
// 16-window cache.  The target's K/V in FP8, the drafter's in binary16.
ModuleNode build_geometry_tree() {
  models::common::ModelTreeBuilder tb;
  ModuleNode root = tb.make_node("kv_geometry_synth", ModuleKind::model);
  root.dims.hidden = kHidden;
  root.children.push_back(tb.make_embed(kHidden, 1024, 1ull << 20, FLYX_DT_GGML_Q8_0, no_ws));
  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = kHidden;
  const int windows[4] = {0, kWin1, kWin2, 0};
  const int sinks[4] = {0, 0, kSink2, 0};
  for (int p = 0; p < 4; ++p) {
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = kHidden;
    ModuleNode a = tb.make_node(lp + ".attn", ModuleKind::attention, p);
    a.dims.hidden = kHidden;
    a.dims.n_heads = 4;
    a.dims.n_kv = kNkv;
    a.dims.head_dim = kHeadDim;
    a.weights.push_back(weight(lp + " attn dense", ObjectKind::dense_weights, 2ull << 20));
    KvCache kv{};
    kv.n_kv = kNkv;
    kv.head_dim = kHeadDim;
    kv.window = windows[p];
    kv.sink = sinks[p];
    models::common::ModelTreeBuilder::add_kv_states(a, kv, /*attach_rebuildable_draft_2bit=*/true);
    if (p == 0) {
      for (auto& st : a.states) {
        if (st.object_kind == ObjectKind::kv_draft) std::get<KvCache>(st.data).rebuildable_from_kv = false;
      }
    }
    a.scratch_fn = no_ws;
    layer.children.push_back(std::move(a));
    ModuleNode mlp = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
    mlp.dims.hidden = kHidden;
    mlp.dims.inter = 512;
    mlp.weights.push_back(weight(lp + " mlp dense", ObjectKind::dense_weights, 3ull << 20));
    mlp.scratch_fn = no_ws;
    layer.children.push_back(std::move(mlp));
    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));
  root.children.push_back(tb.make_head(kHidden, 1024, 1ull << 20, /*tied=*/false, 0, true, FLYX_DT_GGML_Q8_0, no_ws));
  ModuleNode dr = tb.make_node("drafter", ModuleKind::drafter);
  dr.dims.hidden = kHidden;
  dr.dims.n_heads = 4;
  dr.dims.n_kv = kNkv;
  dr.dims.head_dim = kHeadDim;
  dr.dims.inter = 512;
  dr.dims.top_k = 4;
  dr.dims.shared_inter = 1024;
  dr.weights.push_back(weight("drafter", ObjectKind::drafter_weights, 1ull << 20));
  for (int i = 0; i < 2; ++i) {
    KvCache dkv{};
    dkv.n_kv = kNkv;
    dkv.head_dim = kHeadDim;
    dkv.window = i == 0 ? 0 : kDrafterWin;
    dkv.allow_fp8 = false;
    dr.states.push_back({"drafter K/V " + std::to_string(i), dkv, ObjectKind::kv_exact, true, i});
  }
  root.children.push_back(std::move(dr));
  return root;
}

SessionBinding geometry_binding(std::shared_ptr<const SessionKvGeometry> g, int64_t pos_begin = 0) {
  SessionBinding sb;
  sb.session_id = 0;
  sb.pos_begin = pos_begin;
  sb.context_cap = kGeoCtx;
  sb.kv_fp8 = true;
  sb.kv_draft = true;
  sb.speculation = true;
  sb.kv_geometry = std::move(g);
  return sb;
}

// The session's K/V objects (exact planes, 2-bit drafts, the drafter's caches): key -> bytes.
std::map<uint64_t, uint64_t> kv_signature(const ResourceManifest& m) {
  std::map<uint64_t, uint64_t> out;
  for (const auto& o : m.objects) {
    if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) out[o.key] = o.bytes;
  }
  return out;
}

const ResourceObject* find_object(const ResourceManifest& m, ObjectKind kind, OwnerKind owner, int index, int part) {
  for (const auto& o : m.objects) {
    if (o.kind == kind && o.owner.kind == owner && o.owner.index == index && o.part == part) return &o;
  }
  return nullptr;
}

// What a manifest built over `g` must declare: every size from g alone.
void check_bound_sizes(const ResourceManifest& m, const SessionKvGeometry& g, const std::string& tag) {
  const uint64_t slot = kPlaneRow + kScaleRow;
  const int64_t ring1 = op_sizing::window_ring_slots(kWin1, 0, g.rows_cap, g.wide_rows, g.kv_cap);
  const int64_t ring2 = op_sizing::window_ring_slots(kWin2, kSink2, g.rows_cap, g.wide_rows, g.kv_cap);
  const int64_t dring = op_sizing::window_ring_slots(kDrafterWin, 0, g.rows_cap, g.wide_rows, g.kv_cap);
  const uint64_t want_plane[4] = {uint64_t(g.kv_cap) * slot, uint64_t(ring1 > 0 ? ring1 : g.kv_cap) * slot,
                                  uint64_t(ring2 > 0 ? ring2 : g.kv_cap) * slot, uint64_t(g.kv_cap) * slot};
  bool planes = true;
  for (int v = 0; v < 4; ++v) {
    for (int part = 0; part < 2; ++part) {
      const ResourceObject* o = find_object(m, ObjectKind::kv_exact, OwnerKind::visit, v, part);
      planes = planes && o && o->bytes == want_plane[v];
    }
  }
  check(planes, tag + ": every K and V plane holds kv_cap slots (a ring: window_ring_slots over kv_cap) of data + scales");
  const uint64_t draft = op_sizing::kv_draft_layout(g.kv_cap, kNkv, kHeadDim, 2).total_bytes;
  const ResourceObject* d0 = find_object(m, ObjectKind::kv_draft, OwnerKind::visit, 0, 0);
  const ResourceObject* d3 = find_object(m, ObjectKind::kv_draft, OwnerKind::visit, 3, 0);
  check(d0 && d3 && d0->bytes == draft && d3->bytes == draft, tag + ": the packed 2-bit drafts are kv_draft_layout(kv_cap)");
  const ResourceObject* dk0 = find_object(m, ObjectKind::kv_exact, OwnerKind::model, 0, 0);
  const ResourceObject* dk1 = find_object(m, ObjectKind::kv_exact, OwnerKind::model, 0, 1);
  check(dk0 && dk1 && dk0->bytes == uint64_t(g.kv_cap) * kDrafterRow &&
            dk1->bytes == uint64_t(dring > 0 ? dring : g.kv_cap) * kDrafterRow,
        tag + ": the drafter's global cache holds kv_cap positions, its window cache the same ring formula");
}

// Every use of a visit's K/V and draft objects by its layer steps, in order: (key, offset, bytes, write offset,
// write bytes, access).
using UseRow = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, int>;
std::vector<UseRow> visit_state_uses(const ResourceManifest& m, int visit) {
  std::vector<UseRow> out;
  for (const auto& st : m.steps) {
    if (st.kind != StepKind::layer || st.visit != visit) continue;
    for (const StepUse& u : st.uses) {
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (o.kind != ObjectKind::kv_exact && o.kind != ObjectKind::kv_draft) continue;
      out.emplace_back(o.key, u.offset, u.bytes, u.write_offset, u.write_bytes, int(u.access));
    }
  }
  return out;
}

// The packed draft's uses start at its four planes as kv_draft_layout(kv_cap) lays them out.
bool draft_offsets_follow(const ResourceManifest& m, int visit, int64_t kv_cap) {
  const auto lay = op_sizing::kv_draft_layout(kv_cap, kNkv, kHeadDim, 2);
  const std::set<uint64_t> want = {lay.kq_off, lay.vq_off, lay.kqs_off, lay.vqs_off};
  std::set<uint64_t> got;
  for (const auto& st : m.steps) {
    if (st.kind != StepKind::layer || st.visit != visit) continue;
    for (const StepUse& u : st.uses) {
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (o.kind != ObjectKind::kv_draft) continue;
      got.insert(u.offset);
      if (u.write_bytes > 0 && u.write_offset < u.offset) return false;
    }
  }
  return got == want;
}

void test_bound_geometry_same_objects(const ModuleNode& tree) {
  for (const int headroom : {32, 64}) {
    const int wide = headroom == 64 ? 64 : FLYX_MAX_ROWS;  // the backend's cap: max_ctx + max(2 x 16, wide_rows)
    const auto g = geometry(kGeoCtx + headroom, 4096, wide, 4);
    const std::string at = "kv_cap = context + " + std::to_string(headroom);
    const BoundModelTree fresh{&tree, geometry_binding(g)};
    const BoundModelTree cont{&tree, geometry_binding(g, 40000)};
    struct Case {
      std::string name;
      ManifestRequest req;
    };
    std::vector<Case> cases = {
        {"fresh lbl 8192 / 4096", fresh.make_request(8192, false, ManifestOrder::layer_by_layer, 4096, 8192)},
        {"continuation pbp 8192 / 4096", cont.make_request(8192, false, ManifestOrder::pass_by_pass, 0, 4096)},
        {"round of 1", fresh.make_request(1, true)},
        {"round of 16", fresh.make_request(16, true)},
        {"round of " + std::to_string(wide), fresh.make_request(wide, true)},
    };
    Case indexed = cases[3];
    indexed.name = "indexed round of 16";
    indexed.req.kv_indexed = true;
    cases.push_back(std::move(indexed));
    bool passed_on = true;
    for (const auto& c : cases) passed_on = passed_on && c.req.kv_geometry.get() == g.get();
    check(passed_on, at + ": make_request passes the binding's geometry on");
    std::map<uint64_t, uint64_t> first;
    bool same = true, draft_planes = true, none_refused = true;
    for (size_t i = 0; i < cases.size(); ++i) {
      const GeneratedManifest gm = models::common::generate_tree_manifest(tree, cases[i].req, {}, nullptr, nullptr);
      none_refused = none_refused && gm.manifest.refusal.empty() && !gm.manifest.objects.empty();
      check_bound_sizes(gm.manifest, *g, at + ", " + cases[i].name);
      const auto sig = kv_signature(gm.manifest);
      if (i == 0) first = sig;
      same = same && sig == first && sig.size() == 4 * 2 + 2 + 2;
      draft_planes = draft_planes && draft_offsets_follow(gm.manifest, 0, g->kv_cap);
    }
    check(none_refused, at + ": no request of the session is refused");
    check(same, at + ": prompts and rounds of 1, 16 and " + std::to_string(wide) +
                    " rows declare the same K/V objects (keys and bytes)");
    check(draft_planes, at + ": every pass and round reads the draft's planes where kv_draft_layout(kv_cap) puts them");

    // Unbound, the same requests size from their own context and round: the + 32 / + 64 they disagree on.
    ManifestRequest prompt = cases[0].req, round = cases[4].req;
    prompt.kv_geometry = nullptr;
    round.kv_geometry = nullptr;
    const GeneratedManifest gp = models::common::generate_tree_manifest(tree, prompt, {}, nullptr, nullptr);
    const GeneratedManifest gr = models::common::generate_tree_manifest(tree, round, {}, nullptr, nullptr);
    const ResourceObject* kp = find_object(gp.manifest, ObjectKind::kv_exact, OwnerKind::visit, 0, 0);
    const ResourceObject* kr = find_object(gr.manifest, ObjectKind::kv_exact, OwnerKind::visit, 0, 0);
    const uint64_t slot = kPlaneRow + kScaleRow;
    check(kp && kr && kp->bytes == uint64_t(kGeoCtx + 32) * slot &&
              kr->bytes == uint64_t(kGeoCtx + std::max(32, wide)) * slot,
          at + ": unbound requests keep the static sizing (context + max(32, round rows))");
  }
}

// A prompt and a round at one position read and write the same bytes of every K/V plane and draft: data from byte 0,
// scales past kv_cap (or ring) data rows, ring slots by KvRef::slot_of.
void test_bound_geometry_same_access(const ModuleNode& tree) {
  for (const int headroom : {32, 64}) {
    const int wide = headroom == 64 ? 64 : FLYX_MAX_ROWS;
    const auto g = geometry(kGeoCtx + headroom, 4096, wide, 4);
    const std::string at = "kv_cap = context + " + std::to_string(headroom);
    constexpr int64_t p = 70001;
    const BoundModelTree bm{&tree, geometry_binding(g, p)};
    const ManifestRequest prompt = bm.make_request(16, false, ManifestOrder::pass_by_pass, 0, 16);
    const ManifestRequest round = bm.make_request(16, true);
    const GeneratedManifest gp = models::common::generate_tree_manifest(tree, prompt, {}, nullptr, nullptr);
    const GeneratedManifest gr = models::common::generate_tree_manifest(tree, round, {}, nullptr, nullptr);
    bool same = true;
    for (int v = 0; v < 4; ++v) {
      const auto a = visit_state_uses(gp.manifest, v), b = visit_state_uses(gr.manifest, v);
      same = same && !a.empty() && a == b;
    }
    check(same, at + ": a 16-row prompt pass and a 16-row round at " + std::to_string(p) +
                    " use the same bytes of every K/V plane and draft");
    // Visit 0 (global, FP8): data written at p rows, scales at kv_cap data rows + p scale rows.
    const ResourceObject* k0 = find_object(gr.manifest, ObjectKind::kv_exact, OwnerKind::visit, 0, 0);
    bool global_ok = k0 != nullptr;
    int seen = 0;
    for (const auto& st : gr.manifest.steps) {
      if (st.kind != StepKind::layer || st.visit != 0 || !k0) continue;
      for (const StepUse& u : st.uses) {
        if (u.object != k0->id) continue;
        const bool scale = u.offset >= uint64_t(g->kv_cap) * kPlaneRow;
        const uint64_t want = scale ? uint64_t(g->kv_cap) * kPlaneRow + uint64_t(p) * kScaleRow : uint64_t(p) * kPlaneRow;
        global_ok = global_ok && u.write_offset == want && u.write_bytes == 16 * (scale ? kScaleRow : kPlaneRow);
        ++seen;
      }
    }
    check(global_ok && seen == 2, at + ": the global K plane writes data at p rows and scales past kv_cap data rows");
    // Visit 1 (ring): data written at slot_of(p), scales past the ring's data rows.
    const int64_t ring = op_sizing::window_ring_slots(kWin1, 0, g->rows_cap, g->wide_rows, g->kv_cap);
    const int64_t slot = op_sizing::kv_ring_slot_of(p, ring, 0, 0);
    const ResourceObject* k1 = find_object(gr.manifest, ObjectKind::kv_exact, OwnerKind::visit, 1, 0);
    bool ring_ok = k1 != nullptr && ring > 0 && ring < g->kv_cap && slot + 16 <= ring;
    seen = 0;
    for (const auto& st : gr.manifest.steps) {
      if (st.kind != StepKind::layer || st.visit != 1 || !k1) continue;
      for (const StepUse& u : st.uses) {
        if (u.object != k1->id) continue;
        const bool scale = u.offset >= uint64_t(ring) * kPlaneRow;
        const uint64_t want = scale ? uint64_t(ring) * kPlaneRow + uint64_t(slot) * kScaleRow : uint64_t(slot) * kPlaneRow;
        ring_ok = ring_ok && u.write_offset == want;
        ++seen;
      }
    }
    check(ring_ok && seen == 2, at + ": the 1024-window ring writes p's slot (KvRef::slot_of over its ring), scales past it");
  }
}

// Rings by the backend's formula over the bound geometry; linear only where that ring would not be fewer slots.
void test_bound_geometry_windows(const ModuleNode& tree) {
  KvCache swa{};
  swa.n_kv = kNkv;
  swa.head_dim = kHeadDim;
  swa.window = kWin1;
  ManifestRequest r;
  r.phase = ManifestPhase::decode;
  r.round_rows = 64;
  r.context = kGeoCtx;
  // 4096-row passes and 64-row rounds: round64(1024 + max(48 + 64, 4096)) = 5120, far below 128K positions.
  r.kv_geometry = geometry(kGeoCtx + 64, 4096, 64, 4);
  check(swa.ring_slots(r) == 5120 && swa.total_slots(r) == 5120 && swa.is_ring(r),
        "bound: a 1024 window with 4096-row passes keeps a 5120-slot ring, not kv_cap slots");
  // A layer-major sub-pass of 1024 rows: round64(1024 + max(112, 1024)) = 2048.
  r.kv_geometry = geometry(kGeoCtx + 64, 1024, 64, 4);
  check(swa.ring_slots(r) == 2048, "bound: 1024-row sub-passes give a 2048-slot ring");
  // 16-row passes and 64-row rounds: round64(1024 + max(3 x 16 + 64, 16)) = 1152 for a prompt (its round_rows 1) and a
  // round alike; unbound, the prompt would take ring_session_rows_cap: round64(1024 + max(64, 256)) = 1280.
  r.kv_geometry = geometry(kGeoCtx + 64, 16, 64, 4);
  r.round_rows = 64;
  const int64_t in_round = swa.ring_slots(r);
  r.phase = ManifestPhase::prefill;
  r.round_rows = 1;
  check(in_round == 1152 && swa.ring_slots(r) == 1152,
        "bound: the ring takes the session's wide_rows and rows_cap, not the request's round");
  r.kv_geometry = nullptr;
  check(swa.ring_slots(r) == 1280, "unbound: the prompt's ring keeps ring_session_rows_cap and its own round");
  r.phase = ManifestPhase::decode;
  r.round_rows = 16;
  // Nothing bounds a pass (ABI 113 rows_cap INT32_MAX): the ring would not be fewer slots, so the cache is linear.
  r.kv_geometry = geometry(kGeoCtx + 32, INT_MAX, 16, 4);
  check(swa.ring_slots(r) == 0 && swa.total_slots(r) == kGeoCtx + 32,
        "bound: rows_cap INT32_MAX keeps every window cache linear over kv_cap");
  // A short context: the 5120-slot ring is not fewer than kv_cap = 2048 + 32 slots: linear.
  r.context = 2048;
  r.kv_geometry = geometry(2048 + 32, 4096, 16, 4);
  check(swa.ring_slots(r) == 0 && swa.total_slots(r) == 2080, "bound: a short session keeps the window cache linear");
  // The sink: round64(4 + 512 + 4096) = 4672 slots, positions below the sink kept.
  KvCache sunk = swa;
  sunk.window = kWin2;
  sunk.sink = kSink2;
  r.context = kGeoCtx;
  r.kv_geometry = geometry(kGeoCtx + 32, 4096, 16, 4);
  check(sunk.ring_slots(r) == 4672, "bound: a 4-position sink in front of a 512 window gives 4672 slots");

  // In the manifests: the short session declares linear window planes at prefill and decode alike.
  const auto g = geometry(2048 + 32, 4096, FLYX_MAX_ROWS, 4);
  SessionBinding sb = geometry_binding(g);
  sb.context_cap = 2048;
  const BoundModelTree bm{&tree, sb};
  const GeneratedManifest gp = models::common::generate_tree_manifest(
      tree, bm.make_request(1024, false, ManifestOrder::pass_by_pass, 0, 512), {}, nullptr, nullptr);
  const GeneratedManifest gr =
      models::common::generate_tree_manifest(tree, bm.make_request(16, true), {}, nullptr, nullptr);
  check(gp.manifest.refusal.empty() && kv_signature(gp.manifest) == kv_signature(gr.manifest),
        "short session: prompt and round declare the same K/V objects");
  check_bound_sizes(gp.manifest, *g, "short session");
  const ResourceObject* k1 = find_object(gp.manifest, ObjectKind::kv_exact, OwnerKind::visit, 1, 0);
  check(k1 && k1->bytes == 2080 * (kPlaneRow + kScaleRow), "short session: the 1024-window plane is linear over kv_cap");
}

// A geometry the request cannot be sized from is refused: a refusal, no objects, steps, provenance or splits.
void test_bound_geometry_refusals(const ModuleNode& tree) {
  auto refused = [&](const ManifestRequest& req, const std::string& tag) {
    const GeneratedManifest gm = models::common::generate_tree_manifest(tree, req, {}, nullptr, nullptr);
    const bool ok = !gm.manifest.refusal.empty() && gm.manifest.objects.empty() && gm.manifest.steps.empty() &&
                    gm.provenance.empty() && gm.step_splits.empty();
    check(ok, tag + " (" + gm.manifest.refusal + ")");
  };
  auto request = [&](std::shared_ptr<const SessionKvGeometry> g, int rows, bool decode, int64_t pos = 0) {
    const BoundModelTree bm{&tree, geometry_binding(std::move(g), pos)};
    return decode ? bm.make_request(rows, true) : bm.make_request(rows, false, ManifestOrder::pass_by_pass, 0, rows);
  };
  const int64_t cap = kGeoCtx + 32;
  refused(request(geometry(0, 4096, 16, 4), 4096, false), "refused: a bound geometry without kv_cap");
  refused(request(geometry(cap, 0, 16, 4), 16, true), "refused: a bound geometry without rows_cap");
  refused(request(geometry(cap, 4096, 0, 4), 16, true), "refused: a bound geometry without wide_rows");
  refused(request(geometry(cap, 4096, 16, 4), 64, true), "refused: a 64-row round in a session of 16-row rounds");
  refused(request(geometry(kGeoCtx + 16, 4096, 16, 4), 4096, false), "refused: kv_cap short of context + 32");
  refused(request(geometry(cap, 4096, 16, 4), 4096, false, kGeoCtx - 100), "refused: a prompt past kv_cap");
  refused(request(geometry(cap, 4096, 16, 3), 16, true), "refused: cache_home short of the 4 declared caches");
  refused(request(geometry(cap, 4096, 16, 0), 16, true), "refused: no cache_home with 4 declared caches");
  {
    auto g = std::make_shared<SessionKvGeometry>(*geometry(cap, 4096, 16, 4));
    g->cache_home[2] = KvHome::unknown;
    refused(request(g, 16, true), "refused: a cache with no home");
  }
  // Accepted: more homes than declared caches (a model keeps some caches out of its manifest), any stated homes, and
  // no geometry at all (the static sizing).
  {
    auto g = std::make_shared<SessionKvGeometry>(*geometry(cap, 4096, 16, 6, KvHome::arena));
    g->cache_home[1] = KvHome::hosted_qsa;
    g->cache_home[4] = KvHome::tiered;
    const GeneratedManifest gm =
        models::common::generate_tree_manifest(tree, request(g, 16, true), {}, nullptr, nullptr);
    check(gm.manifest.refusal.empty() && !gm.manifest.steps.empty(),
          "accepted: cache_home may name more caches than the manifest declares");
    check(interfaces::kv_geometry_refusal(request(g, 16, true), 7) != "",
          "kv_geometry_refusal: 6 homes for 7 declared caches is short");
  }
  ManifestRequest unbound = request(nullptr, 16, true);
  check(unbound.kv_geometry == nullptr && interfaces::kv_geometry_refusal(unbound, 99).empty(),
        "unbound requests are never refused for geometry");
}

// Inkling-2 (its own manifest hooks over the shared generator): 9 visits each owning a cache, windows of 8, rebuildable
// drafts on the global visits, a DSpark drafter with a global and a 16-window cache.
models::inkling2::Layout inkling_layout() {
  models::inkling2::Layout L;
  L.hidden = 64;
  L.vocab = 100;
  L.core_start = 2;
  L.core_end = 4;
  L.n_passes = 3;
  L.dense_bytes.assign(5, 1000);
  L.expert_bytes.assign(5, 16000);
  L.embed_bytes = 5000;
  L.head_bytes = 6000;
  auto visit = [&](int layer, int pass, bool push, int window, int loop) {
    models::inkling2::VisitShape v;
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
  // DSpark: its shared weights and two layers, every part read by the context step.
  L.drafter.parts = {{"drafter shared", 3000, true}, {"drafter layer 0", 2000, true}, {"drafter layer 1", 2000, true}};
  return L;
}

void test_inkling_bound_geometry() {
  const models::inkling2::Layout L = inkling_layout();
  const ModuleNode tree = models::inkling2::build_inkling_model_tree(models::inkling2::spec_from_layout(L));
  ManifestGenOptions mode_a;
  mode_a.granularity = StepGranularity::layer_visit;
  mode_a.expert_group_size = 8;
  constexpr int64_t ctx = 33280;
  const uint64_t prow = 2 * 16, srow = 2 * 4, drow = 2 * 2 * 16 * 2;
  for (const int wide : {FLYX_MAX_ROWS, 64}) {
    const auto g = geometry(ctx + std::max(32, wide), 8192, wide, L.visits.size());
    SessionBinding sb = geometry_binding(g);
    sb.context_cap = ctx;
    const BoundModelTree bm{&tree, sb};
    sb.pos_begin = 16384;
    const BoundModelTree cont{&tree, sb};
    const std::vector<ManifestRequest> reqs = {
        bm.make_request(32768 - 512, false, ManifestOrder::layer_by_layer, 8192, 32768 - 512),
        cont.make_request(8192, false, ManifestOrder::pass_by_pass, 0, 4096),
        bm.make_request(8, true),
        bm.make_request(wide, true),
    };
    const std::string at = "Inkling-2, wide_rows " + std::to_string(wide);
    std::map<uint64_t, uint64_t> first;
    bool same = true, sizes = true;
    const int64_t ring8 = op_sizing::window_ring_slots(8, 0, g->rows_cap, g->wide_rows, g->kv_cap);
    const int64_t ring16 = op_sizing::window_ring_slots(16, 0, g->rows_cap, g->wide_rows, g->kv_cap);
    const uint64_t draft = op_sizing::kv_draft_layout(g->kv_cap, 2, 16, 2).total_bytes;
    for (size_t i = 0; i < reqs.size(); ++i) {
      const GeneratedManifest gm = models::inkling2::generate_manifest(tree, reqs[i], mode_a);
      sizes = sizes && gm.manifest.refusal.empty();
      const auto sig = kv_signature(gm.manifest);
      if (i == 0) first = sig;
      same = same && sig == first;
      for (int v = 0; v < int(L.visits.size()); ++v) {
        const bool swa = L.visits[size_t(v)].window > 0;
        const ResourceObject* k = find_object(gm.manifest, ObjectKind::kv_exact, OwnerKind::visit, v, 0);
        const ResourceObject* d = find_object(gm.manifest, ObjectKind::kv_draft, OwnerKind::visit, v, 0);
        sizes = sizes && k && k->bytes == uint64_t(swa ? ring8 : g->kv_cap) * (prow + srow);
        sizes = sizes && (swa ? d == nullptr : d != nullptr && d->bytes == draft);
      }
      const ResourceObject* dk0 = find_object(gm.manifest, ObjectKind::kv_exact, OwnerKind::model, 0, 0);
      const ResourceObject* dk1 = find_object(gm.manifest, ObjectKind::kv_exact, OwnerKind::model, 0, 1);
      sizes = sizes && dk0 && dk1 && dk0->bytes == uint64_t(g->kv_cap) * drow && dk1->bytes == uint64_t(ring16) * drow;
    }
    check(ring8 > 0 && ring8 < g->kv_cap && ring16 > 0, at + ": its windows stay rings under the bound geometry");
    check(sizes, at + ": every visit's planes, drafts and the drafter's caches are sized from the geometry");
    check(same, at + ": prompts (layer by layer, a continuation) and rounds of 8 and " + std::to_string(wide) +
                    " rows declare the same K/V objects");
  }
  // One cache short: refused through Inkling's own entry point too.
  SessionBinding sb = geometry_binding(geometry(ctx + 32, 8192, 16, L.visits.size() - 1));
  sb.context_cap = ctx;
  const BoundModelTree bm{&tree, sb};
  const GeneratedManifest gm = models::inkling2::generate_manifest(tree, bm.make_request(8, true), mode_a);
  check(!gm.manifest.refusal.empty() && gm.manifest.objects.empty(), "Inkling-2: a cache_home one cache short is refused");
}

// A Qwen3.5-style hybrid: three gated delta nets (no K/V cache) and one global attention: one target cache in the ABI
// 90 order.
void test_hybrid_bound_geometry() {
  models::common::ModelTreeBuilder tb;
  ModuleNode root = tb.make_node("hybrid_synth", ModuleKind::model);
  root.dims.hidden = kHidden;
  root.children.push_back(tb.make_embed(kHidden, 1024, 1ull << 20, FLYX_DT_GGML_Q8_0, no_ws));
  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = kHidden;
  for (int p = 0; p < 4; ++p) {
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = kHidden;
    if (p < 3) {
      ModuleNode gdn = tb.make_node(lp + ".gdn", ModuleKind::gdn, p);
      gdn.dims.hidden = kHidden;
      gdn.weights.push_back(weight(lp + " gdn dense", ObjectKind::dense_weights, 2ull << 20));
      gdn.scratch_fn = no_ws;
      layer.children.push_back(std::move(gdn));
    } else {
      ModuleNode a = tb.make_node(lp + ".attn", ModuleKind::attention, p);
      a.dims.hidden = kHidden;
      a.dims.n_kv = kNkv;
      a.dims.head_dim = kHeadDim;
      a.weights.push_back(weight(lp + " attn dense", ObjectKind::dense_weights, 2ull << 20));
      KvCache kv{};
      kv.n_kv = kNkv;
      kv.head_dim = kHeadDim;
      models::common::ModelTreeBuilder::add_kv_states(a, kv, /*attach_rebuildable_draft_2bit=*/true);
      a.scratch_fn = no_ws;
      layer.children.push_back(std::move(a));
    }
    ModuleNode mlp = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
    mlp.dims.hidden = kHidden;
    mlp.weights.push_back(weight(lp + " mlp dense", ObjectKind::dense_weights, 3ull << 20));
    mlp.scratch_fn = no_ws;
    layer.children.push_back(std::move(mlp));
    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));
  root.children.push_back(tb.make_head(kHidden, 1024, 1ull << 20, /*tied=*/false, 0, true, FLYX_DT_GGML_Q8_0, no_ws));

  const auto g = geometry(kGeoCtx + 64, 4096, 64, 1);
  const BoundModelTree bm{&root, geometry_binding(g)};
  const GeneratedManifest gp = models::common::generate_tree_manifest(
      root, bm.make_request(8192, false, ManifestOrder::pass_by_pass, 0, 4096), {}, nullptr, nullptr);
  const GeneratedManifest gr = models::common::generate_tree_manifest(root, bm.make_request(64, true), {}, nullptr, nullptr);
  const ResourceObject* k = find_object(gp.manifest, ObjectKind::kv_exact, OwnerKind::visit, 3, 0);
  check(gp.manifest.refusal.empty() && gr.manifest.refusal.empty() && k &&
            k->bytes == uint64_t(g->kv_cap) * (kPlaneRow + kScaleRow) &&
            kv_signature(gp.manifest) == kv_signature(gr.manifest),
        "hybrid: one attention cache over kv_cap, the same objects at prefill and in a 64-row round");
  const BoundModelTree none{&root, geometry_binding(geometry(kGeoCtx + 64, 4096, 64, 0))};
  check(!models::common::generate_tree_manifest(root, none.make_request(64, true), {}, nullptr, nullptr)
             .manifest.refusal.empty(),
        "hybrid: a geometry homing none of its one cache is refused");
}

}  // namespace

int main() {
  const ModuleNode tree = build_tree();
  test_two_chunks_two_slices(tree);
  test_uneven_and_short_tail(tree);
  test_leaf_steps(tree);
  test_decode(tree);
  test_hardware_path_reads_positions(tree);
  const ModuleNode geo_tree = build_geometry_tree();
  test_bound_geometry_same_objects(geo_tree);
  test_bound_geometry_same_access(geo_tree);
  test_bound_geometry_windows(geo_tree);
  test_bound_geometry_refusals(geo_tree);
  test_inkling_bound_geometry();
  test_hybrid_bound_geometry();
  return flyx::test::finish("step_position_test");
}
