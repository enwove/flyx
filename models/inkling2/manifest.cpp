// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "models/inkling2/manifest.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace flyx::models::inkling2 {
namespace {

using interfaces::Access;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ObjectKind;
using interfaces::ObjectOwner;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::StepKind;
using interfaces::StepUse;

constexpr uint64_t kF32 = 4;
constexpr int kRoundSlots = 3, kMaxRows = 16;  // FLYX_ROUND_SLOTS, FLYX_MAX_ROWS: the rows a ring keeps for rewinds
// The backend session's rows_cap when its K/V ring is sized at seq allocation (alloc_state in
// backends/cuda/runtime/state.cpp: sequence_prefill_width(plans, prefill_rows), falling back to 256 rows when no
// plan is lowered yet — the state at the 32768-row bench load, where window layers measured sink 0, ring_pad 0,
// ring 1280 for window 1024). Mirrored here so manifest slot offsets match KvRef::slot_of as allocated.
constexpr int64_t kRingSessionRowsCap = 256;
constexpr int kPrefillSplits = 8;              // split-K parts of a prompt pass's attention
constexpr int kFlashStateExtra = 8;            // a flash row's softmax state: head_dim + 8 floats a head
constexpr uint64_t kGraphBase = 128u << 10, kGraphKernelBytes = 3584;  // runtime/graphs.cpp's prices

uint64_t u(int64_t v) { return v > 0 ? uint64_t(v) : 0; }

std::vector<int> slice_rows(int rows, int sub) {
  std::vector<int> out;
  if (sub <= 0 || rows <= sub) return {rows};
  for (int at = 0; at < rows; at += sub) out.push_back(std::min(sub, rows - at));
  return out;
}

// The experts of a group a round of `rows` rows touches, expected, with every row routing uniformly to top_k.
double touched_share(int rows, int top_k, int n_experts) {
  if (n_experts <= 0) return 0.0;
  const double miss = 1.0 - double(top_k) / double(n_experts);
  return 1.0 - std::pow(miss, double(std::max(rows, 0)));
}

}  // namespace

std::vector<interfaces::WorkspaceOp> visit_workspace_ops(const VisitShape& v, int hidden, int rows, bool prefill) {
  const uint64_t r = u(rows), H = u(hidden);
  const uint64_t nh = u(v.n_heads), hd = u(v.head_dim), kv_dim = u(v.n_kv) * hd, q_dim = nh * hd;
  const bool global = v.window == 0;
  const bool looped = v.loop_rank > 0;
  const uint64_t nq = (global || looped) ? 3 : 1;  // the bank mix's queries: global or looped layers write 3 slices
  // Attention: its projections, the queries, the split-K partials (flash prefill reads <= FLYX_MAX_ROWS rows when
  // d_rel <= 64), softmax state, mixed inputs, relative-position and sink inputs, K/V shortconv inputs, and GEMM
  // staging (abuf + run_sums: 2.25 B/elem, or q8 + scales + parts).
  using Items = std::vector<interfaces::WorkspaceItem>;
  const auto total = [](const Items& items) {
    uint64_t sum = 0;
    for (const auto& it : items) sum += it.bytes;
    return sum;
  };
  const uint64_t proj = std::max<uint64_t>({2 * q_dim + nh * u(v.d_rel), kv_dim, nh});
  const uint64_t part_rows = (prefill && v.d_rel <= 64) ? std::min<uint64_t>(r, kMaxRows) : r;
  const uint64_t attn_k_max = looped ? std::max<uint64_t>(2 * H, q_dim) : std::max<uint64_t>(H, q_dim);
  // GEMM staging: max(abuf + run_sums = 2.25 B/elem, q8 + scales + split parts = 1.125 B/elem + 24 MiB).
  // kQ8PartsFloats = 6 Mi floats (24 MiB) in backends/cuda/kernels/common/launch.cu.
  constexpr uint64_t kQ8PartsBytes = 24ull << 20;
  const uint64_t attn_scratch = std::max<uint64_t>(r * attn_k_max * 9 / 4, r * attn_k_max * 9 / 8 + kQ8PartsBytes);
  Items attn_items = {
      {"projections", r * proj * kF32},
      {"attention output rows", r * q_dim * kF32},
      {"queries", r * q_dim * kF32},
      {"split-K partials", part_rows * nh * kPrefillSplits * (hd + 2) * kF32},
      {"softmax state", r * nh * (hd + kFlashStateExtra) * kF32},
      {"mixed inputs", r * nq * H * kF32},
      {"relative inputs and sinks", r * nh * u(v.d_rel) * kF32 + r * nh * kF32},
      {"K/V shortconv inputs", r * 2 * kv_dim * kF32},
  };
  if (global) attn_items.push_back({"dynamic shortconv taps", r * 2 * u(v.n_kv) * u(v.conv) * kF32});
  attn_items.push_back({"GEMM staging", attn_scratch});
  // MoE: the router's logits, routes, gate|up rows (down aliases), activated rows, pairs & tasks, staged expert
  // inputs (FP4/q8 input planes: 1.375 B/elem), mixed input (post_raw aliases), normed input, and GEMM staging.
  const uint64_t top_k = u(v.top_k), inter = u(v.inter);
  const uint64_t moe_k_max = looped ? 2 * H : H;
  const uint64_t moe_scratch = std::max<uint64_t>(r * moe_k_max * 9 / 4, r * moe_k_max * 9 / 8 + kQ8PartsBytes);
  const uint64_t moe_stage = prefill ? (r * std::max<uint64_t>(H, top_k * inter) * 11 / 8)
                                     : (r * std::max<uint64_t>(H, top_k * inter) * 2);
  const Items moe_items = {
      {"router logits", r * u(v.n_experts) * kF32},
      {"expert ids and weights", r * top_k * (4 + kF32)},
      {"gate|up rows per pair (down aliases them)", r * top_k * std::max<uint64_t>(2 * inter, H) * kF32},
      {"activated rows per pair", r * top_k * inter * kF32},
      {"pairs and tasks", r * top_k * (4 + 16)},
      {"staged expert inputs", moe_stage},
      {"mixed input", r * H * kF32},
      {"normed input", r * H * kF32},
      {"GEMM staging", moe_scratch},
  };
  std::vector<interfaces::WorkspaceOp> ops;
  if (v.loop_rank > 0) {
    // Loop control: the concatenated and gated inputs and the gate.
    const Items loop_items = {{"concatenated and gated inputs", r * (2 * H + 2 * H) * kF32},
                              {"gate", r * u(v.loop_rank) * kF32}};
    ops.push_back({"loop control", total(loop_items), loop_items});
  }
  ops.push_back({"attention", total(attn_items), attn_items});
  ops.push_back({"moe", total(moe_items), moe_items});
  return ops;
}

ResourceManifest build_manifest(const Layout& L, const interfaces::ManifestRequest& req) {
  ResourceManifest m;
  const int V = int(L.visits.size());
  m.visits = V;
  const uint64_t H = u(L.hidden);
  const bool prefill = req.phase == ManifestPhase::prefill;
  const bool lbl = prefill && req.order == ManifestOrder::layer_by_layer;
  const int physical = int(L.dense_bytes.size());
  const int core_len = L.core_end - L.core_start;

  auto add = [&](const std::string& name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int slices = 1,
                 bool persistent = false, int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.bytes = bytes;
    o.slices = std::max(slices, 1);
    o.persistent = persistent;
    o.part = part;
    return m.add_object(o);
  };

  // ---- model-owned objects
  const int embed_w = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, L.embed_bytes);
  const int head_w = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, L.head_bytes);
  int drafter_w = -1;
  std::vector<int> drafter_kv;
  const int64_t kv_cap = std::max<int64_t>(req.context, 1) + std::max(2 * kMaxRows, req.round_rows);
  if (req.speculation && L.drafter.present) {
    drafter_w = add("drafter weights", ObjectKind::drafter_weights, {OwnerKind::model, 0}, L.drafter.weight_bytes);
    for (int i = 0; i < L.drafter.layers; ++i) {
      const int w = i < int(L.drafter.window.size()) ? L.drafter.window[size_t(i)] : 0;
      const int64_t positions = w > 0 ? std::min<int64_t>(kv_cap, w + std::max(kRoundSlots * kMaxRows + req.round_rows,
                                                                            std::max(req.sub_rows, req.pass_rows)))
                                      : kv_cap;
      const uint64_t row = 2ull * u(L.drafter.n_kv) * u(L.drafter.head_dim) * 2;  // K and V, binary16
      drafter_kv.push_back(add("drafter K/V " + std::to_string(i), ObjectKind::kv_exact, {OwnerKind::model, 0},
                               u(positions) * row, 1, true, i));
    }
  }
  int gather = -1, ring = -1, graph = -1;
  if (req.gather_rows > 0) {
    uint64_t largest = 0;
    for (int p = 0; p < physical; ++p) {
      const int e = std::max(L.visits.empty() ? 1 : L.visits[0].n_experts, 1);
      largest = std::max(largest, L.expert_bytes[size_t(p)] / u(e));
    }
    const int top_k = L.visits.empty() ? 0 : L.visits[0].top_k;
    gather = add("expert gather buffer", ObjectKind::staging, {OwnerKind::mover, 0},
                 u(req.gather_rows) * u(top_k) * largest, 1, false, 0);
  }
  if (req.ring_slots > 0)
    ring = add("layer streaming ring", ObjectKind::staging, {OwnerKind::mover, 0},
               u(req.ring_slots) * req.ring_slot_bytes, 1, false, 1);
  if (!prefill)
    graph = add("round graph", ObjectKind::graph, {OwnerKind::region, 0},
                kGraphBase + u(req.graph_kernel_nodes) * kGraphKernelBytes);
  (void)gather, (void)ring, (void)graph;

  // ---- per physical layer: dense weights and expert groups
  std::vector<int> dense(size_t(physical), -1);
  std::vector<std::vector<int>> groups(size_t(physical) + 0);
  std::vector<std::vector<uint64_t>> group_bytes(size_t(physical) + 0);
  std::vector<int> layer_experts(size_t(physical), 0), layer_top_k(size_t(physical), 0);
  for (const VisitShape& v : L.visits) {
    layer_experts[size_t(v.physical_layer)] = v.n_experts;
    layer_top_k[size_t(v.physical_layer)] = v.top_k;
  }
  for (int p = 0; p < physical; ++p) {
    dense[size_t(p)] = add("L" + std::to_string(p) + " dense", ObjectKind::dense_weights, {OwnerKind::layer, p},
                           L.dense_bytes[size_t(p)]);
    const int E = layer_experts[size_t(p)], g = std::max(req.expert_group, 1);
    for (int first = 0, part = 0; first < E; first += g, ++part) {
      const int n = std::min(g, E - first);
      const uint64_t bytes = L.expert_bytes[size_t(p)] * u(n) / u(E);
      group_bytes[size_t(p)].push_back(bytes);
      groups[size_t(p)].push_back(add("L" + std::to_string(p) + " experts " + std::to_string(first) + "-" +
                                          std::to_string(first + n - 1),
                                      ObjectKind::expert_group, {OwnerKind::layer, p}, bytes, 1, false, part));
    }
  }

  // ---- per visit: K/V, draft, ShortConv state
  // K/V is two objects per visit (K with its scales, V with its scales): the backend's KvRef holds
  // one pointer per plane (backends/cuda/blocks.h KvBuf: k, v, ks, vs are separate planes indexed by
  // slot), and each object lays its scale plane after all its position slots ([plane slots][scale
  // slots]), so the walk's per-step ranges and the kernels' slot indexing name the same bytes. A
  // position's row is kvd bytes per plane (FP8: 1 B/elem, else binary16) plus, FP8 only, n_kv floats
  // of scale per plane.
  struct KvPlanes {
    int k = -1, v = -1;
  };
  std::vector<KvPlanes> kv(size_t(V) + 0);
  std::vector<int> kv_draft(size_t(V), -1), conv(size_t(V) + 0);
  std::vector<uint64_t> kv_plane_row(size_t(V) + 0), kv_scale_row(size_t(V) + 0);
  std::vector<int64_t> kv_slots(size_t(V) + 0);
  std::vector<bool> kv_ring(size_t(V), false);  // window layer kept as a ring of slots (backend slot_of: p % slots)
  // The backend's ring span (window_ring_slots, backends/cuda/runtime/window_ring.h): the window plus
  // max(FLYX_ROUND_SLOTS*FLYX_MAX_ROWS + wide_rows, rows_cap) in whole 64s, where rows_cap is a fresh
  // sequence's prefill width (kRingSessionRowsCap above). The manifest mirrors that fallback so the
  // ring it declares is the ring the kernels' slot_of walks.
  for (int v = 0; v < V; ++v) {
    const VisitShape& s = L.visits[size_t(v)];
    const bool global = s.window == 0;
    const uint64_t kvd = u(s.n_kv) * u(s.head_dim);
    kv_plane_row[size_t(v)] = kvd * (req.kv_fp8 ? 1 : 2);
    kv_scale_row[size_t(v)] = req.kv_fp8 ? u(s.n_kv) * kF32 : 0;
    if (global) {
      kv_slots[size_t(v)] = kv_cap;
    } else {  // a ring: the window plus the backend session rows cap its ring is sized with, in whole 64s
              // (window_ring_slots, fed by kRingSessionRowsCap — NOT this request's sub_rows/pass_rows:
              // measured at the 32768 load, backend ring 1280 = round64(1024+256), while a sub_rows-fed
              // span would claim 9216)
      const int64_t span = std::max<int64_t>(int64_t(kRoundSlots) * kMaxRows + std::max(req.round_rows, kMaxRows),
                                             kRingSessionRowsCap);
      const int64_t ring_slots = (s.window + span + 63) / 64 * 64;
      kv_slots[size_t(v)] = ring_slots < kv_cap ? ring_slots : kv_cap;
      kv_ring[size_t(v)] = ring_slots < kv_cap;  // else a slot a position (KvRef::slot_of with ring 0)
    }
    const std::string at = " visit " + std::to_string(v) + " (L" + std::to_string(s.physical_layer) + ")";
    // A ring visit's step uses at most three slices per plane (a whole-ring read plus two wrapped
    // write intervals); a linear visit one.
    const int kv_slices = kv_ring[size_t(v)] ? 3 : 1;
    const uint64_t slots_b = u(kv_slots[size_t(v)]);
    kv[size_t(v)].k = add("K/V" + at + " K", ObjectKind::kv_exact, {OwnerKind::visit, v},
                          slots_b * (kv_plane_row[size_t(v)] + kv_scale_row[size_t(v)]), kv_slices, true, 0);
    kv[size_t(v)].v = add("K/V" + at + " V", ObjectKind::kv_exact, {OwnerKind::visit, v},
                          slots_b * (kv_plane_row[size_t(v)] + kv_scale_row[size_t(v)]), kv_slices, true, 1);
    if (req.kv_draft && global) {  // 2-bit codes of K and V, and a 16-bit scale and offset per group of 16 values
      const uint64_t codes = 2 * kvd * 2 / 8, grids = 2 * kvd / 16 * 4;
      kv_draft[size_t(v)] = add("2-bit draft" + at, ObjectKind::kv_draft, {OwnerKind::visit, v},
                                u(kv_slots[size_t(v)]) * (codes + grids), 1, true);
    }
    const uint64_t channels = 2 * kvd + 2 * H;
    // The backend's ShortConv window (ShortConvBuf::win, runtime/state.cpp): FLYX_ROUND_SLOTS slots of
    // the last conv-1 rows' inputs per channel. The round replay inputs are decode-only scratch the
    // prefill steps never read, so they are not part of this object.
    conv[size_t(v)] = add("ShortConv" + at, ObjectKind::recurrent_state, {OwnerKind::visit, v},
                          u(int64_t(kRoundSlots)) * u(std::max(s.conv - 1, 0)) * channels * kF32, 1, true);
  }

  // ---- dependencies between visits: which visits' outputs each visit reads (the bank and the loop state)
  // hidden index i: i == 0 the embedding's output, i == v + 1 visit v's.
  std::vector<int> input_of(size_t(V) + 0);
  std::vector<std::vector<int>> bank(size_t(V) + 0), loop_in(size_t(V) + 0);
  {
    std::vector<int> res, loop_bank;
    int prelude_n = 0, loop_out = -1;
    for (int v = 0; v < V; ++v) {
      if (v == L.core_start) prelude_n = int(res.size());  // LOOP_PRELUDE
      const bool pass_start = core_len > 0 && v > L.core_start && v < L.core_start + L.n_passes * core_len &&
                              (v - L.core_start) % core_len == 0;
      if (pass_start) {  // LOOP_NEXT: this pass's bank beyond the prelude's and the first push becomes the loop bank
        const int skip = prelude_n + 1;
        loop_bank.assign(res.begin() + std::min<size_t>(size_t(skip), res.size()), res.end());
        loop_out = v;  // the output of the visit before, the pass's last
        res.resize(size_t(prelude_n));
      }
      input_of[size_t(v)] = pass_start ? L.core_start : v;  // the prelude's last output starts every pass
      if (L.visits[size_t(v)].res_push) res.push_back(input_of[size_t(v)]);
      bank[size_t(v)] = res;
      if (L.visits[size_t(v)].loop_rank > 0) {
        loop_in[size_t(v)] = loop_bank;
        if (loop_out >= 0) loop_in[size_t(v)].push_back(loop_out);
      }
    }
    bank.push_back(res);  // after the coda: the head's mix reads it (index V)
  }

  // ---- per chunk of rows (prefill) or the round
  const int chunk_rows_all = prefill ? (req.pass_rows > 0 ? std::min(req.pass_rows, req.rows) : req.rows) : req.round_rows;
  const int chunks = prefill ? std::max(1, (req.rows + std::max(chunk_rows_all, 1) - 1) / std::max(chunk_rows_all, 1)) : 1;
  for (int c = 0; c < chunks; ++c) {
    const int chunk_rows = prefill ? std::min(chunk_rows_all, req.rows - c * chunk_rows_all) : req.round_rows;
    const std::vector<int> rows = lbl ? slice_rows(chunk_rows, req.sub_rows) : std::vector<int>{chunk_rows};
    const int S = int(rows.size());
    const std::string cn = chunks > 1 ? " chunk " + std::to_string(c) : "";
    // row results: hidden[i], pending[v] (distinct `part` distinguishes hidden vs pending and chunks)
    std::vector<int> hidden(size_t(V) + 1), pending(size_t(V) + 0);
    hidden[0] = add("embedding output" + cn, ObjectKind::row_result, {OwnerKind::model, 0}, u(chunk_rows) * H * kF32, S,
                    false, c * 2);
    for (int v = 0; v < V; ++v) {
      hidden[size_t(v) + 1] = add("output of visit " + std::to_string(v) + cn, ObjectKind::row_result,
                                  {OwnerKind::visit, v}, u(chunk_rows) * H * kF32, S, false, c * 2);
      pending[size_t(v)] = add("pending rows of visit " + std::to_string(v) + cn, ObjectKind::row_result,
                               {OwnerKind::visit, v}, u(chunk_rows) * H * kF32, S, false, c * 2 + 1);
    }
    std::vector<int> taps;
    if (req.speculation && L.drafter.present)
      for (size_t t = 0; t < L.taps.size(); ++t)
        taps.push_back(add("feature tap " + std::to_string(t) + cn, ObjectKind::feature_tap,
                           {OwnerKind::visit, std::max(L.taps[t].after_visits - 1, 0)}, u(chunk_rows) * H * kF32, S,
                           false, c * int(L.taps.size()) + int(t)));
    auto begin_of = [&](int s) {
      int b = 0;
      for (int i = 0; i < s; ++i) b += rows[size_t(i)];
      return b;
    };
    auto slice_bytes = [&](int slice) { return u(rows[size_t(slice)]) * H * kF32; };
    auto slice_offset = [&](int slice) { return u(begin_of(slice)) * H * kF32; };
    auto tap_uses = [&](int after_visits, bool normed, int slice, uint64_t row_bytes, uint64_t row_off,
                        std::vector<StepUse>* uses) {
      for (size_t t = 0; t < L.taps.size() && t < taps.size(); ++t)
        if (L.taps[t].after_visits == after_visits && L.taps[t].normed == normed)
          uses->push_back({taps[t], slice, row_bytes, Access::write, row_bytes, 0, row_off, row_off});
    };

    // steps of one visit for slice s
    auto layer_step = [&](int v, int s, int row_begin) {
      const VisitShape& sh = L.visits[size_t(v)];
      const int p = sh.physical_layer, r = rows[size_t(s)];
      ResourceStep st;
      st.kind = StepKind::layer;
      st.name = "visit " + std::to_string(v) + " L" + std::to_string(p) + (sh.pass ? " pass " + std::to_string(sh.pass) : "") +
                (S > 1 ? " sub-batch " + std::to_string(s) : "") + (chunks > 1 ? " chunk " + std::to_string(c) : "");
      st.visit = v;
      st.physical_layer = p;
      st.chunk = c;
      st.slice = s;
      st.rows = r;
      const uint64_t sb = slice_bytes(s);
      const uint64_t so = slice_offset(s);
      st.uses.push_back({dense[size_t(p)], 0, m.objects[size_t(dense[size_t(p)])].bytes, Access::read, 0, 0, 0, 0});
      const double share = touched_share(r, sh.top_k, sh.n_experts);
      for (size_t g = 0; g < groups[size_t(p)].size(); ++g) {
        StepUse use{groups[size_t(p)][g], 0, group_bytes[size_t(p)][g], Access::read, 0, 0, 0, 0};
        use.read_in_place_bytes = uint64_t(std::ceil(double(group_bytes[size_t(p)][g]) * share));
        st.uses.push_back(use);
      }
      // K/V, in the backend's layout (KvRef::slot_of, backends/cuda/kernels/kernels.cuh): a step's queries are
      // positions [pos_begin, pos_end); a global layer reads every position so far, a window layer the last
      // `window` positions each row reads, [max(0, pos_begin - window + 1), pos_end) over the step.  Only rows
      // before pos_begin exist before the step; the step writes its own rows at their positions.  A ring visit
      // (slots < cap) places position p in slot p % slots (sink 0), so a range can wrap into two slot intervals:
      // emit one use per interval (slice 0 then 1), never a pretended-contiguous prefix; a range covering the
      // whole ring is the ring itself (slice 0, plus the write intervals as slices 1 and 2 when the step writes
      // fewer positions than the ring holds).  Linear (global, and a window layer whose ring would hold the
      // whole context): slot = position, one interval.  Every interval is emitted once per plane object.
      const int64_t pos_end = prefill ? int64_t(c) * chunk_rows_all + row_begin + r : req.context;
      const int64_t pos_begin = pos_end - r;
      const int64_t read_lo = sh.window > 0 ? std::max<int64_t>(0, pos_begin - sh.window + 1) : 0;
      struct KvInterval {
        int slice;
        int64_t slot_begin, len, write_begin, write_len;  // positions, in slot space
        Access access;
      };
      std::vector<KvInterval> kv_ivs;
      if (kv_ring[size_t(v)]) {
        const int64_t slots = kv_slots[size_t(v)];
        auto write_ivs = [&](int64_t from_pos) {
          std::vector<KvInterval> out;
          int64_t at = from_pos;
          while (at < pos_end) {
            const int64_t slot = at % slots;
            const int64_t len = std::min(pos_end - at, slots - slot);
            out.push_back({0, slot, len, slot, len, Access::write});
            at += len;
          }
          return out;
        };
        if (pos_end - read_lo >= slots) {
          if (r >= slots) {
            kv_ivs.push_back({0, 0, slots, 0, slots, Access::read_write});
          } else {
            kv_ivs.push_back({0, 0, slots, 0, 0, Access::read});
            const auto ws = write_ivs(pos_begin);
            for (size_t i = 0; i < ws.size(); ++i) kv_ivs.push_back({int(1 + i), ws[i].slot_begin, ws[i].len, ws[i].slot_begin,
                                                                     ws[i].len, Access::write});
          }
        } else {
          int64_t at = read_lo;
          int slice = 0;
          while (at < pos_end) {
            const int64_t slot = at % slots;
            const int64_t len = std::min(pos_end - at, slots - slot);
            const int64_t wb = std::max(at, pos_begin), we = std::min(at + len, pos_end);
            const int64_t wl = we > wb ? we - wb : 0;
            kv_ivs.push_back({slice++, slot, len, wl > 0 ? wb % slots : slot, wl,
                              wl > 0 ? Access::read_write : Access::read});
            at += len;
          }
        }
      } else {
        const int64_t seen = std::min<int64_t>(pos_end, kv_slots[size_t(v)]);
        const int64_t from = std::min(read_lo, seen);
        const int64_t wb = std::max<int64_t>(pos_begin, from);
        const int64_t written = std::max<int64_t>(0, std::min(pos_end, seen) - wb);
        kv_ivs.push_back({0, from, seen - from, wb, written, Access::read_write});
      }
      {
        // One use per plane segment: the data plane at [slot*row) and (FP8) its scale plane after all
        // slots, [slots*row + slot*scale_row). The walk unions the segments of one slice into the
        // contiguous range the executor maps.
        const KvPlanes& pl = kv[size_t(v)];
        const uint64_t prow = kv_plane_row[size_t(v)], srow = kv_scale_row[size_t(v)];
        const uint64_t scale_base = u(kv_slots[size_t(v)]) * prow;
        for (const auto& iv : kv_ivs) {
          if (iv.len <= 0) continue;
          for (int object : {pl.k, pl.v})
            for (int plane = 0; plane < 2; ++plane) {
              if (plane == 1 && srow == 0) continue;
              const uint64_t row = plane == 0 ? prow : srow;
              const uint64_t base = plane == 0 ? 0 : scale_base;
              StepUse use;
              use.object = object;
              use.slice = iv.slice;
              use.bytes = u(iv.len) * row;
              use.access = iv.access;
              use.write_bytes = u(iv.write_len) * row;
              use.read_in_place_bytes = 0;
              use.offset = base + u(iv.slot_begin) * row;
              use.write_offset = base + u(iv.write_begin) * row;
              st.uses.push_back(use);
            }
        }
      }
      if (kv_draft[size_t(v)] >= 0) {
        const uint64_t draft_row = m.objects[size_t(kv_draft[size_t(v)])].bytes / u(kv_slots[size_t(v)]);
        const int64_t draft_seen = std::min<int64_t>(pos_end, kv_slots[size_t(v)]);
        const int64_t draft_written = std::min<int64_t>(r, draft_seen);
        st.uses.push_back({kv_draft[size_t(v)], 0, u(draft_seen) * draft_row, Access::read_write,
                           u(draft_written) * draft_row, 0, 0, u(draft_seen - draft_written) * draft_row});
      }
      st.uses.push_back({conv[size_t(v)], 0, m.objects[size_t(conv[size_t(v)])].bytes, Access::read_write,
                         m.objects[size_t(conv[size_t(v)])].bytes, 0, 0, 0});
      // rows in: the previous visit's output and pending rows (a looped pass starts from the prelude's last output)
      st.uses.push_back({hidden[size_t(input_of[size_t(v)])], s, sb, Access::read, 0, 0, so, 0});
      if (v > 0 && input_of[size_t(v)] == v) st.uses.push_back({pending[size_t(v) - 1], s, sb, Access::read, 0, 0, so, 0});
      else if (v > 0) st.uses.push_back({pending[size_t(input_of[size_t(v)]) - 1], s, sb, Access::read, 0, 0, so, 0});
      for (int h : bank[size_t(v)]) st.uses.push_back({hidden[size_t(h)], s, sb, Access::read, 0, 0, so, 0});
      for (int h : loop_in[size_t(v)]) st.uses.push_back({hidden[size_t(h)], s, sb, Access::read, 0, 0, so, 0});
      st.uses.push_back({hidden[size_t(v) + 1], s, sb, Access::write, sb, 0, so, so});
      st.uses.push_back({pending[size_t(v)], s, sb, Access::write, sb, 0, so, so});
      tap_uses(v + 1, false, s, sb, so, &st.uses);
      if (gather >= 0) st.uses.push_back({gather, 0, m.objects[size_t(gather)].bytes, Access::read_write, 0, 0, 0, 0});
      if (ring >= 0) st.uses.push_back({ring, 0, m.objects[size_t(ring)].bytes, Access::read_write, 0, 0, 0, 0});
      st.workspace_ops = visit_workspace_ops(sh, L.hidden, r, prefill);
      if (sh.loop_rank > 0) st.workspace_carry_bytes = 4 * u(r) * H * kF32;  // the four loop messages, attention to MoE
      return st;
    };

    if (!prefill && req.speculation && L.drafter.present) {
      const DrafterShape& d = L.drafter;
      ResourceStep st;
      st.kind = StepKind::drafter_round;
      st.name = "drafter round";
      st.rows = d.block;
      st.uses.push_back({drafter_w, 0, d.weight_bytes, Access::read, 0, 0, 0, 0});
      const uint64_t d_row = 2ull * u(d.n_kv) * u(d.head_dim) * 2;
      for (int k : drafter_kv) {
        const uint64_t d_bytes = m.objects[size_t(k)].bytes;
        const uint64_t d_wb = std::min<uint64_t>(u(d.block) * d_row, d_bytes);
        st.uses.push_back({k, 0, d_bytes, Access::read_write, d_wb, 0, 0, d_bytes - d_wb});
      }
      for (int t : taps) st.uses.push_back({t, 0, slice_bytes(0), Access::read, 0, 0, slice_offset(0), 0});
      const uint64_t B = u(d.block);
      const uint64_t proj = std::max<uint64_t>(u(d.n_heads + 2 * d.n_kv) * u(d.head_dim), 2 * u(d.inter));
      st.workspace_ops = {{"drafter block",
                           B * (2 * u(d.hidden) + proj + std::max<uint64_t>(u(d.n_heads) * u(d.head_dim), u(d.inter)) +
                                u(d.n_heads) * u(d.head_dim) + u(d.hidden)) * kF32 +
                               B * u(d.vocab_out) * kF32}};
      m.steps.push_back(std::move(st));
    }

    {  // the embedding
      for (int s = 0; s < S; ++s) {
        ResourceStep st;
        st.kind = StepKind::embed;
        st.name = "embedding" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = rows[size_t(s)];
        const uint64_t table = u(L.embed_bytes) / std::max<uint64_t>(u(L.vocab), 1) * u(rows[size_t(s)]);
        StepUse use{embed_w, 0, L.embed_bytes, Access::read, 0, table, 0, 0};
        st.uses.push_back(use);
        const uint64_t sb = slice_bytes(s);
        const uint64_t so = slice_offset(s);
        st.uses.push_back({hidden[0], s, sb, Access::write, sb, 0, so, so});
        tap_uses(0, false, s, sb, so, &st.uses);
        st.workspace_ops = {{"embed norm", sb}};
        m.steps.push_back(std::move(st));
      }
    }
    if (lbl) {
      for (int v = 0; v < V; ++v)
        for (int s = 0; s < S; ++s) m.steps.push_back(layer_step(v, s, begin_of(s)));
    } else {
      for (int v = 0; v < V; ++v) m.steps.push_back(layer_step(v, 0, 0));
    }
    if (req.speculation && L.drafter.present && prefill) {  // the drafter takes the pass's rows as context
      const DrafterShape& d = L.drafter;
      const uint64_t d_row = 2ull * u(d.n_kv) * u(d.head_dim) * 2;
      for (int s = 0; s < S; ++s) {
        ResourceStep st;
        st.kind = StepKind::drafter_context;
        st.name = "drafter context" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = rows[size_t(s)];
        st.uses.push_back({drafter_w, 0, d.weight_bytes, Access::read, 0, 0, 0, 0});
        const uint64_t r = u(rows[size_t(s)]);
        for (int k : drafter_kv) {
          const uint64_t d_seen = std::min<uint64_t>(
              m.objects[size_t(k)].bytes, u(int64_t(c) * chunk_rows_all + begin_of(s) + rows[size_t(s)]) * d_row);
          const uint64_t d_wb = std::min<uint64_t>(r * d_row, d_seen);
          st.uses.push_back({k, 0, d_seen, Access::read_write, d_wb, 0, 0, d_seen - d_wb});
        }
        for (int t : taps) st.uses.push_back({t, s, slice_bytes(s), Access::read, 0, 0, slice_offset(s), 0});
        st.workspace_ops = {{"context", r * (u(d.hidden) + 2 * u(d.n_kv) * u(d.head_dim)) * kF32 * u(std::max(d.layers, 1))}};
        m.steps.push_back(std::move(st));
      }
    }
    // The final bank mix over the pass's rows, and the head on the last row (a round's: every row).
    for (int s = 0; s < S; ++s) {
      ResourceStep st;
      st.kind = StepKind::head;
      st.name = "head" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
      st.chunk = c;
      st.slice = s;
      st.rows = rows[size_t(s)];
      const uint64_t sb = slice_bytes(s);
      const uint64_t so = slice_offset(s);
      for (int h : bank[size_t(V)]) st.uses.push_back({hidden[size_t(h)], s, sb, Access::read, 0, 0, so, 0});
      st.uses.push_back({hidden[size_t(V)], s, sb, Access::read, 0, 0, so, 0});
      st.uses.push_back({pending[size_t(V) - 1], s, sb, Access::read, 0, 0, so, 0});
      tap_uses(V, true, s, sb, so, &st.uses);
      const bool last = s + 1 == S;
      if (last) st.uses.push_back({head_w, 0, L.head_bytes, Access::read, 0, 0, 0, 0});
      const uint64_t head_rows = prefill ? 1 : u(rows[size_t(s)]);
      st.workspace_ops = {{"bank mix", u(rows[size_t(s)]) * H * kF32},
                          {"head", last ? head_rows * u(L.vocab) * kF32 * 3 : 0}};
      m.steps.push_back(std::move(st));
    }
  }
  return m;
}

}  // namespace flyx::models::inkling2
