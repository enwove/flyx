// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Test-only reference copy of the pre-tree models/inkling2/manifest.cpp builder at bd14a5244.
// Kept solely for model_tree_test regression comparison until the GPU run-c check passes, then deleted and replaced
// by a snapshot of the tree-generated manifest.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "models/inkling2/manifest.h"

namespace flyx::test::legacy_inkling2 {

using flyx::interfaces::Access;
using flyx::interfaces::ManifestOrder;
using flyx::interfaces::ManifestPhase;
using flyx::interfaces::ManifestRequest;
using flyx::interfaces::ObjectKind;
using flyx::interfaces::ObjectOwner;
using flyx::interfaces::OwnerKind;
using flyx::interfaces::ResourceManifest;
using flyx::interfaces::ResourceObject;
using flyx::interfaces::ResourceStep;
using flyx::interfaces::StepKind;
using flyx::interfaces::StepUse;
using flyx::models::inkling2::DrafterShape;
using flyx::models::inkling2::Layout;
using flyx::models::inkling2::TapShape;
using flyx::models::inkling2::VisitShape;

namespace detail {

constexpr uint64_t kF32 = 4;
constexpr int kRoundSlots = 3, kMaxRows = 16;
constexpr int64_t kRingSessionRowsCap = 256;
constexpr int kPrefillSplits = 8;
constexpr int kFlashStateExtra = 8;
constexpr uint64_t kGraphBase = 128u << 10, kGraphKernelBytes = 3584;

inline uint64_t u(int64_t v) { return v > 0 ? uint64_t(v) : 0; }

inline std::vector<int> slice_rows(int rows, int sub) {
  std::vector<int> out;
  if (sub <= 0 || rows <= sub) return {rows};
  for (int at = 0; at < rows; at += sub) out.push_back(std::min(sub, rows - at));
  return out;
}

inline double touched_share(int rows, int top_k, int n_experts) {
  if (n_experts <= 0) return 0.0;
  const double miss = 1.0 - double(top_k) / double(n_experts);
  return 1.0 - std::pow(miss, double(std::max(rows, 0)));
}

inline std::vector<flyx::interfaces::WorkspaceOp> visit_workspace_ops(const VisitShape& v, int hidden, int rows,
                                                                      bool prefill) {
  const uint64_t r = u(rows), H = u(hidden);
  const uint64_t nh = u(v.n_heads), hd = u(v.head_dim), kv_dim = u(v.n_kv) * hd, q_dim = nh * hd;
  const bool global = v.window == 0;
  const bool looped = v.loop_rank > 0;
  const uint64_t nq = (global || looped) ? 3 : 1;
  using Items = std::vector<flyx::interfaces::WorkspaceItem>;
  const auto total = [](const Items& items) {
    uint64_t sum = 0;
    for (const auto& it : items) sum += it.bytes;
    return sum;
  };
  const uint64_t proj = std::max<uint64_t>({2 * q_dim + nh * u(v.d_rel), kv_dim, nh});
  const uint64_t part_rows = (prefill && v.d_rel <= 64) ? std::min<uint64_t>(r, kMaxRows) : r;
  const uint64_t attn_k_max = looped ? std::max<uint64_t>(2 * H, q_dim) : std::max<uint64_t>(H, q_dim);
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
  std::vector<flyx::interfaces::WorkspaceOp> ops;
  if (v.loop_rank > 0) {
    const Items loop_items = {{"concatenated and gated inputs", r * (2 * H + 2 * H) * kF32},
                              {"gate", r * u(v.loop_rank) * kF32}};
    ops.push_back({"loop control", total(loop_items), loop_items});
  }
  ops.push_back({"attention", total(attn_items), attn_items});
  ops.push_back({"moe", total(moe_items), moe_items});
  return ops;
}

}  // namespace detail

inline ResourceManifest build_manifest(const Layout& L, const ManifestRequest& req) {
  using namespace detail;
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

  const int embed_w = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, L.embed_bytes);
  const int head_w = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, L.head_bytes);
  std::vector<int> drafter_w;  // one drafter_weights object per drafter part (part = index)
  std::vector<int> drafter_kv;
  const int64_t kv_cap = std::max<int64_t>(req.context, 1) + std::max(2 * kMaxRows, req.round_rows);
  if (req.speculation && L.drafter.present) {
    for (size_t k = 0; k < L.drafter.parts.size(); ++k)
      drafter_w.push_back(add(L.drafter.parts[k].name, ObjectKind::drafter_weights, {OwnerKind::model, 0},
                              L.drafter.parts[k].bytes, 1, false, int(k)));
    for (int i = 0; i < L.drafter.layers; ++i) {
      const int w = i < int(L.drafter.window.size()) ? L.drafter.window[size_t(i)] : 0;
      const int64_t positions = w > 0 ? std::min<int64_t>(kv_cap, w + std::max(kRoundSlots * kMaxRows + req.round_rows,
                                                                            std::max(req.sub_rows, req.pass_rows)))
                                      : kv_cap;
      const uint64_t row = 2ull * u(L.drafter.n_kv) * u(L.drafter.head_dim) * 2;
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

  std::vector<int> kv(size_t(V) + 0), kv_draft(size_t(V), -1), conv(size_t(V) + 0);
  std::vector<uint64_t> kv_row(size_t(V) + 0);
  std::vector<int64_t> kv_slots(size_t(V) + 0);
  std::vector<bool> kv_ring(size_t(V), false);
  for (int v = 0; v < V; ++v) {
    const VisitShape& s = L.visits[size_t(v)];
    const bool global = s.window == 0;
    const uint64_t kvd = u(s.n_kv) * u(s.head_dim);
    if (global) {
      kv_row[size_t(v)] = req.kv_fp8 ? 2 * kvd + 2 * u(s.n_kv) * kF32 : 2 * kvd * 2;
      kv_slots[size_t(v)] = kv_cap;
    } else {
      kv_row[size_t(v)] = 2 * kvd * 2;
      const int64_t span = std::max<int64_t>(int64_t(kRoundSlots) * kMaxRows + std::max(req.round_rows, kMaxRows),
                                             kRingSessionRowsCap);
      const int64_t ring_slots = (s.window + span + 63) / 64 * 64;
      kv_slots[size_t(v)] = ring_slots < kv_cap ? ring_slots : kv_cap;
      kv_ring[size_t(v)] = ring_slots < kv_cap;
    }
    const std::string at = " visit " + std::to_string(v) + " (L" + std::to_string(s.physical_layer) + ")";
    kv[size_t(v)] = add("K/V" + at, ObjectKind::kv_exact, {OwnerKind::visit, v},
                        u(kv_slots[size_t(v)]) * kv_row[size_t(v)], kv_ring[size_t(v)] ? 2 : 1, true);
    if (req.kv_draft && global) {
      const uint64_t codes = 2 * kvd * 2 / 8, grids = 2 * kvd / 16 * 4;
      kv_draft[size_t(v)] = add("2-bit draft" + at, ObjectKind::kv_draft, {OwnerKind::visit, v},
                                u(kv_slots[size_t(v)]) * (codes + grids), 1, true);
    }
    const uint64_t channels = 2 * kvd + 2 * H;
    conv[size_t(v)] = add("ShortConv" + at, ObjectKind::recurrent_state, {OwnerKind::visit, v},
                          channels * u(s.conv) * kF32, 1, true);
  }

  std::vector<int> input_of(size_t(V) + 0);
  std::vector<std::vector<int>> bank(size_t(V) + 0), loop_in(size_t(V) + 0);
  {
    std::vector<int> res, loop_bank;
    int prelude_n = 0, loop_out = -1;
    for (int v = 0; v < V; ++v) {
      if (v == L.core_start) prelude_n = int(res.size());
      const bool pass_start = core_len > 0 && v > L.core_start && v < L.core_start + L.n_passes * core_len &&
                              (v - L.core_start) % core_len == 0;
      if (pass_start) {
        const int skip = prelude_n + 1;
        loop_bank.assign(res.begin() + std::min<size_t>(size_t(skip), res.size()), res.end());
        loop_out = v;
        res.resize(size_t(prelude_n));
      }
      input_of[size_t(v)] = pass_start ? L.core_start : v;
      if (L.visits[size_t(v)].res_push) res.push_back(input_of[size_t(v)]);
      bank[size_t(v)] = res;
      if (L.visits[size_t(v)].loop_rank > 0) {
        loop_in[size_t(v)] = loop_bank;
        if (loop_out >= 0) loop_in[size_t(v)].push_back(loop_out);
      }
    }
    bank.push_back(res);
  }

  const int chunk_rows_all = prefill ? (req.pass_rows > 0 ? std::min(req.pass_rows, req.rows) : req.rows) : req.round_rows;
  const int chunks = prefill ? std::max(1, (req.rows + std::max(chunk_rows_all, 1) - 1) / std::max(chunk_rows_all, 1)) : 1;
  for (int c = 0; c < chunks; ++c) {
    const int chunk_rows = prefill ? std::min(chunk_rows_all, req.rows - c * chunk_rows_all) : req.round_rows;
    const std::vector<int> rows = lbl ? slice_rows(chunk_rows, req.sub_rows) : std::vector<int>{chunk_rows};
    const int S = int(rows.size());
    const std::string cn = chunks > 1 ? " chunk " + std::to_string(c) : "";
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
      const int64_t pos_end = prefill ? int64_t(c) * chunk_rows_all + row_begin + r : req.context;
      const int64_t pos_begin = pos_end - r;
      const uint64_t row = kv_row[size_t(v)];
      const int64_t read_lo = sh.window > 0 ? std::max<int64_t>(0, pos_begin - sh.window + 1) : 0;
      if (kv_ring[size_t(v)]) {
        const int64_t slots = kv_slots[size_t(v)];
        struct Interval {
          int64_t slot_begin, len, write_begin, write_len;
        };
        std::vector<Interval> ivs;
        int64_t at = read_lo;
        while (at < pos_end) {
          const int64_t slot = at % slots;
          const int64_t len = std::min(pos_end - at, slots - slot);
          const int64_t wb = std::max(at, pos_begin), we = std::min(at + len, pos_end);
          const int64_t w_begin = wb > at ? wb % slots : slot;
          const int64_t w_len = we > wb ? we - wb : 0;
          bool merged = false;
          for (auto& iv : ivs) {
            if (iv.slot_begin != slot) continue;
            iv.len = std::max(iv.len, len);
            if (w_len > 0) {
              if (iv.write_len == 0 || w_begin < iv.write_begin) iv.write_begin = w_begin;
              iv.write_len = std::max(iv.write_len, w_begin + w_len - iv.write_begin);
            }
            merged = true;
            break;
          }
          if (!merged) ivs.push_back({slot, len, w_begin, w_len});
          at += len;
        }
        for (size_t i = 0; i < ivs.size(); ++i) {
          const Interval& iv = ivs[i];
          StepUse use;
          use.object = kv[size_t(v)];
          use.slice = int(i);
          use.bytes = u(iv.len) * row;
          use.access = iv.write_len > 0 ? Access::read_write : Access::read;
          use.write_bytes = u(iv.write_len) * row;
          use.offset = u(iv.slot_begin) * row;
          use.write_offset = u(iv.write_begin) * row;
          st.uses.push_back(use);
        }
      } else {
        const int64_t seen = std::min<int64_t>(pos_end, kv_slots[size_t(v)]);
        const int64_t from = std::min(read_lo, seen);
        const int64_t written = std::max<int64_t>(0, std::min(pos_end, seen) - std::max(pos_begin, from));
        st.uses.push_back({kv[size_t(v)], 0, u(seen - from) * row, Access::read_write, u(written) * row, 0,
                           u(from) * row, u(std::max<int64_t>(0, pos_begin)) * row});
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
      st.workspace_ops = detail::visit_workspace_ops(sh, L.hidden, r, prefill);
      if (sh.loop_rank > 0) st.workspace_carry_bytes = 4 * u(r) * H * kF32;
      return st;
    };

    if (!prefill && req.speculation && L.drafter.present) {
      const DrafterShape& d = L.drafter;
      ResourceStep st;
      st.kind = StepKind::drafter_round;
      st.name = "drafter round";
      st.rows = d.block;
      for (size_t k = 0; k < d.parts.size(); ++k)
        st.uses.push_back({drafter_w[k], 0, d.parts[k].bytes, Access::read, 0, 0, 0, 0});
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

    {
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
    if (req.speculation && L.drafter.present && prefill) {
      const DrafterShape& d = L.drafter;
      const uint64_t d_row = 2ull * u(d.n_kv) * u(d.head_dim) * 2;
      for (int s = 0; s < S; ++s) {
        ResourceStep st;
        st.kind = StepKind::drafter_context;
        st.name = "drafter context" + (S > 1 ? " sub-batch " + std::to_string(s) : std::string()) + cn;
        st.chunk = c;
        st.slice = s;
        st.rows = rows[size_t(s)];
        for (size_t k = 0; k < d.parts.size(); ++k)
          if (d.parts[k].read_by_context)
            st.uses.push_back({drafter_w[k], 0, d.parts[k].bytes, Access::read, 0, 0, 0, 0});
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

}  // namespace flyx::test::legacy_inkling2
