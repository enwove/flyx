// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A session's state, in the order its memory is taken: the indexers' keys, the K/V caches (kv_cache_alloc.h) with
// their spill (kv_spill_buffers.h), the recurrent layers' states, the hidden ring and a checkpoint's size.
#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/demand_slots.h"
#include "backends/cuda/runtime/kv_cache_alloc.h"
#include "backends/cuda/runtime/kv_cache_rules.h"
#include "backends/cuda/runtime/kv_spill_buffers.h"
#include "backends/cuda/runtime/kv_tier_plan.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "core/interfaces/op_sizing.h"

#include <algorithm>
#include <cstring>
#include <variant>
#include <vector>

namespace flyx::cuda {

namespace {

// An indexer's keys (QSA's or DSA's), a group's each, and the raw rows of the groups not yet complete.
void alloc_index(const flyx_bmodel* m, flyx_seq* s, const IndexSpec& spec) {
  IndexBuf b;
  b.dim = spec.dim;
  b.group = std::max(1, spec.group);
  b.prec = spec.prec >= 0 ? spec.prec : m->opt.kernels.index_prec;  // a DSA indexer's keys at their bits
  b.max_groups = s->cap / b.group + 1;
  // The raw ring: the rows of the rounds a rewind reaches back across, a pass's rows, and the incomplete group
  // before them (rewind_floor: no rewind past what it holds).
  const int round_rows = std::max(m->wide_rows, FLYX_MAX_ROWS);
  const int need = FLYX_ROUND_SLOTS * round_rows + std::max(s->rows_cap, round_rows) + 2 * b.group;
  b.raw_ring = (need + b.group - 1) / b.group * b.group;
  // A snapshot must still be able to read the start of its incomplete group after a temporary pass ends.
  if (b.group > 1) s->ring_snap_cap = std::min(s->ring_snap_cap, b.raw_ring - (b.group - 1));
  const auto groups = [&](size_t stride, const char* name) {
    return alloc_demand(
        m, s, {.stride = stride, .slots = b.max_groups, .group = b.group, .pad = 1, .zero = true, .name = name});
  };
  const size_t key = b.prec == kIndexFp8 ? 1 : b.prec == kIndexFp16 ? sizeof(kv16) : sizeof(float);
  b.groups = groups(size_t(b.dim) * key, "qsa index groups");
  if (b.prec == kIndexFp8) b.group_scales = static_cast<float*>(groups(sizeof(float), "qsa index scales"));
  b.raw = s->alloc<float>(size_t(b.raw_ring) * (b.dim + 3));
  s->index_bufs.push_back(b);
}

// What a round's selection of groups takes (a prompt pass's is in its workspace: RowBufs::index_selected).
void alloc_index_selection(const flyx_bmodel* m, flyx_seq* s) {
  if (!m->need.index_group) return;
  const int stride = s->cap / m->need.index_group + 1;
  s->index_tile = qsa_static_score_tile(stride);
  s->index_scores_bytes =  // tile x stride floats (op_sizing.h)
      size_t(ws_sizing::index_score_floats(s->index_tile, s->cap, m->need.index_group)) * sizeof(float);
  s->index_selected_cap = m->wide_rows;
  s->index_selected = s->alloc<int>(size_t(s->index_selected_cap) * m->need.index_keep);
  if (stride > kQsaSelectSplitMin)
    s->index_select_scratch_bytes = qsa_select_scratch_bytes(FLYX_MAX_ROWS, m->need.index_keep);
}

// A table on the device, written on the session's stream after alloc's zeroing there (a non-blocking stream: a plain
// copy could land first).
template <class T>
void write_table(const flyx_seq* s, T* dev, const std::vector<T>& host) {
  CK(cudaMemcpyAsync(dev, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, s->st));
  CK(cudaStreamSynchronize(s->st));
}

// Whether one table of layers serves the commit (layers.cpp: commit): every gated delta net has the first's dims,
// strides and rows, and the lanes kernels' alignment.
bool gdn_alike(const flyx_seq* s) {
  return !s->gdn.empty() && std::all_of(s->gdn.begin(), s->gdn.end(), [&](const GdnBuf& g) {
    const GdnBuf& f = s->gdn[0];
    return g.s_stride == f.s_stride && g.w_stride == f.w_stride && g.replay.slot_stride == f.replay.slot_stride &&
           g.replay.rows_cap == f.replay.rows_cap && std::memcmp(&g.replay.d, &f.replay.d, sizeof(GdnDims)) == 0 &&
           g.s_stride % 4 == 0 && (s->dry || reinterpret_cast<uintptr_t>(g.S) % 16 == 0);
  });
}

// The gated delta nets' states, a round slot each, and their rounds' replay.  Checkpoints' copies are allocated as
// they are taken (checkpoint_slot_bytes).
void alloc_gdn(const flyx_bmodel* m, flyx_seq* s, int replay_rows) {
  size_t qn_floats = 0;
  for (const GdnDims& d : m->states.gdn) qn_floats = std::max(qn_floats, size_t(replay_rows) * d.nk * d.dk);
  if (qn_floats) s->gdn_qn = s->alloc<float>(qn_floats);
  for (const GdnDims& d : m->states.gdn) {
    GdnBuf b;
    b.s_stride = size_t(d.nv) * d.dv * d.dk;
    b.w_stride = size_t(d.ck - 1) * d.C();
    b.S = s->alloc<float>(FLYX_ROUND_SLOTS * b.s_stride);
    b.win = s->alloc<float>(FLYX_ROUND_SLOTS * b.w_stride);
    b.replay = GdnBufs::round(replay_rows, d);
    b.replay.base = s->alloc<float>(kGdnReplaySlots * b.replay.slot_stride);
    b.replay.qn = s->gdn_qn;
    s->gdn.push_back(b);
  }
  if (!gdn_alike(s)) return;
  s->gdn_layers = s->alloc<GdnLayer>(s->gdn.size());
  if (s->dry) return;
  std::vector<GdnLayer> host;
  for (const GdnBuf& g : s->gdn) host.push_back({g.S, g.win, g.replay.base});
  write_table(s, s->gdn_layers, host);
}

// The visit of each ShortConv: visit indices follow the target attention blocks in block order, as the manifest's
// visits do.
std::vector<int> short_conv_visits(const flyx_bmodel* m) {
  std::vector<int> visits(m->states.sconv.size(), -1);
  int next = 0;
  for (const Block& blk : m->blocks) {
    const auto* r = std::get_if<RelAttnBlock>(&blk);
    if (r && r->sconv >= 0 && size_t(r->sconv) < visits.size()) visits[size_t(r->sconv)] = next++;
  }
  return visits;
}

// The ShortConvs' windows and their rounds' replay.  Class 2 (paged recurrent state): a visit's window is its
// recurrent_state object's VA (bind_kv.h); the replay inputs stay the sequence's own (decode-only scratch).
void alloc_short_convs(const flyx_bmodel* m, flyx_seq* s, int replay_rows) {
  if (m->states.sconv.empty()) return;
  const std::vector<int> visits = short_conv_visits(m);
  for (size_t i = 0; i < m->states.sconv.size(); ++i) {
    const ShortConvSpec& spec = m->states.sconv[i];
    ShortConvBuf b;
    b.conv = spec.conv;
    b.channels = spec.channels;
    b.w_stride = size_t(spec.conv - 1) * size_t(spec.channels);
    b.r_stride = (size_t(replay_rows) * size_t(spec.channels) + 3) / 4 * 4;
    const size_t floats = size_t(FLYX_ROUND_SLOTS) * b.w_stride, bytes = floats * sizeof(float);
    int object = -1;
    uint8_t* paged_window =
        s->allow_paged_kv ? paged::paged_recurrent_win(m, visits[i], bytes, &object, s->session_id) : nullptr;
    if (paged_window) {
      b.win = reinterpret_cast<float*>(paged_window);
      b.paged = true;
      b.paged_visit = visits[i];
      b.paged_obj_id = object;
      if (s->dry) s->dry_bytes = size_add(s->dry_bytes, checkpoint_align(bytes));
    } else {
      b.win = s->alloc<float>(floats);
    }
    b.replay = s->alloc<float>(kGdnReplaySlots * b.r_stride);
    s->sconv.push_back(b);
  }
  s->sconv_alike = std::all_of(s->sconv.begin(), s->sconv.end(), [&](const ShortConvBuf& b) {
    const ShortConvBuf& f = s->sconv[0];
    return b.conv == f.conv && b.channels == f.channels && b.w_stride == f.w_stride && b.r_stride == f.r_stride;
  });
  s->sconv_layers = s->alloc<ShortConvLayer>(s->sconv.size());
  if (s->dry) return;
  std::vector<ShortConvLayer> host;
  s->sconv_layers_wins.clear();
  for (const ShortConvBuf& b : s->sconv) {
    host.push_back({b.win, b.replay});
    s->sconv_layers_wins.push_back(b.win);
  }
  write_table(s, s->sconv_layers, host);
}

}  // namespace

void alloc_state(const flyx_bmodel* m, flyx_seq* s) {
  const KvTierPlan plan = plan_kv_tiers(m, s);
  // The PLE rows off the device: the session's staging (host and device, counted by the dry build like the rest).
  s->ple_prefetch.allocate(s, m, &s->ple_failed);
  s->ring_snap_cap = std::max(s->pass_cap, m->prefill_launch_rows);
  for (const IndexSpec& spec : m->states.index) alloc_index(m, s, spec);
  alloc_index_selection(m, s);
  alloc_kv_caches(m, s, plan);
  alloc_spill_buffers(m, s, plan);
  reserve_worst_spill(m, s, plan);
  // Right-size GDN and ShortConv round replay buffers to the widest lowered round plan (guarded by prefill_mu, held
  // by build_seq), falling back to m->wide_rows before any round plan is lowered.  At least 1 row is always kept
  // because k_gdn_round, unfused gdn_conv/prep/recur, and rewind() unconditionally index slot_base(replay) for 0..R-1.
  const int replay_rows =
      m->round_plan_rows.empty() ? m->wide_rows : std::clamp(*m->round_plan_rows.rbegin(), 1, m->wide_rows);
  alloc_gdn(m, s, replay_rows);
  alloc_short_convs(m, s, replay_rows);
  if (const int width = m->states.ring_width) {
    s->ring = s->alloc<float>(size_t(kHring) * width);
    s->ring_snap = s->alloc<float>(size_t(width));
  }
  // One count of a checkpoint's bytes for the pinned budget's split, the dry sizing and the checkpoints.
  s->ckp_slot_bytes = checkpoint_slot_bytes(m, s);
  if (s->dry) s->dry_host_bytes = size_add(s->dry_host_bytes, size_mul(FLYX_CHECKPOINTS, s->ckp_slot_bytes));
}

}  // namespace flyx::cuda
