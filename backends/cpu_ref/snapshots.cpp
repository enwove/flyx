// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Snapshots: a checkpoint in host memory.
// A header, then in doubles: per K/V state and layer the positions [begin, pos) of K and of V, per state the
// checkpoint's recurrent part (a gated delta net's state and convolution window; nothing for the others), the
// ring's vector before pos, and (when kSnapshotHasHead is set) the post-norm pre-head hidden vector at pos.
// The header names the layout (the state table), which loading checks.
#include <cstdint>
#include <string>

#include "backends/common/snapshot_format.h"
#include "backends/cpu_ref/api.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

namespace {

uint64_t layout_hash(const RefModel* m) {
  uint64_t h = backends::kFnv1aOffset;  // FNV-1a over the state table, eight bytes a field
  for (const auto& st : m->states) {
    for (int32_t v : {st.kind, st.layers, st.n_kv, st.head_dim, st.nk, st.nv, st.dk, st.dv, st.conv, st.width,
                      st.window, st.channels})
      backends::fnv1a64_mix(&h, uint64_t(uint32_t(v)));
    if (st.kind == FLYX_STATE_GDN && st.updates > 1)  // a gated delta product's: its window is wider
      backends::fnv1a64_mix(&h, uint64_t(uint32_t(st.updates)));
  }
  return h;
}

size_t recurrent_doubles(const flyx_state& st) {
  if (st.kind == FLYX_STATE_GDN) return size_t(st.nv) * st.dv * st.dk + size_t(st.conv - 1) * cdim_of(st);
  if (st.kind == FLYX_STATE_PLE) return size_t(st.conv - 1) * st.channels + st.width;
  if (st.kind == FLYX_STATE_SHORTCONV) return size_t(st.conv - 1) * size_t(st.channels);
  return 0;
}

uint64_t snapshot_size(const RefSeq* s, int begin, int pos, int flags) {
  size_t n = size_t(s->m->ring_width);
  for (const auto& st : s->m->states) {
    if (st.kind == FLYX_STATE_KV) n += 2 * size_t(st.layers) * size_t(pos - begin) * st.n_kv * st.head_dim;
    if (st.kind == FLYX_STATE_INDEXER) n += size_t(pos - begin) * (st.head_dim + 3);
    n += recurrent_doubles(st);
  }
  if (flags & kSnapshotHasHead) n += size_t(s->m->hidden);
  return sizeof(SnapshotHeader) + n * sizeof(double);
}

}  // namespace

int snapshot_bytes(flyx_seq* bs, int32_t c, int32_t begin, uint64_t* out) {
  RefSeq* s = as_s(bs);
  if (c < 0 || c >= FLYX_CHECKPOINTS || !s->ck[c].valid) return fail("no checkpoint in that slot");
  if (begin < 0 || begin > s->ck[c].pos) return fail("snapshot starts outside the checkpoint");
  const int flags = s->ck[c].has_head ? kSnapshotHasHead : 0;
  *out = snapshot_size(s, begin, s->ck[c].pos, flags);
  return 0;
}

int snapshot_save(flyx_seq* bs, int32_t c, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes) {
  RefSeq* s = as_s(bs);
  uint64_t need = 0;
  if (snapshot_bytes(bs, c, begin, &need) != 0) return -1;
  const Ckpt& ck = s->ck[c];
  if (bytes < need || !pieces_hold(dst, need))
    return fail("a snapshot of this checkpoint takes " + std::to_string(need) + " bytes");
  const int flags = ck.has_head ? kSnapshotHasHead : 0;
  const SnapshotHeader h{kSnapshotMagic, begin ? kDeltaVersion : kSnapshotVersion, layout_hash(s->m),
                         ck.pos, begin, need, ck.rope_delta, flags};
  HostCursor out{dst};
  out.put(&h, sizeof h);
  auto put = [&](const double* v, size_t n) { out.put(v, n * sizeof(double)); };
  const auto& states = s->m->states;
  for (size_t i = 0; i < states.size(); ++i)
    if (states[i].kind == FLYX_STATE_INDEXER) {
      const size_t width = size_t(states[i].head_dim) + 3;
      put(s->K[i][0].data() + begin * width, (ck.pos - begin) * width);
    } else if (states[i].kind == FLYX_STATE_KV)
      for (int l = 0; l < states[i].layers; ++l) {
        const size_t width = size_t(states[i].n_kv) * states[i].head_dim;
        put(s->K[i][size_t(l)].data() + begin * width, (ck.pos - begin) * width);
        put(s->V[i][size_t(l)].data() + begin * width, (ck.pos - begin) * width);
      }
  for (size_t i = 0; i < states.size(); ++i) {
    if (states[i].kind == FLYX_STATE_GDN) {
      put(ck.S[i].data(), ck.S[i].size());
      put(ck.conv[i].data(), ck.conv[i].size());
    } else if (states[i].kind == FLYX_STATE_SHORTCONV || states[i].kind == FLYX_STATE_PLE) {
      put(ck.sc[i].data(), ck.sc[i].size());
    }
  }
  const Vec zeros(size_t(s->m->ring_width), 0.0);
  put(ck.ring_h.empty() ? zeros.data() : ck.ring_h.data(), zeros.size());
  if (ck.has_head) put(ck.head_h.data(), size_t(s->m->hidden));
  return ck.pos;
}

int snapshot_load(flyx_seq* bs, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor) {
  RefSeq* s = as_s(bs);
  SnapshotHeader h{};
  std::string err;
  if (!backends::validate_snapshot_header(
          src, bytes, layout_hash(s->m), s->max_ctx, s->position,
          [&](int begin, int pos, int flags) { return snapshot_size(s, begin, pos, flags); }, &h, &err))
    return fail(err);
  HostCursor in{src, sizeof h};
  auto get = [&](double* v, size_t n) { in.get(v, n * sizeof(double)); };
  const auto& states = s->m->states;
  for (size_t i = 0; i < states.size(); ++i)
    if (states[i].kind == FLYX_STATE_INDEXER) {
      const size_t width = size_t(states[i].head_dim) + 3;
      get(s->K[i][0].data() + h.begin * width, (h.pos - h.begin) * width);
    } else if (states[i].kind == FLYX_STATE_KV)
      for (int l = 0; l < states[i].layers; ++l) {
        const size_t width = size_t(states[i].n_kv) * states[i].head_dim;
        get(s->K[i][size_t(l)].data() + h.begin * width, (h.pos - h.begin) * width);
        get(s->V[i][size_t(l)].data() + h.begin * width, (h.pos - h.begin) * width);
      }
  for (auto& sl : s->slot) sl.replay_valid = false;
  Slot& sl = s->slot[cur_slot(s)];
  for (size_t i = 0; i < states.size(); ++i) {
    if (states[i].kind == FLYX_STATE_GDN) {
      const size_t n = recurrent_doubles(states[i]);
      sl.S[i].resize(size_t(states[i].nv) * states[i].dv * states[i].dk);
      sl.conv[i].resize(n - sl.S[i].size());
      get(sl.S[i].data(), sl.S[i].size());
      get(sl.conv[i].data(), sl.conv[i].size());
    } else if (states[i].kind == FLYX_STATE_SHORTCONV || states[i].kind == FLYX_STATE_PLE) {
      sl.sc[i].resize(recurrent_doubles(states[i]));
      get(sl.sc[i].data(), sl.sc[i].size());
    }
  }
  // Straight to its place: a load a few pieces at a time (ABI 31) leaves what a skipped piece would set as it is.
  if (s->m->ring_width > 0 && h.pos > 0)
    get(s->hidden_at.data() + size_t(h.pos - 1) * s->m->ring_width, size_t(s->m->ring_width));
  if (h.flags & kSnapshotHasHead) {
    s->head_h.resize(size_t(s->m->hidden));
    get(s->head_h.data(), size_t(s->m->hidden));
    s->head_pos = h.pos > 0 ? h.pos : -1;
  } else {
    s->head_pos = -1;
  }
  s->position = h.pos;
  s->rope_delta = h.rope_delta;
  s->prev_pos3d_at = -1;
  s->anchor = anchor;
  s->stopped = false;
  s->ring.clear();
  s->ring_logprobs.clear();
  s->failed_launch.clear();
  return s->position;
}

}  // namespace flyx::backends::cpu_ref
