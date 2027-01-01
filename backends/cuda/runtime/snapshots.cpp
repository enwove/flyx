// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A sequence's state saved in host memory and loaded back: its size, its layout, its parts.
#include <algorithm>
#include <climits>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "backends/common/snapshot_format.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/kv_plane_fit.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"
#include "backends/cuda/runtime/runner_parts.h"
#include "backends/cuda/runtime/state_parts.h"
#include "backends/cuda/runtime/strata_snapshot.h"
#include "backends/cuda/runtime/window_ring.h"

namespace flyx::cuda {

// ---- snapshots: a checkpoint in host memory ---------------------------------------------------------
// A header, then per K/V cache of the state table and per stacked layer the positions [begin, pos) of k and v (and of
// their FP8 scales; of a cache kept as a ring of slots whose checkpoints copy it, KvBuf::swa_ring, the sink's
// positions and the window before pos, window_ring_keep, whatever `begin`), then per gated delta net the checkpoint's
// state and convolution window, then the hidden ring's row before pos, and (when kSnapshotHasHead is set) the
// post-norm pre-head hidden vector at pos.
// The header names the layout (the state table's dimensions and formats); loading checks it.

namespace {

using flyx::backends::HostCursor;
using flyx::backends::kDeltaVersion;
using flyx::backends::kSnapshotHasHead;
using flyx::backends::kSnapshotMagic;
using flyx::backends::kSnapshotVersion;
using flyx::backends::pieces_hold;
using flyx::backends::SnapshotHeader;

// Whether a snapshot carries the layer's strata copy: a copy the session holds with its cache (allocated with it), never
// a paged kv_draft (paged_draft_id >= 0).  A paged copy is bound (kq) only while the live plan keeps its object resident
// or host-read, and holds only what sync_paged_kv_pointers materialized from the exact K/V up to paged_draft_valid_pos:
// saving it would make a snapshot's size, layout hash and bytes depend on which plan is live and on the session's
// history, not on its state.  Its codes are a function of the exact K/V (write_strata_codes, bit-identical eager and
// lazy), so a snapshot holds the exact K/V alone and a load leaves the copy to be materialized again from its start.
bool saved_copy(const KvBuf& b) {
  return b.kq != nullptr && b.paged_draft_id < 0 && !b.rebuild_private_draft;
}

// The layout of a snapshot at `pos`: the caches' shapes and formats, and the rows exact attention computed
// (snapshot_exact_rows): a checkpoint taken under one switch loads only where another switch computed the same rows.
uint64_t layout_hash(const flyx_seq* s, int pos) {
  const flyx_bmodel* m = s->m;
  uint64_t h = flyx::backends::kFnv1aOffset;  // FNV-1a over the dimensions, eight bytes each
  auto mix = [&](uint64_t v) { flyx::backends::fnv1a64_mix(&h, v); };
  bool caches_closed = false;
  for_each_state_part(m, kLayoutOrder, [&](StatePart part, size_t i) {
    if (part != StatePart::kv && !std::exchange(caches_closed, true)) mix(~0ull);  // the caches' end
    switch (part) {
      case StatePart::kv: {
        const KvSpec& k = m->states.kv[i];
        mix(uint64_t(k.layers));
        mix(uint64_t(k.nkv));
        mix(uint64_t(k.hd));
        mix(uint64_t(k.fmt));
        const KvBuf& b = s->kv[i];
        if (k.window) mix(uint64_t(k.window) << 32 | 79);
        // A ring whose window and sink are saved by position: any ring of that window and sink loads it.
        if (b.swa_ring) {
          mix(uint64_t(ring_window(b, k)) << 32 | 80);
          mix(uint64_t(b.sink) << 32 | 81);
        } else if (b.ring) {
          mix(uint64_t(b.ring) << 32 | 75);  // a DFlash2 drafter's context ring: saved as its slots are
        }
        if (k.sparse) {
          // What host memory holds of the layer: exact rows, or a packed store's and its exact window.
          const int store = b.qsa_host() ? b.qsa.host_store : 0;
          mix(0x515350ull);
          mix(uint64_t(store));
          mix(uint64_t(store ? b.qsa.exact_window : 0));
        }
        if (s->kv_method == FLYX_KV_STRATA && (b.paged_draft_id >= 0 || b.rebuild_private_draft)) {
          mix(0x53545232ull);  // derived 2-bit codes, identical for the slot owner and private sessions
        }
        if (saved_copy(b)) {  // the strata copy, saved with the cache: its format too
          mix(uint64_t(b.bits));
          mix(uint64_t(strata_words(k.hd, b.bits)));
          mix(72);  // strata copy layout version
        }
        break;
      }
      case StatePart::gdn: {
        const GdnDims& g = m->states.gdn[i];
        mix(uint64_t(g.nv));
        mix(uint64_t(g.dv));
        mix(uint64_t(g.dk));
        mix(uint64_t(g.ck));
        mix(uint64_t(g.C()));
        if (g.ssm) mix(0x53534d32ull);  // Mamba-2's state and window
        if (g.updates > 1) mix(uint64_t(g.updates));  // a gated delta product's window: q | u keys | u values
        break;
      }
      case StatePart::sconv: {
        if (i == 0) mix(0x53434f4e56ull);  // ShortConvs present
        const ShortConvSpec& sc = m->states.sconv[i];
        mix(uint64_t(sc.conv));
        mix(uint64_t(sc.channels));
        break;
      }
      case StatePart::index: {
        const IndexBuf& ib = s->index_bufs[i];
        mix((uint64_t(ib.dim) << 32) | (uint64_t(ib.group) << 16) | (uint64_t(ib.prec) << 8) | 0x515342ull);
        break;
      }
      case StatePart::ring: mix(uint64_t(m->states.ring_width)); break;
      case StatePart::head: break;  // not in the layout: a snapshot's flags say whether it holds one
    }
  });
  mix(0x5357ull << 48 | uint64_t(snapshot_exact_rows(s->kv_method != FLYX_KV_STRATA, s->strata_from, pos)));
  return h;
}

// A range of a paged K/V plane or ShortConv window a snapshot copies, named by its object and its offset there (the
// binding's own layout: the K or V data plane, its FP8 scale plane at paged_*_scale_off, a ring's slots, a window's round
// slot), never by looking its address up.
struct PagedSpan {
  int tid = -1;
  size_t offset = 0;
  size_t bytes = 0;
};

// What a look at a snapshot's parts (SnapshotWalk::probe) finds before any byte moves.
struct SnapshotProbe {
  std::string unmapped;          // the first range of a paged object addressed directly without device pages behind it
  std::vector<PagedSpan> paged;  // the routed ranges, in walk order: their homes (save) or targets (load) checked next
  std::vector<PagedSpan> windows;  // the routed ShortConv round slots a load writes (their windows: paged_fill_host_window)
};

// The K/V cache's planes are its visit's (or its drafter's) ObjectTable objects bound as the sequence's own layout, at
// the object's live base (sync_paged_kv_pointers just ran): a snapshot routes their ranges by object
// (paged::paged_move), so a plane without device pages is read from, or restored into, the host copy the passes pull.
// Not routed (copied through their pointers, refused when unmapped): host_read planes, sparse staging (pageable),
// hosted QSA, split FP8 scales, a cache whose pointers are not the objects' bases.
bool kv_routed(const flyx_seq* s, const KvBuf& b, const KvSpec& k) {
  if (!s->m->paged || b.paged_k_id < 0 || b.paged_v_id < 0 || b.pageable || b.qsa_host() || b.paged_kv_host_read ||
      b.ks_host || b.vk)
    return false;
  const paged::ObjectTable& objs = s->m->paged->objects();
  uint8_t* kb = objs.current_device_base_ptr(b.paged_k_id);
  uint8_t* vb = objs.current_device_base_ptr(b.paged_v_id);
  if (static_cast<uint8_t*>(b.k) != kb || static_cast<uint8_t*>(b.v) != vb) return false;
  if (!k.scaled()) return true;
  return b.paged_k_scale_off > 0 && b.paged_v_scale_off > 0 &&
         reinterpret_cast<uint8_t*>(b.ks) == kb + b.paged_k_scale_off &&
         reinterpret_cast<uint8_t*>(b.vs) == vb + b.paged_v_scale_off;
}

bool sconv_routed(const flyx_seq* s, const ShortConvBuf& sc) {
  return s->m->paged && sc.paged && sc.paged_obj_id >= 0 &&
         reinterpret_cast<uint8_t*>(sc.win) == s->m->paged->objects().current_device_base_ptr(sc.paged_obj_id);
}

// One plane of a K/V cache: its k or its v, or the FP8 scales of either.
struct KvPlane {
  uint8_t* dev = nullptr;   // position p (a ring's: slot p) at dev + p * row
  size_t row = 0;           // bytes a position
  uint8_t* kept = nullptr;  // the checkpoint's copy of the rows a ring or a packed store's window keeps (a save's)
  uint8_t* host = nullptr;  // a hosted QSA cache's rows, host_row bytes each
  size_t host_row = 0;
  uint8_t* far = nullptr;  // the rows past the cache's device_positions in host memory, position `far_from` first
  int far_from = 0;
  PagedSpan home;  // where a routed cache (kv_routed) keeps it: its object, and the plane's start there
};

// The parts of a snapshot of the state at `pos`, one after another in the layout above.  One walk over them adds up
// their bytes, looks at them before any byte moves, or copies them between the host pieces and the device: a snapshot's
// size is what its copies take.  Saving reads checkpoint c's recurrent part; loading writes the current round slot's, as
// restore() does.
class SnapshotWalk {
 public:
  SnapshotWalk(flyx_seq* s, int c, int begin, int pos, int flags, bool save)
      : s_(s), c_(c), begin_(begin), pos_(pos), flags_(flags), save_(save) {}

  uint64_t bytes() {
    parts();
    return bytes_;
  }
  // Names the first device range the copies would address directly in a paged object without device pages behind it (a
  // copy through unmapped VA would fault the context), and lists the routed ranges, whose homes or targets the caller
  // checks.
  SnapshotProbe probe() {
    SnapshotProbe found;
    probe_ = &found;
    parts();
    return found;
  }
  void move(HostCursor* host) {
    host_ = host;
    parts();
  }

 private:
  // `bytes` at `dev`, or, routed (`span`'s object), where that object lives now.
  void copy(void* dev, size_t bytes, PagedSpan span = {}) {
    if (bytes == 0) return;
    bytes_ += bytes;
    span.bytes = bytes;
    if (probe_) {
      if (span.tid >= 0) probe_->paged.push_back(span);
      else if (probe_->unmapped.empty() && paged::paged_range_unmapped(s_->m, static_cast<const uint8_t*>(dev), bytes))
        probe_->unmapped = std::to_string(bytes) + " B at " + std::to_string(reinterpret_cast<uintptr_t>(dev));
    }
    if (!host_) return;
    host_->take(bytes, [&](uint8_t* h, uint64_t o, uint64_t len) {
      if (span.tid >= 0) return paged::paged_move(s_->m, span.tid, span.offset + o, h, len, save_, s_->st);
      uint8_t* d = static_cast<uint8_t*>(dev) + o;
      // cudaMemcpyDefault: the checkpoints' recurrent part is in host memory, the K/V on the device
      CK(cudaMemcpyAsync(save_ ? h : d, save_ ? d : h, len, cudaMemcpyDefault, s_->st));
    });
  }

  // `bytes` that the CPU moves: fn(piece, offset, length).  What the stream still writes of them or reads lands first.
  template <class Fn>
  void by_cpu(size_t bytes, Fn&& fn) {
    bytes_ += bytes;
    if (!host_ || bytes == 0) return;
    if (!std::exchange(synced_, true)) sync_stream(s_);
    host_->take(bytes, fn);
  }
  void copy_pageable(uint8_t* page, size_t bytes) {
    by_cpu(bytes, [&](uint8_t* h, uint64_t o, uint64_t len) {
      std::memcpy(save_ ? h : page + o, save_ ? page + o : h, len);
    });
  }

  // `n` rows of `p` from row `at` on.
  void copy_rows(const KvPlane& p, size_t at, int n) {
    if (n <= 0) return;
    PagedSpan span = p.home;
    span.offset += at * p.row;
    copy(p.dev + at * p.row, size_t(n) * p.row, span);
  }

  std::vector<KvPlane> planes(const KvBuf& b, const KvSpec& k) const {
    const auto at = [](auto* ptr) { return reinterpret_cast<uint8_t*>(ptr); };
    const auto kept = [&](auto& slots) { return save_ ? at(slots[c_]) : nullptr; };
    const size_t row = size_t(kv_storage::row_bytes(k.nkv, k.hd, k.fmt)), scales = size_t(k.nkv) * sizeof(float);
    const QsaCache& q = b.qsa;
    const bool packed = b.qsa_host() && q.packed_host(), routed = kv_routed(s_, b, k);
    const int from = b.pageable ? b.device_positions : 0;  // pageable pages begin there; hosted scales hold every row
    const auto home = [&](int tid, size_t off) { return routed ? PagedSpan{tid, off} : PagedSpan{}; };
    std::vector<KvPlane> out = {
        {at(b.k), row, kept(b.ckp_k), at(q.host_k), packed ? size_t(q.host_k_row) : row,
         b.pageable ? b.k_page : nullptr, from, home(b.paged_k_id, 0)},
        {at(b.v), row, kept(b.ckp_v), at(q.host_v), packed ? size_t(q.host_v_row) : row,
         b.pageable ? b.v_page : nullptr, from, home(b.paged_v_id, 0)}};
    if (k.scaled()) {
      out.push_back({at(b.ks), scales, kept(b.ckp_ks), at(q.host_ks), scales, at(b.pageable ? b.ks_page : b.ks_host),
                     from, home(b.paged_k_id, b.paged_k_scale_off)});
      out.push_back({at(b.vs), scales, kept(b.ckp_vs), at(q.host_vs), scales, at(b.pageable ? b.vs_page : b.vs_host),
                     from, home(b.paged_v_id, b.paged_v_scale_off)});
    }
    return out;
  }

  void kv_part(const KvBuf& b, const KvSpec& k) {
    const std::vector<KvPlane> all = planes(b, k);
    // A DFlash2 drafter's context ring (no checkpoint's slot holds it) as its slots are: position p in slot p % ring,
    // the last ring positions there.
    const int first = b.ring ? 0 : begin_, end = b.ring ? std::min(pos_, b.ring) : pos_;
    if (b.qsa_host()) return hosted_rows(b, all, first, end);
    if (b.swa_ring) {
      ring_rows(b, k, all);
    } else {
      for (int l = 0; l < k.layers; ++l)
        for (const KvPlane& p : all) {
          const int split = p.far ? std::clamp(b.device_positions, first, end) : end;
          copy_rows(p, size_t(l) * size_t(b.ring ? b.ring : s_->cap) + size_t(first), split - first);
          if (split == end) continue;
          uint8_t* const far = p.far + size_t(split - p.far_from) * p.row;
          if (b.pageable) copy_pageable(far, size_t(end - split) * p.row);
          else copy(far, size_t(end - split) * p.row);
        }
    }
    if (saved_copy(b)) strata_copy(b, k);
  }

  // A hosted QSA cache, in a cache's layout (qsa_settle before a save; qsa_resync after a load).  A packed store: the
  // sink's rows on the device, the rows past it as they are packed, then the exact window before `end`.
  void hosted_rows(const KvBuf& b, const std::vector<KvPlane>& all, int first, int end) {
    const QsaCache& q = b.qsa;
    const bool packed = q.packed_host();
    const int from = packed ? std::max(first, q.sink) : first;
    if (packed)
      for (const KvPlane& p : all) copy_rows(p, size_t(first), std::min(end, q.sink) - first);
    if (end > from)
      for (const KvPlane& p : all) copy_pageable(p.host + size_t(from) * p.host_row, size_t(end - from) * p.host_row);
    if (!packed) return;
    const int window = std::max(q.sink, end - q.exact_window);
    if (end <= window) return;
    for (const KvPlane& p : all) {
      if (save_) copy(p.kept, size_t(end - window) * p.row);
      // Loaded to the window's cells: the device ring past the slots (b.ref()'s cells, as the checkpoint's own move
      // walks them), one plane's whole window at a time, run by run.
      else paged::for_each_cell_run(b.ref(), window, end, [&](int, int cell, int n) { copy_rows(p, size_t(cell), n); });
    }
  }

  // A ring's sink and the window before pos, by position (window_ring_keep): saved from the checkpoint's copy, which
  // holds them in that order, or from the ring where they are still to copy (late_*); loaded to the slots this session's
  // ring keeps those positions in.
  void ring_rows(const KvBuf& b, const KvSpec& k, const std::vector<KvPlane>& all) {
    const WindowKeep keep = window_ring_keep(pos_, b.sink, ring_window(b, k));
    const bool from_kept = save_ && !(copied_late(b) && s_->ckp_late[c_].on);
    const RingRuns runs = window_ring_runs(keep.lo, keep.n, b.ring, b.sink);
    for (const KvPlane& p : all) {
      if (from_kept) {
        copy(p.kept, size_t(keep.rows()) * p.row);
        continue;
      }
      copy_rows(p, 0, keep.sink_n);
      for (int j = 0; j < 2; ++j) copy_rows(p, size_t(runs.slot[j]), runs.n[j]);
    }
  }

  // One layer's strata copy: its codes 16 positions at a time (StrataLayout), its grids position by position.  A
  // partially filled tile in the parent is overwritten with the completed tile from the child.
  void strata_copy(const KvBuf& b, const KvSpec& k) {
    const int tile = begin_ / 16 * 16, words = strata_words(k.hd, b.bits);
    const size_t at = size_t(tile) * k.nkv * b.words;
    const size_t codes = size_t(strata_span(pos_) - tile) * k.nkv * words * sizeof(uint32_t);
    if (b.words != words) {  // a permanently hosted 256d three-bit copy, saved and loaded in canonical form
      by_cpu(codes, [&](uint8_t* h, uint64_t o, uint64_t len) {
        strata_snapshot_span<true>(b.kq + at, h, o, len, save_);
      });
      by_cpu(codes, [&](uint8_t* h, uint64_t o, uint64_t len) {
        strata_snapshot_span<false>(b.vq + at, h, o, len, save_);
      });
    } else {
      copy(b.kq + at, codes);
      copy(b.vq + at, codes);
    }
    const size_t grids = size_t(pos_ - begin_) * k.nkv * sizeof(__half2);
    copy(b.kqs + size_t(begin_) * k.nkv, grids);
    copy(b.vqs + size_t(begin_) * k.nkv, grids);
  }

  // The groups [begin, pos) fills, then the raw rows of the group it leaves open.
  void index_part(const IndexBuf& ib) {
    const int lo = begin_ / ib.group, hi = pos_ / ib.group;
    if (hi > lo) {
      const size_t group = ib.group_bytes();
      copy(static_cast<uint8_t*>(ib.groups) + size_t(lo) * group, size_t(hi - lo) * group);
      if (ib.prec == kIndexFp8) copy(ib.group_scales + size_t(lo), size_t(hi - lo) * sizeof(float));
    }
    const size_t row = size_t(ib.dim + 3);
    const int open = (hi * ib.group) % ib.raw_ring;
    copy(save_ ? ib.ckp_tail[c_] : ib.raw + size_t(open) * row, size_t(pos_ % ib.group) * row * sizeof(float));
  }

  void sconv_part(const ShortConvBuf& sc) {
    const size_t bytes = sc.w_stride * sizeof(float);
    if (save_ || !sconv_routed(s_, sc)) return copy(save_ ? sc.ckp_win[c_] : sc.win + slot_ * sc.w_stride, bytes);
    const PagedSpan window{sc.paged_obj_id, size_t(slot_) * bytes, bytes};  // its object's current round slot
    copy(sc.win + slot_ * sc.w_stride, bytes, window);
    if (probe_) probe_->windows.push_back(window);
  }

  // The hidden ring's row before pos; zeros where there is none.
  void hidden_row() {
    const size_t width = size_t(s_->m->states.ring_width);
    const size_t bytes = width * sizeof(float);
    if (pos_ > 0) return copy(save_ ? s_->ring_ckp[c_] : s_->ring + size_t((pos_ - 1) % kHring) * width, bytes);
    by_cpu(bytes, [&](uint8_t* h, uint64_t, uint64_t len) {
      if (save_) std::memset(h, 0, len);
    });
  }

  void parts() {
    for_each_state_part(s_->m, kSnapshotOrder, [&](StatePart part, size_t i) {
      switch (part) {
        case StatePart::index: index_part(s_->index_bufs[i]); break;
        case StatePart::kv: kv_part(s_->kv[i], s_->m->states.kv[i]); break;
        case StatePart::gdn: {
          const GdnBuf& g = s_->gdn[i];
          copy(save_ ? g.ckp_S[c_] : g.S + slot_ * g.s_stride, g.s_stride * sizeof(float));
          copy(save_ ? g.ckp_win[c_] : g.win + slot_ * g.w_stride, g.w_stride * sizeof(float));
          break;
        }
        case StatePart::sconv: sconv_part(s_->sconv[i]); break;
        case StatePart::ring: hidden_row(); break;
        case StatePart::head:
          if (flags_ & kSnapshotHasHead)
            copy(save_ ? s_->head_ckp[c_] : s_->head_h, size_t(s_->m->hidden) * sizeof(float));
          break;
      }
    });
  }

  flyx_seq* const s_;
  const int c_, begin_, pos_, flags_;
  const bool save_;
  const int slot_ = flyx_round_slot(s_->round);
  uint64_t bytes_ = 0;
  SnapshotProbe* probe_ = nullptr;
  HostCursor* host_ = nullptr;
  bool synced_ = false;  // the stream's copies so far have landed (by_cpu)
};

// The bytes of a snapshot of [begin, pos), the same saved or loaded.
uint64_t snapshot_size(flyx_seq* s, int begin, int pos, int flags) {
  return sizeof(SnapshotHeader) + SnapshotWalk(s, -1, begin, pos, flags, /*save=*/false).bytes();
}

// snapshot_bytes with residency_mu shared already held: snapshot_save takes that one lock for its size call and
// its copy, never a recursive second lock on the same shared_mutex.
int snapshot_bytes_locked(flyx_seq* s, int32_t c, int32_t begin, uint64_t* out) {
  if (c < 0 || c >= FLYX_CHECKPOINTS || !s->ckp[c].valid) return fail("no checkpoint in that slot");
  if (begin < 0 || begin > s->ckp[c].pos) return fail("snapshot starts outside the checkpoint");
  // A DFlash2 drafter's context ring is saved as its slots are now: the checkpoint's window must still be there.
  if (!s->dring.kept(c)) return fail("snapshot: the drafter's window of that checkpoint is no longer in its ring");
  if (s->m->paged && s->m->paged->has_plan() && !s->m->paged->executor().in_pass()) {
    // An OWNER's planes the live plan lays out otherwise throw (bind_kv.cpp require_own_planes): the C ABI's error.
    if (const int rc = guarded([&] { return paged::sync_paged_kv_pointers(s->m, s), 0; })) return rc;
  }
  const int flags = s->ckp[c].has_head ? kSnapshotHasHead : 0;
  *out = snapshot_size(s, begin, s->ckp[c].pos, flags);
  return 0;
}

}  // namespace

int snapshot_bytes(flyx_seq* s, int32_t c, int32_t begin, uint64_t* out) {
  if (!s) return no_sequence("snapshot_bytes");
  std::shared_lock residency(s->m->residency_mu);  // as rewind: sync_paged_kv_pointers reads the paged bindings
  return snapshot_bytes_locked(s, c, begin, out);
}

int snapshot_save(flyx_seq* s, int32_t c, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes) {
  if (!s) return no_sequence("snapshot_bytes");
  // One shared lock for the size call (the unlocked inner, snapshot_bytes_locked) and the copy below:
  // sync_paged_kv_pointers, materialize_strata and SnapshotWalk read the bindings, and the guarded body ends
  // in sync_stream, so nothing this call queued still reads them once the lock goes.
  std::shared_lock residency(s->m->residency_mu);
  uint64_t need = 0;
  if (const int rc = snapshot_bytes_locked(s, c, begin, &need)) return rc;
  const int pos = s->ckp[c].pos;
  if (bytes < need || !pieces_hold(dst, need))
    return fail("a snapshot of this checkpoint takes " + std::to_string(need) + " bytes");
  return guarded([&] {
    check_idle(s);
    // A paged kv_draft is not saved (saved_copy): nothing to materialize for the snapshot, whichever plan is live.
    if (s->m->paged && s->m->paged->has_plan() && !s->m->paged->executor().in_pass())
      paged::sync_paged_kv_pointers(s->m, s);
    const int flags = s->ckp[c].has_head ? kSnapshotHasHead : 0;
    const SnapshotHeader h{kSnapshotMagic, begin ? kDeltaVersion : kSnapshotVersion, layout_hash(s, pos), pos, begin, need,
                           s->ckp[c].rope_delta, flags};
    HostCursor host{dst};
    host.put(&h, sizeof h);
    s->copy_home(false);  // the copy saved from its host home
    s->qsa_settle(s->position);  // QSA layers' K/V saved from host memory
    // Before any byte moves: the pointers the copies read directly, none in a paged object without device pages (a copy
    // through unmapped VA would fault the context); and every routed plane range read from where it lives now, its device
    // pages or the host copy the passes committed (an OWNER session before its own plan is published, a plan keeping
    // the planes off the device), never a range with neither.
    const SnapshotProbe probe = SnapshotWalk(s, c, begin, pos, flags, /*save=*/true).probe();
    if (!probe.unmapped.empty())
      return sync_stream(s), fail("snapshot_save: the sequence's paged K/V or ShortConv bytes (" + probe.unmapped +
                  ") have no device pages under the published plan; save after a plan that maps them is published");
    for (const PagedSpan& p : probe.paged)
      if (paged::paged_range_home(s->m, p.tid, p.offset, p.bytes) == paged::PagedHome::none)
        return sync_stream(s), fail("snapshot_save: paged object '" + s->m->paged->objects().get(p.tid).name +
                                    "' range [" + std::to_string(p.offset) + ", " + std::to_string(p.offset + p.bytes) +
                                    ") has neither device pages nor a committed host copy; nothing was saved");
    SnapshotWalk(s, c, begin, pos, flags, /*save=*/true).move(&host);
    sync_stream(s);
    return pos;
  });
}

int snapshot_load(flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor) {
  if (!s) return no_sequence("snapshot_load");
  s->ple_prefetch.end_prefill();
  std::shared_lock residency(s->m->residency_mu);  // as rewind
  if (s->m->paged && s->m->paged->has_plan() && !s->m->paged->executor().in_pass()) {
    // An OWNER's planes the live plan lays out otherwise throw (bind_kv.cpp require_own_planes): the C ABI's error.
    if (const int rc = guarded([&] { return paged::sync_paged_kv_pointers(s->m, s), 0; })) return rc;
  }
  SnapshotHeader h{};
  std::string err;
  // The layout depends on the snapshot's position (the rows exact attention computed): its header says which.
  int pos = 0;
  if (bytes >= sizeof h && flyx::backends::pieces_hold(src, bytes)) {
    HostCursor{src}.get(&h, sizeof h);
    if (h.pos < 0 || h.pos > s->max_ctx) return fail("a snapshot that does not fit this sequence");
    pos = h.pos;
  }
  if (!flyx::backends::validate_snapshot_header(
          src, bytes, layout_hash(s, pos), s->max_ctx, s->position,
          [&](int begin, int pos, int flags) { return snapshot_size(s, begin, pos, flags); }, &h, &err))
    return fail(err);
  return guarded([&] {
    check_idle(s, h.begin == 0);
    late_flush(s);
    sync_stream(s);
    const int prev_pos = s->position;
    if (h.pos > 0 && s->m->paged && s->m->paged->has_plan() && s->m->paged->plan_phase() == 1u) {
      paged::ensure_active_paged_kv(s->m, s, h.pos, s->st, /*lock_prefill=*/true);
    }
    {
      // Before any state or byte changes: every range the load writes through a pointer has device pages (a paged
      // object's range without them, not routed below, refuses the load and leaves the sequence as it was).
      const SnapshotProbe probe = SnapshotWalk(s, -1, h.begin, h.pos, h.flags, /*save=*/false).probe();
      if (!probe.unmapped.empty())
        return fail("snapshot_load: the sequence's paged K/V or ShortConv bytes (" + probe.unmapped +
                    ") have no device pages under the published plan; load after a plan that maps them is published");
      // Routed planes (kv_routed, sconv_routed) are written where they live now (paged::paged_load_targets): their device
      // pages, and the host copy the next pass pulls or a publish replays.  A delta keeps [0, begin): each routed plane
      // must hold it somewhere, else the load would leave a sequence missing its prefix.
      if (h.begin > 0) {
        for (size_t i = 0; i < s->kv.size(); ++i) {
          const KvBuf& b = s->kv[i];
          const KvSpec& k = s->m->states.kv[i];
          if (b.ring || !kv_routed(s, b, k)) continue;
          const size_t scale_row = k.scaled() ? size_t(k.nkv) * sizeof(float) : 0;
          std::vector<std::pair<size_t, size_t>> prefix;  // each stacked cache's, then the scales'
          for (const auto& [tid, scale_off] : {std::pair{b.paged_k_id, b.paged_k_scale_off},
                                               std::pair{b.paged_v_id, b.paged_v_scale_off}}) {
            paged::kv_plane_spans(b.layers, b.layer_bytes(), size_t(h.begin), b.row, scale_off, scale_row, prefix,
                                  b.scale_layer_bytes());
            for (const auto& [offset, bytes] : prefix)
              if (paged::paged_range_home(s->m, tid, offset, bytes) == paged::PagedHome::none)
                return fail("snapshot_load: a delta from " + std::to_string(h.begin) + " keeps paged object '" +
                            s->m->paged->objects().get(tid).name + "' range [" + std::to_string(offset) + ", " +
                            std::to_string(offset + bytes) +
                            "), which has neither device pages nor a committed host copy; load a whole snapshot");
          }
        }
      }
      // The host pages the routed writes need, before any of them: a refusal for want of host memory leaves every byte
      // and every valid range as it was (backing the table's pools give the object, as a streamed pass's write-back).
      const paged::ObjectTable* objs = s->m->paged ? &s->m->paged->objects() : nullptr;
      std::vector<std::pair<int, size_t>> fill;  // windows' objects and bytes
      try {
        for (const PagedSpan& p : probe.paged) {
          const bool mapped = objs->device_range_resident_or_bound(p.tid, p.offset, p.bytes);
          if (paged::paged_load_targets(mapped, objs->get(p.tid).has_host_copy()).host)
            paged::paged_ensure_host(s->m, p.tid, p.offset, p.bytes);
        }
        for (const PagedSpan& w : probe.windows) {
          // A window whose round slot is unmapped (as copy_checkpoint_state's restore): the next pass pulls it whole, so
          // the slots the load does not write become the zero state.
          if (objs->device_range_resident_or_bound(w.tid, w.offset, w.bytes)) continue;
          const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * w.bytes;
          paged::paged_ensure_host(s->m, w.tid, 0, win_bytes);
          fill.push_back({w.tid, win_bytes});
        }
      } catch (const std::exception& e) {
        return fail(std::string("snapshot_load: no host pages for the paged K/V or ShortConv bytes the load restores "
                                "without device pages (") + e.what() + "); nothing was loaded");
      }
      for (const auto& [tid, win_bytes] : fill) paged::paged_fill_host_window(s->m, tid, 0, win_bytes);
    }
    s->failed_launch.clear();
    // A whole snapshot replaces the history the session held, as a restart does (reset_state): its graphs from before
    // are captured again.  A delta (h.begin > 0) goes on from the history it holds.
    if (h.begin == 0 && (s->position > 0 || s->kept_state)) ++s->restart_gen;
    s->kept_state = true;  // the load writes the slots before set_params settles the position
    HostCursor host{src, sizeof h};
    s->copy_home(false);  // the copy loaded to its host home, every position changed
    s->dring.replacing();  // a ring's every slot
    if (!s->qsa_layers.empty()) {  // QSA layers' K/V loaded to host memory: what it holds before begin final first
      s->qsa_resync(s->position, h.begin, INT_MAX);
      sync_stream(s);
    }
    if (h.pos > 0) ensure_seq_demand_buffers(s, h.pos, s->st);
    SnapshotWalk(s, -1, h.begin, h.pos, h.flags, /*save=*/false).move(&host);
    s->qsa_resync(h.begin, h.pos, h.begin);
    s->reload_page_ring(h.pos);
    s->copy_written(h.begin);
    for (auto& mt : s->meta) mt = {};
    s->rope_delta = h.rope_delta;
    s->prev_pos3d_at = -1;
    s->head_pos = (h.flags & kSnapshotHasHead) && h.pos > 0 ? h.pos : -1;
    s->ring_hi = s->ring_from = h.pos;  // as restore: the rings hold the snapshot's window and sink
    set_params(s, h.pos, anchor, s->round);
    context_whole(s);
    // A paged copy is never in a snapshot (saved_copy): what it held from the snapshot's start on no longer follows the
    // K/V just loaded, so the next round materializes it again from there (sync_paged_kv_pointers).
    for (size_t i = 0; i < s->kv.size(); ++i) {
      auto& kb = s->kv[i];
      if (kb.paged_draft_id >= 0) kb.paged_draft_valid_pos = std::min(kb.paged_draft_valid_pos, h.begin);
      if (kb.rebuild_private_draft && h.begin < h.pos) {
        // No paged binding will refresh this copy before the next round.
        const auto& k = s->m->states.kv[i];
        materialize_strata_from_kv(kb.ref(), k.nkv, k.hd, h.begin, h.pos, s->st);
      }
    }
    s->dring.loaded(h.pos);
    sync_stream(s);  // the bytes are the caller's
    if (h.begin == 0) {
      if (would_shrink_seq_demand_buffers(s, h.pos)) {
        shrink_seq_demand_buffers(s, h.pos);
      }
      if ((h.pos == 0 || prev_pos - h.pos >= 4096) && s->m->paged && s->m->paged->has_plan() &&
          !s->m->paged->executor().in_pass()) {
        std::lock_guard plock(const_cast<flyx_bmodel*>(s->m)->prefill_mu);
        paged::trim_paged_kv_tail(s->m, s, h.pos);
      }
    }
    if (s->ple_failed.exchange(false) || std::exchange(s->unread_dropped, false)) {
      for (auto& ck : s->ckp) ck.valid = false;
    }
    return s->position;
  });
}

}  // namespace flyx::cuda
