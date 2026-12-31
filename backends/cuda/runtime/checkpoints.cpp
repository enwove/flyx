// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A sequence's checkpoints (their page-locked blocks, the copies made at once and late) and its rollback to one or to a
// position it still holds.
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"
#include "backends/cuda/runtime/runner_parts.h"
#include "backends/cuda/runtime/state_parts.h"
#include "backends/cuda/runtime/window_ring.h"

namespace flyx::cuda {

bool copied_late(const KvBuf& kb) { return kb.swa_ring && !kb.lags; }

namespace {

// A checkpoint slot's page-locked blocks (flyx_seq::ckp_blocks): the first for what checkpoint() copies at once, then
// one for the keys and one for the values of each ring it copies late, in the state table's order.  So the driver locks
// the rings' memory a few megabytes at a time (late_ahead).
constexpr size_t kBlockNow = 0;

}  // namespace

size_t checkpoint_blocks(const flyx_seq* s) {
  return 1 + 2 * size_t(std::count_if(s->kv.begin(), s->kv.end(), copied_late));
}

size_t checkpoint_blocks_laid(const flyx_seq* s, int c) {
  return size_t(std::count_if(s->ckp_blocks[c].begin(), s->ckp_blocks[c].end(),
                              [](const flyx_seq::CkpBlock& b) { return b.positions >= 0; }));
}

namespace {

// visit(block, at, bytes, zeroed) for every buffer of checkpoint slot c, for checkpoints at up to `positions`
// positions: the block it is in, its pointer in the state's buffers, its bytes, and whether it starts zeroed.
template <class Visit>
void checkpoint_buffers(flyx_seq* s, int c, int positions, Visit&& visit) {
  size_t late = kBlockNow + 1;
  for_each_state_part(s->m, kCheckpointOrder, [&](StatePart part, size_t i) {
    switch (part) {
      case StatePart::gdn: {
        GdnBuf& g = s->gdn[i];
        visit(kBlockNow, g.ckp_S[c], size_mul(g.s_stride, sizeof(float)), false);
        visit(kBlockNow, g.ckp_win[c], size_mul(g.w_stride, sizeof(float)), false);
        break;
      }
      case StatePart::sconv:
        visit(kBlockNow, s->sconv[i].ckp_win[c], size_mul(s->sconv[i].w_stride, sizeof(float)), false);
        break;
      case StatePart::index: {
        IndexBuf& ib = s->index_bufs[i];
        visit(kBlockNow, ib.ckp_tail[c], size_mul(size_mul(size_t(ib.group), size_t(ib.dim + 3)), sizeof(float)),
              false);
        break;
      }
      case StatePart::kv: {
        KvBuf& kb = s->kv[i];
        const KvSpec& ks = s->m->states.kv[i];
        const size_t keys = copied_late(kb) ? late++ : kBlockNow, values = copied_late(kb) ? late++ : kBlockNow;
        // A ring's sink and window (window_ring_keep), not its slots: what the rows after a restore read of it.
        const int rows = std::min(
            positions, kb.swa_ring ? window_ring_keep_rows(kb.ring, kb.sink, ring_window(kb, ks)) : kb.qsa_ckp_rows());
        if (rows <= 0) break;
        const size_t bytes = size_mul(rows, size_t(kv_storage::row_bytes(ks.nkv, ks.hd, ks.fmt)));
        const size_t scales = size_mul(size_mul(rows, ks.nkv), sizeof(float));
        visit(keys, kb.ckp_k[c], bytes, false);
        if (ks.scaled()) visit(keys, kb.ckp_ks[c], scales, false);
        visit(values, kb.ckp_v[c], bytes, false);
        if (ks.scaled()) visit(values, kb.ckp_vs[c], scales, false);
        break;
      }
      case StatePart::ring:
        if (const int w = s->m->states.ring_width) visit(kBlockNow, s->ring_ckp[c], size_t(w) * sizeof(float), true);
        break;
      case StatePart::head:
        if (const int h = s->m->hidden; h > 0) visit(kBlockNow, s->head_ckp[c], size_t(h) * sizeof(float), true);
        break;
    }
  });
}

// The bytes of one block of checkpoint slot c.
size_t checkpoint_block_bytes(flyx_seq* s, int c, size_t block, int positions) {
  size_t n = 0;
  checkpoint_buffers(s, c, positions, [&](size_t in, auto*&, size_t bytes, bool) {
    if (in == block) n = size_add(n, checkpoint_align(bytes));
  });
  return n;
}

bool checkpoint_block_ready(const flyx_seq* s, int c, size_t block, int pos) {
  return block < s->ckp_blocks[c].size() && pos <= s->ckp_blocks[c][block].positions;
}

void unpin_checkpoint_block(flyx_seq* s, flyx_seq::CkpBlock& b) {
  std::erase(s->host_allocs, static_cast<void*>(b.at));
  CK(cudaFreeHost(b.at));
  s->ckp_pinned -= b.bytes;
  b = {};
}

// Checkpoint slot c's `block` with room for a checkpoint at `pos`; false where it has none and gets none now: the
// driver pins no more host memory, or making room would wait and the caller does not (may_wait).  A checkpoint there
// holds no more of a window than its positions, so a block is pinned for the positions checkpoint_block_positions
// gives (every one, or pos to a power of two).  The block the slot gives up holds the checkpoint the one at pos
// replaces; it joins the sequence's spares (flyx_seq::ckp_spare), and the slot takes the narrowest spare with room, or
// a new block (pick_checkpoint_block).  Unpinning waits for the whole device, every stream's work queued
// (cudaFreeHost), so blocks are unpinned only where they would pass what dry_host_bytes counts of them, and only by a
// caller that waits anyway.  Every copy of a checkpoint goes on the session's stream, so a spare taken again holds no
// copy but those queued before the next.
bool ensure_checkpoint_block(flyx_seq* s, int c, size_t block, int pos, bool may_wait) {
  if (checkpoint_block_ready(s, c, block, pos)) return true;
  const size_t blocks = checkpoint_blocks(s);
  s->ckp_blocks[c].resize(blocks);
  s->ckp_spare.resize(blocks);
  std::vector<flyx_seq::CkpBlock>& spare = s->ckp_spare[block];
  flyx_seq::CkpBlock& own = s->ckp_blocks[c][block];
  const size_t whole = checkpoint_block_bytes(s, c, block, INT_MAX);
  const int positions = checkpoint_block_positions(pos, checkpoint_block_bytes(s, c, block, 0), whole);
  const size_t bytes = positions == INT_MAX ? whole : checkpoint_block_bytes(s, c, block, positions);
  flyx_seq::CkpBlock got;
  got.positions = bytes == whole ? INT_MAX : positions;
  BlockPick pick;
  if (bytes > 0) {
    std::vector<int> fits;
    for (const flyx_seq::CkpBlock& b : spare) fits.push_back(b.positions);
    size_t spare_bytes = 0;
    for (const auto& kind : s->ckp_spare)
      for (const flyx_seq::CkpBlock& b : kind) spare_bytes += b.bytes;
    pick = pick_checkpoint_block(fits, pos, bytes, s->ckp_pinned, spare_bytes, own.bytes,
                                 size_mul(FLYX_CHECKPOINTS, s->ckp_slot_bytes), may_wait);
    if (pick.spare >= 0) {
      got = spare[size_t(pick.spare)];
      spare.erase(spare.begin() + pick.spare);
    } else {
      if (!pick.pin) return false;
      if (pick.unpin_spares || pick.unpin_own) {
        sync_stream(s);
        if (pick.unpin_spares)
          for (auto& kind : s->ckp_spare) {
            for (flyx_seq::CkpBlock& b : kind) unpin_checkpoint_block(s, b);
            kind.clear();
          }
        if (pick.unpin_own) unpin_checkpoint_block(s, own);
      }
      void* p = nullptr;
      s->host_allocs.reserve(s->host_allocs.size() + 1);
      if (cuda_alloc_pinned(&p, bytes, cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();  // not sticky: the next launch's check would take it for its own
        return false;
      }
      s->host_allocs.push_back(p);
      got.at = static_cast<unsigned char*>(p);
      got.bytes = bytes;
      s->ckp_pinned += bytes;
    }
  }
  if (own.at) spare.push_back(own);
  own = got;
  if (own.at) {
    // Sync s->st before host memset on a reused kBlockNow spare (in-flight DMA); late_ahead (block >= kBlockNow + 1) has no zeroed buffers.
    if (pick.spare >= 0 && block == kBlockNow) sync_stream(s);
    size_t off = 0;
    checkpoint_buffers(s, c, own.positions, [&](size_t in, auto*& at, size_t n, bool zeroed) {
      if (in != block) return;
      at = reinterpret_cast<std::remove_reference_t<decltype(at)>>(own.at + off);
      if (zeroed) std::memset(own.at + off, 0, n);
      off += checkpoint_align(n);
    });
  }
  return true;
}

}  // namespace

bool ensure_checkpoint_slot(flyx_seq* s, int c, CkpPart which, int pos, bool may_wait) {
  // checkpoint_slot_bytes counts the most a slot takes (the pinned budget's split and the dry sizing count it too).
  size_t most = 0;
  checkpoint_buffers(s, c, INT_MAX, [&](size_t, auto*&, size_t bytes, bool) {
    most = size_add(most, checkpoint_align(bytes));
  });
  if (most > s->ckp_slot_bytes) throw std::logic_error("a checkpoint's state past checkpoint_slot_bytes");
  const size_t first = which == CkpPart::late ? kBlockNow + 1 : kBlockNow;
  const size_t end = which == CkpPart::now ? kBlockNow + 1 : checkpoint_blocks(s);
  for (size_t block = first; block < end; ++block)
    if (!ensure_checkpoint_block(s, c, block, pos, may_wait)) return false;
  return true;
}

namespace {

// Pack just [low, pos) across all stacked layers (data planes, and scale planes when scaled). At a wrap each plane
// takes two pitched copies. The checkpoint and the resume both order their other state on this stream.
void copy_draft_window(flyx_seq* s, int pos, bool save) {
  const auto& d = block<DFlashBlock>(s->m, s->m->drafters.dflash_block());
  const auto& b = s->kv[size_t(d.kv)];
  const auto& k = s->m->states.kv[size_t(d.kv)];
  const size_t row = b.row;
  const size_t stride = b.layer_bytes();
  const size_t pitch = size_t(d.window) * row;
  const int lo = s->dring.low(pos);
  auto plane = [&](void* device, size_t dev_stride, uint8_t* host, size_t row_bytes, size_t host_pitch) {
    for (int i = lo; i < pos;) {
      const int slot = i % b.ring;
      const int rows = std::min(pos - i, b.ring - slot);
      auto* dev = static_cast<uint8_t*>(device) + size_t(slot) * row_bytes;
      auto* mem = host + size_t(i - lo) * row_bytes;
      CK(cudaMemcpy2DAsync(save ? mem : dev, save ? host_pitch : dev_stride, save ? dev : mem,
                           save ? dev_stride : host_pitch, size_t(rows) * row_bytes, k.layers, cudaMemcpyDefault,
                           s->st));
      i += rows;
    }
  };
  const size_t data_plane = size_t(k.layers) * pitch;
  plane(b.k, stride, s->draft_replay, row, pitch);
  plane(b.v, stride, s->draft_replay + data_plane, row, pitch);
  if (k.scaled()) {
    const size_t srow = size_t(k.nkv) * sizeof(float);
    const size_t sstride = b.scale_layer_bytes();
    const size_t spitch = size_t(d.window) * srow;
    const size_t scale_plane = size_t(k.layers) * spitch;
    plane(b.ks, sstride, s->draft_replay + 2 * data_plane, srow, spitch);
    plane(b.vs, sstride, s->draft_replay + 2 * data_plane + scale_plane, srow, spitch);
  }
}

// A cache kept as a ring of slots (KvBuf::swa_ring), cache i of the state table: its sink and the window before pos
// between the ring and checkpoint slot c's host copy (`move`: copy_checkpoint_state's, by its direction), in the
// order of their positions (window_ring_keep): the slot's rows [0, sink_n) the sink's, the next n the window's, from
// the one or two runs of slots that hold them.  A ring that is paged K/V objects goes through `move_paged` (by table
// id and byte offset, each object its data plane then its scale plane): its device pages may be unmapped between
// streamed passes, with its bytes in the object's host backing.
template <class Move, class MovePaged>
void copy_ring_window(flyx_seq* s, int c, size_t i, int pos, Move&& move, MovePaged&& move_paged) {
  KvBuf& kb = s->kv[i];
  const KvSpec& ks = s->m->states.kv[i];
  const WindowKeep keep = window_ring_keep(pos, kb.sink, ring_window(kb, ks));
  if (keep.rows() <= 0) return;
  const size_t row = size_t(kv_storage::row_bytes(ks.nkv, ks.hd, ks.fmt)), scales = size_t(ks.nkv) * sizeof(float);
  const bool paged = kb.paged_k_id >= 0 && kb.paged_v_id >= 0 && s->m->paged;
  auto rows = [&](int host_row, int slot, int n) {
    if (n <= 0) return;
    auto at = [](void* p, size_t off) { return static_cast<void*>(static_cast<uint8_t*>(p) + off); };
    if (paged) {
      move_paged(kb.paged_k_id, size_t(slot) * row, at(kb.ckp_k[c], size_t(host_row) * row), size_t(n) * row);
      move_paged(kb.paged_v_id, size_t(slot) * row, at(kb.ckp_v[c], size_t(host_row) * row), size_t(n) * row);
      if (ks.scaled()) {
        move_paged(kb.paged_k_id, kb.paged_k_scale_off + size_t(slot) * scales,
                   at(kb.ckp_ks[c], size_t(host_row) * scales), size_t(n) * scales);
        move_paged(kb.paged_v_id, kb.paged_v_scale_off + size_t(slot) * scales,
                   at(kb.ckp_vs[c], size_t(host_row) * scales), size_t(n) * scales);
      }
      return;
    }
    move(at(kb.ckp_k[c], size_t(host_row) * row), at(kb.k, size_t(slot) * row), size_t(n) * row);
    move(at(kb.ckp_v[c], size_t(host_row) * row), at(kb.v, size_t(slot) * row), size_t(n) * row);
    if (ks.scaled()) {
      move(at(kb.ckp_ks[c], size_t(host_row) * scales), at(kb.ks, size_t(slot) * scales), size_t(n) * scales);
      move(at(kb.ckp_vs[c], size_t(host_row) * scales), at(kb.vs, size_t(slot) * scales), size_t(n) * scales);
    }
  };
  rows(0, 0, keep.sink_n);
  const RingRuns runs = window_ring_runs(keep.lo, keep.n, kb.ring, kb.sink);
  rows(keep.sink_n, runs.slot[0], runs.n[0]);
  rows(keep.sink_n + runs.n[0], runs.slot[1], runs.n[1]);
}

void copy_checkpoint_state(flyx_seq* s, int c, int sl, int pos, bool save, bool snap = false,
                           CkpPart which = CkpPart::all) {
  auto move = [&](void* host, void* dev, size_t bytes) {
    if (bytes == 0) return;
    CK(cudaMemcpyAsync(save ? host : dev, save ? dev : host, bytes, cudaMemcpyDefault, s->st));
  };
  // Paged ShortConv and SWA K/V objects may be unmapped on the device between streamed prefill passes
  // (mid-prefill checkpoints run before decode pins them), with their canonical bytes sitting in
  // ObjectTable's pinned host backing from prefill write-backs. Route saves from whichever backing is live
  // (device when resident/mapped, else host_valid), and route restores to device (when mapped) and host
  // (when unmapped or already host-backed) so subsequent streamed prefill pulls see the restored state.
  auto move_paged = [&](int tid, size_t offset, void* ckpt_host, size_t bytes) {
    paged::paged_move(s->m, tid, offset, ckpt_host, bytes, save, s->st);
  };
  // The paged bindings the ShortConv and K/V parts read (no gated delta net's state is paged).
  if (s->m->paged && s->m->paged->has_plan() && !s->m->paged->executor().in_pass()) {
    paged::sync_paged_kv_pointers(s->m, s);
  }
  // The part that goes later is those rings' sinks and windows and nothing else: whatever a checkpoint's slot holds
  // beside them is copied below, by the other two parts.
  if (which == CkpPart::late) {
    for_each_state_part(s->m, kCheckpointOrder, [&](StatePart part, size_t i) {
      switch (part) {
        case StatePart::kv:
          if (copied_late(s->kv[i])) copy_ring_window(s, c, i, pos, move, move_paged);
          break;
        case StatePart::gdn:
        case StatePart::sconv:
        case StatePart::index:
        case StatePart::ring:
        case StatePart::head: break;  // (CkpPart::now's or CkpPart::all's)
      }
    });
    return;
  }
  bool zeroed_synced = false;
  auto sconv_part = [&](ShortConvBuf& sc) {
    const size_t bytes = size_t(sc.w_stride) * sizeof(float);
    if (!sc.paged || sc.paged_obj_id < 0 || !s->m->paged) return move(sc.ckp_win[c], sc.win + sl * sc.w_stride, bytes);
    if (save && pos == 0) {
      // Position 0's window is the zero state whatever the object holds: an unmapped window may have no home yet (a
      // fresh owner's) or another sequence's committed copy.  The checkpoint's host bytes are written once nothing
      // queued on the stream still reads them (a restore of this slot).
      if (!std::exchange(zeroed_synced, true)) CK(cudaStreamSynchronize(s->st));
      std::memset(sc.ckp_win[c], 0, bytes);
      return;
    }
    const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * bytes;
    if (!save && !s->m->paged->objects().device_range_resident_or_bound(sc.paged_obj_id, size_t(sl) * bytes, bytes))
      paged::paged_fill_host_window(s->m, sc.paged_obj_id, 0, win_bytes);  // the next pass pulls the whole window
    move_paged(sc.paged_obj_id, size_t(sl) * bytes, sc.ckp_win[c], bytes);
  };
  auto kv_part = [&](size_t i) {
    KvBuf& kb = s->kv[i];
    const KvSpec& ks = s->m->states.kv[i];
    if (kb.swa_ring) {
      if (which == CkpPart::all || kb.lags) copy_ring_window(s, c, i, pos, move, move_paged);
    } else if (kb.qsa_ckp_rows() > 0) {
      const QsaCache& qc = kb.qsa;
      const int win_lo = std::max(qc.sink, pos - qc.exact_window);
      const int win_n = std::max(0, pos - win_lo);
      if (win_n <= 0) return;
      // The exact window [win_lo, pos) between the checkpoint's page-locked rows (a position a row from win_lo) and
      // the device ring past the slots (kb.ref()'s cells: sink + slots * group on, `tail` of them), through the mover
      // a QSA home's own copies take; the scales of an FP8 cache beside them.
      paged::SparseKvHome ckp;
      ckp.k = static_cast<uint8_t*>(kb.ckp_k[c]);
      ckp.v = static_cast<uint8_t*>(kb.ckp_v[c]);
      ckp.ks = ks.scaled() ? kb.ckp_ks[c] : nullptr;
      ckp.vs = ks.scaled() ? kb.ckp_vs[c] : nullptr;
      ckp.row = size_t(kv_storage::row_bytes(ks.nkv, ks.hd, ks.fmt));
      ckp.nkv = ks.nkv;
      ckp.origin = win_lo;
      ckp.tier = paged::home_tier(/*pageable=*/false, /*host_in_place=*/true);
      const KvRef cells = kb.ref();
      // The mover skips a missing plane, where a copy of it failed before.
      if (!ckp.k || !ckp.v || (ks.scaled() && (!ckp.ks || !ckp.vs || !cells.ks || !cells.vs)))
        throw std::logic_error("a QSA checkpoint without its planes");
      paged::move_home_rows(ckp, cells, win_lo, pos, /*to_host=*/save, s->st, paged::paged_lanes(s->m));
    }
  };
  for_each_state_part(s->m, kCheckpointOrder, [&](StatePart part, size_t i) {
    switch (part) {
      case StatePart::gdn: {
        GdnBuf& g = s->gdn[i];
        move(g.ckp_S[c], g.S + sl * g.s_stride, g.s_stride * sizeof(float));
        move(g.ckp_win[c], g.win + sl * g.w_stride, g.w_stride * sizeof(float));
        break;
      }
      case StatePart::sconv: sconv_part(s->sconv[i]); break;
      case StatePart::index: {
        IndexBuf& ib = s->index_bufs[i];
        const int tail = pos % ib.group;
        if (tail <= 0) break;
        const int slot0 = ((pos / ib.group) * ib.group) % ib.raw_ring;
        const size_t w = size_t(ib.dim + 3);
        move(ib.ckp_tail[c], ib.raw + size_t(slot0) * w, size_t(tail) * w * sizeof(float));
        break;
      }
      case StatePart::kv: kv_part(i); break;
      case StatePart::ring:
        if (s->ring && pos > 0) {  // snap: saved before hring_put overwrote kHring slots; else the ring holds pos - 1
          const size_t w = size_t(s->m->states.ring_width);
          float* dev = (save && snap && s->ring_snap) ? s->ring_snap : s->ring + size_t((pos - 1) % kHring) * w;
          move(s->ring_ckp[c], dev, sizeof(float) * w);
        }
        break;
      case StatePart::head: {
        const bool copy_head = save ? (!snap && s->head_pos == pos && pos > 0) : s->ckp[c].has_head;
        if (copy_head && s->head_h && s->head_ckp[c])
          move(s->head_ckp[c], s->head_h, size_t(s->m->hidden) * sizeof(float));
        break;
      }
    }
  });
}

// ---- a checkpoint's rings, where they are needed ------------------------------------------------------------------
// checkpoint() copies a checkpoint's recurrent state at once and leaves the sinks and windows of its rings in them
// (CkpPart::late, flyx_seq::ckp_late).  A ring holds what a checkpoint at pos keeps of it as long as nothing but rows
// [pos, pos + ckp_room) is written (window_ring_keeps), which is where a reply's rounds go.  While it does, a restore
// takes nothing back and a snapshot reads the rings themselves (snapshot_parts), wherever a sequence at rest has its
// K/V (paged::paged_move).  The copy into the slot, on the session's stream as every copy of a checkpoint is, goes
//   * ahead of a launch that would write other rows (late_before): a pass or a reply that long, or rows before pos
//     after the sequence went back, unless the core gave the checkpoint up meanwhile (checkpoint_drop);
//   * ahead of a snapshot's load or another checkpoint's restore, which write the rings whole (late_flush).
// The bytes are those of a copy made at once.  The page-locked blocks it goes to are made beside the rounds before it
// (late_ahead).  Where the driver pins no host memory for them the checkpoint is given up: a restore of it says so, and
// the launch goes on.  Whoever makes these copies holds residency_mu, as checkpoint() does for the ones it makes: no
// resource publish runs beside them.
// Every launch that writes a ring's rows asks late_before first, so the rings still hold what the copy reads.  The
// window of a DFlash2 drafter's context ring goes to the sequence's draft_replay there too (DraftRing::copy_due).
void late_copy(flyx_seq* s, int c) {
  const flyx_seq::LateCopy late = std::exchange(s->ckp_late[c], {});
  if (!late.on || !s->ckp[c].valid) return;
  s->ckp[c].valid = false;  // a checkpoint again once its rings are queued too: a copy that fails leaves none
  const long long written = (long long)s->position + s->in_flight_rows();
  if (!window_ring_keeps(late.pos, s->ckp_room, written))
    throw std::logic_error("late_copy: rows launched past checkpoint " + std::to_string(c) +
                           "'s rings before their copy");
  if (!ensure_checkpoint_slot(s, c, CkpPart::late, late.pos)) return;
  copy_checkpoint_state(s, c, 0, late.pos, true, false, CkpPart::late);
  s->ckp[c].valid = true;
  s->m->late_copies.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

void late_flush(flyx_seq* s) {
  for (int c = 0; c < FLYX_CHECKPOINTS; ++c) late_copy(s, c);
}

// Ahead of a launch of `rows` rows of a sequence: a round's, or a prompt pass's from its position.
void late_before(flyx_seq* s, int rows, bool round) {
  const long long end = round ? round_end(s, rows) : (long long)s->position + rows;
  for (int c = 0; c < FLYX_CHECKPOINTS; ++c)
    if (s->ckp_late[c].on &&
        (s->position < s->ckp_late[c].pos || !window_ring_keeps(s->ckp_late[c].pos, s->ckp_room, end)))
      late_copy(s, c);
  if (const int pos = s->dring.copy_due(s->position, end); pos >= 0) {
    copy_draft_window(s, pos, true);
    s->dring.copied();
  }
}

void late_ahead(flyx_seq* s, int rows) {
  int slots[FLYX_CHECKPOINTS], n = 0;
  for (int c = 0; c < FLYX_CHECKPOINTS; ++c)
    if (s->ckp_late[c].on && s->ckp[c].valid) slots[n++] = c;
  if (n == 0) return;
  std::sort(slots, slots + n, [&](int a, int b) { return s->ckp_late[a].pos < s->ckp_late[b].pos; });
  const size_t blocks = checkpoint_blocks(s);
  int left = 0, due = 0;
  for (int i = 0; i < n; ++i) {
    const int c = slots[i], pos = s->ckp_late[c].pos;
    for (size_t block = kBlockNow + 1; block < blocks; ++block) left += !checkpoint_block_ready(s, c, block, pos);
    due = std::max(due, late_blocks_due(left, s->round_kept, pos + s->ckp_room - round_end(s, rows)));
  }
  for (int i = 0; i < n && due > 0; ++i) {
    const int c = slots[i], pos = s->ckp_late[c].pos;
    for (size_t block = kBlockNow + 1; block < blocks && due > 0; ++block)
      if (!checkpoint_block_ready(s, c, block, pos)) {
        if (!ensure_checkpoint_block(s, c, block, pos, false)) return;
        --due;
      }
  }
}

namespace {

// The sequence went back from prev_pos: the K/V memory past its position and its checkpoints' given up, where enough
// of it is.
void shrink_to_kept(flyx_seq* s, int prev_pos) {
  int64_t keep_hi = s->position;
  for (const auto& ck : s->ckp) {
    if (ck.valid && ck.pos > keep_hi) keep_hi = ck.pos;
  }
  const bool shrink_demand = would_shrink_seq_demand_buffers(s, keep_hi);
  const bool shrink_paged = (prev_pos - keep_hi >= 4096) && s->m->paged && s->m->paged->has_plan() &&
                            !s->m->paged->executor().in_pass();
  if (!shrink_demand && !shrink_paged) return;
  sync_stream(s);
  if (shrink_demand) shrink_seq_demand_buffers(s, keep_hi);
  if (shrink_paged) {
    std::lock_guard plock(const_cast<flyx_bmodel*>(s->m)->prefill_mu);
    paged::trim_paged_kv_tail(s->m, s, keep_hi);
  }
}

}  // namespace

int rewind(flyx_seq* s, int32_t pos, int32_t anchor) {
  if (!s) return no_sequence("rewind");
  s->ple_prefetch.end_prefill();
  // As prefill and launch: a rewind writes the slots' state and reads the paged bindings, so no resource publish
  // (set_resource_plan, residency_mu exclusive) runs beside it.
  std::shared_lock residency(s->m->residency_mu);
  return guarded([&] {
    check_idle(s, true);
    s->failed_launch.clear();
    if (s->state_unknown()) {
      for (auto& ck : s->ckp) ck.valid = false;
      for (auto& late : s->ckp_late) late = {};
      reset_state(s, anchor);
      shrink_seq_demand_buffers(s, 0);
      if (s->m->paged && s->m->paged->has_plan() && !s->m->paged->executor().in_pass()) {
        std::lock_guard plock(const_cast<flyx_bmodel*>(s->m)->prefill_mu);
        paged::trim_paged_kv_tail(s->m, s, 0);
      }
      return int(pos == 0);
    }
    if (pos > s->position) return fail("cannot rewind forward");
    if (pos == 0) {
      reset_state(s, anchor);  // a failed snapshot load may have written state before advancing the position
      return 1;
    }
    if (pos == s->position) {
      s->prev_pos3d_at = -1;
      settle_fold(s);  // the state at pos (a rewind before it folds the rows again from a round's start)
      set_params(s, pos, anchor, s->round);
      return 1;
    }
    if (!s->dring.holds(pos)) {  // the drafter's window at pos: overwritten in its ring since (prefill, rounds)
      reset_state(s, anchor);
      return 0;
    }
    for (int back = 1; back < FLYX_ROUND_SLOTS && s->round - back >= 0; ++back) {
      const int r = s->round - back, sl = flyx_round_slot(r), to = flyx_round_slot(r + 1);
      const int rsl = r % kGdnReplaySlots;
      const auto& mt = s->meta[sl];
      if (!mt.valid || pos < mt.start || pos > mt.start + mt.rows) continue;
      // The round's recurrent state is there, but a ring no longer holds the window the row at pos reads (prefill
      // passes since have gone round it): outside the rollback window, a checkpoint or a new prefill instead.
      if (pos < s->rewind_floor()) break;
      const int rows = pos - mt.start;
      // Where each ShortConv window folds, decided before any state moves.  A paged window without device pages under
      // the published plan (an OWNER's after another session's plan kept its state: Session::prepare rewinds before
      // the request publishes its own) folds in its committed host copy, the replay rows read back from the device;
      // the kernel cannot read it there.  Without a whole host copy (or with part of it on the device) no rollback, as
      // a window a ring no longer holds.  Every other window (device pages, host reads, the sequence's own memory):
      // the kernel.
      std::vector<uint8_t> host_fold;
      bool any_host_fold = false;
      if (!s->sconv.empty()) {
        // s->sconv_layers holds decode window pointers; rollback runs between passes, never during a streamed prefill.
        if (s->m->paged && s->m->paged->executor().in_pass()) {
          throw std::logic_error("shortconv_fold (rollback): sconv_layers must never be read during a paged prefill pass");
        }
        if (s->m->paged && s->m->paged->has_plan() && !s->m->paged->executor().in_pass()) {
          paged::sync_paged_kv_pointers(s->m, s);
        }
        host_fold.assign(s->sconv.size(), 0);
        for (size_t i = 0; i < s->sconv.size(); ++i) {
          const ShortConvBuf& sc = s->sconv[i];
          const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
          if (!sc.paged || !paged::paged_range_unmapped(s->m, reinterpret_cast<const uint8_t*>(sc.win), win_bytes))
            continue;
          if (sc.paged_obj_id < 0 || size_t(rows) * size_t(sc.channels) > sc.r_stride ||
              !paged::paged_window_host_foldable(s->m, sc.paged_obj_id, sc.win, win_bytes)) {
            reset_state(s, anchor);
            return 0;
          }
          host_fold[i] = 1;
          any_host_fold = true;
        }
      }
      for (auto& g : s->gdn) {
        gdn_recur(g.S, g.s_stride, kSlotExplicit + sl, kSlotExplicit + to, g.replay, kSlotExplicit + rsl, s->P, nullptr,
                  rows, nullptr, false, s->st);
        gdn_conv_fold(g.win, g.w_stride, kSlotExplicit + sl, kSlotExplicit + to, g.replay, kSlotExplicit + rsl, s->P,
                      rows, nullptr, false, s->st);
      }
      if (!s->sconv.empty()) {
        if (s->sconv_alike && !any_host_fold) {
          const ShortConvBuf& f = s->sconv[0];
          shortconv_fold(s->sconv_layers, int(s->sconv.size()), f.w_stride, f.r_stride, kSlotExplicit + sl,
                         kSlotExplicit + to, kSlotExplicit + rsl, f.channels, f.conv, s->P, rows, nullptr, false,
                         s->st);
        } else {
          for (size_t i = 0; i < s->sconv.size(); ++i) {
            const ShortConvBuf& sc = s->sconv[i];
            if (host_fold[i]) {
              // The same rows the kernel copies, after this stream's writes of the round's replay rows.
              paged::paged_fold_host_window(s->m, sc.paged_obj_id, sc.w_stride, sl, to, sc.channels, sc.conv, rows,
                                            sc.replay + size_t(rsl) * sc.r_stride, s->st);
            } else {
              shortconv_fold(s->sconv_layers + i, 1, sc.w_stride, sc.r_stride, kSlotExplicit + sl, kSlotExplicit + to,
                             kSlotExplicit + rsl, sc.channels, sc.conv, s->P, rows, nullptr, false, s->st);
            }
          }
        }
        // The host copies final before rewind returns: a pass's pull, a publish's replay (bind_paged_kv) or a
        // checkpoint reads them on streams of their own.
        if (any_host_fold) sync_stream(s);
      }
      s->meta[sl].rows = rows;  // tokens past pos are discarded; later rewinds must not replay stale rows
      for (int k = 1; k <= back; ++k) s->meta[flyx_round_slot(r + k)].valid = false;
      s->rope_delta = mt.rope_delta;
      s->prev_pos3d_at = -1;
      if (pos < s->head_pos) s->head_pos = -1;
      const int prev_pos = s->position;
      s->qsa_resync(s->position, pos, pos);
      set_params(s, pos, anchor, r + 1);
      s->reload_page_ring(pos);
      shrink_to_kept(s, prev_pos);
      CK(cudaGetLastError());
      return 1;
    }
    // Before the last rounds: a sequence whose state is its K/V alone goes back to any position its caches still hold,
    // as to a checkpoint there with nothing to copy.  What follows is another history, as after a restart
    // (reset_state): the graphs captured in the one it leaves are captured again.
    if (s->holds_position(pos)) {
      const int prev_pos = s->position;
      ++s->restart_gen;
      s->qsa_resync(s->position, pos, pos);
      for (auto& mt : s->meta) mt = {};
      s->prev_pos3d_at = -1;
      if (pos < s->head_pos) s->head_pos = -1;
      set_params(s, pos, anchor, s->round);
      s->reload_page_ring(pos);
      shrink_to_kept(s, prev_pos);
      CK(cudaGetLastError());
      return 1;
    }
    reset_state(s, anchor);
    return 0;
  });
}

// The state at the current position, or at the chunk boundary the last
// prefill pass crossed (what a fresh prefill reproduces bit for bit); at
// alignment 1 the position prefill_snapshot named first, then the current one.
int checkpoint(flyx_seq* s, int32_t c) {
  if (!s) return no_sequence("checkpoint");
  if (c < 0 || c >= FLYX_CHECKPOINTS) return fail("bad checkpoint slot");
  // As rewind: copy_checkpoint_state reads the paged bindings, so no resource publish (set_resource_plan,
  // residency_mu exclusive) runs beside it.
  std::shared_lock residency(s->m->residency_mu);
  return guarded([&] {
    check_idle(s);
    settle_kept(s);  // the drafter's window it keeps (DraftRing::keep), every row there
    settle_fold(s);  // the state it copies
    s->ckp_late[c] = {};  // the slot's last checkpoint, its rings copied or not, gives way to this one
    s->ckp[c].valid = s->ckp[c].has_head = false;
    const int snap_pos = s->m->prefill_align == 1 ? std::exchange(s->snap_pos, -1) : s->snap_pos;
    const bool snap = snap_pos >= 0;
    const int pos = snap ? snap_pos : s->position;
    const int sl = snap ? s->snap_slot : flyx_round_slot(s->round);
    if (!s->dring.holds(pos))
      return fail("checkpoint: the drafter's window at " + std::to_string(pos) + " is no longer in its ring");
    // The recurrent state now; the rings' sinks and windows where they are needed, as long as the rings hold them
    // (late_*).
    const bool late = s->ckp_room > 0 && window_ring_keeps(pos, s->ckp_room, s->position);
    if (!ensure_checkpoint_slot(s, c, late ? CkpPart::now : CkpPart::all, pos))
      return fail("checkpoint: the driver pins no more host memory for its state");
    if (!s->qsa_layers.empty()) {
      if (!snap && s->qsa_round_dirty) {
        for (int idx : s->qsa_layers) {
          const KvBuf& b = s->kv[size_t(idx)];
          qsa_flush(b.qsa, b.ref(), s->P, 0, 0, s->st);
        }
        s->qsa_round_dirty = false;
      } else if (snap) {
        s->qsa_join();
      }
    }
    const bool head = !snap && s->head_pos == pos && pos > 0 && s->head_h && s->head_ckp[c];
    copy_checkpoint_state(s, c, sl, pos, true, snap, late ? CkpPart::now : CkpPart::all);
    sync_stream(s);  // the copies made here are done before this lock goes, so a publish after it cannot unmap under
                     // a copy still reading the bindings (the rings left for later: late_copy, under the lock too)
    if (late) s->ckp_late[c] = {true, pos};
    s->dring.keep(c, pos, head && s->draft_replay);
    s->ckp[c].valid = true;
    s->ckp[c].has_head = head;
    s->ckp[c].pos = pos;
    s->ckp[c].rope_delta = snap ? s->snap_rope_delta : s->rope_delta;
    return pos;
  });
}

void checkpoint_drop(flyx_seq* s, int32_t c) {
  if (!s || c < 0 || c >= FLYX_CHECKPOINTS) return;
  s->ckp_late[c] = {};
  s->dring.drop(c);
  s->ckp[c].valid = s->ckp[c].has_head = false;
}

int seq_commit(flyx_seq* s, int32_t positions, int32_t checkpoints) {
  if (!s) return no_sequence("seq_commit");
  std::shared_lock residency(s->m->residency_mu);  // as a launch's own page demand (paged::ensure_active_paged_kv)
  return guarded([&] {
    constexpr size_t kStepGranules = 32;           // some 3 ms of mapping
    constexpr size_t kStepPinned = size_t{8} << 20;  // about as long to page-lock
    const int to = std::clamp(positions, 0, s->max_ctx);
    if (to > 0 && paged::commit_paged_kv(s->m, s, to, kStepGranules)) return 1;
    size_t pinned = 0;
    for (int c = 0; c < std::min(checkpoints, FLYX_CHECKPOINTS); ++c) {
      if (s->ckp[c].valid || checkpoint_blocks_laid(s, c) > 0) continue;
      if (pinned >= kStepPinned) return 1;
      if (!ensure_checkpoint_slot(s, c, CkpPart::now, to)) break;
      pinned += checkpoint_block_bytes(s, c, kBlockNow, to);
    }
    return prewarm_round_graph(s) ? 1 : 0;
  });
}

int prefill_snapshot(flyx_seq* s, int32_t pos) {
  if (!s) return no_sequence("prefill_snapshot");
  if (pos >= 0 && pos < s->position) {
    if (!s->holds_position(pos)) return 1;
    s->snap_pos = pos;
    s->snap_rope_delta = s->rope_delta;
    return 0;
  }
  s->want_snap = pos;
  return 0;
}

int seq_limits(flyx_seq* s, int32_t prompt_end, flyx_seq_limits* out) {
  if (!s) return no_sequence("seq_limits");
  if (!out) return fail("seq_limits: null output");
  out->max_rows = s->max_pass_rows;
  out->max_snap_lag = s->snap_lag();
  out->checkpoint_floor = s->dring.checkpoint_floor(prompt_end);
  // A prompt pass reads the bound decode layout's weights where its rounds do, and stages the pageable experts its rows
  // route to into the group tables as they do (MoeRun::paged_experts): none where they run experts or dense layers on
  // the CPU, stream dense layers through the decode dense ring (rounds alone), or keep pageable experts or the expert
  // cache in a layer whose prompt GEMMs do not all read the tables (paged_pass_reads_tables).
  std::shared_lock residency(s->m->residency_mu);
  const flyx_bmodel* m = s->m;
  const bool passes_read = !m->paged_any_cpu_decode && !m->paged_any_cpu_dense_decode &&
                           !m->paged_streamed_dense_decode && !m->paged_pass_unread;
  out->bound_rows = passes_read ? std::max(s->own.bound_pass_rows, 0) : 0;
  return 0;
}

int restore(flyx_seq* s, int32_t c, int32_t anchor) {
  if (!s) return no_sequence("restore");
  s->ple_prefetch.end_prefill();
  if (c < 0 || c >= FLYX_CHECKPOINTS || !s->ckp[c].valid) return -1;
  const bool reload = !s->dring.kept(c);
  if (reload && !s->dring.has_replay(c))
    return fail("restore: the drafter's window of that checkpoint is no longer in its ring");
  std::shared_lock residency(s->m->residency_mu);  // as rewind
  return guarded([&] {
    check_idle(s, true);
    s->failed_launch.clear();
    const bool failed = s->state_unknown();
    // Older exact K/V positions survive failed appends. An unread round can wrap a drafter window
    // before its overwrite reaches host bookkeeping, so that layout requires a full snapshot or reset.
    if (failed && (s->dring.slots() || s->ckp[c].pos > s->position))
      return fail("restore after a failed call: a whole snapshot or a rewind to zero recovers its state");
    s->kept_state = true;  // the checkpoint's state goes onto the slots before set_params settles the position
    const int prev_pos = s->position;
    ensure_seq_demand_buffers(s, s->ckp[c].pos, s->st);
    if (s->m->paged && s->m->paged->has_plan() && s->m->paged->plan_phase() == 1u) {
      paged::ensure_active_paged_kv(s->m, s, s->ckp[c].pos, s->st, /*lock_prefill=*/true);
    }
    // Flush any uncommitted round rows to host memory and drop stale cached groups before restoring the
    // checkpoint's exact-window ring slots.
    s->qsa_resync(s->position, s->ckp[c].pos, s->ckp[c].pos);
    if (reload) {
      s->dring.replacing();
      copy_draft_window(s, s->ckp[c].pos, false);
      s->dring.loaded(s->ckp[c].pos);
      s->dring.keep(c, s->ckp[c].pos, true);
      s->dring.copied();
    }
    // Its rings' part still theirs (late_*): nothing to take back.  Else they are written whole, over what other
    // checkpoints may have left in them.
    const bool held = s->ckp_late[c].on;
    if (!held) late_flush(s);
    copy_checkpoint_state(s, c, flyx_round_slot(s->round), s->ckp[c].pos, false, false,
                          held ? CkpPart::now : CkpPart::all);
    for (auto& mt : s->meta) mt = {};
    s->rope_delta = s->ckp[c].rope_delta;
    s->prev_pos3d_at = -1;
    s->head_pos = s->ckp[c].has_head ? s->ckp[c].pos : -1;
    // The rings hold the checkpoint's window and sink again (window_ring_keep), which is all the rows from its position
    // on read of them; the rounds rewinds go back to are those after it.
    s->ring_hi = s->ring_from = s->ckp[c].pos;
    set_params(s, s->ckp[c].pos, anchor, s->round);
    context_whole(s);
    s->dring.restored(c);
    s->reload_page_ring(s->position);
    if (failed) {
      for (auto& ck : s->ckp)
        if (ck.pos > s->position) ck.valid = false;  // (late_copy: nothing to copy for these)
      s->ple_failed.store(false, std::memory_order_release);
      s->unread_dropped = false;
    }
    shrink_to_kept(s, prev_pos);
    return s->position;
  });
}

}  // namespace flyx::cuda
