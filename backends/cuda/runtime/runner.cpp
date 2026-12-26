// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill passes and rounds (graphs, the token ring), waiting for the device, rollback, checkpoints and their
// snapshots in host memory.
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/kv_plane_fit.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"
#include <algorithm>
#include <bit>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <stdexcept>
#include <variant>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

#include "backends/common/snapshot_format.h"
#include "backends/cuda/backend.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/adaptive_graph.h"
#include "backends/cuda/runtime/ple_io.h"
#include "backends/cuda/runtime/state_parts.h"
#include "backends/cuda/runtime/strata_snapshot.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/window_ring.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "ops/vision/ref.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "core/interfaces/drafter_kv.h"

namespace flyx::cuda {

// The pass's result reaches the host through a kernel's stores into the ring's mapped mirror: in CUPTI traces of
// Inkling-2 rounds (RTX 5070 Ti, Windows) a device-to-host copy node there started 50 to 150 us after the round's last
// kernel, where a kernel follows it at once.
void copy_ring(flyx_seq* s, cudaStream_t st, bool drain) {
  if (drain && !s->page_layers.empty())
    kv_drain_pageable(s->page_drain_dev, int(s->page_layers.size()), s->P, s->ring_dev, s->m->wide_rows, st);
  ring_publish(s->ring_dev, s->ring_host_dev, s->P, st);
}

namespace {

void copy_ring(flyx_seq* s, bool drain = true) { flyx::cuda::copy_ring(s, s->st, drain); }

template <class Fn>
int guarded(Fn&& fn) {
  if (device_lost()) return fail_device_lost();  // lost earlier: nothing more runs on the device
  try {
    return fn();
  } catch (const std::exception& e) {
    const int rc = fail_exception(e);
    return rc == -1 && dynamic_cast<const OutOfHostMemory*>(&e) ? FLYX_ERR_HOST_OOM : rc;
  }
}

// What `record` queues on the stream, captured as a graph (instantiate() makes it one to launch).
template <class Fn>
bool capture_graph(cudaStream_t st, Fn&& record, cudaGraph_t* out) {
  cudaGraph_t graph = nullptr;
  bool ok = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
  if (ok) {
    try {
      record();
    } catch (const std::exception&) {
      ok = false;
    }
    ok = (cudaStreamEndCapture(st, &graph) == cudaSuccess) && ok && graph;
  }
  if (!ok) {
    if (graph) cudaGraphDestroy(graph);
    cudaGetLastError();
    return false;
  }
  *out = graph;
  return true;
}

// A captured graph, freed with its holder (an exception between the capture and the instantiation leaks none).
struct Captured {
  cudaGraph_t graph = nullptr;
  Captured() = default;
  Captured(const Captured&) = delete;
  Captured& operator=(const Captured&) = delete;
  ~Captured() {
    if (graph) cudaGraphDestroy(graph);
  }
};

// The captured graph made one to launch (what that takes of the device's memory: graph_size); the capture freed.
// With the side stream ahead (BackendOptions::side_ahead) its kernels keep the priority of the stream they were
// captured on (the side stream's work goes ahead of the blocks waiting beside it); else every kernel runs at the
// priority of the stream the graph is launched into.
bool instantiate(Captured& c, cudaGraphExec_t* out, const flyx_bmodel* m) {
  const unsigned long long flags = m->opt.side_ahead ? cudaGraphInstantiateFlagUseNodePriority : 0;
  const bool ok = cudaGraphInstantiateWithFlags(out, c.graph, flags) == cudaSuccess;
  cudaGraphDestroy(c.graph);
  c.graph = nullptr;
  if (!ok) cudaGetLastError();
  return ok;
}

// A graph made for s (its own, or a batch graph it is in): its stats.
void note_graph(flyx_seq* s, const GraphSize& size) {
  flyx_graph_stats& st = s->graph_stats;
  ++st.captured;
  st.params_most = std::max<uint64_t>(st.params_most, size.params_most);
  st.params_unknown += size.params_unknown;
}

// -v: what a graph holds, and what it is counted at.
void say_graph(const flyx_bmodel* m, const char* what, int rows, int key, const GraphSize& g) {
  if (!m->verbose) return;
  std::fprintf(stderr, "flyx-cuda: %s graph (%d rows, head %d): %zu kernels (parameters %zu bytes at most), %zu "
                       "copies, %zu memsets, %zu other nodes (%zu graphs in them, %zu not given), %zu forks: %.0f KiB at "
                       "most\n",
               what, rows, key, g.kernels, g.params_most, g.copies, g.sets, g.others, g.bodies, g.bodies_unknown, g.forks,
               g.bytes / 1024.0);
}

// The part of a checkpoint's slot copy_checkpoint_state moves: all of it; what checkpoint() copies at once where the
// rest may go later (the recurrent state, which the rounds after it overwrite within FLYX_ROUND_SLOTS rounds, and a
// ring whose entries lag, KvBuf::lags); or that rest (the other rings' sinks and windows: flyx_seq::ckp_late).  The
// window of a DFlash2 drafter's context ring is in no slot: copy_draft_window moves it, between the ring and the
// sequence's draft_replay.
enum class CkpPart { all, now, late };
bool copied_late(const KvBuf& kb) { return kb.swa_ring && !kb.lags; }

// A checkpoint slot's page-locked blocks (flyx_seq::ckp_blocks): the first for what checkpoint() copies at once, then
// one for the keys and one for the values of each ring it copies late, in the state table's order.  So the driver locks
// the rings' memory a few megabytes at a time (late_ahead).
constexpr size_t kBlockNow = 0;
size_t checkpoint_blocks(const flyx_seq* s) {
  return 1 + 2 * size_t(std::count_if(s->kv.begin(), s->kv.end(), copied_late));
}

// How many of them checkpoint slot c has.
size_t checkpoint_blocks_laid(const flyx_seq* s, int c) {
  return size_t(std::count_if(s->ckp_blocks[c].begin(), s->ckp_blocks[c].end(),
                              [](const flyx_seq::CkpBlock& b) { return b.positions >= 0; }));
}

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
// holds no more of a window than its positions, so a block is pinned for those, to a power of two: a short
// conversation pins what it holds, not every layer's window.  The block the slot gives up holds the checkpoint the one
// at pos replaces; it joins the sequence's spares (flyx_seq::ckp_spare), and the slot takes the narrowest spare with
// room, or a new block (pick_checkpoint_block).  Unpinning waits for the whole device, every stream's work queued
// (cudaFreeHost), so blocks are unpinned only where they would pass what dry_host_bytes counts of them, and only by a
// caller that waits anyway.  Every copy of a checkpoint goes on the session's stream, so a spare taken again holds no
// copy but those queued before the next.
bool ensure_checkpoint_block(flyx_seq* s, int c, size_t block, int pos, bool may_wait) {
  constexpr unsigned kLeastPositions = 256;
  if (checkpoint_block_ready(s, c, block, pos)) return true;
  const size_t blocks = checkpoint_blocks(s);
  s->ckp_blocks[c].resize(blocks);
  s->ckp_spare.resize(blocks);
  std::vector<flyx_seq::CkpBlock>& spare = s->ckp_spare[block];
  flyx_seq::CkpBlock& own = s->ckp_blocks[c][block];
  const int positions = int(std::min(std::bit_ceil(std::max(unsigned(pos), kLeastPositions)), 1u << 30));
  const size_t bytes = checkpoint_block_bytes(s, c, block, positions);
  flyx_seq::CkpBlock got;
  got.positions = bytes == checkpoint_block_bytes(s, c, block, INT_MAX) ? INT_MAX : positions;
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

// Every block `which` moves, as ensure_checkpoint_block.
bool ensure_checkpoint_slot(flyx_seq* s, int c, CkpPart which, int pos, bool may_wait = true) {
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

void late_flush(flyx_seq* s) {
  for (int c = 0; c < FLYX_CHECKPOINTS; ++c) late_copy(s, c);
}

// One past the last row a round of `rows` rows launched now may write: its rows past the position the host last read
// and the rounds in flight, and the rows its drafter's block writes past them for the next round (DSpark's block
// attention: KvBuf::draft_ref; the manifest's drafter_kv_lead_rows).
long long round_end(const flyx_seq* s, int rows) {
  return (long long)s->position + s->in_flight_rows() + rows + interfaces::drafter_kv_lead_rows(s->m->wide_rows);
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

// Beside a round of `rows` rows just launched: the round's share of the page-locked blocks late_copy fills
// (late_blocks_due), at the pace the sequence's rounds keep rows, those of the copy due first ahead.  The driver locks
// some 2 GB/s, and a checkpoint of a 12B model's windows takes hundreds of megabytes: locked at once they would hold up
// the launch that needs them for many rounds, and locked at the checkpoint every first token would wait for memory a
// short reply never uses.  One a round takes the host little longer than the round in flight takes the device, and
// page-locking waits for no stream; unpinning waits for them all, so nothing is unpinned here (may_wait).  A block the
// driver refuses, or that needs room made, is asked for again at the copy, and the checkpoint given up there.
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

}  // namespace

// ---- waiting for the device ----------------------------------------------------------------
// Every CUDA wait spins a core on WSL2, whatever the scheduling flags (a
// blocking-sync event costs 212 ms of CPU for a 200 ms kernel), so waits poll:
// cudaEventQuery, then sleep (sleep_us: on Windows a high-resolution timer).  A
// round result: with two rounds in flight the device is busy with the next round
// meanwhile, so waking a little late costs no throughput; the first sleep covers
// most of the usual wait, short polls end it.  Option wait=spin:
// cudaEventSynchronize (lowest latency, one core).  wait=auto (Windows' default):
// a sleep there ends ~0.5 ms late at best, as long as a small model's whole
// round (the tiny test model's: 0.19 ms), so a round's result the last waits say
// comes within kSpinBelowUs is spun for and the rest polled: the speed of
// spinning, the CPU of polling.
namespace {
constexpr double kSpinBelowUs = 1500;
}  // namespace

void poll_event(cudaEvent_t e, double first_sleep_us) {
  cudaError_t r = cudaEventQuery(e);
  if (r == cudaErrorNotReady && first_sleep_us > 0) sleep_us(int64_t(first_sleep_us));
  int step_us = 20;
  while ((r = cudaEventQuery(e)) == cudaErrorNotReady) {
    sleep_us(step_us);
    step_us = std::min(step_us * 2, 200);  // long waits (prefill) settle at 200 us
  }
  CK(r);
}

void wait_round(flyx_seq* s, cudaEvent_t e) {
  const WaitMode w = s->m->opt.wait;
  const auto t0 = std::chrono::steady_clock::now();
  if (w == WaitMode::spin || (w == WaitMode::automatic && s->round_wait_us < kSpinBelowUs))
    CK(cudaEventSynchronize(e));
  else
    poll_event(e, std::min(0.75 * s->round_wait_us - 200.0, 4000.0));
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  s->round_wait_us = 0.8 * s->round_wait_us + 0.2 * us;
}

// Everything queued on the session's stream has finished.
void sync_stream(flyx_seq* s) {
  if (s->m->opt.wait == WaitMode::spin) {
    CK(cudaStreamSynchronize(s->st));
  } else {
    // Query before recording an idle event: on Windows WDDM, cudaEventRecord submits a command/fence and can fail
    // with cudaErrorMemoryAllocation when host commit charge is tight even though the stream is already idle.
    const cudaError_t q = cudaStreamQuery(s->st);
    if (q == cudaErrorNotReady) {
      CK(cudaEventRecord(s->idle_ev, s->st));
      poll_event(s->idle_ev, 0);
    } else if (q != cudaSuccess) {
      ck(q, "cudaStreamQuery(s->st)");
    }
  }
  s->ple_prefetch.synchronize();
}

// The session's stream does not wait for the legacy default stream, and a
// cudaMemcpy from pageable memory may return before its data lands: anything
// the stream's kernels read is written through the stream itself.  (A reset
// session's prefill could read the last request's round from P, leave a
// layer's state in another slot, and every token after the first was wrong.)
// Everything before oracle_len is the round's position; oracle_len stays as
// set_oracle or set_drafts left it.
void set_params(flyx_seq* s, int position, int anchor, int round) {
  s->snap_pos = -1;
  sync_stream(s);  // nothing in flight reads P or the staging
  s->forget_hot();  // positions from here on may be written again
  DevParams& p = *s->params_host;
  p = DevParams{};
  p.position = position;
  p.anchor = anchor;
  p.round = round;
  p.seq_no = s->seq_no;
  p.rope_delta = s->rope_delta;
  CK(cudaMemcpyAsync(s->P, &p, offsetof(DevParams, oracle_len), cudaMemcpyHostToDevice, s->st));
  s->fold_due = false;  // P->fold_due with the rest: a fold left before is the state's no more (settle_fold first)
  if (s->kept_taps.taps) {
    kept_context_below(s->P, position, s->st);  // the kept rows before it stay kept
    // The rows past it are gone: no step runs on them (a settle before a prefill plan's publish would read the drafter's
    // weights for rows the request's prompt writes again).
    s->kept_taps.span = std::max(0, s->kept_taps.span - std::max(0, s->position - position));
  }
  s->position = position;
  s->kept_state = position > 0;
  s->round = round;
  std::fill(std::begin(s->lp_ring_seq), std::end(s->lp_ring_seq), 0);
  std::fill(std::begin(s->lp_ring_n), std::end(s->lp_ring_n), 0);
  for (auto& kb : s->kv) {
    if (kb.paged_draft_id >= 0 && kb.paged_draft_valid_pos > position) {
      kb.paged_draft_valid_pos = position;
    }
  }
  s->update_write_hi();
}

// The state set_params gave is one whose drafter's context step ran on every row before its position (a checkpoint's,
// a snapshot's): no kept row waits.
static void context_whole(flyx_seq* s) {
  if (!s->kept_taps.taps) return;
  kept_context_end(s->P, 0, s->st);
  s->kept_taps.span = 0;
}

void settle_kept(flyx_seq* s, int leave) {
  auto& kept = s->kept_taps;
  leave = std::max(0, leave);
  if (!kept.taps || kept.span <= leave) return;
  const int need = kept.span - leave;
  Pass ps{nullptr, s, 0, true, false};
  ps.v = rows_of(s);
  const int full = need / FLYX_MAX_ROWS;
  const int rem = need % FLYX_MAX_ROWS;
  if (rem > 0) {
    ps.kept_chunks = 1;
    ps.kept_rows = rem;
    kept_context(ps, leave + full * FLYX_MAX_ROWS);
  }
  if (full > 0) {
    ps.kept_chunks = full;
    ps.kept_rows = FLYX_MAX_ROWS;
    kept_context(ps, leave);
  }
  kept.span = leave;
}

void settle_fold(flyx_seq* s) {
  if (!s->fold_due) return;
  fold_left(s, s->st);
  s->fold_due = false;
}

// Ahead of a round of s's own (flyx_seq::KeptTaps): the kept rows its graph's context step leaves, those before the
// chunk of a round that drafts, every one where the rows of a round that does not would overrun the taps kept.
static void settle_ahead(flyx_seq* s, const Pass& ps) {
  if (!ps.keeps_taps) return;
  if (ps.kept_chunks > 0) settle_kept(s, ps.kept_chunks * ps.kept_rows);
  else if (s->kept_taps.span + ps.rows > s->m->kept_tap_rows) settle_kept(s);
}

// Empty recurrent state; the positional state (K/V caches, the hidden ring) needs no reset.
// Never shrink positional demand buffers or paged K/V here: rewind(pos > 0) falls back to reset_state before the
// caller restores a local checkpoint whose linear K/V in [0, ck.pos) must survive.
void reset_state(flyx_seq* s, int anchor) {
  s->ple_prefetch.end_prefill();
  sync_stream(s);
  // Every restart comes here (rewind to 0, its fallbacks where the state is gone, a failed call): the graphs the
  // history before it captured are captured again (restart_gen).  A session still at 0 with no failed call has run no
  // round since its last restart, so the graphs it holds (prewarm_round_graph's) were captured with no history.
  if (s->position > 0 || s->state_unknown()) ++s->restart_gen;
  if (s->state_unknown()) s->failed_restart_gen = s->restart_gen;
  for (auto& g : s->gdn) {
    CK(cudaMemsetAsync(g.S, 0, FLYX_ROUND_SLOTS * g.s_stride * sizeof(float), s->st));
    CK(cudaMemsetAsync(g.win, 0, FLYX_ROUND_SLOTS * g.w_stride * sizeof(float), s->st));
  }
  if (s->m->paged && s->m->paged->has_plan() && !s->m->paged->executor().in_pass()) {
    paged::sync_paged_kv_pointers(s->m, s);
  }
  for (auto& sc : s->sconv) {
    // A paged window (class 2) is unmapped outside the executor's steps: its fresh zero comes from the
    // allocate zeroing at the next pass's first step, not from a memset here — unless it is mapped
    // right now (a direct hold from calibration, or a decode resident pin), when the reset zeroes it
    // in place, exactly as the arena window was zeroed.
    const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
    if (!sc.paged || paged::paged_range_mapped(s->m, reinterpret_cast<uint8_t*>(sc.win), win_bytes))
      CK(cudaMemsetAsync(sc.win, 0, win_bytes, s->st));
    // Its committed host copy is the zero state too (the stream was synchronized above): else a checkpoint of the
    // unmapped window, the next pass's pull or a decode publish's replay (bind_paged_kv) brings back the history the
    // reset dropped.  Between passes only: a pass's own steps zero the window at position 0 (pass_hooks.cpp).
    if (sc.paged && sc.paged_obj_id >= 0 && s->m->paged && !s->m->paged->executor().in_pass())
      paged::paged_zero_host_valid(s->m, sc.paged_obj_id, 0, win_bytes);
  }
  for (auto& mt : s->meta) mt = {};
  s->rope_delta = 0;
  s->prev_pos3d_at = -1;
  s->head_pos = -1;
  s->ring_hi = s->ring_from = 0;  // the rings are written again from position 0, in order
  s->dring.reset();
  s->kept_taps.span = 0;
  s->qsa_resync(0, 0, 0);  // QSA layers' K/V in host memory: no cached group, none there yet
  set_params(s, 0, anchor, 0);
  s->want_snap = -1;
  s->ple_failed.store(false, std::memory_order_release);
  s->unread_dropped = false;
}

namespace {
// Positions [from, to) of a sliding-window DFlash2 context ring written (s->dring): what they overwrote is gone.  A
// round whose every rewind target lost the drafter's window is no longer a rollback source; rewind() checks the
// position it is given as well.
void ring_wrote(flyx_seq* s, int from, int to) {
  if (!s->dring.slots()) return;
  s->dring.wrote(from, to);
  for (auto& mt : s->meta)
    if (mt.valid && !s->dring.holds(mt.start + mt.rows)) mt.valid = false;
}
}  // namespace

// Upload generation parameters when they changed (rounds read them on the device).
void set_gen(flyx_seq* s, const flyx_gen_params* g) {
  DevGen dg{};
  dg.temperature = g->temperature > 0.f ? g->temperature : 0.f;
  dg.top_p = (g->top_p > 0.f && g->top_p < 1.f) ? g->top_p : 1.f;
  dg.top_k = g->top_k > 0 ? g->top_k : 0;
  dg.seed = g->seed;
  dg.n_stop = std::min(g->n_stop_ids, FLYX_MAX_STOP_IDS);
  for (int i = 0; i < dg.n_stop; ++i) dg.stop[i] = g->stop_ids[i];
  dg.limit = g->limit;
  dg.max_ctx = s->max_ctx;
  dg.presence = g->presence_penalty;
  dg.frequency = g->frequency_penalty;
  dg.accept_min_p = g->accept_min_p > 0.f ? std::min(g->accept_min_p, 1.f) : 0.f;
  dg.accept_typical = g->accept_typical > 0.f ? g->accept_typical : 0.f;
  dg.want_logprobs = g->want_logprobs ? 1 : 0;
  dg.top_logprobs = dg.want_logprobs ? std::clamp(g->top_logprobs, 0, FLYX_MAX_TOP_LOGPROBS) : 0;
  dg.mask = g->mask != nullptr;
  if (dg.want_logprobs) ensure_logprobs_scratch(s);
  if (g->mask) {  // rare (a token the grammar rejected is chosen again): staged on every such launch
    sync_stream(s);  // the pinned staging must not race a pending copy
    std::memcpy(s->mask_host, g->mask, sizeof(uint32_t) * size_t(s->mask_words));
    CK(cudaMemcpyAsync(s->mask, s->mask_host, sizeof(uint32_t) * size_t(s->mask_words), cudaMemcpyHostToDevice,
                       s->st));
  }
  if (s->gen_valid && std::memcmp(&dg, &s->gen_last, sizeof(dg)) == 0) return;
  sync_stream(s);  // the pinned copy below must not race a pending one
  *s->gen_host = dg;
  CK(cudaMemcpyAsync(s->G, s->gen_host, sizeof(DevGen), cudaMemcpyHostToDevice, s->st));
  s->gen_last = dg;
  s->gen_valid = true;
}

// A round's drafts in place of the drafter's (gen.drafts): written into the
// oracle at their positions, with the oracle length for this round; a round
// without them gets the test oracle's length back.
void set_drafts(flyx_seq* s, const flyx_gen_params* g) {
  const bool given = g->drafts && g->n_drafts > 0;
  if (!given && !s->drafts_given) return;
  int* slot = s->drafts_host + (s->drafts_slot++ % flyx_seq::kDraftSlots) * (FLYX_MAX_WIDE_ROWS + 1);
  int len = s->test_oracle_len;
  if (given) {
    const int n = std::min(g->n_drafts, s->m->wide_rows - 1);
    std::memcpy(slot, g->drafts, sizeof(int) * size_t(n));
    CK(cudaMemcpyAsync(s->oracle + g->drafts_at, slot, sizeof(int) * size_t(n), cudaMemcpyDefault, s->st));
    len = g->drafts_at + n;
  }
  slot[FLYX_MAX_WIDE_ROWS] = len;
  CK(cudaMemcpyAsync(&s->P->oracle_len, slot + FLYX_MAX_WIDE_ROWS, sizeof(int), cudaMemcpyHostToDevice, s->st));
  s->drafts_given = given;
}

bool penalized(const flyx_gen_params* g) { return g->presence_penalty != 0.f || g->frequency_penalty != 0.f; }
bool relaxed(const flyx_gen_params* g) { return g->accept_min_p > 0.f || g->accept_typical > 0.f; }

// At the first tree round, the table of the K/V caches the compaction moves.
void tree_kv_table(flyx_seq* s, const flyx_plan* p) {
  if (s->n_tree_kv >= 0) return;
  std::vector<KvRows> kv;
  int most = 0;
  for (int i : p->tree_kv) {
    const KvBuf& b = s->kv[size_t(i)];
    const KvSpec& k = s->m->states.kv[size_t(i)];
    const int bytes = int(kv_storage::row_bytes(k.nkv, k.hd, k.fmt));
    kv.push_back(KvRows{bytes, k.nkv, b.ref()});
    most = std::max(most, bytes);
  }
  if (!kv.empty()) {
    CK(cudaMemcpyAsync(s->tree_kv, kv.data(), kv.size() * sizeof(KvRows), cudaMemcpyHostToDevice, s->st));
    CK(cudaStreamSynchronize(s->st));  // kv is the host's
  }
  s->n_tree_kv = static_cast<int>(kv.size());
  s->tree_kv_bytes = most;
}

// A tree round's tree (gen.parents) as the kernels read it (TreeRows): every row's depth and the row of its ancestor
// at each depth, through a ring of pinned slots as set_drafts'.  A drafter's tree (FLYX_DRAFT_TREE) the round
// writes itself (selector_tree).
void set_tree(flyx_seq* s, const flyx_plan* p, const flyx_gen_params* g) {
  tree_kv_table(s, p);
  if (p->drafted_tree) return;
  TreeRows* t = s->tree_host + (s->tree_slot++ % flyx_seq::kDraftSlots);
  const int rows = p->width + 1;
  *t = TreeRows{};
  t->n = rows;
  for (int r = 1; r < rows; ++r) {
    const int i = r - 1;  // the row's draft
    const int parent = g->parents && g->drafts && i < g->n_drafts ? g->parents[i] + 1 : r - 1;
    t->depth[r] = t->depth[parent] + 1;
    for (int d = 0; d < t->depth[parent] + 1; ++d) t->path[r][d] = t->path[parent][d];
    t->path[r][t->depth[r]] = static_cast<unsigned char>(r);
  }
  CK(cudaMemcpyAsync(s->tree, t, sizeof(TreeRows), cudaMemcpyHostToDevice, s->st));
}

void check_ple_io(flyx_seq* s) {
  if (drain_failed_ple(s, sync_stream)) throw std::runtime_error("PLE packed row read failed");
}

// A sequence whose state past the host's position is unknown (flyx_seq::unread_dropped: a round of several sequences
// that failed with work of it out, or rounds a failed call left unread): no round, prompt pass or head replay runs
// on it and no row of its logits is read before a rewind, a restore or a snapshot load recovers it.  The refusal
// names the failure where the sequence's read has yet to report it (flyx_seq::failed_launch).
static int refuse_unknown_state(flyx_seq* s, const char* what) {
  if (!s->unread_dropped) return 0;
  return fail(std::string(what) + ": a failed round left the sequence's state unknown" +
              (s->failed_launch.empty() ? std::string() : " (" + s->failed_launch + ")") +
              ": a rewind to zero, a restore or a snapshot load recovers it");
}

// recover (rewind, restore, a whole snapshot's load): what a failed call left behind is dropped.  Rounds no one read
// are waited for, so that an error of the device's that ended them is this call's error (sync_stream throws it, and
// fail_exception tells a failed context), then dropped; the state is then unknown past the host's position
// (state_unknown), which the caller recovers from.
void check_idle(flyx_seq* s, bool recover = false) {
  if (recover && !s->pending.empty() && !s->ple_prefetch.empty())
    sync_stream(s);  // the callback may not have reported its failure yet
  if (recover) drain_failed_ple(s, sync_stream);
  else check_ple_io(s);
  if (recover && !s->pending.empty()) {
    sync_stream(s);
    s->pending.clear();
    s->read_no = s->seq_no;
    s->unread_dropped = true;
  }
  if (!s->pending.empty()) throw std::runtime_error("rounds still in flight");
  sync_stream(s);
  if (!recover) check_ple_io(s);
}

namespace {
// The ring entry of a launch of the sequence's own, queued on its stream (a round alone, a prompt pass that chooses a
// token, replay_head): its seq_no, the entry's event, its place among the entries to read.  Such a launch scored the
// head's row 0 into the sequence's own logits, so its rows are read there (read_logits), not in the lead of the last
// round it ran with other sequences (launch_batch, which makes that round's entries itself).
void own_entry(flyx_seq* s, char kind, int rows, bool want_logprobs = false) {
  ++s->seq_no;
  s->shared_round = 0;
  CK(cudaEventRecord(s->ev[s->seq_no % kRing], s->st));
  s->pending.push_back({kind, rows, want_logprobs});
}

// Ahead of a launch of the sequence's own, which may write its logits (the head's, or what shares their memory): they
// no longer hold the rows of the last round of several sequences it led (read_logits).
void leave_lead(flyx_seq* s) {
  if (!s->m->batch) return;
  BatchRounds& B = *s->m->batch;
  std::lock_guard<std::mutex> lock(B.mu);
  if (B.last_lead == s) B.last_lead = nullptr;
}

bool capture_hook_dims(const flyx_bmodel* m, const flyx_activation_hook& h, int32_t* in_dim, int32_t* out_dim,
                       std::string* err) {
  if (h.block < 0 || size_t(h.block) >= m->blocks.size()) {
    *err = "capture hook block out of range";
    return false;
  }
  if ((h.want_in != 0 && h.want_in != 1) || (h.want_out != 0 && h.want_out != 1) || (!h.want_in && !h.want_out)) {
    *err = "capture hook want_in/want_out invalid";
    return false;
  }
  if ((h.want_in && !h.in_dst) || (h.want_out && !h.out_dst)) {
    *err = "capture hook missing destination buffer";
    return false;
  }
  const Block& blk = m->blocks[size_t(h.block)];
  if (const auto* g = std::get_if<GdnBlock>(&blk)) {
    switch (h.proj) {
      case FLYX_PROJ_GDN_QKV: *in_dim = g->hidden; *out_dim = g->gd.C(); return true;
      case FLYX_PROJ_GDN_Z: *in_dim = g->hidden; *out_dim = g->v_width(); return true;
      case FLYX_PROJ_GDN_B: *in_dim = g->hidden; *out_dim = (g->gd.ssm ? 1 : g->gd.updates) * g->gd.nv; return true;
      case FLYX_PROJ_GDN_A:
        if (g->gd.ssm) {
          *err = "SSM block has no a projection";
          return false;
        }
        *in_dim = g->hidden;
        *out_dim = g->gd.nv;
        return true;
      case FLYX_PROJ_GDN_OUT: *in_dim = g->v_width(); *out_dim = g->hidden; return true;
      default: *err = "projection kind does not match GDN block"; return false;
    }
  }
  if (const auto* a = std::get_if<AttnBlock>(&blk)) {
    switch (h.proj) {
      case FLYX_PROJ_ATTN_Q: *in_dim = a->hidden; *out_dim = a->nh * a->hd; return true;
      case FLYX_PROJ_ATTN_K:
        if (a->kv_shared) {
          *err = "kv_shared attention block has no k projection";
          return false;
        }
        *in_dim = a->hidden;
        *out_dim = a->nkv * a->hd;
        return true;
      case FLYX_PROJ_ATTN_V:
        if (a->kv_shared || a->v_from_k) {
          *err = "attention block has no separate v projection";
          return false;
        }
        *in_dim = a->hidden;
        *out_dim = a->nkv * a->hd;
        return true;
      case FLYX_PROJ_ATTN_O: *in_dim = a->nh * a->hd; *out_dim = a->hidden; return true;
      case FLYX_PROJ_ATTN_GATE:
        if (!a->gate) {
          *err = "attention block has no output gate";
          return false;
        }
        *in_dim = a->hidden;
        *out_dim = a->nh * a->hd;
        return true;
      default: *err = "projection kind does not match attention block"; return false;
    }
  }
  if (const auto* f = std::get_if<MlpBlock>(&blk)) {
    switch (h.proj) {
      case FLYX_PROJ_MLP_GATE:
        if (f->gateless()) {
          *err = "gateless MLP block has no gate projection";
          return false;
        }
        *in_dim = f->hidden;
        *out_dim = f->inter;
        return true;
      case FLYX_PROJ_MLP_UP: *in_dim = f->hidden; *out_dim = f->inter; return true;
      case FLYX_PROJ_MLP_DOWN: *in_dim = f->inter; *out_dim = f->hidden; return true;
      default: *err = "projection kind does not match MLP block"; return false;
    }
  }
  *err = "capture hook targets unsupported block kind";
  return false;
}

bool validate_capture(const flyx_bmodel* m, const flyx_activation_capture* cap, std::string* err) {
  if (!cap) return true;
  if (cap->n_hooks < 0 || cap->n_positions < 0) {
    *err = "negative capture hook or position count";
    return false;
  }
  if (cap->n_hooks > 0 && !cap->hooks) {
    *err = "capture hooks pointer is null";
    return false;
  }
  if (cap->n_positions > 0 && !cap->positions) {
    *err = "capture positions pointer is null";
    return false;
  }
  for (int32_t i = 0; i < cap->n_positions; ++i) {
    if (cap->positions[i] < 0) {
      *err = "capture position is negative";
      return false;
    }
    if (i > 0 && cap->positions[i] <= cap->positions[i - 1]) {
      *err = "capture positions must be strictly ascending";
      return false;
    }
  }
  for (int32_t i = 0; i < cap->n_hooks; ++i) {
    int32_t in_d = 0, out_d = 0;
    if (!capture_hook_dims(m, cap->hooks[i], &in_d, &out_d, err)) return false;
  }
  return true;
}
}  // namespace

int prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* sample) {
  if (!s) return no_sequence("prefill_ex");
  // The pass's PLE rows off the device (including any read ahead by prefetch_inputs, FLYX_PREFETCH_PLE) are released
  // however this call ends, except when an intermediate pass completes cleanly and keeps an early-prefetched tail
  // alive for the next pass of the same prompt (finish_prefill_pass).  `taken`: the offer the pass took from the
  // read-ahead (PlePrefetcher::offer: its rows' key, the positions they cover, their completion and host lease), whose
  // lease ends here with the rows (or passes to the kept tail).
  struct PleRows {
    flyx_seq* s;
    bool keep_tail = false;
    flyx::cuda::PlePrefetcher::Offer taken{};
    ~PleRows() {
      if (s->m->verbose && taken.rows > 0)
        std::fprintf(stderr, "flyx-cuda: PLE offer [%d, +%d): cover %d, %d rows read ahead (io %d), %.1f KiB lease\n",
                     int(taken.pos0), int(taken.rows), int(taken.cover), int(taken.covered), int(taken.io),
                     double(taken.host_lease_bytes) / 1024.0);
      if (keep_tail) s->ple_prefetch.finish_prefill_pass(s->position);
      else s->ple_prefetch.end_prefill();
    }
  } ple_rows{s};
  std::shared_lock residency(s->m->residency_mu);
  s->m->residency_barrier.store(nullptr);
  if (!in || !in->tokens) return fail("prefill_ex: missing tokens");
  const int32_t n = in->n;
  const int sample_last = sample != nullptr;
  if (p->phase != FLYX_PHASE_PREFILL) return fail("not a prefill plan");
  if (n <= 0 || n > p->max_rows) return fail("prefill chunk size out of range");
  // A snapshot prefill_snapshot asked for further back than the session's rings keep its window (seq_limits'
  // max_snap_lag): refused, never dropped (its checkpoint would hold the pass end's state).
  const int align = s->m->prefill_align;
  if (s->want_snap >= s->position && s->want_snap < s->position + n && s->want_snap % align == 0 &&
      s->position + n - s->want_snap > s->snap_lag()) {
    const int lag = s->position + n - s->want_snap;
    s->want_snap = -1;
    return fail("prefill: the snapshot asked for at " + std::to_string(s->position + n - lag) + " lies " +
                std::to_string(lag) + " rows before the pass end, past the session's " +
                std::to_string(s->snap_lag()) + " (seq_limits)");
  }
  if (in->n_embeds < 0 || in->n_embeds > n) return fail("prefill_ex: n_embeds out of range");
  if (in->n_embeds > 0 && (!in->embeds || !in->embed_rows)) return fail("prefill_ex: missing embeds or embed_rows");
  if (in->return_to_decode != 0 && in->return_to_decode != 1) return fail("prefill_ex: return_to_decode is not 0 or 1");
  if (in->capture) {
    std::string cap_err;
    if (!validate_capture(s->m, in->capture, &cap_err)) return fail("prefill_ex: " + cap_err);
  }
  int score_head_vocab = s->m->vocab;
  if (in->score) {
    if (!in->score->targets || !in->score->out) return fail("prefill_ex: score requires non-null targets and out");
    if (in->score->top_logprobs < 0 || in->score->top_logprobs > FLYX_MAX_TOP_LOGPROBS)
      return fail("prefill_ex: score top_logprobs out of range");
    for (size_t i = 0; i < p->nodes.size(); ++i) {
      if (p->nodes[i].kind == FLYX_NODE_RUN && p->nodes[i].arg0 && p->block[i]) {
        if (const auto* hb = std::get_if<HeadBlock>(p->block[i])) {
          score_head_vocab = hb->vocab;
          break;
        }
      }
    }
    for (int32_t r = 0; r < n; ++r) {
      const int32_t tid = in->score->targets[r];
      if (tid < -1 || tid >= score_head_vocab) return fail("prefill_ex: score target token out of range");
    }
  }
  if (const int rc = refuse_unknown_state(s, "prefill")) return rc;
  return guarded([&] {
    check_idle(s);  // also guarantees the staging buffer is free
    leave_lead(s);
    late_before(s, n, false);  // a checkpoint's rings this pass's rows would reach, ahead of it
    // The pass's context step writes its rows after every row before them.  A prefill plan's publish settled the rows
    // kept before it (enter_pass_plan: its weights may have no pages here); these were kept with none published since.
    settle_kept(s);
    settle_fold(s);  // the pass's gated delta nets start from the last round's state
    if (!flyx_room(s->position + n, s->max_ctx)) return fail("context is full");
    if (sample) set_gen(s, sample);
    // Borrow the model's prefill buffers (or this plan's temporary loan buffers) for this pass.
    auto* m = const_cast<flyx_bmodel*>(s->m);
    // A layer-major pass's PLE rows are read sub-pass by sub-pass, cut where its sub-passes are: the plan's own layout
    // (fixed with the plan), or the shared buffers' (another session's plan may lay them out again, under prefill_mu),
    // read under the lock where it is free.  A pass that would wait for the lock begins its reads as one batch before
    // it waits, so that they run beside the wait.
    // A bound plan's pass runs in its sequence's own row buffers where it keeps them (flyx_seq::bound_bufs), no wider
    // than the sequence keeps room for on its bound decode layout.
    const bool seq_bufs = p->bound && s->bound_bufs_bytes > 0;
    if (p->bound && n > s->own.bound_pass_rows)
      return fail("prefill: a pass of " + std::to_string(n) + " rows on the bound decode layout, past the " +
                  std::to_string(s->own.bound_pass_rows) + " its sequence keeps room for");
    const bool own_bufs = p->owned_prefill_alloc || seq_bufs;
    std::unique_lock lock(m->prefill_mu, std::defer_lock);
    if (!own_bufs) (void)lock.try_lock();
    const bool layout_known = own_bufs || lock.owns_lock();
    std::vector<int> boundaries;
    if (layout_known && layer_major_rows_of(p) > 0 && n > layer_major_rows_of(p))
      boundaries = layer_major_boundaries(n, layer_major_of(p), s->position);
    ple_rows.taken = s->ple_prefetch.begin_prefill(s->m, s->position, in->tokens, n, in->prev_tokens,
                                                   in->n_prev_tokens, boundaries.empty() ? nullptr : boundaries.data(),
                                                   boundaries.empty() ? 0 : int(boundaries.size()) - 1);
    if (!lock.owns_lock()) lock.lock();
    if (device_lost()) return fail_device_lost();  // the device was lost while this pass waited for prefill_mu
    const int sub_rows = layer_major_rows_of(p);
    if ((!own_bufs && n > s->pass_cap) || (own_bufs && (sub_rows ? std::min(n, sub_rows) : n) > s->max_pass_rows))
      return fail("prefill chunk size out of range for the session's cache rings");
    if (p->pass_by_pass && !own_bufs && m->layer_major.sub_rows > 0 && n > m->layer_major.sub_rows)
      return fail("prefill: the shared buffers are laid out for smaller sub-passes");
    s->kept_state = true;  // the pass writes the slots from here on, whatever becomes of it
    const int64_t prefill_end = int64_t(s->position) + int64_t(n);
    if (would_shrink_seq_demand_buffers(s, prefill_end)) {
      sync_stream(s);
      shrink_seq_demand_buffers(s, prefill_end);
    }
    ensure_seq_demand_buffers(s, prefill_end, s->st);
    if (m->paged && m->paged->has_plan() && m->paged->plan_phase() == 1u) {
      if (s->position == 0 && !m->paged->executor().in_pass()) {
        sync_stream(s);
        paged::trim_paged_kv_tail(m, s, prefill_end);
      }
      paged::ensure_active_paged_kv(m, s, prefill_end, s->st, /*lock_prefill=*/false);
    }
    RowBufs* bufs = seq_bufs ? &s->bound_bufs : p->owned_prefill_alloc ? &p->owned_prefill_bufs : &m->prefill_bufs;
    CK(cudaStreamWaitEvent(s->st, m->prefill_ev, 0));
    if (p->owned_prefill_in_pool) {
      if (!m->paged || !m->paged->owns_carried_prefill_in_arena(p->max_rows, p->owned_layer_major.sub_rows)) {
        return fail("prefill_ex: pool-backed carried prefill plan does not match active phase-0 streaming arena");
      }
      const size_t at = m->paged->carried_prefill_offset();
      if (p->owned_prefill_alloc != m->paged->objects().stream_arena_ptr() + at) carve_pool_prefill(m, p, p->max_rows);
      if (p->owned_prefill_pool_bytes > 0) {
        m->paged->wait_evict_fences_for_range(s->st, at, at + p->owned_prefill_pool_bytes);
        CK(cudaMemsetAsync(p->owned_prefill_alloc, 0, p->owned_prefill_pool_bytes, s->st));
      }
    } else if (!own_bufs && m->prefill_dirty && m->prefill_zero_ptr && m->prefill_zero_bytes > 0) {
      CK(cudaMemsetAsync(m->prefill_zero_ptr, 0, m->prefill_zero_bytes, s->st));
      m->prefill_dirty = false;
    }
    int* tok_stage = s->tok_host;  // pass_cap rows
    if (n > s->pass_cap) {
      if (m->prefill_ev) CK(cudaEventSynchronize(m->prefill_ev));
      if (size_t(n) > m->prefill_tok_host_cap) {
        if (m->prefill_tok_host) {
          CK(cudaFreeHost(m->prefill_tok_host));
          m->prefill_tok_host = nullptr;
          m->prefill_tok_host_cap = 0;
        }
        CK(cuda_alloc_pinned(&m->prefill_tok_host, size_t(n) * sizeof(int), cudaHostAllocDefault));
        m->prefill_tok_host_cap = size_t(n);
      }
      tok_stage = m->prefill_tok_host;
    }
    std::memcpy(tok_stage, in->tokens, sizeof(int) * size_t(n));
    CK(cudaMemcpyAsync(bufs->tokens, tok_stage, sizeof(int) * size_t(n), cudaMemcpyHostToDevice, s->st));
    s->meta[flyx_round_slot(s->round)].valid = false;
    // A multiple of prefill_align inside the pass (the pass then ends past it): the last one, or prefill_snapshot's;
    // its GDN state and window go to the round slot after the current one, for checkpoint() (the bits a pass ending
    // there gives: numerics.md, K).  That slot held the oldest round's start; it is no longer a rollback source.
    // At alignment 1 the last multiple is the pass end itself: only prefill_snapshot's, of a positional sequence.
    const bool suppress = s->want_snap == FLYX_PREFILL_SNAP_NONE;
    const bool wanted = s->want_snap >= s->position && s->want_snap < s->position + n && s->want_snap % align == 0;
    const int boundary = suppress ? -1 : wanted ? s->want_snap : (s->position + n) / align * align;
    s->want_snap = -1;
    s->snap_pos = -1;
    s->pass_snap = boundary >= s->position && boundary < s->position + n &&
                           (s->position + n - boundary) <= s->snap_lag()
                       ? boundary
                       : -1;
    if (s->pass_snap >= 0) {
      s->snap_slot = flyx_round_slot(s->round + 1);
      s->meta[s->snap_slot].valid = false;
      s->snap_rope_delta = in->has_snap_rope_delta ? in->snap_rope_delta : s->rope_delta;
    }
    Pass ps{p, s, n, false, sample_last != 0, sample && penalized(sample)};
    ps.v = rows_of(s, bufs);  // the prefill buffers it borrows
    ps.return_to_decode = in->return_to_decode == 1;
    ps.want_logprobs = sample && sample->want_logprobs != 0;
    ScoreRun score_run{};
    bool score_active = false;
    // Declared BEFORE ScoreScratchGuard so any unwind after launching async D2H into score_host synchronizes s->st
    // inside ~ScoreScratchGuard() before score_host is destroyed.
    std::vector<flyx_token_logprob> score_host;
    struct ScoreScratchGuard {
      flyx_seq* seq = nullptr;
      ~ScoreScratchGuard() {
        if (seq) free_score_scratch(seq);
      }
    } score_guard{};
    if (in->score) {
      for (int32_t r = 0; r < n; ++r) {
        if (in->score->targets[r] >= 0) {
          score_active = true;
          break;
        }
      }
      if (score_active) {
        ensure_score_scratch(s, size_t(n));
        score_guard.seq = s;
        CK(cudaMemcpyAsync(s->score_targets_dev, in->score->targets, size_t(n) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, s->st));
        score_run = {in->score->targets, s->score_targets_dev, s->score_out_dev, n, in->score->top_logprobs};
        ps.score = &score_run;
      }
    }
    // A layer-major pass (LayerMajor): each sub-pass's embedding rows counted from its first row, the embeds of
    // sub-pass j at [embed_lo[j], embed_lo[j + 1]) (rows in ascending order, as the engine gives them).
    const bool split = sub_rows > 0 && n > sub_rows;
    std::vector<int> embed_lo;
    std::vector<int32_t> sub_rows_of;  // kept alive until the copy below is done (sync_stream at the end)
    if (in->n_embeds > 0) {
      for (int i = 0; i < in->n_embeds; ++i)
        if (in->embed_rows[i] < 0 || in->embed_rows[i] >= n) return fail("prefill_ex: embed_row out of range");
      const int32_t* rows = in->embed_rows;
      if (split) {
        if (boundaries.empty()) boundaries = layer_major_boundaries(n, layer_major_of(p), s->position);
        const int subs = int(boundaries.size()) - 1;
        for (int i = 1; i < in->n_embeds; ++i)
          if (in->embed_rows[i] <= in->embed_rows[i - 1])
            return fail("prefill_ex: a layer-major pass's embed rows must ascend");
        embed_lo.resize(size_t(subs) + 1);
        sub_rows_of.resize(size_t(in->n_embeds));
        int i = 0;
        for (int j = 0; j < subs; ++j) {
          embed_lo[size_t(j)] = i;
          const int lo = boundaries[size_t(j)], hi = boundaries[size_t(j) + 1];
          for (; i < in->n_embeds && in->embed_rows[i] < hi; ++i) sub_rows_of[size_t(i)] = in->embed_rows[i] - lo;
        }
        embed_lo[size_t(subs)] = i;
        rows = sub_rows_of.data();
      }
      const size_t need_e = size_t(in->n_embeds) * size_t(m->hidden);
      // A vision model's plan carved them for its every row (RowBufs::in_embeds, priced with the row buffers); a
      // model without an encoder given embeds grows the model's own (reserve_prefill_inputs).
      float* embeds = bufs->in_embeds;
      int32_t* embed_rows = bufs->in_embed_rows;
      if (!embeds) {
        reserve_prefill_inputs(m, in->n_embeds, 0);
        embeds = m->prefill_embeds;
        embed_rows = m->prefill_embed_rows;
      }
      CK(cudaMemcpyAsync(embeds, in->embeds, need_e * sizeof(float), cudaMemcpyHostToDevice, s->st));
      CK(cudaMemcpyAsync(embed_rows, rows, size_t(in->n_embeds) * sizeof(int32_t), cudaMemcpyHostToDevice, s->st));
      ps.embeds = embeds;
      ps.embed_rows = embed_rows;
      ps.n_embeds = in->n_embeds;
      if (split) ps.embed_lo = embed_lo.data();
    }
    bool pages_flushed = false;
    ps.pages_flushed = &pages_flushed;
    std::vector<int32_t> pos3d_host;  // kept alive until sync_stream(s) below
    if (in->pos_3d) {
      const size_t need_p = size_t(n) * 6;  // [pos_3d (3*n) | mtp_pos_3d (3*n)]
      int32_t* pos3d = bufs->in_pos3d;  // as the embeds above
      if (!pos3d) {
        reserve_prefill_inputs(m, 0, n);
        pos3d = m->prefill_pos3d;
      }
      pos3d_host.resize(need_p);
      std::memcpy(pos3d_host.data(), in->pos_3d, size_t(n) * 3 * sizeof(int32_t));
      int32_t* mtp_p = pos3d_host.data() + size_t(n) * 3;
      if (s->prev_pos3d_at == s->position - 1) {
        mtp_p[0] = s->prev_pos3d[0];
        mtp_p[1] = s->prev_pos3d[1];
        mtp_p[2] = s->prev_pos3d[2];
      } else {
        const int prev = s->position - 1 + s->rope_delta;
        mtp_p[0] = mtp_p[1] = mtp_p[2] = prev;
      }
      if (n > 1) std::memcpy(mtp_p + 3, in->pos_3d, size_t(n - 1) * 3 * sizeof(int32_t));
      CK(cudaMemcpyAsync(pos3d, pos3d_host.data(), need_p * sizeof(int32_t), cudaMemcpyHostToDevice, s->st));
      ps.pos_3d = pos3d;
      ps.mtp_pos_3d = pos3d + size_t(n) * 3;
    }
    CaptureRun cap_run;
    std::vector<int32_t> cap_src_rows_host, cap_dst_rows_host;  // kept alive until sync_stream(s) below
    struct CaptureScratchGuard {
      flyx_seq* seq = nullptr;
      ~CaptureScratchGuard() {
        if (seq) free_capture_scratch(seq);
      }
    } cap_guard{};
    if (in->capture && in->capture->n_hooks > 0 && in->capture->n_positions > 0) {
      const int32_t* pos_arr = in->capture->positions;
      const int32_t n_pos = in->capture->n_positions;
      const int32_t pos0 = s->position;
      const int32_t pos1 = pos0 + n;
      const int32_t k_lo = int32_t(std::lower_bound(pos_arr, pos_arr + n_pos, pos0) - pos_arr);
      const int32_t k_hi = int32_t(std::lower_bound(pos_arr + k_lo, pos_arr + n_pos, pos1) - pos_arr);
      const int32_t m_rows = k_hi - k_lo;
      if (m_rows > 0) {
        if (split && boundaries.empty()) boundaries = layer_major_boundaries(n, layer_major_of(p), pos0);
        const std::vector<int> single_bounds = {0, n};
        const std::vector<int>& sub_bounds = split ? boundaries : single_bounds;
        const int subs_n = int(sub_bounds.size()) - 1;
        cap_run.k_lo = k_lo;
        cap_run.n_matched = m_rows;
        cap_run.subs.resize(size_t(subs_n));
        cap_src_rows_host.resize(size_t(m_rows));
        cap_dst_rows_host.resize(size_t(m_rows));
        int32_t cursor = 0;
        for (int j = 0; j < subs_n; ++j) {
          const int32_t s_lo = sub_bounds[size_t(j)];
          const int32_t s_hi = sub_bounds[size_t(j + 1)];
          const int32_t start = cursor;
          while (cursor < m_rows) {
            const int32_t rel = pos_arr[k_lo + cursor] - pos0;
            if (rel >= s_hi) break;
            cap_src_rows_host[size_t(cursor)] = rel - s_lo;
            cap_dst_rows_host[size_t(cursor)] = cursor;
            ++cursor;
          }
          cap_run.subs[size_t(j)].dst_off = start;
          cap_run.subs[size_t(j)].n_rows = cursor - start;
        }
        auto align256 = [](size_t bytes) { return size_add(bytes, 255u) & ~size_t(255u); };
        const size_t idx_bytes = align256(size_mul(size_t(m_rows), sizeof(int32_t)));
        size_t total_bytes = size_mul(2, idx_bytes);
        cap_run.hooks.reserve(size_t(in->capture->n_hooks));
        for (int32_t i = 0; i < in->capture->n_hooks; ++i) {
          const flyx_activation_hook& h = in->capture->hooks[i];
          int32_t in_d = 0, out_d = 0;
          std::string ignore;
          capture_hook_dims(m, h, &in_d, &out_d, &ignore);
          CaptureHookDev hd{};
          hd.block = h.block;
          hd.proj = h.proj;
          hd.in_dim = in_d;
          hd.out_dim = out_d;
          if (h.want_in) {
            hd.in_host = h.in_dst + size_t(k_lo) * size_t(in_d);
            total_bytes = size_add(total_bytes, align256(size_mul(size_mul(size_t(m_rows), size_t(in_d)), sizeof(float))));
          }
          if (h.want_out) {
            hd.out_host = h.out_dst + size_t(k_lo) * size_t(out_d);
            total_bytes = size_add(total_bytes, align256(size_mul(size_mul(size_t(m_rows), size_t(out_d)), sizeof(float))));
          }
          cap_run.by_block[h.block].push_back(cap_run.hooks.size());
          cap_run.hooks.push_back(hd);
        }
        uint8_t* base = static_cast<uint8_t*>(ensure_capture_scratch(s, total_bytes));
        cap_guard.seq = s;
        size_t off = 0;
        auto* src_rows_dev = reinterpret_cast<int32_t*>(base + off);
        off = size_add(off, idx_bytes);
        auto* dst_rows_dev = reinterpret_cast<int32_t*>(base + off);
        off = size_add(off, idx_bytes);
        for (int j = 0; j < subs_n; ++j) {
          cap_run.subs[size_t(j)].src_rows = src_rows_dev + cap_run.subs[size_t(j)].dst_off;
          cap_run.subs[size_t(j)].dst_rows = dst_rows_dev + cap_run.subs[size_t(j)].dst_off;
        }
        for (CaptureHookDev& hd : cap_run.hooks) {
          if (hd.in_host) {
            hd.in_dev = reinterpret_cast<float*>(base + off);
            off = size_add(off, align256(size_mul(size_mul(size_t(m_rows), size_t(hd.in_dim)), sizeof(float))));
          }
          if (hd.out_host) {
            hd.out_dev = reinterpret_cast<float*>(base + off);
            off = size_add(off, align256(size_mul(size_mul(size_t(m_rows), size_t(hd.out_dim)), sizeof(float))));
          }
        }
        CK(cudaMemcpyAsync(src_rows_dev, cap_src_rows_host.data(), size_t(m_rows) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, s->st));
        CK(cudaMemcpyAsync(dst_rows_dev, cap_dst_rows_host.data(), size_t(m_rows) * sizeof(int32_t),
                           cudaMemcpyHostToDevice, s->st));
        ps.capture = &cap_run;
      }
    }
    // A prefill reads the caches through the stagings: the copy at home in host memory.
    s->copy_home(false);
    s->copy_written(s->position);
    s->staged(s->position + n);
    ring_wrote(s, s->position, s->position + n);  // its context rows, counted first: a pass that fails wrote some
    s->head_pos = -1;
    s->head_captured = false;
    if (!s->qsa_layers.empty() && m->qsa_stage_cap_bytes > 0 && n > FLYX_MAX_ROWS && !m->qsa_stage_ready()) {
      for (int idx : s->qsa_layers) {
        if (s->position > s->kv[size_t(idx)].qsa.sink) {
          ensure_qsa_stage(m, /*allow_oom=*/true);
          break;
        }
      }
    }
    {
      struct QsaJoin {  // the pass's QSA copies before what the stream does next, the pass thrown or not
        flyx_seq* s;
        ~QsaJoin() {
          s->qsa_stage_end(s->st);
          s->qsa_join();
        }
      } qsa_join{s};
      paged::ExpertCacheTurn turn(m, s->st);
      forward(ps);
    }
    if (cap_run.n_matched > 0) {
      for (const CaptureHookDev& hd : cap_run.hooks) {
        if (hd.in_dev)
          CK(cudaMemcpyAsync(hd.in_host, hd.in_dev, size_t(cap_run.n_matched) * size_t(hd.in_dim) * sizeof(float),
                             cudaMemcpyDeviceToHost, s->st));
        if (hd.out_dev)
          CK(cudaMemcpyAsync(hd.out_host, hd.out_dev, size_t(cap_run.n_matched) * size_t(hd.out_dim) * sizeof(float),
                             cudaMemcpyDeviceToHost, s->st));
      }
    }
    if (score_active) {
      score_host.resize(size_t(n));
      CK(cudaMemcpyAsync(score_host.data(), s->score_out_dev, size_t(n) * sizeof(flyx_token_logprob),
                         cudaMemcpyDeviceToHost, s->st));
    }
    if (s->route_error) {
      int invalid = 0;
      CK(cudaMemcpyAsync(&invalid, s->route_error, sizeof(invalid), cudaMemcpyDeviceToHost, s->st));
      sync_stream(s);
      if (invalid) throw std::runtime_error("invalid MoE router expert ID");
    }
    if (!pages_flushed) s->flush_page_prefill(s->position, n);
    s->snap_pos = s->pass_snap;
    s->pass_snap = -1;
    if (in->pos_3d) {
      s->prev_pos3d[0] = in->pos_3d[size_t(n - 1) * 3 + 0];
      s->prev_pos3d[1] = in->pos_3d[size_t(n - 1) * 3 + 1];
      s->prev_pos3d[2] = in->pos_3d[size_t(n - 1) * 3 + 2];
      s->prev_pos3d_at = s->position + n - 1;
    } else {
      s->prev_pos3d_at = -1;
    }
    if (in->set_rope_delta) {
      s->rope_delta = in->rope_delta;
      s->params_host->rope_delta = s->rope_delta;
      CK(cudaMemcpyAsync(&s->P->rope_delta, &s->params_host->rope_delta, sizeof(int), cudaMemcpyHostToDevice, s->st));
    }
    prefill_done(s->P, n, bufs->choice, sample_last, s->ring_dev, s->G, s->reply, s->st);
    if (sample_last && sample->want_logprobs)
      gather_accepted_logprobs(s->P, s->G, s->ring_dev, nullptr, s->lp_row_dev, s->lp_ring_dev, s->lp_ring_host_dev,
                               FLYX_MAX_WIDE_ROWS, true, s->st);
    CK(cudaEventRecord(m->prefill_ev, s->st));
    s->position += n;
    if (s->head_captured) s->head_pos = s->position;
    s->ring_hi = std::max(s->ring_hi, s->position);
    if (sample_last) {
      copy_ring(s, false);
      own_entry(s, 'P', 0, sample->want_logprobs != 0);
    }
    s->update_write_hi();
    // A pass moves the position on and not the round: the rounds before it stay rollback sources, their recurrent
    // state (gated delta nets, ShortConvs) in their own slots and replay rows, which a pass leaves as they are.  The
    // rings it writes do not keep the positions of those rounds once the passes have gone round (rewind_floor): a
    // round all of whose positions are before the floor is no source any more.
    const int rewind_from = s->rewind_floor();
    for (auto& mt : s->meta)
      if (mt.valid && mt.start + mt.rows < rewind_from) mt.valid = false;
    if (in->n_embeds > 0 || in->pos_3d || in->set_rope_delta || cap_run.n_matched > 0 || score_active) sync_stream(s);
    if (score_active) {
      for (int32_t r = 0; r < n; ++r) {
        if (in->score->targets[r] >= 0) in->score->out[r] = score_host[size_t(r)];
      }
    }
    if (s->ple_failed.load(std::memory_order_acquire)) {
      s->position -= n;  // restore may still use a checkpoint ending before this pass
      s->head_pos = -1;
      check_ple_io(s);
    }
    CK(cudaGetLastError());
    if (in->return_to_decode == 0 && !sample_last) ple_rows.keep_tail = true;
    return 0;
  });
}

int request_boundary(flyx_seq* s, int32_t begin) {
  if (!s) return begin == 2 ? 1 : 0;
  if (begin == 0) s->ple_prefetch.end_prefill();
  std::unique_lock residency(s->m->residency_mu);
  if (begin == 2) {  // the sole open request's prefill quiescence barrier (ABI 75): it moves and bills nothing itself
    if (s->m->open_requests != 1 || !s->residency_request_open) return 1;
    s->m->residency_barrier.store(s);
    return 0;
  }
  if (!s->qsa_layers.empty()) guarded([&] { return s->qsa_collect(), 0; });  // the last request's reuse distances
  return guarded([&] {
    if ((begin != 0) == s->residency_request_open)
      return fail("request_boundary: duplicate request begin or end");
    if (begin && s->m->opt.bus_bill) {
      const uint32_t path = paged::has_paged_weights(s->m) ? (s->m->cpu_workers() ? 2u : 1u) : 0u;
      const int hosted = int(std::count_if(s->kv.begin(), s->kv.end(), [](const KvBuf& b) { return b.copy_hosted; }));
      s->bus_bill = std::make_unique<BusBill>(s->m, s->m->opt.bus_bill, path, hosted);
    }
    if (s->bus_bill) {
      if (!begin) s->bus_bill->end_decode();
      s->bus_bill->mark(s);
    }
    paged::profile_request_boundary(s->m, s, s->st, begin != 0);
    s->m->residency_barrier.store(nullptr);
    s->residency_request_open = begin != 0;
    if (begin) ++s->m->open_requests;
    else if (s->m->open_requests) --s->m->open_requests;
    if (s->bus_bill) s->bus_bill->charge(s, FLYX_BUS_MAINTENANCE);
    if (!begin && s->bus_bill) {
      s->bus_bill->publish(s->m->verbose);
      s->bus_bill.reset();
    }
    // Option checkpoint_ahead: the session's next empty checkpoint slots pinned now, between its requests (the reply
    // sent, the device idle), rather than at the next request's checkpoints on its way to the first token.
    if (!begin && s->m->opt.checkpoint_ahead > 0 && s->pending.empty()) {
      int added = 0;
      for (int c = 0; c < FLYX_CHECKPOINTS && added < s->m->opt.checkpoint_ahead; ++c)
        if (!s->ckp[c].valid && checkpoint_blocks_laid(s, c) < checkpoint_blocks(s) &&
            ensure_checkpoint_slot(s, c, CkpPart::all, s->position))
          ++added;
    }
    return 0;
  });
}

int prefill(flyx_plan* p, flyx_seq* s, const int32_t* tokens, int32_t n, const flyx_gen_params* sample) {
  flyx_prefill_input in{};
  in.tokens = tokens;
  in.n = n;
  return prefill_ex(p, s, &in, sample);
}

namespace {

// What one encode of a vision plan takes for N rows (its patches and a class row for each grid) of `patches` patches:
// the arena's row buffers, the quantized inputs' scratch, the offloaded vectors it stages there, and one staging slot
// for each of its offloaded linears' weights.  encode_vision allocates by it; vision_room asks it what fits.
struct VisionArena {
  int merge_size = 1, max_k = 64;
  int window = 0;  // the windowed attention blocks' window (one for the encoder), 0: none
  size_t x_floats = 0, h_floats = 0, b1_floats = 0, b2_floats = 0;
  bool need_q8 = false, need_a4 = false;
  // Offloaded (host or disk) vision vectors and linears in exact execution order, for pipelined streaming.
  std::vector<const VisionVec*> host_vecs;
  size_t host_vec_bytes = 0, disk_vec_bytes = 0;
  std::vector<const VisionLin*> host_lins;
  size_t max_stage_bytes = 0;
  bool any_disk_lins = false;
  static size_t align256(size_t b) { return (b + 255) / 256 * 256; }
  // The rows' coordinates and grid dims, the segments' bounds and, windowed, the window order and the windows' bounds
  // (at most a window a row).
  size_t meta_ints(int N, int n_segs) const { return size_t(4 * N + n_segs + 1) + (window ? size_t(2 * N + 1) : 0); }
  // The arena, for N rows in n_segs attention segments.
  size_t base_bytes(int N, int n_segs) const {
    return align256(x_floats * sizeof(float)) + align256(h_floats * sizeof(float)) +
           align256(b1_floats * sizeof(float)) + align256(b2_floats * sizeof(float)) +
           align256(meta_ints(N, n_segs) * sizeof(int32_t)) +
           align256(scratch_bytes(N, max_k, need_q8, need_a4, false, need_a4)) + host_vec_bytes;
  }
  size_t slot_stride() const { return align256(max_stage_bytes); }
};

VisionArena size_vision_arena(const flyx_plan* p, int N, int patches) {
  VisionArena a;
  int& merge_size = a.merge_size;
  int& max_k = a.max_k;
  size_t &x_floats = a.x_floats, &h_floats = a.h_floats, &b1_floats = a.b1_floats, &b2_floats = a.b2_floats;
  bool &need_q8 = a.need_q8, &need_a4 = a.need_a4;
  std::vector<const VisionVec*>& host_vecs = a.host_vecs;
  size_t &host_vec_bytes = a.host_vec_bytes, &disk_vec_bytes = a.disk_vec_bytes;
  std::vector<const VisionLin*>& host_lins = a.host_lins;
  size_t& max_stage_bytes = a.max_stage_bytes;
  bool& any_disk_lins = a.any_disk_lins;
  auto align256 = [](size_t b) { return (b + 255) / 256 * 256; };

  auto note_vec = [&](const VisionVec& v) {
    if (v.present() && v.offloaded()) {
      host_vecs.push_back(&v);
      host_vec_bytes += align256(v.bytes());
      if (v.on_disk) disk_vec_bytes += align256(v.bytes());
    }
  };
  auto note_vnorm = [&](const VNorm& vn) { note_vec(vn.w), note_vec(vn.b); };

  auto note_lin = [&](const VisionLin& vl) {
    if (!vl.present()) return;
    need_q8 = need_q8 || vl.q8_inputs();
    need_a4 = need_a4 || vl.a4;
    max_k = std::max(max_k, vl.eff_k());
    if (vl.offloaded()) {
      host_lins.push_back(&vl);
      max_stage_bytes = std::max(max_stage_bytes, vl.staging_bytes());
      any_disk_lins = any_disk_lins || vl.on_disk;
    }
  };

  int merge_rows = patches;  // the rows a merge block reads: the patches, then the rows the merge before it left
  for (const Block* blk : p->block) {
    if (const auto* st = std::get_if<VisionStemBlock>(blk)) {
      x_floats = std::max(x_floats, size_t(N) * size_t(st->hidden));
      h_floats = std::max(h_floats, size_t(N) * size_t(st->hidden));
      b1_floats = std::max(b1_floats, size_t(N) * size_t(st->in_dim));
      merge_size = std::max(merge_size, st->merge_size);
      note_vec(st->patch_w), note_vec(st->patch_b), note_vec(st->pos_w), note_vec(st->cls_token);
      note_vec(st->cls_position);
      note_vnorm(st->pre_norm);
    } else if (const auto* va = std::get_if<VitAttnBlock>(blk)) {
      const int pw = va->nh * va->hd;
      const int ld_h = std::max(va->hidden, va->w_qkv.eff_k());
      const int ld_o = std::max(pw, va->w_o.eff_k());
      x_floats = std::max(x_floats, size_t(N) * size_t(va->hidden));
      h_floats = std::max(h_floats, size_t(N) * size_t(ld_h));
      b1_floats = std::max(b1_floats, size_t(N) * size_t(3 * pw));
      b2_floats = std::max(b2_floats, size_t(N) * size_t(std::max(ld_o, va->hidden)));
      if (va->window > 0) {  // the rows gathered by window into b2, their attention into h
        if (a.window && a.window != va->window)
          throw std::runtime_error("encode_vision: attention windows of more than one size");
        a.window = va->window;
        b2_floats = std::max(b2_floats, size_t(N) * size_t(3 * pw));
        h_floats = std::max(h_floats, size_t(N) * size_t(pw));
      }
      max_k = std::max({max_k, ld_h, ld_o});
      merge_size = std::max(merge_size, va->merge_size);
      note_vnorm(va->norm), note_vnorm(va->q_norm), note_vnorm(va->k_norm);
      note_vec(va->qkv_b), note_vec(va->o_b), note_vec(va->layer_scale);
      note_lin(va->w_qkv), note_lin(va->w_o);
    } else if (const auto* vf = std::get_if<VitMlpBlock>(blk)) {
      const int ld_h = std::max({vf->hidden, vf->w_fc1.eff_k(), vf->gated ? vf->w_gate.eff_k() : 0});
      const int ld_i = std::max(vf->inter, vf->w_fc2.eff_k());
      x_floats = std::max(x_floats, size_t(N) * size_t(vf->hidden));
      h_floats = std::max(h_floats, size_t(N) * size_t(ld_h));
      b1_floats = std::max(b1_floats, size_t(N) * size_t(ld_i));
      b2_floats = std::max(b2_floats, size_t(N) * size_t(std::max(ld_i, vf->hidden)));
      max_k = std::max({max_k, ld_h, ld_i});
      note_vnorm(vf->norm);
      note_vec(vf->fc1_b), note_vec(vf->gate_b), note_vec(vf->fc2_b), note_vec(vf->layer_scale);
      note_lin(vf->w_fc1);
      if (vf->gated) note_lin(vf->w_gate);
      note_lin(vf->w_fc2);
    } else if (const auto* vm = std::get_if<VisionMergeBlock>(blk)) {
      const int ms = std::max(1, vm->merge_size), grp = ms * ms;
      const int out_r = vm->merge_mode != FLYX_VMERGE_NONE ? (merge_rows / grp) : merge_rows;
      merge_rows = out_r;
      const bool spatial =
          vm->merge_mode == FLYX_VMERGE_SPATIAL_CONCAT || vm->merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE;
      const int merged = spatial ? vm->in_hidden * grp : vm->in_hidden;
      const bool has_fc1 = vm->w_fc1.present(), has_fc2 = vm->w_fc2.present(), third = vm->fc2_out > 0;
      const int ld_m1 = std::max(merged, has_fc1 ? vm->w_fc1.eff_k() : (has_fc2 ? vm->w_fc2.eff_k() : 0));
      const int ld_m2 = has_fc1 && has_fc2 ? std::max(vm->merge_hidden, vm->w_fc2.eff_k()) : vm->merge_hidden;
      const int ld_m3 = third ? std::max(vm->fc2_out, vm->w_fc3.eff_k()) : 0;  // fc2's outputs, fc3's inputs (b2)
      x_floats = std::max({x_floats, size_t(N) * size_t(vm->in_hidden), size_t(out_r) * size_t(vm->out_hidden)});
      h_floats = std::max({h_floats, size_t(N) * size_t(vm->in_hidden), size_t(out_r) * size_t(ld_m1),
                           size_t(out_r) * size_t(vm->out_hidden)});
      b1_floats = std::max(b1_floats, size_t(out_r) * size_t(std::max(ld_m2, vm->out_hidden)));
      b2_floats = std::max(b2_floats, size_t(out_r) * size_t(std::max({ld_m1, ld_m3, vm->out_hidden})));
      max_k = std::max({max_k, ld_m1, ld_m2, ld_m3});
      note_vnorm(vm->norm);
      note_vec(vm->fc1_b), note_vec(vm->fc2_b);
      if (third) note_vec(vm->fc3_b), note_vnorm(vm->out_norm);
      if (has_fc1 && has_fc2) note_lin(vm->w_fc1), note_lin(vm->w_fc2);
      else if (has_fc2) note_lin(vm->w_fc2);
      else if (has_fc1) note_lin(vm->w_fc1);
      if (third) note_lin(vm->w_fc3);
    }
  }
  max_k = (max_k + 63) / 64 * 64;
  return a;
}

// The most rows (patches and class rows) one encode runs on its kernels: GEMMs that launch their blocks of 64 rows down
// a grid at most 65,535 high (k_gemm_f32's patch embedding, k_gemm_mma and k_gemm_mma_fp4), and the bf16 tensor-core
// GEMM counting its staged inputs' values in an int (rows_to_bf16: rows x K / 2; within rows x K here).  Only an
// encoder its model sets no limit of its own for (VisionAdapter::max_patches: the plan's rows) on a device with the
// memory those rows take comes near either.
int vision_kernel_rows(const VisionArena& a) {
  constexpr int64_t kGridRows = int64_t(65535) * 64;
  const int64_t value_rows = int64_t(INT32_MAX) / std::max(1, a.max_k);
  return int(std::min(kGridRows, value_rows));
}

}  // namespace

int encode_vision(flyx_plan* p, const flyx_vision_input* in, float* out_embeds, int32_t out_cap_rows,
                  int32_t* out_rows) {
  if (!p || p->phase != FLYX_PHASE_VISION) return fail("encode_vision: not a vision plan");
  if (!in || !in->patches || !in->grid_thw || !out_embeds || out_cap_rows <= 0)
    return fail("encode_vision: null input or invalid output buffer");
  if (in->n_patches <= 0 || in->n_patches > p->max_rows || in->n_grids <= 0)
    return fail("encode_vision: invalid patch or grid count");
  return guarded([&] {
    flyx_bmodel* m = p->m;
    const int patches = in->n_patches;
    const auto& stem = std::get<VisionStemBlock>(*p->block.front());
    const auto class_segments = stem.cls_token.present() ? flyx::ops::vision_class_segments(*in)
                                                          : std::vector<int32_t>{};
    const int N = class_segments.empty() ? patches : class_segments.back();
    for (const Block* blk : p->block)
      if (const auto* st = std::get_if<VisionStemBlock>(blk); st && in->patch_dim != st->in_dim)
        throw std::runtime_error("encode_vision: patch_dim mismatch (" + std::to_string(in->patch_dim) + " vs " +
                                 std::to_string(st->in_dim) + ")");
    const VisionArena sizes = size_vision_arena(p, N, patches);
    if (N > vision_kernel_rows(sizes))
      throw std::runtime_error("encode_vision: " + std::to_string(N) + " rows past the " +
                               std::to_string(vision_kernel_rows(sizes)) + " the encoder's kernels run");
    const int merge_size = sizes.merge_size, max_k = sizes.max_k;
    const size_t x_floats = sizes.x_floats, h_floats = sizes.h_floats, b1_floats = sizes.b1_floats,
                 b2_floats = sizes.b2_floats;
    const bool need_q8 = sizes.need_q8, need_a4 = sizes.need_a4;
    const std::vector<const VisionVec*>& host_vecs = sizes.host_vecs;
    const size_t disk_vec_bytes = sizes.disk_vec_bytes;
    const std::vector<const VisionLin*>& host_lins = sizes.host_lins;
    const bool any_disk_lins = sizes.any_disk_lins;
    auto align256 = [](size_t b) { return VisionArena::align256(b); };

    // Precompute spatial coordinates and per-row grid dims on host (spatial-merge block order).
    std::vector<int32_t> coords_h, coords_w, row_gh, row_gw;
    coords_h.reserve(size_t(N));
    coords_w.reserve(size_t(N));
    row_gh.reserve(size_t(N));
    row_gw.reserve(size_t(N));
    for (int g = 0; g < in->n_grids; ++g) {
      const int T = in->grid_thw[g * 3 + 0];
      const int H = in->grid_thw[g * 3 + 1];
      const int W = in->grid_thw[g * 3 + 2];
      if (T <= 0 || H <= 0 || W <= 0 || (H % merge_size) != 0 || (W % merge_size) != 0)
        throw std::runtime_error("encode_vision: grid_thw dimensions invalid or not divisible by merge_size");
      if (!class_segments.empty()) {
        coords_h.push_back(-1);
        coords_w.push_back(-1);
        row_gh.push_back(H);
        row_gw.push_back(W);
      }
      const int bh_n = H / merge_size, bw_n = W / merge_size;
      for (int t = 0; t < T; ++t)
        for (int bh = 0; bh < bh_n; ++bh)
          for (int bw = 0; bw < bw_n; ++bw)
            for (int mh = 0; mh < merge_size; ++mh)
              for (int mw = 0; mw < merge_size; ++mw) {
                coords_h.push_back(bh * merge_size + mh);
                coords_w.push_back(bw * merge_size + mw);
                row_gh.push_back(H);
                row_gw.push_back(W);
              }
    }
    if (int(coords_h.size()) != N)
      throw std::runtime_error("encode_vision: grid_thw total patches (" + std::to_string(coords_h.size()) +
                               ") != n_patches (" + std::to_string(N) + ")");
    std::vector<int32_t> cu_host;
    int n_segs = 1;
    if (!class_segments.empty()) {
      cu_host = class_segments;
      n_segs = in->n_grids;
    } else if (in->n_segs > 0) {
      if (!in->cu_seqlens) throw std::runtime_error("encode_vision: n_segs > 0 with null cu_seqlens");
      n_segs = in->n_segs;
      cu_host.assign(in->cu_seqlens, in->cu_seqlens + n_segs + 1);
      for (int i = 0; i <= n_segs; ++i) {
        if (cu_host[size_t(i)] < 0 || cu_host[size_t(i)] > N ||
            (i > 0 && cu_host[size_t(i)] < cu_host[size_t(i - 1)]))
          throw std::runtime_error("encode_vision: cu_seqlens out of range or non-monotonic");
      }
    } else {
      cu_host = {0, N};
    }
    // A windowed attention's rows by window (the same for each windowed block: one window size an encoder).
    std::vector<int32_t> win_order, win_bounds;
    if (sizes.window > 0) {
      if (!class_segments.empty()) throw std::runtime_error("encode_vision: attention windows beside class rows");
      flyx::ops::vision_window_order(in->grid_thw, in->n_grids, merge_size, sizes.window, &win_order, &win_bounds);
      if (int(win_order.size()) != N) throw std::runtime_error("encode_vision: the windows hold other rows");
    }
    const int n_wins = win_bounds.empty() ? 0 : int(win_bounds.size()) - 1;

    const size_t sc_bytes = scratch_bytes(N, max_k, need_q8, need_a4, false, need_a4);
    const size_t base_bytes = sizes.base_bytes(N, n_segs);
    const size_t slot_stride = sizes.slot_stride();

    // Acquire prefill_mu FIRST and declare all host/device buffers BEFORE event/stream/thread guards so reverse
    // destruction runs strictly in order on both normal return and exceptions:
    //   1. join disk IO thread -> 2. sync & destroy CUDA streams -> 3. destroy CUDA events ->
    //   4. free disk_chunks / meta_host / disk_vec_buf / fallback / device guards -> 5. release prefill_mu.
    std::lock_guard lock(m->prefill_mu);

    constexpr size_t kDiskChunkBytes = size_t(8) << 20;  // 8 MiB per host ring slot -> <= 16 MiB total pinned ring
    unsigned char* host_ring = nullptr;
    size_t host_ring_stride = 0;
    std::vector<unsigned char> host_ring_fallback;
    std::vector<unsigned char> disk_vec_buf;
    std::vector<int32_t> meta_host;
    struct DiskChunk {
      uint64_t disk_off = 0;
      size_t gpu_off = 0;
      size_t bytes = 0;
    };
    std::vector<DiskChunk> disk_chunks;

    struct AllocGuard {
      void* ptr = nullptr;
      ~AllocGuard() {
        if (ptr) cudaFree(ptr);
      }
    } own_mem, stage_mem;

    // On unified paged models (2 MiB VMM granules at pieces_floor() instead of monolithic cudaMalloc at
    // kPagedFloor), allocate transient vision scratch as VMM granules (reusing idle device_pool() handles
    // and trimming temporary growth back to the driver on exit) so VRAM-filling MoE models never hit a
    // spurious WDDM kPagedFloor OOM when hundreds of MiB remain above pieces_floor().
    struct VmmVisionGuard {
      VmmDemandBuf buf;
      paged::PagePool* pool = nullptr;
      size_t prev_free = 0;
      void* alloc(paged::PagePool* p, size_t bytes) {
        release();
        if (bytes == 0) return nullptr;
        const size_t gran = p ? p->granule() : vmm_granularity();
        const size_t need = (bytes + gran - 1) / gran * gran;
        const size_t pooled = p ? p->free_bytes() : 0;
        const size_t from_driver = need > pooled ? (need - pooled) : 0;
        if (from_driver > 0) device_room(from_driver, pieces_floor());
        pool = p;
        prev_free = pool ? pool->free_bytes() : 0;
        void* base = buf.reserve(-1, need, nullptr, "vision_scratch", pool);
        try {
          buf.ensure(need);
        } catch (...) {
          release();
          throw;
        }
        return base;
      }
      void release() noexcept {
        buf.release();
        if (pool) {
          try {
            pool->trim(prev_free);
          } catch (...) {
          }
          pool = nullptr;
        }
      }
      ~VmmVisionGuard() { release(); }
    } vmm_mem;

    struct EventGuard {
      cudaEvent_t ev = nullptr;
      ~EventGuard() {
        if (ev) cudaEventDestroy(ev);
      }
    } copy_done[2], comp_done[2], chunk_dma_done[2];

    struct StreamGuard {
      cudaStream_t st = nullptr;
      ~StreamGuard() {
        if (st) {
          cudaStreamSynchronize(st);
          cudaStreamDestroy(st);
        }
      }
    } sg, dma_sg;

    struct DiskIoState {
      std::mutex mu;
      std::condition_variable cv;
      int64_t io_done[2] = {-1, -1};
      int64_t dma_recorded[2] = {-1, -1};
      bool stop = false;
      std::exception_ptr err;
      std::thread th;
      ~DiskIoState() {
        {
          std::lock_guard<std::mutex> lk(mu);
          stop = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
      }
    } disk_io;

    CK(cudaStreamCreateWithFlags(&sg.st, cudaStreamNonBlocking));
    if (!host_lins.empty()) {
      CK(cudaStreamCreateWithFlags(&dma_sg.st, cudaStreamNonBlocking));
      for (int i = 0; i < 2; ++i) {
        CK(cudaEventCreateWithFlags(&copy_done[i].ev, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&comp_done[i].ev, cudaEventDisableTiming));
        if (any_disk_lins) CK(cudaEventCreateWithFlags(&chunk_dma_done[i].ev, cudaEventDisableTiming));
      }
    }

    unsigned char* arena = nullptr;
    unsigned char* stage_base = nullptr;
    int n_slots = 0;
    bool borrowed = false;
    void* prefill_base = m->prefill_vmm_ptr
                             ? m->prefill_vmm_ptr
                             : (!m->prefill_allocs.empty() ? m->prefill_allocs[0] : nullptr);
    auto claim_prefill = [&]() {
      if (m->prefill_ev) CK(cudaStreamWaitEvent(sg.st, m->prefill_ev, 0));
      if (dma_sg.st && m->prefill_ev) CK(cudaStreamWaitEvent(dma_sg.st, m->prefill_ev, 0));
      m->prefill_dirty = true;
      arena = static_cast<unsigned char*>(prefill_base);
      borrowed = true;
    };

    const bool use_paged_vmm = m->paged != nullptr && vmm_supported();
    const size_t base_aligned = (base_bytes + 255) & ~size_t(255);
    if (prefill_base && m->prefill_bytes >= base_bytes) {
      claim_prefill();
      if (!host_lins.empty()) {
        if (m->prefill_bytes >= base_bytes + 2 * slot_stride) {
          stage_base = arena + base_bytes;
          n_slots = 2;
        } else if (m->prefill_bytes >= base_bytes + slot_stride) {
          stage_base = arena + base_bytes;
          n_slots = 1;
        }
      }
    } else if (use_paged_vmm) {
      paged::PagePool* pool = &m->paged->device_pool();
      if (!host_lins.empty()) {
        try {
          arena = static_cast<unsigned char*>(vmm_mem.alloc(pool, base_aligned + 2 * slot_stride));
          stage_base = arena + base_aligned;
          n_slots = 2;
        } catch (const OutOfDeviceMemory&) {
          arena = static_cast<unsigned char*>(vmm_mem.alloc(pool, base_aligned + slot_stride));
          stage_base = arena + base_aligned;
          n_slots = 1;
        }
      } else {
        arena = static_cast<unsigned char*>(vmm_mem.alloc(pool, base_bytes));
      }
    } else {
      own_mem.ptr = device_malloc(base_bytes);
      arena = static_cast<unsigned char*>(own_mem.ptr);
    }

    if (!host_lins.empty() && n_slots == 0) {
      if (use_paged_vmm) {
        paged::PagePool* pool = &m->paged->device_pool();
        try {
          stage_base = static_cast<unsigned char*>(vmm_mem.alloc(pool, 2 * slot_stride));
          n_slots = 2;
        } catch (const OutOfDeviceMemory&) {
          stage_base = static_cast<unsigned char*>(vmm_mem.alloc(pool, slot_stride));
          n_slots = 1;
        }
      } else {
        try {
          stage_mem.ptr = device_malloc(2 * slot_stride);
          stage_base = static_cast<unsigned char*>(stage_mem.ptr);
          n_slots = 2;
        } catch (const OutOfDeviceMemory&) {
          stage_mem.ptr = device_malloc(slot_stride);
          stage_base = static_cast<unsigned char*>(stage_mem.ptr);
          n_slots = 1;
        }
      }
    }

    // Lazily allocate a compact 2-slot pinned host ring (<= 16 MiB total) on first disk encode_vision().
    // 0 bytes locked at load / plan_memory / pure-text time; avoids per-image WDDM pin/unpin overhead.
    if (any_disk_lins && n_slots > 0 && slot_stride > 0) {
      host_ring_stride = std::min(slot_stride, kDiskChunkBytes);
      const size_t need_host = 2 * host_ring_stride;
      if (m->vision_disk_stage_bytes < need_host) {
        if (m->vision_disk_stage) {
          m->host_bytes -= std::min(m->host_bytes, m->vision_disk_stage_bytes);
          cudaFreeHost(m->vision_disk_stage);
          m->vision_disk_stage = nullptr;
          m->vision_disk_stage_bytes = 0;
        }
        void* hp = nullptr;
        if (cuda_alloc_pinned(&hp, need_host, cudaHostAllocDefault) == cudaSuccess) {
          m->vision_disk_stage = hp;
          m->vision_disk_stage_bytes = need_host;
          m->host_bytes += need_host;
        } else {
          cudaGetLastError();
        }
      }
      if (m->vision_disk_stage && m->vision_disk_stage_bytes >= need_host) {
        host_ring = static_cast<unsigned char*>(m->vision_disk_stage);
      } else {
        host_ring_fallback.resize(need_host);
        host_ring = host_ring_fallback.data();
      }
    }

    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
      void* ptr = arena + off;
      off += align256(bytes);
      return ptr;
    };
    float* x = static_cast<float*>(take(x_floats * sizeof(float)));
    float* h = static_cast<float*>(take(h_floats * sizeof(float)));
    float* b1 = static_cast<float*>(take(b1_floats * sizeof(float)));
    float* b2 = static_cast<float*>(take(b2_floats * sizeof(float)));
    int32_t* meta = static_cast<int32_t*>(take(sizes.meta_ints(N, n_segs) * sizeof(int32_t)));
    int32_t* d_ch = meta;
    int32_t* d_cw = d_ch + N;
    int32_t* d_gh = d_cw + N;
    int32_t* d_gw = d_gh + N;
    int32_t* d_cu = d_gw + N;
    int32_t* d_win_order = d_cu + n_segs + 1;  // windowed: N rows, then the windows' n_wins + 1 bounds
    int32_t* d_win_bounds = d_win_order + N;
    void* sc_mem = take(sc_bytes);
    Scratch sc = scratch_carve(sc_mem, sc_bytes, N, max_k, need_q8, need_a4, false, need_a4);
    if (sc.round_count) CK(cudaMemsetAsync(sc.round_count, 0, sc.round_count_cap * sizeof(int), sg.st));
    if (need_q8) {
      if (sc.q8_count) CK(cudaMemsetAsync(sc.q8_count, 0, kQ8Tiles * sizeof(int), sg.st));
      if (sc.side_count) CK(cudaMemsetAsync(sc.side_count, 0, sc.side_count_cap * sizeof(int), sg.st));
    }

    // Upload all offloaded float32 vision vectors (patch_w, pos_w, norms, biases) once at pass start.
    std::unordered_map<const VisionVec*, float*> vec_dev;
    if (!host_vecs.empty()) {
      if (disk_vec_bytes > 0) disk_vec_buf.resize(disk_vec_bytes);
      size_t disk_off_cur = 0;
      vec_dev.reserve(host_vecs.size());
      for (const VisionVec* v : host_vecs) {
        auto* dst = static_cast<float*>(take(v->bytes()));
        if (v->on_disk) {
          unsigned char* src = disk_vec_buf.data() + disk_off_cur;
          disk_off_cur += align256(v->bytes());
          m->vision_disk.read_at(v->disk_off, src, v->bytes());
          CK(cudaMemcpyAsync(dst, src, v->bytes(), cudaMemcpyHostToDevice, sg.st));
        } else {
          CK(cudaMemcpyAsync(dst, v->ptr, v->bytes(), cudaMemcpyHostToDevice, sg.st));
        }
        vec_dev.emplace(v, dst);
      }
    }
    auto dev_vec = [&](const VisionVec& v) -> const float* {
      if (!v.present()) return nullptr;
      if (!v.offloaded()) return v.ptr;
      return vec_dev.at(&v);
    };

    Launch L{sg.st, &sc, &m->opt.kernels, nullptr, nullptr};

    // Upload patches and metadata to device.
    CK(cudaMemcpyAsync(b1, in->patches, size_t(patches) * size_t(in->patch_dim) * sizeof(float), cudaMemcpyHostToDevice,
                       sg.st));
    meta_host.resize(size_t(4 * N + n_segs + 1) + win_order.size() + win_bounds.size());
    std::memcpy(meta_host.data(), coords_h.data(), size_t(N) * sizeof(int32_t));
    std::memcpy(meta_host.data() + N, coords_w.data(), size_t(N) * sizeof(int32_t));
    std::memcpy(meta_host.data() + 2 * N, row_gh.data(), size_t(N) * sizeof(int32_t));
    std::memcpy(meta_host.data() + 3 * N, row_gw.data(), size_t(N) * sizeof(int32_t));
    std::memcpy(meta_host.data() + 4 * N, cu_host.data(), size_t(n_segs + 1) * sizeof(int32_t));
    std::copy(win_order.begin(), win_order.end(), meta_host.begin() + (4 * N + n_segs + 1));
    std::copy(win_bounds.begin(), win_bounds.end(), meta_host.begin() + (5 * N + n_segs + 1));
    CK(cudaMemcpyAsync(meta, meta_host.data(), meta_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice, sg.st));

    // Reconstruct device Lin pointers inside a GPU staging slot holding a single contiguous disk blob.
    auto bind_disk_lin = [&](const VisionLin& vl, unsigned char* dst) -> Lin {
      size_t off_s = 0;
      auto carve = [&](size_t bytes) -> void* {
        void* q = dst + off_s;
        off_s += align256(bytes);
        return q;
      };
      const size_t ke = size_t(vl.eff_k());
      Lin out{};
      if (vl.disk_kind == VisionLin::kDiskPacked) {
        out.blk.reserve(vl.w.blk.size());
        for (const BlockMat& bm : vl.w.blk) {
          const BlockLayout lo = blocks_layout(bm.dtype);
          const size_t per_row = ke / size_t(lo.values);
          const size_t db = size_t(bm.rows) * per_row * size_t(lo.stride);
          const size_t sb = size_t(bm.rows) * per_row * size_t(lo.scales) * sizeof(uint16_t);
          auto* d_data = static_cast<uint8_t*>(carve(db));
          auto* d_scales = static_cast<uint16_t*>(carve(sb));
          out.blk.push_back(BlockMat{d_data, d_scales, bm.dtype, bm.rows, bm.q8});
        }
      } else if (vl.disk_kind == VisionLin::kDiskNvfp4) {
        out.q = static_cast<uint8_t*>(carve(size_t(vl.N) * ke / 2));
        out.s = static_cast<uint8_t*>(carve(size_t(vl.N) * ke / 16));
        out.rs = static_cast<float*>(carve(size_t(vl.N) * sizeof(float)));
      } else if (vl.disk_kind == VisionLin::kDiskBf16) {
        out.w = static_cast<bf16*>(carve(size_t(vl.N) * ke * sizeof(bf16)));
      }
      return out;
    };

    // Double-buffered async H2D staging for pinned-host vision linears (0 bytes permanent VRAM).
    auto stage_host_into = [&](const VisionLin& vl, int slot) -> Lin {
      unsigned char* dst = stage_base + size_t(slot) * slot_stride;
      size_t off_s = 0;
      auto carve = [&](size_t bytes) -> void* {
        void* q = dst + off_s;
        off_s += align256(bytes);
        return q;
      };
      const size_t ke = size_t(vl.eff_k());
      Lin out{};
      if (vl.w.packed()) {
        out.blk.reserve(vl.w.blk.size());
        for (const BlockMat& bm : vl.w.blk) {
          const BlockLayout lo = blocks_layout(bm.dtype);
          const size_t per_row = ke / size_t(lo.values);
          const size_t db = size_t(bm.rows) * per_row * size_t(lo.stride);
          const size_t sb = size_t(bm.rows) * per_row * size_t(lo.scales) * sizeof(uint16_t);
          auto* d_data = static_cast<uint8_t*>(carve(db));
          auto* d_scales = static_cast<uint16_t*>(carve(sb));
          CK(cudaMemcpyAsync(d_data, bm.data, db, cudaMemcpyHostToDevice, dma_sg.st));
          if (sb) CK(cudaMemcpyAsync(d_scales, bm.scales, sb, cudaMemcpyHostToDevice, dma_sg.st));
          out.blk.push_back(BlockMat{d_data, d_scales, bm.dtype, bm.rows, bm.q8});
        }
      } else if (vl.w.q) {
        const size_t qb = size_t(vl.N) * ke / 2;
        const size_t sb = size_t(vl.N) * ke / 16;
        const size_t rsb = size_t(vl.N) * sizeof(float);
        out.q = static_cast<uint8_t*>(carve(qb));
        out.s = static_cast<uint8_t*>(carve(sb));
        out.rs = static_cast<float*>(carve(rsb));
        CK(cudaMemcpyAsync(out.q, vl.w.q, qb, cudaMemcpyHostToDevice, dma_sg.st));
        CK(cudaMemcpyAsync(out.s, vl.w.s, sb, cudaMemcpyHostToDevice, dma_sg.st));
        CK(cudaMemcpyAsync(out.rs, vl.w.rs, rsb, cudaMemcpyHostToDevice, dma_sg.st));
      } else if (vl.w.w) {
        const size_t wb = size_t(vl.N) * ke * sizeof(bf16);
        out.w = static_cast<bf16*>(carve(wb));
        CK(cudaMemcpyAsync(out.w, vl.w.w, wb, cudaMemcpyHostToDevice, dma_sg.st));
      }
      return out;
    };

    // Flatten disk linears into <= 8 MiB chunks so the pinned host ring stays <= 16 MiB regardless of linear size.
    std::vector<std::pair<size_t, size_t>> lin_chunk_range;  // [begin, end) in disk_chunks per host_lins entry
    if (any_disk_lins) {
      lin_chunk_range.resize(host_lins.size());
      for (size_t i = 0; i < host_lins.size(); ++i) {
        const size_t b = disk_chunks.size();
        const VisionLin& vl = *host_lins[i];
        if (vl.on_disk) {
          for (size_t pos = 0; pos < vl.disk_bytes; pos += host_ring_stride) {
            const size_t nb = std::min(host_ring_stride, vl.disk_bytes - pos);
            disk_chunks.push_back(DiskChunk{vl.disk_off + pos, pos, nb});
          }
        }
        lin_chunk_range[i] = {b, disk_chunks.size()};
      }
      int cur_dev = 0;
      CK(cudaGetDevice(&cur_dev));
      disk_io.th = std::thread([&, cur_dev]() {
        try {
          CK(cudaSetDevice(cur_dev));
          for (size_t c = 0; c < disk_chunks.size(); ++c) {
            const int hs = int(c & 1);
            if (c >= 2) {
              const int64_t prev = int64_t(c) - 2;
              {
                std::unique_lock<std::mutex> lk(disk_io.mu);
                disk_io.cv.wait(lk, [&]() { return disk_io.stop || disk_io.dma_recorded[hs] >= prev; });
                if (disk_io.stop) return;
              }
              CK(cudaEventSynchronize(chunk_dma_done[hs].ev));
            }
            const DiskChunk& ch = disk_chunks[c];
            m->vision_disk.read_at(ch.disk_off, host_ring + size_t(hs) * host_ring_stride, ch.bytes);
            {
              std::lock_guard<std::mutex> lk(disk_io.mu);
              disk_io.io_done[hs] = int64_t(c);
            }
            disk_io.cv.notify_all();
          }
        } catch (...) {
          {
            std::lock_guard<std::mutex> lk(disk_io.mu);
            disk_io.err = std::current_exception();
          }
          disk_io.cv.notify_all();
        }
      });
    }

    Lin staged[2];
    auto kick_dma = [&](size_t idx) {
      const int s = n_slots == 2 ? int(idx & 1) : 0;
      const VisionLin& vl = *host_lins[idx];
      if (vl.on_disk) {
        if (int64_t(idx) >= n_slots) CK(cudaStreamWaitEvent(dma_sg.st, comp_done[s].ev, 0));
        unsigned char* gpu_dst = stage_base + size_t(s) * slot_stride;
        const auto [cb, ce] = lin_chunk_range[idx];
        for (size_t c = cb; c < ce; ++c) {
          const int hs = int(c & 1);
          {
            std::unique_lock<std::mutex> lk(disk_io.mu);
            disk_io.cv.wait(lk, [&]() { return disk_io.err != nullptr || disk_io.io_done[hs] == int64_t(c); });
            if (disk_io.err) std::rethrow_exception(disk_io.err);
          }
          const DiskChunk& ch = disk_chunks[c];
          unsigned char* host_src = host_ring + size_t(hs) * host_ring_stride;
          CK(cudaMemcpyAsync(gpu_dst + ch.gpu_off, host_src, ch.bytes, cudaMemcpyHostToDevice, dma_sg.st));
          CK(cudaEventRecord(chunk_dma_done[hs].ev, dma_sg.st));
          {
            std::lock_guard<std::mutex> lk(disk_io.mu);
            disk_io.dma_recorded[hs] = int64_t(c);
          }
          disk_io.cv.notify_all();
        }
        staged[s] = bind_disk_lin(vl, gpu_dst);
        CK(cudaEventRecord(copy_done[s].ev, dma_sg.st));
      } else {
        if (int64_t(idx) >= n_slots) CK(cudaStreamWaitEvent(dma_sg.st, comp_done[s].ev, 0));
        staged[s] = stage_host_into(vl, s);
        CK(cudaEventRecord(copy_done[s].ev, dma_sg.st));
      }
    };

    size_t h_idx = 0;
    if (!host_lins.empty()) kick_dma(0);

    KernelOptions vopt_no_a4 = m->opt.kernels;
    vopt_no_a4.prefill_fp4 = false;
    KernelOptions vopt_a4 = m->opt.kernels;
    vopt_a4.prefill_fp4 = true;
    // the linear, then its bias (b: vl.N values, or none) onto the output as add_bias adds it (gemm: in a Q8_0 pass,
    // in its epilogue)
    auto run_vlin = [&](const VisionLin& vl, const float* inp, int ldi, float* outp, int ldo, int rows,
                        bool accumulate, const VisionVec& b) {
      if (b.present() && b.count != size_t(vl.N))
        throw std::runtime_error("encode_vision: a linear's bias is not as wide as its outputs");
      const float* bias = dev_vec(b);
      const int ke = vl.eff_k();
      Launch Lv = L;
      Lv.opt = vl.a4 ? &vopt_a4 : &vopt_no_a4;
      if (!vl.offloaded()) {
        gemm(inp, ldi, vl.w, vl.N, ke, outp, ldo, rows, accumulate, Lv, bias);
        return;
      }
      const int slot = n_slots == 2 ? int(h_idx & 1) : 0;
      if (n_slots == 1 && h_idx > 0) kick_dma(h_idx);
      CK(cudaStreamWaitEvent(sg.st, copy_done[slot].ev, 0));
      if (n_slots == 2 && h_idx + 1 < host_lins.size()) kick_dma(h_idx + 1);
      gemm(inp, ldi, staged[slot], vl.N, ke, outp, ldo, rows, accumulate, Lv, bias);
      CK(cudaEventRecord(comp_done[slot].ev, sg.st));
      ++h_idx;
    };

    auto run_vnorm = [&](const VNorm& vn, const float* src, int lds, float* dst, int ldd, int rows, int dim) {
      if (!vn.present()) {
        if (dst != src || ldd != lds)
          CK(cudaMemcpy2DAsync(dst, size_t(ldd) * sizeof(float), src, size_t(lds) * sizeof(float),
                               size_t(dim) * sizeof(float), size_t(rows), cudaMemcpyDeviceToDevice, sg.st));
        return;
      }
      if (vn.kind == FLYX_NORM_RMS) {
        rmsnorm(src, lds, dev_vec(vn.w), vn.offset, vn.eps, dst, ldd, rows, dim, sg.st);
        if (vn.b.present()) add_bias(dst, ldd, dev_vec(vn.b), rows, dim, sg.st);
      } else {
        layernorm(src, lds, dev_vec(vn.w), dev_vec(vn.b), vn.eps, dst, ldd, rows, dim, sg.st);
      }
    };

    int cur_rows = N, cur_width = 0;
    for (const Block* blk : p->block) {
      if (const auto* st = std::get_if<VisionStemBlock>(blk)) {
        float* patch_rows = class_segments.empty() ? x : h;
        gemm_f32(b1, st->in_dim, dev_vec(st->patch_w), st->hidden, st->in_dim, patch_rows, st->hidden, patches, false, sg.st);
        if (st->patch_b.present()) add_bias(patch_rows, st->hidden, dev_vec(st->patch_b), patches, st->hidden, sg.st);
        auto add_positions = [&](int start, int count) {
          float* dst = x + size_t(start) * st->hidden;
          if (st->pos_mode == FLYX_VPOS_ADD_FIXED && st->pos_w.present())
            vision_pos_embed_add(dst, dev_vec(st->pos_w), st->pos_rows, st->hidden, count, sg.st);
          else if ((st->pos_mode == FLYX_VPOS_BILINEAR_2D || st->pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL ||
                    st->pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO) &&
                   st->pos_w.present())
            vision_pos_embed_bilinear_add(dst, dev_vec(st->pos_w), st->pos_grid_h, st->pos_grid_w, st->hidden,
                                          d_ch + start, d_cw + start, d_gh + start, d_gw + start, count, sg.st,
                                          st->pos_mode != FLYX_VPOS_BILINEAR_2D,
                                          st->pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO);
        };
        if (class_segments.empty()) {
          add_positions(0, patches);
        } else {
          const size_t row_bytes = size_t(st->hidden) * sizeof(float);
          for (int g = 0; g < n_segs; ++g) {
            const int start = class_segments[g], count = class_segments[g + 1] - start - 1;
            float* dst = x + size_t(start) * st->hidden;
            CK(cudaMemcpyAsync(dst, dev_vec(st->cls_token), row_bytes, cudaMemcpyDeviceToDevice, sg.st));
            if (st->cls_position.present()) add_bias(dst, st->hidden, dev_vec(st->cls_position), 1, st->hidden, sg.st);
            CK(cudaMemcpyAsync(dst + st->hidden, h + size_t(start - g) * st->hidden, count * row_bytes,
                               cudaMemcpyDeviceToDevice, sg.st));
            add_positions(start + 1, count);
          }
        }
        if (st->pre_norm.present()) {
          run_vnorm(st->pre_norm, x, st->hidden, h, st->hidden, N, st->hidden);
          CK(cudaMemcpyAsync(x, h, size_t(N) * size_t(st->hidden) * sizeof(float), cudaMemcpyDeviceToDevice, sg.st));
        }
        cur_rows = N;
        cur_width = st->hidden;
      } else if (const auto* va = std::get_if<VitAttnBlock>(blk)) {
        const int pw = va->nh * va->hd;
        const int ld_h = std::max(va->hidden, va->w_qkv.eff_k());
        const int ld_o = std::max(pw, va->w_o.eff_k());
        run_vnorm(va->norm, x, va->hidden, h, ld_h, cur_rows, va->hidden);
        if (ld_h > va->hidden) vision_zero_tail(h, cur_rows, va->hidden, ld_h, sg.st);
        run_vlin(va->w_qkv, h, ld_h, b1, 3 * pw, cur_rows, false, va->qkv_b);
        auto head_norm = [&](const VNorm& qkn, int off_cols) {
          if (!qkn.present()) return;
          CK(cudaMemcpy2DAsync(b2, size_t(pw) * sizeof(float), b1 + off_cols, size_t(3 * pw) * sizeof(float),
                               size_t(pw) * sizeof(float), size_t(cur_rows), cudaMemcpyDeviceToDevice, sg.st));
          run_vnorm(qkn, b2, va->hd, b2, va->hd, cur_rows * va->nh, va->hd);
          CK(cudaMemcpy2DAsync(b1 + off_cols, size_t(3 * pw) * sizeof(float), b2, size_t(pw) * sizeof(float),
                               size_t(pw) * sizeof(float), size_t(cur_rows), cudaMemcpyDeviceToDevice, sg.st));
        };
        head_norm(va->q_norm, 0);
        head_norm(va->k_norm, pw);
        if (va->rope_mode != FLYX_VROPE_NONE)
          vision_rope_2d(b1, 3 * pw, 0, pw, va->nh, va->hd, va->theta, d_ch, d_cw, cur_rows, sg.st, va->rope_mode);
        const float scale = 1.f / std::sqrt(float(va->hd));
        if (va->window > 0) {  // by window: the rows gathered into b2, attended into h, put back in their order in b2
          vision_permute_rows(b1, 3 * pw, d_win_order, cur_rows, 3 * pw, b2, 3 * pw, false, sg.st);
          vision_attention(b2, 3 * pw, 0, pw, 2 * pw, va->nh, va->hd, d_win_bounds, n_wins, cur_rows, scale, h, pw,
                           sg.st);
          vision_permute_rows(h, pw, d_win_order, cur_rows, pw, b2, ld_o, true, sg.st);
        } else {
          vision_attention(b1, 3 * pw, 0, pw, 2 * pw, va->nh, va->hd, d_cu, n_segs, cur_rows, scale, b2, ld_o, sg.st);
        }
        if (ld_o > pw) vision_zero_tail(b2, cur_rows, pw, ld_o, sg.st);
        if (va->layer_scale.present()) {
          run_vlin(va->w_o, b2, ld_o, h, va->hidden, cur_rows, false, va->o_b);
          vision_residual_add(x, h, dev_vec(va->layer_scale), cur_rows, va->hidden, sg.st);
        } else {
          run_vlin(va->w_o, b2, ld_o, x, va->hidden, cur_rows, true, va->o_b);
        }
      } else if (const auto* vf = std::get_if<VitMlpBlock>(blk)) {
        const int ld_h = std::max({vf->hidden, vf->w_fc1.eff_k(), vf->gated ? vf->w_gate.eff_k() : 0});
        const int ld_i = std::max(vf->inter, vf->w_fc2.eff_k());
        run_vnorm(vf->norm, x, vf->hidden, h, ld_h, cur_rows, vf->hidden);
        if (ld_h > vf->hidden) vision_zero_tail(h, cur_rows, vf->hidden, ld_h, sg.st);
        run_vlin(vf->w_fc1, h, ld_h, b1, ld_i, cur_rows, false, vf->fc1_b);
        if (ld_i > vf->inter) vision_zero_tail(b1, cur_rows, vf->inter, ld_i, sg.st);
        if (vf->gated) {
          run_vlin(vf->w_gate, h, ld_h, b2, ld_i, cur_rows, false, vf->gate_b);
          if (ld_i > vf->inter) vision_zero_tail(b2, cur_rows, vf->inter, ld_i, sg.st);
          vact_gated(b2, b1, b1, size_t(cur_rows) * size_t(ld_i), vf->act, sg.st);
        } else {
          vact_apply(b1, size_t(cur_rows) * size_t(ld_i), vf->act, sg.st);
        }
        if (vf->layer_scale.present()) {
          run_vlin(vf->w_fc2, b1, ld_i, h, vf->hidden, cur_rows, false, vf->fc2_b);
          vision_residual_add(x, h, dev_vec(vf->layer_scale), cur_rows, vf->hidden, sg.st);
        } else {
          run_vlin(vf->w_fc2, b1, ld_i, x, vf->hidden, cur_rows, true, vf->fc2_b);
        }
      } else if (const auto* vm = std::get_if<VisionMergeBlock>(blk)) {
        const int ms = std::max(1, vm->merge_size), grp = ms * ms;
        if (!class_segments.empty()) {
          const size_t row_bytes = size_t(vm->in_hidden) * sizeof(float);
          for (int g = 0; g < n_segs; ++g) {
            const int start = class_segments[g], count = class_segments[g + 1] - start - 1;
            CK(cudaMemcpyAsync(h + size_t(start - g) * vm->in_hidden, x + size_t(start + 1) * vm->in_hidden,
                               count * row_bytes, cudaMemcpyDeviceToDevice, sg.st));
          }
          CK(cudaMemcpyAsync(x, h, patches * row_bytes, cudaMemcpyDeviceToDevice, sg.st));
          cur_rows = patches;
        }
        if (!vm->post_norm && vm->norm.present()) {
          run_vnorm(vm->norm, x, vm->in_hidden, h, vm->in_hidden, cur_rows, vm->in_hidden);
          CK(cudaMemcpyAsync(x, h, size_t(cur_rows) * size_t(vm->in_hidden) * sizeof(float), cudaMemcpyDeviceToDevice,
                             sg.st));
        }
        int out_r = cur_rows, merged_dim = vm->in_hidden;
        float* merged_ptr = x;
        if (vm->merge_mode == FLYX_VMERGE_SPATIAL_CONCAT) {
          if (cur_rows % grp != 0) throw std::runtime_error("encode_vision: patch count not divisible by merge_size^2");
          out_r = cur_rows / grp;
          merged_dim = vm->in_hidden * grp;
          merged_ptr = x;
        } else if (vm->merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE) {
          if (cur_rows % grp != 0) throw std::runtime_error("encode_vision: patch count not divisible by merge_size^2");
          out_r = cur_rows / grp;
          merged_dim = vm->in_hidden * grp;
          vision_interleave_blocks(x, out_r, grp, vm->in_hidden, b2, sg.st);
          merged_ptr = b2;
        } else if (vm->merge_mode == FLYX_VMERGE_AVG_POOL_2D) {
          if (cur_rows % grp != 0) throw std::runtime_error("encode_vision: patch count not divisible by merge_size^2");
          out_r = cur_rows / grp;
          merged_dim = vm->in_hidden;
          vision_avg_pool_blocks(x, out_r, grp, vm->in_hidden, b2, sg.st);
          merged_ptr = b2;
        }
        const bool has_fc1 = vm->w_fc1.present(), has_fc2 = vm->w_fc2.present();
        const int ld_m1 = std::max(merged_dim, has_fc1 ? vm->w_fc1.eff_k() : (has_fc2 ? vm->w_fc2.eff_k() : 0));
        if (vm->post_norm && vm->norm.present()) {
          run_vnorm(vm->norm, merged_ptr, merged_dim, h, ld_m1, out_r, merged_dim);
          if (ld_m1 > merged_dim) vision_zero_tail(h, out_r, merged_dim, ld_m1, sg.st);
          merged_ptr = h;
        } else if (ld_m1 > merged_dim) {
          CK(cudaMemcpy2DAsync(h, size_t(ld_m1) * sizeof(float), merged_ptr, size_t(merged_dim) * sizeof(float),
                               size_t(merged_dim) * sizeof(float), size_t(out_r), cudaMemcpyDeviceToDevice, sg.st));
          vision_zero_tail(h, out_r, merged_dim, ld_m1, sg.st);
          merged_ptr = h;
        }
        if (has_fc1 && has_fc2) {
          const int ld_m2 = std::max(vm->merge_hidden, vm->w_fc2.eff_k());
          run_vlin(vm->w_fc1, merged_ptr, ld_m1, b1, ld_m2, out_r, false, vm->fc1_b);
          if (ld_m2 > vm->merge_hidden) vision_zero_tail(b1, out_r, vm->merge_hidden, ld_m2, sg.st);
          vact_apply(b1, size_t(out_r) * size_t(ld_m2), vm->act, sg.st);
          if (vm->fc2_out > 0) {  // out = out_norm(fc3(act2(fc2(...)))), fc2's outputs in b2 (merged_ptr read)
            const int ld_m3 = std::max(vm->fc2_out, vm->w_fc3.eff_k());
            run_vlin(vm->w_fc2, b1, ld_m2, b2, ld_m3, out_r, false, vm->fc2_b);
            if (ld_m3 > vm->fc2_out) vision_zero_tail(b2, out_r, vm->fc2_out, ld_m3, sg.st);
            vact_apply(b2, size_t(out_r) * size_t(ld_m3), vm->act2, sg.st);
            run_vlin(vm->w_fc3, b2, ld_m3, x, vm->out_hidden, out_r, false, vm->fc3_b);
            if (vm->out_norm.present()) {
              run_vnorm(vm->out_norm, x, vm->out_hidden, h, vm->out_hidden, out_r, vm->out_hidden);
              CK(cudaMemcpyAsync(x, h, size_t(out_r) * size_t(vm->out_hidden) * sizeof(float),
                                 cudaMemcpyDeviceToDevice, sg.st));
            }
          } else {
            run_vlin(vm->w_fc2, b1, ld_m2, x, vm->out_hidden, out_r, false, vm->fc2_b);
          }
        } else if (has_fc2) {
          run_vlin(vm->w_fc2, merged_ptr, ld_m1, b1, vm->out_hidden, out_r, false, vm->fc2_b);
          CK(cudaMemcpyAsync(x, b1, size_t(out_r) * size_t(vm->out_hidden) * sizeof(float), cudaMemcpyDeviceToDevice,
                             sg.st));
        } else if (has_fc1) {
          run_vlin(vm->w_fc1, merged_ptr, ld_m1, b1, vm->out_hidden, out_r, false, vm->fc1_b);
          CK(cudaMemcpyAsync(x, b1, size_t(out_r) * size_t(vm->out_hidden) * sizeof(float), cudaMemcpyDeviceToDevice,
                             sg.st));
        } else if (merged_ptr != x) {
          CK(cudaMemcpyAsync(x, merged_ptr, size_t(out_r) * size_t(merged_dim) * sizeof(float), cudaMemcpyDeviceToDevice,
                             sg.st));
        }
        cur_rows = out_r;
        cur_width = vm->out_hidden;
      }
    }

    if (cur_rows > out_cap_rows)
      throw std::runtime_error("encode_vision: output buffer too small (" + std::to_string(cur_rows) + " > " +
                               std::to_string(out_cap_rows) + ")");
    CK(cudaMemcpyAsync(out_embeds, x, size_t(cur_rows) * size_t(cur_width) * sizeof(float), cudaMemcpyDeviceToHost,
                       sg.st));
    if (borrowed && m->prefill_ev) CK(cudaEventRecord(m->prefill_ev, sg.st));
    CK(cudaStreamSynchronize(sg.st));
    if (dma_sg.st) CK(cudaStreamSynchronize(dma_sg.st));
    if (disk_io.th.joinable()) disk_io.th.join();
    if (disk_io.err) std::rethrow_exception(disk_io.err);
    if (out_rows) *out_rows = cur_rows;
    return 0;
  });
}

// The most patches of one image encode_vision encodes now without an allocation the device refuses, up to the plan's
// rows (the model's own most patches, plan::build) and the rows its kernels run (vision_kernel_rows): its arena in the
// prefill workspace where that holds it (as encode_vision borrows it), else in free memory past the paging floor, and a
// staging slot for its offloaded linears in what the workspace leaves past the arena, else in that free memory.
// An allocation of its own takes whole pages of the device's allocation granularity (the driver maps no less, and on
// Windows device_malloc's check of the slot sees the free memory the arena's pages left), so free memory is counted in
// those pages.  Every adapter gives an image one attention segment (cu_seqlens {0, n}): one of more segments asks a few
// bytes more, and one refused for them is measured again and encoded smaller (Engine::encode_image).
int vision_room(flyx_plan* p, int32_t* out_patches) {
  if (!p || p->phase != FLYX_PHASE_VISION) return fail("vision_room: not a vision plan");
  if (!out_patches) return fail("vision_room: null output");
  return guarded([&] {
    flyx_bmodel* m = p->m;
    const auto& stem = std::get<VisionStemBlock>(*p->block.front());
    const int class_rows = stem.cls_token.present() ? 1 : 0;
    size_t workspace = 0;
    {
      std::lock_guard lock(m->prefill_mu);
      if (m->prefill_vmm_ptr || !m->prefill_allocs.empty()) workspace = m->prefill_bytes;
    }
    const bool use_paged_vmm = m->paged != nullptr && vmm_supported();
    const size_t gran = use_paged_vmm ? m->paged->device_pool().granule() : vmm_granularity();
    const size_t pooled = use_paged_vmm ? m->paged->device_pool().free_bytes() : 0;
    const size_t spare = device_spare(use_paged_vmm ? pieces_floor() : kPagedFloor) + pooled;
    auto pages = [&](size_t bytes) { return (bytes + gran - 1) / gran * gran; };
    auto fits = [&](int patches) {
      const int N = patches + class_rows;
      const VisionArena arena = size_vision_arena(p, N, patches);
      const size_t base = arena.base_bytes(N, 1), slot = arena.host_lins.empty() ? 0 : arena.slot_stride();
      if (workspace >= base) return workspace - base >= slot || pages(slot) <= spare;
      if (use_paged_vmm) {
        const size_t total = slot > 0 ? (((base + 255) & ~size_t(255)) + slot) : base;
        return pages(total) <= spare;
      }
      return pages(base) + pages(slot) <= spare;
    };
    // fits(lo); 0: none.  An arena's kernel rows do not follow its rows (size_vision_arena's max_k: its blocks' widths).
    int lo = 0, hi = std::max(0, std::min(p->max_rows, vision_kernel_rows(size_vision_arena(p, 1, 1)) - class_rows));
    while (lo < hi) {
      const int mid = lo + (hi - lo + 1) / 2;
      if (fits(mid)) lo = mid;
      else hi = mid - 1;
    }
    *out_patches = lo;
    return 0;
  });
}

}  // namespace flyx::cuda

void flyx_seq::forget_hot() {
  if (dry) return;
  for (const flyx::cuda::KvBuf& b : kv)
    if (b.hot_tag) {
      CK(cudaMemsetAsync(b.hot_tag, 0xff, b.hot_tags * sizeof(int32_t), st));      // -1: no pair
      CK(cudaMemsetAsync(b.hot_claim, 0x7f, b.hot_tags * sizeof(int32_t), st));    // kHotFree
    }
}

// The highest floor of the rings of slots checkpointed on host (KvBuf::swa_ring, the MTP layer's too:
// window_ring_floor).  One keeps its first `sink` positions for good and the others in turn (KvRef::slot_of), of those
// the ring_hi - (ring - sink) latest, and since a restore or a snapshot's load the window before its position alone
// (ring_from).
int flyx_seq::rewind_floor() const {
  int64_t first = 0;
  for (size_t i = 0; i < kv.size(); ++i) {
    const flyx::cuda::KvBuf& b = kv[i];
    if (b.swa_ring) {
      const int64_t window = flyx::cuda::ring_window(b, m->states.kv[i]);
      first = std::max({first, flyx::cuda::window_ring_floor(ring_hi, b.ring, b.sink, window), int64_t(ring_from)});
    } else if (b.qsa_ckp_rows() > 0) {
      const flyx::cuda::QsaCache& qc = b.qsa;
      first = std::max(first, flyx::cuda::window_ring_floor(ring_hi, qc.sink + qc.tail, qc.sink, qc.exact_window + 1));
    }
  }
  for (const flyx::cuda::IndexBuf& ib : index_bufs)
    first = std::max(first, flyx::cuda::window_ring_floor(ring_hi, ib.raw_ring, 0, ib.group));
  return int(std::min<int64_t>(first, INT32_MAX));
}

bool flyx_seq::holds_position(int pos) const {
  if (!positional() || ring || rope_delta != 0 || pos <= 0 || pos > position) return false;
  return dring.holds(pos) && pos >= rewind_floor();
}

// The rows of a round launched now: the first at the position the host last read or past it (the
// rounds in flight move it on by at most their rows), the last at most their rows plus this round's further.
int flyx_seq::strata_phase(int rows) const {
  using namespace flyx::cuda;
  StrataPhaseFacts f;
  f.kv_method = kv_method;
  f.strata_from = strata_from;
  for (const KvBuf& kb : kv) {
    if (kb.paged_draft_id >= 0) {
      f.paged_copy = true;
      if (kb.kq != nullptr) f.paged_copy_bound = true;
    }
  }
  f.option_from = m->opt.kernels.strata_from;
  f.pageable_layers = !page_layers.empty();
  f.first = position;
  f.last = (long long)position + (long long)in_flight_rows() + rows - 1;
  return strata_phase_of(f);
}

namespace flyx::cuda {

// Where a round's copy is: in the pool for a round that reads only the copy, else at home in host memory, the
// stagings free for the caches; and what the round writes, and stages.  A round reading only the copy, with copies
// in host memory: their chunks planned for launches at committed prefix `anchor` (flyx_seq::plan_copies).
void copy_for(flyx_seq* s, int strata, int rows, int anchor) {
  const bool copy_only = strata == kStrataAll;
  if (copy_only && s->copy_ring > 0) s->plan_copies(anchor);
  const long long reach = (long long)s->position + s->in_flight_rows() + rows;
  // A round reading the caches stays inside their stagings (they reach auto's switch and the rows of the
  // rounds in flight past it, 4 x 16 rows: a wide round's up to 64 run alone, and a tree's only below the switch).
  if (!copy_only && s->stage_window > 0)
    for (const KvBuf& b : s->kv)
      if (b.vk && reach > b.staged_cap())
        throw std::logic_error("cuda: a round would read a cache past its staging");
  // A pooled copy can move once on entry to decode. Sampling ordinary layer visits misses that transfer.
  const bool meter = s->bus_bill && s->bus_bill->decoding() && s->copy_pooled && s->copy_dev != copy_only;
  if (meter) s->bus_bill->mark(s);
  s->copy_home(copy_only);
  if (meter) s->bus_bill->finish_copy_transition(s);
  s->copy_written(s->position);
  if (!copy_only) s->staged(int(std::min<long long>(reach, s->cap)));
}

namespace {

const flyx_stop_policy* set_stop_policy(flyx_seq* s, const flyx_plan* p, const flyx_gen_params* g) {
  flyx_stop_policy* slot = s->stop_host + (s->stop_slot++ % flyx_seq::kDraftSlots);
  const int max_buckets = std::min(FLYX_MAX_STOP_BUCKETS, int(p->checkpoints.size()));
  if (g && g->stop_policy) {
    *slot = *g->stop_policy;
    slot->n_buckets = std::clamp(slot->n_buckets, 1, std::max(1, max_buckets));
    for (int i = 0; i < slot->n_buckets; ++i) {
      const int cap = i < int(p->checkpoints.size()) ? std::min(p->checkpoints[size_t(i)], FLYX_MAX_ROWS) : FLYX_MAX_ROWS;
      slot->widths[i] = std::clamp(slot->widths[i], 0, cap);
    }
  } else {
    *slot = flyx_stop_policy{};
    slot->n_buckets = max_buckets;
    for (int i = 0; i < slot->n_buckets; ++i) slot->widths[i] = std::min(p->checkpoints[size_t(i)], FLYX_MAX_ROWS);
  }
  CK(cudaMemcpyAsync(s->stop_dev, slot, sizeof(flyx_stop_policy), cudaMemcpyHostToDevice, s->st));
  return slot;
}

// A drafted tree's calibration (flyx_gen_params::tree_calibration; null: the identity) into the device copy its
// selector_tree reads, through the ring of pinned slots: the same buffer whatever the values, so the round's graph
// replays without a capture, and a slot is free again by the time the ring comes back to it (set_drafts').
void set_tree_calibration(flyx_seq* s, const flyx_gen_params* g) {
  flyx_tree_calibration* slot = s->tree_cal_host + (s->tree_cal_slot++ % flyx_seq::kDraftSlots);
  if (g && g->tree_calibration) {
    *slot = *g->tree_calibration;
  } else {
    for (int d = 0; d < FLYX_MAX_ROWS; ++d) slot->a[d] = 1.f, slot->b[d] = 0.f;
  }
  CK(cudaMemcpyAsync(s->tree_cal_dev, slot, sizeof(flyx_tree_calibration), cudaMemcpyHostToDevice, s->st));
}

// Round r's parts that follow its rows (r->ps.rows): the strata phase, its copies, its graph's key and the hybrid's
// row classes, both of them where the device picks the rows an adaptive round verifies.
void shape_round(RoundPass* r, flyx_seq* s) {
  Pass& ps = r->ps;
  const flyx_plan* p = ps.p;
  const int rows = ps.rows;
  ps.strata = s->strata_phase(rows);
  // The host knows this prefix is committed even with rounds in flight. A code tile can be copied ahead
  // only when all its 16 positions precede the pass. The staging kernel reads the actual end from P.  Copies in host
  // memory are read in chunks planned at the prefix: its graph is captured again as the prefix moves on.
  const bool hosted = s->copy_ring > 0 && ps.strata == kStrataAll;
  r->prefix = hosted ? s->position / 16 * 16 : 0;
  copy_for(s, ps.strata, rows, r->prefix);
  r->key = std::make_pair(p, (ps.pen ? 2 : 0) | (ps.relaxed ? 4 : 0) | (ps.strata << 3) | (int(ps.choose) << 12));
  if (p->adaptive() && !r->device_stops) r->key.second |= 1 << 10;  // its graph is a whole round's, not the conditional
  if (ps.want_logprobs) r->key.second |= 1 << 11;                   // separate graph when logprobs kernels are present
  // A sequence that keeps its taps (flyx_seq::KeptTaps): the round keeps its rows', and one that drafts from the block
  // first runs the context step on the last chunk of min(FLYX_MAX_ROWS, rows) positions (settle_ahead: the rows before
  // them), a graph of the plan's whatever rows wait.
  if (s->kept_taps.taps) {
    ps.keeps_taps = true;
    ps.kept_rows = std::min(FLYX_MAX_ROWS, std::max(1, ps.rows));
    for (size_t i = 0; i < target_start(p); ++i)
      if (p->nodes[i].kind == FLYX_NODE_DRAFT && p->nodes[i].block == s->m->drafters.dflash_block()) ps.kept_chunks = 1;
  }
  if (s->m->cpu_workers()) {
    ensure_seq_hybrid_box(s->m, s);
    r->ps.v.b.hybrid_box = s->own.hybrid_box;
  }
  if (const HybridPool* pool = s->m->cpu_workers()) {
    // One revision read per row class so a round's graph key and its visits always agree:
    // bit 1 = whole-pair (gate|up + exact SiTU + down).
    r->hybrid_arm[0] = pool->revision(1);
    r->hybrid_arm[1] = pool->revision(kHybridTakeWideRows);
    const int classes = r->device_stops ? 3 : 1 << int(rows >= kHybridTakeWideRows);
    if (s->m->hybrid_down()) {
      ps.hybrid_down = uint8_t(int(HybridPool::down_arm(r->hybrid_arm[0])) |
                               int(HybridPool::down_arm(r->hybrid_arm[1])) << 1);
      r->key.second |= int(ps.hybrid_down & classes) << 8;
    }
  }
}

// A round of plan p on s, its parameters uploaded.
RoundPass round_pass(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  set_gen(s, g);  // the same for every width: switching widths uploads nothing
  set_drafts(s, g);
  if (p->tree) set_tree(s, p, g);
  if (p->drafted_tree) set_tree_calibration(s, g);
  const flyx_stop_policy* policy = p->adaptive() ? set_stop_policy(s, p, g) : nullptr;
  RoundPass r{Pass{p, s, p->width + 1, true, false, penalized(g)}, {}, 0};
  r.policy = policy;
  r.device_stops = adaptive_graph::can_stop(s, p);
  r.ps.relaxed = p->width > 0 && relaxed(g);
  r.ps.want_logprobs = g->want_logprobs != 0;
  r.ps.screen = p->has_draft && !r.ps.pen && !r.ps.relaxed && !r.ps.want_logprobs && r.ps.rows <= kHeadScreenRows;
  // A narrow round's head chooses the request's way alone (set_gen's G->temperature), a wide one's either way: its
  // 16 rows at a time would differ from its plan's count by more than kGraphHeadNodes.  Where a target's Q8_0 head is
  // held as planes (BackendOptions::head_screen), a round that screens it (Pass::screen) chooses either way too: its
  // one graph serves greedy and sampled requests alike, as seq_commit takes it ahead.
  if (r.ps.rows <= FLYX_MAX_ROWS && !(r.ps.screen && s->m->opt.head_screen))
    r.ps.choose = g->temperature > 0.f ? ChooseBy::sampled : ChooseBy::greedy;
  // A drafted chain round under the plain rule, of gated delta nets gdn_fold_layers takes, leaves their fold to the
  // next round (gdn_fold_due).
  r.ps.fold_ahead = s->m->opt.kernels.fold_ahead && p->has_draft && p->width > 0 && !p->tree && !r.ps.relaxed &&
                    s->gdn_layers && s->fold_side.st && gdn_fold_layers_take(s->gdn[0].replay.d);
  shape_round(&r, s);
  r.ps.v = rows_of(s);
  return r;
}

// Accumulates GraphSize across segments of a segmented round graph.
GraphSize add_graph_size(const GraphSize& a, const GraphSize& b) {
  GraphSize out;
  out.kernels = a.kernels + b.kernels;
  out.copies = a.copies + b.copies;
  out.sets = a.sets + b.sets;
  out.others = a.others + b.others;
  out.params_most = std::max(a.params_most, b.params_most);
  out.bytes = a.bytes + b.bytes;
  out.host_copies = a.host_copies + b.host_copies;
  out.forks = a.forks + b.forks;
  out.params_unknown = a.params_unknown + b.params_unknown;
  out.bodies = a.bodies + b.bodies;
  out.bodies_unknown = a.bodies_unknown + b.bodies_unknown;
  return out;
}

struct CapturedSegment {
  paged::DecodeDenseSegment plan{};
  Captured captured;  // non-null iff !plan.eager_cpu_mlp
  bool has_x_post = false;
  CapturedSegment() = default;
  CapturedSegment(CapturedSegment&& o) noexcept : plan(o.plan), has_x_post(o.has_x_post) {
    captured.graph = std::exchange(o.captured.graph, nullptr);
  }
  CapturedSegment& operator=(CapturedSegment&&) = delete;
};

// fold_ahead forks at begin == 0 and joins at i == target_start(p); disable it defensively if segment 0 does not
// cover target_start(p) so settle_fold(s) runs before segment 0 instead of dropping fold_left.
void adjust_segmented_fold_ahead(RoundPass* r, const std::vector<paged::DecodeDenseSegment>& segs) {
  if (r->ps.fold_ahead && (segs.empty() || segs[0].eager_cpu_mlp || target_start(r->ps.p) >= segs[0].end)) {
    r->ps.fold_ahead = false;
  }
}

// Dry segmented capture under DecodeDenseCaptureBindGuard (zero DMA, zero PassMark writes): captures every graphed
// segment in `plan_segs`, sums GraphSize across them, and restores all ring object baselines on scope exit.
bool capture_segmented_round(flyx_seq* s, const RoundPass& r,
                             const std::vector<paged::DecodeDenseSegment>& plan_segs,
                             std::vector<CapturedSegment>* out_segs, GraphSize* out_size,
                             bool load_kernels = false) {
  if (plan_segs.empty()) return false;
  auto* bm = const_cast<flyx_bmodel*>(s->m);
  paged::DecodeDenseCaptureBindGuard bind_guard(bm, bm->paged_streamed_dense_decode);
  std::vector<CapturedSegment> segs;
  segs.reserve(plan_segs.size());
  GraphSize total{};
  size_t graphed_segs = 0;
  size_t forked_segs = 0;
  ResState carry{};
  carry.x_cur = r.ps.v.b.x;
  bool started = false;
  for (const paged::DecodeDenseSegment& ps_seg : plan_segs) {
    if (ps_seg.acquire_block >= 0) bind_guard.bind_for_segment(ps_seg.acquire_block, ps_seg.ring_slot_step);
    CapturedSegment cs;
    cs.plan = ps_seg;
    if (ps_seg.eager_cpu_mlp) {
      cs.has_x_post = (carry.x_cur && carry.x_cur == r.ps.v.b.post_out);
      carry.x_staged = false;
      carry.x_staged_q8 = false;
      carry.x_staged_moe_q8 = false;
      carry.x_staged_moe_mins = false;
      carry.normed = nullptr;
      started = true;
      segs.push_back(std::move(cs));
      continue;
    }
    const bool ok = capture_graph(
        s->st,
        [&] {
          if (ps_seg.begin < ps_seg.end) forward_segment(r.ps, ps_seg.begin, ps_seg.end, r.prefix, &carry, started);
          if (ps_seg.copy_ring_tail) copy_ring(s);
        },
        &cs.captured.graph);
    if (!ok) return false;
    started = true;
    const GraphSize gs = graph_size(cs.captured.graph, s->m->graph_prices);
    ++graphed_segs;
    if (gs.forks > 0) ++forked_segs;
    total = add_graph_size(total, gs);
    if (load_kernels) load_graph_kernels(cs.captured.graph);
    segs.push_back(std::move(cs));
  }
  total.extra_graph_segs = graphed_segs > 1 ? graphed_segs - 1 : 0;
  total.extra_fork_segs = forked_segs > 1 ? forked_segs - 1 : 0;
  if (out_size) *out_size = total;
  if (out_segs) *out_segs = std::move(segs);
  return true;
}

// Atomically instantiates all graphed segments; destroys any already-instantiated execs if a later segment fails.
bool instantiate_segmented_round(std::vector<CapturedSegment>& captured_segs,
                                 std::vector<flyx_seq::RoundGraph::Segment>* out_execs, const flyx_bmodel* m) {
  std::vector<flyx_seq::RoundGraph::Segment> execs;
  execs.reserve(captured_segs.size());
  for (CapturedSegment& cs : captured_segs) {
    flyx_seq::RoundGraph::Segment seg;
    seg.begin = cs.plan.begin;
    seg.end = cs.plan.end;
    seg.acquire_block = cs.plan.acquire_block;
    seg.eager_cpu_mlp = cs.plan.eager_cpu_mlp;
    seg.has_x_post = cs.has_x_post;
    if (!seg.eager_cpu_mlp) {
      if (!instantiate(cs.captured, &seg.exec, m)) {
        for (auto& prev : execs) {
          if (prev.exec) {
            (void)cudaGraphExecDestroy(prev.exec);
            prev.exec = nullptr;
          }
        }
        return false;
      }
    }
    execs.push_back(seg);
  }
  *out_execs = std::move(execs);
  return true;
}

// A flat round's graph (r: a round as it runs, at one width).
GraphSize flat_round_graph_size(flyx_seq* s, const RoundPass& r) {
  if (!s->m->allows_graphs()) return {};
  if (s->m->paged_streamed_dense_decode || s->m->paged_any_cpu_dense_decode) {
    RoundPass seg_r = r;
    const std::vector<paged::DecodeDenseSegment> plan_segs = paged::decode_dense_plan_segments(s->m, r.ps.p, r.ps.rows);
    adjust_segmented_fold_ahead(&seg_r, plan_segs);
    GraphSize size{};
    if (!capture_segmented_round(s, seg_r, plan_segs, nullptr, &size, /*load_kernels=*/true)) return {};
    say_graph(s->m, "counted segmented round", seg_r.ps.rows, seg_r.key.second, size);
    return size;
  }
  Captured c;
  if (!capture_graph(s->st, [&] { forward(r.ps, r.prefix); copy_ring(s); }, &c.graph)) return {};
  const GraphSize size = graph_size(c.graph, s->m->graph_prices);
  load_graph_kernels(c.graph);  // its kernels' modules load with the model, not in the first request's rounds
  say_graph(s->m, "counted round", r.ps.rows, r.key.second, size);
  return size;
}

}  // namespace

GraphSize round_graph_size(flyx_plan* p, flyx_seq* s) {
  const flyx_gen_params greedy{};
  RoundPass r = round_pass(p, s, &greedy);
  r.ps.choose = ChooseBy::either;  // the most kernels, and the load's warm-up of both ways' (load_graph_kernels)
  if (s->m->hybrid_down()) r.ps.hybrid_down = 3;
#if CUDART_VERSION >= 12040
  if (adaptive_graph::can_stop(s, p)) {
    Captured c;
    GraphSize size{};
    if (adaptive_graph::capture(p, s, r, &c.graph, &size)) {
      load_graph_kernels(c.graph);
      say_graph(s->m, "counted adaptive round", p->width + 1, r.key.second, size);
      return size;
    }
  }
#endif
  // An adaptive plan's graph is its conditional graph, or none: where its rounds cannot stop on the device the core
  // launches fixed widths in its place (seq_stops_on_device), each counted as its own plan.
  if (p->adaptive()) return {};
  return flat_round_graph_size(s, r);
}

namespace {

// The round plans whose graphs a session is to hold ahead of its first round, the likeliest first: those the model's
// sessions ran, by how often.  Before any ran, all: the adaptive ones, the drafted trees, the lookups with the plain
// round, the drafted chains, the widest of each first.  None whose rounds run in its drafter's adaptive graph: the
// session keeps no room for its graph (subsuming_drafter), and the prewarm stops at the first graph without room.
std::vector<flyx_plan*> plans_ahead(flyx_seq* s) {
  std::vector<std::tuple<uint64_t, int, int, flyx_plan*>> order;  // rounds, kind, width
  {
    std::lock_guard<std::mutex> lock(s->m->graph_mu);
    for (const auto& [plan, g] : s->m->round_graphs) {
      if (plan->adaptive() && !adaptive_graph::can_stop(s, plan)) continue;
      if (subsuming_drafter(*s, plan) >= 0) continue;
      const int kind = plan->adaptive() ? 3 : plan->drafted_tree ? 2 : !plan->has_draft ? 1 : 0;
      order.emplace_back(g.rounds, kind, plan->width, const_cast<flyx_plan*>(plan));
    }
  }
  std::sort(order.begin(), order.end(), std::greater<>());
  std::vector<flyx_plan*> plans;
  for (const auto& [rounds, kind, width, plan] : order)
    if (rounds > 0 || std::get<0>(order.front()) == 0) plans.push_back(plan);
  return plans;
}

}  // namespace

bool prewarm_round_graph(flyx_seq* s) {
  if (!s || !s->m || s->capture_only || !s->session_id || !s->graphs || !s->m->rounds_capture(FLYX_ROUND_GRAPHS_OWN))
    return false;
  flyx_bmodel* m = s->m;
  if (m->skeleton != nullptr) return false;
  if (s->copies > 0 || s->copy_ring > 0 || !s->page_layers.empty() || m->paged_any_pageable_decode ||
      m->paged_streamed_dense_decode || m->paged_any_cpu_dense_decode)
    return false;
  if (m->paged && (!m->paged->has_plan() || m->paged->plan_phase() != 1u)) return false;
  if (device_lost()) return false;

  const std::vector<flyx_plan*> plans = plans_ahead(s);
  if (plans.empty()) return false;

  try {
    if (m->paged && m->paged->has_plan() && m->paged->plan_phase() == 1u) {
      paged::sync_paged_kv_pointers(m, s, /*materialize_draft=*/false, 1);
    }
    flyx_gen_params like{};  // choosing as the session's last round did
    if (s->last_choice == ChooseBy::sampled) like.temperature = 1.f;
    for (flyx_plan* p : plans) {
      if (s->has_page_exact(s->strata_phase(p->width + 1), p->width + 1)) continue;
      RoundPass r = round_pass(p, s, &like);
      if (s->graph.count(r.key)) continue;
      const uint64_t ggen = m->paged ? m->opened_epoch.load(std::memory_order_relaxed) : 0;
      const uint64_t flips = m->gather_flips.load(std::memory_order_acquire);  // ahead of the capture: plan_counted
      uint64_t direct_expert_epoch = 0;
      r.ps.direct_expert_epoch = &direct_expert_epoch;
      Captured c;
      GraphSize size{};
      bool captured = false;
      const bool use_cond = r.device_stops;
#if CUDART_VERSION >= 12040
      if (use_cond) {
        captured = adaptive_graph::capture(p, s, r, &c.graph, &size);
      } else
#endif
      {
        captured = capture_graph(s->st, [&] {
          forward(r.ps, r.prefix);
          copy_ring(s);
        }, &c.graph);
        if (captured) size = graph_size(c.graph, m->graph_prices);
      }
      if (!captured) continue;
      plan_counted(m, p, size.bytes, flips, r.ps.choose != ChooseBy::either,
                   size.extra_graph_segs, size.extra_fork_segs, size.forks);
      if (s->graph_held + size.bytes > active_graph_keep(*s)) return false;  // none gives way to one not run yet
      cudaGraphExec_t exec = nullptr;
      if (!instantiate(c, &exec, m)) continue;
      if (cudaGraphUpload(exec, s->st) != cudaSuccess) cudaGetLastError();
      flyx_seq::RoundGraph rg{};
      rg.exec = exec;
      rg.copy_prefix = r.prefix;
      rg.bytes = size.bytes;
      rg.gather_gen = ggen;
      rg.expert_base_epoch = direct_expert_epoch;
      rg.restart_gen = s->restart_gen;
      rg.layout_gen = m->layout_gen.load(std::memory_order_relaxed);
      s->graph.emplace(r.key, std::move(rg));
      s->graph_held += size.bytes;
      note_graph(s, size);
      say_graph(m, use_cond ? "prewarmed adaptive round" : "prewarmed round", r.ps.rows, r.key.second, size);
      return true;
    }
  } catch (const std::exception&) {
    cudaGetLastError();
  }
  return false;
}

int seq_stops_on_device(const flyx_seq* s, const flyx_plan* p) {
  return s && p && adaptive_graph::can_stop(s, p) ? 1 : 0;
}

static int validate_round(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (!s) return no_sequence("launch");
  if (!p || !g || p->m != s->m) return fail("launch: missing inputs or plan belongs to another model");
  if (p->phase != FLYX_PHASE_ROUND) return fail("not a round plan");
  // Decode rounds (and captured CUDA graphs) require fixed-VA resident/host_read pointers: never enter a decode
  // round while a prefill plan (phase 0) is active, or with migrated paged weights under any non-decode plan.
  if (s->m->paged && s->m->paged->has_plan()) {
    const uint32_t active_phase = s->m->paged->plan_phase();
    if (active_phase == 0u || (paged::has_paged_weights(s->m) && active_phase != 1u)) {
      return fail("launch: decode round refused because active resource plan phase is " +
                  std::to_string(active_phase) + " (expected phase 1 decode plan)");
    }
  }
  if (const int rc = refuse_unknown_state(s, "launch")) return rc;
  const int rows = p->width + 1;
  // A wide round's strata attention goes 16 rows at a time as a chain's rows (shift_params): a tree's rows past 16
  // read every position exactly.
  if (rows > FLYX_MAX_ROWS && p->tree && s->strata_phase(rows) != kStrataNone)
    return fail("a tree round of more than " + std::to_string(FLYX_MAX_ROWS) + " rows reads no strata copy");
  // Its strata attention's rows in the session's scratch (flyx_seq::check_strata_rows): refused here, before any graph
  // is captured for it, as a capture that failed would leave the session's later rounds without graphs.
  if (s->copies > 0 && s->strata_phase(rows) != kStrataNone && std::min(rows, FLYX_MAX_ROWS) > s->strata_rows)
    return fail("a round of " + std::to_string(rows) + " rows past its session's strata scratch (" +
                std::to_string(s->strata_rows) + " rows)");
  if (g->drafts && g->n_drafts > 0) {
    const int n = std::min(g->n_drafts, s->m->wide_rows - 1);
    if (g->drafts_at < 0 || g->drafts_at > s->oracle_cap - n) return fail("drafts outside the context");
    if (p->tree && !p->drafted_tree && g->parents)
      for (int i = 0; i < std::min(g->n_drafts, p->width); ++i)
        if (g->parents[i] < -1 || g->parents[i] >= i) return fail("tree: a draft's parent must come before it");
  }
  return guarded([&] {
    check_ple_io(s);
    return 0;
  });
}

// A round whose paged planes the live plan backs with neither device pages nor host reads (paged::paged_round_backed: an
// OWNER's planes under a plan published for another session) would address unmapped VA and lose the context: refused
// before submit_round changes anything of the sequence or queues any work.  Kept per plan publish (backing_epoch).
static int refuse_unbacked_round(flyx_seq* s, const char* what, int rows = 1) {
  std::string why;
  if (paged::paged_round_backed(s->m, s, &why, rows)) return 0;
  return guarded([&] { return fail(std::string(what) + ": " + why); });
}

// A sequence at position 0 with nothing in flight has no row behind it: no prompt pass ran, and its paged ShortConv
// windows that are resident or bound hold what was there before it.  A round's launch zeroes them first, on the
// sequence's stream: under a decode plan, after sync_paged_kv_pointers gave the windows their pointers.  A round
// alone (submit_round) and a round that shares its rows (launch_batch) both do.
static void zero_fresh_windows(flyx_seq* s) {
  if (s->position != 0 || !s->pending.empty()) return;
  for (const ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_obj_id < 0 || !sc.win) continue;
    const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
    if (win_bytes > 0 && s->m->paged->objects().device_range_resident_or_bound(sc.paged_obj_id, 0, win_bytes)) {
      CK(cudaMemsetAsync(sc.win, 0, win_bytes, s->st));
    }
  }
}

// A callback that fails after preflight is observed by ready/read, including when more
// than one valid round has already been submitted. Do not recheck the latch mid-batch.
// take_cold: a failure of the sequence's earlier rounds' cold experts fails this launch.  A batch's members leave it
// to read (launch_batch checked each before the first went out), which reports it after the rounds it belongs to.
static int submit_round(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  s->snap_pos = -1;  // rounds write the round slots
  int rows = 0;
  const int rc = guarded([&] {
    leave_lead(s);
    s->kept_state = true;  // the round writes rows from its position on, before read_result moves the position
    const int64_t est_round_end =
        int64_t(s->position) + int64_t(s->in_flight_rows()) + int64_t(std::max(p->width + 1, 1));
    // Load-time phase-2 startup probes (round_dispatch, graph_capture) can launch a decode round
    // on a fresh scratch sequence without a preceding prefill pass. Ensure direct KV/ShortConv
    // holds are mapped before the round touches their fixed VAs; seq_free releases them on exit.
    if (s->m->paged && s->m->paged->has_plan()) {
      if (s->m->paged->plan_phase() == 2u && !paged::has_paged_weights(s->m)) {
        // Under prefill_mu, as launch() maps them and seq_free's drain gives holds back: launch_serial_batch reaches
        // here with no other mapping, and the holds are the model's (PagedRuntime), not this sequence's.  No caller
        // holds prefill_mu here (launch released its own; the batch takes it later, after the expert page lock).
        std::lock_guard plock(s->m->prefill_mu);
        paged::ensure_direct_kv_mapped(s->m, s, s->st, est_round_end);
      } else if (s->m->paged->plan_phase() == 1u) {
        paged::ensure_active_paged_kv(s->m, s, est_round_end, s->st, /*lock_prefill=*/true);
        paged::sync_paged_kv_pointers(s->m, s, /*materialize_draft=*/true, p->width + 1);
        zero_fresh_windows(s);
      }
    }
    // A checkpoint's rings this round's rows would reach (a tree's: the plan's most) go to host memory ahead of it.
    late_before(s, std::max(p->width + 1, p->max_rows), true);
    if (!s->qsa_layers.empty()) {
      s->qsa_round_dirty = true;
      if (s->m->qsa_stage_held.load(std::memory_order_acquire) > 0) {
        std::lock_guard prefill_lock(s->m->prefill_mu);
        release_qsa_stage(s->m);
      }
    }
    const bool audit = s->bus_bill && s->bus_bill->launch(!p->adaptive());
    RoundPass r = round_pass(p, s, g);
    s->last_choice = g->temperature > 0.f ? ChooseBy::sampled : ChooseBy::greedy;
    const bool device_stops = r.device_stops;
    if (audit) r.ps.audit = s->bus_bill.get();
    const bool segmented = s->m->paged_streamed_dense_decode || s->m->paged_any_cpu_dense_decode;
    std::vector<paged::DecodeDenseSegment> plan_segs;
    if (segmented) {
      plan_segs = paged::decode_dense_plan_segments(s->m, p, r.ps.rows);
      adjust_segmented_fold_ahead(&r, plan_segs);
    }
    const Pass& ps = r.ps;
    const int64_t exact_round_end = int64_t(s->position) + int64_t(s->in_flight_rows()) + int64_t(ps.rows);
    ensure_seq_demand_buffers(s, exact_round_end, s->st);
    if (s->m->paged && s->m->paged->has_plan() && s->m->paged->plan_phase() == 1u) {
      paged::ensure_active_paged_kv(s->m, s, exact_round_end, s->st, /*lock_prefill=*/true);
    }
    settle_ahead(s, ps);
    if (!ps.fold_ahead) settle_fold(s);  // (a round that runs it: at its start)
    flyx::cuda::audit::step("round", 0, ps.rows);
    // Its MoE layers may ring the CPU's workers.
    auto wake = [&] {
      if (auto* pool = s->m->cpu_workers()) pool->wake();
    };
    wake();
    const auto& key = r.key;
    const int& prefix = r.prefix;
    // Exact reads over pageable K/V stage from pageable host memory via cudaMemcpyAsync (not capturable).
    // Steady-state strata rounds past device_positions always have ps.strata == kStrataAll and capture into graphs.
    // Streamed dense decode and CPU-MLP dense decode capture as segmented graphs around ring-acquire / eager-MLP cuts,
    // unless pageable cold experts, legacy pageable K/V layers, or core round_graphs disable graphs altogether.
    const bool page_exact = audit || s->has_page_exact(ps.strata, ps.rows) || s->m->paged_any_pageable_decode ||
                            (segmented && !s->page_layers.empty()) || !s->m->rounds_capture(FLYX_ROUND_GRAPHS_OWN);
    const uint64_t ggen = s->m->paged ? s->m->opened_epoch.load(std::memory_order_relaxed) : 0;
    auto it = page_exact ? s->graph.end() : s->graph.find(key);
    // A rewind may shorten the safe prefix. As it grows, recapture at most once per kCopyPrefixSpan positions per
    // graph so a long generation also benefits (and its copy chunks hold what its rounds read: CopyPlan).  A restart
    // since its capture, with a publish since (graph_restarted), captures it again too, as a relayout of paged weights
    // or K/V does.  The old graph goes once its launches are done: destroyed in flight, what it holds would stay the
    // driver's beside the new one's until they end.
    if (it != s->graph.end() &&
        (prefix < it->second.copy_prefix || prefix - it->second.copy_prefix >= kCopyPrefixSpan ||
         it->second.gather_gen != ggen || graph_restarted(s, it->second.restart_gen, it->second.layout_gen) ||
         (it->second.expert_base_epoch &&
          it->second.expert_base_epoch != s->m->expert_base_epoch.load(std::memory_order_relaxed)) ||
         (!it->second.segs.empty() != segmented))) {
      if (it->second.used > s->read_no) sync_stream(s);
      flyx_seq::RoundGraph old = std::move(it->second);
      s->graph_held -= old.bytes;
      s->graph.erase(it);
      it = s->graph.end();
      CK(old.destroy_checked());
    }
    auto record = [&] {
      forward(ps, prefix);
      copy_ring(s);
    };
    uint64_t direct_expert_epoch = 0;
    const bool missing = it == s->graph.end();
    // A capture that found no room waits kGraphRecent rounds before the next: the graphs it would take
    // the place of are by then ones the session ran lately, or not.
    if (it == s->graph.end() && !page_exact && s->graphs && s->seq_no >= s->graph_retry) {
      const uint64_t flips = s->m->gather_flips.load(std::memory_order_acquire);  // ahead of the capture: plan_counted
      r.ps.direct_expert_epoch = &direct_expert_epoch;
      bool failed = false;
      GraphSize size{};
      bool captured = false;
      // CUDA forbids host nodes (cudaLaunchHostFunc, used by pageable K/V gathers) inside conditional IF graph
      // bodies: an adaptive round that cannot stop on the device (launched as that changed) runs whole, captured as
      // any round.
      const bool use_cond = device_stops && !segmented;
      if (segmented) {
        std::vector<CapturedSegment> captured_segs;
        captured = capture_segmented_round(s, r, plan_segs, &captured_segs, &size);
        if (!captured) {
          failed = true;
        } else {
          plan_counted(const_cast<flyx_bmodel*>(s->m), p, size.bytes, flips, ps.choose != ChooseBy::either,
                       size.extra_graph_segs, size.extra_fork_segs, size.forks);
          if (!make_graph_room(s, size.bytes)) {
            s->graph_retry = s->seq_no + kGraphRecent;
            if (s->m->verbose && !s->graph_short)
              std::fprintf(stderr, "flyx-cuda: a round without its graph: %.2f MiB needed, %.2f of the session's "
                                   "%.2f held by graphs it ran lately\n", size.bytes / 1048576.0,
                           double(s->graph_held) / 1048576.0, active_graph_keep(*s) / 1048576.0);
            s->graph_short = true;
          } else {
            std::vector<flyx_seq::RoundGraph::Segment> execs;
            if (instantiate_segmented_round(captured_segs, &execs, s->m)) {
              flyx_seq::RoundGraph rg{};
              rg.segs = std::move(execs);
              rg.copy_prefix = prefix;
              rg.bytes = size.bytes;
              rg.gather_gen = ggen;
              rg.expert_base_epoch = direct_expert_epoch;
              rg.restart_gen = s->restart_gen;
              rg.layout_gen = s->m->layout_gen.load(std::memory_order_relaxed);
              it = s->graph.emplace(key, std::move(rg)).first;
              s->graph_held += size.bytes;
              note_graph(s, size);
              say_graph(s->m, "segmented round", ps.rows, key.second, size);
            } else {
              failed = true;
            }
          }
        }
      } else {
        cudaGraphExec_t exec = nullptr;
        Captured c;
#if CUDART_VERSION >= 12040
        if (use_cond) {
          captured = adaptive_graph::capture(p, s, r, &c.graph, &size);
        } else
#endif
        {
          captured = capture_graph(s->st, record, &c.graph);
          if (captured) size = graph_size(c.graph, s->m->graph_prices);
        }
        if (!captured) {
          failed = true;
        } else {
          plan_counted(const_cast<flyx_bmodel*>(s->m), p, size.bytes, flips, ps.choose != ChooseBy::either,
                       size.extra_graph_segs, size.extra_fork_segs, size.forks);
          if (!make_graph_room(s, size.bytes)) {
            s->graph_retry = s->seq_no + kGraphRecent;
            if (s->m->verbose && !s->graph_short)
              std::fprintf(stderr, "flyx-cuda: a round without its graph: %.2f MiB needed, %.2f of the session's "
                                   "%.2f held by graphs it ran lately\n", size.bytes / 1048576.0,
                           double(s->graph_held) / 1048576.0, active_graph_keep(*s) / 1048576.0);
            s->graph_short = true;
          } else if (instantiate(c, &exec, s->m)) {
            flyx_seq::RoundGraph rg{};
            rg.exec = exec;
            rg.copy_prefix = prefix;
            rg.bytes = size.bytes;
            rg.gather_gen = ggen;
            rg.expert_base_epoch = direct_expert_epoch;
            rg.restart_gen = s->restart_gen;
            rg.layout_gen = s->m->layout_gen.load(std::memory_order_relaxed);
            it = s->graph.emplace(key, std::move(rg)).first;
            s->graph_held += size.bytes;
            note_graph(s, size);
            say_graph(s->m, use_cond ? "adaptive round" : "round", ps.rows, key.second, size);
          } else {
            failed = true;
          }
        }
      }
      if (failed && use_cond) {
        // This round eagerly and whole (below); seq_stops_on_device says 0 from here, so the core's next rounds
        // are fixed widths.
        s->stop_graph_failed = true;
        if (s->m->verbose)
          std::fprintf(stderr, "flyx-cuda: adaptive graph capture failed, running fixed widths in its place\n");
      } else if (failed) {
        s->graphs = false;
        if (s->m->verbose) std::fprintf(stderr, "flyx-cuda: graph capture failed, running rounds eagerly\n");
      }
    }
    {
      paged::ExpertCacheTurn turn(s->m, s->st);
      if (it != s->graph.end()) {
        if (it->second.segs.empty()) {
          CK(cudaGraphLaunch(it->second.exec, s->st));
        } else {
          auto* bm = const_cast<flyx_bmodel*>(s->m);
          paged::DecodeDenseRoundGuard dense_ring_guard(bm, p, 0, p->nodes.size(), s->st,
                                                        s->m->paged_streamed_dense_decode);
          for (const flyx_seq::RoundGraph::Segment& seg : it->second.segs) {
            if (seg.acquire_block >= 0) {
              paged::decode_dense_acquire(bm, seg.acquire_block, s->st);
              if (paged::decode_dense_in_fallback(bm)) {
                throw std::logic_error("cuda: segmented decode dense ring entered unexpected fallback slot");
              }
            }
            if (seg.eager_cpu_mlp) {
              const auto& mlp = block<MlpBlock>(s->m, p->nodes[seg.begin].block);
              float* const x_ptr = seg.has_x_post ? ps.v.b.post_out : ps.v.b.x;
              paged::execute_dense_cpu_mlp(bm, mlp, x_ptr, ps.rows, ps.v.b.h, ps.v.L);
            } else {
              CK(cudaGraphLaunch(seg.exec, s->st));
            }
          }
          dense_ring_guard.finish();
        }
        it->second.used = s->seq_no + 1;
        ++s->graph_stats.from_graph;
      } else {
        record();
        ++s->graph_stats.without_graph;
      }
    }
    own_entry(s, 'R', ps.rows, ps.want_logprobs);
    if (ps.keeps_taps) s->kept_taps.span = (ps.kept_chunks > 0 ? 0 : s->kept_taps.span) + ps.rows;
    s->fold_due = ps.fold_ahead;
    if (s->session_id) plan_ran(s->m, p);
    if (s->bus_bill) s->bus_bill->submitted(ps);
    s->update_write_hi();
    CK(cudaGetLastError());
    rows = ps.rows;
    return 0;
  });
  // The round is out and in the sequence's accounts: what fails beside it is not the round's (late_copy asks again).
  if (rc == 0) (void)guarded([&] {
    late_ahead(s, rows);
    return 0;
  });
  return rc;
}

int launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  if (!s) return no_sequence("launch");
  s->ple_prefetch.end_prefill();
  std::shared_lock residency(s->m->residency_mu);
  s->m->residency_barrier.store(nullptr);
  if (const int rc = validate_round(p, s, g)) return rc;
  // During load-time VA reservation (phase 2, before the decode resource plan's publish pins resident decode KV),
  // calibration/startup-probe sequences that launch a decode round directly (e.g. startup_measure_graph_capture,
  // round_dispatch) have ObjectTable-bound KV/ShortConv fixed VAs with no physical pages yet: map them directly
  // for the probe sequence (released on seq_free).
  const int round_rows = std::max(p->width + 1, 1);
  const int64_t active_end = int64_t(s->position) + int64_t(s->in_flight_rows()) + int64_t(round_rows);
  if (s->m->paged && (s->m->paged->plan_phase() == 2u || s->m->paged->plan_phase() == 3u)) {
    try {
      std::lock_guard plock(s->m->prefill_mu);
      paged::ensure_direct_kv_mapped(s->m, s, s->st, active_end);
    } catch (const std::exception& e) {
      return fail_exception(e, "launch: ");
    }
  } else if (s->m->paged && s->m->paged->has_plan() && s->m->paged->plan_phase() == 1u) {
    try {
      paged::ensure_active_paged_kv(s->m, s, active_end, s->st, /*lock_prefill=*/true);
    } catch (const std::exception& e) {
      return fail_exception(e, "launch: ");
    }
  }
  try {
    ensure_seq_demand_buffers(s, active_end, s->st);
  } catch (const std::exception& e) {
    return fail_exception(e, "launch: ");
  }
  if (const int rc = refuse_unbacked_round(s, "launch", round_rows)) return rc;
  return submit_round(p, s, g);
}

// ---- rounds of several sequences ---------------------------------------------------------------------
// Two round plans that run the same nodes after their drafting, by the same implementations (accept takes each
// plan's own width).
bool same_target(const flyx_plan* a, const flyx_plan* b) {
  size_t i = target_start(a), j = target_start(b);
  if (a->nodes.size() - i != b->nodes.size() - j) return false;
  for (; i < a->nodes.size(); ++i, ++j) {
    const flyx_node &x = a->nodes[i], &y = b->nodes[j];
    if (x.kind != y.kind || x.block != y.block || (x.kind != FLYX_NODE_ACCEPT && x.arg0 != y.arg0) ||
        a->impl[i] != b->impl[j])
      return false;
  }
  return true;
}

namespace {

// The class of a round plan's target among the model's round plans: the plans whose rounds run the same nodes after
// their drafting (same_target) share one number, which no later plan is given once they are freed.  0: a plan the
// model keeps no count of.
int target_class(flyx_bmodel* m, const flyx_plan* p) {
  std::lock_guard<std::mutex> lock(m->graph_mu);
  const auto it = m->round_graphs.find(p);
  if (it == m->round_graphs.end()) return 0;
  if (!it->second.target) {
    for (const auto& [q, g] : m->round_graphs)
      if (g.target && same_target(q, p)) {
        it->second.target = g.target;
        break;
      }
    if (!it->second.target) it->second.target = ++m->targets;
  }
  return it->second.target;
}

// A sequence's slice of the batch's rows, from row `first`; the scratch buffers (attention partials, the GEMM
// staging) are shared, as one sequence's kernels at a time use them.
RowView slice(const RowView& v, const flyx_bmodel* m, int first) {
  const RowNeeds& n = m->need;
  const size_t r = size_t(first), H = size_t(m->hidden);
  RowView s = v;
  s.b.tokens += r;
  s.b.choice += r;
  s.b.x += r * H;
  s.b.h += r * H;
  s.b.proj += r * size_t(v.ld_proj);
  s.b.act += r * size_t(v.ld_act);
  s.b.gdn_o += r * size_t(n.gdn_o);
  s.b.qbuf += r * size_t(n.q);
  if (s.b.feats) s.b.feats += r * size_t(v.ld_feats);
  if (s.b.cx) s.b.cx += r * size_t(n.cx);
  if (s.b.ckv) s.b.ckv += r * size_t(v.ld_ckv);
  if (s.b.mcat) s.b.mcat += r * 2 * H;
  if (s.b.mx) s.b.mx += r * H;
  if (s.b.mhn) s.b.mhn += r * H;
  if (s.b.lora) s.b.lora += r * size_t(n.lora);
  if (s.b.pli) s.b.pli += r * size_t(n.per_layer);
  if (s.b.hc_wide) {  // a stack of hyper-connections: its wide residual, the mixes' norms and injections
    const size_t W = size_t(n.hc_streams) * H;
    s.b.hc_wide += r * W;
    s.b.hc_norm += r * W;
    s.b.hc_inject += r * size_t(n.hc_streams);
  }
  s.logits += r * size_t(m->vocab);
  return s;
}

// batch_fault_for_test's point: the next round of several sequences that comes to it fails there, once, as a driver
// call refused there would.
std::atomic<int> g_batch_fault{kBatchFaultNone};
void batch_fault(int point) {
  if (g_batch_fault.load(std::memory_order_relaxed) != point) return;  // (a load, as every round asks)
  int armed = point;
  if (g_batch_fault.compare_exchange_strong(armed, kBatchFaultNone, std::memory_order_relaxed))
    ck(cudaErrorLaunchOutOfResources, "launch_batch (batch_fault_for_test)");
}

}  // namespace

void batch_fault_for_test(int point) { g_batch_fault.store(point, std::memory_order_relaxed); }

int launch_batch(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens,
                 int32_t n) {
  if (!plans || !seqs || !gens || n < 1) return fail("launch_batch: invalid batch");
  // (the round's tables and its graphs' keys hold that many sequences; the engine plans no batch of more)
  if (n > FLYX_MAX_ROWS) return fail("launch_batch: more than FLYX_MAX_ROWS sequences");
  for (int i = 0; i < n; ++i) {
    if (!seqs[i]) return no_sequence("launch_batch");
    if (!plans[i] || seqs[i]->m != plans[i]->m) return fail("launch_batch: invalid plan");
  }
  if (n == 1) return launch(plans[0], seqs[0], gens[0]);
  for (int i = 0; i < n; ++i) seqs[i]->ple_prefetch.end_prefill();
  flyx_bmodel* m = seqs[0]->m;
  std::shared_lock residency(m->residency_mu);
  m->residency_barrier.store(nullptr);
  // Each member's paged K/V and Strata draft pointers bound under the decode plan before anything reads them
  // (shares_round asks each sequence's strata_phase, which its draft's pointers decide); its Strata scratch sized by
  // its own rows, as its own round's (submit_round) and its strata attention in a batch's (check_strata_rows) are.
  // An OWNER's planes the live plan lays out otherwise throw (bind_kv.cpp require_own_planes), as a CUDA failure
  // does: the C ABI's error, before any member's round goes out.
  const bool decode_plan = m->paged && m->paged->has_plan() && m->paged->plan_phase() == 1u;
  if (decode_plan) {
    // Every member's planes grown to its round's rows (a decode plan backs them as the position comes to them:
    // ensure_active_paged_kv) and backed, before any member's sync, which materializes its Strata draft from them.
    for (int i = 0; i < n; ++i) {
      if (seqs[i]->m != m || plans[i]->phase != FLYX_PHASE_ROUND) continue;
      const int r_rows = std::max(plans[i]->width + 1, 1);
      const int64_t r_end = int64_t(seqs[i]->position) + int64_t(seqs[i]->in_flight_rows()) + int64_t(r_rows);
      if (const int rc = guarded([&] {
            return paged::ensure_active_paged_kv(m, seqs[i], r_end, seqs[i]->st, /*lock_prefill=*/true), 0;
          }))
        return rc;
      if (const int rc = refuse_unbacked_round(seqs[i], "launch_batch", r_rows)) return rc;
    }
    if (const int rc = guarded([&] {
          for (int i = 0; i < n; ++i)
            if (seqs[i]->m == m && plans[i]->phase == FLYX_PHASE_ROUND)
              paged::sync_paged_kv_pointers(m, seqs[i], /*materialize_draft=*/true, plans[i]->width + 1);
          return 0;
        }))
      return rc;
  }
  // A model without batched rounds (no BatchRounds) submits on each sequence's stream, and the rounds of a plan that
  // computes experts or a dense MLP on the CPU or stages experts from pageable memory (a sequence's own round's work,
  // on its own stream) or streams dense weights (it copies them a layer ahead from the host on every round) run one
  // after the other too, as do the rounds that share none (shares_round: the model's stack, or run_batch's own
  // blocks).
  const bool serial = !m->batch || m->paged_any_cpu_decode || m->paged_any_pageable_decode ||
                      m->paged_streamed_dense_decode || m->paged_any_cpu_dense_decode ||
                      !shares_round(plans, seqs, gens, n);
  // One by one, submit_round maps a load-time sequence's planes itself (phase 2, no paged weights) before its round.
  const bool maps_direct = serial && m->paged && m->paged->has_plan() && m->paged->plan_phase() == 2u &&
                           !paged::has_paged_weights(m);
  auto validate = [&](int i) {
    if (plans[i]->phase != FLYX_PHASE_ROUND || seqs[i]->m != m)
      return fail("launch_batch: round plans of the sequences' model");
    for (int j = 0; j < i; ++j)
      if (seqs[j] == seqs[i]) return fail("launch_batch: a sequence twice");
    if (const int rc = validate_round(plans[i], seqs[i], gens[i])) return rc;
    const int r_rows = std::max(plans[i]->width + 1, 1);
    const int64_t r_end = int64_t(seqs[i]->position) + int64_t(seqs[i]->in_flight_rows()) + int64_t(r_rows);
    if (const int rc = guarded([&] {
          ensure_seq_demand_buffers(seqs[i], r_end, seqs[i]->st);
          return 0;
        }))
      return rc;
    // Every member's planes backed before the first member's round goes out (under a decode plan: above, before the
    // members' sync).
    return (maps_direct || decode_plan) ? 0 : refuse_unbacked_round(seqs[i], "launch_batch", r_rows);
  };
  if (serial)
    return launch_serial_batch(
        n, validate,
        [&](int i) {
          if (const int rc = i > 0 ? guarded([] { return batch_fault(kBatchFaultSerial), 0; }) : 0) return rc;
          return submit_round(plans[i], seqs[i], gens[i]);
        },
        [&](int i) { seqs[i]->keep_failed_launch(g_error); });
  int rows = 0;
  for (int i = 0; i < n; ++i) {
    if (const int rc = validate(i)) return rc;
    rows += plans[i]->width + 1;
  }
  // Canonicalize sequence order by pointer so equivalent batches share one cached graph regardless of caller order.
  int ord[FLYX_MAX_ROWS];
  for (int i = 0; i < n; ++i) ord[i] = i;
  std::sort(ord, ord + n, [&](int a, int b) { return uintptr_t(seqs[a]) < uintptr_t(seqs[b]); });

  BatchRounds& B = *m->batch;
  bool any_qsa = false;
  for (int i = 0; i < n; ++i) any_qsa = any_qsa || !seqs[ord[i]]->qsa_layers.empty();
  // Whether this round is out on the batch's stream: once its launches there begin (a first launch that is refused
  // counts too: an error does not say how far the launches came; a graph of the whole round that is refused launched
  // nothing and leaves it unset).  A failure before that refuses the batch: nothing of the round ran, and the caller
  // launches its rounds one by one (what went out ahead of it writes no sequence's state: on the sequences' own
  // streams their requests' parameters, their prefixes' copies and the zeros of the windows of a sequence with no row
  // yet, which a round of each alone sends again, and the context step on the taps their rounds kept (settle_kept),
  // whose rows are the ones a round of each alone writes; on the batch's stream the round's tables, the model's).
  // From then on a failure is its sequences' own (below).
  bool out = false;
  const int rc = guarded([&] {
    if (any_qsa) {
      for (int i = 0; i < n; ++i)
        if (!seqs[ord[i]]->qsa_layers.empty()) seqs[ord[i]]->qsa_round_dirty = true;
      if (m->qsa_stage_held.load(std::memory_order_acquire) > 0) {
        std::lock_guard prefill_lock(m->prefill_mu);
        release_qsa_stage(m);
      }
    }
    std::lock_guard<std::mutex> lock(B.mu);
    flyx_seq* lead = seqs[ord[0]];
    BatchPass bp;
    bp.rows = rows;
    bp.v.b = lead->own;
    bp.v.logits = lead->logits;
    bp.v.ld_proj = m->need.proj;
    bp.v.ld_act = m->need.act;
    bp.v.ld_feats = m->need.feats;
    bp.v.ld_ckv = m->need.ckv;
    bp.v.L = Launch{B.st, &lead->own.scratch, &m->opt.kernels, nullptr, &B.side};
    bp.v.L.round_rows = true;
    BatchKey key;
    key.n = n;
    bool any_page_exact = false;
    for (int i = 0, at = 0; i < n; ++i) {
      const int idx = ord[i];
      flyx_seq* s = seqs[idx];
      s->kept_state = true;  // as submit_round: the round writes rows from its position on
      if (decode_plan) zero_fresh_windows(s);  // (as submit_round too: after the members' sync above)
      if (s->bus_bill) s->bus_bill->launch(false);
      const int seq_rows = plans[idx]->width + 1;
      const int strata = s->strata_phase(seq_rows);
      if (s->has_page_exact(strata, seq_rows)) any_page_exact = true;
      s->snap_pos = -1;  // rounds write the round slots
      set_gen(s, gens[idx]);
      set_drafts(s, gens[idx]);
      // A batch's graph is the same for every launch of its key: its copy chunks are planned at the start of the
      // sequence's span of positions, which the key holds (copy_epoch below).
      const int copy_epoch = s->copy_ring > 0 && strata == kStrataAll ? s->position / kCopyPrefixSpan : -1;
      copy_for(s, strata, seq_rows, copy_epoch < 0 ? 0 : copy_epoch * kCopyPrefixSpan);  // on the sequence's stream, before the batch's waits
      late_before(s, seq_rows, true);  // (a checkpoint's rings these rows would reach: ahead too)
      settle_kept(s);  // the round's context step writes its rows, after every row before them
      settle_fold(s);  // its gated delta nets start from its last round's state
      // The batch's stream after everything on the sequence's (its rounds in flight, the uploads above).
      CK(cudaEventRecord(s->ready_ev, s->st));
      CK(cudaStreamWaitEvent(B.st, s->ready_ev, 0));
      Pass ps{plans[idx], s, seq_rows, true, false, penalized(gens[idx])};
      ps.strata = strata;
      ps.want_logprobs = gens[idx]->want_logprobs != 0;
      ps.v = slice(bp.v, m, at);
      bp.seq.push_back(ps);
      bp.first.push_back(at);
      at += ps.rows;
      key.seqs[i] = {uintptr_t(s), uintptr_t(plans[idx]),
                     (ps.want_logprobs ? 1 : 0) | (ps.pen ? 2 : 0) | (ps.strata << 2) | (s->copy_dev ? 16 : 0) |
                         ((copy_epoch + 1) << 5)};
    }
    seq_tables(B, &bp);  // (a stack of relative-position attention: its sequences' tables, ahead of the round)
    ++B.launched;
    B.rows += rows;
    B.sequences += n;
    // A stack whose rows' pass launches nothing of a sequence's own (its tables give every such kernel one launch
    // for all the rows): that pass is a graph of its own, kept by the lead sequence (whose buffers hold the rows),
    // the rows and the plans' target, whichever sequences the rows are; what is launched on the sequences' own
    // state (their drafting and their rows' tokens before, their choice, accept, commit and context after) is
    // launched around it.
    // Kept for other sequences, it serves these where their caches pick the same kernels (BatchRounds::seq_kernels).
    const SharedStack* stack = B.stack;
    const bool one_launch = stack && stack->one_launch && stack->one_launch(bp);
    bool rows_only = one_launch && !any_page_exact && rows_apart(plans[ord[0]], *stack);
    const int target = rows_only ? target_class(m, plans[ord[0]]) : 0;
    rows_only = target > 0;
    const int holders = rows_only ? 1 : n;  // the sequences in whose rooms the graph is held
    if (rows_only) {
      key = BatchKey{};
      key.n = 1;
      key.rows = rows;
      key.target = target;
      key.seqs[0].seq = uintptr_t(lead);
    }
    DraftGroups drafted{};  // (the round's drafting, where this launch runs it)
    // A std::logic_error the rows' pass threw while it was recorded as their graph (BatchPass::own_launch: a launch
    // of a sequence's own where SharedStack::one_launch said none): the round's error once capture_graph has ended
    // the capture, not a refused capture.
    std::exception_ptr own_launch_error;
    auto record = [&] {
      if (rows_only) {
        try {
          run_batch(bp, kBatchRows);
        } catch (const std::logic_error&) {
          own_launch_error = std::current_exception();
          throw;
        }
        return;
      }
      drafted = run_batch(bp);
      for (int i = 0; i < n; ++i) copy_ring(seqs[ord[i]], B.st);
    };
    // A plain MoE model's rounds share one launch with experts off the device (batch_takes): on a layer with a live
    // expert cache, what the round launches on the batch's stream follows the last other stream's turn, as a round
    // alone does (submit_round), in turns of the round's own (paged::ExpertCacheTurn): its sequences' drafting and
    // tokens ahead of the rows here, then the rows and what follows them.  The round graphs' books (graph_mu, before
    // the cache's mutex in the lock order) and the capture, which launches nothing, are kept between the two.
    if (rows_only) {
      paged::ExpertCacheTurn cache_turn(m, B.st);
      out = true;  // (each sequence's drafting and its rows' tokens, ahead of the rows)
      drafted = run_batch(bp, kBatchBefore);
    }
    const uint64_t ggen = m->paged ? m->opened_epoch.load(std::memory_order_relaxed) : 0;
    auto it = any_page_exact ? B.graphs.end() : B.graphs.find(key);
    if (it != B.graphs.end()) {
      // A member restarted since its capture with a publish since (graph_restarted), or paged weights or K/V moved
      // (gather_gen / expert_base_epoch):
      // drop and capture again, as submit_round does for solo rounds.  (A graph of rows alone: one made of other
      // kernels than these rows' too, BatchRounds::seq_kernels; its members are its holders.)
      bool stale = it->second.gather_gen != ggen ||
                   (it->second.expert_base_epoch &&
                    it->second.expert_base_epoch != m->expert_base_epoch.load(std::memory_order_relaxed)) ||
                   (rows_only && it->second.kernels != B.seq_kernels);
      for (int i = 0; i < holders && !stale; ++i)
        stale = graph_restarted(seqs[ord[i]], it->second.restart_gen[i], it->second.layout_gen);
      if (stale) {
        bool synced = false;
        drop_batch_graph(B, it, &synced);
        it = B.graphs.end();
      }
    }
    if (it == B.graphs.end() && !any_page_exact && B.graphs_ok && m->rounds_capture(FLYX_ROUND_GRAPHS_BATCH) &&
        !m->paged_any_pageable_decode && !m->paged_streamed_dense_decode && !m->paged_any_cpu_dense_decode) {
      // Only capture once a batch key repeats enough to amortize graph instantiation cost.
      if (B.hits.size() >= BatchRounds::kMaxHitEntries && B.hits.find(key) == B.hits.end()) B.hits.clear();
      const uint32_t seen = ++B.hits[key];
      if (seen >= (rows_only ? BatchRounds::kRowsGraphWarmHits : BatchRounds::kGraphWarmHits)) {
        B.hits.erase(key);
        ++B.captured;
        Captured c;
        cudaGraphExec_t exec = nullptr;
        std::vector<flyx_seq*> members;
        for (int i = 0; i < holders; ++i) members.push_back(seqs[ord[i]]);
        bp.rows_graph = rows_only;  // (BatchPass::own_launch)
        uint64_t direct_expert_epoch = 0;
        bp.direct_expert_epoch = &direct_expert_epoch;
        const bool ok = capture_graph(B.st, record, &c.graph);
        bp.direct_expert_epoch = nullptr;
        const GraphSize size = ok ? graph_size(c.graph, m->graph_prices) : GraphSize{};
        bp.rows_graph = false;
        if (own_launch_error) std::rethrow_exception(own_launch_error);
        // A share of what it takes in each sequence's room for graphs; no room: this batch without
        // (it comes its warm hits more before the next capture).
        const size_t share = (size.bytes + size_t(holders) - 1) / size_t(holders);
        const bool room = ok && make_batch_room(B, members.data(), holders, share);
        if (room && B.graphs.size() >= BatchRounds::kMaxGraphs) {  // before the new one is made: nothing to leak
          auto victim = B.graphs.begin();
          for (auto g = B.graphs.begin(); g != B.graphs.end(); ++g)
            if (g->second.used < victim->second.used) victim = g;
          bool synced = false;
          drop_batch_graph(B, victim, &synced);
        }
        if (room && instantiate(c, &exec, m)) {
          BatchRounds::CachedGraph cg;
          cg.exec = exec;
          cg.used = uint64_t(B.launched);
          cg.share = share;
          for (int i = 0; i < holders; ++i) cg.restart_gen[i] = seqs[ord[i]]->restart_gen;
          cg.layout_gen = m->layout_gen.load(std::memory_order_relaxed);
          cg.gather_gen = ggen;
          cg.expert_base_epoch = direct_expert_epoch;
          cg.drafted = drafted;
          if (rows_only) cg.kernels = B.seq_kernels;
          it = B.graphs.emplace(key, cg).first;
          for (flyx_seq* s : members) {
            s->graph_held += share;
            note_graph(s, size);
          }
          say_graph(m, rows_only ? "batch rows" : "batch round", rows, 0, size);
        } else if (!ok || room) {  // refused (no room: this batch without)
          B.graphs_ok = false;
          if (m->verbose) std::fprintf(stderr, "flyx-cuda: batch graph capture failed, running batches eagerly\n");
        }
      }
    }
    {
      paged::ExpertCacheTurn cache_turn(m, B.st);
      if (it != B.graphs.end()) {
        it->second.used = uint64_t(B.launched);
        for (int i = 0; i < holders; ++i) it->second.ran[i] = seqs[ord[i]]->seq_no + 1;  // the seq_no this launch takes
        batch_fault(kBatchFaultRows);
        CK(cudaGraphLaunch(it->second.exec, B.st));  // (refused, it launched nothing)
      } else {
        out = true;  // (kernel by kernel: out once its launches begin, whichever of them fails)
        batch_fault(kBatchFaultRows);
        record();
      }
      out = true;
      if (rows_only) {
        run_batch(bp, kBatchAfter);
        batch_fault(kBatchFaultOwn);
        for (int i = 0; i < n; ++i) copy_ring(seqs[ord[i]], B.st);
      }
    }
    if (it != B.graphs.end()) ++B.graphed;
    if (stack && stack->one_launch && !one_launch) ++B.by_sequence;
    // (a graph of the whole round holds its capture's drafting)
    if (it != B.graphs.end() && !rows_only) drafted = it->second.drafted;
    B.draft_seqs += drafted.seqs;
    for (int i = 0; i < n; ++i) {
      auto& stats = seqs[i]->graph_stats;
      ++(it != B.graphs.end() ? stats.from_graph : stats.without_graph);
    }
    // The round's events, every driver call of them ahead of the sequences' accounts of the round: a round is each
    // sequence's to read, or (a failure up to the last of these calls) no sequence's.
    batch_fault(kBatchFaultDone);
    CK(cudaEventRecord(B.done, B.st));
    for (int i = 0; i < n; ++i) {
      flyx_seq* s = seqs[ord[i]];
      CK(cudaEventRecord(s->ev[(s->seq_no + 1) % kRing], B.st));  // (the entry's, at the seq_no it takes below)
      CK(cudaStreamWaitEvent(s->st, B.done, 0));  // what the sequence does next, after this round
    }
    CK(cudaGetLastError());
    // No driver call and no launch from here: the accounts are the host's alone (the entry's place among those to
    // read, which may allocate, comes first for each sequence).
    for (int i = 0; i < n; ++i) {
      flyx_seq* s = seqs[ord[i]];
      const auto& phase = bp.seq[size_t(i)];
      s->pending.push_back({'R', phase.rows, phase.want_logprobs});
      ++s->seq_no;
      s->shared_round = B.launched;  // (its head's rows: among the round's, in the lead's logits)
      s->shared_first = bp.first[size_t(i)];
      s->shared_rows = phase.rows;
      if (s->bus_bill) s->bus_bill->submitted(phase);
      s->update_write_hi();
    }
    B.last_lead = lead;
    return 0;
  });
  if (rc == 0) {
    // As submit_round's: the round is out and in every sequence's accounts.
    (void)guarded([&] {
      for (int i = 0; i < n; ++i) late_ahead(seqs[i], plans[i]->width + 1);
      return 0;
    });
    return 0;
  }
  if (!out) return rc;
  // The round failed with work of it out on the batch's stream: some of its sequences may have committed it on the
  // device, and none has it in its accounts.  A batch refused now would be launched again sequence by sequence on
  // top of that, so the failure is each sequence's own, as a serial batch's member's is (launch_serial_batch): its
  // read reports it after its rounds before, and its state is unknown past its position until a rewind, a restore
  // or a snapshot load recovers it (validate_round refuses its rounds till then).  Nothing of the round still runs
  // when a sequence recovers where fail_exception waited for the device or found it lost; a device short of memory
  // can refuse that wait (context_failed), and work of the round may then still run on the batch's streams.
  for (int i = 0; i < n; ++i) {
    seqs[i]->keep_failed_launch(g_error);
    seqs[i]->unread_dropped = true;
  }
  return 0;
}

int read_result(flyx_seq* s, flyx_round_result* out) {
  if (!s) return no_sequence("read");
  return guarded([&] {
    check_ple_io(s);
    if (s->failed_launch_due()) return fail(std::exchange(s->failed_launch, std::string()));
    if (s->pending.empty()) return fail("no round in flight");
    const unsigned long long seq = s->read_no + 1;
    if (s->pending.front().kind == 'R')
      wait_round(s, s->ev[seq % kRing]);
    else if (s->m->opt.wait == WaitMode::spin)
      CK(cudaEventSynchronize(s->ev[seq % kRing]));
    else
      poll_event(s->ev[seq % kRing], 0);
    check_ple_io(s);
    *out = s->ring_host[seq % kRing];
    if (out->seq_no != seq) return fail("ring entry out of order (" + std::to_string(out->seq_no) + ")");
    s->read_no = seq;
    const char kind = s->pending.front().kind;
    const int rows = s->pending.front().rows;
    const bool had_lp = s->pending.front().want_logprobs;
    const size_t lp_slot = size_t(seq % kRing);
    if (had_lp) {
      s->lp_ring_seq[lp_slot] = seq;
      s->lp_ring_n[lp_slot] = out->n_tokens;
    } else {
      s->lp_ring_seq[lp_slot] = 0;
      s->lp_ring_n[lp_slot] = 0;
    }
    // A round writes its rows from the position it started at (its accepted ones, then the rest), stopped or not.
    if (kind == 'R') s->ring_hi = std::max(s->ring_hi, out->position - out->n_tokens + rows);
    s->pending.pop_front();
    if (kind == 'R' && s->bus_bill) s->bus_bill->committed(out->position, out->n_tokens);
    if (kind == 'R' && out->n_tokens > 0) {
      s->round_kept += 0.125 * (out->n_tokens - s->round_kept);
      s->drain_page_host(seq, out->position, out->n_tokens);
      s->meta[flyx_round_slot(s->round)] = {true, out->position - out->n_tokens, out->n_tokens, s->rope_delta};
      s->round += 1;
      s->meta[flyx_round_slot(s->round)].valid = false;
    }
    s->position = out->position;
    // A round wrote its rows from its start, and its draft block its own rows there: rejected ones too.
    if (kind == 'R') {
      const int start = out->position - out->n_tokens;
      ring_wrote(s, start, start + std::max(rows, FLYX_MAX_ROWS));
      // The copy's watermark moves on over the round's rows only where it already reached their start (the round's
      // launch materialized up to it, submit_round): a round after rows nothing materialized (a launch that did not
      // sync the copy) leaves them below the watermark, for the next sync to materialize, never claimed valid.
      for (auto& kb : s->kv) {
        if (kb.paged_draft_id >= 0 && kb.kq != nullptr && kb.paged_draft_valid_pos >= start &&
            out->position > kb.paged_draft_valid_pos) {
          kb.paged_draft_valid_pos = out->position;
        }
      }
    }
    s->update_write_hi();
    return 0;
  });
}

// Row `row` of the last round's head (bench/quality/kld.cpp).  A round the sequence ran with others (launch_batch)
// scored every sequence's rows into its lead's logits: the sequence's rows are read from there, for as long as they
// are that round's (no later round of several sequences, no launch of the lead's own: leave_lead); after that, and
// for a row beyond the sequence's, an error.  A launch of the sequence's own since that round scored its head into its own logits
// (own_entry), which are read as after any such launch.  A sequence whose state a failed round left unknown
// (unread_dropped) reads no row before a rewind, a restore or a snapshot load recovers it: its buffers, or its last
// round's lead's, may hold rows of the round that is in no sequence's accounts.
int read_logits(flyx_seq* s, int32_t row, float* out) {
  if (!s) return no_sequence("logits");
  if (const int rc = refuse_unknown_state(s, "logits")) return rc;
  if (row < 0 || row >= FLYX_MAX_ROWS) return fail("logits: row out of range");
  return guarded([&] {
    sync_stream(s);
    check_ple_io(s);
    const float* rows = s->logits;
    std::unique_lock<std::mutex> lock;
    if (s->shared_round) {
      BatchRounds& B = *s->m->batch;
      lock = std::unique_lock<std::mutex>(B.mu);
      if (row >= s->shared_rows) return fail("logits: a row beyond the sequence's rows of its last round");
      if (B.launched != s->shared_round || !B.last_lead)
        return fail("logits: a later launch took the rows of the round the sequence ran with other sequences");
      rows = B.last_lead->logits + size_t(s->shared_first) * s->m->vocab;
    }
    CK(cudaMemcpy(out, rows + size_t(row) * s->m->vocab, sizeof(float) * size_t(s->m->vocab),
                  cudaMemcpyDeviceToHost));
    return 0;
  });
}

// The oldest ring entry not yet read is there; with none pending, the stream is idle.
int ready(flyx_seq* s) {
  if (!s) return no_sequence("ready");
  return guarded([&] {
    const cudaError_t r =
        !s->pending.empty() ? cudaEventQuery(s->ev[(s->read_no + 1) % kRing]) : cudaStreamQuery(s->st);
    check_ple_io(s);
    if (r == cudaErrorNotReady) return 0;
    CK(r);
    return 1;
  });
}

// The reply so far as the penalties count it: the table and the list of distinct tokens.
int set_reply(flyx_seq* s, const int32_t* tokens, int32_t n) {
  if (!s) return no_sequence("set_reply");
  std::shared_lock residency(s->m->residency_mu);  // as rewind
  return guarded([&] {
    check_idle(s);
    const int V = s->m->vocab;
    std::vector<int> count(n == 0 ? 0 : size_t(V));
    std::vector<int> seen;
    for (int32_t i = 0; i < n; ++i) {
      const int32_t t = tokens[i];
      if (t < 0 || t >= V) return fail("set_reply: a token outside the vocabulary");
      if (count[size_t(t)]++ == 0) seen.push_back(t);
    }
    const int n_seen = static_cast<int>(seen.size());
    if (n_seen > s->cap) return fail("set_reply: more tokens than the context holds");
    // Through the session's stream (set_params), and waited for: the sources are this call's.
    if (n == 0) CK(cudaMemsetAsync(s->reply.count, 0, sizeof(int) * size_t(V), s->st));
    else
      CK(cudaMemcpyAsync(s->reply.count, count.data(), sizeof(int) * size_t(V), cudaMemcpyHostToDevice, s->st));
    if (n_seen > 0)
      CK(cudaMemcpyAsync(s->reply.seen, seen.data(), sizeof(int) * size_t(n_seen), cudaMemcpyHostToDevice, s->st));
    CK(cudaMemcpyAsync(s->reply.n_seen, &n_seen, sizeof(int), cudaMemcpyHostToDevice, s->st));
    sync_stream(s);
    return 0;
  });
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
  // the CPU, stream dense layers through the decode dense ring (rounds alone), or keep pageable experts in a layer
  // whose prompt GEMMs do not all read the tables (paged_pass_reads_tables).
  std::shared_lock residency(s->m->residency_mu);
  const flyx_bmodel* m = s->m;
  const bool passes_read = !m->paged_any_cpu_decode && !m->paged_any_cpu_dense_decode &&
                           !m->paged_streamed_dense_decode && !m->paged_pageable_pass_unread;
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
          // Legacy emulated stores shared the untagged exact payload. Tag exact QSA as well so it cannot load them.
          const int store = b.qsa_host() ? b.qsa.host_store : 0;
          mix(0x515350ull);
          mix(uint64_t(store));
          mix(uint64_t(store ? b.qsa.exact_window : 0));
        }
        if (s->kv_method == FLYX_KV_STRATA && (b.paged_draft_id >= 0 || b.rebuild_private_draft)) {
          mix(0x53545232ull);  // derived 2-bit codes, identical for the slot owner and private sessions
          mix(uint64_t(m->opt.kernels.strata_grid));
        }
        if (saved_copy(b)) {  // the strata copy, saved with the cache: its format too
          mix(uint64_t(b.bits));
          mix(uint64_t(strata_words(k.hd, b.bits)));
          mix(uint64_t(b.grid));
          mix(71);  // strata copy layout version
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

uint64_t snapshot_size(const flyx_seq* s, int begin, int pos, int flags) {
  uint64_t n = sizeof(SnapshotHeader);
  auto kv_part = [&](size_t i) {
    const KvSpec& k = s->m->states.kv[i];
    const KvBuf& b = s->kv[i];
    const uint64_t per_pos = uint64_t(kv_storage::row_bytes(k.nkv, k.hd, k.fmt)) +
                             (k.scaled() ? uint64_t(k.nkv) * sizeof(float) : 0);
    if (b.qsa_host() && b.qsa.packed_host()) {
      const QsaCache& qc = b.qsa;
      const uint64_t exact_per_pos = 2 * per_pos;
      const int sink_lo = std::min(begin, qc.sink), sink_hi = std::min(pos, qc.sink);
      const uint64_t sink_n = sink_hi > sink_lo ? uint64_t(sink_hi - sink_lo) : 0;
      const int host_lo = std::max(begin, qc.sink);
      const uint64_t host_n = pos > host_lo ? uint64_t(pos - host_lo) : 0;
      const uint64_t host_per_pos =
          uint64_t(qc.host_k_row) + uint64_t(qc.host_v_row) + (k.scaled() ? 2ull * uint64_t(k.nkv) * sizeof(float) : 0);
      const int win_lo = std::max(qc.sink, pos - qc.exact_window);
      const uint64_t win_n = pos > win_lo ? uint64_t(pos - win_lo) : 0;
      n += sink_n * exact_per_pos + host_n * host_per_pos + win_n * exact_per_pos;
    } else if (b.swa_ring) {
      n += 2 * uint64_t(window_ring_keep(pos, b.sink, ring_window(b, k)).rows()) * per_pos;
    } else {
      n += 2 * uint64_t(k.layers) * uint64_t(b.ring ? std::min(pos, b.ring) : pos - begin) * per_pos;
    }
    if (saved_copy(b)) {  // the strata copy's codes 16 positions at a time (StrataLayout), its grids position by position
      n += 2 * uint64_t(strata_span(pos) - begin / 16 * 16) * k.nkv * strata_words(k.hd, b.bits) * sizeof(uint32_t);
      n += 2 * uint64_t(pos - begin) * k.nkv * sizeof(__half2);
    }
  };
  for_each_state_part(s->m, kSnapshotOrder, [&](StatePart part, size_t i) {
    switch (part) {
      case StatePart::index: {
        const IndexBuf& ib = s->index_bufs[i];
        const int g_begin = begin / ib.group, g_end = pos / ib.group;
        const int tail = pos % ib.group;
        const uint64_t ng = g_end > g_begin ? uint64_t(g_end - g_begin) : 0;
        n += ng * ib.group_bytes();
        if (ib.prec == kIndexFp8) n += ng * sizeof(float);
        n += uint64_t(tail) * uint64_t(ib.dim + 3) * sizeof(float);
        break;
      }
      case StatePart::kv: kv_part(i); break;
      case StatePart::gdn: n += (s->gdn[i].s_stride + s->gdn[i].w_stride) * sizeof(float); break;
      case StatePart::sconv: n += s->sconv[i].w_stride * sizeof(float); break;
      case StatePart::ring: n += uint64_t(s->m->states.ring_width) * sizeof(float); break;
      case StatePart::head:
        if (flags & kSnapshotHasHead) n += uint64_t(s->m->hidden) * sizeof(float);
        break;
    }
  });
  return n;
}

// A range of a paged K/V plane or ShortConv window a snapshot copies, named by its object and its offset there (the
// binding's own layout: the K or V data plane, its FP8 scale plane at paged_*_scale_off, a ring's slots, a window's round
// slot), never by looking its address up.
struct PagedSpan {
  int tid = -1;
  size_t offset = 0;
  size_t bytes = 0;
};

// What a snapshot's dry walk (snapshot_parts with a probe) finds before any byte moves.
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

// Every part of a snapshot of the state at `pos`, between the host pieces and the device in the layout above.
// Saving reads checkpoint c's recurrent part; loading writes the current round slot's, as restore() does.
// probe (non-null): copies nothing, touches neither the host pieces nor the stream nor any object; names the first device
// range the copies would address directly in a paged object without device pages behind it (a copy through unmapped VA
// would fault the context), and lists the routed ranges, whose homes or targets the caller checks before any byte moves.
void snapshot_parts(flyx_seq* s, int c, int begin, int pos, int flags, HostCursor& host, bool save,
                    SnapshotProbe* probe = nullptr) {
  auto copy = [&](void* dev, size_t bytes, PagedSpan span = {}) {
    if (bytes == 0) return;
    span.bytes = bytes;
    if (probe) {
      if (span.tid >= 0) probe->paged.push_back(span);
      else if (probe->unmapped.empty() && paged::paged_range_unmapped(s->m, static_cast<const uint8_t*>(dev), bytes))
        probe->unmapped = std::to_string(bytes) + " B at " + std::to_string(reinterpret_cast<uintptr_t>(dev));
      return;
    }
    host.take(bytes, [&](uint8_t* h, uint64_t o, uint64_t len) {
      if (span.tid >= 0) return paged::paged_move(s->m, span.tid, span.offset + o, h, len, save, s->st);
      uint8_t* d = static_cast<uint8_t*>(dev) + o;
      // cudaMemcpyDefault: the checkpoints' recurrent part is in host memory, the K/V on the device
      CK(cudaMemcpyAsync(save ? static_cast<void*>(h) : static_cast<void*>(d), save ? static_cast<const void*>(d) : h,
                         len, cudaMemcpyDefault, s->st));
    });
  };
  const bool unmapped = probe != nullptr;  // the walk's host-memory parts below copy nothing in a probe
  auto index_part = [&](const IndexBuf& ib) {
    const int g_begin = begin / ib.group, g_end = pos / ib.group;
    const int tail = pos % ib.group;
    if (g_end > g_begin) {
      const size_t gb = ib.group_bytes();
      copy(static_cast<uint8_t*>(ib.groups) + size_t(g_begin) * gb, size_t(g_end - g_begin) * gb);
      if (ib.prec == kIndexFp8) copy(ib.group_scales + size_t(g_begin), size_t(g_end - g_begin) * sizeof(float));
    }
    if (tail > 0) {
      const size_t w = size_t(ib.dim + 3);
      const int slot0 = (g_end * ib.group) % ib.raw_ring;
      copy(save ? ib.ckp_tail[c] : (ib.raw + size_t(slot0) * w), size_t(tail) * w * sizeof(float));
    }
  };
  bool host_synced = false;
  auto kv_part = [&](size_t i) {
    const KvSpec& k = s->m->states.kv[i];
    const KvBuf& b = s->kv[i];
    // A DFlash2 drafter's context ring (no checkpoint's slot holds it) as its slots are: position p in slot p % ring,
    // the last ring positions there.
    const int first = b.ring ? 0 : begin, end = b.ring ? std::min(pos, b.ring) : pos;
    const int slots = b.ring ? b.ring : s->cap;
    const size_t row_bytes = size_t(kv_storage::row_bytes(k.nkv, k.hd, k.fmt));
    const bool routed = kv_routed(s, b, k);
    auto copy_page = [&](void* ptr, size_t bytes) {
      if (unmapped) return;  // pageable host pages
      if (save && !host_synced) {
        sync_stream(s);  // ensure prior stream writes (flush_page_prefill) completed before CPU reads pageable RAM
        host_synced = true;
      }
      host.take(bytes, [&](uint8_t* h, uint64_t o, uint64_t len) {
        uint8_t* p = static_cast<uint8_t*>(ptr) + o;
        std::memcpy(save ? static_cast<void*>(h) : static_cast<void*>(p),
                    save ? static_cast<const void*>(p) : static_cast<const void*>(h), len);
      });
    };
    if (b.qsa_host()) {  // in host memory (qsa_settle before a save; qsa_resync after a load), in a cache's layout
      const QsaCache& qc = b.qsa;
      if (qc.packed_host()) {
        const size_t sc_bytes = size_t(k.nkv) * sizeof(float);
        const int sink_lo = std::min(first, qc.sink), sink_hi = std::min(end, qc.sink);
        if (sink_hi > sink_lo) {
          const size_t cnt = size_t(sink_hi - sink_lo);
          copy(static_cast<uint8_t*>(b.k) + size_t(sink_lo) * row_bytes, cnt * row_bytes);
          copy(static_cast<uint8_t*>(b.v) + size_t(sink_lo) * row_bytes, cnt * row_bytes);
          if (k.scaled()) {
            copy(b.ks + size_t(sink_lo) * k.nkv, cnt * sc_bytes);
            copy(b.vs + size_t(sink_lo) * k.nkv, cnt * sc_bytes);
          }
        }
        const int host_lo = std::max(first, qc.sink);
        if (end > host_lo) {
          const size_t cnt = size_t(end - host_lo);
          copy_page(static_cast<uint8_t*>(qc.host_k) + size_t(host_lo) * size_t(qc.host_k_row),
                    cnt * size_t(qc.host_k_row));
          copy_page(static_cast<uint8_t*>(qc.host_v) + size_t(host_lo) * size_t(qc.host_v_row),
                    cnt * size_t(qc.host_v_row));
          if (k.scaled()) {
            copy_page(qc.host_ks + size_t(host_lo) * k.nkv, cnt * sc_bytes);
            copy_page(qc.host_vs + size_t(host_lo) * k.nkv, cnt * sc_bytes);
          }
        }
        const int win_lo = std::max(qc.sink, end - qc.exact_window);
        const int win_n = std::max(0, end - win_lo);
        if (win_n > 0) {
          if (save) {
            copy(b.ckp_k[c], size_t(win_n) * row_bytes);
            copy(b.ckp_v[c], size_t(win_n) * row_bytes);
            if (k.scaled()) {
              copy(b.ckp_ks[c], size_t(win_n) * sc_bytes);
              copy(b.ckp_vs[c], size_t(win_n) * sc_bytes);
            }
          } else {
            // The window's cells: the device ring past the slots (b.ref()'s cells, as the checkpoint's own move walks
            // them), one plane's whole window at a time, run by run.
            auto load_ring = [&](void* dev_ptr, size_t unit) {
              paged::for_each_cell_run(b.ref(), win_lo, end, [&](int, int cell, int n) {
                copy(static_cast<uint8_t*>(dev_ptr) + size_t(cell) * unit, size_t(n) * unit);
              });
            };
            load_ring(b.k, row_bytes);
            load_ring(b.v, row_bytes);
            if (k.scaled()) {
              load_ring(b.ks, sc_bytes);
              load_ring(b.vs, sc_bytes);
            }
          }
        }
        return;
      }
      auto part = [&](void* base, size_t unit) {
        copy_page(static_cast<uint8_t*>(base) + size_t(first) * unit, size_t(end - first) * unit);
      };
      part(qc.host_k, row_bytes);
      part(qc.host_v, row_bytes);
      if (k.scaled()) {
        part(qc.host_ks, k.nkv * sizeof(float));
        part(qc.host_vs, k.nkv * sizeof(float));
      }
      return;
    }
    if (b.swa_ring) {
      // A ring's sink and the window before pos, by position (window_ring_keep): saved from the checkpoint's copy,
      // which holds them in that order, or from the ring where they are still to copy (late_*); loaded to the slots
      // this session's ring keeps those positions in.
      const WindowKeep keep = window_ring_keep(pos, b.sink, ring_window(b, k));
      const size_t row = row_bytes, scales = size_t(k.nkv) * sizeof(float);
      if (save && !(copied_late(b) && s->ckp_late[c].on)) {
        copy(b.ckp_k[c], size_t(keep.rows()) * row);
        copy(b.ckp_v[c], size_t(keep.rows()) * row);
        if (k.scaled()) {
          copy(b.ckp_ks[c], size_t(keep.rows()) * scales);
          copy(b.ckp_vs[c], size_t(keep.rows()) * scales);
        }
      } else {
        // Planes that are the visit's objects (kv_routed) are written where they live now, by object and offset: a
        // slot's data from the object's start, its scales from paged_*_scale_off, as a restore's (copy_ring_window).
        const RingRuns runs = window_ring_runs(keep.lo, keep.n, b.ring, b.sink);
        auto move = [&](void* dev, size_t unit, int tid, size_t plane) {
          auto* at = static_cast<uint8_t*>(dev);
          auto slots_at = [&](int slot, int n) {
            const size_t off = size_t(slot) * unit;
            if (n > 0) copy(at + off, size_t(n) * unit, routed ? PagedSpan{tid, plane + off} : PagedSpan{});
          };
          slots_at(0, keep.sink_n);
          for (int j = 0; j < 2; ++j) slots_at(runs.slot[j], runs.n[j]);
        };
        move(b.k, row, b.paged_k_id, 0);
        move(b.v, row, b.paged_v_id, 0);
        if (k.scaled()) {
          move(b.ks, scales, b.paged_k_id, b.paged_k_scale_off);
          move(b.vs, scales, b.paged_v_id, b.paged_v_scale_off);
        }
      }
    } else {
      for (int l = 0; l < k.layers; ++l) {
        if (b.pageable) {
          const int split = std::clamp(b.device_positions, first, end);
          auto split_kv = [&](void* dev, uint8_t* page) {
            if (first < split)
              copy(static_cast<uint8_t*>(dev) + size_t(first) * row_bytes, size_t(split - first) * row_bytes);
            if (split < end)
              copy_page(page + size_t(split - b.device_positions) * row_bytes, size_t(end - split) * row_bytes);
          };
          split_kv(b.k, b.k_page);
          split_kv(b.v, b.v_page);
          if (k.scaled()) {
            auto split_sc = [&](float* dev, float* page) {
              if (first < split) copy(dev + size_t(first) * k.nkv, size_t(split - first) * k.nkv * sizeof(float));
              if (split < end)
                copy_page(page + size_t(split - b.device_positions) * k.nkv,
                          size_t(end - split) * k.nkv * sizeof(float));
            };
            split_sc(b.ks, b.ks_page);
            split_sc(b.vs, b.vs_page);
          }
          continue;
        }
        const size_t offset = (size_t(l) * size_t(slots) + size_t(first)) * row_bytes;
        const size_t bytes = size_t(end - first) * row_bytes;
        if (routed) {  // the planes' data from offset 0, its scales from paged_*_scale_off (kv_plane_fit.h)
          copy(static_cast<uint8_t*>(b.k) + offset, bytes, {b.paged_k_id, offset});
          copy(static_cast<uint8_t*>(b.v) + offset, bytes, {b.paged_v_id, offset});
          if (k.scaled()) {
            const size_t sc_off = (size_t(l) * slots + first) * k.nkv * sizeof(float);
            const size_t sc_bytes = size_t(end - first) * k.nkv * sizeof(float);
            copy(reinterpret_cast<uint8_t*>(b.ks) + sc_off, sc_bytes, {b.paged_k_id, b.paged_k_scale_off + sc_off});
            copy(reinterpret_cast<uint8_t*>(b.vs) + sc_off, sc_bytes, {b.paged_v_id, b.paged_v_scale_off + sc_off});
          }
          continue;
        }
        copy(static_cast<uint8_t*>(b.k) + offset, bytes);
        copy(static_cast<uint8_t*>(b.v) + offset, bytes);
        if (k.scaled() && b.ks_host) {  // the device part's scales, then the others' from host memory
          const int split = std::clamp(b.device_positions, first, end);
          auto scales = [&](float* device, float* far) {
            if (first < split) copy(device + size_t(first) * k.nkv, size_t(split - first) * k.nkv * sizeof(float));
            if (split < end) copy(far + size_t(split) * k.nkv, size_t(end - split) * k.nkv * sizeof(float));
          };
          scales(b.ks, b.ks_host);
          scales(b.vs, b.vs_host);
        } else if (k.scaled()) {
          const size_t offset_scales = (size_t(l) * slots + first) * k.nkv;
          copy(b.ks + offset_scales, size_t(end - first) * k.nkv * sizeof(float));
          copy(b.vs + offset_scales, size_t(end - first) * k.nkv * sizeof(float));
        }
      }
    }
    if (saved_copy(b)) {  // one layer's (strata attention): its codes 16 positions at a time, its scales
      // A partially filled tile in the parent is overwritten with the completed tile from the child.
      const int tile_begin = begin / 16 * 16;
      const size_t offset = size_t(tile_begin) * k.nkv * b.words;
      const int file_words = strata_words(k.hd, b.bits);
      const size_t codes = size_t(strata_span(pos) - tile_begin) * k.nkv * file_words * sizeof(uint32_t);
      const size_t scales = size_t(pos - begin) * k.nkv * sizeof(__half2);
      if (unmapped && b.words != file_words) {
        // the hosted copy's codes are host memory, read by the CPU: nothing to probe
      } else if (b.words != file_words) {  // a permanently hosted 256d three-bit copy, saved and loaded in canonical form
        if (!host_synced) {
          sync_stream(s);  // finish any queued copy_home / stream writes before CPU accesses b.kq / b.vq
          host_synced = true;
        }
        host.take(codes, [&](uint8_t* p, uint64_t off, uint64_t n) {
          strata_snapshot_span<true>(b.kq + offset, p, off, n, save);
        });
        host.take(codes, [&](uint8_t* p, uint64_t off, uint64_t n) {
          strata_snapshot_span<false>(b.vq + offset, p, off, n, save);
        });
      } else {
        copy(b.kq + offset, codes);
        copy(b.vq + offset, codes);
      }
      copy(b.kqs + size_t(begin) * k.nkv, scales);
      copy(b.vqs + size_t(begin) * k.nkv, scales);
    }
  };
  const int sl = flyx_round_slot(s->round);
  auto sconv_part = [&](ShortConvBuf& sc) {
    const size_t bytes = sc.w_stride * sizeof(float);
    if (!save && sconv_routed(s, sc)) {  // the current round slot of the window's object
      copy(sc.win + sl * sc.w_stride, bytes, {sc.paged_obj_id, size_t(sl) * bytes});
      if (probe) probe->windows.push_back({sc.paged_obj_id, size_t(sl) * bytes, bytes});
      return;
    }
    copy(save ? sc.ckp_win[c] : sc.win + sl * sc.w_stride, bytes);
  };
  for_each_state_part(s->m, kSnapshotOrder, [&](StatePart part, size_t i) {
    switch (part) {
      case StatePart::index: index_part(s->index_bufs[i]); break;
      case StatePart::kv: kv_part(i); break;
      case StatePart::gdn: {
        GdnBuf& g = s->gdn[i];
        copy(save ? g.ckp_S[c] : g.S + sl * g.s_stride, g.s_stride * sizeof(float));
        copy(save ? g.ckp_win[c] : g.win + sl * g.w_stride, g.w_stride * sizeof(float));
        break;
      }
      case StatePart::sconv: sconv_part(s->sconv[i]); break;
      case StatePart::ring: {
        const size_t w = size_t(s->m->states.ring_width) * sizeof(float);
        if (w && pos > 0) copy(save ? s->ring_ckp[c] : s->ring + size_t((pos - 1) % kHring) * (w / sizeof(float)), w);
        else if (w && save && !unmapped)  // no row before position 0
          host.take(w, [](uint8_t* h, uint64_t, uint64_t len) { std::memset(h, 0, len); });
        break;
      }
      case StatePart::head:
        if ((flags & kSnapshotHasHead) && s->m->hidden > 0)
          copy(save ? s->head_ckp[c] : s->head_h, size_t(s->m->hidden) * sizeof(float));
        break;
    }
  });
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
  // sync_paged_kv_pointers, materialize_strata and snapshot_parts read the bindings, and the guarded body ends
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
    SnapshotProbe probe;
    snapshot_parts(s, c, begin, pos, flags, host, true, &probe);
    if (!probe.unmapped.empty())
      return sync_stream(s), fail("snapshot_save: the sequence's paged K/V or ShortConv bytes (" + probe.unmapped +
                  ") have no device pages under the published plan; save after a plan that maps them is published");
    for (const PagedSpan& p : probe.paged)
      if (paged::paged_range_home(s->m, p.tid, p.offset, p.bytes) == paged::PagedHome::none)
        return sync_stream(s), fail("snapshot_save: paged object '" + s->m->paged->objects().get(p.tid).name +
                                    "' range [" + std::to_string(p.offset) + ", " + std::to_string(p.offset + p.bytes) +
                                    ") has neither device pages nor a committed host copy; nothing was saved");
    snapshot_parts(s, c, begin, pos, flags, host, true);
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
      HostCursor probe_cursor{src, sizeof h};
      SnapshotProbe probe;
      snapshot_parts(s, -1, h.begin, h.pos, h.flags, probe_cursor, false, &probe);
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
    snapshot_parts(s, -1, h.begin, h.pos, h.flags, host, false);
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

int replay_head(flyx_plan* p, flyx_seq* s, const flyx_gen_params* sample) {
  if (!s) return no_sequence("replay_head");
  if (!sample) {
    if (s->state_unknown()) return 0;
    return s->head_pos > 0 ? s->head_pos : 0;
  }
  std::shared_lock residency(s->m->residency_mu);
  s->m->residency_barrier.store(nullptr);
  if (!p || p->phase != FLYX_PHASE_PREFILL) return fail("replay_head: not a prefill plan");
  if (const int rc = refuse_unknown_state(s, "replay_head")) return rc;
  return guarded([&] {
    check_idle(s);
    if (s->head_pos <= 0 || s->head_pos != s->position || !s->head_h) return 1;
    if (!flyx_room(s->position, s->max_ctx)) return fail("context is full");
    const HeadBlock* hb = nullptr;
    int head_block = -1;
    for (size_t i = 0; i < p->nodes.size(); ++i) {
      if (p->nodes[i].kind == FLYX_NODE_RUN && p->nodes[i].arg0 && p->block[i]) {
        if (const auto* h = std::get_if<HeadBlock>(p->block[i])) {
          hb = h;
          head_block = p->nodes[i].block;
          break;
        }
      }
    }
    if (!hb) return 1;
    leave_lead(s);
    set_gen(s, sample);
    RowView rv = rows_of(s, nullptr);
    CK(cudaMemcpyAsync(rv.b.h, s->head_h, size_t(hb->hidden) * sizeof(float), cudaMemcpyDeviceToDevice, s->st));
    const int V = hb->vocab;
    head_gemm(*hb, rv, 1);
    if (hb->softcap > 0.f || hb->logit_scale != 1.f)
      softcap_rows(rv.logits, V, V, 1, hb->softcap, s->st, hb->logit_scale);
    if (penalized(sample)) penalize_rows(rv.logits, V, V, 1, s->G, s->reply, nullptr, s->st, nullptr);
    choose_rows(rv.logits, V, V, 1, s->P, 0, s->G, s->mask, s->cz, s->ci, s->argv, s->argi, rv.b.choice, s->st,
                nullptr);
    if (sample->want_logprobs) logprobs_rows(rv.logits, V, V, 1, rv.b.choice, 0, s->lp_row_dev, s->st, s->G);
    prefill_done(s->P, 0, rv.b.choice, 1, s->ring_dev, s->G, s->reply, s->st);
    if (sample->want_logprobs)
      gather_accepted_logprobs(s->P, s->G, s->ring_dev, nullptr, s->lp_row_dev, s->lp_ring_dev, s->lp_ring_host_dev,
                               FLYX_MAX_WIDE_ROWS, true, s->st);
    copy_ring(s, false);
    own_entry(s, 'P', 0, sample->want_logprobs != 0);
    s->update_write_hi();
    CK(cudaGetLastError());
    return 0;
  });
}

int read_logprobs(flyx_seq* s, uint64_t seq_no, flyx_token_logprob* out, int32_t cap) {
  if (!s) return no_sequence("read_logprobs");
  if (cap < 0 || (cap > 0 && !out)) return fail("read_logprobs: invalid arguments");
  if (seq_no == 0 || !s->lp_ring_host) return 0;
  const size_t slot = size_t(seq_no % kRing);
  if (s->lp_ring_seq[slot] != seq_no) return 0;
  const int32_t n = std::min(s->lp_ring_n[slot], cap);
  if (n > 0) std::memcpy(out, s->lp_ring_host + slot * size_t(FLYX_MAX_WIDE_ROWS), size_t(n) * sizeof(flyx_token_logprob));
  return n;
}

int score_head(flyx_plan* p, flyx_seq* s, int32_t target_id, int32_t top_logprobs, flyx_token_logprob* out) {
  if (!s) return no_sequence("score_head");
  if (!p || !out) return fail("score_head: null argument");
  if (p->phase != FLYX_PHASE_PREFILL) return fail("score_head: not a prefill plan");
  if (top_logprobs < 0 || top_logprobs > FLYX_MAX_TOP_LOGPROBS) return fail("score_head: top_logprobs out of range");
  std::shared_lock residency(s->m->residency_mu);
  s->m->residency_barrier.store(nullptr);
  if (const int rc = refuse_unknown_state(s, "score_head")) return rc;
  return guarded([&] {
    check_idle(s);
    if (s->head_pos <= 0 || s->head_pos != s->position || !s->head_h) return 1;
    const HeadBlock* hb = nullptr;
    for (size_t i = 0; i < p->nodes.size(); ++i) {
      if (p->nodes[i].kind == FLYX_NODE_RUN && p->nodes[i].arg0 && p->block[i]) {
        if (const auto* h = std::get_if<HeadBlock>(p->block[i])) {
          hb = h;
          break;
        }
      }
    }
    if (!hb) return 1;
    const int V = hb->vocab;
    if (target_id < 0 || target_id >= V) return fail("score_head: target_id out of range");
    leave_lead(s);
    struct ScoreScratchGuard {
      flyx_seq* seq = nullptr;
      ~ScoreScratchGuard() {
        if (seq) free_score_scratch(seq);
      }
    } score_guard{};
    ensure_score_scratch(s, 1);
    score_guard.seq = s;
    RowView rv = rows_of(s, nullptr);
    CK(cudaMemcpyAsync(rv.b.h, s->head_h, size_t(hb->hidden) * sizeof(float), cudaMemcpyDeviceToDevice, s->st));
    head_gemm(*hb, rv, 1);
    if (hb->softcap > 0.f || hb->logit_scale != 1.f)
      softcap_rows(rv.logits, V, V, 1, hb->softcap, s->st, hb->logit_scale);
    CK(cudaMemcpyAsync(s->score_targets_dev, &target_id, sizeof(int32_t), cudaMemcpyHostToDevice, s->st));
    logprobs_rows(rv.logits, V, V, 1, s->score_targets_dev, top_logprobs, s->score_out_dev, s->st, nullptr);
    CK(cudaMemcpyAsync(out, s->score_out_dev, sizeof(flyx_token_logprob), cudaMemcpyDeviceToHost, s->st));
    sync_stream(s);
    CK(cudaGetLastError());
    return 0;
  });
}

int set_oracle(flyx_seq* s, const int32_t* tokens, int32_t n) {
  if (!s) return no_sequence("set_oracle");
  std::shared_lock residency(s->m->residency_mu);  // as set_reply
  return guarded([&] {
    check_idle(s);
    // The buffer is allocated once in seq_new: captured graphs hold its address.
    n = std::min(n, s->oracle_cap);
    s->test_oracle_len = std::max(n, 0);
    // Through the session's stream (set_params), and waited for: the sources are the caller's.
    if (n > 0) CK(cudaMemcpyAsync(s->oracle, tokens, sizeof(int) * n, cudaMemcpyDefault, s->st));
    CK(cudaMemcpyAsync(&s->P->oracle_len, &n, sizeof(int), cudaMemcpyHostToDevice, s->st));
    sync_stream(s);
    return 0;
  });
}

}  // namespace flyx::cuda
