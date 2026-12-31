// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rounds of one sequence (their graphs, the token ring), waiting for the device, and what is read of a round.  Its other
// parts: batch_rounds.cpp (a round of several sequences), checkpoints.cpp (rollback), snapshots.cpp (a sequence's state
// in host memory), vision_encode.cpp.
#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/adaptive_graph.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/ple_io.h"
#include "backends/cuda/runtime/runner_parts.h"
#include "backends/cuda/runtime/window_ring.h"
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

}  // namespace

bool instantiate(Captured& c, cudaGraphExec_t* out, const flyx_bmodel* m) {
  const unsigned long long flags = m->opt.side_ahead ? cudaGraphInstantiateFlagUseNodePriority : 0;
  const bool ok = cudaGraphInstantiateWithFlags(out, c.graph, flags) == cudaSuccess;
  cudaGraphDestroy(c.graph);
  c.graph = nullptr;
  if (!ok) cudaGetLastError();
  return ok;
}

void note_graph(flyx_seq* s, const GraphSize& size) {
  flyx_graph_stats& st = s->graph_stats;
  ++st.captured;
  st.params_most = std::max<uint64_t>(st.params_most, size.params_most);
  st.params_unknown += size.params_unknown;
}

void say_graph(const flyx_bmodel* m, const char* what, int rows, int key, const GraphSize& g) {
  if (!m->verbose) return;
  std::fprintf(stderr, "flyx-cuda: %s graph (%d rows, head %d): %zu kernels (parameters %zu bytes at most), %zu "
                       "copies, %zu memsets, %zu other nodes (%zu graphs in them, %zu not given), %zu forks: %.0f KiB at "
                       "most\n",
               what, rows, key, g.kernels, g.params_most, g.copies, g.sets, g.others, g.bodies, g.bodies_unknown, g.forks,
               g.bytes / 1024.0);
}

long long round_end(const flyx_seq* s, int rows) {
  return (long long)s->position + s->in_flight_rows() + rows + interfaces::drafter_kv_lead_rows(s->m->wide_rows);
}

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

void context_whole(flyx_seq* s) {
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

// Positions [from, to) of a sliding-window DFlash2 context ring written (s->dring): what they overwrote is gone.  A
// round whose every rewind target lost the drafter's window is no longer a rollback source; rewind() checks the
// position it is given as well.
void ring_wrote(flyx_seq* s, int from, int to) {
  if (!s->dring.slots()) return;
  s->dring.wrote(from, to);
  for (auto& mt : s->meta)
    if (mt.valid && !s->dring.holds(mt.start + mt.rows)) mt.valid = false;
}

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
  s->ple_prefetch.check_late();
  if (drain_failed_ple(s, sync_stream)) throw std::runtime_error("PLE packed row read failed, or took too long");
}

int refuse_unknown_state(flyx_seq* s, const char* what) {
  if (!s->unread_dropped) return 0;
  return fail(std::string(what) + ": a failed round left the sequence's state unknown" +
              (s->failed_launch.empty() ? std::string() : " (" + s->failed_launch + ")") +
              ": a rewind to zero, a restore or a snapshot load recovers it");
}

// recover (rewind, restore, a whole snapshot's load): what a failed call left behind is dropped.  Rounds no one read
// are waited for, so that an error of the device's that ended them is this call's error (sync_stream throws it, and
// fail_exception tells a failed context), then dropped; the state is then unknown past the host's position
// (state_unknown), which the caller recovers from.
void check_idle(flyx_seq* s, bool recover) {
  if (recover && !s->pending.empty() && !s->ple_prefetch.empty())
    sync_stream(s);  // the reader may not have reported its failure yet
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

// The ring entry of a launch of the sequence's own, queued on its stream (a round alone, a prompt pass that chooses a
// token, replay_head): its seq_no, the entry's event, its place among the entries to read.  Such a launch scored the
// head's row 0 into the sequence's own logits, so its rows are read there (read_logits), not in the lead of the last
// round it ran with other sequences (launch_batch, which makes that round's entries itself).
void own_entry(flyx_seq* s, char kind, int rows, bool want_logprobs) {
  ++s->seq_no;
  s->shared_round = 0;
  CK(cudaEventRecord(s->ev[s->seq_no % kRing], s->st));
  s->pending.push_back({kind, rows, want_logprobs});
}

void leave_lead(flyx_seq* s) {
  if (!s->m->batch) return;
  BatchRounds& B = *s->m->batch;
  std::lock_guard<std::mutex> lock(B.mu);
  if (B.last_lead == s) B.last_lead = nullptr;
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
    // A failed read of the counters must not leave the request open.
    if (!begin) report_split_misses(s);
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

void RoundPass::set_head(const flyx_gen_params* g) {
  ps.pen = penalized(g);
  ps.relaxed = ps.p->width > 0 && relaxed(g);
  ps.want_logprobs = g->want_logprobs != 0;
  // A conditional graph can screen if its first (smallest) checkpoint fits. The head checks each branch's
  // actual rows, so larger checkpoints and a whole round after capture failure still compute every logit.
  const int least_rows = device_stops ? ps.p->checkpoints.front() + 1 : ps.rows;
  ps.screen = ps.s->m->opt.head_screen && ps.p->has_draft && !ps.pen && !ps.relaxed && !ps.want_logprobs &&
              least_rows <= kHeadScreenRows;
  // A screened graph serves greedy and sampled requests alike, including when prewarmed. A wide round also
  // needs both ways: choosing just one 16 rows at a time can differ from its plan's count by over kGraphHeadNodes.
  ps.choose = ps.screen || ps.rows > FLYX_MAX_ROWS ? ChooseBy::either
                                                  : g->temperature > 0.f ? ChooseBy::sampled : ChooseBy::greedy;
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

// The strata phase, copies and graph key follow the round's rows.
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
}

// A round of plan p on s, its parameters uploaded.
RoundPass round_pass(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
  set_gen(s, g);  // the same for every width: switching widths uploads nothing
  set_drafts(s, g);
  if (p->tree) set_tree(s, p, g);
  if (p->drafted_tree) set_tree_calibration(s, g);
  const flyx_stop_policy* policy = p->adaptive() ? set_stop_policy(s, p, g) : nullptr;
  RoundPass r{Pass{p, s, p->width + 1, true, false}, {}, 0};
  r.policy = policy;
  r.device_stops = adaptive_graph::can_stop(s, p);
  r.set_head(g);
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
    seg.ring_turn = cs.plan.ring_turn;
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

bool capture_whole_round(flyx_plan* p, flyx_seq* s, const RoundPass& r, bool use_cond,
                         cudaGraph_t* out_graph, GraphSize* out_size) {
#if CUDART_VERSION >= 12040
  if (use_cond) return adaptive_graph::capture(p, s, r, out_graph, out_size);
#else
  (void)p;
  (void)use_cond;
#endif
  if (!capture_graph(s->st, [&] { forward(r.ps, r.prefix); copy_ring(s); }, out_graph)) return false;
  *out_size = graph_size(*out_graph, s->m->graph_prices);
  return true;
}

// A new layout still needs a fresh capture, including every conditional body. Once the old
// launch has drained, CUDA may be able to install the capture in the same executable.
struct RetiredRound {
  cudaGraphExec_t exec = nullptr;
  size_t bytes = 0;
  RetiredRound() = default;
  RetiredRound(const RetiredRound&) = delete;
  RetiredRound& operator=(const RetiredRound&) = delete;
  ~RetiredRound() {
    if (exec) cudaGraphExecDestroy(exec);
  }

  void discard() {
    if (exec) CK(cudaGraphExecDestroy(std::exchange(exec, nullptr)));
  }

  bool install(Captured& c, size_t cost, cudaGraphExec_t* out, const flyx_bmodel* m) {
    if (exec && bytes == cost) {
      cudaGraphExecUpdateResultInfo info{};
      const cudaError_t rc = cudaGraphExecUpdate(exec, c.graph, &info);
      if (rc == cudaSuccess) {
        if (m->verbose) std::fprintf(stderr, "flyx-cuda: updated round graph in place\n");
        *out = std::exchange(exec, nullptr);
        return true;
      }
      // Equal charges do not guarantee matching topology or updatable parameters.
      if (rc != cudaErrorGraphExecUpdateFailure) CK(rc);
      cudaGetLastError();
    }
    discard();
    return instantiate(c, out, m);
  }
};

auto store_round_graph(flyx_seq* s, const std::pair<const flyx_plan*, int>& key, flyx_seq::RoundGraph rg,
                       int prefix, const GraphSize& size, uint64_t ggen, uint64_t direct_expert_epoch,
                       const char* what, int rows) {
  rg.copy_prefix = prefix;
  rg.bytes = size.bytes;
  rg.gather_gen = ggen;
  rg.expert_base_epoch = direct_expert_epoch;
  rg.restart_gen = s->restart_gen;
  rg.layout_gen = s->m->layout_gen.load(std::memory_order_relaxed);
  // Allocate the map node before handing over the executable (updated or new).
  auto it = s->graph.end();
  try {
    const auto [pos, inserted] = s->graph.try_emplace(key);
    if (!inserted) throw std::logic_error("duplicate round graph");
    it = pos;
  } catch (...) {
    rg.destroy();
    throw;
  }
  static_assert(std::is_nothrow_move_assignable_v<flyx_seq::RoundGraph>);
  it->second = std::move(rg);
  s->graph_held += size.bytes;
  note_graph(s, size);
  say_graph(s->m, what, rows, key.second, size);
  return it;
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
      const bool use_cond = r.device_stops;
      if (!capture_whole_round(p, s, r, use_cond, &c.graph, &size)) continue;
      plan_counted(m, p, size.bytes, flips, r.ps.choose != ChooseBy::either,
                   size.extra_graph_segs, size.extra_fork_segs, size.forks);
      if (s->graph_held + size.bytes > active_graph_keep(*s)) return false;  // none gives way to one not run yet
      flyx_seq::RoundGraph rg{};
      if (!instantiate(c, &rg.exec, m)) continue;
      if (cudaGraphUpload(rg.exec, s->st) != cudaSuccess) cudaGetLastError();
      store_round_graph(s, r.key, std::move(rg), r.prefix, size, ggen, direct_expert_epoch,
                        use_cond ? "prewarmed adaptive round" : "prewarmed round", r.ps.rows);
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

int validate_round(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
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

int refuse_unbacked_round(flyx_seq* s, const char* what, int rows) {
  std::string why;
  if (paged::paged_round_backed(s->m, s, &why, rows)) return 0;
  return guarded([&] { return fail(std::string(what) + ": " + why); });
}

void zero_fresh_windows(flyx_seq* s) {
  if (s->position != 0 || !s->pending.empty()) return;
  for (const ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_obj_id < 0 || !sc.win) continue;
    const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
    if (win_bytes > 0 && s->m->paged->objects().device_range_resident_or_bound(sc.paged_obj_id, 0, win_bytes)) {
      CK(cudaMemsetAsync(sc.win, 0, win_bytes, s->st));
    }
  }
}

int submit_round(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g) {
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
    RetiredRound retired;
    // A rewind may shorten the safe prefix. As it grows, recapture at most once per kCopyPrefixSpan positions per
    // graph so a long generation also benefits (and its copy chunks hold what its rounds read: CopyPlan).  A restart
    // since its capture, with a publish since (graph_restarted), captures it again too, as a relayout of paged weights
    // or K/V does. Drain the old launches before updating or replacing the executable. Destroyed
    // in flight, its allocation would stay with the driver beside the new one until they end.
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
      if (!segmented && s->failed_restart_gen <= old.restart_gen) {
        retired.exec = std::exchange(old.exec, nullptr);
        retired.bytes = old.bytes;
      }
      CK(old.destroy_checked());
    }
    auto record = [&] {
      forward(ps, prefix);
      copy_ring(s);
    };
    uint64_t direct_expert_epoch = 0;
    // A capture that found no room waits kGraphRecent rounds before the next: the graphs it would take
    // the place of are by then ones the session ran lately, or not.
    if (it == s->graph.end() && !page_exact && s->graphs && s->seq_no >= s->graph_retry) {
      const uint64_t flips = s->m->gather_flips.load(std::memory_order_acquire);  // ahead of the capture: plan_counted
      r.ps.direct_expert_epoch = &direct_expert_epoch;
      bool failed = false;
      // CUDA forbids host nodes (cudaLaunchHostFunc, used by pageable K/V gathers) inside conditional IF graph
      // bodies: an adaptive round that cannot stop on the device (launched as that changed) runs whole, captured as
      // any round.
      const bool use_cond = device_stops && !segmented;
      {
        GraphSize size{};
        std::vector<CapturedSegment> captured_segs;
        Captured c;
        if (!(segmented ? capture_segmented_round(s, r, plan_segs, &captured_segs, &size)
                        : capture_whole_round(p, s, r, use_cond, &c.graph, &size))) {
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
            flyx_seq::RoundGraph rg{};
            if (segmented ? instantiate_segmented_round(captured_segs, &rg.segs, s->m)
                          : retired.install(c, size.bytes, &rg.exec, s->m)) {
              it = store_round_graph(s, key, std::move(rg), prefix, size, ggen, direct_expert_epoch,
                                     segmented ? "segmented round" : (use_cond ? "adaptive round" : "round"), ps.rows);
            } else {
              failed = true;
            }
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
    retired.discard();  // No capture, failed capture, or no room: release before running eagerly.
    {
      paged::ExpertCacheTurn turn(s->m, s->st);
      if (it != s->graph.end()) {
        s->ple_prefetch.expect_round();
        if (it->second.segs.empty()) {
          CK(cudaGraphLaunch(it->second.exec, s->st));
        } else {
          auto* bm = const_cast<flyx_bmodel*>(s->m);
          paged::DecodeDenseRoundGuard dense_ring_guard(bm, p, 0, p->nodes.size(), s->st,
                                                        s->m->paged_streamed_dense_decode);
          for (const flyx_seq::RoundGraph::Segment& seg : it->second.segs) {
            if (seg.ring_turn) paged::decode_dense_turn(bm, p->nodes[seg.begin].block, s->st);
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
        try {
          record();
        } catch (...) {
          turn.recover(s->experts_in, s->experts_out);
          throw;
        }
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
