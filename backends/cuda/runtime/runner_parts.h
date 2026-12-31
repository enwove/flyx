// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the rounds of one sequence and of several, the checkpoints and the snapshots call of each other (the files
// runner.cpp names); the backend's entry points are backend.h's.
#pragma once

#include <exception>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/sequence_launch.h"

namespace flyx::cuda {

// runner.cpp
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
bool instantiate(Captured& c, cudaGraphExec_t* out, const flyx_bmodel* m);
// A graph made for s (its own, or a batch graph it is in): its stats.
void note_graph(flyx_seq* s, const GraphSize& size);
// -v: what a graph holds, and what it is counted at.
void say_graph(const flyx_bmodel* m, const char* what, int rows, int key, const GraphSize& g);
// One past the last row a round of `rows` rows launched now may write: its rows past the position the host last read
// and the rounds in flight, and the rows its drafter's block writes past them for the next round (DSpark's block
// attention: KvBuf::draft_ref; the manifest's drafter_kv_lead_rows).
long long round_end(const flyx_seq* s, int rows);
// The state set_params gave is one whose drafter's context step ran on every row before its position (a checkpoint's,
// a snapshot's): no kept row waits.
void context_whole(flyx_seq* s);
int validate_round(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g);
// A round whose paged planes the live plan backs with neither device pages nor host reads (paged::paged_round_backed: an
// OWNER's planes under a plan published for another session) would address unmapped VA and lose the context: refused
// before submit_round changes anything of the sequence or queues any work.  Kept per plan publish (backing_epoch).
int refuse_unbacked_round(flyx_seq* s, const char* what, int rows = 1);
// A sequence at position 0 with nothing in flight has no row behind it: no prompt pass ran, and its paged ShortConv
// windows that are resident or bound hold what was there before it.  A round's launch zeroes them first, on the
// sequence's stream: under a decode plan, after sync_paged_kv_pointers gave the windows their pointers.  A round
// alone (submit_round) and a round that shares its rows (launch_batch) both do.
void zero_fresh_windows(flyx_seq* s);
// A callback that fails after preflight is observed by ready/read, including when more
// than one valid round has already been submitted. Do not recheck the latch mid-batch.
// take_cold: a failure of the sequence's earlier rounds' cold experts fails this launch.  A batch's members leave it
// to read (launch_batch checked each before the first went out), which reports it after the rounds it belongs to.
int submit_round(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g);
// A round's drafts in place of the drafter's (gen.drafts): written into the
// oracle at their positions, with the oracle length for this round; a round
// without them gets the test oracle's length back.
void set_drafts(flyx_seq* s, const flyx_gen_params* g);
// Where a round's copy is: in the pool for a round that reads only the copy, else at home in host memory, the
// stagings free for the caches; and what the round writes, and stages.  A round reading only the copy, with copies
// in host memory: their chunks planned for launches at committed prefix `anchor` (flyx_seq::plan_copies).
void copy_for(flyx_seq* s, int strata, int rows, int anchor);

// checkpoints.cpp
// The part of a checkpoint's slot copy_checkpoint_state moves: all of it; what checkpoint() copies at once where the
// rest may go later (the recurrent state, which the rounds after it overwrite within FLYX_ROUND_SLOTS rounds, and a
// ring whose entries lag, KvBuf::lags); or that rest (the other rings' sinks and windows: flyx_seq::ckp_late).  The
// window of a DFlash2 drafter's context ring is in no slot: copy_draft_window moves it, between the ring and the
// sequence's draft_replay.
enum class CkpPart { all, now, late };
bool copied_late(const KvBuf& kb);
size_t checkpoint_blocks(const flyx_seq* s);
// How many of them checkpoint slot c has.
size_t checkpoint_blocks_laid(const flyx_seq* s, int c);
// Every block `which` moves, as ensure_checkpoint_block.
bool ensure_checkpoint_slot(flyx_seq* s, int c, CkpPart which, int pos, bool may_wait = true);
void late_flush(flyx_seq* s);
// Beside a round of `rows` rows just launched: the round's share of the page-locked blocks late_copy fills
// (late_blocks_due), at the pace the sequence's rounds keep rows, those of the copy due first ahead.  The driver locks
// some 2 GB/s, and a checkpoint of a 12B model's windows takes hundreds of megabytes: locked at once they would hold up
// the launch that needs them for many rounds, and locked at the checkpoint every first token would wait for memory a
// short reply never uses.  One a round takes the host little longer than the round in flight takes the device, and
// page-locking waits for no stream; unpinning waits for them all, so nothing is unpinned here (may_wait).  A block the
// driver refuses, or that needs room made, is asked for again at the copy, and the checkpoint given up there.
void late_ahead(flyx_seq* s, int rows);

}  // namespace flyx::cuda
