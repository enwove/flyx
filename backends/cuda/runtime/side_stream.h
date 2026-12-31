// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Work on a second stream beside a pass's own (SideStream): forked from what the pass has launched so far, its end
// marked, joined where the pass first reads what it wrote.  A captured round's graph runs the two as parallel branches.
#pragma once

#include "backends/cuda/backend.h"

namespace flyx::cuda {

// Whether launches of L may go beside it (option side_stream).
inline bool has_side(const Launch& L) { return L.side && L.side->st && opts(L).side_stream; }

// What follows on the side starts once everything launched on `from` so far has ended.
inline void fork_side(const SideStream& side, cudaStream_t from) {
  CK(cudaEventRecord(side.fork, from));
  CK(cudaStreamWaitEvent(side.st, side.fork, 0));
}
// The side's work so far is what a join waits for.
inline void end_side(const SideStream& side) { CK(cudaEventRecord(side.join, side.st)); }
inline void join_side(const SideStream& side, cudaStream_t into) { CK(cudaStreamWaitEvent(into, side.join, 0)); }

// run(on): launches on the side, with a scratch of their own (null: none), forked from L's stream and ended; the caller
// joins them (join_side).
template <class Run>
void launch_beside(const SideStream& side, const Launch& L, const Scratch* scratch, Run&& run) {
  Launch on = L;
  on.st = side.st;
  on.scratch = scratch;
  on.side = nullptr;
  fork_side(side, L.st);
  run(static_cast<const Launch&>(on));
  end_side(side);
}

// In a capture, the side lets go of its last kernel once its end is marked: every branch waits on a fork of its own
// first, and kept, the kernel would be a dependency of the next one too.
inline void drop_side_tail(const SideStream& side) {
  cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(side.st, &capturing));
  if (capturing == cudaStreamCaptureStatusActive)
    CK(cudaStreamUpdateCaptureDependencies(side.st, nullptr, nullptr, 0, cudaStreamSetCaptureDependencies));
}

}  // namespace flyx::cuda
