// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The runs a streamed piece spends on the device in one pass, and what crosses the link for each: the walk
// (core/plan/resource_walk.h) places them, the arena packs them.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/byte_spans.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {

// One stay on the device: steps first..last.
struct PieceRun {
  int first = 0, last = 0;
  // The linear range it takes in the arena, the hull of its reads, and how many of those bytes no use reads (the gap
  // between two planes: reserved, never acquired).
  uint64_t begin = 0, bytes = 0;
  uint64_t padding = 0;
  // What it reads is either copied in before `first` or produced on the device: growing K/V and ShortConv state has no
  // host copy when its run starts, so those bytes are allocated with no copy.
  ByteSpans pulls, allocates;
  // Whether its writes go back to the host at the end of `last` (the object outlives the pass, or a later run reads
  // it), and what of it.
  bool writes_back = false;
  ByteSpans write_backs;
};

struct PieceRuns {
  std::vector<PieceRun> runs;
  ByteSpans host_valid;  // the bytes the host copy holds after the pass: valid before it, pulled or written back
};

// `uses`: the piece's, in step order, at least one.  `hold`: keep it on the device between uses, one run.  Otherwise a
// run is a stretch of consecutive steps, and two runs become one where the later one's pull, `pull_ahead` steps before
// its first, would be issued before the earlier one is over.
PieceRuns plan_piece_runs(const interfaces::ResourceObject& object, std::span<const PieceUse> uses, bool hold,
                          int pull_ahead);

}  // namespace flyx::plan
