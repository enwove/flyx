// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which step of a pass is the last to touch each part of the streaming arena: what may be copied into the arena beside
// the pass's last steps, and behind which of them (prepare_tail_decode_preload).
#pragma once

#include "backends/cuda/runtime/paged/span_overlap.h"
#include "backends/cuda/runtime/paged/step_lists.h"

#include <vector>

namespace flyx::cuda::paged {

struct ArenaTouches {
  // A piece touches its bytes until the step that releases it, the last one where none does; a step's workspace and
  // what it writes back, in that step.
  std::vector<StepSpan> touches;
  std::vector<StepSpan> write_backs;  // those of the touches a copy to the host reads
  // Pieces pulled straight into their decode slots (FLYX_RES_PIECE_PROMOTE), which stay there past the pass.
  std::vector<SpanRange> promoted;
};

ArenaTouches arena_touches(const StepLists& lists);

}  // namespace flyx::cuda::paged
