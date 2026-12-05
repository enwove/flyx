// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Compatibility bridge for the load's joint fit (unified planner RFC,
// sections 3.4 and 3.5): of the splits whose weights fit, the one whose
// rounds move the fewest bytes over the link at the requested context.
//
// What this file guarantees today: the default-path decision code (elastic
// fit beside the runtime, account()'s session placement, decode-round link
// bytes at the start/middle/end of the context, kJointGain/kJointTie
// selection with deterministic ties) keeps running unchanged for the old
// load path while FLYX_USE_NEW_PLANNER stays OFF. The byte-model math it
// prices with (cold experts, hosted copies, exact host positions, QSA
// arenas) is first-principles link bytes over the same mapped path, priced
// without rates in the choice.
//
// Who guarantees it after: core/plan/memory_size_calculator.h is the new L2
// owner of that byte model (MemorySizeCalculator, renamed from JointShape on
// its move into L2). This header keeps `using JointShape =
// MemorySizeCalculator;` as a temporary compatibility alias for untouched
// default-path callers in core/plan/ and core/exec/ until PR 3/4 removes
// those old callers, so ZERO existing callers break and ZERO default
// behavior changes. Helper definitions stay in joint_fit.cpp until that
// move; their declarations already live in the L2 header.
#pragma once

#include "core/plan/memory_size_calculator.h"

namespace flyx::plan {

// Temporary compatibility alias (source- and ABI-identical): old default-path
// callers keep naming JointShape while L2 owns MemorySizeCalculator.
using JointShape = MemorySizeCalculator;

}  // namespace flyx::plan
