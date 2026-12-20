// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hybrid cold experts' hand-off bounds (weight-offload.md), one source for the planner that prices the CPU's part
// of a layer visit (core/plan/hardware_speeds.cpp) and the backend whose mailbox carries it
// (backends/cuda/kernels/hybrid_mailbox.h), so a price never assumes a hand-off the mailbox cannot hold.
#pragma once

namespace flyx::interfaces {

inline constexpr int kHybridMaxJobs = 8;  // experts one layer visit hands the CPU at most

}  // namespace flyx::interfaces
