// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Repro only: FLYX_CUDA_FAULT_LOOKUP=N faults the context at the N-th dependent launch after the first lookup round.
#pragma once
#include <atomic>

#include <cuda_runtime_api.h>

namespace flyx::cuda {
inline std::atomic<int> g_fault_countdown{-1};
inline cudaStream_t g_fault_stream = nullptr;
}  // namespace flyx::cuda
