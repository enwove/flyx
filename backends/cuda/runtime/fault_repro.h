// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Repro only: FLYX_CUDA_FAULT_LOOKUP=N faults the context at the N-th dependent launch after the first lookup round.
#pragma once
#include <atomic>

#include <cuda_runtime_api.h>

namespace flyx::cuda {
inline std::atomic<int> g_fault_countdown{-1};
inline cudaStream_t g_fault_stream = nullptr;
// FLYX_CUDA_FAULT_SOFT=1: the launch throws CudaContextFatal and leaves the context alive (the backend latches the
// device as lost while queued work still runs), as a WDDM out-of-memory launch whose sync kept failing might.
inline bool g_fault_soft = false;
inline std::atomic<bool> g_fault_fired{false};
}  // namespace flyx::cuda
