// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <stdexcept>

namespace flyx::cuda {

struct CudaError : std::runtime_error {
  using std::runtime_error::runtime_error;
};
struct CudaContextFatal : CudaError {
  using CudaError::CudaError;
};
struct OutOfDeviceMemory : CudaError {
  using CudaError::CudaError;
};
// The driver refused pinned host memory (a host page of mapped experts): the machine's memory is short, not the GPU's,
// so a load that keeps fewer experts on the GPU would only ask more of it.
struct OutOfHostMemory : CudaError {
  using CudaError::CudaError;
};
// The driver refused one of a page move's remaps (WDDM does now and then, for a moment): the move stopped there, the
// tables it keeps (a page's handle) as before the call, which the caller maps again (remap_expert_page).  Not the
// device's failure: a later move may succeed.
struct PageMoveRefused : std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace flyx::cuda
