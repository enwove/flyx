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
// Host memory refused (page-locked by the driver, pageable by the system): the machine's memory is short, not the
// GPU's, so a load that keeps fewer experts on the GPU would only ask more of it.
struct OutOfHostMemory : CudaError {
  using CudaError::CudaError;
};
// A publish failed after its copies had begun moving weights inside the pool, and one of them is left with no copy to
// read: the GPU holds no plan's contents any more, so every later call is refused like a failed context's.
struct DeviceStateLost : CudaError {
  using CudaError::CudaError;
};

}  // namespace flyx::cuda
