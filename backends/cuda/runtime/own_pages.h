// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Host pages of the process's own, for page-locked memory the driver's allocation refused: registered with the driver
// (cuda_register_host) at an address the process chose.  After a refused allocation the driver can refuse the next one
// at the address it picks again ("resource already mapped", Windows), which a retry of the same call meets again.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>

namespace flyx::cuda {

// `bytes` of committed pages, zeroed by the system, that `lock` page-locked; null where none were, *answer then the
// last refusal (cudaErrorMemoryAllocation where the system gave no pages).  Pages at an address the driver refuses
// (cuda_address_refused) are set aside and pages at another address tried: their memory is given back, the addresses
// stay reserved for the life of the process, so that no later allocation lands there.
void* locked_own_pages(size_t bytes, const std::function<cudaError_t(void*)>& lock, cudaError_t* answer);
void free_own_pages(void* p, size_t bytes);  // unlocked already

}  // namespace flyx::cuda
