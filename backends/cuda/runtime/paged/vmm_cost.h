// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What mapping device memory costs here: the driver's calls on one granule, timed once a device.
#pragma once

#include "flyx/backend_abi.h"

#include <cstddef>

namespace flyx::cuda::paged {

flyx_res_vmm_cost vmm_call_cost(int device, size_t granule);

}  // namespace flyx::cuda::paged
