// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Host pages of the process's own, for page-locked memory the driver's allocation refused: registered with the driver
// (cuda_register_host) at an address the process chose.  After a refused allocation the driver can refuse the next one
// at the address it picks again ("resource already mapped", Windows), which a retry of the same call meets again.
#pragma once

#include <cstddef>

namespace flyx::cuda {

// The addresses own pages try after the driver refused its allocation's.
inline constexpr int kOwnPageAddresses = 2;

// Committed pages, zeroed by the system; null when it gives none.
void* own_pages(size_t bytes);
void free_own_pages(void* p, size_t bytes);

// Pages at an address the driver would not register: their memory given back, the addresses kept for the process, so
// that no later allocation lands there.  The addresses stay reserved for the life of the process, as intended: no
// memory behind them, and at most kOwnPageAddresses buffer sizes of addresses for each refused buffer.
void set_aside_own_pages(void* p, size_t bytes);

}  // namespace flyx::cuda
