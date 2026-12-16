// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace flyx::cuda {

// Whether a visit of `top_k` routes is expected to select at least one of a layer's `cold` host experts out of
// `experts`, routing uniform (top_k * cold / experts >= 1).  Below it the plan concentrates the misses in fewer layers
// (plan_offload).
inline bool expects_cold_route(int64_t experts, int64_t cold, int64_t top_k) { return cold * top_k >= experts; }
// The prompt rows from which a pass routes, on average, at least once to each of `experts`: ceil(experts / top_k),
// the least pass that stages a layer's cold experts unless option expert_prefill_min (or the GPU's table) says.
inline int rows_per_expert_route(int experts, int top_k) { return 1 + (experts - 1) / top_k; }

}  // namespace flyx::cuda
