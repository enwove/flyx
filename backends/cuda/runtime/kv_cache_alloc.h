// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The K/V caches of a session (flyx_seq::kv), allocated or counted (s->dry) where kv_tier_plan.h and kv_cache_rules.h
// put them, with what they share: the stagings and their lane, the QSA layers' encoders and the copies' scratch.
#pragma once

#include "backends/cuda/runtime/kv_tier_plan.h"

namespace flyx::cuda {

void alloc_kv_caches(const flyx_bmodel* m, flyx_seq* s, const KvTierPlan& plan);

}  // namespace flyx::cuda
