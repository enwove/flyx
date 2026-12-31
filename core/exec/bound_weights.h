// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The shared weights a flat plan binds on the device, as the allocator's bound state names them.
#pragma once

#include <cstdint>
#include <memory>
#include <span>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

using WeightLayout = std::shared_ptr<const plan::ActiveWeightLayout>;

inline uint32_t kind_bit(int32_t kind) { return (kind >= 0 && kind < 32) ? (1u << uint32_t(kind)) : 0u; }

// The weights of the classes in `known` that `flat` binds resident, in its order: `bound` or `other` itself when that
// is what one of them holds.  `live`: the host tiers the backend reported by object (at most 1: a host copy, 2: none);
// an object without one takes the plan's word for its copies.  `fill`: FLYX_EXPERT_* by object; a vacant one is left
// out.
WeightLayout resident_weights(const plan::FlatResourcePlan& flat, uint32_t known, const WeightLayout& bound,
                              const WeightLayout& other = nullptr, std::span<const uint8_t> live = {},
                              std::span<const uint8_t> fill = {});

// The shared weights a flat plan binds resident (`bound` when it is the layout bound now). Known classes: the weight
// classes the manifest declares, all of whose objects are shared (a class with any other object is unprovable).
// nullptr: the flat plan does not mirror the manifest.
WeightLayout bound_weights(const interfaces::ResourceManifest& m, const plan::FlatResourcePlan& flat,
                           const WeightLayout& bound);

// `weights` restricted to the classes in `mask` (allocates only when the mask drops a known class).
WeightLayout restrict_weights(const WeightLayout& weights, const plan::FlatResourcePlan& flat, uint32_t mask);

}  // namespace flyx::exec
