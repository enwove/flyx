// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What going back to the decode layout costs after a prefill pass.
#pragma once

#include <string>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/pass_timing.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// Adds to `out` the bytes the decode layout of `to` needs back and their time: the weights only decode keeps on the
// device, less those the pass's idle tail already brings (PassTiming::tail_overlapped_decode_bytes), the K/V and
// recurrent state it reloads, and the mapping both need.  Non-empty: why it has no price.
std::string price_decode_return(const interfaces::ResourceManifest& manifest, const WalkPlan& plan,
                                const WalkResult& walk, const PrefillStepSpeeds& speeds,
                                const DecodeTransitionContext& to, PassTiming* out);

}  // namespace flyx::plan
