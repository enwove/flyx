// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Clean adapter in core/exec/ populating plan::BackendAbilities from the current
// flyx_backend_api and device/model capabilities (wired cleanly to Track 1's
// BackendAbilities query at integration without editing include/flyx/ now).
#pragma once

#include <cstdint>

#include "core/plan/backend_abilities.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

// Populates plan::BackendAbilities from `api`, optional `device_info`, and an
// optional open model handle `model` (used for query-only checks like
// set_expert_residency(model, -1, ...)). Never mutates device state.
plan::BackendAbilities query_backend_abilities(const flyx_backend_api* api,
                                               const flyx_device_info* dev = nullptr,
                                               flyx_bmodel* model = nullptr,
                                               uint64_t version = 1);

}  // namespace flyx::exec
