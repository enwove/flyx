// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "flyx/backend_abi.h"

namespace flyx::interfaces {

// The backend fills the same plain data consumed by the planner. The optional ABI-90 tail is independently
// size-checked. An unavailable query supplies no facts about the backend.
using BackendAbilities = flyx_backend_abilities;
using ItemAbilities = flyx_item_abilities;
using PrefillWorkspace = flyx_prefill_workspace;

}  // namespace flyx::interfaces
