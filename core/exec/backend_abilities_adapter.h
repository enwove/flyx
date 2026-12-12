// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <optional>

#include "core/interfaces/backend_abilities.h"
#include "core/plan/backend_abilities.h"

namespace flyx::exec {

std::optional<plan::BackendAbilities> query_backend_abilities(const flyx_backend_api* api, flyx_bmodel* model);
std::optional<interfaces::PrefillWorkspace> query_prefill_workspace(const flyx_backend_api* api, flyx_bmodel* model,
                                                                   int rows, interfaces::PrefillOrder order);

}  // namespace flyx::exec
