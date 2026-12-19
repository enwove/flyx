// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "core/plan/formula/capacity.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

SessionPlan plan_for_capacity(const flyx_backend_api* api, flyx_bmodel* bm, const SessionPlan& full, int capacity,
                              uint64_t device_room, uint64_t host_room, uint64_t host_pageable_room = UINT64_MAX);

}  // namespace flyx::plan
