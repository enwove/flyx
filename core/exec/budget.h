// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Backend-calling legacy budget placement functions (core/exec: the only layer that calls flyx_backend_api).
#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "core/plan/budget.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

enum class HostMemoryClass;

std::optional<HostMemoryClass> observed_qsa_host_memory_class(bool cuda_storage,
                                                           const std::optional<flyx_seq_size>& size);

SessionPlan plan_for_capacity(const flyx_backend_api* api, flyx_bmodel* bm, const SessionPlan& full, int capacity,
                              uint64_t device_room, uint64_t host_room, uint64_t host_pageable_room = UINT64_MAX);

bool account(const flyx_backend_api* api, flyx_bmodel* bm, bool has_drafter, bool mostly_bf16, int* max_ctx,
             int min_ctx, const KvTiers& tiers, ResourceLedger* ledger, Budget* out, std::string* err,
             bool longest = false);

bool refit_workspace(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, uint64_t sessions,
                     uint64_t host_room, ResourceLedger* ledger, Budget* out,
                     uint64_t host_pageable_room = UINT64_MAX);

bool place_in_room(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                   uint64_t room, uint64_t host_budget, flyx_seq_layout* layout, flyx_seq_size* size, int max_ctx = 0,
                   int32_t strata_from = FLYX_STRATA_ADVISE,
                   std::optional<uint64_t> host_pageable_budget = std::nullopt);

bool speed_frees_copies(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                        uint64_t speed, uint64_t copy_round);

void freeze_auto_switch(const flyx_backend_api* api, flyx_bmodel* bm, KvTiers* tiers, Budget* budget,
                        const flyx_strata_request* measure = nullptr, const ResourceLedger* ledger = nullptr,
                        int session_limit = 1);

bool place_in_room(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers, const Budget& budget,
                   uint64_t room, flyx_seq_layout* layout, flyx_seq_size* size);

void fit_second_session(const flyx_backend_api* api, flyx_bmodel* bm, const KvTiers& tiers,
                        const ResourceLedger& ledger, Budget* budget, bool preserve_placement = false);

}  // namespace flyx::plan
