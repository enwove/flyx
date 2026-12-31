// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What sessions take of a memory budget, as the engine's load, its sessions and its prompt passes count it
// (core/exec/engine_room.cpp).
#pragma once

#include <cstddef>
#include <cstdint>

#include "core/exec/engine.h"

namespace flyx {

// Where --auto reads K/V in host memory through its low-bit copy: the positions the GPU keeps at least, read exactly.
constexpr int kLeastExactKv = 4096;

// The frozen decode budget already paid for the configured fixed arenas. Automatic
// concurrency can open more sessions after load. Live prefill budgets see those in free
// memory directly and must not charge them again.
void debit_extra_arenas(plan::PrefillBudgets& budget, const flyx_seq_size& size,
                        size_t sessions, int committed);

// A solved decode layout against the budgets it was solved in.
plan::ContextFit decode_layout_fit(const plan::UnifiedPlan& layout, const plan::PrefillBudgets& budget,
                                    bool before_weights = false);

// Native WDDM reports a backend floor, WSL signals paged memory. Session
// admission and the steady plan must agree on how much of that floor is paid.
struct SessionKeep {
  uint64_t kept = 0, session = 0;
  bool wddm = false;
};
SessionKeep session_keep(uint64_t total, int64_t user_reserve, uint64_t live_floor, uint64_t device_floor,
                         uint64_t granularity);

}  // namespace flyx
