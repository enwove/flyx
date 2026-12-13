// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

namespace flyx::interfaces {

// Only the legacy binder consumes these options. Both Engine and a direct CUDA open enforce this contract.
inline constexpr const char* kRetiredExpertOptions[] = {
    "expert_hybrid_share", "expert_hybrid_mode", "expert_hybrid_cache", "expert_split_strict",
    "expert_cpu_order",    "expert_cpu_planes",  "expert_cpu_profile",  "expert_cpu_pool",
    "expert_cpu_handoff",  "expert_cpu_driver",  "expert_ticket",       "expert_mapped_output",
    "expert_adapt",        "expert_load_order",   "expert_load_caches",  "expert_relocate_batch",
    "expert_bank_experts", "expert_probe_rounds",
};
inline constexpr const char* kRetiredExpertAdvice =
    " is retired. Remove it to use planned expert placement and routing, or use expert_hybrid=0 for GPU-only compute.";

}  // namespace flyx::interfaces
