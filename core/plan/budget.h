// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure device/host memory accounting types and formulas (no backend calls; backend placement lives in core/exec/budget.h).
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

#include "core/plan/host_keep.h"
#include "core/resources/ledger.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

struct GpuHeld {
  uint64_t total = 0;  // the GPU's memory (0: the backend reports none)
  uint64_t others = 0, runtime = 0;
  bool runtime_known = false;
};

inline constexpr int kLeastCtx = 1024;

enum class CtxLimit { kNone, kGpu, kHost };

struct SessionPlan {
  flyx_seq_layout layout{};
  flyx_seq_size size{};
  uint64_t sizing_epoch = 0;  // a width change can alter the bill even if the original width comes back
};

struct Budget {
  Lease weights, workspace;
  uint64_t session_bytes = 0;
  uint64_t whole_bytes = 0;
  uint64_t sessions_room = 0;
  uint64_t device_reserve = 0;
  GpuHeld held;
  CtxLimit ctx_limit = CtxLimit::kNone;
  uint64_t ctx_need_more = 0;
  int ctx_host_cap = 0;
  flyx_seq_layout layout{0, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  uint64_t session_host_bytes = 0, host_budget = 0;
  uint64_t host_pageable_budget = UINT64_MAX;
  uint64_t session_host_mapped = 0;
  std::string tier_note;
  bool auto_exact = false;
  std::string copy_note;
  int declined_pair_host_rows = 0;
  int declined_pair_copies = 0;
  std::string switch_note;
  bool switch_measured = false;
  flyx_strata_report switch_report{};
  bool oom = false;
  bool pinned_counted = false;
  bool pinned_limited = false;
};

struct KvTiers {
  int gpu = -1;
  int64_t ram = -1;
  int copy_gpu = -1;
  uint64_t reserved = 0;
  int64_t vram_reserve = -1;
  uint64_t min_vram_reserve = 0;
  uint64_t vram_reserve_paid = 0;
  int64_t ram_reserve = -1;
  int method = FLYX_KV_READ_ALL, method_arg = 0;
  bool gpu_paged = false;
  bool allow_auto_exact = true;
  int strata_from = FLYX_STRATA_INHERIT;
  uint64_t min_workspace = 0;
  HostKeepProfile host_keep_profile;
  bool pageable_host = false;
};

uint64_t host_budget(const KvTiers& tiers, const os::HostMemory& mem);
uint64_t host_budget(const KvTiers& tiers);
uint64_t host_pageable_budget(const KvTiers& tiers, const os::HostMemory& mem);
uint64_t host_pageable_budget(const KvTiers& tiers);

uint64_t device_reserve(uint64_t total_vram, bool gpu_paged);
uint64_t effective_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes,
                                  uint64_t min_floor = 0, uint64_t paid = 0);

GpuHeld held_of(const flyx_memory_info& mi);
std::string held_note(const GpuHeld& h);
bool closable(const GpuHeld& h);
std::string oom_fix_advice(bool has_others, bool has_drafter);
std::string ctx_limit_note(const Budget& b);

int copy_words(int head_dim, int bits);
uint64_t copy_position_bytes(const flyx_model_desc& model, int bits);
int auto_kv_switch(const flyx_load_estimate& target, uint64_t device_room);

// Fix 1 Point 2 (Section 3): auto switch from the old default path's rule on
// the same budget-fit probe layout (all weights resident). Pure, no backend
// calls, no clocks. NEVER reads R0. Old evidence (measured) path stays OFF
// under the new planner. Returns the switch and whether it is exact everywhere
// (rule reaches the context limit, no low-bit copy needed).
inline constexpr int kAutoExactFloor = 4096;
struct AutoFitSwitch {
  int kv_full_precision_rows = INT32_MAX;
  bool exact_everywhere = false;
};
inline AutoFitSwitch auto_fit_switch(int target_ctx, int auto_from, int probe_device_positions) {
  const int ctx = std::max(0, target_ctx);
  const int raw = std::min(auto_from, std::max(0, probe_device_positions));
  if (raw >= ctx) return {ctx, true};
  int sw = (raw / kAutoExactFloor) * kAutoExactFloor;
  if (sw < kAutoExactFloor) sw = std::min(ctx, kAutoExactFloor);
  if (sw >= ctx) return {ctx, true};
  return {sw, false};
}

constexpr uint64_t kCopyRoundFloor = 128ull << 20;

}  // namespace flyx::plan
