// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <optional>
#include "core/os/os.h"
#include "core/resources/ledger.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

struct HostKeepProfile {
  bool has_measurement = false;
  uint64_t measured_extra = 0;
  uint64_t pin_overhead_ppm = 0;
  bool cgroup_kernel_accounted = false;

  uint64_t exec_working_set = 0;
  uint64_t load_runtime_growth = 0;
  uint64_t attempt_open_growth = 0;
  uint64_t attempt_lower_growth = 0;
};

struct SessionObservation {
  uint64_t extra = 0;
  uint64_t pin_overhead_ppm = 0;
  bool pin_overhead_measured = false;
};

uint64_t physical_host_floor(const os::HostMemory& mem, const HostKeepProfile& profile);

uint64_t host_keep(const os::HostMemory& mem, const HostKeepProfile& profile);

uint64_t host_pinnable_available(const os::HostMemory& mem, const HostKeepProfile& profile);

uint64_t host_room_for(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve,
                       const HostKeepProfile& profile, bool for_pinned = true);

struct HostBudget {
  uint64_t total, pageable;
};
HostBudget kv_host_budget(const os::HostMemory& mem, int64_t kv_ram, uint64_t reserved, int64_t ram_reserve,
                          const HostKeepProfile& profile = {});

uint64_t ple_host_room(const os::HostMemory& mem, uint64_t reserved, int64_t ram_reserve,
                       const HostKeepProfile& profile = {});

uint64_t sample_exec_working_set(const os::HostMemory& before_model);

bool observe_open(HostKeepProfile* profile, const os::HostMemory& before_open, const os::HostMemory& after_open,
                  uint64_t offloaded_pinned_bytes, uint64_t offloaded_pageable_bytes);

void observe_lower(HostKeepProfile* profile, const os::HostMemory& before_lower, const os::HostMemory& after_lower);

bool observe_first_session(HostKeepProfile* profile, const os::HostMemory& before_alloc,
                           const os::HostMemory& after_peak, uint64_t planned_host_bytes, uint64_t planned_mapped_bytes,
                           bool allow_decrease = false, uint64_t floor_extra = 0, uint64_t floor_ppm = 0,
                           SessionObservation* obs_out = nullptr);

std::string host_keep_key(const std::string& os_release, const std::string& driver_version, const std::string& backend,
                          const std::string& backend_build, const std::string& device, const os::HostMemory& mem);

bool host_keep_cache_enabled(const std::string& dir, const std::string& backend_opts);

std::string host_keep_path(const std::string& dir, const std::string& key);
std::optional<HostKeepProfile> read_host_keep(const std::string& dir, const std::string& key,
                                              uint64_t max_measured_extra = 0);
bool write_host_keep(const std::string& dir, const std::string& key, const HostKeepProfile& profile,
                     uint64_t max_measured_extra = 0);
struct FileBytes {
  uint64_t total = 0;
  uint64_t table = 0;

  uint64_t maybe_table = 0;
};

struct FitRoom {
  uint64_t gpu = 0;
  uint64_t host = 0;
  uint64_t ple_hot_bytes = 0;
  uint64_t pinned = UINT64_MAX;
};

enum class FileFitKind {
  kGpu,
  kHost,
  kTooBig,

  kUnknown,
};

struct FileFit {
  FileFitKind kind = FileFitKind::kTooBig;
  uint64_t gpu_bytes = 0, host_bytes = 0, disk_bytes = 0;
  int ple_placement = 0;
  bool past_pinned = false;
};

FileFit fit_file(const FileBytes& file, const FitRoom& room);

uint64_t host_room_after_switch(os::HostMemory mem, uint64_t served_host, uint64_t reserved, int64_t ram_reserve,
                                const HostKeepProfile& profile);
const char* fit_name(FileFitKind kind);
struct GpuHeld {
  uint64_t total = 0;
  uint64_t others = 0, runtime = 0;
  bool runtime_known = false;
};

enum class CtxLimit { kNone, kGpu, kHost };

struct SessionPlan {
  flyx_seq_layout layout{};
  flyx_seq_size size{};
  uint64_t sizing_epoch = 0;
};

struct Budget {
  Lease weights, workspace;
  uint64_t session_bytes = 0;
  uint64_t sessions_room = 0;
  uint64_t device_reserve = 0;
  uint64_t paged_device = 0;
  GpuHeld held;
  CtxLimit ctx_limit = CtxLimit::kNone;
  flyx_seq_layout layout{0, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  uint64_t session_host_bytes = 0, host_budget = 0;
  uint64_t session_host_mapped = 0;
};

uint64_t device_reserve(uint64_t total_vram, bool gpu_paged);
uint64_t effective_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes, uint64_t min_floor = 0);

int64_t signed_device_room(uint64_t free, uint64_t reserve);

bool wddm_device_memory(bool gpu_paged, uint64_t live_floor);

uint64_t session_room_device_reserve(uint64_t kept_reserve, bool wddm);

uint64_t steady_headroom_pad(uint64_t kept_reserve, bool wddm, bool decode_shape);

uint64_t prefill_workspace_growth(uint64_t requested, uint64_t released, bool wddm);

uint64_t session_device_bill(const flyx_seq_size& size, bool manifest_ready);

uint64_t pending_session_bytes(int committed, int allocated, bool owner_taken, uint64_t first_bytes,
                               uint64_t additional_bytes);

struct SessionRoomInputs {
  uint64_t total = 0;
  uint64_t free = 0;
  uint64_t reserve = 0;
  uint64_t leased = 0;
  uint64_t session_bill = 0;
  int sessions = 1;
  std::optional<uint64_t> additional_session_bill;
};
struct SessionRoom {
  bool known = false;
  uint64_t room = 0;
  uint64_t need = 0;
  uint64_t shortfall = 0;
  uint64_t ledger_budget = 0;

  bool fits() const { return shortfall == 0; }
};
SessionRoom session_room(const SessionRoomInputs& in);

GpuHeld held_of(const flyx_memory_info& mi);
std::string held_note(const GpuHeld& h);
bool closable(const GpuHeld& h);

int copy_words(int head_dim, int bits);
uint64_t copy_position_bytes(const flyx_model_desc& model, int bits);
struct Limits {
  uint64_t device_bytes = 0;
  uint64_t pinned_bytes = 0;
  uint64_t ram_bytes = 0;
  uint64_t carried_prefill_bytes = 0;
};

struct MemorySnapshot {
  uint64_t device_total_bytes = 0;
  uint64_t device_free_bytes = 0;
  uint64_t device_reserve_floor_bytes = 0;
  int64_t device_reserve_override_bytes = -1;
  uint64_t device_granularity_bytes = 0;
  bool gpu_memory_paged = false;
  uint64_t live_paged_pool_device_bytes = 0;
  uint64_t reclaimable_device_bytes = 0;
  uint64_t pending_unpaged_session_device_bytes = 0;
  uint64_t pending_prefill_carried_device_bytes = 0;

  uint64_t pinned_cap_bytes = 0;
  uint64_t pinned_usage_bytes = 0;
  uint64_t live_paged_pinned_bytes = 0;
  uint64_t reclaimable_pinned_bytes = 0;
  uint64_t pending_session_pinned_host_bytes = 0;

  uint64_t ram_available_bytes = 0;
  uint64_t legacy_freed_host_bytes = 0;
  uint64_t live_paged_host_bytes = 0;
};

uint64_t paged_prefill_device_reserve(uint64_t total_vram, bool gpu_paged, int64_t override_bytes,
                                      uint64_t live_reserve_floor, uint64_t granularity);

Limits compute_prefill_budgets(const MemorySnapshot& inputs);

uint64_t synced_steady_decode_device_bytes(uint64_t frozen_device_bytes, uint64_t post_device_bytes);

}  // namespace flyx::plan
