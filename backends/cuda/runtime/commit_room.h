// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Machine-wide commit room (Windows: current commit headroom plus reachable page-file growth, bounded per page file
// by its maximum size and its volume's free space; UINT64_MAX where no host commit limit applies).
//
// CUDA-free so both the CUDA backend (page-locked budget and CPU-path commit guard) and CPU-only unit tests share the
// exact same implementation.
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace flyx::cuda {

struct PageFileInfo {
  uint64_t current_bytes = 0;  // current allocated size on disk (TotalSize * page_size)
  uint64_t max_bytes = 0;      // configured or OS-computed maximum size (MaximumSize * page_size)
  std::string volume;          // volume key; page files sharing a volume share its free space
};

struct CommitRoomInput {
  uint64_t current_headroom = 0;  // current commit limit minus committed bytes (ullAvailPageFile)
  bool pagefiles_ok = false;      // whether the OS page-file query succeeded
  std::vector<PageFileInfo> pagefiles;
};

struct CommitRoomResult {
  uint64_t room = 0;       // reachable commit room in bytes (< UINT64_MAX)
  bool fell_back = false;  // true if any query failed and room fell back to current_headroom
  std::string fallback_reason;
};

// Queries free bytes on a page file's volume. Returns true and writes *free_bytes on success.
using VolumeFreeFn = std::function<bool(const std::string& volume, uint64_t* free_bytes)>;

// Reachable commit room from injected OS figures: current_headroom plus each page file's remaining growth (up to
// max_bytes - current_bytes and no more than the remaining free space on its volume). If pagefiles_ok is false or any
// volume free-space query fails, falls back to current_headroom with fell_back = true.
CommitRoomResult compute_commit_room(const CommitRoomInput& in, const VolumeFreeFn& volume_free);

// Converts an NT page-file path (e.g. \??\C:\pagefile.sys, \??\Volume{...}\pagefile.sys,
// \Device\HarddiskVolume3\pagefile.sys) to a Win32 directory path accepted by GetDiskFreeSpaceExW.
// Returns an empty string if the path has no recognizable directory prefix.
std::wstring nt_pagefile_dir_path(std::wstring_view nt_path);

// Producer-level pinned-room observation (ABI 89): the two independent
// sources the CUDA producer reads. wddm_* is Windows' DXGI non-local
// segment (applicable only on _WIN32); commit_* is the machine-wide
// reachable commit room. Unknown stays unknown, never guessed.
struct PinnedRoomObservation {
  bool wddm_applicable = false;  // true on _WIN32, false elsewhere
  bool wddm_query_ok = false;    // DXGI QueryVideoMemoryInfo succeeded (NO Budget>0 filter)
  uint64_t wddm_budget = 0;      // info.Budget where query_ok (0 is a finite exhausted zero)
  uint64_t wddm_usage = 0;       // info.CurrentUsage where query_ok
  bool commit_query_ok = false;  // OS commit query succeeded (GlobalMemoryStatusEx / meminfo)
  bool commit_capped = false;    // true where commit_room_bytes is a finite bound
  uint64_t commit_room_bytes = 0;  // finite commit room where capped
};

enum class CommitRoomStatus {
  capped,       // finite bound in room_bytes (< UINT64_MAX)
  uncapped,     // confirmed uncapped by the platform source
  unavailable,  // no commit-room reader implemented on this platform
  failed,       // OS commit query failed
};

struct CommitRoomQuery {
  CommitRoomStatus status = CommitRoomStatus::unavailable;
  uint64_t room_bytes = 0;  // valid when status == CommitRoomStatus::capped
};

struct WddmPinnedProbe {
  bool applicable = false;  // true on _WIN32, false elsewhere
  bool ok = false;          // DXGI QueryVideoMemoryInfo succeeded (NO Budget>0 filter)
  uint64_t budget = 0;      // info.Budget where ok
  uint64_t usage = 0;       // info.CurrentUsage where ok
};

// Pure producer resolver: exact remaining page-locked host bytes.
// Returns 0 with *out_room set on known room (finite 0..UINT64_MAX-1,
// UINT64_MAX uncapped), -1 on unknown (leaves *out_room untouched, except
// clearing where the caller passed a valid pointer is NOT done: unknown
// stays unknown). Rules:
//  1. !out_room -> -1.
//  2. wddm_applicable && !wddm_query_ok -> -1 (failed WDDM never becomes
//     commit-only or UINT64_MAX).
//  3. !commit_query_ok -> -1.
//  4. wddm applicable+ok: wddm_room = (budget==0) ? 0 : pinned_left(budget, usage).
//  5. commit_capped: commit_left = (bytes==0) ? 0 : pinned_left(bytes, 0).
//  6. !wddm_applicable && !commit_capped -> UINT64_MAX (both confirmed uncapped).
//  7. Otherwise the minimum of the applicable finite bounds (preserves 0).
int resolve_pinned_room(const PinnedRoomObservation& obs, uint64_t* out_room);

// Queries the platform's machine-wide commit room with explicit query status
// (never conflating query failure or missing reader with confirmed uncapped).
CommitRoomQuery query_commit_room();

// Converts an optional Windows commit-room result into explicit CommitRoomQuery
// (std::nullopt -> failed, never uncapped).
CommitRoomQuery commit_query_from_windows_result(const std::optional<CommitRoomResult>& res);

// Real producer path for ABI 89 free_pinned_ram_bytes: reads WDDM and commit
// probes, maps them into PinnedRoomObservation without conflating failure or
// unavailability with uncapped, and resolves the exact remaining pinned room.
int produce_free_pinned_ram_bytes(const std::function<WddmPinnedProbe()>& query_wddm,
                                  const std::function<CommitRoomQuery()>& query_commit, uint64_t* out_room);

// Records the Windows DXGI adapter LUID from CUDA device properties and queries
// WDDM segment usage/budget (non_local or local) cleanly without CUDA deps.
void set_wddm_adapter_luid(const uint8_t luid[8]);
WddmPinnedProbe query_wddm_video_memory(bool non_local);

// Exact ABI 89 producer entrypoint wired into flyx_backend_api::free_pinned_ram_bytes.
int free_pinned_ram_bytes(uint64_t* out_room);

// Testing hooks injected below free_pinned_ram_bytes to simulate Windows
// commit-query failures or WDDM probes without bypassing the real ABI entry.
using WindowsCommitProbeFn = std::function<std::optional<CommitRoomResult>()>;
using WddmProbeFn = std::function<WddmPinnedProbe()>;
void set_pinned_room_probes_for_test(WindowsCommitProbeFn windows_commit_probe, WddmProbeFn wddm_probe);

// Single commit-room reader used by the page-locked budget (host_pinned_budget / host_pinned) and the CPU-path guard
// (check_cpu_path_host_commit / resolve_expert_path). Returns UINT64_MAX where no host commit cap applies.
uint64_t commit_room();

// Testing: override what commit_room() returns in place of the system's figure (0 restores the system's reading).
void commit_room_for_test(uint64_t bytes);

// Controls whether a page-file/volume query fallback logs a -v diagnostic line to stderr (at most once per verbose
// load).
void set_commit_room_verbose(bool verbose);

// Windows: if current commit headroom (ullAvailPageFile) is below `bytes`, synchronously extend the page file via an
// untouched VirtualAlloc(MEM_RESERVE | MEM_COMMIT) + VirtualFree before large page-locked host allocations (model
// load and session host arena). Prevents WDDM from failing an allocation while the page file grows and poisoning
// retries with CUDA 208 (resource already mapped).
// Returns false only if Windows refuses to commit `bytes` at all (so the caller skips the allocation cleanly).
// Always returns true off Windows or when ullAvailPageFile already covers `bytes`.
bool ensure_commit_headroom(size_t bytes);

}  // namespace flyx::cuda
