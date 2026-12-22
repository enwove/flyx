// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for machine-wide commit room with page-file growth (backends/cuda/runtime/commit_room.h).
#include "backends/cuda/runtime/commit_room.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <string>

namespace {

constexpr uint64_t GiB = 1ull << 30;

void check(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
  }
}

using flyx::cuda::CommitRoomInput;
using flyx::cuda::CommitRoomResult;
using flyx::cuda::PageFileInfo;
using flyx::cuda::compute_commit_room;
using flyx::cuda::nt_pagefile_dir_path;

void test_growth_counted() {
  // Single page file: 20 GiB current, 96 GiB max -> 76 GiB growth, 100 GiB free on volume.
  CommitRoomInput in;
  in.current_headroom = 2 * GiB;
  in.pagefiles_ok = true;
  in.pagefiles = {{20 * GiB, 96 * GiB, "c:\\"}};
  const std::map<std::string, uint64_t> free_map = {{"c:\\", 100 * GiB}};
  auto lookup = [&](const std::string& vol, uint64_t* out) {
    const auto it = free_map.find(vol);
    if (it == free_map.end()) return false;
    *out = it->second;
    return true;
  };
  const CommitRoomResult r = compute_commit_room(in, lookup);
  check(!r.fell_back && r.fallback_reason.empty(), "growth counted: no fallback");
  check(r.room == (2 + 76) * GiB, "growth counted: current headroom + (max - current)");

  // Multiple page files on distinct volumes: both growths add up.
  in.pagefiles = {{10 * GiB, 30 * GiB, "c:\\"}, {4 * GiB, 20 * GiB, "d:\\"}};
  const std::map<std::string, uint64_t> two_vols = {{"c:\\", 50 * GiB}, {"d:\\", 10 * GiB}};
  auto lookup2 = [&](const std::string& vol, uint64_t* out) {
    const auto it = two_vols.find(vol);
    if (it == two_vols.end()) return false;
    *out = it->second;
    return true;
  };
  const CommitRoomResult r2 = compute_commit_room(in, lookup2);
  check(!r2.fell_back, "multi-volume growth: no fallback");
  // C grows by min(20, 50) = 20 GiB; D grows by min(16, 10) = 10 GiB.
  check(r2.room == (2 + 20 + 10) * GiB, "multi-volume growth: sums per-volume bounded growth");
}

void test_limited_by_volume_free() {
  // Single page file can grow by 70 GiB by max, but only 12 GiB free on C:.
  CommitRoomInput in;
  in.current_headroom = 1 * GiB;
  in.pagefiles_ok = true;
  in.pagefiles = {{26 * GiB, 96 * GiB, "c:\\"}};
  auto lookup = [](const std::string&, uint64_t* out) {
    *out = 12 * GiB;
    return true;
  };
  const CommitRoomResult r = compute_commit_room(in, lookup);
  check(!r.fell_back, "limited by volume free: no fallback");
  check(r.room == (1 + 12) * GiB, "limited by volume free: capped at volume free space");

  // Volume has 0 bytes free -> no growth beyond current headroom.
  auto lookup_zero = [](const std::string&, uint64_t* out) {
    *out = 0;
    return true;
  };
  const CommitRoomResult r0 = compute_commit_room(in, lookup_zero);
  check(!r0.fell_back && r0.room == 1 * GiB, "zero free space adds zero growth");

  // Two page files on the same volume share its free space (cannot double-count).
  in.pagefiles = {{4 * GiB, 24 * GiB, "c:\\"}, {4 * GiB, 24 * GiB, "c:\\"}};
  int queries = 0;
  auto lookup_shared = [&](const std::string&, uint64_t* out) {
    ++queries;
    *out = 25 * GiB;
    return true;
  };
  const CommitRoomResult rs = compute_commit_room(in, lookup_shared);
  check(!rs.fell_back && queries == 1, "same-volume page files query volume once");
  check(rs.room == (1 + 25) * GiB, "same-volume page files share free space (20 + 5 = 25 GiB)");
}

void test_limited_by_max_size() {
  CommitRoomInput in;
  in.current_headroom = 3 * GiB;
  in.pagefiles_ok = true;
  in.pagefiles = {{20 * GiB, 32 * GiB, "c:\\"}};
  auto lookup = [](const std::string&, uint64_t* out) {
    *out = 500 * GiB;
    return true;
  };
  const CommitRoomResult r = compute_commit_room(in, lookup);
  check(!r.fell_back, "limited by MaximumSize: no fallback");
  check(r.room == (3 + 12) * GiB, "limited by MaximumSize: capped at max - current");
}

void test_at_maximum_keeps_today_bound() {
  CommitRoomInput in;
  in.current_headroom = 4 * GiB;
  in.pagefiles_ok = true;
  in.pagefiles = {{32 * GiB, 32 * GiB, "c:\\"}};
  bool queried = false;
  auto lookup = [&](const std::string&, uint64_t* out) {
    queried = true;
    *out = 500 * GiB;
    return true;
  };
  const CommitRoomResult r = compute_commit_room(in, lookup);
  check(!r.fell_back && !queried, "at maximum: no fallback and no unnecessary volume query");
  check(r.room == 4 * GiB, "at maximum: keeps today's current_headroom bound");

  // Current larger than max (e.g. setting lowered without reboot): also 0 growth.
  in.pagefiles = {{40 * GiB, 32 * GiB, "c:\\"}};
  const CommitRoomResult r_over = compute_commit_room(in, lookup);
  check(!r_over.fell_back && r_over.room == 4 * GiB, "current > max: 0 growth");

  // Paging file disabled (0 page files returned cleanly): keeps current_headroom, not a fallback.
  in.pagefiles.clear();
  const CommitRoomResult r_none = compute_commit_room(in, lookup);
  check(!r_none.fell_back && r_none.room == 4 * GiB, "no page files: keeps current_headroom without fallback");
}

void test_query_failures_fall_back() {
  // 1. OS page-file query failed (pagefiles_ok = false).
  CommitRoomInput in;
  in.current_headroom = 5 * GiB;
  in.pagefiles_ok = false;
  in.pagefiles = {{10 * GiB, 96 * GiB, "c:\\"}};
  auto ok_lookup = [](const std::string&, uint64_t* out) {
    *out = 100 * GiB;
    return true;
  };
  const CommitRoomResult r1 = compute_commit_room(in, ok_lookup);
  check(r1.fell_back && !r1.fallback_reason.empty() && r1.room == 5 * GiB,
        "page-file query failure falls back to current_headroom");

  // 2. Volume free-space query failed for the only page file.
  in.pagefiles_ok = true;
  auto fail_lookup = [](const std::string&, uint64_t*) { return false; };
  const CommitRoomResult r2 = compute_commit_room(in, fail_lookup);
  check(r2.fell_back && !r2.fallback_reason.empty() && r2.room == 5 * GiB,
        "volume free-space failure falls back to current_headroom");

  // 3. First volume succeeds, second volume fails -> any query failure falls back completely.
  in.pagefiles = {{10 * GiB, 30 * GiB, "c:\\"}, {10 * GiB, 30 * GiB, "d:\\"}};
  auto partial_lookup = [](const std::string& vol, uint64_t* out) {
    if (vol == "c:\\") {
      *out = 100 * GiB;
      return true;
    }
    return false;
  };
  const CommitRoomResult r3 = compute_commit_room(in, partial_lookup);
  check(r3.fell_back && !r3.fallback_reason.empty() && r3.room == 5 * GiB,
        "partial volume failure falls back to current_headroom");

  // 4. Empty volume path when page file has room to grow -> falls back.
  in.pagefiles = {{10 * GiB, 30 * GiB, ""}};
  const CommitRoomResult r4 = compute_commit_room(in, ok_lookup);
  check(r4.fell_back && !r4.fallback_reason.empty() && r4.room == 5 * GiB,
        "unresolved volume path falls back to current_headroom");
}

void test_nt_path_conversion() {
  check(nt_pagefile_dir_path(L"\\??\\C:\\pagefile.sys") == L"\\\\?\\C:\\", "\\??\\C:\\pagefile.sys");
  check(nt_pagefile_dir_path(L"\\??\\D:\\swap\\pagefile.sys") == L"\\\\?\\D:\\swap\\", "\\??\\D:\\swap\\pagefile.sys");
  check(nt_pagefile_dir_path(L"\\??\\Volume{1234}\\pagefile.sys") == L"\\\\?\\Volume{1234}\\",
        "\\??\\Volume{...}\\pagefile.sys");
  check(nt_pagefile_dir_path(L"\\Device\\HarddiskVolume3\\pagefile.sys") ==
            L"\\\\?\\GLOBALROOT\\Device\\HarddiskVolume3\\",
        "\\Device\\HarddiskVolume3\\pagefile.sys");
  check(nt_pagefile_dir_path(L"C:\\pagefile.sys") == L"C:\\", "C:\\pagefile.sys");
  check(nt_pagefile_dir_path(L"\\??\\pagefile.sys").empty(), "reject \\??\\ without volume");
  check(nt_pagefile_dir_path(L"pagefile.sys").empty(), "reject bare filename");
  check(nt_pagefile_dir_path(L"").empty(), "reject empty path");
}

// What query_commit_room says it knows: a failed query and a platform without a reader are never read as "uncapped".
void test_query_status() {
  using flyx::cuda::CommitRoomQuery;
  using flyx::cuda::CommitRoomStatus;
  using flyx::cuda::commit_query_from_windows_result;
  using flyx::cuda::query_commit_room;
  check(commit_query_from_windows_result(std::nullopt).status == CommitRoomStatus::failed,
        "a failed commit query is failed, never uncapped");
  const CommitRoomQuery read = commit_query_from_windows_result(CommitRoomResult{4 * GiB, false, {}});
  check(read.status == CommitRoomStatus::capped && read.room_bytes == 4 * GiB, "a commit room read is a cap");
  const CommitRoomQuery none = commit_query_from_windows_result(CommitRoomResult{0, false, {}});
  check(none.status == CommitRoomStatus::capped && none.room_bytes == 0, "no commit left is a cap of zero");

  flyx::cuda::commit_room_for_test(UINT64_MAX);
  check(query_commit_room().status == CommitRoomStatus::uncapped, "confirmed uncapped is uncapped");
  flyx::cuda::commit_room_for_test(4 * GiB);
  const CommitRoomQuery forced = query_commit_room();
  check(forced.status == CommitRoomStatus::capped && forced.room_bytes == 4 * GiB, "a finite room is a cap");
  flyx::cuda::commit_room_for_test(0);
#if defined(_WIN32)
  check(query_commit_room().status == CommitRoomStatus::capped, "Windows reads its commit room");
#else
  check(query_commit_room().status == CommitRoomStatus::unavailable, "no reader elsewhere: unavailable, not uncapped");
#endif
}

void test_override_and_live() {
  flyx::cuda::commit_room_for_test(7 * GiB);
  check(flyx::cuda::commit_room() == 7 * GiB, "commit_room_for_test overrides commit_room");
  flyx::cuda::commit_room_for_test(UINT64_MAX);
  check(flyx::cuda::commit_room() == UINT64_MAX, "commit_room_for_test(UINT64_MAX) disables cap");
  flyx::cuda::commit_room_for_test(0);
#if defined(_WIN32)
  const uint64_t live = flyx::cuda::commit_room();
  check(live < UINT64_MAX, "Windows live commit_room returns a finite byte count");
#else
  check(flyx::cuda::commit_room() == UINT64_MAX, "non-Windows commit_room is UINT64_MAX");
#endif
  check(flyx::cuda::ensure_commit_headroom(0), "ensure_commit_headroom(0) succeeds");
  check(flyx::cuda::ensure_commit_headroom(4096), "ensure_commit_headroom(4096) succeeds");
}

}  // namespace

int main() {
  test_growth_counted();
  test_limited_by_volume_free();
  test_limited_by_max_size();
  test_at_maximum_keeps_today_bound();
  test_query_failures_fall_back();
  test_nt_path_conversion();
  test_query_status();
  test_override_and_live();
  std::printf("commit_room_test: ok\n");
  return 0;
}
