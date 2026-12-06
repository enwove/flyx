// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for machine-wide commit room with page-file growth (backends/cuda/runtime/commit_room.h).
#include "backends/cuda/runtime/commit_room.h"
#include "core/interfaces/options.h"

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

void test_pinned_room_producer() {
  using flyx::cuda::PinnedRoomObservation;
  using flyx::cuda::resolve_pinned_room;
  // (1) WDDM query ok with budget == 0 -> rc == 0, *out == 0 (finite zero, never uncapped).
  {
    PinnedRoomObservation obs;
    obs.wddm_applicable = true;
    obs.wddm_query_ok = true;
    obs.wddm_budget = 0;
    obs.wddm_usage = 0;
    obs.commit_query_ok = true;
    obs.commit_capped = true;
    obs.commit_room_bytes = 16ull << 30;
    uint64_t out = UINT64_MAX;
    const int rc = resolve_pinned_room(obs, &out);
    check(rc == 0 && out == 0, "WDDM budget 0 with ok query yields finite 0");
  }
  // (2) WDDM query failed -> rc == -1 (unknown, NOT commit-only or UINT64_MAX).
  {
    PinnedRoomObservation obs;
    obs.wddm_applicable = true;
    obs.wddm_query_ok = false;
    obs.commit_query_ok = true;
    obs.commit_capped = true;
    obs.commit_room_bytes = 16ull << 30;
    uint64_t out = 12345;
    const int rc = resolve_pinned_room(obs, &out);
    check(rc == -1, "failed WDDM query stays unknown (never commit-only)");
    check(out == 12345, "unknown leaves out_room untouched");
  }
  // (3) Commit query failed -> rc == -1 (unknown).
  {
    PinnedRoomObservation obs;
    obs.wddm_applicable = true;
    obs.wddm_query_ok = true;
    obs.wddm_budget = 16ull << 30;
    obs.wddm_usage = 0;
    obs.commit_query_ok = false;
    uint64_t out = 0;
    check(resolve_pinned_room(obs, &out) == -1, "failed commit query stays unknown");
  }
  // (4) Confirmed uncapped (non-WDDM + uncapped commit, both ok) -> UINT64_MAX.
  {
    PinnedRoomObservation obs;
    obs.wddm_applicable = false;
    obs.wddm_query_ok = false;
    obs.commit_query_ok = true;
    obs.commit_capped = false;
    uint64_t out = 0;
    const int rc = resolve_pinned_room(obs, &out);
    check(rc == 0 && out == UINT64_MAX, "confirmed uncapped yields UINT64_MAX");
  }
  // (5) Finite positive -> exact min (preserves finite 0).
  {
    PinnedRoomObservation obs;
    obs.wddm_applicable = true;
    obs.wddm_query_ok = true;
    obs.wddm_budget = 8ull << 30;
    obs.wddm_usage = 0;
    obs.commit_query_ok = true;
    obs.commit_capped = true;
    obs.commit_room_bytes = 4ull << 30;
    uint64_t out = 0;
    const int rc = resolve_pinned_room(obs, &out);
    // wddm_room = pinned_left(8GiB,0) = 8GiB - max(512MiB,512MiB)=7.5GiB;
    // commit_left = pinned_left(4GiB,0)=3.5GiB; min is commit.
    const uint64_t expect = flyx::interfaces::pinned_left(4ull << 30, 0);
    check(rc == 0 && out == expect, "finite positive takes exact min");
  }
  // Null out_room -> -1.
  {
    PinnedRoomObservation obs;
    obs.wddm_applicable = false;
    obs.commit_query_ok = true;
    obs.commit_capped = false;
    check(resolve_pinned_room(obs, nullptr) == -1, "null out_room returns -1");
  }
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

void test_real_producer_pinned_room() {
  using flyx::cuda::CommitRoomQuery;
  using flyx::cuda::CommitRoomResult;
  using flyx::cuda::CommitRoomStatus;
  using flyx::cuda::WddmPinnedProbe;
  using flyx::cuda::commit_query_from_windows_result;
  using flyx::cuda::produce_free_pinned_ram_bytes;
  using flyx::cuda::query_commit_room;

  // (a) WDDM success with failed commit query -> unknown (-1), never WDDM-only room.
  {
    auto wddm_ok = []() -> WddmPinnedProbe {
      return {true, true, 16ull << 30, 1ull << 30};
    };
    auto commit_failed_via_win = []() -> CommitRoomQuery {
      return commit_query_from_windows_result(std::nullopt);
    };
    uint64_t out = 987654;
    const int rc = produce_free_pinned_ram_bytes(wddm_ok, commit_failed_via_win, &out);
    check(rc == -1 && out == 987654,
          "real producer: WDDM success + failed commit query stays unknown (-1), never WDDM-only");
  }

  // (b) Supported and confirmed uncapped -> reports uncapped (rc == 0, UINT64_MAX).
  {
    auto non_wddm = []() -> WddmPinnedProbe {
      return {false, false, 0, 0};
    };
    flyx::cuda::commit_room_for_test(UINT64_MAX);
    uint64_t out = 0;
    const int rc = produce_free_pinned_ram_bytes(non_wddm, query_commit_room, &out);
    flyx::cuda::commit_room_for_test(0);
    check(rc == 0 && out == UINT64_MAX,
          "real producer: supported and confirmed uncapped reports UINT64_MAX");
  }

  // (c) Commit source unavailable / unimplemented -> unknown (-1), never uncapped.
  {
    auto non_wddm = []() -> WddmPinnedProbe {
      return {false, false, 0, 0};
    };
    auto commit_unavail = []() -> CommitRoomQuery {
      return {CommitRoomStatus::unavailable, 0};
    };
    uint64_t out = 111222;
    const int rc = produce_free_pinned_ram_bytes(non_wddm, commit_unavail, &out);
    check(rc == -1 && out == 111222,
          "real producer: unavailable/unimplemented commit source stays unknown (-1)");
#if !defined(_WIN32)
    uint64_t live_out = 333444;
    const int live_rc = produce_free_pinned_ram_bytes(non_wddm, query_commit_room, &live_out);
    check(live_rc == -1 && live_out == 333444,
          "real producer: non-Windows unimplemented query_commit_room stays unknown (-1)");
#endif
  }

  // Positive control: WDDM ok + capped Windows result takes exact min.
  {
    auto wddm_ok = []() -> WddmPinnedProbe {
      return {true, true, 16ull << 30, 0};
    };
    auto commit_ok = []() -> CommitRoomQuery {
      return commit_query_from_windows_result(CommitRoomResult{4ull << 30, false, {}});
    };
    uint64_t out = 0;
    const int rc = produce_free_pinned_ram_bytes(wddm_ok, commit_ok, &out);
    const uint64_t expect = flyx::interfaces::pinned_left(4ull << 30, 0);
    check(rc == 0 && out == expect,
          "real producer: WDDM ok + finite commit takes exact min");
  }
}

void test_real_abi_free_pinned_ram_bytes() {
  struct ResetProbes {
    ~ResetProbes() {
      flyx::cuda::set_pinned_room_probes_for_test(nullptr, nullptr);
      flyx::cuda::commit_room_for_test(0);
    }
  } reset;

  // Null out_room through real ABI entry refuses.
  {
    check(flyx::cuda::free_pinned_ram_bytes(nullptr) == -1,
          "real ABI entry: null out_room returns -1");
  }

  // Simulated Windows commit-query failure injected BELOW real ABI entry
  // flyx::cuda::free_pinned_ram_bytes(&out): must return -1 after exactly 1
  // commit read (never falling back to uncapped or sentinel).
  {
    int commit_reads = 0;
    flyx::cuda::set_pinned_room_probes_for_test(
        [&]() -> std::optional<flyx::cuda::CommitRoomResult> {
          ++commit_reads;
          return std::nullopt;
        },
        []() -> flyx::cuda::WddmPinnedProbe {
          return {true, true, 16ull << 30, 1ull << 30};
        });
    uint64_t out = 987654;
    const int rc = flyx::cuda::free_pinned_ram_bytes(&out);
#if defined(_WIN32)
    check(rc == -1 && out == 987654 && commit_reads == 1,
          "real ABI entry: Windows commit failure returns -1 after 1 commit read (leaves sentinel)");
#else
    check(rc == -1 && out == 987654,
          "real ABI entry: unavailable commit returns -1 (leaves sentinel)");
#endif
  }

  // Real ABI entry with finite commit + WDDM ok takes exact min after 1 read.
  {
    int commit_reads = 0;
    flyx::cuda::set_pinned_room_probes_for_test(
        [&]() -> std::optional<flyx::cuda::CommitRoomResult> {
          ++commit_reads;
          return flyx::cuda::CommitRoomResult{4ull << 30, false, {}};
        },
        []() -> flyx::cuda::WddmPinnedProbe {
          return {true, true, 16ull << 30, 0};
        });
    uint64_t out = 0;
    const int rc = flyx::cuda::free_pinned_ram_bytes(&out);
#if defined(_WIN32)
    const uint64_t expect = flyx::interfaces::pinned_left(4ull << 30, 0);
    check(rc == 0 && commit_reads == 1 && out == expect,
          "real ABI entry: WDDM ok + finite commit returns exact min after 1 read");
#else
    check(rc == -1, "real ABI entry: non-Windows unimplemented commit returns -1");
#endif
  }

  // Real ABI entry preserves finite WDDM Budget == 0 as exhausted 0 (never uncapped).
  {
    flyx::cuda::set_pinned_room_probes_for_test(
        []() -> std::optional<flyx::cuda::CommitRoomResult> {
          return flyx::cuda::CommitRoomResult{4ull << 30, false, {}};
        },
        []() -> flyx::cuda::WddmPinnedProbe {
          return {true, true, 0, 0};
        });
    uint64_t out = 555;
    const int rc = flyx::cuda::free_pinned_ram_bytes(&out);
#if defined(_WIN32)
    check(rc == 0 && out == 0,
          "real ABI entry: WDDM query_ok with Budget==0 returns finite 0");
#else
    check(rc == -1 && out == 555, "real ABI entry: non-Windows unimplemented commit stays -1");
#endif
  }

  // Real ABI entry returns -1 on WDDM query failure even when commit succeeds.
  {
    flyx::cuda::set_pinned_room_probes_for_test(
        []() -> std::optional<flyx::cuda::CommitRoomResult> {
          return flyx::cuda::CommitRoomResult{4ull << 30, false, {}};
        },
        []() -> flyx::cuda::WddmPinnedProbe {
          return {true, false, 0, 0};
        });
    uint64_t out = 777;
    const int rc = flyx::cuda::free_pinned_ram_bytes(&out);
    check(rc == -1 && out == 777,
          "real ABI entry: WDDM query failure returns -1 even with finite commit");
  }
}

}  // namespace

int main() {
  test_growth_counted();
  test_limited_by_volume_free();
  test_limited_by_max_size();
  test_at_maximum_keeps_today_bound();
  test_query_failures_fall_back();
  test_nt_path_conversion();
  test_pinned_room_producer();
  test_override_and_live();
  test_real_producer_pinned_room();
  test_real_abi_free_pinned_ram_bytes();
  std::printf("commit_room_test: ok\n");
  return 0;
}
