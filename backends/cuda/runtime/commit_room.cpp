// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Machine-wide commit room (Windows: current commit headroom plus reachable page-file growth, bounded per page file
// by its maximum size and its volume's free space; UINT64_MAX elsewhere).
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "backends/cuda/runtime/commit_room.h"
#include "core/interfaces/options.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cwchar>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace flyx::cuda {

namespace {
std::atomic<uint64_t> g_commit_room_for_test{0};  // testing only: 0 reads the system's figure
std::atomic<bool> g_commit_verbose{false};
std::atomic<bool> g_commit_fallback_logged{false};
}  // namespace

std::wstring nt_pagefile_dir_path(std::wstring_view nt_path) {
  if (nt_path.empty()) return {};
  std::wstring path;
  bool extended = false;
  if (nt_path.size() >= 4 && nt_path.substr(0, 4) == L"\\??\\") {
    path = L"\\\\?\\";
    path.append(nt_path.substr(4));
    extended = true;
  } else if (nt_path.size() >= 8 && nt_path.substr(0, 8) == L"\\Device\\") {
    path = L"\\\\?\\GLOBALROOT";
    path.append(nt_path);
    extended = true;
  } else {
    path.assign(nt_path);
  }
  const size_t last_sep = path.find_last_of(L"\\/");
  if (last_sep == std::wstring::npos) return {};
  if (extended && last_sep < 4) return {};
  if (!extended && last_sep == 0) return {};
  return path.substr(0, last_sep + 1);
}

CommitRoomResult compute_commit_room(const CommitRoomInput& in, const VolumeFreeFn& volume_free) {
  constexpr uint64_t kMaxFinite = UINT64_MAX - 1;  // UINT64_MAX is the "uncapped / unknown" sentinel
  const uint64_t base = std::min(in.current_headroom, kMaxFinite);
  if (!in.pagefiles_ok) return {base, true, "page-file query failed"};

  std::map<std::string, uint64_t> vol_remaining;
  uint64_t growth = 0;
  for (const PageFileInfo& pf : in.pagefiles) {
    const uint64_t by_max = pf.max_bytes > pf.current_bytes ? pf.max_bytes - pf.current_bytes : 0;
    if (by_max == 0) continue;
    if (pf.volume.empty()) return {base, true, "page-file volume path could not be resolved"};
    auto it = vol_remaining.find(pf.volume);
    if (it == vol_remaining.end()) {
      uint64_t free_bytes = 0;
      if (!volume_free || !volume_free(pf.volume, &free_bytes))
        return {base, true, "volume free-space query failed for " + pf.volume};
      it = vol_remaining.emplace(pf.volume, free_bytes).first;
    }
    const uint64_t add = std::min(by_max, it->second);
    it->second -= add;
    growth += std::min(add, kMaxFinite - growth);
  }
  const uint64_t room = base > kMaxFinite - growth ? kMaxFinite : base + growth;
  return {room, false, {}};
}

#if defined(_WIN32)
namespace {

using NtStatus = long;
constexpr NtStatus kStatusInfoLengthMismatch = static_cast<NtStatus>(0xC0000004L);
constexpr ULONG kSystemPageFileInformationEx = 144;  // 0x90

struct NtUnicodeString {
  USHORT Length;
  USHORT MaximumLength;
  PWSTR Buffer;
};

struct SystemPageFileInformation {
  ULONG NextEntryOffset;
  ULONG TotalSize;   // current size in pages
  ULONG TotalInUse;  // in-use pages
  ULONG PeakUsage;   // peak usage in pages
  NtUnicodeString PageFileName;
};

struct SystemPageFileInformationEx {
  SystemPageFileInformation Info;
  ULONG MinimumSize;  // minimum size in pages
  ULONG MaximumSize;  // maximum size in pages
};

#if defined(_WIN64)
static_assert(sizeof(SystemPageFileInformationEx) == 40, "x64 SYSTEM_PAGEFILE_INFORMATION_EX size");
static_assert(offsetof(SystemPageFileInformationEx, MaximumSize) == 36, "x64 MaximumSize offset");
#endif

using NtQuerySystemInformationFn = NtStatus(NTAPI*)(ULONG SystemInformationClass, PVOID SystemInformation,
                                                    ULONG SystemInformationLength, PULONG ReturnLength);

std::string wide_to_utf8(const std::wstring& ws) {
  if (ws.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, ws.data(), int(ws.size()), nullptr, 0, nullptr, nullptr);
  if (n <= 0) return {};
  std::string out(size_t(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, ws.data(), int(ws.size()), out.data(), n, nullptr, nullptr);
  return out;
}

std::string normalized_volume_key(const std::wstring& dir_path) {
  std::wstring key = dir_path;
  std::wstring vol_root(std::max<size_t>(MAX_PATH, dir_path.size() + 16), L'\0');
  if (GetVolumePathNameW(dir_path.c_str(), vol_root.data(), DWORD(vol_root.size()))) {
    vol_root.resize(std::wcslen(vol_root.c_str()));
    if (!vol_root.empty()) key = std::move(vol_root);
  }
  for (wchar_t& c : key)
    if (c >= L'A' && c <= L'Z') c = wchar_t(c - L'A' + L'a');
  return wide_to_utf8(key);
}

std::optional<CommitRoomResult> query_windows_commit_room() {
  MEMORYSTATUSEX m{};
  m.dwLength = sizeof m;
  if (!GlobalMemoryStatusEx(&m)) return std::nullopt;
  const uint64_t avail = std::min<uint64_t>(m.ullAvailPageFile, UINT64_MAX - 1);

  SYSTEM_INFO si{};
  GetSystemInfo(&si);
  const uint64_t page_size = si.dwPageSize;
  if (page_size == 0) return CommitRoomResult{avail, true, "GetSystemInfo returned page size 0"};

  HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
  auto query_fn = ntdll ? reinterpret_cast<NtQuerySystemInformationFn>(GetProcAddress(ntdll, "NtQuerySystemInformation"))
                        : nullptr;
  if (!query_fn) return CommitRoomResult{avail, true, "NtQuerySystemInformation unavailable"};

  std::vector<uint8_t> buf(4096);
  ULONG ret_len = 0;
  NtStatus st = kStatusInfoLengthMismatch;
  for (int attempt = 0; attempt < 4; ++attempt) {
    ret_len = 0;
    st = query_fn(kSystemPageFileInformationEx, buf.data(), ULONG(buf.size()), &ret_len);
    if (st != kStatusInfoLengthMismatch) break;
    const ULONG next = ret_len > buf.size() ? ret_len + 256 : ULONG(buf.size()) * 2;
    if (next > (16u << 20)) break;
    buf.resize(next);
  }
  if (st < 0) {
    char msg[96];
    std::snprintf(msg, sizeof msg, "NtQuerySystemInformation(SystemPageFileInformationEx) status 0x%08lx",
                  static_cast<unsigned long>(st));
    return CommitRoomResult{avail, true, msg};
  }
  if (ret_len > buf.size()) ret_len = ULONG(buf.size());
  if (ret_len > 0 && ret_len < sizeof(SystemPageFileInformationEx))
    return CommitRoomResult{avail, true, "SystemPageFileInformationEx output truncated"};

  CommitRoomInput in;
  in.current_headroom = avail;
  in.pagefiles_ok = true;
  std::unordered_map<std::string, std::wstring> volume_dirs;

  if (ret_len >= sizeof(SystemPageFileInformationEx)) {
    size_t offset = 0;
    while (offset + sizeof(SystemPageFileInformationEx) <= ret_len) {
      const auto* entry = reinterpret_cast<const SystemPageFileInformationEx*>(buf.data() + offset);
      if (entry->Info.PageFileName.Length % sizeof(wchar_t) != 0)
        return CommitRoomResult{avail, true, "malformed page-file name length"};
      const size_t wlen = entry->Info.PageFileName.Length / sizeof(wchar_t);
      std::string vol_key;
      if (wlen > 0 && entry->Info.PageFileName.Buffer) {
        const std::wstring dir = nt_pagefile_dir_path(std::wstring_view(entry->Info.PageFileName.Buffer, wlen));
        if (!dir.empty()) {
          vol_key = normalized_volume_key(dir);
          volume_dirs.try_emplace(vol_key, dir);
        }
      }
      in.pagefiles.push_back(PageFileInfo{uint64_t(entry->Info.TotalSize) * page_size,
                                          uint64_t(entry->MaximumSize) * page_size, std::move(vol_key)});
      if (entry->Info.NextEntryOffset == 0) break;
      if (entry->Info.NextEntryOffset < sizeof(SystemPageFileInformationEx) ||
          entry->Info.NextEntryOffset > ret_len - offset ||
          ret_len - offset - entry->Info.NextEntryOffset < sizeof(SystemPageFileInformationEx))
        return CommitRoomResult{avail, true, "malformed SystemPageFileInformationEx offset"};
      offset += entry->Info.NextEntryOffset;
    }
  }

  auto volume_free = [&](const std::string& vol_key, uint64_t* free_bytes) -> bool {
    const auto it = volume_dirs.find(vol_key);
    if (it == volume_dirs.end()) return false;
    ULARGE_INTEGER total_free{};
    if (!GetDiskFreeSpaceExW(it->second.c_str(), nullptr, nullptr, &total_free)) return false;
    *free_bytes = total_free.QuadPart;
    return true;
  };
  return compute_commit_room(in, volume_free);
}

}  // namespace
#endif

uint64_t commit_room() {
  const uint64_t forced = g_commit_room_for_test.load(std::memory_order_relaxed);
  if (forced) return forced;
#if defined(_WIN32)
  if (const auto res = query_windows_commit_room()) {
    if (res->fell_back && g_commit_verbose.load(std::memory_order_relaxed) &&
        !g_commit_fallback_logged.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(stderr, "flyx-cuda: page-file growth unavailable (%s); using current commit headroom (%.2f GiB)\n",
                   res->fallback_reason.c_str(), double(res->room) / (1ull << 30));
    }
    return res->room;
  }
#endif
  return UINT64_MAX;
}

void commit_room_for_test(uint64_t bytes) { g_commit_room_for_test.store(bytes, std::memory_order_relaxed); }

void set_commit_room_verbose(bool verbose) {
  g_commit_verbose.store(verbose, std::memory_order_relaxed);
  if (verbose) g_commit_fallback_logged.store(false, std::memory_order_relaxed);
}

bool ensure_commit_headroom(size_t bytes) {
#if defined(_WIN32)
  if (bytes == 0) return true;
  MEMORYSTATUSEX m{};
  m.dwLength = sizeof m;
  if (!GlobalMemoryStatusEx(&m) || interfaces::pinned_left(m.ullAvailPageFile, 0) >= bytes) return true;
  // Exact inverse of interfaces::pinned_left: enough commit headroom for `bytes` plus pinned_left's reserve.
  const uint64_t pad = std::max<uint64_t>(512ull << 20, uint64_t(bytes) / 15);
  const size_t want = uint64_t(bytes) <= SIZE_MAX - pad ? size_t(uint64_t(bytes) + pad) : bytes;
  void* probe = VirtualAlloc(nullptr, want, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!probe && want > bytes) probe = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!probe) return false;
  VirtualFree(probe, 0, MEM_RELEASE);
  return true;
#else
  (void)bytes;
  return true;
#endif
}

}  // namespace flyx::cuda
