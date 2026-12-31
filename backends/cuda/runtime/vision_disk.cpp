// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/vision_disk.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace flyx::cuda {

namespace {

std::atomic<uint64_t> g_seq{0};

#ifdef _WIN32
std::string win_err(DWORD code) {
  char buf[256] = {};
  const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, buf,
                                 sizeof(buf) - 1, nullptr);
  std::string s(buf, n);
  while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ')) s.pop_back();
  return s.empty() ? "error " + std::to_string(code) : s;
}
#endif

// One transfer of at most n bytes between p and the file from byte `at` on: the bytes moved (0: past its end), or -1
// and what failed.
int64_t transfer(intptr_t handle, bool write, char* p, size_t n, uint64_t at, std::string* err) {
#ifdef _WIN32
  OVERLAPPED ov{};
  ov.Offset = static_cast<DWORD>(at);
  ov.OffsetHigh = static_cast<DWORD>(at >> 32);
  const HANDLE h = reinterpret_cast<HANDLE>(handle);
  const DWORD want = static_cast<DWORD>(std::min<size_t>(n, 1u << 30));
  DWORD moved = 0;
  if (write ? WriteFile(h, p, want, &moved, &ov) : ReadFile(h, p, want, &moved, &ov)) return moved;
  *err = win_err(GetLastError());
#else
  const int fd = static_cast<int>(handle);
  ssize_t moved = 0;
  do {
    moved = write ? ::pwrite(fd, p, n, static_cast<off_t>(at)) : ::pread(fd, p, n, static_cast<off_t>(at));
  } while (moved < 0 && errno == EINTR);
  if (moved >= 0) return moved;
  *err = std::strerror(errno);
#endif
  return -1;
}

void transfer_all(intptr_t handle, bool write, void* data, size_t bytes, uint64_t at) {
  auto* p = static_cast<char*>(data);
  while (bytes > 0) {
    std::string why = "unexpected end of file";
    const int64_t moved = transfer(handle, write, p, bytes, at, &why);
    if (moved <= 0)
      throw std::runtime_error("vision disk store: " + std::string(write ? "write" : "read") + " failed: " + why +
                               (write ? " (check temp disk space or use --vision-device host)" : ""));
    p += moved;
    at += static_cast<uint64_t>(moved);
    bytes -= static_cast<size_t>(moved);
  }
}

}  // namespace

VisionDiskStore::~VisionDiskStore() { close(); }

void VisionDiskStore::close() {
  std::lock_guard<std::mutex> lk(map_mu_);
  if (map_base_) {
#ifdef _WIN32
    UnmapViewOfFile(map_base_);
#else
    ::munmap(const_cast<uint8_t*>(map_base_), map_len_);
#endif
    map_base_ = nullptr;
    map_len_ = 0;
  }
  map_tried_.store(false, std::memory_order_release);
  if (handle_ == -1) return;
#ifdef _WIN32
  CloseHandle(reinterpret_cast<HANDLE>(handle_));
#else
  ::close(static_cast<int>(handle_));
#endif
  handle_ = -1;
  size_ = 0;
}

void VisionDiskStore::ensure_open() {
  if (handle_ != -1) return;
#ifdef _WIN32
  wchar_t dir[MAX_PATH + 2] = {};
  const DWORD dlen = GetTempPathW(MAX_PATH + 1, dir);
  if (dlen == 0 || dlen > MAX_PATH)
    throw std::runtime_error("vision disk store: GetTempPathW failed (" + win_err(GetLastError()) + ")");
  const DWORD pid = GetCurrentProcessId();
  const ULONGLONG tick = GetTickCount64();
  for (int attempt = 0; attempt < 64; ++attempt) {
    const uint64_t id = g_seq.fetch_add(1, std::memory_order_relaxed);
    const std::wstring path = std::wstring(dir) + L"flyx-vis-" + std::to_wstring(pid) + L"-" + std::to_wstring(tick) +
                              L"-" + std::to_wstring(id) + L".bin";
    // FILE_ATTRIBUTE_NORMAL (not FILE_ATTRIBUTE_TEMPORARY) + FlushFileBuffers ensures Windows moves
    // written pages to the clean Standby list so GlobalMemoryStatusEx counts them as available RAM.
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, CREATE_NEW,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
      handle_ = reinterpret_cast<intptr_t>(h);
      size_ = 0;
      return;
    }
    const DWORD err = GetLastError();
    if (err != ERROR_FILE_EXISTS)
      throw std::runtime_error("vision disk store: cannot create temp file: " + win_err(err) +
                               " (use --vision-device host or gpu)");
  }
  throw std::runtime_error("vision disk store: could not create unique temp file (use --vision-device host or gpu)");
#else
  const char* env = std::getenv("TMPDIR");
  std::string dir = (env && *env) ? std::string(env) : std::string("/tmp");
  while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
  std::string tmpl = dir + "/flyx-vis-XXXXXX";
  const int fd = ::mkstemp(tmpl.data());
  if (fd < 0)
    throw std::runtime_error("vision disk store: cannot create temp file in " + dir + ": " + std::strerror(errno) +
                             " (use --vision-device host or gpu)");
  ::fcntl(fd, F_SETFD, FD_CLOEXEC);
  ::unlink(tmpl.c_str());  // auto-reclaim inode immediately when fd closes or process terminates
  handle_ = fd;
  size_ = 0;
#endif
}

uint64_t VisionDiskStore::append(const void* data, size_t nbytes) {
  if (nbytes == 0) return size_;
  ensure_open();
  const uint64_t off = (size_ + 255) & ~uint64_t(255);
  transfer_all(handle_, /*write=*/true, const_cast<void*>(data), nbytes, off);
  size_ = off + nbytes;
  return off;
}

void VisionDiskStore::flush_clean() {
  if (handle_ == -1 || size_ == 0) return;
#ifdef _WIN32
  if (!FlushFileBuffers(reinterpret_cast<HANDLE>(handle_)))
    throw std::runtime_error("vision disk store: FlushFileBuffers failed: " + win_err(GetLastError()));
#else
  if (::fsync(static_cast<int>(handle_)) != 0)
    throw std::runtime_error("vision disk store: fsync failed: " + std::string(std::strerror(errno)));
#endif
}

void VisionDiskStore::ensure_mapped() const {
  if (map_tried_.load(std::memory_order_acquire) || handle_ == -1 || size_ == 0) return;
  std::lock_guard<std::mutex> lk(map_mu_);
  if (map_tried_.load(std::memory_order_relaxed)) return;
#ifdef _WIN32
  HANDLE fm = CreateFileMappingW(reinterpret_cast<HANDLE>(handle_), nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (fm) {
    void* p = MapViewOfFile(fm, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(fm);  // the mapped view retains the section object
    if (p) {
      map_base_ = static_cast<const uint8_t*>(p);
      map_len_ = static_cast<size_t>(size_);
    }
  }
#else
  void* p = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_SHARED, static_cast<int>(handle_), 0);
  if (p != MAP_FAILED) {
    map_base_ = static_cast<const uint8_t*>(p);
    map_len_ = static_cast<size_t>(size_);
    ::madvise(const_cast<uint8_t*>(map_base_), map_len_, MADV_SEQUENTIAL);
  }
#endif
  map_tried_.store(true, std::memory_order_release);
}

bool VisionDiskStore::prefetch_async() const noexcept {
  try {
    ensure_mapped();
  } catch (...) {
    return false;
  }
  if (!map_tried_.load(std::memory_order_acquire) || !map_base_ || map_len_ == 0) return false;
#ifdef _WIN32
  // PrefetchVirtualMemory (Windows 8 and later), resolved at run time: its declarations depend on _WIN32_WINNT.
  struct RangeEntry {
    PVOID address;
    SIZE_T bytes;
  };
  using PrefetchFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, RangeEntry*, ULONG);
  static const PrefetchFn prefetch = [] {
    const HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    return k32 ? reinterpret_cast<PrefetchFn>(reinterpret_cast<void*>(GetProcAddress(k32, "PrefetchVirtualMemory")))
               : nullptr;
  }();
  if (!prefetch) return false;
  RangeEntry range{const_cast<uint8_t*>(map_base_), map_len_};
  return prefetch(GetCurrentProcess(), 1, &range, 0) != 0;
#else
  return ::madvise(const_cast<uint8_t*>(map_base_), map_len_, MADV_WILLNEED) == 0;
#endif
}

void VisionDiskStore::read_at(uint64_t offset, void* dst, size_t nbytes) const {
  if (nbytes == 0) return;
  if (handle_ == -1 || offset > size_ || nbytes > size_ - offset)
    throw std::runtime_error("vision disk store: read out of range");
  ensure_mapped();
  if (map_base_ && offset <= map_len_ && nbytes <= map_len_ - offset) {
    std::memcpy(dst, map_base_ + offset, nbytes);
    return;
  }
  transfer_all(handle_, /*write=*/false, dst, nbytes, offset);
}

}  // namespace flyx::cuda
