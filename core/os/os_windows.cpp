// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// core/os/os.h on Windows (os_posix.cpp elsewhere).  Paths are UTF-8 strings; they become UTF-16 at the Win32 calls.
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/os/win_utf8.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winioctl.h>
#include <fcntl.h>
#include <io.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")  // CommandLineToArgvW, ShellExecuteW, SHCreateItemFromParsingName
#include <shobjidl.h>
#pragma comment(lib, "ole32.lib")  // CoInitializeEx, CoCreateInstance, CoTaskMemFree
#pragma comment(lib, "uuid.lib")   // CLSID_FileOpenDialog
#include <psapi.h>
#include <userenv.h>
#pragma comment(lib, "userenv.lib")  // CreateEnvironmentBlock
#pragma comment(lib, "version.lib")  // GetFileVersionInfoSizeW, GetFileVersionInfoW, VerQueryValueW

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iterator>
#include <malloc.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace flyx::os {

namespace win {

std::wstring to_wide(const std::string& s) {
  if (s.empty()) return {};
  const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
  std::wstring w(size_t(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
  return w;
}

std::string to_utf8(const std::wstring& w) {
  if (w.empty()) return {};
  const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
  std::string s(size_t(n), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
  return s;
}

}  // namespace win

namespace {

std::wstring wide(const std::string& s) { return win::to_wide(s); }
std::string narrow(const std::wstring& w) { return win::to_utf8(w); }

// The text of GetLastError()'s code.
std::string last_error(DWORD code = GetLastError()) {
  char* text = nullptr;
  const DWORD n = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                 nullptr, code, 0, reinterpret_cast<char*>(&text), 0, nullptr);
  std::string s = n && text ? std::string(text, n) : "error " + std::to_string(code);
  if (text) LocalFree(text);
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
  return s;
}

void set_err(std::string* err, const std::string& msg) {
  if (err) *err = msg;
}

struct ThreadBounce {
  uint8_t* ptr = nullptr;
  size_t cap = 0;
  size_t align = 0;
  ~ThreadBounce() { DirectFile::free_aligned(ptr); }
  uint8_t* ensure(size_t need, size_t alignment) {
    if (ptr && cap >= need && align >= alignment) return ptr;
    const size_t next = std::max<size_t>(need, 64 * 1024);
    auto* fresh = static_cast<uint8_t*>(DirectFile::alloc_aligned(next, alignment));
    if (!fresh) return nullptr;
    DirectFile::free_aligned(ptr);
    ptr = fresh;
    cap = next;
    align = alignment;
    return ptr;
  }
};

struct EventPool {
  std::vector<HANDLE> events;
  ~EventPool() {
    for (HANDLE h : events) {
      if (h) CloseHandle(h);
    }
  }
  bool ensure(size_t n) {
    while (events.size() < n) {
      HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
      if (!ev) return false;
      events.push_back(ev);
    }
    return true;
  }
};

bool is_direct_unsupported(DWORD code) {
  return code == ERROR_INVALID_PARAMETER || code == ERROR_NOT_SUPPORTED || code == ERROR_INVALID_FUNCTION;
}

// Reads bytes [done, want) of a span at `offset` of h into p + done, one overlapped read after another (each at most
// 1 GiB), as read_pages does; ev is the event they wait on.
bool read_span(HANDLE h, HANDLE ev, bool direct, size_t alignment, uint64_t offset, uint8_t* p, size_t want,
               size_t done, const std::string& path, std::string* err) {
  const size_t max_chunk = (size_t(1) << 30) / alignment * alignment;
  while (done < want) {
    const size_t left = want - done;
    const size_t req_raw = direct ? ((left + alignment - 1) / alignment) * alignment : left;
    const size_t req = std::min(req_raw, max_chunk);
    const uint64_t off = offset + done;
    ResetEvent(ev);
    OVERLAPPED ov{};
    ov.Offset = DWORD(off);
    ov.OffsetHigh = DWORD(off >> 32);
    ov.hEvent = ev;
    DWORD got = 0;
    BOOL ok = ReadFile(h, p + done, DWORD(req), nullptr, &ov);
    DWORD code = ok ? ERROR_SUCCESS : GetLastError();
    if (ok || code == ERROR_IO_PENDING) {
      ok = GetOverlappedResult(h, &ov, &got, TRUE);
      code = ok ? ERROR_SUCCESS : GetLastError();
    }
    if (!ok || got == 0) {
      set_err(err, path + ": " + (ok || code == ERROR_HANDLE_EOF ? "shorter than expected" : last_error(code)));
      return false;
    }
    done += static_cast<size_t>(got);
    if (done < want && direct && (done % alignment) != 0) {
      set_err(err, path + ": short unaligned direct read");
      return false;
    }
  }
  return true;
}

}  // namespace

struct DirectRead::State {
  OVERLAPPED ov{};
  HANDLE ev = nullptr;
  HANDLE file = INVALID_HANDLE_VALUE;
  uint8_t* buf = nullptr;
  uint64_t offset = 0;
  size_t want = 0, bytes = 0;  // the file's bytes in the span, the span
  bool begun = false;          // begin_read, and no end_read yet
  bool issued = false;         // the first ReadFile went out and was not waited for
  ~State() {
    if (issued) {
      DWORD got = 0;
      GetOverlappedResult(file, &ov, &got, TRUE);
    }
    if (ev) CloseHandle(ev);
  }
};

DirectRead::DirectRead() : s_(std::make_unique<State>()) {}
DirectRead::~DirectRead() = default;
bool DirectRead::pending() const { return s_->begun; }

DirectFile::~DirectFile() { close(); }

void DirectFile::close() {
  {
    std::lock_guard<std::mutex> lk(batch_mu_);
    batch_ports_.clear();
  }
  if (handle_ != -1) CloseHandle(reinterpret_cast<HANDLE>(handle_));
  handle_ = -1;
  size_ = 0;
  direct_ = false;
}

bool DirectFile::is_open() const { return handle_ != -1; }

void* DirectFile::alloc_aligned(size_t bytes, size_t alignment) {
  const size_t align = std::max(alignment, sizeof(void*));
  return _aligned_malloc(std::max<size_t>(bytes, 1), align);
}

void DirectFile::free_aligned(void* ptr) { _aligned_free(ptr); }

bool DirectFile::same_file(intptr_t other) const {
  if (handle_ == -1 || other == -1) return false;
  const auto a = reinterpret_cast<HANDLE>(handle_), b = reinterpret_cast<HANDLE>(other);
#if defined(_WIN32_WINNT) && _WIN32_WINNT >= 0x0602
  FILE_ID_INFO ia{}, ib{};  // 128-bit ids (ReFS); the 64-bit index where a volume gives none
  if (GetFileInformationByHandleEx(a, FileIdInfo, &ia, sizeof(ia)) &&
      GetFileInformationByHandleEx(b, FileIdInfo, &ib, sizeof(ib)))
    return ia.VolumeSerialNumber == ib.VolumeSerialNumber &&
           std::memcmp(&ia.FileId, &ib.FileId, sizeof(ia.FileId)) == 0;
#endif
  BY_HANDLE_FILE_INFORMATION fa{}, fb{};
  return GetFileInformationByHandle(a, &fa) && GetFileInformationByHandle(b, &fb) &&
         fa.dwVolumeSerialNumber == fb.dwVolumeSerialNumber && fa.nFileIndexHigh == fb.nFileIndexHigh &&
         fa.nFileIndexLow == fb.nFileIndexLow;
}

bool DirectFile::open(const std::string& path, std::string* err, Mode mode) {
  close();
  path_ = path;
  alignment_ = kDefaultAlignment;
  const std::wstring wpath = wide(path);
  const DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
  HANDLE h = mode == kCached ? INVALID_HANDLE_VALUE
                             : CreateFileW(wpath.c_str(), GENERIC_READ, share, nullptr, OPEN_EXISTING,
                                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
  if (h != INVALID_HANDLE_VALUE) {
    direct_ = true;
  } else if (mode == kCached || is_direct_unsupported(GetLastError())) {
    h = CreateFileW(wpath.c_str(), GENERIC_READ, share, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    direct_ = false;
  }
  if (h == INVALID_HANDLE_VALUE) {
    set_err(err, path + ": " + last_error());
    return false;
  }
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(h, &sz) || sz.QuadPart <= 0) {
    set_err(err, path + ": cannot stat or empty");
    CloseHandle(h);
    direct_ = false;
    return false;
  }
  size_ = static_cast<uint64_t>(sz.QuadPart);
#if defined(_WIN32_WINNT) && _WIN32_WINNT >= 0x0602
  FILE_STORAGE_INFO storage{};
  if (GetFileInformationByHandleEx(h, FileStorageInfo, &storage, sizeof(storage)) &&
      storage.LogicalBytesPerSector > 0) {
    size_t align = kDefaultAlignment;
    while (align < storage.LogicalBytesPerSector) align *= 2;
    alignment_ = align;
  }
#endif
  if (direct_) {
    // Verify the volume actually permits unbuffered sector-aligned overlapped reads.
    void* probe = alloc_aligned(alignment_, alignment_);
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!probe || !ev) {
      if (ev) CloseHandle(ev);
      free_aligned(probe);
      CloseHandle(h);
      size_ = 0;
      direct_ = false;
      set_err(err, path + ": probe allocation failed");
      return false;
    }
    OVERLAPPED ov{};
    ov.hEvent = ev;
    DWORD got = 0;
    BOOL ok = ReadFile(h, probe, DWORD(alignment_), nullptr, &ov);
    DWORD code = ok ? ERROR_SUCCESS : GetLastError();
    if (ok || code == ERROR_IO_PENDING) {
      ok = GetOverlappedResult(h, &ov, &got, TRUE);
      code = ok ? ERROR_SUCCESS : GetLastError();
    }
    CloseHandle(ev);
    free_aligned(probe);
    if (!ok && is_direct_unsupported(code)) {
      CloseHandle(h);
      h = CreateFileW(wpath.c_str(), GENERIC_READ, share, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
      if (h == INVALID_HANDLE_VALUE) {
        size_ = 0;
        direct_ = false;
        set_err(err, path + ": " + last_error());
        return false;
      }
      direct_ = false;
    } else if (!ok || got == 0) {
      CloseHandle(h);
      size_ = 0;
      direct_ = false;
      set_err(err, path + ": " + (ok ? "shorter than expected" : last_error(code)));
      return false;
    }
  }
  handle_ = reinterpret_cast<intptr_t>(h);
  return true;
}

bool DirectFile::read_pages(uint64_t aligned_offset, void* aligned_buf, size_t aligned_bytes,
                            size_t* bytes_read, std::string* err) const {
  if (handle_ == -1 || !aligned_buf || aligned_bytes == 0) {
    set_err(err, path_ + ": invalid direct read arguments");
    return false;
  }
  if (aligned_offset >= size_) {
    set_err(err, path_ + ": read past end of file");
    return false;
  }
  if ((aligned_offset % alignment_) != 0 || (aligned_bytes % alignment_) != 0 ||
      (reinterpret_cast<uintptr_t>(aligned_buf) % alignment_) != 0) {
    set_err(err, path_ + ": unaligned direct page read");
    return false;
  }
  thread_local EventPool pool;
  if (!pool.ensure(1)) {
    set_err(err, path_ + ": CreateEvent failed: " + last_error());
    return false;
  }
  const size_t want = static_cast<size_t>(std::min<uint64_t>(aligned_bytes, size_ - aligned_offset));
  auto* p = static_cast<uint8_t*>(aligned_buf);
  if (!read_span(reinterpret_cast<HANDLE>(handle_), pool.events[0], direct_, alignment_, aligned_offset, p, want, 0,
                 path_, err))
    return false;
  if (want < aligned_bytes) std::memset(p + want, 0, aligned_bytes - want);
  if (bytes_read) *bytes_read = want;
  return true;
}

bool DirectFile::begin_read(uint64_t aligned_offset, void* aligned_buf, size_t aligned_bytes, DirectRead* r,
                            std::string* err) const {
  if (!r || r->pending()) {
    set_err(err, path_ + ": a read already in flight");
    return false;
  }
  if (handle_ == -1 || !aligned_buf || aligned_bytes == 0) {
    set_err(err, path_ + ": invalid direct read arguments");
    return false;
  }
  if (aligned_offset >= size_) {
    set_err(err, path_ + ": read past end of file");
    return false;
  }
  if ((aligned_offset % alignment_) != 0 || (aligned_bytes % alignment_) != 0 ||
      (reinterpret_cast<uintptr_t>(aligned_buf) % alignment_) != 0) {
    set_err(err, path_ + ": unaligned direct page read");
    return false;
  }
  DirectRead::State& s = *r->s_;
  if (!s.ev && !(s.ev = CreateEventW(nullptr, TRUE, FALSE, nullptr))) {
    set_err(err, path_ + ": CreateEvent failed: " + last_error());
    return false;
  }
  s.file = reinterpret_cast<HANDLE>(handle_);
  s.buf = static_cast<uint8_t*>(aligned_buf);
  s.offset = aligned_offset;
  s.bytes = aligned_bytes;
  s.want = static_cast<size_t>(std::min<uint64_t>(aligned_bytes, size_ - aligned_offset));
  const size_t max_chunk = (size_t(1) << 30) / alignment_ * alignment_;
  const size_t req = std::min(direct_ ? (s.want + alignment_ - 1) / alignment_ * alignment_ : s.want, max_chunk);
  ResetEvent(s.ev);
  s.ov = OVERLAPPED{};
  s.ov.Offset = DWORD(aligned_offset);
  s.ov.OffsetHigh = DWORD(aligned_offset >> 32);
  s.ov.hEvent = s.ev;
  const BOOL ok = ReadFile(s.file, s.buf, DWORD(req), nullptr, &s.ov);
  const DWORD code = ok ? ERROR_SUCCESS : GetLastError();
  if (!ok && code != ERROR_IO_PENDING) {
    set_err(err, path_ + ": " + last_error(code));
    return false;
  }
  s.issued = true;
  s.begun = true;
  return true;
}

bool DirectFile::end_read(DirectRead* r, std::string* err) const {
  if (!r || !r->pending()) {
    set_err(err, path_ + ": no read in flight");
    return false;
  }
  DirectRead::State& s = *r->s_;
  s.begun = false;
  DWORD got = 0;
  const BOOL ok = GetOverlappedResult(s.file, &s.ov, &got, TRUE);
  const DWORD code = ok ? ERROR_SUCCESS : GetLastError();
  s.issued = false;
  if (!ok || got == 0) {
    set_err(err, path_ + ": " + (ok || code == ERROR_HANDLE_EOF ? "shorter than expected" : last_error(code)));
    return false;
  }
  const size_t done = std::min<size_t>(got, s.want);
  if (done < s.want && direct_ && (done % alignment_) != 0) {
    set_err(err, path_ + ": short unaligned direct read");
    return false;
  }
  if (!read_span(s.file, s.ev, direct_, alignment_, s.offset, s.buf, s.want, done, path_, err)) return false;
  if (s.want < s.bytes) std::memset(s.buf + s.want, 0, s.bytes - s.want);
  return true;
}

namespace {

// One page read of read_pages_batch in flight; ov first, so that a completion's OVERLAPPED is its read.
struct BatchOp {
  OVERLAPPED ov{};
  size_t req = 0;   // its index in the batch
  size_t want = 0;  // the file's bytes in the page span
  size_t done = 0;
};
static_assert(offsetof(BatchOp, ov) == 0, "a completion's OVERLAPPED is its BatchOp");

// Reads in flight per batch: deep enough to keep an NVMe queue full of 4 KiB reads, few enough that the ops a port
// keeps stay small.
constexpr size_t kBatchInFlight = 256;

}  // namespace

struct DirectFile::BatchPort {
  HANDLE file = INVALID_HANDLE_VALUE;
  HANDLE iocp = nullptr;
  // As long as the port: a read in flight writes its OVERLAPPED, so a port whose reads could not be drained is never
  // freed (read_pages_batch leaks it).
  std::vector<BatchOp> ops = std::vector<BatchOp>(kBatchInFlight);
  ~BatchPort() {
    if (iocp) CloseHandle(iocp);
    if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
  }
};

bool DirectFile::batch_reads_in_flight() { return true; }

bool DirectFile::read_pages_batch(const PageRead* reqs, size_t count, std::string* err) const {
  if (count == 0) return true;
  if (handle_ == -1 || !reqs) {
    set_err(err, path_ + ": invalid direct batch arguments");
    return false;
  }
  std::shared_ptr<BatchPort> port;
  {
    std::lock_guard<std::mutex> lk(batch_mu_);
    if (!batch_ports_.empty()) {
      port = std::move(batch_ports_.back());
      batch_ports_.pop_back();
    }
  }
  if (!port) {
    // ReOpenFile, not the path: the same file whatever was renamed into its place since.
    auto fresh = std::make_shared<BatchPort>();
    fresh->file = ReOpenFile(reinterpret_cast<HANDLE>(handle_), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             FILE_FLAG_OVERLAPPED | (direct_ ? FILE_FLAG_NO_BUFFERING : 0));
    if (fresh->file != INVALID_HANDLE_VALUE) {
      fresh->iocp = CreateIoCompletionPort(fresh->file, nullptr, 0, 1);
      SetFileCompletionNotificationModes(fresh->file, FILE_SKIP_SET_EVENT_ON_HANDLE);
    }
    if (fresh->file != INVALID_HANDLE_VALUE && fresh->iocp) port = std::move(fresh);
  }
  if (!port) {  // no second handle or port: one read after another through handle_
    for (size_t i = 0; i < count; ++i)
      if (!read_pages(reqs[i].offset, reqs[i].dst, reqs[i].bytes, nullptr, err)) return false;
    return true;
  }

  const size_t max_chunk = (size_t(1) << 30) / alignment_ * alignment_;
  std::vector<BatchOp*> idle;
  idle.reserve(port->ops.size());
  for (BatchOp& op : port->ops) idle.push_back(&op);
  size_t next = 0, active = 0;
  bool failed = false;
  std::string first_err;
  auto fail = [&](std::string why) {
    if (failed) return;
    failed = true;
    first_err = std::move(why);
    if (active) CancelIoEx(port->file, nullptr);  // only this batch reads through the port's handle
  };
  // Starts (or continues, past a short read) op's read; false: refused, nothing in flight for it.
  auto issue = [&](BatchOp* op) {
    const PageRead& r = reqs[op->req];
    const size_t left = op->want - op->done;
    const size_t req = std::min(direct_ ? (left + alignment_ - 1) / alignment_ * alignment_ : left, max_chunk);
    const uint64_t off = r.offset + op->done;
    op->ov = OVERLAPPED{};
    op->ov.Offset = DWORD(off);
    op->ov.OffsetHigh = DWORD(off >> 32);
    const BOOL ok = ReadFile(port->file, static_cast<uint8_t*>(r.dst) + op->done, DWORD(req), nullptr, &op->ov);
    const DWORD code = ok ? ERROR_SUCCESS : GetLastError();
    if (!ok && code != ERROR_IO_PENDING) {
      fail(path_ + ": " + last_error(code));
      return false;
    }
    ++active;  // a completion packet follows, synchronous success included (no FILE_SKIP_COMPLETION_PORT_ON_SUCCESS)
    return true;
  };

  OVERLAPPED_ENTRY done_reads[64];
  for (;;) {
    while (!failed && next < count && !idle.empty()) {
      const PageRead& r = reqs[next];
      if (!r.dst || r.bytes == 0 || r.offset >= size_ || (r.offset % alignment_) != 0 ||
          (r.bytes % alignment_) != 0 || (reinterpret_cast<uintptr_t>(r.dst) % alignment_) != 0) {
        fail(path_ + ": invalid or unaligned batch page read");
        break;
      }
      BatchOp* op = idle.back();
      idle.pop_back();
      op->req = next++;
      op->want = static_cast<size_t>(std::min<uint64_t>(r.bytes, size_ - r.offset));
      op->done = 0;
      if (!issue(op)) idle.push_back(op);
    }
    if (active == 0) break;
    ULONG removed = 0;
    if (!GetQueuedCompletionStatusEx(port->iocp, done_reads, ULONG(std::size(done_reads)), &removed, INFINITE,
                                     FALSE)) {
      // Reads still in flight write the port's ops: neither reuse nor free it.
      set_err(err, path_ + ": GetQueuedCompletionStatusEx failed: " + last_error());
      if (!failed) CancelIoEx(port->file, nullptr);
      new std::shared_ptr<BatchPort>(std::move(port));
      return false;
    }
    for (ULONG k = 0; k < removed; ++k) {
      BatchOp* op = reinterpret_cast<BatchOp*>(done_reads[k].lpOverlapped);
      --active;
      DWORD got = 0;
      const BOOL ok = GetOverlappedResult(port->file, &op->ov, &got, FALSE);
      const DWORD code = ok ? ERROR_SUCCESS : GetLastError();
      if (failed) {
        idle.push_back(op);
        continue;
      }
      if (!ok || got == 0) {
        fail(path_ + ": " + (ok || code == ERROR_HANDLE_EOF ? "shorter than expected" : last_error(code)));
        idle.push_back(op);
        continue;
      }
      op->done = std::min(op->want, op->done + size_t(got));
      if (op->done < op->want) {
        if (direct_ && (op->done % alignment_) != 0) {
          fail(path_ + ": short unaligned direct read");
          idle.push_back(op);
        } else if (!issue(op)) {
          idle.push_back(op);
        }
        continue;
      }
      const PageRead& r = reqs[op->req];
      if (op->want < r.bytes) std::memset(static_cast<uint8_t*>(r.dst) + op->want, 0, r.bytes - op->want);
      idle.push_back(op);
    }
  }
  {  // drained: nothing of this batch in flight
    std::lock_guard<std::mutex> lk(batch_mu_);
    batch_ports_.push_back(std::move(port));
  }
  if (failed) {
    set_err(err, first_err);
    return false;
  }
  return true;
}

bool DirectFile::read_at(uint64_t offset, void* dst, size_t bytes, std::string* err) const {
  if (handle_ == -1) {
    set_err(err, path_ + ": direct file not open");
    return false;
  }
  if (bytes == 0) return offset <= size_;
  if (!dst || offset > size_ || bytes > size_ - offset) {
    set_err(err, path_ + ": read past end of file");
    return false;
  }
  if ((offset % alignment_) == 0 && (bytes % alignment_) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) % alignment_) == 0) {
    return read_pages(offset, dst, bytes, nullptr, err);
  }
  const uint64_t aligned_off = (offset / alignment_) * alignment_;
  const size_t lead = static_cast<size_t>(offset - aligned_off);
  const size_t aligned_len = ((lead + bytes) + alignment_ - 1) / alignment_ * alignment_;
  thread_local ThreadBounce bounce;
  uint8_t* tmp = bounce.ensure(aligned_len, alignment_);
  if (!tmp) {
    set_err(err, path_ + ": aligned bounce allocation failed");
    return false;
  }
  size_t got = 0;
  if (!read_pages(aligned_off, tmp, aligned_len, &got, err)) return false;
  if (got < lead + bytes) {
    set_err(err, path_ + ": shorter than expected");
    return false;
  }
  std::memcpy(dst, tmp + lead, bytes);
  return true;
}

MappedFile::~MappedFile() {
  direct_.reset();
  if (data_) UnmapViewOfFile(data_);
  if (handle_ != -1) CloseHandle(reinterpret_cast<HANDLE>(handle_));
}

bool MappedFile::open(const std::string& path, std::string* err) {
  path_ = path;
  HANDLE f = CreateFileW(wide(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                         nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (f == INVALID_HANDLE_VALUE) {
    *err = path + ": " + last_error();
    return false;
  }
  LARGE_INTEGER size{};
  if (!GetFileSizeEx(f, &size) || size.QuadPart == 0) {
    *err = path + ": cannot stat or empty";
    CloseHandle(f);
    return false;
  }
  HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
  handle_ = reinterpret_cast<intptr_t>(f);  // also serves positioned reads of packed rows
  if (!m) {
    *err = path + ": CreateFileMapping failed: " + last_error();
    return false;
  }
  void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
  CloseHandle(m);  // the view holds the mapping
  if (!p) {
    *err = path + ": MapViewOfFile failed: " + last_error();
    return false;
  }
  data_ = static_cast<const uint8_t*>(p);
  size_ = size_t(size.QuadPart);
  return true;
}

void MappedFile::release_pages() const {
  // For an unlocked mapping VirtualUnlock trims its pages from this process's working set (ERROR_NOT_LOCKED).
  if (data_ && size_) VirtualUnlock(const_cast<uint8_t*>(data_), size_);
}

void MappedFile::read_ahead(size_t offset, size_t len) const {
  if (!data_ || offset >= size_) return;
  WIN32_MEMORY_RANGE_ENTRY range{const_cast<uint8_t*>(data_) + offset, std::min(len, size_ - offset)};
  PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
}

const DirectFile* MappedFile::ensure_direct() const {
  // Cached: this file is mapped for as long as it is open, and NTFS serializes unbuffered reads of a mapped file
  // (read_direct).
  std::call_once(direct_once_, [this] {
    if (path_.empty()) return;
    auto df = std::make_unique<DirectFile>();
    if (df->open(path_, nullptr, DirectFile::kCached) && df->same_file(handle_)) direct_ = std::move(df);
  });
  return direct_.get();
}

bool MappedFile::direct_active() const {
  const DirectFile* df = ensure_direct();
  return df && df->is_direct();
}

std::unique_ptr<DirectFile> MappedFile::open_unbuffered() const {
  if (path_.empty() || handle_ == -1) return nullptr;
  auto df = std::make_unique<DirectFile>();
  if (!df->open(path_, nullptr, DirectFile::kUnbuffered) || !df->is_direct() || !df->same_file(handle_)) return nullptr;
  return df;
}

double MappedFile::cached_page_read_ms(uint64_t offset) const {
  if (offset >= size_) return -1;
  const DirectFile* df = ensure_direct();  // through the file cache (kCached)
  const size_t page = df ? df->alignment() : DirectFile::kDefaultAlignment;
  thread_local ThreadBounce bounce;
  uint8_t* buf = bounce.ensure(page, page);
  if (!buf) return -1;
  const uint64_t at = offset / page * page;
  const double t0 = now_ms();
  const bool ok = df ? df->read_pages(at, buf, page) : read_at(at, buf, size_t(std::min<uint64_t>(page, size_ - at)));
  return ok ? now_ms() - t0 : -1;
}

bool MappedFile::read_direct(uint64_t offset, void* dst, size_t bytes) const {
  if (const DirectFile* df = ensure_direct()) return df->read_at(offset, dst, bytes);
  return read_at(offset, dst, bytes);
}

bool MappedFile::read_direct_batch(const DirectFile::PageRead* reqs, size_t count) const {
  if (const DirectFile* df = ensure_direct()) return df->read_pages_batch(reqs, count);
  if (count > 0 && !reqs) return false;
  for (size_t i = 0; i < count; ++i) {
    if (!reqs[i].dst || reqs[i].bytes == 0 || reqs[i].offset >= size_) return false;
    const size_t want = static_cast<size_t>(std::min<uint64_t>(reqs[i].bytes, size_ - reqs[i].offset));
    if (!read_at(reqs[i].offset, reqs[i].dst, want)) return false;
    if (want < reqs[i].bytes) std::memset(static_cast<uint8_t*>(reqs[i].dst) + want, 0, reqs[i].bytes - want);
  }
  return true;
}

RandomAccessFile::~RandomAccessFile() { close(); }

void RandomAccessFile::close() {
  if (handle_ != -1) CloseHandle(reinterpret_cast<HANDLE>(handle_));
  handle_ = -1;
}

bool RandomAccessFile::open(const std::string& path, uint64_t size, std::string* err, Mode mode) {
  close();
  path_ = path;
  HANDLE h = CreateFileW(wide(path).c_str(), mode == kReadExisting ? GENERIC_READ : GENERIC_READ | GENERIC_WRITE,
                         FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                         mode == kReadExisting ? OPEN_EXISTING : OPEN_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) return *err = path + ": " + last_error(), false;
  LARGE_INTEGER now{}, want{};
  want.QuadPart = LONGLONG(size);
  const BOOL sized = GetFileSizeEx(h, &now);
  if (sized && mode == kReadExisting && uint64_t(now.QuadPart) != size) {
    *err = path + ": unexpected file size";
    CloseHandle(h);
    return false;
  }
  if (!sized || (mode == kReadWrite && uint64_t(now.QuadPart) != size &&
                 (!SetFilePointerEx(h, want, nullptr, FILE_BEGIN) || !SetEndOfFile(h)))) {
    *err = path + ": " + last_error();
    CloseHandle(h);
    return false;
  }
  handle_ = reinterpret_cast<intptr_t>(h);
  return true;
}

bool RandomAccessFile::write_at(uint64_t offset, const void* data, size_t n, std::string* err) const {
  const auto* p = static_cast<const char*>(data);
  while (n > 0) {
    OVERLAPPED at{};
    at.Offset = DWORD(offset), at.OffsetHigh = DWORD(offset >> 32);
    DWORD w = 0;
    const DWORD want = DWORD(std::min<size_t>(n, 1u << 30));
    if (!WriteFile(reinterpret_cast<HANDLE>(handle_), p, want, &w, &at) || w == 0)
      return *err = path_ + ": " + last_error(), false;
    p += w, offset += w, n -= w;
  }
  return true;
}

static bool read_exact(HANDLE handle, uint64_t offset, void* data, size_t n, std::string* err) {
  auto* p = static_cast<char*>(data);
  while (n > 0) {
    OVERLAPPED at{};
    at.Offset = DWORD(offset), at.OffsetHigh = DWORD(offset >> 32);
    DWORD r = 0;
    const DWORD want = DWORD(std::min<size_t>(n, 1u << 30));
    if (!ReadFile(handle, p, want, &r, &at))
      return *err = last_error(), false;
    if (r == 0)
      return *err = "shorter than expected", false;
    p += r, offset += r, n -= r;
  }
  return true;
}
bool RandomAccessFile::read_at(uint64_t offset, void* data, size_t n, std::string* err) const {
  if (read_exact(reinterpret_cast<HANDLE>(handle_), offset, data, n, err)) return true;
  *err = path_ + ": " + *err;
  return false;
}

bool MappedFile::read_at(uint64_t offset, void* data, size_t n) const {
  std::string err;
  return offset <= size_ && n <= size_ - offset && read_exact(reinterpret_cast<HANDLE>(handle_), offset, data, n, &err);
}

uint64_t disk_bytes(const std::string& path) {
  DWORD high = 0;
  const DWORD low = GetCompressedFileSizeW(wide(path).c_str(), &high);
  if (low == INVALID_FILE_SIZE && GetLastError() != NO_ERROR) return 0;
  return (uint64_t(high) << 32) | low;
}

FileLock::~FileLock() {
  if (handle_ != -1) CloseHandle(reinterpret_cast<HANDLE>(handle_));
}

FileLock::Result FileLock::try_lock(std::string* err) {
  if (handle_ != -1) return Result::kLocked;
  HANDLE h = CreateFileW(wide(path_).c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                         FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h != INVALID_HANDLE_VALUE) {
    handle_ = reinterpret_cast<intptr_t>(h);
    return Result::kLocked;
  }
  if (GetLastError() == ERROR_SHARING_VIOLATION) return Result::kBusy;
  *err = path_ + ": " + last_error();
  return Result::kError;
}

DynLib::~DynLib() {
  if (handle_) FreeLibrary(static_cast<HMODULE>(handle_));
}

bool DynLib::open(const std::string& path, std::string* err) {
  // LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR needs an absolute path, even for an explicitly named relative directory.
  std::error_code ec;
  const auto full = std::filesystem::absolute(wide(path), ec);
  if (ec) return *err = ec.message(), false;
  // A malformed DLL can otherwise block an unattended caller on a Windows Bad Image dialog.
  DWORD previous = GetThreadErrorMode();
  const BOOL mode_set = SetThreadErrorMode(previous | SEM_FAILCRITICALERRORS, &previous);
  handle_ = LoadLibraryExW(full.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  const DWORD code = GetLastError();
  if (mode_set) SetThreadErrorMode(previous, nullptr);
  if (!handle_) {
    *err = last_error(code);
    return false;
  }
  return true;
}

void* DynLib::symbol(const char* name) const {
  return handle_ ? reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle_), name)) : nullptr;
}

std::vector<std::string> utf8_arguments(int argc, char** argv) {
  int n = 0;
  LPWSTR* w = CommandLineToArgvW(GetCommandLineW(), &n);
  if (!w) return std::vector<std::string>(argv, argv + argc);
  std::vector<std::string> out;
  for (int i = 0; i < n; ++i) out.push_back(narrow(w[i]));
  LocalFree(w);
  return out;
}

void raw_utf8_stdio() {
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  std::fflush(stdout);
  std::fflush(stderr);
  _setmode(_fileno(stdout), _O_BINARY);
  _setmode(_fileno(stderr), _O_BINARY);
}

std::string own_module_path() {
  HMODULE self = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCWSTR>(&own_module_path), &self))
    return "";
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(self, buf.data(), DWORD(buf.size()));
    if (n == 0) return "";
    if (n < buf.size()) {
      buf.resize(n);
      return narrow(buf);
    }
    buf.resize(buf.size() * 2);
  }
}

std::string executable_dir() {
  std::wstring buf(MAX_PATH, L'\0');
  for (;;) {
    const DWORD n = GetModuleFileNameW(nullptr, buf.data(), DWORD(buf.size()));
    if (n == 0) return ".";
    if (n < buf.size()) {
      buf.resize(n);
      break;
    }
    buf.resize(buf.size() * 2);
  }
  std::string s = narrow(buf);
  const auto k = s.find_last_of("\\/");
  return k == std::string::npos ? "." : s.substr(0, k);
}

std::string getenv_str(const char* name, const std::string& fallback) {
  const auto key = wide(name);
  DWORD size = GetEnvironmentVariableW(key.c_str(), nullptr, 0);
  while (size > 1) {
    std::wstring value(size, L'\0');
    const DWORD length = GetEnvironmentVariableW(key.c_str(), value.data(), size);
    if (!length) break;
    if (length < size) {
      value.resize(length);
      return narrow(value);
    }
    size = length;  // another thread grew the variable between the two calls
  }
  return fallback;
}

bool env_exists(const char* name) {
  const auto key = wide(name);
  SetLastError(0);
  const DWORD size = GetEnvironmentVariableW(key.c_str(), nullptr, 0);
  return size > 0 || GetLastError() != ERROR_ENVVAR_NOT_FOUND;
}

namespace {
std::atomic<NowMsFn> g_now_ms_override{nullptr};
}  // namespace

NowMsFn set_now_ms_for_test(NowMsFn fn) { return g_now_ms_override.exchange(fn, std::memory_order_acq_rel); }

double now_ms() {
  if (const NowMsFn fn = g_now_ms_override.load(std::memory_order_acquire)) return fn();
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

double unix_seconds() {
  using namespace std::chrono;
  return duration<double>(system_clock::now().time_since_epoch()).count();
}

ProcessUsage process_usage() {
  ProcessUsage u;
  FILETIME created, exited, kernel, user;
  if (GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user)) {
    auto ticks = [](const FILETIME& t) { return (uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
    u.cpu_seconds = double(ticks(kernel) + ticks(user)) * 1e-7;  // 100 ns ticks
  }
  PROCESS_MEMORY_COUNTERS pm{};
  if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pm, sizeof(pm))) u.rss_bytes = pm.WorkingSetSize;
  return u;
}

bool gpu_memory_paged() { return false; }  // the CUDA backend keeps Windows' floors itself (os.h)

namespace {

// ABI-exact layout of Windows 10 2004+ PROCESS_MEMORY_COUNTERS_EX2 (defined locally so older Windows SDKs compile).
struct WinProcessMemoryCountersEx2 {
  DWORD cb;
  DWORD PageFaultCount;
  SIZE_T PeakWorkingSetSize;
  SIZE_T WorkingSetSize;
  SIZE_T QuotaPeakPagedPoolUsage;
  SIZE_T QuotaPagedPoolUsage;
  SIZE_T QuotaPeakNonPagedPoolUsage;
  SIZE_T QuotaNonPagedPoolUsage;
  SIZE_T PagefileUsage;
  SIZE_T PeakPagefileUsage;
  SIZE_T PrivateUsage;
  SIZE_T PrivateWorkingSetSize;
  ULONG64 SharedCommitUsage;
};

std::mutex& host_memory_override_mu() {
  static std::mutex mu;
  return mu;
}

std::function<HostMemory()>& host_memory_override_fn() {
  static std::function<HostMemory()> fn;
  return fn;
}

}  // namespace

std::function<HostMemory()> set_host_memory_for_test(std::function<HostMemory()> fn) {
  std::lock_guard<std::mutex> lock(host_memory_override_mu());
  std::function<HostMemory()> prev = std::move(host_memory_override_fn());
  host_memory_override_fn() = std::move(fn);
  return prev;
}

HostMemory host_memory() {
  std::function<HostMemory()> override_fn;
  {
    std::lock_guard<std::mutex> lock(host_memory_override_mu());
    override_fn = host_memory_override_fn();
  }
  if (override_fn) return override_fn();
  HostMemory m;
  MEMORYSTATUSEX s{};
  s.dwLength = sizeof(s);
  if (GlobalMemoryStatusEx(&s)) {
    m.total = m.host_total = s.ullTotalPhys;
    m.available = m.host_available = s.ullAvailPhys;
  }
  WinProcessMemoryCountersEx2 pm2{};
  pm2.cb = sizeof(pm2);
  if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pm2), sizeof(pm2))) {
    m.process_rss = pm2.WorkingSetSize;
    m.process_anon = pm2.PrivateWorkingSetSize;
    const uint64_t shared_ws =
        pm2.WorkingSetSize > pm2.PrivateWorkingSetSize ? pm2.WorkingSetSize - pm2.PrivateWorkingSetSize : 0;
    m.process_shmem = std::min<uint64_t>(pm2.SharedCommitUsage, shared_ws);
    m.process_file = shared_ws - m.process_shmem;
  } else {
    PROCESS_MEMORY_COUNTERS_EX pm{};
    pm.cb = sizeof(pm);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pm), sizeof(pm))) {
      m.process_rss = pm.WorkingSetSize;
      m.process_anon = std::min<uint64_t>(pm.PrivateUsage, pm.WorkingSetSize);
      m.process_file = pm.WorkingSetSize - m.process_anon;
    }
  }
  return m;
}

SystemMemory system_memory() {
  const HostMemory m = host_memory();
  return {m.total, m.available};
}

std::string os_release() {
  using RtlGetVersionFn = LONG(WINAPI*)(OSVERSIONINFOW*);
  if (HMODULE ntdll = GetModuleHandleW(L"ntdll.dll")) {
    if (auto fn = reinterpret_cast<RtlGetVersionFn>(GetProcAddress(ntdll, "RtlGetVersion"))) {
      OSVERSIONINFOW vi{};
      vi.dwOSVersionInfoSize = sizeof(vi);
      if (fn(&vi) == 0 && vi.dwMajorVersion > 0)
        return "Windows " + std::to_string(vi.dwMajorVersion) + "." + std::to_string(vi.dwMinorVersion) + "." +
               std::to_string(vi.dwBuildNumber);
    }
  }
  return "Windows";
}

std::string gpu_driver_version() {
  DWORD handle = 0;
  const DWORD sz = GetFileVersionInfoSizeW(L"nvcuda.dll", &handle);
  if (sz == 0) return "";
  std::vector<unsigned char> buf(sz);
  if (!GetFileVersionInfoW(L"nvcuda.dll", 0, sz, buf.data())) return "";
  VS_FIXEDFILEINFO* ffi = nullptr;
  UINT len = 0;
  if (!VerQueryValueW(buf.data(), L"\\", reinterpret_cast<void**>(&ffi), &len) || !ffi || len < sizeof(*ffi)) return "";
  return std::to_string(HIWORD(ffi->dwFileVersionMS)) + "." + std::to_string(LOWORD(ffi->dwFileVersionMS)) + "." +
         std::to_string(HIWORD(ffi->dwFileVersionLS)) + "." + std::to_string(LOWORD(ffi->dwFileVersionLS));
}

double system_cpu_seconds() {
  FILETIME idle, kernel, user;  // kernel's time counts the idle time in
  if (!GetSystemTimes(&idle, &kernel, &user)) return 0;
  auto ticks = [](const FILETIME& t) { return (uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
  return double(ticks(kernel) + ticks(user) - ticks(idle)) * 1e-7;  // 100 ns ticks
}

DiskBytes system_disk_bytes() {
  // Each physical drive's partition manager counts what it read and wrote, for any process: a handle with no access
  // asks it (no administrator needed).  The drives are numbered from 0, with gaps where one went: past 8 numbers in a
  // row with no drive, none is left.
  DiskBytes out;
  for (int i = 0, missing = 0; i < 64 && missing < 8; ++i) {
    const std::wstring path = L"\\\\.\\PhysicalDrive" + std::to_wstring(i);
    HANDLE h = CreateFileW(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
      ++missing;
      continue;
    }
    missing = 0;
    DISK_PERFORMANCE p{};
    DWORD got = 0;
    if (DeviceIoControl(h, IOCTL_DISK_PERFORMANCE, nullptr, 0, &p, sizeof(p), &got, nullptr)) {
      out.read += uint64_t(p.BytesRead.QuadPart);
      out.written += uint64_t(p.BytesWritten.QuadPart);
      out.known = true;
    }
    CloseHandle(h);
  }
  return out;
}

void release_working_set() { SetProcessWorkingSetSize(GetCurrentProcess(), SIZE_T(-1), SIZE_T(-1)); }

bool load_reads_unbuffered() { return true; }

int process_id() { return int(GetCurrentProcessId()); }

bool process_running(int pid) {
  if (pid <= 0) return false;
  HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, DWORD(pid));
  if (!h) return GetLastError() == ERROR_ACCESS_DENIED;  // there, not ours to open
  DWORD code = 0;
  const bool running = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
  CloseHandle(h);
  return running;
}

bool stdout_is_terminal() { return _isatty(_fileno(stdout)) != 0; }
bool stdin_is_terminal() { return _isatty(_fileno(stdin)) != 0; }
bool stderr_is_terminal() { return _isatty(_fileno(stderr)) != 0; }
bool owns_console() {
  DWORD pids[2];
  return stdout_is_terminal() && GetConsoleProcessList(pids, 2) == 1;
}

bool open_url(const std::string& url) {
  if (env_exists(env::kSshConnection) || env_exists(env::kSshTty)) return false;  // the browser would be the server's
  const auto r = reinterpret_cast<intptr_t>(
      ShellExecuteW(nullptr, L"open", wide(url).c_str(), nullptr, nullptr, SW_SHOWNORMAL));
  return r > 32;
}

Picked pick_folder(const std::string& title, const std::string& start, std::string* path, std::string* err) {
  if (env_exists(env::kSshConnection) || env_exists(env::kSshTty))
    return *err = "no desktop to show a folder dialog on: this is a session over SSH", Picked::kUnavailable;
  USEROBJECTFLAGS station{};
  DWORD needed = 0;
  if (GetUserObjectInformationW(GetProcessWindowStation(), UOI_FLAGS, &station, sizeof station, &needed) &&
      !(station.dwFlags & WSF_VISIBLE))
    return *err = "no desktop to show a folder dialog on: flyx runs as a service", Picked::kUnavailable;
  Picked result = Picked::kUnavailable;
  // On a thread of its own, in a single-threaded apartment as the dialog needs: the caller's thread may use COM
  // another way.
  std::thread([&] {
    if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE))) {
      *err = "the folder dialog could not start (COM)";
      return;
    }
    IFileOpenDialog* dialog = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dialog)))) {
      DWORD options = 0;
      dialog->GetOptions(&options);
      dialog->SetOptions(options | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
      if (!title.empty()) dialog->SetTitle(wide(title).c_str());
      IShellItem* at = nullptr;
      if (!start.empty() && SUCCEEDED(SHCreateItemFromParsingName(wide(start).c_str(), nullptr, IID_PPV_ARGS(&at)))) {
        dialog->SetFolder(at);
        at->Release();
      }
      // Owned by a window kept above the others: the dialog of a process in the background (the browser asked for
      // it, not flyx's own window) would open behind them.  That window is a point in the middle of the screen the
      // pointer is on, where whoever asked is looking: the dialog centres itself on its owner.
      POINT pointer{};
      GetCursorPos(&pointer);
      MONITORINFO screen{};
      screen.cbSize = sizeof screen;
      int x = 0, y = 0;
      if (GetMonitorInfoW(MonitorFromPoint(pointer, MONITOR_DEFAULTTOPRIMARY), &screen))
        x = (screen.rcWork.left + screen.rcWork.right) / 2, y = (screen.rcWork.top + screen.rcWork.bottom) / 2;
      const HWND owner = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW, L"STATIC", L"", WS_POPUP, x, y, 0, 0, nullptr,
                                         nullptr, nullptr, nullptr);
      if (owner) SetForegroundWindow(owner);
      const HRESULT shown = dialog->Show(owner);
      IShellItem* item = nullptr;
      if (SUCCEEDED(shown) && SUCCEEDED(dialog->GetResult(&item))) {
        PWSTR chosen = nullptr;
        if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &chosen)) && chosen) {
          *path = win::to_utf8(chosen);
          CoTaskMemFree(chosen);
          result = Picked::kFolder;
        } else {
          *err = "the folder chosen has no path on this machine";
        }
        item->Release();
      } else if (shown == HRESULT_FROM_WIN32(ERROR_CANCELLED)) {
        result = Picked::kCancelled;
      } else {
        *err = "the folder dialog did not open";
      }
      if (owner) DestroyWindow(owner);
      dialog->Release();
    } else {
      *err = "this Windows has no folder dialog";
    }
    CoUninitialize();
  }).join();
  return result;
}

bool shell_window_supported() { return true; }

namespace {

std::string base64(const unsigned char* p, size_t n) {
  static const char k[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((n + 2) / 3 * 4);
  for (size_t i = 0; i < n; i += 3) {
    const uint32_t v = uint32_t(p[i]) << 16 | (i + 1 < n ? uint32_t(p[i + 1]) << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
    out += k[v >> 18 & 63];
    out += k[v >> 12 & 63];
    out += i + 1 < n ? k[v >> 6 & 63] : '=';
    out += i + 2 < n ? k[v & 63] : '=';
  }
  return out;
}

// The user's own environment, as a terminal they open gets it (the system's and the account's variables), with `set`
// on top, as CreateProcessW takes it: NAME=VALUE strings, each ended by a zero, sorted by name without regard to
// case, then one more zero.  Not this process's: what started flyx (a virtual environment, CUDA's paths, a coding
// agent whose session variables would make the agent in the window take itself for its child) is not the window's.
// This process's where the user's cannot be had.
std::wstring environment_with(const std::vector<std::pair<std::string, std::string>>& set) {
  std::vector<std::wstring> vars;
  auto name_of = [](const std::wstring& v) { return v.substr(0, v.find(L'=', 1)); };  // "=C:=C:\x" names "=C:"
  auto same = [](const std::wstring& a, const std::wstring& b) { return _wcsicmp(a.c_str(), b.c_str()) == 0; };
  auto take = [&](const wchar_t* block) {
    for (const wchar_t* v = block; *v; v += wcslen(v) + 1) {
      std::wstring var(v);
      const std::wstring name = name_of(var);
      if (std::none_of(set.begin(), set.end(), [&](const auto& kv) { return same(name, wide(kv.first)); }))
        vars.push_back(std::move(var));
    }
  };
  HANDLE token = nullptr;
  void* user = nullptr;
  if (OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY | TOKEN_DUPLICATE, &token) &&
      CreateEnvironmentBlock(&user, token, FALSE)) {
    take(static_cast<const wchar_t*>(user));
    DestroyEnvironmentBlock(user);
  } else if (wchar_t* block = GetEnvironmentStringsW()) {
    take(block);
    FreeEnvironmentStringsW(block);
  }
  if (token) CloseHandle(token);
  for (const auto& [name, value] : set) vars.push_back(wide(name) + L"=" + wide(value));
  std::sort(vars.begin(), vars.end(), [&](const std::wstring& a, const std::wstring& b) {
    return _wcsicmp(name_of(a).c_str(), name_of(b).c_str()) < 0;
  });
  std::wstring out;
  for (const auto& v : vars) out += v + L'\0';
  return out + L'\0';
}

}  // namespace

bool open_shell_window(const std::string& dir, const std::string& command,
                       const std::vector<std::pair<std::string, std::string>>& env, std::string* err) {
  if (env_exists(env::kSshConnection) || env_exists(env::kSshTty))
    return *err = "no desktop to open a window on: this is a session over SSH", false;
  USEROBJECTFLAGS station{};
  DWORD needed = 0;
  if (GetUserObjectInformationW(GetProcessWindowStation(), UOI_FLAGS, &station, sizeof station, &needed) &&
      !(station.dwFlags & WSF_VISIBLE))
    return *err = "no desktop to open a window on: flyx runs as a service", false;
  // Windows' own PowerShell, by its place under System32 rather than by a search of PATH.
  wchar_t system[MAX_PATH];
  const UINT n = GetSystemDirectoryW(system, MAX_PATH);
  if (n == 0 || n >= MAX_PATH) return *err = "the system folder was not found", false;
  const std::wstring exe = std::wstring(system, n) + L"\\WindowsPowerShell\\v1.0\\powershell.exe";
  // The command as -EncodedCommand takes it (base64 of UTF-16LE): no quoting of it can go wrong.
  const std::wstring text = wide(command);
  const std::string encoded = base64(reinterpret_cast<const unsigned char*>(text.data()), text.size() * sizeof(wchar_t));
  std::wstring line = L"\"" + exe + L"\" -NoExit -NoLogo -EncodedCommand " + wide(encoded);
  std::wstring environment = environment_with(env);
  STARTUPINFOW si{};
  si.cb = sizeof si;
  PROCESS_INFORMATION pi{};
  if (!CreateProcessW(exe.c_str(), line.data(), nullptr, nullptr, FALSE, CREATE_NEW_CONSOLE | CREATE_UNICODE_ENVIRONMENT,
                      environment.data(), wide(dir).c_str(), &si, &pi))
    return *err = "PowerShell did not start (error " + std::to_string(GetLastError()) + ")", false;
  CloseHandle(pi.hThread);
  CloseHandle(pi.hProcess);
  return true;
}

namespace {

// capture_stderr: the sink, and standard error's handle before (nullptr: no capture).
std::mutex g_capture_mu;
std::function<void(const std::string&)> g_capture_sink;
HANDLE g_original_stderr = nullptr;

void deliver(const std::string& line) {
  std::function<void(const std::string&)> sink;
  {
    std::lock_guard<std::mutex> lock(g_capture_mu);
    sink = g_capture_sink;
  }
  if (sink) sink(line);
}

}  // namespace

bool capture_stderr(std::function<void(const std::string& line)> sink) {
  std::lock_guard<std::mutex> lock(g_capture_mu);
  if (g_original_stderr) {
    g_capture_sink = std::move(sink);
    return true;
  }
  HANDLE r = nullptr, w = nullptr;
  if (!CreatePipe(&r, &w, nullptr, 1 << 16)) return false;
  std::fflush(stderr);
  // The handle standard error had, kept open: fd 2 is moved onto the pipe below, which closes its old handle.
  HANDLE original = nullptr;
  if (!DuplicateHandle(GetCurrentProcess(), GetStdHandle(STD_ERROR_HANDLE), GetCurrentProcess(), &original, 0, FALSE,
                       DUPLICATE_SAME_ACCESS))
    original = nullptr;
  const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(w), _O_BINARY);  // owns w from here
  if (fd < 0 || _dup2(fd, 2) != 0) {
    if (fd >= 0) _close(fd);
    else CloseHandle(w);
    CloseHandle(r);
    if (original) CloseHandle(original);
    return false;
  }
  _close(fd);
  // Libraries loaded after this (the backends, each with a C runtime of its own) take standard error from here.
  SetStdHandle(STD_ERROR_HANDLE, reinterpret_cast<HANDLE>(_get_osfhandle(2)));
  g_original_stderr = original ? original : INVALID_HANDLE_VALUE;
  g_capture_sink = std::move(sink);
  std::thread([r] {
    std::string line;
    char buf[4096];
    DWORD n = 0;
    while (ReadFile(r, buf, sizeof(buf), &n, nullptr) && n > 0) {
      for (DWORD i = 0; i < n; ++i) {
        if (buf[i] == '\n') {
          deliver(line);
          line.clear();
        } else if (buf[i] != '\r') {
          line += buf[i];
        }
      }
    }
    if (!line.empty()) deliver(line);
  }).detach();
  return true;
}

void write_original_stderr(const std::string& text) {
  HANDLE h = nullptr;
  {
    std::lock_guard<std::mutex> lock(g_capture_mu);
    h = g_original_stderr;
  }
  if (!h) {
    std::fwrite(text.data(), 1, text.size(), stderr);
    std::fflush(stderr);
    return;
  }
  if (h == INVALID_HANDLE_VALUE) return;
  DWORD written = 0;
  WriteFile(h, text.data(), DWORD(text.size()), &written, nullptr);
}

void sleep_ms(int ms) { Sleep(DWORD(ms)); }

void sleep_us(int64_t us) {
  struct Timer {
    HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    ~Timer() {
      if (h) CloseHandle(h);
    }
  };
  thread_local Timer timer;  // one per sleeping thread
  LARGE_INTEGER due;
  due.QuadPart = -us * 10;  // relative, in 100 ns
  if (timer.h && SetWaitableTimer(timer.h, &due, 0, nullptr, nullptr, FALSE)) {
    WaitForSingleObject(timer.h, INFINITE);
    return;
  }
  std::this_thread::sleep_for(std::chrono::microseconds(us));  // before Windows 10 1803: the tick
}

int cpu_count() {
  const DWORD n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
  return n > 0 ? int(n) : 1;
}

struct Terminal::Saved {
  DWORD in_mode = 0, out_mode = 0;
};

Terminal::Terminal() = default;

Terminal::~Terminal() {
  if (!saved_) return;
  SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), saved_->in_mode);
  SetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), saved_->out_mode);
}

bool Terminal::raw() {
  HANDLE in = GetStdHandle(STD_INPUT_HANDLE), out = GetStdHandle(STD_OUTPUT_HANDLE);
  auto s = std::make_unique<Saved>();
  if (!GetConsoleMode(in, &s->in_mode) || !GetConsoleMode(out, &s->out_mode)) return false;
  // keys one at a time, no echo; the escape sequences the panel draws with understood; suppress auto-wrap scroll
  const DWORD out_vt = s->out_mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
  if (!SetConsoleMode(in, s->in_mode & ~DWORD(ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT)) ||
      (!SetConsoleMode(out, out_vt | DISABLE_NEWLINE_AUTO_RETURN) && !SetConsoleMode(out, out_vt)))
    return false;
  saved_ = std::move(s);
  return true;
}

void Terminal::size(int* cols, int* rows) const {
  CONSOLE_SCREEN_BUFFER_INFO b{};
  if (GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &b)) {
    *cols = b.srWindow.Right - b.srWindow.Left + 1;
    *rows = b.srWindow.Bottom - b.srWindow.Top + 1;
  } else {
    *cols = 100;
    *rows = 32;
  }
}

int Terminal::key(int timeout_ms) {
  HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
  const double end = now_ms() + timeout_ms;
  for (;;) {
    const double left = end - now_ms();
    if (WaitForSingleObject(in, left > 0 ? DWORD(left) : 0) != WAIT_OBJECT_0) return -1;
    INPUT_RECORD r{};
    DWORD n = 0;
    if (!ReadConsoleInputA(in, &r, 1, &n) || n == 0) return -1;
    if (r.EventType == KEY_EVENT && r.Event.KeyEvent.bKeyDown && r.Event.KeyEvent.uChar.AsciiChar)
      return static_cast<unsigned char>(r.Event.KeyEvent.uChar.AsciiChar);
    if (left <= 0) return -1;  // other events (focus, mouse, key up): none of them a key
  }
}

}  // namespace flyx::os
