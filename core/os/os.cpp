// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/os/os.h"

#include <atomic>
#include <chrono>
#include <cstring>

#include "core/os/env.h"
#include "core/os/os_shared.h"

namespace flyx::os {
namespace {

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

struct MemoryOverride {
  std::mutex mu;
  std::function<HostMemory()> fn;
};

MemoryOverride& memory_override() {
  static MemoryOverride state;
  return state;
}

std::atomic<NowMsFn> g_now_ms_override{nullptr};

}  // namespace

std::string find_executable(const std::string& name) {
  return find_executable_in(name, executable_dir(), getenv_str(env::kPath));
}

std::string first_in_dirs(std::string_view sibling_dir, std::string_view path_env, char separator,
                          const std::function<std::string(std::string_view dir)>& in_dir) {
  if (std::string hit = in_dir(sibling_dir); !hit.empty()) return hit;
  for (;;) {
    const size_t sep = path_env.find(separator);
    if (std::string hit = in_dir(path_env.substr(0, sep)); !hit.empty()) return hit;
    if (sep == std::string_view::npos) return {};
    path_env.remove_prefix(sep + 1);
  }
}

void CapturedLines::set_sink(Sink sink) {
  std::lock_guard<std::mutex> lock(mu_);
  sink_ = std::move(sink);
}

void CapturedLines::feed(const char* bytes, size_t n) {
  for (const char c : std::string_view(bytes, n)) {
    if (c == '\n')
      deliver();
    else if (c != '\r')
      line_ += c;
  }
}

void CapturedLines::finish() {
  if (!line_.empty()) deliver();
}

void CapturedLines::deliver() {
  Sink sink;
  {
    std::lock_guard<std::mutex> lock(mu_);
    sink = sink_;
  }
  if (sink) sink(line_);
  line_.clear();
}

DirectFile::~DirectFile() { close(); }

bool DirectFile::validate_page_read(uint64_t aligned_offset, void* aligned_buf, size_t aligned_bytes,
                                    std::string* err) const {
  auto fail = [&](const char* message) {
    if (err) *err = path_ + message;
    return false;
  };
  if (!is_open() || !aligned_buf || aligned_bytes == 0) return fail(": invalid direct read arguments");
  if (aligned_offset >= size_) return fail(": read past end of file");
  if ((aligned_offset % alignment_) != 0 || (aligned_bytes % alignment_) != 0 ||
      (reinterpret_cast<uintptr_t>(aligned_buf) % alignment_) != 0)
    return fail(": unaligned direct page read");
  return true;
}

bool DirectFile::read_at(uint64_t offset, void* dst, size_t bytes, std::string* err) const {
  auto fail = [&](const char* message) {
    if (err) *err = path_ + message;
    return false;
  };
  if (!is_open()) return fail(": direct file not open");
  if (bytes == 0) return offset <= size_;
  if (!dst || offset > size_ || bytes > size_ - offset) return fail(": read past end of file");
  if ((offset % alignment_) == 0 && (bytes % alignment_) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) % alignment_) == 0) {
    return read_pages(offset, dst, bytes, nullptr, err);
  }
  const uint64_t aligned_off = (offset / alignment_) * alignment_;
  const size_t lead = static_cast<size_t>(offset - aligned_off);
  const size_t aligned_len = ((lead + bytes) + alignment_ - 1) / alignment_ * alignment_;
  thread_local ThreadBounce bounce;
  uint8_t* tmp = bounce.ensure(aligned_len, alignment_);
  if (!tmp) return fail(": aligned bounce allocation failed");
  size_t got = 0;
  if (!read_pages(aligned_off, tmp, aligned_len, &got, err)) return false;
  if (got < lead + bytes) return fail(": shorter than expected");
  std::memcpy(dst, tmp + lead, bytes);
  return true;
}

bool MappedFile::direct_active() const {
  const DirectFile* df = ensure_direct();
  return df && df->is_direct();
}

double MappedFile::cached_page_read_ms(uint64_t offset) const {
  if (offset >= size_) return -1;
#ifdef _WIN32
  const DirectFile* df = ensure_direct();  // kCached
#else
  const DirectFile* df = nullptr;  // read_at uses the cached descriptor on POSIX
#endif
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
  if (count == 0) return true;
  if (!reqs) return false;
#ifdef _WIN32
  if (data_) return read_mapped_batch(reqs, count);
#endif
  if (const DirectFile* df = ensure_direct()) return df->read_pages_batch(reqs, count);
  for (size_t i = 0; i < count; ++i) {
    if (!reqs[i].dst || reqs[i].bytes == 0 || reqs[i].offset >= size_) return false;
    const size_t want = static_cast<size_t>(std::min<uint64_t>(reqs[i].bytes, size_ - reqs[i].offset));
    if (!read_at(reqs[i].offset, reqs[i].dst, want)) return false;
    if (want < reqs[i].bytes) std::memset(static_cast<uint8_t*>(reqs[i].dst) + want, 0, reqs[i].bytes - want);
  }
  return true;
}

RandomAccessFile::~RandomAccessFile() { close(); }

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

std::function<HostMemory()> set_host_memory_for_test(std::function<HostMemory()> fn) {
  auto& state = memory_override();
  std::lock_guard<std::mutex> lock(state.mu);
  return std::exchange(state.fn, std::move(fn));
}

HostMemory platform_host_memory();

HostMemory host_memory() {
  std::function<HostMemory()> fn;
  {
    auto& state = memory_override();
    std::lock_guard<std::mutex> lock(state.mu);
    fn = state.fn;
  }
  return fn ? fn() : platform_host_memory();
}

SystemMemory system_memory() {
  const HostMemory m = host_memory();
  return {m.total, m.available};
}

}  // namespace flyx::os
