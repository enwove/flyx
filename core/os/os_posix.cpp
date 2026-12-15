// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/os/cgroup_memory.h"
#include "core/os/disk_bytes.h"
#include "core/os/env.h"
#include "core/os/os.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/utsname.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <iterator>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

extern char** environ;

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

void set_err(std::string* err, const std::string& msg) {
  if (err) *err = msg;
}

}  // namespace

DirectFile::~DirectFile() { close(); }

void DirectFile::close() {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
  size_ = 0;
  direct_ = false;
}

bool DirectFile::is_open() const { return fd_ >= 0; }

void* DirectFile::alloc_aligned(size_t bytes, size_t alignment) {
  const size_t align = std::max(alignment, sizeof(void*));
  void* ptr = nullptr;
  if (posix_memalign(&ptr, align, std::max<size_t>(bytes, 1)) != 0) return nullptr;
  return ptr;
}

void DirectFile::free_aligned(void* ptr) { std::free(ptr); }

bool DirectFile::same_file(intptr_t other) const {
  struct stat a {}, b {};
  return fd_ >= 0 && other >= 0 && fstat(fd_, &a) == 0 && fstat(int(other), &b) == 0 && a.st_dev == b.st_dev &&
         a.st_ino == b.st_ino;
}

bool DirectFile::open(const std::string& path, std::string* err, Mode mode) {
  close();
  path_ = path;
  alignment_ = kDefaultAlignment;
  int fd = -1;
  if (mode == kCached) {
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    direct_ = false;
  } else {
#ifdef O_DIRECT
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd >= 0) {
      direct_ = true;
    } else if (errno == EINVAL || errno == EOPNOTSUPP || errno == EPERM) {
      fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      direct_ = false;
    }
#elif defined(F_NOCACHE)
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0 && fcntl(fd, F_NOCACHE, 1) == 0) direct_ = true;
#else
    fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    direct_ = false;
#endif
  }
  if (fd < 0) {
    set_err(err, path + ": " + strerror(errno));
    return false;
  }
  struct stat st {};
  if (fstat(fd, &st) != 0 || st.st_size <= 0) {
    set_err(err, path + ": cannot stat or empty");
    ::close(fd);
    direct_ = false;
    return false;
  }
  size_ = static_cast<uint64_t>(st.st_size);
#if defined(__linux__) && defined(STATX_DIOALIGN)
  struct statx stx {};
  if (statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx) == 0 && (stx.stx_mask & STATX_DIOALIGN)) {
    const size_t dio = std::max<size_t>(stx.stx_dio_mem_align, stx.stx_dio_offset_align);
    if (dio > 0) {
      size_t align = kDefaultAlignment;
      while (align < dio) align *= 2;
      alignment_ = align;
    }
  } else
#endif
  if (st.st_blksize > 0) {
    const size_t blk = static_cast<size_t>(st.st_blksize);
    if (blk <= (64u << 10)) {
      size_t align = kDefaultAlignment;
      while (align < blk) align *= 2;
      alignment_ = align;
    }
  }
  if (direct_) {
    // Some filesystems (e.g. tmpfs/overlayfs) accept O_DIRECT on open but reject aligned pread with EINVAL.
    void* probe = alloc_aligned(alignment_, alignment_);
    if (!probe) {
      ::close(fd);
      size_ = 0;
      direct_ = false;
      set_err(err, path + ": probe allocation failed");
      return false;
    }
    ssize_t r = 0;
    do { r = pread(fd, probe, alignment_, 0); } while (r < 0 && errno == EINTR);
    const int why = errno;
    free_aligned(probe);
    if (r < 0 && (why == EINVAL || why == EOPNOTSUPP)) {
      ::close(fd);
      fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
      if (fd < 0) {
        size_ = 0;
        direct_ = false;
        set_err(err, path + ": " + strerror(errno));
        return false;
      }
      direct_ = false;
    } else if (r <= 0) {
      ::close(fd);
      size_ = 0;
      direct_ = false;
      set_err(err, path + ": " + (r == 0 ? "shorter than expected" : strerror(why)));
      return false;
    }
  }
  fd_ = fd;
  return true;
}

bool DirectFile::read_pages(uint64_t aligned_offset, void* aligned_buf, size_t aligned_bytes,
                            size_t* bytes_read, std::string* err) const {
  if (fd_ < 0 || !aligned_buf || aligned_bytes == 0) {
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
  const size_t want = static_cast<size_t>(std::min<uint64_t>(aligned_bytes, size_ - aligned_offset));
  auto* p = static_cast<uint8_t*>(aligned_buf);
  size_t done = 0;
  while (done < want) {
    const size_t left = want - done;
    const size_t req = direct_ ? ((left + alignment_ - 1) / alignment_) * alignment_ : left;
    const ssize_t r = pread(fd_, p + done, req, static_cast<off_t>(aligned_offset + done));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) {
      set_err(err, path_ + ": " + (r == 0 ? "shorter than expected" : strerror(errno)));
      return false;
    }
    done += static_cast<size_t>(r);
    if (done < want && direct_ && (done % alignment_) != 0) {
      set_err(err, path_ + ": short unaligned direct read");
      return false;
    }
  }
  if (want < aligned_bytes) std::memset(p + want, 0, aligned_bytes - want);
  if (bytes_read) *bytes_read = want;
  return true;
}

bool DirectFile::batch_reads_in_flight() { return false; }

bool DirectFile::read_pages_batch(const PageRead* reqs, size_t count, std::string* err) const {
  for (size_t i = 0; i < count; ++i) {
    if (!read_pages(reqs[i].offset, reqs[i].dst, reqs[i].bytes, nullptr, err)) return false;
  }
  return true;
}

struct DirectRead::State {
  bool begun = false;  // begin_read read the pages, and no end_read yet
};

DirectRead::DirectRead() : s_(std::make_unique<State>()) {}
DirectRead::~DirectRead() = default;
bool DirectRead::pending() const { return s_->begun; }

bool DirectFile::begin_read(uint64_t aligned_offset, void* aligned_buf, size_t aligned_bytes, DirectRead* r,
                            std::string* err) const {
  if (!r || r->pending()) {
    set_err(err, path_ + ": a read already in flight");
    return false;
  }
  // Read here and now: a read that fails is refused as begin_read's own (nothing in flight).
  r->s_->begun = read_pages(aligned_offset, aligned_buf, aligned_bytes, nullptr, err);
  return r->s_->begun;
}

bool DirectFile::end_read(DirectRead* r, std::string* err) const {
  if (!r || !r->pending()) {
    set_err(err, path_ + ": no read in flight");
    return false;
  }
  r->s_->begun = false;
  return true;
}

bool DirectFile::read_at(uint64_t offset, void* dst, size_t bytes, std::string* err) const {
  if (fd_ < 0) {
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
  if (data_) munmap(const_cast<uint8_t*>(data_), size_);
  if (fd_ >= 0) close(fd_);
}

bool MappedFile::open(const std::string& path, std::string* err) {
  path_ = path;
  fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd_ < 0) {
    *err = path + ": " + strerror(errno);
    return false;
  }
  struct stat st {};
  if (fstat(fd_, &st) != 0 || st.st_size == 0) {
    *err = path + ": cannot stat or empty";
    return false;
  }
  size_ = static_cast<size_t>(st.st_size);
  void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (p == MAP_FAILED) {
    *err = path + ": mmap failed: " + strerror(errno);
    size_ = 0;
    return false;
  }
  data_ = static_cast<const uint8_t*>(p);
  return true;
}

void MappedFile::release_pages() const {
  if (data_ && size_) madvise(const_cast<uint8_t*>(data_), size_, MADV_DONTNEED);
#ifdef POSIX_FADV_DONTNEED
  if (fd_ >= 0) posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
}

void MappedFile::read_ahead(size_t offset, size_t len) const {
  if (!data_ || offset >= size_) return;
  const size_t page = size_t(sysconf(_SC_PAGESIZE));
  const size_t first = offset / page * page, end = std::min(size_, offset + len);
  madvise(const_cast<uint8_t*>(data_) + first, end - first, MADV_WILLNEED);
}

RandomAccessFile::~RandomAccessFile() { close(); }

void RandomAccessFile::close() {
  if (handle_ >= 0) ::close(int(handle_));
  handle_ = -1;
}

bool RandomAccessFile::open(const std::string& path, uint64_t size, std::string* err, Mode mode) {
  close();
  path_ = path;
  const int flags = mode == kReadExisting ? O_RDONLY : O_RDWR | O_CREAT;
  const int fd = ::open(path.c_str(), flags | O_CLOEXEC, 0644);
  if (fd < 0) return *err = path + ": " + strerror(errno), false;
  struct stat st {};
  const int stat_result = fstat(fd, &st);
  if (!stat_result && mode == kReadExisting && uint64_t(st.st_size) != size) {
    *err = path + ": unexpected file size";
    ::close(fd);
    return false;
  }
  if (stat_result || (mode == kReadWrite && uint64_t(st.st_size) != size && ftruncate(fd, off_t(size)) != 0)) {
    *err = path + ": " + strerror(errno);
    ::close(fd);
    return false;
  }
  handle_ = fd;
  return true;
}

bool RandomAccessFile::write_at(uint64_t offset, const void* data, size_t n, std::string* err) const {
  const auto* p = static_cast<const char*>(data);
  while (n > 0) {
    const ssize_t w = pwrite(int(handle_), p, n, off_t(offset));
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return *err = path_ + ": " + strerror(errno), false;
    p += w, offset += uint64_t(w), n -= size_t(w);
  }
  return true;
}

static bool read_exact(int handle, uint64_t offset, void* data, size_t n, std::string* err) {
  auto* p = static_cast<char*>(data);
  while (n > 0) {
    const ssize_t r = pread(handle, p, n, off_t(offset));
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return *err = (r == 0 ? "shorter than expected" : std::string(strerror(errno))), false;
    p += r, offset += uint64_t(r), n -= size_t(r);
  }
  return true;
}
bool RandomAccessFile::read_at(uint64_t offset, void* data, size_t n, std::string* err) const {
  if (read_exact(int(handle_), offset, data, n, err)) return true;
  *err = path_ + ": " + *err;
  return false;
}

uint64_t disk_bytes(const std::string& path) {
  struct stat st {};
  return stat(path.c_str(), &st) == 0 ? uint64_t(st.st_blocks) * 512 : 0;  // st_blocks: 512-byte units (POSIX)
}

bool MappedFile::read_at(uint64_t offset, void* data, size_t n) const {
  std::string err;
  return offset <= size_ && n <= size_ - offset && read_exact(fd_, offset, data, n, &err);
}

const DirectFile* MappedFile::ensure_direct() const {
  std::call_once(direct_once_, [&] {
    if (path_.empty()) return;
    auto df = std::make_unique<DirectFile>();
    if (df->open(path_, nullptr) && df->same_file(fd_)) direct_ = std::move(df);
  });
  return direct_.get();
}

std::unique_ptr<DirectFile> MappedFile::open_unbuffered() const {
  if (path_.empty() || fd_ < 0) return nullptr;
  auto df = std::make_unique<DirectFile>();
  if (!df->open(path_, nullptr, DirectFile::kUnbuffered) || !df->is_direct() || !df->same_file(fd_)) return nullptr;
  return df;
}

double MappedFile::cached_page_read_ms(uint64_t offset) const {
  if (offset >= size_ || fd_ < 0) return -1;
  const size_t page = DirectFile::kDefaultAlignment;
  thread_local ThreadBounce bounce;
  uint8_t* buf = bounce.ensure(page, page);
  if (!buf) return -1;
  const uint64_t at = offset / page * page;
  std::string err;
  const double t0 = now_ms();
  const bool ok = read_exact(fd_, at, buf, size_t(std::min<uint64_t>(page, size_ - at)), &err);  // fd_ reads cached
  return ok ? now_ms() - t0 : -1;
}

bool MappedFile::read_direct(uint64_t offset, void* data, size_t n) const {
  if (const DirectFile* df = ensure_direct()) return df->read_at(offset, data, n, nullptr);
  return read_at(offset, data, n);
}

bool MappedFile::read_direct_batch(const DirectFile::PageRead* reqs, size_t count) const {
  if (const DirectFile* df = ensure_direct()) return df->read_pages_batch(reqs, count, nullptr);
  if (count > 0 && !reqs) return false;
  for (size_t i = 0; i < count; ++i) {
    if (!reqs[i].dst || reqs[i].bytes == 0 || reqs[i].offset >= size_) return false;
    const size_t want = static_cast<size_t>(std::min<uint64_t>(reqs[i].bytes, size_ - reqs[i].offset));
    if (!read_at(reqs[i].offset, reqs[i].dst, want)) return false;
    if (want < reqs[i].bytes) std::memset(static_cast<uint8_t*>(reqs[i].dst) + want, 0, reqs[i].bytes - want);
  }
  return true;
}

bool MappedFile::direct_active() const {
  const DirectFile* df = ensure_direct();
  return df && df->is_direct();
}

FileLock::~FileLock() {
  if (handle_ >= 0) ::close(int(handle_));
}

FileLock::Result FileLock::try_lock(std::string* err) {
  if (handle_ >= 0) return Result::kLocked;
  const int fd = ::open(path_.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
  if (fd < 0) {
    *err = path_ + ": " + strerror(errno);
    return Result::kError;
  }
  int rc;
  do { rc = flock(fd, LOCK_EX | LOCK_NB); } while (rc != 0 && errno == EINTR);
  if (rc == 0) {
    handle_ = fd;
    return Result::kLocked;
  }
  const int why = errno;
  ::close(fd);
  if (why == EWOULDBLOCK || why == EAGAIN) return Result::kBusy;
  *err = path_ + ": " + strerror(why);
  return Result::kError;
}

DynLib::~DynLib() {
  if (handle_) dlclose(handle_);
}

bool DynLib::open(const std::string& path, std::string* err) {
  handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle_) {
    const char* e = dlerror();
    *err = e ? e : "dlopen failed";
    return false;
  }
  return true;
}

void* DynLib::symbol(const char* name) const { return handle_ ? dlsym(handle_, name) : nullptr; }

std::vector<std::string> utf8_arguments(int argc, char** argv) { return std::vector<std::string>(argv, argv + argc); }

void raw_utf8_stdio() {}

std::string own_module_path() {
  Dl_info info{};
  if (dladdr(reinterpret_cast<void*>(&own_module_path), &info) != 0 && info.dli_fname && info.dli_fname[0] == '/')
    return info.dli_fname;
  char buf[PATH_MAX];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return "";
  buf[n] = 0;
  return buf;
}

std::string executable_dir() {
  char buf[PATH_MAX];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return ".";
  buf[n] = 0;
  std::string s(buf);
  auto k = s.rfind('/');
  return k == std::string::npos ? "." : s.substr(0, k);
}

std::string getenv_str(const char* name, const std::string& fallback) {
  const char* v = std::getenv(name);
  return v && *v ? std::string(v) : fallback;
}

bool env_exists(const char* name) { return std::getenv(name) != nullptr; }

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

namespace {

// A "Key:   123 kB" line of a /proc file, in bytes (0 when absent).
uint64_t proc_kb(const char* path, const std::string& key) {
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line))
    if (line.compare(0, key.size(), key) == 0) return std::strtoull(line.c_str() + key.size(), nullptr, 10) * 1024;
  return 0;
}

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

ProcessUsage process_usage() {
  ProcessUsage u;
  rusage r{};
  if (getrusage(RUSAGE_SELF, &r) == 0)
    u.cpu_seconds = double(r.ru_utime.tv_sec + r.ru_stime.tv_sec) + (r.ru_utime.tv_usec + r.ru_stime.tv_usec) / 1e6;
  u.rss_bytes = proc_kb("/proc/self/status", "VmRSS:");
  return u;
}

HostMemory host_memory() {
  std::function<HostMemory()> override_fn;
  {
    std::lock_guard<std::mutex> lock(host_memory_override_mu());
    override_fn = host_memory_override_fn();
  }
  if (override_fn) return override_fn();
  HostMemory m;
  m.host_total = proc_kb("/proc/meminfo", "MemTotal:");
  m.host_available = proc_kb("/proc/meminfo", "MemAvailable:");
  // Unmovable pinned host allocations cannot claim MIGRATE_CMA pages even when page cache currently sits inside CMA
  // (counted in MemAvailable) or when Linux 7.0 reports dynamic hugetlb CMA in CmaFree with CmaTotal=0.
  m.cma_free = std::max(proc_kb("/proc/meminfo", "CmaTotal:"), proc_kb("/proc/meminfo", "CmaFree:"));
  if (m.host_total == 0) {
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page > 0) m.host_total = uint64_t(pages) * uint64_t(page);
  }
  m.total = m.host_total;
  m.available = m.host_available;
  m.process_rss = proc_kb("/proc/self/status", "VmRSS:");
  m.process_anon = proc_kb("/proc/self/status", "RssAnon:");
  m.process_file = proc_kb("/proc/self/status", "RssFile:");
  m.process_shmem = proc_kb("/proc/self/status", "RssShmem:");
#if defined(__linux__)
  if (std::ifstream mf("/proc/sys/vm/min_free_kbytes"); mf) {
    uint64_t kb = 0;
    if (mf >> kb) m.min_free = kb * 1024;
  }
  const auto read = [](const std::string& path) {
    std::ifstream f(path);
    std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return text;
  };
  const long page = sysconf(_SC_PAGESIZE);
  const uint64_t page_size = page > 0 ? uint64_t(page) : 4096ull;
  m.watermark_headroom = zoneinfo_watermark_headroom(read("/proc/zoneinfo"), page_size);
  if (m.watermark_headroom == 0 && (m.min_free > 0 || m.host_total > 0)) {
    uint64_t wsf = 10;  // Linux default /proc/sys/vm/watermark_scale_factor (0.1%)
    if (std::ifstream sf("/proc/sys/vm/watermark_scale_factor"); sf) {
      uint64_t v = 0;
      if (sf >> v) wsf = v;
    }
    const uint64_t scaled = (m.host_total / 10000) * wsf + ((m.host_total % 10000) * wsf) / 10000;
    m.watermark_headroom = std::max(m.min_free / 4, scaled);
  }
  // The machine's figures, bounded by the memory cgroup's (core/os/cgroup_memory.h): past its limit the kernel stops
  // the process, however much the machine has free.  On Linux >= 7.0, freed cuMemCreate(HOST) pages kept in the
  // NVIDIA driver's reclaimable pool appear in /proc/meminfo's KReclaimable - SReclaimable (NR_KERNEL_MISC_RECLAIMABLE)
  // while remaining charged to cgroup v2's `kernel` counter.
  const HostKernelMisc host_km = parse_meminfo_kernel_misc(read("/proc/meminfo"));
  const CgroupMemory cg = cgroup_memory(read("/proc/self/cgroup"), read, host_km);
  m.cgroup_v2 = cg.v2;
  m.cgroup_limit = cg.limit;
  m.cgroup_available = cg.available;
  m.cgroup_non_file_available = cg.non_file_available;
  m.cgroup_pinnable_available = cg.pinnable_available;
  m.cgroup_current = cg.current;
  m.cgroup_anon = cg.anon;
  m.cgroup_shmem = cg.shmem;
  m.cgroup_kernel = cg.kernel;
  m.cgroup_slab_reclaimable = cg.slab_reclaimable;
  m.cgroup_kernel_reclaimable = cg.kernel_reclaimable;
  m.cgroup_file_mapped = cg.file_mapped;
  m.cgroup_active_file = cg.active_file;
  m.cgroup_inactive_file = cg.inactive_file;
  m.cgroup_swap_limit = cg.swap_limit;
  m.total = std::min(m.total, cg.limit);
  m.available = std::min(m.available, cg.available);
#endif
  return m;
}

SystemMemory system_memory() {
  const HostMemory m = host_memory();
  return {m.total, m.available};
}

std::string os_release() {
  utsname u{};
  if (uname(&u) == 0) return std::string(u.sysname) + " " + u.release;
  return "posix";
}

std::string gpu_driver_version() {
#if defined(__linux__)
  auto trim = [](std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
    return s.substr(i);
  };
  if (std::ifstream f("/sys/module/nvidia/version"); f) {
    std::string line;
    if (std::getline(f, line)) {
      line = trim(std::move(line));
      if (!line.empty()) return line;
    }
  }
  if (std::ifstream f("/proc/driver/nvidia/version"); f) {
    std::string line;
    if (std::getline(f, line)) {
      const size_t pos = line.find("Module");
      if (pos != std::string::npos) {
        size_t i = pos + 6;
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ' && line[j] != '\t' && line[j] != '\r' && line[j] != '\n') ++j;
        if (j > i) return line.substr(i, j - i);
      }
    }
  }
#endif
  return "";
}

double system_cpu_seconds() {
#if defined(__APPLE__)
  return 0;
#else
  // /proc/stat's first line: "cpu  user nice system idle iowait irq softirq steal ...", in clock ticks.
  std::ifstream f("/proc/stat");
  std::string name;
  uint64_t v[8] = {};
  if (!(f >> name) || name != "cpu") return 0;
  for (uint64_t& x : v)
    if (!(f >> x)) return 0;
  const long hz = sysconf(_SC_CLK_TCK);
  return hz > 0 ? double(v[0] + v[1] + v[2] + v[5] + v[6] + v[7]) / double(hz) : 0;  // all but idle and iowait
#endif
}

DiskBytes system_disk_bytes() {
#if defined(__APPLE__)
  return {};
#else
  std::ifstream f("/proc/diskstats");
  if (!f) return {};
  const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  // A whole disk is a block device with a device of its own (/sys/block/NAME/device): a partition is no block device
  // there, and a device-mapper or RAID volume, a loop file, a RAM disk or zram has no device under it.  sysfs writes a
  // '/' of the name (cciss/c0d0) as '!'.
  return parse_diskstats(text, [](std::string_view name) {
    std::string dir(name);
    std::replace(dir.begin(), dir.end(), '/', '!');
    struct stat st{};
    return stat(("/sys/block/" + dir + "/device").c_str(), &st) == 0;
  });
#endif
}

void release_working_set() {}

bool load_reads_unbuffered() { return false; }

int process_id() { return static_cast<int>(getpid()); }

bool process_running(int pid) { return pid > 0 && (kill(pid_t(pid), 0) == 0 || errno == EPERM); }

bool stdout_is_terminal() { return isatty(STDOUT_FILENO) != 0; }
bool stdin_is_terminal() { return isatty(STDIN_FILENO) != 0; }
bool stderr_is_terminal() { return isatty(STDERR_FILENO) != 0; }
bool owns_console() { return false; }

void sleep_ms(int ms) { usleep(useconds_t(ms) * 1000); }

void sleep_us(int64_t us) { std::this_thread::sleep_for(std::chrono::microseconds(us)); }

int cpu_count() {
  const long n = sysconf(_SC_NPROCESSORS_ONLN);
  return n > 0 ? int(n) : 1;
}

struct Terminal::Saved {
  termios mode{};
};

Terminal::Terminal() = default;

Terminal::~Terminal() {
  if (saved_) tcsetattr(STDIN_FILENO, TCSANOW, &saved_->mode);
}

bool Terminal::raw() {
  if (!isatty(STDIN_FILENO)) return false;
  auto s = std::make_unique<Saved>();
  if (tcgetattr(STDIN_FILENO, &s->mode) != 0) return false;
  termios t = s->mode;
  t.c_lflag &= ~tcflag_t(ICANON | ECHO);
  t.c_cc[VMIN] = 0;
  t.c_cc[VTIME] = 0;
  if (tcsetattr(STDIN_FILENO, TCSANOW, &t) != 0) return false;
  saved_ = std::move(s);
  return true;
}

void Terminal::size(int* cols, int* rows) const {
  winsize w{};
  if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_col > 0) {
    *cols = w.ws_col;
    *rows = w.ws_row;
  } else {
    *cols = 100;
    *rows = 32;
  }
}

int Terminal::key(int timeout_ms) {
  pollfd p{STDIN_FILENO, POLLIN, 0};
  if (poll(&p, 1, timeout_ms) <= 0) return -1;
  unsigned char c = 0;
  return read(STDIN_FILENO, &c, 1) == 1 ? c : -1;
}

namespace {

bool is_wsl() {
  std::ifstream f("/proc/sys/kernel/osrelease");
  std::string release;
  std::getline(f, release);
  for (char& c : release) c = char(std::tolower(static_cast<unsigned char>(c)));
  return release.find("microsoft") != std::string::npos || release.find("wsl") != std::string::npos;
}

// Starts a program with its standard streams on /dev/null and reaps it on a thread of its own: false when it did not
// start.
bool spawn_detached(const std::vector<std::string>& args) {
  std::vector<char*> argv;
  for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  for (int fd = 0; fd < 3; ++fd) posix_spawn_file_actions_addopen(&fa, fd, "/dev/null", fd ? O_WRONLY : O_RDONLY, 0);
  pid_t pid = 0;
  const int rc = posix_spawnp(&pid, argv[0], &fa, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  if (rc != 0) return false;
  std::thread([pid] {
    int status = 0;
    waitpid(pid, &status, 0);
  }).detach();
  return true;
}

// Runs a program to its end with what it writes to standard output in *out: its exit status, 127 when it did not
// start (as a shell says of a program it does not find), -1 when it ended some other way.
int run_for_output(const std::vector<std::string>& args, std::string* out) {
  int p[2];
  if (pipe(p) != 0) return 127;
  std::vector<char*> argv;
  for (const auto& a : args) argv.push_back(const_cast<char*>(a.c_str()));
  argv.push_back(nullptr);
  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addopen(&fa, 0, "/dev/null", O_RDONLY, 0);
  posix_spawn_file_actions_adddup2(&fa, p[1], 1);
  posix_spawn_file_actions_addopen(&fa, 2, "/dev/null", O_WRONLY, 0);
  posix_spawn_file_actions_addclose(&fa, p[0]);
  posix_spawn_file_actions_addclose(&fa, p[1]);
  pid_t pid = 0;
  const int rc = posix_spawnp(&pid, argv[0], &fa, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&fa);
  close(p[1]);
  if (rc != 0) {
    close(p[0]);
    return 127;
  }
  char buf[4096];
  for (ssize_t n; (n = read(p[0], buf, sizeof buf)) > 0 || (n < 0 && errno == EINTR);)
    if (n > 0) out->append(buf, size_t(n));
  close(p[0]);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

// capture_stderr: the sink, and the descriptor standard error had before (-1: no capture).
std::mutex g_capture_mu;
std::function<void(const std::string&)> g_capture_sink;
int g_original_stderr = -1;

void deliver(const std::string& line) {
  std::function<void(const std::string&)> sink;
  {
    std::lock_guard<std::mutex> lock(g_capture_mu);
    sink = g_capture_sink;
  }
  if (sink) sink(line);
}

void write_all(int fd, const char* p, size_t n) {
  while (n > 0) {
    const ssize_t w = write(fd, p, n);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) return;
    p += w;
    n -= size_t(w);
  }
}

}  // namespace

bool gpu_memory_paged() { return is_wsl(); }

bool open_url(const std::string& url) {
  if (env_exists(env::kSshConnection) || env_exists(env::kSshTty)) return false;  // the browser would be the server's
#if defined(__APPLE__)
  return spawn_detached({"open", url});
#else
  if (is_wsl()) return spawn_detached({"explorer.exe", url});  // Windows' default browser
  if (!env_exists(env::kDisplay) && !env_exists(env::kWaylandDisplay)) return false;
  return spawn_detached({"xdg-open", url});
#endif
}

Picked pick_folder(const std::string& title, const std::string& start, std::string* path, std::string* err) {
  if (env_exists(env::kSshConnection) || env_exists(env::kSshTty))
    return *err = "no desktop to show a folder dialog on: this is a session over SSH", Picked::kUnavailable;
  // The desktop's dialog programs, in turn: each prints the folder chosen, and ends with 1 when the person cancels.
  std::vector<std::vector<std::string>> programs;
#if defined(__APPLE__)
  std::string quoted;  // a string of AppleScript: \ and " escaped
  for (char c : title) quoted += (c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c);
  programs.push_back({"osascript", "-e", "POSIX path of (choose folder with prompt \"" + quoted + "\")"});
#else
  if (is_wsl()) return *err = "no folder dialog under WSL: give the folder's path", Picked::kUnavailable;
  if (!env_exists(env::kDisplay) && !env_exists(env::kWaylandDisplay))
    return *err = "no desktop to show a folder dialog on: no display", Picked::kUnavailable;
  const std::string from = start.empty() ? "" : (start.back() == '/' ? start : start + "/");
  programs.push_back({"zenity", "--file-selection", "--directory", "--title=" + title});
  if (!from.empty()) programs.back().push_back("--filename=" + from);
  programs.push_back({"kdialog", "--title", title, "--getexistingdirectory", from.empty() ? "." : from});
#endif
  for (const auto& program : programs) {
    std::string out;
    const int status = run_for_output(program, &out);
    if (status == 127) continue;  // not on this machine: the next one
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    if (status == 0 && !out.empty()) return *path = out, Picked::kFolder;
    if (status == 1 || (status == 0 && out.empty())) return Picked::kCancelled;
    return *err = program[0] + " could not show a folder dialog", Picked::kUnavailable;
  }
  return *err = "no folder dialog program on this machine (zenity, kdialog)", Picked::kUnavailable;
}

bool capture_stderr(std::function<void(const std::string& line)> sink) {
  std::lock_guard<std::mutex> lock(g_capture_mu);
  if (g_original_stderr >= 0) {
    g_capture_sink = std::move(sink);
    return true;
  }
  int p[2];
  if (pipe(p) != 0) return false;
  std::fflush(stderr);
  const int saved = dup(STDERR_FILENO);
  if (saved < 0 || dup2(p[1], STDERR_FILENO) < 0) {
    close(p[0]);
    close(p[1]);
    if (saved >= 0) close(saved);
    return false;
  }
  close(p[1]);  // standard error is now the pipe's only writer
  fcntl(saved, F_SETFD, FD_CLOEXEC);
  fcntl(p[0], F_SETFD, FD_CLOEXEC);
  g_original_stderr = saved;
  g_capture_sink = std::move(sink);
  std::thread([fd = p[0]] {
    std::string line;
    char buf[4096];
    for (;;) {
      const ssize_t n = read(fd, buf, sizeof(buf));
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) break;
      for (ssize_t i = 0; i < n; ++i) {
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
  int fd = STDERR_FILENO;
  {
    std::lock_guard<std::mutex> lock(g_capture_mu);
    if (g_original_stderr >= 0) fd = g_original_stderr;
  }
  write_all(fd, text.data(), text.size());
}

// A terminal of the desktop's own, with an environment set for it, differs on each: not yet.
bool shell_window_supported() { return false; }
bool open_shell_window(const std::string&, const std::string&, const std::vector<std::pair<std::string, std::string>>&,
                       std::string* err) {
  return *err = "opening a terminal window is supported on Windows only", false;
}

}  // namespace flyx::os
