// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Everything that differs between operating systems lives behind this header.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace flyx::os {

// One DirectFile::begin_read in flight.  Destroyed before its end_read, it waits for the read (whose buffer must
// still be there).
class DirectRead {
 public:
  DirectRead();
  ~DirectRead();
  DirectRead(const DirectRead&) = delete;
  DirectRead& operator=(const DirectRead&) = delete;
  bool pending() const;  // begun and not yet ended

 private:
  friend class DirectFile;
  struct State;
  std::unique_ptr<State> s_;
};

// Read-only unbuffered direct file reader bypassing the OS page cache
// (O_DIRECT on Linux, F_NOCACHE on macOS, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED on Windows).
// Falls back to buffered positioned reads only when the filesystem rejects unbuffered I/O, or when opened kCached.
class DirectFile {
 public:
  static constexpr size_t kDefaultAlignment = 4096;
  // kCached: the same positioned (on Windows overlapped) reads through the OS file cache, as the fallback's.
  enum Mode { kUnbuffered, kCached };
  struct PageRead {
    uint64_t offset = 0;  // aligned to alignment()
    void* dst = nullptr;  // aligned to alignment()
    size_t bytes = 0;     // multiple of alignment()
  };

  DirectFile() = default;
  ~DirectFile();
  DirectFile(const DirectFile&) = delete;
  DirectFile& operator=(const DirectFile&) = delete;

  bool open(const std::string& path, std::string* err = nullptr, Mode mode = kUnbuffered);
  void close();
  bool is_open() const;
  bool is_direct() const { return direct_; }
  uint64_t size() const { return size_; }
  size_t alignment() const { return alignment_; }
  const std::string& path() const { return path_; }

  // Reads page/sector-aligned pages into an aligned buffer. Tail reads where
  // aligned_offset + aligned_bytes exceeds size() succeed with the valid bytes
  // [0, min(aligned_bytes, size_ - aligned_offset)) and zero-filled trailing bytes.
  bool read_pages(uint64_t aligned_offset, void* aligned_buf, size_t aligned_bytes,
                  size_t* bytes_read = nullptr, std::string* err = nullptr) const;

  // Reads a batch of aligned pages as read_pages reads each.  On Windows up to 256 overlapped reads stay in flight
  // through an I/O completion port of the call's own (a reopened handle of this file, so that concurrent batches
  // never take each other's completions), each finished read replaced by the next at once; elsewhere positioned
  // O_DIRECT reads one after another.  Every read is finished or cancelled and drained before it returns.
  bool read_pages_batch(const PageRead* reqs, size_t count, std::string* err = nullptr) const;
  // Whether read_pages_batch keeps several reads in flight at once (Windows), rather than reading one after another.
  static bool batch_reads_in_flight();

  // read_pages in two halves, so that the caller works while the pages are read: begin_read starts the read and
  // end_read waits for it and reports it as read_pages would (a tail past the end of the file zero-filled).  false
  // from begin_read: refused, nothing in flight (no end_read).  On Windows it is an overlapped read, and several begun
  // on one or more files are in flight at once; elsewhere begin_read reads the pages itself (false where that read
  // fails) and end_read only reports.  The buffer must stay until end_read.
  bool begin_read(uint64_t aligned_offset, void* aligned_buf, size_t aligned_bytes, DirectRead* r,
                  std::string* err = nullptr) const;
  bool end_read(DirectRead* r, std::string* err = nullptr) const;

  // Reads an arbitrary [offset, offset + bytes) byte range without polluting the OS page cache.
  // Uses zero-copy direct I/O when offset, dst, and bytes are aligned; otherwise stages through
  // a thread-local aligned bounce buffer.
  bool read_at(uint64_t offset, void* dst, size_t bytes, std::string* err = nullptr) const;
  // Whether this is the file another open handle reads (a HANDLE on Windows, a descriptor elsewhere): the same volume
  // and file id.  A file reopened by its path may be another one renamed into its place since.
  bool same_file(intptr_t other) const;

  static void* alloc_aligned(size_t bytes, size_t alignment = kDefaultAlignment);
  static void free_aligned(void* ptr);

 private:
  bool validate_page_read(uint64_t aligned_offset, void* aligned_buf, size_t aligned_bytes, std::string* err) const;

  std::string path_;
  uint64_t size_ = 0;
  size_t alignment_ = kDefaultAlignment;
  bool direct_ = false;
#ifdef _WIN32
  intptr_t handle_ = -1;
  // read_pages_batch's idle ports: handle_ reopened (ReOpenFile) and bound to an I/O completion port of its own, one
  // per batch in flight.  handle_ itself is never bound to a port: read_pages and begin_read wait on events.
  struct BatchPort;
  mutable std::mutex batch_mu_;
  mutable std::vector<std::shared_ptr<BatchPort>> batch_ports_;
#else
  int fd_ = -1;
#endif
};

// Read-only memory map of a whole file.
class MappedFile {
 public:
  MappedFile() = default;
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  bool open(const std::string& path, std::string* err);
  const uint8_t* data() const { return data_; }
  size_t size() const { return size_; }
  const std::string& path() const { return path_; }  // as open() was given it
  // Asks the system to read bytes offset .. offset + len - 1 from disk now, in large reads, rather than a page at a
  // time when they are first touched.  It may return before they are read (Linux) or after (Windows).
  void read_ahead(size_t offset, size_t len) const;
  bool read_at(uint64_t offset, void* dst, size_t bytes) const;
  // Positioned reads via a DirectFile opened by its path on first use, for tensors read on demand rather than through
  // the mapping: unbuffered on POSIX; on Windows through the file cache (kCached), because NTFS serializes unbuffered
  // reads of a file that has a mapping (a section), one read at a time whatever the number in flight.  Measured on an
  // NVMe drive: 65,536 random 4 KiB reads of an 11.5 GB file from 512 threads took 4.7 s with the file mapped and 0.1 s
  // without; cached, 0.24 s with it mapped.  Falls back to buffered read_at where that open fails or finds another file
  // at the path than the one mapped.
  bool read_direct(uint64_t offset, void* dst, size_t bytes) const;
  bool read_direct_batch(const DirectFile::PageRead* reqs, size_t count) const;
  bool direct_active() const;
  // This file opened again by its path for unbuffered reads (DirectFile::kUnbuffered), or null where that open fails,
  // finds another file at the path than the one mapped, or reads through the file cache after all (the file system
  // refused unbuffered reads).
  std::unique_ptr<DirectFile> open_unbuffered() const;
  // Reads the page holding `offset` through the file cache, as an ordinary read would, and returns the milliseconds
  // that took (-1: the read failed).  The page is in the cache afterwards.  A page already there takes a copy's time,
  // one that is not a read from the disk: a caller compares the two (os has no query of the file cache on Windows).
  double cached_page_read_ms(uint64_t offset) const;

 private:
  const DirectFile* ensure_direct() const;
#ifdef _WIN32
  bool read_mapped_batch(const DirectFile::PageRead* reqs, size_t count) const;
#endif

  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  std::string path_;
  mutable std::once_flag direct_once_;
  mutable std::unique_ptr<DirectFile> direct_;
#ifdef _WIN32
  intptr_t handle_ = -1;
#else
  int fd_ = -1;
#endif
};

// A file read and written at offsets by several threads at once (core/hub: each connection of a download writes the
// ranges it fetched).
class RandomAccessFile {
 public:
  RandomAccessFile() = default;
  ~RandomAccessFile();
  RandomAccessFile(const RandomAccessFile&) = delete;
  RandomAccessFile& operator=(const RandomAccessFile&) = delete;
  enum Mode { kReadWrite, kReadExisting };
  // kReadWrite creates or resizes the file. kReadExisting requires an existing file of exactly this size.
  bool open(const std::string& path, uint64_t size, std::string* err, Mode mode = kReadWrite);
  bool write_at(uint64_t offset, const void* data, size_t n, std::string* err) const;
  bool read_at(uint64_t offset, void* data, size_t n, std::string* err) const;
  void close();

 private:
  intptr_t handle_ = -1;
  std::string path_;
};

// The disk space a file takes: on Windows GetCompressedFileSizeW's (its length for an ordinary file, whose clusters
// NTFS allocates as it grows; less for a compressed or sparse one), elsewhere its allocated blocks (a file ftruncate
// made longer holds only what was written).  0 where it cannot be read.
uint64_t disk_bytes(const std::string& path);

// An exclusive lock on a named file, released when this object is destroyed or the process exits.
// The file stays in place so every waiter opens the same file. try_lock never waits.
class FileLock {
 public:
  explicit FileLock(const std::string& path) : path_(path) {}
  ~FileLock();
  FileLock(const FileLock&) = delete;
  FileLock& operator=(const FileLock&) = delete;
  enum class Result { kLocked, kBusy, kError };
  Result try_lock(std::string* err);

 private:
  std::string path_;
  intptr_t handle_ = -1;
};

// A loadable library's file name is "lib" + its name + this (the build gives every library the prefix).
#if defined(_WIN32)
inline constexpr const char* kDynLibSuffix = ".dll";
#else
inline constexpr const char* kDynLibSuffix = ".so";
#endif

class DynLib {
 public:
  DynLib() = default;
  ~DynLib();
  DynLib(const DynLib&) = delete;
  DynLib& operator=(const DynLib&) = delete;
  bool open(const std::string& path, std::string* err);
  void* symbol(const char* name) const;

 private:
  void* handle_ = nullptr;
};

// The command line as UTF-8: argv itself, except on Windows, where main() is handed the ANSI code page's bytes.
std::vector<std::string> utf8_arguments(int argc, char** argv);
// stdout and stderr write the bytes they are given (no "\n" -> "\r\n" on Windows), a console shows them as UTF-8.
void raw_utf8_stdio();

std::string executable_dir();
std::string getenv_str(const char* name, const std::string& fallback = "");
bool env_exists(const char* name);
double now_ms();
// Test hook: overrides now_ms() so timing-sensitive unit tests do not depend on wall-clock scheduling jitter.
// Returns the previous override; pass nullptr to restore the real monotonic clock.
using NowMsFn = double (*)();
NowMsFn set_now_ms_for_test(NowMsFn fn);

struct ScopedNowMsForTest {
  NowMsFn prev;
  explicit ScopedNowMsForTest(NowMsFn fn) : prev(set_now_ms_for_test(fn)) {}
  ~ScopedNowMsForTest() { set_now_ms_for_test(prev); }
  ScopedNowMsForTest(const ScopedNowMsForTest&) = delete;
  ScopedNowMsForTest& operator=(const ScopedNowMsForTest&) = delete;
};
double unix_seconds();  // wall clock

// This process: CPU time used (user + system) and resident memory.
struct ProcessUsage {
  double cpu_seconds = 0;
  uint64_t rss_bytes = 0;
};
ProcessUsage process_usage();
// The machine: physical memory and what is available (bytes; 0 = unknown), logical CPUs.
struct SystemMemory {
  uint64_t total = 0, available = 0;
};
SystemMemory system_memory();

// Detailed host memory snapshot: machine figures, process resident parts, OS reserve watermark, and (on Linux)
// the memory cgroup's counters so callers can measure host growth and detect cgroup-charged pinned memory.
struct HostMemory {
  uint64_t total = 0, available = 0;            // effective total / available (clamped by cgroup if tighter)
  uint64_t host_total = 0, host_available = 0;  // machine physical RAM before cgroup clamp
  // Linux /proc/meminfo max(CmaTotal, CmaFree): unmovable pinned allocations cannot claim MIGRATE_CMA pages even when
  // clean file cache currently occupies CMA (counted in MemAvailable) or Linux 7.0 reports dynamic hugetlb CMA in
  // CmaFree with CmaTotal=0.
  uint64_t cma_free = 0;
  uint64_t min_free = 0;                        // OS reserve watermark (Linux /proc/sys/vm/min_free_kbytes; 0 unknown)
  // Linux kswapd watermark hysteresis band: sum_zones(high - low) * page_size from /proc/zoneinfo (fallback from
  // min_free / watermark_scale_factor when /proc/zoneinfo is unreadable; 0 elsewhere).
  uint64_t watermark_headroom = 0;
  uint64_t process_rss = 0;                     // process resident set (Linux VmRSS / Windows WorkingSetSize)
  uint64_t process_anon = 0;                    // process private resident bytes (Linux RssAnon / Windows PrivateWorkingSetSize)
  uint64_t process_file = 0;                    // process file-backed resident bytes (Linux RssFile / Windows shared file WS)
  uint64_t process_shmem = 0;                   // process shared resident bytes (Linux RssShmem / Windows SharedCommitUsage)
  bool cgroup_v2 = false;                       // true when a Linux cgroup v2 hierarchy was read
  uint64_t cgroup_limit = UINT64_MAX;           // tightest cgroup limit (UINT64_MAX when unlimited)
  uint64_t cgroup_available = UINT64_MAX;       // least cgroup headroom (UINT64_MAX when unlimited)
  uint64_t cgroup_non_file_available = UINT64_MAX;  // v2: least per-level (limit - max(held, anon + shmem + unreclaimable kernel))
  uint64_t cgroup_pinnable_available = UINT64_MAX;  // v2: least per-level headroom for cuMemCreate(HOST) (reuses kernel_reclaimable)
  uint64_t cgroup_current = 0;                  // cgroup memory.current (of tightest-headroom level)
  uint64_t cgroup_anon = 0;                     // cgroup memory.stat: anon
  uint64_t cgroup_shmem = 0;                    // cgroup memory.stat: shmem
  uint64_t cgroup_kernel = 0;                   // cgroup memory.stat: kernel
  uint64_t cgroup_slab_reclaimable = 0;         // cgroup memory.stat: slab_reclaimable
  uint64_t cgroup_kernel_reclaimable = 0;       // idle driver-pooled kernel pages reusable by cuMemCreate(HOST)
  uint64_t cgroup_file_mapped = 0;              // cgroup memory.stat: file_mapped
  uint64_t cgroup_active_file = 0;              // cgroup memory.stat: active_file
  uint64_t cgroup_inactive_file = 0;            // cgroup memory.stat: inactive_file
  uint64_t cgroup_swap_limit = UINT64_MAX;      // cgroup memory.swap.max (0 when swap disabled; UINT64_MAX unlimited)

  bool cgroup_limited() const { return cgroup_limit != UINT64_MAX; }
  uint64_t cgroup_held() const {
    const uint64_t file =
        cgroup_active_file > UINT64_MAX - cgroup_inactive_file ? UINT64_MAX : cgroup_active_file + cgroup_inactive_file;
    const uint64_t reclaimable =
        file > UINT64_MAX - cgroup_slab_reclaimable ? UINT64_MAX : file + cgroup_slab_reclaimable;
    return cgroup_current - std::min(cgroup_current, reclaimable);
  }
};
HostMemory host_memory();

// Test hook: overrides host_memory() (and therefore system_memory()) so unit tests do not depend on the host
// machine's physical RAM, CMA, cgroup limits, or /proc/zoneinfo. Returns the previous override; pass an empty
// function to restore real OS queries.
std::function<HostMemory()> set_host_memory_for_test(std::function<HostMemory()> fn);

struct ScopedHostMemoryForTest {
  std::function<HostMemory()> prev;
  explicit ScopedHostMemoryForTest(std::function<HostMemory()> fn) : prev(set_host_memory_for_test(std::move(fn))) {}
  ~ScopedHostMemoryForTest() { set_host_memory_for_test(std::move(prev)); }
  ScopedHostMemoryForTest(const ScopedHostMemoryForTest&) = delete;
  ScopedHostMemoryForTest& operator=(const ScopedHostMemoryForTest&) = delete;
};

// The seconds the machine's processors have been busy since it started, all of them added up (a second of 16 busy
// processors is 16): two readings give its load between them.  0 where the system does not say.
double system_cpu_seconds();
// The bytes the machine's disks have read and written since it started, all of them added up: two readings give their
// traffic between them.  Windows: each physical drive's counters (\\.\PhysicalDriveN, the partition manager's); Linux:
// /proc/diskstats' whole disks (parse_diskstats, core/os/disk_bytes.h).  Not known elsewhere.
struct DiskBytes {
  uint64_t read = 0, written = 0;
  bool known = false;
};
DiskBytes system_disk_bytes();
// Whether the GPU's memory is Windows' to page out of the backend's sight (its video memory manager under WSL2): an
// allocation past what it lets a process keep is moved to host memory and read over the bus, never refused, and the
// driver there tells neither Windows' free memory nor a process's share.  Natively Windows pages it too, but the CUDA
// backend reads NVML's free memory there and refuses an allocation that would leave less than Windows keeps free for
// one of its size (backends/cuda: device_room), so the budget keeps its usual reserve.
bool gpu_memory_paged();
// Whether a load reads the part of a model file the file cache cannot keep with unbuffered reads (DirectFile) rather
// than through the file's mapping (docs/server.md, FLYX_LOAD_READS, has the measurements).  Windows: yes, because page
// faults through a view read a cold file slower, at far more CPU, and leave its pages holding RAM.  Linux: yes, because
// the mapping's pages stay in the file cache, charged to the process's memory cgroup, so a container whose limit the
// file passes sits at that limit from the load on and every allocation then reclaims the cache itself.  Elsewhere no:
// it has not been measured there.
bool load_reads_unbuffered();
int cpu_count();
int process_id();
// Whether a process of this id runs (one of another user's too).
bool process_running(int pid);
bool stdout_is_terminal();
bool stdin_is_terminal();
bool stderr_is_terminal();
// True on Windows when this process is the sole process attached to its console (e.g. double-clicked in Explorer).
bool owns_console();
void sleep_ms(int ms);
// A sleep of about `us` microseconds.  On Windows a high-resolution waitable timer (Windows 10 1803+): ~0.5 ms at
// least, where Sleep and std::this_thread::sleep_for end on the OS scheduler's tick, 1 to 16 ms.
void sleep_us(int64_t us);

// Opens url in the desktop's web browser and does not wait for it: false where there is no desktop to show it on (a
// session over SSH, a Linux console without a display) or the opener did not start.  WSL opens it in Windows.
bool open_url(const std::string& url);

// Locates an executable `name` (appending ".exe" on Windows when absent): checks `sibling_dir` (executable_dir() for
// find_executable) first, then absolute entries of `path_env` (PATH for find_executable), skipping empty and relative
// entries.  Verifies a regular file (and execute permission on POSIX).  Returns the resolved path, or "".
std::string find_executable_in(const std::string& name, const std::string& sibling_dir, const std::string& path_env);
std::string find_executable(const std::string& name);

// True when a local desktop can host a native GUI window (false over SSH, under a non-interactive Windows service, or
// on Linux/WSL without DISPLAY or WAYLAND_DISPLAY).
bool has_desktop_session();

// Spawns `exe_path` detached with argv = {exe_path, args...}, inheriting the current environment with `env_overrides`
// applied and `env_unset` removed.  Detached from the parent console/process group with standard handles disconnected
// or redirected to /dev/null so child output cannot corrupt a terminal dashboard or captured stderr pipe.
bool spawn_gui_detached(const std::string& exe_path, const std::vector<std::string>& args,
                        const std::vector<std::pair<std::string, std::string>>& env_overrides,
                        const std::vector<std::string>& env_unset, std::string* err = nullptr);

// Asks the person at this machine for a folder with the desktop's own dialog, and waits for the answer.  `title` heads
// the dialog; it opens at `start` ("" for where the desktop puts it).  kFolder: *path is the one chosen.  kUnavailable:
// no dialog could be shown (a session over SSH, no display, no dialog program), *err says why.
enum class Picked { kFolder, kCancelled, kUnavailable };
Picked pick_folder(const std::string& title, const std::string& start, std::string* path, std::string* err);

// Opens a window of Windows PowerShell on this machine's desktop, in folder `dir`, running `command` and staying open
// after it.  The window's environment is the user's own, as a terminal they open gets it (not this process's, which
// whatever started flyx changed), with `env` set on top: a secret given there stays off every command line.  Does not wait.  false (*err) where there is no desktop (a session over SSH, a service) or the window
// did not start.  Windows only for now: shell_window_supported() says whether this system has one.
bool shell_window_supported();
bool open_shell_window(const std::string& dir, const std::string& command,
                       const std::vector<std::pair<std::string, std::string>>& env, std::string* err);

// From the first call on, what this process and the libraries it loads after write to standard error goes to `sink`,
// a line at a time, from a thread of its own (a full-screen view draws on the terminal meanwhile: flyx serve's
// dashboard); a later call replaces the sink.  false: the descriptors could not be redirected (nothing changed).
bool capture_stderr(std::function<void(const std::string& line)> sink);
// Writes to standard error as it was before capture_stderr (to standard error itself without a capture).
void write_original_stderr(const std::string& text);

// The terminal on stdin / stdout for a full-screen view (flyx monitor):
// keys read one at a time without echo, its size. The mode is restored when
// the object goes.
class Terminal {
 public:
  Terminal();
  ~Terminal();
  Terminal(const Terminal&) = delete;
  Terminal& operator=(const Terminal&) = delete;
  bool raw();                         // false when stdin is not a terminal
  void size(int* cols, int* rows) const;
  int key(int timeout_ms);            // a key (byte), or -1 when none came in time

 private:
  struct Saved;
  std::unique_ptr<Saved> saved_;
};

}  // namespace flyx::os
