// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

#include "core/interfaces/options.h"
#include "flyx/backend_abi.h"

namespace flyx::backends {

struct PackedRowsOptions {
  // Heuristic worker count: 4 concurrent 4 KiB unbuffered readers saturate typical NVMe random-read
  // latency hiding without oversubscribing small host CPUs (0 runs page reads inline on caller thread).
  // Where the table reads pages in batches (flyx_tensor_view::read_batch), each reader keeps up to
  // PackedRows::kBatchPages of them in flight at once.
  size_t io_threads = 4;
  // Page reads a batch may have in flight at once, the pool growing to the readers that takes (one a page, or one a
  // kBatchPages of them with read_batch), so that a miss costs one read's latency, not one per io_threads of them;
  // 0: io_threads readers (with read_batch io_threads x kBatchPages pages, a batch still waking one reader per
  // kBatchPages of its pages).  PackedRows::max_readers_for gives the pool it takes.
  size_t io_depth = 0;
  // Opt-in only (default off so idle servers never defeat NVMe APST sleep or poll network storage).
  bool keepalive = false;
  // Heuristic idle interval matching common NVMe APST power-state transitions when keepalive is enabled.
  uint32_t keepalive_interval_ms = 200;
};

// One immutable table per instance. All tiers return original packed rows in caller order.
// The disk tier coalesces misses into 4 KiB aligned page reads over a dedicated worker pool (each reader one page at a
// time through read_at, or up to kBatchPages through read_batch), caches hot rows in an 8-way set-associative CLOCK
// cache where it has hot bytes (none at 0), and supports async issue()/collect() and the compact
// plan_compact()/issue_unique().
class PackedRows {
 public:
  // Heuristic 8-way associativity: cuts n-gram hash conflicts vs direct-mapped caches while keeping
  // per-set linear tag scans and CLOCK sweeps within a single cache line.
  static constexpr int kWays = 8;
  static constexpr size_t kPageSize = 4096;
  // Pages one reader keeps in flight through read_batch: the depth of DirectFile::read_pages_batch's window on
  // Windows (its IOCP keeps 256 reads in flight), so that one reader fills an NVMe queue.
  static constexpr size_t kBatchPages = 256;
  // The most bytes one read_batch request covers where its pages are adjacent in the file.
  static constexpr size_t kMaxRunBytes = 64 * 1024;

  // A batch of row ids reduced to the table rows it reads once each: slot i of the batch is unique_ids[local_ids[i]].
  struct CompactPlan {
    std::vector<int32_t> unique_ids;  // U unique table row IDs in ascending order
    std::vector<int32_t> local_ids;   // n entries mapping slot i -> index in [0..U-1]
    size_t stride = 0;
    size_t unique_bytes() const { return unique_ids.size() * stride; }
  };
  using Options = PackedRowsOptions;

  // The readers a disk store's pool may grow to: none at io_threads 0; through read_batch one per kBatchPages of
  // io_depth's pages, at most io_threads (io_depth 0: io_threads, so a long prompt's batch is read by them all at once
  // while a decode round of at most kBatchPages pages wakes one); else one a page, io_depth of them, io_threads at
  // least.  bind.cpp counts the pool's pages at load from it (pool_pages_for).
  static size_t max_readers_for(bool has_read_batch, const Options& opts) {
    if (opts.io_threads == 0) return 0;
    if (!has_read_batch) return std::max(opts.io_depth, opts.io_threads);
    if (opts.io_depth == 0) return opts.io_threads;
    return std::clamp<size_t>((opts.io_depth + kBatchPages - 1) / kBatchPages, 1, opts.io_threads);
  }
  // The page buffers that pool may come to hold: worker_pool_pages() of a disk store given these options.
  static size_t pool_pages_for(bool has_read_batch, const Options& opts) {
    return max_readers_for(has_read_batch, opts) * (has_read_batch ? kBatchPages : 1);
  }

  struct Stats {
    uint64_t hits = 0;             // row cache hits
    uint64_t misses = 0;           // unique row cache misses fetched from storage
    uint64_t pages_read = 0;       // unique 4 KiB pages read from storage
    uint64_t batches = 0;          // issue() calls
    uint64_t keepalive_reads = 0;  // idle keep-alive 4 KiB reads issued
    uint64_t read_ns = 0;          // time the page reads took, summed over pages
    uint64_t wait_ns = 0;          // time collect() waited for page reads, summed
    uint64_t waits = 0;            // collect() calls that waited
    uint64_t readers = 0;          // reader threads
    uint64_t wakeups = 0;          // times a reader woke to look for pages
    uint64_t in_flight_most = 0;   // most page reads in flight at once
  };

 private:
  struct AlignedSlab {
    uint8_t* ptr = nullptr;
    size_t bytes = 0;

    AlignedSlab() = default;
    ~AlignedSlab() { reset(); }
    AlignedSlab(const AlignedSlab&) = delete;
    AlignedSlab& operator=(const AlignedSlab&) = delete;
    AlignedSlab(AlignedSlab&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
      o.ptr = nullptr;
      o.bytes = 0;
    }
    AlignedSlab& operator=(AlignedSlab&& o) noexcept {
      if (this != &o) {
        reset();
        ptr = o.ptr;
        bytes = o.bytes;
        o.ptr = nullptr;
        o.bytes = 0;
      }
      return *this;
    }

    bool allocate(size_t n, size_t alignment = kPageSize) {
      reset();
      if (n == 0) return true;
      const size_t align = std::max(alignment, sizeof(void*));
#ifdef _WIN32
      ptr = static_cast<uint8_t*>(_aligned_malloc(n, align));
#else
      void* raw = nullptr;
      if (posix_memalign(&raw, align, n) == 0) ptr = static_cast<uint8_t*>(raw);
#endif
      if (!ptr) return false;
      bytes = n;
      return true;
    }

    void reset() {
      if (!ptr) return;
#ifdef _WIN32
      _aligned_free(ptr);
#else
      std::free(ptr);
#endif
      ptr = nullptr;
      bytes = 0;
    }

    uint8_t* data() const { return ptr; }
  };

  struct MissRow {
    int32_t id = -1;
    size_t first_slot = 0;
    std::vector<size_t> dup_slots;
  };

  struct PageSlice {
    uint64_t page_index = 0;
    size_t miss_index = 0;
    size_t src_off = 0;
    size_t dst_off = 0;
    size_t len = 0;
  };

  struct PageTask {
    uint64_t page_index = 0;
    size_t slice_begin = 0;
    size_t slice_end = 0;
  };

  struct BatchState {
    uint8_t* dst = nullptr;
    std::vector<MissRow> rows;
    std::unique_ptr<std::atomic<size_t>[]> remaining;
    std::vector<PageSlice> slices;
    std::vector<PageTask> pages;
    size_t chunk = 1;  // pages a reader takes at once
    // Whether the rows read go to the row cache: not where the batch misses more rows than the cache holds (a long
    // prompt's), which would sweep the rows decode rounds keep hitting out of it for rows read once.
    bool cache_insert = true;
    std::atomic<size_t> next_page{0};
    std::atomic<size_t> done_pages{0};
    std::atomic<bool> failed{false};
    std::mutex mu;
    std::condition_variable cv;
    std::string error;

    void wait() {
      if (done_pages.load(std::memory_order_acquire) >= pages.size()) return;
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return done_pages.load(std::memory_order_acquire) >= pages.size(); });
    }
  };

 public:
  class AsyncBatch {
   public:
    AsyncBatch() = default;
    ~AsyncBatch() {
      if (state_) state_->wait();
    }
    AsyncBatch(const AsyncBatch&) = delete;
    AsyncBatch& operator=(const AsyncBatch&) = delete;
    AsyncBatch(AsyncBatch&& o) noexcept : state_(std::move(o.state_)) {}
    AsyncBatch& operator=(AsyncBatch&& o) noexcept {
      if (this != &o) {
        if (state_) state_->wait();
        state_ = std::move(o.state_);
      }
      return *this;
    }
    bool pending() const { return state_ != nullptr; }

   private:
    friend class PackedRows;
    explicit AsyncBatch(std::shared_ptr<BatchState> state) : state_(std::move(state)) {}
    std::shared_ptr<BatchState> state_;
  };

  PackedRows(const flyx_tensor_view& table, int placement, uint64_t hot_bytes, uint64_t host_room,
             Options opts = {})
      : table_(table) {
    if (table.ndim != 2 || table.shape[0] <= 0 || table.shape[1] <= 0 || !table.nbytes ||
        table.nbytes % table.shape[0] || table.nbytes > SIZE_MAX)
      throw std::runtime_error("PLE: invalid packed table");
    stride_ = size_t(table.nbytes / table.shape[0]);
    if (placement == FLYX_PLE_AUTO)
      placement = interfaces::host_ple_placement(table.nbytes, table.read_at != nullptr, host_room, hot_bytes);
    if (placement == FLYX_PLE_GPU || placement == FLYX_PLE_HOST) {
      if (!table.data) throw std::runtime_error("PLE: resident table has no source");
      const auto* src = static_cast<const uint8_t*>(table.data);
      resident_.assign(src, src + table.nbytes);
      return;
    }
    if (placement != FLYX_PLE_DISK) throw std::runtime_error("PLE: invalid placement");
    if (!table.read_at || !table.file || table.file_offset > UINT64_MAX - table.nbytes)
      throw std::runtime_error("PLE: disk placement requires a positioned file reader");
    table_end_ = table.file_offset + table.nbytes;
    if (hot_bytes > 0) {  // a row cache of at most hot_bytes; none at 0 (every row read from the file)
      const uint64_t bytes = sizeof(Set) + kWays * stride_;
      sets_ = size_t(std::min<uint64_t>(hot_bytes / bytes, (uint64_t(table.shape[0]) + kWays - 1) / kWays));
      if (sets_) {
        cache_ = std::make_unique<Set[]>(sets_);
        payload_.resize(sets_ * kWays * stride_);
      }
    }
    try {
      io_threads_ = opts.io_threads;
      chunk_pages_ = table.read_batch ? kBatchPages : 1;
      max_readers_ = max_readers_for(table.read_batch != nullptr, opts);
      if (max_readers_ > 0) {
        std::lock_guard<std::mutex> lk(queue_mu_);
        grow_readers(std::min(io_threads_, max_readers_));
      }
      last_io_ns_.store(steady_now_ns(), std::memory_order_relaxed);
      if (opts.keepalive) set_keepalive(true, opts.keepalive_interval_ms);
    } catch (...) {
      shutdown();
      throw;
    }
  }

  ~PackedRows() { shutdown(); }

  PackedRows(const PackedRows&) = delete;
  PackedRows& operator=(const PackedRows&) = delete;

  size_t stride() const { return stride_; }
  // The host memory the store holds or may come to hold: its copy or row cache, and the pages of every reader the
  // pool may grow to (chunk_pages_ each), counted whole at load rather than as batches grow it.
  size_t storage_bytes() const {
    return resident_.size() + payload_.size() + sets_ * sizeof(Set) + worker_pool_pages() * kPageSize;
  }
  // Page buffers the reader pool may come to hold: chunk_pages_ for each of its max_readers_.
  size_t worker_pool_pages() const { return max_readers_ * chunk_pages_; }
  // Pages one reader reads at once: kBatchPages through read_batch, else 1.
  size_t pages_per_reader() const { return chunk_pages_; }
  bool is_disk_backed() const { return resident_.empty(); }
  int cache_ways() const { return kWays; }
  size_t cache_sets() const { return sets_; }
  size_t cache_capacity_rows() const { return sets_ * kWays; }

  Stats stats() const {
    Stats s;
    s.hits = hits_.load(std::memory_order_relaxed);
    s.misses = misses_.load(std::memory_order_relaxed);
    s.pages_read = pages_read_.load(std::memory_order_relaxed);
    s.batches = batches_.load(std::memory_order_relaxed);
    s.keepalive_reads = keepalive_reads_.load(std::memory_order_relaxed);
    s.read_ns = read_ns_.load(std::memory_order_relaxed);
    s.wait_ns = wait_ns_.load(std::memory_order_relaxed);
    s.waits = waits_.load(std::memory_order_relaxed);
    s.readers = readers_.load(std::memory_order_relaxed);
    s.wakeups = wakeups_.load(std::memory_order_relaxed);
    s.in_flight_most = in_flight_most_.load(std::memory_order_relaxed);
    return s;
  }

  void reset_stats() {
    hits_.store(0, std::memory_order_relaxed);
    misses_.store(0, std::memory_order_relaxed);
    pages_read_.store(0, std::memory_order_relaxed);
    batches_.store(0, std::memory_order_relaxed);
    keepalive_reads_.store(0, std::memory_order_relaxed);
    read_ns_.store(0, std::memory_order_relaxed);
    wait_ns_.store(0, std::memory_order_relaxed);
    waits_.store(0, std::memory_order_relaxed);
    wakeups_.store(0, std::memory_order_relaxed);
    in_flight_most_.store(0, std::memory_order_relaxed);
  }

  // Starts or stops periodic 4 KiB aligned keep-alive reads during idle periods to prevent NVMe APST sleep.
  // Opt-in only; guaranteed instant clean teardown on disable or destruction.
  void set_keepalive(bool enabled, uint32_t interval_ms = 200) {
    if (!is_disk_backed()) return;
    std::lock_guard<std::mutex> ctrl(keepalive_ctrl_mu_);
    std::thread to_join;
    {
      std::lock_guard<std::mutex> lk(keepalive_mu_);
      if (!enabled) {
        if (!keepalive_active_) return;
        keepalive_active_ = false;
        keepalive_cv_.notify_all();
        to_join = std::move(keepalive_thread_);
      } else {
        const uint32_t clamped = std::max<uint32_t>(1, interval_ms);
        if (keepalive_active_ && keepalive_interval_ms_ == clamped) return;
        if (keepalive_active_) {
          keepalive_active_ = false;
          keepalive_cv_.notify_all();
          to_join = std::move(keepalive_thread_);
        }
        keepalive_interval_ms_ = clamped;
      }
    }
    if (to_join.joinable()) to_join.join();
    if (!enabled) return;

    std::lock_guard<std::mutex> lk(keepalive_mu_);
    keepalive_active_ = true;
    try {
      keepalive_thread_ = std::thread([this] { keepalive_loop(); });
    } catch (...) {
      keepalive_active_ = false;
      throw;
    }
  }

  // Submits a batch of row lookups asynchronously. `rows` is consumed synchronously before return;
  // `dst` must remain valid until collect() completes.
  AsyncBatch issue(const int32_t* rows, size_t n, uint8_t* dst) { return issue_rows(rows, n, dst); }

  // The batch's rows once each (ascending) and where each slot finds its row among them.  Throws for an id outside
  // the table.
  CompactPlan plan_compact(const int32_t* ids, size_t n) const {
    CompactPlan plan;
    plan.stride = stride_;
    if (n == 0) return plan;
    for (size_t i = 0; i < n; ++i)
      if (ids[i] < 0 || ids[i] >= table_.shape[0]) throw std::runtime_error("PLE: row outside table");
    plan.local_ids.resize(n);
    // One sort of (row, slot) pairs, then one pass: each new row joins unique_ids and every slot learns its index.
    const auto add = [&plan](int32_t id, size_t slot) {
      if (plan.unique_ids.empty() || plan.unique_ids.back() != id) plan.unique_ids.push_back(id);
      plan.local_ids[slot] = int32_t(plan.unique_ids.size() - 1);
    };
    if (n <= UINT32_MAX) {  // the row (non-negative) in the high half, the slot in the low half
      std::vector<uint64_t> keys(n);
      for (size_t i = 0; i < n; ++i) keys[i] = uint64_t(uint32_t(ids[i])) << 32 | uint64_t(i);
      std::sort(keys.begin(), keys.end());
      for (const uint64_t key : keys) add(int32_t(key >> 32), size_t(key & 0xFFFFFFFFu));
    } else {
      std::vector<std::pair<int32_t, size_t>> keys(n);
      for (size_t i = 0; i < n; ++i) keys[i] = {ids[i], i};
      std::sort(keys.begin(), keys.end());
      for (const auto& [id, slot] : keys) add(id, slot);
    }
    return plan;
  }

  // issue() of a compact plan's unique rows (`unique_dst`: n_unique * stride() bytes, row i at i * stride()): the
  // row cache's hits copied now, the misses' pages read as one batch, waited for by collect().  Rows given twice are
  // read once.
  AsyncBatch issue_unique(const int32_t* unique_ids, size_t n_unique, uint8_t* unique_dst) {
    const bool ascending = std::is_sorted(unique_ids, unique_ids + n_unique);
    return issue_rows(unique_ids, n_unique, unique_dst, ascending);
  }

 private:
  AsyncBatch issue_rows(const int32_t* rows, size_t n, uint8_t* dst, bool ascending = false) {
    batches_.fetch_add(1, std::memory_order_relaxed);
    if (n == 0) return {};

    if (!resident_.empty()) {
      for (size_t i = 0; i < n; ++i) {
        const int32_t id = rows[i];
        if (id < 0 || id >= table_.shape[0]) throw std::runtime_error("PLE: row outside table");
        std::memcpy(dst + i * stride_, resident_.data() + size_t(id) * stride_, stride_);
      }
      return {};
    }

    auto state = std::make_shared<BatchState>();
    state->dst = dst;
    if (sets_ == 0) state->rows.reserve(n);  // with no row cache every row is a miss

    // The rows in ascending order (slot_of(i): the slot of the i-th), each once: a hit copied to its slots now, a miss
    // kept with the slots it fills.
    uint64_t batch_hits = 0;
    const auto take_rows = [&](const auto& slot_of) {
      for (size_t i = 0; i < n;) {
        const int32_t id = rows[slot_of(i)];
        if (id < 0 || id >= table_.shape[0]) throw std::runtime_error("PLE: row outside table");
        const size_t first_slot = slot_of(i++);
        const size_t dup_begin = i;
        while (i < n && rows[slot_of(i)] == id) ++i;

        uint8_t* first_dst = dst + first_slot * stride_;
        if (lookup(id, first_dst)) {
          for (size_t k = dup_begin; k < i; ++k) std::memcpy(dst + slot_of(k) * stride_, first_dst, stride_);
          batch_hits += uint64_t(1 + (i - dup_begin));
        } else {
          MissRow mr;
          mr.id = id;
          mr.first_slot = first_slot;
          if (i > dup_begin) {
            mr.dup_slots.reserve(i - dup_begin);
            for (size_t k = dup_begin; k < i; ++k) mr.dup_slots.push_back(slot_of(k));
          }
          state->rows.push_back(std::move(mr));
        }
      }
    };
    if (ascending) {
      take_rows([](size_t i) { return i; });
    } else {
      std::vector<size_t> order(n);
      std::iota(order.begin(), order.end(), 0);
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rows[a] < rows[b]; });
      take_rows([&order](size_t i) { return order[i]; });
    }
    if (batch_hits) hits_.fetch_add(batch_hits, std::memory_order_relaxed);
    if (state->rows.empty()) return {};

    misses_.fetch_add(uint64_t(state->rows.size()), std::memory_order_relaxed);
    state->cache_insert = sets_ > 0 && state->rows.size() <= cache_capacity_rows();
    state->remaining = std::make_unique<std::atomic<size_t>[]>(state->rows.size());
    state->slices.reserve(state->rows.size() * 2);

    // The misses ascend by row, so their slices ascend by page (a row's last page is at most the next row's first);
    // the sort below runs only if that ever failed.
    bool slices_in_order = true;
    for (size_t m = 0; m < state->rows.size(); ++m) {
      const uint64_t byte_off = table_.file_offset + uint64_t(state->rows[m].id) * stride_;
      const uint64_t first_page = byte_off / kPageSize;
      const uint64_t last_page = (byte_off + stride_ - 1) / kPageSize;
      state->remaining[m].store(size_t(last_page - first_page + 1), std::memory_order_relaxed);
      if (!state->slices.empty() && state->slices.back().page_index > first_page) slices_in_order = false;
      for (uint64_t p = first_page; p <= last_page; ++p) {
        const uint64_t page_start = p * kPageSize;
        const uint64_t seg_start = std::max(byte_off, page_start);
        const uint64_t seg_end = std::min(byte_off + stride_, page_start + kPageSize);
        state->slices.push_back(PageSlice{p, m, size_t(seg_start - page_start), size_t(seg_start - byte_off),
                                          size_t(seg_end - seg_start)});
      }
    }

    if (!slices_in_order)
      std::sort(state->slices.begin(), state->slices.end(),
                [](const PageSlice& a, const PageSlice& b) { return a.page_index < b.page_index; });

    state->pages.reserve(state->slices.size());
    for (size_t s = 0; s < state->slices.size();) {
      const uint64_t p = state->slices[s].page_index;
      const size_t begin = s++;
      while (s < state->slices.size() && state->slices[s].page_index == p) ++s;
      state->pages.push_back(PageTask{p, begin, s});
    }

    // One reader woken per chunk of pages (one page, or kBatchPages through read_batch), not every idle reader: a pool
    // grown for a prompt's batches would otherwise wake whole for each decode round's few pages, on the cores the CPU
    // expert path runs on.  A reader still busy takes the queue's next chunk before it waits again, so a wake that
    // finds no reader waiting loses no page.  The pool grows before the batch is queued, and the batch is queued only
    // where a reader will take it: a reader that could not start leaves nothing queued against `dst` that the caller
    // holds no handle to wait for.  A batch read through read_batch splits evenly over the readers it wakes.
    const size_t n_pages = state->pages.size();
    size_t wake = 0;
    {
      std::lock_guard<std::mutex> lk(queue_mu_);
      const size_t want = (n_pages + chunk_pages_ - 1) / chunk_pages_;
      if (workers_.size() < max_readers_) grow_readers(std::min(max_readers_, want));
      if (!workers_.empty()) {
        wake = std::min(want, workers_.size());
        state->chunk = (n_pages + wake - 1) / wake;
        state->chunk = std::min(chunk_pages_, state->chunk);
        wake = std::min(wake, (n_pages + state->chunk - 1) / state->chunk);
        queue_.push_back(state);
      }
    }
    if (wake == 0) {  // no reader (io_threads 0, or none could start): the caller's thread reads the pages
      AlignedSlab local_pages;
      const size_t chunk = std::min(chunk_pages_, n_pages);
      if (!local_pages.allocate(chunk * kPageSize, kPageSize))
        throw std::runtime_error("PLE: failed to allocate aligned page buffer");
      for (size_t p = 0; p < n_pages; p += chunk)
        process_pages(*state, p, std::min(n_pages, p + chunk), local_pages.data());
      return AsyncBatch(std::move(state));
    }
    for (size_t i = 0; i < wake; ++i) queue_cv_.notify_one();
    return AsyncBatch(std::move(state));
  }

 public:
  // Test seam: the next `n` readers the pool starts fail to start, as one does where its page or its thread cannot be
  // had (tests/backends/common/packed_rows_test.cpp).
  static void fail_reader_starts_for_test(int n) { reader_start_failures().store(n, std::memory_order_relaxed); }

  // Waits for an in-flight AsyncBatch and propagates any storage I/O error.
  void collect(AsyncBatch& batch) {
    if (!batch.state_) return;
    auto state = std::move(batch.state_);
    if (state->done_pages.load(std::memory_order_acquire) < state->pages.size()) {
      const int64_t t0 = steady_now_ns();
      state->wait();
      wait_ns_.fetch_add(uint64_t(steady_now_ns() - t0), std::memory_order_relaxed);
      waits_.fetch_add(1, std::memory_order_relaxed);
    }
    if (state->failed.load(std::memory_order_acquire)) {
      std::lock_guard<std::mutex> lk(state->mu);
      throw std::runtime_error(state->error.empty() ? "PLE: failed to read packed rows" : state->error);
    }
  }

  void gather(const int32_t* rows, size_t n, uint8_t* dst) {
    AsyncBatch batch = issue(rows, n, dst);
    collect(batch);
  }

 private:
  struct Set {
    std::mutex lock;
    std::array<int32_t, kWays> id;
    std::array<bool, kWays> used{};
    unsigned hand = 0;
    Set() { id.fill(-1); }
  };

  static int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  // Pages [begin, end) of a batch into page_buf (end - begin pages): through read_batch in one call, adjacent pages as
  // one request of up to kMaxRunBytes, else a read_at each.  Their rows go to the batch's slots and the row cache.
  void process_pages(BatchState& batch, size_t begin, size_t end, uint8_t* page_buf) {
    const size_t n = end - begin;
    if (n && !batch.failed.load(std::memory_order_acquire)) {
      const uint64_t reading = reading_.fetch_add(n, std::memory_order_relaxed) + n;
      for (uint64_t most = in_flight_most_.load(std::memory_order_relaxed);
           reading > most && !in_flight_most_.compare_exchange_weak(most, reading, std::memory_order_relaxed);) {
      }
      const int64_t t0 = steady_now_ns();
      size_t failed_at = SIZE_MAX;  // the first page of a failed read
      if (table_.read_batch) {
        std::vector<flyx_page_read> reqs;
        std::vector<size_t> first_page;
        reqs.reserve(n);
        first_page.reserve(n);
        for (size_t k = 0; k < n; ++k) {
          const uint64_t off = batch.pages[begin + k].page_index * kPageSize;
          if (!reqs.empty() && reqs.back().offset + reqs.back().bytes == off && reqs.back().bytes < kMaxRunBytes) {
            reqs.back().bytes += kPageSize;  // adjacent in the file and in page_buf
            continue;
          }
          reqs.push_back(flyx_page_read{off, page_buf + k * kPageSize, kPageSize});
          first_page.push_back(k);
        }
        if (table_.read_batch(table_.file, reqs.data(), reqs.size()) != 0) failed_at = 0;
      } else {
        for (size_t k = 0; k < n && failed_at == SIZE_MAX; ++k) {
          const uint64_t page_off = batch.pages[begin + k].page_index * kPageSize;
          const size_t read_len =
              page_off < table_end_ ? size_t(std::min<uint64_t>(kPageSize, table_end_ - page_off)) : kPageSize;
          if (table_.read_at(table_.file, page_off, page_buf + k * kPageSize, read_len) != 0) failed_at = k;
        }
      }
      read_ns_.fetch_add(uint64_t(steady_now_ns() - t0) * n, std::memory_order_relaxed);
      reading_.fetch_sub(n, std::memory_order_relaxed);
      if (failed_at != SIZE_MAX) {
        std::lock_guard<std::mutex> lk(batch.mu);
        if (!batch.failed.exchange(true, std::memory_order_acq_rel)) {
          const PageTask& task = batch.pages[begin + failed_at];
          const int32_t first_row = batch.rows[batch.slices[task.slice_begin].miss_index].id;
          batch.error = "PLE: failed to read packed row " + std::to_string(first_row);
        }
      } else {
        pages_read_.fetch_add(n, std::memory_order_relaxed);
        last_io_ns_.store(steady_now_ns(), std::memory_order_relaxed);
        for (size_t k = 0; k < n; ++k) {
          const PageTask& task = batch.pages[begin + k];
          const uint8_t* page = page_buf + k * kPageSize;
          for (size_t s = task.slice_begin; s < task.slice_end; ++s) {
            const PageSlice& sl = batch.slices[s];
            const MissRow& mr = batch.rows[sl.miss_index];
            uint8_t* row_dst = batch.dst + mr.first_slot * stride_;
            std::memcpy(row_dst + sl.dst_off, page + sl.src_off, sl.len);
            if (batch.remaining[sl.miss_index].fetch_sub(1, std::memory_order_acq_rel) == 1) {
              for (size_t dup : mr.dup_slots) std::memcpy(batch.dst + dup * stride_, row_dst, stride_);
              if (batch.cache_insert) insert(mr.id, row_dst);
            }
          }
        }
      }
    }
    if (batch.done_pages.fetch_add(n, std::memory_order_acq_rel) + n == batch.pages.size()) {
      std::lock_guard<std::mutex> lk(batch.mu);
      batch.cv.notify_all();
    }
  }

  static std::atomic<int>& reader_start_failures() {
    static std::atomic<int> n{0};
    return n;
  }

  // Readers up to `n` (queue_mu_ held), each started with its own aligned pages (chunk_pages_ of them), so that every
  // reader in workers_ runs until shutdown.  Growth stops at the first reader that cannot start (no pages, no thread):
  // the batches go to the readers there are, or to the caller's thread where there are none.
  void grow_readers(size_t n) noexcept {
    while (workers_.size() < n) {
      if (reader_start_failures().load(std::memory_order_relaxed) > 0 &&
          reader_start_failures().fetch_sub(1, std::memory_order_relaxed) > 0)
        return;
      AlignedSlab page;
      if (!page.allocate(chunk_pages_ * kPageSize, kPageSize)) return;
      try {
        workers_.emplace_back([this, page = std::move(page)]() mutable { worker_loop(page.data()); });
      } catch (...) {
        return;
      }
      readers_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  void worker_loop(uint8_t* page_buf) {
    for (;;) {
      std::shared_ptr<BatchState> batch;
      size_t page_begin = 0, page_end = 0;
      {
        std::unique_lock<std::mutex> lk(queue_mu_);
        for (;;) {
          while (!queue_.empty()) {
            auto& front = queue_.front();
            const size_t idx = front->next_page.fetch_add(front->chunk, std::memory_order_relaxed);
            if (idx < front->pages.size()) {
              batch = front;
              page_begin = idx;
              page_end = std::min(front->pages.size(), idx + front->chunk);
              if (page_end >= front->pages.size()) queue_.pop_front();
              break;
            }
            queue_.pop_front();
          }
          if (batch) break;
          if (stop_workers_) return;
          queue_cv_.wait(lk);
          wakeups_.fetch_add(1, std::memory_order_relaxed);
        }
      }
      process_pages(*batch, page_begin, page_end, page_buf);
    }
  }

  void keepalive_loop() {
    AlignedSlab ka_buf;
    if (!ka_buf.allocate(kPageSize, kPageSize)) return;
    const size_t read_len = size_t(std::min<uint64_t>(kPageSize, table_end_));
    if (read_len == 0) return;

    std::unique_lock<std::mutex> lk(keepalive_mu_);
    while (keepalive_active_) {
      const uint32_t interval_ms = keepalive_interval_ms_;
      if (keepalive_cv_.wait_for(lk, std::chrono::milliseconds(interval_ms), [&] { return !keepalive_active_; }))
        break;
      const int64_t now_ns = steady_now_ns();
      const int64_t idle_ns = now_ns - last_io_ns_.load(std::memory_order_relaxed);
      if (idle_ns >= int64_t(interval_ms) * 1000000LL) {
        lk.unlock();
        if (table_.read_at(table_.file, 0, ka_buf.data(), read_len) == 0) {
          keepalive_reads_.fetch_add(1, std::memory_order_relaxed);
          last_io_ns_.store(steady_now_ns(), std::memory_order_relaxed);
        }
        lk.lock();
      }
    }
  }

  bool lookup(int32_t id, uint8_t* dst) {
    if (!sets_) return false;
    const size_t index = size_t(id) % sets_;
    auto& set = cache_[index];
    std::lock_guard<std::mutex> guard(set.lock);
    for (int i = 0; i < kWays; ++i) {
      if (set.id[i] != id) continue;
      set.used[i] = true;
      std::memcpy(dst, payload_.data() + (index * kWays + i) * stride_, stride_);
      return true;
    }
    return false;
  }

  void shutdown() noexcept {
    set_keepalive(false);
    if (!workers_.empty()) {
      {
        std::lock_guard<std::mutex> lk(queue_mu_);
        stop_workers_ = true;
      }
      queue_cv_.notify_all();
      for (auto& t : workers_) {
        if (t.joinable()) t.join();
      }
      workers_.clear();
      // Fail any unstarted batches cleanly so no waiter can stall.
      std::deque<std::shared_ptr<BatchState>> leftover;
      {
        std::lock_guard<std::mutex> lk(queue_mu_);
        leftover.swap(queue_);
      }
      for (auto& batch : leftover) {
        std::lock_guard<std::mutex> lk(batch->mu);
        if (!batch->failed.exchange(true, std::memory_order_acq_rel)) batch->error = "PLE: reader closed";
        batch->done_pages.store(batch->pages.size(), std::memory_order_release);
        batch->cv.notify_all();
      }
    }
  }

  void insert(int32_t id, const uint8_t* src) {
    if (!sets_) return;
    const size_t index = size_t(id) % sets_;
    auto& set = cache_[index];
    std::lock_guard<std::mutex> guard(set.lock);
    for (int i = 0; i < kWays; ++i) {
      if (set.id[i] == id) {
        set.used[i] = true;
        return;
      }
    }
    while (set.used[set.hand]) {
      set.used[set.hand] = false;
      set.hand = (set.hand + 1) % kWays;
    }
    const unsigned slot = set.hand;
    std::memcpy(payload_.data() + (index * kWays + slot) * stride_, src, stride_);
    set.id[slot] = id;
    set.used[slot] = true;
    set.hand = (slot + 1) % kWays;
  }

  flyx_tensor_view table_;
  uint64_t table_end_ = 0;
  size_t stride_ = 0;
  size_t sets_ = 0;
  size_t io_threads_ = 0;
  size_t chunk_pages_ = 1;  // pages a reader reads at once (kBatchPages through read_batch)
  size_t max_readers_ = 0;  // readers the pool may grow to
  std::vector<uint8_t> resident_;
  std::vector<uint8_t> payload_;
  std::unique_ptr<Set[]> cache_;

  std::mutex queue_mu_;
  std::condition_variable queue_cv_;
  std::deque<std::shared_ptr<BatchState>> queue_;
  bool stop_workers_ = false;
  std::vector<std::thread> workers_;

  std::mutex keepalive_ctrl_mu_;
  std::mutex keepalive_mu_;
  std::condition_variable keepalive_cv_;
  bool keepalive_active_ = false;
  uint32_t keepalive_interval_ms_ = 200;
  std::thread keepalive_thread_;

  std::atomic<int64_t> last_io_ns_{0};
  std::atomic<uint64_t> hits_{0};
  std::atomic<uint64_t> misses_{0};
  std::atomic<uint64_t> pages_read_{0};
  std::atomic<uint64_t> batches_{0};
  std::atomic<uint64_t> keepalive_reads_{0};
  std::atomic<uint64_t> read_ns_{0};
  std::atomic<uint64_t> wait_ns_{0};
  std::atomic<uint64_t> waits_{0};
  std::atomic<uint64_t> readers_{0};
  std::atomic<uint64_t> wakeups_{0};
  std::atomic<uint64_t> reading_{0};
  std::atomic<uint64_t> in_flight_most_{0};
};

}  // namespace flyx::backends
