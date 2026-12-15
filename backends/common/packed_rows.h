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
// cache where it has hot bytes (none at 0), and supports async issue()/collect(), the compact
// plan_compact()/issue_unique(), and their sliced forms plan_compact_slices()/issue_unique_slices()/collect_slices():
// one batch read slice by slice, a prefix of its slices waited for while the rest are still read.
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
  // A compact plan of a batch cut into slices (consecutive slot ranges, e.g. a layer-major pass's sub-passes): each row
  // once in the whole batch, in the slice that uses it first, a slice's rows unique_ids[slice_offsets[s] ..
  // slice_offsets[s + 1]) ascending.  A slot of slice s maps onto a row of slices 0 .. s only (local_ids[i] <
  // slice_offsets[s + 1]), so the slice's rows are all there once slices 0 .. s are read (collect_slices).
  struct SlicedCompactPlan : CompactPlan {
    std::vector<size_t> slice_offsets;  // slices() + 1 entries, from 0 to unique_ids.size()
    size_t slices() const { return slice_offsets.empty() ? 0 : slice_offsets.size() - 1; }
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
    // The pages by part (issue_unique_slices' slices; one part otherwise): part s's are pages[part_pages[s] ..
    // part_pages[s + 1]), every part's before the next one's, a page in the first part with a row on it.  Readers
    // take them in order a unit at a time (unit k: up to part_chunk[s] pages of the part s with part_units[s] <= k <
    // part_units[s + 1]), a unit never two parts', so a part is read once its own units are.
    std::vector<size_t> part_pages{0, 0};
    std::vector<size_t> part_units{0, 0};
    std::vector<size_t> part_chunk{1};
    std::unique_ptr<std::atomic<size_t>[]> part_done;  // pages read (or given up) of each part
    // Whether the rows read go to the row cache: not where the batch misses more rows than the cache holds (a long
    // prompt's), which would sweep the rows decode rounds keep hitting out of it for rows read once.
    bool cache_insert = true;
    std::atomic<size_t> next_unit{0};
    std::atomic<size_t> done_pages{0};
    std::atomic<bool> failed{false};
    std::mutex mu;
    std::condition_variable cv;
    std::string error;

    size_t parts() const { return part_pages.size() - 1; }
    size_t units() const { return part_units.back(); }
    // Unit k's part and pages [*begin, *end).
    void unit(size_t k, size_t* part, size_t* begin, size_t* end) const {
      const size_t s = size_t(std::upper_bound(part_units.begin() + 1, part_units.end(), k) - part_units.begin()) - 1;
      *part = s;
      *begin = part_pages[s] + (k - part_units[s]) * part_chunk[s];
      *end = std::min(part_pages[s + 1], *begin + part_chunk[s]);
    }
    // Whether parts 0 .. count - 1 are read (every part once the whole batch is, or given up at shutdown).
    bool parts_done(size_t count) const {
      if (done_pages.load(std::memory_order_acquire) >= pages.size()) return true;
      for (size_t s = 0; s < count && s < parts(); ++s)
        if (part_done[s].load(std::memory_order_acquire) < part_pages[s + 1] - part_pages[s]) return false;
      return true;
    }
    void wait_parts(size_t count) {
      if (parts_done(count)) return;
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return parts_done(count); });
    }
    void wait() {
      if (done_pages.load(std::memory_order_acquire) >= pages.size()) return;
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return done_pages.load(std::memory_order_acquire) >= pages.size(); });
    }
    // A batch no one will collect: the pages no reader has started are given up (no read, nothing written to dst),
    // so that dropping it waits only for the reads in flight.
    void cancel() {
      if (done_pages.load(std::memory_order_acquire) >= pages.size()) return;
      std::lock_guard<std::mutex> lk(mu);
      if (!failed.exchange(true, std::memory_order_acq_rel)) {
        error = "PLE: batch dropped before it was collected";
        PackedRows::cancelled_batches().fetch_add(1, std::memory_order_release);
      }
    }
  };

 public:
  class AsyncBatch {
   public:
    AsyncBatch() = default;
    // A batch dropped uncollected (a pass that threw before its last slice) reads no further page and waits for the
    // reads in flight into its destination, which the caller may free once this returns.
    ~AsyncBatch() { drop(); }
    AsyncBatch(const AsyncBatch&) = delete;
    AsyncBatch& operator=(const AsyncBatch&) = delete;
    AsyncBatch(AsyncBatch&& o) noexcept : state_(std::move(o.state_)) {}
    AsyncBatch& operator=(AsyncBatch&& o) noexcept {
      if (this != &o) {
        drop();
        state_ = std::move(o.state_);
      }
      return *this;
    }
    bool pending() const { return state_ != nullptr; }

   private:
    void drop() noexcept {
      if (!state_) return;
      try {
        state_->cancel();
      } catch (...) {  // the error string could not be made: the batch still reads to its end
      }
      state_->wait();
      state_.reset();
    }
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

  // plan_compact of a batch cut into `num_slices` slices, slice s the slots [slice_slot_ends[s - 1],
  // slice_slot_ends[s]) (from 0; the ends non-decreasing, the last n): each row once in the whole batch, in the
  // earliest slice that uses it, each slice's rows ascending (SlicedCompactPlan).  One slice (or none: one of the
  // whole batch) gives plan_compact's plan, made faster (a radix sort, not a comparison sort: 1.5-2 ms, not 10 ms, for
  // 196,608 ids of a 2^24-row table on a desktop CPU).  Throws for an id outside the table, std::invalid_argument for
  // ends that are not slices of the batch.
  SlicedCompactPlan plan_compact_slices(const int32_t* ids, size_t n, const size_t* slice_slot_ends,
                                        size_t num_slices) const {
    SlicedCompactPlan out;
    if (num_slices == 0) {
      const size_t whole = n;
      return plan_compact_slices(ids, n, &whole, 1);
    }
    if (num_slices == 1 && n > UINT32_MAX) {
      if (slice_slot_ends[0] != n) throw std::invalid_argument("PLE: slices that do not end the batch");
      static_cast<CompactPlan&>(out) = plan_compact(ids, n);
      out.slice_offsets = {0, out.unique_ids.size()};
      return out;
    }
    for (size_t s = 0; s < num_slices; ++s)
      if ((s && slice_slot_ends[s] < slice_slot_ends[s - 1]) || slice_slot_ends[s] > n)
        throw std::invalid_argument("PLE: slice ends that do not ascend within the batch");
    if (slice_slot_ends[num_slices - 1] != n) throw std::invalid_argument("PLE: slices that do not end the batch");
    if (n > UINT32_MAX) throw std::invalid_argument("PLE: a sliced batch of more than 2^32 slots");
    out.stride = stride_;
    out.slice_offsets.assign(num_slices + 1, 0);
    if (n == 0) return out;
    // (row, slot) keys in row order, slots ascending within a row: a stable radix sort on the row (the high half) of
    // keys made in slot order, 12 bits a pass (a table of up to 2^24 rows: two passes over the keys).
    int row_bits = 1;
    while (row_bits < 31 && (int64_t(1) << row_bits) < table_.shape[0]) ++row_bits;
    constexpr int kDigitBits = 12;
    constexpr uint32_t kDigitMask = (1u << kDigitBits) - 1;
    const int passes = (row_bits + kDigitBits - 1) / kDigitBits;  // at most 3
    std::vector<uint32_t> count(size_t(passes) << kDigitBits);     // every pass's digits, counted as the keys are made
    std::vector<uint64_t> keys(n), tmp(n);
    const uint64_t table_rows = uint64_t(table_.shape[0]);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t row = uint32_t(ids[i]);
      if (ids[i] < 0 || row >= table_rows) throw std::runtime_error("PLE: row outside table");
      keys[i] = uint64_t(row) << 32 | uint64_t(i);
      for (int p = 0; p < passes; ++p) ++count[(size_t(p) << kDigitBits) + ((row >> (p * kDigitBits)) & kDigitMask)];
    }
    out.local_ids.resize(n);
    for (int p = 0; p < passes; ++p) {
      uint32_t* c = count.data() + (size_t(p) << kDigitBits);
      uint32_t sum = 0;
      for (uint32_t d = 0; d <= kDigitMask; ++d) sum += std::exchange(c[d], sum);  // each digit's first index
      const int shift = 32 + p * kDigitBits;
      for (const uint64_t k : keys) tmp[c[uint32_t(k >> shift) & kDigitMask]++] = k;
      keys.swap(tmp);
    }
    std::vector<uint64_t>().swap(tmp);
    // Each row's slice: the slice of its first slot (the earliest, the slots ascending within a row), the first end
    // past it found by a binary search with no branch on the slot (the slots come in random order: a branch on them
    // mispredicted took most of the planning's time).
    std::vector<uint32_t> row_slice;
    row_slice.reserve(n);
    const auto slice_of = [slice_slot_ends, num_slices](size_t slot) {
      const size_t* first = slice_slot_ends;
      for (size_t len = num_slices; len > 1;) {
        const size_t half = len / 2;
        first = first[half - 1] <= slot ? first + half : first;
        len -= half;
      }
      return size_t(first - slice_slot_ends) + size_t(*first <= slot);
    };
    for (size_t i = 0; i < n;) {
      const uint32_t row = uint32_t(keys[i] >> 32);
      const size_t s = slice_of(size_t(keys[i] & 0xFFFFFFFFu));
      row_slice.push_back(uint32_t(s));
      ++out.slice_offsets[s + 1];
      while (++i < n && uint32_t(keys[i] >> 32) == row) {
      }
    }
    for (size_t s = 0; s < num_slices; ++s) out.slice_offsets[s + 1] += out.slice_offsets[s];
    // The rows in ascending order into their slices' buckets (each bucket so ascending), every slot onto its row.
    out.unique_ids.resize(row_slice.size());
    std::vector<size_t> cursor(out.slice_offsets.begin(), out.slice_offsets.end() - 1);
    for (size_t i = 0, r = 0; i < n; ++r) {
      const uint32_t row = uint32_t(keys[i] >> 32);
      const size_t at = cursor[row_slice[r]]++;
      out.unique_ids[at] = int32_t(row);
      for (; i < n && uint32_t(keys[i] >> 32) == row; ++i) out.local_ids[size_t(keys[i] & 0xFFFFFFFFu)] = int32_t(at);
    }
    return out;
  }

  // issue_unique of a sliced plan's rows (`unique_dst`: plan.unique_bytes(), row i at i * stride()) as one batch read
  // slice by slice: the row cache's hits copied now; the misses' pages read once each (a page with rows of two
  // slices in the earlier one's), slice 0's first, then slice 1's, and so on.  collect_slices(batch, k) waits for
  // slices 0 .. k - 1 only; collect() for all of them.  A plan of one slice is issue_unique's batch.
  AsyncBatch issue_unique_slices(const SlicedCompactPlan& plan, uint8_t* unique_dst) {
    const size_t slices = plan.slices(), n = plan.unique_ids.size();
    if (slices == 0 || plan.slice_offsets.front() != 0 || plan.slice_offsets.back() != n ||
        !std::is_sorted(plan.slice_offsets.begin(), plan.slice_offsets.end()))
      throw std::invalid_argument("PLE: slice offsets that are not slices of the plan's rows");
    const int32_t* rows = plan.unique_ids.data();
    if (slices == 1 || !resident_.empty()) return issue_unique(rows, n, unique_dst);
    if (n > UINT32_MAX) throw std::invalid_argument("PLE: a sliced batch of more than 2^32 rows");
    // The rows in ascending order across the slices, equal rows (a plan made elsewhere may repeat one) earliest slice
    // first: a merge of the slices' ascending runs, or a sort where a run does not ascend.
    std::vector<uint32_t> order(n), order_slice(n);
    bool runs_ascend = true;
    for (size_t s = 0; s < slices && runs_ascend; ++s)
      runs_ascend = std::is_sorted(rows + plan.slice_offsets[s], rows + plan.slice_offsets[s + 1]);
    if (runs_ascend) {
      using Head = std::pair<uint64_t, size_t>;  // (row << 32 | slice, next index of the slice's run)
      std::vector<Head> heap;
      heap.reserve(slices);
      for (size_t s = 0; s < slices; ++s)
        if (plan.slice_offsets[s] < plan.slice_offsets[s + 1])
          heap.push_back({uint64_t(uint32_t(rows[plan.slice_offsets[s]])) << 32 | s, plan.slice_offsets[s]});
      const auto later = [](const Head& a, const Head& b) { return a.first > b.first; };
      std::make_heap(heap.begin(), heap.end(), later);
      for (size_t i = 0; !heap.empty(); ++i) {
        std::pop_heap(heap.begin(), heap.end(), later);
        Head& h = heap.back();
        const size_t s = size_t(h.first & 0xFFFFFFFFu);
        order[i] = uint32_t(h.second);
        order_slice[i] = uint32_t(s);
        if (++h.second < plan.slice_offsets[s + 1]) {
          h.first = uint64_t(uint32_t(rows[h.second])) << 32 | s;
          std::push_heap(heap.begin(), heap.end(), later);
        } else {
          heap.pop_back();
        }
      }
    } else {
      std::vector<uint64_t> keys(n);
      for (size_t i = 0; i < n; ++i) keys[i] = uint64_t(uint32_t(rows[i])) << 32 | uint64_t(i);
      std::sort(keys.begin(), keys.end());  // index order within a row: slice order
      for (size_t i = 0; i < n; ++i) {
        order[i] = uint32_t(keys[i] & 0xFFFFFFFFu);
        order_slice[i] = uint32_t(std::upper_bound(plan.slice_offsets.begin() + 1, plan.slice_offsets.end(),
                                                   size_t(order[i])) -
                                  (plan.slice_offsets.begin() + 1));
      }
    }
    return issue_ordered(
        rows, n, unique_dst, [&order](size_t i) { return size_t(order[i]); },
        [&order_slice](size_t i) { return size_t(order_slice[i]); }, slices);
  }

 private:
  AsyncBatch issue_rows(const int32_t* rows, size_t n, uint8_t* dst, bool ascending = false) {
    const auto first_slice = [](size_t) { return size_t(0); };
    if (ascending || n == 0) return issue_ordered(rows, n, dst, [](size_t i) { return i; }, first_slice, 1);
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rows[a] < rows[b]; });
    return issue_ordered(rows, n, dst, [&order](size_t i) { return order[i]; }, first_slice, 1);
  }

  // The batch's slots in ascending row order (slot_of(i): the slot of the i-th, equal rows adjacent) in `parts` parts
  // read in turn (part_of(i): the i-th's; among equal rows the first's is the earliest): issue_unique_slices' slices.
  template <class SlotOf, class PartOf>
  AsyncBatch issue_ordered(const int32_t* rows, size_t n, uint8_t* dst, const SlotOf& slot_of, const PartOf& part_of,
                           size_t parts) {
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

    // The rows in ascending order, each once: a hit copied to its slots now, a miss kept with the slots it fills (and
    // its part: the first slot's).
    uint64_t batch_hits = 0;
    std::vector<uint32_t> miss_part;
    {
      for (size_t i = 0; i < n;) {
        const int32_t id = rows[slot_of(i)];
        if (id < 0 || id >= table_.shape[0]) throw std::runtime_error("PLE: row outside table");
        const size_t row_part = parts > 1 ? part_of(i) : 0;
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
          if (parts > 1) miss_part.push_back(uint32_t(row_part));
        }
      }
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
    std::vector<uint32_t> page_part;  // a page's part: the earliest of its rows'
    for (size_t s = 0; s < state->slices.size();) {
      const uint64_t p = state->slices[s].page_index;
      const size_t begin = s++;
      while (s < state->slices.size() && state->slices[s].page_index == p) ++s;
      state->pages.push_back(PageTask{p, begin, s});
      if (parts > 1) {
        uint32_t first = miss_part[state->slices[begin].miss_index];
        for (size_t k = begin + 1; k < s; ++k) first = std::min(first, miss_part[state->slices[k].miss_index]);
        page_part.push_back(first);
      }
    }
    // The pages by part, ascending within each (a stable counting sort).
    state->part_pages.assign(parts + 1, 0);
    if (parts > 1) {
      for (const uint32_t s : page_part) ++state->part_pages[s + 1];
      for (size_t s = 0; s < parts; ++s) state->part_pages[s + 1] += state->part_pages[s];
      std::vector<size_t> cursor(state->part_pages.begin(), state->part_pages.end() - 1);
      std::vector<PageTask> by_part(state->pages.size());
      for (size_t k = 0; k < state->pages.size(); ++k) by_part[cursor[page_part[k]]++] = state->pages[k];
      state->pages.swap(by_part);
    } else {
      state->part_pages[1] = state->pages.size();
    }
    state->part_done = std::make_unique<std::atomic<size_t>[]>(parts);
    for (size_t s = 0; s < parts; ++s) state->part_done[s].store(0, std::memory_order_relaxed);

    // One reader woken per chunk of pages (one page, or kBatchPages through read_batch), not every idle reader: a pool
    // grown for a prompt's batches would otherwise wake whole for each decode round's few pages, on the cores the CPU
    // expert path runs on.  A reader still busy takes the queue's next chunk before it waits again, so a wake that
    // finds no reader waiting loses no page.  The pool grows before the batch is queued, and the batch is queued only
    // where a reader will take it: a reader that could not start leaves nothing queued against `dst` that the caller
    // holds no handle to wait for.  A batch read through read_batch splits evenly over the readers it wakes (each
    // part of a sliced batch does, the parts in turn).
    const size_t n_pages = state->pages.size();
    size_t wake = 0;
    {
      std::lock_guard<std::mutex> lk(queue_mu_);
      const size_t want = (n_pages + chunk_pages_ - 1) / chunk_pages_;
      if (workers_.size() < max_readers_) grow_readers(std::min(max_readers_, want));
      if (!workers_.empty()) {
        wake = std::min(want, workers_.size());
        state->part_chunk.assign(parts, 1);
        state->part_units.assign(parts + 1, 0);
        for (size_t s = 0; s < parts; ++s) {
          const size_t pages = state->part_pages[s + 1] - state->part_pages[s];
          const size_t chunk = std::max<size_t>(1, std::min(chunk_pages_, (pages + wake - 1) / wake));
          state->part_chunk[s] = chunk;
          state->part_units[s + 1] = state->part_units[s] + (pages + chunk - 1) / chunk;
        }
        wake = std::min(wake, state->units());
        queue_.push_back(state);
      }
    }
    if (wake == 0) {  // no reader (io_threads 0, or none could start): the caller's thread reads the pages
      AlignedSlab local_pages;
      const size_t chunk = std::min(chunk_pages_, n_pages);
      if (!local_pages.allocate(chunk * kPageSize, kPageSize))
        throw std::runtime_error("PLE: failed to allocate aligned page buffer");
      for (size_t s = 0; s < parts; ++s)
        for (size_t p = state->part_pages[s]; p < state->part_pages[s + 1]; p += chunk)
          process_pages(*state, s, p, std::min(state->part_pages[s + 1], p + chunk), local_pages.data());
      return AsyncBatch(std::move(state));
    }
    for (size_t i = 0; i < wake; ++i) queue_cv_.notify_one();
    return AsyncBatch(std::move(state));
  }

 public:
  // Test seam: the next `n` readers the pool starts fail to start, as one does where its page or its thread cannot be
  // had (tests/backends/common/packed_rows_test.cpp).
  static void fail_reader_starts_for_test(int n) { reader_start_failures().store(n, std::memory_order_relaxed); }
  // Test seam: batches cancelled by AsyncBatch::drop() (tests/backends/common/packed_rows_test.cpp).
  static uint64_t cancelled_batches_for_test() { return cancelled_batches().load(std::memory_order_acquire); }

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
    throw_if_failed(*state);
  }

  // Waits for the first `count` slices of an issue_unique_slices batch (all of a batch of one slice), and propagates a
  // read error of the batch (of any slice: the batch then fails as a whole).  Its rows are in the destination once
  // this returns; the batch stays pending for its later slices, or is done (as after collect) once its last is
  // waited for.  0 waits for nothing.
  void collect_slices(AsyncBatch& batch, size_t count) {
    if (!batch.state_ || count == 0) return;
    if (count >= batch.state_->parts()) return collect(batch);
    BatchState& state = *batch.state_;
    if (!state.parts_done(count)) {
      const int64_t t0 = steady_now_ns();
      state.wait_parts(count);
      wait_ns_.fetch_add(uint64_t(steady_now_ns() - t0), std::memory_order_relaxed);
      waits_.fetch_add(1, std::memory_order_relaxed);
    }
    throw_if_failed(state);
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

  static void throw_if_failed(BatchState& state) {
    if (!state.failed.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lk(state.mu);
    throw std::runtime_error(state.error.empty() ? "PLE: failed to read packed rows" : state.error);
  }

  // Pages [begin, end) of a batch, all of its part `part`, into page_buf (end - begin pages): through read_batch in
  // one call, adjacent pages as one request of up to kMaxRunBytes, else a read_at each.  Their rows go to the batch's
  // slots and the row cache.
  void process_pages(BatchState& batch, size_t part, size_t begin, size_t end, uint8_t* page_buf) {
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
    // The part's count before the batch's: a waiter that sees the batch done sees every part done.
    const bool part_read = batch.part_done[part].fetch_add(n, std::memory_order_acq_rel) + n ==
                            batch.part_pages[part + 1] - batch.part_pages[part];
    const bool batch_read = batch.done_pages.fetch_add(n, std::memory_order_acq_rel) + n == batch.pages.size();
    if (part_read || batch_read) {
      std::lock_guard<std::mutex> lk(batch.mu);
      batch.cv.notify_all();
    }
  }

  static std::atomic<int>& reader_start_failures() {
    static std::atomic<int> n{0};
    return n;
  }
  static std::atomic<uint64_t>& cancelled_batches() {
    static std::atomic<uint64_t> n{0};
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
      size_t part = 0, page_begin = 0, page_end = 0;
      {
        // Units in queue order: a batch's (its parts' in turn) before the next batch's, a reader that finds the
        // front batch taken whole moving on to the next with no wait.
        std::unique_lock<std::mutex> lk(queue_mu_);
        for (;;) {
          while (!queue_.empty()) {
            auto& front = queue_.front();
            const size_t k = front->next_unit.fetch_add(1, std::memory_order_relaxed);
            if (k < front->units()) {
              batch = front;
              front->unit(k, &part, &page_begin, &page_end);
              if (k + 1 >= front->units()) queue_.pop_front();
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
      process_pages(*batch, part, page_begin, page_end, page_buf);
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
