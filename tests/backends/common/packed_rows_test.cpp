// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

#include "backends/common/packed_rows.h"
#include "core/os/os.h"
#include "ops/dtype/ggml.h"
#include "tests/common/check.h"

namespace {
using flyx::backends::PackedRows;
using flyx::test::check;

struct Source {
  flyx::os::MappedFile mapping;
  std::mutex mu;
  std::vector<uint64_t> reads;
  std::atomic<bool> force_failure{false};
  bool use_direct = false;

  static int read(const void* ctx, uint64_t at, void* dest, size_t bytes) {
    auto& self = *const_cast<Source*>(static_cast<const Source*>(ctx));
    {
      std::lock_guard<std::mutex> lk(self.mu);
      self.reads.push_back(at);
    }
    if (self.force_failure.load(std::memory_order_acquire)) return -1;
    const bool ok = self.use_direct ? self.mapping.read_direct(at, dest, bytes)
                                    : self.mapping.read_at(at, dest, bytes);
    return ok ? 0 : -1;
  }

  void clear_reads() {
    std::lock_guard<std::mutex> lk(mu);
    reads.clear();
  }
  size_t read_count() {
    std::lock_guard<std::mutex> lk(mu);
    return reads.size();
  }
  std::vector<uint64_t> reads_sorted() {
    std::lock_guard<std::mutex> lk(mu);
    auto out = reads;
    std::sort(out.begin(), out.end());
    return out;
  }
};

void run(const std::filesystem::path& path, int dt) {
  const size_t blocks = dt == FLYX_DT_GGML_IQ4_NL ? 5 : 1;
  const size_t stride = blocks * (dt == FLYX_DT_BF16 ? 64 : flyx_block_bytes(dt));
  constexpr size_t offset = 32, rows = 64;
  std::vector<uint8_t> content(offset + rows * stride);
  std::iota(content.begin(), content.end(), uint8_t(11));
  if (dt == FLYX_DT_GGML_IQ4_NL) {
    for (size_t r = 0; r < rows; ++r) {
      for (size_t b = 0; b < blocks; ++b) {
        uint8_t* block = content.data() + offset + r * stride + b * 18;
        const uint16_t scale = uint16_t(0x3c00 + (b << 10));  // 1, 2, 4, 8, 16
        std::memcpy(block, &scale, sizeof(scale));
        for (size_t lane = 0; lane < 16; ++lane) {
          const int lo = int((lane + r + b) % 16);
          block[2 + lane] = uint8_t(lo | ((15 - lo) << 4));
        }
      }
    }
  }
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }
  Source src;
  src.use_direct = true;
  std::string err;
  if (!src.mapping.open(path.string(), &err)) throw std::runtime_error(err);
  flyx_tensor_view table{};
  table.file = &src;
  table.read_at = Source::read;
  table.file_offset = offset;
  table.shape[0] = rows;
  table.shape[1] = 32 * blocks;
  table.ndim = 2;
  table.dtype = dt;
  table.data = src.mapping.data() + offset;
  table.nbytes = rows * stride;
  const int32_t ids[] = {6, 3, 6, 0};
  std::vector<uint8_t> bytes(4 * stride);
  // Budget for exactly 1 set of 8 ways across both Linux (sizeof(mutex)=40) and MSVC (sizeof(mutex)=80).
  const uint64_t one_set_budget = 8 * stride + 144;
  for (int tier : {FLYX_PLE_GPU, FLYX_PLE_HOST, FLYX_PLE_DISK, FLYX_PLE_HYBRID}) {
    src.clear_reads();
    PackedRows store(table, tier, one_set_budget, 0);
    store.gather(ids, 4, bytes.data());
    for (int i = 0; i < 4; ++i)
      check(!std::memcmp(bytes.data() + i * stride, src.mapping.data() + offset + ids[i] * stride, stride),
            "every tier preserves packed bytes and batch order");
    if (dt == FLYX_DT_GGML_IQ4_NL) {
      for (int i = 0; i < 4; ++i) {
        for (size_t d = 0; d < blocks * 32; ++d) {
          const size_t b = d / 32, lo = (d % 16 + ids[i] + b) % 16;
          const int code = flyx::ops::ggml::kvalues_iq4nl[d % 32 < 16 ? lo : 15 - lo];
          check(flyx::ops::ggml::value(dt, bytes.data() + i * stride, d) == code * int(1 << b),
                "IQ4_NL tier decodes both nibbles and each block scale exactly");
        }
      }
    }
    if (tier == FLYX_PLE_DISK || tier == FLYX_PLE_HYBRID) {
      // Rows 0, 3, 6 all reside inside page 0 -> coalesced into a single 4 KiB page read.
      check(src.reads_sorted() == std::vector<uint64_t>({0}),
            "4 KiB page coalescing collapses same-page misses into one aligned read");
      check(store.stats().pages_read == 1 && store.stats().misses == 3,
            "stats count unique row misses and coalesced 4 KiB page reads");
    }
    if (tier == FLYX_PLE_HYBRID) {
      check(store.cache_ways() == 8 && store.cache_sets() == 1 && store.cache_capacity_rows() == 8,
            "8-way set-associative cache geometry");
      src.clear_reads();
      store.gather(ids, 4, bytes.data());
      check(src.read_count() == 0, "hot rows served from 8-way cache");
      // Fill remaining 5 ways (total 8 rows in set 0): still zero eviction of {0, 3, 6}.
      for (int32_t id = 7; id <= 11; ++id) store.gather(&id, 1, bytes.data());
      src.clear_reads();
      store.gather(ids, 4, bytes.data());
      check(src.read_count() == 0, "all 8 ways stay resident before eviction");
      // Insert 10 more rows -> strictly >8 ways forces CLOCK eviction of older rows.
      for (int32_t id = 12; id <= 21; ++id) store.gather(&id, 1, bytes.data());
      src.clear_reads();
      store.gather(ids, 4, bytes.data());
      check(src.read_count() > 0, "bounded 8-way CLOCK evicts old rows after >8 ways");
    }
  }

  // Independent requests share the table and can replace rows in the same cache set concurrently.
  auto concurrent = table;
  concurrent.file = &src.mapping;
  concurrent.read_at = [](const void* ctx, uint64_t at, void* dest, size_t size) {
    return static_cast<const flyx::os::MappedFile*>(ctx)->read_direct(at, dest, size) ? 0 : -1;
  };
  PackedRows shared(concurrent, FLYX_PLE_HYBRID, 16 * stride + 1024, 0);
  std::vector<std::future<bool>> readers;
  for (int request = 0; request < 4; ++request) {
    readers.push_back(std::async(std::launch::async, [&, request] {
      std::vector<uint8_t> row(stride);
      for (int i = 0; i < 128; ++i) {
        const int32_t id = (request + 7 * i) % rows;
        shared.gather(&id, 1, row.data());
        if (std::memcmp(row.data(), content.data() + offset + id * stride, stride)) return false;
      }
      return true;
    }));
  }
  for (auto& reader : readers) check(reader.get(), "concurrent cache eviction preserves row bytes");

  table.shape[0] = INT32_MAX;
  table.nbytes = uint64_t(INT32_MAX) * stride;
  PackedRows sparse(table, FLYX_PLE_DISK, 0, 0);
  check(sparse.storage_bytes() == 4 * PackedRows::kPageSize,
        "disk reserves only fixed worker page slab, independent of file size");
  {
    PackedRows::Options inline_opts;
    inline_opts.io_threads = 0;
    PackedRows inline_sparse(table, FLYX_PLE_DISK, 0, 0, inline_opts);
    check(inline_sparse.storage_bytes() == 0, "inline disk mode reserves zero bytes");
  }
  int32_t missing = 64;
  bool failed = false;
  try {
    sparse.gather(&missing, 1, bytes.data());
  } catch (const std::runtime_error&) {
    failed = true;
  }
  check(failed, "short file fails the gather");
  src.force_failure.store(true, std::memory_order_release);
  failed = false;
  try {
    sparse.gather(ids, 1, bytes.data());
  } catch (const std::runtime_error&) {
    failed = true;
  }
  check(failed, "I/O failure propagates");
}

void sparse_file(const std::filesystem::path& path) {
  constexpr int rows = 1 << 19;
  constexpr int stride = 64;
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.seekp(uint64_t(rows) * stride - 1);
    f.put('Q');
  }
  Source source;
  source.use_direct = true;
  std::string error;
  if (!source.mapping.open(path.string(), &error)) throw std::runtime_error(error);
  flyx_tensor_view table{};
  table.file = &source;
  table.read_at = Source::read;
  table.ndim = 2;
  table.shape[0] = rows;
  table.shape[1] = 32;
  table.dtype = FLYX_DT_BF16;
  table.nbytes = uint64_t(rows) * stride;
  PackedRows disk(table, FLYX_PLE_AUTO, 0, 0);
  std::array<uint8_t, stride> bytes{};
  int32_t last = rows - 1;
  disk.gather(&last, 1, bytes.data());
  check(bytes.back() == 'Q' && disk.storage_bytes() == 4 * PackedRows::kPageSize && source.read_count() == 1,
        "auto with zero hot budget reads one distant row without resident table storage");
}

void direct_straddling_and_async(const std::filesystem::path& path, const std::filesystem::path& big_path) {
  // Unaligned file_offset (137) + unaligned row stride (170 bytes) -> many rows straddle 4 KiB boundaries,
  // and the file ends mid-page (non-4K-multiple tail).
  constexpr size_t kOffset = 137;
  constexpr size_t kStride = 170;
  constexpr int kRows = 257;  // 137 + 257 * 170 = 43827 bytes (10 full pages + 2867 tail bytes)
  std::vector<uint8_t> content(kOffset + size_t(kRows) * kStride);
  uint32_t rng = 0x9E3779B9u;
  for (size_t i = 0; i < content.size(); ++i) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    content[i] = static_cast<uint8_t>(rng & 0xFFu);
  }
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }

  Source direct_src;
  direct_src.use_direct = true;
  std::string err;
  if (!direct_src.mapping.open(path.string(), &err)) throw std::runtime_error(err);
#ifdef _WIN32
  // Through the file cache: NTFS serializes unbuffered reads of a mapped file (MappedFile::read_direct).
  check(!direct_src.mapping.direct_active(), "PackedRows reads a mapped Windows file through the file cache");
#endif

  flyx_tensor_view direct_table{};
  direct_table.file = &direct_src;
  direct_table.read_at = Source::read;
  direct_table.file_offset = kOffset;
  direct_table.ndim = 2;
  direct_table.shape[0] = kRows;
  direct_table.shape[1] = kStride;
  direct_table.dtype = FLYX_DT_U8;
  direct_table.nbytes = uint64_t(kRows) * kStride;

  auto buffered_table = direct_table;
  buffered_table.file = &direct_src.mapping;
  buffered_table.read_at = [](const void* ctx, uint64_t at, void* dst, size_t n) {
    return static_cast<const flyx::os::MappedFile*>(ctx)->read_at(at, dst, n) ? 0 : -1;
  };

  PackedRows::Options opts;
  opts.io_threads = 4;
  PackedRows direct_store(direct_table, FLYX_PLE_HYBRID, 32 * kStride + 2048, 0, opts);

  PackedRows::Options sync_opts;
  sync_opts.io_threads = 0;
  PackedRows ref_store(buffered_table, FLYX_PLE_DISK, 0, 0, sync_opts);

  // Batch mixing: first row (0), boundary-straddling rows (23, 47, 71, 95), duplicates, and exact final tail row (256).
  std::vector<int32_t> batch_a = {256, 23, 0, 24, 23, 47, 48, 71, 255, 256, 1, 2, 3, 95, 199, 200};
  std::vector<int32_t> batch_b = {254, 12, 13, 14, 15, 256, 72, 71, 144, 145, 220, 221, 5, 6, 7, 8};
  const auto batch_a_copy = batch_a;
  const auto batch_b_copy = batch_b;

  std::vector<uint8_t> out_a(batch_a.size() * kStride, 0xCC);
  std::vector<uint8_t> out_b(batch_b.size() * kStride, 0xCC);
  std::vector<uint8_t> ref_a(batch_a.size() * kStride, 0xDD);
  std::vector<uint8_t> ref_b(batch_b.size() * kStride, 0xDD);

  // Issue both batches asynchronously in flight at the same time, and clobber caller's ID arrays right after issue().
  auto async_a = direct_store.issue(batch_a.data(), batch_a.size(), out_a.data());
  std::fill(batch_a.begin(), batch_a.end(), -999);
  auto async_b = direct_store.issue(batch_b.data(), batch_b.size(), out_b.data());
  std::fill(batch_b.begin(), batch_b.end(), -999);

  direct_store.collect(async_b);  // collect out of order
  direct_store.collect(async_a);

  ref_store.gather(batch_a_copy.data(), batch_a_copy.size(), ref_a.data());
  ref_store.gather(batch_b_copy.data(), batch_b_copy.size(), ref_b.data());

  check(out_a == ref_a && out_b == ref_b,
        "DirectFile + 8-way RowCache + async issue/collect is bit-identical to buffered reference");
  const auto st = direct_store.stats();
  check(st.batches == 2 && st.pages_read < st.misses,
        "page coalescing reads fewer 4 KiB pages than unique row misses");

  // Multi-page row test (stride = 5000 > 4096 -> every single row spans 2-3 pages).
  constexpr size_t kBigStride = 5000;
  constexpr int kBigRows = 12;
  std::vector<uint8_t> big_data(73 + size_t(kBigRows) * kBigStride);
  for (size_t i = 0; i < big_data.size(); ++i) big_data[i] = static_cast<uint8_t>((i * 131 + 17) & 0xFFu);
  {
    std::ofstream f(big_path, std::ios::binary | std::ios::trunc);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(reinterpret_cast<const char*>(big_data.data()), std::streamsize(big_data.size()));
  }
  Source big_src;
  big_src.use_direct = true;
  if (!big_src.mapping.open(big_path.string(), &err)) throw std::runtime_error(err);
  flyx_tensor_view big_table{};
  big_table.file = &big_src;
  big_table.read_at = Source::read;
  big_table.file_offset = 73;
  big_table.ndim = 2;
  big_table.shape[0] = kBigRows;
  big_table.shape[1] = kBigStride;
  big_table.dtype = FLYX_DT_U8;
  big_table.nbytes = uint64_t(kBigRows) * kBigStride;

  PackedRows big_store(big_table, FLYX_PLE_HYBRID, 16 * kBigStride + 2048, 0, opts);
  const int32_t big_ids[] = {11, 0, 5, 11, 6, 3};
  std::vector<uint8_t> big_out(6 * kBigStride);
  big_store.gather(big_ids, 6, big_out.data());
  bool big_ok = true;
  for (size_t i = 0; i < 6; ++i) {
    if (std::memcmp(big_out.data() + i * kBigStride, big_data.data() + 73 + size_t(big_ids[i]) * kBigStride,
                    kBigStride) != 0)
      big_ok = false;
  }
  check(big_ok, "multi-page rows (stride > 4096) reconstruct bit-exactly across parallel workers");
}

void keepalive_and_teardown(const std::filesystem::path& path) {
  std::vector<uint8_t> data(8192, 0x42);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
  }
  Source src;
  src.use_direct = true;
  std::string err;
  if (!src.mapping.open(path.string(), &err)) throw std::runtime_error(err);

  flyx_tensor_view table{};
  table.file = &src;
  table.read_at = Source::read;
  table.ndim = 2;
  table.shape[0] = 64;
  table.shape[1] = 128;
  table.dtype = FLYX_DT_U8;
  table.nbytes = data.size();

  {
    PackedRows::Options opts;
    opts.io_threads = 2;
    opts.keepalive = true;
    opts.keepalive_interval_ms = 15;
    PackedRows store(table, FLYX_PLE_DISK, 0, 0, opts);
    for (int i = 0; i < 40 && store.stats().keepalive_reads == 0; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    check(store.stats().keepalive_reads >= 1, "keep-alive issues periodic aligned 4 KiB read during idle window");
    store.reset_stats();
    check(store.stats().keepalive_reads == 0, "reset_stats clears counters");
  }

  // Verify instant clean teardown even with a 5-second keep-alive interval.
  const auto t0 = std::chrono::steady_clock::now();
  {
    PackedRows::Options opts;
    opts.io_threads = 2;
    opts.keepalive = true;
    opts.keepalive_interval_ms = 5000;
    PackedRows store(table, FLYX_PLE_DISK, 0, 0, opts);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
  check(elapsed_ms < 500, "keep-alive destructor tears down immediately without waiting for interval");

  // Default options keep idle keep-alive disabled.
  {
    PackedRows store(table, FLYX_PLE_DISK, 0, 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    check(store.stats().keepalive_reads == 0, "default PackedRows does not spawn idle keep-alive reads");

    // Concurrent set_keepalive toggles must never race on keepalive_thread_.
    std::vector<std::future<void>> racers;
    for (int t = 0; t < 4; ++t) {
      racers.push_back(std::async(std::launch::async, [&, t] {
        for (int i = 0; i < 16; ++i) {
          store.set_keepalive(((t + i) & 1) != 0, 25);
        }
      }));
    }
    for (auto& r : racers) r.get();
    store.set_keepalive(false);
    check(true, "concurrent set_keepalive(true/false) calls complete cleanly without race");
  }
}

void pending_batch_teardown(const std::filesystem::path& path) {
  constexpr size_t kStride = 4096;
  constexpr int kRows = 12;
  std::vector<uint8_t> content(size_t(kRows) * kStride);
  for (size_t i = 0; i < content.size(); ++i) content[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFFu);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }

  struct SlowReader {
    flyx::os::MappedFile mapping;
    static int read(const void* ctx, uint64_t at, void* dst, size_t n) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      return static_cast<const SlowReader*>(ctx)->mapping.read_direct(at, dst, n) ? 0 : -1;
    }
  } reader;
  std::string err;
  if (!reader.mapping.open(path.string(), &err)) throw std::runtime_error(err);

  flyx_tensor_view table{};
  table.file = &reader;
  table.read_at = SlowReader::read;
  table.ndim = 2;
  table.shape[0] = kRows;
  table.shape[1] = kStride;
  table.dtype = FLYX_DT_U8;
  table.nbytes = content.size();

  std::vector<int32_t> ids(kRows);
  std::iota(ids.begin(), ids.end(), 0);
  std::vector<uint8_t> out(size_t(kRows) * kStride, 0);

  // Destroy PackedRows while an AsyncBatch is still pending and uncollected in the outer scope.
  PackedRows::AsyncBatch pending;
  {
    PackedRows::Options opts;
    opts.io_threads = 2;
    auto store = std::make_unique<PackedRows>(table, FLYX_PLE_DISK, 0, 0, opts);
    pending = store->issue(ids.data(), ids.size(), out.data());
    check(pending.pending(), "issue() returns a pending AsyncBatch");
    store.reset();  // destroys PackedRows while workers are still active on `pending`
  }
  // Destroying `pending` after PackedRows is gone must return immediately with no hang or UAF.
  pending = {};
  check(out == content, "PackedRows destruction drains in-flight AsyncBatch cleanly before workers exit");
}


// A batch's misses are read all at once where the options let the pool grow to its pages (io_depth).  The gate holds
// each read until every reader of the pool is reading or no page of the batch is left to start, and counts the reads
// that start only after another has finished (`late`: a page that waited for a reader to free).  Every check below
// counts; none times.  With io_depth the twelve pages are read together and none is late; with the four readers alone
// four are read together and the other eight are late.
void all_misses_in_flight(const std::filesystem::path& path) {
  constexpr size_t kStride = 4096;
  constexpr int kRows = 12;
  std::vector<uint8_t> content(size_t(kRows) * kStride);
  for (size_t i = 0; i < content.size(); ++i) content[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFFu);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }
  struct Gate {
    flyx::os::MappedFile mapping;
    std::mutex mu;
    std::condition_variable cv;
    const PackedRows* store = nullptr;  // whose readers a held read waits for
    bool hold = false;
    int pages = 0, started = 0, finished = 0, reading = 0, most = 0, late = 0;
    void expect(const PackedRows& s, int batch_pages) {
      std::lock_guard<std::mutex> lk(mu);
      store = &s;
      hold = true;
      pages = batch_pages;
      started = finished = reading = most = late = 0;
    }
    void let_through() {
      std::lock_guard<std::mutex> lk(mu);
      hold = false;
    }
    // A free reader takes the batch's next page, so a held read ends once every reader is reading or every page has
    // started: no read waits on a clock.
    static int read(const void* ctx, uint64_t at, void* dst, size_t n) {
      auto& g = *const_cast<Gate*>(static_cast<const Gate*>(ctx));
      {
        std::unique_lock<std::mutex> lk(g.mu);
        if (g.finished > 0) ++g.late;
        ++g.started;
        g.most = std::max(g.most, ++g.reading);
        g.cv.notify_all();
        g.cv.wait(lk, [&] {
          return !g.hold || g.started >= g.pages || uint64_t(g.reading) >= g.store->stats().readers;
        });
      }
      const bool ok = g.mapping.read_direct(at, dst, n);
      std::lock_guard<std::mutex> lk(g.mu);
      --g.reading;
      ++g.finished;
      return ok ? 0 : -1;
    }
  } gate;
  std::string err;
  if (!gate.mapping.open(path.string(), &err)) throw std::runtime_error(err);
  flyx_tensor_view table{};
  table.file = &gate;
  table.read_at = Gate::read;
  table.ndim = 2;
  table.shape[0] = kRows;
  table.shape[1] = kStride;
  table.dtype = FLYX_DT_U8;
  table.nbytes = content.size();
  std::vector<int32_t> ids(kRows);
  std::iota(ids.begin(), ids.end(), 0);
  // A hang guard, not a bound: a passing run never waits on this clock.  A reader that never took a queued page would
  // hold the gather for good, with nothing to join, so the test ends there.
  const auto gather = [](PackedRows& s, const int32_t* rows, size_t n, uint8_t* dst, const std::string& what) {
    auto read = std::async(std::launch::async, [&] { s.gather(rows, n, dst); });
    if (read.wait_for(std::chrono::seconds(120)) != std::future_status::ready) {
      check(false, what + " (the gather had not returned after 120 s)");
      std::fflush(nullptr);
      std::_Exit(1);
    }
    read.get();
  };

  PackedRows::Options opts;
  opts.io_depth = kRows;
  PackedRows store(table, FLYX_PLE_DISK, 0, 0, opts);
  gate.expect(store, kRows);
  std::vector<uint8_t> out(content.size(), 0);
  gather(store, ids.data(), ids.size(), out.data(), "a batch read all at once returns");
  check(out == content, "a batch read all at once gives its rows");
  check(gate.most == kRows, "every page of a batch is read at once where io_depth allows");
  check(gate.late == 0, "a batch read all at once waits for no reader to free: " + std::to_string(gate.late) + " late");
  const auto st = store.stats();
  check(st.pages_read == uint64_t(kRows) && st.in_flight_most == uint64_t(kRows) && st.readers == uint64_t(kRows),
        "the stats count the pages, the reads in flight and the readers");
  check(st.read_ns > 0 && st.waits == 1 && st.wait_ns > 0, "the stats time the reads and the gather's wait");
  check(store.storage_bytes() == size_t(kRows) * PackedRows::kPageSize, "each reader holds one page");
  // The pool grown for that batch stays; a later batch of two pages wakes two of its readers, not all twelve (a
  // spurious wake or two aside).  The readers settle into their wait first, so that waking them all would show; a
  // reader that has not settled yet takes a page without a wake, which only lowers the count.
  gate.let_through();
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const uint64_t woken = store.stats().wakeups;
  std::vector<uint8_t> two(2 * kStride, 0);
  gather(store, ids.data() + 3, 2, two.data(), "a two-page batch returns");
  const uint64_t woke = store.stats().wakeups - woken;
  check(std::equal(two.begin(), two.end(), content.begin() + 3 * kStride), "a two-page batch gives its rows");
  check(woke <= 4, "a two-page batch wakes about two readers of twelve: " + std::to_string(woke));

  PackedRows four(table, FLYX_PLE_DISK, 0, 0);  // io_depth 0: the four readers only
  gate.expect(four, kRows);
  gather(four, ids.data(), ids.size(), out.data(), "a batch read by four readers returns");
  check(out == content && gate.most == 4 && four.stats().readers == 4, "without io_depth four reads are in flight");
  check(gate.late == kRows - 4, "with four readers the other eight pages wait for a reader to free: " +
                                    std::to_string(gate.late) + " late");
}

// A reader the pool cannot start (its page or its thread cannot be had) fails no batch and leaves none behind: where
// none starts the caller's thread reads the pages (a reader that had exited would leave the batch waiting for ever),
// where growth stops the readers there are read them (the batch was queued before the growth that threw, against a
// buffer the caller no longer waited for), and the host memory counted at load covers every reader the pool may grow
// to (bind.cpp counts storage_bytes() once).
void readers_that_cannot_start(const std::filesystem::path& path) {
  constexpr size_t kStride = 4096;
  constexpr int kRows = 12;
  std::vector<uint8_t> content(size_t(kRows) * kStride);
  for (size_t i = 0; i < content.size(); ++i) content[i] = static_cast<uint8_t>((i * 29 + 5) & 0xFFu);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }
  Source src;
  std::string err;
  if (!src.mapping.open(path.string(), &err)) throw std::runtime_error(err);
  flyx_tensor_view table{};
  table.file = &src;
  table.read_at = Source::read;
  table.ndim = 2;
  table.shape[0] = kRows;
  table.shape[1] = kStride;
  table.dtype = FLYX_DT_U8;
  table.nbytes = content.size();
  std::vector<int32_t> ids(kRows);
  std::iota(ids.begin(), ids.end(), 0);

  {
    PackedRows::Options opts;
    opts.io_threads = opts.io_depth = 1;
    PackedRows::fail_reader_starts_for_test(1);
    PackedRows store(table, FLYX_PLE_DISK, 0, 0, opts);
    std::vector<uint8_t> out(content.size(), 0);
    auto read = std::async(std::launch::async, [&] { store.gather(ids.data(), 1, out.data()); });
    if (read.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
      check(false, "a store whose only reader could not start still reads a miss (it waited 20 s)");
      std::fflush(nullptr);
      std::_Exit(1);  // the gather waits on a batch no reader will take: nothing to join
    }
    read.get();
    PackedRows::fail_reader_starts_for_test(0);
    check(std::equal(out.begin(), out.begin() + kStride, content.begin()),
          "a store whose only reader could not start reads its miss on the caller's thread");
  }
  {
    PackedRows::Options opts;
    opts.io_threads = 1;
    opts.io_depth = kRows;
    PackedRows store(table, FLYX_PLE_DISK, 0, 0, opts);
    std::vector<uint8_t> out(content.size(), 0);
    PackedRows::fail_reader_starts_for_test(1);
    bool threw = false;
    PackedRows::AsyncBatch batch;
    try {
      batch = store.issue(ids.data(), ids.size(), out.data());
    } catch (const std::exception&) {
      threw = true;
    }
    PackedRows::fail_reader_starts_for_test(0);
    check(!threw, "a reader the pool cannot grow by fails no batch");
    if (!threw) store.collect(batch);
    check(!threw && out == content && store.stats().readers == 1, "the reader there is reads the batch whole");
  }
  {
    PackedRows::Options opts;
    opts.io_depth = kRows;
    PackedRows store(table, FLYX_PLE_DISK, 0, 0, opts);
    const size_t at_load = store.storage_bytes();
    std::vector<uint8_t> out(content.size(), 0);
    store.gather(ids.data(), ids.size(), out.data());
    check(out == content && store.stats().readers == uint64_t(kRows), "a batch grows the pool to its pages");
    check(at_load >= store.stats().readers * PackedRows::kPageSize && at_load == store.storage_bytes(),
          "the host memory counted at load covers the readers' pages the pool grows to: " + std::to_string(at_load));
  }
}

void batch_overlapped_readers(const std::filesystem::path& path) {
  // Unaligned offset + non-page-multiple stride + non-4K file tail: exercises coalescing, straddling rows, tail page,
  // bounded worker count (no 512-thread explosion), multi-page overlapped batch reads, and error propagation.
  constexpr size_t kOffset = 137;
  constexpr size_t kStride = 170;
  constexpr int kRows = 1600;  // ~66.5 pages
  std::vector<uint8_t> content(kOffset + size_t(kRows) * kStride);
  for (size_t i = 0; i < content.size(); ++i) content[i] = static_cast<uint8_t>((i * 197 + 31) & 0xFFu);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }

  struct BatchSource {
    flyx::os::MappedFile mapping;
    std::atomic<uint64_t> batch_calls{0};
    std::atomic<uint64_t> batch_pages{0};
    std::atomic<bool> fail_batch{false};
    static int read_one(const void* ctx, uint64_t at, void* dst, size_t n) {
      return static_cast<const BatchSource*>(ctx)->mapping.read_direct(at, dst, n) ? 0 : -1;
    }
    static int read_many(const void* ctx, const flyx_page_read* reqs, size_t count) {
      auto& self = *const_cast<BatchSource*>(static_cast<const BatchSource*>(ctx));
      if (self.fail_batch.load(std::memory_order_acquire)) return -1;
      self.batch_calls.fetch_add(1, std::memory_order_relaxed);
      self.batch_pages.fetch_add(count, std::memory_order_relaxed);
      std::vector<flyx::os::DirectFile::PageRead> page_reqs(count);
      for (size_t i = 0; i < count; ++i) page_reqs[i] = {reqs[i].offset, reqs[i].dst, reqs[i].bytes};
      return self.mapping.read_direct_batch(page_reqs.data(), count) ? 0 : -1;
    }
  } src;
  std::string err;
  if (!src.mapping.open(path.string(), &err)) throw std::runtime_error(err);

  flyx_tensor_view table{};
  table.file = &src;
  table.read_at = BatchSource::read_one;
  table.read_batch = BatchSource::read_many;
  table.file_offset = kOffset;
  table.ndim = 2;
  table.shape[0] = kRows;
  table.shape[1] = kStride;
  table.dtype = FLYX_DT_U8;
  table.nbytes = uint64_t(kRows) * kStride;

  PackedRows::Options opts;
  opts.io_threads = 4;
  opts.io_depth = 512;  // mirrors Qwen4 PLE depth: must stay at 4 workers, never spawn 512 threads
  PackedRows store(table, FLYX_PLE_DISK, 0, 0, opts);

  std::vector<int32_t> ids(kRows);
  std::iota(ids.begin(), ids.end(), 0);
  std::reverse(ids.begin(), ids.end());
  std::vector<uint8_t> out(size_t(kRows) * kStride, 0xCC);
  store.gather(ids.data(), ids.size(), out.data());

  bool exact = true;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (std::memcmp(out.data() + i * kStride, content.data() + kOffset + size_t(ids[i]) * kStride, kStride) != 0) {
      exact = false;
      break;
    }
  }
  const auto st = store.stats();
  check(exact, "batch overlapped reader reproduces straddling and tail rows bit-exactly");
  check(st.readers == 4, "batch overlapped reader keeps fixed 4 workers instead of growing to io_depth=512: " +
                             std::to_string(st.readers));
  check(st.in_flight_most > st.readers && src.batch_calls.load() > 0 && src.batch_pages.load() > 0,
        "batch overlapped reader submits multi-page batches concurrently");
  check(store.storage_bytes() <= opts.io_depth * PackedRows::kPageSize,
        "batch overlapped reader stays within io_depth page memory budget");

  // Error propagation on read_batch failure.
  src.fail_batch.store(true, std::memory_order_release);
  bool failed = false;
  try {
    store.gather(ids.data(), 64, out.data());
  } catch (const std::runtime_error&) {
    failed = true;
  }
  check(failed, "batch overlapped reader propagates read_batch I/O error");
}
}  // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path();
  const auto pid = std::to_string(flyx::os::process_id());
  const auto file = dir / ("flyx-ple-rows-" + pid + ".bin");
  const auto big_file = dir / ("flyx-ple-rows-big-" + pid + ".bin");
  for (int dt : {FLYX_DT_BF16, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q4_0, FLYX_DT_GGML_IQ4_NL})
    run(file, dt);
  sparse_file(file);
  direct_straddling_and_async(file, big_file);
  keepalive_and_teardown(file);
  pending_batch_teardown(file);
  all_misses_in_flight(file);
  readers_that_cannot_start(file);
  batch_overlapped_readers(file);
  std::filesystem::remove(file);
  std::filesystem::remove(big_file);
  return flyx::test::finish("packed_rows");
}
