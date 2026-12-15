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
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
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
  // Disk twice: with no row cache (hot bytes 0) and with one set of 8 ways.
  for (const auto [tier, hot] : {std::pair{FLYX_PLE_GPU, one_set_budget}, std::pair{FLYX_PLE_HOST, one_set_budget},
                                 std::pair{FLYX_PLE_DISK, uint64_t(0)}, std::pair{FLYX_PLE_DISK, one_set_budget}}) {
    src.clear_reads();
    PackedRows store(table, tier, hot, 0);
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
    if (tier == FLYX_PLE_DISK) {
      // Rows 0, 3, 6 all reside inside page 0 -> coalesced into a single 4 KiB page read.
      check(src.reads_sorted() == std::vector<uint64_t>({0}),
            "4 KiB page coalescing collapses same-page misses into one aligned read");
      check(store.stats().pages_read == 1 && store.stats().misses == 3,
            "stats count unique row misses and coalesced 4 KiB page reads");
    }
    if (tier == FLYX_PLE_DISK && hot == 0)
      check(store.cache_sets() == 0 && store.cache_capacity_rows() == 0, "disk with no hot bytes keeps no row cache");
    if (tier == FLYX_PLE_DISK && hot > 0) {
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
  PackedRows shared(concurrent, FLYX_PLE_DISK, 16 * stride + 1024, 0);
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
  PackedRows direct_store(direct_table, FLYX_PLE_DISK, 32 * kStride + 2048, 0, opts);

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

  PackedRows big_store(big_table, FLYX_PLE_DISK, 16 * kBigStride + 2048, 0, opts);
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

// A table read through read_batch (flyx_tensor_view, ABI 122): each reader keeps up to kBatchPages pages in flight in
// one call, adjacent pages one request; a batch past kBatchPages pages (the IOCP window on Windows) splits over the
// readers; the bytes match the buffered reads', with and without a row cache, and the pool's pages are counted at load.
struct BatchSource {
  flyx::os::MappedFile mapping;
  std::mutex mu;
  int calls = 0;
  size_t pages = 0, requests = 0, most_pages = 0;
  std::atomic<bool> fail{false};

  static int read(const void* ctx, uint64_t at, void* dst, size_t n) {
    return static_cast<const BatchSource*>(ctx)->mapping.read_direct(at, dst, n) ? 0 : -1;
  }
  static int read_batch(const void* ctx, const flyx_page_read* reqs, size_t count) {
    auto& self = *const_cast<BatchSource*>(static_cast<const BatchSource*>(ctx));
    size_t pages = 0;
    for (size_t i = 0; i < count; ++i) {
      if (reqs[i].offset % PackedRows::kPageSize || reqs[i].bytes % PackedRows::kPageSize || !reqs[i].bytes ||
          reqs[i].bytes > PackedRows::kMaxRunBytes)
        return -1;
      pages += reqs[i].bytes / PackedRows::kPageSize;
    }
    {
      std::lock_guard<std::mutex> lk(self.mu);
      ++self.calls;
      self.pages += pages;
      self.requests += count;
      self.most_pages = std::max(self.most_pages, pages);
    }
    if (self.fail.load(std::memory_order_acquire)) return -1;
    std::vector<flyx::os::DirectFile::PageRead> page_reads(count);
    for (size_t i = 0; i < count; ++i) page_reads[i] = {reqs[i].offset, reqs[i].dst, reqs[i].bytes};
    return self.mapping.read_direct_batch(page_reads.data(), count) ? 0 : -1;
  }
};

void batched_reads(const std::filesystem::path& path) {
  constexpr size_t kOffset = 137, kStride = 170;
  constexpr int kRows = 16000;  // 2.7 MB: 665 pages, the last one partly past the file's end
  std::vector<uint8_t> content(kOffset + size_t(kRows) * kStride);
  uint32_t rng = 0x2545F491u;
  for (auto& b : content) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    b = uint8_t(rng);
  }
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }
  BatchSource src;
  std::string err;
  if (!src.mapping.open(path.string(), &err)) throw std::runtime_error(err);
  flyx_tensor_view table{};
  table.file = &src;
  table.read_at = BatchSource::read;
  table.read_batch = BatchSource::read_batch;
  table.file_offset = kOffset;
  table.ndim = 2;
  table.shape[0] = kRows;
  table.shape[1] = kStride;
  table.dtype = FLYX_DT_U8;
  table.nbytes = uint64_t(kRows) * kStride;
  auto row = [&](int32_t id) { return content.data() + kOffset + size_t(id) * kStride; };

  // Every 11th row, the last too, and repeats: rows on nearly every page of the table, straddling pages.
  std::vector<int32_t> ids;
  for (int32_t id = 0; id < kRows; id += 11) ids.push_back(id);
  ids.push_back(kRows - 1);
  for (int i = 0; i < 64; ++i) ids.push_back(ids[size_t(i) * 7]);
  std::vector<uint64_t> pages;
  for (int32_t id : ids) {
    const uint64_t at = kOffset + uint64_t(id) * kStride;
    for (uint64_t p = at / PackedRows::kPageSize; p <= (at + kStride - 1) / PackedRows::kPageSize; ++p)
      pages.push_back(p);
  }
  std::sort(pages.begin(), pages.end());
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
  check(pages.size() > 300, "the batch reads more pages than one read_batch window: " + std::to_string(pages.size()));

  // The pool's pages the load counts (pool_pages_for) are the store's, with read_batch and without, inline or not.
  {
    auto single = table;
    single.read_batch = nullptr;
    for (const bool batch : {false, true}) {
      for (const size_t threads : {size_t(0), size_t(4)}) {
        for (const size_t depth : {size_t(0), size_t(256), size_t(1024)}) {
          PackedRows::Options opts;
          opts.io_threads = threads;
          opts.io_depth = depth;
          PackedRows store(batch ? table : single, FLYX_PLE_DISK, 0, 0, opts);
          const size_t want_readers = threads == 0 ? 0
                                      : !batch     ? std::max(depth, threads)
                                      : depth == 0 ? threads
                                                   : std::min(threads, (depth + 255) / 256);
          const std::string at = std::string(batch ? " (read_batch" : " (read_at") + ", io_threads " +
                                 std::to_string(threads) + ", io_depth " + std::to_string(depth) + ")";
          check(PackedRows::max_readers_for(batch, opts) == want_readers, "max_readers_for" + at);
          check(PackedRows::pool_pages_for(batch, opts) == store.worker_pool_pages() &&
                    store.worker_pool_pages() == want_readers * (batch ? PackedRows::kBatchPages : 1) &&
                    store.storage_bytes() == store.worker_pool_pages() * PackedRows::kPageSize,
                "pool_pages_for gives the store's pool pages" + at);
        }
      }
    }
  }

  for (const uint64_t hot : {uint64_t(0), uint64_t(1) << 20}) {
    for (const size_t depth : {size_t(0), size_t(256), size_t(1024)}) {
      PackedRows::Options opts;
      opts.io_depth = depth;
      PackedRows store(table, FLYX_PLE_DISK, hot, 0, opts);
      // io_depth 0: io_threads readers; else depth / kBatchPages of them, at most io_threads, at least one.
      const size_t readers = depth == 256 ? 1 : 4;
      check(store.pages_per_reader() == PackedRows::kBatchPages &&
                store.worker_pool_pages() == readers * PackedRows::kBatchPages,
            "a batch reader holds kBatchPages pages, the pool as many readers as io_depth's pages take");
      const size_t pool = store.worker_pool_pages() * PackedRows::kPageSize;
      check(hot ? store.storage_bytes() >= pool + store.cache_capacity_rows() * kStride &&
                      store.storage_bytes() <= pool + hot
                : store.storage_bytes() == pool,
            "storage_bytes counts the pool's pages and the row cache, at most its hot bytes");
      {
        std::lock_guard<std::mutex> lk(src.mu);
        src.calls = 0;
        src.pages = src.requests = src.most_pages = 0;
      }
      std::vector<uint8_t> out(ids.size() * kStride, 0xEE);
      store.gather(ids.data(), ids.size(), out.data());
      bool same = true;
      for (size_t i = 0; i < ids.size(); ++i) same = same && !std::memcmp(out.data() + i * kStride, row(ids[i]), kStride);
      const std::string at = " (hot " + std::to_string(hot) + ", io_depth " + std::to_string(depth) + ")";
      check(same, "read_batch gives every row's bytes in batch order" + at);
      const auto st = store.stats();
      check(st.pages_read == pages.size() && src.pages == pages.size(), "each page read once" + at);
      check(src.most_pages <= PackedRows::kBatchPages && src.calls >= int((pages.size() + 255) / 256),
            "no call reads past kBatchPages pages" + at);
      check(src.requests < src.pages, "adjacent pages go as one request" + at);
      check(st.readers == readers, "the pool grows to " + std::to_string(readers) + " readers" + at);
      // Again: with a row cache the rows it holds are not read.
      store.reset_stats();
      store.gather(ids.data(), ids.size(), out.data());
      same = true;
      for (size_t i = 0; i < ids.size(); ++i) same = same && !std::memcmp(out.data() + i * kStride, row(ids[i]), kStride);
      check(same, "a second gather gives the same rows" + at);
      if (hot)
        check(store.stats().hits > 0 && store.stats().pages_read < pages.size(), "the row cache serves hits" + at);
      else
        check(store.stats().hits == 0 && store.stats().pages_read == pages.size(), "no row cache: all read again" + at);
    }
  }
  {  // a failed read_batch fails the gather
    PackedRows store(table, FLYX_PLE_DISK, 0, 0);
    src.fail.store(true, std::memory_order_release);
    bool threw = false;
    std::vector<uint8_t> out(ids.size() * kStride);
    try {
      store.gather(ids.data(), ids.size(), out.data());
    } catch (const std::runtime_error&) {
      threw = true;
    }
    src.fail.store(false, std::memory_order_release);
    check(threw, "a failed read_batch propagates");
  }
  {  // concurrent batches of one store
    PackedRows::Options opts;
    opts.io_depth = 1024;
    PackedRows store(table, FLYX_PLE_DISK, 64 * 1024, 0, opts);
    std::vector<std::future<bool>> callers;
    for (int c = 0; c < 4; ++c)
      callers.push_back(std::async(std::launch::async, [&, c] {
        std::vector<int32_t> mine;
        for (int32_t id = c; id < kRows; id += 9) mine.push_back(id);
        std::vector<uint8_t> out(mine.size() * kStride);
        for (int round = 0; round < 3; ++round) {
          store.gather(mine.data(), mine.size(), out.data());
          for (size_t i = 0; i < mine.size(); ++i)
            if (std::memcmp(out.data() + i * kStride, row(mine[i]), kStride)) return false;
        }
        return true;
      }));
    for (auto& c : callers) check(c.get(), "concurrent read_batch gathers give their rows");
  }
  {  // inline (no readers): the caller reads kBatchPages pages a call
    PackedRows::Options opts;
    opts.io_threads = 0;
    PackedRows store(table, FLYX_PLE_DISK, 0, 0, opts);
    check(store.storage_bytes() == 0, "inline read_batch holds no pool pages");
    std::vector<uint8_t> out(ids.size() * kStride);
    store.gather(ids.data(), ids.size(), out.data());
    bool same = true;
    for (size_t i = 0; i < ids.size(); ++i) same = same && !std::memcmp(out.data() + i * kStride, row(ids[i]), kStride);
    check(same, "inline read_batch gives every row");
  }
}

// The default pool through read_batch (io_depth 0, four readers of kBatchPages pages): a batch of at most kBatchPages
// pages (a decode round's) is one read_batch call by one reader, a larger one (a long prompt's) splits evenly over as
// many readers as its kBatchPages-page chunks, all reading at once.  The gate holds each call until as many are reading
// as the batch should have at once, or every call of the batch has started: no check waits on a clock.
void batch_readers_split(const std::filesystem::path& path) {
  constexpr size_t kOffset = 137, kStride = 170;
  constexpr int kRows = 16000;  // 665 pages
  std::vector<uint8_t> content(kOffset + size_t(kRows) * kStride);
  for (size_t i = 0; i < content.size(); ++i) content[i] = uint8_t((i * 37 + 11) & 0xFF);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }
  struct Gate {
    flyx::os::MappedFile mapping;
    std::mutex mu;
    std::condition_variable cv;
    int calls = 0, reading = 0, most = 0, together = 1, expected_calls = 1;
    bool timed_out = false;
    void expect(int at_once, int n_calls) {
      std::lock_guard<std::mutex> lk(mu);
      calls = reading = most = 0;
      together = at_once;
      expected_calls = n_calls;
      timed_out = false;
    }
    static int read(const void* ctx, uint64_t at, void* dst, size_t n) {
      return static_cast<const Gate*>(ctx)->mapping.read_direct(at, dst, n) ? 0 : -1;
    }
    static int read_batch(const void* ctx, const flyx_page_read* reqs, size_t count) {
      auto& g = *const_cast<Gate*>(static_cast<const Gate*>(ctx));
      {
        std::unique_lock<std::mutex> lk(g.mu);
        ++g.calls;
        g.most = std::max(g.most, ++g.reading);
        g.cv.notify_all();
        // A hang guard, not a bound: a passing run never waits on this clock.
        if (!g.cv.wait_for(lk, std::chrono::seconds(30),
                           [&] { return g.reading >= g.together || g.calls >= g.expected_calls; }))
          g.timed_out = true;
      }
      std::vector<flyx::os::DirectFile::PageRead> page_reads(count);
      for (size_t i = 0; i < count; ++i) page_reads[i] = {reqs[i].offset, reqs[i].dst, reqs[i].bytes};
      const bool ok = g.mapping.read_direct_batch(page_reads.data(), count);
      std::lock_guard<std::mutex> lk(g.mu);
      --g.reading;
      return ok ? 0 : -1;
    }
  } gate;
  std::string err;
  if (!gate.mapping.open(path.string(), &err)) throw std::runtime_error(err);
  flyx_tensor_view table{};
  table.file = &gate;
  table.read_at = Gate::read;
  table.read_batch = Gate::read_batch;
  table.file_offset = kOffset;
  table.ndim = 2;
  table.shape[0] = kRows;
  table.shape[1] = kStride;
  table.dtype = FLYX_DT_U8;
  table.nbytes = uint64_t(kRows) * kStride;
  const auto pages_of = [&](int32_t first, int32_t end) {
    const uint64_t lo = (kOffset + uint64_t(first) * kStride) / PackedRows::kPageSize;
    const uint64_t hi = (kOffset + uint64_t(end) * kStride - 1) / PackedRows::kPageSize;
    return size_t(hi - lo + 1);
  };

  PackedRows store(table, FLYX_PLE_DISK, 0, 0);  // io_depth 0: four readers of kBatchPages pages
  check(store.stats().readers == 4 && store.worker_pool_pages() == 4 * PackedRows::kBatchPages,
        "the default read_batch pool keeps four readers");
  for (const int32_t end : {int32_t(40), int32_t(4000), kRows}) {
    const size_t n_pages = pages_of(0, end);
    const size_t wake = std::min<size_t>(4, (n_pages + PackedRows::kBatchPages - 1) / PackedRows::kBatchPages);
    const size_t chunk = (n_pages + wake - 1) / wake;
    const size_t calls = (n_pages + chunk - 1) / chunk;
    gate.expect(int(calls), int(calls));
    std::vector<int32_t> ids(static_cast<size_t>(end));
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<uint8_t> out(ids.size() * kStride, 0);
    store.gather(ids.data(), ids.size(), out.data());
    const std::string at = " (" + std::to_string(n_pages) + " pages)";
    check(std::equal(out.begin(), out.end(), content.begin() + kOffset), "a gather gives its rows" + at);
    std::lock_guard<std::mutex> lk(gate.mu);
    check(!gate.timed_out && gate.calls == int(calls) && gate.most == int(calls),
          "the batch is " + std::to_string(calls) + " read_batch calls, read at once" + at + ": " +
              std::to_string(gate.calls) + " calls, " + std::to_string(gate.most) + " at once");
    if (n_pages <= PackedRows::kBatchPages)
      check(gate.calls == 1, "a batch of at most kBatchPages pages wakes one reader" + at);
    else
      check(gate.calls > 1 && gate.most > 1, "a batch past kBatchPages pages splits over readers" + at);
  }
}

// A batch that misses more rows than the row cache holds (a long prompt's) leaves the cache as it was: the rows a
// decode round keeps hitting stay hits, read from no page, while each row of the batch still has its bytes.
void scan_resistance(const std::filesystem::path& path) {
  constexpr size_t kStride = 96;
  constexpr int kRows = 8192;
  std::vector<uint8_t> content(size_t(kRows) * kStride);
  for (size_t i = 0; i < content.size(); ++i) content[i] = uint8_t((i * 89 + 41) & 0xFF);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }
  for (const bool batch : {false, true}) {
    BatchSource src;
    std::string err;
    if (!src.mapping.open(path.string(), &err)) throw std::runtime_error(err);
    flyx_tensor_view table{};
    table.file = &src;
    table.read_at = BatchSource::read;
    table.read_batch = batch ? BatchSource::read_batch : nullptr;
    table.ndim = 2;
    table.shape[0] = kRows;
    table.shape[1] = kStride;
    table.dtype = FLYX_DT_U8;
    table.nbytes = content.size();
    const std::string how = batch ? " (read_batch)" : " (read_at)";
    // Four sets of eight ways (a set takes its ways' rows and its tags, under 256 bytes of them).
    PackedRows store(table, FLYX_PLE_DISK, 4 * (8 * kStride + 256), 0);
    const size_t capacity = store.cache_capacity_rows();
    check(store.cache_ways() == 8 && capacity >= 16, "the store keeps a small row cache" + how);
    const auto same = [&](const std::vector<int32_t>& ids, const std::vector<uint8_t>& out) {
      for (size_t i = 0; i < ids.size(); ++i)
        if (std::memcmp(out.data() + i * kStride, content.data() + size_t(ids[i]) * kStride, kStride)) return false;
      return true;
    };
    // The hot rows: half the cache, every set alike.
    std::vector<int32_t> hot(capacity / 2);
    std::iota(hot.begin(), hot.end(), 0);
    std::vector<uint8_t> hot_out(hot.size() * kStride);
    store.gather(hot.data(), hot.size(), hot_out.data());
    store.reset_stats();
    store.gather(hot.data(), hot.size(), hot_out.data());
    check(same(hot, hot_out) && store.stats().hits == hot.size() && store.stats().pages_read == 0,
          "the hot rows are cached" + how);
    // One batch of more misses than the cache holds, its rows out of order and some given twice.
    std::vector<int32_t> scan;
    for (int32_t id = kRows - 1; id >= int32_t(hot.size()); id -= 3) scan.push_back(id);
    for (size_t i = 0; i < 32; ++i) scan.push_back(scan[i * 5]);
    check(scan.size() > 2 * capacity, "the scan misses more rows than the cache holds" + how);
    std::vector<uint8_t> scan_out(scan.size() * kStride, 0xEE);
    store.reset_stats();
    store.gather(scan.data(), scan.size(), scan_out.data());
    check(same(scan, scan_out), "an oversized batch gives every row's bytes in batch order" + how);
    check(store.stats().misses > capacity && store.stats().hits == 0, "the scan's rows are all misses" + how);
    store.reset_stats();
    store.gather(hot.data(), hot.size(), hot_out.data());
    check(same(hot, hot_out) && store.stats().hits == hot.size() && store.stats().pages_read == 0,
          "the hot rows stay cached through an oversized batch" + how);
    // The same scan's rows were not kept: read again.
    store.reset_stats();
    store.gather(scan.data(), 8, scan_out.data());
    check(store.stats().hits == 0 && store.stats().pages_read > 0, "an oversized batch's rows are not cached" + how);
    // A batch the cache holds is kept as before.
    store.reset_stats();
    store.gather(scan.data(), 8, scan_out.data());
    check(store.stats().hits == 8 && store.stats().pages_read == 0, "a batch within the cache is cached" + how);
    // The same through issue_unique (a prompt's compact plan): an oversized plan leaves the hot rows cached.
    const auto plan = store.plan_compact(scan.data(), scan.size());
    std::vector<uint8_t> unique(plan.unique_bytes(), 0);
    auto pending = store.issue_unique(plan.unique_ids.data(), plan.unique_ids.size(), unique.data());
    store.collect(pending);
    bool mapped = true;
    for (size_t i = 0; i < scan.size(); ++i)
      mapped = mapped && !std::memcmp(unique.data() + size_t(plan.local_ids[i]) * kStride,
                                      content.data() + size_t(scan[i]) * kStride, kStride);
    check(mapped, "an oversized issue_unique gives every row" + how);
    store.reset_stats();
    store.gather(hot.data(), hot.size(), hot_out.data());
    check(store.stats().hits == hot.size() && store.stats().pages_read == 0,
          "the hot rows stay cached through an oversized issue_unique" + how);
  }
}

// plan_compact and issue_unique: a batch's rows once each, read in one batch, the slots mapped onto them.
void compact_batches(const std::filesystem::path& path) {
  constexpr size_t kStride = 96;
  constexpr int kRows = 4096;
  std::vector<uint8_t> content(size_t(kRows) * kStride);
  for (size_t i = 0; i < content.size(); ++i) content[i] = uint8_t((i * 151 + 3) & 0xFF);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }
  for (const bool batch : {false, true}) {
    BatchSource src;
    std::string err;
    if (!src.mapping.open(path.string(), &err)) throw std::runtime_error(err);
    flyx_tensor_view table{};
    table.file = &src;
    table.read_at = BatchSource::read;
    table.read_batch = batch ? BatchSource::read_batch : nullptr;
    table.data = src.mapping.data();
    table.ndim = 2;
    table.shape[0] = kRows;
    table.shape[1] = kStride;
    table.dtype = FLYX_DT_U8;
    table.nbytes = content.size();
    const std::string how = batch ? " (read_batch)" : " (read_at)";
    for (const int tier : {int(FLYX_PLE_HOST), int(FLYX_PLE_DISK)}) {
      PackedRows store(table, tier, 64 * 1024, 0);
      const int32_t ids[] = {900, 5, 4095, 5, 900, 17, 0, 4095, 17, 2048};
      const auto plan = store.plan_compact(ids, std::size(ids));
      check(plan.unique_ids == std::vector<int32_t>({0, 5, 17, 900, 2048, 4095}) && plan.stride == kStride &&
                plan.unique_bytes() == 6 * kStride,
            "plan_compact keeps each row once, ascending" + how);
      bool mapped = plan.local_ids.size() == std::size(ids);
      for (size_t i = 0; mapped && i < std::size(ids); ++i)
        mapped = plan.unique_ids[size_t(plan.local_ids[i])] == ids[i];
      check(mapped, "local_ids map every slot onto its row" + how);
      std::vector<uint8_t> unique(plan.unique_bytes(), 0xAB);
      auto pending = store.issue_unique(plan.unique_ids.data(), plan.unique_ids.size(), unique.data());
      check(pending.pending() == (tier == FLYX_PLE_DISK), "issue_unique reads off the host only where on disk" + how);
      store.collect(pending);
      bool same = true;
      for (size_t i = 0; i < std::size(ids); ++i)
        same = same && !std::memcmp(unique.data() + size_t(plan.local_ids[i]) * kStride,
                                    content.data() + size_t(ids[i]) * kStride, kStride);
      check(same, "issue_unique gives each unique row" + how);
      if (tier == FLYX_PLE_DISK) {
        check(store.stats().misses == 6 && store.stats().hits == 0 && store.stats().batches == 1,
              "issue_unique: one batch, each unique row a miss" + how);
        // The same rows again come from the row cache, with no read.
        store.reset_stats();
        std::vector<uint8_t> again(plan.unique_bytes(), 0);
        auto hit = store.issue_unique(plan.unique_ids.data(), plan.unique_ids.size(), again.data());
        check(!hit.pending() && again == unique && store.stats().hits == 6 && store.stats().pages_read == 0,
              "issue_unique serves cached rows with no read" + how);
        // Rows given twice and out of order are still each read once.
        const int32_t messy[] = {3000, 12, 3000, 12};
        std::vector<uint8_t> out(4 * kStride);
        store.reset_stats();
        auto b = store.issue_unique(messy, 4, out.data());
        store.collect(b);
        check(store.stats().misses == 2 && !std::memcmp(out.data(), content.data() + 3000 * kStride, kStride) &&
                  !std::memcmp(out.data() + 3 * kStride, content.data() + 12 * kStride, kStride),
              "issue_unique reads a repeated row once and fills every slot" + how);
        // Ascending with rows given twice in a row: each read once, every slot filled.
        const int32_t sorted_dups[] = {7, 7, 300, 301, 301, 301, 3500};
        std::vector<uint8_t> dups(std::size(sorted_dups) * kStride, 0);
        store.reset_stats();
        auto d = store.issue_unique(sorted_dups, std::size(sorted_dups), dups.data());
        store.collect(d);
        bool dups_same = true;
        for (size_t i = 0; i < std::size(sorted_dups); ++i)
          dups_same = dups_same && !std::memcmp(dups.data() + i * kStride,
                                                content.data() + size_t(sorted_dups[i]) * kStride, kStride);
        check(dups_same && store.stats().misses == 4 && store.stats().hits == 0,
              "ascending rows given twice in a row are read once and fill every slot" + how);
      }
      bool threw = false;
      const int32_t bad[] = {1, kRows};
      try {
        (void)store.plan_compact(bad, 2);
      } catch (const std::runtime_error& e) {
        threw = std::string(e.what()) == "PLE: row outside table";
      }
      check(threw, "plan_compact refuses a row outside the table" + how);
      check(store.plan_compact(ids, 0).unique_ids.empty(), "an empty batch plans nothing" + how);
      // A large random batch (many repeats) against sort, unique and binary search.
      std::vector<int32_t> random(5000);
      uint32_t rng = 0xA5A5F00Du;
      for (auto& id : random) {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        id = int32_t(rng % 1500u);
      }
      std::vector<int32_t> want = random;
      std::sort(want.begin(), want.end());
      want.erase(std::unique(want.begin(), want.end()), want.end());
      const auto big = store.plan_compact(random.data(), random.size());
      bool big_ok = big.unique_ids == want && big.local_ids.size() == random.size();
      for (size_t i = 0; big_ok && i < random.size(); ++i)
        big_ok = big.local_ids[i] ==
                 int32_t(std::lower_bound(want.begin(), want.end(), random[i]) - want.begin());
      check(big_ok, "plan_compact of a large batch matches sort, unique and binary search" + how);
      const int32_t single[] = {42};
      const auto one = store.plan_compact(single, 1);
      check(one.unique_ids == std::vector<int32_t>({42}) && one.local_ids == std::vector<int32_t>({0}),
            "plan_compact of one row" + how);
      threw = false;
      const int32_t negative[] = {3, -1};
      try {
        (void)store.plan_compact(negative, 2);
      } catch (const std::runtime_error& e) {
        threw = std::string(e.what()) == "PLE: row outside table";
      }
      check(threw, "plan_compact refuses a negative row" + how);
    }
  }
}

// plan_compact_slices' invariants for a batch `ids` cut at `ends` (slot ends): each row once, in the first slice that
// uses it, a slice's rows ascending, every slot onto its row among its slice's and the earlier slices' rows.
bool sliced_plan_holds(const std::vector<int32_t>& ids, const std::vector<size_t>& ends,
                       const PackedRows::SlicedCompactPlan& plan) {
  const size_t S = ends.size();
  if (plan.slices() != S || plan.slice_offsets.front() != 0 || plan.slice_offsets.back() != plan.unique_ids.size() ||
      plan.local_ids.size() != ids.size())
    return false;
  std::vector<int32_t> want = ids, got = plan.unique_ids;
  std::sort(want.begin(), want.end());
  want.erase(std::unique(want.begin(), want.end()), want.end());
  std::sort(got.begin(), got.end());
  if (got != want) return false;  // every row, once
  std::vector<size_t> first_slice(want.size(), SIZE_MAX);
  for (size_t s = 0, i = 0; s < S; ++s)
    for (; i < ends[s]; ++i) {
      const size_t r = size_t(std::lower_bound(want.begin(), want.end(), ids[i]) - want.begin());
      first_slice[r] = std::min(first_slice[r], s);
      const int32_t local = plan.local_ids[i];
      if (local < 0 || size_t(local) >= plan.slice_offsets[s + 1] || plan.unique_ids[size_t(local)] != ids[i])
        return false;  // the slot onto its row, among slices 0 .. s
    }
  for (size_t s = 0; s < S; ++s) {
    const auto lo = plan.unique_ids.begin() + std::ptrdiff_t(plan.slice_offsets[s]);
    const auto hi = plan.unique_ids.begin() + std::ptrdiff_t(plan.slice_offsets[s + 1]);
    if (!std::is_sorted(lo, hi) || std::adjacent_find(lo, hi) != hi) return false;
    for (auto it = lo; it != hi; ++it)
      if (first_slice[size_t(std::lower_bound(want.begin(), want.end(), *it) - want.begin())] != s) return false;
  }
  return true;
}

// A table whose reads of pages outside `open_pages` wait until `opened` (a later slice's, held back while the first
// is collected), counting every read.
struct GateSource {
  flyx::os::MappedFile mapping;
  std::mutex mu;
  std::condition_variable cv;
  bool opened = false;
  std::vector<uint64_t> open_pages;  // sorted page offsets read at once
  std::atomic<size_t> reads{0};

  bool wait_for(uint64_t at) {
    reads.fetch_add(1);
    if (std::binary_search(open_pages.begin(), open_pages.end(), at)) return true;
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::seconds(30), [&] { return opened; });
  }
  void open() {
    {
      std::lock_guard<std::mutex> lk(mu);
      opened = true;
    }
    cv.notify_all();
  }
  static int read(const void* ctx, uint64_t at, void* dst, size_t n) {
    auto& self = *const_cast<GateSource*>(static_cast<const GateSource*>(ctx));
    if (!self.wait_for(at)) return -1;
    return self.mapping.read_direct(at, dst, n) ? 0 : -1;
  }
  static int read_batch(const void* ctx, const flyx_page_read* reqs, size_t count) {
    auto& self = *const_cast<GateSource*>(static_cast<const GateSource*>(ctx));
    for (size_t i = 0; i < count; ++i)
      for (uint64_t at = reqs[i].offset; at < reqs[i].offset + reqs[i].bytes; at += PackedRows::kPageSize)
        if (!self.wait_for(at)) return -1;
    std::vector<flyx::os::DirectFile::PageRead> page_reads(count);
    for (size_t i = 0; i < count; ++i) page_reads[i] = {reqs[i].offset, reqs[i].dst, reqs[i].bytes};
    return self.mapping.read_direct_batch(page_reads.data(), count) ? 0 : -1;
  }
};

// plan_compact_slices and issue_unique_slices: a batch cut into slices (a layer-major pass's sub-passes), each row
// read once, slice by slice, a slice's rows there once it and the slices before it are collected (collect_slices).
void sliced_batches(const std::filesystem::path& path) {
  constexpr size_t kStride = 96;  // 42 rows a page: rows of different slices share pages
  constexpr int kRows = 20000;
  std::vector<uint8_t> content(size_t(kRows) * kStride);
  for (size_t i = 0; i < content.size(); ++i) content[i] = uint8_t((i * 167 + 11) & 0xFF);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }
  uint32_t rng = 0x1234ABCDu;
  const auto next = [&rng] {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };
  // 4 slices of a 6-head pass of 2,048 rows: the second empty; rows reused across slices (a range shared by all,
  // rows first seen in slice 0 and used again in 1..3, rows anywhere in the table only past slice 0).
  constexpr size_t kHeads = 6, kPassRows = 2048, n = kHeads * kPassRows;
  const std::vector<size_t> ends = {kHeads * 512, kHeads * 512, kHeads * 1536, n};
  std::vector<int32_t> ids(n);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t r = next();
    ids[i] = r % 4 == 0                    ? int32_t(r % 300u)
             : r % 4 == 1 && i >= ends[0] ? int32_t(r % uint32_t(kRows))
                                           : int32_t(5000 + i % 7000);
  }

  BatchSource src;  // for the table view's geometry and mapped data
  std::string err;
  if (!src.mapping.open(path.string(), &err)) throw std::runtime_error(err);
  flyx_tensor_view table{};
  table.file = &src;
  table.read_at = BatchSource::read;
  table.data = src.mapping.data();
  table.ndim = 2;
  table.shape[0] = kRows;
  table.shape[1] = kStride;
  table.dtype = FLYX_DT_U8;
  table.nbytes = content.size();
  const auto row_of = [&](size_t id) { return content.data() + id * kStride; };

  {  // the plan
    PackedRows store(table, FLYX_PLE_DISK, 0, 0);
    const auto plan = store.plan_compact_slices(ids.data(), n, ends.data(), ends.size());
    check(sliced_plan_holds(ids, ends, plan), "plan_compact_slices: each row once, in its first slice, ascending");
    check(plan.slice_offsets[1] == plan.slice_offsets[2], "an empty slice holds no row");
    check(plan.stride == kStride && plan.unique_bytes() == plan.unique_ids.size() * kStride,
          "a sliced plan's stride is the table's");
    const auto whole = store.plan_compact(ids.data(), n);
    check(plan.unique_ids.size() == whole.unique_ids.size(), "slicing reads no row twice: as many rows as one batch");
    const size_t all = n;
    const auto one = store.plan_compact_slices(ids.data(), n, &all, 1);
    check(one.unique_ids == whole.unique_ids && one.local_ids == whole.local_ids &&
              one.slice_offsets == std::vector<size_t>({0, whole.unique_ids.size()}),
          "one slice is plan_compact's plan");
    const auto none = store.plan_compact_slices(ids.data(), 0, nullptr, 0);
    check(none.unique_ids.empty() && none.slice_offsets == std::vector<size_t>({0, 0}), "an empty batch plans nothing");
    const std::vector<size_t> zeros = {0, 0, 0};
    const auto empty = store.plan_compact_slices(ids.data(), 0, zeros.data(), zeros.size());
    check(empty.unique_ids.empty() && empty.slice_offsets == std::vector<size_t>({0, 0, 0, 0}),
          "an empty batch of empty slices plans nothing");
    // Every slot in the last slice (the earlier ones empty), and every slot in the first.
    const std::vector<size_t> last = {0, 0, n}, first = {n, n, n};
    check(sliced_plan_holds(ids, last, store.plan_compact_slices(ids.data(), n, last.data(), 3)) &&
              sliced_plan_holds(ids, first, store.plan_compact_slices(ids.data(), n, first.data(), 3)),
          "slices of all and nothing");
    bool threw = false;
    const std::vector<size_t> descending = {n / 2, n / 4, n};
    try {
      (void)store.plan_compact_slices(ids.data(), n, descending.data(), 3);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "plan_compact_slices refuses ends that descend");
    threw = false;
    const std::vector<size_t> short_ends = {n / 2, n - 1};
    try {
      (void)store.plan_compact_slices(ids.data(), n, short_ends.data(), 2);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "plan_compact_slices refuses slices that do not end the batch");
    threw = false;
    std::vector<int32_t> bad = ids;
    bad[n - 1] = kRows;
    try {
      (void)store.plan_compact_slices(bad.data(), n, ends.data(), ends.size());
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()) == "PLE: row outside table";
    }
    check(threw, "plan_compact_slices refuses a row outside the table");
    // A large batch: 65,536 slots in 8 slices of a table's every row.
    std::vector<int32_t> big(65536);
    for (auto& id : big) id = int32_t(next() % uint32_t(kRows));
    std::vector<size_t> big_ends;
    for (size_t s = 1; s <= 8; ++s) big_ends.push_back(big.size() * s / 8);
    check(sliced_plan_holds(big, big_ends, store.plan_compact_slices(big.data(), big.size(), big_ends.data(), 8)),
          "plan_compact_slices of 65,536 slots in 8 slices");
    const auto big_whole = store.plan_compact(big.data(), big.size());
    const auto big_one = store.plan_compact_slices(big.data(), big.size(), nullptr, 0);
    check(big_one.unique_ids == big_whole.unique_ids && big_one.local_ids == big_whole.local_ids,
          "no slices: plan_compact's plan of the whole batch");
  }

  // The rows read slice by slice match one batch's, byte for byte, with every page read once, on every tier.
  for (const bool batch : {false, true}) {
    table.read_batch = batch ? BatchSource::read_batch : nullptr;
    const std::string how = batch ? " (read_batch)" : " (read_at)";
    for (const auto [tier, hot] :
         {std::pair{int(FLYX_PLE_HOST), uint64_t(0)}, std::pair{int(FLYX_PLE_DISK), uint64_t(0)},
          std::pair{int(FLYX_PLE_DISK), uint64_t(64 * 1024)},
          std::pair{int(FLYX_PLE_DISK), uint64_t(16 * 1024 * 1024)}}) {
      for (const size_t io_threads : {size_t(0), size_t(4)}) {
        PackedRows::Options opts;
        opts.io_threads = io_threads;
        const std::string what = how + " tier " + std::to_string(tier) + " hot " + std::to_string(hot) + " readers " +
                                 std::to_string(io_threads);
        PackedRows whole_store(table, tier, hot, 0, opts);
        const auto whole = whole_store.plan_compact(ids.data(), n);
        std::vector<uint8_t> whole_rows(whole.unique_bytes());
        auto wb = whole_store.issue_unique(whole.unique_ids.data(), whole.unique_ids.size(), whole_rows.data());
        whole_store.collect(wb);

        PackedRows store(table, tier, hot, 0, opts);
        const auto plan = store.plan_compact_slices(ids.data(), n, ends.data(), ends.size());
        std::vector<uint8_t> rows(plan.unique_bytes(), 0xCD);
        auto b = store.issue_unique_slices(plan, rows.data());
        bool same = true;
        for (size_t k = 1; k <= ends.size(); ++k) {
          store.collect_slices(b, k);
          for (size_t i = k == 1 ? 0 : ends[k - 2]; i < ends[k - 1]; ++i)
            same = same && !std::memcmp(rows.data() + size_t(plan.local_ids[i]) * kStride, row_of(size_t(ids[i])),
                                        kStride) &&
                   !std::memcmp(rows.data() + size_t(plan.local_ids[i]) * kStride,
                                whole_rows.data() + size_t(whole.local_ids[i]) * kStride, kStride);
        }
        check(same, "each slice's rows are there once it is collected, as one batch's" + what);
        check(!b.pending(), "the last slice collected ends the batch" + what);
        if (tier == FLYX_PLE_DISK) {
          const auto ws = whole_store.stats(), ss = store.stats();
          check(ss.pages_read == ws.pages_read && ss.misses == ws.misses && ss.hits == ws.hits && ss.batches == 1,
                "a sliced batch reads the pages of one batch, each once: " + std::to_string(ss.pages_read) + " vs " +
                    std::to_string(ws.pages_read) + what);
          if (hot > 0) {  // the row cache took the rows one batch's would (all, or none past its capacity)
            store.reset_stats();
            whole_store.reset_stats();
            std::vector<uint8_t> again(whole.unique_bytes()), again_whole(whole.unique_bytes());
            auto a = store.issue_unique(whole.unique_ids.data(), whole.unique_ids.size(), again.data());
            store.collect(a);
            auto aw = whole_store.issue_unique(whole.unique_ids.data(), whole.unique_ids.size(), again_whole.data());
            whole_store.collect(aw);
            check(store.stats().hits == whole_store.stats().hits &&
                      (hot < 1024 * 1024 || store.stats().hits == whole.unique_ids.size()),
                  "a sliced batch fills the row cache as one batch does: " + std::to_string(store.stats().hits) +
                      " hits" + what);
            check(again == again_whole && again == whole_rows, "rows from the row cache match the rows read" + what);
          }
        }
      }
    }
  }
  table.read_batch = nullptr;

  // Slice 0 is collected while the later slices' reads are held back, and a batch dropped then gives up the pages no
  // reader has started.
  for (const bool batch : {false, true}) {
    const std::string how = batch ? " (read_batch)" : " (read_at)";
    GateSource gate;
    if (!gate.mapping.open(path.string(), &err)) throw std::runtime_error(err);
    flyx_tensor_view gated = table;
    gated.file = &gate;
    gated.read_at = GateSource::read;
    gated.read_batch = batch ? GateSource::read_batch : nullptr;
    PackedRows::Options opts;
    opts.io_threads = 4;
    PackedRows store(gated, FLYX_PLE_DISK, 0, 0, opts);
    // More later-slice units than the 4 readers can hold in flight at once: under read_batch each non-empty slice
    // splits into 2 units here, so 4 non-empty later slices give 8 units > 4 readers, leaving unstarted pages even
    // when all 4 newly started readers enter worker_loop and claim a unit before sleeping.
    const std::vector<size_t> gate_ends = {kHeads * 512,  kHeads * 512,  kHeads * 896,
                                           kHeads * 1280, kHeads * 1664, n};
    const auto plan = store.plan_compact_slices(ids.data(), n, gate_ends.data(), gate_ends.size());
    for (size_t u = 0; u < plan.slice_offsets[1]; ++u) {
      const uint64_t at = uint64_t(plan.unique_ids[u]) * kStride;
      for (uint64_t p = at / PackedRows::kPageSize; p <= (at + kStride - 1) / PackedRows::kPageSize; ++p)
        gate.open_pages.push_back(p * PackedRows::kPageSize);
    }
    std::sort(gate.open_pages.begin(), gate.open_pages.end());
    gate.open_pages.erase(std::unique(gate.open_pages.begin(), gate.open_pages.end()), gate.open_pages.end());
    size_t all_pages = 0;
    {
      std::vector<uint64_t> pages;
      for (const int32_t id : plan.unique_ids) {
        const uint64_t at = uint64_t(id) * kStride;
        for (uint64_t p = at / PackedRows::kPageSize; p <= (at + kStride - 1) / PackedRows::kPageSize; ++p)
          pages.push_back(p);
      }
      std::sort(pages.begin(), pages.end());
      all_pages = size_t(std::unique(pages.begin(), pages.end()) - pages.begin());
    }
    check(all_pages > gate.open_pages.size() + 64, "the later slices hold pages of their own" + how);

    auto rows = std::make_unique<std::vector<uint8_t>>(plan.unique_bytes(), 0xCD);
    auto b = store.issue_unique_slices(plan, rows->data());
    auto first = std::async(std::launch::async, [&] { store.collect_slices(b, 1); });
    if (first.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
      check(false, "slice 0 is collected while the later slices' reads are held back (it waited 20 s)" + how);
      std::fflush(nullptr);
      std::_Exit(1);  // readers held in the gate: nothing to join
    }
    first.get();
    bool same = true;
    for (size_t i = 0; i < ends[0]; ++i)
      same = same &&
             !std::memcmp(rows->data() + size_t(plan.local_ids[i]) * kStride, row_of(size_t(ids[i])), kStride);
    check(same && b.pending(), "slice 0's rows are there before any later slice is read" + how);
    // Dropping the batch: the readers held in the gate finish their reads; no page is read after.
    const size_t held = batch ? 4 * PackedRows::kBatchPages : 4;  // at most a unit a reader in flight
    const uint64_t cancelled_before = PackedRows::cancelled_batches_for_test();
    auto drop = std::async(std::launch::async, [&] { b = {}; });
    const auto cancel_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (PackedRows::cancelled_batches_for_test() == cancelled_before &&
           std::chrono::steady_clock::now() < cancel_deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(PackedRows::cancelled_batches_for_test() > cancelled_before,
          "a dropped batch marks itself cancelled before the gate opens" + how);
    gate.open();
    if (drop.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
      check(false, "a dropped batch returns once the reads in flight do (it waited 20 s)" + how);
      std::fflush(nullptr);
      std::_Exit(1);
    }
    drop.get();
    rows.reset();  // the destination freed once the drop returned: no reader writes it after
    check(gate.reads.load() <= gate.open_pages.size() + held && gate.reads.load() < all_pages,
          "a dropped batch reads no page no reader had started: " + std::to_string(gate.reads.load()) + " of " +
              std::to_string(all_pages) + how);
    // The store reads on after a dropped batch.
    std::vector<uint8_t> again(plan.unique_bytes());
    auto a = store.issue_unique_slices(plan, again.data());
    store.collect(a);
    bool all_same = true;
    for (size_t i = 0; i < n; ++i)
      all_same = all_same && !std::memcmp(again.data() + size_t(plan.local_ids[i]) * kStride, row_of(size_t(ids[i])),
                                          kStride);
    check(all_same, "the store reads a sliced batch whole after one was dropped" + how);
  }

  {  // A failed read fails the batch: its collect throws, and it is dropped cleanly.
    BatchSource failing;
    if (!failing.mapping.open(path.string(), &err)) throw std::runtime_error(err);
    flyx_tensor_view t = table;
    t.file = &failing;
    t.read_at = BatchSource::read;
    t.read_batch = BatchSource::read_batch;
    PackedRows store(t, FLYX_PLE_DISK, 0, 0);
    const auto plan = store.plan_compact_slices(ids.data(), n, ends.data(), ends.size());
    std::vector<uint8_t> rows(plan.unique_bytes());
    failing.fail.store(true);
    auto b = store.issue_unique_slices(plan, rows.data());
    bool threw = false;
    try {
      store.collect_slices(b, 1);
      store.collect(b);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "a failed read fails a sliced batch's collect");
  }

  {  // A prompt's batch: 196,608 slots (32,768 rows of 6 heads) of a 2^24-row table in 4 slices, planned in time.
    flyx_tensor_view huge{};
    huge.file = &src;
    huge.read_at = BatchSource::read;
    huge.ndim = 2;
    huge.shape[0] = int64_t(1) << 24;
    huge.shape[1] = 72;
    huge.dtype = FLYX_DT_U8;
    huge.nbytes = uint64_t(huge.shape[0]) * 72;
    PackedRows store(huge, FLYX_PLE_DISK, 0, 0);
    std::vector<int32_t> prompt(196608);
    for (auto& id : prompt) id = int32_t(next() & ((1u << 24) - 1));
    const std::vector<size_t> quarters = {49152, 98304, 147456, 196608};
    const auto t0 = std::chrono::steady_clock::now();
    const auto plan = store.plan_compact_slices(prompt.data(), prompt.size(), quarters.data(), 4);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const auto t1 = std::chrono::steady_clock::now();
    const auto whole = store.plan_compact(prompt.data(), prompt.size());
    const double whole_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    std::printf("packed_rows: plan_compact_slices of 196,608 slots in 4 slices %.2f ms (plan_compact %.2f ms)\n", ms,
                whole_ms);
    check(sliced_plan_holds(prompt, quarters, plan) && plan.unique_ids.size() == whole.unique_ids.size(),
          "plan_compact_slices of a 32K prompt's 196,608 slots");
    const size_t all = prompt.size();
    const auto one = store.plan_compact_slices(prompt.data(), prompt.size(), &all, 1);
    check(one.unique_ids == whole.unique_ids && one.local_ids == whole.local_ids,
          "one slice of a 32K prompt: plan_compact's plan");
  }
}

// ABI 125 early PLE prefetch slicing: 2048-row refined slices collected at arbitrary larger sub-pass boundaries
// (4096, 8192, 16384, and non-2048-multiple cut boundaries) produce bit-identical gathered rows to coarse sub-pass
// slices, read every 4 KiB page once, overlap later slices behind early sub-passes, and cancel cleanly on early drop.
void refined_early_slices(const std::filesystem::path& path) {
  constexpr size_t kStride = 96;
  constexpr int kTableRows = 20000;
  constexpr size_t kHeads = 6;
  constexpr size_t kPassRows = 16384;
  constexpr size_t kEarlySliceRows = 2048;
  constexpr size_t kSlots = kPassRows * kHeads;

  std::vector<uint8_t> content(size_t(kTableRows) * kStride);
  for (size_t i = 0; i < content.size(); ++i) content[i] = uint8_t((i * 193 + 29) & 0xFF);
  {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(reinterpret_cast<const char*>(content.data()), std::streamsize(content.size()));
  }

  uint32_t rng = 0x51A7E204u;
  const auto next = [&rng] {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };
  std::vector<int32_t> ids(kSlots);
  for (size_t i = 0; i < kSlots; ++i) {
    const uint32_t r = next();
    // Mix shared hot rows across all slices with early-slice rows [0, 10000) and late-slice rows [10000, 20000)
    // so slices 2..7 always hold pages of their own while still sharing many rows and pages with slices 0..1.
    ids[i] = (r % 5 == 0)                 ? int32_t(r % 256u)
             : (i < 4096 * kHeads)        ? int32_t(r % 10000u)
             : (r % 3 == 0)               ? int32_t(r % 10000u)
                                          : int32_t(10000u + (r % 10000u));
  }

  std::vector<size_t> refined_slot_ends;
  std::vector<int64_t> refined_row_ends;
  for (size_t e = kEarlySliceRows; e < kPassRows; e += kEarlySliceRows) {
    refined_slot_ends.push_back(e * kHeads);
    refined_row_ends.push_back(int64_t(e));
  }
  refined_slot_ends.push_back(kSlots);
  refined_row_ends.push_back(int64_t(kPassRows));

  BatchSource src;
  std::string err;
  if (!src.mapping.open(path.string(), &err)) throw std::runtime_error(err);
  flyx_tensor_view table{};
  table.file = &src;
  table.read_at = BatchSource::read;
  table.data = src.mapping.data();
  table.ndim = 2;
  table.shape[0] = kTableRows;
  table.shape[1] = kStride;
  table.dtype = FLYX_DT_U8;
  table.nbytes = content.size();
  const auto row_of = [&](size_t id) { return content.data() + id * kStride; };

  // Mirror PlePrefetcher::materialize()'s slice selection for a sub-pass ending at row `end_row`.
  const auto need_slices = [&](int64_t end_row) {
    size_t need = 1;
    while (need < refined_row_ends.size() && refined_row_ends[need - 1] < end_row) ++need;
    return need;
  };

  for (const bool batch : {false, true}) {
    table.read_batch = batch ? BatchSource::read_batch : nullptr;
    const std::string how = batch ? " (read_batch)" : " (read_at)";
    for (const uint64_t hot : {uint64_t(0), uint64_t(64 * 1024)}) {
      // Compare 2048-row refined slices against coarse sub-pass slices at 4096, 8192, and 16384 rows.
      for (const size_t sub_rows : {size_t(4096), size_t(8192), size_t(16384)}) {
        std::vector<size_t> coarse_ends;
        for (size_t e = sub_rows; e < kPassRows; e += sub_rows) coarse_ends.push_back(e * kHeads);
        coarse_ends.push_back(kSlots);

        PackedRows coarse_store(table, FLYX_PLE_DISK, hot, 0);
        const auto coarse_plan =
            coarse_store.plan_compact_slices(ids.data(), kSlots, coarse_ends.data(), coarse_ends.size());
        std::vector<uint8_t> coarse_unique(coarse_plan.unique_bytes(), 0xAA);
        auto coarse_batch = coarse_store.issue_unique_slices(coarse_plan, coarse_unique.data());

        PackedRows refined_store(table, FLYX_PLE_DISK, hot, 0);
        const auto refined_plan =
            refined_store.plan_compact_slices(ids.data(), kSlots, refined_slot_ends.data(), refined_slot_ends.size());
        std::vector<uint8_t> refined_unique(refined_plan.unique_bytes(), 0xBB);
        auto refined_batch = refined_store.issue_unique_slices(refined_plan, refined_unique.data());

        bool same = true;
        size_t collected = 0;
        for (size_t s = 0; s < coarse_ends.size(); ++s) {
          const size_t slot_lo = s == 0 ? 0 : coarse_ends[s - 1];
          const size_t slot_hi = coarse_ends[s];
          const int64_t end_row = int64_t(slot_hi / kHeads);
          const size_t need = need_slices(end_row);
          if (collected < need) {
            collected = need;
            refined_store.collect_slices(refined_batch, need);
          }
          coarse_store.collect_slices(coarse_batch, s + 1);
          for (size_t i = slot_lo; i < slot_hi; ++i) {
            const uint8_t* got = refined_unique.data() + size_t(refined_plan.local_ids[i]) * kStride;
            const uint8_t* ref = coarse_unique.data() + size_t(coarse_plan.local_ids[i]) * kStride;
            if (std::memcmp(got, ref, kStride) != 0 || std::memcmp(got, row_of(size_t(ids[i])), kStride) != 0) {
              same = false;
              break;
            }
          }
        }
        const std::string tag =
            " (sub=" + std::to_string(sub_rows) + ", hot=" + std::to_string(hot) + ")" + how;
        check(same, "2048-row refined slices match coarse sub-pass slices bit-for-bit" + tag);
        check(!refined_batch.pending() && !coarse_batch.pending(),
              "final sub-pass completes both refined and coarse batches" + tag);
        const auto cs = coarse_store.stats(), rs = refined_store.stats();
        check(rs.pages_read == cs.pages_read && rs.misses == cs.misses && rs.hits == cs.hits,
              "2048-row refined slices read the exact same pages once as coarse sub-passes" + tag);
      }

      // Non-2048-multiple sub-pass boundaries (3000, 10000, 15872) plus unused tail [15872, 16384).
      PackedRows store(table, FLYX_PLE_DISK, hot, 0);
      const auto plan = store.plan_compact_slices(ids.data(), kSlots, refined_slot_ends.data(), refined_slot_ends.size());
      std::vector<uint8_t> unique(plan.unique_bytes(), 0xCC);
      auto b = store.issue_unique_slices(plan, unique.data());
      const std::vector<size_t> cuts = {3000, 10000, 15872};
      bool same = true;
      size_t prev_row = 0, collected = 0;
      for (const size_t end_row : cuts) {
        const size_t need = need_slices(int64_t(end_row));
        if (collected < need) {
          collected = need;
          store.collect_slices(b, need);
        }
        for (size_t i = prev_row * kHeads; i < end_row * kHeads; ++i) {
          const uint8_t* got = unique.data() + size_t(plan.local_ids[i]) * kStride;
          if (std::memcmp(got, row_of(size_t(ids[i])), kStride) != 0) {
            same = false;
            break;
          }
        }
        prev_row = end_row;
      }
      b = {};  // drop remaining tail slices cleanly
      check(same, "2048-row refined slices serve non-aligned sub-pass cuts bit-for-bit (hot=" +
                      std::to_string(hot) + ")" + how);
    }
  }

  // Gate test: collecting the first 4096 rows (slices 0..1 of 8) succeeds while slices 2..7 are still blocked,
  // and dropping the batch cancels unstarted slices cleanly.
  for (const bool batch : {false, true}) {
    const std::string how = batch ? " (read_batch)" : " (read_at)";
    GateSource gate;
    if (!gate.mapping.open(path.string(), &err)) throw std::runtime_error(err);
    flyx_tensor_view gated = table;
    gated.file = &gate;
    gated.read_at = GateSource::read;
    gated.read_batch = batch ? GateSource::read_batch : nullptr;
    PackedRows::Options opts;
    opts.io_threads = 4;
    PackedRows store(gated, FLYX_PLE_DISK, 0, 0, opts);
    const auto plan = store.plan_compact_slices(ids.data(), kSlots, refined_slot_ends.data(), refined_slot_ends.size());
    for (size_t u = 0; u < plan.slice_offsets[2]; ++u) {
      const uint64_t at = uint64_t(plan.unique_ids[u]) * kStride;
      for (uint64_t p = at / PackedRows::kPageSize; p <= (at + kStride - 1) / PackedRows::kPageSize; ++p)
        gate.open_pages.push_back(p * PackedRows::kPageSize);
    }
    std::sort(gate.open_pages.begin(), gate.open_pages.end());
    gate.open_pages.erase(std::unique(gate.open_pages.begin(), gate.open_pages.end()), gate.open_pages.end());

    auto rows = std::make_unique<std::vector<uint8_t>>(plan.unique_bytes(), 0xEE);
    auto b = store.issue_unique_slices(plan, rows->data());
    auto sub0 = std::async(std::launch::async, [&] { store.collect_slices(b, need_slices(4096)); });
    if (sub0.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
      check(false, "refined 2048-row slices 0..1 collect for 4096-row sub-pass while later slices wait" + how);
      std::fflush(nullptr);
      std::_Exit(1);
    }
    sub0.get();
    bool same = true;
    for (size_t i = 0; i < 4096 * kHeads; ++i)
      same = same &&
             !std::memcmp(rows->data() + size_t(plan.local_ids[i]) * kStride, row_of(size_t(ids[i])), kStride);
    check(same && b.pending(), "first 4096 rows are bit-identical before slices 2..7 complete" + how);
    auto drop = std::async(std::launch::async, [&] { b = {}; });
    gate.open();
    if (drop.wait_for(std::chrono::seconds(20)) != std::future_status::ready) {
      check(false, "dropping partially collected 2048-row refined batch returns cleanly" + how);
      std::fflush(nullptr);
      std::_Exit(1);
    }
    drop.get();
    rows.reset();
  }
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
  batched_reads(file);
  batch_readers_split(file);
  scan_resistance(file);
  compact_batches(file);
  sliced_batches(file);
  refined_early_slices(file);
  std::filesystem::remove(file);
  std::filesystem::remove(big_file);
  return flyx::test::finish("packed_rows");
}
