// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <vector>

#include "core/os/os.h"
#include "tests/common/check.h"
#include "tests/common/file_pattern.h"

namespace {
using flyx::os::DirectFile;
using flyx::os::MappedFile;
using flyx::test::check;
using flyx::test::make_pattern;
using flyx::test::write_file;

void test_main_file(const std::filesystem::path& path) {
  // Non-4K-multiple size: 17 full 4 KiB pages + 777 tail bytes.
  constexpr size_t kFullPages = 17;
  constexpr size_t kTail = 777;
  constexpr size_t kSize = kFullPages * 4096 + kTail;
  const auto data = make_pattern(kSize, 0x12345678u);
  write_file(path, data);

  DirectFile df;
  std::string err;
  check(df.open(path.string(), &err), "DirectFile opens regular file: " + err);
  check(df.is_open(), "DirectFile reports open");
  check(df.size() == kSize, "DirectFile reports exact non-4K-multiple size");
  check(df.alignment() >= DirectFile::kDefaultAlignment && (df.alignment() % 4096) == 0,
        "DirectFile alignment is a 4 KiB multiple");
#ifdef _WIN32
  check(df.is_direct(), "Windows NTFS activates FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED");
#endif

  const size_t align = df.alignment();
  auto* aligned = static_cast<uint8_t*>(DirectFile::alloc_aligned(4 * align, align));
  check(aligned != nullptr, "alloc_aligned succeeds");
  check((reinterpret_cast<uintptr_t>(aligned) % align) == 0, "alloc_aligned respects alignment");

  // 1. Interior single-page and multi-page reads.
  size_t got = 0;
  std::memset(aligned, 0xCC, 4 * align);
  check(df.read_pages(align, aligned, align, &got, &err), "interior single page read: " + err);
  check(got == align && std::memcmp(aligned, data.data() + align, align) == 0,
        "interior single page bytes match");

  std::memset(aligned, 0xCC, 4 * align);
  check(df.read_pages(3 * align, aligned, 3 * align, &got, &err), "interior multi-page read: " + err);
  check(got == 3 * align && std::memcmp(aligned, data.data() + 3 * align, 3 * align) == 0,
        "interior multi-page bytes match");

  // 2. Tail page read: non-4K-multiple end of file must succeed and zero-fill trailing bytes.
  const uint64_t last_page_off = (kSize / align) * align;
  const size_t tail_valid = kSize - size_t(last_page_off);
  std::memset(aligned, 0xAA, align);
  check(df.read_pages(last_page_off, aligned, align, &got, &err), "tail page read succeeds: " + err);
  check(got == tail_valid, "tail page reports exact valid byte count");
  check(std::memcmp(aligned, data.data() + last_page_off, tail_valid) == 0, "tail page valid bytes match");
  bool zero_tail = true;
  for (size_t i = tail_valid; i < align; ++i)
    if (aligned[i] != 0) zero_tail = false;
  check(zero_tail, "tail page zero-fills bytes past EOF");

  // 3. Invalid arguments rejected cleanly.
  check(!df.read_pages(13, aligned, align, &got, &err), "unaligned offset rejected");
  check(!df.read_pages(0, aligned, align - 1, &got, &err), "unaligned length rejected");
  check(!df.read_pages(0, aligned + 1, align, &got, &err), "unaligned buffer rejected");
  check(!df.read_pages((kSize / align + 1) * align, aligned, align, &got, &err), "read past EOF rejected");

  // 4. Batched overlapped reads (> 64 requests to exercise batch chunking + tail page).
  constexpr size_t kBatchCount = 72;
  auto* batch_slab = static_cast<uint8_t*>(DirectFile::alloc_aligned(kBatchCount * align, align));
  check(batch_slab != nullptr, "batch slab allocated");
  std::memset(batch_slab, 0xEE, kBatchCount * align);
  const size_t total_pages = (kSize + align - 1) / align;
  std::vector<DirectFile::PageRead> reqs(kBatchCount);
  for (size_t i = 0; i < kBatchCount; ++i) {
    const size_t pg = (i * 7 + 3) % total_pages;
    reqs[i] = {uint64_t(pg) * align, batch_slab + i * align, align};
  }
  reqs[kBatchCount - 1] = {last_page_off, batch_slab + (kBatchCount - 1) * align, align};
  check(df.read_pages_batch(reqs.data(), reqs.size(), &err), "read_pages_batch succeeds: " + err);
  bool batch_ok = true;
  for (size_t i = 0; i < kBatchCount; ++i) {
    const uint64_t off = reqs[i].offset;
    const size_t valid = std::min<size_t>(align, kSize - size_t(off));
    const uint8_t* dst = static_cast<const uint8_t*>(reqs[i].dst);
    if (std::memcmp(dst, data.data() + off, valid) != 0) batch_ok = false;
    for (size_t j = valid; j < align; ++j)
      if (dst[j] != 0) batch_ok = false;
  }
  check(batch_ok, "read_pages_batch returns exact bytes and zero-fills tail pages");
  DirectFile::free_aligned(batch_slab);

  // 5. Arbitrary read_at: zero-copy aligned, unaligned, boundary-straddling, multi-page straddling, exact tail.
  std::memset(aligned, 0, 2 * align);
  check(df.read_at(2 * align, aligned, 2 * align, &err), "read_at zero-copy aligned: " + err);
  check(std::memcmp(aligned, data.data() + 2 * align, 2 * align) == 0, "read_at aligned bytes match");

  struct Span {
    uint64_t off;
    size_t len;
  };
  const Span spans[] = {
      {0, 1},
      {17, 100},
      {4090, 30},          // straddles page 0 -> 1
      {4095, 1},           // last byte of page 0
      {4096, 1},           // first byte of page 1
      {4000, 10000},       // spans 3 pages unaligned
      {kSize - 13, 13},    // exact tail bytes
      {kSize - 4100, 4100},// straddles second-to-last and partial tail page
      {0, kSize},          // whole file
  };
  for (const auto& sp : spans) {
    std::vector<uint8_t> buf(sp.len + 7, 0x5A);
    check(df.read_at(sp.off, buf.data() + 3, sp.len, &err), "read_at span succeeds: " + err);
    check(std::memcmp(buf.data() + 3, data.data() + sp.off, sp.len) == 0, "read_at span bytes match");
  }
  std::vector<uint8_t> small(16);
  check(!df.read_at(kSize - 4, small.data(), 8, &err), "read_at past EOF rejected");

  // 6. MappedFile::read_direct / read_direct_batch beside active mmap.
  MappedFile mf;
  check(mf.open(path.string(), &err), "MappedFile opens same file: " + err);
#ifdef _WIN32
  // Through the file cache: NTFS serializes unbuffered reads of a mapped file (MappedFile::read_direct).
  check(!mf.direct_active(), "MappedFile reads beside its Windows mapping through the file cache");
#else
  check(mf.direct_active() || !df.is_direct(), "MappedFile reads beside its mapping unbuffered where the file allows it");
#endif
#ifdef _WIN32
  {
    // FILE_SHARE_WRITE is not granted on MappedFile::open, so external writers cannot mutate a live mapping.
    std::fstream writer(path, std::ios::binary | std::ios::in | std::ios::out);
    check(!writer.is_open(), "Windows MappedFile rejects concurrent write open");
  }
#endif
  for (const auto& sp : spans) {
    std::vector<uint8_t> direct_buf(sp.len), buffered_buf(sp.len);
    check(mf.read_direct(sp.off, direct_buf.data(), sp.len), "MappedFile::read_direct succeeds");
    check(mf.read_at(sp.off, buffered_buf.data(), sp.len), "MappedFile::read_at succeeds");
    check(direct_buf == buffered_buf && std::memcmp(direct_buf.data(), mf.data() + sp.off, sp.len) == 0,
          "MappedFile::read_direct is bit-identical to buffered read_at and mmap");
  }
  {
    auto* mf_batch = static_cast<uint8_t*>(DirectFile::alloc_aligned(3 * align, align));
    check(mf_batch != nullptr, "MappedFile batch slab allocated");
    std::memset(mf_batch, 0xDD, 3 * align);
    const DirectFile::PageRead mf_reqs[3] = {
        {0, mf_batch, align},
        {5 * align, mf_batch + align, align},
        {last_page_off, mf_batch + 2 * align, align},
    };
    check(mf.read_direct_batch(mf_reqs, 3), "MappedFile::read_direct_batch succeeds (interior + tail page)");
    bool mf_batch_ok = std::memcmp(mf_batch, data.data(), align) == 0 &&
                       std::memcmp(mf_batch + align, data.data() + 5 * align, align) == 0 &&
                       std::memcmp(mf_batch + 2 * align, data.data() + last_page_off, tail_valid) == 0;
    for (size_t i = tail_valid; i < align; ++i)
      if (mf_batch[2 * align + i] != 0) mf_batch_ok = false;
    check(mf_batch_ok, "MappedFile::read_direct_batch matches bytes and zero-fills tail page");
    // Multi-page coalesced run + invalid argument rejection (null dst, zero length, past EOF).
    const DirectFile::PageRead mf_coalesced[3] = {
        {align, mf_batch, align},
        {2 * align, mf_batch + align, align},
        {3 * align, mf_batch + 2 * align, align},
    };
    check(mf.read_direct_batch(mf_coalesced, 3) &&
              std::memcmp(mf_batch, data.data() + align, 3 * align) == 0,
          "MappedFile::read_direct_batch coalesces adjacent pages accurately");
    const DirectFile::PageRead bad_eof{((kSize / align) + 1) * align, mf_batch, align};
    const DirectFile::PageRead bad_null{0, nullptr, align};
    const DirectFile::PageRead bad_zero{0, mf_batch, 0};
    check(!mf.read_direct_batch(&bad_eof, 1) && !mf.read_direct_batch(&bad_null, 1) &&
              !mf.read_direct_batch(&bad_zero, 1) && !mf.read_direct_batch(nullptr, 1) &&
              mf.read_direct_batch(nullptr, 0),
          "MappedFile::read_direct_batch rejects invalid arguments cleanly");
    check(!df.read_pages_batch(nullptr, 1, &err) && df.read_pages_batch(nullptr, 0, &err),
          "DirectFile::read_pages_batch rejects null reqs cleanly and accepts zero count");
    DirectFile::free_aligned(mf_batch);
  }

  // 6b. kCached: the same reads through the OS file cache.
  {
    DirectFile cached;
    check(cached.open(path.string(), &err, DirectFile::kCached), "DirectFile opens cached: " + err);
    check(!cached.is_direct() && cached.size() == kSize, "a cached DirectFile is not direct and has the file's size");
    for (const auto& sp : spans) {
      std::vector<uint8_t> buf(sp.len);
      check(cached.read_at(sp.off, buf.data(), sp.len, &err), "cached read_at span succeeds: " + err);
      check(std::memcmp(buf.data(), data.data() + sp.off, sp.len) == 0, "cached read_at span bytes match");
    }
    auto* page = static_cast<uint8_t*>(DirectFile::alloc_aligned(2 * align, align));
    std::memset(page, 0xEE, 2 * align);
    const DirectFile::PageRead reqs[2] = {{3 * align, page, align}, {last_page_off, page + align, align}};
    check(cached.read_pages_batch(reqs, 2, &err), "cached read_pages_batch succeeds: " + err);
    bool ok = std::memcmp(page, data.data() + 3 * align, align) == 0 &&
              std::memcmp(page + align, data.data() + last_page_off, tail_valid) == 0;
    for (size_t i = tail_valid; i < align; ++i)
      if (page[align + i] != 0) ok = false;
    check(ok, "cached read_pages_batch matches bytes and zero-fills the tail page");
    DirectFile::free_aligned(page);
  }

  // 7. Concurrent multithreaded reads (exercises thread_local bounce buffer and Win32 EventPool).
  std::vector<std::future<bool>> threads;
  for (int t = 0; t < 8; ++t) {
    threads.push_back(std::async(std::launch::async, [&, t] {
      std::vector<uint8_t> buf(9000);
      for (int i = 0; i < 64; ++i) {
        const size_t off = (size_t(t) * 997 + size_t(i) * 613) % (kSize - 1);
        const size_t len = std::min<size_t>(1 + ((t * 37 + i * 251) % 8500), kSize - off);
        if (!df.read_at(off, buf.data(), len)) return false;
        if (std::memcmp(buf.data(), data.data() + off, len) != 0) return false;
      }
      return true;
    }));
  }
  for (auto& f : threads) check(f.get(), "concurrent multithreaded DirectFile reads match exactly");

  DirectFile::free_aligned(aligned);
}

void test_subpage_file(const std::filesystem::path& path) {
  constexpr size_t kSmall = 1184;
  const auto data = make_pattern(kSmall, 0xCAFEBABEu);
  write_file(path, data);

  DirectFile df;
  std::string err;
  check(df.open(path.string(), &err), "DirectFile opens sub-4K file: " + err);
  check(df.size() == kSmall, "sub-4K file size matches");
#ifdef _WIN32
  check(df.is_direct(), "Windows NTFS activates unbuffered direct I/O on sub-4K file");
#endif

  const size_t align = df.alignment();
  auto* buf = static_cast<uint8_t*>(DirectFile::alloc_aligned(align, align));
  check(buf != nullptr, "sub-4K aligned buffer allocated");
  std::memset(buf, 0x77, align);
  size_t got = 0;
  check(df.read_pages(0, buf, align, &got, &err), "sub-4K read_pages succeeds: " + err);
  check(got == kSmall && std::memcmp(buf, data.data(), kSmall) == 0, "sub-4K read_pages bytes match");
  bool zeros = true;
  for (size_t i = kSmall; i < align; ++i)
    if (buf[i] != 0) zeros = false;
  check(zeros, "sub-4K read_pages zero-fills trailing page bytes");

  std::vector<uint8_t> exact(kSmall);
  check(df.read_at(0, exact.data(), kSmall, &err), "sub-4K read_at whole file: " + err);
  check(exact == data, "sub-4K read_at matches exact bytes");
  DirectFile::free_aligned(buf);
}

// begin_read / end_read: several in flight on one file, ended in another order; the tail past the end of the file
// zero-filled; the arguments read_pages refuses refused; a DirectRead destroyed in flight waits for its read.
void test_split_reads(const std::filesystem::path& path) {
  constexpr size_t kPages = 9, kTail = 500;
  const size_t align = DirectFile::kDefaultAlignment, size = kPages * align + kTail;
  const auto data = make_pattern(size, 0x600DF00Du);
  write_file(path, data);
  DirectFile df;
  std::string err;
  check(df.open(path.string(), &err), "DirectFile opens the split-read file: " + err);
  struct Span {
    uint64_t page, pages;
  };
  const Span spans[3] = {{0, 2}, {2, 3}, {kPages, 2}};  // the last: one page and the tail, then a page past the end
  uint8_t* bufs[3];
  flyx::os::DirectRead reads[3];
  for (int i = 0; i < 3; ++i) {
    bufs[i] = static_cast<uint8_t*>(DirectFile::alloc_aligned(spans[i].pages * align, align));
    std::memset(bufs[i], 0x5A, spans[i].pages * align);
    check(df.begin_read(spans[i].page * align, bufs[i], spans[i].pages * align, &reads[i], &err),
          "begin_read starts read " + std::to_string(i) + ": " + err);
    check(reads[i].pending(), "a read begun is pending");
  }
  check(!df.begin_read(0, bufs[0], align, &reads[0], &err), "begin_read refuses a DirectRead already in flight");
  for (const int i : {2, 0, 1}) {
    check(df.end_read(&reads[i], &err), "end_read reports read " + std::to_string(i) + ": " + err);
    check(!reads[i].pending(), "an ended read is not pending");
    const size_t at = spans[i].page * align, n = spans[i].pages * align, valid = std::min(n, size - at);
    bool ok = std::memcmp(bufs[i], data.data() + at, valid) == 0;
    for (size_t k = valid; k < n; ++k) ok = ok && bufs[i][k] == 0;
    check(ok, "read " + std::to_string(i) + " holds the file's bytes and zeros past its end");
  }
  check(!df.end_read(&reads[0], &err), "end_read refuses a read not begun");
  check(!df.begin_read(1, bufs[0], align, &reads[0], &err) && !reads[0].pending(), "begin_read refuses an unaligned offset");
  check(!df.begin_read(0, bufs[0] + 1, align, &reads[0], &err), "begin_read refuses an unaligned buffer");
  check(!df.begin_read((kPages + 1) * align, bufs[0], align, &reads[0], &err), "begin_read refuses a read past the end");
  check(df.begin_read(align, bufs[0], align, &reads[0], &err) && df.end_read(&reads[0], &err) &&
            std::memcmp(bufs[0], data.data() + align, align) == 0,
        "a DirectRead reads again once ended: " + err);
  {
    flyx::os::DirectRead dropped;
    check(df.begin_read(0, bufs[1], 3 * align, &dropped, &err), "begin_read before a drop: " + err);
  }  // destroyed in flight: waits for the read before bufs[1] goes
  for (uint8_t* p : bufs) DirectFile::free_aligned(p);

  // MappedFile's pair for the core's load reads: an unbuffered handle on the mapped file, and a timed cached read.
  MappedFile mf;
  check(mf.open(path.string(), &err), "MappedFile opens the split-read file: " + err);
  const auto unbuffered = mf.open_unbuffered();
#ifdef _WIN32
  check(unbuffered && unbuffered->is_direct(), "Windows opens a mapped file again unbuffered");
  check(flyx::os::load_reads_unbuffered(), "Windows loads read the model file unbuffered");
#elif defined(__linux__)
  check(flyx::os::load_reads_unbuffered(), "Linux loads read the model file unbuffered");
#else
  check(!flyx::os::load_reads_unbuffered(), "elsewhere loads read the mapping (not measured there)");
#endif
  if (unbuffered) {
    std::vector<uint8_t> got(size);
    check(unbuffered->read_at(0, got.data(), size, &err) && got == data, "the unbuffered handle reads the mapped file");
  }
  check(mf.cached_page_read_ms(0) >= 0 && mf.cached_page_read_ms(size - 1) >= 0,
        "cached_page_read_ms times a read of the first and the last page");
  check(mf.cached_page_read_ms(size) < 0, "cached_page_read_ms refuses an offset past the end");
}

void test_failed_open_and_fallback(const std::filesystem::path& empty_path, const std::filesystem::path& fb_path,
                                   const std::filesystem::path& fb_moved) {
  // Empty and nonexistent files must fail cleanly with both is_open() and is_direct() false.
  write_file(empty_path, {});
  {
    DirectFile df;
    std::string err;
    check(!df.open(empty_path.string(), &err), "DirectFile rejects empty file");
    check(!df.is_open() && !df.is_direct(), "failed open on empty file clears direct_ flag");
    check(!df.open((empty_path.string() + ".nonexistent"), &err), "DirectFile rejects missing file");
    check(!df.is_open() && !df.is_direct(), "failed open on missing file clears direct_ flag");
  }

  // Fallback path for MappedFile::read_direct / read_direct_batch when DirectFile::open cannot reopen the path:
  // rename the file after MappedFile opens it (permitted by FILE_SHARE_DELETE on Windows and POSIX rename).
  constexpr size_t kAlign = DirectFile::kDefaultAlignment;
  constexpr size_t kTail = 333;
  constexpr size_t kSize = 2 * kAlign + kTail;
  const auto data = make_pattern(kSize, 0x51A7F00Du);
  write_file(fb_path, data);

  std::string err;
  MappedFile mf;
  check(mf.open(fb_path.string(), &err), "MappedFile opens fallback test file: " + err);
  std::error_code ec;
  std::filesystem::rename(fb_path, fb_moved, ec);
  check(!ec, "renaming open MappedFile succeeds so ensure_direct() exercises buffered fallback");
  // Another file of the same size at the mapped file's path (a checkpoint replaced while the model is loaded): the
  // reopen by path finds it, and must not read its rows in place of the mapped file's.
  write_file(fb_path, make_pattern(kSize, 0x0BADF11Eu));
  check(!mf.direct_active(), "MappedFile reports direct_active() == false when DirectFile reopen fails");
  check(!mf.open_unbuffered(), "open_unbuffered() finds another file at the mapped file's path and refuses it");

  std::vector<uint8_t> single(kTail);
  check(mf.read_direct(2 * kAlign, single.data(), kTail), "fallback MappedFile::read_direct reads tail bytes");
  check(std::memcmp(single.data(), data.data() + 2 * kAlign, kTail) == 0, "fallback read_direct bytes match");

  std::vector<uint8_t> batch_buf(2 * kAlign, 0xBB);
  const DirectFile::PageRead reqs[2] = {
      {0, batch_buf.data(), kAlign},
      {2 * kAlign, batch_buf.data() + kAlign, kAlign},  // non-4K tail page
  };
  check(mf.read_direct_batch(reqs, 2), "fallback MappedFile::read_direct_batch handles non-4K tail page");
  bool fb_ok = std::memcmp(batch_buf.data(), data.data(), kAlign) == 0 &&
               std::memcmp(batch_buf.data() + kAlign, data.data() + 2 * kAlign, kTail) == 0;
  for (size_t i = kTail; i < kAlign; ++i)
    if (batch_buf[kAlign + i] != 0) fb_ok = false;
  check(fb_ok, "fallback MappedFile::read_direct_batch clamps tail bytes and zero-fills past EOF");

  const DirectFile::PageRead past_eof{3 * kAlign, batch_buf.data(), kAlign};
  check(!mf.read_direct_batch(&past_eof, 1), "fallback MappedFile::read_direct_batch rejects past-EOF offset");
}


// read_pages_batch past its window (256 reads in flight on Windows): > 300 pages in one call, pages in random order,
// multi-page spans and the zero-filled tail, from several callers at once on one DirectFile; a bad request in the
// middle of a batch (reads in flight around it, cancelled and drained) fails that call alone and the next batch reads
// whole; both the unbuffered and the cached handle, and MappedFile::read_direct_batch.
void test_batch_window(const std::filesystem::path& path) {
  constexpr size_t kPages = 1200, kTail = 1234;
  const auto data = make_pattern(kPages * 4096 + kTail, 0xC0FFEEu);
  write_file(path, data);
  struct Aligned {
    uint8_t* p;
    explicit Aligned(size_t n) : p(static_cast<uint8_t*>(DirectFile::alloc_aligned(n, 4096))) {}
    ~Aligned() { DirectFile::free_aligned(p); }
  };
  // A batch of `n` reads over the file's pages (the tail page last), one of them every 7th a 3-page span.
  auto make_batch = [&](uint32_t seed, size_t n, uint8_t* buf, std::vector<DirectFile::PageRead>* reqs) {
    reqs->clear();
    uint32_t x = seed;
    size_t at = 0;
    for (size_t i = 0; i < n; ++i) {
      x = x * 1664525u + 1013904223u;
      const size_t span = i % 7 == 3 ? 3 : 1;
      const uint64_t page = i + 1 == n ? kPages : (x >> 8) % (kPages - 2);
      reqs->push_back({page * 4096, buf + at, span * 4096});
      at += span * 4096;
    }
  };
  auto matches = [&](const std::vector<DirectFile::PageRead>& reqs) {
    for (const auto& r : reqs) {
      const auto* got = static_cast<const uint8_t*>(r.dst);
      for (size_t b = 0; b < r.bytes; ++b) {
        const uint64_t at = r.offset + b;
        if (got[b] != (at < data.size() ? data[size_t(at)] : 0)) return false;
      }
    }
    return true;
  };
  constexpr size_t kBatch = 700;  // > 256 in flight, > 300 pages
  const size_t buf_bytes = kBatch * 3 * 4096;
  for (const auto mode : {DirectFile::kUnbuffered, DirectFile::kCached}) {
    const std::string how = mode == DirectFile::kCached ? " (cached)" : " (unbuffered)";
    DirectFile df;
    std::string err;
    check(df.open(path.string(), &err, mode), "opens for batches" + how + ": " + err);
    {
      Aligned buf(buf_bytes);
      std::memset(buf.p, 0xA5, buf_bytes);
      std::vector<DirectFile::PageRead> reqs;
      make_batch(7, kBatch, buf.p, &reqs);
      check(df.read_pages_batch(reqs.data(), reqs.size(), &err), "a 700-read batch succeeds" + how + ": " + err);
      check(matches(reqs), "a 700-read batch gives every page, the tail zero-filled" + how);
    }
    // Concurrent callers on one DirectFile: their completions never cross.
    std::vector<std::future<bool>> callers;
    for (uint32_t c = 0; c < 4; ++c)
      callers.push_back(std::async(std::launch::async, [&, c] {
        Aligned buf(buf_bytes);
        std::vector<DirectFile::PageRead> reqs;
        for (int round = 0; round < 4; ++round) {
          std::memset(buf.p, 0x5A, buf_bytes);
          make_batch(100 + c * 17 + uint32_t(round), kBatch, buf.p, &reqs);
          std::string e;
          if (!df.read_pages_batch(reqs.data(), reqs.size(), &e) || !matches(reqs)) return false;
        }
        return true;
      }));
    for (auto& c : callers) check(c.get(), "concurrent 700-read batches on one DirectFile each read their own" + how);
    // A bad request at 300 (after 256 reads went out): the call fails, nothing stays in flight, the next one reads.
    {
      Aligned buf(buf_bytes);
      std::vector<DirectFile::PageRead> reqs;
      make_batch(9, kBatch, buf.p, &reqs);
      reqs[300].dst = buf.p + 1;  // unaligned
      err.clear();
      check(!df.read_pages_batch(reqs.data(), reqs.size(), &err) && !err.empty(),
            "an unaligned request mid-batch fails the batch" + how);
      reqs[300].dst = buf.p + 300 * 4096 * 3;
      reqs[300].bytes = 4096;
      DirectFile::PageRead past{(kPages + 4) * 4096, buf.p, 4096};
      std::vector<DirectFile::PageRead> with_past = reqs;
      with_past[450] = past;
      check(!df.read_pages_batch(with_past.data(), with_past.size(), &err), "a read past the end fails the batch" + how);
      make_batch(11, kBatch, buf.p, &reqs);
      check(df.read_pages_batch(reqs.data(), reqs.size(), &err) && matches(reqs),
            "the batch after a failed one reads whole" + how + ": " + err);
    }
    df.close();
    check(df.open(path.string(), &err, mode), "reopens after close" + how);
    {
      Aligned buf(buf_bytes);
      std::vector<DirectFile::PageRead> reqs;
      make_batch(13, kBatch, buf.p, &reqs);
      check(df.read_pages_batch(reqs.data(), reqs.size(), &err) && matches(reqs), "batches read after a reopen" + how);
    }
  }
  MappedFile mf;
  std::string err;
  check(mf.open(path.string(), &err), "maps the batch file: " + err);
  Aligned buf(buf_bytes);
  std::vector<DirectFile::PageRead> reqs;
  make_batch(21, kBatch, buf.p, &reqs);
  check(mf.read_direct_batch(reqs.data(), reqs.size()) && matches(reqs),
        "MappedFile::read_direct_batch reads a 700-read batch beside the mapping");
}
}  // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path();
  const auto pid = std::to_string(flyx::os::process_id());
  const auto f1 = dir / ("flyx-direct-file-" + pid + ".bin");
  const auto f2 = dir / ("flyx-direct-subpage-" + pid + ".bin");
  const auto f3 = dir / ("flyx-direct-empty-" + pid + ".bin");
  const auto f4 = dir / ("flyx-direct-fb-" + pid + ".bin");
  const auto f4_moved = dir / ("flyx-direct-fb-moved-" + pid + ".bin");
  const auto f5 = dir / ("flyx-direct-split-" + pid + ".bin");
  test_main_file(f1);
  test_subpage_file(f2);
  test_split_reads(f5);
  test_failed_open_and_fallback(f3, f4, f4_moved);
  const auto f6 = dir / ("flyx-direct-batch-" + pid + ".bin");
  test_batch_window(f6);
  std::error_code ec;
  std::filesystem::remove(f1, ec);
  std::filesystem::remove(f2, ec);
  std::filesystem::remove(f3, ec);
  std::filesystem::remove(f4, ec);
  std::filesystem::remove(f4_moved, ec);
  std::filesystem::remove(f5, ec);
  std::filesystem::remove(f6, ec);
  return flyx::test::finish("direct_file");
}
