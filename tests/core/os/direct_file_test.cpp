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

namespace {
using flyx::os::DirectFile;
using flyx::os::MappedFile;
using flyx::test::check;

std::vector<uint8_t> make_pattern(size_t n, uint32_t seed) {
  std::vector<uint8_t> buf(n);
  uint32_t x = seed;
  for (size_t i = 0; i < n; ++i) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    buf[i] = static_cast<uint8_t>((x ^ uint32_t(i * 31u)) & 0xFFu);
  }
  return buf;
}

void write_file(const std::filesystem::path& path, const std::vector<uint8_t>& data) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  f.exceptions(std::ios::badbit | std::ios::failbit);
  f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
}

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

}  // namespace

int main() {
  const auto dir = std::filesystem::temp_directory_path();
  const auto pid = std::to_string(flyx::os::process_id());
  const auto f1 = dir / ("flyx-direct-file-" + pid + ".bin");
  const auto f2 = dir / ("flyx-direct-subpage-" + pid + ".bin");
  const auto f3 = dir / ("flyx-direct-empty-" + pid + ".bin");
  const auto f4 = dir / ("flyx-direct-fb-" + pid + ".bin");
  const auto f4_moved = dir / ("flyx-direct-fb-moved-" + pid + ".bin");
  test_main_file(f1);
  test_subpage_file(f2);
  test_failed_open_and_fallback(f3, f4, f4_moved);
  std::error_code ec;
  std::filesystem::remove(f1, ec);
  std::filesystem::remove(f2, ec);
  std::filesystem::remove(f3, ec);
  std::filesystem::remove(f4, ec);
  std::filesystem::remove(f4_moved, ec);
  return flyx::test::finish("direct_file");
}
