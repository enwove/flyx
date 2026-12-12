// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// LoadReads (flyx_file_reads, ABI 84): the bytes a backend gets are the mapping's, whatever order it begins, waits for
// and ends its tickets in; a range outside the mappings is declined; the residency judgement; the unified load's open
// options.

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/interfaces/options.h"
#include "core/modelfile/load_reads.h"
#include "core/os/os.h"
#include "tests/common/check.h"

namespace {
using flyx::LoadReads;
using flyx::page_resident;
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

struct Range {
  size_t offset, bytes;
};

// The unified load's gate for offering these reads (mirrors the legacy open's): on always, off never, auto
// only unbuffered, not read ahead, no CPU cold experts, and copied + pinned + pageable over the memory
// available, summed without wrap.
void test_unified_gate() {
  using flyx::unified_load_reads_offered;
  check(unified_load_reads_offered(1, false, true, true, 0, 0, 0, 0), "on offers whatever the gates say");
  check(unified_load_reads_offered(2, false, false, false, 0, 0, 0, 0), "any positive load_reads is on");
  check(!unified_load_reads_offered(-1, true, false, false, 100, 100, 100, 0), "off never offers");
  check(!unified_load_reads_offered(-5, true, false, false, 100, 100, 100, 0), "any negative load_reads is off");
  check(!unified_load_reads_offered(0, false, false, false, 100, 100, 100, 0), "auto: not unbuffered, no offer");
  check(!unified_load_reads_offered(0, true, true, false, 100, 100, 100, 0), "auto: read ahead already, no offer");
  check(!unified_load_reads_offered(0, true, false, true, 100, 100, 100, 0), "auto: CPU cold experts, no offer");
  check(!unified_load_reads_offered(0, true, false, false, 10, 5, 5, 20), "auto: exactly fitting, no offer");
  check(unified_load_reads_offered(0, true, false, false, 10, 5, 5, 19), "auto: one byte over, offer");
  check(!unified_load_reads_offered(0, true, false, false, 0, 0, 0, 0), "auto: nothing copied or kept, no offer");
  check(unified_load_reads_offered(0, true, false, false, UINT64_MAX - 1, 100, 0, 1000),
        "auto: the sum saturates instead of wrapping small");
  check(unified_load_reads_offered(0, true, false, false, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX - 1),
        "auto: every term huge still exceeds a huge available");
  check(!unified_load_reads_offered(0, true, false, false, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX),
        "auto: saturated need equals a maximal available, no offer");
}

// The unified load's open options: the CUDA backend keeps no load-time host copies of its device-resident expert
// pages (expert_load_caches=0), which the unified load's first resource plan would free unread; an explicit value,
// another backend or a load off the unified manifest path leaves the options as given.
void test_unified_open_options() {
  using flyx::unified_open_backend_options;
  check(unified_open_backend_options("", true, true, true) == "expert_load_caches=0,expert_pack=publish",
        "automatic CUDA open requests direct packing");
  check(unified_open_backend_options("expert_pack=legacy", true, true, true) ==
            "expert_pack=legacy,expert_load_caches=0",
        "explicit legacy packing survives automatic CUDA open");
  check(unified_open_backend_options("expert_load_caches=1,", true, true, true) ==
            "expert_load_caches=1,expert_pack=publish",
        "cache and packing preferences are independent");
  check(unified_open_backend_options("", false, true, true).empty() &&
            unified_open_backend_options("", true, false, true).empty(),
        "other backends and non-manifest opens do not inherit CUDA packing options");
  check(unified_open_backend_options("", true, true) == "expert_load_caches=0", "empty options take the key alone");
  check(unified_open_backend_options("head_cert=0", true, true) == "head_cert=0,expert_load_caches=0",
        "the key follows the given options");
  check(unified_open_backend_options("head_cert=0,", true, true) == "head_cert=0,expert_load_caches=0",
        "a trailing comma takes no second one");
  check(unified_open_backend_options("expert_load_caches=1", true, true) == "expert_load_caches=1",
        "an explicit 1 is kept");
  check(unified_open_backend_options("a=1,expert_load_caches=0,b=2", true, true) == "a=1,expert_load_caches=0,b=2",
        "an explicit 0 is kept in place, not repeated");
  check(unified_open_backend_options("head_cert=0", false, true) == "head_cert=0", "another backend: unchanged");
  check(unified_open_backend_options("head_cert=0", true, false) == "head_cert=0", "not the unified load: unchanged");
  check(flyx::interfaces::backend_opt_get(unified_open_backend_options("expert_load_caches_x=1", true, true),
                                          "expert_load_caches") == "0",
        "a longer key of the same prefix is not the key");
}

void test_page_resident() {
  // The 5070 Ti PC's latencies (f3): a disk read 0.13 ms, a hit 0.004 ms, the boundary about 0.023 ms.
  check(page_resident(0.004, 0.13, 0.004), "a probe as fast as a hit is resident");
  check(page_resident(0.02, 0.13, 0.004), "a probe below the geometric mean is resident");
  check(!page_resident(0.03, 0.13, 0.004), "a probe above the geometric mean is not");
  check(!page_resident(0.12, 0.13, 0.004), "a probe as slow as the disk is not resident");
  check(!page_resident(0.001, 0.004, 0.004), "no judgement where the disk is not measured slower than a hit");
  check(!page_resident(0.001, 0.003, 0.004), "nor where it is measured faster");
  check(!page_resident(-1, 0.13, 0.004), "a failed probe is not resident");
  check(!page_resident(0.001, 0.13, -1), "nor is anything without a measured hit");
}

// What a backend does: the bytes of a ticket's wait, or src's where the core declined.
bool same_bytes(const flyx_file_reads& r, int64_t ticket, const uint8_t* src, size_t bytes, bool* read) {
  const void* p = ticket ? r.wait(r.ctx, ticket) : nullptr;
  if (read) *read = p != nullptr;
  return std::memcmp(p ? p : src, src, bytes) == 0 && (!p || p != src);
}

void test_reads(const std::filesystem::path& a_path, const std::filesystem::path& b_path) {
  // Not whole pages: a tail of 777 bytes, so that the last ranges end inside a page past which the read zero-fills.
  const size_t a_size = (size_t(3) << 20) + 777, b_size = 5 * 4096 + 11;
  const auto a_data = make_pattern(a_size, 0x1234567u), b_data = make_pattern(b_size, 0x7654321u);
  write_file(a_path, a_data);
  write_file(b_path, b_data);
  std::string err;
  MappedFile a, b;
  check(a.open(a_path.string(), &err) && b.open(b_path.string(), &err), "the files map: " + err);
  const bool unbuffered = a.open_unbuffered() && b.open_unbuffered();
#ifdef _WIN32
  check(unbuffered, "Windows opens a mapped file again for unbuffered reads");
#endif
  const std::vector<Range> ranges = {
      {0, 4096},                      // one aligned page
      {13, 100},                      // inside a page
      {4097, 70001},                  // unaligned both ends, across pages
      {1 << 20, 1 << 20},             // aligned, large
      {a_size - 5000, 5000},          // the tail, past the last whole page
      {a_size - 1, 1},                // the last byte
      {(size_t(2) << 20) + 7, 65536}, // after the large one
  };

  {  // Every range begun before the first wait, then waited for and ended in order.
    LoadReads reads({&a, &b}, LoadReads::Probe::none, 1);
    const flyx_file_reads& r = *reads.abi();
    std::vector<int64_t> tickets;
    for (const Range& g : ranges) tickets.push_back(r.begin(r.ctx, a.data() + g.offset, g.bytes));
    for (size_t i = 0; i < ranges.size(); ++i) {
      check(tickets[i] > 0, "a range inside the mapping gets a ticket");
      bool read = false;
      check(same_bytes(r, tickets[i], a.data() + ranges[i].offset, ranges[i].bytes, &read),
            "a ticket's bytes are the mapping's (range " + std::to_string(i) + ")");
      check(read == unbuffered, "the range was read from the disk where the file opens unbuffered");
      r.end(r.ctx, tickets[i]);
    }
    const LoadReads::Report rep = reads.report();
    check(rep.reads + rep.declined == int(ranges.size()), "the report counts every ticket once");
    check(!unbuffered || rep.failed == 0, "no read failed");
  }

  {  // The record: the bytes served as the mappings' address ranges, merged, and a range read again counted again.
    LoadReads reads({&a}, LoadReads::Probe::none, 6);
    const flyx_file_reads& r = *reads.abi();
    auto take = [&](size_t offset, size_t bytes) {
      const int64_t t = r.begin(r.ctx, a.data() + offset, bytes);
      const bool same = same_bytes(r, t, a.data() + offset, bytes, nullptr);
      r.end(r.ctx, t);
      return same;
    };
    check(take(0, 8192) && take(8192, 4096) && take(4096, 4196) && take(65536, 1000), "the record's ranges' bytes");
    // Begun and ended unwaited: read or not, never served.
    const int64_t unwaited = r.begin(r.ctx, a.data() + (1 << 20), 4096);
    check(unwaited > 0, "an unwaited range gets a ticket");
    r.end(r.ctx, unwaited);
    const LoadReads::Record rec = reads.record();
    check(rec.offered, "a record says the reads were offered");
    check(rec.report.untaken == 1 && rec.report.untaken_bytes == 4096,
          "the ticket ended with no wait counts as untaken, the waited ones do not (" +
              std::to_string(rec.report.untaken) + ")");
    if (unbuffered) {
      // 4096 .. 8292 again: 4096 bytes of the first range and 100 of the second.
      check(rec.report.reads >= 4 && rec.report.repeated == 1 && rec.report.repeated_bytes == 4196,
            "a range read again counts its bytes read before (" + std::to_string(rec.report.repeated_bytes) + ")");
      check(rec.served.size() == 2, "touching ranges merge: 0 .. 12288 and 65536 .. 66536");
      check(rec.served_within(a.data(), 12288) == 12288 &&
                rec.served_within(a.data() + 12288, 65536 - 12288) == 0 &&
                rec.served_within(a.data() + 65000, 2000) == 1000 && rec.served_within(a.data() + 100, 50) == 50,
            "served_within counts the bytes of a range that were served");
      check(rec.served_within(a.data() + (1 << 20), 4096) == 0, "a range ended unwaited was not served");
    } else {
      check(rec.report.reads == 0 && rec.served.empty(), "nothing read without an unbuffered open");
    }
    check(LoadReads::Record{}.served_within(a.data(), 100) == 0 && !LoadReads::Record{}.offered,
          "an empty record served nothing");
  }

  {  // Waited for out of order: the last one first (past kHeld), ends in another order, and the other file.
    LoadReads reads({&a, &b}, LoadReads::Probe::none, 2);
    const flyx_file_reads& r = *reads.abi();
    std::vector<int64_t> tickets;
    for (const Range& g : ranges) tickets.push_back(r.begin(r.ctx, a.data() + g.offset, g.bytes));
    const int64_t in_b = r.begin(r.ctx, b.data() + 4095, b_size - 4095);
    check(in_b > 0, "a range of the second file gets a ticket");
    check(same_bytes(r, in_b, b.data() + 4095, b_size - 4095, nullptr), "the second file's bytes");
    for (size_t i = ranges.size(); i-- > 0;)
      check(same_bytes(r, tickets[i], a.data() + ranges[i].offset, ranges[i].bytes, nullptr),
            "bytes waited for last first (range " + std::to_string(i) + ")");
    for (size_t i = 0; i < ranges.size(); i += 2) r.end(r.ctx, tickets[i]);
    r.end(r.ctx, in_b);
    for (size_t i = 1; i < ranges.size(); i += 2) r.end(r.ctx, tickets[i]);
    check(r.wait(r.ctx, tickets[0]) == nullptr, "an ended ticket has no bytes");
    r.end(r.ctx, tickets[0]);  // ended again: nothing
  }

  {  // Ended without a wait, queued or in flight; held tickets past kHeld; the rest are still right.
    LoadReads reads({&a}, LoadReads::Probe::none, 3);
    const flyx_file_reads& r = *reads.abi();
    std::vector<int64_t> tickets;
    for (int k = 0; k < 3; ++k)
      for (const Range& g : ranges) tickets.push_back(r.begin(r.ctx, a.data() + g.offset, g.bytes));
    for (size_t i = 0; i < tickets.size(); i += 3) r.end(r.ctx, tickets[i]);
    std::vector<int64_t> held;
    for (size_t i = 1; i < tickets.size(); ++i) {
      if (i % 3 == 0) continue;
      const Range& g = ranges[i % ranges.size()];
      check(same_bytes(r, tickets[i], a.data() + g.offset, g.bytes, nullptr),
            "bytes beside tickets ended unread (ticket " + std::to_string(i) + ")");
      held.push_back(tickets[i]);  // held, not ended, until the end: wait() reads past kHeld
    }
    for (const int64_t t : held) r.end(r.ctx, t);
  }

  {  // Declined: outside every mapping, past its end, empty; null src.
    LoadReads reads({&a}, LoadReads::Probe::none, 4);
    const flyx_file_reads& r = *reads.abi();
    std::vector<uint8_t> elsewhere(4096, 1);
    check(r.begin(r.ctx, elsewhere.data(), elsewhere.size()) == 0, "a range outside the mappings is declined");
    check(r.begin(r.ctx, a.data() + a_size - 10, 11) == 0, "a range past the mapping's end is declined");
    check(r.begin(r.ctx, b.data(), 16) == 0, "a file not given is declined");
    check(r.begin(r.ctx, a.data(), 0) == 0, "an empty range is declined");
    check(r.begin(r.ctx, nullptr, 16) == 0, "a null range is declined");
    check(r.wait(r.ctx, 12345) == nullptr, "an unknown ticket has no bytes");
    r.end(r.ctx, 12345);
    const LoadReads::Report rep = reads.report();
    check(rep.declined == 5 && rep.reads == 0, "the report counts the declined ranges");
  }

  {  // Destroyed with tickets begun and not ended: the reads in flight finish first.
    LoadReads reads({&a}, LoadReads::Probe::none, 5);
    const flyx_file_reads& r = *reads.abi();
    for (const Range& g : ranges) r.begin(r.ctx, a.data() + g.offset, g.bytes);
    const int64_t t = r.begin(r.ctx, a.data(), 4096);
    check(same_bytes(r, t, a.data(), 4096, nullptr), "the bytes before the destructor");
  }

  {  // The timed probe: a file just written is in the file cache, so a range is declined or read; its bytes either way.
    LoadReads reads({&a}, LoadReads::Probe::timed);
    const flyx_file_reads& r = *reads.abi();
    for (const Range& g : ranges) {
      const int64_t t = r.begin(r.ctx, a.data() + g.offset, g.bytes);
      check(same_bytes(r, t, a.data() + g.offset, g.bytes, nullptr), "bytes with the timed probe");
      r.end(r.ctx, t);
    }
    const LoadReads::Report rep = reads.report();
    check(rep.reads + rep.resident + rep.declined + rep.failed == int(ranges.size()),
          "the report counts every ticket once with the timed probe");
    check(!unbuffered || (rep.disk_ms >= 0 && rep.hit_ms >= 0), "the calibration measured both latencies");
    check(!unbuffered || (rep.probes == int(ranges.size()) && rep.untested == 0),
          "a range begun with no read in flight is probed");
    check(!reads.what().empty(), "the report reads as a line");
  }

  {  // The timed probe with every range queued at once: one probed as it is issued or while the reader waits for
     // buffers, one reached with reads in flight read untested; each counted once, its bytes either way.
    LoadReads reads({&a}, LoadReads::Probe::timed);
    const flyx_file_reads& r = *reads.abi();
    std::vector<int64_t> tickets;
    for (const Range& g : ranges) tickets.push_back(r.begin(r.ctx, a.data() + g.offset, g.bytes));
    bool same = true;
    for (size_t i = 0; i < ranges.size(); ++i) {
      same = same && same_bytes(r, tickets[i], a.data() + ranges[i].offset, ranges[i].bytes, nullptr);
      r.end(r.ctx, tickets[i]);
    }
    check(same, "bytes with the timed probe, every range queued at once");
    const LoadReads::Report rep = reads.report();
    check(rep.reads + rep.resident + rep.declined + rep.failed == int(ranges.size()),
          "the report counts every queued ticket once");
    check(rep.untested <= rep.reads + rep.failed && rep.untested_bytes <= rep.read_bytes + rep.failed_bytes,
          "only ranges read are counted untested");
    check(!unbuffered || rep.probes >= 1, "the first range, issued with nothing in flight, is probed");
  }
}

// The longest range read (FLYX_FILE_READS_MAX_BYTES) in a file longer than it: one byte more is declined.
void test_longest(const std::filesystem::path& path) {
  std::filesystem::resize_file(path, 0);
  std::filesystem::resize_file(path, FLYX_FILE_READS_MAX_BYTES + 4096);
  std::string err;
  MappedFile f;
  check(f.open(path.string(), &err), "a file past the longest read maps: " + err);
  LoadReads reads({&f}, LoadReads::Probe::none, 7);
  const flyx_file_reads& r = *reads.abi();
  const int64_t longest = r.begin(r.ctx, f.data(), FLYX_FILE_READS_MAX_BYTES);
  check(longest > 0, "the longest range gets a ticket");
  r.end(r.ctx, longest);
  check(r.begin(r.ctx, f.data(), FLYX_FILE_READS_MAX_BYTES + 1) == 0, "one byte more is declined");
}

}  // namespace

int main() {
  test_unified_gate();
  test_unified_open_options();
  test_page_resident();
  const auto dir = std::filesystem::temp_directory_path();
  const auto pid = std::to_string(flyx::os::process_id());
  const auto a = dir / ("flyx-load-reads-a-" + pid + ".bin");
  const auto b = dir / ("flyx-load-reads-b-" + pid + ".bin");
  test_reads(a, b);
  test_longest(a);
  std::error_code ec;
  std::filesystem::remove(a, ec);
  std::filesystem::remove(b, ec);
  return flyx::test::finish("load_reads");
}
