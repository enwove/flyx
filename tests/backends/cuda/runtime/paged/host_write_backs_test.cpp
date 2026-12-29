// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The pinned memory of a plan's write-backs (backends/cuda/runtime/paged/host_write_backs.h) against a byte-by-byte
// model on random writes and releases.  No GPU.
#include "backends/cuda/runtime/paged/host_write_backs.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
namespace paged = flyx::cuda::paged;
using paged::ByteRanges;
using paged::HostWriteBacks;

namespace {

constexpr size_t kGranule = 1024;

size_t round_up(size_t bytes, size_t to) { return (bytes + to - 1) / to * to; }

void ranges_match_bytes(std::mt19937_64& rng) {
  bool same = true;
  for (int round = 0; round < 2000 && same; ++round) {
    ByteRanges ranges;
    std::vector<char> bytes(66, 0);  // the last stays clear
    for (int i = 0; i < 12; ++i) {
      const size_t begin = rng() % 65, end = begin + rng() % (i % 3 ? 6 : 30);
      const size_t last = std::min<size_t>(end, 65);
      paged::add_range(&ranges, begin, last);
      for (size_t b = begin; b < last; ++b) bytes[b] = 1;
      ByteRanges expected;
      for (size_t b = 0; b + 1 < bytes.size(); ++b) {
        if (!bytes[b]) continue;
        const size_t from = b;
        while (bytes[b]) ++b;
        expected.push_back({from, b});
      }
      same = same && ranges == expected;
    }
  }
  check(same, "ranges are the bytes added, merged and sorted");

  ByteRanges ranges;
  paged::add_range(&ranges, 8, 8);
  paged::add_range(&ranges, 9, 3);
  check(ranges.empty(), "an empty range adds nothing");
}

// What each object holds, kept as sets.
struct Model {
  std::map<int, std::set<size_t>> granules;
  std::map<int, size_t> scratch;  // its furthest byte
  size_t peak = 0, scratch_peak = 0, kept = 0;

  void mark_peak() {
    size_t bytes = 0, scratch_bytes = 0;
    for (const auto& [_, held] : granules) bytes += held.size() * kGranule;
    for (const auto& [_, end] : scratch) {
      bytes += round_up(end, kGranule);
      scratch_bytes += round_up(end, 256);
    }
    peak = std::max(peak, bytes);
    scratch_peak = std::max(scratch_peak, scratch_bytes);
  }
};

void peaks_match_model(std::mt19937_64& rng) {
  bool peaks = true, scratch_peaks = true, kept = true;
  for (int round = 0; round < 3000; ++round) {
    HostWriteBacks host(kGranule);
    Model model;
    const int objects = 1 + int(rng() % 6);
    for (int i = 0; i < 40; ++i) {
      const int tid = int(rng() % size_t(objects));
      const size_t begin = rng() % (8 * kGranule), end = begin + rng() % (3 * kGranule);
      switch (rng() % 4) {
        case 0:
        case 1:
          if (tid % 2 == 0) {  // persistent
            host.keep(tid, begin, end);
            for (size_t b = begin; b < end; ++b) model.kept += model.granules[tid].insert(b / kGranule).second * kGranule;
          } else {
            host.write_scratch(tid, end);
            model.scratch[tid] = std::max(model.scratch[tid], end);
          }
          break;
        case 2:
          host.release(tid);
          model.granules.erase(tid);
          model.scratch.erase(tid);
          break;
        default:
          host.mark_peak();
          model.mark_peak();
      }
    }
    peaks = peaks && host.peak() == model.peak;
    scratch_peaks = scratch_peaks && host.scratch_peak() == model.scratch_peak;
    kept = kept && host.kept_bytes() == model.kept;
  }
  check(peaks, "the peak is the most held at a mark");
  check(scratch_peaks, "the scratch peak counts scratch alone, in its own alignment");
  check(kept, "kept bytes count every granule kept, again after a release");
}

void one_pass_by_hand() {
  HostWriteBacks host(kGranule);
  host.keep(0, 100, 1100);  // two granules
  host.mark_peak();
  host.keep(0, 1200, 1300);      // in the second already
  host.write_scratch(1, 300);    // a granule, 512 bytes of scratch
  check(host.peak() == 2 * kGranule, "what is held only counts when it is marked");
  host.mark_peak();
  host.release(0);
  host.release(7);  // never written
  host.write_scratch(1, 200);  // within what it has
  host.keep(0, 0, 1);
  host.mark_peak();
  check(host.peak() == 3 * kGranule, "the peak outlives a release");
  check(host.scratch_peak() == 512, "scratch peak");
  check(host.kept_bytes() == 3 * kGranule, "a granule kept again after a release counts again");
}

}  // namespace

int main() {
  std::mt19937_64 rng(1);
  ranges_match_bytes(rng);
  peaks_match_model(rng);
  one_pass_by_hand();
  return flyx::test::finish("host_write_backs_test");
}
