// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The paged runtime's flat membership sets (backends/cuda/runtime/paged/flat_key_set.h) against std::unordered_set:
// object key 0, duplicates, keys that differ only in high bits (object keys pack kind and owner there), growth past
// the expected size, and table ids past the sized range or negative.  Then time for a plan's ~10^4 keys.  No GPU.
#include "backends/cuda/runtime/paged/flat_key_set.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <unordered_set>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
namespace paged = flyx::cuda::paged;

namespace {

void key_set_basics() {
  paged::FlatU64Set set(4);
  check(!set.contains(0), "an empty set holds no key 0");
  check(set.insert(0), "key 0 goes in");
  check(!set.insert(0), "key 0 goes in once");
  check(set.contains(0) && set.size() == 1, "key 0 is held and counted");
  check(set.insert(~uint64_t(0)) && set.contains(~uint64_t(0)), "the all-ones key goes in");
  // Keys that differ only in their top byte (an ObjectClass) or in the low bits of a part.
  for (uint64_t k = 0; k < 256; ++k) check(set.insert((k << 56) | 1u), "keys differing in their top byte are distinct");
  check(set.size() == 258, "every distinct key counted once (growth past the expected size)");
  for (uint64_t k = 0; k < 256; ++k) check(!set.insert((k << 56) | 1u), "a repeated key is refused after growth");
  check(!set.contains(uint64_t(1) << 40), "an absent key is absent");
}

void key_set_matches_std(size_t rounds) {
  size_t mismatches = 0;
  for (size_t r = 0; r < rounds; ++r) {
    std::mt19937_64 rng(r + 1);
    const size_t n = size_t(rng() % 3000);
    paged::FlatU64Set flat(size_t(rng() % (n + 1)));  // expected sizes below, at and near the real count
    std::unordered_set<uint64_t> ref;
    const uint64_t range = 1 + rng() % 4000;  // small ranges force duplicates; zero appears often
    for (size_t i = 0; i < n; ++i) {
      uint64_t k = rng() % range;
      if (rng() % 4 == 0) k <<= (rng() % 48);
      mismatches += flat.insert(k) != ref.insert(k).second;
    }
    mismatches += flat.size() != ref.size();
    for (size_t i = 0; i < 500; ++i) {
      uint64_t k = rng() % (range * 2);
      if (rng() % 4 == 0) k <<= (rng() % 48);
      mismatches += flat.contains(k) != (ref.count(k) != 0);
    }
  }
  std::printf("FlatU64Set: %zu random rounds against std::unordered_set, %zu mismatches\n", rounds, mismatches);
  check(mismatches == 0, "FlatU64Set answers as std::unordered_set does");
}

void tid_flags() {
  paged::TidFlags flags(8);
  check(!flags.contains(3) && !flags.contains(100) && !flags.contains(-1), "nothing set at first");
  check(flags.insert(3) && !flags.insert(3), "an id goes in once");
  check(flags.insert(100) && flags.contains(100), "an id past the sized range goes in");
  check(flags.insert(-1) && !flags.insert(-1) && flags.contains(-1), "a negative id goes in once");
  check(!flags.contains(-2) && !flags.contains(4) && !flags.contains(99), "other ids stay out");
  size_t mismatches = 0;
  std::mt19937 rng(5);
  paged::TidFlags many(64);
  std::unordered_set<int> ref;
  for (int i = 0; i < 20000; ++i) {
    const int tid = int(rng() % 300) - 4;
    if (rng() % 2) {
      mismatches += many.insert(tid) != ref.insert(tid).second;
    } else {
      mismatches += many.contains(tid) != (ref.count(tid) != 0);
    }
  }
  check(mismatches == 0, "TidFlags answers as std::unordered_set<int> does");
}

void bench() {
  constexpr size_t kKeys = 10300;
  std::vector<uint64_t> keys;
  for (uint64_t layer = 0; layer < 40; ++layer) {
    for (uint64_t part = 0; part < 257; ++part) keys.push_back((uint64_t(2) << 56) | (layer << 24) | part);
  }
  keys.resize(kKeys, 7);
  using Clock = std::chrono::steady_clock;
  constexpr int kReps = 20;
  size_t sink = 0;
  const auto t0 = Clock::now();
  for (int r = 0; r < kReps; ++r) {
    std::unordered_set<uint64_t> s;
    s.reserve(kKeys);
    for (uint64_t k : keys) sink += s.insert(k).second;
  }
  const auto t1 = Clock::now();
  for (int r = 0; r < kReps; ++r) {
    paged::FlatU64Set s(kKeys);
    for (uint64_t k : keys) sink += s.insert(k);
  }
  const auto t2 = Clock::now();
  const double old_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kReps;
  const double new_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / kReps;
  std::printf("bench %zu plan keys: std::unordered_set %.3f ms, FlatU64Set %.3f ms (%zu)\n", kKeys, old_ms, new_ms,
              sink);
}

}  // namespace

int main() {
  key_set_basics();
  key_set_matches_std(400);
  tid_flags();
  bench();
  return flyx::test::finish("flat_key_set_test");
}
