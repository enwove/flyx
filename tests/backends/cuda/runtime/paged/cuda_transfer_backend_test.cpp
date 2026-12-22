// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// TransferEngine on the device through CudaTransferBackend's three copy streams and pooled events, moving real bytes:
// the phase switch's swaps as online batches on one TransferLanes (overlapping restores, evictions, bounced and staged
// moves under delay kernels, deferred publishing, recover after a failure; 0 wrong words, and wrong words without
// order_batch on a device whose copies can overtake each other across streams), and the background lane's tail
// restores after compute marks beside critical copies, a low-zone stop and a cancel.
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/cuda_transfer_backend.h"
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace flyx::cuda::transfer_test {
cudaError_t launch_region(uint32_t* words, size_t n, uint32_t seed, bool write, unsigned* errors,
                          unsigned long long delay_cycles, cudaStream_t stream);
}  // namespace flyx::cuda::transfer_test

namespace {

using namespace flyx::cuda::paged;
using flyx::cuda::transfer_test::launch_region;

int g_failed = 0;

#define EXPECT(cond)                                                          \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
      ++g_failed;                                                             \
    }                                                                         \
  } while (0)

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CKT(x) ck((x), #x)

uint32_t pattern_word(uint32_t seed, size_t i) {
  return seed * 0x9E3779B1u + uint32_t(i) * 0x85EBCA77u + uint32_t(i >> 7);
}
void fill(void* p, size_t bytes, uint32_t seed) {
  auto* w = static_cast<uint32_t*>(p);
  for (size_t i = 0; i < bytes / 4; ++i) w[i] = pattern_word(seed, i);
}
size_t count_bad(const void* p, size_t bytes, uint32_t seed) {
  const auto* w = static_cast<const uint32_t*>(p);
  size_t bad = 0;
  for (size_t i = 0; i < bytes / 4; ++i) bad += w[i] != pattern_word(seed, i);
  return bad;
}

constexpr size_t kAlign = 256;

// One device block and one pinned block for every round (bump-allocated, reset per round): no allocation per round.
struct Memory {
  uint8_t* dev = nullptr;
  size_t dev_bytes = 0;
  uint8_t* pinned = nullptr;
  size_t pinned_bytes = 0, pinned_used = 0;
  unsigned* errors = nullptr;

  Memory(size_t device_bytes, size_t host_bytes) : dev_bytes(device_bytes), pinned_bytes(host_bytes) {
    CKT(flyx::cuda::cuda_alloc_device(&dev, dev_bytes));
    CKT(flyx::cuda::cuda_alloc_device(&errors, sizeof(unsigned)));
    CKT(flyx::cuda::cuda_alloc_pinned(&pinned, pinned_bytes));
  }
  ~Memory() {
    (void)cudaDeviceSynchronize();
    (void)cudaFree(dev);
    (void)cudaFree(errors);
    (void)cudaFreeHost(pinned);
  }
  Memory(const Memory&) = delete;
  Memory& operator=(const Memory&) = delete;
  uint8_t* pin(size_t bytes) {
    const size_t at = (pinned_used + kAlign - 1) / kAlign * kAlign;
    if (at + bytes > pinned_bytes) throw std::runtime_error("test pinned block exhausted");
    pinned_used = at + bytes;
    return pinned + at;
  }
};

uint64_t test_seed() {
  const char* s = std::getenv("FLYX_OPS_SEED");
  return s && *s ? std::strtoull(s, nullptr, 10) : 20261218ull;
}

// The backend refuses what it cannot do.
void test_backend_errors() {
  CudaTransferBackend backend;
  bool threw = false;
  try {
    backend.stream_wait(FenceStream::kCompute, {FenceStream::kH2DCritical, 7});  // a token never recorded
  } catch (const std::logic_error&) {
    threw = true;
  }
  EXPECT(threw);
  threw = false;
  try {
    (void)backend.stream(FenceStream::kCount);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT(threw);
}

// ---- Phase-switch swaps on the device ------------------------------------------------------------------------------
// One TransferLanes (the paged runtime's): random online batches on its critical and d2h streams over 64 blocks of a
// device arena: restores (pinned host to blocks), evictions (blocks to fresh pinned copies, published by deferred work
// that checks every word), bounced moves on the critical stream (a block through a pinned bounce to another block),
// moves staged through the d2h stream (the host waits before their H2D half).  Before each batch's copies a delay
// kernel (0x..10x of 20k cycles) holds its stream, so an unordered copy lands inside the other stream's batch; after
// every write a delayed check kernel reads the block on the writing stream.  A block holds pattern_word(seed, i) of
// its seed; the model gives each block its seed in issue order.  `fail`: an exception part-way, the streams drained
// and recover(), then more batches.  `drop_order`: no order_batch (the mutation: wrong words where the device lets
// copies overtake each other across streams).
struct SwapStats {
  uint64_t batches = 0, copies = 0, waits = 0, deferred = 0, recovered = 0;
  size_t host_bad = 0, device_bad = 0, order_bad = 0, lost = 0;
};

constexpr size_t kSwapBlockWords = 4096;  // 16 KiB
constexpr int kSwapBlocks = 64;

void swap_round(TransferLanes& tl, Memory& mem, std::mt19937_64& rng, bool fail, bool drop_order, SwapStats& st) {
  TransferEngine& lanes = tl.engine;
  const FenceStream kH2d = FenceStream::kH2DCritical, kD2h = FenceStream::kD2H;
  cudaStream_t h2d = tl.backend.stream(kH2d), d2h = tl.backend.stream(kD2h);
  const size_t block_bytes = kSwapBlockWords * 4;
  auto* arena = reinterpret_cast<uint32_t*>(mem.dev);
  uint32_t* scratch = arena + kSwapBlocks * kSwapBlockWords;  // words for the delay kernels (one a stream, a gate)
  auto block = [&](int b) { return arena + size_t(b) * kSwapBlockWords; };
  auto pick = [&](int lo, int hi) { return lo + int(rng() % uint64_t(hi - lo + 1)); };
  mem.pinned_used = 0;
  // The arena's starting contents: block b holds seed 100 + b.
  std::vector<uint32_t> seed(kSwapBlocks);
  for (int b = 0; b < kSwapBlocks; ++b) {
    seed[size_t(b)] = 100 + uint32_t(b);
    uint8_t* h = mem.pin(block_bytes);
    fill(h, block_bytes, seed[size_t(b)]);
    CKT(cudaMemcpy(block(b), h, block_bytes, cudaMemcpyHostToDevice));
  }
  mem.pinned_used = 0;
  CKT(cudaMemset(mem.errors, 0, sizeof(unsigned)));
  uint32_t next_seed = 10000 + uint32_t(rng() % 1000000) * 64;
  // One stream starts behind a long kernel (about a millisecond), so the other's batches run ahead of it: every
  // cross-lane hazard of the round becomes a real overlap unless order_batch orders it.
  CKT(launch_region(scratch + 2 + (rng() % 2), 1, 1, true, mem.errors, 2'000'000ull + rng() % 2'000'000ull,
                    rng() % 2 ? h2d : d2h));
  auto delay = [&](cudaStream_t s, uint32_t* word) {
    const unsigned long long cycles = rng() % 4 == 0 ? 0ull : 20000ull * (1 + rng() % 10);
    CKT(launch_region(word, 1, 1, true, mem.errors, cycles, s));
  };
  auto check_block = [&](int b, cudaStream_t s) {
    CKT(launch_region(block(b), kSwapBlockWords, seed[size_t(b)], false, mem.errors, 20000ull * (rng() % 3), s));
  };
  auto order = [&](FenceStream s, const std::vector<ArenaAccess>& acc) {
    if (!drop_order) lanes.order_batch(s, acc);
  };
  auto work_left = [&] {
    return lanes.deferred_through(kH2d, {kH2d, ~uint32_t(0)}).valid() ||
           lanes.deferred_through(kD2h, {kD2h, ~uint32_t(0)}).valid();
  };
  auto access = [&](int b, int n, bool write) { return ArenaAccess{size_t(b) * block_bytes, size_t(n) * block_bytes, write}; };
  std::array<std::vector<uint32_t>, 2> ran;
  std::map<std::pair<int, uint32_t>, int> expected;
  auto defer = [&](FenceRef batch, std::function<void()> fn, bool on_recover) {
    const int l = batch.stream == kH2d ? 0 : 1;
    ++expected[{l, batch.seq}];
    lanes.defer(batch, [&ran, &st, l, s = batch.seq, fn] {
      ran[size_t(l)].push_back(s);
      ++st.deferred;
      if (fn) fn();
    }, on_recover);
  };
  // Half the rounds (every mutated one) work on 8 blocks: batches of the two streams collide often.
  const int nb = drop_order || rng() % 2 ? 8 : kSwapBlocks;
  const int ops = pick(4, 30);
  const int fail_at = fail ? pick(1, ops) : -1;
  for (int op = 0; op < ops; ++op) {
    if (op == fail_at) {
      // A host error part-way (phase_switch's catch): the streams drained, recover() publishes what completed.
      CKT(cudaStreamSynchronize(h2d));
      CKT(cudaStreamSynchronize(d2h));
      const uint64_t before = st.deferred;
      lanes.recover();
      st.recovered += st.deferred - before;
      if (work_left()) ++st.lost;
      for (auto& r : ran) r.clear();
      expected.clear();
    }
    const int kind = pick(0, 99);
    if (kind < 35) {  // restore: 1..3 blocks from one pinned source
      const int n = pick(1, 3), b = pick(0, nb - n);
      const uint32_t s0 = next_seed;
      next_seed += uint32_t(n);
      uint8_t* src = mem.pin(size_t(n) * block_bytes);
      for (int k = 0; k < n; ++k) fill(src + size_t(k) * block_bytes, block_bytes, s0 + uint32_t(k));
      const std::vector<ArenaAccess> acc = {access(b, n, true)};
      order(kH2d, acc);
      delay(h2d, scratch);
      CKT(cudaMemcpyAsync(block(b), src, size_t(n) * block_bytes, cudaMemcpyHostToDevice, h2d));
      for (int k = 0; k < n; ++k) {
        seed[size_t(b + k)] = s0 + uint32_t(k);
        check_block(b + k, h2d);
      }
      const FenceRef batch = lanes.close_batch(kH2d, acc);
      ++st.copies;
      if (rng() % 2) defer(batch, nullptr, false);
    } else if (kind < 70) {  // eviction: 1..2 blocks to a fresh pinned copy, checked when published
      const int n = pick(1, 2), b = pick(0, nb - n);
      uint8_t* dst = mem.pin(size_t(n) * block_bytes);
      std::memset(dst, 0, size_t(n) * block_bytes);
      const std::vector<ArenaAccess> acc = {access(b, n, false)};
      order(kD2h, acc);
      delay(d2h, scratch + 1);
      CKT(cudaMemcpyAsync(dst, block(b), size_t(n) * block_bytes, cudaMemcpyDeviceToHost, d2h));
      const FenceRef batch = lanes.close_batch(kD2h, acc);
      ++st.copies;
      std::vector<uint32_t> want(seed.begin() + b, seed.begin() + b + n);
      defer(batch, [&st, dst, want, block_bytes] {
        for (size_t k = 0; k < want.size(); ++k) st.host_bad += count_bad(dst + k * block_bytes, block_bytes, want[k]);
      }, true);
    } else if (kind < 85) {  // bounced move on the critical stream
      const int a = pick(0, nb - 1), b = pick(0, nb - 1);
      if (a == b) continue;
      uint8_t* bounce = mem.pin(block_bytes);
      const std::vector<ArenaAccess> acc = {access(a, 1, false), access(b, 1, true)};
      order(kH2d, acc);
      delay(h2d, scratch);
      CKT(cudaMemcpyAsync(bounce, block(a), block_bytes, cudaMemcpyDeviceToHost, h2d));
      CKT(cudaMemcpyAsync(block(b), bounce, block_bytes, cudaMemcpyHostToDevice, h2d));
      seed[size_t(b)] = seed[size_t(a)];
      check_block(b, h2d);
      (void)lanes.close_batch(kH2d, acc);
      st.copies += 2;
    } else {  // a move staged through the d2h stream
      const int a = pick(0, nb - 1), b = pick(0, nb - 1);
      if (a == b) continue;
      uint8_t* bounce = mem.pin(block_bytes);
      const std::vector<ArenaAccess> out_acc = {access(a, 1, false)};
      order(kD2h, out_acc);
      delay(d2h, scratch + 1);
      CKT(cudaMemcpyAsync(bounce, block(a), block_bytes, cudaMemcpyDeviceToHost, d2h));
      const FenceRef staged = lanes.close_batch(kD2h, out_acc);
      if (rng() % 2) lanes.wait(staged);
      else lanes.sync(kD2h);
      ++st.waits;
      const std::vector<ArenaAccess> in_acc = {access(b, 1, true)};
      order(kH2d, in_acc);
      delay(h2d, scratch);
      CKT(cudaMemcpyAsync(block(b), bounce, block_bytes, cudaMemcpyHostToDevice, h2d));
      seed[size_t(b)] = seed[size_t(a)];
      check_block(b, h2d);
      (void)lanes.close_batch(kH2d, in_acc);
      st.copies += 2;
    }
    ++st.batches;
    const int poke = pick(0, 99);
    if (poke < 30) {
      lanes.pump();
    } else if (poke < 40) {
      lanes.wait(lanes.deferred_through(kH2d, lanes.last_batch(kH2d)));
      ++st.waits;
    } else if (poke < 45) {
      lanes.sync(rng() % 2 ? kH2d : kD2h);
      ++st.waits;
    }
  }
  lanes.settle();
  if (work_left()) ++st.lost;
  for (int l = 0; l < 2; ++l) {
    if (!std::is_sorted(ran[size_t(l)].begin(), ran[size_t(l)].end())) ++st.order_bad;
    std::map<uint32_t, int> seen;
    for (uint32_t s : ran[size_t(l)]) ++seen[s];
    for (const auto& [k, v] : expected)
      if (k.first == l && seen[k.second] != v) ++st.lost;
  }
  // The arena as the issue order leaves it.
  for (int b = 0; b < kSwapBlocks; ++b) check_block(b, h2d);
  CKT(cudaStreamSynchronize(h2d));
  unsigned errors = 0;
  CKT(cudaMemcpy(&errors, mem.errors, sizeof(unsigned), cudaMemcpyDeviceToHost));
  st.device_bad += errors;
}

// Whether the device lets a copy on one stream overtake a copy on another stream held behind a kernel (in either
// direction).  WDDM runs a process's host-to-device and device-to-host copies in issue order across streams: there a
// missing cross-lane wait cannot corrupt a word, and only fence_program_test's model shows the mutation.
bool copies_reorder_across_streams(TransferLanes& tl, Memory& mem) {
  cudaStream_t h2d = tl.backend.stream(FenceStream::kH2DCritical), d2h = tl.backend.stream(FenceStream::kD2H);
  const size_t bytes = 64 << 10;
  mem.pinned_used = 0;
  uint8_t* old_h = mem.pin(bytes);
  uint8_t* new_h = mem.pin(bytes);
  uint8_t* out = mem.pin(bytes);
  auto* gate = reinterpret_cast<uint32_t*>(mem.dev + bytes);
  bool reorders = false;
  for (int gated_d2h = 0; gated_d2h < 2; ++gated_d2h) {
    std::memset(old_h, 1, bytes);
    std::memset(new_h, 2, bytes);
    std::memset(out, 0, bytes);
    CKT(cudaMemcpy(mem.dev, old_h, bytes, cudaMemcpyHostToDevice));
    if (gated_d2h) {  // the read issued first, held back: a later write overtaking it shows as the new bytes
      CKT(launch_region(gate, 1, 1, true, mem.errors, 5'000'000ull, d2h));
      CKT(cudaMemcpyAsync(out, mem.dev, bytes, cudaMemcpyDeviceToHost, d2h));
      CKT(cudaMemcpyAsync(mem.dev, new_h, bytes, cudaMemcpyHostToDevice, h2d));
    } else {  // the write issued first, held back: a later read overtaking it shows as the old bytes
      CKT(launch_region(gate, 1, 1, true, mem.errors, 5'000'000ull, h2d));
      CKT(cudaMemcpyAsync(mem.dev, new_h, bytes, cudaMemcpyHostToDevice, h2d));
      CKT(cudaMemcpyAsync(out, mem.dev, bytes, cudaMemcpyDeviceToHost, d2h));
    }
    CKT(cudaDeviceSynchronize());
    reorders = reorders || out[0] != (gated_d2h ? 1 : 2);
  }
  mem.pinned_used = 0;
  return reorders;
}

void test_swaps(Memory& mem) {
  const uint64_t seed = test_seed();
  std::mt19937_64 rng(seed ^ 0x5A9Bull);
  TransferLanes tl;
  const bool reorders = copies_reorder_across_streams(tl, mem);
  SwapStats clean, failed, mutated;
  for (int r = 0; r < 150; ++r) swap_round(tl, mem, rng, false, false, clean);
  for (int r = 0; r < 100; ++r) swap_round(tl, mem, rng, true, false, failed);
  for (int r = 0; r < 60; ++r) swap_round(tl, mem, rng, false, true, mutated);
  std::printf("cuda_transfer_backend: swaps (seed %llu): %llu batches, %llu copies, %llu host waits, %llu deferred "
              "items (%llu by recover after a failure in 100 rounds), %llu cross-lane waits: %zu wrong device words, "
              "%zu wrong published host words, %zu order errors, %zu lost; without order_batch: %zu + %zu wrong "
              "words (%s)\n",
              (unsigned long long)seed, (unsigned long long)(clean.batches + failed.batches),
              (unsigned long long)(clean.copies + failed.copies), (unsigned long long)(clean.waits + failed.waits),
              (unsigned long long)(clean.deferred + failed.deferred), (unsigned long long)failed.recovered,
              (unsigned long long)tl.engine.stats().batch_waits, clean.device_bad + failed.device_bad,
              clean.host_bad + failed.host_bad, clean.order_bad + failed.order_bad, clean.lost + failed.lost,
              mutated.device_bad, mutated.host_bad,
              reorders ? "must be caught" : "this device runs H2D and D2H copies in issue order across streams");
  EXPECT(clean.device_bad == 0 && clean.host_bad == 0 && clean.order_bad == 0 && clean.lost == 0);
  EXPECT(failed.device_bad == 0 && failed.host_bad == 0 && failed.order_bad == 0 && failed.lost == 0);
  EXPECT(failed.recovered > 0);
  EXPECT(tl.engine.stats().batch_waits > 0);
  if (reorders) EXPECT(mutated.device_bad + mutated.host_bad > 0);
}

// ---- Tail restores on the background lane ---------------------------------------------------------------------------
// The lane on the device: restores into blocks a delayed compute kernel writes first (each restore follows its compute
// mark), chunked at a 64 KiB granule, while critical copies are issued through run_now on the same lanes; drain, then
// bg_sync, and every restored block holds its restore's bytes.  Then a low-zone stop and a cancel.
void test_background_lane(Memory& mem, cudaStream_t compute) {
  std::mt19937_64 rng(test_seed() ^ 0xBAC4ull);
  CudaTransferBackend::BackgroundHooks hooks;
  hooks.granule = [] { return size_t(64) << 10; };
  hooks.host_busy = [] { return false; };
  hooks.copy_pageable = [](uint8_t* dst, const uint8_t* src, size_t bytes, cudaStream_t stream,
                           const std::function<bool()>& before_chunk) {
    for (size_t off = 0; off < bytes; off += size_t(64) << 10) {
      if (!before_chunk()) return;
      CKT(cudaMemcpyAsync(dst + off, src + off, std::min(bytes - off, size_t(64) << 10), cudaMemcpyHostToDevice,
                          stream));
    }
    CKT(cudaStreamSynchronize(stream));  // the pageable source may go once the call returns
  };
  TransferLanes tl(hooks);
  tl.backend.set_compute_stream(compute);
  BackgroundLane& lane = tl.engine.background();
  const size_t block_bytes = size_t(1) << 20;  // 16 granules
  const int blocks = 40;
  mem.pinned_used = 0;
  CKT(cudaMemset(mem.errors, 0, sizeof(unsigned)));
  std::vector<uint8_t*> src(static_cast<size_t>(blocks));
  std::vector<std::vector<uint8_t>> pageable(static_cast<size_t>(blocks));
  std::vector<RestoreJob> jobs;
  std::vector<void*> half_marks;
  for (int b = 0; b < blocks; ++b) {
    auto* words = reinterpret_cast<uint32_t*>(mem.dev + size_t(b) * block_bytes);
    // The compute writes the block (seed 1), slowly; its restore must land after it.  Two marks, one after each
    // half's writes: the first job of each half waits for its half's mark, the jobs after it follow it in the
    // lane's order (and time their chunks).
    CKT(launch_region(words, block_bytes / 4, 1, true, mem.errors, 20000ull * (1 + rng() % 10), compute));
    if (b == blocks / 2 - 1 || b == blocks - 1)
      half_marks.push_back(tl.backend.mark(PassMark::kCompute, half_marks.size(), compute));
    RestoreJob j;
    j.tid = b;
    j.dst = mem.dev + size_t(b) * block_bytes;
    j.bytes = block_bytes;
    j.pool_offset = size_t(b);
    j.pinned = b % 5 != 4;
    if (j.pinned) {
      src[size_t(b)] = mem.pin(block_bytes);
      fill(src[size_t(b)], block_bytes, 500 + uint32_t(b));
      j.src = src[size_t(b)];
    } else {
      pageable[size_t(b)].resize(block_bytes);
      fill(pageable[size_t(b)].data(), block_bytes, 500 + uint32_t(b));
      j.src = pageable[size_t(b)].data();
    }
    j.ticket.deadline_step = b;
    jobs.push_back(std::move(j));
  }
  jobs[0].after = {half_marks[0]};
  jobs[size_t(blocks / 2)].after = {half_marks[1]};
  lane.arm();
  lane.reset_telemetry();
  lane.submit(jobs);
  // Critical copies while the lane runs: each is issued under a hold.
  uint8_t* crit_src = mem.pin(block_bytes);
  fill(crit_src, block_bytes, 77);
  uint8_t* crit_dst = mem.dev + size_t(blocks + 1) * block_bytes;
  for (int i = 0; i < 16; ++i) {
    (void)tl.engine.run_now({}, [&](void* stream) {
      CKT(cudaMemcpyAsync(crit_dst, crit_src, block_bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    });
  }
  tl.engine.settle();
  std::vector<RestoreDone> done;
  const std::exception_ptr err = lane.drain(false, &done);
  tl.backend.bg_sync();
  EXPECT(!err);
  EXPECT(done.size() == size_t(blocks));
  CKT(cudaStreamSynchronize(compute));
  std::vector<uint8_t> back(block_bytes);
  size_t bad = 0;
  for (int b = 0; b < blocks; ++b) {
    CKT(cudaMemcpy(back.data(), mem.dev + size_t(b) * block_bytes, block_bytes, cudaMemcpyDeviceToHost));
    bad += count_bad(back.data(), block_bytes, 500 + uint32_t(b));
  }
  CKT(cudaMemcpy(back.data(), crit_dst, block_bytes, cudaMemcpyDeviceToHost));
  bad += count_bad(back.data(), block_bytes, 77);
  const RestoreTelemetry& tel = lane.telemetry();
  std::printf("cuda_transfer_backend: background lane: %d restores (%d pageable) after the compute's marks, %llu "
              "chunks of %.0f KiB (link %.2f GB/s), %llu waits behind critical copies, 16 critical copies: %zu wrong "
              "words\n",
              blocks, (blocks + 1) / 5, (unsigned long long)tel.chunks.load(), double(tel.chunk_bytes.load()) / 1024.0,
              double(tel.link_bytes_per_ms.load()) / 1e6, (unsigned long long)tel.critical_waits.load(), bad);
  EXPECT(bad == 0);
  size_t pinned_bytes = 0;
  for (const RestoreJob& j : jobs) pinned_bytes += j.pinned ? j.bytes : 0;
  EXPECT(tel.bytes.load() == pinned_bytes && tel.chunks.load() > 0 && tel.link_bytes_per_ms.load() > 0);

  // Low-zone stop under a hold: the queued low-zone restores copy nothing.
  CKT(cudaMemset(mem.dev, 0, size_t(blocks) * block_bytes));
  CKT(cudaDeviceSynchronize());
  lane.arm();
  for (RestoreJob& j : jobs) j.low_zone = j.tid % 2 == 1;
  {
    std::unique_ptr<BackgroundLane::CriticalHold> hold = std::make_unique<BackgroundLane::CriticalHold>(&lane);
    lane.submit(jobs);
    done.clear();
    std::exception_ptr e2;
    std::thread drainer([&] { e2 = lane.drain(true, &done); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    hold.reset();
    drainer.join();
    EXPECT(!e2);
  }
  tl.backend.bg_sync();
  size_t high_bad = 0, low_touched = 0;
  for (int b = 0; b < blocks; ++b) {
    CKT(cudaMemcpy(back.data(), mem.dev + size_t(b) * block_bytes, block_bytes, cudaMemcpyDeviceToHost));
    if (b % 2 == 0) {
      high_bad += count_bad(back.data(), block_bytes, 500 + uint32_t(b));
    } else if (b != 1) {  // job 1 may have been begun when the stop came (it then completes, unreported)
      for (uint8_t x : back) low_touched += x != 0;
    }
  }
  size_t high_done = 0;
  for (const RestoreDone& d : done) high_done += d.tid % 2 == 0;
  EXPECT(high_bad == 0 && high_done == done.size() && high_done == size_t(blocks / 2));
  EXPECT(low_touched == 0);

  // Cancel part-way: the lane works again after arm().
  lane.arm();
  for (RestoreJob& j : jobs) j.low_zone = false;
  lane.submit(jobs);
  lane.cancel();
  tl.backend.bg_sync();
  lane.arm();
  lane.submit(std::vector<RestoreJob>(jobs.begin(), jobs.begin() + 4));
  done.clear();
  EXPECT(!lane.drain(false, &done) && done.size() == 4);
  tl.backend.bg_sync();
  std::printf("cuda_transfer_backend: background lane: low-zone stop kept %zu of %d, cancel and re-arm ok\n",
              high_done, blocks);
}

}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::printf("cuda_transfer_backend_test: no CUDA device, skipping\n");
    return 77;
  }
  const auto t0 = std::chrono::steady_clock::now();
  try {
    cudaStream_t compute = nullptr;
    CKT(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    {
      Memory mem(64u << 20, 128u << 20);
      test_backend_errors();
      test_swaps(mem);
      test_background_lane(mem, compute);
    }
    CKT(cudaStreamDestroy(compute));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "UNCAUGHT: %s\n", e.what());
    ++g_failed;
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (g_failed) {
    std::fprintf(stderr, "cuda_transfer_backend_test: %d checks failed (%.1f s)\n", g_failed, s);
    return 1;
  }
  std::printf("cuda_transfer_backend_test: all checks passed (%.1f s)\n", s);
  return 0;
}
