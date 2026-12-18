// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// StepExecutor on the device with the fences its fence program gives it (fence_program.h's plan_step_fences): random
// passes over a small streaming arena whose granules are reused as soon as the step lists allow, pulls from pinned
// host copies (pull_before_first and pull_for_next, pull_ahead 1..3), allocations, a workspace in the arena and
// write-backs.  Each step's compute waits a random 1x..10x delay, checks every word it reads (the pulls and
// allocations it uses) against the pattern the pass's sequential meaning puts there, writes what it produces, and
// poisons every range it releases; random delays on the copy stream push pulls and write-backs late.  A copy ordered
// too early overwrites a word a compute still checks, a compute ordered too early overwrites what a write-back still
// reads, a late one reads poison: every pass must end with 0 wrong words and write-backs equal to what compute wrote.
// The negative control drops every planned fence: some passes must then show wrong words.
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/staging_ring.h"
#include "backends/cuda/runtime/paged/step_executor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace flyx::cuda::transfer_test {
cudaError_t launch_region(uint32_t* words, size_t n, uint32_t seed, bool write, unsigned* errors,
                          unsigned long long delay_cycles, cudaStream_t stream);
}  // namespace flyx::cuda::transfer_test

namespace {

using namespace flyx::cuda::paged;
using flyx::cuda::transfer_test::launch_region;

int g_failed = 0;

#define EXPECT(cond)                                                       \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failed;                                                          \
    }                                                                      \
  } while (0)

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CKT(x) ck((x), #x)

uint32_t pattern_word(uint32_t seed, size_t i) {
  return seed * 0x9E3779B1u + uint32_t(i) * 0x85EBCA77u + uint32_t(i >> 7);
}
constexpr uint32_t kPoisonSeed = 0xDEAD;

using Rng = std::mt19937_64;
int pick(Rng& rng, int lo, int hi) { return lo + int(rng() % uint64_t(hi - lo + 1)); }
bool chance(Rng& rng, int percent) { return int(rng() % 100) < percent; }

// A piece of the pass: its object, arena granules, the steps whose compute reads it and the seed of its words.
struct Piece {
  enum Kind { kPull, kAllocate, kWriteBack } kind = kPull;
  int object = -1;
  size_t arena_offset = 0, bytes = 0;
  int issuer = -1;  // a pull's issuing step (-1: pull_before_first)
  int first_read = 0, last_read = -1;  // compute(s) checks it for s in [first_read, last_read]
  int written = -1;                    // an allocation's or write-back's producing step
  uint32_t seed = 0;
};

struct Pass {
  StepLists lists;
  std::vector<Piece> pieces;
  std::vector<uint32_t> ws_seed;  // per step: the workspace's words (0: no workspace in the arena)
};

// Granules are reused as soon as their last use is earlier than a new piece's first access (pulls: their issuing
// step), the order the step lists' validation and the fences must keep.
Pass random_pass(Rng& rng, ObjectTable& table, size_t granule, int arena_granules, uint8_t* pinned,
                 size_t pinned_bytes, int ws_object) {
  Pass pass;
  StepLists& l = pass.lists;
  const int n = pick(rng, 3, 14);
  l.pull_ahead = std::min(n, pick(rng, 1, 3));
  l.workspace_object = chance(rng, 70) ? ws_object : -1;
  l.steps.resize(size_t(n));
  pass.ws_seed.assign(size_t(n), 0);
  std::vector<int> busy(size_t(arena_granules), -1);
  size_t pinned_used = 0;
  uint32_t next_seed = uint32_t(rng() % 100000) * 16 + 1;
  auto range = [&](int step, int granules) -> int {
    for (int tries = 0; tries < 16; ++tries) {
      const int lo = pick(rng, 0, arena_granules - granules);
      bool ok = true;
      for (int g = lo; g < lo + granules && ok; ++g) ok = busy[size_t(g)] < step;
      if (ok) return lo;
    }
    return -1;
  };
  auto mark = [&](int lo, int granules, int through) {
    for (int g = lo; g < lo + granules; ++g) busy[size_t(g)] = std::max(busy[size_t(g)], through);
  };
  auto object = [&](Piece::Kind kind, size_t bytes, uint32_t seed) {
    ObjectDesc d;
    d.name = "poison_piece";
    d.va_bytes = bytes;
    d.bytes = bytes;
    if (kind == Piece::kPull) {
      if (pinned_used + bytes > pinned_bytes) throw std::runtime_error("test pinned block exhausted");
      uint8_t* host = pinned + pinned_used;
      pinned_used += bytes;
      auto* w = reinterpret_cast<uint32_t*>(host);
      for (size_t i = 0; i < bytes / 4; ++i) w[i] = pattern_word(seed, i);
      d.external_host = host;
      d.external_host_bytes = bytes;
      d.has_host_copy = true;
    } else {
      d.kind = ObjectClass::kv_exact;
    }
    return table.add_object(d);
  };
  auto pull = [&](int issuer, int target, std::vector<StepPiece>* list) {
    const int granules = pick(rng, 1, 2);
    const int lo = range(issuer < 0 ? 0 : issuer, granules);
    if (lo < 0) return;
    Piece p;
    p.kind = Piece::kPull;
    p.bytes = size_t(granules) * granule;
    p.arena_offset = size_t(lo) * granule;
    p.issuer = issuer;
    p.first_read = target;
    p.last_read = std::min(n - 1, target + pick(rng, 0, 2));
    p.seed = next_seed++;
    p.object = object(Piece::kPull, p.bytes, p.seed);
    const StepPiece sp{p.object, 0, p.bytes, 0, p.arena_offset};
    list->push_back(sp);
    l.steps[size_t(p.last_read)].release.push_back(sp);
    mark(lo, granules, p.last_read);
    pass.pieces.push_back(p);
  };
  for (int k = 0, m = pick(rng, 0, 2); k < m; ++k) pull(-1, 0, &l.pull_before_first);
  for (int s = 0; s < n; ++s) {
    StepEntry& st = l.steps[size_t(s)];
    if (l.workspace_object >= 0 && chance(rng, 70)) {
      const int lo = range(s, 1);
      if (lo >= 0) {
        st.workspace_arena_offset = size_t(lo) * granule;
        st.workspace_bytes = granule;
        pass.ws_seed[size_t(s)] = next_seed++;
        mark(lo, 1, s);
      }
    }
    for (int k = 0, m = pick(rng, 0, 2); k < m; ++k) {
      const bool wb = chance(rng, 35);
      const int granules = pick(rng, 1, 2);
      const int lo = range(s, granules);
      if (lo < 0) continue;
      Piece p;
      p.kind = wb ? Piece::kWriteBack : Piece::kAllocate;
      p.bytes = size_t(granules) * granule;
      p.arena_offset = size_t(lo) * granule;
      p.written = s;
      p.first_read = s + 1;
      p.last_read = wb && chance(rng, 50) ? s : std::min(n - 1, s + pick(rng, 0, 2));
      p.seed = next_seed++;
      p.object = object(p.kind, p.bytes, p.seed);
      const StepPiece sp{p.object, 0, p.bytes, 0, p.arena_offset};
      st.allocate.push_back(sp);
      if (wb) st.write_back.push_back(sp);
      l.steps[size_t(p.last_read)].release.push_back(sp);
      mark(lo, granules, p.last_read);
      pass.pieces.push_back(p);
    }
    if (s + l.pull_ahead < n)
      for (int k = 0, m = pick(rng, 0, 2); k < m; ++k) pull(s, s + l.pull_ahead, &st.pull_for_next);
  }
  return pass;
}

struct Totals {
  long passes = 0, fences = 0, checked_words = 0, wrong_words = 0, wrong_write_backs = 0, refused = 0;
  long fault_passes = 0, fault_caught = 0;
};

// Runs one pass on the device and checks it.  `drop_fences`: the negative control.
void run_pass(Rng& rng, PagePool& dev_pool, PagePool& host_pool, uint8_t* pinned, size_t pinned_bytes,
              unsigned* errors, uint32_t* spin_word, bool drop_fences, Totals& t) {
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  const size_t granule = dev_pool.granule();
  const int arena_granules = pick(rng, 6, 12);
  table.ensure_stream_arena(size_t(arena_granules) * granule);
  ObjectDesc ws;
  ws.name = "poison_ws";
  ws.kind = ObjectClass::workspace;
  ws.va_bytes = granule;
  const int ws_object = table.add_object(ws);
  Pass pass = random_pass(rng, table, granule, arena_granules, pinned, pinned_bytes, ws_object);
  const StepLists& l = pass.lists;
  const int n = int(l.steps.size());

  flyx::cuda::CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  long fences = 0;
  exec.set_fence_fault_for_test([&](std::vector<StepFences>& f) {
    for (const StepFences& x : f) fences += (x.pull_after_compute >= 0) + (x.compute_after_writeback >= 0);
    if (drop_fences)
      for (StepFences& x : f) x.pull_after_compute = x.compute_after_writeback = -1;
  });
  // Copy-heavy or compute-heavy delays (1x..10x a base): a missing fence shows when the side it waits for is slow.
  const bool slow_compute = chance(rng, 50);
  const unsigned long long base = 40000ull;
  auto delay = [&](bool slow_side) { return slow_side ? base * unsigned(pick(rng, 1, 10)) : base / 8; };
  CKT(cudaMemset(errors, 0, sizeof(unsigned)));
  try {
    exec.start_pass(l, compute);
  } catch (const std::logic_error& e) {
    ++t.refused;
    std::fprintf(stderr, "refused: %s\n", e.what());
    return;
  }
  long checked = 0;
  for (int s = 0; s < n; ++s) {
    if (chance(rng, 50))
      CKT(launch_region(spin_word, 1, 0, true, errors, delay(!slow_compute) * 4, exec.copy_stream()));
    exec.begin_step(size_t(s));
    const uint64_t d = delay(slow_compute);
    // Check what this step reads (after the delay), then write what it produces.
    for (const Piece& p : pass.pieces) {
      if (s < p.first_read || s > p.last_read) continue;
      auto* w = reinterpret_cast<uint32_t*>(table.current_device_ptr(p.object, 0, p.bytes));
      CKT(launch_region(w, p.bytes / 4, p.seed, false, errors, d, compute));
      checked += long(p.bytes / 4);
    }
    if (pass.ws_seed[size_t(s)] && l.workspace_object >= 0) {
      auto* w = reinterpret_cast<uint32_t*>(table.current_device_ptr(l.workspace_object, 0, granule));
      CKT(launch_region(w, granule / 4, pass.ws_seed[size_t(s)], true, errors, 0, compute));
    }
    for (const Piece& p : pass.pieces) {
      if (p.written != s) continue;
      auto* w = reinterpret_cast<uint32_t*>(table.current_device_ptr(p.object, 0, p.bytes));
      CKT(launch_region(w, p.bytes / 4, p.seed, true, errors, 0, compute));
    }
    // Poison what this step releases, after its checks: a later piece on these granules must land after the poison
    // (its fence), or a reader of it finds poison.  Write-backs are not poisoned: their copy to the host may still
    // read them after the release (a reader, not ordered against this test's extra write); the host check covers them.
    for (const Piece& p : pass.pieces) {
      if (p.last_read != s || p.kind == Piece::kWriteBack) continue;
      auto* w = reinterpret_cast<uint32_t*>(table.current_device_ptr(p.object, 0, p.bytes));
      CKT(launch_region(w, p.bytes / 4, kPoisonSeed, true, errors, 0, compute));
    }
    if (chance(rng, 50))
      CKT(launch_region(spin_word, 1, 0, true, errors, delay(!slow_compute) * 4, exec.copy_stream()));
    exec.end_step(size_t(s));
  }
  exec.finish_pass();
  CKT(cudaDeviceSynchronize());
  unsigned wrong = 0;
  CKT(cudaMemcpy(&wrong, errors, sizeof(unsigned), cudaMemcpyDeviceToHost));
  long wrong_wb = 0;
  for (const Piece& p : pass.pieces) {
    if (p.kind != Piece::kWriteBack) continue;
    const uint8_t* host = table.get(p.object).host_ptr();
    if (!host) {
      ++wrong_wb;
      continue;
    }
    const auto* w = reinterpret_cast<const uint32_t*>(host);
    for (size_t i = 0; i < p.bytes / 4; ++i) wrong_wb += w[i] != pattern_word(p.seed, i);
  }
  if (drop_fences) {
    ++t.fault_passes;
    t.fault_caught += (wrong > 0 || wrong_wb > 0) && fences > 0;
    return;
  }
  ++t.passes;
  t.fences += fences;
  t.checked_words += checked;
  t.wrong_words += long(wrong);
  t.wrong_write_backs += wrong_wb;
  if (wrong || wrong_wb)
    std::fprintf(stderr, "pass %ld: %u wrong words, %ld wrong write-back words (%d steps, %ld fences)\n", t.passes,
                 wrong, wrong_wb, n, fences);
}

}  // namespace

int main(int argc, char** argv) {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("step_executor_poison_test: no CUDA device, skipped\n");
    return 77;
  }
  const int passes = argc > 1 ? std::max(1, std::atoi(argv[1])) : 120;
  try {
    PagePool dev_pool(/*host=*/false);
    PagePool host_pool(/*host=*/true);
    const size_t pinned_bytes = size_t(96) << 20;
    uint8_t* pinned = nullptr;
    unsigned* errors = nullptr;
    uint32_t* spin_word = nullptr;
    CKT(flyx::cuda::cuda_alloc_pinned(&pinned, pinned_bytes));
    CKT(flyx::cuda::cuda_alloc_device(&errors, sizeof(unsigned)));
    CKT(flyx::cuda::cuda_alloc_device(&spin_word, sizeof(uint32_t)));
    Rng rng(0x9015EDull);
    Totals t;
    for (int k = 0; k < passes; ++k)
      run_pass(rng, dev_pool, host_pool, pinned, pinned_bytes, errors, spin_word, false, t);
    for (int k = 0; k < passes / 2; ++k)
      run_pass(rng, dev_pool, host_pool, pinned, pinned_bytes, errors, spin_word, true, t);
    std::printf("step executor poison: %ld passes, %ld planned fences, %ld words checked, %ld wrong words, %ld wrong "
                "write-back words, %ld refused; dropped fences: %ld of %ld passes caught\n",
                t.passes, t.fences, t.checked_words, t.wrong_words, t.wrong_write_backs, t.refused, t.fault_caught,
                t.fault_passes);
    EXPECT(t.passes == passes && t.refused == 0);
    EXPECT(t.fences > 0 && t.checked_words > 0);
    EXPECT(t.wrong_words == 0 && t.wrong_write_backs == 0);
    EXPECT(t.fault_caught > 0);
    (void)cudaFreeHost(pinned);
    (void)cudaFree(errors);
    (void)cudaFree(spin_word);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "step_executor_poison_test: exception: %s\n", e.what());
    return 1;
  }
  if (g_failed) {
    std::fprintf(stderr, "step_executor_poison_test: %d checks failed\n", g_failed);
    return 1;
  }
  std::printf("step_executor_poison_test: PASSED\n");
  return 0;
}
