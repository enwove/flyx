// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How the tail-of-pass decode restore shares the link with critical pulls (backends/cuda/runtime/paged/
// restore_pacing.h), on a model of one copy engine that takes copies in the order they reach it:
//   - a chunk is what the measured link moves in the latency budget, whole granules, within [1, 64] granules: a PCIe
//     Gen5 x16 link takes about four times the chunk of a Gen5 x4 one, and both wait the same time behind one;
//     an unmeasured link takes the fallback;
//   - the link rate is measured from the restore's own chunks (a moving average), short copies not counted;
//   - a critical pull issued while background chunks stream waits for at most the two chunks in flight, about two
//     budgets, on either link, where one unchunked restore would have held it for the whole restore;
//   - while a pull is being issued (CriticalTransferGate held) no chunk is issued: the pull reaches the engine first;
//   - the restore's own jobs leave its queue critical first, then by earliest deadline step, then in arrival order.
// No GPU.
#include "backends/cuda/runtime/paged/restore_pacing.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <thread>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::cuda::paged;

namespace {

constexpr size_t kMiB = size_t(1) << 20;
constexpr size_t kGranule = 2 * kMiB;  // the device pool's VMM granule on current drivers (any granule works)
// Effective H2D rates in bytes a millisecond: PCIe Gen5 x16 (~55 GB/s) and the same link at x4 (~13.7 GB/s).
constexpr double kGen5x16 = 55e6;
constexpr double kGen5x4 = 13.7e6;

void chunk_scales_with_link() {
  const RestoreChunking c = restore_chunking(kGranule);
  check(c.min_chunk == kGranule && c.max_chunk == 64 * kGranule && c.fallback == 8 * kGranule,
        "chunking: bounds and fallback in granules");
  const size_t fast = restore_chunk_bytes(kGen5x16, kRestoreLatencyBudgetMs, c);
  const size_t slow = restore_chunk_bytes(kGen5x4, kRestoreLatencyBudgetMs, c);
  check(fast % kGranule == 0 && slow % kGranule == 0, "chunking: whole granules");
  check(fast > slow, "chunking: a faster link takes longer chunks");
  check(fast >= 3 * slow && fast <= 5 * slow, "chunking: x16 against x4 is about four times the chunk");
  // Both links take about the budget per chunk (rounding down to granules only shortens it).
  const double fast_ms = double(fast) / kGen5x16, slow_ms = double(slow) / kGen5x4;
  check(fast_ms <= kRestoreLatencyBudgetMs && fast_ms > kRestoreLatencyBudgetMs - double(kGranule) / kGen5x16,
        "chunking: Gen5 x16's chunk is the budget, to a granule");
  check(slow_ms <= kRestoreLatencyBudgetMs && slow_ms > kRestoreLatencyBudgetMs - double(kGranule) / kGen5x4,
        "chunking: Gen5 x4's chunk is the budget, to a granule");
  check(restore_chunk_bytes(0, kRestoreLatencyBudgetMs, c) == c.fallback &&
            restore_chunk_bytes(-1, kRestoreLatencyBudgetMs, c) == c.fallback,
        "chunking: an unmeasured link takes the fallback");
  check(restore_chunk_bytes(1e12, kRestoreLatencyBudgetMs, c) == c.max_chunk, "chunking: no chunk past the cap");
  check(restore_chunk_bytes(1e3, kRestoreLatencyBudgetMs, c) == c.min_chunk, "chunking: no chunk under a granule");
  // Another granule: the same rule, other bounds.
  const RestoreChunking big = restore_chunking(32 * kMiB);
  check(restore_chunk_bytes(kGen5x4, kRestoreLatencyBudgetMs, big) == 32 * kMiB,
        "chunking: a coarse granule rounds the slow link's chunk up to one granule");
  check(restore_chunking(0).granule == 1, "chunking: no granule is one byte, never a division by zero");
}

void link_rate_is_measured() {
  LinkRateMeter meter(kGranule);
  check(meter.bytes_per_ms() == 0 && meter.samples() == 0, "meter: unmeasured at first");
  meter.add(kGranule / 2, 0.001);  // a short copy: its launch, not the link
  meter.add(0, 1.0);
  meter.add(8 * kMiB, 0.0);
  check(meter.samples() == 0, "meter: short, empty and untimed copies are not counted");
  meter.add(size_t(kGen5x4 * 2), 2.0);
  check(meter.bytes_per_ms() == kGen5x4, "meter: the first sample is the rate");
  for (int i = 0; i < 40; ++i) meter.add(size_t(kGen5x16 * 2), 2.0);
  check(meter.bytes_per_ms() > 0.99 * kGen5x16 && meter.bytes_per_ms() <= kGen5x16,
        "meter: follows a faster link within a few dozen chunks");
}

// One copy engine, FIFO across streams: a background restore of `restore_bytes` cut into chunks (two in flight, the
// worker issuing the next once the older finishes), and a critical pull issued at `pull_at_ms`.  The time the pull
// waits behind background copies.
double pull_wait_ms(double link, size_t restore_bytes, size_t chunk, double pull_at_ms) {
  // Completion times of the chunks as the worker issues them: chunk i is issued when chunk i - 2 has finished.
  std::vector<double> issue, done;
  double engine_free = 0;
  for (size_t off = 0, i = 0; off < restore_bytes; off += chunk, ++i) {
    const double at = i < 2 ? 0.0 : done[i - 2];
    issue.push_back(at);
    const double start = std::max(at, engine_free);
    engine_free = start + double(std::min(chunk, restore_bytes - off)) / link;
    done.push_back(engine_free);
  }
  // The pull reaches the engine behind every chunk issued before it.
  double ahead_done = pull_at_ms;
  for (size_t i = 0; i < issue.size(); ++i)
    if (issue[i] <= pull_at_ms) ahead_done = std::max(ahead_done, done[i]);
  return ahead_done - pull_at_ms;
}

void critical_pull_waits_two_chunks_at_most() {
  const RestoreChunking c = restore_chunking(kGranule);
  const size_t restore = 2048 * kMiB;  // a decode restore of 2 GiB
  for (const double link : {kGen5x16, kGen5x4}) {
    const size_t chunk = restore_chunk_bytes(link, kRestoreLatencyBudgetMs, c);
    double worst = 0;
    for (double at = 0.05; at < double(restore) / link; at += 0.37)
      worst = std::max(worst, pull_wait_ms(link, restore, chunk, at));
    const std::string name = link == kGen5x16 ? "Gen5 x16" : "Gen5 x4";
    check(worst <= 2 * kRestoreLatencyBudgetMs + 1e-9, "pacing: " + name + ": a pull waits two budgets at most");
    const double unchunked = pull_wait_ms(link, restore, restore, 0.05);
    check(unchunked > 5 * worst, "pacing: " + name + ": one unchunked restore would hold the pull far longer");
  }
}

void gate_holds_background() {
  CriticalTransferGate gate;
  check(!gate.held() && gate.wait_clear() == 0, "gate: clear when no pull is issued");
  std::vector<std::string> engine;  // what reaches the copy engine, in order
  std::atomic<bool> holding{false}, release{false};
  std::thread pull([&] {
    CriticalTransferGate::Hold hold(&gate);
    holding.store(true);
    while (!release.load()) std::this_thread::yield();
    engine.push_back("pull");  // the pull's copies queued while held
  });
  while (!holding.load()) std::this_thread::yield();
  check(gate.held(), "gate: held while a pull is issued");
  std::thread background([&] {
    (void)gate.wait_clear();
    engine.push_back("chunk");
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  release.store(true);
  pull.join();
  background.join();
  check(engine == std::vector<std::string>({"pull", "chunk"}), "gate: a chunk issued during a pull follows it");
  check(!gate.held(), "gate: released with its hold");
  {
    CriticalTransferGate::Hold a(&gate), b(&gate);
    check(gate.held(), "gate: nested holds");
  }
  check(!gate.held(), "gate: clear after nested holds");
  CriticalTransferGate::Hold none(nullptr);  // no executor: nothing held
  check(!gate.held(), "gate: a null hold holds nothing");
}

struct Job {
  int id = 0;
  TransferTicket ticket;
};

void deadline_first_order() {
  check(transfer_before({true, 9, 5}, {false, 0, 0}), "order: critical before background whatever the deadline");
  check(transfer_before({false, 2, 9}, {false, 3, 0}), "order: earlier deadline first");
  check(transfer_before({false, 2, 1}, {false, 2, 2}) && !transfer_before({false, 2, 2}, {false, 2, 2}),
        "order: arrival order within a deadline, strict");
  std::deque<Job> q;
  uint64_t seq = 0;
  push_by_deadline(q, Job{1, {false, 4, ++seq}});
  push_by_deadline(q, Job{2, {false, 0, ++seq}});
  push_by_deadline(q, Job{3, {false, 4, ++seq}});
  push_by_deadline(q, Job{4, {true, 7, ++seq}});
  push_by_deadline(q, Job{5, {true, 2, ++seq}});
  push_by_deadline(q, Job{6, {false, 0, ++seq}});
  std::vector<int> order;
  for (const Job& j : q) order.push_back(j.id);
  check(order == std::vector<int>({5, 4, 2, 6, 1, 3}),
        "order: critical by deadline, then background by deadline, arrival order kept");
  // A schedule already in order (the tail preload's: ready step ascending) keeps its order: nothing reordered.
  std::deque<Job> sorted;
  for (int i = 0; i < 6; ++i) push_by_deadline(sorted, Job{i, {false, i / 2, ++seq}});
  bool same = true;
  for (int i = 0; i < 6; ++i) same = same && sorted[size_t(i)].id == i;
  check(same, "order: a sorted schedule is kept as it came");
}

void telemetry_resets() {
  RestoreTelemetry t;
  t.chunks = 3;
  t.gate_wait_ns = 7;
  t.link_bytes_per_ms = 9;
  t.reset();
  check(t.chunks.load() == 0 && t.gate_wait_ns.load() == 0 && t.link_bytes_per_ms.load() == 0,
        "telemetry: reset clears every count");
}

}  // namespace

int main() {
  chunk_scales_with_link();
  link_rate_is_measured();
  critical_pull_waits_two_chunks_at_most();
  gate_holds_background();
  deadline_first_order();
  telemetry_resets();
  return flyx::test::finish("restore_pacing_test");
}
