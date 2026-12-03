// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The process's CPU core ledger (core/resources/core_ledger.h): the threads the backend's CPU pools take, as many as
// they took by themselves before on a host without a quota (the CPU path's pool the physical cores, the hybrid's
// workers one fewer: pool_threads), within the quota rounded down where there is one; and a lease (a document read)
// taking a core from them under a quota only, once the quota has no room left beside them, never their last one,
// given back when it ends.
#include "core/resources/core_ledger.h"

#include <atomic>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "tests/common/check.h"

namespace {

using flyx::resources::CoreLedger;
using flyx::resources::CpuBudget;
using flyx::resources::pool_threads;
using flyx::test::check;

// On its own thread: a lease taken, `hold` waited for (it holds its core meanwhile), given back.
struct Holder {
  std::thread t;
  std::atomic<bool> took{false}, go{false};
  Holder(CoreLedger& led, bool nest = false) {
    t = std::thread([&led, nest, this] {
      auto l = led.lease();
      CoreLedger::Lease inner;
      if (nest) inner = led.lease();
      took = true;
      while (!go) std::this_thread::yield();
    });
    while (!took) std::this_thread::yield();
  }
  void end() {
    go = true;
    t.join();
  }
};

void without_quota() {
  CoreLedger led({32, 16, 0}, "test CPU");
  check(led.usable() == 16 && led.pools() == 16 && *led.cap() == 16 && led.quota_milli() == 0 &&
            led.brand() == "test CPU",
        "no quota, 16 cores of 32 threads: the pools take the 16 cores (the CPU path's pool before)");
  check(led.pools() - 1 == pool_threads({32, 16, 0}, 64), "  the hybrid's workers one fewer, pool_threads' count");
  {
    auto a = led.lease();
    Holder b(led);
    check(a.held() && led.leases() == 2 && led.pools() == 16,
          "  two document reads: no core taken from the pools without a quota");
    b.end();
  }
  check(led.leases() == 0, "  the leases given back at their end");
  CoreLedger unknown({12, 0, 0});
  check(unknown.pools() == 6, "cores not known: half the hardware threads");
}

void with_quota() {
  CoreLedger led({96, 48, 11.52});
  check(led.usable() == 11 && led.pools() == 11 && led.quota_milli() == 11520,
        "an 11.52-CPU quota on 48 cores: the pools take 11 (the quota rounded down)");
  check(led.pools() - 1 == pool_threads({96, 48, 11.52}, 64), "  the hybrid's workers one fewer, pool_threads' count");
  auto a = led.lease();
  check(a.owns_core() && led.pools() == 10 && *led.cap() == 10,
        "  a document read: the pools 10, the read's core 1: 11 busy");
  {
    auto nested = led.lease();
    check(nested.held() && !nested.owns_core() && led.pools() == 10 && led.leases() == 1,
          "  a lease inside it on the same thread (its text's tokenizing): no core more");
  }
  check(led.pools() == 10, "  the nested lease's end leaves the outer one's core taken");
  Holder other(led, true);
  check(led.pools() == 9 && led.leases() == 2, "  a read on another thread (a lease nested in it too): 9");
  CoreLedger::Lease moved = std::move(a);
  check(!a.held() && !a.owns_core() && moved.held() && moved.owns_core() && led.pools() == 9,
        "  a lease moved keeps its core and clears the moved-from lease");
  CoreLedger::Lease assigned;
  assigned = std::move(moved);
  check(!moved.held() && !moved.owns_core() && assigned.held() && assigned.owns_core() && led.pools() == 9,
        "  a move-assigned lease clears the moved-from lease");
  assigned.release();
  assigned.release();
  check(led.pools() == 10 && led.leases() == 1, "  given back once, however often released");
  other.end();
  check(led.pools() == 11 && led.leases() == 0, "  the other thread's end gives its core back");
  auto again = led.lease();
  check(again.owns_core() && led.pools() == 10, "  this thread's next lease takes a core again");
  {
    CoreLedger separate({8, 4, 3.0});
    auto sep = separate.lease();
    check(sep.owns_core() && separate.leases() == 1 && separate.pools() == 2,
          "  a lease on a distinct CoreLedger on the same thread owns its own core");
  }
  again = CoreLedger::Lease();
  check(led.pools() == 11 && led.leases() == 0, "  a lease replaced by an empty one gives its core back");
  CoreLedger huge({8, 4, 1e12});
  check(huge.quota_milli() == INT32_MAX, "  huge quota clamps quota_milli to INT32_MAX");

  CoreLedger tight({8, 4, 1.5});
  std::vector<std::unique_ptr<Holder>> many;
  for (int i = 0; i < 4; ++i) many.push_back(std::make_unique<Holder>(tight));
  check(tight.usable() == 1 && tight.pools() == 1 && tight.leases() == 4,
        "a quota of 1.5 CPUs, four reads: one thread, never below one");
  for (auto& h : many) h->end();
  check(tight.pools() == 1 && tight.leases() == 0, "  every lease given back");
  CoreLedger more({8, 4, 64});
  check(more.pools() == 4, "a quota above the cores: the cores");
  // A 6-core, 12-thread CPU under an 11.52-CPU quota: the pools' 6 threads leave the quota room for 5 leases.
  CoreLedger roomy({12, 6, 11.52});
  std::vector<std::unique_ptr<Holder>> reads;
  for (int i = 0; i < 5; ++i) reads.push_back(std::make_unique<Holder>(roomy));
  check(roomy.usable() == 6 && roomy.pools() == 6 && roomy.leases() == 5,
        "11.52 CPUs on 6 cores, five reads: the pools keep their 6 threads (11 busy)");
  reads.push_back(std::make_unique<Holder>(roomy));
  check(roomy.pools() == 5 && roomy.leases() == 6, "  a sixth: the quota full, the pools 5");
  for (auto& h : reads) h->end();
  check(roomy.pools() == 6 && roomy.leases() == 0, "  every lease given back: 6");
}

void process_ledger() {
  CoreLedger& led = CoreLedger::process();
  check(&led == &CoreLedger::process() && led.pools() >= 1 && led.pools() == led.usable(),
        "the process's ledger: one, its pools at least one thread, all of the usable cores with no lease");
  std::printf("core ledger here: %d threads, %d cores, quota %.2f: pools %d; CPU \"%s\"\n", led.budget().logical,
              led.budget().cores, led.budget().quota, led.pools(), led.brand().c_str());
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  without_quota();
  with_quota();
  process_ledger();
  return flyx::test::finish("core_ledger_test");
}
