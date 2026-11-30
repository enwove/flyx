// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The process's CPU core ledger (core/resources/core_ledger.h): the threads the backend's CPU pools take, as many as
// they took by themselves before on a host without a quota (the CPU path's pool the physical cores, the hybrid's
// workers one fewer: pool_threads), within the quota rounded down where there is one; and a lease (a document read)
// taking a core from them under a quota only, never their last one, given back when it ends.
#include "core/resources/core_ledger.h"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "tests/common/check.h"

namespace {

using flyx::resources::CoreLedger;
using flyx::resources::CpuBudget;
using flyx::resources::pool_threads;
using flyx::test::check;

void without_quota() {
  CoreLedger led({32, 16, 0}, "test CPU");
  check(led.usable() == 16 && led.pools() == 16 && *led.cap() == 16 && led.quota_milli() == 0 &&
            led.brand() == "test CPU",
        "no quota, 16 cores of 32 threads: the pools take the 16 cores (the CPU path's pool before)");
  check(led.pools() - 1 == pool_threads({32, 16, 0}, 64), "  the hybrid's workers one fewer, pool_threads' count");
  {
    auto a = led.lease(), b = led.lease();
    check(a.held() && b.held() && led.leases() == 2 && led.pools() == 16,
          "  two document reads: no core taken from the pools without a quota");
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
  check(led.pools() == 10 && *led.cap() == 10, "  a document read: the pools 10, the read's core 1: 11 busy");
  auto b = led.lease();
  check(led.pools() == 9, "  two reads: 9");
  CoreLedger::Lease moved = std::move(a);
  check(!a.held() && moved.held() && led.pools() == 9, "  a lease moved keeps its core");
  moved.release();
  moved.release();
  check(led.pools() == 10 && led.leases() == 1, "  given back once, however often released");
  b = CoreLedger::Lease();
  check(led.pools() == 11 && led.leases() == 0, "  a lease replaced by an empty one gives its core back");

  CoreLedger tight({8, 4, 1.5});
  std::vector<CoreLedger::Lease> many;
  for (int i = 0; i < 4; ++i) many.push_back(tight.lease());
  check(tight.usable() == 1 && tight.pools() == 1, "a quota of 1.5 CPUs: one thread, and never below one");
  many.clear();
  check(tight.pools() == 1 && tight.leases() == 0, "  every lease given back");
  CoreLedger more({8, 4, 64});
  check(more.pools() == 4, "a quota above the cores: the cores");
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
