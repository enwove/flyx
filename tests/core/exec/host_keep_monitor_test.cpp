// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The host memory a load's first session and request take past their plan (core/exec/host_keep_monitor.h): one
// measurement a load, over a session with K/V in host memory that holds the only host lease.
#include "core/exec/host_keep_monitor.h"
#include "tests/common/check.h"

using namespace flyx;

namespace {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;

plan::SessionPlan session(uint64_t host, uint64_t mapped) {
  plan::SessionPlan p;
  p.layout.max_ctx = 4096;
  p.layout.device_positions = p.size.device_positions = 4096;
  p.size.host = host;
  p.size.host_mapped = mapped;
  return p;
}

struct Machine {
  os::HostMemory now;
  ResourceLedger host;
  exec::HostKeepMonitor monitor{host, [this] { return now; }};
  Machine() {
    now.total = now.host_total = 64 * kGiB;
    now.available = now.host_available = 48 * kGiB;
    host.set_budget(32 * kGiB);
    monitor.reset(/*verbose=*/false);
  }
  Lease lease(const char* owner, uint64_t bytes) {
    std::string why;
    return host.reserve("session", owner, bytes, &why);
  }
  void grow(uint64_t bytes) {
    now.process_anon += bytes;
    now.host_available -= bytes;
    now.available -= bytes;
  }
};

void check_measured_once() {
  Machine m;
  const plan::SessionPlan s = session(2 * kGiB, 2 * kGiB);
  Lease a = m.lease("a", s.size.host);
  const auto before = m.monitor.begin(s);
  check(before.has_value(), "the first session with host K/V is measured");
  check(!m.monitor.pending(), "nothing pending before its caches are made");
  m.grow(s.size.host + 300 * kMiB);
  m.monitor.allocated(s, *before, 0);
  check(m.monitor.profile().measured_extra == 300 * kMiB, "what its caches took past the plan");
  check(m.monitor.pending(), "pending till its first request ends");
  m.grow(200 * kMiB);
  m.monitor.first_request_done(0);
  check(m.monitor.profile().measured_extra == 500 * kMiB, "... and its first request");
  check(!m.monitor.pending(), "... and no longer after");
  m.grow(4 * kGiB);
  m.monitor.first_request_done(0);
  check(m.monitor.profile().measured_extra == 500 * kMiB, "a later request never raises it");
  check(!m.monitor.begin(s), "... and no later session is measured");
  m.monitor.reset(false);
  check(!m.monitor.profile().has_measurement && m.monitor.begin(s), "a new load measures again");
}

void check_not_measured() {
  Machine m;
  const plan::SessionPlan gpu_only = session(64 * kMiB, 0);  // its checkpoints alone
  Lease a = m.lease("a", gpu_only.size.host);
  check(!m.monitor.begin(gpu_only), "a session with its K/V on the GPU is not measured");
  a.release();

  const plan::SessionPlan s = session(2 * kGiB, 2 * kGiB);
  Lease b = m.lease("b", s.size.host), c = m.lease("c", s.size.host);
  check(!m.monitor.begin(s), "nor one beside another's host lease");
  c.release();
  const auto before = m.monitor.begin(s);
  check(before.has_value(), "alone: measured");
  m.grow(s.size.host);
  m.monitor.allocated(s, *before, 0);
  m.grow(kGiB);
  m.monitor.first_request_done(/*snapshots=*/kGiB);
  check(m.monitor.profile().measured_extra == 0, "parked conversations took host memory meanwhile: not counted");
  check(!m.monitor.begin(s), "the load's one measurement is over");
}

void check_snapshots_held_before() {
  Machine m;
  const plan::SessionPlan s = session(2 * kGiB, 2 * kGiB);
  Lease a = m.lease("a", s.size.host);
  m.grow(kGiB);  // a parked conversation's, before the session is made
  const auto before = m.monitor.begin(s);
  m.grow(s.size.host);
  m.monitor.allocated(s, *before, /*snapshots=*/kGiB);
  m.grow(100 * kMiB);
  m.monitor.first_request_done(/*snapshots=*/kGiB);
  check(m.monitor.profile().measured_extra == 100 * kMiB,
        "the snapshot store held the same bytes from the session's making to its request's end: measured");
}

void check_host_positions() {
  Machine m;
  plan::SessionPlan s = session(kGiB, 0);
  s.layout.device_positions = 1024;  // the rest in pageable host memory
  Lease a = m.lease("a", s.size.host);
  check(m.monitor.begin(s).has_value(), "positions past the GPU's count as host K/V");
  s.layout.device_positions = 4096;
  s.layout.copy_host = 1;
  s.size.copies = 1;
  check(m.monitor.begin(s).has_value(), "... and StrataFlux copies there");
}

}  // namespace

int main() {
  check_measured_once();
  check_not_measured();
  check_snapshots_held_before();
  check_host_positions();
  return flyx::test::finish("host_keep_monitor_test");
}
