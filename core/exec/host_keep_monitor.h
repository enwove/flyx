// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Measures what a load's first session and first request take of the host memory past the bytes they were planned at
// (plan::HostKeepProfile), for the memory the next load in this process keeps free (plan::host_keep).
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <utility>

#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/plan/host_keep.h"
#include "core/resources/ledger.h"

namespace flyx::exec {

// One measurement a load, over the first session that keeps K/V in host memory, while it is the only one with a host
// lease: begin() before its caches are made, allocated() after, first_request_done() after its first request; nothing
// is made beside it till then (Scheduler::prepare_next waits while pending()).  Any thread.
class HostKeepMonitor {
 public:
  // host: the ledger the sessions' host leases are taken from.
  explicit HostKeepMonitor(const ResourceLedger& host, std::function<os::HostMemory()> read = os::host_memory)
      : host_(host), read_(std::move(read)) {}

  // A new load, before its files are mapped: nothing measured.
  void reset(bool verbose);
  plan::HostKeepProfile profile() const;
  // The memory before the session of `plan` (its leases taken) is made; nothing where it is not the one to measure.
  std::optional<os::HostMemory> begin(const plan::SessionPlan& plan) const;
  // snapshots: the host bytes the snapshot store holds (parked conversations, memory made ready for the next).
  void allocated(const plan::SessionPlan& plan, const os::HostMemory& before, uint64_t snapshots);
  // Only the load's first completed request counts, so a long-lived server's later requests never raise the
  // measurement; nor does one in which the snapshot store's bytes changed.
  void first_request_done(uint64_t snapshots);
  // A session is measured and its first request has not ended.
  bool pending() const;

 private:
  void say(const char* what) const;

  const ResourceLedger& host_;
  const std::function<os::HostMemory()> read_;
  mutable std::mutex mu_;
  bool verbose_ = false;
  plan::HostKeepProfile profile_;
  // The measured session, between allocated() and first_request_done().
  struct Session {
    os::HostMemory before;
    uint64_t host = 0, host_mapped = 0;  // its planned bytes
    uint64_t snapshots = 0;              // the snapshot store's at allocated()
    plan::SessionObservation at_alloc;
  };
  std::optional<Session> session_;
  std::atomic<bool> done_{false};  // read without mu_ by every later request
};

}  // namespace flyx::exec
