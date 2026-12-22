// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/host_keep_monitor.h"

#include <algorithm>

#include "core/os/log.h"

namespace flyx::exec {
namespace {

// A CUDA session's host bytes always include its checkpoints (FLYX_CHECKPOINTS * ckp_slot_bytes), all its K/V on the
// GPU or not.  Only one with K/V itself in host memory (device-mapped, positions past device_positions, or StrataFlux
// copies) is measured: another would end the measurement with nothing seen.
bool keeps_kv_on_host(const plan::SessionPlan& plan) {
  if (plan.size.host == 0) return false;
  const int dev_pos = std::min(plan.layout.device_positions, plan.size.device_positions);
  return plan.size.host_mapped > 0 || (plan.layout.max_ctx > 0 && dev_pos < plan.layout.max_ctx) ||
         (plan.layout.copy_host > 0 && plan.size.copies > 0);
}

}  // namespace

void HostKeepMonitor::reset(bool verbose) {
  std::lock_guard lock(mu_);
  verbose_ = verbose;
  profile_ = {};
  profile_.exec_working_set = plan::sample_exec_working_set(read_());
  session_.reset();
  done_.store(false);
}

plan::HostKeepProfile HostKeepMonitor::profile() const {
  std::lock_guard lock(mu_);
  return profile_;
}

std::optional<os::HostMemory> HostKeepMonitor::begin(const plan::SessionPlan& plan) const {
  if (!keeps_kv_on_host(plan) || done_.load(std::memory_order_acquire)) return std::nullopt;
  std::lock_guard lock(mu_);
  if (done_.load(std::memory_order_relaxed) || host_.used() != plan.size.host) return std::nullopt;
  return read_();
}

void HostKeepMonitor::allocated(const plan::SessionPlan& plan, const os::HostMemory& before, uint64_t snapshots) {
  if (!keeps_kv_on_host(plan)) return;
  const os::HostMemory after = read_();
  std::lock_guard lock(mu_);
  if (done_.load(std::memory_order_relaxed) || host_.used() != plan.size.host) return;
  Session s{before, plan.size.host, plan.size.host_mapped, snapshots, {}};
  if (plan::observe_first_session(&profile_, before, after, s.host, s.host_mapped, /*allow_decrease=*/false, 0, 0,
                                  &s.at_alloc))
    say("session alloc");
  session_ = s;
}

void HostKeepMonitor::first_request_done(uint64_t snapshots) {
  if (done_.load(std::memory_order_acquire)) return;
  std::lock_guard lock(mu_);
  if (!session_) return;
  const os::HostMemory after = read_();
  const Session s = *session_;
  session_.reset();
  done_.store(true, std::memory_order_release);
  // Another session, or the snapshot store, changed the host memory meanwhile.
  if (host_.used() != s.host || snapshots != s.snapshots) return;
  if (plan::observe_first_session(&profile_, s.before, after, s.host, s.host_mapped, /*allow_decrease=*/true,
                                  s.at_alloc.extra, s.at_alloc.pin_overhead_ppm))
    say("measured");
}

bool HostKeepMonitor::pending() const {
  if (done_.load(std::memory_order_acquire)) return false;
  std::lock_guard lock(mu_);
  return session_.has_value();
}

void HostKeepMonitor::say(const char* what) const {
  if (!verbose_) return;
  log::info("flyx: host_keep %s (%s extra, pin overhead %.2f%%, cgroup_kernel=%d)", what,
            gb(profile_.measured_extra).c_str(), double(profile_.pin_overhead_ppm) / 10000.0,
            profile_.cgroup_kernel_accounted ? 1 : 0);
}

}  // namespace flyx::exec
