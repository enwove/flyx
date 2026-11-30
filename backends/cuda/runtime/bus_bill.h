// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

#include "flyx/backend_abi.h"

struct flyx_seq;
namespace flyx::cuda {
struct PcieCounters {
  uint64_t value[2]{};
  bool narrow[2]{}, valid = false;
  double max_bytes_s = 512e9;
};
PcieCounters pcie_counters(bool query_cap);
flyx_bus_bill latest_bus_bill();

class BusBill {
 public:
  BusBill(int interval, uint32_t path, int hosted);
  ~BusBill();
  bool launch(bool fixed);
  void committed(int tokens);
  void mark(flyx_seq* s);
  void charge(flyx_seq* s, flyx_bus_class kind);
  void scanned(int prefix);
  void end_decode();
  void publish(bool verbose);
 private:
  using Clock = std::chrono::steady_clock;
  struct Stamp {
    Clock::time_point time;
    uint64_t bytes[2]{};
  };
  Stamp read_locked();
  Stamp read();
  static void add(flyx_bus_interval& interval, const Stamp& first, const Stamp& last);
  flyx_bus_bill bill_{};
  const int interval_;
  uint64_t launches_ = 0, generation_ = 0;
  double cpu_start_ = 0;
  Stamp decode_{}, phase_{}, last_{};
  PcieCounters counters_{};
  bool valid_ = true, stop_ = false;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::thread poll_;
};
}  // namespace flyx::cuda
