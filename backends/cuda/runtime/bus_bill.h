// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <map>
#include <deque>
#include <vector>
#include <thread>

#include "flyx/backend_abi.h"

struct flyx_seq;
namespace flyx::cuda {
struct Pass;
struct PcieCounters {
  uint64_t value[2]{};
  int64_t sample_us[2]{};
  bool narrow[2]{}, valid = false;
  double max_bytes_s = 512e9;
};
PcieCounters pcie_counters(bool query_cap);
flyx_bus_bill latest_bus_bill();
void forget_bus_bill(const flyx_bmodel* owner);

class BusBill {
 public:
  BusBill(const flyx_bmodel* owner, int interval, uint32_t path, int hosted);
  ~BusBill();
  struct OpenMaintenance {
    flyx_bus_interval traffic{};
    double start_s = 0;
    bool present = false, valid = false, shared = false;
  };
  static OpenMaintenance open_session(flyx_bmodel* m, flyx_seq* s);
  void take_open_maintenance(OpenMaintenance& open);
  // A decoding round's launch: whether its round is audited, its visits charged (a fixed-width one of every interval
  // launches while the request decodes alone); its sample counts once the round went out (audited).
  bool launch(bool fixed);
  void audited();
  void submitted(const Pass& ps);
  void committed(int position, int tokens);
  struct Visit {
    size_t begin, end;
    flyx_bus_class kind;
    int represents;
  };
  std::vector<Visit> visits(const Pass& ps, size_t begin, size_t end) const;
  void mark(flyx_seq* s);
  void charge(flyx_seq* s, flyx_bus_class kind, int represents = 1);
  bool decoding() const { return launches_ != 0; }
  void finish_copy_transition(flyx_seq* s);
  void end_decode();
  void publish(bool verbose);
 private:
  using Clock = std::chrono::steady_clock;
  struct Stamp {
    Clock::time_point time;
    uint64_t bytes[2]{};
  };
  Stamp read_locked();
  // A stamp now, on the calling thread (a visit's edge, a request's): its counter read is timed for the verbose log.
  Stamp read();
  // The reference windows' edges, read by the sampler thread so that no round's completion waits for the counters.
  enum class Edge { none, start, end };
  void request(Edge edge);
  void sample_loop();
  static void add(flyx_bus_interval& interval, const Stamp& first, const Stamp& last);
  flyx_bus_bill bill_{};
  struct Geometry {
    uint64_t copy_row = 0;
    std::vector<std::pair<int, uint64_t>> exact_rows;
  };
  std::map<std::pair<const flyx_plan*, int>, Geometry> geometry_;
  std::deque<const Geometry*> pending_;
  const flyx_bmodel* owner_;
  const int interval_;
  uint64_t launches_ = 0, generation_ = 0;
  double cpu_start_ = 0;
  Stamp decode_{}, phase_{}, last_{}, reference_{};
  PcieCounters counters_{};
  bool valid_ = true, stop_ = false;
  // Under mutex_: the sampler's pending reference edge, whether a window is open, and its period between counter reads
  // (narrow counters only: a quarter of the time a full turn takes at the link's top rate, at most kPollMaxMs).
  Edge edge_ = Edge::none;
  bool window_open_ = false;
  int64_t period_us_ = 0;
  static constexpr int kPollMaxMs = 20;
  // Verbose diagnostics: counter reads the decoding thread waited for (visits and request edges) and the sampler's.
  uint64_t caller_reads_ = 0, sampler_reads_ = 0, dropped_windows_ = 0;
  double caller_read_s_ = 0, caller_read_max_s_ = 0, fence_s_ = 0;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::thread poll_;
};
}  // namespace flyx::cuda
