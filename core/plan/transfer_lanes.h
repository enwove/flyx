// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The transfers of one walked pass on a time axis: which job runs when, and at what rate, where the lanes share the
// host's memory bandwidth and the link.  Knows jobs, rates and bytes; no plan, object or step.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace flyx::plan {

// PrefillStepSpeeds::host_ddr_bytes_per_ms as priced. A finite positive value is a hard cap on the DDR bytes/ms the
// stage and copy lanes move together, and on either lane alone; it is never raised toward the lanes' own peaks.
// Zero, negative, or non-finite values turn the contention model off.
double host_ddr_cap(double host_ddr_bytes_per_ms);

// Pass time one more staged (pageable) payload byte costs at least: the stage lane moves it at min(r_stage, cap / 2),
// and in a DDR-bound pass its two DDR bytes take 2 / cap (its H2D byte is paid by either host tier). HostTierAllocator
// only ranks benefit densities, which a constant per-byte cost leaves unchanged, so a cap too small for 2 / cap to be
// representable falls back to 1 / r_stage; price_walk_pass still enforces the cap and refuses such a pass.
double staged_byte_ms(double r_stage, double ddr_cap);

// The FIFO transfer lanes of StepExecutor's ring, the CPU staging thread and the PCIe copy stream (H2D pulls, D2H
// write-backs), plus the in-place reads of Keep::host_read bytes, which the compute stream issues
// inside each step (one step's reads at a time), advanced event by event. A job starts at max(lane free, ready), where
// ready is its issue time raised to the finish of every staging copy it reads. While it runs it moves payload
// at its lane's share of the host DDR cap and of the host-to-device link (share_host_ddr, share_host_ddr_and_link),
// recomputed only when a job starts or finishes, so every job starts and finishes once and a pass costs O(jobs). A job
// whose share never changed ends at start + bytes / rate, the expression of a lone FIFO, so pricing without a binding
// cap is bit-identical to independent lanes. Until an in-place read is added the lanes run exactly the two-lane model.
class TransferLanes {
 public:
  static constexpr int kStage = 0;
  static constexpr int kCopy = 1;
  static constexpr int kMapped = 2;  // in-place reads over the link, issued by the compute stream

  struct Job {
    uint64_t bytes = 0;
    double rate = 0.0;     // uncontended payload bytes/ms
    double ready = 0.0;    // issue time, raised to each finished staging copy it reads
    int pending = 0;  // unfinished predecessors this job reads (staging copies, or a prior write-back for a stage)
    std::vector<int> waiters;  // jobs that may not start before this one finishes (one pull per staging copy; a
                               // write-back can gate several later staging copies of the same object)
    bool on_link = false;  // crosses PCIe host-to-device: an H2D pull or an in-place read
    bool solo = true;      // ran at `rate` throughout
    bool done = false;
    double start = 0.0;
    double end = 0.0;
    double busy_ms = 0.0;  // bytes / rate verbatim when solo, else end - start
  };

  // `link_cap`: the host-to-device link's capacity, shared by H2D pulls and in-place reads (bytes/ms, positive).
  TransferLanes(double ddr_cap, double link_cap, size_t stage_jobs, size_t copy_jobs, size_t mapped_jobs)
      : ddr_cap_(ddr_cap), link_cap_(link_cap) {
    jobs_.reserve(stage_jobs + copy_jobs + mapped_jobs);
    lanes_[kStage].fifo.reserve(stage_jobs);
    lanes_[kCopy].fifo.reserve(copy_jobs);
    lanes_[kMapped].fifo.reserve(mapped_jobs);
  }

  int add(int lane, uint64_t bytes, double rate, double ready, bool on_link = false) {
    const int id = int(jobs_.size());
    Job j;
    j.bytes = bytes;
    j.rate = rate;
    j.ready = ready;
    j.on_link = on_link;
    jobs_.push_back(j);
    lanes_[lane].fifo.push_back(id);
    if (lane == kMapped) has_mapped_ = true;
    return id;
  }

  // Job `waiter_id` may not start before job `predecessor_id` finishes (a pull reading a staging copy, or a
  // staging copy snapshotting pageable bytes a prior write-back must land first). Callers only pass an already
  // issued predecessor (a smaller job id), so these edges cannot cycle.
  void wait_for(int waiter_id, int predecessor_id) {
    if (waiter_id == predecessor_id) return;
    Job& p = jobs_[size_t(predecessor_id)];
    Job& w = jobs_[size_t(waiter_id)];
    if (p.done) {
      w.ready = std::max(w.ready, p.end);
    } else {
      for (const int seen : p.waiters) {
        if (seen == waiter_id) return;
      }
      p.waiters.push_back(waiter_id);
      ++w.pending;
    }
  }

  int size() const { return int(jobs_.size()); }
  const Job& job(int id) const { return jobs_[size_t(id)]; }
  double free_at(int lane) const { return lanes_[lane].free_at; }

  bool run_until(int id, std::string* err) {
    while (!jobs_[size_t(id)].done) {
      if (!advance(err)) return false;
    }
    return true;
  }

  bool run_all(std::string* err) {
    while (busy(lanes_[kStage]) || busy(lanes_[kCopy]) || busy(lanes_[kMapped])) {
      if (!advance(err)) return false;
    }
    return true;
  }

 private:
  struct Lane {
    std::vector<int> fifo;
    size_t head = 0;
    int running = -1;
    double rate = 0.0;      // current payload rate of `running`
    double seg_t = 0.0;     // when that rate took effect
    double seg_left = 0.0;  // payload bytes left at seg_t
    double seg_end = 0.0;   // finish time at the current rate
    double free_at = 0.0;   // finish of the lane's last job (StepExecutor's t_stage / t_copy)
  };

  static bool busy(const Lane& l) { return l.running >= 0 || l.head < l.fifo.size(); }

  // Processes the earliest start or finish (and whatever else happens at that instant), then reshares the cap.
  bool advance(std::string* err);
  void start(Lane& l, int id, double t);
  void finish(Lane& l, int id, double end);
  // A share too small for a representable finish time fails here; non-finite step times just propagate.
  bool reshare(double t, std::string* err);

  double ddr_cap_ = 0.0;
  double link_cap_ = 0.0;
  bool has_mapped_ = false;  // an in-place read was added: the link can bind and rates can differ without a cap
  std::vector<Job> jobs_;
  Lane lanes_[3];
};

}  // namespace flyx::plan
