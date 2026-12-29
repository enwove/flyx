// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/transfer_lanes.h"

#include <cmath>
#include <limits>

namespace flyx::plan {
namespace {

// Host DDR bytes each transfer lane moves per payload byte: the CPU staging thread reads a pageable byte and writes
// it into the pinned ring (2); the PCIe copy stream reads (H2D) or writes (D2H) one pinned byte (1).
constexpr double kStageDdrBytesPerByte = 2.0;
constexpr double kCopyDdrBytesPerByte = 1.0;

struct LanePayloadRates {
  double stage = 0.0;  // payload bytes/ms
  double copy = 0.0;
};

// Splits a host DDR cap between the running stage and copy jobs (uncontended payload rates; 0 = lane idle) by
// max-min water-filling over DDR bytes: when both fit, both keep their rates bit-for-bit; otherwise a lane whose
// demand is at most half the cap keeps it and the other lane takes all the rest (no share is left idle), else each
// gets half. One lane alone is still capped at the whole cap.
LanePayloadRates share_host_ddr(double ddr_cap, double stage_rate, double copy_rate) {
  LanePayloadRates r{stage_rate, copy_rate};
  if (!(ddr_cap > 0.0)) return r;
  const double stage_ddr = kStageDdrBytesPerByte * stage_rate;
  const double copy_ddr = kCopyDdrBytesPerByte * copy_rate;
  if (stage_ddr + copy_ddr <= ddr_cap) return r;
  const double half = 0.5 * ddr_cap;
  if (stage_ddr <= half) {
    r.copy = (ddr_cap - stage_ddr) / kCopyDdrBytesPerByte;
  } else if (copy_ddr <= half) {
    r.stage = (ddr_cap - copy_ddr) / kStageDdrBytesPerByte;
  } else {
    r.stage = half / kStageDdrBytesPerByte;
    r.copy = half / kCopyDdrBytesPerByte;
  }
  return r;
}

// Payload bytes/ms of the three flows TransferLanes runs at once (0 = lane idle).
struct FlowRates {
  double stage = 0.0;
  double copy = 0.0;
  double mapped = 0.0;
};

// share_host_ddr with in-place reads running: max-min water-filling over host DDR bytes (stage x2, copy and in-place
// read x1) under the DDR cap when it is on, and, for the flows crossing PCIe host-to-device (the in-place reads and an
// H2D copy; a D2H copy runs the other direction), under that direction's link capacity, where a link byte is one DDR
// byte. The running flows rise at one level until a flow's own rate, the DDR cap or the link stops it; a flow its own
// rate stops keeps that rate bit-for-bit. With the in-place lane idle TransferLanes calls share_host_ddr itself, which
// is this split then (one H2D copy cannot fill the link alone: link_cap is at least its rate).
FlowRates share_host_ddr_and_link(double ddr_cap, double link_cap, const FlowRates& want, bool copy_on_link) {
  constexpr int kFlows = 3;
  const double rate[kFlows] = {want.stage, want.copy, want.mapped};
  const double ddr_per_byte[kFlows] = {kStageDdrBytesPerByte, kCopyDdrBytesPerByte, kCopyDdrBytesPerByte};
  const bool on_link[kFlows] = {false, copy_on_link, true};
  const double inf = std::numeric_limits<double>::infinity();
  double got[kFlows] = {0.0, 0.0, 0.0};
  bool open[kFlows];
  for (int f = 0; f < kFlows; ++f) open[f] = rate[f] > 0.0;
  double ddr_left = ddr_cap;
  double link_left = link_cap;
  for (;;) {  // every round closes at least one flow
    int n_ddr = 0;
    int n_link = 0;
    double level = inf;
    for (int f = 0; f < kFlows; ++f) {
      if (!open[f]) continue;
      ++n_ddr;
      if (on_link[f]) ++n_link;
      level = std::min(level, ddr_per_byte[f] * rate[f]);
    }
    if (n_ddr == 0) break;
    const double ddr_fair = ddr_cap > 0.0 ? std::max(0.0, ddr_left) / double(n_ddr) : inf;
    const double link_fair = n_link > 0 ? std::max(0.0, link_left) / double(n_link) : inf;
    level = std::min({level, ddr_fair, link_fair});
    const bool ddr_full = ddr_fair <= level;
    const bool link_full = link_fair <= level;
    double ddr_used = 0.0;
    double link_used = 0.0;
    for (int f = 0; f < kFlows; ++f) {
      if (!open[f]) continue;
      const double demand = ddr_per_byte[f] * rate[f];
      double used = level;
      if (demand <= level) {
        got[f] = rate[f];
        used = demand;
      } else if (ddr_full || (link_full && on_link[f])) {
        got[f] = level / ddr_per_byte[f];
      } else {
        continue;
      }
      open[f] = false;
      ddr_used += used;
      if (on_link[f]) link_used += used;
    }
    ddr_left -= ddr_used;
    link_left -= link_used;
  }
  return {got[0], got[1], got[2]};
}

}  // namespace

double host_ddr_cap(double host_ddr_bytes_per_ms) {
  return (host_ddr_bytes_per_ms > 0.0 && std::isfinite(host_ddr_bytes_per_ms)) ? host_ddr_bytes_per_ms : 0.0;
}

double staged_byte_ms(double r_stage, double ddr_cap) {
  const double stage_ms = 1.0 / r_stage;
  if (!(ddr_cap > 0.0)) return stage_ms;
  const double ddr_ms = kStageDdrBytesPerByte / ddr_cap;
  return std::isfinite(ddr_ms) ? std::max(stage_ms, ddr_ms) : stage_ms;
}

bool TransferLanes::advance(std::string* err) {
  double t = 0.0;
  bool any = false;
  for (const Lane& l : lanes_) {
    double cand = 0.0;
    if (l.running >= 0) {
      cand = l.seg_end;
    } else if (l.head < l.fifo.size() && jobs_[size_t(l.fifo[l.head])].pending == 0) {
      cand = std::max(l.free_at, jobs_[size_t(l.fifo[l.head])].ready);
    } else {
      continue;
    }
    if (!any || cand < t) t = cand;
    any = true;
  }
  if (!any) {
    *err = "transfer timeline stalled: a job waits on a predecessor that never runs";
    return false;
  }
  for (Lane& l : lanes_) {
    if (l.running >= 0 && l.seg_end <= t) finish(l, l.running, l.seg_end);
  }
  for (bool started = true; started;) {
    started = false;
    for (Lane& l : lanes_) {
      if (l.running >= 0 || l.head >= l.fifo.size()) continue;
      const int id = l.fifo[l.head];
      const Job& j = jobs_[size_t(id)];
      if (j.pending > 0) continue;
      const double s = std::max(l.free_at, j.ready);
      if (!(s <= t)) continue;
      start(l, id, s);
      started = true;
    }
  }
  return reshare(t, err);
}

void TransferLanes::start(Lane& l, int id, double t) {
  Job& j = jobs_[size_t(id)];
  ++l.head;
  j.start = t;
  if (j.bytes == 0) {
    finish(l, id, t);
    return;
  }
  l.running = id;
  l.rate = j.rate;
  l.seg_t = t;
  l.seg_left = double(j.bytes);
  j.busy_ms = l.seg_left / j.rate;
  l.seg_end = t + j.busy_ms;
}

void TransferLanes::finish(Lane& l, int id, double end) {
  Job& j = jobs_[size_t(id)];
  j.end = end;
  if (j.bytes == 0) {
    j.busy_ms = 0.0;
  } else if (!j.solo) {
    j.busy_ms = end - j.start;
  }
  j.done = true;
  l.free_at = end;
  if (l.running == id) l.running = -1;
  for (const int waiter_id : j.waiters) {
    Job& w = jobs_[size_t(waiter_id)];
    w.ready = std::max(w.ready, end);
    --w.pending;
  }
}

bool TransferLanes::reshare(double t, std::string* err) {
  if (!std::isfinite(t)) return true;
  // No cap and no in-place read so far: every job runs at its own rate (the link cannot bind one H2D copy).
  if (!(ddr_cap_ > 0.0) && !has_mapped_) return true;
  auto want = [&](int lane) {
    const Lane& l = lanes_[lane];
    return l.running >= 0 ? jobs_[size_t(l.running)].rate : 0.0;
  };
  FlowRates share;
  if (lanes_[kMapped].running < 0) {
    // Without a cap this hands every running job its own rate back (after an in-place read slowed it).
    const LanePayloadRates two = share_host_ddr(ddr_cap_, want(kStage), want(kCopy));
    share = {two.stage, two.copy, 0.0};
  } else {
    const Lane& cp = lanes_[kCopy];
    share = share_host_ddr_and_link(ddr_cap_, link_cap_, {want(kStage), want(kCopy), want(kMapped)},
                                    cp.running >= 0 && jobs_[size_t(cp.running)].on_link);
  }
  for (int lane : {kStage, kCopy, kMapped}) {
    Lane& l = lanes_[lane];
    const double rate = lane == kStage ? share.stage : (lane == kCopy ? share.copy : share.mapped);
    if (l.running < 0 || rate == l.rate) continue;
    double left = l.seg_left - l.rate * (t - l.seg_t);
    if (!(left > 0.0)) left = 0.0;
    l.seg_t = t;
    l.seg_left = left;
    l.rate = rate;
    l.seg_end = left > 0.0 ? t + left / rate : t;
    jobs_[size_t(l.running)].solo = false;
    if (!std::isfinite(l.seg_end)) {
      *err = "host_ddr_bytes_per_ms is too small to price: a transfer has no representable finish time";
      return false;
    }
  }
  return true;
}

}  // namespace flyx::plan
