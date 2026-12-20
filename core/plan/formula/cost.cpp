// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/rates.h"

#include "core/plan/formula/links.h"
#include <bit>
#include <deque>
#include <numeric>
namespace flyx::plan {
using namespace interfaces;
namespace {
double ms(double bytes, double rate) { return rate > 0 ? bytes / rate : 0; }
constexpr double kStageDdrBytesPerByte = 2.0;
constexpr double kCopyDdrBytesPerByte = 1.0;

double host_ddr_cap(double host_ddr_bytes_per_ms) {
  return (host_ddr_bytes_per_ms > 0.0 && std::isfinite(host_ddr_bytes_per_ms)) ? host_ddr_bytes_per_ms : 0.0;
}

struct LanePayloadRates {
  double stage = 0.0;  // payload bytes/ms
  double copy = 0.0;
};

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

double staged_byte_ms(double r_stage, double ddr_cap) {
  const double stage_ms = 1.0 / r_stage;
  if (!(ddr_cap > 0.0)) return stage_ms;
  const double ddr_ms = kStageDdrBytesPerByte / ddr_cap;
  return std::isfinite(ddr_ms) ? std::max(stage_ms, ddr_ms) : stage_ms;
}

double publish_vmm_ms(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk,
                      const StepCosts& speeds) {
  if (!speeds.vmm.has_value() || !speeds.vmm->valid()) return 0.0;
  const uint64_t gran = speeds.vmm->granule_bytes;
  uint64_t pub_granules = ceil_granules(walk.stream_arena_bytes, gran);
  for (const auto& o : manifest.objects) {
    if (size_t(o.id) < plan.keep.size() && plan.keep[size_t(o.id)] == Keep::resident && o.bytes > 0) {
      pub_granules += ceil_granules(o.bytes, gran);
    }
  }
  return double(pub_granules) * (speeds.vmm->map_ms_per_granule + speeds.vmm->access_ms_per_granule);
}
}  // namespace
uint64_t move_in_granule_bytes(const std::optional<VmmCostModel>& v, uint64_t fallback) {
  return v && v->granule_bytes ? v->granule_bytes : fallback;
}
MoveInCost count_move_in(const ResourceManifest& m, const WalkPlan& wp, const std::vector<uint8_t>& source,
                         const std::vector<uint8_t>& must_be_resident, const MoveInCost& outside,
                         uint64_t granule_bytes, bool packed) {
  MoveInCost c = outside;  // residents outside the manifest leave under every candidate
  c.ms = 0.0;
  const bool source_known = source.size() == m.objects.size();
  for (const ResourceObject& o : m.objects) {
    if (!is_weight_object_kind(o.kind) || o.bytes == 0 || o.id < 0) continue;
    const size_t id = size_t(o.id);
    if (id < must_be_resident.size() && must_be_resident[id] != 0) continue;  // session-permanent: never moves
    const uint8_t src = source_known ? source[id] : kMoveInUnknown;
    if (src == kMoveInUnpriced || src == kMoveInDisk) continue;
    if (src == kMoveInUnknown) {
      c.unknown_bytes += o.bytes;
      c.estimated = true;
    }
    const bool resident = id < wp.keep.size() && wp.keep[id] == Keep::resident;
    const bool on_device = src == kMoveInDeviceCopy || src == kMoveInDeviceOnly;
    if (resident && !on_device) {
      const bool pageable = (id < wp.host_pageable.size() && wp.host_pageable[id] != 0) ||
                            (id < wp.host_tier.size() && wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE));
      (pageable ? c.h2d_pageable_bytes : c.h2d_pinned_bytes) += o.bytes;
      if (!packed) c.map_granules += ceil_granules(o.bytes, granule_bytes);
      ++c.entered_objects;
    } else if (!resident && on_device) {
      c.leave_bytes += o.bytes;
      if (!packed) c.unmap_granules += ceil_granules(o.bytes, granule_bytes);
      if (src == kMoveInDeviceOnly) {
        // paged_runtime saves a single-copy retiree whole to its host tier; it may move less (estimate)
        const bool pageable = (id < wp.host_pageable.size() && wp.host_pageable[id] != 0) ||
                              (id < wp.host_tier.size() && wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE));
        (pageable ? c.d2h_pageable_bytes : c.d2h_bytes) += o.bytes;
        c.estimated = true;
      }
      ++c.left_objects;
    }
  }
  if (packed) {
    c.map_granules = ceil_granules(c.h2d_pinned_bytes + c.h2d_pageable_bytes, granule_bytes);
    c.unmap_granules = ceil_granules(c.leave_bytes, granule_bytes);
  }
  return c;
}

double price_move_in_ms(const MoveInCost& cost, const HardwareProbe& speeds) {
  TransitionBytes tr{};
  tr.h2d_pinned_bytes = cost.h2d_pinned_bytes;
  tr.h2d_pageable_bytes = cost.h2d_pageable_bytes;
  tr.d2h_bytes = cost.d2h_bytes;  // vmm_granules stays 0: map and unmap are priced apart below
  tr.d2h_pageable_bytes = cost.d2h_pageable_bytes;
  tr.stage_ring_alloc_bytes = cost.stage_ring_alloc_bytes;
  double ms = speeds.price_transition_components(tr).total_ms;
  if (speeds.vmm && speeds.vmm->valid()) {
    ms += double(cost.map_granules) * (speeds.vmm->map_ms_per_granule + speeds.vmm->access_ms_per_granule) +
          double(cost.unmap_granules) * speeds.vmm->unmap_ms_per_granule;
  }
  return ms;
}

double price_move_in_ms(const MoveInCost& cost, const StepCosts& speeds) {
  // The rates price_walk_pass hands the same pricer, inverting build_step_speeds_from_hardware's fallbacks.
  HardwareProbe hs;
  hs.pcie_h2d_bytes_per_ms = speeds.pcie_h2d_bytes_per_ms;
  hs.pcie_d2h_bytes_per_ms = speeds.pcie_d2h_bytes_per_ms;
  hs.stage_bytes_per_ms = speeds.stage_bytes_per_ms;
  hs.decode_copy_bytes_per_ms = speeds.decode_pageable_copy_bytes_per_ms > 0.0 ? speeds.decode_pageable_copy_bytes_per_ms
                                                                              : speeds.stage_bytes_per_ms;
  hs.host_pin_alloc_bytes_per_ms = speeds.host_pin_alloc_bytes_per_ms;
  hs.vmm = speeds.vmm;
  return price_move_in_ms(cost, hs);
}

namespace {

struct FlowRates {
  double stage = 0.0;
  double copy = 0.0;
  double mapped = 0.0;
};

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

// Copy and mapped reads compete for PCIe. Host staging shares their DDR budget,
// and write-back must complete before a later pull of the same object.
class TransferLanes {
 public:
  static constexpr int kStage = 0;
  static constexpr int kCopy = 1;
  static constexpr int kMapped = 2;  // in-place reads over the link, issued by the compute stream

  struct Job {
    uint64_t bytes = 0;
    double rate = 0.0;     // uncontended payload bytes/ms
    double ready = 0.0;    // issue or fence time, raised to each finished staging copy it reads
    int pending = 0;  // unfinished predecessors this job reads (staging copies, or a prior write-back for a stage)
    std::vector<int> waiters;  // jobs that may not start before this one finishes (one pull per staging copy; a
    bool on_link = false;  // crosses PCIe host-to-device: an H2D pull or an in-place read
    bool solo = true;      // ran at `rate` throughout
    bool done = false;
    double start = 0.0;
    double end = 0.0;
    double busy_ms = 0.0;  // bytes / rate verbatim when solo, else end - start
  };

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

  bool advance(std::string* err) {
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

  void start(Lane& l, int id, double t) {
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

  void finish(Lane& l, int id, double end) {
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

  bool reshare(double t, std::string* err) {
    if (!std::isfinite(t)) return true;
    if (!(ddr_cap_ > 0.0) && !has_mapped_) return true;
    auto want = [&](int lane) {
      const Lane& l = lanes_[lane];
      return l.running >= 0 ? jobs_[size_t(l.running)].rate : 0.0;
    };
    FlowRates share;
    if (lanes_[kMapped].running < 0) {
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

  double ddr_cap_ = 0.0;
  double link_cap_ = 0.0;
  bool has_mapped_ = false;  // an in-place read was added: the link can bind and rates can differ without a cap
  std::vector<Job> jobs_;
  Lane lanes_[3];
};

}  // namespace

PassTiming price_walk_pass(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk_result,
                           const StepCosts& speeds, const DecodeTransitionContext* transition) {
  PassTiming out;
  auto fail = [&](const std::string& msg) {
    out.valid = false;
    out.error = msg;
    return out;
  };
  if (!walk_result.valid) return fail(std::string("walk is invalid: ") + (walk_result.error ? walk_result.error : ""));
  const size_t n = manifest.steps.size();
  if (walk_result.steps.size() != n) return fail("walk_result.steps does not match manifest.steps");
  if (speeds.step_compute_ms.size() != n) return fail("step_compute_ms does not match manifest.steps");
  if (!(speeds.pcie_h2d_bytes_per_ms > 0.0) || !std::isfinite(speeds.pcie_h2d_bytes_per_ms))
    return fail("pcie_h2d_bytes_per_ms must be positive");
  const double r_h2d = speeds.pcie_h2d_bytes_per_ms;
  const double r_d2h =
      (speeds.pcie_d2h_bytes_per_ms > 0.0 && std::isfinite(speeds.pcie_d2h_bytes_per_ms)) ? speeds.pcie_d2h_bytes_per_ms
                                                                                          : r_h2d;
  const bool has_pageable_stage =
      !walk_result.stage_before_first.empty() ||
      std::any_of(walk_result.steps.begin(), walk_result.steps.end(), [](const StepWalk& s) { return !s.stage.empty(); });
  if (has_pageable_stage && (!(speeds.stage_bytes_per_ms > 0.0) || !std::isfinite(speeds.stage_bytes_per_ms))) {
    return fail("stage_bytes_per_ms must be positive when the walk stages pageable pieces");
  }
  const double r_stage = speeds.stage_bytes_per_ms;
  const double r_mapped =
      (speeds.pcie_mapped_bytes_per_ms > 0.0 && std::isfinite(speeds.pcie_mapped_bytes_per_ms))
          ? speeds.pcie_mapped_bytes_per_ms
          : r_h2d;
  if (!speeds.hosted_read_bytes.empty() && speeds.hosted_read_bytes.size() != n) {
    return fail("hosted_read_bytes does not match manifest.steps");
  }
  const bool any_hosted = std::any_of(speeds.hosted_read_bytes.begin(), speeds.hosted_read_bytes.end(),
                                      [](uint64_t b) { return b > 0; });
  const double r_hosted =
      (speeds.hosted_read_bytes_per_ms > 0.0 && std::isfinite(speeds.hosted_read_bytes_per_ms))
          ? speeds.hosted_read_bytes_per_ms
          : r_h2d;
  for (size_t i = 0; i < plan.compute_target.size() && i < plan.keep.size(); ++i)
    if (plan.keep[i] == Keep::host_read && plan.compute_target[i] == FLYX_RES_COMPUTE_CPU &&
        (!(speeds.cpu_bytes_per_ms > 0) || speeds.accesses.size() != walk_result.steps.size())) {
      out.error = "CPU reads need host compute pricing";
      return out;
    }
  if (std::any_of(speeds.step_compute_ms.begin(), speeds.step_compute_ms.end(),
                  [](double n) { return std::isnan(n) || n < 0; })) {
    out.error = "invalid compute time";
    return out;
  }
  const double ddr_cap = host_ddr_cap(speeds.host_ddr_bytes_per_ms);
  const double stage_rate = std::max(r_stage, 1e-6);
  const double h2d_rate = std::max(r_h2d, 1e-6);
  const double d2h_rate = std::max(r_d2h, 1e-6);
  const double mapped_rate = std::max(r_mapped, 1e-6);
  const double hosted_rate = std::max(r_hosted, 1e-6);
  const double link_cap = any_hosted ? std::max({h2d_rate, mapped_rate, hosted_rate}) : std::max(h2d_rate, mapped_rate);

  out.vmm_publish_ms = publish_vmm_ms(manifest, plan, walk_result, speeds);

  size_t stage_pieces = walk_result.stage_before_first.size();
  for (const StepWalk& sw : walk_result.steps) stage_pieces += sw.stage.size();
  TransferLanes lanes(ddr_cap, link_cap, stage_pieces, 2 * n + 1,
                      (walk_result.host_read_total > 0 ? n : 0) + (any_hosted ? n : 0));
  std::vector<int> last_wb_by_object;
  std::unordered_map<int, int> last_wb_by_other_object;
  auto last_wb_of = [&](int object) -> int {
    if (size_t(object) < last_wb_by_object.size()) return last_wb_by_object[size_t(object)];
    if (last_wb_by_other_object.empty() || (object >= 0 && size_t(object) < manifest.objects.size())) return -1;
    const auto it = last_wb_by_other_object.find(object);
    return it == last_wb_by_other_object.end() ? -1 : it->second;
  };
  PieceFifo staged(manifest);
  struct JobRange {
    int first = 0;
    int last = 0;  // exclusive
  };

  auto issue_stage = [&](const std::vector<Piece>& pieces, double issue_t) -> JobRange {
    JobRange r{lanes.size(), lanes.size()};
    for (const Piece& p : pieces) {
      const int id = lanes.add(TransferLanes::kStage, p.bytes, stage_rate, issue_t);
      if (p.bytes == 0) continue;
      const int wb_job = last_wb_of(p.object);
      if (wb_job >= 0) lanes.wait_for(id, wb_job);
      out.stage_bytes_total += p.bytes;
      staged.push(p, id);
    }
    r.last = lanes.size();
    return r;
  };

  auto issue_pull = [&](const std::vector<Piece>& pieces, double issue_t) -> int {
    if (pieces.empty()) return -1;
    uint64_t total_b = 0;
    for (const Piece& p : pieces) total_b += p.bytes;
    const int id = lanes.add(TransferLanes::kCopy, total_b, h2d_rate, issue_t, /*on_link=*/true);
    for (const Piece& p : pieces) {
      if (staged.empty()) break;
      if (p.bytes == 0) continue;
      const int stage_id = staged.pop(p);
      if (stage_id >= 0) lanes.wait_for(id, stage_id);
    }
    return id;
  };

  const JobRange first_stage = issue_stage(walk_result.stage_before_first, 0.0);
  const int first_pull = issue_pull(walk_result.pull_before_first, 0.0);

  out.steps.resize(n);
  std::vector<JobRange> stage_jobs(n);
  std::vector<int> pull_jobs(n, -1);
  std::vector<int> write_back_jobs(n, -1);
  const int pull_ahead = std::max(plan.pull_ahead, 1);
  double t_gpu = 0.0;
  std::string lane_error;

  for (size_t s = 0; s < n; ++s) {
    const StepWalk& sw = walk_result.steps[s];
    StepTiming& st = out.steps[s];
    st.step_index = int(s);

    double step_vmm = sw.vmm_overhead_ms;
    if (s == 0 && out.vmm_publish_ms > 0.0) {
      step_vmm = std::max(0.0, step_vmm - out.vmm_publish_ms);
    }
    st.vmm_ms = step_vmm;
    out.vmm_pass_total_ms += step_vmm;

    const double prev_gpu = t_gpu;
    const double vmm_done = prev_gpu + step_vmm;
    const bool reads_first_pull = int(s) < pull_ahead;
    const int pull_job = reads_first_pull ? first_pull : pull_jobs[s - size_t(pull_ahead)];
    double need_pull_end = reads_first_pull ? 0.0 : out.steps[s - size_t(pull_ahead)].pull_end_ms;
    if (pull_job >= 0) {
      if (!lanes.run_until(pull_job, &lane_error)) return fail(lane_error);
      need_pull_end = lanes.job(pull_job).end;
    }
    st.comp_start_ms = std::max(vmm_done, need_pull_end);
    st.exposed_transfer_ms = std::max(0.0, st.comp_start_ms - vmm_done);
    if (s == 0) out.startup_stall_ms = st.exposed_transfer_ms;
    out.exposed_transfer_total_ms += st.exposed_transfer_ms;

    stage_jobs[s] = issue_stage(sw.stage, st.comp_start_ms);
    pull_jobs[s] = issue_pull(sw.pull_for_next, st.comp_start_ms);
    st.stage_start_ms = st.stage_end_ms = st.comp_start_ms;
    st.pull_start_ms = st.pull_end_ms = st.comp_start_ms;

    double kernel_ms = std::max(0.0, speeds.step_compute_ms[s]);
    if (sw.host_read_bytes > 0 && !speeds.step_parts.empty()) {
      if (speeds.step_parts.size() != n || speeds.hbm_credit_begin.size() != n + 1 ||
          speeds.hbm_credit_begin[n] != speeds.hbm_credits.size()) {
        return fail("step_parts / hbm_credits do not match manifest.steps");
      }
      const StepCosts::StepParts& parts = speeds.step_parts[s];
      if (speeds.step_compute_ms[s] == parts.priced_ms) {
        double weight_credit = 0.0;
        double kv_credit = 0.0;
        uint64_t link_bytes = 0;
        const size_t end = std::min<size_t>(speeds.hbm_credit_begin[s + 1], speeds.hbm_credits.size());
        for (size_t i = speeds.hbm_credit_begin[s]; i < end; ++i) {
          const StepCosts::HbmCredit& c = speeds.hbm_credits[i];
          if (c.object < 0 || size_t(c.object) >= plan.keep.size() || plan.keep[size_t(c.object)] != Keep::host_read) {
            continue;
          }
          link_bytes += c.mapped_bytes;
          (c.kv ? kv_credit : weight_credit) += c.credit_bytes;
        }
        if (link_bytes == sw.host_read_bytes && (weight_credit > 0.0 || kv_credit > 0.0)) {
          kernel_ms = std::max(0.0, parts.price_ms(weight_credit, kv_credit));
        }
      }
    }
    const uint64_t hosted_bytes = any_hosted ? speeds.hosted_read_bytes[s] : 0;
    uint64_t mapped = sw.host_read_bytes, staged_bytes = 0, cpu = 0;
    if (s < speeds.accesses.size()) {
      auto& reads = speeds.accesses[s];
      out.kv_read_bytes += reads.kv_bytes;
      for (auto& e : reads.experts) {
        out.expert_bytes += e.bytes;
        if (plan.keep[e.object] != Keep::resident) out.cold_expert_bytes += e.bytes;
      }
      if (mapped) {
        size_t expert = 0;
        for (auto& u : manifest.steps[s].uses) {
          uint64_t full = u.read_in_place_bytes ? u.read_in_place_bytes : u.bytes;
          uint64_t bytes = full;
          if (expert < reads.experts.size() && reads.experts[expert].object == u.object) {
            const auto& routed = reads.experts[expert++];
            if (manifest.objects[u.object].expert_count) bytes = uint64_t(std::ceil(routed.bytes));
          }
          if (plan.keep[u.object] != Keep::host_read) continue;
          bool on_cpu =
              size_t(u.object) < plan.compute_target.size() && plan.compute_target[u.object] == FLYX_RES_COMPUTE_CPU;
          if (on_cpu || bytes != full) mapped -= std::min(mapped, full);
          if (on_cpu)
            cpu += bytes;
          else if (bytes != full)
            mapped += bytes;
          if (pageable_host_read(plan, u.object)) staged_bytes += bytes;
        }
        const double cpu_ms = cpu ? reads.cpu_start_ms + ms(double(cpu), speeds.cpu_bytes_per_ms) : 0.;
        kernel_ms = std::max(kernel_ms, cpu_ms);
        out.cold_ms += std::max(cpu_ms, ms(double(mapped), speeds.pcie_mapped_bytes_per_ms)) +
                          ms(double(staged_bytes), speeds.stage_bytes_per_ms);
      }
    }
    out.stage_bytes_total += staged_bytes;
    if (staged_bytes && !(r_stage > 0)) return fail("pageable reads need a positive stage rate");
    kernel_ms += staged_bytes ? staged_bytes * staged_byte_ms(r_stage, ddr_cap) : 0.;
    if (mapped == 0 && hosted_bytes == 0) {
      st.compute_ms = kernel_ms;
      st.comp_end_ms = st.comp_start_ms + st.compute_ms;
    } else {
      const int read_job =
          mapped > 0
              ? lanes.add(TransferLanes::kMapped, mapped, mapped_rate, st.comp_start_ms, /*on_link=*/true)
              : -1;
      const int hosted_job =
          hosted_bytes > 0
              ? lanes.add(TransferLanes::kMapped, hosted_bytes, hosted_rate, st.comp_start_ms, /*on_link=*/true)
              : -1;
      const int last_job = hosted_job >= 0 ? hosted_job : read_job;
      if (!lanes.run_until(last_job, &lane_error)) return fail(lane_error);
      bool solo = true;
      double expect_start = st.comp_start_ms;
      for (const int id : {read_job, hosted_job}) {
        if (id < 0) continue;
        const TransferLanes::Job& j = lanes.job(id);
        solo = solo && j.solo && j.start == expect_start;
        expect_start = j.end;
      }
      if (solo) {
        st.compute_ms = kernel_ms;
        if (read_job >= 0) st.compute_ms += lanes.job(read_job).busy_ms;
        if (hosted_job >= 0) st.compute_ms += lanes.job(hosted_job).busy_ms;
        st.comp_end_ms = st.comp_start_ms + st.compute_ms;
      } else {
        st.comp_end_ms = lanes.job(last_job).end + kernel_ms;
        st.compute_ms = st.comp_end_ms - st.comp_start_ms;
      }
      if (hosted_job >= 0) {
        st.hosted_read_ms = lanes.job(hosted_job).busy_ms;
        out.hosted_read_total_ms += st.hosted_read_ms;
        out.hosted_read_bytes_total += hosted_bytes;
      }
    }
    st.step_ms = st.comp_end_ms - prev_gpu;
    t_gpu = st.comp_end_ms;
    out.compute_total_ms += st.compute_ms;

    st.wb_end_ms = st.comp_end_ms;
    if (!sw.write_back.empty()) {
      const int wb_job = lanes.add(TransferLanes::kCopy, sw.d2h_after, d2h_rate, st.comp_end_ms);
      write_back_jobs[s] = wb_job;
      for (const Piece& p : sw.write_back) {
        if (p.bytes == 0 || p.object < 0) continue;
        if (size_t(p.object) < manifest.objects.size()) {
          if (last_wb_by_object.empty()) last_wb_by_object.assign(manifest.objects.size(), -1);
          last_wb_by_object[size_t(p.object)] = wb_job;
        } else {
          last_wb_by_other_object[p.object] = wb_job;
        }
      }
    } else {
      bool has_arena_release = false;
      for (const Piece& p : sw.release) {
        if (p.bytes > 0 && p.object >= 0 && size_t(p.object) < plan.keep.size() &&
            plan.keep[size_t(p.object)] == Keep::streamed) {
          has_arena_release = true;
          break;
        }
      }
      if (has_arena_release) (void)lanes.add(TransferLanes::kCopy, 0, d2h_rate, st.comp_end_ms);  // fence only
    }
  }

  if (!lanes.run_all(&lane_error)) return fail(lane_error);
  auto staged_ms = [&](const JobRange& r) {
    double ms = 0.0;
    for (int id = r.first; id < r.last; ++id) {
      if (lanes.job(id).bytes > 0) ms += lanes.job(id).busy_ms;
    }
    return ms;
  };
  out.stage_total_ms += staged_ms(first_stage);
  out.h2d_total_ms += first_pull >= 0 ? lanes.job(first_pull).busy_ms : 0.0;
  for (size_t s = 0; s < n; ++s) {
    StepTiming& st = out.steps[s];
    const JobRange& r = stage_jobs[s];
    if (r.first < r.last) {
      st.stage_start_ms = lanes.job(r.first).start;
      st.stage_end_ms = lanes.job(r.last - 1).end;
      st.stage_ms = staged_ms(r);
    }
    out.stage_total_ms += st.stage_ms;
    if (pull_jobs[s] >= 0) {
      const TransferLanes::Job& j = lanes.job(pull_jobs[s]);
      st.pull_start_ms = j.start;
      st.pull_end_ms = j.end;
      st.h2d_ms = j.busy_ms;
    }
    out.h2d_total_ms += st.h2d_ms;
    if (write_back_jobs[s] >= 0) {
      const TransferLanes::Job& j = lanes.job(write_back_jobs[s]);
      st.d2h_ms = j.busy_ms;
      st.wb_end_ms = j.end;
      out.d2h_total_ms += st.d2h_ms;
    }
  }
  const double t_copy = lanes.free_at(TransferLanes::kCopy);
  const double t_stage = lanes.free_at(TransferLanes::kStage);
  const double tail_copy = std::max(0.0, t_copy - t_gpu);
  out.exposed_transfer_total_ms += tail_copy;
  out.pass_ms = std::max({t_gpu, t_copy, t_stage});

  if (transition && !transition->decode_resident_in_other_phase.empty()) {
    if (transition->decode_resident_in_other_phase.size() != manifest.objects.size()) {
      return fail("decode_resident_in_other_phase does not match manifest objects");
    }
    std::vector<int> last_use_step(manifest.objects.size(), -1);
    for (int s = 0; s < int(n); ++s) {
      for (const auto& u : manifest.steps[size_t(s)].uses) {
        if (u.object >= 0 && size_t(u.object) < last_use_step.size()) {
          last_use_step[size_t(u.object)] = std::max(last_use_step[size_t(u.object)], s);
        }
      }
    }
    const uint64_t gran = (speeds.vmm && speeds.vmm->granule_bytes > 0)
                              ? speeds.vmm->granule_bytes
                              : (transition->held_granule_bytes > 0 ? transition->held_granule_bytes : (2ull << 20));
    struct TailCand {
      int last_step = -1;
      int id = -1;
      uint64_t bytes = 0;
      uint64_t gran_bytes = 0;
      bool is_pageable = false;
      bool is_non_expert = false;
    };
    std::vector<TailCand> decode_cands;
    for (const auto& o : manifest.objects) {
      if (o.bytes == 0 || o.id < 0 || size_t(o.id) >= transition->decode_resident_in_other_phase.size()) continue;
      if (transition->decode_resident_in_other_phase[size_t(o.id)] == 0) continue;
      const Keep prefill_keep = size_t(o.id) < plan.keep.size() ? plan.keep[size_t(o.id)] : Keep::streamed;
      if (prefill_keep == Keep::resident) continue;
      if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
        out.kv_reload_bytes += o.bytes;
      } else if (is_weight_object_kind(o.kind)) {
        out.decode_only_weight_bytes += o.bytes;
        const bool is_pg =
            (size_t(o.id) < plan.host_pageable.size() && plan.host_pageable[size_t(o.id)] != 0) ||
            (size_t(o.id) < plan.host_tier.size() && plan.host_tier[size_t(o.id)] == int8_t(FLYX_RES_HOST_PAGEABLE));
        const bool non_exp = (o.kind != ObjectKind::expert_group && o.kind != ObjectKind::drafter_weights);
        const uint64_t gbytes = gran > 0 ? (ceil_granules(o.bytes, gran) * gran) : o.bytes;
        decode_cands.push_back({last_use_step[size_t(o.id)], o.id, o.bytes, gbytes, is_pg, non_exp});
      }
    }
    const auto tail_before = [](const TailCand& a, const TailCand& b) {
      if (a.is_pageable != b.is_pageable) return a.is_pageable;
      if (a.is_non_expert != b.is_non_expert) return a.is_non_expert;
      if (a.last_step != b.last_step) return a.last_step < b.last_step;
      return a.id < b.id;
    };
    bool keyed = n < (size_t(1) << 29);
    std::vector<std::pair<uint64_t, uint32_t>> tail_keys(keyed ? decode_cands.size() : 0);
    for (size_t i = 0; keyed && i < decode_cands.size(); ++i) {
      const TailCand& c = decode_cands[i];
      tail_keys[i] = {(uint64_t(c.is_pageable ? 0 : 1) << 63) | (uint64_t(c.is_non_expert ? 0 : 1) << 62) |
                          (uint64_t(int64_t(c.last_step) + 1) << 32) | uint64_t(uint32_t(c.id)),
                      uint32_t(i)};
    }
    if (keyed) {
      std::sort(tail_keys.begin(), tail_keys.end());
      for (size_t i = 1; i < tail_keys.size() && keyed; ++i) keyed = tail_keys[i].first != tail_keys[i - 1].first;
    }
    if (keyed) {
      std::vector<TailCand> sorted;
      sorted.reserve(decode_cands.size());
      for (const auto& k : tail_keys) sorted.push_back(decode_cands[k.second]);
      decode_cands = std::move(sorted);
    } else {
      std::sort(decode_cands.begin(), decode_cands.end(), tail_before);
    }
    uint64_t rem_headroom =
        (transition->decode_held_peak_bytes > walk_result.held_peak_bytes)
            ? (transition->decode_held_peak_bytes - walk_result.held_peak_bytes)
            : 0;
    for (const TailCand& c : decode_cands) {
      if (c.last_step >= 0 && c.gran_bytes <= rem_headroom) {
        rem_headroom -= c.gran_bytes;
        out.tail_overlapped_decode_bytes += c.bytes;
      } else if (c.is_pageable) {
        out.non_overlappable_pageable_bytes += c.bytes;
      } else {
        out.non_overlappable_pinned_bytes += c.bytes;
      }
    }
    if (out.non_overlappable_pageable_bytes > 0) {
      const double r_copy =
          (speeds.decode_pageable_copy_bytes_per_ms > 0.0 && std::isfinite(speeds.decode_pageable_copy_bytes_per_ms))
              ? speeds.decode_pageable_copy_bytes_per_ms
              : r_stage;
      if (!(r_copy > 0.0) || !std::isfinite(r_copy)) {
        return fail("stage_bytes_per_ms or decode_pageable_copy_bytes_per_ms must be positive for pageable decode copy-back");
      }
    }
    HardwareProbe hs;
    hs.pcie_h2d_bytes_per_ms = r_h2d;
    hs.pcie_d2h_bytes_per_ms = r_d2h;
    hs.stage_bytes_per_ms = r_stage;
    hs.decode_copy_bytes_per_ms =
        (speeds.decode_pageable_copy_bytes_per_ms > 0.0 && std::isfinite(speeds.decode_pageable_copy_bytes_per_ms))
            ? speeds.decode_pageable_copy_bytes_per_ms
            : r_stage;
    hs.vmm = speeds.vmm;
    TransitionBytes tr{};
    tr.h2d_pinned_bytes = out.non_overlappable_pinned_bytes;
    tr.h2d_pageable_bytes = out.non_overlappable_pageable_bytes;
    tr.kv_reload_bytes = out.kv_reload_bytes;
    if (speeds.vmm.has_value() && speeds.vmm->valid()) {
      const uint64_t non_overlapped = out.non_overlappable_pinned_bytes + out.non_overlappable_pageable_bytes;
      tr.vmm_granules =
          ceil_granules(non_overlapped + out.kv_reload_bytes + walk_result.stream_arena_bytes, speeds.vmm->granule_bytes);
    }
    const TransitionTiming tt = hs.price_transition_components(tr);
    out.decode_copy_back_ms = tt.decode_copy_back_ms;
    out.kv_reload_ms = tt.kv_reload_ms;
    out.transition_vmm_ms = tt.vmm_ms;
  }
  out.ttft_ms = out.pass_ms + out.decode_copy_back_ms + out.kv_reload_ms + out.transition_vmm_ms;
  out.total_ms = out.ttft_ms;
  out.valid = true;
  return out;
}
std::optional<DeeperDepthProposal> propose_deeper_depth(const ResourceManifest& m, const WalkPlan& p,
                                                        const WalkResult& w, const StepCosts& s, int limit) {
  const int n = int(w.steps.size());
  if (limit < 1 || n < 2) return {};
  auto base = price_walk_pass(m, p, w, s);
  if (!base.valid) return {};
  DeeperDepthProposal best{p.pull_ahead, p.stage_ahead, base.pass_ms, base.pass_ms};
  // Reuse the validated transfer trace. Moving the issue points needs no new
  // manifest or arena packing.
  struct Job {
    Piece piece;
    int due;
    bool pageable;
  };
  std::vector<Job> jobs;
  std::vector<Piece> pulls = w.pull_before_first;
  for (auto& a : w.steps) pulls.insert(pulls.end(), a.pull_for_next.begin(), a.pull_for_next.end());
  size_t next = 0;
  for (int t = 0; t < n; t++)
    for (auto bytes = w.steps[t].h2d_before; bytes;) {
      if (next >= pulls.size() || pulls[next].bytes > bytes) return {};
      auto q = pulls[next++];
      bytes -= q.bytes;
      jobs.push_back({q, t, resolved_host_tier(p, q.object) == FLYX_RES_HOST_PAGEABLE});
    }
  if (next < pulls.size()) {
    // A synthetic trace can describe issue points without filling in
    // h2d_before.
    if (next) return {};
    for (int i = 0; i < n; ++i)
      for (auto& q : w.steps[i].pull_for_next)
        jobs.push_back({q, std::min(n - 1, i + std::max(1, p.pull_ahead)),
                        resolved_host_tier(p, q.object) == FLYX_RES_HOST_PAGEABLE});
  }
  if (jobs.empty()) return {};
  auto replay = [&](int pull, int ahead) {
    auto copy = w;
    copy.pull_before_first.clear();
    copy.stage_before_first.clear();
    for (auto& a : copy.steps) {
      a.stage.clear();
      a.pull_for_next.clear();
    }
    for (auto& j : jobs) {
      int64_t at = int64_t(j.due) - pull;
      (at < 0 ? copy.pull_before_first : copy.steps[size_t(at)].pull_for_next).push_back(j.piece);
      at -= ahead ? ahead : pull;
      if (j.pageable) (at < 0 ? copy.stage_before_first : copy.steps[size_t(at)].stage).push_back(j.piece);
    }
    auto moved = p;
    moved.pull_ahead = pull;
    moved.stage_ahead = ahead;
    auto result = price_walk_pass(m, moved, copy, s);
    if (result.valid && result.pass_ms < best.replay_ms - 1e-9) best = {pull, ahead, result.pass_ms, base.pass_ms};
    return result.pass_ms;
  };
  int upper = std::min(n, limit);
  if (p.pull_ahead < upper) {
    int left = p.pull_ahead, right = upper;
    // A single delayed pull can only move earlier up to the start of the pass.
    if (jobs.size() == 1) right = std::min(right, std::max(left, jobs.front().due + 1));
    while (right - left > 1) {
      int mid = left + (right - left) / 2;
      auto a = replay(mid, p.stage_ahead), b = replay(mid + 1, p.stage_ahead);
      if (b < a - 1e-9)
        left = mid;
      else
        right = mid;
    }
    if (right > p.pull_ahead) replay(right, p.stage_ahead);
  }
  if (w.pageable_bytes && p.stage_ahead < n) {
    int first = p.stage_ahead ? p.stage_ahead : p.pull_ahead;
    for (int d = first; d < n;) {
      ++d;
      replay(p.pull_ahead, d);
      if (best.replay_ms < base.pass_ms || d >= n) break;
      d = int(std::min<int64_t>(n - 1, 2LL * d - 1));
    }
  }
  if (best.replay_ms >= base.pass_ms - 1e-9) return {};
  return best;
}
RowCost price_rows(const RowCostInput& model, int rows, int64_t ctx) {
  RowCost price;
  if (!model.manifest || !model.speeds || rows < 1 || (!model.estimate && !model.walk)) return price;
  const auto& m = *model.manifest;
  const auto& hw = *model.speeds;
  auto p = model.walk ? *model.walk : keep_everything(m, Keep::resident);
  if (p.keep.size() != m.objects.size()) return price;
  if (model.locations) {
    p.compute_target.resize(m.objects.size());
    for (size_t i = 0; i < std::min(p.keep.size(), model.locations->size()); ++i)
      if ((*model.locations)[i] == ObjectLocation::host_compute) p.compute_target[i] = FLYX_RES_COMPUTE_CPU;
  }
  StepCosts rates;
  auto estimate = [&](int i, int n, int64_t) {
    return model.estimate ? model.estimate(m, i, n, ctx) : estimate_manifest_step_work(m, i, ctx);
  };
  if (!build_step_speeds_from_hardware(m, hw, estimate, &rates, nullptr, model.heat, rows)) return price;
  auto time = price_walk_pass(m, p, walk(m, p, {}), rates);
  price = {time.pass_ms,           time.cold_ms,       time.expert_bytes,
           time.cold_expert_bytes, time.kv_read_bytes, time.valid && std::isfinite(time.pass_ms)};
  return price;
}
}  // namespace flyx::plan
