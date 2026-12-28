// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/pass_timing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "core/plan/decode_return.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/piece_fifo.h"
#include "core/plan/transfer_lanes.h"

namespace flyx::plan {
namespace {

using interfaces::ResourceManifest;

bool positive(double rate) { return rate > 0.0 && std::isfinite(rate); }

// The single-path rate of each kind of transfer: its own where one was measured, else the H2D rate.
struct PassRates {
  double stage = 0.0;
  double h2d = 0.0;
  double d2h = 0.0;
  double mapped = 0.0;
  double hosted = 0.0;
  bool any_hosted = false;
  // No probe measures H2D copies and in-place reads running together, so the link carries at most the faster rate
  // either demonstrated alone: never their sum, and no overlap factor.  A hosted fetch's rate counts among them only
  // when a step fetches something.
  double link_cap = 0.0;

  explicit PassRates(const PrefillStepSpeeds& speeds) {
    const auto rate = [&](double own) { return std::max(positive(own) ? own : speeds.pcie_h2d_bytes_per_ms, 1e-6); };
    stage = std::max(speeds.stage_bytes_per_ms, 1e-6);
    h2d = rate(speeds.pcie_h2d_bytes_per_ms);
    d2h = rate(speeds.pcie_d2h_bytes_per_ms);
    mapped = rate(speeds.pcie_mapped_bytes_per_ms);
    hosted = rate(speeds.hosted_read_bytes_per_ms);
    any_hosted = std::any_of(speeds.hosted_read_bytes.begin(), speeds.hosted_read_bytes.end(),
                             [](uint64_t b) { return b > 0; });
    link_cap = std::max(h2d, mapped);
    if (any_hosted) link_cap = std::max(link_cap, hosted);
  }
};

bool stages_anything(const WalkResult& walk) {
  return !walk.stage_before_first.empty() ||
         std::any_of(walk.steps.begin(), walk.steps.end(), [](const StepWalk& s) { return !s.stage.empty(); });
}

// The object a plan hands to the CPU to read in place, -1 for none.  The walk counts every Keep::host_read use in
// host_read_bytes whatever reads it, and a pass prices those bytes as GPU reads over PCIe; the CPU's are host DDR
// reads, no link traffic.
int read_in_place_by_cpu(const ResourceManifest& manifest, const WalkPlan& plan) {
  if (plan.compute_target.empty()) return -1;
  for (const auto& step : manifest.steps) {
    for (const auto& u : step.uses) {
      const size_t id = size_t(u.object);
      if (u.object >= 0 && id < plan.keep.size() && id < plan.compute_target.size() &&
          plan.keep[id] == Keep::host_read && plan.compute_target[id] == FLYX_RES_COMPUTE_CPU) {
        return u.object;
      }
    }
  }
  return -1;
}

// Why the pass has no price; empty when it has one.
std::string refusal(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk,
                    const PrefillStepSpeeds& speeds) {
  const size_t n = manifest.steps.size();
  if (!walk.valid) return std::string("walk is invalid: ") + (walk.error ? walk.error : "");
  if (walk.steps.size() != n) return "walk_result.steps does not match manifest.steps";
  if (speeds.step_compute_ms.size() != n) return "step_compute_ms does not match manifest.steps";
  if (!positive(speeds.pcie_h2d_bytes_per_ms)) return "pcie_h2d_bytes_per_ms must be positive";
  if (stages_anything(walk) && !positive(speeds.stage_bytes_per_ms)) {
    return "stage_bytes_per_ms must be positive when the walk stages pageable pieces";
  }
  if (!speeds.hosted_read_bytes.empty() && speeds.hosted_read_bytes.size() != n) {
    return "hosted_read_bytes does not match manifest.steps";
  }
  if (!speeds.pass_expert_read_bytes_per_ms.empty() && speeds.pass_expert_read_bytes_per_ms.size() != n) {
    return "pass_expert_read_bytes_per_ms does not match manifest.steps";
  }
  if (const int id = read_in_place_by_cpu(manifest, plan); id >= 0) {
    return "price_walk_pass prices in-place reads as GPU reads over PCIe; object " + std::to_string(id) +
           " is read in place by the CPU";
  }
  const bool reads_in_place = std::any_of(walk.steps.begin(), walk.steps.end(),
                                          [](const StepWalk& s) { return s.host_read_bytes > 0; });
  if (reads_in_place && !speeds.step_parts.empty() &&
      (speeds.step_parts.size() != n || speeds.hbm_credit_begin.size() != n + 1 ||
       speeds.hbm_credit_begin[n] != speeds.hbm_credits.size())) {
    return "step_parts / hbm_credits do not match manifest.steps";
  }
  return "";
}

// Step `s`'s kernel time.  What it reads in place crosses the link instead of device memory, so the roofline behind
// its time (PrefillStepSpeeds::step_parts) is priced again without the weight or K/V bytes its estimate counted for
// those objects, never below its FLOPs, activations, CPU cold experts or launches.  Only while the time is still the
// one built from those parts and their credits cover exactly the walk's in-place bytes; otherwise it stands.
double kernel_ms(const WalkPlan& plan, const StepWalk& walked, const PrefillStepSpeeds& speeds, size_t s) {
  const double stated = std::max(0.0, speeds.step_compute_ms[s]);
  if (walked.host_read_bytes == 0 || speeds.step_parts.empty()) return stated;
  const PrefillStepSpeeds::StepParts& parts = speeds.step_parts[s];
  if (speeds.step_compute_ms[s] != parts.priced_ms) return stated;
  double weight_credit = 0.0;
  double kv_credit = 0.0;
  uint64_t link_bytes = 0;
  const size_t end = std::min<size_t>(speeds.hbm_credit_begin[s + 1], speeds.hbm_credits.size());
  for (size_t i = speeds.hbm_credit_begin[s]; i < end; ++i) {
    const PrefillStepSpeeds::HbmCredit& c = speeds.hbm_credits[i];
    if (c.object < 0 || size_t(c.object) >= plan.keep.size()) continue;
    if (plan.keep[size_t(c.object)] != Keep::host_read) continue;
    link_bytes += c.mapped_bytes;
    (c.kv ? kv_credit : weight_credit) += c.credit_bytes;
  }
  if (link_bytes != walked.host_read_bytes || !(weight_credit > 0.0 || kv_credit > 0.0)) return stated;
  return std::max(0.0, parts.price_ms(weight_credit, kv_credit));
}

// One pass in StepExecutor's order.  begin_step(s), when step s's compute starts, issues its stage and pull_for_next;
// end_step(s), behind compute_done[s], its write-back.  (With none, the executor fences its arena releases: no bytes,
// so nothing waits longer for it.)  The step's in-place reads (Keep::host_read, then its hosted caches' fetch) start
// with its compute and its kernel follows them.  Outside the model: any lookahead the executor takes beyond those issue
// points.
class PassPricer {
 public:
  PassPricer(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk,
             const PrefillStepSpeeds& speeds, PassTiming* out)
      : manifest_(manifest),
        plan_(plan),
        walk_(walk),
        speeds_(speeds),
        rates_(speeds),
        pull_ahead_(size_t(std::max(plan.pull_ahead, 1))),
        out_(*out),
        lanes_(host_ddr_cap(speeds.host_ddr_bytes_per_ms), rates_.link_cap, stage_pieces(walk),
               // The first pull, then at most a pull and a write-back or fence a step.
               2 * walk.steps.size() + 1,
               // At most two in-place reads a step.
               (walk.host_read_total > 0 ? walk.steps.size() : 0) + (rates_.any_hosted ? walk.steps.size() : 0)),
        staged_(manifest),
        jobs_(walk.steps.size()) {
    out_.steps.resize(walk.steps.size());
  }

  // False: out->error says why a lane could not run.
  bool run() {
    out_.vmm_publish_ms = publish_vmm_ms(manifest_, plan_, walk_, speeds_);
    first_stage_ = issue_stage(walk_.stage_before_first, 0.0);
    first_pull_ = issue_pull(walk_.pull_before_first, 0.0);
    for (size_t s = 0; s < jobs_.size(); ++s) {
      if (!begin_step(s) || !compute(s)) return false;
      end_step(s);
    }
    if (!lanes_.run_all(&out_.error)) return false;
    collect_transfers();
    return true;
  }

 private:
  struct JobRange {
    int first = 0;
    int last = 0;  // exclusive
  };
  struct StepJobs {
    JobRange stage;
    int pull = -1;
    int write_back = -1;
  };

  static size_t stage_pieces(const WalkResult& walk) {
    size_t pieces = walk.stage_before_first.size();
    for (const StepWalk& sw : walk.steps) pieces += sw.stage.size();
    return pieces;
  }

  // One staging copy a piece.  The staging thread snapshots pageable host bytes only after every write-back already
  // issued for the same object has landed (StepExecutor::sync_and_commit_wb_for; the object, not the range: a slot
  // commits whole), and the copy lane is FIFO, so waiting for the latest covers them all.  What the write-back's own
  // commit from the pinned bounce to pageable memory adds has no measured rate and stays out, so the start is a lower
  // bound.
  JobRange issue_stage(const std::vector<Piece>& pieces, double at) {
    JobRange r{lanes_.size(), lanes_.size()};
    for (const Piece& p : pieces) {
      const int id = lanes_.add(TransferLanes::kStage, p.bytes, rates_.stage, at);
      if (p.bytes == 0) continue;
      const size_t object = size_t(p.object);
      if (object < last_write_back_.size() && last_write_back_[object] >= 0) {
        lanes_.wait_for(id, last_write_back_[object]);
      }
      out_.stage_bytes_total += p.bytes;
      staged_.push(p, id);
    }
    r.last = lanes_.size();
    return r;
  }

  // One copy of all the pieces, after the staging copies it reads; -1 when nothing is pulled.
  int issue_pull(const std::vector<Piece>& pieces, double at) {
    if (pieces.empty()) return -1;
    uint64_t bytes = 0;
    for (const Piece& p : pieces) bytes += p.bytes;
    const int id = lanes_.add(TransferLanes::kCopy, bytes, rates_.h2d, at, /*on_link=*/true);
    for (const Piece& p : pieces) {
      if (staged_.empty()) break;
      if (p.bytes == 0) continue;
      const int stage = staged_.pop(p);
      if (stage >= 0) lanes_.wait_for(id, stage);
    }
    return id;
  }

  // When the pull step `s` reads has landed.  Every job that could share the cap before it does was issued already:
  // later ones come at or after this step's compute start.
  bool pulled_at(size_t s, double* at) {
    const int job = s < pull_ahead_ ? first_pull_ : jobs_[s - pull_ahead_].pull;
    if (job < 0) {
      *at = 0.0;  // nothing to wait for
      return true;
    }
    if (!lanes_.run_until(job, &out_.error)) return false;
    *at = lanes_.job(job).end;
    return true;
  }

  bool begin_step(size_t s) {
    const StepWalk& walked = walk_.steps[s];
    StepTiming& st = out_.steps[s];
    st.step_index = int(s);
    // The walk's step 0 also maps what a plan maps once, when it is published.
    st.vmm_ms = walked.vmm_overhead_ms;
    if (s == 0 && out_.vmm_publish_ms > 0.0) st.vmm_ms = std::max(0.0, st.vmm_ms - out_.vmm_publish_ms);
    out_.vmm_pass_total_ms += st.vmm_ms;

    const double mapped_at = gpu_free_at_ + st.vmm_ms;
    double pulled = 0.0;
    if (!pulled_at(s, &pulled)) return false;
    st.comp_start_ms = std::max(mapped_at, pulled);
    st.exposed_transfer_ms = std::max(0.0, st.comp_start_ms - mapped_at);
    if (s == 0) out_.startup_stall_ms = st.exposed_transfer_ms;
    out_.exposed_transfer_total_ms += st.exposed_transfer_ms;

    jobs_[s].stage = issue_stage(walked.stage, st.comp_start_ms);
    jobs_[s].pull = issue_pull(walked.pull_for_next, st.comp_start_ms);
    return true;
  }

  bool compute(size_t s) {
    const StepWalk& walked = walk_.steps[s];
    StepTiming& st = out_.steps[s];
    const double kernel = kernel_ms(plan_, walked, speeds_, s);
    const uint64_t hosted_bytes = rates_.any_hosted ? speeds_.hosted_read_bytes[s] : 0;
    int read = -1;
    int hosted = -1;
    if (walked.host_read_bytes > 0) {
      read = add_in_place_read(walked.host_read_bytes, in_place_read_rate(walked, speeds_, s, rates_.mapped), st);
    }
    if (hosted_bytes > 0) hosted = add_in_place_read(hosted_bytes, rates_.hosted, st);
    if (const int last = hosted >= 0 ? hosted : read; last >= 0 && !lanes_.run_until(last, &out_.error)) return false;

    // Reads that ran alone, one right behind the other from the compute's start, add their bytes / rate; otherwise
    // the kernel follows the end of the last one.
    st.compute_ms = kernel;
    double reads_end = st.comp_start_ms;
    bool alone = true;
    for (const int id : {read, hosted}) {
      if (id < 0) continue;
      const TransferLanes::Job& j = lanes_.job(id);
      alone = alone && j.solo && j.start == reads_end;
      reads_end = j.end;
      st.compute_ms += j.busy_ms;
    }
    if (alone) {
      st.comp_end_ms = st.comp_start_ms + st.compute_ms;
    } else {
      st.comp_end_ms = reads_end + kernel;
      st.compute_ms = st.comp_end_ms - st.comp_start_ms;
    }
    if (hosted >= 0) {
      st.hosted_read_ms = lanes_.job(hosted).busy_ms;
      out_.hosted_read_total_ms += st.hosted_read_ms;
      out_.hosted_read_bytes_total += hosted_bytes;
    }
    st.step_ms = st.comp_end_ms - gpu_free_at_;
    gpu_free_at_ = st.comp_end_ms;
    out_.compute_total_ms += st.compute_ms;
    return true;
  }

  int add_in_place_read(uint64_t bytes, double rate, const StepTiming& st) {
    return lanes_.add(TransferLanes::kMapped, bytes, rate, st.comp_start_ms, /*on_link=*/true);
  }

  void end_step(size_t s) {
    const StepWalk& walked = walk_.steps[s];
    if (walked.write_back.empty()) return;
    const int job = lanes_.add(TransferLanes::kCopy, walked.d2h_after, rates_.d2h, out_.steps[s].comp_end_ms);
    jobs_[s].write_back = job;
    // Recorded only now, so a stage issued at begin_step(s) waits for earlier steps' write-backs, never for this one.
    for (const Piece& p : walked.write_back) {
      if (p.bytes == 0 || p.object < 0) continue;
      const size_t object = size_t(p.object);
      if (object >= last_write_back_.size()) {
        last_write_back_.resize(std::max(manifest_.objects.size(), object + 1), -1);
      }
      last_write_back_[object] = job;
    }
  }

  double staged_ms(const JobRange& r) const {
    double ms = 0.0;
    for (int id = r.first; id < r.last; ++id) {
      ms += lanes_.job(id).busy_ms;
    }
    return ms;
  }

  // The drained lanes' times.  Busy totals add up in issue order, the order each lane finishes its jobs.
  void collect_transfers() {
    out_.stage_total_ms = staged_ms(first_stage_);
    out_.h2d_total_ms = first_pull_ >= 0 ? lanes_.job(first_pull_).busy_ms : 0.0;
    for (size_t s = 0; s < jobs_.size(); ++s) {
      StepTiming& st = out_.steps[s];
      const StepJobs& jobs = jobs_[s];
      // An empty stage or pull starts and ends at its issue.
      st.stage_start_ms = st.stage_end_ms = st.pull_start_ms = st.pull_end_ms = st.comp_start_ms;
      st.wb_end_ms = st.comp_end_ms;
      if (jobs.stage.first < jobs.stage.last) {
        st.stage_start_ms = lanes_.job(jobs.stage.first).start;
        st.stage_end_ms = lanes_.job(jobs.stage.last - 1).end;
        st.stage_ms = staged_ms(jobs.stage);
      }
      if (jobs.pull >= 0) {
        const TransferLanes::Job& j = lanes_.job(jobs.pull);
        st.pull_start_ms = j.start;
        st.pull_end_ms = j.end;
        st.h2d_ms = j.busy_ms;
      }
      if (jobs.write_back >= 0) {
        const TransferLanes::Job& j = lanes_.job(jobs.write_back);
        st.d2h_ms = j.busy_ms;
        st.wb_end_ms = j.end;
      }
      out_.stage_total_ms += st.stage_ms;
      out_.h2d_total_ms += st.h2d_ms;
      out_.d2h_total_ms += st.d2h_ms;
    }
    const double copy_end = lanes_.free_at(TransferLanes::kCopy);
    out_.exposed_transfer_total_ms += std::max(0.0, copy_end - gpu_free_at_);
    out_.pass_ms = std::max({gpu_free_at_, copy_end, lanes_.free_at(TransferLanes::kStage)});
  }

  const ResourceManifest& manifest_;
  const WalkPlan& plan_;
  const WalkResult& walk_;
  const PrefillStepSpeeds& speeds_;
  const PassRates rates_;
  const size_t pull_ahead_;
  PassTiming& out_;
  TransferLanes lanes_;
  PieceFifo staged_;                  // staging copies no pull has read yet
  std::vector<int> last_write_back_;  // per object, its latest write-back's job (-1 none); empty until the first
  JobRange first_stage_;
  int first_pull_ = -1;
  std::vector<StepJobs> jobs_;
  double gpu_free_at_ = 0.0;
};

}  // namespace

double publish_vmm_ms(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk,
                      const PrefillStepSpeeds& speeds) {
  if (!speeds.vmm.has_value() || !speeds.vmm->valid()) return 0.0;
  const uint64_t granule = speeds.vmm->granule_bytes;
  uint64_t granules = ceil_granules(walk.stream_arena_bytes, granule);
  for (const auto& o : manifest.objects) {
    if (size_t(o.id) < plan.keep.size() && plan.keep[size_t(o.id)] == Keep::resident) {
      granules += ceil_granules(o.bytes, granule);
    }
  }
  return double(granules) * (speeds.vmm->map_ms_per_granule + speeds.vmm->access_ms_per_granule);
}

double in_place_read_rate(const StepWalk& walked, const PrefillStepSpeeds& speeds, size_t step, double mapped_rate) {
  const double pass = speeds.pass_expert_read_bytes_per_ms.empty() ? 0.0 : speeds.pass_expert_read_bytes_per_ms[step];
  if (!(pass > 0.0) || walked.host_read_expert_bytes == 0) return mapped_rate;
  const double ms = double(walked.host_read_bytes - walked.host_read_expert_bytes) / mapped_rate +
                    double(walked.host_read_expert_bytes) / pass;
  return double(walked.host_read_bytes) / ms;
}

PassTiming price_walk_pass(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk_result,
                           const PrefillStepSpeeds& speeds, const DecodeTransitionContext* transition) {
  PassTiming out;
  out.error = refusal(manifest, plan, walk_result, speeds);
  if (!out.error.empty()) return out;
  if (!PassPricer(manifest, plan, walk_result, speeds, &out).run()) return out;
  if (transition && !transition->decode_resident_in_other_phase.empty()) {
    out.error = price_decode_return(manifest, plan, walk_result, speeds, *transition, &out);
    if (!out.error.empty()) return out;
  }
  out.ttft_ms = out.pass_ms + out.decode_copy_back_ms + out.kv_reload_ms + out.transition_vmm_ms;
  out.total_ms = out.ttft_ms;
  out.valid = true;
  return out;
}

}  // namespace flyx::plan
