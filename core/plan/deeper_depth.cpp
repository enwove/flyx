// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/deeper_depth.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/plan/prefill_equations.h"

namespace flyx::plan {
namespace {

using interfaces::ResourceManifest;

double rate_or(double rate, double otherwise) { return std::isfinite(rate) && rate > 0.0 ? rate : otherwise; }

bool pageable_home(const WalkPlan& plan, int object) {
  if (object < 0) return false;
  const size_t i = size_t(object);
  if (i < plan.host_tier.size() && plan.host_tier[i] != int8_t(FLYX_RES_HOST_UNSPECIFIED)) {
    return plan.host_tier[i] == int8_t(FLYX_RES_HOST_PAGEABLE);
  }
  return i < plan.host_pageable.size() && plan.host_pageable[i] != 0;
}

// A walked pass as transfers with deadlines: what each step computes, and what the step that uses a transfer waits for,
// apart from the ring depths it was walked at.  The transfers price_walk_pass times, less what a heuristic leaves out:
// a stage's wait for an earlier write-back of its object, the host DDR cap, in-place reads sharing the link.
//
// Depths are int64: a source depth of INT_MAX plus one never overflows, and every depth at or past the step count
// replays the same (all pulls, resp. all stages, before the pass), so a replay clamps to the step count.
class RingReplay {
 public:
  // False: inputs it cannot read (see propose_deeper_prefill_depth).
  bool read(const ResourceManifest& manifest, const WalkPlan& plan, const WalkResult& walk,
            const PrefillStepSpeeds& speeds) {
    const size_t n = walk.steps.size();
    if (n < 2 || !walk.valid || speeds.step_compute_ms.size() != n) return false;
    if (!speeds.hosted_read_bytes.empty() && speeds.hosted_read_bytes.size() != n) return false;
    if (!speeds.pass_expert_read_bytes_per_ms.empty() && speeds.pass_expert_read_bytes_per_ms.size() != n) return false;
    h2d_rate_ = rate_or(speeds.pcie_h2d_bytes_per_ms, 0.0);
    if (h2d_rate_ <= 0.0) return false;
    stage_rate_ = rate_or(speeds.stage_bytes_per_ms, 0.0);

    steps_.assign(n, {});
    uses_.assign(n, {});
    pull_end_.assign(n, 0.0);
    stage_end_.assign(n, 0.0);
    source_pull_ = std::max<int64_t>(1, plan.pull_ahead);
    first_.pulls = !walk.pull_before_first.empty();
    add_pieces(plan, walk.pull_before_first, &first_);
    for (size_t s = 0; s < n; ++s) {
      if (!read_step(walk.steps[s], speeds, s)) return false;
      if (walk.steps[s].pull_for_next.empty()) continue;
      if (source_pull_ >= int64_t(n - s)) return false;  // a pull past the last step
      Transfer& use = uses_[s + size_t(source_pull_)];
      use.pulls = true;
      add_pieces(plan, walk.steps[s].pull_for_next, &use);
    }
    // Step 0's VMM holds the one-time publish map; price_walk_pass takes exactly this out of it.
    steps_[0].vmm_ms = std::max(0.0, steps_[0].vmm_ms - publish_vmm_ms(manifest, plan, walk, speeds));
    compute_before_.assign(n + 1, 0.0);
    for (size_t s = 0; s < n; ++s) compute_before_[s + 1] = compute_before_[s] + steps_[s].compute_ms;
    return true;
  }

  int64_t steps() const { return int64_t(steps_.size()); }
  int64_t source_pull() const { return source_pull_; }
  bool pulls() const {
    return first_.pulls || std::any_of(uses_.begin(), uses_.end(), [](const Transfer& t) { return t.pulls; });
  }
  bool stages() const { return stages_; }
  bool stages_priced() const { return stages_ && stage_rate_ > 0.0; }

  // The pass's end on three lanes at price_walk_pass's issue points.  Before the pass: the stages of every use below
  // P + S, in use order, then one pull holding every use below P, which each step below P waits for whole.  When step
  // s's compute starts: the stage for use s + P + S, then the pull for use s + P after its stage (none when that use
  // pulls nothing).  Behind its compute: its write-back, on the pulls' lane.
  double makespan(int64_t pull_ahead, int64_t stage_ahead) {
    const size_t n = steps_.size();
    const size_t P = size_t(std::clamp<int64_t>(pull_ahead, 1, steps()));
    const size_t S = size_t(std::clamp<int64_t>(stage_ahead, 1, steps()));
    std::fill(stage_end_.begin(), stage_end_.end(), 0.0);
    double cpu = first_.stage_ms;
    double link = 0.0;
    start_pass(P, std::min(n, P + S), &cpu, &link);
    double gpu = 0.0;
    for (size_t s = 0; s < n; ++s) {
      const double start = std::max(gpu + steps_[s].vmm_ms, pull_end_[s]);
      if (const size_t u = s + P + S; u < n && uses_[u].stage_ms > 0.0) {
        stage_end_[u] = cpu = std::max(cpu, start) + uses_[u].stage_ms;
      }
      if (const size_t u = s + P; u < n) {
        // No pull: nothing to wait for, and the lane's queue is untouched.
        pull_end_[u] = start;
        if (uses_[u].pulls) pull_end_[u] = link = std::max({link, start, stage_end_[u]}) + uses_[u].pull_ms;
      }
      gpu = start + steps_[s].compute_ms;
      if (steps_[s].writes_back) link = std::max(link, gpu) + steps_[s].write_back_ms;
    }
    return std::max({gpu, link, cpu});
  }

  // The pull depth at which every pull has its own time in compute before it is due.  A pull that would then overlap
  // an earlier write-back goes ahead of it on their lane.
  int64_t pull_depth_needed() const {
    int64_t need = source_pull_;
    int64_t write = -1;
    double write_end = 0.0;
    for (size_t u = 0; u < uses_.size(); ++u) {
      if (uses_[u].pulls) {
        const double ms = uses_[u].pull_ms;
        need = std::max(need, int64_t(prefill::cover(compute_before_, u, ms)));
        // Only a pull before the pass can overlap step 0's mapping.
        if (steps_[0].vmm_ms > 0.0 && ms > compute_before_[u]) need = std::max(need, int64_t(u + 1));
        if (write >= 0 && write_end > compute_before_[u] - ms) need = std::max(need, int64_t(u) - write);
      }
      if (steps_[u].writes_back) {
        write = int64_t(u);
        write_end = std::max(write_end, compute_before_[u + 1]) + steps_[u].write_back_ms;
      }
    }
    return need;
  }

  // The stage depth at which every stage ends by the issue of the pull that reads it, `pull_ahead` steps before its
  // use; at least `least`.
  int64_t stage_depth_needed(int64_t pull_ahead, int64_t least) const {
    const size_t at = size_t(std::min(pull_ahead, steps()));
    int64_t need = least;
    for (size_t u = at; u < uses_.size(); ++u) {
      if (uses_[u].stage_ms > 0.0) {
        need = std::max(need, int64_t(prefill::cover(compute_before_, u - at, uses_[u].stage_ms)));
      }
    }
    return need;
  }

 private:
  struct Step {
    double compute_ms = 0.0;  // its in-place reads included, as if nothing shared the link
    double vmm_ms = 0.0;
    double write_back_ms = 0.0;
    bool writes_back = false;
  };
  // What one use step's pieces take to stage and to pull.
  struct Transfer {
    double pull_ms = 0.0;
    double stage_ms = 0.0;
    bool pulls = false;  // a pull is issued, of no bytes too
  };

  bool read_step(const StepWalk& walked, const PrefillStepSpeeds& speeds, size_t s) {
    const double kernel = speeds.step_compute_ms[s];
    if (!std::isfinite(kernel) || kernel < 0.0) return false;
    Step& step = steps_[s];
    step.compute_ms = kernel;
    if (walked.host_read_bytes > 0) {
      const double mapped = rate_or(speeds.pcie_mapped_bytes_per_ms, h2d_rate_);
      step.compute_ms += double(walked.host_read_bytes) / in_place_read_rate(walked, speeds, s, mapped);
    }
    if (!speeds.hosted_read_bytes.empty() && speeds.hosted_read_bytes[s] > 0) {
      step.compute_ms += double(speeds.hosted_read_bytes[s]) / rate_or(speeds.hosted_read_bytes_per_ms, h2d_rate_);
    }
    step.vmm_ms = std::isfinite(walked.vmm_overhead_ms) ? std::max(0.0, walked.vmm_overhead_ms) : 0.0;
    if (!walked.write_back.empty()) {
      step.writes_back = true;
      step.write_back_ms = double(walked.d2h_after) / rate_or(speeds.pcie_d2h_bytes_per_ms, h2d_rate_);
    }
    return true;
  }

  void add_pieces(const WalkPlan& plan, const std::vector<Piece>& pieces, Transfer* t) {
    for (const Piece& p : pieces) {
      t->pull_ms += double(p.bytes) / h2d_rate_;
      if (!pageable_home(plan, p.object)) continue;
      stages_ = true;
      if (stage_rate_ > 0.0) t->stage_ms += double(p.bytes) / stage_rate_;
    }
  }

  // The stages of the uses below `staged`, and the one pull of the uses below `pulled` after its own stages.  The uses
  // the source pulled before the pass stay there whole at every depth replayed (none is shallower than the source's).
  void start_pass(size_t pulled, size_t staged, double* cpu, double* link) {
    double ready = *cpu;
    bool pulls = first_.pulls;
    double pull_ms = first_.pull_ms;
    for (size_t u = 0; u < staged; ++u) {
      if (uses_[u].stage_ms > 0.0) stage_end_[u] = *cpu += uses_[u].stage_ms;
      if (u >= pulled) continue;
      if (uses_[u].stage_ms > 0.0) ready = *cpu;
      if (uses_[u].pulls) {
        pulls = true;
        pull_ms += uses_[u].pull_ms;
      }
    }
    if (pulls) *link = ready + pull_ms;
    std::fill(pull_end_.begin(), pull_end_.begin() + std::ptrdiff_t(pulled), *link);
  }

  double h2d_rate_ = 0.0;
  double stage_rate_ = 0.0;  // 0: stages have no price
  int64_t source_pull_ = 1;
  Transfer first_;  // before the first step
  std::vector<Step> steps_;
  std::vector<Transfer> uses_;           // per use step, what is pulled during the pass for it
  std::vector<double> compute_before_;   // [s]: the compute of the steps below s
  bool stages_ = false;
  std::vector<double> pull_end_, stage_end_;  // per use step, of the replay under way
};

}  // namespace

std::optional<DeeperDepthProposal> propose_deeper_prefill_depth(const ResourceManifest& manifest,
                                                                const WalkPlan& plan, const WalkResult& walk,
                                                                const PrefillStepSpeeds& speeds, int pull_limit) {
  RingReplay ring;
  if (!ring.read(manifest, plan, walk, speeds) || !ring.pulls()) return std::nullopt;
  const int64_t source_pull = ring.source_pull();
  const int64_t source_stage = plan.stage_ahead > 0 ? int64_t(plan.stage_ahead) : source_pull;
  int64_t pull = source_pull;
  int64_t stage = source_stage;
  DeeperDepthProposal best;
  best.source_replay_ms = best.replay_ms = ring.makespan(pull, stage);
  const double tie = 1e-9 * std::max(1.0, best.source_replay_ms);

  // A deeper ring also makes the pull before the pass larger, so covering every deadline does not imply a shorter pass:
  // each derived depth is replayed once.
  const auto keep_if_shorter = [&](int64_t p, int64_t s) {
    const double ms = ring.makespan(p, s);
    if (!(ms < best.replay_ms - tie)) return;
    best.replay_ms = ms;
    pull = p;
    stage = s;
  };
  const int64_t limit = std::max<int64_t>(1, std::min<int64_t>(pull_limit, ring.steps()));
  const int64_t deeper_pull = std::min(ring.pull_depth_needed(), limit);
  if (deeper_pull > source_pull) keep_if_shorter(deeper_pull, source_stage);
  if (ring.stages_priced()) {
    const int64_t deeper_stage = ring.stage_depth_needed(pull, source_stage);
    if (deeper_stage > source_stage) keep_if_shorter(pull, deeper_stage);
  }
  if (pull == source_pull && stage == source_stage) return std::nullopt;
  best.pull_ahead = int(pull);  // at most the limit, an int
  // Nothing staged: the source's own depth as it stated it (0 = pull_ahead).
  best.stage_ahead = ring.stages() ? int(std::min<int64_t>(stage, std::numeric_limits<int>::max())) : plan.stage_ahead;
  return best;
}

}  // namespace flyx::plan
