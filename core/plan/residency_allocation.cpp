// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency_allocation.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>

#include "core/plan/prefill_equations.h"

namespace flyx::plan {
namespace {

constexpr double kMsEps = 1e-9;

uint64_t less(uint64_t a, uint64_t b) { return a - std::min(a, b); }

// What the stream arena holds at each step, as weights leave it to stay on the device.  Keeping a weight lowers the
// arena only by the drop of its peak over all steps: nothing while another step still holds that peak.
class StreamDemand {
 public:
  StreamDemand(const WalkResult& walk, const UseTimeline& uses, int pull_ahead)
      : uses_(uses), pull_ahead_(pull_ahead), live_(walk.steps.size()) {
    for (size_t s = 0; s < live_.size(); ++s) {
      const StepWalk& step = walk.steps[s];
      live_[s] = step.streamed_bytes + step.prefetch_bytes + step.workspace_bytes;
    }
    find_peak();
  }

  uint64_t peak() const { return peak_; }

  uint64_t peak_drop_without(int id, uint64_t bytes) const {
    size_t at_peak = 0;
    for_each_live_step(id, [&](size_t s) { at_peak += live_[s] == peak_; });
    if (at_peak != steps_at_peak_) return 0;
    uint64_t next = 0;
    for (size_t s = 0; s < live_.size(); ++s) {
      next = std::max(next, uses_.live(id, int(s), pull_ahead_, false) ? less(live_[s], bytes) : live_[s]);
    }
    return peak_ - next;
  }

  void remove(int id, uint64_t bytes) {
    bool at_peak = false;
    for_each_live_step(id, [&](size_t s) {
      at_peak = at_peak || live_[s] == peak_;
      live_[s] = less(live_[s], bytes);
    });
    if (at_peak) find_peak();
  }

 private:
  // The steps a streamed weight is in the arena at: from `pull_ahead` before each use to the use.
  template <typename Fn>
  void for_each_live_step(int id, Fn&& fn) const {
    int next = 0;
    for (const int use : uses_.uses(id)) {
      for (int s = std::max(next, use - pull_ahead_); s <= use; ++s) fn(size_t(s));
      next = use + 1;
    }
  }

  void find_peak() {
    peak_ = live_.empty() ? 0 : *std::max_element(live_.begin(), live_.end());
    steps_at_peak_ = size_t(std::count(live_.begin(), live_.end(), peak_));
  }

  const UseTimeline& uses_;
  const int pull_ahead_;
  std::vector<uint64_t> live_;
  uint64_t peak_ = 0;
  size_t steps_at_peak_ = 0;
};

// A weight worth keeping.
struct Item {
  size_t id = 0;
  uint64_t bytes = 0;
  double rate = 0.0;             // bytes/ms of its pulls
  double extra_move_ms = 0.0;    // what keeping it adds to the moves before and after the pass
  double saved_per_byte = 0.0;   // ms, as the waits were before anything was kept
  bool releases_host = false;    // kept, it needs no host copy
  bool pageable = false;
  bool only_for_spill = false;   // no time saved: only its pinned bytes are of use, to a spilled weight
};

class Allocator {
 public:
  Allocator(const AllocationProblem& p, ResidencyChoice* choice)
      : p_(p),
        m_(*p.input.manifest),
        floor_(p.floor),
        measure_(p.floor.measure),
        link_(p.input.speeds.pcie_h2d_bytes_per_ms),
        pull_ahead_(p.floor.plan.pull_ahead),
        choice_(*choice) {}

  Allocation run() {
    if (!(link_ > 0.0)) return out_;
    const uint64_t room = room_with_startup_slots();
    if (room == 0) return out_;
    const uint64_t rows = hold_rows(room);
    set_limits(room - rows, rows);
    gather_waits();
    rank_weights();

    StreamDemand demand(floor_.walk, p_.uses, pull_ahead_);
    demand_ = &demand;
    if (measure_.device_bounded) arena_credit_ = std::min(floor_.walk.stream_arena_bytes, demand.peak());
    // The host's hard deficits first, each with no more bytes than it needs, so a small one never crowds a weight
    // worth more off the device; then what is left in order of value.
    for (const Item& w : items_) {
      if (pinned_deficit_ == 0) break;
      if (w.releases_host && !w.pageable) promote(w, /*required=*/true);
    }
    for (const Item& w : items_) {
      if (ram_deficit_ == 0) break;
      if (w.releases_host) promote(w, /*required=*/true);
    }
    for (const Item& w : items_) promote(w, /*required=*/false);
    return out_;
  }

 private:
  // The device bytes to give away.  A weight that stays needs no slot in the stream arena, so even with nothing to
  // spare the pull before the pass can trade its slots for residents of the same size; the caller's walk says what
  // really coalesces.
  uint64_t room_with_startup_slots() const {
    if (!measure_.device_bounded) return UINT64_MAX;
    uint64_t startup = 0;
    for (const Piece& piece : floor_.walk.pull_before_first) startup += piece.bytes;
    if (floor_.walk.pull_before_first.empty()) return measure_.device_spare_bytes;
    const uint64_t spare = std::min(measure_.device_spare_bytes, p_.weight_limit);
    return spare + std::min({startup, floor_.walk.stream_arena_bytes, p_.weight_limit - spare});
  }

  // Holds the rows that fit, the most traffic saved per byte first; rows whose lives never meet share bytes.  Returns
  // the most they hold at once.
  uint64_t hold_rows(uint64_t room) {
    std::vector<uint64_t> held(m_.steps.size());
    uint64_t peak = 0;
    for (const RowHold& row : p_.rows) {
      const std::span<uint64_t> life = std::span(held).subspan(size_t(row.first_step),
                                                               size_t(row.last_step - row.first_step) + 1);
      const uint64_t beside = *std::max_element(life.begin(), life.end());
      if (row.bytes > room - beside) continue;
      for (uint64_t& bytes : life) bytes += row.bytes;
      peak = std::max(peak, beside + row.bytes);
      choice_.hold[size_t(row.id)] = 1;
      out_.changed = true;
    }
    return peak;
  }

  void set_limits(uint64_t room, uint64_t rows) {
    pinned_deficit_ = measure_.pinned_deficit_bytes;
    ram_deficit_ = measure_.ram_deficit_bytes;
    spare_ = weight_room_ = room;
    if (measure_.device_bounded) {
      spare_ = less(measure_.device_spare_bytes, rows);
      weight_room_ = less(p_.weight_limit, rows);
      // Where a later pass is tighter than the walked one, its merged startup pull is what fills it: weights of step
      // 0's pull can take that much more of its arena.
      tail_credit_ = less(measure_.held_vram_bytes, floor_.walk.held_peak_bytes);
    }
    // While host tiers are still open, a resident with no host copy also frees pinned bytes for a spilled weight.
    // Where that is all it does, it may use only what the decode pool leaves idle.
    const uint64_t pool = p_.input.decode_held_peak_bytes ? p_.input.decode_held_peak_bytes : UINT64_MAX;
    idle_pool_ = less(less(pool, measure_.held_vram_bytes), rows);
    if (floor_.feasible && p_.input.fixed_host_pageable.empty()) spilled_ = measure_.pageable_bytes;
  }

  // The uncovered milliseconds at each deadline.  The pull before the pass is one job, whose wait counts once.
  void gather_waits() {
    wait_.assign(m_.steps.size(), 0.0);
    for (const StepTiming& step : floor_.timing.steps) wait_[deadline(step.step_index)] += step.exposed_transfer_ms;
  }

  size_t deadline(int step) const { return prefill::deadline(step, pull_ahead_); }

  // What keeping it saves over every pass, as the waits are now, less the move it adds.
  double gain_ms(const Item& w) const {
    return prefill::gain_ms(p_.uses[w.id].pulls, pull_ahead_, wait_, double(w.bytes) / w.rate, p_.passes,
                            w.extra_move_ms);
  }

  // Most uncovered time saved per device byte first; for equal savings the one that avoids more copies of each byte.
  // Stable, so neighbouring experts stay together.
  void rank_weights() {
    items_.reserve(p_.weights.size());
    for (const int id : p_.weights) {
      if (const std::optional<Item> w = consider(size_t(id))) items_.push_back(*w);
    }
    std::stable_sort(items_.begin(), items_.end(), [&](const Item& a, const Item& b) {
      if (a.saved_per_byte != b.saved_per_byte) return a.saved_per_byte > b.saved_per_byte;
      return p_.uses[a.id].pulls.size() > p_.uses[b.id].pulls.size();
    });
  }

  std::optional<Item> consider(size_t id) const {
    if (floor_.plan.keep[id] == Keep::host_read) return std::nullopt;  // read in place: no pull to remove
    const std::vector<uint8_t>& moves_off = p_.input.moves_off_device_in_other_phase;
    Item w;
    w.id = id;
    w.bytes = m_.objects[id].bytes;
    w.pageable = floor_.plan.host_pageable[id] != 0;
    w.rate = through_host(link_, w.pageable);
    w.extra_move_ms = extra_move_ms(w);
    w.releases_host = moves_off.empty() || !moves_off[id];
    const double gain = gain_ms(w);
    w.saved_per_byte = gain / double(w.bytes);
    const bool relieves_host = w.releases_host && (ram_deficit_ || (pinned_deficit_ && !w.pageable));
    if (gain > kMsEps || (gain >= -kMsEps && w.extra_move_ms > 0) || relieves_host) return w;
    w.only_for_spill = true;
    if (spilled_ && w.releases_host && gain >= -kMsEps && w.bytes <= idle_pool_) return w;
    return std::nullopt;
  }

  // A pageable copy crosses the link no faster than the CPU copies it.
  double through_host(double link, bool pageable) const {
    const double stage = p_.input.speeds.stage_bytes_per_ms;
    return pageable && stage > 0 ? std::min(link, stage) : link;
  }

  // Its load before the pass, less the write-back a device-only copy avoids and its share of the return to decode.
  double extra_move_ms(const Item& w) const {
    const ResidencySolverInput& in = p_.input;
    const double bytes = double(w.bytes);
    const uint8_t source = in.move_in_source.empty() ? kMoveInUnknown : in.move_in_source[w.id];
    const bool loads = in.price_move_in && (source == kMoveInNoDeviceCopy || source == kMoveInUnknown);
    const bool retires = in.price_move_in && source == kMoveInDeviceOnly;
    const double d2h = in.speeds.pcie_d2h_bytes_per_ms > 0 ? in.speeds.pcie_d2h_bytes_per_ms : link_;
    const PassTiming& t = floor_.timing;
    const bool returns = !in.decode_resident_in_other_phase.empty() && in.decode_resident_in_other_phase[w.id] &&
                         t.decode_only_weight_bytes > 0;
    const double load_ms = loads ? bytes / w.rate : 0.0;
    const double retire_ms = retires ? bytes / through_host(d2h, w.pageable) : 0.0;
    const double return_ms = returns ? bytes * t.decode_copy_back_ms / double(t.decode_only_weight_bytes) : 0.0;
    return load_ms - retire_ms - return_ms;
  }

  // Keeps `w` if it still fits; one that is not required, only if it still saves time as the waits are now.
  void promote(const Item& w, bool required) {
    if (choice_.resident[w.id] || w.bytes > weight_room_) return;
    if (w.only_for_spill && (spilled_ == 0 || w.bytes > idle_pool_)) return;
    uint64_t arena_drop = 0;
    if (arena_credit_ > 0) arena_drop = std::min(demand_->peak_drop_without(int(w.id), w.bytes), arena_credit_);
    uint64_t tail_drop = 0;
    if (p_.uses.live(int(w.id), 0, pull_ahead_, false)) tail_drop = std::min(w.bytes - arena_drop, tail_credit_);
    const uint64_t net = w.bytes - arena_drop - tail_drop;
    if (net > spare_) return;
    if (!required) {
      const double gain = gain_ms(w);
      if (gain < -kMsEps) return;
      if (gain <= kMsEps && w.extra_move_ms <= 0 && w.bytes > spare_) return;
    }

    choice_.resident[w.id] = 1;
    out_.promoted.push_back(int(w.id));
    out_.relieved_spill = out_.relieved_spill || w.only_for_spill;
    out_.changed = true;
    weight_room_ -= w.bytes;
    idle_pool_ = less(idle_pool_, w.bytes);
    spare_ -= net;
    arena_credit_ -= arena_drop;
    tail_credit_ -= tail_drop;
    if (arena_credit_ > 0) demand_->remove(int(w.id), w.bytes);
    if (w.releases_host) {
      spilled_ = less(spilled_, w.bytes);
      ram_deficit_ = less(ram_deficit_, w.bytes);
      if (!w.pageable) pinned_deficit_ = less(pinned_deficit_, w.bytes);
    }
    for (const int use : p_.uses[w.id].pulls) {
      double& ms = wait_[deadline(use)];
      ms = std::max(0.0, ms - double(w.bytes) / w.rate);
    }
  }

  const AllocationProblem& p_;
  const interfaces::ResourceManifest& m_;
  const EvaluatedPlan& floor_;
  const CandidateMeasure& measure_;
  const double link_;
  const int pull_ahead_;
  ResidencyChoice& choice_;
  Allocation out_;

  uint64_t spare_ = 0;        // device bytes free at the tightest pass's peak
  uint64_t weight_room_ = 0;  // for all residents together
  uint64_t arena_credit_ = 0;  // the most the stream arena may still be counted to shrink
  uint64_t tail_credit_ = 0;
  uint64_t idle_pool_ = 0;
  uint64_t spilled_ = 0;      // pageable bytes that would rather be pinned
  uint64_t pinned_deficit_ = 0;
  uint64_t ram_deficit_ = 0;
  std::vector<double> wait_;
  std::vector<Item> items_;
  StreamDemand* demand_ = nullptr;
};

}  // namespace

Allocation allocate_residency(const AllocationProblem& problem, ResidencyChoice* choice) {
  return Allocator(problem, choice).run();
}

}  // namespace flyx::plan
