// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The dense weights the residency left off the device (dense_offload.h): each is read in place, streamed through the
// decode dense ring ahead of its reads (the only way from a pageable copy), or has its MLP run on the CPU.  The ring
// takes device room and its staging pinned room, which the layout then gives up its least valuable weights for.
#include <algorithm>
#include <cmath>

#include "core/plan/decode_layout.h"
#include "core/plan/manifest_objects.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ObjectLocation;
using interfaces::OwnerKind;
using interfaces::ResourceObject;

namespace {

class DensePaths {
 public:
  DensePaths(const DecodeTask& t, DecodeDraft* d)
      : t_(t),
        d_(d),
        speeds_(*t.problem.req.speeds),
        rates_(DenseRates::of(speeds_)),
        by_value_(d->held.rbegin(), d->held.rend()) {
    std::stable_sort(by_value_.begin(), by_value_.end(), worth_less);
  }

  void place() {
    for (const ResourceObject& o : t_.manifest().objects)
      if (is_dense_overflow(t_, *d_, o)) overflow_.push_back(dense_offload_object(t_, *d_, o));
    if (overflow_.empty()) return;
    if (choose() && make_ring_room()) fit_pinned_budget();
  }

 private:
  bool fail(std::string why) {
    d_->error = "UnifiedPlanner::solve_decode_layout: " + std::move(why);
    return false;
  }

  bool cpu_allowed(const DenseOffloadObject& o) const {
    return dense_cpu_allowed(o, speeds_, t_.work().allow_host_compute, t_.work().force_host_compute);
  }

  // What `bytes` of device room cost a round past the `free` ones the layout leaves unused: the saving of the least
  // valuable residents that must go for them (make_ring_room), each whole.
  double room_cost_ms(uint64_t bytes, uint64_t free) const {
    double cost = 0.0;
    for (const HeldWeight& w : by_value_) {
      if (bytes <= free) break;
      const uint64_t b = t_.object(w.id).bytes;
      cost += std::max(0.0, w.density) * double(b);
      free += b;
    }
    return cost;
  }

  // The round's serial time without the overflow's own terms: every step's priced GPU work, less theirs.  What lies
  // between one object and the next (resident weights' steps, what the first's steps run besides its weights) runs
  // beside the ring's copies.
  double split_serial_time() {
    std::unordered_map<int, size_t> index_of;
    for (size_t i = 0; i < overflow_.size(); ++i) index_of.emplace(overflow_[i].id, i);
    const int rows = t_.problem.rows;
    const size_t none = overflow_.size();
    double base = 0.0, since = 0.0;
    size_t run = none;
    const auto& steps = t_.manifest().steps;
    for (size_t s = 0; s < steps.size(); ++s) {
      if (!t_.runs_step(s)) continue;
      size_t at = none;
      for (const auto& u : steps[s].uses) {
        if (const auto it = index_of.find(u.object); it != index_of.end()) {
          at = it->second;
          break;
        }
      }
      if (at != none && at != run) {
        DenseOffloadObject& o = overflow_[at];
        o.serial_before_ms += std::max(0.0, since);
        since = -price_dense_paths(o, rows, speeds_, rates_).gpu_ms / double(o.visits);
        run = at;
      }
      const double ms = speeds_.price_step_compute_ms(t_.facts.step_work[s], rows);
      base += ms;
      since += ms;
    }
    for (const DenseOffloadObject& o : overflow_) base -= price_dense_paths(o, rows, speeds_, rates_).gpu_ms;
    return std::max(0.0, base);
  }

  bool choose() {
    // Rounds that stage pageable experts capture no graphs at all: a streamed layer then costs no further segment.
    const auto& objects = t_.manifest().objects;
    const bool stages_experts = std::any_of(objects.begin(), objects.end(), [&](const ResourceObject& o) {
      return o.kind == ObjectKind::expert_group && d_->host_read(o.id) && d_->pageable(o.id);
    });
    const bool graphs = !t_.variant.disable_own_graphs;
    DenseChoiceRequest req;
    req.rows = t_.problem.rows;
    req.decode_sessions = std::max(1, t_.state().decode_sessions);
    req.streaming_allowed = t_.state().decode_streamed_weights;
    req.graph_loss_ms = graphs && stages_experts ? t_.facts.launch.ungraphed_ms : 0.0;
    req.segment_launch_ms = graphs && !stages_experts ? t_.facts.launch.segment_ms : 0.0;
    req.allow_auto_cpu = t_.work().allow_host_compute;
    req.force_cpu = t_.work().force_host_compute;
    req.force_streamed = streams_every_dense_layer(t_);
    req.base_serial_ms = split_serial_time();
    RingSlots streamed, rests;
    for (const DenseOffloadObject& o : overflow_) {
      (void)streamed.take(o.bytes, o.lead_bytes);
      if (cpu_allowed(o)) (void)rests.take(o.bytes - o.cpu.mlp_bytes, o.lead_bytes);
    }
    const WalkResult walked = t_.walk(d_->walk);
    const uint64_t held = decode_ring_held_bytes(t_.manifest(), d_->walk, walked, t_.problem.req.dense_cpu_fits,
                                                 t_.problem.walk.held_granule_bytes);
    const uint64_t free = t_.budgets.device_bytes - std::min(t_.budgets.device_bytes, held);
    req.arena_cost_ms = room_cost_ms(streamed.bytes(), free);
    req.rest_ring_cost_ms = room_cost_ms(rests.bytes(), free);
    req.objects = overflow_;
    const DenseChoice choice = choose_dense_paths(req, speeds_);
    if (!std::isfinite(choice.round_ms))
      return fail("dense weights spill to pageable memory, which only a streamed decode can read, and the backend runs "
                  "no streamed decode rounds");
    d_->any_streamed = choice.any_streamed;
    d_->any_dense_cpu = choice.any_cpu;
    for (size_t i = 0; i < overflow_.size(); ++i) {
      const int id = overflow_[i].id;
      if (choice.path[i] == DensePath::streamed) {
        d_->place(id, ObjectLocation::streamed);
        spilled_ = spilled_ || d_->pageable(id);
      } else if (choice.path[i] == DensePath::cpu) {
        d_->place(id, ObjectLocation::host_compute);
        d_->cpu_dense[id] = overflow_[i];
      }
    }
    return true;
  }

  // Whether the layout, with the ring in place of the walk's arena share, fits the device.
  bool ring_fits(WalkResult* walked) const {
    *walked = t_.walk(d_->walk);
    return walked->valid &&
           (t_.budgets.device_bytes == 0 ||
            decode_ring_held_bytes(t_.manifest(), d_->walk, *walked, t_.problem.req.dense_cpu_fits,
                                   t_.problem.walk.held_granule_bytes) <= t_.budgets.device_bytes);
  }

  // Gives up residents, the least valuable first, until the ring fits: a drafter's part too, which the rounds of a
  // layout that seldom drafts read in place for less than a layer's MLP costs on the CPU.  A dense layer given up runs
  // its MLP on the CPU where the choice runs MLPs there and its own may run (its rest rides the ring they need
  // already), else it streams.
  bool make_ring_room() {
    if (!d_->any_streamed && !d_->any_dense_cpu) return true;
    size_t next = 0;
    WalkResult walked;
    while (!ring_fits(&walked)) {
      if (!walked.valid || next >= by_value_.size())
        return fail(std::string("the decode dense ring does not fit the device budget") +
                    (walked.error ? std::string(": ") + walked.error : ""));
      const int id = by_value_[next++].id;
      const ResourceObject& o = t_.object(id);
      if (!d_->resident(id)) continue;
      if (o.kind != ObjectKind::dense_weights) {
        d_->place(id, ObjectLocation::host_read, false);
        continue;
      }
      // Pinned while the pinned budget had room for every overflow copy, else pageable beside the spilled ones.
      const DenseOffloadObject dense = dense_offload_object(t_, *d_, o);
      if (!spilled_ && d_->any_dense_cpu && cpu_allowed(dense)) {
        d_->place(id, ObjectLocation::host_compute, false);
        d_->cpu_dense[id] = dense;
      } else {
        d_->place(id, ObjectLocation::streamed, spilled_);
      }
    }
    return true;
  }

  // The stage ring, and a resident the ring displaced, may pass the pinned budget: the dense copies still pinned move
  // to pageable memory (and so stream), the last layers first and those the CPU computes after the rest, until the
  // walk's pinned peak fits.
  bool fit_pinned_budget() {
    if (!t_.state().decode_streamed_weights || !t_.budgets.pinned_cap().capped()) return true;
    for (;;) {
      const WalkResult walked = t_.walk(d_->walk);
      if (!walked.valid || t_.budgets.pinned_cap().holds(walked.host_peak_bytes)) return true;
      int gpu = -1, cpu = -1;
      for (const ResourceObject& o : t_.manifest().objects) {
        if (o.kind != ObjectKind::dense_weights || o.bytes == 0 || d_->resident(o.id) || !d_->pinned(o.id))
          continue;
        (d_->on_cpu(o.id) ? cpu : gpu) = o.id;
      }
      if (gpu >= 0 || cpu >= 0) {
        if (gpu < 0) d_->cpu_dense.erase(cpu);
        d_->place(gpu >= 0 ? gpu : cpu, ObjectLocation::streamed, true);
      } else if (!hold_unstreamable()) {
        return false;
      }
      d_->any_streamed = true;
    }
  }

  // No dense copy is left pinned, yet a weight the ring cannot stream (the head, the embed) is still read in place from
  // pinned memory: it goes resident instead, the largest first, and resident dense layers, least valuable first, stream
  // from pageable memory for its device room.  The bind never meets a read-in-place weight it would have to pin past
  // the budget.
  bool hold_unstreamable() {
    int largest = -1;
    for (const ResourceObject& o : t_.manifest().objects) {
      if (o.kind != ObjectKind::head_weights && o.kind != ObjectKind::embed_weights &&
          o.kind != ObjectKind::drafter_weights)
        continue;
      if (o.bytes == 0 || !d_->host_read(o.id) || !d_->pinned(o.id)) continue;
      if (largest < 0 || o.bytes > t_.object(largest).bytes) largest = o.id;
    }
    if (largest < 0) return fail("streamed dense weights' pinned stage ring does not fit the pinned budget");
    d_->place(largest, ObjectLocation::resident, true);
    size_t next = 0;
    WalkResult walked;
    while (!ring_fits(&walked)) {
      const auto may_stream = [&](int id) {
        return d_->resident(id) && t_.object(id).kind == ObjectKind::dense_weights;
      };
      while (next < by_value_.size() && !may_stream(by_value_[next].id)) ++next;
      if (!walked.valid || next >= by_value_.size())
        return fail("neither the pinned budget nor the device holds the weights the decode ring cannot stream (the "
                    "head, the embed)");
      d_->place(by_value_[next++].id, ObjectLocation::streamed, true);
    }
    return true;
  }

  const DecodeTask& t_;
  DecodeDraft* d_;
  const HardwareSpeeds& speeds_;
  const DenseRates rates_;
  std::vector<HeldWeight> by_value_;          // the residents the search placed, least valuable first
  std::vector<DenseOffloadObject> overflow_;  // in manifest order
  bool spilled_ = false;                      // a streamed one's copy is pageable
};

}  // namespace

DenseOffloadObject dense_offload_object(const DecodeTask& t, const DecodeDraft& d, const ResourceObject& o) {
  DenseOffloadObject out;
  out.id = o.id;
  out.bytes = o.bytes;
  out.lead_bytes = o.lead_bytes;
  out.visits = std::max(t.facts.dense_visits[size_t(o.id)], 1);
  out.flops_per_row = t.facts.dense_flops_per_row[size_t(o.id)];
  out.pageable = d.pageable(o.id);
  if (o.kind == ObjectKind::dense_weights && o.owner.kind == OwnerKind::layer)
    for (const DenseCpuFit& f : t.problem.req.dense_cpu_fits)
      if (f.physical_layer == o.owner.index) out.cpu = f;
  return out;
}

bool is_dense_overflow(const DecodeTask& t, const DecodeDraft& d, const ResourceObject& o) {
  return t.variant.dense_offload && o.kind == ObjectKind::dense_weights && o.bytes > 0 && d.host_read(o.id);
}

bool streams_every_dense_layer(const DecodeTask& t) {
  return t.variant.dense_offload && t.state().decode_streamed_weights && t.state().decode_stream_all;
}

void stream_every_dense_layer(const DecodeTask& t, DecodeDraft* d) {
  for (const ResourceObject& o : t.manifest().objects)
    if (o.kind == ObjectKind::dense_weights && o.bytes > 0 && d->resident(o.id))
      d->place(o.id, ObjectLocation::host_read, false);
  std::erase_if(d->held, [&](const HeldWeight& w) { return !d->resident(w.id); });
}

void place_dense_paths(const DecodeTask& t, DecodeDraft* d) {
  if (!t.variant.dense_offload || t.problem.unlimited_device || !t.problem.req.speeds) return;
  DensePaths(t, d).place();
}

}  // namespace flyx::plan
