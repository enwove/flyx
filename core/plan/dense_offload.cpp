// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/dense_offload.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "flyx/backend_types.h"

namespace flyx::plan {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

double positive_or(double v, double fallback) { return v > 0.0 && std::isfinite(v) ? v : fallback; }

bool has_cpu_path(const DenseOffloadObject& o) {
  return !o.pageable && o.cpu.physical_layer >= 0 && o.cpu.executable && o.cpu.mlp_bytes > 0 &&
         o.cpu.mlp_bytes <= o.bytes && o.cpu.hidden > 0;
}

}  // namespace

DenseRates DenseRates::of(const HardwareSpeeds& speeds) {
  const HardwareSpeeds def = HardwareSpeeds::conservative_defaults();
  DenseRates r;
  r.h2d_bytes_per_ms = positive_or(speeds.pcie_h2d_bytes_per_ms, def.pcie_h2d_bytes_per_ms);
  // A dense layer read in place: the GEMV's measured rate where the backend gave one, else the generic mapped read.
  r.mapped_bytes_per_ms = positive_or(speeds.dense_host_read_bytes_per_ms,
                                     positive_or(speeds.mapped_read_bytes_per_ms(), r.h2d_bytes_per_ms));
  r.stage_bytes_per_ms = speeds.staging_bytes_per_ms();
  r.hbm_bytes_per_ms = positive_or(speeds.gpu_hbm_bytes_per_ms, def.gpu_hbm_bytes_per_ms);
  return r;
}

DensePathPrice price_dense_paths(const DenseOffloadObject& o, int rows, const HardwareSpeeds& speeds,
                                 const DenseRates& rates) {
  DensePathPrice p;
  const int R = std::max(rows, 1);
  const double visits = double(std::max(o.visits, 1));
  const double bytes = double(o.bytes);
  const double gpu_flops = std::max(speeds.effective_flops_per_ms(R), 1.0);
  // T_gpu(R) of `b` bytes holding `f` FLOPs a row, read from device memory or (host_read) in place over the link.
  const auto gpu_of = [&](double b, double f) { return std::max(b / rates.hbm_bytes_per_ms, double(R) * f / gpu_flops); };
  const auto read_of = [&](double b, double f) { return std::max(b / rates.mapped_bytes_per_ms, double(R) * f / gpu_flops); };
  p.gpu_ms = visits * gpu_of(bytes, o.flops_per_row);
  p.host_read_ms = o.pageable ? kInf : visits * read_of(bytes, o.flops_per_row);
  p.dma_ms = visits * bytes / rates.h2d_bytes_per_ms;
  p.stage_ms = o.pageable ? visits * bytes / rates.stage_bytes_per_ms : 0.0;
  if (has_cpu_path(o)) {
    // The rows each way in float32: the normed input down, the MLP's output back.
    const uint64_t handoff = uint64_t(2) * uint64_t(R) * uint64_t(o.cpu.hidden) * sizeof(float);
    const double cpu = speeds.price_dense_cpu_mlp_ms(o.cpu.mlp_bytes, handoff, R, o.cpu.mlp_flops_per_row);
    const double rest_flops = std::max(0.0, o.flops_per_row - o.cpu.mlp_flops_per_row);
    const double rest = double(o.bytes - o.cpu.mlp_bytes);
    p.cpu_mlp_ms = visits * cpu;
    p.cpu_ms = visits * (cpu + gpu_of(rest, rest_flops));
    p.rest_dma_ms = visits * rest / rates.h2d_bytes_per_ms;
  } else {
    p.cpu_ms = kInf;
    p.rest_dma_ms = kInf;
  }
  return p;
}

bool dense_cpu_allowed(const DenseOffloadObject& o, const HardwareSpeeds& speeds, bool allow_auto, bool force) {
  if (!has_cpu_path(o)) return false;
  if (force) return true;
  return allow_auto && o.cpu.bit_exact && speeds.cpu_cold_bit_exact_with_gpu && speeds.cpu_cold_bytes_per_ms > 0.0;
}

RingSlots::Parts RingSlots::take(uint64_t carried, uint64_t lead) {
  Parts parts;
  if (carried == 0) return parts;
  if (lead == 0) lead = last_ == 1 ? carried : 0;
  parts.bytes[0] = std::min(lead, carried);
  parts.bytes[1] = carried - parts.bytes[0];
  last_ = parts.bytes[1] > 0 ? 1 : 0;
  for (int slot : {0, 1}) largest_[slot] = std::max(largest_[slot], parts.bytes[slot]);
  return parts;
}

uint64_t RingSlots::bytes() const {
  return (largest_[0] + 255) / 256 * 256 + (largest_[1] + 255) / 256 * 256;
}

DenseRingRound dense_ring_round(const std::vector<DenseRingPiece>& pieces) {
  const size_t n = pieces.size();
  const auto carried = [&](size_t i) { return pieces[i].copy_ms >= 0.0; };
  // The next piece past each that reads its slot, and each slot's first.
  std::vector<size_t> next(n, n);
  size_t first[2] = {n, n};
  for (size_t i = n; i-- > 0;) {
    if (!carried(i)) continue;
    next[i] = first[pieces[i].slot];
    first[pieces[i].slot] = i;
  }
  // The copies the link has yet to finish or a piece to take, at most one a slot, in the order it works on them.
  struct Copy {
    size_t piece;
    double left;
  } queue[2] = {{n, 0.0}, {n, 0.0}};
  const auto issue = [&](size_t piece) {
    if (piece < n) queue[queue[0].piece == n ? 0 : 1] = {piece, pieces[piece].copy_ms};
  };
  issue(std::min(first[0], first[1]));
  issue(std::max(first[0], first[1]));
  DenseRingRound round;
  bool after_cpu = false;
  for (size_t i = 0; i < n; ++i) {
    const DenseRingPiece& p = pieces[i];
    const bool left = i > 0 && carried(i - 1) && next[i - 1] < n;  // the slot read so far takes its next part
    if (left) issue(next[i - 1]);
    if (i > 0 && !p.on_cpu && (after_cpu || carried(i) || left)) ++round.cuts;
    after_cpu = p.on_cpu;
    if (carried(i)) {
      round.ms += queue[0].left;
      queue[0].left = 0.0;
      if (queue[0].piece != i) {
        round.ms += queue[1].left;
      } else {
        queue[0] = queue[1];
      }
      queue[1] = {n, 0.0};
    }
    if (!p.holds_link) {
      const double done = std::min(queue[0].left, p.serial_ms);
      queue[0].left -= done;
      queue[1].left = std::max(0.0, queue[1].left - (p.serial_ms - done));
    }
    round.ms += p.serial_ms;
  }
  return round;
}

void add_ring_layer(std::vector<DenseRingPiece>* pieces, const RingSlots::Parts& parts, double copy_ms,
                    double serial_ms, double cpu_mlp_ms, bool holds_link) {
  const double total = double(std::max<uint64_t>(parts.total(), 1));
  const auto add = [&](double ms, int slot, bool on_cpu) {
    const uint64_t bytes = parts.bytes[slot];
    pieces->push_back({ms, bytes > 0 ? copy_ms * double(bytes) / total : -1.0, slot, holds_link, on_cpu});
  };
  if (cpu_mlp_ms > 0.0) {
    add(std::max(0.0, serial_ms - cpu_mlp_ms), parts.bytes[0] > 0 ? 0 : 1, false);
    if (parts.bytes[0] > 0) add(cpu_mlp_ms, 1, true);
    else pieces->push_back({.serial_ms = cpu_mlp_ms, .holds_link = holds_link, .on_cpu = true});
    return;
  }
  for (int slot : {0, 1})
    if (parts.bytes[slot] > 0) add(serial_ms * double(parts.bytes[slot]) / total, slot, false);
}

namespace {

// Finds the cheapest paths for one request: some paths to begin with, and then ever more of their objects streamed.
class DenseChooser {
 public:
  DenseChooser(const DenseChoiceRequest& req, const HardwareSpeeds& speeds)
      : req_(req), speeds_(speeds), rates_(DenseRates::of(speeds)) {
    double before = 0.0;
    for (const DenseOffloadObject& o : req.objects) {
      price_.push_back(price_dense_paths(o, req.rows, speeds, rates_));
      any_pageable_ = any_pageable_ || o.pageable;
      before += std::max(0.0, o.serial_before_ms);
    }
    after_last_ms_ = std::max(0.0, req.base_serial_ms - before);
  }

  DenseChoice choose() {
    DenseChoice out;
    out.host_read_round_ms = host_read_round_ms();
    if (any_pageable_ && !req_.streaming_allowed) {
      out.path.assign(req_.objects.size(), DensePath::host_read);
      out.round_ms = kInf;
      return out;
    }
    const Paths cheapest = unstreamed(true);
    Candidate best = sweep(cheapest);
    // No MLP on the CPU at all may be cheaper still: its rounds need no ring, or the ring's copies are not held up by
    // an MLP that the CPU computes between them.
    if (holds(cheapest, DensePath::cpu) && !req_.force_cpu) {
      Candidate off_cpu = sweep(unstreamed(false));
      if (off_cpu.compare_ms <= best.compare_ms) best = std::move(off_cpu);
    }
    out.any_streamed = holds(best.paths, DensePath::streamed);
    out.any_cpu = holds(best.paths, DensePath::cpu);
    out.path = std::move(best.paths);
    out.round_ms = best.round_ms;
    return out;
  }

 private:
  using Paths = std::vector<DensePath>;  // by object

  struct Candidate {
    Paths paths;
    double round_ms;
    double compare_ms;  // what it is judged by: round_ms, or a session's share of a round that several share
  };

  static bool holds(const Paths& paths, DensePath path) {
    return std::find(paths.begin(), paths.end(), path) != paths.end();
  }

  // What the round waits for while object `i` runs on `path`, its copies aside.
  double serial_ms(size_t i, DensePath path) const {
    const DensePathPrice& p = price_[i];
    return path == DensePath::streamed ? p.gpu_ms : path == DensePath::cpu ? p.cpu_ms : p.host_read_ms;
  }

  // Only what has to be streamed (from pageable memory) streamed.  The rest is read in place or, with_cpu, has its MLP
  // on the CPU: a forced choice wherever it runs there, an automatic one only where that is cheaper.
  Paths unstreamed(bool with_cpu) const {
    Paths paths;
    for (size_t i = 0; i < price_.size(); ++i) {
      const DenseOffloadObject& o = req_.objects[i];
      const bool cpu = with_cpu && dense_cpu_allowed(o, speeds_, req_.allow_auto_cpu, req_.force_cpu) &&
                       (req_.force_cpu || price_[i].cpu_ms < price_[i].host_read_ms);
      paths.push_back(o.pageable ? DensePath::streamed : cpu ? DensePath::cpu : DensePath::host_read);
    }
    return paths;
  }

  double host_read_round_ms() const {
    double sum = 0.0;
    for (const DensePathPrice& p : price_) sum += p.host_read_ms;
    return any_pageable_ ? kInf : req_.base_serial_ms + sum;
  }

  // The sessions one launch holds at the request's rows each, of those decoding together: a round of a session as wide
  // as a launch (a block drafter's verify) shares its sweep with none.
  int sessions_a_launch() const {
    return std::min(std::max(req_.decode_sessions, 1), std::max(1, FLYX_MAX_ROWS / std::max(req_.rows, 1)));
  }

  // A session's share of a round that reads every object in place, once for all of a launch's sessions.
  double shared_host_read_ms() const {
    const int sessions = sessions_a_launch();
    const int rows = int(std::min<int64_t>(int64_t(sessions) * int64_t(std::max(req_.rows, 1)),
                                           std::numeric_limits<int>::max()));
    double ms = req_.base_serial_ms;
    for (const DenseOffloadObject& o : req_.objects)
      ms += price_dense_paths(o, rows, speeds_, rates_).host_read_ms / double(sessions);
    return ms;
  }

  // The round as the ring runs it: the objects in their order among the round's other work, a streamed object and a
  // CPU object's rest each waiting for its copies, an object read in place holding the link; the ring's room; and what
  // the ring costs in launches, a flat loss without graphs or a launch for each further segment with them.
  double round_ms(const Paths& paths) {
    pieces_.clear();
    RingSlots slots;
    for (size_t i = 0; i < paths.size(); ++i) {
      const DenseOffloadObject& o = req_.objects[i];
      const DensePathPrice& p = price_[i];
      const double serial = serial_ms(i, paths[i]);
      if (o.serial_before_ms > 0.0) pieces_.push_back({o.serial_before_ms});
      if (paths[i] == DensePath::streamed)
        add_ring_layer(&pieces_, slots.take(o.bytes, o.lead_bytes), p.streamed_copy_ms(), serial, 0.0, false);
      else if (paths[i] == DensePath::cpu)
        add_ring_layer(&pieces_, slots.take(o.bytes - o.cpu.mlp_bytes, o.lead_bytes), p.rest_dma_ms, serial,
                       p.cpu_mlp_ms, false);
      else
        pieces_.push_back({.serial_ms = serial, .holds_link = true});
    }
    pieces_.push_back({after_last_ms_});
    const DenseRingRound ran = dense_ring_round(pieces_);
    const bool streams = holds(paths, DensePath::streamed);
    if (!streams && !holds(paths, DensePath::cpu)) return ran.ms;
    const double room = req_.arena_held ? 0.0 : streams ? req_.arena_cost_ms : req_.rest_ring_cost_ms;
    return ran.ms + room +
           (std::max(0.0, req_.graph_loss_ms) + double(ran.cuts) * std::max(0.0, req_.segment_launch_ms));
  }

  // The objects of `base` that may be streamed too, the densest serial saving per copy millisecond first; ties keep the
  // object order.  An object forced onto the CPU stays there: the user's choice is not traded for a stream.
  std::vector<size_t> by_saving(const Paths& base) const {
    std::vector<size_t> order;
    for (size_t i = 0; i < base.size(); ++i)
      if (base[i] != DensePath::streamed && std::isfinite(serial_ms(i, base[i])) &&
          !(req_.force_cpu && base[i] == DensePath::cpu))
        order.push_back(i);
    const auto saving = [&](size_t i) {
      return (serial_ms(i, base[i]) - price_[i].gpu_ms) / std::max(price_[i].streamed_copy_ms(), 1e-12);
    };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return saving(a) > saving(b); });
    return order;
  }

  bool same_cost(const Paths& base, size_t a, size_t b) const {
    const auto close = [](double x, double y) {
      return x == y || std::fabs(x - y) <= 1e-9 * std::max({1.0, std::fabs(x), std::fabs(y)});
    };
    const DensePathPrice &p = price_[a], &q = price_[b];
    return close(serial_ms(a, base[a]), serial_ms(b, base[b])) && close(p.gpu_ms, q.gpu_ms) &&
           close(p.dma_ms, q.dma_ms) && close(p.stage_ms, q.stage_ms) && close(p.rest_dma_ms, q.rest_dma_ms);
  }

  // `base` with the first k of `order` streamed.  Where the cut falls inside a group of equal objects, the group's
  // streamed ones are spread evenly through it in object order, so each copies beside an object that is not streamed
  // rather than beside another copy's object.
  Paths with_streamed(const Paths& base, const std::vector<size_t>& order, size_t k) const {
    Paths paths = base;
    size_t lo = k, hi = k;
    if (k > 0 && k < order.size()) {
      while (lo > 0 && same_cost(base, order[lo - 1], order[k - 1])) --lo;
      while (hi < order.size() && same_cost(base, order[hi], order[k - 1])) ++hi;
    }
    for (size_t j = 0; j < lo; ++j) paths[order[j]] = DensePath::streamed;
    const size_t group = hi - lo, streamed = k - lo;
    for (size_t j = 0; j < group; ++j)
      if ((j + 1) * streamed / group > j * streamed / group) paths[order[lo + j]] = DensePath::streamed;
    return paths;
  }

  // The cheapest of `base` and, where streaming is allowed, every prefix of its objects streamed (the ring's room and
  // the lost graphs are paid once, so a single stream can lose where many win), the shortest among equals.
  Candidate sweep(const Paths& base) {
    std::vector<size_t> order;
    if (req_.streaming_allowed) order = by_saving(base);
    const auto candidate = [&](size_t k) {
      Paths paths = with_streamed(base, order, k);
      const double ms = round_ms(paths);
      return Candidate{std::move(paths), ms, ms};
    };
    if (req_.force_streamed && req_.streaming_allowed) return candidate(order.size());
    Candidate best = candidate(0);
    // Sessions that decode together share one read of the weights in place; a round with a ring is each session's own.
    if (sessions_a_launch() > 1 && !any_pageable_ && !holds(base, DensePath::cpu))
      best.compare_ms = shared_host_read_ms();
    for (size_t k = 1; k <= order.size(); ++k) {
      Candidate next = candidate(k);
      if (next.compare_ms < best.compare_ms) best = std::move(next);
    }
    return best;
  }

  const DenseChoiceRequest& req_;
  const HardwareSpeeds& speeds_;
  const DenseRates rates_;
  std::vector<DensePathPrice> price_;  // by object
  bool any_pageable_ = false;
  double after_last_ms_ = 0.0;  // the round's other work past the last object
  std::vector<DenseRingPiece> pieces_;
};

}  // namespace

DenseChoice choose_dense_paths(const DenseChoiceRequest& req, const HardwareSpeeds& speeds) {
  return DenseChooser(req, speeds).choose();
}

uint64_t decode_ring_carried_bytes(const interfaces::ResourceObject& o, const WalkPlan& wp,
                                   const std::vector<DenseCpuFit>& fits) {
  const size_t id = size_t(o.id);
  if (o.kind != interfaces::ObjectKind::dense_weights || id >= wp.keep.size()) return 0;
  if (wp.keep[id] == Keep::streamed) return o.bytes;
  if (!cpu_computes(wp, id) || o.owner.kind != interfaces::OwnerKind::layer) return 0;
  for (const DenseCpuFit& f : fits)
    if (f.physical_layer == o.owner.index) return o.bytes - std::min(o.bytes, f.mlp_bytes);
  return 0;
}

std::unordered_map<int, RingSlots::Parts> decode_ring_parts(const interfaces::ResourceManifest& m, const WalkPlan& wp,
                                                            const std::vector<DenseCpuFit>& fits) {
  std::unordered_map<int, RingSlots::Parts> parts;
  RingSlots slots;
  for (const interfaces::ResourceObject& o : m.objects)
    if (const uint64_t b = decode_ring_carried_bytes(o, wp, fits)) parts.emplace(o.id, slots.take(b, o.lead_bytes));
  return parts;
}

uint64_t decode_ring_bytes(const interfaces::ResourceManifest& m, const WalkPlan& wp,
                           const std::vector<DenseCpuFit>& fits) {
  RingSlots slots;
  for (const interfaces::ResourceObject& o : m.objects)
    if (const uint64_t b = decode_ring_carried_bytes(o, wp, fits)) (void)slots.take(b, o.lead_bytes);
  return slots.bytes();
}

uint64_t decode_ring_held_bytes(const interfaces::ResourceManifest& m, const WalkPlan& wp, const WalkResult& r,
                                const std::vector<DenseCpuFit>& fits, uint64_t granule) {
  const uint64_t g = std::max<uint64_t>(granule, 1);
  const uint64_t held = r.held_peak_bytes;
  const uint64_t ring = (decode_ring_bytes(m, wp, fits) + g - 1) / g * g;
  if (ring == 0) return held;
  const uint64_t arena = r.carried_prefill_bytes == 0 ? r.stream_arena_bytes : 0;
  const uint64_t share = arena > g ? (arena - g) / g * g : 0;
  return held - std::min(held, share) + ring;
}

}  // namespace flyx::plan
