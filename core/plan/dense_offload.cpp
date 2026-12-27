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
  r.stage_bytes_per_ms =
      positive_or(speeds.stage_bytes_per_ms, positive_or(speeds.decode_copy_bytes_per_ms, def.stage_bytes_per_ms));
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

double dense_ring_round_ms(const std::vector<DenseRingPiece>& pieces) {
  const auto next_carried = [&](size_t from) {
    while (from < pieces.size() && !(pieces[from].copy_ms >= 0.0)) ++from;
    return from;
  };
  size_t carried = next_carried(0);
  double copy_left = carried < pieces.size() ? pieces[carried].copy_ms : 0.0;  // of the copy in flight
  double round = 0.0;
  for (size_t i = 0; i < pieces.size(); ++i) {
    if (i == carried) {
      // The piece waits for its copy, and the next carried piece's copy starts with it.
      round += copy_left;
      carried = next_carried(i + 1);
      copy_left = carried < pieces.size() ? pieces[carried].copy_ms : 0.0;
    }
    if (!pieces[i].holds_link) copy_left = std::max(0.0, copy_left - pieces[i].serial_ms);
    round += pieces[i].serial_ms;
  }
  return round;
}

DenseChoice choose_dense_paths(const DenseChoiceRequest& req, const HardwareSpeeds& speeds) {
  DenseChoice out;
  const size_t n = req.objects.size();
  out.path.assign(n, DensePath::host_read);
  const DenseRates rates = DenseRates::of(speeds);
  std::vector<DensePathPrice> price(n);
  std::vector<double> serial(n, kInf);  // the object's serial cost unstreamed: T_host_read(R) or an allowed T_cpu(R)
  std::vector<DensePath> serial_path(n, DensePath::host_read);
  std::vector<uint8_t> pageable(n, 0);
  bool any_pageable = false;
  double host_read_sum = 0.0, before_sum = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const DenseOffloadObject& o = req.objects[i];
    price[i] = price_dense_paths(o, req.rows, speeds, rates);
    pageable[i] = o.pageable ? 1 : 0;
    any_pageable = any_pageable || o.pageable;
    host_read_sum += price[i].host_read_ms;
    before_sum += std::max(0.0, o.serial_before_ms);
    serial[i] = price[i].host_read_ms;
    if (dense_cpu_allowed(o, speeds, req.allow_auto_cpu, req.force_cpu) &&
        (req.force_cpu || price[i].cpu_ms < serial[i])) {
      // A forced choice takes the CPU wherever it runs; an automatic one only where it prices lower.
      serial[i] = price[i].cpu_ms;
      serial_path[i] = DensePath::cpu;
    }
  }
  out.host_read_round_ms = any_pageable ? kInf : req.base_serial_ms + host_read_sum;
  if (any_pageable && !req.streaming_allowed) {
    out.round_ms = kInf;
    return out;
  }

  // A choice's round as the ring runs it: the objects in their order among the round's other work, a streamed object
  // and a CPU object's rest each waiting for its copy, an object read in place holding the link; the ring's room; and
  // either the flat ungraphed launch penalty (when graphs are disabled) or per-segment launch overhead under segmented
  // CUDA graphs (1 extra segment per streamed visit, 2 per CPU-MLP visit).
  const double graph_loss_ms = std::max(0.0, req.graph_loss_ms);
  const double segment_launch_ms = std::max(0.0, req.segment_launch_ms);
  const double after_last = std::max(0.0, req.base_serial_ms - before_sum);
  std::vector<DenseRingPiece> pieces;
  const auto round_of = [&](const std::vector<uint8_t>& streamed, const std::vector<DensePath>& base_path,
                            const std::vector<double>& base_serial) {
    pieces.clear();
    int streamed_visits = 0, cpu_visits = 0;
    for (size_t i = 0; i < n; ++i) {
      const int v = std::max(req.objects[i].visits, 1);
      if (req.objects[i].serial_before_ms > 0.0) pieces.push_back({req.objects[i].serial_before_ms});
      if (streamed[i]) {
        pieces.push_back({price[i].gpu_ms, price[i].streamed_copy_ms()});
        streamed_visits += v;
      } else if (base_path[i] == DensePath::cpu) {
        pieces.push_back({base_serial[i], price[i].rest_dma_ms});
        cpu_visits += v;
      } else {
        pieces.push_back({base_serial[i], -1.0, /*holds_link=*/true});
      }
    }
    pieces.push_back({after_last});
    const bool streams = streamed_visits > 0;
    const bool cpu = cpu_visits > 0;
    const double room = req.arena_held ? 0.0 : streams ? req.arena_cost_ms : cpu ? req.rest_ring_cost_ms : 0.0;
    const double extra_segments = double(streamed_visits) + 2.0 * double(cpu_visits);
    const double gl = (streams || cpu) ? (graph_loss_ms + extra_segments * segment_launch_ms) : 0.0;
    return dense_ring_round_ms(pieces) + room + gl;
  };
  // The sessions one launch holds at R rows each, of those decoding together: a round of a session as wide as a launch
  // (a block drafter's verify) shares its sweep with none.
  const int S = std::min(std::max(req.decode_sessions, 1), std::max(1, FLYX_MAX_ROWS / std::max(req.rows, 1)));
  // When S > 1 sessions share a pinned host_read sweep (batching S * R rows over one PCIe weight read), eager streamed
  // or CPU-offloaded decode disables batching and executes S rounds serially.  A pinned off-GPU candidate must
  // therefore beat the per-session amortized batched host_read baseline (when any object is pageable, host_read is
  // infeasible and streaming always runs).
  double batched_hr_total = kInf;
  if (!any_pageable && S > 1) {
    const int batch_rows =
        int(std::min<int64_t>(int64_t(S) * int64_t(std::max(req.rows, 1)), std::numeric_limits<int>::max()));
    double sum = req.base_serial_ms;
    for (size_t i = 0; i < n; ++i) {
      const DensePathPrice bp = price_dense_paths(req.objects[i], batch_rows, speeds, rates);
      sum += bp.host_read_ms / double(S);
    }
    batched_hr_total = sum;
  }

  struct SweepResult {
    std::vector<DensePath> path;
    double round_ms = kInf;
    double compare_ms = kInf;
  };
  const auto sweep_base = [&](const std::vector<DensePath>& base_path,
                              const std::vector<double>& base_serial) -> SweepResult {
    const bool base_has_cpu =
        std::any_of(base_path.begin(), base_path.end(), [](DensePath p) { return p == DensePath::cpu; });
    std::vector<uint8_t> streamed = pageable;
    double best = round_of(streamed, base_path, base_serial);
    double best_compare = (!any_pageable && !base_has_cpu && S > 1) ? batched_hr_total : best;

    if (req.streaming_allowed) {
      // A forced CPU object stays on the CPU: the user's choice is not traded for a stream.
      const auto movable = [&](size_t i) { return !(req.force_cpu && base_path[i] == DensePath::cpu); };
      // Densest serial saving per copy millisecond first; ties keep the object order.
      std::vector<size_t> order;
      for (size_t i = 0; i < n; ++i)
        if (!pageable[i] && std::isfinite(base_serial[i]) && movable(i)) order.push_back(i);
      const auto saving = [&](size_t i) {
        return (base_serial[i] - price[i].gpu_ms) / std::max(price[i].streamed_copy_ms(), 1e-12);
      };
      std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return saving(a) > saving(b); });
      const auto same_cost = [&](size_t a, size_t b) {
        const auto close = [](double x, double y) {
          return x == y || std::fabs(x - y) <= 1e-9 * std::max({1.0, std::fabs(x), std::fabs(y)});
        };
        return close(base_serial[a], base_serial[b]) && close(price[a].gpu_ms, price[b].gpu_ms) &&
               close(price[a].dma_ms, price[b].dma_ms) && close(price[a].stage_ms, price[b].stage_ms) &&
               close(price[a].rest_dma_ms, price[b].rest_dma_ms);
      };
      // The first k of that order streamed.  Where the cut falls inside a group of equal objects, the group's
      // streamed ones are spread evenly through it in object order, so each copies beside an object that is not
      // streamed rather than beside another copy's object.
      const auto first_k = [&](size_t k) {
        std::vector<uint8_t> s = pageable;
        size_t lo = k, hi = k;
        if (k > 0 && k < order.size()) {
          const size_t pivot = order[k - 1];
          lo = k - 1;
          while (lo > 0 && same_cost(order[lo - 1], pivot)) --lo;
          while (hi < order.size() && same_cost(order[hi], pivot)) ++hi;
        }
        for (size_t j = 0; j < lo; ++j) s[order[j]] = 1;
        const size_t M = hi - lo, K = k - lo;
        for (size_t j = 0; j < M; ++j)
          if (((j + 1) * K) / M > (j * K) / M) s[order[lo + j]] = 1;
        return s;
      };
      // Every prefix is a candidate (the ring's room and graph_loss_ms are paid once, so a single stream can lose
      // where many win): the cheapest is taken, the shortest among equals.
      size_t best_k = 0;
      for (size_t k = 1; k <= order.size(); ++k) {
        const double r = round_of(first_k(k), base_path, base_serial);
        if (r < best_compare) {
          best_compare = r;
          best = r;
          best_k = k;
        }
      }
      if (req.force_streamed) {
        best_k = order.size();
        best = round_of(first_k(best_k), base_path, base_serial);
        best_compare = best;
      }
      streamed = first_k(best_k);
    }
    SweepResult res;
    res.path.resize(n);
    for (size_t i = 0; i < n; ++i) res.path[i] = streamed[i] ? DensePath::streamed : base_path[i];
    res.round_ms = best;
    res.compare_ms = best_compare;
    return res;
  };

  SweepResult chosen = sweep_base(serial_path, serial);
  const bool any_cpu_base =
      std::any_of(serial_path.begin(), serial_path.end(), [](DensePath p) { return p == DensePath::cpu; });
  if (any_cpu_base && !req.force_cpu) {
    // Also evaluate a pure host_read (+ streamed) sweep with zero CPU layers: at k=0 (when pinned and not forced
    // streamed) this competes the graphed all-host_read baseline (0 graph_loss_ms, 0 ring room), and for k>=1 it
    // allows streaming overflow layers without an intermediate CPU layer poisoning the ring.
    std::vector<DensePath> hr_path(n, DensePath::host_read);
    std::vector<double> hr_serial(n, kInf);
    for (size_t i = 0; i < n; ++i) hr_serial[i] = price[i].host_read_ms;
    SweepResult hr_cand = sweep_base(hr_path, hr_serial);
    if (hr_cand.compare_ms <= chosen.compare_ms) chosen = std::move(hr_cand);
  }
  out.path = std::move(chosen.path);
  for (size_t i = 0; i < n; ++i) {
    out.any_streamed = out.any_streamed || out.path[i] == DensePath::streamed;
    out.any_cpu = out.any_cpu || out.path[i] == DensePath::cpu;
  }
  out.round_ms = chosen.round_ms;
  return out;
}

uint64_t decode_ring_carried_bytes(const interfaces::ResourceObject& o, const WalkPlan& wp,
                                   const std::vector<DenseCpuFit>& fits) {
  const size_t id = size_t(o.id);
  if (o.kind != interfaces::ObjectKind::dense_weights || id >= wp.keep.size()) return 0;
  if (wp.keep[id] == Keep::streamed) return o.bytes;
  if (wp.keep[id] != Keep::host_read || id >= wp.compute_target.size() ||
      wp.compute_target[id] != FLYX_RES_COMPUTE_CPU || o.owner.kind != interfaces::OwnerKind::layer)
    return 0;
  for (const DenseCpuFit& f : fits)
    if (f.physical_layer == o.owner.index) return o.bytes - std::min(o.bytes, f.mlp_bytes);
  return 0;
}

uint64_t decode_ring_bytes(const interfaces::ResourceManifest& m, const WalkPlan& wp,
                           const std::vector<DenseCpuFit>& fits) {
  uint64_t largest = 0;
  for (const interfaces::ResourceObject& o : m.objects) largest = std::max(largest, decode_ring_carried_bytes(o, wp, fits));
  return 2 * ((largest + 255) / 256 * 256);
}

uint64_t decode_ring_held_bytes(const interfaces::ResourceManifest& m, const WalkPlan& wp, const WalkResult& r,
                                const std::vector<DenseCpuFit>& fits, uint64_t granule) {
  const uint64_t g = std::max<uint64_t>(granule, 1);
  const uint64_t held = r.held_peak_bytes > 0 ? r.held_peak_bytes : r.arena_peak_bytes;
  const uint64_t ring = (decode_ring_bytes(m, wp, fits) + g - 1) / g * g;
  if (ring == 0) return held;
  const uint64_t arena = r.carried_prefill_bytes == 0 ? r.stream_arena_bytes : 0;
  const uint64_t share = arena > g ? (arena - g) / g * g : 0;
  return held - std::min(held, share) + ring;
}

}  // namespace flyx::plan
