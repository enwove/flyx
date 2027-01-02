// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "flyx/backend_types.h"

namespace flyx::cold_split {

// Both the planner and the backend must agree on which routed jobs can reach the CPU.
inline constexpr int kHybridMaxJobs = 8;  // distinct experts per layer visit
inline constexpr int kHybridMaxRows = FLYX_MAX_ROWS;
inline constexpr int kHybridPublishPairs = 256;  // routed pairs in one publish

inline bool can_publish(int rows, int top_k) {
  return rows > 0 && rows <= kHybridMaxRows && top_k > 0 && int64_t(rows) * top_k <= kHybridPublishPairs;
}

#ifdef __CUDACC__
#define FLYX_SPLIT_HD __host__ __device__
#else
#define FLYX_SPLIT_HD
#endif

// Shared by the planner and the router. Integer ns keep the choice independent of contraction
// and rounding modes. A distinct expert reads its weights once, but computes every routed row.
FLYX_SPLIT_HD inline uint64_t longer(uint64_t a, uint64_t b) { return a > b ? a : b; }

// Convert a duration at one rate to the same work at another. Split the product for large quotes.
FLYX_SPLIT_HD inline uint64_t scaled(uint64_t duration, uint32_t to, uint32_t from) {
  if (duration <= UINT32_MAX) return duration * to / from;
  return duration / from * to + (duration % from) * to / from;
}

FLYX_SPLIT_HD inline uint64_t cost(const flyx_cold_split& p, int rows, int hot, int hot_pairs, int cold,
                                   int cold_pairs, int take, int taken_pairs) {
  const uint64_t gpu_start = longer(uint64_t(hot) * p.resident_ns, uint64_t(hot_pairs) * p.gpu_route_ns);
  const uint64_t gpu_compute = uint64_t(cold_pairs - taken_pairs) * p.gpu_route_ns;
  uint64_t gpu_read = uint64_t(cold - take) * p.gpu_read_ns;
  if (!take) return gpu_start + longer(gpu_read, gpu_compute);
  const int inputs = taken_pairs < rows ? taken_pairs : rows;
  const uint64_t cpu_start = p.wake_ns + uint64_t(inputs) * p.row_transfer_ns;
  uint64_t cpu_read = uint64_t(take) * p.cpu_read_ns;
  // The earlier reader runs solo until the other starts. After either finishes, the
  // remaining reader recovers its solo rate, even when a wide batch keeps computing.
  const uint64_t start = longer(gpu_start, cpu_start);
  if (gpu_start + gpu_read > start && cpu_start + cpu_read > start && p.shared_gpu_ns && p.shared_cpu_ns) {
    const uint64_t g = scaled(gpu_start + gpu_read - start, p.shared_gpu_ns, p.gpu_read_ns);
    const uint64_t c = scaled(cpu_start + cpu_read - start, p.shared_cpu_ns, p.cpu_read_ns);
    const uint64_t overlap = g < c ? g : c;
    gpu_read += overlap - scaled(overlap, p.gpu_read_ns, p.shared_gpu_ns);
    cpu_read += overlap - scaled(overlap, p.cpu_read_ns, p.shared_cpu_ns);
  }
  const uint64_t gpu = gpu_start + longer(gpu_read, gpu_compute);
  const uint64_t cpu = cpu_start + longer(cpu_read, uint64_t(taken_pairs) * p.cpu_route_ns);
  return longer(gpu, cpu) + p.serial_ns;
}

// Prefixes are in ascending row count, breaking ties by route order. Keep the GPU on ties.
// Without a concurrent DDR sample there is no evidence for an interior split.
FLYX_SPLIT_HD inline int choose(const flyx_cold_split& p, int rows, int hot, int hot_pairs, int cold,
                                int cold_pairs, const int* job_rows, int limit) {
  int winner = 0, pairs = 0;
  uint64_t best = cost(p, rows, hot, hot_pairs, cold, cold_pairs, 0, 0);
  for (int k = 1; k <= limit; ++k) {
    pairs += job_rows[k - 1];
    if (k < cold && (!p.shared_gpu_ns || !p.shared_cpu_ns)) continue;
    const uint64_t t = cost(p, rows, hot, hot_pairs, cold, cold_pairs, k, pairs);
    if (t < best) {
      best = t;
      winner = k;
    }
  }
  return winner;
}

FLYX_SPLIT_HD inline bool cache_rates(const flyx_cold_split& p) {
  return p.gpu_read_ns && p.cpu_read_ns && p.cpu_route_ns && p.shared_cpu_ns && p.shared_gpu_ns;
}

// Compare the best split hidden by the fills with the fastest one by price.
// A CPU job may finish last and still beat another copy. Keep the final
// fill for the device's timed probe. A null histogram models distinct routes.
struct CacheChoice {
  int covered = 0;
  int priced = 0;
};

FLYX_SPLIT_HD inline CacheChoice choose_cache(flyx_cold_split p, int rows, int misses, int available_slots,
                                              const int* job_rows, int limit) {
  CacheChoice choice;
  if (!cache_rates(p) || rows <= 0) return choice;
  p.gpu_route_ns = 0;
  const uint32_t panel_route_ns = p.cpu_route_ns;
  int pairs = 0;
  uint64_t best = uint64_t(misses) * p.gpu_read_ns;
  for (int k = 1; k <= limit && k < misses; ++k) {
    pairs += job_rows ? job_rows[k - 1] : 1;
    // The one-row probe streams an entire expert through both CPU projections. Each job in a
    // distinct prefix does exactly that work, even when the round has many rows. Only a repeated
    // expert needs the additional arithmetic bound from the panel probe.
    p.cpu_route_ns = pairs == k ? 0 : panel_route_ns;
    const int inputs = pairs < rows ? pairs : rows;
    const uint64_t cpu = uint64_t(p.wake_ns) + p.serial_ns + uint64_t(inputs) * p.row_transfer_ns +
                         longer(uint64_t(k) * p.shared_cpu_ns, uint64_t(pairs) * p.cpu_route_ns);
    // Overflow reads start later. Only actual fills can hide the handoff.
    const int fills = misses - k < available_slots ? misses - k : available_slots;
    const bool covered = cpu <= uint64_t(fills) * p.gpu_read_ns;
    if (!covered && misses > available_slots) break;
    const uint64_t t = cost(p, rows, 0, 0, misses, pairs, k, pairs);
    if (t < best) {
      best = t;
      choice.priced = k;
      // CPU work grows and fills shrink, so the covered prefixes come first.
      if (covered) choice.covered = k;
    }
  }
  return choice;
}
#undef FLYX_SPLIT_HD

}  // namespace flyx::cold_split
