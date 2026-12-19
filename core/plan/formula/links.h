// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#pragma once
#include <array>
#include <span>
#include <string>
#include <vector>
#include <cstdint>
#include <cmath>
namespace flyx::plan::formula {
using NodeId = int;
using BusGroupId = int;
using LinkId = int;
struct SingleGpuIds {
  enum { kDevice, kHostPinned, kHostPageable, kDisk };
  enum { kPcieH2D, kPcieD2H, kHostDdr, kDiskBus };
  enum { kH2D, kD2H, kMappedRead, kStage, kDiskRead };
};
struct HostParams {
  uint64_t pinned_bytes = 0, pageable_bytes = 0, disk_bytes = 0;
  double host_ddr_bps = INFINITY, stage_bps = 0, disk_bps = 0;
};
struct DeviceParams {
  int device_id = 0, peer_group = -1;
  uint64_t capacity_bytes = 0, reserve_bytes = 0;
  double h2d_bps = 0, d2h_bps = 0, mapped_read_bps = 0, peer_bps = 0, h2d_overhead_ms = 0, d2h_overhead_ms = 0;
};
struct SingleGpuParams : HostParams, DeviceParams {
  uint64_t device_bytes = 0, device_reserve_bytes = 0;
};
struct Bus {
  std::string name;
  double bps;
};
struct Link {
  int id, src, dst;
  uint64_t bus_mask;
  double bps, overhead_ms;
};
struct HardwareTopology {
  std::vector<uint64_t> nodes;
  std::vector<Bus> buses;
  std::vector<Link> links;
  uint64_t usable_bytes(int id) const;
  const Link* find_link(int src, int dst) const;
  const Bus* bus(int id) const;
  double uncontended_bps(int id) const;
};
HardwareTopology make_single_gpu_topology(const SingleGpuParams&);
HardwareTopology make_hetero_multi_gpu_topology(const std::vector<DeviceParams>&, const HostParams&);
struct Flow {
  int link;
  double demand;
};
std::vector<double> allocate_bandwidth(const HardwareTopology&, const std::vector<Flow>&);
struct NodeUsage {
  int node;
  uint64_t peak_bytes;
  int64_t headroom_bytes = 0;
};
struct SpaceCheckResult {
  bool fits = true;
  int first_deficit_node = -1;
  uint64_t deficit_bytes = 0;
  std::vector<NodeUsage> nodes;
};
SpaceCheckResult check_node_budgets(const HardwareTopology&, const std::vector<NodeUsage>&);
struct TrimCandidate {
  uint64_t released, temporary;
  bool streamed;
  int first, last;
};
struct TrimBoundResult {
  bool feasible;
  int min_k;
  uint64_t min_peak_bytes;
};
std::vector<uint64_t> trim_lower_bound_curve(uint64_t fixed, uint64_t granule, uint64_t pool,
                                             std::vector<uint64_t> live, const std::vector<TrimCandidate>&);
TrimBoundResult trim_lower_bound_k(uint64_t limit, uint64_t fixed, uint64_t granule, uint64_t pool,
                                   const std::vector<uint64_t>& live, const std::vector<TrimCandidate>&);
struct TimelineStep {
  double compute_ms = 0, offer_ready_ms = 0;
  uint64_t pull_bytes = 0, stage_bytes = 0, disk_bytes = 0, writeback_bytes = 0, release_bytes = 0;
};
struct TimelineConfig {
  int prefetch_depth = 1, stage_lead = 0;
  bool merge_initial_pulls = false;
  uint64_t staging_ring_bytes = 0;
};
enum class Channel { kH2D, kD2H, kMapped, kStage, kDisk };
struct TimelineResult {
  bool finishes = true;
  double total_ms = 0, compute_ms = 0, lower_bound_ms = 0, exposed_stall_ms = 0, exposed_return_ms = 0,
         return_backlog_bytes = 0;
  std::array<double, 5> channel_busy_ms{};
  std::vector<double> step_start_ms, step_end_ms, step_stall_ms;
};
TimelineResult evaluate_timeline(const HardwareTopology&, const std::vector<TimelineStep>&, const TimelineConfig&);
double return_backlog_bytes(const std::vector<double>& released, const std::vector<double>& spare);
double compute_ms(double work, double rate, double attention, double attention_rate, double bytes, double bw,
                  double launch);
double transfer_ms(double pull, double link, double stage, double copy);
double execution_ms(double compute, double io, double overlap);
uint64_t displaced_bytes(uint64_t before, uint64_t after, uint64_t capacity);
double gain_ms(std::span<const int> pulls, int depth, std::span<const double> waits, double pull, int passes,
               double migration);
int cover(const double* prefix, int n, double target);
}  // namespace flyx::plan::formula
