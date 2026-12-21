// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The machine a plan runs on, as plain values: memory nodes (each GPU's device memory, pinned and pageable host RAM, the
// disk), the shared buses copies contend on (a PCIe slot's direction, host DDR, disk I/O, a peer link), and the
// directed links a copy takes between two nodes (the buses it crosses, its own rate and its fixed per-copy overhead).
//
// One description for every machine: one GPU, several GPUs of one vendor (peer links between them), or GPUs of several
// vendors sharing one host's DDR (no direct link between an NVIDIA and an AMD device: such a copy crosses host pinned
// memory, both of its links on Host DDR).  The formulas in core/plan/formula/ (bandwidth.h, space.h, tree_formula.h)
// read only this; no search, no vendor API.
//
// Units: bytes, bytes per second (`*_bps`), milliseconds (`*_ms`).
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace flyx::plan::formula {

using NodeId = uint8_t;       // a memory node (at most kMaxNodes)
using CopySet = uint32_t;     // bit n set: node n holds a clean replica of an object
using BusGroupId = uint8_t;   // a shared bus (at most kMaxBuses)
using BusMask = uint32_t;     // bit b set: a link crosses bus b
using LinkId = uint16_t;      // a directed copy path

inline constexpr int kMaxNodes = 32;
inline constexpr int kMaxBuses = 32;
inline constexpr LinkId kNoLink = std::numeric_limits<LinkId>::max();

enum class NodeKind : uint8_t { kDevice, kHostPinned, kHostPageable, kDisk };

// What mapping, unmapping and first-touching one granule of a node's VMM pool costs (the OS and driver's: WDDM pays
// far more than a bare-metal driver).  0 everywhere: unmeasured, maps are free.
struct VmmGranuleCost {
  double map_ms_per_granule = 0.0;
  double unmap_ms_per_granule = 0.0;
  double access_ms_per_granule = 0.0;
  bool valid() const { return map_ms_per_granule > 0.0 || unmap_ms_per_granule > 0.0 || access_ms_per_granule > 0.0; }
};

struct MemoryNode {
  NodeId id = 0;
  NodeKind kind = NodeKind::kDevice;
  int device_id = -1;            // the backend's device ordinal for kDevice, -1 otherwise
  uint64_t capacity_bytes = 0;   // what the node holds in all
  uint64_t reserve_bytes = 0;    // kept back (desktop, driver, other processes): never planned
  uint64_t granule_bytes = 0;    // allocation granule (a device's VMM page), 0 = byte-granular
  bool supports_vmm = false;     // maps and unmaps granules into one address range
  bool host_accessible = false;  // the host CPU reads it in place
  bool unified_memory = false;   // device and host share this memory (an APU, a coherent link)
  VmmGranuleCost vmm;            // a granule's map / unmap / first touch (supports_vmm nodes)
};

struct BusGroup {
  BusGroupId id = 0;
  double bandwidth_bps = 0.0;  // what every copy on the bus shares; +inf = never the bottleneck
  std::string name;            // e.g. "PCIe_Slot0_H2D", "Host_DDR", "Disk_IO", "NVLink_0_1"
};

struct Link {
  LinkId id = 0;
  NodeId src = 0;
  NodeId dst = 0;
  BusMask bus_mask = 0;          // the buses one copy on this link crosses
  double bandwidth_bps = 0.0;    // the link's own ceiling (its copy engine or CPU copy rate), shared by the copies on
                                 // it; +inf = buses only, 0 = moves nothing
  double fixed_overhead_ms = 0.0;  // per copy: launch, submission, page-table work (no bytes move)
  // An in-place link: `dst`'s kernels read `src` where it lies (zero-copy mapped host memory), so nothing is copied, no
  // arena holds it and the read is part of the kernel's time.  find_link never returns one.
  bool in_place = false;
  // In-place reads of routed experts can instead be gathered by a side-stream copy into scratch: what that costs a
  // visit with any cold expert, and what it saves per cold expert gathered (0, 0: unmeasured, never chosen).
  double gather_overhead_ms = 0.0;
  double gather_save_per_object_ms = 0.0;
};

struct HardwareTopology {
  std::vector<MemoryNode> nodes;
  std::vector<BusGroup> buses;
  std::vector<Link> links;

  const MemoryNode* node(NodeId id) const {
    for (const MemoryNode& n : nodes)
      if (n.id == id) return &n;
    return nullptr;
  }
  const BusGroup* bus(BusGroupId id) const {
    for (const BusGroup& b : buses)
      if (b.id == id) return &b;
    return nullptr;
  }
  const Link* link(LinkId id) const {
    for (const Link& l : links)
      if (l.id == id) return &l;
    return nullptr;
  }
  // The direct copy link from `src` to `dst`, nullptr when there is none (a copy then crosses an intermediate node).
  const Link* find_link(NodeId src, NodeId dst) const {
    for (const Link& l : links)
      if (l.src == src && l.dst == dst && !l.in_place) return &l;
    return nullptr;
  }
  // The in-place link `dst`'s kernels read `src` over, nullptr when there is none or it moves nothing.
  const Link* find_in_place_link(NodeId src, NodeId dst) const {
    for (const Link& l : links)
      if (l.src == src && l.dst == dst && l.in_place && l.bandwidth_bps > 0.0) return &l;
    return nullptr;
  }
  // What a plan may place on the node: its capacity less its reserve (0 for an unknown node).
  uint64_t usable_bytes(NodeId id) const {
    const MemoryNode* n = node(id);
    if (!n) return 0;
    return n->capacity_bytes > n->reserve_bytes ? n->capacity_bytes - n->reserve_bytes : 0;
  }
  // The rate one copy alone gets on `id`: the least of its own ceiling and every bus it crosses (0 for no link).
  double uncontended_bps(LinkId id) const {
    const Link* l = link(id);
    if (!l || !(l->bandwidth_bps > 0.0)) return 0.0;
    double r = l->bandwidth_bps;
    for (const BusGroup& b : buses) {
      if (b.id < 32 && (l->bus_mask >> b.id) & 1u) r = b.bandwidth_bps < r ? b.bandwidth_bps : r;
    }
    return r > 0.0 ? r : 0.0;
  }
};

// ---- builders ----

inline double unbounded_if_zero(double bps) {
  return bps > 0.0 ? bps : std::numeric_limits<double>::infinity();
}

// The fixed ids make_single_gpu_topology gives its nodes, buses and links.
struct SingleGpuIds {
  static constexpr NodeId kDevice = 0;
  static constexpr NodeId kHostPinned = 1;
  static constexpr NodeId kHostPageable = 2;
  static constexpr NodeId kDisk = 3;
  static constexpr BusGroupId kPcieH2D = 0;  // PCIe slot 0, host to device (full duplex: each direction its own)
  static constexpr BusGroupId kPcieD2H = 1;
  static constexpr BusGroupId kHostDdr = 2;  // every copy that reads or writes host RAM
  static constexpr BusGroupId kDiskIo = 3;
  static constexpr LinkId kStage = 0;       // pageable -> pinned (CPU copy)
  static constexpr LinkId kH2D = 1;         // pinned -> device (DMA)
  static constexpr LinkId kD2H = 2;         // device -> pinned (DMA write-back)
  static constexpr LinkId kMappedRead = 3;  // pinned read in place by device kernels (Link::in_place)
  static constexpr LinkId kDiskRead = 4;    // file -> pageable
};

// The rates and capacities of one GPU's machine; a rate of 0 means unmeasured (that bus never limits, that link moves
// nothing).
struct SingleGpuParams {
  int device_id = 0;
  uint64_t device_bytes = 0, device_reserve_bytes = 0, device_granule_bytes = 2ull << 20;
  bool device_vmm = true;
  bool unified_memory = false;
  uint64_t pinned_bytes = 0, pageable_bytes = 0, disk_bytes = 0;
  double h2d_bps = 0.0, d2h_bps = 0.0, stage_bps = 0.0, mapped_read_bps = 0.0, disk_bps = 0.0;
  double pcie_h2d_bus_bps = 0.0;  // 0: max(h2d_bps, mapped_read_bps)
  double pcie_d2h_bus_bps = 0.0;  // 0: d2h_bps
  double host_ddr_bps = 0.0;      // 0: unbounded
  double h2d_overhead_ms = 0.0, d2h_overhead_ms = 0.0, stage_overhead_ms = 0.0, disk_overhead_ms = 0.0;
  double gather_overhead_ms = 0.0, gather_save_per_object_ms = 0.0;  // the mapped-read link's gather alternative
  VmmGranuleCost device_vmm_cost;
};

// The standard four nodes {Dev0, HostPinned, HostPageable, Disk} and the five links between them (SingleGpuIds).
inline HardwareTopology make_single_gpu_topology(const SingleGpuParams& p) {
  using I = SingleGpuIds;
  HardwareTopology t;
  t.nodes.push_back({I::kDevice, NodeKind::kDevice, p.device_id, p.device_bytes, p.device_reserve_bytes,
                     p.device_granule_bytes, p.device_vmm, false, p.unified_memory, p.device_vmm_cost});
  t.nodes.push_back({I::kHostPinned, NodeKind::kHostPinned, -1, p.pinned_bytes, 0, 0, false, true, false});
  t.nodes.push_back({I::kHostPageable, NodeKind::kHostPageable, -1, p.pageable_bytes, 0, 0, false, true, false});
  t.nodes.push_back({I::kDisk, NodeKind::kDisk, -1, p.disk_bytes, 0, 0, false, false, false});
  const double pcie_up = p.pcie_h2d_bus_bps > 0.0 ? p.pcie_h2d_bus_bps
                                                  : unbounded_if_zero(std::max(p.h2d_bps, p.mapped_read_bps));
  const double pcie_down = p.pcie_d2h_bus_bps > 0.0 ? p.pcie_d2h_bus_bps : unbounded_if_zero(p.d2h_bps);
  t.buses.push_back({I::kPcieH2D, pcie_up, "PCIe_Slot0_H2D"});
  t.buses.push_back({I::kPcieD2H, pcie_down, "PCIe_Slot0_D2H"});
  t.buses.push_back({I::kHostDdr, unbounded_if_zero(p.host_ddr_bps), "Host_DDR"});
  t.buses.push_back({I::kDiskIo, unbounded_if_zero(p.disk_bps), "Disk_IO"});
  const BusMask ddr = 1u << I::kHostDdr;
  t.links.push_back({I::kStage, I::kHostPageable, I::kHostPinned, ddr, p.stage_bps, p.stage_overhead_ms});
  t.links.push_back({I::kH2D, I::kHostPinned, I::kDevice, ddr | (1u << I::kPcieH2D), p.h2d_bps, p.h2d_overhead_ms});
  t.links.push_back({I::kD2H, I::kDevice, I::kHostPinned, ddr | (1u << I::kPcieD2H), p.d2h_bps, p.d2h_overhead_ms});
  t.links.push_back({I::kMappedRead, I::kHostPinned, I::kDevice, ddr | (1u << I::kPcieH2D), p.mapped_read_bps, 0.0,
                     true, p.gather_overhead_ms, p.gather_save_per_object_ms});
  t.links.push_back(
      {I::kDiskRead, I::kDisk, I::kHostPageable, ddr | (1u << I::kDiskIo), p.disk_bps, p.disk_overhead_ms});
  return t;
}

// One device of a multi-GPU machine.  Devices with the same peer_group (>= 0) have direct peer links between every
// pair (one shared peer bus per group, peer_bps); devices of different groups (another vendor, no peer fabric) have
// none, so a copy between them crosses host pinned memory.
struct DeviceParams {
  int device_id = 0;
  uint64_t capacity_bytes = 0, reserve_bytes = 0, granule_bytes = 2ull << 20;
  bool supports_vmm = true;
  bool unified_memory = false;
  double h2d_bps = 0.0, d2h_bps = 0.0;
  double pcie_bps = 0.0;  // the slot's per-direction bus, 0: max(h2d_bps, d2h_bps)
  double h2d_overhead_ms = 0.0, d2h_overhead_ms = 0.0;
  int peer_group = -1;
  double peer_bps = 0.0;
  double mapped_read_bps = 0.0;  // its kernels' in-place read of host pinned memory (0: no such link)
  VmmGranuleCost vmm;
};

struct HostParams {
  uint64_t pinned_bytes = 0, pageable_bytes = 0, disk_bytes = 0;
  double host_ddr_bps = 0.0, stage_bps = 0.0, disk_bps = 0.0;
  double stage_overhead_ms = 0.0, disk_overhead_ms = 0.0;
};

// Nodes: the devices (ids 0..n-1, in order), then HostPinned (n), HostPageable (n+1), Disk (n+2).  Buses: each
// device's PCIe slot H2D (2i) and D2H (2i+1), then Host_DDR, Disk_IO, then one peer bus per peer group.  Links: for
// each device HostPinned->Dev (id 2i) and Dev->HostPinned (2i+1), then stage (pageable -> pinned), disk read (disk ->
// pageable), then peer links in (src, dst) order, then each device's in-place read of pinned memory (mapped_read_bps >
// 0, on its slot's H2D bus and host DDR).  Refuses (returns an empty topology) more than kMaxNodes nodes or
// kMaxBuses buses.
inline HardwareTopology make_hetero_multi_gpu_topology(const std::vector<DeviceParams>& devices,
                                                       const HostParams& host) {
  HardwareTopology t;
  const size_t n = devices.size();
  std::vector<int> groups;
  for (const DeviceParams& d : devices) {
    if (d.peer_group < 0) continue;
    bool seen = false;
    for (int g : groups) seen = seen || g == d.peer_group;
    if (!seen) groups.push_back(d.peer_group);
  }
  if (n + 3 > size_t(kMaxNodes) || 2 * n + 2 + groups.size() > size_t(kMaxBuses)) return t;
  for (size_t i = 0; i < n; ++i) {
    const DeviceParams& d = devices[i];
    t.nodes.push_back({NodeId(i), NodeKind::kDevice, d.device_id, d.capacity_bytes, d.reserve_bytes, d.granule_bytes,
                       d.supports_vmm, false, d.unified_memory, d.vmm});
  }
  const NodeId pinned = NodeId(n), pageable = NodeId(n + 1), disk = NodeId(n + 2);
  t.nodes.push_back({pinned, NodeKind::kHostPinned, -1, host.pinned_bytes, 0, 0, false, true, false});
  t.nodes.push_back({pageable, NodeKind::kHostPageable, -1, host.pageable_bytes, 0, 0, false, true, false});
  t.nodes.push_back({disk, NodeKind::kDisk, -1, host.disk_bytes, 0, 0, false, false, false});
  for (size_t i = 0; i < n; ++i) {
    const DeviceParams& d = devices[i];
    const double slot = d.pcie_bps > 0.0 ? d.pcie_bps : unbounded_if_zero(std::max(d.h2d_bps, d.d2h_bps));
    t.buses.push_back({BusGroupId(2 * i), slot, "PCIe_Slot" + std::to_string(i) + "_H2D"});
    t.buses.push_back({BusGroupId(2 * i + 1), slot, "PCIe_Slot" + std::to_string(i) + "_D2H"});
  }
  const BusGroupId ddr = BusGroupId(2 * n), dio = BusGroupId(2 * n + 1);
  t.buses.push_back({ddr, unbounded_if_zero(host.host_ddr_bps), "Host_DDR"});
  t.buses.push_back({dio, unbounded_if_zero(host.disk_bps), "Disk_IO"});
  for (size_t g = 0; g < groups.size(); ++g) {
    double bps = 0.0;
    for (const DeviceParams& d : devices)
      if (d.peer_group == groups[g]) bps = std::max(bps, d.peer_bps);
    t.buses.push_back({BusGroupId(2 * n + 2 + g), unbounded_if_zero(bps), "Peer_" + std::to_string(groups[g])});
  }
  for (size_t i = 0; i < n; ++i) {
    const DeviceParams& d = devices[i];
    t.links.push_back({LinkId(2 * i), pinned, NodeId(i), (1u << ddr) | (1u << (2 * i)), d.h2d_bps, d.h2d_overhead_ms});
    t.links.push_back(
        {LinkId(2 * i + 1), NodeId(i), pinned, (1u << ddr) | (1u << (2 * i + 1)), d.d2h_bps, d.d2h_overhead_ms});
  }
  LinkId next = LinkId(2 * n);
  t.links.push_back({next++, pageable, pinned, 1u << ddr, host.stage_bps, host.stage_overhead_ms});
  t.links.push_back({next++, disk, pageable, (1u << ddr) | (1u << dio), host.disk_bps, host.disk_overhead_ms});
  for (size_t a = 0; a < n; ++a) {
    for (size_t b = 0; b < n; ++b) {
      if (a == b || devices[a].peer_group < 0 || devices[a].peer_group != devices[b].peer_group) continue;
      size_t g = 0;
      while (groups[g] != devices[a].peer_group) ++g;
      const double bps = std::min(unbounded_if_zero(devices[a].peer_bps), unbounded_if_zero(devices[b].peer_bps));
      t.links.push_back({next++, NodeId(a), NodeId(b), 1u << (2 * n + 2 + g), bps, 0.0});
    }
  }
  // In-place reads last, so the copy links keep their ids.
  for (size_t i = 0; i < n; ++i) {
    const DeviceParams& d = devices[i];
    if (!(d.mapped_read_bps > 0.0)) continue;
    t.links.push_back({next++, pinned, NodeId(i), (1u << ddr) | (1u << (2 * i)), d.mapped_read_bps, 0.0, true});
  }
  return t;
}

}  // namespace flyx::plan::formula
