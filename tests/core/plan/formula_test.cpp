// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// core/plan/formula: the machine's topology, the bandwidth copies sharing links and buses get, the space a plan holds
// on each node (and the short-prompt trim lower bound), and the canonical tree timeline evaluator (pure CPU, no
// planner).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "core/plan/formula/bandwidth.h"
#include "core/plan/formula/space.h"
#include "core/plan/formula/topology.h"
#include "core/plan/formula/tree_formula.h"
#include "core/plan/planner/tree_index.h"
#include "core/plan/types.h"
#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::plan;
using namespace flyx::plan::formula;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr double kInf = std::numeric_limits<double>::infinity();

bool near(double a, double b, double tol = 1e-9) {
  if (std::isinf(a) || std::isinf(b)) return a == b;
  return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b));
}

// A GPU whose copies move 1 byte per ms (1000 B/s) unless told otherwise: byte counts read as milliseconds.
SingleGpuParams ms_gpu() {
  SingleGpuParams p;
  p.device_bytes = 16ull << 30;
  p.h2d_bps = p.d2h_bps = p.stage_bps = p.disk_bps = 1000.0;
  return p;
}

void test_topology() {
  using I = SingleGpuIds;
  SingleGpuParams p = ms_gpu();
  p.device_reserve_bytes = 1ull << 30;
  const HardwareTopology t = make_single_gpu_topology(p);
  check(t.nodes.size() == 4 && t.buses.size() == 4 && t.links.size() == 5, "single GPU: 4 nodes, 4 buses, 5 links");
  check(t.usable_bytes(I::kDevice) == (15ull << 30), "usable device bytes are capacity less reserve");
  check(t.usable_bytes(200) == 0, "an unknown node has no usable bytes");
  const Link* h2d = t.find_link(I::kHostPinned, I::kDevice);
  check(h2d && h2d->id == I::kH2D, "pinned -> device is the H2D link");
  check(h2d && (h2d->bus_mask & (1u << I::kHostDdr)) && (h2d->bus_mask & (1u << I::kPcieH2D)),
        "H2D crosses Host DDR and the slot's H2D bus");
  check(t.find_link(I::kDevice, I::kDisk) == nullptr, "no direct device -> disk link");
  check(near(t.uncontended_bps(I::kH2D), 1000.0), "H2D alone gets its own rate");
  check(t.uncontended_bps(I::kMappedRead) == 0.0, "an unmeasured mapped read moves nothing");

  // An NVIDIA pair (one peer group) and an AMD card: no NV <-> AMD link; all three share Host DDR.
  DeviceParams nv0, nv1, amd;
  nv0.device_id = 0, nv1.device_id = 1, amd.device_id = 0;
  nv0.capacity_bytes = nv1.capacity_bytes = 16ull << 30;
  amd.capacity_bytes = 24ull << 30;
  nv0.h2d_bps = nv1.h2d_bps = amd.h2d_bps = 25e9;
  nv0.d2h_bps = nv1.d2h_bps = amd.d2h_bps = 25e9;
  nv0.peer_group = nv1.peer_group = 0;
  nv0.peer_bps = nv1.peer_bps = 50e9;
  HostParams host;
  host.host_ddr_bps = 40e9;
  host.pinned_bytes = 64ull << 30;
  const HardwareTopology m = make_hetero_multi_gpu_topology({nv0, nv1, amd}, host);
  check(m.nodes.size() == 6, "three devices and three host nodes");
  check(m.find_link(0, 1) != nullptr && m.find_link(1, 0) != nullptr, "the NVIDIA pair has peer links");
  check(m.find_link(0, 2) == nullptr && m.find_link(2, 0) == nullptr, "no direct NVIDIA <-> AMD link");
  const NodeId pinned = 3;
  const Link* to_amd = m.find_link(pinned, 2);
  const Link* to_nv = m.find_link(pinned, 0);
  check(to_amd && to_nv && (to_amd->bus_mask & to_nv->bus_mask) != 0, "NVIDIA and AMD copies share a bus (Host DDR)");
  check(m.bus(BusGroupId(2 * 3)) && m.bus(BusGroupId(2 * 3))->name == "Host_DDR", "the shared bus is Host_DDR");

  std::vector<DeviceParams> many(31);
  check(make_hetero_multi_gpu_topology(many, host).nodes.empty(), "too many nodes: refused (empty topology)");
}

void test_bandwidth() {
  using I = SingleGpuIds;
  SingleGpuParams p = ms_gpu();
  p.host_ddr_bps = 1500.0;
  const HardwareTopology t = make_single_gpu_topology(p);
  check(allocate_bandwidth(t, {}).empty(), "no transfers: no rates");
  std::vector<double> r = allocate_bandwidth(t, {{I::kH2D, 0.0}});
  check(r.size() == 1 && near(r[0], 1000.0), "one copy alone: its link's rate");
  r = allocate_bandwidth(t, {{I::kStage, 0.0}, {I::kH2D, 0.0}});
  check(near(r[0], 750.0) && near(r[1], 750.0), "stage and H2D split Host DDR evenly");
  r = allocate_bandwidth(t, {{I::kStage, 200.0}, {I::kH2D, 0.0}});
  check(near(r[0], 200.0) && near(r[1], 1000.0), "a copy wanting little frees DDR for the other (its own cap)");
  r = allocate_bandwidth(t, {{I::kH2D, 0.0}, {I::kH2D, 0.0}});
  check(near(r[0], 500.0) && near(r[1], 500.0), "two copies on one link share its rate");
  r = allocate_bandwidth(t, {{I::kStage, 0.0}, {I::kH2D, 0.0}, {I::kD2H, 0.0}});
  check(near(r[0], 500.0) && near(r[1], 500.0) && near(r[2], 500.0), "three copies on DDR: a third each");
  r = allocate_bandwidth(t, {{LinkId(77), 0.0}, {I::kMappedRead, 0.0}, {I::kH2D, 0.0}});
  check(r[0] == 0.0 && r[1] == 0.0 && near(r[2], 1000.0), "unknown and rate-0 links get 0, the rest unaffected");
  const std::vector<double> again = allocate_bandwidth(t, {{I::kStage, 0.0}, {I::kH2D, 0.0}, {I::kD2H, 0.0}});
  check(again == allocate_bandwidth(t, {{I::kStage, 0.0}, {I::kH2D, 0.0}, {I::kD2H, 0.0}}), "deterministic");

  SingleGpuParams open;  // nothing measured: every bus unbounded
  open.h2d_bps = kInf;
  const HardwareTopology u = make_single_gpu_topology(open);
  r = allocate_bandwidth(u, {{I::kH2D, 0.0}, {I::kH2D, 300.0}});
  check(std::isinf(r[0]) && near(r[1], 300.0), "nothing limits a copy: +inf; a demand still caps its own");

  // NVIDIA (10 GB/s slot) and AMD (25 GB/s) sharing 30 GB/s of Host DDR: max-min gives NV 10 and AMD 20.
  DeviceParams nv, amd;
  nv.h2d_bps = nv.d2h_bps = 10e9;
  amd.h2d_bps = amd.d2h_bps = 25e9;
  nv.peer_group = 0;
  amd.peer_group = 1;
  HostParams host;
  host.host_ddr_bps = 30e9;
  const HardwareTopology m = make_hetero_multi_gpu_topology({nv, amd}, host);
  const NodeId pinned = 2;
  const LinkId to_nv = m.find_link(pinned, 0)->id, to_amd = m.find_link(pinned, 1)->id;
  r = allocate_bandwidth(m, {{to_nv, 0.0}, {to_amd, 0.0}});
  check(near(r[0], 10e9) && near(r[1], 20e9), "NV + AMD on shared DDR: water-filling gives 10 and 20 GB/s");
  const LinkId from_amd = m.find_link(1, pinned)->id;
  r = allocate_bandwidth(m, {{to_nv, 0.0}, {to_amd, 0.0}, {from_amd, 0.0}});
  check(near(r[0], 10e9) && near(r[1], 10e9) && near(r[2], 10e9), "AMD's write-back takes its share of DDR");
  double sum = 0.0;
  for (double x : r) sum += x;
  check(sum <= 30e9 * (1 + 1e-12), "no bus is oversubscribed");
}

void test_space() {
  SingleGpuParams p = ms_gpu();
  p.device_bytes = 16ull << 30;
  p.device_reserve_bytes = 1ull << 30;
  p.pinned_bytes = 8ull << 30;
  const HardwareTopology t = make_single_gpu_topology(p);
  using I = SingleGpuIds;
  SpaceCheckResult s = check_node_budgets(t, {{I::kDevice, 10ull << 30}, {I::kHostPinned, 4ull << 30},
                                              {I::kDevice, 4ull << 30}});
  check(s.fits && s.first_deficit_node == -1, "14 GiB on 15 usable and 4 on 8 pinned fit");
  check(s.nodes.size() == 2 && s.nodes[0].peak_bytes == (14ull << 30), "usages of one node add up");
  check(s.nodes[0].headroom_bytes == int64_t(1ull << 30), "the device's headroom is 1 GiB");
  s = check_node_budgets(t, {{I::kHostPinned, 9ull << 30}, {I::kDevice, 16ull << 30}});
  check(!s.fits && s.first_deficit_node == I::kHostPinned && s.deficit_bytes == (1ull << 30),
        "the first node over (pinned, 1 GiB short) is named");
  check(s.nodes[1].headroom_bytes == -int64_t(1ull << 30), "the device is 1 GiB short too");
  s = check_node_budgets(t, {{NodeId(9), 1}});
  check(!s.fits && s.first_deficit_node == 9, "a node the topology lacks has no room");

  // SOLVER_EXPLICIT section 6: O = 0, G = 2 MiB, P + A = 13404 MiB, 62 host-read weights of 1 MiB each.  k = 61
  // leaves 13343 MiB -> 6672 granules = 13,992,198,144 bytes, above the budget; k = 62 leaves 13342 -> 6671 granules =
  // 13,990,100,992, within.  The first k that fits is 62.
  const uint64_t budget = 13991943168ull, G = 2 * kMiB;
  const uint64_t arena = 1000 * kMiB, pool = 13404 * kMiB - arena;
  std::vector<TrimCandidate> order(62);
  for (TrimCandidate& c : order) c = {kMiB, kMiB, false, 0, 0};
  const std::vector<uint64_t> live = {arena / 2, arena, arena / 3};
  const std::vector<uint64_t> curve = trim_lower_bound_curve(0, G, pool, live, order);
  check(curve.size() == 63, "one bound per k in [0, 62]");
  check(curve[61] == 13992198144ull && curve[62] == 13990100992ull, "H_min(61) = 6672 G, H_min(62) = 6671 G");
  TrimBoundResult b = trim_lower_bound_k(budget, 0, G, pool, live, order);
  check(b.feasible && b.min_k == 62 && b.min_peak_bytes == 13990100992ull, "section 6: min_k = 62, not 61");
  b = trim_lower_bound_k(budget, 0, G, pool, live, std::vector<TrimCandidate>(order.begin(), order.begin() + 61));
  check(!b.feasible && b.min_k == -1 && b.min_peak_bytes == 13992198144ull, "61 weights are not enough");
  b = trim_lower_bound_k(curve[0], 0, G, pool, live, order);
  check(b.feasible && b.min_k == 0, "a budget the untrimmed layout meets needs no trim");
  b = trim_lower_bound_k(0, 0, G, pool, live, order);
  check(b.feasible && b.min_k == 0, "budget 0: no limit");

  // A streamed weight joins the arena over its steps: moving it out of a 100-byte pool into step 1 (already the
  // arena's peak) saves nothing; into step 0 it helps until step 0 becomes the peak.
  const std::vector<uint64_t> l2 = {50, 80};
  std::vector<TrimCandidate> s1 = {{40, 40, true, 1, 1}};
  check(trim_lower_bound_curve(10, 0, 100, l2, s1) == std::vector<uint64_t>({190, 190}), "streamed into the peak");
  std::vector<TrimCandidate> s0 = {{20, 20, true, 0, 0}, {20, 20, true, 0, 0}};
  check(trim_lower_bound_curve(10, 0, 100, l2, s0) == std::vector<uint64_t>({190, 170, 160}),
        "streamed into a quiet step until it peaks");
  std::vector<TrimCandidate> clipped = {{20, 20, true, -5, 99}};
  check(trim_lower_bound_curve(0, 0, 100, l2, clipped) == std::vector<uint64_t>({180, 180}),
        "intervals clip to the steps");
  check(trim_lower_bound_k(175, 10, 0, 100, l2, s0).min_k == 1, "the first k under the budget");
}

HardwareProbe ms_probe(const SingleGpuParams& p) {
  HardwareProbe hw;
  hw.topo = make_single_gpu_topology(p);
  ComputeDevice gpu;
  gpu.name = "GPU";
  gpu.home_node = SingleGpuIds::kDevice;
  gpu.local_nodes = CopySet(1u) << SingleGpuIds::kDevice;
  gpu.mem_bw_bps = 1e18;
  gpu.set_flat(1.0, 0.0);  // 1 flop/ms, 0 launch: flops.fixed reads directly as compute_ms
  hw.devices.push_back(std::move(gpu));
  return hw;
}

TreeIndex leaf_chain(const std::vector<std::pair<double, uint64_t>>& specs) {
  TreeIndex::Builder b;
  std::vector<int> ids;
  for (size_t i = 0; i < specs.size(); ++i) {
    LeafSpec l;
    l.name = "s" + std::to_string(i);
    l.weight_bytes = specs[i].second;
    l.flops.fixed = specs[i].first;
    ids.push_back(b.leaf(l));
  }
  return b.finish(b.sequence(ids));
}

void test_time() {
  using I = SingleGpuIds;
  const CopySet kDev = CopySet(1u) << I::kDevice;
  const CopySet kPin = CopySet(1u) << I::kHostPinned;
  const CopySet kPage = CopySet(1u) << I::kHostPageable;
  const CopySet kDisk = CopySet(1u) << I::kDisk;

  const HardwareProbe hw = ms_probe(ms_gpu());
  Formula f;
  f.unmap_ms_per_object = 0.0;
  RequestShape req;
  req.rows = 1;
  req.next_expected_rows = 0;

  // SOLVER_EXPLICIT section 3 via evaluate_tree: c = [20, 5, 5], pulls = [0 (resident), 15, 15].
  // d = 0: every pull exposed (20 + 15 + 5 + 15 + 5 = 60 ms).
  // d = 1: pull 1 hides under step 0, pull 2 stalls step 2 by 10 ms -> 40 ms.
  // d = 2: pull 1 (0..15) and pull 2 (15..30) run ahead -> step 2 stalls 5 ms -> 35 ms.
  {
    const TreeIndex idx = leaf_chain({{20.0, 0}, {5.0, 15}, {5.0, 15}});
    RealProbe real;
    real.copy_sets = {kPin, kPin};
    const LiveTables live = build_live_tables(idx.tree(), hw.topo, real.copy_sets, I::kDevice, {});
    ResidencyDecision d;
    d.device = 0;
    d.leaf_place = {uint8_t(LeafPlace::kResident), uint8_t(LeafPlace::kStreamed), uint8_t(LeafPlace::kStreamed)};

    TreeEval r = evaluate_tree(idx.tree(), live, {1, 1, 0, 0}, d, hw, real, f, req);
    check(r.finishes && near(r.total_ms, 60.0), "d = 0: every pull exposed (60 ms)");
    r = evaluate_tree(idx.tree(), live, {1, 1, 1, 0}, d, hw, real, f, req);
    check(r.finishes && near(r.total_ms, 40.0), "section 3, d = 1: 40 ms");
    check(near(r.exposed_stall_ms, 10.0) && near(r.compute_ms, 30.0), "d = 1: 10 ms stalled before step 2");
    r = evaluate_tree(idx.tree(), live, {1, 1, 2, 0}, d, hw, real, f, req);
    check(r.finishes && near(r.total_ms, 35.0), "section 3, d = 2: 35 ms");
    check(r.lower_bound_ms <= r.total_ms && near(r.lower_bound_ms, 30.0), "the bound: 30 ms of compute");
  }

  // Staging ring backpressure: three 10-byte pageable leaves (1 ms compute each), d = 2.
  // a = 0 (1 ring slot): each stage waits for the prior pull -> 61 ms.
  // a = 1 (2 ring slots): stage overlaps prior pull -> 41 ms.
  {
    const TreeIndex idx = leaf_chain({{1.0, 10}, {1.0, 10}, {1.0, 10}});
    RealProbe real;
    real.copy_sets.assign(3, kPage);
    const LiveTables live = build_live_tables(idx.tree(), hw.topo, real.copy_sets, I::kDevice, {});
    ResidencyDecision d;
    d.device = 0;
    d.leaf_place.assign(3, uint8_t(LeafPlace::kStreamed));

    const TreeEval one = evaluate_tree(idx.tree(), live, {1, 1, 2, 0}, d, hw, real, f, req);
    const TreeEval two = evaluate_tree(idx.tree(), live, {1, 1, 2, 1}, d, hw, real, f, req);
    check(one.finishes && near(one.total_ms, 61.0), "a ring of one stage: 61 ms");
    check(two.finishes && near(two.total_ms, 41.0), "a ring of two stages keeps up: 41 ms");
    check(one.staging_ring_bytes == 10 && two.staging_ring_bytes == 20, "staging ring holds a + 1 slots");

    // Stage and pull sharing a tight Host DDR (1000 B/s total -> 500 B/s each when concurrent).
    SingleGpuParams slow = ms_gpu();
    slow.host_ddr_bps = 1000.0;
    const HardwareProbe shw = ms_probe(slow);
    const TreeIndex idx2 = leaf_chain({{0.0, 10}, {0.0, 10}});
    RealProbe r2;
    r2.copy_sets.assign(2, kPage);
    const LiveTables l2 = build_live_tables(idx2.tree(), shw.topo, r2.copy_sets, I::kDevice, {});
    ResidencyDecision d2;
    d2.device = 0;
    d2.leaf_place.assign(2, uint8_t(LeafPlace::kStreamed));
    const TreeEval fast_ddr = evaluate_tree(idx2.tree(), build_live_tables(idx2.tree(), hw.topo, r2.copy_sets, I::kDevice, {}),
                                            {1, 1, 2, 1}, d2, hw, r2, f, req);
    const TreeEval tight_ddr = evaluate_tree(idx2.tree(), l2, {1, 1, 2, 1}, d2, shw, r2, f, req);
    check(near(fast_ddr.total_ms, 30.0), "fast DDR: stage 1 overlaps pull 0 (30 ms)");
    check(tight_ddr.total_ms > fast_ddr.total_ms && tight_ddr.lower_bound_ms <= tight_ddr.total_ms,
          "shared Host DDR slows concurrent stage + pull without beating the bound");

    // Determinism.
    const TreeEval a1 = evaluate_tree(idx2.tree(), l2, {1, 1, 2, 1}, d2, shw, r2, f, req);
    const TreeEval a2 = evaluate_tree(idx2.tree(), l2, {1, 1, 2, 1}, d2, shw, r2, f, req);
    check(a1.total_ms == a2.total_ms && a1.exposed_stall_ms == a2.exposed_stall_ms &&
              a1.per_visit_stall == a2.per_visit_stall,
          "the same timeline twice, bit for bit");
  }

  // Prefetch offer: a disk-only weight offered before or during the pass hides its read behind the solve.
  {
    const TreeIndex idx = leaf_chain({{10.0, 100}});
    RealProbe real;
    real.copy_sets = {kDisk};
    ResidencyDecision d;
    d.device = 0;
    d.leaf_place = {uint8_t(LeafPlace::kStreamed)};
    const LiveTables no_offer = build_live_tables(idx.tree(), hw.topo, real.copy_sets, I::kDevice, {});
    TreeEval r = evaluate_tree(idx.tree(), no_offer, {1, 1, 1, 0}, d, hw, real, f, req);
    check(near(r.total_ms, 310.0) && near(r.exposed_stall_ms, 300.0), "no offer: disk + stage + pull exposed");
    const LiveTables early =
        build_live_tables(idx.tree(), hw.topo, real.copy_sets, I::kDevice, {{0, I::kDevice, 100, -10.0}});
    r = evaluate_tree(idx.tree(), early, {1, 1, 1, 0}, d, hw, real, f, req);
    check(near(r.total_ms, 10.0) && near(r.exposed_stall_ms, 0.0), "offered before the pass: hidden");
    const LiveTables mid =
        build_live_tables(idx.tree(), hw.topo, real.copy_sets, I::kDevice, {{0, I::kDevice, 100, 50.0}});
    r = evaluate_tree(idx.tree(), mid, {1, 1, 1, 0}, d, hw, real, f, req);
    check(near(r.total_ms, 60.0) && near(r.exposed_stall_ms, 50.0), "offered at 50 ms: waits 50 ms then computes");
  }

  // Single-copy write-back before a pass (D2H).
  {
    const TreeIndex idx = leaf_chain({{10.0, 7}});
    RealProbe real;
    real.copy_sets = {kDev};  // device-only copy: dropping it writes back 7 bytes to pinned before streaming
    const LiveTables live = build_live_tables(idx.tree(), hw.topo, real.copy_sets, I::kDevice, {});
    ResidencyDecision d;
    d.device = 0;
    d.leaf_place = {uint8_t(LeafPlace::kStreamed)};
    const TreeEval r = evaluate_tree(idx.tree(), live, {1, 1, 1, 0}, d, hw, real, f, req);
    check(r.writeback_bytes == 7 && near(r.move_in_ms, 7.0), "single-copy eviction pays 7 ms of D2H write-back");
  }

  // Causal tail restore: idle H2D windows serve only bytes already released (no borrowing before release), and
  // pulls inside a window reduce its idle capacity.
  {
    RequestShape ret_req;
    ret_req.rows = 4;
    ret_req.next_expected_rows = 1;  // returns to steady target after the wide step

    // Two 10 ms visits: step 0 releases 5 bytes (hidden in step 1's 10 ms idle window), step 1 releases 5 bytes
    // (after the last visit -> 5 ms exposed).  Idle time before a release serves nothing.
    const TreeIndex idx = leaf_chain({{10.0, 5}, {10.0, 5}});
    RealProbe real;
    real.copy_sets = {kPin, kPin};
    ResidencyDecision pass, target;
    pass.device = target.device = 0;
    // Offer ready at 0 so H2D is completely idle during both visits, and target restores both weights.
    const LiveTables offered_live =
        build_live_tables(idx.tree(), hw.topo, real.copy_sets, I::kDevice,
                          {{0, I::kDevice, 5, 0.0}, {1, I::kDevice, 5, 0.0}});
    pass.leaf_place = {uint8_t(LeafPlace::kStreamed), uint8_t(LeafPlace::kStreamed)};
    target.leaf_place = {uint8_t(LeafPlace::kResident), uint8_t(LeafPlace::kResident)};
    TreeEval r = evaluate_tree(idx.tree(), offered_live, {4, 4, 1, 0}, pass, hw, real, f, ret_req, &target);
    check(near(r.exposed_return_ms, 5.0) && near(r.total_ms, 25.0),
          "step 0's 5-byte restore hides in step 1's idle window; step 1's 5 bytes are exposed (25 ms)");

    // Release only at step 1: step 0's idle window cannot be borrowed.
    target.leaf_place = {uint8_t(LeafPlace::kStreamed), uint8_t(LeafPlace::kResident)};
    r = evaluate_tree(idx.tree(), offered_live, {4, 4, 1, 0}, pass, hw, real, f, ret_req, &target);
    check(near(r.exposed_return_ms, 5.0), "idle time before a release serves nothing");

    // Busy H2D window: 3 visits of 10 ms; step 0 offered (releases 30 bytes to target), step 1 weightless,
    // step 2 pulls 6 bytes at d = 1 during step 1's window [10, 20] -> 4 ms idle in step 1 + 10 ms idle in step 2 =
    // 14 bytes served, 16 bytes exposed.
    const TreeIndex busy = leaf_chain({{10.0, 30}, {10.0, 0}, {10.0, 6}});
    RealProbe rb;
    rb.copy_sets = {kPin, kPin};  // obj 0 (step 0, 30 B) and obj 1 (step 2, 6 B)
    const LiveTables lb = build_live_tables(busy.tree(), hw.topo, rb.copy_sets, I::kDevice, {{0, I::kDevice, 30, 0.0}});
    ResidencyDecision pb, tb;
    pb.device = tb.device = 0;
    pb.leaf_place = {uint8_t(LeafPlace::kStreamed), uint8_t(LeafPlace::kResident), uint8_t(LeafPlace::kStreamed)};
    tb.leaf_place = {uint8_t(LeafPlace::kResident), uint8_t(LeafPlace::kResident), uint8_t(LeafPlace::kStreamed)};
    r = evaluate_tree(busy.tree(), lb, {4, 4, 1, 0}, pb, hw, rb, f, ret_req, &tb);
    check(near(r.exposed_return_ms, 16.0) && near(r.total_ms, 46.0),
          "H2D pull occupies 6 ms of step 1's window: 14 served (4 + 10), 16 exposed (46 ms)");
  }

  // A copy that never moves (rate-0 H2D link): the pass never finishes.
  {
    SingleGpuParams dead = ms_gpu();
    dead.h2d_bps = 0.0;
    const HardwareProbe dhw = ms_probe(dead);
    const TreeIndex idx = leaf_chain({{1.0, 5}});
    RealProbe real;
    real.copy_sets = {kPin};
    const LiveTables live = build_live_tables(idx.tree(), dhw.topo, real.copy_sets, I::kDevice, {});
    ResidencyDecision d;
    d.device = 0;
    d.leaf_place = {uint8_t(LeafPlace::kStreamed)};
    const TreeEval r = evaluate_tree(idx.tree(), live, {1, 1, 1, 0}, d, dhw, real, f, req);
    check(!r.finishes && std::isinf(r.total_ms), "a pull on a rate-0 link never finishes");
  }

  // Empty tree: 0 ms.
  {
    const TreeIndex empty = leaf_chain({});
    RealProbe real;
    const LiveTables live = build_live_tables(empty.tree(), hw.topo, {}, I::kDevice, {});
    ResidencyDecision d;
    d.device = 0;
    const TreeEval r = evaluate_tree(empty.tree(), live, {1, 1, 1, 0}, d, hw, real, f, req);
    check(r.finishes && r.total_ms == 0.0, "no steps: 0 ms");
  }
}

}  // namespace

int main() {
  test_topology();
  test_bandwidth();
  test_space();
  test_time();
  return flyx::test::finish("formula_test");
}
