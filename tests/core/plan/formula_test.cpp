// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// core/plan/formula: the machine's topology, the bandwidth copies sharing links and buses get, the space a plan holds
// on each node (and the short-prompt trim lower bound), and a pass's timeline (pure CPU, no planner).
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "core/plan/formula/bandwidth.h"
#include "core/plan/formula/space.h"
#include "core/plan/formula/time.h"
#include "core/plan/formula/topology.h"
#include "tests/common/check.h"

using flyx::test::check;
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

TimelineStep step(double compute, uint64_t pull, uint64_t stage = 0) {
  TimelineStep s;
  s.compute_ms = compute;
  s.pull_bytes = pull;
  s.stage_bytes = stage;
  return s;
}

void test_time() {
  const HardwareTopology t = make_single_gpu_topology(ms_gpu());

  // SOLVER_EXPLICIT section 3: c = [20, 5, 5], x = [0, 15, 15].  d = 1: 40; d = 2 merged (one barrier on the first
  // two pulls): 45, worse than d = 1; d = 2 independent: 35.
  const std::vector<TimelineStep> s3 = {step(20, 0), step(5, 15), step(5, 15)};
  TimelineConfig c;
  c.prefetch_depth = 1;
  TimelineResult r = evaluate_timeline(t, s3, c);
  check(r.finishes && near(r.total_ms, 40.0), "section 3, d = 1: 40 ms");
  check(near(r.exposed_stall_ms, 10.0) && near(r.compute_ms, 30.0), "d = 1: 10 ms stalled before step 2");
  c.prefetch_depth = 2;
  c.merge_initial_pulls = true;
  r = evaluate_timeline(t, s3, c);
  check(near(r.total_ms, 45.0), "section 3, d = 2 merged: 45 ms");
  check(near(r.step_stall_ms[0], 15.0) && near(r.step_stall_ms[2], 0.0), "merged: step 0 waits for pull 1");
  c.merge_initial_pulls = false;
  r = evaluate_timeline(t, s3, c);
  check(near(r.total_ms, 35.0), "section 3, d = 2 independent: 35 ms");
  check(r.lower_bound_ms <= r.total_ms && near(r.lower_bound_ms, 30.0), "the bound: 30 ms of compute");
  check(near(r.channel_busy_ms[int(Channel::kH2D)], 30.0), "H2D busy 30 ms");

  // A tight staging ring: three 10-byte stages and pulls, stages led by one step.  Unbounded: 41 ms.  A ring of one
  // stage: each stage waits for the previous pull, 61 ms.
  const std::vector<TimelineStep> ring = {step(1, 10, 10), step(1, 10, 10), step(1, 10, 10)};
  TimelineConfig rc;
  rc.prefetch_depth = 2;
  rc.stage_lead = 1;
  r = evaluate_timeline(t, ring, rc);
  check(near(r.total_ms, 41.0), "staging ring unbounded: 41 ms");
  rc.staging_ring_bytes = 20;
  check(near(evaluate_timeline(t, ring, rc).total_ms, 41.0), "a ring of two stages keeps up: 41 ms");
  rc.staging_ring_bytes = 10;
  r = evaluate_timeline(t, ring, rc);
  check(near(r.total_ms, 61.0), "a ring of one stage: 61 ms");
  rc.staging_ring_bytes = 5;
  check(near(evaluate_timeline(t, ring, rc).total_ms, 61.0), "a stage larger than the ring runs alone in it");

  // Stage and pull at once on a slow Host DDR: they share it.
  SingleGpuParams slow = ms_gpu();
  slow.host_ddr_bps = 1000.0;
  const HardwareTopology st = make_single_gpu_topology(slow);
  const std::vector<TimelineStep> two = {step(0, 10, 10), step(0, 10, 10)};
  TimelineConfig tc;
  tc.prefetch_depth = 2;
  r = evaluate_timeline(t, two, tc);
  check(near(r.total_ms, 30.0), "fast DDR: stage 1 overlaps pull 0 (30 ms)");
  r = evaluate_timeline(st, two, tc);
  check(near(r.total_ms, 40.0), "DDR shared by stage and pull: 40 ms (all 40 bytes cross it)");
  check(r.lower_bound_ms <= r.total_ms, "contention never beats the bound");

  // PLE prefetch: a disk read offered before the pass hides behind the solve.
  TimelineStep ple;
  ple.compute_ms = 10;
  ple.disk_bytes = 100;
  r = evaluate_timeline(t, {ple}, TimelineConfig{});
  check(near(r.total_ms, 110.0) && near(r.exposed_stall_ms, 100.0), "no offer: the read is exposed");
  ple.offer_ready_ms = -100.0;
  r = evaluate_timeline(t, {ple}, TimelineConfig{});
  check(near(r.total_ms, 10.0) && near(r.exposed_stall_ms, 0.0), "offered 100 ms before: hidden");
  ple.offer_ready_ms = -50.0;
  r = evaluate_timeline(t, {ple}, TimelineConfig{});
  check(near(r.total_ms, 60.0) && near(r.step_start_ms[0], 50.0), "offered 50 ms before: half hidden");

  // Write-back after the last step extends the pass.
  TimelineStep wb = step(10, 0);
  wb.writeback_bytes = 7;
  check(near(evaluate_timeline(t, {wb}, TimelineConfig{}).total_ms, 17.0), "a write-back after the last step: 17 ms");

  // Tail restore: q_{i+1} = max(0, q_i + b_i - a_i), no borrowing of capacity before a release.
  check(near(return_backlog_bytes({10, 0, 5}, {4, 20, 0}), 5.0), "backlog 6, drained, then 5 left");
  check(near(return_backlog_bytes({0, 10}, {100, 0}), 10.0), "idle time before the release serves nothing");
  std::vector<TimelineStep> tail = {step(10, 0), step(10, 0)};
  tail[0].release_bytes = 5;
  tail[1].release_bytes = 5;
  r = evaluate_timeline(t, tail, TimelineConfig{});
  check(near(r.return_backlog_bytes, 5.0) && near(r.exposed_return_ms, 5.0), "step 0's restore hides, step 1's shows");
  check(near(r.total_ms, 25.0), "the pass ends with the last restore: 25 ms");
  tail[0].release_bytes = 15;
  r = evaluate_timeline(t, tail, TimelineConfig{});
  check(near(r.exposed_return_ms, 10.0) && near(r.total_ms, 30.0), "10 ms of window, 20 bytes: 10 ms exposed");
  // The window's idle capacity excludes pulls: step 2's pull occupies H2D for 6 of step 0's window's 10 ms.
  std::vector<TimelineStep> busy = {step(10, 0), step(10, 0), step(10, 6)};
  busy[0].release_bytes = 10;
  r = evaluate_timeline(t, busy, TimelineConfig{});
  check(near(r.return_backlog_bytes, 0.0), "idle 4 ms of step 0's window plus step 1's serve 10 bytes");
  busy[0].release_bytes = 30;
  r = evaluate_timeline(t, busy, TimelineConfig{});
  check(near(r.return_backlog_bytes, 16.0) && near(r.total_ms, 46.0), "14 served (4 + 10), 16 exposed");

  // A copy that never moves: the pass never finishes.
  SingleGpuParams dead = ms_gpu();
  dead.h2d_bps = 0.0;
  r = evaluate_timeline(make_single_gpu_topology(dead), {step(1, 5)}, TimelineConfig{});
  check(!r.finishes && std::isinf(r.total_ms), "a pull on a rate-0 link never finishes");
  check(evaluate_timeline(t, {}, TimelineConfig{}).total_ms == 0.0, "no steps: 0 ms");

  // d = 0: each pull issued as the step before it ends (demand fetch).
  TimelineConfig z;
  z.prefetch_depth = 0;
  r = evaluate_timeline(t, s3, z);
  check(near(r.total_ms, 60.0), "d = 0: every pull exposed (20 + 15 + 5 + 15 + 5)");

  // Determinism.
  c.prefetch_depth = 2;
  const TimelineResult a1 = evaluate_timeline(st, ring, c), a2 = evaluate_timeline(st, ring, c);
  check(a1.total_ms == a2.total_ms && a1.step_end_ms == a2.step_end_ms, "the same timeline twice, bit for bit");
}

}  // namespace

int main() {
  test_topology();
  test_bandwidth();
  test_space();
  test_time();
  return flyx::test::finish("formula_test");
}
