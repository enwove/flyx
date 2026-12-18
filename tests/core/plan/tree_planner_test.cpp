// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The tree formula and the unified planner: the four space inequalities, the roofline and its calibrator, a model
// tree's index (a loop's weights once in space, R visits in time), one Planner::plan over every width (the fast path,
// the CPU/GPU crossover, the tail return home), the 3-layer 32K worked example, NVIDIA + AMD sharing host DDR, and
// Planner::plan timed at 40 layers x 256 experts (pure CPU, no GPU).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/plan/formula/bandwidth.h"
#include "core/plan/formula/compute.h"
#include "core/plan/formula/space.h"
#include "core/plan/formula/topology.h"
#include "core/plan/formula/tree_formula.h"
#include "core/plan/planner/planner.h"
#include "core/plan/planner/tree_index.h"
#include "core/plan/types.h"
#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::plan;
using namespace flyx::plan::formula;
namespace interfaces = flyx::interfaces;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

bool near(double a, double b, double tol = 1e-6) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)); }

std::string fmt(const char* f, double a, double b = 0.0) {
  char buf[256];
  std::snprintf(buf, sizeof buf, f, a, b);
  return buf;
}

ComputeDevice cpu_device(NodeId home, CopySet local, double flops_per_ms, double mem_bps) {
  ComputeDevice d;
  d.name = "CPU";
  d.is_cpu = true;
  d.home_node = home;
  d.local_nodes = local;
  d.mem_bw_bps = mem_bps;
  d.set_flat(flops_per_ms, 0.01);
  return d;
}

ComputeDevice gpu_device(const char* name, NodeId home, double flops_per_ms, double mem_bps, double launch_ms) {
  ComputeDevice d;
  d.name = name;
  d.home_node = home;
  d.local_nodes = CopySet(1u) << home;
  d.mem_bw_bps = mem_bps;
  d.set_flat(flops_per_ms, launch_ms);
  return d;
}

// An RTX 5070 Ti class machine: 155 TFLOP/s and 896 GB/s on the GPU, 53 GB/s PCIe each way, a 211 GFLOP/s CPU reading
// its 42 GB/s RAM, 80 GB/s host DDR shared by every copy, 20 GB/s pageable -> pinned staging, a 7 GB/s disk.
HardwareProbe machine(uint64_t device_bytes) {
  using I = SingleGpuIds;
  SingleGpuParams p;
  p.device_bytes = device_bytes;
  p.pinned_bytes = 32 * kGiB, p.pageable_bytes = 64 * kGiB, p.disk_bytes = 2000 * kGiB;
  p.h2d_bps = p.d2h_bps = 53e9;
  p.stage_bps = 20e9;
  p.disk_bps = 7e9;
  p.host_ddr_bps = 80e9;
  p.h2d_overhead_ms = p.d2h_overhead_ms = 0.005;
  HardwareProbe hw;
  hw.topo = make_single_gpu_topology(p);
  hw.devices.push_back(cpu_device(I::kHostPageable, (1u << I::kHostPinned) | (1u << I::kHostPageable), 211e6, 42e9));
  hw.devices.push_back(gpu_device("NV0", I::kDevice, 155e9, 896e9, 0.005));
  return hw;
}

RealProbe real_for(const TreeIndex& idx, CopySet every, uint64_t usable_vram) {
  RealProbe r;
  r.copy_sets.assign(size_t(idx.object_count()), every);
  DeviceMemoryInputs m;
  m.node = SingleGpuIds::kDevice;
  m.free_bytes = usable_vram;
  r.device_memory.push_back(m);
  r.host_memory.pin_limit_bytes = 32 * kGiB;
  r.host_memory.avail_ram_bytes = 64 * kGiB;
  return r;
}

CopySet bits(std::initializer_list<NodeId> nodes) {
  CopySet c = 0;
  for (NodeId n : nodes) c |= CopySet(1u) << n;
  return c;
}

// ---- 1. the four space inequalities ----

void test_space_inequalities() {
  // One reserve bound: the override, the base reserve and the WDDM floor keep the same bytes, never their sum.
  DeviceMemoryInputs d;
  d.node = 0;
  d.free_bytes = 16 * kGiB;
  d.reserve_override_bytes = 1 * kGiB;
  d.reserve_base_bytes = 512 * kMiB;
  d.wddm_floor_bytes = 768 * kMiB;
  d.pad_bytes = 512 * kMiB;
  d.pending_session_bytes = 1 * kGiB;
  check(usable_vram(d) == 16 * kGiB - 1 * kGiB - 512 * kMiB - 1 * kGiB, "C_VRAM keeps max(override, base, WDDM) once");
  d.reserve_override_bytes = 0;
  check(usable_vram(d) == 16 * kGiB - 768 * kMiB - 512 * kMiB - 1 * kGiB, "without an override the WDDM floor binds");
  d.free_bytes = 1 * kGiB;
  check(usable_vram(d) == 0, "a reserve above free saturates at 0");

  HostMemoryInputs h;
  h.pin_limit_bytes = 40 * kGiB, h.pin_reserve_bytes = 2 * kGiB;
  h.avail_ram_bytes = 30 * kGiB, h.ram_reserve_bytes = 4 * kGiB;
  const UsableCapacities caps = compute_usable_capacities({}, h);
  check(caps.ram_total == 26 * kGiB, "C_RAM_total = avail - R_ram");
  check(caps.pinned == 26 * kGiB, "C_Pinned = min(pin_limit - R_pin, avail - R_ram)");

  // Inequality 2 sums pinned over every GPU of the host.
  HostSpaceDemand nv, amd;
  nv.pinned_weight_bytes = 10 * kGiB, nv.staging_ring_bytes = 2 * kGiB;
  amd.pinned_weight_bytes = 13 * kGiB, amd.pinned_kv_bytes = 1 * kGiB, amd.transient_pin_bytes = 1 * kGiB;
  check(check_four_tier_space(caps, {}, {nv}).fits, "the NVIDIA card's pinned share fits alone");
  check(check_four_tier_space(caps, {}, {amd}).fits, "the AMD card's pinned share fits alone");
  const FourTierResult both = check_four_tier_space(caps, {}, {nv, amd});
  check(!both.fits && both.failed_inequality == 2 && both.deficit_bytes == 1 * kGiB,
        "both cards' pinned (12 + 15 GiB) pass C_Pinned (26 GiB): inequality 2 fails by 1 GiB");
  check(both.pinned_peak_bytes == 27 * kGiB, "the pinned peak is the sum over the cards");

  // Inequalities 3 and 4: private pageable is billed, clean file-backed pages are not.
  HostSpaceDemand host;
  host.pinned_weight_bytes = 4 * kGiB;
  host.private_pageable_bytes = 20 * kGiB;
  host.clean_backed_bytes = 200 * kGiB;  // a mapped model file and a vision disk store's standby pages
  const FourTierResult clean = check_four_tier_space(caps, {}, {host});
  check(clean.fits && clean.ram_peak_bytes == 24 * kGiB && clean.clean_backed_bytes == 200 * kGiB,
        "200 GiB of clean disk-backed pages add 0 to the RAM inequality");
  host.private_pageable_bytes = 23 * kGiB;
  const FourTierResult priv = check_four_tier_space(caps, {}, {host});
  check(!priv.fits && priv.failed_inequality == 3 && priv.deficit_bytes == 1 * kGiB,
        "private pageable past C_RAM_total fails inequality 3 by its excess");

  // Inequality 1: one granule-rounded pool on a VMM device; object-wise rounding without VMM.
  UsableCapacities dev_caps;
  dev_caps.device_nodes = {0};
  dev_caps.vram = {100 * kMiB};
  dev_caps.pinned = dev_caps.ram_total = UINT64_MAX;
  DeviceSpaceDemand dd;
  dd.node = 0;
  dd.resident_bytes = 50 * kMiB + 1;
  dd.stream_arena_bytes = 10 * kMiB;
  dd.fixed_bytes = 37 * kMiB;
  dd.granule_bytes = 2 * kMiB;
  uint64_t rounding = 0;
  check(device_peak_bytes(dd, &rounding) == 62 * kMiB + 37 * kMiB && rounding == 2 * kMiB - 1,
        "VMM: resident + arena rounded up once to the granule");
  check(check_four_tier_space(dev_caps, {dd}, {}).fits, "99 MiB fits 100 MiB");
  dd.supports_vmm = false;
  dd.objectwise_resident_bytes = 56 * kMiB;  // the resident objects each rounded on their own
  const FourTierResult nv1 = check_four_tier_space(dev_caps, {dd}, {});
  check(!nv1.fits && nv1.failed_inequality == 1 && nv1.failed_device == 0 && nv1.deficit_bytes == 3 * kMiB,
        "no VMM: object-wise rounding (56 + 10 + 37 MiB) fails inequality 1 by 3 MiB");

  // Through the tree: a clean mapped weight is billed 0, a rewritten (private) copy is billed.
  TreeIndex::Builder b;
  LeafSpec clean_leaf, priv_leaf;
  clean_leaf.name = "embed", clean_leaf.weight_bytes = 100 * kMiB;
  priv_leaf.name = "repacked", priv_leaf.weight_bytes = 30 * kMiB, priv_leaf.clean_backed = false;
  const TreeIndex idx = b.finish(b.sequence({b.leaf(clean_leaf), b.leaf(priv_leaf)}));
  const HardwareProbe hw = machine(8 * kGiB);
  std::vector<CopySet> cs(2, bits({SingleGpuIds::kHostPageable, SingleGpuIds::kDisk}));
  const LiveTables live = build_live_tables(idx.tree(), hw.topo, cs, SingleGpuIds::kDevice, {});
  check(live.clean_backed_bytes == 100 * kMiB && live.private_pageable_bytes == 30 * kMiB,
        "the tree bills a rewritten pageable copy as private, the mapped file as clean");
}

// ---- 5. compute and calibration ----

void test_compute_and_calibration() {
  ComputeDevice g = gpu_device("NV0", 0, 1e8, 1e12, 0.01);
  LeafWork w;
  w.op = OpKind::kDense;
  w.flops = 1e9;
  w.local_bytes = 1e9;  // 1 ms at 1 TB/s
  check(near(leaf_compute_ms(g, w), 0.01 + 10.0), "roofline: launch + max(flops term 10 ms, bytes term 1 ms)");
  w.flops = 1e7;
  check(near(leaf_compute_ms(g, w), 0.01 + 1.0), "roofline: the memory term binds when the flops are few");

  PiecewiseLinear pl;
  pl.knots = {{1, 10}, {101, 110}};
  check(near(pl.at(51, 0), 60) && near(pl.at(0, 0), 10) && near(pl.at(1e6, 0), 110),
        "piecewise-linear: linear between knots, flat outside");

  std::vector<ComputeDevice> devs{g};
  ComputeCalibrator cal(0.25);
  ExecTelemetry pure;
  pure.device = 0;
  pure.op = OpKind::kMoe;
  pure.slice_rows = 1024;
  pure.flops = 1e9;
  pure.local_bytes = 1e6;
  pure.measured_ms = 5.01;  // 5 ms busy after launch: 2e8 flops/ms
  check(cal.ingest(pure, devs), "a pure compute window is staged");
  ExecTelemetry mixed = pure;
  mixed.measured_ms = 50.0;
  mixed.mixed_window = true;
  check(!cal.ingest(mixed, devs) && cal.mixed_windows() == 1 && cal.mixed_slowdown() > 4.0,
        "a mixed host-read window is counted as contention, never staged");
  ExecTelemetry membound = pure;
  membound.local_bytes = 1e10;  // 10 ms of bytes: memory explains the time
  check(!cal.ingest(membound, devs), "a memory-bound window says nothing about flops and is not staged");

  const uint64_t v0 = devs[0].version;
  check(cal.commit(devs, /*hold_version=*/true) == 0 && devs[0].version == v0 && cal.staged() == 1,
        "hold_version: a replayed steady graph keeps its version, the sample waits");
  check(cal.commit(devs, false) == 1 && devs[0].version == v0 + 1, "the next non-graph step applies it");
  const double v = devs[0].op(OpKind::kMoe, DtypeBucket::kWide).flops_per_ms(1024, 0);
  check(near(v, 2e8), "the pure sample sets the curve at its width; the mixed window (10x slower) left no trace");
  check(near(devs[0].op(OpKind::kMoe, DtypeBucket::kWide).flops_per_ms(1, 0), 1e8),
        "far from the sample (1 row) the curve keeps its knot");
  check(near(devs[0].op(OpKind::kDense, DtypeBucket::kWide).flops_per_ms(1024, 0), 1e8),
        "another op kind's curve is untouched");
}

// ---- 3. the 3-layer MoE 32K worked example ----
//
// Three MoE layers of 4 experts x 100 MB (top-1, uniform), each layer 40 ms over a 10 GB/s H2D link, 20 ms of compute
// per 8K-row slice.  The steady layout (1 row) keeps 4, 2 and 2 experts of the layers (400, 200, 200 MB: 40, 20, 20 ms
// back).  The 32K step drops all of them (each mirrored in pinned memory: 0 bytes of D2H).
//   A: one 32K pass, 4 slices of 8K, d = 1.  Pulls 0-40, 40-80, 120-160; GPU 40-120, 120-200, 200-280.
//      Restore: 400 MB released at 120, served in the 40 ms of H2D idle in (120, 200]; 200 MB at 200 served in
//      (200, 280]; 200 MB at 280 is exposed: 20 ms.  300 ms.
//   B: four 8K passes, d = 1.  Pull-bound: G_t = 40 (t + 1) + 20, the last 500.  Releases in the last pass at 420,
//      460, 500; the H2D link is busy to 480, so only 20 ms of idle in (460, 500] serves any: 40 + 20 + 20 - 20 = 60
//      ms exposed.  560 ms.
void test_worked_example() {
  TreeIndex::Builder b;
  std::vector<int> layers;
  for (int L = 0; L < 3; ++L) {
    MoeSpec m;
    m.name = "layer." + std::to_string(L) + ".moe";
    m.expert_bytes.assign(4, 100000000ull);
    m.top_k = 1;
    m.flops_per_pair = 1e6;
    m.physical_id = L;
    layers.push_back(b.moe(m));
  }
  const TreeIndex idx = b.finish(b.sequence(layers));

  SingleGpuParams p;
  p.device_bytes = 64 * kGiB;
  p.pinned_bytes = 64 * kGiB;
  p.h2d_bps = p.d2h_bps = 1e10;
  HardwareProbe hw;
  hw.topo = make_single_gpu_topology(p);
  hw.devices.push_back(gpu_device("GPU", SingleGpuIds::kDevice, 8192e6 / 20.0, 1e15, 0.0));

  RealProbe real;
  real.copy_sets.assign(size_t(idx.object_count()), bits({SingleGpuIds::kDevice, SingleGpuIds::kHostPinned}));
  Formula f;
  f.unmap_ms_per_object = 0.0;
  RequestShape req;
  req.rows = 32768;
  req.max_ctx = 32768;
  req.next_expected_rows = 1;

  ResidencyDecision pass;
  pass.device = 0;
  pass.group_k = {0, 0, 0};
  pass.group_cold = {0, 0, 0};
  ResidencyDecision steady = pass;
  steady.group_k = {4, 2, 2};
  const LiveTables live = build_live_tables(idx.tree(), hw.topo, real.copy_sets, SingleGpuIds::kDevice, {});

  TreeTrace ta;
  const TreeEval a = evaluate_tree(idx.tree(), live, {32768, 8192, 1, 0}, pass, hw, real, f, req, &steady, &ta);
  const TreeEval bb = evaluate_tree(idx.tree(), live, {8192, 8192, 1, 0}, pass, hw, real, f, req, &steady, nullptr);
  check(a.feasible && bb.feasible, "both shapes fit");
  check(a.move_in_ms == 0.0 && bb.move_in_ms == 0.0, "mirror-aware: dropping replicated experts moves 0 bytes");
  check(ta.writeback_bytes == 0 && ta.drops == 12, "12 drops, all unmaps, no D2H");
  check(a.passes == 1 && bb.passes == 4, "one 32K pass against four 8K passes");
  check(ta.units.size() == 3 && near(ta.units[0].gpu_end, 120) && near(ta.units[1].gpu_end, 200) &&
            near(ta.units[2].gpu_end, 280),
        "A's GPU clock: 120, 200, 280 ms");
  check(near(ta.units[2].pull_start, 120) && near(ta.units[2].pull_end, 160),
        "A's third pull is issued when the second visit starts (d = 1)");
  check(near(a.compute_ms, 240) && near(bb.compute_ms, 240), "the same 240 ms of compute either way");
  check(near(a.exposed_return_ms, 20), fmt("A exposes 20 ms of return (got %.3f)", a.exposed_return_ms));
  check(near(bb.exposed_return_ms, 60), fmt("B exposes 60 ms of return (got %.3f)", bb.exposed_return_ms));
  check(near(a.total_ms, 300), fmt("A: pass=32K, slice=8K x4: 300 ms (got %.3f)", a.total_ms));
  check(near(bb.total_ms, 560), fmt("B: pass=8K x4: 560 ms (got %.3f)", bb.total_ms));
  check(a.lower_bound_ms <= a.total_ms && bb.lower_bound_ms <= bb.total_ms, "the lower bounds hold");
  check(a.restore_bytes == 800000000ull, "800 MB return home");

  // A single-copy layout must write its experts back first: the same step costs its D2H up front.
  RealProbe single = real;
  single.copy_sets.assign(size_t(idx.object_count()), bits({SingleGpuIds::kDevice}));
  const LiveTables live1 = build_live_tables(idx.tree(), hw.topo, single.copy_sets, SingleGpuIds::kDevice, {});
  const TreeEval a1 = evaluate_tree(idx.tree(), live1, {32768, 8192, 1, 0}, pass, hw, single, f, req, &steady);
  check(near(a1.move_in_ms, 120.0) && a1.writeback_bytes == 1200000000ull,
        fmt("single copies: 1.2 GB of D2H at 10 GB/s = 120 ms before the pass (got %.3f)", a1.move_in_ms));
  check(near(a1.total_ms, 420.0), "and the step takes 420 ms");

  // The planner, given only the request, picks the one-pass shape.
  RealProbe live_real = real;
  live_real.device_memory.push_back({SingleGpuIds::kDevice, 64 * kGiB});
  Formula pf = f;
  pf.min_pass_rows = 8192;
  pf.min_slice_rows = 8192;
  pf.max_prefetch_depth = 1;
  pf.graph_recapture_ms = 0.0;
  pf.next_eval_plan_ms = 0.0;
  RequestShape preq = req;
  preq.max_slice_rows = 8192;
  const Plan pl = plan(idx, hw, live_real, pf, preq);
  check(pl.feasible && pl.pass_rows == 32768 && pl.slice_rows == 8192,
        fmt("Planner::plan picks pass=32K slice=8K (pass %.0f, slice %.0f)", pl.pass_rows, pl.slice_rows));
}

// ---- the three clocks: staging-ring backpressure and prefetch offers ----
//
// Four 100 MB weights in pageable memory: staged at 10 GB/s (10 ms), pulled at 5 GB/s (20 ms), no compute to speak of,
// prefetch depth 3.  A ring of one slot (a = 0) stages t only after pull t - 1 is done: 10 + 4 x 20 + 3 x 10 = 120 ms.
// Two slots (a = 1) let a stage run beside the pull before it: stages 0-10, 10-20, 30-40, 50-60, pulls back to back
// from 10: 90 ms.
void test_three_clocks() {
  TreeIndex::Builder b;
  std::vector<int> leaves;
  for (int i = 0; i < 4; ++i) {
    LeafSpec l;
    l.name = "w" + std::to_string(i);
    l.weight_bytes = 100000000ull;
    leaves.push_back(b.leaf(l));
  }
  const TreeIndex idx = b.finish(b.sequence(leaves));
  SingleGpuParams p;
  p.device_bytes = 64 * kGiB;
  p.h2d_bps = 5e9, p.d2h_bps = 5e9, p.stage_bps = 10e9;
  HardwareProbe hw;
  hw.topo = make_single_gpu_topology(p);
  hw.devices.push_back(gpu_device("GPU", SingleGpuIds::kDevice, 1e9, 1e18, 0.0));
  RealProbe real;
  real.copy_sets.assign(4, bits({SingleGpuIds::kHostPageable}));
  Formula f;
  RequestShape req;
  req.rows = 1;
  ResidencyDecision d;
  d.device = 0;
  d.leaf_place.assign(4, uint8_t(LeafPlace::kStreamed));
  const LiveTables live = build_live_tables(idx.tree(), hw.topo, real.copy_sets, SingleGpuIds::kDevice, {});
  const TreeEval one = evaluate_tree(idx.tree(), live, {1, 1, 3, 0}, d, hw, real, f, req);
  const TreeEval two = evaluate_tree(idx.tree(), live, {1, 1, 3, 1}, d, hw, real, f, req);
  check(near(one.total_ms, 120.0, 1e-4), fmt("one ring slot: S_t waits for X_{t-1}: 120 ms (got %.3f)", one.total_ms));
  check(near(two.total_ms, 90.0, 1e-4), fmt("two ring slots: 90 ms (got %.3f)", two.total_ms));
  check(one.staging_ring_bytes == 100000000ull && two.staging_ring_bytes == 200000000ull,
        "the staging ring holds a + 1 visits' stages");

  // An offer: the first weight is already on its way (ready at 4 ms): nothing staged or pulled for it, its visit waits
  // for the offer; the rest as before.  Ready before the plan (-1 ms): no wait at all.
  for (double ready : {4.0, -1.0}) {
    std::vector<PrefetchOfferSummary> offers{{idx.tree().leaves[0].obj, SingleGpuIds::kDevice, 100000000ull, ready}};
    const LiveTables lo = build_live_tables(idx.tree(), hw.topo, real.copy_sets, SingleGpuIds::kDevice, offers);
    TreeTrace tr;
    const TreeEval e = evaluate_tree(idx.tree(), lo, {1, 1, 3, 1}, d, hw, real, f, req, nullptr, &tr);
    check(tr.units[0].pull_bytes == 0 && tr.units[0].stage_bytes == 0, "an offered weight is not copied again");
    check(near(tr.units[0].gpu_start, std::max(ready, 0.0), 1e-6),
          fmt("its visit starts when the offer lands (%.1f ms)", std::max(ready, 0.0)));
    check(e.pull_bytes == 300000000ull, "the three others are pulled");
  }
}

// ---- 6. Inkling-2 loop: weights once in space, R visits in time ----

interfaces::WeightBlock weight(const char* name, uint64_t bytes, interfaces::ObjectKind kind) {
  interfaces::WeightBlock w;
  w.name = name;
  w.bytes = bytes;
  w.kind = kind;
  w.dtype = FLYX_DT_BF16;
  return w;
}

void test_loop_dedupe() {
  using interfaces::ModuleKind;
  using interfaces::ModuleNode;
  ModuleNode root;
  root.kind = ModuleKind::model;
  root.name = "inkling";
  ModuleNode embed;
  embed.kind = ModuleKind::embed;
  embed.name = "embed";
  embed.weights.push_back(weight("embed", 64 * kMiB, interfaces::ObjectKind::embed_weights));
  ModuleNode loop;
  loop.kind = ModuleKind::loop;
  loop.name = "core";
  loop.iterations = 4;
  ModuleNode layer;
  layer.kind = ModuleKind::layer;
  layer.physical_layer = 0;
  ModuleNode attn;
  attn.kind = ModuleKind::attention;
  attn.name = "core.attn";
  attn.physical_layer = 0;
  attn.dims.n_heads = 8, attn.dims.head_dim = 64;
  attn.weights.push_back(weight("qkvo", 16 * kMiB, interfaces::ObjectKind::dense_weights));
  interfaces::PortDecl kv;
  interfaces::KvCache cache;
  cache.n_kv = 2, cache.head_dim = 64, cache.allow_fp8 = false;
  kv.data = cache;
  attn.states.push_back(kv);
  ModuleNode moe;
  moe.kind = ModuleKind::moe;
  moe.name = "core.moe";
  moe.physical_layer = 0;
  moe.dims.top_k = 2;
  moe.weights.push_back(weight("router", 1 * kMiB, interfaces::ObjectKind::dense_weights));
  for (int e = 0; e < 8; ++e) {
    ModuleNode x;
    x.kind = ModuleKind::expert;
    x.physical_layer = 0;
    x.expert_index = e;
    interfaces::WeightBlock w = weight("expert", 4 * kMiB, interfaces::ObjectKind::expert_group);
    w.expert_index = e, w.n_experts = 8, w.top_k = 2, w.prior_heat = double(8 - e);
    x.weights.push_back(w);
    moe.children.push_back(x);
  }
  layer.children.push_back(attn);
  layer.children.push_back(moe);
  loop.children.push_back(layer);
  ModuleNode head;
  head.kind = ModuleKind::head;
  head.name = "head";
  head.weights.push_back(weight("head", 64 * kMiB, interfaces::ObjectKind::head_weights));
  root.children = {embed, loop, head};

  const TreeIndex idx = TreeIndex::from_model_tree(root);
  const IndexedTree& t = idx.tree();
  check(idx.object_count() == 1 + 1 + 1 + 8 + 1, "objects: embed, attention, router, 8 experts, head (once each)");
  check(idx.logical_visits() == 1 + 4 * 3 + 1, "visits: embed, 4 x (attention, router, experts), head");
  const uint64_t once = 64 * kMiB + 16 * kMiB + 1 * kMiB + 32 * kMiB + 64 * kMiB;
  check(idx.physical_weight_bytes() == once, "space counts the loop's weights once");
  check(idx.logical_weight_bytes() == 128 * kMiB + 4 * (16 + 1 + 32) * kMiB, "time reads them 4 times");
  check(t.groups.size() == 1 && t.group_visits[0] == 4, "one MoE group, visited 4 times a pass");
  check(t.groups[0].count == 8, "the group holds the 8 experts");
  const TreeObjectInfo& hottest = idx.objects()[size_t(t.experts[size_t(t.groups[0].first)].obj)];
  check(hottest.expert == 0, "the hottest expert (prior 8) sorts first");
  check(near(t.groups[0].prefix_p.back(), 2.0), "routing chances sum to top_k");

  // Everything resident: space once; everything streamed: time pulls the loop 4 times, K/V is per visit.
  HardwareProbe hw = machine(16 * kGiB);
  RealProbe real = real_for(idx, bits({SingleGpuIds::kHostPinned}), 8 * kGiB);
  Formula f;
  RequestShape req;
  req.rows = 1;
  req.max_ctx = 4096;
  ResidencyDecision all;
  all.device = 1;
  all.leaf_place.assign(t.leaves.size(), uint8_t(LeafPlace::kResident));
  all.group_k = {8};
  all.group_cold = {0};
  ResidencyDecision none = all;
  none.leaf_place.assign(t.leaves.size(), uint8_t(LeafPlace::kStreamed));
  none.group_k = {0};
  const LiveTables live = build_live_tables(t, hw.topo, real.copy_sets, SingleGpuIds::kDevice, {});
  const TreeEval e_all = evaluate_tree(t, live, {1, 1, 1, 0}, all, hw, real, f, req);
  const TreeEval e_none = evaluate_tree(t, live, {1, 1, 1, 0}, none, hw, real, f, req);
  check(e_all.resident_bytes == once, "resident: the physical bytes, once");
  const double expert_touch = t.groups[0].touched_suffix_bytes(0, 1);
  check(near(double(e_none.pull_bytes), double(128 * kMiB + 4 * 17 * kMiB) + 4 * expert_touch, 1e-6),
        "streamed: every visit pulls its weights again (4 loop visits)");
  const uint64_t kv_row = 2ull * 2 * 64 * 2;  // K and V, 2 heads of 64, bf16
  check(e_all.fixed_bytes >= 4 * kv_row * 4096, "K/V: one cache per logical visit (4 x the attention's)");
}

// ---- 2. one plan() over every width ----

SyntheticModelSpec small_model() {
  SyntheticModelSpec s;
  s.layers = 8;
  s.experts = 32;
  s.top_k = 4;
  s.expert_bytes = 8 * kMiB;
  s.attn_bytes = 8 * kMiB;
  s.dense_bytes = 2 * kMiB;
  s.embed_bytes = s.head_bytes = 16 * kMiB;
  s.hidden = 1024;
  return s;
}

void test_rows_spectrum() {
  const TreeIndex idx = TreeIndex::synthetic(small_model());  // 2 GiB of experts, 112 MiB dense
  const HardwareProbe hw = machine(4 * kGiB);
  RealProbe real = real_for(idx, bits({SingleGpuIds::kDisk}), 1536 * kMiB);
  Formula f;
  const Planner planner;

  // The load: every object on disk, a step of the steady width, many steps to amortize over.
  RequestShape load;
  load.rows = 8;
  load.max_ctx = 40960;
  load.next_expected_rows = 8;
  load.graph_reuse_hint = 100000;
  const Plan pl = planner.plan(idx, hw, real, f, load);
  check(pl.feasible && !pl.reused_active_graph, "load: planned like any step");
  check(pl.move_in_ms > 0.0 && pl.packing_verified, "load: weights move in from disk, the pool packs exactly");
  uint64_t on_dev = 0;
  for (size_t o = 0; o < pl.target_copy_sets.size(); ++o)
    if (pl.target_copy_sets[o] & bits({SingleGpuIds::kDevice})) on_dev += idx.objects()[o].bytes;
  check(on_dev > 512 * kMiB && on_dev < idx.physical_weight_bytes(), "load: a hot part resident, the rest streamed");
  bool host_copy = true;
  for (CopySet c : pl.target_copy_sets) host_copy = host_copy && (c & bits({SingleGpuIds::kHostPageable}));
  check(host_copy, "load: every object keeps a page-cache copy (clean, billed 0)");
  apply_plan(real, pl);
  check(real.active_max_rows == 8, "the steady layout holds 8-row steps");

  RequestShape step = load;
  step.pos_begin = 100;
  step.graph_reuse_hint = 64;
  for (int rows : {1, 8}) {
    step.rows = rows;
    const Plan p = planner.plan(idx, hw, real, f, step);
    check(p.feasible && p.reused_active_graph && p.ops.empty() && p.evaluated == 0,
          fmt("rows = %.0f: O(1) fast hit on the active graph, nothing searched", rows));
  }
  // Over the width the graphs hold: the same plan() searches.
  step.rows = 89;
  const Plan p89 = planner.plan(idx, hw, real, f, step);
  check(p89.feasible && !p89.reused_active_graph && p89.evaluated > 0, "rows = 89: searched, not reused");
  check(p89.target_group_resident == p89.group_resident || p89.exposed_return_ms >= 0.0, "rows = 89: priced");

  // Past replan_at, or after another layout change, the fast path steps aside.
  step.rows = 1;
  step.pos_begin = real.replan_at;
  check(!planner.plan(idx, hw, real, f, step).reused_active_graph, "past replan_at: searched again");
  step.pos_begin = 100;
  RealProbe moved = real;
  ++moved.layout_version;
  check(!planner.plan(idx, hw, moved, f, step).reused_active_graph, "a new layout version: searched again");
  RealProbe tight = real;
  tight.device_memory[0].free_bytes = 256 * kMiB;
  check(!planner.plan(idx, hw, tight, f, step).reused_active_graph, "free VRAM shrank: space no longer holds");

  // Wide steps return home to the 8-row layout.
  double prev_total = 0.0;
  for (int rows : {4096, 32768}) {
    step.rows = rows;
    step.graph_reuse_hint = 1;
    const Plan p = planner.plan(idx, hw, real, f, step);
    check(p.feasible && !p.reused_active_graph && p.packing_verified, fmt("rows = %.0f: planned", rows));
    check(p.pass_rows <= rows && p.slice_rows <= std::min(p.pass_rows, step.max_slice_rows),
          "pass and slice within the step and the kernels' cap");
    uint64_t pass_dev = 0, target_dev = 0;
    for (size_t o = 0; o < p.target_copy_sets.size(); ++o) {
      if (p.pass_copy_sets[o] & bits({SingleGpuIds::kDevice})) pass_dev += idx.objects()[o].bytes;
      if (p.target_copy_sets[o] & bits({SingleGpuIds::kDevice})) target_dev += idx.objects()[o].bytes;
    }
    check(target_dev >= pass_dev, "the steady target keeps at least what the wide step keeps");
    check(p.active_max_rows == 8, "after it, the 8-row layout is active again");
    check(p.total_ms > prev_total, "a wider step takes longer");
    bool has_restore = false;
    for (const ScheduleOp& op : p.ops) has_restore = has_restore || op.kind == ScheduleKind::kRestore;
    check(has_restore == (target_dev > pass_dev), "restore ops exactly when the step trimmed the steady layout");
    prev_total = p.total_ms;
  }

  // A vision encoder: its own tree, rows = patches, nothing to return to; same plan().
  TreeIndex::Builder b;
  std::vector<int> enc;
  for (int L = 0; L < 24; ++L) {
    LeafSpec l;
    l.name = "vit." + std::to_string(L);
    l.weight_bytes = 24 * kMiB;
    l.op = OpKind::kDense;
    l.flops.per_row = 2.0 * 12e6;
    l.port_bytes_per_row = 4096;
    l.act_bytes_per_row = 8192;
    enc.push_back(b.leaf(l));
  }
  const TreeIndex vision = b.finish(b.sequence(enc));
  RealProbe vreal = real_for(vision, bits({SingleGpuIds::kHostPageable, SingleGpuIds::kDisk}), 1 * kGiB);
  RequestShape vreq;
  vreq.rows = 4096;
  vreq.next_expected_rows = 0;
  const Plan vp = planner.plan(vision, hw, vreal, f, vreq);
  check(vp.feasible && vp.exposed_return_ms == 0.0 && vp.target_copy_sets == vp.pass_copy_sets,
        "vision: rows = patches, no return home");
}

// The CPU and the GPU priced by the same roofline across widths: cold experts in pageable memory run on the CPU at one
// row (its 42 GB/s beats a 20 GB/s staged copy) and on the GPU for a long prompt (the CPU's 211 GFLOP/s cannot keep
// up), switching once.
void test_crossover() {
  const TreeIndex idx = TreeIndex::synthetic(small_model());
  const HardwareProbe hw = machine(4 * kGiB);
  const RealProbe real = real_for(idx, bits({SingleGpuIds::kHostPageable, SingleGpuIds::kDisk}), 1536 * kMiB);
  Formula f;
  int prev = 1 << 30, switches = 0, first_gpu_rows = -1, last_host_rows = -1;
  double prev_per_row = std::numeric_limits<double>::infinity(), prev_total = 0.0;
  bool per_row_falls = true, no_cliff = true;
  for (int rows = 1; rows <= 32768; rows *= 2) {
    RequestShape req;
    req.rows = rows;
    req.max_ctx = 40960;
    req.next_expected_rows = 0;
    req.graph_reuse_hint = 1;
    const Plan p = plan(idx, hw, real, f, req);
    int host = 0;
    for (uint8_t h : p.group_host_compute) host += h;
    check(p.feasible, fmt("rows = %.0f: feasible", rows));
    if (host < prev && prev != (1 << 30)) ++switches;
    if (host > 0) last_host_rows = rows;
    if (host == 0 && first_gpu_rows < 0) first_gpu_rows = rows;
    check(host <= prev, fmt("rows = %.0f: the CPU's share never grows with width (%.0f groups)", rows, host));
    prev = host;
    const double per_row = p.total_ms / rows;
    // Linear terms dominate up to 8K rows (time per row falls); past it attention's context term is quadratic, so a
    // doubling costs at most 4x, never a jump.
    if (rows <= 8192) per_row_falls = per_row_falls && per_row <= prev_per_row * 1.0001;
    if (prev_total > 0.0) no_cliff = no_cliff && p.total_ms >= prev_total && p.total_ms <= 4.0 * prev_total;
    prev_per_row = per_row;
    prev_total = p.total_ms;
    if (rows == 1) check(host == int(idx.tree().groups.size()), "rows = 1: every cold group on the CPU");
    if (rows == 32768) check(host == 0, "rows = 32768: every cold group on the GPU");
  }
  check(first_gpu_rows > last_host_rows && switches >= 1, "one crossover from CPU to GPU");
  check(per_row_falls, "time per row falls with width up to 8K rows, across the crossover too");
  check(no_cliff, "the step's time rises with width, at most 4x a doubling (no cliff)");
  std::printf("crossover: last width with CPU experts %d rows, first all-GPU width %d rows\n", last_host_rows,
              first_gpu_rows);
}

// ---- 4. NVIDIA + AMD sharing host DDR ----

void test_hetero_multi_gpu() {
  DeviceParams nv, amd;
  nv.device_id = 0, amd.device_id = 0;
  nv.capacity_bytes = 16 * kGiB, amd.capacity_bytes = 24 * kGiB;
  nv.h2d_bps = nv.d2h_bps = amd.h2d_bps = amd.d2h_bps = 25e9;
  HostParams host;
  host.host_ddr_bps = 40e9;
  host.pinned_bytes = 64 * kGiB, host.pageable_bytes = 128 * kGiB, host.disk_bytes = 4000 * kGiB;
  host.stage_bps = 20e9, host.disk_bps = 7e9;
  HardwareProbe hw;
  hw.topo = make_hetero_multi_gpu_topology({nv, amd}, host);
  const NodeId kNv = 0, kAmd = 1, kPinned = 2, kPageable = 3;
  hw.devices.push_back(cpu_device(kPageable, bits({kPinned, kPageable}), 211e6, 42e9));
  hw.devices.push_back(gpu_device("NV0", kNv, 155e9, 896e9, 0.005));
  hw.devices.push_back(gpu_device("AMD1", kAmd, 120e9, 960e9, 0.005));

  const CopyRoute r = route_copy(hw.topo, kNv, kAmd);
  check(r.hops == 2 && r.links[0] == hw.topo.find_link(kNv, kPinned)->id &&
            r.links[1] == hw.topo.find_link(kPinned, kAmd)->id,
        "NVIDIA -> AMD: no direct link, through host pinned (NV D2H, then AMD H2D)");
  check(route_copy(hw.topo, kPinned, kAmd).hops == 1, "pinned -> AMD: one hop");

  const LinkId nv_h2d = hw.topo.find_link(kPinned, kNv)->id, amd_h2d = hw.topo.find_link(kPinned, kAmd)->id;
  const std::vector<double> rate = allocate_bandwidth(hw.topo, {{nv_h2d, 0.0}, {amd_h2d, 0.0}});
  check(near(rate[0], 20e9) && near(rate[1], 20e9), "both cards' H2D share 40 GB/s of host DDR: 20 GB/s each");

  // A vision encoder streamed from pinned memory.
  TreeIndex::Builder b;
  std::vector<int> enc;
  for (int L = 0; L < 16; ++L) {
    LeafSpec l;
    l.name = "vit." + std::to_string(L);
    l.weight_bytes = 64 * kMiB;
    l.flops.per_row = 2.0 * 32e6;
    l.port_bytes_per_row = 4096;
    enc.push_back(b.leaf(l));
  }
  const TreeIndex vision = b.finish(b.sequence(enc));
  RealProbe real;
  real.copy_sets.assign(size_t(vision.object_count()), bits({kPinned}));
  real.device_memory = {{kNv, 64 * kMiB}, {kAmd, 8 * kGiB}};  // the NVIDIA card is busy with a model
  real.host_memory.pin_limit_bytes = 48 * kGiB;
  real.host_memory.avail_ram_bytes = 96 * kGiB;
  Formula f;
  RequestShape req;
  req.rows = 1024;
  req.next_expected_rows = 0;
  const Plan p = plan(vision, hw, real, f, req);
  check(p.feasible && p.device == 2 && p.device_node == kAmd, "vision goes to the card with headroom (AMD)");

  // The NVIDIA card's decode streams on its own H2D meanwhile: the AMD plan's copies get less of host DDR.
  RealProbe busy = real;
  busy.device_memory = {{kNv, 64 * kMiB}, {kAmd, 512 * kMiB}};  // little room: the encoder streams
  const Plan quiet = plan(vision, hw, busy, f, req);
  busy.background_transfers.push_back({nv_h2d, 0.0});
  const Plan loud = plan(vision, hw, busy, f, req);
  check(quiet.feasible && loud.feasible && loud.total_ms > quiet.total_ms,
        fmt("NV's background H2D slows AMD's streamed encoder (%.2f -> %.2f ms)", quiet.total_ms, loud.total_ms));

  // The pinned inequality sums both cards: the NVIDIA model's pinned weights leave no room for AMD's.  The AMD card
  // holding the whole encoder never reads its pinned copies, so they go to pageable memory (no stage, no ring).
  RealProbe pinned_full = real;
  HostSpaceDemand nv_part;
  nv_part.pinned_weight_bytes = 48 * kGiB;
  pinned_full.other_host_parts.push_back(nv_part);
  const Plan mirrors = plan(vision, hw, pinned_full, f, req);
  check(mirrors.feasible && mirrors.device == 2 && mirrors.spill_bytes > 0 && mirrors.spill_cold_bytes == 0,
        fmt("pinned full: the resident encoder's host mirrors spill to pageable memory (%.0f MiB)",
            double(mirrors.spill_bytes) / double(kMiB)));
  // A streamed encoder reads its cold weights from pinned memory or through the staging ring, both pinned: refused.
  RealProbe streamed_full = busy;
  streamed_full.background_transfers.clear();
  streamed_full.other_host_parts.push_back(nv_part);
  const Plan full = plan(vision, hw, streamed_full, f, req);
  check(!full.feasible && full.space.failed_inequality == 2, "shared pinned across both GPUs refuses the plan");

  // A weight only on the NVIDIA card reaches the AMD card through host memory.
  RealProbe peer = real;
  peer.copy_sets[0] = bits({kNv});
  const LiveTables live = build_live_tables(vision.tree(), hw.topo, peer.copy_sets, kAmd, {});
  ResidencyDecision d;
  d.device = 2;
  d.leaf_place.assign(vision.tree().leaves.size(), uint8_t(LeafPlace::kStreamed));
  d.leaf_place[0] = uint8_t(LeafPlace::kResident);
  TreeTrace tr;
  const TreeEval e = evaluate_tree(vision.tree(), live, {1024, 1024, 1, 0}, d, hw, peer, f, req, nullptr, &tr);
  RealProbe pinned_src = real;
  const LiveTables live_p = build_live_tables(vision.tree(), hw.topo, pinned_src.copy_sets, kAmd, {});
  const TreeEval ep = evaluate_tree(vision.tree(), live_p, {1024, 1024, 1, 0}, d, hw, pinned_src, f, req);
  check(tr.move_peer_bytes == 64 * kMiB, "a weight only on the NVIDIA card is a peer move");
  check(near(ep.move_in_ms, 64.0 * kMiB / 25e9 * 1e3, 1e-3),
        fmt("from pinned: AMD's H2D alone, 25 GB/s (%.3f ms)", ep.move_in_ms));
  check(near(e.move_in_ms, 64.0 * kMiB / 20e9 * 1e3, 1e-3),
        fmt("from the NVIDIA card: its D2H and AMD's H2D both on 40 GB/s of DDR, 20 GB/s each (%.3f ms)", e.move_in_ms));
}

// ---- 7. Qwen4 scale: 40 layers x 256 experts ----

void test_qwen_scale() {
  SyntheticModelSpec s;  // 40 x (attention, router + shared, 256 experts of 2 MiB), embed, head
  const TreeIndex idx = TreeIndex::synthetic(s);
  const HardwareProbe hw = machine(16 * kGiB);
  RealProbe real = real_for(idx, bits({SingleGpuIds::kDisk}), 14 * kGiB + 512 * kMiB);
  Formula f;
  check(idx.object_count() > 10000, fmt("%.0f objects, %.0f logical visits", idx.object_count(), idx.logical_visits()));

  RequestShape load;
  load.rows = 1;
  load.max_ctx = 65536;
  load.next_expected_rows = 1;
  load.graph_reuse_hint = 1 << 20;
  const Plan lp = plan(idx, hw, real, f, load);
  check(lp.feasible && lp.packing_verified, "load at Qwen4 scale: feasible and exactly packed");
  apply_plan(real, lp);

  // Timed: every width searched in full (the active graph set aside), then the fast path.
  RealProbe cold = real;
  cold.active_layout_valid = false;
  int reps = 5;
  if (const char* e = std::getenv("FLYX_PLAN_BENCH_REPS")) reps = std::max(1, std::atoi(e));
  std::printf("Planner::plan at 40L x 256E (%d objects, %d visits), median of %d:\n", idx.object_count(),
              idx.logical_visits(), reps);
  std::printf("  %6s  %9s  %6s  %7s  %5s  %6s  %8s  %8s  %s\n", "rows", "plan ms", "cands", "evals", "stop",
              "pass", "slice", "step ms", "packing");
  bool any_stop = false;
  for (int rows : {1, 8, 89, 4096, 16384, 32768}) {
    RequestShape req;
    req.rows = rows;
    req.pos_begin = 1000;
    req.max_ctx = 65536;
    req.next_expected_rows = rows <= 8 ? rows : 1;
    req.graph_reuse_hint = rows <= 8 ? 256 : 1;
    std::vector<double> ms;
    Plan p;
    for (int i = 0; i < reps; ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      p = plan(idx, hw, cold, f, req);
      ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    std::printf("  %6d  %9.3f  %6d  %7d  %5s  %6d  %8d  %8.2f  %s\n", rows, med, p.candidates, p.evaluated,
                p.early_stopped ? "yes" : "no", p.pass_rows, p.slice_rows, p.total_ms,
                p.packing_verified ? "top-1 verified" : "FAILED");
    check(p.feasible && p.packing_verified, fmt("rows = %.0f: feasible, top-1 packing verified", rows));
    check(med < 250.0, fmt("rows = %.0f: planned in %.3f ms", rows, med));
    any_stop = any_stop || p.early_stopped;
    if (rows == 1) check(p.move_in_ms == 0.0, "rows = 1 on the loaded layout: 0 moves");
  }
  check(any_stop, "value-of-search early stop cuts at least one search short");

  RequestShape hit;
  hit.rows = 1;
  hit.pos_begin = 1000;
  hit.max_ctx = 65536;
  const auto t0 = std::chrono::steady_clock::now();
  Plan h;
  for (int i = 0; i < 1000; ++i) h = plan(idx, hw, real, f, hit);
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 1000.0;
  check(h.reused_active_graph, "the loaded layout serves 1-row steps by the fast path");
  std::printf("  fast hit (rows = 1, layout holds): %.3f us\n", us);
}


// ---- 8. exact touch tables, in-place reads, the moves a layout change pays ----

// A group's touch tables against the closed form: an expert (an entry of G of them, sharing its bytes) is touched by R
// rows of top_k independent routes with 1 - (1 - p)^(R top_k); the all-resident cliff is the product of the misses.
void test_touch_tables() {
  TreeIndex::Builder b;
  MoeSpec g;
  g.top_k = 2;
  g.expert_bytes = {4 * kMiB, 3 * kMiB, 6 * kMiB, 1 * kMiB, 1 * kMiB};
  g.heat = {8, 4, 2, 1, 0.5};
  g.expert_count = {1, 1, 2, 1, 1};
  const TreeIndex idx = b.finish(b.sequence({b.moe(g)}));
  const MoeGroup& grp = idx.tree().groups[0];
  const auto& ex = idx.tree().experts;
  auto exact = [&](int k, double rows, bool bytes) {
    double s = 0.0;
    for (int j = k; j < grp.count; ++j) {
      const ExpertEntry& e = ex[size_t(grp.first + j)];
      const double t = 1.0 - std::pow(1.0 - e.p_single(), rows * grp.top_k);
      s += (bytes ? double(e.bytes) : double(e.expert_count)) * t;
    }
    return s;
  };
  auto exact_all_hit = [&](int k, double rows) {
    double p = 1.0;
    for (int j = k; j < grp.count; ++j) {
      const ExpertEntry& e = ex[size_t(grp.first + j)];
      p *= std::pow(1.0 - e.p_single(), rows * grp.top_k * e.expert_count);
    }
    return p;
  };
  bool bytes_ok = true, count_ok = true, hit_ok = true, monotone = true;
  for (int k = 0; k <= grp.count; ++k) {
    double prev = -1.0;
    for (double r : {1.0, 2.0, 3.0, 5.0, 8.0, 16.0, 32.0, 1024.0, 65536.0}) {
      bytes_ok = bytes_ok && near(grp.touched_suffix_bytes(k, r), exact(k, r, true), 1e-9);
      count_ok = count_ok && near(grp.touched_suffix_experts(k, r), exact(k, r, false), 1e-9);
      hit_ok = hit_ok && near(grp.p_all_hit(k, r), exact_all_hit(k, r), 1e-9);
      monotone = monotone && grp.touched_suffix_bytes(k, r) >= prev;
      prev = grp.touched_suffix_bytes(k, r);
    }
  }
  check(bytes_ok, "touched bytes: exact at every rows to 16 and at the grid's powers of two");
  check(count_ok, "touched experts: an entry of 2 experts counts each of them");
  check(hit_ok, "the all-resident cliff: exact, O(1) at any rows");
  check(monotone, "touch grows with rows");
  const double mid = grp.touched_suffix_bytes(1, 3000.0);
  check(mid >= grp.touched_suffix_bytes(1, 2048.0) && mid <= grp.touched_suffix_bytes(1, 4096.0),
        "between grid points the table interpolates within its neighbours");
  check(grp.p_all_hit(grp.count, 1e6) == 1.0 && grp.touched_suffix_bytes(grp.count, 7.0) == 0.0,
        "all resident: nothing cold is touched, the cliff is 1");
  check(grp.p_all_hit(0, 1.0) < grp.p_all_hit(2, 1.0) && grp.p_all_hit(2, 1.0) < 1.0,
        "a longer resident prefix raises the chance a round touches nothing cold");
}

// A step's leaf reads: a speculative round reads a head once a draft step (multiplier), a drafter nothing without
// speculation (0), an embedding its gathered rows (fraction); a weight no step reads is worth nothing held.
void test_leaf_reads() {
  TreeIndex::Builder b;
  LeafSpec head;
  head.name = "head";
  head.weight_bytes = 100 * kMiB;
  head.kind = interfaces::ObjectKind::head_weights;
  LeafSpec drafter = head;
  drafter.name = "drafter";
  drafter.kind = interfaces::ObjectKind::drafter_weights;
  const int h = b.leaf(head), d = b.leaf(drafter);
  TreeIndex idx = b.finish(b.sequence({h, d}));
  const int head_obj = idx.tree().leaves[0].obj, drafter_obj = idx.tree().leaves[1].obj;
  check(idx.set_leaf_reads(head_obj, 3.0, 0.25), "a leaf's reads are set by its object");
  const TreeLeaf& hl = idx.tree().leaves[0];
  check(near(hl.read_bytes(), 75.0 * kMiB) && near(hl.pull_bytes(), 25.0 * kMiB),
        "3 reads of a quarter: 75 MiB read in place, 25 MiB pulled once");

  // Room for one of the two: the read one is kept, the unread one is worth nothing.
  idx.set_leaf_reads(head_obj, 3.0, 1.0);
  idx.set_leaf_reads(drafter_obj, 0.0, 1.0);
  check(idx.tree().leaves[1].pull_bytes() == 0.0, "an unread drafter pulls nothing");
  const HardwareProbe hw = machine(16 * kGiB);
  RealProbe real = real_for(idx, bits({SingleGpuIds::kHostPinned}), 160 * kMiB);
  RequestShape req;
  req.rows = 1;
  req.next_expected_rows = 1;
  req.graph_reuse_hint = 1 << 20;
  const Plan p = plan(idx, hw, real, Formula{}, req);
  if (!p.feasible) {
    check(false, ("leaf reads: the plan is refused: " + p.refusal).c_str());
    return;
  }
  const CopySet dev = bits({SingleGpuIds::kDevice});
  check(p.feasible && (p.target_copy_sets[size_t(head_obj)] & dev) && !(p.target_copy_sets[size_t(drafter_obj)] & dev),
        "the head read 3 times a round is resident, the unread drafter is not");
  check(p.object_density[size_t(head_obj)] > 0.0 && p.object_density[size_t(drafter_obj)] == 0.0,
        "densities: the head saves, the drafter saves nothing");

  MoeSpec g;
  g.expert_bytes = {kMiB, kMiB};
  TreeIndex::Builder b2;
  TreeIndex moe = b2.finish(b2.sequence({b2.moe(g)}));
  check(!moe.set_leaf_reads(0, 2.0, 1.0), "an expert is no leaf: its reads come from its touch chance");
}

HardwareProbe machine_mapped(uint64_t device_bytes, double mapped_bps, VmmGranuleCost vmm = {}) {
  using I = SingleGpuIds;
  SingleGpuParams p;
  p.device_bytes = device_bytes;
  p.pinned_bytes = 32 * kGiB, p.pageable_bytes = 64 * kGiB, p.disk_bytes = 2000 * kGiB;
  p.h2d_bps = p.d2h_bps = 53e9;
  p.mapped_read_bps = mapped_bps;
  p.stage_bps = 20e9;
  p.disk_bps = 7e9;
  p.host_ddr_bps = 80e9;
  p.h2d_overhead_ms = p.d2h_overhead_ms = 0.005;
  p.device_vmm_cost = vmm;
  HardwareProbe hw;
  hw.topo = make_single_gpu_topology(p);
  hw.devices.push_back(gpu_device("NV0", I::kDevice, 155e9, 896e9, 0.005));
  return hw;
}

// Cold experts read in place (each slice's kernels read the touched bytes over PCIe, nothing held) or streamed (each
// pass pulls them into the arena): in place wins a narrow step, streaming a wide one, and the choice switches once.
void test_cold_mode_crossover() {
  // The in-place read a little faster than a copy (no copy engine, no transfer overhead) but paid by every slice's
  // kernels, the copy once a pass.
  const TreeIndex idx = TreeIndex::synthetic(small_model());
  const HardwareProbe hw = machine_mapped(4 * kGiB, 60e9);
  const RealProbe real = real_for(idx, bits({SingleGpuIds::kHostPinned}), 1536 * kMiB);
  Formula f;
  int prev_mode = -1, switches = 0;
  std::string modes;
  for (int rows : {1, 5, 32, 128, 4096, 32768}) {
    RequestShape req;
    req.rows = rows;
    req.max_ctx = 40960;
    req.max_slice_rows = 512;
    req.next_expected_rows = 0;
    req.graph_reuse_hint = 1;
    const Plan p = plan(idx, hw, real, f, req);
    check(p.feasible, fmt("rows = %.0f: feasible", rows));
    int mode = -1;
    bool one_mode = true;
    for (size_t g = 0; g < p.group_cold.size(); ++g) {
      if (p.group_resident[g] >= idx.tree().groups[g].count) continue;
      if (mode < 0) mode = p.group_cold[g];
      one_mode = one_mode && p.group_cold[g] == mode;
    }
    check(one_mode && mode >= 0, fmt("rows = %.0f: one cold mode for the step's cold experts", rows));
    if (rows == 1) check(mode == int(ColdMode::kHostRead), "rows = 1: cold experts read in place");
    if (rows >= 4096) check(mode == int(ColdMode::kStreamed), fmt("rows = %.0f: cold experts streamed", rows));
    if (prev_mode >= 0 && mode != prev_mode) ++switches;
    prev_mode = mode;
    modes += std::to_string(rows) + (mode == int(ColdMode::kHostRead) ? ":in-place " : ":streamed ");
  }
  check(switches >= 1, "in place gives way to streaming as rows grow");
  std::printf("cold modes: %s\n", modes.c_str());

  // The caller's mask: a step whose kernels cannot stream is priced in place only, and the other way round.
  RequestShape narrow;
  narrow.rows = 1;
  narrow.next_expected_rows = 0;
  narrow.cold_modes = uint8_t(1u << unsigned(ColdMode::kStreamed));
  const Plan only_streamed = plan(idx, hw, real, f, narrow);
  bool all_streamed = only_streamed.feasible;
  for (uint8_t c : only_streamed.group_cold) all_streamed = all_streamed && c == uint8_t(ColdMode::kStreamed);
  check(all_streamed, "cold_modes = streamed: no group is read in place");
  const HardwareProbe no_link = machine(4 * kGiB);  // no in-place link (mapped rate 0)
  narrow.cold_modes = 0;
  const Plan plain = plan(idx, no_link, real, f, narrow);
  bool none_in_place = plain.feasible;
  for (uint8_t c : plain.group_cold) none_in_place = none_in_place && c != uint8_t(ColdMode::kHostRead);
  check(none_in_place, "without an in-place link nothing is read in place");
}

// Moving a layout costs its copies and the pool's page-table work once; a layout that serves few steps keeps what it
// holds, one that serves many moves to the hottest weights.
void test_move_hysteresis() {
  TreeIndex idx = TreeIndex::synthetic(small_model());
  VmmGranuleCost vmm;
  vmm.map_ms_per_granule = 0.02;
  vmm.unmap_ms_per_granule = 0.01;
  vmm.access_ms_per_granule = 0.01;
  const HardwareProbe hw = machine_mapped(4 * kGiB, 45e9, vmm);
  RealProbe real = real_for(idx, bits({SingleGpuIds::kHostPinned}), 1280 * kMiB);
  // The colder half of every layer's experts is on the device (with its host copy).
  const CopySet dev = bits({SingleGpuIds::kDevice});
  for (size_t o = 0; o < idx.objects().size(); ++o) {
    const TreeObjectInfo& info = idx.objects()[o];
    if (info.kind == interfaces::ObjectKind::expert_group && info.expert >= 16) real.copy_sets[o] |= dev;
  }
  Formula f;
  // The caller's retention preference orders a group's experts (TreeIndex::reorder's bonus): a layout serving one step
  // puts what the device holds first, one serving many orders by heat alone.
  std::vector<double> keep_bonus(idx.objects().size(), 0.0), none(idx.objects().size(), 0.0);
  for (size_t o = 0; o < idx.objects().size(); ++o)
    if (real.copy_sets[o] & dev) keep_bonus[o] = 1.0;
  auto moved_in = [&](int reuse) {
    idx.reorder(nullptr, &real.copy_sets, SingleGpuIds::kDevice, reuse <= 1 ? &keep_bonus : &none);
    RequestShape req;
    req.rows = 1;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = reuse;
    const Plan p = plan(idx, hw, real, f, req);
    check(p.feasible, "feasible");
    int n = 0;
    for (size_t o = 0; o < p.target_copy_sets.size(); ++o)
      if ((p.target_copy_sets[o] & dev) && !(real.copy_sets[o] & dev)) ++n;
    return n;
  };
  const int once = moved_in(1), steady = moved_in(1 << 20);
  check(steady > 0, fmt("a layout serving many steps moves the hot experts in (%.0f objects)", steady));
  check(once < steady, fmt("a layout serving one step moves fewer (%.0f vs %.0f)", once, steady));
  check(once == 0, "one step never pays a move back");
}

// ---- 9. what the planner keeps between calls (none of it changes a plan) ----

// A deterministic stream of doubles in [0, 1).
struct Lcg {
  uint64_t s;
  double next() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return double(s >> 11) / double(1ull << 53);
  }
};

// The touch columns fill on first use and are dropped with the order: once a reorder gives the group new shares,
// every k and rows reads the new shares' closed form (bytes and experts on the grid, the cliff at any rows: between
// powers of two and below one row too).
void test_touch_columns_follow_reorder() {
  TreeIndex::Builder b;
  MoeSpec g;
  g.top_k = 3;
  g.expert_bytes = {4 * kMiB, 3 * kMiB, 6 * kMiB, 1 * kMiB, 1 * kMiB, 2 * kMiB};
  g.heat = {8, 4, 2, 1, 0.5, 0.25};
  g.expert_count = {1, 2, 1, 1, 3, 1};
  TreeIndex idx = b.finish(b.sequence({b.moe(g)}));
  const MoeGroup& grp = idx.tree().groups[0];
  const auto& ex = idx.tree().experts;
  auto exact = [&](int k, double rows, int what) {  // 0 bytes, 1 experts, 2 the cliff
    double s = what == 2 ? 1.0 : 0.0;
    for (int j = k; j < grp.count; ++j) {
      const ExpertEntry& e = ex[size_t(grp.first + j)];
      if (what == 2) {
        s *= std::pow(1.0 - e.p_single(), rows * grp.top_k * e.expert_count);
        continue;
      }
      const double t = 1.0 - std::pow(1.0 - e.p_single(), rows * grp.top_k);
      s += (what == 0 ? double(e.bytes) : double(e.expert_count)) * t;
    }
    return s;
  };
  const std::vector<double> grid{1.0, 2.0, 5.0, 16.0, 32.0, 4096.0, 65536.0};
  const std::vector<double> off_grid{0.5, 100.0, 3000.0};
  auto all_exact = [&] {
    bool ok = true;
    for (int k = 0; k <= grp.count; ++k) {
      for (double r : grid) {
        const MoeGroup::TouchView v = grp.touch(r);
        ok = ok && near(v.bytes(k), exact(k, r, 0), 1e-9) && near(v.experts(k), exact(k, r, 1), 1e-9) &&
             near(v.all_hit(k), exact(k, r, 2), 1e-9) && v.bytes(k) == grp.touched_suffix_bytes(k, r);
      }
      for (double r : off_grid) ok = ok && near(grp.p_all_hit(k, r), exact(k, r, 2), 1e-9);
    }
    return ok;
  };
  check(all_exact(), "touch columns: the closed form at every k, on the grid and (the cliff) off it");
  std::vector<double> heat(size_t(idx.object_count()), 0.0);
  for (size_t o = 0; o < heat.size(); ++o) heat[o] = 1.0 + double(o * 7 % 5);  // another order, other shares
  idx.reorder(&heat, nullptr, SingleGpuIds::kDevice);
  check(idx.last_reorder_rebuilt() == 1, "new heat rebuilds the group's tables");
  check(all_exact(), "after the reorder the columns are filled again from the new shares");
}

// TreeIndex::reorder sorts from the group's previous order (by insertion, by a full sort past its budget): either way
// every group ends in the documented order, (share + bonus) per byte descending, then on the device, then object id.
void test_reorder_order() {
  SyntheticModelSpec spec = small_model();
  spec.experts = 64;
  TreeIndex idx = TreeIndex::synthetic(spec);
  const size_t n = size_t(idx.object_count());
  std::vector<double> heat(n), bonus(n, 0.0);
  std::vector<CopySet> cs(n, bits({SingleGpuIds::kHostPinned}));
  Lcg rng{42};
  for (size_t o = 0; o < n; ++o) heat[o] = 1.0 / std::pow(double(1 + o % 64), 0.8);
  auto ordered = [&] {
    const CopySet dev = bits({SingleGpuIds::kDevice});
    bool ok = true;
    for (const MoeGroup& g : idx.tree().groups) {
      for (int j = 1; j < g.count; ++j) {
        const ExpertEntry& a = idx.tree().experts[size_t(g.first + j - 1)];
        const ExpertEntry& e = idx.tree().experts[size_t(g.first + j)];
        const double da = (a.share + a.sort_bonus) / double(a.bytes), de = (e.share + e.sort_bonus) / double(e.bytes);
        const bool oa = (cs[size_t(a.obj)] & dev) != 0, oe = (cs[size_t(e.obj)] & dev) != 0;
        ok = ok && (da > de || (da == de && (oa > oe || (oa == oe && a.obj < e.obj))));
      }
    }
    return ok;
  };
  bool all = true;
  for (int round = 0; round < 12; ++round) {
    // Small moves (insertion), a shuffle (the full sort), ties broken by device bits and bonuses.
    const double jitter = round % 4 == 3 ? 10.0 : 0.03;
    for (size_t o = 0; o < n; ++o) heat[o] *= 1.0 + jitter * (rng.next() - 0.5);
    if (round % 3 == 1)
      for (size_t o = 0; o < n; ++o) heat[o] = double(o % 3);  // equal shares: the device bits and ids decide
    for (size_t o = 0; o < n; ++o) {
      cs[o] = rng.next() < 0.3 ? bits({SingleGpuIds::kHostPinned, SingleGpuIds::kDevice}) : bits({SingleGpuIds::kHostPinned});
      bonus[o] = round % 2 ? (rng.next() < 0.1 ? 0.01 : 0.0) : 0.0;
    }
    idx.reorder(&heat, &cs, SingleGpuIds::kDevice, &bonus);
    all = all && ordered();
  }
  check(all, "reorder: the documented order after small moves, shuffles and ties");
}

bool same_plan(const Plan& a, const Plan& b) {
  return a.feasible == b.feasible && a.pass_rows == b.pass_rows && a.slice_rows == b.slice_rows &&
         a.prefetch_depth == b.prefetch_depth && a.stage_ahead == b.stage_ahead && a.total_ms == b.total_ms &&
         a.score_ms == b.score_ms && a.group_resident == b.group_resident && a.group_cold == b.group_cold &&
         a.leaf_place == b.leaf_place && a.pass_copy_sets == b.pass_copy_sets &&
         a.target_copy_sets == b.target_copy_sets && a.object_density == b.object_density &&
         a.density_order == b.density_order && a.evaluated == b.evaluated;
}

// A caller's PlanScratch only lends buffers: plans made with one reused scratch equal fresh plans, request after
// request (in place and streamed, other widths, other copy sets) and across reorders.  The density order lists every
// object worth something held once, densest first.
void test_plan_scratch_and_density_order() {
  TreeIndex idx = TreeIndex::synthetic(small_model());
  const HardwareProbe hw = machine_mapped(4 * kGiB, 60e9);
  RealProbe real = real_for(idx, bits({SingleGpuIds::kHostPinned}), 1536 * kMiB);
  Formula f;
  PlanScratch scratch;
  Lcg rng{7};
  bool same = true, order_ok = true;
  int checked = 0;
  for (int round = 0; round < 3; ++round) {
    std::vector<double> heat(size_t(idx.object_count()));
    for (double& h : heat) h = 0.1 + rng.next();
    idx.reorder(&heat, &real.copy_sets, SingleGpuIds::kDevice);
    for (int rows : {1, 5, 128, 4096}) {
      RequestShape req;
      req.rows = rows;
      req.max_ctx = 40960;
      req.max_slice_rows = 512;
      req.next_expected_rows = rows <= 5 ? rows : 1;
      req.graph_reuse_hint = rows <= 5 ? 64 : 1;
      const Plan fresh = plan(idx, hw, real, f, req);
      const Plan reused = plan(idx, hw, real, f, req, &scratch);
      same = same && same_plan(fresh, reused);
      ++checked;
      std::vector<int> seen(size_t(idx.object_count()), 0);
      for (size_t i = 0; i < reused.density_order.size(); ++i) {
        const int o = reused.density_order[i];
        ++seen[size_t(o)];
        if (i) order_ok = order_ok && reused.object_density[size_t(o)] <= reused.object_density[size_t(reused.density_order[i - 1])];
      }
      for (size_t o = 0; o < seen.size(); ++o)
        order_ok = order_ok && seen[o] == (reused.object_density[o] > 0.0 ? 1 : 0);
      if (round == 0 && rows == 5) {  // later rounds start from another layout (searched, not the fast path)
        apply_plan(real, reused);
        real.active_layout_valid = false;
      }
    }
  }
  check(checked == 12 && same, "a reused PlanScratch plans exactly as a fresh one");
  check(order_ok, "density_order: every object worth something held, once, densest first");
}

}  // namespace

// ---- 9. the pinned budget: cold weights past it spill to pageable memory and are staged when read ----

// A wide step whose widest slice's scratch leaves fewer weights resident: unconstrained, the planner takes the widest
// slice (fewer launches, its streaming hidden behind compute).  Under a pinned budget below that slice's cold host
// copies, the excess spills to pageable memory and every read of it is staged at the slower staging rate: the planner
// prices it, and takes the narrower slice whose cold set fits pinned memory.
void test_pinned_spill_steers_width() {
  SyntheticModelSpec s;
  s.layers = 8;
  s.experts = 64;
  s.expert_bytes = 16 * kMiB;  // 8 GiB of experts
  s.embed_bytes = s.head_bytes = 64 * kMiB;
  s.hidden = 4096;
  const TreeIndex idx = TreeIndex::synthetic(s);
  const HardwareProbe hw = machine(16 * kGiB);
  Formula f;
  f.single_copy_experts = true;
  RequestShape req;
  req.rows = 16384;
  req.max_ctx = 16384;
  req.next_expected_rows = 0;
  req.graph_reuse_hint = 1;
  req.allowed_shapes = {PassShape{16384, 16384}, PassShape{16384, 2048}};
  req.cold_modes = uint8_t(1u << unsigned(ColdMode::kStreamed));
  const uint64_t vram = 6 * kGiB;
  RealProbe open = real_for(idx, bits({SingleGpuIds::kHostPinned}), vram);
  open.host_memory = {};  // no host report: nothing spills
  auto only = [&](const RealProbe& r, int slice) {
    RequestShape q = req;
    q.allowed_shapes = {PassShape{16384, slice}};
    return plan(idx, hw, r, f, q);
  };
  const Plan wide_open = only(open, 16384), narrow_open = only(open, 2048);
  const Plan best_open = plan(idx, hw, open, f, req);
  check(wide_open.feasible && narrow_open.feasible && wide_open.spill_bytes == 0 && best_open.slice_rows == 16384 &&
            wide_open.pools[0].resident_bytes < narrow_open.pools[0].resident_bytes,
        fmt("no host report: the widest slice (%.2f ms) over the narrow one (%.2f ms), fewer residents",
            wide_open.total_ms, narrow_open.total_ms));
  // The pinned budget holds the narrow slice's cold host copies, not the wide one's.
  const uint64_t all = idx.physical_weight_bytes();
  const uint64_t cold_wide = all - wide_open.pools[0].resident_bytes, cold_narrow = all - narrow_open.pools[0].resident_bytes;
  RealProbe capped = real_for(idx, bits({SingleGpuIds::kHostPinned}), vram);
  capped.host_memory.pin_limit_bytes = cold_narrow + (cold_wide - cold_narrow) / 4;
  const Plan wide_cap = only(capped, 16384), narrow_cap = only(capped, 2048);
  const Plan best_cap = plan(idx, hw, capped, f, req);
  check(wide_cap.feasible && wide_cap.spill_cold_bytes > 0 && wide_cap.total_ms > wide_open.total_ms,
        fmt("capped: the wide slice's cold copies spill and stage slower (%.2f -> %.2f ms)", wide_open.total_ms,
            wide_cap.total_ms));
  check(narrow_cap.feasible && narrow_cap.spill_cold_bytes == 0 && best_cap.slice_rows == 2048 &&
            best_cap.spill_cold_bytes == 0,
        fmt("capped: the planner takes the narrow slice whose cold set fits pinned memory (%.2f vs %.2f ms)",
            narrow_cap.total_ms, wide_cap.total_ms));
}

int main() {
  test_space_inequalities();
  test_compute_and_calibration();
  test_worked_example();
  test_three_clocks();
  test_loop_dedupe();
  test_rows_spectrum();
  test_crossover();
  test_hetero_multi_gpu();
  test_qwen_scale();
  test_touch_tables();
  test_leaf_reads();
  test_cold_mode_crossover();
  test_move_hysteresis();
  test_touch_columns_follow_reorder();
  test_reorder_order();
  test_plan_scratch_and_density_order();
  test_pinned_spill_steers_width();
  return flyx::test::finish("tree_planner_test");
}
