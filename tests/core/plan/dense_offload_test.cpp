// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Overflow dense weights (core/plan/dense_offload.h) and the decode layout that places them (pure CPU):
//   - the three continuous prices T_host_read(R), T_streamed(R), T_cpu(R) against their formulas at many R;
//   - the chooser at both extreme hardware ratios (a slow link beside a wide CPU keeps the CPU ahead at 8 rows; a fast
//     link beside a slow CPU keeps the GPU ahead at 1 row) and an intermediate crossover found by scanning R, never a
//     row threshold;
//   - Gate 4: an automatic choice runs a dense MLP on the CPU only with bit-exact evidence; a forced one with any CPU dot;
//   - pageable copies are always streamed, and the ring's round prices exactly the serial sum with no copy beside it;
//   - the decode dense ring's two slots: a copy runs beside what runs from the start of the object before it, never
//     beside an in-place read; every CPU layer's rest rides it, and a full layer streams between CPU layers only where
//     its copy fits beside one;
//   - the output head, read in place at the measured dense rate, outvalues on the device the layers whose MLPs the CPU
//     runs (an 8 GB card's plain decode keeps it resident);
//   - a drafter's parts the rounds of a layout do not read (draft share 0) leave the device for the CPU layers' ring
//     before a layer does;
//   - a move between the decode layouts prepared for a drafter's rounds and the others' pays for laying out the MLPs
//     it puts on the CPU (UnifiedPlanner::prepare_decode_layouts with the CPU's MLP fits);
//   - the sessions decoding together weighed on layouts solved for them (UnifiedPlanner::weigh_decode_layouts): both
//     layouts rated for the sessions measured, a loss kept until it pays the move or one session decodes alone;
//   - a prompt shorter than the first wide shape prefills on the decode layout, streaming in a pass wider than a round
//     the dense layers the decode reads in place, and reading them in place in a pass of a round's rows; either gives
//     up the layers its arena needs to leave the decode's slots in place;
//   - UnifiedPlanner::solve_decode_layout on a 30B dense model (64 layers, 18 GB Q4_K-sized and 12 GB IQ3_XXS-sized):
//     8 GB VRAM + 16 GB RAM (7 GB pinned) fits only by streaming pageable dense layers; 8 GB + 32 GB (13 GB pinned)
//     streams over a fast H2D link and keeps reading in place where the link gives the copy no edge; a 16 GB card
//     holding a 12 GB model keeps every layer on the device; a measured dense read below the link's mapped rate
//     prices the in-place reads and streams; the same model and machine put dense MLPs on the CPU
//     for 1-row rounds and stream them for 8-row verify rounds.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/dense_offload.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/pageable_stage.h"
#include "core/plan/pool_layout.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_types.h"
#include "models/common/model_tree_builder.h"
#include "tests/common/check.h"
#include "tests/common/layer_workspaces.h"

using namespace flyx;
using namespace flyx::plan;
using flyx::test::check;
using interfaces::KvCache;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::ResourceManifest;
namespace op_sizing = interfaces::op_sizing;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr double kInf = std::numeric_limits<double>::infinity();

bool near(double a, double b, double rel = 1e-12) {
  return std::fabs(a - b) <= rel * std::max({1.0, std::fabs(a), std::fabs(b)});
}

// A machine: link rates in GB/s, the CPU's bandwidth (GB/s) and FLOP ceiling (GFLOP/s), Gate 4 evidence.
HardwareSpeeds machine(double h2d_gbs, double mapped_gbs, double cpu_gbs, double cpu_gflops, bool bit_exact = true) {
  HardwareSpeeds s = HardwareSpeeds::conservative_defaults();
  s.pcie_h2d_bytes_per_ms = h2d_gbs * 1e6;
  s.pcie_d2h_bytes_per_ms = h2d_gbs * 1e6;
  s.host_read_bytes_per_ms = mapped_gbs * 1e6;
  s.stage_bytes_per_ms = 12.0e6;
  s.decode_copy_bytes_per_ms = 18.0e6;
  s.gpu_hbm_bytes_per_ms = 600.0e6;
  s.gpu_compute_flops_per_ms = 120.0e9;
  s.gemm_anchors = {ComputeAnchor{1, 2.0e9}, ComputeAnchor{8, 14.0e9}, ComputeAnchor{64, 60.0e9},
                    ComputeAnchor{512, 110.0e9}};
  s.cpu_cold_bytes_per_ms = cpu_gbs * 1e6;
  s.cpu_cold_flops_per_ms = cpu_gflops * 1e6;
  s.cpu_cold_bit_exact_with_gpu = bit_exact;
  return s;
}

// One 30B-class dense layer: 280 MB, of which the MLP 190 MB (hidden 5120, inter 17408).
DenseOffloadObject layer_object(int id, int layer, bool bit_exact = true) {
  DenseOffloadObject o;
  o.id = id;
  o.bytes = 280 * kMiB;
  o.visits = 1;
  o.flops_per_row = 2.0 * 5120.0 * (3.0 * 17408.0 + 4.0 * 5120.0);
  o.cpu.physical_layer = layer;
  o.cpu.mlp_bytes = 190 * kMiB;
  o.cpu.mlp_flops_per_row = 2.0 * 5120.0 * 3.0 * 17408.0;
  o.cpu.hidden = 5120;
  o.cpu.executable = true;
  o.cpu.bit_exact = bit_exact;
  return o;
}

// The dense MLP the CPU runs, priced by the widths the backend measured: at each width its weights' bytes at that
// width's rate, linear in rows between two widths and past the widest along the last two, the level set by the one-row
// rate the machine runs at; the facts' widths start at one row and ascend, and a wider one is never faster.
void test_cpu_price_follows_measured_widths() {
  flyx_plan_facts pf{};
  const int rows[FLYX_DENSE_CPU_WIDTHS] = {1, 8, 16, 32};
  const double gbs[FLYX_DENSE_CPU_WIDTHS] = {92.0, 86.0, 64.0, 34.0};
  for (int k = 0; k < FLYX_DENSE_CPU_WIDTHS; ++k) pf.dense_cpu_rows[k] = rows[k], pf.dense_cpu_read[k] = gbs[k] * 1e9;
  const std::vector<CpuWidthRate> widths = dense_cpu_widths_of(pf);
  check(widths.size() == 4 && widths[0].rows == 1 && widths[3].rows == 32 && near(widths[2].bytes_per_ms, 64.0e6),
        "the facts' widths, in bytes per ms");
  {
    flyx_plan_facts bad = pf;
    bad.dense_cpu_read[2] = 90.0e9;
    const std::vector<CpuWidthRate> held = dense_cpu_widths_of(bad);
    check(held.size() == 4 && near(held[2].bytes_per_ms, 86.0e6), "a width timed faster than a narrower one: its rate");
    bad = pf;
    bad.dense_cpu_rows[0] = 2;
    check(dense_cpu_widths_of(bad).empty(), "widths that do not start at one row: none");
    bad = pf;
    bad.dense_cpu_rows[2] = 8;
    check(dense_cpu_widths_of(bad).empty(), "widths that do not ascend: none");
    bad = flyx_plan_facts{};
    bad.dense_cpu_rows[0] = 1, bad.dense_cpu_read[0] = 92.0e9;
    check(dense_cpu_widths_of(bad).empty() && dense_cpu_widths_of(flyx_plan_facts{}).empty(),
          "one width or none: none");
  }

  HardwareSpeeds sp = machine(25.0, 20.0, 60.0, 400.0);
  sp.cpu_cold_bytes_per_ms = 92.0e6;
  const uint64_t bytes = 224 * kMiB, handoff = 2ull * 16ull * 5120ull * 4ull;
  const double hand = sp.price_host_compute_ms(bytes, handoff) - double(bytes) / sp.cpu_cold_bytes_per_ms;
  const double roofline16 = sp.price_dense_cpu_mlp_ms(bytes, handoff, 16, 6.0 * 5120.0 * 17408.0);
  check(near(roofline16, sp.price_host_compute_ms(bytes, handoff, 16.0 * 6.0 * 5120.0 * 17408.0)),
        "no widths: the roofline");
  sp.dense_cpu_widths = widths;
  const auto at = [&](int r) { return sp.price_dense_cpu_mlp_ms(bytes, handoff, r, 6.0 * 5120.0 * 17408.0) - hand; };
  for (int k = 0; k < FLYX_DENSE_CPU_WIDTHS; ++k)
    check(near(at(rows[k]), double(bytes) / (gbs[k] * 1e6), 1e-9),
          "a measured width: its rate at " + std::to_string(rows[k]));
  check(near(at(12), 0.5 * (at(8) + at(16)), 1e-9), "between two widths: linear in rows");
  check(near(at(64), at(32) + 2.0 * (at(32) - at(16)), 1e-9), "past the widest: along the last two");
  check(at(16) < 2.0 * at(8), "sixteen rows cost less than twice eight (the M=8 roofline's price)");
  sp.cpu_cold_bytes_per_ms = 46.0e6;
  check(near(at(16), 2.0 * double(bytes) / (gbs[2] * 1e6), 1e-9),
        "the one-row rate the machine runs at sets the level");
}

void test_prices_follow_formulas() {
  const HardwareSpeeds sp = machine(25.0, 20.0, 60.0, 400.0);
  const DenseRates r = DenseRates::of(sp);
  const DenseOffloadObject o = layer_object(0, 0);
  for (int R : {1, 2, 3, 5, 8, 13, 64, 512, 4096}) {
    const DensePathPrice p = price_dense_paths(o, R, sp, r);
    const double gf = sp.effective_flops_per_ms(R);
    const double gpu = std::max(double(o.bytes) / r.hbm_bytes_per_ms, double(R) * o.flops_per_row / gf);
    const double hr = std::max(double(o.bytes) / r.mapped_bytes_per_ms, double(R) * o.flops_per_row / gf);
    const uint64_t handoff = 2ull * uint64_t(R) * 5120ull * 4ull;
    const double cpu = sp.price_host_compute_ms(o.cpu.mlp_bytes, handoff, double(R) * o.cpu.mlp_flops_per_row) +
                       std::max(double(o.bytes - o.cpu.mlp_bytes) / r.hbm_bytes_per_ms,
                                double(R) * (o.flops_per_row - o.cpu.mlp_flops_per_row) / gf);
    check(near(p.gpu_ms, gpu), "T_gpu(R) = max(bytes / hbm, flops(R) / gpu_flops(R)) at R=" + std::to_string(R));
    check(near(p.host_read_ms, hr), "T_host_read(R) = max(bytes / host_read, T_gpu flops) at R=" + std::to_string(R));
    check(near(p.cpu_ms, cpu), "T_cpu(R) = CPU roofline + handoff + the rest from device memory at R=" +
                                   std::to_string(R));
    check(near(p.rest_dma_ms, double(o.bytes - o.cpu.mlp_bytes) / r.h2d_bytes_per_ms), "the rest's copy: rest / h2d");
    check(near(p.dma_ms, double(o.bytes) / r.h2d_bytes_per_ms) && p.stage_ms == 0.0,
          "a pinned streamed object's copy: bytes / h2d, no staging");
    check(p.streamed_copy_ms() == p.dma_ms, "a pinned streamed object lands in the time of its DMA");
  }
  DenseOffloadObject pg = o;
  pg.pageable = true;
  const DensePathPrice pp = price_dense_paths(pg, 1, sp, r);
  check(pp.host_read_ms == kInf && pp.cpu_ms == kInf, "a pageable copy is never read in place nor by the CPU");
  check(near(pp.stage_ms, double(o.bytes) / r.stage_bytes_per_ms) &&
            pp.streamed_copy_ms() == std::max(pp.dma_ms, pp.stage_ms),
        "a pageable copy lands in the slower of its staging and its DMA");
  // CPU cost rises with R (FLOP ceiling), the link costs of reading in place and streaming do not until the GEMM
  // binds: the formulas alone make the crossover.
  double prev = 0.0;
  for (int R = 1; R <= 256; R *= 2) {
    const double c = price_dense_paths(o, R, sp, r).cpu_ms;
    check(c >= prev, "T_cpu(R) is non-decreasing in R");
    prev = c;
  }
}

// The decode dense ring's round: with no copy the serial sum, bit for bit; a slot's copies follow its reads, the link
// takes them in turn beside what runs, and a piece stalls by what is left of the copies up to its own.
void test_ring_round() {
  std::vector<DenseRingPiece> plain;
  for (double v : {0.1, 0.30000000000000004, 1e-17, 2.5, 0.7}) plain.push_back({v});
  double sum = 0.0;
  for (const DenseRingPiece& p : plain) sum += p.serial_ms;
  check(dense_ring_round(plain).ms == sum && dense_ring_round(plain).cuts == 0,
        "no copy: the round is the serial sum, bit for bit, in one launch");
  // Two layers of a 0.5 ms lead (a 3 ms copy) and a 2 ms rest (4 ms), 1 ms of other work before each.  A's lead lands
  // 2 ms after the first work, its rest 3.5 ms after the lead ran; B's lead is copied from A's rest on and lands just
  // as B starts, B's rest from the work between them on, 3.5 ms short.
  const std::vector<DenseRingPiece> two = {{1.0}, {0.5, 3.0, 0}, {2.0, 4.0, 1}, {1.0}, {0.5, 3.0, 0}, {2.0, 4.0, 1}};
  const double work = 1.0 + 0.5 + 2.0 + 1.0 + 0.5 + 2.0;
  check(near(dense_ring_round(two).ms, work + 2.0 + 3.5 + 0.0 + 3.5), "a slot is filled again once its part is read");
  check(dense_ring_round(two).cuts == 5, "a launch for each part, and one where a slot is free for a later part");
  std::vector<DenseRingPiece> held = two;
  held[3].holds_link = true;
  check(near(dense_ring_round(held).ms, work + 2.0 + 3.5 + 1.0 + 3.5),
        "no copy advances beside a piece reading in place over the link");
  // An MLP on the CPU between two leads: the copy runs beside it, and the launch after it is the next lead's.
  const std::vector<DenseRingPiece> cpu = {{1.0}, {0.5, 1.0, 0}, {3.0, -1.0, 1, false, true}, {0.5, 2.0, 0}, {1.0}};
  check(near(dense_ring_round(cpu).ms, 1.0 + 0.5 + 3.0 + 0.5 + 1.0) && dense_ring_round(cpu).cuts == 2,
        "a copy runs beside an MLP on the CPU, which is no launch");
}

// A layer's lead and rest take a slot each; layers of one part take the slots in turn, each the room of its largest.
void test_ring_slots() {
  const auto is = [](const RingSlots::Parts& p, uint64_t lead, uint64_t rest) {
    return p.bytes[0] == lead && p.bytes[1] == rest;
  };
  RingSlots cut;
  check(is(cut.take(1000, 300), 300, 700) && is(cut.take(900, 400), 400, 500) && cut.bytes() == 512 + 768,
        "layers cut in two: a slot for the largest lead, one for the largest rest");
  RingSlots whole;
  check(is(whole.take(1000, 0), 1000, 0) && whole.bytes() == 1024, "one layer of one part: the room of that layer");
  check(is(whole.take(500, 0), 0, 500) && is(whole.take(700, 0), 700, 0) && whole.bytes() == 1024 + 512,
        "layers of one part take the slots in turn");
  check(is(whole.take(1000, 300), 300, 700) && is(whole.take(600, 0), 600, 0) && is(whole.take(0, 0), 0, 0) &&
            is(whole.take(600, 0), 0, 600),
        "a layer of one part goes where the one before it does not end");
}

DenseChoice choose_one(const HardwareSpeeds& sp, int R, int n = 8, bool bit_exact = true, bool streaming = true,
                       bool force = false, bool allow_auto = true) {
  DenseChoiceRequest req;
  for (int i = 0; i < n; ++i) req.objects.push_back(layer_object(i, i, bit_exact));
  req.rows = R;
  req.base_serial_ms = 2.0;
  req.streaming_allowed = streaming;
  req.arena_cost_ms = 0.5;
  req.allow_auto_cpu = allow_auto;
  req.force_cpu = force;
  return choose_dense_paths(req, sp);
}

int count_path(const DenseChoice& c, DensePath p) { return int(std::count(c.path.begin(), c.path.end(), p)); }

void test_extreme_ratios_and_crossover() {
  // A slow link (Thunderbolt / PCIe 3.0 x4: 3 GB/s) beside a wide AVX-512 CPU on DDR5 (80 GB/s, 2 TFLOP/s): the CPU
  // stays ahead even for 8-row verify rounds.
  const HardwareSpeeds slow_link = machine(3.0, 2.5, 80.0, 2000.0);
  for (int R : {1, 8}) {
    const DenseChoice c = choose_one(slow_link, R);
    check(count_path(c, DensePath::cpu) == 8, "slow link + wide CPU: every overflow MLP on the CPU at R=" +
                                                  std::to_string(R));
  }
  // PCIe 5.0 x16 (50 GB/s) beside a slow DDR4 CPU (12 GB/s, 50 GFLOP/s): the GPU wins even for 1-row rounds.
  const HardwareSpeeds fast_link = machine(50.0, 40.0, 12.0, 50.0);
  for (int R : {1, 8, 512}) {
    const DenseChoice c = choose_one(fast_link, R);
    check(count_path(c, DensePath::cpu) == 0, "fast link + slow CPU: no MLP on the CPU at R=" + std::to_string(R));
  }
  // Intermediate: a 7 GB/s link beside 60 GB/s DDR5 and 60 GFLOP/s.  Scan R: the CPU wins at small R, the GPU from
  // some R* on, and never back (no row count decides it: the scan finds where the formulas cross).
  const HardwareSpeeds mid = machine(7.0, 6.0, 60.0, 60.0);
  int crossover = -1;
  bool cpu_before = true;
  for (int R = 1; R <= 64; ++R) {
    const DenseChoice c = choose_one(mid, R);
    const bool cpu = count_path(c, DensePath::cpu) > 0;
    if (!cpu && crossover < 0) crossover = R;
    if (crossover > 0) check(!cpu, "past the crossover the GPU keeps winning at R=" + std::to_string(R));
    if (R == 1) cpu_before = cpu;
  }
  check(cpu_before, "intermediate machine: the CPU wins 1-row rounds");
  check(crossover > 1 && crossover <= 64, "intermediate machine: a crossover R* exists in (1, 64]");
  std::printf("intermediate machine crossover: CPU through R=%d, GPU from R=%d\n", crossover - 1, crossover);
  // The same objects and machine at prefill width: streamed (the link carries the bytes once, whatever the rows).
  const DenseChoice wide = choose_one(mid, 512);
  check(count_path(wide, DensePath::cpu) == 0 && wide.any_streamed, "512 rows: streamed, never the CPU");
  // Moving the link rate alone moves the crossover the right way.
  const HardwareSpeeds slower = machine(3.5, 3.0, 60.0, 60.0);
  int crossover_slow = -1;
  for (int R = 1; R <= 128 && crossover_slow < 0; ++R)
    if (count_path(choose_one(slower, R), DensePath::cpu) == 0) crossover_slow = R;
  check(crossover_slow < 0 || crossover_slow > crossover, "a slower link keeps the CPU ahead to more rows");
}

void test_gate4() {
  const HardwareSpeeds slow_link = machine(3.0, 2.5, 80.0, 2000.0);
  check(count_path(choose_one(slow_link, 1, 8, /*bit_exact=*/false), DensePath::cpu) == 0,
        "auto: no bit-exact evidence for the layer, no CPU MLP");
  HardwareSpeeds no_global = slow_link;
  no_global.cpu_cold_bit_exact_with_gpu = false;
  check(count_path(choose_one(no_global, 1), DensePath::cpu) == 0, "auto: no global Gate 4 evidence, no CPU MLP");
  check(count_path(choose_one(slow_link, 1, 8, true, true, false, /*allow_auto=*/false), DensePath::cpu) == 0,
        "auto host compute off: no CPU MLP");
  const HardwareSpeeds fast_link = machine(50.0, 40.0, 12.0, 50.0, /*bit_exact=*/false);
  check(count_path(choose_one(fast_link, 1, 8, /*bit_exact=*/false, true, /*force=*/true), DensePath::cpu) == 8,
        "forced: every executable MLP on the CPU, evidence or not, cheaper or not");
  DenseChoiceRequest req;
  DenseOffloadObject none = layer_object(0, 0);
  none.cpu.executable = false;
  req.objects = {none};
  req.force_cpu = true;
  req.streaming_allowed = true;
  check(choose_dense_paths(req, fast_link).path[0] != DensePath::cpu, "forced: a layer with no CPU dot stays on the GPU");
}

// The round a choice prices: its objects' pieces in order (none of them with other work before it), then `tail`.
double ring_round_of(const DenseChoice& c, const std::vector<DenseOffloadObject>& objects, const HardwareSpeeds& sp,
                     double tail) {
  const DenseRates r = DenseRates::of(sp);
  std::vector<DenseRingPiece> pieces;
  RingSlots slots;
  for (size_t i = 0; i < objects.size(); ++i) {
    const DenseOffloadObject& o = objects[i];
    const DensePathPrice p = price_dense_paths(o, 1, sp, r);
    if (c.path[i] == DensePath::streamed)
      add_ring_layer(&pieces, slots.take(o.bytes, o.lead_bytes), p.streamed_copy_ms(), p.gpu_ms, 0.0, false);
    else if (c.path[i] == DensePath::cpu)
      add_ring_layer(&pieces, slots.take(o.bytes - o.cpu.mlp_bytes, o.lead_bytes), p.rest_dma_ms, p.cpu_ms,
                     p.cpu_mlp_ms, false);
    else
      pieces.push_back({.serial_ms = p.host_read_ms, .holds_link = true});
  }
  pieces.push_back({tail});
  return dense_ring_round(pieces).ms;
}

void test_cpu_rests_ride_the_ring() {
  // A CPU wide enough for the MLPs beside a 25 GB/s link: a whole layer's copy (11.7 ms) outlasts a CPU layer's
  // time, so nothing streams; every rest rides the ring, read from device memory rather than in place.
  const HardwareSpeeds pcie4 = machine(25.0, 20.0, 60.0, 400.0);
  DenseChoiceRequest req;
  for (int i = 0; i < 8; ++i) req.objects.push_back(layer_object(i, i));
  req.rows = 1;
  req.base_serial_ms = 2.0;
  req.streaming_allowed = true;
  req.arena_cost_ms = 0.5;
  req.rest_ring_cost_ms = 0.1;
  req.allow_auto_cpu = true;
  const DenseChoice c = choose_dense_paths(req, pcie4);
  check(count_path(c, DensePath::cpu) == 8, "a copy outlasting a CPU layer: every MLP on the CPU, nothing streamed");
  check(near(c.round_ms, ring_round_of(c, req.objects, pcie4, 2.0) + req.rest_ring_cost_ms),
        "the round: the CPU layers with their rests' copies, the ring's room for the rests");
  const DenseRates r = DenseRates::of(pcie4);
  const DensePathPrice p = price_dense_paths(req.objects[0], 1, pcie4, r);
  const double rest = double(req.objects[0].bytes - req.objects[0].cpu.mlp_bytes);
  const double in_place = p.cpu_ms - rest / r.hbm_bytes_per_ms + rest / r.mapped_bytes_per_ms;
  check(c.round_ms < req.base_serial_ms + 8.0 * in_place, "and beats reading every CPU layer's rest in place");

  // A 50 GB/s link beside a narrower CPU: a layer's copy (5.9 ms) fits beside a CPU layer (6.6 ms), so every other
  // layer streams between CPU layers, each copy beside a CPU layer.
  const HardwareSpeeds pcie5 = machine(50.0, 40.0, 30.0, 400.0);
  const DenseChoice alt = choose_dense_paths(req, pcie5);
  bool alternates = count_path(alt, DensePath::streamed) == 4 && count_path(alt, DensePath::cpu) == 4;
  for (size_t i = 1; i < alt.path.size(); ++i) alternates = alternates && alt.path[i] != alt.path[i - 1];
  check(alternates, "a copy fitting beside a CPU layer: streamed and CPU layers alternate");
  check(near(alt.round_ms, ring_round_of(alt, req.objects, pcie5, 2.0) + req.arena_cost_ms),
        "the round: the ring's timeline and its room for a whole layer");
  DenseChoiceRequest no_stream = req;
  no_stream.streaming_allowed = false;
  const DenseChoice cpu_only = choose_dense_paths(no_stream, pcie5);
  DenseChoiceRequest all = req;
  all.force_streamed = true;
  const DenseChoice streamed = choose_dense_paths(all, pcie5);
  check(count_path(cpu_only, DensePath::cpu) == 8 && count_path(streamed, DensePath::streamed) == 8 &&
            alt.round_ms < cpu_only.round_ms && alt.round_ms < streamed.round_ms,
        "alternating beats every layer on the CPU and every layer streamed");

  // Forced onto the CPU beside a pageable layer: both rests ride, the larger one's too (the ring's slots are the
  // largest of what they carry).
  DenseChoiceRequest forced;
  DenseOffloadObject big = layer_object(0, 0);
  big.bytes = 2048 * kMiB;
  DenseOffloadObject pg = layer_object(2, 2);
  pg.pageable = true;
  forced.objects = {big, layer_object(1, 1), pg};
  forced.rows = 1;
  forced.base_serial_ms = 2.0;
  forced.streaming_allowed = true;
  forced.arena_cost_ms = 0.5;
  forced.force_cpu = true;
  const DenseChoice f = choose_dense_paths(forced, pcie4);
  check(f.path[0] == DensePath::cpu && f.path[1] == DensePath::cpu && f.path[2] == DensePath::streamed,
        "forced: both MLPs on the CPU, the pageable layer streamed");
  check(near(f.round_ms, ring_round_of(f, forced.objects, pcie4, 2.0) + forced.arena_cost_ms),
        "both rests ride the ring beside the pageable layer's copy");
}

void test_pageable_and_streaming() {
  const HardwareSpeeds sp = machine(25.0, 20.0, 60.0, 60.0);
  DenseChoiceRequest req;
  for (int i = 0; i < 4; ++i) req.objects.push_back(layer_object(i, i));
  req.objects[1].pageable = true;
  req.objects[3].pageable = true;
  req.rows = 1;
  req.base_serial_ms = 1.0;
  req.allow_auto_cpu = true;
  req.streaming_allowed = false;
  check(!std::isfinite(choose_dense_paths(req, sp).round_ms), "pageable dense copies without streamed rounds: no plan");
  req.streaming_allowed = true;
  const DenseChoice c = choose_dense_paths(req, sp);
  check(c.path[1] == DensePath::streamed && c.path[3] == DensePath::streamed, "every pageable dense copy is streamed");
  check(std::isfinite(c.round_ms) && c.any_streamed && !std::isfinite(c.host_read_round_ms),
        "the streamed choice prices; reading in place cannot");
  // A link where the copy has no edge over reading in place and an arena that costs: nothing pinned is streamed.
  const HardwareSpeeds even = machine(20.0, 20.0, 1.0, 1.0, false);
  DenseChoiceRequest pinned;
  for (int i = 0; i < 4; ++i) pinned.objects.push_back(layer_object(i, i, false));
  pinned.base_serial_ms = 0.01;
  pinned.streaming_allowed = true;
  pinned.arena_cost_ms = 50.0;
  const DenseChoice keep = choose_dense_paths(pinned, even);
  check(count_path(keep, DensePath::host_read) == 4 && near(keep.round_ms, keep.host_read_round_ms),
        "an even link and a costly arena: read in place");
  // A copy lane twice the in-place rate with other work between the layers to hide under: the streams win.
  const HardwareSpeeds fast_dma = machine(26.0, 13.0, 1.0, 1.0, false);
  pinned.base_serial_ms = 40.0;
  for (DenseOffloadObject& o : pinned.objects) o.serial_before_ms = 10.0;
  pinned.arena_cost_ms = 0.5;
  const DenseChoice stream = choose_dense_paths(pinned, fast_dma);
  check(stream.any_streamed && stream.round_ms < stream.host_read_round_ms,
        "a fast DMA link hides streamed layers under the round's work");
}

// ---- the decode layout on a 30B dense model ----

struct DenseModel {
  int layers = 64;
  uint64_t layer_bytes = 280 * kMiB;  // 64 x 280 MiB = 17.5 GiB (Q4_K / NVFP4-sized); 180 MiB: IQ3_XXS-sized
  uint64_t embed_bytes = 600 * kMiB;
  uint64_t head_bytes = 600 * kMiB;
  int hidden = 5120;
  int inter = 17408;
  int n_heads = 40;
  int n_kv = 8;
  int head_dim = 128;
  int vocab = 152064;
  uint64_t mlp_num = 19, mlp_den = 28;  // the MLP's share of a layer's bytes
};

ModuleNode build_dense_tree(const DenseModel& dm) {
  models::common::ModelTreeBuilder tb;
  const int H = dm.hidden;
  ModuleNode root = tb.make_node("dense30b", ModuleKind::model);
  root.dims.hidden = H;
  root.children.push_back(tb.make_embed(H, dm.vocab, dm.embed_bytes));
  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = H;
  const uint64_t mlp = dm.layer_bytes * dm.mlp_num / dm.mlp_den, attn = dm.layer_bytes - mlp;
  for (int p = 0; p < dm.layers; ++p) {
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = H;
    ModuleNode a = tb.make_node(lp + ".attn", ModuleKind::attention, p);
    a.dims.hidden = H;
    KvCache kv{};
    kv.n_kv = dm.n_kv;
    kv.head_dim = dm.head_dim;
    models::common::ModelTreeBuilder::add_kv_states(a, kv, /*attach_rebuildable_draft_2bit=*/false);
    models::common::ModelTreeBuilder::add_dense_weights(a, lp + " attn", attn);
    ModuleNode f = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
    f.dims.hidden = H;
    models::common::ModelTreeBuilder::add_dense_weights(f, lp + " mlp", mlp);
    layer.children.push_back(std::move(a));
    layer.children.push_back(std::move(f));
    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));
  root.children.push_back(tb.make_head(H, dm.vocab, dm.head_bytes, /*tied=*/false));
  return root;
}

struct DenseRig {
  ModuleNode tree;
  HardwareSpeeds hw;
  PlanRequest req;
  DenseRig(const DenseModel& dm, const HardwareSpeeds& speeds) : tree(build_dense_tree(dm)), hw(speeds) {
    req.speeds = &hw;
    // The MLP's rows (gate, up, their product), the attention's and the 8-bit split sums.
    const uint64_t row = 4 * (3 * uint64_t(dm.inter) + 3 * uint64_t(dm.n_heads) * dm.head_dim);
    req.build_manifest = [this, row](const ManifestRequest& mr) {
      ResourceManifest m = models::common::generate_tree_manifest(tree, mr, {}).manifest;
      test::state_layer_workspaces(&m, 24 * kMiB, row);
      return m;
    };
    req.estimate_step_work = [](const ResourceManifest& m, int s, int rows, int64_t ctx) {
      StepWorkEstimate w = estimate_manifest_step_work(m, s, ctx);
      (void)rows;
      return w;
    };
    req.state.max_prefill_rows = 16384;
    req.state.min_shape_rows = 512;
    req.work.max_ctx = 8192;
    req.work.session_id = 3;
    req.work.round_width = 0;
    req.work.rows = 1;
    req.work.pos_begin = 2048;
    req.work.is_decode_round = true;
  }
  void budgets(uint64_t device, uint64_t pinned, uint64_t ram) {
    req.state.budgets.device_bytes = device;
    req.state.budgets.pinned_bytes = pinned;
    req.state.budgets.ram_bytes = ram;
  }
  UnifiedPlan solve() {
    UnifiedPlanner planner;
    return planner.solve_decode_layout(req, req.work.post_ctx(), /*use_cache=*/false);
  }
};

struct Census {
  int resident = 0, host_read = 0, streamed = 0, cpu = 0, pageable = 0, pageable_not_streamed = 0;
};

Census census(const UnifiedPlan& p) {
  Census c;
  if (!p.manifest) return c;
  for (const auto& o : p.manifest->objects) {
    if (o.kind != ObjectKind::dense_weights && o.kind != ObjectKind::head_weights) continue;
    const size_t id = size_t(o.id);
    const Keep k = p.walk_plan.keep[id];
    if (k == Keep::resident) ++c.resident;
    if (k == Keep::host_read) ++c.host_read;
    if (k == Keep::streamed) ++c.streamed;
    if (id < p.walk_plan.compute_target.size() && p.walk_plan.compute_target[id] == FLYX_RES_COMPUTE_CPU) ++c.cpu;
    const bool pg = id < p.walk_plan.host_tier.size() && p.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE);
    if (pg && k != Keep::resident) ++c.pageable;
    if (pg && k == Keep::host_read) ++c.pageable_not_streamed;
  }
  return c;
}

// The streamed pieces' StepLists: pulled before the first step or a step ahead, each with an arena offset.
void check_step_lists(const UnifiedPlan& p, const std::string& what) {
  check(p.walk_result.valid, what + ": the decode walk is valid");
  size_t pulls = p.walk_result.pull_before_first.size(), releases = 0;
  for (const StepWalk& s : p.walk_result.steps) {
    pulls += s.pull_for_next.size();
    releases += s.release.size();
  }
  check(pulls > 0 && releases > 0, what + ": streamed dense pieces are pulled and released step by step");
  check(p.walk_plan.pull_ahead >= 1, what + ": pull_ahead >= 1 (double-buffered)");
  check(p.walk_result.stream_arena_bytes > 0, what + ": a streaming arena is held");
  const FlatResourcePlan flat = flatten_resource_plan(*p.manifest, p.walk_result, p.manifest_req, 0, nullptr,
                                                      &p.walk_plan);
  bool offsets = true;
  for (const auto& piece : flat.pull_before_first) offsets = offsets && piece.arena_offset != FLYX_RES_NO_ARENA_OFFSET;
  for (const auto& piece : flat.pieces) {
    (void)piece;
  }
  check(offsets, what + ": every first pull carries a streaming-arena offset");
}

void test_decode_8g16g() {
  DenseModel dm;  // 18 GB-class
  DenseRig rig(dm, machine(25.0, 20.0, 40.0, 200.0));
  rig.budgets(7 * kGiB, 7 * kGiB, 14 * kGiB);
  const UnifiedPlan legacy = rig.solve();
  const bool legacy_fits = legacy.ok && legacy.walk_result.host_peak_bytes <= 7 * kGiB;
  check(!legacy_fits, "8G + 16G, 18 GB dense: without streamed decode the pinned copies pass the 7 GB pinned budget");
  rig.req.state.decode_streamed_weights = true;
  const UnifiedPlan p = rig.solve();
  check(p.ok, "8G + 16G, 18 GB dense: the streamed decode layout solves: " + p.error);
  if (!p.ok) return;
  const Census c = census(p);
  std::printf("8G+16G 18GB: resident %d host_read %d streamed %d pageable %d, held %.2f GiB pinned peak %.2f GiB, "
              "%.2f ms a round\n",
              c.resident, c.host_read, c.streamed, c.pageable, double(p.held_peak_bytes) / double(kGiB),
              double(p.walk_result.host_peak_bytes) / double(kGiB), p.exec_ms);
  check(c.streamed > 0 && c.pageable > 0, "8G + 16G: overflow dense layers spill to pageable memory and stream");
  check(c.pageable_not_streamed == 0, "invariant: no pageable dense copy is read in place (Keep::host_read)");
  check(p.walk_result.host_peak_bytes <= 7 * kGiB, "8G + 16G: the pinned peak fits the pinned budget");
  check(p.held_peak_bytes <= 7 * kGiB, "8G + 16G: the device peak, arena included, fits the device budget");
  check(p.walk_result.host_peak_bytes + p.walk_result.private_pageable_bytes <= 14 * kGiB, "8G + 16G: RAM fits");
  check_step_lists(p, "8G + 16G");
}

void test_decode_8g32g() {
  DenseModel dm;
  // A copy link twice the in-place read rate: streaming pays for its arena.
  DenseRig rig(dm, machine(26.0, 13.0, 40.0, 200.0, false));
  rig.budgets(7 * kGiB, 13 * kGiB, 30 * kGiB);
  const UnifiedPlan legacy = rig.solve();
  check(legacy.ok && legacy.walk_result.host_peak_bytes <= 13 * kGiB, "8G + 32G: the legacy layout fits pinned");
  rig.req.state.decode_streamed_weights = true;
  const UnifiedPlan p = rig.solve();
  check(p.ok, "8G + 32G fast DMA: plan ok: " + p.error);
  const Census c = census(p);
  std::printf("8G+32G fast DMA: resident %d host_read %d streamed %d, %.2f ms a round (legacy %.2f ms)\n", c.resident,
              c.host_read, c.streamed, p.exec_ms, legacy.exec_ms);
  // The arena displaces two residents into a nearly full pinned budget: at most a layer or two spill (and stream).
  check(c.streamed > 0 && c.pageable * 8 <= c.streamed, "8G + 32G, fast DMA: overflow layers stream, mostly pinned");
  check(c.pageable_not_streamed == 0, "8G + 32G: no pageable dense copy is read in place");
  check(p.walk_result.host_peak_bytes <= 13 * kGiB, "8G + 32G: the pinned peak fits the pinned budget");
  std::printf("8G+32G fast DMA: pageable %d, pinned peak %.2f GiB\n", c.pageable,
              double(p.walk_result.host_peak_bytes) / double(kGiB));
  check(p.exec_ms < legacy.exec_ms, "8G + 32G, fast DMA: the streamed layout prices a faster round");
  check_step_lists(p, "8G + 32G");
  // A link where the copy has no edge: the layout stays the legacy one, bit for bit.
  DenseRig even(dm, machine(13.0, 13.0, 40.0, 200.0, false));
  even.budgets(7 * kGiB, 13 * kGiB, 30 * kGiB);
  const UnifiedPlan e0 = even.solve();
  even.req.state.decode_streamed_weights = true;
  const UnifiedPlan e1 = even.solve();
  check(e0.ok && e1.ok && e0.walk_plan.keep == e1.walk_plan.keep && e0.exec_ms == e1.exec_ms &&
            e0.layout_hash == e1.layout_hash,
        "8G + 32G, an even link: the read-in-place layout is kept, identical to the legacy one");
}

// The backend's measured dense read (a round's GEMV on host pages) below the generic mapped rate, as an RTX 5060 Ti
// under Windows reads them (13 GB/s beside a 26 GB/s link): the chooser and the layout's own price both take it, so
// overflow layers stream where the link alone would say no.
void test_measured_dense_rate() {
  HardwareSpeeds sp = machine(26.0, 26.0, 1.0, 1.0, false);
  check(near(DenseRates::of(sp).mapped_bytes_per_ms, 26.0e6), "unmeasured: the mapped read prices dense layers");
  sp.dense_host_read_bytes_per_ms = 13.0e6;
  check(near(DenseRates::of(sp).mapped_bytes_per_ms, 13.0e6), "measured: the GEMV's rate prices dense layers");
  // A measured in-place read holds the link for its whole read, twice a copy's time here: every layer streams.
  DenseChoiceRequest req;
  for (int i = 0; i < 8; ++i) req.objects.push_back(layer_object(i, i, false));
  req.rows = 1;
  req.base_serial_ms = 1.0;
  req.streaming_allowed = true;
  req.arena_held = true;
  const DenseChoice c = choose_dense_paths(req, sp);
  const double link_ms = 8.0 * double(280 * kMiB) / 26.0e6;
  check(count_path(c, DensePath::streamed) == 8, "a slow in-place read holds the link: every layer streams");
  check(c.round_ms >= link_ms * (1.0 - 1e-9) && c.round_ms < 0.6 * c.host_read_round_ms,
        "the streamed round is the copies' link time, about half the in-place reads'");
  // The decode layout: unmeasured, an even link reads most overflow layers in place; measured, they stream, and the
  // layout that reads them in place is priced at the same rate (else it would look twice as fast as it runs).
  DenseModel dm;
  DenseRig even(dm, machine(26.0, 26.0, 40.0, 200.0, false));
  even.budgets(7 * kGiB, 13 * kGiB, 30 * kGiB);
  even.req.state.decode_streamed_weights = true;
  const UnifiedPlan e = even.solve();
  const Census ce = census(e);
  check(e.ok && ce.host_read > 4 * ce.streamed, "unmeasured even link: most overflow layers are read in place");
  HardwareSpeeds measured = machine(26.0, 26.0, 40.0, 200.0, false);
  measured.dense_host_read_bytes_per_ms = 13.0e6;
  DenseRig rig(dm, measured);
  rig.budgets(7 * kGiB, 13 * kGiB, 30 * kGiB);
  const UnifiedPlan in_place = rig.solve();
  rig.req.state.decode_streamed_weights = true;
  const UnifiedPlan p = rig.solve();
  check(in_place.ok && p.ok, "measured dense rate: both layouts solve: " + p.error);
  if (!in_place.ok || !p.ok) return;
  const Census ic = census(in_place), pc = census(p);
  std::printf("measured dense rate 13 GB/s beside a 26 GB/s link: no streaming, %d read in place %.2f ms; streamed %d, "
              "%d read in place, %.2f ms\n",
              ic.host_read, in_place.exec_ms, pc.streamed, pc.host_read, p.exec_ms);
  check(ic.host_read > 0 && in_place.exec_ms > e.exec_ms,
        "measured: in-place reads are priced at the GEMV's rate");
  check(pc.streamed > 0 && p.exec_ms < in_place.exec_ms, "measured: overflow layers stream, a faster round");
  check_step_lists(p, "measured dense rate");
}

void test_decode_16g_identity() {
  DenseModel dm;
  dm.layer_bytes = 180 * kMiB;  // 12 GB-class
  DenseRig rig(dm, machine(25.0, 20.0, 40.0, 200.0));
  rig.budgets(15 * kGiB, 13 * kGiB, 30 * kGiB);
  const UnifiedPlan a = rig.solve();
  rig.req.state.decode_streamed_weights = true;
  rig.req.dense_cpu_fits.push_back({0, 120 * kMiB, 5.3e8, 5120, true, true});
  const UnifiedPlan b = rig.solve();
  const Census c = census(b);
  check(a.ok && b.ok && c.host_read == 0 && c.streamed == 0, "16 GB card, 12 GB model: every dense layer resident");
  check(a.walk_plan.keep == b.walk_plan.keep && a.walk_plan.host_tier == b.walk_plan.host_tier &&
            a.walk_plan.compute_target == b.walk_plan.compute_target && a.exec_ms == b.exec_ms &&
            a.layout_hash == b.layout_hash && a.held_peak_bytes == b.held_peak_bytes,
        "16 GB card: the dense offload changes nothing, bit for bit");
}

void test_decode_rows_crossover() {
  DenseModel dm;
  // A 7 GB/s link beside DDR5 at 60 GB/s and 60 GFLOP/s, bit-exact dense MLPs: 1-row rounds put overflow MLPs on the
  // CPU; 8-row verify rounds stream them.  One model, one machine, only the rows differ.
  DenseRig rig(dm, machine(7.0, 6.0, 60.0, 60.0));
  rig.budgets(7 * kGiB, 13 * kGiB, 30 * kGiB);
  rig.req.state.decode_streamed_weights = true;
  rig.req.work.allow_host_compute = true;
  const uint64_t mlp = dm.layer_bytes * 19 / 28;
  for (int p = 0; p < dm.layers; ++p)
    rig.req.dense_cpu_fits.push_back({p, mlp, 2.0 * 5120.0 * 3.0 * 17408.0, 5120, true, true});
  rig.req.work.round_width = 0;
  const UnifiedPlan r1 = rig.solve();
  rig.req.work.round_width = 7;
  rig.req.work.speculation = true;
  const UnifiedPlan r8 = rig.solve();
  check(r1.ok && r8.ok, "rows crossover: both plans ok: " + r1.error + r8.error);
  const Census c1 = census(r1), c8 = census(r8);
  std::printf("rows crossover: R=1 cpu %d streamed %d host_read %d (%.2f ms); R=8 cpu %d streamed %d host_read %d "
              "(%.2f ms)\n",
              c1.cpu, c1.streamed, c1.host_read, r1.exec_ms, c8.cpu, c8.streamed, c8.host_read, r8.exec_ms);
  check(c1.cpu > 0, "R=1 on a slow link with bit-exact MLPs: overflow MLPs run on the CPU");
  check(c8.cpu == 0 && c8.streamed > 0, "R=8 on the same machine: no CPU MLP, the overflow layers stream");
  for (const auto& o : r1.manifest->objects) {
    const size_t id = size_t(o.id);
    if (r1.walk_plan.compute_target[id] != FLYX_RES_COMPUTE_CPU) continue;
    check(r1.walk_plan.keep[id] == Keep::host_read && r1.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_PINNED),
          "a CPU dense object keeps a pinned host copy the GPU reads its other matrices from");
    check(r1.host_compute_keys.count(o.key) != 0, "a CPU dense object is in the plan's host-compute keys");
  }
  // The same machine without Gate 4 evidence: never the CPU.
  for (auto& f : rig.req.dense_cpu_fits) f.bit_exact = false;
  rig.req.work.round_width = 0;
  rig.req.work.speculation = false;
  check(census(rig.solve()).cpu == 0, "R=1 without bit-exact evidence: no CPU MLP in auto mode");
}

// ---- a 30B dense model at the shape of the newest releases ----

// 52 layers of hidden 6656 and SwiGLU inter 19968 (87.3% of a layer's bytes the MLP), 32 query and 2 K/V heads of 128
// (a tiny K/V cache), a 262144-token vocabulary: embed and head 936 MiB each at 4.5 bits a weight.  `layer_bytes` 280
// MiB is Q4_K / NVFP4-sized (14.2 GiB of layers), 175 MiB IQ3_XXS-sized, 485 MiB Q8_0-sized.
DenseModel shape30b(uint64_t layer_bytes) {
  DenseModel dm;
  dm.layers = 52;
  dm.layer_bytes = layer_bytes;
  dm.hidden = 6656;
  dm.inter = 19968;
  dm.n_heads = 32;
  dm.n_kv = 2;
  dm.head_dim = 128;
  dm.vocab = 262144;
  dm.embed_bytes = 936 * kMiB;
  dm.head_bytes = 936 * kMiB;
  dm.mlp_num = 873;
  dm.mlp_den = 1000;
  return dm;
}

uint64_t largest_streamed_dense(const UnifiedPlan& p) {
  uint64_t largest = 0;
  for (const auto& o : p.manifest->objects)
    if (o.kind == ObjectKind::dense_weights && p.walk_plan.keep[size_t(o.id)] == Keep::streamed)
      largest = std::max(largest, o.bytes);
  return largest;
}



// `mlp_bytes`: every layer's MLP, whose CPU objects' rests the ring carries beside the streamed layers.
void check_30b_layout(const UnifiedPlan& p, uint64_t device, uint64_t pinned, uint64_t ram, const std::string& what,
                      uint64_t mlp_bytes = 0) {
  check(p.ok, what + ": the layout solves: " + p.error);
  if (!p.ok) return;
  const Census c = census(p);
  uint64_t largest = largest_streamed_dense(p);
  for (const auto& o : p.manifest->objects)
    if (o.kind == ObjectKind::dense_weights && p.walk_plan.compute_target[size_t(o.id)] == FLYX_RES_COMPUTE_CPU)
      largest = std::max(largest, o.bytes - mlp_bytes);
  std::vector<DenseCpuFit> fits;
  if (mlp_bytes > 0)
    for (int l = 0; l < 52; ++l) fits.push_back({l, mlp_bytes, 0.0, 6656, true, true});
  const uint64_t ring = decode_ring_bytes(*p.manifest, p.walk_plan, fits);
  std::printf("%s: resident %d host_read %d streamed %d cpu %d pageable %d | arena %.0f MiB, largest in the ring "
              "%.0f MiB, held %.2f GiB (ring %.0f MiB of it), pinned peak %.2f GiB, %.2f ms a round\n",
              what.c_str(), c.resident, c.host_read, c.streamed, c.cpu, c.pageable,
              double(p.walk_result.stream_arena_bytes) / double(kMiB), double(largest) / double(kMiB),
              double(p.held_peak_bytes) / double(kGiB), double(ring) / double(kMiB),
              double(p.walk_result.host_peak_bytes) / double(kGiB), p.exec_ms);
  check(c.pageable_not_streamed == 0, what + ": no pageable copy is read in place (dense or head)");
  check(p.walk_result.host_peak_bytes <= pinned, what + ": the pinned peak fits the pinned budget");
  check(p.walk_result.host_peak_bytes + p.walk_result.private_pageable_bytes <= ram, what + ": RAM fits");
  check(p.held_peak_bytes <= device, what + ": the device peak, the decode dense ring in it, fits the device budget");
  check(walk_device_need(p.walk_result) <= device && p.walk_result.held_peak_bytes == p.held_peak_bytes,
        what + ": the walk the engine admits a context with says the same device need");
  if (largest > 0) {
    // The backend's ring, the decode plan's span of the pool: the room of one layer cut in two, of two of one part.
    check(ring >= largest && ring <= 2 * ((largest + 255) / 256 * 256) && p.held_peak_bytes >= ring,
          what + ": the decode dense ring's slots are in the device peak (" +
              std::to_string(ring >> 20) + " MiB)");
  } else {
    check(ring == 0, what + ": no streamed layer nor CPU layer, no ring");
  }
  for (const auto& o : p.manifest->objects) {
    if (o.kind != ObjectKind::head_weights && o.kind != ObjectKind::embed_weights) continue;
    const size_t id = size_t(o.id);
    const bool pg = p.walk_plan.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE);
    check(p.walk_plan.keep[id] != Keep::host_read || !pg,
          what + (o.kind == ObjectKind::head_weights ? ": the head" : ": the embed") + " read in place keeps a pinned host copy (bind never promotes it past the budget)");
  }
}

void test_decode_30b_shape() {
  const uint64_t mlp = 280 * kMiB * 873 / 1000;
  const double mlp_flops = 2.0 * 6656.0 * 3.0 * 19968.0;
  struct Box {
    const char* name;
    uint64_t pinned, ram;
  };
  struct Link {
    const char* name;
    HardwareSpeeds hw;
  };
  const Box boxes[] = {{"8G + 16G (7 GB pinned)", 7 * kGiB, 14 * kGiB}, {"8G + 32G (13 GB pinned)", 13 * kGiB, 30 * kGiB}};
  const Link links[] = {{"slow PCIe (4.0 x4)", machine(7.0, 6.0, 60.0, 200.0)},
                        {"fast PCIe (5.0 x16)", machine(50.0, 40.0, 60.0, 200.0)}};
  for (const Box& box : boxes) {
    for (const Link& link : links) {
      for (int R : {1, 6}) {
        DenseRig rig(shape30b(280 * kMiB), link.hw);
        rig.budgets(7 * kGiB, box.pinned, box.ram);
        rig.req.state.decode_streamed_weights = true;
        rig.req.work.allow_host_compute = true;
        for (int l = 0; l < 52; ++l) rig.req.dense_cpu_fits.push_back({l, mlp, mlp_flops, 6656, true, true});
        rig.req.work.round_width = R - 1;
        rig.req.work.speculation = R > 1;
        const std::string what = std::string("30B 52 x 280 MiB, ") + box.name + ", " + link.name + ", R=" +
                                 std::to_string(R);
        const UnifiedPlan p = rig.solve();
        check_30b_layout(p, 7 * kGiB, box.pinned, box.ram, what, mlp);
        if (p.ok && box.pinned < 10 * kGiB) check(census(p).pageable > 0, what + ": layers spill to pageable memory");
      }
    }
  }
  // Q8_0-sized layers (485 MiB): the ring is 970 MiB of an 8 GB card, and still in the accounting.
  DenseRig q8(shape30b(485 * kMiB), machine(25.0, 20.0, 60.0, 200.0));
  q8.budgets(7 * kGiB, 13 * kGiB, 30 * kGiB);
  q8.req.state.decode_streamed_weights = true;
  check_30b_layout(q8.solve(), 7 * kGiB, 13 * kGiB, 30 * kGiB, "30B 52 x 485 MiB (Q8_0), 8G + 32G");
}

// Muse Glimmer 1.5 30B Q4_K's shape on 8 GB cards beside a CPU that reads Q4_K in place at some 75 GB/s, bit exact: an
// RTX 5060 Ti (26.1 GB/s DMA, 24.8 GB/s mapped, its GEMV reading dense weights in place at 14.6 GB/s) and an RTX 3070,
// whose GEMV reads them faster (21.8 GB/s) than the generic mapped read (17.0 GB/s).  Plain decode's round reads the
// head in place at the GEMV's rate, and a layer the residency gives up runs its MLP on the CPU, its rest in the ring (a
// whole layer's copy outlasts a CPU layer, so none streams).  The head's 936 MiB are worth more on the device than the
// three layers they displace: those cost a round the CPU's time, not their read over the link.
void test_head_resident_beside_cpu_layers() {
  struct Card {
    const char* what;
    double h2d, mapped, gemv, cpu_gbs, cpu_gflops, device_gib;
  };
  for (const Card& card : {Card{"5060 Ti", 26.1, 24.8, 14.6, 72.0, 1760.0, 4.6},
                           Card{"3070", 17.9, 17.0, 21.8, 75.1, 963.0, 6.7}}) {
    const std::string what = std::string("Muse-30B Q4_K plain decode, 8 GB ") + card.what;
    const uint64_t device = uint64_t(card.device_gib * double(kGiB));
    DenseModel muse = shape30b(260 * kMiB);
    const uint64_t mlp_bytes = muse.layer_bytes * muse.mlp_num / muse.mlp_den;
    const double mlp_flops = 6.0 * double(muse.hidden) * double(muse.inter);
    HardwareSpeeds sp = machine(card.h2d, card.mapped, card.cpu_gbs, card.cpu_gflops, /*bit_exact=*/true);
    sp.dense_host_read_bytes_per_ms = card.gemv * 1e6;
    DenseRig rig(muse, sp);
    rig.budgets(device, 14 * kGiB, 30 * kGiB);
    rig.req.state.decode_streamed_weights = true;
    rig.req.work.allow_host_compute = true;
    for (int l = 0; l < muse.layers; ++l)
      rig.req.dense_cpu_fits.push_back({l, mlp_bytes, mlp_flops, muse.hidden, true, true});
    const UnifiedPlan p = rig.solve();
    check_30b_layout(p, device, 14 * kGiB, 30 * kGiB, what, mlp_bytes);
    if (!p.ok) continue;
    bool head_resident = false;
    for (const auto& o : p.manifest->objects)
      if (o.kind == ObjectKind::head_weights) head_resident = p.walk_plan.keep[size_t(o.id)] == Keep::resident;
    check(head_resident, what + ": the head is held on the device before CPU-run layers");
    check(census(p).cpu > 0 && census(p).streamed == 0, what + ": the layers it displaces run their MLPs on the CPU");
  }
}

// A 16 GB card's machine beside a CPU that reads Q4_K in place at 71.8 GB/s, bit exact.
HardwareSpeeds muse_drafter_machine() {
  HardwareSpeeds sp = machine(21.8, 20.7, 71.8, 1395.0, /*bit_exact=*/true);
  sp.dense_host_read_bytes_per_ms = 19.7e6;
  return sp;
}

// Muse-30B Q4_K (`muse`, rig's model) beside a block drafter: a context part of 157 MiB, its step waiting for kept taps
// read once in 64 rows, and four draft parts of 273 MiB; every layer's MLP may run on the CPU.
void add_muse_drafter(DenseRig& rig, const DenseModel& muse) {
  const uint64_t mlp_bytes = muse.layer_bytes * muse.mlp_num / muse.mlp_den;
  const double mlp_flops = 6.0 * double(muse.hidden) * double(muse.inter);
  models::common::ModelTreeBuilder tb;
  ModuleNode drafter = tb.make_node("drafter", ModuleKind::drafter);
  drafter.dims.hidden = muse.hidden;
  const auto add_part = [&](int part, const char* name, uint64_t bytes, bool context) {
    interfaces::WeightBlock w;
    w.name = name;
    w.kind = ObjectKind::drafter_weights;
    w.part = part;
    w.bytes = bytes;
    w.read_by_context = context;
    w.context_may_wait = context;
    drafter.weights.push_back(std::move(w));
  };
  add_part(0, "drafter shared weights", 157 * kMiB, true);
  for (int l = 0; l < 4; ++l) add_part(1 + l, "drafter layer", 273 * kMiB, false);
  auto& kids = rig.tree.children;
  kids.insert(kids.end() - 1, std::move(drafter));
  rig.req.state.decode_streamed_weights = true;
  rig.req.work.allow_host_compute = true;
  rig.req.work.speculation = true;
  rig.req.work.draft_steps = 1;
  rig.req.work.context_read_rows = 64;
  for (int l = 0; l < muse.layers; ++l)
    rig.req.dense_cpu_fits.push_back({l, mlp_bytes, mlp_flops, muse.hidden, true, true});
}

// Muse-30B Q4_K with a block drafter on a 16 GB card, in the layout of rounds that do not draft (draft share 0, the
// context step waiting for kept taps): the drafter's parts are worth little there, so where the placement filled the
// room left beside the layers with its context part and the CPU layers' ring then needs room, that part leaves the
// device before a layer does.  Over a sweep of budgets, a layout holding a drafter part never leaves out a layer that
// the part's room, with what lies unused, would hold.
void test_unread_drafter_weights_give_the_ring_room() {
  const DenseModel muse = shape30b(260 * kMiB);
  DenseRig rig(muse, muse_drafter_machine());
  add_muse_drafter(rig, muse);
  rig.req.work.draft_share = 0.0;

  int cpu_layouts = 0, part_held = 0;
  for (uint64_t device = 12800 * kMiB; device <= 13600 * kMiB; device += 16 * kMiB) {
    rig.budgets(device, 14 * kGiB, 30 * kGiB);
    const UnifiedPlan p = rig.solve();
    const std::string what = "Muse-30B + drafter, draft share 0, " + std::to_string(device >> 20) + " MiB";
    check(p.ok, what + ": the layout solves: " + p.error);
    if (!p.ok) continue;
    uint64_t parts_held = 0, layer_off = 0;
    for (const auto& o : p.manifest->objects) {
      const Keep k = p.walk_plan.keep[size_t(o.id)];
      if (o.kind == ObjectKind::drafter_weights && k == Keep::resident) parts_held += o.bytes;
      if (o.kind == ObjectKind::dense_weights && k != Keep::resident) layer_off = std::max(layer_off, o.bytes);
    }
    cpu_layouts += census(p).cpu > 0;
    part_held += parts_held > 0;
    check(parts_held == 0 || layer_off == 0 || p.held_peak_bytes - parts_held + layer_off > device,
          what + ": no layer stays off the device that the drafter's unread parts' room would hold (held " +
              std::to_string(p.held_peak_bytes >> 20) + " MiB, parts " + std::to_string(parts_held >> 20) + " MiB)");
  }
  check(cpu_layouts > 0 && part_held > 0, "Muse-30B + drafter, draft share 0: the sweep meets CPU layers and a held "
                                          "drafter part (" + std::to_string(cpu_layouts) + ", " +
                                          std::to_string(part_held) + " budgets)");
}

// UnifiedPlan::resident_values over the same sweep: only weights on the device, those the ring took the room of left
// out.  The placement fills the device without the ring, so a drafter part off the device that would fit where the ring
// lies was placed there and given up for it.
void test_resident_values_leave_out_what_the_ring_displaced() {
  const DenseModel muse = shape30b(260 * kMiB);
  DenseRig rig(muse, muse_drafter_machine());
  add_muse_drafter(rig, muse);
  rig.req.work.draft_share = 0.0;
  int given_up = 0;
  for (uint64_t device = 12800 * kMiB; device <= 13600 * kMiB; device += 16 * kMiB) {
    rig.budgets(device, 14 * kGiB, 30 * kGiB);
    const UnifiedPlan p = rig.solve();
    const std::string what = "Muse-30B + drafter, resident values on " + std::to_string(device >> 20) + " MiB";
    check(p.ok, what + ": the layout solves: " + p.error);
    if (!p.ok || p.decode_ring_bytes == 0) continue;
    const uint64_t beside_ring = p.held_peak_bytes - p.decode_ring_bytes;
    for (const auto& o : p.manifest->objects)
      if (o.kind == ObjectKind::drafter_weights && o.read_by_context &&
          p.walk_plan.keep[size_t(o.id)] != Keep::resident && beside_ring + o.bytes <= device)
        ++given_up;
    check(!p.resident_values.empty() &&
              std::all_of(p.resident_values.begin(), p.resident_values.end(),
                          [&](const ResidentValue& v) { return p.walk_plan.keep[size_t(v.object)] == Keep::resident; }),
          what + ": every one on the device");
  }
  check(given_up > 0, "Muse-30B + drafter: budgets where the ring takes the room of the drafter's context part (" +
                          std::to_string(given_up) + ")");
}

// The rounds decoded on the same load: plain decoding, a chain of 7 drafts giving `chain` tokens, and lookups.
LayoutRounds muse_drafter_rounds(const DenseRig& rig, const std::vector<int>& lookups, double chain) {
  LayoutRounds rounds;
  rounds.plans.resize(2);
  rounds.plans[1] = {.width = 7, .drafter = 0, .tokens = chain};
  rounds.lookup_widths = lookups;
  rounds.context_read_rows = rig.req.work.context_read_rows;
  rounds.estimate = rig.req.estimate_step_work;
  rounds.speeds = &rig.hw;
  rounds.dense_cpu = &rig.req.dense_cpu_fits;
  return rounds;
}
std::vector<PreparedLayout> muse_drafter_layouts(const DenseRig& rig, const Workload& workload,
                                                 const LayoutRounds& rounds) {
  PlanRequest req = rig.req;
  class_round(workload, ReplyClass::drafted).stamp(&req);
  UnifiedPlanner planner;
  UnifiedPlan decode = planner.solve_decode_layout(req, req.work.post_ctx());
  return planner.prepare_decode_layouts(req, req.work.post_ctx(), std::move(decode), workload, rounds, 64, nullptr);
}

// UnifiedPlanner::prepare_decode_layouts on the same load, its replies' rounds those of plan::workload_prior (7 drafts
// drafted, a plain one, a lookup of 15), where its layouts run different layers' MLPs on the CPU: a move between them
// is priced with the MLPs it puts on the CPU laid out for the CPU's kernel (plan::layout_move_ms with the fits
// LayoutRounds::dense_cpu names, here at 2 GB/s), which a price without the fits leaves out.
void test_prepared_layouts_lay_out_cpu_mlps() {
  const DenseModel muse = shape30b(260 * kMiB);
  HardwareSpeeds sp = muse_drafter_machine();
  sp.dense_cpu_repack_bytes_per_ms = 2.0e6;
  DenseRig rig(muse, sp);
  add_muse_drafter(rig, muse);
  const std::vector<int> lookups = {3, 7, 15};
  const Workload workload = workload_prior(/*drafts=*/true, 7, lookups, /*first_output_weight=*/0.0);
  const LayoutRounds rounds = muse_drafter_rounds(rig, lookups, 3.0);
  const std::vector<DenseCpuFit> no_fits;
  int moves = 0, laid_out = 0;
  bool as_priced = true;
  for (uint64_t device = 12800 * kMiB; device <= 13600 * kMiB; device += 16 * kMiB) {
    rig.budgets(device, 14 * kGiB, 30 * kGiB);
    const std::vector<PreparedLayout> layouts = muse_drafter_layouts(rig, workload, rounds);
    for (size_t from = 0; from < layouts.size(); ++from)
      for (size_t to = 0; to < layouts.size(); ++to) {
        if (to == from) continue;
        const double with = layout_move_ms(layouts[from].plan, layouts[to].plan, rig.hw, rig.req.dense_cpu_fits);
        as_priced = as_priced && layouts[from].move_ms[to] == with;
        ++moves;
        laid_out += with != layout_move_ms(layouts[from].plan, layouts[to].plan, rig.hw, no_fits);
      }
  }
  std::printf("Muse-30B + drafter, prepared layouts from 12.5 to 13.3 GiB: %d moves, %d laying out MLPs for the CPU\n",
              moves, laid_out);
  check(as_priced && laid_out > 0,
        "Muse-30B + drafter, prepared layouts: each move priced with the MLPs it lays out for the CPU");
}

// The layout plain rounds are fastest in, on the same load: it runs the MLPs of the layers left off the device on the
// CPU, whose rows the lookups' layout reads over the link instead.  At every budget no prepared layout runs a plain
// round faster than plain decoding's own, where it has one; and decoding whose drafter gives a round little starts as
// fast as in the layout of a load without one (within 1%: a drafter's context part is read once in 64 rows), where one
// whose drafter gives much starts with the drafter's weights held.
void test_plain_rounds_have_their_layout() {
  const DenseModel muse = shape30b(260 * kMiB);
  DenseRig rig(muse, muse_drafter_machine());
  add_muse_drafter(rig, muse);
  const std::vector<int> lookups = {3, 7, 15};
  const Workload workload = workload_prior(/*drafts=*/true, 7, lookups, /*first_output_weight=*/0.0);
  const LayoutRounds poor = muse_drafter_rounds(rig, lookups, 1.2), rich = muse_drafter_rounds(rig, lookups, 7.0);
  int budgets = 0, own_layout = 0, cpu_apart = 0, starts_plain = 0, starts_drafted = 0;
  double best_gain = 0.0;
  for (uint64_t device = 12800 * kMiB; device <= 13600 * kMiB; device += 16 * kMiB) {
    rig.budgets(device, 14 * kGiB, 30 * kGiB);
    const std::string what = "Muse-30B + drafter, plain rounds on " + std::to_string(device >> 20) + " MiB";
    const std::vector<PreparedLayout> layouts = muse_drafter_layouts(rig, workload, poor);
    if (layouts.empty() || !layouts[0].plan.ok) continue;
    ++budgets;
    const PreparedLayout *plain = nullptr, *lookup = nullptr;
    for (const PreparedLayout& l : layouts) {
      if (l.round.cls == ReplyClass::plain) plain = &l;
      if (l.round.cls == ReplyClass::lookup) lookup = &l;
    }
    double least = std::numeric_limits<double>::infinity();
    for (const PreparedLayout& l : layouts) least = std::min(least, l.prices.ms[0]);
    if (plain) {
      ++own_layout;
      check(plain->prices.ms[0] <= least * 1.001, what + ": fastest in their own layout");
      best_gain = std::max(best_gain, layouts[0].prices.ms[0] / plain->prices.ms[0]);
    }
    cpu_apart += plain && lookup && census(plain->plan).cpu > census(lookup->plan).cpu;

    const int start = start_layout(layouts, poor);
    starts_plain += layouts[size_t(start)].round.cls == ReplyClass::plain;
    PlanRequest alone = rig.req;
    alone.work.speculation = false;
    class_round(workload_prior(false, 0, {}, 0.0), ReplyClass::plain).stamp(&alone);
    UnifiedPlanner planner;
    const UnifiedPlan never = planner.solve_decode_layout(alone, alone.work.post_ctx());
    const double drafting = prepared_rates(layouts, poor, {})[size_t(start)];
    const LayoutRoundPrices prices = price_layout_rounds(poor, never, *never.manifest, 64, never.expert_cache_layers);
    check(never.ok && drafting >= (1.0 / prices.ms[0]) * 0.99,
          what + ": decoding starts no slower than without a drafter (" + std::to_string(1000.0 * drafting) +
              " tokens/s, " + std::to_string(1000.0 / prices.ms[0]) + ")");
    starts_drafted += layouts[size_t(start_layout(layouts, rich))].round.cls == ReplyClass::drafted;
  }
  std::printf("Muse-30B + drafter: %d budgets, plain rounds' own layout at %d (up to %.2fx the drafted one's speed), "
              "more MLPs on the CPU than the lookups' at %d; decoding starts in it at %d, in the drafted one at %d\n",
              budgets, own_layout, best_gain, cpu_apart, starts_plain, starts_drafted);
  check(own_layout > 0 && cpu_apart > 0 && starts_plain > 0 && starts_drafted > 0,
        "Muse-30B + drafter: plain rounds have a layout of their own, and decoding starts by what a draft gives");
}

// A prompt shorter than the first wide shape prefills on the decode layout.  A pass wider than a round streams the
// dense layers the decode reads in place (whose MLPs the CPU runs there): the GEMM would read them from host memory.  A
// pass of a round's rows reads them in place, as the decode's GEMV does.  Either pass gives up, beside those, the dense
// layers its arena needs to leave the decode's slots in place: the head at the bottom of the pool moves into theirs.
void test_short_prompt_streams_cpu_layers() {
  DenseModel muse = shape30b(260 * kMiB);
  const uint64_t mlp_bytes = muse.layer_bytes * muse.mlp_num / muse.mlp_den;
  const double mlp_flops = 6.0 * double(muse.hidden) * double(muse.inter);
  HardwareSpeeds sp = machine(26.1, 24.8, 72.0, 1760.0, /*bit_exact=*/true);
  sp.dense_host_read_bytes_per_ms = 14.6e6;
  DenseRig rig(muse, sp);
  rig.budgets(uint64_t(4.6 * double(kGiB)), 14 * kGiB, 30 * kGiB);
  rig.req.state.decode_streamed_weights = true;
  rig.req.work.allow_host_compute = true;
  for (int l = 0; l < muse.layers; ++l)
    rig.req.dense_cpu_fits.push_back({l, mlp_bytes, mlp_flops, muse.hidden, true, true});
  const UnifiedPlan home = rig.solve();
  check(home.ok, "Muse-30B Q4_K 8GB: the decode layout solves: " + home.error);
  if (!home.ok) return;
  const auto dense_keeps = [](const UnifiedPlan& p, Keep k) {
    int n = 0;
    for (const auto& o : p.manifest->objects)
      if (o.kind == ObjectKind::dense_weights && p.walk_plan.keep[size_t(o.id)] == k) ++n;
    return n;
  };
  const int home_in_place = dense_keeps(home, Keep::host_read);
  check(home_in_place > 0, "the decode reads dense layers in place (the CPU runs their MLPs)");
  PoolLayoutRequest lreq;
  for (const auto& o : home.manifest->objects)
    if (home.walk_plan.keep[size_t(o.id)] == Keep::resident && o.bytes > 0 && is_weight_object_kind(o.kind))
      lreq.objects.push_back(o.id);
  const PoolLayout home_pool = build_pool_layout(*home.manifest, lreq);
  check(home_pool.valid && !home_pool.slots.empty(), "the decode layout has a pool: " + home_pool.error);
  for (const int rows : {176, FLYX_MAX_ROWS}) {
    PlanRequest pf = rig.req;
    pf.work.rows = rows;
    pf.work.pos_begin = 0;
    pf.work.is_decode_round = false;
    UnifiedPlanner planner;
    const UnifiedPlan p = planner.plan(pf);
    const std::string what = std::to_string(rows) + "-row prompt on the decode layout";
    check(p.ok && p.phase == 0 && p.manifest, what + ": a prefill plan: " + p.error);
    if (!p.ok || !p.manifest) continue;
    std::printf("%s: dense resident %d streamed %d host_read %d (decode: %d read in place), %.1f ms\n", what.c_str(),
                dense_keeps(p, Keep::resident), dense_keeps(p, Keep::streamed), dense_keeps(p, Keep::host_read),
                home_in_place, p.exec_ms);
    if (rows > FLYX_MAX_ROWS)
      check(dense_keeps(p, Keep::host_read) == 0 && dense_keeps(p, Keep::streamed) >= home_in_place,
            what + ": the wide pass streams every dense layer the decode reads in place");
    else
      check(dense_keeps(p, Keep::host_read) >= home_in_place && dense_keeps(p, Keep::streamed) == 0,
            what + ": a round's rows read them in place");
    std::vector<uint8_t> kept(home.manifest->objects.size(), 0);
    for (const auto& o : p.manifest->objects) {
      if (p.walk_plan.keep[size_t(o.id)] != Keep::resident) continue;
      for (const auto& h : home.manifest->objects)
        if (object_key_of(h) == object_key_of(o)) kept[size_t(h.id)] = 1;
    }
    // The pool may end as high as the pass's arena and weights with what the device budget leaves past its need.
    const uint64_t need = walk_device_need(p.walk_result), budget = rig.req.state.budgets.device_bytes;
    uint64_t ceiling = p.walk_result.stream_arena_bytes + (budget - std::min(budget, need));
    for (const auto& o : p.manifest->objects)
      if (p.walk_plan.keep[size_t(o.id)] == Keep::resident && is_weight_object_kind(o.kind)) ceiling += o.bytes;
    check(need <= budget && prefill_arena_keeps_slots(home_pool, kept, p.walk_result.stream_arena_bytes, ceiling),
          what + ": its arena leaves the decode's other slots in place");
  }
}

// The decode pool as it is bound, not as a fresh layout would lay it: an update that gave up a layer left a hole above
// the head, and the layers above it sit a layer higher, so the room past the pool's end is a layer shorter.  A prompt on
// the decode layout gives up the layers its arena needs in that pool, so that PlanAllocator places the arena with the
// decode's other slots in place (prefill_arena_keeps_slots over bound_pool_on's slots, its rule) rather than repacking
// every weight twice; on a pool bound as a fresh layout lays it, the plan is the one the planner makes with none bound.
void test_short_prompt_arena_in_bound_pool() {
  DenseModel muse = shape30b(260 * kMiB);
  const uint64_t mlp_bytes = muse.layer_bytes * muse.mlp_num / muse.mlp_den;
  const double mlp_flops = 6.0 * double(muse.hidden) * double(muse.inter);
  HardwareSpeeds sp = machine(26.1, 24.8, 72.0, 1760.0, /*bit_exact=*/true);
  sp.dense_host_read_bytes_per_ms = 14.6e6;
  DenseRig rig(muse, sp);
  rig.budgets(uint64_t(4.6 * double(kGiB)), 14 * kGiB, 30 * kGiB);
  rig.req.state.decode_streamed_weights = true;
  rig.req.work.allow_host_compute = true;
  for (int l = 0; l < muse.layers; ++l)
    rig.req.dense_cpu_fits.push_back({l, mlp_bytes, mlp_flops, muse.hidden, true, true});
  const UnifiedPlan home = rig.solve();
  check(home.ok, "Muse-30B Q4_K 8GB: the decode layout solves: " + home.error);
  if (!home.ok) return;
  PoolLayoutRequest lreq;
  for (const auto& o : home.manifest->objects)
    if (home.walk_plan.keep[size_t(o.id)] == Keep::resident && o.bytes > 0 && is_weight_object_kind(o.kind))
      lreq.objects.push_back(o.id);
  const PoolLayout laid = build_pool_layout(*home.manifest, lreq);
  auto laid_bound = std::make_shared<BoundPool>(), holed = std::make_shared<BoundPool>();
  uint64_t hole_at = UINT64_MAX;
  for (const PoolSlotLayout& sl : laid.slots)
    if (home.manifest->objects[size_t(sl.object_id)].kind == ObjectKind::dense_weights)
      hole_at = std::min(hole_at, sl.offset);
  check(hole_at != UINT64_MAX, "the decode pool holds dense layers");
  const uint64_t hole = muse.layer_bytes;
  for (const PoolSlotLayout& sl : laid.slots) {
    const uint64_t key = object_key_of(home.manifest->objects[size_t(sl.object_id)]);
    laid_bound->slots.push_back({key, sl.offset, sl.bytes, sl.object_id, sl.dual_copy});
    holed->slots.push_back({key, sl.offset + (sl.offset >= hole_at ? hole : 0), sl.bytes, sl.object_id, sl.dual_copy});
  }
  laid_bound->end_bytes = laid.end_bytes;
  holed->end_bytes = laid.end_bytes + hole;
  laid_bound->seal();
  holed->seal();
  const auto dense_resident = [](const UnifiedPlan& p) {
    int n = 0;
    for (const auto& o : p.manifest->objects)
      if (o.kind == ObjectKind::dense_weights && p.walk_plan.keep[size_t(o.id)] == Keep::resident) ++n;
    return n;
  };
  // PlanAllocator's rule: the arena lies in the pool as bound with every other slot the pass keeps in place.
  const auto keeps_slots = [&](const UnifiedPlan& p, const BoundPool& bound) {
    std::vector<uint8_t> kept(p.manifest->objects.size(), 0);
    for (const auto& o : p.manifest->objects) kept[size_t(o.id)] = p.walk_plan.keep[size_t(o.id)] == Keep::resident;
    // The pool may end as high as the pass's arena and weights with what the device budget leaves past its need.
    const uint64_t need = walk_device_need(p.walk_result), budget = rig.req.state.budgets.device_bytes;
    uint64_t ceiling = p.walk_result.stream_arena_bytes + (budget - std::min(budget, need));
    for (const auto& o : p.manifest->objects)
      if (p.walk_plan.keep[size_t(o.id)] == Keep::resident && is_weight_object_kind(o.kind)) ceiling += o.bytes;
    PoolLayout known, taken;
    bound_pool_on(*p.manifest, bound, &known, &taken);
    return need <= budget && prefill_arena_keeps_slots(taken, kept, p.walk_result.stream_arena_bytes, ceiling);
  };
  int laid_plans_repack = 0;
  for (const int rows : {176, FLYX_MAX_ROWS}) {
    PlanRequest pf = rig.req;
    pf.work.rows = rows;
    pf.work.pos_begin = 0;
    pf.work.is_decode_round = false;
    const UnifiedPlan none = UnifiedPlanner().plan(pf);
    pf.state.decode_pool = laid_bound;
    const UnifiedPlan as_laid = UnifiedPlanner().plan(pf);
    pf.state.decode_pool = holed;
    const UnifiedPlan p = UnifiedPlanner().plan(pf);
    const std::string what = std::to_string(rows) + "-row prompt on a decode pool with a hole";
    check(none.ok && as_laid.ok && p.ok && p.phase == 0 && p.manifest, what + ": prefill plans: " + p.error);
    if (!none.ok || !as_laid.ok || !p.ok || !p.manifest) continue;
    std::printf("%s: dense resident %d (bound as laid %d, none bound %d)\n", what.c_str(), dense_resident(p),
                dense_resident(as_laid), dense_resident(none));
    check(as_laid.walk_plan.keep == none.walk_plan.keep,
          what + ": a pool bound as a fresh layout lays it plans as none bound");
    check(keeps_slots(p, *holed), what + ": its arena leaves the decode's other slots in place in the pool as bound");
    laid_plans_repack += !keeps_slots(as_laid, *holed);
  }
  check(laid_plans_repack > 0, "a plan made for the pool a fresh layout lays would move slots of the pool as bound");
}

// A short prompt's stream arena that is a little too large for the room above the decode's pool: the layers next to that
// room make up what is missing, so no more of them leave than hold it (or than the pass's own workspace needs gone),
// however much more the arena would take at the pool's bottom, below the head.
void test_short_prompt_arena_takes_nearest_room() {
  DenseModel muse = shape30b(260 * kMiB);
  const uint64_t mlp_bytes = muse.layer_bytes * muse.mlp_num / muse.mlp_den;
  HardwareSpeeds sp = machine(26.1, 24.8, 72.0, 1760.0, /*bit_exact=*/true);
  sp.dense_host_read_bytes_per_ms = 14.6e6;
  for (int step = 0; step < 8; ++step) {
    DenseRig rig(muse, sp);
    rig.budgets(9 * kGiB + uint64_t(step) * muse.layer_bytes / 8, 14 * kGiB, 30 * kGiB);
    rig.req.state.decode_streamed_weights = true;
    const UnifiedPlan home = rig.solve();
    check(home.ok, "the decode layout solves: " + home.error);
    if (!home.ok) return;
    PlanRequest pf = rig.req;
    pf.work.rows = 48;
    pf.work.pos_begin = 0;
    pf.work.is_decode_round = false;
    const UnifiedPlan p = UnifiedPlanner().plan(pf);
    const std::string what = "48-row prompt, " + std::to_string(step) + "/8 of a layer more memory";
    check(p.ok && p.manifest, what + ": a prefill plan: " + p.error);
    if (!p.ok || !p.manifest) continue;
    uint64_t resident_bytes[2] = {0, 0};
    int layers[2] = {0, 0};
    for (const bool pass : {false, true}) {
      const UnifiedPlan& plan = pass ? p : home;
      for (const auto& o : plan.manifest->objects) {
        if (plan.walk_plan.keep[size_t(o.id)] != Keep::resident || !is_weight_object_kind(o.kind)) continue;
        resident_bytes[pass] += o.bytes;
        layers[pass] += o.kind == ObjectKind::dense_weights;
      }
    }
    const uint64_t need = walk_device_need(p.walk_result), budget = rig.req.state.budgets.device_bytes;
    const uint64_t arena = p.walk_result.stream_arena_bytes;
    // What the pass has for its arena and the weights together.
    const uint64_t room = resident_bytes[1] + arena + (budget - std::min(budget, need));
    const uint64_t missing = resident_bytes[0] + arena - std::min(resident_bytes[0] + arena, room);
    const int fewest = int((missing + muse.layer_bytes - 1) / muse.layer_bytes);
    std::printf("%s: %d dense layers of the decode's %d stay, arena %.0f MiB, %.0f MiB missing\n", what.c_str(),
                layers[1], layers[0], double(arena) / double(kMiB), double(missing) / double(kMiB));
    check(need <= budget && layers[0] - layers[1] == fewest,
          what + ": " + std::to_string(layers[0] - layers[1]) + " layers leave, " + std::to_string(fewest) + " needed");
  }
}

// A large-vocabulary dense model on a tight pinned budget: the embed and head (936 MiB each) and every dense layer
// read in place cannot all be pinned.  The layout moves dense layers to pageable (streamed) until what stays pinned
// fits, or refuses with a reason: it never hands the bind a host_read object it must promote past the budget.
void test_head_embed_tight_pinned() {
  int solved = 0;
  for (uint64_t pinned_mib : {6144ull, 3072ull, 1536ull, 768ull}) {
    DenseRig rig(shape30b(280 * kMiB), machine(25.0, 20.0, 60.0, 200.0));
    rig.budgets(7 * kGiB, pinned_mib * kMiB, 14 * kGiB);
    rig.req.state.decode_streamed_weights = true;
    const UnifiedPlan p = rig.solve();
    const std::string what = "30B, 8G + 16G, " + std::to_string(pinned_mib) + " MiB pinned";
    if (pinned_mib >= 3072ull) {
      check(p.ok && census(p).streamed > 0 && census(p).pageable > 0,
            what + ": reasonable pinned budget must solve via pageable streaming: " + p.error);
    }
    if (!p.ok) {
      std::printf("%s: refused: %s\n", what.c_str(), p.error.c_str());
      check(!p.error.empty(), what + ": a refusal says why");
      continue;
    }
    ++solved;
    check_30b_layout(p, 7 * kGiB, pinned_mib * kMiB, 14 * kGiB, what);
  }
  check(solved >= 2, "tight pinned sweep: non-vacuous (solved " + std::to_string(solved) + " budgets)");

  // Muse-30B-Q4_K shape (52 layers x 270 MiB, 936 MiB embed/head) on 8G + 32G with a tight 4 GiB pinned cap:
  // spills overflow layers to pageable RAM and streams cleanly through the decode dense ring.
  {
    DenseRig muse(shape30b(270 * kMiB), machine(25.0, 20.0, 60.0, 200.0));
    muse.budgets(7 * kGiB, 4096ull * kMiB, 30 * kGiB);
    muse.req.state.decode_streamed_weights = true;
    const UnifiedPlan p = muse.solve();
    const std::string what = "Muse-30B-Q4_K (52 x 270 MiB), 8G + 32G, 4096 MiB pinned";
    check_30b_layout(p, 7 * kGiB, 4096ull * kMiB, 30 * kGiB, what);
    if (p.ok) {
      const Census c = census(p);
      check(c.streamed > 0 && c.pageable > 0, what + ": spills to pageable and streams");
    }
  }
}

void test_multi_session_keeps_batched_host_read() {
  // 1. Direct choose_dense_paths physics:
  //    fast_dma (26 GB/s H2D vs 13 GB/s mapped read) streams at decode_sessions=1, but at decode_sessions=2 batched
  //    host_read shares one PCIe sweep across 2 sessions so pinned objects stay host_read.
  const HardwareSpeeds fast_dma = machine(26.0, 13.0, 1.0, 1.0, false);
  DenseChoiceRequest req;
  for (int i = 0; i < 4; ++i) req.objects.push_back(layer_object(i, i, false));
  req.rows = 1;
  req.base_serial_ms = 4.0;
  req.streaming_allowed = true;
  req.arena_cost_ms = 0.5;

  req.decode_sessions = 1;
  const DenseChoice s1 = choose_dense_paths(req, fast_dma);
  check(s1.any_streamed, "multi-session pricing: fast_dma at S=1 picks streamed");

  req.decode_sessions = 2;
  const DenseChoice s2 = choose_dense_paths(req, fast_dma);
  check(!s2.any_streamed && count_path(s2, DensePath::host_read) == 4,
        "multi-session pricing: fast_dma at S=2 keeps batched host_read");

  // Pageable overflow still streams at S=2 (host_read cannot read pageable memory).
  DenseChoiceRequest pg_req = req;
  pg_req.objects[1].pageable = true;
  const DenseChoice s2_pg = choose_dense_paths(pg_req, fast_dma);
  check(s2_pg.any_streamed && s2_pg.path[1] == DensePath::streamed && std::isfinite(s2_pg.round_ms),
        "multi-session pricing: pageable overflow still streams at S=2");

  // A launch holds FLYX_MAX_ROWS rows: two sessions' rounds of 8 rows share one sweep, of FLYX_MAX_ROWS rows (a block
  // drafter's verify) none, whatever the sessions decoding together.
  DenseChoiceRequest half = req;
  half.rows = FLYX_MAX_ROWS / 2;
  half.decode_sessions = 1;
  const bool half_alone_streams = choose_dense_paths(half, fast_dma).any_streamed;
  half.decode_sessions = 2;
  check(half_alone_streams && !choose_dense_paths(half, fast_dma).any_streamed,
        "multi-session pricing: two sessions' rounds of half a launch share one host_read sweep");
  DenseChoiceRequest wide = req;
  wide.rows = FLYX_MAX_ROWS;
  wide.decode_sessions = 1;
  const DenseChoice wide_alone = choose_dense_paths(wide, fast_dma);
  wide.decode_sessions = 8;
  const DenseChoice wide_eight = choose_dense_paths(wide, fast_dma);
  check(wide_alone.any_streamed && wide_eight.path == wide_alone.path && wide_eight.round_ms == wide_alone.round_ms,
        "multi-session pricing: rounds as wide as a launch share no sweep, priced as one session's");

  // force_streamed (FLYX_DECODE_STREAM=all) still streams all objects at S=2 for tests.
  DenseChoiceRequest forced_req = req;
  forced_req.force_streamed = true;
  const DenseChoice s2_forced = choose_dense_paths(forced_req, fast_dma);
  check(s2_forced.any_streamed && count_path(s2_forced, DensePath::streamed) == 4,
        "multi-session pricing: force_streamed still streams at S=2");

  // 2. End-to-end UnifiedPlanner with caching enabled: decode_sessions is part of the decode layout cache key,
  //    so S=1 streams on 8G+32G fast_dma, S=2 misses the S=1 cache entry and keeps batched host_read, and S=2
  //    under 8G+16G pageable overflow still streams cleanly.
  DenseModel dm;
  DenseRig rig(dm, fast_dma);
  rig.budgets(7 * kGiB, 13 * kGiB, 30 * kGiB);
  rig.req.state.decode_streamed_weights = true;
  UnifiedPlanner planner;

  rig.req.state.decode_sessions = 1;
  const UnifiedPlan p1 = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/true);
  check(p1.ok && census(p1).streamed > 0, "planner multi-session: 8G+32G fast_dma at S=1 streams");

  rig.req.state.decode_sessions = 2;
  const UnifiedPlan p2 = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/true);
  const Census c2 = census(p2);
  check(p2.ok && c2.streamed == 0 && c2.host_read > 0,
        "planner multi-session: 8G+32G fast_dma at S=2 keeps batched host_read (and misses S=1 cache)");

  rig.budgets(7 * kGiB, 7 * kGiB, 14 * kGiB);
  const UnifiedPlan p2_pg = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/true);
  const Census c2_pg = census(p2_pg);
  check(p2_pg.ok && c2_pg.streamed > 0 && c2_pg.pageable > 0,
        "planner multi-session: 8G+16G pageable overflow at S=2 still streams cleanly");
}
// The sessions decoding together weighed on layouts the planner solves (UnifiedPlanner::weigh_decode_layouts): plain
// decoding on the machine above, where one session's layout streams and two sessions' keeps batched host_read.
void test_sessions_weighing() {
  constexpr double kSolveMs = 1000.0;  // so long that a few tokens' loss does not pay for a move
  DenseModel dm;
  DenseRig rig(dm, machine(26.0, 13.0, 1.0, 1.0, false));
  rig.budgets(7 * kGiB, 13 * kGiB, 30 * kGiB);
  rig.req.state.decode_streamed_weights = true;
  LayoutRounds rounds;
  rounds.plans.resize(1);
  rounds.estimate = rig.req.estimate_step_work;
  rounds.speeds = &rig.hw;
  const int64_t post_ctx = rig.req.work.post_ctx();

  // The weighing written out on another planner's solves.
  const Workload one = workload_prior(/*drafts=*/false, 0, {}, /*first_output_weight=*/0.0);
  DecodeLayoutRound round = class_round(one, ReplyClass::plain);
  PlanRequest alone = rig.req, pair = rig.req;
  round.stamp(&alone);
  round.sessions = 2;
  round.stamp(&pair);
  UnifiedPlanner solver;
  const UnifiedPlan from = solver.solve_decode_layout(alone, post_ctx), to = solver.solve_decode_layout(pair, post_ctx);
  check(from.ok && to.ok && from.manifest && to.manifest, "sessions weighing: the layouts for one and for two solve");
  if (!from.ok || !to.ok || !from.manifest || !to.manifest) return;
  const auto plain = [](double tokens) {
    return DecodedMix{.tokens = tokens, .round_tokens = tokens, .rounds = {tokens}};
  };
  const LayoutRoundPrices from_prices = price_layout_rounds(rounds, from, *from.manifest, kLayoutPriceContext, {}, 2);
  const LayoutRoundPrices to_prices = price_layout_rounds(rounds, to, *to.manifest, kLayoutPriceContext, {}, 2);
  const double rate = layout_rate(rounds, from_prices, plain(1.0), 2);
  const double other = layout_rate(rounds, to_prices, plain(1.0), 2);
  const double move_ms = layout_move_ms(from, to, rig.hw, {}) + kSolveMs;
  check(other > rate, "sessions weighing: two sessions decode faster in the layout solved for two");
  if (!(other > rate)) return;
  const double token_ms = 1.0 / rate - 1.0 / other;
  const double few = std::ceil(0.3 * move_ms / token_ms), enough = std::ceil(1.1 * move_ms / token_ms);

  UnifiedPlanner planner;
  planner.start_workload(/*drafts=*/false, 0, {}, /*first_output_weight=*/0.0);
  PlanRequest load = rig.req;
  planner.decode_round().stamp(&load);
  UnifiedPlan entered;
  const LayoutsTaken start = planner.prepare_load_layouts(load, post_ctx, planner.solve_decode_layout(load, post_ctx),
                                                          kSolveMs, rounds, &entered);
  check(start.layouts.size() == 1 && start.rates.empty() && entered.ok && entered.layout_hash == from.layout_hash,
        "sessions weighing: a load decodes in one session's layout");
  int requests = 0;
  bool refused = false;
  double now = 0.0;
  bool shown = true;  // the reply's first output, which weighs 10
  // `tokens` decoded by plain rounds, `sessions` sessions together for half a second, then a weighing with none ahead.
  const auto weigh = [&](int sessions, double tokens) {
    requests = 0;
    planner.sessions_decoding(now, sessions);
    planner.sessions_decoding(now += 500.0, 0);
    if (tokens > 0.0) planner.generation_decoded(plain(tokens), plain(tokens));
    return planner.weigh_decode_layouts({.budget = 0,
                                         .request =
                                             [&] {
                                               ++requests;
                                               PlanRequest r = rig.req;
                                               planner.decode_round().stamp(&r);
                                               if (refused) r.build_manifest = {};  // no solve without one
                                               return r;
                                             },
                                         .rounds = [&] { return rounds; },
                                         .prices_at = kLayoutPriceContext,
                                         .cache_layers = {},
                                         .objective = {.first_output_weight = 10.0},
                                         .first_output_shown = shown,
                                         .given = 1});
  };
  const auto lost = [&](const DecodeHomeChoice& c, double tokens) {
    return c.sessions && c.sessions->timing == MoveTiming::stay && !c.moved() &&
           near(c.sessions->lost_ms, tokens * token_ms, 1e-9);
  };
  const DecodeHomeChoice first = weigh(2, few);
  check(requests == 1 && first.weighing.together == 2 && lost(first, few) && first.sessions->from == 1 &&
            first.sessions->to == 2 && near(first.sessions->rate, rate) && near(first.sessions->other, other) &&
            first.sessions->move_ms == move_ms && !first.taken && !first.drafters,
        "sessions weighing: two together, both layouts solved and rated for two, the loss short of the move");
  refused = true;
  const DecodeHomeChoice none = weigh(2, few);
  check(requests == 1 && none.weighed() && !none.sessions && !none.moved(),
        "sessions weighing: refused solves weigh nothing");
  refused = false;
  check(lost(weigh(2, few), 2.0 * few), "  and leave the loss as it was: the next weighing adds to it");
  const DecodeHomeChoice lone = weigh(1, few);
  check(requests == 0 && !lone.sessions && lost(weigh(2, few), few),
        "sessions weighing: one session, the workload's, forgets the loss");
  check(planner.workload().sessions == 1 && planner.decode_round().sessions == 1,
        "sessions weighing: the layouts are one session's until the move");

  shown = false;
  for (const double more : {enough, 0.0}) {  // asked again, the same: the loss is entered by neither
    const DecodeHomeChoice waits = weigh(2, more);
    check(waits.once_shown && !waits.moved() && !waits.taken && waits.sessions &&
              waits.sessions->timing == MoveTiming::once_shown && planner.workload().sessions == 1 &&
              near(waits.sessions->lost_ms, (few + enough) * token_ms, 1e-9),
          "sessions weighing: before the reply's first output the move waits for it, its loss as it was");
  }
  shown = true;
  // Nothing decoded since: what the waiting weighing measured, the loss before it and the sessions counted.
  const DecodeHomeChoice move = weigh(2, 0.0);
  check(move.weighing.mix.tokens == enough && move.moved() && move.sessions &&
            move.sessions->timing == MoveTiming::now && move.sessions->lost_ms == move_ms && move.taken &&
            move.taken->layouts.size() == 1 && move.taken->layouts[0].round.sessions == 2 && !move.drafters,
        "sessions weighing: the loss pays, the layouts prepared again for two");
  Workload two = one;
  two.sessions = 2;
  const std::vector<PreparedLayout>& prepared = planner.prepared_layouts();
  check(planner.workload() == two && planner.decode_round().sessions == 2 && prepared.size() == 1 &&
            !prepared[0].plan.ok,
        "  two sessions the workload's and the stamp's, the plan dropped");
  const LayoutRoundPrices own = price_layout_rounds(rounds, to, *to.manifest, kLayoutPriceContext, {});
  check(move.install && move.install->ms == own.ms && prepared[0].together.ms == to_prices.ms,
        "  a session's prices of its rounds to install, two sessions' to weigh by");
  const DecodeHomeChoice after = weigh(2, 0.0);
  check(!after.weighed() && !after.sessions && !after.moved() && requests == 0,
        "sessions weighing: nothing decoded since, nothing weighed");
  check(weigh(2, few).weighed() && requests == 0, "sessions weighing: the two are the workload's now");
}

}  // namespace

// FLYX_DECODE_STREAM=all on a card that holds the model whole: every dense layer streams through the ring, the head
// stays where the residency put it, and the walk's lists pull each a step ahead.
void test_decode_stream_all() {
  DenseModel dm;
  dm.layer_bytes = 180 * kMiB;
  DenseRig rig(dm, machine(25.0, 20.0, 40.0, 200.0));
  rig.budgets(15 * kGiB, 13 * kGiB, 30 * kGiB);
  rig.req.state.decode_streamed_weights = true;
  rig.req.state.decode_stream_all = true;
  const UnifiedPlan p = rig.solve();
  check(p.ok, "stream all: the layout solves: " + p.error);
  if (!p.ok) return;
  int layers = 0, streamed = 0;
  for (const auto& o : p.manifest->objects) {
    if (o.kind != ObjectKind::dense_weights) continue;
    ++layers;
    streamed += p.walk_plan.keep[size_t(o.id)] == Keep::streamed;
  }
  std::printf("stream all: %d of %d dense layers streamed, held %.2f GiB\n", streamed, layers,
              double(p.held_peak_bytes) / double(kGiB));
  check(layers == dm.layers && streamed == layers, "stream all: every dense layer streamed");
  check_step_lists(p, "stream all");
  // The flag alone (no streamed decode) changes nothing.
  rig.req.state.decode_streamed_weights = false;
  const UnifiedPlan q = rig.solve();
  rig.req.state.decode_stream_all = false;
  const UnifiedPlan r = rig.solve();
  check(q.ok && r.ok && q.walk_plan.keep == r.walk_plan.keep && q.layout_hash == r.layout_hash,
        "stream all without streamed decode: the earlier layout");
}

// Muse-Glimmer-1.5-30B Q4_K shape (52 dense layers x 259.7 MiB, of which 224.3 MiB = 86.4% is pure Q4_K MLP)
// on 8 GB and 16 GB VRAM cards at R=1 and R=16.  The decode dense ring copies a layer beside the layer before it: over
// PCIe 5.0 x16 a whole layer's copy fits beside a CPU layer, and overflow layers alternate between streamed and CPU;
// over PCIe 4.0 x16 (as over an RTX 5060 Ti's PCIe 5.0 x8) it outlasts one, and every overflow MLP runs on the CPU,
// its rest in the ring.  Either way the layout strictly beats both pure host_read and pure streaming.
void test_muse_30b_mixed_cpu_streamed_overlap() {
  DenseModel muse = shape30b(uint64_t(259.7 * double(kMiB)));
  muse.mlp_num = 864;
  muse.mlp_den = 1000;
  const uint64_t mlp_bytes = muse.layer_bytes * muse.mlp_num / muse.mlp_den;
  const double mlp_flops = 6.0 * double(muse.hidden) * double(muse.inter);

  // Realistic PCIe 4.0 x16 (25 GB/s H2D, 20 GB/s mapped) and PCIe 5.0 x16 (48 GB/s H2D, 38 GB/s mapped, RTX 5070 Ti)
  // paired with DDR5 AVX2/AVX-512 (60 GB/s cold-DRAM, 400 GFLOP/s L2).
  const HardwareSpeeds pcie4 = machine(25.0, 20.0, 60.0, 400.0, /*bit_exact=*/true);
  const HardwareSpeeds pcie5 = machine(48.0, 38.0, 60.0, 400.0, /*bit_exact=*/true);

  struct Card {
    const char* name;
    HardwareSpeeds hw;
    uint64_t vram, pinned, ram;
    bool expect_mixed;
  };
  const Card cards[] = {
      {"Muse-30B Q4_K 8GB+32GB (PCIe 4.0)", pcie4, 7 * kGiB, 14 * kGiB, 30 * kGiB, false},
      {"Muse-30B Q4_K 16GB+32GB (PCIe 5.0)", pcie5, 11 * kGiB, 14 * kGiB, 30 * kGiB, true},
      {"Muse-30B Q4_K 16GB+32GB (PCIe 4.0)", pcie4, 11 * kGiB, 14 * kGiB, 30 * kGiB, false},
  };

  for (const Card& card : cards) {
    // 1. R=1 decode: compare pure host_read, pure streamed (no CPU fits), and CPU + streamed overlap.
    DenseRig hr_rig(muse, card.hw);
    hr_rig.budgets(card.vram, card.pinned, card.ram);
    hr_rig.req.state.decode_streamed_weights = false;
    const UnifiedPlan p_hr = hr_rig.solve();
    check(p_hr.ok, std::string(card.name) + " R=1 pure host_read solves: " + p_hr.error);

    DenseRig st_rig(muse, card.hw);
    st_rig.budgets(card.vram, card.pinned, card.ram);
    st_rig.req.state.decode_streamed_weights = true;
    const UnifiedPlan p_st = st_rig.solve();
    check(p_st.ok, std::string(card.name) + " R=1 streamed-only solves: " + p_st.error);

    DenseRig mix_rig(muse, card.hw);
    mix_rig.budgets(card.vram, card.pinned, card.ram);
    mix_rig.req.state.decode_streamed_weights = true;
    mix_rig.req.work.allow_host_compute = true;
    for (int l = 0; l < muse.layers; ++l)
      mix_rig.req.dense_cpu_fits.push_back({l, mlp_bytes, mlp_flops, muse.hidden, true, true});
    const UnifiedPlan p_mix = mix_rig.solve();
    check_30b_layout(p_mix, card.vram, card.pinned, card.ram, std::string(card.name) + " R=1 CPU+streamed", mlp_bytes);
    const Census cm = census(p_mix);
    std::printf("%s R=1: hybrid %.2f ms (res=%d cpu=%d streamed=%d) vs streamed-only %.2f ms vs host_read %.2f ms\n",
                card.name, p_mix.exec_ms, cm.resident, cm.cpu, cm.streamed, p_st.exec_ms, p_hr.exec_ms);
    check(cm.cpu > 0, std::string(card.name) + " R=1 assigns overflow dense MLPs to CPU");
    check(p_mix.exec_ms < p_hr.exec_ms && p_mix.exec_ms < p_st.exec_ms,
          std::string(card.name) + " R=1 strictly beats both pure host_read and pure streamed");
    if (!card.expect_mixed) {
      check(cm.streamed == 0, std::string(card.name) + " R=1 streams no layer beside the CPU layers");
    } else {
      check(cm.streamed > 0, std::string(card.name) + " R=1 selects mixed DensePath::cpu + DensePath::streamed");
      // Verify Bresenham interleaving: transitions between CPU and streamed overflow layers >= 2 (not clumped!).
      int transitions = 0;
      int prev_kind = -1;
      for (const auto& o : p_mix.manifest->objects) {
        if (o.kind != ObjectKind::dense_weights) continue;
        const size_t id = size_t(o.id);
        if (p_mix.walk_plan.keep[id] == Keep::resident) continue;
        const int cur_kind = (p_mix.walk_plan.keep[id] == Keep::streamed) ? 1 : 0;
        if (prev_kind >= 0 && cur_kind != prev_kind) ++transitions;
        prev_kind = cur_kind;
      }
      check(transitions >= 2, std::string(card.name) + " R=1 interleaves CPU and streamed layers for ring overlap (transitions=" +
                                  std::to_string(transitions) + ")");
    }

    // 2. R=16 speculative verification round: planner adapts cleanly by roofline and beats pure host_read.
    DenseRig r16_hr = hr_rig;
    r16_hr.req.work.round_width = 15;
    r16_hr.req.work.speculation = true;
    const UnifiedPlan p16_hr = r16_hr.solve();

    DenseRig r16_mix = mix_rig;
    r16_mix.req.work.round_width = 15;
    r16_mix.req.work.speculation = true;
    const UnifiedPlan p16_mix = r16_mix.solve();
    check_30b_layout(p16_mix, card.vram, card.pinned, card.ram, std::string(card.name) + " R=16", mlp_bytes);
    check(p16_mix.ok && p16_hr.ok && p16_mix.exec_ms <= p16_hr.exec_ms,
          std::string(card.name) + " R=16 beats or matches pure host_read");
  }

  // 3. Tight pinned budget (8GB VRAM + 16GB RAM = 7 GiB pinned) with CPU fits enabled: pinned fix-up spills
  //    overflow layers (falling back to demoting excess CPU layers to pageable+streamed if needed) and solves cleanly!
  {
    DenseRig tight(muse, pcie4);
    tight.budgets(7 * kGiB, 7 * kGiB, 14 * kGiB);
    tight.req.state.decode_streamed_weights = true;
    tight.req.work.allow_host_compute = true;
    for (int l = 0; l < muse.layers; ++l)
      tight.req.dense_cpu_fits.push_back({l, mlp_bytes, mlp_flops, muse.hidden, true, true});
    const UnifiedPlan p_tight = tight.solve();
    check_30b_layout(p_tight, 7 * kGiB, 7 * kGiB, 14 * kGiB, "Muse-30B Q4_K 8GB+16GB (7 GiB pinned) CPU+streamed",
                     mlp_bytes);
    const Census ct = census(p_tight);
    check(ct.cpu > 0 && ct.streamed > 0 && ct.pageable > 0,
          "8GB+16GB tight pinned mixes pinned CPU MLPs with pageable streamed layers");
  }
}

void test_graph_loss_and_pure_stream_sweep() {
  // (a) Graph-loss pricing: 1 overflow layer saves ~9 ms on CPU, but losing CUDA graphs costs 12 ms -> graphed
  // all-host_read wins; 8 overflow layers save ~72 ms >> 12 ms -> CPU still wins; force_cpu still forces CPU.
  const HardwareSpeeds pcie4 = machine(25.0, 20.0, 60.0, 400.0, /*bit_exact=*/true);
  {
    DenseChoiceRequest req;
    req.objects = {layer_object(0, 0)};
    req.rows = 1;
    req.base_serial_ms = 10.0;
    req.streaming_allowed = true;
    req.arena_cost_ms = 1.0;
    req.rest_ring_cost_ms = 0.5;
    req.graph_loss_ms = 12.0;
    req.allow_auto_cpu = true;
    const DenseChoice c = choose_dense_paths(req, pcie4);
    check(!c.any_cpu && !c.any_streamed && count_path(c, DensePath::host_read) == 1 &&
              near(c.round_ms, c.host_read_round_ms),
          "graph_loss_ms: graphed all-host_read beats ungraphed 1-layer CPU when graph_loss outweighs savings");

    DenseChoiceRequest forced = req;
    forced.force_cpu = true;
    check(choose_dense_paths(forced, pcie4).path[0] == DensePath::cpu,
          "graph_loss_ms: force_cpu still forces CPU MLP");

    DenseChoiceRequest many = req;
    for (int i = 1; i < 8; ++i) many.objects.push_back(layer_object(i, i));
    const DenseChoice cm = choose_dense_paths(many, pcie4);
    check(count_path(cm, DensePath::cpu) == 8 && cm.round_ms < cm.host_read_round_ms,
          "graph_loss_ms: 8 overflow layers amortize graph_loss and still choose CPU");
  }

  // (b) Pure host_read + streamed sweep beats CPU-poisoned sweep at wide drafted dec_rows = 8:
  // object 0 has a modest MLP share (so cpu_ms slightly beats host_read_ms, yet rest_dma_ms is heavy), while
  // object 1 is pageable (must stream) with serial_before_ms hiding its copy when object 0 stays host_read rather
  // than occupying the ring with its rest copy.
  {
    const HardwareSpeeds hw = machine(20.0, 22.0, 60.0, 600.0, /*bit_exact=*/true);
    DenseChoiceRequest req;
    DenseOffloadObject o0 = layer_object(0, 0);
    o0.bytes = 200 * kMiB;
    o0.cpu.mlp_bytes = 50 * kMiB;
    o0.serial_before_ms = 0.5;
    DenseOffloadObject o1 = layer_object(1, 1);
    o1.pageable = true;
    o1.serial_before_ms = 25.0;
    req.objects = {o0, o1};
    req.rows = 8;
    req.base_serial_ms = 26.0;
    req.streaming_allowed = true;
    req.arena_cost_ms = 0.5;
    req.graph_loss_ms = 5.0;
    req.allow_auto_cpu = true;
    const DenseRates rates = DenseRates::of(hw);
    const DensePathPrice p0 = price_dense_paths(o0, 8, hw, rates);
    check(p0.cpu_ms < p0.host_read_ms, "pure stream sweep precondition: o0 cpu_ms < host_read_ms at R=8");
    const DenseChoice c = choose_dense_paths(req, hw);
    check(c.path[0] == DensePath::host_read && c.path[1] == DensePath::streamed && !c.any_cpu,
          "pure host_read+streamed sweep beats CPU-poisoned sweep at wide drafted R=8");
  }

  // (b2) Per-segment launch cost under segmented CUDA graphs: scales linearly with the launches the ring parts the round
  // into (2 a streamed layer; 1 a layer with its MLP on the CPU and 1 after the last) and charges 0 when every object
  // stays host_read.
  {
    const HardwareSpeeds fast_dma = machine(26.0, 13.0, 60.0, 400.0, /*bit_exact=*/true);
    DenseChoiceRequest base;
    for (int i = 0; i < 4; ++i) base.objects.push_back(layer_object(i, i));
    for (DenseOffloadObject& o : base.objects) o.lead_bytes = o.bytes - o.cpu.mlp_bytes;
    base.objects[0].serial_before_ms = 0.5;  // the embedding
    base.rows = 1;
    base.base_serial_ms = 2.0;
    base.streaming_allowed = true;
    base.arena_held = true;
    base.force_streamed = true;
    base.segment_launch_ms = 0.0;
    const DenseChoice s0 = choose_dense_paths(base, fast_dma);
    base.segment_launch_ms = 0.05;
    const DenseChoice s1 = choose_dense_paths(base, fast_dma);
    check(count_path(s1, DensePath::streamed) == 4 && near(s1.round_ms - s0.round_ms, 8.0 * 0.05, 1e-9),
          "segment_launch_ms: 4 streamed layers add 2 * 4 * segment_launch_ms");

    DenseChoiceRequest cpu_req = base;
    cpu_req.force_streamed = false;
    cpu_req.force_cpu = true;
    cpu_req.segment_launch_ms = 0.0;
    const DenseChoice c0 = choose_dense_paths(cpu_req, fast_dma);
    cpu_req.segment_launch_ms = 0.05;
    const DenseChoice c1 = choose_dense_paths(cpu_req, fast_dma);
    check(count_path(c1, DensePath::cpu) == 4 && near(c1.round_ms - c0.round_ms, 5.0 * 0.05, 1e-9),
          "segment_launch_ms: 4 MLPs on the CPU add (4 + 1) * segment_launch_ms");

    DenseChoiceRequest hr_req = base;
    hr_req.force_streamed = false;
    hr_req.streaming_allowed = false;
    hr_req.allow_auto_cpu = false;
    const DenseChoice h1 = choose_dense_paths(hr_req, fast_dma);
    check(!h1.any_streamed && !h1.any_cpu && near(h1.round_ms, h1.host_read_round_ms, 1e-9),
          "segment_launch_ms: all-host_read pays zero segment launch overhead");
  }

  // (c) End-to-end UnifiedPlanner with segmented CUDA graphs: 30B dense model with 3 overflow layers at R=8 on
  // PCIe 5.0 (52 GB/s H2D vs 34.7 GB/s dense host_read) now selects segmented-graphed streaming (keeping
  // FLYX_ROUND_GRAPHS_OWN and clearing FLYX_ROUND_GRAPHS_BATCH) because per-segment launch overhead replaces the
  // flat ~850-launch ungraphed penalty; a link copies cross at half the rate of the reads in place keeps
  // all-host_read; force_host_compute honors CPU MLP.
  {
    DenseModel muse = shape30b(uint64_t(255.0 * double(kMiB)));
    muse.mlp_num = 864;
    muse.mlp_den = 1000;
    const uint64_t mlp_bytes = muse.layer_bytes * muse.mlp_num / muse.mlp_den;
    const double mlp_flops = 6.0 * double(muse.hidden) * double(muse.inter);
    HardwareSpeeds rtx = machine(52.0, 49.7, 60.4, 700.0, /*bit_exact=*/true);
    rtx.dense_host_read_bytes_per_ms = 34.7e6;
    DenseRig rig(muse, rtx);
    // ~13.2 GiB device budget fits ~49/52 dense layers + head, leaving ~3 overflow layers.
    rig.budgets(uint64_t(13.2 * double(kGiB)), 14 * kGiB, 30 * kGiB);
    rig.req.state.decode_streamed_weights = false;
    rig.req.work.round_width = 7;
    rig.req.work.speculation = true;
    const UnifiedPlan p_hr = rig.solve();
    check(p_hr.ok, "30B 3-overflow R=8 host_read solves: " + p_hr.error);

    rig.req.state.decode_streamed_weights = true;
    rig.req.work.allow_host_compute = true;
    for (int l = 0; l < muse.layers; ++l)
      rig.req.dense_cpu_fits.push_back({l, mlp_bytes, mlp_flops, muse.hidden, true, true});
    const UnifiedPlan p = rig.solve();
    check(p.ok, "30B 3-overflow R=8 solves: " + p.error);
    const Census c = census(p);
    std::printf("30B 3-overflow R=8: resident %d host_read %d streamed %d cpu %d, %.2f ms (host_read %.2f ms)\n",
                c.resident, c.host_read, c.streamed, c.cpu, p.exec_ms, p_hr.exec_ms);
    check(c.streamed > 0 && c.cpu == 0 && p.exec_ms < p_hr.exec_ms && round_graph_bits(p) == FLYX_ROUND_GRAPHS_OWN,
          "30B 3-overflow R=8 picks segmented-graphed streaming with FLYX_ROUND_GRAPHS_OWN kept");

    HardwareSpeeds slow = rtx;
    slow.pcie_h2d_bytes_per_ms = 17.4e6;
    DenseRig slow_rig(muse, slow);
    slow_rig.budgets(uint64_t(13.2 * double(kGiB)), 14 * kGiB, 30 * kGiB);
    slow_rig.req.state.decode_streamed_weights = true;
    slow_rig.req.work.allow_host_compute = true;
    slow_rig.req.work.round_width = 7;
    slow_rig.req.work.speculation = true;
    slow_rig.req.dense_cpu_fits = rig.req.dense_cpu_fits;
    const UnifiedPlan p_slow = slow_rig.solve();
    const Census ce = census(p_slow);
    check(p_slow.ok && ce.host_read > 0 && ce.streamed == 0 && ce.cpu == 0 &&
              round_graph_bits(p_slow) == (FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH),
          "30B 3-overflow R=8 on a slow copy link keeps all-host_read with both OWN and BATCH graph bits");

    rig.req.work.force_host_compute = true;
    const UnifiedPlan p_forced = rig.solve();
    check(p_forced.ok, "30B 3-overflow R=8 force_host_compute solves: " + p_forced.error);
    const Census cf = census(p_forced);
    check(cf.cpu > 0 && round_graph_bits(p_forced) == FLYX_ROUND_GRAPHS_OWN,
          "30B 3-overflow R=8 force_host_compute honors forced CPU MLP with FLYX_ROUND_GRAPHS_OWN kept");
  }
}

// The sessions' room for round graphs, lent to a decode layout:
//  - streamed dense decode clears FLYX_ROUND_GRAPHS_BATCH and lends room.batch while keeping FLYX_ROUND_GRAPHS_OWN
//    (segmented graphs) whenever lending room.own cannot beat round_graph_loss_ms (or room.own fits no extra layer);
//  - when lending room.own places extra resident dense layer(s) whose latency gain strictly beats round_graph_loss_ms,
//    solve_staged() sets disable_own_graphs = true (round_graph_bits == 0) and lends room.own + room.batch;
//  - non-ring host_read-only or all-resident layouts keep both OWN and BATCH graphs and lend nothing;
//  - pageable cold-expert staging (pageable_stage_bytes > 0) clears both OWN and BATCH.
void test_graph_room_lent() {
  const auto solve_on = [&](const HardwareSpeeds& hw, uint64_t device, const RuntimeStateSnapshot::GraphRoom& room) {
    DenseRig rig(shape30b(280 * kMiB), hw);
    rig.budgets(device, 13 * kGiB, 30 * kGiB);
    rig.req.state.decode_streamed_weights = true;
    rig.req.state.graph_room = room;
    return rig.solve();
  };
  const auto past_budget = [](const UnifiedPlan& p) {
    const uint64_t need = walk_device_need(p.walk_result);
    return need > 7 * kGiB ? need - 7 * kGiB : 0;
  };

  // 1) High launch overhead (round_graph_loss_ms ~= 42 ms >> 1-2 extra layers' ~11.7-23.5 ms saving):
  //    solve_staged() keeps FLYX_ROUND_GRAPHS_OWN (segmented graphs) and lends ONLY room.batch (never room.own).
  HardwareSpeeds hw_keep_own = machine(25.0, 20.0, 60.0, 200.0);
  hw_keep_own.gpu_launch_overhead_ms = 0.08;
  const UnifiedPlan base_keep = solve_on(hw_keep_own, 7 * kGiB, {});
  check(base_keep.ok && round_graph_bits(base_keep) == FLYX_ROUND_GRAPHS_OWN && !base_keep.walk_plan.disable_own_graphs &&
            base_keep.lent_graph_bytes == 0 && census(base_keep).streamed > 0,
        "8 GB (high launch overhead): dense layers stream with FLYX_ROUND_GRAPHS_OWN kept");

  {
    RuntimeStateSnapshot::GraphRoom own_only;
    own_only.own = 320 * kMiB;
    own_only.batch = 0;
    const UnifiedPlan kept = solve_on(hw_keep_own, 7 * kGiB, own_only);
    check(kept.ok && round_graph_bits(kept) == FLYX_ROUND_GRAPHS_OWN && !kept.walk_plan.disable_own_graphs &&
              kept.lent_graph_bytes == 0 && kept.held_peak_bytes <= 7 * kGiB,
          "when extra layer saving < round_graph_loss_ms: keeps FLYX_ROUND_GRAPHS_OWN and lends zero own room");
  }

  {
    RuntimeStateSnapshot::GraphRoom room;
    room.own = 320 * kMiB;
    room.batch = 400 * kMiB;
    const UnifiedPlan lent = solve_on(hw_keep_own, 7 * kGiB, room);
    std::printf("graph room lent (keep own, batch only): streamed %d -> %d, held %.0f -> %.0f MiB (lent %.0f MiB)\n",
                census(base_keep).streamed, census(lent).streamed, double(base_keep.held_peak_bytes) / double(kMiB),
                double(lent.held_peak_bytes) / double(kMiB), double(lent.lent_graph_bytes) / double(kMiB));
    check(lent.ok && round_graph_bits(lent) == FLYX_ROUND_GRAPHS_OWN && !lent.walk_plan.disable_own_graphs &&
              lent.lent_graph_bytes > 0 && lent.lent_graph_bytes <= 400 * kMiB &&
              lent.lent_graph_bytes == past_budget(lent),
          "high launch overhead: lends ONLY room.batch (never room.own) for segmented dense decode");
    check(census(lent).streamed < census(base_keep).streamed && lent.held_peak_bytes > 7 * kGiB &&
              lent.held_peak_bytes <= 7 * kGiB + 400 * kMiB,
          "batch room keeps more layers on the device, past the budget by no more than room.batch");

    room.own_taken = 0;
    room.batch_taken = 350 * kMiB;
    const UnifiedPlan taken = solve_on(hw_keep_own, 7 * kGiB, room);
    check(taken.ok && round_graph_bits(taken) == FLYX_ROUND_GRAPHS_OWN && taken.lent_graph_bytes <= 50 * kMiB &&
              taken.lent_graph_bytes == past_budget(taken) && walk_device_need(taken.walk_result) <= 7 * kGiB + 50 * kMiB,
          "what batch graphs took of batch room is not lent");
    room.own_taken = 320 * kMiB;
    room.batch_taken = 0;
    const UnifiedPlan own_taken = solve_on(hw_keep_own, 7 * kGiB, room);
    check(room.lent(FLYX_ROUND_GRAPHS_OWN) == 400 * kMiB && room.lent(FLYX_ROUND_GRAPHS_BATCH) == 0 && own_taken.ok &&
              round_graph_bits(own_taken) == FLYX_ROUND_GRAPHS_OWN &&
              own_taken.lent_graph_bytes == past_budget(own_taken) &&
              walk_device_need(own_taken.walk_result) <= 7 * kGiB + 400 * kMiB,
          "taking own room does not reduce the batch room lent (" +
              std::to_string(own_taken.lent_graph_bytes / kMiB) + " MiB)");
    room.own_taken = 0;
    room.batch_taken = 400 * kMiB;
    const UnifiedPlan batch_full = solve_on(hw_keep_own, 7 * kGiB, room);
    check(batch_full.ok && round_graph_bits(batch_full) == FLYX_ROUND_GRAPHS_OWN && batch_full.lent_graph_bytes == 0 &&
              walk_device_need(batch_full.walk_result) <= 7 * kGiB,
          "when batch room is taken and own lending loses on cost, zero bytes are lent");
  }

  // 2) Normal launch overhead (round_graph_loss_ms ~= 7.9 ms):
  //    - small own room (100 MiB, fits no extra 280 MiB layer): keeps FLYX_ROUND_GRAPHS_OWN (never disables graphs for
  //      zero extra residency);
  //    - large own room (600 MiB, fits >= 2 extra layers saving >= 22.5 ms >> 7.9 ms): lends room.own with
  //      disable_own_graphs = true and round_graph_bits == 0, beating the segmented layout on exec_ms.
  const HardwareSpeeds hw = machine(25.0, 20.0, 60.0, 200.0);
  const UnifiedPlan base = solve_on(hw, 7 * kGiB, {});
  check(base.ok && round_graph_bits(base) == FLYX_ROUND_GRAPHS_OWN && !base.walk_plan.disable_own_graphs &&
            base.lent_graph_bytes == 0 && census(base).streamed > 0,
        "8 GB: baseline streamed dense keeps FLYX_ROUND_GRAPHS_OWN");

  {
    RuntimeStateSnapshot::GraphRoom too_small;
    too_small.own = 100 * kMiB;
    too_small.batch = 0;
    const uint64_t exact_budget = base.held_peak_bytes;
    const UnifiedPlan kept = solve_on(hw, exact_budget, too_small);
    check(kept.ok && round_graph_bits(kept) == FLYX_ROUND_GRAPHS_OWN && !kept.walk_plan.disable_own_graphs &&
              kept.lent_graph_bytes == 0 && kept.held_peak_bytes <= exact_budget,
          "own room too small to fit an extra dense layer keeps FLYX_ROUND_GRAPHS_OWN");
  }

  {
    RuntimeStateSnapshot::GraphRoom own_only;
    own_only.own = 600 * kMiB;
    own_only.batch = 0;
    const UnifiedPlan lent_own = solve_on(hw, 7 * kGiB, own_only);
    std::printf("graph room lent (own traded for residency): streamed %d -> %d, %.2f -> %.2f ms (lent %.0f MiB)\n",
                census(base).streamed, census(lent_own).streamed, base.exec_ms, lent_own.exec_ms,
                double(lent_own.lent_graph_bytes) / double(kMiB));
    check(lent_own.ok && lent_own.walk_plan.disable_own_graphs && round_graph_bits(lent_own) == 0 &&
              lent_own.lent_graph_bytes > 0 && lent_own.lent_graph_bytes <= 600 * kMiB &&
              lent_own.lent_graph_bytes == past_budget(lent_own) &&
              census(lent_own).streamed < census(base).streamed && lent_own.exec_ms < base.exec_ms,
          "when extra resident layers beat round_graph_loss_ms: lends own room with disable_own_graphs = true");
  }

  {
    RuntimeStateSnapshot::GraphRoom both;
    both.own = 600 * kMiB;
    both.batch = 400 * kMiB;
    const UnifiedPlan lent_both = solve_on(hw, 7 * kGiB, both);
    both.own_taken = 600 * kMiB;
    const UnifiedPlan batch_only = solve_on(hw, 7 * kGiB, both);
    check(batch_only.ok && round_graph_bits(batch_only) == FLYX_ROUND_GRAPHS_OWN &&
              !batch_only.walk_plan.disable_own_graphs && batch_only.lent_graph_bytes > 0 &&
              batch_only.lent_graph_bytes <= 400 * kMiB,
          "with own_taken == own: keeps FLYX_ROUND_GRAPHS_OWN and lends only batch");
    check(lent_both.ok && lent_both.walk_plan.disable_own_graphs && round_graph_bits(lent_both) == 0 &&
              lent_both.lent_graph_bytes > batch_only.lent_graph_bytes &&
              lent_both.lent_graph_bytes <= 1000 * kMiB && lent_both.lent_graph_bytes == past_budget(lent_both) &&
              lent_both.exec_ms < batch_only.exec_ms,
          "lending own + batch strictly improves on batch-only segmented layout when extra layers beat graph loss");
  }

  // 3) Non-ring host_read-only (even link) and all-resident (20 GiB) layouts keep both OWN and BATCH graphs.
  {
    RuntimeStateSnapshot::GraphRoom room;
    room.own = 600 * kMiB;
    room.batch = 400 * kMiB;
    const UnifiedPlan whole = solve_on(hw, 20 * kGiB, room);
    check(whole.ok && !whole.walk_plan.disable_own_graphs &&
              round_graph_bits(whole) == (FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH) &&
              whole.lent_graph_bytes == 0 && whole.held_peak_bytes <= 20 * kGiB,
          "a budget that holds every layer: the rounds capture both OWN and BATCH graphs, lending nothing");

    const HardwareSpeeds even = machine(13.0, 13.0, 40.0, 200.0, /*bit_exact=*/false);
    const UnifiedPlan hr_only = solve_on(even, 7 * kGiB, room);
    check(hr_only.ok && !hr_only.walk_plan.disable_own_graphs && census(hr_only).streamed == 0 &&
              census(hr_only).cpu == 0 &&
              round_graph_bits(hr_only) == (FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH) &&
              hr_only.lent_graph_bytes == 0,
          "non-ring host_read-only layout never disables own graphs");
  }

  // 4) Pageable cold-expert staging (pageable_stage_bytes > 0) still disables both OWN and BATCH graphs.
  WalkResult staged_wr = base.walk_result;
  staged_wr.pageable_stage_bytes = 4 * kMiB;
  check(round_graph_bits(*base.manifest, base.walk_plan, staged_wr) == 0,
        "pageable_stage_bytes > 0 clears both FLYX_ROUND_GRAPHS_OWN and FLYX_ROUND_GRAPHS_BATCH");
}

// A decode layout that holds every weight ONLY by lending graph_room.own (disable_own_graphs == true,
// lent_graph_bytes > 0, round_graph_bits == 0) must never be cached in UnifiedPlanner::settled_, otherwise a later
// solve on the same planner at a larger device budget where every weight fits natively with OWN | BATCH graphs would
// hit settled_layout() and permanently return the ungraphed, graph-borrowing plan.
void test_settled_cache_ignores_lent_own_graph_plan() {
  DenseModel dm = shape30b(280 * kMiB);
  dm.embed_bytes = 16 * kMiB;
  HardwareSpeeds hw = machine(25.0, 20.0, 1.0, 1.0, /*bit_exact=*/false);
  hw.dense_host_read_bytes_per_ms = 10.0e6;
  DenseRig rig(dm, hw);
  interfaces::BoundModelTree bound{&rig.tree, {}};
  bound.session.session_id = rig.req.work.session_id;
  bound.session.pos_begin = rig.req.work.pos_begin;
  bound.session.context_cap = rig.req.work.max_ctx;
  bound.session.kv_format = rig.req.work.kv_format;
  rig.req.bound_model = &bound;
  rig.req.reusable_tree_manifest = true;
  rig.req.state.decode_streamed_weights = true;

  // Measure the exact device need to hold every weight natively (52 x 280 MiB dense + 936 MiB head + 16 MiB embed).
  rig.budgets(24 * kGiB, 20 * kGiB, 32 * kGiB);
  UnifiedPlanner probe;
  const UnifiedPlan full = probe.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/false);
  check(full.ok && holds_every_weight(full), "settled-cache guard: probe holds every weight natively: " + full.error);
  const uint64_t full_need = walk_device_need(full.walk_result);
  check(full_need > 1000 * kMiB, "settled-cache guard: full device need exceeds 1000 MiB");

  RuntimeStateSnapshot::GraphRoom own_room;
  own_room.own = 1100 * kMiB;
  own_room.batch = 0;
  rig.req.state.graph_room = own_room;

  UnifiedPlanner planner;

  // 1) Tight budget (full_need - 1000 MiB): lending graph_room.own promotes ALL weights to resident with
  //    disable_own_graphs = true (faster than streaming 5 layers over this link).
  const uint64_t tight_budget = full_need - 1000 * kMiB;
  rig.budgets(tight_budget, 20 * kGiB, 32 * kGiB);
  const UnifiedPlan plan1 = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/true);
  check(plan1.ok && plan1.walk_plan.disable_own_graphs && holds_every_weight(plan1) &&
            plan1.lent_graph_bytes > 0 && plan1.lent_graph_bytes <= own_room.own && round_graph_bits(plan1) == 0,
        "settled-cache guard: tight budget lends own graph room to hold every weight ungraphed");

  // 2) Larger budget (full_need + 1 GiB) on the SAME UnifiedPlanner: must NOT hit settled_ with plan1; must solve
  //    natively with !disable_own_graphs, lent_graph_bytes == 0, and OWN | BATCH graphs.
  rig.budgets(full_need + 1 * kGiB, 20 * kGiB, 32 * kGiB);
  const UnifiedPlan plan2 = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/true);
  std::printf("settled-cache guard: tight (lent %.0f MiB, disable_own=%d, bits=%u, %.2f ms) -> large (lent %.0f MiB, "
              "disable_own=%d, bits=%u, %.2f ms, reuses=%llu)\n",
              double(plan1.lent_graph_bytes) / double(kMiB), int(plan1.walk_plan.disable_own_graphs),
              unsigned(round_graph_bits(plan1)), plan1.exec_ms, double(plan2.lent_graph_bytes) / double(kMiB),
              int(plan2.walk_plan.disable_own_graphs), unsigned(round_graph_bits(plan2)), plan2.exec_ms,
              static_cast<unsigned long long>(planner.decode_layout_reuses()));
  check(plan2.ok && !plan2.walk_plan.disable_own_graphs && holds_every_weight(plan2) &&
            plan2.lent_graph_bytes == 0 &&
            round_graph_bits(plan2) == (FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH) &&
            plan2.exec_ms < plan1.exec_ms && planner.decode_layout_reuses() == 0,
        "settled-cache guard: larger budget on same planner solves natively with OWN | BATCH graphs");

  // 3) An even larger budget (full_need + 2 GiB) proves plan2 itself settled cleanly and is reused.
  rig.budgets(full_need + 2 * kGiB, 20 * kGiB, 32 * kGiB);
  const UnifiedPlan plan3 = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/true);
  check(plan3.ok && !plan3.walk_plan.disable_own_graphs && plan3.lent_graph_bytes == 0 &&
            round_graph_bits(plan3) == (FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH) &&
            planner.decode_layout_reuses() == 1,
        "settled-cache guard: native graphed plan settles and is reused at an even larger budget");
}

// When disable_own_graphs == true (lending graph_room.own), step_sum charges round_graph_loss_ms unconditionally to
// both host_read and streamed/cpu_split paths, so choose_dense_paths() must see differential graph_loss_ms == 0.
// Here lending graph_room.own leaves 2 overflow dense layers whose CPU-MLP saving (~16.5 ms) is strictly positive
// yet strictly smaller than round_graph_loss_ms (26.3 ms), while lending own still beats the 12-overflow segmented
// plan by > 30 ms: the winning plan must keep those 2 remaining overflow layers on CPU-MLP (never falling back to
// slower pure host_read).
void test_ungraphed_lending_preserves_dense_offload_paths() {
  DenseModel dm = shape30b(280 * kMiB);
  dm.embed_bytes = 16 * kMiB;
  const uint64_t mlp_bytes = dm.layer_bytes * dm.mlp_num / dm.mlp_den;
  const double mlp_flops = 6.0 * double(dm.hidden) * double(dm.inter);
  HardwareSpeeds hw = machine(25.0, 20.0, 45.0, 400.0, /*bit_exact=*/true);
  hw.gpu_launch_overhead_ms = 0.050;  // 526 estimated launches * 0.050 ms = 26.30 ms round_graph_loss_ms
  DenseRig rig(dm, hw);
  rig.req.state.decode_streamed_weights = true;
  rig.req.work.allow_host_compute = true;
  for (int l = 0; l < dm.layers; ++l)
    rig.req.dense_cpu_fits.push_back({l, mlp_bytes, mlp_flops, dm.hidden, true, true});

  rig.budgets(24 * kGiB, 20 * kGiB, 32 * kGiB);
  const UnifiedPlan full = rig.solve();
  check(full.ok && holds_every_weight(full), "ungraphed dense paths: probe holds every weight: " + full.error);
  const uint64_t full_need = walk_device_need(full.walk_result);
  check(full_need > 3060 * kMiB, "ungraphed dense paths: full device need exceeds 3060 MiB");

  const uint64_t tight_budget = full_need - 3060 * kMiB;
  rig.budgets(tight_budget, 20 * kGiB, 32 * kGiB);
  rig.req.state.graph_room = {};
  const UnifiedPlan graphed = rig.solve();
  const Census cg = census(graphed);
  check(graphed.ok && !graphed.walk_plan.disable_own_graphs && round_graph_bits(graphed) == FLYX_ROUND_GRAPHS_OWN &&
            cg.cpu > 0,
        "ungraphed dense paths: baseline without graph_room uses segmented CPU-MLP decode");

  RuntimeStateSnapshot::GraphRoom own_room;
  own_room.own = 2610 * kMiB;
  own_room.batch = 0;
  rig.req.state.graph_room = own_room;
  const UnifiedPlan plan = rig.solve();
  const Census cp = census(plan);
  std::printf("ungraphed dense paths: graphed (cpu=%d, %.2f ms) -> lent own (lent %.0f MiB, cpu=%d, streamed=%d, "
              "pure_hr=%d, %.2f ms)\n",
              cg.cpu, graphed.exec_ms, double(plan.lent_graph_bytes) / double(kMiB), cp.cpu, cp.streamed,
              cp.host_read - cp.cpu, plan.exec_ms);
  check(plan.ok && plan.walk_plan.disable_own_graphs && round_graph_bits(plan) == 0 &&
            plan.lent_graph_bytes > 0 && plan.lent_graph_bytes <= own_room.own && !holds_every_weight(plan) &&
            plan.exec_ms < graphed.exec_ms,
        "ungraphed dense paths: lending graph_room.own beats segmented plan while leaving overflow layers");
  check((cp.cpu > 0 || cp.streamed > 0) && cp.host_read == cp.cpu && plan.decode_ring_bytes > 0,
        "ungraphed dense paths: remaining overflow layers stay on CPU-MLP/streamed instead of falling back to host_read");
}

// What the decode dense ring carries of each object, and its two slots: a streamed dense object whole, a CPU-MLP
// layer's rest (its bytes less its MLP's), nothing of a resident one, of a host-read layer without a fit, of another
// kind or of a dense object no layer owns.
void test_decode_ring_bytes_table() {
  interfaces::ResourceManifest m;
  WalkPlan wp;
  auto add = [&](ObjectKind kind, interfaces::OwnerKind owner, int layer, uint64_t bytes, Keep keep, uint8_t target) {
    interfaces::ResourceObject o;
    o.id = int(m.objects.size());
    o.kind = kind;
    o.owner.kind = owner;
    o.owner.index = layer;
    o.bytes = bytes;
    m.objects.push_back(o);
    wp.keep.push_back(keep);
    wp.compute_target.push_back(target);
    return o.id;
  };
  using interfaces::OwnerKind;
  const int streamed = add(ObjectKind::dense_weights, OwnerKind::layer, 0, 100 * kMiB + 7, Keep::streamed,
                           FLYX_RES_COMPUTE_GPU);
  const int cpu = add(ObjectKind::dense_weights, OwnerKind::layer, 1, 200 * kMiB, Keep::host_read, FLYX_RES_COMPUTE_CPU);
  const int resident = add(ObjectKind::dense_weights, OwnerKind::layer, 2, 300 * kMiB, Keep::resident,
                           FLYX_RES_COMPUTE_GPU);
  const int unfit = add(ObjectKind::dense_weights, OwnerKind::layer, 3, 120 * kMiB, Keep::host_read,
                        FLYX_RES_COMPUTE_CPU);
  const int experts = add(ObjectKind::expert_group, OwnerKind::layer, 4, 500 * kMiB, Keep::streamed,
                          FLYX_RES_COMPUTE_GPU);
  const int unowned = add(ObjectKind::dense_weights, OwnerKind::model, 0, 400 * kMiB, Keep::host_read,
                          FLYX_RES_COMPUTE_CPU);
  std::vector<DenseCpuFit> fits(1);
  fits[0].physical_layer = 1;
  fits[0].mlp_bytes = 150 * kMiB;
  auto carried = [&](int id) { return decode_ring_carried_bytes(m.objects[size_t(id)], wp, fits); };
  check(carried(streamed) == 100 * kMiB + 7 && carried(cpu) == 50 * kMiB && carried(resident) == 0 &&
            carried(unfit) == 0 && carried(experts) == 0 && carried(unowned) == 0,
        "the ring carries a streamed dense object whole, a CPU-MLP layer's rest, nothing else");
  check(decode_ring_bytes(m, wp, fits) == 100 * kMiB + 256 + 50 * kMiB, "of one part: a slot each, 256-byte strides");
  m.objects[size_t(streamed)].lead_bytes = 30 * kMiB;
  m.objects[size_t(cpu)].lead_bytes = 45 * kMiB;
  check(decode_ring_bytes(m, wp, fits) == 45 * kMiB + 70 * kMiB + 256, "cut in two: the largest lead and largest rest");
  const auto parts = decode_ring_parts(m, wp, fits);
  check(parts.size() == 2 && parts.at(cpu).bytes[0] == 45 * kMiB && parts.at(cpu).bytes[1] == 5 * kMiB &&
            parts.at(streamed).total() == 100 * kMiB + 7,
        "the parts of each object the ring carries");
  wp.keep[size_t(streamed)] = Keep::resident;
  check(decode_ring_bytes(m, wp, fits) == 50 * kMiB, "without the streamed layer: the CPU layer's rest");
  wp.compute_target[size_t(cpu)] = FLYX_RES_COMPUTE_GPU;
  check(decode_ring_bytes(m, wp, fits) == 0, "nothing streamed, no MLP on the CPU: no ring");
}

int main() {
  test_prices_follow_formulas();
  test_cpu_price_follows_measured_widths();
  test_ring_round();
  test_ring_slots();
  test_extreme_ratios_and_crossover();
  test_gate4();
  test_pageable_and_streaming();
  test_cpu_rests_ride_the_ring();
  test_head_resident_beside_cpu_layers();
  test_unread_drafter_weights_give_the_ring_room();
  test_resident_values_leave_out_what_the_ring_displaced();
  test_prepared_layouts_lay_out_cpu_mlps();
  test_plain_rounds_have_their_layout();
  test_short_prompt_streams_cpu_layers();
  test_short_prompt_arena_in_bound_pool();
  test_short_prompt_arena_takes_nearest_room();
  test_decode_8g16g();
  test_decode_8g32g();
  test_measured_dense_rate();
  test_decode_16g_identity();
  test_decode_rows_crossover();
  test_decode_stream_all();
  test_decode_30b_shape();
  test_head_embed_tight_pinned();
  test_multi_session_keeps_batched_host_read();
  test_sessions_weighing();
  test_muse_30b_mixed_cpu_streamed_overlap();
  test_graph_loss_and_pure_stream_sweep();
  test_decode_ring_bytes_table();
  test_graph_room_lent();
  test_settled_cache_ignores_lent_own_graph_plan();
  test_ungraphed_lending_preserves_dense_offload_paths();
  return flyx::test::finish("dense_offload_test");
}
