// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/planner.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/formula/bandwidth.h"
#include "core/plan/formula/tree_formula.h"
#include "core/plan/pool_layout.h"

namespace flyx::plan {

namespace {

using formula::ColdMode;
using formula::CopySet;
using formula::ExpertEntry;
using formula::GroupLive;
using formula::IndexedTree;
using formula::LeafPlace;
using formula::LiveTables;
using formula::MoeGroup;
using formula::NodeId;
using formula::ResidencyDecision;
using formula::TreeEval;
using formula::TreeShape;

constexpr double kInf = std::numeric_limits<double>::infinity();

CopySet bit(NodeId n) { return n < 32 ? CopySet(1u) << n : 0u; }

uint64_t round_up(uint64_t b, uint64_t g) { return g ? (b + g - 1) / g * g : b; }

formula::UsableCapacities live_caps(const formula::HardwareTopology& topo, const RealProbe& real, NodeId dev) {
  std::vector<formula::DeviceMemoryInputs> dm = real.device_memory;
  bool named = false;
  for (const auto& m : dm) named = named || m.node == dev;
  if (!named) {
    formula::DeviceMemoryInputs m;
    m.node = dev;
    m.free_bytes = topo.usable_bytes(dev);
    dm.push_back(m);
  }
  formula::UsableCapacities caps = formula::compute_usable_capacities(dm, real.host_memory);
  if (real.host_memory.avail_ram_bytes == 0 && real.host_memory.pin_limit_bytes == 0)
    caps.pinned = caps.ram_total = UINT64_MAX;
  return caps;
}

}  // namespace

namespace planner_detail {

struct Seg {
  double density;  // ms saved per byte
  uint64_t bytes;
  int item;        // leaf (>= 0) or ~group (< 0)
  int k_lo, k_hi;  // a group's hull segment
};

// The segments depend on the step only through these (the tree, its copy sets and the links are the search's own):
// the lists of the last few keys are kept, so a decision's refills, its other depths and its densities sort once.
struct SegKey {
  int rows = -1, p = -1, s = -1;
  double horizon = 0.0;
  ColdMode mode = ColdMode::kStreamed;
  bool operator==(const SegKey&) const = default;
};
struct SegList {
  SegKey key;
  std::vector<Seg> segs;
  // densities() over these segments (built on first use).
  bool dens_ready = false;
  std::vector<double> dens;
  std::vector<int> order;
};
// What the live tables and the segment lists read besides the tree's weights and the step's key: lists built under
// the same inputs are the same lists, so they are kept from one plan to the next while these hold.
struct TablesInputs {
  uint64_t weights_version = 0;  // 0: nothing built
  formula::NodeId node = 0;
  formula::HostNodes host;
  formula::CopySet other_devices = 0;
  bool offers = false;  // the step carried prefetch offers (their tables are rebuilt every step)
  std::vector<formula::CopySet> copy_sets;
};
struct SegInputs {
  int device = -1;
  double v_pinned = 0.0, v_staged = 0.0, v_mapped = 0.0, v_hbm = 0.0;
  double gather_overhead_ms = 0.0, gather_save_per_object_ms = 0.0;
  formula::VmmGranuleCost vmm;
  uint64_t granule = 0;
  bool free_placement = false;
  double unmap_ms_per_object = 0.0;
  formula::OpThroughput moe[formula::kDtypeBuckets];
};
struct SortKey {
  uint64_t bits;
  uint32_t at;
};

}  // namespace planner_detail

struct PlanScratch::Device {
  LiveTables live;
  planner_detail::TablesInputs live_inputs;  // what `live` was built from
  planner_detail::SegInputs seg_inputs;      // what `seg_lists` were built under, with live_inputs
  std::vector<planner_detail::SegList> seg_lists;
  planner_detail::SegList return_seg_list;   // scratch list when a 2-phase return_target biases residency
  size_t seg_next = 0;
  std::vector<planner_detail::Seg> sorted;   // the segment sort's other buffer
  std::vector<planner_detail::SortKey> keys[2];
  std::vector<uint32_t> histogram;
  std::vector<double> curve;                 // a group's gain curve
  std::vector<size_t> hull;
};

PlanScratch::PlanScratch() = default;
PlanScratch::~PlanScratch() = default;
PlanScratch::PlanScratch(PlanScratch&&) noexcept = default;
PlanScratch& PlanScratch::operator=(PlanScratch&&) noexcept = default;

namespace {

using planner_detail::Seg;
using planner_detail::SegKey;
using planner_detail::SegList;
using planner_detail::SegInputs;
using planner_detail::SortKey;
using planner_detail::TablesInputs;

// Sorts `segs` densest first, keeping equal densities in their order (std::stable_sort's result): a radix sort of the
// densities' bit patterns (a positive double orders as its bits), 11 bits a pass, skipping a pass whose digit every
// segment shares.  Branch-free, so as fast on a new step's list as on the last one's.  A density that is not positive
// (none: the lists hold savings only) falls back to the comparison sort.
void sort_densest_first(std::vector<Seg>& segs, PlanScratch::Device& sc) {
  const auto denser = [](const Seg& a, const Seg& b) { return a.density > b.density; };
  const size_t n = segs.size();
  if (n < 64 || n > size_t(UINT32_MAX)) {
    std::stable_sort(segs.begin(), segs.end(), denser);
    return;
  }
  constexpr int kBits = 11, kPasses = 6;
  constexpr size_t kBuckets = size_t(1) << kBits;
  std::vector<SortKey>& a = sc.keys[0];
  std::vector<SortKey>& b = sc.keys[1];
  a.resize(n);
  b.resize(n);
  std::vector<uint32_t>& hist = sc.histogram;
  hist.assign(kPasses * kBuckets, 0);
  for (size_t i = 0; i < n; ++i) {
    if (!(segs[i].density > 0.0)) {
      std::stable_sort(segs.begin(), segs.end(), denser);
      return;
    }
    const uint64_t k = ~std::bit_cast<uint64_t>(segs[i].density);  // descending
    a[i] = {k, uint32_t(i)};
    for (int p = 0; p < kPasses; ++p) ++hist[size_t(p) * kBuckets + ((k >> (p * kBits)) & (kBuckets - 1))];
  }
  for (int p = 0; p < kPasses; ++p) {
    uint32_t* h = hist.data() + size_t(p) * kBuckets;
    const int shift = p * kBits;
    if (h[(a[0].bits >> shift) & (kBuckets - 1)] == n) continue;  // one digit for all
    uint32_t sum = 0;
    for (size_t d = 0; d < kBuckets; ++d) {
      const uint32_t c = h[d];
      h[d] = sum;
      sum += c;
    }
    for (size_t i = 0; i < n; ++i) b[h[(a[i].bits >> shift) & (kBuckets - 1)]++] = a[i];
    a.swap(b);
  }
  std::vector<Seg>& out = sc.sorted;
  out.resize(n);
  for (size_t i = 0; i < n; ++i) out[i] = segs[a[i].at];
  segs.swap(out);
}

struct Candidate {
  TreeShape shape;
  ColdMode mode = ColdMode::kStreamed;
  ResidencyDecision dec;
  TreeEval ev;
  double score = kInf;
};

// One GPU's search.
struct DeviceSearch {
  const TreeIndex& idx;
  const IndexedTree& tree;
  const HardwareProbe& hw;
  const RealProbe& real;
  const Formula& f;
  int device = -1, cpu = -1;
  NodeId node = 0;
  std::unique_ptr<PlanScratch::Device> own;  // without a caller's scratch
  PlanScratch::Device& sc;
  LiveTables& live;
  uint64_t c_vram = 0, granule = 0;
  double v_pinned = 0.0, v_staged = 0.0;  // the stream rates a cold group gets (h2d alone, staged through the ring)
  double v_mapped = 0.0;                  // the in-place read rate (0: no in-place link)
  double v_hbm = 0.0;                     // the device's own memory
  formula::VmmGranuleCost vmm;
  const formula::Link* in_place = nullptr;  // the in-place read link from pinned host memory (nullptr: none)
  bool any_staged = false;
  int candidates = 0, evaluated = 0;
  bool early_stopped = false;
  TreeShape runner_up{0, 0, 0, 0};  // the best width other than the winner's (pass_rows 0: none searched)
  double runner_up_score = kInf;
  std::optional<formula::FourTierResult> refused_space;  // the first refused candidate's space, for the refusal

  DeviceSearch(const TreeIndex& i, const HardwareProbe& h, const RealProbe& r, const Formula& fo, int dev, int c,
               PlanScratch::Device* scratch)
      : idx(i), tree(i.tree()), hw(h), real(r), f(fo), device(dev), cpu(c),
        own(scratch ? nullptr : std::make_unique<PlanScratch::Device>()), sc(scratch ? *scratch : *own),
        live(sc.live) {
    node = hw.devices[size_t(device)].home_node;
    // The live tables of the last step are this one's where it has the same weights, copies and nodes.
    const bool same_tables = same_live_inputs();
    if (!same_tables) {
      formula::build_live_tables(live, tree, hw.topo, real.copy_sets, node, real.offers);
      TablesInputs& in = sc.live_inputs;
      in.weights_version = idx.weights_version();
      in.node = node;
      in.host = live.host;
      in.other_devices = other_devices();
      in.offers = !real.offers.empty();
      in.copy_sets = real.copy_sets;
    }
    sc.seg_lists.reserve(kSegLists);
    const formula::UsableCapacities caps = live_caps(hw.topo, real, node);
    c_vram = caps.vram_of(node);
    const formula::MemoryNode* n = hw.topo.node(node);
    granule = n ? n->granule_bytes : 0;
    if (n && n->supports_vmm) vmm = n->vmm;
    const formula::Link* h2d = hw.topo.find_link(live.host.pinned, node);
    const formula::Link* stg = hw.topo.find_link(live.host.pageable, live.host.pinned);
    const formula::Link* inp = in_place = hw.topo.find_in_place_link(live.host.pinned, node);
    for (const GroupLive& g : live.groups)
      any_staged = any_staged || (!g.unpinned_suffix.empty() && g.unpinned_suffix[0] > 0);
    for (uint8_t s : live.leaf_source) any_staged = any_staged || s == 2 || s == 3;
    any_staged = any_staged || (caps.pinned < live.pinned_weight_bytes);
    std::vector<formula::ActiveTransfer> act;
    if (h2d) act.push_back({h2d->id, 0.0});
    if (stg && any_staged) act.push_back({stg->id, 0.0});
    for (const auto& t : real.background_transfers) act.push_back(t);
    const std::vector<double> rate = formula::allocate_bandwidth(hw.topo, act);
    v_pinned = h2d ? rate[0] : 0.0;
    v_staged = stg && any_staged ? std::min(v_pinned, rate[h2d ? 1 : 0]) : v_pinned;
    if (inp) {
      std::vector<formula::ActiveTransfer> mact{{inp->id, 0.0}};
      for (const auto& t : real.background_transfers) mact.push_back(t);
      v_mapped = formula::allocate_bandwidth(hw.topo, mact)[0];
    }
    v_hbm = hw.devices[size_t(device)].mem_bw_bps;
    // Another step's lists are rebuilt on first use unless every input they read is the same; a list stays where it
    // is while the search reads it.
    SegInputs in;
    in.device = device;
    in.v_pinned = v_pinned, in.v_staged = v_staged, in.v_mapped = v_mapped, in.v_hbm = v_hbm;
    if (in_place) in.gather_overhead_ms = in_place->gather_overhead_ms, in.gather_save_per_object_ms = in_place->gather_save_per_object_ms;
    in.vmm = vmm;
    in.granule = granule;
    in.free_placement = f.free_placement;
    in.unmap_ms_per_object = f.unmap_ms_per_object;
    for (int b = 0; b < formula::kDtypeBuckets; ++b)
      in.moe[b] = hw.devices[size_t(device)].ops[int(formula::OpKind::kMoe)][b];
    if (!same_tables || !same_seg_inputs(in, sc.seg_inputs)) {
      for (SegList& l : sc.seg_lists) l.key = SegKey{};
      sc.seg_inputs = std::move(in);
    }
  }

  formula::CopySet other_devices() const {
    formula::CopySet others = 0;
    for (const formula::MemoryNode& n : hw.topo.nodes)
      if (n.kind == formula::NodeKind::kDevice && n.id != node) others |= bit(n.id);
    return others;
  }
  bool same_live_inputs() const {
    const TablesInputs& in = sc.live_inputs;
    const formula::HostNodes h = formula::host_nodes(hw.topo);
    return in.weights_version != 0 && in.weights_version == idx.weights_version() && in.node == node &&
           in.host.pinned == h.pinned && in.host.pageable == h.pageable && in.host.disk == h.disk &&
           in.other_devices == other_devices() && !in.offers && real.offers.empty() && in.copy_sets == real.copy_sets &&
           live.groups.size() == tree.groups.size() && live.leaf_source.size() == tree.leaves.size();
  }
  static bool same_curve(const formula::PiecewiseLinear& a, const formula::PiecewiseLinear& b) { return a.knots == b.knots; }
  static bool same_seg_inputs(const SegInputs& a, const SegInputs& b) {
    if (a.device != b.device || a.v_pinned != b.v_pinned || a.v_staged != b.v_staged || a.v_mapped != b.v_mapped ||
        a.v_hbm != b.v_hbm || a.gather_overhead_ms != b.gather_overhead_ms ||
        a.gather_save_per_object_ms != b.gather_save_per_object_ms || a.vmm.map_ms_per_granule != b.vmm.map_ms_per_granule ||
        a.vmm.unmap_ms_per_granule != b.vmm.unmap_ms_per_granule ||
        a.vmm.access_ms_per_granule != b.vmm.access_ms_per_granule || a.granule != b.granule ||
        a.free_placement != b.free_placement || a.unmap_ms_per_object != b.unmap_ms_per_object)
      return false;
    for (int i = 0; i < formula::kDtypeBuckets; ++i) {
      const formula::OpThroughput &x = a.moe[i], &y = b.moe[i];
      if (x.set != y.set || x.launch_ms != y.launch_ms || !same_curve(x.rows_curve, y.rows_curve) ||
          !same_curve(x.ctx_factor, y.ctx_factor))
        return false;
    }
    return true;
  }

  bool can_read_in_place() const { return v_mapped > 0.0; }

  static double per_ms(double bytes, double bps) {
    if (!(bytes > 0.0)) return 0.0;
    return bps > 0.0 ? bytes / bps * 1000.0 : kInf;
  }

  // ---- residency: one continuous fill over every leaf and every group's exact gain curve ----

  // A group's visit at one width, read in O(1) per k: its touch tables at `rows` and the GEMM's rate there.
  struct GroupAt {
    const MoeGroup* g = nullptr;
    MoeGroup::TouchView touch;
    double rows = 0.0, gemm = 0.0, all = 0.0;
  };
  GroupAt group_at(const MoeGroup& g, double rows) const {
    GroupAt a;
    a.g = &g;
    a.rows = rows;
    a.touch = g.touch(rows);
    a.gemm = hw.devices[size_t(device)].op(formula::OpKind::kMoe, g.dtype).flops_per_ms(rows, 0.0);
    a.all = a.touch.bytes(0);
    return a;
  }
  // A visit of `a.rows` rows with the group's first k experts resident and the rest cold in `mode`: what keeping
  // them saves is the cold part's time at k = 0 less at k (in place: the touched bytes over the link, the gather's
  // per-visit overhead and the all-resident cliff; streamed: the touched bytes over H2D), plus the hot part's HBM reads.
  double group_visit_ms(const GroupAt& a, int k, ColdMode mode) const {
    const MoeGroup& g = *a.g;
    const double cold = a.touch.bytes(k);
    if (mode == ColdMode::kHostRead) {
      // Under kHostRead the GPU computes ALL routed experts (matching evaluate_tree), reading resident weights from
      // HBM and cold weights over the in-place link.
      const double all_flops = a.rows * g.prefix_p.back() * g.flops_per_pair;
      const double gpu_c = std::max(per_ms(a.all - cold, v_hbm), a.gemm > 0.0 ? all_flops / a.gemm : 0.0);
      if (!(cold > 0.0)) return gpu_c;
      const formula::Link* inp = in_place;
      const double mapped = per_ms(cold, v_mapped);
      double c = mapped;
      if (inp && inp->gather_overhead_ms > 0.0 && inp->gather_save_per_object_ms > 0.0) {
        const double gather = std::max(per_ms(cold, v_pinned), mapped + (1.0 - a.touch.all_hit(k)) * inp->gather_overhead_ms -
                                                                    inp->gather_save_per_object_ms * a.touch.experts(k));
        c = std::min(c, gather);
      }
      return gpu_c + c;
    }
    const double hot_flops = a.rows * g.prefix_p[size_t(k)] * g.flops_per_pair;
    const double hot = std::max(per_ms(a.all - cold, v_hbm), a.gemm > 0.0 ? hot_flops / a.gemm : 0.0);
    if (!(cold > 0.0)) return hot;
    // Streamed (and the CPU's alternative, decided after the fill): the cold experts' copy, overlapped or not, and
    // their compute once they land (computed either way: keeping an expert saves its copy, never its FLOPs).
    const double cold_flops = a.rows * (g.prefix_p[size_t(g.count)] - g.prefix_p[size_t(k)]) * g.flops_per_pair;
    return hot + (a.gemm > 0.0 ? cold_flops / a.gemm : 0.0) + per_ms(cold, v_pinned);
  }
  double group_visit_ms(const MoeGroup& g, int k, double rows, ColdMode mode) const {
    return group_visit_ms(group_at(g, rows), k, mode);
  }

  // save[k] += count * (C(0) - C(k)) for k = 1..count: group_visit_ms over the whole prefix, the same operations in
  // the same order, read straight off the touch columns where the rows lie on the grid (a decode round's rows).
  void add_visit_savings(const GroupAt& a, ColdMode mode, double count, double* save) const {
    const MoeGroup& g = *a.g;
    const size_t n = size_t(g.count);
    const double c0 = group_visit_ms(a, 0, mode);
    const MoeGroup::TouchView& t = a.touch;
    // Streamed, only the touched bytes enter (TouchView::bytes inline, interpolated or not); in place, also the
    // experts and the cliff, read straight off the columns on the grid.
    const bool streamed = mode != ColdMode::kHostRead;
    if (!t.group || (!streamed && (t.w > 0.0 || t.scale != 1.0 || !t.h0))) {
      for (size_t k = 1; k <= n; ++k) save[k] += count * (c0 - group_visit_ms(a, int(k), mode));
      return;
    }
    const double* pp = g.prefix_p.data();
    const double rows = a.rows, gemm = a.gemm, all = a.all, fpp = g.flops_per_pair;
    if (!streamed) {
      const double* cold_b = t.b0;
      const double* cold_e = t.c0;
      const double* hit = t.h0;
      const formula::Link* inp = in_place;
      const bool gather = inp && inp->gather_overhead_ms > 0.0 && inp->gather_save_per_object_ms > 0.0;
      const double over = gather ? inp->gather_overhead_ms : 0.0, per_obj = gather ? inp->gather_save_per_object_ms : 0.0;
      const double all_flops_ms = gemm > 0.0 ? rows * pp[n] * fpp / gemm : 0.0;
      for (size_t k = 1; k <= n; ++k) {
        const double cold = cold_b[k];
        const double gpu_c = std::max(per_ms(all - cold, v_hbm), all_flops_ms);
        double v = gpu_c;
        if (cold > 0.0) {
          const double mapped = per_ms(cold, v_mapped);
          double c = mapped;
          if (gather) c = std::min(c, std::max(per_ms(cold, v_pinned), mapped + (1.0 - hit[k]) * over - per_obj * cold_e[k]));
          v = gpu_c + c;
        }
        save[k] += count * (c0 - v);
      }
      return;
    }
    const double *b0 = t.b0, *b1 = t.b1;
    const double w = t.w, scale = t.scale;
    for (size_t k = 1; k <= n; ++k) {
      const double cold = k < n ? scale * (w > 0.0 ? b0[k] + w * (b1[k] - b0[k]) : b0[k]) : 0.0;
      const double hot = std::max(per_ms(all - cold, v_hbm), gemm > 0.0 ? rows * pp[k] * fpp / gemm : 0.0);
      double v = hot;
      if (cold > 0.0) {
        const double cold_flops = rows * (pp[n] - pp[k]) * fpp;
        v = hot + (gemm > 0.0 ? cold_flops / gemm : 0.0) + per_ms(cold, v_pinned);
      }
      save[k] += count * (c0 - v);
    }
  }

  // What moving one off-device object in costs once (its copy, its staging, the pool's page-table work), and what
  // dropping one on the device costs once (unmapping it, writing back a single copy): residency pays the first, keeping
  // saves the second, each spread over the steps the layout serves (hysteresis: no thrashing across turns).
  double move_in_ms(int obj, uint64_t bytes) const {
    if (obj < 0 || f.free_placement) return 0.0;
    const CopySet c = size_t(obj) < real.copy_sets.size() ? real.copy_sets[size_t(obj)] : bit(live.host.disk);
    if (c & bit(node)) return 0.0;
    double ms = per_ms(double(bytes), (c & bit(live.host.pinned)) ? v_pinned : v_staged);
    if (vmm.valid() && granule) ms += double(bytes) / double(granule) * (vmm.map_ms_per_granule + vmm.access_ms_per_granule);
    return ms;
  }
  double drop_ms(int obj, uint64_t bytes) const {
    if (obj < 0 || f.free_placement) return 0.0;
    const CopySet c = size_t(obj) < real.copy_sets.size() ? real.copy_sets[size_t(obj)] : 0;
    if (!(c & bit(node))) return 0.0;
    double ms = (c & ~bit(node)) ? 0.0 : per_ms(double(bytes), v_pinned);  // its only copy: written back
    if (vmm.valid() && granule) ms += double(bytes) / double(granule) * vmm.unmap_ms_per_granule;
    else ms += f.unmap_ms_per_object;
    return ms;
  }

  struct FillStats {
    double gain_ms = 0.0;        // what the fill saves a step over keeping nothing (moves amortized)
    uint64_t taken_bytes = 0;    // packed bytes it keeps
    uint64_t skipped_bytes = 0;  // packed bytes of the saving segments it left out (the budget ran short)
  };

  static constexpr size_t kSegLists = 8;
  // decide()'s refills toward its arena fixed point.
  static constexpr int kMaxArenaRefills = 8;

  // What keeping an object resident during a wide pass saves on the causal tail restore toward `return_target`.
  double return_save_ms(uint64_t bytes, bool wanted_by_target, bool already_on_dev) const {
    if (wanted_by_target) {
      double ms = per_ms(double(bytes), v_pinned);
      if (vmm.valid() && granule) ms += double(bytes) / double(granule) * (vmm.map_ms_per_granule + vmm.access_ms_per_granule);
      return ms;
    }
    if (!already_on_dev && vmm.valid() && granule)
      return -double(bytes) / double(granule) * vmm.unmap_ms_per_granule;
    return 0.0;
  }

  // Every item a fill may take, by marginal saving per byte (densest first): each leaf's reads and each group's gain
  // curve over its prefix (exact at the step's rows) cut into the segments of its upper concave hull, the moves
  // amortized over `horizon` steps (plus causal return savings when returning to `return_target`).
  const std::vector<Seg>& segments(const TreeShape& shape, const RequestShape& req, double horizon, ColdMode mode,
                                   const ResidencyDecision* return_target = nullptr) const {
    return seg_list(shape, req, horizon, mode, return_target).segs;
  }
  SegList& seg_list(const TreeShape& shape, const RequestShape& req, double horizon, ColdMode mode,
                    const ResidencyDecision* return_target = nullptr) const {
    const int R = std::max(req.rows, 1);
    const int p = std::clamp(shape.pass_rows, 1, R);
    const int full_passes = R / p, rest = R - full_passes * p;
    // In place, every slice's kernels read the cold bytes; streamed, a pass pulls them once (at its rows), so the
    // slice width does not enter the list.
    const int s_max = mode == ColdMode::kHostRead
                          ? std::clamp(shape.slice_rows, 1, std::min(p, std::max(req.max_slice_rows, 1)))
                          : p;
    const SegKey key{R, p, s_max, horizon, mode};
    SegList* free_list = nullptr;
    if (return_target) {
      free_list = &sc.return_seg_list;
      if (free_list->key == key) return *free_list;
    } else {
      std::vector<SegList>& lists = sc.seg_lists;
      for (SegList& l : lists)
        if (l.key == key) return l;
      // A free list (one whose key a new step dropped) first, else a new one, else the oldest is overwritten.
      for (SegList& l : lists)
        if (!free_list && l.key == SegKey{}) free_list = &l;
      if (!free_list && lists.size() < kSegLists) free_list = &lists.emplace_back();
      if (!free_list) {
        free_list = &lists[sc.seg_next];
        sc.seg_next = (sc.seg_next + 1) % kSegLists;
      }
    }
    SegList& slot = *free_list;
    // A pass of `rows` rows runs ceil(rows / s) slices (s: the pass itself when streamed).
    struct Width {
      double rows;     // a slice's rows
      double count;    // slices of that width over the step
    };
    std::vector<Width> widths;
    auto add_pass = [&](int rows, int times) {
      if (rows <= 0 || times <= 0) return;
      const int full = rows / s_max, tail = rows - full * s_max;
      if (full) widths.push_back({double(s_max), double(full) * times});
      if (tail) widths.push_back({double(tail), double(times)});
    };
    add_pass(p, full_passes);
    add_pass(rest, 1);
    const double passes = double(full_passes + (rest ? 1 : 0));
    const double amort = 1.0 / std::max(horizon, 1.0);

    std::vector<Seg>& segs = slot.segs;
    slot.key = SegKey{};  // invalid until the list is whole
    slot.dens_ready = false;
    segs.clear();

    // Leaves: their reads over the step (in place: each slice; streamed: each pass's pull), hysteresis and tail
    // restore savings on top.
    for (size_t i = 0; i < tree.leaves.size(); ++i) {
      const formula::TreeLeaf& l = tree.leaves[i];
      if (l.weight_bytes == 0 || l.obj < 0) continue;
      const double visits = double(tree.leaf_visits[i]);
      double save = 0.0;
      if (mode == ColdMode::kHostRead) {
        double slices = 0.0;
        for (const Width& w : widths) slices += w.count;
        save = visits * slices * (per_ms(l.read_bytes(), v_mapped) - per_ms(l.read_bytes(), v_hbm));
      } else {
        const bool staged = live.leaf_source[i] == 2 || live.leaf_source[i] == 3;
        save = visits * passes * per_ms(l.pull_bytes(), staged ? v_staged : v_pinned);
      }
      save += amort * (drop_ms(l.obj, l.weight_bytes) - move_in_ms(l.obj, l.weight_bytes));
      if (return_target) {
        const bool want = i < return_target->leaf_place.size() &&
                          return_target->leaf_place[i] == uint8_t(LeafPlace::kResident);
        save += return_save_ms(l.weight_bytes, want, live.leaf_source[i] == 0);
      }
      if (!(save > 0.0)) continue;
      const uint64_t b = (l.weight_bytes + 255u) & ~uint64_t(255);
      segs.push_back({save / double(b), b, int(i), 0, 0});
    }

    // Groups: the gain curve G(k) = uses * (C(0) - C(k)) + hysteresis(k) + return_save(k), its upper concave hull in
    // packed bytes.
    std::vector<double>& curve = sc.curve;
    std::vector<size_t>& hull = sc.hull;
    for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
      const MoeGroup& g = tree.groups[gi];
      if (g.count == 0) continue;
      const double visits = double(tree.group_visits[gi]);
      const size_t n = size_t(g.count);
      const int target_k =
          return_target && gi < return_target->group_k.size() ? std::clamp(return_target->group_k[gi], 0, g.count) : 0;
      curve.assign(n + 1, 0.0);
      for (const Width& w : widths) add_visit_savings(group_at(g, w.rows), mode, w.count, curve.data());
      double hyst = 0.0;
      double ret_save = 0.0;
      for (size_t k = 1; k <= n; ++k) {
        const formula::ExpertEntry& e = tree.experts[size_t(g.first) + k - 1];
        if (!f.free_placement) hyst += amort * (drop_ms(e.obj, e.bytes) - move_in_ms(e.obj, e.bytes));
        if (return_target) {
          const bool on_dev = size_t(e.obj) < real.copy_sets.size() && (real.copy_sets[size_t(e.obj)] & bit(node)) != 0;
          ret_save += return_save_ms(e.bytes, int(k) <= target_k, on_dev);
        }
        curve[k] = visits * curve[k] + hyst + ret_save;
      }
      // The upper concave hull from (0, 0) over (prefix_packed[k], curve[k]): a monotone chain.
      hull.assign(1, 0);
      for (size_t k = 1; k <= n; ++k) {
        if (!(curve[k] > curve[hull.back()])) continue;
        while (hull.size() >= 2) {
          const size_t a = hull[hull.size() - 2], b = hull.back();
          const double xa = double(g.prefix_packed[a]), xb = double(g.prefix_packed[b]), xk = double(g.prefix_packed[k]);
          // b lies on or below the chord a -> k: drop it.
          if ((curve[b] - curve[a]) * (xk - xa) <= (curve[k] - curve[a]) * (xb - xa)) hull.pop_back();
          else break;
        }
        hull.push_back(k);
      }
      for (size_t h = 1; h < hull.size(); ++h) {
        const size_t a = hull[h - 1], b = hull[h];
        const uint64_t bytes = g.prefix_packed[b] - g.prefix_packed[a];
        if (!bytes) continue;
        segs.push_back({(curve[b] - curve[a]) / double(bytes), bytes, ~int(gi), int(a), int(b)});
      }
    }
    sort_densest_first(segs, sc);
    slot.key = key;
    return slot;
  }

  // Per tree object: its segment's density (0: worth nothing held); `order`: the objects of the segments, densest
  // first (as the fill takes them).
  std::vector<double> densities(const TreeShape& shape, const RequestShape& req, double horizon, ColdMode mode,
                                std::vector<int>* order, const ResidencyDecision* return_target = nullptr) const {
    SegList& l = seg_list(shape, req, horizon, mode, return_target);
    if (!l.dens_ready) {
      std::vector<double>& out = l.dens;
      std::vector<int>& ord = l.order;
      out.assign(size_t(idx.object_count()), 0.0);
      ord.clear();
      ord.reserve(out.size());
      for (const Seg& s : l.segs) {
        if (s.item >= 0) {
          const int obj = tree.leaves[size_t(s.item)].obj;
          out[size_t(obj)] = s.density;
          ord.push_back(obj);
          continue;
        }
        const MoeGroup& g = tree.groups[size_t(~s.item)];
        for (int k = s.k_lo; k < s.k_hi; ++k) {
          const int obj = tree.experts[size_t(g.first + k)].obj;
          out[size_t(obj)] = s.density;
          ord.push_back(obj);
        }
      }
      l.dens_ready = true;
    }
    if (order) *order = l.order;
    return l.dens;
  }

  // Fills `budget` packed bytes with the decision whose cold weights go `mode`'s way, by marginal saving per byte:
  // greedy over the upper concave hull of every curve (the LP relaxation of the multiple-choice knapsack), then the
  // first item that no longer fits whole is cut to the prefix that does, and smaller items fill what is left.
  // forced_leaves / forced_group_k: optional per-leaf / per-group floors already forced resident outside `budget`.
  ResidencyDecision fill(const TreeShape& shape, const RequestShape& req, double horizon, int64_t budget,
                         ColdMode mode, FillStats* stats = nullptr,
                         const std::vector<uint8_t>* forced_leaves = nullptr,
                         const std::vector<int>* forced_group_k = nullptr,
                         const ResidencyDecision* return_target = nullptr) const {
    ResidencyDecision d;
    d.device = device;
    d.cpu = cpu;
    const uint8_t cold_leaf = uint8_t(mode == ColdMode::kHostRead ? LeafPlace::kHostRead : LeafPlace::kStreamed);
    d.leaf_place.assign(tree.leaves.size(), cold_leaf);
    if (forced_leaves) {
      for (size_t i = 0; i < tree.leaves.size() && i < forced_leaves->size(); ++i)
        if ((*forced_leaves)[i]) d.leaf_place[i] = uint8_t(LeafPlace::kResident);
    }
    d.group_k.assign(tree.groups.size(), 0);
    if (forced_group_k) {
      for (size_t gi = 0; gi < tree.groups.size() && gi < forced_group_k->size(); ++gi)
        d.group_k[gi] = std::clamp((*forced_group_k)[gi], 0, tree.groups[gi].count);
    }
    d.group_cold.assign(tree.groups.size(), uint8_t(mode));
    if (stats) *stats = FillStats{};
    if (budget <= 0) {
      if (stats) stats->skipped_bytes = UINT64_MAX / 4;  // unknown: never "everything fits"
      return d;
    }
    const std::vector<Seg>& segs = segments(shape, req, horizon, mode, return_target);
    auto greedy_pass = [&](int skip_leaf, double& gain_out, uint64_t& left_out, uint64_t& skipped_out,
                           int& skipped_leaves_out, std::vector<int>* taken_leaves_out) {
      ResidencyDecision cur = d;
      gain_out = 0.0;
      left_out = uint64_t(budget);
      skipped_out = 0;
      skipped_leaves_out = 0;
      std::vector<uint8_t> closed(tree.groups.size(), 0);
      for (const Seg& s : segs) {
        if (!(s.density > 0.0)) break;
        if (s.item >= 0) {
          if (forced_leaves && size_t(s.item) < forced_leaves->size() && (*forced_leaves)[size_t(s.item)]) continue;
          if (s.item == skip_leaf || s.bytes > left_out) {
            skipped_out += s.bytes;
            if (s.item != skip_leaf) ++skipped_leaves_out;
            continue;
          }
          left_out -= s.bytes;
          cur.leaf_place[size_t(s.item)] = uint8_t(LeafPlace::kResident);
          gain_out += s.density * double(s.bytes);
          if (taken_leaves_out) taken_leaves_out->push_back(s.item);
          continue;
        }
        const size_t gi = size_t(~s.item);
        if (cur.group_k[gi] >= s.k_hi) continue;  // already forced past this segment
        if (closed[gi] || cur.group_k[gi] < s.k_lo) {
          skipped_out += s.bytes;
          continue;
        }
        const MoeGroup& g = tree.groups[gi];
        const int k0 = cur.group_k[gi];  // == s.k_lo normally, or inside [s.k_lo, s.k_hi) when forced
        const uint64_t base = g.prefix_packed[size_t(k0)];
        const uint64_t rem_b = g.prefix_packed[size_t(s.k_hi)] - base;
        if (rem_b <= left_out) {
          left_out -= rem_b;
          cur.group_k[gi] = s.k_hi;
          gain_out += s.density * double(rem_b);
          continue;
        }
        // The longest prefix inside [k0, s.k_hi] that fits.
        const auto first = g.prefix_packed.begin() + k0, last = g.prefix_packed.begin() + s.k_hi + 1;
        const int k = int(std::upper_bound(first, last, base + left_out) - g.prefix_packed.begin()) - 1;
        if (k > k0) {
          left_out -= g.prefix_packed[size_t(k)] - base;
          cur.group_k[gi] = k;
          gain_out += s.density * double(g.prefix_packed[size_t(k)] - base);
        }
        skipped_out += rem_b - (g.prefix_packed[size_t(std::max(k, k0))] - base);
        closed[gi] = 1;
      }
      return cur;
    };

    double gain_total = 0.0;
    uint64_t left = 0, skipped = 0;
    int skipped_leaves = 0;
    std::vector<int> taken_leaves;
    ResidencyDecision best_d = greedy_pass(-1, gain_total, left, skipped, skipped_leaves, &taken_leaves);
    // 1-swap improvement when heterogeneous 0-1 leaves left unspent room and skipped a leaf (0 cost when none skipped).
    if (left > 0 && skipped_leaves > 0 && !taken_leaves.empty() && taken_leaves.size() <= 16) {
      for (int drop_leaf : taken_leaves) {
        double alt_gain = 0.0;
        uint64_t alt_left = 0, alt_skipped = 0;
        int alt_sl = 0;
        ResidencyDecision alt_d = greedy_pass(drop_leaf, alt_gain, alt_left, alt_skipped, alt_sl, nullptr);
        if (alt_gain > gain_total * (1.0 + 1e-12)) {
          best_d = std::move(alt_d);
          gain_total = alt_gain;
          left = alt_left;
          skipped = alt_skipped;
        }
      }
    }
    if (stats) {
      stats->gain_ms = gain_total;
      stats->taken_bytes = uint64_t(budget) - left;
      stats->skipped_bytes = skipped;
    }
    return best_d;
  }

  bool host_compute_allowed(const RequestShape& req) const {
    return cpu >= 0 && f.allow_host_compute &&
           (req.cold_modes == 0 || ((req.cold_modes >> int(ColdMode::kHostCompute)) & 1u) != 0);
  }

  // Cold groups on the CPU where its roofline beats the decision's own cold path for them.  Returns how many groups
  // switched to ColdMode::kHostCompute.
  int host_choice(ResidencyDecision& d, const TreeShape& shape, const RequestShape& req) const {
    if (!host_compute_allowed(req)) return 0;
    const formula::ComputeDevice& gdev = hw.devices[size_t(device)];
    const formula::ComputeDevice& cdev = hw.devices[size_t(cpu)];
    const int R = std::max(req.rows, 1);
    const int p = std::clamp(shape.pass_rows, 1, R);
    const int s_max = std::clamp(shape.slice_rows, 1, std::min(p, std::max(req.max_slice_rows, 1)));
    const int n_slices = (p + s_max - 1) / s_max;
    const double dp = double(p);
    int switched = 0;
    for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
      const MoeGroup& g = tree.groups[gi];
      const int k = d.group_k[gi];
      const double cold = g.touched_suffix_bytes(k, dp);
      const double suffix = double(g.suffix_bytes(k));
      if (!(cold > 0.0) || !(suffix > 0.0)) continue;
      const ColdMode mode = ColdMode(d.group_cold[gi]);
      if (mode == ColdMode::kHostCompute) {
        ++switched;
        continue;
      }
      // Compute exact visit cost for CPU (parallel with hot GPU experts) vs the current GPU cold mode.
      double gpu_hot_ms = 0.0;
      double gpu_alt_ms = 0.0;
      for (int j = 0; j < n_slices; ++j) {
        const double sj = double(std::min(s_max, p - j * s_max));
        const double all_s = g.touched_suffix_bytes(0, sj);
        const double cold_s = g.touched_suffix_bytes(k, sj);
        formula::LeafWork wh;
        wh.op = formula::OpKind::kMoe;
        wh.dtype = g.dtype;
        wh.slice_rows = sj;
        wh.flops = sj * g.prefix_p[size_t(k)] * g.flops_per_pair;
        wh.local_bytes = std::max(0.0, all_s - cold_s) + g.act_bytes_per_row * sj;
        gpu_hot_ms += formula::leaf_compute_ms(gdev, wh);

        formula::LeafWork wa = wh;
        wa.flops = sj * g.prefix_p.back() * g.flops_per_pair;
        if (mode == ColdMode::kHostRead) {
          wa.local_bytes = std::max(0.0, all_s - cold_s) + g.act_bytes_per_row * sj;
          double extra = per_ms(cold_s, v_mapped);
          if (in_place && in_place->gather_overhead_ms > 0.0 && in_place->gather_save_per_object_ms > 0.0) {
            const double gather = std::max(
                per_ms(cold_s, v_pinned),
                extra + (1.0 - g.p_all_hit(k, sj)) * in_place->gather_overhead_ms -
                    in_place->gather_save_per_object_ms * g.touched_suffix_experts(k, sj));
            extra = std::min(extra, gather);
          }
          gpu_alt_ms += formula::leaf_compute_ms(gdev, wa) + extra;
        } else {
          wa.local_bytes = all_s + g.act_bytes_per_row * sj;
          gpu_alt_ms += formula::leaf_compute_ms(gdev, wa);
        }
      }
      if (mode == ColdMode::kHostRead) {
        // Pageable cold experts cannot use kHostRead; CPU reads pageable locally.
        if (live.groups[gi].unpinned_suffix[size_t(k)] > 0) gpu_alt_ms = kInf;
      } else {
        const double staged = cold * double(live.groups[gi].unpinned_suffix[size_t(k)]) / suffix;
        gpu_alt_ms += per_ms(cold - staged, v_pinned) + (staged > 0.0 ? per_ms(staged, v_staged) : 0.0);
      }
      formula::LeafWork wc;
      wc.op = formula::OpKind::kMoe;
      wc.dtype = g.dtype;
      wc.slice_rows = dp;
      wc.flops = dp * (g.prefix_p.back() - g.prefix_p[size_t(k)]) * g.flops_per_pair;
      wc.local_bytes = cold + g.act_bytes_per_row * dp;
      const double act_ms = v_pinned > 0.0 ? 2.0 * g.act_bytes_per_row * dp / v_pinned * 1000.0 : 0.0;
      const double cpu_visit_ms = std::max(gpu_hot_ms, formula::leaf_compute_ms(cdev, wc) + act_ms);
      if (cpu_visit_ms < gpu_alt_ms) {
        d.group_cold[gi] = uint8_t(ColdMode::kHostCompute);
        ++switched;
      }
    }
    return switched;
  }

  ResidencyDecision empty_decision(ColdMode mode) const {
    ResidencyDecision none;
    none.device = device;
    none.cpu = cpu;
    none.leaf_place.assign(tree.leaves.size(),
                           uint8_t(mode == ColdMode::kHostRead ? LeafPlace::kHostRead : LeafPlace::kStreamed));
    none.group_k.assign(tree.groups.size(), 0);
    none.group_cold.assign(tree.groups.size(), uint8_t(mode));
    return none;
  }

  // The decision for (p, d) with its cold weights `mode`'s way: filled within the device's budget at the step's
  // capacity rows.
  ResidencyDecision decide(const TreeShape& shape, const RequestShape& req, double horizon, int64_t shrink,
                           ColdMode mode, bool allow_cpu = true,
                           const ResidencyDecision* return_target = nullptr) const {
    const bool has_cpu = cpu >= 0;
    const ResidencyDecision none = empty_decision(mode);
    const formula::TreeSpaceTerms t0 = formula::tree_space_terms(tree, live, shape, none, has_cpu, f, req);
    const int64_t avail = int64_t(c_vram) - int64_t(t0.fixed_bytes) - shrink;
    const int64_t room =
        avail <= 0 ? avail : (granule > 0 ? int64_t((uint64_t(avail) / granule) * granule) : avail);
    auto apply_cpu = [&](ResidencyDecision& dec) {
      if (allow_cpu) host_choice(dec, shape, req);
    };
    // Under kHostRead, any unpinned leaf cannot stay on host_read: force unpinned leaves resident first if they fit.
    std::vector<uint8_t> hr_forced_leaves;
    uint64_t hr_forced_packed = 0;
    if (mode == ColdMode::kHostRead && room > 0) {
      bool any = false;
      hr_forced_leaves.assign(tree.leaves.size(), 0);
      for (size_t i = 0; i < tree.leaves.size(); ++i) {
        const formula::TreeLeaf& l = tree.leaves[i];
        if (l.obj < 0 || l.weight_bytes == 0 || !(l.read_bytes() > 0.0)) continue;
        const uint8_t s = live.leaf_source[i];
        const bool has_pin = live.leaf_pinned[i] || (s == 0 && !live.leaf_mirrored[i]) || s == 4;
        if (!has_pin) {
          hr_forced_leaves[i] = 1;
          hr_forced_packed += (l.weight_bytes + 255u) & ~uint64_t(255);
          any = true;
        }
      }
      if (!any || int64_t(hr_forced_packed) > room) {
        hr_forced_leaves.clear();
        hr_forced_packed = 0;
      }
    }
    const std::vector<uint8_t>* base_fl = hr_forced_leaves.empty() ? nullptr : &hr_forced_leaves;
    FillStats st;
    ResidencyDecision d = fill(shape, req, horizon, room - int64_t(t0.arena_bytes) - int64_t(hr_forced_packed), mode,
                               &st, base_fl, nullptr, return_target);
    apply_cpu(d);
    // Fewer streamed bytes (cold experts the CPU computes, more residents) need a smaller arena: give what it frees
    // back to residency, choosing the CPU's groups again, while the arena keeps shrinking and the refill still fits.
    formula::TreeSpaceTerms t1 = formula::tree_space_terms(tree, live, shape, d, has_cpu, f, req);
    uint64_t arena = t1.arena_bytes;
    uint64_t prev_arena = t0.arena_bytes;
    // The fixed point of "the budget is the room less the arena the decision still streams through": each refill
    // keeps more, so its arena shrinks, until it stops shrinking (one visit's pull of a group per step, at most).
    for (int it = 0; it < kMaxArenaRefills && arena < prev_arena; ++it) {
      FillStats st2;
      ResidencyDecision d2 =
          fill(shape, req, horizon, room - int64_t(arena) - int64_t(hr_forced_packed), mode, &st2, base_fl, nullptr,
               return_target);
      apply_cpu(d2);
      const formula::TreeSpaceTerms t2 = formula::tree_space_terms(tree, live, shape, d2, has_cpu, f, req);
      if (int64_t(t2.resident_bytes + t2.arena_bytes) > room) break;
      d = std::move(d2);
      t1 = t2;
      st = st2;
      prev_arena = arena;
      arena = t2.arena_bytes;
    }
    // Everything worth keeping fits the room once nothing streams it: the arena the decision still needs is the only
    // thing in the way, so keep it all (no arena left), rather than stopping one refill short.
    if (arena > 0 && st.skipped_bytes > 0 && int64_t(st.taken_bytes + st.skipped_bytes + hr_forced_packed) <= room) {
      FillStats st2;
      ResidencyDecision d2 =
          fill(shape, req, horizon, room - int64_t(hr_forced_packed), mode, &st2, base_fl, nullptr, return_target);
      apply_cpu(d2);
      const formula::TreeSpaceTerms t2 = formula::tree_space_terms(tree, live, shape, d2, has_cpu, f, req);
      if (int64_t(t2.resident_bytes + t2.arena_bytes) <= room) {
        d = std::move(d2);
        t1 = t2;
        st = st2;
        arena = t2.arena_bytes;
      }
    }
    // Streaming everything can need more arena than the room holds while keeping the widest reads resident needs none
    // for them: fill the whole room, then give back the arena that decision still streams through, while it shrinks.
    if (int64_t(t1.resident_bytes + arena) > room) {
      int64_t budget = room - int64_t(hr_forced_packed);
      for (int it = 0; it < 3 && budget > 0; ++it) {
        FillStats st2;
        ResidencyDecision d2 = fill(shape, req, horizon, budget, mode, &st2, base_fl, nullptr, return_target);
        apply_cpu(d2);
        const formula::TreeSpaceTerms t2 = formula::tree_space_terms(tree, live, shape, d2, has_cpu, f, req);
        if (int64_t(t2.resident_bytes + t2.arena_bytes) <= room) {
          d = std::move(d2);
          t1 = t2;
          st = st2;
          arena = t2.arena_bytes;
          break;
        }
        budget = room - int64_t(t2.arena_bytes) - int64_t(hr_forced_packed);
      }
    }
    // Stream-arena min-max threshold search (leaves AND MoE groups): fixing a per-visit pull cap M bounds the arena
    // to (d + 1) * M by forcing every leaf with pull > M resident and every MoE group g to k_min(g, M) where
    // touched_suffix_bytes(k_min, cap_rows) <= M.  This breaks the bottleneck trap where greedy filling raises only
    // some groups' k and never lowers max_g group_pull(g, k_g).
    if (mode == ColdMode::kStreamed && room > 0 && (!tree.leaves.empty() || !tree.groups.empty()) &&
        (int64_t(t1.resident_bytes + arena) > room || arena > 0)) {
      const double cap_rows = double(formula::capacity_rows(shape, req));
      std::vector<uint64_t> thresholds;
      thresholds.push_back(0);
      for (const formula::TreeLeaf& l : tree.leaves) {
        const uint64_t pb = uint64_t(std::ceil(l.pull_bytes()));
        if (pb > 0 && l.obj >= 0) thresholds.push_back(pb);
      }
      for (const MoeGroup& g : tree.groups) {
        if (g.count <= 0) continue;
        const int step_k = g.count > 16 ? g.count / 16 : 1;
        for (int k = 0; k < g.count; k += step_k) {
          const uint64_t pb = uint64_t(std::ceil(g.touched_suffix_bytes(k, cap_rows)));
          if (pb > 0) thresholds.push_back(pb);
        }
      }
      std::sort(thresholds.begin(), thresholds.end());
      thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());
      if (thresholds.size() > 1) {
        const bool cur_fits = int64_t(t1.resident_bytes + arena) <= room;
        const std::vector<Seg>& segs = segments(shape, req, horizon, mode, return_target);
        auto decision_gain = [&](const ResidencyDecision& dec) {
          double g = 0.0;
          for (const Seg& s : segs) {
            if (!(s.density > 0.0)) break;
            if (s.item >= 0) {
              if (dec.leaf_place[size_t(s.item)] == uint8_t(LeafPlace::kResident)) g += s.density * double(s.bytes);
            } else {
              const size_t gi = size_t(~s.item);
              const int k = dec.group_k[gi];
              if (k > s.k_lo) {
                const int hi = std::min(k, s.k_hi);
                const MoeGroup& grp = tree.groups[gi];
                g += s.density * double(grp.prefix_packed[size_t(hi)] - grp.prefix_packed[size_t(s.k_lo)]);
              }
            }
          }
          return g;
        };
        double best_gain = cur_fits ? decision_gain(d) : -1.0;
        bool best_fits = cur_fits;
        const uint64_t slots = uint64_t(std::max(shape.prefetch_depth, 0) + 1);
        const size_t step_t = thresholds.size() > 16 ? thresholds.size() / 16 : 1;
        std::vector<uint8_t> forced_l(tree.leaves.size(), 0);
        std::vector<int> forced_gk(tree.groups.size(), 0);
        for (size_t ti = 0; ti < thresholds.size(); ti += step_t) {
          const uint64_t cap = thresholds[ti];
          uint64_t forced_packed = 0;
          bool any_forced = false;
          std::fill(forced_l.begin(), forced_l.end(), 0);
          std::fill(forced_gk.begin(), forced_gk.end(), 0);
          for (size_t i = 0; i < tree.leaves.size(); ++i) {
            const formula::TreeLeaf& l = tree.leaves[i];
            if (l.obj >= 0 && uint64_t(std::ceil(l.pull_bytes())) > cap) {
              forced_l[i] = 1;
              forced_packed += (l.weight_bytes + 255u) & ~uint64_t(255);
              any_forced = true;
            }
          }
          for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
            const MoeGroup& g = tree.groups[gi];
            if (g.count <= 0) continue;
            // Binary search smallest k in [0, g.count] with touched_suffix_bytes(k, cap_rows) <= cap.
            const auto tv = g.touch(cap_rows);
            int lo = 0, hi = g.count;
            while (lo < hi) {
              const int mid = lo + (hi - lo) / 2;
              if (uint64_t(std::ceil(tv.bytes(mid))) <= cap) hi = mid;
              else lo = mid + 1;
            }
            if (lo > 0) {
              forced_gk[gi] = lo;
              forced_packed += g.prefix_packed[size_t(lo)];
              any_forced = true;
            }
          }
          if (!any_forced) continue;
          const uint64_t min_arena = slots * cap;
          if (int64_t(forced_packed + min_arena) > room) continue;
          const int64_t rem = room - int64_t(forced_packed) - int64_t(min_arena);
          ResidencyDecision cand = fill(shape, req, horizon, rem, mode, nullptr, &forced_l, &forced_gk, return_target);
          apply_cpu(cand);
          const formula::TreeSpaceTerms tc = formula::tree_space_terms(tree, live, shape, cand, has_cpu, f, req);
          if (int64_t(tc.resident_bytes + tc.arena_bytes) > room) continue;
          const double g = decision_gain(cand);
          if (!best_fits || (g > best_gain * (1.0 + 1e-12) && g - best_gain > 1e-9)) {
            d = std::move(cand);
            t1 = tc;
            arena = tc.arena_bytes;
            best_gain = g;
            best_fits = true;
          }
        }
      }
    }
    return d;
  }

  // The cold modes this device can price: streamed always, in place where an in-place link reads host pinned memory.
  std::vector<ColdMode> modes(const RequestShape& req) const {
    const auto allowed = [&](ColdMode m) { return req.cold_modes == 0 || (req.cold_modes >> int(m)) & 1u; };
    std::vector<ColdMode> m;
    if (allowed(ColdMode::kStreamed)) m.push_back(ColdMode::kStreamed);
    if (can_read_in_place() && allowed(ColdMode::kHostRead)) m.push_back(ColdMode::kHostRead);
    if (m.empty() && host_compute_allowed(req)) m.push_back(ColdMode::kHostCompute);
    return m;
  }

  double score_of(const TreeEval& ev, double horizon) const {
    if (!ev.feasible) return kInf;
    return (ev.total_ms - ev.move_in_ms) + (ev.move_in_ms + f.graph_recapture_ms) / horizon;
  }

  std::vector<TreeShape> shapes(const RequestShape& req) const {
    std::vector<TreeShape> out;
    const int R = std::max(req.rows, 1);
    const int depth_max = std::max(f.max_prefetch_depth, 1);
    auto add = [&](int p, int s) {
      for (const TreeShape& o : out)
        if (o.pass_rows == p && o.slice_rows == s) return;  // two legal shapes clamped to one width at these rows
      for (int dpt = 1; dpt <= depth_max; ++dpt)
        for (int a = 0; a <= (any_staged ? 1 : 0); ++a) out.push_back({p, s, dpt, a});
    };
    if (!req.allowed_shapes.empty()) {
      // The backend's legal widths for this step, as given.
      for (const PassShape& sh : req.allowed_shapes) {
        const int p = std::clamp(sh.pass_rows > 0 ? sh.pass_rows : R, 1, R);
        const int s = std::clamp(sh.slice_rows > 0 ? sh.slice_rows : p, 1, std::min(p, std::max(req.max_slice_rows, 1)));
        add(p, s);
      }
      return out;
    }
    std::vector<int> ps{R};
    for (int p = R;;) {
      const int np = (p + 1) / 2;
      if (np < std::max(f.min_pass_rows, 1) || np == p) break;
      ps.push_back(p = np);
    }
    for (int p : ps) {
      std::vector<int> ss;
      const int s0 = std::max(1, std::min(p, req.max_slice_rows));
      for (int s = s0; s >= 1 && ss.size() < 3; s /= 2) {
        if (!ss.empty() && s < std::max(f.min_slice_rows, 1)) break;
        ss.push_back(s);
        if (s == 1) break;
      }
      for (int s : ss) add(p, s);
    }
    return out;
  }

  // A floor under every streamed decision's score at pass width `sh.pass_rows`: each pass pulls what its visits touch
  // less what the device holds (at most its capacity, once per visit of an object), every pull queues on the H2D lane
  // and the GPU clock ends after the last one lands.  0 where pulls may bypass that lane (the CPU's groups, offers).
  double pull_floor(const TreeShape& sh, const RequestShape& req) const {
    if ((cpu >= 0 && f.allow_host_compute) || !real.offers.empty()) return 0.0;
    const formula::Link* h2d = hw.topo.find_link(live.host.pinned, node);
    const double bps = h2d ? hw.topo.uncontended_bps(h2d->id) : 0.0;
    if (!(bps > 0.0)) return 0.0;
    int visits = 1;
    for (int v : tree.group_visits) visits = std::max(visits, v);
    for (size_t i = 0; i < tree.leaves.size(); ++i)
      if (tree.leaves[i].weight_bytes > 0) visits = std::max(visits, tree.leaf_visits[i]);
    const int R = std::max(req.rows, 1);
    const int p = std::clamp(sh.pass_rows, 1, R);
    const int passes = (R + p - 1) / p;
    const int last_rows = R - (passes - 1) * p;
    auto touched = [&](double rows) {
      double t = 0.0;
      for (const formula::TreeUnit& un : tree.units) {
        if (un.kind == formula::TreeNodeKind::kLeaf) t += tree.leaves[size_t(un.ref)].pull_bytes();
        else t += tree.groups[size_t(un.ref)].touched_suffix_bytes(0, rows);
      }
      return std::max(0.0, t - double(visits) * double(c_vram));
    };
    const double bytes = double(passes - 1) * touched(double(p)) + touched(double(last_rows));
    return bytes / bps * 1000.0 * (1.0 - 1e-9);  // below the evaluation's own sums, whatever their rounding
  }

  // The best candidate for `req` (return_target: the steady layout it returns to, or nullptr).
  std::optional<Candidate> search(const RequestShape& req, const ResidencyDecision* return_target) {
    if (return_target) sc.return_seg_list.key = SegKey{};
    const double horizon = std::max(1.0, double(req.graph_reuse_hint));
    std::optional<Candidate> best;
    const std::vector<TreeShape> list = shapes(req);
    const std::vector<ColdMode> ms = modes(req);
    candidates += int(list.size() * ms.size());
    // A decision is made per (p, s, d, mode): the slice sizes the scratch the residents share the device with (and an
    // in-place read is paid every slice); streamed decisions of one pass width share their segment list.
    struct Cached {
      int p, s, d;
      ColdMode mode;
      bool allow_cpu;
      ResidencyDecision dec;
    };
    std::vector<Cached> cache;
    // (p, s, d, mode, allow_cpu) evaluated without a staged byte: a deeper stage ring prices the same.
    struct Unstaged {
      int p, s, d;
      ColdMode mode;
      bool allow_cpu;
    };
    std::vector<Unstaged> unstaged;
    std::vector<std::pair<int, double>> floors;  // pull_floor() per pass width
    const bool try_cpu = host_compute_allowed(req) && !tree.groups.empty();
    auto eval_variant = [&](const TreeShape& sh, ColdMode mode, bool allow_cpu, const ResidencyDecision& dec,
                            double bar, double* streamed_lb_out, bool* streamed_lb_known_out) {
      Candidate c;
      c.shape = sh;
      c.mode = mode;
      c.dec = dec;
      // A candidate's score is at least its GPU clock: its evaluation stops once that clock reaches the bar.
      c.ev = formula::evaluate_tree(tree, live, sh, c.dec, hw, real, f, req, return_target, nullptr, bar);
      ++evaluated;
      if (c.ev.cut) return;
      c.score = score_of(c.ev, horizon);
      if (mode == ColdMode::kStreamed && !allow_cpu && c.ev.feasible && streamed_lb_out && streamed_lb_known_out) {
        const double lb_score =
            (c.ev.lower_bound_ms - c.ev.move_in_ms) + (c.ev.move_in_ms + f.graph_recapture_ms) / horizon;
        *streamed_lb_out = std::min(*streamed_lb_out, lb_score);
        *streamed_lb_known_out = true;
      }
      if (sh.stage_ahead == 0 && c.ev.staging_ring_bytes == 0)
        unstaged.push_back({sh.pass_rows, sh.slice_rows, sh.prefetch_depth, mode, allow_cpu});
      if (!c.ev.space.fits && !refused_space) refused_space = c.ev.space;
      // The runner-up is the best candidate of another width (pass and slice) than the winner's.
      if (c.score < (best ? best->score : kInf)) {
        if (best && (best->shape.pass_rows != c.shape.pass_rows || best->shape.slice_rows != c.shape.slice_rows))
          runner_up = best->shape, runner_up_score = best->score;
        best = std::move(c);
      } else if (std::isfinite(c.score) && c.score < runner_up_score &&
                 (best->shape.pass_rows != c.shape.pass_rows || best->shape.slice_rows != c.shape.slice_rows)) {
        runner_up = c.shape, runner_up_score = c.score;
      }
    };
    auto get_decision = [&](const TreeShape& sh, ColdMode mode, bool allow_cpu) -> const ResidencyDecision& {
      for (const Cached& c : cache)
        if (c.p == sh.pass_rows && c.s == sh.slice_rows && c.d == sh.prefetch_depth && c.mode == mode &&
            c.allow_cpu == allow_cpu)
          return c.dec;
      TreeShape at = sh;
      at.stage_ahead = 0;
      cache.push_back({sh.pass_rows, sh.slice_rows, sh.prefetch_depth, mode, allow_cpu,
                       decide(at, req, horizon, 0, mode, allow_cpu, return_target)});
      return cache.back().dec;
    };
    auto is_unstaged = [&](const TreeShape& sh, ColdMode mode, bool allow_cpu) {
      if (sh.stage_ahead <= 0) return false;
      for (const Unstaged& u : unstaged)
        if (u.p == sh.pass_rows && u.s == sh.slice_rows && u.d == sh.prefetch_depth && u.mode == mode &&
            u.allow_cpu == allow_cpu)
          return true;
      return false;
    };
    const bool has_streamed = std::find(ms.begin(), ms.end(), ColdMode::kStreamed) != ms.end();
    for (size_t ci = 0; ci < list.size(); ++ci) {
      const TreeShape& sh = list[ci];
      double streamed_lb = kInf;
      bool streamed_lb_known = !has_streamed;
      for (ColdMode mode : ms) {
        // The bar it must pass: the best score, and for another width than the best's also the runner-up's.
        const bool best_width =
            best && best->shape.pass_rows == sh.pass_rows && best->shape.slice_rows == sh.slice_rows;
        const double bar = !best ? kInf : best_width ? best->score : std::max(best->score, runner_up_score);
        // A streamed width whose pulls alone reach it is not decided.
        if (mode == ColdMode::kStreamed && std::isfinite(bar)) {
          double floor_ms = -1.0;
          for (const auto& [fp, fms] : floors)
            if (fp == sh.pass_rows) floor_ms = fms;
          if (floor_ms < 0.0) floors.emplace_back(sh.pass_rows, floor_ms = pull_floor(sh, req));
          if (floor_ms >= bar) {
            streamed_lb = std::min(streamed_lb, floor_ms);
            streamed_lb_known = true;
            continue;
          }
        }
        const bool first_cpu = try_cpu || mode == ColdMode::kHostCompute;
        if (!is_unstaged(sh, mode, first_cpu)) {
          const ResidencyDecision& dec = get_decision(sh, mode, first_cpu);
          eval_variant(sh, mode, first_cpu, dec, bar, &streamed_lb, &streamed_lb_known);
        }
        // When CPU offload changed at least one group's cold mode, also evaluate the pure-GPU decision so
        // evaluate_tree's full 3-clock overlap and DDR contention choose the true winner.
        if (try_cpu && mode != ColdMode::kHostCompute && !is_unstaged(sh, mode, false)) {
          const ResidencyDecision& dec_cpu = get_decision(sh, mode, true);
          bool any_cpu = false;
          for (uint8_t m : dec_cpu.group_cold) any_cpu = any_cpu || m == uint8_t(ColdMode::kHostCompute);
          if (any_cpu) {
            const double bar2 = !best ? kInf
                                : (best->shape.pass_rows == sh.pass_rows && best->shape.slice_rows == sh.slice_rows)
                                    ? best->score
                                    : std::max(best->score, runner_up_score);
            const ResidencyDecision& dec_gpu = get_decision(sh, mode, false);
            eval_variant(sh, mode, false, dec_gpu, bar2, &streamed_lb, &streamed_lb_known);
          }
        }
      }
      if (best && best->ev.total_ms - best->ev.lower_bound_ms <= f.next_eval_plan_ms) {
        bool any_cpu = false;
        for (uint8_t m : best->dec.group_cold) any_cpu = any_cpu || m == uint8_t(ColdMode::kHostCompute);
        const bool next_same_width =
            ci + 1 < list.size() && list[ci + 1].pass_rows == sh.pass_rows && list[ci + 1].slice_rows == sh.slice_rows;
        // When best is kHostRead or kHostCompute (zero-stall by construction), do not early-stop across deeper
        // prefetch depths of the same width unless kStreamed's own lower bound already cannot beat best.
        const bool streamed_can_beat = (best->mode != ColdMode::kStreamed || any_cpu) && next_same_width &&
                                       (!streamed_lb_known || streamed_lb < best->score - f.next_eval_plan_ms);
        if (!streamed_can_beat) {
          early_stopped = ci + 1 < list.size();
          break;
        }
      }
    }
    return best;
  }
};

}  // namespace

// The pool's end for the decision's resident objects, as build_pool_layout packs them (core/plan/pool_layout.cpp):
// zones drafter, head (and non-layer weights), layers (highest layer first, each one's experts below its dense
// weights, experts by descending expert index), embedding; then ascending object id.  Every slot starts at the next
// `alignment` boundary, so the end is the sum of every other object's aligned bytes plus the last one's bytes: only
// the last object in that order is found, in O(resident objects).
uint64_t packed_pool_end(const TreeIndex& idx, const ResidencyDecision& d, uint64_t alignment) {
  const IndexedTree& tree = idx.tree();
  struct Key {
    int zone = 0, layer = 0, sub = 0;
    uint32_t expert_first = 0;
    int id = 0;
  };
  // build_pool_layout's comparator: `a` packs before `b`.
  const auto before = [](const Key& a, const Key& b) {
    if (a.zone != b.zone) return a.zone < b.zone;
    if (a.layer != b.layer) return a.layer > b.layer;
    if (a.sub != b.sub) return a.sub < b.sub;
    if (a.sub == 0 && a.expert_first != b.expert_first) return a.expert_first > b.expert_first;
    return a.id < b.id;
  };
  const auto key_of = [&](int obj, int id) {
    const TreeObjectInfo& info = idx.objects()[size_t(obj)];
    Key k;
    const bool layer = info.physical_id >= 0;
    switch (info.kind) {
      case interfaces::ObjectKind::drafter_weights: k.zone = 0; break;
      case interfaces::ObjectKind::embed_weights: k.zone = 3; break;
      case interfaces::ObjectKind::head_weights: k.zone = 1; break;
      default: k.zone = layer ? 2 : 1; break;
    }
    k.layer = k.zone == 2 ? info.physical_id : 0;
    k.sub = info.kind == interfaces::ObjectKind::expert_group ? 0 : 1;
    k.expert_first = uint32_t(std::max(info.expert, 0));
    k.id = id;
    return k;
  };
  const uint64_t mask = alignment ? alignment - 1 : 0;
  uint64_t sum = 0, last_bytes = 0;
  int id = 0;
  bool any = false;
  Key last;
  const auto add = [&](int obj) {
    const uint64_t b = idx.objects()[size_t(obj)].bytes;
    const int my_id = id++;
    if (b == 0) return;
    sum += (b + mask) & ~mask;
    const Key k = key_of(obj, my_id);
    if (!any || before(last, k)) last = k, last_bytes = b, any = true;
  };
  for (size_t i = 0; i < tree.leaves.size(); ++i)
    if (i < d.leaf_place.size() && d.leaf_place[i] == uint8_t(LeafPlace::kResident) && tree.leaves[i].obj >= 0)
      add(tree.leaves[i].obj);
  for (size_t g = 0; g < tree.groups.size(); ++g)
    for (int j = 0; j < (g < d.group_k.size() ? d.group_k[g] : 0); ++j) add(tree.experts[size_t(tree.groups[g].first + j)].obj);
  if (!any) return 0;
  return sum - ((last_bytes + mask) & ~mask) + last_bytes;
}

namespace {

// Exact pool packing of a decision's resident weights at the device's granule: the peak it maps and whether it fits
// C_VRAM.  A VMM pool packs one contiguous range (packed_pool_end, exactly build_pool_layout's end); a pool without VMM
// allocates each object at its own granule.
struct Packing {
  bool ok = false;
  uint64_t peak = 0, deficit = 0;
};

Packing verify_packing(const TreeIndex& idx, const ResidencyDecision& d, const TreeEval& ev, uint64_t c_vram,
                       const formula::MemoryNode* node) {
  const IndexedTree& tree = idx.tree();
  Packing r;
  const uint64_t g = node ? node->granule_bytes : 0;
  if (!node || node->supports_vmm) {
    r.peak = round_up(packed_pool_end(idx, d, 256) + ev.arena_bytes, g) + ev.fixed_bytes;
  } else {
    uint64_t sum = 0;
    for (size_t i = 0; i < tree.leaves.size(); ++i)
      if (d.leaf_place[i] == uint8_t(LeafPlace::kResident) && tree.leaves[i].obj >= 0)
        sum += round_up(tree.leaves[i].weight_bytes, g);
    for (size_t gi = 0; gi < tree.groups.size(); ++gi)
      for (int j = 0; j < d.group_k[gi]; ++j) sum += round_up(tree.experts[size_t(tree.groups[gi].first + j)].bytes, g);
    r.peak = sum + round_up(ev.arena_bytes, g) + ev.fixed_bytes;
  }
  r.ok = r.peak <= c_vram;
  r.deficit = r.ok ? 0 : r.peak - c_vram;
  return r;
}

// The copy sets a decision leaves: resident weights on the device (read through the page cache when only on disk),
// dropped single copies written back to pinned memory, streamed disk-only weights in the page cache.
std::vector<CopySet> copy_sets_of(const TreeIndex& idx, const ResidencyDecision& d, const RealProbe& real,
                                  const LiveTables& live, NodeId dev) {
  const IndexedTree& tree = idx.tree();
  const CopySet devb = bit(dev), pin = bit(live.host.pinned), page = bit(live.host.pageable),
                disk = bit(live.host.disk);
  std::vector<CopySet> cs(size_t(idx.object_count()), disk);
  for (size_t o = 0; o < cs.size() && o < real.copy_sets.size(); ++o) cs[o] = real.copy_sets[o];
  auto place = [&](int obj, bool resident) {
    if (obj < 0) return;
    CopySet& c = cs[size_t(obj)];
    const bool host_copy = (c & (pin | page)) != 0;
    if (resident) {
      if (!(c & devb) && !host_copy) c |= page;  // came in through the page cache, or through pinned memory
      c |= devb;
      return;
    }
    if (c & devb) {
      if (!(c & ~devb)) c |= pin;  // its only copy: written back
      c &= ~devb;
    }
    if (!(c & (pin | page))) c |= (c & disk) ? page : pin;
  };
  for (size_t i = 0; i < tree.leaves.size(); ++i)
    place(tree.leaves[i].obj, d.leaf_place[i] == uint8_t(LeafPlace::kResident));
  for (size_t g = 0; g < tree.groups.size(); ++g) {
    const MoeGroup& grp = tree.groups[g];
    for (int j = 0; j < grp.count; ++j) place(tree.experts[size_t(grp.first + j)].obj, j < d.group_k[g]);
  }
  return cs;
}

void build_schedule(Plan& out, const formula::TreeTrace& tr, const TreeEval& ev, const TreeShape& shape,
                    const IndexedTree& tree, const LiveTables& live, NodeId dev, double restore_bps) {
  auto add = [&](ScheduleKind k, int unit, int pass, NodeId src, NodeId dst, uint64_t bytes, double s, double e) {
    ScheduleOp op;
    op.kind = k, op.unit = unit, op.pass = pass, op.src = src, op.dst = dst, op.bytes = bytes;
    op.start_ms = s, op.end_ms = e;
    out.ops.push_back(op);
    return int(out.ops.size()) - 1;
  };
  auto dep = [&](int a, int b) {
    if (a >= 0 && b >= 0) out.deps.push_back({a, b});
  };
  const NodeId pin = live.host.pinned, page = live.host.pageable, disk = live.host.disk;
  const double mv = ev.move_in_ms;
  std::vector<int> moves;
  int wb = -1, md = -1, ms = -1, mi = -1;
  auto move = [&](ScheduleKind k, NodeId src, NodeId dst, uint64_t bytes) {
    const int i = add(k, -1, 0, src, dst, bytes, 0, mv);
    moves.push_back(i);
    return i;
  };
  if (tr.writeback_bytes) wb = move(ScheduleKind::kWriteback, dev, pin, tr.writeback_bytes);
  if (tr.drops) move(ScheduleKind::kDrop, dev, dev, 0);
  if (tr.move_disk_bytes) md = move(ScheduleKind::kDiskRead, disk, page, tr.move_disk_bytes);
  if (tr.move_stage_bytes) ms = move(ScheduleKind::kStage, page, pin, tr.move_stage_bytes);
  if (tr.move_h2d_bytes) mi = move(ScheduleKind::kMoveIn, pin, dev, tr.move_h2d_bytes);
  dep(md, ms);
  dep(ms >= 0 ? ms : md, mi);
  dep(wb, mi);
  const size_t U = tr.units.size();
  const int depth = std::max(shape.prefetch_depth, 0), ring = std::max(shape.stage_ahead, 0) + 1;
  std::vector<int> comp(U, -1), pull(U, -1), host(U, -1);
  int prev_restore = -1;
  for (size_t t = 0; t < U; ++t) {
    const formula::TreeTraceUnit& u = tr.units[t];
    const formula::TreeUnit& un = tree.units[size_t(u.unit)];
    int d_op = -1, s_op = -1, p_op = -1;
    const int ti = int(t);
    if (u.disk_bytes)
      d_op = add(ScheduleKind::kDiskRead, ti, u.pass, disk, page, u.disk_bytes, mv + u.stage_start, mv + u.stage_end);
    if (u.stage_bytes)
      s_op = add(ScheduleKind::kStage, ti, u.pass, page, pin, u.stage_bytes, mv + u.stage_start, mv + u.stage_end);
    dep(d_op, s_op);
    if (s_op >= 0 && t >= size_t(ring)) dep(pull[t - size_t(ring)], s_op);
    if (u.pull_bytes) {
      p_op = pull[t] =
          add(ScheduleKind::kPull, ti, u.pass, pin, dev, u.pull_bytes, mv + u.pull_start, mv + u.pull_end);
      dep(s_op >= 0 ? s_op : d_op, p_op);
      if (t >= size_t(depth) + 1) dep(comp[t - size_t(depth) - 1], p_op);
    }
    const int c = comp[t] = add(ScheduleKind::kCompute, int(t), u.pass, dev, dev, 0, mv + u.gpu_start, mv + u.gpu_end);
    if (t > 0) dep(comp[t - 1], c), dep(host[t - 1], c);
    dep(p_op, c);
    if (p_op < 0) dep(s_op >= 0 ? s_op : d_op, c);
    if (t == 0)
      for (int m : moves) dep(m, c);
    if (u.host_ms > 0.0) {
      host[t] = add(ScheduleKind::kHostCompute, ti, u.pass, page, page, 0, mv + u.gpu_start,
                    mv + u.gpu_start + u.host_ms);
      if (t > 0) dep(comp[t - 1], host[t]);
      dep(d_op, host[t]);
    }
    for (int i : {d_op, s_op, p_op, c, host[t]}) {
      if (i < 0) continue;
      out.ops[size_t(i)].leaf = un.kind == formula::TreeNodeKind::kLeaf ? un.ref : -1;
      out.ops[size_t(i)].group = un.kind == formula::TreeNodeKind::kMoeGroup ? un.ref : -1;
    }
    if (u.restore_bytes) {
      const double s = mv + u.gpu_end;
      const int r = add(ScheduleKind::kRestore, int(t), u.pass, pin, dev, u.restore_bytes, s,
                        s + (restore_bps > 0.0 ? double(u.restore_bytes) / restore_bps * 1000.0 : 0.0));
      dep(c, r);
      dep(prev_restore, r);
      prev_restore = r;
    }
  }
}

}  // namespace

bool active_layout_holds(const HardwareProbe& hw, const RealProbe& real, const RequestShape& req) {
  if (!real.active_layout_valid || real.layout_version != real.active_layout_version) return false;
  if (real.active_device < 0 || size_t(real.active_device) >= hw.devices.size()) return false;
  if (req.rows > real.active_max_rows) return false;
  if (req.pos_begin + int64_t(req.rows) > real.replan_at) return false;
  const NodeId dev = hw.devices[size_t(real.active_device)].home_node;
  const formula::UsableCapacities caps = live_caps(hw.topo, real, dev);
  std::vector<formula::HostSpaceDemand> parts{real.active_host_demand};
  for (const auto& h : real.other_host_parts) parts.push_back(h);
  return formula::check_four_tier_space(caps, {real.active_device_demand}, parts).fits;
}

Plan Planner::plan(const TreeIndex& idx, const HardwareProbe& hw, const RealProbe& real, const Formula& f,
                   const RequestShape& req, PlanScratch* scratch, const PlanOptions& options) const {
  Plan out;
  // 1. The active layout holds: nothing moves, nothing is searched.
  if (active_layout_holds(hw, real, req)) {
    out.feasible = true;
    out.reused_active_graph = true;
    out.device = real.active_device;
    out.device_node = hw.devices[size_t(real.active_device)].home_node;
    out.replan_at = real.replan_at;
    out.active_max_rows = real.active_max_rows;
    out.steady_device_demand = real.active_device_demand;
    out.steady_host_demand = real.active_host_demand;
    return out;
  }

  int cpu = -1;
  for (size_t i = 0; i < hw.devices.size(); ++i)
    if (hw.devices[i].is_cpu && hw.devices[i].bit_exact_with_gpu && cpu < 0) cpu = int(i);
  const int R = std::max(req.rows, 1);
  const bool returns = req.next_expected_rows > 0 && req.next_expected_rows < R;

  // 2. One search per GPU; the best feasible score wins.
  struct Choice {
    std::unique_ptr<DeviceSearch> search;
    Candidate pass;
    std::optional<Candidate> target;
  };
  std::optional<Choice> best;
  // Why nothing fits: a host inequality (2, 3) blocks every card and is reported over one card's own room (1).
  std::optional<formula::FourTierResult> refused;
  auto note_refusal = [&](const std::optional<formula::FourTierResult>& r) {
    if (r && (!refused || (refused->failed_inequality == 1 && r->failed_inequality >= 2))) refused = r;
  };
  for (size_t gi = 0; gi < hw.devices.size(); ++gi) {
    if (hw.devices[gi].is_cpu) continue;
    PlanScratch::Device* dev_scratch = nullptr;
    if (scratch) {
      if (scratch->devices_.size() <= gi) scratch->devices_.resize(gi + 1);
      if (!scratch->devices_[gi]) scratch->devices_[gi] = std::make_unique<PlanScratch::Device>();
      dev_scratch = scratch->devices_[gi].get();
    }
    auto s = std::make_unique<DeviceSearch>(idx, hw, real, f, int(gi), cpu, dev_scratch);
    std::optional<Candidate> target;
    if (returns) {
      RequestShape steady = req;
      steady.rows = req.next_expected_rows;
      steady.pos_begin = req.pos_begin + R;
      steady.next_expected_rows = req.next_expected_rows;
      steady.graph_reuse_hint = int(std::max<int64_t>(
          std::max(req.graph_reuse_hint, 1), f.replan_interval_tokens / std::max(req.next_expected_rows, 1)));
      target = s->search(steady, nullptr);
      if (!target) {
        note_refusal(s->refused_space);
        continue;
      }
    }
    s->runner_up = {0, 0, 0, 0};
    s->runner_up_score = kInf;
    std::optional<Candidate> c = s->search(req, target ? &target->dec : nullptr);
    note_refusal(s->refused_space);
    if (!c) {
      out.candidates += s->candidates, out.evaluated += s->evaluated;
      continue;
    }
    if (!best || c->score < best->pass.score) {
      Choice ch;
      ch.pass = std::move(*c);
      ch.target = std::move(target);
      ch.search = std::move(s);
      best = std::move(ch);
    } else {
      out.candidates += s->candidates, out.evaluated += s->evaluated;
    }
  }
  if (!best || !std::isfinite(best->pass.score)) {
    out.refusal = "no candidate fits: every GPU's space or links refuse the step";
    if (refused) out.space = *refused;
    return out;
  }
  DeviceSearch& s = *best->search;
  out.candidates += s.candidates;
  out.evaluated += s.evaluated;
  out.early_stopped = s.early_stopped;
  if (s.runner_up.pass_rows > 0) {
    out.runner_up_pass_rows = std::clamp(s.runner_up.pass_rows, 1, R);
    out.runner_up_slice_rows = s.runner_up.slice_rows;
    out.runner_up_prefetch_depth = s.runner_up.prefetch_depth;
    out.runner_up_score_ms = s.runner_up_score;
  }

  // 3. Exact packing of the winner (then of a decision shrunk by the deficit).
  const formula::MemoryNode* node = hw.topo.node(s.node);
  const double horizon = std::max(1.0, double(req.graph_reuse_hint));
  Candidate win = std::move(best->pass);
  const ResidencyDecision* target_dec = best->target ? &best->target->dec : nullptr;
  for (int attempt = 0; attempt < 2; ++attempt) {
    ++out.packing_checked;
    const Packing pk = verify_packing(idx, win.dec, win.ev, s.c_vram, node);
    if (pk.ok) {
      out.packing_verified = true;
      break;
    }
    if (attempt == 1) break;
    TreeShape at = win.shape;
    at.stage_ahead = 0;
    bool used_cpu = false;
    for (uint8_t m : win.dec.group_cold) used_cpu = used_cpu || m == uint8_t(ColdMode::kHostCompute);
    Candidate c;
    c.shape = win.shape;
    c.mode = win.mode;
    c.dec = s.decide(at, req, horizon, int64_t(pk.deficit + s.granule), win.mode, used_cpu, target_dec);
    c.ev = formula::evaluate_tree(idx.tree(), s.live, c.shape, c.dec, hw, real, f, req, target_dec, nullptr);
    c.score = s.score_of(c.ev, horizon);
    ++out.evaluated;
    if (!std::isfinite(c.score)) break;
    win = std::move(c);
  }
  if (!out.packing_verified) {
    out.refusal = "the winning layout does not pack into the device's pool";
    out.space = win.ev.space;
    return out;
  }

  // 4. Materialize.
  formula::TreeTrace trace;
  const TreeEval ev = formula::evaluate_tree(idx.tree(), s.live, win.shape, win.dec, hw, real, f, req, target_dec,
                                             options.schedule ? &trace : nullptr);
  out.feasible = ev.feasible;
  out.device = s.device;
  out.device_node = s.node;
  out.pass_rows = std::clamp(win.shape.pass_rows, 1, R);
  out.slice_rows = win.shape.slice_rows;
  out.prefetch_depth = win.shape.prefetch_depth;
  out.stage_ahead = win.shape.stage_ahead;
  out.passes = ev.passes;
  out.pass_copy_sets = copy_sets_of(idx, win.dec, real, s.live, s.node);
  out.group_resident = win.dec.group_k;
  out.group_cold = win.dec.group_cold;
  out.group_host_compute.assign(win.dec.group_cold.size(), 0);
  for (size_t g = 0; g < win.dec.group_cold.size(); ++g)
    out.group_host_compute[g] = win.dec.group_cold[g] == uint8_t(ColdMode::kHostCompute) ? 1 : 0;
  out.leaf_place = win.dec.leaf_place;
  {
    TreeShape widest = win.shape;
    if (win.mode != ColdMode::kHostRead) widest.slice_rows = std::max(1, std::min(win.shape.pass_rows, req.max_slice_rows));
    out.object_density = s.densities(widest, req, horizon, win.mode, &out.density_order, target_dec);
  }
  if (target_dec) {
    out.target_copy_sets = copy_sets_of(idx, *target_dec, real, s.live, s.node);
    out.target_group_resident = target_dec->group_k;
    out.steady_device_demand = best->target->ev.device_demand;
    out.steady_host_demand = best->target->ev.host_demand;
    out.active_max_rows = req.next_expected_rows;
  } else {
    out.target_copy_sets = out.pass_copy_sets;
    out.target_group_resident = win.dec.group_k;
    out.steady_device_demand = ev.device_demand;
    out.steady_host_demand = ev.host_demand;
    out.active_max_rows = formula::capacity_rows(win.shape, req);
  }
  const int64_t limit = req.max_ctx > 0 ? req.max_ctx : std::numeric_limits<int64_t>::max();
  out.replan_at = std::min(limit, req.pos_begin + R + std::max<int64_t>(f.replan_interval_tokens, 0));
  PoolSummary pool;
  pool.node = s.node;
  pool.resident_bytes = ev.resident_bytes;
  pool.stream_arena_bytes = ev.arena_bytes;
  pool.fixed_bytes = ev.fixed_bytes;
  pool.mapped_bytes = formula::device_peak_bytes(ev.device_demand);
  pool.staging_ring_bytes = ev.staging_ring_bytes;
  out.pools.push_back(pool);
  const formula::Link* h2d = hw.topo.find_link(s.live.host.pinned, s.node);
  if (options.schedule)
    build_schedule(out, trace, ev, win.shape, idx.tree(), s.live, s.node, h2d ? hw.topo.uncontended_bps(h2d->id) : 0.0);
  out.total_ms = ev.total_ms;
  out.move_in_ms = ev.move_in_ms;
  out.compute_ms = ev.compute_ms;
  out.exposed_stall_ms = ev.exposed_stall_ms;
  out.exposed_return_ms = ev.exposed_return_ms;
  out.lower_bound_ms = ev.lower_bound_ms;
  out.score_ms = s.score_of(ev, horizon);
  out.space = ev.space;
  out.spill_bytes = ev.spill_bytes;
  out.spill_cold_bytes = ev.spill_cold_bytes;
  return out;
}

void apply_plan(RealProbe& real, const Plan& plan) {
  if (!plan.feasible || plan.reused_active_graph) return;
  real.copy_sets = plan.target_copy_sets;
  ++real.layout_version;
  real.active_layout_version = real.layout_version;
  real.active_layout_valid = true;
  real.replan_at = plan.replan_at;
  real.active_max_rows = plan.active_max_rows;
  real.active_device = plan.device;
  real.active_device_demand = plan.steady_device_demand;
  real.active_host_demand = plan.steady_host_demand;
}

}  // namespace flyx::plan
