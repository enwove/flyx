// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/tree_formula.h"

#include <algorithm>
#include <cmath>

#include "core/plan/formula/bandwidth.h"

namespace flyx::plan::formula {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

CopySet bit(NodeId n) { return n < 32 ? CopySet(1u) << n : 0u; }

double ms_for(double bytes, double bps) {
  if (!(bytes > 0.0)) return 0.0;
  return bps > 0.0 ? bytes / bps * 1000.0 : kInf;
}

uint64_t round_up(uint64_t bytes, uint64_t granule) {
  return granule ? (bytes + granule - 1) / granule * granule : bytes;
}

enum Source : uint8_t { kOnDevice = 0, kPinned, kPageable, kDiskOnly, kPeer };

bool leaf_resident(const ResidencyDecision& d, size_t i) {
  return i < d.leaf_place.size() && d.leaf_place[i] == uint8_t(LeafPlace::kResident);
}

int group_k(const IndexedTree& tree, const ResidencyDecision& d, size_t g) {
  return g < d.group_k.size() ? std::clamp(d.group_k[g], 0, tree.groups[g].count) : 0;
}

ColdMode cold_mode(const ResidencyDecision& d, size_t g, bool has_cpu) {
  const ColdMode m = g < d.group_cold.size() ? ColdMode(d.group_cold[g]) : ColdMode::kStreamed;
  return m == ColdMode::kHostCompute && !has_cpu ? ColdMode::kStreamed : m;
}

LeafPlace leaf_place(const ResidencyDecision& d, size_t i) {
  return i < d.leaf_place.size() ? LeafPlace(d.leaf_place[i]) : LeafPlace::kStreamed;
}

uint64_t granules(double bytes, uint64_t granule) {
  if (!(bytes > 0.0)) return 0;
  return granule ? uint64_t(std::ceil(bytes / double(granule))) : 1;
}

}  // namespace

VisitBytes visit_bytes(const IndexedTree& tree, const LiveTables& live, const ResidencyDecision& d, bool has_cpu,
                       const TreeUnit& u, double rows) {
  VisitBytes b;
  if (u.kind == TreeNodeKind::kLeaf) {
    const size_t i = size_t(u.ref);
    const TreeLeaf& l = tree.leaves[i];
    if (leaf_resident(d, i) || l.weight_bytes == 0 || !std::isnan(live.leaf_offer_ready[i])) return b;
    const uint8_t s = live.leaf_source[i];
    if (leaf_place(d, i) == LeafPlace::kHostRead) {
      // Read where it lies (staged first when it has no pinned copy): its reads cross the in-place link each time.
      b.mapped = l.read_bytes();
      const double staged = l.pull_bytes();
      if (s == kPageable || s == kDiskOnly) b.stage = staged;
      if (s == kDiskOnly) b.disk = staged;
      return b;
    }
    b.pull = l.pull_bytes();
    if (s == kPageable || s == kDiskOnly) b.stage = b.pull;
    if (s == kDiskOnly) b.disk = b.pull;
    return b;
  }
  const size_t gi = size_t(u.ref);
  const MoeGroup& g = tree.groups[gi];
  const GroupLive& G = live.groups[gi];
  const int k = group_k(tree, d, gi);
  const double cold = g.touched_suffix_bytes(k, rows);
  const double suffix = double(g.suffix_bytes(k));
  if (!(cold > 0.0) || !(suffix > 0.0)) return b;
  const double disk_share = double(G.diskonly_suffix[size_t(k)]) / suffix;
  const double stage_share = double(G.unpinned_suffix[size_t(k)]) / suffix;
  switch (cold_mode(d, gi, has_cpu)) {
    case ColdMode::kHostCompute:
      b.disk = cold * disk_share;  // the CPU reads them in place, after the page-in
      return b;
    case ColdMode::kHostRead:
      // Only the routed experts' bytes cross the link, inside the kernels; the ones without a pinned copy are staged
      // into pinned memory first.
      b.mapped = cold;
      b.mapped_objects = g.touched_suffix_experts(k, rows);
      b.cold_any = 1.0 - g.p_all_hit(k, rows);
      b.stage = cold * stage_share;
      b.disk = cold * disk_share;
      return b;
    case ColdMode::kStreamed: break;
  }
  b.pull = cold;
  b.stage = cold * stage_share;
  b.disk = cold * disk_share;
  return b;
}

TreeSpaceTerms tree_space_terms(const IndexedTree& tree, const LiveTables& live, const TreeShape& shape,
                                const ResidencyDecision& d, bool has_cpu, const Formula& formula,
                                const RequestShape& req) {
  TreeSpaceTerms r;
  const int R = std::max(req.rows, 1);
  const int p = std::clamp(shape.pass_rows, 1, R);
  const int s_max = std::clamp(shape.slice_rows, 1, std::min(p, std::max(req.max_slice_rows, 1)));
  const int cap_rows = capacity_rows(shape, req);
  const int slice_cap = std::min(s_max, cap_rows);
  const int64_t ctx_cap = req.max_ctx > 0 ? req.max_ctx : req.pos_begin + R;
  uint64_t kv = 0, max_port = 0;
  double max_scratch = 0.0, max_pull = 0.0, max_stage = 0.0;
  bool any_stage = false;
  for (const TreeUnit& un : tree.units) {
    if (un.kind == TreeNodeKind::kLeaf) {
      const TreeLeaf& l = tree.leaves[size_t(un.ref)];
      double kv_pos = double(ctx_cap);
      if (l.flops.ctx_window > 0.0) kv_pos = std::min(kv_pos, l.flops.ctx_window + double(cap_rows));
      kv += uint64_t(std::ceil(l.kv_bytes_per_tok * kv_pos));
      max_port = std::max<uint64_t>(max_port, uint64_t(std::ceil(l.port_bytes_per_row * cap_rows)));
      max_scratch = std::max(max_scratch, l.scratch.at(slice_cap, 0.0));
    } else {
      const MoeGroup& g = tree.groups[size_t(un.ref)];
      max_port = std::max<uint64_t>(max_port, uint64_t(std::ceil(g.port_bytes_per_row * cap_rows)));
      max_scratch = std::max(max_scratch, g.scratch.at(slice_cap, 0.0));
    }
    const VisitBytes b = visit_bytes(tree, live, d, has_cpu, un, cap_rows);
    max_pull = std::max(max_pull, b.pull);
    max_stage = std::max(max_stage, b.stage);
    any_stage = any_stage || b.stage > 0.0;
  }
  r.resident_bytes = resident_bytes(tree, d);
  r.fixed_bytes = kv + 2 * max_port + uint64_t(std::ceil(max_scratch));
  r.arena_bytes = uint64_t(std::ceil(double(std::max(shape.prefetch_depth, 0) + 1) * max_pull));
  const uint64_t slot = formula.staging_slot_bytes ? formula.staging_slot_bytes : uint64_t(std::ceil(max_stage));
  r.staging_ring_bytes = any_stage ? uint64_t(std::max(shape.stage_ahead, 0) + 1) * slot : 0;
  return r;
}

namespace {

}  // namespace

const double* MoeGroup::column(int i) const {
  std::vector<double>& col = columns_[size_t(i)];
  if (columns_ready_ & (1u << unsigned(i))) return col.data();
  const size_t n = size_t(std::max(count, 0)), stride = n + 1;
  col.resize(3 * stride);
  double* b = col.data();
  double* c = b + stride;
  double* h = c + stride;
  b[n] = 0.0, c[n] = 0.0, h[n] = 1.0;
  // Grid row i: i + 1 rows to kTouchExactRows (i recurrence steps from one row), then a doubling an index.
  const int steps = std::min(i, kTouchExactRows - 1), doublings = std::max(0, i - (kTouchExactRows - 1));
  for (size_t j = n; j-- > 0;) {
    const double t1 = touch_one_row[j];
    double t = t1;
    for (int s = 0; s < steps; ++s) t += (1.0 - t) * t1;
    for (int s = 0; s < doublings; ++s) t *= 2.0 - t;
    const int cnt = entry_experts[j];
    double miss = 1.0 - t, miss_all = 1.0;
    for (int g = cnt; g > 0; g >>= 1, miss *= miss)
      if (g & 1) miss_all *= miss;
    b[j] = b[j + 1] + double(prefix_bytes[j + 1] - prefix_bytes[j]) * t;
    c[j] = c[j + 1] + double(cnt) * t;
    h[j] = h[j + 1] * miss_all;
  }
  columns_ready_ |= 1u << unsigned(i);
  return b;
}

MoeGroup::TouchView MoeGroup::touch(double rows) const {
  TouchView v;
  if (count <= 0 || !(rows > 0.0) || touch_one_row.size() != size_t(count) || prefix_bytes.size() != size_t(count) + 1)
    return v;
  const size_t stride = size_t(count) + 1;
  v.group = this;
  v.rows = rows;
  int i0 = 0, i1 = -1;
  if (rows <= 1.0) {
    v.scale = rows;  // below one row: the touch chance is linear in the row's share
  } else if (rows <= double(kTouchExactRows)) {
    const int r0 = int(std::floor(rows));
    i0 = r0 - 1;
    v.w = rows - double(r0);
    if (v.w > 0.0) i1 = r0;
  } else {
    // Past kTouchExactRows (= 2^4) the grid steps one power of two an index: linear in log2(rows) between them.
    const int last = kTouchGrid - 1;
    const double gi = double(kTouchExactRows - 1) + (std::log2(rows) - 4.0);
    if (gi >= double(last)) {
      i0 = last;
    } else {
      i0 = int(std::floor(gi));
      v.w = gi - double(i0);
      if (v.w > 0.0) i1 = i0 + 1;
    }
  }
  const double* a = column(i0);
  const double* b = i1 >= 0 ? column(i1) : a;
  v.b0 = a, v.c0 = a + stride, v.b1 = b, v.c1 = b + stride;
  // The cliff column holds the product only where the rows lie on the grid (one row or more, no interpolation, not
  // past its last row).
  const bool on_grid = rows >= 1.0 && i1 < 0 && (i0 < kTouchGrid - 1 || rows == touch_grid_rows(kTouchGrid - 1));
  v.h0 = on_grid ? a + 2 * stride : nullptr;
  return v;
}

double MoeGroup::TouchView::all_hit(int k) const {
  if (!group) return 1.0;
  if (k >= group->count) return 1.0;
  if (h0) return h0[size_t(std::max(k, 0))];
  return group->p_all_hit(k, rows);
}

double MoeGroup::p_all_hit(int k, double rows) const {
  if (count <= 0 || k >= count || touch_one_row.size() != size_t(count)) return 1.0;
  if (!(rows > 0.0)) return 1.0;
  const TouchView v = touch(rows);
  if (v.h0) return v.h0[size_t(std::max(k, 0))];
  if (!suffix_log_miss_ready_) {
    const size_t n = size_t(count);
    suffix_log_miss_.assign(n + 1, 0.0);
    // top_k log(1 - p_j) = log(1 - t_j(1)): one row's miss of an expert of entry j.
    for (size_t j = n; j-- > 0;)
      suffix_log_miss_[j] = suffix_log_miss_[j + 1] + double(entry_experts[j]) * std::log1p(-touch_one_row[j]);
    suffix_log_miss_ready_ = true;
  }
  const double e = rows * suffix_log_miss_[size_t(std::max(k, 0))];
  return e < -745.0 ? 0.0 : std::exp(e);
}

void MoeGroup::reset_touch() const {
  columns_ready_ = 0;
  suffix_log_miss_ready_ = false;
}

void IndexedTree::unfold() {
  units.clear();
  leaf_visits.assign(leaves.size(), 0);
  group_visits.assign(groups.size(), 0);
  struct Walk {
    IndexedTree& t;
    void at(int id) {
      const TreeNode& n = t.nodes[size_t(id)];
      switch (n.kind) {
        case TreeNodeKind::kLeaf:
          t.units.push_back({TreeNodeKind::kLeaf, n.ref, false});
          ++t.leaf_visits[size_t(n.ref)];
          break;
        case TreeNodeKind::kMoeGroup:
          t.units.push_back({TreeNodeKind::kMoeGroup, n.ref, false});
          ++t.group_visits[size_t(n.ref)];
          break;
        case TreeNodeKind::kLoop:
          for (int r = 0; r < std::max(n.repeat, 1); ++r)
            for (int c = 0; c < n.child_count; ++c) at(t.child_ids[size_t(n.first_child + c)]);
          break;
        case TreeNodeKind::kSequence:
          for (int c = 0; c < n.child_count; ++c) at(t.child_ids[size_t(n.first_child + c)]);
          break;
      }
    }
  };
  if (root >= 0) Walk{*this}.at(root);
  std::vector<char> seen_leaf(leaves.size(), 0), seen_group(groups.size(), 0);
  for (size_t i = units.size(); i-- > 0;) {
    TreeUnit& u = units[i];
    char& seen = u.kind == TreeNodeKind::kLeaf ? seen_leaf[size_t(u.ref)] : seen_group[size_t(u.ref)];
    u.last_visit = !seen;
    seen = 1;
  }
}

void IndexedTree::finalize_group(int gi) {
  MoeGroup& g = groups[size_t(gi)];
  const size_t n = size_t(std::max(g.count, 0)), stride = n + 1;
  g.prefix_bytes.resize(stride);
  g.prefix_packed.resize(stride);
  g.prefix_p.resize(stride);
  g.touch_one_row.resize(n);
  g.entry_experts.resize(n);
  g.prefix_bytes[0] = 0, g.prefix_packed[0] = 0, g.prefix_p[0] = 0.0;
  const int top_k = std::max(g.top_k, 1);
  for (size_t j = 0; j < n; ++j) {
    const ExpertEntry& e = experts[size_t(g.first) + j];
    g.prefix_bytes[j + 1] = g.prefix_bytes[j] + e.bytes;
    g.prefix_packed[j + 1] = g.prefix_packed[j] + ((e.bytes + 255u) & ~uint64_t(255));
    g.prefix_p[j + 1] = g.prefix_p[j] + e.p_row;
    // One row misses an expert with (1 - p)^top_k, so touches it with p sum_{i < top_k} (1 - p)^i: a small chance
    // keeps its relative precision and no transcendental is taken (the columns grow it from here, MoeGroup::column).
    const double p = e.p_single(), q = 1.0 - p;
    double geo = 1.0;
    for (int i = 1; i < top_k; ++i) geo = 1.0 + q * geo;
    g.touch_one_row[j] = p * geo;
    g.entry_experts[j] = std::max(e.expert_count, 1);
  }
  g.reset_touch();
}

HostNodes host_nodes(const HardwareTopology& topo) {
  HostNodes h;
  for (const MemoryNode& n : topo.nodes) {
    if (n.kind == NodeKind::kHostPinned && h.pinned == kMaxNodes) h.pinned = n.id;
    if (n.kind == NodeKind::kHostPageable && h.pageable == kMaxNodes) h.pageable = n.id;
    if (n.kind == NodeKind::kDisk && h.disk == kMaxNodes) h.disk = n.id;
  }
  return h;
}

CopyRoute route_copy(const HardwareTopology& topo, NodeId src, NodeId dst) {
  CopyRoute r;
  if (src == dst) return r;
  if (const Link* l = topo.find_link(src, dst)) {
    r.hops = 1;
    r.links[0] = l->id;
    return r;
  }
  const NodeId pinned = host_nodes(topo).pinned;
  const Link* a = topo.find_link(src, pinned);
  const Link* b = topo.find_link(pinned, dst);
  if (a && b) {
    r.hops = 2;
    r.links[0] = a->id;
    r.links[1] = b->id;
  }
  return r;
}

LiveTables build_live_tables(const IndexedTree& tree, const HardwareTopology& topo, const std::vector<CopySet>& cs,
                             NodeId device, const std::vector<PrefetchOfferSummary>& offers) {
  LiveTables L;
  build_live_tables(L, tree, topo, cs, device, offers);
  return L;
}

void build_live_tables(LiveTables& L, const IndexedTree& tree, const HardwareTopology& topo,
                       const std::vector<CopySet>& cs, NodeId device, const std::vector<PrefetchOfferSummary>& offers) {
  L.device = device;
  L.pinned_weight_bytes = L.private_pageable_bytes = L.clean_backed_bytes = 0;
  L.host = host_nodes(topo);
  const CopySet dev = bit(device), pin = bit(L.host.pinned), page = bit(L.host.pageable), disk = bit(L.host.disk);
  CopySet others = 0;
  for (const MemoryNode& n : topo.nodes)
    if (n.kind == NodeKind::kDevice && n.id != device) others |= bit(n.id);
  const int n_obj = tree.object_count();
  auto set_of = [&](int obj) -> CopySet { return obj >= 0 && size_t(obj) < cs.size() ? cs[size_t(obj)] : disk; };
  auto source = [&](CopySet c) -> uint8_t {
    if (c & dev) return kOnDevice;
    if (c & pin) return kPinned;
    if (c & others) return kPeer;
    if (c & page) return kPageable;
    return kDiskOnly;
  };
  auto mirrored = [&](CopySet c) { return (c & ~dev & (pin | page | disk | others)) != 0; };
  for (int o = 0; o < n_obj; ++o) {
    const CopySet c = set_of(o);
    const uint64_t b = tree.object_bytes[size_t(o)];
    if (c & pin) L.pinned_weight_bytes += b;
    if (c & page) {
      if (size_t(o) < tree.object_clean_backed.size() && tree.object_clean_backed[size_t(o)])
        L.clean_backed_bytes += b;
      else
        L.private_pageable_bytes += b;
    }
  }
  L.groups.resize(tree.groups.size());
  for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
    const MoeGroup& g = tree.groups[gi];
    GroupLive& G = L.groups[gi];
    const size_t n = size_t(g.count), m = n + 1;
    G.on_dev_prefix.assign(m, 0), G.stage_prefix.assign(m, 0), G.disk_prefix.assign(m, 0), G.peer_prefix.assign(m, 0);
    G.pinned_prefix.assign(m, 0);
    G.d2h_suffix.assign(m, 0), G.drop_suffix.assign(m, 0), G.drop_bytes_suffix.assign(m, 0), G.unpinned_suffix.assign(m, 0);
    G.diskonly_suffix.assign(m, 0), G.peer_suffix.assign(m, 0), G.next_off_dev.assign(m, int(n));
    for (size_t j = 0; j < n; ++j) {
      const ExpertEntry& e = tree.experts[size_t(g.first) + j];
      const CopySet c = set_of(e.obj);
      const uint8_t s = source(c);
      G.on_dev_prefix[j + 1] = G.on_dev_prefix[j] + (s == kOnDevice ? e.bytes : 0);
      G.stage_prefix[j + 1] = G.stage_prefix[j] + (s == kPageable || s == kDiskOnly ? e.bytes : 0);
      G.disk_prefix[j + 1] = G.disk_prefix[j] + (s == kDiskOnly ? e.bytes : 0);
      G.peer_prefix[j + 1] = G.peer_prefix[j] + (s == kPeer ? e.bytes : 0);
      G.pinned_prefix[j + 1] = G.pinned_prefix[j] + ((c & pin) ? e.bytes : 0);
    }
    for (size_t j = n; j-- > 0;) {
      const ExpertEntry& e = tree.experts[size_t(g.first) + j];
      const CopySet c = set_of(e.obj);
      const uint8_t s = source(c);
      const bool on = s == kOnDevice, mir = mirrored(c);
      G.d2h_suffix[j] = G.d2h_suffix[j + 1] + (on && !mir ? e.bytes : 0);
      G.drop_suffix[j] = G.drop_suffix[j + 1] + (on && mir ? 1 : 0);
      G.drop_bytes_suffix[j] = G.drop_bytes_suffix[j + 1] + (on && mir ? e.bytes : 0);
      // Streamed from: pinned (a pinned copy, or one written back there by the moves), else staged from pageable,
      // else read from disk and staged.
      const bool via_pinned = (c & pin) || (on && !mir) || s == kPeer || (on && (c & others) && !(c & (page | disk)));
      const bool disk_only = !via_pinned && !(c & page);
      G.unpinned_suffix[j] = G.unpinned_suffix[j + 1] + (via_pinned ? 0 : e.bytes);
      G.diskonly_suffix[j] = G.diskonly_suffix[j + 1] + (disk_only ? e.bytes : 0);
      G.peer_suffix[j] = G.peer_suffix[j + 1] + (s == kPeer ? e.bytes : 0);
      G.next_off_dev[j] = on ? G.next_off_dev[j + 1] : int(j);
    }
  }
  L.leaf_source.resize(tree.leaves.size());
  L.leaf_mirrored.resize(tree.leaves.size());
  L.leaf_pinned.resize(tree.leaves.size());
  L.leaf_offer_ready.assign(tree.leaves.size(), std::numeric_limits<double>::quiet_NaN());
  std::vector<int> leaf_of;
  if (!offers.empty()) leaf_of.assign(size_t(std::max(n_obj, 0)), -1);
  for (size_t i = 0; i < tree.leaves.size(); ++i) {
    const TreeLeaf& l = tree.leaves[i];
    const CopySet c = set_of(l.obj);
    L.leaf_source[i] = l.obj < 0 ? kOnDevice : source(c);
    L.leaf_mirrored[i] = l.obj >= 0 && mirrored(c);
    L.leaf_pinned[i] = l.obj >= 0 && (c & pin) != 0;
    if (!leaf_of.empty() && l.obj >= 0 && l.obj < n_obj) leaf_of[size_t(l.obj)] = int(i);
  }
  for (const PrefetchOfferSummary& o : offers) {
    if (o.dst != device || o.obj < 0 || o.obj >= n_obj || leaf_of[size_t(o.obj)] < 0) continue;
    double& r = L.leaf_offer_ready[size_t(leaf_of[size_t(o.obj)])];
    r = std::isnan(r) ? o.ready_ms : std::min(r, o.ready_ms);
  }
}

uint64_t resident_bytes(const IndexedTree& tree, const ResidencyDecision& d) {
  uint64_t b = 0;
  for (size_t i = 0; i < tree.leaves.size(); ++i)
    if (i < d.leaf_place.size() && d.leaf_place[i] == uint8_t(LeafPlace::kResident)) b += tree.leaves[i].weight_bytes;
  for (size_t g = 0; g < tree.groups.size(); ++g)
    if (g < d.group_k.size()) b += tree.groups[g].prefix_bytes[size_t(std::clamp(d.group_k[g], 0, tree.groups[g].count))];
  return b;
}

int capacity_rows(const TreeShape& shape, const RequestShape& req) {
  const int rows = std::max(req.rows, 1);
  const int p = std::clamp(shape.pass_rows, 1, rows);
  return std::max(p, req.next_expected_rows >= rows ? req.next_expected_rows : 0);
}

TreeEval evaluate_tree(const IndexedTree& tree, const LiveTables& live, const TreeShape& shape,
                       const ResidencyDecision& d, const HardwareProbe& hw, const RealProbe& real,
                       const Formula& formula, const RequestShape& req, const ResidencyDecision* target,
                       TreeTrace* trace, double gpu_cutoff_ms) {
  TreeEval ev;
  if (d.device < 0 || size_t(d.device) >= hw.devices.size()) {
    ev.finishes = false;
    ev.total_ms = ev.lower_bound_ms = kInf;
    return ev;
  }
  const ComputeDevice& gpu = hw.devices[size_t(d.device)];
  const ComputeDevice* cpu = d.cpu >= 0 && size_t(d.cpu) < hw.devices.size() ? &hw.devices[size_t(d.cpu)] : nullptr;
  const HardwareTopology& topo = hw.topo;
  const NodeId dev = gpu.home_node;
  const HostNodes& hn = live.host;
  const Link* h2d = topo.find_link(hn.pinned, dev);
  const Link* d2h = topo.find_link(dev, hn.pinned);
  const Link* stg = topo.find_link(hn.pageable, hn.pinned);
  const Link* dsk = topo.find_link(hn.disk, hn.pageable);
  const Link* inp = topo.find_in_place_link(hn.pinned, dev);
  const MemoryNode* dev_node = topo.node(dev);
  const uint64_t dev_granule = dev_node ? dev_node->granule_bytes : 0;
  const VmmGranuleCost vmm = dev_node && dev_node->supports_vmm ? dev_node->vmm : VmmGranuleCost{};

  const int R = std::max(req.rows, 1);
  const int p = std::clamp(shape.pass_rows, 1, R);
  const int s_max = std::clamp(shape.slice_rows, 1, std::min(p, std::max(req.max_slice_rows, 1)));
  const int passes = (R + p - 1) / p;
  const int last_rows = R - (passes - 1) * p;
  const int depth = std::max(shape.prefetch_depth, 0);
  const int ahead = std::max(shape.stage_ahead, 0);
  const int ring_slots = ahead + 1;
  const int cap_rows = capacity_rows(shape, req);
  const size_t U1 = tree.units.size();
  ev.passes = passes;
  ev.per_visit_stall.assign(U1, 0.0);

  auto k_of = [&](size_t g) { return g < d.group_k.size() ? std::clamp(d.group_k[g], 0, tree.groups[g].count) : 0; };
  auto mode_of = [&](size_t g) { return cold_mode(d, g, cpu != nullptr); };
  auto host_of = [&](size_t g) { return mode_of(g) == ColdMode::kHostCompute; };
  auto resident_leaf = [&](size_t i) { return leaf_resident(d, i); };
  auto offered = [&](size_t i) { return !std::isnan(live.leaf_offer_ready[i]); };

  auto unit_bytes = [&](const TreeUnit& u, double rows) { return visit_bytes(tree, live, d, cpu != nullptr, u, rows); };

  // ---- the moves before the first visit ----
  double mv_h2d = 0, mv_stage = 0, mv_disk = 0, mv_peer = 0, wb = 0, peer_wb = 0, drop_bytes = 0;
  int drops = 0;
  // The residents' pinned copies, and those of them single-copy ownership gives up while they are resident.
  uint64_t res_pinned = 0, released = 0;
  for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
    const MoeGroup& g = tree.groups[gi];
    const GroupLive& G = live.groups[gi];
    const size_t k = size_t(k_of(gi));
    res_pinned += G.pinned_prefix[k];
    if (formula.single_copy_experts) released += G.pinned_prefix[k];
    mv_h2d += double(g.prefix_bytes[k] - G.on_dev_prefix[k]);
    mv_stage += double(G.stage_prefix[k]);
    mv_disk += double(G.disk_prefix[k]);
    mv_peer += double(G.peer_prefix[k]);
    wb += double(G.d2h_suffix[k]);
    drops += G.drop_suffix[k];
    drop_bytes += double(G.drop_bytes_suffix[k]);
    peer_wb += double(G.peer_suffix[k]);
  }
  for (size_t i = 0; i < tree.leaves.size(); ++i) {
    const TreeLeaf& l = tree.leaves[i];
    if (l.obj < 0 || l.weight_bytes == 0) continue;
    const double b = double(l.weight_bytes);
    const uint8_t s = live.leaf_source[i];
    if (resident_leaf(i) && live.leaf_pinned[i]) {
      res_pinned += l.weight_bytes;
      if (formula.single_copy_leaves) released += l.weight_bytes;
    }
    if (resident_leaf(i)) {
      if (s == kOnDevice) continue;
      mv_h2d += b;
      if (s == kPageable || s == kDiskOnly) mv_stage += b;
      if (s == kDiskOnly) mv_disk += b;
      if (s == kPeer) mv_peer += b;
    } else if (s == kOnDevice) {
      if (live.leaf_mirrored[i])
        ++drops, drop_bytes += b;
      else
        wb += b;
    } else if (s == kPeer && !offered(i)) {
      peer_wb += b;
    }
  }
  // Weights only on another device reach this one over a peer link, else through host pinned memory (that device's
  // D2H, then this one's H2D): no link between devices of different vendors.
  NodeId peer_node = NodeId(kMaxNodes);
  if (mv_peer + peer_wb > 0.0) {
    for (const MemoryNode& n : topo.nodes)
      if (n.kind == NodeKind::kDevice && n.id != dev) {
        peer_node = n.id;
        break;
      }
  }
  const CopyRoute peer_route = peer_node < kMaxNodes ? route_copy(topo, peer_node, dev) : CopyRoute{};
  {
    std::vector<ActiveTransfer> act;
    std::vector<double> bytes;
    std::vector<double> overhead;
    auto lane = [&](const Link* l, double b) {
      if (!(b > 0.0)) return true;
      if (!l) return false;
      act.push_back({l->id, 0.0});
      bytes.push_back(b);
      overhead.push_back(l->fixed_overhead_ms);
      return true;
    };
    bool ok = true;
    double peer_direct = 0.0, peer_host = mv_peer + peer_wb;
    if (peer_route.hops == 1) {
      peer_direct = mv_peer;
      peer_host = peer_wb;
      mv_h2d -= mv_peer;
    }
    ok = lane(h2d, mv_h2d) && ok;
    ok = lane(d2h, wb) && ok;
    ok = lane(stg, mv_stage) && ok;
    ok = lane(dsk, mv_disk) && ok;
    if (peer_direct > 0.0) ok = lane(topo.link(peer_route.links[0]), peer_direct) && ok;
    if (peer_host > 0.0) {
      const Link* peer_d2h = peer_node < kMaxNodes ? topo.find_link(peer_node, hn.pinned) : nullptr;
      ok = lane(peer_d2h, peer_host) && ok;
    }
    const size_t own = act.size();
    for (const ActiveTransfer& t : real.background_transfers) act.push_back(t);
    const std::vector<double> rate = allocate_bandwidth(topo, act);
    double mv = 0.0;
    for (size_t i = 0; i < own; ++i) mv = std::max(mv, overhead[i] + ms_for(bytes[i], rate[i]));
    if (!ok) mv = kInf;
    // The pool's page-table work is the driver's, serial with the copies: every granule the new residents map, and
    // every granule the leaving ones (written back or dropped) unmap.  Unmeasured: a flat price per dropped object.
    double vmm_ms = double(drops) * formula.unmap_ms_per_object;
    if (vmm.valid()) {
      vmm_ms = double(granules(mv_h2d, dev_granule)) * (vmm.map_ms_per_granule + vmm.access_ms_per_granule) +
               double(granules(wb + drop_bytes, dev_granule)) * vmm.unmap_ms_per_granule;
    }
    ev.move_in_ms = mv + vmm_ms;
    ev.move_in_bytes = uint64_t(mv_h2d + mv_peer);
    ev.writeback_bytes = uint64_t(wb + peer_wb);
    if (trace) {
      trace->move_h2d_bytes = uint64_t(mv_h2d);
      trace->move_stage_bytes = uint64_t(mv_stage);
      trace->move_disk_bytes = uint64_t(mv_disk);
      trace->move_peer_bytes = uint64_t(mv_peer);
      trace->writeback_bytes = uint64_t(wb + peer_wb);
      trace->drops = drops;
    }
  }

  // ---- per-visit bytes: a full pass and the last (shorter) one ----
  const int variants = last_rows != p ? 2 : 1;
  std::vector<VisitBytes> vb(size_t(variants) * U1);
  double sum_pull = 0, sum_stage = 0, sum_disk = 0, sum_mapped = 0;
  for (int v = 0; v < variants; ++v)
    for (size_t u = 0; u < U1; ++u) vb[size_t(v) * U1 + u] = unit_bytes(tree.units[u], v == 0 ? p : last_rows);
  auto sum_visits = [&] {
    sum_pull = sum_stage = sum_disk = sum_mapped = 0.0;
    for (int i = 0; i < passes; ++i) {
      const size_t v = (variants == 2 && i == passes - 1) ? 1 : 0;
      for (size_t u = 0; u < U1; ++u) {
        const VisitBytes& b = vb[v * U1 + u];
        sum_pull += b.pull, sum_stage += b.stage, sum_disk += b.disk, sum_mapped += b.mapped;
      }
    }
  };
  sum_visits();

  // ---- legality: in-place mapped reads (kHostRead) require a pinned host copy ----
  for (size_t i = 0; i < tree.leaves.size(); ++i) {
    const TreeLeaf& l = tree.leaves[i];
    if (resident_leaf(i) || l.obj < 0 || l.weight_bytes == 0 || !(l.read_bytes() > 0.0) || offered(i)) continue;
    if (leaf_place(d, i) != LeafPlace::kHostRead) continue;
    const uint8_t s = live.leaf_source[i];
    const bool has_pinned = live.leaf_pinned[i] || (s == kOnDevice && !live.leaf_mirrored[i]) || s == kPeer;
    if (!has_pinned) {
      ev.finishes = false;
      ev.feasible = false;
      ev.total_ms = ev.lower_bound_ms = kInf;
      return ev;
    }
  }
  for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
    if (mode_of(gi) != ColdMode::kHostRead) continue;
    const MoeGroup& g = tree.groups[gi];
    const size_t k = size_t(k_of(gi));
    if (k < size_t(g.count) && live.groups[gi].unpinned_suffix[k] > 0 && g.touched_suffix_bytes(int(k), p) > 0.0) {
      ev.finishes = false;
      ev.feasible = false;
      ev.total_ms = ev.lower_bound_ms = kInf;
      return ev;
    }
  }

  // ---- the pinned budget: what the host copies under this decision need, and what spills to pageable memory ----
  // Host copies in pinned memory after the moves: every pinned copy, less the ones resident weights give up (single
  // copy), plus the single copies written back.  Past the pinned capacity (less the step's other pinned bytes and its
  // staging ring), the excess goes to pageable memory: first copies that need no staging (resident weights' mirrors
  // and CPU-computed cold experts, which the CPU reads locally from pageable memory), then streamed cold weights
  // (a uniform share phi of streamed reads staged through the ring).  kHostRead cold weights require pinned memory
  // and never spill to pageable: if they exceed the remaining pinned budget, inequality 2 refuses the plan.
  const UsableCapacities caps = [&] {
    std::vector<DeviceMemoryInputs> dm = real.device_memory;
    bool named = false;
    for (const DeviceMemoryInputs& m : dm) named = named || m.node == dev;
    if (!named) {
      DeviceMemoryInputs m;
      m.node = dev;
      m.free_bytes = topo.usable_bytes(dev);
      dm.push_back(m);
    }
    UsableCapacities c = compute_usable_capacities(dm, real.host_memory);
    if (real.host_memory.avail_ram_bytes == 0 && real.host_memory.pin_limit_bytes == 0) {
      c.pinned = c.ram_total = UINT64_MAX;  // no host report: the host inequalities are not checked
    }
    return c;
  }();
  const uint64_t pinned_w = live.pinned_weight_bytes - std::min(released, live.pinned_weight_bytes) + uint64_t(wb + peer_wb);
  const uint64_t mirror_pinned = res_pinned - std::min(released, res_pinned);
  uint64_t cpu_pinned = 0, mapped_pinned = 0;
  for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
    const MoeGroup& g = tree.groups[gi];
    const GroupLive& G = live.groups[gi];
    const size_t k = size_t(k_of(gi));
    if (k >= size_t(g.count)) continue;
    const uint64_t grp_cold_pinned =
        (G.pinned_prefix[size_t(g.count)] - G.pinned_prefix[k]) + G.d2h_suffix[k] + G.peer_suffix[k];
    const ColdMode cm = mode_of(gi);
    if (cm == ColdMode::kHostCompute) cpu_pinned += grp_cold_pinned;
    else if (cm == ColdMode::kHostRead) mapped_pinned += grp_cold_pinned;
  }
  for (size_t i = 0; i < tree.leaves.size(); ++i) {
    const TreeLeaf& l = tree.leaves[i];
    if (resident_leaf(i) || l.obj < 0 || l.weight_bytes == 0 || offered(i)) continue;
    if (leaf_place(d, i) != LeafPlace::kHostRead) continue;
    const uint8_t s = live.leaf_source[i];
    const bool has_pinned = live.leaf_pinned[i] || (s == kOnDevice && !live.leaf_mirrored[i]) || s == kPeer;
    if (has_pinned) mapped_pinned += l.weight_bytes;
  }
  const uint64_t no_stage_pinned = std::min(pinned_w, saturating_add(mirror_pinned, cpu_pinned));
  const uint64_t gpu_cold_pinned = pinned_w - no_stage_pinned;
  const uint64_t mapped_pinned_clamped = std::min(mapped_pinned, gpu_cold_pinned);
  const uint64_t streamed_pinned = gpu_cold_pinned - mapped_pinned_clamped;
  uint64_t spill = 0, spill_cold = 0, spill_ring = 0;
  if (caps.pinned != UINT64_MAX) {
    uint64_t other_pinned = saturating_add(real.pinned_kv_bytes, real.pinned_lease_bytes);
    for (const HostSpaceDemand& h : real.other_host_parts)
      other_pinned = saturating_add(other_pinned, h.pinned_weight_bytes + h.pinned_kv_bytes + h.staging_ring_bytes +
                                                      h.transient_pin_bytes);
    // Streamed reads from pinned memory (kHostRead weights never spill to pageable), each slot the ring needs at phi.
    auto pinned_stream_read = [](const VisitBytes& b) { return std::max(0.0, b.pull - b.stage); };
    auto ring_at = [&](double phi) -> uint64_t {
      double slot = 0.0;
      bool staged = false;
      for (const VisitBytes& b : vb) {
        const double st = b.stage + phi * pinned_stream_read(b);
        staged = staged || st > 0.0;
        slot = std::max(slot, st);
      }
      if (!staged) return 0;
      const uint64_t s = formula.staging_slot_bytes ? formula.staging_slot_bytes : uint64_t(std::ceil(slot));
      return uint64_t(ahead + 1) * s;
    };
    const uint64_t fixed_need = saturating_add(pinned_w, other_pinned);
    auto excess_at = [&](uint64_t ring) {
      const uint64_t need = saturating_add(fixed_need, ring);
      return need > caps.pinned ? need - caps.pinned : uint64_t(0);
    };
    double phi = 0.0;
    for (int it = 0; it < 8; ++it) {
      const uint64_t excess = excess_at(ring_at(phi));
      const uint64_t cold = excess - std::min(excess, no_stage_pinned);
      if (double(cold) <= phi * double(streamed_pinned)) break;
      if (cold >= streamed_pinned) {
        phi = streamed_pinned > 0 ? 1.0 : 0.0;  // past every spillable byte: inequality 2 refuses the rest
        break;
      }
      phi = double(cold) / double(streamed_pinned);
    }
    if (phi > 0.0) {
      for (VisitBytes& b : vb) b.stage += phi * pinned_stream_read(b);
      sum_visits();
    }
    spill_ring = ring_at(phi);
    const uint64_t excess = excess_at(spill_ring);
    spill_cold = std::min(excess - std::min(excess, no_stage_pinned), streamed_pinned);
    spill = std::min(excess, no_stage_pinned) + spill_cold;
  }
  ev.spill_bytes = spill;
  ev.spill_cold_bytes = spill_cold;

  // ---- restore toward the steady layout ----
  const bool returns = target && req.next_expected_rows > 0 && req.next_expected_rows < R;
  std::vector<double> release(U1, 0.0);
  double sum_restore = 0.0, sum_unmap_after = 0.0;
  if (returns) {
    for (size_t u = 0; u < U1; ++u) {
      const TreeUnit& un = tree.units[u];
      if (!un.last_visit) continue;
      if (un.kind == TreeNodeKind::kLeaf) {
        const size_t i = size_t(un.ref);
        const bool want = i < target->leaf_place.size() && target->leaf_place[i] == uint8_t(LeafPlace::kResident);
        if (want && !resident_leaf(i)) release[u] = double(tree.leaves[i].weight_bytes);
        if (!want && resident_leaf(i) && live.leaf_source[i] != kOnDevice) sum_unmap_after += double(tree.leaves[i].weight_bytes);
      } else {
        const size_t gi = size_t(un.ref);
        const MoeGroup& g = tree.groups[gi];
        const int tk = gi < target->group_k.size() ? std::clamp(target->group_k[gi], 0, g.count) : 0;
        const int k = k_of(gi);
        if (tk > k) release[u] = double(g.prefix_bytes[size_t(tk)] - g.prefix_bytes[size_t(k)]);
        if (k > tk) sum_unmap_after += double(g.prefix_bytes[size_t(k)] - g.prefix_bytes[size_t(tk)]);
      }
      sum_restore += release[u];
    }
    ev.restore_bytes = uint64_t(sum_restore);
  }

  // ---- contended rates for the pass (including CPU reads sharing Host_DDR) ----
  double v_h2d = 0, v_stage = 0, v_disk = 0, v_mapped = 0;
  double v_cpu_mem = cpu ? cpu->mem_bw_bps : 0.0;
  bool any_cpu_work = false;
  if (cpu) {
    for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
      if (host_of(gi) && tree.groups[gi].touched_suffix_bytes(k_of(gi), p) > 0.0) {
        any_cpu_work = true;
        break;
      }
    }
  }
  int ddr_bus = -1;
  for (const BusGroup& b : topo.buses) {
    if (b.name == "Host_DDR" && b.id < 32 && std::isfinite(b.bandwidth_bps)) {
      ddr_bus = int(b.id);
      break;
    }
  }
  bool links_ok = true;
  {
    std::vector<ActiveTransfer> act;
    int ih = -1, is = -1, id = -1, im = -1, icpu = -1;
    if (sum_mapped > 0.0) {
      if (inp) im = int(act.size()), act.push_back({inp->id, 0.0});
      else links_ok = false;
    }
    if (sum_pull + sum_restore > 0.0) {
      if (h2d) ih = int(act.size()), act.push_back({h2d->id, 0.0});
      else links_ok = sum_pull + sum_restore <= 0.0;
    }
    if (sum_stage > 0.0) {
      if (stg) is = int(act.size()), act.push_back({stg->id, 0.0});
      else links_ok = false;
    }
    if (sum_disk > 0.0) {
      if (dsk) id = int(act.size()), act.push_back({dsk->id, 0.0});
      else links_ok = false;
    }
    for (const ActiveTransfer& t : real.background_transfers) act.push_back(t);
    const bool cpu_on_ddr = any_cpu_work && cpu && cpu->mem_bw_bps > 0.0 && ddr_bus >= 0;
    std::vector<double> rate;
    if (cpu_on_ddr) {
      HardwareTopology eff_topo = topo;
      const LinkId cpu_link_id = LinkId(kNoLink - 1);
      eff_topo.links.push_back({cpu_link_id, hn.pageable, hn.pageable, BusMask(1u) << ddr_bus, cpu->mem_bw_bps, 0.0,
                                /*in_place=*/true});
      icpu = int(act.size());
      act.push_back({cpu_link_id, cpu->mem_bw_bps});
      rate = allocate_bandwidth(eff_topo, act);
    } else {
      rate = allocate_bandwidth(topo, act);
    }
    if (ih >= 0) v_h2d = rate[size_t(ih)];
    if (is >= 0) v_stage = rate[size_t(is)];
    if (id >= 0) v_disk = rate[size_t(id)];
    if (im >= 0) v_mapped = rate[size_t(im)];
    if (icpu >= 0) v_cpu_mem = rate[size_t(icpu)];
  }
  const double h2d_over = h2d ? h2d->fixed_overhead_ms : 0.0;
  const double stg_over = stg ? stg->fixed_overhead_ms : 0.0;
  const double dsk_over = dsk ? dsk->fixed_overhead_ms : 0.0;
  // In-place reads inside a visit's kernels: the bytes over the in-place link, or, where the link measured a gather
  // (a side-stream copy of the cold experts into scratch), that instead when it is faster; a visit that touches no cold
  // expert (the all-resident cliff) pays neither.
  const double v_h2d_alone = h2d ? topo.uncontended_bps(h2d->id) : 0.0;
  auto in_place_ms = [&](double bytes, double objects, double any) {
    if (!(bytes > 0.0)) return 0.0;
    const double mapped = ms_for(bytes, v_mapped);
    if (!inp || !(inp->gather_overhead_ms > 0.0) || !(inp->gather_save_per_object_ms > 0.0)) return mapped;
    const double gather = std::max(ms_for(bytes, v_h2d > 0.0 ? v_h2d : v_h2d_alone),
                                   mapped + any * inp->gather_overhead_ms - inp->gather_save_per_object_ms * objects);
    return std::min(mapped, gather);
  };

  // ---- one visit's compute ----
  const double pos0 = double(std::max<int64_t>(req.pos_begin, 0));
  // A visit whose slice time does not move with its position (a group, or a leaf whose FLOPs and reads ignore the
  // context, on an op without a context curve): every full slice costs the same, so each width is priced once and
  // added slice by slice (the same sum, in the same order).
  auto slice_invariant = [&](const TreeUnit& un) {
    if (un.kind == TreeNodeKind::kLeaf) {
      const TreeLeaf& l = tree.leaves[size_t(un.ref)];
      return l.flops.per_row_ctx == 0.0 && l.kv_bytes_per_tok == 0.0 && gpu.op(l.op, l.dtype).ctx_factor.knots.empty();
    }
    const MoeGroup& g = tree.groups[size_t(un.ref)];
    return gpu.op(OpKind::kMoe, g.dtype).ctx_factor.knots.empty();
  };
  // One slice of a visit: slice j of a pass whose first row sits at `base`, of `sj` rows.
  auto gpu_slice_ms = [&](const TreeUnit& un, double base, int j, double sj) {
    const double begin = base + double(j) * double(s_max);
    const double mid = begin + sj * 0.5;
    LeafWork w;
    w.slice_rows = sj;
    w.ctx_pos = mid;
    double extra = 0.0;  // in-place reads, inside the visit's kernels
    if (un.kind == TreeNodeKind::kLeaf) {
      const size_t i = size_t(un.ref);
      const TreeLeaf& l = tree.leaves[i];
      w.op = l.op;
      w.dtype = l.dtype;
      w.flops = l.flops.at(sj, mid);
      double ctx_read = begin + sj;
      if (l.flops.ctx_window > 0.0) ctx_read = std::min(ctx_read, l.flops.ctx_window);
      const bool in_place = !resident_leaf(i) && leaf_place(d, i) == LeafPlace::kHostRead && !offered(i);
      // A slice re-reads the weights (each slice its own kernels): in place, every slice crosses the link.
      if (in_place) extra = ms_for(l.read_bytes(), v_mapped);
      w.local_bytes = (in_place ? 0.0 : l.read_bytes()) + l.act_bytes_per_row * sj + l.kv_bytes_per_tok * ctx_read;
    } else {
      const size_t gi = size_t(un.ref);
      const MoeGroup& g = tree.groups[gi];
      const int k = k_of(gi);
      w.op = OpKind::kMoe;
      w.dtype = g.dtype;
      const double all = g.touched_suffix_bytes(0, sj);
      const double cold = g.touched_suffix_bytes(k, sj);
      switch (mode_of(gi)) {
        case ColdMode::kHostCompute:
          w.flops = sj * g.prefix_p[size_t(k)] * g.flops_per_pair;
          w.local_bytes = std::max(0.0, all - cold) + g.act_bytes_per_row * sj;
          break;
        case ColdMode::kHostRead:
          w.flops = sj * g.prefix_p.back() * g.flops_per_pair;
          w.local_bytes = std::max(0.0, all - cold) + g.act_bytes_per_row * sj;
          extra = in_place_ms(cold, g.touched_suffix_experts(k, sj), 1.0 - g.p_all_hit(k, sj));
          break;
        case ColdMode::kStreamed:
          w.flops = sj * g.prefix_p.back() * g.flops_per_pair;
          w.local_bytes = all + g.act_bytes_per_row * sj;
          break;
      }
    }
    return leaf_compute_ms(gpu, w) + extra;
  };
  auto gpu_ms = [&](const TreeUnit& un, int pass, int rows) {
    double c = 0.0;
    const int n_slices = (rows + s_max - 1) / s_max;
    const double base = pos0 + double(pass) * double(p);
    if (n_slices > 1 && slice_invariant(un)) {
      const int full = rows / s_max;
      const double each = gpu_slice_ms(un, base, 0, double(s_max));
      for (int j = 0; j < full; ++j) c += each;
      if (full < n_slices) c += gpu_slice_ms(un, base, full, double(rows - full * s_max));
      return c;
    }
    for (int j = 0; j < n_slices; ++j) c += gpu_slice_ms(un, base, j, double(std::min(s_max, rows - j * s_max)));
    return c;
  };
  ComputeDevice eff_cpu;
  if (cpu) {
    eff_cpu = *cpu;
    eff_cpu.mem_bw_bps = v_cpu_mem;
  }
  auto cpu_ms = [&](const TreeUnit& un, int rows) {
    if (un.kind != TreeNodeKind::kMoeGroup || !host_of(size_t(un.ref))) return 0.0;
    const size_t gi = size_t(un.ref);
    const MoeGroup& g = tree.groups[gi];
    const int k = k_of(gi);
    LeafWork w;
    w.op = OpKind::kMoe;
    w.dtype = g.dtype;
    w.slice_rows = rows;
    w.flops = double(rows) * (g.prefix_p.back() - g.prefix_p[size_t(k)]) * g.flops_per_pair;
    w.local_bytes = g.touched_suffix_bytes(k, rows) + g.act_bytes_per_row * rows;
    if (!(w.flops > 0.0) && !(g.touched_suffix_bytes(k, rows) > 0.0)) return 0.0;
    // Its rows go to the CPU and its results come back over the device's link.
    const double v_act = v_h2d > 0.0 ? v_h2d : topo.uncontended_bps(h2d ? h2d->id : kNoLink);
    return leaf_compute_ms(eff_cpu, w) + 2.0 * ms_for(g.act_bytes_per_row * rows, v_act);
  };
  // Visits whose time does not move with the context are priced once per variant.
  auto ctx_dependent = [&](const TreeUnit& un) {
    if (un.kind != TreeNodeKind::kLeaf) return false;
    const TreeLeaf& l = tree.leaves[size_t(un.ref)];
    return l.flops.per_row_ctx != 0.0 || l.kv_bytes_per_tok != 0.0;
  };
  std::vector<double> base_c(size_t(variants) * U1, 0.0);
  for (int v = 0; v < variants; ++v)
    for (size_t u = 0; u < U1; ++u) {
      const TreeUnit& un = tree.units[u];
      const int rows = v == 0 ? p : last_rows;
      const double host = cpu_ms(un, rows);
      base_c[size_t(v) * U1 + u] = ctx_dependent(un) ? host : std::max(gpu_ms(un, 0, rows), host);
    }

  // ---- the three clocks ----
  const size_t U = size_t(passes) * U1;
  std::vector<double> G(U, 0.0), X(U, 0.0), ring_rel(U, 0.0);
  std::vector<std::pair<double, double>> busy;  // H2D pull intervals, in order
  busy.reserve(U);
  double S_last = 0.0, X_last = 0.0, G_prev = 0.0;
  bool finishes = links_ok && std::isfinite(ev.move_in_ms);
  if (trace) trace->units.assign(U, TreeTraceUnit{});
  for (int i = 0; i < passes; ++i) {
    const size_t v = (variants == 2 && i == passes - 1) ? 1 : 0;
    const int rows = v == 0 ? p : last_rows;
    for (size_t u = 0; u < U1; ++u) {
      if (G_prev >= gpu_cutoff_ms) {
        ev.cut = true;
        ev.feasible = ev.finishes = false;
        ev.total_ms = ev.lower_bound_ms = kInf;
        return ev;
      }
      const size_t t = size_t(i) * U1 + u;
      const TreeUnit& un = tree.units[u];
      const VisitBytes& b = vb[v * U1 + u];
      const double issue_pull = t >= size_t(depth) + 1 ? G[t - size_t(depth) - 1] : 0.0;
      const double issue_stage = t >= size_t(depth + ahead) + 1 ? G[t - size_t(depth + ahead) - 1] : 0.0;
      double ready = 0.0, stage_start = 0.0, stage_end = 0.0, pull_start = 0.0, pull_end = 0.0;
      if (b.stage + b.disk > 0.0) {
        const double ring_free = t >= size_t(ring_slots) ? ring_rel[t - size_t(ring_slots)] : 0.0;
        stage_start = std::max({S_last, ring_free, issue_stage});
        const double dur = (b.disk > 0.0 ? dsk_over + ms_for(b.disk, v_disk) : 0.0) +
                           (b.stage > 0.0 ? stg_over + ms_for(b.stage, v_stage) : 0.0);
        S_last = stage_end = stage_start + dur;
        ready = stage_end;
      }
      if (b.pull > 0.0) {
        pull_start = std::max({X_last, ready, issue_pull});
        X_last = pull_end = pull_start + h2d_over + ms_for(b.pull, v_h2d);
        busy.emplace_back(pull_start, pull_end);
        ready = std::max(ready, pull_end);
      }
      X[t] = X_last;
      if (un.kind == TreeNodeKind::kLeaf && offered(size_t(un.ref)))
        ready = std::max(ready, live.leaf_offer_ready[size_t(un.ref)] - ev.move_in_ms);
      const double start = std::max(G_prev, ready);
      const double stall = std::max(0.0, ready - G_prev);
      ev.per_visit_stall[u] += stall;
      ev.exposed_stall_ms += stall;
      double c = base_c[v * U1 + u];
      if (ctx_dependent(un)) c = std::max(c, gpu_ms(un, i, rows));
      ev.compute_ms += c;
      G[t] = G_prev = start + c;
      ring_rel[t] = b.pull > 0.0 ? pull_end : (b.stage > 0.0 ? G[t] : X_last);
      if (trace) {
        TreeTraceUnit& tu = trace->units[t];
        tu.pass = i, tu.unit = int(u);
        tu.disk_bytes = uint64_t(b.disk), tu.stage_bytes = uint64_t(b.stage), tu.pull_bytes = uint64_t(b.pull);
        tu.stage_start = stage_start, tu.stage_end = stage_end, tu.pull_start = pull_start, tu.pull_end = pull_end;
        tu.gpu_start = start, tu.gpu_end = G[t];
        tu.host_ms = cpu_ms(un, rows);
        if (i == passes - 1) tu.restore_bytes = uint64_t(release[u]);
      }
    }
  }
  if (!std::isfinite(G_prev)) finishes = false;

  // ---- the causal tail-restore queue over the last pass ----
  if (returns && sum_restore > 0.0) {
    const double v = v_h2d > 0.0 ? v_h2d : topo.uncontended_bps(h2d ? h2d->id : kNoLink);
    double q = 0.0;
    size_t bi = 0;
    const size_t first = size_t(passes - 1) * U1;
    for (size_t u = 0; u < U1; ++u) {
      const size_t t = first + u;
      const double w0 = t == 0 ? 0.0 : G[t - 1], w1 = G[t];
      while (bi < busy.size() && busy[bi].second <= w0) ++bi;
      double covered = 0.0;
      for (size_t j = bi; j < busy.size() && busy[j].first < w1; ++j)
        covered += std::max(0.0, std::min(busy[j].second, w1) - std::max(busy[j].first, w0));
      const double idle = std::max(0.0, (w1 - w0) - covered);
      q = std::max(0.0, q - (std::isfinite(v) ? idle * v / 1000.0 : (idle > 0.0 ? kInf : 0.0))) + release[u];
    }
    ev.exposed_return_ms = q > 0.0 ? ms_for(q, v) : 0.0;
  }
  // Mapping what comes back home, and unmapping what only the step held, is the driver's serial work after it.
  if (vmm.valid() && returns) {
    ev.exposed_return_ms += double(granules(sum_restore, dev_granule)) * (vmm.map_ms_per_granule + vmm.access_ms_per_granule) +
                            double(granules(sum_unmap_after, dev_granule)) * vmm.unmap_ms_per_granule;
  }

  ev.pull_bytes = uint64_t(sum_pull);
  ev.total_ms = finishes ? ev.move_in_ms + G_prev + ev.exposed_return_ms : kInf;
  double lb = ev.compute_ms;
  auto bound = [&](const Link* l, double bytes) {
    if (!(bytes > 0.0)) return;
    const double bps = l ? topo.uncontended_bps(l->id) : 0.0;
    lb = std::max(lb, ms_for(bytes, bps));
  };
  bound(h2d, sum_pull + sum_restore);
  bound(stg, sum_stage);
  bound(dsk, sum_disk);
  if (sum_mapped > 0.0) {
    double map_bps = inp ? topo.uncontended_bps(inp->id) : 0.0;
    if (inp && inp->gather_overhead_ms > 0.0 && inp->gather_save_per_object_ms > 0.0 && h2d)
      map_bps = std::max(map_bps, topo.uncontended_bps(h2d->id));
    lb = std::max(lb, ms_for(sum_mapped, map_bps));
  }
  ev.lower_bound_ms = finishes ? ev.move_in_ms + lb : kInf;
  ev.finishes = finishes;

  // ---- space ----
  const TreeSpaceTerms terms = tree_space_terms(tree, live, shape, d, cpu != nullptr, formula, req);
  ev.resident_bytes = terms.resident_bytes;
  ev.fixed_bytes = terms.fixed_bytes;
  ev.arena_bytes = terms.arena_bytes;
  // Under a pinned budget the ring is the one the spill was sized with (it is part of the pinned demand).
  ev.staging_ring_bytes = sum_stage > 0.0 ? (caps.pinned != UINT64_MAX ? spill_ring : terms.staging_ring_bytes) : 0;

  const MemoryNode* node = topo.node(dev);
  DeviceSpaceDemand dd;
  dd.node = dev;
  dd.resident_bytes = ev.resident_bytes;
  dd.fixed_bytes = ev.fixed_bytes;
  dd.stream_arena_bytes = ev.arena_bytes;
  dd.granule_bytes = node ? node->granule_bytes : 0;
  dd.supports_vmm = node ? node->supports_vmm : true;
  if (!dd.supports_vmm) {
    uint64_t ow = 0;
    for (size_t i = 0; i < tree.leaves.size(); ++i)
      if (resident_leaf(i)) ow += round_up(tree.leaves[i].weight_bytes, dd.granule_bytes);
    for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
      const MoeGroup& g = tree.groups[gi];
      for (int j = 0; j < k_of(gi); ++j) ow += round_up(tree.experts[size_t(g.first + j)].bytes, dd.granule_bytes);
    }
    dd.objectwise_resident_bytes = ow;
  }
  HostSpaceDemand hd;
  hd.pinned_weight_bytes = pinned_w - spill;
  hd.pinned_kv_bytes = real.pinned_kv_bytes;
  hd.staging_ring_bytes = ev.staging_ring_bytes;
  hd.transient_pin_bytes = real.pinned_lease_bytes;
  hd.private_pageable_bytes = live.private_pageable_bytes + real.pageable_kv_bytes + spill;
  hd.clean_backed_bytes = live.clean_backed_bytes + real.clean_standby_bytes;
  ev.device_demand = dd;
  ev.host_demand = hd;

  std::vector<HostSpaceDemand> parts;
  parts.reserve(real.other_host_parts.size() + 1);
  parts.push_back(hd);
  for (const HostSpaceDemand& h : real.other_host_parts) parts.push_back(h);
  ev.space = check_four_tier_space(caps, {dd}, parts);
  ev.feasible = finishes && ev.space.fits;
  return ev;
}

}  // namespace flyx::plan::formula
