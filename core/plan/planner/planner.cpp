// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/planner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/formula/bandwidth.h"
#include "core/plan/formula/tree_formula.h"
#include "core/plan/pool_layout.h"

namespace flyx::plan {

namespace {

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

struct Candidate {
  TreeShape shape;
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
  LiveTables live;
  uint64_t c_vram = 0, granule = 0;
  double v_pinned = 0.0, v_staged = 0.0;  // the stream rates a cold group gets (h2d alone, staged through the ring)
  bool any_staged = false;
  int candidates = 0, evaluated = 0;
  bool early_stopped = false;
  std::optional<formula::FourTierResult> refused_space;  // the first refused candidate's space, for the refusal

  DeviceSearch(const TreeIndex& i, const HardwareProbe& h, const RealProbe& r, const Formula& fo, int dev, int c)
      : idx(i), tree(i.tree()), hw(h), real(r), f(fo), device(dev), cpu(c) {
    node = hw.devices[size_t(device)].home_node;
    live = formula::build_live_tables(tree, hw.topo, real.copy_sets, node, real.offers);
    c_vram = live_caps(hw.topo, real, node).vram_of(node);
    const formula::MemoryNode* n = hw.topo.node(node);
    granule = n ? n->granule_bytes : 0;
    const formula::Link* h2d = hw.topo.find_link(live.host.pinned, node);
    const formula::Link* stg = hw.topo.find_link(live.host.pageable, live.host.pinned);
    for (const GroupLive& g : live.groups)
      any_staged = any_staged || (!g.unpinned_suffix.empty() && g.unpinned_suffix[0] > 0);
    for (uint8_t s : live.leaf_source) any_staged = any_staged || s == 2 || s == 3;
    std::vector<formula::ActiveTransfer> act;
    if (h2d) act.push_back({h2d->id, 0.0});
    if (stg && any_staged) act.push_back({stg->id, 0.0});
    for (const auto& t : real.background_transfers) act.push_back(t);
    const std::vector<double> rate = formula::allocate_bandwidth(hw.topo, act);
    v_pinned = h2d ? rate[0] : 0.0;
    v_staged = stg && any_staged ? std::min(v_pinned, rate[h2d ? 1 : 0]) : v_pinned;
  }

  // ---- residency: the resident prefix of every group by marginal value per byte ----

  // The first k experts whose touch chance over `rows` rows, times `uses` visits, is at least `theta` (their order is
  // hottest per byte first), capped where an expert off the device is not worth moving in over `horizon` steps.
  int k_at(size_t gi, double theta, double uses, double rows, double horizon) const {
    const MoeGroup& g = tree.groups[gi];
    if (g.count == 0 || !(uses > 0.0)) return 0;
    auto first = tree.experts.begin() + g.first, last = first + g.count;
    auto count_at_least = [&](double x, bool strict) {
      if (x > 1.0) return 0;
      const double p_star = x >= 1.0 ? 1.0 : -std::expm1(std::log1p(-x) / std::max(rows, 1.0));
      return int(std::partition_point(first, last, [&](const ExpertEntry& e) {
                   return strict ? e.p_row > p_star : e.p_row >= p_star;
                 }) - first);
    };
    const int k_theta = theta > 0.0 ? count_at_least(theta / uses, false) : g.count;
    const int k_worth = count_at_least(1.0 / (horizon * uses), true);
    const int k_cap = live.groups[gi].next_off_dev[size_t(k_worth)];
    return std::min(k_theta, k_cap);
  }

  ResidencyDecision fill(const TreeShape& shape, const RequestShape& req, double horizon, int64_t budget,
                         const std::vector<uint8_t>* host) const {
    ResidencyDecision d;
    d.device = device;
    d.cpu = cpu;
    d.leaf_place.assign(tree.leaves.size(), uint8_t(LeafPlace::kStreamed));
    d.group_k.assign(tree.groups.size(), 0);
    d.group_host = host ? *host : std::vector<uint8_t>(tree.groups.size(), 0);
    if (budget <= 0) return d;
    const int R = std::max(req.rows, 1);
    const int p = std::clamp(shape.pass_rows, 1, R);
    const double passes = double((R + p - 1) / p);
    auto leaf_uses = [&](size_t i) { return double(tree.leaf_visits[i]) * passes; };
    auto group_uses = [&](size_t g) { return double(tree.group_visits[g]) * passes; };
    auto leaf_ok = [&](size_t i, double theta) {
      const formula::TreeLeaf& l = tree.leaves[i];
      if (l.weight_bytes == 0 || l.obj < 0) return false;
      const bool on_dev = live.leaf_source[i] == 0;
      const double u = leaf_uses(i);
      return (on_dev || u * horizon > 1.0 + 1e-9) && u >= theta;
    };
    auto total = [&](double theta, std::vector<int>* ks) {
      uint64_t b = 0;
      for (size_t i = 0; i < tree.leaves.size(); ++i)
        if (leaf_ok(i, theta)) b += tree.leaves[i].weight_bytes;
      for (size_t g = 0; g < tree.groups.size(); ++g) {
        const int k = k_at(g, theta, group_uses(g), double(p), horizon);
        if (ks) (*ks)[g] = k;
        b += tree.groups[g].prefix_bytes[size_t(k)];
      }
      return b;
    };
    double theta_max = 0.0;
    for (size_t i = 0; i < tree.leaves.size(); ++i) theta_max = std::max(theta_max, leaf_uses(i));
    for (size_t g = 0; g < tree.groups.size(); ++g) theta_max = std::max(theta_max, group_uses(g));
    const uint64_t cap = uint64_t(budget);
    double hi = theta_max * 1.000001 + 1e-12, lo = 0.0;
    if (total(0.0, nullptr) <= cap) {
      hi = 0.0;
    } else {
      // total() falls as theta rises; find the least theta whose set fits.
      double a = 1e-12, b = hi;
      for (int it = 0; it < 64 && b / a > 1.0 + 1e-9; ++it) {
        const double m = std::sqrt(a * b);
        (total(m, nullptr) <= cap ? b : a) = m;
      }
      hi = b, lo = a;
    }
    std::vector<int> k_hi(tree.groups.size()), k_lo(tree.groups.size());
    uint64_t used = total(hi, &k_hi);
    if (hi > 0.0) total(lo, &k_lo);
    for (size_t i = 0; i < tree.leaves.size(); ++i)
      if (leaf_ok(i, hi)) d.leaf_place[i] = uint8_t(LeafPlace::kResident);
    d.group_k = k_hi;
    if (hi > 0.0) {
      // The items between the two thresholds tie: spread what is left evenly over their groups (a share phi of each
      // group's tied run), the ones already on the device first, then the rest; leaves on the device, then the rest.
      for (int on_dev_only = 1; on_dev_only >= 0; --on_dev_only) {
        for (size_t i = 0; i < tree.leaves.size(); ++i) {
          if (d.leaf_place[i] == uint8_t(LeafPlace::kResident) || !leaf_ok(i, lo)) continue;
          if (on_dev_only && live.leaf_source[i] != 0) continue;
          const uint64_t b = tree.leaves[i].weight_bytes;
          if (used + b <= cap) used += b, d.leaf_place[i] = uint8_t(LeafPlace::kResident);
        }
        std::vector<int> base = d.group_k, top(tree.groups.size());
        for (size_t g = 0; g < tree.groups.size(); ++g) {
          top[g] = std::max(base[g], k_lo[g]);
          if (on_dev_only) top[g] = std::min(top[g], std::max(base[g], live.groups[g].next_off_dev[size_t(base[g])]));
        }
        auto at = [&](double phi, std::vector<int>& ks) {
          uint64_t b = used;
          for (size_t g = 0; g < tree.groups.size(); ++g) {
            ks[g] = base[g] + int(std::floor(phi * double(top[g] - base[g])));
            b += tree.groups[g].prefix_bytes[size_t(ks[g])] - tree.groups[g].prefix_bytes[size_t(base[g])];
          }
          return b;
        };
        std::vector<int> ks(tree.groups.size());
        double a = 0.0, b = 1.0;
        if (at(1.0, ks) <= cap) {
          a = 1.0;
        } else {
          for (int it = 0; it < 40; ++it) {
            const double m = 0.5 * (a + b);
            (at(m, ks) <= cap ? a : b) = m;
          }
        }
        used = at(a, ks);
        d.group_k = ks;
      }
    }
    return d;
  }

  // Cold groups on the CPU where its roofline beats streaming them.
  std::vector<uint8_t> host_choice(const ResidencyDecision& d, const TreeShape& shape, const RequestShape& req) const {
    std::vector<uint8_t> host(tree.groups.size(), 0);
    if (cpu < 0 || !f.allow_host_compute) return host;
    const formula::ComputeDevice& c = hw.devices[size_t(cpu)];
    const int R = std::max(req.rows, 1);
    const double p = double(std::clamp(shape.pass_rows, 1, R));
    for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
      const MoeGroup& g = tree.groups[gi];
      const int k = d.group_k[gi];
      const double cold = g.touched_suffix_bytes(k, p);
      const double suffix = double(g.suffix_bytes(k));
      if (!(cold > 0.0) || !(suffix > 0.0)) continue;
      const double staged = cold * double(live.groups[gi].unpinned_suffix[size_t(k)]) / suffix;
      const double stream_ms = (v_pinned > 0.0 ? (cold - staged) / v_pinned * 1000.0 : kInf) +
                               (staged > 0.0 ? (v_staged > 0.0 ? staged / v_staged * 1000.0 : kInf) : 0.0);
      formula::LeafWork w;
      w.op = formula::OpKind::kMoe;
      w.dtype = g.dtype;
      w.slice_rows = p;
      w.flops = p * (g.prefix_p.back() - g.prefix_p[size_t(k)]) * g.flops_per_pair;
      w.local_bytes = cold + g.act_bytes_per_row * p;
      const double act_ms = v_pinned > 0.0 ? 2.0 * g.act_bytes_per_row * p / v_pinned * 1000.0 : 0.0;
      const double cpu_ms = formula::leaf_compute_ms(c, w) + act_ms;
      host[gi] = cpu_ms < stream_ms ? 1 : 0;
    }
    return host;
  }

  // The decision for (p, d): filled within the device's budget at the step's capacity rows.
  ResidencyDecision decide(const TreeShape& shape, const RequestShape& req, double horizon, int64_t shrink) const {
    ResidencyDecision none;
    none.device = device;
    none.cpu = cpu;
    none.leaf_place.assign(tree.leaves.size(), uint8_t(LeafPlace::kStreamed));
    none.group_k.assign(tree.groups.size(), 0);
    none.group_host.assign(tree.groups.size(), 0);
    const bool has_cpu = cpu >= 0;
    const formula::TreeSpaceTerms t0 = formula::tree_space_terms(tree, live, shape, none, has_cpu, f, req);
    const int64_t room = int64_t(c_vram) - int64_t(t0.fixed_bytes) - int64_t(granule) - shrink;
    ResidencyDecision d = fill(shape, req, horizon, room - int64_t(t0.arena_bytes), nullptr);
    const std::vector<uint8_t> host = host_choice(d, shape, req);
    d.group_host = host;
    // Fewer streamed bytes need a smaller arena: give what it frees back to residency, once.
    const formula::TreeSpaceTerms t1 = formula::tree_space_terms(tree, live, shape, d, has_cpu, f, req);
    if (t1.arena_bytes < t0.arena_bytes) {
      ResidencyDecision d2 = fill(shape, req, horizon, room - int64_t(t1.arena_bytes), &host);
      const formula::TreeSpaceTerms t2 = formula::tree_space_terms(tree, live, shape, d2, has_cpu, f, req);
      if (int64_t(t2.resident_bytes + t2.arena_bytes) <= room) d = std::move(d2);
    }
    return d;
  }

  double score_of(const TreeEval& ev, double horizon) const {
    if (!ev.feasible) return kInf;
    return (ev.total_ms - ev.move_in_ms) + (ev.move_in_ms + f.graph_recapture_ms) / horizon;
  }

  std::vector<TreeShape> shapes(const RequestShape& req) const {
    std::vector<TreeShape> out;
    const int R = std::max(req.rows, 1);
    std::vector<int> ps{R};
    for (int p = R;;) {
      const int np = (p + 1) / 2;
      if (np < std::max(f.min_pass_rows, 1) || np == p) break;
      ps.push_back(p = np);
    }
    const int depth_max = std::max(f.max_prefetch_depth, 1);
    for (int p : ps) {
      std::vector<int> ss;
      const int s0 = std::max(1, std::min(p, req.max_slice_rows));
      for (int s = s0; s >= 1 && ss.size() < 3; s /= 2) {
        if (!ss.empty() && s < std::max(f.min_slice_rows, 1)) break;
        ss.push_back(s);
        if (s == 1) break;
      }
      for (int s : ss)
        for (int dpt = 1; dpt <= depth_max; ++dpt)
          for (int a = 0; a <= (any_staged ? 1 : 0); ++a) out.push_back({p, s, dpt, a});
    }
    return out;
  }

  // The best candidate for `req` (return_target: the steady layout it returns to, or nullptr).
  std::optional<Candidate> search(const RequestShape& req, const ResidencyDecision* return_target) {
    const double horizon = std::max(1.0, double(req.graph_reuse_hint));
    std::optional<Candidate> best;
    const std::vector<TreeShape> list = shapes(req);
    candidates += int(list.size());
    // A decision depends on (p, d) (s only moves scratch, sized here at the pass's widest slice).
    struct Cached {
      int p, d;
      ResidencyDecision dec;
    };
    std::vector<Cached> cache;
    for (size_t ci = 0; ci < list.size(); ++ci) {
      const TreeShape& sh = list[ci];
      const ResidencyDecision* dec = nullptr;
      for (const Cached& c : cache)
        if (c.p == sh.pass_rows && c.d == sh.prefetch_depth) dec = &c.dec;
      if (!dec) {
        TreeShape widest = sh;
        widest.slice_rows = std::max(1, std::min(sh.pass_rows, req.max_slice_rows));
        cache.push_back({sh.pass_rows, sh.prefetch_depth, decide(widest, req, horizon, 0)});
        dec = &cache.back().dec;
      }
      Candidate c;
      c.shape = sh;
      c.dec = *dec;
      c.ev = formula::evaluate_tree(tree, live, sh, c.dec, hw, real, f, req, return_target, nullptr);
      c.score = score_of(c.ev, horizon);
      ++evaluated;
      if (!c.ev.space.fits && !refused_space) refused_space = c.ev.space;
      if (c.score < (best ? best->score : kInf)) best = std::move(c);
      if (best && best->ev.total_ms - best->ev.lower_bound_ms <= f.next_eval_plan_ms) {
        early_stopped = ci + 1 < list.size();
        break;
      }
    }
    return best;
  }
};

// Exact pool packing of a decision's resident weights (core/plan/pool_layout.h) at the device's granule: the peak it
// maps and whether it fits C_VRAM.
struct Packing {
  bool ok = false;
  uint64_t peak = 0, deficit = 0;
};

Packing verify_packing(const TreeIndex& idx, const ResidencyDecision& d, const TreeEval& ev, uint64_t c_vram,
                       const formula::MemoryNode* node) {
  const IndexedTree& tree = idx.tree();
  interfaces::ResourceManifest m;
  auto add = [&](int obj) {
    const TreeObjectInfo& info = idx.objects()[size_t(obj)];
    interfaces::ResourceObject o;
    o.kind = info.kind;
    o.owner = info.physical_id >= 0 ? interfaces::ObjectOwner{interfaces::OwnerKind::layer, info.physical_id}
                                    : interfaces::ObjectOwner{interfaces::OwnerKind::model, 0};
    o.part = info.kind == interfaces::ObjectKind::expert_group ? std::max(info.expert, 0) : obj;
    o.bytes = info.bytes;
    if (info.kind == interfaces::ObjectKind::expert_group) {
      o.expert_first = uint32_t(std::max(info.expert, 0));
      o.expert_count = 1;
      o.prior_heat = info.heat;
    }
    m.add_object(o);
  };
  for (size_t i = 0; i < tree.leaves.size(); ++i)
    if (d.leaf_place[i] == uint8_t(LeafPlace::kResident) && tree.leaves[i].obj >= 0) add(tree.leaves[i].obj);
  for (size_t g = 0; g < tree.groups.size(); ++g)
    for (int j = 0; j < d.group_k[g]; ++j) add(tree.experts[size_t(tree.groups[g].first + j)].obj);
  PoolLayoutRequest req;
  req.objects.resize(m.objects.size());
  for (size_t i = 0; i < m.objects.size(); ++i) req.objects[i] = int(i);
  const PoolLayout layout = build_pool_layout(m, req);
  Packing r;
  if (!layout.valid || !validate_pool_layout(m, layout).empty()) return r;
  const uint64_t g = node ? node->granule_bytes : 0;
  if (!node || node->supports_vmm) {
    r.peak = round_up(layout.end_bytes + ev.arena_bytes, g) + ev.fixed_bytes;
  } else {
    uint64_t sum = 0;
    for (const PoolSlotLayout& s : layout.slots) sum += round_up(s.bytes, g);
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
                   const RequestShape& req) const {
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
    if (hw.devices[i].is_cpu && cpu < 0) cpu = int(i);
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
    auto s = std::make_unique<DeviceSearch>(idx, hw, real, f, int(gi), cpu);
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
    TreeShape widest = win.shape;
    widest.slice_rows = std::max(1, std::min(win.shape.pass_rows, req.max_slice_rows));
    Candidate c;
    c.shape = win.shape;
    c.dec = s.decide(widest, req, horizon, int64_t(pk.deficit + s.granule));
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
  const TreeEval ev =
      formula::evaluate_tree(idx.tree(), s.live, win.shape, win.dec, hw, real, f, req, target_dec, &trace);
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
  out.group_host_compute = win.dec.group_host;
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
  build_schedule(out, trace, ev, win.shape, idx.tree(), s.live, s.node, h2d ? hw.topo.uncontended_bps(h2d->id) : 0.0);
  out.total_ms = ev.total_ms;
  out.move_in_ms = ev.move_in_ms;
  out.compute_ms = ev.compute_ms;
  out.exposed_stall_ms = ev.exposed_stall_ms;
  out.exposed_return_ms = ev.exposed_return_ms;
  out.lower_bound_ms = ev.lower_bound_ms;
  out.score_ms = s.score_of(ev, horizon);
  out.space = ev.space;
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
