// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/live_bridge.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <numeric>
#include <unordered_map>

#include "core/plan/manifest_objects.h"

namespace flyx::plan {

namespace {

using formula::CopySet;
using formula::NodeId;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

CopySet bit(NodeId n) { return n < 32 ? CopySet(1u) << n : 0u; }

uint64_t mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h;
}

bool routed_expert(const ResourceObject& o) {
  return o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer;
}

}  // namespace

ManifestTreeIndex index_manifest(const ResourceManifest& m, const std::vector<uint8_t>& movable,
                                 const LayerMoeFn& moe_of_layer, bool with_work) {
  ManifestTreeIndex out;
  out.tree_obj.assign(m.objects.size(), -1);
  out.gemm_leaf.assign(m.steps.size(), -1);
  out.attn_leaf.assign(m.steps.size(), -1);
  auto placed = [&](const ResourceObject& o) {
    return size_t(o.id) < movable.size() && movable[size_t(o.id)] && o.bytes > 0 && is_weight_object_kind(o.kind);
  };

  // A layer's expert objects, in id order (every one of them, whichever steps read them).
  std::map<int, std::vector<int>> layer_experts;
  for (const ResourceObject& o : m.objects)
    if (placed(o) && routed_expert(o)) layer_experts[o.owner.index].push_back(o.id);

  TreeIndex::Builder b;
  int next_obj = 0;
  std::unordered_map<int, int> leaf_node;  // manifest id -> its leaf's node
  std::map<int, int> group_node;           // layer -> its group's node
  std::vector<int> visits;
  visits.reserve(m.steps.size() * 3);
  std::vector<int> seen;
  int leaves = 0;  // tree leaves made so far (a leaf's index)
  for (size_t si = 0; si < m.steps.size(); ++si) {
    const interfaces::ResourceStep& st = m.steps[si];
    if (with_work) {
      LeafSpec w;
      w.physical_id = st.physical_layer;
      out.gemm_leaf[si] = leaves++;
      visits.push_back(b.leaf(w));
      w.op = formula::OpKind::kAttn;
      out.attn_leaf[si] = leaves++;
      visits.push_back(b.leaf(w));
    }
    // The movable non-expert weights it reads, each its own leaf (a later step reading one again visits it again).
    seen.clear();
    int layer_of_experts = -1;
    for (const interfaces::StepUse& u : st.uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (!placed(o)) continue;
      if (routed_expert(o)) {
        layer_of_experts = o.owner.index;
        continue;
      }
      if (std::find(seen.begin(), seen.end(), o.id) != seen.end()) continue;
      seen.push_back(o.id);
      auto it = leaf_node.find(o.id);
      if (it == leaf_node.end()) {
        LeafSpec l;
        l.weight_bytes = o.bytes;
        l.op = o.kind == ObjectKind::embed_weights || o.kind == ObjectKind::head_weights ? formula::OpKind::kEmbedHead
                                                                                          : formula::OpKind::kDense;
        l.physical_id = o.owner.kind == OwnerKind::layer ? o.owner.index : -1;
        l.kind = o.kind;
        const int node = b.leaf(l);
        ++leaves;
        out.manifest_id.push_back(o.id);
        out.tree_obj[size_t(o.id)] = next_obj++;
        it = leaf_node.emplace(o.id, node).first;
      }
      visits.push_back(it->second);
    }
    if (layer_of_experts < 0) continue;
    auto it = group_node.find(layer_of_experts);
    if (it == group_node.end()) {
      const std::vector<int>& ids = layer_experts[layer_of_experts];
      MoeSpec g;
      g.physical_id = layer_of_experts;
      const LayerMoe lm = moe_of_layer ? moe_of_layer(layer_of_experts) : LayerMoe{};
      g.top_k = std::max(lm.top_k, 1);
      g.flops_per_pair = std::max(lm.flops_per_route, 0.0);
      g.expert_bytes.reserve(ids.size());
      g.expert_count.reserve(ids.size());
      for (int id : ids) {
        const ResourceObject& o = m.objects[size_t(id)];
        g.expert_bytes.push_back(o.bytes);
        g.expert_count.push_back(std::max<int>(int(o.expert_count), 1));
        g.heat.push_back(std::max(o.prior_heat, 0.0));
        out.manifest_id.push_back(id);
        out.tree_obj[size_t(id)] = next_obj++;
      }
      it = group_node.emplace(layer_of_experts, b.moe(g)).first;
    }
    visits.push_back(it->second);
  }
  // Movable weights no step reads: leaves of no visit (worth nothing held, still indexed so every id maps).
  for (const ResourceObject& o : m.objects) {
    if (!placed(o) || out.tree_obj[size_t(o.id)] >= 0) continue;
    if (routed_expert(o) && group_node.count(o.owner.index)) continue;
    LeafSpec l;
    l.weight_bytes = o.bytes;
    l.kind = o.kind;
    l.read_multiplier = 0.0;
    l.physical_id = o.owner.kind == OwnerKind::layer ? o.owner.index : -1;
    b.leaf(l);
    ++leaves;
    out.manifest_id.push_back(o.id);
    out.tree_obj[size_t(o.id)] = next_obj++;
  }
  out.index = b.finish(b.sequence(visits));
  return out;
}

void set_step_work(ManifestTreeIndex& t, size_t step, const StepWorkLine& w) {
  if (step >= t.gemm_leaf.size() || t.gemm_leaf[step] < 0) return;
  LeafSpec g;
  g.physical_id = w.physical_layer;
  g.flops = w.gemm_flops;
  g.act_bytes_per_row = w.act_bytes_per_row;
  g.scratch = w.scratch;
  g.port_bytes_per_row = w.port_bytes_per_row;
  t.index.set_leaf_work(t.gemm_leaf[step], g);
  LeafSpec a;
  a.op = formula::OpKind::kAttn;
  a.physical_id = w.physical_layer;
  a.flops.per_row_ctx = w.attn_flops_per_row_ctx;
  a.kv_bytes_per_tok = w.kv_bytes_per_tok;
  t.index.set_leaf_work(t.attn_leaf[step], a);
}

uint64_t manifest_fingerprint(const ResourceManifest& m) {
  uint64_t h = mix(0x2545f4914f6cdd1dull, m.objects.size());
  for (const ResourceObject& o : m.objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    h = mix(h, uint64_t(o.id));
    h = mix(h, uint64_t(o.kind) | uint64_t(uint8_t(o.owner.kind)) << 8 | uint64_t(uint32_t(o.owner.index)) << 16);
    h = mix(h, o.bytes);
    h = mix(h, uint64_t(o.expert_first) << 32 | uint64_t(o.expert_count));
    h = mix(h, std::bit_cast<uint64_t>(o.prior_heat));
  }
  h = mix(h, m.steps.size());
  for (const interfaces::ResourceStep& st : m.steps) {
    h = mix(h, uint64_t(st.kind) | uint64_t(uint32_t(st.physical_layer)) << 8);
    for (const interfaces::StepUse& u : st.uses) h = mix(h, uint64_t(uint32_t(u.object)));
  }
  return h;
}

ManifestTreeIndex& ManifestTreeCache::get(const std::shared_ptr<const ResourceManifest>& m,
                                          const std::vector<uint8_t>& movable, const LayerMoeFn& moe_of_layer,
                                          bool with_work) {
  if (m != last_) {
    last_ = m;
    last_fingerprint_ = manifest_fingerprint(*m);
  }
  uint64_t h = last_fingerprint_;
  for (size_t i = 0; i < movable.size(); ++i)
    if (movable[i]) h = mix(h, i);
  h = mix(h, with_work ? 1u : 0u);
  for (Entry& e : entries_) {
    if (e.key == h) {
      ++hits_;
      return *e.index;
    }
  }
  ++builds_;
  if (entries_.size() >= kCap) entries_.erase(entries_.begin());
  Entry e;
  e.key = h;
  e.index = std::make_unique<ManifestTreeIndex>(index_manifest(*m, movable, moe_of_layer, with_work));
  entries_.push_back(std::move(e));
  return *entries_.back().index;
}

HardwareProbe hardware_probe_of(const HardwareSpeeds& sp, uint64_t device_bytes, uint64_t granule_bytes) {
  formula::SingleGpuParams p;
  p.device_bytes = device_bytes;
  p.device_granule_bytes = granule_bytes;
  p.device_vmm = granule_bytes > 0;
  // One canonical mapped-read rate shared with HardwareSpeeds::mapped_read_bytes_per_ms().
  const double mapped = sp.mapped_read_bytes_per_ms();
  const double h2d = sp.pcie_h2d_bytes_per_ms > 0.0 ? sp.pcie_h2d_bytes_per_ms : mapped;
  p.h2d_bps = std::max(h2d, 0.0) * 1e3;
  p.d2h_bps = std::max(sp.pcie_d2h_bytes_per_ms > 0.0 ? sp.pcie_d2h_bytes_per_ms : h2d, 0.0) * 1e3;
  p.stage_bps = std::max(sp.stage_bytes_per_ms > 0.0 ? sp.stage_bytes_per_ms : sp.decode_copy_bytes_per_ms, 0.0) * 1e3;
  p.mapped_read_bps = std::max(mapped, 0.0) * 1e3;
  // A mapped read and a DMA share the slot's upstream lanes: the faster of the two is the bus.
  p.pcie_h2d_bus_bps = std::max(p.h2d_bps, p.mapped_read_bps);
  // Shared host DDR ceiling from HardwareSpeeds (ddr_contention_curve + DMA/staging evidence), so concurrent host
  // DMA, staging, mapped reads and CPU compute contend on Host_DDR; never clip solo mapped or solo CPU reads.
  const double host_ddr = sp.effective_host_ddr_bytes_per_ms();
  const double cpu_bw_bps = std::max(sp.cpu_cold_bytes_per_ms, 0.0) * 1e3;
  if (host_ddr > 0.0) p.host_ddr_bps = std::max({host_ddr * 1e3, p.mapped_read_bps, cpu_bw_bps});
  p.gather_overhead_ms = std::max(sp.gather_overhead_ms, 0.0);
  p.gather_save_per_object_ms = std::max(sp.gather_save_per_cold_ms, 0.0);
  if (sp.vmm && sp.vmm->valid()) {
    p.device_vmm_cost.map_ms_per_granule = sp.vmm->map_ms_per_granule;
    p.device_vmm_cost.unmap_ms_per_granule = sp.vmm->unmap_ms_per_granule;
    p.device_vmm_cost.access_ms_per_granule = sp.vmm->access_ms_per_granule;
  }
  HardwareProbe hw;
  hw.topo = formula::make_single_gpu_topology(p);
  formula::ComputeDevice gpu;
  gpu.name = "gpu0";
  gpu.home_node = formula::SingleGpuIds::kDevice;
  gpu.local_nodes = bit(formula::SingleGpuIds::kDevice);
  gpu.mem_bw_bps = std::max(sp.gpu_hbm_bytes_per_ms, 1.0) * 1e3;
  // The GEMM curve at the rows grid of the anchors (piecewise log-linear in HardwareSpeeds; linear here between knots
  // a factor of two apart, exact at every power of two), one curve for every dtype bucket (the speeds keep one).
  formula::PiecewiseLinear curve;
  for (int r = 1; r <= (1 << 16); r *= 2) curve.knots.push_back({double(r), std::max(sp.effective_flops_per_ms(r), 1.0)});
  const double attn = sp.gpu_attn_flops_per_ms > 0.0 ? sp.gpu_attn_flops_per_ms : 0.0;
  for (int k = 0; k < formula::kOpKinds; ++k) {
    for (int q = 0; q < formula::kDtypeBuckets; ++q) {
      formula::OpThroughput& t = gpu.ops[k][q];
      t.set = true;
      t.rows_curve = curve;
      if (k == int(formula::OpKind::kAttn) && attn > 0.0) t.rows_curve.knots = {{1.0, attn}};
      t.launch_ms = std::max(sp.gpu_launch_overhead_ms, 0.0);
    }
  }
  hw.devices.push_back(std::move(gpu));
  if (sp.cpu_cold_bytes_per_ms > 0.0) {
    formula::ComputeDevice cpu;
    cpu.name = "cpu0";
    cpu.is_cpu = true;
    cpu.bit_exact_with_gpu = sp.cpu_cold_bit_exact_with_gpu;
    cpu.home_node = formula::SingleGpuIds::kHostPageable;
    cpu.local_nodes = bit(formula::SingleGpuIds::kHostPinned) | bit(formula::SingleGpuIds::kHostPageable);
    cpu.mem_bw_bps = sp.cpu_cold_bytes_per_ms * 1e3;
    const double cpu_flops =
        sp.cpu_cold_flops_per_ms > 0.0 ? sp.cpu_cold_flops_per_ms : sp.cpu_cold_bytes_per_ms * 4.0;
    const double wake_ms = sp.is_cpu_backend ? 0.0 : std::max(0.045, sp.gpu_launch_overhead_ms * 3.0);
    cpu.set_flat(cpu_flops, wake_ms);
    hw.devices.push_back(std::move(cpu));
  }
  return hw;
}

LiveAnswer plan_live_step(const LiveStep& step) {
  LiveAnswer ans;
  if (!step.tree || !step.speeds) {
    ans.error = "plan_live_step: no tree or speeds";
    return ans;
  }
  ManifestTreeIndex& t = *step.tree;
  const int n = t.index.object_count();
  using I = formula::SingleGpuIds;
  RealProbe real;
  real.copy_sets.assign(size_t(n), 0);
  ManifestTreeIndex::BridgeScratch& bs = t.bridge;
  std::vector<double>& heat = bs.heat;
  std::vector<double>& bonus = bs.bonus;
  heat.resize(size_t(n));
  bonus.resize(size_t(n));
  for (int o = 0; o < n; ++o) {
    const size_t id = size_t(t.manifest_id[size_t(o)]);
    CopySet c = id < step.host_pageable.size() && step.host_pageable[id] ? bit(I::kHostPageable) : bit(I::kHostPinned);
    if (step.free_placement || (id < step.on_device.size() && step.on_device[id])) c |= bit(I::kDevice);
    real.copy_sets[size_t(o)] = c;
    heat[size_t(o)] = id < step.expert_share.size() ? std::max(step.expert_share[id], 0.0) : 0.0;
    bonus[size_t(o)] = id < step.expert_bonus.size() ? std::max(step.expert_bonus[id], 0.0) : 0.0;
  }
  // The reads of this step: a leaf read other than once a visit has its multiplier and fraction set from its bytes.
  const formula::IndexedTree& tree = t.index.tree();
  for (size_t i = 0; i < tree.leaves.size(); ++i) {
    const formula::TreeLeaf& l = tree.leaves[i];
    if (l.obj < 0 || l.weight_bytes == 0) continue;
    const size_t id = size_t(t.manifest_id[size_t(l.obj)]);
    const double visits = double(std::max(tree.leaf_visits[i], 1));
    const double reads = id < step.step_read_bytes.size() ? step.step_read_bytes[id] : -1.0;
    if (reads < 0.0) {
      t.index.set_leaf_reads(l.obj, tree.leaf_visits[i] > 0 ? 1.0 : 0.0, 1.0);
      continue;
    }
    const double bytes = double(l.weight_bytes);
    const double fraction = std::min(1.0, reads / bytes);
    const double multiplier = fraction > 0.0 ? reads / (bytes * fraction * visits) : 0.0;
    t.index.set_leaf_reads(l.obj, multiplier, fraction);
  }
  t.index.reorder(&heat, &real.copy_sets, I::kDevice, &bonus);

  const uint64_t gran = step.granule_bytes;
  const HardwareProbe hw = hardware_probe_of(*step.speeds, step.room_bytes, gran);
  if (step.host_pinned_bytes > 0 || step.host_ram_bytes > 0) {
    constexpr uint64_t kUnchecked = UINT64_MAX / 4;
    real.host_memory.pin_limit_bytes = step.host_pinned_bytes > 0 ? step.host_pinned_bytes : kUnchecked;
    real.host_memory.avail_ram_bytes = step.host_ram_bytes > 0 ? step.host_ram_bytes : kUnchecked;
  }
  Formula f = step.formula;
  f.allow_host_compute = false;  // no CPU device here (Gate 4), whatever the caller's constants say
  f.free_placement = step.free_placement;
  f.single_copy_experts = f.single_copy_experts || step.single_copy_experts;
  PlanOptions options;
  options.schedule = false;  // the layout and its prices only
  ans.plan = plan::plan(t.index, hw, real, f, step.shape, &t.scratch, options);
  if (!ans.plan.feasible) {
    ans.error = ans.plan.refusal.empty() ? "the planner found no feasible plan" : ans.plan.refusal;
    return ans;
  }

  // The plan's density order (equal densities in its segment order); residents worth nothing held (none, unless a caller
  // pinned one) last.  A plan with the last one's order, densities and device bits has its lists.
  const CopySet dev = bit(I::kDevice);
  const std::vector<double>& density = ans.plan.object_density;
  const std::vector<CopySet>& cs = ans.plan.pass_copy_sets;
  std::vector<uint8_t>& on_dev = bs.emitted;
  on_dev.assign(size_t(n), 0);
  for (int o = 0; o < n; ++o) on_dev[size_t(o)] = size_t(o) < cs.size() && (cs[size_t(o)] & dev) != 0;
  if (bs.valid && bs.on_device == on_dev && bs.density_order == ans.plan.density_order && bs.density == density) {
    ans.resident = bs.resident, ans.resident_density = bs.resident_density;
    ans.rest = bs.rest, ans.rest_density = bs.rest_density;
    ans.ok = true;
    return ans;
  }
  auto density_of = [&](int o) { return size_t(o) < density.size() ? density[size_t(o)] : 0.0; };
  auto emit = [&](std::vector<int>& ids, std::vector<double>& d, int o) {
    ids.push_back(t.manifest_id[size_t(o)]);
    d.push_back(density_of(o));
  };
  ans.resident.reserve(size_t(n));
  ans.resident_density.reserve(size_t(n));
  // on_dev's spare bit marks an object emitted.
  constexpr uint8_t kEmitted = 2;
  for (int o : ans.plan.density_order) {
    if (o < 0 || o >= n || (on_dev[size_t(o)] & kEmitted) || !(density_of(o) > 0.0)) continue;
    on_dev[size_t(o)] |= kEmitted;
    if (on_dev[size_t(o)] & 1) emit(ans.resident, ans.resident_density, o);
    else emit(ans.rest, ans.rest_density, o);
  }
  for (int o = 0; o < n; ++o)
    if (on_dev[size_t(o)] == 1) emit(ans.resident, ans.resident_density, o);
  // Ties keep the density order: a hull segment's experts share one density, and their order there is the group's
  // (hottest first), so a caller trimming the least valuable suffix drops the coldest of them, never by manifest id.
  for (uint8_t& b : on_dev) b &= 1;
  bs.on_device.swap(on_dev);
  bs.density_order = ans.plan.density_order;
  bs.density = density;
  bs.resident = ans.resident, bs.resident_density = ans.resident_density;
  bs.rest = ans.rest, bs.rest_density = ans.rest_density;
  bs.valid = true;
  ans.ok = true;
  return ans;
}

}  // namespace flyx::plan
