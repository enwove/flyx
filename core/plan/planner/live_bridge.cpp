// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/live_bridge.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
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
using interfaces::StepKind;

CopySet bit(NodeId n) { return n < 32 ? CopySet(1u) << n : 0u; }

uint64_t mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h;
}

// A linear cost through (1, at_1) and (rows, at_rows), never negative.
formula::LinearCost line(double at_1, double at_rows, int rows) {
  formula::LinearCost c;
  if (rows > 1) c.per_row = std::max(0.0, (at_rows - at_1) / double(rows - 1));
  else c.per_row = std::max(0.0, at_1);
  c.fixed = std::max(0.0, at_1 - c.per_row);
  return c;
}

double moe_flops(const StepWorkEstimate& w, int rows) {
  if (w.moe_top_k <= 0 || !(w.moe_flops_per_route > 0.0)) return 0.0;
  return double(rows) * double(w.moe_top_k) * w.moe_flops_per_route;
}

}  // namespace

ManifestTreeIndex index_manifest(const ResourceManifest& m, const std::vector<uint8_t>& candidate,
                                 const StepWorkAtRowsFn& work, int work_rows,
                                 const std::function<int(int)>& top_k_of_layer) {
  ManifestTreeIndex out;
  out.work_rows = work ? std::max(work_rows, 1) : 0;
  out.tree_obj.assign(m.objects.size(), -1);
  auto placed = [&](const ResourceObject& o) {
    return size_t(o.id) < candidate.size() && candidate[size_t(o.id)] && o.bytes > 0 &&
           is_weight_object_kind(o.kind);
  };
  auto expert = [](const ResourceObject& o) {
    return o.kind == ObjectKind::expert_group && o.owner.kind == OwnerKind::layer;
  };

  // A layer's expert objects, in id order (every one of them, whichever steps read them).
  std::map<int, std::vector<int>> layer_experts;
  for (const ResourceObject& o : m.objects)
    if (placed(o) && expert(o)) layer_experts[o.owner.index].push_back(o.id);

  // Each step's work at 1 and work_rows rows (both are read once: a step a loop visits again reads its own).
  const int R = out.work_rows;
  std::vector<StepWorkEstimate> w1(m.steps.size()), wr(m.steps.size());
  if (work) {
    for (size_t s = 0; s < m.steps.size(); ++s) {
      w1[s] = work(s, 1);
      wr[s] = R > 1 ? work(s, R) : w1[s];
    }
  }

  TreeIndex::Builder b;
  int next_obj = 0;
  std::unordered_map<int, int> leaf_node;   // manifest id -> its leaf's node
  std::map<int, int> group_node;            // layer -> its group's node
  std::vector<int> visits;
  visits.reserve(m.steps.size() * 3);
  for (size_t s = 0; s < m.steps.size(); ++s) {
    const interfaces::ResourceStep& st = m.steps[s];
    // The step's own work: a weightless leaf.
    if (work) {
      const StepWorkEstimate& a = w1[s];
      const StepWorkEstimate& z = wr[s];
      LeafSpec c;
      c.op = st.kind == StepKind::embed || st.kind == StepKind::head ? formula::OpKind::kEmbedHead
                                                                       : formula::OpKind::kDense;
      c.physical_id = st.physical_layer;
      const double f1 = std::max(0.0, a.compute_flops - moe_flops(a, 1));
      const double fr = std::max(0.0, z.compute_flops - moe_flops(z, std::max(R, 1)));
      c.flops = line(f1, fr, R);
      // Activations and K/V reads per row (the K/V's space is the walk's: never counted here).
      const double act1 = std::max(0.0, a.act_bytes + a.kv_read_bytes);
      const double actr = std::max(0.0, z.act_bytes + z.kv_read_bytes);
      c.act_bytes_per_row = R > 1 ? std::max(actr / double(R), act1 > actr ? 0.0 : (actr - act1) / double(R - 1))
                                  : act1;
      if (st.rows > 0) {
        const double ws = double(st.workspace_bytes());
        c.scratch.per_row = ws / double(st.rows);
      }
      visits.push_back(b.leaf(c));
    }
    // The candidate non-expert weights it reads, each its own leaf (a later step reading one again visits it again).
    std::vector<int> seen;
    int layer_of_experts = -1;
    for (const interfaces::StepUse& u : st.uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (!placed(o)) continue;
      if (expert(o)) {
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
        out.manifest_id.push_back(o.id);
        out.tree_obj[size_t(o.id)] = next_obj++;
        it = leaf_node.emplace(o.id, node).first;
      }
      visits.push_back(it->second);
    }
    if (layer_of_experts >= 0) {
      auto it = group_node.find(layer_of_experts);
      if (it == group_node.end()) {
        const std::vector<int>& ids = layer_experts[layer_of_experts];
        MoeSpec g;
        g.physical_id = layer_of_experts;
        int top_k = work ? std::max(wr[s].moe_top_k, w1[s].moe_top_k) : 0;
        if (top_k <= 0 && top_k_of_layer) top_k = top_k_of_layer(layer_of_experts);
        g.top_k = std::max(top_k, 1);
        if (work) g.flops_per_pair = std::max(wr[s].moe_flops_per_route, w1[s].moe_flops_per_route);
        g.expert_bytes.reserve(ids.size());
        for (int id : ids) {
          g.expert_bytes.push_back(m.objects[size_t(id)].bytes);
          out.manifest_id.push_back(id);
          out.tree_obj[size_t(id)] = next_obj++;
        }
        const int node = b.moe(g);
        out.group_layer.push_back(layer_of_experts);
        out.group_top_k.push_back(g.top_k);
        it = group_node.emplace(layer_of_experts, node).first;
      }
      visits.push_back(it->second);
    }
  }
  out.index = b.finish(b.sequence(visits));
  return out;
}

HardwareProbe hardware_probe_of(const HardwareSpeeds& sp, uint64_t device_room_bytes, uint64_t granule_bytes) {
  formula::SingleGpuParams p;
  p.device_bytes = device_room_bytes;
  p.device_granule_bytes = granule_bytes;
  p.device_vmm = granule_bytes > 0;
  const double mapped = sp.host_read_bytes_per_ms > 0.0 ? sp.host_read_bytes_per_ms : sp.pcie_mapped_bytes_per_ms;
  p.h2d_bps = std::max(sp.pcie_h2d_bytes_per_ms, 0.0) * 1e3;
  p.d2h_bps = std::max(sp.pcie_d2h_bytes_per_ms > 0.0 ? sp.pcie_d2h_bytes_per_ms : sp.pcie_h2d_bytes_per_ms, 0.0) * 1e3;
  p.stage_bps = std::max(sp.stage_bytes_per_ms > 0.0 ? sp.stage_bytes_per_ms : sp.decode_copy_bytes_per_ms, 0.0) * 1e3;
  p.mapped_read_bps = std::max(mapped, 0.0) * 1e3;
  HardwareProbe hw;
  hw.topo = formula::make_single_gpu_topology(p);
  formula::ComputeDevice gpu;
  gpu.name = "gpu0";
  gpu.home_node = formula::SingleGpuIds::kDevice;
  gpu.local_nodes = bit(formula::SingleGpuIds::kDevice);
  gpu.mem_bw_bps = std::max(sp.gpu_hbm_bytes_per_ms, 0.0) * 1e3;
  // The GEMM curve at the rows grid of the anchors (piecewise log-linear in HardwareSpeeds; linear here between knots
  // a factor of two apart), the same for every dtype bucket (the speeds keep one curve).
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
  return hw;
}

LiveAnswer plan_live_step(const LiveStep& step) {
  LiveAnswer ans;
  if (!step.tree || !step.speeds) {
    ans.error = "plan_live_step: no tree or speeds";
    return ans;
  }
  // The planner reads the index ordered by today's heat and copy sets.
  ManifestTreeIndex& t = *step.tree;
  const int n = t.index.object_count();
  using I = formula::SingleGpuIds;
  RealProbe real;
  real.copy_sets.assign(size_t(n), 0);
  std::vector<double> heat(size_t(n), 0.0);
  for (int o = 0; o < n; ++o) {
    const size_t id = size_t(t.manifest_id[size_t(o)]);
    CopySet c = id < step.host_pageable.size() && step.host_pageable[id] ? bit(I::kHostPageable) : bit(I::kHostPinned);
    if (id < step.on_device.size() && step.on_device[id]) c |= bit(I::kDevice);
    real.copy_sets[size_t(o)] = c;
    heat[size_t(o)] = id < step.expert_share.size() ? std::max(step.expert_share[id], 0.0) : 0.0;
  }
  t.index.reorder(&heat, &real.copy_sets, I::kDevice);

  const uint64_t gran = step.granule_bytes;
  // The node holds the room plus one granule: the search keeps one granule of the device back for packing.
  const HardwareProbe hw = hardware_probe_of(*step.speeds, step.device_room_bytes + gran, gran);
  Formula f = step.formula;
  f.allow_host_compute = false;  // no CPU device here (Gate 4), whatever the caller's constants say
  ans.plan = plan::plan(t.index, hw, real, f, step.shape);
  if (!ans.plan.feasible) {
    ans.error = ans.plan.refusal.empty() ? "the planner found no feasible plan" : ans.plan.refusal;
    return ans;
  }

  // Value per byte: the expected reads of the object over the step's passes (a leaf: every visit; an expert: its
  // touch chance over a pass's rows, every visit of its group).
  const formula::IndexedTree& tree = t.index.tree();
  const double rows = double(std::max(ans.plan.pass_rows, std::max(step.shape.rows, 1)));
  std::vector<double> value(size_t(n), 0.0);
  for (size_t i = 0; i < tree.leaves.size(); ++i) {
    const formula::TreeLeaf& l = tree.leaves[i];
    if (l.obj < 0 || l.weight_bytes == 0) continue;
    value[size_t(l.obj)] = double(tree.leaf_visits[i]);
  }
  for (size_t g = 0; g < tree.groups.size(); ++g) {
    const formula::MoeGroup& grp = tree.groups[g];
    for (int j = 0; j < grp.count; ++j) {
      const formula::ExpertEntry& e = tree.experts[size_t(grp.first + j)];
      const double p = std::clamp(e.p_row, 0.0, 1.0);
      const double touch = p >= 1.0 ? 1.0 : -std::expm1(rows * std::log1p(-p));
      value[size_t(e.obj)] = touch * double(tree.group_visits[g]);
    }
  }
  const CopySet dev = bit(I::kDevice);
  for (int o = 0; o < n; ++o) {
    const bool resident = size_t(o) < ans.plan.pass_copy_sets.size() && (ans.plan.pass_copy_sets[size_t(o)] & dev);
    (resident ? ans.resident : ans.rest).push_back(o);
  }
  auto by_value = [&](int a, int b) {
    if (value[size_t(a)] != value[size_t(b)]) return value[size_t(a)] > value[size_t(b)];
    const bool da = (real.copy_sets[size_t(a)] & dev) != 0, db = (real.copy_sets[size_t(b)] & dev) != 0;
    if (da != db) return da;
    return t.manifest_id[size_t(a)] < t.manifest_id[size_t(b)];
  };
  std::sort(ans.resident.begin(), ans.resident.end(), by_value);
  std::sort(ans.rest.begin(), ans.rest.end(), by_value);
  for (int o : ans.resident) ans.resident_value.push_back(value[size_t(o)]);
  for (int o : ans.rest) ans.rest_value.push_back(value[size_t(o)]);
  for (int& o : ans.resident) o = t.manifest_id[size_t(o)];
  for (int& o : ans.rest) o = t.manifest_id[size_t(o)];
  ans.ok = true;
  return ans;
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
    h = mix(h, uint64_t(st.rows));
    for (const interfaces::StepUse& u : st.uses) h = mix(h, uint64_t(uint32_t(u.object)));
  }
  return h;
}

ManifestTreeIndex& ManifestTreeCache::get(const std::shared_ptr<const ResourceManifest>& m,
                                          const std::vector<uint8_t>& candidate, const StepWorkAtRowsFn& work,
                                          int work_rows, const std::function<int(int)>& top_k_of_layer) {
  if (m != last_) {
    last_ = m;
    last_fingerprint_ = manifest_fingerprint(*m);
  }
  uint64_t h = last_fingerprint_;
  for (size_t i = 0; i < candidate.size(); ++i)
    if (candidate[i]) h = mix(h, i);
  const int rows = work ? std::max(work_rows, 1) : 0;
  h = mix(h, uint64_t(rows));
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
  e.index = std::make_unique<ManifestTreeIndex>(index_manifest(*m, candidate, work, work_rows, top_k_of_layer));
  entries_.push_back(std::move(e));
  return *entries_.back().index;
}

}  // namespace flyx::plan
