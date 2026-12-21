// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Permanent small-scale exhaustive planner oracle (pure CPU, no CUDA):
// Enumerates ALL legal placements (resident, host_read pinned, streamed pinned, streamed pageable, CPU compute where
// bit-exact) and shapes for small synthetic ModuleNode trees (L = 3..4 layers, dense and MoE, 1-phase and 2-phase),
// prices every candidate through the single canonical formula::evaluate_tree objective, and compares Planner::plan
// against the brute-force global optimum across all memory-tier, link-speed, CPU/DDR contention, heterogeneous and
// infeasible scenarios.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/plan/formula/bandwidth.h"
#include "core/plan/formula/space.h"
#include "core/plan/formula/topology.h"
#include "core/plan/formula/tree_formula.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/planner/live_bridge.h"
#include "core/plan/planner/planner.h"
#include "core/plan/planner/tree_index.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::plan;
using namespace flyx::plan::formula;
using interfaces::HiddenVector;
using interfaces::KvCache;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::PortDecl;
using interfaces::WeightBlock;
using test::check;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr double kInf = std::numeric_limits<double>::infinity();

CopySet bit(NodeId n) { return n < 32 ? CopySet(1u) << n : 0u; }
uint64_t round_up(uint64_t b, uint64_t g) { return g ? (b + g - 1) / g * g : b; }

// ---- Synthetic ModuleNode tree builders (indexed via TreeIndex::from_model_tree) ----

ModuleNode make_dense_leaf(const std::string& name, ModuleKind kind, int layer, uint64_t bytes,
                           flyx_dtype dt = FLYX_DT_GGML_Q4_K, int hidden = 2048, bool with_kv = false,
                           int n_heads = 16, int n_kv = 2, int head_dim = 128) {
  ModuleNode n;
  n.name = name;
  n.kind = kind;
  n.physical_layer = layer;
  n.dims.hidden = hidden;
  n.dims.n_heads = n_heads;
  n.dims.n_kv = n_kv;
  n.dims.head_dim = head_dim;
  WeightBlock w;
  w.name = name + ".weight";
  w.kind = kind == ModuleKind::embed  ? ObjectKind::embed_weights
           : kind == ModuleKind::head ? ObjectKind::head_weights
                                      : ObjectKind::dense_weights;
  w.bytes = bytes;
  w.dtype = dt;
  n.weights.push_back(w);
  PortDecl out;
  out.name = "out";
  out.data = HiddenVector{hidden, FLYX_DT_F32};
  n.outputs.push_back(out);
  if (with_kv) {
    PortDecl kv;
    kv.name = "kv";
    kv.persistent = true;
    kv.object_kind = ObjectKind::kv_exact;
    KvCache c;
    c.n_kv = n_kv;
    c.head_dim = head_dim;
    kv.data = c;
    n.states.push_back(kv);
  }
  n.scratch_fn = [hidden](int rows, bool) {
    std::vector<interfaces::WorkspaceOp> ops;
    ops.push_back({"scratch", uint64_t(std::max(rows, 1)) * uint64_t(hidden) * 16u});
    return ops;
  };
  return n;
}

ModuleNode make_moe_node(const std::string& name, int layer, const std::vector<uint64_t>& expert_bytes,
                         const std::vector<double>& heat, int top_k, flyx_dtype dt = FLYX_DT_GGML_Q4_K,
                         int hidden = 2048) {
  ModuleNode m;
  m.name = name;
  m.kind = ModuleKind::moe;
  m.physical_layer = layer;
  m.dims.hidden = hidden;
  m.dims.top_k = top_k;
  PortDecl out;
  out.name = "out";
  out.data = HiddenVector{hidden, FLYX_DT_F32};
  m.outputs.push_back(out);
  m.scratch_fn = [hidden, top_k](int rows, bool) {
    std::vector<interfaces::WorkspaceOp> ops;
    ops.push_back({"moe_scratch", uint64_t(std::max(rows, 1)) * uint64_t(hidden) * uint64_t(top_k) * 4u});
    return ops;
  };
  for (size_t e = 0; e < expert_bytes.size(); ++e) {
    ModuleNode ex;
    ex.name = name + ".e" + std::to_string(e);
    ex.kind = ModuleKind::expert;
    ex.physical_layer = layer;
    ex.expert_index = int(e);
    WeightBlock w;
    w.name = ex.name + ".weight";
    w.kind = ObjectKind::expert_group;
    w.bytes = expert_bytes[e];
    w.dtype = dt;
    w.n_experts = int(expert_bytes.size());
    w.top_k = top_k;
    w.expert_index = int(e);
    w.prior_heat = e < heat.size() ? heat[e] : 1.0;
    ex.weights.push_back(w);
    m.children.push_back(std::move(ex));
  }
  return m;
}

TreeIndex make_dense_tree(const std::vector<uint64_t>& layer_bytes, bool with_kv = true) {
  ModuleNode root;
  root.name = "dense_model";
  root.kind = ModuleKind::model;
  for (size_t l = 0; l < layer_bytes.size(); ++l) {
    ModuleNode layer;
    layer.name = "L" + std::to_string(l);
    layer.kind = ModuleKind::layer;
    layer.physical_layer = int(l);
    layer.children.push_back(
        make_dense_leaf(layer.name + ".block", with_kv ? ModuleKind::attention : ModuleKind::mlp, int(l),
                        layer_bytes[l], FLYX_DT_GGML_Q4_K, 2048, with_kv));
    root.children.push_back(std::move(layer));
  }
  return TreeIndex::from_model_tree(root);
}

TreeIndex make_moe_tree(int layers, uint64_t attn_bytes, int experts_per_layer, uint64_t expert_bytes, int top_k,
                        double zipf = 0.9) {
  ModuleNode root;
  root.name = "moe_model";
  root.kind = ModuleKind::model;
  for (int l = 0; l < layers; ++l) {
    ModuleNode layer;
    layer.name = "L" + std::to_string(l);
    layer.kind = ModuleKind::layer;
    layer.physical_layer = l;
    if (attn_bytes > 0) {
      layer.children.push_back(
          make_dense_leaf(layer.name + ".attn", ModuleKind::attention, l, attn_bytes, FLYX_DT_GGML_Q4_K, 2048, true));
    }
    std::vector<uint64_t> eb(size_t(experts_per_layer), expert_bytes);
    std::vector<double> heat(size_t(experts_per_layer), 1.0);
    for (int e = 0; e < experts_per_layer; ++e)
      heat[size_t((e + l) % experts_per_layer)] = 1.0 / std::pow(double(e + 1), zipf);
    layer.children.push_back(make_moe_node(layer.name + ".moe", l, eb, heat, top_k));
    root.children.push_back(std::move(layer));
  }
  return TreeIndex::from_model_tree(root);
}

// ---- Hardware / RealProbe helpers ----

HardwareSpeeds make_speeds(double h2d_gbps, double mapped_gbps, double hbm_gbps = 800.0, double stage_gbps = 40.0,
                           double ddr_gbps = 60.0, double cpu_bw_gbps = 0.0, double cpu_tflops = 0.0,
                           bool cpu_bit_exact = true) {
  HardwareSpeeds sp = HardwareSpeeds::conservative_defaults();
  sp.pcie_h2d_bytes_per_ms = h2d_gbps * 1e6;
  sp.pcie_d2h_bytes_per_ms = h2d_gbps * 1e6;
  sp.host_read_bytes_per_ms = mapped_gbps * 1e6;
  sp.pcie_mapped_bytes_per_ms = mapped_gbps * 1e6;
  sp.gpu_hbm_bytes_per_ms = hbm_gbps * 1e6;
  sp.stage_bytes_per_ms = stage_gbps * 1e6;
  sp.decode_copy_bytes_per_ms = stage_gbps * 1e6;
  sp.ddr_contention_curve.clear();
  if (ddr_gbps > 0.0) {
    sp.ddr_contention_curve.push_back({4, std::min(mapped_gbps, ddr_gbps * 0.4) * 1e6,
                                       std::max(0.0, ddr_gbps - std::min(mapped_gbps, ddr_gbps * 0.4)) * 1e6});
  }
  sp.gpu_launch_overhead_ms = 0.01;
  sp.cpu_cold_bytes_per_ms = cpu_bw_gbps * 1e6;
  sp.cpu_cold_flops_per_ms = cpu_tflops * 1e9;
  sp.cpu_cold_bit_exact_with_gpu = cpu_bit_exact;
  return sp;
}

RealProbe make_real(const TreeIndex& idx, uint64_t vram_bytes, uint64_t pinned_bytes, uint64_t ram_bytes,
                    CopySet initial_loc = bit(SingleGpuIds::kHostPinned)) {
  RealProbe r;
  r.copy_sets.assign(size_t(idx.object_count()), initial_loc);
  DeviceMemoryInputs dm;
  dm.node = SingleGpuIds::kDevice;
  dm.free_bytes = vram_bytes;
  r.device_memory.push_back(dm);
  r.host_memory.avail_ram_bytes = ram_bytes;
  r.host_memory.pin_limit_bytes = pinned_bytes;
  return r;
}

// ---- Independent verifier & exhaustive brute-force oracle ----

UsableCapacities oracle_caps(const HardwareTopology& topo, const RealProbe& real, NodeId dev) {
  std::vector<DeviceMemoryInputs> dm = real.device_memory;
  bool named = false;
  for (const auto& m : dm) named = named || m.node == dev;
  if (!named) {
    DeviceMemoryInputs m;
    m.node = dev;
    m.free_bytes = topo.usable_bytes(dev);
    dm.push_back(m);
  }
  UsableCapacities caps = compute_usable_capacities(dm, real.host_memory);
  if (real.host_memory.avail_ram_bytes == 0 && real.host_memory.pin_limit_bytes == 0)
    caps.pinned = caps.ram_total = UINT64_MAX;
  return caps;
}

bool verify_packing_independent(const TreeIndex& idx, const ResidencyDecision& d, const TreeEval& ev, uint64_t c_vram,
                                const MemoryNode* node) {
  const IndexedTree& tree = idx.tree();
  const uint64_t g = node ? node->granule_bytes : 0;
  uint64_t peak = 0;
  if (!node || node->supports_vmm) {
    peak = round_up(packed_pool_end(idx, d, 256) + ev.arena_bytes, g) + ev.fixed_bytes;
  } else {
    uint64_t sum = 0;
    for (size_t i = 0; i < tree.leaves.size(); ++i)
      if (d.leaf_place[i] == uint8_t(LeafPlace::kResident) && tree.leaves[i].obj >= 0)
        sum += round_up(tree.leaves[i].weight_bytes, g);
    for (size_t gi = 0; gi < tree.groups.size(); ++gi)
      for (int j = 0; j < d.group_k[gi]; ++j) sum += round_up(tree.experts[size_t(tree.groups[gi].first + j)].bytes, g);
    peak = sum + round_up(ev.arena_bytes, g) + ev.fixed_bytes;
  }
  return peak <= c_vram;
}

bool decision_is_legal(const TreeIndex& idx, const LiveTables& live, const ResidencyDecision& dec,
                       const HardwareProbe& hw, const Formula& f, const RequestShape& req,
                       std::string* reason = nullptr) {
  const IndexedTree& tree = idx.tree();
  if (dec.device < 0 || size_t(dec.device) >= hw.devices.size() || hw.devices[size_t(dec.device)].is_cpu) {
    if (reason) *reason = "invalid GPU device";
    return false;
  }
  const NodeId dev_node = hw.devices[size_t(dec.device)].home_node;
  const bool has_in_place = hw.topo.find_in_place_link(live.host.pinned, dev_node) != nullptr;
  const bool cpu_valid = dec.cpu >= 0 && size_t(dec.cpu) < hw.devices.size() && hw.devices[size_t(dec.cpu)].is_cpu &&
                         hw.devices[size_t(dec.cpu)].bit_exact_with_gpu && f.allow_host_compute;
  const auto mode_allowed = [&](ColdMode m) { return req.cold_modes == 0 || ((req.cold_modes >> int(m)) & 1u) != 0; };

  if (dec.leaf_place.size() != tree.leaves.size() || dec.group_k.size() != tree.groups.size() ||
      dec.group_cold.size() != tree.groups.size()) {
    if (reason) *reason = "decision vector size mismatch";
    return false;
  }
  for (size_t i = 0; i < tree.leaves.size(); ++i) {
    const TreeLeaf& l = tree.leaves[i];
    if (l.weight_bytes == 0 || l.obj < 0) continue;
    const LeafPlace lp = LeafPlace(dec.leaf_place[i]);
    if (lp == LeafPlace::kHostRead) {
      if (!has_in_place || !mode_allowed(ColdMode::kHostRead)) {
        if (reason) *reason = "leaf kHostRead disallowed or no in-place link";
        return false;
      }
      const bool on_dev = live.leaf_source[i] == 0;
      const bool has_pin_after_moves =
          live.leaf_pinned[i] || (on_dev && !live.leaf_mirrored[i]) || live.leaf_source[i] == 4;
      if (!has_pin_after_moves) {
        if (reason) *reason = "leaf kHostRead on unpinned weight";
        return false;
      }
    } else if (lp == LeafPlace::kStreamed) {
      if (!mode_allowed(ColdMode::kStreamed)) {
        if (reason) *reason = "leaf kStreamed disallowed by cold_modes";
        return false;
      }
    }
  }
  for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
    const MoeGroup& g = tree.groups[gi];
    const int k = dec.group_k[gi];
    if (k < 0 || k > g.count) {
      if (reason) *reason = "group_k out of range";
      return false;
    }
    if (k == g.count) continue;  // all resident: no cold experts
    const ColdMode cm = ColdMode(dec.group_cold[gi]);
    if (!mode_allowed(cm)) {
      if (reason) *reason = "group cold mode disallowed by cold_modes";
      return false;
    }
    if (cm == ColdMode::kHostRead) {
      if (!has_in_place) {
        if (reason) *reason = "group kHostRead without in-place link";
        return false;
      }
      if (live.groups[gi].unpinned_suffix[size_t(k)] > 0) {
        if (reason) *reason = "group kHostRead on unpinned/pageable experts";
        return false;
      }
    }
    if (cm == ColdMode::kHostCompute && !cpu_valid) {
      if (reason) *reason = "group kHostCompute without bit-exact allowed CPU";
      return false;
    }
  }
  return true;
}

double objective_score(const TreeEval& ev, const Formula& f, const RequestShape& req) {
  if (!ev.feasible) return kInf;
  const double horizon = std::max(1.0, double(req.graph_reuse_hint));
  return (ev.total_ms - ev.move_in_ms) + (ev.move_in_ms + f.graph_recapture_ms) / horizon;
}

std::vector<TreeShape> legal_shapes(const RequestShape& req, const Formula& f, bool include_stage_ahead) {
  std::vector<TreeShape> out;
  const int R = std::max(req.rows, 1);
  const int depth_max = std::max(f.max_prefetch_depth, 1);
  auto add = [&](int p, int s) {
    for (const TreeShape& o : out)
      if (o.pass_rows == p && o.slice_rows == s) return;
    for (int d = 1; d <= depth_max; ++d)
      for (int a = 0; a <= (include_stage_ahead ? 1 : 0); ++a) out.push_back({p, s, d, a});
  };
  if (!req.allowed_shapes.empty()) {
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

struct OracleResult {
  bool feasible = false;
  double score_ms = kInf;
  TreeShape shape;
  ResidencyDecision dec;
  TreeEval ev;
  uint64_t evaluated = 0;
  uint64_t feasible_count = 0;
};

// Exhaustively enumerates EVERY legal placement and shape for small trees and returns the global optimum.
OracleResult solve_oracle_single_phase(const TreeIndex& idx, const HardwareProbe& hw, const RealProbe& real,
                                       const Formula& f, const RequestShape& req,
                                       const ResidencyDecision* return_target = nullptr) {
  OracleResult best;
  const IndexedTree& tree = idx.tree();
  int cpu = -1;
  for (size_t i = 0; i < hw.devices.size(); ++i)
    if (hw.devices[i].is_cpu && hw.devices[i].bit_exact_with_gpu && cpu < 0) cpu = int(i);
  const auto mode_allowed = [&](ColdMode m) { return req.cold_modes == 0 || ((req.cold_modes >> int(m)) & 1u) != 0; };

  for (size_t gi_dev = 0; gi_dev < hw.devices.size(); ++gi_dev) {
    if (hw.devices[gi_dev].is_cpu) continue;
    const int dev = int(gi_dev);
    const NodeId node_id = hw.devices[gi_dev].home_node;
    const MemoryNode* mem_node = hw.topo.node(node_id);
    const LiveTables live = build_live_tables(tree, hw.topo, real.copy_sets, node_id, real.offers);
    const UsableCapacities caps = oracle_caps(hw.topo, real, node_id);
    const uint64_t c_vram = caps.vram_of(node_id);
    const bool has_in_place = hw.topo.find_in_place_link(live.host.pinned, node_id) != nullptr;
    const bool allow_cpu = cpu >= 0 && f.allow_host_compute && mode_allowed(ColdMode::kHostCompute);

    // Precompute legal choices per leaf.
    std::vector<std::vector<uint8_t>> leaf_choices(tree.leaves.size());
    for (size_t i = 0; i < tree.leaves.size(); ++i) {
      const TreeLeaf& l = tree.leaves[i];
      if (l.weight_bytes == 0 || l.obj < 0) {
        leaf_choices[i].push_back(uint8_t(LeafPlace::kResident));
        continue;
      }
      leaf_choices[i].push_back(uint8_t(LeafPlace::kResident));
      if (mode_allowed(ColdMode::kStreamed)) leaf_choices[i].push_back(uint8_t(LeafPlace::kStreamed));
      const bool on_dev = live.leaf_source[i] == 0;
      const bool pin_after = live.leaf_pinned[i] || (on_dev && !live.leaf_mirrored[i]) || live.leaf_source[i] == 4;
      if (has_in_place && pin_after && mode_allowed(ColdMode::kHostRead))
        leaf_choices[i].push_back(uint8_t(LeafPlace::kHostRead));
    }

    // Precompute legal (k, cold_mode) choices per MoE group.
    struct GroupChoice {
      int k = 0;
      uint8_t mode = 0;
    };
    std::vector<std::vector<GroupChoice>> group_choices(tree.groups.size());
    for (size_t gi = 0; gi < tree.groups.size(); ++gi) {
      const MoeGroup& g = tree.groups[gi];
      for (int k = 0; k < g.count; ++k) {
        if (mode_allowed(ColdMode::kStreamed)) group_choices[gi].push_back({k, uint8_t(ColdMode::kStreamed)});
        if (has_in_place && mode_allowed(ColdMode::kHostRead) && live.groups[gi].unpinned_suffix[size_t(k)] == 0)
          group_choices[gi].push_back({k, uint8_t(ColdMode::kHostRead)});
        if (allow_cpu) group_choices[gi].push_back({k, uint8_t(ColdMode::kHostCompute)});
      }
      // All experts resident: cold mode is irrelevant (canonicalize to kStreamed).
      group_choices[gi].push_back({g.count, uint8_t(ColdMode::kStreamed)});
    }

    const std::vector<TreeShape> shape_list = legal_shapes(req, f, true);
    ResidencyDecision cur;
    cur.device = dev;
    cur.cpu = cpu;
    cur.leaf_place.resize(tree.leaves.size(), 0);
    cur.group_k.resize(tree.groups.size(), 0);
    cur.group_cold.resize(tree.groups.size(), 0);

    const size_t n_leaves = tree.leaves.size();
    const size_t n_groups = tree.groups.size();

    auto eval_all_shapes = [&](uint64_t raw_resident) {
      if (raw_resident > c_vram) return;  // strict lower bound: packed resident + fixed >= raw_resident
      for (const TreeShape& sh : shape_list) {
        ++best.evaluated;
        const TreeEval ev = evaluate_tree(tree, live, sh, cur, hw, real, f, req, return_target, nullptr);
        if (!ev.feasible) continue;
        if (!verify_packing_independent(idx, cur, ev, c_vram, mem_node)) continue;
        ++best.feasible_count;
        const double sc = objective_score(ev, f, req);
        if (sc < best.score_ms) {
          best.feasible = true;
          best.score_ms = sc;
          best.shape = sh;
          best.dec = cur;
          best.ev = ev;
        }
      }
    };

    auto rec_groups = [&](auto&& self, size_t gi, uint64_t raw_res) -> void {
      if (raw_res > c_vram) return;
      if (gi == n_groups) {
        eval_all_shapes(raw_res);
        return;
      }
      const MoeGroup& g = tree.groups[gi];
      for (const GroupChoice& ch : group_choices[gi]) {
        cur.group_k[gi] = ch.k;
        cur.group_cold[gi] = ch.mode;
        self(self, gi + 1, raw_res + g.prefix_bytes[size_t(ch.k)]);
      }
    };

    auto rec_leaves = [&](auto&& self, size_t li, uint64_t raw_res) -> void {
      if (raw_res > c_vram) return;
      if (li == n_leaves) {
        rec_groups(rec_groups, 0, raw_res);
        return;
      }
      const uint64_t wb = tree.leaves[li].weight_bytes;
      for (uint8_t lp : leaf_choices[li]) {
        cur.leaf_place[li] = lp;
        self(self, li + 1, raw_res + (lp == uint8_t(LeafPlace::kResident) ? wb : 0));
      }
    };

    rec_leaves(rec_leaves, 0, 0);
  }
  return best;
}

// Reconstructs a Plan's ResidencyDecision & TreeShape and verifies legality, exact packing, 4-tier space and price.
void verify_plan_against_oracle(const char* name, const TreeIndex& idx, const HardwareProbe& hw, const RealProbe& real,
                                const Formula& f, const RequestShape& req, double max_ratio = 1.05) {
  const int R = std::max(req.rows, 1);
  const bool returns = req.next_expected_rows > 0 && req.next_expected_rows < R;

  // 1. Solve oracle (2-phase if returns).
  OracleResult oracle_steady;
  const ResidencyDecision* oracle_target = nullptr;
  if (returns) {
    RequestShape steady = req;
    steady.rows = req.next_expected_rows;
    steady.pos_begin = req.pos_begin + R;
    steady.next_expected_rows = req.next_expected_rows;
    steady.graph_reuse_hint = int(std::max<int64_t>(
        std::max(req.graph_reuse_hint, 1), f.replan_interval_tokens / std::max(req.next_expected_rows, 1)));
    oracle_steady = solve_oracle_single_phase(idx, hw, real, f, steady, nullptr);
    if (oracle_steady.feasible) oracle_target = &oracle_steady.dec;
  }
  const OracleResult oracle =
      (returns && !oracle_steady.feasible)
          ? OracleResult{}
          : solve_oracle_single_phase(idx, hw, real, f, req, oracle_target);

  // 2. Run Planner::plan.
  const Plan p = plan::plan(idx, hw, real, f, req);

  const double ratio = (oracle.feasible && p.feasible && oracle.score_ms > 0.0) ? p.score_ms / oracle.score_ms : 0.0;
  std::printf("  %-44s | oracle=%8.3f ms (%6llu evals) | plan=%8.3f ms | ratio=%.4f | feas=(%d,%d)\n", name,
              oracle.feasible ? oracle.score_ms : -1.0, static_cast<unsigned long long>(oracle.evaluated),
              p.feasible ? p.score_ms : -1.0, ratio, int(oracle.feasible), int(p.feasible));
  if (oracle.feasible && p.feasible && ratio > 1.02) {
    auto dump_dec = [](const char* tag, const TreeShape& sh, const std::vector<uint8_t>& lp,
                       const std::vector<int>& gk, const std::vector<uint8_t>& gc, double mv, double comp, double st,
                       double ret) {
      std::printf("      %s: shape=(p=%d,s=%d,d=%d,a=%d) leaves=[", tag, sh.pass_rows, sh.slice_rows,
                  sh.prefetch_depth, sh.stage_ahead);
      for (size_t i = 0; i < lp.size(); ++i) std::printf("%s%d", i ? "," : "", int(lp[i]));
      std::printf("] groups=[");
      for (size_t i = 0; i < gk.size(); ++i) std::printf("%s%d:%d", i ? "," : "", gk[i], int(gc[i]));
      std::printf("] mv=%.2f comp=%.2f stall=%.2f ret=%.2f\n", mv, comp, st, ret);
    };
    dump_dec("ORACLE", oracle.shape, oracle.dec.leaf_place, oracle.dec.group_k, oracle.dec.group_cold,
             oracle.ev.move_in_ms, oracle.ev.compute_ms, oracle.ev.exposed_stall_ms, oracle.ev.exposed_return_ms);
    dump_dec("PLAN  ", {p.pass_rows, p.slice_rows, p.prefetch_depth, p.stage_ahead}, p.leaf_place, p.group_resident,
             p.group_cold, p.move_in_ms, p.compute_ms, p.exposed_stall_ms, p.exposed_return_ms);
  }

  if (!oracle.feasible) {
    check(!p.feasible && !p.refusal.empty(),
          (std::string(name) + ": infeasible case must be cleanly refused by Planner::plan").c_str());
    return;
  }

  // Feasible case: planner must succeed, pass every independent check, and stay within max_ratio of global optimum.
  check(p.feasible, (std::string(name) + ": Planner::plan must succeed when oracle finds feasible plan (refusal: " +
                     p.refusal + ")")
                        .c_str());
  if (!p.feasible) return;

  // Reconstruct decision & verify legality + exact packing + canonical re-evaluation.
  int cpu = -1;
  for (size_t i = 0; i < hw.devices.size(); ++i)
    if (hw.devices[i].is_cpu && hw.devices[i].bit_exact_with_gpu && cpu < 0) cpu = int(i);
  ResidencyDecision pdec;
  pdec.device = p.device;
  pdec.cpu = cpu;
  pdec.leaf_place = p.leaf_place;
  pdec.group_k = p.group_resident;
  pdec.group_cold = p.group_cold;
  const TreeShape pshape{p.pass_rows, p.slice_rows, p.prefetch_depth, p.stage_ahead};
  const LiveTables live = build_live_tables(idx.tree(), hw.topo, real.copy_sets, p.device_node, real.offers);

  std::string illegality;
  check(decision_is_legal(idx, live, pdec, hw, f, req, &illegality),
        (std::string(name) + ": plan decision must be legal (" + illegality + ")").c_str());

  // Re-evaluate via canonical evaluate_tree (for 2-phase, reconstruct planner's target decision from target_group_resident
  // and target_copy_sets).
  ResidencyDecision ptarget;
  const ResidencyDecision* pt_ptr = nullptr;
  if (returns) {
    ptarget.device = p.device;
    ptarget.cpu = cpu;
    ptarget.leaf_place.resize(idx.tree().leaves.size(), uint8_t(LeafPlace::kStreamed));
    const CopySet devb = bit(p.device_node);
    for (size_t i = 0; i < idx.tree().leaves.size(); ++i) {
      const int obj = idx.tree().leaves[i].obj;
      if (obj >= 0 && size_t(obj) < p.target_copy_sets.size() && (p.target_copy_sets[size_t(obj)] & devb))
        ptarget.leaf_place[i] = uint8_t(LeafPlace::kResident);
    }
    ptarget.group_k = p.target_group_resident;
    ptarget.group_cold.assign(idx.tree().groups.size(), uint8_t(ColdMode::kStreamed));
    pt_ptr = &ptarget;
  }
  const TreeEval check_ev = evaluate_tree(idx.tree(), live, pshape, pdec, hw, real, f, req, pt_ptr, nullptr);
  const UsableCapacities caps = oracle_caps(hw.topo, real, p.device_node);
  check(check_ev.feasible && check_ev.finishes && check_ev.space.fits,
        (std::string(name) + ": canonical re-evaluation must be feasible and fit all 4 memory tiers").c_str());
  check(verify_packing_independent(idx, pdec, check_ev, caps.vram_of(p.device_node), hw.topo.node(p.device_node)),
        (std::string(name) + ": exact pool packing must fit VRAM").c_str());
  const double re_score = objective_score(check_ev, f, req);
  check(std::abs(re_score - p.score_ms) <= 1e-6 * std::max(1.0, p.score_ms),
        (std::string(name) + ": plan score_ms must match canonical evaluate_tree").c_str());

  // Optimality bound against brute-force global optimum.
  check(p.score_ms <= oracle.score_ms * max_ratio + 1e-9,
        (std::string(name) + ": plan score " + std::to_string(p.score_ms) + " exceeds " + std::to_string(max_ratio) +
         "x oracle optimum " + std::to_string(oracle.score_ms) + " (ratio=" + std::to_string(ratio) + ")")
            .c_str());
}

// ---- Scenario 1: Everything fits on GPU (100% resident, exact 1.000x optimum) ----

void test_scenario_1_all_resident() {
  std::printf("[Scenario 1] Everything fits on GPU (exact 1.000x optimum)\n");
  Formula f;
  f.free_placement = true;
  f.max_prefetch_depth = 2;

  // 1a: 4-layer dense tree, 1 GiB each (4 GiB total) on 16 GiB VRAM + 32 GiB pinned RAM.
  {
    const TreeIndex idx = make_dense_tree({1 * kGiB, 1 * kGiB, 1 * kGiB, 1 * kGiB});
    const HardwareSpeeds sp = make_speeds(25.0, 20.0);
    const HardwareProbe hw = hardware_probe_of(sp, 16 * kGiB, 2 * kMiB);
    const RealProbe real = make_real(idx, 16 * kGiB, 32 * kGiB, 64 * kGiB);
    RequestShape req;
    req.rows = 1;
    req.max_ctx = 4096;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 64;
    verify_plan_against_oracle("1a_dense_4L_all_fit_R1", idx, hw, real, f, req, 1.0 + 1e-9);
    const Plan p = plan::plan(idx, hw, real, f, req);
    bool all_res = p.feasible;
    for (uint8_t lp : p.leaf_place) all_res = all_res && lp == uint8_t(LeafPlace::kResident);
    check(all_res, "1a: every dense leaf resident when everything fits");
  }

  // 1b: 3-layer MoE tree (attn 512 MiB + 3 experts x 512 MiB per layer = 6 GiB total) on 16 GiB VRAM, R=6.
  {
    const TreeIndex idx = make_moe_tree(3, 512 * kMiB, 3, 512 * kMiB, 2);
    const HardwareSpeeds sp = make_speeds(25.0, 20.0);
    const HardwareProbe hw = hardware_probe_of(sp, 16 * kGiB, 2 * kMiB);
    const RealProbe real = make_real(idx, 16 * kGiB, 32 * kGiB, 64 * kGiB);
    RequestShape req;
    req.rows = 6;
    req.max_ctx = 4096;
    req.next_expected_rows = 6;
    req.graph_reuse_hint = 64;
    verify_plan_against_oracle("1b_moe_3L_all_fit_R6", idx, hw, real, f, req, 1.0 + 1e-9);
    const Plan p = plan::plan(idx, hw, real, f, req);
    bool all_res = p.feasible;
    for (uint8_t lp : p.leaf_place) all_res = all_res && lp == uint8_t(LeafPlace::kResident);
    for (int k : p.group_resident) all_res = all_res && k == 3;
    check(all_res, "1b: every MoE attn leaf and expert resident when everything fits");
  }
}

// ---- Scenario 2: Tight VRAM + generous pinned RAM (8G+32G, slow vs fast PCIe, R=1 vs R=6, 2-phase) ----

void test_scenario_2_tight_vram_generous_pinned() {
  std::printf("[Scenario 2] Tight VRAM + generous pinned RAM (8G+32G dense & MoE, slow/fast PCIe, R=1/6, 2-phase)\n");
  Formula f;
  f.free_placement = true;
  f.max_prefetch_depth = 2;

  // 2a: 4-layer dense (3.0 GiB each = 12 GiB total) on 8 GiB VRAM + 32 GiB pinned RAM.
  const TreeIndex dense = make_dense_tree({3 * kGiB, 3 * kGiB, 3 * kGiB, 3 * kGiB});
  for (bool fast_pcie : {false, true}) {
    const HardwareSpeeds sp = make_speeds(fast_pcie ? 50.0 : 12.0, fast_pcie ? 42.0 : 9.0);
    const HardwareProbe hw = hardware_probe_of(sp, 8 * kGiB, 2 * kMiB);
    const RealProbe real = make_real(dense, 8 * kGiB, 32 * kGiB, 64 * kGiB);
    for (int rows : {1, 6}) {
      RequestShape req;
      req.rows = rows;
      req.max_ctx = 4096;
      req.next_expected_rows = rows;
      req.graph_reuse_hint = 64;
      const std::string tag = std::string("2a_dense_8G32G_") + (fast_pcie ? "fastPCIe" : "slowPCIe") + "_R" +
                              std::to_string(rows);
      verify_plan_against_oracle(tag.c_str(), dense, hw, real, f, req, 1.05);
    }
  }

  // 2b: 3-layer MoE (attn 512 MiB + 3 experts x 1.5 GiB per layer = 15 GiB total) on 8 GiB VRAM + 32 GiB pinned RAM.
  const TreeIndex moe = make_moe_tree(3, 512 * kMiB, 3, 1536 * kMiB, 1, 1.1);
  for (bool fast_pcie : {false, true}) {
    const HardwareSpeeds sp = make_speeds(fast_pcie ? 50.0 : 12.0, fast_pcie ? 42.0 : 9.0);
    const HardwareProbe hw = hardware_probe_of(sp, 8 * kGiB, 2 * kMiB);
    const RealProbe real = make_real(moe, 8 * kGiB, 32 * kGiB, 64 * kGiB);
    for (int rows : {1, 6}) {
      RequestShape req;
      req.rows = rows;
      req.max_ctx = 4096;
      req.next_expected_rows = rows;
      req.graph_reuse_hint = 64;
      const std::string tag = std::string("2b_moe_8G32G_") + (fast_pcie ? "fastPCIe" : "slowPCIe") + "_R" +
                              std::to_string(rows);
      verify_plan_against_oracle(tag.c_str(), moe, hw, real, f, req, 1.05);
    }
  }

  // 2c: 2-phase wide prefill (R=1024 returning to next_expected_rows=1) on 3-layer MoE, 8G+32G.
  {
    const HardwareSpeeds sp = make_speeds(25.0, 20.0);
    const HardwareProbe hw = hardware_probe_of(sp, 8 * kGiB, 2 * kMiB);
    const RealProbe real = make_real(moe, 8 * kGiB, 32 * kGiB, 64 * kGiB);
    RequestShape req;
    req.rows = 1024;
    req.pos_begin = 0;
    req.max_ctx = 4096;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 1;
    req.allowed_shapes = {PassShape{1024, 512}, PassShape{512, 256}};
    verify_plan_against_oracle("2c_moe_2phase_prefill1024_ret1", moe, hw, real, f, req, 1.05);
  }
}

// ---- Scenario 3: Tight VRAM + tight pinned RAM (8G+16G pageable spill -> streamed decode ring) ----

void test_scenario_3_tight_vram_tight_pinned() {
  std::printf("[Scenario 3] Tight VRAM + tight pinned RAM (pageable spill -> streamed decode ring)\n");
  Formula f;
  f.free_placement = true;
  f.max_prefetch_depth = 2;

  // 3a: 4-layer dense (4 x 3.0 GiB = 12 GiB) starting pinned, on 8 GiB VRAM + tight pinned RAM:
  //   - At 6.5 GiB pinned: spilling resident mirrors frees enough pinned room for cold weights to stay pinned (kHostRead legal).
  //   - At 4.5 GiB pinned: cold weights exceed pinned RAM too -> kHostRead cannot spill mapped weights, so streamed
  //     decode ring wins (and stage_ahead is searched).
  {
    const TreeIndex dense = make_dense_tree({3 * kGiB, 3 * kGiB, 3 * kGiB, 3 * kGiB});
    const HardwareSpeeds sp = make_speeds(25.0, 20.0, 800.0, 35.0, 60.0);
    const HardwareProbe hw = hardware_probe_of(sp, 8 * kGiB, 2 * kMiB);
    RequestShape req;
    req.rows = 1;
    req.max_ctx = 2048;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 64;

    const RealProbe mirror_spill = make_real(dense, 8 * kGiB, 6500 * kMiB, 32 * kGiB, bit(SingleGpuIds::kHostPinned));
    verify_plan_against_oracle("3a_dense_8G_mirrorSpill_hostRead", dense, hw, mirror_spill, f, req, 1.05);

    const RealProbe cold_spill = make_real(dense, 8 * kGiB, 4500 * kMiB, 32 * kGiB, bit(SingleGpuIds::kHostPinned));
    verify_plan_against_oracle("3a_dense_8G_coldSpill_streamRing", dense, hw, cold_spill, f, req, 1.05);
    const Plan p = plan::plan(dense, hw, cold_spill, f, req);
    bool any_streamed = false, any_host_read = false;
    for (uint8_t lp : p.leaf_place) {
      any_streamed = any_streamed || lp == uint8_t(LeafPlace::kStreamed);
      any_host_read = any_host_read || lp == uint8_t(LeafPlace::kHostRead);
    }
    check(p.feasible && any_streamed && !any_host_read && p.spill_cold_bytes > 0,
          "3a: tight pinned budget spills cold weights to pageable and chooses streamed ring (no illegal host_read)");
  }

  // 3b: 3-layer MoE (attn 512 MiB + 3 x 1.25 GiB experts/layer = ~12.75 GiB) starting pageable on 8 GiB VRAM +
  // 8 GiB pinned RAM + 32 GiB total RAM: kHostRead is strictly illegal on pageable weights; must stream via staging.
  {
    const TreeIndex moe = make_moe_tree(3, 512 * kMiB, 3, 1280 * kMiB, 1, 1.0);
    const HardwareSpeeds sp = make_speeds(25.0, 20.0, 800.0, 35.0, 60.0);
    const HardwareProbe hw = hardware_probe_of(sp, 8 * kGiB, 2 * kMiB);
    const RealProbe real = make_real(moe, 8 * kGiB, 8 * kGiB, 32 * kGiB, bit(SingleGpuIds::kHostPageable));
    RequestShape req;
    req.rows = 1;
    req.max_ctx = 2048;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 64;
    verify_plan_against_oracle("3b_moe_8G8G_pageable_streamRing", moe, hw, real, f, req, 1.05);
    const Plan p = plan::plan(moe, hw, real, f, req);
    bool no_hr = true;
    for (uint8_t lp : p.leaf_place) no_hr = no_hr && lp != uint8_t(LeafPlace::kHostRead);
    for (size_t g = 0; g < p.group_cold.size(); ++g)
      if (p.group_resident[g] < 3) no_hr = no_hr && p.group_cold[g] != uint8_t(ColdMode::kHostRead);
    check(p.feasible && no_hr, "3b: pageable weights never assigned kHostRead");
  }

  // 3c: Mixed pinned + pageable dense layers (L0,L1 pageable 1.5 GiB; L2,L3 pinned 3.5 GiB) on 8 GiB VRAM + 10 GiB pinned.
  {
    const TreeIndex dense = make_dense_tree({1536 * kMiB, 1536 * kMiB, 3584 * kMiB, 3584 * kMiB});
    const HardwareSpeeds sp = make_speeds(25.0, 20.0, 800.0, 35.0, 60.0);
    const HardwareProbe hw = hardware_probe_of(sp, 8 * kGiB, 2 * kMiB);
    RealProbe real = make_real(dense, 8 * kGiB, 10 * kGiB, 32 * kGiB, bit(SingleGpuIds::kHostPinned));
    real.copy_sets[0] = bit(SingleGpuIds::kHostPageable);
    real.copy_sets[1] = bit(SingleGpuIds::kHostPageable);
    RequestShape req;
    req.rows = 1;
    req.max_ctx = 2048;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 64;
    verify_plan_against_oracle("3c_dense_mixed_pinned_pageable", dense, hw, real, f, req, 1.05);
  }
}

// ---- Scenario 4: CPU compute enabled + bit-exact + Host DDR contention + Gate 4 refusal ----

void test_scenario_4_cpu_compute_and_ddr_contention() {
  std::printf("[Scenario 4] CPU compute enabled + bit-exact (cpu_cold >/< mapped_read, M=1/6, DDR contention, Gate 4)\n");
  Formula f;
  f.free_placement = true;
  f.allow_host_compute = true;
  f.max_prefetch_depth = 2;

  // 3-layer MoE (attn 256 MiB + 3 experts x 1.5 GiB per layer = ~14.25 GiB) on 6 GiB VRAM + 32 GiB pinned RAM.
  const TreeIndex moe = make_moe_tree(3, 256 * kMiB, 3, 1536 * kMiB, 1, 0.8);

  // 4a: Fast CPU (80 GB/s DDR5, 2 TFLOPS, bit-exact) vs slow PCIe (12 GB/s H2D, 9 GB/s mapped), M=1 and M=6.
  {
    const HardwareSpeeds sp = make_speeds(12.0, 9.0, 800.0, 40.0, 90.0, 80.0, 2.0, true);
    const HardwareProbe hw = hardware_probe_of(sp, 6 * kGiB, 2 * kMiB);
    const RealProbe real = make_real(moe, 6 * kGiB, 32 * kGiB, 64 * kGiB);
    for (int rows : {1, 6}) {
      RequestShape req;
      req.rows = rows;
      req.max_ctx = 2048;
      req.next_expected_rows = rows;
      req.graph_reuse_hint = 64;
      const std::string tag = "4a_fastCPU_gt_mapped_M" + std::to_string(rows);
      verify_plan_against_oracle(tag.c_str(), moe, hw, real, f, req, 1.05);
    }
    RequestShape req1;
    req1.rows = 1;
    req1.max_ctx = 2048;
    req1.next_expected_rows = 1;
    req1.graph_reuse_hint = 64;
    const Plan p1 = plan::plan(moe, hw, real, f, req1);
    bool any_cpu = false;
    for (uint8_t c : p1.group_host_compute) any_cpu = any_cpu || c != 0;
    check(p1.feasible && any_cpu, "4a: fast bit-exact CPU (80 GB/s > 9 GB/s mapped) wins cold MoE groups at M=1");
  }

  // 4b: Slow CPU (8 GB/s, 0.4 TFLOPS, bit-exact) vs fast PCIe (45 GB/s H2D, 38 GB/s mapped), M=1 and M=6.
  {
    const HardwareSpeeds sp = make_speeds(45.0, 38.0, 800.0, 40.0, 90.0, 8.0, 0.4, true);
    const HardwareProbe hw = hardware_probe_of(sp, 6 * kGiB, 2 * kMiB);
    const RealProbe real = make_real(moe, 6 * kGiB, 32 * kGiB, 64 * kGiB);
    for (int rows : {1, 6}) {
      RequestShape req;
      req.rows = rows;
      req.max_ctx = 2048;
      req.next_expected_rows = rows;
      req.graph_reuse_hint = 64;
      const std::string tag = "4b_slowCPU_lt_mapped_M" + std::to_string(rows);
      verify_plan_against_oracle(tag.c_str(), moe, hw, real, f, req, 1.05);
    }
    RequestShape req1;
    req1.rows = 1;
    req1.max_ctx = 2048;
    req1.next_expected_rows = 1;
    req1.graph_reuse_hint = 64;
    const Plan p1 = plan::plan(moe, hw, real, f, req1);
    bool any_cpu = false;
    for (uint8_t c : p1.group_host_compute) any_cpu = any_cpu || c != 0;
    check(p1.feasible && !any_cpu, "4b: slow CPU (8 GB/s < 38 GB/s mapped) stays on GPU mapped/streamed");
  }

  // 4c: Host DDR contention active (shared DDR ceiling 36 GB/s throttles concurrent CPU + DMA/staging).
  {
    const HardwareSpeeds sp = make_speeds(22.0, 16.0, 800.0, 16.0, 36.0, 32.0, 1.5, true);
    const HardwareProbe hw = hardware_probe_of(sp, 6 * kGiB, 2 * kMiB);
    const RealProbe real = make_real(moe, 6 * kGiB, 32 * kGiB, 64 * kGiB);
    RequestShape req;
    req.rows = 1;
    req.max_ctx = 2048;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 64;
    verify_plan_against_oracle("4c_cpu_with_host_ddr_contention", moe, hw, real, f, req, 1.05);
  }

  // 4d: Gate 4 negative test: ultra-fast 200 GB/s CPU with cpu_cold_bit_exact_with_gpu = false MUST NOT be used.
  {
    const HardwareSpeeds sp = make_speeds(12.0, 9.0, 800.0, 40.0, 220.0, 200.0, 8.0, false);
    const HardwareProbe hw = hardware_probe_of(sp, 6 * kGiB, 2 * kMiB);
    const RealProbe real = make_real(moe, 6 * kGiB, 32 * kGiB, 64 * kGiB);
    RequestShape req;
    req.rows = 1;
    req.max_ctx = 2048;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 64;
    verify_plan_against_oracle("4d_gate4_non_exact_cpu_forbidden", moe, hw, real, f, req, 1.05);
    const Plan p = plan::plan(moe, hw, real, f, req);
    bool any_cpu = false;
    for (uint8_t c : p.group_host_compute) any_cpu = any_cpu || c != 0;
    check(p.feasible && !any_cpu, "4d: Gate 4 forbids CPU offload when cpu_cold_bit_exact_with_gpu == false");
  }
}

// ---- Scenario 5: Heterogeneous layer sizes & visit counts (attention + MoE + looped shared + knapsack + arena) ----

void test_scenario_5_heterogeneous() {
  std::printf("[Scenario 5] Heterogeneous layer sizes & visit counts (attn+MoE+loop, knapsack, stream-arena)\n");
  Formula f;
  f.free_placement = true;
  f.max_prefetch_depth = 2;

  // 5a: Heterogeneous ModuleNode tree: prelude attn (1 GiB), looped shared block (repeat=3, attn 512 MiB + MoE 3x512 MiB),
  // coda dense MLP (2 GiB) + coda MoE (3 experts of varied sizes 300/600/900 MiB).
  {
    ModuleNode root;
    root.name = "hetero_model";
    root.kind = ModuleKind::model;
    root.children.push_back(make_dense_leaf("prelude.attn", ModuleKind::attention, 0, 1024 * kMiB, FLYX_DT_GGML_Q4_K, 2048, true));

    ModuleNode loop;
    loop.name = "shared_core";
    loop.kind = ModuleKind::loop;
    loop.iterations = 3;
    ModuleNode core_layer;
    core_layer.name = "core.L1";
    core_layer.kind = ModuleKind::layer;
    core_layer.physical_layer = 1;
    core_layer.children.push_back(
        make_dense_leaf("core.attn", ModuleKind::attention, 1, 512 * kMiB, FLYX_DT_GGML_Q4_K, 2048, true));
    core_layer.children.push_back(
        make_moe_node("core.moe", 1, {512 * kMiB, 512 * kMiB, 512 * kMiB}, {0.6, 0.3, 0.1}, 1));
    loop.children.push_back(std::move(core_layer));
    root.children.push_back(std::move(loop));

    root.children.push_back(make_dense_leaf("coda.mlp", ModuleKind::mlp, 2, 2048 * kMiB, FLYX_DT_GGML_Q4_K, 2048, false));
    root.children.push_back(
        make_moe_node("coda.moe", 2, {300 * kMiB, 600 * kMiB, 900 * kMiB}, {0.5, 0.35, 0.15}, 1));

    const TreeIndex idx = TreeIndex::from_model_tree(root);
    const HardwareSpeeds sp = make_speeds(25.0, 20.0);
    const HardwareProbe hw = hardware_probe_of(sp, 3500 * kMiB, 2 * kMiB);
    const RealProbe real = make_real(idx, 3500 * kMiB, 32 * kGiB, 64 * kGiB);
    RequestShape req;
    req.rows = 1;
    req.max_ctx = 2048;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 64;
    verify_plan_against_oracle("5a_hetero_attn_loop3_moe_coda", idx, hw, real, f, req, 1.05);
  }

  // 5b: Classic 0-1 knapsack trap: 100 MiB leaf (read_mult=1.02) vs two 60 MiB leaves (read_mult=1.00) under 132 MiB VRAM
  // (kHostRead mode so arena=0; greedy by density takes 100 MiB leaving 30 MiB wasted, whereas 1-swap takes 60+60=120 MiB).
  {
    TreeIndex::Builder b;
    auto leaf_spec = [](const std::string& name, uint64_t bytes, double rm) {
      LeafSpec s;
      s.name = name;
      s.weight_bytes = bytes;
      s.op = OpKind::kDense;
      s.dtype = DtypeBucket::k4Bit;
      s.flops.per_row = 2.0 * double(bytes) / 0.5625;
      s.read_multiplier = rm;
      return s;
    };
    const int n0 = b.leaf(leaf_spec("big100", 100 * kMiB, 1.02));
    const int n1 = b.leaf(leaf_spec("med60a", 60 * kMiB, 1.0));
    const int n2 = b.leaf(leaf_spec("med60b", 60 * kMiB, 1.0));
    const int n3 = b.leaf(leaf_spec("small20", 20 * kMiB, 0.5));
    const TreeIndex idx = b.finish(b.sequence({n0, n1, n2, n3}));

    const HardwareSpeeds sp = make_speeds(25.0, 15.0);
    const HardwareProbe hw = hardware_probe_of(sp, 132 * kMiB, 2 * kMiB);
    const RealProbe real = make_real(idx, 132 * kMiB, 4 * kGiB, 16 * kGiB);
    RequestShape req;
    req.rows = 1;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 64;
    req.cold_modes = uint8_t(1u << int(ColdMode::kHostRead));
    verify_plan_against_oracle("5b_hetero_knapsack_100_vs_60_60", idx, hw, real, f, req, 1.02);
  }

  // 5c: Streamed-only oversized leaf arena trap: one 120 MiB leaf + three 40 MiB leaves under 220 MiB VRAM.
  // Streaming the 120 MiB leaf requires (d+1)*120 >= 240 MiB > 220 MiB (infeasible!), whereas keeping the 120 MiB leaf
  // resident reduces the arena to (1+1)*40 = 80 MiB, total 120+80 = 200 MiB <= 220 MiB (feasible!).
  {
    const TreeIndex idx = make_dense_tree({120 * kMiB, 40 * kMiB, 40 * kMiB, 40 * kMiB}, false);
    const HardwareSpeeds sp = make_speeds(25.0, 15.0);
    const HardwareProbe hw = hardware_probe_of(sp, 220 * kMiB, 2 * kMiB);
    const RealProbe real = make_real(idx, 220 * kMiB, 4 * kGiB, 16 * kGiB);
    RequestShape req;
    req.rows = 1;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 64;
    req.cold_modes = uint8_t(1u << int(ColdMode::kStreamed));
    verify_plan_against_oracle("5c_hetero_oversized_leaf_arena_fit", idx, hw, real, f, req, 1.05);
  }
}

// ---- Scenario 6: Infeasible budgets (clean refusal, never silent invalid plan) ----

void test_scenario_6_infeasible() {
  std::printf("[Scenario 6] Infeasible budgets (oracle finds 0 feasible plans; Planner::plan refuses cleanly)\n");
  Formula f;
  f.free_placement = true;
  f.max_prefetch_depth = 1;

  // 6a: VRAM smaller than fixed KV + ports + scratch bytes.
  {
    const TreeIndex idx = make_dense_tree({64 * kMiB, 64 * kMiB, 64 * kMiB}, true);
    const HardwareSpeeds sp = make_speeds(25.0, 20.0);
    const HardwareProbe hw = hardware_probe_of(sp, 1 * kMiB, 2 * kMiB);
    const RealProbe real = make_real(idx, 1 * kMiB, 16 * kGiB, 32 * kGiB);
    RequestShape req;
    req.rows = 1;
    req.max_ctx = 65536;  // KV alone is tens of MiB >> 1 MiB VRAM
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 16;
    verify_plan_against_oracle("6a_infeasible_vram_lt_fixed_kv", idx, hw, real, f, req);
  }

  // 6b: VRAM smaller than minimum (d+1)*min_pull stream arena when only kStreamed is allowed and all weights don't fit.
  {
    const TreeIndex idx = make_dense_tree({100 * kMiB, 100 * kMiB, 100 * kMiB}, false);
    const HardwareSpeeds sp = make_speeds(25.0, 20.0);
    const HardwareProbe hw = hardware_probe_of(sp, 180 * kMiB, 2 * kMiB);
    const RealProbe real = make_real(idx, 180 * kMiB, 16 * kGiB, 32 * kGiB);
    RequestShape req;
    req.rows = 1;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 16;
    req.cold_modes = uint8_t(1u << int(ColdMode::kStreamed));
    verify_plan_against_oracle("6b_infeasible_vram_lt_stream_arena", idx, hw, real, f, req);
  }

  // 6c: Pinned RAM smaller than required staging ring when weights start on pageable memory and exceed VRAM.
  {
    const TreeIndex idx = make_dense_tree({100 * kMiB, 100 * kMiB, 100 * kMiB}, false);
    const HardwareSpeeds sp = make_speeds(25.0, 20.0);
    const HardwareProbe hw = hardware_probe_of(sp, 220 * kMiB, 2 * kMiB);
    // Staging ring requires >= 100 MiB pinned; provide only 32 MiB pinned.
    const RealProbe real = make_real(idx, 220 * kMiB, 32 * kMiB, 32 * kGiB, bit(SingleGpuIds::kHostPageable));
    RequestShape req;
    req.rows = 1;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 16;
    verify_plan_against_oracle("6c_infeasible_pinned_lt_staging_ring", idx, hw, real, f, req);
  }

  // 6d: Total RAM smaller than private pageable weights (clean_backed = false).
  {
    TreeIndex::Builder b;
    std::vector<int> nodes;
    for (int i = 0; i < 3; ++i) {
      LeafSpec s;
      s.name = "priv" + std::to_string(i);
      s.weight_bytes = 200 * kMiB;
      s.clean_backed = false;
      s.flops.per_row = 2.0 * double(s.weight_bytes);
      nodes.push_back(b.leaf(s));
    }
    const TreeIndex idx = b.finish(b.sequence(nodes));
    const HardwareSpeeds sp = make_speeds(25.0, 20.0);
    const HardwareProbe hw = hardware_probe_of(sp, 500 * kMiB, 2 * kMiB);
    // 600 MiB private pageable > 400 MiB total RAM -> Inequality 3 refuses every candidate.
    const RealProbe real = make_real(idx, 500 * kMiB, 256 * kMiB, 400 * kMiB, bit(SingleGpuIds::kHostPageable));
    RequestShape req;
    req.rows = 1;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 16;
    verify_plan_against_oracle("6d_infeasible_ram_lt_private_pageable", idx, hw, real, f, req);
  }

  // 6e: Dead host-to-device links (0 B/s H2D and mapped) when weights live on host.
  {
    const TreeIndex idx = make_dense_tree({100 * kMiB, 100 * kMiB, 100 * kMiB}, false);
    const HardwareSpeeds sp = make_speeds(0.0, 0.0);
    const HardwareProbe hw = hardware_probe_of(sp, 180 * kMiB, 2 * kMiB);
    const RealProbe real = make_real(idx, 180 * kMiB, 16 * kGiB, 32 * kGiB, bit(SingleGpuIds::kHostPinned));
    RequestShape req;
    req.rows = 1;
    req.next_expected_rows = 1;
    req.graph_reuse_hint = 16;
    verify_plan_against_oracle("6e_infeasible_dead_pcie_links", idx, hw, real, f, req);
  }
}

}  // namespace

int main() {
  test_scenario_1_all_resident();
  test_scenario_2_tight_vram_generous_pinned();
  test_scenario_3_tight_vram_tight_pinned();
  test_scenario_4_cpu_compute_and_ddr_contention();
  test_scenario_5_heterogeneous();
  test_scenario_6_infeasible();
  return flyx::test::finish("planner_oracle_test");
}
