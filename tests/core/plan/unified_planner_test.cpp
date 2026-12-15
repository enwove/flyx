// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The planner's CPU fast paths (pure CPU):
//   - HostTierAllocator's prefill and decode splits against the allocator as it was before its sorts took integer
//     ranks (embedded below), on random candidates whose densities are discrete, continuous, chained within the
//     comparison tolerance, past 1 or all equal;
//   - active_state_committed_bytes_all and active_state_committed_bytes against the one-object scan they replace;
//   - walk(), price_walk_pass() and project_pass_walk_plan() over seeded random manifests (partial and growing K/V,
//     data + scale planes in one step, sliced rows, write-backs, pageable staging, refusals: a duplicate key, a use
//     naming no object, a range past its object, a slice the object lacks), against a digest of their results
//     recorded before these fast paths (kWalkDigest; doubles rounded to float so a platform's last-bit differences
//     never count);
//   - UnifiedPlanner::plan at MoE scale: a generic 40-layer x 256-expert tree (models/common's builder, one object per
//     expert: ~10,300 manifest objects), a decode round and prompts of 4K, 16K and 32K rows: each plan ok and
//     deterministic, with its time printed.  `--dump FILE` writes each plan's digest; `--expect FILE` checks them
//     against such a file (from the same platform: these digests include every priced double).
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <unordered_map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/host_tier_allocator.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"
#include "core/plan/walk_projection.h"
#include "models/common/model_tree_builder.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::plan;
using flyx::test::check;
using interfaces::KvCache;
using interfaces::ManifestOrder;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::RecurrentState;
using interfaces::ResourceManifest;
using interfaces::WeightBlock;
using interfaces::WorkspaceOp;
namespace op_sizing = interfaces::op_sizing;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct MoeShape {
  int layers = 40;
  int experts = 256;
  int top_k = 8;
  int attention_every = 4;  // every 4th layer attention (K/V), the rest recurrent
  uint64_t expert_bytes_per_layer = 512 * kMiB;
};

// A generic hybrid MoE: embed, `layers` x (mixer + MoE of `experts` packed experts), head.
ModuleNode build_moe_tree(const MoeShape& sh, uint32_t seed) {
  models::common::ModelTreeBuilder tb;
  constexpr int H = 2048;
  op_sizing::GenericWorkspaceDims ws{};
  ws.hidden = H;
  ws.k_max = 4096;
  ws.proj = 8192;
  ws.act = 4096;
  ws.q = 16 * 256;
  ws.gdn_o = 32 * 128;
  ws.n_heads = 16;
  ws.head_dim = 256;
  ws.gdn_nk = 16;
  ws.gdn_nv = 32;
  ws.gdn_dk = 128;
  ws.gdn_dv = 128;
  ws.q8_parts = true;
  ws.has_global_attn = true;
  auto layer_ws = [ws](int rows, bool prefill) -> std::vector<WorkspaceOp> {
    const uint64_t b = op_sizing::generic_workspace_bytes(rows, ws, prefill);
    return {{"layer workspace", b, {{"layer workspace", b}}}};
  };
  std::mt19937 rng(seed);
  ModuleNode root = tb.make_node("moe_synth", ModuleKind::model);
  root.dims.hidden = H;
  root.children.push_back(tb.make_embed(H, 248320, 500 * kMiB, FLYX_DT_GGML_Q4_K, nullptr));
  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = H;
  for (int p = 0; p < sh.layers; ++p) {
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = H;
    const bool attn = (p % sh.attention_every) == sh.attention_every - 1;
    ModuleNode mixer = tb.make_node(lp + (attn ? ".attn" : ".gdn"), attn ? ModuleKind::attention : ModuleKind::gdn, p);
    mixer.dims.hidden = H;
    if (attn) {
      mixer.dims.n_heads = 16;
      mixer.dims.n_kv = 2;
      mixer.dims.head_dim = 256;
      KvCache kv{};
      kv.n_kv = 2;
      kv.head_dim = 256;
      models::common::ModelTreeBuilder::add_kv_states(mixer, kv, /*attach_rebuildable_draft_2bit=*/false);
    } else {
      mixer.dims.recurrent = true;
      mixer.dims.gdn_nk = 16;
      mixer.dims.gdn_nv = 32;
      mixer.dims.gdn_dk = 128;
      mixer.dims.gdn_dv = 128;
      mixer.dims.gdn_conv = 4;
    }
    WeightBlock mw;
    mw.name = lp + " mixer dense";
    mw.kind = ObjectKind::dense_weights;
    mw.bytes = 24 * kMiB;
    mixer.weights.push_back(std::move(mw));
    mixer.scratch_fn = layer_ws;
    ModuleNode moe = tb.make_node(lp + ".moe", ModuleKind::moe, p);
    moe.dims.hidden = H;
    moe.dims.inter = 512;
    moe.dims.n_experts = sh.experts;
    moe.dims.top_k = sh.top_k;
    moe.dims.expert_inter = 512;
    moe.dims.shared_inter = 512;
    WeightBlock fw;
    fw.name = lp + " FFN dense";
    fw.kind = ObjectKind::dense_weights;
    fw.bytes = 6 * kMiB;
    moe.weights.push_back(std::move(fw));
    std::vector<uint16_t> prior(size_t(sh.experts));
    for (auto& v : prior) v = uint16_t(rng() % 4096);
    tb.add_packed_experts(moe, p, lp, sh.experts, sh.top_k, sh.expert_bytes_per_layer, FLYX_DT_GGML_Q4_K,
                          std::span<const uint16_t>(prior));
    moe.scratch_fn = layer_ws;
    layer.children.push_back(std::move(mixer));
    layer.children.push_back(std::move(moe));
    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));
  root.children.push_back(tb.make_head(H, 248320, 500 * kMiB, /*tied=*/false, 0, true, FLYX_DT_GGML_Q6_K));
  return root;
}

HardwareSpeeds moe_speeds() {
  HardwareSpeeds s = HardwareSpeeds::conservative_defaults();
  s.pcie_h2d_bytes_per_ms = 25.0e6;
  s.pcie_d2h_bytes_per_ms = 25.0e6;
  s.stage_bytes_per_ms = 12.0e6;
  s.decode_copy_bytes_per_ms = 18.0e6;
  s.host_read_bytes_per_ms = 20.0e6;
  s.pcie_mapped_bytes_per_ms = 20.0e6;
  s.gpu_hbm_bytes_per_ms = 800.0e6;
  s.gpu_compute_flops_per_ms = 150.0e9;
  s.gemm_anchors = {ComputeAnchor{1, 2.0e9}, ComputeAnchor{64, 60.0e9}, ComputeAnchor{512, 140.0e9}};
  return s;
}

struct MoeRig {
  MoeShape shape;
  ModuleNode tree;
  HardwareSpeeds hw = moe_speeds();
  int builds = 0;
  double build_ms = 0.0;
  PlanRequest req;

  explicit MoeRig(const MoeShape& sh, uint32_t seed = 7) : shape(sh), tree(build_moe_tree(sh, seed)) {
    req.speeds = &hw;
    req.build_manifest = [this](const ManifestRequest& mr) {
      const double t0 = now_ms();
      interfaces::ManifestGenOptions opts;
      auto m = models::common::generate_tree_manifest(tree, mr, opts, nullptr, nullptr).manifest;
      build_ms += now_ms() - t0;
      ++builds;
      return m;
    };
    req.estimate_step_work = [](const ResourceManifest& m, int s, int rows, int64_t ctx) {
      (void)rows;
      return estimate_manifest_step_work(m, s, ctx);
    };
    req.state.budgets.device_bytes = 12 * kGiB;
    req.state.budgets.pinned_bytes = 10 * kGiB;
    req.state.budgets.ram_bytes = 28 * kGiB;
    req.state.max_prefill_rows = 16384;
    req.state.min_shape_rows = 512;
    req.work.max_ctx = 65536;
    req.work.session_id = 3;
    req.work.expert_group_size = 1;
    req.work.round_width = 0;
  }
  MoeRig(const MoeRig&) = delete;
  MoeRig& operator=(const MoeRig&) = delete;
};

uint64_t mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h;
}
uint64_t str_hash(const char* s) {
  uint64_t h = 0xcbf29ce484222325ull;
  if (s) {
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
      h ^= uint64_t(*p);
      h *= 0x100000001b3ull;
    }
  }
  return h;
}
uint64_t mixd(uint64_t h, double d) {
  uint64_t b;
  std::memcpy(&b, &d, sizeof(b));
  return mix(h, b);
}
uint64_t set_hash(const std::unordered_set<uint64_t>& s) {
  std::vector<uint64_t> v(s.begin(), s.end());
  std::sort(v.begin(), v.end());
  uint64_t h = v.size();
  for (uint64_t x : v) h = mix(h, x);
  return h;
}
uint64_t pieces_hash(uint64_t h, const std::vector<Piece>& ps) {
  h = mix(h, ps.size());
  for (const Piece& p : ps) h = mix(mix(mix(mix(h, uint64_t(p.object)), uint64_t(p.slice)), p.bytes), p.offset);
  return h;
}

// Every WalkResult field a caller reads.
uint64_t walk_hash(const WalkResult& r) {
  uint64_t h = mix(r.valid, str_hash(r.error));
  for (uint64_t v : {r.peak_bytes, r.resident_bytes, r.h2d_total, r.d2h_total, r.host_read_total,
                     r.host_bytes_ever_needed, r.host_peak_bytes, r.host_pageable_peak_bytes, r.pageable_bytes,
                     r.private_pageable_bytes, r.other_phase_host_bytes, r.stage_ring_bytes, r.stream_arena_bytes,
                     r.carried_prefill_bytes, r.peak_streamed_bytes, r.peak_transient_bytes,
                     r.arena_packing_waste_bytes, r.arena_peak_bytes, r.held_peak_bytes, r.pageable_stage_bytes,
                     r.vmm_map_calls_total, r.vmm_unmap_calls_total, r.vmm_access_calls_total,
                     r.vmm_mapped_granules_total, r.vmm_unmapped_granules_total, r.vmm_access_granules_total})
    h = mix(h, v);
  h = mix(mix(mix(mix(h, uint64_t(r.peak_step)), uint64_t(r.host_peak_step)), uint64_t(r.arena_peak_step)),
          uint64_t(r.held_peak_step));
  for (uint64_t v : r.host_peak_by_kind) h = mix(h, v);
  h = mixd(mixd(h, r.stage_ms_total), r.vmm_overhead_total_ms);
  h = pieces_hash(pieces_hash(h, r.stage_before_first), r.pull_before_first);
  h = mix(h, r.resident_spans.size());
  for (const Piece& p : r.resident_spans) h = mix(mix(mix(h, uint64_t(p.object)), p.bytes), p.offset);
  h = mix(h, r.gaps.size());
  for (const ReuseGap& g : r.gaps)
    h = mix(mix(mix(mix(mix(mix(h, uint64_t(g.piece.object)), g.piece.bytes), uint64_t(g.from)), uint64_t(g.to)),
                g.repull_h2d),
            g.repull_d2h);
  for (const StepWalk& w : r.steps) {
    for (uint64_t v : {w.resident_bytes, w.lent_bytes, w.streamed_bytes, w.prefetch_bytes, w.workspace_bytes,
                       w.live_bytes, w.arena_live_bytes, w.held_bytes, w.h2d_before, w.d2h_after, w.host_read_bytes,
                       w.streamed_padding_bytes, uint64_t(w.vmm_map_calls), uint64_t(w.vmm_unmap_calls),
                       uint64_t(w.vmm_access_calls), uint64_t(w.vmm_mapped_granules),
                       uint64_t(w.vmm_unmapped_granules), uint64_t(w.vmm_access_granules)})
      h = mix(h, v);
    h = mixd(mixd(h, w.stage_ms), w.vmm_overhead_ms);
    h = pieces_hash(h, w.stage);
    h = pieces_hash(h, w.pull_for_next);
    h = pieces_hash(h, w.allocate);
    h = pieces_hash(h, w.release);
    h = pieces_hash(h, w.write_back);
    h = pieces_hash(h, w.release_host);
  }
  return h;
}

uint64_t plan_hash(const UnifiedPlan& p) {
  uint64_t h = mix(p.ok, str_hash(p.error.c_str()));
  h = mix(mix(mix(h, p.layout_hash), uint64_t(p.phase)), p.kv_indexed);
  h = mix(mix(mix(mix(h, uint64_t(p.shape.rows)), uint64_t(p.shape.order)), uint64_t(p.shape.sub_rows)),
          uint64_t(p.shape.pass_rows));
  h = mix(mix(h, uint64_t(p.walk_plan.pull_ahead)), uint64_t(p.walk_plan.stage_ahead));
  for (Keep k : p.walk_plan.keep) h = mix(h, uint64_t(k));
  for (uint8_t v : p.walk_plan.hold_between_uses) h = mix(h, v);
  h = mix(h, walk_hash(p.walk_result));
  h = mix(h, p.layers.size());
  for (const LayerResidency2D& l : p.layers) {
    h = mix(mix(mix(mix(mix(h, uint64_t(l.physical_layer)), l.dense_on_device), uint64_t(l.resident_experts)),
                uint64_t(l.total_experts)),
            l.cold_on_cpu);
    for (int e : l.resident_expert_ids) h = mix(h, uint64_t(e));
    h = mix(h, 0xffff);
    for (int e : l.host_expert_ids) h = mix(h, uint64_t(e));
  }
  h = mix(h, set_hash(p.resident_keys));
  h = mix(h, set_hash(p.host_read_keys));
  h = mix(h, set_hash(p.host_compute_keys));
  h = mix(h, set_hash(p.off_gpu_keys));
  h = mixd(mixd(mixd(mixd(mixd(h, p.exec_ms), p.move_to_decode_ms), p.total_cost_ms), p.move_in_ms), p.move_in.ms);
  h = mix(h, p.held_peak_bytes);
  return h;
}

// A portable generator (the standard distributions differ between libraries, and the digest below must not).
struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  uint64_t below(uint64_t n) { return n ? next() % n : 0; }
  double unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
  bool pct(int p) { return below(100) < uint64_t(p); }
};

// ---- HostTierAllocator as it was before its sorts took integer ranks (the reference) ----

// clang-format off
PrefillTierResult ref_solve_prefill(const PrefillTierRequest& req) {
  PrefillTierResult out;
  out.is_pageable.assign(req.num_objects, 0);

  const uint64_t gran = std::max<uint64_t>(req.granule_bytes, 1ull);
  const int pa = std::max(req.pull_ahead, 1);

  std::vector<HostTierCandidate> eligible;
  eligible.reserve(req.candidates.size());
  std::vector<uint64_t> distinct_sizes;
  distinct_sizes.reserve(req.candidates.size());

  uint64_t must_pin_bytes = 0;
  for (HostTierCandidate c : req.candidates) {
    if (c.id < 0 || size_t(c.id) >= req.num_objects || c.logical_bytes == 0) continue;
    if (c.aligned_granule_bytes == 0) c.aligned_granule_bytes = HostTierAllocator::round_up_granule(c.logical_bytes, gran);
    if (c.access_bytes_per_pass == 0) c.access_bytes_per_pass = c.logical_bytes;
    if (c.must_be_pinned) {
      must_pin_bytes += c.logical_bytes;
      continue;
    }
    eligible.push_back(c);
    distinct_sizes.push_back(c.logical_bytes);
  }

  if (eligible.empty() || req.pinned_budget_bytes == 0) {
    out.feasible = true;
    for (const auto& c : eligible) {
      out.pinned_assigned_bytes += c.logical_bytes;
      out.total_pinned_benefit_ms += c.pinned_benefit_ms;
    }
    return out;
  }

  // Priority order for keeping streamed objects in Pinned when pinned RAM is scarce:
  //   (a) startup-critical objects (directly impact step 0 stall);
  //   (b) highest benefit density (pinned_benefit_ms / logical_bytes — captures pull_count and DDR5 relief);
  //   (c) highest access density (access_bytes_per_pass / logical_bytes);
  //   (d) larger byte size (fewer staging ops & lower ring fragmentation);
  //   (e) earlier first_use_step, then deterministic tie_key / id.
  std::vector<size_t> pin_order(eligible.size());
  for (size_t i = 0; i < eligible.size(); ++i) pin_order[i] = i;
  std::sort(pin_order.begin(), pin_order.end(), [&](size_t ia, size_t ib) {
    const auto& a = eligible[ia];
    const auto& b = eligible[ib];
    if (a.startup_critical != b.startup_critical) return a.startup_critical > b.startup_critical;
    const double da = a.pinned_benefit_ms / double(std::max<uint64_t>(a.logical_bytes, 1));
    const double db = b.pinned_benefit_ms / double(std::max<uint64_t>(b.logical_bytes, 1));
    if (std::fabs(da - db) > 1e-12 * std::max({1.0, da, db})) return da > db;
    const double ra = double(a.access_bytes_per_pass) / double(std::max<uint64_t>(a.logical_bytes, 1));
    const double rb = double(b.access_bytes_per_pass) / double(std::max<uint64_t>(b.logical_bytes, 1));
    if (std::fabs(ra - rb) > 1e-12 * std::max({1.0, ra, rb})) return ra > rb;
    if (a.logical_bytes != b.logical_bytes) return a.logical_bytes > b.logical_bytes;
    if (a.first_use_step != b.first_use_step) return a.first_use_step < b.first_use_step;
    if (a.tie_key != b.tie_key) return a.tie_key < b.tie_key;
    return a.id < b.id;
  });

  out.priority_order.reserve(pin_order.size());
  for (size_t idx : pin_order) out.priority_order.push_back(eligible[idx].id);

  if (req.locked_max_pageable_piece > 0) {
    distinct_sizes = {req.locked_max_pageable_piece};
  } else {
    std::sort(distinct_sizes.begin(), distinct_sizes.end());
    distinct_sizes.erase(std::unique(distinct_sizes.begin(), distinct_sizes.end()), distinct_sizes.end());
  }

  const uint64_t fixed_base = req.base_pinned_bytes + must_pin_bytes;

  bool have_best = false;
  uint64_t best_startup_pg = std::numeric_limits<uint64_t>::max();
  double best_benefit_ms = -1.0;
  uint64_t best_access_pg = std::numeric_limits<uint64_t>::max();
  uint64_t best_ring_bytes = std::numeric_limits<uint64_t>::max();

  for (uint64_t max_pg_piece : distinct_sizes) {
    const uint64_t ring_bytes =
        req.exact_ring_bytes_override > 0 ? req.exact_ring_bytes_override : (uint64_t(pa + 1) * max_pg_piece);
    uint64_t forced_pinned = 0;
    for (const auto& c : eligible) {
      if (c.logical_bytes > max_pg_piece) forced_pinned += c.logical_bytes;
    }
    if (fixed_base + ring_bytes + forced_pinned > req.pinned_budget_bytes) continue;

    uint64_t room = req.pinned_budget_bytes - fixed_base - ring_bytes - forced_pinned;
    std::vector<uint8_t> cand_pg(req.num_objects, 0);
    for (const auto& c : eligible) {
      if (c.logical_bytes <= max_pg_piece) cand_pg[size_t(c.id)] = 1;
    }
    for (size_t idx : pin_order) {
      const auto& c = eligible[idx];
      if (c.logical_bytes > max_pg_piece) continue;
      if (c.logical_bytes <= room) {
        cand_pg[size_t(c.id)] = 0;
        room -= c.logical_bytes;
      }
    }

    uint64_t startup_pg = 0;
    uint64_t access_pg = 0;
    uint64_t pinned_b = 0;
    uint64_t pageable_b = 0;
    double benefit_ms = 0.0;
    for (const auto& c : eligible) {
      if (cand_pg[size_t(c.id)]) {
        pageable_b += c.logical_bytes;
        if (c.startup_critical) startup_pg += c.logical_bytes;
        access_pg += c.access_bytes_per_pass;
      } else {
        pinned_b += c.logical_bytes;
        benefit_ms += c.pinned_benefit_ms;
      }
    }

    const bool better =
        !have_best || startup_pg < best_startup_pg ||
        (startup_pg == best_startup_pg &&
         (benefit_ms > best_benefit_ms + 1e-9 * std::max({1.0, benefit_ms, best_benefit_ms}) ||
          (std::fabs(benefit_ms - best_benefit_ms) <= 1e-9 * std::max({1.0, benefit_ms, best_benefit_ms}) &&
           (access_pg < best_access_pg || (access_pg == best_access_pg && ring_bytes < best_ring_bytes)))));
    if (better) {
      have_best = true;
      best_startup_pg = startup_pg;
      best_benefit_ms = benefit_ms;
      best_access_pg = access_pg;
      best_ring_bytes = ring_bytes;
      out.feasible = true;
      out.chosen_max_pageable_piece = max_pg_piece;
      out.estimated_ring_bytes = ring_bytes;
      out.pinned_assigned_bytes = pinned_b;
      out.pageable_assigned_bytes = pageable_b;
      out.startup_pageable_bytes = startup_pg;
      out.pageable_access_bytes = access_pg;
      out.total_pinned_benefit_ms = benefit_ms;
      out.is_pageable = std::move(cand_pg);
    }
  }

  return out;
}

DecodeTierResult ref_solve_decode(const DecodeTierRequest& req) {
  DecodeTierResult out;
  out.is_pageable.assign(req.num_objects, 0);

  const uint64_t gran = std::max<uint64_t>(req.granule_bytes, 1ull);
  std::unordered_map<int, uint64_t> group_max;
  group_max.reserve(req.arena_group_max_bytes.size());
  for (const auto& [g, max_b] : req.arena_group_max_bytes) {
    group_max[g] = HostTierAllocator::round_up_granule(max_b, gran);
  }

  std::vector<HostTierCandidate> list;
  list.reserve(req.candidates.size());
  uint64_t total_cand_logical = 0;
  for (HostTierCandidate c : req.candidates) {
    if (c.id < 0 || size_t(c.id) >= req.num_objects || c.logical_bytes == 0) continue;
    if (c.aligned_granule_bytes == 0) c.aligned_granule_bytes = HostTierAllocator::round_up_granule(c.logical_bytes, gran);
    list.push_back(c);
    total_cand_logical += c.logical_bytes;
  }

  // Fast path: when budget is unlimited or even conservative worst-case granule accounting fits completely in Pinned.
  struct GroupAcc {
    uint64_t logical = 0;
    uint64_t aligned_sum = 0;
    size_t count = 0;
  };
  auto group_physical_cost = [&](int g, const GroupAcc& acc) -> uint64_t {
    if (acc.count == 0) return 0;
    uint64_t est = 0;
    if (req.packed_boundary_granules_per_obj > 0 && g >= 0) {
      // Each scattered pinned object inside a packed 2 MiB arena spans ceil(logical/gran) granules plus up to
      // `packed_boundary_granules_per_obj` shared boundary granule, capped by the whole arena's physical size.
      est = acc.aligned_sum + uint64_t(acc.count) * req.packed_boundary_granules_per_obj * gran;
      const auto it = group_max.find(g);
      if (it != group_max.end() && it->second > 0) est = std::min(est, it->second);
    } else {
      est = acc.aligned_sum;
    }
    return est;
  };

  if (req.pinned_budget_bytes == 0) {
    out.all_fit_pinned = true;
    out.accounted_pinned_bytes = req.non_candidate_pinned_bytes + total_cand_logical;
    return out;
  }

  // Check if all candidates fit in Pinned together (no spill needed).
  {
    std::unordered_map<int, GroupAcc> all_groups;
    uint64_t all_non_group = 0;
    for (const auto& c : list) {
      if (c.arena_group >= 0) {
        auto& acc = all_groups[c.arena_group];
        acc.logical += c.logical_bytes;
        acc.aligned_sum += c.aligned_granule_bytes;
        ++acc.count;
      } else {
        all_non_group += c.aligned_granule_bytes;
      }
    }
    uint64_t all_cand_phys = all_non_group;
    for (const auto& [g, acc] : all_groups) {
      // When every candidate of a layer/group is pinned, contiguous packing uses round_up(logical, gran).
      const uint64_t packed = HostTierAllocator::round_up_granule(acc.logical, gran);
      const auto it = group_max.find(g);
      all_cand_phys += (it != group_max.end() && it->second > 0) ? std::min(packed, it->second) : packed;
    }
    if (req.non_candidate_pinned_bytes + all_cand_phys <= req.pinned_budget_bytes) {
      out.all_fit_pinned = true;
      out.accounted_pinned_bytes = req.non_candidate_pinned_bytes + all_cand_phys;
      return out;
    }
  }

  // Spill needed: sort hottest / highest benefit-per-byte first so the most valuable cold objects stay in direct-PCIe
  // Pinned RAM and the coldest spill to PageablePool.
  out.all_fit_pinned = false;
  std::sort(list.begin(), list.end(), [](const HostTierCandidate& a, const HostTierCandidate& b) {
    if (a.must_be_pinned != b.must_be_pinned) return a.must_be_pinned > b.must_be_pinned;
    const double da = a.pinned_benefit_ms / double(std::max<uint64_t>(a.logical_bytes, 1));
    const double db = b.pinned_benefit_ms / double(std::max<uint64_t>(b.logical_bytes, 1));
    if (std::fabs(da - db) > 1e-12 * std::max({1.0, da, db})) return da > db;
    if (a.tie_key != b.tie_key) return a.tie_key < b.tie_key;
    if (a.arena_group != b.arena_group) return a.arena_group < b.arena_group;
    return a.id < b.id;
  });

  std::unordered_map<int, GroupAcc> pinned_groups;
  uint64_t used_pinned = req.non_candidate_pinned_bytes;

  for (const auto& c : list) {
    uint64_t delta = 0;
    if (c.arena_group >= 0) {
      const GroupAcc before = pinned_groups[c.arena_group];
      GroupAcc after = before;
      after.logical += c.logical_bytes;
      after.aligned_sum += c.aligned_granule_bytes;
      ++after.count;
      const uint64_t cost_before = group_physical_cost(c.arena_group, before);
      const uint64_t cost_after = group_physical_cost(c.arena_group, after);
      delta = cost_after > cost_before ? (cost_after - cost_before) : 0;
      if (c.must_be_pinned || used_pinned + delta <= req.pinned_budget_bytes) {
        pinned_groups[c.arena_group] = after;
        used_pinned += delta;
        out.is_pageable[size_t(c.id)] = 0;
      } else {
        out.is_pageable[size_t(c.id)] = 1;
        out.spilled_logical_bytes += c.logical_bytes;
        ++out.spilled_count;
      }
    } else {
      delta = c.aligned_granule_bytes;
      if (c.must_be_pinned || used_pinned + delta <= req.pinned_budget_bytes) {
        used_pinned += delta;
        out.is_pageable[size_t(c.id)] = 0;
      } else {
        out.is_pageable[size_t(c.id)] = 1;
        out.spilled_logical_bytes += c.logical_bytes;
        ++out.spilled_count;
      }
    }
  }

  out.accounted_pinned_bytes = used_pinned;
  return out;
}
// clang-format on

bool same_prefill(const PrefillTierResult& a, const PrefillTierResult& b) {
  return a.feasible == b.feasible && a.chosen_max_pageable_piece == b.chosen_max_pageable_piece &&
         a.estimated_ring_bytes == b.estimated_ring_bytes && a.pinned_assigned_bytes == b.pinned_assigned_bytes &&
         a.pageable_assigned_bytes == b.pageable_assigned_bytes &&
         a.startup_pageable_bytes == b.startup_pageable_bytes && a.pageable_access_bytes == b.pageable_access_bytes &&
         a.total_pinned_benefit_ms == b.total_pinned_benefit_ms && a.priority_order == b.priority_order &&
         a.is_pageable == b.is_pageable;
}

bool same_decode(const DecodeTierResult& a, const DecodeTierResult& b) {
  return a.all_fit_pinned == b.all_fit_pinned && a.accounted_pinned_bytes == b.accounted_pinned_bytes &&
         a.spilled_logical_bytes == b.spilled_logical_bytes && a.spilled_count == b.spilled_count &&
         a.is_pageable == b.is_pageable;
}

// Densities (benefit per byte) the sorts compare with a 1e-12 tolerance: discrete classes (integer ranks apply),
// continuous values, chains of neighbours inside the tolerance (the comparison is not transitive: the comparator sort
// runs), values past 1 (a relative tolerance), all equal.
double tier_density(Rng& rng, int mode) {
  switch (mode) {
    case 0: return double(rng.below(6)) * 1.0e-7;
    case 1: return rng.unit() * 1.0e-7;
    case 2: return 1.0e-7 + double(rng.below(24)) * 0.9e-12;
    case 3: {
      const double base = 1.0e3 * double(1 + rng.below(4));
      const double jitter = rng.pct(50) ? double(rng.below(3)) * 1.0e-10 : 0.0;
      return base + jitter;
    }
    default: return 5.0e-8;
  }
}

std::vector<HostTierCandidate> tier_candidates(Rng& rng, size_t n_obj, size_t count, int mode, bool dup_ids,
                                               int group_mode) {
  std::vector<int> ids(n_obj);
  for (size_t i = 0; i < n_obj; ++i) ids[i] = int(i);
  for (size_t i = n_obj; i > 1; --i) std::swap(ids[i - 1], ids[size_t(rng.below(i))]);
  const uint64_t sizes[] = {0, 1 * kMiB, 2 * kMiB, 2 * kMiB, 6 * kMiB, 24 * kMiB};
  std::vector<HostTierCandidate> out;
  for (size_t i = 0; i < count; ++i) {
    HostTierCandidate c;
    c.id = dup_ids ? int(rng.below(n_obj + 2)) - 1 : ids[i % n_obj];
    c.logical_bytes = rng.pct(85) ? sizes[rng.below(6)] : 1 + rng.below(9 * kMiB);
    c.aligned_granule_bytes = rng.pct(50) ? 0 : HostTierAllocator::round_up_granule(c.logical_bytes, 2 * kMiB);
    const uint64_t pulls = rng.below(5);
    c.access_bytes_per_pass =
        mode == 1 ? c.logical_bytes * pulls + rng.below(c.logical_bytes + 1) : c.logical_bytes * pulls;
    c.pinned_benefit_ms = tier_density(rng, mode) * double(std::max<uint64_t>(c.logical_bytes, 1));
    c.must_be_pinned = rng.pct(10);
    c.startup_critical = rng.pct(20);
    c.first_use_step = int(rng.below(50)) - 1;
    c.tie_key = rng.pct(50) ? c.id : int(rng.below(64));
    switch (group_mode) {
      case 0: c.arena_group = rng.pct(30) ? -1 : int(rng.below(40)); break;
      case 1: c.arena_group = rng.pct(20) ? -3 : 70000 + int(rng.below(5)); break;  // past the direct table
      default: c.arena_group = -1; break;
    }
    out.push_back(c);
  }
  return out;
}

void test_host_tier_matches_reference() {
  Rng rng{0x9e3779b97f4a7c15ull};
  int prefill_same = 0, decode_same = 0, trials = 0;
  for (int trial = 0; trial < 600; ++trial) {
    const int mode = trial % 5;
    const size_t n_obj = 1 + size_t(rng.below(trial % 6 == 0 ? 3000 : 200));
    const size_t count = size_t(rng.below(n_obj + 1));
    const bool dup_ids = trial % 7 == 3;
    const std::vector<HostTierCandidate> cands = tier_candidates(rng, n_obj, count, mode, dup_ids, trial % 3);
    uint64_t total = 0;
    for (const auto& c : cands) total += c.logical_bytes;

    PrefillTierRequest pr;
    pr.num_objects = n_obj;
    pr.candidates = cands;
    pr.base_pinned_bytes = rng.below(64 * kMiB);
    pr.pinned_budget_bytes = rng.pct(10) ? 0 : rng.below(total + 128 * kMiB);
    pr.pull_ahead = int(rng.below(4));
    pr.granule_bytes = rng.pct(20) ? 4096 : 2 * kMiB;
    pr.exact_ring_bytes_override = rng.pct(25) ? rng.below(64 * kMiB) : 0;
    pr.locked_max_pageable_piece = rng.pct(25) ? (rng.pct(50) ? 2 * kMiB : 6 * kMiB) : 0;
    prefill_same += same_prefill(HostTierAllocator::solve_prefill(pr), ref_solve_prefill(pr)) ? 1 : 0;

    DecodeTierRequest dr;
    dr.num_objects = n_obj;
    dr.candidates = cands;
    dr.non_candidate_pinned_bytes = rng.below(64 * kMiB);
    dr.pinned_budget_bytes = rng.pct(10) ? 0 : rng.below(total + 64 * kMiB);
    dr.granule_bytes = rng.pct(20) ? 0 : 2 * kMiB;
    dr.packed_boundary_granules_per_obj = rng.below(3);
    for (int g = 0; g < 8; ++g) {
      const int group = (trial % 3 == 1) ? 70000 + int(rng.below(7)) - 1 : int(rng.below(48)) - 2;
      dr.arena_group_max_bytes.push_back({group, rng.pct(20) ? 0 : rng.below(512 * kMiB)});
    }
    decode_same += same_decode(HostTierAllocator::solve_decode(dr), ref_solve_decode(dr)) ? 1 : 0;
    ++trials;
  }
  check(prefill_same == trials, "solve_prefill matches the reference on every random request (" +
                                    std::to_string(prefill_same) + "/" + std::to_string(trials) + ")");
  check(decode_same == trials, "solve_decode matches the reference on every random request (" +
                                   std::to_string(decode_same) + "/" + std::to_string(trials) + ")");
}

// ---- active state bytes: the one-object scan as it was (the reference) ----

std::vector<std::pair<uint64_t, uint64_t>> ref_active_state_intervals(const ResourceManifest& manifest, int obj_id) {
  if (obj_id < 0 || size_t(obj_id) >= manifest.objects.size()) return {};
  const interfaces::ResourceObject& o = manifest.objects[size_t(obj_id)];
  const bool is_w = o.kind == ObjectKind::dense_weights || o.kind == ObjectKind::expert_group ||
                    o.kind == ObjectKind::embed_weights || o.kind == ObjectKind::head_weights ||
                    o.kind == ObjectKind::drafter_weights;
  if (!o.persistent || is_w || o.bytes == 0) return {};
  std::vector<std::pair<uint64_t, uint64_t>> raw;
  for (const auto& st : manifest.steps) {
    for (const auto& u : st.uses) {
      if (u.object != obj_id) continue;
      if (u.bytes > 0 && u.offset < o.bytes) raw.push_back({u.offset, std::min(o.bytes, u.offset + u.bytes)});
      if (uint8_t(u.access) & uint8_t(interfaces::Access::write)) {
        const uint64_t wb = u.write_bytes ? u.write_bytes : u.bytes;
        const uint64_t wo = (u.write_bytes == 0 && u.write_offset == 0) ? u.offset : u.write_offset;
        if (wb > 0 && wo < o.bytes) raw.push_back({wo, std::min(o.bytes, wo + wb)});
      }
    }
  }
  if (raw.empty()) return {};
  std::sort(raw.begin(), raw.end());
  std::vector<std::pair<uint64_t, uint64_t>> merged;
  for (const auto& iv : raw) {
    if (iv.second <= iv.first) continue;
    if (!merged.empty() && iv.first <= merged.back().second) {
      merged.back().second = std::max(merged.back().second, iv.second);
    } else {
      merged.push_back(iv);
    }
  }
  return merged;
}

uint64_t ref_active_state_committed_bytes(const ResourceManifest& manifest, int obj_id, uint64_t granule_bytes) {
  if (obj_id < 0 || size_t(obj_id) >= manifest.objects.size()) return 0;
  const interfaces::ResourceObject& o = manifest.objects[size_t(obj_id)];
  const auto ivs = ref_active_state_intervals(manifest, obj_id);
  if (ivs.empty()) return o.bytes;
  if (granule_bytes == 0 || o.bytes < granule_bytes) {
    uint64_t sum = 0;
    for (const auto& iv : ivs) sum += iv.second - iv.first;
    return std::min(o.bytes, sum);
  }
  std::vector<std::pair<uint64_t, uint64_t>> g_ivs;
  for (const auto& iv : ivs) {
    const uint64_t glo = (iv.first / granule_bytes) * granule_bytes;
    const uint64_t ghi = ((iv.second + granule_bytes - 1) / granule_bytes) * granule_bytes;
    if (!g_ivs.empty() && glo <= g_ivs.back().second) {
      g_ivs.back().second = std::max(g_ivs.back().second, ghi);
    } else {
      g_ivs.push_back({glo, ghi});
    }
  }
  uint64_t sum = 0;
  for (const auto& iv : g_ivs) sum += iv.second - iv.first;
  return std::min(o.bytes, sum);
}

void test_active_state_bytes_match_reference() {
  Rng rng{0x2545f4914f6cdd1dull};
  int mismatches = 0, compared = 0;
  const ObjectKind kinds[] = {ObjectKind::kv_exact,      ObjectKind::recurrent_state, ObjectKind::kv_draft,
                              ObjectKind::dense_weights, ObjectKind::expert_group,    ObjectKind::row_result};
  for (int trial = 0; trial < 300; ++trial) {
    ResourceManifest m;
    const int n_obj = 1 + int(rng.below(24));
    for (int i = 0; i < n_obj; ++i) {
      interfaces::ResourceObject o;
      o.kind = kinds[rng.below(6)];
      o.owner = {interfaces::OwnerKind::layer, int(rng.below(4))};
      o.part = i;
      o.persistent = rng.pct(75);
      if (rng.pct(10)) {
        o.bytes = 0;
      } else {
        const uint64_t mult = 1 + rng.below(64);
        const uint64_t unit = rng.pct(50) ? 4096 : 1000;
        o.bytes = mult * unit;
      }
      m.add_object(o);
    }
    const int n_steps = 1 + int(rng.below(12));
    for (int s = 0; s < n_steps; ++s) {
      interfaces::ResourceStep st;
      const int n_uses = int(rng.below(10));
      for (int k = 0; k < n_uses; ++k) {
        interfaces::StepUse u;
        u.object = rng.pct(95) ? int(rng.below(uint64_t(n_obj))) : n_obj + 3;
        const uint64_t cap = m.objects[size_t(std::min(u.object, n_obj - 1))].bytes + 8192;
        u.offset = rng.below(cap);
        u.bytes = rng.below(cap);
        u.access = rng.pct(40) ? interfaces::Access::read
                               : (rng.pct(50) ? interfaces::Access::write : interfaces::Access::read_write);
        if (rng.pct(50)) {
          u.write_bytes = rng.below(cap);
          u.write_offset = rng.below(cap);
        }
        st.uses.push_back(u);
      }
      m.steps.push_back(std::move(st));
    }
    for (const uint64_t gran : {uint64_t(0), uint64_t(1), uint64_t(4096), uint64_t(65536), uint64_t(2) * kMiB}) {
      const std::vector<uint64_t> all = active_state_committed_bytes_all(m, gran);
      if (all.size() != m.objects.size()) ++mismatches;
      for (int id = -1; id <= n_obj; ++id) {
        const uint64_t want = ref_active_state_committed_bytes(m, id, gran);
        if (active_state_committed_bytes(m, id, gran) != want) ++mismatches;
        if (id >= 0 && id < n_obj && all[size_t(id)] != want) ++mismatches;
        if (active_state_intervals(m, id) != ref_active_state_intervals(m, id)) ++mismatches;
        ++compared;
      }
    }
  }
  check(mismatches == 0, "active state intervals and committed bytes match the one-object scan (" +
                             std::to_string(mismatches) + " mismatches in " + std::to_string(compared) + ")");
}

// ---- walk, price_walk_pass and project_pass_walk_plan over random manifests: a digest recorded before ----

// The digest of test_walk_digest's results as walk(), price_walk_pass() and project_pass_walk_plan() returned them
// before their fast paths (intervals merged in place, flat per-object tables, per-slot ring reclaim, staged-piece
// chains); any change to what they return changes it.
constexpr uint64_t kWalkDigest = 0x19080c5c1327e2c4ull;

uint64_t mix_float(uint64_t h, double d) {
  const float f = float(d);  // a platform's last bit of a double never reaches the digest
  uint32_t b;
  std::memcpy(&b, &f, sizeof(b));
  return mix(h, b);
}

// Every WalkResult field (its doubles, prices of its integers, rounded to float).
uint64_t walk_int_hash(const WalkResult& r) {
  uint64_t h = mix(r.valid, str_hash(r.error));
  if (!r.valid) return h;
  for (uint64_t v : {r.peak_bytes, r.resident_bytes, r.h2d_total, r.d2h_total, r.host_read_total,
                     r.host_bytes_ever_needed, r.host_peak_bytes, r.host_pageable_peak_bytes, r.pageable_bytes,
                     r.private_pageable_bytes, r.other_phase_host_bytes, r.stage_ring_bytes, r.stream_arena_bytes,
                     r.carried_prefill_bytes, r.peak_streamed_bytes, r.peak_transient_bytes,
                     r.arena_packing_waste_bytes, r.arena_peak_bytes, r.held_peak_bytes, r.pageable_stage_bytes,
                     r.vmm_map_calls_total, r.vmm_unmap_calls_total, r.vmm_access_calls_total,
                     r.vmm_mapped_granules_total, r.vmm_unmapped_granules_total, r.vmm_access_granules_total})
    h = mix(h, v);
  h = mix(mix(mix(mix(h, uint64_t(r.peak_step)), uint64_t(r.host_peak_step)), uint64_t(r.arena_peak_step)),
          uint64_t(r.held_peak_step));
  for (uint64_t v : r.host_peak_by_kind) h = mix(h, v);
  h = mix_float(mix_float(h, r.stage_ms_total), r.vmm_overhead_total_ms);
  h = pieces_hash(pieces_hash(h, r.stage_before_first), r.pull_before_first);
  h = mix(h, r.resident_spans.size());
  for (const Piece& p : r.resident_spans) h = mix(mix(mix(h, uint64_t(p.object)), p.bytes), p.offset);
  h = mix(h, r.gaps.size());
  for (const ReuseGap& g : r.gaps)
    h = mix(mix(mix(mix(mix(mix(mix(h, uint64_t(g.piece.object)), g.piece.bytes), g.piece.offset), uint64_t(g.from)),
                    uint64_t(g.to)),
                g.repull_h2d),
            g.repull_d2h);
  for (const StepWalk& w : r.steps) {
    for (uint64_t v : {w.resident_bytes, w.lent_bytes, w.streamed_bytes, w.prefetch_bytes, w.workspace_bytes,
                       w.live_bytes, w.arena_live_bytes, w.held_bytes, w.h2d_before, w.d2h_after, w.host_read_bytes,
                       w.streamed_padding_bytes, uint64_t(w.vmm_map_calls), uint64_t(w.vmm_unmap_calls),
                       uint64_t(w.vmm_access_calls), uint64_t(w.vmm_mapped_granules),
                       uint64_t(w.vmm_unmapped_granules), uint64_t(w.vmm_access_granules), uint64_t(w.live.size())})
      h = mix(h, v);
    h = mix_float(mix_float(h, w.stage_ms), w.vmm_overhead_ms);
    for (const auto* list : {&w.stage, &w.pull_for_next, &w.allocate, &w.release, &w.write_back, &w.release_host})
      h = pieces_hash(h, *list);
  }
  return h;
}

uint64_t timing_hash(const PassTiming& t) {
  uint64_t h = mix(t.valid, str_hash(t.error.c_str()));
  if (!t.valid) return h;
  for (double v : {t.total_ms, t.compute_total_ms, t.exposed_transfer_total_ms, t.startup_stall_ms, t.h2d_total_ms,
                   t.d2h_total_ms, t.stage_total_ms, t.vmm_pass_total_ms, t.vmm_publish_ms, t.pass_ms,
                   t.decode_copy_back_ms, t.kv_reload_ms, t.transition_vmm_ms, t.ttft_ms, t.hosted_read_total_ms})
    h = mix_float(h, v);
  for (uint64_t v : {t.decode_only_weight_bytes, t.tail_overlapped_decode_bytes, t.non_overlappable_pinned_bytes,
                     t.non_overlappable_pageable_bytes, t.kv_reload_bytes, t.stage_bytes_total,
                     t.hosted_read_bytes_total})
    h = mix(h, v);
  for (const StepTiming& st : t.steps) {
    h = mix(h, uint64_t(st.step_index));
    for (double v : {st.compute_ms, st.h2d_ms, st.d2h_ms, st.stage_ms, st.vmm_ms, st.exposed_transfer_ms, st.step_ms,
                     st.comp_start_ms, st.comp_end_ms, st.pull_start_ms, st.pull_end_ms, st.stage_start_ms,
                     st.stage_end_ms, st.wb_end_ms, st.hosted_read_ms})
      h = mix_float(h, v);
  }
  return h;
}

uint64_t walk_plan_hash(uint64_t h, const WalkPlan& wp) {
  h = mix(mix(mix(h, uint64_t(wp.pull_ahead)), uint64_t(wp.stage_ahead)), wp.keep.size());
  for (Keep k : wp.keep) h = mix(h, uint64_t(k));
  for (const auto* v : {&wp.hold_between_uses, &wp.host_pageable, &wp.host_file_backed,
                        &wp.moves_off_device_in_other_phase, &wp.compute_target}) {
    h = mix(h, v->size());
    for (uint8_t x : *v) h = mix(h, x);
  }
  h = mix(h, wp.ownership.size());
  for (OwnershipPolicy o : wp.ownership) h = mix(h, uint64_t(o));
  h = mix(h, wp.host_tier.size());
  for (int8_t t : wp.host_tier) h = mix(h, uint64_t(uint8_t(t)));
  return h;
}

uint64_t projection_hash(const PassProjection& p) {
  uint64_t h = mix(mix(p.ok, str_hash(p.error.c_str())), uint64_t(p.source));
  h = mix(mix(mix(mix(mix(h, p.same_as_source), p.retiered), p.per_id_adopted), uint64_t(p.missing)),
          uint64_t(p.dropped));
  return walk_plan_hash(h, p.wp);
}

struct RandomCase {
  ResourceManifest m;
  WalkPlan wp;
  WalkOptions opt;
};

// A small manifest of every kind of use the walk treats apart: whole weights (some read twice in one step, some only
// partly), growing K/V (read the prefix, write the next rows; data and scale planes as two uses in one step, with
// prior host-valid bytes), recurrent state rewritten in place, sliced row results written then read, staging, graphs.
RandomCase random_case(Rng& rng) {
  RandomCase c;
  ResourceManifest& m = c.m;
  const int n_obj = 3 + int(rng.below(40));
  const ObjectKind kinds[] = {ObjectKind::dense_weights, ObjectKind::expert_group,    ObjectKind::expert_group,
                              ObjectKind::kv_exact,      ObjectKind::recurrent_state, ObjectKind::row_result,
                              ObjectKind::staging,       ObjectKind::graph,           ObjectKind::embed_weights};
  for (int i = 0; i < n_obj; ++i) {
    interfaces::ResourceObject o;
    o.kind = kinds[rng.below(9)];
    o.owner = {interfaces::OwnerKind::layer, int(rng.below(6))};
    o.part = i;
    o.persistent = o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state;
    // Sequence both draws explicitly so every compiler produces the same stream and recorded digest.
    const uint64_t unit = rng.pct(70) ? 65536 : 4096;
    const uint64_t mult = 1 + rng.below(32);
    o.bytes = mult * unit;
    o.slices = o.kind == ObjectKind::row_result ? 1 + int(rng.below(3)) : 1;
    o.expert_first = uint32_t(i);
    o.expert_count = o.kind == ObjectKind::expert_group ? 1 : 0;
    if (o.kind == ObjectKind::kv_exact && rng.pct(30)) o.prior_host_valid_bytes = rng.below(o.bytes + 1);
    m.add_object(o);
  }
  const int n_steps = 2 + int(rng.below(24));
  std::vector<uint64_t> kv_pos(size_t(n_obj), 0);
  for (int s = 0; s < n_steps; ++s) {
    interfaces::ResourceStep st;
    st.rows = 1 + int(rng.below(512));
    if (rng.pct(70)) st.workspace_ops.push_back({"ws", rng.below(8) * 65536, {}});
    const int n_uses = int(rng.below(uint64_t(std::min(n_obj, 12)) + 1));
    for (int k = 0; k < n_uses; ++k) {
      const int id = int(rng.below(uint64_t(n_obj)));
      const interfaces::ResourceObject& o = m.objects[size_t(id)];
      interfaces::StepUse u;
      u.object = id;
      switch (o.kind) {
        case ObjectKind::kv_exact: {
          // The data plane, then (sometimes) its scale plane in the object's top quarter: two uses of one step.
          const uint64_t plane = o.bytes / 4 * 3;
          const uint64_t room = plane - std::min(plane, kv_pos[size_t(id)]);
          const uint64_t grow = std::min<uint64_t>(room, 4096 * (1 + rng.below(4)));
          u.offset = 0;
          u.bytes = kv_pos[size_t(id)] + grow;
          u.access = u.bytes == 0 ? interfaces::Access::read : interfaces::Access::read_write;
          u.write_offset = kv_pos[size_t(id)];
          u.write_bytes = grow;
          kv_pos[size_t(id)] += grow;
          st.uses.push_back(u);
          if (rng.pct(40)) {
            interfaces::StepUse sc = u;
            sc.offset = plane;
            sc.bytes = std::min<uint64_t>(o.bytes - plane, 4096);
            sc.access = interfaces::Access::read_write;
            sc.write_offset = plane;
            sc.write_bytes = sc.bytes;
            st.uses.push_back(sc);
          }
          continue;
        }
        case ObjectKind::recurrent_state:
          u.bytes = o.bytes;
          u.access = interfaces::Access::read_write;
          break;
        case ObjectKind::row_result:
          u.slice = int(rng.below(uint64_t(o.slices)));
          u.bytes = o.bytes / uint64_t(o.slices);
          u.offset = uint64_t(u.slice) * u.bytes;
          u.access = rng.pct(50) ? interfaces::Access::write : interfaces::Access::read;
          break;
        default:
          u.bytes = o.bytes;
          u.access = interfaces::Access::read;
          if (rng.pct(15)) {  // a part of the weight
            u.offset = rng.below(o.bytes / 2);
            u.bytes = 1 + rng.below(o.bytes - u.offset);
          }
          if (rng.pct(10)) u.read_in_place_bytes = rng.below(u.bytes + 1);
          break;
      }
      st.uses.push_back(u);
      if (rng.pct(5)) st.uses.push_back(u);  // the same use twice in one step
    }
    m.steps.push_back(std::move(st));
  }
  // Refusals: a duplicate key, a use naming no object, a range past its object, a slice the object lacks.
  if (rng.pct(4) && n_obj > 1) m.objects[1].key = m.objects[0].key;
  if (rng.pct(3) && !m.steps.back().uses.empty()) m.steps.back().uses.back().object = n_obj + int(rng.below(3));
  if (rng.pct(3) && !m.steps.front().uses.empty()) m.steps.front().uses.front().offset += 1ull << 40;
  if (rng.pct(3) && !m.steps.front().uses.empty()) m.steps.front().uses.front().slice = 7;

  WalkPlan& wp = c.wp;
  wp.keep.resize(size_t(n_obj));
  const Keep keeps[] = {Keep::resident, Keep::streamed, Keep::streamed, Keep::lent, Keep::host_read};
  for (int i = 0; i < n_obj; ++i) {
    const ObjectKind k = m.objects[size_t(i)].kind;
    wp.keep[size_t(i)] = k == ObjectKind::graph     ? Keep::resident
                         : k == ObjectKind::staging ? Keep::lent
                                                    : keeps[rng.below(5)];
  }
  wp.pull_ahead = rng.pct(2) ? 0 : 1 + int(rng.below(3));
  wp.stage_ahead = int(rng.below(4));
  auto flags = [&](int p) {
    std::vector<uint8_t> f(static_cast<size_t>(n_obj), uint8_t(0));
    for (auto& x : f) x = rng.pct(p) ? 1 : 0;
    return f;
  };
  if (rng.pct(60)) wp.host_pageable = flags(40);
  if (rng.pct(30)) wp.hold_between_uses = flags(30);
  if (rng.pct(20)) wp.host_file_backed = flags(30);
  if (rng.pct(30)) wp.moves_off_device_in_other_phase = flags(30);
  if (rng.pct(40)) {
    wp.ownership.resize(size_t(n_obj));
    for (auto& o : wp.ownership)
      o = rng.pct(50) ? OwnershipPolicy::single_copy : OwnershipPolicy::keep_host_for_streaming;
  }
  if (rng.pct(20)) {
    wp.host_tier.resize(size_t(n_obj));
    for (auto& t : wp.host_tier)
      t = int8_t(rng.pct(50) ? FLYX_RES_HOST_UNSPECIFIED : (rng.pct(50) ? FLYX_RES_HOST_PINNED : FLYX_RES_HOST_PAGEABLE));
  }
  WalkOptions& opt = c.opt;
  opt.detail = rng.pct(15);
  opt.held_granule_bytes = rng.pct(50) ? 65536 : 2 * kMiB;
  if (rng.pct(40)) opt.vmm = VmmCostModel{opt.held_granule_bytes, 0.01, 0.02, 0.003};
  opt.stage_bw_bytes_per_ms = rng.pct(50) ? 12.0e6 : 0.0;
  opt.include_lent_in_arena = rng.pct(30);
  opt.include_workspace_in_arena = rng.pct(80);
  opt.carried_prefill_bytes = rng.pct(20) ? rng.below(4 * kMiB) : 0;
  return c;
}

void test_walk_digest() {
  Rng rng{0x7f4a7c159e3779b9ull};
  uint64_t digest = 0;
  int valid_walks = 0, priced = 0, projected = 0;
  constexpr int kCases = 1500;
  for (int i = 0; i < kCases; ++i) {
    RandomCase c = random_case(rng);
    const WalkResult wr = walk(c.m, c.wp, c.opt);
    digest = mix(digest, walk_int_hash(wr));
    if (!wr.valid) continue;
    ++valid_walks;

    PrefillStepSpeeds sp;
    sp.step_compute_ms.resize(c.m.steps.size());
    for (double& ms : sp.step_compute_ms) ms = double(1 + rng.below(4000)) / 1024.0;
    sp.pcie_h2d_bytes_per_ms = 25.0e6;
    sp.pcie_d2h_bytes_per_ms = rng.pct(50) ? 20.0e6 : 0.0;
    sp.stage_bytes_per_ms = 12.0e6;
    sp.pcie_mapped_bytes_per_ms = rng.pct(50) ? 18.0e6 : 0.0;
    sp.host_ddr_bytes_per_ms = rng.pct(30) ? 30.0e6 : 0.0;
    std::vector<uint8_t> decode_resident(c.m.objects.size());
    for (auto& x : decode_resident) x = rng.pct(40) ? 1 : 0;
    DecodeTransitionContext trans;
    trans.decode_resident_in_other_phase = decode_resident;
    trans.decode_held_peak_bytes = rng.below(64 * kMiB);
    const PassTiming t = price_walk_pass(c.m, c.wp, wr, sp, rng.pct(50) ? &trans : nullptr);
    digest = mix(digest, timing_hash(t));
    priced += t.valid ? 1 : 0;

    // The same decisions on a target that lacks some objects and adds others (by key), then by key sets alone.
    ResourceManifest target;
    for (const auto& o : c.m.objects) {
      if (rng.pct(85)) target.add_object(o);
    }
    for (int extra = int(rng.below(3)); extra > 0; --extra) {
      interfaces::ResourceObject o;
      o.kind = ObjectKind::row_result;
      o.owner = {interfaces::OwnerKind::layer, 9};
      o.part = 1000 + extra;
      o.bytes = 65536;
      target.add_object(o);
    }
    std::unordered_set<uint64_t> resident, host_read, host_compute, off_gpu, pinned, fixed_pg;
    for (size_t id = 0; id < c.m.objects.size(); ++id) {
      const uint64_t k = c.m.objects[id].key;
      if (c.wp.keep[id] == Keep::resident) resident.insert(k);
      if (c.wp.keep[id] == Keep::host_read) host_read.insert(k);
      if (c.wp.keep[id] == Keep::host_read && rng.pct(30)) host_compute.insert(k);
      if (c.wp.keep[id] == Keep::streamed || c.wp.keep[id] == Keep::host_read) off_gpu.insert(k);
      if (rng.pct(20)) pinned.insert(k);
      if (rng.pct(20)) fixed_pg.insert(k);
    }
    HostTierFacts facts;
    facts.session_pinned_keys = &pinned;
    facts.other_phase_off_gpu_keys = &off_gpu;
    facts.fixed = rng.pct(30);
    facts.fixed_pageable_keys = &fixed_pg;
    WalkSource src;
    src.phase = int(rng.below(2));
    src.walk_plan = &c.wp;
    src.manifest = &c.m;
    src.resident_keys = &resident;
    src.host_read_keys = &host_read;
    src.host_compute_keys = &host_compute;
    src.off_gpu_keys = &off_gpu;
    WalkPlan cleared = c.wp;
    if (rng.pct(20)) {
      cleared.keep.clear();
      src.walk_plan = &cleared;
    }
    digest = mix(digest, projection_hash(project_pass_walk_plan(src, target, rng.pct(30), facts)));
    src.walk_plan = &c.wp;
    src.manifest = nullptr;
    digest = mix(digest, projection_hash(project_pass_walk_plan(src, target, rng.pct(30), facts)));
    ++projected;
  }
  std::printf("walk digest over %d random manifests: %016" PRIx64 " (%d walked, %d priced, %d projected)\n", kCases,
              digest, valid_walks, priced, projected);
  check(valid_walks > kCases / 4 && priced > kCases / 8, "the random manifests mostly walk and price");
  check(digest == kWalkDigest, "walk / price_walk_pass / project_pass_walk_plan results equal the recorded digest");
}

struct Timed {
  UnifiedPlan plan;
  double ms = 0.0;
};

Timed timed_plan(MoeRig& rig, int rows, bool decode) {
  UnifiedPlanner planner;
  PlanRequest req = rig.req;
  req.work.rows = rows;
  req.work.pos_begin = 0;
  req.work.is_decode_round = decode;
  if (decode) req.work.pos_begin = 4096;
  Timed t;
  const double t0 = now_ms();
  t.plan = decode ? planner.solve_decode_layout(req, req.work.post_ctx(), /*use_cache=*/false) : planner.plan(req);
  t.ms = now_ms() - t0;
  return t;
}

void test_moe_scale(FILE* dump, const std::map<std::string, uint64_t>* expect) {
  MoeShape sh;
  MoeRig rig(sh);
  const int reps = std::getenv("FLYX_PLAN_BENCH_REPS") ? std::atoi(std::getenv("FLYX_PLAN_BENCH_REPS")) : 1;
  std::printf("MoE scale: %d layers x %d experts\n", sh.layers, sh.experts);
  struct Case {
    const char* name;
    int rows;
    bool decode;
  };
  for (const Case c : {Case{"decode", 1, true}, Case{"4K", 4096, false}, Case{"16K", 16384, false},
                       Case{"32K", 32768, false}}) {
    double best = 1e300, build = 0.0;
    uint64_t h = 0;
    UnifiedPlan first;
    for (int r = 0; r < std::max(reps, 1); ++r) {
      rig.build_ms = 0.0;
      rig.builds = 0;
      Timed t = timed_plan(rig, c.rows, c.decode);
      const uint64_t ph = plan_hash(t.plan);
      if (r == 0) {
        h = ph;
        first = t.plan;
      } else {
        check(ph == h, std::string(c.name) + ": plan() is deterministic across runs");
      }
      if (t.ms < best) {
        best = t.ms;
        build = rig.build_ms;
      }
    }
    check(first.ok, std::string(c.name) + ": plan ok: " + first.error);
    std::printf("  %-6s plan %8.2f ms (manifest builds %7.2f ms, planner %8.2f ms) objects %zu steps %zu "
                "hash %016" PRIx64 " total %.4f ms\n",
                c.name, best, build, best - build, first.manifest ? first.manifest->objects.size() : size_t(0),
                first.walk_result.steps.size(), h, first.total_cost_ms);
    if (dump) std::fprintf(dump, "%s %016" PRIx64 "\n", c.name, h);
    if (expect) {
      const auto it = expect->find(c.name);
      check(it != expect->end() && it->second == h, std::string(c.name) + ": plan digest matches the --expect file");
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  FILE* dump = nullptr;
  std::map<std::string, uint64_t> expect;
  bool have_expect = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::strcmp(argv[i], "--dump") == 0) dump = std::fopen(argv[i + 1], "w");
    if (std::strcmp(argv[i], "--expect") == 0) {
      std::ifstream in(argv[i + 1]);
      std::string name, hex;
      while (in >> name >> hex) expect[name] = std::stoull(hex, nullptr, 16);
      have_expect = true;
      check(!expect.empty(), "--expect names a file of digests");
    }
  }
  test_host_tier_matches_reference();
  test_active_state_bytes_match_reference();
  test_walk_digest();
  test_moe_scale(dump, have_expect ? &expect : nullptr);
  if (dump) std::fclose(dump);
  return flyx::test::finish("unified_planner_test");
}
