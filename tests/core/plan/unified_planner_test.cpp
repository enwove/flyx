// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The planner's CPU fast paths (pure CPU):
//   - WalkIndex's state spans and committed bytes against a scan of the steps for one object;
//   - walk(), price_walk_pass() and project_pass_walk_plan() over seeded random manifests (partial and growing K/V,
//     data + scale planes in one step, sliced rows, write-backs, pageable staging, refusals: a duplicate key, a use
//     naming no object, a range past its object, a slice the object lacks), against a digest of their results
//     recorded before these fast paths (kWalkDigest; doubles rounded to float so a platform's last-bit differences
//     never count);
//   - holds_all_of over hand-made layouts: rounds of other rows alike, a weight held where the other reads it in place,
//     run otherwise off the device, its host copy or the cold experts' split otherwise, its rounds' own graphs captured
//     in one alone;
//   - the settled decode layout (UnifiedPlanner::SettledLayout): each reuse against the plan a planner without it
//     solves, and each request it leaves to the solve (another budget, host tier, low-bit or native K/V placement);
//   - UnifiedPlanner::plan at MoE scale: a generic 40-layer x 256-expert tree (models/common's builder, one object per
//     expert: ~10,300 manifest objects), a decode round and prompts of 89 (stay-home), 4K, 16K and 32K rows: each plan ok and
//     deterministic, the same to the bit with its quotes on 4 threads, with its time printed.  `--dump FILE` writes
//     each plan's digest; `--expect FILE` checks them against such a file (from the same platform: these digests
//     include every priced double);
//   - the pass manifests of a long prompt built on threads: the plan one thread gives, each manifest built once;
//   - a layer-major winner quoted against the best pass-major shape: work every layer step repeats on each sub-pass
//     turns the choice to the pass-major shape, which quotes lower;
//   - the objective (reply_objective): whose weight holds, a request's or the load's, its kind's or one given; the
//     queue's wait counted for every kind but batch; the kinds' names; what a reply costs under it;
//   - a decode layout's round prices and rates (price_layout_rounds, layout_rate) on a hand-made layout: a plain
//     round, a block drafter's and a sequential drafter's, lookup rounds, the waiting context weights by the rows a
//     read serves, the draft part in host memory, a drafter's own experts, the target's share by the expert heat,
//     the CPU's MLP fits and the cache layers, the least prices, sessions together with and without a shared launch
//     and in rounds wider than a launch, no rounds, and a mix of decoded rounds at a layout's prices; a decoded
//     token's price on the layout's round plans (layout_token_price);
//   - the rounds a load's decode layouts are solved for (workload_prior, class_round), each draft share's against its
//     round written out, and their stamp; the decode layouts prepared for a workload
//     (UnifiedPlanner::prepare_decode_layouts) against the two-layout rule written out: the solves and the planner's
//     cache, the prices, the moves and the layout decoding starts in; prepared layouts' rates and the start
//     (prepared_rates, fastest_layout, start_layout) on hand-made prices; a load's layouts
//     (UnifiedPlanner::prepare_load_layouts), the one entered handed over, and both priced once it is published
//     (price_published_layouts); the sessions decoding together weighed on such a load (weigh_decode_layouts), its two
//     layouts weighed beside them and prepared again by the move; the workload a load measures: a room for its prompt
//     passes prepared, entered and left, a round's width solved with the entered placement kept and taken by it at a
//     later home, what the bound launch keeps untouched by a preparation, a pass quoted within the context, a context
//     that does not fit beside a room solved without it, the passes weighed, and the next load from the prior;
//   - the room a decode layout leaves a prompt pass: the budget a stamped room leaves (decode_home_budgets), a round's
//     launches, the pass's low zone (pass_footprint, low_zone_bytes), what its bytes cost a reply (pass_charge), the
//     shed (pass_room_shed), a layout's quote (quote_pass_room) and the one-layout rule (serves_alone) against numbers
//     written out; the layouts prepared for a workload that states a pass against the rule written out, those of the
//     prior the same at every first-output weight, and a prompt planned against a cut home.
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <unordered_map>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/op_sizing.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/prompt_touch.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/unified_planner.h"
#include "core/plan/walk_index.h"
#include "core/plan/walk_projection.h"
#include "models/common/model_tree_builder.h"
#include "tests/common/check.h"
#include "tests/common/layer_workspaces.h"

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
constexpr uint64_t kDenseBlockBytes = 24 * kMiB;  // a mixer's dense weights

ModuleNode build_moe_tree(const MoeShape& sh, uint32_t seed) {
  models::common::ModelTreeBuilder tb;
  constexpr int H = 2048;
  std::mt19937 rng(seed);
  ModuleNode root = tb.make_node("moe_synth", ModuleKind::model);
  root.dims.hidden = H;
  root.children.push_back(tb.make_embed(H, 248320, 500 * kMiB));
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
      KvCache kv{};
      kv.n_kv = 2;
      kv.head_dim = 256;
      models::common::ModelTreeBuilder::add_kv_states(mixer, kv, /*attach_rebuildable_draft_2bit=*/false);
    }
    WeightBlock mw;
    mw.name = lp + " mixer dense";
    mw.kind = ObjectKind::dense_weights;
    mw.bytes = kDenseBlockBytes;
    mixer.weights.push_back(std::move(mw));
    ModuleNode moe = tb.make_node(lp + ".moe", ModuleKind::moe, p);
    moe.dims.hidden = H;
    moe.dims.n_experts = sh.experts;
    moe.dims.top_k = sh.top_k;
    WeightBlock fw;
    fw.name = lp + " FFN dense";
    fw.kind = ObjectKind::dense_weights;
    fw.bytes = 6 * kMiB;
    moe.weights.push_back(std::move(fw));
    std::vector<uint16_t> prior(size_t(sh.experts));
    for (auto& v : prior) v = uint16_t(rng() % 4096);
    tb.add_packed_experts(moe, p, lp, sh.experts, sh.top_k, sh.expert_bytes_per_layer, FLYX_DT_GGML_Q4_K,
                          std::span<const uint16_t>(prior));
    layer.children.push_back(std::move(mixer));
    layer.children.push_back(std::move(moe));
    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));
  root.children.push_back(tb.make_head(H, 248320, 500 * kMiB, /*tied=*/false));
  return root;
}

HardwareSpeeds moe_speeds() {
  HardwareSpeeds s = HardwareSpeeds::conservative_defaults();
  s.pcie_h2d_bytes_per_ms = 25.0e6;
  s.pcie_d2h_bytes_per_ms = 25.0e6;
  s.stage_bytes_per_ms = 12.0e6;
  s.decode_copy_bytes_per_ms = 18.0e6;
  s.host_read_bytes_per_ms = 20.0e6;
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
  int draft_pick_rows = 0;  // ManifestGenOptions::draft_pick_rows
  PlanRequest req;

  ResourceManifest manifest(const ManifestRequest& mr) const {
    interfaces::ManifestGenOptions opts;
    opts.draft_pick_rows = draft_pick_rows;
    ResourceManifest m = models::common::generate_tree_manifest(tree, mr, opts).manifest;
    test::state_layer_workspaces(&m, 24 * kMiB, 128 * 1024);
    return m;
  }

  explicit MoeRig(const MoeShape& sh, uint32_t seed = 7) : shape(sh), tree(build_moe_tree(sh, seed)) {
    req.speeds = &hw;
    req.build_manifest = [this](const ManifestRequest& mr) {
      const double t0 = now_ms();
      auto m = manifest(mr);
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
uint64_t set_hash(const flyx::plan::KeySet& s) {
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
    const WalkIndex index(m);
    for (int id = 0; id < n_obj; ++id) {
      const auto spans = index.state_spans(size_t(id));
      if (std::vector<ByteSpan>(spans.begin(), spans.end()) != ref_active_state_intervals(m, id)) ++mismatches;
      for (const uint64_t gran : {uint64_t(0), uint64_t(1), uint64_t(4096), uint64_t(65536), uint64_t(2) * kMiB}) {
        if (index.committed_bytes(size_t(id), gran) != ref_active_state_committed_bytes(m, id, gran)) ++mismatches;
        ++compared;
      }
    }
  }
  check(mismatches == 0, "a WalkIndex's state spans and committed bytes match the one-object scan (" +
                             std::to_string(mismatches) + " mismatches in " + std::to_string(compared) + ")");
}

// ---- walk, price_walk_pass and project_pass_walk_plan over random manifests: a digest recorded before ----

// The digest of test_walk_digest's results, what walk(), price_walk_pass() and project_pass_walk_plan() return over its
// random manifests: their fast paths (intervals merged in place, flat per-object tables, per-slot ring reclaim,
// staged-piece chains) leave it as it is, and any change to what they return changes it.  Among those results, a
// detailed walk of a manifest broken in two ways names a missing object before a bad range, and a weight kept off the
// device counts its host copy whether a step pulls it or none does.
constexpr uint64_t kWalkDigest = 0x71fa7fc2fa1a516full;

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
    const bool state = o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state;
    o.owner = {state ? interfaces::OwnerKind::visit : interfaces::OwnerKind::layer, int(rng.below(6))};  // paged state
    o.part = i;
    o.persistent = o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state;
    // Sequence both draws explicitly so every compiler produces the same stream and recorded digest.
    const uint64_t unit = rng.pct(70) ? 65536 : 4096;
    const uint64_t mult = 1 + rng.below(32);
    o.bytes = mult * unit;
    o.slices = o.kind == ObjectKind::row_result ? 1 + int(rng.below(3)) : 1;
    o.expert_first = uint32_t(i);
    o.expert_count = o.kind == ObjectKind::expert_group ? 1 : 0;
    if (o.kind == ObjectKind::kv_exact && rng.pct(30)) {
      const uint64_t valid = rng.below(o.bytes + 1);
      if (valid > 0) o.prior_host_valid = {{0, valid}};
    }
    m.add_object(o);
  }
  const int n_steps = 2 + int(rng.below(24));
  std::vector<uint64_t> kv_pos(size_t(n_obj), 0);
  for (int s = 0; s < n_steps; ++s) {
    interfaces::ResourceStep st;
    st.rows = 1 + int(rng.below(512));
    if (rng.pct(70)) st.workspace_bytes = rng.below(8) * 65536;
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
    // A stated tier and the flag agree, as every writer of a plan leaves them.
    wp.host_pageable.resize(size_t(n_obj));
    for (size_t id = 0; id < wp.host_tier.size(); ++id)
      if (wp.host_tier[id] != int8_t(FLYX_RES_HOST_UNSPECIFIED))
        wp.host_pageable[id] = wp.host_tier[id] == int8_t(FLYX_RES_HOST_PAGEABLE);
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
    sp.host_read_bytes_per_ms = rng.pct(50) ? 18.0e6 : 0.0;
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
    flyx::plan::KeySet resident, host_read, host_compute, off_gpu, pinned, fixed_pg;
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

Timed timed_plan(MoeRig& rig, int rows, bool decode, uint64_t prefill_shave = 0, int quote_threads = 1) {
  UnifiedPlanner planner;
  PlanRequest req = rig.req;
  req.quote_threads = quote_threads;
  if (prefill_shave) {
    // The decode layout fills its own budget; the prompt's budget is smaller, so the stay-at-home layout must trim.
    req.state.decode_budgets = req.state.budgets;
    req.state.budgets.device_bytes -= prefill_shave;
  }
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
    uint64_t shave = 0;
  };
  for (const Case c : {Case{"decode", 1, true}, Case{"89", 89, false},
                       Case{"89trim", 89, false, 640 * kMiB}, Case{"4K", 4096, false},
                       Case{"16K", 16384, false}, Case{"32K", 32768, false}}) {
    double best = 1e300, build = 0.0;
    uint64_t h = 0;
    UnifiedPlan first;
    for (int r = 0; r < std::max(reps, 1); ++r) {
      rig.build_ms = 0.0;
      rig.builds = 0;
      Timed t = timed_plan(rig, c.rows, c.decode, c.shave);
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
    check(plan_hash(timed_plan(rig, c.rows, c.decode, c.shave, /*quote_threads=*/4).plan) == h,
          std::string(c.name) + ": quotes on 4 threads give the same plan to the bit");
    std::printf("  %-6s plan %8.2f ms (manifest builds %7.2f ms, planner %8.2f ms) objects %zu steps %zu "
                "hash %016" PRIx64 " total %.4f ms walks %zu (depth probe %zu) shape %s/%d/%d d%d/%d\n",
                c.name, best, build, best - build, first.manifest ? first.manifest->objects.size() : size_t(0),
                first.walk_result.steps.size(), h, first.total_cost_ms, first.prefill_solver_walks_evaluated,
                first.prefill_depth_probe_walks, first.shape.order == ManifestOrder::layer_by_layer ? "lbl" : "pbp",
                first.shape.pass_rows, first.shape.sub_rows, first.walk_plan.pull_ahead, first.walk_plan.stage_ahead);
    if (dump) std::fprintf(dump, "%s %016" PRIx64 "\n", c.name, h);
    if (expect) {
      const auto it = expect->find(c.name);
      check(it != expect->end() && it->second == h, std::string(c.name) + ": plan digest matches the --expect file");
    }
  }
}

// A prompt of eight passes: its pass manifests built on four threads and its quotes on them give the plan one thread
// gives.
void test_pass_manifests_on_threads() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  MoeRig rig(sh);
  rig.req.work.max_ctx = 8 * 16384 + 4096;
  const auto solve = [&](int threads, int* builds) {
    UnifiedPlanner planner;
    PlanRequest req = rig.req;
    req.work.rows = 8 * 16384;
    req.work.pos_begin = 0;
    req.work.is_decode_round = false;
    std::atomic<int> built{0};
    req.quote_threads = threads;
    req.build_manifest = [&](const ManifestRequest& mr) {
      ++built;
      return rig.manifest(mr);
    };
    const UnifiedPlan p = planner.plan(req);
    check(p.ok, "eight passes: plan ok: " + p.error);
    *builds = built;
    return plan_hash(p);
  };
  int serial = 0, threaded = 0;
  const uint64_t one = solve(1, &serial), four = solve(4, &threaded);
  check(one == four, "eight passes: manifests built on threads give the same plan to the bit");
  check(threaded == serial, "eight passes: every manifest built once: " + std::to_string(threaded) + " of " +
                                std::to_string(serial));
}

// A 128K prompt on the MoE rig, whose 20 GiB of experts stream through a 12 GiB device, over a link a tenth as fast
// (2.5 GB/s: there each trip over the streamed weights costs more than the pass's compute hides; at the rig's own
// 25 GB/s the attention's compute hides them and every width costs about the same) with kernels of 4,096 rows (a
// session's K/V geometry may cap them so): its layer-major passes hold as many sub-passes as their rows need, so it
// streams its weights fewer times than passes of 8 sub-passes (32K rows, 4 trips) would.
void test_long_prompt_layer_major() {
  constexpr int kRows = 131072, kKernel = 4096;
  MoeShape sh;
  MoeRig rig(sh);
  for (double* rate : {&rig.hw.pcie_h2d_bytes_per_ms, &rig.hw.pcie_d2h_bytes_per_ms, &rig.hw.stage_bytes_per_ms,
                       &rig.hw.decode_copy_bytes_per_ms, &rig.hw.host_read_bytes_per_ms})
    *rate *= 0.1;
  rig.req.state.max_prefill_rows = kKernel;
  rig.req.work.max_ctx = kRows + 4096;
  UnifiedPlanner planner;
  PlanRequest req = rig.req;
  req.work.rows = kRows;
  req.work.pos_begin = 0;
  req.work.is_decode_round = false;
  const double t0 = now_ms();
  const UnifiedPlan p = planner.plan(req);
  const double ms = now_ms() - t0;
  check(p.ok, "128K prompt: plan ok: " + p.error);
  const int pass = p.shape.pass_rows > 0 && p.shape.pass_rows < kRows ? p.shape.pass_rows : kRows;
  const bool layered = p.shape.order == ManifestOrder::layer_by_layer && p.shape.sub_rows > 0 && p.shape.sub_rows < pass;
  const int slices = layered ? (pass + p.shape.sub_rows - 1) / p.shape.sub_rows : 1;
  const int trips = (kRows + pass - 1) / pass;
  std::printf("  128K prompt: plan %.2f ms (manifest builds %d, %.2f ms), shape %s pass %d sub %d: %d sub-passes, %d "
              "trips over the weights, total %.1f ms\n",
              ms, rig.builds, rig.build_ms, layered ? "lbl" : "pbp", pass, p.shape.sub_rows, slices, trips,
              p.total_cost_ms);
  check(layered && slices > 8 && p.shape.sub_rows <= kKernel,
        "128K prompt: a layer-major pass of more than 8 sub-passes of at most 4,096 rows (" + std::to_string(slices) +
            ")");
  check(trips < 4, "128K prompt: fewer trips over the streamed weights than passes of 8 sub-passes take (" +
                       std::to_string(trips) + " < 4)");
}

// The width ranking prices a layer-major pass by its kernel width and its sub-passes' weight reads.  Work a layer step
// does whatever its rows (here a fixed amount every layer step computes, as a drafter's context or an in-place read of
// a cold weight repeats on each sub-pass) only the quote sees.  With the host links at a twentieth and every host copy
// pinned, a 16K prompt quotes lowest layer-major (sub-passes of 2,048 rows) and stays so; with that work the ranking
// still quotes a layer-major shape first, which now quotes above the whole-prompt pass: the planner takes the
// pass-major shape.
void test_layer_major_winner_against_pass_major() {
  constexpr int kRows = 16384;
  constexpr double kStepFlops = 1.0e12;  // ~7 ms a layer step at the rig's 140 TFLOP/s
  MoeShape sh;
  MoeRig rig(sh);
  for (double* rate : {&rig.hw.pcie_h2d_bytes_per_ms, &rig.hw.pcie_d2h_bytes_per_ms, &rig.hw.stage_bytes_per_ms,
                       &rig.hw.decode_copy_bytes_per_ms, &rig.hw.host_read_bytes_per_ms})
    *rate *= 0.05;
  const auto plan_with = [&](double step_flops, std::vector<ShapeCandidateSummary>* trace) {
    PlanRequest req = rig.req;
    req.work.rows = kRows;
    req.work.pos_begin = 0;
    req.work.is_decode_round = false;
    req.estimate_step_work = [step_flops](const ResourceManifest& m, int s, int, int64_t ctx) {
      StepWorkEstimate w = estimate_manifest_step_work(m, s, ctx);
      if (m.steps[size_t(s)].kind == interfaces::StepKind::layer) w.compute_flops += step_flops;
      return w;
    };
    req.evaluated_shapes = trace;
    UnifiedPlanner planner;
    return planner.plan(req);
  };
  const auto layered = [](const HandPlanShape& s) {
    const int pass = s.pass_rows > 0 && s.pass_rows < s.rows ? s.pass_rows : s.rows;
    return s.order == ManifestOrder::layer_by_layer && s.sub_rows > 0 && s.sub_rows < pass;
  };
  const auto name = [&](const HandPlanShape& s) {
    return std::string(layered(s) ? "lbl" : "pbp") + " pass " + std::to_string(s.pass_rows) + " sub " +
           std::to_string(s.sub_rows);
  };
  const auto show = [&](const char* what, const UnifiedPlan& p, const std::vector<ShapeCandidateSummary>& trace) {
    std::printf("  %s: %s, %.1f ms; quoted:", what, name(p.shape).c_str(), p.total_cost_ms);
    for (const ShapeCandidateSummary& c : trace)
      std::printf(" %s %s;", name(c.shape).c_str(), c.feasible ? std::to_string(c.total_ms).c_str() : "refused");
    std::printf("\n");
  };

  std::vector<ShapeCandidateSummary> lean_trace;
  const UnifiedPlan lean = plan_with(0.0, &lean_trace);
  check(lean.ok, "layer-major against pass-major: plan ok: " + lean.error);
  show("no per-step work", lean, lean_trace);
  check(layered(lean.shape), "without per-step work the layer-major shape wins (" + name(lean.shape) + ")");

  std::vector<ShapeCandidateSummary> trace;
  const UnifiedPlan p = plan_with(kStepFlops, &trace);
  check(p.ok, "layer-major against pass-major, per-step work: plan ok: " + p.error);
  show("per-step work", p, trace);
  check(!trace.empty() && trace[0].feasible && layered(trace[0].shape),
        "per-step work: the ranking quotes a layer-major shape first");
  if (trace.empty()) return;
  check(!layered(p.shape) && p.total_cost_ms < trace[0].total_ms,
        "per-step work: the planner takes the pass-major shape that quotes lower (" + name(p.shape) + ", " +
            std::to_string(p.total_cost_ms) + " < " + std::to_string(trace[0].total_ms) + " ms)");
}

// The expert cache tests' MoE: 12 layers of 64 experts, 256 MiB of them a layer.
MoeShape expert_cache_moe() {
  MoeShape sh;
  sh.layers = 12;
  sh.experts = 64;
  sh.expert_bytes_per_layer = 256 * kMiB;
  return sh;
}

// The expert cache tests' round: a decode round of one row at position 4,096 with host compute allowed, on a CPU that
// beats the bus where misses are not rare and every layer's cold experts read every way (the CPU's gate|up, whole and
// exact reads, the GPU's mapped ones).
void expert_cache_round(MoeRig& rig) {
  rig.hw.cpu_cold_bytes_per_ms = 200.0e6;
  rig.hw.cpu_cold_flops_per_ms = 50.0e9;
  rig.hw.cpu_cold_bit_exact_with_gpu = true;
  rig.hw.cold_layer_caps.assign(size_t(rig.shape.layers), FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_WHOLE |
                                                              FLYX_COLD_CAP_CPU_EXACT | FLYX_COLD_CAP_GPU_MAPPED);
  rig.req.work.rows = 1;
  rig.req.work.pos_begin = 4096;
  rig.req.work.is_decode_round = true;
  rig.req.work.allow_host_compute = true;
}

void test_cache_split_policy() {
  const MoeShape sh = expert_cache_moe();
  MoeRig rig(sh);
  expert_cache_round(rig);
  rig.req.state.budgets.device_bytes = 5 * kGiB / 2;
  rig.req.state.expert_cache = true;
  rig.req.estimate_step_work = [&](const ResourceManifest& m, int s, int, int64_t ctx) {
    auto w = estimate_manifest_step_work(m, s, ctx);
    if (m.steps[size_t(s)].physical_layer >= 0) {
      w.moe_top_k = sh.top_k;
      w.moe_hidden = 2048;
      w.moe_flops_per_route = 4.0 * 2048 * 1024;
    }
    return w;
  };
  auto& hw = rig.hw;
  hw.cold_layer_caps.assign(size_t(sh.layers), FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_EXACT |
                                                 FLYX_COLD_CAP_GPU_MAPPED);
  hw.cold_layer_caps.front() = FLYX_COLD_CAP_GPU_MAPPED;
  hw.cold_worker_threads = 4;
  hw.ddr_contention_curve = {{4, 19.0e6, 100.0e6}};
  auto solve = [&] {
    UnifiedPlanner planner;
    const auto p = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/false);
    check(p.ok && p.host_compute_keys.empty(), "cache split: keep every object GPU-readable");
    return p.walk_plan.cold_splits;
  };
  check(hw.plans_no_cpu_work() && !hw.cold_cpu_auto_eligible(1), "cache split: no direct CPU placement");
  check(solve().empty(), "cache split: no assumed compute rate");
  hw.cache_split_measured = true;
  const auto policies = solve();
  check(policies.size() == size_t(sh.layers) && !policies.front().gpu_read_ns &&
            std::all_of(policies.begin() + 1, policies.end(), [](const auto& p) { return p.shared_cpu_ns > 0; }),
        "cache split: policies only for exact cached layers");
  rig.req.work.allow_host_compute = false;
  check(solve().empty(), "cache split: hybrid disabled");
  rig.req.work.allow_host_compute = true;
  hw.ddr_contention_curve.clear();
  check(solve().empty(), "cache split: no measured concurrent reads");
}

// Without measured reuse, the shared cache starts with the same fraction of each layer's experts.  The device
// keeps the experts the rounds brought in, whichever layers they belong to.  A layer the backend does not name or
// whose copies the GPU cannot read keeps the fixed set and CPU placement it has without the cache.
void test_expert_cache_layout() {
  const MoeShape sh = expert_cache_moe();
  MoeRig rig(sh);
  expert_cache_round(rig);
  rig.req.state.budgets.device_bytes = 5 * kGiB / 2;
  auto solve = [&](UnifiedPlanner& planner, bool use_cache = false) {
    UnifiedPlan p = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), use_cache);
    check(p.ok, "expert cache: plan ok: " + p.error);
    check(p.walk_result.peak_bytes <= rig.req.state.budgets.device_bytes, "expert cache: within the device budget");
    return p;
  };
  struct Held {
    std::vector<int> n;
    uint64_t bytes = 0;
    bool hottest = true;  // no cold expert of a layer has a higher prior than a resident one
  };
  auto held = [&](const UnifiedPlan& p) {
    Held h;
    h.n.assign(size_t(sh.layers), 0);
    std::vector<double> least(size_t(sh.layers), 1e300), most(size_t(sh.layers), -1.0);
    for (const auto& o : p.manifest->objects) {
      if (o.kind != ObjectKind::expert_group) continue;
      const size_t l = size_t(o.owner.index);
      if (p.resident_keys.count(o.key)) {
        ++h.n[l];
        h.bytes += o.bytes;
        least[l] = std::min(least[l], double(o.prior_heat));
      } else {
        most[l] = std::max(most[l], double(o.prior_heat));
      }
    }
    for (size_t l = 0; l < h.n.size(); ++l) h.hottest &= most[l] <= least[l];
    return h;
  };
  auto spread = [](const std::vector<int>& n) {
    return *std::max_element(n.begin(), n.end()) - *std::min_element(n.begin(), n.end());
  };
  UnifiedPlanner planner;
  const UnifiedPlan fixed = solve(planner, /*use_cache=*/true);
  const Held a = held(fixed);
  rig.req.state.expert_cache = true;
  const UnifiedPlan cached = solve(planner, /*use_cache=*/true);  // (the layout cache tells the two apart)
  const Held b = held(cached);
  std::printf("  expert cache: %d..%d experts a layer (fixed set %d..%d of %d), %.0f MiB (%.0f)\n",
              *std::min_element(b.n.begin(), b.n.end()), *std::max_element(b.n.begin(), b.n.end()),
              *std::min_element(a.n.begin(), a.n.end()), *std::max_element(a.n.begin(), a.n.end()), sh.experts,
              double(b.bytes) / double(kMiB), double(a.bytes) / double(kMiB));
  check(spread(a.n) > 1, "expert cache: the fixed set's layers differ");
  check(spread(b.n) <= 1, "expert cache: every layer holds the same number of experts");
  check(b.n[0] >= sh.top_k && b.n[0] < sh.experts,
        "expert cache: some of the experts, no fewer than a round routes to");
  check(b.hottest, "expert cache: a layer's hottest experts");
  std::vector<int> every_layer(size_t(sh.layers));
  std::iota(every_layer.begin(), every_layer.end(), 0);
  check(fixed.expert_cache_layers.empty() && cached.expert_cache_layers == every_layer,
        "expert cache: the plan names the layers it gave the cache");

  // What the device holds stays, whatever the priors say: here each layer's hottest resident was replaced by its coldest
  // expert.  And with no priors at all, where the layout would else be the first experts of each layer.
  auto traded = [&](const UnifiedPlan& p) {
    std::vector<const interfaces::ResourceObject*> out(size_t(sh.layers)), in(size_t(sh.layers));
    for (const auto& o : p.manifest->objects) {
      if (o.kind != ObjectKind::expert_group) continue;
      const size_t l = size_t(o.owner.index);
      if (p.resident_keys.count(o.key)) {
        if (!out[l] || o.prior_heat > out[l]->prior_heat) out[l] = &o;
      } else if (!in[l] || o.prior_heat <= in[l]->prior_heat) {
        in[l] = &o;
      }
    }
    KeySet holds = p.resident_keys;
    for (size_t l = 0; l < out.size(); ++l) {
      holds.erase(out[l]->key);
      holds.insert(in[l]->key);
    }
    return holds;
  };
  rig.req.amortization.expert_swap_rounds = 4096;  // (a fixed set's residents would go for any hotter expert)
  rig.req.state.prev_decode_resident_keys = traded(cached);
  check(solve(planner).resident_keys == rig.req.state.prev_decode_resident_keys,
        "expert cache: a layout solved anew keeps the experts the rounds brought in");
  // The rounds give a layer more of the slots and another fewer: here layer 0 every expert it has, off the others.
  KeySet uneven = cached.resident_keys;
  std::vector<uint64_t> theirs, wanted;
  for (const auto& o : cached.manifest->objects) {
    if (o.kind != ObjectKind::expert_group) continue;
    const bool on_device = uneven.contains(o.key);
    if (o.owner.index == 0 && !on_device) wanted.push_back(o.key);
    if (o.owner.index != 0 && on_device) theirs.push_back(o.key);
  }
  for (size_t i = 0; i < wanted.size(); ++i) {
    uneven.erase(theirs[i]);
    uneven.insert(wanted[i]);
  }
  rig.req.state.prev_decode_resident_keys = uneven;
  const UnifiedPlan kept = solve(planner);
  check(wanted.size() > size_t(sh.top_k) && kept.resident_keys == uneven && kept.expert_cache_layers == every_layer,
        "expert cache: a layer keeps the slots the rounds gave it, and one they left none its cache");
  rig.req.state.prev_decode_resident_keys.clear();
  const auto with_priors = rig.req.build_manifest;
  rig.req.build_manifest = [&](const ManifestRequest& mr) {
    ResourceManifest m = with_priors(mr);
    for (auto& o : m.objects) o.prior_heat = 0.0;
    return m;
  };
  rig.req.state.prev_decode_resident_keys = traded(solve(planner));
  check(solve(planner).resident_keys == rig.req.state.prev_decode_resident_keys,
        "expert cache: and where nothing ranks a layer's experts");
  rig.req.state.prev_decode_resident_keys.clear();
  rig.req.build_manifest = with_priors;

  // A layer repeatedly using only top_k experts needs fewer slots than one visiting its whole bank.
  ExpertHeatTable heat;
  rig.req.expert_heat = &heat;
  std::vector<double> concentrated(size_t(sh.experts), 0.0), uniform(size_t(sh.experts), 1.0);
  std::fill_n(concentrated.begin(), sh.top_k, 1.0);
  for (int l = 0; l < sh.layers; ++l) heat.set_layer_prior(l, l == 0 ? concentrated : uniform);
  const Held prior_only = held(solve(planner, /*use_cache=*/true));
  check(spread(prior_only.n) <= 1, "expert cache: declared priors alone keep proportional budgets");
  const auto prior_version = heat.version();
  for (int l = 0; l < sh.layers; ++l)
    heat.set_layer_prior(l, l == 0 ? concentrated : uniform, /*empirical_decode=*/true);
  check(heat.version() > prior_version, "expert cache: measured routes invalidate identical declared priors");
  const UnifiedPlan weighted = solve(planner, /*use_cache=*/true);
  const Held w = held(weighted);
  check(w.n[0] == sh.top_k && w.n[1] > w.n[0] && w.bytes == prior_only.bytes,
        "expert cache: measured reuse redistributes the same bytes, keeping a full route");
  const auto [least, most] = std::minmax_element(w.n.begin() + 1, w.n.end());
  check(*most - *least <= 1, "expert cache: uniform measured profiles override uneven manifest priors");
  check(weighted.resident_keys == solve(planner).resident_keys, "expert cache: deterministic marginal ties");
  const std::vector<uint64_t> counts(size_t(sh.experts), 1);
  check(!heat.observe_decode(1, counts) && weighted.resident_keys == solve(planner).resident_keys,
        "expert cache: a matching first reply leaves the measured layout unchanged");
  rig.req.state.prev_decode_resident_keys = traded(weighted);
  check(solve(planner).resident_keys == rig.req.state.prev_decode_resident_keys,
        "expert cache: a change of contents alone preserves the measured layout");
  rig.req.state.prev_decode_resident_keys.clear();
  rig.req.state.expert_cache_layers = every_layer;
  check(held(solve(planner)).n == w.n, "expert cache: naming every layer preserves measured shares");
  rig.req.state.prev_decode_resident_keys = uneven;
  check(solve(planner).resident_keys == uneven, "expert cache: measured heat leaves cross-layer trades in place");
  rig.req.state.prev_decode_resident_keys.clear();
  rig.req.state.expert_cache_layers.clear();
  rig.req.state.decode_experts = sh.top_k + 3;
  const Held capped = held(solve(planner));
  check(spread(capped.n) <= 1 && *std::max_element(capped.n.begin(), capped.n.end()) <= sh.top_k + 3,
        "expert cache: measured heat leaves an explicit upper bound and proportional allocation intact");
  rig.req.state.decode_experts = -1;
  ExpertHeatTable online;
  check(online.observe_decode(0, counts) && !online.observe_decode(0, counts),
        "expert cache: identical uniform replies invalidate the unmeasured layout only once");
  rig.req.expert_heat = nullptr;

  // At most so many experts a layer (the diagnostic option), with the cache and without it: the many misses then go to
  // the CPU, but for the cache's layers.
  rig.req.state.decode_experts = sh.top_k + 3;
  const UnifiedPlan few = solve(planner);
  for (int n : held(few).n) check(n == sh.top_k + 3, "expert cache: decode_experts bounds every layer");
  check(few.host_compute_keys.empty(), "expert cache: no layer computes its misses on the CPU");
  rig.req.state.expert_cache = false;
  const UnifiedPlan few_fixed = solve(planner);
  for (int n : held(few_fixed).n) check(n <= sh.top_k + 3, "decode_experts bounds a fixed set of residents");
  check(!few_fixed.host_compute_keys.empty(), "a fixed set of few residents leaves its misses to the CPU here");
  rig.req.state.expert_cache = true;
  // The layers the backend names once it packed the experts: one it does not name is a fixed set's (here: its misses go
  // to the CPU), and the others keep the cache.
  auto cpu_layers = [&](const UnifiedPlan& p) {
    std::set<int> out;
    for (const auto& o : p.manifest->objects)
      if (o.kind == ObjectKind::expert_group && p.host_compute_keys.count(o.key)) out.insert(o.owner.index);
    return out;
  };
  rig.req.state.expert_cache_layers = every_layer;
  check(cpu_layers(solve(planner)).empty(), "expert cache: every layer the backend names takes it");
  std::erase(rig.req.state.expert_cache_layers, 3);
  check(cpu_layers(solve(planner)) == std::set<int>{3},
        "expert cache: a layer the backend does not name is a fixed set's");
  rig.req.state.expert_cache_layers.clear();
  rig.req.state.decode_experts = sh.top_k - 1;
  const UnifiedPlan shared = solve(planner);
  check(held(shared).n[0] <= sh.top_k - 1 && shared.expert_cache_layers == every_layer,
        "expert cache: the shared cache remains available below top_k per layer");
  rig.req.state.decode_experts = -1;

  // One layer's experts have pageable host copies, which no kernel reads: it keeps the split it has without the cache,
  // and the other layers share the rest.
  const size_t odd = size_t(std::max_element(a.n.begin(), a.n.end()) - a.n.begin());
  rig.req.state.host_tiers_fixed = true;
  const UnifiedPlan partial = solve(planner);
  KeySet expected;
  for (const auto& o : partial.manifest->objects)
    if (o.kind == ObjectKind::expert_group && partial.resident_keys.count(o.key)) expected.insert(o.key);
  check(!expected.empty() && partial.demand_fill_keys == expected, "expert cache: pinned partial layers can refill");
  auto switched = rig.req.state;
  switched.prev_decode_resident_keys = traded(partial);
  const UnifiedPlan rebound = decode_layout_for_session(partial, partial.manifest, partial.manifest_req, switched);
  bool follows_slots = rebound.ok;
  for (const auto& o : partial.manifest->objects)
    if (o.kind == ObjectKind::expert_group)
      follows_slots &= rebound.demand_fill_keys.contains(o.key) == switched.prev_decode_resident_keys.contains(o.key);
  check(follows_slots, "expert cache: refill permissions follow the exchanged slots on rebind");
  const auto budget = rig.req.state.budgets.device_bytes;
  rig.req.state.budgets.device_bytes = 128 * kGiB;
  check(solve(planner).demand_fill_keys.empty(), "expert cache: fully resident layers stay warm");
  rig.req.state.budgets.device_bytes = budget;
  for (const auto& o : cached.manifest->objects)
    if (o.kind == ObjectKind::expert_group && size_t(o.owner.index) == odd)
      rig.req.state.fixed_host_pageable_keys.insert(o.key);
  rig.req.state.expert_cache = false;
  const int alone = held(solve(planner)).n[odd];
  rig.req.state.expert_cache = true;
  std::vector<int> others = held(solve(planner)).n;
  const int beside = others[odd];
  others.erase(others.begin() + std::ptrdiff_t(odd));
  check(beside == alone && beside > *std::max_element(others.begin(), others.end()) + 1 && spread(others) <= 1,
        "expert cache: a layer without pinned host copies keeps its split (" + std::to_string(beside) + " of " +
            std::to_string(alone) + "), the others share");

  // An expert on the device alone has no host copy, whatever tier the load gave its key: its layer takes the cache.  A
  // resident with a pageable copy bars it.
  rig.req.state.fixed_host_pageable_keys.clear();
  for (const auto& o : cached.manifest->objects)
    if (o.kind == ObjectKind::expert_group && cached.resident_keys.count(o.key))
      rig.req.state.fixed_host_pageable_keys.insert(o.key);
  rig.req.state.prev_decode_resident_keys = traded(cached);  // (what came in took the tier of what went out)
  for (const auto& o : cached.manifest->objects)
    if (o.kind == ObjectKind::expert_group && rig.req.state.prev_decode_resident_keys.count(o.key) !=
                                                  cached.resident_keys.count(o.key)) {
      if (!rig.req.state.fixed_host_pageable_keys.erase(o.key)) rig.req.state.fixed_host_pageable_keys.insert(o.key);
    }
  rig.req.state.single_copy_experts = true;
  const UnifiedPlan single = solve(planner);
  check(single.demand_fill_keys.empty(), "expert cache: single-copy experts must be populated");
  check(single.expert_cache_layers == every_layer &&
            single.resident_keys == rig.req.state.prev_decode_resident_keys,
        "expert cache: residents on the device alone take it, and stay");
  rig.req.state.single_copy_experts = false;
  check(solve(planner).expert_cache_layers.empty(), "expert cache: residents with pageable copies do not");
  rig.req.state.prev_decode_resident_keys.clear();

  // No layer takes the cache (here every layer's host copies are pageable): the layout is the one without it, the
  // experts the device holds priced as a fixed set's residents, which go for hotter experts.
  for (const auto& o : cached.manifest->objects)
    if (o.kind == ObjectKind::expert_group) rig.req.state.fixed_host_pageable_keys.insert(o.key);
  rig.req.state.prev_decode_resident_keys = traded(cached);
  rig.req.state.expert_cache = false;
  const UnifiedPlan none = solve(planner);
  rig.req.state.expert_cache = true;
  const UnifiedPlan none_cached = solve(planner);
  check(none_cached.resident_keys == none.resident_keys && none_cached.host_compute_keys == none.host_compute_keys &&
            none.resident_keys != rig.req.state.prev_decode_resident_keys,
        "expert cache: where no layer takes it, the layout it has without it");
}

// The cache needs each cold expert in pinned memory.  A resident takes the host place of the expert replacing it.
// With the tiers fixed, cached layers get the pins first.  A layer left with a pageable cold expert cannot join
// the cache, and its pinned misses can go to the CPU.
void test_expert_cache_pinned_budget() {
  const MoeShape sh = expert_cache_moe();
  MoeRig rig(sh);
  expert_cache_round(rig);
  rig.req.state.budgets.device_bytes = 5 * kGiB / 2;
  rig.req.state.expert_cache = true;
  rig.req.state.decode_experts = sh.top_k + 3;  // (few residents: a fixed set's misses go to the CPU here)
  struct Layer {
    int residents = 0, cold = 0, cold_pinned = 0, cpu = 0;
    bool cold_in_place() const { return cold_pinned == cold && cpu == 0; }
  };
  UnifiedPlanner planner;
  std::vector<int> named;  // the last plan's expert_cache_layers
  auto layers = [&](uint64_t pinned_bytes) {
    rig.req.state.budgets.pinned_bytes = pinned_bytes;
    const UnifiedPlan p = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/false);
    check(p.ok, "pinned cache: plan ok: " + p.error);
    named = p.expert_cache_layers;
    std::vector<Layer> out(size_t(sh.layers));
    const WalkPlan& wp = p.walk_plan;
    for (const auto& o : p.manifest->objects) {
      if (o.kind != ObjectKind::expert_group) continue;
      Layer& l = out[size_t(o.owner.index)];
      const size_t id = size_t(o.id);
      // The tier the plan publishes: its explicit host tier where it has one, else its host_pageable flag.
      const bool pinned = id < wp.host_tier.size() && wp.host_tier[id] != int8_t(FLYX_RES_HOST_UNSPECIFIED)
                              ? wp.host_tier[id] == int8_t(FLYX_RES_HOST_PINNED)
                              : !(id < wp.host_pageable.size() && wp.host_pageable[id] != 0);
      if (wp.keep[id] == Keep::resident) {
        ++l.residents;
      } else {
        ++l.cold;
        l.cold_pinned += pinned && wp.keep[id] == Keep::host_read;
        l.cpu += p.host_compute_keys.count(o.key) != 0;
      }
    }
    return out;
  };
  // The tiers fixed: every layer the planner keeps as the cache's (here: one whose pinned misses no CPU job reads) is
  // one the backend seeds, and the other way round; the plan names those (UnifiedPlan::expert_cache_layers).
  rig.req.state.host_tiers_fixed = true;
  int partly = 0;
  for (const uint64_t pinned_mib : {0, 10240, 3584, 2560, 2048, 1536, 1024}) {
    int cached = 0, seeded = 0, agree = 0;
    std::vector<int> seeding;
    const std::vector<Layer> planned_layers = layers(pinned_mib * kMiB);
    for (size_t i = 0; i < planned_layers.size(); ++i) {
      const Layer& l = planned_layers[i];
      const bool planned = std::find(named.begin(), named.end(), int(i)) != named.end();
      const bool seeds = l.cold_in_place();
      check(l.residents <= rig.req.state.decode_experts, "pinned cache: the requested resident limit holds");
      cached += planned;
      seeded += seeds;
      agree += planned == seeds;
      if (seeds) seeding.push_back(int(i));
    }
    check(named == seeding, "pinned cache: the plan names the layers the backend seeds (pinned " +
                                std::to_string(pinned_mib) + " MiB)");
    std::printf("  pinned cache, %" PRIu64 " MiB: %d layers cached, %d seeded\n", pinned_mib, cached, seeded);
    check(agree == sh.layers, "pinned cache: the planner's cached layers are the ones the backend seeds (pinned " +
                                  std::to_string(pinned_mib) + " MiB)");
    if (pinned_mib == 10240) check(cached == sh.layers, "pinned cache: a budget that holds every cold expert");
    if (pinned_mib == 0) check(cached == sh.layers, "pinned cache: no cap on pinned memory (budget 0) holds every one");
    partly += cached > 0 && cached < sh.layers;
  }
  check(partly > 0, "pinned cache: a budget that holds some layers' cold experts caches those");

  // The load's plan: a layer whose cold experts the tier solve spilled in part to pageable memory has no cache, and the
  // CPU computes its pinned ones where it beats the bus.
  rig.req.state.host_tiers_fixed = false;
  int spilled = 0, on_cpu = 0;
  for (const Layer& l : layers(2816 * kMiB)) {
    if (l.cold_pinned == 0 || l.cold_pinned == l.cold) continue;
    ++spilled;
    on_cpu += l.cpu > 0;
  }
  std::printf("  pinned cache, the load's plan: %d layers with pageable cold experts, %d of them on the CPU\n", spilled,
              on_cpu);
  check(spilled > 0 && on_cpu > 0, "pinned cache: a layer the tier solve left pageable cold experts has no cache");
}

// There is room on the device for one whole bank and part of the other. Only one bank fits in pinned memory.
void test_expert_cache_one_pinned_bank() {
  MoeShape sh = expert_cache_moe();
  sh.layers = 2;
  sh.expert_bytes_per_layer = 2 * kGiB;
  MoeRig rig(sh);
  expert_cache_round(rig);
  rig.req.state.expert_cache = true;
  rig.req.state.host_tiers_fixed = true;
  rig.req.state.budgets.device_bytes = 4 * kGiB - 256 * kMiB;
  rig.req.state.budgets.pinned_bytes = 3 * kGiB;
  ExpertHeatTable heat;
  std::vector<double> prior(size_t(sh.experts), 1.0);
  heat.set_layer_prior(0, prior, /*empirical_decode=*/true);
  std::fill(prior.begin() + sh.top_k, prior.end(), 0.0);
  heat.set_layer_prior(1, prior, /*empirical_decode=*/true);
  rig.req.expert_heat = &heat;
  UnifiedPlanner planner;
  const auto p = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/false);
  const bool full = std::any_of(p.layers.begin(), p.layers.end(), [&](const LayerResidency2D& layer) {
    return layer.physical_layer == 0 && layer.resident_experts == sh.experts;
  });
  check(p.ok && full && p.expert_cache_layers == std::vector<int>{0, 1},
        "shared cache: a fully resident bank lends its slots and leaves the other bank its pinned memory: " + p.error);
}

// The decode dense ring's room comes off the residents least worth their bytes, the cache's coldest first.  A layer it
// leaves few residents, or none, still takes the slots of the others: no layer's misses go to the CPU.
void test_expert_cache_beside_the_dense_ring() {
  const MoeShape sh = expert_cache_moe();
  MoeRig rig(sh);
  expert_cache_round(rig);
  WeightBlock& big = rig.tree.children[1].children[0].children[0].weights[0];  // layer 0's mixer
  check(big.name == "L0 mixer dense", "dense ring: layer 0's mixer weights");
  big.bytes = 704 * kMiB;  // the ring's room
  rig.req.state.budgets.device_bytes = 1950 * kMiB;
  rig.req.state.decode_streamed_weights = true;
  rig.req.state.decode_stream_all = true;
  rig.req.state.expert_cache = true;
  UnifiedPlanner planner;
  const UnifiedPlan p = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), true);
  check(p.ok && p.manifest, "dense ring: plan ok: " + p.error);
  if (!p.ok || !p.manifest) return;
  std::vector<int> residents(size_t(sh.layers), 0);
  for (const auto& o : p.manifest->objects)
    if (o.kind == ObjectKind::expert_group) residents[size_t(o.owner.index)] += p.resident_keys.count(o.key) != 0;
  const auto few = std::count_if(residents.begin(), residents.end(), [&](int n) { return n < sh.top_k; });
  std::printf("  expert cache beside the dense ring: %d of %d layers left fewer residents than top_k\n", int(few),
              sh.layers);
  check(few > 0 && few < sh.layers, "dense ring: it leaves some layers fewer residents than a round routes to");
  check(p.expert_cache_layers.size() == size_t(sh.layers) && p.host_compute_keys.empty(),
        "dense ring: every layer keeps the cache, none computes its misses on the CPU");
}

void test_dflash2_host_codebooks_placement() {
  auto make_rig = [](bool sparse_codebooks) {
    MoeShape sh;
    sh.layers = 8;
    sh.experts = 32;
    sh.top_k = 4;
    sh.attention_every = 4;
    sh.expert_bytes_per_layer = 256 * kMiB;  // 8 MiB per expert, 2048 MiB total experts
    auto rig = std::make_unique<MoeRig>(sh, 19);

    // Attach a DFlash2 drafter node whose selector codebooks match Qwen4's exact size (248320 * 256 * 2 * 2 = 242.5 MiB).
    models::common::ModelTreeBuilder tb;
    ModuleNode drafter = tb.make_node("drafter", ModuleKind::drafter);
    drafter.dims.hidden = 2048;
    auto add_part = [&](int part, const char* name, uint64_t bytes, bool ctx, uint64_t sparse_step) {
      WeightBlock w;
      w.name = name;
      w.kind = ObjectKind::drafter_weights;
      w.part = part;
      w.bytes = bytes;
      w.read_by_context = ctx;
      w.sparse_read_bytes_per_step = sparse_step;
      drafter.weights.push_back(std::move(w));
    };
    const uint64_t kCodebookBytes = 2ull * 248320ull * 256ull * 2ull;  // 254,279,680 B (~242.5 MiB)
    const uint64_t kSparseStep = uint64_t(1 + 16) * 256ull * 2ull;     // 8,704 B / draft step
    add_part(0, "drafter 0 DFlash2 shared weights", 64 * kMiB, true, 0);
    add_part(1, "drafter 0 DFlash2 layer 0", 48 * kMiB, false, 0);
    add_part(2, "drafter 0 DFlash2 layer 1", 48 * kMiB, false, 0);
    add_part(3, "drafter 0 DFlash2 selector codebooks", kCodebookBytes, false, sparse_codebooks ? kSparseStep : 0);
    // Insert drafter before head (matching DecoderTreeBuilder layout).
    auto& kids = rig->tree.children;
    kids.insert(kids.end() - 1, std::move(drafter));

    rig->req.work.round_width = 8;
    rig->req.work.speculation = true;
    rig->req.work.max_ctx = 8192;
    rig->req.state.budgets.pinned_bytes = 6 * kGiB;
    rig->req.state.budgets.ram_bytes = 16 * kGiB;
    return rig;
  };

  auto find_part = [](const ResourceManifest& m, int part) -> int {
    for (const auto& o : m.objects)
      if (o.kind == ObjectKind::drafter_weights && o.part == part) return o.id;
    return -1;
  };
  auto resident_expert_bytes = [](const UnifiedPlan& p) -> uint64_t {
    uint64_t bytes = 0;
    if (!p.manifest) return 0;
    for (size_t i = 0; i < p.manifest->objects.size(); ++i) {
      if (p.manifest->objects[i].kind == ObjectKind::expert_group && p.walk_plan.keep[i] == Keep::resident)
        bytes += p.manifest->objects[i].bytes;
    }
    return bytes;
  };

  auto sparse_rig = make_rig(/*sparse_codebooks=*/true);
  auto dense_rig = make_rig(/*sparse_codebooks=*/false);

  // 1. Tight VRAM budget (fits dense weights + dense drafter parts + ~half the experts, not all experts + codebooks):
  //    the placement search puts selector codebooks in pinned host_read and reclaims their VRAM for hot experts.
  const uint64_t kTightVram = 2200 * kMiB;
  {
    UnifiedPlanner planner;
    PlanRequest sr = sparse_rig->req;
    sr.state.budgets.device_bytes = kTightVram;
    sr.work.is_decode_round = true;
    sr.work.rows = 8;
    sr.work.pos_begin = 2048;
    const UnifiedPlan sp = planner.solve_decode_layout(sr, sr.work.post_ctx(), /*use_cache=*/false);
    check(sp.ok && sp.manifest, "tight VRAM DFlash2 decode plan ok: " + sp.error);
    const int p0 = find_part(*sp.manifest, 0), p1 = find_part(*sp.manifest, 1), p2 = find_part(*sp.manifest, 2),
              p3 = find_part(*sp.manifest, 3);
    check(p0 >= 0 && p1 >= 0 && p2 >= 0 && p3 >= 0, "tight VRAM decode manifest has all 4 drafter parts");
    check(sp.walk_plan.keep[size_t(p3)] == Keep::host_read &&
              sp.walk_plan.host_tier[size_t(p3)] == FLYX_RES_HOST_PINNED,
          "tight VRAM: DFlash2 selector codebooks placed in pinned Keep::host_read");
    check(sp.walk_plan.keep[size_t(p0)] == Keep::resident && sp.walk_plan.keep[size_t(p1)] == Keep::resident &&
              sp.walk_plan.keep[size_t(p2)] == Keep::resident,
          "tight VRAM: dense DFlash2 parts stay Keep::resident");

    // Compare against the unsplit/dense baseline (where codebooks have dense full-size read pricing):
    // sparse codebook offloading reclaims ~242 MiB of VRAM for target experts.
    PlanRequest dr = dense_rig->req;
    dr.state.budgets.device_bytes = kTightVram;
    dr.work.is_decode_round = true;
    dr.work.rows = 8;
    dr.work.pos_begin = 2048;
    const UnifiedPlan dp = planner.solve_decode_layout(dr, dr.work.post_ctx(), /*use_cache=*/false);
    check(dp.ok && dp.manifest, "tight VRAM dense-baseline plan ok: " + dp.error);
    const uint64_t exp_sparse = resident_expert_bytes(sp);
    const uint64_t exp_dense = resident_expert_bytes(dp);
    check(exp_sparse >= exp_dense + 200 * kMiB,
          "tight VRAM: offloading DFlash2 selector codebooks reclaims >= 200 MiB for hot target experts");
  }

  // 2. Tight VRAM with knapsack DP fallback (force_host_compute): same host_read placement for selector codebooks.
  {
    UnifiedPlanner planner;
    PlanRequest sr = sparse_rig->req;
    sr.state.budgets.device_bytes = kTightVram;
    sr.work.force_host_compute = true;
    sr.work.is_decode_round = true;
    sr.work.rows = 8;
    sr.work.pos_begin = 2048;
    const UnifiedPlan sp = planner.solve_decode_layout(sr, sr.work.post_ctx(), /*use_cache=*/false);
    check(sp.ok && sp.manifest, "tight VRAM DP-fallback DFlash2 decode plan ok: " + sp.error);
    const int p0 = find_part(*sp.manifest, 0), p3 = find_part(*sp.manifest, 3);
    check(p0 >= 0 && p3 >= 0 && sp.walk_plan.keep[size_t(p3)] == Keep::host_read &&
              sp.walk_plan.host_tier[size_t(p3)] == FLYX_RES_HOST_PINNED &&
              sp.walk_plan.keep[size_t(p0)] == Keep::resident,
          "tight VRAM DP-fallback: selector codebooks in pinned Keep::host_read, dense shared part resident");
  }

  // 3. Ample VRAM budget: selector codebooks stay GPU-resident automatically (no hardcoded host placement).
  {
    UnifiedPlanner planner;
    PlanRequest sr = sparse_rig->req;
    sr.state.budgets.device_bytes = 8 * kGiB;
    sr.work.is_decode_round = true;
    sr.work.rows = 8;
    sr.work.pos_begin = 2048;
    const UnifiedPlan sp = planner.solve_decode_layout(sr, sr.work.post_ctx(), /*use_cache=*/false);
    check(sp.ok && sp.manifest, "ample VRAM DFlash2 decode plan ok: " + sp.error);
    const int p3 = find_part(*sp.manifest, 3);
    check(p3 >= 0 && sp.walk_plan.keep[size_t(p3)] == Keep::resident,
          "ample VRAM: DFlash2 selector codebooks automatically stay Keep::resident on GPU");
  }

  // 4. Prefill pass: selector codebooks are decode-only and never referenced or pulled during prefill.
  {
    UnifiedPlanner planner;
    PlanRequest pr = sparse_rig->req;
    pr.state.budgets.device_bytes = kTightVram;
    pr.work.is_decode_round = false;
    pr.work.rows = 512;
    pr.work.pos_begin = 0;
    const UnifiedPlan pp = planner.plan(pr);
    check(pp.ok && pp.manifest, "tight VRAM DFlash2 prefill plan ok: " + pp.error);
    const int p3 = find_part(*pp.manifest, 3);
    bool used_in_prefill = false;
    for (const auto& st : pp.manifest->steps) {
      for (const auto& u : st.uses)
        if (u.object == p3) used_in_prefill = true;
    }
    check(p3 >= 0 && !used_in_prefill, "prefill pass never uses DFlash2 selector codebooks");
    // Off the device for the pass, an unread drafter part lives in its host copy, read in place or not: kept off the
    // device without a reader, its copy stays in the prompt's pinned peak.
    if (p3 >= 0 && pp.walk_plan.keep[size_t(p3)] != Keep::resident) {
      plan::WalkPlan unread = pp.walk_plan;
      unread.keep[size_t(p3)] = Keep::streamed;
      if (size_t(p3) < unread.host_pageable.size()) unread.host_pageable[size_t(p3)] = 0;
      if (size_t(p3) < unread.host_tier.size()) unread.host_tier[size_t(p3)] = int8_t(FLYX_RES_HOST_PINNED);
      plan::WalkPlan on_device = unread;
      on_device.keep[size_t(p3)] = Keep::resident;
      const plan::WalkResult off = plan::walk(*pp.manifest, unread);
      const plan::WalkResult on = plan::walk(*pp.manifest, on_device);
      check(off.valid && on.valid && off.h2d_total == on.h2d_total &&
                off.host_peak_bytes == on.host_peak_bytes + pp.manifest->objects[size_t(p3)].bytes,
            "tight VRAM prefill: the unread codebooks kept off the device, never pulled, count their pinned copy");
    }
  }
}

// plan::holds_all_of: a decode layout solved for rounds of other rows that keeps and runs every weight alike holds all
// of the other, and so does one that holds on the device a weight the other reads in place; a weight both leave off the
// device run otherwise, a host copy beside the device's in another tier, the cold experts split otherwise, or the
// rounds' own graphs captured in one alone, and neither does.
void test_holds_all_of() {
  const auto plan_of = [](uint64_t row_bytes) {
    auto m = std::make_shared<ResourceManifest>();
    for (int layer = 0; layer < 2; ++layer) {
      interfaces::ResourceObject w;
      w.kind = ObjectKind::dense_weights;
      w.owner = {interfaces::OwnerKind::layer, layer};
      w.bytes = 1ull << 20;
      m->add_object(w);
    }
    interfaces::ResourceObject rows;
    rows.kind = ObjectKind::row_result;
    rows.owner = {interfaces::OwnerKind::region, 0};
    rows.bytes = row_bytes;
    m->add_object(rows);
    UnifiedPlan p;
    const size_t n = m->objects.size();
    p.manifest = std::move(m);
    p.walk_plan.keep.assign(n, Keep::resident);
    p.walk_plan.compute_target.assign(n, uint8_t(FLYX_RES_COMPUTE_GPU));
    p.walk_plan.host_tier.assign(n, int8_t(0));
    return p;
  };
  const UnifiedPlan one_row = plan_of(8192);
  check(holds_all_of(one_row, plan_of(16 * 8192)) && holds_all_of(plan_of(16 * 8192), one_row),
        "rounds of 16 rows, the weights alike: each holds all of the other");
  UnifiedPlan read = plan_of(16 * 8192);
  read.walk_plan.keep[1] = Keep::host_read;
  read.walk_plan.compute_target[1] = uint8_t(FLYX_RES_COMPUTE_GPU_HOST_READ);
  check(holds_all_of(one_row, read), "a layer held where the other reads it from host memory: it holds all of that one");
  check(!holds_all_of(read, one_row), "the one that reads it from host memory does not hold all of the other");
  UnifiedPlan on_cpu = read;
  on_cpu.walk_plan.compute_target[1] = uint8_t(FLYX_RES_COMPUTE_CPU);
  check(!holds_all_of(read, on_cpu) && !holds_all_of(on_cpu, read),
        "that layer run on the CPU in one and read over the link in the other: neither");
  UnifiedPlan tiered = plan_of(8192);
  tiered.walk_plan.host_tier[0] = int8_t(FLYX_RES_HOST_PAGEABLE);
  check(!holds_all_of(one_row, tiered) && !holds_all_of(tiered, one_row),
        "a host copy kept beside the device's, in pageable memory: neither");
  UnifiedPlan split = plan_of(8192);
  split.walk_plan.cold_splits.push_back(flyx_cold_split{});
  split.walk_plan.cold_splits.back().cpu_read_ns = 40;
  check(!holds_all_of(one_row, split) && !holds_all_of(split, one_row), "the cold experts split otherwise: neither");
  UnifiedPlan ungraphed = one_row;
  ungraphed.walk_plan.disable_own_graphs = true;
  check(!holds_all_of(one_row, ungraphed) && !holds_all_of(ungraphed, one_row),
        "the weights alike, the rounds' own graphs captured in one alone: neither");
}

// plan::layout_move_ms: a move that puts a layer's MLP on the CPU pays for laying its weights out for the CPU's kernel
// (the layer's MLP bytes at HardwareSpeeds::dense_cpu_repack_bytes_per_ms); one that keeps it there or takes it off
// does not, nor one whose CPU kernel reads the weights in place.  The layout runs beside the move's copies to the
// device, after the CPU's bounce of the pageable ones: a move that does both costs the longer of the two.
void test_layout_move_lays_out_cpu_mlps() {
  auto m = std::make_shared<ResourceManifest>();
  for (int layer = 0; layer < 2; ++layer) {
    interfaces::ResourceObject w;
    w.kind = ObjectKind::dense_weights;
    w.owner = {interfaces::OwnerKind::layer, layer};
    w.bytes = 64 * kMiB;
    m->add_object(w);
  }
  const auto plan_with = [&](bool cpu1) {
    UnifiedPlan p;
    p.manifest = m;
    p.walk_plan.keep.assign(2, Keep::host_read);
    p.walk_plan.compute_target.assign(2, uint8_t(FLYX_RES_COMPUTE_CPU));
    p.walk_plan.host_tier.assign(2, int8_t(FLYX_RES_HOST_PINNED));
    if (!cpu1) p.walk_plan.compute_target[1] = uint8_t(FLYX_RES_COMPUTE_GPU_HOST_READ);
    return p;
  };
  std::vector<DenseCpuFit> fits(2);
  for (int layer = 0; layer < 2; ++layer) {
    fits[size_t(layer)].physical_layer = layer;
    fits[size_t(layer)].mlp_bytes = 48 * kMiB;
  }
  HardwareSpeeds sp;
  sp.dense_cpu_repack_bytes_per_ms = 1.0e6;
  const UnifiedPlan one = plan_with(false), both = plan_with(true);
  const double still = layout_move_ms(one, one, sp, fits);
  check(std::fabs(layout_move_ms(one, both, sp, fits) - still - double(48 * kMiB) / 1.0e6) < 1e-9,
        "the layer whose MLP the move puts on the CPU: its MLP bytes laid out");
  check(layout_move_ms(both, one, sp, fits) == still && layout_move_ms(both, both, sp, fits) == still,
        "an MLP kept on the CPU, or taken off it: nothing laid out");
  sp.dense_cpu_repack_bytes_per_ms = 0.0;
  check(layout_move_ms(one, both, sp, fits) == still, "a kernel that reads the weights in place: nothing laid out");

  // A third layer the move copies to the device: 64 MiB at 2e6 bytes a ms beside 48 MiB laid out at 1e6 or 4e6.
  interfaces::ResourceObject w;
  w.kind = ObjectKind::dense_weights;
  w.owner = {interfaces::OwnerKind::layer, 2};
  w.bytes = 64 * kMiB;
  m->add_object(w);
  const auto plan_of3 = [&](bool cpu1, bool held2, int8_t tier) {
    UnifiedPlan p = plan_with(cpu1);
    p.walk_plan.keep.push_back(held2 ? Keep::resident : Keep::host_read);
    p.walk_plan.compute_target.push_back(uint8_t(FLYX_RES_COMPUTE_GPU_HOST_READ));
    p.walk_plan.host_tier.push_back(tier);
    return p;
  };
  sp.pcie_h2d_bytes_per_ms = 2.0e6;
  sp.decode_copy_bytes_per_ms = 2.0e6;
  const double copy_ms = double(64 * kMiB) / 2.0e6;
  for (const double repack : {1.0e6, 4.0e6}) {
    sp.dense_cpu_repack_bytes_per_ms = repack;
    const double layout_ms = double(48 * kMiB) / repack;
    const int8_t pinned = int8_t(FLYX_RES_HOST_PINNED), pageable = int8_t(FLYX_RES_HOST_PAGEABLE);
    const double copies = layout_move_ms(plan_of3(false, false, pinned), plan_of3(false, true, pinned), sp, fits);
    const double lays = layout_move_ms(plan_of3(false, false, pinned), plan_of3(true, false, pinned), sp, fits);
    const double both_ms = layout_move_ms(plan_of3(false, false, pinned), plan_of3(true, true, pinned), sp, fits);
    check(std::fabs(copies - still - copy_ms) < 1e-9 && std::fabs(lays - still - layout_ms) < 1e-9,
          "a move that only copies, or only lays out: that alone");
    check(std::fabs(both_ms - std::max(copies, lays)) < 1e-9, "a pinned copy beside a layout: the longer of the two");
    const double bounced = layout_move_ms(plan_of3(false, false, pageable), plan_of3(true, true, pageable), sp, fits);
    check(std::fabs(bounced - still - (copy_ms + layout_ms)) < 1e-9,
          "a pageable copy: the CPU bounces it before it lays the MLP out");
  }
}

MoeShape block_drafter_shape() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  sh.top_k = 4;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;
  return sh;
}

// A model of 2 GiB of experts (8 layers of 32, 4 a row) beside 1.2 GiB of dense weights, and a block drafter of 576
// MiB: a context part of 64 MiB whose step may wait, and two draft parts of 256 MiB.
struct BlockDrafterRig : MoeRig {
  BlockDrafterRig() : MoeRig(block_drafter_shape(), 29) {
    models::common::ModelTreeBuilder tb;
    ModuleNode drafter = tb.make_node("drafter", ModuleKind::drafter);
    drafter.dims.hidden = 2048;
    auto add_part = [&](int part, const char* name, uint64_t bytes, bool ctx) {
      WeightBlock w;
      w.name = name;
      w.kind = ObjectKind::drafter_weights;
      w.part = part;
      w.bytes = bytes;
      w.read_by_context = ctx;
      drafter.weights.push_back(std::move(w));
    };
    add_part(0, "drafter 0 shared weights", 64 * kMiB, true);
    add_part(1, "drafter 0 layer 0", 256 * kMiB, false);
    add_part(2, "drafter 0 layer 1", 256 * kMiB, false);
    drafter.weights[0].context_may_wait = true;
    tree.children.insert(tree.children.end() - 1, std::move(drafter));
  }
  // A decode round of 7 drafts at 2,048 tokens of 8,192 at draft share `share`, the waiting context part read once in
  // `read_rows` rows (0: every round), on `device_bytes` of device memory beside 6 GiB pinned and 16 GiB of RAM.
  PlanRequest request(double share, int read_rows = 0, uint64_t device_bytes = 3 * kGiB) const {
    PlanRequest r = req;
    r.work.context_read_rows = read_rows;
    r.state.budgets.device_bytes = device_bytes;
    r.state.budgets.pinned_bytes = 6 * kGiB;
    r.state.budgets.ram_bytes = 16 * kGiB;
    r.work.is_decode_round = true;
    r.work.speculation = true;
    r.work.round_width = 7;
    r.work.rows = 8;
    r.work.max_ctx = 8192;
    r.work.pos_begin = 2048;
    r.work.draft_share = share;
    return r;
  }
  // The rounds a load decodes on the rig: plain decoding, a chain of 7 drafts, lookups of 3, 7 and 15 (`req` outlives
  // them).
  LayoutRounds rounds(const PlanRequest& r) const {
    LayoutRounds out;
    out.plans.resize(2);
    out.plans[1] = {.width = 7, .drafter = 0, .tokens = 3.0};
    out.lookup_widths = {3, 7, 15};
    out.context_read_rows = r.work.context_read_rows;
    out.estimate = req.estimate_step_work;
    out.heat = r.expert_heat;
    out.speeds = &hw;
    out.dense_cpu = &r.dense_cpu_fits;
    return out;
  }
};

// A drafter's weights are worth their room by the rounds that read them (WorkBatch::draft_share): its context part
// every round, its draft parts the rounds that draft, a block drafter once a round.  The model of 2 GiB of experts
// beside 1.2 GiB of dense weights and a block drafter of 576 MiB on 3 GiB: every round drafting keeps the drafter on
// the device; none drafting leaves its draft parts in host memory, their room to the experts, and its context part
// held, but where the backend keeps the taps its context step may wait on, read once in so many of the rounds' rows
// (WorkBatch::context_read_rows), that part leaves too where those are many rounds, and stays where a round of lookups
// fills a read.  The share and the read rows are part of the decode layout's cache key.
void test_drafter_weights_by_draft_share() {
  BlockDrafterRig rig;
  auto keep_of = [](const UnifiedPlan& p, int part) {
    for (const auto& o : p.manifest->objects)
      if (o.kind == ObjectKind::drafter_weights && o.part == part) return p.walk_plan.keep[size_t(o.id)];
    return Keep::resident;
  };
  auto context_flag = [](const UnifiedPlan& p, int part) {
    for (const auto& o : p.manifest->objects)
      if (o.kind == ObjectKind::drafter_weights && o.part == part) return o.read_by_context;
    return false;
  };
  auto waits = [](const UnifiedPlan& p, int part) {
    for (const auto& o : p.manifest->objects)
      if (o.kind == ObjectKind::drafter_weights && o.part == part) return o.context_may_wait;
    return false;
  };
  auto expert_bytes_held = [](const UnifiedPlan& p) {
    uint64_t bytes = 0;
    for (size_t i = 0; i < p.manifest->objects.size(); ++i)
      if (p.manifest->objects[i].kind == ObjectKind::expert_group && p.walk_plan.keep[i] == Keep::resident)
        bytes += p.manifest->objects[i].bytes;
    return bytes;
  };

  UnifiedPlanner planner;
  const PlanRequest drafting = rig.request(1.0), plain = rig.request(0.0);
  const UnifiedPlan held = planner.solve_decode_layout(drafting, drafting.work.post_ctx(), /*use_cache=*/false);
  const UnifiedPlan read = planner.solve_decode_layout(plain, plain.work.post_ctx(), /*use_cache=*/false);
  check(held.ok && held.manifest && read.ok && read.manifest,
        "draft share: both decode layouts solved: " + held.error + read.error);
  if (!held.manifest || !read.manifest) return;
  check(context_flag(held, 0) && !context_flag(held, 1) && !context_flag(held, 2),
        "draft share: the manifest marks the part the context step reads");
  check(keep_of(held, 0) == Keep::resident && keep_of(held, 1) == Keep::resident &&
            keep_of(held, 2) == Keep::resident,
        "draft share 1: a block drafter read once a round stays on the device");
  check(keep_of(read, 0) == Keep::resident && keep_of(read, 1) != Keep::resident &&
            keep_of(read, 2) != Keep::resident,
        "draft share 0: the draft parts leave the device, the context part (read every round) stays");
  check(expert_bytes_held(read) > expert_bytes_held(held) && read.layout_hash != held.layout_hash,
        "draft share 0: the drafter's room goes to experts (" + std::to_string(expert_bytes_held(read) / kMiB) +
            " MiB against " + std::to_string(expert_bytes_held(held) / kMiB) + ")");

  // On 2.5 GiB the experts no longer all fit beside the dense weights.  Rounds of 8 rows: a read serves 8 rounds where
  // it serves 64 rows, one where it serves 8.
  const PlanRequest tight = rig.request(0.0, 0, 2560 * kMiB),
                    kept = rig.request(0.0, /*read_rows=*/64, 2560 * kMiB),
                    filled = rig.request(0.0, /*read_rows=*/8, 2560 * kMiB);
  const UnifiedPlan eager = planner.solve_decode_layout(tight, tight.work.post_ctx(), /*use_cache=*/false);
  const UnifiedPlan parked = planner.solve_decode_layout(kept, kept.work.post_ctx(), /*use_cache=*/false);
  const UnifiedPlan each = planner.solve_decode_layout(filled, filled.work.post_ctx(), /*use_cache=*/false);
  check(eager.ok && eager.manifest && parked.ok && parked.manifest && each.ok && each.manifest,
        "draft share 0 on 2.5 GiB: solved: " + eager.error + parked.error + each.error);
  if (!eager.manifest || !parked.manifest || !each.manifest) return;
  check(waits(parked, 0) && !waits(parked, 1) && !waits(parked, 2),
        "draft share: the manifest marks the context part whose step may wait");
  check(keep_of(eager, 0) == Keep::resident && keep_of(parked, 0) != Keep::resident &&
            keep_of(parked, 1) != Keep::resident && keep_of(parked, 2) != Keep::resident &&
            expert_bytes_held(parked) > expert_bytes_held(eager),
        "draft share 0 on 2.5 GiB: the context part read every round stays, read once in 64 rows it leaves, its "
        "room to the experts (" + std::to_string(expert_bytes_held(parked) / kMiB) + " MiB against " +
            std::to_string(expert_bytes_held(eager) / kMiB) + ")");
  check(keep_of(each, 0) == Keep::resident,
        "draft share 0 on 2.5 GiB: a read of 8 rows, a round's, reads the context part every round: it stays");

  UnifiedPlanner cached;
  const UnifiedPlan c1 = cached.solve_decode_layout(drafting, drafting.work.post_ctx(), /*use_cache=*/true);
  const UnifiedPlan c0 = cached.solve_decode_layout(plain, plain.work.post_ctx(), /*use_cache=*/true);
  const UnifiedPlan ck = cached.solve_decode_layout(kept, kept.work.post_ctx(), /*use_cache=*/true);
  check(c1.ok && c0.ok && ck.ok && c1.layout_hash == held.layout_hash && c0.layout_hash == read.layout_hash &&
            ck.layout_hash == parked.layout_hash,
        "draft share: a cached layout of one share or read rows is not served for another");
}

// An MTP's own routed experts (an expert layer past the target's, which only its draft round reads) in the knapsack
// fallback (a forced CPU split, which the search leaves to it): valued at the experts a row routes to by its MoE node,
// as the search values them.  The model's 8 layers route to 2 of 32 experts, the MTP to 8 of 32: a round's rows touch
// more of the MTP's than of a layer's, so on a device that holds part of the experts the MTP's come first, and at
// draft share 0 none of them is held.
void test_drafter_experts_in_the_fallback() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  sh.top_k = 2;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;
  MoeRig rig(sh, 37);
  models::common::ModelTreeBuilder tb;
  ModuleNode drafter = tb.make_node("drafter", ModuleKind::drafter);
  drafter.dims.hidden = 2048;
  WeightBlock part;
  part.name = "drafter 0 layer weights";
  part.kind = ObjectKind::drafter_weights;
  part.bytes = 32 * kMiB;
  drafter.weights.push_back(std::move(part));
  const int own = sh.layers;
  ModuleNode moe = tb.make_node("drafter 0 MTP.moe", ModuleKind::moe, own);
  moe.dims.hidden = 2048;
  moe.dims.n_experts = 32;
  moe.dims.top_k = 8;
  tb.add_packed_experts(moe, own, "drafter 0 MTP", 32, 8, 256 * kMiB, FLYX_DT_GGML_Q4_K);
  drafter.children.push_back(std::move(moe));
  auto& kids = rig.tree.children;
  kids.insert(kids.end() - 1, std::move(drafter));
  // Bound to its tree: the planner reads the MTP's top_k from its MoE node.
  interfaces::BoundModelTree bound{&rig.tree, {}};
  bound.session.session_id = rig.req.work.session_id;
  bound.session.pos_begin = 2048;
  bound.session.context_cap = 8192;
  bound.session.speculation = true;
  bound.session.expert_group_size = rig.req.work.expert_group_size;
  rig.req.bound_model = &bound;

  auto request = [&](double share) {
    PlanRequest r = rig.req;
    r.state.budgets.device_bytes = 2 * kGiB;
    r.state.budgets.pinned_bytes = 6 * kGiB;
    r.state.budgets.ram_bytes = 16 * kGiB;
    r.work.is_decode_round = true;
    r.work.speculation = true;
    r.work.force_host_compute = true;
    r.work.round_width = 3;
    r.work.rows = 4;
    r.work.max_ctx = 8192;
    r.work.pos_begin = 2048;
    r.work.draft_share = share;
    return r;
  };
  // Of a layer's expert bytes, the share the plan holds on the device.
  auto held_share = [](const UnifiedPlan& p, bool drafters) {
    uint64_t held = 0, all = 0;
    for (size_t i = 0; i < p.manifest->objects.size(); ++i) {
      const auto& o = p.manifest->objects[i];
      if (o.kind != ObjectKind::expert_group || (o.owner.index == 8) != drafters) continue;
      all += o.bytes;
      if (p.walk_plan.keep[i] == Keep::resident) held += o.bytes;
    }
    return all ? double(held) / double(all) : -1.0;
  };

  UnifiedPlanner planner;
  const PlanRequest drafting = request(1.0), plain = request(0.0);
  const UnifiedPlan one = planner.solve_decode_layout(drafting, drafting.work.post_ctx(), /*use_cache=*/false);
  const UnifiedPlan zero = planner.solve_decode_layout(plain, plain.work.post_ctx(), /*use_cache=*/false);
  check(one.ok && one.manifest && zero.ok && zero.manifest, "fallback: both shares solved: " + one.error + zero.error);
  if (!one.manifest || !zero.manifest) return;
  const double mtp = held_share(one, true), layers = held_share(one, false);
  check(mtp == 1.0 && layers > 0.0 && layers < 1.0,
        "fallback, share 1: the MTP's experts, top-8, held before the layers' top-2 (" + std::to_string(mtp) +
            " of the MTP's, " + std::to_string(layers) + " of the layers')");
  check(held_share(zero, true) == 0.0 && held_share(zero, false) > layers,
        "fallback, share 0: none of the MTP's held, their room to the layers' (" +
            std::to_string(held_share(zero, false)) + ")");
}

// A drafter that drafts a step at a time (an MTP) reads its parts once a draft.  The drafters' round step reads every
// part once (a block drafter's pass, a sequential drafter's first step); a round's price reads each part of a
// sequential drafter again for each further step a round runs on average (draft_share x draft_steps - 1), by what one
// step reads of it (ResourceObject::draft_step_bytes: of its layer part here, the quarter its row routes to).  Beside
// it, a block drafter's part is read once whatever the steps, and a layout no round of which drafts, or one with no
// part that drafts a step at a time, costs a round what it did.  Every GEMM here far under its reads: a round's price
// is its bytes over the device's rate.
void test_sequential_drafter_steps_priced_a_draft() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  sh.top_k = 4;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;
  constexpr uint64_t kContext = 96 * kMiB, kLayer = 160 * kMiB, kLayerStep = 40 * kMiB, kBlock = 576 * kMiB;
  auto rig_of = [&](bool sequential, bool block, bool own_kv = false) {
    auto rig = std::make_unique<MoeRig>(sh, 41);
    rig->hw.gemm_anchors = {ComputeAnchor{1, 1e15}, ComputeAnchor{64, 1e15}, ComputeAnchor{512, 1e15}};
    rig->hw.gpu_compute_flops_per_ms = 1e15;
    models::common::ModelTreeBuilder tb;
    ModuleNode drafter = tb.make_node("drafter", ModuleKind::drafter);
    drafter.dims.hidden = 2048;
    auto add_part = [&](const char* name, uint64_t bytes, uint64_t step_bytes, bool ctx) {
      WeightBlock w;
      w.name = name;
      w.kind = ObjectKind::drafter_weights;
      w.part = int(drafter.weights.size());
      w.bytes = bytes;
      w.draft_step_bytes = step_bytes;
      w.read_by_context = ctx;
      drafter.weights.push_back(std::move(w));
    };
    if (sequential) {
      add_part("drafter 0 MTP context weights", kContext, kContext, true);
      add_part("drafter 0 MTP layer weights", kLayer, kLayerStep, false);
    }
    if (block) add_part("drafter 1 DFlash2 weights", kBlock, 0, true);
    if (own_kv) {  // an MTP layer's own K/V, which each draft step attends over (ModuleNode::draft_step_kv)
      KvCache kv;
      kv.n_kv = 4;
      kv.head_dim = 256;
      drafter.draft_step_kv.push_back(kv);
    }
    auto& kids = rig->tree.children;
    kids.insert(kids.end() - 1, std::move(drafter));
    return rig;
  };
  // A round's price at `steps` draft steps, in a layout whose rounds draft (share 1: every drafter part on the device)
  // or none of them does (share 0).
  auto round_ms = [](MoeRig& rig, int steps, double share, const char* what) {
    PlanRequest r = rig.req;
    r.work.is_decode_round = true;
    r.work.speculation = true;
    r.work.round_width = share > 0.0 ? 5 : 0;
    r.work.rows = r.work.round_width + 1;
    r.work.max_ctx = 8192;
    r.work.pos_begin = 2048;
    r.work.draft_share = share;
    r.work.draft_steps = steps;
    UnifiedPlanner planner;
    const UnifiedPlan p = planner.solve_decode_layout(r, r.work.post_ctx(), /*use_cache=*/false);
    bool held = p.ok && p.manifest;
    for (size_t i = 0; held && share > 0.0 && i < p.manifest->objects.size(); ++i)
      held = p.manifest->objects[i].kind != ObjectKind::drafter_weights || p.walk_plan.keep[i] == Keep::resident;
    const char* where = share > 0.0 ? ", every drafter part on the device" : "";
    check(held, std::string("draft steps, ") + what + ": solved" + where + ": " + p.error);
    return p.exec_ms;
  };
  const double further_step_ms = double(kContext + kLayerStep) / rig_of(true, false)->hw.gpu_hbm_bytes_per_ms;

  auto mtp = rig_of(true, false), both = rig_of(true, true), block = rig_of(false, true);
  const double mtp1 = round_ms(*mtp, 1, 1.0, "MTP"), mtp5 = round_ms(*mtp, 5, 1.0, "MTP");
  check(std::abs((mtp5 - mtp1) - 4.0 * further_step_ms) < 1e-9,
        "draft steps: five a round read the MTP's parts four times more, its layer part's routed share (" +
            std::to_string(mtp5 - mtp1) + " ms against " + std::to_string(4.0 * further_step_ms) + ")");
  // The K/V an MTP layer's draft steps attend over, which the backend keeps in the sequence: each draft step reads all
  // of it, the first in the round step, each further one by draft_steps.
  auto mtp_kv = rig_of(true, false, /*own_kv=*/true);
  const double d1 = round_ms(*mtp_kv, 1, 1.0, "MTP, own K/V") - mtp1;
  const double d3 = round_ms(*mtp_kv, 3, 1.0, "MTP, own K/V") - round_ms(*mtp, 3, 1.0, "MTP");
  const double d5 = round_ms(*mtp_kv, 5, 1.0, "MTP, own K/V") - mtp5;
  check(d1 > 0.0 && d3 - d1 > 0.0 && std::abs((d5 - d1) - 2.0 * (d3 - d1)) < 1e-9,
        "draft steps: an MTP layer's own K/V read once a draft (" + std::to_string(d1) + ", " + std::to_string(d3) +
            ", " + std::to_string(d5) + " ms more at one, three and five steps)");
  const double both1 = round_ms(*both, 1, 1.0, "both"), both5 = round_ms(*both, 5, 1.0, "both");
  check(both1 > mtp1 && std::abs((both5 - both1) - 4.0 * further_step_ms) < 1e-9,
        "draft steps beside a block drafter: its pass read once a round, the MTP's parts once a draft (" +
            std::to_string(both5 - both1) + " ms more for four steps)");
  check(round_ms(*block, 5, 1.0, "block") == round_ms(*block, 1, 1.0, "block"),
        "draft steps: a block drafter alone costs a round what it did");
  check(round_ms(*both, 5, 0.0, "share 0") == round_ms(*both, 1, 0.0, "share 0"),
        "draft steps: a layout no round of which drafts costs a round what it did");
}

// A drafter that picks its drafts through the target's head (WeightBlock::draft_reads_target_head) reads the head in
// its round as well, as the backend's pick does (ManifestGenOptions::draft_pick_rows): a block drafter's pass once, a
// drafter that drafts a step at a time once a draft (the head's ResourceObject::draft_step_bytes, priced as the
// drafter's further steps are), each pick the whole head where the backend scans no 1-bit copy of it, else the rows it
// scores for a row drafted.  The head on the device and every GEMM far under its reads: each read costs a round its
// bytes over the device's rate.
void test_drafter_picks_priced_through_the_target_head() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  sh.top_k = 4;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;
  auto rig_of = [&](bool sequential, bool picks, int pick_rows) {
    auto rig = std::make_unique<MoeRig>(sh, 43);
    rig->draft_pick_rows = pick_rows;
    rig->hw.gemm_anchors = {ComputeAnchor{1, 1e15}, ComputeAnchor{64, 1e15}, ComputeAnchor{512, 1e15}};
    rig->hw.gpu_compute_flops_per_ms = 1e15;
    models::common::ModelTreeBuilder tb;
    ModuleNode drafter = tb.make_node("drafter", ModuleKind::drafter);
    drafter.dims.hidden = 2048;
    WeightBlock w;
    w.name = sequential ? "drafter 0 MTP context weights" : "drafter 0 DFlash2 weights";
    w.kind = ObjectKind::drafter_weights;
    w.bytes = 96 * kMiB;
    w.draft_step_bytes = sequential ? w.bytes : 0;
    w.draft_reads_target_head = picks;
    drafter.weights.push_back(std::move(w));
    auto& kids = rig->tree.children;
    kids.insert(kids.end() - 1, std::move(drafter));
    return rig;
  };
  // A round's price at `steps` draft steps and draft share `share`, and the head's bytes, in a layout that holds every
  // weight on the device.
  auto round_ms = [](MoeRig& rig, int steps, double share, uint64_t* head_bytes, const char* what) {
    PlanRequest r = rig.req;
    r.work.is_decode_round = true;
    r.work.speculation = true;
    r.work.round_width = 5;
    r.work.rows = 6;
    r.work.max_ctx = 8192;
    r.work.pos_begin = 2048;
    r.work.draft_share = share;
    r.work.draft_steps = steps;
    UnifiedPlanner planner;
    const UnifiedPlan p = planner.solve_decode_layout(r, r.work.post_ctx(), /*use_cache=*/false);
    bool held = p.ok && p.manifest;
    for (size_t i = 0; held && i < p.manifest->objects.size(); ++i) {
      const ObjectKind k = p.manifest->objects[i].kind;
      if (k == ObjectKind::head_weights) *head_bytes = p.manifest->objects[i].bytes;
      held = share == 0.0 || (k != ObjectKind::head_weights && k != ObjectKind::drafter_weights) ||
             p.walk_plan.keep[i] == Keep::resident;
    }
    const char* where = share > 0.0 ? ", the head and the drafter on the device" : "";
    check(held, std::string("head picks, ") + what + ": solved" + where + ": " + p.error);
    return p.exec_ms;
  };
  for (const int pick_rows : {0, 512}) {
    const std::string how = pick_rows ? " (a 1-bit copy, 512 rows a pick)" : " (the whole head a pick)";
    auto mtp = rig_of(true, false, pick_rows), mtp_picks = rig_of(true, true, pick_rows);
    auto block = rig_of(false, false, pick_rows), block_picks = rig_of(false, true, pick_rows);
    uint64_t head = 0;
    const double plain1 = round_ms(*mtp, 1, 1.0, &head, "MTP"), plain5 = round_ms(*mtp, 5, 1.0, &head, "MTP");
    const double picks1 = round_ms(*mtp_picks, 1, 1.0, &head, "MTP, picks"),
                 picks5 = round_ms(*mtp_picks, 5, 1.0, &head, "MTP, picks");
    // The make_head of build_moe_tree: 248320 rows.
    const double read = pick_rows ? std::ceil(double(head) * (double(pick_rows) / 248320.0)) : double(head);
    const double pick_ms = read / mtp->hw.gpu_hbm_bytes_per_ms;
    check(head > 0 && std::abs((picks1 - plain1) - pick_ms) < 1e-9 &&
              std::abs((picks5 - plain5) - 5.0 * pick_ms) < 1e-9,
          "head picks: an MTP's round reads a pick once a draft step (" + std::to_string(picks5 - plain5) +
              " ms more at five steps against " + std::to_string(5.0 * pick_ms) + ")" + how);
    const double bplain = round_ms(*block, 5, 1.0, &head, "block"),
                 bpicks5 = round_ms(*block_picks, 5, 1.0, &head, "block");
    check(std::abs((bpicks5 - bplain) - pick_ms) < 1e-9 && bpicks5 == round_ms(*block_picks, 1, 1.0, &head, "block"),
          "head picks: a block drafter's pass reads a pick once a round, whatever the steps" + how);
    check(round_ms(*mtp_picks, 5, 0.0, &head, "share 0") == round_ms(*mtp_picks, 1, 0.0, &head, "share 0"),
          "head picks: a layout no round of which drafts reads the head no more for its steps" + how);
  }
}

// What a layout says of the device (holds_every_weight; to --auto, holds_weights_and_kv and bytes_off_gpu): the same
// model, its budget room for all of it or for its dense weights and part of its experts.
void test_what_a_layout_holds() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  sh.top_k = 4;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;  // 2 GiB of experts beside 1.2 GiB of embed, head and dense layers
  MoeRig rig(sh, 23);
  auto solve = [&](uint64_t device_bytes) {
    UnifiedPlanner planner;
    PlanRequest r = rig.req;
    r.state.budgets.device_bytes = device_bytes;
    r.state.budgets.pinned_bytes = 6 * kGiB;
    r.state.budgets.ram_bytes = 16 * kGiB;
    r.work.is_decode_round = true;
    r.work.speculation = true;
    r.work.round_width = 7;
    r.work.rows = 8;
    r.work.max_ctx = 8192;
    r.work.pos_begin = 1;
    return planner.solve_decode_layout(r, r.work.post_ctx(), /*use_cache=*/false);
  };
  const UnifiedPlan whole = solve(8 * kGiB);
  check(whole.ok && whole.manifest, "layout: the ample decode layout is solved: " + whole.error);
  check(holds_every_weight(whole), "layout: an ample budget holds every weight (embed and head included)");
  check(holds_weights_and_kv(whole), "layout: an ample budget holds every weight and the K/V caches");
  check(whole.ok && whole.manifest && bytes_off_gpu(whole) == 0, "layout: a round reads nothing over the link");

  const UnifiedPlan part = solve(2200 * kMiB);
  check(part.ok && part.manifest, "layout: the tight decode layout is solved: " + part.error);
  check(!holds_every_weight(part) && !holds_weights_and_kv(part),
        "layout: a tight budget leaves weights off the device");
  check(part.ok && part.manifest && bytes_off_gpu(part) > 0, "layout: and its rounds read part over the link");

  // A weight or a K/V cache read in place from host memory is off the device; the embedding table there costs nothing.
  if (whole.ok && whole.manifest) {
    int dense = -1, kv = -1, embed = -1;
    for (const auto& o : whole.manifest->objects) {
      if (dense < 0 && o.kind == ObjectKind::dense_weights && o.bytes) dense = o.id;
      if (kv < 0 && o.kind == ObjectKind::kv_exact && o.bytes) kv = o.id;
      if (embed < 0 && o.kind == ObjectKind::embed_weights && o.bytes) embed = o.id;
    }
    check(dense >= 0 && kv >= 0 && embed >= 0,
          "layout: the manifest has a dense weight, a K/V cache and the embedding table");
    if (dense >= 0 && kv >= 0 && embed >= 0) {
      const auto bytes = [&](int id) { return whole.manifest->objects[size_t(id)].bytes; };
      UnifiedPlan host_dense = whole;
      host_dense.walk_plan.keep[size_t(dense)] = Keep::host_read;
      check(!holds_every_weight(host_dense) && !holds_weights_and_kv(host_dense) &&
                bytes_off_gpu(host_dense) == bytes(dense),
            "layout: a dense layer read from host memory is off the device, read over the link");
      UnifiedPlan host_kv = whole;
      host_kv.walk_plan.keep[size_t(kv)] = Keep::host_read;
      check(holds_every_weight(host_kv) && !holds_weights_and_kv(host_kv) && bytes_off_gpu(host_kv) == bytes(kv),
            "layout: a K/V cache read from host memory is no weight, and is off the device");
      UnifiedPlan host_embed = whole;
      host_embed.walk_plan.keep[size_t(embed)] = Keep::host_read;
      check(holds_weights_and_kv(host_embed) && bytes_off_gpu(host_embed) == 0,
            "layout: the embedding table in host memory costs a round nothing");
    }
    // Without a manifest, the layer summary: an expert of a layer off the device leaves the model in part.
    UnifiedPlan summary = whole;
    summary.manifest.reset();
    check(holds_every_weight(summary), "layout: the layer summary of the whole model holds every weight");
    if (summary.layers.size() > 2) {
      summary.layers[1].resident_experts = summary.layers[1].total_experts - 1;
      check(!holds_every_weight(summary), "layout: a layer summary with an expert on the host holds part");
    }
    UnifiedPlan indexed = whole;
    indexed.kv_indexed = true;
    check(holds_every_weight(indexed) && !holds_weights_and_kv(indexed), "layout: a low-bit copy is not the K/V");
    UnifiedPlan failed = whole;
    failed.ok = false;
    check(!holds_every_weight(failed) && !holds_weights_and_kv(failed), "layout: a plan not solved holds nothing");
  }
}

// A plan's digest without the order a layer lists its experts in, which follows the heat a layout was solved with.
uint64_t settled_digest(UnifiedPlan p) {
  for (LayerResidency2D& l : p.layers) std::sort(l.resident_expert_ids.begin(), l.resident_expert_ids.end());
  return plan_hash(p);
}
// Less the price too, which a settled layout keeps from the position that solved it.
uint64_t settled_layout_digest(UnifiedPlan p) {
  p.exec_ms = p.total_cost_ms = 0.0;
  return settled_digest(std::move(p));
}

// A decode layout that holds every weight answers later requests whatever their session and the experts' heat
// (UnifiedPlanner::SettledLayout), with the plan a planner that never saw the first request solves; anything else a
// request changes, and a layout that leaves experts in host memory, is solved.
void test_settled_decode_layout() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  sh.top_k = 4;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;
  MoeRig rig(sh, 23);
  ExpertHeatTable heat;
  interfaces::BoundModelTree bound{&rig.tree, {}};
  rig.req.bound_model = &bound;
  rig.req.reusable_tree_manifest = true;
  rig.req.expert_heat = &heat;
  const auto warm_up = [&](int seed) {
    std::vector<uint64_t> hits(size_t(sh.experts), 1);
    hits[size_t(seed * 7 % sh.experts)] += 1000;
    for (int l = 0; l < sh.layers; ++l) (void)heat.observe_prompt(l, hits);
  };
  const auto solve = [&](UnifiedPlanner& planner, uint64_t session, uint64_t device_bytes, const KeySet& prev,
                         int64_t pos = 1) {
    PlanRequest r = rig.req;
    r.state.budgets.device_bytes = device_bytes;
    r.state.prev_decode_resident_keys = prev;
    r.work.session_id = bound.session.session_id = session;
    r.work.is_decode_round = true;
    r.work.rows = 1;
    r.work.pos_begin = pos;
    return planner.solve_decode_layout(r, r.work.post_ctx());
  };

  UnifiedPlanner planner;
  warm_up(1);
  const UnifiedPlan first = solve(planner, 3, 8 * kGiB, {});
  check(first.ok && holds_every_weight(first) && planner.decode_layout_reuses() == 0,
        "settled decode layout: the first request's is solved and holds every weight: " + first.error);
  UnifiedPlan last = first;
  for (uint64_t session = 4; session < 7; ++session) {
    warm_up(int(session));
    const uint64_t misses = planner.decode_layout_cache_misses();
    const UnifiedPlan again = solve(planner, session, 8 * kGiB, last.resident_keys);
    check(planner.decode_layout_reuses() == session - 3 && planner.decode_layout_cache_misses() == misses + 1,
          "settled decode layout: another session's request is answered from it");
    UnifiedPlanner fresh;
    const UnifiedPlan solved = solve(fresh, session, 8 * kGiB, last.resident_keys);
    check(fresh.decode_layout_reuses() == 0 && solved.ok && settled_digest(again) == settled_digest(solved),
          "settled decode layout: the plan a planner without it solves");
    check(again.manifest_req.session_id == session && again.layout_hash != last.layout_hash &&
              !(again.resident_keys == last.resident_keys),
          "settled decode layout: the session's own objects");
    last = again;
  }

  // Sessions of two lengths, each in its own context bucket.
  uint64_t reuses = planner.decode_layout_reuses();
  constexpr int64_t kNextBucket = 5000;
  check(solve(planner, 20, 8 * kGiB, {}, kNextBucket).ok && planner.decode_layout_reuses() == reuses,
        "settled decode layout: another context bucket is solved");
  for (uint64_t session = 21; session < 25; ++session) {
    warm_up(int(session));
    const int64_t pos = session % 2 ? 1 : kNextBucket;
    const UnifiedPlan again = solve(planner, session, 8 * kGiB, last.resident_keys, pos);
    UnifiedPlanner fresh;
    check(planner.decode_layout_reuses() == reuses + (session - 20) &&
              settled_digest(again) == settled_digest(solve(fresh, session, 8 * kGiB, last.resident_keys, pos)),
          "settled decode layout: each context bucket keeps its own");
  }

  reuses = planner.decode_layout_reuses();
  const UnifiedPlan smaller = solve(planner, 7, 7 * kGiB, last.resident_keys);
  check(smaller.ok && planner.decode_layout_reuses() == reuses, "settled decode layout: a smaller budget is solved");
  for (uint64_t session = 8; session < 10; ++session) {
    warm_up(int(session));
    const UnifiedPlan part = solve(planner, session, 2200 * kMiB, {});
    check(part.ok && !holds_every_weight(part) && planner.decode_layout_reuses() == reuses,
          "settled decode layout: a layout with experts in host memory is solved for every heat");
  }
  const UnifiedPlan roomy = solve(planner, 10, 7 * kGiB, {});
  check(roomy.ok && planner.decode_layout_reuses() == reuses + 1,
        "settled decode layout: layouts solved in between leave the settled one");
  const UnifiedPlan larger = solve(planner, 12, 9 * kGiB, last.resident_keys);
  UnifiedPlanner fresh;
  check(planner.decode_layout_reuses() == reuses + 2 &&
            settled_digest(larger) == settled_digest(solve(fresh, 12, 9 * kGiB, last.resident_keys)),
        "settled decode layout: a larger budget is answered from it as a planner without it solves");
  planner.clear_cache();
  check(solve(planner, 11, 7 * kGiB, {}).ok && planner.decode_layout_reuses() == reuses + 2,
        "settled decode layout: a cleared planner solves");
}

// `m` with a native grouped indexer on every layer with K/V, whose rounds read 1 / read_share of it in place.
ResourceManifest native_indexed(ResourceManifest m, uint64_t read_share) {
  const int id = int(m.kv_indexers.size());
  m.kv_indexers.push_back(interfaces::KvIndexerSpec::grouped_indexer(16, 64));
  for (interfaces::ResourceStep& s : m.steps) {
    if (s.kind != interfaces::StepKind::layer) continue;
    for (interfaces::StepUse& u : s.uses)
      if (m.objects[size_t(u.object)].kind == ObjectKind::kv_exact) {
        s.kv_indexer = id;
        u.read_in_place_bytes = std::max<uint64_t>(1, u.bytes / read_share);
      }
  }
  return m;
}

// A settled layout's request on a small MoE (8 layers x 32 experts) with every weight in 8 GiB, and its variants.
struct SettledCase {
  enum class Kv {
    plain,
    low_bit_copy,   // a 2-bit K/V copy, read from min_read_ctx 2048 on and cheap to scan
    native_indexer  // a native grouped indexer, whose rounds read 1 / native_read_share of its K/V in place
  };
  MoeRig rig;
  ExpertHeatTable heat;
  interfaces::BoundModelTree bound;
  explicit SettledCase(Kv kv = Kv::plain, uint64_t native_read_share = 64) : rig(shape(), 23), bound{&rig.tree, {}} {
    if (kv == Kv::low_bit_copy) {
      const std::function<void(ModuleNode&)> add = [&](ModuleNode& n) {
        if (n.kind == ModuleKind::attention && !n.states.empty()) {
          KvCache cache{};
          cache.n_kv = 2;
          cache.head_dim = 256;
          n.states.clear();
          models::common::ModelTreeBuilder::add_kv_states(n, cache, /*attach_rebuildable_draft_2bit=*/true);
        }
        for (ModuleNode& c : n.children) add(c);
      };
      add(rig.tree);
      rig.req.work.kv_draft = bound.session.kv_draft = true;
      interfaces::KvIndexerSpec spec;
      spec.min_quality_ctx = 0;
      spec.min_read_ctx = 2048;
      rig.req.work.kv_indexer = spec;
      rig.hw.kv_index_scan_overhead_ms = 1e-6;
    }
    if (kv == Kv::native_indexer) {
      rig.req.build_manifest = [this, native_read_share](const ManifestRequest& mr) {
        return native_indexed(rig.manifest(mr), native_read_share);
      };
      rig.req.amortization.kv_switch_rounds = 1;  // moving the K/V pays off in no round: the previous home stays
    }
    rig.req.bound_model = &bound;
    rig.req.reusable_tree_manifest = true;
    rig.req.expert_heat = &heat;
    std::vector<uint64_t> hits(32, 1);
    hits[5] += 1000;
    for (int l = 0; l < 8; ++l) (void)heat.observe_prompt(l, hits);
  }
  static MoeShape shape() {
    MoeShape sh;
    sh.layers = 8;
    sh.experts = 32;
    sh.top_k = 4;
    sh.attention_every = 4;
    sh.expert_bytes_per_layer = 256 * kMiB;
    return sh;
  }
  // A decode round of `session` at `pos`; `edit` changes the request first.
  UnifiedPlan solve(UnifiedPlanner& planner, uint64_t session, int64_t pos,
                    const std::function<void(PlanRequest&)>& edit = {}) {
    PlanRequest r = rig.req;
    r.state.budgets.device_bytes = 8 * kGiB;
    r.work.session_id = bound.session.session_id = session;
    r.work.is_decode_round = true;
    r.work.rows = 1;
    r.work.pos_begin = pos;
    if (edit) edit(r);
    return planner.solve_decode_layout(r, r.work.post_ctx());
  }
  // The request as a planner with no settled layout solves it.
  UnifiedPlan solve_fresh(uint64_t session, int64_t pos, const std::function<void(PlanRequest&)>& edit = {}) {
    UnifiedPlanner fresh;
    return solve(fresh, session, pos, edit);
  }
};

KeySet kv_keys(const UnifiedPlan& p) {
  KeySet keys;
  for (const interfaces::ResourceObject& o : p.manifest->objects)
    if (o.kind == ObjectKind::kv_exact) keys.insert(o.key);
  return keys;
}
bool kv_on_device(const UnifiedPlan& p) {
  const KeySet kv = kv_keys(p);
  return !kv.empty() && std::all_of(kv.begin(), kv.end(), [&](uint64_t k) { return p.resident_keys.contains(k); });
}

// The requests a settled layout answers only as the solve would, or leaves to it: each against a planner without one.
// A decode layout walked again for another session (decode_layout_for_session): every weight where the layout put
// it, the session's own objects placed as the layout placed the first session's, the walk the session's own (a
// quarter of the context: smaller K/V).  Walked for its own session, it is the layout itself.  After rounds that
// exchanged a layer's experts, the weights are where those left them.  Refused where the
// manifests do not list the same objects, a weight is in the session's scope, or the layout carries a decode dense
// ring.
void test_decode_layout_for_session() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  sh.top_k = 4;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;
  MoeRig rig(sh, 23);
  interfaces::BoundModelTree bound{&rig.tree, {}};
  rig.req.bound_model = &bound;
  rig.req.reusable_tree_manifest = true;
  const auto solve = [&](uint64_t session, int64_t max_ctx) {
    PlanRequest r = rig.req;
    r.state.budgets.device_bytes = 2200 * kMiB;  // experts in host memory too
    r.work.session_id = bound.session.session_id = session;
    r.work.max_ctx = max_ctx;
    r.work.is_decode_round = true;
    r.work.rows = 1;
    r.work.pos_begin = 1;
    UnifiedPlanner planner;
    return std::pair{planner.solve_decode_layout(r, r.work.post_ctx()), r.state};
  };
  const auto [from, state] = solve(3, 65536);
  const auto [other, other_state] = solve(4, 16384);
  check(from.ok && other.ok && !holds_every_weight(from), "join walk: two sessions' layouts are solved");
  if (!from.ok || !other.ok) return;

  const UnifiedPlan joined = decode_layout_for_session(from, other.manifest, other.manifest_req, state);
  check(joined.ok && joined.manifest == other.manifest && joined.manifest_req.session_id == 4,
        "join walk: walked on the session's manifest: " + joined.error);
  if (!joined.ok) return;
  std::unordered_map<uint64_t, Keep> keep_of;  // `from`'s decisions by key, its session objects by kind, owner, part
  const auto key = [](const interfaces::ResourceObject& o) {
    return o.scope != interfaces::ObjectScope::session ? object_key_of(o)
                                                        : interfaces::default_object_key(o.kind, o.owner, o.part);
  };
  for (const auto& o : from.manifest->objects) keep_of[key(o)] = from.walk_plan.keep[size_t(o.id)];
  bool same = joined.walk_plan.keep.size() == joined.manifest->objects.size();
  uint64_t kv_from = 0, kv_joined = 0;
  for (const auto& o : joined.manifest->objects) {
    const auto it = keep_of.find(key(o));
    same = same && it != keep_of.end() && it->second == joined.walk_plan.keep[size_t(o.id)];
    if (o.kind == ObjectKind::kv_exact) kv_joined += o.bytes;
  }
  for (const auto& o : from.manifest->objects)
    if (o.kind == ObjectKind::kv_exact) kv_from += o.bytes;
  check(same, "join walk: every object placed where the layout placed the object of its key, or of its session's");
  // (A decode walk leaves the K/V to the sequence's own memory: the pool it holds is no larger.)
  check(kv_joined > 0 && kv_joined < kv_from && joined.walk_result.valid &&
            joined.held_peak_bytes <= from.held_peak_bytes,
        "join walk: the walk is the session's own, its K/V those of a quarter of the context");
  check(joined.layers.size() == from.layers.size() && joined.exec_ms == from.exec_ms &&
            joined.walk_result.pageable_stage_bytes == from.walk_result.pageable_stage_bytes,
        "join walk: its layers, prices and pageable stage are the layout's");
  check(joined.layout_hash != from.layout_hash &&
            joined.layout_hash == compute_plan_layout_hash(*joined.manifest, joined.walk_plan, joined.shape, 1,
                                                           state.active_classes_mask, joined.kv_indexed),
        "join walk: named by its own walk");
  std::vector<uint64_t> weights_from, weights_joined;
  for (const auto& o : from.manifest->objects)
    if (is_weight_object_kind(o.kind) && from.resident_keys.contains(object_key_of(o)))
      weights_from.push_back(object_key_of(o));
  for (const auto& o : joined.manifest->objects)
    if (is_weight_object_kind(o.kind) && joined.resident_keys.contains(object_key_of(o)))
      weights_joined.push_back(object_key_of(o));
  std::sort(weights_from.begin(), weights_from.end());
  std::sort(weights_joined.begin(), weights_joined.end());
  check(!weights_from.empty() && weights_from == weights_joined, "join walk: the same weights on the device");
  bool same_values = !from.resident_values.empty() && joined.resident_values.size() == from.resident_values.size();
  for (size_t i = 0; same_values && i < from.resident_values.size(); ++i) {
    const ResidentValue &a = from.resident_values[i], &b = joined.resident_values[i];
    same_values = b.saves == a.saves && object_key_of(joined.manifest->objects[size_t(b.object)]) ==
                                            object_key_of(from.manifest->objects[size_t(a.object)]);
  }
  check(same_values, "join walk: what each of them saves a round, by the session's own objects");

  const UnifiedPlan itself = decode_layout_for_session(from, from.manifest, from.manifest_req, state);
  check(itself.ok && itself.layout_hash == from.layout_hash &&
            itself.walk_result.held_peak_bytes == from.walk_result.held_peak_bytes &&
            itself.walk_result.pageable_stage_bytes == from.walk_result.pageable_stage_bytes,
        "join walk: walked for its own session it is the layout itself");

  // The rounds since exchanged some experts, here a resident of each layer with a cold one of the next: the walk holds
  // what the device holds.
  auto held = state;
  held.prev_decode_resident_keys = from.resident_keys;
  std::map<int, std::pair<uint64_t, uint64_t>> pair_of;  // by layer: a resident, a cold expert
  for (const auto& o : from.manifest->objects)
    if (o.kind == ObjectKind::expert_group)
      (from.resident_keys.contains(object_key_of(o)) ? pair_of[o.owner.index].first : pair_of[o.owner.index].second) =
          object_key_of(o);
  std::erase_if(pair_of, [](const auto& p) { return !p.second.first || !p.second.second; });
  KeySet expected = joined.resident_keys;
  const size_t exchanged = pair_of.size();
  for (auto it = pair_of.begin(); it != pair_of.end(); ++it) {
    const auto next = std::next(it) == pair_of.end() ? pair_of.begin() : std::next(it);
    for (KeySet* keys : {&held.prev_decode_resident_keys, &expected}) {
      keys->erase(it->second.first);
      keys->insert(next->second.second);
    }
  }
  const UnifiedPlan followed = decode_layout_for_session(from, other.manifest, other.manifest_req, held);
  check(exchanged > 1 && followed.ok && followed.resident_keys == expected &&
            followed.held_peak_bytes == joined.held_peak_bytes,
        "join walk: the experts on the device are those the rounds left there");
  bool located = followed.ok;
  for (const auto& o : other.manifest->objects)
    if (located && o.kind == ObjectKind::expert_group)
      located = (followed.object_locations[size_t(o.id)] == interfaces::ObjectLocation::resident) ==
                expected.contains(object_key_of(o));
  check(located, "join walk: and so are their places");
  // One more than the layout holds, none less: not an exchange, so the layout's stay.
  auto more = state;
  more.prev_decode_resident_keys = from.resident_keys;
  more.prev_decode_resident_keys.insert(pair_of.begin()->second.second);
  const UnifiedPlan stayed = decode_layout_for_session(from, other.manifest, other.manifest_req, more);
  check(stayed.ok && stayed.resident_keys == joined.resident_keys, "join walk: a count the layout lacks changes none");

  auto fewer = std::make_shared<ResourceManifest>(*other.manifest);
  fewer->objects.pop_back();
  check(!decode_layout_for_session(from, fewer, other.manifest_req, state).ok,
        "join walk: refused where the session's manifest lacks an object of the layout");
  UnifiedPlan scoped = from;
  auto scoped_manifest = std::make_shared<ResourceManifest>(*from.manifest);
  for (auto& o : scoped_manifest->objects) {
    if (!is_weight_object_kind(o.kind)) continue;
    o.scope = interfaces::ObjectScope::session;
    break;
  }
  scoped.manifest = scoped_manifest;
  check(!decode_layout_for_session(scoped, other.manifest, other.manifest_req, state).ok,
        "join walk: refused for a weight in its session's scope");
  UnifiedPlan ring = from;
  ring.decode_ring_bytes = 1;
  check(!decode_layout_for_session(ring, other.manifest, other.manifest_req, state).ok,
        "join walk: refused for a layout with a decode dense ring");
}

// heat_layout_gap prices a decode layout against the layout of the heat as it now is on the layers the layout does not
// give the expert cache (UnifiedPlan::expert_cache_layers): with the heat moved to the experts it leaves in host memory
// a round on it costs more, and the same layout giving each such layer to the cache costs nothing more, the rounds
// bringing in the experts they route to.
void test_heat_gap_skips_expert_cache_layers() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  sh.top_k = 4;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;
  MoeRig rig(sh, 23);
  ExpertHeatTable heat;
  rig.req.expert_heat = &heat;
  rig.req.state.budgets.device_bytes = 1 * kGiB;  // about half the experts
  rig.req.work.is_decode_round = true;
  rig.req.work.rows = 1;
  rig.req.work.pos_begin = 1;
  UnifiedPlanner planner;
  const UnifiedPlan d = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/false);
  check(d.ok, "heat gap and the expert cache: plan ok: " + d.error);
  if (!d.ok) return;
  std::vector<int> off;  // the layers whose experts the layout leaves some of in host memory
  for (const LayerResidency2D& l : d.layers) {
    if (l.physical_layer < 0 || l.total_experts <= 0 || l.resident_experts >= l.total_experts ||
        std::find(off.begin(), off.end(), l.physical_layer) != off.end())
      continue;
    off.push_back(l.physical_layer);
    std::vector<uint64_t> hits(size_t(l.total_experts), 400);
    for (int e : l.resident_expert_ids) hits[size_t(e)] = 1;
    (void)heat.observe_prompt(l.physical_layer, hits);
  }
  std::sort(off.begin(), off.end());
  check(!off.empty(), "heat gap and the expert cache: the layout leaves experts in host memory");
  const int64_t ctx = rig.req.work.post_ctx();
  const RebalanceEval priced = heat_layout_gap(d, heat, rig.hw, {}, ctx, rig.req.estimate_step_work, 0.0);
  check(priced.saving_per_round_ms > 0.0, "heat gap and the expert cache: without it a round costs more (" +
                                              std::to_string(priced.saving_per_round_ms) + " ms)");
  UnifiedPlan cached = d;
  cached.expert_cache_layers = off;
  const RebalanceEval free = heat_layout_gap(cached, heat, rig.hw, {}, ctx, rig.req.estimate_step_work, 0.0);
  check(free.saving_per_round_ms == 0.0, "heat gap and the expert cache: every such layer the cache's, nothing more (" +
                                             std::to_string(free.saving_per_round_ms) + " ms)");
}

// Where a native indexer's K/V lives beside an expert cache.  Hosting it leaves the device more experts, whose misses the
// price draws anew each round while the cache keeps the last rounds' experts: the K/V goes to host memory where its
// reads there are cheap, and stays on the device where hosting would win by those priced misses alone.
void test_native_kv_place_beside_expert_cache() {
  struct Solved {
    int share;
    bool hosted;
    double ms, device_ms;  // the chosen layout's round, and the round with the K/V on the device
  };
  std::vector<Solved> all;
  for (int share = 1; share <= 4096; share *= 2) {
    MoeRig rig(expert_cache_moe());
    expert_cache_round(rig);
    rig.req.build_manifest = [&](const ManifestRequest& mr) { return native_indexed(rig.manifest(mr), share); };
    rig.req.state.budgets.device_bytes = 5 * kGiB / 2;
    rig.req.state.expert_cache = true;
    const auto solve = [&] { return UnifiedPlanner().solve_decode_layout(rig.req, rig.req.work.post_ctx()); };
    const UnifiedPlan p = solve();
    rig.req.work.force_kv_indexed = false;
    const UnifiedPlan device = solve();
    check(p.ok && device.ok && kv_on_device(device) && !p.expert_cache_layers.empty(),
          "native K/V beside an expert cache: both layouts are solved, with a cache");
    if (!p.ok || !device.ok) return;
    all.push_back({share, !kv_on_device(p), p.exec_ms, device.exec_ms});
  }
  const Solved &last = all.back(), &before = all[all.size() - 2];
  check(!all.front().hosted && before.hosted && last.hosted,
        "native K/V beside an expert cache: on the device where a round reads all of it, hosted where it reads little");
  if (!before.hosted || !last.hosted) return;
  // A hosted round is a constant and its K/V's read, the part 1 / share of one time.
  const double read_ms = (before.ms - last.ms) / (1.0 / before.share - 1.0 / last.share);
  const double rest_ms = last.ms - read_ms / last.share;
  const int kept = int(std::count_if(all.begin(), all.end(), [&](const Solved& s) {
    return !s.hosted && rest_ms + read_ms / s.share < s.device_ms;
  }));
  check(kept > 0, "native K/V beside an expert cache: a hosted layout priced lower by its misses alone is not taken");
}

void test_settled_decode_layout_guards() {
  using Kv = SettledCase::Kv;
  {
    SettledCase c;
    UnifiedPlanner planner;
    const UnifiedPlan first = c.solve(planner, 3, 1);
    const UnifiedPlan later = c.solve(planner, 4, 3900);
    const UnifiedPlan solved = c.solve_fresh(4, 3900);
    check(first.ok && planner.decode_layout_reuses() == 1 &&
              settled_layout_digest(later) == settled_layout_digest(solved) && later.exec_ms == first.exec_ms &&
              later.total_cost_ms == first.total_cost_ms && solved.exec_ms != first.exec_ms,
          "settled decode layout: another position of its context bucket, at the price of the one that solved it");
  }
  {
    // A fixed tier's pageable host copy changes the host copies decode keeps.
    SettledCase c;
    c.rig.req.state.host_tiers_fixed = true;
    UnifiedPlanner planner;
    const UnifiedPlan first = c.solve(planner, 3, 1);
    uint64_t dense = 0;
    for (const interfaces::ResourceObject& o : first.manifest->objects)
      if (o.kind == ObjectKind::dense_weights && dense == 0) dense = o.key;
    const auto change = [&](PlanRequest& r) { r.state.fixed_host_pageable_keys.insert(dense); };
    const UnifiedPlan changed = c.solve(planner, 4, 1, change);
    const UnifiedPlan solved = c.solve_fresh(4, 1, change);
    check(first.ok && holds_every_weight(first) && dense != 0 &&
              settled_digest(solved) != settled_digest(c.solve_fresh(4, 1)) &&
              settled_digest(changed) == settled_digest(solved),
          "settled decode layout: another fixed pageable host copy is solved");
  }
  {
    SettledCase c(Kv::low_bit_copy);
    UnifiedPlanner planner;
    const UnifiedPlan first = c.solve(planner, 3, 1);
    const UnifiedPlan past = c.solve(planner, 4, 3900);
    const UnifiedPlan solved = c.solve_fresh(4, 3900);
    check(first.ok && !first.kv_indexed && solved.kv_indexed && settled_digest(past) == settled_digest(solved),
          "settled decode layout: a position that reads the low-bit K/V copy is solved");
  }
  {
    // Over a link slower than device memory a native indexer's K/V stays on the device at every position...
    SettledCase c(Kv::native_indexer);
    UnifiedPlanner planner;
    const UnifiedPlan first = c.solve(planner, 3, 1);
    const UnifiedPlan again = c.solve(planner, 4, 100);
    check(kv_on_device(first) && planner.decode_layout_reuses() == 1 &&
              settled_layout_digest(again) == settled_layout_digest(c.solve_fresh(4, 100)),
          "settled decode layout: a native indexer's K/V on the device settles");
    // ...but where the previous layout kept it in host memory, moving it back is weighed.
    const UnifiedPlan own = c.solve_fresh(5, 100);
    KeySet hosted = own.resident_keys;
    for (uint64_t k : kv_keys(own)) hosted.erase(k);
    const auto after_hosted = [&](PlanRequest& r) {
      r.state.active_phase = 1;
      r.state.prev_decode_resident_keys = hosted;
    };
    const UnifiedPlan kept = c.solve(planner, 5, 100, after_hosted);
    const UnifiedPlan kept_solved = c.solve_fresh(5, 100, after_hosted);
    check(!kv_on_device(kept_solved) && settled_digest(kept) == settled_digest(kept_solved),
          "settled decode layout: a native indexer's K/V the previous layout hosted is solved");
    // That layout never answers a request without such a previous layout.
    UnifiedPlanner after;
    (void)c.solve(after, 5, 100, after_hosted);
    const UnifiedPlan plain = c.solve(after, 6, 100);
    const UnifiedPlan plain_solved = c.solve_fresh(6, 100);
    check(kv_on_device(plain_solved) && settled_digest(plain) == settled_digest(plain_solved),
          "settled decode layout: a layout with a native indexer's K/V in host memory is not settled");
  }
  {
    // Over a link faster than device memory the K/V read whole in place costs less late in a bucket, where the
    // device's reads have grown: a layout whose K/V stays on the device by one position's prices is solved at another.
    // The device reads the K/V the position sees (as the engine's step work model prices it), the previous layout
    // hosted the K/V, and every weight's host copy is pageable (over such a link one read in place saves a round
    // nothing).
    SettledCase c(Kv::native_indexer, /*native_read_share=*/1);
    c.rig.hw.host_read_bytes_per_ms = 5.0 * c.rig.hw.gpu_hbm_bytes_per_ms;
    c.rig.req.estimate_step_work = [](const ResourceManifest& m, int s, int, int64_t ctx) {
      constexpr double kKvBytesPerToken = 2 * 256 * 2;  // 2 K/V heads of 256, K and V, a byte each
      StepWorkEstimate w = estimate_manifest_step_work(m, s, ctx);
      w.kv_read_bytes = std::min(w.kv_read_bytes, double(ctx) * kKvBytesPerToken);
      return w;
    };
    const UnifiedPlan plain = c.solve_fresh(3, 1);
    KeySet weights;
    for (const interfaces::ResourceObject& o : plain.manifest->objects)
      if (is_weight_object_kind(o.kind)) weights.insert(o.key);
    const auto held = [&](PlanRequest& r) {
      r.state.host_tiers_fixed = true;
      r.state.fixed_host_pageable_keys = weights;
      r.state.prev_decode_resident_keys = weights;
    };
    UnifiedPlanner planner;
    const UnifiedPlan early = c.solve(planner, 3, 1, held);
    const UnifiedPlan late = c.solve(planner, 4, 3900, held);
    const UnifiedPlan late_solved = c.solve_fresh(4, 3900, held);
    check(holds_every_weight(early) && kv_on_device(early) && !kv_on_device(late_solved) &&
              settled_digest(late) == settled_digest(late_solved),
          "settled decode layout: a native indexer's K/V placed by one position's prices is solved at another");
  }
}

// Regression test for shared-pool repack avoidance and shared-pool VMM pricing in UnifiedPlanner::plan():
// 1. On a narrow stay-home prefill (rows = 64 < wide_floor) where head_weights sits at offset 0 of a tight decode
//    pool and collides with the prefill stream arena, StayHome evicts the overlapping bottom slot so the rest
//    of the pool stays stationary (zero full-pool repack).
// 2. On a wide prefill (rows = 512) under realistic VMM granule costs, shared-pool VMM pricing charges only net pool
//    growth (not the entire stream arena), keeping move_to_decode_ms bounded by real copy-back + net growth.
void test_shared_pool_repack_beats_stay_home() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  sh.top_k = 4;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;  // 2 GiB experts + 500 MiB head + 240 MiB dense = ~2.74 GiB weights
  MoeRig rig(sh, 31);
  rig.hw.vmm = VmmCostModel{2 * kMiB, 0.05, 0.25, 0.10};  // ~0.40 ms/granule
  rig.hw.pcie_h2d_bytes_per_ms = 50.0e6;
  rig.hw.pcie_d2h_bytes_per_ms = 50.0e6;
  rig.hw.host_read_bytes_per_ms = 50.0e6;
  rig.hw.gpu_hbm_bytes_per_ms = 750.0e6;

  UnifiedPlanner planner;
  PlanRequest dr = rig.req;
  dr.state.budgets.device_bytes = 2200 * kMiB;
  dr.state.budgets.pinned_bytes = 4 * kGiB;
  dr.state.budgets.ram_bytes = 12 * kGiB;
  dr.state.vmm_cost = rig.hw.vmm;
  dr.work.is_decode_round = true;
  dr.work.rows = 1;
  dr.work.pos_begin = 1;
  const UnifiedPlan dec = planner.solve_decode_layout(dr, dr.work.post_ctx(), /*use_cache=*/false);
  check(dec.ok && dec.manifest, "shared-pool repack test: decode layout ok: " + dec.error);
  check(!dec.host_read_keys.empty(), "shared-pool repack test: decode layout has cold host_read experts");

  auto live = std::make_shared<ActiveWeightLayout>();
  live->known_classes_mask = dr.state.active_classes_mask;
  for (const auto& o : dec.manifest->objects) {
    if (is_weight_object_kind(o.kind) && o.bytes > 0 && dec.walk_plan.keep[size_t(o.id)] == Keep::resident) {
      live->resident[object_key_of(o)] = ActiveWeightLayout::Entry{o.bytes, /*single_copy=*/false};
    }
  }

  // 1. Narrow stay-home prefill (rows = 64): head_weights at offset 0 is evicted from the pool so the remaining
  //    resident weights keep their decode offsets with zero full-pool repack.
  {
    PlanRequest pr = dr;
    pr.state.decode_budgets = dr.state.budgets;
    pr.state.weights_on_disk = false;
    pr.state.active_weights = live;
    pr.work.is_decode_round = false;
    pr.work.rows = 64;
    pr.work.pos_begin = 0;

    const UnifiedPlan pf = planner.plan(pr);
    check(pf.ok && pf.manifest, "shared-pool repack test: 64-row stay-home plan ok: " + pf.error);
    int head_id = -1;
    for (const auto& o : pf.manifest->objects) {
      if (o.kind == ObjectKind::head_weights) {
        head_id = o.id;
        break;
      }
    }
    check(head_id >= 0 && pf.walk_plan.keep[size_t(head_id)] != Keep::resident,
          "shared-pool repack test: overlapping head_weights at offset 0 evicted to keep pool stationary");
  }

  // 2. Wide prefill (rows = 512): shared-pool VMM pricing avoids charging full stream_arena VMM on return to decode.
  {
    PlanRequest pr = dr;
    pr.state.decode_budgets = dr.state.budgets;
    pr.state.weights_on_disk = false;
    pr.state.active_weights = live;
    pr.work.is_decode_round = false;
    pr.work.rows = 512;
    pr.work.pos_begin = 0;

    const UnifiedPlan pf = planner.plan(pr);
    check(pf.ok && pf.manifest, "shared-pool repack test: 512-row prefill plan ok: " + pf.error);
    check(pf.move_to_decode_ms < 120.0,
          "shared-pool repack test: shared-pool return_to_decode avoids spurious full-arena VMM charge");
  }
}

// Multi-row stay-home prefill (FLYX_MAX_ROWS < rows < min_shape_rows): StayHome prices upgrading cold pinned
// expert_group weights to Keep::streamed alongside Keep::host_read under PrefillPricing, picking streamed when async
// H2D overlap beats serial in-place reads and keeping host_read on narrow rounds (rows <= FLYX_MAX_ROWS) or when
// mapped reads beat streaming under the cost model.
void test_stay_home_streams_cold_experts_for_multi_row() {
  MoeShape sh;
  sh.layers = 12;
  sh.experts = 64;
  sh.top_k = 6;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;  // 3 GiB experts + dense + head
  MoeRig rig(sh, 43);
  rig.hw.pcie_h2d_bytes_per_ms = 50.0e6;
  rig.hw.pcie_d2h_bytes_per_ms = 50.0e6;
  rig.hw.host_read_bytes_per_ms = 35.0e6;
  rig.hw.gpu_hbm_bytes_per_ms = 750.0e6;
  rig.hw.gpu_compute_flops_per_ms = 120.0e9;

  UnifiedPlanner planner;
  PlanRequest dr = rig.req;
  dr.state.budgets.device_bytes = 2400 * kMiB;
  dr.state.budgets.pinned_bytes = 6 * kGiB;
  dr.state.budgets.ram_bytes = 12 * kGiB;
  dr.work.is_decode_round = true;
  dr.work.rows = 1;
  dr.work.pos_begin = 1;
  const UnifiedPlan dec = planner.solve_decode_layout(dr, dr.work.post_ctx(), /*use_cache=*/false);
  check(dec.ok && dec.manifest, "stay-home stream experts: decode layout ok: " + dec.error);
  check(!dec.host_read_keys.empty(), "stay-home stream experts: decode has cold host_read experts");

  auto count_expert_keeps = [](const UnifiedPlan& p, int* res, int* hr, int* st) {
    *res = *hr = *st = 0;
    for (const auto& o : p.manifest->objects) {
      if (o.kind != ObjectKind::expert_group) continue;
      switch (p.walk_plan.keep[size_t(o.id)]) {
        case Keep::resident: ++(*res); break;
        case Keep::host_read: ++(*hr); break;
        case Keep::streamed: ++(*st); break;
        case Keep::lent: break;
      }
    }
  };

  // 1. Multi-row prompt (rows = 154, > FLYX_MAX_ROWS and < min_shape_rows = 512): streams cold experts.
  {
    PlanRequest pr = dr;
    pr.state.decode_budgets = dr.state.budgets;
    pr.state.weights_on_disk = false;
    pr.work.is_decode_round = false;
    pr.work.rows = 154;
    pr.work.pos_begin = 0;
    const UnifiedPlan pf = planner.plan(pr);
    check(pf.ok && pf.manifest, "stay-home stream experts: 154-row plan ok: " + pf.error);
    int res = 0, hr = 0, st = 0;
    count_expert_keeps(pf, &res, &hr, &st);
    check(st > 0 && hr == 0,
          "stay-home stream experts: 154-row prompt streams cold experts (res=" + std::to_string(res) +
              ", hr=" + std::to_string(hr) + ", st=" + std::to_string(st) + ")");
  }

  // 2. Narrow prompt (rows = 8 <= FLYX_MAX_ROWS): keeps cold experts in Keep::host_read (no narrow regression).
  {
    PlanRequest pr = dr;
    pr.state.decode_budgets = dr.state.budgets;
    pr.state.weights_on_disk = false;
    pr.work.is_decode_round = false;
    pr.work.rows = 8;
    pr.work.pos_begin = 0;
    const UnifiedPlan pf = planner.plan(pr);
    check(pf.ok && pf.manifest, "stay-home stream experts: 8-row plan ok: " + pf.error);
    int res = 0, hr = 0, st = 0;
    count_expert_keeps(pf, &res, &hr, &st);
    check(hr > 0 && st == 0,
          "stay-home stream experts: 8-row prompt keeps cold experts host_read (res=" + std::to_string(res) +
              ", hr=" + std::to_string(hr) + ", st=" + std::to_string(st) + ")");
  }

  // 3. Multi-row prompt where mapped reads strongly outrun H2D copies: cost model keeps Keep::host_read.
  {
    HardwareSpeeds fast_map = rig.hw;
    fast_map.pcie_h2d_bytes_per_ms = 5.0e6;
    fast_map.pcie_d2h_bytes_per_ms = 5.0e6;
    fast_map.host_read_bytes_per_ms = 200.0e6;
    UnifiedPlanner fast_map_planner;
    PlanRequest pr = dr;
    pr.speeds = &fast_map;
    pr.state.decode_budgets = dr.state.budgets;
    pr.state.weights_on_disk = false;
    pr.work.is_decode_round = false;
    pr.work.rows = 154;
    pr.work.pos_begin = 0;
    const UnifiedPlan pf = fast_map_planner.plan(pr);
    check(pf.ok && pf.manifest, "stay-home stream experts: fast-mapped 154-row plan ok: " + pf.error);
    int res = 0, hr = 0, st = 0;
    count_expert_keeps(pf, &res, &hr, &st);
    check(hr > 0 && st == 0,
          "stay-home stream experts: keeps host_read when mapped beats H2D (res=" + std::to_string(res) +
              ", hr=" + std::to_string(hr) + ", st=" + std::to_string(st) + ")");
  }

  // 4. Stay-home prefill preserves decode's keep_host_for_streaming on resident movable weights when
  //    host_tiers_fixed is set and pinned/RAM budgets fit (avoiding Prompt 1 Step C host-backing teardown).
  {
    UnifiedPlanner keep_planner;
    PlanRequest kdr = dr;
    kdr.state.host_tiers_fixed = true;
    kdr.state.single_copy_experts = false;
    const UnifiedPlan kdec = keep_planner.solve_decode_layout(kdr, kdr.work.post_ctx(), /*use_cache=*/false);
    check(kdec.ok && kdec.manifest, "stay-home dual-copy preserve: decode layout ok: " + kdec.error);
    int dec_dual_res = 0;
    for (const auto& o : kdec.manifest->objects) {
      if (o.kind == ObjectKind::dense_weights && kdec.walk_plan.keep[size_t(o.id)] == Keep::resident &&
          kdec.walk_plan.ownership[size_t(o.id)] == OwnershipPolicy::keep_host_for_streaming) {
        ++dec_dual_res;
      }
    }
    check(dec_dual_res > 0, "stay-home dual-copy preserve: decode keeps dual-copy dense mirrors");
    PlanRequest kpr = kdr;
    kpr.state.decode_budgets = kdr.state.budgets;
    kpr.state.weights_on_disk = false;
    kpr.work.is_decode_round = false;
    kpr.work.rows = 8;
    kpr.work.pos_begin = 0;
    const UnifiedPlan kpf = keep_planner.plan(kpr);
    check(kpf.ok && kpf.manifest, "stay-home dual-copy preserve: prefill plan ok: " + kpf.error);
    int pf_dual_res = 0, pf_single_res = 0;
    for (const auto& o : kpf.manifest->objects) {
      if (o.kind == ObjectKind::dense_weights && kpf.walk_plan.keep[size_t(o.id)] == Keep::resident) {
        if (kpf.walk_plan.ownership[size_t(o.id)] == OwnershipPolicy::keep_host_for_streaming) ++pf_dual_res;
        else ++pf_single_res;
      }
    }
    // The decode layout fills the pool, so the prompt gives up the dense blocks its workspace takes the place of.
    uint64_t workspace = 0;
    for (const auto& st : kpf.manifest->steps) workspace = std::max(workspace, st.workspace_bytes);
    const int displaced = int((workspace + kDenseBlockBytes - 1) / kDenseBlockBytes);
    check(pf_dual_res >= dec_dual_res - displaced && pf_single_res == 0,
          "stay-home dual-copy preserve: what the prefill keeps retains decode dual-copy ownership (dual=" +
              std::to_string(pf_dual_res) + " of " + std::to_string(dec_dual_res) + ", single=" +
              std::to_string(pf_single_res) + ")");

    // 5. Under tight prefill ram_bytes (pinned_bytes generous, but ram_bytes fits single_copy and NOT dual-copy),
    //    StayHome must keep the feasible single_copy plan rather than flipping to dual-copy and failing RAM.
    const uint64_t dual_ram = kpf.walk_result.host_peak_bytes + kpf.walk_result.private_pageable_bytes;
    PlanRequest tight_pr = kpr;
    tight_pr.state.budgets.ram_bytes = dual_ram > 512 * kMiB ? (dual_ram - 512 * kMiB) : (dual_ram / 2);
    const UnifiedPlan tight_pf = keep_planner.plan(tight_pr);
    check(tight_pf.ok && tight_pf.manifest,
          "stay-home dual-copy preserve: tight ram_bytes stays feasible via single_copy: " + tight_pf.error);
    const uint64_t tight_ram = tight_pf.walk_result.host_peak_bytes + tight_pf.walk_result.private_pageable_bytes;
    check(tight_ram <= tight_pr.state.budgets.ram_bytes,
          "stay-home dual-copy preserve: tight ram_bytes respected (" + std::to_string(tight_ram) + " <= " +
              std::to_string(tight_pr.state.budgets.ram_bytes) + ")");

    // 6. Nothing capping pinned memory (a pinned budget of 0, as the backend reports where neither a WDDM budget nor
    //    a commit limit applies) holds what a budget that fits does: the decode layout keeps the dense mirrors, and a
    //    stay-home prompt keeps decode's dual copies.
    const auto dense_resident = [](const UnifiedPlan& p, OwnershipPolicy own) {
      int n = 0;
      for (const auto& o : p.manifest->objects)
        n += o.kind == ObjectKind::dense_weights && p.walk_plan.keep[size_t(o.id)] == Keep::resident &&
             p.walk_plan.ownership[size_t(o.id)] == own;
      return n;
    };
    UnifiedPlanner free_planner;
    PlanRequest fdr = kdr;
    fdr.state.budgets.pinned_bytes = 0;
    const UnifiedPlan fdec = free_planner.solve_decode_layout(fdr, fdr.work.post_ctx(), /*use_cache=*/false);
    check(fdec.ok && fdec.manifest, "pinned budget 0: decode layout ok: " + fdec.error);
    check(fdec.ok && dense_resident(fdec, OwnershipPolicy::keep_host_for_streaming) == dec_dual_res,
          "pinned budget 0: the decode layout keeps the dual-copy dense mirrors (" +
              std::to_string(fdec.ok ? dense_resident(fdec, OwnershipPolicy::keep_host_for_streaming) : -1) + " of " +
              std::to_string(dec_dual_res) + ")");
    PlanRequest fpr = kpr;
    fpr.state.budgets.pinned_bytes = 0;
    const UnifiedPlan fpf = keep_planner.plan(fpr);
    check(fpf.ok && fpf.manifest, "pinned budget 0: prefill plan ok: " + fpf.error);
    check(fpf.ok && dense_resident(fpf, OwnershipPolicy::keep_host_for_streaming) == pf_dual_res &&
              dense_resident(fpf, OwnershipPolicy::single_copy) == 0,
          "pinned budget 0: a stay-home prompt keeps decode's dual copies (dual=" +
              std::to_string(fpf.ok ? dense_resident(fpf, OwnershipPolicy::keep_host_for_streaming) : -1) +
              ", single=" + std::to_string(fpf.ok ? dense_resident(fpf, OwnershipPolicy::single_copy) : -1) + ")");
  }
}

// A wide stay-home prompt prices its host-read cold experts as the backend says its passes read them.  The backend
// names the layers whose passes copy the routed experts onto the device once (FLYX_COLD_CAP_PASS_GATHER): there a
// prompt reads each touched expert once, at the mapped rate, and with the link's copy and mapped rates alike that beats
// streaming every cold expert through the arena, so the pass keeps reading them in place.  So does a layer that reads
// them in place at a measured pass rate.  The same rig with no caps stated, or in-place reads at no measured rate,
// takes the kernels to read every touched expert once per tile of rows, and streams them.
void test_stay_home_prices_the_backends_cold_reads() {
  MoeShape sh;
  sh.layers = 12;
  sh.experts = 64;
  sh.top_k = 6;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;
  MoeRig rig(sh, 43);
  rig.hw.pcie_h2d_bytes_per_ms = 22.0e6;
  rig.hw.pcie_d2h_bytes_per_ms = 24.0e6;
  rig.hw.host_read_bytes_per_ms = 24.0e6;
  rig.hw.gpu_hbm_bytes_per_ms = 1500.0e6;
  rig.hw.gpu_compute_flops_per_ms = 300.0e9;

  UnifiedPlanner planner;
  PlanRequest dr = rig.req;
  dr.state.budgets.device_bytes = 2400 * kMiB;
  dr.state.budgets.pinned_bytes = 6 * kGiB;
  dr.state.budgets.ram_bytes = 12 * kGiB;
  dr.work.is_decode_round = true;
  dr.work.rows = 1;
  dr.work.pos_begin = 1;
  const UnifiedPlan dec = planner.solve_decode_layout(dr, dr.work.post_ctx(), /*use_cache=*/false);
  check(dec.ok && dec.manifest, "stay-home cold reads: decode layout ok: " + dec.error);
  check(!dec.host_read_keys.empty(), "stay-home cold reads: decode has cold host_read experts");

  const auto expert_keeps = [&](const HardwareSpeeds& hw) {
    UnifiedPlanner p;
    PlanRequest pr = dr;
    pr.speeds = &hw;
    pr.state.decode_budgets = dr.state.budgets;
    pr.state.weights_on_disk = false;
    pr.work.is_decode_round = false;
    pr.work.rows = 154;
    pr.work.pos_begin = 0;
    const UnifiedPlan pf = p.plan(pr);
    check(pf.ok && pf.manifest, "stay-home cold reads: 154-row plan ok: " + pf.error);
    std::pair<int, int> hr_st{0, 0};
    if (!pf.manifest) return hr_st;
    for (const auto& o : pf.manifest->objects) {
      if (o.kind != ObjectKind::expert_group) continue;
      hr_st.first += pf.walk_plan.keep[size_t(o.id)] == Keep::host_read;
      hr_st.second += pf.walk_plan.keep[size_t(o.id)] == Keep::streamed;
    }
    return hr_st;
  };
  HardwareSpeeds gather = rig.hw;
  gather.cold_layer_caps.assign(size_t(sh.layers), FLYX_COLD_CAP_GPU_MAPPED | FLYX_COLD_CAP_PASS_GATHER);
  const auto [g_hr, g_st] = expert_keeps(gather);
  check(g_hr > 0 && g_st == 0, "stay-home cold reads: passes that copy the routed experts once read them in place (hr=" +
                                   std::to_string(g_hr) + ", st=" + std::to_string(g_st) + ")");
  const auto [u_hr, u_st] = expert_keeps(rig.hw);
  check(u_st > 0 && u_hr == 0, "stay-home cold reads: with no caps stated the tiled reads stream them (hr=" +
                                   std::to_string(u_hr) + ", st=" + std::to_string(u_st) + ")");
  // Layers whose passes read in place: stated only with the pass rate measured (the walk prices their expert reads at
  // it, HardwareSpeeds::pass_expert_read_bytes_per_ms; here it is the mapped rate).
  HardwareSpeeds in_place = rig.hw;
  in_place.cold_layer_caps.assign(size_t(sh.layers), FLYX_COLD_CAP_GPU_MAPPED);
  const auto [n_hr, n_st] = expert_keeps(in_place);
  check(n_st > 0 && n_hr == 0, "stay-home cold reads: in-place passes at no measured rate stream them (hr=" +
                                   std::to_string(n_hr) + ", st=" + std::to_string(n_st) + ")");
  in_place.pass_host_read_bytes_per_ms = in_place.host_read_bytes_per_ms;
  const auto [m_hr, m_st] = expert_keeps(in_place);
  check(m_hr > 0 && m_st == 0, "stay-home cold reads: in-place passes at a measured rate read them in place (hr=" +
                                   std::to_string(m_hr) + ", st=" + std::to_string(m_st) + ")");
}

// A stay-home prompt bills its host-read cold experts at the share of them a pass of its rows touches as measured on
// earlier prompts of its size (PromptTouchTable, priced into the prompt manifests the way the engine's builder does),
// not the model's share of independent uniform rows, which is ~1 at 154 rows of top-6 of 64.  One measured prompt that
// touched three experts in four: a touched expert's use reads its bytes, an untouched one's a byte, and the pass's
// host reads drop by exactly the difference.  The same planner serves the second prompt from no cache built under the
// model's share (PlanRequest::manifest_revision: here its wide-plan cache); a size no prompt was measured at keeps the
// model's share.
void test_stay_home_bills_the_measured_touch() {
  MoeShape sh;
  sh.layers = 12;
  sh.experts = 64;
  sh.top_k = 6;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;
  MoeRig rig(sh, 43);
  rig.hw.pcie_h2d_bytes_per_ms = 22.0e6;
  rig.hw.pcie_d2h_bytes_per_ms = 24.0e6;
  rig.hw.host_read_bytes_per_ms = 24.0e6;
  rig.hw.gpu_hbm_bytes_per_ms = 1500.0e6;
  rig.hw.gpu_compute_flops_per_ms = 300.0e9;
  rig.hw.cold_layer_caps.assign(size_t(sh.layers), FLYX_COLD_CAP_GPU_MAPPED | FLYX_COLD_CAP_PASS_GATHER);
  constexpr int kRows = 154;

  PromptTouchTable touch;
  const auto touched = [](int e) { return e % 4 != 0; };
  {
    std::vector<uint64_t> counts(size_t(sh.experts), 0);
    for (int e = 0; e < sh.experts; ++e) counts[size_t(e)] = touched(e) ? uint64_t(3 + e) : 0;
    for (int l = 0; l < sh.layers; ++l) touch.observe(l, kRows, counts);
  }
  check(touch.version() > 0, "measured touch: a size's first prompt moves the version");
  check(touch.share(0, 200, 0, 4) == std::optional<double>(0.75) && touch.share(0, 1, 1, 1) == std::nullopt &&
            touch.share(0, 4096, 1, 1) == std::nullopt,
        "measured touch: a range's share is its experts' mean at the measured size, none at another");

  const BuildManifestForRequestFn model_share = rig.req.build_manifest;
  UnifiedPlanner planner;
  PlanRequest dr = rig.req;
  dr.state.budgets.device_bytes = 2400 * kMiB;
  dr.state.budgets.pinned_bytes = 6 * kGiB;
  dr.state.budgets.ram_bytes = 12 * kGiB;
  dr.work.is_decode_round = true;
  dr.work.rows = 1;
  dr.work.pos_begin = 1;
  const UnifiedPlan dec = planner.solve_decode_layout(dr, dr.work.post_ctx(), /*use_cache=*/false);
  check(dec.ok && dec.manifest && !dec.host_read_keys.empty(), "measured touch: decode has cold host_read experts");

  PlanRequest pr = dr;
  pr.state.decode_budgets = dr.state.budgets;
  pr.state.weights_on_disk = false;
  pr.work.is_decode_round = false;
  pr.work.rows = kRows;
  pr.work.pos_begin = 0;
  const UnifiedPlan uni = planner.plan(pr);
  pr.build_manifest = [&](const ManifestRequest& mr) {
    ResourceManifest m = model_share(mr);
    if (mr.phase == interfaces::ManifestPhase::prefill) price_measured_expert_touch(&m, touch);
    return m;
  };
  pr.manifest_revision = touch.version();
  const UnifiedPlan mea = planner.plan(pr);
  check(uni.ok && uni.manifest && mea.ok && mea.manifest, "measured touch: both 154-row plans ok: " + uni.error +
                                                              mea.error);
  if (!uni.ok || !uni.manifest || !mea.ok || !mea.manifest) return;

  // Each plan's host-read expert uses as its walk bills them, and what the measured share makes of them.
  struct Reads {
    uint64_t billed = 0, measured = 0;
    std::set<uint64_t> keys;
  };
  const auto expert_reads = [&](const UnifiedPlan& p) {
    Reads r;
    for (const auto& st : p.manifest->steps) {
      for (const auto& u : st.uses) {
        const auto& o = p.manifest->objects[size_t(u.object)];
        if (o.kind != ObjectKind::expert_group || p.walk_plan.keep[size_t(u.object)] != Keep::host_read) continue;
        r.billed += u.read_in_place_bytes ? u.read_in_place_bytes : o.bytes;
        r.measured += touched(int(o.expert_first)) ? u.bytes : 1;
        r.keys.insert(object_key_of(o));
      }
    }
    return r;
  };
  const Reads ru = expert_reads(uni), rm = expert_reads(mea);
  check(!ru.keys.empty() && ru.keys == rm.keys, "measured touch: the stay-home plans read the same cold experts (" +
                                                    std::to_string(ru.keys.size()) + " and " +
                                                    std::to_string(rm.keys.size()) + ")");
  check(rm.billed == rm.measured && ru.billed > rm.billed,
        "measured touch: a touched expert bills its bytes, an untouched one a byte (billed " +
            std::to_string(rm.billed) + ", measured " + std::to_string(rm.measured) + ", model " +
            std::to_string(ru.billed) + ")");
  check(uni.walk_result.host_read_total - mea.walk_result.host_read_total == ru.billed - rm.billed,
        "measured touch: the pass's host reads drop by what the measured share leaves unread (" +
            std::to_string(uni.walk_result.host_read_total) + " -> " +
            std::to_string(mea.walk_result.host_read_total) + ")");

  // Another size: the measured prompt says nothing about it.
  PromptTouchTable other;
  std::vector<uint64_t> counts(size_t(sh.experts), 1);
  for (int l = 0; l < sh.layers; ++l) other.observe(l, 4096, counts);
  ManifestRequest mr;
  mr.rows = kRows;
  mr.pass_rows = kRows;
  mr.context = pr.work.max_ctx;
  mr.session_id = pr.work.session_id;
  ResourceManifest a = model_share(mr);
  ResourceManifest b = a;
  price_measured_expert_touch(&b, other);
  bool same = a.steps.size() == b.steps.size();
  for (size_t s = 0; same && s < a.steps.size(); ++s)
    for (size_t i = 0; same && i < a.steps[s].uses.size(); ++i)
      same = a.steps[s].uses[i].read_in_place_bytes == b.steps[s].uses[i].read_in_place_bytes;
  check(same, "measured touch: a prompt of another size keeps the model's share");
}

// A prompt's arena is placed against the decode pool as it is bound (RuntimeStateSnapshot::decode_pool), not against a
// fresh layout of the home plan's residents: earlier publishes and the expert cache's swaps leave the bound slots
// elsewhere.  The rig of test_shared_pool_repack_beats_stay_home, whose fresh layout puts head_weights at offset 0,
// where a 64-row stay-home arena evicts it; here the bound pool holds the head at the top instead, with the slots above
// it moved down, so the head stays resident and the slot now at offset 0 leaves the device.
void test_stay_home_places_the_arena_in_the_bound_pool() {
  MoeShape sh;
  sh.layers = 8;
  sh.experts = 32;
  sh.top_k = 4;
  sh.attention_every = 4;
  sh.expert_bytes_per_layer = 256 * kMiB;
  MoeRig rig(sh, 31);
  rig.hw.vmm = VmmCostModel{2 * kMiB, 0.05, 0.25, 0.10};
  rig.hw.pcie_h2d_bytes_per_ms = 50.0e6;
  rig.hw.pcie_d2h_bytes_per_ms = 50.0e6;
  rig.hw.host_read_bytes_per_ms = 50.0e6;
  rig.hw.gpu_hbm_bytes_per_ms = 750.0e6;

  UnifiedPlanner planner;
  PlanRequest dr = rig.req;
  dr.state.budgets.device_bytes = 2200 * kMiB;
  dr.state.budgets.pinned_bytes = 4 * kGiB;
  dr.state.budgets.ram_bytes = 12 * kGiB;
  dr.state.vmm_cost = rig.hw.vmm;
  dr.work.is_decode_round = true;
  dr.work.rows = 1;
  dr.work.pos_begin = 1;
  const UnifiedPlan dec = planner.solve_decode_layout(dr, dr.work.post_ctx(), /*use_cache=*/false);
  check(dec.ok && dec.manifest, "bound pool arena: decode layout ok: " + dec.error);
  if (!dec.ok || !dec.manifest) return;

  auto live = std::make_shared<ActiveWeightLayout>();
  live->known_classes_mask = dr.state.active_classes_mask;
  PoolLayoutRequest lreq;
  for (const auto& o : dec.manifest->objects) {
    if (is_weight_object_kind(o.kind) && o.bytes > 0 && dec.walk_plan.keep[size_t(o.id)] == Keep::resident) {
      live->resident[object_key_of(o)] = ActiveWeightLayout::Entry{o.bytes, /*single_copy=*/false};
      lreq.objects.push_back(o.id);
    }
  }
  const PoolLayout fresh = build_pool_layout(*dec.manifest, lreq);
  check(fresh.valid && !fresh.slots.empty() &&
            dec.manifest->objects[size_t(fresh.slots.front().object_id)].kind == ObjectKind::head_weights,
        "bound pool arena: a fresh layout puts head_weights at offset 0");
  if (!fresh.valid || fresh.slots.empty()) return;
  // The bound pool: the head at the top, every other slot moved down by the head's slot.
  auto bound = std::make_shared<BoundPool>();
  const uint64_t head_room = (fresh.slots.front().bytes + kPoolSlotAlignment - 1) & ~(kPoolSlotAlignment - 1);
  for (size_t i = 1; i < fresh.slots.size(); ++i) {
    const PoolSlotLayout& s = fresh.slots[i];
    bound->slots.push_back({object_key_of(dec.manifest->objects[size_t(s.object_id)]), s.offset - head_room, s.bytes,
                            s.object_id, false});
  }
  const PoolSlotLayout& head = fresh.slots.front();
  const uint64_t head_at = (fresh.end_bytes - head_room + kPoolSlotAlignment - 1) & ~(kPoolSlotAlignment - 1);
  bound->slots.push_back(
      {object_key_of(dec.manifest->objects[size_t(head.object_id)]), head_at, head.bytes, head.object_id, false});
  bound->end_bytes = head_at + head.bytes;
  bound->seal();
  const uint64_t low_key = bound->slots.front().key;

  PlanRequest pr = dr;
  pr.state.decode_budgets = dr.state.budgets;
  pr.state.weights_on_disk = false;
  pr.state.active_weights = live;
  pr.state.decode_pool = bound;
  pr.work.is_decode_round = false;
  pr.work.rows = 64;
  pr.work.pos_begin = 0;
  const UnifiedPlan pf = planner.plan(pr);
  check(pf.ok && pf.manifest, "bound pool arena: 64-row stay-home plan ok: " + pf.error);
  if (!pf.ok || !pf.manifest) return;
  Keep head_keep = Keep::lent, low_keep = Keep::lent;
  for (const auto& o : pf.manifest->objects) {
    if (o.kind == ObjectKind::head_weights) head_keep = pf.walk_plan.keep[size_t(o.id)];
    if (object_key_of(o) == low_key) low_keep = pf.walk_plan.keep[size_t(o.id)];
  }
  check(head_keep == Keep::resident, "bound pool arena: head_weights, at the top of the bound pool, stays resident");
  check(low_keep != Keep::resident && low_keep != Keep::lent,
        "bound pool arena: the weight at offset 0 of the bound pool leaves the device for the arena");
}

}  // namespace

// The room every session keeps for prompt passes on its bound decode layout (UnifiedPlanner::bound_pass_room), on a
// MoE whose decode layout keeps the experts it leaves off the device in pageable host memory, a publish costing half a
// second past its copies.  A width's quote: the decode layout solved with what that room takes for three sessions off
// the device, and what a pass of its rows saves on it (bound_pass_saving_ms: the groups its rows route to staged, where
// the prompt's own layout streams every pageable group and publishes twice; on a layout holding every expert, the two
// publishes alone; on both, the round graphs the publish back drops).  Where a row's room displaces few experts (here
// 48 KiB a row for 18 GiB of experts; NemoChonk Flash: about a MiB a row for each session against 210 GB) the room for
// passes of 1,024 rows and more pays over a conversation's rounds; where a row displaces many experts every round
// slows more, over those rounds, than its passes save, and none is kept.
void test_bound_pass_width_quotes() {
  MoeShape sh;
  sh.layers = 12;
  sh.experts = 128;
  sh.top_k = 10;
  sh.expert_bytes_per_layer = 128 * 12 * kMiB;  // 12 MiB an expert
  MoeRig rig(sh);
  // The routed experts a row, which the pageable stage's price reads (price_bound_pass_stage).
  rig.req.estimate_step_work = [k = sh.top_k](const ResourceManifest& m, int s, int, int64_t ctx) {
    StepWorkEstimate w = estimate_manifest_step_work(m, s, ctx);
    w.moe_top_k = k;
    return w;
  };
  rig.req.state.budgets.device_bytes = 12 * kGiB;
  rig.req.work.rows = 1;
  rig.req.work.pos_begin = 4096;
  rig.req.work.is_decode_round = true;
  rig.req.publish_overhead_ms = 500.0;
  UnifiedPlanner planner;
  // A decode layout holding every expert on the device: a pass on it saves its own layout's two publishes.
  {
    PlanRequest all = rig.req;
    all.state.budgets.device_bytes = 64 * kGiB;
    all.state.decode_budgets = all.state.budgets;
    const UnifiedPlan d = planner.solve_decode_layout(all, all.work.post_ctx(), /*use_cache=*/false);
    PlanRequest pass = all;
    pass.work.rows = 64;
    pass.work.pos_begin = 0;
    pass.work.is_decode_round = false;
    const auto saved = d.ok ? bound_pass_saving_ms(d, pass, 64) : std::nullopt;
    check(saved && std::abs(*saved - (2.0 * all.publish_overhead_ms + kLayoutGraphRecaptureMs)) < 1e-9,
          "bound pass room: every expert on the device, a pass saves its own layout's two publishes and the round "
          "graphs the publish back drops (" +
              std::to_string(saved.value_or(-1.0)) + " ms)");
  }
  const UnifiedPlan first = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/false);
  check(first.ok, "bound pass room: plan ok: " + first.error);
  if (!first.ok) return;
  rig.req.state.host_tiers_fixed = true;
  for (const auto& o : first.manifest->objects)
    if (o.kind == ObjectKind::expert_group) rig.req.state.fixed_host_pageable_keys.insert(o.key);
  const uint64_t budget = rig.req.state.budgets.device_bytes;
  constexpr uint64_t kSessions = 3;
  auto quote = [&](int rows, uint64_t row_bytes) {
    PlanRequest r = rig.req;
    BoundPassWidthQuote q{rows, uint64_t(rows) * row_bytes * kSessions, 0.0, std::nullopt};
    r.state.budgets.device_bytes = budget - std::min(budget, q.device_bytes);
    r.state.decode_budgets = r.state.budgets;
    r.work.bound_pass_rows = rows;
    const UnifiedPlan d = planner.solve_decode_layout(r, r.work.post_ctx(), /*use_cache=*/false);
    q.token_ms = d.ok ? d.exec_ms : 1e300;
    if (!d.ok) return q;
    PlanRequest pass = r;
    pass.work.rows = rows;
    pass.work.pos_begin = 0;
    pass.work.is_decode_round = false;
    q.saved_ms = bound_pass_saving_ms(d, pass, rows);
    return q;
  };
  const double base_ms = quote(0, 0).token_ms;
  auto choose = [&](const char* what, uint64_t row_bytes) {
    std::vector<BoundPassWidthQuote> quotes;
    for (int rows = 2 * FLYX_MAX_ROWS; rows <= 4096 && uint64_t(rows) * row_bytes * kSessions < budget; rows *= 2)
      quotes.push_back(quote(rows, row_bytes));
    const int chosen = choose_bound_pass_rows(quotes, base_ms, kPriorPassTokens, 0.0);
    std::printf("bound pass room, %s (a token %.3f ms without it): %d rows;", what, base_ms, chosen);
    for (const auto& q : quotes)
      std::printf(" %d: %.0f MiB, a token %.3f ms, saves %.0f ms;", q.rows, double(q.device_bytes) / double(kMiB),
                  q.token_ms, q.saved_ms.value_or(-1.0));
    std::printf("\n");
    return std::make_pair(chosen, quotes);
  };
  const auto [cheap, cheap_quotes] = choose("16 KiB a row", 16 * 1024);
  const auto [dear, dear_quotes] = choose("64 MiB a row", 64 * kMiB);
  bool saves = !cheap_quotes.empty();
  for (const auto& q : cheap_quotes) saves = saves && q.saved_ms && *q.saved_ms > 0.0;
  check(saves, "bound pass room: a pass on the bound layout saves what its own layout costs more, at every width");
  check(cheap >= 1024, "bound pass room: 16 KiB a row keeps room for passes of 1,024 rows or more (" +
                           std::to_string(cheap) + ")");
  check(!dear_quotes.empty() && dear == 0,
        "bound pass room: where a row displaces 64 MiB of experts the rounds lose more than the passes save: none (" +
            std::to_string(dear) + " rows)");
}

// The room on a model the device holds whole (NemoChonk Nano resident: 54 GB of weights, 41 GB past them): the
// rounds lose nothing to it, and what keeps it from growing is what the load promises.  The load holds eight
// full-context sessions there (Scheduler::load's count, kDefaultSessions); a width is quoted only while eight sessions
// keep their K/V and its room beside every weight (BoundPassSessionPromise), however little a round would lose: the
// widest such, not the widest the decode budget holds for two.  Where the K/V of the eight takes all the device holds
// past the weights, no width; where the layout keeps experts off the device, the committed session is the promise and
// the rounds price the room.
void test_bound_pass_room_keeps_full_context_sessions() {
  MoeShape sh;
  sh.layers = 12;
  sh.experts = 128;
  sh.top_k = 10;
  sh.expert_bytes_per_layer = 128 * 12 * kMiB;
  MoeRig rig(sh);
  rig.req.estimate_step_work = [k = sh.top_k](const ResourceManifest& m, int s, int, int64_t ctx) {
    StepWorkEstimate w = estimate_manifest_step_work(m, s, ctx);
    w.moe_top_k = k;
    return w;
  };
  rig.req.state.budgets.device_bytes = 64 * kGiB;
  rig.req.state.decode_budgets = rig.req.state.budgets;
  rig.req.work.rows = 1;
  rig.req.work.pos_begin = 4096;
  rig.req.work.is_decode_round = true;
  rig.req.publish_overhead_ms = 500.0;
  UnifiedPlanner planner;
  const UnifiedPlan decode = planner.solve_decode_layout(rig.req, rig.req.work.post_ctx(), /*use_cache=*/false);
  check(decode.ok && holds_every_weight(decode), "full-context room: the decode layout holds every weight");
  if (!decode.ok) return;
  constexpr uint64_t kRowBytes = kMiB;  // a session's room a row
  BoundPassSessionPromise promise;
  promise.decode_budget = rig.req.state.budgets.device_bytes;
  promise.held_bytes = decode.held_peak_bytes;
  promise.holds_every_weight = holds_every_weight(decode);
  promise.bill_bytes = 256 * kMiB;
  promise.committed_sessions = 1;
  promise.decode_sessions = 2;
  promise.ceiling = 8;
  // Eight sessions' K/V and arenas leave 1.5 GiB a session past the weights: room for 1,024 rows, not 2,048.
  const uint64_t beside = promise.decode_budget + promise.bill_bytes - promise.held_bytes;
  promise.session_bytes = (beside - 8 * (kGiB + kGiB / 2)) / 8;
  check(promise.full_sessions() == 8, "full-context room: eight sessions at full context beside every weight (" +
                                          std::to_string(promise.full_sessions()) + ")");
  auto choose = [&](const BoundPassSessionPromise& p, uint64_t* widest_quoted) {
    std::vector<BoundPassWidthQuote> quotes;
    for (int rows = 2 * FLYX_MAX_ROWS; rows <= 4096; rows *= 2) {
      const uint64_t room = uint64_t(rows) * kRowBytes;
      const std::optional<uint64_t> budget = p.budget_with_room(room);
      if (!budget) break;
      PlanRequest r = rig.req;
      r.state.budgets.device_bytes = *budget;
      r.state.decode_budgets = r.state.budgets;
      r.work.bound_pass_rows = rows;
      const UnifiedPlan d = planner.solve_decode_layout(r, r.work.post_ctx(), /*use_cache=*/false);
      if (!d.ok) break;
      PlanRequest pass = r;
      pass.work.rows = rows;
      pass.work.pos_begin = 0;
      pass.work.is_decode_round = false;
      quotes.push_back({rows, room * uint64_t(p.full_sessions()), d.exec_ms, bound_pass_saving_ms(d, pass, rows)});
      *widest_quoted = uint64_t(rows);
    }
    return choose_bound_pass_rows(quotes, decode.exec_ms, kPriorPassTokens, 0.0);
  };
  uint64_t quoted = 0;
  const int kept = choose(promise, &quoted);
  check(kept == 1024 && quoted == 1024,
        "full-context room: the widest room eight full-context sessions keep beside every weight, 1,024 rows (" +
            std::to_string(kept) + " kept, " + std::to_string(quoted) + " quoted)");
  check(8 * (promise.session_bytes + uint64_t(kept) * kRowBytes) <= beside,
        "full-context room: the eight sessions' K/V and rooms fit beside every weight");
  // Priced for the two sessions the decode layouts are solved for alone, the room would grow to 4,096 rows.
  BoundPassSessionPromise two = promise;
  two.ceiling = 1;
  two.session_bytes = 0;
  uint64_t two_quoted = 0;
  check(choose(two, &two_quoted) == 4096,
        "full-context room: without the promise, the decode budget for two sessions holds 4,096 rows");
  // The eight sessions' K/V takes all there is past the weights: no room at all, however cheap for the rounds.
  BoundPassSessionPromise full = promise;
  full.session_bytes = beside / 8;
  uint64_t full_quoted = 0;
  check(full.full_sessions() == 8 && !full.budget_with_room(kMiB) && choose(full, &full_quoted) == 0,
        "full-context room: eight sessions' K/V taking all past the weights leaves no room");
  // A layout keeping weights off the device promises the committed session: its room comes off the decode budget, as
  // the rounds price it.
  BoundPassSessionPromise off = promise;
  off.holds_every_weight = false;
  const auto off_budget = off.budget_with_room(kGiB);
  check(off.full_sessions() == 1 && off_budget && *off_budget == off.decode_budget - 2 * kGiB,
        "full-context room: experts off the device, the committed session promised, two rooms off the budget");
}

// plan::price_layout_rounds and plan::layout_rate on a hand-made decode layout: a target of an embed, one dense layer
// with its K/V and a head, and the drafters' weights in three parts, a context part whose step may wait (16 MiB), one
// whose step may not (32 MiB) and a draft part (512 MiB), every object on the device.  The device reads 512 MiB a
// millisecond and a launch costs 0.01 ms: the parts read in 1/32, 1/16 and 1 ms, a draft step's launches cost 0.12 ms
// and the least a step reads (8 MiB) 1/64 ms.  A round costs the target's share for its rows (price_decode_round on
// the same layout) and the sums written out below.
void test_layout_round_prices() {
  using interfaces::ObjectLocation;
  using interfaces::OwnerKind;
  using interfaces::ResourceObject;
  using interfaces::ResourceStep;
  using interfaces::StepKind;
  using interfaces::StepUse;
  constexpr int kContext = 64;
  HardwareSpeeds sp = HardwareSpeeds::conservative_defaults();
  sp.gpu_hbm_bytes_per_ms = 512.0 * double(kMiB);
  sp.gpu_launch_overhead_ms = 0.01;
  const EstimateWorkForStepFn estimate = [](const ResourceManifest& m, int s, int rows, int64_t ctx) {
    StepWorkEstimate w;
    const bool layer = m.steps[size_t(s)].kind == StepKind::layer;
    w.weight_read_bytes = (layer ? 256.0 : 64.0) * double(kMiB);
    w.kv_read_bytes = layer ? double(ctx) * 4096.0 : 0.0;
    w.compute_flops = double(std::max(rows, 1)) * 30.0e9;
    w.launch_count = 4;
    return w;
  };
  // Where a layout has two groups of 64 experts and 64 MiB: an expert layer of the drafter's own (layer 1) that its
  // draft round reads, or the target's layer (layer 0), which its layer step reads.
  enum class Experts { none, drafter_own, target };
  // `mib`: the drafters' parts (waiting context, context, draft), 0 leaving one out.
  const auto layout_of = [](std::array<uint64_t, 3> mib, Experts experts = Experts::none) {
    auto m = std::make_shared<ResourceManifest>();
    const auto add = [&](ObjectKind kind, OwnerKind owner, int index, uint64_t bytes_mib, int part = 0) {
      ResourceObject o;
      o.kind = kind;
      o.owner = {owner, index};
      o.bytes = bytes_mib * kMiB;
      o.part = part;
      return m->add_object(o);
    };
    const auto use = [&](int id) { return StepUse{id, 0, m->objects[size_t(id)].bytes}; };
    const auto step = [&](StepKind kind, std::vector<StepUse> uses) {
      ResourceStep st;
      st.kind = kind;
      st.rows = 1;
      if (kind == StepKind::layer) st.visit = st.physical_layer = 0;
      st.uses = std::move(uses);
      m->steps.push_back(st);
    };
    const int embed = add(ObjectKind::embed_weights, OwnerKind::model, 0, 64);
    const int dense = add(ObjectKind::dense_weights, OwnerKind::layer, 0, 256);
    const int kv = add(ObjectKind::kv_exact, OwnerKind::visit, 0, 128);
    const int head = add(ObjectKind::head_weights, OwnerKind::model, 0, 64);
    std::vector<StepUse> layer_uses{use(dense), use(kv)}, draft;
    for (int part = 0; part < 3; ++part) {
      if (mib[size_t(part)] == 0) continue;
      const int id = add(ObjectKind::drafter_weights, OwnerKind::model, 0, mib[size_t(part)], part);
      m->objects[size_t(id)].read_by_context = part < 2;
      m->objects[size_t(id)].context_may_wait = part == 0;
      draft.push_back(use(id));
    }
    for (int group = 0; experts != Experts::none && group < 2; ++group) {
      const bool own = experts == Experts::drafter_own;
      const int id = add(ObjectKind::expert_group, OwnerKind::layer, own ? 1 : 0, 64, group);
      m->objects[size_t(id)].expert_first = 64 * group;
      m->objects[size_t(id)].expert_count = 64;
      (own ? draft : layer_uses).push_back(use(id));
    }
    step(StepKind::embed, {use(embed)});
    step(StepKind::layer, std::move(layer_uses));
    step(StepKind::head, {use(head)});
    m->visits = 1;
    if (!draft.empty()) step(StepKind::drafter_round, std::move(draft));
    UnifiedPlan p;
    p.ok = true;
    p.walk_plan.keep.assign(m->objects.size(), Keep::resident);
    p.manifest = std::move(m);
    return p;
  };
  // The rounds: plain decoding, a block drafter's 8 drafts (4 tokens expected), a sequential drafter's 3 (2.5), and
  // lookups of 3 and 15.
  LayoutRounds rounds;
  rounds.plans.resize(3);
  rounds.plans[1].width = 8, rounds.plans[1].drafter = 0, rounds.plans[1].tokens = 4.0;
  rounds.plans[2].width = 3, rounds.plans[2].drafter = 1, rounds.plans[2].sequential = true;
  rounds.plans[2].tokens = 2.5;
  rounds.lookup_widths = {3, 15};
  rounds.estimate = estimate;
  rounds.speeds = &sp;
  // The target's share of a round of `rows` rows on `p`, by the rounds' heat and CPU MLP fits and the cache layers
  // `cache`.
  const auto target = [&](const UnifiedPlan& p, const LayoutRounds& r, int rows, const std::vector<int>& cache = {}) {
    DecodeRoundModel model;
    model.manifest = p.manifest.get();
    model.walk = &p.walk_plan;
    model.locations = &p.object_locations;
    model.estimate = r.estimate;
    model.heat = r.heat;
    model.speeds = r.speeds;
    model.dense_cpu = r.dense_cpu;
    model.cache_layers = &cache;
    return price_decode_round(model, rows, kContext).ms;
  };
  const auto close_to = [](double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); };
  const auto price = [&](const LayoutRounds& r, const UnifiedPlan& p, int sessions = 1) {
    return price_layout_rounds(r, p, *p.manifest, kContext, /*cache_layers=*/{}, sessions);
  };

  // The context parts take 3/32 ms a round; a pass over every part 35/32 ms and its launches, 1.21375 ms; a
  // sequential step 12% of the parts and its launches, 0.25125 ms.
  constexpr double kContextMs = 0.09375, kPassMs = 1.21375, kStepMs = 0.25125;
  const UnifiedPlan held = layout_of({16, 32, 512});
  const auto T = [&](int rows) { return target(held, rounds, rows); };
  const LayoutRoundPrices one = price(rounds, held);
  check(one.ms.size() == 3 && one.lookup_ms.size() == 2 && T(1) > 0.05 && T(4) > T(1) && T(16) > T(9),
        "round prices: one for each round plan and each lookup width, the target's share growing with the rows");
  check(close_to(one.ms[0], T(1) + kContextMs), "round prices: a plain round, the target's row and the context parts");
  check(close_to(one.ms[1], T(9) + kContextMs + kPassMs * 1.32),
        "round prices: a block drafter's 8 drafts, one pass over its parts and 4% of one for each draft");
  check(close_to(one.ms[2], T(4) + kContextMs + 3.0 * kStepMs),
        "round prices: a sequential drafter's 3 drafts, three steps of 12% of its parts");
  check(close_to(one.lookup_ms[0], T(4) + kContextMs) && close_to(one.lookup_ms[1], T(16) + kContextMs),
        "round prices: lookup rounds, the target's rows and the context parts");

  // The waiting part (1/32 ms) read once for 4 rows: a quarter of it in a plain round, once in a lookup of 3, four
  // times in a lookup of 15, whole in a round that drafts.
  rounds.context_read_rows = 4;
  const LayoutRoundPrices by_rows = price(rounds, held);
  check(close_to(by_rows.ms[0], T(1) + 0.0625 + 0.03125 / 4.0) &&
            close_to(by_rows.lookup_ms[0], T(4) + 0.0625 + 0.03125) &&
            close_to(by_rows.lookup_ms[1], T(16) + 0.0625 + 0.125),
        "round prices: the waiting context weights by the rows a read serves, in the rounds no drafter drafts");
  check(close_to(by_rows.ms[1], one.ms[1]) && close_to(by_rows.ms[2], one.ms[2]),
        "round prices: a round that drafts reads the waiting context weights whole");
  rounds.context_read_rows = 0;

  // The draft part read in place from pinned host memory: the pass and the steps read it there, each draft more of a
  // block is priced from device memory.
  UnifiedPlan in_place = held;
  in_place.walk_plan.keep.back() = Keep::host_read;
  in_place.walk_plan.host_tier.assign(in_place.walk_plan.keep.size(), int8_t(FLYX_RES_HOST_PINNED));
  const double in_place_ms = kContextMs + 512.0 * double(kMiB) / DenseRates::of(sp).mapped_bytes_per_ms;
  const LayoutRoundPrices in_host = price(rounds, in_place);
  check(in_place_ms > 1.09375 && close_to(in_host.ms[0], one.ms[0]) &&
            close_to(in_host.ms[1], T(9) + kContextMs + in_place_ms + 0.12 + 0.32 * kPassMs) &&
            close_to(in_host.ms[2], T(4) + kContextMs + 3.0 * (0.12 * in_place_ms + 0.12)),
        "round prices: the draft part in host memory, read there by the rounds that draft alone");
  UnifiedPlan unsolved = in_place;
  unsolved.ok = false;
  const LayoutRoundPrices bare = price_layout_rounds(rounds, UnifiedPlan{}, *in_place.manifest, kContext, {});
  check(price(rounds, unsolved).ms == one.ms && bare.ms == one.ms && bare.lookup_ms == one.lookup_ms,
        "round prices: a layout not solved, or a manifest alone, every object priced on the device");

  // An expert layer of the drafter's own (top-4 of 128): its parts whole in each step, and what a step of one row
  // touches of the experts, 2 MiB of each group, 1/128 ms.
  interfaces::ModuleNode own_tree, own_moe;
  own_moe.kind = interfaces::ModuleKind::moe;
  own_moe.physical_layer = 1;
  own_moe.dims.n_experts = 128;
  own_moe.dims.top_k = 4;
  own_tree.children.push_back(own_moe);
  const UnifiedPlan own = layout_of({16, 32, 512}, Experts::drafter_own);
  rounds.model_tree = &own_tree;
  const LayoutRoundPrices routed = price(rounds, own);
  check(close_to(routed.ms[2], target(own, rounds, 4) + kContextMs + 3.0 * (kPassMs + 0.0078125)) &&
            close_to(routed.ms[1], target(own, rounds, 9) + kContextMs + kPassMs * 1.32),
        "round prices: a sequential drafter's own experts, what each step touches beside its parts read whole");
  rounds.model_tree = nullptr;

  // The target's share as price_decode_round reads the expert heat, the CPU's MLP fits and the cache layers: a target
  // layer of two groups of 64 experts read in place from pinned host memory beside a dense layer on the CPU, whose
  // MLP (192 MiB of its 256) the CPU runs where the rounds carry its fit, read in place where they do not.  The heat
  // routes the rows to the first group, fewer distinct experts read; a cache on the layer, with no heat, reads its
  // experts from device memory.  Each changes the price of a lookup round's 16 rows.
  UnifiedPlan on_host = layout_of({16, 32, 512}, Experts::target);
  on_host.object_locations.assign(on_host.manifest->objects.size(), ObjectLocation::resident);
  for (const ResourceObject& o : on_host.manifest->objects) {
    if (o.kind != ObjectKind::expert_group && o.kind != ObjectKind::dense_weights) continue;
    on_host.walk_plan.keep[size_t(o.id)] = Keep::host_read;
    if (o.kind == ObjectKind::dense_weights) on_host.object_locations[size_t(o.id)] = ObjectLocation::host_compute;
  }
  std::vector<DenseCpuFit> fits(1);
  fits[0].physical_layer = 0;
  fits[0].mlp_bytes = 192 * kMiB;
  fits[0].mlp_flops_per_row = double(192 * kMiB);
  fits[0].hidden = 2048;
  fits[0].executable = fits[0].bit_exact = true;
  ExpertHeatTable heat;
  std::vector<uint64_t> counts(128, 1);
  for (int e = 0; e < 64; ++e) counts[size_t(e)] = 200;
  heat.observe_decode(0, counts);
  LayoutRounds on_cpu = rounds;
  on_cpu.dense_cpu = &fits;
  LayoutRounds hot = on_cpu;
  hot.heat = &heat;
  const std::vector<int> cached = {0};
  // The lookup rounds, of 4 rows and of 16: the target's share and the context parts.
  const auto lookups_read = [&](const LayoutRounds& r, const std::vector<int>& cache) {
    const LayoutRoundPrices p = price_layout_rounds(r, on_host, *on_host.manifest, kContext, cache);
    return close_to(p.lookup_ms[0], target(on_host, r, 4, cache) + kContextMs) &&
           close_to(p.lookup_ms[1], target(on_host, r, 16, cache) + kContextMs);
  };
  const double read_in_place = target(on_host, rounds, 16), run_on_cpu = target(on_host, on_cpu, 16);
  check(lookups_read(on_cpu, {}) && run_on_cpu != read_in_place,
        "round prices: the CPU's MLP fits, the dense layer's MLP priced as the CPU runs it");
  check(heat.has_signal(0) && lookups_read(hot, {}) && target(on_host, hot, 16) < run_on_cpu,
        "round prices: the expert heat, fewer distinct experts read where the routes are skewed");
  check(lookups_read(on_cpu, cached) && target(on_host, on_cpu, 16, cached) < run_on_cpu,
        "round prices: the cache layers, a cached layer's experts read from device memory");

  // The least a draft step reads (8 MiB, 1/64 ms) for a drafter of 1 MiB, and the bytes the model's description
  // states (256 MiB, 0.5 ms) for a manifest with no drafter's weights.
  const UnifiedPlan tiny = layout_of({0, 0, 1});
  const LayoutRoundPrices least = price(rounds, tiny);
  check(close_to(least.ms[1], target(tiny, rounds, 9) + 0.135625 * 1.32) &&
            close_to(least.ms[2], target(tiny, rounds, 4) + 3.0 * 0.135625),
        "round prices: a drafter of 1 MiB, each step at the least read");
  const UnifiedPlan target_only = layout_of({0, 0, 0});
  rounds.described_drafter_bytes = 256.0 * double(kMiB);
  const LayoutRoundPrices described = price(rounds, target_only);
  check(close_to(described.ms[0], target(target_only, rounds, 1)) &&
            close_to(described.ms[1], target(target_only, rounds, 9) + 0.62 * 1.32) &&
            close_to(described.ms[2], target(target_only, rounds, 4) + 3.0 * 0.18),
        "round prices: no drafter's weights in the manifest, the bytes the description states from device memory");
  check(price(rounds, held).ms == one.ms, "round prices: the description's bytes not read where the manifest has them");
  // A device that reads less than 50 MB a millisecond and reports no launch overhead: 50 MB and 0.002 ms a launch.
  HardwareSpeeds slow = sp;
  slow.gpu_hbm_bytes_per_ms = 10.0e6;
  slow.gpu_launch_overhead_ms = 0.0;
  LayoutRounds on_slow = rounds;
  on_slow.speeds = &slow;
  check(close_to(price(on_slow, target_only).ms[1],
             target(target_only, on_slow, 9) + (256.0 * double(kMiB) / 50.0e6 + 0.024) * 1.32),
        "round prices: the least device rate and launch overhead a draft step is priced at");
  // No step work: the target's rounds at the least price.
  LayoutRounds unpriced = rounds;
  unpriced.estimate = {};
  unpriced.described_drafter_bytes = 0.0;
  const LayoutRoundPrices nothing = price(unpriced, target_only);
  check(nothing.ms[0] == 0.05 && nothing.lookup_ms[0] == 0.05 && nothing.lookup_ms[1] == 0.05 &&
            close_to(nothing.ms[1], 0.05 + 0.135625 * 1.32),
        "round prices: nothing to price the target by, each round at the least price and its draft steps");
  // Step work of nothing: the target's share is its three steps' launches, 0.03 ms, under the least price.
  LayoutRounds idle = unpriced;
  idle.estimate = [](const ResourceManifest&, int, int, int64_t) { return StepWorkEstimate{}; };
  const LayoutRoundPrices floored = price(idle, target_only);
  check(close_to(target(target_only, idle, 1), 0.03) && floored.ms[0] == 0.05 && floored.lookup_ms[0] == 0.05 &&
            floored.lookup_ms[1] == 0.05,
        "round prices: a round the target's share prices under the least price, at the least price");
  rounds.described_drafter_bytes = 0.0;

  // Five sessions decoding together.  Rounds that share a launch go out as many as 16 rows hold: the five plain rows
  // in one, each round of 9 rows in its own, the rounds of 4 rows four and one.  The drafters' reads are each
  // session's own.
  const LayoutRoundPrices five = price(rounds, held, 5);
  check(close_to(five.ms[0], T(5) + 5.0 * kContextMs) &&
            close_to(five.ms[1], 5.0 * T(9) + 5.0 * (kContextMs + kPassMs * 1.32)) &&
            close_to(five.ms[2], T(16) + T(4) + 5.0 * (kContextMs + 3.0 * kStepMs)) &&
            close_to(five.lookup_ms[0], T(16) + T(4) + 5.0 * kContextMs) &&
            close_to(five.lookup_ms[1], 5.0 * T(16) + 5.0 * kContextMs),
        "round prices: five sessions whose rounds share a launch, as many together as its rows hold");
  // A lookup of 31 drafts, 32 rows, is wider than a launch: each session's round goes out on its own.
  LayoutRounds wide = rounds;
  wide.lookup_widths = {31};
  check(close_to(price(wide, held, 5).lookup_ms[0], 5.0 * T(32) + 5.0 * kContextMs),
        "round prices: five sessions' rounds wider than a launch, each in a launch of its own");
  UnifiedPlan staged = held;
  staged.walk_result.pageable_stage_bytes = kMiB;
  const LayoutRoundPrices apart = price(rounds, staged, 5);
  check(close_to(apart.ms[0], 5.0 * one.ms[0]) && close_to(apart.ms[1], 5.0 * one.ms[1]) &&
            close_to(apart.ms[2], 5.0 * one.ms[2]) && close_to(apart.lookup_ms[0], 5.0 * one.lookup_ms[0]) &&
            close_to(apart.lookup_ms[1], 5.0 * one.lookup_ms[1]),
        "round prices: five sessions on a layout that stages pageable weights, one round after another");
  check(five.ms[0] < apart.ms[0] && five.ms[2] < apart.ms[2] && close_to(five.ms[1], apart.ms[1]),
        "round prices: a shared launch costs less than the rounds apart, a round that fills a launch the same");

  // layout_rate.  Prices of 2, 4 and 5 ms for the three rounds: the block's 4 tokens in 4 ms is the best chain, a
  // token a millisecond; a tree's 9 tokens in 0.5 ms are not rated.
  LayoutRounds rated = rounds;
  rated.plans.push_back({.width = 15, .drafter = 0, .draft_tree = true, .tokens = 9.0});
  const LayoutRoundPrices given{{2.0, 4.0, 5.0, 0.5}, {3.0, 6.0}};
  check(layout_rate(rated, given, {}) == 1.0 && layout_rate(rated, given, {}, 2) == 2.0,
        "layout rate: nothing decoded, the best chain's tokens a millisecond for each session");
  // 100 tokens: 30 from two lookups of 3 (6 ms), 60 from ten plain rounds and five of the block's (40 ms), and 10 no
  // round gave, at the best chain's rate (10 ms).
  DecodedMix decoded;
  decoded.tokens = 100.0, decoded.lookup_tokens = 30.0, decoded.round_tokens = 60.0;
  decoded.lookup_rounds = {2.0, 0.0};
  decoded.rounds = {10.0, 5.0, 0.0, 0.0};
  check(close_to(layout_rate(rated, given, decoded), 100.0 / 56.0) &&
            close_to(layout_rate(rated, given, decoded, 2), 100.0 / 28.0),
        "layout rate: the rounds decoded at the layout's prices of them, the other tokens at its best chain's rate");
  // 30 tokens from twenty of the sequential drafter's rounds (100 ms): the best chain gives them in 30 ms.
  DecodedMix dear;
  dear.tokens = dear.round_tokens = 30.0;
  dear.rounds = {0.0, 0.0, 20.0};
  check(close_to(layout_rate(rated, given, dear), 1.0),
        "layout rate: rounds dearer than the best chain would take for their tokens, rated at the best chain's");
  check(close_to(layout_rate(rounds, one, {}), std::max({1.0 / one.ms[0], 4.0 / one.ms[1], 2.5 / one.ms[2]})),
        "layout rate: of a layout's priced rounds, each chain's expected tokens over its price");
  // No rounds: none priced, and no rate for what was decoded.
  LayoutRounds no_rounds;
  no_rounds.speeds = &sp;
  const LayoutRoundPrices no_prices = price(no_rounds, held);
  check(no_prices.ms.empty() && no_prices.lookup_ms.empty() && layout_rate(no_rounds, no_prices, decoded) == 0.0,
        "round prices and layout rate: no rounds, no prices and no rate");

  // layout_token_price: a decoded token at the round that gives the most a millisecond, a tree's round not rated; at
  // the solve's round where no plan drafts, none is rated or the layout has no manifest.
  const auto bits = [](double v) { return std::bit_cast<uint64_t>(v); };
  const auto token = [&](const LayoutRounds& r, const UnifiedPlan& p) {
    const std::vector<double> tokens = layout_round_tokens(r);
    int best = -1;
    double best_rate = 0.0, ms = p.exec_ms;
    if (!tokens.empty() && p.manifest) {
      const std::vector<double> prices = price(r, p).ms;
      for (size_t i = 0; i < prices.size(); ++i) {
        const double gives = r.plans[i].draft_tree ? 0.0 : r.plans[i].tokens;
        if (gives > 0.0 && gives / prices[i] > best_rate)
          best_rate = gives / prices[i], best = int(i), ms = prices[i] / gives;
      }
    }
    const DecodedTokenPrice got = layout_token_price(r, p, kLayoutPriceContext);
    check(got.round == best && bits(got.ms) == bits(ms),
          "token price: round " + std::to_string(got.round) + " at " + std::to_string(got.ms) + " ms, written out " +
              std::to_string(best) + " at " + std::to_string(ms));
    return got;
  };
  UnifiedPlan solved = held;
  solved.exec_ms = 7.25;
  static_assert(kLayoutPriceContext == kContext);
  LayoutRounds fast_tree = rated;  // (its 9 tokens would make it the best)
  LayoutRounds trees = fast_tree;
  for (LayoutRoundPlan& p : trees.plans) p.drafter = 0, p.draft_tree = true;
  LayoutRounds plain = rounds;
  for (LayoutRoundPlan& p : plain.plans) p.drafter = -1;
  UnifiedPlan no_manifest = solved;
  no_manifest.manifest = nullptr;
  check(layout_round_tokens(fast_tree) == std::vector<double>{1.0, 4.0, 2.5, 0.0} &&
            layout_round_tokens(plain).empty() && layout_round_tokens(no_rounds).empty(),
        "token price: each round's tokens, a tree's 0, none where no plan drafts");
  check(token(rounds, solved).round == 1 && token(fast_tree, solved).round == 1, "token price: the block's chain");
  LayoutRounds poor = fast_tree;
  poor.plans[1].tokens = 1.05, poor.plans[2].tokens = 1.05;
  check(token(poor, solved).round == 0, "token price: plain decoding where a chain gives little");
  for (const DecodedTokenPrice& p : {token(trees, solved), token(plain, solved), token(rounds, no_manifest)})
    check(p.round == -1 && p.ms == 7.25, "token price: the solve's round where none is rated");
  token(rounds, in_place);
  token(fast_tree, own);
}

// plan::workload_prior and plan::class_round: the rounds a load's decode layouts are solved for.  A drafted round
// verifies the drafters' width, a plain one no draft, a lookup the widest below FLYX_MAX_ROWS; the first reads the
// drafters' draft parts, the others do not; one session.  A stamp writes the width and the share, on a request the
// sessions too.
void test_workload_prior() {
  const std::vector<int> given = {3, 7, 15, 31, 47, 63};
  check(workload_prior(true, 15, given, 0.0) == Workload{.round_width = {15, 0, 15}, .sessions = 1} &&
            workload_prior(true, 7, {3, 7, 15}, 0.0) == Workload{.round_width = {7, 0, 15}, .sessions = 1} &&
            workload_prior(true, 7, {}, 0.0) == Workload{.round_width = {7, 0, 0}, .sessions = 1} &&
            workload_prior(false, 0, {3, 7, 15}, 0.0) == Workload{.round_width = {0, 0, 15}, .sessions = 1},
        "workload prior: the drafters' width, plain decoding's none and the widest lookup a launch holds, one session; "
        "no drafter, none drafted");
  const std::vector<std::vector<int>> lookups = {{}, {3}, {3, 7}, {3, 7, 15}, given};
  int cases = 0, written_out = 0;
  for (int width = 0; width <= 15; ++width) {
    for (const std::vector<int>& list : lookups) {
      int widest = 0;
      for (const int k : list)
        if (k < FLYX_MAX_ROWS) widest = std::max(widest, k);
      const std::array<int, kReplyClasses> widths = {width, 0, widest};
      for (const ReplyClass cls : {ReplyClass::drafted, ReplyClass::plain, ReplyClass::lookup}) {
        const DecodeLayoutRound round = class_round(workload_prior(true, width, list, 0.0), cls);
        ++cases;
        if (round.round_width == widths[size_t(cls)] &&
            round.draft_share() == (cls == ReplyClass::drafted ? 1.0 : 0.0) && round.sessions == 1 && round.cls == cls)
          ++written_out;
      }
    }
  }
  check(cases == 240 && written_out == cases,
        "class round: each class's round as written out, " + std::to_string(written_out) + " of " +
            std::to_string(cases));
  const Workload weighed = workload_prior(true, 7, {3, 7, 15}, 10.0);
  check(weighed.first_output_weight == 10.0 && weighed.prompt_rows == std::array<int, kReplyClasses>{} &&
            weighed.reply_rounds == std::array<int, kReplyClasses>{} &&
            class_round(weighed, ReplyClass::drafted).pass_room_mib == 0 &&
            class_round(weighed, ReplyClass::plain).pass_room_mib == 0 &&
            class_round(weighed, ReplyClass::lookup).pass_room_mib == 0,
        "workload prior: the weight given, no prompt pass stated and no room");

  WorkBatch work;
  work.round_width = 9;
  work.draft_share = 0.5;
  DecodeLayoutRound{}.stamp(&work);
  check(work.round_width == 0 && work.draft_share == 1.0, "stamp: a round not prepared, no drafts at share 1");
  const DecodeLayoutRound plain = class_round(workload_prior(false, 0, {3, 7, 15}, 0.0), expected_class(false));
  check(plain == DecodeLayoutRound{.sessions = 1, .round_width = 0, .cls = ReplyClass::plain} &&
            plain.draft_share() == 0.0,
        "class round: no drafter, plain decoding's round at share 0");
  PlanRequest req;
  DecodeLayoutRound{.sessions = 2, .round_width = 7, .cls = ReplyClass::lookup}.stamp(&req);
  check(req.work.round_width == 7 && req.work.draft_share == 0.0 && req.state.decode_sessions == 2 &&
            req.work.pass_room_bytes == 0,
        "stamp: a request's width, share and sessions, no room");
  DecodeLayoutRound{.sessions = 1, .round_width = 15, .cls = ReplyClass::lookup, .pass_room_mib = 140}.stamp(&work);
  check(work.round_width == 15 && work.draft_share == 0.0 && work.pass_room_bytes == 140 * kMiB,
        "stamp: a room of 140 MiB");
  DecodeLayoutRound{.sessions = 1, .round_width = 7}.stamp(&work);
  check(work.round_width == 7 && work.draft_share == 1.0 && work.pass_room_bytes == 0,
        "stamp: a round on the whole budget takes the room back");
  WorkBatch drafting;
  drafting.speculation = true;
  WorkBatch looking_up = drafting, single = drafting, alone, copying;
  looking_up.draft_share = single.draft_share = 0.0;
  drafting.round_width = looking_up.round_width = copying.round_width = 15;
  check(reply_class(drafting) == ReplyClass::drafted && reply_class(looking_up) == ReplyClass::lookup &&
            reply_class(single) == ReplyClass::plain && reply_class(alone) == ReplyClass::plain &&
            reply_class(copying) == ReplyClass::lookup,
        "reply class: drafted where a drafter drafts at share 1; at share 0, or with no drafter, a lookup where the "
        "round has drafts, else plain");
}

// plan::prepared_rates, plan::fastest_layout and plan::start_layout on hand-made prices.  The rounds: plain decoding (a
// token) and a chain of 7 drafts (3 tokens expected), and lookups of 15.  Layout A, drafted, prices them at 10 and 20
// ms and a lookup at 40 ms; B, the lookups', at 8 and 60 ms and 30 ms.
void test_prepared_rates() {
  const auto close_to = [](double a, double b) { return std::fabs(a - b) <= 1e-12 * std::max(1.0, std::fabs(b)); };
  LayoutRounds rounds;
  rounds.plans.resize(2);
  rounds.plans[1] = {.width = 7, .drafter = 0, .tokens = 3.0};
  rounds.lookup_widths = {15};
  const auto layout = [](ReplyClass cls, std::vector<double> ms, double lookup_ms) {
    PreparedLayout l;
    l.round = {.sessions = 1, .round_width = int8_t(cls == ReplyClass::drafted ? 7 : 15), .cls = cls};
    l.prices = l.together = {.ms = std::move(ms), .lookup_ms = {lookup_ms}};
    l.move_ms = {0.0, 0.0};
    return l;
  };
  const PreparedLayout a = layout(ReplyClass::drafted, {10.0, 20.0}, 40.0);
  const PreparedLayout b = layout(ReplyClass::lookup, {8.0, 60.0}, 30.0);
  std::vector<PreparedLayout> layouts = {a, b};
  const std::vector<double> priced = prepared_rates(layouts, rounds, {});
  check(priced.size() == 2 && close_to(priced[0], 0.15) && close_to(priced[1], 0.125) &&
            start_layout(layouts, rounds) == 0,
        "prepared rates: nothing decoded, each layout's best chain (3/20 and 1/8 tokens a ms); decoding starts in A");
  layouts[1].prices.ms[0] = layouts[1].together.ms[0] = 6.0;
  check(start_layout(layouts, rounds) == 1, "start layout: B's plain round at 6 ms, a sixth of a token a ms: B");
  layouts[1].prices = layouts[1].together = a.prices;
  check(start_layout(layouts, rounds) == 0 && start_layout({b}, rounds) == 0,
        "start layout: equals, the first (the drafted one); one layout, that one");

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<std::vector<double>> pairs = {{0.2, 0.1}, {0.1, 0.2}, {0.1, 0.1}, {nan, nan}};
  bool the_other = true;
  for (const std::vector<double>& rates : pairs)
    the_other = the_other && fastest_layout(rates, 0) == 1 && fastest_layout(rates, 1) == 0;
  check(the_other && fastest_layout({0.15}, 0) == -1 && fastest_layout({0.1, 0.2, 0.2}) == 1,
        "fastest layout: of two but one, the other whatever their rates; none left, -1; the first of equals");
  bool as_compared = true;
  for (const double held : {0.0, 0.1, 0.2, nan})
    for (const double in_host : {0.0, 0.1, 0.2, nan})
      as_compared = as_compared && fastest_layout({held, in_host}) == (in_host > held ? 1 : 0);
  check(as_compared, "fastest layout: the second where it rates higher than the first, NaN included");

  // 8 lookups of 15 that gave 128 tokens: 320 ms at A's prices, 240 ms at B's.
  layouts = {a, b};
  DecodedMix lookups;
  lookups.tokens = lookups.lookup_tokens = 128.0;
  lookups.lookup_rounds = {8.0};
  const std::vector<double> mixed = prepared_rates(layouts, rounds, lookups);
  check(close_to(mixed[0], 0.4) && close_to(mixed[1], 128.0 / 240.0),
        "prepared rates: the lookups at each layout's prices of them");
  std::vector<LayoutTimes> times(2);
  times[1].note(720.0, 240.0);
  const std::vector<double> timed = prepared_rates(layouts, rounds, lookups, times);
  check(close_to(timed[0], 0.4) && close_to(timed[1], 128.0 / 720.0),
        "prepared rates: B's replies took three times its prices, a third of its rate");
  // Two sessions on A: the rounds of both priced together (`together`), the tokens of both.
  layouts[0].round.sessions = 2;
  layouts[0].together.ms = {16.0, 30.0};
  check(close_to(prepared_rates(layouts, rounds, {})[0], 0.2),
        "prepared rates: two sessions, their rounds' prices together, a tenth of a token a ms each");

  PreparedLayout once;
  const ResourceManifest no_objects;
  price_prepared_layout(&once, rounds, UnifiedPlan{}, no_objects, 64, {}, &a.prices);
  check(once.prices.ms == a.prices.ms && once.prices.lookup_ms == a.prices.lookup_ms &&
            once.together.ms == a.prices.ms && once.together.lookup_ms == a.prices.lookup_ms,
        "price prepared layout: a session's prices given, one session: those, for both");
}

// UnifiedPlanner::prepare_decode_layouts on BlockDrafterRig against the rule written out, each on a planner of its own:
// a layout for each class the load decodes, drafted (the drafters' 7 drafts), plain (none) and lookup (15), solved
// at its round, a class whose solve fails left out; from the last back to the second, one that another left holds all
// of (holds_all_of) is dropped; each priced at the context given (64, or 4,096) on the layers its solve gives the
// expert cache (or those given), with its moves to the others, and decoding starting in the one rated highest by no
// mix, the first of equals.  The rig lends no graph room: no layout drops its rounds' own graphs.
void test_prepared_decode_layouts() {
  BlockDrafterRig rig;
  const std::vector<int> lookups = {3, 7, 15};
  const Workload workload = workload_prior(true, 7, lookups, 0.0);
  const auto rounds_for = [&](const PlanRequest& req) { return rig.rounds(req); };
  struct ByRule {
    struct Layout {
      ReplyClass cls;
      UnifiedPlan plan;
      LayoutRoundPrices prices;
      std::vector<double> move_ms;
    };
    std::vector<Layout> layouts;
    int start = 0;
    uint64_t misses = 0;
  };
  const auto by_rule = [&](const PlanRequest& req, const LayoutRounds& rounds, const std::vector<int>* cache_layers,
                           int context = 64) {
    ByRule out;
    UnifiedPlanner planner;
    const std::array<int, kReplyClasses> widths = {7, 0, 15};
    for (const ReplyClass cls : {ReplyClass::drafted, ReplyClass::plain, ReplyClass::lookup}) {
      if (cls == ReplyClass::drafted && !req.work.speculation) continue;
      if (cls == ReplyClass::plain && rounds.plans[0].width != 0) continue;  // no plain round: only drafted ones follow
      PlanRequest there = req;
      there.work.draft_share = cls == ReplyClass::drafted ? 1.0 : 0.0;
      there.work.round_width = widths[size_t(cls)];
      UnifiedPlan plan = planner.solve_decode_layout(there, req.work.post_ctx());
      if (plan.ok && plan.manifest) out.layouts.push_back({.cls = cls, .plan = std::move(plan)});
    }
    out.misses = planner.decode_layout_cache_misses();
    for (size_t i = out.layouts.size(); i-- > 1;) {
      const UnifiedPlan plan = out.layouts[i].plan;
      if (std::count_if(out.layouts.begin(), out.layouts.end(),
                        [&](const ByRule::Layout& l) { return holds_all_of(l.plan, plan); }) > 1)  // itself is one
        out.layouts.erase(out.layouts.begin() + std::ptrdiff_t(i));
    }
    double best = 0.0;
    for (size_t i = 0; i < out.layouts.size(); ++i) {
      ByRule::Layout& l = out.layouts[i];
      l.prices = price_layout_rounds(rounds, l.plan, *l.plan.manifest, context,
                                     cache_layers ? *cache_layers : l.plan.expert_cache_layers);
      for (const ByRule::Layout& to : out.layouts)
        l.move_ms.push_back(&to == &l ? 0.0 : layout_move_ms(l.plan, to.plan, *rounds.speeds, *rounds.dense_cpu));
      if (const double rate = layout_rate(rounds, l.prices, {}); i == 0 || rate > best) best = rate, out.start = int(i);
    }
    return out;
  };
  const auto prepare = [](UnifiedPlanner& planner, const PlanRequest& req, const LayoutRounds& rounds,
                          const Workload& w, const std::vector<int>* cache_layers, int context = 64) {
    UnifiedPlan decode = planner.solve_decode_layout(req, req.work.post_ctx());
    return planner.prepare_decode_layouts(req, req.work.post_ctx(), std::move(decode), w, rounds, context,
                                          cache_layers);
  };
  const auto same_prices = [](const LayoutRoundPrices& a, const LayoutRoundPrices& b) {
    return a.ms == b.ms && a.lookup_ms == b.lookup_ms;
  };
  const DecodeLayoutRound held_round = class_round(workload, ReplyClass::drafted);
  const DecodeLayoutRound lookup_round = class_round(workload, ReplyClass::lookup);
  const auto as_by_rule = [&](const std::vector<PreparedLayout>& got, const ByRule& want, const LayoutRounds& rounds) {
    bool same = !got.empty() && got.size() == want.layouts.size();
    for (size_t i = 0; same && i < got.size(); ++i) {
      const ByRule::Layout& w = want.layouts[i];
      same = got[i].round == class_round(workload, w.cls) && got[i].plan.layout_hash == w.plan.layout_hash &&
             same_prices(got[i].prices, w.prices) && same_prices(got[i].together, w.prices) &&
             got[i].move_ms == w.move_ms;
    }
    return same && start_layout(got, rounds) == want.start;
  };
  check(held_round == DecodeLayoutRound{.sessions = 1, .round_width = 7, .cls = ReplyClass::drafted} &&
            class_round(workload, ReplyClass::plain) ==
                DecodeLayoutRound{.sessions = 1, .round_width = 0, .cls = ReplyClass::plain} &&
            lookup_round == DecodeLayoutRound{.sessions = 1, .round_width = 15, .cls = ReplyClass::lookup},
        "prepared layouts: the rig's rounds, 7 drafts drafted, a plain one and a lookup of 15");

  // At 3 GiB, or the first budget below it in steps of 256 MiB where the rule finds more than one layout.
  uint64_t budget = 3 * kGiB;
  PlanRequest drafted;
  ByRule rule;
  for (; budget >= 1536 * kMiB; budget -= 256 * kMiB) {
    drafted = rig.request(1.0, 0, budget);
    held_round.stamp(&drafted);
    rule = by_rule(drafted, rounds_for(drafted), nullptr);
    if (rule.layouts.size() > 1) break;
  }
  check(rule.layouts.size() > 1, "prepared layouts: the rule finds several at 3 GiB or below, down to 1.5 GiB");
  if (rule.layouts.size() < 2) return;
  const std::string at = " at " + std::to_string(budget / kMiB) + " MiB";
  const LayoutRounds rounds = rounds_for(drafted);
  UnifiedPlanner planner;
  check(as_by_rule(prepare(planner, drafted, rounds, workload, nullptr), rule, rounds) && rule.misses == 3 &&
            planner.decode_layout_cache_misses() == 3 && planner.decode_layout_cache_hits() == 0,
        "prepared layouts" + at + ": the rule's " + std::to_string(rule.layouts.size()) +
            ", drafted first, each class's solved once");
  check(as_by_rule(prepare(planner, drafted, rounds, workload, nullptr), rule, rounds) &&
            planner.decode_layout_cache_misses() == 3 && planner.decode_layout_cache_hits() == 3,
        "prepared layouts" + at + ": the same again, all from the planner's cache");
  for (const ReplyClass cls : {ReplyClass::plain, ReplyClass::lookup}) {
    PlanRequest from = drafted;
    class_round(workload, cls).stamp(&from);
    UnifiedPlanner from_other;
    check(as_by_rule(prepare(from_other, from, rounds, workload, nullptr), rule, rounds),
          "prepared layouts" + at + ": from the request of another class, the same in the same order");
  }
  // Rounds of 7 drafts alone (--width 7): no layout for plain ones, none solved.
  LayoutRounds drafting = rounds;
  drafting.plans.erase(drafting.plans.begin());
  UnifiedPlanner drafting_planner;
  const std::vector<PreparedLayout> no_plain = prepare(drafting_planner, drafted, drafting, workload, nullptr);
  check(as_by_rule(no_plain, by_rule(drafted, drafting, nullptr), drafting) &&
            std::none_of(no_plain.begin(), no_plain.end(),
                         [](const PreparedLayout& l) { return l.round.cls == ReplyClass::plain; }) &&
            drafting_planner.decode_layout_cache_misses() == 2,
        "prepared layouts" + at + " for rounds that all draft: the drafted one and the lookups'");
  // Over the budgets: the kinds of rounds share one layout or two.
  std::array<int, kReplyClasses + 1> counts{};
  bool all_as_ruled = true;
  for (uint64_t on = 1536 * kMiB; on <= 5 * kGiB; on += 64 * kMiB) {
    PlanRequest r = rig.request(1.0, 64, on);
    held_round.stamp(&r);
    const LayoutRounds of = rounds_for(r);
    const ByRule want = by_rule(r, of, nullptr);
    if (want.layouts.empty()) continue;
    UnifiedPlanner fresh;
    all_as_ruled = all_as_ruled && as_by_rule(prepare(fresh, r, of, workload, nullptr), want, of);
    ++counts[want.layouts.size()];
  }
  std::printf("  prepared layouts from 1.5 to 5 GiB: one at %d budgets, two at %d\n", counts[1], counts[2]);
  check(all_as_ruled && counts[1] > 0 && counts[2] > 0, "prepared layouts from 1.5 to 5 GiB: the rule's, one and two");
  // A context of 4,096 tokens: rounds that read more K/V than at 64, priced there.
  const ByRule at_4096 = by_rule(drafted, rounds, nullptr, 4096);
  UnifiedPlanner long_context;
  check(as_by_rule(prepare(long_context, drafted, rounds, workload, nullptr, 4096), at_4096, rounds) &&
            !same_prices(at_4096.layouts[0].prices, rule.layouts[0].prices),
        "prepared layouts" + at + " at a context of 4096: the rule's, priced there");

  for (const int read_rows : {0, 64, 8}) {
    const PlanRequest req = rig.request(1.0, read_rows, 2560 * kMiB);
    const LayoutRounds r = rounds_for(req);
    UnifiedPlanner p;
    const std::string read = read_rows > 0 ? "once in " + std::to_string(read_rows) + " rows" : "every round";
    check(as_by_rule(prepare(p, req, r, workload, nullptr), by_rule(req, r, nullptr), r),
          "prepared layouts on 2.5 GiB, the waiting context part read " + read + ": the rule's");
  }

  const PlanRequest roomy = rig.request(1.0, 0, 16 * kGiB);
  PlanRequest roomy_lookup = roomy;
  lookup_round.stamp(&roomy_lookup);
  const LayoutRounds roomy_rounds = rounds_for(roomy);
  const ByRule one_layout = by_rule(roomy, roomy_rounds, nullptr);
  UnifiedPlanner roomy_planner, roomy_from_lookup;
  const std::vector<PreparedLayout> lone = prepare(roomy_planner, roomy, roomy_rounds, workload, nullptr);
  check(one_layout.layouts.size() == 1 && as_by_rule(lone, one_layout, roomy_rounds) && !lone[0].prices.ms.empty() &&
            lone[0].move_ms == std::vector<double>{0.0},
        "prepared layouts on 16 GiB: one, the held one, priced, no move");
  check(as_by_rule(prepare(roomy_from_lookup, roomy_lookup, roomy_rounds, workload, nullptr), one_layout,
                   roomy_rounds),
        "prepared layouts on 16 GiB: from the lookups' request, the held one alone");

  // Without a drafter, plain decoding's and the lookups'; with nothing looked up either, plain decoding's alone.
  PlanRequest plain = rig.request(0.0, 0, budget);
  plain.work.speculation = false;
  class_round(workload_prior(false, 0, lookups, 0.0), expected_class(false)).stamp(&plain);
  UnifiedPlanner plain_planner, alone_planner;
  const std::vector<PreparedLayout> undrafting =
      prepare(plain_planner, plain, rounds_for(plain), workload_prior(false, 0, lookups, 0.0), nullptr);
  check(as_by_rule(undrafting, by_rule(plain, rounds_for(plain), nullptr), rounds_for(plain)) &&
            undrafting[0].round.cls == ReplyClass::plain && plain_planner.decode_layout_cache_misses() == 2,
        "prepared layouts" + at + " without a drafter: the rule's, plain decoding's first");
  const std::vector<PreparedLayout> alone =
      prepare(alone_planner, plain, rounds_for(plain), workload_prior(false, 0, {}, 0.0), nullptr);
  check(alone.size() == 1 && alone[0].plan.ok &&
            alone[0].round == DecodeLayoutRound{.sessions = 1, .round_width = 0, .cls = ReplyClass::plain} &&
            alone_planner.decode_layout_cache_misses() == 1,
        "prepared layouts" + at + " with no draft of any kind: plain decoding's, solved once");

  UnifiedPlanner untouched;
  const std::vector<PreparedLayout> failed =
      untouched.prepare_decode_layouts(drafted, drafted.work.post_ctx(), UnifiedPlan{}, workload, rounds, 64, nullptr);
  check(failed.size() == 1 && !failed[0].plan.ok && failed[0].round == held_round && failed[0].prices.ms.empty() &&
            failed[0].move_ms.empty() && untouched.decode_layout_cache_misses() == 0 &&
            untouched.decode_layout_cache_hits() == 0,
        "prepared layouts: a decode solve that failed, returned alone and unpriced, no layout solved");

  // A class's solve fails: on a rig whose manifests for rounds of 16 rows (a lookup of 15) state nothing, which the
  // solves of the others never ask for.  The others' layouts, as by the rule without it.
  BlockDrafterRig unstated;
  int sixteen_rows = 0;
  unstated.req.build_manifest = [&sixteen_rows, stated = unstated.req.build_manifest](const ManifestRequest& mr) {
    if (mr.round_rows != 16) return stated(mr);
    ++sixteen_rows;
    return ResourceManifest{};
  };
  PlanRequest unstated_drafted = unstated.request(1.0, 0, budget);
  held_round.stamp(&unstated_drafted);
  UnifiedPlanner unstated_planner;
  const int64_t post_ctx = unstated_drafted.work.post_ctx();
  UnifiedPlan unstated_decode = unstated_planner.solve_decode_layout(unstated_drafted, post_ctx);
  const int asked_by_drafted = sixteen_rows;
  const std::vector<PreparedLayout> without_lookup = unstated_planner.prepare_decode_layouts(
      unstated_drafted, post_ctx, std::move(unstated_decode), workload, rounds, 64, nullptr);
  check(asked_by_drafted == 0 && sixteen_rows > 0 &&
            as_by_rule(without_lookup, by_rule(unstated_drafted, rounds, nullptr), rounds) &&
            std::none_of(without_lookup.begin(), without_lookup.end(),
                         [](const PreparedLayout& l) { return l.round.cls == ReplyClass::lookup; }),
        "prepared layouts" + at + ", the lookups' solve failed: the others', priced, with their moves");

  Workload two = workload;
  two.sessions = 2;
  PlanRequest together = drafted;
  class_round(two, ReplyClass::drafted).stamp(&together);
  UnifiedPlanner two_planner;
  const std::vector<PreparedLayout> shared = prepare(two_planner, together, rounds, two, nullptr);
  bool priced_for_two = shared.size() > 1 && together.state.decode_sessions == 2;
  for (const PreparedLayout& l : shared) {
    const std::vector<int>& layers = l.plan.expert_cache_layers;
    priced_for_two = priced_for_two && l.round.sessions == 2 && l.plan.ok && l.plan.manifest &&
                     same_prices(l.prices, price_layout_rounds(rounds, l.plan, *l.plan.manifest, 64, layers)) &&
                     same_prices(l.together, price_layout_rounds(rounds, l.plan, *l.plan.manifest, 64, layers, 2));
  }
  check(priced_for_two,
        "prepared layouts" + at + " for two sessions: a session's prices and the two's together, each solved for two");

  const std::vector<int> cached = {0, 1};
  UnifiedPlanner cached_planner;
  check(as_by_rule(prepare(cached_planner, drafted, rounds, workload, &cached), by_rule(drafted, rounds, &cached),
                   rounds),
        "prepared layouts" + at + ", the published cache on layers 0 and 1: the rule's, priced on them");
}

// A load's decode layouts (UnifiedPlanner::prepare_load_layouts) are those prepare_decode_layouts prepares for the
// workload it started, the one start_layout names entered and its plan handed over; once the entered one is published
// (price_published_layouts), all are priced on the layers its expert cache serves, and no plan is kept.
void test_load_layouts() {
  constexpr double kSolveMs = 10.0;
  BlockDrafterRig rig;
  const std::vector<int> lookups = {3, 7, 15};
  const Workload workload = workload_prior(true, 7, lookups, 0.0);
  PlanRequest req;
  LayoutRounds rounds;
  std::vector<PreparedLayout> want;
  for (uint64_t budget = 3 * kGiB; budget >= 1536 * kMiB && want.size() < 2; budget -= 256 * kMiB) {
    req = rig.request(1.0, 0, budget);
    class_round(workload, ReplyClass::drafted).stamp(&req);
    rounds = rig.rounds(req);
    UnifiedPlanner planner;
    want = planner.prepare_decode_layouts(req, req.work.post_ctx(),
                                          planner.solve_decode_layout(req, req.work.post_ctx()), workload, rounds,
                                          kLayoutPriceContext, nullptr);
  }
  check(want.size() > 1, "load layouts: several at 3 GiB or below, down to 1.5 GiB");
  if (want.size() < 2) return;
  const auto same_prices = [](const LayoutRoundPrices& a, const LayoutRoundPrices& b) {
    return a.ms == b.ms && a.lookup_ms == b.lookup_ms;
  };
  const int start = start_layout(want, rounds);
  const size_t in = size_t(start);

  UnifiedPlanner planner;
  planner.start_workload(true, 7, lookups, 0.0);
  UnifiedPlan entered;
  const LayoutsTaken taken = planner.prepare_load_layouts(
      req, req.work.post_ctx(), planner.solve_decode_layout(req, req.work.post_ctx()), kSolveMs, rounds, &entered);
  const std::vector<PreparedLayout>& got = planner.prepared_layouts();
  check(taken.entered == start && planner.entered_layout() == start && planner.decode_round() == want[in].round &&
            entered.ok && entered.layout_hash == want[in].plan.layout_hash,
        "load layouts: decoding enters the one start_layout names, its plan handed over");
  // Of every layout, whether `holds` of its index.
  const auto each = [&](const auto& holds) {
    bool all = got.size() == want.size();
    for (size_t i = 0; all && i < want.size(); ++i) all = holds(i);
    return all;
  };
  check(taken.rates == prepared_rates(want, rounds, {}) && taken.layouts.size() == want.size() && each([&](size_t i) {
          return taken.layouts[i].round == want[i].round && taken.layouts[i].move_ms == want[i].move_ms;
        }),
        "load layouts: the rates and moves the load's line prints");
  const bool kept = each([&](size_t i) {
    return same_prices(got[i].prices, want[i].prices) &&
           (i == in ? !got[i].plan.ok : got[i].plan.ok && got[i].plan.layout_hash == want[i].plan.layout_hash);
  });
  check(kept, "load layouts: the others keep their plans, all their prices");
  if (!kept || !entered.manifest) return;

  // Drafts that give nothing: decoding enters a layout for undrafted rounds, and the round quoted (what --auto compares
  // its setups by) is still the drafted one the load expects.
  LayoutRounds poor = rounds;
  for (LayoutRoundPlan& p : poor.plans) p.tokens = 1.0;
  UnifiedPlanner undrafted;
  undrafted.start_workload(true, 7, lookups, 0.0);
  UnifiedPlan expected = undrafted.solve_decode_layout(req, req.work.post_ctx()), starts;
  const double expected_ms = expected.exec_ms;
  const uint64_t expected_off_gpu = bytes_off_gpu(expected);
  const LayoutsTaken by_poor =
      undrafted.prepare_load_layouts(req, req.work.post_ctx(), std::move(expected), kSolveMs, poor, &starts);
  check(undrafted.decode_round().cls != ReplyClass::drafted && by_poor.solved && by_poor.solved->ms == expected_ms &&
            by_poor.solved->off_gpu == expected_off_gpu && starts.exec_ms != expected_ms &&
            bytes_off_gpu(starts) != expected_off_gpu,
        "load layouts: the round quoted is the expected one, whichever layout is entered");

  const std::vector<int> cache_layers = {0, 1};
  const auto on_cache = [&](const UnifiedPlan& p) {
    return price_layout_rounds(rounds, p, *p.manifest, kLayoutPriceContext, cache_layers);
  };
  const LayoutRoundPrices entered_prices = on_cache(entered);
  const LayoutRoundPrices seeded =
      planner.price_published_layouts(rounds, entered, *entered.manifest, kLayoutPriceContext, cache_layers);
  check(same_prices(seeded, entered_prices) && each([&](size_t i) {
          return same_prices(got[i].prices, i == in ? entered_prices : on_cache(want[i].plan)) && !got[i].plan.ok &&
                 got[i].move_ms == want[i].move_ms;
        }),
        "load layouts: published, all priced on the layers the expert cache serves, no plan kept");
  const LayoutRoundPrices again =
      planner.price_published_layouts(rounds, entered, *entered.manifest, kLayoutPriceContext, {});
  check(same_prices(again, price_layout_rounds(rounds, entered, *entered.manifest, kLayoutPriceContext, {})) &&
            each([&](size_t i) { return same_prices(got[i].prices, i == in ? again : on_cache(want[i].plan)); }),
        "load layouts: priced again, the entered one alone: the others have no plan to price");
}

bool near_to(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); }

// The sessions decoding together weighed on a load of several layouts (UnifiedPlanner::weigh_decode_layouts):
// BlockDrafterRig with 3.1 GiB of dense weights on a card of 2 GiB, whose link copies twice as fast as the GPU reads in
// place, so that one session's layouts stream what two sessions' read in place; no prior ranks its experts, so that a
// layer the expert cache serves is priced apart.  Both counts' layouts leave a prompt pass the room the entered one
// does, priced on the cache's layers.  While the sessions' choice stays, the prepared layouts are weighed too, on the
// rounds asked once; its move prepares the layouts for the sessions measured, and what the drafters' rental lost
// between the last ones is forgotten.
void test_sessions_weighing_with_drafter() {
  constexpr double kSolveMs = 1000.0;  // so long that a few tokens' loss does not pay for a move
  constexpr int kPricesAt = 4096;
  BlockDrafterRig rig;
  for (ModuleNode& body : rig.tree.children)
    for (ModuleNode& layer : body.children)
      for (ModuleNode& part : layer.children)
        for (WeightBlock& w : part.weights)
          if (w.kind == ObjectKind::dense_weights) w.bytes = 200 * kMiB;
  rig.req.build_manifest = [stated = rig.req.build_manifest](const ManifestRequest& mr) {
    ResourceManifest m = stated(mr);
    for (auto& o : m.objects) o.prior_heat = 0.0;
    return m;
  };
  rig.hw.pcie_h2d_bytes_per_ms = 26.0e6;
  rig.hw.host_read_bytes_per_ms = rig.hw.pcie_mapped_bytes_per_ms = 13.0e6;
  rig.req.state.decode_streamed_weights = true;
  const std::vector<int> lookups = {3, 7, 15}, cache_layers = {0, 1};
  const PlanRequest base = rig.request(1.0, 0, 2 * kGiB);
  const LayoutRounds rounds = rig.rounds(base);
  const int64_t post_ctx = base.work.post_ctx();
  const auto same_prices = [](const LayoutRoundPrices& a, const LayoutRoundPrices& b) {
    return a.ms == b.ms && a.lookup_ms == b.lookup_ms;
  };

  // The load: its layouts published on the cache's layers, then the entered one leaving a prompt pass 256 MiB.
  UnifiedPlanner planner;
  planner.start_workload(true, 7, lookups, 0.0);
  PlanRequest load = base;
  planner.decode_round().stamp(&load);
  UnifiedPlan entered;
  planner.prepare_load_layouts(load, post_ctx, planner.solve_decode_layout(load, post_ctx), kSolveMs, rounds, &entered);
  check(entered.ok && entered.manifest && planner.prepared_layouts().size() > 1,
        "sessions beside a drafter: the load prepares several layouts");
  if (!entered.manifest || planner.prepared_layouts().size() < 2) return;
  const LayoutRoundPrices published =
      planner.price_published_layouts(rounds, entered, *entered.manifest, kLayoutPriceContext, cache_layers);
  check(!same_prices(published, price_layout_rounds(rounds, entered, *entered.manifest, kLayoutPriceContext, {})),
        "sessions beside a drafter: the layers the expert cache serves are priced apart");
  std::vector<PreparedLayout> first = planner.prepared_layouts();
  for (PreparedLayout& l : first) l.round.pass_room_mib = 256;
  planner.take_decode_layouts(first, rounds, kSolveMs);
  const size_t in = size_t(planner.entered_layout());
  check(planner.decode_round().pass_room_mib == 256, "sessions beside a drafter: the entered layout leaves a room");

  // Rounds of 7 drafts, all kept, decoded in `layout` in `factor` times their prices there.
  const auto drafted = [](double tokens) {
    return DecodedMix{.tokens = tokens, .round_tokens = tokens, .rounds = {0.0, tokens / 8.0}};
  };
  const auto timed = [&](const PreparedLayout& layout, double tokens, double factor) {
    DecodedMix mix = drafted(tokens);
    mix.ms = factor * rounds_ms(mix, layout.prices.ms, layout.prices.lookup_ms, 1);
    return mix;
  };
  // The weighing written out on another planner's solves, in the entered layout's class, each count's leaving the room
  // the entered layout leaves; the layouts prepared for two start from the whole budget.
  Workload two = planner.workload();
  DecodeLayoutRound round = class_round(two, first[in].round.cls);
  PlanRequest alone = base, pair = base;
  round.pass_room_mib = 256;
  round.stamp(&alone);
  two.sessions = round.sessions = 2;
  PlanRequest beside = base;
  round.stamp(&beside);
  round.pass_room_mib = 0;
  round.stamp(&pair);
  UnifiedPlanner solver;
  const UnifiedPlan from = solver.solve_decode_layout(alone, post_ctx),
                    to = solver.solve_decode_layout(beside, post_ctx),
                    whole = solver.solve_decode_layout(pair, post_ctx);
  check(from.ok && to.ok && whole.ok && from.manifest && to.manifest && whole.manifest &&
            whole.layout_hash != to.layout_hash,
        "sessions beside a drafter: the layouts for one and for two solve, the room its own layout");
  if (!from.manifest || !to.manifest || !whole.manifest) return;
  const auto rate_of = [&](const UnifiedPlan& p) {
    return layout_rate(rounds, price_layout_rounds(rounds, p, *p.manifest, kLayoutPriceContext, cache_layers, 2),
                       drafted(1.0), 2);
  };
  const double rate = rate_of(from), other = rate_of(to);
  const double move_ms = layout_move_ms(from, to, rig.hw, base.dense_cpu_fits) + kSolveMs;
  const std::vector<PreparedLayout> want =
      solver.prepare_decode_layouts(pair, post_ctx, whole, two, rounds, kPricesAt, &cache_layers);
  check(other > rate && want.size() > 1,
        "sessions beside a drafter: two sessions' layout leads, and several are prepared for them");
  if (!(other > rate) || want.size() < 2) return;
  const double token_ms = 1.0 / rate - 1.0 / other;
  const double few = 0.3 * move_ms / token_ms, enough = 1.1 * move_ms / token_ms;

  int requests = 0, round_asks = 0;
  bool refused = false;  // every solve once the rounds are asked
  const auto refusing = [&](const ManifestRequest& m) {
    return round_asks > 0 ? ResourceManifest{} : rig.req.build_manifest(m);
  };
  double now = 0.0;
  // `mix` decoded by two sessions together on `by`, then a weighing with no token ahead, in a reply whose first output
  // weighs 10 where it is not `shown` yet.
  const auto weigh_on = [&](UnifiedPlanner& by, const DecodedMix& mix, bool shown = true) {
    requests = round_asks = 0;
    by.sessions_decoding(now, 2);
    by.sessions_decoding(now += 500.0, 0);
    by.generation_decoded(mix, mix);
    return by.weigh_decode_layouts({.budget = 0,
                                    .request =
                                        [&] {
                                          ++requests;
                                          PlanRequest r = base;
                                          by.decode_round().stamp(&r);
                                          if (refused) r.build_manifest = refusing;
                                          return r;
                                        },
                                    .rounds = [&] { return ++round_asks, rounds; },
                                    .prices_at = kPricesAt,
                                    .cache_layers = cache_layers,
                                    .objective = {.first_output_weight = 10.0},
                                    .first_output_shown = shown});
  };
  const auto weigh = [&](const DecodedMix& mix) { return weigh_on(planner, mix); };
  // What a token loses in layout `here` of `layouts`, its replies slower than its prices by `factor`.
  const auto lost_a_token = [&](const std::vector<PreparedLayout>& layouts, size_t here, double factor) {
    const std::vector<double> rates = prepared_rates(layouts, rounds, drafted(1.0));
    return factor / rates[here] - 1.0 / rates[size_t(fastest_layout(rates, int(here)))];
  };
  constexpr double kSlow = 1.2, kSlower = 2.0;
  check(lost_a_token(first, in, kSlow) > 0.0, "sessions beside a drafter: the other prepared layout leads too");
  const DecodeHomeChoice stay = weigh(timed(first[in], few, kSlow));
  check(stay.sessions && stay.sessions->timing == MoveTiming::stay && near_to(stay.sessions->rate, rate) &&
            near_to(stay.sessions->other, other) && stay.sessions->move_ms == move_ms &&
            near_to(stay.sessions->lost_ms, few * token_ms),
        "sessions beside a drafter: both counts' layouts beside the entered one's room, on the cache's layers, the "
        "loss short");
  check(stay.drafters && !stay.moved() && near_to(stay.drafters->lost_ms, few * lost_a_token(first, in, kSlow)) &&
            requests == 1 && round_asks == 1,
        "sessions beside a drafter: the sessions stay, the prepared layouts weighed too, the rounds asked once");

  const DecodeHomeChoice move = weigh(drafted(enough));
  check(move.moved() && move.sessions && move.sessions->timing == MoveTiming::now &&
            move.taken && !move.drafters && requests == 1 && round_asks == 1,
        "sessions beside a drafter: the loss pays, no other weighing");
  if (!move.taken) return;
  const std::vector<PreparedLayout>& got = planner.prepared_layouts();
  const int start = start_layout(want, rounds);
  bool as_prepared = got.size() == want.size() && move.taken->layouts.size() == want.size();
  for (size_t i = 0; as_prepared && i < want.size(); ++i)
    as_prepared = got[i].round == want[i].round && same_prices(got[i].prices, want[i].prices) &&
                  same_prices(got[i].together, want[i].together) && got[i].move_ms == want[i].move_ms &&
                  !got[i].plan.ok && move.taken->layouts[i].round == want[i].round;
  check(as_prepared && planner.workload() == two,
        "  the layouts prepared for two sessions, priced on the cache's layers at the installed prices' context");
  check(move.taken->entered == start && planner.entered_layout() == start &&
            planner.decode_round() == want[size_t(start)].round && move.install &&
            same_prices(*move.install, want[size_t(start)].prices),
        "  decoding in the one start_layout names, its prices to install");

  const size_t here = size_t(start);
  const DecodeHomeChoice next = weigh(timed(want[here], 8.0, kSlower));
  check(lost_a_token(want, here, kSlower) > 0.0 && next.drafters && !next.sessions && !next.moved() && requests == 0 &&
            near_to(next.drafters->lost_ms, 8.0 * lost_a_token(want, here, kSlower)),
        "  the drafters' loss counts what was decoded since the move alone");

  // The same move where the layout on the whole budget, solved for it alone, is refused.
  const auto loaded = [&](UnifiedPlanner& by, double solve_ms) {
    by.start_workload(true, 7, lookups, 0.0);
    by.prepare_load_layouts(load, post_ctx, by.solve_decode_layout(load, post_ctx), solve_ms, rounds, &entered);
    by.price_published_layouts(rounds, entered, *entered.manifest, kLayoutPriceContext, cache_layers);
    by.take_decode_layouts(first, rounds, solve_ms);
  };
  UnifiedPlanner refuses;
  loaded(refuses, kSolveMs);
  weigh_on(refuses, drafted(few));
  const DecodeLayoutRound was = refuses.decode_round();
  refused = true;
  const DecodeHomeChoice no_move = weigh_on(refuses, drafted(enough));
  refused = false;
  check(!no_move.sessions && !no_move.taken && refuses.workload().sessions == 1 && refuses.decode_round().sessions == 1,
        "sessions beside a drafter: the layout to move to refused, nothing weighed and nothing moved");
  if (refuses.decode_round() == was) {
    const DecodeHomeChoice again = weigh_on(refuses, drafted(8.0));
    check(again.sessions && near_to(again.sessions->lost_ms, (few + 8.0) * token_ms),
          "  and the loss is what it was");
  }

  // A block of the workload closed by the weighing that moves: the layouts are prepared for both.
  UnifiedPlanner settles;
  loaded(settles, kSolveMs);
  const double block = std::max(8.0 * kPriorDecodeRounds, enough);
  weigh_on(settles, drafted(few));
  check(near_to(settles.workload_block(first[in].round.cls).rounds, few / 8.0),
        "sessions beside a drafter: a block under way");
  settles.prompt_passed(2048);
  const DecodeHomeChoice both = weigh_on(settles, drafted(block));
  Workload measured = two;
  const size_t cls = size_t(first[in].round.cls);
  measured.prompt_rows[cls] = 2048;
  measured.reply_rounds[cls] = int(grid_point((few + block) / 8.0, 1.0, 1.0, 1 << 30));
  check(both.moved() && both.taken && both.settled && !both.prepared &&
            both.settled->prepare == DecodeHomeChoice::WorkloadSettled::Preparation::with_sessions &&
            settles.workload() == measured && settles.workload_block(first[in].round.cls).rounds == 0.0,
        "sessions beside a drafter: moved as the workload settles, both in force and the block closed");
  PlanRequest first_of = base;
  class_round(measured, first[in].round.cls).stamp(&first_of);
  const std::vector<PreparedLayout> anew = solver.prepare_decode_layouts(
      first_of, post_ctx, solver.solve_decode_layout(first_of, post_ctx), measured, rounds, kPricesAt, &cache_layers);
  bool alike = anew.size() == settles.prepared_layouts().size();
  for (size_t i = 0; alike && i < anew.size(); ++i) {
    const PreparedLayout& l = settles.prepared_layouts()[i];
    alike = l.round == anew[i].round && same_prices(l.prices, anew[i].prices) && l.move_ms == anew[i].move_ms &&
            l.pass.pass_ms == anew[i].pass.pass_ms;
  }
  check(alike && anew[0].pass.quoted, "  the layouts are those of the workload settled, for two sessions");
  check(!weigh_on(settles, drafted(8.0)).prepared && requests == 0, "  and nothing is left to prepare");

  // Nor is a preparation that waited for a first output as the sessions move.
  UnifiedPlanner waited;
  const double lost_ms = 8.0 * kPriorDecodeRounds * token_ms;
  loaded(waited, /*solve_ms=*/1.5 * lost_ms);
  waited.prompt_passed(2048);
  const DecodeHomeChoice waits = weigh_on(waited, drafted(8.0 * kPriorDecodeRounds), /*shown=*/false);
  const DecodeHomeChoice moves = weigh_on(waited, drafted(8.0 * kPriorDecodeRounds));
  check(waits.prepare_once_shown && !waits.moved() && moves.taken && !weigh_on(waited, drafted(8.0)).prepared,
        "sessions beside a drafter: the move prepares the layouts a preparation waited to");
}

// A load on BlockDrafterRig that measures its workload: prepared as Engine::load does, then weighed at lone decode
// homes whose requests the planner solves.
struct MeasuredLoad {
  static constexpr double kSolveMs = 10.0;
  BlockDrafterRig rig;
  mutable interfaces::BoundModelTree bound{&rig.tree, {}};  // the session of the last request
  PlanRequest base;
  LayoutRounds rounds;
  UnifiedPlanner planner;
  UnifiedPlan entered;
  bool drafts;

  MeasuredLoad(uint64_t budget, bool drafting, int bound_pass_rows = 0, int max_ctx = 8192) : drafts(drafting) {
    base = rig.request(drafts ? 1.0 : 0.0, 0, budget);
    base.bound_model = &bound;
    base.reusable_tree_manifest = true;
    base.work.speculation = drafts;
    base.work.bound_pass_rows = bound_pass_rows;
    base.work.max_ctx = max_ctx;
    base.work.pos_begin = std::min<int64_t>(base.work.pos_begin, max_ctx / 4);
    rounds = rig.rounds(base);
    if (!drafts) rounds.plans.resize(1);
    start();
  }
  void start() {
    planner.start_workload(drafts, drafts ? 7 : 0, {3, 7, 15}, 0.0);
    PlanRequest req = request();
    planner.prepare_load_layouts(req, req.work.post_ctx(), planner.solve_decode_layout(req, req.work.post_ctx()),
                                 kSolveMs, rounds, &entered);
    if (entered.manifest) planner.price_published_layouts(rounds, entered, *entered.manifest, kLayoutPriceContext, {});
  }
  PlanRequest request() const {
    PlanRequest r = base;
    planner.decode_round().stamp(&r);
    bound.session = {.session_id = r.work.session_id,
                     .pos_begin = r.work.pos_begin,
                     .context_cap = std::max<int64_t>(r.work.max_ctx, r.work.post_ctx()),
                     .kv_format = r.work.kv_format,
                     .kv_draft = r.work.kv_draft,
                     .speculation = r.work.speculation,
                     .expert_group_size = r.work.expert_group_size};
    return r;
  }
  DecodeHomeChoice weigh(const DecodedMix& mix, int prompt_rows = 0, double weight = 0.0) {
    planner.reply_begun({.first_output_weight = weight});
    if (prompt_rows > 0) planner.prompt_passed(prompt_rows);
    planner.generation_decoded(mix, mix);
    return planner.weigh_decode_layouts({.budget = 0,
                                         .request = [this] { return request(); },
                                         .rounds = [this] { return rounds; },
                                         .prices_at = kLayoutPriceContext,
                                         .cache_layers = {}});
  }
  // A decode home's publish: the layout decode_round() stamps is bound for the session from here on.
  UnifiedPlan publish() {
    planner.clear_cache();
    const PlanRequest r = request();
    const UnifiedPlan p = planner.solve_decode_layout(r, r.work.post_ctx());
    base.state.active_phase = 1;
    base.state.active_layout_hash = p.layout_hash;
    base.state.active_kv_indexed = p.kv_indexed;
    base.state.prev_decode_resident_keys = p.resident_keys;
    return p;
  }
  const PreparedLayout& in() const { return planner.prepared_layouts()[size_t(planner.entered_layout())]; }
};

// The workload a load measures, on BlockDrafterRig (UnifiedPlanner::weigh_decode_layouts): a prompt pass of 2,048 rows
// for each round, then none for many; lookup rounds a load without a drafter decodes; a room the context does not fit
// beside; the loss once prepared again; the passes the load weighs; the load after it.
void test_measured_workload_solves() {
  const DecodedMix chain{.tokens = 3.0, .round_tokens = 3.0, .rounds = {0.0, 1.0}};
  Workload stated = workload_prior(true, 7, {3, 7, 15}, 0.0);
  stated.prompt_rows = {2048, 2048, 2048};
  stated.reply_rounds = {1, 1, 1};
  // The budget where layouts prepared for those passes leave one a room.
  uint64_t budget = 3 * kGiB;
  const auto cut_of = [&](uint64_t bytes) {
    MeasuredLoad load(bytes, true);
    const PlanRequest req = load.request();
    const ReplyClass cls = load.planner.decode_round().cls;
    PlanRequest first = req;
    class_round(stated, cls).stamp(&first);
    const auto layouts = load.planner.prepare_decode_layouts(
        first, first.work.post_ctx(), load.planner.solve_decode_layout(first, first.work.post_ctx()), stated,
        load.rounds, kLayoutPriceContext, nullptr);
    return std::any_of(layouts.begin(), layouts.end(),
                       [&](const PreparedLayout& l) { return l.round.cls == cls && l.round.pass_room_mib > 0; });
  };
  while (budget >= 1536 * kMiB && !cut_of(budget)) budget -= 256 * kMiB;
  check(budget >= 1536 * kMiB, "measured: a class's layout is cut at 3 GiB or below, down to 1.5 GiB");
  if (budget < 1536 * kMiB) return;
  const std::string at = "measured at " + std::to_string(budget / kMiB) + " MiB: ";

  MeasuredLoad load(budget, true);
  UnifiedPlanner& planner = load.planner;
  const DecodeLayoutRound start = planner.decode_round();
  const size_t k = size_t(start.cls);
  int prepared = 0;
  for (int n = 0; n < 63; ++n) prepared += load.weigh(chain, 2048).settled.has_value();
  check(prepared == 0 && planner.workload() == workload_prior(true, 7, {3, 7, 15}, 0.0) &&
            planner.decode_round() == start,
        at + "63 rounds, the prior's workload and layout");
  const DecodeHomeChoice settles = load.weigh(chain, 2048);
  check(settles.settled && planner.workload().prompt_rows[k] == 2048 && planner.workload().reply_rounds[k] == 1 &&
            settles.prepared && settles.prepared->error.empty() && settles.prepared->stale >= 0 && !settles.moved() &&
            planner.decode_round() == start,
        at + "a pass a round measured, the layouts prepared again, decoding where it was");
  if (!settles.prepared || settles.prepared->stale < 0) return;
  int cut = -1;
  for (size_t i = 0; i < settles.prepared->classes.size(); ++i)
    if (settles.prepared->classes[i] == start.cls && settles.prepared->room_mib[i] > 0) cut = int(i);
  check(cut >= 0 && planner.entered_layout() == settles.prepared->stale &&
            planner.entered_layout() + 1 == int(planner.prepared_layouts().size()),
        at + "a layout of its class leaves the pass a room, the entered one last beside it");
  if (cut < 0) return;
  const std::vector<double> rates = prepared_rates(planner.prepared_layouts(), load.rounds, chain, {},
                                                   planner.entered_layout(), 1.0);
  const double move_ms = load.in().move_ms[size_t(cut)] + MeasuredLoad::kSolveMs;
  const double gain = 3.0 / rates[size_t(planner.entered_layout())] - 3.0 / rates[size_t(cut)];
  const PassRoomQuote whole_pass = load.in().pass, cut_pass = planner.prepared_layouts()[size_t(cut)].pass;
  std::printf("  %sa room of %d MiB: a pass costs %.3f ms against %.3f, a chain's round %.3f against %.3f; the move "
              "%.1f ms\n",
              at.c_str(), int(settles.prepared->room_mib[size_t(cut)]), cut_pass.pass_ms, whole_pass.pass_ms,
              planner.prepared_layouts()[size_t(cut)].prices.ms[1], load.in().prices.ms[1], move_ms);
  check(gain > 0.0, at + "the passes it spares pay for its rounds");
  if (!(gain > 0.0)) return;
  int weighings = 0;
  while (weighings <= int(std::ceil(move_ms / gain)) && planner.decode_round() == start) {
    load.weigh(chain, 2048);
    ++weighings;
  }
  const DecodeLayoutRound in_cut = planner.decode_round();
  check(in_cut.pass_room_mib == settles.prepared->room_mib[size_t(cut)] && in_cut.cls == start.cls &&
            std::none_of(planner.prepared_layouts().begin(), planner.prepared_layouts().end(),
                         [&](const PreparedLayout& l) {
                           return l.round == start || l.move_ms.size() != planner.prepared_layouts().size();
                         }),
        at + "within the rental's bound decoding enters it, and the layout left is gone (" +
            std::to_string(weighings) + " weighings)");

  // Many rounds and no pass: every resident is worth its copy back again.
  DecodedMix many = chain;
  many.tokens = many.round_tokens = 3.0 * 4096;
  many.rounds[1] = 4096;
  const DecodeHomeChoice rare = load.weigh(many);  // the block's first rounds had a pass each
  check(rare.settled && planner.workload().reply_rounds[k] >= 512 && rare.prepared && rare.prepared->error.empty(),
        at + "thousands of rounds and no pass, prepared again");
  for (int n = 0; n < 4 && planner.decode_round() != start; ++n) load.weigh(many);
  load.weigh(many);
  check(planner.decode_round() == start && planner.workload().reply_rounds[k] >= 4096,
        at + "decoding leaves the room");

  // The same in replies of 70 rounds: each block bounds the rounds for a pass by those since the last.
  // Over a link 64 times slower, so that a room pays over hundreds of rounds.
  MeasuredLoad short_replies(budget, true);
  short_replies.rig.hw.pcie_h2d_bytes_per_ms /= 64.0;
  short_replies.planner.clear_cache();
  short_replies.start();
  for (int n = 0; n < 1000 && short_replies.planner.decode_round().pass_room_mib == 0; ++n)
    short_replies.weigh(chain, 2048);
  check(short_replies.planner.decode_round().pass_room_mib > 0, at + "decoding enters the room again");
  DecodedMix seventy = chain;
  seventy.tokens = seventy.round_tokens = 3.0 * 70;
  seventy.rounds[1] = 70;
  int replies = 0;
  for (; replies < 500 && short_replies.planner.decode_round().pass_room_mib > 0; ++replies)
    short_replies.weigh(seventy);
  check(short_replies.planner.decode_round().pass_room_mib == 0 &&
            short_replies.planner.workload().reply_rounds[k] > 128,
        at + "replies of 70 rounds without a pass leave it too (" + std::to_string(replies) + ")");

  // Closed and loaded again: the prior, and the layouts of a planner that measured nothing.
  planner.clear_choices();
  planner.clear_cache();
  load.start();
  MeasuredLoad fresh(budget, true);
  bool alike = planner.workload() == fresh.planner.workload() &&
               planner.decode_round() == fresh.planner.decode_round() &&
               planner.prepared_layouts().size() == fresh.planner.prepared_layouts().size() &&
               load.entered.layout_hash == fresh.entered.layout_hash &&
               planner.workload_block(start.cls).rounds == 0.0 &&
               planner.reply_estimates() == fresh.planner.reply_estimates();
  for (size_t i = 0; alike && i < fresh.planner.prepared_layouts().size(); ++i) {
    const PreparedLayout &a = planner.prepared_layouts()[i], &b = fresh.planner.prepared_layouts()[i];
    alike = a.round == b.round && a.prices.ms == b.prices.ms && a.prices.lookup_ms == b.prices.lookup_ms &&
            a.move_ms == b.move_ms && a.least_saves == b.least_saves;
  }
  check(alike, at + "the next load starts from the prior");

  // Copied text without a drafter on a device that holds every weight: the lookups' layout solved for rounds of 4 rows,
  // which plain decoding's serves as it did, its round one row whatever it decoded.
  MeasuredLoad copies(16 * kGiB, false);
  const DecodeLayoutRound plain = copies.planner.decode_round();
  const uint64_t misses = copies.planner.decode_layout_cache_misses();
  const DecodeHomeChoice width =
      copies.weigh({.tokens = 256.0, .lookup_tokens = 256.0, .lookup_rounds = {64.0}});
  check(plain == DecodeLayoutRound{.sessions = 1, .round_width = 0, .cls = ReplyClass::plain} && width.settled &&
            width.settled->kind_rounds == std::array<double, kReplyClasses>{0.0, 0.0, 64.0} &&
            copies.planner.workload().round_width == std::array<int, kReplyClasses>{0, 0, 3} && width.prepared &&
            width.prepared->error.empty() && width.prepared->kept == std::vector<bool>{true} &&
            width.prepared->stale == -1 && copies.planner.prepared_layouts().size() == 1 &&
            copies.planner.decode_layout_cache_misses() == misses + 1 && copies.planner.decode_round() == plain,
        "measured: lookups of 3 drafts, one layout more solved, and the entered one of its placement kept");

  // A room the context does not fit beside: the whole budget's layout, found again under the room's request.
  MeasuredLoad tight(3 * kGiB, true);
  PlanRequest whole = tight.request(), roomed = whole;
  roomed.work.pass_room_bytes = 3070 * kMiB;
  UnifiedPlanner solver;
  const UnifiedPlan on_whole = solver.solve_decode_layout(whole, whole.work.post_ctx());
  PlanRequest small = whole;
  small.state.budgets.device_bytes -= roomed.work.pass_room_bytes;
  const UnifiedPlan on_small = UnifiedPlanner().solve_decode_layout(small, small.work.post_ctx());
  check(on_whole.ok && walk_device_need(on_whole.walk_result) <= whole.state.budgets.device_bytes &&
            (!on_small.ok || walk_device_need(on_small.walk_result) > small.state.budgets.device_bytes),
        "measured: the context fits the budget and not what the room leaves of it");
  const UnifiedPlan by_room = solver.solve_decode_layout(roomed, roomed.work.post_ctx());
  const uint64_t solved = solver.decode_layout_cache_misses();
  const UnifiedPlan again = solver.solve_decode_layout(roomed, roomed.work.post_ctx());
  check(by_room.ok && by_room.takes_pass_room && by_room.layout_hash == on_whole.layout_hash &&
            again.takes_pass_room && again.layout_hash == on_whole.layout_hash &&
            solver.decode_layout_cache_misses() == solved && !on_whole.takes_pass_room,
        "measured: a context that does not fit beside the room takes it");

  // Lookups of 3 drafts, all kept, which another layout decodes faster than the drafted one, whose own rounds do not.
  const DecodedMix copied{.tokens = 4.0, .lookup_tokens = 4.0, .lookup_rounds = {1.0}};
  // Prepared again with one more beside it, a layout of the drafted class that leaves a pass room: what was lost against
  // the lookups' or plain decoding's, prepared as it was, counts on.
  MeasuredLoad lost(budget, true);
  for (int n = 0; n < 56; ++n) lost.weigh(chain, 2048);
  DecodeHomeChoice anew;
  for (int n = 0; n < 8; ++n) anew = lost.weigh(copied, 2048);
  const DecodeHomeChoice after = lost.weigh(copied);
  check(anew.prepared && anew.prepared->stale >= 0 && anew.drafters && anew.drafters->lost_ms > 4.0 &&
            !anew.moved() && after.drafters && !after.moved() && after.drafters->to_class != ReplyClass::drafted &&
            after.drafters->to_class == anew.drafters->to_class &&
            after.drafters->lost_ms > anew.drafters->lost_ms,
        "measured: prepared again beside one more, what was lost against a layout that stays counts on");

  // Prepared again for the rounds of a pass alone, the layouts for what they were: the loss goes on.  On the first
  // budget, from 4.5 GiB down in steps of 64 MiB, where a pass of 512 rows every 4 rounds asks for that and no room
  // pays.
  bool as_before = false;
  for (uint64_t on = 4608 * kMiB; on >= budget && !as_before; on -= 64 * kMiB) {
    MeasuredLoad kept(on, true);
    for (int n = 0; n < 56; ++n) kept.weigh(chain, n % 4 == 0 ? 512 : 0);
    for (int n = 0; n < 7; ++n) kept.weigh(copied);
    const std::vector<PreparedLayout> before = kept.planner.prepared_layouts();
    const DecodeHomeChoice passes = kept.weigh(copied), then = kept.weigh(copied);
    const std::vector<PreparedLayout>& now = kept.planner.prepared_layouts();
    if (!passes.prepared || !std::equal(before.begin(), before.end(), now.begin(), now.end(),
                                        [](const PreparedLayout& a, const PreparedLayout& b) {
                                          return a.round == b.round;
                                        }))
      continue;
    as_before = true;
    check(passes.settled && passes.settled->was.round_width == passes.settled->now.round_width && passes.drafters &&
              passes.drafters->lost_ms > 1.0 && then.drafters && then.drafters->lost_ms > passes.drafters->lost_ms,
          "measured on " + std::to_string(on / kMiB) +
              " MiB: prepared again as they were, and what was lost against the others still counts");
  }
  check(as_before, "measured: a budget where the layouts prepared again for a pass are those before");

  // The passes weighed are those wider than the room every session keeps.
  MeasuredLoad bound(budget, true, /*bound_pass_rows=*/1024);
  bound.planner.prompt_passed(1024);
  bound.weigh(chain, 1025);
  const WorkloadBlock block = bound.planner.workload_block(bound.planner.decode_round().cls);
  check(bound.planner.least_pass_rows() == 1025 && block.passes == 1.0 && block.pass_rows == 1025.0,
        "measured: a pass within the room each session keeps is not weighed");
}

// Where the layout for the round measured is where the bound one is, that one serves on (no publish for no change of
// place) until a context where the two differ, which is solved for the round measured; what a launch on the bound
// layout reads is as before the solves.
void test_settled_round_taken() {
  // A load whose drafter may draft 3 as well, and what it decodes: 64 rounds of those, all kept.
  const auto start = [](MeasuredLoad* load) {
    load->rounds.plans.push_back({.width = 3, .drafter = 0, .tokens = 2.0});
    load->start();
  };
  const DecodedMix threes{.tokens = 256.0, .round_tokens = 256.0, .rounds = {0.0, 0.0, 64.0}};
  constexpr uint64_t kMost = 6 * kGiB;
  // The least budget where the drafted layout is the one decoding starts in and both rounds' are one at 2,048 tokens
  // and two past 4,096, in 16 MiB steps.
  const auto one_place = [](const MeasuredLoad& load, int64_t pos) {
    std::array<UnifiedPlan, 2> of;
    for (const int width : {3, 7}) {
      PlanRequest r = load.request();
      r.bound_model = nullptr;
      r.work.pos_begin = pos;
      r.work.round_width = width;
      of[size_t(width > 3)] = UnifiedPlanner().solve_decode_layout(r, r.work.post_ctx());
    }
    return of[0].ok && of[1].ok && holds_all_of(of[0], of[1]) && holds_all_of(of[1], of[0]);
  };
  uint64_t budget = 2 * kGiB;
  for (; budget < kMost; budget += 16 * kMiB) {
    MeasuredLoad at(budget, true);
    start(&at);
    if (at.planner.decode_round().cls == ReplyClass::drafted && one_place(at, 2048) && !one_place(at, 5000)) break;
  }
  check(budget < kMost, "settled round: a budget where the rounds' rows place the weights only at a longer context");
  if (budget >= kMost) return;
  std::printf("  settled round: at %d MiB\n", int(budget / kMiB));
  MeasuredLoad load(budget, true);
  start(&load);
  UnifiedPlanner& planner = load.planner;
  const UnifiedPlan bound = load.publish();
  const DecodeLayoutRound seven = planner.decode_round();
  check(bound.ok && planner.bound_decode(load.request()), "settled round: the entered layout is bound");
  const DecodeHomeChoice settles = load.weigh(threes);
  const auto serves = [&] {
    const auto by = planner.bound_decode(load.request());
    return by && by->layout_hash == bound.layout_hash;
  };
  check(settles.prepared && settles.prepared->stale == -1 &&
            planner.workload().round_width == std::array<int, kReplyClasses>{3, 0, 15} &&
            planner.decode_round() == seven && serves(),
        "settled round: solved for rounds of 4 rows, and the bound layout of that placement serves on");
  DecodeLayoutRound fits = seven;
  fits.round_width = 3;
  check(planner.whole_budget_round() == fits, "settled round: a context has to fit the round homes will solve for");
  load.weigh(threes);
  check(planner.decode_round() == seven && serves(), "settled round: at every home the bound layout serves");

  load.base.work.pos_begin = 5000;  // the next bucket of the context: the bound layout does not reach it
  check(!planner.bound_decode(load.request()), "settled round: a context the bound layout does not serve");
  planner.weigh_decode_layouts({.budget = 0,
                                .request = [&] { return load.request(); },
                                .rounds = [&] { return load.rounds; },
                                .prices_at = kLayoutPriceContext,
                                .cache_layers = {}});
  PlanRequest wide = load.request();
  fits.stamp(&wide);
  check(planner.decode_round() == fits && load.in().round == fits && planner.whole_budget_round() == fits &&
            load.publish().layout_hash == UnifiedPlanner().solve_decode_layout(wide, wide.work.post_ctx()).layout_hash,
        "settled round: the home there solves for the round measured, nothing decoded since");

  // With no layout bound the home publishes one anyway: for the round measured, at once.
  MeasuredLoad unbound(budget, true);
  start(&unbound);
  unbound.weigh(threes);
  check(unbound.planner.decode_round() == fits && unbound.in().round == fits,
        "settled round: taken at once where no layout is bound");
}

// The solves of a preparation leave what a launch on the bound layout reads as it was, where they place a layout
// elsewhere too: the entered one stays, for its round, and a context has to fit that one.
void test_preparation_keeps_the_bound_layout() {
  // What is measured of the bound layout's own round, 3 drafts for its 7, places that round's layout elsewhere on some
  // budget: the bound one is kept beside it, the last.
  const DecodedMix threes{.tokens = 256.0, .round_tokens = 256.0, .rounds = {0.0, 0.0, 64.0}};
  int stale_at = 0;
  for (int mib = 1536; mib <= 6144 && stale_at == 0; mib += 64) {
    MeasuredLoad load(uint64_t(mib) * kMiB, true);
    load.rounds.plans.push_back({.width = 3, .drafter = 0, .tokens = 2.0});
    load.start();
    UnifiedPlanner& planner = load.planner;
    const DecodeLayoutRound in = planner.decode_round();
    if (in.cls != ReplyClass::drafted) continue;
    const UnifiedPlan bound = load.publish();
    const KeptDecodeRent rent = planner.kept_decode_rent();
    const DecodeHomeChoice c = load.weigh(threes);
    if (!c.prepared || c.prepared->stale < 0 || c.moved()) continue;
    stale_at = mib;
    const auto by = planner.bound_decode(load.request());
    check(c.prepared->error.empty() && planner.entered_layout() == c.prepared->stale && planner.decode_round() == in &&
              by && by->layout_hash == bound.layout_hash &&
              planner.kept_decode_rent().layout_hash == rent.layout_hash &&
              planner.kept_decode_rent().rounds == rent.rounds,
          "bound layout at " + std::to_string(mib) + " MiB: its round's layout elsewhere, a round launches on it as "
          "before");
  }
  check(stale_at > 0, "bound layout: a budget where the round measured is placed elsewhere");

  const DecodedMix copied{.tokens = 64.0, .lookup_tokens = 64.0, .lookup_rounds = {64.0}};
  for (const uint64_t mib : {2560, 2816, 3072}) {
    MeasuredLoad load(mib * kMiB, true);
    UnifiedPlanner& planner = load.planner;
    const UnifiedPlan bound = load.publish();
    const KeptDecodeRent rent = planner.kept_decode_rent();
    const DecodeLayoutRound in = planner.decode_round();
    const DecodeHomeChoice c = load.weigh(copied);
    const std::string at = "bound layout at " + std::to_string(mib) + " MiB: ";
    check(c.prepared && c.prepared->error.empty() && planner.decode_round() == in, at + "layouts prepared beside it");
    PlanRequest prompt = load.request();
    prompt.work.rows = 2;
    prompt.work.is_decode_round = false;
    const auto by = planner.bound_decode(load.request());
    check(by && by->layout_hash == bound.layout_hash && planner.kept_decode_rent().layout_hash == rent.layout_hash &&
              planner.kept_decode_rent().rounds == rent.rounds,
          at + "a round launches on it as before");
    if (planner.bound_decode_pass(prompt) == nullptr) check(false, at + "so does a prompt of two rows");

    // With none bound, what is left is the layout this home then publishes: bound, it serves with nothing solved.
    MeasuredLoad unbound(mib * kMiB, true);
    unbound.planner.clear_cache();
    const DecodeHomeChoice d = unbound.weigh(copied);
    PlanRequest home = unbound.request();
    const UnifiedPlan publishes = UnifiedPlanner().solve_decode_layout(home, home.work.post_ctx());
    home.state.active_phase = 1;
    home.state.active_layout_hash = publishes.layout_hash;
    home.state.active_kv_indexed = publishes.kv_indexed;
    home.state.prev_decode_resident_keys = publishes.resident_keys;
    check(d.prepared && d.prepared->error.empty() && unbound.planner.bound_decode(home),
          at + "none bound, the entered layout is the one a launch goes by");
  }
}

// A bound layout that took the room its request leaves a prompt pass serves a launch on the whole budget; one that did
// not is refused beside a room it does not fit.
void test_bound_layout_that_took_the_room() {
  MeasuredLoad load(3 * kGiB, true);
  UnifiedPlanner& planner = load.planner;
  planner.clear_cache();
  PlanRequest roomed = load.request();
  roomed.work.pass_room_bytes = 3070 * kMiB;
  const auto bind = [&](const UnifiedPlan& p) {
    roomed.state.active_phase = 1;
    roomed.state.active_layout_hash = p.layout_hash;
    roomed.state.active_kv_indexed = p.kv_indexed;
    roomed.state.prev_decode_resident_keys = p.resident_keys;
  };
  const PlanRequest whole = load.request();
  const UnifiedPlan without = planner.solve_decode_layout(whole, whole.work.post_ctx());
  bind(without);
  check(without.ok && !planner.bound_decode(roomed), "bound beside a room: a layout larger than it leaves is refused");
  roomed.state = whole.state;
  const UnifiedPlan took = planner.solve_decode_layout(roomed, roomed.work.post_ctx());
  bind(took);
  const auto by = planner.bound_decode(roomed);
  check(took.takes_pass_room && by && by->takes_pass_room && by->layout_hash == took.layout_hash,
        "bound beside a room: one that took it for want of any that fits serves on");
}

// The pass quoted lies within the context: from a position near its end, where it still fits before that; and a
// prompt settles at no more rows than the context holds.
void test_quoted_pass_within_the_context() {
  Workload stated = workload_prior(true, 7, {3, 7, 15}, 0.0);
  stated.prompt_rows = {2048, 2048, 2048};
  const auto quote_at = [&](int64_t pos) {
    MeasuredLoad load(3 * kGiB, true);
    load.base.work.pos_begin = pos;
    std::vector<ManifestRequest> asked;
    PlanRequest r = load.request();
    r.build_manifest = [&, stated_by = r.build_manifest](const ManifestRequest& m) {
      if (m.phase == interfaces::ManifestPhase::prefill) asked.push_back(m);
      return stated_by(m);
    };
    UnifiedPlanner fresh;
    const auto layouts = fresh.prepare_decode_layouts(r, r.work.post_ctx(),
                                                      fresh.solve_decode_layout(r, r.work.post_ctx()), stated,
                                                      load.rounds, kLayoutPriceContext, nullptr);
    int64_t end = 0;
    for (const ManifestRequest& m : asked) end = std::max(end, m.pos_begin + m.rows);
    return std::pair(layouts[0].pass, end);
  };
  const auto [near_end, end] = quote_at(7000);
  const auto [fits, fits_end] = quote_at(8192 - 2048);
  check(near_end.quoted && near_end.pass_rows == 2048 && end == 8192 && fits_end == 8192 &&
            near_end.pass_ms == fits.pass_ms && near_end.displaced_bytes == fits.displaced_bytes,
        "quoted pass: one of 2048 rows at 7000 of 8192 ends with the context (" + std::to_string(end) + ")");

  MeasuredLoad small(3 * kGiB, true, 0, /*max_ctx=*/3500);
  const DecodedMix chain{.tokens = 192.0, .round_tokens = 192.0, .rounds = {0.0, 64.0}};
  small.weigh(chain, 3000);
  check(small.planner.workload().prompt_rows[size_t(small.planner.decode_round().cls)] == 3500,
        "quoted pass: prompts of 3000 rows in a context of 3500 settle at 3500, not past it");
}

// plan::decode_home_budgets: the decode budgets (else the budgets), the device's less the stamped room.
void test_decode_home_budgets() {
  PlanRequest req;
  req.state.budgets = {.device_bytes = 9000 * kMiB, .pinned_bytes = 5 * kGiB, .ram_bytes = 7 * kGiB};
  req.work.pass_room_bytes = 140 * kMiB;
  const PrefillBudgets without = decode_home_budgets(req);
  check(without.device_bytes == 8860 * kMiB && without.pinned_bytes == 5 * kGiB && without.ram_bytes == 7 * kGiB,
        "decode home budgets: no decode budgets, the budgets' device less the room");
  req.state.decode_budgets =
      PrefillBudgets{.device_bytes = 13284 * kMiB, .pinned_bytes = 6 * kGiB, .ram_bytes = 16 * kGiB};
  const PrefillBudgets with = decode_home_budgets(req);
  check(with.device_bytes == 13144 * kMiB && with.pinned_bytes == 6 * kGiB && with.ram_bytes == 16 * kGiB,
        "decode home budgets: 13284 MiB less a room of 140 MiB, the host's untouched");
  req.work.pass_room_bytes = 0;
  check(decode_home_budgets(req).device_bytes == 13284 * kMiB, "decode home budgets: no room, the whole budget");
  req.work.pass_room_bytes = 3 * kGiB;
  req.state.decode_budgets->device_bytes = 0;
  check(decode_home_budgets(req).device_bytes == 0, "decode home budgets: an unbounded device stays unbounded");
  req.state.decode_budgets->device_bytes = 3 * kGiB;
  check(decode_home_budgets(req).device_bytes == 3 * kGiB,
        "decode home budgets: a device no larger than the room keeps its budget");
}

// A bound decode layout serves a prompt (UnifiedPlanner::bound_decode_pass) only where it fits the budget less the
// room the request's layout leaves a prompt pass.
void test_bound_layout_fits_beside_the_room() {
  SettledCase c;
  UnifiedPlanner planner;
  const UnifiedPlan bound = c.solve(planner, 3, 1);
  check(bound.ok && holds_every_weight(bound), "bound layout and room: solved: " + bound.error);
  if (!bound.ok) return;
  PlanRequest prompt = c.rig.req;
  prompt.state.budgets.device_bytes = 8 * kGiB;
  prompt.state.active_phase = 1;
  prompt.state.active_layout_hash = bound.layout_hash;
  prompt.state.active_kv_indexed = bound.kv_indexed;
  prompt.state.prev_decode_resident_keys = bound.resident_keys;
  prompt.work.rows = 2;
  prompt.work.pos_begin = 0;
  prompt.work.is_decode_round = false;
  const uint64_t slack = 8 * kGiB - walk_device_need(bound.walk_result);
  const auto served = [&](uint64_t room) {
    PlanRequest r = prompt;
    r.work.pass_room_bytes = room;
    const auto by = planner.bound_decode_pass(r);
    return by && by->layout_hash == bound.layout_hash;
  };
  check(served(0) && served(slack), "bound layout and room: served without a room and with one it fits beside");
  check(!served(slack + 1), "bound layout and room: refused where the room is a byte more than it leaves free");
}

void test_round_launches() {
  check(round_launches(1, 16, true) == 1 && round_launches(4, 4, true) == 1 && round_launches(5, 4, true) == 2 &&
            round_launches(3, 16, true) == 3 && round_launches(3, 4, false) == 3,
        "round launches: as many sessions as a launch of 16 rows holds, one each where rounds share none");
}

// plan::pass_charge over a link of 38e6 bytes a ms and a device of 1.8e9.
void test_pass_charge() {
  HardwareSpeeds sp = moe_speeds();
  sp.pcie_h2d_bytes_per_ms = 38.0e6;
  sp.gpu_hbm_bytes_per_ms = 1.8e9;
  const double saved = 1.0 / 38.0e6 - 1.0 / 1.8e9;  // ms a byte read from the device rather than over the link
  const PassCharge chat = pass_charge(1, 10.0, sp), two = pass_charge(2, 0.0, sp);
  check(near_to(chat.back * 38.0e6, 1.0) && near_to(chat.read / saved, 11.0),
        "pass charge: one session at weight 10, a copy back once and a read eleven times");
  check(near_to(two.back * 38.0e6, 2.0) && near_to(two.read / saved, 2.0),
        "pass charge: two sessions at weight 0, both held up by either");
  sp.gpu_hbm_bytes_per_ms = 20.0e6;
  check(pass_charge(1, 10.0, sp).read == 0.0, "pass charge: a device slower than the link, no read charged");
}

// plan::pass_room_shed in MiB: a copy back costs 0.0275 ms a MiB, a read 0.3025, a reply 10 rounds.
void test_pass_room_shed() {
  const PassCharge charge{.back = 0.0275 / double(kMiB), .read = 0.3025 / double(kMiB)};
  const auto item = [](uint64_t mib, double ms_a_mib, bool read) {
    return PassShedItem{mib * kMiB, ms_a_mib / double(kMiB), read};
  };
  const auto sheds = [&](std::vector<PassShedItem> items, uint64_t displaced, uint64_t past_room, uint64_t mib,
                         double ms, int launches = 1) {
    const PassShed s = pass_room_shed(std::move(items), displaced * kMiB, past_room * kMiB, charge, 10, launches);
    return s.bytes == mib * kMiB && near_to(s.saves_ms, ms);
  };
  const PassShedItem x = item(260, 1.8 / 260.0, true), y = item(160, 0.0464, true), z = item(64, 0.002, true);
  const PassShedItem v = item(100, 0.001, false), worthless = item(300, 0.0, true);
  check(sheds({x, y}, 140, 140, 0, 0.0), "pass shed: residents that save a reply more than their copy back stay");
  check(sheds({x, y, z}, 140, 140, 64, 0.48), "pass shed: the 64 MiB that save less go, 64 x (0.0275 - 0.02) ms");
  check(sheds({x, y, z, v}, 140, 40, 140, 2.05),
        "pass shed: a weight the pass does not read first, then the read bytes past the room");
  check(sheds({z}, 140, 24, 24, 0.18), "pass shed: read bytes the room holds stay: shed, the pass would read them");
  check(sheds({worthless, z}, 140, 140, 64, 0.48), "pass shed: a weight that saves nothing is no candidate");
  check(sheds({x, y, z}, 0, 140, 0, 0.0), "pass shed: nothing displaced, nothing shed");
  check(sheds({z}, 140, 140, 0, 0.0, /*launches=*/2), "pass shed: rounds of two launches, a weight worth twice");
}

// plan::quote_pass_room on a hand-made layout, in MiB: a dense layer of 260, a drafter's context part of 160, its draft
// part of 256 (which the pass does not read) and an expert group of 100; the pass's low zone takes 1000 of 1500, a copy
// back costs 0.0275 ms a MiB and a read 0.3025, a reply is 10 rounds of 34 ms.
void test_quote_pass_room() {
  auto manifest = std::make_shared<ResourceManifest>();
  const auto add = [&](ObjectKind kind, int part, uint64_t mib) {
    interfaces::ResourceObject o;
    o.kind = kind;
    o.owner = {interfaces::OwnerKind::layer, 0};
    o.part = part;
    o.bytes = mib * kMiB;
    return manifest->add_object(std::move(o));
  };
  const int dense = add(ObjectKind::dense_weights, 0, 260), context = add(ObjectKind::drafter_weights, 0, 160);
  const int draft = add(ObjectKind::drafter_weights, 1, 256), experts = add(ObjectKind::expert_group, 0, 100);
  add(ObjectKind::kv_exact, 0, 64);
  const auto key = [&](int id) { return object_key_of(manifest->objects[size_t(id)]); };
  UnifiedPlan all;
  all.ok = true;
  all.manifest = manifest;
  all.walk_plan.keep.assign(manifest->objects.size(), Keep::resident);
  all.exec_ms = 34.0;
  const auto without = [&](int id) {
    UnifiedPlan p = all;
    p.walk_plan.keep[size_t(id)] = Keep::host_read;
    return p;
  };
  const flyx::plan::KeySet read = {key(dense), key(context), key(experts)};
  const PassCharge charge{.back = 0.0275 / double(kMiB), .read = 0.3025 / double(kMiB)};
  const auto quote = [&](const UnifiedPlan& p, const flyx::plan::KeySet& session, uint64_t pass_read, uint64_t budget,
                         int reply_rounds = 10, int launches = 1) {
    return quote_pass_room(p, session, read, pass_read * kMiB, 1000.0 * double(kMiB), budget * kMiB, charge,
                           reply_rounds, launches);
  };
  const auto is = [](const PassRoomQuote& q, uint64_t weights, uint64_t reads, uint64_t displaced, uint64_t link,
                     double pass_ms, double reply_ms) {
    return q.quoted && q.weight_bytes == weights * kMiB && q.read_bytes == reads * kMiB &&
           q.weight_room_bytes == 500 * kMiB && q.displaced_bytes == displaced * kMiB &&
           q.link_read_bytes == link * kMiB && near_to(q.pass_ms, pass_ms) && near_to(q.reply_ms, reply_ms);
  };
  check(is(quote(all, {}, 520, 1500), 776, 520, 276, 20, 13.64, 353.64),
        "pass quote: 776 MiB held, 500 left: 276 copied back, 20 of the 520 read over the link");
  check(is(quote(without(draft), {}, 520, 1500), 520, 520, 20, 20, 6.60, 346.60),
        "pass quote: without the draft part the pass does not read, less to copy back, the reads the same");
  check(is(quote(without(dense), {}, 520, 1500), 516, 260, 16, 260, 79.09, 419.09),
        "pass quote: a dense layer the layout lacks, the pass reads over the link whole");
  check(is(quote(all, {key(dense)}, 260, 1500), 516, 260, 16, 0, 0.44, 340.44),
        "pass quote: a weight a session holds on its own address is not the pool's");
  check(is(quote(all, {}, 520, 1500, 10, /*launches=*/2), 776, 520, 276, 20, 13.64, 693.64) &&
            is(quote(all, {}, 520, 1500, /*reply_rounds=*/0), 776, 520, 276, 20, 13.64, 0.0),
        "pass quote: rounds of two launches, and rounds not stated");
  check(!quote(all, {}, 520, 0).quoted && !quote(UnifiedPlan{}, {}, 520, 1500).quoted,
        "pass quote: no budget or no manifest, no quote");
}

// plan::pass_geometry_rows, plan::pass_footprint and plan::low_zone_bytes on hand-made manifests of two steps.
void test_pass_low_zone() {
  PlanRequest req;
  req.state.min_shape_rows = 512;
  req.state.max_prefill_rows = 16384;
  check(pass_geometry_rows(req, 16384) == 4096 && pass_geometry_rows(req, 1236) == 1236 &&
            pass_geometry_rows(req, 512) == 512 && pass_geometry_rows(req, 2) == 2,
        "pass geometry: a prompt's rows, at most 4,096");
  req.state.min_shape_rows = 8192;
  check(pass_geometry_rows(req, 16384) == 8192, "pass geometry: the first wide kernel width where that is more");
  req.work.prefill_passes.emplace();
  req.work.prefill_passes->explicit_chunk = 6000;
  check(pass_geometry_rows(req, 16384) == 6000, "pass geometry: within the chunk the caller asked for");

  // Rows of 2 KiB of workspace past 1 MiB and 4 KiB of row results; weight reads of 100, 200 and 50 MiB a step.
  const auto manifest_of = [](int rows) {
    ResourceManifest m;
    const auto add = [&](ObjectKind kind, int layer, uint64_t bytes) {
      interfaces::ResourceObject o;
      o.kind = kind;
      o.owner = {interfaces::OwnerKind::layer, layer};
      o.bytes = bytes;
      o.persistent = kind != ObjectKind::row_result;
      return m.add_object(std::move(o));
    };
    const uint64_t weights[] = {100 * kMiB, 200 * kMiB, 50 * kMiB}, kv[] = {48 * kMiB, 16 * kMiB, 0};
    const int result = add(ObjectKind::row_result, 0, uint64_t(rows) * 4096);
    for (int s = 0; s < 3; ++s) {
      interfaces::ResourceStep step;
      step.rows = rows;
      step.workspace_ops = {{"layer workspace", kMiB + uint64_t(rows) * 2048, {}}};
      const auto use = [&](int object, uint64_t bytes) {
        interfaces::StepUse u;
        u.object = object;
        u.bytes = bytes;
        step.uses.push_back(u);
      };
      use(add(ObjectKind::dense_weights, s, weights[s]), weights[s]);
      if (kv[s]) use(add(ObjectKind::kv_exact, s, kv[s]), kv[s]);
      use(result, uint64_t(rows) * 4096);
      m.steps.push_back(std::move(step));
    }
    return m;
  };
  const ResourceManifest lo = manifest_of(1), hi = manifest_of(1024);
  flyx::plan::KeySet home;
  for (const auto& o : hi.objects)
    if (o.kind == ObjectKind::kv_exact && o.owner.index == 0) home.insert(object_key_of(o));
  const PassFootprint f = pass_footprint(lo, hi, 1024, home, 2 * kMiB);
  check(near_to(f.ws_base, double(kMiB)) && near_to(f.ws_per_row, 2048.0) && std::fabs(f.act_base) < 1e-6 &&
            near_to(f.act_per_row, 4096.0) && f.weight_pair_bytes == 300 * kMiB && f.kv_step_bytes == 48 * kMiB &&
            f.kv_bytes == 64 * kMiB && f.kv_off_home_bytes == 16 * kMiB,
        "pass footprint: bases and slopes a row, the widest two steps' weights, the K/V and what the home lacks of it");
  // 10 carried + 300 + (1 + 2) + 4 + 48 MiB; with kernels of 512 rows a MiB less of workspace.
  check(near_to(low_zone_bytes(f, 10 * kMiB, 1024, 1024), 365.0 * double(kMiB)) &&
            near_to(low_zone_bytes(f, 10 * kMiB, 1024, 512), 364.0 * double(kMiB)),
        "low zone: carried rows, the weight pair, workspace, row results and the K/V on the device");
  PassFootprint one_step = f;
  one_step.kv_step_bytes = 60 * kMiB;
  check(near_to(low_zone_bytes(one_step, 0, 1024, 1024), 367.0 * double(kMiB)),
        "low zone: the K/V a step reads where that is more than the home holds");
}

// UnifiedPlan::resident_values: the weights a decode layout placed by value, each on the device in its walk.
void test_resident_values() {
  BlockDrafterRig rig;
  for (const uint64_t gib : {3, 16}) {
    PlanRequest req = rig.request(1.0, 0, gib * kGiB);
    UnifiedPlanner planner;
    const UnifiedPlan p = planner.solve_decode_layout(req, req.work.post_ctx());
    const std::string on = "resident values on " + std::to_string(gib) + " GiB";
    check(p.ok && p.manifest, on + ": solved: " + p.error);
    if (!p.manifest) return;
    uint64_t valued = 0, held = 0, weights = 0;
    bool resident = !p.resident_values.empty();
    std::set<int> objects;
    for (const ResidentValue& v : p.resident_values) {
      const auto& o = p.manifest->objects[size_t(v.object)];
      resident = resident && is_weight_object_kind(o.kind) && p.walk_plan.keep[size_t(v.object)] == Keep::resident &&
                 v.saves >= 0.0 && objects.insert(v.object).second;
      valued += o.bytes;
    }
    for (const auto& o : p.manifest->objects) {
      if (!is_weight_object_kind(o.kind)) continue;
      weights += o.bytes;
      if (p.walk_plan.keep[size_t(o.id)] == Keep::resident) held += o.bytes;
    }
    check(resident && valued <= held, on + ": each a weight on the device, once");
    if (gib == 16) check(held == weights && valued == held, on + ": every weight of the model");
    req.work.rows = 2048;
    req.work.pos_begin = 0;
    req.work.is_decode_round = false;
    const UnifiedPlan prompt = planner.plan(req);
    check(prompt.ok && prompt.phase == 0 && prompt.resident_values.empty(), on + ": none for a prompt's plan");
  }
}

// plan::serves_alone on the rig's two layouts on 16 GiB, the drafted one with every weight on the device, against the
// same with the drafter in host memory.
void test_serves_alone() {
  BlockDrafterRig rig;
  const PlanRequest req = rig.request(1.0, 0, 16 * kGiB);
  UnifiedPlanner planner;
  PreparedLayout drafted, other;
  drafted.plan = planner.solve_decode_layout(req, req.work.post_ctx());
  check(drafted.plan.ok && drafted.plan.manifest, "serves alone: solved: " + drafted.plan.error);
  if (!drafted.plan.manifest) return;
  other.plan = drafted.plan;
  for (const auto& o : other.plan.manifest->objects)
    if (o.kind == ObjectKind::drafter_weights) other.plan.walk_plan.keep[size_t(o.id)] = Keep::host_read;
  const auto quoted = [](double ms) {
    PassRoomQuote q;
    q.quoted = true;
    q.pass_ms = ms;
    return q;
  };
  check(serves_alone(drafted, {}, other), "serves alone: it holds all the other holds, no pass quoted");
  other.pass = quoted(3.0);
  check(!serves_alone(drafted, quoted(5.0), other) && serves_alone(drafted, quoted(3.0), other) &&
            serves_alone(drafted, quoted(2.0), other),
        "serves alone: only where the other class's pass costs no more against it");
  check(!serves_alone(other, quoted(2.0), drafted) && !serves_alone(other, {}, drafted),
        "serves alone: a layout that lacks the drafter does not serve the drafted replies");
}

// UnifiedPlanner::prepare_decode_layouts where the workload states prompt passes, on BlockDrafterRig against the rule
// written out from the planner's pure functions, on a planner of its own: each class's layout on the whole budget,
// quoted for its pass; where its replies' rounds are stated, the pass displaces weights and shedding some pays, solved
// again on the budget less what the layout leaves free and sheds, the one a reply costs less in kept; then those left
// out whose class another serves as well.  Under the prior no pass is weighed and every first-output weight prepares
// the same layouts. Last, the premise the charge rests on, by the planner's own pass model: a prompt whose home is the
// cut layout copies less back after it, and still reads over the link before it what the cut gave up.
void test_pass_room_layouts() {
  BlockDrafterRig rig;
  struct ByRule {
    std::vector<PreparedLayout> layouts;  // round, plan, pass and passed_over
    bool ok = false, cut = false, holds_all = false;
    int dearer_at_end = 0;   // the cuts whose rounds cost more at the end of the served context
    int no_room_at_end = 0;  // of them, those whose room no layout fits beside there
    int room_past_end = 0;   // of those, the rooms as large as the budget there or larger
    // Where the drafted layout holds all the others hold: its own class's pass against it; and of the class whose pass
    // costs the most more against it than against its own layout, both.
    double own_pass_ms = 0.0, for_other_ms = 0.0, other_ms = 0.0;
  };
  const auto by_rule = [&](const PlanRequest& req, const Workload& w, uint64_t outside_manifest = 0) {
    ByRule out;
    UnifiedPlanner planner;
    const int64_t post_ctx = req.work.post_ctx();
    const uint64_t budget = req.state.budgets.device_bytes;
    const PassCharge charge = pass_charge(w.sessions, w.first_output_weight, rig.hw);
    std::array<std::function<PassRoomQuote(const UnifiedPlan&, int)>, kReplyClasses> quote_for;
    out.ok = true;
    for (const ReplyClass cls : {ReplyClass::drafted, ReplyClass::plain, ReplyClass::lookup}) {
      const int rows = std::min(w.prompt_rows[size_t(cls)], 4096), rounds = w.reply_rounds[size_t(cls)];
      const int pass_rows = std::min(rows, req.state.max_prefill_rows);
      PreparedLayout l;
      l.round = class_round(w, cls);
      PlanRequest at = req;
      l.round.stamp(&at);
      l.plan = planner.solve_decode_layout(at, post_ctx);
      if (!l.plan.ok || !l.plan.manifest) return ByRule{};
      ManifestRequest mr;
      mr.phase = interfaces::ManifestPhase::prefill;
      mr.order = ManifestOrder::pass_by_pass;
      mr.pos_begin = req.work.pos_begin;
      mr.context = req.work.max_ctx;
      mr.session_id = req.work.session_id;
      mr.speculation = true;
      mr.kv_format = req.work.kv_format;
      mr.expert_group = 1;
      mr.round_rows = 1;
      mr.rows = mr.pass_rows = 1;
      const auto lo = std::make_shared<ResourceManifest>(rig.req.build_manifest(mr));
      mr.rows = mr.pass_rows = rows;
      const auto hi = std::make_shared<ResourceManifest>(rig.req.build_manifest(mr));
      flyx::plan::KeySet read;
      uint64_t read_bytes = 0;
      for (const auto& step : hi->steps)
        for (const auto& u : step.uses)
          if (const auto& o = hi->objects[size_t(u.object)];  // the untied table's rows are gathered in place
              is_weight_object_kind(o.kind) && o.kind != ObjectKind::embed_weights &&
              read.insert(object_key_of(o)).second)
            read_bytes += (o.bytes + kPoolSlotAlignment - 1) / kPoolSlotAlignment * kPoolSlotAlignment;
      quote_for[size_t(cls)] = [=, &w](const UnifiedPlan& p, int reply_rounds) {
        const PassFootprint f = pass_footprint(*lo, *hi, rows, p.resident_keys, req.state.held_granule_bytes);
        PassRoomQuote q =
            quote_pass_room(p, {}, read, read_bytes, low_zone_bytes(f, 0, pass_rows, pass_rows), budget, charge,
                            reply_rounds, round_launches(w.sessions, p.shape.rows, rounds_share_launch(p)));
        q.pass_rows = pass_rows;
        return q;
      };
      const PassRoomQuote whole = quote_for[size_t(cls)](l.plan, rounds);
      l.pass = whole;
      std::vector<PassShedItem> items;
      for (const ResidentValue& v : l.plan.resident_values) {
        const auto& o = l.plan.manifest->objects[size_t(v.object)];
        items.push_back({(o.bytes + kPoolSlotAlignment - 1) / kPoolSlotAlignment * kPoolSlotAlignment, v.saves,
                         read.contains(object_key_of(o))});
      }
      const uint64_t past_room = whole.read_bytes - std::min(whole.read_bytes, whole.weight_room_bytes);
      const PassShed shed = pass_room_shed(items, whole.displaced_bytes, past_room, charge, rounds,
                                           round_launches(w.sessions, l.plan.shape.rows, rounds_share_launch(l.plan)));
      if (rounds > 0 && shed.bytes > 0) {
        const uint64_t kept = walk_device_need(l.plan.walk_result) - shed.bytes;
        const uint64_t granule = req.state.held_granule_bytes;
        DecodeLayoutRound cut = l.round;
        cut.pass_room_mib = uint16_t((budget - kept + granule - 1) / granule * granule / kMiB);
        PlanRequest there = req;
        there.state.budgets.device_bytes = budget - uint64_t(cut.pass_room_mib) * kMiB;
        l.round.stamp(&there);
        UnifiedPlan solved = planner.solve_decode_layout(there, post_ctx);
        if (solved.ok && solved.layout_hash != l.plan.layout_hash) {
          PassRoomQuote quote = quote_for[size_t(cls)](solved, rounds);
          if (quote.reply_ms < whole.reply_ms && req.work.max_ctx > post_ctx) {
            // A round costs what it costs here or, where that is more, at the end of the served context.
            const auto exec_at_end = [&](uint64_t device_bytes, bool must_fit) {
              PlanRequest end = there;
              end.state.budgets.device_bytes = device_bytes;
              const UnifiedPlan p = planner.solve_decode_layout(end, req.work.max_ctx, /*use_cache=*/false);
              const bool fits = !must_fit || walk_device_need(p.walk_result) <= device_bytes;
              return p.ok && fits ? p.exec_ms : std::numeric_limits<double>::infinity();
            };
            const double whole_end = exec_at_end(budget - outside_manifest, false);
            const uint64_t cut_budget = there.state.budgets.device_bytes;
            const double cut_end = exec_at_end(cut_budget - std::min(cut_budget - 1, outside_manifest), true);
            const bool no_place = std::isfinite(whole_end) && !std::isfinite(cut_end);
            out.no_room_at_end += no_place;
            out.room_past_end += no_place && cut_budget <= outside_manifest;
            const double dearer = std::isfinite(whole_end) ? l.plan.exec_ms + (cut_end - whole_end) : 0.0;
            if (dearer > solved.exec_ms) {
              quote.reply_ms += double(rounds) *
                                double(round_launches(w.sessions, solved.shape.rows, rounds_share_launch(solved))) *
                                (dearer - solved.exec_ms);
              ++out.dearer_at_end;
            }
          }
          const bool pays = quote.reply_ms < whole.reply_ms;
          l.passed_over = pays ? whole : quote;
          if (pays) {
            l.pass = quote;
            l.round = cut;
            l.plan = std::move(solved);
            out.cut = true;
          }
        }
      }
      out.layouts.push_back(std::move(l));
    }
    out.own_pass_ms = out.layouts[0].pass.pass_ms;
    out.holds_all = true;
    for (const ReplyClass cls : {ReplyClass::plain, ReplyClass::lookup}) {
      const PreparedLayout& other = out.layouts[size_t(cls)];
      out.holds_all = out.holds_all && holds_all_of(out.layouts[0].plan, other.plan);
      const double for_other_ms = quote_for[size_t(cls)](out.layouts[0].plan, 0).pass_ms;
      if (cls == ReplyClass::plain || for_other_ms - other.pass.pass_ms > out.for_other_ms - out.other_ms)
        out.for_other_ms = for_other_ms, out.other_ms = other.pass.pass_ms;
    }
    for (size_t i = out.layouts.size(); i-- > 1;) {
      const PreparedLayout l = out.layouts[i];
      const bool served = std::any_of(out.layouts.begin(), out.layouts.end(), [&](const PreparedLayout& by) {
        return by.round.cls != l.round.cls && holds_all_of(by.plan, l.plan) &&
               quote_for[size_t(l.round.cls)](by.plan, 0).pass_ms <= l.pass.pass_ms;
      });
      if (served) out.layouts.erase(out.layouts.begin() + std::ptrdiff_t(i));
    }
    return out;
  };
  const auto same_quote = [](const PassRoomQuote& a, const PassRoomQuote& b) {
    return a.quoted == b.quoted && a.pass_rows == b.pass_rows && a.weight_bytes == b.weight_bytes &&
           a.read_bytes == b.read_bytes && a.weight_room_bytes == b.weight_room_bytes &&
           a.displaced_bytes == b.displaced_bytes && a.link_read_bytes == b.link_read_bytes &&
           a.pass_ms == b.pass_ms && a.reply_ms == b.reply_ms;
  };
  const auto as_by_rule = [&](const std::vector<PreparedLayout>& got, const ByRule& want) {
    bool same = want.ok && got.size() == want.layouts.size();
    for (size_t i = 0; same && i < got.size(); ++i) {
      const PreparedLayout &a = got[i], &b = want.layouts[i];
      same = a.round == b.round && a.plan.layout_hash == b.plan.layout_hash && same_quote(a.pass, b.pass) &&
             same_quote(a.passed_over, b.passed_over) && a.move_ms.size() == got.size();
    }
    return same;
  };
  const auto prepare = [&](UnifiedPlanner& planner, const PlanRequest& req, const Workload& w) {
    const int64_t post_ctx = req.work.post_ctx();
    return planner.prepare_decode_layouts(req, post_ctx, planner.solve_decode_layout(req, post_ctx), w,
                                          rig.rounds(req), 64, nullptr);
  };
  const Workload prior = workload_prior(true, 7, {3, 7, 15}, 0.0);
  const auto request = [&](uint64_t budget) {
    PlanRequest r = rig.request(1.0, 0, budget);
    class_round(prior, ReplyClass::drafted).stamp(&r);
    return r;
  };
  const auto unquoted = [](const std::vector<PreparedLayout>& layouts) {
    return std::none_of(layouts.begin(), layouts.end(), [](const PreparedLayout& l) {
      return l.pass.quoted || l.passed_over.quoted || l.round.pass_room_mib != 0;
    });
  };
  const auto same_layouts = [](const std::vector<PreparedLayout>& a, const std::vector<PreparedLayout>& b) {
    bool same = a.size() == b.size();
    for (size_t i = 0; same && i < a.size(); ++i)
      same = a[i].round == b[i].round && a[i].plan.ok && b[i].plan.ok &&
             a[i].plan.layout_hash == b[i].plan.layout_hash && a[i].plan.exec_ms == b[i].plan.exec_ms &&
             bytes_off_gpu(a[i].plan) == bytes_off_gpu(b[i].plan) &&
             holds_weights_and_kv(a[i].plan) == holds_weights_and_kv(b[i].plan) &&
             a[i].prices.ms == b[i].prices.ms && a[i].prices.lookup_ms == b[i].prices.lookup_ms &&
             a[i].together.ms == b[i].together.ms && a[i].together.lookup_ms == b[i].together.lookup_ms &&
             a[i].move_ms == b[i].move_ms;
    return same;
  };

  Workload stated = prior;
  stated.prompt_rows = {2048, 1024, 1024};
  stated.reply_rounds = {1, 1, 1};
  uint64_t budget = 3 * kGiB;
  ByRule rule;
  for (; budget >= 1536 * kMiB; budget -= 256 * kMiB) {
    rule = by_rule(request(budget), stated);
    if (rule.ok && rule.cut) break;
  }
  check(rule.ok && rule.cut, "pass room: the rule cuts a layout at 3 GiB or below, down to 1.5 GiB");
  if (!rule.ok || !rule.cut) return;
  const std::string at = " at " + std::to_string(budget / kMiB) + " MiB";
  const PlanRequest req = request(budget);
  const auto name_of = [](ReplyClass cls) {
    return cls == ReplyClass::drafted ? "drafted" : cls == ReplyClass::plain ? "plain" : "lookup";
  };
  for (const PreparedLayout& l : rule.layouts)
    std::printf("  pass room%s, %s: %d MiB; %.1f MiB displaced, %.1f MiB read over the link, a reply %.3f cost-ms; "
                "passed over (%d): %.1f, %.1f, %.3f\n",
                at.c_str(), name_of(l.round.cls), int(l.round.pass_room_mib),
                double(l.pass.displaced_bytes) / double(kMiB), double(l.pass.link_read_bytes) / double(kMiB),
                l.pass.reply_ms, int(l.passed_over.quoted), double(l.passed_over.displaced_bytes) / double(kMiB),
                double(l.passed_over.link_read_bytes) / double(kMiB), l.passed_over.reply_ms);

  // Under the prior, at every weight, no pass and the layouts of weight 0.
  UnifiedPlanner prior_planner;
  const std::vector<PreparedLayout> under_prior = prepare(prior_planner, req, prior);
  check(!under_prior.empty() && unquoted(under_prior), "pass room" + at + ": the prior weighs no pass");
  for (const uint64_t on : {budget, 16 * kGiB}) {
    const PlanRequest r = request(on);
    UnifiedPlanner zero;
    const std::vector<PreparedLayout> at_zero = prepare(zero, r, prior);
    check(on == budget ? at_zero.size() > 1 : at_zero.size() == 1,
          "pass room on " + std::to_string(on / kMiB) + " MiB: the prior's layouts, " + std::to_string(at_zero.size()));
    for (const double weight : {plan::kChatFirstOutputWeight, plan::kMaxFirstOutputWeight}) {
      UnifiedPlanner planner;
      const std::vector<PreparedLayout> got = prepare(planner, r, workload_prior(true, 7, {3, 7, 15}, weight));
      check(unquoted(at_zero) && unquoted(got) && same_layouts(at_zero, got) &&
                start_layout(at_zero, rig.rounds(r)) == start_layout(got, rig.rounds(r)),
            "pass room on " + std::to_string(on / kMiB) + " MiB: the prior at weight " + std::to_string(weight) +
                ", the layouts, prices, moves and start of weight 0");
    }
  }

  UnifiedPlanner planner;
  const std::vector<PreparedLayout> got = prepare(planner, req, stated);
  check(as_by_rule(got, rule), "pass room" + at + ": prompts of 2,048 and 1,024 rows, the rule's layouts and quotes");
  Workload by_first_output = stated;
  by_first_output.first_output_weight = plan::kMaxFirstOutputWeight;
  UnifiedPlanner first_output;
  check(as_by_rule(prepare(first_output, req, by_first_output), by_rule(req, by_first_output)),
        "pass room" + at + ": the most a first output may weigh, the rule's");

  Workload long_replies = stated;
  long_replies.reply_rounds = {1000, 1000, 1000};
  UnifiedPlanner long_planner;
  const std::vector<PreparedLayout> for_long = prepare(long_planner, req, long_replies);
  check(as_by_rule(for_long, by_rule(req, long_replies)) && same_layouts(for_long, under_prior) &&
            for_long[0].pass.quoted,
        "pass room" + at + ": replies of 1,000 rounds, every resident worth its copy back: the prior's layouts");
  Workload short_prompts = stated;
  short_prompts.prompt_rows = {256, 256, 256};
  PlanRequest roomed = req;
  roomed.work.bound_pass_rows = 2048;
  UnifiedPlanner short_planner, roomed_planner;
  check(unquoted(prepare(short_planner, req, short_prompts)) && unquoted(prepare(roomed_planner, roomed, stated)),
        "pass room" + at + ": prompts below the shaped width, or within the room sessions keep, weigh no pass");
  const PlanRequest roomy = request(16 * kGiB);
  UnifiedPlanner roomy_planner;
  const std::vector<PreparedLayout> lone = prepare(roomy_planner, roomy, stated);
  check(lone.size() == 1 && lone[0].pass.quoted && lone[0].pass.displaced_bytes == 0 &&
            lone[0].round.pass_room_mib == 0 && !lone[0].passed_over.quoted,
        "pass room on 16 GiB: nothing displaced, no room, one layout");

  // Three sessions, their rounds more than one launch: held up together, a reply's rounds worth as many launches.
  int cut_together = 0;
  for (const int reply_rounds : {1, 8, 128, 8192}) {
    Workload together = stated;
    together.sessions = 3;
    together.reply_rounds.fill(reply_rounds);
    PlanRequest r = req;
    class_round(together, ReplyClass::drafted).stamp(&r);
    const ByRule want = by_rule(r, together);
    UnifiedPlanner three;
    check(as_by_rule(prepare(three, r, together), want), "pass room" + at + ": three sessions, replies of " +
                                                             std::to_string(reply_rounds) + " rounds, the rule's");
    cut_together += want.cut;
  }
  check(cut_together > 0 && cut_together < 4,
        "pass room" + at + ": three sessions, the shorter replies cut a layout and the longer none (" +
            std::to_string(cut_together) + " of 4)");

  // The room stays as the context fills.  Where the K/V takes the bytes that made it free, on a long context or by what
  // the session maps outside the manifest, its rounds cost what they cost there: one that no longer pays is not left.
  {
    int cut_long = 0, dearer = 0, given_up = 0, given_up_outside = 0;
    bool as_ruled = true;
    for (const int max_ctx : {8192, 65536, 262144})
      for (uint64_t on = 1536 * kMiB; on <= 4608 * kMiB; on += 512 * kMiB) {
        PlanRequest r = request(on);
        r.work.max_ctx = max_ctx;
        Workload w = stated;
        w.reply_rounds = {16, 16, 16};
        const ByRule alone = by_rule(r, w);
        if (!alone.ok) continue;
        PlanRequest more = r;
        const uint64_t outside = 384 * kMiB;
        more.kv_outside_manifest = [=](int64_t end) { return end >= max_ctx ? 64 * kMiB + outside : 64 * kMiB; };
        const ByRule beside = by_rule(more, w, outside);
        UnifiedPlanner on_long, with_outside;
        as_ruled = as_ruled && as_by_rule(prepare(on_long, r, w), alone) &&
                   as_by_rule(prepare(with_outside, more, w), beside);
        cut_long += alone.cut;
        dearer += alone.dearer_at_end;
        given_up += alone.dearer_at_end > 0 && !alone.cut;
        given_up_outside += alone.cut && !beside.cut;
      }
    std::printf("  pass room, the served context's end: %d cut, %d dearer there, %d given up, %d by the K/V outside "
                "the manifest\n", cut_long, dearer, given_up, given_up_outside);
    check(as_ruled, "pass room: contexts of 8,192 to 262,144 tokens, with K/V outside the manifest and without: the "
                    "rule's, a round at the dearer of the context's two positions");
    check(cut_long > 0 && dearer > 0 && given_up > 0 && given_up_outside > 0,
          "pass room: a room kept, one dearer at the end of the context, one given up for it, one for the K/V outside "
          "the manifest");

    // Where the K/V outside the manifest leaves no layout a place beside the room at the end of the context, the room
    // is not left, whether the budget there still holds the room itself or not.
    int no_room = 0, past_budget = 0, left = 0;
    as_ruled = true;
    for (uint64_t on = 1536 * kMiB; on <= 4608 * kMiB; on += 512 * kMiB)
      for (uint64_t rest = 128 * kMiB; rest <= 1024 * kMiB; rest += 128 * kMiB) {
        PlanRequest r = request(on);
        r.work.max_ctx = 8192;
        const uint64_t outside = on - rest;
        r.kv_outside_manifest = [=](int64_t end) { return end >= 8192 ? outside : 0; };
        Workload w = stated;
        w.reply_rounds = {16, 16, 16};
        const ByRule want = by_rule(r, w, outside);
        if (!want.ok || want.no_room_at_end == 0) continue;
        no_room += want.no_room_at_end;
        past_budget += want.room_past_end;
        left += want.cut;
        UnifiedPlanner filled;
        as_ruled = as_ruled && as_by_rule(prepare(filled, r, w), want);
      }
    std::printf("  pass room, no place for it at the served context's end: %d rooms, %d of them past the budget there; "
                "%d loads leave another\n", no_room, past_budget, left);
    check(past_budget > 0 && no_room > past_budget && as_ruled,
          "pass room: a room that does not fit at the end of the context is not left");
  }

  // A session whose kernels take 2,048 rows: a prompt of 4,096 quoted at the pass it runs.
  {
    PlanRequest narrow = req;
    narrow.state.max_prefill_rows = 2048;
    Workload wide_prompts = stated;
    wide_prompts.prompt_rows = {4096, 4096, 4096};
    UnifiedPlanner narrow_planner;
    const std::vector<PreparedLayout> quoted = prepare(narrow_planner, narrow, wide_prompts);
    check(as_by_rule(quoted, by_rule(narrow, wide_prompts)) && quoted[0].pass.pass_rows == 2048,
          "pass room" + at + ": kernels of 2,048 rows, a 4,096-row prompt quoted at a pass of 2,048");
  }

  // The embedding table, the least valuable weight, held on a budget that holds every weight: the pass gathers its
  // rows from the host copy, so the layout that gives it up reads no more over the link.
  {
    const auto holds_table = [](const UnifiedPlan& p) {
      return std::any_of(p.manifest->objects.begin(), p.manifest->objects.end(), [&](const auto& o) {
        return o.kind == ObjectKind::embed_weights && p.walk_plan.keep[size_t(o.id)] == Keep::resident;
      });
    };
    bool given_up = false;
    for (uint64_t on = 5 * kGiB; on >= 3 * kGiB && !given_up; on -= 64 * kMiB) {
      const PlanRequest r = request(on);
      UnifiedPlanner whole_planner, cut_planner;
      const UnifiedPlan whole = whole_planner.solve_decode_layout(r, r.work.post_ctx());
      if (!whole.ok || !holds_table(whole)) continue;
      const std::vector<PreparedLayout> cut = prepare(cut_planner, r, stated);
      if (cut[0].round.pass_room_mib == 0 || holds_table(cut[0].plan)) continue;
      given_up = true;
      const std::string there = "pass room on " + std::to_string(on / kMiB) + " MiB: ";
      std::printf("  %sthe embedding table given up, %.1f MiB read over the link against %.1f, %.3f cost-ms against "
                  "%.3f\n",
                  there.c_str(), double(cut[0].pass.link_read_bytes) / double(kMiB),
                  double(cut[0].passed_over.link_read_bytes) / double(kMiB), cut[0].pass.reply_ms,
                  cut[0].passed_over.reply_ms);
      check(as_by_rule(cut, by_rule(r, stated)), there + "the rule's, the embedding table given up");
      check(cut[0].pass.link_read_bytes <= cut[0].passed_over.link_read_bytes &&
                cut[0].pass.displaced_bytes < cut[0].passed_over.displaced_bytes,
            there + "without the table less is copied back and no more read over the link");
    }
    // Every weight held on 16 GiB: the table is among those the pass reads only where its host copy is pageable, or
    // where a step reads it whole (a tied head).
    const auto pass_reads = [&](const PlanRequest& r) {
      UnifiedPlanner all_planner;
      return prepare(all_planner, r, stated)[0].pass.read_bytes;
    };
    PlanRequest pinned = request(16 * kGiB);
    pinned.state.host_tiers_fixed = true;
    PlanRequest pageable = pinned, tied = pinned;
    for (const auto& o : under_prior[0].plan.manifest->objects)
      if (o.kind == ObjectKind::embed_weights) pageable.state.fixed_host_pageable_keys.insert(object_key_of(o));
    tied.build_manifest = [&](const ManifestRequest& mr) {
      ResourceManifest m = rig.req.build_manifest(mr);
      for (const auto& o : m.objects) {
        if (o.kind != ObjectKind::embed_weights) continue;
        interfaces::StepUse whole;
        whole.object = o.id;
        whole.bytes = o.bytes;
        m.steps.back().uses.push_back(whole);
      }
      return m;
    };
    const uint64_t gathered = pass_reads(pinned);
    check(gathered > 0 && pass_reads(pageable) == gathered + 500 * kMiB && pass_reads(tied) == gathered + 500 * kMiB,
          "pass room on 16 GiB: the table counts among the pass's reads from pageable memory or for a tied head alone");
    check(given_up, "pass room: a budget from 5 GiB down to 3 where the drafted layout gives up the embedding table");
  }

  // The drafted layout holds all the others hold.  Where its draft parts, which no pass reads, make another class's
  // pass displace more, one of its own stays; where that pass costs the same against either, it is alone, however much
  // its own class's wider pass displaces.  Replies whose rounds are not stated: no layout is cut.
  {
    bool apart = false, alone = false;
    Workload no_rounds = stated;
    no_rounds.reply_rounds = {};
    for (uint64_t on = 5 * kGiB; on >= 3 * kGiB && !(apart && alone); on -= 64 * kMiB) {
      const PlanRequest r = request(on);
      const ByRule want = by_rule(r, no_rounds);
      if (!want.ok || !want.holds_all) continue;
      const bool costs_more = want.for_other_ms > want.other_ms;
      const bool own_costs_more = want.own_pass_ms > want.other_ms;
      if (!(costs_more && !apart) && !(!costs_more && own_costs_more && !alone)) continue;
      (costs_more ? apart : alone) = true;
      UnifiedPlanner stated_planner, unstated;
      const std::vector<PreparedLayout> l = prepare(stated_planner, r, no_rounds);
      const std::string there = "pass room on " + std::to_string(on / kMiB) + " MiB: ";
      std::printf("  %sanother class's pass %.3f cost-ms against the drafted layout, %.3f against its own; the "
                  "drafted class's %.3f\n",
                  there.c_str(), want.for_other_ms, want.other_ms, want.own_pass_ms);
      check((l.size() > 1) == costs_more && as_by_rule(l, want),
            there + (costs_more ? "the drafted layout holds all, another class's pass costs more against it: not alone"
                                : "the drafted layout holds all, no other class's pass costs more: one"));
      check(prepare(unstated, r, prior).size() == 1, there + "no pass stated: one");
    }
    check(apart && alone, "pass room: budgets from 5 GiB down to 3 where another class's pass keeps a second "
                          "layout and where it leaves one");
  }

  // The cut's stamp on a fresh request finds the layout in the planner's cache, and a prompt stamped with it returns
  // to it.
  for (const PreparedLayout& l : got) {
    if (l.round.pass_room_mib == 0) continue;
    const std::string cls = std::string(" ") + name_of(l.round.cls);
    PlanRequest again = request(budget);
    l.round.stamp(&again);
    const uint64_t misses = planner.decode_layout_cache_misses();
    check(planner.solve_decode_layout(again, again.work.post_ctx()).layout_hash == l.plan.layout_hash &&
              planner.decode_layout_cache_misses() == misses,
          "pass room" + at + cls + ": the cut's stamp names the cut, solved once");
    const auto prompt = [&](DecodeLayoutRound round) {
      PlanRequest r = request(budget);
      round.stamp(&r);
      r.work.rows = 2048;
      r.work.pos_begin = 0;
      r.work.is_decode_round = false;
      return planner.plan(r);
    };
    DecodeLayoutRound whole = l.round;
    whole.pass_room_mib = 0;
    const UnifiedPlan to_whole = prompt(whole), to_cut = prompt(l.round);
    check(to_whole.ok && to_cut.ok && planner.decode_layout_cache_misses() == misses,
          "pass room" + at + cls + ": prompts planned with either home, no layout solved again");
    std::printf("  pass room%s%s: a 2,048-row prompt to the whole layout: exec %.4f ms, move back %.4f ms; to the cut: "
                "exec %.4f ms, move back %.4f ms\n",
                at.c_str(), cls.c_str(), to_whole.exec_ms, to_whole.move_to_decode_ms, to_cut.exec_ms,
                to_cut.move_to_decode_ms);
    check(to_cut.move_to_decode_ms < to_whole.move_to_decode_ms,
          "pass room" + at + cls + ": the move back to the cut is shorter");
    // Read bytes the whole layout held past the pass's room and the cut gave up: had the cut spared the pass their
    // reads, it would run a link's time less a device's faster for each.  It gains less than half of that.
    const PassRoomQuote& of_whole = l.passed_over;
    const uint64_t past_room = of_whole.read_bytes - std::min(of_whole.read_bytes, of_whole.weight_room_bytes);
    const uint64_t read_less = of_whole.read_bytes - std::min(of_whole.read_bytes, l.pass.read_bytes);
    const uint64_t given_up = std::min(read_less, past_room);
    const double spared_ms =
        (1.0 / rig.hw.pcie_h2d_bytes_per_ms - 1.0 / rig.hw.gpu_hbm_bytes_per_ms) * double(given_up);
    std::printf("  pass room%s%s: %.1f MiB of the pass's reads past its room given up: %.4f ms had it spared them\n",
                at.c_str(), cls.c_str(), double(given_up) / double(kMiB), spared_ms);
    check(to_cut.exec_ms >= to_whole.exec_ms - 0.5 * spared_ms,
          "pass room" + at + cls + ": the cut does not spare the pass the reads of what it gives up");
  }
}

// The objective: a request's own weight, else its own kind's, else the load's weight, else the load's kind's, and
// where neither names a kind each request as it is read (a stream as chat, a whole reply as agent).
void test_reply_objective() {
  using Kind = WorkloadKind;
  const auto choice = [](std::optional<Kind> kind, std::optional<double> weight = std::nullopt) {
    WorkloadChoice c;
    c.kind = kind;
    c.first_output_weight = weight;
    return c;
  };
  const auto weighs = [](const WorkloadChoice& load, const WorkloadChoice& request, bool streams, double weight,
                         bool queue_counts) {
    return reply_objective(load, request, streams, /*shows_output=*/true) == ReplyObjective{weight, queue_counts};
  };
  const WorkloadChoice none;
  check(kChatFirstOutputWeight == 10.0, "the objective: chat's first output weighs 10");
  check(weighs(none, none, true, 10.0, true) && weighs(none, none, false, 0.0, true),
        "the objective: no choice, a stream read as chat and a whole reply as agent");
  check(weighs(choice(Kind::automatic), none, true, 10.0, true) &&
            weighs(choice(Kind::automatic), none, false, 0.0, true),
        "the objective: a load that says auto is one that says nothing");
  for (const bool streams : {true, false}) {
    const std::string how = streams ? " (streamed)" : " (whole)";
    check(weighs(choice(Kind::chat), none, streams, 10.0, true), "the objective: a chat load, 10" + how);
    check(weighs(choice(Kind::agent), none, streams, 0.0, true), "the objective: an agent load, 0" + how);
    check(weighs(choice(Kind::batch), none, streams, 0.0, false),
          "the objective: a batch load, 0 and the queue's wait not counted" + how);
    // the load's weight over the load's kind, which still says whether the queue counts
    check(weighs(choice(std::nullopt, 3.0), none, streams, 3.0, true) &&
              weighs(choice(Kind::chat, 3.0), none, streams, 3.0, true) &&
              weighs(choice(Kind::agent, 3.0), none, streams, 3.0, true) &&
              weighs(choice(Kind::batch, 3.0), none, streams, 3.0, false),
          "the objective: the load's weight in place of its kind's" + how);
    // a request's kind over all the load says
    check(weighs(choice(Kind::chat, 3.0), choice(Kind::agent), streams, 0.0, true) &&
              weighs(choice(Kind::agent, 3.0), choice(Kind::chat), streams, 10.0, true) &&
              weighs(choice(Kind::chat), choice(Kind::batch), streams, 0.0, false) &&
              weighs(choice(Kind::batch, 3.0), choice(Kind::chat), streams, 10.0, true),
          "the objective: a request's kind over the load's weight and kind" + how);
    check(weighs(choice(Kind::batch, 3.0), choice(Kind::automatic), streams, streams ? 10.0 : 0.0, true),
          "the objective: a request that says auto is read by its stream, whatever the load says" + how);
    // a request's weight over its own kind and the load's
    check(weighs(choice(Kind::chat, 3.0), choice(std::nullopt, 2.5), streams, 2.5, true) &&
              weighs(choice(Kind::batch, 3.0), choice(std::nullopt, 2.5), streams, 2.5, false) &&
              weighs(none, choice(Kind::chat, 0.5), streams, 0.5, true) &&
              weighs(choice(Kind::chat), choice(Kind::batch, 4.0), streams, 4.0, false) &&
              weighs(choice(Kind::batch), choice(Kind::agent, 0.0), streams, 0.0, true),
          "the objective: a request's weight over its kind's and the load's" + how);
    // a weight of 0 that is given holds as any other does: it is not one left out
    check(weighs(choice(Kind::chat), choice(std::nullopt, 0.0), streams, 0.0, true),
          "the objective: a request's weight of 0 over a chat load's 10" + how);
    check(weighs(none, choice(Kind::chat, 0.0), streams, 0.0, true),
          "the objective: a request's weight of 0 over its own chat's 10" + how);
    check(weighs(choice(Kind::chat, 0.0), none, streams, 0.0, true),
          "the objective: a load's weight of 0 over its own chat's 10" + how);
    check(weighs(choice(std::nullopt, 0.0), none, streams, 0.0, true),
          "the objective: a load's weight of 0 alone, not auto's weight" + how);
  }
  // The kind in force: the request's, else the load's, else auto.  Only where it is batch is the queue's wait left out.
  const std::optional<Kind> kinds[] = {std::nullopt, Kind::automatic, Kind::chat, Kind::agent, Kind::batch};
  const std::optional<double> weights[] = {std::nullopt, 0.0, 7.0};
  bool kind_ok = true, queue_ok = true, unshown_ok = true;
  for (const auto& load_kind : kinds)
    for (const auto& request_kind : kinds)
      for (const auto& load_weight : weights)
        for (const auto& request_weight : weights)
          for (const bool streams : {true, false}) {
            const Kind in_force = request_kind ? *request_kind : load_kind.value_or(Kind::automatic);
            const WorkloadChoice load = choice(load_kind, load_weight), request = choice(request_kind, request_weight);
            kind_ok = kind_ok && workload_in_force(load, request) == in_force;
            const bool counts = in_force != Kind::batch;
            queue_ok = queue_ok && reply_objective(load, request, streams, true).queue_counts == counts;
            unshown_ok = unshown_ok && reply_objective(load, request, streams, false) == ReplyObjective{0.0, counts};
          }
  check(kind_ok, "the objective: the kind in force the request's, else the load's, else auto, whatever the weights");
  check(queue_ok, "the objective: the queue's wait counted unless the kind in force is batch, whatever the weights");
  check(unshown_ok, "the objective: a request that shows no output weighs 0 whatever is given, and queues alike");
  // A load as the bench record and the telemetry report it: a request of no choice of its own, its reply streamed.
  check(reported_objective(none) == ReportedObjective{Kind::automatic, 10.0} &&
            reported_objective(choice(Kind::agent)) == ReportedObjective{Kind::agent, 0.0} &&
            reported_objective(choice(Kind::batch, 3.0)) == ReportedObjective{Kind::batch, 3.0} &&
            reported_objective(choice(std::nullopt, 0.0)) == ReportedObjective{Kind::automatic, 0.0},
        "the objective: a load reported as its kind in force and what a streamed reply's first output weighs");

  const std::pair<Kind, const char*> names[] = {
      {Kind::automatic, "auto"}, {Kind::chat, "chat"}, {Kind::agent, "agent"}, {Kind::batch, "batch"}};
  for (const auto& [kind, name] : names) {
    Kind parsed = kind == Kind::chat ? Kind::agent : Kind::chat;
    check(std::string(workload_kind_name(kind)) == name && parse_workload_kind(name, &parsed) && parsed == kind,
          std::string("the objective: the kind named ") + name + ", and read back");
  }
  for (const char* bad : {"", "Chat", "automatic", "chat ", " chat", "fast", "batch,chat"}) {
    Kind parsed = Kind::agent;
    check(!parse_workload_kind(bad, &parsed) && parsed == Kind::agent,
          std::string("the objective: no kind named '") + bad + "', the kind left as it was");
  }

  // What a reply costs: its whole time, and the time until its first output once more for each unit of the weight.
  check(ReplyObjective{0.0, true}.cost_ms(100.0, 400.0) == 500.0, "the objective: weight 0, a reply's whole time");
  check(ReplyObjective{10.0, true}.cost_ms(100.0, 400.0) == 1500.0,
        "the objective: weight 10, the time to the first output eleven times");
  check(ReplyObjective{2.5, false}.cost_ms(40.0, 0.0) == 140.0 && ReplyObjective{2.5, true}.cost_ms(0.0, 60.0) == 60.0,
        "the objective: the weight on the time before the first output alone");
  check(valid_first_output_weight(0.0) && valid_first_output_weight(-0.0) && valid_first_output_weight(10.0) &&
            valid_first_output_weight(kMaxFirstOutputWeight),
        "the objective: a weight from 0 to the most it may be");
  check(!valid_first_output_weight(-1e-9) && !valid_first_output_weight(kMaxFirstOutputWeight * 1.000001) &&
            !valid_first_output_weight(std::numeric_limits<double>::infinity()) &&
            !valid_first_output_weight(std::numeric_limits<double>::quiet_NaN()),
        "the objective: no weight below 0, past the most, or no number");
}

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
  test_active_state_bytes_match_reference();
  test_walk_digest();
  test_expert_cache_layout();
  test_cache_split_policy();
  test_expert_cache_pinned_budget();
  test_expert_cache_one_pinned_bank();
  test_expert_cache_beside_the_dense_ring();
  test_dflash2_host_codebooks_placement();
  test_holds_all_of();
  test_layout_move_lays_out_cpu_mlps();
  test_drafter_weights_by_draft_share();
  test_drafter_experts_in_the_fallback();
  test_sequential_drafter_steps_priced_a_draft();
  test_drafter_picks_priced_through_the_target_head();
  test_what_a_layout_holds();
  test_settled_decode_layout();
  test_heat_gap_skips_expert_cache_layers();
  test_settled_decode_layout_guards();
  test_native_kv_place_beside_expert_cache();
  test_decode_layout_for_session();
  test_shared_pool_repack_beats_stay_home();
  test_stay_home_streams_cold_experts_for_multi_row();
  test_stay_home_prices_the_backends_cold_reads();
  test_stay_home_bills_the_measured_touch();
  test_stay_home_places_the_arena_in_the_bound_pool();
  test_bound_pass_width_quotes();
  test_bound_pass_room_keeps_full_context_sessions();
  test_reply_objective();
  test_layout_round_prices();
  test_workload_prior();
  test_prepared_rates();
  test_prepared_decode_layouts();
  test_load_layouts();
  test_sessions_weighing_with_drafter();
  test_measured_workload_solves();
  test_settled_round_taken();
  test_preparation_keeps_the_bound_layout();
  test_bound_layout_that_took_the_room();
  test_quoted_pass_within_the_context();
  test_decode_home_budgets();
  test_bound_layout_fits_beside_the_room();
  test_round_launches();
  test_pass_charge();
  test_pass_room_shed();
  test_quote_pass_room();
  test_pass_low_zone();
  test_resident_values();
  test_serves_alone();
  test_pass_room_layouts();
  test_moe_scale(dump, have_expect ? &expect : nullptr);
  test_pass_manifests_on_threads();
  test_long_prompt_layer_major();
  test_layer_major_winner_against_pass_major();
  if (dump) std::fclose(dump);
  return flyx::test::finish("unified_planner_test");
}
