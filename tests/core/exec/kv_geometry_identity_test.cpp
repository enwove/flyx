// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The bound session's K/V geometry (SessionBinding::kv_geometry) through every runtime plan, projection and cache
// (pure CPU, no CUDA): every manifest a step builds carries the session's own geometry, whatever the model tree (a tree
// or none), the phase, the pass (a narrowed first pass included) or the request path (planner, allocator, rebalance);
// UnifiedPlanner's decode layout and wide caches and PlanAllocator's compiled entries, seeds and bound state key by it, so
// sessions with the same session_id 0 and other geometries (the paged slots' owner, FLYX_PAGED_KV_OFF, another kv_cap
// under one layout hash) never share a plan, a compiled walk or the fast path; an equal geometry under a new pointer
// (a rebind) keeps every cache warm with one resolution and no publish; steady rounds resolve, build, query and
// publish nothing; a model's refusal of a manifest is a refused bind, never "nothing to bind"; and a frozen OFF
// geometry is never tried for the paged kv_draft candidate, whatever the force/auto switch asks (counted at the
// builder callback).  The hosted caches' fetch quote the geometry carries is a price, not identity: one canonical
// geometry and one bound state for every quote of a layout, while the planner's plans are keyed by the quote they were
// priced under.
#include <climits>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/exec/execution_loop.h"
#include "core/exec/plan_allocator.h"
#include "core/exec/seq_geometry.h"
#include "core/exec/unified_session_capacity.h"
#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/kv_geometry_key.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"

namespace {

using namespace flyx;
using namespace flyx::interfaces;
using namespace flyx::plan;
using namespace flyx::exec;

int g_checks = 0;
int g_fails = 0;

void check_impl(bool ok, const char* expr, int line) {
  ++g_checks;
  if (!ok) {
    ++g_fails;
    std::fprintf(stderr, "FAIL kv_geometry_identity_test.cpp:%d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl(!!(expr), #expr, __LINE__)

constexpr uint64_t kMiB = 1ull << 20;
constexpr int kVisits = 2;
constexpr int kExperts = 4;
constexpr int64_t kCtx = 4096;
constexpr int kPrompt = 512;
constexpr uint64_t kKvRowBytes = 2048;  // a paged cache's bytes per position

using Geometry = std::shared_ptr<const SessionKvGeometry>;

Geometry make_geometry(int64_t kv_cap, KvHome home) {
  auto g = std::make_shared<SessionKvGeometry>();
  g->kv_cap = kv_cap;
  g->rows_cap = INT32_MAX;
  g->wide_rows = FLYX_MAX_ROWS;
  g->cache_home.assign(kVisits, home);
  return g;
}

// Every manifest the model built: the geometry pointer its request carried (never content: the session's own object).
struct BuildLog {
  std::vector<const SessionKvGeometry*> seen;
  int refused = 0;
  size_t count() const { return seen.size(); }
  bool all_since(size_t from, const SessionKvGeometry* g) const {
    for (size_t i = from; i < seen.size(); ++i)
      if (seen[i] != g) return false;
    return true;
  }
};

// One embed, two layers (dense + 4 experts each) visited once, a head; each visit's K/V is a paged object sized from
// the session's kv_cap where its cache's home is paged, and no object where it is the session's own arena (OFF).  A
// request without a geometry is refused (as Qwen4's tree does), so a dropped geometry can never size anything.
ResourceManifest geo_manifest(const ManifestRequest& req, BuildLog* log) {
  ResourceManifest m;
  if (log) log->seen.push_back(req.kv_geometry.get());
  if (!req.kv_geometry) m.refusal = "no session K/V geometry (ManifestRequest::kv_geometry is null)";
  if (m.refusal.empty()) m.refusal = kv_geometry_refusal(req, kVisits);
  if (!m.refusal.empty()) {
    if (log) ++log->refused;
    return m;
  }
  const SessionKvGeometry& g = *req.kv_geometry;
  m.visits = kVisits;
  const int rows = std::max(req.rows, 1);
  auto add = [&](const char* name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact;
    if (kind == ObjectKind::expert_group) {
      o.expert_first = uint32_t(part);
      o.expert_count = 1;
    }
    if (default_object_scope(kind) == ObjectScope::session) o.session_id = req.session_id;
    return m.add_object(std::move(o));
  };
  const int embed = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 8 * kMiB);
  const int head = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 8 * kMiB);
  const int row = add("rows", ObjectKind::row_result, {OwnerKind::region, 0}, uint64_t(rows) * 8192ull);
  const uint64_t rb = m.objects[size_t(row)].bytes;
  int dense[kVisits], kv[kVisits], exp[kVisits][kExperts];
  for (int v = 0; v < kVisits; ++v) {
    dense[v] = add("dense", ObjectKind::dense_weights, {OwnerKind::layer, v}, 16 * kMiB);
    for (int e = 0; e < kExperts; ++e) exp[v][e] = add("exp", ObjectKind::expert_group, {OwnerKind::layer, v}, 16 * kMiB, e);
    kv[v] = g.cache_home[size_t(v)] == KvHome::paged
                ? add("kv", ObjectKind::kv_exact, {OwnerKind::visit, v}, uint64_t(g.kv_cap) * kKvRowBytes)
                : -1;
  }
  ResourceStep s0;
  s0.kind = StepKind::embed;
  s0.rows = rows;
  s0.uses.push_back(StepUse{embed, 0, 8 * kMiB, Access::read});
  s0.uses.push_back(StepUse{row, 0, rb, Access::write, rb});
  m.steps.push_back(std::move(s0));
  for (int v = 0; v < kVisits; ++v) {
    ResourceStep s;
    s.kind = StepKind::layer;
    s.visit = v;
    s.physical_layer = v;
    s.rows = rows;
    s.uses.push_back(StepUse{row, 0, rb, Access::read_write, rb});
    s.uses.push_back(StepUse{dense[v], 0, 16 * kMiB, Access::read});
    if (kv[v] >= 0) {
      s.uses.push_back(StepUse{kv[v], 0, m.objects[size_t(kv[v])].bytes,
                               req.pos_begin > 0 ? Access::read_write : Access::write, uint64_t(rows) * kKvRowBytes});
    }
    for (int e = 0; e < kExperts; ++e) s.uses.push_back(StepUse{exp[v][e], 0, 16 * kMiB, Access::read});
    m.steps.push_back(std::move(s));
  }
  ResourceStep sh;
  sh.kind = StepKind::head;
  sh.rows = 1;
  sh.uses.push_back(StepUse{row, 0, rb, Access::read});
  sh.uses.push_back(StepUse{head, 0, 8 * kMiB, Access::read});
  m.steps.push_back(std::move(sh));
  return m;
}

// A builder willing to serve the paged indexed candidate in full: every visit carries a kv_exact and a kv_draft
// object whatever the request's geometry or homes, and an indexed request reads the draft. It deliberately does
// not apply the OFF suppression/refusal a real builder does, so a planner that asks for an indexed candidate under
// a frozen OFF geometry gets a usable manifest -- the call counters in test_paged_kv_off_never_tries_indexed are
// what prove it never asks.
ResourceManifest indexer_manifest(const ManifestRequest& req) {
  ResourceManifest m;
  m.visits = kVisits;
  const int rows = std::max(req.rows, 1);
  auto add = [&](const char* name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact || kind == ObjectKind::kv_draft;
    if (kind == ObjectKind::expert_group) {
      o.expert_first = uint32_t(part);
      o.expert_count = 1;
    }
    if (default_object_scope(kind) == ObjectScope::session) o.session_id = req.session_id;
    return m.add_object(std::move(o));
  };
  const int embed = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 8 * kMiB);
  const int head = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 8 * kMiB);
  const int row = add("rows", ObjectKind::row_result, {OwnerKind::region, 0}, uint64_t(rows) * 8192ull);
  const uint64_t rb = m.objects[size_t(row)].bytes;
  const uint64_t kv_bytes = uint64_t(std::max<int64_t>(req.context, 1)) * kKvRowBytes;
  const uint64_t draft_row = kKvRowBytes / 4;  // a packed draft's bytes per position (a quarter of exact)
  const uint64_t draft_bytes = kv_bytes / 4;
  int dense[kVisits], kv[kVisits], draft[kVisits], exp[kVisits][kExperts];
  for (int v = 0; v < kVisits; ++v) {
    dense[v] = add("dense", ObjectKind::dense_weights, {OwnerKind::layer, v}, 16 * kMiB);
    for (int e = 0; e < kExperts; ++e) exp[v][e] = add("exp", ObjectKind::expert_group, {OwnerKind::layer, v}, 16 * kMiB, e);
    kv[v] = add("kv", ObjectKind::kv_exact, {OwnerKind::visit, v}, kv_bytes);
    draft[v] = add("kv_draft", ObjectKind::kv_draft, {OwnerKind::visit, v}, draft_bytes);
  }
  ResourceStep s0;
  s0.kind = StepKind::embed;
  s0.rows = rows;
  s0.uses.push_back(StepUse{embed, 0, 8 * kMiB, Access::read});
  s0.uses.push_back(StepUse{row, 0, rb, Access::write, rb});
  m.steps.push_back(std::move(s0));
  for (int v = 0; v < kVisits; ++v) {
    ResourceStep s;
    s.kind = StepKind::layer;
    s.visit = v;
    s.physical_layer = v;
    s.rows = rows;
    s.uses.push_back(StepUse{row, 0, rb, Access::read_write, rb});
    s.uses.push_back(StepUse{dense[v], 0, 16 * kMiB, Access::read});
    const uint64_t active_kv = std::min(
        kv_bytes, std::max<uint64_t>(uint64_t(std::max<int64_t>(req.pos_begin + rows, rows)) * kKvRowBytes,
                                     uint64_t(rows) * kKvRowBytes));
    const uint64_t sparse_kv = req.kv_indexed ? std::max<uint64_t>(4096, active_kv / 16) : 0;
    s.uses.push_back(StepUse{kv[v], 0, active_kv, req.pos_begin > 0 ? Access::read_write : Access::write,
                             uint64_t(rows) * kKvRowBytes, sparse_kv});
    if (req.kv_indexed) {
      const uint64_t active_draft =
          std::min(draft_bytes, uint64_t(std::max<int64_t>(req.pos_begin + rows, rows)) * draft_row);
      s.uses.push_back(StepUse{draft[v], 0, active_draft, Access::read_write, uint64_t(rows) * draft_row});
    }
    for (int e = 0; e < kExperts; ++e) s.uses.push_back(StepUse{exp[v][e], 0, 16 * kMiB, Access::read});
    m.steps.push_back(std::move(s));
  }
  ResourceStep sh;
  sh.kind = StepKind::head;
  sh.rows = 1;
  sh.uses.push_back(StepUse{row, 0, rb, Access::read});
  sh.uses.push_back(StepUse{head, 0, 8 * kMiB, Access::read});
  m.steps.push_back(std::move(sh));
  return m;
}

class GeoModel final : public Model {
 public:
  explicit GeoModel(bool with_tree = true) : with_tree_(with_tree) {
    tree_.name = "geo";
    tree_.kind = ModuleKind::model;
  }
  const flyx_model_desc& desc() const override { return desc_; }
  int drafters() const override { return 0; }
  const char* drafter_name(int) const override { return "none"; }
  const char* drafter() const override { return "none"; }
  std::vector<int> draft_widths(int) const override { return {}; }
  int block_drafts(int) const override { return 0; }
  int trained_ctx() const override { return int(kCtx); }
  bool kv_fp8_by_default() const override { return true; }
  std::vector<flyx_node> prefill_program() const override { return {}; }
  std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
  const ModuleNode* model_tree() const override { return with_tree_ ? &tree_ : nullptr; }
  ResourceManifest resource_manifest(const ManifestRequest& req) const override { return geo_manifest(req, &log); }
  mutable BuildLog log;

 private:
  bool with_tree_ = true;
  flyx_model_desc desc_{};
  ModuleNode tree_;
};

HardwareSpeeds test_speeds() {
  HardwareSpeeds sp;
  sp.pcie_h2d_bytes_per_ms = 24.0 * 1e6;
  sp.pcie_d2h_bytes_per_ms = 22.0 * 1e6;
  sp.stage_bytes_per_ms = 14.0 * 1e6;
  sp.decode_copy_bytes_per_ms = 20.0 * 1e6;
  sp.host_read_bytes_per_ms = 18.0 * 1e6;
  sp.gpu_hbm_bytes_per_ms = 600.0 * 1e6;
  sp.gpu_compute_flops_per_ms = 200.0 * 1e9;
  sp.gpu_attn_flops_per_ms = 160.0 * 1e9;
  sp.gemm_anchors = {{1, 8.0e9}, {64, 80.0e9}, {512, 160.0e9}, {4096, 200.0e9}};
  return sp;
}

// The backend: what each set_resource_plan bound (its phase and the paged K/V objects it names).
struct MockBackend {
  int calls = 0;
  uint32_t last_phase = 99;
  int kv_objects = 0;      // kv_exact objects of the last plan
  uint64_t kv_bytes = 0;   // their bytes
};

int mock_pass(flyx_bmodel* bm, const flyx_res_pass_plan* plan, uint32_t phase) {
  auto* mock = reinterpret_cast<MockBackend*>(bm);
  ++mock->calls;
  mock->last_phase = phase;
  mock->kv_objects = 0;
  mock->kv_bytes = 0;
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    if (plan->objects[i].kind == int32_t(ObjectKind::kv_exact)) {
      ++mock->kv_objects;
      mock->kv_bytes += plan->objects[i].bytes;
    }
  }
  return 0;
}
int mock_reserve(flyx_bmodel*, const flyx_res_layout*) { return 0; }
int mock_place(flyx_bmodel*, const flyx_res_layout*) { return 0; }
int mock_enter_prefill(flyx_bmodel* bm, const flyx_res_pass_plan* plan) { return mock_pass(bm, plan, 0u); }
int mock_enter_decode(flyx_bmodel* bm, const flyx_res_pass_plan* plan) { return mock_pass(bm, plan, 1u); }
int mock_clear(flyx_bmodel*) { return 0; }

// The engine-owned parts every session's loop shares: one planner, one allocator, one backend (as Engine has).
struct Harness {
  GeoModel model;
  HardwareSpeeds speeds = test_speeds();
  UnifiedPlanner planner;
  PlanAllocator alloc;
  MockBackend mock;
  flyx_backend_api api{};
  int budget_queries = 0;
  int snapshots = 0;
  explicit Harness(bool with_tree = true) : model(with_tree) {
    api.abi_version = FLYX_BACKEND_ABI_VERSION;
    api.struct_size = sizeof(flyx_backend_api);
    api.reserve_resources = mock_reserve;
    api.place_weights = mock_place;
    api.enter_prefill = mock_enter_prefill;
    api.enter_decode = mock_enter_decode;
    api.clear_resources = mock_clear;
  }
  LoopContext ctx() {
    LoopContext c;
    c.api = &api;
    c.bmodel = reinterpret_cast<flyx_bmodel*>(&mock);
    c.model = &model;
    c.planner = &planner;
    c.allocator = &alloc;
    c.speeds = &speeds;
    c.model_name = "geo";
    c.snapshot_state = [this](const WorkBatch&) {
      ++snapshots;
      RuntimeStateSnapshot st;
      st.budgets.device_bytes = 4096 * kMiB;
      st.budgets.pinned_bytes = 4096 * kMiB;
      st.budgets.ram_bytes = 8192 * kMiB;
      st.max_prefill_rows = 4096;
      st.min_shape_rows = 256;
      return st;
    };
    c.budget_for_shape = [this](const HandPlanShape&) -> std::optional<PrefillBudgets> {
      ++budget_queries;
      PrefillBudgets b;
      b.device_bytes = 4096 * kMiB;
      b.pinned_bytes = 4096 * kMiB;
      b.ram_bytes = 8192 * kMiB;
      return b;
    };
    return c;
  }
};

SessionBinding binding(const Geometry& g, uint64_t session_id = 0) {
  SessionBinding sb;
  sb.session_id = session_id;
  sb.context_cap = kCtx;
  sb.kv_geometry = g;
  return sb;
}

WorkBatch prompt(int rows, int64_t pos, uint64_t session_id = 0) {
  WorkBatch w;
  w.rows = rows;
  w.pos_begin = pos;
  w.max_ctx = kCtx;
  w.session_id = session_id;
  w.is_decode_round = false;
  return w;
}

WorkBatch round_at(int64_t pos, uint64_t session_id = 0) {
  WorkBatch w = prompt(1, pos, session_id);
  w.is_decode_round = true;
  return w;
}

const int64_t kOwnerCap = kCtx + 2 * FLYX_MAX_ROWS;  // the least kv_cap a request of kCtx asks

// The interner: one resolution per new pointer, equal content one canonical key, null alone, keys hold their geometry.
void test_interner_identity() {
  KvGeometryInterner in;
  const Geometry a = make_geometry(kOwnerCap, KvHome::paged);
  const Geometry a_copy = std::make_shared<SessionKvGeometry>(*a);
  const Geometry off = make_geometry(kOwnerCap, KvHome::arena);
  const Geometry wider = make_geometry(kOwnerCap + 64, KvHome::paged);

  CHECK(in.key_of(nullptr).geometry == nullptr && in.key_of(nullptr).hash == 0 && in.resolutions() == 0);
  const KvGeometryKey ka = in.key_of(a);
  CHECK(ka.geometry == a && ka.hash != 0 && in.resolutions() == 1);
  for (int i = 0; i < 100; ++i) CHECK(in.key_of(a) == ka);  // a known pointer: no resolution, ever
  CHECK(in.resolutions() == 1);
  const KvGeometryKey kc = in.key_of(a_copy);  // equal content, a new pointer: resolved once, to a's key
  CHECK(kc == ka && kc.geometry == a && in.resolutions() == 2);
  CHECK(in.key_of(a_copy) == ka && in.resolutions() == 2);
  const KvGeometryKey ko = in.key_of(off);
  const KvGeometryKey kw = in.key_of(wider);
  CHECK(!(ko == ka) && !(kw == ka) && !(ko == kw) && in.resolutions() == 4);
  CHECK(!(in.key_of(nullptr) == ka));
  CHECK(same_kv_geometry_content(a.get(), a_copy.get()) && !same_kv_geometry_content(a.get(), off.get()));
  // The frozen OFF fact is identity too: the paged homes under an OFF mode are another geometry (and refuse in the
  // builder), never the owner's key.
  const Geometry a_off = [&] {
    auto g = std::make_shared<SessionKvGeometry>(*a);
    g->paged_kv_mode = PagedKvMode::off;
    return g;
  }();
  const Geometry a_off_copy = std::make_shared<SessionKvGeometry>(*a_off);
  CHECK(a_off->paged_kv_off() && !a->paged_kv_off());
  CHECK(!same_kv_geometry_content(a.get(), a_off.get()) && same_kv_geometry_content(a_off.get(), a_off_copy.get()));
  CHECK(kv_geometry_content_hash(a.get()) != kv_geometry_content_hash(a_off.get()));
  CHECK(!(in.key_of(a_off) == ka) && in.key_of(a_off_copy) == in.key_of(a_off));
  CHECK(!same_kv_geometry_content(a.get(), nullptr) && same_kv_geometry_content(nullptr, nullptr));

  // A key keeps its geometry alive past every other holder: its address cannot be another geometry's while it lives.
  std::weak_ptr<const SessionKvGeometry> watch;
  KvGeometryKey kept;
  {
    Geometry tmp = make_geometry(kOwnerCap + 128, KvHome::tiered);
    watch = tmp;
    kept = in.key_of(tmp);
  }
  in.clear();
  CHECK(!watch.expired() && kept.geometry.get() == watch.lock().get());
  kept = KvGeometryKey{};
  CHECK(watch.expired());

  // Bounded: past 32 pointers the oldest is forgotten and resolves again; its old key stays valid (held).
  KvGeometryInterner small;
  std::vector<Geometry> many;
  for (int i = 0; i < 40; ++i) many.push_back(make_geometry(kOwnerCap + i, KvHome::paged));
  const KvGeometryKey first = small.key_of(many[0]);
  for (const Geometry& g : many) (void)small.key_of(g);
  CHECK(small.resolutions() == 40);
  CHECK(small.key_of(many[0]) == first && small.resolutions() == 41);
}

// One session's steps on the OFF geometry: every manifest built carries its own pointer, the bound plans name no paged
// K/V, and steady rounds resolve, build, query and publish nothing (>= 9 steady fast-path hits and skips).
void test_steady_rounds_carry_session_geometry(bool with_tree) {
  Harness h(with_tree);
  const Geometry off = make_geometry(kOwnerCap, KvHome::arena);
  UnifiedExecutionLoop loop;
  loop.bind(h.ctx(), binding(off));
  CHECK(loop.bound_model().session.kv_geometry == off);

  const PreparedStep pf = loop.prepare_step(prompt(kPrompt, 0));
  if (!pf.ok) std::fprintf(stderr, "prefill (tree %d): %s\n", int(with_tree), pf.error.c_str());
  CHECK(pf.ok && h.mock.calls == 1 && h.mock.last_phase == 0 && h.mock.kv_objects == 0);
  CHECK(pf.plan.manifest_req.kv_geometry == off);
  const PreparedStep r1 = loop.prepare_step(round_at(kPrompt));
  CHECK(r1.ok && h.mock.calls == 2 && h.mock.last_phase == 1 && h.mock.kv_objects == 0);
  const size_t builds = h.model.log.count();
  const uint64_t pres = h.planner.kv_geometry_resolutions(), ares = h.alloc.kv_geometry_resolutions();
  const int queries = h.budget_queries;
  const uint64_t hits0 = loop.steady_fast_path_hits(), skips0 = h.alloc.fast_path_skips();
  for (int i = 1; i < 10; ++i) {
    const PreparedStep r = loop.prepare_step(round_at(kPrompt + i));
    CHECK(r.ok && r.plan.cache_hit && r.allocated.already_active);
  }
  CHECK(loop.steady_fast_path_hits() - hits0 >= 9 && h.alloc.fast_path_skips() - skips0 >= 9);
  CHECK(h.mock.calls == 2);                                   // no publish
  CHECK(h.model.log.count() == builds);                       // no manifest built (no per-round probe)
  CHECK(h.budget_queries == queries);                         // no budget query
  CHECK(h.planner.kv_geometry_resolutions() == pres && pres == 1);  // one resolution, at the first step
  CHECK(h.alloc.kv_geometry_resolutions() == ares && ares == 1);
  CHECK(h.model.log.refused == 0 && h.model.log.all_since(0, off.get()));
  CHECK(loop.bound_model().session.kv_geometry == off);       // the binding's own pointer, never replaced
}

// A binding without a model tree (BoundModelTree::valid() false, a stub's) still carries its geometry in the planner's
// and the allocator's own requests: raw builders here, no loop to fill anything in.
void test_treeless_requests_carry_geometry() {
  Harness h(/*with_tree=*/false);
  const Geometry off = make_geometry(kOwnerCap, KvHome::arena);
  const BoundModelTree bound = h.model.bind_session(binding(off));
  CHECK(!bound.valid() && bound.session.kv_geometry == off);
  const LoopContext c = h.ctx();
  PlanRequest preq;
  preq.bound_model = &bound;
  preq.work = prompt(kPrompt, 0);
  preq.state = snapshot_runtime_state(c, preq.work);
  preq.speeds = &h.speeds;
  preq.budget_for_shape = c.budget_for_shape;
  preq.build_manifest = [&](const ManifestRequest& mr) { return h.model.resource_manifest(mr); };
  const UnifiedPlan p = h.planner.plan(preq);
  if (!p.ok) std::fprintf(stderr, "treeless plan: %s\n", p.error.c_str());
  CHECK(p.ok && p.manifest_req.kv_geometry == off);
  AllocateRequest r;
  r.api = &h.api;
  r.bmodel = reinterpret_cast<flyx_bmodel*>(&h.mock);
  r.bound_model = &bound;
  r.plan = &p;
  r.work = preq.work;
  r.build_manifest = preq.build_manifest;
  const PreparedExecution e = h.alloc.prepare(r);
  CHECK(e.ok && h.mock.calls == 1 && h.mock.kv_objects == 0);
  CHECK(h.model.log.count() > 0 && h.model.log.refused == 0 && h.model.log.all_since(0, off.get()));
}

// The mid-decode rebalance evaluation builds its manifests on the session's geometry too (its own decode request).
void test_rebalance_carries_session_geometry() {
  Harness h;
  const Geometry owner = make_geometry(kOwnerCap, KvHome::paged);
  UnifiedExecutionLoop loop;
  loop.bind(h.ctx(), binding(owner));
  CHECK(loop.prepare_step(prompt(kPrompt, 0)).ok && loop.prepare_step(round_at(kPrompt)).ok);
  const size_t from = h.model.log.count();
  ExpertHeatTable heat;
  (void)loop.evaluate_mid_decode_rebalance(round_at(kPrompt + 1), heat, 1.0, 64.0);
  CHECK(h.model.log.count() > from && h.model.log.all_since(from, owner.get()) && h.model.log.refused == 0);
}

// Same session_id 0, other geometries, one planner and one allocator: the owner's paged K/V, an OFF session and a
// wider kv_cap under the very same layout hash never share a decode layout, a wide plan, a compiled walk or the fast path.
void test_same_session_id_other_geometries_isolated() {
  Harness h;
  const Geometry owner = make_geometry(kOwnerCap, KvHome::paged);
  const Geometry off = make_geometry(kOwnerCap, KvHome::arena);
  const Geometry wider = make_geometry(kOwnerCap + 1024, KvHome::paged);
  UnifiedExecutionLoop la, lb, lw;
  la.bind(h.ctx(), binding(owner));
  lb.bind(h.ctx(), binding(off));
  lw.bind(h.ctx(), binding(wider));
  const uint64_t owner_kv = 2 * uint64_t(kOwnerCap) * kKvRowBytes;
  const uint64_t wider_kv = 2 * uint64_t(kOwnerCap + 1024) * kKvRowBytes;

  // The owner's prompt: solved on nothing bound, then on its own bound layout (stored), then a wide-cache hit.
  CHECK(la.prepare_step(prompt(kPrompt, 0)).ok && h.mock.kv_objects == 2 && h.mock.kv_bytes == owner_kv);
  CHECK(la.prepare_step(prompt(kPrompt, 0)).ok);
  const PreparedStep a_hit = la.prepare_step(prompt(kPrompt, 0));
  CHECK(a_hit.ok && a_hit.plan.cache_hit && a_hit.allocated.already_active && h.mock.calls == 1);
  // The OFF session's prompt at the very same place, on the owner's bound layout: re-solved (the owner's wide plan is
  // not its), never the owner's binding through the fast path, bound without paged K/V.
  int calls = h.mock.calls;
  const uint64_t wide_miss = h.planner.wide_cache_misses();
  size_t from = h.model.log.count();
  const PreparedStep b0 = lb.prepare_step(prompt(kPrompt, 0));
  CHECK(b0.ok && !b0.plan.cache_hit && !b0.allocated.already_active && h.planner.wide_cache_misses() == wide_miss + 1);
  CHECK(h.mock.calls == ++calls && h.mock.kv_objects == 0 && h.model.log.all_since(from, off.get()));
  // Back to the owner: its rounds bind its own decode layout.
  const PreparedStep a1 = la.prepare_step(round_at(kPrompt));
  CHECK(a1.ok && h.mock.last_phase == 1 && h.mock.calls == ++calls && h.mock.kv_bytes == owner_kv);
  CHECK(la.prepare_step(round_at(kPrompt + 1)).allocated.already_active && h.mock.calls == calls);
  // The OFF session's first round: its own decode layout (a miss: the owner's decode layout is keyed apart), its own compiled walk,
  // published; then steady on its own.
  const uint64_t home_miss = h.planner.decode_layout_cache_misses();
  from = h.model.log.count();
  const PreparedStep b1 = lb.prepare_step(round_at(kPrompt));
  CHECK(h.model.log.count() > from && h.model.log.all_since(from, off.get()));
  CHECK(b1.ok && !b1.allocated.already_active && h.mock.calls == ++calls && h.mock.kv_objects == 0);
  CHECK(h.planner.decode_layout_cache_misses() > home_miss);
  CHECK(lb.prepare_step(round_at(kPrompt + 1)).allocated.already_active && h.mock.calls == calls);

  // The owner again: never the OFF session's binding through the fast path; its compiled walk comes back (a hit).
  const uint64_t chits = h.alloc.compile_cache_hits();
  const PreparedStep a2 = la.prepare_step(round_at(kPrompt + 2));
  CHECK(a2.ok && !a2.allocated.already_active && a2.allocated.cache_hit && h.mock.calls == ++calls);
  CHECK(h.mock.kv_objects == 2 && h.mock.kv_bytes == owner_kv && h.alloc.compile_cache_hits() == chits + 1);

  // A wider kv_cap: the same objects and decisions, so the same layout hash; sized and bound as its own all the same.
  from = h.model.log.count();
  const PreparedStep w0 = lw.prepare_step(prompt(kPrompt, 0));
  CHECK(w0.ok && h.mock.calls == ++calls && h.mock.kv_bytes == wider_kv);
  const PreparedStep w1 = lw.prepare_step(round_at(kPrompt));
  CHECK(w1.ok && w1.allocated.layout_hash == a1.allocated.layout_hash);
  CHECK(!w1.allocated.already_active && h.mock.calls == ++calls && h.mock.kv_bytes == wider_kv);
  CHECK(h.model.log.all_since(from, wider.get()));
  const PreparedStep a3 = la.prepare_step(round_at(kPrompt + 3));
  CHECK(a3.ok && !a3.allocated.already_active && h.mock.calls == ++calls && h.mock.kv_bytes == owner_kv);
  CHECK(h.model.log.refused == 0);
}

// A rebind on the same geometry pointer, or on an equal one under a new pointer (a new Generation binding the same
// session), keeps decode layout, the compiled walk and the bound state: no build, no publish, one resolution for the new
// pointer.  A rebuild (another geometry) binds its own once, then rounds are steady again.
void test_rebind_and_rebuild() {
  Harness h;
  const Geometry g1 = make_geometry(kOwnerCap, KvHome::paged);
  UnifiedExecutionLoop loop;
  loop.bind(h.ctx(), binding(g1));
  CHECK(loop.prepare_step(prompt(kPrompt, 0)).ok && loop.prepare_step(round_at(kPrompt)).ok);
  CHECK(loop.prepare_step(round_at(kPrompt + 1)).allocated.already_active);
  int calls = h.mock.calls;
  size_t builds = h.model.log.count();
  uint64_t pres = h.planner.kv_geometry_resolutions(), ares = h.alloc.kv_geometry_resolutions();

  loop.bind(h.ctx(), binding(g1));  // the same pointer
  PreparedStep r = loop.prepare_step(round_at(kPrompt + 2));
  CHECK(r.ok && r.plan.cache_hit && r.allocated.already_active && h.mock.calls == calls);
  CHECK(h.model.log.count() == builds && h.planner.kv_geometry_resolutions() == pres &&
        h.alloc.kv_geometry_resolutions() == ares);

  const Geometry g1_again = std::make_shared<SessionKvGeometry>(*g1);  // equal content, a new pointer
  loop.bind(h.ctx(), binding(g1_again));
  r = loop.prepare_step(round_at(kPrompt + 3));
  CHECK(r.ok && r.plan.cache_hit && r.allocated.already_active && h.mock.calls == calls);
  CHECK(h.model.log.count() == builds);
  CHECK(h.planner.kv_geometry_resolutions() == pres + 1 && h.alloc.kv_geometry_resolutions() == ares + 1);
  for (int i = 4; i < 8; ++i) CHECK(loop.prepare_step(round_at(kPrompt + i)).allocated.already_active);
  CHECK(h.planner.kv_geometry_resolutions() == pres + 1 && h.alloc.kv_geometry_resolutions() == ares + 1);
  CHECK(loop.bound_model().session.kv_geometry == g1_again);

  // A rebuild: the session's caches were made again with more room (the binding's geometry replaced in place).
  const Geometry g2 = make_geometry(kOwnerCap + 512, KvHome::paged);
  loop.mutable_session_binding().kv_geometry = g2;
  builds = h.model.log.count();
  r = loop.prepare_step(round_at(kPrompt + 8));
  CHECK(r.ok && !r.allocated.already_active && h.mock.calls == ++calls);
  CHECK(h.mock.kv_bytes == 2 * uint64_t(kOwnerCap + 512) * kKvRowBytes);
  CHECK(h.model.log.count() > builds && h.model.log.all_since(builds, g2.get()));
  builds = h.model.log.count();
  for (int i = 9; i < 13; ++i) CHECK(loop.prepare_step(round_at(kPrompt + i)).allocated.already_active);
  CHECK(h.mock.calls == calls && h.model.log.count() == builds);
  CHECK(h.model.log.refused == 0);
}

// Prompt -> rounds -> a continuation prompt whose first pass is narrowed (a checkpoint cut) -> rounds: every phase's
// manifests on the session's geometry, the binding untouched by each step's sync, one publish per phase change.
void test_phase_changes_and_narrowed_pass() {
  Harness h;
  const Geometry owner = make_geometry(kOwnerCap, KvHome::paged);
  UnifiedExecutionLoop loop;
  loop.bind(h.ctx(), binding(owner));
  CHECK(loop.prepare_step(prompt(kPrompt, 0)).ok && h.mock.last_phase == 0);
  for (int i = 0; i < 3; ++i) CHECK(loop.prepare_step(round_at(kPrompt + i)).ok);
  CHECK(h.mock.last_phase == 1 && h.mock.calls == 2);

  const int64_t at = kPrompt + 3;
  WorkBatch cont = prompt(512, at);
  PrefillPassInputs in;
  in.begin = at;
  in.end = at + 512;
  CHECK(in.add_cut(at + 128));
  cont.prefill_passes = in;
  const PreparedStep c = loop.prepare_step(cont);
  if (!c.ok) std::fprintf(stderr, "continuation: %s\n", c.error.c_str());
  CHECK(c.ok && c.passes.has_value() && h.mock.last_phase == 0 && h.mock.calls == 3);
  if (c.passes) CHECK(c.passes->first().rows == 128 && c.bound_shape.rows == 128);
  CHECK(loop.bound_model().session.kv_geometry == owner);
  for (int i = 0; i < 4; ++i) CHECK(loop.prepare_step(round_at(at + 512 + i)).ok);
  CHECK(h.mock.last_phase == 1 && h.mock.calls == 4);
  CHECK(h.model.log.refused == 0 && h.model.log.all_since(0, owner.get()));
}

// The load-time seed (phase 4) compiles under its session's geometry: a session of another geometry never binds the
// seed's entry; the same geometry binds it from the compile cache.
void test_seed_keys_by_geometry() {
  Harness h;
  const Geometry owner = make_geometry(kOwnerCap, KvHome::paged);
  const Geometry off = make_geometry(kOwnerCap, KvHome::arena);
  const BoundModelTree bound_owner = h.model.bind_session(binding(owner));
  const BoundModelTree bound_off = h.model.bind_session(binding(off));
  const LoopContext c = h.ctx();
  PlanRequest preq;
  preq.bound_model = &bound_owner;
  preq.work = round_at(kPrompt);
  preq.state = snapshot_runtime_state(c, preq.work);
  preq.speeds = &h.speeds;
  preq.build_manifest = [&](const ManifestRequest& mr) { return h.model.resource_manifest(mr); };
  const UnifiedPlan home = h.planner.solve_decode_layout(preq, kPrompt + 1);
  CHECK(home.ok && home.manifest_req.kv_geometry == owner);
  if (!home.ok) return;

  auto areq = [&](const BoundModelTree* bm) {
    AllocateRequest r;
    r.api = &h.api;
    r.bmodel = reinterpret_cast<flyx_bmodel*>(&h.mock);
    r.bound_model = bm;
    r.plan = &home;
    r.work = round_at(kPrompt);
    r.build_manifest = preq.build_manifest;
    return r;
  };
  const PreparedExecution first = h.alloc.prepare(areq(&bound_owner));
  CHECK(first.ok && h.mock.last_phase == 1 && h.mock.kv_objects == 2 && h.alloc.compile_cache_misses() == 1);
  const PreparedExecution other = h.alloc.prepare(areq(&bound_off));
  CHECK(other.ok && !other.cache_hit && h.alloc.compile_cache_misses() == 2 && h.mock.kv_objects == 0);
  const PreparedExecution own = h.alloc.prepare(areq(&bound_owner));
  CHECK(own.ok && own.cache_hit && !own.already_active && h.mock.kv_objects == 2);
  CHECK(h.alloc.prepare(areq(&bound_owner)).already_active);
  CHECK(!h.alloc.prepare(areq(&bound_off)).already_active);
}

// The session's geometry is what every request carries, exactly (never a canonical twin, never the plan's): an equal
// geometry under another pointer builds with that pointer, an override builder sees it, and a plan solved on another
// geometry is rebuilt on the session's rather than reused.
void test_explicit_geometry_not_overwritten() {
  Harness h;
  const Geometry g = make_geometry(kOwnerCap, KvHome::arena);
  const Geometry twin = std::make_shared<SessionKvGeometry>(*g);
  std::vector<const SessionKvGeometry*> overridden;
  LoopContext c = h.ctx();
  c.build_manifest = [&](const ManifestRequest& mr) {
    overridden.push_back(mr.kv_geometry.get());
    return h.model.resource_manifest(mr);
  };
  UnifiedExecutionLoop la, lt;
  la.bind(c, binding(g));
  lt.bind(c, binding(twin));
  CHECK(la.prepare_step(prompt(kPrompt, 0)).ok);
  CHECK(!overridden.empty());
  for (const SessionKvGeometry* p : overridden) CHECK(p == g.get());
  overridden.clear();
  CHECK(lt.prepare_step(prompt(300, 0)).ok);  // another place: built again, on the twin's own pointer
  CHECK(!overridden.empty());
  for (const SessionKvGeometry* p : overridden) CHECK(p == twin.get());

  // A plan solved on `g`, bound for a session of another geometry: built on the session's, never the plan's.
  const PreparedStep solved = la.prepare_step(round_at(kPrompt));
  CHECK(solved.ok && solved.plan.manifest_req.kv_geometry == g);
  const Geometry owner = make_geometry(kOwnerCap, KvHome::paged);
  const BoundModelTree bound_owner = h.model.bind_session(binding(owner));
  AllocateRequest r;
  r.api = &h.api;
  r.bmodel = reinterpret_cast<flyx_bmodel*>(&h.mock);
  r.bound_model = &bound_owner;
  r.plan = &solved.plan;
  r.work = round_at(kPrompt);
  r.build_manifest = [&](const ManifestRequest& mr) { return h.model.resource_manifest(mr); };
  const size_t from = h.model.log.count();
  const PreparedExecution bound = h.alloc.prepare(r);
  CHECK(bound.ok && !bound.already_active && h.mock.kv_objects == 2);
  CHECK(h.model.log.count() == from + 1 && h.model.log.all_since(from, owner.get()));
}

// A frozen OFF geometry (paged_kv_off()) is never offered the paged kv_draft candidate: the counting builder
// would serve it in full (indexer_manifest always states visit kv_exact+kv_draft and reads the draft when asked),
// so zero indexed builds under OFF prove the planner does not try -- forced indexed, auto with an indexed layout
// still active, and forced exact alike -- while unknown/owner geometries (paged_kv_off() false, arena homes
// included: OFF is the frozen mode, never inferred from homes) try and select exactly as before. The same
// session_id under owner -> OFF -> owner never shares a decode layout across the switch and gets its own back after
// it. Forcing indexed under OFF still solves the exact candidate (and with it the session): the backend layout's
// FLYX_KV_STRATA method is the caller's and runs as the session's private eager strata copy under OFF, priced by
// seq_size -- the planner's switch only ever chose among paged objects, and never rewrites that method.
void test_paged_kv_off_never_tries_indexed() {
  Harness h(/*with_tree=*/false);
  const LoopContext c = h.ctx();
  const Geometry owner = make_geometry(kOwnerCap, KvHome::paged);  // unknown mode: an OWNER/LIVE quote freezes nothing
  const Geometry legacy_arena = make_geometry(kOwnerCap, KvHome::arena);  // arena homes, still unknown mode: not OFF
  const Geometry off = [&] {
    auto g = std::make_shared<SessionKvGeometry>(*make_geometry(kOwnerCap, KvHome::arena));
    g->paged_kv_mode = PagedKvMode::off;
    return Geometry(g);
  }();
  const Geometry off_same_homes = [&] {
    auto g = std::make_shared<SessionKvGeometry>(*owner);
    g->paged_kv_mode = PagedKvMode::off;
    return Geometry(g);
  }();
  CHECK(!owner->paged_kv_off() && !legacy_arena->paged_kv_off() && off->paged_kv_off() && off_same_homes->paged_kv_off());

  int builds = 0, indexed_builds = 0;
  const SessionKvGeometry* last_geo = nullptr;
  const auto build = [&](const ManifestRequest& mr) {
    ++builds;
    if (mr.kv_indexed) ++indexed_builds;
    last_geo = mr.kv_geometry.get();
    return indexer_manifest(mr);
  };
  const auto solve = [&](UnifiedPlanner& planner, const Geometry& g, std::optional<bool> force, bool active_indexed,
                         bool use_cache) {
    const BoundModelTree bound = h.model.bind_session(binding(g));
    PlanRequest req;
    req.bound_model = &bound;
    req.work = round_at(kPrompt);
    req.work.kv_draft = true;
    req.work.force_kv_indexed = force;
    req.state = snapshot_runtime_state(c, req.work);
    req.state.active_kv_indexed = active_indexed;
    req.speeds = &h.speeds;
    req.build_manifest = build;
    return planner.solve_decode_layout(req, kPrompt + 1, use_cache);
  };

  // Unknown/owner geometry, forced indexed: tried once and selected.
  {
    UnifiedPlanner planner;
    const int before = indexed_builds;
    const UnifiedPlan p = solve(planner, owner, /*force=*/true, /*active_indexed=*/false, /*use_cache=*/false);
    if (!p.ok) std::fprintf(stderr, "owner forced indexed: %s\n", p.error.c_str());
    CHECK(p.ok && p.kv_indexed && indexed_builds == before + 1 && last_geo == owner.get());
  }
  // Arena homes alone are not OFF: an unknown-mode arena geometry is still tried and selected when forced.
  {
    UnifiedPlanner planner;
    const int before = indexed_builds;
    const UnifiedPlan p = solve(planner, legacy_arena, /*force=*/true, /*active_indexed=*/false, /*use_cache=*/false);
    CHECK(p.ok && p.kv_indexed && indexed_builds == before + 1 && last_geo == legacy_arena.get());
  }
  // Unknown/owner geometry, auto with an indexed layout still active: the indexed candidate is tried (the winner
  // between the two priced candidates is not asserted here; the attempt is the contract).
  {
    UnifiedPlanner planner;
    const int before = indexed_builds;
    const UnifiedPlan p = solve(planner, owner, std::nullopt, /*active_indexed=*/true, /*use_cache=*/false);
    CHECK(p.ok && indexed_builds == before + 1 && last_geo == owner.get());
  }
  // Unknown/owner geometry, forced exact: never tried (unchanged).
  {
    UnifiedPlanner planner;
    const int before = indexed_builds;
    const UnifiedPlan p = solve(planner, owner, /*force=*/false, /*active_indexed=*/false, /*use_cache=*/false);
    CHECK(p.ok && !p.kv_indexed && indexed_builds == before);
  }
  // OFF geometry: forced indexed, auto over an active indexed layout, and forced exact all solve exact with no
  // paged indexed attempt at the builder -- even though the builder would have served one in full.
  for (const std::optional<bool> force :
       {std::optional<bool>(true), std::optional<bool>(std::nullopt), std::optional<bool>(false)}) {
    UnifiedPlanner planner;
    const int before = indexed_builds;
    const UnifiedPlan p = solve(planner, off, force, /*active_indexed=*/true, /*use_cache=*/false);
    if (!p.ok) std::fprintf(stderr, "OFF force=%d: %s\n", force.has_value() ? int(*force) : -1, p.error.c_str());
    CHECK(p.ok && !p.kv_indexed && indexed_builds == before && last_geo == off.get());
    CHECK(p.manifest_req.kv_geometry == off);
  }

  // Same session_id (0), same everything but the geometry: owner -> OFF (identical homes, only the frozen mode
  // differs) -> owner. The OFF solve is a miss (never the owner's indexed plan) with no indexed attempt, and the
  // owner's return is its own cached indexed plan with no build at all.
  {
    UnifiedPlanner planner;
    int before = indexed_builds;
    const UnifiedPlan own1 = solve(planner, owner, /*force=*/true, /*active_indexed=*/false, /*use_cache=*/true);
    CHECK(own1.ok && own1.kv_indexed && indexed_builds == before + 1);
    const uint64_t misses0 = planner.decode_layout_cache_misses(), hits0 = planner.decode_layout_cache_hits();
    before = indexed_builds;
    int builds_before = builds;
    const UnifiedPlan off1 = solve(planner, off_same_homes, /*force=*/true, /*active_indexed=*/false, /*use_cache=*/true);
    CHECK(off1.ok && !off1.kv_indexed && indexed_builds == before && builds == builds_before + 1);
    CHECK(planner.decode_layout_cache_misses() == misses0 + 1 && off1.layout_hash != own1.layout_hash);
    before = indexed_builds;
    builds_before = builds;
    const UnifiedPlan own2 = solve(planner, owner, /*force=*/true, /*active_indexed=*/false, /*use_cache=*/true);
    if (!own2.ok) std::fprintf(stderr, "owner again: %s\n", own2.error.c_str());
    CHECK(own2.ok && own2.kv_indexed && indexed_builds == before && builds == builds_before);
    CHECK(planner.decode_layout_cache_hits() == hits0 + 1 && own2.layout_hash == own1.layout_hash);
  }
}

// A refused manifest is a refused bind (its reason passed on): the backend keeps its binding and the allocator its
// facts.  An empty manifest with no refusal still means "nothing to bind" (a mock's or a model's without one).
void test_refusal_is_rejected() {
  Harness h;
  const Geometry owner = make_geometry(kOwnerCap, KvHome::paged);
  UnifiedExecutionLoop loop;
  loop.bind(h.ctx(), binding(owner));
  const PreparedStep r1 = (loop.prepare_step(prompt(kPrompt, 0)), loop.prepare_step(round_at(kPrompt)));
  CHECK(r1.ok);
  const int calls = h.mock.calls;
  const uint64_t epoch = h.alloc.epoch(), hash = h.alloc.active_layout_hash();

  const Geometry tiny = make_geometry(64, KvHome::paged);  // holds fewer positions than any request asks
  const BoundModelTree bound_tiny = h.model.bind_session(binding(tiny));
  AllocateRequest r;
  r.api = &h.api;
  r.bmodel = reinterpret_cast<flyx_bmodel*>(&h.mock);
  r.bound_model = &bound_tiny;
  r.plan = &r1.plan;
  r.work = round_at(kPrompt);
  r.build_manifest = [&](const ManifestRequest& mr) { return h.model.resource_manifest(mr); };
  const PreparedExecution refused = h.alloc.prepare(r);
  CHECK(!refused.ok && refused.failure == PrepareFailure::rejected && !refused.already_active);
  CHECK(refused.error.find("kv_cap 64") != std::string::npos);
  CHECK(h.mock.calls == calls && h.alloc.epoch() == epoch && h.alloc.active_layout_hash() == hash);

  // The same through the loop: a session whose geometry cannot hold its requests gets no plan and binds nothing.
  UnifiedExecutionLoop small;
  small.bind(h.ctx(), binding(tiny));
  const PreparedStep s = small.prepare_step(round_at(kPrompt));
  CHECK(!s.ok && s.failure == PrepareFailure::rejected && h.mock.calls == calls);

  // A legal empty manifest (no refusal): nothing to bind, as before.
  r.bound_model = nullptr;
  r.build_manifest = [](const ManifestRequest&) { return ResourceManifest{}; };
  const PreparedExecution empty = h.alloc.prepare(r);
  CHECK(empty.ok && empty.already_active && h.mock.calls == calls);
}

// ---- a short session under a longer engine (8192 engine context, a 5120 session) ---------------------------
// plan_for_capacity gives the session 5120 (kv_cap 5120 + a round's headroom), but generation used to bind and
// batch it at the engine's 8192: sync_session overwrote the binding with max(work.max_ctx, post_ctx) = 8192 on
// every step, and kv_geometry_refusal refused every manifest (8192 + 32 > 5152). The production helper
// (unified_session_capacity.h, generation's unified_work_batch) instead asks for the session's own capacity where
// it carries a bound geometry, and leaves the engine's where it carries none.

constexpr int64_t kEngineCtx = 8192;
constexpr int64_t kShortCtx = 5120;
constexpr int64_t kShortKvCap = kShortCtx + 2 * FLYX_MAX_ROWS;  // a plain session's kv_cap (5152)

SessionBinding short_binding(const Geometry& g, int64_t session_capacity) {
  SessionBinding sb;
  sb.session_id = 0;
  sb.kv_geometry = g;
  sb.context_cap = unified_session_context_cap(g.get(), session_capacity, kEngineCtx);
  return sb;
}

WorkBatch engine_batch(int rows, int64_t pos, bool decode = false) {
  WorkBatch w;  // as Engine::make_unified_work_batch makes it: the engine's global max_ctx
  w.rows = rows;
  w.pos_begin = pos;
  w.max_ctx = kEngineCtx;
  w.session_id = 0;
  w.is_decode_round = decode;
  return w;
}

WorkBatch short_batch(int rows, int64_t pos, bool decode, const Geometry& g, int64_t session_capacity,
                      bool speculation = false) {
  WorkBatch w = engine_batch(rows, pos, decode);
  w.speculation = speculation;
  return unified_session_work_batch(w, g.get(), session_capacity);
}

void test_short_session_helper_mapping() {
  const Geometry geo = make_geometry(kShortKvCap, KvHome::paged);
  CHECK(unified_session_context_cap(geo.get(), kShortCtx, kEngineCtx) == kShortCtx);
  CHECK(unified_session_context_cap(true, kShortCtx, kEngineCtx) == kShortCtx);
  // No bound geometry: the static sizing keeps the engine's global, untouched.
  CHECK(unified_session_context_cap(false, kShortCtx, kEngineCtx) == kEngineCtx);
  CHECK(unified_session_context_cap(nullptr, kShortCtx, kEngineCtx) == kEngineCtx);
  // A session reused at a longer capacity keeps that capacity (its caches were made at it), never this request's
  // shorter tier and never the engine's.
  CHECK(unified_session_context_cap(geo.get(), 6144, kEngineCtx) == 6144);
  CHECK(unified_session_context_cap(geo.get(), kEngineCtx, kEngineCtx) == kEngineCtx);

  // With or without a drafter (speculation on the batch), the session's capacity is the one asked for.
  for (const bool spec : {false, true}) {
    const WorkBatch w = short_batch(512, 0, false, geo, kShortCtx, spec);
    CHECK(w.max_ctx == kShortCtx && w.rows == 512 && w.pos_begin == 0 && w.speculation == spec);
    const WorkBatch none = unified_session_work_batch(engine_batch(512, 0), nullptr, kShortCtx);
    CHECK(none.max_ctx == kEngineCtx);
  }
  // Nothing is truncated: a step past the session's capacity keeps its rows and post_ctx (so the geometry check
  // still refuses it), only max_ctx is the session's.
  const WorkBatch over = short_batch(16, kShortCtx, false, geo, kShortCtx);
  CHECK(over.max_ctx == kShortCtx && over.rows == 16 && over.pos_begin == kShortCtx && over.post_ctx() == kShortCtx + 16);
}

void test_short_session_loop_prefill_decode_rebalance() {
  Harness h;
  const Geometry geo = make_geometry(kShortKvCap, KvHome::paged);
  UnifiedExecutionLoop loop;
  loop.bind(h.ctx(), short_binding(geo, kShortCtx));
  CHECK(loop.bound_model().session.context_cap == kShortCtx && loop.bound_model().session.kv_geometry == geo);

  // The bug, reproduced through the real loop: the engine-global batch is refused by the short geometry.
  int refused0 = h.model.log.refused;
  const PreparedStep bad = loop.prepare_step(engine_batch(kPrompt, 0));
  CHECK(!bad.ok && h.model.log.refused > refused0 && h.mock.calls == 0);

  // Prefill (the whole remaining prompt, a narrowed first pass) at the session's capacity.
  WorkBatch pf_work = short_batch(kPrompt, 0, false, geo, kShortCtx);
  PrefillPassInputs in;
  in.begin = 0;
  in.end = kPrompt;
  CHECK(in.add_cut(128));
  pf_work.prefill_passes = in;
  const PreparedStep pf = loop.prepare_step(pf_work);
  if (!pf.ok) std::fprintf(stderr, "short prefill: %s\n", pf.error.c_str());
  CHECK(pf.ok && pf.passes.has_value() && pf.plan.manifest_req.kv_geometry == geo);
  CHECK(loop.bound_model().session.context_cap == kShortCtx);  // sync_session kept the session's, not 8192

  // The separate-pass path (generation's later passes): a fixed projected plan bound under a helper batch.
  if (pf.passes) {
    const auto first = pf.passes->first();
    const auto pass = loop.prepare_prefill_pass(short_batch(first.rows, 0, false, geo, kShortCtx), pf.plan, first);
    CHECK(pass.ok);
  }

  // Decode rounds (the launch path's prepare_step) at the session's capacity.
  for (int i = 0; i < 3; ++i) CHECK(loop.prepare_step(short_batch(1, kPrompt + i, true, geo, kShortCtx)).ok);
  CHECK(h.mock.last_phase == 1);

  // A continuation prompt (narrowed first pass again), then decode again.
  const int64_t at = kPrompt + 3;
  WorkBatch cont = short_batch(kPrompt, at, false, geo, kShortCtx);
  PrefillPassInputs cin;
  cin.begin = at;
  cin.end = at + kPrompt;
  CHECK(cin.add_cut(at + 128));
  cont.prefill_passes = cin;
  const PreparedStep c = loop.prepare_step(cont);
  if (!c.ok) std::fprintf(stderr, "short continuation: %s\n", c.error.c_str());
  CHECK(c.ok && c.passes.has_value());
  CHECK(loop.prepare_step(short_batch(1, at + kPrompt, true, geo, kShortCtx)).ok);

  // The mid-decode rebalance evaluation builds on the session's geometry at its capacity (no refusal).
  const size_t builds = h.model.log.count();
  refused0 = h.model.log.refused;
  ExpertHeatTable heat;
  (void)loop.evaluate_mid_decode_rebalance(short_batch(1, at + kPrompt + 1, true, geo, kShortCtx), heat, 1.0, 64.0);
  CHECK(h.model.log.count() > builds && h.model.log.all_since(builds, geo.get()) && h.model.log.refused == refused0);

  // Past the session's capacity: refused by the geometry, never truncated to fit.
  refused0 = h.model.log.refused;
  const PreparedStep over = loop.prepare_step(short_batch(16, kShortCtx, false, geo, kShortCtx));
  CHECK(!over.ok && h.model.log.refused > refused0);
  refused0 = h.model.log.refused;
  const PreparedStep over_dec = loop.prepare_step(short_batch(1, kShortCtx + 16, true, geo, kShortCtx));
  CHECK(!over_dec.ok && h.model.log.refused > refused0);
}

void test_short_session_reused_longer_capacity() {
  Harness h;
  const int64_t cap = 6144;  // this session was made longer than a 5120 request needs (a reused slot)
  const Geometry geo = make_geometry(cap + 2 * FLYX_MAX_ROWS, KvHome::paged);
  UnifiedExecutionLoop loop;
  loop.bind(h.ctx(), short_binding(geo, cap));
  CHECK(loop.bound_model().session.context_cap == cap);
  CHECK(loop.prepare_step(short_batch(kPrompt, 0, false, geo, cap)).ok);
  CHECK(h.mock.kv_bytes == 2 * uint64_t(cap + 2 * FLYX_MAX_ROWS) * kKvRowBytes);
  CHECK(loop.prepare_step(short_batch(1, kPrompt, true, geo, cap)).ok);
  const int refused0 = h.model.log.refused;
  CHECK(!loop.prepare_step(short_batch(16, cap, false, geo, cap)).ok && h.model.log.refused > refused0);
}

void test_short_session_off_label_and_static() {
  const Geometry owner = make_geometry(kShortKvCap, KvHome::paged);
  const Geometry off = [&] {
    auto g = std::make_shared<SessionKvGeometry>(*make_geometry(kShortKvCap, KvHome::arena));
    g->paged_kv_mode = PagedKvMode::off;
    return Geometry(g);
  }();
  CHECK(off->paged_kv_off() && !owner->paged_kv_off());
  // Explicit OFF: the verbose label is private, claiming neither strata nor exact; anything else keeps its label.
  CHECK(std::string(unified_decode_kv_label(false, off.get())) == "private");
  CHECK(std::string(unified_decode_kv_label(true, off.get())) == "private");
  CHECK(std::string(unified_decode_kv_label(false, owner.get())) == "exact");
  CHECK(std::string(unified_decode_kv_label(true, owner.get())) == "strata");
  CHECK(std::string(unified_decode_kv_label(false, nullptr)) == "exact");
  CHECK(std::string(unified_decode_kv_label(true, nullptr)) == "strata");

  // An OFF short session runs its prefill and decode at its own capacity (no paged K/V bound).
  Harness h;
  UnifiedExecutionLoop loop;
  loop.bind(h.ctx(), short_binding(off, kShortCtx));
  CHECK(loop.bound_model().session.context_cap == kShortCtx);
  CHECK(loop.prepare_step(short_batch(kPrompt, 0, false, off, kShortCtx)).ok && h.mock.kv_objects == 0);
  CHECK(loop.prepare_step(short_batch(1, kPrompt, true, off, kShortCtx)).ok && h.mock.kv_objects == 0);

  // No geometry (the static sizing): binding and batches keep the engine's global capacity, as before.
  SessionBinding sb;
  sb.context_cap = unified_session_context_cap(nullptr, kShortCtx, kEngineCtx);
  CHECK(sb.context_cap == kEngineCtx && sb.kv_geometry == nullptr);
  UnifiedExecutionLoop statik;
  statik.bind(h.ctx(), sb);
  CHECK(statik.bound_model().session.context_cap == kEngineCtx &&
        statik.bound_model().session.kv_geometry == nullptr);
}

// The load-time solves/publishes (engine's hreq, pf_req and make_base_areq) run before any session exists, so they
// carry a tree-less binding on the load's geometry snapshot: the real owner session -- equal content under a new
// pointer -- hits the decode layout it seeded, the wide plan it solved and the phase=4 seed it compiled, while OFF and
// short sessions key apart by content. Budgets are part of the home key and bound the wide/compiled plans, so a
// shrunken live budget re-solves/refuses rather than reusing what no longer fits.
void test_treeless_load_seeds_owner_caches() {
  Harness h;
  const LoopContext c = h.ctx();
  // The load owner is the engine-wide geometry: its kv_cap exceeds the short session's (kShortKvCap), while every
  // binding and work batch below carries the same kCtx max_ctx -- the caches key apart by kv_cap alone here, not
  // by a shorter context (the short sessions above cover the shorter-context case with their own bindings).
  constexpr int64_t kLoadOwnerCap = kEngineCtx + 2 * FLYX_MAX_ROWS;
  CHECK(kLoadOwnerCap > kShortKvCap);
  const Geometry load_geo = make_geometry(kLoadOwnerCap, KvHome::paged);
  const Geometry owner_copy = std::make_shared<SessionKvGeometry>(*load_geo);
  const Geometry off_geo = [&] {
    auto g = std::make_shared<SessionKvGeometry>(*make_geometry(kLoadOwnerCap, KvHome::arena));
    g->paged_kv_mode = PagedKvMode::off;
    return Geometry(g);
  }();
  const Geometry short_geo = make_geometry(kShortKvCap, KvHome::paged);
  BoundModelTree load_bound{nullptr, binding(load_geo)};  // the load's stack tree-less binding
  CHECK(!load_bound.valid());
  const BoundModelTree owner_bound = h.model.bind_session(binding(owner_copy));
  const BoundModelTree off_bound = h.model.bind_session(binding(off_geo));
  const BoundModelTree short_bound = h.model.bind_session(binding(short_geo));
  CHECK(owner_bound.valid() && off_bound.valid() && short_bound.valid());

  const auto build = [&](const ManifestRequest& mr) { return h.model.resource_manifest(mr); };
  const auto home_req = [&](const BoundModelTree* bm, const WorkBatch& w) {
    PlanRequest r;
    r.bound_model = bm;
    r.work = w;
    r.state = snapshot_runtime_state(c, w);
    r.speeds = &h.speeds;
    r.build_manifest = build;
    return r;
  };
  const WorkBatch dec_work = round_at(kPrompt);

  // Load decode layout (hreq, tree-less) -> the owner session's first steady solve (equal content, new pointer) hits it.
  uint64_t hits0 = h.planner.decode_layout_cache_hits(), misses0 = h.planner.decode_layout_cache_misses();
  const UnifiedPlan home_load = h.planner.solve_decode_layout(home_req(&load_bound, dec_work), kPrompt + 1);
  CHECK(home_load.ok && h.planner.decode_layout_cache_misses() == misses0 + 1 && h.planner.decode_layout_cache_hits() == hits0);
  if (!home_load.ok) return;
  const size_t builds = h.model.log.count();
  hits0 = h.planner.decode_layout_cache_hits();
  misses0 = h.planner.decode_layout_cache_misses();
  const UnifiedPlan home_owner = h.planner.solve_decode_layout(home_req(&owner_bound, dec_work), kPrompt + 1);
  CHECK(home_owner.ok && h.planner.decode_layout_cache_hits() == hits0 + 1 && h.planner.decode_layout_cache_misses() == misses0);
  CHECK(home_owner.layout_hash == home_load.layout_hash && h.model.log.count() == builds);
  CHECK(same_kv_geometry_content(home_owner.manifest_req.kv_geometry.get(), owner_copy.get()));

  // A shrunken device budget is another home key: re-solved, never the stored plan served.
  {
    PlanRequest r = home_req(&owner_bound, dec_work);
    r.state.budgets.device_bytes -= 1;
    hits0 = h.planner.decode_layout_cache_hits();
    misses0 = h.planner.decode_layout_cache_misses();
    const UnifiedPlan shrunk = h.planner.solve_decode_layout(r, kPrompt + 1);
    CHECK(shrunk.ok && h.planner.decode_layout_cache_misses() == misses0 + 1 && h.planner.decode_layout_cache_hits() == hits0);
  }
  // OFF and short sessions, same everything else: their own geometries, their own misses.
  misses0 = h.planner.decode_layout_cache_misses();
  const UnifiedPlan home_off = h.planner.solve_decode_layout(home_req(&off_bound, dec_work), kPrompt + 1);
  CHECK(home_off.ok && home_off.manifest_req.kv_geometry == off_geo &&
        h.planner.decode_layout_cache_misses() == misses0 + 1);
  const UnifiedPlan home_short = h.planner.solve_decode_layout(home_req(&short_bound, dec_work), kPrompt + 1);
  CHECK(home_short.ok && home_short.manifest_req.kv_geometry == short_geo &&
        h.planner.decode_layout_cache_misses() == misses0 + 2);

  // Load wide plan (pf_req, tree-less) -> the owner session's identical first prefill hits it; OFF keys apart.
  const WorkBatch pf_work = prompt(kPrompt, 0);
  const auto pf_req = [&](const BoundModelTree* bm) {
    PlanRequest r = home_req(bm, pf_work);
    r.budget_for_shape = c.budget_for_shape;
    return r;
  };
  const UnifiedPlan pf_load = h.planner.plan(pf_req(&load_bound));
  if (!pf_load.ok) std::fprintf(stderr, "treeless load prefill: %s\n", pf_load.error.c_str());
  CHECK(pf_load.ok && pf_load.phase == 0 && !pf_load.cache_hit);
  if (!pf_load.ok) return;
  const uint64_t wide_hits0 = h.planner.wide_cache_hits(), wide_misses0 = h.planner.wide_cache_misses();
  const UnifiedPlan pf_owner = h.planner.plan(pf_req(&owner_bound));
  CHECK(pf_owner.ok && pf_owner.cache_hit && h.planner.wide_cache_hits() == wide_hits0 + 1 &&
        h.planner.wide_cache_misses() == wide_misses0);
  const UnifiedPlan pf_off = h.planner.plan(pf_req(&off_bound));
  CHECK(pf_off.ok && !pf_off.cache_hit && pf_off.manifest_req.kv_geometry == off_geo);

  // A live budget under the stored plan's peaks: the wide entry is not served (a miss, re-solved), never reused.
  {
    PlanRequest r = pf_req(&owner_bound);
    r.budget_for_shape = [](const HandPlanShape&) -> std::optional<PrefillBudgets> {
      PrefillBudgets b;
      b.device_bytes = 1;
      b.pinned_bytes = 1;
      b.ram_bytes = 1;
      return b;
    };
    const uint64_t wm0 = h.planner.wide_cache_misses();
    const UnifiedPlan tiny = h.planner.plan(r);
    CHECK(!tiny.cache_hit && h.planner.wide_cache_misses() == wm0 + 1);
  }

  // Load publishes (make_base_areq, tree-less): the load decode publish compiles under the load geometry, and the
  // owner session reuses that entry from the compile cache; OFF and short sessions compile their own.
  const auto areq = [&](const BoundModelTree* bm, const plan::UnifiedPlan* p, const WorkBatch& w) {
    AllocateRequest r;
    r.api = &h.api;
    r.bmodel = reinterpret_cast<flyx_bmodel*>(&h.mock);
    r.bound_model = bm;
    r.plan = p;
    r.work = w;
    r.build_manifest = build;
    return r;
  };
  const uint64_t owner_kv = 2 * uint64_t(kLoadOwnerCap) * kKvRowBytes;
  const uint64_t cmiss0 = h.alloc.compile_cache_misses(), chit0 = h.alloc.compile_cache_hits();
  const PreparedExecution load_dec = h.alloc.prepare(areq(&load_bound, &home_load, dec_work));
  CHECK(load_dec.ok && h.mock.last_phase == 1 && h.mock.kv_objects == 2 && h.mock.kv_bytes == owner_kv &&
        h.alloc.compile_cache_misses() == cmiss0 + 1);
  const PreparedExecution off = h.alloc.prepare(areq(&off_bound, &home_load, dec_work));
  CHECK(off.ok && !off.cache_hit && h.mock.kv_objects == 0);
  const PreparedExecution own = h.alloc.prepare(areq(&owner_bound, &home_load, dec_work));
  CHECK(own.ok && own.cache_hit && !own.already_active && h.mock.kv_objects == 2 && h.mock.kv_bytes == owner_kv &&
        h.alloc.compile_cache_hits() == chit0 + 1);
  const PreparedExecution shrt = h.alloc.prepare(areq(&short_bound, &home_load, dec_work));
  CHECK(shrt.ok && !shrt.cache_hit && h.mock.kv_bytes == 2 * uint64_t(kShortKvCap) * kKvRowBytes);

  // The same bound-plan budget rule at the bind: a phase=0 prefill whose live budgets are under its peaks is
  // refused before the backend is touched, never bound unchecked.
  {
    AllocateRequest r = areq(&owner_bound, &pf_load, pf_work);
    r.budget_for_shape = [](const HandPlanShape&) -> std::optional<PrefillBudgets> {
      PrefillBudgets b;
      b.device_bytes = 1;
      b.pinned_bytes = 1;
      b.ram_bytes = 1;
      return b;
    };
    const int calls0 = h.mock.calls;
    const PreparedExecution refused = h.alloc.prepare(r);
    CHECK(!refused.ok && refused.failure == PrepareFailure::rejected && refused.budget_checked &&
          h.mock.calls == calls0);
  }
  CHECK(h.model.log.refused == 0);
}

// The hosted caches' fetch quote (flyx_seq_size::qsa_round_bytes / qsa_prompt_bytes) rides in the geometry as a price:
// session_kv_geometry_from carries the backend's own answer (0 included, never raw K/V bytes); the physical identity
// (content, hash, the interner's canonical geometry, the allocator's walks and bound state) leaves it out, so a fresher
// quote of one layout rebinds and publishes nothing; the planner keys decode layout and wide plans by the request geometry's
// own quote, so a plan priced under one quote is never served for another, and an equal quote is served again.  The
// rows past the dense prefix are billed once for the whole model (this model names no native indexer: every row),
// never per visit; a geometry without a hosted cache has no price whatever its quote.
void test_hosted_quote_is_price_not_identity() {
  flyx_seq_size size{};
  size.kv_cap = kOwnerCap;
  size.rows_cap = 4096;
  size.wide_rows = FLYX_MAX_ROWS;
  size.n_kv_home = kVisits;
  size.qsa_round_bytes = 24000000;
  size.qsa_prompt_bytes = 12000000;
  const int32_t homes[kVisits] = {FLYX_KV_HOME_HOSTED_QSA, FLYX_KV_HOME_PAGED};
  SessionKvGeometry conv, zero;
  std::string err;
  CHECK(session_kv_geometry_from(size, homes, kVisits, &conv, &err));
  CHECK(conv.has_hosted_cache() && conv.hosted_round_row_bytes == 24000000 && conv.hosted_prompt_row_bytes == 12000000);
  size.qsa_round_bytes = size.qsa_prompt_bytes = 0;
  CHECK(session_kv_geometry_from(size, homes, kVisits, &zero, &err));
  CHECK(zero.hosted_round_row_bytes == 0 && zero.hosted_prompt_row_bytes == 0);  // an answer: nothing fetched
  CHECK(same_kv_geometry_content(&conv, &zero) && kv_geometry_content_hash(&conv) == kv_geometry_content_hash(&zero));
  CHECK(!(kv_geometry_price_of(&conv) == kv_geometry_price_of(&zero)));
  CHECK(kv_geometry_price_of(&zero) == KvGeometryPrice{} && kv_geometry_price_of(nullptr) == KvGeometryPrice{});
  // Rows [pos, pos + rows) at or past the dense prefix, counted once: none before it, the rest after, every row
  // without one; a zero quote fetches nothing.
  CHECK(conv.hosted_fetch_bytes(12, 0, 10, /*decode=*/false) == 0.0);
  CHECK(conv.hosted_fetch_bytes(12, 8, 10, false) == 6.0 * 12000000.0);
  CHECK(conv.hosted_fetch_bytes(12, 20, 1, /*decode=*/true) == 24000000.0);
  CHECK(conv.hosted_fetch_bytes(12, 11, 1, true) == 0.0);
  CHECK(conv.hosted_fetch_bytes(0, 0, 5, false) == 5.0 * 12000000.0);
  CHECK(conv.hosted_fetch_bytes(12, 0, 0, false) == 0.0 && zero.hosted_fetch_bytes(0, 0, 5, false) == 0.0);
  // No hosted cache: no price, nothing fetched, whatever the quote says.
  SessionKvGeometry paged = conv;
  paged.cache_home.assign(kVisits, KvHome::paged);
  CHECK(kv_geometry_price_of(&paged) == KvGeometryPrice{} && paged.hosted_fetch_bytes(0, 0, 5, false) == 0.0);

  auto hosted = [](uint64_t round_row, uint64_t prompt_row, KvHome home = KvHome::hosted_qsa) {
    auto g = std::make_shared<SessionKvGeometry>(*make_geometry(kOwnerCap, home));
    g->hosted_round_row_bytes = round_row;
    g->hosted_prompt_row_bytes = prompt_row;
    return Geometry(g);
  };
  const double h2d = test_speeds().pcie_h2d_bytes_per_ms;
  const Geometry q1 = hosted(24000000, 2400000);  // a round row 1 ms on the link, a prompt row 0.1 ms
  const Geometry q2 = hosted(48000000, 4800000);  // the same layout, twice the quote
  const Geometry q1_again = hosted(24000000, 2400000);
  CHECK(same_kv_geometry_content(q1.get(), q2.get()) && !(kv_geometry_price_of(q1.get()) == kv_geometry_price_of(q2.get())));

  // The planner: decode layout at one context, and the prompt's wide plan.
  {
    Harness h;
    auto request = [&](const BoundModelTree& bound, const WorkBatch& work) {
      const LoopContext c = h.ctx();
      PlanRequest preq;
      preq.bound_model = &bound;
      preq.work = work;
      preq.state = snapshot_runtime_state(c, preq.work);
      preq.speeds = &h.speeds;
      preq.budget_for_shape = c.budget_for_shape;
      preq.build_manifest = [&h](const ManifestRequest& mr) { return h.model.resource_manifest(mr); };
      return preq;
    };
    auto steady = [&](const Geometry& g) {
      const BoundModelTree bound = h.model.bind_session(binding(g));
      return h.planner.solve_decode_layout(request(bound, round_at(kPrompt)), kPrompt + 1);
    };
    const uint64_t miss0 = h.planner.decode_layout_cache_misses(), hit0 = h.planner.decode_layout_cache_hits();
    const UnifiedPlan p1 = steady(q1);
    CHECK(p1.ok && h.planner.decode_layout_cache_misses() == miss0 + 1);
    const UnifiedPlan p1_hit = steady(q1);
    CHECK(p1_hit.ok && h.planner.decode_layout_cache_hits() == hit0 + 1 && p1_hit.exec_ms == p1.exec_ms);
    const UnifiedPlan p2 = steady(q2);
    CHECK(p2.ok && h.planner.decode_layout_cache_misses() == miss0 + 2);  // another quote: priced again, never p1's
    CHECK(p2.layout_hash == p1.layout_hash);                     // the same layout: nothing to bind again
    // One row past the (absent) dense prefix, once for both hosted visits.
    CHECK(std::abs((p2.exec_ms - p1.exec_ms) - (48000000.0 - 24000000.0) / h2d) < 1e-9 * (1.0 + p2.exec_ms));
    const UnifiedPlan p3 = steady(q1_again);  // an equal quote under a new pointer: the first plan, by value
    CHECK(p3.ok && h.planner.decode_layout_cache_hits() == hit0 + 2 && p3.exec_ms == p1.exec_ms);
    // The interner gave q2 and q1_again q1's canonical geometry: the price never splits the physical identity.
    CHECK(h.planner.kv_geometry_resolutions() == 3);

    auto wide = [&](const Geometry& g) {
      const BoundModelTree bound = h.model.bind_session(binding(g));
      return h.planner.plan(request(bound, prompt(kPrompt, 0)));
    };
    const uint64_t wmiss0 = h.planner.wide_cache_misses();
    const UnifiedPlan w1 = wide(q1);
    const UnifiedPlan w2 = wide(q2);
    if (!w1.ok || !w2.ok) std::fprintf(stderr, "hosted prompt: %s / %s\n", w1.error.c_str(), w2.error.c_str());
    CHECK(w1.ok && w2.ok && h.planner.wide_cache_misses() == wmiss0 + 2);
    // Every prompt row (no dense prefix stated) at the prompt quote, once: the passes' total and the time key alike.
    const double prompt_delta = double(kPrompt) * (4800000.0 - 2400000.0) / h2d;
    CHECK(std::abs((w2.total_cost_ms - w1.total_cost_ms) - prompt_delta) < 1e-9 * (1.0 + w2.total_cost_ms));
    CHECK(std::abs((w2.exec_ms - w1.exec_ms) - prompt_delta) < 1e-9 * (1.0 + w2.exec_ms));
    const UnifiedPlan w1_again = wide(q1_again);
    CHECK(w1_again.ok && w1_again.cache_hit && w1_again.total_cost_ms == w1.total_cost_ms);

    // No hosted cache: the quote is no price, so neither plan nor cache entry moves with it.
    const Geometry pa = hosted(24000000, 2400000, KvHome::paged);
    const Geometry pb = hosted(48000000, 4800000, KvHome::paged);
    const UnifiedPlan a = steady(pa);
    const uint64_t hits = h.planner.decode_layout_cache_hits();
    const UnifiedPlan b = steady(pb);
    CHECK(a.ok && b.ok && h.planner.decode_layout_cache_hits() == hits + 1 && b.exec_ms == a.exec_ms);
  }

  // Through the loop: a session rebound to its layout under a fresher quote binds and publishes nothing (the
  // allocator's walk and bound state are the layout's), and its rounds are priced by the fresh quote.
  {
    Harness h;
    UnifiedExecutionLoop loop;
    loop.bind(h.ctx(), binding(q1));
    CHECK(loop.prepare_step(prompt(kPrompt, 0)).ok && loop.prepare_step(round_at(kPrompt)).ok);
    const PreparedStep r0 = loop.prepare_step(round_at(kPrompt + 1));  // steady: decode layout under q1
    CHECK(r0.ok && r0.allocated.already_active);
    const int calls = h.mock.calls;
    const uint64_t ares = h.alloc.kv_geometry_resolutions(), misses = h.planner.decode_layout_cache_misses();
    loop.bind(h.ctx(), binding(q2));
    const PreparedStep r = loop.prepare_step(round_at(kPrompt + 2));
    CHECK(r.ok && r.allocated.already_active && h.mock.calls == calls);  // no rebind, no publish
    CHECK(h.alloc.kv_geometry_resolutions() == ares + 1);                // the new pointer, to the same layout
    CHECK(h.planner.decode_layout_cache_misses() == misses + 1);                  // decode layout priced again under q2
    CHECK(r.plan.exec_ms > r0.plan.exec_ms + 0.5);                       // + 1 ms a round on the link
    CHECK(loop.prepare_step(round_at(kPrompt + 3)).allocated.already_active && h.mock.calls == calls);
    CHECK(h.model.log.refused == 0);
  }
}

}  // namespace

int main() {
  test_interner_identity();
  test_steady_rounds_carry_session_geometry(/*with_tree=*/true);
  test_steady_rounds_carry_session_geometry(/*with_tree=*/false);
  test_treeless_requests_carry_geometry();
  test_rebalance_carries_session_geometry();
  test_same_session_id_other_geometries_isolated();
  test_rebind_and_rebuild();
  test_phase_changes_and_narrowed_pass();
  test_seed_keys_by_geometry();
  test_explicit_geometry_not_overwritten();
  test_paged_kv_off_never_tries_indexed();
  test_refusal_is_rejected();
  test_short_session_helper_mapping();
  test_short_session_loop_prefill_decode_rebalance();
  test_short_session_reused_longer_capacity();
  test_short_session_off_label_and_static();
  test_treeless_load_seeds_owner_caches();
  test_hosted_quote_is_price_not_identity();
  std::printf("kv_geometry_identity_test: %d checks, %d failures\n", g_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}
