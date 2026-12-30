// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// UnifiedExecutionLoop::prepare_step with a prompt's pass list (WorkBatch::prefill_passes): the solve's real first pass
// is bound, once, before any wider shape; the split is refused before anything binds; a later pass runs the same
// split; seq_limits are read once, before the solve, and the solve and the bind share them; another publish makes the
// schedule recompute the whole remaining prompt; a prompt whose K/V stays on the device binds the passes of its split's
// width on the last of them, sharing a bind that holds what every one reads, unless the live budget does not hold that
// bind or the plan keeps K/V off the device (the reason is told once), whatever state the session keeps in its own
// memory; a pass compiled ahead, while the pass before it runs, binds what it binds compiled at its prepare, and that
// compile is joined by the time a throw leaves the pass before it (pure CPU, mock backend, no CUDA).
#include <algorithm>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/execution_loop.h"
#include "core/exec/plan_allocator.h"
#include "core/interfaces/drafter_kv.h"
#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/unified_planner.h"
#include "flyx/backend_abi.h"
#include "tests/common/abi_recorder.h"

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
    std::fprintf(stderr, "FAIL prefill_pass_bind_test.cpp:%d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl(!!(expr), #expr, __LINE__)

constexpr uint64_t kMiB = 1ull << 20;
constexpr int kExperts = 4;
constexpr int64_t kWindow = 600;

// What the layer's K/V use spans: the whole object; a global cache's (the positions written so far and its own rows);
// or a sliding window's (kWindow positions before its first row on, or before its prompt's first in a bind the
// prompt's passes share, as KvCache::valid_spans reads ManifestRequest::prompt_begin).
enum class KvSpans { whole, global, window };

constexpr uint64_t kRingBytes = 1 * kMiB;

// One layer (dense + 4 experts), embed/head, one visit's K/V (1 KiB a position) and the row results; with
// `session_ring` also a sliding drafter's cache the session keeps in its own memory, which no plan places.
ResourceManifest tiny_manifest(const ManifestRequest& req, KvSpans kv_spans = KvSpans::whole,
                               bool session_ring = false) {
  ResourceManifest m;
  m.visits = 1;
  const int rows = std::max(req.rows, 1);
  const int64_t ctx = std::max<int64_t>(req.context, req.pos_begin + rows);
  auto add = [&](const char* name, ObjectKind kind, ObjectOwner owner, uint64_t bytes, int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    o.scope = default_object_scope(kind);
    o.session_id = o.scope == ObjectScope::session ? req.session_id : 0;
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact;
    if (kind == ObjectKind::expert_group) {
      o.expert_first = uint32_t(part);
      o.expert_count = 1;
    }
    return m.add_object(std::move(o));
  };
  const int embed = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 4 * kMiB);
  const int dense = add("L0.dense", ObjectKind::dense_weights, {OwnerKind::layer, 0}, 4 * kMiB);
  int exp[kExperts];
  for (int e = 0; e < kExperts; ++e) exp[e] = add("L0.exp", ObjectKind::expert_group, {OwnerKind::layer, 0}, 8 * kMiB, e);
  const int head = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 4 * kMiB);
  const int kv = add("V0.kv", ObjectKind::kv_exact, {OwnerKind::visit, 0}, uint64_t(ctx) * 1024ull);
  const int rws = add("rows", ObjectKind::row_result, {OwnerKind::region, 0}, uint64_t(rows) * 8192ull);
  const uint64_t rb = m.objects[size_t(rws)].bytes;
  const int ring = session_ring ? add("drafter K", ObjectKind::kv_exact, {OwnerKind::model, 0}, kRingBytes,
                                      drafter_kv_part(0, 0))
                                : -1;
  {
    ResourceStep s;
    s.kind = StepKind::embed;
    s.name = "embed";
    s.rows = rows;
    s.uses.push_back(StepUse{embed, 0, 4 * kMiB, Access::read});
    s.uses.push_back(StepUse{rws, 0, rb, Access::write, rb});
    m.steps.push_back(std::move(s));
  }
  {
    ResourceStep s;
    s.kind = StepKind::layer;
    s.name = "v0";
    s.visit = 0;
    s.physical_layer = 0;
    s.rows = rows;
    s.uses.push_back(StepUse{rws, 0, rb, Access::read_write, rb});
    s.uses.push_back(StepUse{dense, 0, 4 * kMiB, Access::read});
    if (kv_spans != KvSpans::whole) {
      const int64_t first_read = req.prompt_begin >= 0 ? std::min(req.pos_begin, req.prompt_begin) : req.pos_begin;
      const int64_t read_lo = kv_spans == KvSpans::window ? std::max<int64_t>(0, first_read - kWindow + 1) : 0;
      StepUse u{kv, 0, uint64_t(req.pos_begin + rows - read_lo) * 1024ull, Access::read_write,
                uint64_t(rows) * 1024ull};
      u.offset = uint64_t(read_lo) * 1024ull;
      u.write_offset = uint64_t(req.pos_begin) * 1024ull;
      s.uses.push_back(u);
    } else {
      s.uses.push_back(StepUse{kv, 0, m.objects[size_t(kv)].bytes,
                               req.pos_begin > 0 ? Access::read_write : Access::write, uint64_t(rows) * 1024ull});
    }
    if (ring >= 0) s.uses.push_back(StepUse{ring, 0, kRingBytes, Access::read_write, kRingBytes});
    for (int e = 0; e < kExperts; ++e) s.uses.push_back(StepUse{exp[e], 0, 8 * kMiB, Access::read});
    m.steps.push_back(std::move(s));
  }
  {
    ResourceStep s;
    s.kind = StepKind::head;
    s.name = "head";
    s.rows = 1;
    s.uses.push_back(StepUse{rws, 0, rb, Access::read});
    s.uses.push_back(StepUse{head, 0, 4 * kMiB, Access::read});
    m.steps.push_back(std::move(s));
  }
  return m;
}

class TinyModel final : public Model {
 public:
  explicit TinyModel(KvSpans kv_spans = KvSpans::whole, bool session_ring = false)
      : kv_spans_(kv_spans), session_ring_(session_ring) {
    tree_.name = "tiny_moe";
    tree_.kind = ModuleKind::model;
    ModuleNode reg;
    reg.name = "core_region";
    reg.kind = ModuleKind::region;
    tree_.children.push_back(std::move(reg));
  }
  const flyx_model_desc& desc() const override { return desc_; }
  int drafters() const override { return 0; }
  const char* drafter_name(int) const override { return "none"; }
  const char* drafter() const override { return "none"; }
  std::vector<int> draft_widths(int) const override { return {}; }
  int block_drafts(int) const override { return 0; }
  int trained_ctx() const override { return 32768; }
  kv_storage::KvFormat default_kv_format() const override { return kv_storage::KvFormat::fp8; }
  std::vector<flyx_node> prefill_program() const override { return {}; }
  std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
  const ModuleNode* model_tree() const override { return &tree_; }
  ResourceManifest resource_manifest(const ManifestRequest& req) const override {
    return tiny_manifest(req, kv_spans_, session_ring_);
  }
  GeneratedManifest generate_tree_manifest(const ManifestRequest& req, const ManifestGenOptions& = {}) const override {
    GeneratedManifest gm;
    gm.manifest = tiny_manifest(req, kv_spans_, session_ring_);
    return gm;
  }

 private:
  KvSpans kv_spans_ = KvSpans::whole;
  bool session_ring_ = false;
  flyx_model_desc desc_{};
  ModuleNode tree_;
};

// A range of the K/V object's bytes.
struct KvRange {
  uint64_t begin = UINT64_MAX;
  uint64_t end = 0;
  bool holds(const KvRange& r) const { return begin <= r.begin && r.end <= end; }
};

struct MockBackend {
  int calls = 0;
  std::vector<uint32_t> phases;
  std::vector<KvRange> prefill_kv;  // each prefill publish: the K/V it holds on the device
  std::vector<std::string> prefill_plans;  // each prefill publish: its plan (abi_recorder's pass_plan) and budget
};

int mock_reserve(flyx_bmodel*, const flyx_res_layout*) { return 0; }
int mock_place(flyx_bmodel*, const flyx_res_layout*) { return 0; }
int mock_enter_prefill(flyx_bmodel* bm, const flyx_res_pass_plan* plan) {
  auto* mock = reinterpret_cast<MockBackend*>(bm);
  ++mock->calls;
  mock->phases.push_back(plan ? 0u : 99u);
  KvRange kv;
  for (uint32_t i = 0; plan && i < plan->n_resident_spans; ++i) {
    const flyx_res_piece& sp = plan->resident_spans[i];
    for (uint32_t o = 0; o < plan->n_objects; ++o) {
      if (plan->objects[o].id == sp.object && plan->objects[o].kind == FLYX_RES_OBJ_KV_EXACT) {
        kv.begin = std::min(kv.begin, sp.offset);
        kv.end = std::max(kv.end, sp.offset + sp.bytes);
      }
    }
  }
  mock->prefill_kv.push_back(kv);
  mock->prefill_plans.push_back(flyx::test::abi_detail::pass_plan(plan) + " budget=" +
                                 std::to_string(plan ? plan->device_budget_bytes : 0));
  return 0;
}
int mock_enter_decode(flyx_bmodel* bm, const flyx_res_pass_plan* plan) {
  auto* mock = reinterpret_cast<MockBackend*>(bm);
  ++mock->calls;
  mock->phases.push_back(plan ? 1u : 99u);
  return 0;
}

const char* mock_last_error() { return "mock"; }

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

struct Fixture {
  explicit Fixture(KvSpans kv_spans = KvSpans::whole, bool session_ring = false) : model(kv_spans, session_ring) {
    init();
  }
  TinyModel model;
  HardwareSpeeds speeds = test_speeds();
  UnifiedPlanner planner;
  PlanAllocator alloc;
  MockBackend mock;
  flyx_backend_api api{};
  PublishOverhead publish;
  PromptTouchTable touch;
  UnifiedExecutionLoop loop;
  static constexpr int64_t kCtx = 16384;

  void init() {
    api.abi_version = FLYX_BACKEND_ABI_VERSION;
    api.struct_size = sizeof(flyx_backend_api);
    api.reserve_resources = mock_reserve;
    api.place_weights = mock_place;
    api.enter_prefill = mock_enter_prefill;
    api.enter_decode = mock_enter_decode;
    api.last_error = mock_last_error;
    LoopContext ctx;
    ctx.api = &api;
    ctx.bmodel = reinterpret_cast<flyx_bmodel*>(&mock);
    ctx.model = &model;
    ctx.planner = &planner;
    ctx.allocator = &alloc;
    ctx.speeds = &speeds;
    ctx.publish_overhead = &publish;
    ctx.prompt_touch = &touch;
    ctx.model_name = "tiny_moe";
    ctx.snapshot_state = [](const WorkBatch&) {
      RuntimeStateSnapshot st;
      st.budgets.device_bytes = 4096 * kMiB;
      st.budgets.pinned_bytes = 4096 * kMiB;
      st.budgets.ram_bytes = 8192 * kMiB;
      st.max_prefill_rows = 8192;
      st.min_shape_rows = 512;
      return st;
    };
    SessionBinding sb;
    sb.session_id = 3;
    sb.context_cap = kCtx;
    loop.bind(ctx, sb);
  }

  WorkBatch prompt(int64_t pos, int64_t n) const {
    WorkBatch w;
    w.rows = int(n - pos);
    w.pos_begin = pos;
    w.max_ctx = kCtx;
    w.session_id = 3;
    return w;
  }
};

// A first pass ending at a cut (100 rows, narrower than any shape the planner may pick): bound alone, one publish.
void test_narrow_first_pass_binds_once() {
  Fixture f;
  WorkBatch w = f.prompt(0, 6000);
  PrefillPassInputs in;
  in.begin = 0;
  in.end = 6000;
  in.base_chunk = 4096;
  in.limits = PrefillPassLimits{INT32_MAX, INT32_MAX};
  CHECK(in.add_cut(100));
  w.prefill_passes = in;
  const PreparedStep prep = f.loop.prepare_step(w);
  if (!prep.ok) std::fprintf(stderr, "  prepare_step: %s\n", prep.error.c_str());
  CHECK(prep.ok);
  CHECK(prep.passes.has_value());
  if (!prep.ok || !prep.passes) return;
  const PrefillPass first = prep.passes->first();
  CHECK(first.pos == 0 && first.rows == 100 && first.narrowed);
  CHECK(f.mock.calls == 1);  // the pass's own shape only: never the plan's width first
  CHECK(prep.bound_shape.rows == 100 && prep.bound_shape.pass_rows == 100);
  CHECK(prep.allocated.shape.rows == 100 && prep.allocated.shape.pass_rows == 100);
  CHECK(prep.plan.shape.rows == 6000);   // the solve for the whole remaining prompt is returned whole
  CHECK(!prep.plan.walk_plan.keep.empty());
  CHECK(prep.passes->planned_pass() == ((prep.plan.shape.pass_rows > 0 && prep.plan.shape.pass_rows < 6000)
                                            ? prep.plan.shape.pass_rows
                                            : 6000));

  // The schedule continues on that split: the next pass is the split's second, at its absolute position.
  PrefillPassSchedule sched;
  sched.begin(*prep.passes);
  PrefillPass p;
  CHECK(sched.next(&p) && p.index == 0 && p.rows == 100);
  sched.epoch = f.alloc.epoch();
  CHECK(sched.serves(100, f.alloc.epoch()));
  CHECK(sched.next(&p) && p.pos == 100);
  const auto* storage = prep.plan.walk_plan.keep.data();
  const auto calls = f.mock.calls;
  // A pass outside the split it is bound on is refused before anything binds.
  PrefillPassInputs short_in = in;
  short_in.end = p.end() - 1;
  PrefillPassInputs late_in = in;
  late_in.begin = p.pos + 1;
  late_in.cut_count = 0;
  PrefillPassSplit short_prompt;
  PrefillPassSplit late_prompt;
  std::string err;
  CHECK(PrefillPassSplit::make(short_in, prep.passes->planned(), {}, &short_prompt, &err) == PrefillSplitStatus::ok);
  CHECK(PrefillPassSplit::make(late_in, prep.passes->planned(), {}, &late_prompt, &err) == PrefillSplitStatus::ok);
  CHECK(!f.loop.prepare_prefill_pass(f.prompt(101, 101 + p.rows), prep.plan, p, *prep.passes).ok);
  CHECK(!f.loop.prepare_prefill_pass(f.prompt(100, 100 + p.rows), prep.plan, p, short_prompt).ok);
  CHECK(!f.loop.prepare_prefill_pass(f.prompt(100, 100 + p.rows), prep.plan, p, late_prompt).ok);
  CHECK(f.mock.calls == calls);
  const auto second = f.loop.prepare_prefill_pass(f.prompt(100, 100 + p.rows), prep.plan, p, *prep.passes);
  CHECK(second.ok && second.shape.rows == p.rows);
  CHECK(prep.plan.walk_plan.keep.data() == storage && prep.plan.shape.rows == 6000);

  // Without the pass list the same solve binds its own shape: the old flow then published the narrowed pass again.
  Fixture g;
  const PreparedStep wide = g.loop.prepare_step(g.prompt(0, 6000));
  CHECK(wide.ok && !wide.passes && wide.bound_shape.rows == wide.plan.shape.rows && g.mock.calls == 1);
}

// A first pass of the plan's own width binds the solve's own shape (as before), and every pass is the split's.
void test_plan_width_first_pass_keeps_plan_shape() {
  Fixture f;
  WorkBatch w = f.prompt(0, 300);  // shorter than any pass the planner picks: one pass of every row
  PrefillPassInputs in;
  in.begin = 0;
  in.end = 300;
  w.prefill_passes = in;
  const PreparedStep prep = f.loop.prepare_step(w);
  CHECK(prep.ok && prep.passes && f.mock.calls == 1);
  if (!prep.ok || !prep.passes) return;
  CHECK(!prep.passes->first().narrowed && prep.passes->first().last && prep.passes->passes() == 1);
  CHECK(prep.bound_shape.rows == prep.plan.shape.rows && prep.bound_shape.pass_rows == prep.plan.shape.pass_rows);
}

// A split that cannot be made is refused before anything binds; seq_limits are read through the reader only when needed.
void test_refused_before_bind_and_lazy_limits() {
  Fixture f;
  // Wider than the base pass, no limits and no reader.
  WorkBatch w = f.prompt(0, 6000);
  PrefillPassInputs in;
  in.begin = 0;
  in.end = 6000;
  in.base_chunk = 16;  // any planned pass is wider: max_rows decides
  w.prefill_passes = in;
  PreparedStep prep = f.loop.prepare_step(w);
  CHECK(!prep.ok && prep.failure == PrepareFailure::rejected && f.mock.calls == 0 && !prep.passes);
  // With a reader: read once, bound once.
  int reads = 0;
  prep = f.loop.prepare_step(w, [&] {
    ++reads;
    return PrefillPassLimits{1000, INT32_MAX};
  });
  CHECK(prep.ok && reads == 1 && f.mock.calls == 1);
  if (prep.ok && prep.passes) CHECK(prep.passes->width() <= 1000 && prep.bound_shape.rows <= 1000);
  // Inputs that do not describe the work.
  WorkBatch bad = f.prompt(64, 6000);
  in.begin = 0;
  bad.prefill_passes = in;
  const int calls = f.mock.calls;
  prep = f.loop.prepare_step(bad, [] { return PrefillPassLimits{INT32_MAX, INT32_MAX}; });
  CHECK(!prep.ok && prep.failure == PrepareFailure::rejected && f.mock.calls == calls);
  // A decode round ignores a pass list and builds nothing for it.
  WorkBatch dec = f.prompt(6000, 6001);
  dec.is_decode_round = true;
  dec.prefill_passes = in;
  prep = f.loop.prepare_step(dec);
  CHECK(!prep.passes);
}

// seq_limits a prompt's split may read are read once, before the solve, and the solve and the bind both use them:
// the reader runs before any shape is priced, the bound split holds its answer, and the planner's wide cache (which
// stores a plan only when its split is fixed by the work's inputs) serves it again.  Inputs no split could read them
// for read nothing; limits the inputs carry are never read again; a decode round and refused rows read nothing.
void test_limits_frozen_before_solve() {
  Fixture f;
  int budget_queries = 0;
  {
    LoopContext ctx = f.loop.context();
    ctx.budget_for_shape = [&](const HandPlanShape&) -> std::optional<PrefillBudgets> {
      ++budget_queries;
      PrefillBudgets b;
      b.device_bytes = 4096 * kMiB;
      b.pinned_bytes = 4096 * kMiB;
      b.ram_bytes = 8192 * kMiB;
      return b;
    };
    f.loop.bind(ctx, f.loop.bound_model().session);
  }
  int reads = 0;
  int queries_at_read = -1;
  const PrefillPassLimits frozen{1000, 77};
  const PrefillPassLimitsReader reader = [&] {
    ++reads;
    queries_at_read = budget_queries;
    return frozen;
  };

  // Wider than the base pass: read before pricing, bound with the same answer.
  WorkBatch w = f.prompt(0, 6000);
  PrefillPassInputs in;
  in.begin = 0;
  in.end = 6000;
  in.base_chunk = 16;
  w.prefill_passes = in;
  const PreparedStep prep = f.loop.prepare_step(w, reader);
  if (!prep.ok) std::fprintf(stderr, "  prepare_step: %s\n", prep.error.c_str());
  CHECK(prep.ok && prep.passes);
  CHECK(reads == 1 && queries_at_read == 0 && budget_queries > 0);
  if (prep.ok && prep.passes) {
    const std::optional<PrefillPassLimits>& bound = prep.passes->inputs().limits;
    CHECK(bound && bound->max_rows == frozen.max_rows && bound->max_snap_lag == frozen.max_snap_lag);
    CHECK(prep.passes->width() <= 1000 && prep.bound_shape.rows <= 1000);
  }
  // The planner was handed the frozen limits: its plan is stored and served again (one read per step).  Without them
  // the split would need a live read at the bind and the plan is never stored.
  const uint64_t hits0 = f.planner.wide_cache_hits();
  for (int i = 0; i < 4 && f.planner.wide_cache_hits() == hits0; ++i) CHECK(f.loop.prepare_step(w, reader).ok);
  CHECK(f.planner.wide_cache_hits() > hits0);
  CHECK(reads == int(f.loop.steps_planned()));

  // Nothing a split could read them for: no read.
  const int r0 = reads;
  WorkBatch narrow = f.prompt(0, 6000);
  PrefillPassInputs nin;
  nin.begin = 0;
  nin.end = 6000;
  nin.base_chunk = 8192;  // no pass is wider than the base pass
  nin.align = 64;
  CHECK(nin.add_cut(100));  // unaligned, no prefill_snapshot: never kept inside a pass
  narrow.prefill_passes = nin;
  PreparedStep np = f.loop.prepare_step(narrow, reader);
  CHECK(np.ok && reads == r0);
  // An aligned cut the backend may keep inside a pass: read once.
  PrefillPassInputs ain = nin;
  ain.cut_count = 0;
  CHECK(ain.add_cut(128));
  narrow.prefill_passes = ain;
  np = f.loop.prepare_step(narrow, reader);
  CHECK(np.ok && reads == r0 + 1);
  if (np.ok && np.passes) CHECK(np.passes->inputs().limits && np.passes->inputs().limits->max_snap_lag == 77);
  // Limits already in the inputs: never read again.
  PrefillPassInputs lin = in;
  lin.limits = PrefillPassLimits{2000, 0};
  w.prefill_passes = lin;
  np = f.loop.prepare_step(w, reader);
  CHECK(np.ok && reads == r0 + 1);
  if (np.ok && np.passes) CHECK(np.passes->inputs().limits->max_rows == 2000);

  // A decode round reads nothing and builds no split.
  const uint64_t planned = f.loop.steps_planned();
  WorkBatch dec = f.prompt(6000, 6001);
  dec.is_decode_round = true;
  dec.prefill_passes = in;
  np = f.loop.prepare_step(dec, reader);
  CHECK(reads == r0 + 1 && !np.passes);
  // Rows the inputs do not describe (or none): refused before any read, solve or bind.
  const int calls = f.mock.calls;
  const uint64_t planned_after_decode = f.loop.steps_planned();
  CHECK(planned_after_decode == planned + 1);
  WorkBatch bad = f.prompt(64, 6000);
  bad.prefill_passes = in;  // begins at 0
  np = f.loop.prepare_step(bad, reader);
  CHECK(!np.ok && np.failure == PrepareFailure::rejected && !np.passes);
  WorkBatch none = f.prompt(0, 0);
  PrefillPassInputs zin;
  zin.base_chunk = 16;
  none.prefill_passes = zin;
  np = f.loop.prepare_step(none, reader);
  CHECK(!np.ok && np.failure == PrepareFailure::rejected);
  CHECK(reads == r0 + 1 && f.mock.calls == calls && f.loop.steps_planned() == planned_after_decode);
}

// Another publish between passes (epoch): the schedule no longer serves; the whole remaining prompt is solved again from
// the prefill's position and its split starts there.
void test_epoch_recompute_from_position() {
  Fixture f;
  WorkBatch w = f.prompt(0, 6000);
  PrefillPassInputs in;
  in.begin = 0;
  in.end = 6000;
  in.limits = PrefillPassLimits{INT32_MAX, INT32_MAX};
  CHECK(in.add_cut(100));
  w.prefill_passes = in;
  const PreparedStep prep = f.loop.prepare_step(w);
  CHECK(prep.ok && prep.passes);
  if (!prep.ok || !prep.passes) return;
  PrefillPassSchedule sched;
  sched.begin(*prep.passes);
  PrefillPass p;
  CHECK(sched.next(&p));
  sched.epoch = f.alloc.epoch();
  CHECK(sched.serves(100, f.alloc.epoch()));

  f.alloc.invalidate();  // another session's publish: the bound state the solve was priced against is gone
  CHECK(!sched.serves(100, f.alloc.epoch()));
  sched.clear();
  WorkBatch rest = f.prompt(100, 6000);
  PrefillPassInputs rin;
  rin.begin = 100;
  rin.end = 6000;
  rest.prefill_passes = rin;
  const int calls = f.mock.calls;
  const PreparedStep again = f.loop.prepare_step(rest, [] { return PrefillPassLimits{INT32_MAX, INT32_MAX}; });
  CHECK(again.ok && again.passes && f.mock.calls == calls + 1);
  if (!again.ok || !again.passes) return;
  sched.begin(*again.passes);
  CHECK(sched.next(&p) && p.pos == 100 && p.index == 0);
  int64_t end = p.end();
  while (sched.next(&p)) end = p.end();
  CHECK(end == 6000);
}

// The K/V a pass reads and writes: its window's positions (every one before it without a window) and its own rows.
KvRange pass_reads(const PrefillPass& p, KvSpans kv) {
  const int64_t lo = kv == KvSpans::window ? std::max<int64_t>(0, p.pos - kWindow + 1) : 0;
  return KvRange{uint64_t(lo) * 1024ull, uint64_t(p.end()) * 1024ull};
}

// A prompt whose K/V stays on the device: its passes of the split's width share binds.  The first pass holds what every
// pass of its width reads; every later pass of that width takes the fast path, whichever shape the first was bound under
// (the plan's, of the whole prompt, or its own); the last, narrower pass binds its own manifest.  Every pass runs on a
// bind holding what it reads.  Returns the passes bound after the first; -1 when the prompt did not split as the case
// needs.
int shared_binds(Fixture& f, KvSpans kv, int64_t n, const PrefillPassLimits& limits, bool narrowed_first) {
  WorkBatch w = f.prompt(0, n);
  PrefillPassInputs in;
  in.begin = 0;
  in.end = n;
  in.base_chunk = 16;  // any planned pass is wider: max_rows decides
  w.prefill_passes = in;
  const PreparedStep prep = f.loop.prepare_step(w, [&] { return limits; });
  if (!prep.ok) std::fprintf(stderr, "  prepare_step: %s\n", prep.error.c_str());
  CHECK(prep.ok && prep.passes && f.mock.calls == 1);
  if (!prep.ok || !prep.passes) return -1;
  CHECK(prep.passes->first().narrowed == narrowed_first);
  CHECK(prep.passes->passes() >= 4 && !prep.passes->first().last);
  PrefillPassSchedule sched;
  sched.begin(*prep.passes);
  PrefillPass p;
  int64_t width_end = 0;  // the end of the last pass of the first one's width
  while (sched.next(&p))
    if (p.rows == prep.passes->first().rows) width_end = p.end();
  CHECK(width_end < n);  // the last pass is narrower
  const KvRange shared{0, uint64_t(width_end) * 1024ull};
  CHECK(f.mock.prefill_kv.back().holds(shared));  // what every pass of that width reads, from the first pass on

  sched.begin(*prep.passes);
  CHECK(sched.next(&p) && p.index == 0);
  const uint64_t skips0 = f.alloc.fast_path_skips();
  int bound = 0;
  while (sched.next(&p)) {
    const int calls = f.mock.calls;
    const auto pass = f.loop.prepare_prefill_pass(f.prompt(p.pos, p.end()), prep.plan, p, *prep.passes);
    CHECK(pass.ok);
    const KvRange reads = pass_reads(p, kv);
    CHECK(f.mock.prefill_kv.back().holds(reads));
    if (f.mock.calls == calls) {
      CHECK(pass.already_active);
      continue;
    }
    ++bound;
    CHECK(p.last);
    CHECK(f.mock.prefill_kv.back().begin == reads.begin && f.mock.prefill_kv.back().end == reads.end);
  }
  CHECK(f.alloc.fast_path_skips() == skips0 + uint64_t(prep.passes->passes() - 1 - bound));

  // A pass that is a prompt of its own binds its own manifest: the K/V it reads, no more.
  sched.begin(*prep.passes);
  CHECK(sched.next(&p) && sched.next(&p));
  PrefillPassInputs alone_in = in;
  alone_in.begin = p.pos;
  alone_in.end = p.end();
  alone_in.limits = limits;
  PrefillPassSplit alone;
  std::string err;
  CHECK(PrefillPassSplit::make(alone_in, prep.passes->planned(), {}, &alone, &err) == PrefillSplitStatus::ok);
  CHECK(alone.passes() == 1 && alone.width() == p.rows);
  const auto own = f.loop.prepare_prefill_pass(f.prompt(p.pos, p.end()), prep.plan, p, alone);
  CHECK(own.ok && !own.already_active);
  const KvRange reads = pass_reads(p, kv);
  CHECK(f.mock.prefill_kv.back().begin == reads.begin && f.mock.prefill_kv.back().end == reads.end);
  return bound;
}

void test_prompt_passes_share_binds() {
  {
    // The planner's own passes (pass-major, at most 1024 rows): the first, bound under the whole prompt's shape, is
    // the bind of those after it.
    Fixture f(KvSpans::global);
    LoopContext ctx = f.loop.context();
    ctx.snapshot_state = [base = ctx.snapshot_state](const WorkBatch& w) {
      RuntimeStateSnapshot st = base(w);
      st.max_prefill_rows = 1024;
      st.allow_layer_by_layer = false;
      return st;
    };
    f.loop.bind(ctx, f.loop.bound_model().session);
    CHECK(shared_binds(f, KvSpans::global, 5600, PrefillPassLimits{INT32_MAX, INT32_MAX},
                           /*narrowed_first=*/false) == 1);
  }
  {
    // The backend's max_rows narrows every pass: the first binds its own shape, which the later passes share.
    Fixture f(KvSpans::global);
    CHECK(shared_binds(f, KvSpans::global, 5600, PrefillPassLimits{1000, INT32_MAX}, /*narrowed_first=*/true) == 1);
  }
  {
    // A sliding window: the shared bind holds the window before the prompt's first row on, which the prompt's last
    // pass alone does not read.
    Fixture f(KvSpans::window);
    CHECK(shared_binds(f, KvSpans::window, 5600, PrefillPassLimits{1000, INT32_MAX}, /*narrowed_first=*/true) == 1);
  }
}

// What a prompt's passes bind on a card of `device_mib`, after a decode round where `decode_first`: the passes, those
// bound after the first, the K/V the first holds, and whether every pass bound held exactly the K/V it reads (its own
// manifest).
struct BindsAfterDecode {
  int passes = 0;
  int bound = 0;
  KvRange first;
  int64_t width_end = 0;  // the end of the last pass of the split's width
  bool own_manifests = true;
  std::vector<std::string> refusals;  // why a shared bind was refused, by the passes that tried one
  std::vector<std::string> plans;  // every prefill publish's plan and budget
  uint64_t compiles = 0;        // the allocator's compile cache misses
  uint64_t ahead_hits = 0;
  int thrown = 0;      // Ahead::thrown: the passes that threw while the next pass's bind compiled ahead
  bool joined = true;  // and each of those compiles was joined by the time its throw left the pass
};

// How each pass after the first is prepared: alone, or compiled ahead while the pass before it would run, under the
// budgets its prepare sees, (other_budget) under a device budget a MiB larger, or (thrown) under its prepare's budgets
// while the pass before it throws.
enum class Ahead { none, same_budget, other_budget, thrown };

// What changes after a prompt's first pass is bound.
struct AfterFirstPass {
  uint64_t second_pass_mib = 0;  // the live device budget while the second pass is compiled and prepared (0: the same)
  bool kv_off_device = false;    // the passes after the first run a plan that streams the K/V
};

BindsAfterDecode binds_after_decode(uint64_t device_mib, bool decode_first = true, Ahead ahead = Ahead::none,
                                    bool session_ring = false, AfterFirstPass after = {}) {
  Fixture f(KvSpans::global, session_ring);
  LoopContext ctx = f.loop.context();
  ctx.snapshot_state = [base = ctx.snapshot_state, device_mib](const WorkBatch& w) {
    RuntimeStateSnapshot st = base(w);
    st.budgets.device_bytes = device_mib * kMiB;
    return st;
  };
  auto compiling_ahead = std::make_shared<bool>(false);
  auto live_mib = std::make_shared<uint64_t>(device_mib);
  ctx.budget_for_shape = [live_mib, compiling_ahead,
                          ahead](const HandPlanShape&) -> std::optional<PrefillBudgets> {
    PrefillBudgets b;
    b.device_bytes = (*live_mib + (*compiling_ahead && ahead == Ahead::other_budget ? 1 : 0)) * kMiB;
    b.pinned_bytes = 4096 * kMiB;
    b.ram_bytes = 8192 * kMiB;
    return b;
  };
  f.loop.bind(ctx, f.loop.bound_model().session);
  BindsAfterDecode out;
  WorkBatch dec = f.prompt(64, 65);
  dec.is_decode_round = true;
  if (decode_first) {
    const PreparedStep round = f.loop.prepare_step(dec);
    CHECK(round.ok && f.mock.phases.back() == 1u);
  }

  const int64_t n = 5600;
  WorkBatch w = f.prompt(0, n);
  PrefillPassInputs in;
  in.begin = 0;
  in.end = n;
  in.base_chunk = 16;
  w.prefill_passes = in;
  const PreparedStep prep = f.loop.prepare_step(w, [] { return PrefillPassLimits{1000, INT32_MAX}; });
  if (!prep.ok) std::fprintf(stderr, "  prepare_step: %s\n", prep.error.c_str());
  CHECK(prep.ok && prep.passes);
  if (!prep.ok || !prep.passes) return out;
  out.passes = prep.passes->passes();
  const auto note_refusal = [&](const std::string& why) {
    if (!why.empty()) out.refusals.push_back(why);
  };
  note_refusal(prep.allocated.shared_bind_refusal);
  out.first = f.mock.prefill_kv.back();
  UnifiedPlan later = prep.plan;
  if (after.kv_off_device) {
    CHECK(later.manifest != nullptr);
    if (!later.manifest) return out;
    for (const ResourceObject& o : later.manifest->objects)
      if (o.kind == ObjectKind::kv_exact) later.walk_plan.keep[size_t(o.id)] = Keep::streamed;
    later.layout_hash ^= 1;  // another layout than the first pass's
  }
  PrefillPassSchedule sched;
  sched.begin(*prep.passes);
  PrefillPass p;
  CHECK(sched.next(&p));
  out.own_manifests = out.first.begin == pass_reads(p, KvSpans::global).begin &&
                      out.first.end == pass_reads(p, KvSpans::global).end;
  for (PrefillPassSchedule all = sched; all.next(&p);)
    if (p.rows == prep.passes->width()) out.width_end = p.end();
  // As the generation does: the next pass's compile starts before this one runs and is joined as the pass ends, before
  // the next prepare; with Ahead::thrown the pass ends by a throw while that compile is not yet joined.
  const auto compile_next = [&] {
    PrefillPassSchedule peek = sched;
    PrefillPass next;
    if (ahead == Ahead::none || !peek.next(&next)) return;
    try {
      *compiling_ahead = true;
      const PlanAllocator::CompilingAhead compiling =
          f.loop.compile_prefill_pass_ahead(f.prompt(next.pos, next.end()), later, next, *prep.passes);
      *compiling_ahead = false;
      if (ahead == Ahead::thrown && !f.alloc.ahead_joined()) throw std::runtime_error("the pass threw");
    } catch (const std::runtime_error&) {
      ++out.thrown;
      out.joined = out.joined && f.alloc.ahead_joined();
    }
  };
  const uint64_t misses0 = f.alloc.compile_cache_misses();
  if (after.second_pass_mib) *live_mib = after.second_pass_mib;
  compile_next();
  while (sched.next(&p)) {
    const int calls = f.mock.calls;
    const auto pass = f.loop.prepare_prefill_pass(f.prompt(p.pos, p.end()), later, p, *prep.passes);
    *live_mib = device_mib;
    if (!pass.ok) std::fprintf(stderr, "  pass %d: %s\n", int(p.index), pass.error.c_str());
    CHECK(pass.ok);
    note_refusal(pass.shared_bind_refusal);
    compile_next();
    const KvRange reads = pass_reads(p, KvSpans::global);
    if (f.mock.calls != calls) ++out.bound;
    if (after.kv_off_device) {
      CHECK(f.mock.prefill_kv.back().end == 0);  // none of it resident
      continue;
    }
    CHECK(f.mock.prefill_kv.back().holds(reads));
    if (f.mock.calls == calls) continue;
    out.own_manifests = out.own_manifests && f.mock.prefill_kv.back().begin == reads.begin &&
                        f.mock.prefill_kv.back().end == reads.end;
  }
  out.plans = f.mock.prefill_plans;
  out.compiles = f.alloc.compile_cache_misses() - misses0;
  out.ahead_hits = f.alloc.ahead_hits();
  return out;
}

// The first pass holds the K/V of every pass of the split's width, with a decode's pool before it or none, on a tight
// card (that pool gives way once) as on a roomy one; only the last, narrower pass binds again.
void test_shared_bind_on_a_tight_card() {
  for (const BindsAfterDecode& shared :
       {binds_after_decode(40), binds_after_decode(40, /*decode_first=*/false), binds_after_decode(64)}) {
    CHECK(shared.passes >= 4 && !shared.own_manifests && shared.bound == 1);
    CHECK(shared.first.begin == 0 && shared.first.end == uint64_t(shared.width_end) * 1024ull);
    CHECK(shared.refusals.empty());
  }
}

// Where the live budget no longer holds the shared bind, or the plan keeps the K/V off the device, the passes left bind
// their own manifests, and the reason is told once a prompt, by the pass that found it, compiled ahead or not.  K/V off
// the device refuses the shared bind in its compile: made ahead, that refusal and the pass's own bind are both handed
// to its prepare.  The budget refuses the bind in place when the pass is prepared: nothing is compiled ahead for that
// pass, whose own bind its prepare compiles, and the passes after it take theirs from ahead.
void test_refused_shared_bind() {
  const AfterFirstPass shrunk{.second_pass_mib = 38};
  const AfterFirstPass kv_off{.kv_off_device = true};
  for (const AfterFirstPass& after : {shrunk, kv_off}) {
    const BindsAfterDecode alone = binds_after_decode(40, true, Ahead::none, false, after);
    CHECK(alone.passes >= 4 && alone.bound == alone.passes - 1 && alone.ahead_hits == 0);
    CHECK(alone.refusals.size() == 1);
    CHECK(alone.compiles == uint64_t(alone.bound + (after.kv_off_device ? 1 : 0)));  // and the shared bind refused
    const uint64_t taken = after.kv_off_device ? alone.compiles : alone.compiles - 1;
    if (!alone.refusals.empty())
      CHECK((alone.refusals[0].find("off the device") != std::string::npos) == after.kv_off_device);
    for (const Ahead mode : {Ahead::same_budget, Ahead::other_budget, Ahead::thrown}) {
      const BindsAfterDecode run = binds_after_decode(40, true, mode, false, after);
      CHECK(run.plans == alone.plans && run.bound == alone.bound && run.compiles == alone.compiles);
      CHECK(run.refusals == alone.refusals);
      CHECK(run.ahead_hits == (mode == Ahead::other_budget ? 0 : taken));
      if (mode == Ahead::thrown) CHECK(run.thrown >= 1 && run.joined);
    }
  }
}

// State the session keeps in its own memory (a sliding drafter's ring) is where it is under every plan: the passes
// share a bind as they do without it.
void test_session_held_state_shares_binds() {
  const BindsAfterDecode without = binds_after_decode(64);
  const BindsAfterDecode ring = binds_after_decode(64, /*decode_first=*/true, Ahead::none, /*session_ring=*/true);
  CHECK(ring.passes == without.passes && ring.bound == without.bound);
  CHECK(!ring.own_manifests && ring.refusals.empty());
  CHECK(ring.first.begin == without.first.begin && ring.first.end == without.first.end);
}

// A pass compiled ahead binds exactly what its prepare compiles alone: every publish the same plan, the same compiles.
// Each compile is taken from the one made ahead where the budgets it was made under are the prepare's, and none where
// they are not (a device budget a MiB larger).  Where the pass before it throws, the compile made ahead is joined by
// the time the throw leaves that pass, and the pass after it still takes it.
void test_compile_ahead_binds_the_same() {
  for (const uint64_t device_mib : {40ull, 64ull}) {
    const BindsAfterDecode alone = binds_after_decode(device_mib);
    const BindsAfterDecode ahead = binds_after_decode(device_mib, true, Ahead::same_budget);
    const BindsAfterDecode other = binds_after_decode(device_mib, true, Ahead::other_budget);
    const BindsAfterDecode thrown = binds_after_decode(device_mib, true, Ahead::thrown);
    CHECK(alone.bound >= 1 && alone.compiles >= uint64_t(alone.bound) && alone.ahead_hits == 0);
    for (const BindsAfterDecode* run : {&ahead, &other, &thrown}) {
      CHECK(run->plans == alone.plans && run->bound == alone.bound && run->compiles == alone.compiles);
      CHECK(run->own_manifests == alone.own_manifests);
    }
    CHECK(ahead.ahead_hits == ahead.compiles && other.ahead_hits == 0);
    CHECK(thrown.thrown >= 1 && thrown.joined && thrown.ahead_hits == thrown.compiles);
  }
}

// Prefetch is optional. Require the current ABI regardless of which optional hooks are present.
void test_optional_prefetch_inputs() {
  Fixture f;
  CHECK(FLYX_BACKEND_ABI_VERSION == 155u);
  CHECK(f.api.prefetch_inputs == nullptr);
  CHECK(flyx_backend_abi_compatible(&f.api) != 0);

  // Older ABI version is rejected (latest-only contract, no version windows).
  flyx_backend_api old_api = f.api;
  old_api.abi_version = FLYX_BACKEND_ABI_VERSION - 1;
  CHECK(flyx_backend_abi_compatible(&old_api) == 0);

  // Wiring prefetch_inputs keeps full compatibility and prepare_step works identically with or without it.
  static int prefetch_calls = 0;
  prefetch_calls = 0;
  f.api.prefetch_inputs = [](const flyx_bmodel*, const flyx_prefetch_req*) {
    ++prefetch_calls;
  };
  CHECK(flyx_backend_abi_compatible(&f.api) != 0);
  const PreparedStep prep = f.loop.prepare_step(f.prompt(0, 300));
  CHECK(prep.ok && f.mock.calls == 1 && prefetch_calls == 0);  // loop itself never invokes prefetch_inputs
}

}  // namespace

int main() {
  test_narrow_first_pass_binds_once();
  test_plan_width_first_pass_keeps_plan_shape();
  test_refused_before_bind_and_lazy_limits();
  test_limits_frozen_before_solve();
  test_epoch_recompute_from_position();
  test_prompt_passes_share_binds();
  test_shared_bind_on_a_tight_card();
  test_refused_shared_bind();
  test_session_held_state_shares_binds();
  test_compile_ahead_binds_the_same();
  test_optional_prefetch_inputs();
  std::printf("prefill_pass_bind_test: %d checks, %d failures\n", g_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}
