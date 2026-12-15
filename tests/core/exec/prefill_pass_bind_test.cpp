// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// UnifiedExecutionLoop::prepare_step with a prompt's pass list (WorkBatch::prefill_passes): the solve's real first pass
// is bound, once, before any wider shape; the split is refused before anything binds; a later pass runs the same
// split; seq_limits are read once, before the solve, and the solve and the bind share them; another publish makes the
// schedule recompute the whole remaining prompt (pure CPU, mock backend, no CUDA).
#include <algorithm>
#include <cstdio>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/execution_loop.h"
#include "core/exec/plan_allocator.h"
#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/prefill_passes.h"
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
    std::fprintf(stderr, "FAIL prefill_pass_bind_test.cpp:%d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl(!!(expr), #expr, __LINE__)

constexpr uint64_t kMiB = 1ull << 20;
constexpr int kExperts = 4;

// One layer (dense + 4 experts), embed/head, one visit's K/V and the row results.
ResourceManifest tiny_manifest(const ManifestRequest& req) {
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
    s.uses.push_back(StepUse{kv, 0, m.objects[size_t(kv)].bytes,
                             req.pos_begin > 0 ? Access::read_write : Access::write, uint64_t(rows) * 1024ull});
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
  TinyModel() {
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
  bool kv_fp8_by_default() const override { return true; }
  std::vector<flyx_node> prefill_program() const override { return {}; }
  std::vector<flyx_node> round_program(int, int, bool) const override { return {}; }
  const ModuleNode* model_tree() const override { return &tree_; }
  ResourceManifest resource_manifest(const ManifestRequest& req) const override { return tiny_manifest(req); }
  GeneratedManifest generate_tree_manifest(const ManifestRequest& req, const ManifestGenOptions& = {},
                                           const TreePlacementSpec* = nullptr) const override {
    GeneratedManifest gm;
    gm.manifest = tiny_manifest(req);
    return gm;
  }

 private:
  flyx_model_desc desc_{};
  ModuleNode tree_;
};

struct MockBackend {
  int calls = 0;
  std::vector<uint32_t> phases;
};

int mock_reserve(flyx_bmodel*, const flyx_res_layout*) { return 0; }
int mock_place(flyx_bmodel*, const flyx_res_layout*) { return 0; }
int mock_clear(flyx_bmodel*) { return 0; }
int mock_enter_prefill(flyx_bmodel* bm, const flyx_res_pass_plan* plan) {
  auto* mock = reinterpret_cast<MockBackend*>(bm);
  ++mock->calls;
  mock->phases.push_back(plan ? 0u : 99u);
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
  TinyModel model;
  HardwareSpeeds speeds = test_speeds();
  UnifiedPlanner planner;
  PlanAllocator alloc;
  MockBackend mock;
  flyx_backend_api api{};
  UnifiedExecutionLoop loop;
  static constexpr int64_t kCtx = 16384;

  Fixture() {
    api.abi_version = FLYX_BACKEND_ABI_VERSION;
    api.struct_size = sizeof(flyx_backend_api);
    api.reserve_resources = mock_reserve;
    api.place_weights = mock_place;
    api.enter_prefill = mock_enter_prefill;
    api.enter_decode = mock_enter_decode;
    api.clear_resources = mock_clear;
    api.last_error = mock_last_error;
    LoopContext ctx;
    ctx.api = &api;
    ctx.bmodel = reinterpret_cast<flyx_bmodel*>(&mock);
    ctx.model = &model;
    ctx.planner = &planner;
    ctx.allocator = &alloc;
    ctx.speeds = &speeds;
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
  CHECK(!f.loop.prepare_prefill_pass(f.prompt(101, 101 + p.rows), prep.plan, p).ok);
  CHECK(f.mock.calls == calls);
  const auto second = f.loop.prepare_prefill_pass(f.prompt(100, 100 + p.rows), prep.plan, p);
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

// ABI 125: prefill_prefetch is optional (nullptr works seamlessly) and exact ABI 125 version/size is enforced.
void test_abi125_optional_prefill_prefetch() {
  Fixture f;
  CHECK(FLYX_BACKEND_ABI_VERSION == 125u);
  CHECK(f.api.prefill_prefetch == nullptr);
  CHECK(flyx_backend_abi_compatible(&f.api) != 0);

  // Older ABI version (124u) is rejected (latest-only contract, no version windows).
  flyx_backend_api old_api = f.api;
  old_api.abi_version = 124u;
  CHECK(flyx_backend_abi_compatible(&old_api) == 0);

  // Wiring prefill_prefetch keeps full compatibility and prepare_step works identically with or without it.
  static int prefetch_calls = 0;
  prefetch_calls = 0;
  f.api.prefill_prefetch = [](flyx_seq*, int32_t, const int32_t*, int32_t, const int32_t*, int32_t) {
    ++prefetch_calls;
  };
  CHECK(flyx_backend_abi_compatible(&f.api) != 0);
  const PreparedStep prep = f.loop.prepare_step(f.prompt(0, 300));
  CHECK(prep.ok && f.mock.calls == 1 && prefetch_calls == 0);  // loop itself never invokes prefill_prefetch
}

}  // namespace

int main() {
  test_narrow_first_pass_binds_once();
  test_plan_width_first_pass_keeps_plan_shape();
  test_refused_before_bind_and_lazy_limits();
  test_limits_frozen_before_solve();
  test_epoch_recompute_from_position();
  test_abi125_optional_prefill_prefetch();
  std::printf("prefill_pass_bind_test: %d checks, %d failures\n", g_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}
