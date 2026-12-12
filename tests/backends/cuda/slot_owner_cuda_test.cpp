// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The per-sequence paged slots' owner on a real PagedRuntime (backends/cuda/runtime/paged/slot_owner.h, pass_hooks.cpp
// build_active_lists): one visit's kv_exact K and V planes, kv_draft copy and recurrent_state window streamed through
// the arena by a published prefill plan.  A pass maps them (binds them in the arena at its layer step) only when they
// are its sequence's: with nobody holding them, a pass of no sequence (a test's synthetic pass) or of a sequence that
// bound them by hand, as before; with an owner, only the owner's; beside a build in flight, or of a sequence built
// beside an owner since freed, never.  Needs a GPU; each case on a fresh runtime.
// The roundtrips below then put real bytes through the publishes a mixed scheduler makes: a phase-1 plan with the
// owner's visit K/V and ShortConv resident, a pure OFF publish (FLYX_PAGED_KV_OFF geometry: no visit object at all)
// while the owner still holds kept state, and the owner's resident plan again; plus a streamed prefill whose
// write-backs the decode publish reloads.  Nothing writes host_valid or host bytes by hand: load_plan's retire save
// and bind_paged_kv's reload are the only migrations under test, and preserve comes from owner_state_to_keep.
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pass_hooks.h"
#include "backends/cuda/runtime/paged/slot_owner.h"
#include "core/plan/resource_walk.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace {

using namespace flyx::cuda;
using namespace flyx::cuda::paged;

int g_failed = 0;
int g_checks = 0;

void expect(bool cond, const std::string& what) {
  ++g_checks;
  if (!cond) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failed;
  }
}

// Who holds the slots when the pass runs, and whose pass it is.
enum class Holder { nobody, owner_a, in_flight, freed_a };
enum class Runner { none, a_bound, b_private };

struct Mapped {
  bool k = false, v = false, draft = false, state = false;
  bool any() const { return k || v || draft || state; }
};

// A window binding establishes ownership, but the pass only maps the K/V planes
// explicitly bound by this sequence. Mirror the visit ids recorded by bind_kv.
void bind_visit_slots(flyx_seq& seq, int k, int v, int draft) {
  KvBuf& cache = seq.kv.emplace_back();
  cache.paged_visit = 0;
  cache.paged_k_id = k;
  cache.paged_v_id = v;
  cache.paged_draft_id = draft;
}

// One pass of `runner` over one layer step that writes visit 0's per-sequence objects, with the slots held by
// `holder`: which of them the step bound in the streaming arena.
Mapped run_case(Holder holder, Runner runner, bool bind_kv = true) {
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();
  const size_t kv_bytes = 32 * 1024, draft_bytes = 8 * 1024, sc_bytes = 16 * 1024;

  using namespace flyx::interfaces;
  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, int part, size_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {OwnerKind::visit, 0};
    o.part = part;
    o.bytes = bytes;
    o.persistent = true;
    return m.add_object(std::move(o));
  };
  const int kv_k = add("v0_K", ObjectKind::kv_exact, 0, kv_bytes);
  const int kv_v = add("v0_V", ObjectKind::kv_exact, 1, kv_bytes);
  const int kv_d = add("v0_KQ", ObjectKind::kv_draft, 0, draft_bytes);
  const int sc = add("v0_SC", ObjectKind::recurrent_state, 0, sc_bytes);
  ResourceStep step;
  step.kind = StepKind::layer;
  step.name = "v0";
  step.visit = 0;
  step.physical_layer = 0;
  step.rows = 8;
  step.uses = {{kv_k, 0, kv_bytes, Access::write, 0, 0, 0, 0},
               {kv_v, 0, kv_bytes, Access::write, 0, 0, 0, 0},
               {kv_d, 0, draft_bytes, Access::write, 0, 0, 0, 0},
               {sc, 0, sc_bytes, Access::write, 0, 0, 0, 0}};
  m.steps = {step};
  m.visits = 1;
  const flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  const auto wr = flyx::plan::walk(m, wp);
  expect(wr.valid, "the walk of one layer step is valid");
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.rows = 8;
  req.pass_rows = 8;
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, g, nullptr, &wp);
  rt.load_plan(flat.c_plan());
  auto tid_of = [&](int oid) { return rt.find_object_by_key(flat.objects[size_t(oid)].key); };

  // a: bound the window by hand (as the owner's build does); b: its own buffers (built beside an owner).
  flyx_seq a, b;
  ShortConvBuf sb;
  sb.paged = true;
  sb.paged_visit = 0;
  sb.paged_obj_id = tid_of(sc);
  sb.win = reinterpret_cast<float*>(rt.objects().get(sb.paged_obj_id).fixed_device_ptr());
  a.sconv.push_back(sb);
  b.sconv.push_back(ShortConvBuf{});
  expect(a.binds_paged_slots() && !b.binds_paged_slots(), "flyx_seq::binds_paged_slots reads the bound window");
  if (bind_kv) bind_visit_slots(a, tid_of(kv_k), tid_of(kv_v), tid_of(kv_d));

  {
    std::lock_guard<std::mutex> lock(bm.active_seqs_mu);
    switch (holder) {
      case Holder::nobody:
        break;
      case Holder::owner_a:
        bm.paged_kv_owner.claim();
        bm.paged_kv_owner.settle(&a, true);
        break;
      case Holder::in_flight:
        bm.paged_kv_owner.claim();
        break;
      case Holder::freed_a:
        bm.paged_kv_owner.claim();
        bm.paged_kv_owner.settle(&a, true);
        bm.paged_kv_owner.release(&a);
        break;
    }
  }

  cudaStream_t compute = nullptr;
  CK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
  Mapped out;
  {
    flyx_seq* seq = runner == Runner::a_bound ? &a : runner == Runner::b_private ? &b : nullptr;
    PagedPassScope scope(&bm, compute, /*pass_rows=*/8, /*sub_rows=*/0, /*layer_major=*/false, /*active=*/true,
                         /*release_on_exit=*/true, seq);
    expect(scope.plan_active(), "the pass runs the published plan");
    scope.begin_step(FLYX_RES_STEP_LAYER, 0, 0, 0);
    auto bound = [&](int oid) { return !rt.objects().get(tid_of(oid)).arena_bindings.empty(); };
    out.k = bound(kv_k);
    out.v = bound(kv_v);
    out.draft = bound(kv_d);
    out.state = bound(sc);
    scope.end_step();
  }
  CK(cudaStreamSynchronize(compute));
  CK(cudaStreamDestroy(compute));
  return out;
}

const char* name(Holder h) {
  switch (h) {
    case Holder::nobody: return "nobody";
    case Holder::owner_a: return "owner a";
    case Holder::in_flight: return "a build in flight";
    case Holder::freed_a: return "a freed owner";
  }
  return "?";
}

const char* name(Runner r) {
  switch (r) {
    case Runner::none: return "no sequence";
    case Runner::a_bound: return "a (bound)";
    case Runner::b_private: return "b (private)";
  }
  return "?";
}

// ---- Data roundtrips through publishes (real walk + flatten + load_plan + bind_paged_kv) ----
//
// The owner's visit objects, sized as an FP8 cache's: 8 slots of 256 B data with a 32 B-per-slot scale plane after
// the data plane (bind_kv.h/paged_kv_planes: [data plane][scale plane]), so the scale tail is bytes
// [kRtScaleOff, kRtKvBytes) of each kv_exact object and a migration that stops at the data plane loses them.
constexpr size_t kRtSlots = 8;
constexpr size_t kRtPlaneRow = 256;
constexpr size_t kRtScaleRow = 32;
constexpr size_t kRtKvBytes = kRtSlots * (kRtPlaneRow + kRtScaleRow);
constexpr size_t kRtScaleOff = kRtSlots * kRtPlaneRow;
constexpr size_t kRtDraftBytes = 8 * 1024;
constexpr size_t kRtScBytes = 16 * 1024;
constexpr size_t kRtDummyBytes = 64 * 1024;

struct OwnerManifest {
  flyx::interfaces::ResourceManifest m;
  int kv_k = -1, kv_v = -1, kv_draft = -1, sc = -1;
};

OwnerManifest make_owner_manifest(int rows) {
  using namespace flyx::interfaces;
  OwnerManifest out;
  ResourceManifest& m = out.m;
  auto add = [&](const char* name, ObjectKind kind, int part, size_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {OwnerKind::visit, 0};
    o.part = part;
    o.bytes = bytes;
    o.persistent = true;
    return m.add_object(std::move(o));
  };
  out.kv_k = add("v0_K", ObjectKind::kv_exact, 0, kRtKvBytes);
  out.kv_v = add("v0_V", ObjectKind::kv_exact, 1, kRtKvBytes);
  out.kv_draft = add("v0_KQ", ObjectKind::kv_draft, 0, kRtDraftBytes);
  out.sc = add("v0_SC", ObjectKind::recurrent_state, 0, kRtScBytes);
  ResourceStep step;
  step.kind = StepKind::layer;
  step.name = "v0";
  step.visit = 0;
  step.physical_layer = 0;
  step.rows = rows;
  step.uses = {{out.kv_k, 0, kRtKvBytes, Access::write, 0, 0, 0, 0},
               {out.kv_v, 0, kRtKvBytes, Access::write, 0, 0, 0, 0},
               {out.kv_draft, 0, kRtDraftBytes, Access::write, 0, 0, 0, 0},
               {out.sc, 0, kRtScBytes, Access::write, 0, 0, 0, 0}};
  m.steps = {step};
  m.visits = 1;
  return out;
}

// A pure OFF batch's manifest (core/interfaces/resource_manifest.h on FLYX_PAGED_KV_OFF geometry: no visit K/V,
// draft or recurrent object at all): one resident weight object the step reads, and nothing of the owner's.
struct OffManifest {
  flyx::interfaces::ResourceManifest m;
  int dummy = -1;
};

OffManifest make_off_manifest() {
  using namespace flyx::interfaces;
  OffManifest out;
  ResourceObject o;
  o.name = "off_dummy";
  o.kind = ObjectKind::dense_weights;
  o.owner = {OwnerKind::layer, 0};
  o.part = 0;
  o.bytes = kRtDummyBytes;
  out.dummy = out.m.add_object(std::move(o));
  ResourceStep step;
  step.kind = StepKind::layer;
  step.name = "off";
  step.visit = 0;
  step.physical_layer = 0;
  step.rows = 1;
  step.uses = {{out.dummy, 0, kRtDummyBytes, Access::read, 0, 0, 0, 0}};
  out.m.steps = {step};
  out.m.visits = 1;
  return out;
}

std::vector<uint8_t> rt_pattern(size_t n, uint32_t seed) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i)
    v[i] = uint8_t((i * 131u + size_t(seed) * 101u + (i >> 4) * 17u + (i >> 11) * 7u) & 0xffu);
  return v;
}

// set_resource_plan's preserve decision, for real: backend.cpp asks owner_state_to_keep (the owner's kept_state
// under active_seqs_mu, quiescing its streams) before every publish.  The only stand-in here is stream ownership:
// production writes on the owner's streams, this test on its own compute stream, synchronized below before the ask
// (the quiesce lambda still runs owner's own streams, all null on a hand sequence).  The claim/settle/kept_state
// the answer reads are set where production sets them (seq_new's settle, submit_round's kept_state=true).
bool preserve_decision(flyx_bmodel& bm, cudaStream_t test_stream) {
  CK(cudaStreamSynchronize(test_stream));
  return owner_state_to_keep(bm.paged_kv_owner, bm.active_seqs_mu, [](const flyx_seq& owner) {
    for (cudaStream_t st : {owner.st, owner.side.st, owner.expert_side.st, owner.gather_side.st})
      if (st) CK(cudaStreamSynchronize(st));
  });
}

// One real publish: walk + flatten + load_plan, then bind_paged_kv (the first hook of bind_active_class_objects,
// which set_resource_plan runs after load_plan; weights/rows are absent on this bare model).  phase_override > 0
// stamps the header as the load's phase-2 reservation / phase-4 seed does; a phase-4 seed binds nothing, exactly
// as set_resource_plan's phase-4 branch returns before binding.
flyx::plan::FlatResourcePlan publish_plan(flyx_bmodel& bm, const flyx::interfaces::ResourceManifest& m,
                                          const flyx::plan::WalkPlan& wp, const flyx::interfaces::ManifestRequest& req,
                                          bool preserve, const char* what, uint32_t phase_override = 0,
                                          bool bind_after = true) {
  const auto wr = flyx::plan::walk(m, wp);
  if (!wr.valid) std::fprintf(stderr, "%s: walk invalid: %s\n", what, wr.error ? wr.error : "?");
  expect(wr.valid, std::string(what) + ": walk valid");
  auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp);
  if (phase_override != 0) flat.mutable_c_plan()->phase = phase_override;
  bm.paged->load_plan(flat.c_plan(), preserve);
  if (bind_after) {
    bind_paged_kv(&bm, nullptr);
    CK(cudaDeviceSynchronize());  // bind_active_class_objects synchronizes its kv_stream; drain the test's too
  }
  return flat;
}

void expect_device_bytes(const uint8_t* dev, const std::vector<uint8_t>& want, size_t off, size_t len,
                         const std::string& what) {
  if (!dev || off + len > want.size()) {
    expect(false, what + ": device range present and inside the object");
    return;
  }
  std::vector<uint8_t> got(len);
  CK(cudaMemcpy(got.data(), dev + off, len, cudaMemcpyDeviceToHost));
  const bool same = std::memcmp(got.data(), want.data() + off, len) == 0;
  if (!same) {
    size_t bad = 0;
    while (bad < len && got[bad] == want[off + bad]) ++bad;
    std::fprintf(stderr, "  %s: first mismatch at +%zu: got 0x%02x, want 0x%02x\n", what.c_str(), off + bad,
                 got[bad], want[off + bad]);
  }
  expect(same, what);
}

// After a publish that must have saved the object: not resident anywhere, and the byte-exact copy lives in host
// backing the runtime allocated.  Reading host_ptr back is an assertion only; nothing here writes it.
void expect_host_migrated(PagedRuntime& rt, int tid, const std::vector<uint8_t>& want, const char* what) {
  const std::string base = what;
  expect(!rt.is_resident_object(tid) && !rt.is_pool_resident_object(tid) && rt.resident_device_ptr(tid) == nullptr,
         base + ": evicted by the publish (not resident, so only host backing can carry it)");
  const ObjectRecord& rec = rt.objects().get(tid);
  expect(rec.has_host_backing() && rec.host_range_valid(0, want.size()),
         base + ": host backing covers the whole object");
  expect(rec.host_ptr() != nullptr && std::memcmp(rec.host_ptr(), want.data(), want.size()) == 0,
         base + ": host backing holds the written bytes");
}

// After the owner's resident plan returns and bind_paged_kv has run: resident again, the migration consumed
// (host_valid cleared by the reload, so lingering device bytes cannot pass this), and byte-exact on device.
void expect_restored(PagedRuntime& rt, int tid, const std::vector<uint8_t>& want, const char* what) {
  const std::string base = what;
  expect(rt.is_resident_object(tid) && rt.resident_device_ptr(tid) != nullptr, base + ": resident again");
  expect(rt.objects().get(tid).host_valid.empty(), base + ": bind_paged_kv consumed the host-valid migration");
  expect_device_bytes(rt.resident_device_ptr(tid), want, 0, want.size(), base + ": whole object byte-exact");
}

// Phase 1 OWNER resident -> pure OFF (no visit object) -> phase 1 OWNER resident, bytes written on the resident
// planes in between.  kv_draft is written too but deliberately never asserted: load_plan's retire save covers
// kv_exact/recurrent_state only, and the draft is rebuilt from exact K/V (sync_paged_kv_pointers), not preserved.
void run_owner_off_decode_roundtrip() {
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  cudaStream_t compute = nullptr;
  CK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
  const std::vector<uint8_t> want_k = rt_pattern(kRtKvBytes, 0x11u);
  const std::vector<uint8_t> want_v = rt_pattern(kRtKvBytes, 0x22u);
  const std::vector<uint8_t> want_sc = rt_pattern(kRtScBytes, 0x33u);
  const std::vector<uint8_t> want_draft = rt_pattern(kRtDraftBytes, 0x44u);
  const std::vector<uint8_t> garbage = rt_pattern(kRtDummyBytes, 0xEEu);

  using namespace flyx::interfaces;
  // The load's own order (engine.cpp): phase-2 VA reservation, then the phase-4 decode-layout seed, before any
  // session exists.  The seed records the resident decode objects the phase-1 publishes below pin.
  {
    const OwnerManifest reserved = make_owner_manifest(8);
    ManifestRequest pre;
    pre.phase = ManifestPhase::prefill;
    pre.rows = 8;
    pre.pass_rows = 8;
    (void)publish_plan(bm, reserved.m, flyx::plan::floor_plan(reserved.m), pre, /*preserve=*/false,
                       "roundtrip load phase-2 reservation", 2u);
  }
  const OwnerManifest owner = make_owner_manifest(1);
  {
    ManifestRequest dec;
    dec.phase = ManifestPhase::decode;
    dec.rows = 1;
    dec.pass_rows = 1;
    dec.round_rows = 1;
    (void)publish_plan(bm, owner.m, flyx::plan::keep_everything(owner.m, flyx::plan::Keep::resident), dec,
                       /*preserve=*/false, "roundtrip load phase-4 decode seed", 4u, /*bind_after=*/false);
  }

  // The owner, as seq_new settles it: claimed before its build, settled live with slots bound.
  flyx_seq a;
  {
    std::lock_guard<std::mutex> lock(bm.active_seqs_mu);
    expect(bm.paged_kv_owner.claim(), "roundtrip: the owner's claim is taken");
    bm.paged_kv_owner.settle(&a, true);
  }
  const int tid_k = rt.find_object_by_key(owner.m.objects[size_t(owner.kv_k)].key);
  const int tid_v = rt.find_object_by_key(owner.m.objects[size_t(owner.kv_v)].key);
  const int tid_d = rt.find_object_by_key(owner.m.objects[size_t(owner.kv_draft)].key);
  const int tid_sc = rt.find_object_by_key(owner.m.objects[size_t(owner.sc)].key);
  expect(tid_k >= 0 && tid_v >= 0 && tid_d >= 0 && tid_sc >= 0, "roundtrip: the visit objects are in the table");

  // Phase 1, OWNER resident: nothing written yet, so the real preserve decision keeps nothing.
  {
    ManifestRequest dec;
    dec.phase = ManifestPhase::decode;
    dec.rows = 1;
    dec.pass_rows = 1;
    dec.round_rows = 1;
    const bool preserve = preserve_decision(bm, compute);
    expect(!preserve, "roundtrip: a fresh owner has no state to keep at the first decode publish");
    (void)publish_plan(bm, owner.m, flyx::plan::keep_everything(owner.m, flyx::plan::Keep::resident), dec, preserve,
                       "roundtrip phase-1 owner publish");
  }
  expect(rt.is_resident_object(tid_k) && rt.is_resident_object(tid_v) && rt.is_resident_object(tid_sc),
         "roundtrip: K/V/ShortConv resident under the phase-1 owner plan");
  {
    ShortConvBuf sb;
    sb.paged = true;
    sb.paged_visit = 0;
    sb.paged_obj_id = tid_sc;
    sb.win = reinterpret_cast<float*>(const_cast<uint8_t*>(rt.resident_device_ptr(tid_sc)));
    a.sconv.push_back(sb);
  }
  expect(a.binds_paged_slots(), "roundtrip: the owner binds the slots");
  const PagedKvPlanes planes =
      paged_kv_planes(&bm, 0, int64_t(kRtSlots), kRtPlaneRow, /*fp8=*/true, kRtScaleRow, /*ring=*/false);
  expect(planes.bound && planes.k_scale_off == kRtScaleOff && planes.v_scale_off == kRtScaleOff && planes.ks != nullptr &&
             planes.vs != nullptr,
         "roundtrip: the FP8 scale planes sit after the data planes (tail interval)");
  int rec_tid = -1;
  uint8_t* rec_win = paged_recurrent_win(&bm, 0, kRtScBytes, &rec_tid);
  expect(rec_tid == tid_sc && rec_win == rt.resident_device_ptr(tid_sc),
         "roundtrip: the recurrent window binds the resident object");

  // The owner writes its state on the resident planes (kept_state set as submit_round sets it, before the writes).
  a.kept_state = true;
  auto write_all = [&](const uint8_t* dst, const std::vector<uint8_t>& want) {
    CK(cudaMemcpyAsync(const_cast<uint8_t*>(dst), want.data(), want.size(), cudaMemcpyHostToDevice, compute));
  };
  write_all(planes.k, want_k);
  write_all(planes.v, want_v);
  write_all(rt.resident_device_ptr(tid_sc), want_sc);
  write_all(rt.resident_device_ptr(tid_d), want_draft);
  CK(cudaStreamSynchronize(compute));
  expect_device_bytes(rt.resident_device_ptr(tid_k), want_k, 0, want_k.size(),
                      "roundtrip: K landed on the resident plane before any publish");
  expect_device_bytes(rt.resident_device_ptr(tid_sc), want_sc, 0, want_sc.size(),
                      "roundtrip: ShortConv landed on the resident plane before any publish");

  // Pure OFF publish while the owner's state is still kept: the plan carries no visit object at all.
  const OffManifest off = make_off_manifest();
  for (const auto& o : off.m.objects)
    expect(o.kind != ObjectKind::kv_exact && o.kind != ObjectKind::kv_draft &&
               o.kind != ObjectKind::recurrent_state,
           "roundtrip: the OFF manifest states no visit K/V, draft or ShortConv object");
  const bool preserve_off = preserve_decision(bm, compute);
  expect(preserve_off, "roundtrip: the kept owner keeps its state across the pure OFF publish");
  const int tid_dummy = [&] {
    ManifestRequest dec;
    dec.phase = ManifestPhase::decode;
    dec.rows = 1;
    dec.pass_rows = 1;
    dec.round_rows = 1;
    const auto flat = publish_plan(bm, off.m, flyx::plan::keep_everything(off.m, flyx::plan::Keep::resident), dec,
                                   preserve_off, "roundtrip pure OFF publish");
    return rt.find_object_by_key(flat.objects[size_t(off.dummy)].key);
  }();
  expect_host_migrated(rt, tid_k, want_k, "roundtrip K");
  expect_host_migrated(rt, tid_v, want_v, "roundtrip V");
  expect_host_migrated(rt, tid_sc, want_sc, "roundtrip ShortConv");
  // kv_draft intentionally absent above: not migrated, not asserted (rebuilt from exact, see the case comment).

  // The OFF batch runs on resident memory the pool may have reused for the evicted planes: fill the dummy with a
  // different pattern, so a later equality can only come from the host migration, never from lingering VRAM.
  expect(tid_dummy >= 0 && rt.is_resident_object(tid_dummy), "roundtrip: the OFF dummy is resident");
  write_all(rt.resident_device_ptr(tid_dummy), garbage);
  CK(cudaStreamSynchronize(compute));
  expect_device_bytes(rt.resident_device_ptr(tid_dummy), garbage, 0, garbage.size(),
                      "roundtrip: the OFF dummy's overwriting pattern landed");

  // The owner resident again: publish (preserve still the owner's real decision) and bind_paged_kv's reload.
  const bool preserve_back = preserve_decision(bm, compute);
  expect(preserve_back, "roundtrip: the owner still keeps its state at the returning publish");
  {
    ManifestRequest dec;
    dec.phase = ManifestPhase::decode;
    dec.rows = 1;
    dec.pass_rows = 1;
    dec.round_rows = 1;
    (void)publish_plan(bm, owner.m, flyx::plan::keep_everything(owner.m, flyx::plan::Keep::resident), dec,
                       preserve_back, "roundtrip phase-1 owner publish again");
  }
  expect_restored(rt, tid_k, want_k, "roundtrip K");
  expect_restored(rt, tid_v, want_v, "roundtrip V");
  expect_restored(rt, tid_sc, want_sc, "roundtrip ShortConv");
  const PagedKvPlanes back =
      paged_kv_planes(&bm, 0, int64_t(kRtSlots), kRtPlaneRow, /*fp8=*/true, kRtScaleRow, /*ring=*/false);
  expect(back.bound && back.k_scale_off == kRtScaleOff && back.v_scale_off == kRtScaleOff,
         "roundtrip: the FP8 scale planes rebind at the same tail offsets");
  expect_device_bytes(back.k, want_k, kRtScaleOff, kRtSlots * kRtScaleRow,
                      "roundtrip K: FP8 scale tail byte-exact");
  expect_device_bytes(back.v, want_v, kRtScaleOff, kRtSlots * kRtScaleRow,
                      "roundtrip V: FP8 scale tail byte-exact");
  CK(cudaStreamSynchronize(compute));
  CK(cudaStreamDestroy(compute));
}

// Streamed prefill (no resident K/V) -> decode: the prefill pass's own write-backs (host-valid ranges the
// executor commits at the step) are what bind_paged_kv reloads into the decode pins.  No retire save is involved.
void run_streamed_prefill_to_decode_roundtrip() {
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  cudaStream_t compute = nullptr;
  CK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
  const std::vector<uint8_t> want_k = rt_pattern(kRtKvBytes, 0x51u);
  const std::vector<uint8_t> want_v = rt_pattern(kRtKvBytes, 0x61u);
  const std::vector<uint8_t> want_sc = rt_pattern(kRtScBytes, 0x71u);
  const std::vector<uint8_t> want_draft = rt_pattern(kRtDraftBytes, 0x81u);

  using namespace flyx::interfaces;
  const OwnerManifest owner = make_owner_manifest(8);
  {
    ManifestRequest pre;
    pre.phase = ManifestPhase::prefill;
    pre.rows = 8;
    pre.pass_rows = 8;
    const bool preserve = preserve_decision(bm, compute);
    expect(!preserve, "prefill->decode: no owner yet, nothing to keep at the prefill publish");
    (void)publish_plan(bm, owner.m, flyx::plan::floor_plan(owner.m), pre, preserve,
                       "prefill->decode streamed prefill publish");
  }
  flyx_seq a;
  {
    std::lock_guard<std::mutex> lock(bm.active_seqs_mu);
    expect(bm.paged_kv_owner.claim(), "prefill->decode: the owner's claim is taken");
    bm.paged_kv_owner.settle(&a, true);
  }
  const int tid_k = rt.find_object_by_key(owner.m.objects[size_t(owner.kv_k)].key);
  const int tid_v = rt.find_object_by_key(owner.m.objects[size_t(owner.kv_v)].key);
  const int tid_d = rt.find_object_by_key(owner.m.objects[size_t(owner.kv_draft)].key);
  const int tid_sc = rt.find_object_by_key(owner.m.objects[size_t(owner.sc)].key);
  expect(tid_k >= 0 && tid_v >= 0 && tid_d >= 0 && tid_sc >= 0, "prefill->decode: the visit objects are in the table");
  {
    ShortConvBuf sb;
    sb.paged = true;
    sb.paged_visit = 0;
    sb.paged_obj_id = tid_sc;
    sb.win = reinterpret_cast<float*>(rt.objects().get(tid_sc).fixed_device_ptr());
    a.sconv.push_back(sb);
  }
  bind_visit_slots(a, tid_k, tid_v, tid_d);
  expect(a.binds_paged_slots(), "prefill->decode: the owner binds the slots");

  a.kept_state = true;  // as the prefill runner sets it before the pass writes the slots
  {
    PagedPassScope scope(&bm, compute, /*pass_rows=*/8, /*sub_rows=*/0, /*layer_major=*/false, /*active=*/true,
                         /*release_on_exit=*/true, &a);
    expect(scope.plan_active(), "prefill->decode: the owner's pass runs the published prefill plan");
    scope.begin_step(FLYX_RES_STEP_LAYER, 0, 0, 0);
    auto write_all = [&](int tid, const std::vector<uint8_t>& want) {
      CK(cudaMemcpyAsync(rt.objects().current_device_ptr(tid, 0, want.size()), want.data(), want.size(),
                         cudaMemcpyHostToDevice, compute));
    };
    write_all(tid_k, want_k);
    write_all(tid_v, want_v);
    write_all(tid_sc, want_sc);
    write_all(tid_d, want_draft);
    scope.end_step();
  }
  CK(cudaDeviceSynchronize());
  // The pass's write-backs, committed by the executor at the step: host backing already holds the bytes before
  // any decode publish or reload is involved (asserted, never written by hand here).
  const ObjectRecord* recs[3] = {&rt.objects().get(tid_k), &rt.objects().get(tid_v), &rt.objects().get(tid_sc)};
  const std::vector<uint8_t>* wants[3] = {&want_k, &want_v, &want_sc};
  const char* names[3] = {"prefill->decode K", "prefill->decode V", "prefill->decode ShortConv"};
  for (int i = 0; i < 3; ++i) {
    const ObjectRecord& rec = *recs[i];
    expect(rec.has_host_backing() && rec.host_range_valid(0, wants[i]->size()),
           std::string(names[i]) + ": the streamed write-back left the whole object host-valid");
    expect(rec.host_ptr() != nullptr && std::memcmp(rec.host_ptr(), wants[i]->data(), wants[i]->size()) == 0,
           std::string(names[i]) + ": the write-backed host bytes are the written bytes");
  }

  const bool preserve = preserve_decision(bm, compute);
  expect(preserve, "prefill->decode: the kept owner keeps its state across the decode publish");
  {
    ManifestRequest dec;
    dec.phase = ManifestPhase::decode;
    dec.rows = 1;
    dec.pass_rows = 1;
    dec.round_rows = 1;
    (void)publish_plan(bm, owner.m, flyx::plan::keep_everything(owner.m, flyx::plan::Keep::resident), dec, preserve,
                       "prefill->decode phase-1 owner publish");
  }
  expect_restored(rt, tid_k, want_k, "prefill->decode K");
  expect_restored(rt, tid_v, want_v, "prefill->decode V");
  expect_restored(rt, tid_sc, want_sc, "prefill->decode ShortConv");
  const PagedKvPlanes planes =
      paged_kv_planes(&bm, 0, int64_t(kRtSlots), kRtPlaneRow, /*fp8=*/true, kRtScaleRow, /*ring=*/false);
  expect(planes.bound && planes.k_scale_off == kRtScaleOff && planes.v_scale_off == kRtScaleOff,
         "prefill->decode: the FP8 scale planes bind at the tail offsets");
  expect_device_bytes(planes.k, want_k, kRtScaleOff, kRtSlots * kRtScaleRow,
                      "prefill->decode K: FP8 scale tail byte-exact");
  expect_device_bytes(planes.v, want_v, kRtScaleOff, kRtSlots * kRtScaleRow,
                      "prefill->decode V: FP8 scale tail byte-exact");
  CK(cudaStreamSynchronize(compute));
  CK(cudaStreamDestroy(compute));
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("slot_owner_cuda_test: SKIPPED (no CUDA device)\n");
    return 0;
  }
  // The baseline: nobody holds the slots and the pass is a test's own; the plan streams them through the arena.
  const Mapped window = run_case(Holder::owner_a, Runner::a_bound, /*bind_kv=*/false);
  expect(window.state && !window.k && !window.v && !window.draft,
         "a window-only owner maps its window and none of the unbound K/V planes");
  const Mapped base = run_case(Holder::nobody, Runner::none);
  expect(base.k && base.v && base.state, "a synthetic pass with no owner maps the K/V planes and window, as before");
  struct Case {
    Holder holder;
    Runner runner;
    bool maps;
  };
  const Case cases[] = {
      {Holder::nobody, Runner::a_bound, true},       // a test's hand-bound sequence, nobody else
      {Holder::nobody, Runner::b_private, false},    // a private sequence never maps them
      {Holder::owner_a, Runner::a_bound, true},      // the owner
      {Holder::owner_a, Runner::b_private, false},   // beside the owner
      {Holder::owner_a, Runner::none, false},        // a pass of no sequence beside the owner
      {Holder::in_flight, Runner::b_private, false}, // beside a build in flight
      {Holder::in_flight, Runner::none, false},
      {Holder::freed_a, Runner::b_private, false},   // built beside an owner since freed: not promoted
      {Holder::freed_a, Runner::none, true},         // the slots free again: a synthetic pass as before
  };
  for (const Case& c : cases) {
    const Mapped got = run_case(c.holder, c.runner);
    const std::string what = std::string("slots held by ") + name(c.holder) + ", a pass of " + name(c.runner) + ": ";
    if (c.maps) {
      expect(got.k == base.k && got.v == base.v && got.draft == base.draft && got.state == base.state,
             what + "maps the slots");
    } else {
      expect(!got.any(), what + "leaves kv_exact, kv_draft and recurrent_state out of its lists");
    }
  }
  // Data roundtrips: phase-1 owner resident -> pure OFF (no visit object) -> phase-1 owner resident, and a
  // streamed prefill's write-backs reloaded by its decode publish.  Each on a fresh runtime.
  run_owner_off_decode_roundtrip();
  run_streamed_prefill_to_decode_roundtrip();
  if (g_failed) {
    std::printf("slot_owner_cuda_test: FAILED (%d failures, %d checks)\n", g_failed, g_checks);
    return 1;
  }
  std::printf("slot_owner_cuda_test: PASSED (%d checks)\n", g_checks);
  return 0;
}
