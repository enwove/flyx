// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Concurrent claims of the model's single-sequence paged K/V slots (ABI 113 flyx_seq_layout::paged_kv) through the real
// CUDA backend.  The tiny model is opened as the load opens it, and its own resource manifest is published as the load's
// VA reservation (set_resource_plan, phase 3): the manifest sized from the primary session's geometry, which
// seq_kv_geometry gives under FLYX_PAGED_KV_OWNER before the slots exist (as the load asks it), so the plan's per-visit
// kv_exact objects are the slots a sequence of the same layout binds.  Then seq_new_in runs from several threads that
// one std::barrier releases together, and every sequence made stays alive until all have returned:
//   OWNER, OWNER, OFF:  exactly one OWNER made (it binds the slots and owns them), the other FLYX_ERR_BUSY with nothing
//                       made; the OFF sequence made in its own memory, claiming nothing.
//   LIVE, LIVE:         both made; exactly one binds the slots and is their owner, the other in its own memory.  With
//                       the owner freed, that private sequence is not promoted (its planes, its memory and the owner
//                       unchanged), the slots are free (LIVE's pricing takes them again), and an OWNER claims them again,
//                       binding the same objects at the same cost.
//   OWNER, LIVE, LIVE, OFF:  one binder, the owner; an OWNER that did not bind was refused.
// The evidence is the real build's: each binder's K and V planes are its visit's kv_exact objects (kind, visit, part,
// the object's VA, room for its positions), a private sequence's lie in no such object; the homes the real builds give
// are seq_kv_geometry's; and what each pays: a private sequence's own arena holds the planes the owner's does not (their
// bytes at least), two private sequences pay the same, a re-claimed owner pays the first's; seq_size prices OWNER the
// same held or free, LIVE as OWNER when the slots are free and as OFF when they are held.  Interleavings vary from run
// to run and every assertion holds in each; nothing sleeps.
// Then an OWNER's planes across owners of other lengths (binary16 and fp8 target caches, a model each): with the load's
// long layout published, a shorter OWNER binds its own slots (its fp8 scales after its own data plane, not after the
// record's) inside the key's VA, and a pass step refuses its planes until a manifest of its own geometry is published;
// then they are used.  With that short layout published and the short owner freed, a longer OWNER still binds (the VA
// holds it) at the price the load's layout gave, and its steps refuse the short record.
// Then the paged 2-bit draft's lazy strata scratch at a short capacity (paged_draft_scratch_case): the tiny model
// published with kv_draft objects quotes LIVE at least that scratch more than published without, while the live build
// holds none of it until the draft activates (ensure_paged_strata_scratch).
// Then, on a model with ShortConv layers (the second file, the tiny Inkling-2), an OWNER's rewind into its last round
// after an OFF session's plan kept its state off the device: taken, its windows folded in their host copies exactly as
// the kernel folds them on the device (owner_rewind_under_off_home_case).
// Needs a GPU with CUDA VMM (skipped, 77, without).
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/kv_plane_fit.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "core/exec/seq_geometry.h"
#include "core/interfaces/resource_manifest.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/resource_walk.h"
#include "models/model.h"
#include "tests/common/check.h"
#include "tests/common/keep_everything.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

namespace {

using flyx::test::check;
using namespace flyx::cuda;

constexpr int32_t kCtx = 1024;
constexpr int kPassRows = 64;  // the published prefill pass's rows (the slots' sizes come from the geometry alone)
constexpr int kRounds = 8;     // races of each kind: more interleavings, the same assertions in each

flyx_seq_layout layout_of(int paged_kv) {
  flyx_seq_layout layout{kCtx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  layout.paged_kv = paged_kv;
  return layout;
}

const char* mode_name(int paged_kv) {
  switch (paged_kv) {
    case FLYX_PAGED_KV_LIVE: return "LIVE";
    case FLYX_PAGED_KV_OFF: return "OFF";
    case FLYX_PAGED_KV_OWNER: return "OWNER";
  }
  return "?";
}

// ---- The model with its slots ----

// The tiny model with the load's VA reservation published: its kv_exact objects are the slots.
struct PagedModel {
  const flyx_backend_api* api = nullptr;
  flyx_bmodel* m = nullptr;
  int kv_objects = 0;  // kv_exact objects in the published plan's table
  PagedModel() = default;
  PagedModel(const PagedModel&) = delete;
  PagedModel& operator=(const PagedModel&) = delete;
  ~PagedModel() {
    if (m) api->close(m);
  }
};

// Publishes `model`'s manifest for a session of `geometry` (`context` positions; fp8 or binary16 target caches) as the
// load's VA reservation (no weight migration, no pool prewarm: the objects' fixed VAs).  An object of a key already
// reserved keeps its VA and takes the manifest's logical bytes.  `kv_draft`: the manifest also declares the global
// caches' 2-bit draft objects (ManifestRequest::kv_draft, the engine's unless --kv-method exact).  false: *why says
// which step refused.
bool publish_reservation(const flyx_backend_api* api, const flyx::interfaces::Model& model, flyx_bmodel* m,
                         std::shared_ptr<const flyx::interfaces::SessionKvGeometry> geometry, int32_t context, bool fp8,
                         std::string* why, bool kv_draft = false) {
  flyx::interfaces::ManifestRequest req;
  req.phase = flyx::interfaces::ManifestPhase::prefill;
  req.order = flyx::interfaces::ManifestOrder::pass_by_pass;
  req.rows = kPassRows;
  req.pass_rows = kPassRows;
  req.context = context;
  req.speculation = false;
  req.kv_format = fp8 ? flyx::kv_storage::KvFormat::fp8 : flyx::kv_storage::KvFormat::binary16;
  req.kv_draft = kv_draft;
  req.kv_geometry = std::move(geometry);
  flyx::interfaces::ResourceManifest manifest =
      model.model_tree() ? model.generate_tree_manifest(req).manifest : model.resource_manifest(req);
  if (!manifest.refusal.empty()) {
    *why = "the model refused its manifest: " + manifest.refusal;
    return false;
  }
  const auto declared = std::count_if(manifest.objects.begin(), manifest.objects.end(), [](const auto& o) {
    return o.kind == flyx::interfaces::ObjectKind::kv_exact;
  });
  if (declared == 0) {
    *why = "the model's manifest declares no kv_exact object (no slots to claim)";
    return false;
  }
  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(manifest);
  {
    using K = flyx::interfaces::ObjectKind;
    for (size_t i = 0; i < manifest.objects.size() && i < wp.keep.size(); ++i) {
      const K k = manifest.objects[i].kind;
      if (k == K::embed_weights || k == K::dense_weights || k == K::head_weights || k == K::expert_group ||
          k == K::drafter_weights)
        wp.keep[i] = flyx::plan::Keep::resident;
    }
  }
  const flyx::plan::WalkResult wr = flyx::plan::walk(manifest, wp);
  if (!wr.valid) {
    *why = std::string("walk: ") + (wr.error ? wr.error : "invalid");
    return false;
  }
  flyx::plan::FlatResourcePlan flat = flyx::plan::flatten_resource_plan(manifest, wr, req, 0, nullptr, &wp);
  const flyx_res_layout res_layout = flat.make_layout();
  if (api->reserve_resources(m, &res_layout) != 0) {
    *why = std::string("reserve_resources: ") + api->last_error();
    return false;
  }
  return true;
}

// Opens `model` on the backend and publishes its manifest, sized from the primary OWNER session's geometry, as the
// load's VA reservation (with the 2-bit draft objects when `kv_draft`).  false: *why says which step refused.
bool open_paged(const flyx_backend_api* api, const flyx::interfaces::Model& model, PagedModel* p, std::string* why,
                bool fp8 = false, bool kv_draft = false) {
  p->api = api;
  flyx_open_options opts{};
  opts.max_ctx = kCtx;
  opts.kv_format = fp8 ? 1 : 0;  // the target caches' format: the manifest asks the same (ManifestRequest::kv_format)
  if (api->open(&model.desc(), &opts, &p->m) != 0 || !p->m) {
    *why = std::string("open: ") + api->last_error();
    return false;
  }
  flyx_seq_size size{};
  std::shared_ptr<const flyx::interfaces::SessionKvGeometry> geometry;
  if (!flyx::query_seq_geometry(api, p->m, layout_of(FLYX_PAGED_KV_OWNER), &size, &geometry, why)) return false;
  if (!publish_reservation(api, model, p->m, geometry, kCtx, fp8, why, kv_draft)) return false;
  // Materialize skeleton weights (phase 3 probe -> phase 2 materialize) after VA reservation so seq_new_in is unlocked
  // and resident weights stay mapped (KV objects remain Keep::streamed with 0 device pages).
  {
    flyx::interfaces::ManifestRequest mreq;
    mreq.phase = flyx::interfaces::ManifestPhase::decode;
    mreq.rows = mreq.pass_rows = mreq.round_rows = 1;
    mreq.context = kCtx;
    mreq.speculation = (model.drafters() > 0);
    mreq.kv_format = fp8 ? flyx::kv_storage::KvFormat::fp8 : flyx::kv_storage::KvFormat::binary16;
    mreq.kv_draft = kv_draft;
    mreq.kv_geometry = geometry;
    flyx::interfaces::ResourceManifest man =
        model.model_tree() ? model.generate_tree_manifest(mreq).manifest : model.resource_manifest(mreq);
    if (!man.refusal.empty() || man.objects.empty()) {
      *why = "materialize manifest refused: " + man.refusal;
      return false;
    }
    auto wp = flyx::plan::floor_plan(man);
    {
      using K = flyx::interfaces::ObjectKind;
      for (size_t i = 0; i < man.objects.size() && i < wp.keep.size(); ++i) {
        const K k = man.objects[i].kind;
        if (k == K::embed_weights || k == K::dense_weights || k == K::head_weights || k == K::expert_group ||
            k == K::drafter_weights)
          wp.keep[i] = flyx::plan::Keep::resident;
      }
    }
    const auto wr = flyx::plan::walk(man, wp);
    if (!wr.valid) {
      *why = std::string("materialize walk: ") + (wr.error ? wr.error : "invalid");
      return false;
    }
    std::vector<uint64_t> probed(man.objects.size(), 0);
    auto flat3 = flyx::plan::flatten_resource_plan(man, wr, mreq, 0, nullptr, &wp);
    flyx_res_layout res_layout = flat3.make_layout();
    res_layout.out_object_bytes = probed.data();
    if (api->reserve_resources(p->m, &res_layout) != 0) {
      *why = std::string("materialize reserve: ") + api->last_error();
      return false;
    }
    for (size_t i = 0; i < man.objects.size(); ++i)
      if (probed[i] > 0) man.objects[i].bytes = probed[i];
    for (auto& st : man.steps)
      for (auto& u : st.uses)
        if (u.object >= 0 && size_t(u.object) < probed.size() && probed[size_t(u.object)] > 0 && u.offset == 0)
          u.bytes = probed[size_t(u.object)];
    const auto wr2 = flyx::plan::walk(man, wp);
    auto flat2 = flyx::plan::flatten_resource_plan(man, wr2, mreq, 0, nullptr, &wp);
    const flyx_res_layout place_layout = flat2.make_layout();
    if (api->place_weights(p->m, &place_layout) != 0) {
      *why = std::string("materialize place: ") + api->last_error();
      return false;
    }
  }
  if (!p->m->paged) {
    *why = "set_resource_plan made no paged runtime";
    return false;
  }
  const paged::ObjectTable& table = p->m->paged->objects();
  for (size_t i = 0; i < table.size(); ++i) p->kv_objects += table.get(int(i)).kind == paged::ObjectClass::kv_exact;
  if (p->kv_objects == 0) {
    *why = "the published plan holds no kv_exact object";
    return false;
  }
  return true;
}

// ---- What a sequence bound, and where its caches went ----

// The slots' state, read under their mutex.
struct Slots {
  bool claimed = false;
  const flyx_seq* owner = nullptr;
};

Slots slots_of(flyx_bmodel* m) {
  std::lock_guard<std::mutex> lock(m->active_seqs_mu);
  return {m->paged_kv_owner.claimed(), m->paged_kv_owner.owner()};
}

bool in_kv_object(const paged::ObjectTable& table, const void* p) {
  const auto at = reinterpret_cast<uintptr_t>(p);
  for (size_t i = 0; i < table.size(); ++i) {
    const paged::ObjectRecord& rec = table.get(int(i));
    if (rec.kind != paged::ObjectClass::kv_exact) continue;
    const auto base = reinterpret_cast<uintptr_t>(rec.fixed_device_ptr());
    if (base && at >= base && at < base + rec.va_bytes) return true;
  }
  return false;
}

// A sequence's K/V caches against the object table: those on the slots' planes and what they hold there.
struct Bound {
  int caches = 0;                   // caches whose planes are the slots' objects
  uint64_t plane_bytes = 0;         // their K and V planes' bytes (positions x row each): the slots', not the arena's
  bool consistent = true;           // each its visit's kv_exact K (part 0) and V (part 1), at their VA, with room
  bool others_outside = true;       // every other cache's planes lie in no kv_exact object
  std::vector<int> k_ids;           // the K objects, cache by cache
  std::vector<const void*> planes;  // every cache's K and V pointers, in order
};

Bound bound_of(const flyx_bmodel* m, const flyx_seq* s) {
  Bound b;
  const paged::ObjectTable& table = m->paged->objects();
  auto valid = [&](int id) { return id >= 0 && size_t(id) < table.size(); };
  for (const KvBuf& kb : s->kv) {
    b.planes.push_back(kb.k);
    b.planes.push_back(kb.v);
    if (kb.paged_k_id < 0 && kb.paged_v_id < 0) {
      if (in_kv_object(table, kb.k) || in_kv_object(table, kb.v)) b.others_outside = false;
      continue;
    }
    ++b.caches;
    b.k_ids.push_back(kb.paged_k_id);
    const uint64_t plane = uint64_t(std::max(kb.device_positions, 0)) * uint64_t(kb.row);
    b.plane_bytes += 2 * plane;
    if (!valid(kb.paged_k_id) || !valid(kb.paged_v_id)) {
      b.consistent = false;
      continue;
    }
    const paged::ObjectRecord& k = table.get(kb.paged_k_id);
    const paged::ObjectRecord& v = table.get(kb.paged_v_id);
    const bool kinds = k.kind == paged::ObjectClass::kv_exact && v.kind == paged::ObjectClass::kv_exact;
    const bool visit = k.owner_kind == FLYX_RES_OWNER_VISIT && v.owner_kind == FLYX_RES_OWNER_VISIT &&
                       k.owner_index == kb.paged_visit && v.owner_index == kb.paged_visit && k.part == 0 &&
                       v.part == 1;
    const bool at = kb.k != nullptr && kb.k == table.current_device_base_ptr(kb.paged_k_id) &&
                    kb.v == table.current_device_base_ptr(kb.paged_v_id);
    const bool room = plane > 0 && plane <= k.logical_bytes && plane <= v.logical_bytes;
    b.consistent = b.consistent && kinds && visit && at && room;
  }
  return b;
}

// The target caches' homes (FLYX_KV_HOME_*) the real build gave, in seq_kv_geometry's order.
std::vector<int32_t> target_homes(const flyx_bmodel* m, const flyx_seq* s) {
  std::vector<int32_t> out;
  for (size_t i = 0; i < s->kv_home.size() && i < m->states.kv.size(); ++i)
    if (!m->states.kv[i].draft) out.push_back(s->kv_home[i]);
  return out;
}

struct Geometry {
  int rc = -1;
  flyx_seq_size size{};
  std::vector<int32_t> homes;
};

Geometry geometry(const flyx_backend_api* api, flyx_bmodel* m, int paged_kv) {
  const flyx_seq_layout layout = layout_of(paged_kv);
  Geometry g;
  flyx_seq_size count{};
  if ((g.rc = api->seq_kv_geometry(m, &layout, &count, nullptr, 0)) != 0) return g;
  g.homes.assign(size_t(count.n_kv_home), 0);
  g.rc = api->seq_kv_geometry(m, &layout, &g.size, g.homes.data(), count.n_kv_home);
  return g;
}

// Two dry builds that pay the same: device bytes, the part outside the slots, whether they bind them, capacity, homes.
bool same_price(const Geometry& a, const Geometry& b) {
  return a.rc == 0 && b.rc == 0 && a.size.device == b.size.device && a.size.unpaged_device == b.size.unpaged_device &&
         a.size.paged == b.size.paged && a.size.kv_cap == b.size.kv_cap && a.size.rows_cap == b.size.rows_cap &&
         a.homes == b.homes;
}

int count_home(const std::vector<int32_t>& homes, int32_t home) {
  return int(std::count(homes.begin(), homes.end(), home));
}

// What each mode's dry build pays with nobody holding the slots, read once per model.
struct Prices {
  Geometry owner, live, off;
  int paged_homes = 0;  // target caches OWNER puts on the slots
};

Prices prices_of(const flyx_backend_api* api, flyx_bmodel* m) {
  Prices p;
  p.owner = geometry(api, m, FLYX_PAGED_KV_OWNER);
  p.live = geometry(api, m, FLYX_PAGED_KV_LIVE);
  p.off = geometry(api, m, FLYX_PAGED_KV_OFF);
  p.paged_homes = count_home(p.owner.homes, FLYX_KV_HOME_PAGED);
  return p;
}

// ---- Sequences and the race ----

// The sequences a case made, freed on the main thread at its end: a failed check never leaks one into the next case.
struct Seqs {
  const flyx_backend_api* api;
  std::vector<flyx_seq*> held;
  explicit Seqs(const flyx_backend_api* a) : api(a) {}
  Seqs(const Seqs&) = delete;
  Seqs& operator=(const Seqs&) = delete;
  ~Seqs() {
    for (flyx_seq* s : held) api->seq_free(s);
  }
  void keep(flyx_seq* s) {
    if (s) held.push_back(s);
  }
  void release(flyx_seq* s) {
    const auto it = std::find(held.begin(), held.end(), s);
    if (it == held.end()) return;
    held.erase(it);
    api->seq_free(s);
  }
};

// One thread's seq_new_in: its return, the sequence, the backend's reason (last_error is the thread's own).
struct Made {
  int mode = FLYX_PAGED_KV_LIVE;
  int rc = 1;
  flyx_seq* s = nullptr;
  std::string error;
  bool threw = false;
  std::chrono::steady_clock::time_point returned{};
};

// seq_new_in of each mode from a thread of its own, the threads released together by one barrier.  Nothing before a
// thread's arrival can fail, and a thread the system refuses to start gives its place up (arrive_and_drop), so no thread
// waits for one that never comes; *started says whether all ran.  Every sequence made is returned alive.
std::vector<Made> race(const flyx_backend_api* api, flyx_bmodel* m, const std::vector<int>& modes, bool* started) {
  const size_t n = modes.size();
  std::vector<Made> out(n);
  for (size_t i = 0; i < n; ++i) out[i].mode = modes[i];
  std::barrier<> go(static_cast<std::ptrdiff_t>(n));
  std::vector<std::thread> threads;
  threads.reserve(n);
  size_t spawned = 0;
  *started = true;
  try {
    for (; spawned < n; ++spawned) {
      threads.emplace_back([&, i = spawned] {
        Made& r = out[i];
        const flyx_seq_layout layout = layout_of(r.mode);
        go.arrive_and_wait();
        try {
          r.rc = api->seq_new_in(m, &layout, &r.s);
          if (r.rc != 0) r.error = api->last_error();
        } catch (...) {
          r.threw = true;
        }
        r.returned = std::chrono::steady_clock::now();
      });
    }
  } catch (...) {
    *started = false;
    for (size_t i = spawned; i < n; ++i) go.arrive_and_drop();
  }
  for (std::thread& t : threads) t.join();
  return out;
}

// What a race made, every sequence kept by the caller's Seqs: `binder` the one sequence that bound the slots (null when
// none or more than one did: `binders` counts them).
struct Outcome {
  std::vector<Made> made;
  flyx_seq* binder = nullptr;
  int binders = 0;
};

Outcome run_race(const flyx_backend_api* api, flyx_bmodel* m, const std::vector<int>& modes, Seqs* seqs,
                 const std::string& as) {
  bool started = false;
  Outcome o;
  o.made = race(api, m, modes, &started);
  check(started, as + ": every thread started");
  for (const Made& r : o.made) {
    seqs->keep(r.s);
    check(!r.threw, as + ": " + mode_name(r.mode) + "'s seq_new_in returned (no exception through the ABI)");
    check((r.rc == 0) == (r.s != nullptr), as + ": " + mode_name(r.mode) + " made a sequence exactly when it returned 0" +
                                               (r.rc ? " (rc " + std::to_string(r.rc) + ": " + r.error + ")" : ""));
    if (r.s && r.s->binds_paged_slots()) {
      ++o.binders;
      o.binder = r.s;
    }
  }
  if (o.binders != 1) o.binder = nullptr;
  return o;
}

// A sequence on the slots: their owner, its planes the visits' kv_exact objects, its homes OWNER's geometry's.
void check_binder(flyx_bmodel* m, const Prices& prices, const flyx_seq* s, const std::string& as) {
  const Slots slots = slots_of(m);
  check(slots.claimed && slots.owner == s, as + ": the binder owns the slots");
  check(s->allow_paged_kv, as + ": the binder held the claim while it was built");
  const Bound b = bound_of(m, s);
  check(b.caches == prices.paged_homes && b.caches > 0,
        as + ": the binder put " + std::to_string(b.caches) + " caches on the slots, the " +
            std::to_string(prices.paged_homes) + " OWNER's geometry puts there");
  check(b.consistent, as + ": each binding is its visit's kv_exact K and V objects, at their VA, with room");
  check(b.others_outside, as + ": the binder's other caches lie in no kv_exact object");
  check(target_homes(m, s) == prices.owner.homes, as + ": the binder's homes are OWNER's geometry's");
}

// A sequence in its own memory: no claim held, no plane in a slot object, its homes OFF's geometry's, and (beside an
// owner) its arena holding the planes the owner's leaves to the slots.
void check_private(flyx_bmodel* m, const Prices& prices, const flyx_seq* s, const flyx_seq* owner,
                   const std::string& as) {
  const Bound b = bound_of(m, s);
  check(!s->allow_paged_kv && !s->binds_paged_slots() && b.caches == 0,
        as + ": built in its own memory (no claim held, nothing bound)");
  check(b.others_outside, as + ": none of its planes lies in a kv_exact object");
  check(target_homes(m, s) == prices.off.homes, as + ": its homes are OFF's geometry's");
  check(slots_of(m).owner != s, as + ": never the slots' owner");
  if (owner) {
    const Bound ob = bound_of(m, owner);
    check(s->arena_dev_bytes >= owner->arena_dev_bytes + ob.plane_bytes,
          as + ": its arena pays the " + std::to_string(ob.plane_bytes) + " B of planes the owner's leaves to the " +
              "slots (" + std::to_string(s->arena_dev_bytes) + " B against " + std::to_string(owner->arena_dev_bytes) +
              " B)");
  }
}

// ---- The cases ----

// The published slots priced: OWNER and a free LIVE bind them, OFF never; OFF alone takes no claim.  false: no slots a
// build binds, so the races would prove nothing.
bool check_prices(const flyx_backend_api* api, PagedModel& p, const Prices& prices) {
  check(prices.owner.rc == 0 && prices.live.rc == 0 && prices.off.rc == 0, "seq_kv_geometry in every mode");
  check(prices.owner.size.paged == 1 && prices.paged_homes > 0,
        "OWNER's dry build binds the published slots (" + std::to_string(prices.paged_homes) + " caches PAGED)");
  check(prices.off.size.paged == 0 && count_home(prices.off.homes, FLYX_KV_HOME_PAGED) == 0, "OFF's binds none");
  check(same_price(prices.live, prices.owner), "LIVE with the slots free prices as OWNER");
  check(prices.owner.size.device >= prices.owner.size.unpaged_device &&
            prices.owner.size.unpaged_device <= prices.off.size.unpaged_device,
        "OWNER prices the slots' planes, outside its own memory, which is at most OFF's");
  Seqs seqs(api);
  flyx_seq* s = nullptr;
  const flyx_seq_layout off = layout_of(FLYX_PAGED_KV_OFF);
  check(api->seq_new_in(p.m, &off, &s) == 0 && s, "OFF with the slots free: made");
  seqs.keep(s);
  if (s) check_private(p.m, prices, s, nullptr, "OFF with the slots free");
  check(!slots_of(p.m).claimed, "OFF takes no claim");
  return prices.owner.rc == 0 && prices.owner.size.paged == 1 && prices.paged_homes > 0;
}

// Two OWNERs and an OFF together, kept alive: one OWNER owns, the other FLYX_ERR_BUSY, OFF private.
void owner_race(const flyx_backend_api* api, PagedModel& p, const Prices& prices) {
  int refused_in_flight = 0;
  for (int round = 0; round < kRounds; ++round) {
    const std::string as = "OWNER, OWNER, OFF round " + std::to_string(round);
    Seqs seqs(api);
    const Outcome o =
        run_race(api, p.m, {FLYX_PAGED_KV_OWNER, FLYX_PAGED_KV_OWNER, FLYX_PAGED_KV_OFF}, &seqs, as);
    const Made* won = nullptr;
    const Made* busy = nullptr;
    int made = 0, refused = 0;
    for (const Made& r : o.made) {
      if (r.mode != FLYX_PAGED_KV_OWNER) continue;
      if (r.rc == 0 && r.s) {
        ++made;
        won = &r;
      } else if (r.rc == FLYX_ERR_BUSY && !r.s) {
        ++refused;
        busy = &r;
      }
    }
    check(made == 1 && refused == 1, as + ": exactly one OWNER made and one FLYX_ERR_BUSY (" + std::to_string(made) +
                                         " made, " + std::to_string(refused) + " busy)");
    if (busy) {
      check(busy->error.find("FLYX_PAGED_KV_OWNER") != std::string::npos, as + ": the refusal says why");
      if (won && busy->returned < won->returned) ++refused_in_flight;
    }
    check(o.binders == 1 && won && o.binder == won->s, as + ": the OWNER made is the one binder");
    if (won) check_binder(p.m, prices, won->s, as + ": OWNER");
    for (const Made& r : o.made) {
      if (r.mode != FLYX_PAGED_KV_OFF) continue;
      check(r.rc == 0 && r.s, as + ": OFF beside them made");
      if (r.s) check_private(p.m, prices, r.s, won ? won->s : nullptr, as + ": OFF");
    }
    if (round == 0 && won) {
      // The owner alive and no build in flight: OWNER still refused; the dry pricing as ABI 113 states it.
      flyx_seq* again = nullptr;
      const flyx_seq_layout owner = layout_of(FLYX_PAGED_KV_OWNER);
      check(api->seq_new_in(p.m, &owner, &again) == FLYX_ERR_BUSY && !again,
            as + ": a later OWNER beside the live owner is FLYX_ERR_BUSY, nothing made");
      seqs.keep(again);
      check(same_price(geometry(api, p.m, FLYX_PAGED_KV_OWNER), prices.owner), as + ": OWNER held prices as free");
      const Geometry live_held = geometry(api, p.m, FLYX_PAGED_KV_LIVE);
      check(live_held.size.paged == 0 && same_price(live_held, prices.off), as + ": LIVE held prices as OFF");
    }
    if (won) {
      seqs.release(won->s);
      check(!slots_of(p.m).claimed, as + ": the owner freed gives the slots back");
    }
  }
  std::printf("OWNER, OWNER, OFF: %d rounds, %d refused before the winner's build returned\n", kRounds,
              refused_in_flight);
}

// Two LIVEs together: one owns, the other private; then the owner freed: the private one not promoted, the slots
// claimed again by an OWNER, binding the same objects at the same cost.
void live_race(const flyx_backend_api* api, PagedModel& p, const Prices& prices) {
  for (int round = 0; round < kRounds; ++round) {
    const std::string as = "LIVE, LIVE round " + std::to_string(round);
    Seqs seqs(api);
    const Outcome o = run_race(api, p.m, {FLYX_PAGED_KV_LIVE, FLYX_PAGED_KV_LIVE}, &seqs, as);
    check(o.made[0].rc == 0 && o.made[1].rc == 0, as + ": both LIVEs made");
    check(o.binders == 1, as + ": exactly one binds the slots (" + std::to_string(o.binders) + " did)");
    if (!o.binder || !o.made[0].s || !o.made[1].s) continue;
    flyx_seq* owner = o.binder;
    flyx_seq* other = o.made[0].s == owner ? o.made[1].s : o.made[0].s;
    check(target_homes(p.m, owner) == prices.live.homes, as + ": the binder's homes are free LIVE's geometry's");
    check_binder(p.m, prices, owner, as + ": LIVE owner");
    check_private(p.m, prices, other, owner, as + ": LIVE beside it");
    if (round != 0) {
      seqs.release(owner);
      check(!slots_of(p.m).claimed, as + ": the owner freed gives the slots back");
      continue;
    }
    // The owner freed, the private sequence alive.
    const Bound first = bound_of(p.m, owner);
    const size_t owner_dev = owner->arena_dev_bytes;
    const std::vector<const void*> other_planes = bound_of(p.m, other).planes;
    const size_t other_dev = other->arena_dev_bytes, other_host = other->arena_host_bytes;
    seqs.release(owner);
    const Slots after = slots_of(p.m);
    check(!after.claimed && after.owner == nullptr, as + ": the owner freed: nobody holds the slots");
    check(!other->allow_paged_kv && !other->binds_paged_slots() && bound_of(p.m, other).planes == other_planes &&
              other->arena_dev_bytes == other_dev && other->arena_host_bytes == other_host,
          as + ": the private sequence is not promoted: its planes and its memory unchanged");
    check(same_price(geometry(api, p.m, FLYX_PAGED_KV_LIVE), prices.live), as + ": LIVE prices the free slots again");
    // Claimed again, the private sequence still alive.
    flyx_seq* again = nullptr;
    const flyx_seq_layout owner_layout = layout_of(FLYX_PAGED_KV_OWNER);
    check(api->seq_new_in(p.m, &owner_layout, &again) == 0 && again, as + ": an OWNER claims the slots again");
    seqs.keep(again);
    if (!again) continue;
    check_binder(p.m, prices, again, as + ": OWNER again");
    const Bound second = bound_of(p.m, again);
    check(second.k_ids == first.k_ids, as + ": the same kv_exact objects bound again");
    check(again->arena_dev_bytes == owner_dev && second.plane_bytes == first.plane_bytes,
          as + ": at the first owner's cost");
    check(!other->binds_paged_slots() && other->arena_dev_bytes == other_dev && slots_of(p.m).owner == again,
          as + ": the private sequence still in its own memory, the new owner the owner");
    flyx_seq* late = nullptr;
    const flyx_seq_layout live_layout = layout_of(FLYX_PAGED_KV_LIVE);
    check(api->seq_new_in(p.m, &live_layout, &late) == 0 && late, as + ": a LIVE beside the new owner made");
    seqs.keep(late);
    if (late) {
      check_private(p.m, prices, late, again, as + ": LIVE beside the new owner");
      check(late->arena_dev_bytes == other_dev && late->arena_host_bytes == other_host,
            as + ": two private sequences pay the same");
    }
    seqs.release(again);
    check(!slots_of(p.m).claimed, as + ": the new owner freed gives the slots back");
  }
}

// An OWNER, two LIVEs and an OFF together: one binder, the owner; an OWNER that did not bind was refused.
void mixed_race(const flyx_backend_api* api, PagedModel& p, const Prices& prices) {
  int owner_won = 0;
  for (int round = 0; round < kRounds; ++round) {
    const std::string as = "OWNER, LIVE, LIVE, OFF round " + std::to_string(round);
    Seqs seqs(api);
    const Outcome o = run_race(
        api, p.m, {FLYX_PAGED_KV_OWNER, FLYX_PAGED_KV_LIVE, FLYX_PAGED_KV_LIVE, FLYX_PAGED_KV_OFF}, &seqs, as);
    check(o.binders == 1, as + ": exactly one binds the slots (" + std::to_string(o.binders) + " did)");
    for (const Made& r : o.made) {
      if (r.mode == FLYX_PAGED_KV_OWNER) {
        const bool won = o.binder && r.s == o.binder;
        owner_won += won ? 1 : 0;
        check(won ? r.rc == 0 : (r.rc == FLYX_ERR_BUSY && !r.s), as + ": OWNER either owns the slots or is refused");
      } else {
        check(r.rc == 0 && r.s, as + ": " + mode_name(r.mode) + " made");
      }
    }
    if (!o.binder) continue;
    check_binder(p.m, prices, o.binder, as + ": the binder");
    for (const Made& r : o.made)
      if (r.s && r.s != o.binder) check_private(p.m, prices, r.s, o.binder, as + ": " + mode_name(r.mode));
    seqs.release(o.binder);
    check(!slots_of(p.m).claimed, as + ": the owner freed gives the slots back");
  }
  std::printf("OWNER, LIVE, LIVE, OFF: %d rounds, the OWNER owned in %d\n", kRounds, owner_won);
}

// ---- An OWNER's own layout across owners of other lengths ----

constexpr int32_t kShortCtx = kCtx / 4;  // a shorter owner a multi-session server opens (scheduler plan_for_capacity)

flyx_seq_layout owner_layout(int32_t ctx) {
  flyx_seq_layout layout = layout_of(FLYX_PAGED_KV_OWNER);
  layout.max_ctx = ctx;
  return layout;
}

// One bound cache's own layout: its slots (its ring, or its cap), its scale row (fp8: a float a head).
struct OwnCache {
  const KvBuf* kb;
  size_t slots, srow;
  bool fp8, ring;
};
std::vector<OwnCache> own_caches(const flyx_seq* s) {
  std::vector<OwnCache> out;
  for (const KvBuf& kb : s->kv) {
    if (kb.paged_k_id < 0 || kb.paged_v_id < 0) continue;
    const bool fp8 = kb.paged_k_scale_off > 0, ring = kb.ring > 0;
    out.push_back({&kb, size_t(ring ? kb.ring : kb.cap), fp8 ? size_t(kb.nkv) * sizeof(float) : 0, fp8, ring});
  }
  return out;
}

// Each bound cache in the session's own layout: kv_cap positions, its scale planes right after its own data planes
// (the walk's scale base for its geometry), its bytes inside each key's VA.
void check_own_layout(const flyx_bmodel* m, const flyx_seq* s, int64_t kv_cap, const std::string& as) {
  const paged::ObjectTable& table = m->paged->objects();
  const std::vector<OwnCache> caches = own_caches(s);
  check(!caches.empty(), as + ": binds the slots' planes");
  for (const OwnCache& c : caches) {
    const KvBuf& kb = *c.kb;
    check(kb.cap == kv_cap, as + ": a cache of its own kv_cap");
    if (c.fp8) {
      check(kb.paged_k_scale_off == c.slots * kb.row && kb.paged_v_scale_off == c.slots * kb.row,
            as + ": fp8 scales right after its own data plane");
      check(reinterpret_cast<const uint8_t*>(kb.ks) == static_cast<const uint8_t*>(kb.k) + kb.paged_k_scale_off &&
                reinterpret_cast<const uint8_t*>(kb.vs) == static_cast<const uint8_t*>(kb.v) + kb.paged_v_scale_off,
            as + ": its scale pointers at those offsets");
    }
    for (const int id : {kb.paged_k_id, kb.paged_v_id})
      check(c.slots * (kb.row + c.srow) <= table.get(id).va_bytes, as + ": its own bytes inside the key's VA");
  }
}

// Whether a pass step of each bound cache's visit refuses its planes under the live record, against kv_plane_live; the
// pointers go back to their fixed VAs after.  *refused_out: how many were refused.
void check_step_gate(const flyx_bmodel* m, flyx_seq* s, const std::string& as, int* refused_out = nullptr) {
  const paged::ObjectTable& table = m->paged->objects();
  int refused = 0;
  for (const OwnCache& c : own_caches(s)) {
    const KvBuf& kb = *c.kb;
    const bool live = paged::kv_plane_live(table.get(kb.paged_k_id).logical_bytes, c.slots, kb.row, c.fp8, c.srow,
                                           c.ring) &&
                      paged::kv_plane_live(table.get(kb.paged_v_id).logical_bytes, c.slots, kb.row, c.fp8, c.srow,
                                           c.ring);
    bool threw = false;
    try {
      paged::rebind_step_kv_pointers(m, s, kb.paged_visit);
    } catch (const std::exception&) {
      threw = true;
    }
    check(threw == !live, as + ": a step refuses its planes exactly when the live record lays them out otherwise");
    refused += threw ? 1 : 0;
  }
  paged::restore_fixed_kv_pointers(m, s);
  if (refused_out) *refused_out = refused;
}

void owner_geometry_case(const flyx_backend_api* api, const flyx::interfaces::Model& model) {
  for (const bool fp8 : {false, true}) {
    const std::string at = std::string(fp8 ? "fp8" : "binary16") + " owner layout";
    PagedModel p;
    std::string why;
    if (!open_paged(api, model, &p, &why, fp8)) {
      check(false, at + ": the tiny model with published slots: " + why);
      continue;
    }
    const Geometry long_price = geometry(api, p.m, FLYX_PAGED_KV_OWNER);
    flyx_seq_size short_size{}, long_size{};
    std::shared_ptr<const flyx::interfaces::SessionKvGeometry> short_g, long_g;
    if (!flyx::query_seq_geometry(api, p.m, owner_layout(kShortCtx), &short_size, &short_g, &why) ||
        !flyx::query_seq_geometry(api, p.m, owner_layout(kCtx), &long_size, &long_g, &why)) {
      check(false, at + ": geometry: " + why);
      continue;
    }
    check(short_size.kv_cap < long_size.kv_cap, at + ": the short owner holds fewer positions");
    Seqs seqs(api);

    // A short owner under the load's long layout: its own slots, its steps refused until its manifest is published.
    flyx_seq* short_s = nullptr;
    const flyx_seq_layout sl = owner_layout(kShortCtx);
    check(api->seq_new_in(p.m, &sl, &short_s) == 0 && short_s, at + ": a short OWNER is made under the long layout");
    seqs.keep(short_s);
    if (!short_s) continue;
    check_own_layout(p.m, short_s, short_size.kv_cap, at + ": short under long");
    int refused = 0;
    check_step_gate(p.m, short_s, at + ": short under long", &refused);
    if (fp8) check(refused > 0, at + ": short under long: its fp8 planes are refused before its own manifest");
    if (!publish_reservation(api, model, p.m, short_g, kShortCtx, fp8, &why)) {
      check(false, at + ": the short owner's manifest: " + why);
      continue;
    }
    check_step_gate(p.m, short_s, at + ": short under its own", &refused);
    check(refused == 0, at + ": short under its own manifest: every step takes its planes");
    bool synced = true;
    try {
      paged::sync_paged_kv_pointers(p.m, short_s);
    } catch (const std::exception&) {
      synced = false;
    }
    check(synced, at + ": short under its own manifest: its pointers sync");
    seqs.release(short_s);
    check(!slots_of(p.m).claimed, at + ": the short owner freed gives the slots back");

    // A long owner after the short layout: bound (the VA holds it) at the long layout's price, its steps refused under
    // the short record (fewer slots than its own), then used under its own manifest.
    check(same_price(geometry(api, p.m, FLYX_PAGED_KV_OWNER), long_price),
          at + ": OWNER priced the same under the short record as under the long one");
    flyx_seq* long_s = nullptr;
    const flyx_seq_layout ll = owner_layout(kCtx);
    const int rc = api->seq_new_in(p.m, &ll, &long_s);
    check(rc == 0 && long_s, at + ": a long OWNER is made after the short layout (rc " + std::to_string(rc) + ": " +
                                 (rc ? api->last_error() : "") + ")");
    seqs.keep(long_s);
    if (!long_s) continue;
    check_own_layout(p.m, long_s, long_size.kv_cap, at + ": long after short");
    check_step_gate(p.m, long_s, at + ": long under short", &refused);
    int linear = 0;
    for (const OwnCache& c : own_caches(long_s)) linear += c.ring ? 0 : 1;
    check(refused >= linear && linear > 0, at + ": long under short: every linear cache's step refused");
    if (!publish_reservation(api, model, p.m, long_g, kCtx, fp8, &why)) {
      check(false, at + ": the long owner's manifest: " + why);
      continue;
    }
    check_step_gate(p.m, long_s, at + ": long under its own", &refused);
    check(refused == 0, at + ": long under its own manifest: every step takes its planes");
    seqs.release(long_s);
    check(!slots_of(p.m).claimed, at + ": every owner freed");
  }
}

// ---- Snapshots of an OWNER before its own plan (runner.cpp snapshot_*, bind_kv.cpp paged_range_unmapped) ----

// Publishes `model`'s decode manifest for `geometry` (fp8 target caches) with every kv_exact object resident (phase 1,
// a decode plan): the planes the live plan activates, laid out as that geometry's record.
bool publish_decode_resident(const flyx_backend_api* api, const flyx::interfaces::Model& model, flyx_bmodel* m,
                             std::shared_ptr<const flyx::interfaces::SessionKvGeometry> geometry, int32_t context,
                             std::string* why) {
  flyx::interfaces::ManifestRequest req;
  req.phase = flyx::interfaces::ManifestPhase::decode;
  req.order = flyx::interfaces::ManifestOrder::pass_by_pass;
  req.rows = 1;
  req.pass_rows = 1;
  req.context = context;
  req.speculation = false;
  req.kv_format = flyx::kv_storage::KvFormat::fp8;
  req.kv_draft = false;
  req.kv_geometry = std::move(geometry);
  flyx::interfaces::ResourceManifest manifest =
      model.model_tree() ? model.generate_tree_manifest(req).manifest : model.resource_manifest(req);
  if (!manifest.refusal.empty()) return *why = "the model refused its decode manifest: " + manifest.refusal, false;
  if (m->paged) {
    using K = flyx::interfaces::ObjectKind;
    auto is_w = [](K k) {
      return k == K::embed_weights || k == K::dense_weights || k == K::head_weights || k == K::expert_group ||
             k == K::drafter_weights;
    };
    for (auto& obj : manifest.objects) {
      if (!is_w(obj.kind)) continue;
      const int tid = m->paged->find_object_by_key(obj.key);
      if (tid >= 0) {
        const uint64_t live_bytes = uint64_t(m->paged->objects().get(tid).logical_bytes);
        if (live_bytes > obj.bytes) obj.bytes = live_bytes;
      }
    }
    for (auto& step : manifest.steps) {
      for (auto& u : step.uses) {
        if (u.object >= 0 && size_t(u.object) < manifest.objects.size() &&
            is_w(manifest.objects[size_t(u.object)].kind) && u.offset == 0) {
          const uint64_t ob = manifest.objects[size_t(u.object)].bytes;
          if (ob > u.bytes) u.bytes = ob;
        }
      }
    }
  }
  flyx::plan::WalkPlan wp = flyx::test::keep_everything(manifest);
  wp.ownership.assign(manifest.objects.size(), flyx::plan::OwnershipPolicy::keep_host_for_streaming);
  const flyx::plan::WalkResult wr = flyx::plan::walk(manifest, wp);
  if (!wr.valid) return *why = std::string("decode walk: ") + (wr.error ? wr.error : "invalid"), false;
  flyx::plan::FlatResourcePlan flat = flyx::plan::flatten_resource_plan(manifest, wr, req, 0, nullptr, &wp);
  if (api->enter_decode(m, flat.c_pass()) != 0)
    return *why = std::string("enter_decode: ") + api->last_error(), false;
  return true;
}

// One piece the size of `bytes` (at least 4096): the host memory a snapshot of that size goes to and comes from.
struct OnePiece {
  std::vector<uint8_t> mem;
  void* ptr = nullptr;
  flyx_host_pieces view{};
  explicit OnePiece(uint64_t bytes) : mem(size_t(std::max<uint64_t>(4096, (bytes + 4095) / 4096 * 4096))) {
    ptr = mem.data();
    view = {&ptr, 1, 0, uint64_t(mem.size())};
  }
};

// A C ABI call that must return its error, never throw through: *threw says whether it did.
template <class Fn>
int no_throw(Fn&& fn, bool* threw) {
  *threw = false;
  try {
    return fn();
  } catch (...) {
    *threw = true;
    return 1;
  }
}

// A short fp8 OWNER under the load's long layout (its own plan not yet published, as Generation::begin loads a stored
// snapshot before the unified loop publishes the session's plan):
//   - paged_range_unmapped names exactly its planes' ranges without device pages, never memory outside every object;
//   - at position 0 (no K/V byte to move) checkpoint, snapshot_bytes, snapshot_save and snapshot_load go through: the
//     unmapped-range refusal is not a refusal of every snapshot;
//   - under a decode plan laying the planes out as the long record (resident), snapshot_bytes, snapshot_save and
//     snapshot_load return the binding's refusal through the C ABI (no exception), and the load leaves the position;
//   - the control: a long OWNER under that same plan (its own layout) takes snapshot_bytes, save and load.
void owner_snapshot_case(const flyx_backend_api* api, const flyx::interfaces::Model& model) {
  const std::string at = "fp8 owner snapshots";
  PagedModel p;
  std::string why;
  if (!open_paged(api, model, &p, &why, /*fp8=*/true)) return check(false, at + ": the tiny model with slots: " + why);
  flyx_seq_size short_size{}, long_size{};
  std::shared_ptr<const flyx::interfaces::SessionKvGeometry> short_g, long_g;
  if (!flyx::query_seq_geometry(api, p.m, owner_layout(kShortCtx), &short_size, &short_g, &why) ||
      !flyx::query_seq_geometry(api, p.m, owner_layout(kCtx), &long_size, &long_g, &why))
    return check(false, at + ": geometry: " + why);
  Seqs seqs(api);
  flyx_seq* s = nullptr;
  const flyx_seq_layout sl = owner_layout(kShortCtx);
  check(api->seq_new_in(p.m, &sl, &s) == 0 && s, at + ": a short OWNER is made under the long layout");
  seqs.keep(s);
  if (!s) return;

  // The classifier against the table, plane by plane, and outside every object.
  const paged::ObjectTable& table = p.m->paged->objects();
  int planes = 0, unmapped = 0;
  for (const OwnCache& c : own_caches(s)) {
    const KvBuf& kb = *c.kb;
    using Plane = std::pair<int, const void*>;
    for (const auto& [id, ptr] : {Plane{kb.paged_k_id, kb.k}, Plane{kb.paged_v_id, kb.v}}) {
      const bool mapped = table.device_range_resident_or_bound(id, 0, kb.row);
      const bool says = paged::paged_range_unmapped(p.m, static_cast<const uint8_t*>(ptr), kb.row);
      check(says == !mapped, at + ": paged_range_unmapped is the plane's first row without device pages");
      check(!paged::paged_range_unmapped(p.m, static_cast<const uint8_t*>(ptr), 0), at + ": zero bytes never are");
      ++planes;
      unmapped += says ? 1 : 0;
    }
  }
  check(planes > 0, at + ": the short owner binds planes");
  std::printf("%s: %d of %d planes without device pages under the load's reservation\n", at.c_str(), unmapped, planes);
  void* own = nullptr;
  if (cudaMalloc(&own, 4096) == cudaSuccess) {
    check(!paged::paged_range_unmapped(p.m, static_cast<const uint8_t*>(own), 4096),
          at + ": memory outside every object is never a paged range");
    cudaFree(own);
  }
  std::vector<uint8_t> host_mem(4096);
  check(!paged::paged_range_unmapped(p.m, host_mem.data(), host_mem.size()), at + ": host memory is never one");

  // Position 0 under the reservation: nothing of the planes moves, so every call goes through.
  bool threw = false;
  check(no_throw([&] { return api->checkpoint(s, 0); }, &threw) == 0 && !threw, at + ": a checkpoint at 0");
  uint64_t need = 0;
  int rc = no_throw([&] { return api->snapshot_bytes(s, 0, 0, &need); }, &threw);
  check(rc == 0 && !threw && need > 0, at + ": snapshot_bytes at 0 (rc " + std::to_string(rc) + ")");
  OnePiece snap(need);
  rc = no_throw([&] { return api->snapshot_save(s, 0, 0, &snap.view, need); }, &threw);
  check(rc == 0 && !threw, at + ": snapshot_save at 0 (rc " + std::to_string(rc) + ": " +
                               (rc < 0 ? api->last_error() : "") + ")");
  rc = no_throw([&] { return api->snapshot_load(s, &snap.view, need, 0); }, &threw);
  check(rc == 0 && !threw, at + ": snapshot_load at 0 (rc " + std::to_string(rc) + ": " +
                               (rc < 0 ? api->last_error() : "") + ")");

  // The long layout's decode plan: the short owner's planes resident, laid out otherwise.
  if (!publish_decode_resident(api, model, p.m, long_g, kCtx, &why)) return check(false, at + ": " + why);
  const int before = s->position;
  for (const char* call : {"snapshot_bytes", "snapshot_save", "snapshot_load"}) {
    const std::string name = call;
    rc = no_throw(
        [&] {
          uint64_t n = 0;
          if (name == "snapshot_bytes") return api->snapshot_bytes(s, 0, 0, &n);
          if (name == "snapshot_save") return api->snapshot_save(s, 0, 0, &snap.view, need);
          return api->snapshot_load(s, &snap.view, need, 0);
        },
        &threw);
    const std::string err = rc < 0 ? api->last_error() : "";
    check(!threw, at + ": " + name + " under another layout's decode plan returns, never throws through the C ABI");
    check(rc < 0 && err.find("paged K/V binding") != std::string::npos,
          at + ": " + name + " under another layout's decode plan is the binding's refusal (rc " + std::to_string(rc) +
              ": " + err + ")");
  }
  check(s->position == before, at + ": the refused load left the position");
  seqs.release(s);

  // The control: the long OWNER under its own layout's plan.
  flyx_seq* l = nullptr;
  const flyx_seq_layout ll = owner_layout(kCtx);
  check(api->seq_new_in(p.m, &ll, &l) == 0 && l, at + ": a long OWNER is made under its own decode plan");
  seqs.keep(l);
  if (!l) return;
  check(no_throw([&] { return api->checkpoint(l, 0); }, &threw) == 0 && !threw, at + ": control: a checkpoint at 0");
  uint64_t lneed = 0;
  rc = no_throw([&] { return api->snapshot_bytes(l, 0, 0, &lneed); }, &threw);
  check(rc == 0 && !threw, at + ": control: snapshot_bytes (rc " + std::to_string(rc) + ")");
  OnePiece lsnap(lneed);
  rc = no_throw([&] { return api->snapshot_save(l, 0, 0, &lsnap.view, lneed); }, &threw);
  check(rc == 0 && !threw, at + ": control: snapshot_save (rc " + std::to_string(rc) + ": " +
                               (rc < 0 ? api->last_error() : "") + ")");
  rc = no_throw([&] { return api->snapshot_load(l, &lsnap.view, lneed, 0); }, &threw);
  check(rc == 0 && !threw, at + ": control: snapshot_load (rc " + std::to_string(rc) + ": " +
                               (rc < 0 ? api->last_error() : "") + ")");
}

// A short fp8 OWNER's real K/V across a snapshot while the load's long reservation is live (its own plan unpublished, as
// at Generation::begin): positions [0, 37) of every bound plane, data and fp8 scales, at their homes (a plane without
// device pages: its object's host copy, committed as a streamed pass's write-back commits it; else its device pages).
//   - snapshot_save routes each range by object and offset (runner.cpp kv_routed) to that home; saved twice, the same;
//   - with the homes wiped (host ranges dropped as a fresh claim drops them, device pages zeroed) and the sequence reset,
//     snapshot_load restores every range's bytes to where it lives now, host ranges committed again: positive length,
//     non-zero bytes, the scales at the scale plane's offset;
//   - a save with one plane range in no home, and a delta load whose kept prefix has none, refuse through the C ABI
//     (no exception) with the range named, and the refused load leaves the position.
void owner_snapshot_restore_case(const flyx_backend_api* api, const flyx::interfaces::Model& model) {
  const std::string at = "fp8 owner restore";
  PagedModel p;
  std::string why;
  if (!open_paged(api, model, &p, &why, /*fp8=*/true)) return check(false, at + ": the tiny model with slots: " + why);
  Seqs seqs(api);
  flyx_seq* s = nullptr;
  const flyx_seq_layout sl = owner_layout(kShortCtx);
  check(api->seq_new_in(p.m, &sl, &s) == 0 && s, at + ": a short OWNER is made under the long reservation");
  seqs.keep(s);
  if (!s) return;
  paged::ObjectTable& table = p.m->paged->objects();
  constexpr int kPos = 37, kBegin = 8;
  struct Range {
    int id;
    size_t off, bytes;
    bool device, ring;
    std::vector<uint8_t> want;
  };
  std::vector<Range> ranges;
  for (const OwnCache& c : own_caches(s)) {
    const KvBuf& kb = *c.kb;
    const size_t n = size_t(c.ring ? std::min(kPos, kb.ring) : kPos);
    for (const int id : {kb.paged_k_id, kb.paged_v_id}) {
      ranges.push_back({id, 0, n * kb.row, false, c.ring, {}});
      if (c.fp8)
        ranges.push_back(
            {id, id == kb.paged_k_id ? kb.paged_k_scale_off : kb.paged_v_scale_off, n * c.srow, false, c.ring, {}});
    }
  }
  check(!ranges.empty(), at + ": the owner binds planes");
  int unmapped = 0;
  uint8_t seed = 17;
  for (Range& r : ranges) {
    r.want.resize(r.bytes);
    for (size_t i = 0; i < r.bytes; ++i) r.want[i] = uint8_t(1 + (seed + 13 * i + (i >> 7)) % 251);  // never 0
    seed = uint8_t(seed + 29);
    r.device = table.device_range_resident_or_bound(r.id, r.off, r.bytes);
    if (r.device) {
      check(cudaMemcpy(table.current_device_ptr(r.id, r.off, r.bytes), r.want.data(), r.bytes,
                       cudaMemcpyHostToDevice) == cudaSuccess,
            at + ": the plane's device bytes written");
    } else {
      ++unmapped;
      table.ensure_host_backing_range(r.id, r.off, r.bytes);
      std::memcpy(table.get(r.id).host_ptr() + r.off, r.want.data(), r.bytes);
      table.add_host_valid_range(r.id, r.off, r.bytes);
    }
  }
  std::printf("%s: %d of %zu plane ranges without device pages, read from their host copies\n", at.c_str(), unmapped,
              ranges.size());
  // The case's premise, asserted: under the load's reservation alone (its own plan unpublished) the owner's planes have
  // no device pages, so the host routes below run (a range of a linear cache among them, for the refusals at the end).
  check(unmapped > 0, at + ": planes without device pages under the load's reservation (the host routes are tested)");
  check(std::any_of(ranges.begin(), ranges.end(), [](const Range& r) { return !r.device && !r.ring; }),
        at + ": a linear cache's range among them");
  // Each range's home as a save reads it (paged_range_home), and the pointer the kernels hold names unmapped VA exactly
  // for the host-homed ones.
  for (const Range& r : ranges) {
    const paged::PagedHome home = paged::paged_range_home(p.m, r.id, r.off, r.bytes);
    check(home == (r.device ? paged::PagedHome::device : paged::PagedHome::host),
          at + ": '" + table.get(r.id).name + "' [" + std::to_string(r.off) + ", +" + std::to_string(r.bytes) +
              ") is read from " + (r.device ? "its device pages" : "its committed host copy"));
    check(paged::paged_range_unmapped(p.m, table.current_device_ptr(r.id, r.off, r.bytes), r.bytes) == !r.device,
          at + ": paged_range_unmapped names the host-homed ranges' VA, and only theirs");
  }
  set_params(s, kPos, 0, s->round);
  check(s->position == kPos, at + ": the sequence at 37");

  bool threw = false;
  check(no_throw([&] { return api->checkpoint(s, 0); }, &threw) == kPos && !threw, at + ": a checkpoint at 37");
  uint64_t need = 0;
  int rc = no_throw([&] { return api->snapshot_bytes(s, 0, 0, &need); }, &threw);
  check(rc == 0 && !threw && need > 0, at + ": snapshot_bytes at 37");
  OnePiece snap(need), again(need);
  rc = no_throw([&] { return api->snapshot_save(s, 0, 0, &snap.view, need); }, &threw);
  check(rc == kPos && !threw, at + ": snapshot_save at 37 (rc " + std::to_string(rc) + ": " +
                                  (rc < 0 ? api->last_error() : "") + ")");
  rc = no_throw([&] { return api->snapshot_save(s, 0, 0, &again.view, need); }, &threw);
  check(rc == kPos && snap.mem == again.mem, at + ": saved twice, the same bytes");
  uint64_t dneed = 0;
  check(api->snapshot_bytes(s, 0, kBegin, &dneed) == 0, at + ": a delta's size from 8");
  OnePiece delta(dneed);
  check(api->snapshot_save(s, 0, kBegin, &delta.view, dneed) == kPos, at + ": a delta snapshot from 8");

  // Wipe every home, reset, and load.
  for (const Range& r : ranges) {
    if (r.device) {
      check(cudaMemset(table.current_device_ptr(r.id, r.off, r.bytes), 0, r.bytes) == cudaSuccess, at + ": zeroed");
    } else {
      std::memset(table.get(r.id).host_ptr() + r.off, 0, r.bytes);
      table.clear_host_valid(r.id);
    }
  }
  for (const Range& r : ranges)
    if (!r.device)
      check(paged::paged_range_home(p.m, r.id, r.off, r.bytes) == paged::PagedHome::none &&
                !table.get(r.id).host_range_valid(r.off, r.bytes),
            at + ": a wiped host-homed range has no home (no valid read) before the load");
  check(api->rewind(s, 0, 0) == 1 && s->position == 0, at + ": reset to 0");
  rc = no_throw([&] { return api->snapshot_load(s, &snap.view, need, 0); }, &threw);
  check(rc == kPos && !threw, at + ": snapshot_load to 37 (rc " + std::to_string(rc) + ": " +
                                  (rc < 0 ? api->last_error() : "") + ")");
  for (const Range& r : ranges) {
    std::vector<uint8_t> got(r.bytes, 0);
    if (r.device) {
      check(cudaMemcpy(got.data(), table.current_device_ptr(r.id, r.off, r.bytes), r.bytes, cudaMemcpyDeviceToHost) ==
                cudaSuccess,
            at + ": read back");
    } else {
      check(table.get(r.id).host_range_valid(r.off, r.bytes) &&
                paged::paged_range_home(p.m, r.id, r.off, r.bytes) == paged::PagedHome::host,
            at + ": the restored host range is committed again (its home the host copy)");
      std::memcpy(got.data(), table.get(r.id).host_ptr() + r.off, r.bytes);
    }
    check(got == r.want, at + ": '" + table.get(r.id).name + "' [" + std::to_string(r.off) + ", +" +
                             std::to_string(r.bytes) + ") restored where it lives (" +
                             (r.device ? "device" : "host") + ")");
  }

  // Refusals, never throws: the first host-homed range of a linear cache dropped (a delta keeps its prefix; a ring's
  // load writes its every slot).
  const auto host_range =
      std::find_if(ranges.begin(), ranges.end(), [](const Range& r) { return !r.device && !r.ring; });
  if (host_range == ranges.end())
    return check(false, at + ": no host-homed range of a linear cache: the no-home refusals cannot be tested");
  table.clear_host_valid(host_range->id);
  check(paged::paged_range_home(p.m, host_range->id, host_range->off, host_range->bytes) == paged::PagedHome::none,
        at + ": the dropped range has no home (an invalid read)");
  rc = no_throw([&] { return api->snapshot_save(s, 0, 0, &again.view, need); }, &threw);
  std::string err = rc < 0 ? api->last_error() : "";
  check(!threw && rc < 0 && err.find("neither device pages nor a committed host copy") != std::string::npos,
        at + ": a save with a range in no home is refused (rc " + std::to_string(rc) + ": " + err + ")");
  const int before = s->position;
  rc = no_throw([&] { return api->snapshot_load(s, &delta.view, dneed, 0); }, &threw);
  err = rc < 0 ? api->last_error() : "";
  check(!threw && rc < 0 && err.find("keeps paged object") != std::string::npos,
        at + ": a delta whose kept prefix has no home is refused (rc " + std::to_string(rc) + ": " + err + ")");
  check(s->position == before, at + ": the refused delta left the position");
}

// ---- Rounds of an OWNER whose planes a plan published for another session leaves unmapped (runner.cpp
// refuse_unbacked_round, bind_kv.cpp paged_round_backed) ----

// Publishes `model`'s decode manifest for `geometry` (fp8 target caches) as a decode plan (phase 1) keeping every object
// resident, except, when !planes_resident, the visits' K/V planes, packed copies and ShortConv windows: lent, so the
// plan still lists them but maps none of them on the device and reads none from host memory. Lent, not streamed: a
// decode plan that streams an active object is refused by PagedRuntime::load_plan (captured graphs hold fixed
// pointers; decode objects must be resident, lent or host_read), and this publish must be accepted for the round
// guard to be exercised. Only visit-owned planes are lent (a model's own drafter planes keep their placement), and
// their step uses are dropped with them: no pass executes this manifest's steps, so walk/flatten emit no
// allocate/pull piece for a lent plane and nothing can map it. A geometry stating no visit planes (an OFF session's)
// has no such object to lend, so this changes nothing there.
// The general form: `lend(object)` says which of the visits' K/V planes, packed copies and ShortConv windows are lent
// (none: every one resident).
template <class Lend>
bool publish_decode_plan_lending(const flyx_backend_api* api, const flyx::interfaces::Model& model, flyx_bmodel* m,
                                 std::shared_ptr<const flyx::interfaces::SessionKvGeometry> geometry, int32_t context,
                                 Lend&& lend, std::string* why);

bool publish_decode_plan(const flyx_backend_api* api, const flyx::interfaces::Model& model, flyx_bmodel* m,
                         std::shared_ptr<const flyx::interfaces::SessionKvGeometry> geometry, int32_t context,
                         bool planes_resident, std::string* why) {
  return publish_decode_plan_lending(
      api, model, m, std::move(geometry), context,
      [&](const flyx::interfaces::ResourceObject&) { return !planes_resident; }, why);
}

template <class Lend>
bool publish_decode_plan_lending(const flyx_backend_api* api, const flyx::interfaces::Model& model, flyx_bmodel* m,
                                 std::shared_ptr<const flyx::interfaces::SessionKvGeometry> geometry, int32_t context,
                                 Lend&& lend, std::string* why) {
  flyx::interfaces::ManifestRequest req;
  req.phase = flyx::interfaces::ManifestPhase::decode;
  req.order = flyx::interfaces::ManifestOrder::pass_by_pass;
  req.rows = 1;
  req.pass_rows = 1;
  req.context = context;
  req.speculation = false;
  req.kv_format = flyx::kv_storage::KvFormat::fp8;
  req.kv_draft = false;
  req.kv_geometry = std::move(geometry);
  flyx::interfaces::ResourceManifest manifest =
      model.model_tree() ? model.generate_tree_manifest(req).manifest : model.resource_manifest(req);
  if (!manifest.refusal.empty()) return *why = "the model refused its decode manifest: " + manifest.refusal, false;
  if (m->paged) {
    using K = flyx::interfaces::ObjectKind;
    auto is_w = [](K k) {
      return k == K::embed_weights || k == K::dense_weights || k == K::head_weights || k == K::expert_group ||
             k == K::drafter_weights;
    };
    for (auto& obj : manifest.objects) {
      if (!is_w(obj.kind)) continue;
      const int tid = m->paged->find_object_by_key(obj.key);
      if (tid >= 0) {
        const uint64_t live_bytes = uint64_t(m->paged->objects().get(tid).logical_bytes);
        if (live_bytes > obj.bytes) obj.bytes = live_bytes;
      }
    }
    for (auto& step : manifest.steps) {
      for (auto& u : step.uses) {
        if (u.object >= 0 && size_t(u.object) < manifest.objects.size() &&
            is_w(manifest.objects[size_t(u.object)].kind) && u.offset == 0) {
          const uint64_t ob = manifest.objects[size_t(u.object)].bytes;
          if (ob > u.bytes) u.bytes = ob;
        }
      }
    }
  }
  flyx::plan::WalkPlan wp = flyx::test::keep_everything(manifest);
  wp.ownership.assign(manifest.objects.size(), flyx::plan::OwnershipPolicy::keep_host_for_streaming);
  using Kind = flyx::interfaces::ObjectKind;
  std::vector<char> lent_planes(manifest.objects.size(), 0);
  for (size_t i = 0; i < manifest.objects.size() && i < wp.keep.size(); ++i) {
    const Kind kind = manifest.objects[i].kind;
    if (manifest.objects[i].owner.kind == flyx::interfaces::OwnerKind::visit &&
        (kind == Kind::kv_exact || kind == Kind::kv_draft || kind == Kind::recurrent_state) &&
        lend(manifest.objects[i])) {
      wp.keep[i] = flyx::plan::Keep::lent;
      const int id = manifest.objects[i].id;
      if (id >= 0 && size_t(id) < lent_planes.size()) lent_planes[size_t(id)] = 1;
    }
  }
  for (auto& step : manifest.steps) {
    auto& uses = step.uses;
    uses.erase(std::remove_if(uses.begin(), uses.end(),
                              [&](const flyx::interfaces::StepUse& u) {
                                return u.object >= 0 && size_t(u.object) < lent_planes.size() &&
                                       lent_planes[size_t(u.object)] != 0;
                              }),
               uses.end());
  }
  const flyx::plan::WalkResult wr = flyx::plan::walk(manifest, wp);
  if (!wr.valid) return *why = std::string("decode walk: ") + (wr.error ? wr.error : "invalid"), false;
  flyx::plan::FlatResourcePlan flat = flyx::plan::flatten_resource_plan(manifest, wr, req, 0, nullptr, &wp);
  if (api->enter_decode(m, flat.c_pass()) != 0)
    return *why = std::string("enter_decode: ") + api->last_error(), false;
  return true;
}

// What a refused launch must leave as it was.
struct RoundState {
  int position;
  uint64_t seq_no, read_no, pending, from_graph, without_graph;
  bool operator==(const RoundState&) const = default;
};
RoundState round_state(const flyx_seq* s) {
  return {s->position, uint64_t(s->seq_no), uint64_t(s->read_no), uint64_t(s->pending.size()),
          uint64_t(s->graph_stats.from_graph), uint64_t(s->graph_stats.without_graph)};
}

// An fp8 OWNER (the load's layout) beside an OFF sequence, round plan width 0:
//   - under its own decode plan (planes resident) launch and launch_batch go out and read back (the control);
//   - under a decode plan of the same objects that maps none of its planes, and under the plan an OFF session's geometry
//     gives (no visit planes stated: as a session of other planes leaves the slots after its last request), launch and
//     launch_batch (the owner first and last) return the binding's refusal through the C ABI: no exception, no round of
//     any member queued (positions, ring counters and graph counts unchanged), and the device context intact; the OFF
//     sequence's own round goes out under that same plan (the refusal is the planes', not the session's);
//   - with its own plan published again, the owner's rounds go out again.
void owner_round_guard_case(const flyx_backend_api* api, const flyx::interfaces::Model& model) {
  const std::string at = "owner rounds under another plan";
  PagedModel p;
  std::string why;
  if (!open_paged(api, model, &p, &why, /*fp8=*/true)) return check(false, at + ": the tiny model with slots: " + why);
  flyx_seq_size own_size{}, off_size{};
  std::shared_ptr<const flyx::interfaces::SessionKvGeometry> own_g, off_g;
  if (!flyx::query_seq_geometry(api, p.m, owner_layout(kCtx), &own_size, &own_g, &why) ||
      !flyx::query_seq_geometry(api, p.m, layout_of(FLYX_PAGED_KV_OFF), &off_size, &off_g, &why))
    return check(false, at + ": geometry: " + why);
  const std::vector<flyx_node> nodes = model.round_program(0, -1, false);
  const flyx_program program{FLYX_PHASE_ROUND, 0, 1, int32_t(nodes.size()), nodes.data()};
  flyx_plan* raw = nullptr;
  if (api->lower(p.m, &program, &raw) != 0 || !raw)
    return check(false, at + ": lower a round: " + std::string(api->last_error()));
  std::unique_ptr<flyx_plan, decltype(api->plan_free)> round(raw, api->plan_free);
  Seqs seqs(api);
  flyx_seq *s = nullptr, *o = nullptr;
  const flyx_seq_layout sl = owner_layout(kCtx), ol = layout_of(FLYX_PAGED_KV_OFF);
  check(api->seq_new_in(p.m, &sl, &s) == 0 && s, at + ": an OWNER is made");
  seqs.keep(s);
  check(api->seq_new_in(p.m, &ol, &o) == 0 && o, at + ": an OFF sequence is made");
  seqs.keep(o);
  if (!s || !o) return;
  check(!own_caches(s).empty() && own_caches(o).empty(), at + ": the owner binds the slots' planes, OFF none");

  flyx_gen_params g{};
  g.top_p = 1.f;
  const flyx_gen_params* gens[] = {&g, &g};
  bool threw = false;
  // One launch of `who` (one sequence: launch; two: launch_batch), then each one's read.  0: all went out and read.
  const auto go = [&](std::vector<flyx_seq*> who) {
    flyx_plan* const plans[] = {round.get(), round.get()};
    int rc = who.size() == 1 ? api->launch(round.get(), who[0], &g)
                             : api->launch_batch(plans, who.data(), gens, int32_t(who.size()));
    for (flyx_seq* q : who) {
      flyx_round_result r{};
      if (rc == 0) rc = api->read(q, &r);
    }
    return rc;
  };
  const auto runs = [&](const std::string& as, std::vector<flyx_seq*> who) {
    const int rc = no_throw([&] { return go(who); }, &threw);
    check(rc == 0 && !threw, at + ": " + as + " (rc " + std::to_string(rc) + ": " + (rc ? api->last_error() : "") +
                                 ")");
  };
  const auto refused = [&](const std::string& as, std::vector<flyx_seq*> who) {
    const RoundState s0 = round_state(s), o0 = round_state(o);
    const int rc = no_throw([&] { return go(who); }, &threw);
    const std::string err = rc ? api->last_error() : "";
    check(!threw, at + ": " + as + " returns through the C ABI, never throws");
    check(rc != 0 && err.find("paged K/V binding: a round of this OWNER sequence") != std::string::npos,
          at + ": " + as + " is refused, the owner's planes named (rc " + std::to_string(rc) + ": " + err + ")");
    check(round_state(s) == s0 && round_state(o) == o0, at + ": " + as + ": no member's round queued");
    check(cudaDeviceSynchronize() == cudaSuccess, at + ": " + as + ": the device context intact");
  };

  if (!publish_decode_plan(api, model, p.m, own_g, kCtx, /*planes_resident=*/true, &why))
    return check(false, at + ": its own plan: " + why);
  runs("control: its round under its own plan", {s});
  runs("control: its batch with the OFF sequence", {o, s});
  check(s->paged_backed_epoch == p.m->paged->backing_epoch(), at + ": the check is kept for that plan");

  const struct {
    const char* name;
    bool off_geometry;
  } others[] = {{"a plan mapping none of its planes", false}, {"an OFF session's plan", true}};
  for (const auto& other : others) {
    const std::string as = other.name;
    if (!publish_decode_plan(api, model, p.m, other.off_geometry ? off_g : own_g, kCtx, /*planes_resident=*/false,
                             &why)) {
      check(false, at + ": " + as + ": " + why);
      continue;
    }
    check(s->paged_backed_epoch != p.m->paged->backing_epoch(), at + ": " + as + ": the kept check is stale");
    // Positive evidence this variant was published as intended and reached the guard below: every plane the owner
    // bound is still in the table, and none of it is backed (resident, host_read or device-mapped) under this plan.
    {
      const paged::ObjectTable& table = p.m->paged->objects();
      int planes = 0, unbacked = 0;
      const auto unbacked_plane = [&](int id, size_t off, size_t bytes) {
        return id >= 0 && size_t(id) < table.size() && !p.m->paged->is_resident_object(id) &&
               !p.m->paged->is_host_read_object(id) && !table.device_range_resident_or_bound(id, off, bytes);
      };
      for (const OwnCache& c : own_caches(s)) {
        const KvBuf& kb = *c.kb;
        const size_t plane = c.slots * kb.row;
        const size_t scales = c.slots * c.srow;
        using Plane = std::pair<int, size_t>;
        for (const auto& [id, scale_off] :
             {Plane{kb.paged_k_id, kb.paged_k_scale_off}, Plane{kb.paged_v_id, kb.paged_v_scale_off}}) {
          ++planes;
          unbacked += unbacked_plane(id, 0, plane) && (scale_off == 0 || unbacked_plane(id, scale_off, scales)) ? 1 : 0;
        }
      }
      for (const ShortConvBuf& sc : s->sconv) {
        if (!sc.paged || sc.paged_obj_id < 0) continue;
        ++planes;
        unbacked += unbacked_plane(sc.paged_obj_id, 0, size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float)) ? 1 : 0;
      }
      check(planes > 0 && unbacked == planes,
            at + ": " + as +
                ": every bound plane is listed and unbacked under this plan (not resident, not host_read, no device "
                "pages)");
      std::printf("%s: %s: %d of %d bound planes unbacked under the published plan\n", at.c_str(), as.c_str(), unbacked,
                  planes);
    }
    refused(as + ": launch", {s});
    refused(as + ": launch_batch, the owner last", {o, s});
    refused(as + ": launch_batch, the owner first", {s, o});
    refused(as + ": launch again (a refusal is not kept)", {s});
    runs(as + ": the OFF sequence's own round", {o});

    if (!publish_decode_plan(api, model, p.m, own_g, kCtx, /*planes_resident=*/true, &why)) {
      check(false, at + ": " + as + ": its own plan again: " + why);
      continue;
    }
    runs(as + ": its own plan again: launch", {s});
    runs(as + ": its own plan again: launch_batch", {s, o});
  }
}

// ---- An OWNER's rewind into its last round after another session's plan kept its state off the device (runner.cpp
// rewind, bind_kv.cpp paged_window_host_foldable and paged_fold_host_window) ----

// Every ShortConv window's round slot `slot`, read where it lives now: its device pages, else its committed host copy (a
// window with neither: a failed check, zero bytes).  *homes (optional): per window, 'd' (device) or 'h' (host).
std::vector<std::vector<uint8_t>> window_slots(const flyx_bmodel* m, const flyx_seq* s, int slot, std::string* homes,
                                               const std::string& as) {
  const paged::ObjectTable& table = m->paged->objects();
  std::vector<std::vector<uint8_t>> out;
  if (homes) homes->clear();
  check(cudaDeviceSynchronize() == cudaSuccess, as + ": the device idle before the windows are read");
  for (const ShortConvBuf& sc : s->sconv) {
    const size_t bytes = sc.w_stride * sizeof(float), off = size_t(slot) * bytes;
    std::vector<uint8_t> got(bytes, 0);
    char home = '?';
    if (!sc.paged || sc.paged_obj_id < 0) {
      if (cudaMemcpy(got.data(), reinterpret_cast<const uint8_t*>(sc.win) + off, bytes, cudaMemcpyDeviceToHost) ==
          cudaSuccess)
        home = 'd';
    } else if (table.device_range_resident_or_bound(sc.paged_obj_id, off, bytes)) {
      if (cudaMemcpy(got.data(), table.current_device_ptr(sc.paged_obj_id, off, bytes), bytes,
                     cudaMemcpyDeviceToHost) == cudaSuccess)
        home = 'd';
    } else if (table.get(sc.paged_obj_id).host_range_valid(off, bytes)) {
      std::memcpy(got.data(), table.get(sc.paged_obj_id).host_ptr() + off, bytes);
      home = 'h';
    }
    check(home != '?', as + ": every window's round slot has a home to read");
    if (homes) homes->push_back(home);
    out.push_back(std::move(got));
  }
  return out;
}

// An fp8 OWNER of a model with ShortConv layers (the tiny Inkling-2) beside an OFF sequence.  The OWNER takes kLead plain
// rounds from its anchor, then one round of kWide given drafts (the oracle: the greedy tokens plain rounds gave) that
// takes them all, so the round's replay holds kWide + 1 rows; a window keeps conv - 1 rows (3), fewer than kWide.  For
// every rewind into that round (rows 0: the old window alone; fewer than conv - 1: old rows and new ones; conv - 1 and
// more: replay rows alone):
//   - the control, under its own decode plan (every window on the device: the kernel folds): the rewind is taken (1),
//     each window's next round slot, and the next plain rounds' tokens (the greedy continuation);
//   - the same state, then an OFF session's decode plan published (another session's request publishing its home
//     between two of the owner's: the owner's state kept, every window without device pages and wholly in its host
//     copy) and a round of the OFF sequence under it, then the rewind (as Session::prepare runs it, before the owner's
//     request publishes its own home): taken (1, not the reset's 0); the windows still without device pages (folded in
//     their host copies); every window's next round slot the control's byte for byte, read from the host copy, through
//     a checkpoint of the unmapped windows, and on the device after its own plan is published again (bind_paged_kv's
//     replay); the next rounds' tokens the control's.
// Then a plan of its own geometry lending every other window (the kernel for those on the device, the host copy for the
// rest, in one rewind): the same.  Last, one window's host copy dropped under the OFF session's plan: no state to fold
// from, so the rewind is refused (0, the state reset, every host copy left the zero state) and the context is intact.
void owner_rewind_under_off_home_case(const flyx_backend_api* api, const flyx::interfaces::Model& model) {
  const std::string at = "owner rewind under another plan";
  PagedModel p;
  std::string why;
  if (!open_paged(api, model, &p, &why, /*fp8=*/true))
    return check(false, at + ": the ShortConv model with published slots: " + why);
  flyx_seq_size own_size{}, off_size{};
  std::shared_ptr<const flyx::interfaces::SessionKvGeometry> own_g, off_g;
  if (!flyx::query_seq_geometry(api, p.m, owner_layout(kCtx), &own_size, &own_g, &why) ||
      !flyx::query_seq_geometry(api, p.m, layout_of(FLYX_PAGED_KV_OFF), &off_size, &off_g, &why))
    return check(false, at + ": geometry: " + why);
  constexpr int kWide = 4, kLead = 2, kAfter = 3;
  constexpr int32_t kAnchor = 1;
  const std::vector<flyx_node> plain_nodes = model.round_program(0, -1, false);
  const std::vector<flyx_node> wide_nodes = model.round_program(kWide, -1, /*given=*/true);
  const flyx_program plain_program{FLYX_PHASE_ROUND, 0, 1, int32_t(plain_nodes.size()), plain_nodes.data()};
  const flyx_program wide_program{FLYX_PHASE_ROUND, kWide, kWide + 1, int32_t(wide_nodes.size()), wide_nodes.data()};
  flyx_plan *raw_plain = nullptr, *raw_wide = nullptr;
  if (api->lower(p.m, &plain_program, &raw_plain) != 0 || !raw_plain)
    return check(false, at + ": lower a plain round: " + std::string(api->last_error()));
  std::unique_ptr<flyx_plan, decltype(api->plan_free)> plain(raw_plain, api->plan_free);
  if (api->lower(p.m, &wide_program, &raw_wide) != 0 || !raw_wide)
    return check(false, at + ": lower a round of given drafts: " + std::string(api->last_error()));
  std::unique_ptr<flyx_plan, decltype(api->plan_free)> wide(raw_wide, api->plan_free);
  Seqs seqs(api);
  flyx_seq *s = nullptr, *o = nullptr;
  const flyx_seq_layout sl = owner_layout(kCtx), ol = layout_of(FLYX_PAGED_KV_OFF);
  check(api->seq_new_in(p.m, &sl, &s) == 0 && s, at + ": an OWNER is made");
  seqs.keep(s);
  check(api->seq_new_in(p.m, &ol, &o) == 0 && o, at + ": an OFF sequence is made");
  seqs.keep(o);
  if (!s || !o) return;
  int windows = 0, hist = 0;
  for (const ShortConvBuf& sc : s->sconv) {
    if (!sc.paged || sc.paged_obj_id < 0) continue;
    ++windows;
    hist = std::max(hist, sc.conv - 1);
  }
  check(windows > 0, at + ": the OWNER binds paged ShortConv windows (the case needs a model with ShortConv layers)");
  check(hist >= 1 && hist < kWide, at + ": a window keeps fewer rows (" + std::to_string(hist) +
                                       ") than the wide round's drafts: its rewinds take old rows, new ones, new alone");
  if (windows == 0 || hist < 1 || hist >= kWide) return;

  flyx_gen_params g{};
  g.top_p = 1.f;
  bool threw = false;
  // One round of `q` and its read, the result in *r.  0: it went out and was read.
  const auto round_of = [&](flyx_plan* plan, flyx_seq* q, flyx_round_result* r) {
    return no_throw(
        [&] {
          int rc = api->launch(plan, q, &g);
          if (rc == 0) rc = api->read(q, r);
          return rc;
        },
        &threw);
  };
  // Its own decode plan (every plane and window resident), or the OFF session's (none of the owner's stated).
  const auto publish = [&](const std::string& as, bool own) {
    const bool ok = publish_decode_plan(api, model, p.m, own ? own_g : off_g, kCtx, /*planes_resident=*/true, &why);
    check(ok, at + ": " + as + ": " + why);
    return ok;
  };
  // Each paged window: 'd' with device pages behind all of it, 'h' with none and its whole state in its host copy (what
  // the fold in the host copy takes), '?' else.
  const auto window_homes = [&] {
    const paged::ObjectTable& table = p.m->paged->objects();
    std::string h;
    for (const ShortConvBuf& sc : s->sconv) {
      if (!sc.paged || sc.paged_obj_id < 0) continue;
      const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
      const uint8_t* base = table.current_device_base_ptr(sc.paged_obj_id);
      if (table.device_range_resident_or_bound(sc.paged_obj_id, 0, win_bytes))
        h += 'd';
      else if (paged::paged_range_unmapped(p.m, base, win_bytes) &&
               paged::paged_window_host_foldable(p.m, sc.paged_obj_id, base, win_bytes))
        h += 'h';
      else
        h += '?';
    }
    return h;
  };
  const std::string on_device(size_t(windows), 'd'), in_host(size_t(windows), 'h');

  // The greedy tokens from the anchor, plain rounds under its own plan: oracle[p], the token at position p.
  if (!publish("its own plan", true)) return;
  std::vector<int32_t> oracle{kAnchor};
  check(api->rewind(s, 0, kAnchor) == 1, at + ": the owner at its anchor");
  for (int i = 0; i < kLead + kWide + kAfter + 1; ++i) {
    flyx_round_result r{};
    if (round_of(plain.get(), s, &r) != 0 || r.n_tokens != 1)
      return check(false, at + ": a plain round for the oracle (" + std::string(api->last_error()) + ")");
    oracle.push_back(r.tokens[0]);
  }
  if (api->set_oracle(s, oracle.data(), int32_t(oracle.size())) != 0)
    return check(false, at + ": set_oracle: " + std::string(api->last_error()));
  const auto greedy_after = [&](int32_t pos) {
    return std::vector<int32_t>(oracle.begin() + pos + 1, oracle.begin() + pos + 1 + kAfter);
  };

  // The owner at kLead + kWide + 1: kLead plain rounds from the anchor, then the wide round taking its kWide drafts.
  const auto build = [&](const std::string& as) {
    bool ok = api->rewind(s, 0, kAnchor) == 1;
    for (int i = 0; ok && i < kLead; ++i) {
      flyx_round_result r{};
      ok = round_of(plain.get(), s, &r) == 0 && r.n_tokens == 1 && r.tokens[0] == oracle[size_t(i + 1)];
    }
    flyx_round_result r{};
    ok = ok && round_of(wide.get(), s, &r) == 0 && r.n_tokens == kWide + 1 && r.n_accepted == kWide &&
         s->position == kLead + kWide + 1;
    for (int i = 0; ok && i <= kWide; ++i) ok = r.tokens[i] == oracle[size_t(kLead + 1 + i)];
    check(ok, at + ": " + as + ": the owner's rounds to " + std::to_string(kLead + kWide + 1) +
                  ", the wide round taking its drafts (the greedy tokens) (" + std::string(api->last_error()) + ")");
    return ok;
  };
  // The tokens of kAfter plain rounds from where the owner is.
  const auto after = [&](const std::string& as) {
    std::vector<int32_t> t;
    for (int i = 0; i < kAfter; ++i) {
      flyx_round_result r{};
      if (round_of(plain.get(), s, &r) != 0 || r.n_tokens != 1) {
        check(false, at + ": " + as + ": a round after the rewind (" + std::string(api->last_error()) + ")");
        break;
      }
      t.push_back(r.tokens[0]);
    }
    return t;
  };
  const auto rewind_to = [&](int32_t pos) {
    return no_throw([&] { return api->rewind(s, pos, oracle[size_t(pos)]); }, &threw);
  };

  struct Seen {
    std::vector<std::vector<uint8_t>> slots;
    std::vector<int32_t> tokens;
  };
  std::vector<Seen> control(size_t(kWide + 1));
  int matched = 0;
  for (int k = 0; k <= kWide; ++k) {
    const int32_t pos = kLead + k;
    const std::string as = "rows " + std::to_string(k) + " of the wide round (a rewind to " + std::to_string(pos) + ")";
    // The control: its own plan, every window on the device.
    if (!publish(as + ": control: its own plan", true) || !build(as + ": control")) continue;
    check(window_homes() == on_device, at + ": " + as + ": control: every window on the device");
    int rc = rewind_to(pos);
    check(rc == 1 && !threw && s->position == pos, at + ": " + as + ": control: the rewind is taken");
    if (rc != 1) continue;
    Seen& c = control[size_t(k)];
    c.slots = window_slots(p.m, s, flyx_round_slot(s->round), nullptr, at + ": " + as + ": control");
    c.tokens = after(as + ": control");
    check(c.tokens == greedy_after(pos), at + ": " + as + ": control: the rounds after it give the greedy tokens");

    // The same state, the OFF session's plan published and its round run, then the rewind.
    if (!publish(as + ": its own plan", true) || !build(as) || !publish(as + ": the OFF session's plan", false))
      continue;
    const std::string kept = window_homes();
    check(kept == in_host, at + ": " + as + ": under the OFF session's plan every window has no device page and its whole "
                                "state in its host copy (" + kept + ")");
    flyx_round_result r{};
    check(round_of(plain.get(), o, &r) == 0, at + ": " + as + ": the OFF sequence's round under its plan");
    rc = rewind_to(pos);
    check(rc == 1 && !threw && s->position == pos,
          at + ": " + as + ": under the OFF session's plan the rewind is taken (1), not reset (rc " + std::to_string(rc) +
              ", position " + std::to_string(s->position) + ": " + (rc < 0 ? api->last_error() : "") + ")");
    check(cudaDeviceSynchronize() == cudaSuccess, at + ": " + as + ": the device context intact");
    if (rc != 1) continue;
    check(window_homes() == in_host, at + ": " + as + ": the windows still off the device (folded in their host copies)");
    std::string homes;
    const auto got = window_slots(p.m, s, flyx_round_slot(s->round), &homes, at + ": " + as);
    check(int(std::count(homes.begin(), homes.end(), 'h')) == windows, at + ": " + as + ": read from the host copies");
    check(got == c.slots, at + ": " + as + ": every window's next round slot, in its host copy, is the control's");
    matched += got == c.slots ? 1 : 0;
    // A checkpoint of the unmapped windows reads that host copy (copy_checkpoint_state: paged_move from its home).
    rc = no_throw([&] { return api->checkpoint(s, 0); }, &threw);
    check(rc == pos && !threw, at + ": " + as + ": a checkpoint at the rewound position (rc " + std::to_string(rc) +
                                   ": " + (rc < 0 ? api->last_error() : "") + ")");
    if (rc == pos)
      for (size_t i = 0; i < s->sconv.size() && i < c.slots.size(); ++i)
        check(std::memcmp(s->sconv[i].ckp_win[0], c.slots[i].data(), c.slots[i].size()) == 0,
              at + ": " + as + ": the checkpoint's window " + std::to_string(i) + " is the control's");
    // Its own plan again: the publish puts the host copies back on the device (bind_paged_kv).
    if (!publish(as + ": its own plan again", true)) continue;
    check(window_homes() == on_device, at + ": " + as + ": its own plan again: every window on the device");
    check(window_slots(p.m, s, flyx_round_slot(s->round), nullptr, at + ": " + as + ": its own plan again") == c.slots,
          at + ": " + as + ": its own plan again: every window's slot on the device is the control's");
    check(after(as) == c.tokens, at + ": " + as + ": the rounds after it give the control's tokens");
  }
  check(matched == kWide + 1, at + ": every rewind into the round folded in the host copies as the kernel does (" +
                                  std::to_string(matched) + " of " + std::to_string(kWide + 1) + ")");
  // The comparisons are not of empty windows, nor of one window copied for every row count: history is there, and the
  // window after conv - 1 rows (replay rows alone) is not the one at the round's start (its old window alone).
  bool history = false;
  for (const Seen& c : control)
    for (const auto& w : c.slots) history = history || std::any_of(w.begin(), w.end(), [](uint8_t b) { return b != 0; });
  check(history, at + ": the windows hold history (not the zero state)");
  check(!control[0].slots.empty() && control[0].slots != control[size_t(hist)].slots,
        at + ": the window at the round's start differs from the one after conv - 1 rows (the replay's rows are in it)");

  // Every other window lent by a plan of its own geometry: some windows on the device, the rest in their host copies;
  // one rewind (fewer rows than conv - 1: old rows and new ones) folds each where it is.
  {
    const int k = std::max(1, hist - 1);
    const int32_t pos = kLead + k;
    const std::string as = "every other window lent (a rewind to " + std::to_string(pos) + ")";
    const auto lend_even = [](const flyx::interfaces::ResourceObject& obj) {
      return obj.kind == flyx::interfaces::ObjectKind::recurrent_state && obj.owner.index % 2 == 0;
    };
    bool ready = publish(as + ": its own plan", true) && build(as);
    if (ready) {
      ready = publish_decode_plan_lending(api, model, p.m, own_g, kCtx, lend_even, &why);
      check(ready, at + ": " + as + ": the plan lending them: " + why);
    }
    if (ready) {
      const std::string mixed = window_homes();
      check(mixed.find('d') != std::string::npos && mixed.find('h') != std::string::npos &&
                mixed.find('?') == std::string::npos,
            at + ": " + as + ": some windows on the device, the rest off it in their host copies (" + mixed + ")");
      const int rc = rewind_to(pos);
      check(rc == 1 && !threw && s->position == pos, at + ": " + as + ": the rewind is taken (rc " + std::to_string(rc) +
                                                         ": " + (rc < 0 ? api->last_error() : "") + ")");
      check(cudaDeviceSynchronize() == cudaSuccess, at + ": " + as + ": the device context intact");
      if (rc == 1) {
        check(window_homes() == mixed, at + ": " + as + ": every window folded where it was");
        check(window_slots(p.m, s, flyx_round_slot(s->round), nullptr, at + ": " + as) == control[size_t(k)].slots,
              at + ": " + as + ": every window's next round slot (on the device or in its host copy) is the control's");
        if (publish(as + ": its own plan again", true)) {
          check(window_slots(p.m, s, flyx_round_slot(s->round), nullptr, at + ": " + as + ": its own plan again") ==
                    control[size_t(k)].slots,
                at + ": " + as + ": its own plan again: every window's slot on the device is the control's");
          check(after(as) == control[size_t(k)].tokens, at + ": " + as + ": the rounds after it give the control's tokens");
        }
      }
    }
  }

  // One window's host copy dropped under the OFF session's plan: the rewind has no state to fold it from.
  {
    const int32_t pos = kLead + 1;
    const std::string as = "a window's host copy dropped (a rewind to " + std::to_string(pos) + ")";
    if (publish(as + ": its own plan", true) && build(as) && publish(as + ": the OFF session's plan", false)) {
      paged::ObjectTable& table = p.m->paged->objects();
      const auto first = std::find_if(s->sconv.begin(), s->sconv.end(),
                                      [](const ShortConvBuf& sc) { return sc.paged && sc.paged_obj_id >= 0; });
      table.clear_host_valid(first->paged_obj_id);
      const std::string homes = window_homes();
      check(!homes.empty() && homes[0] == '?' && homes.substr(1) == std::string(homes.size() - 1, 'h'),
            at + ": " + as + ": the window has no home, the others their host copies (" + homes + ")");
      const int rc = rewind_to(pos);
      check(rc == 0 && !threw && s->position == 0,
            at + ": " + as + ": the rewind is refused (0) and the state reset (rc " + std::to_string(rc) + ", position " +
                std::to_string(s->position) + ")");
      check(cudaDeviceSynchronize() == cudaSuccess, at + ": " + as + ": the device context intact");
      // The reset's zero state in every host copy left: no later pull, checkpoint or publish replays the history.
      for (const ShortConvBuf& sc : s->sconv) {
        if (!sc.paged || sc.paged_obj_id < 0) continue;
        const paged::ObjectRecord& rec = table.get(sc.paged_obj_id);
        for (const auto& [b, e] : rec.host_valid)
          check(std::all_of(rec.host_ptr() + b, rec.host_ptr() + e, [](uint8_t x) { return x == 0; }),
                at + ": " + as + ": '" + rec.name + "' host copy is the zero state after the reset");
      }
    }
  }
}

// The paged 2-bit draft's strata scratch at a short capacity.  The planner turns the draft on below any context bound
// of the backend's (a forced strata method, exact K/V spilling, a context past KvIndexerSpec::min_quality_ctx), and the
// live sequence then allocates the scratch outside its arena (ensure_paged_strata_scratch), so the quote counts it at
// every capacity: the same tiny model published with and without kv_draft objects, LIVE's quote with them is at least
// that scratch more (a quote that counted it only from 64K positions gives the two the same price), while the live
// build itself holds neither the scratch nor a sparse fetcher until the draft activates.
void paged_draft_scratch_case(const flyx_backend_api* api, const flyx::interfaces::Model& model) {
  const std::string at = "paged draft scratch";
  PagedModel plain, drafted;
  std::string why;
  if (!open_paged(api, model, &plain, &why)) {
    check(false, at + ": the tiny model published without kv_draft objects: " + why);
    return;
  }
  if (!open_paged(api, model, &drafted, &why, /*fp8=*/false, /*kv_draft=*/true)) {
    check(false, at + ": the tiny model published with kv_draft objects: " + why);
    return;
  }
  check(!paged::has_paged_kv_draft(plain.m), at + ": no kv_draft object published without kv_draft");
  if (!paged::has_paged_kv_draft(drafted.m)) {
    check(false, at + ": kv_draft objects published (tiny.flyx's full-attention caches declare a 2-bit draft)");
    return;
  }
  const Geometry without = geometry(api, plain.m, FLYX_PAGED_KV_LIVE);
  const Geometry with = geometry(api, drafted.m, FLYX_PAGED_KV_LIVE);
  check(without.rc == 0 && with.rc == 0, at + ": both LIVE quotes");
  if (without.rc != 0 || with.rc != 0) return;
  check(with.size.kv_cap == without.size.kv_cap && with.size.kv_cap < 65536,
        at + ": both at the same short capacity (" + std::to_string(with.size.kv_cap) + " positions)");

  Seqs seqs(api);
  flyx_seq* s = nullptr;
  const flyx_seq_layout live = layout_of(FLYX_PAGED_KV_LIVE);
  check(api->seq_new_in(drafted.m, &live, &s) == 0 && s, at + ": a LIVE sequence is made on the drafted model");
  seqs.keep(s);
  if (!s) return;
  const bool draft_bound =
      std::any_of(s->kv.begin(), s->kv.end(), [](const KvBuf& kb) { return kb.paged_draft_id >= 0; });
  check(draft_bound && s->paged_strata_nh > 0, at + ": the sequence binds a paged draft its strata attention reads");
  check(s->paged_strata_buf == nullptr && s->paged_strata_buf_bytes == 0 && !s->sparse_kv_fetcher,
        at + ": the live build allocates neither the scratch nor a sparse fetcher before the draft activates");
  check(s->dev_arena_off == s->dev_arena_cap, at + ": the live arena reserves no space for the lazy buffers");
  bool allocated = false;
  try {
    allocated = ensure_paged_strata_scratch(drafted.m, s, 0);
  } catch (const std::exception& e) {
    check(false, at + ": the draft's scratch: " + e.what());
  }
  const uint64_t scratch = s->paged_strata_buf_bytes;
  check(allocated && scratch > 0, at + ": the draft's activation allocates its scratch");
  check(with.size.device >= without.size.device + scratch,
        at + ": LIVE's quote with the draft (" + std::to_string(with.size.device) + " B) holds the " +
            std::to_string(scratch) + " B of scratch past the quote without it (" +
            std::to_string(without.size.device) + " B)");
  check(with.size.unpaged_device >= without.size.unpaged_device + scratch,
        at + ": the separate scratch is counted outside the paged slots");
  check(with.size.pinned > without.size.pinned, at + ": the sparse fetcher's pinned buffers are budgeted");
  seqs.release(s);
  check(!slots_of(drafted.m).claimed, at + ": the sequence freed gives the slots back");
}

}  // namespace

int main(int argc, char** argv) {
  // The second model has ShortConv layers (the tiny Inkling-2), which tiny.flyx (Qwen3.5) does not: the OWNER's rewind
  // under another session's plan is tested on it.
  if (argc != 3) return std::fprintf(stderr, "usage: cuda_seq_claim_test tiny.flyx tiny_inkling2.gguf\n"), 2;
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("cuda_seq_claim_test: SKIPPED (no CUDA device)\n");
    return 77;
  }
  if (!vmm_supported()) {
    std::printf("cuda_seq_claim_test: SKIPPED (no CUDA VMM: the backend makes no paged slots)\n");
    return 77;
  }
  const flyx_backend_api* api = flyx_backend_get_api();
  if (!api || !api->seq_kv_geometry || !flyx_backend_has_resource_plan(api))
    return std::fprintf(stderr, "the CUDA backend offers no seq_kv_geometry or resource plan hooks\n"), 2;
  flyx::ModelFile file;
  std::string err;
  if (!file.open(argv[1], &err)) return std::fprintf(stderr, "%s\n", err.c_str()), 2;
  const auto model = flyx::models::open(file, flyx::interfaces::ModelOptions{}, &err);
  if (!model) return std::fprintf(stderr, "%s\n", err.c_str()), 2;

  // Each case on a model of its own: a failure in one leaves nothing held in the next.
  using Case = void (*)(const flyx_backend_api*, PagedModel&, const Prices&);
  const struct {
    const char* name;
    Case run;
  } cases[] = {{"OWNER race", owner_race}, {"LIVE race", live_race}, {"mixed race", mixed_race}};
  bool first = true;
  for (const auto& c : cases) {
    PagedModel p;
    std::string why;
    if (!open_paged(api, *model, &p, &why)) {
      check(false, std::string(c.name) + ": the tiny model with published slots: " + why);
      continue;
    }
    const Prices prices = prices_of(api, p.m);
    if (first) {
      std::printf("tiny: %d kv_exact objects published, %d target caches on the slots under OWNER\n", p.kv_objects,
                  prices.paged_homes);
      first = false;
    }
    if (!check_prices(api, p, prices)) continue;
    c.run(api, p, prices);
    check(!slots_of(p.m).claimed, std::string(c.name) + ": every sequence freed, nobody holds the slots");
  }
  owner_geometry_case(api, *model);
  owner_snapshot_case(api, *model);
  owner_snapshot_restore_case(api, *model);
  owner_round_guard_case(api, *model);
  paged_draft_scratch_case(api, *model);

  flyx::ModelFile sconv_file;
  if (!sconv_file.open(argv[2], &err)) return std::fprintf(stderr, "%s\n", err.c_str()), 2;
  const auto sconv_model = flyx::models::open(sconv_file, flyx::interfaces::ModelOptions{}, &err);
  if (!sconv_model) return std::fprintf(stderr, "%s\n", err.c_str()), 2;
  owner_rewind_under_off_home_case(api, *sconv_model);
  return flyx::test::finish("cuda_seq_claim_test");
}
