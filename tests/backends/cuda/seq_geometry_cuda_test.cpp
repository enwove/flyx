// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ABI 113 on the CUDA backend, the tiny model: flyx_seq_layout::paged_kv and seq_kv_geometry against the sequences
// seq_new_in builds.  Before any resource plan (no paged runtime): LIVE and OFF size and place alike, every target cache
// where alloc_state put it; OWNER sizes the same bytes, binds nothing (paged 0), and reports FLYX_KV_HOME_PAGED for each
// cache alloc_state would bind to the slots (one layer, all on the device, VMM present); kv_cap, rows_cap, wide_rows and
// the homes are the real build's (flyx_seq::cap, rows_cap, kv_home; flyx_bmodel::wide_rows).  Every position in host
// memory: a cache in tiers is TIERED in every mode, never PAGED.  With a paged runtime that has no K/V objects: OWNER
// without a session id is refused with nothing made, LIVE and OFF build in their own memory, every mode is quoted as
// before the runtime, and two OWNER sessions live side by side bind nothing.  ABI 147's drafter homes, DFlash2's
// stacked cache on the tiny model: never PAGED under LIVE or OFF; under OWNER, PAGED exactly where the model tree
// declares its drafter's planes (KvSpec::drafter) and VMM is present, the same bytes built before they exist.  Needs a
// GPU.
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "models/model.h"
#include "tests/common/check.h"

#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

namespace {

using flyx::test::check;
using namespace flyx::cuda;

struct Geometry {
  int rc = -1;
  flyx_seq_size size{};
  std::vector<int32_t> homes;        // the target's caches'
  std::vector<int32_t> draft_homes;  // the drafters' caches', after the target's in seq_kv_geometry's array
};

Geometry geometry(const flyx_backend_api* api, flyx_bmodel* m, flyx_seq_layout layout, int mode) {
  layout.paged_kv = mode;
  Geometry g;
  flyx_seq_size count{};
  if ((g.rc = api->seq_kv_geometry(m, &layout, &count, nullptr, 0)) != 0) return g;
  std::vector<int32_t> homes(size_t(count.n_kv_home) + size_t(count.n_draft_kv_home), 0);
  g.rc = api->seq_kv_geometry(m, &layout, &g.size, homes.data(), int32_t(homes.size()));
  g.homes.assign(homes.begin(), homes.begin() + count.n_kv_home);
  g.draft_homes.assign(homes.begin() + count.n_kv_home, homes.end());
  return g;
}

std::vector<int32_t> target_homes(const flyx_bmodel* m, const flyx_seq* s) {
  std::vector<int32_t> out;
  for (size_t i = 0; i < s->kv_home.size() && i < m->states.kv.size(); ++i)
    if (!m->states.kv[i].draft) out.push_back(s->kv_home[i]);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return std::fprintf(stderr, "usage: seq_geometry_cuda_test tiny.flyx\n"), 2;
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx::ModelFile file;
  std::string err;
  if (!file.open(argv[1], &err)) return std::fprintf(stderr, "%s\n", err.c_str()), 2;
  const auto model = flyx::models::open(file, flyx::interfaces::ModelOptions{}, &err);
  if (!model) return std::fprintf(stderr, "%s\n", err.c_str()), 2;
  const flyx_model_desc& d = model->desc();
  flyx_open_options opts{};
  opts.max_ctx = 1024;
  flyx_bmodel* m = nullptr;
  if (api->open(&d, &opts, &m) != 0) return std::fprintf(stderr, "open: %s\n", api->last_error()), 2;
  check(api->seq_kv_geometry != nullptr, "the CUDA backend offers seq_kv_geometry");
  // ABI 113's expert_prior_scores (appended): offered, the table the core's size, and no signal where there is none:
  // bad arguments, a layer past the model's, and this open's layers (no mapped experts, so no profile read) leave out
  // as it was.
  check(flyx_backend_abi_compatible(api) && flyx_backend_has_expert_prior_scores(api),
        "the CUDA backend's table is the core's size and offers expert_prior_scores");
  if (api->expert_prior_scores) {
    double scores[4] = {7, 7, 7, 7};
    check(api->expert_prior_scores(nullptr, 0, scores, 4) < 0 && api->expert_prior_scores(m, -1, scores, 4) < 0 &&
              api->expert_prior_scores(m, 0, nullptr, 4) < 0 && api->expert_prior_scores(m, 0, scores, 0) < 0 &&
              api->expert_prior_scores(m, 1 << 20, scores, 4) < 0 && api->expert_prior_scores(m, 0, scores, 4) < 0 &&
              scores[0] == 7 && scores[3] == 7,
          "expert_prior_scores: refused arguments and a layer without a profile give no signal, out untouched");
  }
  // The steps of the model's own prefill program: the embedding, each layer in turn, the head, each at a workspace no
  // wider than a pass of those rows carves, whatever the open chose to stage (a split attention, a drafter's 8-bit
  // inputs made at load).
  check(flyx_backend_has_prefill_step_workspaces(api), "the CUDA backend states its prefill steps' workspaces");
  flyx::interfaces::ModelOptions with_dflash;
  with_dflash.drafter = "dflash2";
  const auto draft_model = flyx::models::open(file, with_dflash, &err);
  if (!draft_model) return std::fprintf(stderr, "open DFlash2: %s\n", err.c_str()), 2;
  for (const char* options : {"", "attention=split", "draft_weights=q8", "draft_weights=nvfp4"}) {
    flyx_open_options step_opts{};
    step_opts.max_ctx = 1024;
    step_opts.options = options;
    flyx_bmodel* step_m = nullptr;
    check(api->open(&draft_model->desc(), &step_opts, &step_m) == 0 && step_m,
          std::string("a model opens with options '") + options + "'");
    if (!step_m) continue;
    const std::vector<flyx_node> nodes = draft_model->prefill_program();
    uint64_t last = 0;
    for (const int32_t rows : {1, 16, 17, 65, 1024, 8192}) {
      std::vector<flyx_step_workspace> steps(nodes.size());
      int32_t n = 0;
      check(api->prefill_step_workspaces(step_m, nodes.data(), int32_t(nodes.size()), rows, rows, steps.data(), &n) ==
                    0 &&
                n > 0,
            std::string(options) + ": the steps of " + std::to_string(rows) + " rows");
      int32_t visits = 0, contexts = 0;
      uint64_t widest = 0;
      bool ordered = steps.front().kind == FLYX_RES_STEP_EMBED;
      for (int32_t i = 0; i < n; ++i) {
        const flyx_step_workspace& st = steps[size_t(i)];
        ordered = ordered && st.visit == (st.kind == FLYX_RES_STEP_LAYER ? visits++ : -1);
        contexts += st.kind == FLYX_RES_STEP_DRAFTER_CONTEXT;
        widest = std::max(widest, st.bytes);
      }
      check(ordered && visits > 0 && contexts == 1, std::string(options) + ": the embedding first, the layers in turn");
      check(widest > last && widest <= prefill_pass_workspace_bytes(step_m, rows),
            std::string(options) + ": a wider pass's steps carve more, never past the pass's own bound");
      last = widest;
    }
    api->close(step_m);
  }
  check(m->paged == nullptr, "no resource plan yet: no paged runtime");

  int32_t targets = 0;
  std::vector<int> layers;
  for (int i = 0; i < d.n_states; ++i)
    if (d.states[i].kind == FLYX_STATE_KV && !d.states[i].draft) ++targets, layers.push_back(d.states[i].layers);

  const flyx_seq_layout device{1024, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  const Geometry live = geometry(api, m, device, FLYX_PAGED_KV_LIVE);
  const Geometry off = geometry(api, m, device, FLYX_PAGED_KV_OFF);
  const Geometry own = geometry(api, m, device, FLYX_PAGED_KV_OWNER);
  check(live.rc == 0 && off.rc == 0 && own.rc == 0, "seq_kv_geometry in every mode");
  check(live.size.n_kv_home == targets && live.homes.size() == size_t(targets), "a home for each target cache");
  check(live.homes == off.homes && live.size.device == off.size.device && live.size.paged == 0 && off.size.paged == 0,
        "no paged runtime: LIVE is OFF, nothing bound");
  check(own.size.paged == 0 && own.size.device == live.size.device && own.size.kv_cap == live.size.kv_cap,
        "OWNER before the objects exist: the same build, nothing bound");
  if (vmm_supported() && !m->states.kv.empty()) {
    // The tiny caches pair up for tiered storage: caches of one row size share stagings, so a cache alone of its size
    // stays on the device.  Give one a row size no other cache has (head dim 512) for these dry quotes so its K and V
    // use linear demand buffers.
    auto& cache = m->states.kv.front();
    const int saved_hd = cache.hd;
    cache.hd = 512;
    auto large = device;
    large.max_ctx = 131072;
    const auto full = geometry(api, m, large, FLYX_PAGED_KV_OFF);
    large.demand_end = 127;
    const auto short_quote = geometry(api, m, large, FLYX_PAGED_KV_OFF);
    cache.hd = saved_hd;
    check(full.rc == 0 && short_quote.rc == 0 &&
              short_quote.size.demand_device > 0 && short_quote.size.demand_device < full.size.demand_device &&
              short_quote.size.device == full.size.device &&
              short_quote.size.unpaged_device == full.size.unpaged_device &&
              short_quote.size.kv_cap == full.size.kv_cap,
          "short active end reduces linear pages without changing capacity or fixed charges");
  }
  int priced = 0;
  for (size_t i = 0; i < live.homes.size(); ++i) {
    const bool would_bind = live.homes[i] == FLYX_KV_HOME_ARENA && layers[i] == 1 && vmm_supported();
    check(own.homes[i] == (would_bind ? FLYX_KV_HOME_PAGED : live.homes[i]),
          "OWNER: cache " + std::to_string(i) + " PAGED exactly where it would bind the slots");
    priced += own.homes[i] == FLYX_KV_HOME_PAGED;
    check(live.homes[i] >= FLYX_KV_HOME_PAGED && live.homes[i] <= FLYX_KV_HOME_TIERED, "a home is a FLYX_KV_HOME_*");
  }
  std::printf("tiny: %d target caches, %d PAGED under OWNER, kv_cap %lld rows_cap %d wide_rows %d\n", targets, priced,
              (long long)live.size.kv_cap, live.size.rows_cap, live.size.wide_rows);

  // Materialize weights-only (no paged KV objects) so seq_new_in can build sessions while KV objects remain absent.
  {
    using namespace flyx::interfaces;
    auto geom = std::make_shared<SessionKvGeometry>();
    geom->kv_cap = live.size.kv_cap;
    geom->rows_cap = live.size.rows_cap;
    geom->wide_rows = live.size.wide_rows;
    geom->draft_ring_slots = live.size.draft_ring_slots;
    geom->paged_kv_mode = PagedKvMode::off;
    geom->cache_home.assign(size_t(targets), KvHome::arena);
    ManifestRequest mreq{};
    mreq.phase = ManifestPhase::decode;
    mreq.rows = mreq.pass_rows = mreq.round_rows = 1;
    mreq.context = 1024;
    mreq.speculation = true;
    mreq.expert_group = 1;
    mreq.kv_geometry = geom;
    auto gm = model->generate_tree_manifest(mreq, {});
    auto& man = gm.manifest;
    check(!man.objects.empty(), "tiny manifest non-empty");
    auto wp = flyx::plan::floor_plan(man);
    wp.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
    const auto wr = flyx::plan::walk(man, wp);
    const auto arena = flyx::plan::plan_stream_arena(man, wp, wr);
    std::vector<uint64_t> probed(man.objects.size(), 0);
    {
      auto flat3 = flyx::plan::flatten_resource_plan(man, wr, mreq, 0, nullptr, &wp, &arena);
      flyx_res_layout res_layout = flat3.make_layout();
      res_layout.out_object_bytes = probed.data();
      check(api->reserve_resources(m, &res_layout) == 0,
            std::string("materialize tiny weights (reserve): ") + api->last_error());
    }
    for (size_t i = 0; i < man.objects.size(); ++i)
      if (probed[i] > 0) man.objects[i].bytes = probed[i];
    for (auto& st : man.steps)
      for (auto& u : st.uses)
        if (u.object >= 0 && size_t(u.object) < probed.size() && probed[size_t(u.object)] > 0)
          u.bytes = probed[size_t(u.object)];
    const auto wr2 = flyx::plan::walk(man, wp);
    const auto arena2 = flyx::plan::plan_stream_arena(man, wp, wr2);
    auto flat2 = flyx::plan::flatten_resource_plan(man, wr2, mreq, 0, nullptr, &wp, &arena2);
    const flyx_res_layout place_layout = flat2.make_layout();
    check(api->place_weights(m, &place_layout) == 0,
          std::string("materialize tiny weights (place): ") + api->last_error());
  }

  {
    flyx_seq_layout layout = device;
    flyx_seq* s = nullptr;
    check(api->seq_new_in(m, &layout, &s) == 0 && s, "a LIVE session");
    if (s) {
      check(live.size.kv_cap == s->cap && live.size.rows_cap == s->rows_cap && live.size.wide_rows == m->wide_rows &&
                live.size.draft_ring_slots == s->dring.slots(),
            "the dry quote matches the live session's cache and drafter geometry");
      check(target_homes(m, s) == live.homes, "the homes are where the real build put the caches");
      api->seq_free(s);
    }
  }

  const flyx_seq_layout hosted{1024, 0, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  const Geometry h_off = geometry(api, m, hosted, FLYX_PAGED_KV_OFF);
  const Geometry h_own = geometry(api, m, hosted, FLYX_PAGED_KV_OWNER);
  check(h_off.rc == 0 && h_own.rc == 0, "geometry with every position in host memory");
  int tiered = 0;
  for (size_t i = 0; i < h_off.homes.size() && i < h_own.homes.size(); ++i) {
    tiered += h_off.homes[i] == FLYX_KV_HOME_TIERED;
    if (h_off.homes[i] == FLYX_KV_HOME_TIERED)
      check(h_own.homes[i] == FLYX_KV_HOME_TIERED, "a cache in tiers is never the slots', OWNER or not");
  }
  std::printf("tiny, every position in host memory: %d target caches in tiers\n", tiered);

  // A paged runtime with no KV objects (weights-only manifest above).
  {
    flyx_seq_layout layout = device;
    layout.paged_kv = FLYX_PAGED_KV_OWNER;
    flyx_seq* s = nullptr;
    check(api->seq_new_in(m, &layout, &s) == -1 && !s, "OWNER without a session id is refused, nothing made");
    check(std::string(api->last_error()).find("session id") != std::string::npos, "it says why");
    for (int mode : {FLYX_PAGED_KV_LIVE, FLYX_PAGED_KV_OFF}) {
      layout.paged_kv = mode;
      check(api->seq_new_in(m, &layout, &s) == 0 && s && !s->allow_paged_kv && !s->binds_paged_slots(),
            std::string(mode ? "OFF" : "LIVE") + " builds in its own memory");
      if (s) api->seq_free(s), s = nullptr;
    }
    const Geometry dry_own = geometry(api, m, device, FLYX_PAGED_KV_OWNER);
    const Geometry dry_live = geometry(api, m, device, FLYX_PAGED_KV_LIVE);
    check(dry_own.homes == own.homes && dry_live.homes == live.homes,
          "OWNER still prices the slots before their objects exist, LIVE none");
  }
  {
    flyx_seq_layout layout = device;
    layout.paged_kv = FLYX_PAGED_KV_OWNER;
    flyx_seq* pair[2] = {};
    for (int i = 0; i < 2; ++i) {
      layout.session_id = uint64_t(i) + 1;
      flyx_seq*& s = pair[i];
      check(api->seq_new_in(m, &layout, &s) == 0 && s && s->allow_paged_kv && s->session_id == layout.session_id &&
                !s->binds_paged_slots(),
            "OWNER session " + std::to_string(i + 1) + ": made, binds nothing (no objects)");
    }
    for (flyx_seq* s : pair)
      if (s) api->seq_free(s);
  }
  {
    flyx::interfaces::ModelOptions with_dflash;
    with_dflash.drafter = "dflash2";
    const auto dflash = flyx::models::open(file, with_dflash, &err);
    flyx_bmodel* dm = nullptr;
    check(dflash && api->open(&dflash->desc(), &opts, &dm) == 0 && dm, "a DFlash2 model opens");
    if (dm) {
      const Geometry d_live = geometry(api, dm, device, FLYX_PAGED_KV_LIVE);
      const Geometry d_off = geometry(api, dm, device, FLYX_PAGED_KV_OFF);
      const Geometry d_own = geometry(api, dm, device, FLYX_PAGED_KV_OWNER);
      std::vector<const KvSpec*> drafts;
      for (const KvSpec& k : dm->states.kv)
        if (k.draft) drafts.push_back(&k);
      check(d_live.rc == 0 && d_off.rc == 0 && d_own.rc == 0 && !drafts.empty() &&
                d_live.draft_homes.size() == drafts.size() && d_off.draft_homes.size() == drafts.size() &&
                d_own.draft_homes.size() == drafts.size(),
            "DFlash2: a home for each drafter cache in every mode");
      int declared = 0, paged = 0;
      for (size_t i = 0; i < drafts.size() && i < d_own.draft_homes.size(); ++i) {
        const KvSpec& k = *drafts[i];
        declared += k.drafter >= 0;
        paged += d_own.draft_homes[i] == FLYX_KV_HOME_PAGED;
        check(d_live.draft_homes[i] != FLYX_KV_HOME_PAGED && d_off.draft_homes[i] == d_live.draft_homes[i],
              "DFlash2: LIVE and OFF keep drafter cache " + std::to_string(i) + " where the build puts it");
        check(d_own.draft_homes[i] == (k.drafter >= 0 && vmm_supported() ? FLYX_KV_HOME_PAGED : d_live.draft_homes[i]),
              "DFlash2 OWNER: drafter cache " + std::to_string(i) + " PAGED exactly where its planes are declared");
      }
      check(declared == int(drafts.size()), "DFlash2: the model tree declares its stacked cache's planes");
      check(d_own.size.paged == 0 && d_own.size.device == d_live.size.device,
            "DFlash2 OWNER before its drafter's planes exist: the same build, nothing bound");
      std::printf("tiny DFlash2: %zu drafter caches, %d PAGED under OWNER\n", drafts.size(), paged);
      api->close(dm);
    }
  }
  flyx_seq_layout bad = device;
  bad.paged_kv = 3;
  flyx_seq_size size{};
  flyx_seq* s = nullptr;
  check(api->seq_size(m, &bad, &size) != 0 && api->seq_new_in(m, &bad, &s) != 0 && !s, "a mode past OWNER refused");
  int32_t one = 0;
  check(api->seq_kv_geometry(m, &device, &size, nullptr, 1) != 0 &&
            api->seq_kv_geometry(m, &device, &size, &one, -1) != 0,
        "a NULL array with n > 0, and n < 0, refused");
  api->close(m);
  return flyx::test::finish("seq_geometry_cuda_test");
}
