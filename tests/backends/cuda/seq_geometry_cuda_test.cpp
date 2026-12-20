// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ABI 113 on the CUDA backend, the tiny model: flyx_seq_layout::paged_kv and seq_kv_geometry against the sequences
// seq_new_in builds.  Before any resource plan (no paged runtime): LIVE and OFF size and place alike, every target cache
// where alloc_state put it; OWNER sizes the same bytes, binds nothing (paged 0), and reports FLYX_KV_HOME_PAGED for each
// cache alloc_state would bind to the slots (one layer, all on the device, VMM present); kv_cap, rows_cap, wide_rows and
// the homes are the real build's (flyx_seq::cap, rows_cap, kv_home; flyx_bmodel::wide_rows).  Every position in host
// memory: a cache in tiers is TIERED in every mode, never PAGED.  With a paged runtime and the slots held (a build in
// flight, then an owner): OWNER's seq_new_in is FLYX_ERR_BUSY with nothing made, LIVE and OFF build in their own
// memory, an OWNER dry sizing still prices the slots free; given back, OWNER builds, binds nothing (no objects) and
// leaves them free.  Needs a GPU.
#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "models/model.h"
#include "tests/common/check.h"

#include <cstdio>
#include <memory>
#include <mutex>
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
  std::vector<int32_t> homes;
};

Geometry geometry(const flyx_backend_api* api, flyx_bmodel* m, flyx_seq_layout layout, int mode) {
  layout.paged_kv = mode;
  Geometry g;
  flyx_seq_size count{};
  if ((g.rc = api->seq_kv_geometry(m, &layout, &count, nullptr, 0)) != 0) return g;
  g.homes.assign(size_t(count.n_kv_home), 0);
  g.rc = api->seq_kv_geometry(m, &layout, &g.size, g.homes.data(), count.n_kv_home);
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
  // ABI 113's prefill workspace minimum on the same open model: the default (auto/flash) attention names no
  // floor at any width, and only a layer step under the forced split attention names one (the widest carve); the
  // embedding's and head's steps name the generic carve only for a model whose HC EXPAND / COLLAPSE runs in them
  // (regions/step_spans.h), which the tiny model has not.
  check(api->prefill_workspace_minimum != nullptr, "the CUDA backend offers prefill_workspace_minimum");
  if (api->prefill_workspace_minimum) {
    for (const int32_t rows : {64, 65, 74, 8192}) {
      uint64_t floor_bytes = 12345;
      check(api->prefill_workspace_minimum(m, rows, 0, FLYX_RES_STEP_LAYER, &floor_bytes) == 0 && floor_bytes == 0,
            "default attention: no floor at " + std::to_string(rows) + " rows");
    }
    flyx_open_options split_opts{};
    split_opts.max_ctx = 1024;
    split_opts.options = "attention=split";
    flyx_bmodel* split_m = nullptr;
    check(api->open(&d, &split_opts, &split_m) == 0 && split_m, "a split-attention model opens");
    if (split_m) {
      uint64_t at65 = 0;
      for (const int32_t rows : {64, 65, 74, 8192}) {
        uint64_t floor_bytes = 0;
        check(api->prefill_workspace_minimum(split_m, rows, 0, FLYX_RES_STEP_LAYER, &floor_bytes) == 0 &&
                  floor_bytes == prefill_max_workspace_bytes(split_m, rows, 0) && floor_bytes > 0,
              "split: a layer step's floor is the widest carve at " + std::to_string(rows) + " rows");
        if (rows == 65) at65 = floor_bytes;
        if (rows == 8192)
          check(floor_bytes > at65, "split: the floor grows past a round's rows (8192 over 65)");
      }
      uint64_t floor_bytes = 12345;
      check(api->prefill_workspace_minimum(split_m, 8192, 8192, FLYX_RES_STEP_LAYER, &floor_bytes) == 0 &&
                floor_bytes == prefill_max_workspace_bytes(split_m, 8192, 8192),
            "split: enclosing rows are the layer-major pass's width");
      floor_bytes = 12345;
      check(api->prefill_workspace_minimum(split_m, 8192, 0, -1, &floor_bytes) == 0 &&
                floor_bytes == prefill_max_workspace_bytes(split_m, 8192, 0),
            "split: any-kind names the layer floor");
      for (const int32_t kind : {FLYX_RES_STEP_EMBED, FLYX_RES_STEP_HEAD, FLYX_RES_STEP_DRAFTER_ROUND}) {
        floor_bytes = 12345;
        check(api->prefill_workspace_minimum(split_m, 8192, 0, kind, &floor_bytes) == 0 && floor_bytes == 0,
              "split: without hyper-connections (the tiny model) non-context non-layer steps name no floor");
      }
      {
        floor_bytes = 0;
        check(api->prefill_workspace_minimum(split_m, 8192, 0, FLYX_RES_STEP_DRAFTER_CONTEXT, &floor_bytes) == 0 &&
                  floor_bytes > 0,
              "split: tiny model's paged non-HC MTP context names its generic split-attention floor");
      }
      check(api->prefill_workspace_minimum(split_m, 0, 0, FLYX_RES_STEP_LAYER, &floor_bytes) != 0 &&
                api->prefill_workspace_minimum(split_m, 65, -1, FLYX_RES_STEP_LAYER, &floor_bytes) != 0 &&
                api->prefill_workspace_minimum(split_m, 65, 0, 99, &floor_bytes) != 0 &&
                api->prefill_workspace_minimum(split_m, 65, 0, FLYX_RES_STEP_LAYER, nullptr) != 0 &&
                api->prefill_workspace_minimum(nullptr, 65, 0, FLYX_RES_STEP_LAYER, &floor_bytes) != 0,
            "split: rows 0, negative enclosing, a kind past the enum and NULL arguments refused");
      api->close(split_m);
    }
    // hc_quant=1 floors the projections it made Q8_0, not the option: the tiny model has no hyper-connections, so
    // the load converts nothing and no step kind names a floor at any width, the 8-bit prefill parts' (past 16
    // rows) included (tests/e2e/qwen4exp_test.cpp asks the floor of a model that has them).
    flyx_open_options hcq_opts{};
    hcq_opts.max_ctx = 1024;
    hcq_opts.options = "hc_quant=1";
    flyx_bmodel* hcq_m = nullptr;
    check(api->open(&d, &hcq_opts, &hcq_m) == 0 && hcq_m, "an hc_quant=1 model opens");
    if (hcq_m) {
      for (const int32_t rows : {16, 24, 8192})
        for (const int32_t kind : {-1, int32_t(FLYX_RES_STEP_LAYER), int32_t(FLYX_RES_STEP_EMBED),
                                   int32_t(FLYX_RES_STEP_HEAD), int32_t(FLYX_RES_STEP_DRAFTER_CONTEXT)}) {
          uint64_t floor_bytes = 12345;
          check(api->prefill_workspace_minimum(hcq_m, rows, 0, kind, &floor_bytes) == 0 && floor_bytes == 0,
                "hc_quant=1 without hyper-connections: no floor for step kind " + std::to_string(kind) + " at " +
                    std::to_string(rows) + " rows");
        }
      api->close(hcq_m);
    }
    // draft_weights=q8 makes the tiny model's drafter linears Q8_0 at load beside its bf16 target: 8-bit staging the
    // file's activations (the model's generic sizing) do not declare, so every op's carve holds it from the first
    // row.  A layer step names the widest carve, the head step its one-row GEMM's, the DFlash2 context its context
    // carve.  draft_weights=nvfp4 makes none, and names no floor (loader_test prefill_floor_staging has the host
    // cases: decode-once's crossover, a target with 8-bit inputs of its own).
    flyx::interfaces::ModelOptions with_dflash;
    with_dflash.drafter = "dflash2";
    const auto draft_model = flyx::models::open(file, with_dflash, &err);
    if (!draft_model) return std::fprintf(stderr, "open DFlash2: %s\n", err.c_str()), 2;
    for (const char* dw : {"draft_weights=q8", "draft_weights=nvfp4"}) {
      const bool q8 = std::string_view(dw).find("draft_weights=q8") != std::string_view::npos;
      flyx_open_options dw_opts{};
      dw_opts.max_ctx = 1024;
      dw_opts.options = dw;
      flyx_bmodel* dw_m = nullptr;
      check(api->open(&draft_model->desc(), &dw_opts, &dw_m) == 0 && dw_m, std::string("a ") + dw + " model opens");
      if (!dw_m) continue;
      check(dw_m->need.load_q8 == q8 && dw_m->need.q8_drafter == q8 && !dw_m->need.q8_target,
            std::string(dw) + ": the drafter's 8-bit inputs are the load's, the bf16 target has none");
      for (const int32_t rows : {1, 16, 17, 65, 1024}) {
        uint64_t layer = 12345, head = 12345, context = 12345, embed = 12345;
        check(api->prefill_workspace_minimum(dw_m, rows, 0, FLYX_RES_STEP_LAYER, &layer) == 0 &&
                  api->prefill_workspace_minimum(dw_m, rows, 0, FLYX_RES_STEP_HEAD, &head) == 0 &&
                  api->prefill_workspace_minimum(dw_m, rows, 0, FLYX_RES_STEP_DRAFTER_CONTEXT, &context) == 0 &&
                  api->prefill_workspace_minimum(dw_m, rows, 0, FLYX_RES_STEP_EMBED, &embed) == 0,
              std::string(dw) + ": quoted at " + std::to_string(rows) + " rows");
        if (q8)
          check(layer == prefill_max_workspace_bytes(dw_m, rows, 0) && layer > 0 &&
                    head == carve_prefill_workspace(dw_m, 1, 0, WorkspaceOpKind::head, true,
                                                    dw_m->need.max_loop_rank > 0, dw_m->need.moe_experts, nullptr,
                                                    nullptr) &&
                    context == carve_prefill_workspace(dw_m, rows, 0, WorkspaceOpKind::drafter_context, false,
                                                       false, 0, nullptr, nullptr) &&
                    context > 0 && embed == 0,
                std::string(dw) + ": the real carves at " + std::to_string(rows) + " rows, none for the embedding");
        else
          check(layer == 0 && head == 0 && context == 0 && embed == 0,
                std::string(dw) + ": no floor at " + std::to_string(rows) + " rows");
      }
      api->close(dw_m);
    }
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

  // A paged runtime with no KV objects (weights-only manifest above), and the slots held as a build in flight holds
  // them, then as an owner does.
  flyx_seq stand_in;
  for (int held = 0; held < 2; ++held) {
    const std::string as = held == 0 ? "beside a build in flight" : "beside an owner";
    {
      std::lock_guard<std::mutex> lock(m->active_seqs_mu);
      m->paged_kv_owner.claim();
      if (held == 1) m->paged_kv_owner.settle(&stand_in, true);
    }
    flyx_seq_layout layout = device;
    layout.paged_kv = FLYX_PAGED_KV_OWNER;
    flyx_seq* s = nullptr;
    check(api->seq_new_in(m, &layout, &s) == FLYX_ERR_BUSY && !s, as + ": OWNER is FLYX_ERR_BUSY, nothing made");
    check(std::string(api->last_error()).find("FLYX_PAGED_KV_OWNER") != std::string::npos, as + ": it says why");
    for (int mode : {FLYX_PAGED_KV_LIVE, FLYX_PAGED_KV_OFF}) {
      layout.paged_kv = mode;
      check(api->seq_new_in(m, &layout, &s) == 0 && s && !s->allow_paged_kv && !s->binds_paged_slots(),
            as + ": " + (mode ? "OFF" : "LIVE") + " builds in its own memory");
      if (s) api->seq_free(s), s = nullptr;
    }
    const Geometry dry_own = geometry(api, m, device, FLYX_PAGED_KV_OWNER);
    const Geometry dry_live = geometry(api, m, device, FLYX_PAGED_KV_LIVE);
    check(dry_own.homes == own.homes && dry_live.homes == live.homes,
          as + ": OWNER still prices the slots free, LIVE the non-owner's");
    {
      std::lock_guard<std::mutex> lock(m->active_seqs_mu);
      if (held == 1) m->paged_kv_owner.release(&stand_in);
      else m->paged_kv_owner.settle(nullptr, false);
      check(!m->paged_kv_owner.claimed(), as + ": then given back");
    }
  }
  {
    flyx_seq_layout layout = device;
    layout.paged_kv = FLYX_PAGED_KV_OWNER;
    flyx_seq* s = nullptr;
    check(api->seq_new_in(m, &layout, &s) == 0 && s && s->allow_paged_kv && !s->binds_paged_slots(),
          "OWNER with the slots free: claims them, binds nothing (no objects)");
    {
      std::lock_guard<std::mutex> lock(m->active_seqs_mu);
      check(!m->paged_kv_owner.claimed(), "a build that bound nothing gives the slots back");
    }
    if (s) api->seq_free(s);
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
