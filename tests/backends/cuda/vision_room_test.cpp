// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// vision_room (backends/cuda/runtime/runner.cpp) against what encode_vision allocates, on the tiny VLM.  The device's
// free memory is set (device_spare and device_room, through FLYX_TEST_DEVICE_ALLOC), and each allocation takes whole
// pages of the device's allocation granularity from it, as the driver maps them.  Then:
//   - without a prefill workspace (no prefill plan lowered), the encoder allocates its own buffers: an image of the
//     patches vision_room gives encodes, and one of more is refused for memory, at each size of free memory from one
//     page up to what holds the plan's every row (with the vision weights on the GPU, and on disk with a staging slot);
//   - with one (a prefill plan lowered), it borrows the workspace: with no free memory at all, an image the workspace
//     holds encodes and one of more is refused;
//   - a strata session whose copy overlays the workspace gets it back after an image borrowed it, its tokens unchanged;
//   - a pass's multimodal inputs (an image's embedding rows, their indices, 3-D positions) live in the row buffers the
//     plan's quote prices: a temporary plan's own buffers carve them, and a pass of image rows on it allocates nothing
//     (memory()'s workspace unchanged, the plan's within prefill_carried_workspace); the text model carves none.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/class_bindings.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/resource_walk.h"
#include "flyx/backend_abi.h"
#include "tests/common/check.h"
#include "tests/common/tiny_vlm.h"

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

namespace flyx::cuda {
namespace {
constexpr size_t kDevice = SIZE_MAX;  // g_spare: the device's own free memory
size_t g_spare = kDevice;             // the free memory set
size_t g_taken = 0;                   // of it, what the allocations since it was set took
size_t pages(size_t bytes) {
  const size_t gran = vmm_granularity();
  return (bytes + gran - 1) / gran * gran;
}
size_t left() { return g_spare - std::min(g_spare, g_taken); }
}  // namespace

void test_device_room(size_t bytes) {
  if (g_spare != kDevice && pages(bytes) > left()) throw OutOfDeviceMemory("test: past the free memory set");
}

size_t test_device_spare(size_t spare) { return g_spare == kDevice ? spare : left(); }

cudaError_t test_cuda_malloc(void** ptr, size_t bytes) {
  const cudaError_t e = cudaMalloc(ptr, bytes);
  if (e == cudaSuccess && g_spare != kDevice) g_taken += pages(bytes);
  return e;
}

cudaError_t test_cuda_stream_create(cudaStream_t* out, unsigned flags, int priority, bool with_priority) {
  return with_priority ? cudaStreamCreateWithPriority(out, flags, priority) : cudaStreamCreateWithFlags(out, flags);
}

cudaError_t test_cuda_event_create(cudaEvent_t* out, unsigned flags) { return cudaEventCreateWithFlags(out, flags); }
cudaError_t test_cuda_mem_get_info(size_t* free, size_t* total) { return cudaMemGetInfo(free, total); }

// A session's host arena as in production (flyx_seq::host_arena_alloc): the runtime's own calls.
cudaError_t test_cuda_host_alloc(void** out, size_t bytes, unsigned flags) { return cudaHostAlloc(out, bytes, flags); }
cudaError_t test_cuda_host_register(void* p, size_t bytes, unsigned flags) { return cudaHostRegister(p, bytes, flags); }
cudaError_t test_cuda_host_device_pointer(void** out, void* p) { return cudaHostGetDevicePointer(out, p, 0); }
cudaError_t test_cuda_registered_at_host_address(int* yes, int device) {
  return cudaDeviceGetAttribute(yes, cudaDevAttrCanUseHostPointerForRegisteredMem, device);
}
}  // namespace flyx::cuda

namespace {

using flyx::test::check;
using flyx::test::TinyVlm;

constexpr int kRows = 1024;  // the vision plan's rows: an image of up to 1,024 patches

struct Vlm {
  const flyx_backend_api* api = nullptr;
  flyx_bmodel* bm = nullptr;
  flyx_plan* vision = nullptr;
  flyx_plan* prefill = nullptr;
  std::string name;

  // The room vision_room gives with `spare` bytes free.
  int room(size_t spare) {
    flyx::cuda::g_spare = spare;
    flyx::cuda::g_taken = 0;
    int32_t patches = -1;
    const int rc = api->vision_room(vision, &patches);
    flyx::cuda::g_spare = flyx::cuda::kDevice;
    check(rc == 0, name + ": vision_room: " + api->last_error());
    return patches;
  }

  // An image of a 2 x `w` grid (2w patches) encoded with `spare` bytes free: encode_vision's return.
  int encode(int w, size_t spare) {
    const int n = 2 * w;
    std::mt19937 rng{uint32_t(n)};
    std::normal_distribution<float> dist(0.f, 0.5f);
    std::vector<float> patches(size_t(n) * TinyVlm::kPatchDim);
    for (float& v : patches) v = dist(rng);
    const int32_t grid[3] = {1, 2, w}, cu[2] = {0, n};
    flyx_vision_input in{};
    in.patches = patches.data();
    in.n_patches = n;
    in.patch_dim = TinyVlm::kPatchDim;
    in.grid_thw = grid;
    in.n_grids = 1;
    in.cu_seqlens = cu;
    in.n_segs = 1;
    const int rows = n / (TinyVlm::kMerge * TinyVlm::kMerge);
    std::vector<float> out(size_t(rows) * TinyVlm::kH, NAN);
    int32_t got = 0;
    flyx::cuda::g_spare = spare;
    flyx::cuda::g_taken = 0;
    const int rc = api->encode_vision(vision, &in, out.data(), rows, &got);
    flyx::cuda::g_spare = flyx::cuda::kDevice;
    if (rc == 0)
      check(got == rows && std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }),
            name + ": an encode gives its rows");
    return rc;
  }

  // At `spare` bytes free: an image of vision_room's patches (the widest 2 x w grid within them) encodes, and the
  // next grid's, past them, is refused for memory (where the plan takes it).
  void holds(size_t spare, const std::string& what) {
    const int r = room(spare);
    const int w = r / 2 / 2 * 2;  // the grid's width, a multiple of the merge
    const std::string at = name + ", " + what + " (" + std::to_string(spare) + " bytes free): room " +
                           std::to_string(r);
    if (w >= 2) check(encode(w, spare) == 0, at + ", an image of " + std::to_string(2 * w) + " patches encodes");
    if (2 * (w + 2) <= kRows)
      check(encode(w + 2, spare) == FLYX_ERR_OOM,
            at + ", one of " + std::to_string(2 * (w + 2)) + " is refused for memory");
  }
};

struct TinyVlmPlans {
  flyx::plan::FlatResourcePlan prefill;
  flyx::plan::FlatResourcePlan decode;
};

TinyVlmPlans materialize_tiny_vlm(const flyx_backend_api* api, flyx_bmodel* bm, bool second_attn,
                                  const std::string& name) {
  using namespace flyx::interfaces;
  auto make_manifest = [&](const std::vector<uint64_t>* sizes) {
    ResourceManifest m;
    auto add = [&](const char* nm, ObjectKind kind, OwnerKind ok, int idx, int part = 0) {
      ResourceObject o;
      o.name = nm;
      o.kind = kind;
      o.owner = {ok, idx};
      o.part = part;
      const size_t pos = m.objects.size();
      o.bytes = sizes && pos < sizes->size() && (*sizes)[pos] > 0 ? (*sizes)[pos] : uint64_t(1024);
      return m.add_object(o);
    };
    const int emb = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0);
    const int d0 = add("L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0);
    const int d1 = second_attn ? add("L1.dense", ObjectKind::dense_weights, OwnerKind::layer, 1) : -1;
    const int hd = add("head", ObjectKind::head_weights, OwnerKind::model, 1);
    const int dr0 = add("mtp.ctx", ObjectKind::drafter_weights, OwnerKind::model, 0, 0);
    const int dr1 = add("mtp.layer", ObjectKind::drafter_weights, OwnerKind::model, 0, 1);
    auto step = [&](StepKind k, const char* nm, int l, std::initializer_list<int> objs) {
      ResourceStep s;
      s.kind = k;
      s.name = nm;
      s.visit = l;
      s.physical_layer = l;
      for (int id : objs) s.uses.push_back({id, 0, m.objects[size_t(id)].bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(s);
    };
    step(StepKind::embed, "embed", -1, {emb});
    step(StepKind::layer, "L0", 0, {d0});
    if (second_attn) step(StepKind::layer, "L1", 1, {d1});
    step(StepKind::drafter_context, "mtp", -1, {dr0, dr1});
    step(StepKind::head, "head", -1, {hd});
    return m;
  };
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = 64;
  req.context = 256;
  ResourceManifest m0 = make_manifest(nullptr);
  flyx::plan::WalkPlan wp0 = flyx::plan::floor_plan(m0);
  wp0.keep.assign(m0.objects.size(), flyx::plan::Keep::resident);
  const auto wr0 = flyx::plan::walk(m0, wp0);
  std::vector<uint64_t> probed(m0.objects.size(), 0);
  auto flat3 = flyx::plan::flatten_resource_plan(m0, wr0, req, 0, nullptr, &wp0, nullptr);
  flat3.mutable_c_plan()->phase = 3u;
  flat3.mutable_c_plan()->out_object_bytes = probed.data();
  check(api->set_resource_plan(bm, flat3.c_plan()) == 0,
        name + ": phase-3 reserve: " + std::string(api->last_error()));
  ResourceManifest m = make_manifest(&probed);
  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  wp.keep.assign(m.objects.size(), flyx::plan::Keep::resident);
  const auto wr = flyx::plan::walk(m, wp);
  TinyVlmPlans out;
  out.prefill = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, nullptr);
  out.prefill.mutable_c_plan()->phase = 2u;
  check(api->set_resource_plan(bm, out.prefill.c_plan()) == 0,
        name + ": phase-2 materialize: " + std::string(api->last_error()));
  out.prefill.mutable_c_plan()->phase = 0u;
  check(api->set_resource_plan(bm, out.prefill.c_plan()) == 0,
        name + ": phase-0 publish: " + std::string(api->last_error()));
  ManifestRequest dreq = req;
  dreq.phase = ManifestPhase::decode;
  dreq.rows = dreq.pass_rows = dreq.round_rows = 1;
  out.decode = flyx::plan::flatten_resource_plan(m, wr, dreq, 0, nullptr, &wp, nullptr);
  out.decode.mutable_c_plan()->phase = 1u;
  return out;
}

void vision_room_holds(int32_t vision_device, const char* where, bool paged_vmm = false) {
  TinyVlm vlm;
  Vlm v;
  v.api = flyx_backend_get_api();
  v.name = std::string("vision weights ") + where + (paged_vmm ? " (paged VMM)" : "");
  flyx_open_options oo{};
  oo.max_ctx = 256;
  oo.kv_fp8 = 0;
  oo.vision_device = vision_device;
  oo.vision_quant = FLYX_VISION_QUANT_EXACT;
  oo.options = "paged_skeleton=1";
  if (v.api->open(&vlm.desc, &oo, &v.bm) != 0) {
    check(false, v.name + ": open: " + v.api->last_error());
    return;
  }
  if (paged_vmm) {
    flyx::cuda::paged::ensure_runtime(v.bm);
    check(v.bm->paged != nullptr, v.name + ": paged runtime initialized");
  }
  std::vector<flyx_node> vision_nodes = {{FLYX_NODE_RUN, 7, 0, 0}, {FLYX_NODE_RUN, 8, 0, 0},
                                         {FLYX_NODE_RUN, 9, 0, 0}, {FLYX_NODE_RUN, 10, 0, 0}};
  const flyx_program vp{FLYX_PHASE_VISION, 0, kRows, int32_t(vision_nodes.size()), vision_nodes.data()};
  check(v.api->lower(v.bm, &vp, &v.vision) == 0, v.name + ": lower vision: " + v.api->last_error());

  // No prefill workspace: each size of free memory, a page at a time, until it holds every row.
  const size_t gran = flyx::cuda::vmm_granularity();
  const size_t created_before = paged_vmm && v.bm->paged ? v.bm->paged->device_pool().created_bytes() : 0;
  int last = -1, steps = 0;
  for (size_t spare = gran; v.vision && last < kRows && spare <= kRows * gran; spare += gran) {
    const int r = v.room(spare);
    check(r >= last, v.name + ": more free memory holds no fewer patches");
    check(v.room(spare - 1) <= r && (last < 0 || v.room(spare - 1) == last),
          v.name + ": the room changes only at a whole page of free memory");
    if (r != last) {
      v.holds(spare, "its own buffers");
      ++steps;
    }
    last = r;
  }
  check(steps >= 2 && v.room(0) == 0, v.name + ": the room grows with free memory (" + std::to_string(steps) +
                                          " sizes), none without any");
  if (paged_vmm && v.bm->paged) {
    check(v.bm->paged->device_pool().created_bytes() == created_before,
          v.name + ": temporary vision VMM granules trimmed back to baseline");
  }
  if (paged_vmm) {
    if (v.vision) v.api->plan_free(v.vision);
    v.api->close(v.bm);
    return;
  }

  // A prefill workspace: borrowed, with no free memory at all.
  std::vector<flyx_node> prefill_nodes = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0},
                                          {FLYX_NODE_RUN, 2, 0, 0}, {FLYX_NODE_CONTEXT, 6, 0, 0},
                                          {FLYX_NODE_RUN, 3, 1, 0}};
  const flyx_program pp{FLYX_PHASE_PREFILL, 0, 128, int32_t(prefill_nodes.size()), prefill_nodes.data()};
  check(v.api->lower(v.bm, &pp, &v.prefill) == 0, v.name + ": lower prefill: " + v.api->last_error());
  if (v.vision && v.prefill) {
    const int borrowed = v.room(0);
    check(borrowed > 0, v.name + ": the prefill workspace holds an image with no free memory (" +
                            std::to_string(borrowed) + " patches)");
    v.holds(0, "the prefill workspace borrowed");
  }
  if (v.prefill) v.api->plan_free(v.prefill);
  if (v.vision) v.api->plan_free(v.vision);
  v.api->close(v.bm);
}

// Another session's memory in the workspace an image borrows.  A strata session's low-bit copies past its K/V
// stagings (a long context) overlay the prefill workspace, and its rounds keep them there.  With the workspace as large
// as that part, a copy starts within the workspace's first KiBs, where an encode's buffers begin.  An image encoded
// between two of the session's rounds borrows the workspace: the copy goes home first (save_prefill_owner), the
// encode writes over its place, and the copy comes back whole for the next round, so the session's tokens are those
// of a session no image came between.
void borrow_keeps_session() {
  constexpr int kLongCtx = 262144;  // each copy (K or V of a cache) 8 MiB at 2 bits, past the stagings' 16 MiB
  TinyVlm vlm(false, true, false, /*second_attn=*/true);  // two caches in tiers
  Vlm v;
  v.api = flyx_backend_get_api();
  v.name = "a strata session beside an image";
  const flyx_backend_api* api = v.api;
  flyx_open_options oo{};
  oo.max_ctx = kLongCtx;
  oo.kv_fp8 = 0;
  oo.vision_device = FLYX_VISION_DEV_GPU;
  oo.vision_quant = FLYX_VISION_QUANT_EXACT;
  oo.options = "paged_skeleton=1";
  if (api->open(&vlm.desc, &oo, &v.bm) != 0) {
    check(false, v.name + ": open: " + api->last_error());
    return;
  }
  const TinyVlmPlans vlm_plans = materialize_tiny_vlm(api, v.bm, /*second_attn=*/true, v.name);
  const int attn2 = vlm.attn2;
  std::vector<flyx_node> vision_nodes = {{FLYX_NODE_RUN, 7, 0, 0}, {FLYX_NODE_RUN, 8, 0, 0},
                                         {FLYX_NODE_RUN, 9, 0, 0}, {FLYX_NODE_RUN, 10, 0, 0}};
  const flyx_program vp{FLYX_PHASE_VISION, 0, 64, int32_t(vision_nodes.size()), vision_nodes.data()};
  std::vector<flyx_node> prefill_nodes = {{FLYX_NODE_RUN, 0, 0, 0},     {FLYX_NODE_RUN, 1, 0, 0},
                                          {FLYX_NODE_RUN, 2, 0, 0},     {FLYX_NODE_RUN, attn2, 0, 0},
                                          {FLYX_NODE_CONTEXT, 6, 0, 0}, {FLYX_NODE_RUN, 3, 1, 0}};
  std::vector<flyx_node> round_nodes = {{FLYX_NODE_RUN, 0, 0, 0},    {FLYX_NODE_RUN, 1, 0, 0},
                                        {FLYX_NODE_RUN, 2, 0, 0},    {FLYX_NODE_RUN, attn2, 0, 0},
                                        {FLYX_NODE_RUN, 3, 0, 0},    {FLYX_NODE_ACCEPT, 0, 0, 0},
                                        {FLYX_NODE_COMMIT, 0, 0, 0}, {FLYX_NODE_CONTEXT, 6, 0, 0}};
  const flyx_program rp{FLYX_PHASE_ROUND, 0, 1, int32_t(round_nodes.size()), round_nodes.data()};
  flyx_plan* round = nullptr;
  check(api->lower(v.bm, &vp, &v.vision) == 0, v.name + ": lower vision: " + api->last_error());
  check(api->lower(v.bm, &rp, &round) == 0, v.name + ": lower round: " + api->last_error());
  const flyx_seq_layout layout{kLongCtx, 0, FLYX_KV_STRATA, 2, 0, FLYX_STRATA_AT_ZERO};
  auto mib = [](size_t bytes) { return std::to_string(double(bytes) / double(1 << 20)) + " MiB"; };
  auto sizes = [&](const flyx_seq* s) {
    std::string out = "workspace " + mib(v.bm->prefill_bytes) + ", stagings " + mib(s->staging_bytes) +
                      ", copies " + mib(s->copy_bytes) + ", of them in the workspace " + mib(s->prefill_shared) +
                      ", the pool's own " + mib(s->owned_pool_bytes) + ", copies at";
    for (const flyx::cuda::KvBuf& b : s->kv)
      if (b.q_bytes) out += " " + mib(b.copy_off) + " (" + mib(b.q_span()) + " each of K, V)";
    return out;
  };
  // The copy (K's or V's of a cache the pool keeps a copy of) that starts first in the workspace, within its first
  // 64 KiB (the pool's rest past the stagings, from owned_pool_bytes).
  struct Part {
    const uint32_t* home = nullptr;  // in host memory
    size_t group = 0;                // bytes of 16 positions
    size_t at = 0;                   // its first byte's in the workspace
  };
  auto first_in_workspace = [](const flyx_seq* s) {
    Part first;
    auto take = [&](const uint32_t* home, size_t group, size_t off) {
      if (off >= s->owned_pool_bytes && off - s->owned_pool_bytes < (64u << 10) &&
          (!first.home || off - s->owned_pool_bytes < first.at))
        first = Part{home, group, off - s->owned_pool_bytes};
    };
    for (const flyx::cuda::KvBuf& b : s->kv) {
      if (!b.kq_host || b.copy_hosted || !b.q_bytes) continue;
      take(b.kq_host, b.q_group, b.copy_off);
      take(b.vq_host, b.q_group, b.copy_off + b.q_span());
    }
    return first;
  };

  // Prefill plans of more rows until the workspace takes every copy byte past the stagings.
  bool overlaid = false, mapped = true;
  std::string seen;
  for (int rows = 1024; rows <= 16384 && !overlaid; rows *= 2) {
    const flyx_program pp{FLYX_PHASE_PREFILL, 0, rows, int32_t(prefill_nodes.size()), prefill_nodes.data()};
    flyx_plan* next = nullptr;
    if (api->lower(v.bm, &pp, &next) != 0) {
      seen += " (a prefill plan of " + std::to_string(rows) + " rows: " + api->last_error() + ")";
      break;
    }
    if (v.prefill) api->plan_free(v.prefill);
    v.prefill = next;
    if (!v.bm->prefill_slab) {
      mapped = false;
      break;
    }
    flyx_seq* s = nullptr;
    if (api->seq_new_in(v.bm, &layout, &s) != 0) {
      seen += " (seq_new_in: " + std::string(api->last_error()) + ")";
      break;
    }
    overlaid = s->uses_shared_prefill() && first_in_workspace(s).home;
    seen = std::to_string(rows) + "-row passes: " + sizes(s);
    api->seq_free(s);
  }
  if (!mapped)
    std::printf("  %s: skipped, the driver maps no memory (no shared prefill workspace)\n", v.name.c_str());
  else
    check(overlaid, v.name + ": a copy starts in the prefill workspace's first 64 KiB: " + seen);
  if (overlaid && v.vision && v.prefill && round) {
    std::vector<int32_t> prompt(40);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t((i * 11 + 5) % (TinyVlm::kV - 1));
    auto workspace = [&](size_t at, size_t bytes) {  // its bytes [at, at + bytes)
      std::vector<uint8_t> out(bytes);
      check(cudaDeviceSynchronize() == cudaSuccess &&
                cudaMemcpy(out.data(), reinterpret_cast<const void*>(v.bm->prefill_va + at), bytes,
                           cudaMemcpyDeviceToHost) == cudaSuccess,
            v.name + ": the workspace reads back");
      return out;
    };
    auto decode = [&](bool image_between) {
      std::vector<int32_t> out;
      flyx_seq* seq = nullptr;
      if (api->seq_new_in(v.bm, &layout, &seq) != 0) {
        check(false, v.name + ": seq_new_in: " + api->last_error());
        return out;
      }
      const Part part = first_in_workspace(seq);
      flyx_gen_params g{};
      g.limit = 64;
      flyx_round_result rr{};
      check(api->set_resource_plan(v.bm, vlm_plans.prefill.c_plan()) == 0,
            v.name + ": phase-0 before prefill: " + api->last_error());
      if (api->prefill(v.prefill, seq, prompt.data(), int32_t(prompt.size()), &g) != 0 || api->read(seq, &rr) != 0) {
        check(false, v.name + ": prefill: " + api->last_error());
        api->seq_free(seq);
        return out;
      }
      out.push_back(rr.tokens[0]);
      check(api->set_resource_plan(v.bm, vlm_plans.decode.c_plan()) == 0,
            v.name + ": phase-1 before decode: " + api->last_error());
      std::vector<uint8_t> held;  // the copy's whole 16s of positions in the workspace before the image
      bool back = false;
      while (out.size() < 24) {
        if (api->launch(round, seq, &g) != 0 || api->read(seq, &rr) != 0) {
          check(false, v.name + ": round: " + api->last_error());
          break;
        }
        for (int i = 0; i < rr.n_tokens; ++i) out.push_back(rr.tokens[i]);
        if (image_between && held.empty() && out.size() >= 8) {
          check(part.home && v.bm->prefill_owner == seq && !seq->prefill_clobbered,
                v.name + ": after a round, the session's copy is in the prefill workspace");
          held = workspace(part.at, size_t(seq->position / 16) * part.group);
          check(!held.empty() && v.encode(16, flyx::cuda::kDevice) == 0,
                v.name + ": an image encodes between two rounds");
          check(v.bm->prefill_owner == nullptr && seq->prefill_clobbered,
                v.name + ": the image borrowed the workspace, the session's copy gone home first");
          check(part.home && std::memcmp(part.home, held.data(), held.size()) == 0,
                v.name + ": the copy at home is the one the workspace held");
          check(workspace(part.at, held.size()) != held, v.name + ": the image's buffers wrote over the copy's place");
        } else if (!held.empty() && !back) {
          check(v.bm->prefill_owner == seq && !seq->prefill_clobbered && workspace(part.at, held.size()) == held,
                v.name + ": the copy back in the workspace for the round after the image");
          back = true;
        }
      }
      if (image_between) check(back, v.name + ": rounds after the image");
      api->seq_free(seq);
      return out;
    };
    const std::vector<int32_t> alone = decode(false), between = decode(true);
    check(alone.size() >= 24 && between == alone,
          v.name + ": the session's tokens with an image encoded between its rounds == without");
  }
  if (round) api->plan_free(round);
  if (v.prefill) api->plan_free(v.prefill);
  if (v.vision) api->plan_free(v.vision);
  api->close(v.bm);
}

// A temporary prefill plan (own row buffers: a loan's or a wider pass's, the unified planner's own_row_buffers) on the
// tiny VLM and on its text model alone.  Before the inputs were carved with the rows, a temporary plan's buffers held
// none and the pass grew the model's staging by kPass * (4 H + 28) bytes past the quote, on the device, unpriced.
void inputs_in_row_buffers() {
  constexpr int kPass = 128;
  for (const bool vision : {true, false}) {
    TinyVlm vlm(false, vision);
    const flyx_backend_api* api = flyx_backend_get_api();
    const std::string name = vision ? "pass inputs, the VLM" : "pass inputs, its text model";
    flyx_open_options oo{};
    oo.max_ctx = 256;
    oo.kv_fp8 = 0;
    if (vision) {
      oo.vision_device = FLYX_VISION_DEV_GPU;
      oo.vision_quant = FLYX_VISION_QUANT_EXACT;
    }
    oo.options = "paged_skeleton=1";
    flyx_bmodel* bm = nullptr;
    if (api->open(&vlm.desc, &oo, &bm) != 0) {
      check(false, name + ": open: " + api->last_error());
      continue;
    }
    materialize_tiny_vlm(api, bm, /*second_attn=*/false, name);
    std::vector<flyx_node> nodes = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                    {FLYX_NODE_CONTEXT, 6, 0, 0}, {FLYX_NODE_RUN, 3, 1, 0}};
    flyx_program pp{FLYX_PHASE_PREFILL, 0, kPass, int32_t(nodes.size()), nodes.data()};
    pp.temporary = 1;
    pp.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    uint64_t quote = 0, per_row = 0;
    check(api->prefill_carried_workspace(bm, &pp, &quote, &per_row) == 0,
          name + ": prefill_carried_workspace: " + api->last_error());
    flyx_memory_info before{}, lowered{}, after{};
    check(api->memory(bm, &before) == 0, name + ": memory");
    flyx_plan* plan = nullptr;
    if (api->lower(bm, &pp, &plan) != 0) {
      check(false, name + ": lower: " + api->last_error());
      api->close(bm);
      continue;
    }
    check(api->memory(bm, &lowered) == 0, name + ": memory");
    const flyx::cuda::RowBufs& own = plan->owned_prefill_bufs;
    check(plan->owned_prefill_alloc != nullptr, name + ": a temporary plan has row buffers of its own");
    check(vision == (own.in_embeds && own.in_embed_rows && own.in_pos3d),
          name + (vision ? ": its row buffers carve the pass inputs" : ": its row buffers carve no pass inputs"));
    check(lowered.workspace - before.workspace <= quote,
          name + ": the plan's buffers (" + std::to_string(lowered.workspace - before.workspace) +
              " bytes) within prefill_carried_workspace's quote (" + std::to_string(quote) + ")");

    // A pass of kPass rows, every one an embedding row (an image's), with its 3-D positions on the VLM.
    flyx_seq* seq = nullptr;
    if (api->seq_new(bm, oo.max_ctx, &seq) != 0) {
      check(false, name + ": seq_new: " + api->last_error());
      api->plan_free(plan);
      api->close(bm);
      continue;
    }
    std::vector<int32_t> tokens(kPass), rows(kPass), pos(size_t(kPass) * 3);
    std::vector<float> embeds(size_t(kPass) * TinyVlm::kH);
    for (int i = 0; i < kPass; ++i) {
      tokens[size_t(i)] = int32_t((i * 11 + 5) % (TinyVlm::kV - 1));
      rows[size_t(i)] = i;
      pos[size_t(i) * 3 + 0] = 0;
      pos[size_t(i) * 3 + 1] = i / 8;
      pos[size_t(i) * 3 + 2] = i % 8;
    }
    for (size_t i = 0; i < embeds.size(); ++i) embeds[i] = 0.02f * std::sin(0.37f * float(i));
    flyx_prefill_input in{};
    in.tokens = tokens.data();
    in.n = kPass;
    in.n_embeds = kPass;
    in.embeds = embeds.data();
    in.embed_rows = rows.data();
    in.pos_3d = vision ? pos.data() : nullptr;
    check(api->prefill_ex(plan, seq, &in, nullptr) == 0, name + ": a pass of image rows: " + api->last_error());
    check(api->memory(bm, &after) == 0, name + ": memory");
    if (vision)
      check(after.workspace == lowered.workspace,
            name + ": the pass allocates nothing past the plan's buffers (workspace " +
                std::to_string(lowered.workspace) + " -> " + std::to_string(after.workspace) + " bytes)");
    api->seq_free(seq);
    api->plan_free(plan);
    api->close(bm);
  }
}

}  // namespace

int main() {
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_device_info dev{};
  if (!api || api->probe(&dev) != 0) {
    std::printf("vision_room_test: no CUDA device, skipped\n");
    return 77;
  }
  vision_room_holds(FLYX_VISION_DEV_GPU, "on the GPU");
  vision_room_holds(FLYX_VISION_DEV_DISK, "on disk (a staging slot)");
  if (flyx::cuda::vmm_supported()) {
    vision_room_holds(FLYX_VISION_DEV_GPU, "on the GPU", /*paged_vmm=*/true);
    vision_room_holds(FLYX_VISION_DEV_DISK, "on disk (a staging slot)", /*paged_vmm=*/true);
  }
  borrow_keeps_session();
  inputs_in_row_buffers();
  return flyx::test::finish("vision_room_test");
}
