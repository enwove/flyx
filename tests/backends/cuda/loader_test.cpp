// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Link the production binder and runtime with a backend.cpp whose device allocator can refuse a small request (or
// fail its room check otherwise).
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <cuda.h>
#if defined(_DEBUG)
#include <crtdbg.h>
#endif

#include "backends/common/packed_rows.h"
#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/runtime/module_loading.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_placement.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/host_handoff.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/variants/flash_gqa_split.h"
#include "backends/cuda/variants/prefill_shapes.h"
#include "core/modelfile/readers.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/speculation/calibrate.h"
#include "ops/dtype/ggml.h"
#include "models/model.h"
#include "models/qwen4exp/qwen4exp.h"

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

namespace flyx::cuda {
// regions/plan.cpp: whether lower() takes a DV node, which it asks of each one (no header declares it)
bool dv_runs(const flyx_bmodel* m, const DvBlock& v, const flyx_node& n, std::string* why);

namespace {
bool refuse_room = false;
bool room_error = false;  // the room check fails otherwise than for want of memory
size_t room_calls = 0;    // device_room's checks: device memory asked of the driver
cudaError_t allocation_error = cudaSuccess;
int stream_calls = 0;
int stream_fail_at = 0;  // 1-indexed call to fail (0 = none)
cudaError_t stream_error = cudaSuccess;
int event_calls = 0;
int event_fail_at = 0;  // 1-indexed call to fail (0 = none)
cudaError_t event_error = cudaSuccess;
// A session's host arena (flyx_seq::host_arena_alloc): the driver's mapped allocation, 1-indexed call to refuse (0 =
// none), returning the memory it made too where `host_alloc_partial` (left: what the arena must free); and the pages
// of its own registered, calls [from, from + count) refused (the addresses those were given in `register_refused`,
// the one registered in `registered`); the device's address of the registered pages, another than the host's where
// `device_pointer_moved`; and whether the device reads registered pages at the host's address, the device's own answer
// unless `registered_at_host_forced` is 0 or 1.  A refusal leaves its error as the runtime's last, as a driver's does.
int host_alloc_calls = 0;
int host_alloc_fail_at = 0;
cudaError_t host_alloc_error = cudaSuccess;
bool host_alloc_partial = false;
void* host_alloc_left = nullptr;
int register_calls = 0;
int register_fail_from = 0, register_fail_count = 0;
cudaError_t register_error = cudaSuccess;
std::vector<void*> register_refused;
void* registered = nullptr;
int device_pointer_calls = 0;
bool device_pointer_moved = false;
int registered_at_host_forced = -1;
// The device's memory query (cudaMemGetInfo, gpu_memory's first call) refused the next this many times, its error left
// as the runtime's last, as a driver's refusal leaves it.
int mem_info_refusals = 0;

void reset_resource_faults() {
  stream_calls = 0;
  stream_fail_at = 0;
  stream_error = cudaSuccess;
  event_calls = 0;
  event_fail_at = 0;
  event_error = cudaSuccess;
  host_alloc_calls = 0;
  host_alloc_fail_at = 0;
  host_alloc_error = cudaSuccess;
  host_alloc_partial = false;
  host_alloc_left = nullptr;
  register_calls = 0;
  register_fail_from = register_fail_count = 0;
  register_error = cudaSuccess;
  register_refused.clear();
  registered = nullptr;
  device_pointer_calls = 0;
  device_pointer_moved = false;
  registered_at_host_forced = -1;
  mem_info_refusals = 0;
}

// Whether this device reads registered pages at the host's address (cudaDevAttrCanUseHostPointerForRegisteredMem: 1 on
// Linux, 0 on Windows' WDDM driver): where it does not, a session's arena takes no pages of its own.
bool device_reads_registered_at_host() {
  int device = 0, yes = 0;
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&yes, cudaDevAttrCanUseHostPointerForRegisteredMem, device) == cudaSuccess && yes;
}

// An error the runtime keeps as its last, as a refused driver call leaves one (cudaHostUnregister of memory never
// registered: cudaErrorHostMemoryNotRegistered).
void leave_last_error() {
  static int never_registered = 0;
  (void)cudaHostUnregister(&never_registered);
}

// Memory the CUDA runtime does not know (freed, or never page-locked).
bool unknown_to_cuda(const void* p) {
  cudaPointerAttributes a{};
  const cudaError_t e = cudaPointerGetAttributes(&a, p);
  (void)cudaGetLastError();
  return e != cudaSuccess || a.type == cudaMemoryTypeUnregistered;
}

void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(g_error.empty() ? std::string(what) : std::string(what) + ": " + g_error);
}

struct CommitHeadroomGuard {
  explicit CommitHeadroomGuard(std::optional<uint64_t> headroom) {
    expert_path_commit_headroom_override_for_test(&headroom);
  }
  ~CommitHeadroomGuard() { expert_path_commit_headroom_override_for_test(nullptr); }
};

// A refused expert page names the memory that is short: a host page's refusal is the machine's memory (the elastic load
// must not keep fewer experts on the GPU for it, which would ask more of it), a device page's the GPU's.
void expert_page_refusals() {
  const auto thrown = [](int result, bool host) {
    try {
      expert_page_check(result, host, 64ull << 20, "allocating expert page");
    } catch (const OutOfHostMemory& e) {
      return std::string("host: ") + e.what();
    } catch (const OutOfDeviceMemory&) {
      return std::string("device");
    } catch (const std::exception&) {
      return std::string("other");
    }
    return std::string("none");
  };
  const std::string host = thrown(CUDA_ERROR_OUT_OF_MEMORY, true);
  require(host.rfind("host: out of host memory: 64 MiB", 0) == 0, "a refused host page: OutOfHostMemory");
  require(thrown(CUDA_ERROR_OUT_OF_MEMORY, false) == "device", "a refused device page: OutOfDeviceMemory");
  require(thrown(CUDA_ERROR_INVALID_VALUE, true) == "other", "another error on a host page: neither");
  require(thrown(CUDA_SUCCESS, true) == "none", "a page made: nothing thrown");
}

void certified_head_capability() {
  flyx_bmodel m;
  HeadBlock h{};
  h.hidden = 32;
  h.vocab = 64;
  auto* w = m.alloc<bf16>(size_t(h.hidden) * h.vocab);
  CK(cudaMemset(w, 0, size_t(h.hidden) * h.vocab * sizeof(bf16)));
  h.w = w;
  h.softcap = 1.f;
  m.blocks.emplace_back(h);
  make_head_fp8(&m);
  require(m.opt.kernels.head_cert && !m.has_certified_head, "softcapped head preserves its requested option");
  std::get<HeadBlock>(m.blocks.front()).softcap = 0.f;
  const size_t base = m.bytes;
  make_head_fp8(&m);
  require(m.has_certified_head && m.bytes > base, "certified head is available after binding its planes");
  require(trim(&m, 1) > 0 && m.bytes == base && !m.has_certified_head && m.opt.kernels.head_cert,
          "trimming the certificate preserves the requested option");
}

// flyx_memory_info::speed stays target-only (trim steps 1-2: W12 + certified head) so speed_in_the_way() never trims
// draft heads, while flyx_memory_info::trimmable includes trim steps 3-4 (h.draft, h.coarse, d.markov_coarse) so
// session-room accounting never mistakes optional draft-head copies for fixed session overhead, and granularity
// reports vmm_piece_bytes().
void trimmable_and_granularity() {
  flyx_bmodel m;
  HeadBlock h{};
  h.hidden = 128;
  h.vocab = 256;
  auto* w = m.alloc<bf16>(size_t(h.hidden) * h.vocab);
  CK(cudaMemset(w, 0, size_t(h.hidden) * h.vocab * sizeof(bf16)));
  h.w = w;
  m.blocks.emplace_back(h);
  DSparkBlock d{};
  d.head = 0;
  d.markov_rank = 128;
  m.blocks.emplace_back(d);
  m.dspark_block = 1;
  const size_t base = m.bytes;

  make_head_fp8(&m);
  const size_t cert_bytes = m.bytes - base;
  require(m.has_certified_head && cert_bytes > 0, "certified head allocated");

  auto& hb = std::get<HeadBlock>(m.blocks[0]);
  auto& db = std::get<DSparkBlock>(m.blocks[1]);
  const size_t VH = size_t(hb.vocab) * size_t(hb.hidden);
  hb.draft.q = m.alloc<uint8_t>(VH / 2);
  hb.draft.s = m.alloc<uint8_t>(VH / 16);
  hb.draft.rs = m.alloc<float>(hb.vocab);
  const size_t draft_nvfp4 = VH / 2 + VH / 16 + size_t(hb.vocab) * sizeof(float);

  const size_t tiled = size_t(hb.vocab + 255) / 256 * 256;
  hb.coarse.bits = m.alloc<uint32_t>(tiled * size_t(hb.hidden) / 32);
  hb.coarse.scales = m.alloc<bf16>(tiled * size_t(hb.hidden) / 64);
  const size_t head_coarse = tiled * size_t(hb.hidden) / 32 * sizeof(uint32_t) +
                             tiled * size_t(hb.hidden) / 64 * sizeof(bf16);

  db.markov_coarse.bits = m.alloc<uint32_t>(tiled * size_t(db.markov_rank) / 32);
  db.markov_coarse.scales = m.alloc<bf16>(tiled * size_t(db.markov_rank) / 64);
  const size_t markov_coarse = tiled * size_t(db.markov_rank) / 32 * sizeof(uint32_t) +
                               tiled * size_t(db.markov_rank) / 64 * sizeof(bf16);

  const uint64_t want_draft = draft_nvfp4 + head_coarse + markov_coarse;
  require(head_speed_bytes(&m) == cert_bytes, "head_speed_bytes stays target-only (excludes draft-head copies)");
  require(draft_speed_bytes(&m) == want_draft, "draft_speed_bytes matches h.draft + h.coarse + d.markov_coarse");

  flyx_memory_info mi{};
  require(memory(&m, &mi) == 0, "memory() succeeds");
  require(mi.speed == cert_bytes && mi.trimmable == cert_bytes + want_draft,
          "memory() reports target speed in mi.speed and all 4 trim() steps in mi.trimmable");
  require(mi.granularity == vmm_piece_bytes() && mi.granularity > 0, "memory() reports vmm_piece_bytes() granularity");

  // Trimming mi.speed frees target head copies while leaving draft-head copies intact.
  require(trim(&m, mi.speed) == cert_bytes, "trim(mi.speed) frees target head copies only");
  require(memory(&m, &mi) == 0 && mi.speed == 0 && draft_speed_bytes(&m) == want_draft &&
              mi.trimmable == want_draft && m.bytes == base + want_draft,
          "after trimming mi.speed, draft-head copies remain intact and reported in mi.trimmable");

  // Trimming UINT64_MAX frees every remaining draft-head copy and brings m.bytes back to base.
  require(trim(&m, UINT64_MAX) == want_draft, "trim(UINT64_MAX) frees every remaining draft-head copy");
  require(memory(&m, &mi) == 0 && mi.speed == 0 && draft_speed_bytes(&m) == 0 && mi.trimmable == 0 &&
              m.bytes == base,
          "after full trim, mi.speed == 0, mi.trimmable == 0, and weights return to base");
}

void oom_paths() {
  flyx_seq dry;
  dry.dry = true;
  for (int which = 0; which < 3; ++which) {
    bool rejected = false;
    try {
      if (which == 0) dry.alloc<float>(SIZE_MAX);
      if (which == 1) dry.host_alloc<float>(SIZE_MAX);
      if (which == 2) dry.pinned_alloc<float>(SIZE_MAX);
    } catch (const std::overflow_error&) {
      rejected = true;
    }
    require(rejected && !dry.arena_dev_bytes && !dry.arena_host_bytes, "overflow leaves sequence arenas empty");
  }
  flyx_bmodel m;
  m.hidden = m.vocab = m.need.k_max = 64;
  flyx_node node{FLYX_NODE_COMMIT, 0, 0};
  flyx_program prefill{FLYX_PHASE_PREFILL, 0, 32, 1, &node};
  flyx_plan* plan = nullptr;
  refuse_room = true;
  require(lower(&m, &prefill, &plan) == FLYX_ERR_OOM && !plan, "prefill slab OOM through lower");
  refuse_room = false;

  // A temporary plan's own buffers (flyx_program::temporary, a prefill loan's) in device pieces where the driver maps
  // them, as the shared ones are: on Windows one allocation keeps kPagedFloor free and pieces kPiecesFloor, so one
  // allocation failed where the room a loan made held the pieces.  Here one allocation is refused, pieces are not.
  if (vmm_supported()) {
    flyx_program wide = prefill;
    wide.max_rows = 256;
    wide.temporary = 1;
    flyx_plan* tmp = nullptr;
    allocation_error = cudaErrorMemoryAllocation;
    const int rc = lower(&m, &wide, &tmp);
    allocation_error = cudaSuccess;
    const size_t held = m.owned_prefill_bytes.load();
    require(rc == 0 && tmp && tmp->owned_prefill_pieces && tmp->owned_prefill_bytes == held && held % vmm_granularity() == 0 &&
                m.prefill_rows <= 32,
            "a temporary plan's buffers in device pieces, one allocation refused");
    if (tmp) plan_free(tmp);
    require(m.owned_prefill_bytes.load() == 0, "a temporary plan's pieces freed with it");
  }

  // Test a device that reports a 16,384-row launch limit, including shared and temporary plans.
  {
    const int launch_rows = m.prefill_launch_rows;
    const int configured_launch_rows = 16384;
    m.prefill_launch_rows = configured_launch_rows;
    flyx_program at_cap = prefill;
    at_cap.max_rows = configured_launch_rows;
    at_cap.temporary = 1;
    flyx_plan* p = nullptr;
    require(lower(&m, &at_cap, &p) == 0 && p, "a temporary plan of 16,384 rows lowers");
    plan_free(p);
    flyx_program over = prefill;
    over.max_rows = configured_launch_rows + 1;
    for (const int temporary : {0, 1}) {
      over.temporary = temporary;
      p = nullptr;
      const int rc = lower(&m, &over, &p);
      if (p) plan_free(p);
      require(rc != 0 && !p && g_error.find(std::to_string(configured_launch_rows) + " at most") != std::string::npos,
              "a prefill pass above the configured launch limit refuses and names the limit");
    }
    m.prefill_launch_rows = launch_rows;
  }

  // A session's device arena, in pieces where the driver maps memory (device_pieces) or else one allocation, and the
  // counting sequence's single piece (device_alias): each asks device_room first.
  const flyx_seq_layout layout{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  flyx_seq* seq = nullptr;
  refuse_room = true;
  allocation_error = cudaErrorMemoryAllocation;
  require(seq_new_in(&m, &layout, &seq) == FLYX_ERR_OOM && !seq, "device arena OOM through seq_new_in");
  flyx_plan round{};
  plan_lowered(&m, &round);  // graph_room must create its counting sequence
  flyx_seq_size size{};
  require(seq_size(&m, &layout, &size) == FLYX_ERR_OOM &&
              g_error.find("sizing the round graphs") != std::string::npos,
          "counting sequence arena OOM through seq_size");
  refuse_room = false;
  allocation_error = cudaSuccess;
  room_error = true;
  require(seq_size(&m, &layout, &size) == -1, "other arena errors retain their status");
  room_error = false;
}

// NVML's figures as gpu_memory makes them the device's free and total memory on Windows: the total less what the
// driver reserves of the device for itself where nvmlDeviceGetMemoryInfo_v2 tells it, the used memory nvidia-smi
// shows plus the free memory (RTX 5070 Ti, driver 610.88: 16,303 MiB, 308 reserved).  Without v2, the free memory
// alone; with figures that do not add up, cudaMemGetInfo's.
void memory_figures() {
  constexpr uint64_t kMiB = 1ull << 20;
  auto made = [](const NvmlFigures& n, size_t* free, size_t* total) {
    *free = 1, *total = 16303 * kMiB;  // cudaMemGetInfo's
    memory_of(n, free, total);
  };
  size_t free = 0, total = 0;
  NvmlFigures v2;
  v2.v2 = true, v2.total = 16303 * kMiB, v2.reserved = 308 * kMiB, v2.free = 10326 * kMiB;
  made(v2, &free, &total);
  require(free == 10326 * kMiB && total == 15995 * kMiB, "the reserved memory is no program's: out of the total");
  NvmlFigures v1;
  v1.v1 = true, v1.total = 16303 * kMiB, v1.free = 10326 * kMiB;
  made(v1, &free, &total);
  require(free == 10326 * kMiB && total == 16303 * kMiB, "without v2 the free memory alone");
  NvmlFigures odd = v2;
  odd.reserved = 16303 * kMiB;
  made(odd, &free, &total);
  require(free == 1 && total == 16303 * kMiB, "a reserve as large as the device: cudaMemGetInfo's figures");
  odd = v2;
  odd.free = 16000 * kMiB;
  made(odd, &free, &total);
  require(free == 1 && total == 16303 * kMiB, "more free than the device less its reserve: cudaMemGetInfo's");
  made(NvmlFigures{}, &free, &total);
  require(free == 1 && total == 16303 * kMiB, "no NVML: cudaMemGetInfo's figures");
}

// What this process holds of the device as Windows counts it (DXGI, the adapter of device 0); 0 where the system
// does not tell a process's share, and the checks of what the memory took are skipped: the device's free memory is
// every program's, and the GPU tests run beside each other.
int64_t held_now() {
  CK(cudaDeviceSynchronize());
  return int64_t(gpu_process_memory());
}

// device_pieces: device memory in pieces of kPieceBytes (or of the granularity, where it is larger) that hold what is
// written to each, and take what they map; device_alias: a range as long over one piece, where a byte written shows at
// the same offset in every other piece; both give their memory back when released (a session's arena and the counting
// sequence's: build_seq).
void pieces_and_alias() {
  constexpr size_t kMiB = 1ull << 20, kBytes = 64 * kMiB + 12345;
  CK(cudaSetDevice(0));
  remember_device(0);  // the adapter gpu_process_memory reads
  const size_t gran = vmm_granularity(), piece = std::max(gran, kPieceBytes / gran * gran);
  const int64_t before = held_now();
  const bool counted = before > 0;
  if (!counted) std::printf("  device_pieces, device_alias: no process memory figure, what they take not checked\n");
  {
    DevicePieces pieces;
    unsigned char* p = static_cast<unsigned char*>(device_pieces(kBytes, &pieces));
    if (!p) {
      std::printf("  skip device_pieces: the driver maps no memory\n");
      return;
    }
    require(pieces.bytes >= kBytes && pieces.bytes % gran == 0 && pieces.mapped == pieces.bytes &&
                pieces.handles.size() == (pieces.bytes + piece - 1) / piece,
            "device_pieces: the range in pieces");
    for (size_t i = 0; i < pieces.handles.size(); ++i) CK(cudaMemset(p + i * piece, int(i + 1), 16));
    std::vector<unsigned char> got(pieces.handles.size());
    for (size_t i = 0; i < got.size(); ++i) CK(cudaMemcpy(&got[i], p + i * piece, 1, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got.size(); ++i) require(got[i] == (i + 1) % 256, "device_pieces: each piece its own");
    const int64_t took = held_now() - before;
    require(!counted || (took >= int64_t(64 * kMiB) && took <= int64_t(pieces.bytes + 4 * kMiB)),
            "device_pieces: what it maps");
  }
  require(!counted || held_now() <= before + int64_t(2 * kMiB), "device_pieces: the memory back when released");
  {
    DevicePieces alias;
    unsigned char* p = static_cast<unsigned char*>(device_alias(kBytes, &alias));
    require(p && alias.granule_mappings && alias.handles.size() == 1 && alias.bytes >= kBytes &&
                alias.mapped == alias.bytes,
            "device_alias: one piece");
    const int64_t took = held_now() - before;
    require(!counted || took <= int64_t(gran + 2 * kMiB), "device_alias: one piece of memory under the range");
    CK(cudaMemset(p + 5, 0x5a, 1));
    unsigned char at[2] = {};
    CK(cudaMemcpy(&at[0], p + gran + 5, 1, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&at[1], p + alias.bytes - gran + 5, 1, cudaMemcpyDeviceToHost));
    require(at[0] == 0x5a && at[1] == 0x5a, "device_alias: every piece the same memory");
  }
  require(!counted || held_now() <= before + int64_t(2 * kMiB), "device_alias: the memory back when released");
  {
    DevicePieces first, second;
    auto* a = static_cast<uint8_t*>(expert_pages(2 * gran, gran, &first));
    auto* b = static_cast<uint8_t*>(expert_pages(2 * gran, gran, &second));
    if (!a || !b) return;
    uint8_t* scratch = nullptr;
    CK(cudaMalloc(&scratch, gran));
    CK(cudaMemset(a, 0x45, gran));
    CK(cudaMemset(b + gran, 0x98, gran));
    DevicePieces slot;
    auto* staging = static_cast<uint8_t*>(expert_pages(2 * gran, 2 * gran, &slot));
    require(staging != nullptr, "device prompt slot");
    std::vector<uint8_t> hot{1, 0};
    MappedExpertPair::PromptPlane prompt;
    prompt.hot = &hot;
    prompt.source = a;
    prompt.bytes = gran + 13;  // the final granule is padded in VMM, but only 13 bytes belong to the plane
    prompt.dest = static_cast<uint8_t*>(expert_page_view({first.handles[0], slot.handles[1]}, &prompt.view));
    require(prompt.dest != nullptr, "contiguous prompt plane");
    CK(cudaMemset(staging, 0xaa, 2 * gran));
    CK(cudaMemset(a + gran, 0x72, gran));
    prompt.upload(nullptr);
    std::array<uint8_t, 15> edge{};
    CK(cudaMemcpy(edge.data(), prompt.dest + gran - 1, edge.size(), cudaMemcpyDeviceToHost));
    require(edge.front() == 0x45 && edge[1] == 0x72 && edge[13] == 0x72 && edge.back() == 0xaa,
            "resident and staged host pages preserve the tail of the slot");
    const auto resident = first.handles[0], host = second.handles[1];
    copy_expert_pages(first, 0, second, 1, scratch);
    CK(cudaStreamSynchronize(nullptr));
    exchange_expert_backing(first, 0, second, 1);
    replace_expert_view_page(prompt.view, 0, slot.handles[0]);
    hot[0] = 0;
    prompt.upload(nullptr);
    CK(cudaMemcpy(edge.data(), prompt.dest + gran - 1, edge.size(), cudaMemcpyDeviceToHost));
    require(edge.front() == 0x45 && edge[1] == 0x72 && edge.back() == 0xaa,
            "a demoted resident page is staged at the same prompt address");
    require(first.handles[0] == host && second.handles[1] == resident, "global page exchange preserves device quota");
    std::vector<uint8_t> bytes(gran);
    for (const auto [src, expected] : {std::pair{a, 0x45}, std::pair{b + gran, 0x98}}) {
      CK(cudaMemcpy(bytes.data(), src, gran, cudaMemcpyDeviceToHost));
      require(std::all_of(bytes.begin(), bytes.end(), [&](uint8_t v) { return v == expected; }),
              "each projection keeps its bytes and device address after promotion");
    }
    CK(cudaFree(scratch));
  }
  require(!counted || held_now() <= before + int64_t(2 * kMiB), "expert pages released after cross-layer exchange");
}

// The weights' arena (ModelAllocations::packing): while packing, alloc() carves each request from one range at 256-byte
// steps, mapped in pieces as the carving reaches them, and reports the physical VRAM mapped; a carved weight is never
// given back alone; past packing, alloc() and release() are cudaMalloc's again; a piece the room check refuses is the
// device's shortage; the arena's memory goes back when the model closes.
void arena_packing() {
  constexpr size_t kMiB = 1ull << 20;
  CK(cudaSetDevice(0));
  remember_device(0);
  const size_t piece = weight_arena_piece();
  const int64_t before = held_now();
  const bool counted = before > 0;
  {
    flyx_bmodel m;
    m.packing = true;
    const std::array<size_t, 5> asks{3 * kMiB, 300, 5 * kMiB + 1, 1, 2 * kMiB};
    std::vector<unsigned char*> got;
    for (size_t n : asks) got.push_back(m.alloc<unsigned char>(n));
    if (m.arena.off) {
      std::printf("  skip arena: the driver maps no memory\n");
      return;
    }
    require(piece > 0, "arena: weight_arena_piece() reports the driver piece size when VMM is active");
    size_t at = 0, asked = 0;
    for (size_t i = 0; i < asks.size(); ++i) {
      at = (at + 255) / 256 * 256;
      require(got[i] == reinterpret_cast<unsigned char*>(m.arena.pieces.va) + at && m.carved.count(got[i]) == 1,
              "arena: each weight carved after the last, 256-byte aligned");
      at += asks[i];
      asked += asks[i];
    }
    const size_t mapped = m.arena.pieces.mapped;
    flyx_memory_info mi{};
    require(memory(&m, &mi) == 0, "arena: memory() succeeds");
    require(m.allocs.empty() && m.bytes == mapped && mi.weights == mapped && m.arena.used == at && mapped > asked,
            "arena: m.bytes and memory().weights report the mapped physical VRAM, not just the carved bytes");
    require(mapped >= at && mapped < at + piece && m.arena.pieces.handles.size() == (mapped + piece - 1) / piece,
            "arena: mapped in pieces as far as the carving reached");
    for (size_t i = 0; i < asks.size(); ++i) CK(cudaMemset(got[i], int(i + 1), asks[i]));
    for (size_t i = 0; i < asks.size(); ++i) {
      unsigned char ends[2] = {};
      CK(cudaMemcpy(&ends[0], got[i], 1, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(&ends[1], got[i] + asks[i] - 1, 1, cudaMemcpyDeviceToHost));
      require(ends[0] == i + 1 && ends[1] == i + 1, "arena: each weight its own bytes");
    }
    bool refused = false;
    try {
      m.release(got[1], asks[1]);
    } catch (const std::logic_error&) {
      refused = true;
    }
    require(refused && m.bytes == mapped && m.carved.size() == asks.size(), "arena: a carved weight not given back alone");
    // Past the mapped pieces, a piece the room check refuses: the device's shortage, nothing carved.
    refuse_room = true;
    bool short_of_room = false;
    try {
      m.alloc<unsigned char>(m.arena.pieces.mapped - m.arena.used + 1);
    } catch (const OutOfDeviceMemory&) {
      short_of_room = true;
    }
    refuse_room = false;
    require(short_of_room && m.arena.used == at && m.bytes == mapped, "arena: a refused piece throws, carving nothing");
    m.packing = false;
    void* alone = m.alloc<unsigned char>(kMiB);
    require(m.allocs.count(alone) == 1 && !m.carved.count(alone) && m.bytes == mapped + kMiB,
            "arena: past packing, alloc is cudaMalloc's");
    m.release(alone, kMiB);
    require(m.allocs.empty() && m.bytes == mapped, "arena: past packing, release gives back");
    const int64_t took = held_now() - before;
    require(!counted || (took >= int64_t(10 * kMiB) && took <= int64_t(m.arena.pieces.mapped + 4 * kMiB)),
            "arena: what it maps");
  }
  require(!counted || held_now() <= before + int64_t(2 * kMiB), "arena: the memory back when the model closes");
}

// start_hybrid() allocates the mapped online share table (kHybridSlots bytes) via model->host_pinned so pinned_bytes
// and host_bytes report it rather than leaking an unaccounted cudaHostAlloc.
void hybrid_share_accounting() {
  if (!vmm_supported() || !expert_pages_supported()) {
    std::printf("  skip hybrid_share_accounting: the driver maps no expert pages\n");
    return;
  }
  constexpr int H = 256, I = 512, E = 32, V = 64;
  // IQ2_XXS: 66 bytes per 256-element block -> E * 2 * I * (H / 256) * 66 = 2,162,688 bytes (> 2 MiB VMM granule).
  const std::vector<uint8_t> gu_bytes(size_t(E) * 2 * I * (H / 256) * 66, 0);
  const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
  const std::vector<float> norm_w(H, 1.f);
  const std::vector<uint16_t> router_w(size_t(E) * H, 0);
  const std::vector<uint16_t> down_w(size_t(E) * H * I, 0);
  const std::vector<uint16_t> head_w(size_t(V) * H, 0);
  flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
  flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
  flyx_tensor_view tv_gu{"gate_up", FLYX_DT_GGML_IQ2_XXS, 3, {E, 2 * I, H}, gu_bytes.data(), gu_bytes.size()};
  flyx_tensor_view tv_down{"down", FLYX_DT_BF16, 3, {E, H, I}, down_w.data(), down_w.size() * 2};
  flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
  flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gu}, {&tv_down}, {&tv_head}};
  weights[3].activations = FLYX_ACT_Q8;

  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  auto& mb = blocks[1].moe;
  mb.hidden = H;
  mb.inter = I;
  mb.n_experts = E;
  mb.top_k = 2;
  mb.gating = 1;
  mb.norm_weights = 1;
  mb.route_scale = 1.f;
  mb.norm_eps = 1e-20f;
  mb.norm = {1, 0, 0.0, 1e-6};
  mb.router = 2;
  mb.router_bias = -1;
  mb.gate_up = 3;
  mb.down = 4;
  mb.post_conv = mb.res_query = mb.sconv = -1;
  mb.loop_ctrl_down = mb.loop_ctrl_gain = mb.loop_ctrl_forget = -1;
  mb.gate = mb.up = mb.gate_b = mb.up_b = mb.down_b = mb.router_logit_b = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};

  flyx_model_desc d{};
  d.hidden = H;
  d.vocab = V;
  d.weights = weights;
  d.n_weights = 6;
  d.blocks = blocks;
  d.n_blocks = 3;

  const flyx_backend_api* api = flyx_backend_get_api();
  auto open_with = [&](const char* opt_str) {
    flyx_open_options opts{};
    opts.options = opt_str;
    opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, opt_str);
    return m;
  };
  flyx_bmodel* off = open_with("head_cert=0,blocks=packed,expert_profile=0,expert_hybrid=0");
  const size_t pinned_off = off->pinned_bytes, host_off = off->host_bytes;
  api->close(off);
  flyx_bmodel* on =
      open_with("head_cert=0,blocks=packed,expert_profile=0,expert_hybrid=1,expert_hybrid_share=50,expert_hybrid_threads=1");
  const size_t pinned_on = on->pinned_bytes, host_on = on->host_bytes;
  const bool active = on->offload && on->offload->maps_experts() && on->offload->mapped_experts().hybrid() != nullptr;
  const size_t scratch_on = active ? on->offload->mapped_experts().hybrid()->scratch_bytes() : 0;
  api->close(on);
  if (!active) {
    std::printf("  skip hybrid_share_accounting: host reads on expert pages not supported\n");
    return;
  }
  require(pinned_on == pinned_off + kHybridSlots && host_on == host_off + kHybridSlots + scratch_on && scratch_on > 0,
          "start_hybrid accounts the kHybridSlots share table and hybrid scratch in pinned_bytes and host_bytes");
}

// flyx_moe_block::expert_prior (ABI 66): the backend reads a model-supplied per-expert routing count prior generically
// for any n_experts (here 32, not 128), places higher-scoring experts on device pages at load, and ignores the prior
// when expert_profile=0.
void generic_expert_prior() {
  if (!vmm_supported() || !expert_pages_supported() || vmm_granularity() > (4u << 20)) {
    std::printf("  skip generic_expert_prior: the driver maps no expert pages at <= 4 MiB granularity\n");
    return;
  }
  constexpr int H = 256, I = 512, E = 32, V = 64;
  const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
  const std::vector<float> norm_w(H, 1.f);
  const std::vector<uint16_t> router_w(size_t(E) * H, 0);
  std::vector<uint16_t> gu_w(size_t(E) * 2 * I * H, 0);
  std::vector<uint16_t> down_w(size_t(E) * H * I, 0);
  for (int e = 0; e < E; ++e) {
    gu_w[size_t(e) * 2 * I * H] = uint16_t(0x3f00 + e);
    down_w[size_t(e) * H * I] = uint16_t(0x4000 + e);
  }
  const std::vector<uint16_t> head_w(size_t(V) * H, 0);
  std::array<uint16_t, E> prior{};
  for (int e = 0; e < E; ++e) prior[size_t(e)] = e < E / 2 ? 1 : 1000;

  flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
  flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
  flyx_tensor_view tv_gu{"gate_up", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_w.data(), gu_w.size() * 2};
  flyx_tensor_view tv_down{"down", FLYX_DT_BF16, 3, {E, H, I}, down_w.data(), down_w.size() * 2};
  flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
  flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gu}, {&tv_down}, {&tv_head}};

  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  auto& mb = blocks[1].moe;
  mb.hidden = H;
  mb.inter = I;
  mb.n_experts = E;
  mb.top_k = 4;
  mb.gating = 1;
  mb.norm_weights = 1;
  mb.route_scale = 1.f;
  mb.norm_eps = 1e-20f;
  mb.norm = {1, 0, 0.0, 1e-6};
  mb.router = 2;
  mb.router_bias = -1;
  mb.gate_up = 3;
  mb.down = 4;
  mb.post_conv = mb.res_query = mb.sconv = -1;
  mb.loop_ctrl_down = mb.loop_ctrl_gain = mb.loop_ctrl_forget = -1;
  mb.gate = mb.up = mb.gate_b = mb.up_b = mb.down_b = mb.router_logit_b = -1;
  mb.expert_prior = prior.data();
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};

  flyx_model_desc d{};
  d.hidden = H;
  d.vocab = V;
  d.weights = weights;
  d.n_weights = 6;
  d.blocks = blocks;
  d.n_blocks = 3;

  const flyx_backend_api* api = flyx_backend_get_api();
  const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-loader-test-generic-prior";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  auto check_residency = [&](const std::string& opt_str, bool want_upper_half_hot, const char* msg) {
    flyx_open_options opts{};
    opts.options = opt_str.c_str();
    opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, msg);
    const auto& f = std::get<MoeBlock>(m->blocks[1]);
    require(f.mapped != nullptr && f.route_slots != nullptr && f.mapped->resident != nullptr, msg);
    std::vector<int> slots(E);
    std::vector<uint8_t> resident(E);
    CK(cudaMemcpy(slots.data(), f.route_slots, E * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(resident.data(), f.mapped->resident, E * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    api->close(m);
    for (int e = 0; e < E; ++e) {
      const bool hot = resident[size_t(slots[size_t(e)])] != 0;
      const bool expect = want_upper_half_hot ? (e >= E / 2) : (e < E / 2);
      require(hot == expect, msg);
    }
  };
  check_residency("head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string(), true,
                  "generic 32-expert prior places higher-scoring experts on device pages at load");
  check_residency("head_cert=0,blocks=bf16,expert_profile=0", false,
                  "expert_profile=0 ignores model-supplied expert_prior");
#ifdef _WIN32
  // The first layer is much hotter than the second. Warming the old load swaps backings across layers as well as
  // reordering slots within the first layer. The new load must start at the same placement with no page remaps.
  flyx_weight two_layer_weights[] = {
      weights[0], weights[1], weights[2], weights[3], weights[4], weights[5], weights[3], weights[4]};
  flyx_block two_layer_blocks[] = {blocks[0], blocks[1], blocks[1], blocks[2]};
  std::array<uint16_t, E> low{};
  low.fill(1);
  two_layer_blocks[2].moe.gate_up = 6;
  two_layer_blocks[2].moe.down = 7;
  two_layer_blocks[2].moe.expert_prior = low.data();
  prior.fill(1);
  d.n_weights = 8;
  d.weights = two_layer_weights;
  d.n_blocks = 4;
  d.blocks = two_layer_blocks;
  uint64_t fingerprint = kFingerprintSeed;
  for (int i : {1, 2}) {
    const auto& b = two_layer_blocks[i].moe;
    fingerprint = fingerprint_tensor(fingerprint, &tv_router, true);
    fingerprint = fingerprint_tensor(fingerprint, nullptr, true);
    fingerprint = fingerprint_tensor(fingerprint, two_layer_weights[b.gate_up].t, false);
    fingerprint = fingerprint_tensor(fingerprint, two_layer_weights[b.down].t, false);
    fingerprint = fingerprint_tensor(fingerprint, nullptr, false);
  }
  std::vector<ProfileLayer> saved{{{3, 4}, std::vector<uint64_t>(E)}, {{6, 7}, std::vector<uint64_t>(E)}};
  for (int e = 0; e < E; ++e) saved[0].scores[size_t(e)] = uint64_t(1000 + e);
  require(merge_expert_profile(expert_profile_file(tmp_dir, fingerprint), fingerprint, &saved),
          "write the skewed profile read by both loader paths");
  using Placement = std::tuple<std::array<int, E>, std::array<uint8_t, E>>;
  auto load = [&](bool preorder) {
    const std::string o = "head_cert=0,blocks=bf16,expert_path=mapped,expert_profile=" + tmp_dir.string() +
                          ",expert_load_order=" + (preorder ? "1" : "0");
    flyx_open_options opts{};
    opts.options = o.c_str();
    opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);
    flyx_bmodel* raw = nullptr;
    vmm_fault_for_test(INT_MAX - 1, 1, CUDA_ERROR_OUT_OF_MEMORY);  // count driver calls without a refusal
    const int rc = api->open(&d, &opts, &raw);
    const int calls = vmm_fault_calls_for_test();
    vmm_fault_for_test(0, 0, 0);
    require(rc == 0 && raw, "open two layers with a skewed expert profile");
    std::unique_ptr<flyx_bmodel, decltype(api->close)> m(raw, api->close);
    std::array<Placement, 2> actual;
    for (size_t i = 0; i < actual.size(); ++i) {
      const auto& f = std::get<MoeBlock>(m->blocks[i + 1]);
      auto& [slots, resident] = actual[i];
      CK(cudaMemcpy(slots.data(), f.route_slots, sizeof(slots), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(resident.data(), f.mapped->resident, sizeof(resident), cudaMemcpyDeviceToHost));
      for (size_t e = 0; e < slots.size(); ++e) {
        uint16_t gate = 0, down = 0;
        CK(cudaMemcpy(&gate, f.gate_up.w + size_t(slots[e]) * 2 * I * H, sizeof(gate), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&down, f.down.w + size_t(slots[e]) * H * I, sizeof(down), cudaMemcpyDeviceToHost));
        require(gate == gu_w[e * 2 * I * H] && down == down_w[e * H * I],
                "the route slot reads the corresponding logical expert's bytes");
      }
    }
    return std::pair{actual, calls};
  };
  const auto [legacy, legacy_calls] = load(false);
  const auto [preordered, preordered_calls] = load(true);
  require(legacy == preordered, "profile-first upload matches the legacy expert permutation and residency");
  require(preordered_calls < legacy_calls, "profile-first upload eliminates startup page remaps");
#endif
  std::filesystem::remove_all(tmp_dir, ec);
}

// Multi-plane mapped experts (different payload strides and smaller scale planes): every plane of a layer is sized to
// cover the same aligned resident slot count so resident() matches actual on-device slots instead of dropping to 0%
// when a small scale plane's floor(hot * stride / granule) is 0.  Estimate and open agree, set_resident preserves
// alignment and round-trips bytes, and priced BetweenRequests promotion does not evict scale pages backing hot payload
// slots.
void mapped_plane_alignment() {
  constexpr size_t kGran = 2u << 20;
  // Pure formula check on Flash-Next UD-IQ1_S geometry (E=512, down payload 475,136 B, gate/up payload 409,600 B,
  // down scales 16,384 B, gate/up scales 12,800 B).
  {
    constexpr size_t E = 512, kDown = 475136, kGu = 409600, kDownS = 16384, kGuS = 12800;
    const size_t r148 = mapped_layer_resident_slots(kDown, E, 148, kGran);
    require(r148 == 145, "Flash-Next at hot=148 aligns to 145 resident slots (33 down payload pages)");
    require(mapped_plane_device_pages((E * kDown + kGran - 1) / kGran, kDown, E, r148, kGran) == 33,
            "down payload gets 33 device pages for 145 slots");
    require(mapped_plane_device_pages((E * kGu + kGran - 1) / kGran, kGu, E, r148, kGran) == 29,
            "gate/up payload gets 29 device pages to cover all 145 slots");
    require(mapped_plane_device_pages((E * kDownS + kGran - 1) / kGran, kDownS, E, r148, kGran) == 2,
            "down scales get 2 device pages to cover all 145 slots");
    require(mapped_plane_device_pages((E * kGuS + kGran - 1) / kGran, kGuS, E, r148, kGran) == 1,
            "gate/up scales get 1 device page instead of floor=0 so all 145 slots are complete");
    const size_t r511 = mapped_layer_resident_slots(kDown, E, 511, kGran);
    const size_t down_pages = (E * kDown + kGran - 1) / kGran;
    require(r511 < E && mapped_plane_device_pages(down_pages, kDown, E, r511, kGran) < down_pages,
            "hot=E-1 keeps at least one host page on the widest plane");
  }

  if (!vmm_supported() || !expert_pages_supported() || vmm_granularity() > kGran) {
    std::printf("  skip mapped_plane_alignment (GPU): the driver maps no expert pages at <= 2 MiB granularity\n");
    return;
  }
  const size_t gran = vmm_granularity();
  // Separate gate/up (GGML NVFP4: payload stride 1 MiB, scale stride 128 KiB -> 2 pages at 2 MiB) and BF16 down
  // (stride 4 MiB -> 64 pages).  At hot=3, floor(3 * 128 KiB / 2 MiB) == 0 and floor(3 * 1 MiB / 2 MiB) == 1, whereas
  // aligned sizing gives R=3 slots across every plane (down: 6 pages, gate/up payload: 2 pages, gate/up scales: 1).
  constexpr int H = 2048, I = 1024, E = 32, V = 64;
  const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
  const std::vector<float> norm_w(H, 1.f);
  const std::vector<uint16_t> router_w(size_t(E) * H, 0);
  const std::vector<uint8_t> nvfp4_w(size_t(E) * I * (H / 64) * 36, 0);
  std::vector<uint16_t> down_w(size_t(E) * H * I, 0);
#ifdef _WIN32
  for (size_t i = 0, stride = gran / sizeof(uint16_t); i < down_w.size(); i += stride)
    down_w[i] = uint16_t(0x3f00 + i / stride);
#endif
  const std::vector<uint16_t> head_w(size_t(V) * H, 0);
  std::array<uint16_t, E> prior{};
  for (int e = 0; e < E; ++e) prior[size_t(e)] = e >= E / 2 ? 1000 : 1;

  flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
  flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
  flyx_tensor_view tv_gate{"gate", FLYX_DT_GGML_NVFP4, 3, {E, I, H}, nvfp4_w.data(), nvfp4_w.size()};
  flyx_tensor_view tv_up{"up", FLYX_DT_GGML_NVFP4, 3, {E, I, H}, nvfp4_w.data(), nvfp4_w.size()};
  flyx_tensor_view tv_down{"down", FLYX_DT_BF16, 3, {E, H, I}, down_w.data(), down_w.size() * 2};
  flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
  flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gate}, {&tv_up}, {&tv_down}, {&tv_head}};

  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  auto& mb = blocks[1].moe;
  mb.hidden = H;
  mb.inter = I;
  mb.n_experts = E;
  mb.top_k = 2;
  mb.gating = 1;
  mb.norm_weights = 1;
  mb.route_scale = 1.f;
  mb.norm_eps = 1e-20f;
  mb.norm = {1, 0, 0.0, 1e-6};
  mb.router = 2;
  mb.router_bias = -1;
  mb.gate_up = -1;
  mb.separate_gate_up = 1;
  mb.gate = 3;
  mb.up = 4;
  mb.down = 5;
  mb.post_conv = mb.res_query = mb.sconv = -1;
  mb.loop_ctrl_down = mb.loop_ctrl_gain = mb.loop_ctrl_forget = -1;
  mb.gate_b = mb.up_b = mb.down_b = mb.router_logit_b = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 6, V, 0.f, 0};

  flyx_model_desc d{};
  d.hidden = H;
  d.vocab = V;
  d.weights = weights;
  d.n_weights = 7;
  d.blocks = blocks;
  d.n_blocks = 3;

  const flyx_backend_api* api = flyx_backend_get_api();
  const size_t max_stride = size_t(H) * I * sizeof(uint16_t);
  const size_t expect_r3 = mapped_layer_resident_slots(max_stride, E, 3, gran);
  const size_t expect_r6 = mapped_layer_resident_slots(max_stride, E, 6, gran);
  require(expect_r3 == 3 && expect_r6 == 6, "down stride (4 MiB) yields exact resident slot counts at 3 and 6");

  auto read_resident = [](flyx_bmodel* m, std::vector<int>* slots_out) {
    const auto& f = std::get<MoeBlock>(m->blocks[1]);
    require(f.mapped != nullptr && f.route_slots != nullptr && f.mapped->resident != nullptr,
            "separate_gate_up mapped block exposes route_slots and resident");
    std::vector<uint8_t> res(E);
    CK(cudaMemcpy(res.data(), f.mapped->resident, E * sizeof(uint8_t), cudaMemcpyDeviceToHost));
    if (slots_out) {
      slots_out->resize(E);
      CK(cudaMemcpy(slots_out->data(), f.route_slots, E * sizeof(int), cudaMemcpyDeviceToHost));
    }
    return res;
  };

  {  // Cold start without a prior: estimate == open, slots 0..R-1 all resident, set_resident preserves alignment.
    flyx_open_options opts{};
    opts.options = "head_cert=0,blocks=packed,expert_profile=0,embed=gpu";
    opts.gpu_experts_plus_one = flyx_encode_cap(3);
    flyx_load_estimate est{};
    require(estimate_load(&d, &opts, 0, 0, &est) == 0, "estimate aligned multi-plane mapped model");
    {
      BackendOptions bo{};
      std::string err;
      require(parse_options(opts.options, &bo, &err), "parse options for aligned bind check");
      bo.gpu_experts = 3;
      bo.keep_expert_archive = bo.expert_prefill_min != 0;
      flyx_bmodel m_bind(std::move(bo));
      bind(&m_bind, d);
      require(m_bind.bytes == est.weights_bytes && m_bind.pinned_bytes == est.offload_pinned_bytes &&
                  m_bind.host_bytes - m_bind.pinned_bytes == est.offload_pageable_bytes,
              ("aligned multi-plane estimate matches bind() device, pinned and pageable bytes (bytes=" +
               std::to_string(m_bind.bytes) + "/" + std::to_string(est.weights_bytes) +
               " pinned=" + std::to_string(m_bind.pinned_bytes) + "/" + std::to_string(est.offload_pinned_bytes) +
               " page=" + std::to_string(m_bind.host_bytes - m_bind.pinned_bytes) + "/" +
               std::to_string(est.offload_pageable_bytes) + ")")
                  .c_str());
    }
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, "open aligned multi-plane mapped model");
    require(m->pinned_bytes == est.offload_pinned_bytes &&
                m->host_bytes - m->pinned_bytes == est.offload_pageable_bytes,
            "aligned multi-plane estimate matches open_model pinned and pageable bytes");
    const size_t initial_bytes = m->bytes;
    auto check_prefix = [&](size_t want, const char* msg) {
      const auto res = read_resident(m, nullptr);
      size_t count = 0;
      for (size_t s = 0; s < E; ++s) {
        require((res[s] != 0) == (s < want), msg);
        count += res[s] != 0;
      }
      require(count == want, msg);
    };
    const size_t payload_bytes = max_stride + 2 * (size_t(I) * (H / 64) * 32);
    const size_t scale_stride = size_t(I) * (H / 64) * 4;
    check_prefix(expect_r3, "initial hot=3 keeps slots 0..2 resident across every plane (not 0%)");
    require(m->offload->mapped_experts().measured_read_ms_per_byte() > 0.0,
            "measure_reads() measures host reads when both payload and scale planes have host pages");
    require(std::abs(m->offload->mapped_experts().measured_host_bytes() - double(payload_bytes + 2 * scale_stride)) < 1.0,
            "measure_reads() counts host-resident scale plane bytes alongside payload bytes for cold host slots");
    flyx_residency_cost cost{};
    require(api->set_expert_residency(m, 6, &cost) == 0 && cost.pages > 0, "grow residency 3 -> 6");
    check_prefix(expect_r6, "set_resident(6) keeps slots 0..5 resident across every plane");
    require(api->set_expert_residency(m, 3, &cost) == 0 && cost.pages > 0 && m->bytes == initial_bytes,
            "shrink residency 6 -> 3 restores exact initial bytes");
    check_prefix(expect_r3, "set_resident(3) restores slots 0..2 resident across every plane");
    // The per-layer entry (ABI 91): the same counts a layer at a time move the same pages, and the counts come back.
    require(flyx_backend_has_residency_layers(api), "the CUDA backend takes per-layer residency counts");
    const auto layers = collect_target_layers(m);
    require(!layers.empty(), "the model has target layers");
    {
      std::vector<int32_t> want(layers.size(), 0);
      for (size_t l = 0; l < layers.size(); ++l)
        for (int bi : layers[l])
          if (std::holds_alternative<MoeBlock>(m->blocks[size_t(bi)])) want[l] = 6;
      flyx_residency_abilities rab{};
      require(api->residency_abilities && api->residency_abilities(m, &rab) == 0, "query residency abilities");
      if (!rab.can_move_at_runtime[FLYX_WEIGHT_ROUTED_EXPERT]) {
        // No layer placement rode this open, so the backing is not movable per layer: the entry
        // answers 2 ("this load can never make it") and nothing moves. Per-layer moves on a
        // placed open are covered by whole-layer-moves.
        require(api->set_expert_residency_layers(m, want.data(), uint32_t(want.size()), &cost) == 2,
                "per-layer moves refused without an open-time layer placement");
        check_prefix(expect_r3, "a refused per-layer grow moved nothing");
      } else {
        require(api->set_expert_residency_layers(m, want.data(), uint32_t(want.size()), &cost) == 0 &&
                    cost.pages > 0,
                "per-layer grow 3 -> 6");
      check_prefix(expect_r6, "per-layer 6 keeps slots 0..5 resident across every plane");
      require(api->set_expert_residency_layers(m, want.data(), uint32_t(want.size()), &cost) == 0 && cost.pages == 0,
              "the same per-layer counts again move no page");
      for (auto& w : want)
        if (w) w = 3;
      require(api->set_expert_residency_layers(m, want.data(), uint32_t(want.size()), &cost) == 0 && cost.pages > 0 &&
                  m->bytes == initial_bytes,
              "per-layer shrink 6 -> 3 restores exact initial bytes");
      check_prefix(expect_r3, "per-layer 3 restores slots 0..2 resident across every plane");
      for (auto& w : want)
        if (w) w = int32_t(E) + 1;
      require(api->set_expert_residency_layers(m, want.data(), uint32_t(want.size()), &cost) < 0,
              "a count past the layer's experts is refused");
      require(api->set_expert_residency_layers(m, nullptr, 0, &cost) == 0, "no counts asks only");
      check_prefix(expect_r3, "a refused count moved nothing");
      }
    }
    api->close(m);
  }

  {  // A shrink stops at an explicit pinned budget (pinned_host_mb), the pages moved before it standing, as the open's
     // plan fits its pages to the same budget.  Before, the shrink pinned host pages past it.
    const std::string plain = "head_cert=0,blocks=packed,expert_profile=0,embed=gpu";
    flyx_open_options opts{};
    opts.options = plain.c_str();
    opts.gpu_experts_plus_one = flyx_encode_cap(6);
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, "open a mapped model at 6 experts, no pinned cap");
    const size_t pinned6 = m->pinned_bytes;
    flyx_residency_cost cost{};
    require(api->set_expert_residency(m, 3, &cost) == 0 && cost.pages > 1, "shrink 6 -> 3 with no pinned cap");
    const size_t pinned3 = m->pinned_bytes;
    const uint32_t pages = cost.pages;
    api->close(m);
    const size_t cap = (pinned6 + (pinned3 - pinned6) / 2) >> 20 << 20;
    const std::string capped = plain + ",pinned_host_mb=" + std::to_string(cap >> 20);
    opts.options = capped.c_str();
    m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr && m->pinned_bytes == pinned6,
            "open at 6 experts under a pinned cap between the two splits' pins");
    cost = {};
    const int rc = api->set_expert_residency(m, 3, &cost);
    require(rc != 0 && m->pinned_bytes <= cap && cost.pages < pages && (cap - pinned6 < gran || cost.pages > 0),
            ("a shrink past the pinned cap stops at it, the pages before it moved (" + std::to_string(cost.pages) +
             " of " + std::to_string(pages) + ", " + std::to_string(m->pinned_bytes >> 20) + " MiB pinned, cap " +
             std::to_string(cap >> 20) + " MiB)")
                .c_str());
    require(api->set_expert_residency(m, 6, &cost) == 0 && m->pinned_bytes == pinned6,
            "the stopped shrink grows back to 6 experts");
    api->close(m);
  }

  {  // A shrink whose page copy the device refuses for memory (WDDM, while the machine's memory is short) stops there
     // as at the pinned cap: FLYX_ERR_OOM, the pages before it moved, nothing latched, and the placement takes the way
     // back to 6 and the shrink to 3 again.  Before, the refusal failed the placement for good (every later change 2,
     // every round "mapped expert placement failed"), and on Windows the device's context with it.  Pages one by one,
     // and on Windows a plane's pages in one batch (expert_relocate_batch).
    for (const bool batched : {false, true}) {
#ifndef _WIN32
      if (batched) continue;
#endif
      const std::string o = std::string("head_cert=0,blocks=packed,expert_profile=0,embed=gpu") +
                            (batched ? ",expert_relocate_batch=1" : "");
      flyx_open_options opts{};
      opts.options = o.c_str();
      opts.gpu_experts_plus_one = flyx_encode_cap(6);
      flyx_bmodel* m = nullptr;
      require(api->open(&d, &opts, &m) == 0 && m != nullptr, "open a mapped model at 6 experts for a refused copy");
      const size_t pinned6 = m->pinned_bytes, bytes6 = m->bytes;
      flyx_residency_cost cost{};
      expert_copy_fault_for_test(2, 1, int(cudaErrorMemoryAllocation));  // the second page's (or plane's) copy
      const int rc = api->set_expert_residency(m, 3, &cost);
      const std::string why = api->last_error() ? api->last_error() : "";
      expert_copy_fault_for_test(0, 0, 0);
      require(rc == FLYX_ERR_OOM && !device_lost() && cudaGetLastError() == cudaSuccess && cost.pages >= 1 &&
                  m->pinned_bytes == pinned6 + size_t(cost.pages) * gran,
              ("a shrink whose copy the device refuses for memory stops there, the pages before it moved (" +
               std::to_string(rc) + ", " + std::to_string(cost.pages) + " pages" + (batched ? ", batched" : "") +
               "; " + why + ")")
                  .c_str());
      require(api->set_expert_residency(m, -1, &cost) == 0, "the placement still takes changes");
      require(api->set_expert_residency(m, 6, &cost) == 0 && m->pinned_bytes == pinned6 && m->bytes == bytes6,
              "the stopped shrink grows back to 6 experts");
      require(api->set_expert_residency(m, 3, &cost) == 0 && cost.pages > 1, "and shrinks to 3 unrefused");
      api->close(m);
    }
  }

  {  // keep_lent_pages (ABI 75), as a prefill loan calls it: the lend's shrink keeps the device pages it frees, a
     // temporary plan's buffers map them and ask the device for no room, the rest is freed; its plan_free keeps them
     // again and the return's grow takes them back, asking room only for the pages the buffers did not hold.  Without
     // it the lend frees its pages and the buffers take new memory, which Windows placed partly in host memory
     // (LentPages: the loan's passes some 190 times slower).
    flyx_open_options opts{};
    opts.options = "head_cert=0,blocks=packed,expert_profile=0,embed=gpu";
#ifdef _WIN32
    opts.options = "head_cert=0,blocks=packed,expert_profile=0,embed=gpu,expert_relocate_batch=1";
#endif
    opts.gpu_experts_plus_one = flyx_encode_cap(6);
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, "open a mapped model at 6 experts for lent pages");
    require(api->keep_lent_pages != nullptr, "the CUDA backend keeps a loan's lent pages (keep_lent_pages)");
    const flyx_node nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 1, 0}};
    flyx_program wide{FLYX_PHASE_PREFILL, 0, 16, 3, nodes, 0, nullptr, 0};
    wide.temporary = 1;
    const size_t bytes_at_6 = m->bytes;
#ifdef _WIN32
    const auto* down = std::get<MoeBlock>(m->blocks[1]).down.w;
    auto check_down = [&] {
      for (size_t i = 0, stride = gran / sizeof(uint16_t); i < down_w.size(); i += stride) {
        uint16_t word = 0;
        CK(cudaMemcpy(&word, down + i, sizeof(word), cudaMemcpyDeviceToHost));
        require(word == down_w[i], "the loan keeps the unique contents of each down page");
      }
    };
    const auto resident_at_6 = read_resident(m, nullptr);
    check_down();
#endif

    require(api->keep_lent_pages(m, 1) == 0, "keep_lent_pages on");
    flyx_residency_cost cost{};
    require(api->set_expert_residency(m, 3, &cost) == 0 && cost.pages > 0, "lend: residency 6 -> 3");
    const size_t lent = m->lent_pages.kept();
    require(lent == cost.pages, "the lend keeps every device page it frees");
    std::set<unsigned long long> lent_handles;
    {
      std::lock_guard<std::mutex> lock(m->lent_pages.mu);
      lent_handles.insert(m->lent_pages.handles.begin(), m->lent_pages.handles.end());
    }
    size_t rooms = room_calls;
    flyx_plan* tmp = nullptr;
    require(api->lower(m, &wide, &tmp) == 0 && tmp && tmp->owned_prefill_pieces, "a loan's temporary plan lowers");
    const auto& ws = tmp->owned_prefill_pieces->handles;
    require(!ws.empty() && ws.size() <= lent, "the fixture's workspace fits in the lent pages");
    require(std::all_of(ws.begin(), ws.end(), [&](unsigned long long h) { return lent_handles.count(h) != 0; }),
            "the workspace maps the lent device pages");
    require(room_calls == rooms, "the workspace asks the device for no room (no memory taken again)");
    require(m->lent_pages.kept() == 0, "the lent pages the workspace leaves are freed once it is made");
    require(api->keep_lent_pages(m, 0) == 0 && api->keep_lent_pages(m, 1) == 0, "keep off, and on for the return");

    const std::set<unsigned long long> ws_handles(ws.begin(), ws.end());
    api->plan_free(tmp);
    require(m->lent_pages.kept() == ws_handles.size(), "the freed workspace's pages kept for the return");
    rooms = room_calls;
#ifdef _WIN32
    // Only single-page staging reservations fit. The first copy's map and access succeed, but all three unmap
    // attempts are refused. No page has been committed, and the workspace's loan handles are still available.
    const auto resident_at_3 = read_resident(m, nullptr);
    vmm_limit_expert_staging_for_test(1);
    vmm_fault_for_test(3, 3, CUDA_ERROR_OUT_OF_MEMORY);
    const int refusal = api->set_expert_residency(m, 6, &cost);
    const int cleanup_calls = vmm_fault_calls_for_test();
    vmm_fault_for_test(0, 0, 0);
    require(refusal < 0 && cleanup_calls == 5 && cost.pages == 0 && m->lent_pages.kept() == ws_handles.size(),
            "a staging cleanup refusal leaves the loan return uncommitted");
    require(read_resident(m, nullptr) == resident_at_3, "a refused staging cleanup preserves the published residency");
    check_down();
    // Even the unchanged split reclaims the retained alias. The first unmap refuses once and the next succeeds.
    vmm_fault_for_test(1, 1, CUDA_ERROR_OUT_OF_MEMORY);
    const int cleanup = api->set_expert_residency(m, 3, &cost);
    const int retried_calls = vmm_fault_calls_for_test();
    vmm_fault_for_test(0, 0, 0);
    require(cleanup == 0 && retried_calls == 2 && cost.pages == 0 && m->lent_pages.kept() == ws_handles.size(),
            "the unchanged split retries cleanup of the retained alias without moving any loan pages");
#endif
    const int returned = api->set_expert_residency(m, 6, &cost);
#ifdef _WIN32
    const size_t fragmented = vmm_expert_staging_refusals_for_test();
    vmm_limit_expert_staging_for_test(0);
    vmm_fault_for_test(0, 0, 0);
    require(fragmented > 0, "the batch return ran and fell back after a multi-page reservation refused");
#endif
    require(returned == 0 && cost.pages == lent && m->bytes == bytes_at_6,
            "return: residency 3 -> 6");
    require(room_calls - rooms == lent - ws_handles.size(),
            "the return asks room only for the pages the workspace did not hold");
    require(m->lent_pages.kept() == 0, "the return takes every kept page back");
#ifdef _WIN32
    require(read_resident(m, nullptr) == resident_at_6, "the batched loan restores the original residency");
    check_down();
#endif
    require(api->keep_lent_pages(m, 0) == 0, "keep_lent_pages off");

    // Off: the lend frees its pages and the workspace takes new memory, as before the ABI.
    require(api->set_expert_residency(m, 3, &cost) == 0 && m->lent_pages.kept() == 0, "a lend unkept frees its pages");
    rooms = room_calls;
    tmp = nullptr;
    require(api->lower(m, &wide, &tmp) == 0 && tmp && room_calls > rooms, "an unkept workspace asks for room");
    api->plan_free(tmp);
    require(m->lent_pages.kept() == 0 && api->set_expert_residency(m, 6, &cost) == 0 && m->bytes == bytes_at_6,
            "an unkept workspace's pages freed, the return made");
    api->close(m);
  }

  {  // Fully-resident small scale plane beside cold payload pages: at hot = gran / 128 KiB + 1 (17 at 2 MiB), both
     // 2-page NVFP4 scale planes sit 100% on the device while gate/up/down payload planes still hold cold slots.
     // measure_reads() must classify slots by paging payload planes rather than bailing out with read_ms_per_byte_==0,
     // and must count only the payload bytes that actually sit in host memory.
    const size_t payload_bytes = max_stride + 2 * (size_t(I) * (H / 64) * 32);
    const size_t scale_stride = size_t(I) * (H / 64) * 4;
    const size_t scale_pages = (size_t(E) * scale_stride + gran - 1) / gran;
    const size_t hot_full_scale = std::min<size_t>(E - 4, gran / scale_stride + 1);
    const size_t r_full_scale = mapped_layer_resident_slots(max_stride, E, hot_full_scale, gran);
    require(mapped_plane_device_pages(scale_pages, scale_stride, E, r_full_scale, gran) == scale_pages,
            "hot_full_scale places every page of the 2-page scale plane on the device");
    const size_t down_pages = (size_t(E) * max_stride + gran - 1) / gran;
    require(mapped_plane_device_pages(down_pages, max_stride, E, r_full_scale, gran) < down_pages,
            "hot_full_scale keeps cold payload pages on the host");
    flyx_open_options opts{};
    opts.options = "head_cert=0,blocks=packed,expert_profile=0,embed=gpu";
    opts.gpu_experts_plus_one = flyx_encode_cap(int(hot_full_scale));
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, "open model with fully-resident 2-page scale plane");
    const auto res = read_resident(m, nullptr);
    size_t count = 0;
    for (size_t s = 0; s < E; ++s) {
      require((res[s] != 0) == (s < r_full_scale), "fully-resident scale plane preserves prefix slot residency");
      count += res[s] != 0;
    }
    require(count == r_full_scale, "fully-resident scale plane matches expected resident slot count");
    require(m->offload->mapped_experts().measured_read_ms_per_byte() > 0.0,
            "measure_reads() still measures host payload reads when small scale planes are 100% resident");
    require(std::abs(m->offload->mapped_experts().measured_host_bytes() - double(payload_bytes)) < 1.0,
            "measure_reads() excludes 100% device-resident scale plane bytes from host_bytes");
    api->close(m);
  }

  {  // With a prior favoring upper half (e >= 16): promoted slots are complete across all planes, and a subsequent
     // BetweenRequests promotion does not evict scale pages backing hot payload slots.
    mb.expert_prior = prior.data();
    const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-loader-test-plane-align";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    const std::string opt_str = "head_cert=0,blocks=packed,expert_profile=" + tmp_dir.string();
    flyx_open_options opts{};
    opts.options = opt_str.c_str();
    opts.gpu_experts_plus_one = flyx_encode_cap(3);
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, "open prior-placed multi-plane mapped model");
    std::vector<int> slots;
    auto res = read_resident(m, &slots);
    size_t hot_upper = 0, hot_total = 0;
    for (int e = 0; e < E; ++e) {
      if (res[size_t(slots[size_t(e)])] != 0) {
        ++hot_total;
        if (e >= E / 2) ++hot_upper;
      }
    }
    require(hot_total == expect_r3 && hot_upper == expect_r3,
            "prior placement keeps all 3 top-ranked experts complete across payload and scale planes");

    const flyx_node pf_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 1, 0}};
    const flyx_program pf_prog{FLYX_PHASE_PREFILL, 0, 16, 3, pf_nodes, 0, nullptr, 0};
    const flyx_node rd_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                  {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
    const flyx_program rd_prog{FLYX_PHASE_ROUND, 0, 1, 5, rd_nodes, 0, nullptr, 0};
    flyx_plan *pf = nullptr, *rd = nullptr;
    flyx_seq* seq = nullptr;
    require(api->lower(m, &pf_prog, &pf) == 0 && api->lower(m, &rd_prog, &rd) == 0 &&
                api->seq_new(m, 32, &seq) == 0 && seq != nullptr,
            "lower plans and create sequence for BetweenRequests scale-page protection");
    const std::vector<int32_t> prompt = {1, 2, 3, 4};
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = 16;
    flyx_round_result r{};
    require(api->request_boundary(seq, 1) == 0 && api->prefill(pf, seq, prompt.data(), 4, &gen) == 0 &&
                api->read(seq, &r) == 0 && api->launch(rd, seq, &gen) == 0 && api->read(seq, &r) == 0 &&
                api->request_boundary(seq, 0) == 0,
            "run one request through BetweenRequests boundary");
    res = read_resident(m, nullptr);
    const size_t after_hot = size_t(std::count_if(res.begin(), res.end(), [](uint8_t v) { return v != 0; }));
    require(after_hot >= expect_r3, "BetweenRequests promotion does not evict scale pages backing hot experts");
    // Single-row round plan (width == 0 -> rows == 1) allocates single-row gather scratch when expert_gather=1.
    require(m->offload->mapped_experts().planned_rows() == 1 && seq->own.gather_rows == 1 &&
                seq->own.gathered != nullptr,
            "plain single-row round plan allocates R==1 gather scratch on mapped experts");
    api->seq_free(seq);
    // Growing to full residency guarantees zero cold routes and disables single-row gather.
    flyx_residency_cost full_cost{};
    require(api->set_expert_residency(m, E, &full_cost) == 0, "grow residency to full E");
    require(!std::get<MoeBlock>(m->blocks[1]).mapped->gather_for(1),
            "full residency turns single-row gather off");
    api->plan_free(rd);
    api->plan_free(pf);
    api->close(m);
    std::filesystem::remove_all(tmp_dir, ec);
  }
}

// Single-row banked moe_bank_gate_up and moe_bank_down across packed GGML Q8_0, BF16, and NVFP4 (both fused stacked
// gate|up and unfused separate projections): splitting routed experts across two banks reproduces the unbanked R==1
// output bit-for-bit (Gate 4).
void single_row_bank_and_gather() {
  constexpr int E = 8, Half = 4, K = 128, I = 64, top_k = 4;
  flyx_bmodel m;
  std::vector<float> x_h(K), act_h(size_t(top_k) * I), w_h{0.4f, 0.25f, 0.2f, 0.15f};
  for (int i = 0; i < K; ++i) x_h[size_t(i)] = float(((i * 19 + 7) % 23) - 11) * 0.125f;
  for (size_t i = 0; i < act_h.size(); ++i) act_h[i] = float(((i * 13 + 3) % 19) - 9) * 0.125f;
  const std::vector<int> ids_h{1, 5, 2, 7};

  auto* x_d = m.alloc<float>(K);
  auto* act_in_d = m.alloc<float>(size_t(top_k) * I);
  auto* w_d = m.alloc<float>(top_k);
  auto* ids_d = m.alloc<int>(top_k);
  auto* ref_gu = m.alloc<float>(size_t(top_k) * 2 * I);
  auto* bank_gu = m.alloc<float>(size_t(top_k) * 2 * I);
  auto* ref_down = m.alloc<float>(K);
  auto* bank_down = m.alloc<float>(K);
  CK(cudaMemcpy(x_d, x_h.data(), x_h.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(act_in_d, act_h.data(), act_h.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(w_d, w_h.data(), w_h.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(ids_d, ids_h.data(), ids_h.size() * sizeof(int), cudaMemcpyHostToDevice));

  MoeScratch sc{};
  sc.chunk_rows = 1;
  sc.max_experts = E;
  sc.max_top_k = top_k;
  sc.pairs = m.alloc<int>(top_k);
  sc.tasks = m.alloc<MoeTask>(top_k);
  sc.n_tasks = m.alloc<int>(1);
  sc.down_buf = m.alloc<float>(size_t(top_k) * std::max(2 * I, K));
  sc.stage_elems = size_t(top_k) * std::max(K, I);
  auto* staged = m.alloc<uint8_t>(sc.stage_elems * sizeof(bf16));
  sc.q8_a = reinterpret_cast<int8_t*>(staged);
  sc.bf16_a = reinterpret_cast<bf16*>(staged);
  sc.q8_d = m.alloc<float>(sc.stage_elems / 32);
  sc.q8_s = m.alloc<float>(sc.stage_elems / 16);

  const BankRange lo{0, Half}, hi{Half, Half};
  auto check_equal = [](const float* a, const float* b, size_t n, const char* msg) {
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> ah(n), bh(n);
    CK(cudaMemcpy(ah.data(), a, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bh.data(), b, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    require(ah == bh, msg);
  };

  auto check_mat = [&](const ExpertMat& full, const ExpertMat& lo_m, const ExpertMat& hi_m,
                       const ExpertMat& down_full, const ExpertMat& down_lo, const ExpertMat& down_hi, bool fuse_act,
                       const Launch& L, const char* label) {
    const int ld = fuse_act ? I : full.N;
    CK(cudaMemset(ref_gu, 0xcd, size_t(top_k) * ld * sizeof(float)));
    CK(cudaMemset(bank_gu, 0xcd, size_t(top_k) * ld * sizeof(float)));
    moe_gate_up(x_d, K, full, ids_d, 1, top_k, I, K, MoeAct{}, fuse_act, ref_gu, ld, &sc, L);
    moe_bank_gate_up(x_d, K, lo_m, ids_d, 1, top_k, I, K, MoeAct{}, fuse_act, bank_gu, ld, &sc, L, false, nullptr, lo);
    moe_bank_gate_up(x_d, K, hi_m, ids_d, 1, top_k, I, K, MoeAct{}, fuse_act, bank_gu, ld, &sc, L, false, nullptr, hi);
    check_equal(ref_gu, bank_gu, size_t(top_k) * ld, label);

    CK(cudaMemset(ref_down, 0, K * sizeof(float)));
    CK(cudaMemset(bank_down, 0, K * sizeof(float)));
    moe_down(act_in_d, I, down_full, ids_d, w_d, 1, top_k, K, I, ref_down, K, false, &sc, L);
    CK(cudaMemset(sc.down_buf, 0xcd, size_t(top_k) * K * sizeof(float)));
    moe_bank_down(act_in_d, I, down_lo, ids_d, w_d, 1, top_k, K, I, bank_down, K, false, &sc, L, nullptr, 0,
                  {lo, true});
    moe_bank_down(act_in_d, I, down_hi, ids_d, w_d, 1, top_k, K, I, bank_down, K, false, &sc, L, nullptr, 0,
                  {hi, true});
    moe_sum_slots(sc.down_buf, w_d, 1, top_k, K, bank_down, false, L.st);
    check_equal(ref_down, bank_down, K, label);
  };

  KernelOptions kopt{};
  Launch L{nullptr, nullptr, &kopt, nullptr, nullptr};
  L.round_rows = true;

  // 1) Packed GGML Q8_0 (DIRECT_R1 bank filtering).
  {
    auto make_q8 = [&](int N, int Kdim) {
      const size_t blocks = size_t(E) * N * (Kdim / 32);
      std::vector<uint8_t> data(blocks * 32);
      std::vector<uint16_t> scales(blocks);
      for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(int((i * 29 + 5) % 15) - 7);
      for (size_t i = 0; i < scales.size(); ++i) scales[i] = 0x3800;  // fp16 0.5
      ExpertMat w{};
      w.n_experts = E;
      w.N = N;
      w.blk.dtype = FLYX_DT_GGML_Q8_0;
      w.blk.rows = E * N;
      w.blk.q8 = true;
      auto* d_data = m.alloc<uint8_t>(data.size());
      auto* d_scales = m.alloc<uint16_t>(scales.size());
      CK(cudaMemcpy(d_data, data.data(), data.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_scales, scales.data(), scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
      w.blk.data = d_data;
      w.blk.scales = d_scales;
      ExpertMat lo_m = w, hi_m = w;
      lo_m.n_experts = hi_m.n_experts = Half;
      lo_m.blk.rows = hi_m.blk.rows = Half * N;
      hi_m.blk.data += (data.size() / E) * Half;
      hi_m.blk.scales += (scales.size() / E) * Half;
      return std::tuple<ExpertMat, ExpertMat, ExpertMat>{w, lo_m, hi_m};
    };
    auto [d_full, d_lo, d_hi] = make_q8(K, I);
    auto [g_sep, g_sep_lo, g_sep_hi] = make_q8(I, K);
    check_mat(g_sep, g_sep_lo, g_sep_hi, d_full, d_lo, d_hi, false, L, "R==1 banked Q8_0 separate matches unbanked");
    auto [g_stk, g_stk_lo, g_stk_hi] = make_q8(2 * I, K);
    check_mat(g_stk, g_stk_lo, g_stk_hi, d_full, d_lo, d_hi, true, L, "R==1 banked Q8_0 stacked matches unbanked");
  }

  // 2) BF16 (grouped bank path at R==1).
  {
    auto make_bf16 = [&](int N, int Kdim) {
      const size_t n = size_t(E) * N * Kdim;
      std::vector<uint16_t> data(n);
      for (size_t i = 0; i < n; ++i) {
        const float v = float(((i * 17 + 11) % 13) - 6) * 0.0625f;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        data[i] = uint16_t(bits >> 16);
      }
      ExpertMat w{};
      w.n_experts = E;
      w.N = N;
      auto* d_w = m.alloc<bf16>(n);
      CK(cudaMemcpy(d_w, data.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
      w.w = d_w;
      ExpertMat lo_m = w, hi_m = w;
      lo_m.n_experts = hi_m.n_experts = Half;
      hi_m.w += (n / E) * Half;
      return std::tuple<ExpertMat, ExpertMat, ExpertMat>{w, lo_m, hi_m};
    };
    auto [d_full, d_lo, d_hi] = make_bf16(K, I);
    auto [g_sep, g_sep_lo, g_sep_hi] = make_bf16(I, K);
    check_mat(g_sep, g_sep_lo, g_sep_hi, d_full, d_lo, d_hi, false, L, "R==1 banked BF16 separate matches unbanked");
    auto [g_stk, g_stk_lo, g_stk_hi] = make_bf16(2 * I, K);
    check_mat(g_stk, g_stk_lo, g_stk_hi, d_full, d_lo, d_hi, true, L, "R==1 banked BF16 stacked matches unbanked");
  }

  // 3) NVFP4 (grouped MMA and vec paths at R==1).
  {
    auto make_nvfp4 = [&](int N, int Kdim) {
      const size_t qn = size_t(E) * N * (Kdim / 2);
      const size_t sn = size_t(E) * N * (Kdim / 16);
      std::vector<uint8_t> q(qn), s(sn, 0x38);  // fp8 e4m3 0.5
      for (size_t i = 0; i < qn; ++i) q[i] = uint8_t(((i * 31 + 3) & 0x77));
      std::vector<float> rs(E, 1.0f);
      ExpertMat w{};
      w.n_experts = E;
      w.N = N;
      auto* d_q = m.alloc<uint8_t>(qn);
      auto* d_s = m.alloc<uint8_t>(sn);
      auto* d_rs = m.alloc<float>(E);
      CK(cudaMemcpy(d_q, q.data(), qn, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_s, s.data(), sn, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_rs, rs.data(), size_t(E) * sizeof(float), cudaMemcpyHostToDevice));
      w.q = d_q;
      w.s = d_s;
      w.rs = d_rs;
      ExpertMat lo_m = w, hi_m = w;
      lo_m.n_experts = hi_m.n_experts = Half;
      hi_m.q += (qn / E) * Half;
      hi_m.s += (sn / E) * Half;
      hi_m.rs += Half;
      return std::tuple<ExpertMat, ExpertMat, ExpertMat>{w, lo_m, hi_m};
    };
    auto [d_full, d_lo, d_hi] = make_nvfp4(K, I);
    auto [g_sep, g_sep_lo, g_sep_hi] = make_nvfp4(I, K);
    auto [g_stk, g_stk_lo, g_stk_hi] = make_nvfp4(2 * I, K);
    for (bool vec : {false, true}) {
      kopt.moe_vec = vec;
      check_mat(g_sep, g_sep_lo, g_sep_hi, d_full, d_lo, d_hi, false, L,
                vec ? "R==1 banked NVFP4 vec separate matches unbanked"
                    : "R==1 banked NVFP4 mma separate matches unbanked");
      check_mat(g_stk, g_stk_lo, g_stk_hi, d_full, d_lo, d_hi, true, L,
                vec ? "R==1 banked NVFP4 vec stacked matches unbanked"
                    : "R==1 banked NVFP4 mma stacked matches unbanked");
    }
  }
}

// Expert biases on a mapped layer (gpt-oss's, ABI 86): the GEMMs read them by the slot a route maps to, so where a
// placement moves experts between slots their rows move with them (ExpertAddressSpace::rows).  generic_expert_prior's
// layer with a down bias an expert, its prior placing the upper half on device pages at load, and the same with gate
// and up stored apart and stacked at load (gpt-oss's experts: mapped as one gate|up, the gate naming its planes),
// gate, up and down biases an expert: every expert's rows at the slot route_slots maps it to, and the layer never
// gathering (a gathered copy's id is no slot).
void mapped_expert_biases(bool stacked) {
  if (!vmm_supported() || !expert_pages_supported() || vmm_granularity() > (4u << 20)) {
    std::printf("  skip mapped_expert_biases: the driver maps no expert pages at <= 4 MiB granularity\n");
    return;
  }
  constexpr int H = 256, I = 512, E = 32, V = 64;
  const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
  const std::vector<float> norm_w(H, 1.f);
  const std::vector<uint16_t> router_w(size_t(E) * H, 0);
  const std::vector<uint16_t> gu_w(size_t(E) * 2 * I * H, 0);
  const std::vector<uint16_t> down_w(size_t(E) * H * I, 0);
  const std::vector<uint16_t> head_w(size_t(V) * H, 0);
  // expert e's bias at n: e * 10000 + n, and the up's 5000 past the gate's
  std::vector<float> gate_b(size_t(E) * I), up_b(size_t(E) * I), down_b(size_t(E) * H);
  for (size_t i = 0; i < gate_b.size(); ++i) gate_b[i] = float(i / I * 10000 + i % I), up_b[i] = gate_b[i] + 5000;
  for (size_t i = 0; i < down_b.size(); ++i) down_b[i] = float(i / H * 10000 + i % H);
  std::array<uint16_t, E> prior{};
  for (int e = 0; e < E; ++e) prior[size_t(e)] = e < E / 2 ? 1 : 1000;

  flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
  flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
  flyx_tensor_view tv_gu{"gate_up", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_w.data(), gu_w.size() * 2};
  flyx_tensor_view tv_gate{"gate", FLYX_DT_BF16, 3, {E, I, H}, gu_w.data(), gu_w.size()};
  flyx_tensor_view tv_up{"up", FLYX_DT_BF16, 3, {E, I, H}, gu_w.data() + gu_w.size() / 2, gu_w.size()};
  flyx_tensor_view tv_down{"down", FLYX_DT_BF16, 3, {E, H, I}, down_w.data(), down_w.size() * 2};
  flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
  flyx_tensor_view tv_down_b{"down_b", FLYX_DT_F32, 2, {E, H}, down_b.data(), down_b.size() * 4};
  flyx_tensor_view tv_gate_b{"gate_b", FLYX_DT_F32, 2, {E, I}, gate_b.data(), gate_b.size() * 4};
  flyx_tensor_view tv_up_b{"up_b", FLYX_DT_F32, 2, {E, I}, up_b.data(), up_b.size() * 4};
  flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {stacked ? &tv_gate : &tv_gu},
                           {&tv_down},  {&tv_head}, {&tv_down_b}, {&tv_up},
                           {&tv_gate_b}, {&tv_up_b}};

  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  auto& mb = blocks[1].moe;
  mb.hidden = H;
  mb.inter = I;
  mb.n_experts = E;
  mb.top_k = 4;
  mb.gating = 1;
  mb.norm_weights = 1;
  mb.route_scale = 1.f;
  mb.norm_eps = 1e-20f;
  mb.norm = {1, 0, 0.0, 1e-6};
  mb.router = 2;
  mb.router_bias = -1;
  mb.down = 4;
  mb.post_conv = mb.res_query = mb.sconv = -1;
  mb.loop_ctrl_down = mb.loop_ctrl_gain = mb.loop_ctrl_forget = -1;
  mb.router_logit_b = -1;
  mb.down_b = 6;
  if (stacked) {  // gpt-oss's: gate and up apart, its clamped SwiGLU
    mb.gate_up = -1;
    mb.gate = 3, mb.up = 7, mb.gate_b = 8, mb.up_b = 9;
    mb.act = FLYX_MOE_SWIGLU_OAI, mb.act_alpha = 1.702f, mb.act_limit = 7.f;
  } else {
    mb.gate_up = 3;
    mb.gate = mb.up = mb.gate_b = mb.up_b = -1;
  }
  mb.expert_prior = prior.data();
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};

  flyx_model_desc d{};
  d.hidden = H;
  d.vocab = V;
  d.weights = weights;
  d.n_weights = stacked ? 10 : 7;
  d.blocks = blocks;
  d.n_blocks = 3;

  const flyx_backend_api* api = flyx_backend_get_api();
  const std::string what = stacked ? "gate and up stacked at load, gate, up and down biases" : "down biases";
  const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-loader-test-mapped-biases";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  const std::string opt_str = "head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string();
  flyx_open_options opts{};
  opts.options = opt_str.c_str();
  opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);
  flyx_bmodel* m = nullptr;
  require(api->open(&d, &opts, &m) == 0 && m != nullptr, ("open a mapped layer with " + what).c_str());
  const auto& f = std::get<MoeBlock>(m->blocks[1]);
  require(f.mapped != nullptr && f.route_slots != nullptr && f.down_b != nullptr && (!stacked || f.act.bias) &&
              f.mapped->biased && !f.mapped->gather_for(1) && !f.mapped->gather_for(2) && f.mapped->separate == false,
          ("a mapped layer with " + what + ": mapped, biased, never gathering").c_str());
  std::vector<int> slots(E);
  std::vector<float> down_rows(down_b.size()), gu_rows(stacked ? size_t(E) * 2 * I : 0);
  CK(cudaMemcpy(slots.data(), f.route_slots, E * sizeof(int), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(down_rows.data(), f.down_b, down_rows.size() * sizeof(float), cudaMemcpyDeviceToHost));
  if (stacked) CK(cudaMemcpy(gu_rows.data(), f.act.bias, gu_rows.size() * sizeof(float), cudaMemcpyDeviceToHost));
  api->close(m);
  std::filesystem::remove_all(tmp_dir, ec);
  bool moved = false, follow = true;
  for (int e = 0; e < E; ++e) {
    const size_t s = size_t(slots[size_t(e)]);
    moved = moved || s != size_t(e);
    auto row = [&](const std::vector<float>& from, size_t n, const float* at) {
      return std::equal(from.begin() + size_t(e) * n, from.begin() + size_t(e + 1) * n, at);
    };
    follow = follow && row(down_b, H, down_rows.data() + s * H);
    if (stacked)
      follow = follow && row(gate_b, I, gu_rows.data() + s * 2 * I) && row(up_b, I, gu_rows.data() + s * 2 * I + I);
  }
  require(moved, ("the prior moved experts between slots at load (" + what + ")").c_str());
  require(follow, ("each expert's biases at the slot its routes map to (" + what + ")").c_str());
}

// An MoE block's expert biases, gpt-oss's (the gate's and up's, their matrices stacked at load, and the down's) and a
// fused gate|up's down biases alone, every expert on the GPU: against the same block without them (nor their tensors),
// the estimate's weights and the open's grow by the biases in float32 ([E, 2 I] for gate|up, [E, H] for down).  With
// VMM's fallback, so that no arena piece holds the difference.
void biased_expert_estimates() {
  struct VmmFallbackGuard {
    VmmFallbackGuard() { vmm_fallback_for_test(true); }
    ~VmmFallbackGuard() { vmm_fallback_for_test(false); }
  } guard;
  constexpr int H = 256, I = 512, E = 8, V = 64;
  const std::vector<uint16_t> embed_w(size_t(V) * H, 0), router_w(size_t(E) * H, 0), head_w(size_t(V) * H, 0);
  const std::vector<uint16_t> gu_w(size_t(E) * 2 * I * H, 0), down_w(size_t(E) * H * I, 0);
  const std::vector<float> norm_w(H, 1.f), gate_b(size_t(E) * I, 0.5f), up_b(size_t(E) * I, 0.25f),
      down_b(size_t(E) * H, 0.125f);
  flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
  flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
  flyx_tensor_view tv_gu{"gate_up", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_w.data(), gu_w.size() * 2};
  flyx_tensor_view tv_gate{"gate", FLYX_DT_BF16, 3, {E, I, H}, gu_w.data(), gu_w.size()};
  flyx_tensor_view tv_up{"up", FLYX_DT_BF16, 3, {E, I, H}, gu_w.data() + gu_w.size() / 2, gu_w.size()};
  flyx_tensor_view tv_down{"down", FLYX_DT_BF16, 3, {E, H, I}, down_w.data(), down_w.size() * 2};
  flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
  flyx_tensor_view tv_down_b{"down_b", FLYX_DT_F32, 2, {E, H}, down_b.data(), down_b.size() * 4};
  flyx_tensor_view tv_gate_b{"gate_b", FLYX_DT_F32, 2, {E, I}, gate_b.data(), gate_b.size() * 4};
  flyx_tensor_view tv_up_b{"up_b", FLYX_DT_F32, 2, {E, I}, up_b.data(), up_b.size() * 4};
  const flyx_backend_api* api = flyx_backend_get_api();
  for (const bool stacked : {true, false}) {
    // The block, its biases or not: the biases' tensors past the others, so that the desc without them lists none
    std::vector<flyx_weight> weights;
    flyx_block blocks[3]{};
    flyx_model_desc d{};
    auto describe = [&](bool biased) {
      weights = {{&tv_embed}, {&tv_norm}, {&tv_router}, {stacked ? &tv_gate : &tv_gu}, {&tv_down}, {&tv_head}};
      blocks[0] = {};
      blocks[0].kind = FLYX_BLOCK_EMBED;
      blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
      blocks[1] = {};
      blocks[1].kind = FLYX_BLOCK_MOE;
      auto& mb = blocks[1].moe;
      mb.hidden = H;
      mb.inter = I;
      mb.n_experts = E;
      mb.top_k = 2;
      mb.gating = 1;
      mb.norm_weights = 1;
      mb.route_scale = 1.f;
      mb.norm_eps = 1e-20f;
      mb.norm = {1, 0, 0.0, 1e-6};
      mb.router = 2;
      mb.router_bias = -1;
      mb.down = 4;
      mb.post_conv = mb.res_query = mb.sconv = -1;
      mb.loop_ctrl_down = mb.loop_ctrl_gain = mb.loop_ctrl_forget = -1;
      mb.router_logit_b = -1;
      mb.gate_up = 3;
      mb.gate = mb.up = mb.gate_b = mb.up_b = mb.down_b = -1;
      if (stacked) {  // gpt-oss's: gate and up apart, its clamped SwiGLU
        mb.gate_up = -1;
        mb.gate = 3;
        mb.up = int(weights.size());
        weights.push_back({&tv_up});
        mb.act = FLYX_MOE_SWIGLU_OAI, mb.act_alpha = 1.702f, mb.act_limit = 7.f;
      }
      if (biased) {
        mb.down_b = int(weights.size());
        weights.push_back({&tv_down_b});
        if (stacked) {
          mb.gate_b = int(weights.size());
          weights.push_back({&tv_gate_b});
          mb.up_b = int(weights.size());
          weights.push_back({&tv_up_b});
        }
      }
      blocks[2] = {};
      blocks[2].kind = FLYX_BLOCK_HEAD;
      blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};
      d = {};
      d.hidden = H;
      d.vocab = V;
      d.weights = weights.data();
      d.n_weights = int(weights.size());
      d.blocks = blocks;
      d.n_blocks = 3;
    };
    const std::string what = stacked ? "gate, up and down biases" : "down biases";
    flyx_open_options opts{};
    opts.options = "head_cert=0,blocks=bf16";
    flyx_load_estimate est{}, plain{};
    describe(false);
    require(estimate_load(&d, &opts, 0, 0, &plain) == 0, ("estimate the MoE block without " + what).c_str());
    describe(true);
    require(estimate_load(&d, &opts, 0, 0, &est) == 0, ("estimate an MoE block with " + what).c_str());
    const uint64_t biases = uint64_t(E) * ((stacked ? 2 * I : 0) + H) * sizeof(float);
    require(est.weights_bytes == plain.weights_bytes + biases,
            ("the estimate counts " + what + " in float32: " + std::to_string(est.weights_bytes) + " bytes against " +
             std::to_string(plain.weights_bytes) + " without them, " + std::to_string(biases) + " more expected")
                .c_str());
    uint64_t opened[2] = {};
    for (const bool biased : {false, true}) {
      describe(biased);
      flyx_bmodel* m = nullptr;
      require(api->open(&d, &opts, &m) == 0 && m != nullptr, ("open an MoE block with " + what).c_str());
      flyx_memory_info held{};
      require(api->memory(m, &held) == 0, "the open's memory");
      api->close(m);
      opened[biased] = held.weights;
    }
    require(opened[1] == opened[0] + biases,
            ("the open takes " + what + " in float32: " + std::to_string(opened[1]) + " bytes against " +
             std::to_string(opened[0]) + " without them, " + std::to_string(biases) + " more expected")
                .c_str());
  }
}

// A page move the driver refuses part way (WDDM does, now and then): each remap of exchange_expert_backing,
// relocate_expert_page and replace_expert_view_page refused in turn throws PageMoveRefused with the handles as before
// the call; remap_expert_page then maps each page as those handles say, its bytes where they were; the same move again,
// unrefused, goes through.
void page_move_faults() {
  const size_t gran = vmm_granularity();
  DevicePieces first, second;  // page 0 device memory, page 1 host memory
  auto* a = static_cast<uint8_t*>(expert_pages(2 * gran, gran, &first));
  auto* b = static_cast<uint8_t*>(expert_pages(2 * gran, gran, &second));
  if (!a || !b) {
    std::printf("  skip page move faults: the driver maps no expert pages\n");
    return;
  }
  std::vector<uint8_t> bytes(gran);
  auto fill = [&](uint8_t* p, int v) {
    CK(cudaMemset(p, v, gran));
    CK(cudaDeviceSynchronize());
  };
  auto reads = [&](const uint8_t* p, int v) {
    CK(cudaMemcpy(bytes.data(), p, gran, cudaMemcpyDeviceToHost));
    return std::all_of(bytes.begin(), bytes.end(), [&](uint8_t x) { return x == v; });
  };
  auto refused = [](auto&& move) {
    try {
      move();
    } catch (const PageMoveRefused&) {
      vmm_fault_for_test(0, 0, 0);
      return true;
    }
    vmm_fault_for_test(0, 0, 0);
    return false;
  };
  constexpr int kRefusal = CUDA_ERROR_OUT_OF_MEMORY;
  fill(a, 0x45);
  fill(b, 0x11);
  fill(b + gran, 0x98);
  for (int call = 1; call <= 6; ++call) {  // two unmaps, two maps, two grants
    const auto device = first.handles[0], host = second.handles[1];
    vmm_fault_for_test(call, 1, kRefusal);
    require(refused([&] { exchange_expert_backing(first, 0, second, 1); }) && first.handles[0] == device &&
                second.handles[1] == host,
            "a refused exchange keeps both handles");
    require(remap_expert_page(first, 0, device) && remap_expert_page(second, 1, host) && reads(a, 0x45) &&
                reads(b + gran, 0x98),
            "the pages of a refused exchange mapped back read their bytes");
  }
  exchange_expert_backing(first, 0, second, 1);
  require(reads(a, 0x98) && reads(b + gran, 0x45), "the exchange, unrefused, swaps the backings");
  fill(a + gran, 0x33);
  for (int call = 1; call <= 5; ++call) {  // the staging address's map and grant, the page's unmap, map and grant
    const auto host = first.handles[1];
    vmm_fault_for_test(call, 1, kRefusal);
    require(refused([&] { relocate_expert_page(first, 1, true); }) && first.handles[1] == host,
            "a refused relocation keeps the page's handle");
    require(remap_expert_page(first, 1, host) && reads(a + gran, 0x33), "a refused relocation's page mapped back");
  }
  // A copy the device refuses for memory (WDDM, while the machine's memory is short): OutOfDeviceMemory to the device,
  // OutOfHostMemory to host memory, the page's handle and bytes as they were with no remap, and no error left for a
  // later call; any other error a plain failure (fail_exception's to tell).  Before, every one was a plain failure,
  // which failed the mapped placement for good.
  for (const bool to_device : {true, false}) {
    const size_t pg = to_device ? 1 : 0;  // page 1 to the device, page 0 (the exchange's: 0x98) to host memory
    const auto handle = first.handles[pg];
    expert_copy_fault_for_test(1, 1, int(cudaErrorMemoryAllocation));
    bool memory = false;
    try {
      relocate_expert_page(first, pg, to_device);
    } catch (const OutOfDeviceMemory&) {
      memory = to_device;
    } catch (const OutOfHostMemory&) {
      memory = !to_device;
    }
    expert_copy_fault_for_test(0, 0, 0);
    require(memory && first.handles[pg] == handle && cudaGetLastError() == cudaSuccess &&
                reads(a + pg * gran, pg ? 0x33 : 0x98),
            "a copy refused for memory: the memory's refusal, the page's handle and bytes as they were");
  }
  {
    const auto handle = first.handles[1];
    expert_copy_fault_for_test(1, 1, int(cudaErrorLaunchOutOfResources));
    bool plain = false;
    try {
      relocate_expert_page(first, 1, true);
    } catch (const CudaError&) {
    } catch (const PageMoveRefused&) {
    } catch (const std::runtime_error&) {
      plain = true;
    }
    expert_copy_fault_for_test(0, 0, 0);
    require(plain && first.handles[1] == handle && reads(a + gran, 0x33), "a copy refused otherwise: a plain failure");
  }
  const auto host = first.handles[1];
  relocate_expert_page(first, 1, true);
  require(first.handles[1] != host && reads(a + gran, 0x33), "the relocation, unrefused, keeps the page's bytes");
#ifdef _WIN32
  DevicePieces batch;
  auto* base = static_cast<uint8_t*>(expert_pages(3 * gran, 3 * gran, &batch));
  require(base, "allocate three device pages for batched relocation");
  for (size_t i = 0; i < 3; ++i) fill(base + i * gran, int(0x40 + i));
  const std::array<size_t, 3> order{2, 0, 1};
  std::vector<size_t> committed;
  size_t changing = SIZE_MAX;
  LentPages lent;
  lent.set(true);
  ExpertRelocationStaging staging;
  relocate_expert_pages(batch, order, false, &lent, staging, changing, [](size_t) {});
  require(lent.kept() == order.size(), "the batched lend keeps all three device handles");
  const auto original = batch.handles;
  auto move = [&](std::span<const size_t> pages) {
    relocate_expert_pages(batch, pages, true, &lent, staging, changing,
                          [&](size_t index) { committed.push_back(pages[index]); });
  };
  vmm_fault_for_test(3, 1, kRefusal);  // fail the second staging map, before any original VA is touched
  require(refused([&] { move(order); }) && changing == SIZE_MAX && committed == std::vector<size_t>{2} &&
              batch.handles[0] == original[0] && batch.handles[1] == original[1] && batch.handles[2] != original[2],
          "a staging refusal still commits the copied prefix and leaves the other pages alone");
  const auto rest = std::span<const size_t>(order).subspan(1);
  vmm_fault_for_test(11, 1, kRefusal);  // four staging calls, two cleanup unmaps, three first-page calls, then unmap/map
  require(refused([&] { move(rest); }) && changing == 1 && committed == std::vector<size_t>{2, 0} &&
              batch.handles[0] != original[0] && batch.handles[1] == original[1],
          "a commit refusal reports the page to repair and retains earlier commits");
  require(remap_expert_page(batch, changing, original[changing]), "restore the refused page's original backing");
  move(rest.subspan(1));
  require(changing == SIZE_MAX && lent.kept() == 0 && committed == std::vector<size_t>{2, 0, 1},
          "the refused page can be retried and all loan handles are used");
  for (size_t i = 0; i < 3; ++i)
    require(batch.handles[i] != original[i] && reads(base + i * gran, int(0x40 + i)), "batched relocation keeps bytes");
  {  // A batch's copy refused for memory: OutOfHostMemory (to host memory), no page committed, the staging cleared.
    const auto before = batch.handles;
    std::vector<size_t> done;
    expert_copy_fault_for_test(1, 1, int(cudaErrorMemoryAllocation));
    bool memory = false;
    try {
      relocate_expert_pages(batch, order, false, nullptr, staging, changing, [&](size_t i) { done.push_back(i); });
    } catch (const OutOfHostMemory&) {
      memory = true;
    }
    expert_copy_fault_for_test(0, 0, 0);
    require(memory && done.empty() && changing == SIZE_MAX && staging.address == 0 && batch.handles == before &&
                cudaGetLastError() == cudaSuccess,
            "a batch's copy refused for memory: the memory's refusal, no page committed, the staging cleared");
    for (size_t i = 0; i < 3; ++i) require(reads(base + i * gran, int(0x40 + i)), "a refused batch's pages read");
  }
#endif
  DevicePieces view;
  auto* v = static_cast<uint8_t*>(expert_page_view({first.handles[0], first.handles[1]}, &view));
  require(v != nullptr, "a view of the pages");
  for (int call = 1; call <= 3; ++call) {  // the view page's unmap, map and grant
    vmm_fault_for_test(call, 1, kRefusal);
    require(refused([&] { replace_expert_view_page(view, 0, second.handles[0]); }), "a refused view page");
    require(remap_expert_page(view, 0, first.handles[0]) && reads(v, 0x98), "a refused view page mapped back");
  }
  replace_expert_view_page(view, 0, second.handles[0]);
  require(reads(v, 0x11) && reads(v + gran, 0x33), "the view page, unrefused, reads its new backing");
}

// WDDM refuses a page remap now and then (vmm_fault_for_test injects it here): a refused page move at a request
// boundary leaves the pages where they were, mapped again from the backend's tables, and the request goes on with them;
// later request boundaries move pages again (the next one, then after 1, 3 ... more).  Every request's tokens match a
// load where every move went through.  expert_move_pairs_for_test(1) forces at least one page pair per boundary so the
// refusal and later recovery run even on a tiny model whose short replies would otherwise repay no move.
void refused_page_moves() {
  if (!vmm_supported() || !expert_pages_supported()) {
    std::printf("  skip refused page moves: the driver maps no expert pages\n");
    return;
  }
  constexpr int H = 256, I = 512, E = 8, V = 64;
  auto make_bf16 = [](size_t n, uint32_t seed) {
    std::vector<uint16_t> v(n);
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
      s = s * 1664525u + 1013904223u;
      const float x = (float(int32_t(s >> 8) & 0xFFFF) / 32768.f - 1.f) * 0.25f;
      uint32_t bits = 0;
      std::memcpy(&bits, &x, sizeof(bits));
      v[i] = uint16_t(bits >> 16);
    }
    return v;
  };
  const auto embed_w = make_bf16(size_t(V) * H, 101u);
  const std::vector<float> norm_w(H, 1.f);
  const auto router_w = make_bf16(size_t(E) * H, 202u);
  const auto gu_w = make_bf16(size_t(E) * 2 * I * H, 303u);   // 4 MiB (2 VMM granules)
  const auto down_w = make_bf16(size_t(E) * H * I, 404u);     // 2 MiB (1 VMM granule)
  const auto head_w = make_bf16(size_t(V) * H, 505u);
  flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
  flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
  flyx_tensor_view tv_gu{"gate_up", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_w.data(), gu_w.size() * 2};
  flyx_tensor_view tv_down{"down", FLYX_DT_BF16, 3, {E, H, I}, down_w.data(), down_w.size() * 2};
  flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
  flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gu}, {&tv_down}, {&tv_head}};

  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  auto& mb = blocks[1].moe;
  mb.hidden = H;
  mb.inter = I;
  mb.n_experts = E;
  mb.top_k = 2;
  mb.gating = 1;
  mb.norm_weights = 1;
  mb.route_scale = 1.f;
  mb.norm_eps = 1e-20f;
  mb.norm = {1, 0, 0.0, 1e-6};
  mb.router = 2;
  mb.router_bias = -1;
  mb.gate_up = 3;
  mb.down = 4;
  mb.post_conv = mb.res_query = mb.sconv = -1;
  mb.loop_ctrl_down = mb.loop_ctrl_gain = mb.loop_ctrl_forget = -1;
  mb.gate = mb.up = mb.gate_b = mb.up_b = mb.down_b = mb.router_logit_b = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};

  flyx_model_desc d{};
  d.hidden = H;
  d.vocab = V;
  d.weights = weights;
  d.n_weights = 6;
  d.blocks = blocks;
  d.n_blocks = 3;

  const flyx_node pf_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 1, 0}};
  const flyx_program pf_prog{FLYX_PHASE_PREFILL, 0, 32, 3, pf_nodes, 0, nullptr, 0};
  const flyx_node rd_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
  const flyx_program rd_prog{FLYX_PHASE_ROUND, 0, 1, 5, rd_nodes, 0, nullptr, 0};

  std::vector<int32_t> p0(16), p1(16);
  for (int i = 0; i < 16; ++i) {
    p0[i] = (i * 5 + 3) % V;
    p1[i] = (i * 11 + 7) % V;
  }

  const flyx_backend_api* api = flyx_backend_get_api();
  auto run_all = [&](bool inject, int* fault_calls) {
    struct Guard {
      ~Guard() {
        expert_move_pairs_for_test(0);
        vmm_fault_for_test(0, 0, 0);
      }
    } guard;
    flyx_open_options opts{};
    opts.options = "head_cert=0,blocks=bf16,expert_profile=0";
    opts.gpu_experts_plus_one = flyx_encode_cap(4);
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, "open tiny MoE model for refused_page_moves");
    flyx_plan *pf = nullptr, *rd = nullptr;
    flyx_seq* seq = nullptr;
    auto cleanup = [&]() {
      if (seq) api->seq_free(seq);
      if (rd) api->plan_free(rd);
      if (pf) api->plan_free(pf);
      if (m) api->close(m);
    };
    try {
      require(api->lower(m, &pf_prog, &pf) == 0 && api->lower(m, &rd_prog, &rd) == 0, "lower prefill and round plans");
      require(api->seq_new(m, 64, &seq) == 0 && seq != nullptr, "allocate sequence for refused_page_moves");
      if (inject) {
        expert_move_pairs_for_test(1);
        vmm_fault_for_test(1, 2, CUDA_ERROR_OUT_OF_MEMORY);
      }
      std::vector<int32_t> out;
      for (int k = 0; k < 6; ++k) {
        const auto& prompt = k % 2 ? p1 : p0;
        require(api->request_boundary(seq, 1) == 0, "request_boundary begin");
        require(api->rewind(seq, 0, 0) >= 0, "rewind sequence between requests");
        flyx_gen_params gen{};
        gen.top_p = 1.f;
        gen.limit = 64;
        require(api->prefill(pf, seq, prompt.data(), int32_t(prompt.size()), &gen) == 0, "prefill request");
        flyx_round_result r{};
        require(api->read(seq, &r) == 0 && r.n_tokens == 1, "read prefill token");
        out.push_back(r.tokens[0]);
        for (int step = 0; step < 6; ++step) {
          require(api->launch(rd, seq, &gen) == 0, "launch decode round");
          require(api->read(seq, &r) == 0 && r.n_tokens == 1, "read decode token");
          out.push_back(r.tokens[0]);
        }
        require(api->request_boundary(seq, 0) == 0, "request_boundary end");
      }
      if (fault_calls) *fault_calls = vmm_fault_calls_for_test();
      cleanup();
      return out;
    } catch (...) {
      cleanup();
      throw;
    }
  };

  const auto want = run_all(false, nullptr);
  int calls = 0;
  const auto got = run_all(true, &calls);
  require(got == want, "six requests with refused page moves match reference tokens bit for bit");
  require(calls >= 8, "first two page-move calls refused and a later request boundary exchanged pages");
}

// The host-page probe (expert_pages_supported) refused by the driver: a model whose experts all stay on the device
// never probes, and one with cold experts plans the CPU path with the refusal as its reason; neither load fails.
// Before, the probe's exception failed every CUDA load ("out of host memory: 2 MiB of experts"), dense ones too, and
// the probe ran again at each.  A refusal for want of host memory is not kept for the process: it stands five seconds,
// later calls answering it without the driver, and then a call probes again, the first with the host's room back mapping
// expert pages.  The probe's answer is the process's: a run of its own (cuda_loader_test
// probe-refused).
int probe_refused_main() {
  CK(cudaSetDevice(0));
  constexpr int e = 2, k = 256;
  std::vector<uint8_t> data(e * 2 * k * 272);
  flyx_tensor_view gu{"gate_up", FLYX_DT_GGML_Q8_0, 3, {e, 2 * k, k}, data.data(), data.size()};
  flyx_tensor_view down{"down", FLYX_DT_GGML_Q8_0, 3, {e, k, k}, data.data(), data.size() / 2};
  flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {e, k}, data.data(), e * k * 2};
  flyx_weight weights[] = {{&gu}, {&down}, {&router}};
  weights[0].activations = weights[1].activations = FLYX_ACT_Q8;
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  b.moe.hidden = b.moe.inter = k;
  b.moe.n_experts = e;
  b.moe.top_k = 2;
  b.moe.router = 2;
  b.moe.router_bias = -1;
  b.moe.down = 1;
  b.moe.gate = b.moe.up = b.moe.gate_b = b.moe.up_b = b.moe.down_b = b.moe.router_logit_b = -1;
  flyx_model_desc d{};
  d.weights = weights;
  d.n_weights = 3;
  d.blocks = &b;
  d.n_blocks = 1;
  flyx_open_options opts{};
  opts.options = "blocks=packed";
  vmm_fault_for_test(1, 1 << 20, CUDA_ERROR_OUT_OF_MEMORY);  // every host page of experts refused
  opts.gpu_experts_plus_one = flyx_encode_cap(e);
  flyx_load_estimate resident{};
  require(estimate_load(&d, &opts, 0, 0, &resident) == 0 && resident.cpu_experts == 0 && resident.cold_path == 0 &&
              vmm_fault_calls_for_test() == 0,
          "every expert on the device: no probe (its first host page would be the first driver call counted), the "
          "estimate as ever");
  // Gate and up stored apart (Qwen4Exp's), every expert on the device: no probe either; the experts still an axis the
  // fit may take.
  flyx_tensor_view gate{"gate", FLYX_DT_GGML_Q8_0, 3, {e, k, k}, data.data(), data.size() / 2};
  flyx_tensor_view up{"up", FLYX_DT_GGML_Q8_0, 3, {e, k, k}, data.data(), data.size() / 2};
  flyx_weight apart[] = {{&gate}, {&up}, {&down}, {&router}};
  apart[0].activations = apart[1].activations = apart[2].activations = FLYX_ACT_Q8;
  flyx_block sb = b;
  sb.moe.separate_gate_up = 1;
  sb.moe.gate = 0;
  sb.moe.up = 1;
  sb.moe.gate_up = -1;
  sb.moe.down = 2;
  sb.moe.router = 3;
  flyx_model_desc sd = d;
  sd.weights = apart;
  sd.n_weights = 4;
  sd.blocks = &sb;
  flyx_load_estimate separate{};
  require(estimate_load(&sd, &opts, 0, 0, &separate) == 0 && separate.experts_per_layer == e &&
              vmm_fault_calls_for_test() == 0,
          "gate and up apart, every expert on the device: no probe, the experts an axis");
  opts.gpu_experts_plus_one = flyx_encode_cap(1);
  flyx_load_estimate cold{};
  require(estimate_load(&d, &opts, 1ull << 24, 1ull << 28, &cold) == 0 && cold.cold_path == int32_t(ExpertPath::cpu),
          "a refused host-page probe reports the resolved CPU path");
  const std::string why = expert_pages_refusal();
  require(!vmm_supported() || why.find("refused a host-backed page of experts: out of host memory") != std::string::npos,
          ("the refusal kept as the reason: " + why).c_str());
  // The refusal stands a while: later calls answer it without probing (an estimate asks at each split a fit tries,
  // thousands in a load).  (The reason asked does not probe again.)  Before, each later call asked the driver again.
  require(!expert_pages_supported() && !expert_pages_supported() && !expert_pages_supported(),
          "refused again at later calls");
  require(!vmm_supported() || vmm_fault_calls_for_test() == 1,
          ("one probe: the cold estimate's, none for these three while the refusal stands (" +
           std::to_string(vmm_fault_calls_for_test()) + ")")
              .c_str());
  // Its time past, the next call probes again, refused again while the host stays short.
  expert_pages_retry_for_test(0);
  require(!expert_pages_supported() && (!vmm_supported() || vmm_fault_calls_for_test() == 2),
          "the refusal's time past: probed again, refused again");
  // Before, three refusals for want of host memory were kept for the process's life: no mapped experts once the host
  // had room again either.
  vmm_fault_for_test(0, 0, 0);
  require(expert_pages_supported() == vmm_supported() && (!vmm_supported() || expert_pages_refusal().empty()),
          "the host's room back: the next call maps expert pages");
  std::printf("cuda_loader_test probe-refused: %s\n", why.c_str());
  return 0;
}

// The host-page probe refused once for want of host memory (another program's, for a moment): no mapped experts at that
// call or while the refusal stands, the probe again after it, which maps them.  Before, the first refusal was kept for the process's life: every
// later load took the CPU path.  A run of its own (cuda_loader_test probe-retry).
int probe_retry_main() {
  CK(cudaSetDevice(0));
  if (!vmm_supported()) {
    std::printf("  skip probe retry: the driver maps no memory\n");
    return 0;
  }
  vmm_fault_for_test(1, 1, CUDA_ERROR_OUT_OF_MEMORY);  // the first host page of experts refused, once
  const bool first = expert_pages_supported();
  const std::string why = expert_pages_refusal();
  vmm_fault_for_test(0, 0, 0);
  const bool standing = expert_pages_supported();  // within the refusal's five seconds: no probe
  expert_pages_retry_for_test(0);                    // and past them
  const bool second = expert_pages_supported();
  expert_pages_retry_for_test(5000);
  require(!first && why.find("out of host memory") != std::string::npos && !standing && second &&
              expert_pages_refusal().empty(),
          ("a probe refused for host memory once: the refusal stands its time, then the next call probes again and "
           "maps expert pages (" + why + ")").c_str());
  return 0;
}

// A prefill slab whose zeroing the device refuses gives back what it took: its pieces' mappings and its reserved
// addresses, beside the handles the slab releases.  Before, the throw skipped the unmapping, so every piece stayed
// mapped (the device keeps a released handle's memory while it is mapped) and the range reserved: each retry took
// another slab's memory.  It compares the device's free memory, the whole GPU's, so it has a run of its own, alone
// (cuda_loader_test slab-refused, the test cuda_prefill_slab_refused): beside the other tests of a preset their
// allocations count as its slabs' (a slab's 64 MiB of slack against 0.5 to 1.2 GB taken meanwhile).
void prefill_slab_zero_refused() {
  if (!vmm_supported()) {
    std::printf("  skip prefill slab zeroing: the driver maps no memory\n");
    return;
  }
  constexpr size_t bytes = size_t(64) << 20;
  constexpr int tries = 4;
  flyx_bmodel m;
  size_t before = 0, after = 0, total = 0;
  CK(cudaDeviceSynchronize());
  CK(cudaMemGetInfo(&before, &total));
  for (int i = 0; i < tries; ++i) {
    prefill_zero_fault_for_test(cudaErrorMemoryAllocation);
    bool threw = false;
    try {
      prefill_vmm_alloc(&m, bytes, nullptr, 2 * bytes);
    } catch (const std::exception&) {
      threw = true;
    }
    require(threw && !m.prefill_va && !m.prefill_slab, "a slab whose zeroing is refused: the call throws, none kept");
  }
  prefill_zero_fault_for_test(0);
  CK(cudaMemGetInfo(&after, &total));
  // One slab's bytes of slack for other programs' allocations meanwhile; the leak was all four.
  require(after + bytes >= before,
          ("refused slabs give their device memory back (free before " + std::to_string(before >> 20) + " MiB, after " +
           std::to_string(after >> 20) + " MiB, " + std::to_string(tries) + " slabs of " +
           std::to_string(bytes >> 20) + " MiB)")
              .c_str());

  // A slab widened (prefill_vmm_resize) whose new pieces' zeroing the device refuses: the slab as it was, the new
  // pieces unmapped and released.  Before, they were the slab's before the zeroing, mapped past prefill_va_bytes,
  // which prefill_vmm_free unmaps to: the next widening found them there (no throw), and the slab's free left them
  // mapped.
  flyx_bmodel wide;
  CK(cudaDeviceSynchronize());
  CK(cudaMemGetInfo(&before, &total));
  require(prefill_vmm_alloc(&wide, bytes, nullptr, 4 * bytes) != nullptr, "a slab of 64 MiB, 256 reserved");
  const size_t pieces = wide.prefill_slab->handles.size(), held = wide.prefill_va_bytes;
  for (int i = 0; i < tries; ++i) {
    prefill_zero_fault_for_test(cudaErrorMemoryAllocation);
    bool threw = false;
    try {
      prefill_vmm_resize(&wide, 3 * bytes, nullptr);
    } catch (const std::exception&) {
      threw = true;
    }
    require(threw && wide.prefill_slab->handles.size() == pieces && wide.prefill_va_bytes == held,
            ("a wider slab whose zeroing is refused: the call throws, the slab as it was (" +
             std::to_string(wide.prefill_slab->handles.size()) + " pieces, " + std::to_string(pieces) + " before)")
                .c_str());
  }
  prefill_zero_fault_for_test(0);
  size_t fresh = 0;
  require(prefill_vmm_resize(&wide, 3 * bytes, &fresh) && fresh == held && wide.prefill_va_bytes == 3 * bytes,
          "unrefused, the slab widens, its new bytes zeroed from where it ended");
  prefill_vmm_free(&wide);
  CK(cudaDeviceSynchronize());
  CK(cudaMemGetInfo(&after, &total));
  require(after + bytes >= before,
          ("refused widenings give their device memory back (free before " + std::to_string(before >> 20) +
           " MiB, after " + std::to_string(after >> 20) + " MiB)")
              .c_str());
}

// A sticky error (a kernel's illegal address): fail_exception tells it by the device, not by its message, latches it
// for the process, and from then on every call that touches the device answers FLYX_ERR_DEVICE naming the first
// error, memory() among them; an error the context does not keep (a refused allocation) does neither.  The context
// stays broken: the last check of a run of its own (cuda_loader_test sticky).
int sticky_main() {
  CK(cudaSetDevice(0));
  void* huge = nullptr;
  require(cudaMalloc(&huge, size_t(1) << 50) != cudaSuccess, "a refused allocation");
  require(fail_exception(CudaError("cudaMalloc: out of memory"), "test: ") == -1 && !device_lost(),
          "an error the context does not keep: -1, nothing latched");
  uint8_t* src = nullptr;
  CK(cudaMalloc(&src, 4096));
  copy_page_bytes(reinterpret_cast<void*>(uintptr_t(0x1000)), src, 4096, nullptr);
  const cudaError_t e = cudaDeviceSynchronize();
  require(e != cudaSuccess, "a copy to an illegal address faults");
  const int rc = fail_exception(CudaError(std::string("cudaStreamSynchronize: ") + cudaGetErrorString(e)), "test: ");
  require(rc == FLYX_ERR_DEVICE && device_lost() && g_error.find("restart flyx") != std::string::npos &&
              g_error.find("cudaStreamSynchronize") != std::string::npos,
          "a sticky error: FLYX_ERR_DEVICE, latched, the message naming the first error and the restart");
  const std::string first = g_error;
  flyx_bmodel m;
  flyx_memory_info info{};
  require(memory(&m, &info) == FLYX_ERR_DEVICE && g_error == first, "memory() answers it, the same message");
  require(fail_exception(std::runtime_error("a later failure"), "test: ") == FLYX_ERR_DEVICE && g_error == first,
          "a later failure: the first error's message");
  std::printf("cuda_loader_test sticky: %s\n", first.c_str());
  return 0;
}

// The driver's loader threads (runtime/module_loading.h): a host's first call for the backend's API names them, the
// count of the hardware threads the process may run on, in an environment that names none, and leaves an
// environment's own count alone; named once a process, so a run of its own each (cuda_loader_test module-loading
// [given]).  What the environment holds is read right after that first call, before any call of the test's own.
// Nothing of the device is touched.  The backend names them on Linux alone.
int module_loading_main(bool given) {
  static_assert(loader_threads(0) == 1 && loader_threads(1) == 1 && loader_threads(6) == 6 &&
                loader_threads(kMaxLoaderThreads) == kMaxLoaderThreads && loader_threads(64) == kMaxLoaderThreads);
#if defined(__linux__)
  constexpr char kVariable[] = "CUDA_BINARY_LOADER_THREAD_COUNT";
  const auto held = [&] {
    const char* v = std::getenv(kVariable);
    return std::string(v ? v : "(unset)");
  };
  if (given) setenv(kVariable, "3", 1);
  else unsetenv(kVariable);
  flyx_backend_get_api();
  const std::string after_entry = held();
  const std::string want = given ? "3" : std::to_string(loader_threads(loader_cpus()));
  const std::string said = configure_module_loading();
  g_error = std::string(kVariable) + " " + after_entry + " after the backend's first call, which says: " + said;
  require(after_entry == want, given ? "the environment's loader threads stay"
                                     : "the backend's first call names the count of the process's hardware threads");
  require(said.find(std::string(kVariable) + "=" + want + " ") == 0 &&
              (said.find("the environment's") != std::string::npos) == given &&
              (said.find("set by flyx:") != std::string::npos) == !given,
          "a load's log says what the driver was given and by whom");
  require(!module_loading_warning(), "named before CUDA started in the process: nothing to tell the user");
  setenv(kVariable, "5", 1);
  flyx_backend_get_api();
  require(held() == "5" && said == configure_module_loading(), "named once a process: a later call changes nothing");
  g_error.clear();
#else
  (void)given;
  std::printf("  skip module loading: the backend names the driver's loader threads on Linux alone\n");
#endif
  return 0;
}

// A host that used CUDA before it asked for the backend's API: the driver read its environment when it started, so
// the threads flyx names then come too late.  The load's log says so instead of claiming them, and the backend has a
// line for the user (cuda_loader_test module-loading late: a run of its own, CUDA started by a call of the test's).
int module_loading_late_main() {
#if defined(__linux__)
  constexpr char kVariable[] = "CUDA_BINARY_LOADER_THREAD_COUNT";
  unsetenv(kVariable);
  int devices = 0;
  CK(cudaGetDeviceCount(&devices));
  flyx_backend_get_api();
  const std::string said = configure_module_loading();
  const char* warning = module_loading_warning();
  g_error = "the backend says: " + said + "; its warning: " + (warning ? warning : "(none)");
  require(said.find("after CUDA had started") != std::string::npos && said.find("set by flyx:") == std::string::npos,
          "a load's log says that the threads were named after CUDA had started");
  require(warning && std::string(warning).find(kVariable) != std::string::npos,
          "the backend's line for the user names the variable to set");
  g_error.clear();
#else
  std::printf("  skip module loading: the backend names the driver's loader threads on Linux alone\n");
#endif
  return 0;
}

// plane_gap: room for 16 rows of K values, never less for a wider K, and 16 rows of each of the three planes in a
// round set's first 2 MiB page up to K = 16384; the spacings measured (launch.cu) at the K of the shapes they were
// measured on.  lay_out: a round set's 1..16-row GEMMs' planes first, planes_at into it (0, or an NVFP4 stack's on
// its GPU: gemm_tuning_nvfp4_planes_at, a table's nvfp4_planes_kib, which the RTX PRO 6000's sets), each
// plane_gap(K) past the last for rows of K values, before anything else of the scratch; another scratch's one after
// the other, min(rows, 16) rows of k_max values apart, between its 8-bit staging and its pairs (in the union with its
// prefill rows); every plane of up to 16 rows of up to k_max values in the room sized for them, as carved from any
// 256-byte boundary.
void scratch_planes() {
  constexpr size_t kPage = size_t(2) << 20;
  auto addr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  size_t most_at = 0;  // the farthest offset any table gives
  const std::string names = gemm_tuning_names();
  for (size_t at = 0; at < names.size();) {
    const size_t end = std::min(names.find(", ", at), names.size());
    const int tuning = gemm_tuning_named(names.substr(at, end - at).c_str());
    most_at = std::max(most_at, gemm_tuning_nvfp4_planes_at(tuning));
    at = end + 2;
  }
  require(most_at == gemm_tuning_nvfp4_planes_at(gemm_tuning_named("rtxpro6000")), "the tables' offsets listed");
  size_t last = 0;
  for (int K = 32; K <= 32768; K += 32) {
    const size_t gap = plane_gap(K);
    require(gap >= size_t(16) * K && gap >= last, "plane_gap: room for 16 rows, no less for a wider K");
    require(K > 16384 || most_at + (2 * gap + size_t(16) * K) * sizeof(bf16) <= kPage,
            "plane_gap: 16 rows of each plane in a round set's first page");
    last = gap;
  }
  const std::pair<int, int> measured[] = {{1536, 512},  {2880, 512},  {4096, 512},   {5120, 512},
                                          {6144, 512},  {12288, 512}, {15360, 512},  {17408, 768},
                                          {20480, 768}, {25600, 1024}, {28672, 1024}};  // K, KiB
  for (const auto& [K, kib] : measured)
    require(plane_gap(K) * sizeof(bf16) == size_t(kib) << 10, "plane_gap: the spacings measured");
  // an NVFP4 stack's planes 192 KiB into its round set on the RTX PRO 6000 (its table and the Workstation Edition's,
  // which inherits it), none on the L40S, H100 and A100 (measured: the RTX PRO 6000's table) or without a table
  require(gemm_tuning_nvfp4_planes_at(gemm_tuning_named("rtxpro6000")) == size_t(192) << 10 &&
              gemm_tuning_nvfp4_planes_at(gemm_tuning_named("rtxpro6000ws")) == size_t(192) << 10 &&
              gemm_tuning_nvfp4_planes_at(gemm_tuning_named("l40s")) == 0 &&
              gemm_tuning_nvfp4_planes_at(gemm_tuning_named("h100sxm")) == 0 && gemm_tuning_nvfp4_planes_at(-1) == 0,
          "the tables' NVFP4 planes offsets");
  for (int k_max : {64, 1536, 2880, 5760, 12288, 16384, 17408, 20480, 24576, 25600, 28672})
    for (int rows : {1, 8, 16, 64, 1024})
      for (bool q8 : {false, true})
        for (size_t where : {kPlanesStaged, size_t(0), size_t(192) << 10})
          for (size_t at : {size_t(0), size_t(256), size_t(77) * 256}) {
            const bool first = where != kPlanesStaged;
            const size_t bytes = scratch_bytes(rows, k_max, q8, false, true, true, where);
            unsigned char* base = reinterpret_cast<unsigned char*>(uintptr_t(1) << 40) + at;
            // aborts where the sizing falls short
            const Scratch s = scratch_carve(base, bytes, rows, k_max, q8, false, true, true, where);
            const int r16 = std::min(rows, 16);
            const size_t fixed = size_t(r16) * k_max;
            const uintptr_t end = addr(s.planes) + (2 * (first ? plane_gap(k_max) : fixed) + fixed) * sizeof(bf16);
            require(s.planes_rows == r16 && s.planes_k == k_max && s.planes_gap == (first ? 0 : fixed),
                    "the planes' rows, K and spacing");
            for (int K : {32, std::max(32, k_max / 64 * 32), k_max})
              for (int r : {1, r16}) {
                const size_t gap = first ? plane_gap(K) : fixed;
                for (int i = 0; i < 3; ++i)
                  require(addr(s.plane(i, r, K, "the test")) == addr(s.planes) + i * gap * sizeof(bf16) &&
                              addr(s.plane(i, r, K, "the test")) + size_t(r) * K * sizeof(bf16) <= end,
                          "plane(): each the spacing past the last, in the planes' room");
              }
            if (first)
              require(addr(s.planes) == addr(base) + where &&
                          end <= addr(s.row_scale) && end <= addr(s.q8) && (!s.abuf || end <= addr(s.abuf)),
                      "a round set's planes first, nothing else among them");
            else
              require(addr(s.planes) >= addr(s.q8_scale) + size_t(std::max(rows, 16)) * k_max / 32 * sizeof(float) &&
                          end <= addr(s.pairs),
                      "another scratch's planes between its 8-bit staging and its pairs");
          }
}

// A round set with room for a group launch's inputs in 8 bits (ScratchRoom::round_q8: more than 16 rows of k_max):
// q8 holds them, while the SwiGLU's rows stay 16 of k_max, and that is the room the views on them name (glu_inputs,
// on the side stream's scratch too), inside the scratch.
void scratch_group_room() {
  auto addr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  for (int k_max : {4608, 17408})
    for (size_t inputs : {size_t(0), size_t(3) * 16 * 2304, size_t(3) * 16 * 17408 + 5}) {
      const ScratchRoom room{inputs};
      const size_t bytes = scratch_bytes(16, k_max, true, false, true, true, kPlanesStaged, room);
      unsigned char* base = reinterpret_cast<unsigned char*>(uintptr_t(1) << 40);
      const Scratch s = scratch_carve(base, bytes, 16, k_max, true, false, true, true, kPlanesStaged, room);
      const size_t glu = size_t(16) * k_max, q8 = std::max(glu, (inputs + 31) / 32 * 32);
      require(s.q8_round_cap == q8 && s.q8_glu_cap == glu, "a round's 8-bit rows: the inputs' room, the SwiGLU's 16");
      for (const Scratch& g : {glu_inputs(s), glu_inputs(side_scratch(s))})
        require(g.q8 == s.q8_glu && g.q8_scale == s.q8_glu_scale && g.q8_sums == s.q8_glu_sums &&
                    g.q8_round_cap == glu,
                "glu_inputs: the SwiGLU's rows and their room, not the inputs'");
      require(addr(s.q8_glu_scale) + glu / 32 * sizeof(float) <= addr(s.q8_glu_sums) &&
                  addr(s.q8_glu_sums) + glu / 16 * sizeof(float) <= addr(s.q8_glu) &&
                  addr(s.q8_glu) + glu <= addr(s.round_parts) && addr(s.q8) + q8 <= addr(s.q8_scale) &&
                  addr(s.q8_scale) + q8 / 32 * sizeof(float) <= addr(s.q8_glu_scale) &&
                  addr(s.q8_sums) + q8 / 16 * sizeof(float) <= addr(s.q8_glu_scale) &&
                  addr(s.side_parts) + s.side_parts_cap * sizeof(float) <= addr(base) + bytes,
              "the rows, their scales and sums each in room of their own");
      const Scratch in = group_input(s, 2, 16, int(q8 / 48));
      require(in.q8 == s.q8 + 2 * 16 * (q8 / 48) && in.q8_round_cap == q8 - 2 * 16 * (q8 / 48),
              "group_input: an input's rows after the inputs before it, the room left");
    }
}

// The table a launch asks a table's own counts by (own_table) on a GPU that runs `tuning` as the table of compute
// capability arch_cc (0: its own table, or the one the options name).
int own_table_of(int tuning, int arch_cc) {
  KernelOptions k;
  k.tuning = tuning;
  k.tuning_arch = arch_cc;
  return own_table(k);
}

// The blocks a GPU asks L2 ahead from are its own table's (gemm_tuning_ahead_blocks): the count of the GPUs the table
// names, 8 on the two whose rounds were timed; none where the table says none, though it inherits one that has a
// count, and none on a GPU that runs a table as its architecture's (an sm_120 GPU no table names runs the RTX
// 5090's).  And the rows a launch of a wide round's packed GEMMs takes on a GPU (gemm_tuning_round_wide), the
// blocks of its wide rounds' relative attention and the rows a round of several sequences takes
// (gemm_tuning_batch_rows): its table's.
void tuning_ahead_blocks() {
  const int rtx5090 = gemm_tuning_named("rtx5090");
  require(rtx5090 >= 0 && gemm_tuning_ahead_blocks(rtx5090) == 8 &&
              gemm_tuning_ahead_blocks(gemm_tuning_named("rtxpro6000")) == 8 &&
              gemm_tuning_ahead_blocks(gemm_tuning_named("rtxpro6000ws")) == 0 &&
              gemm_tuning_ahead_blocks(gemm_tuning_named("rtx5070")) == 0 &&
              gemm_tuning_ahead_blocks(gemm_tuning_named("h100sxm")) == 0 && gemm_tuning_ahead_blocks(-1) == 0,
          "the tables' blocks that ask L2 ahead");
  auto every = [](int, int) { return true; };  // (whatever kernels this build compiled the tables' for)
  const char* const unnamed = "An sm_120 GPU no table names";
  bool by_arch = false;
  int arch_cc = -1;
  require(gemm_tuning_for(unnamed, 120, &by_arch) == rtx5090 && by_arch &&
              gemm_tuning_auto(unnamed, 120, 120, &arch_cc, every) == rtx5090 && arch_cc == 120 &&
              gemm_tuning_ahead_blocks(own_table_of(rtx5090, arch_cc)) == 0,
          "a GPU that runs the RTX 5090's table as its architecture's asks none");
  require(gemm_tuning_auto("NVIDIA GeForce RTX 5090", 120, 120, &arch_cc, every) == rtx5090 && arch_cc == 0 &&
              gemm_tuning_ahead_blocks(own_table_of(rtx5090, arch_cc)) == 8,
          "the RTX 5090 asks from its own table's blocks");
  // The rows a launch of a wide round's packed GEMMs takes on the GPUs a table names: its own blocks_round_wide,
  // else 16.
  require(gemm_tuning_round_wide(gemm_tuning_named("rtxpro6000")) == kRoundWideRows &&
              gemm_tuning_round_wide(gemm_tuning_named("rtxpro6000ws")) == 16 &&
              gemm_tuning_round_wide(gemm_tuning_named("rtx5090")) == kRoundWideRows &&
              gemm_tuning_round_wide(gemm_tuning_named("rtx5070")) == 16 &&
              gemm_tuning_round_wide(gemm_tuning_named("h100sxm")) == 16 && gemm_tuning_round_wide(-1) == 16,
          "the tables' rows a launch of a wide round takes");
  // The waves of blocks a wide round's relative attention launch takes and the least it gives a row and KV head.
  require(gemm_tuning_rel_round_wide_waves(gemm_tuning_named("rtxpro6000")) == 3 &&
              gemm_tuning_rel_round_wide_least(gemm_tuning_named("rtxpro6000")) == 4 &&
              gemm_tuning_rel_round_wide_waves(gemm_tuning_named("rtxpro6000ws")) == 0 &&
              gemm_tuning_rel_round_wide_least(gemm_tuning_named("rtxpro6000ws")) == 1 &&
              gemm_tuning_rel_round_wide_waves(gemm_tuning_named("rtx5090")) == 3 &&
              gemm_tuning_rel_round_wide_least(gemm_tuning_named("rtx5090")) == 5 &&
              gemm_tuning_rel_round_wide_waves(gemm_tuning_named("rtx5070")) == 0 &&
              gemm_tuning_rel_round_wide_waves(gemm_tuning_named("h100sxm")) == 0 &&
              gemm_tuning_rel_round_wide_waves(-1) == 0 && gemm_tuning_rel_round_wide_least(-1) == 1,
          "the tables' blocks of a wide round's relative attention");
  // The rows a round of several sequences takes in all on the GPUs a table names: its own batch_rows, the limit
  // its served rounds were timed with; FLYX_MAX_ROWS where the table says none (though it inherits one that says)
  // and without a table.
  const int pro6000 = gemm_tuning_named("rtxpro6000");
  require(pro6000 >= 0 && gemm_tuning_batch_rows(pro6000) == 32 &&
              gemm_tuning_batch_rows(gemm_tuning_named("rtxpro6000ws")) == FLYX_MAX_ROWS &&
              gemm_tuning_batch_rows(rtx5090) == FLYX_MAX_ROWS &&
              gemm_tuning_batch_rows(gemm_tuning_named("rtx5070")) == FLYX_MAX_ROWS &&
              gemm_tuning_batch_rows(gemm_tuning_named("h100sxm")) == FLYX_MAX_ROWS &&
              gemm_tuning_batch_rows(-1) == FLYX_MAX_ROWS,
          "the tables' rows of a round of several sequences");
  require(gemm_tuning_auto("NVIDIA RTX PRO 6000 Blackwell Server Edition", 120, 120, &arch_cc, every) == pro6000 &&
              arch_cc == 0,
          "the RTX PRO 6000 Blackwell Server Edition runs its own table");
}

// A session's round set starts its device arena and its scratch starts the round set (build_seq, alloc_rows): its
// planes at the arena's start (for an NVFP4 stack its table's offset on), plane_gap(K) apart, whatever the context, the
// prefill passes and the rest the arena holds (a K/V cache as long as the context, 8-bit staging, a wide round set's
// rows); the arena from a boundary of the mapping's granularity where the driver maps memory in pieces; what the
// arena holds the dry run's count.
void round_planes_placement() {
  CK(cudaSetDevice(0));
  auto addr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  for (int k_max : {5760, 17408, 25600})
    for (bool q8 : {false, true})
      for (int wide : {FLYX_MAX_ROWS, FLYX_MAX_WIDE_ROWS})
        for (int ctx : {64, 8205, 32768})
          for (int pass : {0, 8192})
            for (bool fp4 : {false, true}) {  // an NVFP4 stack on the RTX PRO 6000's table, or not
              BackendOptions options;
              if (fp4) options.kernels.tuning = gemm_tuning_named("rtxpro6000");
              flyx_bmodel m(options);
              m.hidden = 64;
              m.vocab = 4096;
              m.need.k_max = k_max;
              m.need.q8 = q8;
              m.need.fp4 = fp4;
              m.wide_rows = wide;
              m.prefill_rows = pass;
              m.states.kv = {KvSpec{1, 2, 64}};
              const flyx_seq_layout layout{ctx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0};
              flyx_seq* seq = nullptr;
              require(seq_new_in(&m, &layout, &seq) == 0 && seq, "a session");
              const Scratch& sc = seq->own.scratch;
              const uintptr_t planes =
                  addr(seq->dev_arena) + (fp4 ? gemm_tuning_nvfp4_planes_at(m.opt.kernels.tuning) : 0);
              for (int K : {64, 5120, k_max})
                for (int i = 0; i < 3; ++i)
                  require(addr(sc.plane(i, 16, K, "the test")) == planes + i * plane_gap(K) * sizeof(bf16),
                          "the round set's planes from the start of the session's arena, or the table's offset on");
              const uintptr_t end = planes + (2 * plane_gap(k_max) + size_t(16) * k_max) * sizeof(bf16);
              require(end <= addr(sc.row_scale) && end <= addr(sc.q8) &&
                          (wide > FLYX_MAX_ROWS) == (sc.abuf != nullptr) && (!sc.abuf || end <= addr(sc.abuf)) &&
                          end <= addr(seq->kv.at(0).k) && end <= addr(seq->kv.at(0).v),
                      "nothing else among the planes");
              require(!seq->arena_pieces.va || addr(seq->dev_arena) % vmm_granularity() == 0,
                      "the arena from a boundary of the granularity");
              require(seq->dev_arena_off == seq->dev_arena_cap &&
                          seq->allocs.size() == (seq->arena_pieces.va ? 0u : 1u),
                      "the arena as the dry run sized it");
              seq_free(seq);
            }
}

// A session's page-locked shortfall (flyx_seq_size::pinned_short, ABI 81) is against the live pinned budget only: an
// explicit pinned_host_mb caps the K/V's page-locked layers (the split puts them in pageable memory), not the
// checkpoints and staging every session pins.  Before, pinned_host_mb=0 made every session short by its checkpoints
// and the load refused every context off Windows.
void explicit_pinned_cap_sessions() {
  CK(cudaSetDevice(0));
  for (const int cap_mb : {-1, 0}) {
    BackendOptions options;
    options.pinned_host_mb = cap_mb;
    flyx_bmodel m(options);
    m.hidden = 64;
    m.vocab = 4096;
    m.states.kv = {KvSpec{1, 2, 64}};
    m.states.sconv = {ShortConvSpec{4, 64}};  // its checkpoints are page-locked host memory whatever the cap
    for (const int device_positions : {INT32_MAX, 0}) {
      const flyx_seq_layout layout{4096, device_positions, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
      flyx_seq_size size{};
      const std::string at = "pinned_host_mb=" + std::to_string(cap_mb) + ", " +
                             (device_positions ? "K/V on the GPU" : "K/V in host memory");
      require(seq_size(&m, &layout, &size) == 0 && size.host > 0,
              ("a session with checkpoints in host memory (" + at + ")").c_str());
      const uint64_t live = host_pinned_budget();
      require(live == UINT64_MAX || live >= size.host,
              ("the live pinned budget holds this session (" + std::to_string(live >> 20) + " MiB left)").c_str());
      require(size.pinned_short == 0, ("no pinned shortfall beside the live budget (" + at + ": " +
                                       std::to_string(size.pinned_short) + " bytes short)")
                                          .c_str());
      // ABI 83: what the session pins, the K/V's pageable layers apart: its checkpoints at least, its host bytes at most.
      require(size.pinned > 0 && size.pinned <= size.host,
              ("the session's page-locked bytes (" + at + ": " + std::to_string(size.pinned) + " of " +
               std::to_string(size.host) + " host bytes)")
                  .c_str());
    }
  }
  // host_pinned (ABI 83): a cap exactly where the live budget has one.
  uint64_t usage = 0, cap = 0;
  require(host_pinned(&usage, &cap) == 0 && (cap == 0) == (host_pinned_budget() == UINT64_MAX),
          ("host_pinned's cap where the live budget has one (" + std::to_string(cap >> 20) + " MiB, " +
           std::to_string(usage >> 20) + " MiB held)")
              .c_str());
}

// The page-locked room is the smaller of Windows' lend to this process (DXGI's non-local budget less this process's
// usage and pinned_left's reserve) and the machine's reachable commit room less the same pinned_left reserve: a mapped
// cudaHostAlloc's pages are committed pages, and WDDM charges the process's device allocations to the commit too, so a
// machine busy with other programs can refuse a session whose room the lend alone says it has (serve's first start on a
// PC running other builds: 6.52 GB asked, DXGI's room 7.0 GB, the driver out of memory (2)).  A commit room below what
// a session pins is a pinned shortfall (pinned_short), which the load answers with a shorter context (plan::account;
// budget_test's "the longest context whose session the process can pin") instead of reserving a session the driver will
// refuse.  The CPU-path commit guard (check_cpu_path_host_commit) reads the same commit_room().
void pinned_commit_bound() {
  CK(cudaSetDevice(0));
  remember_device(0);  // DXGI's lend of this device (not Windows: none)
  BackendOptions options;
  flyx_bmodel m(options);
  m.hidden = 64;
  m.vocab = 4096;
  m.states.kv = {KvSpec{1, 2, 64}};
  m.states.sconv = {ShortConvSpec{4, 64}};
  const flyx_seq_layout layout{4096, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  // The lend alone (no commit bound): what DXGI and pinned_left's reserve leave.
  commit_room_for_test(UINT64_MAX);
  const uint64_t lend = host_pinned_budget();
  const uint64_t base = lend == UINT64_MAX ? (8ull << 30) : lend;  // a machine with no DXGI cap (not Windows)
  // Cover: (1) commit room well below lend; (2) commit room slightly above lend so pinned_left's reserve pulls it below
  // lend (when lend is finite); (3) commit room well above lend so lend binds on Windows.
  const uint64_t rooms[] = {base / 2, base + (256ull << 20), base + (base < (1ull << 62) ? base : 0) + (1ull << 30)};
  for (const uint64_t forced : rooms) {
    commit_room_for_test(forced);
    const uint64_t room = host_pinned_budget();
    const uint64_t expected = std::min(lend, pinned_left(forced, 0));
    const std::string at = "a commit room of " + std::to_string(forced >> 20) + " MiB beside a lend of " +
                           std::to_string(lend >> 20) + " MiB";
    require(room == expected, ("the page-locked room is the smaller of the two (" + at + ")").c_str());
    uint64_t usage = 0, cap = 0;
    require(host_pinned(&usage, &cap) == 0 && (room == UINT64_MAX ? cap == 0 : cap >= usage && cap - usage == room),
            ("host_pinned's cap less its usage is that room (" + at + ": " + std::to_string(cap >> 20) + " MiB, " +
             std::to_string(usage >> 20) + " MiB held)")
                .c_str());
  }
  // A session the commit room holds, and one it cannot: the shortfall the load's placement reads.
  commit_room_for_test(16ull << 30);
  flyx_seq_size whole{};
  require(seq_size(&m, &layout, &whole) == 0 && whole.pinned > 0 && whole.pinned_short == 0,
          ("16 GiB of commit holds the session (" + std::to_string(whole.pinned_short) + " bytes short)").c_str());
  commit_room_for_test(1);
  flyx_seq_size tight{};
  require(seq_size(&m, &layout, &tight) == 0 && tight.pinned_short > 0,
          ("one byte of commit leaves the session short of it (" + std::to_string(tight.pinned_short) + " bytes short)")
              .c_str());
  // The CPU-path commit guard reads the same commit_room() (75% rule, no pinned_left reserve).
  BackendOptions guard_opts;
  guard_opts.host_room = 0;
  std::string guard_why;
  commit_room_for_test(10ull << 30);
  require(!check_cpu_path_host_commit(guard_opts, 4ull << 30, 4ull << 30, &guard_why) && !guard_why.empty(),
          "CPU-path commit guard rejects 8 GiB at 10 GiB forced commit room");
  commit_room_for_test(20ull << 30);
  require(check_cpu_path_host_commit(guard_opts, 4ull << 30, 4ull << 30, &guard_why),
          "CPU-path commit guard accepts 8 GiB at 20 GiB forced commit room");
  commit_room_for_test(0);
}

// The outputs a block of loop_control's gate kernel takes for a launch's rows and controllers (loop_gate_outs): the
// rule of the table the GPU is named in (gemm_tuning_loop_gate: the Workstation Edition's table inherits the Server
// Edition's and the RTX 5070's the RTX 5090's, and neither names a rule; a GPU that runs a table as its
// architecture's takes none of it); the kernel's rule where no count is named; of either rule two at most for a down
// matrix in float32; the option's count before any of them; no more outputs than the rank.
void tuning_loop_gate() {
  KernelOptions o;
  Launch L;
  L.opt = &o;
  int rank = 64;
  bool down_f32 = false;
  auto outs = [&](const char* table, int rows, int n, int arch_cc = 0) {
    o.tuning = table ? gemm_tuning_named(table) : -1;
    o.tuning_arch = arch_cc;
    gemm_tuning_loop_gate(own_table(o), &o.loop_gate_two, &o.loop_gate_four);
    return loop_gate_outs(L, rows, n, rank, down_f32);
  };
  require(outs("rtxpro6000", 1, 3) == 1 && outs("rtxpro6000", 2, 3) == 2 && outs("rtxpro6000", 5, 3) == 2 &&
              outs("rtxpro6000", 6, 3) == 4 && outs("rtxpro6000", 5, 1) == 1 && outs("rtxpro6000", 6, 1) == 2 &&
              outs("rtxpro6000", 17, 1) == 2 && outs("rtxpro6000", 18, 1) == 4,
          "the RTX PRO 6000's gate blocks: two outputs from 6 rows times controllers, four from 18");
  require(outs("rtx5090", 1, 3) == 1 && outs("rtx5090", 2, 3) == 2 && outs("rtx5090", 5, 3) == 2 &&
              outs("rtx5090", 6, 3) == 4 && outs("rtx5090", 5, 1) == 1 && outs("rtx5090", 6, 1) == 2 &&
              outs("rtx5090", 15, 1) == 2 && outs("rtx5090", 16, 1) == 4,
          "the RTX 5090's gate blocks: two outputs from 6 rows times controllers, four from 16");
  for (const char* table : {"rtxpro6000ws", "rtx5070", "h100sxm", static_cast<const char*>(nullptr)})
    require(outs(table, 3, 3) == 1 && outs(table, 4, 3) == 2 && outs(table, 64, 3) == 2 && outs(table, 4, 2) == 2 &&
                outs(table, 64, 1) == 1,
            "a table that names no gate rule, and no table: two outputs for several controllers on four rows and more");
  require(outs("rtx5090", 16, 3, 120) == 2 && outs("rtx5090", 16, 1, 120) == 1 &&
              outs("rtxpro6000", 16, 3, 120) == 2 && outs("rtxpro6000", 16, 1, 120) == 1,
          "a table run as an architecture's: none of its gate rule");
  down_f32 = true;
  require(outs("rtxpro6000", 16, 3) == 2 && outs("rtx5090", 16, 3) == 2 && outs("rtxpro6000", 1, 3) == 1 &&
              outs(nullptr, 16, 3) == 2 && outs(nullptr, 2, 3) == 1,
          "a down matrix in float32: two outputs at most by a table's rule and by the kernel's");
  o.loop_gate_outs = 4;
  require(outs("rtxpro6000", 1, 1) == 4 && outs(nullptr, 1, 1) == 4,
          "option loop_gate_outs before the table's rule, for a down matrix in float32 too");
  down_f32 = false;
  require(outs("rtxpro6000", 1, 1) == 4 && outs(nullptr, 1, 1) == 4, "option loop_gate_outs before the table's rule");
  rank = 3;
  require(outs("rtxpro6000", 16, 3) == 2 && outs(nullptr, 1, 1) == 2, "no more outputs a block than the rank: 2 of 3");
  rank = 1;
  require(outs("rtxpro6000", 16, 3) == 1, "no more outputs a block than the rank: 1 of 1");
}

void residual_query_extent() {
  RelAttnBlock a;
  a.hidden = 2304;
  a.window = 1024;
  require(a.res_query_bytes() == 2304 * sizeof(float), "SWA warms one residual query");
  a.window = 0;
  require(a.res_query_bytes() == 3 * 2304 * sizeof(float), "full attention warms three residual queries");
}

void drafter_dimensions() {
  flyx_bmodel m;
  DFlashBlock b;
  m.hidden = b.hidden = b.target_hidden = b.hd = 64;
  b.n_taps = b.nh = b.nkv = 1;
  b.block = b.sel_topk = 2;
  b.dspine.code = 256;
  b.dspine.rank = kDSpineMaxRank;
  std::string why;
  require(supported(&m, b, &why), "the widest portable DSpine rank opens");
  b.dspine.rank += 8;
  require(!supported(&m, b, &why), "a rank beyond portable shared memory is refused");
  b.dspine.rank = 128;
  DFlashLayer l;
  l.attn_proj.blk = {BlockMat{nullptr, nullptr, FLYX_DT_GGML_Q8_0, 1, true}};
  m.blocks = {b, l};
  require(row_needs(&m).k_max == 256 && row_needs(&m).q8, "scratch covers the code and Q8 convolution");
  std::swap(b.dspine.rank, b.dspine.code);
  m.blocks[0] = b;
  require(row_needs(&m).k_max == 256, "scratch covers the rank");

  flyx_block block{};
  block.kind = FLYX_BLOCK_DSPINE;
  block.dspine.n_taps = 1;
  flyx_model_desc desc{};
  desc.blocks = &block;
  desc.n_blocks = 1;
  desc.hidden = INT32_MAX - 63;
  int row_limit = 65535;
  require(kernel_limits(desc, &row_limit, &why), "largest padded DSpine tap row");
  ++desc.hidden;
  require(!kernel_limits(desc, &row_limit, &why), "DSpine tap padding would overflow");
}

// A clustered assistant head is refused at load unless cluster_head_pick can score it: its bf16 rows, no softcap.
void clustered_assistant_head() {
  flyx_bmodel m;
  m.hidden = m.states.ring_width = 64;
  HeadBlock h;
  h.hidden = 32;
  h.vocab = 512;
  h.w = reinterpret_cast<bf16*>(uintptr_t(16));  // only the pointers' presence is read
  KvSharedMtpBlock g;
  g.target_hidden = 64;
  g.head = 0;
  g.n_centroids = 16;
  m.blocks = {h, g};
  std::string why;
  require(supported(&m, g, &why), "a clustered assistant head of bf16 rows");
  h.softcap = 30.f;
  m.blocks[0] = h;
  require(!supported(&m, g, &why), "a clustered assistant head with a softcap is refused");
  h.softcap = 0.f;
  h.w = nullptr;
  h.wb.data = reinterpret_cast<const uint8_t*>(uintptr_t(16));
  m.blocks[0] = h;
  require(!supported(&m, g, &why), "a clustered assistant head of GGML blocks is refused");
  g.n_centroids = 0;
  require(supported(&m, g, &why), "an assistant head scored whole, of GGML blocks");
}

// An FP8 cache is refused at load where its kernels do not take the attention's shape, head dim 512 (Gemma 4's global
// layers) among them, with the shapes an FP8 cache takes.
void fp8_cache_shapes() {
  flyx_bmodel m;
  KvSpec k;
  k.nkv = 4;
  k.hd = 512;
  k.fp8 = true;
  m.states.kv = {k};
  AttnBlock a;
  a.hd = 512;
  a.rot = 128;
  a.nh = 16;
  a.nkv = 4;
  a.kv = 0;
  std::string why;
  require(!supported(&m, a, &why) && why.find("head dim 256 or less") != std::string::npos,
          "an FP8 cache at head dim 512 is refused with the head dims FP8 caches take");
  a.hd = m.states.kv[0].hd = 256;
  a.rot = 64;
  require(supported(&m, a, &why), "an FP8 cache at head dim 256, 4 query heads a KV head");
}

// A sparse attention block (a QSA layer's) keeps the head dims its kernels have instances of: 512, which an attention
// block without an indexer may have, is refused at load, not run on the strides of 256.
void sparse_attention_head_dim() {
  flyx_bmodel m;
  m.states.kv = {KvSpec{}};
  AttnBlock a;
  a.hidden = 64;
  a.hd = 512;
  a.nh = a.nkv = 1;
  a.kv = 0;
  a.scale = 1.f / std::sqrt(512.f);
  std::string why;
  require(supported(&m, a, &why), "an attention block of head dim 512 without an indexer");
  a.index_state = 0;
  require(!supported(&m, a, &why) && why.find("a sparse attention block of head dim 512") != std::string::npos,
          "a sparse attention block of head dim 512 is refused");
  a.hd = 256;
  a.scale = 0.0625f;  // 1 / sqrt(hd)
  require(supported(&m, a, &why), "a sparse attention block of head dim 256");
}

// An attention block with a norm after o (Gemma's) takes no adapters (its out projection's adapter adds to the
// residual past the norm) and is no body (its normed output is added to the residual, which a body writes): each
// refused at load, not at its first pass.
void post_norm_adapters() {
  flyx_bmodel m;
  m.states.kv = {KvSpec{}};
  AttnBlock a;
  a.hidden = a.hd = 64;
  a.nh = a.nkv = 1;
  a.kv = 0;
  a.lora.rank = 8;
  std::string why;
  require(supported(&m, a, &why), "an attention block's adapters without a norm after o");
  a.post_norm.w = reinterpret_cast<float*>(uintptr_t(16));  // only the pointer's presence is read
  require(!supported(&m, a, &why) && why.find("norm after o") != std::string::npos,
          "adapters on an attention block with a norm after o are refused");
  a.lora.rank = 0;
  require(supported(&m, a, &why), "a norm after o without adapters");
  a.body_only = true;
  require(!supported(&m, a, &why) && why.find("an attention body (body_only)") != std::string::npos,
          "an attention body with a norm after o is refused");
  a.post_norm.w = nullptr;
  require(supported(&m, a, &why), "an attention body without a norm after o");
}

// A classic MTP layer's steps run its attention and MLP blocks one way (q, k and v of its own at w_in's offsets, plain
// rotary, 1 / sqrt(head dim), o added as it is, a SwiGLU MLP): a layer whose blocks have another of the stages an
// attention or MLP block may have (ABI 91), or heads of 512, is refused at load, not drafted with as if it had none.
void mtp_layer_stages() {
  flyx_bmodel m;
  m.hidden = m.states.ring_width = 64;
  m.states.kv = {KvSpec{}};
  EmbedBlock e;
  e.hidden = 64;
  AttnBlock a;
  a.hidden = a.hd = 64;
  a.nh = a.nkv = 1;
  a.kv = 0;
  a.scale = 0.125f;  // 1 / sqrt(hd)
  MlpBlock f;
  f.hidden = f.inter = 64;
  MtpBlock t;
  t.embed = 0;
  t.attn = 1;
  t.mlp = 2;
  std::string why;
  static float one = 1.f;  // only the pointers' presence is read
  static const double still = 0.0;
  auto layer = [&](const AttnBlock& attn, const MlpBlock& mlp) {
    m.blocks = {e, attn, mlp};
    return supported(&m, t, &why);
  };
  require(layer(a, f), "an MTP layer of a plain attention and MLP block");
  auto attn_refused = [&](const AttnBlock& attn, const char* what) {
    require(!layer(attn, f) && why.find("an MTP layer's attention") != std::string::npos, what);
  };
  AttnBlock b = a;
  b.hd = 512;
  b.scale = 1.f / std::sqrt(512.f);
  attn_refused(b, "an MTP layer's attention of head dim 512 is refused");
  b = a;
  b.rope = &still;
  attn_refused(b, "an MTP layer's attention with proportional rotary is refused");
  b = a;
  b.v_from_k = true;
  attn_refused(b, "an MTP layer's attention whose v is k's projection is refused");
  b = a;
  b.v_eps = 1e-6f;
  attn_refused(b, "an MTP layer's attention with a v norm is refused");
  b = a;
  b.kv_shared = true;
  attn_refused(b, "an MTP layer's attention reading another block's K/V is refused");
  b = a;
  b.post_norm.w = &one;
  attn_refused(b, "an MTP layer's attention with a norm after o is refused");
  b = a;
  b.scale = 1.f;
  attn_refused(b, "an MTP layer's attention with a scale of its own is refused");
  auto mlp_refused = [&](const MlpBlock& mlp, const char* what) {
    require(!layer(a, mlp) && why.find("an MTP layer's MLP") != std::string::npos, what);
  };
  MlpBlock g = f;
  g.act = FLYX_MOE_GELU_TANH;
  mlp_refused(g, "an MTP layer's GELU MLP is refused");
  g = f;
  g.post_norm.w = &one;
  mlp_refused(g, "an MTP layer's MLP with a norm after down is refused");
  g = f;
  g.out_scale = &one;
  mlp_refused(g, "an MTP layer's MLP with an out scale is refused");
  g = f;
  g.per_layer = 0;
  mlp_refused(g, "an MTP layer's MLP with a per-layer stage is refused");
}

// DV's canvas pass runs the target's attention and MLP blocks its own way (dv_context): where a block has a stage
// that pass does not run, lower goes without DV and says why (dv_runs), as it does for an output gate; the model
// still loads.
void dv_canvas_stages() {
  flyx_bmodel m;
  AttnBlock a;
  a.hidden = a.hd = 64;
  a.nh = a.nkv = 1;
  a.scale = 0.125f;  // 1 / sqrt(hd)
  MlpBlock f;
  f.hidden = f.inter = 64;
  DvLayer l;
  l.attn = 0;
  l.mlp = 1;
  DvBlock v;
  v.first_layer = 2;
  v.n_layers = 1;
  const flyx_node canvas{FLYX_NODE_CONTEXT, 3, 0, 0};
  std::string why;
  static float one = 1.f;  // only the pointers' presence is read
  static const double still = 0.0;
  auto runs = [&](const AttnBlock& attn, const MlpBlock& mlp) {
    m.blocks = {attn, mlp, l, v};
    return dv_runs(&m, v, canvas, &why);
  };
  require(runs(a, f), "DV's canvas pass over a plain attention and MLP block");
  AttnBlock b = a;
  b.gate = true;
  require(!runs(b, f) && why.find("without an output gate") != std::string::npos,
          "DV's canvas pass over an attention with an output gate is not run");
  auto not_run = [&](const AttnBlock& attn, const MlpBlock& mlp, const char* what) {
    require(!runs(attn, mlp) && why.find("DV's canvas pass runs attention with plain rotary") != std::string::npos,
            what);
  };
  b = a;
  b.rope = &still;
  not_run(b, f, "DV's canvas pass over an attention with proportional rotary is not run");
  b = a;
  b.v_from_k = true;
  not_run(b, f, "DV's canvas pass over an attention whose v is k's projection is not run");
  b = a;
  b.v_eps = 1e-6f;
  not_run(b, f, "DV's canvas pass over an attention with a v norm is not run");
  b = a;
  b.kv_shared = true;
  not_run(b, f, "DV's canvas pass over an attention reading another block's K/V is not run");
  b = a;
  b.post_norm.w = &one;
  not_run(b, f, "DV's canvas pass over an attention with a norm after o is not run");
  b = a;
  b.scale = 1.f;
  not_run(b, f, "DV's canvas pass over an attention with a scale of its own is not run");
  MlpBlock g = f;
  g.act = FLYX_MOE_GELU_TANH;
  not_run(a, g, "DV's canvas pass over a GELU MLP is not run");
  g = f;
  g.post_norm.w = &one;
  not_run(a, g, "DV's canvas pass over an MLP with a norm after down is not run");
}

// MTP's, EAGLE-4's and DV's drafts gather the target's embedding rows as stored: each is refused beside an embedding
// with a scale (Gemma's), and opens beside one without.
void drafters_beside_scaled_embedding() {
  flyx_bmodel m;
  m.hidden = m.states.ring_width = 64;
  m.states.kv = {KvSpec{}};
  EmbedBlock e;
  e.hidden = 64;
  AttnBlock a;
  a.hidden = a.hd = 64;
  a.nh = a.nkv = 1;
  a.kv = 0;
  a.scale = 0.125f;  // 1 / sqrt(hd), as bind leaves a block without a scale of its own (an MTP layer's attention)
  MtpBlock t;
  t.embed = 0;
  t.attn = 1;
  Eagle4Block g;
  g.hidden = g.target_hidden = 64;
  g.vocab = 512;
  g.n_cands = 64;
  g.embed = 0;
  g.attn = a;
  DvBlock v;
  v.hidden = 64;
  v.topk = v.res_k = 16;
  v.embed = 0;
  std::string why;
  for (const bool with_scale : {false, true}) {
    e.scale = with_scale ? 8.f : 1.f;
    m.blocks = {e, a};
    require(supported(&m, t, &why) != with_scale, with_scale ? "an MTP layer beside a scaled embedding is refused"
                                                             : "an MTP layer beside an embedding as stored opens");
    require(supported(&m, g, &why) != with_scale, with_scale ? "EAGLE-4 beside a scaled embedding is refused"
                                                             : "EAGLE-4 beside an embedding as stored opens");
    require(supported(&m, v, &why) != with_scale, with_scale ? "DV beside a scaled embedding is refused"
                                                             : "DV beside an embedding as stored opens");
  }
}

// Sessions' rounds launch together only on the attention attn_rows runs: a plain block's, not one that reads
// another block's K/V (kv_shared), whose w_in holds q alone.
void batched_attention() {
  AttnBlock a;
  a.hd = 64;
  a.scale = 0.125f;  // 1 / sqrt(hd)
  Block blk = a;
  flyx_plan p{};
  p.nodes = {flyx_node{FLYX_NODE_RUN, 0, 0}};
  p.block = {&blk};
  require(batch_takes(&p), "a plain attention block's rounds are batched");
  a.kv_shared = true;
  blk = a;
  require(!batch_takes(&p), "an attention block reading another's K/V is not batched");
}

// A staging slot's chunk of GGML-block rows (pack_rows, expert_mat) is at most the slot in the file too, so the core's
// reads take every range the loader asks for (flyx_file_reads declines one past FLYX_FILE_READS_MAX_BYTES).
void staging_file_ranges() {
  int types = 0;
  for (int dtype = 0; dtype <= FLYX_DT_GGML_Q2_0; ++dtype) {
    const BlockLayout l = blocks_layout(dtype);
    if (!l.values) continue;
    ++types;
    const std::string what = "block type " + std::to_string(dtype) + ": " + std::to_string(l.bytes) +
                             " file bytes within its " + std::to_string(l.stride) + " payload bytes and " +
                             std::to_string(l.scales) + " scales";
    require(l.bytes <= l.stride + 2 * l.scales, what.c_str());
  }
  require(types >= 20, "every block type the kernels take checked");
  require(kLoadSlotBytes <= FLYX_FILE_READS_MAX_BYTES, "a staging slot is a range the core reads");
}

void staging_width() {
  const size_t limit = kLoadSlotBytes / sizeof(uint16_t);
  require(quant_row_bytes(limit, "matrix") == kLoadSlotBytes, "a BF16 row fits at the limit");
  flyx_bmodel m;
  flyx_tensor_view view{"matrix", FLYX_DT_BF16, 2, {1, int64_t(limit + 1)}};
  flyx_weight weight{&view};
  flyx_model_desc desc{};
  desc.n_weights = 1;
  desc.weights = &weight;
  WeightLoader loader(&m, desc);
  refuse_room = true;  // an accidental allocation fails before any input could be read
  for (int type : {FLYX_DT_BF16, FLYX_DT_F16, FLYX_DT_F32, FLYX_DT_F64}) {
    view.dtype = type;
    for (auto quant : {DraftQuant::kNvfp4, DraftQuant::kQ8}) {
      for (bool reorder : {false, true}) {
        std::vector<WeightLoader::RowOrder> orders;
        if (reorder) orders.emplace_back([](size_t i) { return i; });
        for (int extra : {1, 64}) {
          view.shape[1] = int64_t(limit + extra);
          bool refused = false;
          try {
            loader.lin_stack_quant({0}, quant, nullptr, orders);
          } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("64 MiB") != std::string::npos;
          }
          require(refused && m.bytes == 0, "wide quantized row refused before output allocation");
        }
      }
    }
  }
  refuse_room = false;
}

// A session's strata scratch keeps log-sum-exps for every row it holds: rows x query heads x half the context in
// binary16.  Inkling-2's 24 heads at 1M positions take 403 MB for FLYX_MAX_ROWS rows, 201 MB for DSpark's widest
// round of 8, so the session holds the widest lowered round's rows (flyx_bmodel::round_rows), not FLYX_MAX_ROWS.
void strata_scratch_rows() {
  flyx_bmodel m;
  auto lse = [&](int rows) {
    flyx_seq s;
    s.dry = true;
    s.cap = 1 << 20;
    s.strata.how = {16, 32, 0, 256};
    strata_scratch(&m, &s, s.strata, rows, 24, 8, 128);
    return s.strata_lse_bytes;
  };
  require(lse(16) == size_t(16) * 24 * 524288 * 2 && lse(8) * 2 == lse(16),
          "strata log-sum-exps sized by the rows the scratch holds");
  require(m.round_rows == 1, "a model with no round lowered holds one row");
}

// The copy ring's chunks (flyx_seq::plan_copy_chunks): each holds every key its splits read for rows at every total a
// launch made at its anchor reaches (kCopyPlanReach), whole 32-key tiles, within the ring's buffers
// (copy_chunk_positions); at the full context no more chunks than asked; at 1M positions a sixteenth of a copy each.
void copy_chunk_plans() {
  for (const int cap : {3000, 20000, 131072, 400000, 1 << 20}) {
    for (const int splits : {64, 32}) {
      for (const int asked : {1, 4, 16, 64}) {
        const int positions = copy_chunk_positions(cap, splits, asked);
        require(positions % 32 == 0 && positions <= strata_positions(cap), "a copy ring buffer of whole tiles");
        const int last = std::max(0, cap - kCopyPlanReach) / 16 * 16;
        for (const int anchor : {0, 16, 4096, 8000, 8064, 8192, cap / 3 / 16 * 16, last, (cap - 17) / 16 * 16}) {
          if (anchor >= cap) continue;
          const flyx_seq::CopyPlan p = flyx_seq::plan_copy_chunks(cap, splits, positions, anchor);
          require(p.n >= 1 && p.n <= splits && p.split[0] == 0 && p.split[p.n] == splits && p.anchor == anchor,
                  "a copy's chunks cover the scan's splits");
          require(anchor != last || p.n <= std::max(1, std::min(asked, splits)), "no more chunks than asked");
          const int t1 = int(std::min<long long>(cap, (long long)anchor + kCopyPlanReach));
          for (int c = 0; c < p.n; ++c) {
            require(p.lo[c] % 32 == 0 && p.hi[c] >= p.lo[c] && (p.hi[c] + 31) / 32 * 32 - p.lo[c] <= positions,
                    "a chunk in a ring buffer");
            for (int t = std::min(cap, anchor + 1); t <= t1; ++t)
              for (int sp = p.split[c]; sp < p.split[c + 1]; ++sp) {
                int ks = 0, ke = 0;
                attn_split_range(t, sp, splits, &ks, &ke);
                require(ks >= ke || (ks >= p.lo[c] && ke <= p.hi[c]), "a chunk holds every key its splits read");
              }
          }
        }
      }
    }
  }
  require(copy_chunk_positions(1 << 20, 64, 16) * 8 < (1 << 20) && copy_chunk_positions(1 << 20, 64, 1) == 1 << 20,
          "at 1M positions a chunk of 16 holds under an eighth of a copy");
}

// A cache in tiers of Inkling-2's shape (8 KV heads of 128, fp8: 2,112 bytes a position with its scales) with a 2-bit
// copy (576 bytes a position: 604 MB at 1M), its first `device_positions` on the GPU, its copy in host memory or there.
KvBuf strata_cache(int cap, int device_positions, bool hosted) {
  KvBuf b;
  b.cap = cap;
  b.nkv = 8;
  b.row = 8 * 128;
  b.vk = b.vv = reinterpret_cast<void*>(uintptr_t(256));
  b.ks_host = b.vs_host = reinterpret_cast<float*>(uintptr_t(256));
  b.device_positions = device_positions;
  b.bits = 2;
  b.words = strata_words(128, 2);
  b.q_group = size_t(b.nkv) * 16 * size_t(b.words) * sizeof(uint32_t);
  b.q_bytes = size_t(strata_positions(cap)) * size_t(b.nkv) * size_t(b.words) * sizeof(uint32_t);
  b.copy_hosted = hosted;
  return b;
}

// A session of 8 such caches at `cap` positions, the first `device_positions` of each on the GPU, the copies of
// `hosted` of them in host memory and the others' codes in the pool (copy_bytes), stagings of 64 MiB.
void strata_session(flyx_seq* s, int cap, int device_positions, int hosted) {
  s->dry = true;
  s->cap = cap;
  s->kv.clear();
  s->copy_bytes = 0;
  s->staging_bytes = size_t(64) << 20;
  for (int i = 0; i < 8; ++i) {
    s->kv.push_back(strata_cache(cap, device_positions, i < hosted));
    if (i >= hosted) s->copy_bytes += 2 * s->kv.back().q_span();
  }
}

// The copy ring a session with copies in host memory makes (copy_ring_geometry), asked for 16 chunks: at 1M positions
// buffers of a sixteenth of a copy, four of them (two layers' worth staged ahead); where a wide round plan is lowered,
// whole copies in two buffers, which every plan reads in one chunk (each copied once for all of a wide round's rows),
// one with one copy in host memory; one buffer without stage_ahead.
void copy_ring_shapes() {
  const int cap = (1 << 20) + 64;
  BackendOptions chunks;
  chunks.strata_copy_chunks = 16;
  flyx_bmodel m(chunks);
  flyx_seq s;
  strata_session(&s, cap, 0, 4);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 16 && s.copy_ring == 4 && s.copy_chunk_positions == copy_chunk_positions(cap, 64, 16) &&
              s.copy_chunk_positions * 8 < cap,
          "a copy ring of chunks at 1M positions");
  strata_session(&s, cap, 700000, 4);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 16 && s.copy_ring == 4, "16 chunks asked for: chunks whatever the layout");
  m.wide_round = true;
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 1 && s.copy_ring == 2 && s.copy_chunk_positions == strata_positions(cap),
          "a model with a wide round: whole copies in the ring");
  for (const int anchor : {0, 4096, cap / 2 / 16 * 16, (cap - 17) / 16 * 16})
    require(flyx_seq::plan_copy_chunks(cap, 64, s.copy_chunk_positions, anchor).n == 1,
            "a whole copy read in one chunk at every anchor");
  strata_session(&s, cap, 0, 1);
  copy_ring_geometry(&m, &s);
  require(s.copy_ring == 1, "whole copies, one in host memory: one buffer");
  BackendOptions unstaged = chunks;
  unstaged.kernels.stage_ahead = false;
  flyx_bmodel n(unstaged);
  n.wide_round = true;
  strata_session(&s, cap, 0, 4);
  copy_ring_geometry(&n, &s);
  require(s.copy_ring == 1, "without stage_ahead one buffer, copied by the attention's stream");
  n.wide_round = false;
  copy_ring_geometry(&n, &s);
  require(s.copy_chunks_cap == 16 && s.copy_ring == 1, "chunks without stage_ahead: one buffer");
  require(copy_chunk_positions(1 << 20, 32, 64) == copy_chunk_positions(1 << 20, 32, 32),
          "no more chunks than the scan's splits");
}

// strata_copy_chunks=0 (the default): the ring only where it is what keeps copies on the GPU (copy_ring_buys).  At 1M
// positions with 4 of 8 copies in host memory and 12,288 positions on the GPU (an RTX 5070 Ti's, 207 MB of them), the
// ring's 4 buffers take 1.05 GB less than whole copies' 2 and the GPU's positions less than a copy (604 MB): chunks.
// With 65,536 positions there (1.11 GB), the count asked for: whole copies, as many buffers as copies in host memory.
// Whole copies where the ring takes no less (at 32K positions its buffers hold a copy's every position twice).
void copy_ring_auto() {
  const size_t mb = 1000 * 1000;
  require(copy_ring_buys(207 * mb, 1050 * mb, 604 * mb) && !copy_ring_buys(604 * mb, 1050 * mb, 604 * mb) &&
              !copy_ring_buys(500 * mb, 400 * mb, 604 * mb) && !copy_ring_buys(0, 0, 604 * mb),
          "the ring where the GPU's positions take less than a copy and than whole copies' buffers past its own");
  const CopyRingTiming timing{57e6, 0.006, 0.85};
  require(!copy_ring_buys(0, 130 * mb, 75 * mb, 2, 8, 16, true, timing) &&
              copy_ring_buys(0, 130 * mb, 75 * mb, 2, 8, 16, false, timing),
          "on the same layout, whole copies win when stage-ahead overlaps their DMA");
  require(copy_ring_buys(0, 130 * mb, 75 * mb, 2, 8, 16, false, timing) &&
              !copy_ring_buys(0, 130 * mb, 75 * mb, 2, 8, 16, false, {57e6, 0.030, 0}),
          "copy-node overhead can outweigh the saved DMA even without stage-ahead");
  require(wddm_budget_reserve(1200 * mb, 1800 * mb, 900 * mb, 256 * mb) == 300 * mb &&
              wddm_budget_reserve(1200 * mb, 2400 * mb, 900 * mb, 256 * mb) == 256 * mb &&
              wddm_budget_reserve(1200 * mb, 2000 * mb, 900 * mb, 256 * mb) == 256 * mb &&
              wddm_budget_reserve(1200 * mb, 0, 900 * mb, 256 * mb) == 2100 * mb &&
              wddm_budget_reserve(1200 * mb, 900 * mb, 1000 * mb, 256 * mb) == 1300 * mb,
          "WDDM reserve takes max(allocator_floor, unbudgeted + overcommit) without double-counting");
  // Overcommitted below DXGI budget: 100 MB budget left (unbudgeted 1100 MB) leaves 100 MB usable; when DXGI is
  // overcommitted by 100 MB (used=1000, budget=900), free - reserve = -100 MB, so releasing 500 backed MB yields 400 MB.
  require(wddm_budget_reserve(1200 * mb, 1000 * mb, 900 * mb, 256 * mb) == 1100 * mb &&
              wddm_budget_reserve(1700 * mb, 1000 * mb, 400 * mb, 256 * mb) == 1100 * mb,
          "a reserve tracks DXGI unbudgeted + overcommit deficit without stacking allocator_floor on DXGI available");
  require(pool_owned(10 * mb, 64 * mb, 0, 2 << 20) == 64 * mb && pool_owned(100 * mb, 64 * mb, 0, 1) == 100 * mb &&
              pool_owned(100 * mb, 64 * mb, 20 * mb, 1) == 80 * mb &&
              pool_owned(100 * mb, 64 * mb, 50 * mb, 1) == 64 * mb,
          "a pool's own bytes past its stagings and the prefill slab it overlays");
  const int cap = (1 << 20) + 64;
  flyx_bmodel m;
  flyx_seq s;
  strata_session(&s, cap, 12288, 4);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == kCopyChunksAuto && s.copy_ring == 4, "1M positions, 12,288 on the GPU: the ring");
  strata_session(&s, cap, 0, 8);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == kCopyChunksAuto, "every copy in host memory, no position on the GPU: the ring");
  strata_session(&s, cap, 65536, 4);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 1 && s.copy_ring == 2 && s.copy_chunk_positions == strata_positions(cap),
          "1M positions, 65,536 on the GPU: whole copies");
  strata_session(&s, cap, 700000, 1);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 1 && s.copy_ring == 1, "one copy in host memory, whole: one buffer");
  strata_session(&s, 32768, 0, 8);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 1 && s.copy_ring == 2,
          "32K positions: the ring's 4 buffers of 16,384 take what 2 whole copies do, whole copies");
}

// The room a session's graphs keep for a copy in host memory read through the ring (graph_keep), past what the plan
// was counted at: 2 kernels a chunk past the first and, staged ahead, 2 branches a chunk (the graph's first 128 KiB,
// each other 6 KiB); a stage kernel a chunk more without DMA; its DMA's copies from host memory nothing.
void graph_room_hosted() {
  // The room for a session of 8 copies, `host` of them in host memory, on a model of `options` with one counted plan.
  auto keep = [](BackendOptions options, int cc, int host) {
    options.graphs = true;
    flyx_bmodel m(options);
    m.graph_prices = graph_prices(cc);
    flyx_plan round{};
    plan_lowered(&m, &round);
    plan_counted(&m, &round, size_t(1) << 20);
    flyx_seq s;
    s.dry = true;
    s.m = &m;
    s.kv_method = FLYX_KV_STRATA;
    s.copies = 8;
    s.copy_chunks_cap = 16;
    s.copy_host = host;
    const size_t bytes = graph_keep(s);
    forget_graphs(&m, &round);
    return bytes;
  };
  const BackendOptions staged;
  for (int cc : {86, 120}) {
    const size_t resident = keep(staged, cc, 0), kernel = graph_prices(cc).kernel;
    require(resident == (size_t(1) << 20) + (kGraphHeadNodes + kStrataNodes * 8) * kernel,
            "copies on the GPU: the plan's count, other heads and the copies' scans");
    const size_t forks = 2 * 8 * 16;
    const size_t hosted = keep(staged, cc, 8);
    require(hosted - resident == 2 * 8 * 15 * kernel + kGraphForkBytes + (forks - 1) * kGraphForkMoreBytes,
            "8 copies in host memory, 16 chunks each: their scans and copies, and their branches");
    BackendOptions no_dma = staged;
    no_dma.stage_dma = false;
    require(keep(no_dma, cc, 8) - hosted == 8 * 16 * kernel, "without DMA a stage kernel a chunk");
    BackendOptions unstaged = staged;
    unstaged.stage_dma = true;
    unstaged.kernels.stage_ahead = false;
    require(hosted - keep(unstaged, cc, 8) == kGraphForkBytes + (forks - 1) * kGraphForkMoreBytes,
            "nothing staged ahead: no branches");
  }
  // sm_8x (cc < 90) prices graph nodes ~3.3x higher than sm_90+; verify graph_room reflects the wider sm_8x reserve
  // so Blackwell-only CI still guards cc < 90 round-graph sizing.
  const GraphPrices sm8x = graph_prices(86), sm90 = graph_prices(120);
  require(sm8x.kernel > 3 * sm90.kernel && sm8x.copy > 3 * sm90.copy,
          "sm_8x graph node prices exceed 3x sm_90+ prices");
  auto room_for_kernels = [](int cc, size_t n_kernels) {
    BackendOptions options;
    options.graphs = true;
    flyx_bmodel m(options);
    m.graph_prices = graph_prices(cc);
    flyx_plan round{};
    plan_lowered(&m, &round);
    plan_counted(&m, &round, kGraphBytes + n_kernels * m.graph_prices.kernel);
    flyx_seq s;
    s.dry = true;
    s.m = &m;
    const size_t room = graph_room(s);
    forget_graphs(&m, &round);
    return room;
  };
  // 200 kernel nodes: under 2 MiB on sm_120, well over 2 MiB on sm_8x (catches cc < 90 graph room assumptions).
  const size_t room86 = room_for_kernels(86, 200), room120 = room_for_kernels(120, 200);
  require(room120 < (size_t(2) << 20) && room86 > (size_t(2) << 20) && room86 > 2 * room120,
          "sm_8x round-graph room exceeds 2 MiB where sm_90+ stays below it");
}

// estimate_load() wide_rows sizing for NVFP4 models: explicit free_vram honors the 24 GB post-weight threshold across
// 16/24/32/80 GB budgets, and free_vram == 0 (unknown) mirrors open_model()'s live GPU memory minus weights.
void estimate_load_wide_rows() {
  constexpr int H = 2048, I = 8192, V = 1024;
  const flyx_tensor_view nvfp4{"nvfp4", FLYX_DT_NVFP4, 2, {H, H}, nullptr, size_t(H) * (H / 2), nullptr, 0, nullptr};
  const flyx_tensor_view scale{"scale", FLYX_DT_U8, 2, {H, H / 16}, nullptr, size_t(H) * (H / 16), nullptr, 0, nullptr};
  const flyx_weight weights[] = {{&nvfp4, &scale, nullptr, 0, 0}};
  flyx_block blocks[1]{};
  blocks[0].kind = FLYX_BLOCK_MLP;
  blocks[0].mlp.hidden = H;
  blocks[0].mlp.inter = I;
  blocks[0].mlp.gate = blocks[0].mlp.up = blocks[0].mlp.down = 0;
  flyx_model_desc desc{};
  desc.hidden = H;
  desc.vocab = V;
  desc.weights = weights;
  desc.n_weights = 1;
  desc.blocks = blocks;
  desc.n_blocks = 1;

  flyx_open_options opts{};
  opts.max_ctx = 4096;
  opts.options = "wide=0";
  flyx_load_estimate narrow{};
  require(estimate_load(&desc, &opts, 0, 0, &narrow) == 0 && narrow.session_bytes > 0,
          "NVFP4 wide=0 estimate sizes narrow session");
  opts.options = "wide=1";
  flyx_load_estimate wide{};
  require(estimate_load(&desc, &opts, 0, 0, &wide) == 0 && wide.session_bytes > narrow.session_bytes,
          "NVFP4 wide=1 estimate sizes wider session than wide=0");

  opts.options = "";
  constexpr uint64_t k24GB = uint64_t(24) * 1000000000;
  for (uint64_t tight : {uint64_t(1), uint64_t(16) * 1000000000, k24GB}) {
    flyx_load_estimate est{};
    require(estimate_load(&desc, &opts, tight, tight, &est) == 0 && est.session_bytes == narrow.session_bytes,
            "explicit free_vram leaving < 24 GB after weights picks narrow wide_rows");
  }
  for (uint64_t roomy : {k24GB + narrow.weights_bytes, uint64_t(32) * 1000000000, uint64_t(80) * 1000000000}) {
    flyx_load_estimate est{};
    require(estimate_load(&desc, &opts, roomy, roomy, &est) == 0 && est.session_bytes == wide.session_bytes,
            "explicit free_vram leaving >= 24 GB after weights picks wide wide_rows");
  }
  size_t live_free = 0, live_total = 0;
  const bool have_live = gpu_memory(&live_free, &live_total);
  const bool live_roomy = have_live && live_free - std::min<uint64_t>(live_free, narrow.weights_bytes) >= k24GB;
  flyx_load_estimate unknown{};
  require(estimate_load(&desc, &opts, 0, 0, &unknown) == 0 &&
              unknown.session_bytes == (live_roomy ? wide.session_bytes : narrow.session_bytes),
          "free_vram == 0 mirrors live GPU free memory minus weights for wide_rows");
}

// A graph's copies priced by where they copy (graph_size): between device buffers GraphPrices::copy, to or from
// page-locked host memory nothing (by their kind, or by the pointer where the kind is cudaMemcpyDefault).
void graph_host_copies() {
  constexpr size_t kBytes = 4096;
  void *device = nullptr, *host = nullptr;
  CK(cudaMalloc(&device, 2 * kBytes));
  CK(cudaHostAlloc(&host, kBytes, cudaHostAllocMapped));
  cudaStream_t st = nullptr;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  CK(cudaMemcpyAsync(device, host, kBytes, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(host, device, kBytes, cudaMemcpyDeviceToHost, st));
  CK(cudaMemcpyAsync(device, host, kBytes, cudaMemcpyDefault, st));
  CK(cudaMemcpyAsync(static_cast<char*>(device) + kBytes, device, kBytes, cudaMemcpyDeviceToDevice, st));
  cudaGraph_t g = nullptr;
  CK(cudaStreamEndCapture(st, &g));
  const GraphPrices price = graph_prices(120);
  const GraphSize size = graph_size(g, price);
  require(size.copies == 4 && size.host_copies == 3 && size.bytes == kGraphBytes + price.copy,
          "copies to and from host memory priced at nothing, one between device buffers at its price");
  CK(cudaGraphDestroy(g));
  CK(cudaStreamDestroy(st));
  CK(cudaFreeHost(host));
  CK(cudaFree(device));
}

template <class T>
bool on_device(const T* ptr, const std::vector<T>& expected) {
  std::vector<T> actual(expected.size());
  CK(cudaMemcpy(actual.data(), ptr, actual.size() * sizeof(T), cudaMemcpyDeviceToHost));
  return actual == expected;
}

void quantized_bytes(DraftQuant quant) {
  constexpr int rows = 3, cols = 64;
  std::vector<float> values(rows * cols);
  for (int i = 0; i < rows * cols; ++i) values[i] = float(i % 31 - 15) * float(i / cols + 1);
  flyx_tensor_view view{"matrix", FLYX_DT_F32, 2, {rows, cols}, values.data(), values.size() * sizeof(float)};
  flyx_weight weight{&view};
  flyx_model_desc desc{};
  desc.n_weights = 1;
  desc.weights = &weight;
  flyx_bmodel m;
  WeightLoader loader(&m, desc);
  const auto reverse = [](size_t r) { return rows - 1 - r; };
  const Lin lin = loader.lin_stack_quant({0}, quant, nullptr, {reverse});
  loader.finish();
  if (quant == DraftQuant::kQ8) {
    std::vector<uint8_t> payload(rows * cols);
    std::vector<uint16_t> scales(rows * cols / 32);
    for (int r = 0; r < rows; ++r)
      ops::quantize_row_q8_0(values.data() + reverse(r) * cols, cols, cols, payload.data() + r * cols,
                             scales.data() + r * cols / 32);
    require(on_device(lin.blk.at(0).data, payload) && on_device(lin.blk[0].scales, scales), "Q8 loader planes");
  } else {
    std::vector<uint8_t> payload(rows * cols / 2), scales(rows * cols / 16);
    std::vector<float> rs(rows);
    for (int r = 0; r < rows; ++r)
      ops::quantize_row_nvfp4(values.data() + reverse(r) * cols, cols, cols, payload.data() + r * cols / 2,
                              scales.data() + r * cols / 16, rs.data() + r);
    require(on_device(lin.q, payload) && on_device(lin.s, scales) && on_device(lin.rs, rs), "NVFP4 loader planes");
  }
}

void vision_estimates() {
  struct VmmFallbackGuard {
    ~VmmFallbackGuard() { vmm_fallback_for_test(false); }
  } guard;
  const uint64_t piece = weight_arena_piece();
  auto packed = [&](uint64_t n) { return n && piece ? (n + piece - 1) / piece * piece : n; };
  flyx_tensor_view view{"vision", FLYX_DT_F32, 2, {3, 64}};
  flyx_weight weight{&view};
  flyx_block block{};
  block.kind = FLYX_BLOCK_VISION_MERGE;
  block.vision_merge.fc1 = 0;
  block.vision_merge.fc2 = block.vision_merge.fc1_b = block.vision_merge.fc2_b = -1;
  block.vision_merge.norm.w = block.vision_merge.norm.b = -1;
  flyx_model_desc desc{};
  desc.weights = &weight;
  desc.n_weights = 1;
  desc.blocks = &block;
  desc.n_blocks = 1;
  flyx_open_options opts{};
  opts.vision_device = FLYX_VISION_DEV_GPU;
  for (int cols : {64, 65}) {
    view.shape[1] = cols;
    view.nbytes = 3 * cols * sizeof(float);
    for (int quant : {FLYX_VISION_QUANT_Q8, FLYX_VISION_QUANT_NVFP4}) {
      opts.vision_quant = quant;
      const size_t row = quant == FLYX_VISION_QUANT_Q8 ? (cols == 64 ? 68 : 102) : (cols == 64 ? 40 : 76);
      flyx_load_estimate e{};
      vmm_fallback_for_test(true);
      require(estimate_load(&desc, &opts, 0, 0, &e) == 0 && e.weights_bytes == 3 * row,
              "F32 vision projection exact padded bytes (no arena)");
      vmm_fallback_for_test(false);
      require(estimate_load(&desc, &opts, 0, 0, &e) == 0 && e.weights_bytes == packed(3 * row),
              "F32 vision projection arena-rounded bytes");
    }
  }
  // A separate Q/K/V stack containing float and file blocks is quantized as a whole.
  view.shape[1] = 64;
  view.nbytes = 3 * 64 * sizeof(float);
  auto q4 = view;
  q4.dtype = FLYX_DT_GGML_Q4_0;
  q4.nbytes = 3 * 2 * 18;
  flyx_weight qkv[3] = {{&q4}, {&view}, {&view}};
  block = {};
  block.kind = FLYX_BLOCK_VIT_ATTN;
  block.vit_attn.qkv = block.vit_attn.o = -1;
  block.vit_attn.q = 0;
  block.vit_attn.k = 1;
  block.vit_attn.v = 2;
  desc.weights = qkv;
  desc.n_weights = 3;
  opts.vision_quant = FLYX_VISION_QUANT_Q8;
  flyx_load_estimate e{};
  vmm_fallback_for_test(true);
  require(estimate_load(&desc, &opts, 0, 0, &e) == 0 && e.weights_bytes == 9 * 68,
          "mixed-format Q/K/V estimate uses the upload format of the stack");
  vmm_fallback_for_test(false);
  require(estimate_load(&desc, &opts, 0, 0, &e) == 0 && e.weights_bytes == packed(9 * 68),
          "mixed-format Q/K/V arena-rounded estimate");
}

// A table whose rows a pass gathers by token (an embedding's, Gemma 4's per-layer inputs') is counted where bind()
// puts it: in host memory under embed=host (and auto without the room) unless a head reads it, else on the GPU.
void token_table_estimates() {
  const uint64_t piece = weight_arena_piece();
  auto packed = [&](uint64_t n) { return n && piece ? (n + piece - 1) / piece * piece : n; };
  const flyx_tensor_view table{"table", FLYX_DT_BF16, 2, {8, 64}, nullptr, 8 * 64 * 2};
  const flyx_weight weights[] = {{&table}, {&table}};
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed.table = 0;
  blocks[1].kind = FLYX_BLOCK_PER_LAYER_INPUT;
  blocks[1].per_layer_input.table = 1;
  blocks[2].kind = FLYX_BLOCK_HEAD;  // tied to the embedding, from n_blocks 3
  blocks[2].head.w = 0;
  flyx_model_desc desc{};
  desc.blocks = blocks;
  desc.n_blocks = 2;
  desc.weights = weights;
  desc.n_weights = 2;
  flyx_open_options opts{};
  flyx_load_estimate est{};
  const uint64_t bytes = 8 * 64 * 2;
  for (const char* embed : {"embed=host", "embed=auto"}) {  // auto: host, no 32 GB to spare (free_vram 0)
    opts.options = embed;
    require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.weights_bytes == 0,
            "the embedding and the per-layer input table in host memory");
  }
  opts.options = "embed=gpu";
  require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.weights_bytes == packed(2 * bytes),
          "both tables on the GPU");
  desc.n_blocks = 3;
  opts.options = "embed=host";
  require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.weights_bytes == packed(bytes),
          "an embedding a head reads on the GPU under embed=host");
}

// A text model loaded with its vision encoder keeps the session and pass sizing it has without one: the encoder's
// blocks hold no session state, and passes add the multimodal staging carve_prefill_rows reserves beside them (a
// row's embedding, token and 3-D positions).  Unsized, the estimate fell back to its runtime floor and a 16 GB load
// of Qwen4-35B-A3B with MTP opened short and loaded again.
void vision_session_estimates() {
  constexpr int H = 256, I = 512, V = 64;
  const flyx_tensor_view gate{"gate", FLYX_DT_BF16, 2, {I, H}, nullptr, size_t(I) * H * 2, nullptr, 0, nullptr};
  const flyx_tensor_view down{"down", FLYX_DT_BF16, 2, {H, I}, nullptr, size_t(H) * I * 2, nullptr, 0, nullptr};
  const flyx_weight weights[] = {{&gate}, {&gate}, {&down}};
  flyx_block blocks[2]{};
  blocks[0].kind = FLYX_BLOCK_MLP;
  blocks[0].mlp.hidden = H;
  blocks[0].mlp.inter = I;
  blocks[0].mlp.gate = 0;
  blocks[0].mlp.up = 1;
  blocks[0].mlp.down = 2;
  blocks[1].kind = FLYX_BLOCK_VISION_STEM;
  flyx_vision_stem_block& stem = blocks[1].vision_stem;
  stem.in_dim = stem.hidden = H;
  stem.patch_w = stem.patch_w2 = stem.patch_b = stem.pos_w = stem.cls_token = stem.cls_position = -1;
  stem.pre_norm.w = stem.pre_norm.b = -1;
  flyx_model_desc desc{};
  desc.hidden = H;
  desc.vocab = V;
  desc.weights = weights;
  desc.n_weights = 3;
  desc.blocks = blocks;
  flyx_open_options opts{};
  opts.max_ctx = 1024;
  flyx_load_estimate text{}, vision{};
  desc.n_blocks = 1;
  require(estimate_load(&desc, &opts, 0, 0, &text) == 0 && text.session_bytes > 0 && text.prefill_row_bytes > 0,
          "a text model's estimate sizes its session and passes");
  desc.n_blocks = 2;
  require(estimate_load(&desc, &opts, 0, 0, &vision) == 0, "estimate with a vision encoder");
  require(vision.session_bytes == text.session_bytes && vision.session_row_bytes == text.session_row_bytes,
          "a vision encoder leaves the session's estimate as the text model's");
  constexpr uint64_t staging_row = uint64_t(H) * sizeof(float) + sizeof(int32_t) + 6 * sizeof(int32_t);
  require(vision.prefill_row_bytes == text.prefill_row_bytes + staging_row &&
              vision.prefill_fixed_bytes == text.prefill_fixed_bytes,
          "a vision encoder's passes add the multimodal staging a row");
}

// Three distinct floating projections: the target's MLP, DSpine's fc and a co-loaded DSpark layer's q.
// The K/V a position the estimate counts (target_kv_bytes_per_position, which places FLYX_KV_AUTO's switch): the
// target's full-attention caches, FP8 with their scales or binary16; not a sliding window's ring (Inkling-2's 40
// window visits: fixed state once the context passes the window), nor a drafter's cache.
void kv_estimates() {
  flyx_state st[4]{};
  st[0].kind = FLYX_STATE_KV, st[0].layers = 1, st[0].n_kv = 8, st[0].head_dim = 128;
  st[1] = st[0], st[1].window = 1024;
  st[2] = st[0], st[2].draft = 1;
  st[3].kind = FLYX_STATE_SHORTCONV, st[3].conv = 4, st[3].channels = 64;
  flyx_model_desc desc{};
  desc.n_states = 4;
  desc.states = st;
  flyx_open_options opts{};
  opts.kv_fp8 = 1;
  flyx_load_estimate e{};
  require(estimate_load(&desc, &opts, 0, 0, &e) == 0 && e.target_kv_bytes_per_position == 2 * 8 * (128 + 4) &&
              e.window_kv_bytes_per_position == 2 * 8 * (128 + 4),
          "FP8 K/V a position: the full-attention cache's codes and scales, the sliding window's apart, no drafter's");
  opts.kv_fp8 = 0;
  require(estimate_load(&desc, &opts, 0, 0, &e) == 0 && e.target_kv_bytes_per_position == 2 * 8 * 128 * 2 &&
              e.window_kv_bytes_per_position == 2 * 8 * 128 * 2,
          "binary16 K/V a position: the full-attention cache's, the sliding window's apart");
}

// The low-bit copy's layout core prices (plan::copy_words, copy_position_bytes) is the one sessions
// allocate (strata_words: K's and V's codes of each KV head, kq and vq; and a binary16 pair of each, kqs and vqs).
void copy_layout() {
  for (int hd : {32, 64, 128, 256})
    for (int bits : {2, 3, 4}) {
      const std::string at = "head dim " + std::to_string(hd) + ", " + std::to_string(bits) + " bits";
      require(flyx::plan::copy_words(hd, bits) == strata_words(hd, bits), ("copy words, " + at).c_str());
      flyx_state st[2]{};
      st[0].kind = st[1].kind = FLYX_STATE_KV;
      st[0].layers = st[1].layers = 1;
      st[0].n_kv = st[1].n_kv = 2;
      st[0].head_dim = st[1].head_dim = hd;
      flyx_model_desc desc{};
      desc.n_states = 2;
      desc.states = st;
      const uint64_t layer = 2 * (2 * uint64_t(strata_words(hd, bits)) * sizeof(uint32_t) + 2 * sizeof(__half2));
      require(flyx::plan::copy_position_bytes(desc, bits) == layer, ("a copy's bytes a position, " + at).c_str());
    }
}

void companion_estimates() {
  const uint64_t piece = weight_arena_piece();
  auto packed = [&](uint64_t n) { return n && piece ? (n + piece - 1) / piece * piece : n; };
  const flyx_tensor_view matrix{"matrix", FLYX_DT_BF16, 2, {3, 64}, nullptr, 3 * 128};
  const flyx_weight weights[] = {{}, {&matrix}, {&matrix}, {&matrix}};
  flyx_block blocks[4]{};
  blocks[0].kind = FLYX_BLOCK_MLP;
  blocks[0].mlp.gate = blocks[0].mlp.up = blocks[0].mlp.down = 1;
  blocks[1].kind = FLYX_BLOCK_DSPINE;
  auto& spine = blocks[1].dspine;
  spine.fc = 2;
  spine.hidden = 64;
  spine.rank = 16;
  spine.layers = 3;
  spine.head_dim = 32;
  blocks[2].kind = FLYX_BLOCK_DSPARK;
  blocks[3].kind = FLYX_BLOCK_DSPARK_LAYER;
  blocks[3].dspark_layer.q = 3;
  flyx_model_desc desc{};
  desc.blocks = blocks;
  desc.n_blocks = 4;
  desc.weights = weights;
  desc.n_weights = 4;
  flyx_open_options opts{};
  flyx_load_estimate est{};
  const size_t copies = 2 * spine.hidden * spine.rank + 4 * spine.layers * spine.head_dim;
  const size_t bf16 = 3 * 128, nvfp4 = 3 * 40;
  require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.draft_weights_bytes == nvfp4 + bf16 + copies &&
              est.weights_bytes == packed(bf16 + est.draft_weights_bytes) && est.draft_compact_savings == bf16 - nvfp4,
          "AUTO beside a float target: DSpine in NVFP4 and DSpark in BF16, including DSpine's fixed copies");
  opts.draft_weights = FLYX_DRAFT_WEIGHTS_NVFP4;
  require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.draft_weights_bytes == 2 * nvfp4 + copies &&
              est.draft_compact_savings == 0,
          "explicit NVFP4 applies to both companions");

  blocks[0] = {};
  blocks[0].kind = FLYX_BLOCK_EAGLE4;
  auto& eagle = blocks[0].eagle4;
  eagle.head = 1;
  eagle.cand_down = 2;
  eagle.cand_up = 3;
  desc.n_blocks = 1;
  for (auto mode : {FLYX_DRAFT_WEIGHTS_AUTO, FLYX_DRAFT_WEIGHTS_NVFP4}) {
    opts.draft_weights = mode;
    require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.draft_weights_bytes == 3 * bf16 &&
                est.draft_compact_savings == 0, "EAGLE-4 heads stay BF16 in both load estimates");
  }
}

// Gemma 4's assistant counted as the drafter bind() binds: its layers' linears and projections at MTP's precision
// (NVFP4 under auto, a wide one's), its own head, clusters and token order as stored, its layers' norms beside them.
struct AssistantDesc {
  flyx_tensor_view matrix{"matrix", FLYX_DT_BF16, 2, {3, 64}, nullptr, 3 * 128};
  flyx_tensor_view vec{"vec", FLYX_DT_F32, 1, {64}, nullptr, 64 * 4};
  flyx_tensor_view scalar{"scalar", FLYX_DT_F32, 1, {1}, nullptr, 4};
  flyx_tensor_view order{"order", FLYX_DT_I32, 1, {8}, nullptr, 8 * 4};
  // 0: none (what a field left 0 names); 1..7 the linears, 8 the head, 9 the centroids, 10 the token order, 11..13
  // the norms and the layer scalar
  flyx_weight weights[14] = {{},        {&matrix}, {&matrix}, {&matrix}, {&matrix}, {&matrix}, {&matrix},
                             {&matrix}, {&matrix}, {&matrix}, {&order},  {&vec},    {&vec},    {&scalar}};
  flyx_block blocks[4]{};
  flyx_model_desc desc{};
  static constexpr uint64_t kLinears = 7, kBf16 = 3 * 128, kNvfp4 = 3 * 40, kQ8 = 3 * 64 + 3 * 2 * 2;
  static constexpr uint64_t kFixed = 3 * 128 + 3 * 128 + 8 * 4 + 64 * 4 + 64 * 4 + 4;  // head, centroids, order, ...

  AssistantDesc() {
    flyx_attn_block& a = blocks[0].attn;  // its layer: q only (the target's K/V), o, its norm, its norm after o
    blocks[0].kind = FLYX_BLOCK_ATTN;
    a.kv_shared = 1;
    a.q = 1, a.o = 2, a.k = a.v = -1;
    a.norm.w = 11, a.q_norm.w = a.k_norm.w = -1;
    a.has_post_norm = 1, a.post_norm.w = 12;
    flyx_mlp_block& f = blocks[1].mlp;
    blocks[1].kind = FLYX_BLOCK_MLP;
    f.gate = 3, f.up = 4, f.down = 5;
    f.norm.w = -1;
    f.has_out_scale = 1, f.out_scale = 13;
    blocks[2].kind = FLYX_BLOCK_HEAD;  // its own
    blocks[2].head.w = 8;
    blocks[2].head.norm.w = -1;
    flyx_kv_shared_mtp_block& g = blocks[3].kv_shared_mtp;
    blocks[3].kind = FLYX_BLOCK_KV_SHARED_MTP;
    g.hidden = 1024;  // a wide one's
    g.first_layer = 0, g.layers = 1;
    g.head = 2, g.target_head = -1, g.embed = -1;
    g.pre_proj = 6, g.post_proj = 7;
    g.centroids = 9, g.token_order = 10;
    desc.blocks = blocks;
    desc.n_blocks = 4;
    desc.weights = weights;
    desc.n_weights = 14;
  }
  // its draft weights' bytes as estimated under draft_weights (the open options') and their savings in NVFP4
  std::pair<uint64_t, uint64_t> estimate(int32_t draft_weights) {
    flyx_open_options opts{};
    opts.draft_weights = draft_weights;
    flyx_load_estimate est{};
    const uint64_t piece = weight_arena_piece();  // the estimate's weights in whole pieces of the arena
    require(estimate_load(&desc, &opts, 0, 0, &est) == 0 &&
                est.weights_bytes == (piece ? (est.draft_weights_bytes + piece - 1) / piece * piece
                                            : est.draft_weights_bytes),
            "the assistant's weights, all a drafter's");
    return {est.draft_weights_bytes, est.draft_compact_savings};
  }
};

void assistant_estimates() {
  AssistantDesc a;
  using A = AssistantDesc;
  const auto nvfp4 = std::make_pair(A::kLinears * A::kNvfp4 + A::kFixed, uint64_t(0));
  require(a.estimate(FLYX_DRAFT_WEIGHTS_AUTO) == nvfp4, "a wide assistant's linears in NVFP4 under auto");
  const auto stored = std::make_pair(A::kLinears * A::kBf16 + A::kFixed, A::kLinears * (A::kBf16 - A::kNvfp4));
  require(a.estimate(FLYX_DRAFT_WEIGHTS_EXACT) == stored, "the assistant's linears as stored under exact");
  // Under auto a narrow one (512 wide or less: E2B's and E4B's, 256) keeps them as stored; its block's request
  // (float_weights) decides over its width, an explicit draft_weights over both.
  flyx_kv_shared_mtp_block& g = a.blocks[3].kv_shared_mtp;
  for (const int narrow : {256, 512}) {
    g.hidden = narrow;
    require(a.estimate(FLYX_DRAFT_WEIGHTS_AUTO) == stored, "a narrow assistant's linears as stored under auto");
    require(a.estimate(FLYX_DRAFT_WEIGHTS_NVFP4) == nvfp4, "an explicit nvfp4 over its width");
  }
  g.float_weights = FLYX_DRAFT_WEIGHTS_NVFP4;
  require(a.estimate(FLYX_DRAFT_WEIGHTS_AUTO) == nvfp4, "a narrow assistant asking for NVFP4");
  g.hidden = 1024;
  g.float_weights = FLYX_DRAFT_WEIGHTS_EXACT;
  require(a.estimate(FLYX_DRAFT_WEIGHTS_AUTO) == stored, "a wide assistant asking for its linears as stored");
  require(a.estimate(FLYX_DRAFT_WEIGHTS_NVFP4) == nvfp4, "an explicit nvfp4 over its request");
  require(a.estimate(FLYX_DRAFT_WEIGHTS_Q8).first == A::kLinears * A::kQ8 + A::kFixed, "an explicit q8 over it");
  g.float_weights = FLYX_DRAFT_WEIGHTS_Q8;
  require(a.estimate(FLYX_DRAFT_WEIGHTS_AUTO).first == A::kLinears * A::kQ8 + A::kFixed,
          "an assistant asking for Q8_0");
  require(a.estimate(FLYX_DRAFT_WEIGHTS_EXACT) == stored, "an explicit exact over it");
}

// Dense layers the GPU streams give up their pinned host copy (pageable, through a pinned ring) before cold experts
// leave their mapped pages for the CPU path's arithmetic: a pinned budget that holds the expert pages beside the ring
// keeps the mapped path.
void dense_stream_before_cpu_path() {
  constexpr int experts = 32, layers = 4, h = 256, inter = 4 * h;
  std::vector<uint16_t> data(size_t(experts) * 2 * h * h);
  flyx_tensor_view gate{"gate", FLYX_DT_BF16, 3, {experts, 2 * h, h}, data.data(), data.size() * 2};
  flyx_tensor_view down{"down", FLYX_DT_BF16, 3, {experts, h, h}, data.data(), data.size()};
  flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {experts, h}, data.data(), experts * h * 2};
  flyx_tensor_view square{"square", FLYX_DT_BF16, 2, {h, h}, data.data(), h * h * 2};
  flyx_tensor_view wide{"wide", FLYX_DT_BF16, 2, {inter, h}, data.data(), inter * h * 2};
  flyx_tensor_view narrow{"narrow", FLYX_DT_BF16, 2, {h, inter}, data.data(), inter * h * 2};
  std::vector<flyx_weight> weights{{&router}};
  auto add = [&](flyx_tensor_view* t) {
    weights.push_back({t});
    return int(weights.size()) - 1;
  };
  std::vector<flyx_block> blocks;
  for (int l = 0; l < layers; ++l) {
    flyx_block a{};
    a.kind = FLYX_BLOCK_ATTN;
    a.attn.q = add(&square);
    a.attn.k = add(&square);
    a.attn.v = add(&square);
    a.attn.o = add(&square);
    a.attn.hidden = a.attn.head_dim = h;
    a.attn.n_heads = a.attn.n_kv = 1;
    a.attn.q_b = a.attn.k_b = a.attn.v_b = a.attn.o_b = a.attn.sinks = -1;
    blocks.push_back(a);
    flyx_block f{};
    f.kind = FLYX_BLOCK_MLP;
    f.mlp.gate = add(&wide);
    f.mlp.up = add(&wide);
    f.mlp.down = add(&narrow);
    f.mlp.hidden = h;
    f.mlp.inter = inter;
    blocks.push_back(f);
    flyx_block e{};
    e.kind = FLYX_BLOCK_MOE;
    auto& b = e.moe;
    b.hidden = b.inter = h;
    b.n_experts = experts;
    b.top_k = 4;
    b.router_bias = -1;
    b.post_conv = b.res_query = b.sconv = -1;
    b.gate_b = b.up_b = b.down_b = b.router_logit_b = -1;
    b.gate_up = add(&gate);
    b.down = add(&down);
    blocks.push_back(e);
  }
  flyx_model_desc desc{};
  desc.blocks = blocks.data();
  desc.n_blocks = int(blocks.size());
  desc.weights = weights.data();
  desc.n_weights = int(weights.size());
  BackendOptions options;
  options.gpu_layers = 0;
  options.gpu_experts = experts / 2;
  const auto mapped = plan_offload(desc, options);
  require(mapped.stream.host_bytes > mapped.stream.ring_bytes && mapped.stream.ring_bytes && !mapped.bounce_layers,
          "the dense layers stream, their host copy pinned while the budget holds it");
  if (!mapped.direct) return;  // no mapped pages here (VMM off): nothing to keep
  const uint64_t ringed = mapped.pinned_bytes - mapped.stream.host_bytes + mapped.stream.ring_bytes;
  options.pinned_host_mb = int((ringed + (1u << 20) - 1) >> 20);
  require((uint64_t(options.pinned_host_mb) << 20) < mapped.pinned_bytes, "the budget holds the pages beside the ring only");
  const auto tight = plan_offload(desc, options);
  require(tight.direct && tight.cpu_why.empty() && tight.bounce_layers && tight.pinned_bytes == ringed &&
              tight.resident_expert_bytes == mapped.resident_expert_bytes,
          ("the dense stream goes pageable before the experts leave their mapped pages: " + tight.cpu_why).c_str());
}

void route_budget_and_ticket() {
  constexpr int experts = 32, layers = 4, h = 256;
  std::vector<uint16_t> data(experts * 2 * h * h);
  flyx_tensor_view gate{"gate", FLYX_DT_BF16, 3, {experts, 2 * h, h}, data.data(), data.size() * 2};
  flyx_tensor_view down{"down", FLYX_DT_BF16, 3, {experts, h, h}, data.data(), data.size()};
  flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {experts, h}, data.data(), experts * h * 2};
  std::vector<flyx_weight> weights{{&router}};
  std::array<flyx_block, layers> blocks{};
  for (auto& blk : blocks) {
    blk.kind = FLYX_BLOCK_MOE;
    auto& b = blk.moe;
    b.hidden = b.inter = h;
    b.n_experts = experts;
    b.top_k = 4;
    b.router_bias = -1;
    b.post_conv = b.res_query = b.sconv = -1;
    b.gate = b.up = b.gate_b = b.up_b = b.down_b = b.router_logit_b = -1;
    b.gate_up = int(weights.size());
    weights.push_back({&gate});
    b.down = int(weights.size());
    weights.push_back({&down});
  }
  flyx_model_desc desc{};
  desc.blocks = blocks.data();
  desc.n_blocks = layers;
  desc.weights = weights.data();
  desc.n_weights = int(weights.size());
  BackendOptions options;
  options.expert_direct = false;
  for (int cap : {0, experts / 2, experts - 1, experts}) {
    options.gpu_experts = cap;
    const auto plan = plan_offload(desc, options);
    int slots = 0, full = 0;
    for (const auto& blk : blocks) {
      const int hot = plan.hot[blk.moe.gate_up];
      require(hot == plan.hot[blk.moe.down], "both projections must share residency");
      slots += hot;
      full += hot == experts;
    }
    require(slots == layers * cap && (cap != experts - 1 || full == layers - 1),
            "concentrating rare misses conserves the requested expert count");
  }

  options.expert_direct = true;
  options.gpu_experts = experts - 2;
  const auto concentrated = plan_offload(desc, options);
  if (concentrated.direct)
    require(concentrated.prefill_slots[0] && concentrated.prefill_slots[1],
            "stage the concentrated layer when its expected host routes reach one per row");
  // Mapped experts: the misses spread evenly over as many layers as can each still stage their host experts for a
  // prompt pass (experts / top_k = 8 cold a layer here), never fewer than that in a layer that has any (the old rule
  // put 16 in one layer at 28 of 32, and 128 - 7 * 8 = 72 of Inkling-2's 128 at 120).
  for (int cap : {experts - 2, experts - 4, experts - 6, experts - 7}) {
    options.gpu_experts = cap;
    const auto plan = plan_offload(desc, options);
    if (!plan.direct) continue;
    const int total = layers * (experts - cap), stage = experts / 4;
    int sum = 0, used = 0, least = experts, most = 0;
    for (const auto& blk : blocks) {
      const int cold = experts - plan.hot[blk.moe.gate_up];
      require(plan.hot[blk.moe.down] == plan.hot[blk.moe.gate_up], "both projections share a mapped layer's split");
      sum += cold;
      if (!cold) continue;
      ++used;
      least = std::min(least, cold);
      most = std::max(most, cold);
    }
    require(sum == total, "spreading mapped misses conserves the requested expert count");
    require(used == std::max(1, total / stage) && least >= stage && most - least <= 1,
            "mapped misses spread evenly over as many layers as stage their host experts");
    require(plan.prefill_slots[0] && plan.prefill_slots[1], "every layer with mapped misses stages them for prompts");
    // The groups a residency change splits by (set_resident): every mapped layer in one, the same split again.
    size_t grouped = 0;
    for (const auto& g : plan.groups) {
      const auto split = mapped_cold_split(g.experts, g.routed, g.layers.size(), cap);
      for (size_t i = 0; i < g.layers.size(); ++i)
        require(plan.hot[g.layers[i].first] == g.experts - split[i] && plan.hot[g.layers[i].second] == g.experts - split[i],
                "a residency change's split is the load's");
      grouped += g.layers.size();
    }
    require(grouped == blocks.size(), "every mapped layer in a group a residency change splits");
  }

  if (expert_pages_supported()) {
    auto exact = options;
    exact.gpu_experts = experts;
    exact.expert_adapt = true;
    exact.layer_gpu_experts.assign(blocks.size(), experts);
    const auto full = plan_offload(desc, exact, 0, 64ull << 20);
    require(full.direct && full.mapped_expert_bytes > 0 && full.prefill_slots[0] && full.prefill_slots[1],
            "a full mapped exact split reserves staging and uses VMM-backed expert planes");
    for (const auto& blk : blocks) {
      require(full.mapped_experts[blk.moe.gate_up] && full.mapped_experts[blk.moe.down] &&
                  full.hot[blk.moe.gate_up] == experts && full.hot[blk.moe.down] == experts,
              "each owner is completely resident and remains movable");
    }
  }

  // Windows lends a process a pinned (non-local) budget that does not follow the RAM free; pinned_host_mb stands in
  // for it here.  Mapped experts whose host pages do not fit it take the CPU path, its cold experts in pageable
  // memory and only its staging pinned, rather than fail the open; a budget that holds them keeps the mapped path.
  options.gpu_experts = experts / 2;
  options.pinned_host_mb = -1;
  const auto mapped = plan_offload(desc, options);
  options.expert_direct = false;
  const auto cpu = plan_offload(desc, options);
  options.expert_direct = true;
  // A budget pinned_host_mb fixes is the model's own: an estimate taken while another model holds pins (the engine's
  // next split, its model closed first) plans what the open will, whatever those pins.  Before, they were added to the
  // cap: the estimate planned mapped pages past it, which the open then moved to the CPU path or refused.
  if (mapped.direct && mapped.pinned_bytes > (2u << 20)) {
    constexpr uint64_t kSynthVram = 64ull << 20;
    options.pinned_host_mb = int((mapped.pinned_bytes >> 20) - 1);  // a MiB or more short of the mapped pages
    auto planned = [&](uint64_t held) {
      try {
        const auto p = plan_offload(desc, options, held, kSynthVram);
        return std::string(p.direct ? "mapped" : "cpu") + " pinned " + std::to_string(p.pinned_bytes) + " " + p.cpu_why;
      } catch (const std::exception& e) {
        return std::string("refused: ") + e.what();
      }
    };
    const std::string open = planned(0), held = planned(mapped.pinned_bytes);
    require(open.rfind("mapped", 0) != 0 && held == open,
            ("a fixed pinned budget plans the same with another model's pins held (open: " + open + "; held: " + held +
             ")")
                .c_str());
    options.pinned_host_mb = -1;
  }
  if (mapped.direct && cpu.pinned_bytes < mapped.pinned_bytes) {
    constexpr uint64_t kSynthVram = 64ull << 20;
    options.pinned_host_mb = int((cpu.pinned_bytes + mapped.pinned_bytes) / 2 >> 20);
    const auto tight = plan_offload(desc, options, 0, kSynthVram);
    require(!tight.direct && tight.pinned_bytes <= (uint64_t(options.pinned_host_mb) << 20),
            "mapped experts past the pinned budget take the CPU path within it");
    require(tight.cpu_why.find("pinned host memory budget") != std::string::npos,
            ("the CPU path past the pinned budget says so: " + tight.cpu_why).c_str());
    // A budget pinned_host_mb fixes is the model's own: an estimate taken while another model holds pins (the
    // engine's next split, its model closed first) plans what the open will, those pins not added to the cap.
    const uint64_t tight_budget = uint64_t(options.pinned_host_mb) << 20;
    const auto held = plan_offload(desc, options, mapped.pinned_bytes - tight_budget + (1u << 20), kSynthVram);
    require(!held.direct && held.pinned_bytes == tight.pinned_bytes,
            "a fixed pinned budget is not raised by the pins of a model open now: the open's plan");
    options.pinned_host_mb = int((mapped.pinned_bytes >> 20) + 1);
    require(plan_offload(desc, options, 0, kSynthVram).direct,
            "a pinned budget that holds the host pages keeps the mapped path");
    options.pinned_host_mb = -1;
  }
  // No expert resident stays mapped: every page in host memory, read by the GPU's kernels (every split the same
  // tokens).  The CPU path, whose arithmetic makes the tokens depend on the split, is expert_direct=0's, or where the
  // driver maps no pages (VMM off for the process), and the plan says why.
  options.gpu_experts = 0;
  if (expert_pages_supported()) {
    constexpr uint64_t kSynthVram = 64ull << 20;
    const auto none = plan_offload(desc, options, 0, kSynthVram);
    require(none.direct && !none.cold.pairs && none.cpu_why.empty() && !none.resident_expert_bytes,
            "no expert resident stays on mapped pages");
    vmm_fallback_for_test(true);
    const auto no_vmm = plan_offload(desc, options, 0, kSynthVram);
    vmm_fallback_for_test(false);
    require(!no_vmm.direct && no_vmm.cold.pairs && no_vmm.cpu_why.find("virtual memory management is off") !=
                                                      std::string::npos,
            ("where VMM is off the CPU path takes them, saying why: " + no_vmm.cpu_why).c_str());
    require(expert_pages_supported(), "VMM back for the rest of the tests");
  }
  options.expert_direct = false;
  const auto asked = plan_offload(desc, options);
  require(!asked.direct && asked.cold.pairs && asked.cpu_why == "expert_direct=0 asks for it",
          ("expert_direct=0 takes the CPU path: " + asked.cpu_why).c_str());
  options.expert_direct = true;
  options.gpu_experts = experts / 2;
  {
    // Verify VMM granularity governs mapped vs CPU fallback on both small separate gate/up planes (64 KiB,
    // qwen4_moe-shaped) and large planes (8 MiB), and that estimate_load reports gather_row_bytes > 0 iff mapped.
    const size_t gran = vmm_granularity();
    const bool vmm_ok = expert_pages_supported();
    constexpr int se = 16, sh = 64, si = 32;
    std::vector<uint16_t> sdata(se * sh * si);
    flyx_tensor_view sgate{"sgate", FLYX_DT_BF16, 3, {se, si, sh}, sdata.data(), sdata.size() * 2};
    flyx_tensor_view sup{"sup", FLYX_DT_BF16, 3, {se, si, sh}, sdata.data(), sdata.size() * 2};
    flyx_tensor_view sdown{"sdown", FLYX_DT_BF16, 3, {se, sh, si}, sdata.data(), sdata.size() * 2};
    flyx_tensor_view srouter{"srouter", FLYX_DT_BF16, 2, {se, sh}, sdata.data(), se * sh * 2};
    std::vector<flyx_weight> sweights{{&srouter}, {&sgate}, {&sup}, {&sdown}};
    flyx_block sblk{};
    sblk.kind = FLYX_BLOCK_MOE;
    sblk.moe.hidden = sh;
    sblk.moe.inter = si;
    sblk.moe.n_experts = se;
    sblk.moe.top_k = 4;
    sblk.moe.router = 0;
    sblk.moe.router_bias = -1;
    sblk.moe.post_conv = sblk.moe.res_query = sblk.moe.sconv = -1;
    sblk.moe.gate_up = -1;
    sblk.moe.separate_gate_up = 1;
    sblk.moe.gate = 1;
    sblk.moe.up = 2;
    sblk.moe.down = 3;
    sblk.moe.gate_b = sblk.moe.up_b = sblk.moe.down_b = sblk.moe.router_logit_b = -1;
    flyx_model_desc sdesc{};
    sdesc.hidden = sh;
    sdesc.vocab = 64;
    sdesc.blocks = &sblk;
    sdesc.n_blocks = 1;
    sdesc.weights = sweights.data();
    sdesc.n_weights = int(sweights.size());
    BackendOptions sopt;
    sopt.expert_direct = true;
    sopt.gpu_experts = 1;
    const auto splan = plan_offload(sdesc, sopt);
    const bool small_maps = vmm_ok && sgate.nbytes >= gran;
    require(splan.direct == small_maps && (splan.cold.pairs != 0) == !small_maps,
            "64 KiB separate gate/up planes map iff VMM is supported and granularity <= plane size");
    if (vmm_ok && !small_maps)
      require(splan.cpu_why.find("mapping granularity") != std::string::npos,
              ("sub-granularity fallback names mapping granularity: " + splan.cpu_why).c_str());
    flyx_open_options soo{};
    soo.max_ctx = 128;
    soo.gpu_experts_plus_one = 2;
    soo.options = "expert_path=mapped";
    flyx_load_estimate sest{};
    require(estimate_load(&sdesc, &soo, 0, 0, &sest) == 0 && sest.session_bytes > 0,
            "estimate_load shapes runtime on 64 KiB separate gate/up model");
    require((sest.offload_pinned_bytes + sest.offload_pageable_bytes) > 0 &&
                (sest.gather_row_bytes > 0) == small_maps && (sest.cpu_experts != 0) == !small_maps,
            "estimate_load gather_row_bytes and cpu_experts track VMM granularity on 64 KiB planes");

    desc.hidden = h;
    desc.vocab = 64;
    flyx_open_options loo{};
    loo.max_ctx = 128;
    loo.gpu_experts_plus_one = experts / 2 + 1;
    loo.options = "expert_path=mapped";
    flyx_load_estimate lest{};
    require(estimate_load(&desc, &loo, 0, 0, &lest) == 0 && lest.session_bytes > 0,
            "estimate_load shapes runtime on 8 MiB expert model");
    const bool large_maps = vmm_ok && gate.nbytes >= gran;
    require((lest.offload_pinned_bytes + lest.offload_pageable_bytes) > 0 &&
                (lest.gather_row_bytes > 0) == large_maps && (lest.cpu_experts != 0) == !large_maps,
            "estimate_load gather_row_bytes and cpu_experts track VMM granularity on 8 MiB planes");
  }
  require(pinned_left(16ull << 30, 0) == (16ull << 30) - (1ull << 30), "pinned budget: a sixteenth reserved");
  require(pinned_left(4ull << 30, 1ull << 30) == (3ull << 30) - (512ull << 20), "pinned budget: at least 512 MiB");
  require(pinned_left(4ull << 30, 4ull << 30) == 0 && pinned_left(1ull << 30, UINT64_MAX) == 0,
          "pinned budget: none past the usage, no wrap");

  CudaStream stream;
  CudaEvent fallback;
  stream.create();
  fallback.create();
  flyx_bmodel model(options);
  uint32_t* published = nullptr;
  auto* ticket = model.host_pinned<uint32_t>(1, &published);
  *ticket = 7;
  // A stale generation that never arrives must take a checked event wait and return.
  HostHandoff missing(stream, fallback, nullptr, nullptr, 0, nullptr, nullptr, 0, true, ticket, 8);
  missing.wait();
  constexpr int count = 257;
  std::vector<int> routes(count);
  for (int k = 0; k < count; ++k) routes[k] = k % 3;
  int* host_ids = nullptr;
  auto* host = model.host_pinned<int>(count, &host_ids);
  auto* ids = model.alloc<int>(count);
  CK(cudaMemcpy(ids, routes.data(), count * sizeof(int), cudaMemcpyHostToDevice));
  moe_place_ids(ids, count, 3, nullptr, nullptr, nullptr, stream,
                {nullptr, 3, host_ids, nullptr, nullptr, 0, published, 0});
  HostHandoff packet(stream, fallback, nullptr, nullptr, 0, nullptr, nullptr, 0, true, ticket, 0);
  packet.wait();
  require(*ticket == 0 && std::equal(routes.begin(), routes.end(), host),
          "wrapped route ticket publishes every resident slot including a second CTA-sized group");
}

// A MoE block's router bound by lin_f32 keeps a float copy beside its bf16 one where its values are not all exact in
// bf16 (WeightLoader::round_weight: a router of random floats, as a synthetic file's); the estimate counts it then and
// not otherwise: what the loader allocates either way.
void router_f32_estimates() {
  constexpr int e = 4, k = 256;
  std::vector<uint8_t> experts(size_t(e) * 2 * k * k * sizeof(uint16_t), 0);
  for (const bool exact : {true, false}) {
    std::vector<float> router(size_t(e) * k);
    for (size_t i = 0; i < router.size(); ++i) router[i] = exact ? float(int(i % 7) - 3) : 1.f / float(3 + i % 5);
    flyx_tensor_view gu{"gate_up", FLYX_DT_BF16, 3, {e, 2 * k, k}, experts.data(), size_t(e) * 2 * k * k * 2};
    flyx_tensor_view down{"down", FLYX_DT_BF16, 3, {e, k, k}, experts.data(), size_t(e) * k * k * 2};
    flyx_tensor_view rt{"router", FLYX_DT_F32, 2, {e, k}, router.data(), router.size() * sizeof(float)};
    flyx_weight weights[] = {{&gu}, {&down}, {&rt}};
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    b.moe.hidden = b.moe.inter = k;
    b.moe.n_experts = e;
    b.moe.top_k = 2;
    b.moe.router = 2;
    b.moe.router_bias = -1;
    b.moe.down = 1;
    b.moe.gate = b.moe.up = b.moe.gate_b = b.moe.up_b = b.moe.down_b = b.moe.router_logit_b = -1;
    flyx_model_desc d{};
    d.weights = weights;
    d.n_weights = 3;
    d.blocks = &b;
    d.n_blocks = 1;
    flyx_open_options opts{};
    opts.options = "blocks=bf16";
    flyx_load_estimate est{};
    require(estimate_load(&d, &opts, 0, 0, &est) == 0, "estimate a block with a float router");
    BackendOptions options;
    options.packed_blocks = false;
    flyx_bmodel m(options);
    m.packing = true;
    auto plan = plan_offload(d, m.opt);
    WeightLoader loader(&m, d);
    std::shared_ptr<ColdMatrix> cold_gu, cold_down;
    loader.expert_mat(0, plan.hot[0], plan.direct, cold_gu);
    loader.expert_mat(1, plan.hot[1], plan.direct, cold_down);
    loader.lin_f32(2);
    loader.finish();
    m.packing = false;
    require(m.bytes == est.weights_bytes,
            (std::string("a float router ") + (exact ? "exact" : "not exact") + " in bf16: the estimate's " +
                std::to_string(est.weights_bytes) + " bytes, the loader's " + std::to_string(m.bytes))
                .c_str());
  }
  // One buffer, its values changed between two estimates (another model's router where a closed one's was mapped):
  // the second estimate decides by the values it is given, not by the address the first one memoized.
  // Check the unrounded byte difference directly with VMM fallback so an arena piece does not absorb the router copy.
  std::vector<float> router(size_t(e) * k);
  flyx_tensor_view gu{"gate_up", FLYX_DT_BF16, 3, {e, 2 * k, k}, experts.data(), size_t(e) * 2 * k * k * 2};
  flyx_tensor_view down{"down", FLYX_DT_BF16, 3, {e, k, k}, experts.data(), size_t(e) * k * k * 2};
  flyx_tensor_view rt{"router", FLYX_DT_F32, 2, {e, k}, router.data(), router.size() * sizeof(float)};
  flyx_weight weights[] = {{&gu}, {&down}, {&rt}};
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  b.moe.hidden = b.moe.inter = k;
  b.moe.n_experts = e;
  b.moe.top_k = 2;
  b.moe.router = 2;
  b.moe.router_bias = -1;
  b.moe.down = 1;
  b.moe.gate = b.moe.up = b.moe.gate_b = b.moe.up_b = b.moe.down_b = b.moe.router_logit_b = -1;
  flyx_model_desc d{};
  d.weights = weights;
  d.n_weights = 3;
  d.blocks = &b;
  d.n_blocks = 1;
  flyx_open_options opts{};
  opts.options = "blocks=bf16";
  struct Unpacked {
    Unpacked() { vmm_fallback_for_test(true); }
    ~Unpacked() { vmm_fallback_for_test(false); }
  } unpacked;
  uint64_t bytes[2] = {};
  for (const bool exact : {true, false}) {
    for (size_t i = 0; i < router.size(); ++i) router[i] = exact ? float(int(i % 7) - 3) : 1.f / float(3 + i % 5);
    flyx_load_estimate est{};
    require(estimate_load(&d, &opts, 0, 0, &est) == 0, "estimate a block with a float router (one buffer)");
    bytes[exact ? 0 : 1] = est.weights_bytes;
  }
  require(bytes[1] == bytes[0] + uint64_t(e) * k * sizeof(float),
          ("one buffer, its values no longer exact in bf16: the float copy counted (" + std::to_string(bytes[0]) +
           " then " + std::to_string(bytes[1]) + " bytes)")
              .c_str());

  // Estimate-only descriptions, no model opened or closed between them, one buffer recycled with one value changed
  // (index 1): without the instance's promise each estimate reads the values again; with it, another instance's
  // matrix at the same address is another key.  Before, the memo keyed on 64 sampled values beside the address, and
  // index 1 is none of them: the second estimate reused the first's answer and missed the float copy.
  for (const uint64_t second : {uint64_t(0), uint64_t(2)}) {
    forget_f32_copies();
    for (size_t i = 0; i < router.size(); ++i) router[i] = float(int(i % 7) - 3);
    d.instance = second ? 1 : 0;
    flyx_load_estimate first_est{};
    require(estimate_load(&d, &opts, 0, 0, &first_est) == 0 && first_est.weights_bytes == bytes[0],
            "an exact router: no float copy");
    router[1] = 1.f / 3.f;
    d.instance = second;
    flyx_load_estimate second_est{};
    require(estimate_load(&d, &opts, 0, 0, &second_est) == 0 && second_est.weights_bytes == bytes[1],
            ("the same buffer, another description's values (instance " + std::to_string(second) +
             "): the float copy counted (got " + std::to_string(second_est.weights_bytes) + ", want " +
             std::to_string(bytes[1]) + ")")
                .c_str());
  }
  d.instance = 0;

  // Failed open_model and close_model both flush the memo (forget_f32_copies): mutating an unsampled element
  // (index 1, outside the 64 evenly-spaced sample points of 1,024 elements) must be noticed after either call.
  const flyx_backend_api* api = flyx_backend_get_api();
  require(api && api->open && api->close, "cuda backend api exposes open and close");
  {
    for (size_t i = 0; i < router.size(); ++i) router[i] = float(int(i % 7) - 3);
    flyx_load_estimate before{};
    require(estimate_load(&d, &opts, 0, 0, &before) == 0 && before.weights_bytes == bytes[0],
            "exact router memoized before failed open");
    router[1] = 1.f / 3.f;  // unsampled index: memo would still return exact unless cleared
    flyx_open_options bad = opts;
    bad.options = "unknown_option_for_test=1";
    flyx_bmodel* failed_m = nullptr;
    require(api->open(&d, &bad, &failed_m) != 0 && !failed_m, "open_model fails on unknown option");
    flyx_load_estimate after{};
    const int est_rc = estimate_load(&d, &opts, 0, 0, &after);
    require(est_rc == 0 && after.weights_bytes == bytes[1],
            ("failed open_model flushes f32-copy memo for unsampled change (got " +
             std::to_string(after.weights_bytes) + ", want " + std::to_string(bytes[1]) + ")")
                .c_str());
  }
  {
    forget_f32_copies();
    for (size_t i = 0; i < router.size(); ++i) router[i] = float(int(i % 7) - 3);
    flyx_load_estimate before{};
    require(estimate_load(&d, &opts, 0, 0, &before) == 0 && before.weights_bytes == bytes[0],
            "exact router memoized before open/close");
    flyx_model_desc empty_d{};
    empty_d.hidden = k;
    empty_d.vocab = 32;
    flyx_bmodel* opened_m = nullptr;
    require(api->open(&empty_d, &opts, &opened_m) == 0 && opened_m, "open_model succeeds for minimal desc");
    router[1] = 1.f / 3.f;  // unsampled index: memo would still return exact unless close_model clears it
    api->close(opened_m);
    flyx_load_estimate after{};
    const int est_rc = estimate_load(&d, &opts, 0, 0, &after);
    require(est_rc == 0 && after.weights_bytes == bytes[1],
            ("close_model flushes f32-copy memo for unsampled change (got " + std::to_string(after.weights_bytes) +
             ", want " + std::to_string(bytes[1]) + ")")
                .c_str());
  }
}

void expert_estimates() {
  constexpr int e = 2, k = 256;
  // MXFP4: 8 blocks a row, 16 bytes of codes and a binary16 scale each; with MXFP8 inputs their E8M0 exponents on a
  // 16-byte stride, in place of the scales (every pass MXFP8) or beside them (8-bit rounds): device_row, the bytes of
  // the open and of the estimate with every expert on the GPU
  struct Case { int dtype, file_row, device_row; bool packed, scale; int act = FLYX_ACT_FORMAT; };
  for (const auto& c : {
           Case{FLYX_DT_GGML_Q4_K, 144, 148, true, false}, Case{FLYX_DT_GGML_Q4_K, 144, 148, true, true},
           Case{FLYX_DT_GGML_Q4_K, 144, 512, false, true}, Case{FLYX_DT_GGML_Q8_0, 272, 272, true, false},
           Case{FLYX_DT_GGML_NVFP4, 144, 144, true, false}, Case{FLYX_DT_GGML_NVFP4, 144, 144, false, true},
           Case{FLYX_DT_F32, 1024, 512, true, true}, Case{FLYX_DT_BF16, 512, 512, true, false},
           Case{FLYX_DT_GGML_MXFP4, 136, 144, true, false},
           Case{FLYX_DT_GGML_MXFP4, 136, 144, true, false, FLYX_ACT_MXFP8},
           Case{FLYX_DT_GGML_MXFP4, 136, 160, true, false, FLYX_ACT_MXFP8_Q8}}) {
    std::vector<uint8_t> data(e * 2 * k * c.file_row);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i % 31);
    float scales[e] = {1.f, 2.f};
    flyx_tensor_view gu{"gate_up", c.dtype, 3, {e, 2 * k, k}, data.data(), data.size()};
    flyx_tensor_view down{"down", c.dtype, 3, {e, k, k}, data.data(), data.size() / 2};
    flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {e, k}, data.data(), e * k * 2};
    flyx_tensor_view s{"scales", FLYX_DT_F32, 1, {e}, scales, sizeof(scales)};
    flyx_weight weights[] = {
        {&gu, nullptr, c.scale ? &s : nullptr, c.act}, {&down, nullptr, c.scale ? &s : nullptr, c.act}, {&router}};
    if (c.dtype == FLYX_DT_GGML_Q8_0) weights[0].activations = weights[1].activations = FLYX_ACT_Q8;
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    b.moe.hidden = b.moe.inter = k;
    b.moe.n_experts = e;
    b.moe.top_k = 2;
    b.moe.router = 2;
    b.moe.router_bias = -1;
    b.moe.down = 1;
    b.moe.gate = b.moe.up = b.moe.gate_b = b.moe.up_b = b.moe.down_b = b.moe.router_logit_b = -1;
    flyx_model_desc d{};
    d.weights = weights;
    d.n_weights = 3;
    d.blocks = &b;
    d.n_blocks = 1;
    flyx_open_options opts{};
    opts.options = c.packed ? "blocks=packed,expert_path_cache=0" : "blocks=bf16,expert_path_cache=0";
    opts.gpu_experts_plus_one = flyx_encode_cap(0);
    auto rejected = [&](auto& field, auto bad) {
      auto original = field;
      field = bad;
      flyx_load_estimate invalid{};
      require(estimate_load(&d, &opts, 0, 0, &invalid) != 0, "malformed all-cold descriptor must fail estimation");
      field = original;
    };
    rejected(b.moe.top_k, e + 1);
    rejected(b.moe.down, -1);
    rejected(gu.shape[1], int64_t(k));
    rejected(down.shape[2], int64_t(k - 1));
    rejected(router.shape[0], int64_t(e + 1));
    rejected(gu.dtype, -123);
    rejected(gu.nbytes, gu.nbytes - 1);
    rejected(gu.data, nullptr);
    if (c.scale) rejected(s.ndim, 5);
    for (int hot : {e, 1, 0}) {
      constexpr uint64_t kSynthVram = 1ull << 24, kSynthTotal = 1ull << 28;
      // Every expert on the GPU: VMM's fallback, so that no arena piece holds the bytes (MXFP4's against device_row)
      struct Exact {
        bool on;
        explicit Exact(bool o) : on(o) { if (on) vmm_fallback_for_test(true); }
        ~Exact() { if (on) vmm_fallback_for_test(false); }
      } exact(hot == e);
      opts.gpu_experts_plus_one = flyx_encode_cap(hot);
      flyx_load_estimate est{};
      require(estimate_load(&d, &opts, kSynthVram, kSynthTotal, &est) == 0, "estimate complete expert pair");
      BackendOptions options;
      options.packed_blocks = c.packed;
      options.gpu_experts = hot;
      options.expert_path_cache = "0";
      resolve_nvfp4_decode(d, &options);
      resolve_expert_path(d, &options, nullptr, 0, kSynthVram);  // as the load does (expert_path=auto)
      flyx_bmodel m(options);
      m.packing = true;
      auto plan = plan_offload(d, m.opt, 0, kSynthVram);
      WeightLoader loader(&m, d);
      MoeBlock f{};
      f.hidden = f.inter = k;
      f.n_experts = e;
      f.top_k = 2;
      f.gate_up = loader.expert_mat(0, plan.hot[0], plan.direct, f.cold_gu, !plan.cold.bounce);
      f.down = loader.expert_mat(1, plan.hot[1], plan.direct, f.cold_down, !plan.cold.bounce);
      std::shared_ptr<ColdMatrix> shared;
      loader.expert_mat(0, plan.hot[0], plan.direct, shared, !plan.cold.bounce);
      require(shared == f.cold_gu, "same weight has a single archive");
      loader.lin(2);
      loader.finish();
      m.packing = false;
      m.blocks.emplace_back(f);
      if (plan.cold.pairs) {
        m.offload = std::make_unique<OffloadRuntime>();
        m.offload->init_experts(&m, plan);
      }
      require(m.bytes == est.weights_bytes && m.pinned_bytes == est.offload_pinned_bytes &&
                  m.host_bytes - m.pinned_bytes == est.offload_pageable_bytes,
              "resident planes, adaptive placement and split host scratch match estimate");
      if (hot == e && c.dtype == FLYX_DT_GGML_MXFP4)  // gate|up's 2k rows and down's k an expert, the bf16 router
        require(m.bytes == uint64_t(e) * 3 * k * uint64_t(c.device_row) + uint64_t(e) * k * sizeof(uint16_t),
                ("MXFP4 experts' rows of " + std::to_string(c.device_row) + " bytes on the GPU (" +
                 std::to_string(m.bytes) + " bytes in all)")
                    .c_str());
      // MXFP8 inputs take an E8M0 plane the CPU path's banks do not hold (cpu_computes_experts): the layer keeps every
      // expert on the GPU (LoadLayout::kept_whole), as the estimate has it
      const bool mxfp8 = c.act == FLYX_ACT_MXFP8 || c.act == FLYX_ACT_MXFP8_Q8;
      require(!mxfp8 || (!f.cold_gu && !f.cold_down && plan.kept_whole == (hot < e ? 1 : 0)),
              "MXFP8 inputs keep the layer whole on the GPU");
      if (hot == 1 && !mxfp8) {
        if (shared->q8) {
          std::vector<float> row(k, -1.f);
          row[0] = INFINITY;
          row[32] = -INFINITY;
          row[64] = std::nanf("");
          shared->prepare(row.data(), false);
          require(std::all_of(row.begin(), row.begin() + 65, [](float x) { return x == 0.f; }) &&
                      std::isfinite(row[65]) && row[65] < 0.f,
                  "prepared nonfinite Q8 groups and elements");
        }
        for (const auto& matrix : {f.cold_gu, f.cold_down}) {
          const auto raw = matrix->data;
          const std::vector<uint8_t> packed(matrix->archive_data(), matrix->archive_data() + matrix->archive_bytes());
          const auto gains = matrix->scales;
          const auto& bank = matrix->bank;
          auto resident = [&] {
            std::vector<uint8_t> image(bank.bytes(1));
            auto copy = [&](const void* plane, size_t bytes, size_t offset) {
              if (bytes) CK(cudaMemcpy(image.data() + offset, plane, bytes, cudaMemcpyDeviceToHost));
            };
            copy(matrix->resident.payload, bank.payload, 0);
            copy(matrix->resident.scale, bank.scale, bank.scale_offset(1));
            copy(matrix->resident.gains, bank.gains, bank.gain_offset(1));
            return image;
          };
          const auto gpu = resident();
          matrix->exchange(0, 1, e, nullptr);
          matrix->exchange(0, 1, e, nullptr);
          const std::vector<uint8_t> after_packed(matrix->archive_data(),
                                                  matrix->archive_data() + matrix->archive_bytes());
          require(raw == matrix->data && packed == after_packed && gains == matrix->scales && gpu == resident(),
                  "exchanging the same expert twice restores the CPU rows, archive and device planes");
        }
        auto& ws = *m.offload->experts();
        auto& place = ws.placements.at(shared.get());
        const uint32_t hits[e] = {0, 256};
        // Routes counted before any request (the load's calibration passes) move no expert: they are dropped.
        CK(cudaMemcpy(place.counts, hits, sizeof(hits), cudaMemcpyHostToDevice));
        ws.pending_counts = true;
        m.offload->maintain(&m);
        {
          uint32_t dropped[e];
          CK(cudaMemcpy(dropped, place.counts, sizeof(dropped), cudaMemcpyDeviceToHost));
          require(place.order.slot[1] == 1 && !ws.pending_counts && !dropped[1],
                  "routes counted before any request move no expert");
        }
        m.offload->request_boundary(true, nullptr);  // a user's request: its passes' routes move experts
        m.offload->on_session_open(&m);
        m.offload->on_session_open(&m);
        CK(cudaMemcpy(place.counts, hits, sizeof(hits), cudaMemcpyHostToDevice));
        ws.pending_counts = true;
        m.offload->maintain(&m);
        m.offload->on_session_close(&m);
        m.offload->maintain(&m);
        require(place.order.slot[1] == 1 && ws.pending_counts, "active session defers promotion");
        m.offload->on_session_close(&m);
        m.offload->on_session_open(&m);
        int slots[e];
        uint32_t counts[e];
        CudaStream consumer;
        consumer.create();
        CK(cudaStreamWaitEvent(consumer, ws.ready, 0));
        CK(cudaMemcpyAsync(slots, place.slots, sizeof(slots), cudaMemcpyDeviceToHost, consumer));
        CK(cudaMemcpyAsync(counts, place.counts, sizeof(counts), cudaMemcpyDeviceToHost, consumer));
        CK(cudaStreamSynchronize(consumer));
        require(slots[1] == 0 && !counts[0] && !counts[1] && !ws.pending_counts,
                "independent stream observes published slots and cleared histogram");
        m.offload->on_session_close(&m);
      }
    }
  }
}

void cold_archive_bounce() {
  constexpr int layers = 3, e = 2, k = 256;
  std::vector<uint8_t> data(e * 2 * k * 272);
  std::vector<flyx_tensor_view> views;
  views.reserve(layers * 3);
  for (int l = 0; l < layers; ++l) {
    views.push_back({"gate_up", FLYX_DT_GGML_Q8_0, 3, {e, 2 * k, k}, data.data(), data.size()});
    views.push_back({"down", FLYX_DT_GGML_Q8_0, 3, {e, k, k}, data.data(), data.size() / 2});
    views.push_back({"router", FLYX_DT_BF16, 2, {e, k}, data.data(), e * k * 2});
  }
  std::vector<flyx_weight> weights;
  weights.reserve(views.size());
  for (int l = 0; l < layers; ++l) {
    flyx_weight gu{&views[3 * l]};
    flyx_weight dn{&views[3 * l + 1]};
    gu.activations = dn.activations = FLYX_ACT_Q8;
    weights.push_back(gu);
    weights.push_back(dn);
    weights.push_back({&views[3 * l + 2]});
  }
  std::vector<flyx_block> blocks(layers);
  for (int l = 0; l < layers; ++l) {
    auto& b = blocks[l];
    b.kind = FLYX_BLOCK_MOE;
    b.moe.hidden = b.moe.inter = k;
    b.moe.n_experts = e;
    b.moe.top_k = 2;
    b.moe.gate_up = 3 * l;
    b.moe.down = 3 * l + 1;
    b.moe.router = 3 * l + 2;
    b.moe.router_bias = -1;
    b.moe.gate = b.moe.up = b.moe.gate_b = b.moe.up_b = b.moe.down_b = b.moe.router_logit_b = -1;
  }
  flyx_model_desc d{};
  d.weights = weights.data();
  d.n_weights = int(weights.size());
  d.blocks = blocks.data();
  d.n_blocks = int(blocks.size());
  for (bool bounce : {false, true}) {
    BackendOptions options;
    options.packed_blocks = true;
    options.gpu_experts = 0;
    options.expert_direct = false;
    options.expert_path_cache = "0";
    flyx_bmodel m(options);
    auto plan = plan_offload(d, m.opt);
    require(!plan.cold.bounce && plan.cold.archive_bytes > 2 * plan.cold.bank_bytes,
            "multi-layer cold archive starts pinned and exceeds two staging banks");
    if (bounce) {
      plan.fit_pinned(plan.pinned_bytes - 1);
      require(plan.cold.bounce, "tight pinned budget falls back to pageable cold archive with bounce buffers");
    }
    WeightLoader loader(&m, d);
    size_t router_bytes = 0;
    for (int l = 0; l < layers; ++l) {
      MoeBlock f{};
      f.hidden = f.inter = k;
      f.n_experts = e;
      f.top_k = 2;
      f.gate_up = loader.expert_mat(3 * l, plan.hot[3 * l], plan.direct, f.cold_gu, !plan.cold.bounce);
      f.down = loader.expert_mat(3 * l + 1, plan.hot[3 * l + 1], plan.direct, f.cold_down, !plan.cold.bounce);
      require(bool(f.cold_gu->archive_pinned) == !bounce && f.cold_gu->archive.empty() == !bounce,
              "cold archive placement follows bounce flag");
      const size_t before = m.bytes;
      loader.lin(3 * l + 2);
      router_bytes += m.bytes - before;
      m.blocks.emplace_back(f);
    }
    loader.finish();
    m.offload = std::make_unique<OffloadRuntime>();
    m.offload->init_experts(&m, plan);
    require(m.bytes == plan.resident_expert_bytes + plan.workspace_bytes + router_bytes &&
                m.pinned_bytes == plan.pinned_bytes && m.host_bytes - m.pinned_bytes == plan.pageable_bytes,
            "cold archive pinned and bounce allocation parity");
  }
  // A pageable archive uses two bounce banks. Release the device space for held projections from both estimates.
  {
    LoadLayout wide;
    wide.cold.bank_bytes = 4u << 20;
    wide.cold.layer_bytes[0] = 12u << 20;
    wide.cold.layer_bytes[1] = 8u << 20;
    wide.cold.archive_bytes = 64u << 20;
    wide.pinned_bytes = wide.cold.archive_bytes;
    wide.workspace_bytes = wide.post_bind_workspace_bytes = wide.cold.device_bytes();
    wide.fit_pinned(8u << 20);
    require(wide.cold.bounce && wide.pinned_bytes == (8u << 20) && wide.pageable_bytes == (64u << 20) &&
                wide.workspace_bytes == (8u << 20) && wide.post_bind_workspace_bytes == wide.workspace_bytes,
            "fit_pinned accounts for the two bounce banks");
  }
}

// A PLE table beside cold experts: on the host it takes the room the experts' host storage leaves, and it counts in
// the host storage the estimate reports (the caller's host check sees both).
void ple_beside_offload() {
  constexpr int e = 2, k = 256, rows = 64, row_bytes = 34;
  std::vector<uint8_t> data(e * 2 * k * 272), table(rows * row_bytes);
  flyx_tensor_view gu{"gate_up", FLYX_DT_GGML_Q8_0, 3, {e, 2 * k, k}, data.data(), data.size()};
  flyx_tensor_view down{"down", FLYX_DT_GGML_Q8_0, 3, {e, k, k}, data.data(), data.size() / 2};
  flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {e, k}, data.data(), e * k * 2};
  flyx_tensor_view ple{"ple", FLYX_DT_GGML_Q8_0, 2, {rows, row_bytes}, table.data(), table.size()};
  ple.read_at = [](const void*, uint64_t, void*, size_t) { return 0; };
  flyx_weight weights[] = {{&gu}, {&down}, {&router}, {&ple}};
  weights[0].activations = weights[1].activations = FLYX_ACT_Q8;
  flyx_block blocks[2]{};
  blocks[0].kind = FLYX_BLOCK_PLE;
  blocks[0].ple.hidden = k;
  blocks[0].ple.ngram = 2;
  blocks[0].ple.heads_per_order = 1;
  blocks[0].ple.table = 3;
  auto& b = blocks[1];
  b.kind = FLYX_BLOCK_MOE;
  b.moe.hidden = b.moe.inter = k;
  b.moe.n_experts = e;
  b.moe.top_k = 2;
  b.moe.router = 2;
  b.moe.router_bias = -1;
  b.moe.down = 1;
  b.moe.gate = b.moe.up = b.moe.gate_b = b.moe.up_b = b.moe.down_b = b.moe.router_logit_b = -1;
  flyx_model_desc d{};
  d.weights = weights;
  d.n_weights = 4;
  d.blocks = blocks;
  d.n_blocks = 2;
  flyx_open_options opts{};
  // Explicit CPU cold experts: the fixture's 0.25 MiB planes are under vmm_granularity(), and this test sweeps
  // ple_host_room down to table.size() (below 75% of cold bytes) to check PLE room subtraction, not the implicit
  // mapped->CPU fallback guard.
  opts.options = "blocks=packed,expert_path=cpu";
  opts.gpu_experts_plus_one = flyx_encode_cap(0);
  constexpr uint64_t kSynthVram = 1ull << 24;
  flyx_load_estimate cold{}, held{};
  opts.ple_placement = FLYX_PLE_DISK;
  require(estimate_load(&d, &opts, kSynthVram, 0, &cold) == 0 && cold.ple_placement == FLYX_PLE_DISK,
          "estimate cold experts beside a PLE table on disk");
  opts.ple_placement = FLYX_PLE_HOST;
  require(estimate_load(&d, &opts, kSynthVram, 0, &held) == 0 && held.ple_placement == FLYX_PLE_HOST,
          "estimate cold experts beside a PLE table in host memory");
  const uint64_t offloaded = held.offload_pinned_bytes + held.offload_pageable_bytes - table.size();
  require(offloaded > 0, "cold experts take host storage");
  // A table read from its file: its readers' pages too (ple_io_depth), a row of 34 bytes within two pages, a page each
  // for the most rows a pass reads of its one order and head.
  require(cold.offload_pinned_bytes == held.offload_pinned_bytes &&
              cold.offload_pageable_bytes - (held.offload_pageable_bytes - table.size()) ==
                  uint64_t(FLYX_MAX_ROWS) * 2 * backends::PackedRows::kPageSize,
          "a PLE table read from its file counts its readers' pages in the host storage");
  opts.ple_placement = FLYX_PLE_AUTO;
  for (const auto& [room, placement] : {std::pair{offloaded + table.size(), int(FLYX_PLE_HOST)},
                                        std::pair{offloaded + table.size() - 1, int(FLYX_PLE_DISK)},
                                        std::pair{uint64_t(table.size()), int(FLYX_PLE_DISK)}}) {
    opts.ple_host_room = room;
    flyx_load_estimate est{};
    require(estimate_load(&d, &opts, kSynthVram, 0, &est) == 0 && est.ple_placement == placement,
            "a PLE table on the host takes the room the cold experts leave");
    require(est.offload_pinned_bytes == cold.offload_pinned_bytes &&
                est.offload_pageable_bytes == (placement == FLYX_PLE_HOST ? held : cold).offload_pageable_bytes,
            "a PLE table on the host counts in the host storage the load needs");
  }
  opts.ple_host_room = table.size();
  opts.ple_hot_bytes = 1000;
  flyx_load_estimate hybrid{};
  require(estimate_load(&d, &opts, kSynthVram, 0, &hybrid) == 0 && hybrid.ple_placement == FLYX_PLE_HYBRID &&
              hybrid.offload_pageable_bytes == cold.offload_pageable_bytes + 1000,
          "a hybrid PLE table counts its row cache in the host storage");
}

// A PLE table beside an embedding in host memory: bind pins the embedding first (pack_host / mat_host), so AUTO pins
// the table whole only where the page-locked memory the embedding leaves has room for it, and otherwise reads it from
// its file (bind.cpp would copy a table it placed on the host but cannot pin whole into pageable memory).
void ple_beside_host_embedding() {
  constexpr int vocab = 2048, hidden = 1024, rows = 1 << 15, row_bytes = 34;
  std::vector<uint8_t> embedding(size_t(vocab) * hidden * 2), table(size_t(rows) * row_bytes);
  flyx_tensor_view embed{"embed", FLYX_DT_BF16, 2, {vocab, hidden}, embedding.data(), embedding.size()};
  flyx_tensor_view ple{"ple", FLYX_DT_GGML_Q8_0, 2, {rows, row_bytes}, table.data(), table.size()};
  ple.read_at = [](const void*, uint64_t, void*, size_t) { return 0; };
  flyx_weight weights[] = {{&embed}, {&ple}};
  flyx_block blocks[2]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed.hidden = hidden;
  blocks[0].embed.vocab = vocab;
  blocks[0].embed.table = 0;
  blocks[1].kind = FLYX_BLOCK_PLE;
  blocks[1].ple.hidden = hidden;
  blocks[1].ple.ngram = 2;
  blocks[1].ple.heads_per_order = 1;
  blocks[1].ple.table = 1;
  flyx_model_desc d{};
  d.weights = weights;
  d.n_weights = 2;
  d.blocks = blocks;
  d.n_blocks = 2;
  flyx_open_options opts{};
  opts.ple_placement = FLYX_PLE_AUTO;
  opts.ple_host_room = 1ull << 30;
  // The table takes 1.06 MiB, the embedding 4 MiB: 2 MiB of page-locked memory hold the table alone, 6 MiB both.
  require(table.size() <= (2u << 20) && embedding.size() + table.size() <= (6u << 20) &&
              embedding.size() + table.size() > (2u << 20),
          "fixture sizes");
  for (const auto& [options, placement] :
       {std::pair{"embed=gpu,pinned_host_mb=2", int(FLYX_PLE_HOST)},
        std::pair{"embed=host,pinned_host_mb=6", int(FLYX_PLE_HOST)},
        std::pair{"embed=host,pinned_host_mb=2", int(FLYX_PLE_DISK)}}) {
    opts.options = options;
    flyx_load_estimate est{};
    require(estimate_load(&d, &opts, 1ull << 24, 0, &est) == 0 && est.ple_placement == placement,
            (std::string("a PLE table is pinned in the page-locked memory a host embedding leaves: ") + options).c_str());
  }
}

void staging_rollover() {
  constexpr int passes = 5, width = (1 << 20) + 17;
  for (bool bounce : {false, true}) {
    flyx_bmodel m;
    RowPool pool(3);
    StagingRing<2> ring;
    ring.allocate(&m, {width, width}, bounce, &pool);
    std::array<CudaStream, 2> readers;
    for (auto& stream : readers) stream.create();
    auto* output = m.alloc<uint8_t>(passes * width);
    std::vector<uint8_t> expected(passes * width);
    std::iota(expected.begin(), expected.end(), uint8_t(0));
    const uint8_t* source = expected.data();
    if (!bounce) {
      auto* pinned = m.host_pinned<uint8_t>(expected.size());
      std::copy(expected.begin(), expected.end(), pinned);
      source = pinned;
    }
    for (int pass = 0; pass < passes; ++pass) {
      auto& stream = readers[(pass / 2) % 2];
      const size_t offset = size_t(pass) * width;
      StagingRing<2>::Lease lease(ring, pass % 2, source + offset, width, stream);
      lease.wait();
      CK(cudaMemcpyAsync(output + offset, lease.device(), width, cudaMemcpyDeviceToDevice, stream));
      lease.release();
    }
    for (auto& stream : readers) CK(cudaStreamSynchronize(stream));
    std::vector<uint8_t> actual(expected.size());
    CK(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost));
    require(actual == expected, "two staging slots preserve five images across independent sequence streams");

    // readers[0] is cudaStreamNonBlocking, so default-stream cudaMemset would race the pipelined D2D copies below.
    CK(cudaMemsetAsync(output, 0, expected.size(), readers[0]));
    {
      StagingRing<2>::Pipeline pipe(ring, readers[0]);
      uint8_t* cur = pipe.enqueue(0, source, width);
      for (int pass = 0; pass < passes; ++pass) {
        uint8_t* next = pass + 1 < passes
                            ? pipe.enqueue((pass + 1) % 2, source + size_t(pass + 1) * width, width)
                            : nullptr;
        pipe.wait(pass % 2);
        CK(cudaMemcpyAsync(output + size_t(pass) * width, cur, width, cudaMemcpyDeviceToDevice, readers[0]));
        pipe.release(pass % 2);
        cur = next;
      }
    }
    CK(cudaStreamSynchronize(readers[0]));
    CK(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost));
    require(actual == expected, "pipelined staging ring preserves overlapping uploads");
  }
}

void qwen4_stream_estimate(bool hc) {
  constexpr int h = 64, c = 4, r = 32;
  std::vector<uint16_t> values(c * h * r, 0x3f80);
  std::vector<flyx_tensor_view> tensors;
  tensors.reserve(32);
  std::vector<flyx_weight> weights;
  auto weight = [&](int rows, int cols) {
    tensors.push_back({"projection", FLYX_DT_BF16, 2, {rows, cols}, values.data(),
                       size_t(rows) * cols * sizeof(uint16_t)});
    weights.push_back({&tensors.back()});
    return int(weights.size() - 1);
  };
  std::vector<flyx_block> blocks;
  auto mix = [&] {
    flyx_block b{};
    b.kind = FLYX_BLOCK_HC;
    b.hc.phase = FLYX_HC_MIX;
    b.hc.hidden = h;
    b.hc.streams = c;
    b.hc.rank = r;
    b.hc.down = weight(r, c * h);
    b.hc.up = weight(c * h, r);
    b.hc.inject = weight(c, c * h);
    blocks.push_back(b);
  };
  for (int i = 0; i < 2; ++i) {
    if (hc) mix();
    flyx_block a{};
    a.kind = FLYX_BLOCK_ATTN;
    a.attn.q = weight(h, h);
    a.attn.k = weight(h, h);
    a.attn.v = weight(h, h);
    a.attn.o = weight(h, h);
    a.attn.hidden = a.attn.head_dim = h;
    a.attn.n_heads = a.attn.n_kv = 1;
    a.attn.has_indexer = !hc;
    a.attn.index_heads = 2;
    a.attn.index_dim = h;
    if (!hc) {
      a.attn.index_q = weight(2 * h, h);
      a.attn.index_k = weight(h, h);
    }
    blocks.push_back(a);
    if (hc) mix();
    flyx_block f{};
    f.kind = FLYX_BLOCK_MLP;
    f.mlp.gate = weight(h, h);
    f.mlp.up = weight(h, h);
    f.mlp.down = weight(h, h);
    f.mlp.hidden = f.mlp.inter = h;
    blocks.push_back(f);
  }
  flyx_model_desc d{};
  d.blocks = blocks.data();
  d.n_blocks = int(blocks.size());
  d.weights = weights.data();
  d.n_weights = int(weights.size());
  const std::vector<char> draft(blocks.size(), 0);
  constexpr size_t attention = 4 * h * h * sizeof(uint16_t);
  constexpr size_t mlp = 3 * h * h * sizeof(uint16_t);
  constexpr size_t mix_bytes = c * h * (2 * r + c) * sizeof(uint16_t);
  constexpr size_t index_bytes = 3 * h * h * sizeof(uint16_t);
  const size_t layer_bytes = attention + mlp + (hc ? 2 * mix_bytes : index_bytes);
  const size_t slots = hc ? mix_bytes + attention : layer_bytes;
  for (int kept : {0, 1}) {
    BackendOptions options;
    options.gpu_layers = kept;
    options.packed_blocks = false;
    const auto stream = estimate_stream(d, draft, options);
    require(stream.host_bytes == (2 - kept) * layer_bytes && stream.ring_bytes == slots,
            hc ? "HC projection bytes belong to their layer's streamed images"
               : "QSA indexer bytes belong to the streamed attention image");
    for (int i = 0; i < d.n_blocks; ++i) {
      const auto& b = blocks[size_t(i)];
      const bool streamed = i >= kept * d.n_blocks / 2;
      require(bool(stream.blocks[size_t(i)]) == streamed, "streaming respects the resident layer prefix");
      if (b.kind == FLYX_BLOCK_HC)
        for (int w : {b.hc.down, b.hc.up, b.hc.inject})
          require(bool(stream.host_weight[size_t(w)]) == streamed, "HC weights are accounted by their placement");
      if (b.kind == FLYX_BLOCK_ATTN && b.attn.has_indexer)
        for (int w : {b.attn.index_q, b.attn.index_k})
          require(bool(stream.host_weight[size_t(w)]) == streamed, "indexer weights are accounted by their placement");
    }
  }
}

// seq_free on a session with QSA caches collects their reuse counts (qsa_collect) with a copy the device can refuse.
// WDDM refused it for memory as Qwen4-35B's first request freed the 1M-context session held at load for it, the
// exception went out through seq_free and Session's destructor, and the server exited (0xC0000409).  seq_free lets the
// error go, as it does its others, and clears what a refusal leaves as the runtime's last error (CK clears out of
// memory itself; an invalid value it keeps), and the next session is made.
void qsa_free_refused(const char* path) {
  struct Guard {
    ~Guard() { qsa_collect_fault_for_test(0); }
  } guard;
  ModelFile file;
  std::string err;
  require(file.open(path, &err), err.c_str());
  const auto model = models::open(file, interfaces::ModelOptions{}, &err);
  require(model != nullptr, err.c_str());
  const flyx_model_desc& d = model->desc();
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_open_options opts{};
  opts.options = "qsa_host=1";
  flyx_bmodel* m = nullptr;
  require(api->open(&d, &opts, &m) == 0 && m != nullptr,
          (std::string("open the QSA model: ") + (api->last_error() ? api->last_error() : "")).c_str());
  flyx_seq* seq = nullptr;
  require(api->seq_new(m, 1024, &seq) == 0 && seq != nullptr && !seq->qsa_layers.empty(),
          "a session with QSA caches");
  // Each refusal as the runtime gives it, first through qsa_collect alone (thrown; the last error it leaves: none for
  // out of memory, the invalid value kept), then through seq_free (nothing thrown, nothing left) and a new session.
  for (const cudaError_t fault : {cudaErrorMemoryAllocation, cudaErrorInvalidValue}) {
    const std::string name = cudaGetErrorName(fault);
    qsa_collect_fault_for_test(int(fault));
    bool collect_threw = false;
    try {
      seq->qsa_collect();
    } catch (const std::exception&) {
      collect_threw = true;
    }
    const cudaError_t kept = cudaGetLastError();
    const cudaError_t expected = fault == cudaErrorMemoryAllocation ? cudaSuccess : fault;
    require(collect_threw && kept == expected, (name + ": qsa_collect throws and leaves " + cudaGetErrorName(expected) +
                                                " as the last error (" + cudaGetErrorName(kept) + ")")
                                                   .c_str());
    qsa_collect_fault_for_test(int(fault));
    std::string thrown;
    try {
      api->seq_free(seq);
    } catch (const std::exception& e) {
      thrown = e.what();
    }
    const cudaError_t left = cudaGetLastError();
    require(thrown.empty() && left == cudaSuccess, (name + ": seq_free lets the refused copy go, its error cleared (" +
                                                    thrown + ", " + cudaGetErrorName(left) + ")")
                                                       .c_str());
    seq = nullptr;
    require(api->seq_new(m, 1024, &seq) == 0 && seq != nullptr && !seq->qsa_layers.empty(),
            (name + ": the next session is made").c_str());
  }
  api->seq_free(seq);
  api->close(m);
}

void backend_abilities_report() {
  const auto* api = flyx_backend_get_api();
  flyx_backend_api old_api = *api;
  old_api.struct_size = offsetof(flyx_backend_api, backend_abilities);
  require(!flyx_backend_abi_compatible(&old_api) && !flyx_backend_has_abilities(&old_api) &&
              !flyx_backend_has_prefill_workspace_budget(&old_api),
          "a truncated table is refused whole and reports no abilities or workspace extension");
  require(flyx_backend_has_abilities(api) && flyx_backend_has_prefill_workspace_budget(api), "CUDA provides both queries");
  flyx_bmodel model;
  model.hidden = 32;
  model.vocab = 64;
  model.max_ctx = 32768 + FLYX_MAX_ROWS;
  flyx_backend_abilities abilities{};
  // The widest pass-by-pass pass this synthetic model fits is its context bound capped by the
  // backend's reported launch limit (its workspace is a few megabytes against the whole budget).
  require(flyx_backend_query_abilities(api, &model, &abilities) == 0 &&
              abilities.orders == (1u << FLYX_PROGRAM_ORDER_PASS_BY_PASS) &&
              abilities.max_pass_by_pass_rows ==
                  std::min(model.max_ctx - FLYX_MAX_ROWS, abilities.prefill_launch_rows) &&
              abilities.n_graph_widths == 0,
          "workspace can reach the context bound (capped by the launch limit) and no graph width is invented");
  flyx_prefill_workspace room{};
  require(api->prefill_workspace_budget(&model, abilities.prefill_launch_rows, FLYX_PROGRAM_ORDER_PASS_BY_PASS,
                                        &room) == 0 &&
              room.workspace_bytes <= room.workspace_budget_bytes &&
              api->prefill_workspace_budget(&model, abilities.prefill_launch_rows + 1,
                                            FLYX_PROGRAM_ORDER_PASS_BY_PASS, &room) != 0 &&
              (model.prefill_launch_rows <= abilities.prefill_launch_rows ||
               api->prefill_workspace_budget(&model, model.prefill_launch_rows,
                                             FLYX_PROGRAM_ORDER_PASS_BY_PASS, &room) != 0),
          "workspace query permits a launch-limit pass and refuses a width past the limit lower() enforces");
  model.max_ctx = 4096 + FLYX_MAX_ROWS;
  flyx_backend_abilities shorter{};
  require(flyx_backend_query_abilities(api, &model, &shorter) == 0 &&
              shorter.max_pass_by_pass_rows ==
                  std::min(model.max_ctx - FLYX_MAX_ROWS, shorter.prefill_launch_rows) &&
              shorter.n_prefill_widths == abilities.n_prefill_widths &&
              std::equal(shorter.prefill_widths, shorter.prefill_widths + shorter.n_prefill_widths,
                         abilities.prefill_widths),
          "a lower workspace fit limit leaves the kernel measurement ladder intact");
}

void prefill_32768(const char* path, int gpu_layers) {
  constexpr int rows = 32768;
  constexpr int ctx = rows + 64;
  const auto* api = flyx_backend_get_api();
  auto checked = [&](int rc, const char* what) {
    if (rc != 0) throw std::runtime_error(std::string(what) + ": " + api->last_error());
  };
  ModelFile file;
  std::string err;
  require(file.open(path, &err), err.c_str());
  const auto model = models::open(file, {.speculative = false, .vision = false}, &err);
  require(model != nullptr, err.c_str());
  const auto& desc = model->desc();
  int gdn = -1, mlp = -1;
  for (int i = 0; i < desc.n_blocks; ++i) {
    require(desc.blocks[i].kind != FLYX_BLOCK_MOE, "the wide prefill test takes a dense model");
    if (desc.blocks[i].kind == FLYX_BLOCK_GDN) gdn = i;
    if (desc.blocks[i].kind == FLYX_BLOCK_MLP) mlp = i;
  }
  require(gdn >= 0 && mlp >= 0, "the wide prefill test takes a dense GDN model");

  auto open = [&](const std::string& options) {
    flyx_open_options opts{};
    opts.max_ctx = 40960;
    opts.options = options.c_str();
    flyx_bmodel* raw = nullptr;
    checked(api->open(&desc, &opts, &raw), "open the dense model");
    return std::unique_ptr<flyx_bmodel, decltype(api->close)>(raw, api->close);
  };
  auto round = [&](flyx_bmodel* m, int width) {
    const auto nodes = model->round_program(width - 1, -1, width > 1);
    const flyx_program program{FLYX_PHASE_ROUND, width - 1, width, int32_t(nodes.size()), nodes.data()};
    flyx_plan* raw = nullptr;
    checked(api->lower(m, &program, &raw), "lower a round");
    return std::unique_ptr<flyx_plan, decltype(api->plan_free)>(raw, api->plan_free);
  };

  {
    auto resident = open("head_cert=0,expert_adapt=0");
    std::vector<decltype(round(resident.get(), 1))> plans;
    constexpr int expected[] = {1, 2, 4, 8, 16};
    for (int width : expected) plans.push_back(round(resident.get(), width));
    flyx_backend_abilities abilities{};
    checked(flyx_backend_query_abilities(api, resident.get(), &abilities), "query resident graph widths");
    require(abilities.n_graph_widths == int(std::size(expected)) &&
                std::equal(std::begin(expected), std::end(expected), abilities.graph_widths),
            "resident graph widths come from the actual lowered plans");
    std::printf("resident graph widths: 1 2 4 8 16\n");
    const flyx_seq_layout layout{64, 64, FLYX_KV_READ_ALL};
    flyx_seq_size bytes{};
    checked(api->seq_size(resident.get(), &layout, &bytes), "capture and size resident round graphs");
    checked(flyx_backend_query_abilities(api, resident.get(), &abilities), "query captured graph widths");
    require(abilities.n_captured_graph_widths == int(std::size(expected)) &&
                std::equal(std::begin(expected), std::end(expected), abilities.captured_graph_widths),
            "captured graph widths come from successful round captures");
  }

  auto m = open("head_cert=0,expert_adapt=0,prefill_layer_major=64,gpu_layers=" + std::to_string(gpu_layers));
  auto rp = round(m.get(), 1);
  flyx_backend_abilities abilities{};
  checked(flyx_backend_query_abilities(api, m.get(), &abilities), "query streamed abilities");
  require(abilities.dense_layer.can_place_at_load &&
              abilities.dense_layer.load_granularity == FLYX_PLACEMENT_LAYER_SUFFIX &&
              abilities.dense_layer.nonresident_paths == FLYX_PATH_LAYER_RING &&
              !abilities.dense_layer.can_move_at_runtime && !abilities.embed.can_move_at_runtime &&
              !abilities.head.can_move_at_runtime && !abilities.routed_expert.nonresident_paths &&
              !abilities.routed_expert.can_move_at_runtime && !abilities.per_layer_expert_counts &&
              abilities.orders == ((1u << FLYX_PROGRAM_ORDER_PASS_BY_PASS) |
                                   (1u << FLYX_PROGRAM_ORDER_LAYER_BY_LAYER)) &&
              abilities.layer_by_layer_sub_pass_rows > 0 && abilities.n_graph_widths == 1 &&
              abilities.graph_widths[0] == 1,
          "streamed dense GDN model reports both prefill orders, load-time layer placement, and no runtime moves");
  std::printf("gpu_layers=%d grid_rows=%d workspace_rows=%d streamed split graph widths: 1\n",
              gpu_layers, abilities.prefill_launch_rows, abilities.max_pass_by_pass_rows);
  // A 32768-row pass runs layer-by-layer below (its sub-passes at the launch limit); pass-by-pass
  // the backend reports only up to its launch limit, and the measurement ladder reaches it.
  require(abilities.max_pass_by_pass_rows > 0 && abilities.max_pass_by_pass_rows <= abilities.prefill_launch_rows,
          "reported pass-by-pass workspace is bounded by the launch limit");
  require(abilities.n_prefill_widths > 0 &&
              abilities.prefill_widths[abilities.n_prefill_widths - 1] == abilities.prefill_launch_rows,
          "the stable measurement ladder reaches the launch limit");
  flyx_prefill_workspace workspace{};
  checked(api->prefill_workspace_budget(m.get(), abilities.prefill_launch_rows, FLYX_PROGRAM_ORDER_PASS_BY_PASS,
                                        &workspace),
          "query launch-limit workspace");
  require(workspace.workspace_bytes <= workspace.workspace_budget_bytes, "wide workspace fits the byte ledger");
  std::printf("rows=%d workspace_bytes=%llu workspace_budget_bytes=%llu\n", abilities.prefill_launch_rows,
              (unsigned long long)workspace.workspace_bytes, (unsigned long long)workspace.workspace_budget_bytes);

  flyx_startup_switch_info switches{};
  checked(api->startup_query_switches(m.get(), &switches), "query startup ranges");
  require(std::any_of(switches.stage_ranges, switches.stage_ranges + switches.n_stage_ranges,
                      [&](const auto& range) { return range.row_lo <= rows && range.row_hi >= rows; }),
          "startup ranges include the 32768-row pass");
  for (const auto& [index, width] : {std::pair{gdn, rows}, std::pair{mlp, abilities.max_pass_by_pass_rows}}) {
    const flyx_startup_stage_req req{index, width, 0, ctx, 3, 0, 1, 0};
    flyx_startup_stages_result result{};
    checked(api->startup_measure_stages(m.get(), &req, &result), "measure a wide stage");
    require(result.ok && !result.vram_skipped, result.error);
    std::printf("startup stage block=%d rows=%d min_ms=%.3f\n", index, width, result.block_min_ms);
  }

  std::vector<int32_t> prompt(rows);
  for (int i = 0; i < rows; ++i) prompt[size_t(i)] = 100 + i % 89;
  const auto nodes = model->prefill_program();
  auto run = [&](int chunk, int32_t order, int32_t sub_rows) {
    flyx_program program{FLYX_PHASE_PREFILL, 0, chunk, int32_t(nodes.size()), nodes.data()};
    program.order = order;
    program.sub_rows = sub_rows;
    flyx_plan* plan = nullptr;
    checked(api->lower(m.get(), &program, &plan), "lower wide prefill");
    std::unique_ptr<flyx_plan, decltype(api->plan_free)> pf(plan, api->plan_free);
    flyx_seq* raw = nullptr;
    checked(api->seq_new(m.get(), ctx, &raw), "create wide prefill sequence");
    std::unique_ptr<flyx_seq, decltype(api->seq_free)> seq(raw, api->seq_free);
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = 8;
    for (int at = 0; at < rows; at += chunk) {
      checked(api->prefill(pf.get(), seq.get(), prompt.data() + at, chunk, at + chunk == rows ? &gen : nullptr),
              "execute a prefill pass");
      require(seq->position == at + chunk, "prefill executed the full requested pass");
    }
    flyx_round_result result{};
    checked(api->read(seq.get(), &result), "read prefill token");
    require(result.n_tokens == 1, "prefill returns the first token");
    std::vector<int32_t> tokens{result.tokens[0]};
    std::vector<float> logits(2 * size_t(desc.vocab));
    checked(api->logits(seq.get(), 0, logits.data()), "read prefill logits");
    checked(api->launch(rp.get(), seq.get(), &gen), "launch decode after wide prefill");
    checked(api->read(seq.get(), &result), "read decode token");
    require(result.n_tokens == 1, "the next decode returns one token");
    tokens.push_back(result.tokens[0]);
    checked(api->logits(seq.get(), 0, logits.data() + desc.vocab), "read decode logits");
    std::printf("executed %d pass(es) of %d rows; tokens %d %d\n", rows / chunk, chunk, tokens[0], tokens[1]);
    return std::make_pair(std::move(tokens), std::move(logits));
  };
  const auto split = run(rows / 2, FLYX_PROGRAM_ORDER_PASS_BY_PASS, 0);
  // The 32768-row pass this subtest exists for: explicit layer-by-layer, sub-passes at a
  // backend-reported width (a slice of the launch limit, keeping both sides of every cut
  // on the prefill kernels).
  const int sub_rows = std::min(abilities.prefill_launch_rows, rows / 8);
  const auto single = run(rows, FLYX_PROGRAM_ORDER_LAYER_BY_LAYER, sub_rows);
  checked(flyx_backend_query_abilities(api, m.get(), &abilities), "query captured split graph widths");
  require(abilities.n_captured_graph_widths == 1 && abilities.captured_graph_widths[0] == 1,
          "streamed decode captured its split round graph");
  require(split.first == single.first &&
              std::memcmp(split.second.data(), single.second.data(), split.second.size() * sizeof(float)) == 0,
          "32768-row layer-by-layer prefill and two 16384-row pass-by-pass passes produce bit-identical logits and tokens");
  std::printf("bit-identical %zu logits and %zu tokens\n", single.second.size(), single.first.size());
}

void qwen4_stream_binding(const char* path) {
  ModelFile file;
  std::string err;
  require(file.open(path, &err), err.c_str());
  interfaces::ModelOptions model_options;
  model_options.drafter = "mtp";
  const auto model = models::qwen4exp::open(file, model_options, &err);
  require(model != nullptr, err.c_str());
  const auto& d = model->desc();
  for (const char* opts : {"embed=gpu,hc_quant=0", "embed=gpu,hc_quant=1"}) {
    flyx_open_options oo{};
    oo.options = opts;
    oo.gpu_layers_plus_one = flyx_encode_cap(0);
    flyx_load_estimate est{};
    require(estimate_load(&d, &oo, 0, 0, &est) == 0, "estimate streamed Qwen4");
    BackendOptions options;
    require(parse_options(opts, &options, &err), err.c_str());
    options.gpu_layers = 0;
    flyx_bmodel m(options);
    bind(&m, d);
    const auto* ring = m.offload->layers();
    int mixes = 0, indexers = 0;
    for (int i = 0; i < d.n_blocks; ++i) {
      const auto& b = d.blocks[i];
      if (b.kind == FLYX_BLOCK_MTP) {
        for (int inner : {b.mtp.attn, b.mtp.mlp, b.mtp.hc_attn, b.mtp.hc_ffn, b.mtp.hc_head})
          require(!ring->wraps_node(size_t(inner)), "MTP projections stay resident");
      } else if (b.kind == FLYX_BLOCK_HC && b.hc.phase == FLYX_HC_MIX) {
        mixes += ring->wraps_node(size_t(i));
      } else if (b.kind == FLYX_BLOCK_ATTN && b.attn.has_indexer && ring->wraps_node(size_t(i))) {
        const auto& attn = std::get<AttnBlock>(m.blocks[size_t(i)]);
        require(attn.index_in.w && !m.allocs.count(attn.index_in.w), "the streamed indexer uses the attention slot");
        ++indexers;
      }
    }
    require(mixes == 8 && indexers == 1, "every target HC mix and QSA indexer streams at gpu_layers=0");
    require(m.pinned_bytes == est.offload_pinned_bytes && m.host_bytes - m.pinned_bytes == est.offload_pageable_bytes,
            "the Qwen4 load estimate matches the bound host images and bounce slots");
  }
}

void layer_estimates() {
  constexpr int h = 64;
  std::vector<uint16_t> values(h * h, 0x3f80);
  const flyx_tensor_view view{"dense", FLYX_DT_BF16, 2, {h, h}, values.data(), values.size() * 2};
  std::vector<uint8_t> quant(h * (h / 32) * 34);
  flyx_tensor_view q8{"packed", FLYX_DT_GGML_Q8_0, 2, {h, h}, quant.data(), quant.size()};
  std::vector<flyx_weight> weights(14, flyx_weight{&view});
  weights[0].t = &q8;   // mixed linear stack, mostly BF16: all of it in BF16
  weights[7].t = weights[8].t = &q8;  // mostly packed: q|k as stored, v quantized into a Q8_0 run (lin_stack, #96)
  weights[10].t = &q8;  // homogeneous single projection retains its packed planes
  std::vector<flyx_block> blocks(4);
  for (int i = 0; i < 2; ++i) {
    const int w = 7 * i;
    auto& a = blocks[2 * i];
    a.kind = FLYX_BLOCK_ATTN;
    a.attn.q = w;
    a.attn.k = w + 1;
    a.attn.v = w + 2;
    a.attn.o = w + 3;
    a.attn.hidden = a.attn.head_dim = h;
    a.attn.n_heads = a.attn.n_kv = 1;
    auto& f = blocks[2 * i + 1];
    f.kind = FLYX_BLOCK_MLP;
    f.mlp.gate = w + 4;
    f.mlp.up = w + 5;
    f.mlp.down = w + 6;
    f.mlp.hidden = f.mlp.inter = h;
  }
  flyx_model_desc d{};
  d.blocks = blocks.data();
  d.n_blocks = int(blocks.size());
  d.weights = weights.data();
  d.n_weights = int(weights.size());
  for (bool bounce : {false, true}) {
    BackendOptions options;
    options.gpu_layers = 0;
    flyx_bmodel m(options);
    auto plan = plan_offload(d, m.opt);
    plan.fit_pinned(bounce ? plan.stream.ring_bytes : UINT64_MAX);
    require(plan.bounce_layers == bounce && plan.stream.ring_bytes > 0, "dense archive pinned budget fallback");
    m.offload = std::make_unique<OffloadRuntime>();
    auto& ring = m.offload->init_layers(blocks.size(), bounce);
    m.blocks.reserve(blocks.size());
    WeightLoader loader(&m, d);
    for (size_t i = 0; i < blocks.size(); ++i) {
      if (i % 2 == 0) {
        AttnBlock a;
        a.hidden = a.hd = h;
        a.nh = a.nkv = 1;
        const auto& b = blocks[i].attn;
        a.w_in = loader.lin_stack({b.q, b.k, b.v});
        a.w_out = loader.lin(b.o);
        m.blocks.emplace_back(a);
      } else {
        MlpBlock f;
        f.hidden = f.inter = h;
        const auto& b = blocks[i].mlp;
        f.w_gu = loader.lin_stack({b.gate, b.up});
        f.w_down = loader.lin(b.down);
        m.blocks.emplace_back(f);
      }
      loader.finish_stream_block();
      ring.archive(&m, int(i));
    }
    ring.allocate(&m);
    require(m.bytes == plan.workspace_bytes && m.pinned_bytes == plan.pinned_bytes &&
                m.host_bytes - m.pinned_bytes == plan.pageable_bytes,
            "dense device and host allocation parity");
  }
  flyx_block dv{};
  dv.kind = FLYX_BLOCK_DV_LAYER;
  dv.dv_layer.attn = 2;
  dv.dv_layer.mlp = 3;
  blocks.push_back(dv);
  d.blocks = blocks.data();
  ++d.n_blocks;
  BackendOptions options;
  options.gpu_layers = 0;
  auto plan = plan_offload(d, options);
  require(plan.stream.blocks == std::vector<char>({1, 1, 0, 0, 0}), "DV context projections stay resident");
}

// Layer streaming by what a description's blocks are (stream_refusal).  Plain attention and MLP layers stream from the
// cap, a layer's experts beside them.  A description with attention that has no k or v projection of its own (v from
// k, another block's K/V), with per-layer inputs (their block, an MLP's stage on them) or with an MLP beside a layer's
// experts (Gemma 4's) keeps every layer on the device at any cap: the plan streams none and holds no host copy, the
// estimate reports no dense layers (so no fit asks for a split), and a cap below the layers is told why.
void unstreamed_descriptions() {
  constexpr int h = 64, e = 2;
  std::vector<uint16_t> values(size_t(e) * 2 * h * h, 0x3f80);
  const flyx_tensor_view dense{"dense", FLYX_DT_BF16, 2, {h, h}, values.data(), size_t(h) * h * 2};
  const flyx_tensor_view gate_up{"gate_up", FLYX_DT_BF16, 3, {e, 2 * h, h}, values.data(), values.size() * 2};
  const flyx_tensor_view down{"down", FLYX_DT_BF16, 3, {e, h, h}, values.data(), values.size()};
  const flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {e, h}, values.data(), size_t(e) * h * 2};
  // 0..13: two layers' q, k, v, o, gate, up and down; then a layer's experts and their router
  constexpr int kGateUp = 14, kDown = 15, kRouter = 16;
  std::vector<flyx_weight> weights(14, flyx_weight{&dense});
  for (const flyx_tensor_view* t : {&gate_up, &down, &router}) weights.push_back({t});
  auto layers = [&] {
    std::vector<flyx_block> blocks(4);
    for (int i = 0; i < 2; ++i) {
      const int w = 7 * i;
      blocks[size_t(2 * i)].kind = FLYX_BLOCK_ATTN;
      flyx_attn_block& a = blocks[size_t(2 * i)].attn;
      a.q = w, a.k = w + 1, a.v = w + 2, a.o = w + 3;
      a.hidden = a.head_dim = h;
      a.n_heads = a.n_kv = 1;
      blocks[size_t(2 * i + 1)].kind = FLYX_BLOCK_MLP;
      flyx_mlp_block& f = blocks[size_t(2 * i + 1)].mlp;
      f.gate = w + 4, f.up = w + 5, f.down = w + 6;
      f.hidden = f.inter = h;
    }
    return blocks;
  };
  auto experts = [&] {
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    flyx_moe_block& f = b.moe;
    f.hidden = f.inter = h;
    f.n_experts = f.top_k = e;
    f.router = kRouter, f.gate_up = kGateUp, f.down = kDown;
    f.router_bias = f.gate = f.up = f.gate_b = f.up_b = f.down_b = f.router_logit_b = -1;
    f.post_conv = f.res_query = f.sconv = -1;
    return b;
  };
  // why: stream_refusal's text, or null where the first `streamed` blocks stream from a cap of 0 layers
  auto check = [&](const std::vector<flyx_block>& blocks, const char* why, const std::string& name) {
    flyx_model_desc d{};
    d.blocks = blocks.data();
    d.n_blocks = int(blocks.size());
    d.weights = weights.data();
    d.n_weights = int(weights.size());
    BackendOptions options;
    options.gpu_layers = 0;
    const auto plan = plan_offload(d, options);
    options.gpu_layers = 2;  // both layers: nothing asked of the stream
    const auto whole = plan_offload(d, options);
    flyx_open_options opts{};
    flyx_load_estimate est{};
    require(estimate_load(&d, &opts, 0, 0, &est) == 0, (name + ": estimated").c_str());
    require(whole.stream.blocks.empty() && !whole.stream_refusal,
            (name + ": a cap of every layer streams none").c_str());
    if (!why) {
      std::vector<char> streamed(blocks.size(), 0);
      std::fill_n(streamed.begin(), 4, char(1));
      require(plan.stream.blocks == streamed && plan.stream.host_bytes > 0 && !plan.stream_refusal &&
                  est.dense_layers == 2,
              (name + ": both layers stream, and the estimate offers them").c_str());
      return;
    }
    require(plan.stream.blocks.empty() && !plan.stream.host_bytes && !plan.stream.ring_bytes &&
                plan.pinned_bytes == whole.pinned_bytes && plan.workspace_bytes == whole.workspace_bytes,
            (name + ": every layer stays on the device at a cap of 0").c_str());
    require(plan.stream_refusal && std::string(plan.stream_refusal) == why,
            (name + ": the cap is told why (" + (plan.stream_refusal ? plan.stream_refusal : "nothing") + ")").c_str());
    require(est.dense_layers == 0, (name + ": the estimate offers no dense layers").c_str());
  };
  const char* no_kv = "attention without a k or v projection of its own (v from k, or another block's K/V)";
  auto blocks = layers();
  check(blocks, nullptr, "plain layers");
  blocks.push_back(experts());
  check(blocks, nullptr, "plain layers and a layer's experts");
  blocks.back().moe.has_mlp = 1;
  blocks.back().moe.mlp = 3;
  check(blocks, "an MLP beside a layer's experts", "an MLP beside a layer's experts");
  blocks = layers();
  blocks[2].attn.v_from_k = 1;
  blocks[2].attn.v = -1;
  check(blocks, no_kv, "v from k");
  blocks = layers();
  blocks[2].attn.kv_shared = 1;
  blocks[2].attn.k = blocks[2].attn.v = -1;
  check(blocks, no_kv, "another block's K/V");
  blocks = layers();
  blocks[3].mlp.has_per_layer = 1;
  check(blocks, "per-layer inputs", "an MLP's per-layer stage");
  blocks = layers();
  flyx_block inputs{};
  inputs.kind = FLYX_BLOCK_PER_LAYER_INPUT;
  inputs.per_layer_input.table = kRouter;  // any table: only its block's kind is read here
  inputs.per_layer_input.proj = -1;
  blocks.push_back(inputs);
  check(blocks, "per-layer inputs", "a per-layer input block");
}

// Cold experts by what an MoE block is (cold_refusal).  A layer with GELU experts, a per-expert route scale, a router
// norm of its own, an MLP beside the experts, a norm after them or a norm after their sum (Gemma 4 26B-A4B's layers
// have all six) keeps every expert on the device where fewer were asked for, on mapped pages as off them: no cold
// path was written for it.  The plan gives it no cold expert and asks the driver for no host pages, the estimate does
// not count it among the layers a split may thin (experts_per_layer) and weighs it as the whole model, and its reason
// is its own, not the CPU path's "the clamped SwiGLU".
void resident_only_experts() {
  constexpr int h = 64, e = 2;
  std::vector<uint16_t> values(size_t(e) * 2 * h * h, 0x3f80);
  const flyx_tensor_view gate_up{"gate_up", FLYX_DT_BF16, 3, {e, 2 * h, h}, values.data(), values.size() * 2};
  const flyx_tensor_view down{"down", FLYX_DT_BF16, 3, {e, h, h}, values.data(), values.size()};
  const flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {e, h}, values.data(), size_t(e) * h * 2};
  const flyx_weight weights[] = {{&gate_up}, {&down}, {&router}};
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  b.moe.hidden = b.moe.inter = h;
  b.moe.n_experts = b.moe.top_k = e;
  b.moe.gate_up = 0, b.moe.down = 1, b.moe.router = 2;
  b.moe.router_bias = b.moe.gate = b.moe.up = b.moe.gate_b = b.moe.up_b = b.moe.down_b = b.moe.router_logit_b = -1;
  b.moe.post_conv = b.moe.res_query = b.moe.sconv = -1;
  flyx_model_desc d{};
  d.weights = weights;
  d.n_weights = 3;
  d.blocks = &b;
  d.n_blocks = 1;
  flyx_open_options opts{};
  opts.options = "expert_path_cache=0";
  flyx_load_estimate whole{}, est{};
  require(estimate_load(&d, &opts, 0, 0, &est) == 0 && est.experts_per_layer == e,
          "a layer of SwiGLU experts is one a split may thin");
  require(cold_refusal(b.moe).empty() && cpu_computes_experts(d, b.moe), "a cold path takes a layer of SwiGLU experts");
  struct Feature {
    const char* why;
    void (*set)(flyx_moe_block&);
  };
  const Feature features[] = {
      {"GELU experts", [](flyx_moe_block& f) { f.act = FLYX_MOE_GELU_TANH; }},
      {"a per-expert route scale", [](flyx_moe_block& f) { f.has_expert_scale = 1; }},
      {"a router norm of its own", [](flyx_moe_block& f) { f.has_router_norm = 1; }},
      {"an MLP beside the experts", [](flyx_moe_block& f) { f.has_mlp = 1; }},
      {"a norm after the experts", [](flyx_moe_block& f) { f.has_post_norm = 1; }},
      {"a norm after their sum", [](flyx_moe_block& f) { f.has_out_norm = 1; }},
  };
  const flyx_block plain = b;
  for (const Feature& feature : features) {
    b = plain;
    feature.set(b.moe);
    const std::string why = feature.why;
    const std::string cpu = cpu_refusal(d, b.moe);
    require(cold_refusal(b.moe) == why && cpu == why && !cpu_computes_experts(d, b.moe),
            (why + ": no cold path takes the layer, under that name (" + cpu + ")").c_str());
    for (const bool direct : {true, false}) {
      BackendOptions options;
      options.gpu_experts = 0;
      options.expert_direct = direct;
      options.expert_path_cache = "0";
      const auto plan = plan_offload(d, options);
      require(plan.hot[0] == e && plan.hot[1] == e && !plan.direct && !plan.cold.pairs && !plan.pinned_bytes &&
                  !plan.pageable_bytes,
              (why + ": every expert on the device at a cap of none" + (direct ? "" : ", off mapped pages")).c_str());
      require(plan.resident_only_why == std::map<std::string, int>{{why, 1}} && !plan.kept_whole &&
                  plan.kept_whole_why.empty() && plan.cpu_why.empty(),
              (why + ": kept whole under its own reason, none of the CPU path's").c_str());
    }
    opts.gpu_experts_plus_one = 0;
    require(estimate_load(&d, &opts, 0, 0, &whole) == 0 && whole.experts_per_layer == 0 && whole.weights_bytes > 0,
            (why + ": not a layer a split may thin").c_str());
    opts.gpu_experts_plus_one = flyx_encode_cap(0);
    require(estimate_load(&d, &opts, 0, 0, &est) == 0 && est.experts_per_layer == 0 && est.cold_path == 0 &&
                !est.cpu_experts && !est.offload_pinned_bytes && !est.offload_pageable_bytes &&
                est.weights_bytes == whole.weights_bytes,
            (why + ": a cap of none estimates the whole layer on the device").c_str());
  }
  // every one of them (26B-A4B's layer), gate and up stacked at load: the reasons in cold_refusal's order, before the
  // CPU path's
  b = plain;
  for (const Feature& feature : features) feature.set(b.moe);
  require(cold_refusal(b.moe) == "GELU experts, a per-expert route scale, a router norm of its own, an MLP beside the "
                                 "experts, a norm after the experts, a norm after their sum",
          "a layer with every one of them names each");
  b.moe.gate_up = -1;
  b.moe.gate = b.moe.up = 0;  // the tensors' shapes are not read here
  require(cpu_refusal(d, b.moe) == cold_refusal(b.moe) + ", gate and up stacked at load",
          "the CPU path's own reasons follow, the clamped SwiGLU not among them");
}

// The descriptor checks that share a drafter's or a table's line with main's kinds.  A kv-shared MTP drafter (Gemma
// 4's assistant) is a drafter as MTP is: layer-major passes are refused under the drafters' reason, and its layers
// are its own, never the target's dense layers (a cap of 0 layers beside it asks nothing of a target that has none).
// Per-layer inputs (E2B's and E4B's) take ordinary passes too.
void new_kinds_in_descriptor_checks() {
  AssistantDesc a;
  BackendOptions options;
  options.prefill_layer_major = 256;
  auto plan = plan_offload(a.desc, options);
  require(plan.layer_major_refusal && std::string(plan.layer_major_refusal) == "an MTP, EAGLE-4 or DV drafter",
          "layer-major passes are refused beside a kv-shared MTP drafter, as beside MTP");
  options.gpu_layers = 0;
  plan = plan_offload(a.desc, options);
  require(plan.stream.blocks.empty() && !plan.stream_refusal,
          "a kv-shared MTP drafter's layers are drafter blocks: no target layer was asked to stream");
  flyx_block inputs{};
  inputs.kind = FLYX_BLOCK_PER_LAYER_INPUT;
  flyx_model_desc d{};
  d.blocks = &inputs;
  d.n_blocks = 1;
  options.gpu_layers = INT_MAX;
  plan = plan_offload(d, options);
  require(plan.layer_major_refusal && std::string(plan.layer_major_refusal) == "per-layer inputs",
          "layer-major passes are refused beside per-layer inputs");
}

// An MLP body (body_only: a hyper-connection's) is a plain MLP.  Its paths run SwiGLU and write down's rows, so one of
// another activation, with a norm after down, an out scale or a per-layer stage is refused at load (bind's mlp() and
// supported(), under one text), not run as a plain one.
void mlp_body_stages() {
  flyx_bmodel m;
  MlpBlock f;
  f.hidden = f.inter = 64;
  f.body_only = true;
  std::string why;
  require(supported(&m, f, &why), "a plain MLP body");
  auto refused = [&](const MlpBlock& body, const char* what) {
    require(!supported(&m, body, &why) && why.find("an MLP body (body_only)") != std::string::npos, what);
  };
  static float one = 1.f;  // only the pointers' presence is read
  MlpBlock g = f;
  g.act = FLYX_MOE_GELU_TANH;
  refused(g, "a GELU MLP body is refused");
  g = f;
  g.post_norm.w = &one;
  refused(g, "an MLP body with a norm after down is refused");
  g.out_scale = &one;
  refused(g, "an MLP body with an out scale is refused");
  g = f;
  g.per_layer = 0;
  refused(g, "an MLP body with a per-layer stage is refused");
  g.body_only = false;
  require(supported(&m, g, &why), "the same stage on an MLP that adds to the residual");
}

// The estimate keeps its session and pass sizing beside the two block kinds Gemma 4 adds: per-layer inputs (E2B's and
// E4B's; a pass holds them a row, RowBufs::pli) and a kv-shared MTP drafter with its layers (the assistant).  Unsized
// (shape_blocks stops at a kind it has no case for) the estimate falls back to its runtime floor and the load opens
// short, as it did for the vision kinds.  The description offers no split: its attention has no k and v of its own.
void new_kinds_session_estimates() {
  // The per-layer dim is wide enough that a pass's rows of it (768 rows between the two sizes the estimate's line goes
  // through: 3 MiB) outgrow the mapping granule the prefill buffers are rounded to.
  constexpr int H = 256, I = 512, V = 64, D = 1024, AH = 64, AI = 128;  // the target's, per-layer dim, the drafter's
  auto view = [](const char* name, int rows, int cols) {
    return flyx_tensor_view{name, FLYX_DT_BF16, 2, {rows, cols}, nullptr, size_t(rows) * cols * 2, nullptr, 0, nullptr};
  };
  const flyx_tensor_view gate = view("gate", I, H), down = view("down", H, I);
  const flyx_tensor_view pl_gate = view("per_layer_gate", D, H), pl_proj = view("per_layer_proj", H, D);
  const flyx_tensor_view table = view("per_layer_table", V, D), proj = view("per_layer_model_proj", D, H);
  const flyx_tensor_view q = view("q", AH, AH), a_gate = view("assistant_gate", AI, AH);
  const flyx_tensor_view a_down = view("assistant_down", AH, AI);
  const flyx_tensor_view pre = view("pre_proj", AH, 2 * H), post = view("post_proj", H, AH);
  const flyx_weight weights[] = {{&gate},   {&gate},   {&down}, {&pl_gate}, {&pl_proj}, {&table}, {&proj},
                                 {&q},      {&q},      {&a_gate}, {&a_gate}, {&a_down},  {&pre},   {&post}};
  flyx_state states[2]{};  // the drafter's, from n_blocks 5
  states[0].kind = FLYX_STATE_KV;  // the target's cache its layer reads
  states[0].layers = states[0].n_kv = 1;
  states[0].head_dim = AH;
  states[1].kind = FLYX_STATE_RING;
  states[1].width = H;
  flyx_block blocks[5]{};
  blocks[0].kind = FLYX_BLOCK_MLP;  // the target's MLP, from n_blocks 2 with its per-layer stage
  flyx_mlp_block& f = blocks[0].mlp;
  f.hidden = H, f.inter = I;
  f.gate = 0, f.up = 1, f.down = 2;
  blocks[1].kind = FLYX_BLOCK_PER_LAYER_INPUT;
  flyx_per_layer_input_block& p = blocks[1].per_layer_input;
  p.hidden = H, p.layers = 1, p.dim = D, p.vocab = V;
  p.table = 5, p.proj = 6;
  blocks[2].kind = FLYX_BLOCK_ATTN;  // the drafter's layer: q and o alone, on the target's K/V
  flyx_attn_block& a = blocks[2].attn;
  a.hidden = a.head_dim = AH;
  a.n_heads = a.n_kv = 1;
  a.kv_shared = 1;
  a.q = 7, a.o = 8, a.k = a.v = -1;
  a.kv = 0;
  a.norm.w = a.q_norm.w = a.k_norm.w = a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
  blocks[3].kind = FLYX_BLOCK_MLP;
  blocks[3].mlp.hidden = AH, blocks[3].mlp.inter = AI;
  blocks[3].mlp.gate = 9, blocks[3].mlp.up = 10, blocks[3].mlp.down = 11;
  blocks[3].mlp.norm.w = -1;
  blocks[4].kind = FLYX_BLOCK_KV_SHARED_MTP;
  flyx_kv_shared_mtp_block& g = blocks[4].kv_shared_mtp;
  g.hidden = AH, g.target_hidden = H, g.vocab = V;
  g.first_layer = 2, g.layers = 1;
  g.pre_proj = 12, g.post_proj = 13;
  g.embed = g.head = g.target_head = g.centroids = g.token_order = -1;
  g.ring = 1;
  flyx_model_desc desc{};
  desc.hidden = H;
  desc.vocab = V;
  desc.weights = weights;
  desc.n_weights = 14;
  desc.states = states;
  desc.blocks = blocks;
  flyx_open_options opts{};
  // A session's device bytes are whole mapping granules (seq_size rounds its arena up), so a few buffers more may
  // leave them as they were.  The context makes the cache the drafter's layer reads (alone of its row size: whole on
  // the device, K's and V's rows of every position) several granules of 2 MiB, which no rounding hides.
  opts.max_ctx = 32768;
  const uint64_t cache = 2ull * uint64_t(opts.max_ctx) * AH * sizeof(uint16_t);
  flyx_load_estimate text{}, layered{}, drafted{};
  desc.n_blocks = 1;
  require(estimate_load(&desc, &opts, 0, 0, &text) == 0 && text.session_bytes > 0 && text.prefill_row_bytes > 0,
          "a text model's estimate sizes its session and passes");
  f.has_post_norm = f.has_per_layer = 1;
  f.per_layer_input = 1, f.per_layer_index = 0;
  f.per_layer_gate = 3, f.per_layer_proj = 4;
  desc.n_blocks = 2;
  require(estimate_load(&desc, &opts, 0, 0, &layered) == 0 && layered.session_bytes > 0 &&
              layered.prefill_row_bytes > text.prefill_row_bytes,
          "per-layer inputs keep the estimate's sizing, a pass holding them a row");
  require(layered.dense_layers == 0 && layered.experts_per_layer == 0, "per-layer inputs offer no split");
  desc.n_blocks = 5;
  desc.n_states = 2;
  // larger by the cache, less at most a granule of the smaller session's rounding
  require(estimate_load(&desc, &opts, 0, 0, &drafted) == 0 &&
              drafted.session_bytes + drafted.kv_mapping_granularity > layered.session_bytes + cache &&
              drafted.prefill_row_bytes > 0 && drafted.draft_weights_bytes > 0,
          "a kv-shared MTP drafter keeps the estimate's sizing, its session holding the cache its layer reads");
  require(drafted.dense_layers == 0 && drafted.experts_per_layer == 0,
          "a drafter's layers on another block's K/V offer no split");
}

// A core reader of the model file for the loader's copies (flyx_file_reads): each range served from a copy of its
// bytes, and what it was asked kept.
struct FakeFileReads {
  flyx_file_reads abi{};
  int64_t next = 1;
  std::map<int64_t, std::vector<uint8_t>> live;               // begun and not ended
  std::vector<std::pair<const uint8_t*, uint64_t>> begun;     // the ranges, in the order begun
  int waits = 0, ended = 0, bad_ends = 0;
  FakeFileReads() {
    abi.ctx = this;
    abi.begin = [](void* c, const void* src, uint64_t bytes) -> int64_t {
      auto& f = *static_cast<FakeFileReads*>(c);
      const auto* p = static_cast<const uint8_t*>(src);
      f.begun.push_back({p, bytes});
      f.live[f.next] = std::vector<uint8_t>(p, p + bytes);
      return f.next++;
    };
    abi.wait = [](void* c, int64_t t) -> const void* {
      auto& f = *static_cast<FakeFileReads*>(c);
      ++f.waits;
      const auto it = f.live.find(t);
      return it == f.live.end() ? nullptr : it->second.data();
    };
    abi.end = [](void* c, int64_t t) {
      auto& f = *static_cast<FakeFileReads*>(c);
      ++f.ended;
      if (!f.live.erase(t)) ++f.bad_ends;
    };
  }
};

// The planes WeightLoader::expert_mat stages for MXFP4 experts with MXFP8 or 8-bit inputs, as the host packs them:
// gpt-oss's gate and up stacked expert by expert, random blocks (every exponent), K 2880 (90 units: E8M0 rows of 96
// bytes, 6 of them zeros), more rows than a staging slot holds in every mode (in each, a chunk starting inside an
// expert's gate rows and one inside its up rows, the last one short).  Every pass MXFP8: no scales; 8-bit rounds: the
// scales beside the exponents; q8: no exponents.  Through the mapping and through the core's reads of the file
// (flyx_file_reads, the stack queued ahead by expert_ahead as bind's moe_ahead queues it; gguf_cuda_load_reads checks
// that what moe_ahead queues is taken): there each staging chunk is at most one run of gate's rows and one of up's (the
// last, up's alone), every byte of both read once, every range begun before the copy and taken by it (waited for and
// given back), and the same planes from the core's bytes alone: the mapping's are inverted while the copy runs.
void expert_staging() {
  constexpr size_t E = 3, N = 14600, K = 2880, units = K / 32, pitch = 96, file_row = units * 17, rows = E * 2 * N;
  require(mxfp4_e8_pitch(int(K)) == int(pitch), "E8M0 rows of 90 units on 96 bytes");
  std::vector<uint8_t> gate(E * N * file_row), up(gate.size());
  uint32_t h = 2166136261u;
  for (auto* v : {&gate, &up})
    for (uint8_t& b : *v) b = uint8_t((h = h * 1664525u + 1013904223u) >> 24);
  // the stack's rows as the host packs them: expert e's gate rows, then its up rows
  std::vector<uint8_t> codes(rows * units * 16), e8(rows * pitch, 0);
  std::vector<uint16_t> scales(rows * units);
  for (size_t r = 0; r < rows; ++r) {
    const size_t e = r / (2 * N), j = r % (2 * N);
    const uint8_t* src = (j < N ? gate : up).data() + (e * N + j % N) * file_row;
    blocks_pack(FLYX_DT_GGML_MXFP4, src, units, codes.data() + r * units * 16, scales.data() + r * units);
    blocks_e8m0(src, units, e8.data() + r * pitch);
  }
  for (int act : {FLYX_ACT_MXFP8, FLYX_ACT_MXFP8_Q8, FLYX_ACT_Q8}) {
    const int64_t shape[3] = {int64_t(E), int64_t(N), int64_t(K)};
    flyx_tensor_view vg{"gate", FLYX_DT_GGML_MXFP4, 3, {shape[0], shape[1], shape[2]}, gate.data(), gate.size()};
    flyx_tensor_view vu{"up", FLYX_DT_GGML_MXFP4, 3, {shape[0], shape[1], shape[2]}, up.data(), up.size()};
    flyx_weight ws[2] = {{&vg, nullptr, nullptr, act}, {&vu, nullptr, nullptr, act}};
    flyx_model_desc d{};
    d.weights = ws;
    d.n_weights = 2;
    for (const bool core_reads : {false, true}) {
      const std::string how = core_reads ? ", from the core's reads" : "";
      FakeFileReads fake;
      flyx_bmodel m;
      if (core_reads) m.file_reads = &fake.abi;
      WeightLoader loader(&m, d);
      // The core's reads: the stack queued ahead, then the mapping's bytes inverted while the copy runs, so that a
      // range begun only by the copy or a row read from the mapping stages wrong planes.
      auto invert = [&] {
        for (auto* v : {&gate, &up})
          for (uint8_t& b : *v) b = uint8_t(~b);
      };
      std::vector<std::pair<const uint8_t*, uint64_t>> ahead;  // the ranges begun before the copy
      if (core_reads) {
        loader.expert_ahead(std::vector<int>{0, 1}, int(E), false);
        ahead = fake.begun;
        invert();
      }
      std::shared_ptr<ColdMatrix> cold;
      const ExpertMat em = loader.expert_mat(std::vector<int>{0, 1}, int(E), false, cold);
      loader.finish();
      if (core_reads) invert();
      const size_t slot_rows =
          (kLoadSlotBytes - (act == FLYX_ACT_Q8 ? 16 : 32)) /
          (units * 16 + (act == FLYX_ACT_MXFP8 ? 0 : units * 2) + (act == FLYX_ACT_Q8 ? 0 : pitch));
      bool in_gate = false, in_up = false;  // a chunk starting inside an expert's gate rows, one inside its up rows
      for (size_t r0 = slot_rows; r0 < rows; r0 += slot_rows) {
        in_gate = in_gate || (r0 % (2 * N) && r0 % (2 * N) < N);
        in_up = in_up || r0 % (2 * N) > N;
      }
      const size_t last = (rows - 1) / slot_rows * slot_rows;  // the last chunk's first row
      require(rows > 2 * slot_rows && rows % slot_rows && in_gate && in_up && last % (2 * N) >= N &&
                  last / (2 * N) == E - 1,
              "chunks starting inside an expert's gate rows and inside its up rows, the last one up's rows alone");
      auto plane = [](const void* dev_ptr, size_t bytes) {
        std::vector<uint8_t> v(bytes);
        CK(cudaMemcpy(v.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost));
        return v;
      };
      const auto* sb = reinterpret_cast<const uint8_t*>(scales.data());
      const std::vector<uint8_t> scale_bytes(sb, sb + scales.size() * sizeof(uint16_t));
      require(size_t(em.n_experts) == E && size_t(em.N) == 2 * N && plane(em.blk.data, codes.size()) == codes,
              ("the staged codes" + how).c_str());
      require(act == FLYX_ACT_MXFP8 ? !em.blk.scales : plane(em.blk.scales, scale_bytes.size()) == scale_bytes,
              ("the staged scales, where rounds read them" + how).c_str());
      require(act == FLYX_ACT_Q8 ? !em.blk.e8 : plane(em.blk.e8, e8.size()) == e8,
              ("the staged E8M0 exponents, rows of 96 bytes ending in zeros" + how).c_str());
      if (!core_reads) continue;
      // Each chunk's run of gate's rows, then of up's (where it has any: the last chunk is up's rows alone), in the
      // order begun; each tensor's runs end to end over its bytes.
      std::vector<std::pair<const uint8_t*, uint64_t>> runs;
      size_t next[2] = {0, 0};  // each tensor's rows read so far
      bool tiled = true;
      for (size_t r0 = 0; r0 < rows; r0 += slot_rows) {
        for (const int part : {0, 1}) {
          size_t first = rows, n = 0;
          for (size_t r = r0; r < std::min(rows, r0 + slot_rows); ++r) {
            const size_t e = r / (2 * N), j = r % (2 * N);
            if ((j >= N) != (part == 1)) continue;
            first = std::min(first, e * N + j % N);
            ++n;
          }
          if (!n) continue;
          tiled = tiled && first == next[part];
          next[part] = first + n;
          runs.push_back({(part ? up : gate).data() + first * file_row, n * file_row});
        }
      }
      require(tiled && next[0] * file_row == gate.size() && next[1] * file_row == up.size() && fake.begun == runs,
              "the core's reads: each chunk one run of gate's rows and one of up's, every byte of both once");
      require(ahead == runs, "the core's reads: every range begun before the copy (the stack queued ahead)");
      require(fake.waits == int(fake.begun.size()) && fake.ended == int(fake.begun.size()) && !fake.bad_ends &&
                  fake.live.empty(),
              "the core's reads: each range queued ahead taken (waited for) and given back once");
    }
  }
}

// The MXFP4 pass kernels' offsets in 32 bits (kernel_limits, before a load allocates): with MXFP8 inputs the experts'
// codes and a prefill pass's staged rows under 4 GiB; with bf16 inputs, and 8-bit ones where every MoE block's down
// experts are MXFP4 (moe_mxfp4_pass_offsets_fit), the experts' units of 32 values at most 2^32 - 1 and a pass's staged
// values, as many pairs a row as the model's largest top_k, under 2^32 - 1; and bf16 or MXFP8 inputs on MXFP4 experts
// kept packed alone (mxfp4_inputs).  Shapes alone: nothing is read or allocated.
void mxfp4_pass_limits() {
  flyx_tensor_view gu{"gate_up", FLYX_DT_GGML_MXFP4, 3, {128, 2 * 2880, 2880}};
  flyx_tensor_view dn{"down", FLYX_DT_GGML_MXFP4, 3, {128, 2880, 2880}};
  flyx_weight ws[2] = {{&gu, nullptr, nullptr, FLYX_ACT_MXFP8}, {&dn, nullptr, nullptr, FLYX_ACT_MXFP8}};
  flyx_block blocks[2]{};
  flyx_block& b = blocks[1];
  b.kind = FLYX_BLOCK_MOE;
  b.moe.hidden = b.moe.inter = 2880;
  b.moe.n_experts = 128;
  b.moe.top_k = 4;
  b.moe.gate_up = 0, b.moe.down = 1;
  b.moe.gate = b.moe.up = b.moe.post_conv = -1;
  b.moe.act = FLYX_MOE_SWIGLU_OAI;  // gpt-oss's
  b.moe.act_alpha = 1.702f;
  b.moe.act_limit = 7.f;
  flyx_model_desc d{};
  d.weights = ws;
  d.n_weights = 2;
  d.blocks = &b;
  d.n_blocks = 1;
  std::string why;
  int row_limit;
  auto limit = [&](const flyx_model_desc& desc) {
    row_limit = 65535;
    return kernel_limits(desc, &row_limit, &why);
  };
  require(limit(d), "gpt-oss-120b's experts with MXFP8 inputs (1.06 GB of codes a matrix)");
  b.moe.n_experts = 1024;  // 8.5 GB of codes
  require(!limit(d) && why.find("32-bit") != std::string::npos, "experts' codes past 4 GiB");
  for (auto& w : ws) w.activations = FLYX_ACT_MXFP8_Q8;
  require(!limit(d), "... with MXFP8 inputs in passes alone");
  for (auto& w : ws) w.activations = FLYX_ACT_Q8;
  require(limit(d), "... with 8-bit inputs: 531 million units of 32 values, under 2^32");
  for (auto& w : ws) w.activations = FLYX_ACT_MXFP8;
  b.moe.n_experts = 64;
  b.moe.top_k = 64;
  b.moe.inter = 8192;
  require(limit(d) && row_limit == 8191, "MXFP8 staged down rows stay within 32-bit offsets");
  b.moe.inter = 2048;
  require(limit(d) && row_limit == 32767, "smaller MXFP8 staged down rows allow a wider pass");

  // bf16 and 8-bit inputs: the units of gate|up's E x 2 I rows of H values, the staged values of the pass's rows
  // of top_k pairs (H a pair for gate|up, I for down; top_k the largest of the model's MoE blocks)
  for (int act : {FLYX_ACT_BF16, FLYX_ACT_Q8}) {
    const std::string in = act == FLYX_ACT_BF16 ? "bf16" : "8-bit";
    for (auto& w : ws) w.activations = act;
    auto refused = [&](const char* gemm, const std::string& what) {
      const bool r = !limit(d) && why.find("32-bit") != std::string::npos &&
                     why.find(in + " inputs") != std::string::npos && why.find(gemm) != std::string::npos;
      require(r, (in + " inputs: " + what + " refused").c_str());
    };
    auto fits = [&](const std::string& what) { require(limit(d), (in + " inputs: " + what).c_str()); };
    b.moe.hidden = b.moe.inter = 2880, b.moe.n_experts = 128, b.moe.top_k = 4;
    fits("gpt-oss-120b's experts");
    b.moe.n_experts = 4096, b.moe.inter = 1024, b.moe.hidden = 16384;  // 4096 x 2048 rows of 512 units: 2^32
    refused("gate|up", "experts of 2^32 units of 32 values");
    b.moe.hidden = 16352;  // 511 units a row: 4,286,578,688
    fits("experts of fewer than 2^32 units");
    b.moe.n_experts = 128, b.moe.hidden = 2880, b.moe.inter = 4096, b.moe.top_k = 64;  // 2^14 x 64 x 4096: 2^32
    require(limit(d) && row_limit == 16383, "staged MXFP4 down offsets limit the pass width");
    b.moe.inter = 4064;
    fits("a pass's fewer than 2^32 - 1 values staged");
    // a block of few values whose top_k is the model's largest: every block's pass stages that many pairs a row
    flyx_block& a = blocks[0];
    a = b;
    a.moe.hidden = a.moe.inter = 64, a.moe.top_k = 64;
    b.moe.hidden = 4096, b.moe.inter = 2048, b.moe.top_k = 4;  // its own top_k: 2^28 values; the model's: 2^32
    fits("a pass's values at the block's own top_k");
    d.blocks = blocks, d.n_blocks = 2;
    require(limit(d) && row_limit == 16383, "a different block's larger top_k also limits the pass width");
    d.blocks = &b, d.n_blocks = 1;
  }
  // Beside a MoE block whose down experts are of another type (Q8_0), no pass takes moe_mxfp4_q8_pass
  // (MoeScratch::mxfp4_passes): 8-bit inputs on MXFP4 experts past its offsets load (the GGML blocks kernels take
  // them), and are refused once every block's down experts are MXFP4; bf16 inputs, the pass kernels' in any model, are
  // refused beside them too
  {
    flyx_tensor_view q8_down{"down_q8", FLYX_DT_GGML_Q8_0, 3, {4096, 16384, 1024}};
    flyx_weight mixed[3] = {{&gu, nullptr, nullptr, FLYX_ACT_Q8}, {&dn, nullptr, nullptr, FLYX_ACT_Q8},
                            {&q8_down, nullptr, nullptr, FLYX_ACT_Q8}};
    flyx_block two[2] = {b, b};
    for (flyx_block& x : two)  // gate|up: 4096 x 2048 rows of 512 units, 2^32
      x.moe.n_experts = 4096, x.moe.inter = 1024, x.moe.hidden = 16384, x.moe.top_k = 4;
    two[0].moe.down = 2;
    flyx_model_desc mixed_d = d;
    mixed_d.weights = mixed, mixed_d.n_weights = 3, mixed_d.blocks = two, mixed_d.n_blocks = 2;
    require(limit(mixed_d),
            "8-bit inputs past the pass kernels' offsets beside Q8_0 down experts: loads");
    two[0].moe.down = 1;
    require(!limit(mixed_d) && why.find("8-bit inputs") != std::string::npos &&
                why.find("32-bit") != std::string::npos,
            "... and refused with every block's down experts MXFP4");
    two[0].moe.down = 2;
    mixed[0].activations = mixed[1].activations = FLYX_ACT_BF16;
    require(!limit(mixed_d) && why.find("bf16 inputs") != std::string::npos &&
                why.find("32-bit") != std::string::npos,
            "bf16 inputs past them beside Q8_0 down experts: refused");
  }
  // moe_mxfp4_pass_offsets_fit at its edges: 2^32 - 1 units fit and 2^32 do not; 2^32 - 2 staged values fit, and
  // 2^32 - 1 do not (~0u marks a row past a task's)
  require(moe_mxfp4_pass_offsets_fit(65537, 65535, 32, 1, 1) && !moe_mxfp4_pass_offsets_fit(65536, 65536, 32, 1, 1),
          "moe_mxfp4_pass_offsets_fit: 2^32 - 1 units fit, 2^32 do not");
  require(moe_mxfp4_pass_offsets_fit(1, 1, 2, 2147483647, 1) && !moe_mxfp4_pass_offsets_fit(1, 1, 65535, 65537, 1) &&
              !moe_mxfp4_pass_offsets_fit(1, 1, 65535, 1, 65537),
          "moe_mxfp4_pass_offsets_fit: 2^32 - 2 staged values fit, 2^32 - 1 do not");
  require(!moe_mxfp4_pass_offsets_fit(-1, 1, 32, 1, 1) && !moe_mxfp4_pass_offsets_fit(1, 1, 32, 1, int64_t(1) << 32),
          "moe_mxfp4_pass_offsets_fit: negative or past 32 bits, refused");

  b.moe.hidden = b.moe.inter = 2880, b.moe.n_experts = 128, b.moe.top_k = 4;
  for (int act : {FLYX_ACT_BF16, FLYX_ACT_MXFP8, FLYX_ACT_MXFP8_Q8}) {
    for (auto& w : ws) w.activations = act;
    require(!mxfp4_inputs(d, false, &why) && why.find("blocks=bf16") != std::string::npos,
            "bf16 and MXFP8 inputs on MXFP4 experts decoded at load (blocks=bf16): refused");
    require(mxfp4_inputs(d, true, &why) == (act == FLYX_ACT_BF16 || moe_mxfp4_mxfp8_supported()),
            "bf16 and MXFP8 inputs on MXFP4 experts kept packed");
    // Other models' MXFP4 experts take the GGML blocks' expert kernels, which take neither: refused at load, saying
    // so (main had no such inputs for them).
    for (const int other : {FLYX_MOE_SWIGLU, FLYX_MOE_SITU}) {
      b.moe.act = other;
      why.clear();
      require(!mxfp4_inputs(d, true, &why) && why.find("gpt-oss's MXFP4 experts' alone") != std::string::npos &&
                  why.find("GGML blocks' expert kernels") != std::string::npos,
              "bf16 and MXFP8 inputs on MXFP4 experts of SwiGLU or SiTU (Qwen4's, Inkling-2's): refused");
    }
    b.moe.act = FLYX_MOE_SWIGLU_OAI;
  }
  // Gate and up run apart (separate_gate_up: a Qwen4-35B-A3B MXFP4_MOE file's), MXFP4 all three: refused too.
  flyx_tensor_view gate{"gate", FLYX_DT_GGML_MXFP4, 3, {256, 512, 2048}};
  flyx_tensor_view up{"up", FLYX_DT_GGML_MXFP4, 3, {256, 512, 2048}};
  flyx_tensor_view down{"down", FLYX_DT_GGML_MXFP4, 3, {256, 2048, 512}};
  flyx_weight apart[3] = {{&gate, nullptr, nullptr, FLYX_ACT_BF16}, {&up, nullptr, nullptr, FLYX_ACT_BF16},
                          {&down, nullptr, nullptr, FLYX_ACT_BF16}};
  flyx_block q{};
  q.kind = FLYX_BLOCK_MOE;
  q.moe.hidden = 2048;
  q.moe.inter = 512;
  q.moe.n_experts = 256;
  q.moe.top_k = 8;
  q.moe.separate_gate_up = 1;
  q.moe.gate = 0, q.moe.up = 1, q.moe.down = 2;
  q.moe.gate_up = q.moe.post_conv = -1;
  flyx_model_desc qd{};
  qd.weights = apart;
  qd.n_weights = 3;
  qd.blocks = &q;
  qd.n_blocks = 1;
  require(!mxfp4_inputs(qd, true, &why) && why.find("gpt-oss's MXFP4 experts' alone") != std::string::npos,
          "bf16 inputs on a Qwen4-35B-A3B-shaped MXFP4 MoE layer (SwiGLU, gate and up run apart): refused");
  for (auto& w : apart) w.activations = FLYX_ACT_Q8;
  require(mxfp4_inputs(qd, true, &why), "... its 8-bit inputs (the GGML blocks' kernels) load");
  // gpt-oss's layer as its file stores it, gate and up apart (stacked at load): the pass kernels' where its up is MXFP4
  // as well as its gate, not beside an up of Q8_0.
  q.moe.act = FLYX_MOE_SWIGLU_OAI;
  q.moe.separate_gate_up = 0;
  for (auto& w : apart) w.activations = FLYX_ACT_BF16;
  require(mxfp4_pass_moe(qd, q.moe, true) && mxfp4_inputs(qd, true, &why),
          "the clamped SwiGLU, gate and up apart in the file, all three MXFP4: the pass kernels, bf16 inputs load");
  flyx_tensor_view up_q8{"up", FLYX_DT_GGML_Q8_0, 3, {256, 512, 2048}};
  apart[1] = {&up_q8, nullptr, nullptr, FLYX_ACT_Q8};
  why.clear();
  require(!mxfp4_pass_moe(qd, q.moe, true) && !mxfp4_inputs(qd, true, &why) &&
              why.find("gpt-oss's MXFP4 experts' alone") != std::string::npos,
          "... its gate MXFP4 beside an up of Q8_0: not the pass kernels' (the up checked too), bf16 inputs refused");
}

// The MoE layers the MXFP4 expert pass kernels take (mxfp4_pass_moe: gpt-oss's, MXFP4 experts with the clamped
// SwiGLU, gate and up stacked or fused), and the automatic prefill passes wider than the engine's own the tuning tables
// name for them (wide_prefill_for, the load estimate's wide_prefill_rows / wide_prefill_free, ABI 88): gpt-oss-120b's
// shape (128 experts, 4 a token: 256 rows an expert of an 8192-row pass) and gpt-oss-20b's (32, 4: 1024 rows) on the
// RTX PRO 6000 (its workstation edition inheriting it) and the H100; none on the GPUs whose tables name none (the RTX
// 5090, the L40S, the A100, the defaults), and none for every other MoE model whatever its shape: a Qwen4-35B-A3B
// MXFP4_MOE file's (SwiGLU, gate and up run apart, 256 experts, 8 a token: 256 rows too), SiTU or SwiGLU experts at
// gpt-oss's shape, a gate of MXFP4 beside an up of Q8_0, a down of Q8_0, experts decoded at load (blocks=bf16), a model
// with one such layer among others, and layers of two shapes.  Descriptions alone.
void wide_prefill_rules() {
  // The least memory gpt-oss's weights left where its 8192-row passes measured faster (rtxpro6000.toml, h100sxm.toml).
  constexpr double kRtxPro6000Oss120Gb = 24.69, kRtxPro6000Oss20Gb = 48.42, kH100Oss120Gb = 16.2, kH100Oss20Gb = 48.23;
  flyx_tensor_view mxfp4{"mxfp4", FLYX_DT_GGML_MXFP4, 3, {128, 64, 64}};
  flyx_tensor_view q8{"q8", FLYX_DT_GGML_Q8_0, 3, {128, 64, 64}};
  const flyx_weight ws[2] = {{&mxfp4}, {&q8}};
  enum : int32_t { kMx = 0, kQ8 = 1 };
  // A layer of e experts, k a token: gate and up stacked at load (apart, not run apart), fused (gate_up), or run
  // apart.
  auto layer = [](int e, int k, int act, int32_t gate, int32_t up, int32_t down, bool fused = false,
                  bool separate = false) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    b.moe.n_experts = e;
    b.moe.top_k = k;
    b.moe.act = act;
    b.moe.separate_gate_up = separate;
    b.moe.gate_up = fused ? gate : -1;
    b.moe.gate = fused ? -1 : gate;
    b.moe.up = fused ? -1 : up;
    b.moe.down = down;
    return b;
  };
  auto desc_of = [&](const std::vector<flyx_block>& blocks) {
    flyx_model_desc d{};
    d.weights = ws;
    d.n_weights = 2;
    d.blocks = blocks.data();
    d.n_blocks = int(blocks.size());
    return d;
  };
  const int oai = FLYX_MOE_SWIGLU_OAI;
  flyx_block attn{};
  attn.kind = FLYX_BLOCK_ATTN;
  const flyx_block l120 = layer(128, 4, oai, kMx, kMx, kMx), l20 = layer(32, 4, oai, kMx, kMx, kMx);
  const std::vector<flyx_block> oss120 = {attn, l120, attn, l120}, oss20 = {attn, l20, attn, l20};
  const std::vector<flyx_block> fused = {layer(128, 4, oai, kMx, -1, kMx, true)};
  struct Other {
    const char* what;
    std::vector<flyx_block> blocks;
  };
  const Other others[] = {
      {"a Qwen4-35B-A3B MXFP4_MOE file's layers (SwiGLU, gate and up run apart; 256 experts, 8 a token)",
       {layer(256, 8, FLYX_MOE_SWIGLU, kMx, kMx, kMx, false, true),
        layer(256, 8, FLYX_MOE_SWIGLU, kMx, kMx, kMx, false, true)}},
      {"SiTU experts (Inkling-2's activation) at gpt-oss-120b's shape",
       {layer(128, 4, FLYX_MOE_SITU, kMx, -1, kMx, true)}},
      {"SwiGLU experts stacked at load at gpt-oss-120b's shape", {layer(128, 4, FLYX_MOE_SWIGLU, kMx, kMx, kMx)}},
      {"the clamped SwiGLU with gate and up run apart", {layer(128, 4, oai, kMx, kMx, kMx, false, true)}},
      {"an MXFP4 gate beside a Q8_0 up", {layer(128, 4, oai, kMx, kQ8, kMx)}},
      {"a Q8_0 gate beside an MXFP4 up", {layer(128, 4, oai, kQ8, kMx, kMx)}},
      {"a Q8_0 down", {layer(128, 4, oai, kMx, kMx, kQ8)}},
      {"one such layer among others", {l120, layer(128, 4, FLYX_MOE_SWIGLU, kMx, kMx, kMx)}},
      {"no MoE layer", {attn}},
  };
  for (const Other& o : others)
    require(!mxfp4_pass_model(desc_of(o.blocks), true), (std::string(o.what) + ": the GGML blocks' kernels").c_str());
  require(mxfp4_pass_model(desc_of(oss120), true) && mxfp4_pass_model(desc_of(oss20), true) &&
              mxfp4_pass_model(desc_of(fused), true),
          "gpt-oss's layers (gate and up stacked at load, or fused): the MXFP4 expert pass kernels");
  require(!mxfp4_pass_model(desc_of(oss120), false), "gpt-oss's layers decoded at load (blocks=bf16): not");

  auto wide = [&](const std::vector<flyx_block>& blocks, const char* table, bool packed = true) {
    BackendOptions o;
    o.packed_blocks = packed;
    o.kernels.tuning = table ? gemm_tuning_named(table) : -1;
    require(!table || o.kernels.tuning >= 0, (std::string("the table ") + (table ? table : "") + " exists").c_str());
    int32_t rows = -1;
    uint64_t free_bytes = 1;
    const bool named = wide_prefill_for(desc_of(blocks), o, &rows, &free_bytes);
    require(named == (rows > 0) && (named || (rows == 0 && free_bytes == 0)), "none is rows 0 and 0 bytes");
    return std::pair<int32_t, uint64_t>{rows, free_bytes};
  };
  const auto gb = [](double g) { return uint64_t(std::llround(g * 1e9)); };
  for (const char* rtx : {"rtxpro6000", "rtxpro6000ws"}) {
    require(wide(oss120, rtx) == std::pair<int32_t, uint64_t>{8192, gb(kRtxPro6000Oss120Gb)},
            (std::string(rtx) + ": gpt-oss-120b 8192 rows from the memory measured").c_str());
    require(wide(oss20, rtx) == std::pair<int32_t, uint64_t>{8192, gb(kRtxPro6000Oss20Gb)},
            (std::string(rtx) + ": gpt-oss-20b 8192 rows from the memory measured").c_str());
  }
  require(wide(oss120, "h100sxm") == std::pair<int32_t, uint64_t>{8192, gb(kH100Oss120Gb)},
          "h100sxm: gpt-oss-120b from the memory measured");
  require(wide(oss20, "h100sxm") == std::pair<int32_t, uint64_t>{8192, gb(kH100Oss20Gb)},
          "h100sxm: gpt-oss-20b from the memory measured");
  require(wide(fused, "rtxpro6000").first == 8192,
          "gpt-oss-120b's shape with gate|up fused in the file: the same rule");
  for (const char* none : {"rtx5090", "l40s", "a100pcie40gb", "l4", "rtx4090", static_cast<const char*>(nullptr)})
    require(wide(oss120, none).first == 0 && wide(oss20, none).first == 0,
            (std::string(none ? none : "the defaults") + ": no wider passes for gpt-oss").c_str());
  for (const Other& o : others)
    for (const char* t : {"rtxpro6000", "h100sxm"})
      require(wide(o.blocks, t).first == 0, (std::string(o.what) + " on " + t + ": the engine's own rule").c_str());
  require(wide(oss120, "rtxpro6000", false).first == 0, "blocks=bf16: the engine's own rule");
  const std::vector<flyx_block> two_shapes = {layer(128, 4, oai, kMx, kMx, kMx), layer(32, 4, oai, kMx, kMx, kMx)};
  require(mxfp4_pass_model(desc_of(two_shapes), true) && wide(two_shapes, "rtxpro6000").first == 0,
          "MXFP4 pass layers of two shapes: the engine's own rule");
  const std::vector<flyx_block> between = {layer(96, 4, oai, kMx, kMx, kMx)};  // 341.3 rows an expert
  require(wide(between, "rtxpro6000").first == 0, "a shape between the rules' (96 experts, 4 a token): none");
}

// The bf16 MXFP4 expert passes' tasks the tuning tables name (mxfp4_bf16_pass: moe_mxfp4_bf16_pass_plan, and
// moe_task_room, which sizes MoeScratch::tasks at load by the same rule), at gpt-oss-20b's shape (32 experts, 4 a
// token) and gpt-oss-120b's (128): the defaults' (two classes in passes of 896 rows or more whose experts average up to
// 240 rows, else one size, 32-row tasks up to 112 rows an expert, 64 up to 160, 128 past) on every GPU whose table
// names none, the RTX PRO 6000's (its table naming the defaults over the RTX 5090's it inherits) and its workstation
// edition's; the RTX 5090's (one size, 32 up to 80 rows an expert, 64 past: no two classes, no 128-row tasks) on it and
// the RTX 5070, whose table inherits it.
void bf16_pass_rules() {
  struct Want {
    int n, tok;  // the plan's classes; one class's rows a task
  };
  auto plan = [](int t, int rows, int experts) {
    const MoeTaskPlan p = moe_mxfp4_bf16_pass_plan(t, rows * 4, experts, rows);
    return Want{p.n, p.n == 1 ? p.tok[0] : 0};
  };
  auto same = [](Want a, Want b) { return a.n == b.n && a.tok == b.tok; };
  const Want two{2, 0}, t32{1, 32}, t64{1, 64}, t128{1, 128};
  for (const char* name : {static_cast<const char*>(nullptr), "rtxpro6000", "rtxpro6000ws", "l40s", "l4", "rtx4090",
                           "rtx4080super", "rtx4070tisuper", "rtx4060ti", "rtx3090", "rtx3080", "rtx3060",
                           "a100pcie40gb", "h100sxm", "rtx5080", "rtx5070ti", "rtx5060ti"}) {
    const int t = name ? gemm_tuning_named(name) : -1;
    const std::string what = name ? name : "the defaults";
    require(!name || t >= 0, (what + ": the table exists").c_str());
    require(same(plan(t, 895, 32), t32) && same(plan(t, 896, 32), two) && same(plan(t, 1920, 32), two) &&
                same(plan(t, 1922, 32), t128) && same(plan(t, 800, 32), t32) && same(plan(t, 600, 16), t64) &&
                same(plan(t, 600, 8), t128),
            (what + ": gpt-oss-20b's passes, two classes from 896 rows to 240 rows an expert, else 32 / 64 / 128 by "
                    "112 / 160")
                .c_str());
    require(same(plan(t, 4096, 128), two) && same(plan(t, 8192, 128), t128) && same(plan(t, 640, 128), t32),
            (what + ": gpt-oss-120b's passes of 4,096 rows two classes, 8,192 tasks of 128, 640 of 32").c_str());
    require(moe_task_room(t, 1024, 1024, 1024) > 1024 && moe_task_room(t, 895, 1024, 895) == 895 &&
                gemm_tuning_bf16_pass_classes(t, 896) && !gemm_tuning_bf16_pass_classes(t, 895),
            (what + ": MoeScratch::tasks' room for the two classes from passes of 896 rows").c_str());
  }
  for (const char* name : {"rtx5090", "rtx5070"}) {
    const int t = gemm_tuning_named(name);
    const std::string what = name;
    require(t >= 0, (what + ": the table exists").c_str());
    require(same(plan(t, 640, 32), t32) && same(plan(t, 648, 32), t64) && same(plan(t, 896, 32), t64) &&
                same(plan(t, 1700, 32), t64) && same(plan(t, 4096, 32), t64) && same(plan(t, 4096, 128), t64) &&
                same(plan(t, 8192, 128), t64) && same(plan(t, 600, 8), t64),
            (what + ": one size, 32-row tasks up to 80 rows an expert, 64 past").c_str());
    require(moe_task_room(t, 1024, 1024, 1024) == 1024 && moe_task_room(t, 16384 * 4, 128, 16384) == 16384 * 4 &&
                !gemm_tuning_bf16_pass_classes(t, 16384),
            (what + ": no two classes, MoeScratch::tasks' room the pairs").c_str());
  }
}

// The rows from which Q8_0 linears' prompt passes take gemm_q8_0_pass (q8_0_pass: gemm_tuning_q8_0_pass_rows, read by
// gemm_q8_0_pass_takes): the RTX PRO 6000's 257 (its workstation edition inherits them), the L40S's 224, the L4's 192,
// the defaults' 256 on every other GPU (the RTX 5090 among them) and with no table; the weights' other conditions
// (Q8_0 in 8 bits, 1,024 columns or more, K a multiple of 64) whatever the table.
void q8_0_pass_rules() {
  const std::vector<std::pair<const char*, int>> want = {
      {nullptr, 256},      {"rtxpro6000", 257},   {"rtxpro6000ws", 257},   {"l40s", 224},       {"l4", 192},
      {"rtx5090", 256},    {"rtx5080", 256},      {"rtx5070ti", 256},      {"rtx5070", 256},    {"rtx5060ti", 256},
      {"rtx4090", 256},    {"rtx4080super", 256}, {"rtx4070tisuper", 256}, {"rtx4060ti", 256},  {"rtx3090", 256},
      {"rtx3080", 256},    {"rtx3060", 256},      {"a100pcie40gb", 256},   {"h100sxm", 256}};
  BlockMat w;
  w.dtype = FLYX_DT_GGML_Q8_0;
  w.rows = 1024;
  w.q8 = true;
  for (const auto& [name, rows] : want) {
    const int t = name ? gemm_tuning_named(name) : -1;
    const std::string what = name ? name : "the defaults";
    require(!name || t >= 0, (what + ": the table exists").c_str());
    require(gemm_tuning_q8_0_pass_rows(t) == rows && gemm_q8_0_pass_takes(t, w, 2880, rows) &&
                !gemm_q8_0_pass_takes(t, w, 2880, rows - 1),
            (what + ": Q8_0 passes take gemm_q8_0_pass from " + std::to_string(rows) + " rows").c_str());
    BlockMat narrow = w, no_q8 = w, q4 = w;
    narrow.rows = 1023;
    no_q8.q8 = false;
    q4.dtype = FLYX_DT_GGML_Q4_0;
    require(!gemm_q8_0_pass_takes(t, narrow, 2880, 4096) && !gemm_q8_0_pass_takes(t, w, 2880 + 32, 4096) &&
                !gemm_q8_0_pass_takes(t, no_q8, 2880, 4096) && !gemm_q8_0_pass_takes(t, q4, 2880, 4096),
            (what + ": none on 1,023 columns, K off 64, inputs not in 8 bits or other blocks").c_str());
  }
}

// RowNeeds::moe_mxfp4 (a pass's rows through the experts at once, on the MXFP4 pass kernels: MoeScratch::mxfp4_passes)
// for bound blocks of gpt-oss's alone: a qwen4exp-shaped MXFP4 layer (SwiGLU, gate and up run apart) and SiTU experts
// keep the GGML blocks' kernels in chunks of 256 rows, as a model with one such layer among gpt-oss's does.
void mxfp4_pass_needs() {
  static const uint8_t payload[16] = {};
  auto experts = [](int dtype) {
    ExpertMat w;
    w.n_experts = 8;
    w.N = 64;
    w.blk.data = payload;
    w.blk.dtype = dtype;
    w.blk.q8 = true;
    return w;
  };
  auto block = [&](int act, bool separate, int gate_dtype, int down_dtype) {
    MoeBlock f;
    f.hidden = 64;
    f.inter = 64;
    f.n_experts = 8;
    f.top_k = 2;
    f.act.kind = act;
    f.separate_gate_up = separate;
    f.gate_up = experts(gate_dtype);
    if (separate) f.up = experts(gate_dtype);
    f.down = experts(down_dtype);
    return f;
  };
  auto needs = [](std::vector<Block> blocks) {
    flyx_bmodel m;
    m.hidden = 64;
    m.blocks = std::move(blocks);
    return row_needs(&m).moe_mxfp4;
  };
  const int mx = FLYX_DT_GGML_MXFP4, q8 = FLYX_DT_GGML_Q8_0;
  require(needs({block(FLYX_MOE_SWIGLU_OAI, false, mx, mx), block(FLYX_MOE_SWIGLU_OAI, false, mx, mx)}),
          "gpt-oss's layers: the MXFP4 pass kernels, a pass at once");
  require(!needs({block(FLYX_MOE_SWIGLU, true, mx, mx)}), "a qwen4exp-shaped MXFP4 layer: the GGML blocks' kernels");
  require(!needs({block(FLYX_MOE_SITU, false, mx, mx)}), "SiTU MXFP4 experts: the GGML blocks' kernels");
  require(!needs({block(FLYX_MOE_SWIGLU, false, mx, mx)}), "SwiGLU MXFP4 experts stacked: the GGML blocks' kernels");
  require(!needs({block(FLYX_MOE_SWIGLU_OAI, false, q8, mx)}), "the clamped SwiGLU on a Q8_0 gate|up: not");
  require(!needs({block(FLYX_MOE_SWIGLU_OAI, false, mx, mx), block(FLYX_MOE_SWIGLU, true, mx, mx)}),
          "gpt-oss's layer beside a qwen4exp-shaped one: the GGML blocks' kernels for both");
  MoeBlock decoded = block(FLYX_MOE_SWIGLU_OAI, false, mx, mx);
  decoded.gate_up.blk = {};
  decoded.down.blk = {};
  require(!needs({decoded}), "gpt-oss's experts decoded at load (blocks=bf16): not");
}

// A prefill pass's MoE stage (state.cpp's moe_stage_size).  Experts in bf16 take a pass's rows from its bf16 view
// (moe_bf16_pass), 2 bytes a value; GGML blocks with 8-bit inputs read the 8-bit views alone, 1.375 bytes a value,
// and keep 256 rows of the bf16 view: a pass of 256 rows is the same for both, and one of 1,024 rows of 32,768 values
// (top 8 of an inter of 4,096) 64 MiB against 44.  One projection in bf16 is enough for the whole view.
void moe_stage_views() {
  static const uint8_t payload[16] = {};
  auto bytes = [](bool gate_packed, bool down_packed, int rows) {
    auto experts = [](bool packed, int N) {
      ExpertMat w;
      w.n_experts = 8;
      w.N = N;
      if (packed) {
        w.blk.data = payload;
        w.blk.dtype = FLYX_DT_GGML_Q8_0;
        w.blk.q8 = true;
      }
      return w;
    };
    MoeBlock f;
    f.hidden = 64;
    f.inter = 4096;
    f.n_experts = 8;
    f.top_k = 8;
    f.gate_up = experts(gate_packed, 2 * f.inter);
    f.down = experts(down_packed, f.hidden);
    flyx_bmodel m;
    m.hidden = 64;
    m.blocks = {f};
    m.need = row_needs(&m);
    return prefill_rows_bytes(&m, rows);
  };
  require(bytes(true, true, 256) == bytes(false, false, 256), "passes of 256 rows: one MoE stage for either experts");
  const size_t blocks = bytes(true, true, 1024), bf16s = bytes(false, false, 1024);
  const size_t saved = size_t(20) << 20;  // 2 x 1024 x 32768 bytes less the 8-bit views' 1.375 x 1024 x 32768
  require(bf16s > blocks && bf16s - blocks + vmm_granularity() > saved && bf16s - blocks < saved + vmm_granularity(),
          "a pass of 1,024 rows: GGML blocks stage it in the 8-bit views, without the bf16 view of it");
  require(bytes(true, false, 1024) == bf16s && bytes(false, true, 1024) == bf16s,
          "one projection in bf16 keeps the bf16 view of the pass");
}

// prefill_rows_quote against the real dry sizing (prefill_rows_bytes: alloc_rows' carve of the prefill set, scratch_bytes'
// staging with its bend at 8 rows, each buffer's 256-byte alignment, the VMM granularity) at every width, on an FP8
// 24:4 head-256 attention layer with a GDN state and 8-bit staging, on a GPU whose table has split-KV rules.  The
// model is described on the host: no device memory is made, no kernel launched.  A short context reaches none of the
// rules' bands (4,096 positions < prefix_min 6,144: the bytes of a GPU with no rule), 6,200 only the first 56 rows.
void prefill_quote_dry_sizing() {
  int target = -1, other = -1;
  for (int i = 0; i < tables::kSkuCount; ++i) {
    if (std::string_view(tables::kSkus[i].name) == "rtx5070ti") target = i;
    if (std::string_view(tables::kSkus[i].name) == "rtx5090") other = i;
  }
  require(target >= 0 && other >= 0, "the tuning tables name the RTX 5070 Ti and the RTX 5090");
  constexpr int hidden = 5120, nh = 24, nkv = 4, hd = 256;
  auto describe = [&](flyx_bmodel& m, int max_ctx) {
    AttnBlock a;
    a.hidden = hidden;
    a.nh = nh;
    a.nkv = nkv;
    a.hd = hd;
    a.kv = 0;
    KvSpec kv;
    kv.nkv = nkv;
    kv.hd = hd;
    kv.fp8 = true;
    m.states.kv = {kv};
    m.states.gdn = {GdnDims{16, 48, 128, 128, 4}};
    m.hidden = hidden;
    m.max_ctx = max_ctx;
    m.blocks = {a};
    m.need = row_needs(&m);
    m.need.k_max = std::max(m.need.k_max, 17408);  // the MLP down projection's K
    m.need.q8 = true;                              // 8-bit weights: the staging and run sums of the Q8 GEMMs
    m.need.proj = std::max(m.need.proj, 2 * 17408);
    m.need.act = std::max(m.need.act, 17408);
  };
  const size_t gran = vmm_granularity();
  for (const int max_ctx : {4096, 6200, 8192, 32784}) {
    BackendOptions with_rules_opt, without_rules_opt;
    with_rules_opt.kernels.tuning = target;
    without_rules_opt.kernels.tuning = other;
    flyx_bmodel m(with_rules_opt), nontarget(without_rules_opt);
    describe(m, max_ctx);
    describe(nontarget, max_ctx);
    uint64_t fixed = 0, per_row = 0;
    prefill_rows_quote(&m, &fixed, &per_row);
    const int w_max = std::min(kMaxPrefillRows, std::max(4096, max_ctx));
    // Where split-KV is unreachable (4,096 positions) the quote is the two-point chord every GPU's workspace gets, which
    // the rules did not touch; where a band is reachable the quote is the upper envelope over the band's boundaries.
    const bool reachable = flash_gqa_split_partial_floats(target, nh, nkv, hd, w_max, max_ctx) > 0;
    require(reachable == (max_ctx > 4096), "split-KV is reachable from the first band's prefix (6,144) up");
    int under_at = 0;
    uint64_t under_by = 0;
    for (int w = 1; reachable && w <= w_max && !under_at; ++w) {
      const uint64_t quoted = fixed + uint64_t(w) * per_row, real = prefill_rows_bytes(&m, w);
      if (quoted < real) under_at = w, under_by = real - quoted;
    }
    if (under_at)
      std::fprintf(stderr, "max_ctx %d: the quote %llu + w x %llu is %llu bytes short at %d rows\n", max_ctx,
                   static_cast<unsigned long long>(fixed), static_cast<unsigned long long>(per_row),
                   static_cast<unsigned long long>(under_by), under_at);
    require(!under_at, "prefill_rows_quote bounds prefill_rows_bytes at every width from 1 to the widest pass");
    for (const int w : {1, 8, 16, 17, 256, 512, 736, 737, 1024, 2048, 4096}) {
      if (w > w_max) continue;
      if (reachable) require(fixed + uint64_t(w) * per_row >= prefill_rows_bytes(&m, w), "the quote bounds the sampled widths");
      // What the target's rules add to a GPU without them: nothing where no pass reaches a band, else at most the
      // widest reachable pass's partials.
      const size_t with_rules = prefill_rows_bytes(&m, w), without = prefill_rows_bytes(&nontarget, w);
      const size_t extra = with_rules > without ? with_rules - without : 0;
      if (max_ctx == 4096)
        require(with_rules == without, "4,096 positions reach no split-KV band: the bytes of a GPU without the rules");
      if (max_ctx == 6200)
        require(extra <= flash_gqa_split_floats(56, nh, hd, 7) * sizeof(float) + gran,
                "6,200 positions reach 56 rows of the first band: its partials alone");
    }
  }
}

// The model of decode_once_quote_dry_sizing: one MLP layer of Qwen3.8-27B's shapes (hidden 5,120, inter 17,408) in
// IQ3_XXS with 8-bit inputs, gate and up packed into one N = 34,816 matrix as bind makes it, at a short context.
void describe_decode_once_mlp(flyx_bmodel& m, int lora_rank = 0) {
  m.hidden = 5120;
  m.max_ctx = 4096;
  MlpBlock mlp;
  mlp.hidden = 5120;
  mlp.inter = 17408;
  mlp.lora.rank = lora_rank;  // padded, as block_lora holds it
  mlp.w_gu.blk.push_back(BlockMat{reinterpret_cast<const uint8_t*>(0x1000), nullptr, FLYX_DT_GGML_IQ3_XXS, 34816, true});
  mlp.w_down.blk.push_back(BlockMat{reinterpret_cast<const uint8_t*>(0x1000), nullptr, FLYX_DT_GGML_IQ3_XXS, 5120, true});
  m.blocks = {mlp};
  m.need = row_needs(&m);
  m.need.q8 = true;
}

// prefill_rows_quote against the real dry sizing at every width of a model whose weights take decode-once at the
// 5070 Ti's crossovers (385 rows for gate|up, 513 for down): the staging (191 MiB) is a step the line through 256 and
// 1,024 rows does not follow, and the quote must bound the bytes at each width, short contexts included (4,096
// positions reach none of split-KV's bands).  The model is described on the host: no device memory, no kernel.
void decode_once_quote_dry_sizing() {
  const int target = gemm_tuning_named("rtx5070ti");
  require(target >= 0, "the tuning tables name the RTX 5070 Ti");
  const int min_gu = gemm_blocks_decode_once_min_rows(target, FLYX_DT_GGML_IQ3_XXS, 34816, 5120);
  const int min_down = gemm_blocks_decode_once_min_rows(target, FLYX_DT_GGML_IQ3_XXS, 5120, 17408);
  require(min_gu == 385 && min_down == 513, "the 5070 Ti's IQ3_XXS crossovers: gate|up 385 rows, down 513");
  BackendOptions tuned, untuned;
  tuned.kernels.tuning = target;
  untuned.kernels.tuning = -1;
  flyx_bmodel m(tuned), defaults(untuned);
  describe_decode_once_mlp(m);
  describe_decode_once_mlp(defaults);
  const size_t stage_gu = gemm_blocks_decode_once_codes_bytes(FLYX_DT_GGML_IQ3_XXS, 34816, 5120) +
                          gemm_blocks_decode_once_scales_bytes(FLYX_DT_GGML_IQ3_XXS, 34816, 5120);
  uint64_t fixed = 0, per_row = 0;
  prefill_rows_quote(&m, &fixed, &per_row);
  const int w_max = std::min(kMaxPrefillRows, std::max(4096, m.max_ctx));
  int under_at = 0;
  uint64_t under_by = 0;
  for (int w = 1; w <= w_max && !under_at; ++w) {
    const uint64_t quoted = fixed + uint64_t(w) * per_row, real = prefill_rows_bytes(&m, w);
    if (quoted < real) under_at = w, under_by = real - quoted;
  }
  if (under_at)
    std::fprintf(stderr, "the quote %llu + w x %llu is %llu bytes short at %d rows\n",
                 static_cast<unsigned long long>(fixed), static_cast<unsigned long long>(per_row),
                 static_cast<unsigned long long>(under_by), under_at);
  require(!under_at, "prefill_rows_quote bounds prefill_rows_bytes at every width from 1 to the widest pass");
  {  // The dense every-width sweep may raise fixed only by the granule bulge it finds over the sparse envelope,
     // never by absorbing a plateau-faked slope (that inflated fixed by ~2.9 GB at 16384 rows).
    uint64_t sparse_fixed = 0, sparse_row = 0;
    prefill_linear_upper_envelope({256, 512, 1024, 2048, 4096}, w_max, vmm_granularity(),
                                  [&](int w) { return uint64_t(prefill_rows_bytes(&m, w)); },
                                  [&](int w) { return uint64_t(prefill_rows_bytes(&m, w)); }, &sparse_fixed,
                                  &sparse_row);
    require(fixed <= sparse_fixed + 16 * vmm_granularity(),
            "dense quote fixed stays within the granule bulge of the sparse envelope");
  }
  {  // Pinned slot planning for WeightPages::move: spare reuse first, fresh allocation for the rest —
     // never a refusal on the spare estimate alone (137 granules short on the 32K forced shape while
     // pinned room remained, because which chunks carry host slots is a layout outcome, see weight_pages.h).
    const auto both = plan_pinned_slots(200, 63);
    require(both.first == 63 && both.second == 137, "pinned slot plan reuses spare first, allocates the rest fresh");
    require(plan_pinned_slots(0, 5) == std::pair<size_t, size_t>{0, 0}, "no demand allocates nothing");
    require(plan_pinned_slots(5, 9) == std::pair<size_t, size_t>{5, 0}, "all-spare demand allocates nothing fresh");
    require(plan_pinned_slots(7, 0) == std::pair<size_t, size_t>{0, 7}, "no spare allocates all fresh");
  }
  for (const int w : {16, 17, 256, 384, 385, 512, 513, 1024, 4096}) {
    require(fixed + uint64_t(w) * per_row >= prefill_rows_bytes(&m, w), "the quote bounds the sampled widths");
    const size_t extra = prefill_rows_bytes(&m, w) - prefill_rows_bytes(&defaults, w);
    require((w < min_gu) == (extra == 0) && (w < min_gu || extra + vmm_granularity() > stage_gu),
            "the staging of gate|up is in the real bytes from its crossover on and only there");
  }
  // The step is gate|up's at 385 rows (one buffer, the largest matrix's; down's at 513 needs less and adds nothing).
  require(prefill_rows_bytes(&m, 385) - prefill_rows_bytes(&m, 384) + vmm_granularity() > stage_gu &&
              prefill_rows_bytes(&m, 513) == prefill_rows_bytes(&m, 512),
          "the staging steps in at gate|up's 385 rows, once");
}

// The same layer as the load estimate sees it: gate and up as two weights of N = 17,408, which bind packs into one
// N = 34,816 matrix (stack_run_end), as a model description, with `lora_rank` on its three linears (0: none).
struct DecodeOnceDesc {
  static constexpr int H = 5120, I = 17408, V = 1024;
  flyx_tensor_view gate, up, down;
  flyx_weight weights[3];
  flyx_block blocks[1]{};
  flyx_model_desc desc{};
  explicit DecodeOnceDesc(int lora_rank) {
    auto view = [&](const char* name, int rows, int cols) {
      const size_t bytes = size_t(rows) * size_t(cols) / 256 * size_t(flyx_block_bytes(FLYX_DT_GGML_IQ3_XXS));
      return flyx_tensor_view{name, FLYX_DT_GGML_IQ3_XXS, 2, {rows, cols}, nullptr, bytes, nullptr, 0, nullptr};
    };
    gate = view("gate", I, H);
    up = view("up", I, H);
    down = view("down", H, I);
    weights[0] = {&gate};
    weights[1] = {&up};
    weights[2] = {&down};
    for (flyx_weight& w : weights) w.activations = FLYX_ACT_Q8;
    blocks[0].kind = FLYX_BLOCK_MLP;
    blocks[0].mlp.hidden = H;
    blocks[0].mlp.inter = I;
    blocks[0].mlp.gate = 0;
    blocks[0].mlp.up = 1;
    blocks[0].mlp.down = 2;
    for (flyx_lora& l : blocks[0].mlp.lora) l = {-1, -1, lora_rank, lora_rank ? 1.f : 0.f};  // no tensors: sized by rank
    desc.hidden = H;
    desc.vocab = V;
    desc.weights = weights;
    desc.n_weights = 3;
    desc.blocks = blocks;
    desc.n_blocks = 1;
  }
};

// Through estimate_load's shape model and its quote.  Needs a device to read the tuning table's GPU from
// (resolve_tuning queries device 0), so it is skipped where none is visible, and the kernels of the table its options
// name (the RTX 5070 Ti's) for the loaded code, so it is skipped where the build has none (a release build on another
// architecture's code, where resolve_tuning refuses the name); the same quote on the host is
// lora_decode_once_estimate_quote's.
void decode_once_estimate_quote() {
  size_t free_b = 0, total_b = 0;
  if (!gpu_memory(&free_b, &total_b)) {
    cudaGetLastError();
    std::printf("decode_once_estimate_quote: no device visible, skipped\n");
    return;
  }
  const int target = gemm_tuning_named("rtx5070ti");
  require(target >= 0, "the tuning tables name the RTX 5070 Ti");
  if (const int code_cc = compiled_arch(); !gemm_tuning_compiled_for(target, code_cc)) {
    std::printf("decode_once_estimate_quote: table rtx5070ti is not compiled for loaded sm_%d code, skipped\n",
                code_cc);
    return;
  }
  DecodeOnceDesc layer(0);
  flyx_open_options opts{};
  opts.max_ctx = 4096;
  opts.options = "tuning=rtx5070ti";
  const uint64_t room = uint64_t(80) * 1000000000;
  flyx_load_estimate est{};
  require(estimate_load(&layer.desc, &opts, room, room, &est) == 0 && est.prefill_row_bytes > 0,
          "estimate the layer with gate and up apart");
  BackendOptions bo;
  bo.kernels.tuning = target;
  flyx_bmodel real(bo);
  describe_decode_once_mlp(real);
  for (const int w : {16, 17, 256, 384, 385, 512, 513, 1024, 2048, 4096}) {
    const uint64_t quoted = est.prefill_fixed_bytes + uint64_t(w) * est.prefill_row_bytes;
    require(quoted >= prefill_rows_bytes(&real, w),
            "the estimate's quote bounds the bytes of the bound matrices (gate|up packed) at every sampled width");
  }
}

// A model with adapters on its MLP is sized by its shapes like one without (the adapters' rank is all a pass's row
// buffers read of them), so the estimate's quote holds decode-once's staging: where it was sized by nothing the engine
// quoted a generic floor, short of the staging's step on this layer (IQ3_XXS gate|up 34,816 x 5,120, rank 8: 480 MiB
// of buffers at 1,024 rows against a floor of 288).  The host reads no device: the tuning table is chosen, as estimate_load does before it sizes.
void lora_decode_once_estimate_quote() {
  const int target = gemm_tuning_named("rtx5070ti");
  require(target >= 0, "the tuning tables name the RTX 5070 Ti");
  constexpr int rank = 8;
  BackendOptions tuned, untuned;
  tuned.kernels.tuning = target;
  untuned.kernels.tuning = -1;
  DecodeOnceDesc plain(0), adapted(rank);
  flyx_open_options opts{};
  opts.max_ctx = 4096;
  uint64_t plain_fixed = 0, plain_row = 0, fixed = 0, row = 0, defaults_fixed = 0, defaults_row = 0;
  require(estimate_prefill_quote(plain.desc, tuned, &opts, &plain_fixed, &plain_row),
          "a model without adapters is sized by its shapes");
  require(estimate_prefill_quote(adapted.desc, tuned, &opts, &fixed, &row),
          "a model with adapters on its MLP is sized by its shapes too (no generic floor)");
  require(estimate_prefill_quote(adapted.desc, untuned, &opts, &defaults_fixed, &defaults_row),
          "the same model without a decode-once table is sized");
  flyx_bmodel real(tuned), real_plain(tuned);
  describe_decode_once_mlp(real, rank);
  describe_decode_once_mlp(real_plain);
  const int min_gu = gemm_blocks_decode_once_min_rows(target, FLYX_DT_GGML_IQ3_XXS, 34816, 5120);
  const size_t stage_gu = gemm_blocks_decode_once_codes_bytes(FLYX_DT_GGML_IQ3_XXS, 34816, 5120) +
                          gemm_blocks_decode_once_scales_bytes(FLYX_DT_GGML_IQ3_XXS, 34816, 5120);
  // The adapters' rows are in what a pass's buffers are sized by (the rank, as bind pads it), in the model the quote
  // is checked against as in the one it describes.
  require(real.need.lora == 2 * rank && real.need.lora_part > 0 && real_plain.need.lora == 0,
          "the adapted layer's row needs hold the adapters' scratch");
  for (const int w : {16, 17, 256, 384, min_gu, 512, 513, 1024, 2048, 4096}) {
    const uint64_t quoted = fixed + uint64_t(w) * row;
    require(quoted >= prefill_rows_bytes(&real, w),
            "the estimate's quote of the adapted layer bounds its real prefill bytes at every sampled width");
    require(prefill_rows_bytes(&real, w) >= prefill_rows_bytes(&real_plain, w), "adapters take no bytes out of a pass");
  }
  // The staging: in the quote from gate|up's crossover on (the quote at 1,024 rows holds the untuned one's bytes and
  // the staging, to the granularity), and the plain layer's quote is no more than the adapted one's.
  for (const int w : {min_gu, 1024, 4096}) {
    const uint64_t with_stage = fixed + uint64_t(w) * row, without = defaults_fixed + uint64_t(w) * defaults_row;
    // Each quote may sit up to ~a granule per buffer above its real bytes (the dense-sweep bulge), and the two
    // bulges differ; allow that difference (8 granules) on top of the staging step itself.
    require(with_stage + 8 * vmm_granularity() >= without + stage_gu,
            "the quote of an adapted layer holds decode-once's staging from the crossover on");
    require(with_stage >= plain_fixed + uint64_t(w) * plain_row,
            "adapters add rows to the quote, never take staging out of it");
  }
}

// stack_run_end: the matrices lin_stack packs from a stack's members, which the load estimate's shape model mirrors.
void stack_runs() {
  const std::vector<int> types = {FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_S, FLYX_DT_GGML_IQ3_S,
                                  FLYX_DT_BF16,         FLYX_DT_F32,          FLYX_DT_GGML_IQ3_XXS};
  const std::vector<bool> kept = {true, true, true, true, false, false, true};
  auto runs = [&](size_t n) {
    std::vector<size_t> ends;
    for (size_t i = 0; i < n;) ends.push_back(i = stack_run_end(i, n, [&](size_t j) { return kept[j]; },
                                                               [&](size_t j) { return types[j]; }));
    return ends;
  };
  require((runs(7) == std::vector<size_t>{2, 4, 6, 7}),
          "a stack's members of one type pack into one matrix, the ones not kept as blocks into one run");
  require((runs(2) == std::vector<size_t>{2}), "gate and up of one type are one matrix");
}

void packed_drafter(bool compact) {
  constexpr int cols = 64;
  std::vector<uint8_t> data(68);  // two zero Q8_0 blocks
  flyx_tensor_view view{"matrix", FLYX_DT_GGML_Q8_0, 2, {1, cols}, data.data(), data.size()};
  flyx_weight weight{&view};
  flyx_model_desc desc{};
  desc.n_weights = 1;
  desc.weights = &weight;
  BackendOptions options;
  options.draft_weights = compact ? interfaces::DraftWeightsMode::kNvfp4 : interfaces::DraftWeightsMode::kAuto;
  flyx_bmodel m(options);
  WeightLoader loader(&m, desc);
  const Lin lin = loader.lin_quant(0, DraftQuant::kNvfp4);  // DFlash2 beside an NVFP4 target
  loader.finish();
  require(compact ? lin.q && m.bytes == 40 : lin.packed() && m.bytes == 68, "packed drafter policy and bytes");
  // What is reported is what the drafter holds: a Q8_0 file kept packed under auto is q8, not the nvfp4 asked.
  require(std::string(held_precision({&lin})) == (compact ? "nvfp4" : "q8"), "a drafter's precision as it is held");
}

// Gemma 4's assistant's own head gets a 1-bit copy where its drafts score it whole, none where it is clustered (its
// drafts score its best clusters' tokens on the head itself).
void assistant_head_copy() {
  for (const int clusters : {0, 16}) {
    flyx_bmodel m;
    HeadBlock h;
    h.hidden = 128;
    h.vocab = kDraftPickFloats;
    const size_t n = size_t(h.vocab) * size_t(h.hidden);
    h.w = m.alloc<bf16>(n);
    CK(cudaMemset(h.w, 0, n * sizeof(bf16)));
    KvSharedMtpBlock g;
    g.head = 0;
    g.n_centroids = clusters;
    m.blocks = {h, g};
    m.kv_shared_mtp_block = 1;
    make_draft_weights(&m);
    const bool copied = block<HeadBlock>(&m, 0).coarse.bits != nullptr;
    require(copied == !clusters, clusters ? "no 1-bit copy of a clustered assistant head"
                                          : "a 1-bit copy of an assistant head scored whole");
  }
}

void held_labels() {
  Lin dense, fp4, q8, q4k, unbound;
  dense.w = reinterpret_cast<bf16*>(uintptr_t(16));  // only the pointers' presence is read
  fp4.q = reinterpret_cast<uint8_t*>(uintptr_t(16));
  q8.blk = {BlockMat{nullptr, nullptr, FLYX_DT_GGML_Q8_0, 1, true}};
  q4k.blk = {BlockMat{nullptr, nullptr, FLYX_DT_GGML_Q4_K, 1, true}};
  require(std::string(held_precision({})).empty() && std::string(held_precision({&unbound})).empty(),
          "no drafter linear");
  require(std::string(held_precision({&dense, &dense, &fp4})) == "exact", "mostly the file's bf16");
  require(std::string(held_precision({&q4k, &q4k})) == "exact", "GGML blocks of another type kept as they are");
  require(std::string(held_precision({&q8, &q8, &fp4})) == "q8", "mostly Q8_0 blocks");
  require(std::string(held_precision({&fp4, &q8})) == "nvfp4", "NVFP4 planes on a tie");
}
// The environment apply_env_aliases reads in env_aliases: these names and values, every other name unset.
std::vector<std::pair<const char*, const char*>> g_env;
const char* fake_env(const char* name) {
  for (const auto& [key, value] : g_env)
    if (std::strcmp(key, name) == 0) return value;
  return nullptr;
}

const char* const kAliasNames[] = {"FLYX_SC_CLUSTER", "FLYX_MOE_VEC", "FLYX_WARM", "FLYX_EXPERT_PREFETCH", "FLYX_GUESS",
                                   "FLYX_GUESS_K", "FLYX_SIDE_LOOP_MSG", "FLYX_SIDE_COMPANION", "FLYX_SIDE_KV"};

// The options a load gets from the legacy environment spellings and its options text (resolve_options).
BackendOptions resolved(const char* text, std::vector<std::pair<const char*, const char*>> env) {
  g_env = std::move(env);
  BackendOptions o;
  std::string err;
  const bool ok = resolve_options(text, &o, &err, fake_env);
  require(ok, err.c_str());
  return o;
}

bool kernel_defaults(const KernelOptions& k) {
  const KernelOptions def;
  return k.sc_cluster == 8 && def.sc_cluster == 8 && !k.moe_vec && k.warm == 23 && def.warm == 23 &&
         k.expert_prefetch == 2 && def.expert_prefetch == 2 && k.guess == 5 && def.guess == 5 && k.guess_k == 4 &&
         def.guess_k == 4 && k.side_loop_msg && k.side_companion && k.side_kv;
}

// The nine options' environment spellings: unset, empty or not an integer leave the defaults (an empty value read as 0
// turned warming, the expert guesses and the side streams off before); an integer keeps its old meaning; the options
// given (FLYX_BACKEND_OPTIONS, --backend-opt) override them; and a load reads them again, not once for the process.
void env_aliases() {
  require(kernel_defaults(resolved(nullptr, {}).kernels), "no variables: the defaults");
  std::vector<std::pair<const char*, const char*>> empty, junk, spaced;
  for (const char* name : kAliasNames) {
    empty.push_back({name, ""});
    junk.push_back({name, "on"});
    spaced.push_back({name, " 3"});
  }
  require(kernel_defaults(resolved(nullptr, empty).kernels), "empty variables: the defaults");
  require(kernel_defaults(resolved(nullptr, junk).kernels), "variables that are no integer: the defaults");
  require(kernel_defaults(resolved(nullptr, spaced).kernels), "an integer with a space before it: the defaults");
  require(kernel_defaults(resolved(nullptr, {{"FLYX_WARM", "7x"}, {"FLYX_GUESS", "0x5"}}).kernels),
          "a number followed by more: the defaults");
  require(describe(resolved(nullptr, empty)) == "defaults", "empty variables describe as the defaults");

  const KernelOptions set = resolved(nullptr, {{"FLYX_SC_CLUSTER", "4"}, {"FLYX_MOE_VEC", "1"}, {"FLYX_WARM", "0"},
                                               {"FLYX_EXPERT_PREFETCH", "0"}, {"FLYX_GUESS", "0"},
                                               {"FLYX_GUESS_K", "0"}, {"FLYX_SIDE_LOOP_MSG", "0"},
                                               {"FLYX_SIDE_COMPANION", "0"}, {"FLYX_SIDE_KV", "0"}})
                                .kernels;
  require(set.sc_cluster == 4 && set.moe_vec && set.warm == 0 && set.expert_prefetch == 0 && set.guess == 0 &&
              set.guess_k == 0 && !set.side_loop_msg && !set.side_companion && !set.side_kv,
          "every variable read");
  // The integers' old meanings, in the options' values.
  const KernelOptions old = resolved(nullptr, {{"FLYX_SC_CLUSTER", "2"}, {"FLYX_MOE_VEC", "-3"}, {"FLYX_WARM", "-1"},
                                               {"FLYX_EXPERT_PREFETCH", "5"}, {"FLYX_GUESS", "21"},
                                               {"FLYX_GUESS_K", "-2"}, {"FLYX_SIDE_LOOP_MSG", "2"}})
                                .kernels;
  require(old.sc_cluster == 1 && old.moe_vec && old.warm == kWarmAll && old.expert_prefetch == 1 && old.guess == 5 &&
              old.guess_k == 0 && old.side_loop_msg,
          "integers keep their old meanings");
  require(resolved(nullptr, {{"FLYX_SC_CLUSTER", "8"}, {"FLYX_GUESS", "-4"}}).kernels.guess == 0, "a negative guess");
  // A GPU table's counts of guessed experts (guess_experts, prefetch_experts) apply unless the options name theirs.
  require(!resolved(nullptr, {}).guess_k_given && !resolved(nullptr, {}).prefetch_k_given &&
              resolved("guess_k=4", {}).guess_k_given && resolved(nullptr, {{"FLYX_GUESS_K", "4"}}).guess_k_given &&
              resolved("prefetch_k=0", {}).prefetch_k_given && !resolved("prefetch_k=0", {}).guess_k_given,
          "guess_k and prefetch_k given, by option or variable");
  // The table's counts go to the GPUs it names (the RTX PRO 6000 Blackwell's: five guessed experts in a one-row
  // round; the RTX 5090's: six in a round of more rows), not to a GPU that runs the table as its architecture's (as
  // every sm_120 GPU without a table runs the RTX 5090's), nor past an option; a table that inherits another's rules
  // has no count of its own.
  const auto counts = [](const char* table, const char* text, int arch_cc) {
    BackendOptions o = resolved(text, {});
    o.kernels.tuning = gemm_tuning_named(table);
    o.kernels.tuning_arch = arch_cc;
    take_table_counts(&o);
    return std::pair<int, int>(o.kernels.guess_k, o.kernels.prefetch_k);
  };
  const KernelOptions own;  // the options' defaults
  require(counts("rtxpro6000", nullptr, 0).first == 5 && counts("rtxpro6000", nullptr, 120).first == own.guess_k &&
              counts("rtxpro6000", "guess_k=3", 0).first == 3 &&
              counts("rtxpro6000ws", nullptr, 0) == std::pair<int, int>(own.guess_k, own.prefetch_k) &&
              counts("rtx5090", nullptr, 0) == std::pair<int, int>(own.guess_k, 6) &&
              counts("rtx5090", nullptr, 120) == std::pair<int, int>(own.guess_k, own.prefetch_k) &&
              counts("rtx5090", "prefetch_k=8", 0).second == 8,
          "a table's counts of guessed experts: the GPUs it names, no option given");
  // So does its count of blocks that ask L2 ahead (ahead_blocks), 0 to 64: a given 0 stands against the table's count,
  // and the options' line says it.
  require(!resolved(nullptr, {}).ahead_blocks_given && resolved(nullptr, {}).kernels.ahead_blocks == 0 &&
              resolved("ahead_blocks=0", {}).ahead_blocks_given && resolved("ahead_blocks=64", {}).ahead_blocks_given &&
              resolved("ahead_blocks=64", {}).kernels.ahead_blocks == 64 &&
              describe(resolved("ahead_blocks=0", {})) == "ahead_blocks=0" &&
              describe(resolved("ahead_blocks=8", {})) == "ahead_blocks=8",
          "ahead_blocks given by option, and said where given");
  // The rows a launch of a wide round's packed GEMMs takes (round_wide): 16 or the split kernel's; a GPU table's
  // blocks_round_wide applies unless the option is given.  A build whose loaded code has no kernel of a launch of
  // the split kernel's rows (a release build, for an architecture none of whose GPU tables names blocks_round_wide)
  // refuses those rows, naming the option, its value and what the build lacks.
  require(!resolved(nullptr, {}).round_wide_given && resolved("round_wide=16", {}).round_wide_given &&
              resolved("round_wide=16", {}).kernels.round_wide == 16,
          "round_wide given: 16 rows a launch");
  const bool wide_launch = gemm_blocks_round_kernel_compiled(FLYX_DT_GGML_Q8_0, 3, kRoundWideRows);
  {
    BackendOptions o;
    std::string why;
    if (parse_options("round_wide=32", &o, &why))
      require(wide_launch && o.round_wide_given && o.kernels.round_wide == kRoundWideRows,
              "round_wide=32 given: the split kernel's rows, where the loaded code has that kernel");
    else
      require(!wide_launch && why.find("round_wide=32") != std::string::npos &&
                  why.find("is not compiled for loaded sm_") != std::string::npos,
              ("round_wide=32 refused: only where the loaded code has no kernel of such a launch, saying so (" + why +
               ")").c_str());
  }
  // The rows a round of several sequences takes (batch_rows): a round's 16 up to a wide round's; a GPU table's
  // batch_rows applies unless the option is given.
  require(!resolved(nullptr, {}).batch_rows_given && resolved(nullptr, {}).batch_rows == FLYX_MAX_ROWS &&
              resolved("batch_rows=16", {}).batch_rows_given && resolved("batch_rows=16", {}).batch_rows == 16 &&
              resolved("batch_rows=17", {}).batch_rows == 17 &&
              resolved("batch_rows=64", {}).batch_rows == FLYX_MAX_WIDE_ROWS,
          "batch_rows given: a round's rows up to a wide round's");
  // take_table_counts: a wide round's table values go to the GPUs the table names, not to one that runs the table
  // as its architecture's (every sm_120 GPU without a table runs the RTX 5090's: 16 rows a launch and the rule of a
  // round of 16 rows there), nor past option round_wide; a table without the entries (the Workstation Edition's,
  // which inherits the Server Edition's rules) and no table: 16 rows a launch, no waves.
  const auto wide_of = [](const char* table, const char* text, int arch_cc) {
    BackendOptions o = resolved(text, {});
    o.kernels.tuning = table ? gemm_tuning_named(table) : -1;
    o.kernels.tuning_arch = arch_cc;
    take_table_counts(&o);
    return std::array<int, 3>{round_wide_rows(Launch{nullptr, nullptr, &o.kernels}), o.kernels.rel_wide_waves,
                              o.kernels.rel_wide_least};
  };
  using Wide = std::array<int, 3>;
  require(wide_of("rtx5090", nullptr, 0) == Wide{kRoundWideRows, 3, 5} &&
              wide_of("rtxpro6000", nullptr, 0) == Wide{kRoundWideRows, 3, 4} &&
              wide_of("rtx5090", nullptr, 120) == Wide{16, 0, 1} &&
              wide_of("rtxpro6000ws", nullptr, 0) == Wide{16, 0, 1} &&
              wide_of("rtx5070", nullptr, 0) == Wide{16, 0, 1} && wide_of("h100sxm", nullptr, 0) == Wide{16, 0, 1} &&
              wide_of(nullptr, nullptr, 0) == Wide{16, 0, 1} &&
              wide_of("rtx5090", "round_wide=16", 0) == Wide{16, 3, 5} &&
              (!wide_launch || wide_of("rtx5090", "round_wide=32", 120) == Wide{kRoundWideRows, 0, 1}),
          "a wide round's table values: the GPUs the table names, no option given");
  // So with the table's batch_rows where the option names none (the RTX PRO 6000 Blackwell Server Edition's: 32; the
  // Workstation Edition's table and the RTX 5090's name none); a given option stands on any GPU.
  const auto batch_rows_of = [](const char* table, const char* text, int arch_cc) {
    BackendOptions o = resolved(text, {});
    o.kernels.tuning = table ? gemm_tuning_named(table) : -1;
    o.kernels.tuning_arch = arch_cc;
    take_table_counts(&o);
    return o.batch_rows;
  };
  require(batch_rows_of("rtxpro6000", nullptr, 0) == 32 &&
              batch_rows_of("rtxpro6000", nullptr, 120) == FLYX_MAX_ROWS &&
              batch_rows_of("rtxpro6000", "batch_rows=24", 0) == 24 &&
              batch_rows_of("rtxpro6000", "batch_rows=16", 0) == FLYX_MAX_ROWS &&
              batch_rows_of("rtxpro6000", "batch_rows=24", 120) == 24 &&
              batch_rows_of("rtxpro6000ws", nullptr, 0) == FLYX_MAX_ROWS &&
              batch_rows_of("rtx5090", nullptr, 0) == FLYX_MAX_ROWS &&
              batch_rows_of("rtx5090", nullptr, 120) == FLYX_MAX_ROWS &&
              batch_rows_of(nullptr, nullptr, 0) == FLYX_MAX_ROWS,
          "batch_rows: the option's, else the table's on the GPUs it names");
  // As open_model and estimate_load settle the options (resolve_tuning, then take_table_counts) with a table named:
  // the named table's counts, whichever GPU runs the test.  A release build without a table's kernels for the
  // loaded code refuses its name: that table's cell is left out.
  {
    struct Settled {
      const char* text;
      int batch_rows;
      bool given;
      Wide wide;
    };
    int checked = 0, held = 0;
    for (const Settled& c : {Settled{"tuning=rtxpro6000", 32, false, {kRoundWideRows, 3, 4}},
                             Settled{"tuning=rtxpro6000,batch_rows=24", 24, true, {kRoundWideRows, 3, 4}},
                             Settled{"tuning=rtxpro6000,batch_rows=16,round_wide=16", 16, true, {16, 3, 4}},
                             Settled{"tuning=rtxpro6000ws", FLYX_MAX_ROWS, false, {16, 0, 1}},
                             Settled{"tuning=rtx5090", FLYX_MAX_ROWS, false, {kRoundWideRows, 3, 5}},
                             Settled{"tuning=defaults", FLYX_MAX_ROWS, false, {16, 0, 1}}}) {
      BackendOptions o = resolved(c.text, {});
      std::string why;
      if (!resolve_tuning(&o, &why)) {
        require(why.find("is not compiled for") != std::string::npos, c.text);
        continue;
      }
      take_table_counts(&o);
      ++checked;
      held += o.kernels.tuning_arch == 0 && o.batch_rows == c.batch_rows && o.batch_rows_given == c.given &&
              Wide{round_wide_rows(Launch{nullptr, nullptr, &o.kernels}), o.kernels.rel_wide_waves,
                   o.kernels.rel_wide_least} == c.wide;
    }
    require(checked > 0 && held == checked, "a named table's counts as the open settles them");
  }
  // The options' line (describe, -v) says an option a GPU's table sets where it was given, at its default too, and
  // where its value is not the default: a table's (the RTX 5090's 32 rows a launch of a wide round), not the ones the
  // table leaves at their defaults (its 16 rows a round of several sequences, its guessed experts).
  require(describe(resolved("guess_k=4,prefetch_k=0,round_wide=16,batch_rows=16", {})) ==
              "guess_k=4,prefetch_k=0,round_wide=16,batch_rows=16",
          "the options a table sets: said where given, at their defaults too");
  {
    BackendOptions o = resolved(nullptr, {});
    o.kernels.tuning = gemm_tuning_named("rtx5090");
    take_table_counts(&o);
    const std::string said = describe(o);
    require(said.find("round_wide=" + std::to_string(kRoundWideRows)) != std::string::npos &&
                said.find("batch_rows=") == std::string::npos && said.find("guess_k=") == std::string::npos,
            ("the options a table sets: said where the table's value is not the default (" + said + ")").c_str());
  }

  // The options given override the variables, whichever way.
  const BackendOptions over =
      resolved("sc_cluster=8,moe_vec=0,warm=16,expert_prefetch=2,guess=9,guess_k=3,side_kv=1",
               {{"FLYX_SC_CLUSTER", "1"}, {"FLYX_MOE_VEC", "1"}, {"FLYX_WARM", "0"}, {"FLYX_EXPERT_PREFETCH", "0"},
                {"FLYX_GUESS", "0"}, {"FLYX_GUESS_K", "0"}, {"FLYX_SIDE_KV", "0"}});
  const KernelOptions& k = over.kernels;
  require(k.sc_cluster == 8 && !k.moe_vec && k.warm == 16 && k.expert_prefetch == 2 && k.guess == 9 &&
              k.guess_k == 3 && k.side_kv,
          "options override the variables");
  require(describe(over) == "warm=16,guess=9,guess_k=3", "the options describe what differs from the defaults");
  const KernelOptions given = resolved("sc_cluster=1,warm=0,side_companion=0", empty).kernels;
  require(given.sc_cluster == 1 && given.warm == 0 && !given.side_companion, "options beside empty variables");

  // expert_hybrid is 0, 1 or 2 as docs/server.md documents.
  for (const auto& [text, want] : {std::pair{"expert_hybrid=0", 0}, std::pair{"expert_hybrid=1", 1},
                                   std::pair{"expert_hybrid=2", 2}}) {
    BackendOptions o;
    o.expert_hybrid = want ? 0 : 1;
    std::string err;
    require(parse_options(text, &o, &err) && o.expert_hybrid == want, text);
  }

  // expert_hybrid_share as docs/server.md has it: -1 (the online share, the default), -2 (the measured take),
  // -3 (time per committed token) or a percent from 0 to 100.
  for (const auto& [text, want] : {std::pair{"expert_hybrid_share=-1", -1}, std::pair{"expert_hybrid_share=-2", -2},
                                   std::pair{"expert_hybrid_share=-3", -3}, std::pair{"expert_hybrid_share=0", 0},
                                   std::pair{"expert_hybrid_share=100", 100}}) {
    BackendOptions o;
    o.expert_hybrid_share = 7;
    std::string err;
    require(parse_options(text, &o, &err) && o.expert_hybrid_share == want, text);
  }

  // moe_nvfp4_rounds names the NVFP4 rounds' kernels, moe_vec_rounds its older spelling (1 vec, 0 mma); auto, the
  // default, leaves them to the load (resolve_nvfp4_decode), the tensor cores until then.  A name given pins it, and the
  // description says so; auto again unpins it.
  require(KernelOptions{}.moe_nvfp4_rounds == kNvfp4RoundsMma && !BackendOptions{}.nvfp4_rounds_given &&
              !BackendOptions{}.moe_situ_given && !BackendOptions{}.expert_cpu_order_given,
          "NVFP4 decode options left to the load by default");
  for (const auto& [text, want, says] :
       {std::tuple{"moe_nvfp4_rounds=vec", kNvfp4RoundsVec, "moe_nvfp4_rounds=vec"},
        std::tuple{"moe_nvfp4_rounds=mma", kNvfp4RoundsMma, "moe_nvfp4_rounds=mma"},
        std::tuple{"moe_vec_rounds=1", kNvfp4RoundsVec, "moe_nvfp4_rounds=vec"},
        std::tuple{"moe_nvfp4_rounds=vec,moe_vec_rounds=0", kNvfp4RoundsMma, "moe_nvfp4_rounds=mma"},
        std::tuple{"moe_nvfp4_rounds=q8,moe_nvfp4_rounds=auto", kNvfp4RoundsMma, "defaults"},
        std::tuple{"moe_nvfp4_rounds=auto", kNvfp4RoundsMma, "defaults"}}) {
    const BackendOptions o = resolved(text, {});
    require(o.kernels.moe_nvfp4_rounds == want && o.nvfp4_rounds_given == (std::strcmp(says, "defaults") != 0) &&
                describe(o) == says,
            text);
  }
  for (const auto& [text, exact, gpu, says] :
       {std::tuple{"moe_situ=exact,expert_cpu_order=gpu", true, true, "expert_cpu_order=gpu,moe_situ=exact"},
        std::tuple{"moe_situ=fast,expert_cpu_order=ggml", false, false, "expert_cpu_order=ggml,moe_situ=fast"},
        std::tuple{"moe_situ=exact,moe_situ=auto,expert_cpu_order=gpu,expert_cpu_order=auto", false, false,
                   "defaults"}}) {
    const BackendOptions o = resolved(text, {});
    require((o.kernels.moe_situ == kSituExact) == exact && o.expert_cpu_gpu_order == gpu && describe(o) == says, text);
  }
  // expert_path=exact (the engine's pick beside a named drafter): the hybrid under the rounds the options name, under
  // the q8 rounds where they name none, and the mapped path under the tensor cores'; wherever the text names them.  The
  // rest of the backend sees mapped or hybrid, and its description reads back to the same options.
  for (const auto& [text, path, rounds] :
       {std::tuple{"expert_path=exact", 2, kNvfp4RoundsQ8},
        std::tuple{"expert_path=exact,moe_nvfp4_rounds=mma", 1, kNvfp4RoundsMma},
        std::tuple{"moe_nvfp4_rounds=mma,expert_path=exact", 1, kNvfp4RoundsMma},
        std::tuple{"expert_path=exact,moe_nvfp4_rounds=vec", 2, kNvfp4RoundsVec},
        std::tuple{"moe_vec=1,expert_path=exact", 2, kNvfp4RoundsVec}}) {
    const BackendOptions o = resolved(text, {});
    const BackendOptions again = resolved(describe(o).c_str(), {});
    require(o.expert_path == path && nvfp4_rounds_of(o.kernels) == rounds &&
                (o.nvfp4_rounds_given || o.kernels.moe_vec) &&
                describe(o).find(path == 1 ? "expert_path=mapped" : "expert_path=hybrid") != std::string::npos &&
                again.expert_path == path && nvfp4_rounds_of(again.kernels) == rounds,
            text);
  }

  // The load's NVFP4 decode (resolve_nvfp4_decode): the q8exact bundle (q8 rounds, exact SiTU, always ggml
  // order) on an NVFP4 expert file (GGUF NVFP4 experts, Q8_0 beside them), the defaults before it on a file of other
  // GGML experts (UD-Q2_K_XL's Q2_K gate|up beside NVFP4 down); a given option keeps its value (expert_cpu_order is a
  // deprecated no-op) and the rest follow the bundle only where it holds; moe_vec counts as the rounds given.
  {
    flyx_tensor_view views[4] = {};
    flyx_weight weights[4] = {};
    for (int i = 0; i < 4; ++i) weights[i].t = &views[i];
    flyx_block blocks[2];
    std::memset(blocks, 0, sizeof(blocks));
    for (int i = 0; i < 2; ++i) {
      blocks[i].kind = FLYX_BLOCK_MOE;
      blocks[i].moe.gate_up = 2 * i, blocks[i].moe.down = 2 * i + 1, blocks[i].moe.gate = blocks[i].moe.up = -1;
      blocks[i].moe.gate_b = blocks[i].moe.up_b = blocks[i].moe.down_b = blocks[i].moe.router_logit_b = -1;
    }
    flyx_model_desc desc{};
    desc.n_weights = 4, desc.weights = weights, desc.n_blocks = 2, desc.blocks = blocks;
    auto layers = [&](int gu0, int dn0, int gu1, int dn1) {
      const int dt[4] = {gu0, dn0, gu1, dn1};
      for (int i = 0; i < 4; ++i) {
        views[i].dtype = dt[i], views[i].nbytes = (i % 2 ? 1 : 2) * (dt[i] == FLYX_DT_GGML_NVFP4 ? 3600 : 68);
        weights[i].activations = dt[i] == FLYX_DT_GGML_Q8_0 ? FLYX_ACT_Q8 : FLYX_ACT_FORMAT;
      }
    };
    auto load = [&](const char* text) {
      BackendOptions o = resolved(text, {});
      std::string why;
      resolve_nvfp4_decode(desc, &o, &why);
      return std::tuple{o.kernels.moe_nvfp4_rounds, o.kernels.moe_situ == kSituExact, o.expert_cpu_gpu_order,
                        o.kernels.moe_pairs_f16, why};
    };
    using Want = std::tuple<int, bool, bool, bool>;
    auto is = [](const auto& got, Want want) {
      return std::get<0>(got) == std::get<0>(want) && std::get<1>(got) == std::get<1>(want) &&
             std::get<2>(got) == std::get<2>(want) && std::get<3>(got) == std::get<3>(want);
    };
    const Want q8exact{kNvfp4RoundsQ8, true, false, true}, before{kNvfp4RoundsMma, false, false, false};
    layers(FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q8_0);
    require(is(load(""), q8exact) && std::get<4>(load("")).rfind("q8exact", 0) == 0,
            "NVFP4 decode: an NVFP4 expert file (NVFP4 and Q8_0 experts) takes q8exact and moe_pairs_f16 by default");
    weights[2].activations = FLYX_ACT_FORMAT;
    require(is(load(""), q8exact) && std::get<4>(load("")).rfind("not q8exact", 0) == 0,
            "NVFP4 decode: exact Q8_0 inputs keep the GPU defaults without the q8exact bundle");
    weights[2].activations = FLYX_ACT_Q8;
    require(is(load("blocks=bf16"), q8exact) && std::get<4>(load("blocks=bf16")).rfind("not q8exact", 0) == 0,
            "NVFP4 decode: a Q8_0 projection expanded to BF16 leaves the q8exact bundle");
    require(is(load("moe_nvfp4_rounds=mma"), {kNvfp4RoundsMma, false, false, true}) &&
                is(load("moe_vec=1"), {kNvfp4RoundsMma, false, false, true}) &&
                is(load("moe_situ=fast"), {kNvfp4RoundsQ8, false, false, true}) &&
                is(load("expert_cpu_order=ggml"), {kNvfp4RoundsQ8, true, false, true}) &&
                is(load("expert_cpu_order=gpu"), {kNvfp4RoundsQ8, true, false, true}) &&
                is(load("moe_nvfp4_rounds=vec"), {kNvfp4RoundsVec, false, false, true}) &&
                is(load("moe_pairs_f16=0"), {kNvfp4RoundsQ8, true, false, false}) &&
                is(load("moe_pairs_f16=auto"), q8exact),
            "NVFP4 decode: a given option keeps its value (except gpu order, always ggml); the rest follow the bundle only where it holds");
    {
      BackendOptions o = resolved("", {});
      resolve_nvfp4_decode(desc, &o);
      BackendOptions given = resolved("moe_pairs_f16=1", {});
      resolve_nvfp4_decode(desc, &given);
      require(o.kernels.moe_pairs_f16 && describe(o).find("moe_pairs_f16") == std::string::npos &&
                  describe(given).find("moe_pairs_f16=1") != std::string::npos,
              "NVFP4 decode: moe_pairs_f16 resolved from auto is described as the default, a given value as given");
    }
    for (const auto& [gu, dn, what] :
         {std::tuple{FLYX_DT_GGML_Q2_K, FLYX_DT_GGML_NVFP4, "Q2_K gate|up beside NVFP4 down"},
          std::tuple{FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q8_0, "Q8_0 experts alone"},
          std::tuple{FLYX_DT_NVFP4, FLYX_DT_NVFP4, "flyx NVFP4 planes"}}) {
      layers(gu, dn, gu, dn);
      require(is(load(""), before) && std::get<4>(load("")).empty() &&
                  is(load("moe_nvfp4_rounds=q8"), {kNvfp4RoundsQ8, false, false, false}) &&
                  is(load("moe_pairs_f16=1"), {kNvfp4RoundsMma, false, false, true}) &&
                  is(load("moe_pairs_f16=auto"), before),
              (std::string("NVFP4 decode: the defaults before the q8exact bundle, and no exact SiTU or auto f16 pairs: ") + what)
                  .c_str());
    }
    // Separate gate/up NVFP4 blocks (separate_gate_up = 1) resolve to the q8exact bundle and moe_pairs_f16=1 too.
    flyx_tensor_view sep_views[3] = {};
    flyx_weight sep_weights[3] = {};
    for (int i = 0; i < 3; ++i) {
      sep_views[i].dtype = FLYX_DT_GGML_NVFP4;
      sep_views[i].nbytes = 3600;
      sep_weights[i].t = &sep_views[i];
    }
    flyx_block sep_block{};
    sep_block.kind = FLYX_BLOCK_MOE;
    sep_block.moe.separate_gate_up = 1;
    sep_block.moe.gate_up = -1;
    sep_block.moe.gate = 0;
    sep_block.moe.up = 1;
    sep_block.moe.down = 2;
    sep_block.moe.gate_b = sep_block.moe.up_b = sep_block.moe.down_b = sep_block.moe.router_logit_b = -1;
    flyx_model_desc sep_desc{};
    sep_desc.n_weights = 3;
    sep_desc.weights = sep_weights;
    sep_desc.n_blocks = 1;
    sep_desc.blocks = &sep_block;
    {
      BackendOptions o = resolved("", {});
      std::string why;
      resolve_nvfp4_decode(sep_desc, &o, &why);
      require(o.kernels.moe_nvfp4_rounds == kNvfp4RoundsQ8 && o.kernels.moe_situ == kSituExact &&
                  !o.expert_cpu_gpu_order && o.kernels.moe_pairs_f16 && why.rfind("q8exact", 0) == 0,
              "NVFP4 decode: separate_gate_up NVFP4 blocks resolve to q8exact and moe_pairs_f16");
    }
  }

  // The options' own values: strict.
  for (const char* bad : {"sc_cluster=2", "moe_vec=2", "warm=8", "warm=-1", "expert_prefetch=3", "guess=16",
                          "guess_k=-1", "side_kv=yes", "warm=", "expert_hybrid_share=101",
                          "expert_hybrid_share=-4", "expert_hybrid_share=", "moe_nvfp4_rounds=1",
                          "moe_nvfp4_rounds=", "moe_vec_rounds=vec", "moe_pairs_f16=2", "moe_pairs_f16=",
                          "ahead_blocks=65", "ahead_blocks=-1", "ahead_blocks=", "round_wide=24", "round_wide=0",
                          "round_wide=64", "round_wide=", "batch_rows=15", "batch_rows=0", "batch_rows=65",
                          "batch_rows=-1", "batch_rows="}) {
    BackendOptions o;
    std::string err;
    require(!parse_options(bad, &o, &err) && !err.empty(), bad);
  }
  // Test-only knobs and removed ablations keep no public option key.
  for (const char* removed : {"expert_global=1", "vmm_faults=1:2", "expert_move_pairs=1"}) {
    BackendOptions o;
    std::string err;
    require(!parse_options(removed, &o, &err) && !err.empty(), removed);
  }
  // An estimate refuses an option as the open does: its error is "options: " and the parser's words, whatever error
  // the thread had left.
  {
    const flyx_model_desc empty{};
    flyx_open_options opts{};
    opts.options = "warm=8";
    flyx_load_estimate est{};
    BackendOptions o;
    std::string err;
    g_error = "an earlier error";
    require(!parse_options(opts.options, &o, &err) && estimate_load(&empty, &opts, 0, 0, &est) != 0 &&
                g_error == "options: " + err,
            "a refused option at the estimate: the parser's words");
    g_error.clear();
  }

  // The process environment (no lookup given: std::getenv), read again at each load.
  auto put = [](const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);  // "" removes the variable
#else
    setenv(name, value, 1);  // "" keeps it, empty
#endif
  };
  for (const char* value : {"7", "", "19"}) {
    put("FLYX_WARM", value);
    BackendOptions o;
    std::string err;
    const bool ok = resolve_options("guess=3", &o, &err);
    require(ok, err.c_str());
    const int want = *value ? std::atoi(value) : 23;
    require(o.kernels.warm == want && o.kernels.guess == 3, "FLYX_WARM from the process at each load");
  }
  put("FLYX_WARM", "");
}

// A drafter's load out of memory names the drafter, from a description read before the model is released: with
// draft-only experts that description (and the blocks' kinds the advice looks at) belongs to the model
// (draft_experts.h), so reading it after m.reset() is a use after free.  AddressSanitizer reports the read and
// the debug heap's 0xDD freed fill turns it into a wrong advice; a plain build passes either way.  A mode of
// its own (main's "drafter-oom") so a sanitizer run sees it without the rest of the fault tests' findings.
void drafter_oom_names_drafter() {
  const flyx_backend_api* api = flyx_backend_get_api();
  {
    constexpr int E = 4, MH = 256, MI = 256;
    auto q5k = [](size_t count, uint32_t seed) {
      std::mt19937 rng(seed);
      std::vector<uint8_t> b(count * 176);
      for (auto& v : b) v = uint8_t(rng());
      for (size_t k = 0; k < count; ++k) {
        const uint16_t d = ops::float_to_f16_bits(0.0005f), dmin = ops::float_to_f16_bits(0.0004f);
        std::memcpy(&b[k * 176], &d, 2);
        std::memcpy(&b[k * 176 + 2], &dmin, 2);
      }
      return b;
    };
    std::vector<uint16_t> square(size_t(MH) * MH, 0x3C00u);  // q, k, v and o, all the one projection
    std::vector<std::vector<uint8_t>> mtp_data(3);
    std::vector<flyx_tensor_view> mtp_views(5);
    mtp_views[0].name = "square", mtp_views[0].dtype = FLYX_DT_BF16, mtp_views[0].ndim = 2;
    mtp_views[0].shape[0] = MH, mtp_views[0].shape[1] = MH;
    mtp_views[0].data = square.data(), mtp_views[0].nbytes = square.size() * 2;
    for (int w = 0; w < 3; ++w) {
      const bool down = w == 2;
      const size_t rows = size_t(E) * (down ? MH : MI), K = down ? MI : MH;
      mtp_data[size_t(w)] = q5k(rows * K / 256, 501u + uint32_t(w));
      flyx_tensor_view& v = mtp_views[size_t(w) + 1];
      v.name = "experts";
      v.dtype = FLYX_DT_GGML_Q5_K;
      v.ndim = 3;
      v.shape[0] = E, v.shape[1] = int64_t(down ? MH : MI), v.shape[2] = int64_t(K);
      v.data = mtp_data[size_t(w)].data();
      v.nbytes = mtp_data[size_t(w)].size();
    }
    std::vector<uint8_t> router(size_t(E) * MH * 4, 0);
    mtp_views[4].name = "router", mtp_views[4].dtype = FLYX_DT_F32, mtp_views[4].ndim = 2;
    mtp_views[4].shape[0] = E, mtp_views[4].shape[1] = MH;
    mtp_views[4].data = router.data(), mtp_views[4].nbytes = router.size();
    flyx_weight mtp_weights[5];
    for (int w = 0; w < 5; ++w) mtp_weights[w] = flyx_weight{&mtp_views[size_t(w)]};
    flyx_state mtp_state{};
    mtp_state.kind = FLYX_STATE_KV;
    mtp_state.layers = 1, mtp_state.n_kv = 1, mtp_state.head_dim = MH;
    flyx_block mtp_blocks[3]{};
    mtp_blocks[0].kind = FLYX_BLOCK_ATTN;
    mtp_blocks[0].attn.q = mtp_blocks[0].attn.k = mtp_blocks[0].attn.v = mtp_blocks[0].attn.o = 0;
    mtp_blocks[0].attn.hidden = MH;
    mtp_blocks[0].attn.n_heads = mtp_blocks[0].attn.n_kv = 1;
    mtp_blocks[0].attn.head_dim = MH;
    mtp_blocks[0].attn.theta = 10000.0;
    mtp_blocks[0].attn.body_only = 1;  // no input norm, so nothing to name
    mtp_blocks[0].attn.q_norm.w = mtp_blocks[0].attn.k_norm.w = -1;
    mtp_blocks[0].attn.kv = 0;
    mtp_blocks[1].kind = FLYX_BLOCK_MOE;
    mtp_blocks[1].moe.hidden = MH;
    mtp_blocks[1].moe.inter = MI;
    mtp_blocks[1].moe.n_experts = E;
    mtp_blocks[1].moe.top_k = 2;
    mtp_blocks[1].moe.separate_gate_up = 1;
    mtp_blocks[1].moe.gate = 1, mtp_blocks[1].moe.up = 2, mtp_blocks[1].moe.down = 3, mtp_blocks[1].moe.gate_up = -1;
    mtp_blocks[1].moe.router = 4, mtp_blocks[1].moe.router_bias = -1;
    mtp_blocks[1].moe.norm.w = -1;
    mtp_blocks[1].moe.post_conv = mtp_blocks[1].moe.res_query = mtp_blocks[1].moe.sconv = -1;
    mtp_blocks[1].moe.shared_router = -1;
    mtp_blocks[2].kind = FLYX_BLOCK_MTP;
    mtp_blocks[2].mtp.embed = -1, mtp_blocks[2].mtp.head = -1, mtp_blocks[2].mtp.attn = 0;
    mtp_blocks[2].mtp.mlp = 1;
    mtp_blocks[2].mtp.norm_emb.w = mtp_blocks[2].mtp.norm_hidden.w = mtp_blocks[2].mtp.norm.w = -1;
    mtp_blocks[2].mtp.fc = -1;
    flyx_model_desc mtp_desc{};
    mtp_desc.hidden = MH;
    mtp_desc.vocab = 64;
    mtp_desc.weights = mtp_weights;
    mtp_desc.n_weights = 5;
    mtp_desc.blocks = mtp_blocks;
    mtp_desc.n_blocks = 3;
    mtp_desc.states = &mtp_state;
    mtp_desc.n_states = 1;
    flyx_open_options mtp_opts{};
    mtp_opts.options = "draft_experts=q4_k";  // the MTP layer's experts held in 4 bits, whatever the free memory
#if defined(_DEBUG)
    const int crt_flags = _CrtSetDbgFlag(_CRTDBG_REPORT_FLAG);
    _CrtSetDbgFlag(crt_flags | _CRTDBG_DELAY_FREE_MEM_DF);
#endif
    reset_resource_faults();
    refuse_room = true;  // the model's first device allocation, inside bind
    flyx_bmodel* bad = reinterpret_cast<flyx_bmodel*>(uintptr_t(0x1));
    const int rc = api->open(&mtp_desc, &mtp_opts, &bad);
    refuse_room = false;
#if defined(_DEBUG)
    _CrtSetDbgFlag(crt_flags);
#endif
    require(rc == FLYX_ERR_OOM && bad == nullptr, "a drafter's OOM returns FLYX_ERR_OOM and no model");
    require(g_error.find("speculative decoding") != std::string::npos,
            "a drafter's OOM names the drafter, from a description read before its model was released");
  }
}

// Stream and event creation OOM in open_model, seq_new / seq_new_in, and warm_rounds must return FLYX_ERR_OOM with
// partial resources torn down cleanly so the elastic load ladder can retry, while a broken CUDA context takes
// precedence and returns FLYX_ERR_DEVICE.

void resource_oom_and_retry() {
  struct Guard {
    ~Guard() {
      reset_resource_faults();
      device_lost_for_test(-1);
    }
  } guard;

  // gpu_memory refused (cudaMemGetInfo: a context that refused a session's stream refused this too, #215's diagnostic
  // run): false, its error not left as the runtime's last, where the next launch check would read it as its own.
  {
    size_t free = 0, total = 0;
    require(gpu_memory(&free, &total) && total > 0 && cudaPeekAtLastError() == cudaSuccess, "the memory query");
    mem_info_refusals = 1;
    const bool answered = gpu_memory(&free, &total);
    const cudaError_t left = cudaPeekAtLastError();
    (void)cudaGetLastError();
    require(!answered && mem_info_refusals == 0 && left == cudaSuccess,
            (std::string("a refused memory query: not answered, no error left behind (") + cudaGetErrorName(left) +
             ")").c_str());
    require(gpu_memory(&free, &total) && total > 0, "the next memory query answers");
  }

  // ck() classifies host pinned-memory OOM separately from device OOM so elastic loading does not offload more to RAM.
  {
    bool host_oom = false;
    try {
      ck(cudaErrorMemoryAllocation, "cudaHostAlloc(&p, bytes, cudaHostAllocMapped)");
    } catch (const OutOfDeviceMemory&) {
      require(false, "cudaHostAlloc OOM must not be classified as OutOfDeviceMemory");
    } catch (const OutOfHostMemory& e) {
      host_oom = fail_exception(e, "test: ") == -1;
    }
    require(host_oom, "cudaHostAlloc OOM throws OutOfHostMemory and returns -1");
  }

  // Build a minimal valid embed + head model so open_model, lower, seq_new, and warm_rounds all exercise real paths.
  constexpr int H = 256, V = 64;
  std::vector<uint16_t> embed_w(size_t(V) * H, 0x3C00u);
  std::vector<uint16_t> norm_w(H, 0x3F80u);
  std::vector<uint16_t> head_w(size_t(V) * H, 0x3C00u);
  flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_BF16, 1, {H}, norm_w.data(), norm_w.size() * 2};
  flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
  flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_head}};

  flyx_block blocks[2]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_HEAD;
  blocks[1].head = {H, V, {1, 0, 0.0, 1e-6}, 2, V, 0.f, 0};

  flyx_model_desc desc{};
  desc.hidden = H;
  desc.vocab = V;
  desc.weights = weights;
  desc.n_weights = 3;
  desc.blocks = blocks;
  desc.n_blocks = 2;

  flyx_open_options opts{};
  opts.options = "head_cert=0,blocks=bf16";
  const flyx_backend_api* api = flyx_backend_get_api();

  // Baseline open_model: count how many stream and event creations occur during a clean open.
  const uint64_t pinned_before = open_models_pinned();
  reset_resource_faults();
  flyx_bmodel* m = nullptr;
  require(api->open(&desc, &opts, &m) == 0 && m != nullptr, "baseline open for resource_oom_and_retry");
  const int open_streams = stream_calls;
  const int open_events = event_calls;
  require(open_streams >= 2 && open_events >= 4, "open_model creates batch and prefill streams/events");
  api->close(m);
  m = nullptr;
  require(open_models_pinned() == pinned_before, "clean close restores pinned accounting");

  // Inject OOM at every stream creation point inside open_model; each must return FLYX_ERR_OOM and leave *out null.
  for (int fail_at = 1; fail_at <= open_streams; ++fail_at) {
    reset_resource_faults();
    stream_fail_at = fail_at;
    stream_error = cudaErrorMemoryAllocation;
    flyx_bmodel* bad = reinterpret_cast<flyx_bmodel*>(uintptr_t(0x1));
    const int rc = api->open(&desc, &opts, &bad);
    require(rc == FLYX_ERR_OOM && bad == nullptr, "open_model stream OOM returns FLYX_ERR_OOM and null model");
    require(open_models_pinned() == pinned_before, "failed open_model leaves no pinned accounting behind");
  }

  // Inject OOM at every event creation point inside open_model.
  for (int fail_at = 1; fail_at <= open_events; ++fail_at) {
    reset_resource_faults();
    event_fail_at = fail_at;
    event_error = cudaErrorMemoryAllocation;
    flyx_bmodel* bad = reinterpret_cast<flyx_bmodel*>(uintptr_t(0x1));
    const int rc = api->open(&desc, &opts, &bad);
    require(rc == FLYX_ERR_OOM && bad == nullptr, "open_model event OOM returns FLYX_ERR_OOM and null model");
    require(open_models_pinned() == pinned_before, "failed open_model on event OOM cleans up cleanly");
  }

  drafter_oom_names_drafter();

  // Retry open_model cleanly after faults clear.
  reset_resource_faults();
  require(api->open(&desc, &opts, &m) == 0 && m != nullptr, "open_model succeeds on retry after OOM");

  // Baseline seq_new_in: count stream and event creations during sequence construction.
  const flyx_seq_layout layout{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  flyx_seq* seq = nullptr;
  reset_resource_faults();
  require(api->seq_new_in(m, &layout, &seq) == 0 && seq != nullptr, "baseline seq_new_in");
  const int seq_streams = stream_calls;
  const int seq_events = event_calls;
  require(seq_streams >= 2 && seq_events >= 3, "seq_new_in creates main/side streams and events");
  api->seq_free(seq);
  seq = nullptr;

  // Inject OOM at every stream creation point inside seq_new_in (including s->st and s->side.st).
  for (int fail_at = 1; fail_at <= seq_streams; ++fail_at) {
    reset_resource_faults();
    stream_fail_at = fail_at;
    stream_error = cudaErrorMemoryAllocation;
    flyx_seq* bad = reinterpret_cast<flyx_seq*>(uintptr_t(0x1));
    const int rc = api->seq_new_in(m, &layout, &bad);
    require(rc == FLYX_ERR_OOM && bad == nullptr, "seq_new_in stream OOM returns FLYX_ERR_OOM and null sequence");
  }

  // Inject OOM at every event creation point inside seq_new_in (including s->side.fork/join and s->ev).
  for (int fail_at = 1; fail_at <= seq_events; ++fail_at) {
    reset_resource_faults();
    event_fail_at = fail_at;
    event_error = cudaErrorMemoryAllocation;
    flyx_seq* bad = reinterpret_cast<flyx_seq*>(uintptr_t(0x1));
    const int rc = api->seq_new_in(m, &layout, &bad);
    require(rc == FLYX_ERR_OOM && bad == nullptr, "seq_new_in event OOM returns FLYX_ERR_OOM and null sequence");
  }

  // Retry seq_new cleanly after faults clear.
  reset_resource_faults();
  require(api->seq_new(m, 64, &seq) == 0 && seq != nullptr, "seq_new succeeds on retry after OOM");
  api->seq_free(seq);
  seq = nullptr;

  // Exercise the calibration retry path (spec::warm_rounds -> seq_new): a 1-shot stream OOM must surface as
  // FLYX_ERR_OOM (so Engine::round_refused triggers elastic retry) and the immediate retry must succeed.
  const flyx_node pf_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 1, 0}};
  const flyx_program pf_prog{FLYX_PHASE_PREFILL, 0, 16, 2, pf_nodes, 0, nullptr, 0};
  const flyx_node rd_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0},
                                {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
  const flyx_program rd_prog{FLYX_PHASE_ROUND, 0, 1, 4, rd_nodes, 0, nullptr, 0};
  flyx_plan *pf = nullptr, *rd = nullptr;
  require(api->lower(m, &pf_prog, &pf) == 0 && api->lower(m, &rd_prog, &rd) == 0, "lower plans for warm_rounds retry");
  const std::vector<int32_t> prompt = {1, 2, 3, 4};
  const std::vector<flyx_plan*> rounds = {rd};
  reset_resource_faults();
  stream_fail_at = 1;
  stream_error = cudaErrorMemoryAllocation;
  const int warm_rc = spec::warm_rounds(api, m, pf, 16, rounds, prompt, 0);
  require(warm_rc == FLYX_ERR_OOM, "warm_rounds propagates seq_new stream OOM as FLYX_ERR_OOM");
  reset_resource_faults();
  require(spec::warm_rounds(api, m, pf, 16, rounds, prompt, 0) == 0, "warm_rounds succeeds on retry");

  // A session's host arena refused by the driver (flyx_seq::host_arena_alloc).  Before, a refused mapped allocation
  // ("out of memory" in the load's session) was followed by "resource already mapped" in the next session's (v0.3.0's
  // re-release, Windows): no request could make a session after it.  Baseline: one mapped allocation, none registered.
  reset_resource_faults();
  require(api->seq_new_in(m, &layout, &seq) == 0 && seq != nullptr && host_alloc_calls == 1 && register_calls == 0,
          "a sequence's host arena: one mapped host allocation, no pages registered");
  api->seq_free(seq);
  seq = nullptr;
  // Refused as already mapped, leaving memory and its error behind: that memory freed, the error cleared, the arena
  // pages of its own, registered, where the device reads them at the host's address; the sequence's prefill and rounds
  // read and write it (warm_rounds).  Where the device does not (Windows' WDDM driver), no pages registered: the
  // sequence refused, saying so.
  const bool reads_registered = device_reads_registered_at_host();
  std::printf("cuda_loader_test: this device reads registered pages at the host's address: %s\n",
              reads_registered ? "yes" : "no");
  reset_resource_faults();
  host_alloc_fail_at = 1;
  host_alloc_error = cudaErrorAlreadyMapped;
  host_alloc_partial = true;
  const int warm_mapped = spec::warm_rounds(api, m, pf, 16, rounds, prompt, 0);
  if (reads_registered) {
    require(warm_mapped == 0 && host_alloc_calls == 1 && register_calls == 1 && device_pointer_calls == 1 &&
                registered != nullptr && cudaPeekAtLastError() == cudaSuccess,
            "an arena refused as already mapped: pages of its own registered, rounds run, no error left behind");
    require(unknown_to_cuda(registered), "the registered pages freed with the sequence");
  } else {
    const std::string why = api->last_error();
    require(warm_mapped == FLYX_ERR_HOST_OOM && host_alloc_calls == 1 && register_calls == 0 &&
                cudaPeekAtLastError() == cudaSuccess &&
                why.find("not tried: the device reads registered pages at another address") != std::string::npos,
            ("an arena refused as already mapped on a device that reads registered pages elsewhere: none registered, "
             "the sequence refused saying so (" + why + ")")
                .c_str());
  }
  require(host_alloc_left != nullptr && unknown_to_cuda(host_alloc_left), "the refused call's memory freed");
  // Both refused for want of memory: the sequence refused (FLYX_ERR_HOST_OOM: host memory, not the device's), saying
  // what was refused, with nothing left behind; the next sequence is made as before, in the driver's allocation.
  reset_resource_faults();
  host_alloc_fail_at = 1;
  host_alloc_error = cudaErrorMemoryAllocation;
  host_alloc_partial = true;
  register_fail_from = 1;
  register_fail_count = 8;
  register_error = cudaErrorMemoryAllocation;
  flyx_seq* refused = reinterpret_cast<flyx_seq*>(uintptr_t(0x1));
  const int refused_rc = api->seq_new_in(m, &layout, &refused);
  const std::string refused_why = api->last_error();
  require(refused_rc == FLYX_ERR_HOST_OOM && refused == nullptr && register_calls == (reads_registered ? 1 : 0) &&
              cudaPeekAtLastError() == cudaSuccess &&
              refused_why.find("page-locked host memory") != std::string::npos &&
              refused_why.find("refused") != std::string::npos && unknown_to_cuda(host_alloc_left),
          ("an arena refused twice for want of memory: the sequence refused, saying so, nothing left behind (" +
           refused_why + ")")
              .c_str());
  reset_resource_faults();
  require(api->seq_new_in(m, &layout, &seq) == 0 && seq != nullptr && host_alloc_calls == 1 && register_calls == 0,
          "after a refused arena, the next sequence's is the driver's allocation again");
  api->seq_free(seq);
  seq = nullptr;
  // The pages' address refused too: set aside, the next pages elsewhere.
  if (reads_registered) {
    reset_resource_faults();
    host_alloc_fail_at = 1;
    host_alloc_error = cudaErrorAlreadyMapped;
    register_fail_from = 1;
    register_fail_count = 1;
    register_error = cudaErrorAlreadyMapped;
    require(api->seq_new_in(m, &layout, &seq) == 0 && seq != nullptr && register_calls == 2 &&
                register_refused.size() == 1 && registered != nullptr && registered != register_refused[0],
            "pages at an address refused: the arena registered at another");
    api->seq_free(seq);
    seq = nullptr;
  }
  // Registered pages the device gives another address than the host's (told so by the attribute, or not): kernels read
  // the arena at the host's, so the pages are unregistered, freed and refused, not used.  The attribute said yes here,
  // and the device's address moved (a device that reads them at the host's) or not (one that does not: the real
  // driver's own other address).
  reset_resource_faults();
  host_alloc_fail_at = 1;
  host_alloc_error = cudaErrorMemoryAllocation;
  registered_at_host_forced = 1;
  device_pointer_moved = reads_registered;
  refused = reinterpret_cast<flyx_seq*>(uintptr_t(0x1));
  const int moved_rc = api->seq_new_in(m, &layout, &refused);
  const std::string moved_why = api->last_error();
  require(moved_rc == FLYX_ERR_HOST_OOM && refused == nullptr && register_calls == 1 && device_pointer_calls == 1 &&
              registered != nullptr && unknown_to_cuda(registered) && cudaPeekAtLastError() == cudaSuccess &&
              moved_why.find("another address") != std::string::npos,
          ("registered pages the device reads at another address: unregistered, freed, the sequence refused (" +
           moved_why + ")")
              .c_str());
  reset_resource_faults();
  require(api->seq_new_in(m, &layout, &seq) == 0 && seq != nullptr && host_alloc_calls == 1 && register_calls == 0,
          "after that refusal, the next sequence's arena is the driver's allocation again");
  api->seq_free(seq);
  seq = nullptr;
  reset_resource_faults();
  api->plan_free(rd);
  api->plan_free(pf);

  // Broken CUDA context takes precedence over OOM in both seq_new_in and open_model.
  reset_resource_faults();
  device_lost_for_test(1);
  stream_fail_at = 1;
  stream_error = cudaErrorMemoryAllocation;
  flyx_seq* lost_seq = nullptr;
  require(api->seq_new_in(m, &layout, &lost_seq) == FLYX_ERR_DEVICE && lost_seq == nullptr,
          "broken context overrides seq_new_in stream OOM with FLYX_ERR_DEVICE");
  device_lost_for_test(-1);

  api->close(m);
  m = nullptr;

  reset_resource_faults();
  device_lost_for_test(1);
  stream_fail_at = 1;
  stream_error = cudaErrorMemoryAllocation;
  flyx_bmodel* lost_m = nullptr;
  require(api->open(&desc, &opts, &lost_m) == FLYX_ERR_DEVICE && lost_m == nullptr,
          "broken context overrides open_model stream OOM with FLYX_ERR_DEVICE");
  device_lost_for_test(-1);
  reset_resource_faults();
}

void whole_layer_moves(const char* path, const char* logits_prefix, int expert_start = -1, int expert_target = -1) {
  ModelFile file;
  std::string err;
  require(file.open(path, &err), err.c_str());
  interfaces::ModelOptions model_options{};
  model_options.drafter = "none";
  const auto model = models::open(file, model_options, &err);
  require(model != nullptr, err.c_str());
  const auto* api = flyx_backend_get_api();
  const auto& d = model->desc();
  const auto layers = weight_layers(d, std::vector<char>(size_t(d.n_blocks)));
  std::vector<flyx_layer_residency> resident(layers.size(), {1, 0});
  std::vector<flyx_layer_residency> streamed = resident;
  const bool mapped = expert_pages_supported();
  bool has_moe = false;
  int changed_expert_layer = -1;
  std::pair<int, int> changed_expert_weights{-1, -1};
  for (size_t i = 0; i < layers.size(); ++i) {
    for (int block : layers[i].blocks) {
      const auto& b = d.blocks[block];
      if (b.kind != FLYX_BLOCK_MOE) continue;
      has_moe = true;
      const auto& moe = b.moe;
      const size_t e = size_t(moe.n_experts);
      size_t stride = 0;
      for (const auto& part : bound_experts(d, moe, true))
        for (size_t n : {part.layout.payload_bytes(), part.layout.scale_bytes(), part.layout.e8_bytes(),
                         part.layout.expert_scales * sizeof(float)})
          stride = std::max(stride, n / e);
      const size_t page = vmm_granularity();
      const size_t step = stride && page ? page / std::gcd(page, stride) : e;
      const size_t kept = mapped ? (e / 2 / step) * step : e;
      streamed[i].resident_experts = resident[i].resident_experts = int(kept);
      if (expert_start >= 0) {
        require(mapped && expert_target >= 0 && expert_target < expert_start && size_t(expert_start) <= e,
                "explicit expert prefix requires a smaller, valid mapped target");
        resident[i].resident_experts = expert_start;
        streamed[i].resident_experts = expert_target;
      }
      const std::pair weights{moe.gate_up >= 0 ? moe.gate_up : moe.gate, moe.down};
      if (mapped && (changed_expert_layer < 0 || changed_expert_weights == weights)) {
        if (changed_expert_layer < 0) {
          changed_expert_layer = int(i);
          changed_expert_weights = weights;
        }
        if (expert_start < 0) streamed[i].resident_experts = kept ? 0 : int(std::min(step, e));
      }
    }
  }
  if (logits_prefix && has_moe) require(changed_expert_layer >= 0, "real MoE run requires mapped experts");
  streamed.front().dense_on_device = 0;
  streamed[1].dense_on_device = 0;
  streamed.back().dense_on_device = 0;
  if (layers.size() > 4) streamed[layers.size() - 2].dense_on_device = 0;
  if (logits_prefix) {
    std::ofstream layout_file(std::string(logits_prefix) + "-placement.csv");
    layout_file << "layer,kind,start_dense_on_device,start_resident_experts,target_dense_on_device,"
                  "target_resident_experts\n";
    for (size_t i = 0; i < layers.size(); ++i)
      layout_file << i << ',' << layers[i].kind << ',' << resident[i].dense_on_device << ','
                  << resident[i].resident_experts << ',' << streamed[i].dense_on_device << ','
                  << streamed[i].resident_experts << '\n';
    require(bool(layout_file), "write exact initial and requested placements");
  }
  auto expect_layout = [&](flyx_bmodel* m, const std::vector<flyx_layer_residency>& want) {
    std::vector<flyx_layer_residency> actual(want.size());
    require(api->layer_residency(m, nullptr, uint32_t(actual.size()), actual.data(), nullptr) == 0,
            "observe layer residency");
    for (size_t i = 0; i < want.size(); ++i)
      require(actual[i].dense_on_device == want[i].dense_on_device &&
                  actual[i].resident_experts == want[i].resident_experts, "exact observed placement");
  };
  auto print_moves = [&](const char* name, int layer, const flyx_layer_residency_cost& cost) {
    for (int kind = 0; kind < FLYX_WEIGHT_KINDS; ++kind) {
      const auto& down = cost.to_host[kind];
      const auto& up = cost.to_device[kind];
      if (down.bytes || up.bytes || down.ms || up.ms)
        std::printf("move %s layer=%d kind=%d to_host_bytes=%llu to_host_ms=%.6f to_device_bytes=%llu "
                    "to_device_ms=%.6f wall_ms=%.6f\n", name, layer, kind, (unsigned long long)down.bytes, down.ms,
                    (unsigned long long)up.bytes, up.ms, cost.ms);
    }
  };
  using Trace = std::pair<std::vector<int32_t>, std::vector<float>>;
  auto capture = [&](const std::vector<flyx_layer_residency>& start_layout, bool move) {
    constexpr int ctx = 512, logit_rounds = 4;
    const int rounds = expert_start < 0 ? logit_rounds : 255;
    flyx_open_layout_options opts{};
    opts.open.options = "expert_path=mapped,expert_hybrid=0,expert_adapt=0,expert_profile=0,"
                        "expert_prefill_min=0,expert_gather=0,head_cert=0,head_w12=0,graphs=1";
    opts.open.max_ctx = ctx;
    opts.open.verbose = logits_prefix ? 1 : 0;
    opts.layer_residency = start_layout.data();
    opts.n_layer_residency = uint32_t(start_layout.size());
    flyx_bmodel* m = nullptr;
    const auto start = std::chrono::steady_clock::now();
    require(api->open_layout(&d, &opts, &m) == 0, "open exact weight placement");
    std::unique_ptr<flyx_bmodel, decltype(api->close)> model_handle(m, api->close);
    std::printf("load %s seconds=%.3f\n", move ? "resident" : "streamed",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    expect_layout(m, start_layout);
    flyx_residency_abilities abilities{};
    require(api->residency_abilities(m, &abilities) == 0 &&
                abilities.can_move_at_runtime[FLYX_WEIGHT_DENSE_LAYER] &&
                abilities.can_move_at_runtime[FLYX_WEIGHT_EMBED] && abilities.can_move_at_runtime[FLYX_WEIGHT_HEAD],
            "report movable blocks");
    if (!move && logits_prefix)
      for (uint32_t layer = 0; layer < abilities.layer_count; ++layer) {
        flyx_layer_residency_cost measured{};
        require(api->measure_layer_move(m, layer, &measured) == 0, "measure real weight transfer");
        print_moves("startup", int(layer), measured);
      }
    const int rows = std::max(32, api->prefill_align(m));
    const auto prefill_nodes = model->prefill_program();
    const auto round_nodes = model->round_program(0, -1, false);
    const flyx_program prefill_program{FLYX_PHASE_PREFILL, 0, rows, int32_t(prefill_nodes.size()), prefill_nodes.data()};
    const flyx_program round_program{FLYX_PHASE_ROUND, 0, 1, int32_t(round_nodes.size()), round_nodes.data()};
    flyx_plan *prefill = nullptr, *round = nullptr;
    require(api->lower(m, &prefill_program, &prefill) == 0, "lower prefill");
    std::unique_ptr<flyx_plan, decltype(api->plan_free)> prefill_handle(prefill, api->plan_free);
    require(api->lower(m, &round_program, &round) == 0, "lower round");
    std::unique_ptr<flyx_plan, decltype(api->plan_free)> round_handle(round, api->plan_free);
    flyx_seq* seq = nullptr;
    const flyx_seq_layout seq_layout{ctx, ctx, FLYX_KV_READ_ALL};
    require(api->seq_new_in(m, &seq_layout, &seq) == 0, "new sequence");
    std::unique_ptr<flyx_seq, decltype(api->seq_free)> seq_handle(seq, api->seq_free);
    std::vector<int32_t> tokens(size_t(rows), 0);
    for (int i = 0; i < rows; ++i) tokens[i] = (7 * i + 3) % std::min(d.vocab, 300);
    auto run = [&](const char* name, bool staged, bool warm = false) {
      require(api->rewind(seq, 0, 0) == 1, "rewind the same session");
      require(api->request_boundary(seq, 1) == 0, "begin request");
      flyx_gen_params gen{};
      gen.top_p = 1.f;
      gen.limit = ctx;
      Trace result;
      auto read = [&] {
        flyx_round_result r{};
        require(api->read(seq, &r) == 0 && r.n_tokens == 1, "read greedy token");
        result.first.push_back(r.tokens[0]);
        if (result.first.size() > size_t(logit_rounds + 1)) return;
        const size_t at = result.second.size();
        result.second.resize(at + size_t(d.vocab));
        require(api->logits(seq, 0, result.second.data() + at) == 0, "read all float32 logits");
      };
      require(api->prefill(prefill, seq, tokens.data(), rows, &gen) == 0, "prefill exact placement");
      read();
      flyx_plan_facts before{}, after{};
      flyx_graph_stats graphs_before{};
      require(api->graph_stats(seq, &graphs_before) == 0, "read sequence graphs before decode");
      require(api->plan_facts(m, &before) == 0, "read graph counters before decode");
      for (int i = 0; i < rounds; ++i) {
        require(api->launch(round, seq, &gen) == 0, "launch decode at exact placement");
        read();
      }
      require(api->plan_facts(m, &after) == 0, "read graph counters after decode");
      flyx_graph_stats graphs{};
      require(api->graph_stats(seq, &graphs) == 0, "read sequence graphs");
      if (staged) {
        require(after.graph_captures == before.graph_captures, "staging keeps the resident graph cached");
      } else {
        require(graphs.from_graph > graphs_before.from_graph, "replay a graph at resident placement");
        require(warm ? after.graph_captures == before.graph_captures : after.graph_captures > before.graph_captures,
                "returning to resident weight addresses reuses the original graph");
      }
      require(api->request_boundary(seq, 0) == 0, "end request");
      std::printf("output %s tokens=", name);
      for (const int tok : result.first) std::printf("%d,", tok);
      std::printf(" captures=%llu capture_ms=%.6f graph_rounds=%llu\n",
                  (unsigned long long)(after.graph_captures - before.graph_captures),
                  (after.capture_seconds - before.capture_seconds) * 1e3,
                  (unsigned long long)(graphs.from_graph - graphs_before.from_graph));
      if (logits_prefix) {
        std::ofstream raw(std::string(logits_prefix) + "-" + name + ".f32", std::ios::binary);
        raw.write(reinterpret_cast<const char*>(result.second.data()), result.second.size() * sizeof(float));
        require(bool(raw), "write raw logits");
      }
      return result;
    };
    if (!move) return run("load-streamed", true);
    const Trace before = run("load-resident", false);
    flyx_layer_residency_cost cost{};
    auto apply = [&](const std::vector<flyx_layer_residency>& target) {
      return api->layer_residency(m, target.data(), uint32_t(target.size()), nullptr, &cost);
    };
    auto invalid = streamed;
    invalid.back().resident_experts = 1;
    flyx_opened_placement before_refusal{}, after_refusal{};
    require(api->opened_placement(m, &before_refusal) == 0, "observe before refusal");
    require(apply(invalid) != 0 && cost.ms == 0, "invalid expert target refuses whole transaction");
    require(api->request_boundary(seq, 1) == 0 && apply(streamed) == 1 && cost.ms == 0,
            "open request refuses before changing weights");
    require(api->request_boundary(seq, 0) == 0, "close request used for refusal check");
    refuse_room = true;
    const int refused = apply(streamed);
    refuse_room = false;
    require(refused == FLYX_ERR_OOM && cost.ms == 0, "staging allocation failure refuses whole transaction");
    expect_layout(m, resident);
    require(api->opened_placement(m, &after_refusal) == 0 &&
                before_refusal.placement_epoch == after_refusal.placement_epoch &&
                before_refusal.device_weight_bytes == after_refusal.device_weight_bytes,
            "refusals preserve placement version and bytes");
    if (changed_expert_layer >= 0) {
      expert_copy_fault_for_test(1, 1, cudaErrorMemoryAllocation);
      const int copy_refused = apply(streamed);
      expert_copy_fault_for_test(0, 0, 0);
      require(copy_refused != 0 && cost.ms == 0, "expert copy refusal leaves the dense move unpublished");
      expect_layout(m, resident);
    }
    require(apply(streamed) == 0, "move dense layers, embed, head and experts together");
    if (changed_expert_layer >= 0) {
      const auto& down = cost.to_host[FLYX_WEIGHT_ROUTED_EXPERT];
      require(down.backing_bytes > 0 && down.backing_bytes >= down.bytes,
              "expert eviction reports changed backing even with an existing host copy");
    }
    print_moves("apply-streamed", -1, cost);
    expect_layout(m, streamed);
    const Trace result = run("moved-streamed", true);
    require(api->request_boundary(seq, 1) == 0 && api->request_boundary(seq, 2) == 0,
            "enter the sole live request's quiescence barrier");
    require(apply(resident) == 0, "move weights back to original placement");
    require(api->request_boundary(seq, 0) == 0, "end request after restoring placement");
    print_moves("apply-resident", -1, cost);
    expect_layout(m, resident);
    if (changed_expert_layer >= 0) {
      // Refuse the next unmap after the first fixed range has been rebound.
      vmm_fault_for_test(3, 1, CUDA_ERROR_OUT_OF_MEMORY);
      const int remap_refused = apply(streamed);
      vmm_fault_for_test(0, 0, 0);
      require(remap_refused != 0 && cost.ms == 0, "remap refusal rolls back the whole transaction");
      expect_layout(m, resident);
    }
    const Trace restored = run("moved-resident", false, true);
    require(before.first == restored.first &&
                std::memcmp(before.second.data(), restored.second.data(), before.second.size() * sizeof(float)) == 0,
            "original placement recovered bit for bit in the same session");
    return result;
  };
  const Trace at_load = capture(streamed, false);
  const Trace at_request = capture(resident, true);
  require(at_load.first == at_request.first &&
              std::memcmp(at_load.second.data(), at_request.second.data(), at_load.second.size() * sizeof(float)) == 0,
          "load and live move give identical logits and greedy tokens");
  std::printf("parity tokens=%zu logits=%zu KL=0 bitwise=1\n", at_load.first.size(), at_load.second.size());
}

// A session's host arena in pages of its own, registered (flyx_seq::host_arena_alloc's fallback), as kernels read it:
// at its host address.  Every K/V position and every low-bit copy in host memory (FLYX_KV_STRATA, no device positions,
// every copy hosted: their codes and grids carved from the arena), the copies staged by DMA (the default) and by the
// stage kernel reading them in place (stage_dma=0).  A prompt's prefill and plain decoding's rounds give the tokens of
// the same session in the driver's mapped allocation, and the pages are unregistered and freed with the sequence.
// Where the device reads registered pages at another address (Windows' WDDM driver), the session is refused instead,
// saying so, with nothing left behind, and the next one, in the driver's allocation, gives those tokens.
void host_arena_hosted(const char* path) {
  struct Guard {
    ~Guard() { reset_resource_faults(); }
  } guard;
  ModelFile file;
  std::string err;
  require(file.open(path, &err), err.c_str());
  const auto model = models::open(file, interfaces::ModelOptions{}, &err);
  require(model != nullptr, err.c_str());
  const flyx_model_desc& d = model->desc();
  const flyx_backend_api* api = flyx_backend_get_api();
  constexpr int kCtx = 1024, kRows = 128, kPrompt = 300, kRounds = 24;
  const flyx_seq_layout layout{kCtx, 0, FLYX_KV_STRATA, 0, 1 << 20, FLYX_STRATA_INHERIT};
  std::vector<int32_t> prompt(kPrompt);
  for (int i = 0; i < kPrompt; ++i) prompt[size_t(i)] = (i * 7 + 3) % std::min(d.vocab, 300);
  const bool reads_registered = device_reads_registered_at_host();
  std::printf("cuda_loader_test host-arena-hosted: %s\n",
              reads_registered ? "registered pages read in place (the device reads them at the host's address)"
                               : "this device reads registered pages elsewhere: the session refused, the next one run");
  for (const char* options : {"", "stage_dma=0"}) {
    const std::string label = std::string("hosted copies, ") + (*options ? options : "the default staging");
    flyx_open_options opts{};
    opts.options = options;
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, (label + ": open: " + api->last_error()).c_str());
    flyx_seq_size size{};
    require(api->seq_size(m, &layout, &size) == 0 && size.copies > 0 && size.device_positions == 0 && size.host > 0,
            (label + ": every position and copy of the session in host memory").c_str());
    const auto pre = model->prefill_program();
    const flyx_program pp{FLYX_PHASE_PREFILL, 0, kRows, int32_t(pre.size()), pre.data()};
    const auto rnd = model->round_program(0, -1, false);
    const flyx_program rp{FLYX_PHASE_ROUND, 0, 1, int32_t(rnd.size()), rnd.data()};
    flyx_plan *pf = nullptr, *rd = nullptr;
    require(api->lower(m, &pp, &pf) == 0 && api->lower(m, &rp, &rd) == 0,
            (label + ": lower: " + api->last_error()).c_str());
    auto decode = [&]() {
      flyx_seq* seq = nullptr;
      require(api->seq_new_in(m, &layout, &seq) == 0 && seq != nullptr,
              (label + ": seq_new_in: " + api->last_error()).c_str());
      flyx_gen_params gen{};
      gen.top_p = 1.f;
      gen.limit = kCtx;
      std::vector<int32_t> out;
      flyx_round_result r{};
      bool ok = true;
      for (int at = 0; ok && at < kPrompt; at += kRows) {
        const int len = std::min(kRows, kPrompt - at);
        ok = api->prefill(pf, seq, prompt.data() + at, len, at + len == kPrompt ? &gen : nullptr) == 0;
      }
      ok = ok && api->read(seq, &r) == 0 && r.n_tokens == 1;
      if (ok) out.push_back(r.tokens[0]);
      for (int i = 0; ok && i < kRounds; ++i) {
        ok = api->launch(rd, seq, &gen) == 0 && api->read(seq, &r) == 0 && r.n_tokens == 1;
        if (ok) out.push_back(r.tokens[0]);
      }
      const std::string why = ok ? "" : api->last_error();
      api->seq_free(seq);
      require(ok, (label + ": prefill and rounds: " + why).c_str());
      return out;
    };
    reset_resource_faults();
    const auto want = decode();
    require(host_alloc_calls == 1 && register_calls == 0, (label + ": the reference in the driver's allocation").c_str());
    reset_resource_faults();
    host_alloc_fail_at = 1;
    host_alloc_error = cudaErrorAlreadyMapped;
    host_alloc_partial = true;
    if (reads_registered) {
      const auto got = decode();
      require(host_alloc_calls == 1 && register_calls == 1 && device_pointer_calls == 1 && registered != nullptr &&
                  unknown_to_cuda(registered) && unknown_to_cuda(host_alloc_left) &&
                  cudaPeekAtLastError() == cudaSuccess,
              (label + ": the arena in registered pages, freed with the sequence").c_str());
      require(got.size() == size_t(kRounds + 1) && got == want,
              (label + ": the tokens of the driver's allocation from registered pages").c_str());
    } else {
      flyx_seq* refused = reinterpret_cast<flyx_seq*>(uintptr_t(0x1));
      const int rc = api->seq_new_in(m, &layout, &refused);
      const std::string why = api->last_error();
      require(rc == FLYX_ERR_HOST_OOM && refused == nullptr && register_calls == 0 &&
                  unknown_to_cuda(host_alloc_left) && cudaPeekAtLastError() == cudaSuccess &&
                  why.find("another address") != std::string::npos,
              (label + ": refused, saying the device reads registered pages elsewhere (" + why + ")").c_str());
      reset_resource_faults();
      const auto got = decode();
      require(host_alloc_calls == 1 && register_calls == 0 && got == want,
              (label + ": the next session in the driver's allocation, the reference's tokens").c_str());
    }
    api->plan_free(rd);
    api->plan_free(pf);
    api->close(m);
  }
}

void plan_facts_static_key_and_cache() {
  volatile int32_t live_cap = 8;
  BackendOptions o;
  o.cpu_cap = &live_cap;
  o.cpu_quota_milli = 8000;
  o.cpu_brand = "test-cpu";
  const uint64_t k_before = expert_path_machine_key(o);
  live_cap = 1;  // simulate live CoreLedger leases reducing *cpu_cap
  const uint64_t k_after = expert_path_machine_key(o);
  require(k_before == k_after && k_before != 0,
          "expert_path_machine_key must stay invariant when live *cpu_cap changes");
  o.cpu_quota_milli = 1000;
  const uint64_t k_quota = expert_path_machine_key(o);
  require(cpu_static_threads(8000) == 1 || k_quota != k_before,
          "expert_path_machine_key tracks static cpu_quota_milli");
}

void plan_apply_validation() {
  flyx_bmodel m;
  flyx_cold_state st{};
  flyx_cold_plan bad_mode{};
  bad_mode.epoch = 7;
  bad_mode.hybrid_mode = 3;
  require(plan_apply(&m, &bad_mode, &st) != 0 && m.plan_epoch.load() == 0,
          "plan_apply rejects out-of-range hybrid_mode without mutating epoch");
  flyx_cold_plan no_pool{};
  no_pool.epoch = 9;
  no_pool.hybrid_mode = 1;
  no_pool.hybrid_restart = 1;
  require(plan_apply(&m, &no_pool, &st) != 0 && m.plan_epoch.load() == 0,
          "plan_apply rejects restart when no hybrid pool is present");
  g_error.clear();
}

void prefill_slab_reclaim_on_close() {
  if (!vmm_supported()) {
    std::printf("  skip prefill_slab_reclaim_on_close: the driver maps no memory\n");
    return;
  }
  flyx_bmodel m;
  size_t gran = 0;
  // On a device that maps memory a one-piece slab must come: a refusal here is a failure, not a skip.
  require(prefill_vmm_alloc(&m, 1, &gran, 1) && m.prefill_slab && gran > 0,
          "prefill_vmm_alloc gives a one-piece VMM slab where the driver maps memory");
  gran = m.prefill_slab->gran;
  prefill_vmm_free(&m);
  size_t actual = 0;
  void* va = prefill_vmm_alloc(&m, 4 * gran, &actual, 4 * gran);
  require(va != nullptr && m.prefill_slab && m.prefill_slab->handles.size() == 4,
          "prefill_vmm_alloc creates 4-piece VMM slab");
  m.prefill_bytes = actual;

  // Simulate two strata sessions holding 4 and 2 pieces of the shared prefill slab.
  flyx_seq s_big, s_small;
  s_big.m = &m;
  s_big.shared_prefill = m.prefill_slab;
  s_big.prefill_shared = 4 * gran;
  s_big.staging.push_back({});  // mark mapped/staging non-empty as build_mapped does
  m.prefill_slab->hold(4);

  s_small.m = &m;
  s_small.shared_prefill = m.prefill_slab;
  s_small.prefill_shared = 2 * gran;
  s_small.staging.push_back({});
  m.prefill_slab->hold(2);

  // Shrink prefill slab to 1 piece: 3 pieces must stay in kept while s_big holds 4.
  size_t fresh = 0;
  require(prefill_vmm_resize(&m, gran, &fresh), "prefill_vmm_resize shrinks to 1 piece");
  m.prefill_bytes = (m.prefill_slab->handles.size() + m.prefill_slab->kept.size()) * gran;
  require(m.prefill_slab->handles.size() == 1 && m.prefill_slab->kept.size() == 3,
          "shrunk slab keeps 3 pieces while 4-piece holder is open");
  flyx_memory_info mem{};
  require(flyx_backend_get_api()->memory(&m, &mem) == 0 && mem.workspace == 4 * gran && mem.workspace_kept == 4 * gran,
          "memory() reports 4-piece workspace and workspace_kept before close");

  // Closing s_big drops max holder from 4 to 2: pieces [2, 4) must be reclaimed immediately.
  s_big.release_mapped();
  require(m.prefill_slab->kept.size() == 1, "closing 4-piece session reclaims pieces above remaining 2-piece holder");
  require(flyx_backend_get_api()->memory(&m, &mem) == 0 && mem.workspace == 2 * gran && mem.workspace_kept == 2 * gran,
          "memory() drops workspace and workspace_kept to 2 pieces");

  // Closing s_small drops max holder to 0: remaining kept piece is reclaimed and workspace == 1 piece.
  s_small.release_mapped();
  require(m.prefill_slab->kept.empty(), "closing last session reclaims all kept pieces");
  require(flyx_backend_get_api()->memory(&m, &mem) == 0 && mem.workspace == gran && mem.workspace_kept == 0,
          "memory() drops workspace to 1 piece and workspace_kept to 0");

  // Grow back to 4 pieces (launching default-stream cudaMemset on the new tail) and immediately shrink + reclaim:
  // prefill_vmm_resize() must synchronize before unmapping the newly zeroed tail pages.
  require(prefill_vmm_resize(&m, 4 * gran, &fresh), "prefill_vmm_resize grows back to 4 pieces");
  m.prefill_bytes = (m.prefill_slab->handles.size() + m.prefill_slab->kept.size()) * gran;
  require(prefill_vmm_resize(&m, gran, &fresh), "prefill_vmm_resize immediately shrinks grown slab to 1 piece");
  m.prefill_bytes = (m.prefill_slab->handles.size() + m.prefill_slab->kept.size()) * gran;
  require(m.prefill_slab->handles.size() == 1 && m.prefill_slab->kept.empty(),
          "immediate shrink after grow releases unheld tail pieces cleanly");
  require(flyx_backend_get_api()->memory(&m, &mem) == 0 && mem.workspace == gran && mem.workspace_kept == 0,
          "memory() succeeds after grow-then-shrink with no async VMM page fault");

  prefill_vmm_free(&m);
}

void resolve_expert_path_guards() {
  // Build a minimal synthetic NVFP4 MoE model desc whose cold CPU offload exceeds any realistic host/commit room
  // (or triggers plan_offload refusal when pinned budget is tight), and verify:
  // (1) host_room=0 still honors Windows commit_headroom() when device_vram is huge (no silent bypass);
  // (2) plan_offload failure logs cleanly without formatting UINT64_MAX ("17179869184.00 GiB").
  if (!expert_pages_supported()) return;
  const size_t gran = vmm_granularity();
  constexpr int hidden = 256, inter = 256;
  // Size e dynamically from vmm_granularity() so every payload plane (down >= gran, gate_up/separate >= 2*gran) is
  // guaranteed mappable regardless of device VMM page size (64 KiB, 2 MiB, 4 MiB, ...).
  const size_t down_payload_per_expert = size_t(hidden) * (inter / 2);
  const int e = std::max(32, int((gran + down_payload_per_expert - 1) / down_payload_per_expert));
  const size_t gu_bytes = size_t(e) * (2 * inter) * (hidden / 2 + hidden / 16);
  const size_t dn_bytes = size_t(e) * hidden * (inter / 2 + inter / 16);
  const size_t rt_bytes = size_t(e) * hidden * 2;
  std::vector<uint8_t> gu_buf(gu_bytes, 0), dn_buf(dn_bytes, 0), rt_buf(rt_bytes, 0);
  flyx_tensor_view views[3] = {};
  views[0].name = "gate_up";
  views[0].dtype = FLYX_DT_GGML_NVFP4;
  views[0].ndim = 3;
  views[0].shape[0] = e;
  views[0].shape[1] = 2 * inter;
  views[0].shape[2] = hidden;
  views[0].data = gu_buf.data();
  views[0].nbytes = gu_bytes;
  views[1].name = "down";
  views[1].dtype = FLYX_DT_GGML_NVFP4;
  views[1].ndim = 3;
  views[1].shape[0] = e;
  views[1].shape[1] = hidden;
  views[1].shape[2] = inter;
  views[1].data = dn_buf.data();
  views[1].nbytes = dn_bytes;
  views[2].name = "router";
  views[2].dtype = FLYX_DT_BF16;
  views[2].ndim = 2;
  views[2].shape[0] = e;
  views[2].shape[1] = hidden;
  views[2].data = rt_buf.data();
  views[2].nbytes = rt_bytes;
  flyx_weight weights[3] = {};
  weights[0].t = &views[0];
  weights[1].t = &views[1];
  weights[2].t = &views[2];
  flyx_block blk{};
  blk.kind = FLYX_BLOCK_MOE;
  blk.moe.n_experts = e;
  blk.moe.top_k = 4;
  blk.moe.hidden = hidden;
  blk.moe.inter = inter;
  blk.moe.gate_up = 0;
  blk.moe.down = 1;
  blk.moe.router = 2;
  blk.moe.router_bias = -1;
  blk.moe.gate = blk.moe.up = -1;
  blk.moe.gate_b = blk.moe.up_b = blk.moe.down_b = blk.moe.router_logit_b = -1;
  flyx_model_desc desc{};
  desc.n_weights = 3;
  desc.weights = weights;
  desc.n_blocks = 1;
  desc.blocks = &blk;

  // Test with host_room = 0 and a huge hypothetical device_vram (1 PiB) + held_pinned = 0:
  // On Windows (where commit_headroom() > 0), if auto initially picks cpu, commit check must reject it even though
  // host_room == 0. On all platforms, reason must never format UINT64_MAX (17179869184.00 GiB).
  BackendOptions o = resolved("gpu_experts=0", {});
  o.host_room = 0;
  std::string why;
  resolve_nvfp4_decode(desc, &o);
  resolve_expert_path(desc, &o, &why, /*held_pinned=*/0, /*device_vram=*/1ull << 50);
  require(why.find("17179869184") == std::string::npos,
          ("resolve_expert_path never formats UINT64_MAX in log reason: " + why).c_str());
#ifdef _WIN32
  require(o.expert_direct,
          ("resolve_expert_path rejects CPU path on huge device_vram even when host_room == 0: " + why).c_str());
#endif

  // Also test tiny host_room (1 MiB) with non-zero held_pinned: must not pick CPU path and must log cleanly.
  BackendOptions o2 = resolved("gpu_experts=0", {});
  o2.host_room = 1ull << 20;
  std::string why2;
  resolve_nvfp4_decode(desc, &o2);
  resolve_expert_path(desc, &o2, &why2, /*held_pinned=*/64ull << 20, /*device_vram=*/1ull << 30);
  require(o2.expert_direct && why2.find("17179869184") == std::string::npos,
          ("resolve_expert_path with small host_room and held_pinned rejects CPU path cleanly: " + why2).c_str());

  // With expert_prefill_min=0, keep_expert_archive is false before resolve_expert_path in both estimate_options and
  // open_model: host guard counts only ColdMatrix::data (no pinned bank archive), and estimate_load agrees with open.
  BackendOptions o3 = resolved("gpu_experts=0,expert_prefill_min=0,expert_cpu_planes=0", {});
  o3.keep_expert_archive = o3.expert_prefill_min != 0;
  o3.host_room = 1ull << 20;
  std::string why3;
  resolve_nvfp4_decode(desc, &o3);
  resolve_expert_path(desc, &o3, &why3, /*held_pinned=*/0, /*device_vram=*/1ull << 30);
  require(o3.expert_direct && why3.find("17179869184") == std::string::npos,
          ("resolve_expert_path with expert_prefill_min=0 and tiny host_room rejects CPU path cleanly: " + why3).c_str());
  if (why3.find("host room") != std::string::npos)
    require(why3.find("the CPU's copy of the cold experts") != std::string::npos,
            ("expert_prefill_min=0 host-guard reason names only the CPU copy, not archive planes: " + why3).c_str());
  {
    // Verify estimate_load and resolve_expert_path agree with open's plan_offload when expert_prefill_min=0:
    // keep_expert_archive is false before resolve_expert_path, so the host guard counts only ColdMatrix::data.
    BackendOptions o4 = resolved("gpu_experts=0,expert_prefill_min=0,expert_cpu_planes=0", {});
    o4.keep_expert_archive = o4.expert_prefill_min != 0;
    BackendOptions with_arch = o4;
    with_arch.keep_expert_archive = true;
    with_arch.expert_direct = o4.expert_direct = false;
    const LoadLayout no_arch_plan = plan_offload(desc, o4);
    const LoadLayout with_arch_plan = plan_offload(desc, with_arch);
    const uint64_t no_arch_bytes = no_arch_plan.pinned_bytes + no_arch_plan.pageable_bytes;
    const uint64_t with_arch_bytes = with_arch_plan.pinned_bytes + with_arch_plan.pageable_bytes;
    require(no_arch_plan.pinned_bytes < with_arch_plan.pinned_bytes && no_arch_bytes > 0 &&
                no_arch_bytes < with_arch_bytes,
            "expert_prefill_min=0 drops pinned archive bytes from plan_offload");
    // A host_room between the two thresholds passes without the archive and fails with it.
    const uint64_t mid_room = uint64_t(double(no_arch_bytes) / kCpuPathHostShare) + 1024;
    require(cpu_path_fits_host(no_arch_bytes, mid_room) && !cpu_path_fits_host(with_arch_bytes, mid_room),
            "mid_room separates no-archive and with-archive CPU path host footprints");
    struct RatesGuard {
      explicit RatesGuard(const PathRates& r) { expert_path_rates_override_for_test(&r); }
      ~RatesGuard() { expert_path_rates_override_for_test(nullptr); }
    };
    // Deterministic CPU-winning rates at 1r so the mid_room archive-threshold check never skips on fast-link hosts.
    PathRates cpu_win{};
    cpu_win.link = 25.0;
    cpu_win.link_mapped = 24.0;
    cpu_win.cpu_gpu = cpu_win.cpu_ggml = 75.0;
    cpu_win.cpu_gpu_r1 = cpu_win.cpu_ggml_r1 = 65.0;
    cpu_win.cpu_gpu_r4 = cpu_win.cpu_ggml_r4 = 72.0;
    cpu_win.exact_q8 = cpu_win.exact_vec = 45.0;
    cpu_win.hybrid_link_q8 = cpu_win.hybrid_link_vec = 24.0;
    cpu_win.hybrid_exact_q8 = cpu_win.hybrid_exact_vec = 45.0;
    cpu_win.cpu_threads = 8;
    cpu_win.hybrid_threads = 7;
    if (expert_pages_supported()) {
      constexpr uint64_t kSynthVram = 1ull << 24, kSynthTotal = 1ull << 28;
      size_t live_free = 0, live_total = 0;
      const bool have_live_vram = gpu_memory(&live_free, &live_total) && live_free >= (256ull << 20);
      cudaGetLastError();
      const uint64_t tight_commit = have_live_vram ? uint64_t(live_free) : (256ull << 20);
      RatesGuard rg_mid(cpu_win);
      {
        // Simulate a busy Windows host whose commit headroom is below live_free / kCpuPathHostShare (0.75 * tight <
        // live_free) so device_vram == 0 triggers the commit guard while an explicit synthetic VRAM budget isolates
        // the mid_room host-room threshold deterministically.
        CommitHeadroomGuard cg_busy(tight_commit);
        if (have_live_vram) {
          BackendOptions o5_live = resolved("gpu_experts=0,expert_prefill_min=0,expert_cpu_planes=0", {});
          o5_live.keep_expert_archive = false;
          o5_live.host_room = mid_room;
          resolve_nvfp4_decode(desc, &o5_live);
          std::string why_live;
          resolve_expert_path(desc, &o5_live, &why_live, /*held_pinned=*/0, /*device_vram=*/0);
          require(o5_live.expert_direct && o5_live.expert_cpu_refused &&
                      why_live.find("commit headroom") != std::string::npos,
                  ("L3 regression check: device_vram=0 trips commit guard under tight commit headroom: " + why_live)
                      .c_str());
        }
        // 1) expert_prefill_min=0 under mid_room: no archive -> fits -> BOTH resolve_expert_path and estimate_load pick
        //    CPU (cold_path == 3) with exact no_arch_plan pinned/pageable byte totals.
        BackendOptions o5 = resolved("gpu_experts=0,expert_prefill_min=0,expert_cpu_planes=0", {});
        o5.keep_expert_archive = o5.expert_prefill_min != 0;
        o5.host_room = mid_room;
        resolve_nvfp4_decode(desc, &o5);
        resolve_expert_path(desc, &o5, nullptr, /*held_pinned=*/0, kSynthVram);
        flyx_open_options oo{};
        oo.options = "gpu_experts=0,expert_prefill_min=0,expert_cpu_planes=0";
        oo.ple_host_room = mid_room;
        flyx_load_estimate est{};
        g_error.clear();
        require(estimate_load(&desc, &oo, kSynthVram, kSynthTotal, &est) == 0 && !o5.expert_direct &&
                    est.cold_path == 3 && est.offload_pinned_bytes == no_arch_plan.pinned_bytes &&
                    est.offload_pageable_bytes == no_arch_plan.pageable_bytes,
                ("L3: expert_prefill_min=0 under mid_room picks CPU in both open and estimate with exact byte totals"
                 " (direct=" +
                 std::to_string(int(o5.expert_direct)) + ", cold_path=" + std::to_string(est.cold_path) +
                 (o5.expert_cpu_refusal.empty() ? "" : ", refusal=" + o5.expert_cpu_refusal) + ")")
                    .c_str());
        // 2) expert_prefill_min=1 under the SAME mid_room: archive exceeds 75% host room -> BOTH refuse CPU and pick
        //    hybrid (cold_path == 2).
        BackendOptions o5_arch = resolved("gpu_experts=0,expert_prefill_min=1,expert_cpu_planes=0", {});
        o5_arch.keep_expert_archive = o5_arch.expert_prefill_min != 0;
        o5_arch.host_room = mid_room;
        resolve_nvfp4_decode(desc, &o5_arch);
        resolve_expert_path(desc, &o5_arch, nullptr, /*held_pinned=*/0, kSynthVram);
        flyx_open_options oo_arch{};
        oo_arch.options = "gpu_experts=0,expert_prefill_min=1,expert_cpu_planes=0";
        oo_arch.ple_host_room = mid_room;
        flyx_load_estimate est_arch{};
        require(estimate_load(&desc, &oo_arch, kSynthVram, kSynthTotal, &est_arch) == 0 && o5_arch.expert_direct &&
                    o5_arch.expert_hybrid > 0 && est_arch.cold_path == 2 &&
                    o5_arch.expert_cpu_refusal.find("host room") != std::string::npos,
                "L3: expert_prefill_min=1 under mid_room refuses CPU on host room and picks hybrid in both open and "
                "estimate");
        // 3) Separate gate/up auto-eligible all-NVFP4 model (Qwen4Exp layout with >=50% NVFP4): use 2*inter per
        //    projection so each separate plane is 2 MiB (>= VMM mapping granularity), crossing both the archive
        //    host-room threshold (min=0 -> CPU, min=1 -> hybrid) and the 1r/4r round-shape threshold.
        const int s_inter = 2 * inter;
        flyx_tensor_view s_gate = views[0], s_up = views[0], s_down = views[1], s_router = views[2];
        s_gate.name = "gate";
        s_gate.shape[1] = s_inter;
        s_gate.nbytes = gu_bytes;
        s_up.name = "up";
        s_up.shape[1] = s_inter;
        s_up.nbytes = gu_bytes;
        s_down.name = "down";
        s_down.shape[2] = s_inter;
        s_down.data = gu_buf.data();
        s_down.nbytes = gu_bytes;
        flyx_weight s_weights[4]{};
        s_weights[0].t = &s_gate;
        s_weights[1].t = &s_up;
        s_weights[2].t = &s_down;
        s_weights[3].t = &s_router;
        flyx_block s_blk = blk;
        s_blk.moe.inter = s_inter;
        s_blk.moe.separate_gate_up = 1;
        s_blk.moe.gate_up = -1;
        s_blk.moe.gate = 0;
        s_blk.moe.up = 1;
        s_blk.moe.down = 2;
        s_blk.moe.router = 3;
        flyx_model_desc s_desc = desc;
        s_desc.n_blocks = 1;
        s_desc.blocks = &s_blk;
        s_desc.n_weights = 4;
        s_desc.weights = s_weights;
        BackendOptions s_no = resolved("gpu_experts=0,expert_prefill_min=0,expert_cpu_planes=0", {});
        s_no.keep_expert_archive = false;
        s_no.expert_direct = false;
        BackendOptions s_yes = s_no;
        s_yes.keep_expert_archive = true;
        const LoadLayout sp_no = plan_offload(s_desc, s_no);
        const LoadLayout sp_yes = plan_offload(s_desc, s_yes);
        const uint64_t s_mid = uint64_t(double(sp_no.pinned_bytes + sp_no.pageable_bytes) / kCpuPathHostShare) + 1024;
        require(nvfp4_expert_offload(s_desc, 0) &&
                    cpu_path_fits_host(sp_no.pinned_bytes + sp_no.pageable_bytes, s_mid) &&
                    !cpu_path_fits_host(sp_yes.pinned_bytes + sp_yes.pageable_bytes, s_mid),
                "L3: separate gate/up NVFP4 model is auto-eligible and s_mid separates archive thresholds");
        flyx_open_options soo0{}, soo1{};
        soo0.options = "gpu_experts=0,expert_prefill_min=0,expert_cpu_planes=0";
        soo0.ple_host_room = s_mid;
        soo1.options = "gpu_experts=0,expert_prefill_min=1,expert_cpu_planes=0";
        soo1.ple_host_room = s_mid;
        flyx_load_estimate sest0{}, sest1{};
        require(estimate_load(&s_desc, &soo0, kSynthVram, kSynthTotal, &sest0) == 0 && sest0.cold_path == 3 &&
                    sest0.offload_pinned_bytes == sp_no.pinned_bytes &&
                    sest0.offload_pageable_bytes == sp_no.pageable_bytes &&
                    estimate_load(&s_desc, &soo1, kSynthVram, kSynthTotal, &sest1) == 0 && sest1.cold_path == 2,
                "L3: separate gate/up NVFP4 crosses CPU->hybrid across expert_prefill_min=0 vs 1 under s_mid");
        PathRates s_cross{};
        s_cross.link = 57.0;
        s_cross.link_mapped = 47.0;
        s_cross.cpu_gpu = s_cross.cpu_ggml = 55.0;
        s_cross.cpu_gpu_r1 = s_cross.cpu_ggml_r1 = 32.0;
        s_cross.cpu_gpu_r4 = s_cross.cpu_ggml_r4 = 52.0;
        s_cross.exact_q8 = s_cross.exact_vec = 42.0;
        s_cross.hybrid_link_q8 = s_cross.hybrid_link_vec = 26.0;
        s_cross.hybrid_exact_q8 = s_cross.hybrid_exact_vec = 42.0;
        s_cross.cpu_threads = 8;
        s_cross.hybrid_threads = 7;
        RatesGuard rg_sc(s_cross);
        flyx_open_options s_oo1{}, s_oo4{};
        s_oo1.options = s_oo4.options = "gpu_experts=0";
        s_oo1.round_rows = 1;
        s_oo4.round_rows = 4;
        flyx_load_estimate se1{}, se4{};
        require(estimate_load(&s_desc, &s_oo1, kSynthVram, kSynthTotal, &se1) == 0 && se1.cold_path == 2 &&
                    estimate_load(&s_desc, &s_oo4, kSynthVram, kSynthTotal, &se4) == 0 && se4.cold_path == 3,
                "L3: separate gate/up auto-eligible NVFP4 crosses hybrid (1r) -> cpu (4r) in estimate_load");

        // R2-M7: real auto estimate_load -> api->open -> api->plan_facts parity across both sides of a forced 1r/4r
        // crossover on a mappable, hybrid-eligible NVFP4 MoE model (embed + moe + head).  api->open charges live free
        // VRAM against commit headroom on Windows, so hold ample headroom while exercising the open parity path.
        {
          CommitHeadroomGuard cg_open(uint64_t{1} << 40);
          constexpr int V = 32;
          std::vector<uint16_t> emb(size_t(V) * hidden, 0), hd(size_t(V) * hidden, 0);
          std::vector<float> nrm(hidden, 1.f);
          flyx_tensor_view ov[6]{};
          ov[0] = {"emb", FLYX_DT_BF16, 2, {V, hidden}, emb.data(), emb.size() * 2};
          ov[1] = {"nrm", FLYX_DT_F32, 1, {hidden}, nrm.data(), nrm.size() * 4};
          ov[2] = views[0];
          ov[3] = views[1];
          ov[4] = views[2];
          ov[5] = {"hd", FLYX_DT_BF16, 2, {V, hidden}, hd.data(), hd.size() * 2};
          flyx_weight ow[6] = {{&ov[0]}, {&ov[1]}, {&ov[2]}, {&ov[3]}, {&ov[4]}, {&ov[5]}};
          flyx_block ob[3]{};
          ob[0].kind = FLYX_BLOCK_EMBED;
          ob[0].embed = {hidden, V, 0, 0, {-1, 0, 0.0, 1e-6}};
          ob[1].kind = FLYX_BLOCK_MOE;
          ob[1].moe = blk.moe;
          ob[1].moe.gating = 1;
          ob[1].moe.norm = {1, 0, 0.0, 1e-6};
          ob[1].moe.gate_up = 2;
          ob[1].moe.down = 3;
          ob[1].moe.router = 4;
          ob[1].moe.post_conv = ob[1].moe.res_query = ob[1].moe.sconv = -1;
          ob[1].moe.loop_ctrl_down = ob[1].moe.loop_ctrl_gain = ob[1].moe.loop_ctrl_forget = -1;
          ob[2].kind = FLYX_BLOCK_HEAD;
          ob[2].head = {hidden, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};
          flyx_model_desc od{};
          od.hidden = hidden;
          od.vocab = V;
          od.weights = ow;
          od.n_weights = 6;
          od.blocks = ob;
          od.n_blocks = 3;
          const flyx_backend_api* api = flyx_backend_get_api();
          // Under relaxed Gate 4, auto prices at each requested round shape (hybrid at 1r -> cpu at 4r with
          // forced crossover rates) and open -> plan_facts -> plan_apply preserves that resolved path.
          for (const auto& [rr, expect_path] : {std::pair{1, 2}, std::pair{4, 3}}) {
            flyx_open_options oo{};
            oo.options = "head_cert=0,expert_profile=0,embed=gpu,expert_path=auto";
            oo.gpu_experts_plus_one = flyx_encode_cap(4);
            oo.round_rows = rr;
            oo.ple_host_room = 1ull << 30;
            flyx_load_estimate est{};
            require(estimate_load(&od, &oo, 0, 0, &est) == 0 && est.cold_path == expect_path,
                    ("R2-M7: auto estimate_load resolves round_rows=" + std::to_string(rr) + " to path " +
                     std::to_string(expect_path))
                        .c_str());
            flyx_bmodel* bm = nullptr;
            require(api->open(&od, &oo, &bm) == 0 && bm != nullptr,
                    ("R2-M7: auto open succeeds at round_rows=" + std::to_string(rr)).c_str());
            flyx_plan_facts facts{};
            const int frc = api->plan_facts(bm, &facts);
            flyx_cold_state actual{};
            const int arc = api->plan_apply(bm, nullptr, &actual);
            api->close(bm);
            require(frc == 0 && facts.path == est.cold_path,
                    ("R2-M7: opened plan_facts.path matches estimate_load.cold_path at round_rows=" +
                     std::to_string(rr) + " (facts=" + std::to_string(facts.path) +
                     ", est=" + std::to_string(est.cold_path) + ")")
                        .c_str());
            const int expect_arith = expect_path == 3 ? FLYX_EXPERT_ARITHMETIC_SPLIT_DEPENDENT
                                                      : FLYX_EXPERT_ARITHMETIC_PLACEMENT_INVARIANT;
            // Under ABI 90, PLACEMENT_INVARIANT represents non-split-pinned cold execution (mapped and Gate 4
            // KL-equivalent hybrid; hybrid is timing-dependent rather than bit-invariant).
            require(arc == 0 && actual.path == est.cold_path && actual.expert_arithmetic == expect_arith,
                    "CPU path reports split-dependent arithmetic and hybrid path reports non-split-pinned (ABI 90)");
          }
        }
      }
    }
    // Verify round_rows propagates directly into resolve_expert_path and estimate_load without 1-row pinning.
    BackendOptions o6 = resolved("gpu_experts=0", {});
    o6.round_rows = 4;
    std::string why6;
    resolve_nvfp4_decode(desc, &o6);
    resolve_expert_path(desc, &o6, &why6);
    require(why6.find("4-row rounds") != std::string::npos &&
                why6.find("pinned to plain") == std::string::npos,
            ("resolve_expert_path prices at requested round_rows in auto reason: " + why6).c_str());
    flyx_open_options oo6{};
    oo6.options = "gpu_experts=0";
    oo6.round_rows = 4;
    flyx_load_estimate est6{};
    require(estimate_load(&desc, &oo6, 0, 0, &est6) == 0, "estimate_load succeeds with round_rows=4");
    // B1 (Gate 4): auto prices at requested round_rows (1r hybrid -> 4r cpu when crossover rates favor CPU at 4r).
    PathRates cross{};
    cross.link = 57.0;
    cross.link_mapped = 47.0;
    cross.cpu_gpu = cross.cpu_ggml = 55.0;
    cross.cpu_gpu_r1 = cross.cpu_ggml_r1 = 32.0;
    cross.cpu_gpu_r4 = cross.cpu_ggml_r4 = 52.0;
    cross.exact_q8 = cross.exact_vec = 42.0;
    cross.hybrid_link_q8 = cross.hybrid_link_vec = 26.0;
    cross.hybrid_exact_q8 = cross.hybrid_exact_vec = 42.0;
    cross.cpu_threads = 8;
    cross.hybrid_threads = 7;
    if (expert_pages_supported()) {
      constexpr uint64_t kSynthVram = 1ull << 24, kSynthTotal = 1ull << 28;
      size_t live_free = 0, live_total = 0;
      const uint64_t tight_commit =
          (gpu_memory(&live_free, &live_total) && live_free >= (256ull << 20)) ? uint64_t(live_free) : (256ull << 20);
      cudaGetLastError();
      CommitHeadroomGuard cg_b1(tight_commit);
      RatesGuard rg(cross);
      auto pick = [&](const flyx_model_desc& md, const std::string& opt_str, int rr) {
        BackendOptions bo = resolved(opt_str.c_str(), {});
        bo.round_rows = rr;
        bo.keep_expert_archive = bo.expert_prefill_min != 0;
        resolve_nvfp4_decode(md, &bo);
        resolve_expert_path(md, &bo, nullptr, 0, kSynthVram);
        return bo;
      };
      // 1) All-NVFP4 default (q8exact bundle) with archive kept: crosses hybrid (1r) -> cpu (4r).
      const auto q1 = pick(desc, "gpu_experts=0", 1);
      const auto q4 = pick(desc, "gpu_experts=0", 4);
      require(q1.expert_direct && q1.expert_hybrid > 0 && !q4.expert_direct && !q4.expert_hybrid,
              "q8exact all-NVFP4 crosses hybrid (1r) -> cpu (4r)");
      {
        flyx_open_options oo_q4{};
        oo_q4.options = "gpu_experts=0";
        oo_q4.round_rows = 4;
        flyx_load_estimate est_q4{};
        require(estimate_load(&desc, &oo_q4, kSynthVram, kSynthTotal, &est_q4) == 0 && est_q4.cpu_experts != 0,
                "placement-dependent CPU path reports cpu_experts != 0");
      }
      // 2) expert_cpu_order=ggml (deprecated no-op): crosses hybrid (1r) -> cpu (4r).
      const auto g1 = pick(desc, "gpu_experts=0,expert_cpu_order=ggml", 1);
      const auto g4 = pick(desc, "gpu_experts=0,expert_cpu_order=ggml", 4);
      require(g1.expert_direct && g1.expert_hybrid > 0 && !g4.expert_direct && !g4.expert_hybrid,
              "expert_cpu_order=ggml (no-op) crosses hybrid (1r) -> cpu (4r)");
      // 3) expert_cpu_kernels=0: crosses hybrid (1r) -> cpu (4r) cleanly, and forced cpu reports cpu_experts != 0.
      const auto k1 = pick(desc, "gpu_experts=0,expert_cpu_kernels=0", 1);
      const auto k4 = pick(desc, "gpu_experts=0,expert_cpu_kernels=0", 4);
      require(k1.expert_direct && k1.expert_hybrid > 0 && !k4.expert_direct && !k4.expert_hybrid,
              "expert_cpu_kernels=0 crosses hybrid (1r) -> cpu (4r)");
      {
        flyx_open_options oo_k{};
        oo_k.options = "gpu_experts=0,expert_path=cpu,expert_cpu_kernels=0";
        flyx_load_estimate est_k{};
        require(estimate_load(&desc, &oo_k, kSynthVram, kSynthTotal, &est_k) == 0 && est_k.cpu_experts != 0,
                "forced CPU path with expert_cpu_kernels=0 reports cpu_experts != 0");
      }
      // 4) expert_prefill_min=0 (!keep_expert_archive): crosses hybrid (1r) -> cpu (4r).
      const auto a1 = pick(desc, "gpu_experts=0,expert_prefill_min=0", 1);
      const auto a4 = pick(desc, "gpu_experts=0,expert_prefill_min=0", 4);
      require(a1.expert_direct && a1.expert_hybrid > 0 && !a4.expert_direct && !a4.expert_hybrid,
              "expert_prefill_min=0 crosses hybrid (1r) -> cpu (4r)");
      {
        flyx_open_options oo_a{};
        oo_a.options = "gpu_experts=0,expert_path=cpu,expert_prefill_min=0";
        flyx_load_estimate est_a{};
        require(estimate_load(&desc, &oo_a, kSynthVram, kSynthTotal, &est_a) == 0 && est_a.cpu_experts != 0,
                "forced CPU path with expert_prefill_min=0 reports cpu_experts != 0");
      }
      // 5) Mixed NVFP4 (>=50% bytes) + BF16 file: passes nvfp4_expert_offload but fails nvfp4_expert_file.
      std::vector<uint16_t> bf16_dn(size_t(e) * hidden * inter, 0);
      flyx_tensor_view tv_bf16_dn{};
      tv_bf16_dn.name = "dn_bf16";
      tv_bf16_dn.dtype = FLYX_DT_BF16;
      tv_bf16_dn.ndim = 3;
      tv_bf16_dn.shape[0] = e;
      tv_bf16_dn.shape[1] = hidden;
      tv_bf16_dn.shape[2] = inter;
      tv_bf16_dn.data = bf16_dn.data();
      tv_bf16_dn.nbytes = bf16_dn.size() * 2;
      flyx_weight mweights[4] = {weights[0], weights[1], weights[2], {&tv_bf16_dn}};
      flyx_block mblocks[2] = {blk, blk};
      mblocks[1].moe.down = 3;  // block 0 all-NVFP4 + block 1 NVFP4 gate_up & BF16 down => ~58% NVFP4
      flyx_model_desc mdesc = desc;
      mdesc.n_weights = 4;
      mdesc.weights = mweights;
      mdesc.n_blocks = 2;
      mdesc.blocks = mblocks;
      require(nvfp4_expert_offload(mdesc, 0) && !nvfp4_expert_file(mdesc),
              "mixed NVFP4+BF16 fixture passes nvfp4_expert_offload but not nvfp4_expert_file");
      const auto m1 = pick(mdesc, "gpu_experts=0", 1);
      const auto m4 = pick(mdesc, "gpu_experts=0", 4);
      require(m1.expert_direct && !m1.expert_hybrid && !m4.expert_direct && !m4.expert_hybrid,
              "mixed NVFP4+BF16 file (mma rounds) crosses mapped (1r) -> cpu (4r)");
      // 6) R2-B1: NVFP4 gate_up (2*inter*hidden, ~51% bytes) + Q8_0 down (hidden*inter, ~49% bytes) passes both
      //    nvfp4_expert_offload and nvfp4_expert_file.
      {
        const size_t q8_blocks = size_t(e) * size_t(hidden) * size_t(inter / 32);
        std::vector<uint8_t> q8_dn(q8_blocks * 34, 0);
        flyx_tensor_view tv_q8_dn{};
        tv_q8_dn.name = "dn_q8";
        tv_q8_dn.dtype = FLYX_DT_GGML_Q8_0;
        tv_q8_dn.ndim = 3;
        tv_q8_dn.shape[0] = e;
        tv_q8_dn.shape[1] = hidden;
        tv_q8_dn.shape[2] = inter;
        tv_q8_dn.data = q8_dn.data();
        tv_q8_dn.nbytes = q8_dn.size();
        flyx_weight qweights[3] = {weights[0], {&tv_q8_dn, nullptr, nullptr, FLYX_ACT_Q8, 0}, weights[2]};
        flyx_model_desc qdesc = desc;
        qdesc.n_weights = 3;
        qdesc.weights = qweights;
        require(nvfp4_expert_offload(qdesc, 0) && nvfp4_expert_file(qdesc),
                "R2-B1: NVFP4 gate_up + Q8_0 down fixture passes nvfp4_expert_offload and nvfp4_expert_file");
        const auto p1 = pick(qdesc, "gpu_experts=0", 1);
        const auto p4 = pick(qdesc, "gpu_experts=0", 4);
        require(p1.expert_direct && !p4.expert_direct && !p4.expert_hybrid,
                "R2-B1: packed Q8_0 with Q8 activations crosses non-CPU (1r) -> cpu (4r)");
        {
          flyx_open_options oo_p{};
          oo_p.options = "gpu_experts=0,expert_path=cpu";
          flyx_load_estimate est_p{};
          require(estimate_load(&qdesc, &oo_p, kSynthVram, kSynthTotal, &est_p) == 0 && est_p.cpu_experts != 0,
                  "R2-B1: packed Q8_0 + Q8 activations CPU path reports cpu_experts != 0");
        }
        const auto b1 = pick(qdesc, "gpu_experts=0,blocks=bf16", 1);
        const auto b4 = pick(qdesc, "gpu_experts=0,blocks=bf16", 4);
        require(b1.expert_direct && !b4.expert_direct && !b4.expert_hybrid,
                "R2-B1: blocks=bf16 crosses non-CPU (1r) -> cpu (4r) on NVFP4+Q8_0");
        {
          flyx_open_options oo_b{};
          oo_b.options = "gpu_experts=0,expert_path=cpu,blocks=bf16";
          flyx_load_estimate est_b{};
          require(estimate_load(&qdesc, &oo_b, kSynthVram, kSynthTotal, &est_b) == 0 && est_b.cpu_experts != 0,
                  "R2-B1: blocks=bf16 CPU path reports cpu_experts != 0");
        }
        qweights[1].activations = FLYX_ACT_FORMAT;
        const auto x1 = pick(qdesc, "gpu_experts=0", 1);
        const auto x4 = pick(qdesc, "gpu_experts=0", 4);
        require(x1.expert_direct && !x4.expert_direct && !x4.expert_hybrid,
                "R2-B1: exact activations crosses non-CPU (1r) -> cpu (4r) on NVFP4+Q8_0");
        {
          flyx_open_options oo_x{};
          oo_x.options = "gpu_experts=0,expert_path=cpu";
          flyx_load_estimate est_x{};
          require(estimate_load(&qdesc, &oo_x, kSynthVram, kSynthTotal, &est_x) == 0 && est_x.cpu_experts != 0,
                  "R2-B1: exact activations CPU path reports cpu_experts != 0");
        }
      }
    }
    // B3 / R2-L1: v4 rate probes and cache keys bound expert_threads to the execution pool's cap (64 for ColdPool,
    // hardware_concurrency for RowPool), while the legacy v3 machine identity preserves unclamped explicit counts so
    // existing v3 plan calibrations remain matched.
    {
      const BackendOptions pool64 = resolved("expert_threads=64", {});
      const BackendOptions pool128 = resolved("expert_threads=128", {});
      const BackendOptions pool_huge = resolved("expert_threads=1000000", {});
      require(expert_path_rates_key_for_test(pool64) == expert_path_rates_key_for_test(pool_huge),
              "expert_threads is capped to ColdPool's 64-thread limit in v4 rate probes");
      require(expert_path_machine_key(pool64) != expert_path_machine_key(pool128),
              "R2-L1: legacy v3 machine identity preserves explicit expert_threads > 64");
      const int hw = int(std::max(1u, std::thread::hardware_concurrency()));
      const std::string row_cap_str = "expert_cpu_pool=0,expert_threads=" + std::to_string(hw);
      const BackendOptions row_cap = resolved(row_cap_str.c_str(), {});
      const BackendOptions row_huge = resolved("expert_cpu_pool=0,expert_threads=1000000", {});
      require(expert_path_rates_key_for_test(row_cap) == expert_path_rates_key_for_test(row_huge),
              "expert_threads is capped to RowPool's hardware_concurrency limit in v4 rate probes");
    }
  }
}

void separate_gate_up_cpu_offload() {
  // Verify separate_gate_up (Qwen4Exp) planning, host-memory accounting, estimate_load, bind(), and
  // expert_path=auto host-room guard on the CPU cold-expert path for NVFP4 and GGML block types.
  // expert_cpu_planes is a deprecated no-op (always keeps the data copy); both settings estimate identically.
  constexpr int H = 256, I = 128, E = 8, V = 32;
  const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
  const std::vector<float> norm_w(H, 1.f);
  const std::vector<uint16_t> router_w(size_t(E) * H, 0);
  const std::vector<uint8_t> nvfp4_gu(size_t(E) * I * (H / 64) * 36, 0);
  const std::vector<uint8_t> nvfp4_dn(size_t(E) * H * (I / 64) * 36, 0);
  const std::vector<uint16_t> head_w(size_t(V) * H, 0);

  flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
  flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
  flyx_tensor_view tv_gate{"gate", FLYX_DT_GGML_NVFP4, 3, {E, I, H}, nvfp4_gu.data(), nvfp4_gu.size()};
  flyx_tensor_view tv_up{"up", FLYX_DT_GGML_NVFP4, 3, {E, I, H}, nvfp4_gu.data(), nvfp4_gu.size()};
  flyx_tensor_view tv_down{"down", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, nvfp4_dn.data(), nvfp4_dn.size()};
  flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
  flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gate}, {&tv_up}, {&tv_down}, {&tv_head}};

  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  auto& mb = blocks[1].moe;
  mb.hidden = H;
  mb.inter = I;
  mb.n_experts = E;
  mb.top_k = 2;
  mb.gating = 1;
  mb.norm_weights = 1;
  mb.route_scale = 1.f;
  mb.norm_eps = 1e-20f;
  mb.norm = {1, 0, 0.0, 1e-6};
  mb.router = 2;
  mb.router_bias = -1;
  mb.gate_up = -1;
  mb.separate_gate_up = 1;
  mb.gate = 3;
  mb.up = 4;
  mb.down = 5;
  mb.post_conv = mb.res_query = mb.sconv = -1;
  mb.loop_ctrl_down = mb.loop_ctrl_gain = mb.loop_ctrl_forget = -1;
  mb.gate_b = mb.up_b = mb.down_b = mb.router_logit_b = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 6, V, 0.f, 0};

  flyx_model_desc d{};
  d.hidden = H;
  d.vocab = V;
  d.weights = weights;
  d.n_weights = 7;
  d.blocks = blocks;
  d.n_blocks = 3;

  // Stacked equivalent with 2*I gate|up for host-memory comparison.
  const std::vector<uint8_t> nvfp4_stacked(size_t(E) * (2 * I) * (H / 64) * 36, 0);
  flyx_tensor_view tv_gu_stacked{"gu", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, nvfp4_stacked.data(),
                                 nvfp4_stacked.size()};
  flyx_weight weights_stacked[] = {
      {&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gu_stacked}, {&tv_down}, {&tv_head},
  };
  flyx_block blocks_stacked[3] = {blocks[0], blocks[1], blocks[2]};
  blocks_stacked[1].moe.separate_gate_up = 0;
  blocks_stacked[1].moe.gate_up = 3;
  blocks_stacked[1].moe.gate = blocks_stacked[1].moe.up = -1;
  blocks_stacked[1].moe.down = 4;
  blocks_stacked[2].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};
  flyx_model_desc d_stacked = d;
  d_stacked.weights = weights_stacked;
  d_stacked.n_weights = 6;
  d_stacked.blocks = blocks_stacked;

  for (int kept : {E, 4, 0}) {
    flyx_open_options opts{};
    opts.options = "expert_path=cpu,expert_cpu_kernels=0,expert_cpu_order=gpu,expert_profile=0";
    opts.gpu_experts_plus_one = flyx_encode_cap(kept);
    flyx_load_estimate est{};
    require(estimate_load(&d, &opts, 0, 0, &est) == 0 && bool(est.cpu_experts) == (kept < E),
            "generic CPU dots report split-dependent arithmetic for every split with cold experts");
  }

  std::string err;
  flyx_load_estimate est_copy{}, est_planes{};
  for (int planes : {0, 1}) {
    const std::string opt_str = "head_cert=0,blocks=packed,expert_profile=0,embed=gpu,expert_direct=0,"
                                "expert_cpu_planes=" +
                                std::to_string(planes);
    BackendOptions cpu_opt{};
    require(parse_options(opt_str.c_str(), &cpu_opt, &err), err.c_str());
    cpu_opt.gpu_experts = 4;
    cpu_opt.keep_expert_archive = true;
    resolve_nvfp4_decode(d, &cpu_opt);
    require(nvfp4_expert_offload(d, cpu_opt.gpu_experts),
            "nvfp4_expert_offload recognizes separate_gate_up NVFP4 model");

    const LoadLayout sep_plan = plan_offload(d, cpu_opt);
    const LoadLayout stk_plan = plan_offload(d_stacked, cpu_opt);
    require(!sep_plan.direct && sep_plan.cold.pairs > 0, "separate_gate_up CPU plan offloads cold experts");
    require(sep_plan.hot[3] == 4 && sep_plan.hot[4] == 4 && sep_plan.hot[5] == 4,
            "separate_gate_up CPU plan respects gpu_experts=4");
    require(sep_plan.pinned_bytes >= stk_plan.pinned_bytes && sep_plan.pageable_bytes >= stk_plan.pageable_bytes,
            "separate_gate_up CPU host-memory estimate accounts for all three projections");
    require(sep_plan.cold.layer_bytes[0] == 0 && sep_plan.cold.layer_bytes[1] == 0,
            "separate_gate_up CPU plan skips incompatible 2-projection layer_bytes");

    flyx_open_options opts{};
    opts.options = opt_str.c_str();
    opts.gpu_experts_plus_one = flyx_encode_cap(4);
    flyx_load_estimate est{};
    require(estimate_load(&d, &opts, 0, 0, &est) == 0, "estimate_load separate_gate_up NVFP4 CPU path");
    require(est.experts_per_layer == E && est.cpu_experts != 0 && est.cold_path == int32_t(ExpertPath::cpu) &&
                est.offload_pinned_bytes == sep_plan.pinned_bytes && est.offload_pinned_bytes > 0,
            "NVFP4 separate_gate_up reports placement-dependent arithmetic and a pinned CPU archive");
    if (planes == 0)
      est_copy = est;
    else
      est_planes = est;

    flyx_bmodel m(cpu_opt);
    bind(&m, d);
    const auto& f = std::get<MoeBlock>(m.blocks[1]);
    require(f.separate_gate_up && !f.mapped && f.cold_gu && f.cold_up && f.cold_down,
            "bind() populates cold_gu, cold_up, and cold_down for separate_gate_up CPU path");
    for (const auto& mat : {f.cold_gu, f.cold_up, f.cold_down}) {
      require(!mat->data.empty(),
              "separate_gate_up cold matrices keep their data copy (expert_cpu_planes is a deprecated no-op)");
    }
    require(m.bytes == est.weights_bytes && m.pinned_bytes == est.offload_pinned_bytes &&
                m.host_bytes - m.pinned_bytes == est.offload_pageable_bytes,
            ("separate_gate_up CPU estimate matches bind() bytes (planes=" + std::to_string(planes) +
             " dev=" + std::to_string(m.bytes) + "/" + std::to_string(est.weights_bytes) +
             " pin=" + std::to_string(m.pinned_bytes) + "/" + std::to_string(est.offload_pinned_bytes) +
             " page=" + std::to_string(m.host_bytes - m.pinned_bytes) + "/" +
             std::to_string(est.offload_pageable_bytes) + ")")
                .c_str());
  }
  require(est_copy.offload_pageable_bytes == est_planes.offload_pageable_bytes &&
              est_copy.offload_pinned_bytes == est_planes.offload_pinned_bytes,
          "expert_cpu_planes=1 estimates identically to 0 (deprecated no-op: the data copy is always kept)");

  // With a tight host_room, resolve_expert_path rejects the CPU path for separate_gate_up, and an unmappable
  // small-plane split (< vmm_granularity()) cannot silently fall back from mapped to the CPU path past that guard;
  // with ample room, the fallback succeeds and estimate_load reports the actual cold path (cpu, not mapped).
  if (expert_pages_supported()) {
    PathRates cpu_favored{};
    cpu_favored.link = 20.0;
    cpu_favored.link_mapped = 20.0;
    cpu_favored.cpu_gpu = cpu_favored.cpu_ggml = 100.0;
    cpu_favored.cpu_gpu_r1 = cpu_favored.cpu_ggml_r1 = 100.0;
    cpu_favored.cpu_gpu_r4 = cpu_favored.cpu_ggml_r4 = 100.0;
    cpu_favored.cpu_threads = 8;
    cpu_favored.hybrid_threads = 7;
    struct RatesOverrideGuard {
      explicit RatesOverrideGuard(const PathRates* r) { expert_path_rates_override_for_test(r); }
      ~RatesOverrideGuard() { expert_path_rates_override_for_test(nullptr); }
    } rates_guard(&cpu_favored);

    BackendOptions auto_opt = resolved("gpu_experts=0", {});
    auto_opt.host_room = 1ull << 16;  // 64 KiB: far below 3-projection cold bytes
    std::string why;
    resolve_nvfp4_decode(d, &auto_opt);
    resolve_expert_path(d, &auto_opt, &why, /*held_pinned=*/0, /*device_vram=*/1ull << 24);
    require(auto_opt.expert_direct && auto_opt.expert_cpu_refused,
            ("resolve_expert_path rejects CPU path for separate_gate_up when host_room is tight: " + why).c_str());

    // Build an explicitly sub-granularity separate_gate_up fixture (16 KiB payload < 64 KiB <= vmm_granularity())
    // so mapped->CPU fallback is guaranteed on 64 KiB-granularity devices too.
    constexpr int Hs = 128, Is = 64, Es = 4;
    const size_t small_payload = size_t(Es) * Is * (Hs / 2);  // 16 KiB
    if (vmm_granularity() > small_payload) {
      std::vector<uint16_t> s_emb(size_t(V) * Hs, 0), s_rt(size_t(Es) * Hs, 0), s_hd(size_t(V) * Hs, 0);
      std::vector<float> s_nrm(Hs, 1.f);
      std::vector<uint8_t> s_gu(size_t(Es) * Is * (Hs / 64) * 36, 0);
      std::vector<uint8_t> s_dn(size_t(Es) * Hs * (Is / 64) * 36, 0);
      flyx_tensor_view stv[] = {
          {"emb", FLYX_DT_BF16, 2, {V, Hs}, s_emb.data(), s_emb.size() * 2},
          {"nrm", FLYX_DT_F32, 1, {Hs}, s_nrm.data(), s_nrm.size() * 4},
          {"rt", FLYX_DT_BF16, 2, {Es, Hs}, s_rt.data(), s_rt.size() * 2},
          {"gate", FLYX_DT_GGML_NVFP4, 3, {Es, Is, Hs}, s_gu.data(), s_gu.size()},
          {"up", FLYX_DT_GGML_NVFP4, 3, {Es, Is, Hs}, s_gu.data(), s_gu.size()},
          {"down", FLYX_DT_GGML_NVFP4, 3, {Es, Hs, Is}, s_dn.data(), s_dn.size()},
          {"hd", FLYX_DT_BF16, 2, {V, Hs}, s_hd.data(), s_hd.size() * 2},
      };
      flyx_weight sw[] = {{&stv[0]}, {&stv[1]}, {&stv[2]}, {&stv[3]}, {&stv[4]}, {&stv[5]}, {&stv[6]}};
      flyx_block sblks[3] = {blocks[0], blocks[1], blocks[2]};
      sblks[0].embed.hidden = Hs;
      sblks[1].moe.hidden = Hs;
      sblks[1].moe.inter = Is;
      sblks[1].moe.n_experts = Es;
      sblks[2].head.hidden = Hs;
      flyx_model_desc ds = d;
      ds.hidden = Hs;
      ds.weights = sw;
      ds.blocks = sblks;

      flyx_open_options oo_tight{};
      oo_tight.options = "head_cert=0,blocks=packed,expert_profile=0,embed=gpu,expert_path=auto";
      oo_tight.gpu_experts_plus_one = flyx_encode_cap(2);
      oo_tight.ple_host_room = 1ull << 12;  // 4 KiB: far below 3-projection cold bytes
      flyx_load_estimate est_tight{};
      require(estimate_load(&ds, &oo_tight, 1ull << 24, 1ull << 28, &est_tight) != 0,
              "H2: unmappable small-plane split with tight host_room refuses auto mapped->CPU fallback");

      oo_tight.options = "head_cert=0,blocks=packed,expert_profile=0,embed=gpu,expert_path=mapped";
      require(estimate_load(&ds, &oo_tight, 1ull << 24, 1ull << 28, &est_tight) != 0,
              "H2: unmappable small-plane split with tight host_room refuses mapped->CPU fallback");

      flyx_open_options oo_ample = oo_tight;
      oo_ample.ple_host_room = 1ull << 30;  // 1 GiB: ample host room
      flyx_load_estimate est_ample{};
      require(estimate_load(&ds, &oo_ample, 1ull << 24, 1ull << 28, &est_ample) == 0 &&
                  est_ample.cold_path == int32_t(ExpertPath::cpu),
              "H2: mapped->CPU fallback with ample room succeeds and reports cold_path == cpu");
    }
  }

  // GGML mixed gate (Q8_0) + up (Q4_0) + down (Q8_0) separate_gate_up CPU offload: cpu_experts > 0 and bind matches est.
  const std::vector<uint8_t> q8_gu(size_t(E) * I * (H / 32) * 34, 0);
  const std::vector<uint8_t> q4_up(size_t(E) * I * (H / 32) * 18, 0);
  const std::vector<uint8_t> q8_dn(size_t(E) * H * (I / 32) * 34, 0);
  flyx_tensor_view tv_gate_q8{"gate_q8", FLYX_DT_GGML_Q8_0, 3, {E, I, H}, q8_gu.data(), q8_gu.size()};
  flyx_tensor_view tv_up_q4{"up_q4", FLYX_DT_GGML_Q4_0, 3, {E, I, H}, q4_up.data(), q4_up.size()};
  flyx_tensor_view tv_dn_q8{"dn_q8", FLYX_DT_GGML_Q8_0, 3, {E, H, I}, q8_dn.data(), q8_dn.size()};
  flyx_weight weights_nvfp4_q8[] = {
      {&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gate}, {&tv_up}, {&tv_dn_q8}, {&tv_head},
  };
  flyx_model_desc d_nvfp4_q8 = d;
  d_nvfp4_q8.weights = weights_nvfp4_q8;
  flyx_open_options opts_nvfp4_q8{};
  opts_nvfp4_q8.options = "expert_path=cpu,expert_profile=0,blocks=packed";
  opts_nvfp4_q8.gpu_experts_plus_one = flyx_encode_cap(4);
  for (int act : {FLYX_ACT_Q8, FLYX_ACT_FORMAT}) {
    weights_nvfp4_q8[5].activations = act;
    flyx_load_estimate est{};
    require(estimate_load(&d_nvfp4_q8, &opts_nvfp4_q8, 0, 0, &est) == 0 && est.cpu_experts != 0,
            "mixed NVFP4/Q8_0 CPU path always reports cpu_experts (Gate 4: no placement-invariant arithmetic)");
  }
  weights_nvfp4_q8[5].activations = FLYX_ACT_Q8;
  opts_nvfp4_q8.options = "expert_path=cpu,expert_profile=0,blocks=bf16,expert_simd=0";
  {
    BackendOptions dense_opt{};
    require(parse_options(opts_nvfp4_q8.options, &dense_opt, &err), err.c_str());
    dense_opt.gpu_experts = 4;
    resolve_nvfp4_decode(d_nvfp4_q8, &dense_opt);
    resolve_expert_path(d_nvfp4_q8, &dense_opt);
    flyx_bmodel m(dense_opt);
    bind(&m, d_nvfp4_q8);
    const auto& f = std::get<MoeBlock>(m.blocks[1]);
    require(f.cold_down && f.down.w && !f.down.q, "blocks=bf16 binds the Q8_0 down projection as BF16");
  }
  flyx_load_estimate dense_est{};
  require(estimate_load(&d_nvfp4_q8, &opts_nvfp4_q8, 0, 0, &dense_est) == 0 && dense_est.cpu_experts,
          "a BF16 cold projection is placement-dependent even with the Q8 input tag");
  flyx_weight weights_mix[] = {
      {&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gate_q8}, {&tv_up_q4}, {&tv_dn_q8}, {&tv_head},
  };
  weights_mix[3].activations = weights_mix[4].activations = weights_mix[5].activations = FLYX_ACT_Q8;
  flyx_model_desc d_mix = d;
  d_mix.weights = weights_mix;
  flyx_open_options opts_mix{};
  opts_mix.options = "head_cert=0,blocks=packed,expert_profile=0,embed=gpu,expert_direct=0";
  opts_mix.gpu_experts_plus_one = flyx_encode_cap(4);
  flyx_load_estimate est_mix{};
  require(estimate_load(&d_mix, &opts_mix, 0, 0, &est_mix) == 0, "estimate_load mixed separate_gate_up CPU path");
  require(est_mix.cpu_experts == 1, "mixed GGML separate_gate_up CPU path reports cpu_experts != 0");
  {
    BackendOptions mix_opt{};
    require(parse_options(opts_mix.options, &mix_opt, &err), err.c_str());
    mix_opt.gpu_experts = 4;
    mix_opt.keep_expert_archive = true;
    resolve_nvfp4_decode(d_mix, &mix_opt);
    flyx_bmodel m(mix_opt);
    bind(&m, d_mix);
    const auto& f = std::get<MoeBlock>(m.blocks[1]);
    require(f.cold_gu && f.cold_up && f.cold_down && f.cold_gu->dtype == FLYX_DT_GGML_Q8_0 &&
                f.cold_up->dtype == FLYX_DT_GGML_Q4_0 && f.cold_down->dtype == FLYX_DT_GGML_Q8_0,
            "bind() preserves mixed separate gate/up dtypes on CPU path");
    require(m.bytes == est_mix.weights_bytes && m.pinned_bytes == est_mix.offload_pinned_bytes &&
                m.host_bytes - m.pinned_bytes == est_mix.offload_pageable_bytes,
            "mixed separate_gate_up CPU estimate matches bind() device, pinned, and pageable bytes");
  }
}

void separate_gate_up_cold_visit() {
  uint64_t s = 0x9e3779b97f4a7c15ull;
  auto rng = [&]() -> uint64_t {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545f4914f6cdd1dull;
  };
  constexpr int E = 4, H = 256, I = 128, top_k = 2, n_rows = 3;
  const int pairs = n_rows * top_k;
  const int ids[pairs] = {2, 3, 2, 2, 3, 2};
  const int slots[pairs] = {0, 2, 3, 5, 1, 4};  // grouped: expert 2 has 4 slots, expert 3 has 2 slots
  const int offsets[3] = {0, 4, 6};
  const ColdMatrix::Groups groups{ids, slots, offsets, 2, top_k};
  std::vector<float> x_raw(size_t(n_rows) * H);
  for (auto& v : x_raw) v = float(int(rng() % 4097) - 2048) / 1024.f;
  RowPool rpool(2);
  ColdPool cpool(2, 0);

  auto fill_blocks = [&](int dtype, std::vector<uint8_t>& buf) {
    const int bbytes = flyx_block_bytes(dtype);
    for (auto& b : buf) b = uint8_t(rng());
    for (size_t i = 0; i < buf.size(); i += size_t(bbytes)) {
      if (dtype == FLYX_DT_GGML_NVFP4) {
        for (int g = 0; g < 4; ++g) buf[i + g] = uint8_t(40 + rng() % 40);
      } else if (dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_GGML_Q4_0) {
        buf[i] = uint8_t(rng());
        buf[i + 1] = uint8_t(0x34 | ((i / size_t(bbytes)) % 2) << 7);
      } else if (dtype == FLYX_DT_GGML_IQ3_XXS) {
        buf[i] = uint8_t(rng());
        buf[i + 1] = 0x34;
      }
    }
  };

  for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0}) {
    const int per = flyx_block_values(dtype), bbytes = flyx_block_bytes(dtype);
    const size_t gu_row = size_t(H / per) * bbytes;
    const size_t dn_row = size_t(I / per) * bbytes;
    std::vector<uint8_t> gate_raw(size_t(E) * I * gu_row);
    std::vector<uint8_t> up_raw(size_t(E) * I * gu_row);
    std::vector<uint8_t> stacked_raw(size_t(E) * (2 * I) * gu_row);
    std::vector<uint8_t> dn_raw(size_t(E) * H * dn_row);
    fill_blocks(dtype, gate_raw);
    fill_blocks(dtype, up_raw);
    fill_blocks(dtype, dn_raw);
    for (int e = 0; e < E; ++e) {
      std::memcpy(stacked_raw.data() + size_t(e) * (2 * I) * gu_row, gate_raw.data() + size_t(e) * I * gu_row,
                  size_t(I) * gu_row);
      std::memcpy(stacked_raw.data() + (size_t(e) * (2 * I) + I) * gu_row, up_raw.data() + size_t(e) * I * gu_row,
                  size_t(I) * gu_row);
    }
    flyx_tensor_view tv_gate{"gate", dtype, 3, {E, I, H}, gate_raw.data(), gate_raw.size()};
    flyx_tensor_view tv_up{"up", dtype, 3, {E, I, H}, up_raw.data(), up_raw.size()};
    flyx_tensor_view tv_stk{"gu", dtype, 3, {E, 2 * I, H}, stacked_raw.data(), stacked_raw.size()};
    flyx_tensor_view tv_dn{"dn", dtype, 3, {E, H, I}, dn_raw.data(), dn_raw.size()};
    flyx_weight w_gate{&tv_gate}, w_up{&tv_up}, w_stk{&tv_stk}, w_dn{&tv_dn};
    if (dtype == FLYX_DT_GGML_Q8_0) w_gate.activations = w_up.activations = w_stk.activations = w_dn.activations = FLYX_ACT_Q8;
    const auto lay_g = expert_layout(w_gate, true), lay_u = expert_layout(w_up, true);
    const auto lay_s = expert_layout(w_stk, true), lay_d = expert_layout(w_dn, true);
    {
      const bool exact = true;
      const float beta = 6.f, lbeta = 8.f;
      std::vector<float> ref_visit;
      {
        for (int simd : {0, 256, 512}) {
          ColdMatrix cm_gate(w_gate, 2, lay_g), cm_up(w_up, 2, lay_u), cm_stk(w_stk, 2, lay_s),
              cm_dn(w_dn, 2, lay_d);
          cm_gate.resolve(simd, true, true, exact);
          cm_up.resolve(simd, true, true, exact);
          cm_stk.resolve(simd, true, true, exact);
          cm_dn.resolve(simd, true, true, exact);

          std::vector<float> x_in = x_raw;
          std::vector<ColdQ8> q_in(size_t(n_rows) * (H / 32));
          for (int r = 0; r < n_rows; ++r) {
            cm_gate.prepare(x_in.data() + size_t(r) * H, false);
            cm_gate.quantize(x_in.data() + size_t(r) * H, q_in.data() + size_t(r) * (H / 32));
          }
          std::vector<float> act_stk(size_t(pairs) * I, -1.f), act_sep(size_t(pairs) * I, -2.f);
          cm_stk.project(rpool, groups, true, beta, lbeta, x_in.data(), q_in.data(), act_stk.data());
          cm_gate.project(rpool, groups, true, beta, lbeta, x_in.data(), q_in.data(), act_sep.data(), &cm_up);
          const std::string tag = std::string(dtype == FLYX_DT_GGML_NVFP4 ? "NVFP4" : "Q8_0") + " ggml" +
                                  " simd=" + std::to_string(simd);
          require(act_stk == act_sep, ("separate ColdMatrix::project == stacked: " + tag).c_str());

          std::vector<float> act_v_stk(size_t(pairs) * I, 0.f), out_v_stk(size_t(pairs) * H, 0.f);
          std::vector<float> act_v_sep(size_t(pairs) * I, 0.f), out_v_sep(size_t(pairs) * H, 0.f);
          std::vector<ColdQ8> q_dn_stk(size_t(pairs) * (I / 32)), q_dn_sep(size_t(pairs) * (I / 32));
          auto prep_stk = [&](int slot) {
            cm_dn.prepare(act_v_stk.data() + size_t(slot) * I, false);
            cm_dn.quantize(act_v_stk.data() + size_t(slot) * I, q_dn_stk.data() + size_t(slot) * (I / 32));
          };
          auto prep_sep = [&](int slot) {
            cm_dn.prepare(act_v_sep.data() + size_t(slot) * I, false);
            cm_dn.quantize(act_v_sep.data() + size_t(slot) * I, q_dn_sep.data() + size_t(slot) * (I / 32));
          };
          cold_visit(cpool, {&cm_stk, &cm_dn, groups, beta, lbeta, x_in.data(), q_in.data(), act_v_stk.data(),
                             q_dn_stk.data(), out_v_stk.data(), prep_stk});
          cold_visit(cpool, {&cm_gate, &cm_dn, groups, beta, lbeta, x_in.data(), q_in.data(), act_v_sep.data(),
                             q_dn_sep.data(), out_v_sep.data(), prep_sep, &cm_up});
          require(out_v_stk == out_v_sep, ("separate cold_visit == stacked cold_visit: " + tag).c_str());
          if (ref_visit.empty()) ref_visit = out_v_sep;
          require(out_v_sep == ref_visit, ("separate cold_visit ISA-invariant: " + tag).c_str());
        }
      }
    }
  }

  for (int up_dtype : {FLYX_DT_GGML_Q4_0, FLYX_DT_GGML_IQ3_XXS}) {
    const size_t g_row = size_t(H / 32) * 34;
    const size_t u_row = size_t(H / flyx_block_values(up_dtype)) * flyx_block_bytes(up_dtype);
    const size_t d_row = size_t(I / 32) * 34;
    std::vector<uint8_t> g_raw(size_t(E) * I * g_row), u_raw(size_t(E) * I * u_row), d_raw(size_t(E) * H * d_row);
    fill_blocks(FLYX_DT_GGML_Q8_0, g_raw);
    fill_blocks(up_dtype, u_raw);
    fill_blocks(FLYX_DT_GGML_Q8_0, d_raw);
    flyx_tensor_view tv_g{"g", FLYX_DT_GGML_Q8_0, 3, {E, I, H}, g_raw.data(), g_raw.size()};
    flyx_tensor_view tv_u{"u", up_dtype, 3, {E, I, H}, u_raw.data(), u_raw.size()};
    flyx_tensor_view tv_d{"d", FLYX_DT_GGML_Q8_0, 3, {E, H, I}, d_raw.data(), d_raw.size()};
    flyx_weight wg{&tv_g}, wu{&tv_u}, wd{&tv_d};
    wg.activations = wu.activations = wd.activations = FLYX_ACT_Q8;
    ColdMatrix cm_g(wg, 2, expert_layout(wg, true)), cm_u(wu, 2, expert_layout(wu, true)),
        cm_d(wd, 2, expert_layout(wd, true));
    cm_g.resolve(512, true, true, false);
    cm_u.resolve(512, true, true, false);
    cm_d.resolve(512, true, true, false);

    std::vector<float> x_g = x_raw, x_u = x_raw;
    std::vector<ColdQ8> q_g(size_t(n_rows) * (H / 32)), q_u(size_t(n_rows) * (H / 32));
    for (int r = 0; r < n_rows; ++r) {
      cm_g.prepare(x_g.data() + size_t(r) * H, false);
      if (cm_g.uses_quant()) cm_g.quantize(x_g.data() + size_t(r) * H, q_g.data() + size_t(r) * (H / 32));
      cm_u.prepare(x_u.data() + size_t(r) * H, false);
      if (cm_u.uses_quant()) cm_u.quantize(x_u.data() + size_t(r) * H, q_u.data() + size_t(r) * (H / 32));
    }
    std::vector<float> act_ref(size_t(pairs) * I, 0.f), out_ref(size_t(pairs) * H, 0.f);
    std::vector<ColdQ8> q_dn_ref(size_t(pairs) * (I / 32));
    for (int g = 0; g < groups.count; ++g) {
      const int off = groups.offsets[g], cnt = groups.offsets[g + 1] - off;
      const int cold_idx = groups.ids[groups.slots[off]] - cm_g.first;
      std::vector<float> g_out(size_t(cnt) * I), u_out(size_t(cnt) * I);
      cm_g.project_tile(cold_idx, 0, I, groups.slots + off, cnt, top_k, x_g.data(), q_g.data(), g_out.data(), I);
      cm_u.project_tile(cold_idx, 0, I, groups.slots + off, cnt, top_k, x_u.data(),
                        cm_u.uses_quant() ? q_u.data() : nullptr, u_out.data(), I);
      for (int r = 0; r < cnt; ++r) {
        const int slot = groups.slots[off + r];
        float* dst = act_ref.data() + size_t(slot) * I;
        for (int c = 0; c < I; ++c) {
          const float gv = g_out[size_t(r) * I + c], uv = u_out[size_t(r) * I + c];
          dst[c] = float((double(gv) / (1.0 + std::exp(-double(gv)))) * uv);
        }
        cm_d.prepare(dst, false);
        cm_d.quantize(dst, q_dn_ref.data() + size_t(slot) * (I / 32));
      }
      std::vector<float> d_out(size_t(cnt) * H);
      cm_d.project_tile(cold_idx, 0, H, groups.slots + off, cnt, 1, act_ref.data(), q_dn_ref.data(), d_out.data(), H);
      for (int r = 0; r < cnt; ++r)
        std::memcpy(out_ref.data() + size_t(groups.slots[off + r]) * H, d_out.data() + size_t(r) * H,
                    size_t(H) * sizeof(float));
    }

    std::vector<float> act_got(size_t(pairs) * I, 0.f), out_got(size_t(pairs) * H, 0.f);
    std::vector<ColdQ8> q_dn_got(size_t(pairs) * (I / 32));
    auto prep_dn = [&](int slot) {
      cm_d.prepare(act_got.data() + size_t(slot) * I, false);
      cm_d.quantize(act_got.data() + size_t(slot) * I, q_dn_got.data() + size_t(slot) * (I / 32));
    };
    cold_visit(cpool, {&cm_g, &cm_d, groups, 0.f, 0.f, x_g.data(), q_g.data(), act_got.data(), q_dn_got.data(),
                       out_got.data(), prep_dn, &cm_u, x_u.data(), cm_u.uses_quant() ? q_u.data() : nullptr});
    require(out_got == out_ref,
            (std::string("mixed separate cold_visit (Q8_0 + ") +
             (up_dtype == FLYX_DT_GGML_Q4_0 ? "Q4_0" : "IQ3_XXS") + ")")
                .c_str());
  }
}

void cold_planes_drop_copy() {
  constexpr int layers = 3, e = 2, k = 256;
  struct Case {
    int dtype;
    size_t file_row;
    bool scale;
  };
  for (const auto& c : {Case{FLYX_DT_GGML_NVFP4, 144, true}, Case{FLYX_DT_GGML_Q8_0, 272, false}}) {
    std::vector<uint8_t> data(e * 2 * k * c.file_row);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i % 31);
    float scales[e] = {1.f, 2.f};
    flyx_tensor_view s{"scales", FLYX_DT_F32, 1, {e}, scales, sizeof(scales)};
    std::vector<flyx_tensor_view> views;
    views.reserve(layers * 3);
    for (int l = 0; l < layers; ++l) {
      views.push_back({"gate_up", c.dtype, 3, {e, 2 * k, k}, data.data(), data.size()});
      views.push_back({"down", c.dtype, 3, {e, k, k}, data.data(), data.size() / 2});
      views.push_back({"router", FLYX_DT_BF16, 2, {e, k}, data.data(), e * k * 2});
    }
    std::vector<flyx_weight> weights;
    weights.reserve(views.size());
    for (int l = 0; l < layers; ++l) {
      flyx_weight gu{&views[3 * l], nullptr, c.scale ? &s : nullptr};
      flyx_weight dn{&views[3 * l + 1], nullptr, c.scale ? &s : nullptr};
      if (c.dtype == FLYX_DT_GGML_Q8_0) gu.activations = dn.activations = FLYX_ACT_Q8;
      weights.push_back(gu);
      weights.push_back(dn);
      weights.push_back({&views[3 * l + 2]});
    }
    std::vector<flyx_block> blocks(layers);
    for (int l = 0; l < layers; ++l) {
      auto& b = blocks[l];
      b.kind = FLYX_BLOCK_MOE;
      b.moe.hidden = b.moe.inter = k;
      b.moe.n_experts = e;
      b.moe.top_k = 2;
      b.moe.gate_up = 3 * l;
      b.moe.down = 3 * l + 1;
      b.moe.router = 3 * l + 2;
      b.moe.router_bias = -1;
      b.moe.gate = b.moe.up = b.moe.gate_b = b.moe.up_b = b.moe.down_b = b.moe.router_logit_b = -1;
    }
    flyx_model_desc d{};
    d.weights = weights.data();
    d.n_weights = int(weights.size());
    d.blocks = blocks.data();
    d.n_blocks = int(blocks.size());

    // expert_cpu_planes is a deprecated no-op: the CPU path always keeps its ColdMatrix data copy.
    auto run = [&](const char* opt_str, bool want_pinned, bool force_bounce = false) -> flyx_load_estimate {
      flyx_open_options opts{};
      opts.options = opt_str;
      opts.gpu_experts_plus_one = flyx_encode_cap(1);
      flyx_load_estimate est{};
      require(estimate_load(&d, &opts, 0, 0, &est) == 0, "estimate_load for cold_planes_drop_copy");
      BackendOptions options;
      std::string err;
      require(resolve_options(opt_str, &options, &err), err.c_str());
      options.gpu_experts = 1;
      options.keep_expert_archive = options.expert_prefill_min != 0;
      resolve_nvfp4_decode(d, &options);
      resolve_expert_path(d, &options);
      flyx_bmodel m(options);
      m.packing = true;
      auto plan = plan_offload(d, m.opt);
      require(!plan.direct, "CPU path must not be direct");
      if (force_bounce) {
        plan.fit_pinned(plan.pinned_bytes - 1);
        require(plan.cold.bounce, "tight pinned budget switches cold archive to bounce");
      }
      WeightLoader loader(&m, d);
      for (int l = 0; l < layers; ++l) {
        MoeBlock f{};
        f.hidden = f.inter = k;
        f.n_experts = e;
        f.top_k = 2;
        f.gate_up = loader.expert_mat(3 * l, plan.hot[3 * l], plan.direct, f.cold_gu, !plan.cold.bounce);
        f.down = loader.expert_mat(3 * l + 1, plan.hot[3 * l + 1], plan.direct, f.cold_down, !plan.cold.bounce);
        loader.lin(3 * l + 2);
        m.blocks.emplace_back(f);
      }
      loader.finish();
      m.packing = false;
      if (plan.cold.pairs) {
        m.offload = std::make_unique<OffloadRuntime>();
        m.offload->init_experts(&m, plan);
      }
      if (!force_bounce) {
        require(m.bytes == est.weights_bytes && m.pinned_bytes == est.offload_pinned_bytes &&
                    m.host_bytes - m.pinned_bytes == est.offload_pageable_bytes,
                "CPU path host/pinned estimates match loaded bytes");
      } else {
        require(m.pinned_bytes == plan.pinned_bytes && m.host_bytes - m.pinned_bytes == plan.pageable_bytes,
                "CPU path bounce host/pinned bytes match plan");
      }
      const auto& f0 = std::get<MoeBlock>(m.blocks.front());
      for (const auto& mat : {f0.cold_gu, f0.cold_down}) {
        require(!mat->data.empty(), "ColdMatrix always keeps its data copy (no plane reading)");
        require(mat->uses_quant() && mat->quant_dot && mat->scales.empty() == !c.scale,
                "ColdMatrix resolves the fast ggml kernels on its data copy");
        if (options.keep_expert_archive) {
          require(bool(mat->archive_pinned) == want_pinned && mat->archive.empty() == want_pinned,
                  "ColdMatrix respects pinned vs bounce archive");
          const std::vector<uint8_t> packed(mat->data.begin(), mat->data.end());
          mat->exchange(0, 1, e, nullptr);
          mat->exchange(0, 1, e, nullptr);
          require(packed == mat->data, "exchange round-trips the data copy");
        } else {
          require(!mat->archive_pinned && mat->archive.empty(),
                  "ColdMatrix drops archive when expert_prefill_min=0");
        }
      }
      return est;
    };

    const auto with_copy =
        run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=0,expert_path_cache=0", true);
    const auto with_planes =
        run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=1,expert_path_cache=0", true);
    require(with_copy.offload_pageable_bytes == with_planes.offload_pageable_bytes &&
                with_copy.offload_pinned_bytes == with_planes.offload_pinned_bytes,
            "expert_cpu_planes=0 and =1 estimate identically (deprecated no-op)");
    const uint64_t host_bytes = with_copy.offload_pinned_bytes + with_copy.offload_pageable_bytes;
    const uint64_t tight_room = uint64_t(double(host_bytes) / kCpuPathHostShare) + 1024;
    require(cpu_path_fits_host(host_bytes, tight_room) && !cpu_path_fits_host(host_bytes + 2048, tight_room),
            "expert_path=auto host guard fits the CPU path's bytes and rejects past the share");
    run("expert_path=cpu,expert_cpu_order=gpu,expert_path_cache=0", true);  // the default keeps the data copy
    run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=1,expert_path_cache=0", false, true);
    run("expert_path=cpu,expert_cpu_order=ggml,expert_cpu_planes=1,expert_path_cache=0", true);
    run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=1,expert_prefill_min=0,expert_path_cache=0", false);
  }
}

void official_moe_plan(const char* path, const std::string& check_name) {
  ModelFile file;
  std::string error;
  if (!file.open(path, &error)) throw std::runtime_error(error);
  interfaces::ModelOptions model_options;
  model_options.drafter = "mtp";
  auto model = models::qwen4exp::open(file, model_options, &error);
  if (!model) throw std::runtime_error(error);
  auto program = model->desc();
  std::vector<flyx_block> blocks(program.blocks, program.blocks + program.n_blocks);
  program.blocks = blocks.data();
  std::vector<flyx_moe_block*> experts;
  for (auto& block : blocks) {
    require(block.kind != FLYX_BLOCK_REL_ATTN && block.kind != FLYX_BLOCK_PLE,
            "official layout has no relative-attention prefetch or PLE nodes");
    if (block.kind == FLYX_BLOCK_MOE) {
      auto& moe = block.moe;
      require(moe.separate_gate_up && moe.n_experts == 512 && moe.top_k == 10, "official MoE shape");
      experts.push_back(&moe);
    }
  }
  const auto mtp = std::find_if(blocks.begin(), blocks.end(), [](const auto& b) { return b.kind == FLYX_BLOCK_MTP; });
  require(experts.size() == 3 && mtp != blocks.end() && &blocks.at(mtp->mtp.mlp).moe == experts.back(),
          "the embedded MTP contributes its own MoE weights");

  BackendOptions options{};
  options.gpu_experts = 128;
  options.expert_direct = false;
  options.pinned_host_mb = 128;
  options.expert_bank_experts = 64;
  options.expert_profile = (std::filesystem::path(path).parent_path() / "untrained").generic_string();
  options.expert_cpu_profile = 3;
  const auto uniform = plan_offload(program, options);
  require(uniform.cold.pairs && uniform.cpu_profile.empty(), "untrained official layout takes CPU cold experts");
  if (check_name == "prior") {
    std::vector<uint16_t> prior(512, 1);
    prior.back() = 100;
    experts.front()->expert_prior = prior.data();
    const auto partial = plan_offload(program, options);
    const auto& first = *experts.front();
    auto found = partial.cpu_profile.find({first.gate, first.down});
    require(found != partial.cpu_profile.end() && found->second.back() > found->second.front(),
            "one trained trunk prior survives a missing MTP prior");
    require(partial.hot == uniform.hot, "untrained layers keep their share of the resident budget");
    return;
  }
  if (check_name == "local") {
    struct ProfileDir {
      std::filesystem::path path;
      ~ProfileDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
      }
    } folder{std::filesystem::temp_directory_path() / ("flyx-official-moe-" + std::to_string(os::process_id()))};
    options.expert_profile = folder.path.generic_string();
    uint64_t fingerprint = kFingerprintSeed;
    std::vector<ProfileLayer> layers;
    for (const auto* f : experts) {
      const int weights[] = {f->router, f->router_bias, f->gate, f->down, f->up};
      for (size_t i = 0; i < std::size(weights); ++i)
        fingerprint = fingerprint_tensor(fingerprint, weights[i] >= 0 ? program.weights[weights[i]].t : nullptr, i < 2);
      layers.push_back({{f->gate, f->down}, std::vector<uint64_t>(512, f != experts.back())});
    }
    std::sort(layers.begin(), layers.end(), [](const auto& a, const auto& b) { return a.weights < b.weights; });
    require(merge_expert_profile(expert_profile_file(folder.path, fingerprint), fingerprint, &layers),
            "write a local profile with no MTP traffic");
    const auto local = plan_offload(program, options);
    require(local.cpu_profile.size() == 2 && local.hot[experts.back()->gate] == uniform.hot[experts.back()->gate],
            "a saved profile redistributes only the trained layers' share");
    return;
  }

  options.prefill_layer_major = 64;
  const auto official = plan_offload(program, options);
  require(official.cold.device_bytes() == uniform.cold.device_bytes() && official.workspace_bytes == uniform.workspace_bytes,
          "Qwen4 uses ordinary staging even with layer-major prefill requested");

  // Keep the fixture's actual expert weights and use an embedding, MoE layers and head that can run layer-major.
  flyx_model_desc simple = program;
  std::vector<flyx_block> simple_blocks{blocks.at(size_t(mtp->mtp.embed))};
  for (const auto* f : experts) {
    flyx_block expert{};
    expert.kind = FLYX_BLOCK_MOE;
    expert.moe = *f;
    expert.moe.body_only = false;
    expert.moe.norm = mtp->mtp.norm_emb;
    simple_blocks.push_back(expert);
  }
  simple_blocks.push_back(blocks.at(size_t(mtp->mtp.head)));
  simple.blocks = simple_blocks.data();
  simple.n_blocks = int(simple_blocks.size());
  simple.states = nullptr;
  simple.n_states = 0;

  if (check_name == "hold") {
    auto layered = plan_offload(simple, options);
    const auto& first = *experts.front();
    const size_t cold = size_t(first.n_experts - uniform.hot[first.gate]);
    auto bytes = [&](int projection) {
      const auto layout = expert_layout(program.weights[projection], options.packed_blocks);
      return ExpertBankLayout::from(layout, first.n_experts, cold, options.expert_bank_experts).bytes(cold);
    };
    require(layered.cold.device_bytes() - uniform.cold.device_bytes() ==
                bytes(first.gate) + bytes(first.up) + bytes(first.down) - 2 * uniform.cold.bank_bytes,
            "layer-major CPU staging budgets the separate gate, up and down images");
    layered.fit_pinned(layered.pinned_bytes - 1);
    require(layered.cold.bounce && layered.cold.device_bytes() == uniform.cold.device_bytes() &&
                layered.workspace_bytes == uniform.workspace_bytes,
            "a pageable archive needs just the bank workspace even with layer-major prefill enabled");
  } else {
    options.prefill_layer_major = 64;
    resolve_nvfp4_decode(simple, &options);
    flyx_bmodel backend(options);
    bind(&backend, simple);
    require(layer_major_takes(&backend, nullptr), "the test model can run layer-major prefill");
    const size_t index = simple_blocks.size() - 2;
    const auto& moe = std::get<MoeBlock>(backend.blocks.at(index));
    CudaStream stream;
    stream.create();
    flyx_seq sequence;
    sequence.m = &backend;
    Pass pass{};
    pass.s = &sequence;
    pass.v.L.st = stream;
    require(hybrid_hold_prefill(pass, moe), "the separate expert projections enter a layer-major hold");
    auto& hold = backend.offload->experts()->layer_hold;
    const ColdMatrix* matrices[] = {moe.cold_gu.get(), moe.cold_down.get(), moe.cold_up.get()};
    for (size_t i = 0; i < std::size(matrices); ++i) {
      hold.pipe->wait(i);
      CK(cudaStreamSynchronize(stream));
      const auto& bank = matrices[i]->bank;
      const size_t cold = size_t(moe.n_experts - matrices[i]->first);
      for (const auto [dev, host] : {std::pair<size_t, size_t>{0, 0},
                                    {bank.scale_offset(cold), bank.scale_offset(bank.count)}}) {
        std::array<uint8_t, 16> bytes{};
        CK(cudaMemcpy(bytes.data(), hold.dev[i] + dev, bytes.size(), cudaMemcpyDeviceToHost));
        require(std::equal(bytes.begin(), bytes.end(), matrices[i]->archive_data() + host),
                "held staging contains the projection's packed codes and scales");
      }
    }
    hybrid_release_prefill(pass, moe);

    options.expert_direct = true;
    options.expert_gather = false;
    const auto mapped_plan = plan_offload(simple, options);
    if (!mapped_plan.direct) {
      std::printf("Skipped the mapped hold subcase. The fixture could not use host-backed virtual memory.\n");
      return;
    }
    require(plan_offload(program, options).prefill_slots[2] == 0, "Qwen4 never reserves a mapped hold slot");
    flyx_bmodel mapped(options);
    bind(&mapped, simple);
    const auto& mapped_moe = std::get<MoeBlock>(mapped.blocks.at(index));
    require(mapped_moe.mapped != nullptr, "plan and binding both map the MTP experts");
    const auto& pair = *mapped_moe.mapped;
    const auto& gate = pair.gate.planes[0];
    const auto& up = pair.up.planes[0];
    const auto& down = pair.down.planes[0];
    require(gate.slot && up.slot && down.slot && gate.slot != up.slot && gate.slot != down.slot && up.slot != down.slot,
            "the mapped hold gives each expert projection its own backing");
    pair.owner->hold_prefill(mapped_moe, stream);
    CK(cudaDeviceSynchronize());
    for (const auto* plane : {&gate, &up, &down}) {
      const auto page = std::find(plane->hot->begin(), plane->hot->end(), 0);
      require(page != plane->hot->end(), "the projection has a host page to stage");
      const size_t offset = size_t(page - plane->hot->begin()) * vmm_granularity();
      std::array<uint8_t, 16> from{}, to{};
      CK(cudaMemcpy(from.data(), plane->source + offset, from.size(), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(to.data(), plane->dest + offset, to.size(), cudaMemcpyDeviceToHost));
      require(from == to, "the mapped hold staged the cold expert page");
    }
    pair.owner->release_prefill();
  }
}

void cpu_profile_estimate_parity(bool plans_only = false) {
  // Under a non-uniform per-layer decode profile, expert_cpu_profile >= 2 redistributes hot experts across layers so
  // cold layers hold more cold experts than the uniform split.  estimate_load() must keep expert_cpu_profile active so
  // its cold bank_bytes, layer_bytes, bounce pinned-host bytes, and total weights_bytes match bind(), while repeated
  // calls give the same profile and merge_expert_profile() invalidates the cache immediately.
  constexpr int H = 256, I = 128, E = 8, V = 32;
  const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
  const std::vector<float> norm_w(H, 1.f);
  std::vector<uint16_t> router0_w(size_t(E) * H, 1), router1_w(size_t(E) * H, 2);
  const std::vector<uint8_t> gu_stacked0(size_t(E) * (2 * I) * (H / 64) * 36, 3);
  const std::vector<uint8_t> gu_stacked1(size_t(E) * (2 * I) * (H / 64) * 36, 4);
  const std::vector<uint8_t> gate0(size_t(E) * I * (H / 64) * 36, 5);
  const std::vector<uint8_t> up0(size_t(E) * I * (H / 64) * 36, 6);
  const std::vector<uint8_t> gate1(size_t(E) * I * (H / 64) * 36, 7);
  const std::vector<uint8_t> up1(size_t(E) * I * (H / 64) * 36, 8);
  const std::vector<uint8_t> dn0(size_t(E) * H * (I / 64) * 36, 9);
  const std::vector<uint8_t> dn1(size_t(E) * H * (I / 64) * 36, 10);
  const std::vector<uint16_t> head_w(size_t(V) * H, 0);

  struct DirGuard {
    std::filesystem::path dir;
    ~DirGuard() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } guard{std::filesystem::temp_directory_path() /
          (plans_only ? "flyx-loader-test-cpu-profile-plans" : "flyx-loader-test-cpu-profile-parity")};
  {
    std::error_code ec;
    std::filesystem::remove_all(guard.dir, ec);
  }

  auto make_moe = [&](int router, int gate_up, int gate, int up, int down, bool separate) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    auto& mb = b.moe;
    mb.hidden = H;
    mb.inter = I;
    mb.n_experts = E;
    mb.top_k = 2;
    mb.gating = 1;
    mb.norm_weights = 1;
    mb.route_scale = 1.f;
    mb.norm_eps = 1e-20f;
    mb.norm = {1, 0, 0.0, 1e-6};
    mb.router = router;
    mb.router_bias = -1;
    mb.gate_up = gate_up;
    mb.separate_gate_up = separate ? 1 : 0;
    mb.gate = gate;
    mb.up = up;
    mb.down = down;
    mb.post_conv = mb.res_query = mb.sconv = -1;
    mb.loop_ctrl_down = mb.loop_ctrl_gain = mb.loop_ctrl_forget = -1;
    mb.gate_b = mb.up_b = mb.down_b = mb.router_logit_b = -1;
    return b;
  };

  auto check_case = [&](const char* label, const flyx_model_desc& d, bool separate, int g0, int d0, int g1, int d1) {
    uint64_t print = kFingerprintSeed;
    for (int bi : {1, 2}) {
      const auto& f = d.blocks[bi].moe;
      const int g = f.separate_gate_up ? f.gate : f.gate_up;
      const flyx_tensor_view* views[4] = {d.weights[f.router].t, nullptr, d.weights[g].t, d.weights[f.down].t};
      for (int v = 0; v < 4; ++v) print = fingerprint_tensor(print, views[v], v < 2);
      print = fingerprint_tensor(print, f.separate_gate_up ? d.weights[f.up].t : nullptr, false);
    }
    const auto file = expert_profile_file(guard.dir, print);
    std::vector<ProfileLayer> initial = {
        {{g0, d0}, std::vector<uint64_t>(E, 1000)},
        {{g1, d1}, std::vector<uint64_t>(E, 1)},
    };
    require(merge_expert_profile(file, print, &initial), "write non-uniform CPU expert profile");

    const std::string base = "head_cert=0,blocks=packed,embed=gpu,expert_direct=0,expert_bank_experts=8,"
                             "prefill_layer_major=1,expert_profile=" +
                             guard.dir.generic_string();
    const std::string opt_uniform_str = base + ",expert_cpu_profile=0";
    const std::string opt_profile_str = base + ",expert_cpu_profile=3";
    std::string err;
    BackendOptions bo_uniform{}, bo_profile{};
    require(parse_options(opt_uniform_str.c_str(), &bo_uniform, &err), err.c_str());
    require(parse_options(opt_profile_str.c_str(), &bo_profile, &err), err.c_str());
    bo_uniform.gpu_experts = bo_profile.gpu_experts = 4;
    if (plans_only) bo_uniform.pinned_host_mb = bo_profile.pinned_host_mb = 64;
    bo_uniform.keep_expert_archive = bo_profile.keep_expert_archive = true;
    resolve_nvfp4_decode(d, &bo_uniform);
    resolve_nvfp4_decode(d, &bo_profile);

    const LoadLayout plan_uniform = plan_offload(d, bo_uniform);
    const LoadLayout plan_profile = plan_offload(d, bo_profile);
    require(plan_uniform.hot[g0] == 4 && plan_uniform.hot[g1] == 4,
            (std::string(label) + ": uniform split keeps 4/4").c_str());
    require(plan_profile.hot[g0] == E && plan_profile.hot[g1] == 0,
            (std::string(label) + ": non-uniform profile shifts hot experts to layer 0 (8/0)").c_str());
    require(plan_profile.cold.bank_bytes > plan_uniform.cold.bank_bytes,
            (std::string(label) + ": non-uniform profile grows cold bank_bytes").c_str());
    if (!separate) {
      require(plan_profile.cold.layer_bytes[0] > plan_uniform.cold.layer_bytes[0] &&
                  plan_profile.cold.layer_bytes[1] > plan_uniform.cold.layer_bytes[1],
              (std::string(label) + ": non-uniform profile grows cold layer_bytes").c_str());
      const size_t bounce_profile = size_add(plan_profile.cold.slot_bytes(0), plan_profile.cold.slot_bytes(1));
      const size_t bounce_uniform = size_add(plan_uniform.cold.slot_bytes(0), plan_uniform.cold.slot_bytes(1));
      require(bounce_profile > bounce_uniform,
              (std::string(label) + ": non-uniform profile grows bounce pinned-host bytes").c_str());
    }

    flyx_open_options oo_uniform{}, oo_profile{};
    oo_uniform.options = opt_uniform_str.c_str();
    oo_profile.options = opt_profile_str.c_str();
    oo_uniform.gpu_experts_plus_one = oo_profile.gpu_experts_plus_one = flyx_encode_cap(4);
    flyx_load_estimate est_uniform{}, est_profile{}, est_cached{};
    if (!plans_only) {
      require(estimate_load(&d, &oo_uniform, 0, 0, &est_uniform) == 0, "estimate_load uniform");
      require(estimate_load(&d, &oo_profile, 0, 0, &est_profile) == 0, "estimate_load non-uniform profile");
      require(estimate_load(&d, &oo_profile, 0, 0, &est_cached) == 0, "estimate_load cached non-uniform profile");
      require(est_profile.weights_bytes > est_uniform.weights_bytes,
              (std::string(label) + ": estimate_load reflects larger cold device bytes under non-uniform profile").c_str());
      require(est_cached.weights_bytes == est_profile.weights_bytes &&
                  est_cached.offload_pinned_bytes == est_profile.offload_pinned_bytes &&
                  est_cached.offload_pageable_bytes == est_profile.offload_pageable_bytes,
              (std::string(label) + ": repeated estimate_load hits cache with identical bytes").c_str());

      flyx_bmodel m(bo_profile);
      bind(&m, d);
      require(m.bytes == est_profile.weights_bytes && m.pinned_bytes == est_profile.offload_pinned_bytes &&
                  m.host_bytes - m.pinned_bytes == est_profile.offload_pageable_bytes,
              (std::string(label) + ": estimate_load matches bind() under non-uniform profile (dev=" +
               std::to_string(m.bytes) + "/" + std::to_string(est_profile.weights_bytes) +
               " pin=" + std::to_string(m.pinned_bytes) + "/" + std::to_string(est_profile.offload_pinned_bytes) +
               " page=" + std::to_string(m.host_bytes - m.pinned_bytes) + "/" +
               std::to_string(est_profile.offload_pageable_bytes) + ")")
                  .c_str());
    }

    // Simulate a second mapping at the same address. Change one interior byte outside the old memo's samples.
    auto* router = reinterpret_cast<unsigned char*>(router0_w.data());
    auto& interior_byte = router[d.weights[d.blocks[1].moe.router].t->nbytes / 4];
    interior_byte ^= 1;
    const LoadLayout plan_replaced = plan_offload(d, bo_profile);
    require(plan_replaced.hot == plan_uniform.hot && plan_replaced.cpu_profile.empty(),
            "a second load with an interior router edit must ignore the previous model's profile");
    if (!plans_only) {
      flyx_load_estimate est_replaced{};
      require(estimate_load(&d, &oo_profile, 0, 0, &est_replaced) == 0, "estimate_load after router replacement");
      flyx_bmodel m(bo_profile);
      bind(&m, d);
      require(est_replaced.weights_bytes == est_uniform.weights_bytes && m.bytes == est_uniform.weights_bytes,
              "the second load and its estimate match the uniform split");
    }
    interior_byte ^= 1;

    // A description whose instance says its bytes stay as they are (flyx_model_desc::instance, ABI 79) is read once:
    // the same edit under the same instance keeps the profile its first plan read (a load's estimates plan its offload
    // again and again), and another instance, another load, reads the bytes again.
    flyx_model_desc held = d;
    held.instance = separate ? 0x5e9a7a7e : 0x57ac4ed;
    require(plan_offload(held, bo_profile).hot == plan_profile.hot,
            (std::string(label) + ": a held model's first plan reads its profile").c_str());
    interior_byte ^= 1;
    const LoadLayout plan_held = plan_offload(held, bo_profile);
    require(plan_held.hot == plan_profile.hot && !plan_held.cpu_profile.empty(),
            (std::string(label) + ": the same instance's plans read its bytes once").c_str());
    ++held.instance;
    const LoadLayout plan_next = plan_offload(held, bo_profile);
    require(plan_next.hot == plan_uniform.hot && plan_next.cpu_profile.empty(),
            (std::string(label) + ": another instance at the same address reads the bytes again").c_str());
    interior_byte ^= 1;

    // Merging higher counts into layer 1 must invalidate the cached profile immediately (even within one mtime tick).
    std::vector<ProfileLayer> flip = {
        {{g0, d0}, std::vector<uint64_t>(E, 0)},
        {{g1, d1}, std::vector<uint64_t>(E, 5000)},
    };
    require(merge_expert_profile(file, print, &flip), "merge flipped CPU expert profile");
    const LoadLayout plan_flipped = plan_offload(d, bo_profile);
    require(plan_flipped.hot[g0] == 0 && plan_flipped.hot[g1] == E,
            (std::string(label) + ": merge_expert_profile invalidates cached profile immediately").c_str());
  };

  // Stacked 2-layer MoE.
  {
    flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
    flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
    flyx_tensor_view tv_r0{"r0", FLYX_DT_BF16, 2, {E, H}, router0_w.data(), router0_w.size() * 2};
    flyx_tensor_view tv_gu0{"gu0", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, gu_stacked0.data(), gu_stacked0.size()};
    flyx_tensor_view tv_dn0{"dn0", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn0.data(), dn0.size()};
    flyx_tensor_view tv_r1{"r1", FLYX_DT_BF16, 2, {E, H}, router1_w.data(), router1_w.size() * 2};
    flyx_tensor_view tv_gu1{"gu1", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, gu_stacked1.data(), gu_stacked1.size()};
    flyx_tensor_view tv_dn1{"dn1", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn1.data(), dn1.size()};
    flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
    flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_r0},  {&tv_gu0}, {&tv_dn0},
                             {&tv_r1},    {&tv_gu1},  {&tv_dn1}, {&tv_head}};
    flyx_block blocks[4]{};
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
    blocks[1] = make_moe(2, 3, -1, -1, 4, false);
    blocks[2] = make_moe(5, 6, -1, -1, 7, false);
    blocks[3].kind = FLYX_BLOCK_HEAD;
    blocks[3].head = {H, V, {1, 0, 0.0, 1e-6}, 8, V, 0.f, 0};
    flyx_model_desc d{};
    d.hidden = H;
    d.vocab = V;
    d.weights = weights;
    d.n_weights = 9;
    d.blocks = blocks;
    d.n_blocks = 4;
    check_case("stacked", d, false, 3, 4, 6, 7);
  }

  // Separate gate/up 2-layer MoE (Qwen4Exp).
  {
    flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
    flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
    flyx_tensor_view tv_r0{"r0", FLYX_DT_BF16, 2, {E, H}, router0_w.data(), router0_w.size() * 2};
    flyx_tensor_view tv_g0{"g0", FLYX_DT_GGML_NVFP4, 3, {E, I, H}, gate0.data(), gate0.size()};
    flyx_tensor_view tv_u0{"u0", FLYX_DT_GGML_NVFP4, 3, {E, I, H}, up0.data(), up0.size()};
    flyx_tensor_view tv_dn0{"dn0", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn0.data(), dn0.size()};
    flyx_tensor_view tv_r1{"r1", FLYX_DT_BF16, 2, {E, H}, router1_w.data(), router1_w.size() * 2};
    flyx_tensor_view tv_g1{"g1", FLYX_DT_GGML_NVFP4, 3, {E, I, H}, gate1.data(), gate1.size()};
    flyx_tensor_view tv_u1{"u1", FLYX_DT_GGML_NVFP4, 3, {E, I, H}, up1.data(), up1.size()};
    flyx_tensor_view tv_dn1{"dn1", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn1.data(), dn1.size()};
    flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
    flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_r0}, {&tv_g0}, {&tv_u0}, {&tv_dn0},
                             {&tv_r1},    {&tv_g1},   {&tv_u1}, {&tv_dn1}, {&tv_head}};
    flyx_block blocks[4]{};
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
    blocks[1] = make_moe(2, -1, 3, 4, 5, true);
    blocks[2] = make_moe(6, -1, 7, 8, 9, true);
    blocks[3].kind = FLYX_BLOCK_HEAD;
    blocks[3].head = {H, V, {1, 0, 0.0, 1e-6}, 10, V, 0.f, 0};
    flyx_model_desc d{};
    d.hidden = H;
    d.vocab = V;
    d.weights = weights;
    d.n_weights = 11;
    d.blocks = blocks;
    d.n_blocks = 4;
    check_case("separate_gate_up", d, true, 3, 5, 7, 9);
  }
}

// resolve_tuning leaves in the options how the GPU came by its table (kernels.tuning_arch), on this device: the
// compute capability whose table it runs as an architecture's, and 0 for its own table, for a table the options
// name and for none.  A launch tells a table's own rules from an architecture's by it.
void tuning_resolved() {
  std::string why;
  BackendOptions o = resolved(nullptr, {});
  o.kernels.tuning_arch = 77;
  require(resolve_tuning(&o, &why) && o.kernels.tuning_arch != 77 && o.kernels.tuning_arch >= 0 &&
              (o.kernels.tuning >= 0 || o.kernels.tuning_arch == 0),
          "resolve_tuning: the options say whether the GPU runs its table as its architecture's");
  BackendOptions none = resolved("tuning=defaults", {});
  none.kernels.tuning_arch = 77;
  require(resolve_tuning(&none, &why) && none.kernels.tuning == -1 && none.kernels.tuning_arch == 0,
          "tuning=defaults: no table, and none run as an architecture's");
  if (o.kernels.tuning >= 0) {
    // the same table named by the options: the options' own, whatever GPU runs it
    BackendOptions named = resolved(("tuning=" + std::string(gemm_tuning_name(o.kernels.tuning))).c_str(), {});
    named.kernels.tuning_arch = 77;
    require(resolve_tuning(&named, &why) && named.kernels.tuning == o.kernels.tuning &&
                named.kernels.tuning_arch == 0,
            "a table the options name is not run as an architecture's");
    require(own_table(named.kernels) == o.kernels.tuning, "own_table: a table the options name");
  }
  // own_table: what a launch asks a table's own rules by.
  KernelOptions k;
  require(own_table(k) == -1 && own_table(none.kernels) == -1 &&
              own_table(o.kernels) == (o.kernels.tuning_arch ? -1 : o.kernels.tuning),
          "own_table: none without a table, this device's table only where the table names it");
  k.tuning = 3, k.tuning_arch = 0;
  require(own_table(k) == 3, "own_table: the GPU's own table");
  k.tuning_arch = 120;
  require(own_table(k) == -1, "own_table: none where the GPU runs the table as its architecture's");
}

// The options as open_model settles them on a GPU of this CUDA device name and compute capability (resolve_tuning,
// then take_table_counts), with every table's kernels compiled: the table it runs, how it came by it, the table's
// counts.
BackendOptions settled_on(const char* device, int cc, const char* text = nullptr) {
  BackendOptions o = resolved(text, {});
  o.kernels.tuning =
      gemm_tuning_auto(device, cc, cc, &o.kernels.tuning_arch, [](int, int) { return true; });
  take_table_counts(&o);
  return o;
}

// The far key tiles of relative-position attention are the counts of a GPU's own table (gemm_tuning_attn_far,
// take_table_counts): the tiles from which a round's row takes them on binary16 tensor cores (option attn_round_far:
// other bits for such a row than the float32 kernel's, so off on every GPU whose own table names none) and the rows
// times far keys from which a prompt pass takes them on a kernel of their own (option attn_far_pairs: the same bits).
// The two GPUs they were measured on take their tables'; no other table names attn_round_far; the Workstation
// Edition, whose table inherits the Server Edition's, a GPU that runs a table as its architecture's and a GPU
// without a table take neither count; an option given stands on any GPU, a 0 against a table's count too; and the
// options' line says what a load runs.
void tuning_attn_far() {
  const KernelOptions own;  // the options' defaults
  require(own.attn_round_far == 0 && own.attn_far_pairs == 0,
          "the options' own: no far tile on tensor cores in a round, no far kernel in a prompt pass");
  const BackendOptions pro = settled_on("NVIDIA RTX PRO 6000 Blackwell Server Edition", 120);
  const BackendOptions rtx5090 = settled_on("NVIDIA GeForce RTX 5090", 120);
  require(pro.kernels.tuning == gemm_tuning_named("rtxpro6000") && pro.kernels.tuning_arch == 0 &&
              pro.kernels.attn_round_far == 128 && pro.kernels.attn_far_pairs == 1 << 20,
          "the RTX PRO 6000 Blackwell Server Edition takes its table's far tiles: a round's row from 128, a prompt "
          "pass from 2^20 rows times far keys");
  require(rtx5090.kernels.tuning == gemm_tuning_named("rtx5090") && rtx5090.kernels.tuning_arch == 0 &&
              rtx5090.kernels.attn_round_far == 128 && rtx5090.kernels.attn_far_pairs == 1 << 20,
          "the RTX 5090 takes its table's far tiles: a round's row from 128, a prompt pass from its own 2^20 rows "
          "times far keys");
  // No other table names attn_round_far, the count that changes bits (a new one comes with its GPU's timing and with
  // the accuracy held for that GPU's caches); attn_far_pairs, which changes none, is any table's to name from its
  // GPU's measurement; and a table run by a GPU it does not name gives neither.
  const std::string names = gemm_tuning_names();
  for (size_t at = 0; at < names.size();) {
    const size_t end = std::min(names.find(", ", at), names.size());
    const std::string name = names.substr(at, end - at);
    at = end + 2;
    const int tuning = gemm_tuning_named(name.c_str());
    int round_far = -1, far_pairs = -1;
    gemm_tuning_attn_far(tuning, &round_far, &far_pairs);
    const bool measured = name == "rtxpro6000" || name == "rtx5090";
    require(measured ? round_far > 0 && far_pairs > 0 : round_far == 0,
            ("table " + name + ": far tiles on tensor cores on the GPUs they were measured on alone").c_str());
    gemm_tuning_attn_far(own_table_of(tuning, 120), &round_far, &far_pairs);
    require(round_far == 0 && far_pairs == 0, ("table " + name + " as an architecture's: no far tiles").c_str());
  }
  int round_far = -1, far_pairs = -1;
  gemm_tuning_attn_far(-1, &round_far, &far_pairs);
  require(round_far == 0 && far_pairs == 0, "no table: no far tiles");
  struct Device {
    const char* name;
    int cc;
    const char* table;  // null: none
    int arch;           // the compute capability it runs the table by; 0: by its name
  };
  for (const Device& d : {Device{"NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 120, "rtxpro6000ws", 0},
                          Device{"An sm_120 GPU no table names", 120, "rtx5090", 120},
                          Device{"NVIDIA GeForce RTX 5070 Ti", 120, "rtx5070ti", 0},
                          Device{"NVIDIA B200", 100, nullptr, 0},
                          Device{"NVIDIA H100 80GB HBM3", 90, "h100sxm", 0},
                          Device{"NVIDIA L4", 89, "l4", 0},
                          Device{"An sm_89 GPU no table names", 89, "rtx4080super", 89},
                          Device{"NVIDIA GeForce RTX 3090", 86, "rtx3090", 0},
                          Device{"NVIDIA A100-PCIE-40GB", 80, "a100pcie40gb", 0},
                          Device{"NVIDIA A100-SXM4-80GB", 80, "a100pcie40gb", 80}}) {
    const BackendOptions o = settled_on(d.name, d.cc);
    require(o.kernels.tuning == (d.table ? gemm_tuning_named(d.table) : -1) && o.kernels.tuning_arch == d.arch,
            (std::string(d.name) + ": the table it runs").c_str());
    // a prompt pass's far kernel: by the count of the GPU's own table, where the table names the GPU
    int own_round = -1, own_pairs = -1;
    gemm_tuning_attn_far(o.kernels.tuning, &own_round, &own_pairs);
    const int pairs = d.arch ? 0 : own_pairs;
    require(o.kernels.attn_round_far == 0 && o.kernels.attn_far_pairs == pairs &&
                (pairs || describe(o) == "defaults"),
            (std::string(d.name) + ": no far tile on tensor cores, a prompt pass's far kernel by its own table alone")
                .c_str());
    const BackendOptions given = settled_on(d.name, d.cc, "attn_round_far=96,attn_far_pairs=4096");
    require(given.kernels.attn_round_far == 96 && given.kernels.attn_far_pairs == 4096,
            (std::string(d.name) + ": the options' far tiles").c_str());
  }
  // The options given: over a table's counts, a 0 too, and said in the options' line; the tables' counts are said
  // there as well (what the load runs).
  const BackendOptions off = settled_on("NVIDIA GeForce RTX 5090", 120, "attn_round_far=0,attn_far_pairs=0");
  require(off.attn_round_far_given && off.attn_far_pairs_given && off.kernels.attn_round_far == 0 &&
              off.kernels.attn_far_pairs == 0 &&
              describe(off).find("attn_round_far=0") != std::string::npos &&
              describe(off).find("attn_far_pairs=0") != std::string::npos,
          "attn_round_far=0 and attn_far_pairs=0 stand against the table's counts, and are said");
  const BackendOptions more = settled_on("NVIDIA RTX PRO 6000 Blackwell Server Edition", 120, "attn_round_far=1");
  require(more.kernels.attn_round_far == 1 && more.kernels.attn_far_pairs == 1 << 20,
          "attn_round_far given, attn_far_pairs the table's");
  require(!resolved(nullptr, {}).attn_round_far_given && !resolved(nullptr, {}).attn_far_pairs_given &&
              describe(pro).find("attn_round_far=128") != std::string::npos &&
              describe(pro).find("attn_far_pairs=1048576") != std::string::npos,
          "a table's far tiles in the options' line");
  // What takes a prompt pass to the far kernel: the launch's count against the pass's rows times the keys its last
  // row has beyond the bias extent; never without a count, on a sliding-window layer or before the extent.
  KernelOptions k;
  Launch L;
  L.opt = &k;
  require(!rel_far_pass(L, 1 << 20, 4096, 1024, 0), "no count: no pass takes the far kernel");
  k.attn_far_pairs = 1 << 20;
  require(rel_far_pass(L, 1024, 1024, 1024, 0) && !rel_far_pass(L, 1023, 1024, 1024, 0) &&
              rel_far_pass(L, 0, 4096, 1024, 0) && !rel_far_pass(L, 2048, 64, 1024, 0) &&
              !rel_far_pass(L, 1 << 20, 4096, 1024, 1024) && !rel_far_pass(L, 0, 1024, 1024, 0),
          "a pass takes the far kernel from the count's rows times far keys on, on a layer without a sliding window");
  k.attn_far_pairs = 1;
  require(rel_far_pass(L, 1024, 17, 1024, 0) && !rel_far_pass(L, 1000, 24, 1024, 0),
          "a count of 1: every pass whose last row has a key beyond the bias extent");
}

// A GPU no table names runs the table that serves its architecture (an sm_120 one the RTX 5090's) for its GEMM
// rules, and takes none of the rules that are the measurements of the GPUs a table names: no far tile on tensor
// cores and no far kernel in a prompt pass (attn_round_far, attn_far_pairs), no whole-expert task of the staged
// expert GEMMs (moe_expert_tasks, moe_expert_spread: a table that serves an architecture's GPUs names none, the
// generator refuses it), the options' own counts of guessed
// experts (guess_experts, prefetch_experts), no block that asks L2 ahead (ahead_blocks), the kernel's rule for the
// loop gate's outputs (loop_gate_two, loop_gate_four), no [[rel_flash_block]] entry (the prompt-pass kernel's block
// is a KV head's group with 64 rows of each head, as on a GPU without a table), the options' own launches of a wide
// round (blocks_round_wide, rel_round_wide_waves, rel_round_wide_least) and FLYX_MAX_ROWS rows a round of several
// sequences (batch_rows).  The RTX 5090 itself, by its name, takes each of them from the same table.
void tuning_unlisted_device() {
  const int table = gemm_tuning_named("rtx5090");
  const KernelOptions own;  // the options' defaults
  const BackendOptions named = settled_on("NVIDIA GeForce RTX 5090", 120);
  const BackendOptions unlisted = settled_on("An sm_120 GPU no table names", 120);
  require(table >= 0 && named.kernels.tuning == table && named.kernels.tuning_arch == 0 &&
              unlisted.kernels.tuning == table && unlisted.kernels.tuning_arch == 120,
          "an sm_120 GPU no table names runs the RTX 5090's table, as its architecture's");
  require(own_table(named.kernels) == table && own_table(unlisted.kernels) == -1 && own_table(own) == -1,
          "own_table: the table of the GPU it names, none on a GPU that runs it as its architecture's");
  // the far key tiles
  require(named.kernels.attn_round_far > 0 && named.kernels.attn_far_pairs > 0 &&
              unlisted.kernels.attn_round_far == 0 && unlisted.kernels.attn_far_pairs == 0,
          "an unlisted GPU: no far tile on tensor cores, no far kernel in a prompt pass");
  // the guessed experts
  require(named.kernels.prefetch_k == 6 && unlisted.kernels.guess_k == own.guess_k &&
              unlisted.kernels.prefetch_k == own.prefetch_k,
          "an unlisted GPU: the options' own counts of guessed experts");
  // the blocks that ask L2 ahead
  require(named.kernels.ahead_blocks == 8 && unlisted.kernels.ahead_blocks == own.ahead_blocks,
          "an unlisted GPU: no block asks L2 ahead");
  // the loop gate's outputs
  require(unlisted.kernels.loop_gate_two == 0 && unlisted.kernels.loop_gate_four == 0,
          "an unlisted GPU: no count for the loop gate's outputs");
  require(named.kernels.loop_gate_two == 6 && named.kernels.loop_gate_four == 16,
          "the RTX 5090: its table's counts for the loop gate's outputs");
  // the prompt-pass kernel's block at Inkling-2-Mini's head shape (24 query heads over 8 KV heads of 128), asked as
  // launch_rel_flash asks it, of the table the GPU runs and of the launch's own: the table has the entry (0: a head
  // a block), an unlisted GPU does not take it (2: a pass of 4,096 rows on a sliding-window layer and on a
  // full-context one)
  auto block = [](const KernelOptions& k, bool fp8, int window) {
    return rel_flash_block(k.tuning, own_table(k), 24, 8, 128, fp8, 16, 1024, window, 4096);
  };
  for (bool fp8 : {false, true})
    for (int window : {1024, 0}) {
      require(block(named.kernels, fp8, window) == 0,
              "the RTX 5090: its table's [[rel_flash_block]] entry, a head a block");
      require(rel_flash_block(table, table, 24, 8, 128, fp8, 16, 1024, window, 4096) == 0 &&
                  block(unlisted.kernels, fp8, window) == 2,
              "an unlisted GPU: no [[rel_flash_block]] entry of the table it runs (the group's block of 64 rows)");
    }
  // the whole-expert tasks of the staged expert GEMMs, which moe_expert_tasks reads by the table a launch's GPU runs:
  // the RTX PRO 6000 Blackwell Server Edition's table names NVFP4's from two rows, the table an unlisted GPU runs none
  {
    ExpertMat nvfp4{};
    nvfp4.blk.data = reinterpret_cast<const uint8_t*>(&nvfp4);  // a packed 8-bit matrix of the type: never read
    nvfp4.blk.dtype = FLYX_DT_GGML_NVFP4;
    nvfp4.blk.q8 = true;
    const BackendOptions pro = settled_on("NVIDIA RTX PRO 6000 Blackwell Server Edition", 120);
    Launch by_pro, by_unlisted;
    by_pro.opt = &pro.kernels;
    by_unlisted.opt = &unlisted.kernels;
    bool any = false;
    for (int rows = 1; rows <= FLYX_MAX_WIDE_ROWS; ++rows)
      any = any || moe_expert_tasks(by_unlisted, nvfp4, rows, 2304);
    require(moe_expert_tasks(by_pro, nvfp4, 2, 2304) && !any,
            "an unlisted GPU: no whole-expert task (the dp4a tile's tasks at every row count)");
  }
  // (Every own-table key and rule list of the tables is held here, `named` against `unlisted`.)
  // a wide round's launches: the rows a launch of its packed GEMMs takes, the blocks its relative attention gives a
  // row and KV head
  require(named.kernels.round_wide == 32 && named.kernels.rel_wide_waves == 3 && named.kernels.rel_wide_least == 5 &&
              round_wide_rows(Launch{nullptr, nullptr, &unlisted.kernels}) ==
                  round_wide_rows(Launch{nullptr, nullptr, &own}) &&
              unlisted.kernels.rel_wide_waves == own.rel_wide_waves &&
              unlisted.kernels.rel_wide_least == own.rel_wide_least,
          "an unlisted GPU: the options' own launches of a wide round");
  // the rows a round of several sequences takes in all: the RTX 5090's table names none, the RTX PRO 6000's 32
  require(settled_on("NVIDIA RTX PRO 6000 Blackwell Server Edition", 120).batch_rows == 32 &&
              named.batch_rows == FLYX_MAX_ROWS && unlisted.batch_rows == FLYX_MAX_ROWS,
          "an unlisted GPU: FLYX_MAX_ROWS rows a round of several sequences");
  // the same on the other architectures' tables that serve unlisted GPUs: none names an entry, and none is taken
  for (const auto& [device, cc] : {std::pair{"An sm_89 GPU no table names", 89}, std::pair{"An sm_86 GPU", 86},
                                   std::pair{"An sm_80 GPU", 80}}) {
    const BackendOptions o = settled_on(device, cc);
    require(o.kernels.tuning >= 0 && o.kernels.tuning_arch == cc && own_table(o.kernels) == -1 &&
                o.kernels.attn_round_far == 0 && o.kernels.attn_far_pairs == 0 &&
                o.kernels.guess_k == own.guess_k && o.kernels.prefetch_k == own.prefetch_k &&
                o.kernels.ahead_blocks == own.ahead_blocks,
            (std::string(device) + ": its architecture's table, none of that table's own counts").c_str());
  }
}
}  // namespace

cudaError_t ddr_mapped_read(const void* mapped, size_t bytes, unsigned* check, int sms, cudaStream_t st);
cudaError_t ddr_handoff_visit(uint32_t* mapped_ticket, const uint32_t* mapped_published, const uint32_t* mapped_abort,
                              uint32_t* mapped_timed_out, uint32_t generation, uint64_t deadline_ns, cudaStream_t st);

namespace {
void ddr_handoff_bounded_cancel() {
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess ||
      !prop.canMapHostMemory || prop.multiProcessorCount <= 0) {
    cudaGetLastError();
    return;
  }
  void *host_words = nullptr, *dev_words = nullptr;
  cudaStream_t st = nullptr;
  require(cudaHostAlloc(&host_words, 256, cudaHostAllocMapped) == cudaSuccess, "alloc mapped mailbox");
  require(cudaHostGetDevicePointer(&dev_words, host_words, 0) == cudaSuccess, "device ptr for mailbox");
  require(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "create stream for mailbox");
  auto* hw = static_cast<uint32_t*>(host_words);
  auto* dw = static_cast<uint32_t*>(dev_words);

  // 1) Deadline exit: no host reply and abort=0 -> GPU exits after 5 ms and marks timed_out=1.
  hw[0] = hw[16] = hw[32] = hw[48] = 0;
  require(ddr_handoff_visit(dw, dw + 16, dw + 32, dw + 48, 1u, 5'000'000ull, st) == cudaSuccess,
          "ddr_handoff_visit deadline launch succeeds");
  require(cudaStreamSynchronize(st) == cudaSuccess, "ddr_handoff_visit deadline synchronizes cleanly");
  require(std::atomic_ref<uint32_t>(hw[0]).load(std::memory_order_acquire) == 1u &&
              std::atomic_ref<uint32_t>(hw[48]).load(std::memory_order_acquire) == 1u,
          "ddr_handoff_visit records ticket and sets timed_out on deadline");

  // 2) Host abort exit: host sets abort=1 -> GPU exits without timing out.
  hw[0] = hw[16] = hw[32] = hw[48] = 0;
  require(ddr_handoff_visit(dw, dw + 16, dw + 32, dw + 48, 1u, 5'000'000'000ull, st) == cudaSuccess,
          "ddr_handoff_visit abort launch succeeds");
  (void)cudaStreamQuery(st);
  std::atomic_ref<uint32_t>(hw[32]).store(1u, std::memory_order_release);
  require(cudaStreamSynchronize(st) == cudaSuccess, "ddr_handoff_visit abort synchronizes cleanly");
  require(std::atomic_ref<uint32_t>(hw[48]).load(std::memory_order_acquire) == 0u,
          "ddr_handoff_visit host abort exits before deadline");

  // 3) ddr_mapped_read launch check + checksum verification.
  constexpr size_t kBytes = 1u << 20;
  void *scan_host = nullptr, *scan_dev = nullptr;
  unsigned* check = nullptr;
  require(cudaHostAlloc(&scan_host, kBytes, cudaHostAllocMapped) == cudaSuccess &&
              cudaHostGetDevicePointer(&scan_dev, scan_host, 0) == cudaSuccess &&
              cudaMalloc(&check, sizeof(*check)) == cudaSuccess,
          "alloc mapped scan buffer");
  std::fill_n(static_cast<unsigned*>(scan_host), kBytes / sizeof(unsigned), 1u);
  require(cudaMemsetAsync(check, 0, sizeof(*check), st) == cudaSuccess &&
              ddr_mapped_read(scan_dev, kBytes, check, prop.multiProcessorCount, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess,
          "ddr_mapped_read launches and synchronizes");
  unsigned sum = 0;
  require(cudaMemcpy(&sum, check, sizeof(sum), cudaMemcpyDeviceToHost) == cudaSuccess &&
              sum == unsigned(kBytes / sizeof(unsigned)),
          "ddr_mapped_read checksum matches buffer words");
  cudaFree(check);
  cudaFreeHost(scan_host);
  cudaStreamDestroy(st);
  cudaFreeHost(host_words);
}

// Worker-thread exceptions in expert_path_rates (best_pass, hybrid concurrent workers, ticketed visit driver) must be
// caught, signal the owner/GPU immediately without hanging or calling std::terminate, leave the failed rate zero,
// refrain from caching the incomplete probe, and allow a subsequent retry on the same machine key to succeed.
void probe_worker_exception_handling() {
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return;

  struct HookGuard {
    ~HookGuard() { expert_path_probe_worker_hook_for_test(nullptr, nullptr); }
  } hook_guard;

  const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx_probe_worker_exc_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  struct DirGuard {
    std::filesystem::path p;
    ~DirGuard() {
      std::error_code e;
      std::filesystem::remove_all(p, e);
    }
  } dir_guard{tmp_dir};

  BackendOptions o;
  o.expert_path_cache = tmp_dir.string();
  o.expert_threads = 3;
  o.expert_cpu_kernels = true;
  o.expert_cpu_gpu_order = true;
  o.expert_ticket = true;
  o.expert_mapped_output = true;
  o.expert_cpu_handoff = true;
  o.expert_cpu_driver = true;
  o.expert_cpu_planes = false;  // distinct machine key from default planes=true probes

  struct HookState {
    int target_stage = -1;
    int target_worker = 0;
    std::atomic<bool> seen_worker0{false};
    std::atomic<int> thrown{0};
  };
  auto hook_fn = [](int stage, int worker, void* ctx) {
    auto* st = static_cast<HookState*>(ctx);
    if (stage != st->target_stage) return;
    if (worker == 0) st->seen_worker0.store(true, std::memory_order_release);
    if (worker == st->target_worker) {
      if (st->target_worker > 0) {
        for (int i = 0; i < 2000 && !st->seen_worker0.load(std::memory_order_acquire); ++i) std::this_thread::yield();
      }
      st->thrown.fetch_add(1, std::memory_order_relaxed);
      throw std::bad_alloc();
    }
  };
  auto dir_empty = [&]() {
    std::error_code e;
    return std::filesystem::directory_iterator(tmp_dir, e) == std::filesystem::directory_iterator();
  };

  // Stage 0: best_pass worker 1 throws std::bad_alloc.
  {
    HookState st;
    st.target_stage = 0;
    st.target_worker = 1;
    expert_path_probe_worker_hook_for_test(hook_fn, &st);
    const char* src = nullptr;
    const PathRates r = expert_path_rates(o, &src);
    require(st.thrown.load() >= 1, "stage 0 fault hook fired in best_pass worker");
    require(src && std::string(src) == "measured", "stage 0 failure reports measured (not kept/cached)");
    require(r.cpu_ggml == 0.0 && r.cpu_gpu == 0.0, "stage 0 worker exception zeros cpu_ggml/cpu_gpu");
    require(dir_empty(), "stage 0 incomplete probe is not persisted to disk");
  }

  // Stage 1: measure_hybrid_concurrent worker throws std::bad_alloc before publishing first chunk progress.
  if (prop.canMapHostMemory) {
    HookState st;
    st.target_stage = 1;
    st.target_worker = hybrid_pool_threads(o) >= 2 ? 1 : 0;
    expert_path_probe_worker_hook_for_test(hook_fn, &st);
    const char* src = nullptr;
    const PathRates r = expert_path_rates(o, &src);
    require(st.thrown.load() >= 1, "stage 1 fault hook fired in hybrid concurrent worker");
    require(src && std::string(src) == "measured", "stage 1 failure reports measured");
    require(r.hybrid_link_vec == 0.0 && r.hybrid_exact_vec == 0.0,
            "stage 1 worker exception aborts hybrid concurrent probe without hanging");
    require(dir_empty(), "stage 1 incomplete probe is not persisted to disk");
  }

  // Stage 2: measure_cpu_visit ticketed driver thread throws std::bad_alloc -> cancels GPU wait promptly.
  double stage2_s = 0.0;
  if (prop.canMapHostMemory) {
    HookState st;
    st.target_stage = 2;
    st.target_worker = 0;
    expert_path_probe_worker_hook_for_test(hook_fn, &st);
    const char* src = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    const PathRates r = expert_path_rates(o, &src);
    stage2_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    require(st.thrown.load() >= 1, "stage 2 fault hook fired in ticketed visit driver");
    require(src && std::string(src) == "measured", "stage 2 failure reports measured");
    require(r.cpu_ggml_r1 == 0.0 && r.cpu_gpu_r1 == 0.0, "stage 2 driver exception zeros visit rates");
    require(dir_empty(), "stage 2 incomplete probe is not persisted to disk");
  }

  // Retry after clearing hook must re-probe cleanly and populate cache + kept map.
  expert_path_probe_worker_hook_for_test(nullptr, nullptr);
  {
    const char* src = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    const PathRates r = expert_path_rates(o, &src);
    const double retry_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    require(src && std::string(src) == "measured", "retry after failed worker probes re-measures");
    require(r.cpu_ggml > 0.0 && r.cpu_ggml_r1 > 0.0 && r.cpu_ggml_r4 > 0.0 && r.exact_vec > 0.0 && r.exact_q8 > 0.0,
            "retry produces positive CPU, visit, and exact rates");
    if (prop.canMapHostMemory) {
      require(r.hybrid_link_vec > 0.0 && r.hybrid_exact_vec > 0.0, "retry produces positive hybrid rates");
      require(stage2_s < retry_s + 3.5, "stage 2 driver exception cancels GPU handoff without waiting for 5s deadline");
    }
    require(!dir_empty(), "complete retry writes cache file to disk");
    const char* src2 = nullptr;
    (void)expert_path_rates(o, &src2);
    require(src2 && std::string(src2) == "kept", "subsequent call hits kept cache after complete retry");
  }
}

// fail_exception's probe hearing out of memory from both its waits for the device (WDDM answers it to every wait while
// the machine's memory is short): no failed context, nothing latched, -1.  An error the context keeps (an illegal
// address) still latches FLYX_ERR_DEVICE.  Before, a page copy refused while another process pinned 13 GiB latched the
// device for the process ("restart flyx"), and the server it loaded refused every request.
void probe_out_of_memory() {
  struct Guard {
    ~Guard() {
      device_sync_fault_for_test(0);
      device_lost_for_test(-1);
    }
  } guard;
  device_sync_fault_for_test(int(cudaErrorMemoryAllocation));
  const int rc = fail_exception(std::runtime_error("copying a relocated expert page: out of memory"), "test: ");
  require(rc == -1 && !device_lost() && cudaGetLastError() == cudaSuccess,
          "out of memory at both of the probe's waits: no failed context, nothing latched");
  device_sync_fault_for_test(int(cudaErrorIllegalAddress));
  require(fail_exception(std::runtime_error("a kernel: an illegal address"), "test: ") == FLYX_ERR_DEVICE &&
              device_lost(),
          "an error the context keeps at both waits: FLYX_ERR_DEVICE, latched");
}

// Context-fatal CUDA error codes (including cudaErrorInvalidAddressSpace=717 and cudaErrorInvalidPc=718) must not be
// swallowed by probes or collapsed to generic -1 in plan_facts/plan_apply: they must throw CudaContextFatal and route
// through fail_exception to FLYX_ERR_DEVICE with device_lost latched.
void probe_fatal_cuda_error_routing() {
  require(is_cuda_context_fatal_code(int(cudaErrorInvalidAddressSpace)),
          "cudaErrorInvalidAddressSpace (717) is context-fatal");
  require(is_cuda_context_fatal_code(int(cudaErrorInvalidPc)), "cudaErrorInvalidPc (718) is context-fatal");
  require(is_cuda_context_fatal_code(int(cudaErrorIllegalAddress)), "cudaErrorIllegalAddress (700) is context-fatal");
  require(!is_cuda_context_fatal_code(int(cudaErrorMemoryAllocation)),
          "cudaErrorMemoryAllocation is not context-fatal");
  require(!is_cuda_context_fatal_code(int(cudaSuccess)), "cudaSuccess is not context-fatal");

  struct Guard {
    ~Guard() {
      expert_path_probe_cuda_error_for_test(0);
      device_lost_for_test(-1);
    }
  } guard;

  // Verify expert_path_rates rethrows CudaContextFatal (never swallowed by safe_probe) for 717 and 718.
  for (int code : {int(cudaErrorInvalidAddressSpace), int(cudaErrorInvalidPc)}) {
    BackendOptions o;
    o.expert_path_cache = "none";
    o.expert_threads = code == int(cudaErrorInvalidAddressSpace) ? 5 : 6;
    o.expert_cpu_planes = false;
    expert_path_probe_cuda_error_for_test(code);
    bool caught_fatal = false;
    try {
      (void)expert_path_rates(o);
    } catch (const CudaContextFatal&) {
      caught_fatal = true;
    }
    expert_path_probe_cuda_error_for_test(0);
    require(caught_fatal, "expert_path_rates throws CudaContextFatal on injected 717/718 error");
  }

  // Verify plan_facts routes a context-fatal probe error through fail_exception -> FLYX_ERR_DEVICE and latches
  // device_lost.
  constexpr int H = 256, I = 256, E = 2, V = 16;
  const size_t gu_row = size_t(H) / 64 * 36;
  std::vector<uint8_t> gu_data(size_t(E) * 2 * I * gu_row, 0);
  std::vector<uint8_t> dn_data(size_t(E) * H * (size_t(I) / 64 * 36), 0);
  std::vector<uint16_t> router_data(size_t(E) * H, 0);
  std::vector<uint16_t> tok_data(size_t(V) * H, 0);
  std::vector<float> norm_data(H, 1.f);
  flyx_tensor_view views[] = {
      {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
      {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
      {"gate_up", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, gu_data.data(), gu_data.size()},
      {"down", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn_data.data(), dn_data.size()},
      {"router", FLYX_DT_BF16, 2, {E, H}, router_data.data(), router_data.size() * 2},
  };
  flyx_weight weights[] = {{&views[0]}, {&views[1]}, {&views[2]}, {&views[3]}, {&views[4]}};
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  blocks[1].moe.hidden = H;
  blocks[1].moe.inter = I;
  blocks[1].moe.n_experts = E;
  blocks[1].moe.top_k = 1;
  blocks[1].moe.gating = 1;
  blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
  blocks[1].moe.gate_up = 2;
  blocks[1].moe.down = 3;
  blocks[1].moe.router = 4;
  blocks[1].moe.router_bias = -1;
  blocks[1].moe.gate = blocks[1].moe.up = -1;
  blocks[1].moe.gate_b = blocks[1].moe.up_b = blocks[1].moe.down_b = blocks[1].moe.router_logit_b = -1;
  blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
  blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};
  flyx_model_desc d{};
  d.vocab = V;
  d.hidden = H;
  d.weights = weights;
  d.n_weights = 5;
  d.blocks = blocks;
  d.n_blocks = 3;

  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_open_options opts{};
  opts.options = "head_cert=0,expert_path=cpu,expert_path_cache=none,expert_threads=7,expert_cpu_planes=0";
  opts.gpu_experts_plus_one = flyx_encode_cap(1);
  flyx_bmodel* m = nullptr;
  require(api->open(&d, &opts, &m) == 0 && m != nullptr, "open tiny CPU-offload model for plan_facts fatal test");
  struct CloseGuard {
    const flyx_backend_api* api;
    flyx_bmodel* m;
    ~CloseGuard() {
      device_lost_for_test(-1);
      if (m) api->close(m);
    }
  } close_guard{api, m};

  m->plan_rates_ready = false;
  expert_path_probe_cuda_error_for_test(int(cudaErrorInvalidPc));
  flyx_plan_facts facts{};
  const int rc = api->plan_facts(m, &facts);
  expert_path_probe_cuda_error_for_test(0);
  require(rc == FLYX_ERR_DEVICE, "plan_facts returns FLYX_ERR_DEVICE on context-fatal probe error");
  require(device_lost(), "plan_facts latches device_lost on context-fatal probe error");

  // Once device_lost is latched, subsequent plan_facts and plan_apply calls also return FLYX_ERR_DEVICE.
  require(api->plan_facts(m, &facts) == FLYX_ERR_DEVICE, "latched device_lost makes later plan_facts return FLYX_ERR_DEVICE");
  flyx_cold_state st{};
  require(api->plan_apply(m, nullptr, &st) == FLYX_ERR_DEVICE,
          "latched device_lost makes later plan_apply return FLYX_ERR_DEVICE");
  g_error.clear();
}

// R2-H2:
// (1) Every format's implicit mapped -> CPU fallback (including BF16 / Q8_0 non-NVFP4 models) must honor the 75%
//     host/commit guard, while explicit expert_path=cpu stays exempt.
// (2) expert_path=auto's dry CPU plan must keep expert_cpu_profile so heterogeneous-size profiled plans that leave
//     more cold bytes than the unprofiled split cannot slip past the 75% host/commit guard.
void host_commit_guard_all_formats_and_profiled_auto() {
  // (1) Non-NVFP4 (BF16) MoE with small planes (< vmm_granularity()): implicit mapped -> CPU fallback must be refused
  //     under tight host_room, succeed with ample host_room, and explicit expert_path=cpu must remain allowed.
  {
    constexpr int H = 64, I = 64, E = 2;
    std::vector<uint16_t> gu_bf16(size_t(E) * (2 * I) * H, 0);
    std::vector<uint16_t> dn_bf16(size_t(E) * H * I, 0);
    std::vector<uint16_t> rt_bf16(size_t(E) * H, 0);
    flyx_tensor_view views[] = {
        {"gu_bf16", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_bf16.data(), gu_bf16.size() * 2},
        {"dn_bf16", FLYX_DT_BF16, 3, {E, H, I}, dn_bf16.data(), dn_bf16.size() * 2},
        {"rt_bf16", FLYX_DT_BF16, 2, {E, H}, rt_bf16.data(), rt_bf16.size() * 2},
    };
    flyx_weight weights[] = {{&views[0]}, {&views[1]}, {&views[2]}};
    flyx_block blk{};
    blk.kind = FLYX_BLOCK_MOE;
    blk.moe.hidden = H;
    blk.moe.inter = I;
    blk.moe.n_experts = E;
    blk.moe.top_k = 1;
    blk.moe.gate_up = 0;
    blk.moe.down = 1;
    blk.moe.router = 2;
    blk.moe.router_bias = -1;
    blk.moe.gate = blk.moe.up = -1;
    blk.moe.gate_b = blk.moe.up_b = blk.moe.down_b = blk.moe.router_logit_b = -1;
    flyx_model_desc d{};
    d.hidden = H;
    d.weights = weights;
    d.n_weights = 3;
    d.blocks = &blk;
    d.n_blocks = 1;
    require(!nvfp4_expert_offload(d, 1), "BF16 MoE is not NVFP4 expert offload");

    if (vmm_granularity() > views[0].nbytes) {
      flyx_open_options oo{};
      oo.options = "expert_profile=0,expert_path=mapped";
      oo.gpu_experts_plus_one = flyx_encode_cap(1);
      oo.ple_host_room = 1ull << 12;  // 4 KiB: far below BF16 cold host footprint
      flyx_load_estimate est{};
      require(estimate_load(&d, &oo, 1ull << 24, 1ull << 28, &est) != 0,
              "R2-H2: BF16 mapped->CPU fallback is refused under tight host_room");

      oo.ple_host_room = 1ull << 30;  // ample host room -> fallback succeeds
      require(estimate_load(&d, &oo, 1ull << 24, 1ull << 28, &est) == 0 && est.cold_path == int32_t(ExpertPath::cpu),
              "R2-H2: BF16 mapped->CPU fallback succeeds with ample host_room");

      // Explicit expert_path=cpu remains allowed even under tight host_room.
      oo.options = "expert_profile=0,expert_path=cpu";
      oo.ple_host_room = 1ull << 12;
      require(estimate_load(&d, &oo, 1ull << 24, 1ull << 28, &est) == 0 && est.cold_path == int32_t(ExpertPath::cpu),
              "R2-H2: explicit expert_path=cpu stays exempt from automatic host_room refusal");
    }
  }

  // (2) Heterogeneous 2-layer NVFP4 MoE (inter=256 vs inter=384, ratio 2:3) with n_experts=4, top_k=2, gpu_experts=2
  //     (expects_cold_route(4, 2, 2) == true so unprofiled stays uniform hot=[2,2], cold=10 units),
  //     expert_cpu_profile=3, and prior ranking all four smaller layer-0 experts first:
  //     profiled split packs hot=[4,0] (cold=12 units > 10 units).
  if (expert_pages_supported()) {
    constexpr int H = 256, I0 = 256, I1 = 384, E = 4;
    const size_t row_h = size_t(H) / 64 * 36;
    const size_t row_i0 = size_t(I0) / 64 * 36;
    const size_t row_i1 = size_t(I1) / 64 * 36;
    std::vector<uint8_t> gu0(size_t(E) * (2 * I0) * row_h, 0), dn0(size_t(E) * H * row_i0, 0);
    std::vector<uint8_t> gu1(size_t(E) * (2 * I1) * row_h, 0), dn1(size_t(E) * H * row_i1, 0);
    std::vector<uint16_t> rt0(size_t(E) * H, 0), rt1(size_t(E) * H, 1);
    const uint16_t prior0[E] = {1000, 1000, 1000, 1000};
    const uint16_t prior1[E] = {1, 1, 1, 1};
    flyx_tensor_view views[] = {
        {"gu0", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I0, H}, gu0.data(), gu0.size()},
        {"dn0", FLYX_DT_GGML_NVFP4, 3, {E, H, I0}, dn0.data(), dn0.size()},
        {"rt0", FLYX_DT_BF16, 2, {E, H}, rt0.data(), rt0.size() * 2},
        {"gu1", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I1, H}, gu1.data(), gu1.size()},
        {"dn1", FLYX_DT_GGML_NVFP4, 3, {E, H, I1}, dn1.data(), dn1.size()},
        {"rt1", FLYX_DT_BF16, 2, {E, H}, rt1.data(), rt1.size() * 2},
    };
    flyx_weight weights[] = {{&views[0]}, {&views[1]}, {&views[2]}, {&views[3]}, {&views[4]}, {&views[5]}};
    flyx_block blks[2]{};
    for (int l = 0; l < 2; ++l) {
      blks[l].kind = FLYX_BLOCK_MOE;
      blks[l].moe.hidden = H;
      blks[l].moe.inter = l == 0 ? I0 : I1;
      blks[l].moe.n_experts = E;
      blks[l].moe.top_k = 2;
      blks[l].moe.gate_up = 3 * l;
      blks[l].moe.down = 3 * l + 1;
      blks[l].moe.router = 3 * l + 2;
      blks[l].moe.router_bias = -1;
      blks[l].moe.gate = blks[l].moe.up = -1;
      blks[l].moe.gate_b = blks[l].moe.up_b = blks[l].moe.down_b = blks[l].moe.router_logit_b = -1;
      blks[l].moe.expert_prior = l == 0 ? prior0 : prior1;
    }
    flyx_model_desc d{};
    d.hidden = H;
    d.weights = weights;
    d.n_weights = 6;
    d.blocks = blks;
    d.n_blocks = 2;

    const auto prof_dir = std::filesystem::temp_directory_path() / "flyx_r2_h2_prof_dir";
    std::error_code prof_ec;
    std::filesystem::remove_all(prof_dir, prof_ec);
    std::filesystem::create_directories(prof_dir, prof_ec);
    struct ProfDirGuard {
      std::filesystem::path d;
      ~ProfDirGuard() {
        std::error_code e;
        std::filesystem::remove_all(d, e);
      }
    } prof_guard{prof_dir};
    const std::string prof_opt = ",expert_profile=" + prof_dir.string();

    BackendOptions unprof = resolved(("gpu_experts=2,expert_direct=0,expert_cpu_profile=0" + prof_opt).c_str(), {});
    unprof.keep_expert_archive = true;
    resolve_nvfp4_decode(d, &unprof);
    const LoadLayout p_unprof = plan_offload(d, unprof);
    const uint64_t bytes_unprof = uint64_t(p_unprof.pinned_bytes) + uint64_t(p_unprof.pageable_bytes);

    BackendOptions prof = resolved(("gpu_experts=2,expert_direct=0,expert_cpu_profile=3" + prof_opt).c_str(), {});
    prof.keep_expert_archive = true;
    resolve_nvfp4_decode(d, &prof);
    const LoadLayout p_prof = plan_offload(d, prof);
    const uint64_t bytes_prof = uint64_t(p_prof.pinned_bytes) + uint64_t(p_prof.pageable_bytes);
    require(p_unprof.hot[0] == 2 && p_unprof.hot[3] == 2 && p_prof.hot[0] == 4 && p_prof.hot[3] == 0 &&
                bytes_prof > bytes_unprof,
            "R2-H2: mode-3 profile on heterogeneous layers leaves strictly more cold host bytes than unprofiled split");

    // Choose host_room strictly between unprofiled and profiled 75% thresholds.
    const uint64_t mid_room = uint64_t(double(bytes_unprof) / kCpuPathHostShare) + 1024;
    require(cpu_path_fits_host(bytes_unprof, mid_room) && !cpu_path_fits_host(bytes_prof, mid_room),
            "R2-H2: mid_room separates unprofiled dry plan from profiled final plan");

    PathRates cpu_win{};
    cpu_win.link = cpu_win.link_mapped = 20.0;
    cpu_win.cpu_gpu = cpu_win.cpu_ggml = 100.0;
    cpu_win.cpu_gpu_r1 = cpu_win.cpu_ggml_r1 = 100.0;
    cpu_win.cpu_gpu_r4 = cpu_win.cpu_ggml_r4 = 100.0;
    cpu_win.cpu_threads = 8;
    cpu_win.hybrid_threads = 7;
    struct RatesGuard {
      explicit RatesGuard(const PathRates& r) { expert_path_rates_override_for_test(&r); }
      ~RatesGuard() { expert_path_rates_override_for_test(nullptr); }
    } rg(cpu_win);

    BackendOptions auto_prof = resolved(("gpu_experts=2,expert_cpu_profile=3" + prof_opt).c_str(), {});
    auto_prof.keep_expert_archive = true;
    auto_prof.host_room = mid_room;
    resolve_nvfp4_decode(d, &auto_prof);
    std::string why;
    resolve_expert_path(d, &auto_prof, &why, /*held_pinned=*/0, /*device_vram=*/1ull << 20);
    require(auto_prof.expert_direct && auto_prof.expert_cpu_refused,
            ("R2-H2: resolve_expert_path honors expert_cpu_profile=3 and refuses CPU under mid_room: " + why).c_str());

    // Automatic CPU placement in plan_offload also enforces the guard, whereas explicit CPU remains exempt.
    BackendOptions auto_cpu = prof;
    auto_cpu.expert_path_chosen = true;
    auto_cpu.host_room = mid_room;
    bool auto_threw = false;
    try {
      (void)plan_offload(d, auto_cpu, /*held_pinned=*/0, /*device_vram=*/1ull << 20);
    } catch (const std::exception&) {
      auto_threw = true;
    }
    require(auto_threw, "R2-H2: plan_offload enforces host/commit guard on automatic CPU placement");

    BackendOptions explicit_cpu = prof;
    explicit_cpu.expert_path_chosen = false;
    explicit_cpu.host_room = mid_room;
    const LoadLayout p_explicit = plan_offload(d, explicit_cpu, /*held_pinned=*/0, /*device_vram=*/1ull << 20);
    require(!p_explicit.direct && p_explicit.cold.pairs > 0,
            "R2-H2: explicit CPU placement remains allowed under tight mid_room");
  }
}

// R2-M1:
// (1) All-hot models report cold_path == 0 in estimate_load, matching plan_facts.path == 0 after open.
// (2) When a mapped plan falls back to CPU (e.g. planes smaller than VMM granularity) with a routing profile,
//     estimate_cold_routes returns the same nonzero cold routes as expert_cold_routes on the opened model.
void estimate_cold_path_and_fallback_routes() {
  constexpr int H = 128, I = 64, E = 4, V = 16;
  const size_t gu_row = size_t(H) / 64 * 36;
  const size_t dn_row = size_t(I) / 64 * 36;
  const size_t gu_payload = size_t(E) * (2 * I) * (H / 2);  // 32 KiB < 64 KiB <= vmm_granularity()
  std::vector<uint8_t> gu_data(size_t(E) * (2 * I) * gu_row, 0);
  std::vector<uint8_t> dn_data(size_t(E) * H * dn_row, 0);
  std::vector<uint16_t> rt_data(size_t(E) * H, 0);
  std::vector<uint16_t> tok_data(size_t(V) * H, 0);
  std::vector<float> norm_data(H, 1.f);
  const uint16_t prior[E] = {1000, 500, 100, 10};
  flyx_tensor_view views[] = {
      {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
      {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
      {"gate_up", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, gu_data.data(), gu_data.size()},
      {"down", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn_data.data(), dn_data.size()},
      {"router", FLYX_DT_BF16, 2, {E, H}, rt_data.data(), rt_data.size() * 2},
  };
  flyx_weight weights[] = {{&views[0]}, {&views[1]}, {&views[2]}, {&views[3]}, {&views[4]}};
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  blocks[1].moe.hidden = H;
  blocks[1].moe.inter = I;
  blocks[1].moe.n_experts = E;
  blocks[1].moe.top_k = 2;
  blocks[1].moe.gating = 1;
  blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
  blocks[1].moe.gate_up = 2;
  blocks[1].moe.down = 3;
  blocks[1].moe.router = 4;
  blocks[1].moe.router_bias = -1;
  blocks[1].moe.gate = blocks[1].moe.up = -1;
  blocks[1].moe.gate_b = blocks[1].moe.up_b = blocks[1].moe.down_b = blocks[1].moe.router_logit_b = -1;
  blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
  blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
  blocks[1].moe.expert_prior = prior;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};
  flyx_model_desc d{};
  d.vocab = V;
  d.hidden = H;
  d.weights = weights;
  d.n_weights = 5;
  d.blocks = blocks;
  d.n_blocks = 3;

  const auto prof_dir = std::filesystem::temp_directory_path() / "flyx_r2_m1_prof_dir";
  std::error_code prof_ec;
  std::filesystem::remove_all(prof_dir, prof_ec);
  std::filesystem::create_directories(prof_dir, prof_ec);
  struct ProfDirGuard {
    std::filesystem::path d;
    ~ProfDirGuard() {
      std::error_code e;
      std::filesystem::remove_all(d, e);
    }
  } prof_guard{prof_dir};
  const std::string prof_opt = ",expert_profile=" + prof_dir.string();

  const flyx_backend_api* api = flyx_backend_get_api();
  // (1) All-hot model (gpu_experts = E): cold_path == 0 and plan_facts.path == 0.
  for (const char* opt : {"head_cert=0,expert_path=auto",
                          "head_cert=0,expert_path=cpu",
                          "head_cert=0,expert_path=mapped"}) {
    const std::string opt_full = std::string(opt) + prof_opt;
    flyx_open_options oo{};
    oo.options = opt_full.c_str();
    oo.gpu_experts_plus_one = flyx_encode_cap(E);
    flyx_load_estimate est{};
    require(estimate_load(&d, &oo, 0, 0, &est) == 0 && est.cold_path == 0,
            "R2-M1: all-hot model reports est.cold_path == 0");
    double routes[E + 1]{};
    require(api->estimate_cold_routes(&d, &oo, 1, routes, E + 1) == 0,
            "R2-M1: all-hot model reports 0 estimated cold routes");
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &oo, &m) == 0 && m != nullptr, "R2-M1: open all-hot model");
    flyx_plan_facts facts{};
    require(api->plan_facts(m, &facts) == 0 && facts.path == 0,
            "R2-M1: all-hot opened model reports plan_facts.path == 0");
    api->close(m);
  }

  // (2) Small planes (< vmm_granularity()) with expert_path=mapped force mapped -> CPU fallback:
  //     estimate_load reports cold_path == cpu, and estimate_cold_routes matches open's expert_cold_routes.
  if (vmm_granularity() > gu_payload) {
    CommitHeadroomGuard cg_fb(uint64_t{1} << 40);
    const std::string opt_fb = "head_cert=0,expert_path=mapped,expert_cpu_profile=3" + prof_opt;
    flyx_open_options oo{};
    oo.options = opt_fb.c_str();
    oo.gpu_experts_plus_one = flyx_encode_cap(2);
    oo.ple_host_room = 1ull << 30;
    flyx_load_estimate est{};
    require(estimate_load(&d, &oo, 1ull << 24, 1ull << 28, &est) == 0 && est.cold_path == int32_t(ExpertPath::cpu),
            "R2-M1: forced mapped->CPU fallback reports est.cold_path == cpu");
    double est_routes[E + 1]{};
    const int32_t n_est = api->estimate_cold_routes(&d, &oo, 1, est_routes, E + 1);
    require(n_est == E + 1 && est_routes[0] > 0.0 && est_routes[2] > 0.0 && est_routes[E] == 0.0,
            "R2-M1: estimate_cold_routes returns nonzero routes on forced mapped->CPU fallback");

    flyx_bmodel* m = nullptr;
    require(api->open(&d, &oo, &m) == 0 && m != nullptr, "R2-M1: open forced mapped->CPU fallback model");
    flyx_plan_facts facts{};
    require(api->plan_facts(m, &facts) == 0 && facts.path == int32_t(ExpertPath::cpu),
            "R2-M1: opened fallback model reports plan_facts.path == cpu");
    double open_routes[E + 1]{};
    const int32_t n_open = api->expert_cold_routes(m, 1, open_routes, E + 1);
    require(n_open == n_est, "R2-M1: estimate_cold_routes count matches opened expert_cold_routes");
    for (int i = 0; i < n_open; ++i)
      require(std::abs(est_routes[i] - open_routes[i]) < 1e-9,
              "R2-M1: estimate_cold_routes values match opened expert_cold_routes");
    api->close(m);
  }
}

// R2-M3: the visit probe must only benchmark ticketed handoff when runtime placement/options/rounds actually allow it.
void ticket_handoff_probe_eligibility() {
  constexpr int H = 256, I = 256, E = 8, V = 64;
  const size_t gu_row = size_t(H) / 64 * 36;
  const size_t dn_row = size_t(I) / 64 * 36;
  std::vector<uint8_t> gu_data(size_t(E) * (2 * I) * gu_row, 0);
  std::vector<uint8_t> dn_data(size_t(E) * H * dn_row, 0);
  std::vector<uint16_t> rt_data(size_t(E) * H, 0);
  std::vector<uint16_t> tok_data(size_t(V) * H, 0);
  std::vector<float> norm_data(H, 1.f);
  flyx_tensor_view views[] = {
      {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
      {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
      {"gate_up", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, gu_data.data(), gu_data.size()},
      {"down", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn_data.data(), dn_data.size()},
      {"router", FLYX_DT_BF16, 2, {E, H}, rt_data.data(), rt_data.size() * 2},
  };
  flyx_weight weights[] = {{&views[0]}, {&views[1]}, {&views[2]}, {&views[3]}, {&views[4]}};
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  blocks[1].moe.hidden = H;
  blocks[1].moe.inter = I;
  blocks[1].moe.n_experts = E;
  blocks[1].moe.top_k = 16;  // rows=9 => 144 > 128 ineligible; rows=8 => 128 eligible
  blocks[1].moe.gating = 1;
  blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
  blocks[1].moe.gate_up = 2;
  blocks[1].moe.down = 3;
  blocks[1].moe.router = 4;
  blocks[1].moe.router_bias = -1;
  blocks[1].moe.gate = blocks[1].moe.up = -1;
  blocks[1].moe.gate_b = blocks[1].moe.up_b = blocks[1].moe.down_b = blocks[1].moe.router_logit_b = -1;
  blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
  blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};
  flyx_model_desc d{};
  d.vocab = V;
  d.hidden = H;
  d.weights = weights;
  d.n_weights = 5;
  d.blocks = blocks;
  d.n_blocks = 3;

  BackendOptions elig{};
  elig.gpu_experts = 4;
  elig.expert_ticket = true;
  elig.expert_mapped_output = true;
  elig.expert_cpu_handoff = true;
  elig.expert_cpu_driver = true;
  elig.keep_expert_archive = true;
  elig.expert_adapt = true;
  elig.profile = false;

  BackendOptions no_ticket = elig;
  no_ticket.expert_ticket = false;
  const uint64_t k_elig = expert_path_rates_key_for_test(elig);
  const uint64_t k_sync = expert_path_rates_key_for_test(no_ticket);
  require(k_elig != 0 && k_sync != 0 && k_elig != k_sync,
          "R2-M3: eligible ticketed handoff has a distinct rates key from synchronous mode");
  require(expert_path_ticket_eligible(d, elig, 1) && expert_path_ticket_eligible(d, elig, 8),
          "R2-M3: partial-hot placement within rows<=16 and rows*top_k<=128 is ticket-eligible");
  require(!expert_path_ticket_eligible(d, elig, 9) && !expert_path_ticket_eligible(d, elig, 17),
          "R2-M3: rows*top_k > 128 or rows > 16 is not ticket-eligible");

  // Each option/placement condition that disables runtime ticketed handoff must fold to the synchronous key.
  auto check_ineligible = [&](const char* label, auto mutate) {
    BackendOptions o = elig;
    mutate(o);
    BackendOptions sync_o = o;
    sync_o.expert_ticket = false;
    require(!expert_path_ticket_eligible(d, o, 1), (std::string("R2-M3 ineligible: ") + label).c_str());
    require(expert_path_rates_key_for_test(o) == expert_path_rates_key_for_test(sync_o),
            (std::string("R2-M3 rates key matches sync when ineligible: ") + label).c_str());
  };
  check_ineligible("gpu_experts=0", [](BackendOptions& o) { o.gpu_experts = 0; });
  check_ineligible("keep_expert_archive=false", [](BackendOptions& o) { o.keep_expert_archive = false; });
  check_ineligible("expert_adapt=false", [](BackendOptions& o) { o.expert_adapt = false; });
  check_ineligible("profile=true", [](BackendOptions& o) { o.profile = true; });

  // Also verify resolve_expert_path writes the synchronous (non-ticketed) cache key for a ticket-configured but
  // round-ineligible placement (rows=9, top_k=16 -> 144 > 128).
  const auto dir = std::filesystem::temp_directory_path() / "flyx_r2_m3_ticket_probe";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  BackendOptions ro = elig;
  ro.expert_path = int(ExpertPath::automatic);
  ro.expert_path_cache = dir.string();
  ro.round_rows = 9;
  resolve_nvfp4_decode(d, &ro);
  resolve_expert_path(d, &ro);
  require(!std::filesystem::exists(expert_path_file(dir, k_elig)),
          "R2-M3: resolve_expert_path must not write ticketed cache file when round_rows*top_k > 128");
  std::filesystem::remove_all(dir, ec);
}

// R2-M4: transient capability-query failures must not be persisted or cached in-memory, and syntactically valid
// checksummed disk records missing expected endpoints must be rejected, remeasured, and overwritten.
void probe_capability_failure_and_incomplete_disk_record() {
  const auto dir = std::filesystem::temp_directory_path() / "flyx_r2_m4_rates_cache";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  struct Cleanup {
    std::filesystem::path d;
    ~Cleanup() {
      expert_path_probe_cap_error_for_test(0);
      std::error_code e;
      std::filesystem::remove_all(d, e);
    }
  } cleanup{dir};

  // (1) Capability-query failure returns usable rates for the current decision, persists nothing, and retries cleanly.
  BackendOptions o_cap{};
  o_cap.expert_path_cache = dir.string();
  o_cap.cpu_brand = "r2_m4_cap_fail_unique";
  const uint64_t k_cap = expert_path_rates_key_for_test(o_cap);
  require(k_cap != 0, "R2-M4: rates key available");
  const auto file_cap = expert_path_file(dir, k_cap);

  expert_path_probe_cap_error_for_test(int(cudaErrorMemoryAllocation));
  const char* src1 = "";
  const PathRates r1 = expert_path_rates(o_cap, &src1);
  expert_path_probe_cap_error_for_test(0);
  require(std::string(src1) == "measured" && r1.link > 0 && r1.cpu_ggml > 0,
          "R2-M4: transient capability error still returns measured partial rates for the current decision");
  require(!std::filesystem::exists(file_cap),
          "R2-M4: transient capability error must not persist rates to disk");

  const char* src2 = "";
  const PathRates r2 = expert_path_rates(o_cap, &src2);
  require(std::string(src2) == "measured" && r2.link > 0 && r2.cpu_ggml_r1 > 0 && r2.exact_vec > 0 &&
              r2.exact_q8 > 0 && std::filesystem::exists(file_cap),
          "R2-M4: retry after capability error remeasures (not kept) and persists complete v5 record");
  const char* src3 = "";
  (void)expert_path_rates(o_cap, &src3);
  require(std::string(src3) == "kept", "R2-M4: complete measurement is kept in process cache");

  // (2) Syntactically valid checksummed v5 disk record with zero required endpoints must be rejected and overwritten.
  BackendOptions o_inc{};
  o_inc.expert_path_cache = dir.string();
  o_inc.cpu_brand = "r2_m4_incomplete_disk_unique";
  const uint64_t k_inc = expert_path_rates_key_for_test(o_inc);
  require(k_inc != 0, "R2-M4: incomplete-record rates key available");
  const auto file_inc = expert_path_file(dir, k_inc);

  PathRates partial{};
  partial.link = 35.0;
  partial.cpu_threads = 4;
  partial.hybrid_threads = 2;
  partial.cpu_ggml = 22.0;
  partial.cpu_gpu = 0.0;
  partial.exact_vec = 0.0;  // missing required vec endpoint
  partial.exact_q8 = 12.0;
  partial.cpu_ggml_r1 = 0.0;  // missing required visit endpoint
  partial.cpu_ggml_r4 = 0.0;  // missing required visit endpoint
  partial.cpu_gpu_r1 = 0.0;
  partial.cpu_gpu_r4 = 0.0;
  partial.link_mapped = 0.0;  // missing mapped endpoint
  const std::string encoded = encode_path_rates(k_inc, partial);
  PathRates check_dec{};
  require(!encoded.empty() && decode_path_rates(encoded, k_inc, &check_dec) && check_dec.cpu_ggml_r1 == 0.0,
          "R2-M4: fixture writes a syntactically valid checksummed incomplete v5 record");
  {
    std::ofstream out(file_inc, std::ios::binary | std::ios::trunc);
    out.write(encoded.data(), std::streamsize(encoded.size()));
    require(out.good(), "R2-M4: write incomplete disk record");
  }
  const char* src_inc = "";
  const PathRates r_inc = expert_path_rates(o_inc, &src_inc);
  require(std::string(src_inc) == "measured" && r_inc.cpu_ggml_r1 > 0 && r_inc.cpu_ggml_r4 > 0 &&
              r_inc.exact_vec > 0 && r_inc.exact_q8 > 0,
          "R2-M4: incomplete disk record is rejected and remeasured");
  const auto rewritten = interfaces::read_small_file(file_inc, 64u << 10);
  PathRates after{};
  require(rewritten.has_value() && decode_path_rates(*rewritten, k_inc, &after) && after.cpu_ggml_r1 > 0 &&
              after.cpu_ggml_r4 > 0 && after.exact_vec > 0,
          "R2-M4: remeasured complete v5 record overwrites the incomplete disk file");

  // (3) Blocking #4: old v4 disk record is rejected by v5 decoder, and cold vs warmed v5 cache agrees on vec eligibility.
  {
    const auto v4_file = dir / ("v4-" + file_inc.filename().string().substr(3));
    std::string v4_body = "flyx expert path rates 4\n";
    const auto nl = encoded.find('\n');
    v4_body += encoded.substr(nl + 1, encoded.rfind("sum ") - (nl + 1));
    char sum[32];
    std::snprintf(sum, sizeof(sum), "sum %016llx\n",
                  static_cast<unsigned long long>(fingerprint_bytes(kFingerprintSeed, v4_body.data(), v4_body.size())));
    std::ofstream v4_out(v4_file, std::ios::binary | std::ios::trunc);
    v4_out << v4_body << sum;
    v4_out.close();
    PathRates old_dec{};
    require(!decode_path_rates(v4_body + sum, k_inc, &old_dec), "Blocking #4: v5 decoder rejects valid v4 rates file");
  }
  {
    // Cold vs warmed v5 cache produces identical vec rates and resolve_expert_path choice.
    BackendOptions o_vec{};
    o_vec.expert_path_cache = dir.string();
    o_vec.cpu_brand = "pr3_vec_consistency_unique";
    o_vec.kernels.moe_nvfp4_rounds = kNvfp4RoundsVec;
    o_vec.nvfp4_rounds_given = true;
    const char* s_cold = "";
    const PathRates cold_vec = expert_path_rates(o_vec, &s_cold);
    const char* s_warm = "";
    const PathRates warm_vec = expert_path_rates(o_vec, &s_warm);
    require(std::string(s_cold) == "measured" && std::string(s_warm) == "kept" &&
                cold_vec.exact_vec > 0 && cold_vec.exact == cold_vec.exact_vec &&
                warm_vec.exact == cold_vec.exact_vec && warm_vec.hybrid_exact == cold_vec.hybrid_exact_vec &&
                warm_vec.hybrid_link == cold_vec.hybrid_link_vec,
            "Blocking #4: cold and warmed v5 rates cache agree on vec rates and active selection");
  }
}

void hybrid_plan_scratch_bill_matches_pool() {
  if (!expert_pages_supported()) return;
  const size_t granule = vmm_granularity();
  if (granule < (size_t(256) << 10) || granule > (size_t(64) << 20)) return;
  constexpr int E = 16, K_q8 = 288, K_mix = 512, top_k = 2, threads = 2;
  const BlockLayout q8_lo = blocks_layout(FLYX_DT_GGML_Q8_0);
  const BlockLayout q4k_lo = blocks_layout(FLYX_DT_GGML_Q4_K);
  const size_t q8_288_row = size_t(K_q8 / q8_lo.values) * size_t(q8_lo.stride);
  const size_t q8_512_row = size_t(K_mix / q8_lo.values) * size_t(q8_lo.stride);
  const size_t q4k_512_row = size_t(K_mix / q4k_lo.values) * size_t(q4k_lo.stride);
  auto round_up = [](size_t n, size_t step) { return int((n + step - 1) / step * step); };
  const int I_full = std::max(128, round_up((granule + size_t(E) * q8_288_row - 1) / (size_t(E) * q8_288_row), 32));
  const int I_boundary = std::max(32, int((granule * 3 / 4) / (size_t(E) * q8_288_row) / 32 * 32));
  const int I_sep_full = std::max(32, round_up((granule + size_t(E) * q4k_512_row - 1) / (size_t(E) * q4k_512_row), 32));
  const int I_sep_min = std::max(32, round_up((granule + size_t(E) * q8_512_row - 1) / (size_t(E) * q8_512_row), 32));
  const int I_sep_max = int(((granule - 1) / (size_t(E) * q4k_512_row)) / 32 * 32);
  const bool have_sub_granule_up = I_sep_min <= I_sep_max;
  require(size_t(E) * size_t(I_boundary) * q8_288_row < granule &&
              size_t(E) * size_t(2 * I_boundary) * q8_288_row >= granule,
          "hybrid_plan_scratch_bill_matches_pool: boundary geometry straddles VMM granule");
  if (have_sub_granule_up) {
    require(size_t(E) * size_t(I_sep_min) * q8_512_row >= granule &&
                size_t(E) * size_t(I_sep_min) * q4k_512_row < granule,
            "hybrid_plan_scratch_bill_matches_pool: separate mixed geometry has sub-granule up");
  }

  std::vector<uint8_t> dummy(16, 0);
  auto make_options = [&](int gpu_experts, int hybrid) {
    BackendOptions o{};
    o.gpu_experts = gpu_experts;
    o.expert_direct = true;
    o.expert_hybrid = hybrid;
    o.expert_hybrid_threads = threads;
    o.pinned_host_mb = 512;
    return o;
  };
  auto init_moe_block = [&](int K, int I, int router_idx, int gate_up, int gate, int up, int down, bool separate) {
    flyx_block blk{};
    blk.kind = FLYX_BLOCK_MOE;
    blk.moe.n_experts = E;
    blk.moe.top_k = top_k;
    blk.moe.hidden = K;
    blk.moe.inter = I;
    blk.moe.router = router_idx;
    blk.moe.router_bias = -1;
    blk.moe.gate_up = gate_up;
    blk.moe.gate = gate;
    blk.moe.up = up;
    blk.moe.down = down;
    blk.moe.separate_gate_up = separate ? 1 : 0;
    blk.moe.post_conv = blk.moe.res_query = blk.moe.sconv = -1;
    blk.moe.gate_b = blk.moe.up_b = blk.moe.down_b = blk.moe.router_logit_b = -1;
    blk.moe.act = FLYX_MOE_SITU;
    return blk;
  };

  // (1) Stored gate_up (gate_up >= 0) with K=288 Q8_0 sized past granule: gate_up and down both mapped.
  {
    flyx_tensor_view views[3] = {};
    views[0] = {"gu", FLYX_DT_GGML_Q8_0, 3, {E, 2 * I_full, K_q8}, dummy.data(),
                size_t(E) * size_t(2 * I_full) * size_t(K_q8 / q8_lo.values) * size_t(q8_lo.bytes)};
    views[1] = {"dn", FLYX_DT_GGML_Q8_0, 3, {E, K_q8, I_full}, dummy.data(),
                size_t(E) * size_t(K_q8) * size_t(I_full / q8_lo.values) * size_t(q8_lo.bytes)};
    views[2] = {"router", FLYX_DT_F32, 2, {E, K_q8}, dummy.data(), size_t(E) * size_t(K_q8) * sizeof(float)};
    flyx_weight weights[3] = {};
    weights[0] = {&views[0], nullptr, nullptr, FLYX_ACT_Q8};
    weights[1] = {&views[1], nullptr, nullptr, FLYX_ACT_Q8};
    weights[2] = {&views[2], nullptr, nullptr, FLYX_ACT_FORMAT};
    flyx_block blk = init_moe_block(K_q8, I_full, 2, 0, -1, -1, 1, false);
    flyx_model_desc d{};
    d.n_weights = 3;
    d.weights = weights;
    d.n_blocks = 1;
    d.blocks = &blk;
    const LoadLayout p0 = plan_offload(d, make_options(0, 0), 0, 1ull << 30);
    const LoadLayout p1 = plan_offload(d, make_options(0, 2), 0, 1ull << 30);
    HybridScratchShape s;
    s.max_K = K_q8;
    s.need_q8 = true;
    s.max_down_I = I_full;
    const size_t expected = hybrid_scratch_bytes(s, threads);
    HybridPool pool(threads, CpuIsa::scalar);
    const bool ok_res = pool.reserve_scratch(s);
    require(p0.direct && p1.direct && p0.hot[0] < E && ok_res && expected > 0 &&
                p1.pageable_bytes - p0.pageable_bytes == expected && pool.scratch_bytes() == expected,
            "hybrid_plan_scratch_bill_matches_pool (1): stored gate_up K=288 matches HybridPool::scratch_bytes");
  }

  // (2) Stacked-at-load boundary (gate_up = -1, separate_gate_up = false, hot = 1): unstacked gate and up are each
  // strictly < granule, while their stacked bound gate|up plane is >= granule (mapped) and down < granule (device).
  {
    flyx_tensor_view views[4] = {};
    views[0] = {"gate", FLYX_DT_GGML_Q8_0, 3, {E, I_boundary, K_q8}, dummy.data(),
                size_t(E) * size_t(I_boundary) * size_t(K_q8 / q8_lo.values) * size_t(q8_lo.bytes)};
    views[1] = {"up", FLYX_DT_GGML_Q8_0, 3, {E, I_boundary, K_q8}, dummy.data(),
                size_t(E) * size_t(I_boundary) * size_t(K_q8 / q8_lo.values) * size_t(q8_lo.bytes)};
    views[2] = {"dn", FLYX_DT_GGML_Q8_0, 3, {E, K_q8, I_boundary}, dummy.data(),
                size_t(E) * size_t(K_q8) * size_t(I_boundary / q8_lo.values) * size_t(q8_lo.bytes)};
    views[3] = {"router", FLYX_DT_F32, 2, {E, K_q8}, dummy.data(), size_t(E) * size_t(K_q8) * sizeof(float)};
    flyx_weight weights[4] = {};
    weights[0] = {&views[0], nullptr, nullptr, FLYX_ACT_Q8};
    weights[1] = {&views[1], nullptr, nullptr, FLYX_ACT_Q8};
    weights[2] = {&views[2], nullptr, nullptr, FLYX_ACT_Q8};
    weights[3] = {&views[3], nullptr, nullptr, FLYX_ACT_FORMAT};
    flyx_block blk = init_moe_block(K_q8, I_boundary, 3, -1, 0, 1, 2, false);
    flyx_model_desc d{};
    d.n_weights = 4;
    d.weights = weights;
    d.n_blocks = 1;
    d.blocks = &blk;
    const LoadLayout p0 = plan_offload(d, make_options(1, 0), 0, 1ull << 30);
    const LoadLayout p1 = plan_offload(d, make_options(1, 2), 0, 1ull << 30);
    HybridScratchShape s;
    s.max_K = K_q8;
    s.need_q8 = true;
    const size_t expected = hybrid_scratch_bytes(s, threads);
    HybridPool pool(threads, CpuIsa::scalar);
    const bool ok_res = pool.reserve_scratch(s);
    require(p0.direct && p1.direct && p0.hot[0] > 0 && p0.hot[0] < E && ok_res && expected > 0 &&
                p1.pageable_bytes - p0.pageable_bytes == expected && pool.scratch_bytes() == expected,
            "hybrid_plan_scratch_bill_matches_pool (2): stacked-at-load boundary bills bound gate|up scratch");
  }

  // (3) Separate matching gate and up (separate_gate_up = true, hot = 1): all three bound planes >= granule.
  {
    flyx_tensor_view views[4] = {};
    views[0] = {"gate", FLYX_DT_GGML_Q8_0, 3, {E, I_full, K_q8}, dummy.data(),
                size_t(E) * size_t(I_full) * size_t(K_q8 / q8_lo.values) * size_t(q8_lo.bytes)};
    views[1] = {"up", FLYX_DT_GGML_Q8_0, 3, {E, I_full, K_q8}, dummy.data(),
                size_t(E) * size_t(I_full) * size_t(K_q8 / q8_lo.values) * size_t(q8_lo.bytes)};
    views[2] = {"dn", FLYX_DT_GGML_Q8_0, 3, {E, K_q8, I_full}, dummy.data(),
                size_t(E) * size_t(K_q8) * size_t(I_full / q8_lo.values) * size_t(q8_lo.bytes)};
    views[3] = {"router", FLYX_DT_F32, 2, {E, K_q8}, dummy.data(), size_t(E) * size_t(K_q8) * sizeof(float)};
    flyx_weight weights[4] = {};
    weights[0] = {&views[0], nullptr, nullptr, FLYX_ACT_Q8};
    weights[1] = {&views[1], nullptr, nullptr, FLYX_ACT_Q8};
    weights[2] = {&views[2], nullptr, nullptr, FLYX_ACT_Q8};
    weights[3] = {&views[3], nullptr, nullptr, FLYX_ACT_FORMAT};
    flyx_block blk = init_moe_block(K_q8, I_full, 3, -1, 0, 1, 2, true);
    flyx_model_desc d{};
    d.n_weights = 4;
    d.weights = weights;
    d.n_blocks = 1;
    d.blocks = &blk;
    const LoadLayout p0 = plan_offload(d, make_options(1, 0), 0, 1ull << 30);
    const LoadLayout p1 = plan_offload(d, make_options(1, 2), 0, 1ull << 30);
    HybridScratchShape s;
    s.max_K = K_q8;
    s.need_q8 = true;
    s.max_down_I = I_full;
    const size_t expected = hybrid_scratch_bytes(s, threads);
    HybridPool pool(threads, CpuIsa::scalar);
    const bool ok_res = pool.reserve_scratch(s);
    require(p0.direct && p1.direct && p0.hot[0] > 0 && p0.hot[0] < E && ok_res && expected > 0 &&
                p1.pageable_bytes - p0.pageable_bytes == expected && pool.scratch_bytes() == expected,
            "hybrid_plan_scratch_bill_matches_pool (3): separate matching gate/up bills gate/up + down scratch");
  }

  // (4) Separate mixed gate (Q8_0) + up (Q4_K) at K=512, hot=1:
  // (4a) up >= granule -> bills q8 + f32 + worker_K=512 (no down because up_dtype != dtype).
  // (4b) up < granule while gate/down >= granule -> direct plan, 0 hybrid scratch billed because up stays on device.
  for (bool up_mapped : {true, false}) {
    if (!up_mapped && !have_sub_granule_up) continue;
    const int I = up_mapped ? I_sep_full : I_sep_min;
    flyx_tensor_view views[4] = {};
    views[0] = {"gate", FLYX_DT_GGML_Q8_0, 3, {E, I, K_mix}, dummy.data(),
                size_t(E) * size_t(I) * size_t(K_mix / q8_lo.values) * size_t(q8_lo.bytes)};
    views[1] = {"up", FLYX_DT_GGML_Q4_K, 3, {E, I, K_mix}, dummy.data(),
                size_t(E) * size_t(I) * size_t(K_mix / q4k_lo.values) * size_t(q4k_lo.bytes)};
    views[2] = {"dn", FLYX_DT_GGML_Q8_0, 3, {E, K_mix, I}, dummy.data(),
                size_t(E) * size_t(K_mix) * size_t(I / q8_lo.values) * size_t(q8_lo.bytes)};
    views[3] = {"router", FLYX_DT_F32, 2, {E, K_mix}, dummy.data(), size_t(E) * size_t(K_mix) * sizeof(float)};
    flyx_weight weights[4] = {};
    weights[0] = {&views[0], nullptr, nullptr, FLYX_ACT_Q8};
    weights[1] = {&views[1], nullptr, nullptr, FLYX_ACT_Q8};
    weights[2] = {&views[2], nullptr, nullptr, FLYX_ACT_Q8};
    weights[3] = {&views[3], nullptr, nullptr, FLYX_ACT_FORMAT};
    flyx_block blk = init_moe_block(K_mix, I, 3, -1, 0, 1, 2, true);
    flyx_model_desc d{};
    d.n_weights = 4;
    d.weights = weights;
    d.n_blocks = 1;
    d.blocks = &blk;
    const LoadLayout p0 = plan_offload(d, make_options(1, 0), 0, 1ull << 30);
    const LoadLayout p1 = plan_offload(d, make_options(1, 2), 0, 1ull << 30);
    if (up_mapped) {
      HybridScratchShape s;
      s.max_K = K_mix;
      s.worker_K = K_mix;
      s.need_q8 = true;
      s.need_f32 = true;
      const size_t expected = hybrid_scratch_bytes(s, threads);
      HybridPool pool(threads, CpuIsa::scalar);
      const bool ok_res = pool.reserve_scratch(s);
      require(p0.direct && p1.direct && p0.hot[0] > 0 && p0.hot[0] < E && ok_res && expected > 0 &&
                  p1.pageable_bytes - p0.pageable_bytes == expected && pool.scratch_bytes() == expected,
              "hybrid_plan_scratch_bill_matches_pool (4a): separate mixed Q8_0+Q4_K bills q8+f32+worker scratch");
    } else {
      require(p0.direct && p1.direct && p0.hot[0] > 0 && p0.hot[0] < E && p1.pageable_bytes == p0.pageable_bytes,
              "hybrid_plan_scratch_bill_matches_pool (4b): separate sub-granule up bills zero hybrid scratch");
    }
  }
}

void per_cache_nonuniform_kv() {
  CK(cudaSetDevice(0));
  BackendOptions options;
  options.pinned_host_mb = 0;  // keep dry/live fast without large WDDM scans
  flyx_bmodel m(options);
  m.hidden = 256;
  m.vocab = 64;
  m.states.kv = {KvSpec{1, 2, 128, false, false, 0}, KvSpec{1, 2, 128, false, false, 0}};
  AttnBlock a0{};
  a0.kv = 0;
  a0.nh = 8;
  a0.nkv = 2;
  a0.hd = 128;
  AttnBlock a1 = a0;
  a1.kv = 1;
  m.blocks.push_back(a0);
  m.blocks.push_back(a1);

  const int32_t dev_pos[2] = {4096, 8192};
  const int32_t host_copy[2] = {1, 0};
  flyx_seq_layout layout{16384, 0, FLYX_KV_STRATA, 2, 0, FLYX_STRATA_AT_ZERO, 2, dev_pos, 2, host_copy};
  flyx_seq_size sz{};
  require(seq_size(&m, &layout, &sz) == 0 && sz.device > 0,
          "Blocking3: seq_size accepts valid nonuniform per-cache boundaries");
  flyx_seq* seq = nullptr;
  require(seq_new_in(&m, &layout, &seq) == 0 && seq != nullptr && seq->kv.size() == 2,
          "Blocking3: seq_new_in creates session from nonuniform per-cache arrays");
  require(seq->kv[0].device_positions < seq->kv[1].device_positions,
          ("Blocking3: kv[0].device_positions (" + std::to_string(seq->kv[0].device_positions) +
           ") < kv[1].device_positions (" + std::to_string(seq->kv[1].device_positions) + ")")
              .c_str());
  require(seq->kv[0].copy_hosted && !seq->kv[1].copy_hosted,
          "Blocking3: copy_host_per_cache {1, 0} honored per cache");
  seq_free(seq);

  // Mismatched array length is still refused cleanly.
  flyx_seq_layout bad_len = layout;
  bad_len.n_device_positions = 1;
  flyx_seq_size bad_sz{};
  require(seq_size(&m, &bad_len, &bad_sz) != 0, "Blocking3: mismatched n_device_positions refused");
}

void explicit_program_order_overrides_option() {
  constexpr int H = 64, V = 16;
  std::vector<uint16_t> tok_data(size_t(V) * H, 0);
  std::vector<float> norm_data(H, 1.f);
  std::vector<uint16_t> lin_data(size_t(H) * H, 0);
  flyx_tensor_view views[] = {
      {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
      {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
      {"w_q", FLYX_DT_BF16, 2, {H, H}, lin_data.data(), lin_data.size() * 2},
  };
  flyx_weight weights[3]{{&views[0]}, {&views[1]}, {&views[2]}};
  flyx_block blocks[4]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  for (int li = 0; li < 2; ++li) {
    blocks[1 + li].kind = FLYX_BLOCK_MLP;
    blocks[1 + li].mlp.hidden = H;
    blocks[1 + li].mlp.inter = H;
    blocks[1 + li].mlp.norm = {1, 0, 0.0, 1e-6};
    blocks[1 + li].mlp.gate = 2;
    blocks[1 + li].mlp.up = 2;
    blocks[1 + li].mlp.down = 2;
  }
  blocks[3].kind = FLYX_BLOCK_HEAD;
  blocks[3].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};
  flyx_model_desc d{};
  d.vocab = V;
  d.hidden = H;
  d.weights = weights;
  d.n_weights = 3;
  d.blocks = blocks;
  d.n_blocks = 4;

  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_open_options oo{};
  // Even with prefill_layer_major requested, explicit FLYX_PROGRAM_ORDER_PASS_BY_PASS must override it.
  oo.options = "head_cert=0,prefill_layer_major=64";
  flyx_bmodel* m = nullptr;
  require(api->open(&d, &oo, &m) == 0 && m != nullptr, "Blocking3: open tiny MLP model");
  flyx_node nodes[2]{
      {FLYX_NODE_RUN, 1, 0, 0},
      {FLYX_NODE_RUN, 2, 0, 0},
  };
  flyx_program prog{};
  prog.phase = FLYX_PHASE_PREFILL;
  prog.width = 0;
  prog.max_rows = 128;
  prog.n_nodes = 2;
  prog.nodes = nodes;
  prog.cold_path = FLYX_PROGRAM_COLD_GPU_READS_RAM;
  prog.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  flyx_plan* plan = nullptr;
  require(api->lower(m, &prog, &plan) == 0 && plan != nullptr, "Blocking3: lower explicit PASS_BY_PASS");
  flyx_opened_placement placed{};
  require(api->opened_placement(m, &placed) == 0, "Blocking3: opened_placement after lower");
  require(placed.prefill_order == FLYX_OBSERVED_ORDER_PASS_BY_PASS && !m->prefill_lm_active,
          "Blocking3: explicit PASS_BY_PASS overrides prefill_layer_major=64");
  flyx_program layered = prog;
  layered.order = FLYX_PROGRAM_ORDER_LAYER_BY_LAYER;
  layered.sub_rows = 48;
  uint64_t workspace = 0, carried = 0;
  require(api->prefill_workspace(m, &layered, &workspace, &carried) == 0 &&
              carried == sizeof(int) + H * sizeof(float),
          "the exact quote includes all carried row fields");
  for (int temporary : {0, 1}) {
    layered.temporary = temporary;
    flyx_plan* other = nullptr;
    require(api->lower(m, &layered, &other) == 0 && other != nullptr,
            "lower the requested layer-major layout on an all-resident model");
    // Class 1 split: owned layer-major buffers hold only the carried rows (granule-rounded); per-step
    // temporaries map on demand from the PagedRuntime workspace pool, so owned < the full workspace quote.
    const size_t carried_owned = prefill_carried_bytes(m, 128, other->owned_layer_major, nullptr);
    const size_t held_expected =
        (carried_owned + vmm_granularity() - 1) / vmm_granularity() * vmm_granularity();
    require(other->owned_layer_major.sub_rows == 48 && other->owned_layer_major.params &&
                other->owned_prefill_bytes == held_expected && held_expected < workspace,
            "both owned and temporary layer-major buffers match their exact quote (owned = carried only)");
    require(!m->prefill_lm_active, "lowering an independent plan leaves the shared pass-by-pass layout alone");
    api->plan_free(other);
  }
  api->plan_free(plan);
  api->close(m);
}

void mapped_observation_and_router_hits() {
  constexpr int H = 1024, I = 2048, E = 4, V = 16;
  const size_t gu_row = size_t(H) / 64 * 36;
  const size_t dn_row = size_t(I) / 64 * 36;
  std::vector<uint8_t> gu_data(size_t(E) * (2 * I) * gu_row, 0);
  std::vector<uint8_t> dn_data(size_t(E) * H * dn_row, 0);
  std::vector<uint16_t> rt_data(size_t(E) * H, 0);
  std::vector<uint16_t> tok_data(size_t(V) * H, 0);
  std::vector<float> norm_data(H, 1.f);
  flyx_tensor_view views[] = {
      {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
      {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
      {"gate_up", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, gu_data.data(), gu_data.size()},
      {"down", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn_data.data(), dn_data.size()},
      {"router", FLYX_DT_BF16, 2, {E, H}, rt_data.data(), rt_data.size() * 2},
  };
  flyx_weight weights[] = {{&views[0]}, {&views[1]}, {&views[2]}, {&views[3]}, {&views[4]}};
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  blocks[1].moe.hidden = H;
  blocks[1].moe.inter = I;
  blocks[1].moe.n_experts = E;
  blocks[1].moe.top_k = 2;
  blocks[1].moe.gating = 1;
  blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
  blocks[1].moe.gate_up = 2;
  blocks[1].moe.down = 3;
  blocks[1].moe.router = 4;
  blocks[1].moe.router_bias = -1;
  blocks[1].moe.gate = blocks[1].moe.up = -1;
  blocks[1].moe.gate_b = blocks[1].moe.up_b = blocks[1].moe.down_b = blocks[1].moe.router_logit_b = -1;
  blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
  blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};
  flyx_model_desc d{};
  d.vocab = V;
  d.hidden = H;
  d.weights = weights;
  d.n_weights = 5;
  d.blocks = blocks;
  d.n_blocks = 3;

  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_open_options oo{};
  oo.options = "head_cert=0,expert_path=mapped";
  oo.max_ctx = 64;
  oo.gpu_experts_plus_one = flyx_encode_cap(2);
  flyx_bmodel* m = nullptr;
  require(api->open(&d, &oo, &m) == 0 && m != nullptr, "Blocking4: open mapped MoE model");
  flyx_opened_placement placed{};
  require(api->opened_placement(m, &placed) == 0 && placed.cold_path == FLYX_OBSERVED_COLD_GPU_READS_RAM,
          "Blocking4: opened_placement reports mapped cold path");
  int host_copies = 0;
  int dev_only = 0;
  for (int e = 0; e < E; ++e) {
    const int hc = api->expert_host_copy(m, 0, e);
    require(hc == 0 || hc == 1, "Blocking4: expert_host_copy returns exact per-expert bool (0 or 1)");
    if (hc == 1) ++host_copies;
    else ++dev_only;
  }
  require(api->expert_host_copy(m, 0, E) < 0 && api->expert_host_copy(m, 5, 0) < 0,
          "Blocking4: out-of-range layer/expert returns -1");
  require(placed.gpu_experts_per_layer == dev_only && dev_only > 0 && host_copies > 0,
          ("Blocking4: gpu_experts_per_layer (" + std::to_string(placed.gpu_experts_per_layer) +
           ") matches bound resident experts (" + std::to_string(dev_only) + "), host=" + std::to_string(host_copies))
              .c_str());

  flyx_node pnodes[3]{
      {FLYX_NODE_RUN, 0, 0, 0},
      {FLYX_NODE_RUN, 1, 0, 0},
      {FLYX_NODE_RUN, 2, 1, 0},
  };
  flyx_program pprog{};
  pprog.phase = FLYX_PHASE_PREFILL;
  pprog.max_rows = 4;
  pprog.n_nodes = 3;
  pprog.nodes = pnodes;
  pprog.cold_path = FLYX_PROGRAM_COLD_GPU_READS_RAM;
  pprog.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  flyx_plan* pplan = nullptr;
  require(api->lower(m, &pprog, &pplan) == 0, "Blocking4: lower MoE prefill plan");
  flyx_seq* seq = nullptr;
  require(api->seq_new(m, 64, &seq) == 0, "Blocking4: create seq");
  const int32_t toks[2] = {1, 2};
  require(api->prefill(pplan, seq, toks, 2, nullptr) == 0, "Blocking4: run prefill");
  uint64_t distinct = 0, cold_rows = 0;
  uint64_t per_exp[E]{};
  require(api->router_hits(m, 0, &distinct, &cold_rows, per_exp, E) == 0,
          "Blocking4: router_hits succeeds on mapped MoE layer");
  uint64_t sum_hits = 0;
  for (int e = 0; e < E; ++e) sum_hits += per_exp[e];
  require(sum_hits == uint64_t(2 * blocks[1].moe.top_k),
          ("Blocking4: router_hits recorded all 2*top_k selections (got " + std::to_string(sum_hits) + ")").c_str());
  api->seq_free(seq);
  api->plan_free(pplan);
  api->close(m);
}

void mapped_prefill_through_cold_executor() {
  if (!expert_pages_supported()) return;
  constexpr int H = 1024, I = 2048, E = 4, V = 16;
  const size_t gu_row = size_t(H) / 64 * 36;
  const size_t dn_row = size_t(I) / 64 * 36;
  std::vector<uint8_t> gu_data(size_t(E) * (2 * I) * gu_row, 0);
  std::vector<uint8_t> dn_data(size_t(E) * H * dn_row, 0);
  std::vector<uint16_t> rt_data(size_t(E) * H, 0);
  std::vector<uint16_t> tok_data(size_t(V) * H, 0);
  std::vector<float> norm_data(H, 1.f);
  flyx_tensor_view views[] = {
      {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
      {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
      {"gate_up", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, gu_data.data(), gu_data.size()},
      {"down", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn_data.data(), dn_data.size()},
      {"router", FLYX_DT_BF16, 2, {E, H}, rt_data.data(), rt_data.size() * 2},
  };
  flyx_weight weights[] = {{&views[0]}, {&views[1]}, {&views[2]}, {&views[3]}, {&views[4]}};
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  blocks[1].moe.hidden = H;
  blocks[1].moe.inter = I;
  blocks[1].moe.n_experts = E;
  blocks[1].moe.top_k = 2;
  blocks[1].moe.gating = 1;
  blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
  blocks[1].moe.gate_up = 2;
  blocks[1].moe.down = 3;
  blocks[1].moe.router = 4;
  blocks[1].moe.router_bias = -1;
  blocks[1].moe.gate = blocks[1].moe.up = -1;
  blocks[1].moe.gate_b = blocks[1].moe.up_b = blocks[1].moe.down_b = blocks[1].moe.router_logit_b = -1;
  blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
  blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};
  flyx_model_desc d{};
  d.vocab = V;
  d.hidden = H;
  d.weights = weights;
  d.n_weights = 5;
  d.blocks = blocks;
  d.n_blocks = 3;

  const flyx_backend_api* api = flyx_backend_get_api();
  // (1) Mapped prefill (expert_prefill_min=2) flows through ColdWorkExecutor and explicitly rejects ColdExpertPath::cpu.
  {
    flyx_open_options oo{};
    oo.options = "head_cert=0,expert_path=mapped,expert_prefill_min=2";
    oo.max_ctx = 64;
    oo.gpu_experts_plus_one = flyx_encode_cap(2);
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &oo, &m) == 0 && m != nullptr, "mapped_prefill_through_cold_executor: open mapped model");
    const MoeBlock* moe = &std::get<MoeBlock>(m->blocks.at(1));
    require(moe->mapped && moe->mapped->stage_min_rows == 2 && m->offload,
            "mapped_prefill_through_cold_executor: mapped stage_min_rows == 2");
    const ColdWorkPlan mp_plan =
        m->offload->cold_executor().plan_work(ColdWorkItem{CpuWorkKind::cold_expert, moe, 2, true});
    require(mp_plan.supported && mp_plan.read_mapped_pages && mp_plan.stage_mapped_prefill,
            "mapped_prefill_through_cold_executor: ColdWorkExecutor enables stage_mapped_prefill");
    flyx_node pnodes[3]{{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 1, 0}};
    flyx_program pprog{};
    pprog.phase = FLYX_PHASE_PREFILL;
    pprog.max_rows = 4;
    pprog.n_nodes = 3;
    pprog.nodes = pnodes;
    pprog.cold_path = FLYX_PROGRAM_COLD_GPU_READS_RAM;
    pprog.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    flyx_plan* pplan = nullptr;
    require(api->lower(m, &pprog, &pplan) == 0, "mapped_prefill_through_cold_executor: lower prefill plan");
    flyx_seq* seq = nullptr;
    require(api->seq_new(m, 64, &seq) == 0, "mapped_prefill_through_cold_executor: create seq");
    const int32_t toks[2] = {1, 2};
    require(api->prefill(pplan, seq, toks, 2, nullptr) == 0,
            "mapped_prefill_through_cold_executor: mapped_prefill executes cleanly via ColdWorkExecutor");
    // Overriding the layer policy to ColdExpertPath::cpu must be explicitly rejected (never silently run mapped_prefill).
    m->offload->cold_executor().set_layer_policy(moe, {ColdExpertPath::cpu, 255});
    require(api->prefill(pplan, seq, toks, 2, nullptr) != 0 &&
                std::string(api->last_error()).find("cold_work_executor") != std::string::npos,
            "mapped_prefill_through_cold_executor: rejects unsupported cpu policy on mapped prefill");
    api->seq_free(seq);
    api->plan_free(pplan);
    api->close(m);
  }
  // (2) CPU cold path refuses unsupported mapped policy explicitly instead of falling through to generic GPU GEMM.
  {
    flyx_open_options oo{};
    oo.options = "head_cert=0,expert_path=cpu,expert_prefill_min=0";
    oo.max_ctx = 64;
    oo.gpu_experts_plus_one = flyx_encode_cap(0);
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &oo, &m) == 0 && m != nullptr, "mapped_prefill_through_cold_executor: open cpu model");
    const MoeBlock* moe = &std::get<MoeBlock>(m->blocks.at(1));
    require(moe->cold_gu && m->offload, "mapped_prefill_through_cold_executor: cpu cold_gu bound");
    flyx_node pnodes[3]{{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 1, 0}};
    flyx_program pprog{};
    pprog.phase = FLYX_PHASE_PREFILL;
    pprog.max_rows = 4;
    pprog.n_nodes = 3;
    pprog.nodes = pnodes;
    pprog.cold_path = FLYX_PROGRAM_COLD_CPU;
    pprog.order = FLYX_PROGRAM_ORDER_PASS_BY_PASS;
    flyx_plan* pplan = nullptr;
    require(api->lower(m, &pprog, &pplan) == 0, "mapped_prefill_through_cold_executor: lower cpu prefill plan");
    flyx_seq* seq = nullptr;
    require(api->seq_new(m, 64, &seq) == 0, "mapped_prefill_through_cold_executor: create cpu seq");
    const int32_t toks[2] = {1, 2};
    m->offload->cold_executor().set_layer_policy(moe, {ColdExpertPath::gpu_reads_ram, 0});
    require(api->prefill(pplan, seq, toks, 2, nullptr) != 0 &&
                std::string(api->last_error()).find("cold_work_executor") != std::string::npos,
            "mapped_prefill_through_cold_executor: rejects unsupported mapped policy on cpu cold layer");
    api->seq_free(seq);
    api->plan_free(pplan);
    api->close(m);
  }
}
}  // namespace

void test_device_room(size_t) {
  ++room_calls;
  if (refuse_room) throw OutOfDeviceMemory("injected device reservation refusal");
  if (room_error) throw std::runtime_error("injected device reservation error");
}

size_t test_device_spare(size_t spare) { return spare; }

cudaError_t test_cuda_malloc(void** ptr, size_t bytes) {
  return allocation_error == cudaSuccess ? cudaMalloc(ptr, bytes) : allocation_error;
}

cudaError_t test_cuda_stream_create(cudaStream_t* out, unsigned flags, int priority, bool with_priority) {
  ++stream_calls;
  if (stream_fail_at > 0 && stream_calls == stream_fail_at) return stream_error;
  return with_priority ? cudaStreamCreateWithPriority(out, flags, priority) : cudaStreamCreateWithFlags(out, flags);
}

cudaError_t test_cuda_event_create(cudaEvent_t* out, unsigned flags) {
  ++event_calls;
  if (event_fail_at > 0 && event_calls == event_fail_at) return event_error;
  return cudaEventCreateWithFlags(out, flags);
}

cudaError_t test_cuda_host_alloc(void** out, size_t bytes, unsigned flags) {
  ++host_alloc_calls;
  if (host_alloc_fail_at > 0 && host_alloc_calls == host_alloc_fail_at) {
    if (host_alloc_partial && cudaHostAlloc(out, bytes, flags) == cudaSuccess) host_alloc_left = *out;
    leave_last_error();
    return host_alloc_error;
  }
  return cudaHostAlloc(out, bytes, flags);
}

cudaError_t test_cuda_host_register(void* p, size_t bytes, unsigned flags) {
  ++register_calls;
  if (register_calls >= register_fail_from && register_calls < register_fail_from + register_fail_count) {
    register_refused.push_back(p);
    leave_last_error();
    return register_error;
  }
  const cudaError_t e = cudaHostRegister(p, bytes, flags);
  if (e == cudaSuccess) registered = p;
  return e;
}

cudaError_t test_cuda_mem_get_info(size_t* free, size_t* total) {
  if (mem_info_refusals > 0) {
    --mem_info_refusals;
    leave_last_error();
    return cudaPeekAtLastError();
  }
  return cudaMemGetInfo(free, total);
}

cudaError_t test_cuda_registered_at_host_address(int* yes, int device) {
  if (registered_at_host_forced >= 0) return *yes = registered_at_host_forced, cudaSuccess;
  return cudaDeviceGetAttribute(yes, cudaDevAttrCanUseHostPointerForRegisteredMem, device);
}

cudaError_t test_cuda_host_device_pointer(void** out, void* p) {
  ++device_pointer_calls;
  const cudaError_t e = cudaHostGetDevicePointer(out, p, 0);
  if (e == cudaSuccess && device_pointer_moved) *out = static_cast<unsigned char*>(*out) + (64u << 10);
  return e;
}
void decode_once_workspace_conditional() {
  // Conditional prefill workspace sizing: 0 extra bytes on defaults (-1), decode widths, or narrow prefills
  // below any tuned crossover; exact staging bytes added only when a tuned decode-once matrix activates.
  BackendOptions bo;
  bo.kernels.tuning = -1;  // defaults: no decode-once entries
  flyx_bmodel m_def(bo);
  m_def.hidden = 5120;
  MlpBlock mlp;
  mlp.hidden = 5120;
  mlp.inter = 17408;
  mlp.w_gu.blk.push_back(BlockMat{reinterpret_cast<const uint8_t*>(0x1000), nullptr, FLYX_DT_GGML_IQ3_XXS, 34816, true});
  mlp.w_down.blk.push_back(BlockMat{reinterpret_cast<const uint8_t*>(0x1000), nullptr, FLYX_DT_GGML_IQ3_XXS, 5120, true});
  m_def.blocks.emplace_back(mlp);
  m_def.need = row_needs(&m_def);

  const int sku = gemm_tuning_named("rtx5070ti");
  if (sku >= 0) {
    const int min_gu = gemm_blocks_decode_once_min_rows(sku, FLYX_DT_GGML_IQ3_XXS, 34816, 5120);
    if (min_gu < INT_MAX) {
      BackendOptions bo_sku = bo;
      bo_sku.kernels.tuning = sku;
      flyx_bmodel m_sku(bo_sku);
      m_sku.hidden = m_def.hidden;
      m_sku.blocks = m_def.blocks;
      m_sku.need = row_needs(&m_sku);
      // Below switch: identical bytes to defaults (0 extra staging bytes).
      const int below = std::max(17, min_gu - 1);
      require(prefill_rows_bytes(&m_sku, below) == prefill_rows_bytes(&m_def, below),
              "prefill workspace adds 0 extra bytes below decode-once crossover");
      // At switch: grows by the exact decode-once staging buffer (~191.25 MiB rounded to VMM granularity).
      const size_t expected_stage = gemm_blocks_decode_once_codes_bytes(FLYX_DT_GGML_IQ3_XXS, 34816, 5120) +
                                    gemm_blocks_decode_once_scales_bytes(FLYX_DT_GGML_IQ3_XXS, 34816, 5120);
      const size_t diff = prefill_rows_bytes(&m_sku, min_gu) - prefill_rows_bytes(&m_def, min_gu);
      require(diff >= expected_stage && diff <= expected_stage + 4 * 1024 * 1024,
              "prefill workspace bills exact decode-once staging buffer once width >= min_rows");
    }
  }
}

// Capture-only scratch sequences (count_round_graphs) are destroyed with plain delete (bypassing seq_free)
// and must never register in flyx_bmodel::active_seqs, otherwise drain_model_weight_streams dereferences a
// dangling flyx_seq* and passes a destroyed cudaStream_t to cudaStreamSynchronize.
void capture_only_seq_not_in_active_seqs() {
  flyx_bmodel m;
  m.hidden = m.vocab = m.need.k_max = 64;
  flyx_seq* cap = nullptr;
  require(seq_new_capture(&m, 64, &cap) == 0 && cap != nullptr, "seq_new_capture succeeds");
  require(cap->capture_only, "seq_new_capture marks sequence capture_only");
  {
    std::lock_guard<std::mutex> lock(m.active_seqs_mu);
    require(m.active_seqs.empty(), "capture_only sequence must not be registered in active_seqs");
  }
  delete cap;  // exact destruction path used by count_round_graphs
  {
    std::lock_guard<std::mutex> lock(m.active_seqs_mu);
    require(m.active_seqs.empty(), "active_seqs stays empty after deleting capture_only sequence");
  }
  flyx_seq* live = nullptr;
  require(seq_new(&m, 64, &live) == 0 && live != nullptr, "regular seq_new succeeds");
  {
    std::lock_guard<std::mutex> lock(m.active_seqs_mu);
    require(m.active_seqs.size() == 1 && m.active_seqs[0] == live,
            "regular sequence is registered in active_seqs");
  }
  seq_free(live);
  {
    std::lock_guard<std::mutex> lock(m.active_seqs_mu);
    require(m.active_seqs.empty(), "seq_free removes regular sequence from active_seqs");
  }
}

}  // namespace flyx::cuda

int main(int argc, char** argv) {
  using namespace flyx::cuda;
  try {
    if (argc > 2 && std::string(argv[1]) == "module-loading" && std::string(argv[2]) == "late")
      return module_loading_late_main();
    if (argc > 1 && std::string(argv[1]) == "module-loading") return module_loading_main(argc > 2);
    if ((argc == 3 || argc == 4 || argc == 6) && std::string_view(argv[1]) == "whole-layer-moves") {
      std::setvbuf(stdout, nullptr, _IONBF, 0);
      whole_layer_moves(argv[2], argc >= 4 ? argv[3] : nullptr,
                        argc == 6 ? std::stoi(argv[4]) : -1, argc == 6 ? std::stoi(argv[5]) : -1);
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "decode-once") {
      decode_once_workspace_conditional();
      std::printf("cuda_loader_test decode-once: ok\n");
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "sticky") return sticky_main();
    if (argc > 1 && std::string(argv[1]) == "probe-refused") return probe_refused_main();
    if (argc > 1 && std::string(argv[1]) == "probe-retry") return probe_retry_main();
    if (argc == 4 && std::string_view(argv[1]) == "prefill-32768") {
      prefill_32768(argv[2], std::stoi(argv[3]));
      return 0;
    }
    if (argc == 3 && std::string(argv[1]) == "host-arena-hosted") {
      host_arena_hosted(argv[2]);
      std::printf("cuda_loader_test host-arena-hosted: ok\n");
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "resource-retry") {
      resource_oom_and_retry();
      std::printf("cuda_loader_test resource-retry: ok\n");
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "drafter-oom") {
      drafter_oom_names_drafter();
      std::printf("cuda_loader_test drafter-oom: ok\n");
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "pinned-commit") {
      pinned_commit_bound();
      std::printf("cuda_loader_test pinned-commit: ok\n");
      return 0;
    }
    if (argc > 1 && std::string_view(argv[1]) == "prefill-quote") {
      prefill_quote_dry_sizing();
      decode_once_quote_dry_sizing();
      decode_once_estimate_quote();
      lora_decode_once_estimate_quote();
      stack_runs();
      std::printf("cuda_loader_test prefill-quote: ok\n");
      return 0;
    }
    if (argc > 1 && (std::string_view(argv[1]) == "stream-hc" || std::string_view(argv[1]) == "stream-indexer")) {
      qwen4_stream_estimate(std::string_view(argv[1]) == "stream-hc");
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "cpu-profile-plans") {
      cpu_profile_estimate_parity(true);
      return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "official-moe-plan" && std::string(argv[3]) != "gpu-hold") {
      official_moe_plan(argv[2], argv[3]);
      return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "official-moe-plan") {
      official_moe_plan(argv[2], argv[3]);
      return 0;
    }
    {
      flyx_device_info dev{};
      cudaDeviceProp prop{};
      CK(cudaGetDeviceProperties(&prop, 0));
      require(flyx_backend_get_api()->probe(&dev) == 0 &&
                  dev.max_prefill_rows == std::min(prop.maxGridSize[1], prop.maxGridSize[2]),
              "CUDA probe derives its prefill ceiling from grid dimensions");
    }
    if (argc > 1 && std::string_view(argv[1]) == "backend-abilities") {
      backend_abilities_report();
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "cpu-profile") {
      cpu_profile_estimate_parity();
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "slab-refused") {
      prefill_slab_zero_refused();
      std::printf("cuda_loader_test slab-refused: ok\n");
      return 0;
    }
    if (argc == 3 && std::string_view(argv[1]) == "stream-qwen4") {
      qwen4_stream_binding(argv[2]);
      return 0;
    }
    if (argc == 3 && std::string_view(argv[1]) == "qsa-free") {
      qsa_free_refused(argv[2]);
      return 0;
    }
    backend_abilities_report();
    expert_page_refusals();
    vision_estimates();
    vision_session_estimates();
    token_table_estimates();
    companion_estimates();
    route_budget_and_ticket();
    dense_stream_before_cpu_path();
    kv_estimates();
    copy_layout();
    assistant_estimates();
    expert_estimates();
    cold_archive_bounce();
    router_f32_estimates();
    biased_expert_estimates();
    cold_planes_drop_copy();
    ple_beside_offload();
    ple_beside_host_embedding();
    layer_estimates();
    unstreamed_descriptions();
    resident_only_experts();
    new_kinds_in_descriptor_checks();
    mlp_body_stages();
    new_kinds_session_estimates();
    staging_rollover();
    expert_staging();
    mxfp4_pass_limits();
    wide_prefill_rules();
    bf16_pass_rules();
    q8_0_pass_rules();
    mxfp4_pass_needs();
    moe_stage_views();
    residual_query_extent();
    scratch_planes();
    scratch_group_room();
    tuning_ahead_blocks();
    tuning_resolved();
    tuning_attn_far();
    tuning_unlisted_device();
    drafter_dimensions();
    clustered_assistant_head();
    fp8_cache_shapes();
    sparse_attention_head_dim();
    post_norm_adapters();
    mtp_layer_stages();
    dv_canvas_stages();
    drafters_beside_scaled_embedding();
    batched_attention();
    staging_width();
    staging_file_ranges();
    decode_once_workspace_conditional();
    decode_once_quote_dry_sizing();
    decode_once_estimate_quote();
    lora_decode_once_estimate_quote();
    stack_runs();
    certified_head_capability();
    trimmable_and_granularity();
    strata_scratch_rows();
    copy_chunk_plans();
    copy_ring_shapes();
    copy_ring_auto();
    graph_room_hosted();
    estimate_load_wide_rows();
    graph_host_copies();
    mapped_plane_alignment();
    single_row_bank_and_gather();
    oom_paths();
    resource_oom_and_retry();
    memory_figures();
    pieces_and_alias();
    arena_packing();
    hybrid_share_accounting();
    generic_expert_prior();
    mapped_expert_biases(false);
    mapped_expert_biases(true);
    page_move_faults();
    refused_page_moves();
    round_planes_placement();
    explicit_pinned_cap_sessions();
    pinned_commit_bound();
    quantized_bytes(DraftQuant::kQ8);
    quantized_bytes(DraftQuant::kNvfp4);
    packed_drafter(false);
    packed_drafter(true);
    tuning_loop_gate();
    assistant_head_copy();
    held_labels();
    env_aliases();
    plan_facts_static_key_and_cache();
    plan_apply_validation();
    prefill_slab_reclaim_on_close();
    resolve_expert_path_guards();
    separate_gate_up_cpu_offload();
    separate_gate_up_cold_visit();
    ddr_handoff_bounded_cancel();
    probe_worker_exception_handling();
    probe_fatal_cuda_error_routing();
    probe_out_of_memory();
    host_commit_guard_all_formats_and_profiled_auto();
    estimate_cold_path_and_fallback_routes();
    ticket_handoff_probe_eligibility();
    probe_capability_failure_and_incomplete_disk_record();
    hybrid_plan_scratch_bill_matches_pool();
    per_cache_nonuniform_kv();
    explicit_program_order_overrides_option();
    mapped_observation_and_router_hits();
    mapped_prefill_through_cold_executor();
    capture_only_seq_not_in_active_seqs();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
