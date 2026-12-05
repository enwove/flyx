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
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/ddr_envelope.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_placement.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/host_handoff.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "core/modelfile/readers.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/speculation/calibrate.h"
#include "ops/dtype/ggml.h"
#include "models/model.h"
#include "models/qwen4exp/qwen4exp.h"

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

namespace flyx::cuda {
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
  if (!ok) throw std::runtime_error(std::string(what) + ": " + g_error);
}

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
    const size_t held = m.loan_prefill_bytes.load();
    require(rc == 0 && tmp && tmp->loan_pieces && tmp->loan_bytes == held && held % vmm_granularity() == 0 &&
                m.prefill_rows <= 32,
            "a temporary plan's buffers in device pieces, one allocation refused");
    if (tmp) plan_free(tmp);
    require(m.loan_prefill_bytes.load() == 0, "a temporary plan's pieces freed with it");
  }

  // The pass cap, 16,384 rows (kMaxPrefillRows): a prefill loan's widest pass on real checkpoints was 13,312 rows.  A
  // temporary plan of the cap lowers; one row more is refused, shared or temporary.
  {
    flyx_program at_cap = prefill;
    at_cap.max_rows = 16384;
    at_cap.temporary = 1;
    flyx_plan* p = nullptr;
    require(lower(&m, &at_cap, &p) == 0 && p, "a temporary plan of 16,384 rows lowers");
    plan_free(p);
    flyx_program over = prefill;
    over.max_rows = 16385;
    for (const int temporary : {0, 1}) {
      over.temporary = temporary;
      p = nullptr;
      const int rc = lower(&m, &over, &p);
      if (p) plan_free(p);
      require(rc != 0 && !p && g_error.find("take 16384 at most") != std::string::npos,
              "a prefill pass of 16,385 rows refused at lowering, naming the cap (#124's message)");
    }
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
  api->close(on);
  if (!active) {
    std::printf("  skip hybrid_share_accounting: host reads on expert pages not supported\n");
    return;
  }
  require(pinned_on == pinned_off + kHybridSlots && host_on == host_off + kHybridSlots,
          "start_hybrid accounts the kHybridSlots share table in pinned_bytes and host_bytes");
}

void hybrid_arm_snapshot_consistency() {
  // Untuned pool reports default share 255 for all slots.
  HybridPool pool(1, CpuIsa::scalar);
  const auto untuned = pool.arm_snapshot(1);
  require(!HybridPool::plain_arm(untuned.revision) && !HybridPool::down_arm(untuned.revision) &&
              untuned.share(0) == 255 && untuned.share(-1) == 255 && untuned.share(kHybridSlots) == 255,
          "hybrid_arm_snapshot_consistency: untuned pool returns default share 255");

  std::array<uint8_t, kHybridSlots> shares{};
  pool.tune(shares.data(), /*start=*/0, /*ceiling=*/255, /*per_token=*/false, /*spin_first=*/false,
            /*whole_pair=*/false, /*both_modes=*/true);
  std::atomic<int> phase{0};
  std::atomic<bool> done{false};
  std::atomic<bool> writer_ok{true};
  std::thread writer([&] {
    auto do_restart = [&](bool whole) -> bool {
      if (!pool.restart(whole ? 255 : 0, 255, whole ? 2 : 1)) {
        writer_ok.store(false, std::memory_order_release);
        return false;
      }
      return true;
    };
    // Deterministic two-way handshake guaranteeing both mode 1 and mode 2 are observed before the concurrent stress
    // loop, followed by unthrottled concurrent restarts to exercise lock-protected tearing prevention.
    if (do_restart(false)) {
      phase.store(1, std::memory_order_release);
      while (phase.load(std::memory_order_acquire) < 2) std::this_thread::yield();
      if (do_restart(true)) {
        phase.store(3, std::memory_order_release);
        while (phase.load(std::memory_order_acquire) < 4) std::this_thread::yield();
        for (int i = 0; i < 2000; ++i) {
          if (!do_restart((i & 1) != 0)) break;
        }
      }
    }
    phase.store(5, std::memory_order_release);
    done.store(true, std::memory_order_release);
  });
  bool reader_ok = true;
  bool saw_mode1 = false, saw_mode2 = false;
  auto check_snap = [&](const HybridPool::ArmSnapshot& snap) {
    const bool whole = HybridPool::down_arm(snap.revision);
    const int expected = whole ? 255 : 0;
    if (whole) saw_mode2 = true;
    else saw_mode1 = true;
    for (int slot = 0; slot < kHybridSlots; slot += 2) {
      if (snap.share(slot) != expected) reader_ok = false;
    }
  };
  while (phase.load(std::memory_order_acquire) < 1) std::this_thread::yield();
  if (phase.load(std::memory_order_acquire) == 1) {
    check_snap(pool.arm_snapshot(1));
    phase.store(2, std::memory_order_release);
    while (phase.load(std::memory_order_acquire) < 3) std::this_thread::yield();
    if (phase.load(std::memory_order_acquire) == 3) {
      check_snap(pool.arm_snapshot(1));
      phase.store(4, std::memory_order_release);
    }
  }
  int reads = 0;
  while (!done.load(std::memory_order_acquire) || reads < 64) {
    check_snap(pool.arm_snapshot(1));
    ++reads;
  }
  writer.join();
  require(writer_ok.load(std::memory_order_acquire),
          "hybrid_arm_snapshot_consistency: restart toggles mode and shares together");
  require(reader_ok,
          "hybrid_arm_snapshot_consistency: arm revision and share table never tear across concurrent restart()");
  require(reads >= 64 && saw_mode1 && saw_mode2,
          "hybrid_arm_snapshot_consistency: observed both mode 1 and mode 2 synchronized snapshots");

  // Fixed-mode HybridPool::modes() reads the published atomic revision (down_mode(1)) safely alongside concurrent
  // set_mode() / restart() calls without racing on down_mode_[0] or deadlocking restart()'s own modes() check.
  HybridPool fixed_pool(1, CpuIsa::scalar);
  std::array<uint8_t, kHybridSlots> fixed_shares{};
  fixed_pool.tune(fixed_shares.data(), /*start=*/0, /*ceiling=*/255, /*per_token=*/false, /*spin_first=*/false,
                  /*whole_pair=*/false, /*both_modes=*/false);
  require(fixed_pool.modes() == (1 << 1), "hybrid_modes_concurrency: fixed gate|up pool starts in mode 1");
  require(!fixed_pool.restart(0, 255, 2), "hybrid_modes_concurrency: restart rejects unsupported mode 2 in mode 1");
  std::atomic<bool> fixed_done{false};
  std::atomic<bool> fixed_writer_ok{true};
  std::thread fixed_writer([&] {
    for (int i = 0; i < 2000; ++i) {
      const bool whole = (i & 1) != 0;
      fixed_pool.set_mode(1, whole);
      if (!fixed_pool.restart(whole ? 255 : 0, 255, whole ? 2 : 1)) {
        fixed_writer_ok.store(false, std::memory_order_release);
        break;
      }
    }
    fixed_done.store(true, std::memory_order_release);
  });
  int fixed_reads = 0;
  bool fixed_mask_ok = true;
  while (!fixed_done.load(std::memory_order_acquire) || fixed_reads < 64) {
    const int m = fixed_pool.modes();
    if (m != (1 << 1) && m != (1 << 2)) fixed_mask_ok = false;
    ++fixed_reads;
  }
  fixed_writer.join();
  require(fixed_writer_ok.load(std::memory_order_acquire) && fixed_mask_ok && fixed_reads >= 64,
          "hybrid_modes_concurrency: fixed-mode modes() stays valid across concurrent set_mode()/restart()");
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
    require(api->lower(m, &wide, &tmp) == 0 && tmp && tmp->loan_pieces, "a loan's temporary plan lowers");
    const auto& ws = tmp->loan_pieces->handles;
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

    // With a prior concentrating weight on slot r_full_scale (down on host, gate/up payload + scales on device)
    // and slot r_full_scale + 1 (down + gate/up payload on host, scales on device), mapped_cold_bytes_per_token
    // must bill only the overlapping host-page bytes — excluding 100%-resident scale planes and device-resident
    // payload planes of partially-cold slots.
    if (r_full_scale + 1 < E) {
      std::array<uint16_t, E> split_prior{};
      for (size_t e = 0; e < r_full_scale; ++e) split_prior[e] = 1000;
      split_prior[r_full_scale] = 500;
      split_prior[r_full_scale + 1] = 500;
      const uint16_t* saved_prior = mb.expert_prior;
      mb.expert_prior = split_prior.data();
      const auto split_dir = std::filesystem::temp_directory_path() / "flyx-loader-test-split-host-bytes";
      std::error_code sec;
      std::filesystem::remove_all(split_dir, sec);
      const std::string split_opt = "head_cert=0,blocks=packed,embed=gpu,expert_profile=" + split_dir.string();
      flyx_open_options sopts{};
      sopts.options = split_opt.c_str();
      sopts.gpu_experts_plus_one = flyx_encode_cap(int(hot_full_scale));
      flyx_bmodel* sm = nullptr;
      require(api->open(&d, &sopts, &sm) == 0 && sm != nullptr, "open split-plane host-bytes model");
      flyx_memory_info mi{};
      require(api->memory(sm, &mi) == 0, "memory() succeeds on split-plane model");
      auto host_overlap = [&](size_t slot, size_t stride, size_t dev_pages, size_t total_pages) {
        const size_t begin = slot * stride, end = begin + stride;
        size_t b = 0;
        for (size_t p = begin / gran; p < total_pages && p * gran < end; ++p)
          if (p >= dev_pages) b += std::min(end, (p + 1) * gran) - std::max(begin, p * gran);
        return b;
      };
      const size_t gu_stride = size_t(I) * (H / 64) * 32;
      const size_t gu_pages = (size_t(E) * gu_stride + gran - 1) / gran;
      const size_t down_dev = mapped_plane_device_pages(down_pages, max_stride, E, r_full_scale, gran);
      const size_t gu_dev = mapped_plane_device_pages(gu_pages, gu_stride, E, r_full_scale, gran);
      const auto slot_hb = [&](size_t s) {
        return host_overlap(s, max_stride, down_dev, down_pages) + 2 * host_overlap(s, gu_stride, gu_dev, gu_pages);
      };
      const double total_score = double(r_full_scale) * 1000.0 + 1000.0;
      const double exact_bytes = double(mb.top_k) *
                                 (500.0 * double(slot_hb(r_full_scale)) + 500.0 * double(slot_hb(r_full_scale + 1))) /
                                 total_score;
      const double naive_all_planes =
          double(mb.top_k) * (1000.0 / total_score) * double(payload_bytes + 2 * scale_stride);
      require(mi.mapped_cold_bytes_per_token > 0.0 && exact_bytes < naive_all_planes &&
                  std::abs(mi.mapped_cold_bytes_per_token - exact_bytes) < 1.0,
              "mapped_cold_bytes_per_token bills only host-page bytes (excluding resident scales and device payload planes)");
      api->close(sm);
      mb.expert_prior = saved_prior;
      std::filesystem::remove_all(split_dir, sec);
    }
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
    moe_gate_up(x_d, K, full, ids_d, 1, top_k, I, K, 0.f, 0.f, fuse_act, ref_gu, ld, &sc, L);
    moe_bank_gate_up(x_d, K, lo_m, ids_d, 1, top_k, I, K, 0.f, 0.f, fuse_act, bank_gu, ld, &sc, L, false, nullptr, lo);
    moe_bank_gate_up(x_d, K, hi_m, ids_d, 1, top_k, I, K, 0.f, 0.f, fuse_act, bank_gu, ld, &sc, L, false, nullptr, hi);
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
  require(estimate_load(&d, &opts, 0, 0, &cold) == 0 && cold.cold_path == int32_t(ExpertPath::cpu),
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
// another slab's memory.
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
  require(kernel_limits(desc, &why), "largest padded DSpine tap row");
  ++desc.hidden;
  require(!kernel_limits(desc, &why), "DSpine tap padding would overflow");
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
  require(wddm_budget_reserve(1200 * mb, 1800 * mb, 900 * mb, 256 * mb) == 556 * mb &&
              wddm_budget_reserve(1200 * mb, 2400 * mb, 900 * mb, 256 * mb) == 256 * mb &&
              wddm_budget_reserve(1200 * mb, 0, 900 * mb, 256 * mb) == 256 * mb &&
              wddm_budget_reserve(1200 * mb, 900 * mb, 1000 * mb, 256 * mb) == 1200 * mb,
          "WDDM's local budget holds back unbudgeted free memory, with no change where the budget is unavailable");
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

// Pre-open round-graph room (estimate_graph_room) scales with graph_prices(cc), drafter rounds, looped KV visits, and
// batch share, populates estimate_load::graph_room_bytes without mutating session_bytes or min_runtime_bytes, and
// graph_keep omits adaptive/tree plans from the batch-graph share (regions/batch.cpp never runs them in batches).
void graph_room_estimate_and_keep() {
  std::vector<flyx_block> blocks;
  flyx_block emb{};
  emb.kind = FLYX_BLOCK_EMBED;
  blocks.push_back(emb);
  for (int i = 0; i < 4; ++i) {
    flyx_block a{};
    a.kind = FLYX_BLOCK_ATTN;
    blocks.push_back(a);
    flyx_block moe{};
    moe.kind = FLYX_BLOCK_MOE;
    blocks.push_back(moe);
  }
  flyx_block head{};
  head.kind = FLYX_BLOCK_HEAD;
  blocks.push_back(head);
  flyx_state kv{};
  kv.kind = FLYX_STATE_KV;
  kv.layers = 4;
  kv.n_kv = 4;
  kv.head_dim = 64;

  flyx_model_desc desc{};
  desc.n_blocks = int32_t(blocks.size());
  desc.blocks = blocks.data();
  desc.n_states = 1;
  desc.states = &kv;

  BackendOptions bo;
  bo.graphs = false;
  require(estimate_graph_room(desc, bo, 120, false, true) == 0, "graphs=0 estimates zero graph room");
  bo.graphs = true;
  bo.profile = true;
  require(estimate_graph_room(desc, bo, 120, false, true) == 0, "profile=1 estimates zero graph room");
  bo.profile = false;

  const uint64_t plain_120 = estimate_graph_room(desc, bo, 120, false, true);
  const uint64_t plain_86 = estimate_graph_room(desc, bo, 86, false, true);
  const uint64_t plain_nobatch = estimate_graph_room(desc, bo, 120, false, false);
  const uint64_t plain_mapped = estimate_graph_room(desc, bo, 120, true, true);
  const uint64_t plain_no_lk = estimate_graph_room(desc, bo, 120, true, true, -1);
  const uint64_t plain_lk1 = estimate_graph_room(desc, bo, 120, true, true, 1);
  const uint64_t plain_lk3 = estimate_graph_room(desc, bo, 120, true, true, 3);
  require(plain_120 > 0 && plain_86 > 2 * plain_120, "sm_86 graph room scales above 2x sm_120 via graph_prices(cc)");
  require(plain_nobatch < plain_120, "disabling batching reduces estimated graph room");
  require(plain_mapped > plain_120, "mapped experts add kernel/fork nodes to estimated graph room");
  require(plain_no_lk > 0 && plain_no_lk < plain_lk1 && plain_lk1 < plain_lk3 && plain_lk3 == plain_mapped,
          "lookup_plans monotonically scales estimated graph room (-1 < 1 < 3 == default)");

  // Looped architecture: 2x KV visits over the same physical attention blocks increases estimated graph room.
  kv.layers = 8;
  const uint64_t looped_120 = estimate_graph_room(desc, bo, 120, false, true);
  require(looped_120 > plain_120, "looped KV visits scale estimated graph room");
  kv.layers = 4;

  // Adding a DSpark drafter increases estimated graph room materially over plain decoding.
  flyx_block ds{};
  ds.kind = FLYX_BLOCK_DSPARK;
  ds.dspark.layers = 4;
  ds.dspark.block = 8;
  blocks.push_back(ds);
  desc.n_blocks = int32_t(blocks.size());
  desc.blocks = blocks.data();
  const uint64_t dspark_120 = estimate_graph_room(desc, bo, 120, false, true);
  require(dspark_120 > 2 * plain_120, "DSpark planned rounds materially increase estimated graph room");

  // estimate_load populates graph_room_bytes independently of session_bytes and min_runtime_bytes.
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_open_options oo_on{}, oo_off{}, oo_no_lk{};
  oo_on.max_ctx = oo_off.max_ctx = oo_no_lk.max_ctx = 512;
  oo_on.options = "graphs=1";
  oo_no_lk.options = "graphs=1";
  oo_no_lk.lookup_plans = -1;
  oo_off.options = "graphs=0";
  flyx_load_estimate est_on{}, est_off{}, est_no_lk{};
  flyx_model_desc min_desc{};
  flyx_block min_blocks[2]{};
  min_blocks[0].kind = FLYX_BLOCK_ATTN;
  min_blocks[1].kind = FLYX_BLOCK_HEAD;
  min_desc.n_blocks = 2;
  min_desc.blocks = min_blocks;
  min_desc.n_states = 1;
  min_desc.states = &kv;
  require(api->estimate_load(&min_desc, &oo_on, 8ull << 30, 8ull << 30, &est_on) == 0 &&
              api->estimate_load(&min_desc, &oo_no_lk, 8ull << 30, 8ull << 30, &est_no_lk) == 0 &&
              api->estimate_load(&min_desc, &oo_off, 8ull << 30, 8ull << 30, &est_off) == 0,
          "estimate_load succeeds with graphs=1, lookup_plans=-1, and graphs=0");
  require(est_on.graph_room_bytes > est_no_lk.graph_room_bytes && est_no_lk.graph_room_bytes > 0 &&
              est_off.graph_room_bytes == 0,
          "estimate_load prices lookup_plans in graph_room_bytes (default > lookup_plans=-1 > graphs=0)");
  require(est_on.session_bytes == est_off.session_bytes && est_on.min_runtime_bytes == est_off.min_runtime_bytes,
          "graph_room_bytes does not mutate session_bytes or min_runtime_bytes");

  // M5: round_fixed_width, round_adaptive_off, zero-residency mapped experts, and hybrid multiplicity.
  {
    constexpr int mH = 512, mI = 1024, mE = 4;
    std::vector<flyx_block> mtp_blocks;
    for (int i = 0; i < 4; ++i) {
      flyx_block a{};
      a.kind = FLYX_BLOCK_ATTN;
      mtp_blocks.push_back(a);
      flyx_block f{};
      f.kind = FLYX_BLOCK_MOE;
      f.moe.hidden = mH;
      f.moe.inter = mI;
      f.moe.n_experts = mE;
      f.moe.top_k = 2;
      f.moe.gating = 1;
      f.moe.norm.w = -1;
      f.moe.router = 2;
      f.moe.router_bias = -1;
      f.moe.shared_router = f.moe.shared_gate = f.moe.shared_up = f.moe.shared_down = -1;
      f.moe.post_conv = f.moe.res_query = f.moe.sconv = -1;
      f.moe.loop_ctrl_down = f.moe.loop_ctrl_gain = f.moe.loop_ctrl_forget = -1;
      f.moe.gate_up = 0;
      f.moe.down = 1;
      mtp_blocks.push_back(f);
    }
    flyx_block mtp{};
    mtp.kind = FLYX_BLOCK_MTP;
    mtp.mtp.attn = -1;
    mtp.mtp.mlp = -1;
    mtp_blocks.push_back(mtp);
    const std::vector<uint8_t> gu_buf(uint64_t(mE) * (2 * mI) * mH * 34 / 32, 0);
    const std::vector<uint8_t> dn_buf(uint64_t(mE) * mH * mI * 34 / 32, 0);
    const std::vector<uint16_t> rt_buf(uint64_t(mE) * mH, 0);
    flyx_tensor_view w_gu{}, w_dn{}, w_rt{};
    w_gu.name = "gu";
    w_gu.dtype = FLYX_DT_GGML_Q8_0;
    w_gu.ndim = 3;
    w_gu.shape[0] = mE;
    w_gu.shape[1] = 2 * mI;
    w_gu.shape[2] = mH;
    w_gu.data = gu_buf.data();
    w_gu.nbytes = gu_buf.size();
    w_dn.name = "dn";
    w_dn.dtype = FLYX_DT_GGML_Q8_0;
    w_dn.ndim = 3;
    w_dn.shape[0] = mE;
    w_dn.shape[1] = mH;
    w_dn.shape[2] = mI;
    w_dn.data = dn_buf.data();
    w_dn.nbytes = dn_buf.size();
    w_rt.name = "rt";
    w_rt.dtype = FLYX_DT_BF16;
    w_rt.ndim = 2;
    w_rt.shape[0] = mE;
    w_rt.shape[1] = mH;
    w_rt.data = rt_buf.data();
    w_rt.nbytes = rt_buf.size() * sizeof(uint16_t);
    flyx_weight mtp_weights[3]{};
    mtp_weights[0].t = &w_gu;
    mtp_weights[0].activations = FLYX_ACT_Q8;
    mtp_weights[1].t = &w_dn;
    mtp_weights[1].activations = FLYX_ACT_Q8;
    mtp_weights[2].t = &w_rt;
    flyx_model_desc mtp_desc{};
    mtp_desc.hidden = mH;
    mtp_desc.n_blocks = int32_t(mtp_blocks.size());
    mtp_desc.blocks = mtp_blocks.data();
    mtp_desc.n_states = 1;
    mtp_desc.states = &kv;
    mtp_desc.n_weights = 3;
    mtp_desc.weights = mtp_weights;

    const uint64_t mtp_auto = estimate_graph_room(mtp_desc, bo, 120, false, true, -1, 0, false);
    const uint64_t mtp_no_adapt = estimate_graph_room(mtp_desc, bo, 120, false, true, -1, 0, true);
    const uint64_t mtp_w1 = estimate_graph_room(mtp_desc, bo, 120, false, true, -1, 1, false);
    const uint64_t mtp_w5 = estimate_graph_room(mtp_desc, bo, 120, false, true, -1, 5, false);
    const uint64_t mtp_w7 = estimate_graph_room(mtp_desc, bo, 120, false, true, -1, 7, false);
    const uint64_t mtp_w15 = estimate_graph_room(mtp_desc, bo, 120, false, true, -1, 15, false);
    const uint64_t mtp_w0 = estimate_graph_room(mtp_desc, bo, 120, false, true, -1, -1, false);
    require(mtp_auto > mtp_no_adapt && mtp_no_adapt > mtp_w15 && mtp_w15 > mtp_w7 && mtp_w7 > mtp_w5 &&
                mtp_w5 > mtp_w1 && mtp_w1 > mtp_w0 && mtp_w0 > 0,
            "M5: MTP graph room prices wide widths (1 < 5 < 7 < 15) and auto > no-adaptive > fixed > plain");

    // Forwarded flyx_round_drafter_plan: narrow {1,3,5} vs full {1,3,5,7,15}.
    flyx_round_drafter_plan mtp_narrow{};
    mtp_narrow.block_kind = FLYX_BLOCK_MTP;
    mtp_narrow.n_widths = 3;
    mtp_narrow.widths[0] = 1;
    mtp_narrow.widths[1] = 3;
    mtp_narrow.widths[2] = 5;
    mtp_narrow.adaptive_checkpoints = 3;
    mtp_narrow.adaptive_max_width = 5;
    const uint64_t mtp_auto_narrow =
        estimate_graph_room(mtp_desc, bo, 120, false, true, -1, 0, false, 0, &mtp_narrow, 1);
    require(mtp_auto > mtp_auto_narrow && mtp_auto_narrow > mtp_w5,
            "M5: forwarded MTP round_drafters distinguishes {1,3,5,7,15} from {1,3,5}");

    // Sparse MoE + DFlash2 enables adaptive checkpoints; dense + DFlash2 does not.
    {
      std::vector<flyx_block> df_sparse_blocks = mtp_blocks;
      df_sparse_blocks.back() = flyx_block{};
      df_sparse_blocks.back().kind = FLYX_BLOCK_DFLASH2;
      df_sparse_blocks.back().dflash2.layers = 2;
      df_sparse_blocks.back().dflash2.block = 8;
      df_sparse_blocks.back().dflash2.draft_from = 1;
      flyx_model_desc df_sparse = mtp_desc;
      df_sparse.n_blocks = int32_t(df_sparse_blocks.size());
      df_sparse.blocks = df_sparse_blocks.data();
      const uint64_t sp_adapt = estimate_graph_room(df_sparse, bo, 120, false, true, -1, 0, false);
      const uint64_t sp_noadapt = estimate_graph_room(df_sparse, bo, 120, false, true, -1, 0, true);
      require(sp_adapt > sp_noadapt, "M5: sparse MoE + DFlash2 prices adaptive conditional graph when enabled");

      std::vector<flyx_block> df_dense_blocks;
      for (int i = 0; i < 4; ++i) {
        flyx_block a{};
        a.kind = FLYX_BLOCK_ATTN;
        df_dense_blocks.push_back(a);
        flyx_block mlp{};
        mlp.kind = FLYX_BLOCK_MLP;
        df_dense_blocks.push_back(mlp);
      }
      df_dense_blocks.push_back(df_sparse_blocks.back());
      flyx_model_desc df_dense = df_sparse;
      df_dense.n_blocks = int32_t(df_dense_blocks.size());
      df_dense.blocks = df_dense_blocks.data();
      const uint64_t dn_adapt = estimate_graph_room(df_dense, bo, 120, false, true, -1, 0, false);
      const uint64_t dn_noadapt = estimate_graph_room(df_dense, bo, 120, false, true, -1, 0, true);
      require(dn_adapt == dn_noadapt, "M5: dense + DFlash2 omits adaptive body (matching models/model.cpp)");
    }

    // Hybrid multiplicity (1 + hybrid_timed + hybrid_down): plain mapped (1x) < timed-only (2x) < timed+down (3x),
    // and ddr_available=0 drops the timed multiplier (2x -> 1x, 3x -> 2x) matching runtime/graphs.cpp.
    BackendOptions bo_hyb = bo;
    bo_hyb.expert_direct = true;
    bo_hyb.expert_hybrid = 2;
    bo_hyb.expert_hybrid_share = -3;
    bo_hyb.kernels.moe_situ = kSituFast;
    const uint64_t mapped_1x = estimate_graph_room(mtp_desc, bo, 120, true, false, -1, -1, false, 0, nullptr, 0, 1);
    const uint64_t hyb_timed_2x =
        estimate_graph_room(mtp_desc, bo_hyb, 120, true, false, -1, -1, false, 0, nullptr, 0, 1);
    const uint64_t hyb_noddr_1x =
        estimate_graph_room(mtp_desc, bo_hyb, 120, true, false, -1, -1, false, 0, nullptr, 0, 0);
    bo_hyb.kernels.moe_situ = kSituExact;
    const uint64_t hyb_both_3x =
        estimate_graph_room(mtp_desc, bo_hyb, 120, true, false, -1, -1, false, 0, nullptr, 0, 1);
    const uint64_t hyb_noddr_2x =
        estimate_graph_room(mtp_desc, bo_hyb, 120, true, false, -1, -1, false, 0, nullptr, 0, 0);
    require(hyb_timed_2x == 2 * mapped_1x && hyb_both_3x == 3 * mapped_1x,
            "M5: hybrid multiplicity scales pre-open round graphs by (1 + hybrid_timed + hybrid_down)");
    require(hyb_noddr_1x == mapped_1x && hyb_noddr_2x == 2 * mapped_1x,
            "M5: unavailable DDR envelope drops timed hybrid multiplicity (2x -> 1x, 3x -> 2x)");
    // Non-Q8 packed activations are ineligible for hybrid (matching ExpertAddressSpace::start_hybrid).
    mtp_weights[0].activations = 0;
    require(estimate_graph_room(mtp_desc, bo_hyb, 120, true, false, -1, -1, false, 0, nullptr, 0, 1) == mapped_1x,
            "M5: non-Q8 packed GGML gate_up is excluded from hybrid multiplicity");
    mtp_weights[0].activations = FLYX_ACT_Q8;

    // #145 separate_gate_up hybrid multiplicity (both Q8_0 and GGML NVFP4 under moe_nvfp4_rounds=q8).
    {
      const std::vector<uint8_t> g_buf(uint64_t(mE) * mI * mH * 34 / 32, 0);
      const std::vector<uint8_t> u_buf(uint64_t(mE) * mI * mH * 34 / 32, 0);
      flyx_tensor_view w_g{}, w_u{};
      w_g.name = "g";
      w_g.dtype = FLYX_DT_GGML_Q8_0;
      w_g.ndim = 3;
      w_g.shape[0] = mE;
      w_g.shape[1] = mI;
      w_g.shape[2] = mH;
      w_g.data = g_buf.data();
      w_g.nbytes = g_buf.size();
      w_u = w_g;
      w_u.name = "u";
      w_u.data = u_buf.data();
      flyx_weight sep_weights[4]{};
      sep_weights[0].t = &w_g;
      sep_weights[0].activations = FLYX_ACT_Q8;
      sep_weights[1].t = &w_u;
      sep_weights[1].activations = FLYX_ACT_Q8;
      sep_weights[2].t = &w_dn;
      sep_weights[2].activations = FLYX_ACT_Q8;
      sep_weights[3].t = &w_rt;
      std::vector<flyx_block> sep_blocks = mtp_blocks;
      for (auto& blk : sep_blocks) {
        if (blk.kind != FLYX_BLOCK_MOE) continue;
        blk.moe.separate_gate_up = 1;
        blk.moe.gate_up = -1;
        blk.moe.gate = 0;
        blk.moe.up = 1;
        blk.moe.down = 2;
        blk.moe.router = 3;
      }
      flyx_model_desc sep_desc = mtp_desc;
      sep_desc.blocks = sep_blocks.data();
      sep_desc.n_weights = 4;
      sep_desc.weights = sep_weights;
      bo_hyb.kernels.moe_situ = kSituFast;
      const uint64_t sep_1x = estimate_graph_room(sep_desc, bo, 120, true, false, -1, -1, false, 0, nullptr, 0, 1);
      const uint64_t sep_2x = estimate_graph_room(sep_desc, bo_hyb, 120, true, false, -1, -1, false, 0, nullptr, 0, 1);
      bo_hyb.kernels.moe_situ = kSituExact;
      const uint64_t sep_3x = estimate_graph_room(sep_desc, bo_hyb, 120, true, false, -1, -1, false, 0, nullptr, 0, 1);
      const uint64_t sep_noddr_2x =
          estimate_graph_room(sep_desc, bo_hyb, 120, true, false, -1, -1, false, 0, nullptr, 0, 0);
      require(sep_2x == 2 * sep_1x && sep_3x == 3 * sep_1x && sep_noddr_2x == 2 * sep_1x,
              "M5: #145 separate_gate_up Q8_0 scales pre-open hybrid multiplicity 1x / 2x / 3x and honors DDR flag");

      // Also verify GGML NVFP4 separate_gate_up under moe_nvfp4_rounds=q8 vs mma.
      const std::vector<uint8_t> fp4_gu(uint64_t(mE) * mI * (mH / 64) * 36, 0);
      const std::vector<uint8_t> fp4_dn(uint64_t(mE) * mH * (mI / 64) * 36, 0);
      flyx_tensor_view w_fg = w_g, w_fu = w_u, w_fd = w_dn;
      w_fg.dtype = w_fu.dtype = w_fd.dtype = FLYX_DT_GGML_NVFP4;
      w_fg.data = w_fu.data = fp4_gu.data();
      w_fg.nbytes = w_fu.nbytes = fp4_gu.size();
      w_fd.data = fp4_dn.data();
      w_fd.nbytes = fp4_dn.size();
      flyx_weight fp4_weights[4]{};
      fp4_weights[0].t = &w_fg;
      fp4_weights[1].t = &w_fu;
      fp4_weights[2].t = &w_fd;
      fp4_weights[3].t = &w_rt;
      flyx_model_desc fp4_desc = sep_desc;
      fp4_desc.weights = fp4_weights;
      BackendOptions bo_fp4 = bo_hyb;
      bo_fp4.kernels.moe_nvfp4_rounds = kNvfp4RoundsMma;
      require(estimate_graph_room(fp4_desc, bo_fp4, 120, true, false, -1, -1, false, 0, nullptr, 0, 1) == sep_1x,
              "M5: GGML NVFP4 separate_gate_up under mma rounds stays 1x");
      bo_fp4.kernels.moe_nvfp4_rounds = kNvfp4RoundsQ8;
      require(estimate_graph_room(fp4_desc, bo_fp4, 120, true, false, -1, -1, false, 0, nullptr, 0, 1) == 3 * sep_1x,
              "M5: GGML NVFP4 separate_gate_up under q8 rounds + exact SiTU scales to 3x");
    }

    // Zero hot residency (gpu_experts_plus_one = 1 -> 0 hot experts) still maps experts via offload.direct.
    if (vmm_supported() && expert_pages_supported() && vmm_granularity() <= (4u << 20)) {
      flyx_open_options oo_all_gpu{}, oo_zero_hot{}, oo_one_hot{};
      oo_all_gpu.max_ctx = oo_zero_hot.max_ctx = oo_one_hot.max_ctx = 512;
      oo_all_gpu.options = oo_zero_hot.options = oo_one_hot.options = "graphs=1,expert_path=mapped";
      oo_all_gpu.lookup_plans = oo_zero_hot.lookup_plans = oo_one_hot.lookup_plans = 3;
      oo_all_gpu.round_fixed_width = oo_zero_hot.round_fixed_width = oo_one_hot.round_fixed_width = -1;
      oo_all_gpu.gpu_experts_plus_one = mE + 1;  // 4/4 resident -> not mapped
      oo_zero_hot.gpu_experts_plus_one = 1;      // 0/4 resident -> mapped_expert_bytes == 0, offload.direct == true
      oo_one_hot.gpu_experts_plus_one = 2;       // 1/4 resident -> mapped
      flyx_load_estimate e_all{}, e_zero{}, e_one{};
      require(api->estimate_load(&mtp_desc, &oo_all_gpu, 8ull << 30, 8ull << 30, &e_all) == 0 &&
                  api->estimate_load(&mtp_desc, &oo_zero_hot, 8ull << 30, 8ull << 30, &e_zero) == 0 &&
                  api->estimate_load(&mtp_desc, &oo_one_hot, 8ull << 30, 8ull << 30, &e_one) == 0,
              "M5: estimate_load succeeds for 4/4, 0/4, and 1/4 mapped expert residency");
      require(e_zero.graph_room_bytes == e_one.graph_room_bytes && e_zero.graph_room_bytes > e_all.graph_room_bytes,
              "M5: 0 hot experts uses offload.direct mapping predicate and matches 1-hot mapped graph room");
    }

    // H2: wide lookup plans (31/47/63 capped by wide_rows), drafted trees (no batch inflation, target-support guard),
    // split-round graph room (positive with span scaling, no batch/adaptive share, 0 with DV), and mixed hybrid
    // eligibility (only cold attached layers with readable payload planes enable 2x/3x multiplicity).
    {
      // (a) Wide lookup plans scale with lookup_wide_plans and wide_rows.
      const uint64_t lk_narrow = estimate_graph_room(desc, bo, 120, false, true, 3, -1, false, 0, nullptr, 0, -1, 0, 64);
      const uint64_t lk_w32 = estimate_graph_room(desc, bo, 120, false, true, 3, -1, false, 0, nullptr, 0, -1, 3, 32);
      const uint64_t lk_w48 = estimate_graph_room(desc, bo, 120, false, true, 3, -1, false, 0, nullptr, 0, -1, 3, 48);
      const uint64_t lk_w64 = estimate_graph_room(desc, bo, 120, false, true, 3, -1, false, 0, nullptr, 0, -1, 3, 64);
      const uint64_t lk_w16 = estimate_graph_room(desc, bo, 120, false, true, 3, -1, false, 0, nullptr, 0, -1, 3, 16);
      require(lk_w16 == lk_narrow && lk_w32 > lk_narrow && lk_w48 > lk_w32 && lk_w64 > lk_w48,
              "H2: wide lookup plans (31/47/63) add graph room according to wide_rows");

      // (b) Drafted trees on DFlash2 (sel_topk > 1) add room without inflating batch share; RelAttn target blocks them.
      flyx_block df_tree_blks[4]{};
      df_tree_blks[0].kind = FLYX_BLOCK_ATTN;
      df_tree_blks[1].kind = FLYX_BLOCK_MLP;
      df_tree_blks[2].kind = FLYX_BLOCK_DFLASH2;
      df_tree_blks[2].dflash2.layers = 2;
      df_tree_blks[2].dflash2.block = 8;
      df_tree_blks[2].dflash2.draft_from = 1;
      df_tree_blks[2].dflash2.sel_topk = 16;
      df_tree_blks[3].kind = FLYX_BLOCK_DFLASH2_LAYER;
      flyx_model_desc df_tree_desc{};
      df_tree_desc.blocks = df_tree_blks;
      df_tree_desc.n_blocks = 4;
      df_tree_desc.states = &kv;
      df_tree_desc.n_states = 1;
      flyx_round_drafter_plan rd_no_tree{};
      rd_no_tree.block_kind = FLYX_BLOCK_DFLASH2;
      rd_no_tree.n_widths = 2;
      rd_no_tree.widths[0] = 3;
      rd_no_tree.widths[1] = 7;
      flyx_round_drafter_plan rd_tree = rd_no_tree;
      rd_tree.n_tree_widths = 2;
      rd_tree.tree_widths[0] = 7;
      rd_tree.tree_widths[1] = 15;
      const uint64_t df_no_tree_b =
          estimate_graph_room(df_tree_desc, bo, 120, false, true, -1, 0, true, 0, &rd_no_tree, 1);
      const uint64_t df_no_tree_nb =
          estimate_graph_room(df_tree_desc, bo, 120, false, false, -1, 0, true, 0, &rd_no_tree, 1);
      const uint64_t df_tree_b = estimate_graph_room(df_tree_desc, bo, 120, false, true, -1, 0, true, 0, &rd_tree, 1);
      const uint64_t df_tree_nb = estimate_graph_room(df_tree_desc, bo, 120, false, false, -1, 0, true, 0, &rd_tree, 1);
      require(df_tree_nb > df_no_tree_nb && (df_tree_b - df_tree_nb) == (df_no_tree_b - df_no_tree_nb),
              "H2: DFlash2 drafted trees increase graph room without inflating batch share");
      df_tree_blks[0].kind = FLYX_BLOCK_REL_ATTN;
      const uint64_t rel_no_tree =
          estimate_graph_room(df_tree_desc, bo, 120, false, false, -1, 0, true, 0, &rd_no_tree, 1);
      const uint64_t rel_tree = estimate_graph_room(df_tree_desc, bo, 120, false, false, -1, 0, true, 0, &rd_tree, 1);
      require(rel_tree == rel_no_tree, "H2: target with relative attention skips drafted tree graph room");

      // (c) Split-round graphs: nonzero, scales with split_spans (charging first-fork cost per fork-bearing span),
      //     omits batch & adaptive, returns 0 with DV.
      const uint64_t sp0 = estimate_graph_room(mtp_desc, bo, 120, false, true, -1, 0, false, 0, nullptr, 0, -1, 0,
                                               FLYX_MAX_ROWS, true, 0);
      const uint64_t sp4 = estimate_graph_room(mtp_desc, bo, 120, false, true, -1, 0, false, 0, nullptr, 0, -1, 0,
                                               FLYX_MAX_ROWS, true, 4);
      const uint64_t sp4_noadapt = estimate_graph_room(mtp_desc, bo, 120, false, false, -1, 0, true, 0, nullptr, 0, -1,
                                                       0, FLYX_MAX_ROWS, true, 4);
      require(sp0 > 0 && sp4 > sp0 && sp4 == sp4_noadapt,
              "H2: split-round graph room is nonzero, scales with split_spans, and omits batch/adaptive shares");
      flyx_block fork_blks[12]{};
      for (int l = 0; l < 6; ++l) {
        fork_blks[2 * l].kind = FLYX_BLOCK_ATTN;
        fork_blks[2 * l + 1].kind = FLYX_BLOCK_MLP;
      }
      flyx_state fork_kv{};
      fork_kv.kind = FLYX_STATE_KV;
      fork_kv.layers = 6;
      flyx_model_desc fork_desc{};
      fork_desc.blocks = fork_blks;
      fork_desc.n_blocks = 12;
      fork_desc.states = &fork_kv;
      fork_desc.n_states = 1;
      const uint64_t fk0 = estimate_graph_room(fork_desc, bo, 120, false, false, -1, -1, true, 0, nullptr, 0, -1, 0,
                                               FLYX_MAX_ROWS, true, 0);
      const uint64_t fk4 = estimate_graph_room(fork_desc, bo, 120, false, false, -1, -1, true, 0, nullptr, 0, -1, 0,
                                               FLYX_MAX_ROWS, true, 4);
      const uint64_t per_span_delta = uint64_t(kGraphBytes) + uint64_t(kGraphForkBytes - kGraphForkMoreBytes);
      require(fk4 >= fk0 + 4 * per_span_delta,
              "H1: each additional fork-bearing split span charges both header and first-fork graph cost");
      flyx_block dv_blks[3]{};
      dv_blks[0].kind = FLYX_BLOCK_ATTN;
      dv_blks[1].kind = FLYX_BLOCK_MLP;
      dv_blks[2].kind = FLYX_BLOCK_DV;
      dv_blks[2].dv.layers = 1;
      flyx_model_desc dv_desc{};
      dv_desc.blocks = dv_blks;
      dv_desc.n_blocks = 3;
      dv_desc.states = &kv;
      dv_desc.n_states = 1;
      require(estimate_graph_room(dv_desc, bo, 120, false, false, -1, 0, false, 0, nullptr, 0, -1, 0, FLYX_MAX_ROWS,
                                  true, 2) == 0,
              "H2: split-round graph room is 0 when DV is present");

      // (d) Mixed hybrid eligibility: resident eligible layer + cold ineligible layer must stay 1x.
      constexpr int mH = 512, mI = 1024, mE2 = 16;
      const std::vector<uint8_t> m_fp4_gu(size_t(mE2) * mI * (mH / 64) * 36, 0);
      const std::vector<uint8_t> m_fp4_dn(size_t(mE2) * mH * (mI / 64) * 36, 0);
      const std::vector<uint16_t> m_bf_gu(size_t(mE2) * mI * mH, 0);
      const std::vector<uint16_t> m_bf_dn(size_t(mE2) * mH * mI, 0);
      const std::vector<uint16_t> m_rt(size_t(mE2) * mH, 0);
      flyx_tensor_view tw_fp4_gu{"fp4_gu", FLYX_DT_GGML_NVFP4, 3, {mE2, mI, mH}, m_fp4_gu.data(), m_fp4_gu.size()};
      flyx_tensor_view tw_fp4_dn{"fp4_dn", FLYX_DT_GGML_NVFP4, 3, {mE2, mH, mI}, m_fp4_dn.data(), m_fp4_dn.size()};
      flyx_tensor_view tw_bf_gu{"bf_gu", FLYX_DT_BF16, 3, {mE2, mI, mH}, m_bf_gu.data(), m_bf_gu.size() * 2};
      flyx_tensor_view tw_bf_dn{"bf_dn", FLYX_DT_BF16, 3, {mE2, mH, mI}, m_bf_dn.data(), m_bf_dn.size() * 2};
      flyx_tensor_view tw_rt{"rt", FLYX_DT_BF16, 2, {mE2, mH}, m_rt.data(), m_rt.size() * 2};
      flyx_weight mix_w[7]{};
      mix_w[0].t = &tw_fp4_gu;  // layer 0 gate
      mix_w[1].t = &tw_fp4_gu;  // layer 0 up
      mix_w[2].t = &tw_fp4_dn;  // layer 0 down
      mix_w[3].t = &tw_bf_gu;   // layer 1 gate (BF16: ineligible for hybrid)
      mix_w[4].t = &tw_bf_gu;   // layer 1 up
      mix_w[5].t = &tw_bf_dn;   // layer 1 down
      mix_w[6].t = &tw_rt;      // router
      flyx_block mix_blks[2]{};
      mix_blks[0].kind = FLYX_BLOCK_MOE;
      mix_blks[0].moe.hidden = mH;
      mix_blks[0].moe.inter = mI;
      mix_blks[0].moe.n_experts = mE2;
      mix_blks[0].moe.top_k = 2;
      mix_blks[0].moe.separate_gate_up = 1;
      mix_blks[0].moe.norm = {-1, 0, 0.0, 1e-6};
      mix_blks[0].moe.gate = 0;
      mix_blks[0].moe.up = 1;
      mix_blks[0].moe.down = 2;
      mix_blks[0].moe.router = 6;
      mix_blks[0].moe.router_bias = -1;
      mix_blks[0].moe.post_conv = mix_blks[0].moe.res_query = mix_blks[0].moe.sconv = -1;
      mix_blks[0].moe.loop_ctrl_down = mix_blks[0].moe.loop_ctrl_gain = mix_blks[0].moe.loop_ctrl_forget = -1;
      mix_blks[1] = mix_blks[0];
      mix_blks[1].moe.gate = 3;
      mix_blks[1].moe.up = 4;
      mix_blks[1].moe.down = 5;
      flyx_model_desc mix_desc{};
      mix_desc.hidden = mH;
      mix_desc.vocab = 64;
      mix_desc.blocks = mix_blks;
      mix_desc.n_blocks = 2;
      mix_desc.weights = mix_w;
      mix_desc.n_weights = 7;
      BackendOptions bo_mix = bo;
      bo_mix.expert_direct = true;
      bo_mix.expert_hybrid = 2;
      bo_mix.expert_hybrid_share = -3;
      bo_mix.kernels.moe_nvfp4_rounds = kNvfp4RoundsQ8;
      bo_mix.kernels.moe_situ = kSituExact;
      OffloadPlan mix_plan{};
      mix_plan.direct = true;
      mix_plan.hot = {mE2, mE2, mE2, 4, 4, 4, 0};  // layer 0 resident, layer 1 cold (BF16)
      const uint64_t mix_1x = estimate_graph_room(mix_desc, bo, 120, true, false, -1, -1, false, 0, nullptr, 0, 1);
      const uint64_t mix_cold_bf16 = estimate_graph_room(mix_desc, bo_mix, 120, true, false, -1, -1, false, 0, nullptr,
                                                         0, 1, 0, FLYX_MAX_ROWS, false, 0, &mix_plan);
      require(mix_1x > 0 && mix_cold_bf16 == mix_1x,
              "H2: fully resident hybrid-eligible layer does not inflate graph room when only ineligible layer is cold");
      mix_plan.hot = {4, 4, 4, mE2, mE2, mE2, 0};  // layer 0 cold (eligible), layer 1 resident
      const uint64_t mix_cold_fp4 = estimate_graph_room(mix_desc, bo_mix, 120, true, false, -1, -1, false, 0, nullptr,
                                                        0, 1, 0, FLYX_MAX_ROWS, false, 0, &mix_plan);
      require(mix_cold_fp4 == 3 * mix_1x,
              "H2: cold hybrid-eligible layer with readable host payload activates 3x hybrid multiplicity");

      // M6: estimate_graph_room() and estimate_load() with expert_hybrid_share=-3 on a fresh empty cache folder
      // must stay read-only (no live DDR calibration, no disk writes) and conservatively include timed hybrid room.
      const auto fresh_ddr = std::filesystem::temp_directory_path() / "flyx-loader-test-m6-cold-ddr";
      std::error_code ddr_ec;
      std::filesystem::remove_all(fresh_ddr, ddr_ec);
      std::filesystem::create_directories(fresh_ddr, ddr_ec);
      const uint64_t meas_before = ddr_envelope_measure_count();
      BackendOptions bo_cold = bo_mix;
      bo_cold.expert_path_cache = fresh_ddr.string();
      const uint64_t cold_room = estimate_graph_room(mix_desc, bo_cold, 120, true, false, -1, -1, false, 0, nullptr, 0,
                                                     /*ddr_available=*/-1, 0, FLYX_MAX_ROWS, false, 0, &mix_plan);
      require(cold_room == 3 * mix_1x,
              "M6: uncached DDR envelope conservatively reserves timed hybrid multiplicity");
      require(ddr_envelope_measure_count() == meas_before,
              "M6: estimate_graph_room does not run live DDR calibration on a cold cache");
      const flyx_backend_api* api = flyx_backend_get_api();
      cudaDeviceProp est_prop{};
      const int est_cc =
          cudaGetDeviceProperties(&est_prop, 0) == cudaSuccess ? est_prop.major * 10 + est_prop.minor : 90;
      (void)cudaGetLastError();
      const uint64_t expected_base_room =
          estimate_graph_room(mix_desc, bo, est_cc, true, true, 0, 0, false, /*hybrid_mult_override=*/1);
      const uint64_t expected_untimed_room =
          estimate_graph_room(mix_desc, bo_cold, est_cc, true, true, 0, 0, false, /*hybrid_mult_override=*/2);
      const uint64_t expected_timed_room =
          estimate_graph_room(mix_desc, bo_cold, est_cc, true, true, 0, 0, false, /*hybrid_mult_override=*/3);
      flyx_open_options est_base_opts{};
      est_base_opts.options = "head_cert=0,expert_path=mapped,expert_hybrid=0";
      est_base_opts.gpu_experts_plus_one = flyx_encode_cap(4);
      flyx_load_estimate est_base{};
      require(api->estimate_load(&mix_desc, &est_base_opts, 8ull << 30, 8ull << 30, &est_base) == 0 &&
                  est_base.graph_room_bytes == expected_base_room && est_base.graph_room_bytes > 0,
              "M6: baseline mapped estimate_load succeeds with hybrid_mult=1 graph room");
      flyx_open_options est_untimed_opts{};
      est_untimed_opts.options =
          "head_cert=0,expert_path=hybrid,expert_hybrid=2,expert_hybrid_share=-1,moe_nvfp4_rounds=q8,moe_situ=exact";
      est_untimed_opts.gpu_experts_plus_one = flyx_encode_cap(4);
      flyx_load_estimate est_untimed{};
      require(api->estimate_load(&mix_desc, &est_untimed_opts, 8ull << 30, 8ull << 30, &est_untimed) == 0 &&
                  est_untimed.graph_room_bytes == expected_untimed_room &&
                  est_untimed.graph_room_bytes > est_base.graph_room_bytes,
              "M6: untimed hybrid estimate_load succeeds with hybrid_mult=2 graph room");
      const std::string est_opt_str =
          "head_cert=0,expert_path=hybrid,expert_hybrid=2,expert_hybrid_share=-3,moe_nvfp4_rounds=q8,moe_situ=exact,"
          "expert_path_cache=" +
          fresh_ddr.string();
      flyx_open_options est_opts{};
      est_opts.options = est_opt_str.c_str();
      est_opts.gpu_experts_plus_one = flyx_encode_cap(4);
      flyx_load_estimate est_out{};
      require(api->estimate_load(&mix_desc, &est_opts, 8ull << 30, 8ull << 30, &est_out) == 0 &&
                  est_out.graph_room_bytes == expected_timed_room &&
                  est_out.graph_room_bytes > est_untimed.graph_room_bytes,
              "M6: cold-DDR hybrid estimate_load succeeds with conservative hybrid_mult=3 graph room");
      require(ddr_envelope_measure_count() == meas_before,
              "M6: estimate_load with expert_hybrid_share=-3 does not run live DDR calibration on a cold cache");
      require(std::filesystem::is_empty(fresh_ddr, ddr_ec),
              "M6: estimate_load writes no DDR cache files to a cold cache folder");
      std::filesystem::remove_all(fresh_ddr, ddr_ec);
    }
  }

  // M6: explicit zero device_reserve (device_reserve_set=1) vs unset default on a zero-floor backend.
  {
    const uint64_t total_vram = 16ull << 30;
    const uint64_t default_res = std::max<uint64_t>(384ull << 20, total_vram / 40);
    const uint64_t pf_need = 128ull << 20;
    const uint64_t graph_room = 64ull << 20;
    const size_t free_vram = 1024ull << 20;
    const uint64_t zero_cap = free_vram - pf_need - graph_room;
    const uint64_t default_cap = zero_cap - default_res;

    flyx_open_options oo_unset{};
    flyx_open_options oo_zero{};
    oo_zero.device_reserve = 0;
    oo_zero.device_reserve_set = 1;
    flyx_open_options oo_nonzero{};
    oo_nonzero.device_reserve = 256ull << 20;
    oo_nonzero.device_reserve_set = 1;

    require(draft_copy_reserve(nullptr, total_vram, 0) == default_res &&
                draft_copy_reserve(&oo_unset, total_vram, 0) == default_res,
            "M6: direct callers with null or unset options keep the backend default reserve");
    require(draft_copy_reserve(&oo_zero, total_vram, 0) == 0,
            "M6: explicit zero device_reserve (device_reserve_set=1) yields 0 on a zero-floor backend");
    require(draft_copy_reserve(&oo_zero, total_vram, 256ull << 20) == (256ull << 20),
            "M6: nonzero backend reserve floor still bounds explicit zero device_reserve");
    require(draft_copy_reserve(&oo_nonzero, total_vram, 0) == (256ull << 20),
            "M6: nonzero explicit device_reserve is preserved");

    require(draft_copy_fits(free_vram, total_vram, 0, &oo_zero, pf_need, graph_room, zero_cap) &&
                !draft_copy_fits(free_vram, total_vram, 0, &oo_zero, pf_need, graph_room, zero_cap + 1),
            "M6: explicit zero reserve admits copy at exact zero-floor boundary and rejects 1 byte over");
    require(!draft_copy_fits(free_vram, total_vram, 0, &oo_unset, pf_need, graph_room, zero_cap) &&
                draft_copy_fits(free_vram, total_vram, 0, &oo_unset, pf_need, graph_room, default_cap) &&
                !draft_copy_fits(free_vram, total_vram, 0, &oo_unset, pf_need, graph_room, default_cap + 1),
            "M6: unset options reinstate default reserve at the copy-admission boundary");
  }

  // graph_keep: adaptive and tree plans contribute to room, but never inflate the batch-graph share (most).
  BackendOptions bg;
  bg.graphs = true;
  flyx_bmodel m(bg);
  m.graph_prices = graph_prices(120);
  m.batch = std::make_unique<BatchRounds>();
  flyx_plan regular{}, adaptive{}, tree{};
  adaptive.checkpoints = {2, 4};
  tree.tree = true;
  plan_lowered(&m, &regular);
  plan_counted(&m, &regular, size_t(1) << 20);
  flyx_seq s;
  s.dry = true;
  s.m = &m;
  const size_t base_keep = graph_keep(s);
  const size_t one_round = (size_t(1) << 20) + kGraphHeadNodes * graph_prices(120).kernel;
  require(base_keep == 2 * one_round, "one regular plan contributes itself plus equal batch share");
  plan_lowered(&m, &adaptive);
  plan_counted(&m, &adaptive, size_t(8) << 20);
  const size_t with_adaptive = graph_keep(s);
  const size_t ad_round = (size_t(8) << 20) + 2 * kGraphHeadNodes * graph_prices(120).kernel;
  require(with_adaptive == base_keep + ad_round, "adaptive plan does not inflate batch-graph share");
  plan_lowered(&m, &tree);
  plan_counted(&m, &tree, size_t(12) << 20);
  const size_t with_tree = graph_keep(s);
  const size_t tree_round = (size_t(12) << 20) + kGraphHeadNodes * graph_prices(120).kernel;
  require(with_tree == with_adaptive + tree_round, "tree plan does not inflate batch-graph share");
  forget_graphs(&m, &tree);
  forget_graphs(&m, &adaptive);
  forget_graphs(&m, &regular);
  m.batch.reset();
}

// M5 live plan-inventory parity: open real tiny models, lower actual production round plan sets, and check that
// pre-open estimate_load().graph_room_bytes tracks live graph_room(*seq, true) for wide MTP (5 < 7 < 15 and adaptive),
// sparse MoE + DFlash2 (adaptive ON > OFF), and #145 separate_gate_up hybrid MoE (1x / 1+timed / 2+timed).
void graph_room_live_plan_parity() {
  const flyx_backend_api* api = flyx_backend_get_api();
  constexpr int H = 64, I = 128, V = 64, nh = 2, nkv = 2, hd = 32;
  const std::vector<uint16_t> emb_w(size_t(V) * H, 0x3c00);
  const std::vector<float> norm_w(size_t(H), 1.f);
  const std::vector<float> qk_norm_w(size_t(hd), 1.f);
  const std::vector<uint16_t> sq_w(size_t(H) * H, 0);
  const std::vector<uint16_t> gu_w(size_t(I) * H, 0);
  const std::vector<uint16_t> dn_w(size_t(H) * I, 0);
  const std::vector<uint16_t> fc_w(size_t(H) * (2 * H), 0);

  flyx_tensor_view tv_emb{"emb", FLYX_DT_BF16, 2, {V, H}, emb_w.data(), emb_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
  flyx_tensor_view tv_qkn{"qkn", FLYX_DT_F32, 1, {hd}, qk_norm_w.data(), qk_norm_w.size() * 4};
  flyx_tensor_view tv_sq{"sq", FLYX_DT_BF16, 2, {H, H}, sq_w.data(), sq_w.size() * 2};
  flyx_tensor_view tv_gu{"gu", FLYX_DT_BF16, 2, {I, H}, gu_w.data(), gu_w.size() * 2};
  flyx_tensor_view tv_dn{"dn", FLYX_DT_BF16, 2, {H, I}, dn_w.data(), dn_w.size() * 2};
  flyx_tensor_view tv_fc{"fc", FLYX_DT_BF16, 2, {H, 2 * H}, fc_w.data(), fc_w.size() * 2};

  // (1) Live wide MTP: --width 5 < --width 7 < --width 15, and auto {1,3,5,7,15} adaptive ON > OFF.
  {
    flyx_weight weights[] = {{&tv_emb}, {&tv_norm}, {&tv_sq}, {&tv_gu}, {&tv_dn}, {&tv_fc}};
    flyx_state states[3]{};
    states[0] = {FLYX_STATE_KV, 0, 1, nkv, hd, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    states[1] = {FLYX_STATE_KV, 1, 1, nkv, hd, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    states[2].kind = FLYX_STATE_RING;
    states[2].draft = 1;
    states[2].width = H;
    flyx_block blocks[7]{};
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
    auto make_attn = [&](int kv_state) {
      flyx_block b{};
      b.kind = FLYX_BLOCK_ATTN;
      b.attn.hidden = H;
      b.attn.n_heads = nh;
      b.attn.n_kv = nkv;
      b.attn.head_dim = hd;
      b.attn.rot_dim = hd;
      b.attn.theta = 10000.0;
      b.attn.norm = {1, 0, 0.0, 1e-6};
      b.attn.q_norm = {-1, 0, 0.0, 1e-6};
      b.attn.k_norm = {-1, 0, 0.0, 1e-6};
      b.attn.q = b.attn.k = b.attn.v = b.attn.o = 2;
      b.attn.kv = kv_state;
      b.attn.index_q = b.attn.index_k = b.attn.index_state = -1;
      b.attn.index_q_norm = {-1, 0, 0.0, 1e-6};
      b.attn.index_k_norm = {-1, 0, 0.0, 1e-6};
      return b;
    };
    auto make_mlp = [&]() {
      flyx_block b{};
      b.kind = FLYX_BLOCK_MLP;
      b.mlp.hidden = H;
      b.mlp.inter = I;
      b.mlp.norm = {1, 0, 0.0, 1e-6};
      b.mlp.gate = b.mlp.up = 3;
      b.mlp.down = 4;
      return b;
    };
    blocks[1] = make_attn(0);
    blocks[2] = make_mlp();
    blocks[3].kind = FLYX_BLOCK_HEAD;
    blocks[3].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};
    blocks[4] = make_attn(1);
    blocks[5] = make_mlp();
    blocks[6].kind = FLYX_BLOCK_MTP;
    blocks[6].mtp.embed = 0;
    blocks[6].mtp.head = 3;
    blocks[6].mtp.attn = 4;
    blocks[6].mtp.mlp = 5;
    blocks[6].mtp.norm_emb = {1, 0, 0.0, 1e-6};
    blocks[6].mtp.norm_hidden = {1, 0, 0.0, 1e-6};
    blocks[6].mtp.norm = {1, 0, 0.0, 1e-6};
    blocks[6].mtp.fc = 5;
    blocks[6].mtp.ring = 2;

    flyx_model_desc desc{};
    desc.hidden = H;
    desc.vocab = V;
    desc.weights = weights;
    desc.n_weights = 6;
    desc.blocks = blocks;
    desc.n_blocks = 7;
    desc.states = states;
    desc.n_states = 3;

    auto make_mtp_opts = [&](int fixed_w, bool adaptive_off) {
      flyx_open_options oo{};
      oo.max_ctx = 64;
      oo.options = "graphs=1,head_cert=0";
      oo.lookup_plans = -1;
      oo.round_fixed_width = fixed_w;
      oo.round_adaptive_off = adaptive_off ? 1 : 0;
      oo.n_round_drafters = 1;
      oo.round_drafters[0].block_kind = FLYX_BLOCK_MTP;
      oo.round_drafters[0].n_widths = 5;
      oo.round_drafters[0].widths[0] = 1;
      oo.round_drafters[0].widths[1] = 3;
      oo.round_drafters[0].widths[2] = 5;
      oo.round_drafters[0].widths[3] = 7;
      oo.round_drafters[0].widths[4] = 15;
      oo.round_drafters[0].adaptive_checkpoints = 5;
      oo.round_drafters[0].adaptive_max_width = 15;
      return oo;
    };
    auto measure_live_mtp = [&](const std::vector<int>& widths, bool with_adaptive) -> size_t {
      flyx_open_options oo = make_mtp_opts(0, !with_adaptive);
      flyx_bmodel* bm = nullptr;
      require(api->open(&desc, &oo, &bm) == 0 && bm != nullptr, "M5 live MTP: open");
      std::vector<flyx_plan*> plans;
      auto add_round = [&](int w, const std::vector<int>& cps) {
        std::vector<flyx_node> nodes;
        if (w > 0) nodes.push_back({FLYX_NODE_DRAFT, 6, w, 0});
        nodes.push_back({FLYX_NODE_RUN, 0, 0, 0});
        nodes.push_back({FLYX_NODE_RUN, 1, 0, 0});
        nodes.push_back({FLYX_NODE_RUN, 2, 0, 0});
        nodes.push_back({FLYX_NODE_RUN, 3, 0, 0});
        nodes.push_back({FLYX_NODE_ACCEPT, -1, w, 0});
        nodes.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
        nodes.push_back({FLYX_NODE_CONTEXT, 6, 0, 0});
        const flyx_program prog{FLYX_PHASE_ROUND, w, w + 1, int32_t(nodes.size()), nodes.data(),
                                int32_t(cps.size()), cps.empty() ? nullptr : cps.data(), 0};
        flyx_plan* p = nullptr;
        require(api->lower(bm, &prog, &p) == 0 && p != nullptr, "M5 live MTP: lower round");
        plans.push_back(p);
      };
      for (int w : widths) add_round(w, {});
      if (with_adaptive) add_round(15, {1, 3, 5, 7, 15});
      flyx_seq* seq = nullptr;
      require(api->seq_new(bm, 64, &seq) == 0 && seq != nullptr, "M5 live MTP: seq_new");
      const size_t room = graph_room(*seq, true);
      api->seq_free(seq);
      for (auto* p : plans) api->plan_free(p);
      api->close(bm);
      return room;
    };

    flyx_load_estimate e5{}, e7{}, e15{}, e_auto_on{}, e_auto_off{};
    const auto oo5 = make_mtp_opts(5, false);
    const auto oo7 = make_mtp_opts(7, false);
    const auto oo15 = make_mtp_opts(15, false);
    const auto oo_on = make_mtp_opts(0, false);
    const auto oo_off = make_mtp_opts(0, true);
    require(api->estimate_load(&desc, &oo5, 8ull << 30, 8ull << 30, &e5) == 0 &&
                api->estimate_load(&desc, &oo7, 8ull << 30, 8ull << 30, &e7) == 0 &&
                api->estimate_load(&desc, &oo15, 8ull << 30, 8ull << 30, &e15) == 0 &&
                api->estimate_load(&desc, &oo_on, 8ull << 30, 8ull << 30, &e_auto_on) == 0 &&
                api->estimate_load(&desc, &oo_off, 8ull << 30, 8ull << 30, &e_auto_off) == 0,
            "M5 live MTP: estimate_load succeeds across wide widths and adaptive modes");
    const size_t live5 = measure_live_mtp({5}, false);
    const size_t live7 = measure_live_mtp({7}, false);
    const size_t live15 = measure_live_mtp({15}, false);
    const size_t live_auto_off = measure_live_mtp({0, 1, 3, 5, 7, 15}, false);
    const size_t live_auto_on = measure_live_mtp({0, 1, 3, 5, 7, 15}, true);
    require(live5 > 0 && live5 < live7 && live7 < live15 && live15 < live_auto_off && live_auto_off < live_auto_on,
            "M5 live MTP: actual graph_room strictly increases across w=5 < w=7 < w=15 < auto-off < auto-on");
    require(e5.graph_room_bytes < e7.graph_room_bytes && e7.graph_room_bytes < e15.graph_room_bytes &&
                e15.graph_room_bytes < e_auto_off.graph_room_bytes &&
                e_auto_off.graph_room_bytes < e_auto_on.graph_room_bytes,
            "M5 live MTP: pre-open graph_room_bytes mirrors live plan inventory across w=5, 7, 15 and adaptive");
  }

  // (2) Live sparse MoE + DFlash2: adaptive ON > OFF in both actual lowered graph_room and pre-open estimate_load.
  {
    constexpr int dE = 4;
    const std::vector<uint16_t> rt_w(size_t(dE) * H, 0);
    const std::vector<uint16_t> moe_gu(size_t(dE) * (2 * I) * H, 0);
    const std::vector<uint16_t> moe_dn(size_t(dE) * H * I, 0);
    flyx_tensor_view tv_rt{"rt", FLYX_DT_BF16, 2, {dE, H}, rt_w.data(), rt_w.size() * 2};
    flyx_tensor_view tv_mgu{"mgu", FLYX_DT_BF16, 3, {dE, 2 * I, H}, moe_gu.data(), moe_gu.size() * 2};
    flyx_tensor_view tv_mdn{"mdn", FLYX_DT_BF16, 3, {dE, H, I}, moe_dn.data(), moe_dn.size() * 2};
    flyx_weight weights[] = {{&tv_emb}, {&tv_norm}, {&tv_sq},  {&tv_gu}, {&tv_dn},
                             {&tv_qkn}, {&tv_rt},   {&tv_mgu}, {&tv_mdn}};
    flyx_state states[2]{};
    states[0] = {FLYX_STATE_KV, 0, 1, nkv, hd, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    states[1] = {FLYX_STATE_KV, 1, 1, nkv, hd, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    flyx_block blocks[6]{};
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
    blocks[1].kind = FLYX_BLOCK_ATTN;
    blocks[1].attn.hidden = H;
    blocks[1].attn.n_heads = nh;
    blocks[1].attn.n_kv = nkv;
    blocks[1].attn.head_dim = hd;
    blocks[1].attn.rot_dim = hd;
    blocks[1].attn.theta = 10000.0;
    blocks[1].attn.norm = {1, 0, 0.0, 1e-6};
    blocks[1].attn.q_norm = {-1, 0, 0.0, 1e-6};
    blocks[1].attn.k_norm = {-1, 0, 0.0, 1e-6};
    blocks[1].attn.q = blocks[1].attn.k = blocks[1].attn.v = blocks[1].attn.o = 2;
    blocks[1].attn.kv = 0;
    blocks[1].attn.index_q = blocks[1].attn.index_k = blocks[1].attn.index_state = -1;
    blocks[1].attn.index_q_norm = {-1, 0, 0.0, 1e-6};
    blocks[1].attn.index_k_norm = {-1, 0, 0.0, 1e-6};
    blocks[2].kind = FLYX_BLOCK_MOE;
    blocks[2].moe.hidden = H;
    blocks[2].moe.inter = I;
    blocks[2].moe.n_experts = dE;
    blocks[2].moe.top_k = 2;
    blocks[2].moe.gating = 0;
    blocks[2].moe.norm = {1, 0, 0.0, 1e-6};
    blocks[2].moe.router = 6;
    blocks[2].moe.router_bias = -1;
    blocks[2].moe.gate_up = 7;
    blocks[2].moe.down = 8;
    blocks[2].moe.post_conv = blocks[2].moe.res_query = blocks[2].moe.sconv = -1;
    blocks[2].moe.loop_ctrl_down = blocks[2].moe.loop_ctrl_gain = blocks[2].moe.loop_ctrl_forget = -1;
    blocks[2].moe.shared_router = blocks[2].moe.shared_gate = blocks[2].moe.shared_up = blocks[2].moe.shared_down = -1;
    blocks[3].kind = FLYX_BLOCK_HEAD;
    blocks[3].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};
    blocks[4].kind = FLYX_BLOCK_DFLASH2_LAYER;
    blocks[4].dflash2_layer.norm = {1, 0, 0.0, 1e-6};
    blocks[4].dflash2_layer.post_norm = {1, 0, 0.0, 1e-6};
    blocks[4].dflash2_layer.q_norm = {5, 0, 0.0, 1e-6};
    blocks[4].dflash2_layer.k_norm = {5, 0, 0.0, 1e-6};
    blocks[4].dflash2_layer.q = blocks[4].dflash2_layer.k = blocks[4].dflash2_layer.v = blocks[4].dflash2_layer.o = 2;
    blocks[4].dflash2_layer.gate = blocks[4].dflash2_layer.up = 3;
    blocks[4].dflash2_layer.down = 4;
    blocks[4].dflash2_layer.attn_conv_proj = blocks[4].dflash2_layer.mlp_conv_proj = -1;
    blocks[4].dflash2_layer.attn_conv_base = blocks[4].dflash2_layer.mlp_conv_base = -1;
    blocks[5].kind = FLYX_BLOCK_DFLASH2;
    blocks[5].dflash2.hidden = H;
    blocks[5].dflash2.n_heads = nh;
    blocks[5].dflash2.n_kv = nkv;
    blocks[5].dflash2.head_dim = hd;
    blocks[5].dflash2.inter = I;
    blocks[5].dflash2.block = 8;
    blocks[5].dflash2.mask_token = 0;
    blocks[5].dflash2.n_taps = 1;
    blocks[5].dflash2.conv_taps = 0;
    blocks[5].dflash2.sel_rank = 0;
    blocks[5].dflash2.sel_topk = 1;
    blocks[5].dflash2.theta = 10000.0;
    blocks[5].dflash2.embed = 0;
    blocks[5].dflash2.head = 3;
    blocks[5].dflash2.first_layer = 4;
    blocks[5].dflash2.layers = 1;
    blocks[5].dflash2.hidden_norm = {1, 0, 0.0, 1e-6};
    blocks[5].dflash2.norm = {1, 0, 0.0, 1e-6};
    blocks[5].dflash2.fc = 2;
    blocks[5].dflash2.sel_pred = blocks[5].dflash2.sel_succ = blocks[5].dflash2.sel_hid = -1;
    blocks[5].dflash2.kv = 1;
    blocks[5].dflash2.draft_from = 1;

    flyx_model_desc desc{};
    desc.hidden = H;
    desc.vocab = V;
    desc.weights = weights;
    desc.n_weights = 9;
    desc.blocks = blocks;
    desc.n_blocks = 6;
    desc.states = states;
    desc.n_states = 2;

    auto make_df_opts = [&](bool adaptive_off) {
      flyx_open_options oo{};
      oo.max_ctx = 64;
      oo.options = "graphs=1,head_cert=0";
      oo.lookup_plans = -1;
      oo.round_fixed_width = 0;
      oo.round_adaptive_off = adaptive_off ? 1 : 0;
      oo.n_round_drafters = 1;
      oo.round_drafters[0].block_kind = FLYX_BLOCK_DFLASH2;
      oo.round_drafters[0].n_widths = 5;
      oo.round_drafters[0].widths[0] = 1;
      oo.round_drafters[0].widths[1] = 2;
      oo.round_drafters[0].widths[2] = 3;
      oo.round_drafters[0].widths[3] = 5;
      oo.round_drafters[0].widths[4] = 7;
      oo.round_drafters[0].adaptive_checkpoints = 5;
      oo.round_drafters[0].adaptive_max_width = 7;
      return oo;
    };
    auto measure_live_df = [&](bool with_adaptive) -> size_t {
      flyx_open_options oo = make_df_opts(!with_adaptive);
      flyx_bmodel* bm = nullptr;
      require(api->open(&desc, &oo, &bm) == 0 && bm != nullptr, "M5 live DFlash2: open");
      std::vector<flyx_plan*> plans;
      auto add_round = [&](int w, const std::vector<int>& cps) {
        std::vector<flyx_node> nodes;
        if (w > 0) nodes.push_back({FLYX_NODE_DRAFT, 5, w, 0});
        nodes.push_back({FLYX_NODE_RUN, 0, 0, 0});
        nodes.push_back({FLYX_NODE_RUN, 1, 0, 0});
        nodes.push_back({FLYX_NODE_RUN, 2, 0, 0});
        nodes.push_back({FLYX_NODE_TAP, 5, 0, 0});
        nodes.push_back({FLYX_NODE_RUN, 3, 0, 0});
        nodes.push_back({FLYX_NODE_ACCEPT, -1, w, 0});
        nodes.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
        nodes.push_back({FLYX_NODE_CONTEXT, 5, 0, 0});
        const flyx_program prog{FLYX_PHASE_ROUND, w, w + 1, int32_t(nodes.size()), nodes.data(),
                                int32_t(cps.size()), cps.empty() ? nullptr : cps.data(), 0};
        flyx_plan* p = nullptr;
        require(api->lower(bm, &prog, &p) == 0 && p != nullptr, "M5 live DFlash2: lower round");
        plans.push_back(p);
      };
      for (int w : {0, 1, 2, 3, 5, 7}) add_round(w, {});
      if (with_adaptive) add_round(7, {1, 2, 3, 5, 7});
      flyx_seq* seq = nullptr;
      require(api->seq_new(bm, 64, &seq) == 0 && seq != nullptr, "M5 live DFlash2: seq_new");
      const size_t room = graph_room(*seq, true);
      api->seq_free(seq);
      for (auto* p : plans) api->plan_free(p);
      api->close(bm);
      return room;
    };

    flyx_load_estimate e_on{}, e_off{};
    const auto oo_on = make_df_opts(false);
    const auto oo_off = make_df_opts(true);
    require(api->estimate_load(&desc, &oo_on, 8ull << 30, 8ull << 30, &e_on) == 0 &&
                api->estimate_load(&desc, &oo_off, 8ull << 30, 8ull << 30, &e_off) == 0,
            "M5 live DFlash2: estimate_load succeeds");
    const size_t live_off = measure_live_df(false);
    const size_t live_on = measure_live_df(true);
    require(live_on > live_off && e_on.graph_room_bytes > e_off.graph_room_bytes,
            "M5 live sparse DFlash2: adaptive ON increases both live graph_room and pre-open graph_room_bytes");
  }

  // (3) Live #145 separate_gate_up GGML NVFP4 hybrid MoE: pre-open graph_room_bytes matches live hybrid multiplicity
  // (1x mapped vs 1+timed hybrid_fast vs 2+timed hybrid_exact) against open+lowered graph_room(*seq, true).
  if (vmm_supported() && expert_pages_supported() && vmm_granularity() <= (4u << 20)) {
    constexpr int sH = 512, sI = 1024, sE = 16, sV = 64;
    const std::vector<uint16_t> s_emb(size_t(sV) * sH, 0x3c00);
    const std::vector<float> s_norm(size_t(sH), 1.f);
    const std::vector<uint16_t> s_rt(size_t(sE) * sH, 0);
    const std::vector<uint8_t> s_gu(size_t(sE) * sI * (sH / 64) * 36, 0);
    const std::vector<uint8_t> s_dn(size_t(sE) * sH * (sI / 64) * 36, 0);
    flyx_tensor_view t_emb{"emb", FLYX_DT_BF16, 2, {sV, sH}, s_emb.data(), s_emb.size() * 2};
    flyx_tensor_view t_norm{"norm", FLYX_DT_F32, 1, {sH}, s_norm.data(), s_norm.size() * 4};
    flyx_tensor_view t_rt{"rt", FLYX_DT_BF16, 2, {sE, sH}, s_rt.data(), s_rt.size() * 2};
    flyx_tensor_view t_g{"g", FLYX_DT_GGML_NVFP4, 3, {sE, sI, sH}, s_gu.data(), s_gu.size()};
    flyx_tensor_view t_u{"u", FLYX_DT_GGML_NVFP4, 3, {sE, sI, sH}, s_gu.data(), s_gu.size()};
    flyx_tensor_view t_d{"d", FLYX_DT_GGML_NVFP4, 3, {sE, sH, sI}, s_dn.data(), s_dn.size()};
    flyx_weight s_weights[] = {{&t_emb}, {&t_norm}, {&t_rt}, {&t_g}, {&t_u}, {&t_d}};

    flyx_block s_blocks[3]{};
    s_blocks[0].kind = FLYX_BLOCK_EMBED;
    s_blocks[0].embed = {sH, sV, 0, 0, {-1, 0, 0.0, 1e-6}};
    s_blocks[1].kind = FLYX_BLOCK_MOE;
    auto& mb = s_blocks[1].moe;
    mb.hidden = sH;
    mb.inter = sI;
    mb.n_experts = sE;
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
    mb.shared_router = mb.shared_gate = mb.shared_up = mb.shared_down = -1;
    s_blocks[2].kind = FLYX_BLOCK_HEAD;
    s_blocks[2].head = {sH, sV, {1, 0, 0.0, 1e-6}, 0, sV, 0.f, 0};

    flyx_model_desc s_desc{};
    s_desc.hidden = sH;
    s_desc.vocab = sV;
    s_desc.weights = s_weights;
    s_desc.n_weights = 6;
    s_desc.blocks = s_blocks;
    s_desc.n_blocks = 3;

    auto run_sep_mode = [&](const char* opt_str, bool expect_hybrid, bool expect_down, uint64_t* est_out,
                            size_t* live_out, size_t* mult_out) {
      flyx_open_options oo{};
      oo.max_ctx = 64;
      oo.options = opt_str;
      oo.lookup_plans = -1;
      oo.round_fixed_width = -1;
      oo.gpu_experts_plus_one = 5;  // 4 hot / 12 cold mapped experts

      flyx_bmodel* bm = nullptr;
      require(api->open(&s_desc, &oo, &bm) == 0 && bm != nullptr, "M5 live separate_gate_up: open");
      require((bm->offload && bm->offload->hybrid() != nullptr) == expect_hybrid,
              "M5 live separate_gate_up: live hybrid active matches expectation");
      require((bm->offload && bm->offload->has_hybrid_down()) == expect_down,
              "M5 live separate_gate_up: live hybrid_down matches expectation");
      const bool timed = expect_hybrid && bm->opt.expert_hybrid_share == -3 && !bm->ddr.points.empty();
      *mult_out = 1 + size_t(timed) + size_t(expect_down);
      const flyx_node rd_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                    {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
      const flyx_program rd_prog{FLYX_PHASE_ROUND, 0, 1, 5, rd_nodes, 0, nullptr, 0};
      flyx_plan* rd = nullptr;
      flyx_seq* seq = nullptr;
      require(api->lower(bm, &rd_prog, &rd) == 0 && rd != nullptr && api->seq_new(bm, 64, &seq) == 0 && seq != nullptr,
              "M5 live separate_gate_up: lower and seq_new");
      *live_out = graph_room(*seq, true);
      api->seq_free(seq);
      api->plan_free(rd);
      api->close(bm);

      // Estimate after open() populates the DDR cache (if cold) so both paths see the same cached DDR availability;
      // M6 tests the uncached read-only estimate_load() path separately in an isolated temp cache directory.
      flyx_load_estimate est{};
      require(api->estimate_load(&s_desc, &oo, 8ull << 30, 8ull << 30, &est) == 0,
              "M5 live separate_gate_up: estimate_load");
      *est_out = est.graph_room_bytes;
    };

    uint64_t est_map = 0, est_fast = 0, est_exact = 0;
    size_t live_map = 0, live_fast = 0, live_exact = 0;
    size_t mult_map = 0, mult_fast = 0, mult_exact = 0;
    run_sep_mode("graphs=1,head_cert=0,expert_path=mapped,moe_nvfp4_rounds=q8,moe_situ=exact", false, false, &est_map,
                 &live_map, &mult_map);
    run_sep_mode("graphs=1,head_cert=0,expert_path=hybrid,moe_nvfp4_rounds=q8,moe_situ=fast", true, false, &est_fast,
                 &live_fast, &mult_fast);
    run_sep_mode("graphs=1,head_cert=0,expert_path=hybrid,moe_nvfp4_rounds=q8,moe_situ=exact", true, true, &est_exact,
                 &live_exact, &mult_exact);
    // With allows_batch=true and 1 plain round graph, total keep = (mult + 1) * plain_graph.
    require(mult_map == 1 && mult_exact == mult_fast + 1 && live_exact > live_fast && live_fast >= live_map,
            "M5 live separate_gate_up: live graph_room reflects hybrid_timed + hybrid_down");
    require(est_exact > est_fast && (mult_fast > 1 ? est_fast > est_map : est_fast == est_map),
            "M5 live separate_gate_up: pre-open graph_room_bytes matches live separate_gate_up hybrid multiplicity");
  }

  // (4) H2 live split-capable streamed dense load + wide lookup plans (31/47/63): pre-open estimate_load().graph_room_bytes
  // must be nonzero (not suppressed by !allows_graphs), scale with wide lookup plans, track live graph_room(*seq, true),
  // and protect optional-head room under tight VRAM via draft_copy_fits().
  {
    const std::vector<uint16_t> qkv_w(size_t(3 * H) * H, 0);
    const std::vector<uint16_t> o_w(size_t(H) * H, 0);
    const std::vector<uint16_t> gu_w(size_t(2 * I) * H, 0);
    const std::vector<uint16_t> dn_w(size_t(H) * I, 0);
    flyx_tensor_view t_emb{"emb", FLYX_DT_BF16, 2, {V, H}, emb_w.data(), emb_w.size() * 2};
    flyx_tensor_view t_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
    flyx_tensor_view t_q{"q", FLYX_DT_BF16, 2, {H, H}, sq_w.data(), sq_w.size() * 2};
    flyx_tensor_view t_k{"k", FLYX_DT_BF16, 2, {H, H}, sq_w.data(), sq_w.size() * 2};
    flyx_tensor_view t_v{"v", FLYX_DT_BF16, 2, {H, H}, sq_w.data(), sq_w.size() * 2};
    flyx_tensor_view t_o{"o", FLYX_DT_BF16, 2, {H, H}, o_w.data(), o_w.size() * 2};
    flyx_tensor_view t_g{"g", FLYX_DT_BF16, 2, {I, H}, gu_w.data(), size_t(I) * H * 2};
    flyx_tensor_view t_u{"u", FLYX_DT_BF16, 2, {I, H}, gu_w.data(), size_t(I) * H * 2};
    flyx_tensor_view t_d{"d", FLYX_DT_BF16, 2, {H, I}, dn_w.data(), dn_w.size() * 2};
    constexpr int kSplitLayers = 6;
    std::vector<flyx_weight> w;
    w.reserve(2 + kSplitLayers * 7);
    w.push_back(flyx_weight{&t_emb});
    w.push_back(flyx_weight{&t_norm});
    for (int l = 0; l < kSplitLayers; ++l) {
      w.push_back(flyx_weight{&t_q});
      w.push_back(flyx_weight{&t_k});
      w.push_back(flyx_weight{&t_v});
      w.push_back(flyx_weight{&t_o});
      w.push_back(flyx_weight{&t_g});
      w.push_back(flyx_weight{&t_u});
      w.push_back(flyx_weight{&t_d});
    }
    std::vector<flyx_state> st(kSplitLayers);
    for (int l = 0; l < kSplitLayers; ++l) {
      st[size_t(l)].kind = FLYX_STATE_KV;
      st[size_t(l)].layers = 1;
      st[size_t(l)].n_kv = nkv;
      st[size_t(l)].head_dim = hd;
    }
    std::vector<flyx_block> blks(size_t(2 + 2 * kSplitLayers));
    blks[0].kind = FLYX_BLOCK_EMBED;
    blks[0].embed.hidden = H;
    blks[0].embed.vocab = V;
    blks[0].embed.table = 0;
    blks[0].embed.norm = {-1, 0, 0.0, 1e-6};
    auto fill_attn = [&](flyx_block& b, int layer, int base_w) {
      b.kind = FLYX_BLOCK_ATTN;
      b.attn.hidden = H;
      b.attn.n_heads = nh;
      b.attn.n_kv = nkv;
      b.attn.head_dim = hd;
      b.attn.rot_dim = hd;
      b.attn.theta = 10000.0;
      b.attn.norm = {1, 0, 0.0, 1e-5};
      b.attn.q = base_w + 0;
      b.attn.k = base_w + 1;
      b.attn.v = base_w + 2;
      b.attn.o = base_w + 3;
      b.attn.kv = layer;
      b.attn.q_norm = {-1, 0, 0.0, 1e-6};
      b.attn.k_norm = {-1, 0, 0.0, 1e-6};
      b.attn.index_q = b.attn.index_k = b.attn.index_state = -1;
      b.attn.index_q_norm = {-1, 0, 0.0, 1e-6};
      b.attn.index_k_norm = {-1, 0, 0.0, 1e-6};
    };
    auto fill_mlp = [&](flyx_block& b, int base_w) {
      b.kind = FLYX_BLOCK_MLP;
      b.mlp.hidden = H;
      b.mlp.inter = I;
      b.mlp.norm = {1, 0, 0.0, 1e-5};
      b.mlp.gate = base_w + 4;
      b.mlp.up = base_w + 5;
      b.mlp.down = base_w + 6;
    };
    for (int l = 0; l < kSplitLayers; ++l) {
      const int base_w = 2 + l * 7;
      fill_attn(blks[size_t(1 + 2 * l)], l, base_w);
      fill_mlp(blks[size_t(2 + 2 * l)], base_w);
    }
    const int head_idx = 1 + 2 * kSplitLayers;
    blks[size_t(head_idx)].kind = FLYX_BLOCK_HEAD;
    blks[size_t(head_idx)].head.hidden = H;
    blks[size_t(head_idx)].head.vocab = V;
    blks[size_t(head_idx)].head.norm = {1, 0, 0.0, 1e-5};
    blks[size_t(head_idx)].head.w = 0;
    flyx_model_desc sp_desc{};
    sp_desc.hidden = H;
    sp_desc.vocab = V;
    sp_desc.weights = w.data();
    sp_desc.n_weights = int32_t(w.size());
    sp_desc.blocks = blks.data();
    sp_desc.n_blocks = int32_t(blks.size());
    sp_desc.states = st.data();
    sp_desc.n_states = int32_t(st.size());

    auto run_split_case = [&](int32_t lk_narrow, uint8_t lk_wide, uint64_t* est_out, size_t* live_out) {
      flyx_open_options oo{};
      oo.max_ctx = 128;
      oo.options = "graphs=1,head_cert=0,wide=1";
      oo.gpu_layers_plus_one = 2;  // 1 resident dense layer + 5 streamed dense layers -> multi-span split rounds
      oo.lookup_plans = lk_narrow;
      oo.lookup_wide_plans = lk_wide;
      oo.round_fixed_width = 0;
      flyx_load_estimate est{};
      require(api->estimate_load(&sp_desc, &oo, 8ull << 30, 8ull << 30, &est) == 0,
              "H1/H2 live split: estimate_load");
      *est_out = est.graph_room_bytes;

      flyx_bmodel* bm = nullptr;
      require(api->open(&sp_desc, &oo, &bm) == 0 && bm != nullptr, "H1/H2 live split: open");
      require(!bm->allows_graphs() && bm->offload && bm->offload->split_spans() >= 5,
              "H1/H2 live split: streamed dense layers disable monolithic graphs and record >=5 split_spans");
      std::vector<flyx_plan*> plans;
      auto lower_rd = [&](int width, bool given) {
        std::vector<flyx_node> nodes;
        if (given) nodes.push_back({FLYX_NODE_GIVEN, -1, width, 0});
        for (int bi = 0; bi <= head_idx; ++bi) nodes.push_back({FLYX_NODE_RUN, bi, 0, 0});
        nodes.push_back({FLYX_NODE_ACCEPT, -1, width, 0});
        nodes.push_back({FLYX_NODE_COMMIT, -1, 0, 0});
        const flyx_program prog{FLYX_PHASE_ROUND, width, width + 1, int32_t(nodes.size()), nodes.data(), 0, nullptr, 0};
        flyx_plan* p = nullptr;
        require(api->lower(bm, &prog, &p) == 0 && p != nullptr, "H1/H2 live split: lower");
        plans.push_back(p);
      };
      lower_rd(0, false);
      if (lk_narrow > 0) {
        const int nw[] = {3, 7, 15};
        for (int i = 0; i < std::min<int>(lk_narrow, 3); ++i) lower_rd(nw[i], true);
      }
      if (lk_narrow > 0 && lk_wide > 0) {
        const int ww[] = {31, 47, 63};
        for (int i = 0; i < std::min<int>(lk_wide, 3); ++i) lower_rd(ww[i], true);
      }
      flyx_seq* seq = nullptr;
      require(api->seq_new(bm, 128, &seq) == 0 && seq != nullptr, "H1/H2 live split: seq_new");
      *live_out = graph_room(*seq, true);
      api->seq_free(seq);
      for (auto* p : plans) api->plan_free(p);
      api->close(bm);
    };

    uint64_t est_plain = 0, est_narrow = 0, est_wide = 0;
    size_t live_plain = 0, live_narrow = 0, live_wide = 0;
    run_split_case(-1, 0, &est_plain, &live_plain);
    run_split_case(3, 0, &est_narrow, &live_narrow);
    run_split_case(3, 3, &est_wide, &live_wide);
    require(est_plain > 0 && live_plain > 0 && est_narrow > est_plain && live_narrow > live_plain &&
                est_wide > est_narrow && live_wide > live_narrow,
            "H1/H2 live split: pre-open and live split-round graph room are nonzero and grow with narrow+wide lookup");
    // Pre-open estimate must cover the independently counted live split-round graph room (including per-span
    // first-fork overhead) without wild inflation.
    require(est_plain >= live_plain && est_narrow >= live_narrow && est_wide >= live_wide &&
                est_wide <= live_wide * 2,
            "H1/H2 live split: pre-open graph_room_bytes covers independently counted live split-round graph_room");
    // Tight optional-head room check derived from independently counted live_wide (not est_wide):
    // reserving est_wide must reject an optional copy that crowds live split-round graph room.
    flyx_open_options oo_tight{};
    oo_tight.device_reserve = 0;
    oo_tight.device_reserve_set = 1;
    const uint64_t copy_need = 32ull << 20;
    const size_t tight_free = size_t(copy_need + live_wide - 1);
    require(draft_copy_fits(tight_free, 16ull << 30, 0, &oo_tight, 0, 0, copy_need) &&
                !draft_copy_fits(tight_free, 16ull << 30, 0, &oo_tight, 0, est_wide, copy_need),
            "H1/H2 live split: reserving split-round graph_room rejects optional head copy crowding live_wide");
  }
}

// Optional 1-bit draft head copies (make_draft_weights) honor opts->device_reserve and graph_room so tight VRAM
// budgets (including Windows WDDM reserve and --vram-reserve) skip them cleanly without allocating or throwing.
void draft_weights_respects_reserve() {
  size_t free_vram = 0, total_vram = 0;
  if (!gpu_memory(&free_vram, &total_vram) || total_vram == 0) return;

  auto make_model = []() {
    auto m = std::make_unique<flyx_bmodel>();
    HeadBlock h{};
    h.vocab = std::max(4096, kDraftPickFloats);
    h.hidden = 128;
    h.w = m->alloc<bf16>(size_t(h.vocab) * size_t(h.hidden));
    CK(cudaMemset(h.w, 0, size_t(h.vocab) * size_t(h.hidden) * sizeof(bf16)));
    MtpBlock mtp{};
    mtp.head = 0;
    m->blocks.emplace_back(h);
    m->blocks.emplace_back(mtp);
    m->mtp_block = 1;
    return m;
  };

  {  // Tight device_reserve leaves no room for optional 1-bit draft head: skipped cleanly.
    auto m = make_model();
    const size_t before = m->bytes;
    flyx_open_options opts{};
    opts.device_reserve = free_vram > (1ull << 20) ? free_vram - (1ull << 20) : free_vram;
    opts.prefill_rows = 256;
    make_draft_weights(m.get(), &opts, 2ull << 20);
    const auto& h = std::get<HeadBlock>(m->blocks[0]);
    require(h.coarse.bits == nullptr && m->bytes == before,
            "tight device_reserve skips optional 1-bit draft head without allocating");
  }
  {  // Tight graph_room alone also skips optional 1-bit draft head.
    auto m = make_model();
    const size_t before = m->bytes;
    flyx_open_options opts{};
    opts.device_reserve = 1ull << 20;
    opts.prefill_rows = 64;
    make_draft_weights(m.get(), &opts, free_vram);
    const auto& h = std::get<HeadBlock>(m->blocks[0]);
    require(h.coarse.bits == nullptr && m->bytes == before,
            "tight graph_room skips optional 1-bit draft head without allocating");
  }
  {  // Generous room allocates optional 1-bit draft head normally.
    auto m = make_model();
    flyx_open_options opts{};
    opts.device_reserve = 1ull << 20;
    opts.prefill_rows = 64;
    const size_t need = sign_head_bytes(std::max(4096, kDraftPickFloats), 128);
    if (free_vram > device_reserve_floor() + need + (16ull << 20)) {
      make_draft_weights(m.get(), &opts, 0);
      const auto& h = std::get<HeadBlock>(m->blocks[0]);
      require(h.coarse.bits != nullptr, "generous VRAM allocates optional 1-bit draft head");
    }
  }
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
    options.pinned_host_mb = int((mapped.pinned_bytes >> 20) - 1);  // a MiB or more short of the mapped pages
    auto planned = [&](uint64_t held) {
      try {
        const auto p = plan_offload(desc, options, held);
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
    options.pinned_host_mb = int((cpu.pinned_bytes + mapped.pinned_bytes) / 2 >> 20);
    const auto tight = plan_offload(desc, options);
    require(!tight.direct && tight.pinned_bytes <= (uint64_t(options.pinned_host_mb) << 20),
            "mapped experts past the pinned budget take the CPU path within it");
    require(tight.cpu_why.find("pinned host memory budget") != std::string::npos,
            ("the CPU path past the pinned budget says so: " + tight.cpu_why).c_str());
    // A budget pinned_host_mb fixes is the model's own: an estimate taken while another model holds pins (the
    // engine's next split, its model closed first) plans what the open will, those pins not added to the cap.
    const uint64_t tight_budget = uint64_t(options.pinned_host_mb) << 20;
    const auto held = plan_offload(desc, options, mapped.pinned_bytes - tight_budget + (1u << 20));
    require(!held.direct && held.pinned_bytes == tight.pinned_bytes,
            "a fixed pinned budget is not raised by the pins of a model open now: the open's plan");
    options.pinned_host_mb = int((mapped.pinned_bytes >> 20) + 1);
    require(plan_offload(desc, options).direct, "a pinned budget that holds the host pages keeps the mapped path");
    options.pinned_host_mb = -1;
  }
  // No expert resident stays mapped: every page in host memory, read by the GPU's kernels (every split the same
  // tokens).  The CPU path, whose arithmetic makes the tokens depend on the split, is expert_direct=0's, or where the
  // driver maps no pages (VMM off for the process), and the plan says why.
  options.gpu_experts = 0;
  if (expert_pages_supported()) {
    const auto none = plan_offload(desc, options);
    require(none.direct && !none.cold.pairs && none.cpu_why.empty() && !none.resident_expert_bytes,
            "no expert resident stays on mapped pages");
    vmm_fallback_for_test(true);
    const auto no_vmm = plan_offload(desc, options);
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
    sblk.moe.separate_gate_up = 1;
    sblk.moe.gate = 1;
    sblk.moe.up = 2;
    sblk.moe.down = 3;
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
  struct Case { int dtype, file_row, device_row; bool packed, scale; };
  for (const auto& c : {
           Case{FLYX_DT_GGML_Q4_K, 144, 148, true, false}, Case{FLYX_DT_GGML_Q4_K, 144, 148, true, true},
           Case{FLYX_DT_GGML_Q4_K, 144, 512, false, true}, Case{FLYX_DT_GGML_Q8_0, 272, 272, true, false},
           Case{FLYX_DT_GGML_NVFP4, 144, 144, true, false}, Case{FLYX_DT_GGML_NVFP4, 144, 144, false, true},
           Case{FLYX_DT_F32, 1024, 512, true, true}, Case{FLYX_DT_BF16, 512, 512, true, false}}) {
    std::vector<uint8_t> data(e * 2 * k * c.file_row);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i % 31);
    float scales[e] = {1.f, 2.f};
    flyx_tensor_view gu{"gate_up", c.dtype, 3, {e, 2 * k, k}, data.data(), data.size()};
    flyx_tensor_view down{"down", c.dtype, 3, {e, k, k}, data.data(), data.size() / 2};
    flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {e, k}, data.data(), e * k * 2};
    flyx_tensor_view s{"scales", FLYX_DT_F32, 1, {e}, scales, sizeof(scales)};
    flyx_weight weights[] = {
        {&gu, nullptr, c.scale ? &s : nullptr}, {&down, nullptr, c.scale ? &s : nullptr}, {&router}};
    if (c.dtype == FLYX_DT_GGML_Q8_0) weights[0].activations = weights[1].activations = FLYX_ACT_Q8;
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    b.moe.hidden = b.moe.inter = k;
    b.moe.n_experts = e;
    b.moe.top_k = 2;
    b.moe.router = 2;
    b.moe.router_bias = -1;
    b.moe.down = 1;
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
      opts.gpu_experts_plus_one = flyx_encode_cap(hot);
      flyx_load_estimate est{};
      require(estimate_load(&d, &opts, 0, 0, &est) == 0, "estimate complete expert pair");
      BackendOptions options;
      options.packed_blocks = c.packed;
      options.gpu_experts = hot;
      options.expert_path_cache = "0";
      resolve_nvfp4_decode(d, &options);
      resolve_expert_path(d, &options);  // as the load does (expert_path=auto: NVFP4 experts on this machine's path)
      flyx_bmodel m(options);
      m.packing = true;
      auto plan = plan_offload(d, m.opt);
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
      if (hot == 1) {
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
    OffloadPlan wide;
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
  flyx_load_estimate cold{}, held{};
  opts.ple_placement = FLYX_PLE_DISK;
  require(estimate_load(&d, &opts, 0, 0, &cold) == 0 && cold.ple_placement == FLYX_PLE_DISK,
          "estimate cold experts beside a PLE table on disk");
  opts.ple_placement = FLYX_PLE_HOST;
  require(estimate_load(&d, &opts, 0, 0, &held) == 0 && held.ple_placement == FLYX_PLE_HOST,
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
    require(estimate_load(&d, &opts, 0, 0, &est) == 0 && est.ple_placement == placement,
            "a PLE table on the host takes the room the cold experts leave");
    require(est.offload_pinned_bytes == cold.offload_pinned_bytes &&
                est.offload_pageable_bytes == (placement == FLYX_PLE_HOST ? held : cold).offload_pageable_bytes,
            "a PLE table on the host counts in the host storage the load needs");
  }
  opts.ple_host_room = table.size();
  opts.ple_hot_bytes = 1000;
  flyx_load_estimate hybrid{};
  require(estimate_load(&d, &opts, 0, 0, &hybrid) == 0 && hybrid.ple_placement == FLYX_PLE_HYBRID &&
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
    require(estimate_load(&d, &opts, 0, 0, &est) == 0 && est.ple_placement == placement,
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
// error go, as it does its others, nothing kept, and the next session is made.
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
  qsa_collect_fault_for_test(int(cudaErrorMemoryAllocation));
  std::string thrown;
  try {
    api->seq_free(seq);
  } catch (const std::exception& e) {
    thrown = e.what();
  }
  require(thrown.empty() && cudaGetLastError() == cudaSuccess,
          ("seq_free lets a copy refused for memory go (" + thrown + ")").c_str());
  seq = nullptr;
  require(api->seq_new(m, 1024, &seq) == 0 && seq != nullptr, "the next session is made");
  api->seq_free(seq);
  api->close(m);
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

  {  // offload_stream_bytes tracks logical streamed dense images (excluding bounce-ring staging capacity).
    constexpr int bh = 512;  // 7 BF16 matrices * 512*512*2 B = 3.5 MiB/layer; 2 layers = 7 MiB > 4 MiB ring
    std::vector<uint16_t> bvals(bh * bh, 0x3f80);
    const flyx_tensor_view bview{"dense_big", FLYX_DT_BF16, 2, {bh, bh}, bvals.data(), bvals.size() * 2};
    std::vector<flyx_weight> bweights(14, flyx_weight{&bview});
    std::vector<flyx_block> bblocks(4);
    for (int i = 0; i < 2; ++i) {
      const int w = 7 * i;
      bblocks[2 * i].kind = FLYX_BLOCK_ATTN;
      bblocks[2 * i].attn.q = w;
      bblocks[2 * i].attn.k = w + 1;
      bblocks[2 * i].attn.v = w + 2;
      bblocks[2 * i].attn.o = w + 3;
      bblocks[2 * i].attn.hidden = bblocks[2 * i].attn.head_dim = bh;
      bblocks[2 * i].attn.n_heads = bblocks[2 * i].attn.n_kv = 1;
      bblocks[2 * i + 1].kind = FLYX_BLOCK_MLP;
      bblocks[2 * i + 1].mlp.gate = w + 4;
      bblocks[2 * i + 1].mlp.up = w + 5;
      bblocks[2 * i + 1].mlp.down = w + 6;
      bblocks[2 * i + 1].mlp.hidden = bblocks[2 * i + 1].mlp.inter = bh;
    }
    flyx_model_desc bd{};
    bd.blocks = bblocks.data();
    bd.n_blocks = int(bblocks.size());
    bd.weights = bweights.data();
    bd.n_weights = int(bweights.size());
    flyx_open_options o_pin{}, o_bounce{}, o_all{};
    o_pin.gpu_layers_plus_one = flyx_encode_cap(0);
    o_pin.options = "pinned_host_mb=64";
    o_bounce.gpu_layers_plus_one = flyx_encode_cap(0);
    o_bounce.options = "pinned_host_mb=5";  // < 7 MiB host images, >= 4 MiB ring -> triggers bounce_layers
    o_all.gpu_layers_plus_one = flyx_encode_cap(2);
    flyx_load_estimate e_pin{}, e_bounce{}, e_all{};
    require(estimate_load(&bd, &o_pin, 0, 0, &e_pin) == 0 && estimate_load(&bd, &o_bounce, 0, 0, &e_bounce) == 0 &&
                estimate_load(&bd, &o_all, 0, 0, &e_all) == 0,
            "estimate_load dense stream pinned vs bounced");
    require(e_pin.offload_stream_bytes > 0 && e_pin.offload_stream_bytes == e_pin.offload_pinned_bytes &&
                e_pin.offload_pageable_bytes == 0,
            "pinned dense stream reports exact offload_stream_bytes");
    require(e_bounce.offload_pageable_bytes == e_pin.offload_stream_bytes && e_bounce.offload_pinned_bytes > 0 &&
                e_bounce.offload_stream_bytes == e_pin.offload_stream_bytes &&
                e_bounce.offload_stream_bytes < e_bounce.offload_pinned_bytes + e_bounce.offload_pageable_bytes,
            "bounced dense stream excludes bounce-ring pinned capacity from offload_stream_bytes");
    require(e_all.offload_stream_bytes == 0, "fully resident dense layers report 0 offload_stream_bytes");
  }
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

  // The load's NVFP4 decode (resolve_nvfp4_decode): q8x on an NVFP4 expert file (GGUF NVFP4 experts, Q8_0 beside
  // them), the defaults before it on a file of other GGML experts (UD-Q2_K_XL's Q2_K gate|up beside NVFP4 down); a
  // given option keeps its value and the rest follow q8x where it still holds; moe_vec counts as the rounds given.
  {
    flyx_tensor_view views[4] = {};
    flyx_weight weights[4] = {};
    for (int i = 0; i < 4; ++i) weights[i].t = &views[i];
    flyx_block blocks[2];
    std::memset(blocks, 0, sizeof(blocks));
    for (int i = 0; i < 2; ++i) {
      blocks[i].kind = FLYX_BLOCK_MOE;
      blocks[i].moe.gate_up = 2 * i, blocks[i].moe.down = 2 * i + 1, blocks[i].moe.gate = blocks[i].moe.up = -1;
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
    const Want q8x{kNvfp4RoundsQ8, true, true, true}, before{kNvfp4RoundsMma, false, false, false};
    layers(FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q8_0);
    require(is(load(""), q8x) && std::get<4>(load("")).rfind("q8x", 0) == 0,
            "NVFP4 decode: an NVFP4 expert file (NVFP4 and Q8_0 experts) takes q8x and moe_pairs_f16 by default");
    weights[2].activations = FLYX_ACT_FORMAT;
    require(is(load(""), q8x) && std::get<4>(load("")).rfind("not q8x", 0) == 0,
            "NVFP4 decode: exact Q8_0 inputs keep the GPU defaults without advertising placement invariance");
    weights[2].activations = FLYX_ACT_Q8;
    require(is(load("blocks=bf16"), q8x) && std::get<4>(load("blocks=bf16")).rfind("not q8x", 0) == 0,
            "NVFP4 decode: a Q8_0 projection expanded to BF16 cannot advertise placement invariance");
    require(is(load("moe_nvfp4_rounds=mma"), {kNvfp4RoundsMma, false, false, true}) &&
                is(load("moe_vec=1"), {kNvfp4RoundsMma, false, false, true}) &&
                is(load("moe_situ=fast"), {kNvfp4RoundsQ8, false, false, true}) &&
                is(load("expert_cpu_order=ggml"), {kNvfp4RoundsQ8, true, false, true}) &&
                is(load("moe_nvfp4_rounds=vec"), {kNvfp4RoundsVec, false, false, true}) &&
                is(load("moe_pairs_f16=0"), {kNvfp4RoundsQ8, true, true, false}) &&
                is(load("moe_pairs_f16=auto"), q8x),
            "NVFP4 decode: a given option keeps its value; the rest follow q8x only where it holds");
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
              (std::string("NVFP4 decode: the defaults before q8x, and no exact SiTU or auto f16 pairs: ") + what)
                  .c_str());
    }
    // Separate gate/up NVFP4 blocks (separate_gate_up = 1) resolve to q8x and moe_pairs_f16=1 too.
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
                  o.expert_cpu_gpu_order && o.kernels.moe_pairs_f16 && why.rfind("q8x", 0) == 0,
              "NVFP4 decode: separate_gate_up NVFP4 blocks resolve to q8x and moe_pairs_f16");
    }
  }

  // The options' own values: strict.
  for (const char* bad : {"sc_cluster=2", "moe_vec=2", "warm=8", "warm=-1", "expert_prefetch=3", "guess=16",
                          "guess_k=-1", "side_kv=yes", "warm=", "expert_hybrid_share=101",
                          "expert_hybrid_share=-4", "expert_hybrid_share=", "moe_nvfp4_rounds=1",
                          "moe_nvfp4_rounds=", "moe_vec_rounds=vec", "moe_pairs_f16=2", "moe_pairs_f16="}) {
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
    require(warm_mapped == -1 && host_alloc_calls == 1 && register_calls == 0 && cudaPeekAtLastError() == cudaSuccess &&
                why.find("not tried: the device reads registered pages at another address") != std::string::npos,
            ("an arena refused as already mapped on a device that reads registered pages elsewhere: none registered, "
             "the sequence refused saying so (" + why + ")")
                .c_str());
  }
  require(host_alloc_left != nullptr && unknown_to_cuda(host_alloc_left), "the refused call's memory freed");
  // Both refused for want of memory: the sequence refused (-1: host memory, not the device's), saying what was refused,
  // with nothing left behind; the next sequence is made as before, in the driver's allocation.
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
  require(refused_rc == -1 && refused == nullptr && register_calls == (reads_registered ? 1 : 0) &&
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
  require(moved_rc == -1 && refused == nullptr && register_calls == 1 && device_pointer_calls == 1 &&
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

void gather_rows_shrink_on_plan_free() {
  using namespace flyx::cuda;
  constexpr int H = 256, I = 256, V = 64, E = 8;
  std::vector<uint16_t> embed_w(size_t(V) * H, 0x3c00);
  std::vector<uint16_t> norm_w(H, 0x3f80);
  std::vector<uint16_t> router_w(size_t(E) * H, 0x3c00);
  std::vector<uint16_t> gu_w(size_t(E) * 2 * I * H, 0x3c00);
  std::vector<uint16_t> down_w(size_t(E) * H * I, 0x3c00);
  std::vector<uint16_t> head_w(size_t(V) * H, 0x3c00);

  flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_BF16, 1, {H}, norm_w.data(), norm_w.size() * 2};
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
  flyx_open_options opts{};
  opts.options = "head_cert=0,blocks=bf16,expert_profile=0";
  opts.gpu_experts_plus_one = flyx_encode_cap(4);
  flyx_bmodel* m = nullptr;
  require(api->open(&d, &opts, &m) == 0 && m != nullptr, "open tiny MoE model for gather_rows_shrink_on_plan_free");
  flyx_plan *rd0 = nullptr, *rd3 = nullptr, *rd15 = nullptr;
  auto cleanup = [&]() {
    if (rd15) api->plan_free(rd15);
    if (rd3) api->plan_free(rd3);
    if (rd0) api->plan_free(rd0);
    if (m) api->close(m);
  };
  try {
    if (!m->offload || !m->offload->maps_experts()) {
      cleanup();
      return;
    }
    const flyx_seq_layout layout{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
    const flyx_node rd0_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                   {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
    const flyx_program rd0_prog{FLYX_PHASE_ROUND, 0, 1, 5, rd0_nodes, 0, nullptr, 0};
    const flyx_node rd3_nodes[] = {{FLYX_NODE_GIVEN, -1, 3, 0}, {FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0},
                                   {FLYX_NODE_RUN, 2, 0, 0}, {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
    const flyx_program rd3_prog{FLYX_PHASE_ROUND, 3, 4, 6, rd3_nodes, 0, nullptr, 0};
    const flyx_node rd15_nodes[] = {{FLYX_NODE_GIVEN, -1, 15, 0}, {FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0},
                                    {FLYX_NODE_RUN, 2, 0, 0}, {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
    const flyx_program rd15_prog{FLYX_PHASE_ROUND, 15, 16, 6, rd15_nodes, 0, nullptr, 0};

    require(api->lower(m, &rd0_prog, &rd0) == 0, "lower w=0 round");
    flyx_seq_size sz0{};
    require(api->seq_size(m, &layout, &sz0) == 0, "seq_size with w=0 only");
    require(m->offload->mapped_experts().gather_rows() == 1 && m->offload->mapped_experts().planned_rows() == 1,
            "w=0 only plans 1 gather row (R==1 gather) and 1 planned row");

    require(api->lower(m, &rd3_prog, &rd3) == 0 && api->lower(m, &rd15_prog, &rd15) == 0,
            "lower w=3 and w=15 given rounds");
    flyx_seq_size sz16{};
    require(api->seq_size(m, &layout, &sz16) == 0, "seq_size with w=15");
    require(m->offload->mapped_experts().gather_rows() == 16 && m->offload->mapped_experts().planned_rows() == 1 &&
                sz16.device > sz0.device,
            "w=15 given plan sets gather_rows=16, keeps planned_rows=1, and increases seq_size");

    api->plan_free(rd15);
    rd15 = nullptr;
    flyx_seq_size sz4{};
    require(api->seq_size(m, &layout, &sz4) == 0, "seq_size after freeing w=15");
    require(m->offload->mapped_experts().gather_rows() == 4 && m->offload->mapped_experts().planned_rows() == 1 &&
                sz4.device < sz16.device && sz4.device > sz0.device,
            "freeing w=15 shrinks gather_rows to 4 (planned_rows stays 1) and reduces seq_size");

    api->plan_free(rd3);
    rd3 = nullptr;
    flyx_seq_size sz_back{};
    require(api->seq_size(m, &layout, &sz_back) == 0, "seq_size after freeing w=3");
    require(m->offload->mapped_experts().gather_rows() == 1 && m->offload->mapped_experts().planned_rows() == 1 &&
                sz_back.device == sz0.device,
            "freeing w=3 shrinks gather_rows back to 1 and restores plain seq_size");

    api->plan_free(rd0);
    rd0 = nullptr;
    require(m->offload->mapped_experts().gather_rows() == 0 && m->offload->mapped_experts().planned_rows() == 0,
            "freeing w=0 shrinks gather_rows and planned_rows to 0");
    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}

// ABI 86 real-CUDA mapped-expert offload metrics:
// 1) estimate_load::graph_room_bytes reflects flyx_open_options::lookup_plans (-1 < 3).
// 2) memory() on a fresh mapped open without profile reports mapped_read_bytes_per_ms > 0,
//    mapped_resident_visit_ms > 0, and mapped_cold_host_share == -1.0 (unmeasured sentinel).
// 3) memory() with an expert_prior whose cold experts all have score 0 reports mapped_cold_host_share == 0.0 (true 0).
// 4) memory() with partial cold scores across a looped layer (2 visits) and an unlooped layer (1 visit) weights
//    per-layer cold share linearly by visits * top_k rather than visits^2 pooling.
void mapped_offload_abi_metrics() {
  if (!vmm_supported() || !expert_pages_supported() || vmm_granularity() > (4u << 20)) {
    std::printf("  skip mapped_offload_abi_metrics: the driver maps no expert pages at <= 4 MiB granularity\n");
    return;
  }
  constexpr int H = 256, I = 512, E = 32, V = 64;
  const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
  const std::vector<float> norm_w(H, 1.f);
  const std::vector<uint16_t> router_w(size_t(E) * H, 0);
  const std::vector<uint16_t> gu0_w(size_t(E) * 2 * I * H, 0);
  const std::vector<uint16_t> down0_w(size_t(E) * H * I, 0);
  const std::vector<uint16_t> gu1_w(size_t(E) * 2 * I * H, 0);
  const std::vector<uint16_t> down1_w(size_t(E) * H * I, 0);
  const std::vector<uint16_t> head_w(size_t(V) * H, 0);

  std::array<uint16_t, E> prior0{}, prior1{};
  flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
  flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
  flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
  flyx_tensor_view tv_gu0{"gate_up0", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu0_w.data(), gu0_w.size() * 2};
  flyx_tensor_view tv_down0{"down0", FLYX_DT_BF16, 3, {E, H, I}, down0_w.data(), down0_w.size() * 2};
  flyx_tensor_view tv_gu1{"gate_up1", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu1_w.data(), gu1_w.size() * 2};
  flyx_tensor_view tv_down1{"down1", FLYX_DT_BF16, 3, {E, H, I}, down1_w.data(), down1_w.size() * 2};
  flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
  flyx_weight weights[] = {{&tv_embed}, {&tv_norm},  {&tv_router}, {&tv_gu0},
                           {&tv_down0}, {&tv_gu1},   {&tv_down1},  {&tv_head}};

  auto make_moe = [&](int gu_idx, int down_idx, const uint16_t* prior) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    auto& mb = b.moe;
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
    mb.gate_up = gu_idx;
    mb.down = down_idx;
    mb.post_conv = mb.res_query = mb.sconv = -1;
    mb.loop_ctrl_down = mb.loop_ctrl_gain = mb.loop_ctrl_forget = -1;
    mb.expert_prior = prior;
    return b;
  };

  flyx_block blocks[5]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  // Layer 0 (weights 3,4) is visited twice (blocks 1 and 3); Layer 1 (weights 5,6) is visited once (block 2).
  blocks[1] = make_moe(3, 4, prior0.data());
  blocks[2] = make_moe(5, 6, prior1.data());
  blocks[3] = make_moe(3, 4, prior0.data());
  blocks[4].kind = FLYX_BLOCK_HEAD;
  blocks[4].head = {H, V, {1, 0, 0.0, 1e-6}, 7, V, 0.f, 0};

  flyx_model_desc d{};
  d.hidden = H;
  d.vocab = V;
  d.weights = weights;
  d.n_weights = 8;
  d.blocks = blocks;
  d.n_blocks = 5;

  const flyx_backend_api* api = flyx_backend_get_api();
  // 1) estimate_load prices lookup_plans (-1 vs 3) into graph_room_bytes on a mapped MoE model.
  {
    flyx_open_options oo_no_lk{}, oo_lk3{};
    oo_no_lk.options = oo_lk3.options = "head_cert=0,blocks=bf16,graphs=1";
    oo_no_lk.gpu_experts_plus_one = oo_lk3.gpu_experts_plus_one = flyx_encode_cap(E / 2);
    oo_no_lk.lookup_plans = -1;
    oo_lk3.lookup_plans = 3;
    flyx_load_estimate est_no_lk{}, est_lk3{};
    require(api->estimate_load(&d, &oo_no_lk, 8ull << 30, 8ull << 30, &est_no_lk) == 0 &&
                api->estimate_load(&d, &oo_lk3, 8ull << 30, 8ull << 30, &est_lk3) == 0,
            "mapped_offload_abi_metrics: estimate_load succeeds");
    require(est_no_lk.graph_room_bytes > 0 && est_lk3.graph_room_bytes > est_no_lk.graph_room_bytes,
            "mapped_offload_abi_metrics: lookup_plans=3 increases graph_room_bytes over lookup_plans=-1");
  }

  const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-loader-test-abi67-metrics";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  auto query_mem = [&](const std::string& opt_str) {
    flyx_open_options opts{};
    opts.options = opt_str.c_str();
    opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, "mapped_offload_abi_metrics: open mapped MoE model");
    flyx_memory_info mi{};
    require(api->memory(m, &mi) == 0, "mapped_offload_abi_metrics: memory() succeeds");
    api->close(m);
    return mi;
  };

  // 2) Unmeasured (expert_profile=0): mapped_cold_host_share == -1.0, mapped_cold_bytes_per_token == -1.0,
  //    read rate and resident visit/token time > 0.
  {
    const flyx_memory_info mi = query_mem("head_cert=0,blocks=bf16,expert_profile=0");
    require(mi.mapped_read_bytes_per_ms > 0.0,
            "mapped_offload_abi_metrics: measure_reads() reports positive mapped_read_bytes_per_ms");
    require(mi.mapped_resident_visit_ms > 0.0,
            "mapped_offload_abi_metrics: measure_reads() reports positive mapped_resident_visit_ms");
    require(mi.mapped_resident_ms_per_token >= mi.mapped_resident_visit_ms,
            "mapped_offload_abi_metrics: mapped_resident_ms_per_token sums matching-shape visits");
    require(mi.mapped_cold_host_share == -1.0,
            "mapped_offload_abi_metrics: unmeasured mapped_cold_host_share returns -1.0 sentinel");
    require(mi.mapped_cold_bytes_per_token == -1.0,
            "mapped_offload_abi_metrics: unmeasured mapped_cold_bytes_per_token returns -1.0 sentinel");
  }

  // 3) True measured zero cold share: hot half has score 1000, cold half has score 0 -> share == 0.0, bytes == 0.0.
  for (int e = 0; e < E; ++e) {
    prior0[size_t(e)] = e < E / 2 ? 0 : 1000;
    prior1[size_t(e)] = e < E / 2 ? 0 : 1000;
  }
  {
    const flyx_memory_info mi = query_mem("head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string());
    require(mi.mapped_cold_host_share == 0.0,
            "mapped_offload_abi_metrics: all-resident scored prior reports true 0.0 (not -1.0)");
    require(mi.mapped_cold_bytes_per_token == 0.0,
            "mapped_offload_abi_metrics: all-resident scored prior reports true 0.0 cold bytes/token");
  }

  // 4) Looped (visits=2, cold share 0.25) + unlooped (visits=1, cold share 0.0):
  //    Linear weighting by visits*top_k gives (2*0.25 + 1*0.0) / (2 + 1) = 1/6 (~0.1667),
  //    and exact cold bytes/token equals 2 * top_k * 0.25 * expert_stride.
  for (int e = 0; e < E; ++e) {
    prior0[size_t(e)] = e < E / 2 ? 100 : 300;
    prior1[size_t(e)] = e < E / 2 ? 0 : 400;
  }
  {
    const flyx_memory_info mi = query_mem("head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string());
    require(std::abs(mi.mapped_cold_host_share - (1.0 / 6.0)) < 1e-4,
            "mapped_offload_abi_metrics: looped layer cold_host_share weighted linearly by visits (expected 1/6)");
    const double expert_stride = double(gu0_w.size() + down0_w.size()) * sizeof(uint16_t) / double(E);
    const double want_cold_bytes = 2.0 * 4.0 * 0.25 * expert_stride;
    require(std::abs(mi.mapped_cold_bytes_per_token - want_cold_bytes) <= 1e-2 * want_cold_bytes,
            "mapped_offload_abi_metrics: mapped_cold_bytes_per_token matches exact per-bank visits*top_k*cold*stride");
  }

  // 5) Partial observation: bank 0 scored, bank 1 all-zero (unobserved with host pages) -> must return -1.0
  //    for both cold_host_share and cold_bytes_per_token rather than silently dropping the unobserved bank.
  for (int e = 0; e < E; ++e) {
    prior0[size_t(e)] = e < E / 2 ? 100 : 300;
    prior1[size_t(e)] = 0;
  }
  {
    const flyx_memory_info mi = query_mem("head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string());
    require(mi.mapped_cold_host_share == -1.0,
            "mapped_offload_abi_metrics: partial observation returns -1.0 cold_host_share");
    require(mi.mapped_cold_bytes_per_token == -1.0,
            "mapped_offload_abi_metrics: partial observation returns -1.0 cold_bytes_per_token");
  }

  // 6) Aliased bank with mixed top_k (block 1 top_k=2, block 3 top_k=6 -> sum 8, not visits*last=12):
  //    Bank 0 (cold 0.25) has 2+6=8 routed slots; bank 1 (cold 0.0) has 4 routed slots.
  //    cold_host_share == (8*0.25)/(8+4) = 1/6, cold_bytes_per_token == 8 * 0.25 * expert_stride.
  for (int e = 0; e < E; ++e) {
    prior0[size_t(e)] = e < E / 2 ? 100 : 300;
    prior1[size_t(e)] = e < E / 2 ? 0 : 400;
  }
  blocks[1].moe.top_k = 2;
  blocks[3].moe.top_k = 6;
  {
    const flyx_memory_info mi = query_mem("head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string());
    require(std::abs(mi.mapped_cold_host_share - (1.0 / 6.0)) < 1e-4,
            "mapped_offload_abi_metrics: aliased bank with mixed top_k sums per-visit top_k (expected 1/6)");
    const double expert_stride = double(gu0_w.size() + down0_w.size()) * sizeof(uint16_t) / double(E);
    const double want_cold_bytes = 8.0 * 0.25 * expert_stride;
    require(std::abs(mi.mapped_cold_bytes_per_token - want_cold_bytes) <= 1e-2 * want_cold_bytes,
            "mapped_offload_abi_metrics: aliased bank with mixed top_k weights cold bytes by sum(top_k)=8");
  }
  blocks[1].moe.top_k = 4;
  blocks[3].moe.top_k = 4;

  // 7) Draft-only HC/MTP MoE block (same shape as target MoE, with its own unmeasured/all-cold bank):
  //    must be excluded from mapped_cold_host_share, mapped_cold_bytes_per_token, and mapped_resident_ms_per_token.
  {
    const flyx_memory_info base_mi = query_mem("head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string());
    constexpr int S = 2, R = 8, W = S * H;
    const std::vector<uint16_t> mtp_gu(size_t(E) * 2 * I * H, 0);
    const std::vector<uint16_t> mtp_down(size_t(E) * H * I, 0);
    const std::vector<uint16_t> mtp_fc(size_t(H) * 2 * H, 0);
    const std::vector<uint16_t> mtp_q(size_t(H) * H, 0);
    const std::vector<float> hc_norm(W, 1.f);
    const std::vector<uint16_t> hc_down(size_t(R) * W, 0);
    const std::vector<uint16_t> hc_up(size_t(W) * R, 0);
    const std::vector<uint16_t> hc_inject(size_t(S) * W, 0);
    std::array<uint16_t, E> prior_mtp{};
    for (int e = 0; e < E; ++e) prior_mtp[size_t(e)] = 0;  // unobserved draft bank must NOT poison target metrics
    flyx_tensor_view tv_mgu{"mtp_gu", FLYX_DT_BF16, 3, {E, 2 * I, H}, mtp_gu.data(), mtp_gu.size() * 2};
    flyx_tensor_view tv_mdn{"mtp_dn", FLYX_DT_BF16, 3, {E, H, I}, mtp_down.data(), mtp_down.size() * 2};
    flyx_tensor_view tv_mfc{"mtp_fc", FLYX_DT_BF16, 2, {H, 2 * H}, mtp_fc.data(), mtp_fc.size() * 2};
    flyx_tensor_view tv_mq{"mtp_q", FLYX_DT_BF16, 2, {H, H}, mtp_q.data(), mtp_q.size() * 2};
    flyx_tensor_view tv_hcn{"hc_n", FLYX_DT_F32, 1, {W}, hc_norm.data(), hc_norm.size() * 4};
    flyx_tensor_view tv_hcd{"hc_d", FLYX_DT_BF16, 2, {R, W}, hc_down.data(), hc_down.size() * 2};
    flyx_tensor_view tv_hcu{"hc_u", FLYX_DT_BF16, 2, {W, R}, hc_up.data(), hc_up.size() * 2};
    flyx_tensor_view tv_hci{"hc_i", FLYX_DT_BF16, 2, {S, W}, hc_inject.data(), hc_inject.size() * 2};
    flyx_weight mweights[] = {{&tv_embed}, {&tv_norm},  {&tv_router}, {&tv_gu0},  {&tv_down0}, {&tv_gu1},
                              {&tv_down1}, {&tv_head},  {&tv_mgu},    {&tv_mdn},  {&tv_mfc},   {&tv_mq},
                              {&tv_hcn},   {&tv_hcd},   {&tv_hcu},    {&tv_hci}};
    flyx_state mstates[2]{};
    mstates[0].kind = FLYX_STATE_KV;
    mstates[0].layers = 1;
    mstates[0].n_kv = 4;
    mstates[0].head_dim = H / 4;
    mstates[0].draft = 1;
    mstates[1].kind = FLYX_STATE_RING;
    mstates[1].width = S * H;
    flyx_block mblocks[11]{};
    for (int i = 0; i < 5; ++i) mblocks[i] = blocks[i];
    // Block 5: draft attn
    mblocks[5].kind = FLYX_BLOCK_ATTN;
    mblocks[5].attn.hidden = H;
    mblocks[5].attn.n_heads = 4;
    mblocks[5].attn.n_kv = 4;
    mblocks[5].attn.head_dim = H / 4;
    mblocks[5].attn.rot_dim = H / 4;
    mblocks[5].attn.gate = FLYX_GATE_NONE;
    mblocks[5].attn.theta = 10000.0;
    mblocks[5].attn.norm = {-1, 0, 0.0, 1e-6};
    mblocks[5].attn.q_norm = {-1, 0, 0.0, 1e-6};
    mblocks[5].attn.k_norm = {-1, 0, 0.0, 1e-6};
    mblocks[5].attn.q = mblocks[5].attn.k = mblocks[5].attn.v = mblocks[5].attn.o = 11;
    mblocks[5].attn.kv = 0;
    mblocks[5].attn.body_only = 1;
    mblocks[5].attn.index_q = mblocks[5].attn.index_k = mblocks[5].attn.index_state = -1;
    mblocks[5].attn.index_q_norm = {-1, 0, 0.0, 1e-6};
    mblocks[5].attn.index_k_norm = {-1, 0, 0.0, 1e-6};
    // Block 6: draft-only MoE (body_only=1 for HC MTP)
    mblocks[6] = make_moe(8, 9, prior_mtp.data());
    mblocks[6].moe.body_only = 1;
    mblocks[6].moe.norm = {-1, 0, 0.0, 1e-6};
    auto make_hc = [&](int phase) {
      flyx_block b{};
      b.kind = FLYX_BLOCK_HC;
      b.hc.phase = phase;
      b.hc.hidden = H;
      b.hc.streams = S;
      b.hc.rank = R;
      b.hc.norm = {12, 0, 0.0, 1e-6};
      b.hc.down = 13;
      b.hc.up = 14;
      b.hc.inject = phase == FLYX_HC_MIX ? 15 : -1;
      return b;
    };
    mblocks[7] = make_hc(FLYX_HC_MIX);
    mblocks[8] = make_hc(FLYX_HC_MIX);
    mblocks[9] = make_hc(FLYX_HC_COLLAPSE);
    // Block 10: HC MTP block pointing at draft MoE (block 6)
    mblocks[10].kind = FLYX_BLOCK_MTP;
    mblocks[10].mtp.embed = 0;
    mblocks[10].mtp.head = 4;
    mblocks[10].mtp.attn = 5;
    mblocks[10].mtp.mlp = 6;
    mblocks[10].mtp.ring = 1;
    mblocks[10].mtp.norm_emb = {1, 0, 0.0, 1e-6};
    mblocks[10].mtp.norm_hidden = {1, 0, 0.0, 1e-6};
    mblocks[10].mtp.norm = {-1, 0, 0.0, 1e-6};
    mblocks[10].mtp.fc = 10;
    mblocks[10].mtp.has_hc = 1;
    mblocks[10].mtp.hc_attn = 7;
    mblocks[10].mtp.hc_ffn = 8;
    mblocks[10].mtp.hc_head = 9;

    flyx_model_desc md{};
    md.hidden = H;
    md.vocab = V;
    md.weights = mweights;
    md.n_weights = 16;
    md.blocks = mblocks;
    md.n_blocks = 11;
    md.states = mstates;
    md.n_states = 2;

    auto run_mtp_case = [&](const uint16_t* draft_prior, bool expect_exact_base, const char* tag) {
      mblocks[6].moe.expert_prior = draft_prior;
      const std::string opt_str = "head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string();
      flyx_open_options opts{};
      opts.options = opt_str.c_str();
      opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);
      flyx_bmodel* mm = nullptr;
      require(api->open(&md, &opts, &mm) == 0 && mm != nullptr,
              (std::string("mapped_offload_abi_metrics: open HC/MTP model (") + tag + ")").c_str());
      flyx_memory_info mi{};
      require(api->memory(mm, &mi) == 0,
              (std::string("mapped_offload_abi_metrics: memory() (") + tag + ")").c_str());
      std::vector<flyx_cold_bytes_point> mtp_curve(size_t(E) + 1);
      require(api->expert_cold_bytes(mm, 0, mtp_curve.data(), E + 1) == E + 1,
              (std::string("mapped_offload_abi_metrics: expert_cold_bytes returns E+1 (") + tag + ")").c_str());
      api->close(mm);

      require(mi.mapped_cold_host_share >= 0.0 && mi.mapped_cold_bytes_per_token >= 0.0,
              (std::string("mapped_offload_abi_metrics: draft-only HC/MTP MoE does not poison metrics (") + tag + ")")
                  .c_str());
      require(std::abs(mtp_curve[size_t(E / 2)].total - mi.mapped_cold_bytes_per_token) <=
                  1e-2 * std::max(1.0, mi.mapped_cold_bytes_per_token),
              (std::string("mapped_offload_abi_metrics: expert_cold_bytes[E/2] matches mapped_cold_bytes_per_token (") +
               tag + ")")
                  .c_str());
      if (expect_exact_base) {
        require(std::abs(mi.mapped_cold_host_share - base_mi.mapped_cold_host_share) < 1e-4,
                "mapped_offload_abi_metrics: matched-prior HC/MTP draft MoE does not alter mapped_cold_host_share");
        require(std::abs(mi.mapped_cold_bytes_per_token - base_mi.mapped_cold_bytes_per_token) <=
                    1e-2 * base_mi.mapped_cold_bytes_per_token,
                "mapped_offload_abi_metrics: matched-prior HC/MTP draft MoE does not alter mapped_cold_bytes_per_token");
        require(std::abs(mtp_curve[size_t(E / 2)].total - base_mi.mapped_cold_bytes_per_token) <=
                    1e-2 * base_mi.mapped_cold_bytes_per_token,
                "mapped_offload_abi_metrics: expert_cold_bytes excludes matched-prior HC/MTP draft MoE bank");
      } else {
        // Unobserved (0-score) draft bank yields its device pages to the hotter target banks during rank_experts,
        // lowering target cold share without poisoning it to -1 or adding draft cold traffic.
        require(mi.mapped_cold_host_share <= base_mi.mapped_cold_host_share + 1e-4 &&
                    mi.mapped_cold_bytes_per_token <= base_mi.mapped_cold_bytes_per_token * 1.01,
                "mapped_offload_abi_metrics: unobserved HC/MTP draft MoE does not inflate target cold share/bytes");
      }
      const double base_ratio = base_mi.mapped_resident_ms_per_token / base_mi.mapped_resident_visit_ms;
      const double mtp_ratio = mi.mapped_resident_ms_per_token / mi.mapped_resident_visit_ms;
      require(std::abs(mtp_ratio - base_ratio) < 1e-6,
              (std::string("mapped_offload_abi_metrics: HC/MTP draft MoE does not inflate target visits (") + tag + ")")
                  .c_str());
    };
    run_mtp_case(prior_mtp.data(), /*expect_exact_base=*/false, "unobserved-draft");
    run_mtp_case(prior1.data(), /*expect_exact_base=*/true, "matched-prior-draft");

    // 8) M3: When target MoE layers are fully resident at cap=E and only a differently shaped draft MTP MoE bank
    //    (E_mtp=2*E, top_k=2) is split, measure_reads() times the MTP bank, which matches zero target visits.
    //    memory() must report mapped_resident_visit_ms > 0, mapped_resident_ms_valid == 1, and
    //    mapped_resident_ms_per_token == 0.0 so core does not extrapolate resident_visit_ms across target visits.
    {
      constexpr int E_mtp = 2 * E;
      const std::vector<uint16_t> mtp_router2(size_t(E_mtp) * H, 0);
      const std::vector<uint16_t> mtp_gu2(size_t(E_mtp) * 2 * I * H, 0);
      const std::vector<uint16_t> mtp_down2(size_t(E_mtp) * H * I, 0);
      std::vector<uint16_t> prior_mtp2(size_t(E_mtp), 100);
      flyx_tensor_view tv_mr2{"mtp_r2", FLYX_DT_BF16, 2, {E_mtp, H}, mtp_router2.data(), mtp_router2.size() * 2};
      flyx_tensor_view tv_mgu2{"mtp_gu2", FLYX_DT_BF16, 3, {E_mtp, 2 * I, H}, mtp_gu2.data(), mtp_gu2.size() * 2};
      flyx_tensor_view tv_mdn2{"mtp_dn2", FLYX_DT_BF16, 3, {E_mtp, H, I}, mtp_down2.data(), mtp_down2.size() * 2};
      flyx_weight mweights2[] = {{&tv_embed}, {&tv_norm},  {&tv_router}, {&tv_gu0},  {&tv_down0}, {&tv_gu1},
                                 {&tv_down1}, {&tv_head},  {&tv_mgu2},   {&tv_mdn2}, {&tv_mfc},   {&tv_mq},
                                 {&tv_hcn},   {&tv_hcd},   {&tv_hcu},    {&tv_hci},  {&tv_mr2}};
      flyx_block mblocks2[11]{};
      for (int i = 0; i < 11; ++i) mblocks2[i] = mblocks[i];
      mblocks2[6].moe.n_experts = E_mtp;
      mblocks2[6].moe.top_k = 2;
      mblocks2[6].moe.router = 16;
      mblocks2[6].moe.expert_prior = prior_mtp2.data();
      flyx_model_desc md2 = md;
      md2.weights = mweights2;
      md2.n_weights = 17;
      md2.blocks = mblocks2;

      const std::string opt_str = "head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string();
      flyx_open_options opts{};
      opts.options = opt_str.c_str();
      opts.gpu_experts_plus_one = flyx_encode_cap(E);  // target E=32 fully resident; MTP E_mtp=64 split 32/64
      flyx_bmodel* mm = nullptr;
      require(api->open(&md2, &opts, &mm) == 0 && mm != nullptr,
              "mapped_offload_abi_metrics: M3 open with resident target + split different-shape MTP");
      flyx_memory_info mi{};
      require(api->memory(mm, &mi) == 0, "mapped_offload_abi_metrics: M3 memory()");
      api->close(mm);
      require(mi.mapped_resident_visit_ms > 0.0 && mi.mapped_resident_ms_valid == 1 &&
                  mi.mapped_resident_ms_per_token == 0.0,
              "mapped_offload_abi_metrics: M3 reports valid=1 and per_token=0.0 when measured bank matches 0 target "
              "visits");
    }
  }

  // 9) M4: cold_host_share() computes observed cold share per-bank requiring complete coverage of every active target
  //    host bank, and never double-dilutes fully resident layers when verbose=1 increments full_routes_.
  {
    // (a) Partial observation + positive control: 2 target host banks without priors (bank 0 visited twice with
    //     target_slots=8 routing 100% cold; bank 1 visited once with target_slots=4 routing 100% resident).
    //     Step 1 runs decode through bank 0 only -> proves bank 0 recorded nonzero decode routes while bank 1 stays
    //     unobserved, so cold_host_share() and cold_bytes_per_token() must remain -1.0.
    //     Step 2 then observes bank 1 -> both host banks are covered and cold_host_share() becomes exact 8/(8+4) = 2/3.
    std::vector<uint16_t> embed_pos(size_t(V) * H, 0);
    // Prompt tokens {1, 2} stay 0.0 so prefill routes resident experts 0..3 (avoiding finish_prompt() pre-promotion),
    // while the predicted decode token 0 (argmax of zero head logits) embeds +1.0 and routes cold experts 16..19.
    std::fill(embed_pos.begin(), embed_pos.begin() + H, 0x3f80u);  // bf16 +1.0 for token 0 only
    std::vector<uint16_t> router_cold0(size_t(E) * H, 0);
    for (int e = E / 2; e < E / 2 + 4; ++e)
      std::fill(router_cold0.begin() + size_t(e) * H, router_cold0.begin() + size_t(e + 1) * H, 0x3f80u);
    flyx_tensor_view tv_ep{"epos", FLYX_DT_BF16, 2, {V, H}, embed_pos.data(), embed_pos.size() * 2};
    flyx_tensor_view tv_rc0{"rcold0", FLYX_DT_BF16, 2, {E, H}, router_cold0.data(), router_cold0.size() * 2};
    flyx_weight pweights[] = {{&tv_ep},    {&tv_norm}, {&tv_router}, {&tv_gu0}, {&tv_down0},
                              {&tv_gu1},   {&tv_down1}, {&tv_head},  {&tv_rc0}};
    flyx_block partial_blocks[5]{};
    for (int i = 0; i < 5; ++i) partial_blocks[i] = blocks[i];
    partial_blocks[1].moe.router = 8;  // bank 0 -> routes 16..19 (100% cold)
    partial_blocks[3].moe.router = 8;
    partial_blocks[2].moe.router = 2;  // bank 1 -> routes 0..3 (100% resident)
    partial_blocks[1].moe.expert_prior = nullptr;
    partial_blocks[2].moe.expert_prior = nullptr;
    partial_blocks[3].moe.expert_prior = nullptr;
    flyx_model_desc pd{};
    pd.hidden = H;
    pd.vocab = V;
    pd.weights = pweights;
    pd.n_weights = 9;
    pd.blocks = partial_blocks;
    pd.n_blocks = 5;

    flyx_open_options opts{};
    opts.options = "head_cert=0,blocks=bf16,expert_profile=0";
    opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);
    flyx_bmodel* pm = nullptr;
    require(api->open(&pd, &opts, &pm) == 0 && pm != nullptr, "mapped_offload_abi_metrics: M4(a) open");
    const flyx_node pf0_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 4, 0, 0}};
    const flyx_program pf0_prog{FLYX_PHASE_PREFILL, 0, 4, 3, pf0_nodes, 0, nullptr, 0};
    const flyx_node rd0_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 4, 0, 0},
                                   {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
    const flyx_program rd0_prog{FLYX_PHASE_ROUND, 0, 1, 5, rd0_nodes, 0, nullptr, 0};
    const flyx_node pf1_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0}, {FLYX_NODE_RUN, 4, 0, 0}};
    const flyx_program pf1_prog{FLYX_PHASE_PREFILL, 0, 4, 3, pf1_nodes, 0, nullptr, 0};
    const flyx_node rd1_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0}, {FLYX_NODE_RUN, 4, 0, 0},
                                   {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
    const flyx_program rd1_prog{FLYX_PHASE_ROUND, 0, 1, 5, rd1_nodes, 0, nullptr, 0};
    flyx_plan *pf0 = nullptr, *rd0 = nullptr, *pf1 = nullptr, *rd1 = nullptr;
    require(api->lower(pm, &pf0_prog, &pf0) == 0 && api->lower(pm, &rd0_prog, &rd0) == 0 &&
                api->lower(pm, &pf1_prog, &pf1) == 0 && api->lower(pm, &rd1_prog, &rd1) == 0,
            "mapped_offload_abi_metrics: M4(a) lower bank-0 and bank-1 plans");
    const int32_t prompt[] = {1, 2};
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = 8;
    flyx_round_result rr{};

    // Step 1: observe bank 0 only (seq_free triggers observe() on sessions_ == 0).
    flyx_seq* seq0 = nullptr;
    require(api->seq_new(pm, 64, &seq0) == 0 && api->request_boundary(seq0, 1) == 0 &&
                api->prefill(pf0, seq0, prompt, 2, &gen) == 0 && api->read(seq0, &rr) == 0 &&
                api->launch(rd0, seq0, &gen) == 0 && api->read(seq0, &rr) == 0 &&
                api->request_boundary(seq0, 0) == 0,
            "mapped_offload_abi_metrics: M4(a) run bank-0-only decode");
    api->seq_free(seq0);
    uint64_t slots1 = 0, hits1 = 0;
    pm->offload->mapped_experts().decode_counts(&slots1, &hits1);
    flyx_memory_info mi1{};
    require(api->memory(pm, &mi1) == 0, "mapped_offload_abi_metrics: M4(a) partial memory()");
    require(slots1 == 4 && hits1 == 0,
            "mapped_offload_abi_metrics: M4(a) bank 0 recorded 4 observed cold decode slots before partial check");
    require(mi1.mapped_cold_host_share < 0.0 && mi1.mapped_cold_bytes_per_token < 0.0,
            "mapped_offload_abi_metrics: M4(a) partial observed host-bank coverage stays unmeasured (-1)");

    // Step 2: positive control — observe bank 1 so both active target host banks have observed denominators.
    flyx_seq* seq1 = nullptr;
    require(api->seq_new(pm, 64, &seq1) == 0 && api->request_boundary(seq1, 1) == 0 &&
                api->prefill(pf1, seq1, prompt, 2, &gen) == 0 && api->read(seq1, &rr) == 0 &&
                api->launch(rd1, seq1, &gen) == 0 && api->read(seq1, &rr) == 0 &&
                api->request_boundary(seq1, 0) == 0,
            "mapped_offload_abi_metrics: M4(a) run bank-1 decode");
    api->seq_free(seq1);
    uint64_t slots2 = 0, hits2 = 0;
    pm->offload->mapped_experts().decode_counts(&slots2, &hits2);
    flyx_memory_info mi2{};
    require(api->memory(pm, &mi2) == 0, "mapped_offload_abi_metrics: M4(a) complete memory()");
    api->plan_free(rd1);
    api->plan_free(pf1);
    api->plan_free(rd0);
    api->plan_free(pf0);
    api->close(pm);
    require(slots2 == 8 && hits2 == 4,
            "mapped_offload_abi_metrics: M4(a) observing bank 1 adds 4 resident decode hits");
    require(std::abs(mi2.mapped_cold_host_share - (2.0 / 3.0)) < 1e-4 && mi2.mapped_cold_bytes_per_token > 0.0,
            "mapped_offload_abi_metrics: M4(a) complete coverage reports exact weighted cold_host_share (2/3)");
  }
  {
    // (b) Mixed split host bank (E=32, top_k=4) + fully resident layer (E_res=16, top_k=4) opened at cap=16:
    //     4 resident-routing prompt tokens give each resident pick initial score llround(16 * (0.5/4 + 0.5/32)) = 2,
    //     which integer halving on observe() reduces to 1 (resident score 4 vs cold decode score 4 -> bank score
    //     share 0.5 -> whole-model score share 0.25), while decode observes 4/4 cold slots (whole-model observed
    //     share 0.5).  Thus verbose=1 (which arms resident_routes=4 and increments full_routes_) and verbose=0 must
    //     both report mapped_cold_host_share == 0.5, strictly separating the fixed path from the old double-diluted
    //     0.25 path that 2 prompt tokens masked via 1 / 2 = 0.
    constexpr int E_res = E / 2;
    std::vector<uint16_t> embed1(size_t(V) * H, 0xbf80u);  // prompt tokens 1..V-1: bf16 -1.0 -> route 0..3 (resident)
    std::fill(embed1.begin(), embed1.begin() + H, 0x3f80u);  // greedy decode token 0: bf16 +1.0 -> route 16..19 (host)
    std::vector<uint16_t> router_cold(size_t(E) * H, 0);
    for (int e = E_res; e < E_res + 4; ++e)
      std::fill(router_cold.begin() + size_t(e) * H, router_cold.begin() + size_t(e + 1) * H, 0x3f80u);
    const std::vector<uint16_t> router_res(size_t(E_res) * H, 0);
    const std::vector<uint16_t> gu_res(size_t(E_res) * 2 * I * H, 0);
    const std::vector<uint16_t> dn_res(size_t(E_res) * H * I, 0);
    flyx_tensor_view tv_e1{"embed1", FLYX_DT_BF16, 2, {V, H}, embed1.data(), embed1.size() * 2};
    flyx_tensor_view tv_rc{"rcold", FLYX_DT_BF16, 2, {E, H}, router_cold.data(), router_cold.size() * 2};
    flyx_tensor_view tv_rr{"rres", FLYX_DT_BF16, 2, {E_res, H}, router_res.data(), router_res.size() * 2};
    flyx_tensor_view tv_gur{"gures", FLYX_DT_BF16, 3, {E_res, 2 * I, H}, gu_res.data(), gu_res.size() * 2};
    flyx_tensor_view tv_dnr{"dnres", FLYX_DT_BF16, 3, {E_res, H, I}, dn_res.data(), dn_res.size() * 2};
    flyx_weight rweights[] = {{&tv_e1},   {&tv_norm}, {&tv_rc},  {&tv_gu0}, {&tv_down0},
                              {&tv_rr},   {&tv_gur},  {&tv_dnr}, {&tv_head}};
    flyx_block rblocks[4]{};
    rblocks[0] = blocks[0];
    rblocks[1] = make_moe(3, 4, nullptr);
    rblocks[1].moe.router = 2;
    rblocks[2] = make_moe(6, 7, nullptr);
    rblocks[2].moe.n_experts = E_res;
    rblocks[2].moe.router = 5;
    rblocks[3] = blocks[4];
    rblocks[3].head.w = 8;

    flyx_model_desc rd{};
    rd.hidden = H;
    rd.vocab = V;
    rd.weights = rweights;
    rd.n_weights = 9;
    rd.blocks = rblocks;
    rd.n_blocks = 4;

    auto run_verbose_case = [&](int verbose) -> double {
      flyx_open_options opts{};
      opts.options = "head_cert=0,blocks=bf16,expert_profile=0";
      opts.verbose = verbose;
      opts.gpu_experts_plus_one = flyx_encode_cap(E_res);
      flyx_bmodel* rm = nullptr;
      require(api->open(&rd, &opts, &rm) == 0 && rm != nullptr, "mapped_offload_abi_metrics: M4(b) open");
      const flyx_node pf_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                    {FLYX_NODE_RUN, 3, 0, 0}};
      const flyx_program pf_prog{FLYX_PHASE_PREFILL, 0, 4, 4, pf_nodes, 0, nullptr, 0};
      const flyx_node rd_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                    {FLYX_NODE_RUN, 3, 0, 0}, {FLYX_NODE_ACCEPT, -1, 0, 0},
                                    {FLYX_NODE_COMMIT, -1, 0, 0}};
      const flyx_program rd_prog{FLYX_PHASE_ROUND, 0, 1, 6, rd_nodes, 0, nullptr, 0};
      flyx_plan *pf = nullptr, *rp = nullptr;
      flyx_seq* seq0 = nullptr;
      require(api->lower(rm, &pf_prog, &pf) == 0 && api->lower(rm, &rd_prog, &rp) == 0 &&
                  api->seq_new(rm, 64, &seq0) == 0,
              "mapped_offload_abi_metrics: M4(b) lower + seq_new");
      require(rp->resident_routes == size_t(verbose ? 4 : 0),
              "mapped_offload_abi_metrics: M4(b) verbose=1 arms resident_routes=4 to exercise full_routes_");
      const int32_t prompt[] = {1, 2, 3, 4};
      flyx_gen_params gen{};
      gen.top_p = 1.f;
      gen.limit = 8;
      flyx_round_result rr{};
      require(api->request_boundary(seq0, 1) == 0 && api->prefill(pf, seq0, prompt, 4, &gen) == 0 &&
                  api->read(seq0, &rr) == 0 && api->launch(rp, seq0, &gen) == 0 && api->read(seq0, &rr) == 0 &&
                  api->request_boundary(seq0, 0) == 0,
              "mapped_offload_abi_metrics: M4(b) run decode");
      api->seq_free(seq0);
      uint64_t obs_slots = 0, obs_hits = 0;
      rm->offload->mapped_experts().decode_counts(&obs_slots, &obs_hits);
      require(obs_slots == 4 && obs_hits == 0,
              "mapped_offload_abi_metrics: M4(b) decode observation recorded 4/4 cold routes (obs_cold dominates)");
      flyx_memory_info mi{};
      require(api->memory(rm, &mi) == 0, "mapped_offload_abi_metrics: M4(b) memory()");
      api->plan_free(rp);
      api->plan_free(pf);
      api->close(rm);
      return mi.mapped_cold_host_share;
    };
    const double quiet_share = run_verbose_case(0);
    const double verbose_share = run_verbose_case(1);
    require(std::abs(quiet_share - 0.5) < 1e-4 && std::abs(verbose_share - quiet_share) < 1e-6,
            "mapped_offload_abi_metrics: M4(b) verbose=1 matches verbose=0 without double-diluting resident layers");
  }
  std::filesystem::remove_all(tmp_dir, ec);
}

// H3: expert_cold_bytes returns the placement owner's byte-weighted cold traffic curve across candidate caps,
// faithfully reflecting page plateaus (zero delta when no page moves), page boundaries, concentrated splits,
// and aliased banks with mixed top_k.
void mapped_cold_bytes_curve() {
  if (!vmm_supported() || !expert_pages_supported() || vmm_granularity() > (4u << 20)) {
    std::printf("  skip mapped_cold_bytes_curve: the driver maps no expert pages at <= 4 MiB granularity\n");
    return;
  }
  const size_t gran = vmm_granularity();
  const flyx_backend_api* api = flyx_backend_get_api();
  require(api->expert_cold_bytes != nullptr, "mapped_cold_bytes_curve: CUDA backend exposes expert_cold_bytes");

  // 1) Page plateau and page boundary: 32 BF16 experts sized from VMM granularity so gate_up stride = gran/4 and
  //    down stride = gran/8 (step = 4 on 1/2/4 MiB drivers). Caps 0..step-1 all place 0 device pages (plateau:
  //    identical cold bytes, zero delta), while cap == step crosses the first page boundary and drops cleanly.
  {
    constexpr int H = 256, E = 32, V = 64, top_k = 4;
    constexpr size_t step = 4;
    const size_t unit = step * size_t(H) * 2 * sizeof(uint16_t);
    if (gran < unit || gran % unit != 0) {
      std::printf("  skip mapped_cold_bytes_curve (plateau): unsupported VMM granularity %zu\n", gran);
    } else {
      const int I = int(gran / unit);  // gu_stride == gran/4, dn_stride == gran/8
      const size_t gu_stride = size_t(2 * I) * H * sizeof(uint16_t);
      const size_t dn_stride = size_t(H) * I * sizeof(uint16_t);
      require(gran / gu_stride == step && gran % gu_stride == 0 && gran % dn_stride == 0,
              "mapped_cold_bytes_curve: stride divides mapping granularity cleanly");

      const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
      const std::vector<float> norm_w(H, 1.f);
      const std::vector<uint16_t> router_w(size_t(E) * H, 0);
      const std::vector<uint16_t> gu_w(size_t(E) * 2 * I * H, 0);
      const std::vector<uint16_t> dn_w(size_t(E) * H * I, 0);
      const std::vector<uint16_t> head_w(size_t(V) * H, 0);
      std::array<uint16_t, E> flat_prior{};
      flat_prior.fill(100);

      flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
      flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
      flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
      flyx_tensor_view tv_gu{"gu", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_w.data(), gu_w.size() * 2};
      flyx_tensor_view tv_dn{"dn", FLYX_DT_BF16, 3, {E, H, I}, dn_w.data(), dn_w.size() * 2};
      flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
      flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gu}, {&tv_dn}, {&tv_head}};

      flyx_block blocks[4]{};
      blocks[0].kind = FLYX_BLOCK_EMBED;
      blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
      auto make_m = [&](int k) {
        flyx_block b{};
        b.kind = FLYX_BLOCK_MOE;
        b.moe.hidden = H;
        b.moe.inter = I;
        b.moe.n_experts = E;
        b.moe.top_k = k;
        b.moe.gating = 1;
        b.moe.norm_weights = 1;
        b.moe.route_scale = 1.f;
        b.moe.norm_eps = 1e-20f;
        b.moe.norm = {1, 0, 0.0, 1e-6};
        b.moe.router = 2;
        b.moe.router_bias = -1;
        b.moe.gate_up = 3;
        b.moe.down = 4;
        b.moe.post_conv = b.moe.res_query = b.moe.sconv = -1;
        b.moe.loop_ctrl_down = b.moe.loop_ctrl_gain = b.moe.loop_ctrl_forget = -1;
        b.moe.expert_prior = flat_prior.data();
        return b;
      };
      // Alias the same bank across two target visits with mixed top_k (2 + 6 = 8 total routed slots).
      blocks[1] = make_m(2);
      blocks[2] = make_m(6);
      blocks[3].kind = FLYX_BLOCK_HEAD;
      blocks[3].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};

      flyx_model_desc d{};
      d.hidden = H;
      d.vocab = V;
      d.weights = weights;
      d.n_weights = 6;
      d.blocks = blocks;
      d.n_blocks = 4;

      const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-loader-test-cold-bytes-curve";
      std::error_code ec;
      std::filesystem::remove_all(tmp_dir, ec);
      const std::string opt_str = "head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string();
      flyx_open_options opts{};
      opts.options = opt_str.c_str();
      opts.gpu_experts_plus_one = flyx_encode_cap(1);
      flyx_bmodel* m = nullptr;
      require(api->open(&d, &opts, &m) == 0 && m != nullptr, "mapped_cold_bytes_curve: open plateau model");
      std::vector<flyx_cold_bytes_point> curve(size_t(E) + 1);
      require(api->expert_cold_bytes(m, 0, curve.data(), E + 1) == E + 1,
              "mapped_cold_bytes_curve: expert_cold_bytes returns E+1 entries");
      api->close(m);
      std::filesystem::remove_all(tmp_dir, ec);

      // Plateau: caps 0..step-1 all map 0 device pages -> exact full bank cold bytes (0.0 delta across plateau).
      const double full_b = double(2 + 6) * double(gu_stride + dn_stride);
      require(std::abs(curve[0].total - full_b) < 1.0 && curve[0].mapped_only == curve[0].total &&
                  curve[0].hybrid_gu == 0.0 && curve[0].hybrid_gu_down == 0.0 && curve[0].hybrid_whole == 0.0 &&
                  curve[1].total == curve[0].total && curve[step - 1].total == curve[1].total,
              "mapped_cold_bytes_curve: page plateau caps 0..step-1 report identical cold bytes (zero delta)");
      // Page boundary at cap == step: 1 page of gate_up (gran bytes) and 1 page of down (gran bytes) move to device.
      const double drop_at_step = double(2 + 6) * (double(2 * gran) / double(E));
      require(curve[step].total < curve[step - 1].total &&
                  std::abs((curve[step - 1].total - curve[step].total) - drop_at_step) < 1.0,
              "mapped_cold_bytes_curve: page boundary at cap==step drops by exact 1 gate_up + 1 down page bytes");
      require(curve[E].total == 0.0, "mapped_cold_bytes_curve: cap==E reports exact 0.0 cold bytes");
    }
  }

  // 2) Concentrated split: 4 identical mapped layers (E=32, top_k=2 -> rows_per_expert_route=16), sized from VMM
  //    granularity so each layer has 8 gate_up + 4 down pages across 1/2/4 MiB drivers.
  //    At cap=28 (cold=4 per layer, total=16), mapped_cold_split concentrates ALL 16 cold experts onto layer 0
  //    and leaves layers 1..3 100% resident ({16, 0, 0, 0}). With layer 0 having cold-tail score 0 and layers 1..3
  //    having flat scores, curve[28] must be 0.0 (not 3/4 * uniform cold bytes!).
  {
    constexpr int H = 256, E = 32, V = 64, L = 4;
    constexpr size_t step = 4;
    const size_t unit = step * size_t(H) * 2 * sizeof(uint16_t);
    if (gran < unit || gran % unit != 0) {
      std::printf("  skip mapped_cold_bytes_curve (concentrated split): unsupported VMM granularity %zu\n", gran);
    } else {
      const int I = int(gran / unit);  // gu_stride == gran/4, dn_stride == gran/8
      const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
      const std::vector<float> norm_w(H, 1.f);
      const std::vector<uint16_t> router_w(size_t(E) * H, 0);
      const std::vector<uint16_t> head_w(size_t(V) * H, 0);
      std::vector<std::vector<uint16_t>> gus(L, std::vector<uint16_t>(size_t(E) * 2 * I * H, 0));
      std::vector<std::vector<uint16_t>> dns(L, std::vector<uint16_t>(size_t(E) * H * I, 0));
      std::array<uint16_t, E> prior_l0{}, prior_rest{};
      for (int e = 0; e < E; ++e) {
        prior_l0[size_t(e)] = e < E / 2 ? 1000 : 0;  // top 16 experts take 100% of layer 0's traffic
        prior_rest[size_t(e)] = 100;                 // flat traffic on layers 1..3
      }
      std::vector<flyx_tensor_view> views;
      views.reserve(4 + 2 * L);
      views.push_back({"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2});
      views.push_back({"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4});
      views.push_back({"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2});
      views.push_back({"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2});
      for (int l = 0; l < L; ++l) {
        views.push_back({"gu", FLYX_DT_BF16, 3, {E, 2 * I, H}, gus[size_t(l)].data(), gus[size_t(l)].size() * 2});
        views.push_back({"dn", FLYX_DT_BF16, 3, {E, H, I}, dns[size_t(l)].data(), dns[size_t(l)].size() * 2});
      }
      std::vector<flyx_weight> weights(views.size());
      for (size_t i = 0; i < views.size(); ++i) weights[i] = {&views[i]};

      std::vector<flyx_block> blocks(size_t(L) + 2);
      blocks[0].kind = FLYX_BLOCK_EMBED;
      blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
      for (int l = 0; l < L; ++l) {
        auto& b = blocks[size_t(l) + 1];
        b.kind = FLYX_BLOCK_MOE;
        b.moe.hidden = H;
        b.moe.inter = I;
        b.moe.n_experts = E;
        b.moe.top_k = 2;
        b.moe.gating = 1;
        b.moe.norm_weights = 1;
        b.moe.route_scale = 1.f;
        b.moe.norm_eps = 1e-20f;
        b.moe.norm = {1, 0, 0.0, 1e-6};
        b.moe.router = 2;
        b.moe.router_bias = -1;
        b.moe.gate_up = 4 + 2 * l;
        b.moe.down = 5 + 2 * l;
        b.moe.post_conv = b.moe.res_query = b.moe.sconv = -1;
        b.moe.loop_ctrl_down = b.moe.loop_ctrl_gain = b.moe.loop_ctrl_forget = -1;
        b.moe.expert_prior = (l == 0) ? prior_l0.data() : prior_rest.data();
      }
      blocks[size_t(L) + 1].kind = FLYX_BLOCK_HEAD;
      blocks[size_t(L) + 1].head = {H, V, {1, 0, 0.0, 1e-6}, 3, V, 0.f, 0};

      flyx_model_desc d{};
      d.hidden = H;
      d.vocab = V;
      d.weights = weights.data();
      d.n_weights = int32_t(weights.size());
      d.blocks = blocks.data();
      d.n_blocks = int32_t(blocks.size());

      const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-loader-test-concentrated-split";
      std::error_code ec;
      std::filesystem::remove_all(tmp_dir, ec);
      const std::string opt_str = "head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string();
      flyx_open_options opts{};
      opts.options = opt_str.c_str();
      opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);  // open at 16/32 so all 4 layers are paged
      flyx_bmodel* m = nullptr;
      require(api->open(&d, &opts, &m) == 0 && m != nullptr, "mapped_cold_bytes_curve: open concentrated-split model");
      std::vector<flyx_cold_bytes_point> curve(size_t(E) + 1);
      require(api->expert_cold_bytes(m, 0, curve.data(), E + 1) == E + 1,
              "mapped_cold_bytes_curve: concentrated split returns E+1 entries");
      api->close(m);
      std::filesystem::remove_all(tmp_dir, ec);

      // At cap=16 (open split), layers 1..3 each have 50% cold traffic -> curve[16] > 0.
      // At cap=28, concentrated split {16, 0, 0, 0} puts all cold experts on layer 0 (whose cold half has score 0)
      // and keeps layers 1..3 100% resident -> curve[28] == 0.0!
      require(curve[16].total > 0.0 && curve[28].total == 0.0,
              "mapped_cold_bytes_curve: concentrated split at cap=28 yields 0.0 cold bytes while cap=16 is positive");
    }
  }

  // 3) H1: Two MoE blocks sharing gate|up with distinct down projections produce an empty split group
  //    (partner[gate_up] == -1), yet expert_cold_bytes() must still return a real E+1 curve using the per-plane
  //    fallback formula, preserving the zero-page plateau and dropping cleanly across the first page boundary.
  {
    constexpr int H = 256, E = 32, V = 64, top_k = 4;
    constexpr size_t step = 4;
    if (gran >= step * size_t(H) * 2 * sizeof(uint16_t) && gran % (step * size_t(H) * 2 * sizeof(uint16_t)) == 0) {
      const int I = int(gran / (step * size_t(H) * 2 * sizeof(uint16_t)));  // gu_stride == gran/4, dn_stride == gran/8
      const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
      const std::vector<float> norm_w(H, 1.f);
      const std::vector<uint16_t> router_w(size_t(E) * H, 0);
      const std::vector<uint16_t> gu_w(size_t(E) * 2 * I * H, 0);
      const std::vector<uint16_t> dn0_w(size_t(E) * H * I, 0);
      const std::vector<uint16_t> dn1_w(size_t(E) * H * I, 0);
      const std::vector<uint16_t> head_w(size_t(V) * H, 0);
      std::array<uint16_t, E> flat_prior{};
      flat_prior.fill(100);

      flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
      flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
      flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
      flyx_tensor_view tv_gu{"gu", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_w.data(), gu_w.size() * 2};
      flyx_tensor_view tv_dn0{"dn0", FLYX_DT_BF16, 3, {E, H, I}, dn0_w.data(), dn0_w.size() * 2};
      flyx_tensor_view tv_dn1{"dn1", FLYX_DT_BF16, 3, {E, H, I}, dn1_w.data(), dn1_w.size() * 2};
      flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
      flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gu}, {&tv_dn0}, {&tv_dn1}, {&tv_head}};

      flyx_block blocks[4]{};
      blocks[0].kind = FLYX_BLOCK_EMBED;
      blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
      auto make_shared_m = [&](int down_w) {
        flyx_block b{};
        b.kind = FLYX_BLOCK_MOE;
        b.moe.hidden = H;
        b.moe.inter = I;
        b.moe.n_experts = E;
        b.moe.top_k = top_k;
        b.moe.gating = 1;
        b.moe.norm_weights = 1;
        b.moe.route_scale = 1.f;
        b.moe.norm_eps = 1e-20f;
        b.moe.norm = {1, 0, 0.0, 1e-6};
        b.moe.router = 2;
        b.moe.router_bias = -1;
        b.moe.gate_up = 3;
        b.moe.down = down_w;
        b.moe.post_conv = b.moe.res_query = b.moe.sconv = -1;
        b.moe.loop_ctrl_down = b.moe.loop_ctrl_gain = b.moe.loop_ctrl_forget = -1;
        b.moe.expert_prior = flat_prior.data();
        return b;
      };
      blocks[1] = make_shared_m(4);
      blocks[2] = make_shared_m(5);
      blocks[3].kind = FLYX_BLOCK_HEAD;
      blocks[3].head = {H, V, {1, 0, 0.0, 1e-6}, 6, V, 0.f, 0};

      flyx_model_desc d{};
      d.hidden = H;
      d.vocab = V;
      d.weights = weights;
      d.n_weights = 7;
      d.blocks = blocks;
      d.n_blocks = 4;

      const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-loader-test-shared-gu";
      std::error_code ec;
      std::filesystem::remove_all(tmp_dir, ec);
      const std::string opt_str = "head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string();
      flyx_open_options opts{};
      opts.options = opt_str.c_str();
      opts.gpu_experts_plus_one = flyx_encode_cap(1);  // inside 0-page plateau (1 < step=4)
      flyx_bmodel* m = nullptr;
      require(api->open(&d, &opts, &m) == 0 && m != nullptr,
              "mapped_cold_bytes_curve: open shared-gate_up / distinct-down model");
      std::vector<flyx_cold_bytes_point> curve(size_t(E) + 1);
      const int nb = api->expert_cold_bytes(m, 0, curve.data(), E + 1);
      api->close(m);
      std::filesystem::remove_all(tmp_dir, ec);

      require(nb == E + 1, "mapped_cold_bytes_curve: shared gate|up with empty split returns E+1 entries");
      require(curve[0].total > 0.0, "mapped_cold_bytes_curve: shared gate|up curve[0] > 0");
      for (size_t c = 1; c < step; ++c) {
        require(std::abs(curve[c].total - curve[0].total) <= 1e-6,
                "mapped_cold_bytes_curve: shared gate|up zero-page plateau has zero byte delta");
      }
      require(curve[step].total < curve[step - 1].total * 0.99,
              "mapped_cold_bytes_curve: shared gate|up drops cleanly across first page boundary");
      require(curve[E].total == 0.0, "mapped_cold_bytes_curve: shared gate|up reaches 0.0 cold bytes at full residency");
    }
  }

  // 4) M1: cold_bytes() grow order honors plane.lent_pages LIFO return before hotter non-lent host pages,
  //    matching set_expert_residency() exactly when demand shifts while pages are lent.
  {
    constexpr int H = 256, E = 32, V = 64, top_k = 4;
    constexpr size_t step = 4;
    if (gran >= step * size_t(H) * 2 * sizeof(uint16_t) && gran % (step * size_t(H) * 2 * sizeof(uint16_t)) == 0) {
      const int I = int(gran / (step * size_t(H) * 2 * sizeof(uint16_t)));  // gu_stride == gran/4, dn_stride == gran/8
      // BF16 +1.0 == 0x3f80, -1.0 == 0xbf80, +4.0 == 0x4080, -4.0 == 0xc080.
      std::vector<uint16_t> embed_w(size_t(V) * H, 0xbf80);  // prompt tokens 1..V-1 -> route 0..3 (resident; no prefill swap)
      std::fill(embed_w.begin(), embed_w.begin() + H, 0x3f80);  // greedy decode token 0 -> route 16..19 (gu page 4)
      const std::vector<float> norm_w(H, 1.f);
      // Route decode tokens exclusively to experts 16..19 (gu page 4), never to experts 12..15 (gu page 3).
      std::vector<uint16_t> router_w(size_t(E) * H, 0xc080);
      for (int e = 16; e < 20; ++e) std::fill(router_w.begin() + size_t(e) * H, router_w.begin() + size_t(e + 1) * H, 0x4080);
      const std::vector<uint16_t> gu_w(size_t(E) * 2 * I * H, 0);
      const std::vector<uint16_t> dn_w(size_t(E) * H * I, 0);
      const std::vector<uint16_t> head_w(size_t(V) * H, 0);
      // Monotonically non-increasing prior so identity slot ordering keeps page 3 = slots 12..15 and page 4 = slots 16..19.
      // High scores on pages 0..2 ensure promote() does not swap pages for a short decode burst.
      std::array<uint16_t, E> prior{};
      for (int e = 0; e < 12; ++e) prior[size_t(e)] = 50000;
      for (int e = 12; e < 16; ++e) prior[size_t(e)] = 100;  // gu page 3 (will be evicted into lent_pages)
      for (int e = 16; e < 20; ++e) prior[size_t(e)] = 99;   // gu page 4 (non-lent host page; becomes hotter via decode)
      for (int e = 20; e < E; ++e) prior[size_t(e)] = 1;

      flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
      flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
      flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
      flyx_tensor_view tv_gu{"gu", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_w.data(), gu_w.size() * 2};
      flyx_tensor_view tv_dn{"dn", FLYX_DT_BF16, 3, {E, H, I}, dn_w.data(), dn_w.size() * 2};
      flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
      flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gu}, {&tv_dn}, {&tv_head}};

      flyx_block blocks[3]{};
      blocks[0].kind = FLYX_BLOCK_EMBED;
      blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
      blocks[1].kind = FLYX_BLOCK_MOE;
      blocks[1].moe.hidden = H;
      blocks[1].moe.inter = I;
      blocks[1].moe.n_experts = E;
      blocks[1].moe.top_k = top_k;
      blocks[1].moe.gating = 1;
      blocks[1].moe.norm_weights = 1;
      blocks[1].moe.route_scale = 1.f;
      blocks[1].moe.norm_eps = 1e-20f;
      blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
      blocks[1].moe.router = 2;
      blocks[1].moe.router_bias = -1;
      blocks[1].moe.gate_up = 3;
      blocks[1].moe.down = 4;
      blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
      blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
      blocks[1].moe.expert_prior = prior.data();
      blocks[2].kind = FLYX_BLOCK_HEAD;
      blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};

      flyx_model_desc d{};
      d.hidden = H;
      d.vocab = V;
      d.weights = weights;
      d.n_weights = 6;
      d.blocks = blocks;
      d.n_blocks = 3;

      const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-loader-test-lent-lifo";
      std::error_code ec;
      std::filesystem::remove_all(tmp_dir, ec);
      const std::string opt_str = "head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string();
      flyx_open_options opts{};
      opts.options = opt_str.c_str();
      opts.gpu_experts_plus_one = flyx_encode_cap(16);  // gu pages {0,1,2,3}, dn pages {0,1} resident
      flyx_bmodel* m = nullptr;
      require(api->open(&d, &opts, &m) == 0 && m != nullptr, "M1 lent_pages LIFO: open model at cap=16");

      // Shrink 16 -> 12: evicts only gu page 3 (slots 12..15) into lent_pages; dn page 1 (slots 8..15) stays resident.
      flyx_residency_cost cost{};
      require(api->set_expert_residency(m, 12, &cost) == 0 && cost.pages == 1,
              "M1 lent_pages LIFO: shrink 16 -> 12 evicts exactly 1 gu page");

      // Open 2 sessions so request_boundary(0) runs observe(true) and updates order.scores from heat.
      const flyx_node pf_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0}};
      const flyx_program pf_prog{FLYX_PHASE_PREFILL, 0, 4, 3, pf_nodes, 0, nullptr, 0};
      const flyx_node rd_nodes[] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                    {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
      const flyx_program rd_prog{FLYX_PHASE_ROUND, 0, 1, 5, rd_nodes, 0, nullptr, 0};
      flyx_plan *pf = nullptr, *rd = nullptr;
      flyx_seq *seq0 = nullptr, *seq1 = nullptr;
      require(api->lower(m, &pf_prog, &pf) == 0 && api->lower(m, &rd_prog, &rd) == 0 &&
                  api->seq_new(m, 256, &seq0) == 0 && api->seq_new(m, 256, &seq1) == 0,
              "M1 lent_pages LIFO: lower plans and create two sessions");
      const std::vector<int32_t> prompt = {1, 2};
      flyx_gen_params gen{};
      gen.top_p = 1.f;
      gen.limit = 220;
      flyx_round_result rr{};
      require(api->request_boundary(seq0, 1) == 0 && api->prefill(pf, seq0, prompt.data(), 2, &gen) == 0 &&
                  api->read(seq0, &rr) == 0,
              "M1 lent_pages LIFO: prefill");
      // 200 decode rounds routing to experts 16..19 raise page 4 heat from 198 -> 398 (> page 3's 200).
      for (int t = 0; t < 200; ++t) {
        require(api->launch(rd, seq0, &gen) == 0 && api->read(seq0, &rr) == 0, "M1 lent_pages LIFO: decode round");
      }
      require(api->request_boundary(seq0, 0) == 0, "M1 lent_pages LIFO: request_boundary(0) updates scores");
      double sw_sec = 0.0;
      uint64_t sw_pages = 0;
      m->offload->mapped_experts().switch_counts(&sw_sec, &sw_pages);
      require(sw_pages == 0, "M1 lent_pages LIFO: short burst does not redistribute pages");

      std::vector<flyx_cold_bytes_point> pred(size_t(E) + 1);
      require(api->expert_cold_bytes(m, 0, pred.data(), E + 1) == E + 1,
              "M1 lent_pages LIFO: expert_cold_bytes before grow");
      require(api->set_expert_residency(m, 16, &cost) == 0 && cost.pages == 1,
              "M1 lent_pages LIFO: grow 12 -> 16 restores exactly 1 lent gu page");
      std::vector<flyx_cold_bytes_point> after(size_t(E) + 1);
      require(api->expert_cold_bytes(m, 0, after.data(), E + 1) == E + 1,
              "M1 lent_pages LIFO: expert_cold_bytes after grow");
      const auto& fb = std::get<MoeBlock>(m->blocks[1]);
      require(fb.mapped != nullptr && fb.mapped->resident != nullptr,
              "M1 lent_pages LIFO: mapped MoE block exposes resident bitmask");
      std::vector<uint8_t> res_after(size_t(E), 0);
      CK(cudaMemcpy(res_after.data(), fb.mapped->resident, size_t(E) * sizeof(uint8_t), cudaMemcpyDeviceToHost));
      // LIFO return must have restored page 3 (experts 12..15), leaving hotter page 4 (experts 16..19) on host.
      require(res_after[12] != 0 && res_after[15] != 0 && res_after[16] == 0 && res_after[19] == 0,
              "M1 lent_pages LIFO: set_expert_residency restores lent page 3 rather than hotter page 4");
      require(std::abs(pred[16].total - after[16].total) <= 1.0,
              "M1 lent_pages LIFO: predicted cold_bytes[16] matches actual cold_bytes[16] after LIFO restore");
      // Sanity: dn page 1 covers slots 8..15 so it stays resident at cap=12 under mapped_plane_device_pages; only gu
      // page 3 is evicted at 16 -> 12 and returned at 12 -> 16, so pred[12] - pred[16] must reflect page 3's weight
      // (200/slot), NOT page 4's (398/slot, ~2x larger).
      const double gu_stride = double(2 * I) * H * sizeof(uint16_t);
      const double total_heat = 12.0 * 100000.0 + 4.0 * 200.0 + 4.0 * 398.0 + 12.0 * 2.0;
      const double expect_drop = double(top_k) * ((4.0 * 200.0 * gu_stride) / total_heat);
      const double got_drop = pred[12].total - pred[16].total;
      require(std::abs(got_drop - expect_drop) <= 0.05 * expect_drop,
              "M1 lent_pages LIFO: predicted grow saving matches exact lent gu page 3 byte weight");

      api->seq_free(seq1);
      api->seq_free(seq0);
      api->plan_free(rd);
      api->plan_free(pf);
      api->close(m);
      std::filesystem::remove_all(tmp_dir, ec);
    }
  }

  // 5) M2: target_only=1 excludes draft-only HC/MTP MoE banks from split_ so removing an MTP drafter prices the
  //    plain target reopen's de-concentrated split instead of the drafted model's concentrated split.
  //    With 1 target MoE + 1 equal-sized MTP MoE (E=32, top_k=4, flat prior) opened at cap=16:
  //    at cap=28, target_only=0 concentrates 8 cold slots on target ({8, 0}), whereas target_only=1 runs
  //    mapped_cold_split on the single target layer ({4}), matching a plain target reopen at cap=28.
  {
    constexpr int H = 256, E = 32, V = 64, top_k = 4, S = 2, R = 8, W = S * H;
    constexpr size_t step = 4;
    if (gran >= step * size_t(H) * 2 * sizeof(uint16_t) && gran % (step * size_t(H) * 2 * sizeof(uint16_t)) == 0) {
      const int I = int(gran / (step * size_t(H) * 2 * sizeof(uint16_t)));
      const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
      const std::vector<float> norm_w(H, 1.f);
      const std::vector<uint16_t> router_w(size_t(E) * H, 0);
      const std::vector<uint16_t> gu_w(size_t(E) * 2 * I * H, 0);
      const std::vector<uint16_t> dn_w(size_t(E) * H * I, 0);
      const std::vector<uint16_t> head_w(size_t(V) * H, 0);
      const std::vector<uint16_t> mgu_w(size_t(E) * 2 * I * H, 0);
      const std::vector<uint16_t> mdn_w(size_t(E) * H * I, 0);
      const std::vector<uint16_t> mfc_w(size_t(H) * 2 * H, 0);
      const std::vector<uint16_t> mq_w(size_t(H) * H, 0);
      const std::vector<float> hcn_w(W, 1.f);
      const std::vector<uint16_t> hcd_w(size_t(R) * W, 0);
      const std::vector<uint16_t> hcu_w(size_t(W) * R, 0);
      const std::vector<uint16_t> hci_w(size_t(S) * W, 0);
      std::array<uint16_t, E> flat_prior{};
      flat_prior.fill(100);

      flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
      flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
      flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
      flyx_tensor_view tv_gu{"gu", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_w.data(), gu_w.size() * 2};
      flyx_tensor_view tv_dn{"dn", FLYX_DT_BF16, 3, {E, H, I}, dn_w.data(), dn_w.size() * 2};
      flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
      flyx_tensor_view tv_mgu{"mgu", FLYX_DT_BF16, 3, {E, 2 * I, H}, mgu_w.data(), mgu_w.size() * 2};
      flyx_tensor_view tv_mdn{"mdn", FLYX_DT_BF16, 3, {E, H, I}, mdn_w.data(), mdn_w.size() * 2};
      flyx_tensor_view tv_mfc{"mfc", FLYX_DT_BF16, 2, {H, 2 * H}, mfc_w.data(), mfc_w.size() * 2};
      flyx_tensor_view tv_mq{"mq", FLYX_DT_BF16, 2, {H, H}, mq_w.data(), mq_w.size() * 2};
      flyx_tensor_view tv_hcn{"hcn", FLYX_DT_F32, 1, {W}, hcn_w.data(), hcn_w.size() * 4};
      flyx_tensor_view tv_hcd{"hcd", FLYX_DT_BF16, 2, {R, W}, hcd_w.data(), hcd_w.size() * 2};
      flyx_tensor_view tv_hcu{"hcu", FLYX_DT_BF16, 2, {W, R}, hcu_w.data(), hcu_w.size() * 2};
      flyx_tensor_view tv_hci{"hci", FLYX_DT_BF16, 2, {S, W}, hci_w.data(), hci_w.size() * 2};
      flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gu},  {&tv_dn},  {&tv_head}, {&tv_mgu},
                               {&tv_mdn},   {&tv_mfc},  {&tv_mq},     {&tv_hcn}, {&tv_hcd}, {&tv_hcu},  {&tv_hci}};

      auto make_m = [&](int gu_idx, int dn_idx, bool body_only) {
        flyx_block b{};
        b.kind = FLYX_BLOCK_MOE;
        b.moe.hidden = H;
        b.moe.inter = I;
        b.moe.n_experts = E;
        b.moe.top_k = top_k;
        b.moe.gating = 1;
        b.moe.norm_weights = 1;
        b.moe.route_scale = 1.f;
        b.moe.norm_eps = 1e-20f;
        b.moe.norm = body_only ? flyx_norm{-1, 0, 0.0, 1e-6} : flyx_norm{1, 0, 0.0, 1e-6};
        b.moe.router = 2;
        b.moe.router_bias = -1;
        b.moe.gate_up = gu_idx;
        b.moe.down = dn_idx;
        b.moe.body_only = body_only ? 1 : 0;
        b.moe.post_conv = b.moe.res_query = b.moe.sconv = -1;
        b.moe.loop_ctrl_down = b.moe.loop_ctrl_gain = b.moe.loop_ctrl_forget = -1;
        b.moe.expert_prior = flat_prior.data();
        return b;
      };
      auto make_hc = [&](int phase) {
        flyx_block b{};
        b.kind = FLYX_BLOCK_HC;
        b.hc.phase = phase;
        b.hc.hidden = H;
        b.hc.streams = S;
        b.hc.rank = R;
        b.hc.norm = {10, 0, 0.0, 1e-6};
        b.hc.down = 11;
        b.hc.up = 12;
        b.hc.inject = phase == FLYX_HC_MIX ? 13 : -1;
        return b;
      };
      flyx_state states[2]{};
      states[0].kind = FLYX_STATE_KV;
      states[0].layers = 1;
      states[0].n_kv = 4;
      states[0].head_dim = H / 4;
      states[0].draft = 1;
      states[1].kind = FLYX_STATE_RING;
      states[1].width = W;

      flyx_block blocks[9]{};
      blocks[0].kind = FLYX_BLOCK_EMBED;
      blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
      blocks[1] = make_m(3, 4, false);
      blocks[2].kind = FLYX_BLOCK_HEAD;
      blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};
      blocks[3].kind = FLYX_BLOCK_ATTN;
      blocks[3].attn.hidden = H;
      blocks[3].attn.n_heads = 4;
      blocks[3].attn.n_kv = 4;
      blocks[3].attn.head_dim = H / 4;
      blocks[3].attn.rot_dim = H / 4;
      blocks[3].attn.gate = FLYX_GATE_NONE;
      blocks[3].attn.theta = 10000.0;
      blocks[3].attn.norm = {-1, 0, 0.0, 1e-6};
      blocks[3].attn.q_norm = {-1, 0, 0.0, 1e-6};
      blocks[3].attn.k_norm = {-1, 0, 0.0, 1e-6};
      blocks[3].attn.q = blocks[3].attn.k = blocks[3].attn.v = blocks[3].attn.o = 9;
      blocks[3].attn.kv = 0;
      blocks[3].attn.body_only = 1;
      blocks[3].attn.index_q = blocks[3].attn.index_k = blocks[3].attn.index_state = -1;
      blocks[3].attn.index_q_norm = {-1, 0, 0.0, 1e-6};
      blocks[3].attn.index_k_norm = {-1, 0, 0.0, 1e-6};
      blocks[4] = make_m(6, 7, true);  // draft-only MTP MoE bank
      blocks[5] = make_hc(FLYX_HC_MIX);
      blocks[6] = make_hc(FLYX_HC_MIX);
      blocks[7] = make_hc(FLYX_HC_COLLAPSE);
      blocks[8].kind = FLYX_BLOCK_MTP;
      blocks[8].mtp.embed = 0;
      blocks[8].mtp.head = 2;
      blocks[8].mtp.attn = 3;
      blocks[8].mtp.mlp = 4;
      blocks[8].mtp.ring = 1;
      blocks[8].mtp.norm_emb = {1, 0, 0.0, 1e-6};
      blocks[8].mtp.norm_hidden = {1, 0, 0.0, 1e-6};
      blocks[8].mtp.norm = {-1, 0, 0.0, 1e-6};
      blocks[8].mtp.fc = 8;
      blocks[8].mtp.has_hc = 1;
      blocks[8].mtp.hc_attn = 5;
      blocks[8].mtp.hc_ffn = 6;
      blocks[8].mtp.hc_head = 7;

      flyx_model_desc md{};
      md.hidden = H;
      md.vocab = V;
      md.weights = weights;
      md.n_weights = 14;
      md.blocks = blocks;
      md.n_blocks = 9;
      md.states = states;
      md.n_states = 2;

      flyx_model_desc pd{};
      pd.hidden = H;
      pd.vocab = V;
      pd.weights = weights;
      pd.n_weights = 6;
      pd.blocks = blocks;
      pd.n_blocks = 3;

      const auto tmp_dir = std::filesystem::temp_directory_path() / "flyx-loader-test-m2-mtp-split";
      std::error_code ec;
      std::filesystem::remove_all(tmp_dir, ec);
      const std::string opt_str = "head_cert=0,blocks=bf16,expert_profile=" + tmp_dir.string();
      flyx_open_options opts{};
      opts.options = opt_str.c_str();
      opts.gpu_experts_plus_one = flyx_encode_cap(16);

      // 5a) Round-9 M1: VMM-capable BF16 mapped model with expert_path=hybrid requested.
      //     Because BF16 gate|up fails hybrid_layer_eligibility(), a real open discards the empty hybrid pool and
      //     reports plan_facts().path == 1 (mapped). estimate_load().cold_path must apply the same executable
      //     eligibility predicate and report resolved 1 (mapped), matching live plan_facts().
      {
        const std::string hyb_opt_str =
            "head_cert=0,blocks=bf16,expert_path=hybrid,expert_profile=" + tmp_dir.string();
        flyx_open_options hyb_opts{};
        hyb_opts.options = hyb_opt_str.c_str();
        hyb_opts.gpu_experts_plus_one = flyx_encode_cap(16);
        flyx_load_estimate hyb_est{};
        require(api->estimate_load(&pd, &hyb_opts, 8ull << 30, 8ull << 30, &hyb_est) == 0,
                "R9 M1 BF16 expert_path=hybrid: estimate_load succeeds");
        flyx_bmodel* hyb_m = nullptr;
        require(api->open(&pd, &hyb_opts, &hyb_m) == 0 && hyb_m != nullptr,
                "R9 M1 BF16 expert_path=hybrid: open plain BF16 model at cap=16");
        flyx_plan_facts hyb_pf{};
        require(api->plan_facts(hyb_m, &hyb_pf) == 0, "R9 M1 BF16 expert_path=hybrid: plan_facts()");
        api->close(hyb_m);
        std::filesystem::remove_all(tmp_dir, ec);
        require(hyb_pf.path == 1 && hyb_est.cold_pad == FLYX_ESTIMATE_COLD_PATH_RESOLVED &&
                    hyb_est.cold_path == hyb_pf.path,
                "R9 M1 BF16 expert_path=hybrid: estimate_load().cold_path (1=mapped) matches live plan_facts().path");
      }

      // 5b) Mounted draft bank ({A, D} -> {A}): dry-run fresh target open (mode 1) must match a real fresh plain
      //     open at cap=28 (while mode 0 reflects the drafted split concentrating 8 cold slots on target).
      flyx_bmodel* mm = nullptr;
      require(api->open(&md, &opts, &mm) == 0 && mm != nullptr, "M2 MTP split: open drafted model at cap=16");
      std::vector<flyx_cold_bytes_point> c_draft(size_t(E) + 1), c_target(size_t(E) + 1);
      require(api->expert_cold_bytes(mm, FLYX_COLD_BYTES_IN_PLACE, c_draft.data(), E + 1) == E + 1 &&
                  api->expert_cold_bytes(mm, FLYX_COLD_BYTES_FRESH_TARGET, c_target.data(), E + 1) == E + 1,
              "M2 MTP split: expert_cold_bytes returns E+1 for mode 0 and mode 1");
      api->close(mm);

      opts.gpu_experts_plus_one = flyx_encode_cap(28);
      flyx_bmodel* pm = nullptr;
      require(api->open(&pd, &opts, &pm) == 0 && pm != nullptr, "M2 MTP split: open plain target model at cap=28");
      flyx_memory_info pmi{};
      std::vector<flyx_cold_bytes_point> pm_curve(size_t(E) + 1);
      require(api->memory(pm, &pmi) == 0 &&
                  api->expert_cold_bytes(pm, FLYX_COLD_BYTES_IN_PLACE, pm_curve.data(), E + 1) == E + 1,
              "M2 MTP split: plain memory() and curve");
      api->close(pm);
      std::filesystem::remove_all(tmp_dir, ec);

      require(c_draft[28].total > pmi.mapped_cold_bytes_per_token * 1.5,
              "M2 MTP split: mode 0 concentrates 8 cold slots on target vs fresh plain open's 4");
      require(std::abs(c_target[28].total - pmi.mapped_cold_bytes_per_token) <= 1.0 &&
                  std::abs(c_target[28].total - pm_curve[28].total) <= 1.0 && c_target[size_t(E)].total == 0.0,
              "M2 MTP split: mode 1 dry run matches real fresh plain open at cap=28 and is 0.0 at cap E");

      // M2(b): Larger draft MoE bank (2*I) + same-shape target MoE bank (I) opened at cap=28:
      // offload_plan puts all 8 cold slots on draft, leaving target resident. Mode 1 dry-run fresh plain open must
      // match real fresh plain opens across prior-free, nonuniform 1..28 prior, mixed-format flat prior (R8/R9/R10-M2),
      // and small-plane allocation class transitions (R10-M3).
      {
        const int I_draft = 2 * I;
        const std::vector<uint16_t> big_mgu(size_t(E) * 2 * I_draft * H, 0);
        const std::vector<uint16_t> big_mdn(size_t(E) * H * I_draft, 0);
        flyx_tensor_view tv_big_mgu{"big_mgu", FLYX_DT_BF16, 3, {E, 2 * I_draft, H}, big_mgu.data(),
                                    big_mgu.size() * 2};
        flyx_tensor_view tv_big_mdn{"big_mdn", FLYX_DT_BF16, 3, {E, H, I_draft}, big_mdn.data(), big_mdn.size() * 2};
        flyx_weight big_weights[14];
        std::copy(std::begin(weights), std::end(weights), big_weights);
        big_weights[6] = {&tv_big_mgu};
        big_weights[7] = {&tv_big_mdn};
        flyx_block big_blocks[9];
        std::copy(std::begin(blocks), std::end(blocks), big_blocks);
        big_blocks[1].moe.expert_prior = nullptr;
        big_blocks[4].moe.inter = I_draft;
        flyx_block plain_blocks_np[3];
        std::copy(blocks, blocks + 3, plain_blocks_np);
        plain_blocks_np[1].moe.expert_prior = nullptr;

        flyx_model_desc bmd = md;
        bmd.weights = big_weights;
        bmd.blocks = big_blocks;
        flyx_model_desc pd_np = pd;
        pd_np.blocks = plain_blocks_np;

        std::filesystem::remove_all(tmp_dir, ec);
        opts.gpu_experts_plus_one = flyx_encode_cap(28);
        flyx_bmodel* bmm = nullptr;
        require(api->open(&bmd, &opts, &bmm) == 0 && bmm != nullptr,
                "M2(b) resident target bank: open drafted model with larger draft bank at cap=28");
        const auto& target_blk = std::get<MoeBlock>(bmm->blocks[1]);
        const auto& draft_blk = std::get<MoeBlock>(bmm->blocks[4]);
        require(target_blk.mapped == nullptr && draft_blk.mapped != nullptr,
                "M2(b) resident target bank: larger draft bank takes all cold slots so target stays fully resident");
        std::vector<flyx_cold_bytes_point> bc_draft(size_t(E) + 1), bc_target(size_t(E) + 1);
        require(api->expert_cold_bytes(bmm, FLYX_COLD_BYTES_IN_PLACE, bc_draft.data(), E + 1) == E + 1 &&
                    api->expert_cold_bytes(bmm, FLYX_COLD_BYTES_FRESH_TARGET, bc_target.data(), E + 1) == E + 1,
                "M2(b) resident target bank: expert_cold_bytes returns E+1 for mode 0 and mode 1");
        api->close(bmm);

        flyx_bmodel* pm2 = nullptr;
        require(api->open(&pd_np, &opts, &pm2) == 0 && pm2 != nullptr,
                "M2(b) resident target bank: open fresh plain target model at cap=28");
        std::vector<flyx_cold_bytes_point> p_curve(size_t(E) + 1);
        flyx_memory_info pmi2{};
        require(api->expert_cold_bytes(pm2, FLYX_COLD_BYTES_IN_PLACE, p_curve.data(), E + 1) == E + 1 &&
                    api->memory(pm2, &pmi2) == 0,
                "M2(b) resident target bank: plain target curve and memory()");
        api->close(pm2);
        std::filesystem::remove_all(tmp_dir, ec);

        require(bc_draft[28].total == 0.0 && p_curve[28].total > 0.0 && pmi2.mapped_cold_bytes_per_token < 0.0 &&
                    std::abs(bc_target[28].total - p_curve[28].total) <= 1.0 && bc_target[size_t(E)].total == 0.0,
                "M2(b) resident target bank: mode 0 is 0 while mode 1 dry run matches fresh plain open at cap=28");

        // Single-bank nonuniform prior counterexample: logical IDs 1..28 weight 1 and 0, 29..31 weight 0.
        std::array<uint16_t, E> shifted_prior{};
        for (int e = 1; e <= 28; ++e) shifted_prior[size_t(e)] = 1;
        flyx_block sh_big_blocks[9];
        std::copy(std::begin(big_blocks), std::end(big_blocks), sh_big_blocks);
        sh_big_blocks[1].moe.expert_prior = shifted_prior.data();
        flyx_model_desc sh_bmd = bmd;
        sh_bmd.blocks = sh_big_blocks;
        flyx_block sh_plain_blocks[3];
        std::copy(blocks, blocks + 3, sh_plain_blocks);
        sh_plain_blocks[1].moe.expert_prior = shifted_prior.data();
        flyx_model_desc sh_pd = pd;
        sh_pd.blocks = sh_plain_blocks;

        std::filesystem::remove_all(tmp_dir, ec);
        opts.gpu_experts_plus_one = flyx_encode_cap(28);
        flyx_bmodel* bmm_sh = nullptr;
        require(api->open(&sh_bmd, &opts, &bmm_sh) == 0 && bmm_sh != nullptr,
                "M2(b) nonuniform 1..28 prior: open drafted model at cap=28");
        require(std::get<MoeBlock>(bmm_sh->blocks[1]).mapped == nullptr &&
                    std::get<MoeBlock>(bmm_sh->blocks[4]).mapped != nullptr,
                "M2(b) nonuniform 1..28 prior: target bank stays resident while larger draft bank takes cold slots");
        std::vector<flyx_cold_bytes_point> bc_sh(size_t(E) + 1);
        require(api->expert_cold_bytes(bmm_sh, FLYX_COLD_BYTES_FRESH_TARGET, bc_sh.data(), E + 1) == E + 1,
                "M2(b) nonuniform 1..28 prior: mode 1 returns E+1");
        api->close(bmm_sh);

        flyx_bmodel* pm_sh = nullptr;
        require(api->open(&sh_pd, &opts, &pm_sh) == 0 && pm_sh != nullptr,
                "M2(b) nonuniform 1..28 prior: open fresh plain target model at cap=28");
        flyx_memory_info pmi_sh{};
        require(api->memory(pm_sh, &pmi_sh) == 0 && pmi_sh.mapped_cold_bytes_per_token > 0.0,
                "M2(b) nonuniform 1..28 prior: fresh plain open leaves logical ID 28 on host (>0 bytes/tok)");
        api->close(pm_sh);
        std::filesystem::remove_all(tmp_dir, ec);

        require(std::abs(bc_sh[28].total - pmi_sh.mapped_cold_bytes_per_token) <= 1.0 &&
                    bc_sh[size_t(E)].total == 0.0,
                "M2(b) nonuniform 1..28 prior: mode 1 dry run matches real fresh plain open at cap=28");

        // Round-8 M2 + Round-9 M2 + Round-10 M2 mixed-format flat-prior counterexamples:
        // E=40, top_k=4, cap=36, H=128, I=32*(gran/65536), stacked BF16 gate|up (G/4 per expert -> 10 pages),
        // packed GGML Q8_0 down (G/16 payload per expert -> 3 pages with last page G/2; scales < G resident),
        // flat positive target prior. A fresh plain open at cap=36 runs promote(Placement::Load) and swaps the full
        // host gate|up page (G) over the half-full device down page (G/2), yielding G/20 vs naive G/10.
        // Test all three orientations against the real fresh plain open at cap=36:
        //  (i)   R8-M2 larger BF16 draft bank (2*I): target stays resident on drafted open;
        //  (ii)  R9-M2 smaller BF16 draft bank (I/2): target mounts at 32 hot (8/2) while draft stays resident;
        //  (iii) R10-M2 plain target opened at cap=32 (8/2): mode 0 (in-place) at cap=36 reports G/10 (9/3), while
        //        mode 1 and mode 2 (dry-run fresh open) report G/20 (10/2), matching the real fresh plain open.
        if (gran >= 65536 && gran % 65536 == 0) {
          constexpr int H_mf = 128, E_mf = 40, top_k_mf = 4, cap_mf = 36, W_mf = S * H_mf;
          const int I_mf = 32 * int(gran / 65536);
          const int I_draft_mf = 2 * I_mf;
          const int I_small_mf = I_mf / 2;
          const std::vector<uint16_t> embed_mf(size_t(V) * H_mf, 0);
          const std::vector<float> norm_mf(H_mf, 1.f);
          const std::vector<uint16_t> router_mf(size_t(E_mf) * H_mf, 0);
          const std::vector<uint16_t> gu_mf(size_t(E_mf) * 2 * I_mf * H_mf, 0);
          const std::vector<uint8_t> dn_q8_mf(size_t(E_mf) * H_mf * size_t(I_mf / 32) * 34, 0);
          const std::vector<uint16_t> head_mf(size_t(V) * H_mf, 0);
          const std::vector<uint16_t> dgu_mf(size_t(E_mf) * 2 * I_draft_mf * H_mf, 0);
          const std::vector<uint16_t> ddn_mf(size_t(E_mf) * H_mf * I_draft_mf, 0);
          const std::vector<uint16_t> sgu_mf(size_t(E_mf) * 2 * I_small_mf * H_mf, 0);
          const std::vector<uint16_t> sdn_mf(size_t(E_mf) * H_mf * I_small_mf, 0);
          const std::vector<uint16_t> mfc_mf(size_t(H_mf) * 2 * H_mf, 0);
          const std::vector<uint16_t> mq_mf(size_t(H_mf) * H_mf, 0);
          const std::vector<float> hcn_mf(W_mf, 1.f);
          const std::vector<uint16_t> hcd_mf(size_t(R) * W_mf, 0);
          const std::vector<uint16_t> hcu_mf(size_t(W_mf) * R, 0);
          const std::vector<uint16_t> hci_mf(size_t(S) * W_mf, 0);
          std::array<uint16_t, E_mf> flat_prior_mf{};
          flat_prior_mf.fill(100);

          flyx_tensor_view tv_embed_mf{"embed", FLYX_DT_BF16, 2, {V, H_mf}, embed_mf.data(), embed_mf.size() * 2};
          flyx_tensor_view tv_norm_mf{"norm", FLYX_DT_F32, 1, {H_mf}, norm_mf.data(), norm_mf.size() * 4};
          flyx_tensor_view tv_router_mf{"router", FLYX_DT_BF16, 2, {E_mf, H_mf}, router_mf.data(), router_mf.size() * 2};
          flyx_tensor_view tv_gu_mf{"gu_mf", FLYX_DT_BF16, 3, {E_mf, 2 * I_mf, H_mf}, gu_mf.data(), gu_mf.size() * 2};
          flyx_tensor_view tv_dn_mf{"dn_mf", FLYX_DT_GGML_Q8_0, 3, {E_mf, H_mf, I_mf}, dn_q8_mf.data(), dn_q8_mf.size()};
          flyx_tensor_view tv_head_mf{"head", FLYX_DT_BF16, 2, {V, H_mf}, head_mf.data(), head_mf.size() * 2};
          flyx_tensor_view tv_dgu_mf{"dgu_mf", FLYX_DT_BF16, 3, {E_mf, 2 * I_draft_mf, H_mf}, dgu_mf.data(),
                                     dgu_mf.size() * 2};
          flyx_tensor_view tv_ddn_mf{"ddn_mf", FLYX_DT_BF16, 3, {E_mf, H_mf, I_draft_mf}, ddn_mf.data(),
                                     ddn_mf.size() * 2};
          flyx_tensor_view tv_sgu_mf{"sgu_mf", FLYX_DT_BF16, 3, {E_mf, 2 * I_small_mf, H_mf}, sgu_mf.data(),
                                     sgu_mf.size() * 2};
          flyx_tensor_view tv_sdn_mf{"sdn_mf", FLYX_DT_BF16, 3, {E_mf, H_mf, I_small_mf}, sdn_mf.data(),
                                     sdn_mf.size() * 2};
          flyx_tensor_view tv_mfc_mf{"mfc", FLYX_DT_BF16, 2, {H_mf, 2 * H_mf}, mfc_mf.data(), mfc_mf.size() * 2};
          flyx_tensor_view tv_mq_mf{"mq", FLYX_DT_BF16, 2, {H_mf, H_mf}, mq_mf.data(), mq_mf.size() * 2};
          flyx_tensor_view tv_hcn_mf{"hcn", FLYX_DT_F32, 1, {W_mf}, hcn_mf.data(), hcn_mf.size() * 4};
          flyx_tensor_view tv_hcd_mf{"hcd", FLYX_DT_BF16, 2, {R, W_mf}, hcd_mf.data(), hcd_mf.size() * 2};
          flyx_tensor_view tv_hcu_mf{"hcu", FLYX_DT_BF16, 2, {W_mf, R}, hcu_mf.data(), hcu_mf.size() * 2};
          flyx_tensor_view tv_hci_mf{"hci", FLYX_DT_BF16, 2, {S, W_mf}, hci_mf.data(), hci_mf.size() * 2};

          flyx_weight w_mf[14] = {{&tv_embed_mf}, {&tv_norm_mf}, {&tv_router_mf}, {&tv_gu_mf},  {&tv_dn_mf},
                                  {&tv_head_mf},  {&tv_dgu_mf},  {&tv_ddn_mf},    {&tv_mfc_mf}, {&tv_mq_mf},
                                  {&tv_hcn_mf},   {&tv_hcd_mf},  {&tv_hcu_mf},    {&tv_hci_mf}};
          w_mf[4].activations = FLYX_ACT_Q8;

          flyx_state st_mf[2]{};
          st_mf[0].kind = FLYX_STATE_KV;
          st_mf[0].layers = 1;
          st_mf[0].n_kv = 4;
          st_mf[0].head_dim = H_mf / 4;
          st_mf[0].draft = 1;
          st_mf[1].kind = FLYX_STATE_RING;
          st_mf[1].width = W_mf;

          auto make_m_mf = [&](int gu_idx, int dn_idx, int inter_w, bool body_only, const uint16_t* prior_ptr) {
            flyx_block b{};
            b.kind = FLYX_BLOCK_MOE;
            b.moe.hidden = H_mf;
            b.moe.inter = inter_w;
            b.moe.n_experts = E_mf;
            b.moe.top_k = top_k_mf;
            b.moe.gating = 1;
            b.moe.norm_weights = 1;
            b.moe.route_scale = 1.f;
            b.moe.norm_eps = 1e-20f;
            b.moe.norm = body_only ? flyx_norm{-1, 0, 0.0, 1e-6} : flyx_norm{1, 0, 0.0, 1e-6};
            b.moe.router = 2;
            b.moe.router_bias = -1;
            b.moe.gate_up = gu_idx;
            b.moe.down = dn_idx;
            b.moe.body_only = body_only ? 1 : 0;
            b.moe.post_conv = b.moe.res_query = b.moe.sconv = -1;
            b.moe.loop_ctrl_down = b.moe.loop_ctrl_gain = b.moe.loop_ctrl_forget = -1;
            b.moe.expert_prior = prior_ptr;
            return b;
          };
          auto make_hc_mf = [&](int phase) {
            flyx_block b = make_hc(phase);
            b.hc.hidden = H_mf;
            return b;
          };
          flyx_block b_mf[9]{};
          b_mf[0].kind = FLYX_BLOCK_EMBED;
          b_mf[0].embed = {H_mf, V, 0, 0, {-1, 0, 0.0, 1e-6}};
          b_mf[1] = make_m_mf(3, 4, I_mf, false, flat_prior_mf.data());
          b_mf[2].kind = FLYX_BLOCK_HEAD;
          b_mf[2].head = {H_mf, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};
          b_mf[3] = blocks[3];
          b_mf[3].attn.hidden = H_mf;
          b_mf[3].attn.head_dim = H_mf / 4;
          b_mf[3].attn.rot_dim = H_mf / 4;
          b_mf[4] = make_m_mf(6, 7, I_draft_mf, true, nullptr);
          b_mf[5] = make_hc_mf(FLYX_HC_MIX);
          b_mf[6] = make_hc_mf(FLYX_HC_MIX);
          b_mf[7] = make_hc_mf(FLYX_HC_COLLAPSE);
          b_mf[8] = blocks[8];

          flyx_model_desc d_mf{};
          d_mf.hidden = H_mf;
          d_mf.vocab = V;
          d_mf.weights = w_mf;
          d_mf.n_weights = 14;
          d_mf.blocks = b_mf;
          d_mf.n_blocks = 9;
          d_mf.states = st_mf;
          d_mf.n_states = 2;

          flyx_model_desc p_mf{};
          p_mf.hidden = H_mf;
          p_mf.vocab = V;
          p_mf.weights = w_mf;
          p_mf.n_weights = 6;
          p_mf.blocks = b_mf;
          p_mf.n_blocks = 3;

          const std::string opt_mf_str =
              "head_cert=0,blocks=packed,expert_hybrid=0,expert_profile=" + tmp_dir.string();
          flyx_open_options oo_mf{};
          oo_mf.options = opt_mf_str.c_str();
          oo_mf.gpu_experts_plus_one = flyx_encode_cap(cap_mf);

          // (i) R8-M2 larger BF16 draft bank: target stays resident on drafted open.
          std::filesystem::remove_all(tmp_dir, ec);
          flyx_bmodel* bmm_mf = nullptr;
          require(api->open(&d_mf, &oo_mf, &bmm_mf) == 0 && bmm_mf != nullptr,
                  "R8-M2 mixed-format flat prior: open drafted model at cap=36");
          require(std::get<MoeBlock>(bmm_mf->blocks[1]).mapped == nullptr &&
                      std::get<MoeBlock>(bmm_mf->blocks[4]).mapped != nullptr,
                  "R8-M2 mixed-format flat prior: target bank stays resident while larger draft bank takes cold slots");
          std::vector<flyx_cold_bytes_point> bc_mf(size_t(E_mf) + 1);
          require(api->expert_cold_bytes(bmm_mf, FLYX_COLD_BYTES_FRESH_TARGET, bc_mf.data(), E_mf + 1) == E_mf + 1,
                  "R8-M2 mixed-format flat prior: mode 1 returns E+1");
          api->close(bmm_mf);

          // (ii) R9-M2 size-swapped (smaller BF16 draft bank): target mounts at 32 hot (8/2) while draft stays
          //      resident; plain reopen at cap=36 promotes gate|up 10/10 over down 2/3 -> G/20.
          flyx_weight w_mf_sm[14];
          std::copy(std::begin(w_mf), std::end(w_mf), w_mf_sm);
          w_mf_sm[6] = {&tv_sgu_mf};
          w_mf_sm[7] = {&tv_sdn_mf};
          flyx_block b_mf_sm[9];
          std::copy(std::begin(b_mf), std::end(b_mf), b_mf_sm);
          b_mf_sm[4].moe.inter = I_small_mf;
          flyx_model_desc d_mf_sm = d_mf;
          d_mf_sm.weights = w_mf_sm;
          d_mf_sm.blocks = b_mf_sm;

          std::filesystem::remove_all(tmp_dir, ec);
          flyx_bmodel* bmm_mf_sm = nullptr;
          require(api->open(&d_mf_sm, &oo_mf, &bmm_mf_sm) == 0 && bmm_mf_sm != nullptr,
                  "R9-M2 size-swapped mixed-format: open drafted model with smaller draft bank at cap=36");
          require(std::get<MoeBlock>(bmm_mf_sm->blocks[1]).mapped != nullptr &&
                      std::get<MoeBlock>(bmm_mf_sm->blocks[4]).mapped == nullptr,
                  "R9-M2 size-swapped mixed-format: target bank mounts at 32 hot while smaller draft stays resident");
          std::vector<flyx_cold_bytes_point> bc_mf_sm0(size_t(E_mf) + 1), bc_mf_sm1(size_t(E_mf) + 1);
          require(api->expert_cold_bytes(bmm_mf_sm, FLYX_COLD_BYTES_IN_PLACE, bc_mf_sm0.data(), E_mf + 1) == E_mf + 1 &&
                      api->expert_cold_bytes(bmm_mf_sm, FLYX_COLD_BYTES_FRESH_TARGET, bc_mf_sm1.data(), E_mf + 1) ==
                          E_mf + 1,
                  "R9-M2 size-swapped mixed-format: expert_cold_bytes returns E+1");
          api->close(bmm_mf_sm);

          // (iii) R10-M2 plain target opened at cap=32 (8/2): mode 0 (in-place) at cap=36 reports G/10 (9/3), while
          //       mode 1 and mode 2 (dry-run fresh open) promote across planes to 10/2 and match real fresh open G/20.
          std::filesystem::remove_all(tmp_dir, ec);
          flyx_open_options oo_mf32 = oo_mf;
          oo_mf32.gpu_experts_plus_one = flyx_encode_cap(32);
          flyx_bmodel* pm_mf32 = nullptr;
          require(api->open(&p_mf, &oo_mf32, &pm_mf32) == 0 && pm_mf32 != nullptr,
                  "R10-M2 plain 32->36: open plain target at cap=32");
          std::vector<flyx_cold_bytes_point> p32_m0(size_t(E_mf) + 1), p32_m1(size_t(E_mf) + 1),
              p32_m2(size_t(E_mf) + 1);
          require(api->expert_cold_bytes(pm_mf32, FLYX_COLD_BYTES_IN_PLACE, p32_m0.data(), E_mf + 1) == E_mf + 1 &&
                      api->expert_cold_bytes(pm_mf32, FLYX_COLD_BYTES_FRESH_TARGET, p32_m1.data(), E_mf + 1) ==
                          E_mf + 1 &&
                      api->expert_cold_bytes(pm_mf32, FLYX_COLD_BYTES_FRESH_FULL, p32_m2.data(), E_mf + 1) == E_mf + 1,
                  "R10-M2 plain 32->36: expert_cold_bytes returns E+1 for modes 0, 1, 2");
          api->close(pm_mf32);

          // Ground truth: real fresh plain open at cap=36.
          std::filesystem::remove_all(tmp_dir, ec);
          flyx_bmodel* pm_mf = nullptr;
          require(api->open(&p_mf, &oo_mf, &pm_mf) == 0 && pm_mf != nullptr,
                  "R8/R9/R10-M2 mixed-format flat prior: open real fresh plain target model at cap=36");
          flyx_memory_info pmi_mf{};
          require(api->memory(pm_mf, &pmi_mf) == 0, "R8/R9/R10-M2 mixed-format flat prior: plain memory()");
          api->close(pm_mf);
          std::filesystem::remove_all(tmp_dir, ec);

          const double expect_promoted = double(gran) / 20.0;
          const double naive_unpromoted = double(gran) / 10.0;
          require(std::abs(pmi_mf.mapped_cold_bytes_per_token - expect_promoted) <= 1.0 &&
                      pmi_mf.mapped_cold_bytes_per_token < naive_unpromoted * 0.75,
                  "R8/R9/R10-M2: real fresh plain open at cap=36 promotes full gate|up over half-full Q8_0 down (G/20)");
          require(std::abs(bc_mf[cap_mf].total - pmi_mf.mapped_cold_bytes_per_token) <= 1.0 &&
                      bc_mf[size_t(E_mf)].total == 0.0,
                  "R8-M2 larger draft: mode 1 dry run at cap=36 matches real fresh plain open (G/20)");
          require(bc_mf_sm0[cap_mf].total > naive_unpromoted &&
                      std::abs(bc_mf_sm1[cap_mf].total - pmi_mf.mapped_cold_bytes_per_token) <= 1.0 &&
                      bc_mf_sm1[size_t(E_mf)].total == 0.0,
                  "R9-M2 smaller draft: mode 1 dry run at cap=36 matches real fresh plain open (G/20)");
          require(std::abs(p32_m0[cap_mf].total - naive_unpromoted) <= 1.0 &&
                      std::abs(p32_m1[cap_mf].total - pmi_mf.mapped_cold_bytes_per_token) <= 1.0 &&
                      std::abs(p32_m2[cap_mf].total - pmi_mf.mapped_cold_bytes_per_token) <= 1.0,
                  "R10-M2 plain 32->36: mode 0 reports in-place G/10 while modes 1 & 2 match real fresh open G/20");

          // R10-M3: Small-plane allocation class transition (bytes < gran: VMM at cap=0 -> model memory at cap>=1).
          // E=4, top_k=1, H=128, Q8_0 gate|up (payload 5*G = 5*G/4 per expert, scales 5*G/16 < G) and Q8_0 down
          // (payload 5*G/2 = 5*G/8 per expert, scales 5*G/32 < G). At cap=1, payload resident_slots = 0, while small
          // scale planes move to model memory on a fresh open. Mode 0 from cap=0 keeps them VMM-mapped, whereas
          // modes 1 & 2 match real fresh plain opens at cap=1..3.
          {
            constexpr int E_sm = 4, top_k_sm = 1;
            const int I_sm = 5 * int(gran / 1024);
            const std::vector<uint16_t> router_sm(size_t(E_sm) * H_mf, 0);
            const std::vector<uint8_t> gu_sm(size_t(E_sm) * 2 * size_t(I_sm) * size_t(H_mf / 32) * 34, 0);
            const std::vector<uint8_t> dn_sm(size_t(E_sm) * size_t(H_mf) * size_t(I_sm / 32) * 34, 0);
            flyx_tensor_view tv_r_sm{"r_sm", FLYX_DT_BF16, 2, {E_sm, H_mf}, router_sm.data(), router_sm.size() * 2};
            flyx_tensor_view tv_gu_sm{"gu_sm", FLYX_DT_GGML_Q8_0, 3, {E_sm, 2 * I_sm, H_mf}, gu_sm.data(),
                                      gu_sm.size()};
            flyx_tensor_view tv_dn_sm{"dn_sm", FLYX_DT_GGML_Q8_0, 3, {E_sm, H_mf, I_sm}, dn_sm.data(), dn_sm.size()};
            flyx_weight w_sm[6] = {{&tv_embed_mf}, {&tv_norm_mf}, {&tv_r_sm},
                                   {&tv_gu_sm},    {&tv_dn_sm},   {&tv_head_mf}};
            w_sm[3].activations = FLYX_ACT_Q8;
            w_sm[4].activations = FLYX_ACT_Q8;
            flyx_block b_sm[3]{};
            b_sm[0] = b_mf[0];
            b_sm[1] = make_m_mf(3, 4, I_sm, false, nullptr);
            b_sm[1].moe.n_experts = E_sm;
            b_sm[1].moe.top_k = top_k_sm;
            b_sm[2] = b_mf[2];
            flyx_model_desc p_sm{};
            p_sm.hidden = H_mf;
            p_sm.vocab = V;
            p_sm.weights = w_sm;
            p_sm.n_weights = 6;
            p_sm.blocks = b_sm;
            p_sm.n_blocks = 3;

            flyx_open_options oo_sm = oo_mf;
            oo_sm.gpu_experts_plus_one = flyx_encode_cap(0);
            flyx_bmodel* m_sm0 = nullptr;
            require(api->open(&p_sm, &oo_sm, &m_sm0) == 0 && m_sm0 != nullptr,
                    "R10-M3 small plane: open plain model at cap=0");
            std::vector<flyx_cold_bytes_point> sm_m0(size_t(E_sm) + 1), sm_m1(size_t(E_sm) + 1),
                sm_m2(size_t(E_sm) + 1);
            require(api->expert_cold_bytes(m_sm0, FLYX_COLD_BYTES_IN_PLACE, sm_m0.data(), E_sm + 1) == E_sm + 1 &&
                        api->expert_cold_bytes(m_sm0, FLYX_COLD_BYTES_FRESH_TARGET, sm_m1.data(), E_sm + 1) ==
                            E_sm + 1 &&
                        api->expert_cold_bytes(m_sm0, FLYX_COLD_BYTES_FRESH_FULL, sm_m2.data(), E_sm + 1) == E_sm + 1,
                    "R10-M3 small plane: expert_cold_bytes returns E+1 for modes 0, 1, 2");
            api->close(m_sm0);

            for (int cap_chk = 1; cap_chk <= 3; ++cap_chk) {
              oo_sm.gpu_experts_plus_one = flyx_encode_cap(cap_chk);
              flyx_bmodel* m_real = nullptr;
              require(api->open(&p_sm, &oo_sm, &m_real) == 0 && m_real != nullptr,
                      "R10-M3 small plane: open real fresh plain model at cap=1..3");
              std::vector<flyx_cold_bytes_point> real_c(size_t(E_sm) + 1);
              require(api->expert_cold_bytes(m_real, FLYX_COLD_BYTES_IN_PLACE, real_c.data(), E_sm + 1) == E_sm + 1,
                      "R10-M3 small plane: query real fresh open curve");
              api->close(m_real);
              require(std::abs(sm_m1[size_t(cap_chk)].total - real_c[size_t(cap_chk)].total) <= 1.0 &&
                          std::abs(sm_m2[size_t(cap_chk)].total - real_c[size_t(cap_chk)].total) <= 1.0 &&
                          (cap_chk != 1 || sm_m0[1].total > real_c[1].total + 1024.0),
                      "R10-M3 small plane: modes 1 & 2 match real fresh open allocation class at cap=1..3 (while mode 0 overprices cap=1)");
            }
          }
        }
      }

      // M2(c): Multi-bank dry-run checks against real fresh opens (mixed-prior, drafted-only B/D profile,
      //        Round-9 M3 (9,9,0)->(12,0), Round-10 M4 lookup refit A+B(+D) 16->26).
      {
        const int I_b = 2 * I, I_d = 3 * I;
        const std::vector<uint16_t> gu_b(size_t(E) * 2 * I_b * H, 0);
        const std::vector<uint16_t> dn_b(size_t(E) * H * I_b, 0);
        const std::vector<uint16_t> gu_d(size_t(E) * 2 * I_d * H, 0);
        const std::vector<uint16_t> dn_d(size_t(E) * H * I_d, 0);
        std::array<uint16_t, E> conc_prior{};
        for (int e = 0; e < 4; ++e) conc_prior[size_t(e)] = 1000;
        flyx_tensor_view tv_gub{"gub", FLYX_DT_BF16, 3, {E, 2 * I_b, H}, gu_b.data(), gu_b.size() * 2};
        flyx_tensor_view tv_dnb{"dnb", FLYX_DT_BF16, 3, {E, H, I_b}, dn_b.data(), dn_b.size() * 2};
        flyx_tensor_view tv_gud{"gud", FLYX_DT_BF16, 3, {E, 2 * I_d, H}, gu_d.data(), gu_d.size() * 2};
        flyx_tensor_view tv_dnd{"dnd", FLYX_DT_BF16, 3, {E, H, I_d}, dn_d.data(), dn_d.size() * 2};
        flyx_weight mw[16] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gu},  {&tv_dn},  {&tv_head},
                              {&tv_gub},   {&tv_dnb},  {&tv_gud},    {&tv_dnd}, {&tv_mfc}, {&tv_mq},
                              {&tv_hcn},   {&tv_hcd},  {&tv_hcu},    {&tv_hci}};
        flyx_block mb[10]{};
        mb[0] = blocks[0];  // embed
        mb[1] = make_m(3, 4, false);  // target bank A (size I, concentrated prior)
        mb[1].moe.expert_prior = conc_prior.data();
        mb[2] = make_m(6, 7, false);  // target bank B (size 2*I, NO prior)
        mb[2].moe.inter = I_b;
        mb[2].moe.expert_prior = nullptr;
        mb[3] = blocks[2];  // head (w=5)
        mb[4] = blocks[3];  // draft attn (q/k/v/o = 11)
        mb[4].attn.q = mb[4].attn.k = mb[4].attn.v = mb[4].attn.o = 11;
        mb[5] = make_m(8, 9, true);  // draft MoE (size 3*I)
        mb[5].moe.inter = I_d;
        mb[5].moe.expert_prior = nullptr;
        auto make_hc2 = [&](int phase) {
          flyx_block b = make_hc(phase);
          b.hc.norm.w = 12;
          b.hc.down = 13;
          b.hc.up = 14;
          b.hc.inject = phase == FLYX_HC_MIX ? 15 : -1;
          return b;
        };
        mb[6] = make_hc2(FLYX_HC_MIX);
        mb[7] = make_hc2(FLYX_HC_MIX);
        mb[8] = make_hc2(FLYX_HC_COLLAPSE);
        mb[9] = blocks[8];  // MTP block
        mb[9].mtp.head = 3;
        mb[9].mtp.attn = 4;
        mb[9].mtp.mlp = 5;
        mb[9].mtp.fc = 10;
        mb[9].mtp.hc_attn = 6;
        mb[9].mtp.hc_ffn = 7;
        mb[9].mtp.hc_head = 8;

        flyx_model_desc mmd{};
        mmd.hidden = H;
        mmd.vocab = V;
        mmd.weights = mw;
        mmd.n_weights = 16;
        mmd.blocks = mb;
        mmd.n_blocks = 10;
        mmd.states = states;
        mmd.n_states = 2;

        flyx_model_desc mpd{};
        mpd.hidden = H;
        mpd.vocab = V;
        mpd.weights = mw;
        mpd.n_weights = 8;
        mpd.blocks = mb;
        mpd.n_blocks = 4;

        // (1) Mixed-prior ({B, D} -> {A, B}): mode 1 dry run at cap=26 matches real fresh plain A+B open.
        std::filesystem::remove_all(tmp_dir, ec);
        opts.gpu_experts_plus_one = flyx_encode_cap(26);
        flyx_bmodel* mmm = nullptr;
        require(api->open(&mmd, &opts, &mmm) == 0 && mmm != nullptr,
                "M2(c) mixed-prior: open drafted model at cap=26");
        require(std::get<MoeBlock>(mmm->blocks[1]).mapped == nullptr &&
                    std::get<MoeBlock>(mmm->blocks[2]).mapped != nullptr &&
                    std::get<MoeBlock>(mmm->blocks[5]).mapped != nullptr,
                "M2(c) mixed-prior: target bank A stays resident while B and draft take cold slots");
        std::vector<flyx_cold_bytes_point> mc_target(size_t(E) + 1);
        require(api->expert_cold_bytes(mmm, FLYX_COLD_BYTES_FRESH_TARGET, mc_target.data(), E + 1) == E + 1,
                "M2(c) mixed-prior: mode 1 returns E+1");
        api->close(mmm);

        flyx_bmodel* mpm = nullptr;
        require(api->open(&mpd, &opts, &mpm) == 0 && mpm != nullptr,
                "M2(c) mixed-prior: open real fresh plain A+B at cap=26");
        std::vector<flyx_cold_bytes_point> mp_curve(size_t(E) + 1);
        require(api->expert_cold_bytes(mpm, FLYX_COLD_BYTES_IN_PLACE, mp_curve.data(), E + 1) == E + 1,
                "M2(c) mixed-prior: plain curve");
        api->close(mpm);
        std::filesystem::remove_all(tmp_dir, ec);

        require(std::abs(mc_target[26].total - mp_curve[26].total) <= 1.0 && mc_target[size_t(E)].total == 0.0,
                "M2(c) mixed-prior: mode 1 dry run at cap=26 matches real fresh plain A+B open");

        // (2) Round-8 Medium 3 drafted-only local profile ({B, D} -> {A, B}): mode 1 dry run mismatches B/D profile
        //     and matches real fresh plain A+B open (uniform 3*G/16).
        {
          const std::vector<uint16_t> gu_b_m3(size_t(E) * 2 * I * H, 0);
          const std::vector<uint16_t> dn_b_m3(size_t(E) * H * I, 0);
          flyx_tensor_view tv_gub_m3{"gub_m3", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_b_m3.data(), gu_b_m3.size() * 2};
          flyx_tensor_view tv_dnb_m3{"dnb_m3", FLYX_DT_BF16, 3, {E, H, I}, dn_b_m3.data(), dn_b_m3.size() * 2};
          flyx_weight mw_m3[16];
          std::copy(std::begin(mw), std::end(mw), mw_m3);
          mw_m3[6] = {&tv_gub_m3};  // target B (size I)
          mw_m3[7] = {&tv_dnb_m3};
          mw_m3[8] = {&tv_gub};     // draft D (size 2*I)
          mw_m3[9] = {&tv_dnb};
          flyx_block mb_m3[10];
          std::copy(std::begin(mb), std::end(mb), mb_m3);
          mb_m3[1].moe.expert_prior = nullptr;  // target A: top_k=4, size I, no prior
          mb_m3[2].moe.inter = I;               // target B: top_k=2, size I, no prior
          mb_m3[2].moe.top_k = 2;
          mb_m3[2].moe.expert_prior = nullptr;
          mb_m3[5].moe.inter = I_b;             // draft D: top_k=4, size 2*I, no prior
          mb_m3[5].moe.expert_prior = nullptr;

          flyx_model_desc d_m3 = mmd;
          d_m3.weights = mw_m3;
          d_m3.blocks = mb_m3;
          flyx_model_desc p_m3 = mpd;
          p_m3.weights = mw_m3;
          p_m3.blocks = mb_m3;

          uint64_t drafted_print = kFingerprintSeed;
          for (int bi : {2, 5}) {
            const auto& f = d_m3.blocks[bi].moe;
            const flyx_tensor_view* vs[4] = {d_m3.weights[f.router].t, nullptr, d_m3.weights[f.gate_up].t,
                                             d_m3.weights[f.down].t};
            for (int v = 0; v < 4; ++v) drafted_print = fingerprint_tensor(drafted_print, vs[v], v < 2);
            drafted_print = fingerprint_tensor(drafted_print, nullptr, false);
          }

          std::filesystem::remove_all(tmp_dir, ec);
          std::filesystem::create_directories(tmp_dir, ec);
          std::vector<uint64_t> heat_b(E, 0);
          heat_b[0] = 1000;
          heat_b[1] = 1000;
          std::vector<ProfileLayer> prof_layers = {
              {{6, 7}, heat_b},
              {{8, 9}, std::vector<uint64_t>(E, 0)},
          };
          require(merge_expert_profile(expert_profile_file(tmp_dir, drafted_print), drafted_print, &prof_layers),
                  "M2(c) drafted-only profile: write valid drafted B/D profile");

          const std::string opt_m3_str =
              "head_cert=0,blocks=bf16,expert_hybrid=0,expert_profile=" + tmp_dir.string();
          flyx_open_options oo_m3{};
          oo_m3.options = opt_m3_str.c_str();
          oo_m3.gpu_experts_plus_one = flyx_encode_cap(28);

          flyx_bmodel* mm_m3 = nullptr;
          require(api->open(&d_m3, &oo_m3, &mm_m3) == 0 && mm_m3 != nullptr,
                  "M2(c) drafted-only profile: open drafted model at cap=28");
          require(std::get<MoeBlock>(mm_m3->blocks[1]).mapped == nullptr &&
                      std::get<MoeBlock>(mm_m3->blocks[2]).mapped != nullptr &&
                      std::get<MoeBlock>(mm_m3->blocks[5]).mapped != nullptr,
                  "M2(c) drafted-only profile: target A stays resident while independent B and draft D are mapped");
          std::vector<flyx_cold_bytes_point> c0_m3(size_t(E) + 1), c1_m3(size_t(E) + 1);
          require(api->expert_cold_bytes(mm_m3, FLYX_COLD_BYTES_IN_PLACE, c0_m3.data(), E + 1) == E + 1 &&
                      c0_m3[28].total == 0.0,
                  "M2(c) drafted-only profile: mode 0 reflects loaded B heat on resident IDs 0..1 (0 bytes/tok)");
          require(api->expert_cold_bytes(mm_m3, FLYX_COLD_BYTES_FRESH_TARGET, c1_m3.data(), E + 1) == E + 1,
                  "M2(c) drafted-only profile: mode 1 returns E+1");
          api->close(mm_m3);

          flyx_bmodel* pm_m3 = nullptr;
          require(api->open(&p_m3, &oo_m3, &pm_m3) == 0 && pm_m3 != nullptr,
                  "M2(c) drafted-only profile: open fresh plain A+B model at cap=28");
          std::vector<flyx_cold_bytes_point> p_curve_m3(size_t(E) + 1);
          require(api->expert_cold_bytes(pm_m3, FLYX_COLD_BYTES_IN_PLACE, p_curve_m3.data(), E + 1) == E + 1,
                  "M2(c) drafted-only profile: fresh plain A+B curve");
          api->close(pm_m3);
          std::filesystem::remove_all(tmp_dir, ec);

          const double expect_plain = 3.0 * double(gran) / 16.0;
          require(std::abs(p_curve_m3[28].total - expect_plain) <= 1.0 &&
                      std::abs(c1_m3[28].total - p_curve_m3[28].total) <= 1.0 && c1_m3[size_t(E)].total == 0.0,
                  "M2(c) drafted-only profile: mode 1 dry run matches real fresh plain A+B open (3*G/16)");
        }

        // (3) Round-9 M3 three-bank (9, 9, 0) -> (12, 0) + Round-10 M4 lookup refit A+B(+D) 16 -> 26:
        //     Distinct equal-size BF16 banks A, B, D (A, B targets, D MTP draft, E=32, top_k=4, hybrid=0, no priors)
        //     with ONLY an A/B local profile on disk (concentrated heat on A IDs 0..3, zero on B).
        //     - Drafted cap=26 split (9,9,0) attaches {A,B} -> matches A/B profile -> 0.0 B/tok.
        //     - Plain cap=26 split (12,0) attaches {A} only -> mismatches A/B -> uniform >= G/2.
        //     - Plain cap=20 split (12,12) attaches {A,B} -> matches A/B -> 0.0 B/tok.
        //     Dry-run mode 1 (fresh target) and mode 2 (fresh full) must match the corresponding real fresh opens
        //     at every cap, including lookup refits 16 -> 26 on both plain A+B and drafted A+B+D.
        {
          std::vector<uint16_t> gu_b_eq(size_t(E) * 2 * I * H, 1);
          std::vector<uint16_t> dn_b_eq(size_t(E) * H * I, 2);
          std::vector<uint16_t> gu_d_eq(size_t(E) * 2 * I * H, 3);
          std::vector<uint16_t> dn_d_eq(size_t(E) * H * I, 4);
          flyx_tensor_view tv_gub_eq{"gub_eq", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_b_eq.data(), gu_b_eq.size() * 2};
          flyx_tensor_view tv_dnb_eq{"dnb_eq", FLYX_DT_BF16, 3, {E, H, I}, dn_b_eq.data(), dn_b_eq.size() * 2};
          flyx_tensor_view tv_gud_eq{"gud_eq", FLYX_DT_BF16, 3, {E, 2 * I, H}, gu_d_eq.data(), gu_d_eq.size() * 2};
          flyx_tensor_view tv_dnd_eq{"dnd_eq", FLYX_DT_BF16, 3, {E, H, I}, dn_d_eq.data(), dn_d_eq.size() * 2};
          flyx_weight mw_eq[16];
          std::copy(std::begin(mw), std::end(mw), mw_eq);
          mw_eq[6] = {&tv_gub_eq};
          mw_eq[7] = {&tv_dnb_eq};
          mw_eq[8] = {&tv_gud_eq};
          mw_eq[9] = {&tv_dnd_eq};
          flyx_block mb_eq[10];
          std::copy(std::begin(mb), std::end(mb), mb_eq);
          mb_eq[1].moe.expert_prior = nullptr;  // target A (size I)
          mb_eq[2].moe.inter = I;               // target B (size I)
          mb_eq[2].moe.top_k = top_k;
          mb_eq[2].moe.expert_prior = nullptr;
          mb_eq[5].moe.inter = I;               // draft D (size I)
          mb_eq[5].moe.top_k = top_k;
          mb_eq[5].moe.expert_prior = nullptr;

          flyx_model_desc d_eq = mmd;
          d_eq.weights = mw_eq;
          d_eq.blocks = mb_eq;
          flyx_model_desc p_eq = mpd;
          p_eq.weights = mw_eq;
          p_eq.blocks = mb_eq;

          uint64_t ab_print = kFingerprintSeed;
          for (int bi : {1, 2}) {
            const auto& f = d_eq.blocks[bi].moe;
            const flyx_tensor_view* vs[4] = {d_eq.weights[f.router].t, nullptr, d_eq.weights[f.gate_up].t,
                                             d_eq.weights[f.down].t};
            for (int v = 0; v < 4; ++v) ab_print = fingerprint_tensor(ab_print, vs[v], v < 2);
            ab_print = fingerprint_tensor(ab_print, nullptr, false);
          }

          std::filesystem::remove_all(tmp_dir, ec);
          std::filesystem::create_directories(tmp_dir, ec);
          std::vector<uint64_t> heat_a(E, 0);
          for (int e = 0; e < 4; ++e) heat_a[size_t(e)] = 1000;
          std::vector<ProfileLayer> ab_layers = {
              {{3, 4}, heat_a},
              {{6, 7}, std::vector<uint64_t>(E, 0)},
          };
          require(merge_expert_profile(expert_profile_file(tmp_dir, ab_print), ab_print, &ab_layers),
                  "R9 M3 (9,9,0)->(12,0): write drafted A/B profile");

          const std::string opt_eq_str =
              "head_cert=0,blocks=bf16,expert_hybrid=0,expert_profile=" + tmp_dir.string();
          flyx_open_options oo_eq{};
          oo_eq.options = opt_eq_str.c_str();
          oo_eq.gpu_experts_plus_one = flyx_encode_cap(26);

          flyx_bmodel* mm_eq = nullptr;
          require(api->open(&d_eq, &oo_eq, &mm_eq) == 0 && mm_eq != nullptr,
                  "R9 M3 (9,9,0)->(12,0): open drafted model at cap=26");
          require(std::get<MoeBlock>(mm_eq->blocks[1]).mapped != nullptr &&
                      std::get<MoeBlock>(mm_eq->blocks[2]).mapped != nullptr &&
                      std::get<MoeBlock>(mm_eq->blocks[5]).mapped == nullptr,
                  "R9 M3 (9,9,0)->(12,0): drafted split mounts A and B while D stays resident");
          std::vector<flyx_cold_bytes_point> d_eq26_curve(size_t(E) + 1), c1_eq(size_t(E) + 1);
          require(api->expert_cold_bytes(mm_eq, FLYX_COLD_BYTES_IN_PLACE, d_eq26_curve.data(), E + 1) == E + 1 &&
                      api->expert_cold_bytes(mm_eq, FLYX_COLD_BYTES_FRESH_TARGET, c1_eq.data(), E + 1) == E + 1,
                  "R9 M3 (9,9,0)->(12,0): mode 0 and mode 1 return E+1");
          api->close(mm_eq);

          // Real fresh plain open at cap=26 against the same tmp_dir (containing only the A/B profile):
          // only A attaches (12 cold -> 20 hot -> mismatches A/B -> uniform >= G/2).
          flyx_bmodel* pm_eq26 = nullptr;
          require(api->open(&p_eq, &oo_eq, &pm_eq26) == 0 && pm_eq26 != nullptr,
                  "R9 M3 (9,9,0)->(12,0): open fresh plain A-only model at cap=26");
          require(std::get<MoeBlock>(pm_eq26->blocks[1]).mapped != nullptr &&
                      std::get<MoeBlock>(pm_eq26->blocks[2]).mapped == nullptr,
                  "R9 M3 (9,9,0)->(12,0): fresh plain split (12,0) mounts only A while B is fully resident");
          std::vector<flyx_cold_bytes_point> p_eq26_curve(size_t(E) + 1);
          require(api->expert_cold_bytes(pm_eq26, FLYX_COLD_BYTES_IN_PLACE, p_eq26_curve.data(), E + 1) == E + 1 &&
                      p_eq26_curve[26].total >= 0.5 * double(gran),
                  "R9 M3 (9,9,0)->(12,0): fresh plain A-only open mismatches A/B fingerprint and falls back to uniform (>= G/2)");
          api->close(pm_eq26);

          require(std::abs(c1_eq[26].total - p_eq26_curve[26].total) <= 1.0 && c1_eq[size_t(E)].total == 0.0,
                  "R9 M3 (9,9,0)->(12,0): mode 1 dry run at cap=26 matches real fresh plain A-only open");

          // R10-M4 lookup refit A+B (plain) 16 -> 20 and 16 -> 26:
          oo_eq.gpu_experts_plus_one = flyx_encode_cap(16);
          flyx_bmodel* pm_eq16 = nullptr;
          require(api->open(&p_eq, &oo_eq, &pm_eq16) == 0 && pm_eq16 != nullptr,
                  "R10-M4 plain lookup refit: open plain A+B at cap=16");
          std::vector<flyx_cold_bytes_point> c1_pos(size_t(E) + 1);
          require(api->expert_cold_bytes(pm_eq16, FLYX_COLD_BYTES_FRESH_TARGET, c1_pos.data(), E + 1) == E + 1,
                  "R10-M4 plain lookup refit: mode 1 returns E+1");
          api->close(pm_eq16);

          // R10-M4 lookup refit A+B+D (drafted) 16 -> 26: mode 1 matches real fresh plain A-only open (>= G/2),
          // while mode 2 (fresh full) matches real fresh drafted A+B+D open (0.0 via A/B profile).
          flyx_bmodel* dm_eq16 = nullptr;
          require(api->open(&d_eq, &oo_eq, &dm_eq16) == 0 && dm_eq16 != nullptr,
                  "R10-M4 drafted lookup refit: open drafted A+B+D at cap=16");
          std::vector<flyx_cold_bytes_point> d16_m1(size_t(E) + 1), d16_m2(size_t(E) + 1);
          require(api->expert_cold_bytes(dm_eq16, FLYX_COLD_BYTES_FRESH_TARGET, d16_m1.data(), E + 1) == E + 1 &&
                      api->expert_cold_bytes(dm_eq16, FLYX_COLD_BYTES_FRESH_FULL, d16_m2.data(), E + 1) == E + 1,
                  "R10-M4 drafted lookup refit: modes 1 and 2 return E+1");
          api->close(dm_eq16);

          oo_eq.gpu_experts_plus_one = flyx_encode_cap(20);
          flyx_bmodel* pm_eq20 = nullptr;
          require(api->open(&p_eq, &oo_eq, &pm_eq20) == 0 && pm_eq20 != nullptr,
                  "R9/R10 positive control: open fresh plain A+B at cap=20");
          std::vector<flyx_cold_bytes_point> p_eq20_curve(size_t(E) + 1);
          require(api->expert_cold_bytes(pm_eq20, FLYX_COLD_BYTES_IN_PLACE, p_eq20_curve.data(), E + 1) == E + 1,
                  "R9/R10 positive control: fresh plain A+B curve at cap=20");
          api->close(pm_eq20);
          std::filesystem::remove_all(tmp_dir, ec);

          require(std::abs(c1_pos[20].total - p_eq20_curve[20].total) <= 1.0 &&
                      std::abs(c1_pos[26].total - p_eq26_curve[26].total) <= 1.0 && c1_pos[size_t(E)].total == 0.0,
                  "R10-M4 plain lookup refit A+B 16->20/26: mode 1 matches real fresh plain opens at both cap=20 and cap=26");
          require(std::abs(d16_m1[26].total - p_eq26_curve[26].total) <= 1.0 &&
                      std::abs(d16_m2[26].total - d_eq26_curve[26].total) <= 1.0 &&
                      d16_m1[size_t(E)].total == 0.0 && d16_m2[size_t(E)].total == 0.0,
                  "R10-M4 drafted lookup refit A+B+D 16->26: mode 1 matches real fresh plain open and mode 2 matches real fresh drafted open");
        }

        // (4) Resident target banks retain only key + expert count (no plane-list or prior copies), so both
        //     estimate_load().offload_pageable_bytes and model->host_bytes charge zero extra pageable bytes for
        //     resident target banks regardless of prior or profile settings.
        {
          flyx_block mb_alias[11]{};
          for (int i = 0; i < 10; ++i) mb_alias[i] = mb[i];
          mb_alias[2].moe.expert_prior = nullptr;
          mb_alias[10] = mb_alias[1];  // aliased second target block sharing resident bank A (weights 3, 4)
          flyx_model_desc d_alias = mmd;
          d_alias.blocks = mb_alias;
          d_alias.n_blocks = 11;

          const size_t gran_b = vmm_granularity();
          auto cold_plane_pageable = [&](size_t bytes) -> uint64_t {
            if (bytes < gran_b) return 0;
            return uint64_t((bytes + gran_b - 1) / gran_b) * (sizeof(uint8_t) + sizeof(unsigned long long));
          };
          const uint64_t expected_cold_pageable =
              cold_plane_pageable(tv_gub.nbytes) + cold_plane_pageable(tv_dnb.nbytes) +
              cold_plane_pageable(tv_gud.nbytes) + cold_plane_pageable(tv_dnd.nbytes) +
              2ull * uint64_t(E) * (3 * sizeof(uint32_t) + 2 * sizeof(int) + 3 * sizeof(uint64_t));

          for (const std::string& opt_s : {std::string("head_cert=0,blocks=bf16,expert_profile=0"),
                                           "head_cert=0,blocks=bf16,expert_adapt=1,expert_profile=" + tmp_dir.string()}) {
            flyx_open_options o{};
            o.options = opt_s.c_str();
            o.gpu_experts_plus_one = flyx_encode_cap(26);
            for (const uint16_t* pr :
                 {static_cast<const uint16_t*>(nullptr), static_cast<const uint16_t*>(conc_prior.data())}) {
              mb_alias[1].moe.expert_prior = pr;
              mb_alias[10].moe.expert_prior = pr;
              flyx_load_estimate est{};
              require(api->estimate_load(&d_alias, &o, 8ull << 30, 8ull << 30, &est) == 0,
                      "resident bank host accounting: estimate_load");
              flyx_bmodel* m_chk = nullptr;
              require(api->open(&d_alias, &o, &m_chk) == 0 && m_chk != nullptr,
                      "resident bank host accounting: open");
              const uint64_t host_b = m_chk->host_bytes;
              const uint64_t pinned_b = m_chk->pinned_bytes;
              api->close(m_chk);
              require(est.offload_pageable_bytes == expected_cold_pageable &&
                          host_b >= pinned_b && host_b - pinned_b == est.offload_pageable_bytes,
                      "resident bank host accounting: resident banks add zero pageable host bytes in estimate_load and model->host_bytes");
            }
          }
          std::filesystem::remove_all(tmp_dir, ec);
        }
      }
    }
  }

  // 6) M5: expert_cold_bytes splits cold bytes across mapped_only, hybrid_gu, hybrid_gu_down, and hybrid_whole
  //    according to per-slot executability and active one-row hybrid layer mode on Q8_0 packed experts.
  {
    const size_t gran = vmm_granularity();
    constexpr int H = 256, E = 32, V = 64, top_k = 2;
    // Choose I (multiple of 32, >= 32) so packed Q8_0 gate|up payload stride <= gran/4 (with down payload stride
    // half of gate|up) and scale planes stay < gran across both 64 KiB and 2+ MiB VMM granules, guaranteeing a
    // partially resident asymmetric band (cold gate|up, hot down) at cap_partial = gu_slots_per_page.
    const int I = std::max(32, int((gran / 8) / (2 * size_t(H))) / 32 * 32);
    const size_t gu_payload_stride = 2 * size_t(I) * size_t(H);
    const size_t gu_scale_stride = 2 * size_t(I) * size_t(H / 32) * 2;
    const size_t dn_payload_stride = size_t(H) * size_t(I);
    const size_t dn_scale_stride = size_t(H) * size_t(I / 32) * 2;
    struct SimPlane {
      size_t stride;
      bool is_scale;
      size_t total_pages;  // 0 when < gran (permanently device-resident)
    };
    auto make_plane = [&](size_t stride, bool is_scale) -> SimPlane {
      const size_t bytes = size_t(E) * stride;
      return {stride, is_scale, bytes < gran ? 0 : (bytes + gran - 1) / gran};
    };
    const std::array<SimPlane, 2> gu_planes = {make_plane(gu_payload_stride, false), make_plane(gu_scale_stride, true)};
    const std::array<SimPlane, 2> dn_planes = {make_plane(dn_payload_stride, false), make_plane(dn_scale_stride, true)};
    const int gu_slots_per_page = std::max(1, int(gran / gu_payload_stride));
    const int cap_partial = std::min(E - 1, gu_slots_per_page);

    auto expected_buckets = [&](int cap, bool whole_mode) -> std::array<double, 4> {
      const size_t slots = mapped_layer_resident_slots(gu_payload_stride, size_t(E), size_t(cap), gran);
      auto plane_dev_pages = [&](const SimPlane& pl) -> size_t {
        if (pl.total_pages == 0) return 0;
        return mapped_plane_device_pages(pl.total_pages, pl.stride, size_t(E), slots, gran);
      };
      auto slot_host_bytes = [&](const std::array<SimPlane, 2>& pls, size_t s) -> double {
        double b = 0.0;
        for (const auto& pl : pls) {
          if (pl.total_pages == 0) continue;
          const size_t dev = plane_dev_pages(pl);
          const size_t begin = s * pl.stride, end = begin + pl.stride;
          for (size_t pg = begin / gran; pg < pl.total_pages && pg * gran < end; ++pg)
            if (pg >= dev) b += double(std::min(end, (pg + 1) * gran) - std::max(begin, pg * gran));
        }
        return b;
      };
      auto slot_readable = [&](const std::array<SimPlane, 2>& pls, size_t s) -> bool {
        for (const auto& pl : pls) {
          if (pl.total_pages == 0) {
            if (!pl.is_scale) return false;
            continue;  // small scale planes are copied to host for CPU workers
          }
          const size_t dev = plane_dev_pages(pl);
          const size_t first = (s * pl.stride) / gran, last = ((s + 1) * pl.stride - 1) / gran;
          for (size_t pg = first; pg <= last; ++pg)
            if (pg < dev) return false;
        }
        return true;
      };
      std::array<double, 4> sums{};
      const double w = double(top_k) / double(E);
      for (size_t s = 0; s < size_t(E); ++s) {
        const double gu_b = slot_host_bytes(gu_planes, s);
        const double dn_b = slot_host_bytes(dn_planes, s);
        if (gu_b == 0.0 && dn_b == 0.0) continue;
        const bool gu_ok = slot_readable(gu_planes, s);
        const bool dn_ok = whole_mode && slot_readable(dn_planes, s);
        if (!gu_ok) {
          sums[0] += w * (gu_b + dn_b);
        } else if (whole_mode) {
          if (dn_ok)
            sums[3] += w * (gu_b + dn_b);
          else
            sums[0] += w * (gu_b + dn_b);
        } else {
          sums[1] += w * gu_b;
          sums[2] += w * dn_b;
        }
      }
      return sums;
    };

    const std::vector<uint16_t> embed_w(size_t(V) * H, 0);
    const std::vector<float> norm_w(H, 1.f);
    const std::vector<uint16_t> router_w(size_t(E) * H, 0);
    const std::vector<uint8_t> gu_q8(size_t(E) * 2 * size_t(I) * (H / 32) * 34, 0);
    const std::vector<uint8_t> dn_q8(size_t(E) * H * (size_t(I) / 32) * 34, 0);
    const std::vector<uint16_t> head_w(size_t(V) * H, 0);
    flyx_tensor_view tv_embed{"embed", FLYX_DT_BF16, 2, {V, H}, embed_w.data(), embed_w.size() * 2};
    flyx_tensor_view tv_norm{"norm", FLYX_DT_F32, 1, {H}, norm_w.data(), norm_w.size() * 4};
    flyx_tensor_view tv_router{"router", FLYX_DT_BF16, 2, {E, H}, router_w.data(), router_w.size() * 2};
    flyx_tensor_view tv_gu{"gu_q8", FLYX_DT_GGML_Q8_0, 3, {E, 2 * I, H}, gu_q8.data(), gu_q8.size()};
    flyx_tensor_view tv_dn{"dn_q8", FLYX_DT_GGML_Q8_0, 3, {E, H, I}, dn_q8.data(), dn_q8.size()};
    flyx_tensor_view tv_head{"head", FLYX_DT_BF16, 2, {V, H}, head_w.data(), head_w.size() * 2};
    flyx_weight weights[] = {{&tv_embed}, {&tv_norm}, {&tv_router}, {&tv_gu}, {&tv_dn}, {&tv_head}};
    weights[3].activations = FLYX_ACT_Q8;
    weights[4].activations = FLYX_ACT_Q8;
    flyx_block blocks[3]{};
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
    blocks[1].kind = FLYX_BLOCK_MOE;
    blocks[1].moe.hidden = H;
    blocks[1].moe.inter = I;
    blocks[1].moe.n_experts = E;
    blocks[1].moe.top_k = top_k;
    blocks[1].moe.gating = 1;
    blocks[1].moe.norm_weights = 1;
    blocks[1].moe.route_scale = 1.f;
    blocks[1].moe.norm_eps = 1e-20f;
    blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
    blocks[1].moe.router = 2;
    blocks[1].moe.router_bias = -1;
    blocks[1].moe.gate_up = 3;
    blocks[1].moe.down = 4;
    blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
    blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
    blocks[2].kind = FLYX_BLOCK_HEAD;
    blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};
    flyx_model_desc d{};
    d.hidden = H;
    d.vocab = V;
    d.weights = weights;
    d.n_weights = 6;
    d.blocks = blocks;
    d.n_blocks = 3;

    auto query_curve = [&](const char* opt_str, bool* has_hybrid) -> std::vector<flyx_cold_bytes_point> {
      flyx_open_options opts{};
      opts.options = opt_str;
      opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);
      flyx_bmodel* m = nullptr;
      require(api->open(&d, &opts, &m) == 0 && m != nullptr, opt_str);
      if (has_hybrid)
        *has_hybrid = m->offload && m->offload->maps_experts() && m->offload->mapped_experts().hybrid() != nullptr;
      std::vector<flyx_cold_bytes_point> c(size_t(E) + 1);
      require(api->expert_cold_bytes(m, 0, c.data(), E + 1) == E + 1, "M5 hybrid buckets: expert_cold_bytes");
      api->close(m);
      return c;
    };

    const auto c_map = query_curve("head_cert=0,blocks=packed,expert_profile=0,expert_hybrid=0", nullptr);
    require(c_map[0].total > 0.0 && std::abs(c_map[0].mapped_only - c_map[0].total) <= 1e-6 &&
                c_map[0].hybrid_gu == 0.0 && c_map[0].hybrid_gu_down == 0.0 && c_map[0].hybrid_whole == 0.0,
            "M5 hybrid buckets: expert_hybrid=0 places all cold bytes in mapped_only");

    // 6a) Round-10 M1: shared per-device host-read (grant_host_reads) capability probe in estimate_load().cold_path.
    //     (i) Persistent driver refusal of grant_host_reads on an eligible paged Q8_0 gate|up with a successful GPU
    //         mapping must resolve estimate_load().cold_path to 1 (mapped), matching live plan_facts().path == 1.
    //     (ii) Transient host-read probe failure (unverified capability) must leave cold_pad/cold_path unresolved (0/0).
    //     (iii) Separate Q8_0 gate/up whose payload pages are all device-resident (scales in device memory) with a
    //           larger BF16 down plane on host needs no VMM host-read grant, so both estimate_load().cold_path and
    //           live plan_facts().path resolve to 2 (hybrid) even while grant_host_reads is refused.
    {
      struct HostReadsTestGuard {
        ~HostReadsTestGuard() {
          vmm_fault_for_test(0, 0, 0);
          host_reads_refuse_for_test(false);
        }
      } guard;

      flyx_open_options hyb_opts{};
      hyb_opts.options = "head_cert=0,blocks=packed,expert_profile=0,expert_path=hybrid";
      hyb_opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);

      // (i) Known refusal -> resolved mapped (1), matching live open with GPU mapping.
      host_reads_refuse_for_test(true);
      flyx_load_estimate est_ref{};
      require(api->estimate_load(&d, &hyb_opts, 8ull << 30, 8ull << 30, &est_ref) == 0,
              "R10 M1 host-read refusal: estimate_load succeeds");
      flyx_bmodel* m_ref = nullptr;
      require(api->open(&d, &hyb_opts, &m_ref) == 0 && m_ref != nullptr,
              "R10 M1 host-read refusal: open succeeds with GPU mapping");
      const bool ref_mapped = m_ref->offload && m_ref->offload->maps_experts();
      const bool ref_no_hybrid = ref_mapped && m_ref->offload->mapped_experts().hybrid() == nullptr;
      flyx_plan_facts pf_ref{};
      require(api->plan_facts(m_ref, &pf_ref) == 0, "R10 M1 host-read refusal: plan_facts()");
      api->close(m_ref);
      require(ref_mapped && ref_no_hybrid && pf_ref.path == 1 &&
                  est_ref.cold_pad == FLYX_ESTIMATE_COLD_PATH_RESOLVED && est_ref.cold_path == pf_ref.path,
              "R10 M1 host-read refusal: estimate_load().cold_path (1=mapped) matches live plan_facts().path");

      // (iii) Eligible separate gate/up with zero host pages (grant not needed) stays hybrid (2) under refusal.
      {
        const int H_ng = 256;
        const int I_ng = std::max<int>(64, int(((size_t(9) * gran) / (size_t(5) * 40 * size_t(H_ng)) / 32) * 32));
        const size_t gate_stride = size_t(I_ng) * size_t(H_ng);
        const size_t down_stride = size_t(2) * gate_stride;
        const int E_ng = int((size_t(18) * gran) / (size_t(10) * gate_stride));
        const int hot_ng = int((size_t(3) * gran + down_stride - 1) / down_stride);
        const int top_k_ng = std::min(4, E_ng - 1);
        require(E_ng >= 6 && hot_ng > 0 && hot_ng < E_ng, "R10 M1 grant-not-needed: valid geometry");
        const std::vector<uint16_t> ng_router(size_t(E_ng) * H_ng, 0);
        const std::vector<uint8_t> ng_gate(size_t(E_ng) * size_t(I_ng) * (H_ng / 32) * 34, 0);
        const std::vector<uint8_t> ng_up(ng_gate.size(), 0);
        const std::vector<uint16_t> ng_down(size_t(E_ng) * size_t(H_ng) * size_t(I_ng), 0);
        flyx_tensor_view tv_ng_router{"ng_router", FLYX_DT_BF16, 2, {E_ng, H_ng}, ng_router.data(), ng_router.size() * 2};
        flyx_tensor_view tv_ng_gate{"ng_gate", FLYX_DT_GGML_Q8_0, 3, {E_ng, I_ng, H_ng}, ng_gate.data(), ng_gate.size()};
        flyx_tensor_view tv_ng_up{"ng_up", FLYX_DT_GGML_Q8_0, 3, {E_ng, I_ng, H_ng}, ng_up.data(), ng_up.size()};
        flyx_tensor_view tv_ng_down{"ng_down", FLYX_DT_BF16, 3, {E_ng, H_ng, I_ng}, ng_down.data(), ng_down.size() * 2};
        flyx_weight ng_weights[] = {{&tv_embed}, {&tv_norm}, {&tv_ng_router}, {&tv_ng_gate},
                                    {&tv_ng_up}, {&tv_ng_down}, {&tv_head}};
        ng_weights[3].activations = FLYX_ACT_Q8;
        ng_weights[4].activations = FLYX_ACT_Q8;
        flyx_block ng_blocks[3]{};
        ng_blocks[0] = blocks[0];
        ng_blocks[1] = blocks[1];
        ng_blocks[1].moe.hidden = H_ng;
        ng_blocks[1].moe.inter = I_ng;
        ng_blocks[1].moe.n_experts = E_ng;
        ng_blocks[1].moe.top_k = top_k_ng;
        ng_blocks[1].moe.separate_gate_up = 1;
        ng_blocks[1].moe.gate_up = -1;
        ng_blocks[1].moe.gate = 3;
        ng_blocks[1].moe.up = 4;
        ng_blocks[1].moe.down = 5;
        ng_blocks[2] = blocks[2];
        ng_blocks[2].head.w = 6;
        flyx_model_desc d_ng{};
        d_ng.hidden = H_ng;
        d_ng.vocab = V;
        d_ng.weights = ng_weights;
        d_ng.n_weights = 7;
        d_ng.blocks = ng_blocks;
        d_ng.n_blocks = 3;
        flyx_open_options ng_opts{};
        ng_opts.options = "head_cert=0,blocks=packed,expert_profile=0,expert_path=hybrid";
        ng_opts.gpu_experts_plus_one = flyx_encode_cap(hot_ng);
        flyx_load_estimate est_ng{};
        require(api->estimate_load(&d_ng, &ng_opts, 8ull << 30, 8ull << 30, &est_ng) == 0,
                "R10 M1 grant-not-needed: estimate_load succeeds");
        flyx_bmodel* m_ng = nullptr;
        require(api->open(&d_ng, &ng_opts, &m_ng) == 0 && m_ng != nullptr,
                "R10 M1 grant-not-needed: open succeeds");
        flyx_plan_facts pf_ng{};
        require(api->plan_facts(m_ng, &pf_ng) == 0, "R10 M1 grant-not-needed: plan_facts()");
        api->close(m_ng);
        require(pf_ng.path == 2 && est_ng.cold_pad == FLYX_ESTIMATE_COLD_PATH_RESOLVED &&
                    est_ng.cold_path == pf_ng.path,
                "R10 M1 grant-not-needed: estimate_load().cold_path (2=hybrid) matches live plan_facts().path");
      }

      // (ii) Unverified host-read probe (transient OOM faulting the probe page) -> unresolved (0/0).
      host_reads_refuse_for_test(false);
      host_reads_reset_probe_for_test();
      vmm_fault_for_test(1, 1 << 20, CUDA_ERROR_OUT_OF_MEMORY);
      flyx_load_estimate est_unv{};
      require(api->estimate_load(&d, &hyb_opts, 8ull << 30, 8ull << 30, &est_unv) == 0,
              "R10 M1 unverified probe: estimate_load succeeds");
      vmm_fault_for_test(0, 0, 0);
      require(est_unv.cold_pad == 0 && est_unv.cold_path == 0,
              "R10 M1 unverified probe: estimate_load leaves cold_path unresolved (0/0)");
    }

    // Hybrid CPU workers require host-readable mapped expert pages (grant_host_reads); probe via the shared capability
    // check rather than assuming expert_pages_supported() guarantees it on every driver.
    const bool host_reads_ok = expert_host_reads_capability() == HostReadsCap::supported;
    if (!host_reads_ok) {
      std::printf("  skip M5/M6 hybrid buckets: grant_host_reads unavailable on this driver\n");
    } else {
      const auto exp_gu_0 = expected_buckets(0, false);
      const auto exp_gu_p = expected_buckets(cap_partial, false);
      const auto exp_wh_0 = expected_buckets(0, true);
      const auto exp_wh_p = expected_buckets(cap_partial, true);
      require(exp_wh_p[0] > 0.0 && exp_wh_p[3] > 0.0,
              "M5 hybrid buckets: fixture geometry yields both asymmetric and whole-cold slots at cap_partial");

      bool has_hybrid_gu = false;
      const auto c_gu = query_curve(
          "head_cert=0,blocks=packed,expert_profile=0,expert_hybrid=1,expert_hybrid_share=50,expert_hybrid_threads=1,"
          "expert_hybrid_mode=fixed",
          &has_hybrid_gu);
      require(has_hybrid_gu, "M5 hybrid buckets: gate|up-only Q8_0 fixture activates hybrid pool");
      require(std::abs(c_gu[0].mapped_only - exp_gu_0[0]) <= 1.0 && std::abs(c_gu[0].hybrid_gu - exp_gu_0[1]) <= 1.0 &&
                  std::abs(c_gu[0].hybrid_gu_down - exp_gu_0[2]) <= 1.0 &&
                  std::abs(c_gu[0].hybrid_whole - exp_gu_0[3]) <= 1.0,
              "M5 hybrid buckets: gate|up-only mode separates hybrid_gu and hybrid_gu_down at cap=0");
      require(std::abs(c_gu[size_t(cap_partial)].mapped_only - exp_gu_p[0]) <= 1.0 &&
                  std::abs(c_gu[size_t(cap_partial)].hybrid_gu - exp_gu_p[1]) <= 1.0 &&
                  std::abs(c_gu[size_t(cap_partial)].hybrid_gu_down - exp_gu_p[2]) <= 1.0 &&
                  std::abs(c_gu[size_t(cap_partial)].hybrid_whole - exp_gu_p[3]) <= 1.0,
              "M5 hybrid buckets: gate|up-only mode prices partially resident slots at cap_partial as hybrid_gu");

      bool has_hybrid_whole = false;
      const auto c_whole = query_curve(
          "head_cert=0,blocks=packed,expert_profile=0,expert_hybrid=2,expert_hybrid_share=50,expert_hybrid_threads=1,"
          "expert_hybrid_mode=fixed,moe_situ=exact",
          &has_hybrid_whole);
      require(has_hybrid_whole, "M5 hybrid buckets: whole-pair Q8_0 fixture activates hybrid pool");
      require(std::abs(c_whole[0].mapped_only - exp_wh_0[0]) <= 1.0 &&
                  std::abs(c_whole[0].hybrid_gu - exp_wh_0[1]) <= 1.0 &&
                  std::abs(c_whole[0].hybrid_gu_down - exp_wh_0[2]) <= 1.0 &&
                  std::abs(c_whole[0].hybrid_whole - exp_wh_0[3]) <= 1.0,
              "M5 hybrid buckets: whole-pair mode places all cold bytes in hybrid_whole at cap=0");
      // Partially resident pair check: in whole-pair mode at cap_partial, slots with cold gate|up and device-resident
      // down have cpu_ok_down=false; their cold bytes must land in mapped_only, while fully cold slots land in
      // hybrid_whole.
      require(std::abs(c_whole[size_t(cap_partial)].mapped_only - exp_wh_p[0]) <= 1.0 &&
                  std::abs(c_whole[size_t(cap_partial)].hybrid_gu - exp_wh_p[1]) <= 1.0 &&
                  std::abs(c_whole[size_t(cap_partial)].hybrid_gu_down - exp_wh_p[2]) <= 1.0 &&
                  std::abs(c_whole[size_t(cap_partial)].hybrid_whole - exp_wh_p[3]) <= 1.0 &&
                  std::abs((c_whole[size_t(cap_partial)].mapped_only + c_whole[size_t(cap_partial)].hybrid_whole) -
                           c_whole[size_t(cap_partial)].total) <= 1.0,
              "M5 hybrid buckets: partially resident pair in whole-pair mode falls back to mapped_only");

      // Zero-take layer: hybrid pool exists, but expert_hybrid_share=0 hands 0 candidates to CPU -> all mapped_only.
      bool has_hybrid_zero = false;
      const auto c_zero = query_curve(
          "head_cert=0,blocks=packed,expert_profile=0,expert_hybrid=1,expert_hybrid_share=0,expert_hybrid_threads=1,"
          "expert_hybrid_mode=fixed",
          &has_hybrid_zero);
      require(has_hybrid_zero, "M5 hybrid buckets: zero-take fixture still initializes hybrid pool");
      require(c_zero[0].total > 0.0 && std::abs(c_zero[0].mapped_only - c_zero[0].total) <= 1e-6 &&
                  c_zero[0].hybrid_gu == 0.0 && c_zero[0].hybrid_gu_down == 0.0 && c_zero[0].hybrid_whole == 0.0 &&
                  std::abs(c_zero[size_t(cap_partial)].mapped_only - c_zero[size_t(cap_partial)].total) <= 1e-6,
              "M5 hybrid buckets: zero-take hybrid layer classifies all cold bytes as mapped_only");

      // Disabled one-row hybrid layer (hybrid_pays[0] == false): must fall back to mapped_only even with positive take
      // and even when hybrid_value[0].measured is true with positive measured savings (must respect hybrid_pays_for(1)).
      {
        flyx_open_options opts{};
        opts.options =
            "head_cert=0,blocks=packed,expert_profile=0,expert_hybrid=1,expert_hybrid_share=50,expert_hybrid_threads=1,"
            "expert_hybrid_mode=fixed";
        opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);
        flyx_bmodel* m = nullptr;
        require(api->open(&d, &opts, &m) == 0 && m != nullptr, "M5 hybrid buckets: open for disabled-layer check");
        auto* mp = const_cast<MappedExpertPair*>(std::get<MoeBlock>(m->blocks[1]).mapped);
        require(mp != nullptr, "M5 hybrid buckets: layer 1 has mapped pair");
        const std::atomic<bool>* saved_pays = mp->hybrid_pays;
        const HybridValue saved_val = mp->hybrid_value[0];
        std::atomic<bool> off[2] = {false, false};
        mp->hybrid_pays = off;
        mp->hybrid_value[0].measured = true;
        mp->hybrid_value[0].idle_us = 0.f;
        mp->hybrid_value[0].save_us[1] = 100.f;
        mp->hybrid_value[0].save_us[2] = 100.f;
        std::vector<flyx_cold_bytes_point> c_off(size_t(E) + 1);
        require(api->expert_cold_bytes(m, 0, c_off.data(), E + 1) == E + 1, "M5 hybrid buckets: disabled-layer query");
        mp->hybrid_pays = saved_pays;
        mp->hybrid_value[0] = saved_val;
        api->close(m);
        require(c_off[0].total > 0.0 && std::abs(c_off[0].mapped_only - c_off[0].total) <= 1e-6 &&
                    c_off[0].hybrid_gu == 0.0 && c_off[0].hybrid_gu_down == 0.0 && c_off[0].hybrid_whole == 0.0,
                "M5 hybrid buckets: measured-disabled layer (hybrid_pays[0]==false) classifies all bytes as mapped_only");
      }

      // M6 take-bound: top_k=2 with 25% share (take[1]=0, take[2]=1) and E_one = slots_per_gu_page + 1 leaves only 1
      // distinct executable host slot at cap = slots_per_gu_page, so hybrid.cu:47-63 takes 0 and cold bytes must fall
      // back to mapped_only at that cap while cap=0 (E_one >= 2 eligible slots) still buckets into hybrid_gu.
      {
        const int slots_per_gu_page = std::max(2, int(gran / gu_payload_stride));
        const int E_one = slots_per_gu_page + 1;
        const std::vector<uint16_t> r_one(size_t(E_one) * H, 0);
        const std::vector<uint8_t> gu_one(size_t(E_one) * 2 * size_t(I) * (H / 32) * 34, 0);
        const std::vector<uint8_t> dn_one(size_t(E_one) * H * (size_t(I) / 32) * 34, 0);
        flyx_tensor_view tv_r1{"r_one", FLYX_DT_BF16, 2, {E_one, H}, r_one.data(), r_one.size() * 2};
        flyx_tensor_view tv_gu1{"gu_one", FLYX_DT_GGML_Q8_0, 3, {E_one, 2 * I, H}, gu_one.data(), gu_one.size()};
        flyx_tensor_view tv_dn1{"dn_one", FLYX_DT_GGML_Q8_0, 3, {E_one, H, I}, dn_one.data(), dn_one.size()};
        flyx_weight w1[] = {{&tv_embed}, {&tv_norm}, {&tv_r1}, {&tv_gu1}, {&tv_dn1}, {&tv_head}};
        w1[3].activations = FLYX_ACT_Q8;
        w1[4].activations = FLYX_ACT_Q8;
        flyx_block b1[3]{blocks[0], blocks[1], blocks[2]};
        b1[1].moe.n_experts = E_one;
        flyx_model_desc d1{};
        d1.hidden = H;
        d1.vocab = V;
        d1.weights = w1;
        d1.n_weights = 6;
        d1.blocks = b1;
        d1.n_blocks = 3;

        flyx_open_options opts{};
        opts.options =
            "head_cert=0,blocks=packed,expert_profile=0,expert_hybrid=1,expert_hybrid_share=25,expert_hybrid_threads=1,"
            "expert_hybrid_mode=fixed";
        opts.gpu_experts_plus_one = flyx_encode_cap(slots_per_gu_page);
        flyx_bmodel* m1 = nullptr;
        require(api->open(&d1, &opts, &m1) == 0 && m1 != nullptr, "M6 take-bound: open E_one fixture");
        std::vector<flyx_cold_bytes_point> c1(size_t(E_one) + 1);
        require(api->expert_cold_bytes(m1, 0, c1.data(), E_one + 1) == E_one + 1, "M6 take-bound: expert_cold_bytes");
        api->close(m1);
        require(c1[0].hybrid_gu > 0.0 && c1[0].mapped_only == 0.0,
                "M6 take-bound: cap=0 with >=2 eligible slots buckets into hybrid_gu under 25% share");
        require(c1[size_t(slots_per_gu_page)].total > 0.0 &&
                    std::abs(c1[size_t(slots_per_gu_page)].mapped_only - c1[size_t(slots_per_gu_page)].total) <= 1e-6 &&
                    c1[size_t(slots_per_gu_page)].hybrid_gu == 0.0 &&
                    c1[size_t(slots_per_gu_page)].hybrid_gu_down == 0.0 &&
                    c1[size_t(slots_per_gu_page)].hybrid_whole == 0.0,
                "M6 take-bound: cap with only 1 distinct eligible slot under 25% share (take[1]=0) falls back to mapped_only");
      }

      // M3 feasible lower bound: top_k=2 with non-monotone measured table take[1]=1, take[2]=0, share=255, pays=true.
      // At cap=0 (A == E, every slot eligible), every 1-row visit sees c=2 where take[2]=0 (c=1 is unattainable), so
      // all cold bytes must stay in mapped_only; at cap=cap_partial (1 <= A < E), c=1 IS attainable -> hybrid_gu.
      {
        flyx_open_options opts{};
        opts.options =
            "head_cert=0,blocks=packed,expert_profile=0,expert_hybrid=1,expert_hybrid_share=100,expert_hybrid_threads=1,"
            "expert_hybrid_mode=fixed";
        opts.gpu_experts_plus_one = flyx_encode_cap(E / 2);
        flyx_bmodel* m_lb = nullptr;
        require(api->open(&d, &opts, &m_lb) == 0 && m_lb != nullptr,
                "M3 take lower-bound: open Q8_0 fixture with share=100");
        auto* mp = const_cast<MappedExpertPair*>(std::get<MoeBlock>(m_lb->blocks[1]).mapped);
        require(mp != nullptr, "M3 take lower-bound: layer 1 has mapped pair");
        const HybridTake saved_take = mp->hybrid_take[0];
        const std::atomic<bool>* saved_pays = mp->hybrid_pays;
        std::atomic<bool> on[2] = {true, true};
        HybridTake non_mono{};
        non_mono.k[1] = 1;
        non_mono.k[2] = 0;
        mp->hybrid_take[0] = non_mono;
        mp->hybrid_pays = on;
        std::vector<flyx_cold_bytes_point> c_lb(size_t(E) + 1);
        require(api->expert_cold_bytes(m_lb, 0, c_lb.data(), E + 1) == E + 1,
                "M3 take lower-bound: expert_cold_bytes query");
        mp->hybrid_take[0] = saved_take;
        mp->hybrid_pays = saved_pays;
        api->close(m_lb);
        require(c_lb[0].total > 0.0 && std::abs(c_lb[0].mapped_only - c_lb[0].total) <= 1e-6 &&
                    c_lb[0].hybrid_gu == 0.0 && c_lb[0].hybrid_gu_down == 0.0 && c_lb[0].hybrid_whole == 0.0,
                "M3 take lower-bound: cap=0 (all-eligible, c=2 only, take[2]=0) classifies all bytes as mapped_only");
        require(c_lb[size_t(cap_partial)].hybrid_gu > 0.0 &&
                    std::abs(c_lb[size_t(cap_partial)].mapped_only - exp_gu_p[0]) <= 1.0 &&
                    std::abs(c_lb[size_t(cap_partial)].hybrid_gu - exp_gu_p[1]) <= 1.0 &&
                    std::abs(c_lb[size_t(cap_partial)].hybrid_gu_down - exp_gu_p[2]) <= 1.0 &&
                    std::abs(c_lb[size_t(cap_partial)].hybrid_whole - exp_gu_p[3]) <= 1.0,
                "M3 take lower-bound: cap_partial (mixed eligibility, c=1 attainable, take[1]=1) buckets into hybrid_gu");
      }
    }
  }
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
      require(rc == -1 && refused == nullptr && register_calls == 0 && unknown_to_cuda(host_alloc_left) &&
                  cudaPeekAtLastError() == cudaSuccess && why.find("another address") != std::string::npos,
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
    const OffloadPlan no_arch_plan = plan_offload(desc, o4);
    const OffloadPlan with_arch_plan = plan_offload(desc, with_arch);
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
      RatesGuard rg_mid(cpu_win);
      // 1) expert_prefill_min=0 under mid_room: no archive -> fits -> BOTH resolve_expert_path and estimate_load pick
      //    CPU (cold_path == 3) with exact no_arch_plan pinned/pageable byte totals.
      BackendOptions o5 = resolved("gpu_experts=0,expert_prefill_min=0,expert_cpu_planes=0", {});
      o5.keep_expert_archive = o5.expert_prefill_min != 0;
      o5.host_room = mid_room;
      resolve_nvfp4_decode(desc, &o5);
      resolve_expert_path(desc, &o5, nullptr, /*held_pinned=*/0, /*device_vram=*/0);
      flyx_open_options oo{};
      oo.options = "gpu_experts=0,expert_prefill_min=0,expert_cpu_planes=0";
      oo.ple_host_room = mid_room;
      flyx_load_estimate est{};
      require(estimate_load(&desc, &oo, 0, 0, &est) == 0 && !o5.expert_direct && est.cold_path == 3 &&
                  est.offload_pinned_bytes == no_arch_plan.pinned_bytes &&
                  est.offload_pageable_bytes == no_arch_plan.pageable_bytes,
              "L3: expert_prefill_min=0 under mid_room picks CPU in both open and estimate with exact byte totals");
      // 2) expert_prefill_min=1 under the SAME mid_room: archive exceeds 75% host room -> BOTH refuse CPU and pick
      //    hybrid (cold_path == 2).
      BackendOptions o5_arch = resolved("gpu_experts=0,expert_prefill_min=1,expert_cpu_planes=0", {});
      o5_arch.keep_expert_archive = o5_arch.expert_prefill_min != 0;
      o5_arch.host_room = mid_room;
      resolve_nvfp4_decode(desc, &o5_arch);
      resolve_expert_path(desc, &o5_arch, nullptr, /*held_pinned=*/0, /*device_vram=*/0);
      flyx_open_options oo_arch{};
      oo_arch.options = "gpu_experts=0,expert_prefill_min=1,expert_cpu_planes=0";
      oo_arch.ple_host_room = mid_room;
      flyx_load_estimate est_arch{};
      require(estimate_load(&desc, &oo_arch, 0, 0, &est_arch) == 0 && o5_arch.expert_direct &&
                  o5_arch.expert_hybrid > 0 && est_arch.cold_path == 2,
              "L3: expert_prefill_min=1 under mid_room refuses CPU and picks hybrid in both open and estimate");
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
      const OffloadPlan sp_no = plan_offload(s_desc, s_no);
      const OffloadPlan sp_yes = plan_offload(s_desc, s_yes);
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
      require(estimate_load(&s_desc, &soo0, 0, 0, &sest0) == 0 && sest0.cold_path == 3 &&
                  sest0.offload_pinned_bytes == sp_no.pinned_bytes &&
                  sest0.offload_pageable_bytes == sp_no.pageable_bytes &&
                  estimate_load(&s_desc, &soo1, 0, 0, &sest1) == 0 && sest1.cold_path == 2,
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
      require(estimate_load(&s_desc, &s_oo1, 0, 0, &se1) == 0 && se1.cold_path == 2 &&
                  estimate_load(&s_desc, &s_oo4, 0, 0, &se4) == 0 && se4.cold_path == 3,
              "L3: separate gate/up auto-eligible NVFP4 crosses hybrid (1r) -> cpu (4r) in estimate_load");

      // R2-M7: real auto estimate_load -> api->open -> api->plan_facts parity across both sides of a forced 1r/4r
      // crossover on a mappable, hybrid-eligible NVFP4 MoE model (embed + moe + head).
      {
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
        for (const auto [rr, want_path] : {std::pair{1, int32_t(ExpertPath::hybrid)},
                                           std::pair{4, int32_t(ExpertPath::cpu)}}) {
          flyx_open_options oo{};
          oo.options = "head_cert=0,expert_profile=0,embed=gpu,expert_path=auto";
          oo.gpu_experts_plus_one = flyx_encode_cap(4);
          oo.round_rows = rr;
          oo.ple_host_room = 1ull << 30;
          flyx_load_estimate est{};
          require(estimate_load(&od, &oo, 0, 0, &est) == 0 && est.cold_path == want_path,
                  ("R2-M7: auto estimate_load picks expected path at round_rows=" + std::to_string(rr) +
                   " (got " + std::to_string(est.cold_path) + ", want " + std::to_string(want_path) + ")")
                      .c_str());
          flyx_bmodel* bm = nullptr;
          require(api->open(&od, &oo, &bm) == 0 && bm != nullptr,
                  ("R2-M7: auto open succeeds at round_rows=" + std::to_string(rr)).c_str());
          flyx_plan_facts facts{};
          const int frc = api->plan_facts(bm, &facts);
          flyx_cold_state actual{};
          const int arc = api->plan_apply(bm, nullptr, &actual);
          api->close(bm);
          require(frc == 0 && facts.path == est.cold_path && facts.path == want_path,
                  ("R2-M7: opened plan_facts.path matches estimate_load.cold_path at round_rows=" +
                   std::to_string(rr) + " (facts=" + std::to_string(facts.path) +
                   ", est=" + std::to_string(est.cold_path) + ")")
                      .c_str());
          require(arc == 0 && actual.path == want_path &&
                      actual.expert_arithmetic == FLYX_EXPERT_ARITHMETIC_PLACEMENT_INVARIANT,
                  "the bound arithmetic guard allows the q8x hybrid-to-CPU crossover");
        }
      }
    }
    // Verify round_rows propagates into resolve_expert_path and estimate_load.
    BackendOptions o6 = resolved("gpu_experts=0", {});
    o6.round_rows = 4;
    std::string why6;
    resolve_nvfp4_decode(desc, &o6);
    resolve_expert_path(desc, &o6, &why6);
    require(why6.find("4-row rounds") != std::string::npos,
            ("resolve_expert_path reports round_rows in auto reason: " + why6).c_str());
    flyx_open_options oo6{};
    oo6.options = "gpu_experts=0";
    oo6.round_rows = 4;
    flyx_load_estimate est6{};
    require(estimate_load(&desc, &oo6, 0, 0, &est6) == 0, "estimate_load succeeds with round_rows=4");
    // B1 (Gate 4): with rates that cross between hybrid at 1r and cpu at 4r, drafter width may switch paths ONLY when
    // CPU is proven bit-identical to mapped/hybrid (all-NVFP4/Q8_0 file, q8x, GPU-order CPU kernels enabled, archive
    // kept).  Under ggml order, expert_cpu_kernels=0, expert_prefill_min=0, or a mixed NVFP4+BF16 file (>=50% NVFP4),
    // 1r and 4r must resolve to the identical plain-target path.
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
      RatesGuard rg(cross);
      auto pick = [&](const flyx_model_desc& md, const std::string& opt_str, int rr) {
        BackendOptions bo = resolved(opt_str.c_str(), {});
        bo.round_rows = rr;
        bo.keep_expert_archive = bo.expert_prefill_min != 0;
        resolve_nvfp4_decode(md, &bo);
        resolve_expert_path(md, &bo);
        return bo;
      };
      // 1) All-NVFP4 default q8x with archive kept: 1r -> hybrid, 4r -> cpu.
      const auto q1 = pick(desc, "gpu_experts=0", 1);
      const auto q4 = pick(desc, "gpu_experts=0", 4);
      require(q1.expert_direct && q1.expert_hybrid > 0 && !q4.expert_direct,
              "q8x all-NVFP4 crosses from hybrid at 1r to cpu at 4r");
      {
        flyx_open_options oo_q4{};
        oo_q4.options = "gpu_experts=0";
        oo_q4.round_rows = 4;
        flyx_load_estimate est_q4{};
        require(estimate_load(&desc, &oo_q4, 0, 0, &est_q4) == 0 && est_q4.cpu_experts == 0,
                "bit-identical q8x CPU path reports cpu_experts == 0");
      }
      // 2) expert_cpu_order=ggml: 4r must NOT switch to cpu (Gate 4).
      const auto g1 = pick(desc, "gpu_experts=0,expert_cpu_order=ggml", 1);
      const auto g4 = pick(desc, "gpu_experts=0,expert_cpu_order=ggml", 4);
      require(g1.expert_direct && g1.expert_hybrid > 0 && g4.expert_direct && g4.expert_hybrid > 0,
              "expert_cpu_order=ggml pins auto to plain 1r path (Gate 4)");
      // 3) expert_cpu_kernels=0: GPU-order kernel is inactive, so 4r stays on plain path and forced cpu sets cpu_experts.
      const auto k1 = pick(desc, "gpu_experts=0,expert_cpu_kernels=0", 1);
      const auto k4 = pick(desc, "gpu_experts=0,expert_cpu_kernels=0", 4);
      require(k1.expert_direct && k4.expert_direct && k1.expert_hybrid == k4.expert_hybrid,
              "expert_cpu_kernels=0 pins auto to plain 1r path (Gate 4)");
      require(!cpu_path_bit_identical(desc, k1), "expert_cpu_kernels=0 is not bit-identical");
      {
        flyx_open_options oo_k{};
        oo_k.options = "gpu_experts=0,expert_path=cpu,expert_cpu_kernels=0";
        flyx_load_estimate est_k{};
        require(estimate_load(&desc, &oo_k, 0, 0, &est_k) == 0 && est_k.cpu_experts != 0,
                "forced CPU path with expert_cpu_kernels=0 reports cpu_experts != 0");
      }
      // 4) expert_prefill_min=0 (!keep_expert_archive): prompt >16 rows differs, so 4r stays on plain path.
      const auto a1 = pick(desc, "gpu_experts=0,expert_prefill_min=0", 1);
      const auto a4 = pick(desc, "gpu_experts=0,expert_prefill_min=0", 4);
      require(a1.expert_direct && a4.expert_direct && a1.expert_hybrid == a4.expert_hybrid,
              "expert_prefill_min=0 pins auto to plain 1r path (Gate 4)");
      require(!cpu_path_bit_identical(desc, a1), "expert_prefill_min=0 is not bit-identical");
      {
        flyx_open_options oo_a{};
        oo_a.options = "gpu_experts=0,expert_path=cpu,expert_prefill_min=0";
        flyx_load_estimate est_a{};
        require(estimate_load(&desc, &oo_a, 0, 0, &est_a) == 0 && est_a.cpu_experts != 0,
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
      require(m1.expert_direct == m4.expert_direct && m1.expert_hybrid == m4.expert_hybrid,
              "mixed NVFP4+BF16 file pins auto to plain 1r path (Gate 4)");
      // 6) R2-B1: NVFP4 gate_up (2*inter*hidden, ~51% bytes) + Q8_0 down (hidden*inter, ~49% bytes) passes both
      //    nvfp4_expert_offload and nvfp4_expert_file.  Equivalence holds ONLY when Q8_0 loads packed with Q8
      //    activations; blocks=bf16 or --activations exact (FLYX_ACT_FORMAT) must pin auto to 1r and report
      //    cpu_experts != 0 on CPU placement.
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
        // Packed + Q8 activations: bit-identical, crosses non-CPU (1r) -> cpu (4r), cpu_experts == 0.
        const auto p1 = pick(qdesc, "gpu_experts=0", 1);
        const auto p4 = pick(qdesc, "gpu_experts=0", 4);
        require(cpu_path_bit_identical(qdesc, p1) && p1.expert_direct && !p4.expert_direct,
                "R2-B1: packed Q8_0 with Q8 activations is bit-identical and crosses non-CPU (1r) -> cpu (4r)");
        {
          flyx_open_options oo_p{};
          oo_p.options = "gpu_experts=0,expert_path=cpu";
          flyx_load_estimate est_p{};
          require(estimate_load(&qdesc, &oo_p, 0, 0, &est_p) == 0 && est_p.cpu_experts == 0,
                  "R2-B1: packed Q8_0 + Q8 activations CPU path reports cpu_experts == 0");
        }
        // blocks=bf16: Q8_0 converts to BF16 rows -> not bit-identical, pins 4r to 1r, cpu_experts != 0.
        const auto b1 = pick(qdesc, "gpu_experts=0,blocks=bf16", 1);
        const auto b4 = pick(qdesc, "gpu_experts=0,blocks=bf16", 4);
        require(!cpu_path_bit_identical(qdesc, b1) && b1.expert_direct && b4.expert_direct &&
                    b1.expert_hybrid == b4.expert_hybrid,
                "R2-B1: blocks=bf16 pins auto to plain 1r path on NVFP4+Q8_0 (Gate 4)");
        {
          flyx_open_options oo_b{};
          oo_b.options = "gpu_experts=0,expert_path=cpu,blocks=bf16";
          flyx_load_estimate est_b{};
          require(estimate_load(&qdesc, &oo_b, 0, 0, &est_b) == 0 && est_b.cpu_experts != 0,
                  "R2-B1: blocks=bf16 CPU path reports cpu_experts != 0");
        }
        // --activations exact (FLYX_ACT_FORMAT): Q8_0 takes a16h float dot -> not bit-identical, pins 4r to 1r.
        qweights[1].activations = FLYX_ACT_FORMAT;
        const auto x1 = pick(qdesc, "gpu_experts=0", 1);
        const auto x4 = pick(qdesc, "gpu_experts=0", 4);
        require(!cpu_path_bit_identical(qdesc, x1) && x1.expert_direct && x4.expert_direct &&
                    x1.expert_hybrid == x4.expert_hybrid,
                "R2-B1: exact activations (non-Q8) pins auto to plain 1r path on NVFP4+Q8_0 (Gate 4)");
        {
          flyx_open_options oo_x{};
          oo_x.options = "gpu_experts=0,expert_path=cpu";
          flyx_load_estimate est_x{};
          require(estimate_load(&qdesc, &oo_x, 0, 0, &est_x) == 0 && est_x.cpu_experts != 0,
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
  // expert_path=auto host-room guard on the CPU cold-expert path for both NVFP4 (with and without
  // expert_cpu_planes) and GGML block types.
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

    const OffloadPlan sep_plan = plan_offload(d, cpu_opt);
    const OffloadPlan stk_plan = plan_offload(d_stacked, cpu_opt);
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
    require(est.experts_per_layer == E && est.cpu_experts == 0 && est.cold_path == int32_t(ExpertPath::cpu) &&
                est.cold_pad == FLYX_ESTIMATE_COLD_PATH_RESOLVED &&
                est.offload_pinned_bytes == sep_plan.pinned_bytes && est.offload_pinned_bytes > 0,
            "NVFP4 separate_gate_up q8x reports GPU-identical arithmetic and a pinned CPU archive");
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
      require(mat->uses_planes == (planes != 0) && mat->data.empty() == (planes != 0),
              "separate_gate_up cold matrices honor expert_cpu_planes");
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
  const size_t dropped_3 = size_t(E - 4) * ((tv_gate.nbytes + tv_up.nbytes + tv_down.nbytes) / size_t(E));
  require(est_copy.offload_pageable_bytes - est_planes.offload_pageable_bytes == dropped_3 &&
              est_copy.offload_pinned_bytes == est_planes.offload_pinned_bytes,
          "expert_cpu_planes=1 drops exact 3-projection pageable copy for separate_gate_up");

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
    require(estimate_load(&d_nvfp4_q8, &opts_nvfp4_q8, 0, 0, &est) == 0 &&
                bool(est.cpu_experts) == (act == FLYX_ACT_FORMAT),
            "mixed NVFP4/Q8_0 q8x is placement-invariant only with Q8_0 inputs in Q8");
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
    for (bool gpu_order : {false, true}) {
      const bool exact = gpu_order;
      const float beta = gpu_order ? 0.f : 6.f, lbeta = gpu_order ? 0.f : 8.f;
      std::vector<float> ref_visit;
      for (bool planes : {false, true}) {
        if (planes && !gpu_order) continue;
        for (int simd : {0, 256, 512}) {
          ColdMatrix cm_gate(w_gate, 2, lay_g, !planes), cm_up(w_up, 2, lay_u, !planes),
              cm_stk(w_stk, 2, lay_s, !planes), cm_dn(w_dn, 2, lay_d, !planes);
          cm_gate.resolve(simd, true, true, gpu_order, exact, planes);
          cm_up.resolve(simd, true, true, gpu_order, exact, planes);
          cm_stk.resolve(simd, true, true, gpu_order, exact, planes);
          cm_dn.resolve(simd, true, true, gpu_order, exact, planes);
          if (planes) {
            cm_gate.pack_banks(w_gate, lay_g, E, nullptr, E);
            cm_up.pack_banks(w_up, lay_u, E, nullptr, E);
            cm_stk.pack_banks(w_stk, lay_s, E, nullptr, E);
            cm_dn.pack_banks(w_dn, lay_d, E, nullptr, E);
            require(cm_gate.uses_planes && cm_up.uses_planes && cm_dn.uses_planes && cm_gate.data.empty() &&
                        cm_up.data.empty() && cm_dn.data.empty(),
                    "separate cold_visit plane mode uses bank planes without ColdMatrix::data");
          }

          std::vector<float> x_in = x_raw;
          std::vector<ColdQ8> q_in(size_t(n_rows) * (H / 32));
          for (int r = 0; r < n_rows; ++r) {
            cm_gate.prepare(x_in.data() + size_t(r) * H, false);
            cm_gate.quantize(x_in.data() + size_t(r) * H, q_in.data() + size_t(r) * (H / 32));
          }
          std::vector<float> act_stk(size_t(pairs) * I, -1.f), act_sep(size_t(pairs) * I, -2.f);
          cm_stk.project(rpool, groups, true, beta, lbeta, x_in.data(), q_in.data(), act_stk.data());
          cm_gate.project(rpool, groups, true, beta, lbeta, x_in.data(), q_in.data(), act_sep.data(), &cm_up);
          const std::string tag = std::string(dtype == FLYX_DT_GGML_NVFP4 ? "NVFP4" : "Q8_0") +
                                  (gpu_order ? " gpu" : " ggml") + (planes ? " planes" : " copy") +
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
          require(out_v_sep == ref_visit, ("separate cold_visit ISA/planes-invariant: " + tag).c_str());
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
    cm_g.resolve(512, true, true, false, false);
    cm_u.resolve(512, true, true, false, false);
    cm_d.resolve(512, true, true, false, false);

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
    }
    flyx_model_desc d{};
    d.weights = weights.data();
    d.n_weights = int(weights.size());
    d.blocks = blocks.data();
    d.n_blocks = int(blocks.size());

    auto run = [&](const char* opt_str, bool want_planes, bool want_pinned, bool force_bounce = false)
        -> flyx_load_estimate {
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
                "plane-reading CPU path host/pinned estimates match loaded bytes");
      } else {
        require(m.pinned_bytes == plan.pinned_bytes && m.host_bytes - m.pinned_bytes == plan.pageable_bytes,
                "plane-reading CPU path bounce host/pinned bytes match plan");
      }
      const auto& f0 = std::get<MoeBlock>(m.blocks.front());
      for (const auto& mat : {f0.cold_gu, f0.cold_down}) {
        require(mat->uses_planes == want_planes, "uses_planes matches expected mode");
        require(mat->data.empty() == want_planes && mat->scales.empty() == (want_planes || !c.scale),
                "ColdMatrix::data and scales dropped iff uses_planes");
        if (want_planes) {
          require(mat->uses_quant() && mat->plane_quant_dot && mat->plane_shared_kernel && !mat->quant_dot,
                  "plane-reading ColdMatrix resolves plane kernels");
          require(bool(mat->archive_pinned) == want_pinned && mat->archive.empty() == want_pinned,
                  "plane-reading ColdMatrix respects pinned vs bounce archive");
          const std::vector<uint8_t> packed(mat->archive_data(), mat->archive_data() + mat->archive_bytes());
          mat->exchange(0, 1, e, nullptr);
          mat->exchange(0, 1, e, nullptr);
          const std::vector<uint8_t> after(mat->archive_data(), mat->archive_data() + mat->archive_bytes());
          require(packed == after && mat->data.empty(),
                  "exchange round-trips bank planes without ColdMatrix::data");
        }
      }
      return est;
    };

    const auto with_copy =
        run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=0,expert_path_cache=0", false, true);
    const auto with_planes =
        run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=1,expert_path_cache=0", true, true);
    const size_t dropped = size_t(layers) * ((views[0].nbytes + views[1].nbytes) / e + (c.scale ? 2 * sizeof(float) : 0));
    require(with_copy.offload_pageable_bytes - with_planes.offload_pageable_bytes == dropped &&
                with_copy.offload_pinned_bytes == with_planes.offload_pinned_bytes,
            "expert_cpu_planes=1 drops exact ColdMatrix::data + scales from pageable estimate");
    const uint64_t copy_host = with_copy.offload_pinned_bytes + with_copy.offload_pageable_bytes;
    const uint64_t planes_host = with_planes.offload_pinned_bytes + with_planes.offload_pageable_bytes;
    const uint64_t tight_room = uint64_t(double(planes_host) / kCpuPathHostShare) + 1024;
    require(cpu_path_fits_host(planes_host, tight_room) && !cpu_path_fits_host(copy_host, tight_room),
            "expert_path=auto host guard counts only remaining bytes under expert_cpu_planes=1");
    run("expert_path=cpu,expert_cpu_order=gpu,expert_path_cache=0", true, true);  // the default reads the planes
    run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=1,expert_path_cache=0", true, false, true);
    run("expert_path=cpu,expert_cpu_order=ggml,expert_cpu_planes=1,expert_path_cache=0", false, true);
    run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=1,expert_prefill_min=0,expert_path_cache=0", false,
        false);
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

    const OffloadPlan plan_uniform = plan_offload(d, bo_uniform);
    const OffloadPlan plan_profile = plan_offload(d, bo_profile);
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
    const OffloadPlan plan_replaced = plan_offload(d, bo_profile);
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
    const OffloadPlan plan_held = plan_offload(held, bo_profile);
    require(plan_held.hot == plan_profile.hot && !plan_held.cpu_profile.empty(),
            (std::string(label) + ": the same instance's plans read its bytes once").c_str());
    ++held.instance;
    const OffloadPlan plan_next = plan_offload(held, bo_profile);
    require(plan_next.hot == plan_uniform.hot && plan_next.cpu_profile.empty(),
            (std::string(label) + ": another instance at the same address reads the bytes again").c_str());
    interior_byte ^= 1;

    // Merging higher counts into layer 1 must invalidate the cached profile immediately (even within one mtime tick).
    std::vector<ProfileLayer> flip = {
        {{g0, d0}, std::vector<uint64_t>(E, 0)},
        {{g1, d1}, std::vector<uint64_t>(E, 5000)},
    };
    require(merge_expert_profile(file, print, &flip), "merge flipped CPU expert profile");
    const OffloadPlan plan_flipped = plan_offload(d, bo_profile);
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
    require(r.cpu_ggml > 0.0 && r.cpu_gpu > 0.0 && r.cpu_ggml_r1 > 0.0 && r.cpu_gpu_r1 > 0.0,
            "retry produces positive CPU and visit rates");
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
    const OffloadPlan p_unprof = plan_offload(d, unprof);
    const uint64_t bytes_unprof = uint64_t(p_unprof.pinned_bytes) + uint64_t(p_unprof.pageable_bytes);

    BackendOptions prof = resolved(("gpu_experts=2,expert_direct=0,expert_cpu_profile=3" + prof_opt).c_str(), {});
    prof.keep_expert_archive = true;
    resolve_nvfp4_decode(d, &prof);
    const OffloadPlan p_prof = plan_offload(d, prof);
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
    const OffloadPlan p_explicit = plan_offload(d, explicit_cpu, /*held_pinned=*/0, /*device_vram=*/1ull << 20);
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
  require(std::string(src2) == "measured" && r2.link > 0 && r2.cpu_gpu_r1 > 0 && std::filesystem::exists(file_cap),
          "R2-M4: retry after capability error remeasures (not kept) and persists complete record");
  const char* src3 = "";
  (void)expert_path_rates(o_cap, &src3);
  require(std::string(src3) == "kept", "R2-M4: complete measurement is kept in process cache");

  // (2) Syntactically valid checksummed v4 disk record with zero required endpoints must be rejected and overwritten.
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
  partial.cpu_gpu = 20.0;
  partial.exact_vec = 12.0;
  partial.exact_q8 = 12.0;
  partial.cpu_ggml_r1 = 15.0;
  partial.cpu_ggml_r4 = 18.0;
  partial.cpu_gpu_r1 = 0.0;   // missing required visit endpoint
  partial.cpu_gpu_r4 = 0.0;   // missing required visit endpoint
  partial.link_mapped = 0.0;  // missing mapped endpoint
  const std::string encoded = encode_path_rates(k_inc, partial);
  PathRates check_dec{};
  require(!encoded.empty() && decode_path_rates(encoded, k_inc, &check_dec) && check_dec.cpu_gpu_r1 == 0.0,
          "R2-M4: fixture writes a syntactically valid checksummed incomplete v4 record");
  {
    std::ofstream out(file_inc, std::ios::binary | std::ios::trunc);
    out.write(encoded.data(), std::streamsize(encoded.size()));
    require(out.good(), "R2-M4: write incomplete disk record");
  }
  const char* src_inc = "";
  const PathRates r_inc = expert_path_rates(o_inc, &src_inc);
  require(std::string(src_inc) == "measured" && r_inc.cpu_gpu_r1 > 0 && r_inc.cpu_gpu_r4 > 0,
          "R2-M4: incomplete disk record is rejected and remeasured");
  const auto rewritten = interfaces::read_small_file(file_inc, 64u << 10);
  PathRates after{};
  require(rewritten.has_value() && decode_path_rates(*rewritten, k_inc, &after) && after.cpu_gpu_r1 > 0 &&
              after.cpu_gpu_r4 > 0,
          "R2-M4: remeasured complete record overwrites the incomplete disk file");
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
}  // namespace flyx::cuda

int main(int argc, char** argv) {
  using namespace flyx::cuda;
  try {
    if (argc > 1 && std::string(argv[1]) == "sticky") return sticky_main();
    if (argc > 1 && std::string(argv[1]) == "probe-refused") return probe_refused_main();
    if (argc > 1 && std::string(argv[1]) == "probe-retry") return probe_retry_main();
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
      require(flyx_backend_get_api()->probe(&dev) == 0 && dev.max_prefill_rows == kMaxPrefillRows,
              "CUDA probe reports max_prefill_rows == kMaxPrefillRows");
    }
    if (argc > 1 && std::string(argv[1]) == "cpu-profile") {
      cpu_profile_estimate_parity();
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
    expert_page_refusals();
    vision_estimates();
    vision_session_estimates();
    companion_estimates();
    route_budget_and_ticket();
    dense_stream_before_cpu_path();
    kv_estimates();
    copy_layout();
    expert_estimates();
    cold_archive_bounce();
    router_f32_estimates();
    cold_planes_drop_copy();
    ple_beside_offload();
    ple_beside_host_embedding();
    layer_estimates();
    staging_rollover();
    prefill_slab_zero_refused();
    residual_query_extent();
    scratch_planes();
    drafter_dimensions();
    staging_width();
    staging_file_ranges();
    certified_head_capability();
    trimmable_and_granularity();
    strata_scratch_rows();
    copy_chunk_plans();
    copy_ring_shapes();
    copy_ring_auto();
    graph_room_hosted();
    estimate_load_wide_rows();
    graph_host_copies();
    graph_room_estimate_and_keep();
    graph_room_live_plan_parity();
    draft_weights_respects_reserve();
    mapped_plane_alignment();
    single_row_bank_and_gather();
    oom_paths();
    resource_oom_and_retry();
    memory_figures();
    pieces_and_alias();
    arena_packing();
    hybrid_share_accounting();
    hybrid_arm_snapshot_consistency();
    generic_expert_prior();
    page_move_faults();
    refused_page_moves();
    gather_rows_shrink_on_plan_free();
    mapped_offload_abi_metrics();
    mapped_cold_bytes_curve();
    round_planes_placement();
    explicit_pinned_cap_sessions();
    quantized_bytes(DraftQuant::kQ8);
    quantized_bytes(DraftQuant::kNvfp4);
    packed_drafter(false);
    packed_drafter(true);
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
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
