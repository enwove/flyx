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
size_t room_refused_from = 0;  // the room checks refused from this one on (room_calls' count; 0: none)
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
cudaStream_t round_graph_fail_on = nullptr;  // the stream whose next round graph launch is refused, nothing launched
constexpr cudaError_t kRoundGraphError = cudaErrorMemoryAllocation;  // as a graph's first launch can meet
int memory_calls = 0;        // the device's free memory asked (device_free_memory)
int memory_fail_at = 0;      // 1-indexed ask to fail (0 = none)
uint64_t memory_figure = 0;  // the free memory the device tells (0: its own)
int launch_error_calls = 0;  // round_launch_error's asks: a round's work queued (submit_round, launch_batch)
int launch_error_at = 0;     // 1-indexed ask that answers kLaunchError (0 = none)
// A launch error the context does not keep (fail_exception tells no failed context): round_launch_error's injected one.
constexpr cudaError_t kLaunchError = cudaErrorLaunchOutOfResources;
int graph_launch_calls = 0;    // batch_graph_launch's launches: a batch's graph (launch_batch's batched path)
int graph_launch_fail_at = 0;  // 1-indexed launch refused with kGraphLaunchError, nothing launched (0 = none)
// A batch graph's first launch uploads it, which may find no device memory: the refusal batch_graph_launch injects.
constexpr cudaError_t kGraphLaunchError = cudaErrorMemoryAllocation;
int ring_event_calls = 0;    // ring_event_record's records: a ring entry's event (queue_ring_entry)
int ring_event_fail_at = 0;  // 1-indexed record failed with kRingEventError, nothing recorded (0 = none)
// An error the context does not keep (fail_exception tells no failed context): the record ring_event_record fails.
constexpr cudaError_t kRingEventError = cudaErrorInvalidResourceHandle;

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

// A wide batch's head_certify scratch is made with the certified head's copies (make_head_fp8: alloc_batch_cert), none
// before a head is certified (alloc_batch makes the batch's logits alone) and none for a head that is not (a softcapped
// one); a refusal of any of their allocations, or of every allocation past the batch's logits, leaves the head
// uncertified and nothing made for it held, the open going on; trim's step that gives back the certified head gives the
// scratch back with it, and while both are held they count as copies kept for speed (head_speed_bytes,
// flyx_memory_info::speed).
void batch_cert_scratch() {
  auto model = [](flyx_bmodel& m, float softcap) {
    HeadBlock h{};
    h.hidden = 32;
    h.vocab = 64;
    auto* w = m.alloc<bf16>(size_t(h.hidden) * h.vocab);
    CK(cudaMemset(w, 0, size_t(h.hidden) * h.vocab * sizeof(bf16)));
    h.w = w;
    h.softcap = softcap;
    m.blocks.emplace_back(h);
    m.vocab = h.vocab;
    m.wide_rows = FLYX_MAX_WIDE_ROWS;
  };
  // No room past the batch's head (the logits): the open's order goes on, no head certified and nothing of a
  // certificate held, whether the head could be certified or not.
  for (const float softcap : {1.f, 0.f}) {
    flyx_bmodel m;
    model(m, softcap);
    const size_t before = m.bytes;
    room_refused_from = room_calls + 2;  // alloc_batch's first allocation, the logits, goes
    bool unwound = false;
    try {
      alloc_batch(&m);
      make_head_fp8(&m);
    } catch (const OutOfDeviceMemory&) {
      unwound = true;
    }
    room_refused_from = 0;
    require(!unwound && m.batch && m.batch->logits && !m.has_certified_head && batch_cert_bytes(&m) == 0 &&
                m.bytes == before + batch_logits_bytes(&m),
            "a refusal past the batch's head: the open goes on, no certified head and no scratch for one");
  }
  {
    flyx_bmodel m;
    model(m, 1.f);
    const size_t before = m.bytes;
    alloc_batch(&m);
    require(m.batch && m.batch->logits && batch_cert_bytes(&m) == 0,
            "a wide batch's head at open, and no head_certify scratch before a head is certified");
    make_head_fp8(&m);
    require(!m.has_certified_head && batch_cert_bytes(&m) == 0 && m.bytes == before + batch_logits_bytes(&m) &&
                head_speed_bytes(&m) == 0,
            "a softcapped head: no certified head, nor the batch's scratch for one");
  }
  {
    flyx_bmodel m;
    model(m, 0.f);
    alloc_batch(&m);
    const size_t batched = m.bytes;
    make_head_fp8(&m);
    const size_t certified = m.bytes;
    const uint64_t scratch = batch_cert_bytes(&m);
    flyx_memory_info mi{};
    require(m.has_certified_head && scratch > 0 && head_speed_bytes(&m) == certified - batched &&
                memory(&m, &mi) == 0 && mi.speed == head_speed_bytes(&m),
            "a certified head: its copies and the batch's scratch made with them, counted for speed");
    require(trim(&m, UINT64_MAX) == certified - batched && !m.has_certified_head && batch_cert_bytes(&m) == 0 &&
                head_speed_bytes(&m) == 0 && m.bytes == batched,
            "trim gives back the certified head and the batch's scratch with it");
  }
  // A refusal at each of the certified head's allocations (its copies, the batch's scratch): the head goes without,
  // and everything made for it is given back.
  size_t made = 0;
  {
    flyx_bmodel m;
    model(m, 0.f);
    alloc_batch(&m);
    const size_t asked = room_calls;
    make_head_fp8(&m);
    made = room_calls - asked;
    require(m.has_certified_head && made > 3, "the certified head's copies and the batch's scratch, one by one");
  }
  for (size_t j = 1; j <= made; ++j) {
    flyx_bmodel m;
    model(m, 0.f);
    alloc_batch(&m);
    const size_t batched = m.bytes;
    room_refused_from = room_calls + j;
    bool unwound = false;
    try {
      make_head_fp8(&m);
    } catch (const OutOfDeviceMemory&) {
      unwound = true;
    }
    room_refused_from = 0;
    require(!unwound && !m.has_certified_head && batch_cert_bytes(&m) == 0 && head_speed_bytes(&m) == 0 &&
                m.bytes == batched,
            ("a refusal at the certified head's allocation " + std::to_string(j) + " of " + std::to_string(made) +
             ": no certified head, everything made for it given back")
                .c_str());
  }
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

// n bf16 values in [-0.25, 0.25) from a seeded generator.
std::vector<uint16_t> random_bf16(size_t n, uint32_t seed) {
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
}

// A model of one MoE layer of 32 experts between an embedding and a head, its prefill and round programs, and two
// prompts of 16 tokens.  Its gate|up in IQ2_XXS, the CPU's type (66 bytes a block of 256: the scale 2^-9 in binary16,
// then random grid indices, signs and block scales): 2,162,688 bytes, more than a VMM granule.
struct TinyMoe {
  static constexpr int H = 256, I = 512, E = 32, V = 64;
  std::vector<uint8_t> gu_bytes = std::vector<uint8_t>(size_t(E) * 2 * I * (H / 256) * 66);
  std::vector<uint16_t> embed_w, router_w, down_w, head_w;
  std::vector<float> norm_w = std::vector<float>(H, 1.f);
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  flyx_block blocks[3]{};
  flyx_model_desc d{};
  const flyx_node pf_nodes[3] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 1, 0}};
  const flyx_program pf_prog{FLYX_PHASE_PREFILL, 0, 32, 3, pf_nodes, 0, nullptr, 0};
  const flyx_node rd_nodes[5] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                 {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
  const flyx_program rd_prog{FLYX_PHASE_ROUND, 0, 1, 5, rd_nodes, 0, nullptr, 0};
  std::vector<int32_t> prompts[2] = {std::vector<int32_t>(16), std::vector<int32_t>(16)};

  TinyMoe() {
    uint32_t seed = 606u;
    for (size_t b = 0; b < gu_bytes.size(); b += 66) {
      gu_bytes[b] = 0x00, gu_bytes[b + 1] = 0x18;
      for (size_t k = 2; k < 66; ++k) gu_bytes[b + k] = uint8_t((seed = seed * 1664525u + 1013904223u) >> 24);
    }
    embed_w = random_bf16(size_t(V) * H, 101u);
    router_w = random_bf16(size_t(E) * H, 202u);
    down_w = random_bf16(size_t(E) * H * I, 404u);
    head_w = random_bf16(size_t(V) * H, 505u);
    // Weights 0..5: the embedding, the MoE block's norm, router, gate|up and down, the head.
    auto view = [&](const char* name, int dtype, std::vector<int64_t> shape, const void* data, size_t bytes) {
      flyx_tensor_view v{};
      v.name = name;
      v.dtype = dtype;
      v.ndim = int32_t(shape.size());
      for (size_t k = 0; k < shape.size(); ++k) v.shape[k] = shape[k];
      v.data = data;
      v.nbytes = bytes;
      views.push_back(v);
    };
    view("embed", FLYX_DT_BF16, {V, H}, embed_w.data(), embed_w.size() * 2);
    view("norm", FLYX_DT_F32, {H}, norm_w.data(), norm_w.size() * 4);
    view("router", FLYX_DT_BF16, {E, H}, router_w.data(), router_w.size() * 2);
    view("gate_up", FLYX_DT_GGML_IQ2_XXS, {E, 2 * I, H}, gu_bytes.data(), gu_bytes.size());
    view("down", FLYX_DT_BF16, {E, H, I}, down_w.data(), down_w.size() * 2);
    view("head", FLYX_DT_BF16, {V, H}, head_w.data(), head_w.size() * 2);
    weights.resize(views.size());
    for (size_t i = 0; i < views.size(); ++i) weights[i].t = &views[i];
    weights[3].activations = FLYX_ACT_Q8;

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

    d.hidden = H;
    d.vocab = V;
    d.weights = weights.data();
    d.n_weights = int32_t(weights.size());
    d.blocks = blocks;
    d.n_blocks = 3;
    for (int i = 0; i < 16; ++i) {
      prompts[0][size_t(i)] = (i * 5 + 3) % V;
      prompts[1][size_t(i)] = (i * 11 + 7) % V;
    }
  }
  TinyMoe(const TinyMoe&) = delete;
  TinyMoe& operator=(const TinyMoe&) = delete;
};

// A batch whose rounds run one after the other (launch_batch's serial path: routed experts) is one launch to the
// hybrid experts' CPU workers, after every round is valid, as a launch() round is (HybridPool::launches); a batch
// refused wakes none, nor counts a launch where its first member's round graph launch is refused, nothing gone out.
// The workers' part changes no value: two sessions' tokens, batched or each alone, are those of the model without the
// hybrid.
void serial_batch_wakes() {
  if (!vmm_supported() || !expert_pages_supported()) {
    std::printf("  skip serial_batch_wakes: the driver maps no expert pages\n");
    return;
  }
  constexpr int kRounds = 8;
  const TinyMoe t;
  const flyx_model_desc& d = t.d;
  const flyx_program &pf_prog = t.pf_prog, &rd_prog = t.rd_prog;
  const std::vector<int32_t>* prompts = t.prompts;

  const flyx_backend_api* api = flyx_backend_get_api();
  struct Run {
    std::vector<int32_t> tokens[2];
    bool hybrid = false;    // the model has the hybrid's workers
    bool once = true;       // every launch() and launch_batch one launch
    bool refused = false;   // a batch refused woke none
    bool graph_refused = false;  // a batch refused at its first member's round graph launch counted no launch
    uint32_t handed = 0;    // the rounds' visits that handed the CPU host experts
  };
  // The two prompts' next kRounds tokens, every round of the two launched together (launch_batch) or each alone.
  auto run = [&](const std::string& options, bool batched) {
    Run out;
    flyx_open_options opts{};
    opts.options = options.c_str();
    // Every expert on host pages: a mapped layer's planes take the device pages of whole resident slots of its widest
    // plane (down's, 256 KiB an expert), so with 8 or more resident gate|up's first page, 31 experts' of a granule of
    // 2 MiB, is the device's and no expert's gate|up lies on host pages alone (ExpertAddressSpace::cpu_readable).
    opts.gpu_experts_plus_one = flyx_encode_cap(0);
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, ("open the tiny MoE model: " + options).c_str());
    flyx_plan *pf = nullptr, *rd = nullptr;
    flyx_seq* seqs[2] = {nullptr, nullptr};
    auto cleanup = [&]() {
      for (flyx_seq* s : seqs)
        if (s) api->seq_free(s);
      if (rd) api->plan_free(rd);
      if (pf) api->plan_free(pf);
      if (m) api->close(m);
    };
    try {
      require(api->lower(m, &pf_prog, &pf) == 0 && api->lower(m, &rd_prog, &rd) == 0, "lower prefill and round plans");
      for (flyx_seq*& s : seqs) require(api->seq_new(m, 64, &s) == 0 && s != nullptr, "allocate a sequence");
      const HybridPool* pool = m->offload ? m->offload->hybrid() : nullptr;
      out.hybrid = pool != nullptr;
      auto wakes = [&] { return pool ? pool->launches() : 0; };
      flyx_gen_params gen{};
      gen.top_p = 1.f;
      gen.limit = 64;
      flyx_round_result r{};
      for (int k = 0; k < 2; ++k) {
        require(api->prefill(pf, seqs[k], prompts[k].data(), int32_t(prompts[k].size()), &gen) == 0, "prefill");
        require(api->read(seqs[k], &r) == 0 && r.n_tokens == 1, "read the prefill's token");
        out.tokens[k].push_back(r.tokens[0]);
      }
      flyx_plan* const plans[] = {rd, rd};
      const flyx_gen_params* const gens[] = {&gen, &gen};
      for (int round = 0; round < kRounds; ++round) {
        const uint64_t before = wakes();
        if (batched) {
          require(api->launch_batch(plans, seqs, gens, 2) == 0, "launch a batch of two rounds");
        } else {
          for (flyx_seq* s : seqs) require(api->launch(rd, s, &gen) == 0, "launch a round");
        }
        if (pool) out.once = out.once && wakes() == before + (batched ? 1 : 2);
        for (int k = 0; k < 2; ++k) {
          require(api->read(seqs[k], &r) == 0 && r.n_tokens == 1, "read a round's token");
          out.tokens[k].push_back(r.tokens[0]);
        }
      }
      flyx_seq* const twice[] = {seqs[0], seqs[0]};  // a sequence twice: refused before any round is submitted
      const uint64_t before = wakes();
      out.refused = api->launch_batch(plans, twice, gens, 2) != 0 && wakes() == before;
      if (batched) {  // the first member's round graph launch refused (round_graph_launch, injected): nothing went out
        round_graph_fail_on = seqs[0]->st;
        const int rc = api->launch_batch(plans, seqs, gens, 2);
        out.graph_refused = round_graph_fail_on == nullptr && rc != 0 && wakes() == before;
        round_graph_fail_on = nullptr;
      }
      for (flyx_seq* s : seqs) {
        HybridVisit v{};
        if (s->own.hybrid_visit) CK(cudaMemcpy(&v, s->own.hybrid_visit, sizeof(v), cudaMemcpyDeviceToHost));
        out.handed += v.handed;
      }
      cleanup();
      return out;
    } catch (...) {
      cleanup();
      throw;
    }
  };
  // Expert gathers off: a round that gathers its layer's cold experts hands the CPU none (moe_layer), and the load may
  // find that single-row rounds' gathers pay (ExpertAddressSpace::select_gather).
  const std::string base = "head_cert=0,blocks=packed,expert_profile=0,expert_gather=0";
  const std::string hybrid = base + ",expert_hybrid=1,expert_hybrid_share=100,expert_hybrid_threads=1";
  const Run alone = run(hybrid, false);
  if (!alone.hybrid) {
    std::printf("  skip serial_batch_wakes: host reads on expert pages not supported\n");
    return;
  }
  const Run batched = run(hybrid, true), plain = run(base + ",expert_hybrid=0", true);
  require(alone.once && batched.once, "the hybrid's workers see one launch a launch() and one a batch of two");
  require(batched.refused, "a batch refused wakes the hybrid's workers not");
  require(batched.graph_refused, "a batch refused at its first member's round graph launch counts no launch of theirs");
  require(batched.handed > 0, "the batches' rounds hand the CPU host experts");
  require(batched.tokens[0] == plain.tokens[0] && batched.tokens[1] == plain.tokens[1] &&
              alone.tokens[0] == plain.tokens[0] && alone.tokens[1] == plain.tokens[1],
          "two sessions batched or alone with the hybrid give the tokens without it");
}

// The serial path's ordering of a later member's failure (launch_batch's contract): with the first member's round gone
// out, the second member's submission fails before its round went out (its round's graph launch refused:
// round_graph_launch, injected, nothing of the round queued).  The batch is not refused (the first member's round would
// run again); the second member keeps its state and the error for its read, where its round would be read: after the
// round it launched alone before the batch, before the one it launches after it (before any read, or once that round
// before is read, as the engine's two rounds in flight do).  Its reads give the round before, then the failure, once,
// ready() saying so, then the round after, the one it gets alone; it goes on as it would alone: its checkpoint is at
// the position it read, and its next rounds are those of a sequence the batch never reached.
void serial_submit_order() {
  constexpr int kRounds = 4;
  const TinyMoe t;
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_open_options opts{};
  opts.options = "head_cert=0,blocks=packed,expert_profile=0";
  flyx_bmodel* m = nullptr;
  require(api->open(&t.d, &opts, &m) == 0 && m != nullptr, "open the tiny MoE model, its experts on the device");
  flyx_plan *pf = nullptr, *rd = nullptr;
  flyx_seq* seqs[3] = {};  // the batch's two members, and the second one's prompt alone
  auto cleanup = [&]() {
    for (flyx_seq* s : seqs)
      if (s) api->seq_free(s);
    if (rd) api->plan_free(rd);
    if (pf) api->plan_free(pf);
    api->close(m);
  };
  try {
    require(!m->batch || serial_batch_model(m), "the tiny MoE model's batches take the serial path");
    require(api->lower(m, &t.pf_prog, &pf) == 0 && api->lower(m, &t.rd_prog, &rd) == 0,
            "lower prefill and round plans");
    for (flyx_seq*& s : seqs) require(api->seq_new(m, 64, &s) == 0 && s != nullptr, "allocate a sequence");
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = 64;
    flyx_round_result r{};
    const std::vector<int32_t>* prompt[3] = {&t.prompts[0], &t.prompts[1], &t.prompts[1]};
    auto start = [&](int k) {
      require(api->rewind(seqs[k], 0, 0) == 1, "rewind a sequence to the start");
      require(api->prefill(pf, seqs[k], prompt[k]->data(), int32_t(prompt[k]->size()), &gen) == 0 &&
                  api->read(seqs[k], &r) == 0,
              "prefill a prompt and read its token");
    };
    start(2);
    std::vector<flyx_round_result> want;  // the second prompt's rounds alone
    for (int round = 0; round < kRounds; ++round) {
      require(api->launch(rd, seqs[2], &gen) == 0 && api->read(seqs[2], &r) == 0, "a round of the prompt alone");
      want.push_back(r);
    }
    auto same = [](const flyx_round_result& a, const flyx_round_result& b) {
      return a.position == b.position && a.n_tokens == b.n_tokens && a.n_tokens > 0 && a.tokens[0] == b.tokens[0];
    };
    const std::string why = cudaGetErrorString(kRoundGraphError);
    for (const bool read_before : {false, true}) {
      start(0);
      start(1);
      // The second member's round alone, unread, from its graph: the batch's round of it comes from that graph too.
      const uint64_t from_graph = seqs[1]->graph_stats.from_graph;
      require(api->launch(rd, seqs[1], &gen) == 0, "launch the second member's round alone");
      require(seqs[1]->graph_stats.from_graph == from_graph + 1, "its round launched from its graph");
      flyx_plan* const plans[] = {rd, rd};
      flyx_seq* const members[] = {seqs[0], seqs[1]};
      const flyx_gen_params* const gens[] = {&gen, &gen};
      round_graph_fail_on = seqs[1]->st;
      const int rc = api->launch_batch(plans, members, gens, 2);
      const bool refused = round_graph_fail_on == nullptr;
      round_graph_fail_on = nullptr;
      require(refused, "the second member's round graph launch is refused");
      require(rc == 0, "a later member's submission that fails before its round went out refuses no batch");
      auto launch_after = [&] {
        require(api->launch(rd, seqs[1], &gen) == 0, "launch the second member's round after the batch");
      };
      if (!read_before) launch_after();
      require(api->read(seqs[0], &r) == 0 && api->read(seqs[0], &r) < 0, "the first member's round went out once");
      require(api->read(seqs[1], &r) == 0 && same(r, want[0]),
              "the second member's read gives the round it launched before the batch first");
      if (read_before) launch_after();
      const int due = api->ready(seqs[1]);
      require(api->read(seqs[1], &r) < 0 && std::strstr(api->last_error(), why.c_str()) != nullptr,
              "then the failure, naming it, before the round launched after the batch");
      require(api->read(seqs[1], &r) == 0 && same(r, want[1]),
              "then the round launched after the batch, the one it gets alone");
      require(api->read(seqs[1], &r) < 0 && std::strstr(api->last_error(), "no round in flight") != nullptr,
              "and the failure once");
      require(due == 1, "its ready() before the failure's read said that read was due");
      require(api->checkpoint(seqs[1], 0) == want[1].position, "its checkpoint is at the position it read");
      for (int round = 2; round < kRounds; ++round)
        require(api->launch(rd, seqs[1], &gen) == 0 && api->read(seqs[1], &r) == 0 && same(r, want[size_t(round)]),
                "its next rounds are those it gets alone");
    }
    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}

// The bus bill's samples (backend option bus_bill=1: every fixed-width round of a request decoding alone audited, its
// visits charged): one for each round that went out, counted as it goes out (BusBill::audited).  No launch the test can
// refuse reaches an audited round before it goes out: the round runs eagerly (its graph's refused launch cannot be
// its), so what is checked is that a sample still counts once it does, the bill's divisor its rounds.
void bus_bill_samples() {
  constexpr int kRounds = 5;
  const TinyMoe t;
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_open_options opts{};
  opts.options = "head_cert=0,blocks=packed,expert_profile=0,bus_bill=1";
  flyx_bmodel* m = nullptr;
  require(api->open(&t.d, &opts, &m) == 0 && m != nullptr, "open the tiny MoE model, its bus bill every round");
  flyx_plan *pf = nullptr, *rd = nullptr;
  flyx_seq* s = nullptr;
  auto cleanup = [&]() {
    if (s) api->seq_free(s);
    if (rd) api->plan_free(rd);
    if (pf) api->plan_free(pf);
    api->close(m);
  };
  try {
    require(api->lower(m, &t.pf_prog, &pf) == 0 && api->lower(m, &t.rd_prog, &rd) == 0,
            "lower prefill and round plans");
    require(api->seq_new(m, 64, &s) == 0 && s != nullptr, "allocate a sequence");
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = 64;
    flyx_round_result r{};
    require(api->request_boundary(s, 1) == 0, "a request begins");
    require(api->prefill(pf, s, t.prompts[0].data(), int32_t(t.prompts[0].size()), &gen) == 0 && api->read(s, &r) == 0,
            "prefill a prompt and read its token");
    for (int round = 0; round < kRounds; ++round)
      require(api->launch(rd, s, &gen) == 0 && api->read(s, &r) == 0, "a round");
    require(api->request_boundary(s, 0) == 0, "the request ends: its bill published");
    flyx_device_stats stats{};
    require(api->device_stats(&stats) == 0, "the device's stats");
    char what[160];
    std::snprintf(what, sizeof(what), "the bill counts a sample for each audited round that went out (%llu samples, "
                  "%llu rounds, %d launched)", (unsigned long long)stats.bus_bill.samples,
                  (unsigned long long)stats.bus_bill.rounds, kRounds);
    require(stats.bus_bill.present && stats.bus_bill.samples == uint64_t(kRounds) &&
                stats.bus_bill.rounds == uint64_t(kRounds),
            what);
    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}

// A CPU cold-expert visit's failure is its sequence's until a rewind recovers it: a batch with that sequence is refused
// before any of its rounds goes out, and as the scheduler then launches each round alone the other's goes out once
// and its own is refused, naming the failure; its ready() and read() report it, the read after a ready() that did
// too; and every round of the other, and of its own after the rewind, is the one it gets alone.  The failure is a
// visit posted to the driver for the sequence with no expert its routes can name (cold_rows: "invalid MoE router
// expert ID"), what a round's visit that failed leaves the driver with (ColdDriver::take_error hands it over once).
void serial_batch_failure() {
  constexpr int kRounds = 4;
  constexpr const char* kWhy = "invalid MoE router expert ID";
  const TinyMoe t;
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_open_options opts{};
  opts.options = "head_cert=0,blocks=packed,expert_profile=0,expert_path=cpu";
  opts.gpu_experts_plus_one = flyx_encode_cap(0);  // every expert the CPU's
  flyx_bmodel* m = nullptr;
  require(api->open(&t.d, &opts, &m) == 0 && m != nullptr, "open the tiny MoE model, its experts on the CPU");
  flyx_plan *pf = nullptr, *rd = nullptr;
  flyx_seq* seqs[2] = {nullptr, nullptr};
  auto cleanup = [&]() {
    for (flyx_seq* s : seqs)
      if (s) api->seq_free(s);
    if (rd) api->plan_free(rd);
    if (pf) api->plan_free(pf);
    api->close(m);
  };
  try {
    ColdWorkspace* ws = m->offload ? m->offload->experts() : nullptr;
    if (!ws || !ws->driver) {
      std::printf("  skip serial_batch_failure: no CPU cold-expert driver\n");
      cleanup();
      return;
    }
    require(api->lower(m, &t.pf_prog, &pf) == 0 && api->lower(m, &t.rd_prog, &rd) == 0,
            "lower prefill and round plans");
    for (flyx_seq*& s : seqs) require(api->seq_new(m, 64, &s) == 0 && s != nullptr, "allocate a sequence");
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = 64;
    flyx_plan* const plans[] = {rd, rd};
    const flyx_gen_params* const gens[] = {&gen, &gen};
    flyx_round_result r{};
    auto failed_with_why = [&](int rc) { return rc < 0 && std::strstr(api->last_error(), kWhy) != nullptr; };
    auto read_token = [&](int k, std::vector<int32_t>* got, const char* what) {
      require(api->read(seqs[k], &r) == 0 && r.n_tokens == 1, what);
      got->push_back(r.tokens[0]);
    };
    auto start = [&](int k, std::vector<int32_t>* got) {
      require(api->prefill(pf, seqs[k], t.prompts[k].data(), int32_t(t.prompts[k].size()), &gen) == 0, "prefill");
      read_token(k, got, "read the prefill's token");
    };
    auto alone = [&](int k, std::vector<int32_t>* got) {
      require(api->launch(rd, seqs[k], &gen) == 0, "launch a round");
      read_token(k, got, "read a round's token");
    };
    // What each sequence gets alone: its prompt's token and kRounds rounds'.
    std::vector<int32_t> want[2];
    for (int k = 0; k < 2; ++k) {
      start(k, &want[k]);
      for (int round = 0; round < kRounds; ++round) alone(k, &want[k]);
      require(api->rewind(seqs[k], 0, 0) == 1, "rewind to the start");
    }
    // As a round's visit that failed leaves it: posted under the lock the rounds post theirs under, its ticket the
    // last one, which the GPU wrote already (every round of the model's done).
    auto fail_visit = [&](flyx_seq* s) {
      std::lock_guard<std::mutex> submit(ws->submit_mutex);
      ws->driver->drain();
      MoeBlock none{};  // no expert: its first route names none
      none.top_k = 1;
      ws->driver->post({&none, s, s->st, 1, ws->next_ticket, false});
      ws->driver->drain();
    };
    std::vector<int32_t> got[2];
    for (int k = 0; k < 2; ++k) start(k, &got[k]);
    fail_visit(seqs[1]);
    if (api->launch_batch(plans, seqs, gens, 2) != 0) {
      require(api->read(seqs[0], &r) != 0, "a batch refused ran none of its rounds");
      require(api->launch(rd, seqs[0], &gen) == 0, "the other sequence's round alone goes out");
      require(failed_with_why(api->launch(rd, seqs[1], &gen)), "the failed sequence's round alone is refused");
    } else {
      require(failed_with_why(api->read(seqs[1], &r)), "the failed sequence's read reports it");
    }
    read_token(0, &got[0], "read the other sequence's round");
    require(api->read(seqs[0], &r) != 0, "the other sequence's round went out once");
    require(failed_with_why(api->ready(seqs[1])), "ready() reports the failure");
    require(failed_with_why(api->read(seqs[1], &r)), "read() reports the failure");
    require(failed_with_why(api->launch_batch(plans, seqs, gens, 2)) && api->read(seqs[0], &r) != 0,
            "a batch with the failed sequence is refused, naming the failure, and runs nothing");
    require(api->rewind(seqs[1], 0, 0) == 1, "a rewind to the start recovers the failed sequence");
    got[1].clear();  // its rounds from the prompt on, as want[1]
    start(1, &got[1]);
    alone(1, &got[1]);
    for (int round = 1; round < kRounds; ++round) {
      require(api->launch_batch(plans, seqs, gens, 2) == 0, "launch a batch of two rounds");
      for (int k = 0; k < 2; ++k) read_token(k, &got[k], "read a batch's round");
    }
    require(got[0] == want[0] && got[1] == want[1], "every round of the two the one it gets alone");
    // A round that came back, then a failure of its visits: ready() reports it, and so does the read after it.
    require(api->launch(rd, seqs[1], &gen) == 0, "launch a round");
    CK(cudaStreamSynchronize(seqs[1]->st));
    fail_visit(seqs[1]);
    require(failed_with_why(api->ready(seqs[1])), "ready() reports the failure of a round that came back");
    require(failed_with_why(api->read(seqs[1], &r)), "and the read after it reports it too");
    require(api->rewind(seqs[1], 0, 0) == 1, "a rewind to the start recovers it again");
    std::vector<int32_t> again;
    start(1, &again);
    for (int round = 0; round < kRounds; ++round) alone(1, &again);
    require(again == want[1], "the recovered sequence's rounds are the ones it gets alone");
    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}

// A model of an attention layer (K/V state 0), a gated delta net (state 1) and an MLP layer between an embedding and a
// head, bf16 weights of seeded values, float32 norms of ones and the delta net's convolution, decay and bias of small
// seeded values, and its prefill and round programs: no block of it serial_batch_model names, so its rounds of several
// sessions run together (BatchRounds).  Where its delta net's chunked prefill runs (gdn_chunk_takes) its passes keep
// the state at a multiple of prefill_align() (32) inside them for checkpoint().
struct TinyDense {
  static constexpr int H = 128, I = 256, V = 256, kHeads = 2, kKv = 1, kHd = 64, kDk = 128, kDv = 128, kConv = 4;
  static constexpr int kMixed = 2 * kDk + kDv;  // the delta net's q|k|v channels (nk = nv = 1)
  std::vector<uint16_t> embed_w, q_w, k_w, v_w, o_w, qkv_w, z_w, b_w, a_w, out_w, gate_w, up_w, down_w, head_w;
  std::vector<float> ones = std::vector<float>(H, 1.f), conv_w, a_log = {-1.f}, dt_bias = {0.f};
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  flyx_state states[2]{};
  flyx_block blocks[5]{};
  flyx_model_desc d{};
  const flyx_node pf_nodes[5] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                 {FLYX_NODE_RUN, 3, 0, 0}, {FLYX_NODE_RUN, 4, 1, 0}};
  const flyx_program pf_prog{FLYX_PHASE_PREFILL, 0, 32, 5, pf_nodes, 0, nullptr, 0};
  const flyx_node rd_nodes[7] = {{FLYX_NODE_RUN, 0, 0, 0},    {FLYX_NODE_RUN, 1, 0, 0},    {FLYX_NODE_RUN, 2, 0, 0},
                                 {FLYX_NODE_RUN, 3, 0, 0},    {FLYX_NODE_RUN, 4, 0, 0},    {FLYX_NODE_ACCEPT, -1, 0, 0},
                                 {FLYX_NODE_COMMIT, -1, 0, 0}};
  const flyx_program rd_prog{FLYX_PHASE_ROUND, 0, 1, 7, rd_nodes, 0, nullptr, 0};

  TinyDense() {
    auto view = [&](int dtype, int64_t rows, int64_t cols, const void* data, size_t bytes) {
      flyx_tensor_view v{};
      v.name = "w";
      v.dtype = dtype;
      v.ndim = cols ? 2 : 1;
      v.shape[0] = rows;
      v.shape[1] = cols;
      v.data = data;
      v.nbytes = bytes;
      views.push_back(v);
      return int32_t(views.size() - 1);
    };
    auto matrix = [&](std::vector<uint16_t>* w, int64_t rows, int64_t cols, uint32_t seed) {
      *w = random_bf16(size_t(rows * cols), seed);
      return view(FLYX_DT_BF16, rows, cols, w->data(), w->size() * 2);
    };
    const int32_t norm = view(FLYX_DT_F32, H, 0, ones.data(), ones.size() * 4);
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed = {H, V, matrix(&embed_w, V, H, 111u), 0, {-1, 0, 0.0, 1e-6}};
    blocks[1].kind = FLYX_BLOCK_ATTN;
    flyx_attn_block& a = blocks[1].attn;
    a.hidden = H;
    a.n_heads = kHeads;
    a.n_kv = kKv;
    a.head_dim = a.rot_dim = kHd;
    a.theta = 10000.0;
    a.norm = {norm, 0, 0.0, 1e-6};
    a.q_norm.w = a.k_norm.w = -1;
    a.q = matrix(&q_w, kHeads * kHd, H, 222u);
    a.k = matrix(&k_w, kKv * kHd, H, 333u);
    a.v = matrix(&v_w, kKv * kHd, H, 444u);
    a.o = matrix(&o_w, H, kHeads * kHd, 555u);
    a.kv = 0;
    for (flyx_lora& l : a.lora) l = {-1, -1, 0, 0.f};
    blocks[2].kind = FLYX_BLOCK_GDN;
    flyx_gdn_block& g = blocks[2].gdn;
    g.hidden = H;
    g.nk = g.nv = 1;
    g.dk = kDk;
    g.dv = kDv;
    g.conv = kConv;
    g.norm = {norm, 0, 0.0, 1e-6};
    g.out_norm = {view(FLYX_DT_F32, kDv, 0, ones.data(), size_t(kDv) * 4), 0, 0.0, 1e-6};
    g.qkv = matrix(&qkv_w, kMixed, H, 1212u);
    g.z = matrix(&z_w, kDv, H, 1313u);
    g.b = matrix(&b_w, 1, H, 1414u);
    g.a = matrix(&a_w, 1, H, 1515u);
    g.out = matrix(&out_w, H, kDv, 1616u);
    conv_w.resize(size_t(kMixed) * kConv);
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = 0.05f * float(int(i * 7 % 11) - 5) / 5.f;
    g.conv_w = view(FLYX_DT_F32, kMixed, kConv, conv_w.data(), conv_w.size() * 4);
    g.A_log = view(FLYX_DT_F32, 1, 0, a_log.data(), 4);
    g.dt_bias = view(FLYX_DT_F32, 1, 0, dt_bias.data(), 4);
    g.state = 1;
    g.head_order = FLYX_GDN_HEADS_GROUPED;
    g.decay = FLYX_GDN_DECAY_LOG;
    for (flyx_lora& l : g.lora) l = {-1, -1, 0, 0.f};
    blocks[3].kind = FLYX_BLOCK_MLP;
    flyx_mlp_block& f = blocks[3].mlp;
    f.hidden = H;
    f.inter = I;
    f.norm = {norm, 0, 0.0, 1e-6};
    f.gate = matrix(&gate_w, I, H, 666u);
    f.up = matrix(&up_w, I, H, 777u);
    f.down = matrix(&down_w, H, I, 888u);
    for (flyx_lora& l : f.lora) l = {-1, -1, 0, 0.f};
    blocks[4].kind = FLYX_BLOCK_HEAD;
    blocks[4].head = {H, V, {norm, 0, 0.0, 1e-6}, matrix(&head_w, V, H, 999u), V, 0.f, 0};
    weights.resize(views.size());
    for (size_t i = 0; i < views.size(); ++i) weights[i].t = &views[i];
    states[0].kind = FLYX_STATE_KV;
    states[0].layers = 1;
    states[0].n_kv = kKv;
    states[0].head_dim = kHd;
    states[1].kind = FLYX_STATE_GDN;
    states[1].nk = states[1].nv = 1;
    states[1].dk = kDk;
    states[1].dv = kDv;
    states[1].conv = kConv;
    states[1].head_order = FLYX_GDN_HEADS_GROUPED;
    d.hidden = H;
    d.vocab = V;
    d.weights = weights.data();
    d.n_weights = int32_t(weights.size());
    d.states = states;
    d.n_states = 2;
    d.blocks = blocks;
    d.n_blocks = 5;
  }
  TinyDense(const TinyDense&) = delete;
  TinyDense& operator=(const TinyDense&) = delete;
};

// The tiny MoE model's layers with a gated delta net (TinyDense's, at the MoE layer's width) before its MoE layer: its
// rounds of several sessions run one after the other (serial_batch_model: routed experts), and where the delta net's
// chunked prefill runs (gdn_chunk_takes) its passes keep the state at a multiple of prefill_align() (32) inside them
// for checkpoint().
struct TinyMoeGdn {
  static constexpr int H = TinyMoe::H, kDk = 128, kDv = 128, kConv = 4;
  static constexpr int kMixed = 2 * kDk + kDv;  // the delta net's q|k|v channels (nk = nv = 1)
  const TinyMoe moe;  // the embedding, MoE layer and head, their weights views 0..5
  std::vector<uint16_t> qkv_w, z_w, b_w, a_w, out_w;
  std::vector<float> ones = std::vector<float>(H, 1.f), conv_w, a_log = {-1.f}, dt_bias = {0.f};
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  flyx_state states[1]{};
  flyx_block blocks[4]{};
  flyx_model_desc d{};
  const flyx_node pf_nodes[4] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 2, 0, 0},
                                 {FLYX_NODE_RUN, 3, 1, 0}};
  const flyx_program pf_prog{FLYX_PHASE_PREFILL, 0, 32, 4, pf_nodes, 0, nullptr, 0};
  const flyx_node rd_nodes[6] = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0},    {FLYX_NODE_RUN, 2, 0, 0},
                                 {FLYX_NODE_RUN, 3, 0, 0}, {FLYX_NODE_ACCEPT, -1, 0, 0}, {FLYX_NODE_COMMIT, -1, 0, 0}};
  const flyx_program rd_prog{FLYX_PHASE_ROUND, 0, 1, 6, rd_nodes, 0, nullptr, 0};

  TinyMoeGdn() {
    views = moe.views;
    auto view = [&](int dtype, int64_t rows, int64_t cols, const void* data, size_t bytes) {
      flyx_tensor_view v{};
      v.name = "w";
      v.dtype = dtype;
      v.ndim = cols ? 2 : 1;
      v.shape[0] = rows;
      v.shape[1] = cols;
      v.data = data;
      v.nbytes = bytes;
      views.push_back(v);
      return int32_t(views.size() - 1);
    };
    auto matrix = [&](std::vector<uint16_t>* w, int64_t rows, int64_t cols, uint32_t seed) {
      *w = random_bf16(size_t(rows * cols), seed);
      return view(FLYX_DT_BF16, rows, cols, w->data(), w->size() * 2);
    };
    blocks[0] = moe.blocks[0];
    blocks[1].kind = FLYX_BLOCK_GDN;
    flyx_gdn_block& g = blocks[1].gdn;
    g.hidden = H;
    g.nk = g.nv = 1;
    g.dk = kDk;
    g.dv = kDv;
    g.conv = kConv;
    g.norm = {view(FLYX_DT_F32, H, 0, ones.data(), ones.size() * 4), 0, 0.0, 1e-6};
    g.out_norm = {view(FLYX_DT_F32, kDv, 0, ones.data(), size_t(kDv) * 4), 0, 0.0, 1e-6};
    g.qkv = matrix(&qkv_w, kMixed, H, 1717u);
    g.z = matrix(&z_w, kDv, H, 1818u);
    g.b = matrix(&b_w, 1, H, 1919u);
    g.a = matrix(&a_w, 1, H, 2020u);
    g.out = matrix(&out_w, H, kDv, 2121u);
    conv_w.resize(size_t(kMixed) * kConv);
    for (size_t i = 0; i < conv_w.size(); ++i) conv_w[i] = 0.05f * float(int(i * 7 % 11) - 5) / 5.f;
    g.conv_w = view(FLYX_DT_F32, kMixed, kConv, conv_w.data(), conv_w.size() * 4);
    g.A_log = view(FLYX_DT_F32, 1, 0, a_log.data(), 4);
    g.dt_bias = view(FLYX_DT_F32, 1, 0, dt_bias.data(), 4);
    g.state = 0;
    g.head_order = FLYX_GDN_HEADS_GROUPED;
    g.decay = FLYX_GDN_DECAY_LOG;
    for (flyx_lora& l : g.lora) l = {-1, -1, 0, 0.f};
    blocks[2] = moe.blocks[1];
    blocks[3] = moe.blocks[2];
    weights.resize(views.size());
    for (size_t i = 0; i < views.size(); ++i) {
      if (i < moe.weights.size()) weights[i] = moe.weights[i];
      weights[i].t = &views[i];
    }
    states[0].kind = FLYX_STATE_GDN;
    states[0].nk = states[0].nv = 1;
    states[0].dk = kDk;
    states[0].dv = kDv;
    states[0].conv = kConv;
    states[0].head_order = FLYX_GDN_HEADS_GROUPED;
    d = moe.d;
    d.weights = weights.data();
    d.n_weights = int32_t(weights.size());
    d.states = states;
    d.n_states = 1;
    d.blocks = blocks;
    d.n_blocks = 4;
  }
  TinyMoeGdn(const TinyMoeGdn&) = delete;
  TinyMoeGdn& operator=(const TinyMoeGdn&) = delete;
};

// A round that fails once its batch has passed launch_batch's checks: the error its launches left, asked once its work
// is queued (round_launch_error, here kLaunchError injected), or the event of a member's ring entry, the last step of
// queueing its round (ring_event_record, here kRingEventError injected, every member idle before it).  On the serial
// path (launch_serial_batch: a model with routed experts runs a batch's rounds one after the other) the submission of
// one of three sequences fails, the launch error the second's at two batches and the first's at two (its round gone
// out, so the batch goes on), the ring event the second's at four, and the failure is that sequence's; on the batched
// path (BatchRounds: a dense model) it is every member's, the launch error at an eager batch and at one its graph runs,
// the second member's ring event (by BatchKey's order: the one before it has its round pending, the one after it none)
// at four batches its graph runs.  The batch went out: launch_batch returns 0, so none of its rounds goes out again
// (the scheduler launches the rounds of a batch refused one at a time: Scheduler::launch_rounds).  A failed sequence's
// next ready(), read() and launch(), and its prefill(), checkpoint() and logits(), report the failure until a recovery,
// and a batch with it is refused and runs nothing; the others' rounds are read, once, and every later pass of theirs is
// the one each gets alone.  The failed sequences recover by a restore of the checkpoint at the prompt's end (its
// position), a rewind to the position they read (0: the state past it unknown, the sequence reset and its prompt run
// again), a load of the whole snapshot of that checkpoint (its position) and a rewind to the start (1): in turn over
// the launch errors' failed sequences, and each way at one of the ring events' batches (every failed sequence of it).
// Each recovery leaves read_no at seq_no with no round pending (what a batch graph's drop reads, drop_batch_graph), the
// first read() after it gives the pass launched after it (not the ring entry a failed round wrote), and every pass of a
// failed sequence after it is the one it gets alone.  On the batched path a batch whose graph's launch fails
// (batch_graph_launch, kGraphLaunchError injected) is refused before any of its work is queued: launch_batch returns
// the error, no member fails (each read() finds no round in flight) and its rounds go out one at a time; it leaves
// every member as it was: the first sequence, its state just before it from a pass past a multiple of prefill_align(),
// checkpoints after it the state checkpoint() kept before it (that multiple where the alignment is more than 1, not the
// pass's end), a restore of that checkpoint before its rounds go out alone gives the round a restore of the one before
// the refused batch gives, and the batch totals (the verbose report's) and each batch graph's launch records
// (CachedGraph::used and ran) are what they were.  The contract's checks are made, every one that fails named, before
// the test fails; the calls that run and read the test's own rounds (a batch that does not fail, a round alone, a
// read), a recovery and the comparison of a failed sequence's passes with those it gets alone stop it at once.
void failure_past_checks(const char* path, const flyx_model_desc& d, const flyx_program& pf_prog,
                         const flyx_program& rd_prog, const char* options, bool serial) {
  constexpr int kSeqs = 3, kRounds = 20, kPrompt = 32, kCtx = 128;
  // The batches whose launch fails once queued: on the serial path a sequence's submission (round_launch_error's ask
  // of the batch's three that is that sequence's: the second sequence's at batches 2 and 8, the first's at 5 and 11),
  // on the batched path the batch's one ask, at an eager batch and at one from its graph (the eighth batch of a key
  // onto an idle stream is captured: BatchRounds::kGraphWarmHits); and on the batched path, between those two, the
  // batch whose graph's launch fails.  Past them, the batches whose second ring event fails (ring_event_record's second
  // record of the batch's three: on the serial path the second sequence's).
  const std::vector<int> failing = serial ? std::vector<int>{2, 5, 8, 11} : std::vector<int>{1, 10};
  const int refused = serial ? -1 : 8;
  const std::vector<int> event_failing = {12, 14, 16, 18};
  // A failing batch's failed sequences, and the others: on the serial path the first sequence at an odd batch, the
  // second at an even one (every ring event's among them).
  auto lost_at = [&](int round) { return serial ? std::vector<int>{round % 2 ? 0 : 1} : std::vector<int>{0, 1, 2}; };
  auto kept_at = [&](int round) {
    std::vector<int> others;
    const std::vector<int> lost = lost_at(round);
    for (int k = 0; k < kSeqs; ++k)
      if (std::find(lost.begin(), lost.end(), k) == lost.end()) others.push_back(k);
    return others;
  };
  bool was_lost[kSeqs] = {};  // the sequences a batch failed
  // How a failed sequence recovers.
  enum Recovery { kRestore, kRewindHere, kSnapshotLoad, kRewindStart };
  const char* const recovery_name[] = {"a restore", "a rewind to its read position", "a whole snapshot load",
                                       "a rewind to the start"};
  const flyx_backend_api* api = flyx_backend_get_api();
  const std::string why_launch = cudaGetErrorString(kLaunchError), why_graph = cudaGetErrorString(kGraphLaunchError);
  const std::string why_event = cudaGetErrorString(kRingEventError);
  std::string failed;  // the contract's checks that do not hold
  auto check = [&](bool ok, const std::string& what) {
    if (ok) return;
    std::printf("  FAIL %s path, %s\n", path, what.c_str());
    failed += "\n  " + what;
  };
  flyx_open_options opts{};
  opts.options = options;
  flyx_bmodel* m = nullptr;
  require(api->open(&d, &opts, &m) == 0 && m != nullptr, (std::string("open the ") + path + " path's model").c_str());
  flyx_plan *pf = nullptr, *rd = nullptr;
  flyx_seq* seqs[kSeqs] = {};
  auto cleanup = [&]() {
    for (flyx_seq* s : seqs)
      if (s) api->seq_free(s);
    if (rd) api->plan_free(rd);
    if (pf) api->plan_free(pf);
    api->close(m);
  };
  try {
    require(serial == (!m->batch || serial_batch_model(m)), "the model's batches take the path of the test");
    require(api->lower(m, &pf_prog, &pf) == 0 && api->lower(m, &rd_prog, &rd) == 0, "lower prefill and round plans");
    for (flyx_seq*& s : seqs) require(api->seq_new(m, kCtx, &s) == 0 && s != nullptr, "allocate a sequence");
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = kCtx;
    flyx_plan* const plans[kSeqs] = {rd, rd, rd};
    const flyx_gen_params* const gens[kSeqs] = {&gen, &gen, &gen};
    flyx_round_result r{};
    std::vector<float> logits(size_t(d.vocab));
    using Emitted = std::pair<int32_t, int32_t>;  // a pass's token and the position after it
    auto read_pass = [&](int k, std::vector<Emitted>* got, const char* what) {
      require(api->read(seqs[k], &r) == 0 && r.n_tokens == 1, what);
      got->push_back({r.tokens[0], r.position});
    };
    auto prompt_of = [&](int k) {
      std::vector<int32_t> prompt(kPrompt);
      for (int i = 0; i < kPrompt; ++i) prompt[size_t(i)] = (i * (5 + 6 * k) + 3 + 4 * k) % d.vocab;
      return prompt;
    };
    auto start = [&](int k, std::vector<Emitted>* got) {
      const std::vector<int32_t> prompt = prompt_of(k);
      require(api->prefill(pf, seqs[k], prompt.data(), kPrompt, &gen) == 0, "prefill");
      read_pass(k, got, "read the prefill's token");
    };
    auto alone = [&](int k, std::vector<Emitted>* got) {
      require(api->launch(rd, seqs[k], &gen) == 0, "launch a round");
      read_pass(k, got, "read a round's token");
    };
    std::string why = why_launch;  // the failure the batch at hand injects
    auto reports = [&](int rc) { return rc < 0 && std::strstr(api->last_error(), why.c_str()) != nullptr; };
    // The rounds a sequence has in flight, read until a read fails (none, where the contract holds).
    auto in_flight = [&](int k) {
      int n = 0;
      while (n < 16 && api->read(seqs[k], &r) == 0) ++n;
      return n;
    };
    std::vector<Emitted> want[kSeqs], got[kSeqs];
    for (int k = 0; k < kSeqs; ++k) {
      start(k, &want[k]);
      for (int round = 0; round < kRounds; ++round) alone(k, &want[k]);
      require(api->rewind(seqs[k], 0, 0) == 1, "rewind to the start");
    }
    // Each sequence's state at the prompt's end: checkpoint 0 and, in host memory, the whole snapshot of it.
    std::vector<uint8_t> snap[kSeqs];
    uint64_t snap_bytes[kSeqs] = {};
    auto snap_pieces = [&](int k, void** piece) {
      *piece = snap[k].data();
      return flyx_host_pieces{piece, 1, 0, uint64_t(snap[k].size())};
    };
    auto keep_prompt = [&](int k) { require(api->checkpoint(seqs[k], 0) == kPrompt, "checkpoint the prompt's end"); };
    for (int k = 0; k < kSeqs; ++k) {
      start(k, &got[k]);
      keep_prompt(k);
      require(api->snapshot_bytes(seqs[k], 0, 0, &snap_bytes[k]) == 0, "a snapshot's size");
      snap[k].resize(size_t(std::max<uint64_t>(snap_bytes[k], 4096)));
      void* piece = nullptr;
      const flyx_host_pieces pieces = snap_pieces(k, &piece);
      require(api->snapshot_save(seqs[k], 0, 0, &pieces, snap_bytes[k]) == kPrompt, "save the prompt end's snapshot");
    }
    // Checkpoint `slot`'s whole snapshot (its bytes).
    auto snapshot_of = [&](int k, int slot) {
      uint64_t bytes = 0;
      require(api->snapshot_bytes(seqs[k], slot, 0, &bytes) == 0, "a checkpoint's snapshot size");
      std::vector<uint8_t> out(static_cast<size_t>(bytes));
      void* piece = out.data();
      const flyx_host_pieces pieces{&piece, 1, 0, bytes};
      require(api->snapshot_save(seqs[k], slot, 0, &pieces, bytes) >= 0, "save a checkpoint's snapshot");
      return out;
    };
    int recoveries = 0;
    for (int round = 0; round < kRounds; ++round) {
      const std::string at = "batch " + std::to_string(round) + ": ";
      if (round == refused) {  // its graph's launch fails: refused before any of its work is queued
        // The first sequence's state from a pass of its own just before it, past a multiple of the alignment (the
        // state at its position kept in checkpoint 1, to go back to after).
        const int pos = got[0].back().second, align = int(api->prefill_align(m));
        const int next = (pos / align + 1) * align, n = std::min(pf_prog.max_rows, next - pos + 8);
        std::vector<int32_t> pass(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) pass[size_t(i)] = (7 * i + 5) % d.vocab;
        require(api->checkpoint(seqs[0], 1) == pos, "checkpoint the first sequence's position");
        require(api->prefill(pf, seqs[0], pass.data(), n, nullptr) == 0, "a pass past a multiple of the alignment");
        const int kept_at = api->checkpoint(seqs[0], 2);
        require(kept_at == (align > 1 ? next : pos + n), "checkpoint() keeps the multiple the pass crossed");
        const std::vector<uint8_t> kept_state = snapshot_of(0, 2);
        const BatchRounds& B = *m->batch;
        auto records = [&] {  // the batch totals, then each batch graph's last launch and its sequences' seq_no there
          std::vector<unsigned long long> v = {(unsigned long long)B.launched, (unsigned long long)B.rows,
                                               (unsigned long long)B.sequences};
          for (const auto& [key, g] : B.graphs) {
            v.push_back(g.used);
            v.insert(v.end(), g.ran, g.ran + key.n);
          }
          return v;
        };
        const std::vector<unsigned long long> before = records();
        const uint64_t from_graph = seqs[0]->graph_stats.from_graph;
        const int launches = graph_launch_calls;
        graph_launch_fail_at = graph_launch_calls + 1;
        const int rc = api->launch_batch(plans, seqs, gens, kSeqs);
        graph_launch_fail_at = 0;
        require(graph_launch_calls == launches + 1 && seqs[0]->graph_stats.from_graph == from_graph,
                "the refused batch's graph launched once, and not counted as run");
        check(rc < 0 && std::strstr(api->last_error(), why_graph.c_str()) != nullptr,
              at + "a batch whose graph's launch fails is refused, naming the failure");
        for (int k = 0; k < kSeqs; ++k) {
          const bool none = api->read(seqs[k], &r) < 0 && std::strstr(api->last_error(), "no round in flight");
          check(none, at + "sequence " + std::to_string(k) + "'s read() finds no round in flight: the refused batch "
                           "ran nothing and failed no member");
        }
        const int after_at = api->checkpoint(seqs[0], 3);
        check(after_at == kept_at && snapshot_of(0, 3) == kept_state,
              at + "a checkpoint after the refused batch is the one before it, at " + std::to_string(kept_at) +
                  " (at " + std::to_string(after_at) + "; the pass ended at " + std::to_string(pos + n) + ")");
        check(records() == before,
              at + "the batch totals and each batch graph's launch records do not count the refused batch");
        // Before its rounds go out alone: a restore of that checkpoint, then a round, as a restore of the one before
        // the refused batch, then the round (the next input there the pass's).
        const int32_t anchor = pass[size_t(std::min(kept_at - pos, n - 1))];
        const int restored = api->restore(seqs[0], 3, anchor);
        check(restored == kept_at, at + "a restore of it puts the first sequence at " + std::to_string(kept_at) +
                                       " (at " + std::to_string(restored) + ")");
        if (restored == kept_at) {
          flyx_round_result after{}, kept{};
          require(api->launch(rd, seqs[0], &gen) == 0 && api->read(seqs[0], &after) == 0 &&
                      api->restore(seqs[0], 2, anchor) == kept_at && api->launch(rd, seqs[0], &gen) == 0 &&
                      api->read(seqs[0], &kept) == 0,
                  "a round after each restore");
          check(after.position == kept.position && after.n_tokens == kept.n_tokens && after.n_tokens > 0 &&
                    after.tokens[0] == kept.tokens[0],
                at + "the round after a restore of the checkpoint after the refused batch is the one after a restore "
                     "of the checkpoint before it");
        }
        require(api->restore(seqs[0], 1, got[0].back().first) == pos, "the first sequence back at its position");
        for (int k = 0; k < kSeqs; ++k) alone(k, &got[k]);  // its rounds one at a time, as the scheduler runs them
        continue;
      }
      const bool fails = std::find(failing.begin(), failing.end(), round) != failing.end();
      const auto event_at = std::find(event_failing.begin(), event_failing.end(), round);
      const bool event = event_at != event_failing.end();
      const uint64_t from_graph = seqs[0]->graph_stats.from_graph;
      // On the serial path the failing sequence's ask (its submission's, after those of the sequences before it).
      const int ask = serial ? lost_at(round)[0] + 1 : 1;
      launch_error_at = fails ? launch_error_calls + ask : 0;
      ring_event_fail_at = event ? ring_event_calls + 2 : 0;
      const int rc = api->launch_batch(plans, seqs, gens, kSeqs);
      launch_error_at = ring_event_fail_at = 0;
      if (!fails && !event) {
        require(rc == 0, "launch a batch of three rounds");
        for (int k = 0; k < kSeqs; ++k) read_pass(k, &got[k], "read a batch's round");
        continue;
      }
      const std::vector<int> lost = lost_at(round), kept = kept_at(round);
      for (int k : lost) was_lost[k] = true;
      why = event ? why_event : why_launch;
      require(serial || (seqs[0]->graph_stats.from_graph > from_graph) == (event || round == failing.back()),
              "the batched path's first failing batch eager, the later ones from its graph");
      if (rc != 0)  // refused: each round alone, as the scheduler launches them
        for (int k = 0; k < kSeqs; ++k) api->launch(rd, seqs[k], &gen);
      check(rc == 0, at + (event ? "a ring event's failure" : "a launch error") +
                         " past its checks, the batch went out: launch_batch returns 0");
      bool once = true;
      for (int k : kept) {
        read_pass(k, &got[k], "read another sequence's round");
        once = in_flight(k) == 0 && once;
      }
      if (!kept.empty()) check(once, at + "the others' rounds went out once, each read");
      // A failed sequence's next calls report the failure: on the batched path the first one a read(), a ready() or
      // a launch(), one sequence each; on the serial path ready() first.  Then its prefill(), checkpoint() (each
      // check_idle's) and logits().
      for (size_t j = 0; j < lost.size(); ++j) {
        const int k = lost[j], first = serial ? 1 : int(j);  // 0: read() first, 1: ready(), 2: launch()
        const std::string of = at + "sequence " + std::to_string(k) + "'s ";
        if (first == 1) {
          CK(cudaStreamSynchronize(seqs[k]->st));  // its round's work done: ready() answers
          check(reports(api->ready(seqs[k])), of + "ready() reports the failure");
        }
        if (first == 2) check(reports(api->launch(rd, seqs[k], &gen)), of + "launch() is refused, naming the failure");
        check(reports(api->read(seqs[k], &r)), of + "read() reports the failure");
        if (first != 2) check(reports(api->launch(rd, seqs[k], &gen)), of + "launch() is refused, naming the failure");
        const std::vector<int32_t> prompt = prompt_of(k);
        check(reports(api->prefill(pf, seqs[k], prompt.data(), kPrompt, &gen)), of + "prefill() reports the failure");
        check(reports(api->checkpoint(seqs[k], 1)), of + "checkpoint() reports the failure");
        check(reports(api->logits(seqs[k], 0, logits.data())), of + "logits() reports the failure");
      }
      const bool refused_batch = reports(api->launch_batch(plans, seqs, gens, kSeqs));
      bool ran = false;
      for (int k : kept) ran = in_flight(k) > 0 || ran;
      check(refused_batch && !ran, at + "a batch with a failed sequence is refused, naming the failure" +
                                       (kept.empty() ? "" : ", and runs nothing"));
      for (int k : lost) {
        const Recovery how = event ? Recovery((event_at - event_failing.begin()) % 4) : Recovery(recoveries++ % 4);
        const std::string of = at + "sequence " + std::to_string(k) + " after " + recovery_name[how] + ": ";
        if (how == kRestore || how == kSnapshotLoad) {  // its state at the prompt's end, its prefill's token next
          void* piece = nullptr;
          const flyx_host_pieces pieces = snap_pieces(k, &piece);
          const int pos = how == kRestore ? api->restore(seqs[k], 0, got[k][0].first)
                                          : api->snapshot_load(seqs[k], &pieces, snap_bytes[k], got[k][0].first);
          require(pos == kPrompt, (of + "it recovers the failed sequence at the prompt's end").c_str());
          got[k].resize(1);  // its prefill's pass, then its rounds again
          if (how == kSnapshotLoad) keep_prompt(k);  // a load after a failure leaves no checkpoint
        } else {
          // A rewind to the position it read finds the state past it unknown: the sequence reset (0), as by a rewind
          // to the start (1).
          const int32_t pos = how == kRewindHere ? got[k].back().second : 0;
          require(api->rewind(seqs[k], pos, 0) == int(pos == 0),
                  (of + (how == kRewindHere ? "the failed sequence reset (0)" : "the failed sequence recovered (1)"))
                      .c_str());
          got[k].clear();  // its passes from the prompt on, as want[k]
        }
        check(seqs[k]->read_no.load() == seqs[k]->seq_no && seqs[k]->pending.empty(),
              of + "its read_no is its seq_no (" + std::to_string(seqs[k]->read_no.load()) + " and " +
                  std::to_string(seqs[k]->seq_no) + "), no round pending");
        const bool reset = got[k].empty();
        if (reset) start(k, &got[k]);
        else alone(k, &got[k]);
        const size_t pass = got[k].size() - 1;
        check(got[k][pass] == want[k][pass], of + "its first read() gives the pass launched after it (position " +
                                                 std::to_string(want[k][pass].second) + ", read " +
                                                 std::to_string(got[k][pass].second) + ")");
        if (reset) keep_prompt(k);  // a reset after a failure leaves no checkpoint
        while (int(got[k].size()) < round + 2) alone(k, &got[k]);  // the rounds the others have read
      }
    }
    bool same = true, others = false;  // the sequences no batch failed
    for (int k = 0; k < kSeqs; ++k)
      if (!was_lost[k]) {
        same = got[k] == want[k] && same;
        others = true;
      }
    if (others) check(same, "every pass of the others the one each gets alone");
    require(failed.empty(), (std::string(path) + " path: the contract's checks that fail:" + failed).c_str());
    for (int k = 0; k < kSeqs; ++k)
      if (was_lost[k])
        require(got[k] == want[k], "every pass of a failed sequence after its recovery the one it gets alone");
    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
}

// failure_past_checks on both of launch_batch's paths: the tiny MoE model's experts on the device, rounds one after
// the other; the tiny dense model's (its attention, gated delta net and MLP layers), together.
void batch_failure_past_checks() {
  const TinyMoe moe;
  failure_past_checks("serial", moe.d, moe.pf_prog, moe.rd_prog, "head_cert=0,blocks=packed,expert_profile=0", true);
  const TinyDense dense;
  failure_past_checks("batched", dense.d, dense.pf_prog, dense.rd_prog, "head_cert=0", false);
}

// A serial batch whose first member's submission fails before its round went out (its round's graph launch refused:
// round_graph_launch, injected, nothing of the round queued) is refused (launch_serial_batch): launch_batch returns the
// error and no round goes out (each member's read() finds none in flight).  The first member is as it was (submit_round
// sets what checkpoint() keeps only once a round went out): its state just before the batch from a pass past a
// multiple of prefill_align() (the tiny MoE model with a gated delta net, whose chunked prefill keeps the state there),
// a checkpoint right after the refusal is the one checkpoint() kept before it (that multiple where the alignment is
// more than 1, not the pass's end; the same bytes), and a restore of it gives the round a restore of the checkpoint
// before the refusal gives.  Each member's round then goes out alone (the scheduler's way with a refused batch), the
// one it gets without the refused batch.  The checks are made, every one that fails named, before the test fails.
void serial_refused_checkpoint() {
  constexpr int kPrompt = 32, kCtx = 128, kRounds = 8;
  const TinyMoeGdn t;
  const flyx_backend_api* api = flyx_backend_get_api();
  std::string failed;  // the checks that do not hold
  auto check = [&](bool ok, const std::string& what) {
    if (ok) return;
    std::printf("  FAIL serial_refused_checkpoint: %s\n", what.c_str());
    failed += "\n  " + what;
  };
  flyx_open_options opts{};
  opts.options = "head_cert=0,blocks=packed,expert_profile=0";
  flyx_bmodel* m = nullptr;
  require(api->open(&t.d, &opts, &m) == 0 && m != nullptr, "open the tiny MoE model with a gated delta net");
  flyx_plan *pf = nullptr, *rd = nullptr;
  flyx_seq* seqs[2] = {};
  auto cleanup = [&]() {
    for (flyx_seq* s : seqs)
      if (s) api->seq_free(s);
    if (rd) api->plan_free(rd);
    if (pf) api->plan_free(pf);
    api->close(m);
  };
  try {
    require(!m->batch || serial_batch_model(m), "the model's batches take the serial path");
    require(api->lower(m, &t.pf_prog, &pf) == 0 && api->lower(m, &t.rd_prog, &rd) == 0,
            "lower prefill and round plans");
    for (flyx_seq*& s : seqs) require(api->seq_new(m, kCtx, &s) == 0 && s != nullptr, "allocate a sequence");
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = kCtx;
    flyx_round_result r{};
    auto same = [](const flyx_round_result& a, const flyx_round_result& b) {
      return a.position == b.position && a.n_tokens == b.n_tokens && a.n_tokens > 0 && a.tokens[0] == b.tokens[0];
    };
    auto alone = [&](int k, flyx_round_result* out, const char* what) {
      require(api->launch(rd, seqs[k], &gen) == 0 && api->read(seqs[k], out) == 0 && out->n_tokens > 0, what);
    };
    // A checkpoint's whole snapshot (its bytes).
    auto snapshot_of = [&](int k, int slot) {
      uint64_t bytes = 0;
      require(api->snapshot_bytes(seqs[k], slot, 0, &bytes) == 0, "a checkpoint's snapshot size");
      std::vector<uint8_t> out(static_cast<size_t>(bytes));
      void* piece = out.data();
      const flyx_host_pieces pieces{&piece, 1, 0, bytes};
      require(api->snapshot_save(seqs[k], slot, 0, &pieces, bytes) >= 0, "save a checkpoint's snapshot");
      return out;
    };
    // Each sequence's prompt and its rounds alone (graphs captured): the first's position past a multiple of 32.
    flyx_round_result last[2]{};  // each sequence's last round
    for (int k = 0; k < 2; ++k) {
      std::vector<int32_t> prompt(kPrompt);
      for (int i = 0; i < kPrompt; ++i) prompt[size_t(i)] = (i * (5 + 6 * k) + 3 + 4 * k) % t.d.vocab;
      require(api->prefill(pf, seqs[k], prompt.data(), kPrompt, &gen) == 0 && api->read(seqs[k], &r) == 0,
              "prefill a prompt and read its token");
      for (int round = 0; round < kRounds; ++round) alone(k, &last[k], "a round alone");
    }
    auto next_input = [](const flyx_round_result& x) { return x.tokens[x.n_tokens - 1]; };
    // The first sequence's position in checkpoint 1, then a pass past a multiple of the alignment, whose state there
    // checkpoint() keeps (checkpoint 2); each sequence's next round, the ones the refused batch's are held to: the
    // first's from that state, the second's from its position (checkpoint 1), each restored after.
    const int at = api->checkpoint(seqs[0], 1), align = int(api->prefill_align(m));
    require(at == last[0].position && (align == 1 || at % align != 0),
            "checkpoint the first sequence's position, past a multiple of the alignment");
    const int next = (at / align + 1) * align, n = std::min(t.pf_prog.max_rows, next - at + 8);
    std::vector<int32_t> pass(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) pass[size_t(i)] = (7 * i + 5) % t.d.vocab;
    require(api->prefill(pf, seqs[0], pass.data(), n, nullptr) == 0, "a pass past a multiple of the alignment");
    const int kept_at = api->checkpoint(seqs[0], 2);
    require(kept_at == (align > 1 ? next : at + n), "checkpoint() keeps the multiple the pass crossed");
    const std::vector<uint8_t> kept_state = snapshot_of(0, 2);
    const int32_t anchor = pass[size_t(std::min(kept_at - at, n - 1))];  // the next input there: the pass's
    flyx_round_result want_kept{}, want_second{};
    require(api->restore(seqs[0], 2, anchor) == kept_at, "restore the state the pass kept");
    alone(0, &want_kept, "the first sequence's round from the state the pass kept");
    require(api->checkpoint(seqs[1], 1) == last[1].position, "checkpoint the second sequence's position");
    alone(1, &want_second, "the second sequence's next round");
    require(api->restore(seqs[1], 1, next_input(last[1])) == last[1].position, "the second sequence back where it was");
    // The pass again from the first sequence's position: its state just before the batch a pass's past the multiple.
    require(api->restore(seqs[0], 1, next_input(last[0])) == at &&
                api->prefill(pf, seqs[0], pass.data(), n, nullptr) == 0,
            "the first sequence's pass again from its position");
    flyx_plan* const plans[] = {rd, rd};
    const flyx_gen_params* const gens[] = {&gen, &gen};
    const std::string why = cudaGetErrorString(kRoundGraphError);
    round_graph_fail_on = seqs[0]->st;
    const int rc = api->launch_batch(plans, seqs, gens, 2);
    const bool refused = round_graph_fail_on == nullptr;
    round_graph_fail_on = nullptr;
    require(refused, "the first member's round graph launch is refused");
    check(rc < 0 && std::strstr(api->last_error(), why.c_str()) != nullptr,
          "the batch is refused, naming the failure (" + std::to_string(rc) + ")");
    for (int k = 0; k < 2; ++k)
      check(api->read(seqs[k], &r) < 0 && std::strstr(api->last_error(), "no round in flight") != nullptr,
            "sequence " + std::to_string(k) + "'s read() finds no round in flight: no round of the batch went out");
    const int after_at = api->checkpoint(seqs[0], 3);
    check(after_at == kept_at && snapshot_of(0, 3) == kept_state,
          "a checkpoint right after the refused batch is the one before it, at " + std::to_string(kept_at) + " (at " +
              std::to_string(after_at) + "; the pass ended at " + std::to_string(at + n) + ")");
    const int restored = api->restore(seqs[0], 3, anchor);
    check(restored == kept_at, "a restore of it puts the first sequence at " + std::to_string(kept_at) + " (at " +
                                   std::to_string(restored) + ")");
    if (restored == kept_at) {
      flyx_round_result got{};
      alone(0, &got, "the first sequence's round after the restore");
      check(same(got, want_kept), "the round after a restore of the checkpoint after the refusal is the one after a "
                                  "restore of the checkpoint before it (position " + std::to_string(got.position) +
                                      ", " + std::to_string(want_kept.position) + " without the refusal)");
    }
    flyx_round_result second{};
    alone(1, &second, "the second sequence's round alone after the refused batch");
    check(same(second, want_second), "the second member's round alone after the refused batch is the one it gets "
                                     "without it");
    require(failed.empty(), ("serial_refused_checkpoint: the checks that fail:" + failed).c_str());
    cleanup();
  } catch (...) {
    cleanup();
    throw;
  }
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
// another slab's memory.  Measured by the device's free memory, the whole GPU's, which the other GPU tests' allocations
// move: a process of its own that runs alone (cuda_loader_device_memory, RUN_SERIAL).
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

// estimate_load() wide_rows sizing (settle_rows on its shape model, each stack held as lin_stack holds it, in the form
// of most of its weights): explicit free_vram honors the 24 GB post-weight threshold across 16/24/32/80 GB budgets
// where every projection is NVFP4 (an NVFP4 MLP, NVFP4 q beside Q8_0 k and v held as NVFP4, an NVFP4 MLP beside
// hyper-connections) under any table, and where every projection is NVFP4 or bf16 (a bf16 MLP, bf16 q beside Q8_0 k
// and v held as bf16) only under a table that says wide_bf16 (the RTX PRO 6000 Server Edition's alone): the device's
// own, and none (tuning=defaults); 16 rows at every budget where a stack is held as packed blocks (Q8_0 q beside bf16
// k and v) and where bf16 GEMMs run beside hyper-connections (parts3_model); free_vram == 0 (unknown) mirrors
// open_model()'s live GPU memory minus weights.
void estimate_load_wide_rows() {
  require(gemm_tuning_wide_bf16(gemm_tuning_named("rtxpro6000")) &&
              !gemm_tuning_wide_bf16(gemm_tuning_named("rtxpro6000ws")) &&
              !gemm_tuning_wide_bf16(gemm_tuning_named("h100sxm")) && !gemm_tuning_wide_bf16(-1),
          "wide_bf16: the RTX PRO 6000 Server Edition's table alone (not the Workstation Edition's, which inherits "
          "it)");
  BackendOptions own;
  std::string own_why;
  require(resolve_tuning(&own, &own_why), ("the device's own table: " + own_why).c_str());
  const bool own_wide = gemm_tuning_wide_bf16(own.kernels.tuning);
  constexpr int H = 2048, I = 8192, V = 1024, kKv = 2, kHd = 128;  // attention: 16 heads of 128 over 2 KV heads
  // Weights 0..5: an NVFP4, a bf16 and a Q8_0 [H, H] (q, o and the MLPs'), then the same three of k and v's [256, H];
  // the NVFP4 ones with their scales.
  const int64_t rows[] = {H, H, H, kKv * kHd, kKv * kHd, kKv * kHd};
  const int dtypes[] = {FLYX_DT_NVFP4, FLYX_DT_BF16, FLYX_DT_GGML_Q8_0};
  std::vector<flyx_tensor_view> views;
  for (int i = 0; i < 6; ++i) {
    const int dtype = dtypes[i % 3];
    const uint64_t n = uint64_t(rows[i]) * H;
    views.push_back({"matrix", dtype, 2, {rows[i], H}, nullptr,
                     size_t(dtype == FLYX_DT_NVFP4 ? n / 2 : dtype == FLYX_DT_BF16 ? 2 * n : n / 32 * 34), nullptr, 0,
                     nullptr});
  }
  for (const int64_t r : {int64_t(H), int64_t(kKv * kHd)})
    views.push_back({"scale", FLYX_DT_U8, 2, {r, H / 16}, nullptr, size_t(r) * (H / 16), nullptr, 0, nullptr});
  std::vector<flyx_weight> weights(6);
  for (size_t i = 0; i < weights.size(); ++i) weights[i].t = &views[i];
  weights[0].scale = &views[6];
  weights[3].scale = &views[7];
  constexpr int kFp4 = 0, kBf16 = 1, kQ8 = 2, kKvOf = 3;  // kKvOf + one of them: k and v's
  auto mlp = [&](int w) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_MLP;
    b.mlp.hidden = H;
    b.mlp.inter = I;
    b.mlp.norm.w = -1;
    b.mlp.gate = b.mlp.up = b.mlp.down = w;
    return b;
  };
  auto attn = [&](int q, int kv, int o) {
    flyx_block b{};
    b.kind = FLYX_BLOCK_ATTN;
    b.attn.hidden = H;
    b.attn.n_heads = H / kHd;
    b.attn.n_kv = kKv;
    b.attn.head_dim = b.attn.rot_dim = kHd;
    b.attn.norm.w = b.attn.q_norm.w = b.attn.k_norm.w = -1;
    b.attn.q = q;
    b.attn.k = b.attn.v = kKvOf + kv;
    b.attn.o = o;
    b.attn.kv = 0;
    return b;
  };
  flyx_state kv{};
  kv.kind = FLYX_STATE_KV;
  kv.layers = 1;
  kv.n_kv = kKv;
  kv.head_dim = kHd;
  auto desc_of = [&](const std::vector<flyx_block>& blocks) {
    flyx_model_desc d{};
    d.hidden = H;
    d.vocab = V;
    d.weights = weights.data();
    d.n_weights = int32_t(weights.size());
    d.states = &kv;
    d.n_states = 1;
    d.blocks = blocks.data();
    d.n_blocks = int32_t(blocks.size());
    return d;
  };
  constexpr uint64_t k24GB = uint64_t(24) * 1000000000;
  // What a stack reads once at 17..64 rows: every projection NVFP4, NVFP4 or bf16, or neither.
  enum class Once { kFp4, kBf16, kNone };
  // The estimate's rows under wide=auto at every budget, with the device's own table and with none: the wide=1
  // estimate's session where 24 GB stay free past the weights and the stack reads every projection once as NVFP4, or
  // as NVFP4 or bf16 under a table that says wide_bf16; else wide=0's (each under the same table).  Returns the
  // device's own table's wide=0 and wide=1 estimates.
  auto check_rows = [&](const flyx_model_desc& desc, Once once, const std::string& what) {
    std::pair<flyx_load_estimate, flyx_load_estimate> own_rows{};
    for (const bool table : {true, false}) {
      const std::string tuning = table ? "" : "tuning=defaults";
      const std::string under = what + (table ? " (the device's own table)" : " (no table)");
      const std::string narrow_opts = "wide=0" + (table ? "" : "," + tuning);
      const std::string wide_opts = "wide=1" + (table ? "" : "," + tuning);
      flyx_open_options opts{};
      opts.max_ctx = 4096;
      opts.options = narrow_opts.c_str();
      flyx_load_estimate narrow{};
      require(estimate_load(&desc, &opts, 0, 0, &narrow) == 0 && narrow.session_bytes > 0,
              (under + ": wide=0 estimate sizes narrow session").c_str());
      opts.options = wide_opts.c_str();
      flyx_load_estimate wide{};
      require(estimate_load(&desc, &opts, 0, 0, &wide) == 0 && wide.session_bytes > narrow.session_bytes,
              (under + ": wide=1 estimate sizes wider session than wide=0").c_str());
      if (table) own_rows = {narrow, wide};
      opts.options = tuning.c_str();
      for (uint64_t tight : {uint64_t(1), uint64_t(16) * 1000000000, k24GB}) {
        flyx_load_estimate est{};
        require(estimate_load(&desc, &opts, tight, tight, &est) == 0 && est.session_bytes == narrow.session_bytes,
                (under + ": explicit free_vram leaving < 24 GB after weights picks narrow wide_rows").c_str());
      }
      const bool takes = once == Once::kFp4 || (once == Once::kBf16 && table && own_wide);
      for (uint64_t roomy : {k24GB + narrow.weights_bytes, uint64_t(32) * 1000000000, uint64_t(80) * 1000000000}) {
        flyx_load_estimate est{};
        require(estimate_load(&desc, &opts, roomy, roomy, &est) == 0 &&
                    est.session_bytes == (takes ? wide : narrow).session_bytes,
                (under + (takes ? ": explicit free_vram leaving >= 24 GB after weights picks wide wide_rows"
                                : ": explicit free_vram leaving >= 24 GB after weights keeps narrow wide_rows"))
                    .c_str());
      }
    }
    return own_rows;
  };
  const std::vector<flyx_block> nvfp4_mlp = {mlp(kFp4)};
  const flyx_model_desc desc = desc_of(nvfp4_mlp);
  const auto [narrow, wide] = check_rows(desc, Once::kFp4, "NVFP4 MLP");
  check_rows(desc_of({mlp(kBf16)}), Once::kBf16, "bf16 MLP");
  check_rows(desc_of({attn(kFp4, kQ8, kFp4)}), Once::kFp4, "NVFP4 q beside Q8_0 k and v (held as NVFP4)");
  check_rows(desc_of({attn(kBf16, kQ8, kBf16)}), Once::kBf16, "bf16 q beside Q8_0 k and v (held as bf16)");
  check_rows(desc_of({attn(kQ8, kBf16, kBf16)}), Once::kNone, "Q8_0 q beside bf16 k and v (held as packed blocks)");
  // A model with hyper-connections runs its bf16 GEMMs of 1..16 rows on three parts, 16 rows at a time
  // (parts3_model): no wide rows beside them under wide=auto; its NVFP4 GEMMs read their weights once.
  flyx_block hc{};
  hc.kind = FLYX_BLOCK_HC;
  hc.hc.phase = FLYX_HC_EXPAND;
  hc.hc.hidden = H;
  hc.hc.streams = 4;
  hc.hc.down = hc.hc.up = hc.hc.inject = hc.hc.norm.w = -1;
  check_rows(desc_of({hc, mlp(kBf16)}), Once::kNone, "bf16 MLP beside hyper-connections");
  check_rows(desc_of({hc, mlp(kFp4)}), Once::kFp4, "NVFP4 MLP beside hyper-connections");

  flyx_open_options opts{};
  opts.max_ctx = 4096;
  opts.options = "";
  size_t live_free = 0, live_total = 0;
  const bool have_live = gpu_memory(&live_free, &live_total);
  const bool live_roomy = have_live && live_free - std::min<uint64_t>(live_free, narrow.weights_bytes) >= k24GB;
  flyx_load_estimate unknown{};
  require(estimate_load(&desc, &opts, 0, 0, &unknown) == 0 &&
              unknown.session_bytes == (live_roomy ? wide.session_bytes : narrow.session_bytes),
          "free_vram == 0 mirrors live GPU free memory minus weights for wide_rows");
  // free_vram 0 and the device's free memory unread: no room past the weights (16 rows), the device asked once.
  memory_calls = 0;
  memory_fail_at = 1;
  flyx_load_estimate unread{};
  const int rc = estimate_load(&desc, &opts, 0, 0, &unread);
  const int asked = memory_calls;
  memory_fail_at = 0;
  require(rc == 0 && asked == 1 && unread.session_bytes == narrow.session_bytes,
          ("free_vram == 0 and the device's free memory unread: no room past the weights, the device asked once (" +
           std::to_string(asked) + " times)").c_str());
}

// A wide batch's head (batch_logits_bytes: wide_rows x vocab floats, alloc_batch's at open) in the estimate's weights,
// beside a vision encoder's block (its session sized as the text model's) and beside the blocks no session is sized
// with (an adapter, DV and its canvas layers: their sessions and prefill buffers left to min_runtime_bytes,
// session_bytes 0): wide=1's 64 rows against wide=0's 16 (no head), DV's widest round's rows (its tree's drafts and the
// anchor) under wide=auto with no room past the weights, the default options' without options; and the open of the
// model with an adapter holds the head its estimate counts.
void batch_head_estimates() {
  constexpr int H = 128, I = 256, V = 512, kRank = 8, kTree = 31;
  const std::vector<uint16_t> table(size_t(V) * H, 0), proj(size_t(I) * H, 0), lora_a(size_t(kRank) * I, 0),
      lora_b(size_t(H) * kRank, 0);
  const std::vector<float> norm(H, 1.f), merge(size_t(3) * 64, 0.f);
  // Weights 0..8: the embedding, the MLP's norm, gate, up and down, the head, down's adapter (a, b), a vision merge.
  std::vector<flyx_tensor_view> views;
  auto view = [&](const char* name, int dtype, int64_t rows, int64_t cols, const void* data, size_t bytes) {
    flyx_tensor_view v{};
    v.name = name;
    v.dtype = dtype;
    v.ndim = cols ? 2 : 1;
    v.shape[0] = rows;
    v.shape[1] = cols;
    v.data = data;
    v.nbytes = bytes;
    views.push_back(v);
  };
  view("embed", FLYX_DT_BF16, V, H, table.data(), table.size() * 2);
  view("norm", FLYX_DT_F32, H, 0, norm.data(), norm.size() * 4);
  view("gate", FLYX_DT_BF16, I, H, proj.data(), proj.size() * 2);
  view("up", FLYX_DT_BF16, I, H, proj.data(), proj.size() * 2);
  view("down", FLYX_DT_BF16, H, I, proj.data(), proj.size() * 2);
  view("head", FLYX_DT_BF16, V, H, table.data(), table.size() * 2);
  view("down.lora_a", FLYX_DT_BF16, kRank, I, lora_a.data(), lora_a.size() * 2);
  view("down.lora_b", FLYX_DT_BF16, H, kRank, lora_b.data(), lora_b.size() * 2);
  view("vision.merge", FLYX_DT_F32, 3, 64, merge.data(), merge.size() * 4);
  std::vector<flyx_weight> weights(views.size());
  for (size_t i = 0; i < views.size(); ++i) weights[i].t = &views[i];
  // The target: its embedding, an MLP layer and its head; then the variants' blocks.
  std::vector<flyx_block> target(3);
  target[0].kind = FLYX_BLOCK_EMBED;
  target[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  target[1].kind = FLYX_BLOCK_MLP;
  target[1].mlp.hidden = H;
  target[1].mlp.inter = I;
  target[1].mlp.norm = {1, 0, 0.0, 1e-6};
  target[1].mlp.gate = 2;
  target[1].mlp.up = 3;
  target[1].mlp.down = 4;
  for (flyx_lora& l : target[1].mlp.lora) l = {-1, -1, 0, 0.f};
  target[2].kind = FLYX_BLOCK_HEAD;
  target[2].head = {H, V, {1, 0, 0.0, 1e-6}, 5, V, 0.f, 0};
  std::vector<flyx_block> adapted = target, dv = target, vision = target;
  adapted[1].mlp.lora[2] = {6, 7, kRank, 1.f};  // on down
  flyx_block drafter{}, layer{};
  drafter.kind = FLYX_BLOCK_DV;
  drafter.dv.hidden = H;
  drafter.dv.tree_width = kTree;
  drafter.dv.embed = 0;
  drafter.dv.head = 2;
  drafter.dv.first_layer = 4;
  drafter.dv.layers = 1;
  drafter.dv.norm.w = drafter.dv.mask_emb = drafter.dv.res_in = drafter.dv.res_out = -1;
  drafter.dv.sel_a = drafter.dv.sel_h = drafter.dv.sel_b = drafter.dv.sel_alpha = drafter.dv.canvas = -1;
  layer.kind = FLYX_BLOCK_DV_LAYER;
  layer.dv_layer.attn = layer.dv_layer.mlp = 1;
  layer.dv_layer.norm.w = layer.dv_layer.post_norm.w = -1;
  for (flyx_lora& l : layer.dv_layer.lora) l = {-1, -1, 0, 0.f};
  dv.push_back(drafter);
  dv.push_back(layer);
  flyx_block merge_block{};
  merge_block.kind = FLYX_BLOCK_VISION_MERGE;
  merge_block.vision_merge.fc1 = 8;
  merge_block.vision_merge.fc2 = merge_block.vision_merge.fc1_b = merge_block.vision_merge.fc2_b = -1;
  merge_block.vision_merge.norm.w = merge_block.vision_merge.norm.b = -1;
  vision.push_back(merge_block);
  auto desc_of = [&](const std::vector<flyx_block>& blocks) {
    flyx_model_desc d{};
    d.hidden = H;
    d.vocab = V;
    d.weights = weights.data();
    d.n_weights = int32_t(weights.size());
    d.blocks = blocks.data();
    d.n_blocks = int32_t(blocks.size());
    return d;
  };
  constexpr uint64_t kRoomy = uint64_t(80) * 1000000000;
  auto estimate = [&](const flyx_model_desc& d, const char* options, uint64_t free, const std::string& what) {
    flyx_open_options opts{};
    opts.max_ctx = 256;
    opts.options = options;
    opts.vision_device = FLYX_VISION_DEV_GPU;
    flyx_load_estimate e{};
    require(estimate_load(&d, &opts, free, free, &e) == 0, ("estimate " + what).c_str());
    return e;
  };
  const uint64_t wide_head = uint64_t(FLYX_MAX_WIDE_ROWS) * V * sizeof(float);
  const struct {
    const char* what;
    const std::vector<flyx_block>* blocks;
    bool sized;
  } models[] = {{"a model whose sessions it sizes", &target, true},
                {"an MLP layer with an adapter", &adapted, false},
                {"DV and its canvas layer", &dv, false},
                {"a vision encoder's block", &vision, true}};
  for (const auto& model : models) {
    const flyx_model_desc d = desc_of(*model.blocks);
    const flyx_load_estimate wide = estimate(d, "wide=1", kRoomy, model.what);
    const flyx_load_estimate narrow = estimate(d, "wide=0", kRoomy, model.what);
    require(wide.weights_bytes == narrow.weights_bytes + wide_head,
            (std::string(model.what) + ": the estimate's weights hold a wide batch's head, 64 rows (" +
             std::to_string(wide.weights_bytes) + " bytes against " + std::to_string(narrow.weights_bytes) +
             " at 16 rows)")
                .c_str());
    require(model.sized ? wide.session_bytes > 0 && narrow.session_bytes > 0
                        : wide.session_bytes == 0 && wide.prefill_row_bytes == 0 && narrow.session_bytes == 0,
            (std::string(model.what) + (model.sized ? ": a session sized" : ": no session sized beside it")).c_str());
  }
  // wide=auto with no room past the weights (free memory 1 byte): no wide rows, but a model that holds DV has its
  // widest round's (its tree's 31 drafts and the anchor: 32).
  const flyx_model_desc with_dv = desc_of(dv), plain = desc_of(target);
  require(estimate(with_dv, "", 1, "DV, no room").weights_bytes ==
                  estimate(with_dv, "wide=0", 1, "DV at wide=0, no room").weights_bytes +
                      uint64_t(kTree + 1) * V * sizeof(float) &&
              estimate(plain, "", 1, "no room").weights_bytes == estimate(plain, "wide=0", 1, "wide=0").weights_bytes,
          "wide=auto without room: the head of DV's widest round's 32 rows, none without DV");
  // No options: the defaults' (wide=auto: bf16 projections and room, 64 rows).
  flyx_load_estimate none{};
  require(estimate_load(&plain, nullptr, kRoomy, kRoomy, &none) == 0 &&
              none.weights_bytes == estimate(plain, "", kRoomy, "the defaults").weights_bytes &&
              none.weights_bytes == estimate(plain, "wide=0", kRoomy, "wide=0").weights_bytes + wide_head,
          "an estimate without options holds the defaults' head");
  // The open holds the head the estimate counts.
  const flyx_model_desc with_adapter = desc_of(adapted);
  flyx_open_options opts{};
  opts.max_ctx = 256;
  opts.options = "wide=1";
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_bmodel* m = nullptr;
  require(api->open(&with_adapter, &opts, &m) == 0 && m, "open the model with an adapter");
  const bool held = m->batch && m->batch->logits && batch_logits_bytes(m) == wide_head;
  api->close(m);
  require(held, "the open of the model with an adapter holds the batch's head of 64 rows");
  // The open with the device's free memory unread: no room past the weights, no wide rows nor a batch's head, the
  // device asked once.
  opts.options = "";
  memory_calls = 0;
  memory_fail_at = 1;
  m = nullptr;
  const int opened = api->open(&plain, &opts, &m);
  const int asked = memory_calls;
  memory_fail_at = 0;
  require(opened == 0 && m, "open the model, the device's free memory unread");
  const bool narrow = m->wide_rows == FLYX_MAX_ROWS && !(m->batch && m->batch->logits);
  api->close(m);
  require(narrow && asked == 1,
          ("the open with the device's free memory unread: 16 rows and no batch head, the device asked once (" +
           std::to_string(asked) + " times)").c_str());
}

// A model of an attention and an MLP layer between an embedding and a head, with an MTP drafter of an attention and
// an MLP layer of its own (bf16 weights of zeros, float32 norms of ones): blocks 0 EMBED, 1 ATTN (K/V state 0), 2 MLP,
// 3 HEAD, 4 the MTP layer's ATTN (the drafter's K/V state 1), 5 its MLP, 6 MTP (the hidden ring, state 2).
struct TinyMtp {
  static constexpr int H = 128, I = 256, V = 2048, kHeads = 2, kKv = 1, kHd = 64;
  std::vector<uint16_t> table = std::vector<uint16_t>(size_t(V) * H, 0);
  std::vector<uint16_t> proj = std::vector<uint16_t>(size_t(I) * H, 0);  // every other matrix's (I x H at most)
  std::vector<float> ones = std::vector<float>(H, 1.f);
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  flyx_state states[3]{};
  flyx_block blocks[7]{};
  flyx_model_desc d{};

  TinyMtp() {
    auto view = [&](int dtype, int64_t rows, int64_t cols, const void* data, size_t bytes) {
      flyx_tensor_view v{};
      v.name = "w";
      v.dtype = dtype;
      v.ndim = cols ? 2 : 1;
      v.shape[0] = rows;
      v.shape[1] = cols;
      v.data = data;
      v.nbytes = bytes;
      views.push_back(v);
      return int(views.size() - 1);
    };
    auto matrix = [&](int64_t rows, int64_t cols) {
      return view(FLYX_DT_BF16, rows, cols, rows == V ? table.data() : proj.data(), size_t(rows * cols) * 2);
    };
    const int embed = matrix(V, H), norm = view(FLYX_DT_F32, H, 0, ones.data(), ones.size() * 4);
    auto attn = [&](int b, int kv) {
      blocks[b].kind = FLYX_BLOCK_ATTN;
      flyx_attn_block& a = blocks[b].attn;
      a.hidden = H;
      a.n_heads = kHeads;
      a.n_kv = kKv;
      a.head_dim = a.rot_dim = kHd;
      a.theta = 10000.0;
      a.norm = {norm, 0, 0.0, 1e-6};
      a.q_norm.w = a.k_norm.w = -1;
      a.q = matrix(kHeads * kHd, H);
      a.k = matrix(kKv * kHd, H);
      a.v = matrix(kKv * kHd, H);
      a.o = matrix(H, kHeads * kHd);
      a.kv = kv;
      for (flyx_lora& l : a.lora) l = {-1, -1, 0, 0.f};
    };
    auto mlp = [&](int b) {
      blocks[b].kind = FLYX_BLOCK_MLP;
      flyx_mlp_block& f = blocks[b].mlp;
      f.hidden = H;
      f.inter = I;
      f.norm = {norm, 0, 0.0, 1e-6};
      f.gate = matrix(I, H);
      f.up = matrix(I, H);
      f.down = matrix(H, I);
      for (flyx_lora& l : f.lora) l = {-1, -1, 0, 0.f};
    };
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed = {H, V, embed, 0, {-1, 0, 0.0, 1e-6}};
    attn(1, 0);
    mlp(2);
    blocks[3].kind = FLYX_BLOCK_HEAD;
    blocks[3].head = {H, V, {norm, 0, 0.0, 1e-6}, matrix(V, H), V, 0.f, 0};
    attn(4, 1);
    mlp(5);
    blocks[6].kind = FLYX_BLOCK_MTP;
    flyx_mtp_block& x = blocks[6].mtp;
    x.embed = 0;
    x.head = 3;
    x.attn = 4;
    x.mlp = 5;
    x.norm_emb = x.norm_hidden = x.norm = {norm, 0, 0.0, 1e-6};
    x.fc = matrix(H, 2 * H);
    x.ring = 2;
    weights.resize(views.size());
    for (size_t i = 0; i < views.size(); ++i) weights[i].t = &views[i];
    for (int k = 0; k < 2; ++k) {
      states[k].kind = FLYX_STATE_KV;
      states[k].layers = 1;
      states[k].n_kv = kKv;
      states[k].head_dim = kHd;
    }
    states[1].draft = 1;
    states[2].kind = FLYX_STATE_RING;
    states[2].width = H;
    d.hidden = H;
    d.vocab = V;
    d.weights = weights.data();
    d.n_weights = int32_t(weights.size());
    d.states = states;
    d.n_states = 3;
    d.blocks = blocks;
    d.n_blocks = 7;
  }
  TinyMtp(const TinyMtp&) = delete;
  TinyMtp& operator=(const TinyMtp&) = delete;
};

// The open's room for wide rounds is its load estimate's, free_vram less weights_bytes: the copy of the head an MTP
// drafter keeps for speed only (draft_speed_bytes: its 1-bit copy, or under draft_head=full its NVFP4 one), which
// weights_bytes leaves out and trim gives back first, counts as free at the open as at the estimate.  The device's
// free memory past the weights and the copy, as the open reads it (test_gpu_memory's figure): 24 GB past the weights
// give the open and the estimate 64 rows, a byte fewer both 16.
void rows_room_with_head_copy() {
  const TinyMtp t;
  const flyx_backend_api* api = flyx_backend_get_api();
  constexpr uint64_t k24GB = uint64_t(24) * 1000000000, kRoomy = uint64_t(80) * 1000000000;
  for (const std::string copy : {"", "draft_head=full"}) {
    auto options = [&](const char* more) { return copy.empty() ? std::string(more) : copy + "," + more; };
    flyx_open_options opts{};
    opts.max_ctx = 256;
    auto estimate = [&](const std::string& o, uint64_t free) {
      opts.options = o.c_str();
      flyx_load_estimate e{};
      require(estimate_load(&t.d, &opts, free, free, &e) == 0, ("estimate the MTP model, " + o).c_str());
      return e;
    };
    const flyx_load_estimate narrow = estimate(options("wide=0"), kRoomy), wide = estimate(options("wide=1"), kRoomy);
    require(wide.weights_bytes > narrow.weights_bytes && wide.session_bytes > narrow.session_bytes,
            "the MTP model's 64 rows hold a batch's head and wider sessions");
    // The open's rows, and the bytes of the head copy it makes.
    auto open = [&](uint64_t figure, uint64_t* copied) {
      opts.options = copy.c_str();
      memory_figure = figure;
      flyx_bmodel* m = nullptr;
      const int rc = api->open(&t.d, &opts, &m);
      memory_figure = 0;
      require(rc == 0 && m, ("open the MTP model, " + copy).c_str());
      const int rows = m->wide_rows;
      *copied = draft_speed_bytes(m);
      api->close(m);
      return rows;
    };
    uint64_t copied = 0;
    require(open(kRoomy, &copied) == FLYX_MAX_WIDE_ROWS && copied > 0,
            "the open with room gives 64 rows and copies the drafter's head");
    for (const uint64_t under : {uint64_t(0), uint64_t(1)}) {
      const uint64_t room = k24GB - under;
      uint64_t again = 0;
      const int rows = open(room - copied, &again);  // the device's free memory past the weights and the copy
      const flyx_load_estimate e = estimate(copy, narrow.weights_bytes + room);
      const flyx_load_estimate& want = under ? narrow : wide;
      require(again == copied && rows == (under ? FLYX_MAX_ROWS : FLYX_MAX_WIDE_ROWS) &&
                  e.weights_bytes == want.weights_bytes && e.session_bytes == want.session_bytes,
              ("the open and its estimate " + std::to_string(room) + " bytes past the weights, " +
               std::to_string(copied) + " of them the head's copy (" + (copy.empty() ? "1-bit" : copy) +
               "): the open " + std::to_string(rows) + " rows, the estimate " +
               (e.weights_bytes == wide.weights_bytes ? "64" : "16"))
                  .c_str());
    }
  }
}

// An MTP block naming no block of its kind (one just past the description's, one of another kind, a negative one, its
// hyper-connections' past the description, one far past it): the load estimate refuses it in the open's words, with
// options and a context and without, before its shape model reads a block it names; the open refuses it alike.  The
// description whose blocks are of their kinds it estimates.
void mtp_reference_estimates() {
  const TinyMtp t;
  constexpr uint64_t kRoomy = uint64_t(80) * 1000000000;
  flyx_open_options sized{};
  sized.max_ctx = 256;
  const flyx_open_options* const options[] = {nullptr, &sized};
  for (const flyx_open_options* opts : options) {
    flyx_load_estimate e{};
    require(estimate_load(&t.d, opts, kRoomy, kRoomy, &e) == 0, "estimate the MTP model");
  }
  flyx_block blocks[7];
  flyx_model_desc d = t.d;
  d.blocks = blocks;
  struct Case {
    const char* what;  // the kind of block it names
    void (*edit)(flyx_mtp_block*);
  };
  const Case cases[] = {
      {"attention", [](flyx_mtp_block* x) { x->attn = 7; }},
      {"attention", [](flyx_mtp_block* x) { x->attn = 5; }},
      {"MLP or MoE", [](flyx_mtp_block* x) { x->mlp = -2; }},
      {"MLP or MoE", [](flyx_mtp_block* x) { x->mlp = 3; }},
      {"embedding", [](flyx_mtp_block* x) { x->embed = 2; }},
      {"head", [](flyx_mtp_block* x) { x->head = 0; }},
      {"HC attn",
       [](flyx_mtp_block* x) {
         x->has_hc = 1;
         x->hc_attn = x->hc_ffn = x->hc_head = 99;
       }},
      {"attention", [](flyx_mtp_block* x) { x->attn = INT32_MAX; }},
  };
  for (const Case& c : cases) {
    const bool first = &c == cases;
    std::copy(t.blocks, t.blocks + 7, blocks);
    c.edit(&blocks[6].mtp);
    const std::string why = std::string("block 6 names no ") + c.what + " block";
    for (const flyx_open_options* opts : options) {
      flyx_load_estimate e{};
      const int rc = estimate_load(&d, opts, kRoomy, kRoomy, &e);
      require(rc != 0 && g_error.find(why) != std::string::npos,
              ("the estimate refuses an MTP block that names no " + std::string(c.what) + " block " +
               (opts ? "(a context)" : "(no options)"))
                  .c_str());
    }
    if (first) {  // attn one past the description's blocks
      const flyx_backend_api* api = flyx_backend_get_api();
      flyx_bmodel* m = nullptr;
      require(api->open(&d, &sized, &m) != 0 && !m && std::strstr(api->last_error(), why.c_str()) != nullptr,
              "the open refuses an MTP block that names no attention block, in the same words");
    }
  }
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
      constexpr uint64_t kSynthVram = 1ull << 24, kSynthTotal = 1ull << 28;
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
// its own (main's "drafter-oom") so a sanitizer run sees it without the rest of the fault tests' findings.  Its
// MTP block names the target's embedding and head (a table its head shares), as an open checks before it binds
// anything (bind.cpp: mtp_layer): what refuses the load is the device's memory, not the description.
void drafter_oom_names_drafter() {
  const flyx_backend_api* api = flyx_backend_get_api();
  {
    constexpr int E = 4, MH = 256, MI = 256, V = 64;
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
    std::vector<uint16_t> table(size_t(V) * MH, 0x3C00u);    // the embedding, the head tied to it
    std::vector<std::vector<uint8_t>> mtp_data(3);
    std::vector<flyx_tensor_view> mtp_views(6);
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
    mtp_views[5].name = "table", mtp_views[5].dtype = FLYX_DT_BF16, mtp_views[5].ndim = 2;
    mtp_views[5].shape[0] = V, mtp_views[5].shape[1] = MH;
    mtp_views[5].data = table.data(), mtp_views[5].nbytes = table.size() * 2;
    flyx_weight mtp_weights[6];
    for (int w = 0; w < 6; ++w) mtp_weights[w] = flyx_weight{&mtp_views[size_t(w)]};
    flyx_state mtp_state{};
    mtp_state.kind = FLYX_STATE_KV;
    mtp_state.layers = 1, mtp_state.n_kv = 1, mtp_state.head_dim = MH;
    flyx_block mtp_blocks[5]{};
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
    mtp_blocks[2].mtp.embed = 3, mtp_blocks[2].mtp.head = 4, mtp_blocks[2].mtp.attn = 0;
    mtp_blocks[2].mtp.mlp = 1;
    mtp_blocks[2].mtp.norm_emb.w = mtp_blocks[2].mtp.norm_hidden.w = mtp_blocks[2].mtp.norm.w = -1;
    mtp_blocks[2].mtp.fc = -1;
    mtp_blocks[3].kind = FLYX_BLOCK_EMBED;
    mtp_blocks[3].embed = {MH, V, 5, 0, {-1, 0, 0.0, 1e-6}};
    mtp_blocks[4].kind = FLYX_BLOCK_HEAD;
    mtp_blocks[4].head = {MH, V, {-1, 0, 0.0, 1e-6}, 5, 0, 0.f, 0};
    flyx_model_desc mtp_desc{};
    mtp_desc.hidden = MH;
    mtp_desc.vocab = V;
    mtp_desc.weights = mtp_weights;
    mtp_desc.n_weights = 6;
    mtp_desc.blocks = mtp_blocks;
    mtp_desc.n_blocks = 5;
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
        require(estimate_load(&desc, &oo_q4, kSynthVram, kSynthTotal, &est_q4) == 0 && est_q4.cpu_experts == 0,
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
        require(estimate_load(&desc, &oo_k, kSynthVram, kSynthTotal, &est_k) == 0 && est_k.cpu_experts != 0,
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
          require(estimate_load(&qdesc, &oo_p, kSynthVram, kSynthTotal, &est_p) == 0 && est_p.cpu_experts == 0,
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
          require(estimate_load(&qdesc, &oo_b, kSynthVram, kSynthTotal, &est_b) == 0 && est_b.cpu_experts != 0,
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
  if (refuse_room || (room_refused_from && room_calls >= room_refused_from))
    throw OutOfDeviceMemory("injected device reservation refusal");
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

cudaError_t test_round_graph_launch(cudaGraphExec_t exec, cudaStream_t st) {
  if (st == round_graph_fail_on) {  // refused, nothing launched
    round_graph_fail_on = nullptr;
    return kRoundGraphError;
  }
  return cudaGraphLaunch(exec, st);
}

bool test_gpu_memory(size_t* free, size_t* total) {
  ++memory_calls;
  if (memory_fail_at > 0 && memory_calls == memory_fail_at) return false;
  if (!gpu_memory(free, total)) return false;
  if (memory_figure) *free = size_t(memory_figure);
  return true;
}

cudaError_t test_round_launch_error() {
  ++launch_error_calls;
  if (launch_error_at > 0 && launch_error_calls == launch_error_at) return kLaunchError;
  return cudaGetLastError();
}

cudaError_t test_batch_graph_launch(cudaGraphExec_t exec, cudaStream_t st) {
  ++graph_launch_calls;
  if (graph_launch_fail_at > 0 && graph_launch_calls == graph_launch_fail_at) return kGraphLaunchError;
  return cudaGraphLaunch(exec, st);
}

cudaError_t test_ring_event_record(cudaEvent_t e, cudaStream_t st) {
  ++ring_event_calls;
  if (ring_event_fail_at > 0 && ring_event_calls == ring_event_fail_at) return kRingEventError;
  return cudaEventRecord(e, st);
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
    if (argc > 1 && std::string(argv[1]) == "pinned-commit") {
      pinned_commit_bound();
      std::printf("cuda_loader_test pinned-commit: ok\n");
      return 0;
    }
    // device-memory: the checks that read the device's free memory, alone (cuda_loader_device_memory, RUN_SERIAL).
    if (argc > 1 && std::string(argv[1]) == "device-memory") {
      prefill_slab_zero_refused();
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
    residual_query_extent();
    scratch_planes();
    drafter_dimensions();
    staging_width();
    staging_file_ranges();
    certified_head_capability();
    trimmable_and_granularity();
    batch_cert_scratch();
    strata_scratch_rows();
    copy_chunk_plans();
    copy_ring_shapes();
    copy_ring_auto();
    graph_room_hosted();
    estimate_load_wide_rows();
    batch_head_estimates();
    rows_room_with_head_copy();
    mtp_reference_estimates();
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
    page_move_faults();
    refused_page_moves();
    round_planes_placement();
    explicit_pinned_cap_sessions();
    pinned_commit_bound();
    serial_batch_wakes();
    serial_batch_failure();
    serial_submit_order();
    bus_bill_samples();
    batch_failure_past_checks();
    serial_refused_checkpoint();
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
