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
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#if defined(_DEBUG)
#include <crtdbg.h>
#endif

#include "backends/common/packed_rows.h"
#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/loader/expert_planes.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/runtime/module_loading.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/paged_weights_state.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/row_pool.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/variants/flash_gqa_split.h"
#include "backends/cuda/variants/moe_down.h"
#include "backends/cuda/variants/prefill_shapes.h"
#include "backends/common/abi_checks.h"
#include "core/interfaces/adapter_sizing.h"
#include "core/interfaces/atomic_file.h"
#include "core/interfaces/op_sizing.h"
#include "core/modelfile/readers.h"
#include "core/os/os.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "core/speculation/calibrate.h"
#include "ops/dtype/ggml.h"
#include "models/common/decoder_tree.h"
#include "models/drafters/drafter_tree.h"
#include "models/model.h"
#include "models/qwen4exp/qwen4exp.h"
#include "tests/backends/cuda/expert_destinations.h"
#include "tests/common/latent_experts.h"
#include "tests/common/one_block.h"

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

namespace flyx::cuda {
namespace {
// What one allocation keeps free covers what the driver was measured to need for its size (device_stats.cpp).
static_assert(allocation_floor(2ull << 20) > 73ull << 20 && allocation_floor(8ull << 20) > 137ull << 20 &&
              allocation_floor(32ull << 20) > 270ull << 20 && allocation_floor(256ull << 20) > 633ull << 20);
static_assert(allocation_floor(0) == kPiecesFloor && allocation_floor(255ull << 20) <= kPagedFloor &&
              allocation_floor(256ull << 20) == kPagedFloor && allocation_floor(SIZE_MAX) == kPagedFloor);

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
// The waits of the shared prefill buffers' resize (device_synchronize): the 1-indexed one that answers `sync_error`
// once the device has waited (0 = none), as WDDM answers a wait while the machine's memory is short.
int sync_calls = 0;
int sync_fail_at = 0;
cudaError_t sync_error = cudaSuccess;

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
  sync_calls = 0;
  sync_fail_at = 0;
  sync_error = cudaSuccess;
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

void memory_granularity() {
  flyx_bmodel m;
  flyx_memory_info mi{};
  require(memory(&m, &mi) == 0, "memory() succeeds");
  require(mi.granularity == vmm_piece_bytes() && mi.granularity > 0, "memory() reports vmm_piece_bytes() granularity");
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

// The shared prefill buffers when a resize of them fails after the driver made it: a narrower plan gives granules
// back in place, the device's wait after that answers out of memory (as WDDM answers a wait while the machine's
// memory is short) and the rows the buffers had are refused their room.  The model keeps the buffers of the rows it
// records, so a plan of those rows, which lowers with no resize, runs passes whose tokens and residual rows lie
// apart: the two writes of such a pass (prefill_ex's tokens, its kernels' rows) leave the tokens whole.
void prefill_rows_after_failed_resize() {
  if (!vmm_supported()) {
    std::printf("  skip prefill_rows_after_failed_resize: the driver maps no memory\n");
    return;
  }
  constexpr int kRows = 1024, kFewer = 32;
  flyx_bmodel m;
  m.hidden = 4096;  // 16 MiB of residual rows at 1,024 rows: granules that 32 rows give back
  m.vocab = m.need.k_max = 64;
  flyx_node node{FLYX_NODE_COMMIT, 0, 0};
  flyx_program wide{FLYX_PHASE_PREFILL, 0, kRows, 1, &node};
  flyx_program narrow = wide;
  narrow.max_rows = kFewer;
  flyx_plan* plan = nullptr;
  require(lower(&m, &wide, &plan) == 0 && plan && m.prefill_rows == kRows, "shared prefill buffers of 1,024 rows");
  plan_free(plan);
  plan = nullptr;
  const void* const base = m.prefill_vmm->data();
  const size_t mapped = m.prefill_vmm->mapped_bytes();
  require(prefill_carried_bytes(&m, kFewer, LayerMajor{}, nullptr) + vmm_granularity() <= mapped,
          "32 rows take fewer granules than 1,024");

  // Of the resize's two waits, the one after the buffers changed fails; the retry of 1,024 rows asks for room once.
  reset_resource_faults();
  sync_fail_at = 2;
  sync_error = cudaErrorMemoryAllocation;
  refuse_room = true;
  const size_t rooms = room_calls;
  const int rc = lower(&m, &narrow, &plan);
  const int waits = sync_calls;
  refuse_room = false;
  reset_resource_faults();
  require(rc == FLYX_ERR_OOM && !plan && !device_lost() && waits == 2 && room_calls == rooms + 1,
          "a narrower plan refused at its resize's last wait, the rows the buffers had refused their room");
  require(m.prefill_rows == kRows && m.prefill_vmm->data() == base && m.prefill_vmm->mapped_bytes() == mapped &&
              m.prefill_vmm_ptr == base && m.prefill_bytes == mapped &&
              m.prefill_vmm_bytes.load(std::memory_order_relaxed) == mapped,
          "the buffers of 1,024 rows stay where they were mapped, and their record with them");

  require(lower(&m, &wide, &plan) == 0 && plan && sync_calls == 0, "a plan of the rows recorded lowers with no resize");
  const RowBufs& b = m.prefill_bufs;
  const size_t token_bytes = size_t(kRows) * sizeof(int), row_bytes = size_t(kRows) * m.hidden * sizeof(float);
  const auto at = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  require(b.tokens && b.choice && b.x && at(b.tokens) >= at(base) && at(b.x) + row_bytes <= at(base) + mapped,
          "the buffers of the rows recorded lie in the mapping");
  std::vector<int> tokens(kRows), got(kRows);
  std::iota(tokens.begin(), tokens.end(), 1);
  CK(cudaMemcpy(b.tokens, tokens.data(), token_bytes, cudaMemcpyHostToDevice));
  CK(cudaMemset(b.x, 0xff, row_bytes));
  CK(cudaMemcpy(got.data(), b.tokens, token_bytes, cudaMemcpyDeviceToHost));
  size_t changed = 0;
  for (int i = 0; i < kRows; ++i) {
    if (got[size_t(i)] != tokens[size_t(i)]) ++changed;
  }
  const size_t token_room = at(b.choice) - at(b.tokens);
  require(token_room >= token_bytes && changed == 0,
          ("1,024 rows recorded after a resize refused late: " + std::to_string(token_room) +
           " B carved for their tokens, " + std::to_string(changed) + " tokens changed by their rows")
              .c_str());
  plan_free(plan);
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
  require(!counted || held_now() <= before + int64_t(2 * kMiB), "pieces and alias released");
}

// The weights' arena (ModelAllocations::packing): while packing, alloc() carves each request from one range at 256-byte
// steps, mapped in pieces as the carving reaches them, and reports the physical VRAM mapped; a carved weight is never
// given back alone; past packing, alloc() and release() are cudaMalloc's again; a piece the room check refuses is the
// device's shortage; the arena's memory goes back when the model closes.
void arena_packing() {
  constexpr size_t kMiB = 1ull << 20;
  CK(cudaSetDevice(0));
  remember_device(0);
  const size_t piece = vmm_piece_bytes();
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

  // 3) NVFP4 (grouped MMA path at R==1).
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
    check_mat(g_sep, g_sep_lo, g_sep_hi, d_full, d_lo, d_hi, false, L,
              "R==1 banked NVFP4 mma separate matches unbanked");
    check_mat(g_stk, g_stk_lo, g_stk_hi, d_full, d_lo, d_hi, true, L, "R==1 banked NVFP4 mma stacked matches unbanked");
  }
}

// PoolVmmBuf borrows granules from a single PagePool: shrinking returns excess granules to pool.free_bytes() without
// cuMemRelease, growing within va_reserve_hint reuses them in place preserving existing contents, growing past
// va_reserve_hint relocates cleanly, and release returns every granule to the pool.
void pool_vmm_buf_lifecycle() {
  if (!vmm_supported()) {
    std::printf("  skip pool_vmm_buf_lifecycle: the driver maps no memory\n");
    return;
  }
  paged::PagePool pool(/*host=*/false, /*device=*/0);
  const size_t gran = pool.granule();
  require(gran > 0, "PagePool reports positive VMM granule");
  {
    paged::PoolVmmBuf buf;
    buf.allocate(&pool, 2 * gran, /*check_wddm_room=*/true, 4 * gran);
    void* const base = buf.data();
    require(base != nullptr && buf.mapped_bytes() == 2 * gran && pool.lent_bytes() == 2 * gran &&
                pool.free_bytes() == 0,
            "PoolVmmBuf maps 2 granules from PagePool");
    // Stamp first granule so in-place grow/shrink/relocate preserve live bytes.
    std::vector<uint8_t> pat(4096, 0x5Au), got(4096, 0);
    CK(cudaMemcpy(base, pat.data(), pat.size(), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    // Grow in place within 4*gran VA reservation: pointer stays fixed, contents preserved.
    buf.allocate(&pool, 4 * gran, /*check_wddm_room=*/true, 4 * gran);
    require(buf.data() == base && buf.mapped_bytes() == 4 * gran && pool.lent_bytes() == 4 * gran,
            "PoolVmmBuf grows in place within reserved VA");
    CK(cudaMemcpy(got.data(), buf.data(), got.size(), cudaMemcpyDeviceToHost));
    require(got == pat, "in-place grow preserves existing bytes");

    // Shrink to 1 granule: 3 granules return to PagePool's free list without driver release.
    CK(cudaDeviceSynchronize());
    buf.allocate(&pool, gran, /*check_wddm_room=*/true, 4 * gran);
    require(buf.data() == base && buf.mapped_bytes() == gran && pool.lent_bytes() == gran &&
                pool.free_bytes() == 3 * gran && pool.created_bytes() == 4 * gran,
            "shrink returns excess granules to PagePool free list");

    // Grow past 4*gran reservation: relocates VA, reuses 3 free granules + creates 1 new, preserves granule 0.
    CK(cudaDeviceSynchronize());
    buf.allocate(&pool, 5 * gran, /*check_wddm_room=*/true, 5 * gran);
    require(buf.data() != nullptr && buf.mapped_bytes() == 5 * gran && pool.lent_bytes() == 5 * gran &&
                pool.free_bytes() == 0 && pool.created_bytes() == 5 * gran,
            "grow past reservation relocates cleanly and reuses free pool granules");
    CK(cudaMemcpy(got.data(), buf.data(), got.size(), cudaMemcpyDeviceToHost));
    require(got == pat, "relocated grow preserves existing granule bytes");

    // Release returns all 5 granules to pool.free_bytes().
    CK(cudaDeviceSynchronize());
    buf.release();
    require(buf.empty() && buf.data() == nullptr && pool.lent_bytes() == 0 && pool.free_bytes() == 5 * gran,
            "release returns all granules to PagePool");
  }
  pool.trim(0);
  require(pool.created_bytes() == 0 && pool.free_bytes() == 0, "pool.trim(0) releases idle granules cleanly");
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
  scale_rows(reinterpret_cast<float*>(uintptr_t(0x1000)), 1024, 1024, 2.f, 1, nullptr);
  const cudaError_t e = cudaDeviceSynchronize();
  require(e != cudaSuccess, "a write to an illegal address faults");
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

// A round's scratch holds the partial sums and counters of the model's widest layer in one launch
// (ScratchRoom::columns), and the core sizes it to the byte (op_sizing::gemm_scratch_bytes).
void scratch_round_columns() {
  namespace os = flyx::interfaces::op_sizing;
  for (int k_max : {4608, 17408})
    for (int columns : {0, 34816, 39936, 53250}) {
      ScratchRoom room;
      room.columns = columns;
      const size_t bytes = scratch_bytes(16, k_max, true, false, false, false, kPlanesStaged, room);
      require(bytes == os::gemm_scratch_bytes(16, k_max, true, false, false, false, true, 0, columns),
              "a round's scratch is what the core sized for its widest layer");
      unsigned char* base = reinterpret_cast<unsigned char*>(uintptr_t(1) << 40);
      const Scratch s = scratch_carve(base, bytes, 16, k_max, true, false, false, false, kPlanesStaged, room);
      require(s.round_count_cap * 8 >= size_t(columns) && s.round_parts_cap == 4 * 16 * 8 * s.round_count_cap,
              "a split launch takes the widest layer's columns at once");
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
// 5090's).  A gated delta net's output projection asks from a count of its own (gemm_tuning_gdn_ahead_blocks): 8 on
// the RTX 5090 and RTX 5070 Ti, whose gated delta nets' rounds were timed with it, none on the Server Edition, whose
// table names ahead_blocks alone (timed on relative attention groups), and none on the GPUs above; so does a gated
// delta net or attention block's input projection after a MoE block (gemm_tuning_mixer_ahead_blocks), 8 on the
// RTX 5090 and 4 on the RTX 5070 Ti.
// And the rows a launch of a wide round's packed GEMMs takes on a GPU (gemm_tuning_round_wide) and the blocks of its
// wide rounds' relative attention: its table's.
void tuning_ahead_blocks() {
  const int rtx5090 = gemm_tuning_named("rtx5090");
  const int rtx5070ti = gemm_tuning_named("rtx5070ti");
  require(rtx5090 >= 0 && rtx5070ti >= 0 && gemm_tuning_ahead_blocks(rtx5090) == 8 &&
              gemm_tuning_ahead_blocks(rtx5070ti) == 0 &&
              gemm_tuning_ahead_blocks(gemm_tuning_named("rtxpro6000")) == 8 &&
              gemm_tuning_ahead_blocks(gemm_tuning_named("rtxpro6000ws")) == 0 &&
              gemm_tuning_ahead_blocks(gemm_tuning_named("rtx5070")) == 0 &&
              gemm_tuning_ahead_blocks(gemm_tuning_named("h100sxm")) == 0 && gemm_tuning_ahead_blocks(-1) == 0,
          "the tables' blocks that ask L2 ahead");
  require(gemm_tuning_gdn_ahead_blocks(rtx5090) == 8 && gemm_tuning_gdn_ahead_blocks(rtx5070ti) == 8 &&
              gemm_tuning_gdn_ahead_blocks(gemm_tuning_named("rtxpro6000")) == 0 &&
              gemm_tuning_gdn_ahead_blocks(gemm_tuning_named("rtxpro6000ws")) == 0 &&
              gemm_tuning_gdn_ahead_blocks(gemm_tuning_named("rtx5070")) == 0 &&
              gemm_tuning_gdn_ahead_blocks(gemm_tuning_named("h100sxm")) == 0 &&
              gemm_tuning_gdn_ahead_blocks(-1) == 0,
          "the tables' blocks that ask a gated delta net's output projection of L2 ahead");
  require(gemm_tuning_mixer_ahead_blocks(rtx5090) == 8 && gemm_tuning_mixer_ahead_blocks(rtx5070ti) == 4 &&
              gemm_tuning_mixer_ahead_blocks(gemm_tuning_named("rtxpro6000")) == 0 &&
              gemm_tuning_mixer_ahead_blocks(gemm_tuning_named("rtxpro6000ws")) == 0 &&
              gemm_tuning_mixer_ahead_blocks(gemm_tuning_named("rtx5070")) == 0 &&
              gemm_tuning_mixer_ahead_blocks(gemm_tuning_named("h100sxm")) == 0 &&
              gemm_tuning_mixer_ahead_blocks(-1) == 0,
          "the tables' blocks that ask a mixer's input projection of L2 ahead");
  auto every = [](int, int) { return true; };  // (whatever kernels this build compiled the tables' for)
  const char* const unnamed = "An sm_120 GPU no table names";
  bool by_arch = false;
  int arch_cc = -1;
  require(gemm_tuning_for(unnamed, 120, &by_arch) == rtx5090 && by_arch &&
              gemm_tuning_auto(unnamed, 120, 120, &arch_cc, every) == rtx5090 && arch_cc == 120 &&
              gemm_tuning_ahead_blocks(own_table_of(rtx5090, arch_cc)) == 0 &&
              gemm_tuning_gdn_ahead_blocks(own_table_of(rtx5090, arch_cc)) == 0 &&
              gemm_tuning_mixer_ahead_blocks(own_table_of(rtx5090, arch_cc)) == 0,
          "a GPU that runs the RTX 5090's table as its architecture's asks none");
  require(gemm_tuning_auto("NVIDIA GeForce RTX 5090", 120, 120, &arch_cc, every) == rtx5090 && arch_cc == 0 &&
              gemm_tuning_ahead_blocks(own_table_of(rtx5090, arch_cc)) == 8 &&
              gemm_tuning_gdn_ahead_blocks(own_table_of(rtx5090, arch_cc)) == 8 &&
              gemm_tuning_mixer_ahead_blocks(own_table_of(rtx5090, arch_cc)) == 8,
          "the RTX 5090 asks from its own table's blocks");
  require(gemm_tuning_auto("NVIDIA GeForce RTX 5070 Ti", 120, 120, &arch_cc, every) == rtx5070ti && arch_cc == 0 &&
              gemm_tuning_ahead_blocks(own_table_of(rtx5070ti, arch_cc)) == 0 &&
              gemm_tuning_gdn_ahead_blocks(own_table_of(rtx5070ti, arch_cc)) == 8 &&
              gemm_tuning_mixer_ahead_blocks(own_table_of(rtx5070ti, arch_cc)) == 4,
          "the RTX 5070 Ti asks from its own table's blocks");
  // The rows a launch of a wide round's packed GEMMs takes on the GPUs a table names: its own blocks_round_wide,
  // else 16.
  require(gemm_tuning_round_wide(gemm_tuning_named("rtxpro6000")) == kRoundWideRows &&
              gemm_tuning_round_wide(gemm_tuning_named("rtxpro6000ws")) == 16 &&
              gemm_tuning_round_wide(gemm_tuning_named("rtx5090")) == kRoundWideRows &&
              gemm_tuning_round_wide(rtx5070ti) == kRoundWideRows &&
              gemm_tuning_round_wide(gemm_tuning_named("rtx5070")) == 16 &&
              gemm_tuning_round_wide(gemm_tuning_named("h100sxm")) == 16 && gemm_tuning_round_wide(-1) == 16,
          "the tables' rows a launch of a wide round takes");
  // The least blocks a wide round's relative attention launch gives a row and KV head.
  require(gemm_tuning_rel_round_wide_least(gemm_tuning_named("rtxpro6000")) == 5 &&
              gemm_tuning_rel_round_wide_least(gemm_tuning_named("rtxpro6000ws")) == 0 &&
              gemm_tuning_rel_round_wide_least(gemm_tuning_named("rtx5090")) == 5 &&
              gemm_tuning_rel_round_wide_least(rtx5070ti) == 0 &&
              gemm_tuning_rel_round_wide_least(gemm_tuning_named("rtx5070")) == 0 &&
              gemm_tuning_rel_round_wide_least(gemm_tuning_named("h100sxm")) == 0 &&
              gemm_tuning_rel_round_wide_least(-1) == 0,
          "the tables' blocks of a wide round's relative attention");
  // The widest 8-bit row of which a one-row round's sandwich norm is one launch: a table's own, else none.
  require(gemm_tuning_round_sandwich_q8(gemm_tuning_named("rtx5080")) == 2816 &&
              gemm_tuning_round_sandwich_q8(gemm_tuning_named("rtx5090")) == 0 &&
              gemm_tuning_round_sandwich_q8(gemm_tuning_named("rtx5070")) == 0 &&
              gemm_tuning_round_sandwich_q8(gemm_tuning_named("h100sxm")) == 0 &&
              gemm_tuning_round_sandwich_q8(-1) == 0,
          "the tables' widest row of a one-row round's sandwich norm in one launch");
  // The rows from which a round's Hyper-Connection down projection takes its K in slices, and up to which its up
  // projection takes 4 rows a block: the RTX 5090's own, else none (a GPU that runs its table as its architecture's
  // too).
  require(gemm_tuning_hc_down_slices(rtx5090) == 2 && gemm_tuning_hc_up_rows4(rtx5090) == 8 &&
              gemm_tuning_hc_down_slices(gemm_tuning_named("rtx5070")) == 0 &&
              gemm_tuning_hc_up_rows4(gemm_tuning_named("rtx5070")) == 0 &&
              gemm_tuning_hc_down_slices(gemm_tuning_named("rtxpro6000")) == 0 &&
              gemm_tuning_hc_up_rows4(gemm_tuning_named("rtxpro6000")) == 0 &&
              gemm_tuning_hc_down_slices(gemm_tuning_named("h100sxm")) == 0 &&
              gemm_tuning_hc_down_slices(own_table_of(rtx5090, 120)) == 0 &&
              gemm_tuning_hc_up_rows4(own_table_of(rtx5090, 120)) == 0 && gemm_tuning_hc_down_slices(-1) == 0 &&
              gemm_tuning_hc_up_rows4(-1) == 0,
          "the tables' rows of a round's Hyper-Connection launches");
  // Whether the 8-bit rounds' NVFP4 gate|up of 2 to 16 rows keeps two units a lane in flight: the RTX 5090's own, else
  // one (a GPU that runs its table as its architecture's too).
  require(gemm_tuning_moe_gu_units2(rtx5090) && !gemm_tuning_moe_gu_units2(gemm_tuning_named("rtx5070")) &&
              !gemm_tuning_moe_gu_units2(gemm_tuning_named("rtxpro6000")) &&
              !gemm_tuning_moe_gu_units2(gemm_tuning_named("h100sxm")) &&
              !gemm_tuning_moe_gu_units2(own_table_of(rtx5090, 120)) && !gemm_tuning_moe_gu_units2(-1),
          "the tables' units a lane of a round's routed gate|up");
  const int pro6000 = gemm_tuning_named("rtxpro6000");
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
              const uintptr_t arena_lo = addr(seq->dev_arena);
              const uintptr_t arena_hi = arena_lo + seq->dev_arena_cap;
              const size_t kv_bytes = size_t(seq->kv.at(0).cap) * seq->kv.at(0).row;
              // Single-layer linear KV may live in an independent cuMemAddressReserve VA range (which the driver
              // can place below dev_arena on Linux); require it either past `end` inside dev_arena or disjoint from it.
              auto outside_planes = [&](const void* p, size_t bytes) {
                const uintptr_t lo = addr(p);
                const bool in_arena = lo >= arena_lo && lo < arena_hi;
                return in_arena ? (end <= lo) : (lo + bytes <= arena_lo || arena_hi <= lo);
              };
              require(end <= addr(sc.row_scale) && end <= addr(sc.q8) &&
                          (wide > FLYX_MAX_ROWS) == (sc.abuf != nullptr) && (!sc.abuf || end <= addr(sc.abuf)) &&
                          outside_planes(seq->kv.at(0).k, kv_bytes) && outside_planes(seq->kv.at(0).v, kv_bytes),
                      "nothing else among the planes");
              require(!seq->arena_pieces.va || addr(seq->dev_arena) % vmm_granularity() == 0,
                      "the arena from a boundary of the granularity");
              require(seq->dev_arena_off == seq->dev_arena_cap &&
                          seq->allocs.size() == (seq->arena_pieces.va ? 0u : 1u),
                      "the arena as the dry run sized it");
              seq_free(seq);
            }
}

// Any model with an NVFP4 linear (target OR drafter) carves Scratch::fp4_parts inside seq_bytes when the GPU table
// names a split rule, and dispatches gemm_fp4_tma(split = 1) with 0-ULP bit-identity against whole-tile TMA; a model
// with no NVFP4 linears carves 0 bytes.
void nvfp4_drafter_fp4_parts() {
  CK(cudaSetDevice(0));
  uint8_t dummy_q = 0;
  bf16 dummy_w = 0;
  const int sku = gemm_tuning_named("rtx5070ti");
  require(sku >= 0, "rtx5070ti table present");
  const size_t expected_floats = gemm_tuning_nvfp4_split_floats(sku);

  auto make_model = [&](bool with_nvfp4_drafter, int use_sku = -1) {
    BackendOptions options;
    options.kernels.tuning = use_sku >= 0 ? use_sku : sku;
    auto m = std::make_unique<flyx_bmodel>(options);
    m->hidden = 512;
    m->vocab = 4096;
    m->wide_rows = FLYX_MAX_ROWS;
    m->states.kv = {KvSpec{1, 2, 64}};
    // Non-NVFP4 target: bf16 attention + MoE block (so RowNeeds::fp4 is false).
    AttnBlock attn;
    attn.hidden = 512;
    attn.nh = 8;
    attn.nkv = 2;
    attn.hd = 64;
    attn.w_in.w = &dummy_w;
    attn.w_out.w = &dummy_w;
    attn.kv = 0;
    m->blocks.push_back(std::move(attn));
    MoeBlock moe;
    moe.hidden = 512;
    moe.inter = 512;
    moe.n_experts = 8;
    moe.top_k = 2;
    moe.router.w = &dummy_w;
    m->blocks.push_back(std::move(moe));
    if (with_nvfp4_drafter) {
      DFlashLayer dl;
      dl.w_qkv.q = &dummy_q;
      dl.w_o.q = &dummy_q;
      dl.w_gu.q = &dummy_q;
      dl.w_down.q = &dummy_q;
      m->blocks.push_back(std::move(dl));
      DFlashBlock df;
      df.hidden = 512;
      df.nh = 8;
      df.nkv = 2;
      df.hd = 64;
      df.inter = 512;
      df.block = 8;
      df.n_taps = 1;
      df.target_hidden = 512;
      df.first_layer = 2;
      df.n_layers = 1;
      df.fc.q = &dummy_q;
      df.ctx.q = &dummy_q;
      m->blocks.push_back(std::move(df));
    }
    m->need = row_needs(m.get());
    return m;
  };

  // 1. Non-NVFP4 model without NVFP4 drafter: neither fp4 nor fp4_lin; 0 fp4_parts bytes.
  {
    auto m = make_model(false);
    require(!m->need.fp4 && !m->need.fp4_lin, "non-NVFP4 model sets neither fp4 nor fp4_lin");
    const flyx_seq_layout layout{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0};
    flyx_seq_size sz{};
    require(seq_size(m.get(), &layout, &sz) == 0, "dry seq_size (no NVFP4)");
    flyx_seq* seq = nullptr;
    require(seq_new_in(m.get(), &layout, &seq) == 0 && seq, "live seq_new_in (no NVFP4)");
    require(!seq->own.scratch.fp4_parts && seq->own.scratch.fp4_parts_cap == 0,
            "no NVFP4 linears -> zero fp4_parts allocated");
    require(seq->dev_arena_off == seq->dev_arena_cap, "no-NVFP4 arena matches dry size");
    seq_free(seq);
  }

  // 2. Non-NVFP4 target + NVFP4 drafter: fp4 is false, fp4_lin is true; fp4_parts carved inside seq_bytes,
  //    and gemm_fp4_tma(split = 1) dispatches using sc.fp4_parts with 0-ULP bit-identity against split = 0.
  {
    auto m = make_model(true);
    require(!m->need.fp4 && m->need.fp4_lin, "non-NVFP4 target + NVFP4 drafter sets fp4=false, fp4_lin=true");
    const flyx_seq_layout layout{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0};
    flyx_seq_size sz{};
    require(seq_size(m.get(), &layout, &sz) == 0, "dry seq_size (NVFP4 drafter)");
    flyx_seq* seq = nullptr;
    require(seq_new_in(m.get(), &layout, &seq) == 0 && seq, "live seq_new_in (NVFP4 drafter)");
    const Scratch& sc = seq->own.scratch;
    require(sc.fp4_parts_cap == expected_floats && (expected_floats > 0) == (sc.fp4_parts != nullptr),
            "NVFP4 drafter carves exact table fp4_parts capacity");
    require(seq->dev_arena_off == seq->dev_arena_cap, "NVFP4 drafter arena matches dry seq_bytes");
    if (expected_floats > 0) {
      const uintptr_t lo = reinterpret_cast<uintptr_t>(seq->dev_arena);
      const uintptr_t hi = lo + seq->dev_arena_cap;
      const uintptr_t fp = reinterpret_cast<uintptr_t>(sc.fp4_parts);
      const uintptr_t lg = reinterpret_cast<uintptr_t>(seq->logits);
      require(fp >= lo && fp + expected_floats * sizeof(float) <= hi,
              "fp4_parts lies inside seq_bytes device arena");
      require(sc.fp4_parts == seq->cz && (fp >= lg + size_t(16) * m->vocab * sizeof(float) ||
                                          fp + expected_floats * sizeof(float) <= lg),
              "fp4_parts aliases cz+ci cleanly disjoint from logits");
    }
    // 3. Real-sized vocab (202048): cz+ci >= fp4_parts -> 0 extra bytes in seq_bytes vs a table with split_floats=0.
    {
      const int sku_nosplit = gemm_tuning_named("rtx5090");
      require(sku_nosplit >= 0 && gemm_tuning_nvfp4_split_floats(sku_nosplit) == 0,
              "rtx5090 table has zero split_floats");
      auto m_split = make_model(true, sku);
      auto m_nosplit = make_model(true, sku_nosplit);
      m_split->vocab = m_nosplit->vocab = 202048;
      const flyx_seq_layout l_big{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0};
      flyx_seq_size sz_split{}, sz_nosplit{};
      require(seq_size(m_split.get(), &l_big, &sz_split) == 0 && seq_size(m_nosplit.get(), &l_big, &sz_nosplit) == 0,
              "dry seq_size at vocab 202048");
      require(sz_split.device == sz_nosplit.device,
              "fp4_parts adds 0 extra device bytes on real-sized vocab (reuses cz+ci)");
    }
    if (expected_floats > 0 && gemm_fp4_tma_supported()) {
      constexpr int N = 512, K = 512, rows = 12;
      const Fp4Config cfg_whole{128, 8, 1, 8, 4, 128, 8, 3, 0, 0};
      const Fp4Config cfg_split{128, 8, 1, 8, 4, 128, 8, 3, 1, 0};
      const size_t parts = gemm_fp4_tma_split_floats(N, rows, cfg_split);
      require(parts > 0 && parts <= sc.fp4_parts_cap, "test shape fits in carved fp4_parts");
      std::vector<bf16> h_x(size_t(rows) * K);
      std::vector<uint8_t> h_q(size_t(N) * K / 2);
      std::vector<uint8_t> h_s(size_t(N) * K / 16);
      std::vector<float> h_rs(N);
      for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = float_to_bf16(0.25f * float((int(i * 17 % 29) - 14)) / 14.f);
      for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = uint8_t((i * 73 + 19) & 0xff);
      for (size_t i = 0; i < h_s.size(); ++i) h_s[i] = uint8_t(0x38 + (i % 7));
      for (int i = 0; i < N; ++i) h_rs[i] = 0.5f + 0.01f * float(i % 13);
      bf16* d_x = nullptr;
      uint8_t *d_q = nullptr, *d_s = nullptr;
      float *d_rs = nullptr, *d_yw = nullptr, *d_ys = nullptr;
      CK(cudaMalloc(&d_x, h_x.size() * sizeof(bf16)));
      CK(cudaMalloc(&d_q, h_q.size()));
      CK(cudaMalloc(&d_s, h_s.size()));
      CK(cudaMalloc(&d_rs, h_rs.size() * sizeof(float)));
      CK(cudaMalloc(&d_yw, size_t(rows) * N * sizeof(float)));
      CK(cudaMalloc(&d_ys, size_t(rows) * N * sizeof(float)));
      CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(bf16), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_s, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(d_rs, h_rs.data(), h_rs.size() * sizeof(float), cudaMemcpyHostToDevice));
      Launch L{};
      L.st = seq->st;
      L.scratch = &seq->own.scratch;
      L.opt = &m->opt.kernels;
      require(gemm_fp4_tma(d_x, d_q, d_s, d_rs, N, K, d_yw, N, rows, false, cfg_whole, L),
              "gemm_fp4_tma(split=0) launches");
      CK(cudaMemsetAsync(sc.fp4_parts, 0xff, parts * sizeof(float), seq->st));
      require(gemm_fp4_tma(d_x, d_q, d_s, d_rs, N, K, d_ys, N, rows, false, cfg_split, L),
              "gemm_fp4_tma(split=1) launches");
      std::vector<uint32_t> yw(size_t(rows) * N), ys(size_t(rows) * N), pbits(parts);
      CK(cudaMemcpyAsync(yw.data(), d_yw, yw.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, seq->st));
      CK(cudaMemcpyAsync(ys.data(), d_ys, ys.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost, seq->st));
      CK(cudaMemcpyAsync(pbits.data(), sc.fp4_parts, parts * sizeof(uint32_t), cudaMemcpyDeviceToHost, seq->st));
      CK(cudaStreamSynchronize(seq->st));
      require(yw == ys, "NVFP4 drafter split=1 TMA output is 0-ULP bit-identical to whole-tile TMA");
      const bool wrote_parts = std::any_of(pbits.begin(), pbits.end(), [](uint32_t v) { return v != 0xffffffffu; });
      require(wrote_parts, "NVFP4 drafter split=1 TMA wrote partial sums into Scratch::fp4_parts (no silent fallback)");
      cudaFree(d_x);
      cudaFree(d_q);
      cudaFree(d_s);
      cudaFree(d_rs);
      cudaFree(d_yw);
      cudaFree(d_ys);
    }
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
// a session pins is a pinned shortfall (pinned_short).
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
  require(b.kv == -1 && m.states.kv.empty() && supported(&m, b, &why),
          "the widest portable DSpine rank opens (default kv=-1 with empty states.kv)");
  b.dspine.rank += 8;
  require(!supported(&m, b, &why), "a rank beyond portable shared memory is refused");
  b.dspine.rank = 128;

  // supported(DFlashBlock) with populated scaled KvSpec: accepts supported shapes/options and refuses incompatible ones.
  for (const kv_storage::KvFormat fmt : {kv_storage::KvFormat::fp8, kv_storage::KvFormat::nvfp4}) {
    DFlashBlock df;
    df.hidden = df.target_hidden = 64;
    df.nh = 8, df.nkv = 2, df.hd = 128;
    df.n_taps = 1, df.block = 4, df.sel_topk = 4, df.kv = 0, df.window = 0;
    flyx_bmodel m_ok;
    m_ok.hidden = 64;
    m_ok.states.kv.push_back(KvSpec{4, df.nkv, df.hd, fmt, true, 0});
    require(supported(&m_ok, df, &why), "supported: scaled DFlash2 full-context cache accepted");
    df.window = 1024;
    m_ok.states.kv[0].window = 1024;
    require(supported(&m_ok, df, &why), "supported: scaled DFlash2 sliding-window cache accepted with rows_mma");

    BackendOptions cores;
    cores.kernels.rows_mma = false;
    flyx_bmodel m_cores(cores);
    m_cores.hidden = 64;
    m_cores.states.kv.push_back(KvSpec{4, df.nkv, df.hd, fmt, true, 1024});
    require(!supported(&m_cores, df, &why), "supported: scaled DFlash2 sliding-window cache refused without rows_mma");
    df.window = 0;
    m_cores.states.kv[0].window = 0;
    require(supported(&m_cores, df, &why), "supported: scaled DFlash2 full-context GQA shape accepted without rows_mma");
    df.nh = 24;  // G = 12: no grouped_shape
    require(!supported(&m_cores, df, &why), "supported: scaled DFlash2 G=12 refused without rows_mma");
    df.nh = 8;

    BackendOptions per_head;
    per_head.kernels.attention = kAttnPerHead;
    flyx_bmodel m_ph(per_head);
    m_ph.hidden = 64;
    m_ph.states.kv.push_back(KvSpec{4, df.nkv, df.hd, fmt, true, 0});
    require(!supported(&m_ph, df, &why), "supported: scaled DFlash2 cache refused under attention=head");
  }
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

// Drafts pick from a 1-bit copy of a head of whole groups of 128 values and kDraftPickFloats tokens or more, bf16 or
// packed, whatever its width, unless draft_head=full asks for the whole head.
void sign_head_widths() {
  BackendOptions o;
  HeadBlock h;
  h.vocab = 151936;
  for (const bool packed : {false, true}) {
    h.w = packed ? nullptr : reinterpret_cast<bf16*>(uintptr_t(16));  // only the pointers' presence is read
    h.wb.data = packed ? reinterpret_cast<const uint8_t*>(uintptr_t(16)) : nullptr;
    for (const int hidden : {2560, 4096, 5120, 6656, 8192, 16384}) {
      h.hidden = hidden;
      require(want_sign_head(h, o), "a head of any width a multiple of 128 picks from its 1-bit copy");
    }
    h.hidden = 5184;  // 81 groups of 64: not whole groups of 128
    require(!want_sign_head(h, o), "a head of part of a group of 128 reads its whole rows");
  }
  h.hidden = 6656;
  h.vocab = kDraftPickFloats - 1;
  require(!want_sign_head(h, o), "a vocabulary under kDraftPickFloats reads the whole head");
  h.vocab = 151936;
  o.full_draft_head = true;
  require(!want_sign_head(h, o), "draft_head=full reads the whole head");
  o.full_draft_head = false;
  h.w = nullptr;
  h.wb.data = nullptr;
  require(!want_sign_head(h, o), "a head of neither bf16 rows nor packed ones has no 1-bit copy");
}

// An FP8 cache is refused at load where its kernels do not take the attention's shape, head dim 512 (Gemma 4's global
// layers) among them, with the shapes an FP8 cache takes, and to a block with sinks past head dim 64, whose prompt
// passes no kernel takes.
void fp8_cache_shapes() {
  flyx_bmodel m;
  KvSpec k;
  k.nkv = 4;
  k.hd = 512;
  k.fmt = kv_storage::KvFormat::fp8;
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
  // Qwen3-14B's global layers: 40 query heads over 8 KV heads of 128, 5 a KV head, which no grouped kernel has
  a.hd = m.states.kv[0].hd = 128;
  a.nh = 40;
  a.nkv = m.states.kv[0].nkv = 8;
  require(!supported(&m, a, &why) && why.find("an FP8 KV cache needs") != std::string::npos &&
              why.find("5 (40 over 8) at head dim 128") != std::string::npos,
          ("an FP8 cache of 5 query heads a KV head is refused, naming the block's shape: " + why).c_str());
  // sinks (gpt-oss's): at head dim 128 refused (binary16 caches: the default K/V's), at 64 taken (k_flash_prefill's)
  float sink = 0.f;
  a.sinks = &sink;
  a.nh = 32;
  require(!supported(&m, a, &why) && why.find("with sinks") != std::string::npos &&
              why.find("head dim 128") != std::string::npos,
          ("an FP8 cache of a block with sinks at head dim 128 is refused: " + why).c_str());
  a.hd = m.states.kv[0].hd = 64;
  require(supported(&m, a, &why), "an FP8 cache of a block with sinks at head dim 64 (gpt-oss's)");
}

// A target attention block of 5 query heads a KV head at head dim 128 (Qwen3-14B's), which the FP8 kernels lack: open
// refuses its cache in FP8 (kv_fp8=1: an explicit --kv fp8), naming the shape, and opens it in binary16 (kv_fp8=0:
// what the default K/V takes there, core/exec/engine.cpp load_unified).
void target_kv_fp8_unsupported_shape() {
  const flyx_backend_api* api = flyx_backend_get_api();
  constexpr int H = 64, HD = 128, NH = 40, NKV = 8;
  std::vector<uint16_t> w_q(size_t(NH * HD) * H, 0x3C00u);
  std::vector<uint16_t> w_kv(size_t(NKV * HD) * H, 0x3C00u);
  std::vector<uint16_t> w_o(size_t(H) * (NH * HD), 0x3C00u);
  flyx_tensor_view views[3]{};
  views[0].name = "q", views[0].dtype = FLYX_DT_BF16, views[0].ndim = 2;
  views[0].shape[0] = NH * HD, views[0].shape[1] = H, views[0].data = w_q.data(), views[0].nbytes = w_q.size() * 2;
  views[1].name = "kv", views[1].dtype = FLYX_DT_BF16, views[1].ndim = 2;
  views[1].shape[0] = NKV * HD, views[1].shape[1] = H, views[1].data = w_kv.data(), views[1].nbytes = w_kv.size() * 2;
  views[2].name = "o", views[2].dtype = FLYX_DT_BF16, views[2].ndim = 2;
  views[2].shape[0] = H, views[2].shape[1] = NH * HD, views[2].data = w_o.data(), views[2].nbytes = w_o.size() * 2;
  flyx_weight weights[3] = {{&views[0]}, {&views[1]}, {&views[2]}};
  flyx_state st{};
  st.kind = FLYX_STATE_KV, st.layers = 1, st.n_kv = NKV, st.head_dim = HD, st.draft = 0;
  flyx_block blk{};
  blk.kind = FLYX_BLOCK_ATTN;
  blk.attn.hidden = H, blk.attn.n_heads = NH, blk.attn.n_kv = NKV, blk.attn.head_dim = HD;
  blk.attn.theta = 10000.0, blk.attn.body_only = 1;
  blk.attn.q = 0, blk.attn.k = 1, blk.attn.v = 1, blk.attn.o = 2;
  blk.attn.q_norm.w = blk.attn.k_norm.w = blk.attn.norm.w = blk.attn.post_norm.w = -1;
  blk.attn.q_b = blk.attn.k_b = blk.attn.v_b = blk.attn.o_b = blk.attn.sinks = -1;
  blk.attn.kv = 0;
  flyx_model_desc desc{};
  desc.hidden = H, desc.vocab = 64, desc.weights = weights, desc.n_weights = 3;
  desc.blocks = &blk, desc.n_blocks = 1, desc.states = &st, desc.n_states = 1;
  flyx_open_options opts{};
  opts.max_ctx = 64;

  opts.kv_format = 1;
  flyx_bmodel* bm = nullptr;
  const int refused = api->open(&desc, &opts, &bm);
  const std::string why = refused != 0 && api->last_error() ? api->last_error() : "";
  require(refused == -1 && bm == nullptr && why.find("an FP8 KV cache needs") != std::string::npos &&
              why.find("5 (40 over 8) at head dim 128") != std::string::npos,
          ("a target attention block of 5 query heads a KV head refuses kv_fp8=1 plainly (-1), naming its shape: " +
           why)
              .c_str());
  if (bm) api->close(bm);

  opts.kv_format = 0;
  bm = nullptr;
  require(api->open(&desc, &opts, &bm) == 0 && bm != nullptr,
          "the same target attention block opens under kv_fp8=0 (the default K/V's binary16)");
  if (bm) {
    require(bm->states.kv.size() == 1 && !bm->states.kv[0].scaled() && !bm->states.kv[0].draft,
            "its target K/V cache is binary16");
    api->close(bm);
  }
}

// A draft attention block whose shape FP8 causal kernels reject (e.g. 12 query heads per KV head on an MTP layer
// beside QSA target layers) keeps its draft K/V cache in binary16 under kv_fp8=1 instead of refusing open(), while
// a non-draft target attention block of the same unsupported shape still refuses loudly.
void draft_kv_fp8_unsupported_falls_back_to_kv16() {
  const flyx_backend_api* api = flyx_backend_get_api();
  constexpr int H = 64, HD = 64, NH = 12, NKV = 1;
  std::vector<uint16_t> w_q(size_t(NH * HD) * H, 0x3C00u);
  std::vector<uint16_t> w_kv(size_t(NKV * HD) * H, 0x3C00u);
  std::vector<uint16_t> w_o(size_t(H) * (NH * HD), 0x3C00u);
  flyx_tensor_view views[3]{};
  views[0].name = "q", views[0].dtype = FLYX_DT_BF16, views[0].ndim = 2;
  views[0].shape[0] = NH * HD, views[0].shape[1] = H, views[0].data = w_q.data(), views[0].nbytes = w_q.size() * 2;
  views[1].name = "kv", views[1].dtype = FLYX_DT_BF16, views[1].ndim = 2;
  views[1].shape[0] = NKV * HD, views[1].shape[1] = H, views[1].data = w_kv.data(), views[1].nbytes = w_kv.size() * 2;
  views[2].name = "o", views[2].dtype = FLYX_DT_BF16, views[2].ndim = 2;
  views[2].shape[0] = H, views[2].shape[1] = NH * HD, views[2].data = w_o.data(), views[2].nbytes = w_o.size() * 2;
  flyx_weight weights[3] = {{&views[0]}, {&views[1]}, {&views[2]}};
  flyx_state st{};
  st.kind = FLYX_STATE_KV, st.layers = 1, st.n_kv = NKV, st.head_dim = HD, st.draft = 1;
  flyx_block blk{};
  blk.kind = FLYX_BLOCK_ATTN;
  blk.attn.hidden = H, blk.attn.n_heads = NH, blk.attn.n_kv = NKV, blk.attn.head_dim = HD;
  blk.attn.theta = 10000.0, blk.attn.body_only = 1;
  blk.attn.q = 0, blk.attn.k = 1, blk.attn.v = 1, blk.attn.o = 2;
  blk.attn.q_norm.w = blk.attn.k_norm.w = blk.attn.norm.w = blk.attn.post_norm.w = -1;
  blk.attn.q_b = blk.attn.k_b = blk.attn.v_b = blk.attn.o_b = blk.attn.sinks = -1;
  blk.attn.kv = 0;
  flyx_model_desc desc{};
  desc.hidden = H, desc.vocab = 64, desc.weights = weights, desc.n_weights = 3;
  desc.blocks = &blk, desc.n_blocks = 1, desc.states = &st, desc.n_states = 1;
  flyx_open_options opts{};
  opts.max_ctx = 64;
  opts.kv_format = 1;

  flyx_bmodel* bm = nullptr;
  require(api->open(&desc, &opts, &bm) == 0 && bm != nullptr,
          "a draft attention block of 12 query heads per KV head opens under kv_fp8=1 by keeping its draft cache binary16");
  require(bm->states.kv.size() == 1 && !bm->states.kv[0].scaled() && bm->states.kv[0].draft,
          "unsupported draft K/V cache stays binary16");
  api->close(bm);

  st.draft = 0;
  bm = nullptr;
  require(api->open(&desc, &opts, &bm) != 0 && bm == nullptr &&
              std::string(api->last_error()).find("an FP8 KV cache needs") != std::string::npos,
          "a non-draft target attention block of 12 query heads per KV head still refuses kv_fp8=1");
}

// NVFP4 K/V rules (Phase 1 standard attention + Phase 2 QSA): standard attention shapes accepted, QSA accepted for
// any GQA ratio with qsa_host_store=auto|exact (refusing non-exact host stores), unsupported standard shapes / HD=512
// / RelAttn / attention=head refused with explicit messages; qsa_host_bytes_per_position sizes QSA NVFP4 exact host
// storage and refuses non-exact qsa_host_store; bind_states keeps windows and block/DSpark/EAGLE-4 drafters binary16
// while MTP follows target format unless draft_kv16 is set.
void nvfp4_cache_shapes_and_refusals() {
  {
    flyx_bmodel m;
    KvSpec k;
    k.nkv = 4;
    k.hd = 512;
    k.fmt = kv_storage::KvFormat::nvfp4;
    m.states.kv = {k};
    AttnBlock a;
    a.hd = 512;
    a.rot = 128;
    a.nh = 16;
    a.nkv = 4;
    a.kv = 0;
    std::string why;
    require(!supported(&m, a, &why) && why.find("an NVFP4 KV cache needs") != std::string::npos,
            ("NVFP4 at head dim 512 is refused: " + why).c_str());
    a.hd = m.states.kv[0].hd = 256;
    a.rot = 64;
    require(supported(&m, a, &why), "NVFP4 at head dim 256, 4 query heads per KV head");
    a.hd = m.states.kv[0].hd = 128;
    a.nh = 40;
    a.nkv = m.states.kv[0].nkv = 8;
    require(!supported(&m, a, &why) && why.find("an NVFP4 KV cache needs") != std::string::npos &&
                why.find("5 (40 over 8) at head dim 128") != std::string::npos,
            ("NVFP4 with 5 query heads per KV head is refused: " + why).c_str());
    // Phase 2 QSA: accepted for G=8 (Qwen4-35B-A3B) and G=12 (Flash-Next) under qsa_host_store=auto|exact.
    a.hd = m.states.kv[0].hd = 256;
    a.nh = 16;
    a.nkv = m.states.kv[0].nkv = 2;
    a.index_state = 0;
    a.scale = 1.f / std::sqrt(256.f);
    require(supported(&m, a, &why), ("NVFP4 on QSA G=8 with auto host store accepted: " + why).c_str());
    a.nh = 12;
    a.nkv = m.states.kv[0].nkv = 1;
    require(supported(&m, a, &why), ("NVFP4 on QSA G=12 with auto host store accepted: " + why).c_str());
    {
      BackendOptions ex_opt;
      ex_opt.qsa_host_store = kQsaStoreExact;
      flyx_bmodel mex(ex_opt);
      mex.states.kv = {m.states.kv[0]};
      require(supported(&mex, a, &why), ("NVFP4 on QSA with exact host store accepted: " + why).c_str());
    }
    for (int bad_store : {kQsaStoreQ4_0, kQsaStoreK8V4}) {
      BackendOptions bad_opt;
      bad_opt.qsa_host_store = bad_store;
      flyx_bmodel mbad(bad_opt);
      mbad.states.kv = {m.states.kv[0]};
      require(!supported(&mbad, a, &why) &&
                  why.find("qsa_host_store other than auto/exact is not supported with --kv nvfp4") !=
                      std::string::npos,
              ("NVFP4 on QSA refuses non-exact qsa_host_store=" + std::to_string(bad_store) + ": " + why).c_str());
    }
    RelAttnBlock r;
    r.hd = 128;
    r.nh = 16;
    r.nkv = 2;
    r.d_rel = 16;
    r.conv = 4;
    r.kv = 0;
    require(!supported(&m, r, &why) &&
                why.find("Inkling-2's relative attention reads FP8 or binary16 K/V") != std::string::npos,
            ("NVFP4 on RelAttn is refused: " + why).c_str());
    BackendOptions head_opt;
    head_opt.kernels.attention = kAttnPerHead;
    flyx_bmodel mh(head_opt);
    mh.states.kv = {m.states.kv[0]};
    a.index_state = -1;
    a.nh = 16;
    a.nkv = mh.states.kv[0].nkv = 2;
    require(!supported(&mh, a, &why) &&
                why.find("attention=head reads binary16 K/V caches only") != std::string::npos,
            ("NVFP4 with attention=head is refused: " + why).c_str());
  }
  // qsa_host_bytes_per_position under NVFP4: Qwen4-35B-A3B's 10 QSA layers (nkv=2, hd=256) take
  // 10 * (2 * align16(2*256/2 + 2*256/16) + 2 * 2 * 4) = 10 * (2 * 288 + 16) = 5,920 B/pos; non-exact refused.
  {
    const flyx_backend_api* api = flyx_backend_get_api();
    constexpr int kLayers = 10;
    flyx_state states[kLayers]{};
    flyx_block blks[kLayers]{};
    for (int i = 0; i < kLayers; ++i) {
      states[i].kind = FLYX_STATE_KV;
      states[i].layers = 1;
      states[i].n_kv = 2;
      states[i].head_dim = 256;
      blks[i].kind = FLYX_BLOCK_ATTN;
      blks[i].attn.kv = i;
      blks[i].attn.n_heads = 16;
      blks[i].attn.n_kv = 2;
      blks[i].attn.head_dim = 256;
      blks[i].attn.has_indexer = 1;
      blks[i].attn.group_size = 4;
      blks[i].attn.token_budget = 2048;
    }
    flyx_model_desc d{};
    d.states = states, d.n_states = kLayers, d.blocks = blks, d.n_blocks = kLayers;
    flyx_open_options oo{};
    oo.kv_format = int32_t(kv_storage::KvFormat::nvfp4);
    uint64_t bytes_auto = 0, bytes_exact = 0, bytes_fp8 = 0;
    oo.options = "qsa_host=1,qsa_host_store=auto";
    require(api->qsa_host_bytes_per_position(&d, &oo, &bytes_auto) == 0 && bytes_auto == 5920,
            ("NVFP4 QSA host bytes/pos (auto): got " + std::to_string(bytes_auto)).c_str());
    oo.options = "qsa_host=1,qsa_host_store=exact";
    require(api->qsa_host_bytes_per_position(&d, &oo, &bytes_exact) == 0 && bytes_exact == 5920,
            ("NVFP4 QSA host bytes/pos (exact): got " + std::to_string(bytes_exact)).c_str());
    oo.kv_format = int32_t(kv_storage::KvFormat::fp8);
    oo.options = "qsa_host=1,qsa_host_store=auto";
    require(api->qsa_host_bytes_per_position(&d, &oo, &bytes_fp8) == 0 && bytes_fp8 == 10400,
            ("FP8 QSA host bytes/pos (auto): got " + std::to_string(bytes_fp8)).c_str());
    oo.kv_format = int32_t(kv_storage::KvFormat::nvfp4);
    for (const char* bad : {"qsa_host=1,qsa_host_store=q4_0", "qsa_host=1,qsa_host_store=k8v4"}) {
      oo.options = bad;
      uint64_t dummy = 0;
      require(api->qsa_host_bytes_per_position(&d, &oo, &dummy) != 0 &&
                  std::string(api->last_error())
                          .find("qsa_host_store other than auto/exact is not supported with --kv nvfp4") !=
                      std::string::npos,
              (std::string("NVFP4 qsa_host_bytes_per_position refuses ") + bad + ": " + api->last_error()).c_str());
    }
  }
  // bind_states: target global, multi-layer DFlash2 / DSpine, and MTP follow FP8 / NVFP4 when supported (unless
  // draft_kv16), while EAGLE-4, DSpark, unsupported shapes, and incompatible options fall back to binary16.
  {
    flyx_state states[6]{};
    // 0: target global
    states[0].kind = FLYX_STATE_KV, states[0].layers = 1, states[0].n_kv = 2, states[0].head_dim = 128, states[0].draft = 0;
    // 1: multi-layer DFlash2 drafter (full context)
    states[1].kind = FLYX_STATE_KV, states[1].layers = 4, states[1].n_kv = 2, states[1].head_dim = 128, states[1].draft = 1;
    // 2: EAGLE-4 drafter
    states[2].kind = FLYX_STATE_KV, states[2].layers = 1, states[2].n_kv = 2, states[2].head_dim = 128, states[2].draft = 1;
    // 3: MTP draft layer
    states[3].kind = FLYX_STATE_KV, states[3].layers = 1, states[3].n_kv = 2, states[3].head_dim = 128, states[3].draft = 1;
    // 4: multi-layer DSpine drafter
    states[4].kind = FLYX_STATE_KV, states[4].layers = 3, states[4].n_kv = 2, states[4].head_dim = 64, states[4].draft = 1;
    // 5: DSpark layer
    states[5].kind = FLYX_STATE_KV, states[5].layers = 1, states[5].n_kv = 2, states[5].head_dim = 128, states[5].draft = 1;

    flyx_block blks[5]{};
    blks[0].kind = FLYX_BLOCK_DFLASH2, blks[0].dflash2.kv = 1, blks[0].dflash2.n_heads = 16, blks[0].dflash2.n_kv = 2,
    blks[0].dflash2.head_dim = 128, blks[0].dflash2.window = 0;
    blks[1].kind = FLYX_BLOCK_EAGLE4, blks[1].eagle4.kv = 2;
    blks[2].kind = FLYX_BLOCK_ATTN, blks[2].attn.kv = 3, blks[2].attn.n_heads = 16, blks[2].attn.n_kv = 2,
    blks[2].attn.head_dim = 128;
    blks[3].kind = FLYX_BLOCK_DSPINE, blks[3].dspine.kv = 4, blks[3].dspine.n_heads = 8, blks[3].dspine.n_kv = 2,
    blks[3].dspine.head_dim = 64, blks[3].dspine.window = 0;
    blks[4].kind = FLYX_BLOCK_DSPARK_LAYER, blks[4].dspark_layer.kv = 5;
    flyx_model_desc d{};
    d.states = states, d.n_states = 6, d.blocks = blks, d.n_blocks = 5;

    for (const kv_storage::KvFormat fmt : {kv_storage::KvFormat::fp8, kv_storage::KvFormat::nvfp4}) {
      flyx_bmodel m;
      m.kv_format = fmt;
      bind_states(&m, d);
      require(m.states.kv.size() == 6 && m.states.kv[0].fmt == fmt && m.states.kv[1].fmt == fmt &&
                  !m.states.kv[2].scaled() && m.states.kv[3].fmt == fmt && m.states.kv[4].fmt == fmt &&
                  !m.states.kv[5].scaled(),
              "bind_states: target, stacked DFlash2/DSpine & MTP take scaled KV while EAGLE-4/DSpark stay binary16");

      BackendOptions d16;
      d16.draft_kv16 = true;
      flyx_bmodel m16(d16);
      m16.kv_format = fmt;
      bind_states(&m16, d);
      require(m16.states.kv[0].fmt == fmt && !m16.states.kv[1].scaled() && !m16.states.kv[3].scaled() &&
                  !m16.states.kv[4].scaled(),
              "bind_states: draft_kv16 keeps stacked DFlash2/DSpine and MTP binary16");

      BackendOptions per_head;
      per_head.kernels.attention = kAttnPerHead;
      flyx_bmodel mph(per_head);
      mph.kv_format = fmt;
      bind_states(&mph, d);
      require(!mph.states.kv[1].scaled() && !mph.states.kv[4].scaled(),
              "bind_states: attention=head falls back stacked DFlash2/DSpine to binary16");
    }

    // Sliding-window DFlash2 and a DSpine of G=12, which has no grouped kernel: scaled with rows_mma=true, binary16
    // with rows_mma=false.
    blks[0].dflash2.window = 1024;
    blks[3].dspine.n_heads = 24, blks[3].dspine.n_kv = 2, blks[3].dspine.head_dim = 128;  // G = 12 (no grouped_shape)
    states[4].head_dim = 128;
    for (const kv_storage::KvFormat fmt : {kv_storage::KvFormat::fp8, kv_storage::KvFormat::nvfp4}) {
      flyx_bmodel m_mma;
      m_mma.kv_format = fmt;
      bind_states(&m_mma, d);
      require(m_mma.states.kv[1].fmt == fmt && m_mma.states.kv[4].fmt == fmt,
              "bind_states: sliding-window DFlash2 and G=12 DSpine take scaled KV when rows_mma is enabled");

      BackendOptions cores;
      cores.kernels.rows_mma = false;
      flyx_bmodel m_cores(cores);
      m_cores.kv_format = fmt;
      bind_states(&m_cores, d);
      require(!m_cores.states.kv[1].scaled() && !m_cores.states.kv[4].scaled(),
              "bind_states: sliding-window DFlash2 and G=12 DSpine fall back to binary16 when rows_mma is off");
    }

    // Unsupported head_dim=512 DFlash2 falls back to binary16.
    blks[0].dflash2.window = 0;
    blks[0].dflash2.head_dim = 512;
    states[1].head_dim = 512;
    flyx_bmodel m512;
    m512.kv_format = kv_storage::KvFormat::nvfp4;
    bind_states(&m512, d);
    require(!m512.states.kv[1].scaled(), "bind_states: head_dim=512 DFlash2 falls back to binary16");
  }
}

// Opens a description as a model's file gives it, with the backend's `options`: "" where it opens (then closed), else
// the backend's error (a refusal gives no model back).
std::string open_refusal(const flyx_model_desc& desc, const char* options = nullptr) {
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_open_options opts{};
  opts.options = options;
  flyx_bmodel* bm = nullptr;
  const int rc = api->open(&desc, &opts, &bm);
  if (rc == 0) {
    api->close(bm);
    return "";
  }
  if (bm) return "(refused, yet a model given back)";
  const char* error = api->last_error();
  return error && *error ? error : "(refused without a message)";
}

// Whether `error` refuses a tiny model's shape as one a release build has no kernels for (never in a build with the
// tuning candidates).
bool left_out(const std::string& error) {
  return *more_shapes() && error.find(more_shapes()) != std::string::npos;
}

// one_block.h's RuleCases held to the rules both backends share (keeps_mode_rules) and to open: a refusal in the
// rules' words is open's too, before any device work; a case cpu_ref opens, or refuses in words of its own (rules
// false), the rules take, and open opens it where `opens` (WideResidual and DsaModel, which this backend runs whole).
template <class Model>
void expect_refusals(const std::vector<::flyx::test::RuleCase<Model>>& cases, bool opens) {
  for (const ::flyx::test::RuleCase<Model>& c : cases) {
    Model model;
    c.set(model);
    std::string why = "unset";
    const bool passes = keeps_mode_rules(model.desc, &why);
    const bool refused = c.rules && !c.refusal.empty();
    if (refused) {
      require(!passes && why == c.refusal, (std::string(c.what) + ": the rules refuse it (" + why + ")").c_str());
    } else {
      require(passes && why.empty(), (std::string(c.what) + ": the rules take it (" + why + ")").c_str());
      if (!opens || !c.refusal.empty()) continue;
    }
    const std::string error = open_refusal(model.desc);
    if (!refused && left_out(error)) continue;
    require(error == (refused ? c.refusal : ""),
            (std::string(c.what) + (refused ? ": open refuses it (" : ": opens (") + error + ")").c_str());
  }
}

// NemoChonk's modes and fields (backends/common/abi_checks.h).  Their rules take blocks built zeroed of each kind
// they extend (HC, GDN, attention, MLP, MoE and MTP: tests/common/one_block.h ExtendedKinds, which
// cpu_ref opens), and open refuses a description that breaks one before any device work, in the words cpu_ref refuses
// it with (tests/backends/cpu_ref/open_test.cpp; below, wide_residual_rules, gated_delta_product_open, dsa_rules), and
// one of this backend's alone (latent squared-ReLU experts in GGML blocks on 8-bit inputs) in its own.
// Whole models of those kinds open here and in the GPU golden tests (draft_kv_fp8_unsupported_falls_back_to_kv16,
// qwen4exp_cuda).
void mode_rules_refused() {
  using ::flyx::test::ExtendedKinds;
  {
    const ExtendedKinds zeroed;
    std::string why = "unset";
    require(keeps_mode_rules(zeroed.desc, &why) && why.empty(),
            "the rules take zeroed HC, GDN, attention, MLP, MoE and MTP blocks, their states and weights");
    // An MTP layer over an MoE without hyper-connections names no new field (drafter_oom_names_drafter opens one)
    ExtendedKinds moe_mtp;
    moe_mtp.blocks[ExtendedKinds::kMtp].mtp.mlp = ExtendedKinds::kMoe;
    require(keeps_mode_rules(moe_mtp.desc, &why) && why.empty(),
            "the rules take an MTP layer over an MoE without hyper-connections");
  }
  // Two rules broken together, refused for the first in cpu_ref's order (one_block.h rule_order_cases); an MTP layer's
  // MoE without hyper-connections and its side rows (abi_checks.h mtp_rule, mtp_cases); NemoChonk's FFN rules on
  // cpu_ref's description of its FFN blocks (FLYX_ACT_F32's, a squared-ReLU MLP's and experts', latent experts', side
  // rows' and the bias on the logits': tests/common/latent_experts.h), each broken alone.  An MLP beside experts on the
  // hidden rows without its norm after down, which cpu_ref words its own way, is bind's moe(), past the rules.
  expect_refusals(::flyx::test::rule_order_cases(), false);
  expect_refusals(::flyx::test::mtp_cases(), false);
  expect_refusals(::flyx::test::latent_experts_cases(), false);
  // This backend's own rule past them (bind.cpp relu2_block_inputs_rule; cpu_ref takes every input): latent
  // squared-ReLU experts in GGML blocks other than NVFP4 on 8-bit inputs alone, after the experts' own rules;
  // squared-ReLU experts on the hidden rows (Nemotron-H's) on every input.
  using M = ::flyx::test::LatentExperts;
  namespace ac = ::flyx::backends::abi_checks;
  // block `b`'s experts in GGML blocks of `dtype` (the rule reads the type alone, not the shapes), of inputs
  // `activations`
  static constexpr auto relu2_blocks = [](M& m, int b, int32_t dtype, int32_t activations) {
    const flyx_moe_block& e = m.blocks[size_t(b)].moe;
    for (const int w : {e.gate_up, e.down}) {
      m.views[size_t(w)].dtype = dtype;
      m.weights[size_t(w)].activations = activations;
    }
  };
  const std::string inputs = ac::block_refusal(
      FLYX_BLOCK_MOE, M::kMoe,
      "latent RELU2 experts in GGML blocks with inputs other than 8-bit ones (--activations q8), which this backend "
      "runs them on alone");
  const std::vector<::flyx::test::RuleCase<M>> own = {
      {"latent squared-ReLU experts in Q8_0 blocks of 8-bit inputs",
       [](M& m) { relu2_blocks(m, M::kMoe, FLYX_DT_GGML_Q8_0, FLYX_ACT_Q8); }, ""},
      {"latent squared-ReLU experts in MXFP4 blocks of exact's binary16 inputs",
       [](M& m) { relu2_blocks(m, M::kMoe, FLYX_DT_GGML_MXFP4, FLYX_ACT_FORMAT); }, inputs},
      {"latent squared-ReLU experts in MXFP4 blocks of bf16 inputs",
       [](M& m) { relu2_blocks(m, M::kMoe, FLYX_DT_GGML_MXFP4, FLYX_ACT_BF16); }, inputs},
      {"latent squared-ReLU experts in MXFP4 blocks of MXFP8 inputs in passes, 8-bit ones in rounds",
       [](M& m) { relu2_blocks(m, M::kMoe, FLYX_DT_GGML_MXFP4, FLYX_ACT_MXFP8_Q8); }, inputs},
      {"latent squared-ReLU experts in NVFP4 blocks of their own inputs",
       [](M& m) { relu2_blocks(m, M::kMoe, FLYX_DT_GGML_NVFP4, FLYX_ACT_FORMAT); }, ""},
      {"float latent squared-ReLU experts of their own inputs",
       [](M& m) { relu2_blocks(m, M::kMoe, FLYX_DT_BF16, FLYX_ACT_FORMAT); }, ""},
      {"squared-ReLU experts on the hidden rows in MXFP4 blocks of exact's binary16 inputs",
       [](M& m) { relu2_blocks(m, M::kWide, FLYX_DT_GGML_MXFP4, FLYX_ACT_FORMAT); }, ""},
      {"squared-ReLU experts on the hidden rows in MXFP4 blocks of bf16 inputs",
       [](M& m) { relu2_blocks(m, M::kWide, FLYX_DT_GGML_MXFP4, FLYX_ACT_BF16); }, ""},
      {"latent squared-ReLU experts of a limit below 0 in MXFP4 blocks of bf16 inputs: the experts' own rules first",
       [](M& m) {
         relu2_blocks(m, M::kMoe, FLYX_DT_GGML_MXFP4, FLYX_ACT_BF16);
         m.blocks[M::kMoe].moe.act_limit = -16.f;
       },
       ac::block_refusal(FLYX_BLOCK_MOE, M::kMoe, ac::kRelu2Limit)},
  };
  expect_refusals(own, false);
}

// HC READ and WRITE (flyx_hc_block), which this backend runs: the wide residual of
// tests/common/one_block.h (float32 and bf16 retentions, a head READ without a norm) opens, and each rule
// broken alone is refused at open, before any device work, in backends/common/abi_checks.h's words, as cpu_ref
// refuses it (hc_rule_cases; "" where the rules leave the change alone and the model opens).
void wide_residual_rules() {
  using ::flyx::test::WideResidual;
  {
    const WideResidual wide;
    std::string why = "unset";
    require(keeps_mode_rules(wide.desc, &why) && why.empty(),
            ("the rules take a wide residual of HC READ and WRITE (" + why + ")").c_str());
    const std::string error = open_refusal(wide.desc);
    require(error.empty(), ("a wide residual of HC READ and WRITE opens (" + error + ")").c_str());
    // No stack shares its rounds of several sequences (regions/batch_hc.cpp hc_model): each runs its own.
    const flyx_backend_api* api = flyx_backend_get_api();
    flyx_open_options opts{};
    flyx_bmodel* bm = nullptr;
    require(api->open(&wide.desc, &opts, &bm) == 0 && bm->need.hc_streams > 0 && !shared_stack(bm),
            "a wide residual of HC READ and WRITE: no shared round");
    api->close(bm);
  }
  expect_refusals(::flyx::test::hc_rule_cases(), true);
}

// bind_skeleton's FLYX_NODE_RES_MIX vectors (vec_weights) leave alone what a block binds itself (block_owned_weights):
// every weight an HC READ or WRITE reads, its side read's included, and an MTP layer's side norm, so none
// is held twice (once in its layer's object, once resident apart).
void owned_weights_of_side_reads() {
  using ::flyx::test::ExtendedKinds;
  using ::flyx::test::WideResidual;
  WideResidual wide;
  flyx_hc_block& read = wide.blocks[WideResidual::kRead1].hc;
  flyx_hc_block& other = wide.blocks[WideResidual::kRead2].hc;
  read.has_side = 1;
  read.side_weights = other.weights;  // [streams], read by the other READ too
  read.side_norm = other.norm;        // a [hidden] vector the side read alone reads
  other.norm.w = -1;
  const std::vector<char> owned = block_owned_weights(wide.desc);
  require(owned[size_t(read.side_norm.w)] == 1, "an HC READ's side norm is its layer's, not a res-mix vector");
  bool all = true;
  for (const flyx_block& b : wide.blocks)
    if (b.kind == FLYX_BLOCK_HC && (b.hc.phase == FLYX_HC_READ || b.hc.phase == FLYX_HC_WRITE))
      for (int w : {b.hc.weights, b.hc.retain, b.hc.norm.w, b.hc.side_weights})
        all = all && (w < 0 || owned[size_t(w)] == 1);
  require(all, "every HC READ's and WRITE's weights, retentions and norms are their layer's");
  ExtendedKinds ext;
  flyx_mtp_block& mtp = ext.blocks[ExtendedKinds::kMtp].mtp;
  const int side = ext.blocks[ExtendedKinds::kMlp].mlp.gate;  // a weight no block's own fields mark
  mtp.side_norm.w = side;
  require(block_owned_weights(ext.desc)[size_t(side)] == 0, "an MTP layer's side norm without has_side: not read");
  mtp.has_side = 1;
  require(block_owned_weights(ext.desc)[size_t(side)] == 1, "an MTP layer's side norm is the layer's");
}

// The gated delta product, which this backend runs: one_block.h's GatedDeltaProduct (two blocks of 3
// updates, q, k and v apart, the decay floor -20, the gate before a norm per value head), and the same of 1 and 0
// updates, keep the rules and open, each state's GdnDims with its updates and its blocks' floor; each of its rules
// broken alone (gdp_rule_cases) is refused before any device work in backends/common/abi_checks.h's words, as cpu_ref
// refuses it (tests/backends/cpu_ref/open_test.cpp).
void gated_delta_product_open() {
  using ::flyx::test::GatedDeltaProduct;
  const flyx_backend_api* api = flyx_backend_get_api();
  for (const int updates : {3, 1, 0}) {
    const GatedDeltaProduct model(updates);
    const std::string tag = "a gated delta product of " + std::to_string(updates) + " updates";
    std::string why;
    require(keeps_mode_rules(model.desc, &why) && why.empty(),
            (tag + ": the rules take it (" + why + ")").c_str());
    flyx_open_options opts{};
    flyx_bmodel* bm = nullptr;
    const int rc = api->open(&model.desc, &opts, &bm);
    const std::string error = rc != 0 && api->last_error() ? api->last_error() : "";
    require(rc == 0 && bm, (tag + ": opens (" + error + ")").c_str());
    if (rc != 0) continue;
    bool dims = bm->states.gdn.size() == 2;
    for (size_t i = 0; dims && i < bm->states.gdn.size(); ++i) {
      const GdnDims& g = bm->states.gdn[i];
      dims = g.updates == std::max(updates, 1) && g.g_min == -20.f &&
             g.C() == flyx_gdn_state_channels(&model.states[i]) && g.C() == flyx_gdn_channels(&model.blocks[i].gdn);
    }
    require(dims, (tag + ": each state's dims carry the updates, the floor and the channels").c_str());
    api->close(bm);
  }
  expect_refusals(::flyx::test::gdp_rule_cases(), true);
}

// DSA's open rules (backend_abi.h flyx_attn_block): NemoChonk's attention at test sizes (one_block.h's
// DsaModel) opens, with index keys of 16 and of 32 bits, and each rule broken alone is refused by name before any
// device work, in the words cpu_ref refuses it with (abi_checks.h, open_test.cpp); QSA beside DSA's fields opens.
void dsa_rules() {
  expect_refusals(::flyx::test::dsa_cases(), true);
  ::flyx::test::DsaModel qsa;
  qsa.attn().index_mode = FLYX_INDEX_QSA;
  qsa.attn().index_key_bits = 8;
  qsa.attn().index_w = -1;
  qsa.attn().index_q_in = qsa.attn().index_k_out = flyx_vnorm{};
  qsa.attn().index_q_norm.w = qsa.attn().index_k_norm.w = qsa.index_norm;  // (QSA's own, which its layer reads)
  const std::string error = open_refusal(qsa.desc);
  require(error.empty() || left_out(error), ("QSA beside DSA's fields, unread: opens (" + error + ")").c_str());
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

// An attention block with a norm after o (Gemma's / Muse Glimmer's) takes adapters (applied to h before norm_add),
// while a body (body_only: its normed output is added to the residual, which a body writes) is still refused at load.
void post_norm_adapters() {
  flyx_bmodel m;
  m.states.kv = {KvSpec{}};
  AttnBlock a;
  a.hidden = a.hd = 64;
  a.nh = a.nkv = 1;
  a.kv = 0;
  a.lora.rank[0] = a.lora.in_rank = a.lora.max_rank = 8;
  std::string why;
  require(supported(&m, a, &why), "an attention block's adapters without a norm after o");
  a.post_norm.w = reinterpret_cast<float*>(uintptr_t(16));  // only the pointer's presence is read
  require(supported(&m, a, &why), "adapters on an attention block with a norm after o are accepted");
  a.lora = {};
  require(supported(&m, a, &why), "a norm after o without adapters");
  a.body_only = true;
  require(!supported(&m, a, &why) && why.find("an attention body (body_only)") != std::string::npos,
          "an attention body with a norm after o is refused");
  a.post_norm.w = nullptr;
  require(supported(&m, a, &why), "an attention body without a norm after o");
}

// Per-linear variable-rank LoRA metadata (shape_adapters) and CUDA row_needs sizing parity with core/interfaces
// (adapter_sizing + op_sizing): mixed ranks, non-multiples of 8, rank-0 skipped linears, output-only blocks, and
// negative-rank refusal — all on the host without a GPU.
void variable_rank_adapters_sizing() {
  namespace as = flyx::interfaces::adapter_sizing;
  auto as_sized = [](const Adapters& a, const flyx_lora* l, int n) {
    as::BlockLinears x;
    for (int i = 0; i < n; ++i) x.add(l[i], 0, 0);
    const as::UploadedRanks r = as::uploaded_ranks(flyx_model_desc{}, x);
    return a.in_rank == r.in && a.out_rank == r.out && a.max_rank == r.max;
  };
  using flyx::interfaces::op_sizing::lora_down_part_floats;

  auto mk = [](int r, float s) { return flyx_lora{r > 0 ? 1 : -1, r > 0 ? 2 : -1, r, s, -1, -1, 0, 0}; };

  // Attention with q=3 (pad 8), k=0 (skipped), v=16 (pad 16), o=9 (pad 16) and distinct per-linear scales.
  const flyx_lora attn_l[4] = {mk(3, 2.f), mk(0, 0.f), mk(16, 0.5f), mk(9, 1.5f)};
  const Adapters attn_a = shape_adapters(attn_l, 4);
  require(bool(attn_a) && attn_a.n_in == 3 && attn_a.in_rank == 24 && attn_a.out_rank == 16 && attn_a.max_rank == 16,
          "shape_adapters(attn): in_rank=24, out_rank=16, max_rank=16");
  require(attn_a.rank[0] == 8 && attn_a.rank[1] == 0 && attn_a.rank[2] == 16 && attn_a.rank[3] == 16 &&
              attn_a.u_off[0] == 0 && attn_a.u_off[1] == 8 && attn_a.u_off[2] == 8 &&
              attn_a.scale[0] == 2.f && attn_a.scale[2] == 0.5f && attn_a.scale[3] == 1.5f,
          "shape_adapters(attn): per-linear padded rank, u_off across rank-0 k, and scales");
  require(as_sized(attn_a, attn_l, 4), "shape_adapters(attn) matches adapter_sizing");

  // Separate-gate attention (FLYX_GATE_SEPARATE, 5 linears: q, k, v, gate, o) with mixed ranks and rank-0 k.
  const flyx_lora sep_l[5] = {mk(3, 2.f), mk(0, 0.f), mk(16, 0.5f), mk(5, 1.25f), mk(9, 1.5f)};
  const Adapters sep_a = shape_adapters(sep_l, 5);
  require(bool(sep_a) && sep_a.n_in == 4 && sep_a.in_rank == 32 && sep_a.out_rank == 16 && sep_a.max_rank == 16,
          "shape_adapters(sep_gate attn): n_in=4, in_rank=32, out_rank=16, max_rank=16");
  require(sep_a.rank[0] == 8 && sep_a.rank[1] == 0 && sep_a.rank[2] == 16 && sep_a.rank[3] == 8 && sep_a.rank[4] == 16 &&
              sep_a.u_off[0] == 0 && sep_a.u_off[1] == 8 && sep_a.u_off[2] == 8 && sep_a.u_off[3] == 24 &&
              sep_a.scale[0] == 2.f && sep_a.scale[2] == 0.5f && sep_a.scale[3] == 1.25f && sep_a.scale[4] == 1.5f,
          "shape_adapters(sep_gate attn): per-linear padded rank, u_off across rank-0 k, and scales");
  require(as_sized(sep_a, sep_l, 5), "shape_adapters(sep_gate attn) matches adapter_sizing");

  // Output-only MLP (gate=0, up=0, down=5 -> pad 8): in_rank==0, out_rank==8, u_off=={0,0}.
  const flyx_lora mlp_l[3] = {mk(0, 0.f), mk(0, 0.f), mk(5, 3.f)};
  const Adapters mlp_a = shape_adapters(mlp_l, 3);
  require(bool(mlp_a) && mlp_a.n_in == 2 && mlp_a.in_rank == 0 && mlp_a.out_rank == 8 && mlp_a.max_rank == 8 &&
              mlp_a.u_off[0] == 0 && mlp_a.u_off[1] == 0 && mlp_a.scale[2] == 3.f,
          "shape_adapters(down-only mlp): in_rank=0, out_rank=8");

  // RelAttn with q=0, gate=8, rel=16, k=0, v=24, o=8 -> u_off[0]=0 even when rank[0]==0, u_off[3]=24, u_off[4]=24.
  const flyx_lora rel_l[6] = {mk(0, 0.f), mk(8, 1.f), mk(16, 0.5f), mk(0, 0.f), mk(24, 0.25f), mk(8, 2.f)};
  const Adapters rel_a = shape_adapters(rel_l, 6);
  require(rel_a.n_in == 5 && rel_a.in_rank == 48 && rel_a.out_rank == 8 && rel_a.max_rank == 24 &&
              rel_a.u_off[0] == 0 && rel_a.u_off[1] == 0 && rel_a.u_off[2] == 8 && rel_a.u_off[3] == 24 &&
              rel_a.u_off[4] == 24,
          "shape_adapters(rel_attn): u_off tracks cumulative padded input rank across skipped linears");

  // MoE with gate=0, up=5 (pad 8), down=16 (pad 16).
  const flyx_lora moe_l[3] = {mk(0, 0.f), mk(5, 1.25f), mk(16, 0.75f)};
  const Adapters moe_a = shape_adapters(moe_l, 3);
  require(bool(moe_a) && moe_a.in_rank == 8 && moe_a.out_rank == 16 && moe_a.max_rank == 16 &&
              moe_a.rank[0] == 0 && moe_a.rank[1] == 8 && moe_a.rank[2] == 16 && moe_a.u_off[1] == 0,
          "shape_adapters(moe): gate-skipped up-only + down");

  // Head adapter (n=1): n_in=0, in_rank=0, out_rank=8.
  const flyx_lora head_l = mk(6, 2.f);
  const Adapters head_a = shape_adapters(&head_l, 1);
  require(bool(head_a) && head_a.n_in == 0 && head_a.in_rank == 0 && head_a.out_rank == 8 && head_a.max_rank == 8 &&
              head_a.rank[0] == 8 && head_a.scale[0] == 2.f,
          "shape_adapters(head): n=1 lands in out_rank");

  // Negative rank rejected.
  bool neg_threw = false;
  try {
    const flyx_lora bad[3] = {mk(8, 1.f), flyx_lora{-1, -1, -2, 1.f, -1, -1, 0, 0}, mk(0, 0.f)};
    (void)shape_adapters(bad, 3);
  } catch (const std::exception&) { neg_threw = true; }
  require(neg_threw, "shape_adapters rejects negative rank");

  // Packed 4-bit + 8-bit anchor shape_adapters(d, ...) (ABI 146): exact unpadded ranks, 8-bit-only, mixed r4+r8,
  // head n=1, align4 row_needs, and validation refusals.
  {
    std::deque<flyx_tensor_view> tvs;
    std::vector<flyx_weight> ws;
    auto add_w = [&](int32_t dt, int r, int cols) {
      flyx_tensor_view tv{};
      tv.dtype = dt;
      tv.ndim = 2;
      tv.shape[0] = r;
      tv.shape[1] = cols;
      tv.nbytes = flyx_dtype_is_lora_packed(dt) ? uint64_t(r) * uint64_t(flyx_lora_packed_row_bytes(dt, cols))
                                                : uint64_t(r) * uint64_t(cols) * 2ull;
      tvs.push_back(tv);
      ws.push_back({&tvs.back(), nullptr, nullptr, FLYX_ACT_FORMAT, 0});
      return int(ws.size()) - 1;
    };
    auto mk_p = [&](int in, int out, int r4, int r8, float s) -> flyx_lora {
      if (r4 == 0 && r8 == 0) return {-1, -1, 0, 0.f, -1, -1, 0, 0};
      if (r4 == 0)
        return {add_w(FLYX_DT_LORA_Q8_64, r8, in), add_w(FLYX_DT_LORA_Q8_64, r8, out), r8, s, -1, -1, 0, 0};
      const int a4 = add_w(FLYX_DT_LORA_Q4_64, r4, in), b4 = add_w(FLYX_DT_LORA_Q4_64, r4, out);
      if (r8 == 0) return {a4, b4, r4, s, -1, -1, 0, 0};
      return {a4, b4, r4, s, add_w(FLYX_DT_LORA_Q8_64, r8, in), add_w(FLYX_DT_LORA_Q8_64, r8, out), r8, 0};
    };
    const flyx_lora pl[4] = {
        mk_p(256, 256, 3, 1, 2.0f),   // q: r4=3, r8=1
        mk_p(256, 128, 0, 0, 0.0f),   // k: skipped
        mk_p(256, 128, 0, 2, 0.5f),   // v: 8-bit-only r8=2
        mk_p(256, 256, 7, 1, 1.5f),   // o: r4=7, r8=1
    };
    const flyx_lora phead = mk_p(256, 1024, 3, 1, 1.0f);
    const flyx_lora dense_w = {add_w(FLYX_DT_BF16, 4, 256), add_w(FLYX_DT_BF16, 256, 4), 4, 1.0f, -1, -1, 0, 0};
    flyx_model_desc pd{};
    pd.n_weights = int32_t(ws.size());
    pd.weights = ws.data();

    const Adapters pa = shape_adapters(pd, pl, 4);
    require(pa.packed && pa.n_in == 3 && pa.in_rank4 == 3 && pa.in_rank8 == 3 && pa.in_rank == 6 &&
                pa.out_rank4 == 7 && pa.out_rank8 == 1 && pa.out_rank == 8 && pa.max_rank == 8 &&
                pa.rank4[0] == 3 && pa.rank8[0] == 1 && pa.rank[0] == 4 && pa.u_off4[0] == 0 && pa.u_off8[0] == 0 &&
                pa.rank[1] == 0 && pa.u_off4[1] == 3 && pa.u_off8[1] == 1 &&
                pa.rank4[2] == 0 && pa.rank8[2] == 2 && pa.rank[2] == 2 && pa.u_off4[2] == 3 && pa.u_off8[2] == 1 &&
                pa.rank4[3] == 7 && pa.rank8[3] == 1 && pa.rank[3] == 8,
            "shape_adapters(packed attn): exact unpadded rank4/rank8/u_off4/u_off8");
    const Adapters ph = shape_adapters(pd, &phead, 1);
    require(ph.packed && ph.n_in == 0 && ph.in_rank == 0 && ph.out_rank4 == 3 && ph.out_rank8 == 1 &&
                ph.out_rank == 4 && ph.max_rank == 4,
            "shape_adapters(packed head): n=1 lands in out_rank4/out_rank8");

    // row_needs aligns unpadded packed n.lora up to a multiple of 4 floats (5 -> 8) while sizing lora_part exactly.
    {
      flyx_bmodel m;
      m.hidden = 256;
      MlpBlock mlp;
      mlp.hidden = 256;
      mlp.inter = 512;
      const flyx_lora pmlp[3] = {mk_p(256, 512, 3, 1, 1.0f), mk_p(256, 512, 1, 0, 1.0f), mk_p(512, 256, 3, 0, 1.0f)};
      pd.n_weights = int32_t(ws.size());
      pd.weights = ws.data();
      mlp.lora = shape_adapters(pd, pmlp, 3);  // in_rank=5 (4+1), out_rank=3
      m.blocks = {mlp};
      const RowNeeds n = row_needs(&m);
      const int want_part = std::max(lora_down_part_floats(5, 256, 1), lora_down_part_floats(3, 512, 1));
      require(n.lora == 8 && n.lora_part == want_part,
              "row_needs(packed mlp): n.lora aligned to 4 floats (5->8), lora_part exact");
    }

    // Refusals: mixed dense + packed, rank==0 && rank8>0, rank8>0 on Q8_64 primary.
    auto throws_sa = [&](const flyx_lora* arr, int n) {
      try {
        (void)shape_adapters(pd, arr, n);
        return false;
      } catch (const std::exception&) { return true; }
    };
    const flyx_lora mix_bad[2] = {pl[0], dense_w};
    const flyx_lora r8_only_bad[1] = {{-1, -1, 0, 1.0f, pl[0].a8, pl[0].b8, 1, 0}};
    const flyx_lora q8_plus_r8_bad[1] = {{pl[2].a, pl[2].b, 2, 1.0f, pl[0].a8, pl[0].b8, 1, 0}};
    require(throws_sa(mix_bad, 2), "shape_adapters refuses mixing dense and packed LoRA in one block");
    require(throws_sa(r8_only_bad, 1), "shape_adapters refuses rank=0 with rank8>0");
    require(throws_sa(q8_plus_r8_bad, 1), "shape_adapters refuses rank8>0 on Q8_64 primary");
  }

  // The bf16 layers of Gemma 4's MTP drafter leave a target of NVFP4 planes one (RowNeeds::fp4: its wide rounds and its
  // narrow rounds' planes).
  {
    uint8_t planes = 0;
    bf16 dense{};
    flyx_bmodel m;
    m.hidden = 256;
    auto layer = [&](auto hold) {
      AttnBlock a;
      a.hidden = 256, a.nh = a.nkv = 4, a.hd = 64;
      hold(a.w_in), hold(a.w_out);
      MlpBlock f;
      f.hidden = 256, f.inter = 512;
      hold(f.w_gu), hold(f.w_down);
      m.blocks.push_back(a), m.blocks.push_back(f);
    };
    layer([&](Lin& l) { l.q = &planes; });
    layer([&](Lin& l) { l.w = &dense; });
    KvSharedMtpBlock g;
    g.first_layer = 2, g.layers = 1;
    m.blocks.push_back(g);
    m.drafter_blocks = {0, 0, 1, 1, 1};
    require(row_needs(&m).fp4, "row_needs: an NVFP4 target beside a drafter of bf16 layers is all NVFP4");
    m.drafter_blocks = {0, 0, 0, 0, 1};
    require(!row_needs(&m).fp4, "row_needs: a bf16 layer of the target's is not");
  }

  // row_needs parity with adapter_sizing + op_sizing on heterogeneous blocks (down-only MLP + asymmetric MoE).
  {
    flyx_bmodel m;
    m.hidden = 256;
    MlpBlock mlp;
    mlp.hidden = 256;
    mlp.inter = 1024;
    mlp.lora = mlp_a;  // in_rank=0, out_rank=8 over inter=1024
    m.blocks = {mlp};
    const RowNeeds n = row_needs(&m);
    require(n.lora == 8 && n.lora_part == lora_down_part_floats(8, 1024, 1) && !n.lora_moe,
            "row_needs(down-only mlp) sizes lora and lora_part from out_rank over inter");
  }
  {
    flyx_bmodel m;
    m.hidden = 256;
    MoeBlock moe;
    moe.hidden = 256;
    moe.inter = 512;
    moe.n_experts = 8;
    moe.top_k = 2;
    moe.lora = moe_a;  // in_rank=8 over hidden=256, out_rank=16 (moe_lora_down uses no lora_part)
    m.blocks = {moe};
    const RowNeeds n = row_needs(&m);
    require(n.lora == 16 && n.lora_part == lora_down_part_floats(8, 256, 1) && n.lora_moe,
            "row_needs(moe) uses max(in_rank,out_rank) for lora and in_rank over hidden for lora_part");
  }
  {
    flyx_bmodel m;
    m.hidden = 256;
    RelAttnBlock rel;
    rel.hidden = 256;
    rel.nh = 4;
    rel.nkv = 2;
    rel.hd = 64;
    rel.d_rel = 16;
    rel.lora = rel_a;  // max(0+8+16, 0, 24)=24, out_rank=8
    m.blocks = {rel};
    const RowNeeds n = row_needs(&m);
    const int want_part = std::max(lora_down_part_floats(24, 256, 1), lora_down_part_floats(8, 256, 1));
    require(n.lora == 24 && n.lora_part == want_part,
            "row_needs(rel_attn) sizes lora from max(q+gate+rel, k, v, o)");
  }
  {
    flyx_bmodel m;
    m.hidden = 256;
    AttnBlock sep;
    sep.hidden = 256;
    sep.nh = 4;
    sep.nkv = 2;
    sep.hd = 64;
    sep.gate = true;
    sep.separate_gate = true;
    sep.lora = sep_a;  // in_rank=32 over hidden=256, out_rank=16 over q=256
    m.blocks = {sep};
    const RowNeeds n = row_needs(&m);
    const int want_part = std::max(lora_down_part_floats(32, 256, 1), lora_down_part_floats(16, 256, 1));
    require(n.lora == 32 && n.lora_part == want_part,
            "row_needs(sep_gate attn) sizes lora and lora_part from 4-linear in_rank and out_rank");
  }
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
  t.norm.w = &one;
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
  // Its FFN without hyper-connections: an MLP or MoE block that adds to the step's residual, an output norm after it
  // (open's rule, cpu_ref's: mtp_cases in mode_rules_refused); an MoE's stages those of moe_layer's one row, no
  // residual bank's or loop's.
  auto ffn_refused = [&](const Block& ffn, const char* said, const char* what) {
    m.blocks = {e, a, ffn};
    require(!supported(&m, t, &why) && why.find(said) != std::string::npos, what);
  };
  MoeBlock x;
  x.hidden = x.inter = 64;
  x.n_experts = 4;
  x.top_k = 2;
  m.blocks = {e, a, x};
  require(supported(&m, t, &why), "an MTP layer over an MoE block without hyper-connections");
  MoeBlock y = x;
  y.post_conv = &one;
  ffn_refused(y, "an MTP layer's MoE block with a ShortConv", "an MTP layer's MoE before a ShortConv is refused");
  y = x;
  y.loop_rank = 2;
  ffn_refused(y, "loop controls", "an MTP layer's MoE with loop controls is refused");
  // A DSA indexer: with hyper-connections no draft step runs it.
  b = a;
  b.index_state = 0;
  b.index_mode = FLYX_INDEX_DSA;
  m.blocks = {e, b, f};
  require(supported(&m, t, &why), "an MTP layer's DSA attention without hyper-connections");
  HcBlock h;
  h.streams = 2;
  h.hidden = 64;
  m.states.ring_width = 128;
  m.blocks = {e, b, f, h};
  MtpBlock wide = t;
  wide.has_hc = true;
  wide.hc_attn = wide.hc_ffn = wide.hc_head = 3;
  require(!supported(&m, wide, &why) && why.find("a DSA indexer") != std::string::npos,
          "an MTP layer with hyper-connections and a DSA indexer is refused");
}

// MTP's and EAGLE-4's drafts gather the target's embedding rows as stored: each is refused beside an embedding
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
  static float one = 1.f;  // only the pointer's presence is read
  MtpBlock t;
  t.embed = 0;
  t.attn = 1;
  t.norm.w = &one;
  Eagle4Block g;
  g.hidden = g.target_hidden = 64;
  g.vocab = 512;
  g.n_cands = 64;
  g.embed = 0;
  g.attn = a;
  std::string why;
  for (const bool with_scale : {false, true}) {
    e.scale = with_scale ? 8.f : 1.f;
    m.blocks = {e, a};
    require(supported(&m, t, &why) != with_scale, with_scale ? "an MTP layer beside a scaled embedding is refused"
                                                             : "an MTP layer beside an embedding as stored opens");
    require(supported(&m, g, &why) != with_scale, with_scale ? "EAGLE-4 beside a scaled embedding is refused"
                                                             : "EAGLE-4 beside an embedding as stored opens");
  }
}

// The MLP beside an MTP layer's MoE (has_mlp) runs in the MTP's draft step with the experts: a block of the drafter's,
// as the layer's attention and MoE are.  Its 8-bit inputs are the drafter's (RowNeeds::q8_drafter), the target's NVFP4
// stack (RowNeeds::fp4) leaves it out, and a load binds it paged at the MTP's precision in the MTP's layer part, the
// part models/drafters/drafter_tree.h (drafter_weight_parts) names it in.
void mtp_moe_beside_mlp_is_drafter() {
  {  // row_needs, from the blocks as bind leaves them: the target's attention NVFP4, the beside MLP's inputs 8 bits
    enum { kEmbed, kAttn, kHead, kMtpAttn, kMtpMoe, kBeside, kMtp };
    flyx_bmodel m;
    m.hidden = m.states.ring_width = 64;
    m.states.kv = {KvSpec{}, KvSpec{}};
    uint8_t* const nvfp4 = reinterpret_cast<uint8_t*>(uintptr_t(16));  // only the pointers' presence is read
    EmbedBlock e;
    e.hidden = 64;
    AttnBlock target;
    target.hidden = target.hd = 64;
    target.nh = target.nkv = 1;
    target.kv = 0;
    target.w_in.q = target.w_out.q = nvfp4;
    AttnBlock a = target;
    a.kv = 1;
    a.w_in.q = a.w_out.q = nullptr;
    HeadBlock h;
    h.hidden = 64;
    MoeBlock x;
    x.hidden = x.inter = 64;
    x.n_experts = 4;
    x.top_k = 2;
    x.mlp = kBeside;
    MlpBlock f;
    f.hidden = f.inter = 64;
    f.w_gu.blk = f.w_down.blk = {BlockMat{nullptr, nullptr, FLYX_DT_GGML_Q8_0, 0, true}};  // FLYX_ACT_Q8
    MtpBlock t;
    t.embed = kEmbed;
    t.head = kHead;
    t.attn = kMtpAttn;
    t.mlp = kMtpMoe;
    m.blocks = {e, target, h, a, x, f, t};
    m.drafter_blocks = {0, 0, 0, 1, 1, 1, 1};
    const RowNeeds n = row_needs(&m);
    require(n.q8_drafter && !n.q8_target && n.load_q8,
            "the 8-bit inputs of the MLP beside an MTP layer's experts are the drafter's, not the target's");
    require(n.fp4, "the target's NVFP4 stack leaves out the MLP beside an MTP layer's experts");
  }
  // A load: the skeleton holds the MLP with the MTP layer's blocks, in the part the model names it in.  The MTP's
  // routed experts as Q5_K blocks are the part's too; as MXFP4 blocks they are the drafter's expert layer, the
  // physical layer past the target's (models/drafters/drafter_tree.h, mtp_routed_experts).
  for (const bool mxfp4 : {false, true}) {
    enum { kEmbed, kMtpAttn, kMtpMoe, kBeside, kHead, kMtp, kBlocks };
    enum { wSquare, wGate, wUp, wDown, wRouter, wTable, wNorm, wFc, kWeights };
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
    std::vector<uint16_t> square(size_t(MH) * MH, 0x3C00u);  // the attention's q, k, v and o, the MLP's projections
    std::vector<uint16_t> fc(size_t(MH) * 2 * MH, 0x3C00u);
    std::vector<uint16_t> table(size_t(V) * MH, 0x3C00u);    // the embedding's, the head's
    std::vector<uint16_t> norm_w(MH, 0x3F80u);
    std::vector<float> router(size_t(E) * MH, 0.f);
    // MXFP4: 17 bytes a 32 values, each block's E8M0 scale 2^-8 and codes at random.
    auto mxfp4_blocks = [](size_t count, uint32_t seed) {
      std::mt19937 rng(seed);
      std::vector<uint8_t> b(count * 17);
      for (size_t k = 0; k < b.size(); ++k) b[k] = k % 17 == 0 ? uint8_t(119) : uint8_t(rng());
      return b;
    };
    const auto bank = [&](size_t values, uint32_t seed) {
      return mxfp4 ? mxfp4_blocks(values / 32, seed) : q5k(values / 256, seed);
    };
    const int bank_dt = mxfp4 ? FLYX_DT_GGML_MXFP4 : FLYX_DT_GGML_Q5_K;
    const std::vector<uint8_t> gate = bank(size_t(E) * MI * MH, 701u), up = bank(size_t(E) * MI * MH, 702u),
                               down = bank(size_t(E) * MH * MI, 703u);
    const flyx_tensor_view views[kWeights] = {
        {"square", FLYX_DT_BF16, 2, {MH, MH}, square.data(), square.size() * 2},
        {"gate", bank_dt, 3, {E, MI, MH}, gate.data(), gate.size()},
        {"up", bank_dt, 3, {E, MI, MH}, up.data(), up.size()},
        {"down", bank_dt, 3, {E, MH, MI}, down.data(), down.size()},
        {"router", FLYX_DT_F32, 2, {E, MH}, router.data(), router.size() * 4},
        {"table", FLYX_DT_BF16, 2, {V, MH}, table.data(), table.size() * 2},
        {"norm", FLYX_DT_BF16, 1, {MH}, norm_w.data(), norm_w.size() * 2},
        {"fc", FLYX_DT_BF16, 2, {MH, 2 * MH}, fc.data(), fc.size() * 2},
    };
    flyx_weight weights[kWeights];
    for (int w = 0; w < kWeights; ++w) weights[w] = flyx_weight{&views[w]};
    flyx_state states[2]{};
    states[0].kind = FLYX_STATE_KV;
    states[0].draft = 1;
    states[0].layers = 1, states[0].n_kv = 1, states[0].head_dim = MH;
    states[1].kind = FLYX_STATE_RING;
    states[1].layers = 1, states[1].width = MH;
    const flyx_norm norm{wNorm, 0, 0.0, 1e-6}, none{-1, 0, 0.0, 1e-6};
    flyx_block blocks[kBlocks]{};
    blocks[kEmbed].kind = FLYX_BLOCK_EMBED;
    blocks[kEmbed].embed = {MH, V, wTable, 0, none};
    blocks[kMtpAttn].kind = FLYX_BLOCK_ATTN;
    flyx_attn_block& a = blocks[kMtpAttn].attn;
    a.hidden = MH;
    a.n_heads = a.n_kv = 1;
    a.head_dim = a.rot_dim = MH;
    a.theta = 10000.0;
    a.norm = norm;
    a.q_norm = a.k_norm = a.post_norm = none;
    a.q = a.k = a.v = a.o = wSquare;
    a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = a.gate_w = -1;
    a.kv = 0;
    blocks[kMtpMoe].kind = FLYX_BLOCK_MOE;
    flyx_moe_block& x = blocks[kMtpMoe].moe;
    x.hidden = MH;
    x.inter = MI;
    x.n_experts = E;
    x.top_k = 2;
    x.route_scale = 1.f;
    x.norm = norm;
    x.router = wRouter;
    x.router_bias = x.router_logit_b = x.router_in = x.expert_scale = x.out_scale = -1;
    x.post_conv = x.res_query = x.sconv = x.loop_ctrl_down = x.loop_ctrl_gain = x.loop_ctrl_forget = -1;
    x.shared_gate = x.shared_up = x.shared_down = x.shared_router = -1;
    x.gate_up = x.gate_b = x.up_b = x.down_b = -1;
    x.router_norm = none;
    x.separate_gate_up = 1;
    x.gate = wGate, x.up = wUp, x.down = wDown;
    x.has_mlp = 1, x.mlp = kBeside;
    x.has_post_norm = 1, x.post_norm = norm;
    x.has_out_norm = 1, x.out_norm = norm;
    blocks[kBeside].kind = FLYX_BLOCK_MLP;
    flyx_mlp_block& f = blocks[kBeside].mlp;
    f.hidden = MH;
    f.inter = MI;
    f.norm = norm;
    f.gate = f.up = f.down = wSquare;
    f.has_post_norm = 1, f.post_norm = norm;
    f.out_scale = f.per_layer_input = f.per_layer_gate = f.per_layer_proj = -1;
    f.per_layer_norm = none;
    blocks[kHead].kind = FLYX_BLOCK_HEAD;
    blocks[kHead].head = {MH, V, norm, wTable, V, 0.f, 0.f};
    blocks[kMtp].kind = FLYX_BLOCK_MTP;
    flyx_mtp_block& t = blocks[kMtp].mtp;
    t.embed = kEmbed, t.head = kHead, t.attn = kMtpAttn, t.mlp = kMtpMoe;
    t.norm_emb = t.norm_hidden = t.norm = norm;
    t.fc = wFc;
    t.ring = 1;
    t.hc_attn = t.hc_ffn = t.hc_head = -1;
    t.expert_layer = mxfp4 ? 1 : 0;  // the models' choice (drafters::mtp_experts_apart)
    flyx_model_desc desc{};
    desc.hidden = MH;
    desc.vocab = V;
    desc.n_weights = kWeights, desc.weights = weights;
    desc.n_states = 2, desc.states = states;
    desc.n_blocks = kBlocks, desc.blocks = blocks;
    flyx_open_options opts{};
    opts.max_ctx = 64;
    flyx_bmodel* bm = nullptr;
    require(flyx_backend_get_api()->open(&desc, &opts, &bm) == 0 && bm,
            "an MTP layer over an MoE with an MLP beside its experts opens");
    struct Closer {
      flyx_bmodel* m;
      ~Closer() { flyx_backend_get_api()->close(m); }
    } closer{bm};
    require(bm->skeleton != nullptr, "the load keeps its skeleton until the first plan");
    const SkeletonData& sk = *bm->skeleton;
    require(bm->drafter_blocks.at(kBeside),
            "the MLP beside an MTP layer's experts is the drafter's, held at the MTP's precision");
    require(sk.block_is_paged.at(kBeside),
            "the MLP beside an MTP layer's experts is paged with the drafter's weights, never a fixed block");
    if (!mxfp4)
      require(bm->drafter_blocks.at(kMtpMoe) && sk.block_is_paged.at(kMtpMoe) && sk.expert_layers.empty() &&
                  sk.drafter_expert_layer < 0 && sk.drafter_expert_block < 0,
              "an MTP layer's Q5_K experts are the drafter's too (its layer part, whole), never a layer of experts");
    else
      require(bm->drafter_blocks.at(kMtpMoe) && sk.block_is_paged.at(kMtpMoe) && sk.drafter_expert_block == kMtpMoe &&
                  sk.drafter_expert_layer == int(sk.phys_wls.size()) && sk.expert_layers.size() == 1 &&
                  sk.expert_layers.count(sk.drafter_expert_layer) == 1,
              "an MTP layer's MXFP4 experts are the drafter's expert layer, the one past the target's");
    const std::vector<::flyx::models::drafters::DrafterWeightPart> named =
        ::flyx::models::drafters::drafter_weight_parts(
            desc, [&](int w) -> uint64_t { return w >= 0 && w < kWeights ? views[w].nbytes : 0; });
    require(named.size() == 2 && named[1].blocks == std::vector<int>{kMtpMoe, kBeside},
            "the model names the MTP layer's MoE and the MLP beside it one part");
    const std::vector<paged::DrafterPartSpec> bound = paged::drafter_part_blocks(bm);
    require(bound.size() == named.size(), "the CUDA backend binds the drafter_weights parts the model names");
    for (size_t k = 0; k < bound.size(); ++k)
      require(bound[k].blocks == named[k].blocks,
              ("drafter_weights part " + std::to_string(k) + ": the CUDA backend binds the blocks the model names")
                  .c_str());
  }
}

// Sessions' rounds launch together on every block run_batch supports (full AttnBlock parity, PerLayerInputBlock,
// stateless GPU-resident/mapped MoeBlock) and refuse stateful blocks, indexed attention, and CPU/hybrid/pageable MoE.
void batched_attention() {
  float dummy_f = 1.f;
  double dummy_d = 1.0;
  AttnBlock a;
  a.hd = 64;
  a.scale = 0.125f;  // 1 / sqrt(hd)
  Block blk = a;
  flyx_plan p{};
  p.nodes = {flyx_node{FLYX_NODE_RUN, 0, 0, 0}};
  p.block = {&blk};
  require(batch_takes(&p), "a plain attention block's rounds are batched");
  a.kv_shared = true;
  a.v_from_k = true;
  a.v_eps = 1e-6f;
  a.qkv_b = &dummy_f;
  a.o_b = &dummy_f;
  a.sinks = &dummy_f;
  a.window = 128;
  a.rope = &dummy_d;
  a.scale = 1.f;
  a.post_norm.w = &dummy_f;
  a.gate = true;
  blk = a;
  require(batch_takes(&p), "attention with biases, sinks, window, custom rope/scale, v_from_k, v_norm, kv_shared, "
                           "post_norm and gate is batched");
  a.body_only = true;
  blk = a;
  require(!batch_takes(&p), "a body_only attention block is not batched");
  a.body_only = false;
  a.index_state = 0;
  blk = a;
  require(!batch_takes(&p), "a QSA indexed attention block is not batched");

  blk = PerLayerInputBlock{};
  require(batch_takes(&p), "a PerLayerInputBlock is batched");

  {
    GdnBlock g;
    blk = g;
    require(batch_takes(&p), "a plain GdnBlock is batched");
    g.body_only = true;
    blk = g;
    require(!batch_takes(&p), "a body_only GdnBlock is not batched");
  }
  {
    MlpBlock f;
    blk = f;
    require(batch_takes(&p), "a plain MlpBlock is batched");
    f.body_only = true;
    blk = f;
    require(!batch_takes(&p), "a body_only MlpBlock is not batched");
  }

  // Stateless GPU-resident and GPU-mapped MoE blocks are batched; stateful or CPU/hybrid/pageable MoE blocks are not.
  {
    MoeBlock e;
    e.n_experts = 8;
    e.top_k = 2;
    e.mlp = 0;
    e.router_in = &dummy_f;
    e.expert_scale = &dummy_f;
    e.post_norm.w = &dummy_f;
    e.out_norm.w = &dummy_f;
    e.down_b = &dummy_f;
    e.router_logit_b = &dummy_f;
    e.shared_inter = 64;
    blk = e;
    require(batch_takes(&p), "a stateless resident MoeBlock (Gemma 4 / gpt-oss / shared expert) is batched");

    auto check_moe_refused = [&](auto mutate, const char* msg) {
      MoeBlock bad = e;
      mutate(bad);
      blk = bad;
      require(!batch_takes(&p), msg);
    };
    check_moe_refused([](MoeBlock& x) { x.body_only = true; }, "a body_only MoeBlock is not batched");
    check_moe_refused([&](MoeBlock& x) { x.post_conv = &dummy_f; }, "a MoeBlock with post_conv is not batched");
    check_moe_refused([](MoeBlock& x) { x.sconv = 0; }, "a MoeBlock with sconv state is not batched");
    check_moe_refused([&](MoeBlock& x) { x.res_query = &dummy_f; }, "a MoeBlock with AttnRes is not batched");
    check_moe_refused([](MoeBlock& x) { x.loop_rank = 1; }, "a MoeBlock with loop control is not batched");
    check_moe_refused([](MoeBlock& x) { x.paged_any_cpu_compute = true; },
                      "a MoeBlock with CPU cold experts is not batched");
    check_moe_refused([](MoeBlock& x) { x.paged_any_pageable_cold = true; },
                      "a MoeBlock with pageable cold experts is not batched");

    // Paged experts: batched wherever the GPU reads them.
    MoeBlock paged_moe = e;
    paged_moe.paged_groups.resize(1);
    paged_moe.paged_all_resident = true;
    blk = paged_moe;
    require(batch_takes(&p), "an all-resident paged MoeBlock is batched");
    paged_moe.paged_all_resident = false;
    blk = paged_moe;
    require(batch_takes(&p), "a paged MoeBlock whose cold experts the GPU reads is batched");
  }

  blk = RelAttnBlock{};
  require(!batch_takes(&p), "a RelAttnBlock is not batched");
  blk = HcBlock{};
  require(!batch_takes(&p), "an HcBlock is not batched");
  blk = PleBlock{};
  require(!batch_takes(&p), "a PleBlock is not batched");

  // Stateful target nodes and HC mean taps are not batched.
  blk = EmbedBlock{};
  for (int kind : {FLYX_NODE_RES_RESET, FLYX_NODE_RES_MIX, FLYX_NODE_LOOP_PRELUDE, FLYX_NODE_LOOP_NEXT}) {
    p.nodes = {flyx_node{kind, 0, 0, 0}};
    p.block = {nullptr};
    require(!batch_takes(&p), "a stateful residual/loop target node is not batched");
  }
  p.nodes = {flyx_node{FLYX_NODE_TAP, 0, 0, FLYX_TAP_HC_MEAN}};
  p.block = {&blk};
  require(!batch_takes(&p), "a FLYX_TAP_HC_MEAN tap node is not batched");
  p.nodes = {flyx_node{FLYX_NODE_TAP, 0, 0, 0}};
  require(batch_takes(&p), "a plain tap node is batched");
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
    strata_scratch(&m, &s, s.strata, {24, 8, 128}, rows);
    return s.strata_lse_bytes;
  };
  require(lse(16) == size_t(16) * 24 * 524288 * 2 && lse(8) * 2 == lse(16),
          "strata log-sum-exps sized by the rows the scratch holds");
  require(m.round_rows == 1, "a model with no round lowered holds one row");
}

// The copy ring's chunks (flyx_seq::plan_copy_chunks): each holds every key its splits read for rows at every total a
// launch made at its anchor reaches (kCopyPlanReach), whole 32-key tiles, within a chunk's positions
// (copy_chunk_positions); at the full context no more chunks than asked; at 1M positions a sixteenth of a copy each.
void copy_chunk_plans() {
  for (const int cap : {3000, 20000, 131072, 400000, 1 << 20}) {
    for (const int splits : {64, 32}) {
      for (const int asked : {1, 4, 16, 64}) {
        const int positions = copy_chunk_positions(cap, splits, asked);
        require(positions % 32 == 0 && positions <= strata_positions(cap), "a copy ring's chunk of whole tiles");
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
                    "a chunk within its positions");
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
// chunks of a sixteenth of a copy, four of them (two layers' worth staged ahead); where a wide round plan is lowered,
// two whole copies, which every plan reads in one chunk (each copied once for all of a wide round's rows),
// one with one copy in host memory; one chunk without stage_ahead.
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
  require(s.copy_ring == 1, "whole copies, one in host memory: room for one");
  BackendOptions unstaged = chunks;
  unstaged.kernels.stage_ahead = false;
  flyx_bmodel n(unstaged);
  n.wide_round = true;
  strata_session(&s, cap, 0, 4);
  copy_ring_geometry(&n, &s);
  require(s.copy_ring == 1, "without stage_ahead room for one copy, made by the attention's stream");
  n.wide_round = false;
  copy_ring_geometry(&n, &s);
  require(s.copy_chunks_cap == 16 && s.copy_ring == 1, "chunks without stage_ahead: room for one");
  require(copy_chunk_positions(1 << 20, 32, 64) == copy_chunk_positions(1 << 20, 32, 32),
          "no more chunks than the scan's splits");
}

// strata_copy_chunks=0 (the default): the ring only where it is what keeps copies on the GPU (copy_ring_buys).  At 1M
// positions with 4 of 8 copies in host memory and 12,288 positions on the GPU (an RTX 5070 Ti's, 207 MB of them), the
// ring's 4 chunks take 1.05 GB less than whole copies' 2 and the GPU's positions less than a copy (604 MB): chunks.
// With 65,536 positions there (1.11 GB), the count asked for: whole copies, room for two of them.
// Whole copies where the ring takes no less (at 32K positions its chunks hold a copy's every position twice).
void copy_ring_auto() {
  const size_t mb = 1000 * 1000;
  require(copy_ring_buys(207 * mb, 1050 * mb, 604 * mb) && !copy_ring_buys(604 * mb, 1050 * mb, 604 * mb) &&
              !copy_ring_buys(500 * mb, 400 * mb, 604 * mb) && !copy_ring_buys(0, 0, 604 * mb),
          "the ring where the GPU's positions take less than a copy and than a ring of whole copies past its own");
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
  require(pool_owned(10 * mb, 64 * mb, 2 << 20) == 64 * mb && pool_owned(100 * mb, 64 * mb, 1) == 100 * mb &&
              pool_owned(size_t(65) << 20, size_t(64) << 20, 2 << 20) == (size_t(66) << 20),
          "a pool's own bytes past its stagings");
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
  require(s.copy_chunks_cap == 1 && s.copy_ring == 1, "one copy in host memory, whole: room for one");
  strata_session(&s, 32768, 0, 8);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 1 && s.copy_ring == 2,
          "32K positions: the ring's 4 chunks of 16,384 take what 2 whole copies do, whole copies");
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
    plan_counted(&m, &round, size_t(1) << 20, m.gather_flips.load());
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
    plan_counted(&m, &round, kGraphBytes + n_kernels * m.graph_prices.kernel, m.gather_flips.load());
    flyx_seq s;
    s.dry = true;
    s.m = &m;
    const size_t room = graph_room(s).total();
    forget_graphs(&m, &round);
    return room;
  };
  // 200 kernel nodes: under 2 MiB on sm_120, well over 2 MiB on sm_8x (catches cc < 90 graph room assumptions).
  const size_t room86 = room_for_kernels(86, 200), room120 = room_for_kernels(120, 200);
  require(room120 < (size_t(2) << 20) && room86 > (size_t(2) << 20) && room86 > 2 * room120,
          "sm_8x round-graph room exceeds 2 MiB where sm_90+ stays below it");

  // Batch graph share: only flat batch-eligible plans (< FLYX_MAX_ROWS rows, non-adaptive, non-tree, model without
  // static serial blockers) contribute to batch_most; adaptive graphs never inflate the batch share.
  {
    BackendOptions options;
    options.graphs = true;
    flyx_bmodel m(options);
    m.graph_prices = graph_prices(120);
    m.batch = std::make_unique<BatchRounds>();
    const size_t heads = kGraphHeadNodes * m.graph_prices.kernel;

    flyx_plan plain{};
    plain.m = &m;
    plain.phase = FLYX_PHASE_ROUND;
    plain.width = 0;
    plain.max_rows = 1;
    plan_lowered(&m, &plain);
    plan_counted(&m, &plain, size_t(4) << 20, m.gather_flips.load());

    flyx_plan adaptive{};
    adaptive.m = &m;
    adaptive.phase = FLYX_PHASE_ROUND;
    adaptive.width = 15;
    adaptive.max_rows = 16;
    adaptive.has_draft = true;
    adaptive.checkpoints = {3, 7, 11, 15};
    adaptive.nodes = {flyx_node{FLYX_NODE_DRAFT, 0, 15, 0}};
    adaptive.block = {nullptr};
    plan_lowered(&m, &adaptive);
    plan_counted(&m, &adaptive, size_t(28) << 20, m.gather_flips.load());

    flyx_plan flat_subsumed{};
    flat_subsumed.m = &m;
    flat_subsumed.phase = FLYX_PHASE_ROUND;
    flat_subsumed.width = 7;
    flat_subsumed.max_rows = 8;
    flat_subsumed.has_draft = true;
    flat_subsumed.nodes = {flyx_node{FLYX_NODE_DRAFT, 0, 7, 0}};
    flat_subsumed.block = {nullptr};
    plan_lowered(&m, &flat_subsumed);
    plan_counted(&m, &flat_subsumed, size_t(6) << 20, m.gather_flips.load());

    flyx_seq s;
    s.dry = true;
    s.m = &m;
    const size_t plain_round = (size_t(4) << 20) + heads;
    const size_t flat7_round = (size_t(6) << 20) + heads;
    const size_t adaptive_round = (size_t(28) << 20) + 4 * heads;
    // flat_subsumed is subsumed for solo rounds, but still bounds batch_most (6 MiB), NOT the 28 MiB adaptive graph.
    require(graph_keep(s) == plain_round + adaptive_round + flat7_round,
            "graph_keep: batch share uses largest batchable flat round, never adaptive graph");

    // Static serial blockers (QSA index_group, PLE, an AttnRes bank without its stack: needs_stack, and no
    // BatchRounds::stack decided at open) zero the batch share completely; an AttnRes bank with its stack of shared
    // rounds keeps it.
    m.need.index_group = 64;
    require(graph_keep(s) == plain_round + adaptive_round,
            "graph_keep: QSA model reserves zero batch graph share");
    m.need.index_group = 0;
    m.need.max_bank = 4;
    m.batch->stack = &kRelStack;
    require(graph_keep(s) == plain_round + adaptive_round + flat7_round,
            "graph_keep: AttnRes model keeps the batch graph share of its stack's shared rounds");
    m.batch->stack = nullptr;  // (an adapter's: the open gives such a model no stack, rel_model)
    require(graph_keep(s) == plain_round + adaptive_round,
            "graph_keep: AttnRes model without its stack (an adapter's) reserves zero batch graph share");
    m.need.max_bank = 0;
    m.need.ple_embed = 64;
    require(graph_keep(s) == plain_round + adaptive_round,
            "graph_keep: PLE model reserves zero batch graph share");
    m.need.ple_embed = 0;

    // Under page_spill_auto, pinned mode runs the adaptive graph and pageable mode evicts it for subsumed flat plans:
    // room keeps max(adaptive_pinned, sum_subsumed_flats), not their sum.
    s.page_spill_auto = true;
    s.copies = 8;
    const size_t page_extra = (1 + size_t(s.copies)) * m.graph_prices.kernel + size_t(s.copies) * kGraphOtherBytes;
    const size_t plain_paged = plain_round + page_extra;
    const size_t flat7_paged = flat7_round + page_extra;
    require(graph_keep(s) == plain_paged + std::max(adaptive_round, flat7_paged) + flat7_paged,
            "graph_keep: page_spill_auto takes max(adaptive, subsumed flats) instead of summing both");

    // A width=15 (16-row) flat plan alone cannot join a batch of n >= 2 within FLYX_MAX_ROWS, so batch share is 0.
    forget_graphs(&m, &plain);
    forget_graphs(&m, &adaptive);
    forget_graphs(&m, &flat_subsumed);
    s.page_spill_auto = false;
    s.copies = 0;
    flyx_plan wide15{};
    wide15.m = &m;
    wide15.phase = FLYX_PHASE_ROUND;
    wide15.width = FLYX_MAX_ROWS - 1;
    wide15.max_rows = FLYX_MAX_ROWS;
    plan_lowered(&m, &wide15);
    plan_counted(&m, &wide15, size_t(5) << 20, m.gather_flips.load());
    require(graph_keep(s) == (size_t(5) << 20) + heads,
            "graph_keep: FLYX_MAX_ROWS-row plan alone reserves zero batch graph share");
    forget_graphs(&m, &wide15);
  }

  // QSA split-select and hosted-QSA extra kernels in graph_keep (past kGraphCountCtx baseline capture):
  // split-select adds +1 kernel per QSA AttnBlock when index_select_scratch_bytes > 0 (rows <= FLYX_MAX_ROWS);
  // hosted QSA adds +(1 + 4*tiles + 2*(tiles-1)) kernels per hosted QSA AttnBlock (+5 for 1..8 rows, +11 for 9..16).
  for (int cc : {86, 120}) {
    BackendOptions options;
    options.graphs = true;
    flyx_bmodel m(options);
    m.graph_prices = graph_prices(cc);
    const size_t kernel = m.graph_prices.kernel;
    for (int i = 0; i < 3; ++i) {
      AttnBlock a{};
      a.index_state = i;
      a.kv = i;
      m.blocks.emplace_back(a);
    }
    {
      AttnBlock non_qsa{};
      non_qsa.index_state = -1;
      non_qsa.kv = 3;
      m.blocks.emplace_back(non_qsa);
    }
    auto keep_for = [&](int width, size_t select_scratch, int hosted_qsa) {
      flyx_plan p{};
      p.m = &m;
      p.phase = FLYX_PHASE_ROUND;
      p.width = width;
      p.max_rows = width + 1;
      plan_lowered(&m, &p);
      plan_counted(&m, &p, size_t(1) << 20, m.gather_flips.load());
      flyx_seq s;
      s.dry = true;
      s.m = &m;
      s.index_select_scratch_bytes = select_scratch;
      s.kv.resize(4);
      for (int i = 0; i < hosted_qsa; ++i) s.kv[size_t(i)].qsa.host_k = reinterpret_cast<uint8_t*>(uintptr_t(256));
      const size_t bytes = graph_keep(s);
      forget_graphs(&m, &p);
      return bytes;
    };
    const size_t base1 = keep_for(0, 0, 0);
    require(keep_for(0, 4096, 0) - base1 == 3 * kernel,
            "graph_keep: QSA split-select adds 1 kernel per QSA AttnBlock");
    require(keep_for(0, 0, 2) - base1 == 2 * 5 * kernel,
            "graph_keep: hosted QSA adds 5 kernels per hosted QSA block for 1-row plan");
    const size_t base8 = keep_for(7, 0, 0);
    require(keep_for(7, 0, 2) - base8 == 2 * 5 * kernel,
            "graph_keep: hosted QSA adds 5 kernels per hosted QSA block for 8-row plan");
    const size_t base9 = keep_for(8, 0, 0);
    require(keep_for(8, 0, 2) - base9 == 2 * 11 * kernel,
            "graph_keep: hosted QSA adds 11 kernels per hosted QSA block for 9-row plan");
    const size_t base16 = keep_for(15, 0, 0);
    require(keep_for(15, 0, 2) - base16 == 2 * 11 * kernel,
            "graph_keep: hosted QSA adds 11 kernels per hosted QSA block for 16-row plan");
    require(keep_for(15, 4096, 2) - base16 == (3 + 2 * 11) * kernel,
            "graph_keep: QSA split-select and hosted QSA kernels sum cleanly");
  }
}

void replay_rows_right_sizing() {
  BackendOptions options;
  options.graphs = false;
  options.pinned_host_mb = 0;
  const flyx_seq_layout layout{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};

  // 30 Qwen4-35B-shaped GDN layers: plain (1 row) vs 8-row drafter vs 16-row wide vs 64-row wide.
  {
    flyx_bmodel m(options);
    m.hidden = 64;
    m.vocab = 64;
    m.wide_rows = FLYX_MAX_ROWS;
    const GdnDims gd{16, 32, 128, 128, 4};
    m.states.gdn.assign(30, gd);

    flyx_seq_size sz_empty{}, sz_16{}, sz_8{}, sz_1{};
    require(seq_size(&m, &layout, &sz_empty) == 0, "replay_rows: dry seq_size with no lowered round plans");
    m.round_plan_rows = {1, FLYX_MAX_ROWS};
    require(seq_size(&m, &layout, &sz_16) == 0 && sz_16.device == sz_empty.device,
            "replay_rows: empty round_plan_rows falls back to wide_rows");
    m.round_plan_rows = {1, 8};
    require(seq_size(&m, &layout, &sz_8) == 0 && sz_8.device < sz_16.device,
            "replay_rows: 8-row max plan shrinks GDN replay below 16-row allocation");
    m.round_plan_rows = {1};
    require(seq_size(&m, &layout, &sz_1) == 0 && sz_1.device < sz_8.device,
            "replay_rows: 1-row plain plan shrinks GDN replay below 8-row allocation");
    // 30 layers * 2 replay slots * 15 saved rows * 14400 floats * 4 B = 49.44 MiB (plus 120 KiB gdn_qn).
    require(sz_16.device - sz_1.device >= (size_t(47) << 20),
            "replay_rows: 1-row plain GDN model reclaims ~49 MiB vs 16-row allocation");

    m.wide_rows = FLYX_MAX_WIDE_ROWS;
    m.round_plan_rows = {1, FLYX_MAX_WIDE_ROWS};
    flyx_seq_size sz_64{}, sz_64_cap16{};
    require(seq_size(&m, &layout, &sz_64) == 0, "replay_rows: dry seq_size at wide_rows=64");
    m.round_plan_rows = {1, 4, 8, FLYX_MAX_ROWS};
    require(seq_size(&m, &layout, &sz_64_cap16) == 0 && sz_64.device - sz_64_cap16.device >= (size_t(150) << 20),
            "replay_rows: wide_rows=64 model without wide lookup plans reclaims ~158 MiB GDN replay");
  }

  // 30 gated delta products of NemoChonk Nano's shape (3 updates a row): a row's replay is its u keys, values and
  // betas wide (GdnBufs::round at u = 3), so an 8-row plan's replay grows past the 1-row plan's by the u = 3 slots'
  // growth beyond the same layers' at one update (every other buffer: the same in both, or not by rows), up to the
  // device arena's rounding to the VMM granularity in each of the four sizes.
  {
    GdnDims g1{24, 24, 128, 64, 4};
    GdnDims g3 = g1;
    g3.updates = 3;
    auto grow = [&](const GdnDims& gd) {
      flyx_bmodel m(options);
      m.hidden = 64;
      m.vocab = 64;
      m.wide_rows = FLYX_MAX_ROWS;
      m.states.gdn.assign(30, gd);
      flyx_seq_size sz_8{}, sz_1{};
      m.round_plan_rows = {1, 8};
      const bool ok8 = seq_size(&m, &layout, &sz_8) == 0;
      m.round_plan_rows = {1};
      const bool ok1 = seq_size(&m, &layout, &sz_1) == 0;
      return ok8 && ok1 ? int64_t(sz_8.device) - int64_t(sz_1.device) : int64_t(-1);
    };
    auto replay = [](const GdnDims& gd, int rows) {
      return int64_t(checkpoint_align(kGdnReplaySlots * GdnBufs::round(rows, gd).slot_stride * sizeof(float)));
    };
    const int64_t want = 30 * (replay(g3, 8) - replay(g3, 1) - replay(g1, 8) + replay(g1, 1));
    const int64_t grow1 = grow(g1), grow3 = grow(g3);
    const int64_t slack = vmm_supported() ? 2 * int64_t(vmm_granularity()) : 1;
    require(grow1 >= 0 && grow3 >= 0 && std::llabs(grow3 - grow1 - want) < slack && want > (int64_t(29) << 20),
            ("replay_rows: 3 updates a row widen an 8-row plan's GDN replay by the u = 3 rows (" +
             std::to_string(grow3 - grow1) + " bytes, want " + std::to_string(want) + ")")
                .c_str());
  }

  // ShortConv replay scales with widest lowered round plan too.
  {
    flyx_bmodel m(options);
    m.hidden = 64;
    m.vocab = 64;
    m.wide_rows = FLYX_MAX_ROWS;
    m.states.sconv.assign(8, ShortConvSpec{4, 4096});

    flyx_seq_size sz_16{}, sz_1{};
    m.round_plan_rows = {1, FLYX_MAX_ROWS};
    require(seq_size(&m, &layout, &sz_16) == 0, "replay_rows: ShortConv dry seq_size at 16 rows");
    m.round_plan_rows = {1};
    require(seq_size(&m, &layout, &sz_1) == 0 && sz_16.device - sz_1.device >= (size_t(2) << 20),
            "replay_rows: ShortConv plain plan shrinks replay below 16-row allocation");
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

// The low-bit copy's layout the core sizes manifests by (op_sizing::kv_draft_layout) is the one sessions allocate
// (strata_words: K's and V's codes of each KV head, kq and vq; and a binary16 pair of each, kqs and vqs).
void copy_layout() {
  namespace sizing = flyx::interfaces::op_sizing;
  for (int hd : {32, 64, 128, 256})
    for (int bits : {2, 3, 4}) {
      const std::string at = "head dim " + std::to_string(hd) + ", " + std::to_string(bits) + " bits";
      require(sizing::strata_words(hd, bits) == strata_words(hd, bits), ("copy words, " + at).c_str());
      constexpr int kCap = 4096, kHeads = 2;  // whole words and planes: no rounding
      const uint64_t position =
          kHeads * (2 * uint64_t(strata_words(hd, bits)) * sizeof(uint32_t) + 2 * sizeof(__half2));
      require(sizing::kv_draft_layout(kCap, kHeads, hd, bits).total_bytes == kCap * position,
              ("a copy's bytes a position, " + at).c_str());
    }
}

// The page-locked host memory a load may take (pinned_left): what the machine's usage leaves, a sixteenth of it (at
// least 512 MiB) reserved, none past the usage.
void pinned_budget_left() {
  require(pinned_left(16ull << 30, 0) == (16ull << 30) - (1ull << 30), "pinned budget: a sixteenth reserved");
  require(pinned_left(4ull << 30, 1ull << 30) == (3ull << 30) - (512ull << 20), "pinned budget: at least 512 MiB");
  require(pinned_left(4ull << 30, 4ull << 30) == 0 && pinned_left(1ull << 30, UINT64_MAX) == 0,
          "pinned budget: none past the usage, no wrap");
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
  interfaces::ModelOptions mopt;
  mopt.drafter = "none";
  const auto model = models::open(file, mopt, &err);
  require(model != nullptr, err.c_str());
  const flyx_model_desc& d = model->desc();
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_open_options opts{};
  opts.options = "qsa_host=1";
  flyx_bmodel* m = nullptr;
  require(api->open(&d, &opts, &m) == 0 && m != nullptr,
          (std::string("open the QSA model: ") + (api->last_error() ? api->last_error() : "")).c_str());
  {
    using namespace flyx::interfaces;
    ManifestRequest mreq{};
    mreq.phase = ManifestPhase::prefill;
    mreq.rows = mreq.pass_rows = 64;
    mreq.round_rows = 1;
    mreq.context = 1024;
    mreq.expert_group = 1;
    mreq.speculation = false;
    ManifestGenOptions gopt{};
    gopt.target_weights_only = true;
    const auto gm = model->generate_tree_manifest(mreq, gopt);
    auto man = gm.manifest;
    require(!man.objects.empty(), ("QSA manifest non-empty: " + man.refusal).c_str());
    const int visits = int(gm.target_visits.size());
    require(visits > 0, "the model tree names its target visits");
    const auto untouched = [&](int visit, int n) {
      std::vector<uint64_t> hits(size_t(n), UINT64_MAX);
      return api->router_hits(m, visit, nullptr, nullptr, hits.data(), n) < 0 &&
             std::all_of(hits.begin(), hits.end(), [](uint64_t h) { return h == UINT64_MAX; });
    };
    for (int i = 0; i < visits; ++i)
      require(untouched(i, std::max(1, gm.target_visits[size_t(i)].experts)),
              "before the weights are placed no layer counts, and the caller's counts are left alone");
    auto wp = flyx::plan::floor_plan(man);
    wp.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
    const auto wr = flyx::plan::walk(man, wp);
    const auto arena = flyx::plan::plan_stream_arena(man, wp, wr);
    std::vector<uint64_t> probed(man.objects.size(), 0);
    {
      auto flat3 = flyx::plan::flatten_resource_plan(man, wr, mreq, 0, nullptr, &wp, &arena);
      flyx_res_layout res_layout = flat3.make_layout();
      res_layout.out_object_bytes = probed.data();
      require(api->reserve_resources(m, &res_layout) == 0,
              (std::string("materialize QSA model (reserve): ") + (api->last_error() ? api->last_error() : "")).c_str());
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
    require(api->place_weights(m, &place_layout) == 0,
            (std::string("materialize QSA model (place): ") + (api->last_error() ? api->last_error() : "")).c_str());

    // The model tree and the live CUDA observations must address the same visits: a routed one's counters answer for
    // each of its experts (0: nothing has run), and no other visit has any.
    int checked = 0;
    for (int i = 0; i < visits; ++i) {
      const int n = gm.target_visits[size_t(i)].experts;
      if (n == 0) {
        require(untouched(i, 1), "a visit that routes nothing has no counts");
        continue;
      }
      std::vector<uint64_t> hits(size_t(n), UINT64_MAX);
      require(api->router_hits(m, i, nullptr, nullptr, hits.data(), n) == 0 &&
                  std::all_of(hits.begin(), hits.end(), [](uint64_t h) { return h == 0; }),
              "a routed visit counts for each of its experts, none before a pass");
      ++checked;
    }
    require(checked > 0 && untouched(visits, 1), "target observations stop at the last visit");
  }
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
  require(!flyx_backend_abi_compatible(&old_api) && !flyx_backend_has_abilities(&old_api),
          "a truncated table is refused whole and reports no abilities");
  require(flyx_backend_has_abilities(api), "CUDA provides the abilities query");
  flyx_bmodel model;
  model.hidden = 32;
  model.vocab = 64;
  flyx_backend_abilities abilities{};
  require(flyx_backend_query_abilities(api, &model, &abilities) == 0 &&
              abilities.prefill_launch_rows == kMaxPrefillRows,
          "a grid of more rows than a pass may hold: the pass's limit");
  model.prefill_launch_rows = 4096;
  require(flyx_backend_query_abilities(api, &model, &abilities) == 0 && abilities.prefill_launch_rows == 4096,
          "a model whose kernels launch fewer rows: theirs");
  require(abilities.context_kept_rows == 0 && abilities.context_read_rows == 0, "no kept taps: none kept or read");
  model.kept_tap_rows = 4 * FLYX_MAX_WIDE_ROWS;
  require(flyx_backend_query_abilities(api, &model, &abilities) == 0 &&
              abilities.context_kept_rows == 4 * FLYX_MAX_WIDE_ROWS && abilities.context_read_rows == FLYX_MAX_ROWS,
          "kept taps: their rows, a read of the drafter's context weights a FLYX_MAX_ROWS of them (settle_kept)");
}

// Experts the CPU computes none of and open refuses the CPU options for (cpu_path_refusal): latent ones but squared-ReLU
// ones in MXFP4 on 8-bit inputs (NemoChonk's, whose expert cache leaves the CPU part of its misses), both projections
// so; squared-ReLU experts on hidden rows are refused nothing (Nemotron-H's).  open refuses each option that hands them to the CPU, naming the first such layer; the mapped
// path, exact (which names no processor) and no option are not refused for it.  An MTP layer's MoE is the drafter's: it
// refuses nothing.  With no such option the planner has no CPU work for these layers either: their capability bits have
// none (paged_test.cpp's latent and squared-ReLU layers, tests/core/plan/cold_layer_caps_test.cpp).
void experts_without_cpu_path() {
  using M = ::flyx::test::LatentExperts;
  const std::string at = "moe block " + std::to_string(M::kMoe) + ": its experts have no CPU path ";
  M model;
  require(cpu_path_refusal(model.desc, true) == at + "(latent experts)", "NemoChonk's experts in float32");
  {
    M mx;
    const flyx_moe_block& e = mx.blocks[M::kMoe].moe;
    for (const int w : {e.gate_up, e.down}) {
      require(!cpu_path_refusal(mx.desc, true).empty(), "one of the two projections in MXFP4 on 8-bit inputs: refused");
      mx.views[size_t(w)].dtype = FLYX_DT_GGML_MXFP4;
      mx.weights[size_t(w)].activations = FLYX_ACT_Q8;
    }
    require(cpu_path_refusal(mx.desc, true).empty() && latent_experts(mx.desc), "both in MXFP4 on 8-bit inputs: taken");
    require(open_refusal(mx.desc, "blocks=bf16,expert_path=hybrid") ==
                at + "(latent experts). Use expert_path=mapped instead of expert_path=hybrid.",
            "expanding MXFP4 experts to bf16 removes the CPU path");
    mx.weights[size_t(e.down)].activations = FLYX_ACT_FORMAT;
    require(cpu_path_refusal(mx.desc, true) == at + "(latent experts)", "MXFP4 on other inputs: refused");
  }
  {
    M wide;  // its latent layer dense: the squared-ReLU experts on hidden rows alone
    wide.blocks[M::kMoe] = wide.blocks[M::kSwiglu];
    require(cpu_path_refusal(wide.desc, true).empty(), "squared-ReLU experts on the hidden rows: no option refused");
    wide.blocks[M::kWide].moe.act = FLYX_MOE_SWIGLU;
    wide.blocks[M::kWide].moe.latent = M::kLatent;
    require(cpu_path_refusal(wide.desc, true) ==
                "moe block " + std::to_string(M::kWide) + ": its experts have no CPU path (latent experts)",
            "latent experts");
  }
  {
    M draft;  // the latent layer an MTP layer's, the other experts gone
    draft.blocks[M::kWide] = draft.blocks[M::kSwiglu];
    draft.blocks[M::kMlp] = flyx_block{};
    draft.blocks[M::kMlp].kind = FLYX_BLOCK_MTP;
    draft.blocks[M::kMlp].mtp.mlp = M::kMoe;
    require(cpu_path_refusal(draft.desc, true).empty(), "an MTP layer's experts are the drafter's");
  }
  require(open_refusal(model.desc, "expert_path=hybrid") ==
              at + "(latent experts). Use expert_path=mapped instead of expert_path=hybrid.",
          "open refuses hybrid computation on unsupported latent experts");
  for (const char* option : {"", "expert_path=auto", "expert_path=mapped", "expert_path=exact",
                             "expert_path=exact,moe_nvfp4_rounds=mma"}) {
    const flyx_backend_api* api = flyx_backend_get_api();
    flyx_open_options opts{};
    opts.options = option;
    flyx_bmodel* bm = nullptr;
    const int rc = api->open(&model.desc, &opts, &bm);
    const std::string error = rc ? api->last_error() : "";
    const int path = rc ? -1 : bm->opt.expert_path, want = option[0] && !std::strstr(option, "auto") ? 1 : 0;
    if (!rc) api->close(bm);
    require(rc == 0 && path == want,
            (std::string("open takes \"") + option + "\", exact as mapped (" + error + ")").c_str());
  }
}

// The descriptor checks that share a drafter's or a table's line with main's kinds (layer_major_refusal).  An MTP layer
// takes layer-major passes, with hyper-connections or without (NemoChonk's: its context runs on each sub-pass in
// turn); a kv-shared MTP drafter (Gemma 4's assistant) is refused under the drafters' reason.  Per-layer inputs (E2B's
// and E4B's) take ordinary passes too.
void new_kinds_in_descriptor_checks() {
  for (const bool hc : {false, true}) {
    flyx_block mtp{};
    mtp.kind = FLYX_BLOCK_MTP;
    mtp.mtp.has_hc = hc;
    flyx_model_desc t{};
    t.blocks = &mtp;
    t.n_blocks = 1;
    require(layer_major_refusal(t) == nullptr,
            hc ? "layer-major passes beside an MTP layer with hyper-connections"
               : "layer-major passes beside an MTP layer without hyper-connections");
  }
  flyx_block assistant{};
  assistant.kind = FLYX_BLOCK_KV_SHARED_MTP;
  flyx_model_desc a{};
  a.blocks = &assistant;
  a.n_blocks = 1;
  const char* drafter = layer_major_refusal(a);
  require(drafter && std::string(drafter) == "a kv-shared MTP or EAGLE-4 drafter",
          "layer-major passes are refused beside a kv-shared MTP drafter");
  flyx_block inputs{};
  inputs.kind = FLYX_BLOCK_PER_LAYER_INPUT;
  flyx_model_desc d{};
  d.blocks = &inputs;
  d.n_blocks = 1;
  const char* layered = layer_major_refusal(d);
  require(layered && std::string(layered) == "per-layer inputs",
          "layer-major passes are refused beside per-layer inputs");
  flyx_block gate_lora_attn{};
  gate_lora_attn.kind = FLYX_BLOCK_ATTN;
  gate_lora_attn.attn.gate = FLYX_GATE_SEPARATE;
  gate_lora_attn.attn.gate_lora.rank = 4;
  flyx_model_desc g{};
  g.blocks = &gate_lora_attn;
  g.n_blocks = 1;
  const char* gated = layer_major_refusal(g);
  require(gated && std::string(gated) == "adapters",
          "layer-major passes are refused beside a gate_lora-only attention block");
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
      const ExpertMat em = loader.expert_mat(std::vector<int>{0, 1});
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
    // gateless blocks' passes take it beside any other block: their up alone, latent wide where they have a latent
    two[0].moe.down = 2;
    two[1].moe.act = FLYX_MOE_RELU2, two[1].moe.act_limit = 0.f;
    require(limit(mixed_d), "gateless experts of 4096 x 1024 rows of 512 units, 2^31: loads");
    two[1].moe.inter = 2048;
    require(!limit(mixed_d) && why.find("8-bit inputs") != std::string::npos, "... of 2^32 units: refused");
    two[1].moe.latent = 8192;
    require(limit(mixed_d), "... of 2^32 units at the hidden width, on a latent of half of it: loads");
    two[1] = b;
    two[1].moe.n_experts = 4096, two[1].moe.inter = 1024, two[1].moe.hidden = 16384, two[1].moe.top_k = 4;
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

// A round's rules on GGML block weights by GPU (gemm_blocks_round_default, _kernel): a rule a table marks as its GPU's
// own (own = true) holds only where that table is the GPU's own (own_table).  The RTX 5090's Q8_0 rounds of 5-8 rows
// on up to 2048 columns (two columns a warp, two warps a column set) and of 9-16 rows on 5120-12288 columns (the split
// kernel) were timed there alone: the RTX 5070 and both RTX PRO 6000s, whose tables take the RTX 5090's rounds, and an
// sm_120 GPU that runs the RTX 5090's table as its architecture's keep the rules after them (the type's unit of columns
// a warp; the rows in the MMA's first operand, which a group of an attention's 8600 columns runs on the split kernel:
// gemm_blocks_round.cu group_kernel).
void round_rules_own() {
  struct Gpu {
    const char* table;
    int arch_cc;  // 0: the GPU's own table; else the architecture whose table it runs
    bool own;     // whether the RTX 5090's own rules hold there
  };
  for (const Gpu& g : {Gpu{"rtx5090", 0, true}, Gpu{"rtx5090", 120, false}, Gpu{"rtx5070", 0, false},
                       Gpu{"rtxpro6000", 0, false}, Gpu{"rtxpro6000ws", 0, false}}) {
    const int tuning = gemm_tuning_named(g.table), own = own_table_of(tuning, g.arch_cc);
    const std::string what = std::string(g.table) + (g.arch_cc ? " as sm_120's table" : "");
    require(tuning >= 0, (what + ": the table exists").c_str());
    for (int rows = 5; rows <= 8; ++rows)
      for (int n : {256, 512, 1024, 2048}) {
        const int kernel = gemm_blocks_round_default_kernel(tuning, own, FLYX_DT_GGML_Q8_0, n, rows);
        const int cfg = gemm_blocks_round_default(tuning, own, FLYX_DT_GGML_Q8_0, n, rows);
        const BlocksRoundConfig& c = kBlocksRoundConfigs[cfg < 0 ? 0 : cfg];
        require(kernel == 0 && cfg >= 0 && c.rows == 8 && c.columns == (g.own ? 2 : 0) && c.ahead == 0 &&
                    c.warps == 16 && c.staged == 1 && c.parts == 2,
                (what + ": Q8_0 rounds of " + std::to_string(rows) + " rows on " + std::to_string(n) + " columns, " +
                 (g.own ? "two columns a warp" : "the type's unit of columns a warp"))
                    .c_str());
      }
    for (int rows = 9; rows <= 16; ++rows)
      for (int n : {5121, 6144, 8600, 9216, 12288})
        require(gemm_blocks_round_default_kernel(tuning, own, FLYX_DT_GGML_Q8_0, n, rows) == (g.own ? 3 : 1),
                (what + ": Q8_0 rounds of " + std::to_string(rows) + " rows on " + std::to_string(n) + " columns, " +
                 (g.own ? "the split kernel" : "the rows in the MMA's first operand"))
                    .c_str());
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
  auto row_needs_of = [](std::vector<Block> blocks) {
    flyx_bmodel m;
    m.hidden = 64;
    m.blocks = std::move(blocks);
    return row_needs(&m);
  };
  auto needs = [&](std::vector<Block> blocks) { return row_needs_of(std::move(blocks)).moe_mxfp4; };
  auto q8_passes = [&](std::vector<Block> blocks) { return row_needs_of(std::move(blocks)).moe_mxfp4_q8_passes; };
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
  // the 8-bit pass kernel (RowNeeds::moe_mxfp4_q8_passes): gpt-oss's and gateless experts', these without the whole
  // pass's workspace
  auto gateless = [&](int up_dtype, int down_dtype) {
    return block(FLYX_MOE_RELU2, false, up_dtype, down_dtype);
  };
  require(q8_passes({block(FLYX_MOE_SWIGLU_OAI, false, mx, mx)}), "gpt-oss's layers: the 8-bit pass kernel");
  require(q8_passes({gateless(mx, mx)}) && !needs({gateless(mx, mx)}),
          "gateless MXFP4 experts: the 8-bit pass kernel, in slices");
  require(q8_passes({gateless(q8, mx)}) && q8_passes({gateless(mx, mx), gateless(q8, q8)}) &&
              q8_passes({gateless(mx, mx), block(FLYX_MOE_SWIGLU, true, q8, q8)}),
          "... with one projection MXFP4, or beside a layer without MXFP4 experts");
  require(!q8_passes({gateless(q8, q8)}), "gateless Q8_0 experts: not");
  require(!q8_passes({gateless(mx, mx), block(FLYX_MOE_SWIGLU, true, mx, mx)}) &&
              !q8_passes({gateless(mx, mx), block(FLYX_MOE_SITU, false, mx, mx)}),
          "gateless MXFP4 experts beside gated ones that take the GGML blocks' kernels: not");
  // those passes on MXFP8 inputs (RowNeeds::moe_mxfp4_mxfp8_passes): by the options, and where every MXFP4 expert
  // matrix is a gateless block's up or down of a shape the kernel takes
  auto mxfp8_passes = [](std::vector<Block> blocks, bool asked = true, bool mmq = true) {
    BackendOptions o;
    o.kernels.moe_pass_mxfp8 = asked;
    o.kernels.moe_mmq = mmq;
    flyx_bmodel m(o);
    m.hidden = 64;
    m.blocks = std::move(blocks);
    const RowNeeds n = row_needs(&m);
    require(!n.moe_mxfp4_mxfp8_passes || n.moe_mxfp4_q8_passes, "MXFP8 passes are the 8-bit pass kernel's alone");
    return n.moe_mxfp4_mxfp8_passes;
  };
  require(mxfp8_passes({gateless(mx, mx)}) && mxfp8_passes({gateless(mx, mx), gateless(q8, q8)}) &&
              mxfp8_passes({gateless(mx, mx), block(FLYX_MOE_SWIGLU, true, q8, q8)}),
          "gateless MXFP4 experts asked for MXFP8 passes, alone or beside a layer without MXFP4 experts: they take them");
  require(!mxfp8_passes({gateless(mx, mx)}, false), "... not asked for: 8-bit inputs");
  require(!mxfp8_passes({gateless(mx, mx)}, true, false), "... with moe_mmq=0: the kernels with the rounds' bits");
  require(!mxfp8_passes({gateless(q8, mx)}) && !mxfp8_passes({gateless(mx, q8)}) &&
              !mxfp8_passes({gateless(mx, mx), gateless(q8, mx)}) && !mxfp8_passes({gateless(q8, q8)}),
          "a gateless block with one projection MXFP4, or none: not");
  require(!mxfp8_passes({block(FLYX_MOE_SWIGLU_OAI, false, mx, mx)}) &&
              !mxfp8_passes({gateless(mx, mx), block(FLYX_MOE_SWIGLU, true, mx, mx)}) &&
              !mxfp8_passes({gateless(mx, mx), block(FLYX_MOE_SWIGLU_OAI, false, mx, mx)}),
          "gated MXFP4 experts, alone or beside gateless ones: not");
  auto shaped = [&](int hidden, int latent, int inter, int n_experts) {
    MoeBlock f = gateless(mx, mx);
    f.hidden = hidden;
    f.latent = latent;
    f.inter = inter;
    f.n_experts = f.gate_up.n_experts = f.down.n_experts = n_experts;
    f.gate_up.N = inter;
    f.down.N = f.expert_in();
    return f;
  };
  require(mxfp8_passes({shaped(3072, 768, 4096, 512)}) && mxfp8_passes({shaped(5632, 1536, 7168, 512)}),
          "NemoChonk Nano's and Flash's latent experts: they take them");
  require(!mxfp8_passes({shaped(64, 0, 96, 8)}) && !mxfp8_passes({shaped(96, 0, 64, 8)}) &&
              !mxfp8_passes({shaped(64, 96, 64, 8)}),
          "a K off 64, down's, up's or the latent up's: not");
  require(mxfp8_passes({shaped(1024, 0, 8192, 1023)}) && !mxfp8_passes({shaped(1024, 0, 8192, 1024)}),
          "codes past 32-bit offsets (2^32 bytes a matrix): not");
  // A paged layer before its first group is bound: by its description, its matrices without addresses.
  auto described = [&](int up_dtype, int down_dtype) {
    MoeBlock f = gateless(up_dtype, down_dtype);
    auto l = std::make_shared<PagedExpertLayer>();
    l->gate_up.dtype = up_dtype;
    l->down.dtype = down_dtype;
    l->gate_up.layout.format = l->down.layout.format = ExpertLayout::ggml_blocks;
    l->gate_up.activations = l->down.activations = FLYX_ACT_Q8;
    l->gate_up.experts = l->down.experts = f.n_experts;
    l->gate_up.rows = f.gate_up.N;
    l->down.rows = f.down.N;
    f.described_experts = l;
    f.gate_up.blk.data = f.down.blk.data = nullptr;
    return f;
  };
  require(mxfp8_passes({described(mx, mx)}) && !mxfp8_passes({described(q8, mx)}) &&
              !mxfp8_passes({described(mx, q8)}),
          "a paged layer: by its description, as a resident one");
}

// A prefill pass's MoE stage (state.cpp's moe_stage_size).  Experts in bf16 take a pass's rows from its bf16 view
// (moe_bf16_pass), 2 bytes a value; GGML blocks with 8-bit inputs read the 8-bit views alone, 1.375 bytes a value,
// and keep 256 rows of the bf16 view: a pass of 256 rows is the same for both, and one of 1,024 rows of 32,768 values
// (top 8 of an inter of 4,096) 64 MiB against 44.  One projection in bf16 is enough for the whole view, and a paged
// layer, whose experts its description alone tells of, has the stage of the same experts bound for good.
void moe_stage_views() {
  static const uint8_t payload[16] = {};
  auto bytes = [](bool gate_packed, bool down_packed, int rows, bool paged = false) {
    auto experts = [](bool packed, int N) {
      ExpertMat w;
      w.n_experts = 8;
      w.N = N;
      if (packed) {
        w.blk.data = payload;
        w.blk.dtype = FLYX_DT_GGML_Q8_0;
        w.blk.q8 = true;
      } else {
        w.w = reinterpret_cast<const bf16*>(payload);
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
    if (paged) {
      auto layer = std::make_shared<PagedExpertLayer>();
      layer->gate_up.layout.format = gate_packed ? ExpertLayout::ggml_blocks : ExpertLayout::bf16_rows;
      layer->down.layout.format = down_packed ? ExpertLayout::ggml_blocks : ExpertLayout::bf16_rows;
      layer->gate_up.dtype = gate_packed ? FLYX_DT_GGML_Q8_0 : FLYX_DT_BF16;
      layer->down.dtype = down_packed ? FLYX_DT_GGML_Q8_0 : FLYX_DT_BF16;
      f.described_experts = std::move(layer);
    }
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
  for (const auto& [gate, down] : {std::pair{true, true}, {false, false}, {true, false}, {false, true}})
    require(bytes(gate, down, 1024, true) == bytes(gate, down, 1024), "a paged layer's experts: the same stage");
}

// What a load and its planner ask of a MoE layer's experts by their format (the rounds an expert cache serves, the
// layers the CPU computes bit for bit, a sequence's MoE needs) is the same before the layer's groups have an address,
// when its description alone tells of them, as once they are bound.
void expert_format_without_address() {
  alignas(8) static const uint8_t bytes[16] = {};
  struct Format {
    const char* name;
    ExpertLayout::Format format;
    int dtype, activations;
  };
  const Format formats[] = {{"NVFP4", ExpertLayout::nvfp4, FLYX_DT_NVFP4, FLYX_ACT_BF16},
                            {"Q4_K", ExpertLayout::ggml_blocks, FLYX_DT_GGML_Q4_K, FLYX_ACT_Q8},
                            {"Q8_0", ExpertLayout::ggml_blocks, FLYX_DT_GGML_Q8_0, FLYX_ACT_Q8},
                            {"MXFP4 on bf16 inputs", ExpertLayout::ggml_blocks, FLYX_DT_GGML_MXFP4, FLYX_ACT_BF16},
                            {"MXFP4 on MXFP8 inputs", ExpertLayout::ggml_blocks, FLYX_DT_GGML_MXFP4, FLYX_ACT_MXFP8},
                            {"bf16", ExpertLayout::bf16_rows, FLYX_DT_BF16, FLYX_ACT_BF16}};
  for (const Format& gate : formats)
    for (const Format& down : formats)
      for (const auto& [act, separate] : {std::pair{FLYX_MOE_SWIGLU, false}, {FLYX_MOE_SWIGLU, true},
                                          {FLYX_MOE_SWIGLU_OAI, false}, {FLYX_MOE_RELU2, false}}) {
        MoeBlock unplaced;
        unplaced.hidden = 64;
        unplaced.inter = 128;
        unplaced.n_experts = 8;
        unplaced.top_k = 2;
        unplaced.act.kind = act;
        unplaced.separate_gate_up = separate;
        MoeBlock placed = unplaced;
        auto layer = std::make_shared<PagedExpertLayer>();
        layer->separate = separate;
        const auto lay = [](const Format& f, int rows, PagedExpertProjection& p, ExpertMat& bare, ExpertMat& bound) {
          p.layout.format = f.format;
          p.layout.expert_scales = f.format == ExpertLayout::nvfp4 ? 8 : 0;
          p.dtype = f.dtype;
          p.activations = f.activations;
          p.experts = 8;
          p.rows = rows;
          bare = expert_mat_at(p.layout, p.dtype, p.activations, p.experts, p.rows);
          bound = expert_mat_at(p.layout, p.dtype, p.activations, p.experts, p.rows,
                                {bytes, bytes, bytes, reinterpret_cast<const float*>(bytes)});
        };
        const int inter = placed.inter, hidden = placed.hidden;
        lay(gate, separate || act == FLYX_MOE_RELU2 ? inter : 2 * inter, layer->gate_up, unplaced.gate_up,
            placed.gate_up);
        if (separate) lay(gate, inter, layer->up, unplaced.up, placed.up);
        lay(down, hidden, layer->down, unplaced.down, placed.down);
        unplaced.described_experts = std::move(layer);
        const auto answers = [](const MoeBlock& f) {
          flyx_bmodel m;
          m.hidden = 64;
          m.blocks = {f};
          m.need = row_needs(&m);
          flyx_expert_cache_stats cache{};
          paged::read_expert_cache_stats(&m, &cache);
          return std::tuple(cache.enabled, paged::moe_cold_cpu_bit_exact(f, kNvfp4RoundsQ8), m.need.moe_nvfp4,
                            m.need.moe_bf16, m.need.moe_mxfp4, m.need.moe_mxfp4_q8_passes, m.need.moe_mmq_inputs,
                            prefill_rows_bytes(&m, 1024));
        };
        require(answers(unplaced) == answers(placed),
                (std::string(gate.name) + " and " + down.name + " experts, activation " + std::to_string(act) +
                 (separate ? ", gate and up apart" : "") + ": the same answers before they have an address")
                    .c_str());
        if (gate.format == ExpertLayout::nvfp4 && down.format == ExpertLayout::nvfp4 && act == FLYX_MOE_SWIGLU)
          require(std::get<0>(answers(unplaced)), "NVFP4 experts without an address: an expert cache serves their rounds");
      }
}

// NemoChonk's MoE layer, Nano's and Flash's shapes (512 latent squared-ReLU experts in MXFP4, top 10), each mapping
// from its own description: the manifest's workspace of a prompt pass (models' target_workspace, op_sizing's sizing)
// bounds what the backend carves for it (row_needs, prefill_max_workspace_bytes).  Its experts are no
// whole-pass MXFP4 experts (mxfp4_pass_block takes gpt-oss's gated ones alone; gateless ones run the 8-bit pass kernel
// in the GGML blocks' workspace): their stage keeps a bf16 view of up to 256 rows, which
// the manifest counts too.
void latent_mxfp4_stage_bounded() {
  static const uint8_t payload[16] = {};
  struct Shape {
    const char* name;
    int hidden, latent, inter;
  };
  constexpr int kExperts = 512, kTopK = 10;
  for (const Shape& s : {Shape{"Nano", 3072, 768, 4096}, Shape{"Flash", 5632, 1536, 7168}}) {
    auto experts = [&](int N) {
      ExpertMat w;
      w.n_experts = kExperts;
      w.N = N;
      w.blk.data = payload;
      w.blk.dtype = FLYX_DT_GGML_MXFP4;
      w.blk.q8 = true;
      return w;
    };
    MoeBlock f;
    f.hidden = s.hidden;
    f.inter = s.inter;
    f.n_experts = kExperts;
    f.top_k = kTopK;
    f.act.kind = FLYX_MOE_RELU2;
    f.latent = s.latent;
    f.gate_up = experts(s.inter);  // up alone: squared-ReLU experts have no gate
    f.down = experts(s.latent);
    flyx_bmodel m;
    m.hidden = s.hidden;
    m.blocks = {f};
    m.need = row_needs(&m);

    std::deque<flyx_tensor_view> tensors;
    std::vector<flyx_weight> weights;
    auto weight = [&](int32_t dtype, std::initializer_list<int64_t> shape, uint64_t bytes) {
      flyx_tensor_view t{};
      t.dtype = dtype;
      for (int64_t n : shape) t.shape[t.ndim++] = n;
      t.nbytes = bytes;
      tensors.push_back(t);
      weights.push_back({&tensors.back(), nullptr, nullptr,
                         dtype == FLYX_DT_GGML_MXFP4 ? FLYX_ACT_Q8 : FLYX_ACT_FORMAT, 0});
      return int(weights.size()) - 1;
    };
    const uint64_t bank = uint64_t(kExperts) * s.inter * s.latent / 32 * 17;
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    flyx_moe_block& e = b.moe;
    e.hidden = s.hidden, e.inter = s.inter, e.n_experts = kExperts, e.top_k = kTopK;
    e.act = FLYX_MOE_RELU2, e.act_limit = 8.f;
    e.norm = {weight(FLYX_DT_BF16, {s.hidden}, 2 * uint64_t(s.hidden)), 0, 0.0, 1e-6};
    e.router = weight(FLYX_DT_BF16, {kExperts, s.hidden}, 2 * uint64_t(kExperts) * s.hidden);
    e.router_bias = weight(FLYX_DT_F32, {kExperts}, 4 * uint64_t(kExperts));
    e.gate = e.up = -1;  // up alone in gate_up: squared-ReLU experts have no gate
    e.gate_up = weight(FLYX_DT_GGML_MXFP4, {kExperts, s.inter, s.latent}, bank);
    e.down = weight(FLYX_DT_GGML_MXFP4, {kExperts, s.latent, s.inter}, bank);
    e.post_conv = e.res_query = e.sconv = e.gate_b = e.up_b = e.down_b = e.router_logit_b = -1;
    e.loop_ctrl_down = e.loop_ctrl_gain = e.loop_ctrl_forget = -1;
    e.shared_gate = e.shared_up = e.shared_down = e.shared_router = -1;
    e.router_in = e.expert_scale = e.out_scale = e.mlp = -1;
    e.latent = s.latent;
    e.latent_down = weight(FLYX_DT_BF16, {s.latent, s.hidden}, 2 * uint64_t(s.latent) * s.hidden);
    e.latent_up = weight(FLYX_DT_BF16, {s.hidden, s.latent}, 2 * uint64_t(s.hidden) * s.latent);
    e.latent_norm = {weight(FLYX_DT_BF16, {s.latent}, 2 * uint64_t(s.latent)), 0, 0.0, 1e-6};
    flyx_model_desc d{};
    d.hidden = s.hidden;
    d.n_weights = int(weights.size());
    d.weights = weights.data();
    d.n_blocks = 1;
    d.blocks = &b;
    const interfaces::op_sizing::GenericWorkspaceDims dims = models::common::target_workspace(d);

    for (const int rows : {40, 195, 256, 372}) {
      const uint64_t manifest = interfaces::op_sizing::generic_workspace_bytes(rows, dims, /*prefill=*/true);
      const size_t carve = prefill_max_workspace_bytes(&m, rows, 0);
      if (manifest < carve)
        std::fprintf(stderr, "%s, %d rows: the manifest's %llu B, the carve's %zu B\n", s.name, rows,
                     static_cast<unsigned long long>(manifest), carve);
      require(manifest >= carve, (std::string(s.name) + "'s MoE layer, a pass of " + std::to_string(rows) +
                                  " rows: the manifest's workspace bounds the carve")
                                     .c_str());
    }

    // The pairs' buffer: the 8-bit pass kernel stages the activations, so a pass past a round's rows writes no raw up
    // row; under options, formats and neighbours whose passes write them the carve holds them.  The manifest quotes
    // them for the formats and the neighbours, and prefill_workspace_minimum names the carve for the options alone.
    require(m.need.moe_pair.pass_up == 0 && !m.need.moe_raw_up && m.need.moe_pair.up == s.inter &&
                m.need.moe_pair.out == s.latent,
            "gateless MXFP4 experts: staged passes, up alone, latent output rows");
    const auto pair_floats = [&](const flyx_bmodel& bm, int rows) {
      RowBufs b{};
      carve_prefill_workspace(&bm, rows, 0, WorkspaceOpKind::generic, true, false, kExperts, nullptr, &b);
      return b.moe_gu_floats;
    };
    const auto floor_of = [](flyx_bmodel& bm, int rows) {
      uint64_t bytes = 12345;
      require(prefill_workspace_minimum(&bm, rows, 0, FLYX_RES_STEP_LAYER, &bytes) == 0, "the floor is quoted");
      return bytes;
    };
    require(floor_of(m, 372) == 0, "staged passes: the manifest stands");
    BackendOptions unfused, no_mmq, no_tables, decoded;
    unfused.fusion = false;
    no_mmq.kernels.moe_mmq = 0;
    no_tables.kernels.moe_tables = 0;
    decoded.packed_blocks = false;
    MoeBlock paged = f, bf16_in = f, q8_down = f, gated = f, bf16_rows = f;
    paged.paged_groups.resize(1);
    bf16_in.gate_up.blk.bf16 = bf16_in.down.blk.bf16 = true;
    q8_down.down.blk.dtype = FLYX_DT_GGML_Q8_0;
    gated.act.kind = FLYX_MOE_SITU;
    gated.gate_up.N = 2 * s.inter;
    bf16_rows.gate_up.blk = bf16_rows.down.blk = {};
    const auto raw_case = [&](const char* what, const BackendOptions& o, std::vector<Block> blocks, int cols,
                              const flyx_model_desc* quoted) {
      const interfaces::op_sizing::GenericWorkspaceDims raw_dims =
          quoted ? models::common::target_workspace(*quoted) : dims;
      flyx_bmodel r(o);
      r.hidden = s.hidden;
      r.blocks = std::move(blocks);
      r.need = row_needs(&r);
      for (const int rows : {16, 40, 372}) {
        const size_t carve = prefill_max_workspace_bytes(&r, rows, 0);
        const uint64_t manifest = interfaces::op_sizing::generic_workspace_bytes(rows, raw_dims, /*prefill=*/true);
        require(pair_floats(r, rows) >= size_t(rows) * kTopK * size_t(cols),
                (std::string(s.name) + ", " + what + ": the carve holds the raw up rows").c_str());
        const bool floored = !quoted && rows > FLYX_MAX_ROWS;
        require(floor_of(r, rows) == (floored ? carve : 0),
                (std::string(s.name) + ", " + what + ": a floor past a round's rows for an option alone").c_str());
        require(floored || manifest >= carve,
                (std::string(s.name) + ", " + what + ": the manifest holds the raw rows").c_str());
      }
    };
    raw_case("fusion=0", unfused, {f}, s.inter, nullptr);
    raw_case("moe_mmq=0", no_mmq, {f}, s.inter, nullptr);
    raw_case("blocks=bf16", decoded, {bf16_rows}, s.inter, nullptr);
    const flyx_block two[] = {b, [&] {
                                flyx_block g = b;
                                g.moe.act = FLYX_MOE_SITU;
                                g.moe.gate_up =
                                    weight(FLYX_DT_GGML_MXFP4, {kExperts, 2 * s.inter, s.latent}, 2 * bank);
                                return g;
                              }()};
    d.n_weights = int(weights.size());
    d.weights = weights.data();
    d.n_blocks = 2;
    d.blocks = two;
    raw_case("beside gated MXFP4 experts", BackendOptions{}, {f, gated}, 2 * s.inter, &d);
    d.n_blocks = 1;
    weights[size_t(e.gate_up)].activations = weights[size_t(e.down)].activations = FLYX_ACT_BF16;
    raw_case("bf16 inputs", BackendOptions{}, {bf16_in}, s.inter, &d);
    weights[size_t(e.gate_up)].activations = FLYX_ACT_Q8;
    weights[size_t(e.down)].activations = FLYX_ACT_FORMAT;
    tensors[size_t(e.down)].dtype = FLYX_DT_GGML_Q8_0;
    raw_case("a Q8_0 down", BackendOptions{}, {q8_down}, s.inter, &d);
    flyx_bmodel banks(no_tables);
    banks.hidden = s.hidden;
    banks.blocks = {paged};
    require(row_needs(&banks).moe_pair.pass_up == 0, "paged groups without their tables stage their passes");
  }
}

// A prefill pass's generic carve of a MoE model (carve_prefill_workspace): the experts' execution buffers (gate|up then
// down rows, activations, pairs, tasks, task classes, input stage) overlay slots p, a and b, h taken apart from slot b,
// and what lives across the experts (h, post_raw, the routes' ids and weights) stays outside the overlay.  On a
// hybrid attention + GDN model described on the host (no device memory, no kernel): addresses are offsets (no base).
// Wide experts (top 8 of 128, inter 768) outgrow the slots, narrow ones (top 1 of 8, inter 64) do not.  A model whose
// attention keeps rel_q in moe_act, or whose loops keep their controllers in moe_gu, keeps the sequential layout.
void generic_prefill_moe_overlay() {
  static const uint8_t payload[16] = {};
  constexpr int H = 2048, R = 4096;
  auto describe = [&](flyx_bmodel& m, int experts, int top_k, int inter) {
    auto mat = [](int n_experts, int N) {
      ExpertMat w;
      w.n_experts = n_experts;
      w.N = N;
      w.blk.data = payload;
      w.blk.dtype = FLYX_DT_GGML_Q8_0;
      w.blk.q8 = true;
      return w;
    };
    AttnBlock a;
    a.hidden = H;
    a.nh = 32;
    a.nkv = 4;
    a.hd = 128;
    a.kv = 0;
    KvSpec kv;
    kv.nkv = 4;
    kv.hd = 128;
    m.states.kv = {kv};
    m.states.gdn = {GdnDims{16, 32, 128, 128, 4}};
    MoeBlock f;
    f.hidden = H;
    f.inter = inter;
    f.n_experts = experts;
    f.top_k = top_k;
    f.gate_up = mat(experts, 2 * inter);
    f.down = mat(experts, H);
    m.hidden = H;
    m.max_ctx = 8192;
    m.blocks = {a, f};
    m.need = row_needs(&m);
    m.need.gdn_o = std::max(m.need.gdn_o, 32 * 128);  // the GDN layer's output rows (its state above)
  };
  auto u = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  struct Span {
    uintptr_t at, end;
  };
  auto disjoint = [](std::vector<Span> v) {
    std::sort(v.begin(), v.end(), [](const Span& x, const Span& y) { return x.at < y.at; });
    for (size_t i = 1; i < v.size(); ++i)
      if (v[i].at < v[i - 1].end) return false;
    return true;
  };
  auto check_overlay = [&](const char* what, int experts, int top_k, int inter, bool experts_wider) {
    flyx_bmodel m;
    describe(m, experts, top_k, inter);
    const RowNeeds& n = m.need;
    RowBufs b{};
    const size_t total = carve_prefill_workspace(&m, R, 0, WorkspaceOpKind::generic, true, false, n.moe_experts,
                                                 nullptr, &b);
    require(total == carve_prefill_workspace(&m, R, 0, WorkspaceOpKind::generic, true, false, n.moe_experts, nullptr,
                                             nullptr),
            (std::string(what) + ": the same bytes with and without the views").c_str());
    const uintptr_t end = 256 + total;  // the carve's addresses without a base start at 256
    const size_t pairs = size_t(R) * size_t(n.moe_topk);
    // Outside the overlay: h, post_raw, ids and weights, below its base.
    const std::vector<Span> kept = {{u(b.h), u(b.h) + size_t(R) * H * 4},
                                    {u(b.post_raw), u(b.post_raw) + size_t(R) * H * 4},
                                    {u(b.moe_idx), u(b.moe_idx) + pairs * 4},
                                    {u(b.moe_w), u(b.moe_w) + pairs * 4}};
    const uintptr_t base = u(b.moe_gu);
    require(b.h && b.post_raw && b.moe_idx && b.moe_w && disjoint(kept), (std::string(what) + ": the kept rows apart").c_str());
    for (const Span& s : kept)
      require(s.end <= base, (std::string(what) + ": the kept rows below the overlay").c_str());
    // Branch A: the experts' buffers in order from the base, each its own bytes.
    // The stage's end: its 8-bit rows, their block scales and sums (q8_a, q8_d, q8_s) the widest of its views here.
    const uintptr_t a_end = u(b.moe_sc.q8_s) + (b.moe_sc.prompt_q8_elems + 15) / 16 * sizeof(float);
    const std::vector<Span> a_branch = {
        {u(b.moe_gu), u(b.moe_gu) + pairs * std::max<size_t>(2 * size_t(n.moe_inter), H) * 4},
        {u(b.moe_act), u(b.moe_act) + pairs * size_t(n.moe_inter) * 4},
        {u(b.moe_sc.pairs), u(b.moe_sc.pairs) + pairs * 4},
        {u(b.moe_sc.tasks), u(b.moe_sc.tasks) + pairs * sizeof(MoeTask)},
        {u(b.moe_sc.n_tasks), u(b.moe_sc.n_tasks) + kMoeTaskClasses * 4},
        {u(b.moe_sc.q8_a), a_end}};
    require(b.moe_sc.down_buf == b.moe_gu && disjoint(a_branch) && a_end <= end,
            (std::string(what) + ": the experts' buffers apart from each other, inside the carve").c_str());
    // Branch B: slots p, a and b (without h) in order from the same base.
    const uintptr_t q_end = u(b.qbuf) + size_t(R) * size_t(n.q) * 4;
    const std::vector<Span> b_branch = {
        {u(b.proj), u(b.proj) + size_t(R) * size_t(n.proj) * 4},
        {u(b.act), u(b.act) + std::max(size_t(R) * size_t(n.act), b.pre.floats()) * 4},
        {u(b.qbuf), std::max({q_end, u(b.part) + b.part_cap_floats * 4,
                              u(b.attn_state) + size_t(R) * size_t(n.attn_state) * 4,
                              u(b.split_state) + 2 * size_t(FLYX_MAX_ROWS) * size_t(n.split_state) * 4,
                              u(b.gdn_o) + size_t(R) * size_t(n.gdn_o) * 4})}};
    require(u(b.proj) == base && b.pre.base == b.act && b.gdn_o == b.qbuf && u(b.part) >= q_end &&
                disjoint(b_branch) && b_branch.back().end <= end,
            (std::string(what) + ": slots p, a and b apart from each other, from the overlay's base").c_str());
    // The overlay: one take of the wider branch, the bytes the narrower one would have added saved.
    const uintptr_t a_top = a_end, b_top = b_branch.back().end;
    require(end - std::max(a_top, b_top) < 4096 && (a_top > b_top) == experts_wider,
            (std::string(what) + ": the carve ends with the wider branch").c_str());
    require(end - base < (a_top - base) + (b_top - base),
            (std::string(what) + ": the overlay is narrower than both branches in sequence").c_str());
  };
  check_overlay("wide experts", 128, 8, 768, true);
  check_overlay("narrow experts", 8, 1, 64, false);

  // The guards: rel_q's rows in moe_act, or loop controllers in moe_gu beside a bank: the sequential layout (the
  // experts' buffers apart from slots p, a and b, h inside slot b).
  for (const char* guard : {"rel_q", "loops beside a bank"}) {
    flyx_bmodel m;
    describe(m, 128, 8, 768);
    if (std::string_view(guard) == "rel_q") {
      m.need.rel_q = 64;
      m.need.sink = 32;
      m.need.kv_dim = 512;
    } else {
      m.need.max_bank = 4;
      m.need.max_loop_rank = 16;
    }
    RowBufs b{};
    const size_t total = carve_prefill_workspace(&m, R, 0, WorkspaceOpKind::generic, true, false,
                                                 m.need.moe_experts, nullptr, &b);
    require(u(b.moe_gu) < u(b.moe_act) && u(b.moe_act) < u(b.moe_sc.q8_a) && u(b.moe_sc.q8_a) < u(b.proj) &&
                u(b.proj) < u(b.act) && u(b.act) < u(b.h) && b.h == b.qbuf && u(b.h) < 256 + total,
            (std::string(guard) + ": the experts' buffers before the slots, h in slot b").c_str());
    if (std::string_view(guard) == "rel_q") require(b.rel_q == b.moe_act, "rel_q: its rows in moe_act");
    else require(b.ctrl_cat == b.moe_gu, "loops beside a bank: their controllers in moe_gu");
  }
}

// A prefill pass's HC norm, PLE rows and QSA index_proj and selections in the generic carve (carve_prefill_workspace):
// PLE's embedded and input rows share slot a with the activations (ple_layer reads the embedded rows into proj and h
// before it first writes act, and writes the input rows once its gates have read act); beside the MoE overlay QSA's
// index_proj sits in slot a right after R * act, its selections right after it, and hc_norm sits after non-GDN slot a
// (apart from h, proj and non-GDN slot a, overlaying GDN and attention), while without the overlay index_proj and the
// selections stay in the prefix and hc_norm sits past h's rows in slot b.  On the overlay test's hybrid attention +
// GDN model with an HC/PLE/QSA model's row needs (4 streams, 16 PLE heads of 128, 4 index heads of 128, 512 groups
// kept), described on the host: addresses are offsets.
void generic_prefill_hc_ple_slots() {
  static const uint8_t payload[16] = {};
  constexpr int H = 2048, R = 4096, C = 4, W = C * H, Z = 16 * 128, IX = 5 * 128, KEEP = 512;
  auto align256 = [](size_t x) { return (x + 255) / 256 * 256; };
  auto describe = [&](flyx_bmodel& m, bool experts) {
    AttnBlock a;
    a.hidden = H;
    a.nh = 32;
    a.nkv = 4;
    a.hd = 128;
    a.kv = 0;
    KvSpec kv;
    kv.nkv = 4;
    kv.hd = 128;
    m.states.kv = {kv};
    m.states.gdn = {GdnDims{16, 32, 128, 128, 4}};
    m.hidden = H;
    m.max_ctx = 8192;
    m.blocks = {a};
    if (experts) {
      MoeBlock f;
      f.hidden = H;
      f.inter = 768;
      f.n_experts = 128;
      f.top_k = 8;
      for (ExpertMat* w : {&f.gate_up, &f.down}) {
        w->n_experts = 128;
        w->blk.data = payload;
        w->blk.dtype = FLYX_DT_GGML_Q8_0;
        w->blk.q8 = true;
      }
      f.gate_up.N = 2 * 768;
      f.down.N = H;
      m.blocks.push_back(f);
    }
    m.need = row_needs(&m);
    m.need.gdn_o = std::max(m.need.gdn_o, 32 * 128);
    m.need.hc_streams = C;
    m.need.ple_heads = 16;
    m.need.ple_embed = Z;
    m.need.ple_input = W + 1;
    m.need.index_proj = IX;
    m.need.index_keep = KEEP;
    m.need.proj = std::max(m.need.proj, W);
    m.need.act = std::max(m.need.act, W);
  };
  auto u = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  auto apart = [](uintptr_t a0, size_t an, uintptr_t b0, size_t bn) { return a0 + an <= b0 || b0 + bn <= a0; };
  for (const bool experts : {true, false}) {
    const std::string what = experts ? "beside the MoE overlay" : "without experts";
    flyx_bmodel m;
    describe(m, experts);
    const RowNeeds& n = m.need;
    RowBufs b{};
    const size_t total =
        carve_prefill_workspace(&m, R, 0, WorkspaceOpKind::generic, true, false, n.moe_experts, nullptr, &b);
    const uintptr_t end = 256 + total;
    const size_t h_bytes = size_t(R) * H * 4, norm_bytes = size_t(R) * W * 4;
    const size_t act_only_bytes = align256(size_t(R) * size_t(n.act) * 4);
    const size_t index_proj_bytes = size_t(R) * size_t(n.index_proj) * 4;
    const size_t selected_bytes = size_t(R) * size_t(n.index_keep) * 4;
    const size_t hc_a_bytes =
        align256(std::max({size_t(R) * size_t(n.act), size_t(R) * size_t(Z), size_t(R) * size_t(W + 1)}) * 4);
    const size_t slot_a_bytes = std::max(
        std::max({size_t(R) * size_t(n.act), b.pre.floats(), size_t(R) * size_t(Z), size_t(R) * size_t(W + 1)}) * 4,
        experts ? act_only_bytes + align256(index_proj_bytes) + selected_bytes : size_t(0));
    require(b.ple_embed == b.act && b.ple_input == b.act && b.pre.base == b.act,
            (what + ": PLE's embedded and input rows share slot a with the activations").c_str());
    require(apart(u(b.act), slot_a_bytes, u(b.proj), size_t(R) * size_t(n.proj) * 4) &&
                apart(u(b.act), slot_a_bytes, u(b.qbuf), size_t(R) * size_t(n.q) * 4) && u(b.act) + slot_a_bytes <= end,
            (what + ": slot a holds the PLE rows and GDN scratch, apart from slots p and b").c_str());
    require(b.hc_norm && u(b.hc_norm) % 256 == 0 && u(b.hc_norm) + norm_bytes <= end &&
                apart(u(b.hc_norm), norm_bytes, u(b.h), h_bytes) &&
                apart(u(b.hc_norm), norm_bytes, u(b.act), hc_a_bytes) &&
                apart(u(b.hc_norm), norm_bytes, u(b.proj), size_t(R) * size_t(n.proj) * 4),
            (what + ": hc_norm inside the carve, apart from h, non-GDN slot a and proj").c_str());
    require(b.index_proj && u(b.index_proj) % 256 == 0 && u(b.index_proj) + index_proj_bytes <= end &&
                apart(u(b.index_proj), index_proj_bytes, u(b.h), h_bytes) &&
                apart(u(b.index_proj), index_proj_bytes, u(b.proj), size_t(R) * size_t(n.proj) * 4) &&
                apart(u(b.index_proj), index_proj_bytes, u(b.act), act_only_bytes) &&
                apart(u(b.index_proj), index_proj_bytes, u(b.qbuf), size_t(R) * size_t(n.q) * 4),
            (what + ": index_proj inside the carve, apart from h, proj, act and qbuf").c_str());
    require(b.index_selected && u(b.index_selected) % 256 == 0 && u(b.index_selected) + selected_bytes <= end &&
                apart(u(b.index_selected), selected_bytes, u(b.h), h_bytes) &&
                apart(u(b.index_selected), selected_bytes, u(b.proj), size_t(R) * size_t(n.proj) * 4) &&
                apart(u(b.index_selected), selected_bytes, u(b.act), act_only_bytes) &&
                apart(u(b.index_selected), selected_bytes, u(b.index_proj), index_proj_bytes) &&
                apart(u(b.index_selected), selected_bytes, u(b.qbuf), size_t(R) * size_t(n.q) * 4),
            (what + ": the QSA selections inside the carve, apart from h, proj, act, index_proj and qbuf").c_str());
    if (experts) {
      require(u(b.hc_norm) == u(b.act) + hc_a_bytes && u(b.h) < u(b.moe_gu),
              (what + ": hc_norm right after non-GDN slot a, h apart below the overlay").c_str());
      require(u(b.index_proj) == u(b.act) + act_only_bytes,
              (what + ": index_proj in slot a right after R * act").c_str());
      require(u(b.index_selected) == u(b.index_proj) + align256(index_proj_bytes),
              (what + ": the QSA selections in slot a right after index_proj").c_str());
    } else {
      require(b.qbuf == b.h && u(b.hc_norm) == u(b.h) + align256(h_bytes),
              (what + ": hc_norm past h's rows in slot b").c_str());
      require(u(b.index_proj) + index_proj_bytes <= u(b.proj),
              (what + ": index_proj in prefix before slot p").c_str());
      require(u(b.index_selected) + selected_bytes <= u(b.proj),
              (what + ": the QSA selections in prefix before slot p").c_str());
    }
    // Without the HC norm, PLE rows, index_proj and the selections the carve is no larger.
    flyx_bmodel plain;
    describe(plain, experts);
    plain.need.hc_streams = plain.need.ple_heads = plain.need.ple_embed = plain.need.ple_input =
        plain.need.index_proj = plain.need.index_keep = 0;
    const size_t plain_total =
        carve_prefill_workspace(&plain, R, 0, WorkspaceOpKind::generic, true, false, n.moe_experts, nullptr, nullptr);
    require(plain_total <= total && total - plain_total < size_t(R) * size_t(Z + W + 1) * 4 + norm_bytes +
                                                              index_proj_bytes + selected_bytes,
            (what + ": HC norm, PLE rows, index_proj and the selections cost less than their own takes").c_str());
  }

  // Wide index_proj overflowing GDN widens slot a inside the overlay, keeping index_proj strictly apart from qbuf.
  {
    flyx_bmodel m;
    describe(m, true);
    m.need.index_proj = W;  // 128 MiB -> act (128) + index_proj (128) = 256 > GDN (146.1 MiB)
    RowBufs b{};
    const size_t total =
        carve_prefill_workspace(&m, R, 0, WorkspaceOpKind::generic, true, false, m.need.moe_experts, nullptr, &b);
    const size_t act_only = align256(size_t(R) * size_t(m.need.act) * 4);
    const size_t ix_bytes = size_t(R) * size_t(m.need.index_proj) * 4;
    require(u(b.index_proj) == u(b.act) + act_only && u(b.index_proj) + ix_bytes <= u(b.qbuf) &&
                u(b.qbuf) + size_t(R) * size_t(m.need.q) * 4 <= 256 + total,
            "wide index_proj widens slot a and stays apart from act and qbuf");
  }

  // Narrow slot b (GDN/attention < hc_norm) beside the MoE overlay: hc_norm overlays GDN+slot_b with 0 bytes added
  // when hc_a + hc_norm <= a_bytes + b_bytes.
  {
    auto describe_narrow = [&](flyx_bmodel& dst, int hc_streams) {
      describe(dst, true);
      auto& a = std::get<AttnBlock>(dst.blocks[0]);
      a.nh = 16;
      auto& f = std::get<MoeBlock>(dst.blocks[1]);
      f.n_experts = 8;
      f.top_k = 1;
      f.inter = 64;
      dst.need = row_needs(&dst);
      dst.need.gdn_o = 16 * 128;
      dst.need.hc_streams = hc_streams;
      dst.need.proj = W;
      dst.need.act = 4096;
    };
    flyx_bmodel m, no_hc;
    describe_narrow(m, C);
    describe_narrow(no_hc, 0);
    RowBufs b{};
    const size_t with_hc =
        carve_prefill_workspace(&m, R, 0, WorkspaceOpKind::generic, true, false, m.need.moe_experts, nullptr, &b);
    const size_t without_hc =
        carve_prefill_workspace(&no_hc, R, 0, WorkspaceOpKind::generic, true, false, no_hc.need.moe_experts, nullptr,
                                nullptr);
    const size_t hc_a = align256(size_t(R) * size_t(m.need.act) * 4);
    require(with_hc == without_hc && u(b.hc_norm) == u(b.act) + hc_a &&
                u(b.hc_norm) + size_t(R) * size_t(W) * 4 <= 256 + with_hc,
            "narrow slot b: hc_norm overlays GDN + slot b with 0 extra bytes");
  }
}

// Layer-major carried prefill buffers sized by enclosing_rows (not lm.slots * sub_rows) with first_row indexing, plus
// GdnBufs::o_v() BF16 T/A sizing matching op_sizing::gdn_prefill_floats.  Host-only.
void layer_major_carried_enclosing_rows() {
  auto align256 = [](size_t x) { return (x + 255) / 256 * 256; };
  constexpr int H = 2048, C = 4, sub_rows = 8192;
  flyx_bmodel m;
  m.hidden = H;
  m.prefill_align = 32;
  m.need.hc_streams = C;
  m.need.side = true;
  m.need.ple_heads = 16;
  m.need.feats = 512;
  m.need.per_layer = 256;
  for (const int rows : {16384, 32768}) {
    const LayerMajor lm = prefill_layout(&m, rows, sub_rows, LayerMajor{});
    require(lm.sub_rows == sub_rows && lm.slots == (rows == 16384 ? 3 : 5),
            "layer-major layout reserves an extra DevParams slot for unaligned starts");
    uint64_t per_row = 0;
    const size_t total = prefill_carried_bytes(&m, rows, lm, &per_row);
    const uint64_t want_per_row =
        sizeof(int) + size_t(H) * sizeof(float) + size_t(m.need.ple_heads) * sizeof(int) +
        size_t(C) * size_t(H) * sizeof(float) + size_t(C) * sizeof(float) +
        size_t(m.need.feats) * sizeof(float) + size_t(m.need.per_layer) * sizeof(float);
    const size_t want_total =
        align256(size_t(rows) * sizeof(int)) + align256(size_t(sub_rows) * sizeof(int)) +
        align256(size_t(rows) * size_t(H) * sizeof(float)) +
        align256(size_t(rows) * size_t(m.need.ple_heads) * sizeof(int)) +
        align256(size_t(rows) * size_t(C) * size_t(H) * sizeof(float)) +
        align256(size_t(rows) * size_t(C) * sizeof(float)) +
        align256(size_t(sub_rows) * size_t(H) * sizeof(float)) +
        align256(size_t(rows) * size_t(m.need.feats) * sizeof(float)) +
        align256(size_t(rows) * size_t(m.need.per_layer) * sizeof(float)) +
        align256(size_t(lm.slots) * sizeof(DevParams));
    require(per_row == want_per_row && total == want_total,
            "layer-major carried prefill sizes by enclosing_rows (no phantom sub-pass slot)");

    // Unaligned start position (pos0 = 1) hits all lm.slots sub-passes while keeping slices contiguous in [0, rows).
    const auto first = layer_major_boundaries(rows, lm, 1);
    const int subs = int(first.size()) - 1;
    require(subs == lm.slots && first.front() == 0 && first.back() == rows,
            "unaligned start uses all lm.slots boundaries partitioning [0, enclosing_rows)");
    RowBufs base{};
    base.tokens = reinterpret_cast<int*>(uintptr_t(0x100000));
    base.x = reinterpret_cast<float*>(uintptr_t(0x200000));
    base.feats = reinterpret_cast<float*>(uintptr_t(0x300000));
    base.pli = reinterpret_cast<float*>(uintptr_t(0x400000));
    base.ple_ids = reinterpret_cast<int*>(uintptr_t(0x500000));
    base.hc_wide = reinterpret_cast<float*>(uintptr_t(0x600000));
    base.hc_inject = reinterpret_cast<float*>(uintptr_t(0x700000));
    base.loop_msg = reinterpret_cast<float*>(uintptr_t(0x800000));
    base.side = reinterpret_cast<float*>(uintptr_t(0x900000));
    for (int j = 0; j < subs; ++j) {
      const RowBufs v = layer_major_slot(&m, lm, base, j, first[size_t(j)]);
      const ptrdiff_t off = ptrdiff_t(first[size_t(j)]);
      require(v.side == base.side && first[size_t(j) + 1] - first[size_t(j)] <= sub_rows,
              "each sub-pass reuses the same sub_rows of HC side storage");
      require(v.tokens - base.tokens == off && v.x - base.x == off * H &&
                  v.feats - base.feats == off * m.need.feats && v.pli - base.pli == off * m.need.per_layer &&
                  v.ple_ids - base.ple_ids == off * m.need.ple_heads &&
                  v.hc_wide - base.hc_wide == off * C * H && v.hc_inject - base.hc_inject == off * C &&
                  v.loop_msg - base.loop_msg == off * 4 * H,
              "layer_major_slot indexes every carried field by first_row");
    }
  }

  // The descriptor pairs the READ and MoE, but a second visit without a READ would see the last
  // sub-pass's side rows. Reject it during step planning, before any device work.
  {
    HcBlock read;
    read.phase = FLYX_HC_READ;
    read.has_side = true;
    MoeBlock moe;
    moe.from_side = true;
    m.blocks = {read, moe};
    flyx_plan p{};
    p.m = &m;
    p.phase = FLYX_PHASE_PREFILL;
    p.max_rows = 2 * sub_rows;
    p.nodes = {{FLYX_NODE_RUN, 0, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}, {FLYX_NODE_RUN, 1, 0, 0}};
    p.block = {&m.blocks[0], &m.blocks[1], &m.blocks[1]};
    m.layer_major = prefill_layout(&m, p.max_rows, sub_rows, LayerMajor{});
    std::vector<DevParams> params(size_t(m.layer_major.slots));
    m.layer_major.params = params.data();
    flyx_seq s;
    s.dry = true;
    s.m = &m;
    bool refused = false;
    try {
      forward(Pass{&p, &s, p.max_rows, false, false});
    } catch (const std::logic_error& e) {
      refused = std::string_view(e.what()).find("node 2 requires an HC side READ") != std::string_view::npos;
    }
    require(refused, "layer-major MoE cannot reuse a previous step's HC side rows");
  }

  // GdnBufs::o_v() BF16 T/A sizing matches gdn_chunk.cu and op_sizing::gdn_prefill_floats.
  const GdnDims gd{16, 32, 128, 128, 4};
  for (const int rows : {1, 64, 8192, 16384}) {
    const int rg = std::max(rows, gdn_chunk_rows());
    const GdnBufs pre = GdnBufs::prefill(rg, gd);
    const size_t max_chunks = size_t(rg + 2 * kGdnChunkSize - 2) / kGdnChunkSize;
    require(pre.o_v() == max_chunks * size_t(gd.nv) * (kGdnChunkSize * kGdnChunkSize + 2 * kGdnChunkSize) &&
                (pre.o_v() & 3u) == 0 &&
                pre.o_v() * sizeof(float) ==
                    max_chunks * size_t(gd.nv) *
                        (2 * kGdnChunkSize * kGdnChunkSize * sizeof(bf16) + 2 * kGdnChunkSize * sizeof(float)) &&
                pre.floats() == interfaces::op_sizing::gdn_prefill_floats(rows, gd.nk, gd.nv, gd.dk, gd.dv),
            "GdnBufs::o_v() matches BF16 T/A chunk scratch and op_sizing::gdn_prefill_floats");
  }
  // A gated delta product's prefill (3 updates per token) uses the pseudo set in slot a and gdn_o in slot b.
  GdnDims gd3{24, 24, 128, 64, 4};
  gd3.updates = 3;
  for (const int rows : {1, 64, 8192, 16384}) {
    const GdnBufs ps = GdnBufs::pseudo(std::max(rows, gdn_chunk_rows()), gd3);
    const int rg = std::max(rows, gdn_chunk_rows());
    const auto packed = interfaces::op_sizing::gdp_packed_layout(rg, gd3.nk, gd3.nv, gd3.dk, gd3.dv, gd3.updates);
    require(ps.d.updates == 1 && ps.rows_cap == 3 * rg && ps.o_v() == packed.v && packed.floats < ps.floats() &&
                packed.floats ==
                    interfaces::op_sizing::gdn_prefill_floats(rows, gd3.nk, gd3.nv, gd3.dk, gd3.dv, 3),
            "the quote matches the packed scan at three updates");
  }
}

// Dry sizing (prefill_rows_bytes) on an FP8 24:4 head-256 attention layer with a GDN state and 8-bit staging, on a
// GPU whose table has split-KV rules.  The model is described on the host: no device memory is made, no kernel
// launched.  A short context reaches none of the rules' bands (4,096 positions < prefix_min 6,144: the bytes of a GPU
// with no rule), 6,200 only the first 56 rows.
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
    kv.fmt = kv_storage::KvFormat::fp8;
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
    const int w_max = std::min(kMaxPrefillRows, std::max(4096, max_ctx));
    const bool reachable = flash_gqa_split_partial_floats(target, nh, nkv, hd, w_max, max_ctx) > 0;
    require(reachable == (max_ctx > 4096), "split-KV is reachable from the first band's prefix (6,144) up");
    for (const int w : {1, 8, 16, 17, 256, 512, 736, 737, 1024, 2048, 4096}) {
      if (w > w_max) continue;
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
  if (lora_rank > 0) {
    mlp.lora.n_in = 2;
    mlp.lora.rank[0] = mlp.lora.rank[1] = mlp.lora.rank[2] = lora_rank;  // padded, as block_lora holds it
    mlp.lora.u_off[1] = lora_rank;
    mlp.lora.in_rank = 2 * lora_rank;
    mlp.lora.out_rank = mlp.lora.max_rank = lora_rank;
  }
  mlp.w_gu.blk.push_back(BlockMat{reinterpret_cast<const uint8_t*>(0x1000), nullptr, FLYX_DT_GGML_IQ3_XXS, 34816, true});
  mlp.w_down.blk.push_back(BlockMat{reinterpret_cast<const uint8_t*>(0x1000), nullptr, FLYX_DT_GGML_IQ3_XXS, 5120, true});
  m.blocks = {mlp};
  m.need = row_needs(&m);
  m.need.q8 = true;
}

// Dry sizing (prefill_rows_bytes) of a model whose weights take decode-once at the 5070 Ti's crossovers (385 rows for
// gate|up, 513 for down): the staging (191 MiB) steps in at gate|up's crossover, once.  The model is described on the
// host: no device memory, no kernel.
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
  for (const int w : {16, 17, 256, 384, 385, 512, 513, 1024, 4096}) {
    const size_t extra = prefill_rows_bytes(&m, w) - prefill_rows_bytes(&defaults, w);
    require((w < min_gu) == (extra == 0) && (w < min_gu || extra + vmm_granularity() > stage_gu),
            "the staging of gate|up is in the real bytes from its crossover on and only there");
  }
  // The step is gate|up's at 385 rows (one buffer, the largest matrix's; down's at 513 needs less and adds nothing).
  require(prefill_rows_bytes(&m, 385) - prefill_rows_bytes(&m, 384) + vmm_granularity() > stage_gu &&
              prefill_rows_bytes(&m, 513) == prefill_rows_bytes(&m, 512),
          "the staging steps in at gate|up's 385 rows, once");
}

// The layers whose prompt passes copy their experts (paged_pass_gather_layer) are the ones the planner prices as copies
// (cold_layer_caps' FLYX_COLD_CAP_PASS_GATHER), a sequence reserves the ring for whatever layout is bound as it is
// built (paged_pass_gathers' sizing), and moe_layer gathers: not a layer with adapters, whose GEMMs run without the
// group tables.
void pass_gather_layer_rule() {
  flyx_bmodel m;
  m.paged_weights.reset(new paged::PagedWeightsState());
  m.paged_weights->migrated = true;
  m.paged_weights->gather_flags_published = true;  // a decode layout bound, every expert of the layer on the device
  MoeBlock f;
  f.hidden = 256;
  f.inter = 256;
  f.n_experts = 8;
  f.top_k = 2;
  f.described_experts = std::make_shared<PagedExpertLayer>();
  static const uint8_t payload[1] = {};
  for (ExpertMat* w : {&f.gate_up, &f.down}) {
    w->blk.data = payload;
    w->blk.dtype = FLYX_DT_GGML_Q4_K;
    w->blk.q8 = true;
  }
  require(paged_pass_gather_layer(&m, f), "a paged layer of Q4_K experts: its prompt passes copy them");
  require(paged_pass_gathers(&m, f, FLYX_MAX_ROWS + 1, /*sizing=*/true),
          "a sequence reserves its ring, though no layout leaves its experts off the device");
  f.lora.rank[0] = f.lora.in_rank = f.lora.max_rank = 8;
  require(!paged_pass_gather_layer(&m, f), "with adapters its passes read the experts in place, and are priced so");
  require(!paged_pass_gathers(&m, f, FLYX_MAX_ROWS + 1, /*sizing=*/true), "and no ring is reserved for them");
  f.lora = {};
  // Rows of bf16, in one projection or both: read through the tables, which is all a pass with experts in pageable
  // memory asks, and never copied (a bank of copies would run the rounds' kernels).
  static const bf16 rows[1] = {};
  for (ExpertMat* w : {&f.down, &f.gate_up}) {
    w->blk = {};
    w->w = rows;
    require(paged_pass_reads_tables(&m, f) && !paged_pass_gather_layer(&m, f),
            "a paged layer with bf16 experts: its prompt passes read the tables and copy none");
  }
  // What else reads the tables and copies nothing: a gate and an up matrix of their own, and NVFP4 experts.
  const MoeBlock rows_bf16 = f;
  for (ExpertMat* w : {&f.gate_up, &f.up, &f.down}) {
    *w = {};
    w->blk.data = payload;
    w->blk.dtype = FLYX_DT_GGML_Q4_K;
    w->blk.q8 = true;
  }
  f.separate_gate_up = true;
  require(paged_pass_reads_tables(&m, f) && !paged_pass_gather_layer(&m, f),
          "a paged layer with separate gate and up matrices: its prompt passes read the tables and copy none");
  static const float bias[1] = {};
  f.act.bias = bias;
  require(!paged_pass_reads_tables(&m, f), "not with biased activations, whose GEMMs run an expert at a time");
  f.act.bias = nullptr;
  f.separate_gate_up = false;
  f.up = {};
  for (ExpertMat* w : {&f.gate_up, &f.down}) {
    *w = {};
    w->q = payload;
  }
  require(paged_pass_reads_tables(&m, f) && !paged_pass_gather_layer(&m, f),
          "a paged layer of NVFP4 experts: its prompt passes read the tables and copy none");
  f.inter = 200;
  require(!paged_pass_reads_tables(&m, f), "not where a matrix's inputs are no multiple of the grouped kernel's 64");
  f = rows_bf16;
  BackendOptions no_tables;
  no_tables.kernels.moe_tables = 0;
  flyx_bmodel apart(no_tables);
  apart.paged_weights.reset(new paged::PagedWeightsState());
  apart.paged_weights->migrated = true;
  require(!paged_pass_reads_tables(&apart, f), "without the tables no pass reads them");
}

// A gathered slice's host waits for its count of copies (paged_pass_gather.h) only where no other stream waits for
// the pass: not while the decode expert cache is live, whose turn (ExpertCacheTurn) the pass then holds.
void pass_count_wait_rule() {
  flyx_bmodel m;
  m.paged_weights.reset(new paged::PagedWeightsState());
  m.paged_weights->migrated = true;
  require(paged::pass_waits_for_counts(&m), "no expert cache live: a gathered slice's host may wait for its count");
  m.paged_weights->expert_cache.live_layers = 1;
  require(!paged::pass_waits_for_counts(&m), "the expert cache live: the pass holds its turn, so it never waits");
  m.paged_weights->expert_cache.live_layers = 0;
}

// prefill_workspace_minimum's floors for the staging the backend adds past what the file's activations declare, on
// models described on the host (no device memory, no kernel): decode-once weight staging from the width the
// tuning table first takes it, and 8-bit inputs a drafter's linears were given at load beside a target without any.
// Each floor is the real carve at the step's rows (prefill_max_workspace_bytes, carve_prefill_workspace), and
// every case the generic sizing already covers names 0: another GPU's table, tuning=defaults, a width below the
// crossover, a target with 8-bit inputs of its own, a drafter kept in float.
void prefill_floor_staging() {
  const int target = gemm_tuning_named("rtx5070ti");
  require(target >= 0, "the tuning tables name the RTX 5070 Ti");
  auto floor_of = [](flyx_bmodel& m, int rows, int kind, int enclosing = 0) {
    uint64_t bytes = 12345;
    require(prefill_workspace_minimum(&m, rows, enclosing, kind, &bytes) == 0, "the floor is quoted");
    return bytes;
  };
  const int non_layer[] = {FLYX_RES_STEP_EMBED, FLYX_RES_STEP_HEAD, FLYX_RES_STEP_DRAFTER_CONTEXT};

  // A multi-update layer outside the chunked scan takes float32 token rows even with fusion enabled.
  // The smaller ordinary GDN layer uses the same slot independently.
  {
    BackendOptions opt;
    opt.fusion = true;
    flyx_bmodel m(opt);
    m.hidden = 256;
    m.need.gdp = true;
    m.need.gdn_o = 256;
    GdnDims gd{4, 4, 64, 64, 4};
    gd.updates = 3;
    m.states.gdn = {GdnDims{1, 1, 128, 64, 4}, gd};
    for (int rows : {17, 256, 1024}) {
      const auto token = GdnBufs::prefill(std::max(rows, gdn_chunk_rows()), gd);
      const uint64_t layer = floor_of(m, rows, FLYX_RES_STEP_LAYER);
      require(layer >= token.floats() * sizeof(float) && layer == prefill_max_workspace_bytes(&m, rows, 0),
              "a non-chunked delta product's layer floor includes its float32 token set");
    }
  }

  // Decode-once: the IQ3_XXS MLP layer of decode_once_quote_dry_sizing (5070 Ti crossovers: gate|up 385, down 513).
  // Its 8-bit inputs are the file's (FLYX_ACT_Q8), so the generic sizing has q8 and load_q8 stays off; the staging
  // is the backend's alone.
  {
    BackendOptions tuned, untuned, other;
    tuned.kernels.tuning = target;
    untuned.kernels.tuning = -1;
    other.kernels.tuning = gemm_tuning_named("rtx5090");
    require(other.kernels.tuning >= 0, "the tuning tables name the RTX 5090");
    flyx_bmodel m(tuned), defaults(untuned), no_rule(other);
    describe_decode_once_mlp(m);
    describe_decode_once_mlp(defaults);
    describe_decode_once_mlp(no_rule);
    require(m.need.decode_once_from == 385 && defaults.need.decode_once_from == INT_MAX &&
                no_rule.need.decode_once_from == INT_MAX,
            "decode_once_from: the least crossover of the model's matrices, none without a rule for them");
    require(m.need.q8_target && !m.need.q8_drafter && !m.need.load_q8,
            "a target's own 8-bit inputs: q8 the file declares, no load-made staging");
    const size_t stage_gu = gemm_blocks_decode_once_codes_bytes(FLYX_DT_GGML_IQ3_XXS, 34816, 5120) +
                            gemm_blocks_decode_once_scales_bytes(FLYX_DT_GGML_IQ3_XXS, 34816, 5120);
    for (const int w : {1, 16, 17, 256, 384}) {
      require(floor_of(m, w, FLYX_RES_STEP_LAYER) == 0 && floor_of(m, w, -1) == 0,
              "below gate|up's crossover the generic sizing stands: no floor");
    }
    for (const int w : {385, 512, 513, 1024, 4096}) {
      const uint64_t layer = floor_of(m, w, FLYX_RES_STEP_LAYER);
      require(layer == prefill_max_workspace_bytes(&m, w, 0) &&
                  layer >= prefill_max_workspace_bytes(&defaults, w, 0) + stage_gu,
              "from the crossover a layer step's floor is the real carve, its decode-once staging in it");
      require(floor_of(m, w, -1) == layer, "any-kind names the layer floor");
      require(floor_of(m, w, FLYX_RES_STEP_LAYER, 2 * w) == prefill_max_workspace_bytes(&m, w, 2 * w),
              "a layer-major slice's floor is carved at its own rows inside its pass");
      for (const int kind : non_layer)
        require(floor_of(m, w, kind) == 0,
                "no hyper-connections, no drafter context: the other step kinds name no floor");
      require(floor_of(defaults, w, FLYX_RES_STEP_LAYER) == 0 && floor_of(no_rule, w, FLYX_RES_STEP_LAYER) == 0,
              "tuning=defaults and a GPU without the rule name no floor");
    }
    // A DSpark drafter's paged context carves the same scratch (carve_scratch_k): its step names its context carve
    // from the crossover, nothing below it.
    flyx_bmodel with_context(tuned);
    describe_decode_once_mlp(with_context);
    DSparkBlock ds;
    ds.hidden = 1024;
    ds.nh = 8;
    ds.nkv = 2;
    ds.hd = 128;
    ds.inter = 3072;
    ds.block = 8;
    ds.n_taps = 3;
    with_context.blocks.push_back(ds);
    with_context.need = row_needs(&with_context);
    require(with_context.need.q8 && with_context.need.decode_once_from == 385 && !with_context.need.load_q8,
            "the drafter block adds no 8-bit inputs of its own");
    require(floor_of(with_context, 384, FLYX_RES_STEP_DRAFTER_CONTEXT) == 0,
            "a drafter context below the crossover names no floor");
    require(floor_of(with_context, 385, FLYX_RES_STEP_DRAFTER_CONTEXT) ==
                carve_prefill_workspace(&with_context, 385, 0, WorkspaceOpKind::drafter_context, false, false, 0,
                                        nullptr, nullptr),
            "a drafter context from the crossover names its own carve");
    require(floor_of(with_context, 385, FLYX_RES_STEP_HEAD) == 0,
            "the head's one-row GEMM never takes decode-once: no head floor");
  }

  // Load-made 8-bit inputs of a drafter: a float target MLP beside a DSpark drafter whose layer's linears are Q8_0
  // blocks with 8-bit inputs (draft_weights=q8, auto beside GGML blocks, or packed blocks kept as stored).
  auto q8_lin = [](int rows) {
    Lin l;
    l.blk.push_back(BlockMat{reinterpret_cast<const uint8_t*>(0x1000), nullptr, FLYX_DT_GGML_Q8_0, rows, true});
    return l;
  };
  auto describe = [&](flyx_bmodel& m, bool drafter_q8, bool target_q8, bool file_q8_only = false) {
    m.hidden = 1024;
    m.max_ctx = 4096;
    MlpBlock mlp;
    mlp.hidden = 1024;
    mlp.inter = 4096;
    if (target_q8) {
      mlp.w_gu = q8_lin(2 * 4096);
      mlp.w_down = q8_lin(1024);
    }
    DSparkBlock ds;
    ds.hidden = 1024;
    ds.nh = 8;
    ds.nkv = 2;
    ds.hd = 128;
    ds.inter = 3072;
    ds.block = 8;
    ds.n_taps = 3;
    ds.first_layer = 2;
    ds.n_layers = 1;
    DSparkLayer layer;
    if (drafter_q8) {
      layer.w_qkv = q8_lin(1024 + 2 * 256);
      layer.w_o = q8_lin(1024);
      layer.w_gu = q8_lin(2 * 3072);
      layer.w_down = q8_lin(1024);
    }
    m.blocks = {mlp, ds, layer};
    m.drafter_blocks = {0, 1, 1};
    m.need = row_needs(&m);
    if (file_q8_only) m.need.q8 = false;  // what the generic sizing of a float target sees
  };
  {
    flyx_bmodel m, blind, kept, both;
    describe(m, true, false);
    describe(blind, true, false, true);
    describe(kept, false, false);
    describe(both, true, true);
    require(m.need.q8 && m.need.q8_drafter && !m.need.q8_target && m.need.load_q8,
            "a drafter's 8-bit inputs beside a float target: load-made staging");
    require(!kept.need.q8 && !kept.need.load_q8 && both.need.q8_target && both.need.q8_drafter &&
                !both.need.load_q8,
            "a float drafter, or a target with 8-bit inputs of its own: none the generic sizing misses");
    for (const int w : {1, 16, 17, 65, 512, 4096}) {
      const uint64_t layer = floor_of(m, w, FLYX_RES_STEP_LAYER);
      require(layer == prefill_max_workspace_bytes(&m, w, 0) && layer > 0,
              "load-made 8-bit staging: a layer step's floor is the real carve");
      // The scratch's 8-bit branch (q8 rows, 24 MiB of partial sums) against its bf16 one (rows x K twice beside a
      // float target's GLU): past 16 rows and up to some hundreds of rows the 8-bit one is the wider; at 4,096 rows
      // the bf16 branch covers it (launch.cu lay_out), so the floor is then the carve the generic sizing gives.
      if (w > 16 && w <= 512)
        require(layer > prefill_max_workspace_bytes(&blind, w, 0),
                "past 16 rows the 8-bit parts outgrow what a float target's sizing carves");
      require(floor_of(m, w, FLYX_RES_STEP_HEAD) ==
                  carve_prefill_workspace(&m, 1, 0, WorkspaceOpKind::head, true, false, 0, nullptr, nullptr),
              "the head step names its one-row GEMM's carve with the 8-bit staging");
      require(floor_of(m, w, FLYX_RES_STEP_DRAFTER_CONTEXT) ==
                  carve_prefill_workspace(&m, w, 0, WorkspaceOpKind::drafter_context, false, false, 0, nullptr,
                                          nullptr),
              "the drafter's paged context names its context carve");
      require(floor_of(m, w, FLYX_RES_STEP_EMBED) == 0, "no hyper-connections: the embedding step names none");
      for (flyx_bmodel* none : {&kept, &both})
        for (const int kind : {-1, int(FLYX_RES_STEP_LAYER), int(FLYX_RES_STEP_EMBED), int(FLYX_RES_STEP_HEAD),
                               int(FLYX_RES_STEP_DRAFTER_CONTEXT)})
          require(floor_of(*none, w, kind) == 0,
                  "a float drafter or a target's own 8-bit inputs name no floor");
    }
  }
}

// The workspace a sequence keeps for a prompt pass on its bound decode layout (bound_pass_rows) covers every op such
// a pass carves: the layers' (prefill_max_workspace_bytes), a DFlash drafter's paged context, whose tap stage of up to
// 256 rows of n_taps target rows can be the widest of them, and the head's last row.  A reserve sized on the layers
// alone is short where the context's carve is the widest, and the pass would fail (own_workspace).
void bound_pass_workspace() {
  const auto describe = [](flyx_bmodel& m) {
    m.hidden = 512;
    m.vocab = 4096;
    m.wide_rows = FLYX_MAX_ROWS;
    MlpBlock mlp;
    mlp.hidden = 512;
    mlp.inter = 1024;
    m.blocks.push_back(mlp);
    m.blocks.push_back(DFlashLayer{});
    DFlashBlock df;
    df.hidden = 512;
    df.nh = 8;
    df.nkv = 2;
    df.hd = 64;
    df.inter = 512;
    df.block = 8;
    df.n_taps = 8;
    df.target_hidden = 4096;
    df.first_layer = 1;
    df.n_layers = 1;
    m.blocks.push_back(df);
    m.drafters.set(DrafterKind::kDFlash, 2);
    m.need = row_needs(&m);
  };
  flyx_bmodel m;
  describe(m);
  bool context_widest = false;
  for (const int w : {1, 16, 17, 64, 255, 256, 1024}) {
    const size_t layers = prefill_max_workspace_bytes(&m, w, 0);
    const size_t context =
        carve_prefill_workspace(&m, w, 0, WorkspaceOpKind::drafter_context, false, false, 0, nullptr, nullptr);
    const size_t head = carve_prefill_workspace(&m, 1, 0, WorkspaceOpKind::head, true, false, 0, nullptr, nullptr);
    require(prefill_pass_workspace_bytes(&m, w) == std::max({layers, context, head}),
            "a pass's workspace is the widest of the layers', the drafter context's and the head's carves");
    context_widest = context_widest || context > layers;
  }
  require(context_widest, "the drafter's context carves more than the layers at some width");
  // The rows a sequence keeps room for are the ones its layout asks, no more than one pass of it takes, and none
  // without a paged runtime or where none are asked.
  BackendOptions o;
  flyx_bmodel sized(o);
  describe(sized);
  require(bound_pass_rows(&sized, 1024, 4096) == 0, "no paged runtime: no room kept");
  sized.paged.reset(new paged::PagedRuntime(/*device=*/-1, paged::kAllObjectClasses, {}, {},
                                            /*register_audit=*/false));
  require(bound_pass_rows(&sized, 1024, 4096) == 1024 && bound_pass_rows(&sized, 1024, 300) == 300 &&
              bound_pass_rows(&sized, 0, 4096) == 0,
          "the layout's rows, no wider than a pass of the sequence, none where it asks none");
}

// prefill_workspace_minimum's floor for NVFP4 experts whose inputs a prompt pass stages as bf16 rows of the whole pass
// (moe_nvfp4=1, or the default 2 where moe_w4a4 does not run: every GPU but sm_120a), which the models' sizing does
// not see: it quotes sm_120a's FP4 planes beside 256-row chunks (op_sizing::moe_stage_bytes).  Without it Inkling-2-Mini
// prompts of 6K tokens and more were refused at the pass on an RTX 3090, 4090 and 4070 Ti ("carves ... of workspace,
// past the ... its plan packed in the arena"), 5,760 bytes a row short.  A host-described layer of NVFP4 experts (no
// device memory, no kernel) names its real carve past 16 rows under mode 1, none under mode 0, and under mode 2 none
// exactly where moe_w4a4 runs.
void prefill_floor_nvfp4_pass_stage() {
  static const uint8_t planes[16] = {};
  auto describe = [](flyx_bmodel& m) {
    auto experts = [](int N) {
      ExpertMat w;
      w.n_experts = 8;
      w.N = N;
      w.q = planes;  // NVFP4 planes (row_needs: moe_nvfp4)
      return w;
    };
    MoeBlock f;
    f.hidden = 64;
    f.inter = 256;
    f.n_experts = 8;
    f.top_k = 8;
    f.gate_up = experts(2 * f.inter);
    f.down = experts(f.hidden);
    m.hidden = 64;
    m.blocks = {f};
    m.need = row_needs(&m);
  };
  auto floor_of = [](flyx_bmodel& m, int rows, int kind) {
    uint64_t bytes = 12345;
    require(prefill_workspace_minimum(&m, rows, 0, kind, &bytes) == 0, "the floor is quoted");
    return bytes;
  };
  BackendOptions o0, o1, o2;
  o0.kernels.moe_nvfp4 = 0;
  o1.kernels.moe_nvfp4 = 1;
  o2.kernels.moe_nvfp4 = 2;
  flyx_bmodel chunks(o0), whole(o1), fp4(o2);
  describe(chunks);
  describe(whole);
  describe(fp4);
  require(whole.need.moe_nvfp4 && !whole.need.load_q8, "NVFP4 experts, no load-made staging");
  for (const int w : {1, 16}) {
    for (flyx_bmodel* m : {&chunks, &whole, &fp4})
      require(floor_of(*m, w, FLYX_RES_STEP_LAYER) == 0, "16 rows or fewer are a round's: no floor");
  }
  for (const int w : {17, 256, 1024, 4096}) {
    const uint64_t layer = floor_of(whole, w, FLYX_RES_STEP_LAYER);
    require(layer == prefill_max_workspace_bytes(&whole, w, 0) && floor_of(whole, w, -1) == layer,
            "moe_nvfp4=1: a layer step's floor is the real carve, any-kind the same");
    require(layer >= uint64_t(w) * 8 * 256 * sizeof(bf16), "the carve holds the pass's top-k inputs in bf16");
    for (const int kind : {FLYX_RES_STEP_EMBED, FLYX_RES_STEP_HEAD, FLYX_RES_STEP_DRAFTER_CONTEXT})
      require(floor_of(whole, w, kind) == 0, "no hyper-connections, no drafter: the other step kinds name none");
    require(floor_of(chunks, w, FLYX_RES_STEP_LAYER) == 0, "moe_nvfp4=0 keeps 256-row chunks: no floor");
    require(floor_of(fp4, w, FLYX_RES_STEP_LAYER) ==
                (moe_w4a4_supported() ? 0 : prefill_max_workspace_bytes(&fp4, w, 0)),
            "moe_nvfp4=2: FP4 planes where moe_w4a4 runs (no floor), else mode 1's whole-pass bf16 (its carve)");
  }
}

// stack_run_end: the matrices lin_stack packs from a stack's members.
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

// An untied head of NVFP4 rows binds as the file's planes (HeadBlock::wn, no bf16 copy): the head_weights object
// measures the planes' bytes (probe_packed_weight_bytes' measure-only bind), its draft logits read the same planes, its
// 1-bit copy is made from them, and its fixups move both when the object moves.  A tied head, or a clustered assistant
// head (its pick gathers bf16 rows), keeps its bf16 rows.
void native_nvfp4_head() {
  constexpr int V = 1100, K = 128;  // past kDraftPickFloats tokens; two GGML NVFP4 blocks a row
  std::vector<uint8_t> file(size_t(V) * (K / 64) * 36);
  flyx_tensor_view head_view{"output.weight", FLYX_DT_GGML_NVFP4, 2, {V, K}, file.data(), file.size()};
  flyx_tensor_view table_view{"token_embd.weight", FLYX_DT_BF16, 2, {V, K}, nullptr, size_t(V) * K * 2};
  flyx_weight weights[2] = {{&head_view}, {&table_view}};
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_HEAD;
  blocks[0].head.hidden = K;
  blocks[0].head.vocab = V;
  blocks[0].head.w = 0;
  blocks[0].head.norm.w = -1;
  blocks[1].kind = FLYX_BLOCK_EMBED;
  blocks[1].embed.table = 1;
  blocks[1].embed.norm.w = -1;
  flyx_model_desc desc{};
  desc.n_weights = 2;
  desc.weights = weights;
  desc.n_blocks = 2;
  desc.blocks = blocks;
  desc.hidden = K;
  desc.vocab = V;
  BackendOptions options;
  flyx_bmodel m(options);
  m.hidden = K;
  auto bind_head = [&](size_t* bytes) {
    WeightLoader loader(&m, desc);
    SlabSink sink{};
    sink.measure_only = true;
    m.slab_sink = &sink;
    Block b = bind_single_block(loader, desc, 0, StateMap{}, DraftQuants{}, DraftQuant::kNone, nullptr, nullptr,
                                -1, nullptr);
    m.slab_sink = nullptr;
    *bytes = sink.cursor;
    return b;
  };
  auto align = [](size_t v) { return (v + 255) & ~size_t(255); };
  const size_t planes = align(align(size_t(V) * K / 2) + size_t(V) * K / 16) + size_t(V) * sizeof(float);
  const size_t widened = size_t(V) * K * sizeof(uint16_t);

  size_t bytes = 0;
  Block b = bind_head(&bytes);
  HeadBlock& h = std::get<HeadBlock>(b);
  require(!h.w && !h.wb.data && h.wn.q && h.wn.s && h.wn.rs && !h.wn.packed() && !h.wn.w,
          "an untied NVFP4 head binds as its planes, no bf16 copy");
  require(h.draft.q == h.wn.q && h.draft.s == h.wn.s && h.draft.rs == h.wn.rs, "its draft logits read the same planes");
  require(bytes == planes && bytes < widened / 3, "the head object measures the planes' bytes, not bf16's");
  require(want_sign_head(h, options), "its 1-bit copy is made from the planes");
  std::vector<PagedFixup> fixups;
  const auto* base = reinterpret_cast<const uint8_t*>(h.wn.q);  // the measure's first carve
  collect_block_slab_fixups(b, base, bytes, &fixups);
  std::vector<uint8_t> moved(bytes);
  for (const PagedFixup& f : fixups) f.set(moved.data() + f.offset);
  const size_t s_at = align(size_t(V) * K / 2), rs_at = align(s_at + size_t(V) * K / 16);
  require(fixups.size() == 6 && h.wn.q == moved.data() && h.wn.s == moved.data() + s_at &&
              reinterpret_cast<uint8_t*>(h.wn.rs) == moved.data() + rs_at && h.draft.q == h.wn.q &&
              h.draft.s == h.wn.s && h.draft.rs == h.wn.rs,
          "a moved head object moves the planes the head and its drafts read");

  blocks[1].embed.table = 0;  // tied: the embedding's table
  h = std::get<HeadBlock>(bind_head(&bytes));
  require(h.w && !h.wn.q && !h.draft.q && bytes == widened, "a tied NVFP4 head keeps its bf16 rows");
  blocks[1].embed.table = 1;

  blocks[2].kind = FLYX_BLOCK_KV_SHARED_MTP;  // a clustered assistant head
  blocks[2].kv_shared_mtp.head = 0;
  blocks[2].kv_shared_mtp.target_head = 0;
  blocks[2].kv_shared_mtp.centroids = 1;
  blocks[2].kv_shared_mtp.n_centroids = 16;
  desc.n_blocks = 3;
  h = std::get<HeadBlock>(bind_head(&bytes));
  require(h.w && !h.wn.q && bytes == widened, "a clustered assistant head keeps its bf16 rows");
}

// FLYX_GATE_SEPARATE stacks w_in as [q | k | v | gate] so shared-quant q/k/v merge into one contiguous BlockMat run
// (2 segments [Q4_K(q+k+v), IQ3_XXS(gate)] instead of 3), while fused-gate layouts (FLYX_GATE_AFTER_Q,
// FLYX_GATE_PER_HEAD) keep [q | gate | k | v], and dense + packed LoRA metadata follow [q, k, v, gate, o].
void separate_gate_qkv_packing() {
  constexpr int H = 256, NH = 4, NKV = 2, HD = 64, Q = NH * HD, KV = NKV * HD;
  std::deque<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  auto add_blk = [&](const char* name, int32_t dt, int rows, int cols) {
    const int32_t bv = flyx_block_values(dt), bb = flyx_block_bytes(dt);
    flyx_tensor_view v{};
    v.name = name;
    v.dtype = dt;
    v.ndim = 2;
    v.shape[0] = rows;
    v.shape[1] = cols;
    v.nbytes = uint64_t(rows) * uint64_t(cols / bv) * uint64_t(bb);
    views.push_back(v);
    weights.push_back(flyx_weight{&views.back(), nullptr, nullptr, FLYX_ACT_Q8, 0});
    return int(weights.size()) - 1;
  };
  auto add_mat = [&](const char* name, int32_t dt, int rows, int cols) {
    flyx_tensor_view v{};
    v.name = name;
    v.dtype = dt;
    v.ndim = 2;
    v.shape[0] = rows;
    v.shape[1] = cols;
    v.nbytes = flyx_dtype_is_lora_packed(dt) ? uint64_t(rows) * uint64_t(flyx_lora_packed_row_bytes(dt, cols))
                                             : uint64_t(rows) * uint64_t(cols) * 2ull;
    views.push_back(v);
    weights.push_back(flyx_weight{&views.back(), nullptr, nullptr, FLYX_ACT_FORMAT, 0});
    return int(weights.size()) - 1;
  };
  auto add_vec = [&](const char* name, int n) {
    flyx_tensor_view v{};
    v.name = name;
    v.dtype = FLYX_DT_F32;
    v.ndim = 1;
    v.shape[0] = n;
    v.nbytes = uint64_t(n) * sizeof(float);
    views.push_back(v);
    weights.push_back(flyx_weight{&views.back(), nullptr, nullptr, FLYX_ACT_FORMAT, 0});
    return int(weights.size()) - 1;
  };

  const int w_norm = add_vec("attn_norm.weight", H);
  const int w_qnorm = add_vec("attn_q_norm.weight", HD);
  const int w_knorm = add_vec("attn_k_norm.weight", HD);
  const int w_q = add_blk("attn_q.weight", FLYX_DT_GGML_Q4_K, Q, H);
  const int w_q_fused = add_blk("attn_q_fused.weight", FLYX_DT_GGML_Q4_K, 2 * Q, H);
  const int w_k = add_blk("attn_k.weight", FLYX_DT_GGML_Q4_K, KV, H);
  const int w_v = add_blk("attn_v.weight", FLYX_DT_GGML_Q4_K, KV, H);
  const int w_gate = add_blk("attn_gate.weight", FLYX_DT_GGML_IQ3_XXS, Q, H);
  const int w_o = add_blk("attn_output.weight", FLYX_DT_GGML_Q4_K, H, Q);

  flyx_state kv{};
  kv.kind = FLYX_STATE_KV;
  kv.layers = 1;
  kv.n_kv = NKV;
  kv.head_dim = HD;

  auto make_attn = [&](int gate_mode, int rope_kind, int rot_dim) {
    flyx_block blk{};
    blk.kind = FLYX_BLOCK_ATTN;
    flyx_attn_block& a = blk.attn;
    a.hidden = H;
    a.n_heads = NH;
    a.n_kv = NKV;
    a.head_dim = HD;
    a.rot_dim = rot_dim;
    a.gate = gate_mode;
    a.theta = 10000.0;
    a.norm = flyx_norm{w_norm, 0, 0.0, 1e-6};
    a.q_norm = flyx_norm{w_qnorm, 0, 0.0, 1e-6};
    a.k_norm = flyx_norm{w_knorm, 0, 0.0, 1e-6};
    a.post_norm = flyx_norm{-1, 0, 0.0, 1e-6};
    a.q = (gate_mode == FLYX_GATE_AFTER_Q || gate_mode == FLYX_GATE_PER_HEAD) ? w_q_fused : w_q;
    a.k = w_k;
    a.v = w_v;
    a.o = w_o;
    a.kv = 0;
    a.q_b = a.k_b = a.v_b = a.o_b = a.sinks = -1;
    a.index_q = a.index_k = a.index_state = a.index_w = -1;
    a.index_q_norm = a.index_k_norm = flyx_norm{-1, 0, 0.0, 1e-6};
    a.index_q_in = a.index_k_out = flyx_vnorm{0, -1, -1, 0, 0.0, 0.0};
    a.rope_kind = rope_kind;
    a.gate_w = gate_mode == FLYX_GATE_SEPARATE ? w_gate : -1;
    for (int i = 0; i < 4; ++i) a.lora[i] = flyx_lora{-1, -1, 0, 0.f, -1, -1, 0, 0};
    a.gate_lora = flyx_lora{-1, -1, 0, 0.f, -1, -1, 0, 0};
    return blk;
  };
  auto bind_attn = [&](flyx_block blk) -> AttnBlock {
    flyx_model_desc desc{};
    desc.hidden = H;
    desc.vocab = 64;
    desc.n_weights = int32_t(weights.size());
    desc.weights = weights.data();
    desc.n_states = 1;
    desc.states = &kv;
    desc.n_blocks = 1;
    desc.blocks = &blk;
    BackendOptions opts;
    flyx_bmodel m(opts);
    m.hidden = H;
    const StateMap sm = bind_states(&m, desc);
    WeightLoader loader(&m, desc);
    SlabSink sink{};
    sink.measure_only = true;
    m.slab_sink = &sink;
    Block bound = bind_single_block(loader, desc, 0, sm, DraftQuants{}, DraftQuant::kNone, nullptr, nullptr, -1,
                                    nullptr);
    m.slab_sink = nullptr;
    return std::get<AttnBlock>(bound);
  };

  // 1. Muse Glimmer separate gate (both sliding interleaved RoPE and global NoPE): q|k|v merge into one Q4_K run.
  for (int rot : {HD, 0}) {
    const AttnBlock a = bind_attn(make_attn(FLYX_GATE_SEPARATE, FLYX_ROPE_INTERLEAVED, rot));
    require(a.gate && a.separate_gate, "FLYX_GATE_SEPARATE sets gate and separate_gate");
    require(a.w_in.blk.size() == 2 && a.w_in.blk[0].dtype == FLYX_DT_GGML_Q4_K && a.w_in.blk[0].rows == Q + 2 * KV &&
                a.w_in.blk[1].dtype == FLYX_DT_GGML_IQ3_XXS && a.w_in.blk[1].rows == Q,
            "FLYX_GATE_SEPARATE merges q|k|v into one Q4_K segment followed by IQ3_XXS gate (2 segments, not 3)");
    require(a.k_off() == Q && a.v_off() == Q + KV && a.gate_off() == Q + 2 * KV && a.n_in() == 2 * Q + 2 * KV,
            "FLYX_GATE_SEPARATE column offsets match [q | k | v | gate]");
  }

  // 2. Dense BF16 LoRA on FLYX_GATE_SEPARATE: upload order [q, k, v, gate, o] matches w_in.
  {
    flyx_block blk = make_attn(FLYX_GATE_SEPARATE, FLYX_ROPE_INTERLEAVED, HD);
    auto bf16_lora = [&](int r, int in_d, int out_d, float s) {
      return flyx_lora{add_mat("a", FLYX_DT_BF16, r, in_d), add_mat("b", FLYX_DT_BF16, out_d, r), r, s, -1, -1, 0, 0};
    };
    blk.attn.lora[FLYX_LIN_Q] = bf16_lora(3, H, Q, 2.f);
    blk.attn.lora[FLYX_LIN_V] = bf16_lora(16, H, KV, 0.5f);
    blk.attn.gate_lora = bf16_lora(5, H, Q, 1.25f);
    blk.attn.lora[FLYX_LIN_O] = bf16_lora(9, Q, H, 1.5f);
    const AttnBlock a = bind_attn(blk);
    require(!a.lora.packed && a.lora.n_in == 4 && a.lora.in_rank == 32 && a.lora.out_rank == 16 &&
                a.out_lora_index() == 4,
            "FLYX_GATE_SEPARATE dense LoRA totals");
    require(a.lora.rank[0] == 8 && a.lora.rank[1] == 0 && a.lora.rank[2] == 16 && a.lora.rank[3] == 8 &&
                a.lora.rank[4] == 16 && a.lora.u_off[0] == 0 && a.lora.u_off[1] == 8 && a.lora.u_off[2] == 8 &&
                a.lora.u_off[3] == 24 && a.lora.scale[0] == 2.f && a.lora.scale[2] == 0.5f &&
                a.lora.scale[3] == 1.25f && a.lora.scale[4] == 1.5f,
            "FLYX_GATE_SEPARATE dense LoRA follows [q, k, v, gate, o] order");
  }

  // 3. Packed 4-bit + 8-bit LoRA on FLYX_GATE_SEPARATE: upload order [q, k, v, gate, o] matches w_in.
  {
    flyx_block blk = make_attn(FLYX_GATE_SEPARATE, FLYX_ROPE_INTERLEAVED, HD);
    auto p48_lora = [&](int r4, int r8, int in_d, int out_d, float s) {
      if (r4 == 0)
        return flyx_lora{add_mat("a8", FLYX_DT_LORA_Q8_64, r8, in_d), add_mat("b8", FLYX_DT_LORA_Q8_64, r8, out_d), r8,
                         s, -1, -1, 0, 0};
      const int a4 = add_mat("a4", FLYX_DT_LORA_Q4_64, r4, in_d), b4 = add_mat("b4", FLYX_DT_LORA_Q4_64, r4, out_d);
      if (r8 == 0) return flyx_lora{a4, b4, r4, s, -1, -1, 0, 0};
      return flyx_lora{a4, b4, r4, s, add_mat("a8", FLYX_DT_LORA_Q8_64, r8, in_d),
                       add_mat("b8", FLYX_DT_LORA_Q8_64, r8, out_d), r8, 0};
    };
    blk.attn.lora[FLYX_LIN_Q] = p48_lora(3, 1, H, Q, 2.f);
    blk.attn.lora[FLYX_LIN_V] = p48_lora(0, 2, H, KV, 0.5f);
    blk.attn.gate_lora = p48_lora(5, 0, H, Q, 1.25f);
    blk.attn.lora[FLYX_LIN_O] = p48_lora(4, 1, Q, H, 1.5f);
    const AttnBlock a = bind_attn(blk);
    require(a.lora.packed && a.lora.n_in == 4 && a.lora.in_rank4 == 8 && a.lora.in_rank8 == 3 && a.lora.in_rank == 11 &&
                a.lora.out_rank4 == 4 && a.lora.out_rank8 == 1 && a.out_lora_index() == 4,
            "FLYX_GATE_SEPARATE packed LoRA totals");
    require(a.lora.rank4[0] == 3 && a.lora.rank8[0] == 1 && a.lora.rank[1] == 0 && a.lora.rank4[2] == 0 &&
                a.lora.rank8[2] == 2 && a.lora.rank4[3] == 5 && a.lora.rank8[3] == 0 && a.lora.u_off4[0] == 0 &&
                a.lora.u_off4[1] == 3 && a.lora.u_off4[2] == 3 && a.lora.u_off4[3] == 3 && a.lora.u_off8[0] == 0 &&
                a.lora.u_off8[1] == 1 && a.lora.u_off8[2] == 1 && a.lora.u_off8[3] == 3,
            "FLYX_GATE_SEPARATE packed LoRA follows [q, k, v, gate, o] order");
  }

  // 4. Fused gate layouts (FLYX_GATE_AFTER_Q, FLYX_GATE_PER_HEAD) keep [q | gate | k | v] untouched.
  for (int gm : {int(FLYX_GATE_AFTER_Q), int(FLYX_GATE_PER_HEAD)}) {
    const AttnBlock a = bind_attn(make_attn(gm, FLYX_ROPE_PLAIN, HD));
    require(a.gate && !a.separate_gate && a.w_in.blk.size() == 1 && a.w_in.blk[0].rows == 2 * Q + 2 * KV &&
                a.k_off() == 2 * Q && a.v_off() == 2 * Q + KV && a.gate_off() == Q && a.n_in() == 2 * Q + 2 * KV,
            "fused gate modes keep [q | gate | k | v] layout untouched");
  }

  // 5. Ungated attention and v_from_k offset invariants.
  {
    const AttnBlock a = bind_attn(make_attn(FLYX_GATE_NONE, FLYX_ROPE_PLAIN, HD));
    require(!a.gate && !a.separate_gate && a.k_off() == Q && a.v_off() == Q + KV && a.n_in() == Q + 2 * KV,
            "ungated attention offsets untouched");
    AttnBlock sep_vfk = a;
    sep_vfk.gate = true;
    sep_vfk.separate_gate = true;
    sep_vfk.v_from_k = true;
    require(sep_vfk.k_off() == Q && sep_vfk.v_off() == Q && sep_vfk.gate_off() == Q + KV &&
                sep_vfk.n_in() == 2 * Q + KV,
            "separate gate + v_from_k offsets keep gate after k");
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

const char* const kAliasNames[] = {"FLYX_SC_CLUSTER", "FLYX_WARM", "FLYX_EXPERT_PREFETCH", "FLYX_GUESS",
                                   "FLYX_SIDE_LOOP_MSG", "FLYX_SIDE_COMPANION", "FLYX_SIDE_KV"};

// The options a load gets from the legacy environment spellings and its options text (resolve_options).
BackendOptions resolved(const char* text, std::vector<std::pair<const char*, const char*>> env) {
  g_env = std::move(env);
  BackendOptions o;
  std::string err;
  const bool ok = resolve_options(text, &o, &err, fake_env);
  require(ok, err.c_str());
  return o;
}

// The options' values that ask for kernels a release build leaves out (with_candidates): taken in a build with the
// tuning candidates, refused in another, saying what gives them.
void candidate_values() {
  for (const char* text : {"rows_attention=cores", "rows_attention_parts=1", "rows_attention_parts=3",
                           "rows_attention_q=fp8", "sc_cluster=4", "attn_full_tiles=0", "qsa_union=f16",
                           "index_prec=fp32", "index_prec=fp16"}) {
    BackendOptions o;
    std::string err;
    const bool ok = parse_options(text, &o, &err);
    if (FLYX_TUNE_CANDIDATES)
      require(ok, (std::string(text) + ": " + err).c_str());
    else
      require(!ok && err == std::string(text) +
                                " is not compiled in this build (configure with -DFLYX_TUNE_CANDIDATES=ON)",
              (std::string(text) + " in a release build: " + err).c_str());
  }
}

bool kernel_defaults(const KernelOptions& k) {
  const KernelOptions def;
  return k.sc_cluster == 8 && def.sc_cluster == 8 && k.warm == 23 && def.warm == 23 &&
         k.expert_prefetch == 2 && def.expert_prefetch == 2 && k.guess == 5 && def.guess == 5 && k.guess_k == 4 &&
         def.guess_k == 4 && k.side_loop_msg && k.side_companion && k.side_kv;
}

// The seven options' environment spellings: unset, empty or not an integer leave the defaults (an empty value read as 0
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

  // a release build has no clusters of 4 (FLYX_TUNE_CANDIDATES off): one block
  const int cluster = FLYX_TUNE_CANDIDATES ? 4 : 1;
  const KernelOptions set = resolved(nullptr, {{"FLYX_SC_CLUSTER", "4"}, {"FLYX_WARM", "0"},
                                               {"FLYX_EXPERT_PREFETCH", "0"}, {"FLYX_GUESS", "0"},
                                               {"FLYX_SIDE_LOOP_MSG", "0"}, {"FLYX_SIDE_COMPANION", "0"},
                                               {"FLYX_SIDE_KV", "0"}})
                                .kernels;
  require(set.sc_cluster == cluster && set.warm == 0 && set.expert_prefetch == 0 && set.guess == 0 &&
              !set.side_loop_msg && !set.side_companion && !set.side_kv,
          "every variable read");
  // The integers' old meanings, in the options' values.
  const KernelOptions old = resolved(nullptr, {{"FLYX_SC_CLUSTER", "2"}, {"FLYX_WARM", "-1"},
                                               {"FLYX_EXPERT_PREFETCH", "5"}, {"FLYX_GUESS", "21"},
                                               {"FLYX_SIDE_LOOP_MSG", "2"}})
                                .kernels;
  require(old.sc_cluster == 1 && old.warm == kWarmAll && old.expert_prefetch == 1 && old.guess == 5 &&
              old.side_loop_msg,
          "integers keep their old meanings");
  require(resolved(nullptr, {{"FLYX_SC_CLUSTER", "8"}, {"FLYX_GUESS", "-4"}}).kernels.guess == 0, "a negative guess");

  // The options given override the variables, whichever way.
  const BackendOptions over =
      resolved("sc_cluster=8,warm=16,expert_prefetch=2,guess=9,guess_k=3,side_kv=1",
               {{"FLYX_SC_CLUSTER", "1"}, {"FLYX_WARM", "0"}, {"FLYX_EXPERT_PREFETCH", "0"},
                {"FLYX_GUESS", "0"}, {"FLYX_SIDE_KV", "0"}});
  const KernelOptions& k = over.kernels;
  require(k.sc_cluster == 8 && k.warm == 16 && k.expert_prefetch == 2 && k.guess == 9 &&
              k.guess_k == 3 && k.side_kv,
          "options override the variables");
  require(describe(over) == "warm=16,guess=9,guess_k=3", "the options describe what differs from the defaults");
  const KernelOptions given = resolved("sc_cluster=1,warm=0,side_companion=0", empty).kernels;
  require(given.sc_cluster == 1 && given.warm == 0 && !given.side_companion, "options beside empty variables");

  // Only automatic placement with no explicit share may price a cache handoff.
  for (const auto& [text, want] : {std::pair{"expert_path=auto", true}, std::pair{"expert_path=mapped", false},
                                   std::pair{"expert_path=hybrid", false}, std::pair{"expert_cache_cpu_share=0", false},
                                   std::pair{"expert_cache_cpu_share=500", false},
                                   std::pair{"expert_cache=0", false}, std::pair{"moe_tables=0", false}}) {
    BackendOptions o;
    std::string err;
    require(parse_options(text, &o, &err), text);
    const flyx_bmodel m(o);
    require(paged::cache_split_auto(&m) == want, text);
  }
  // expert_cache_cpu_share: thousandths.
  for (const auto& [text, want] : {std::pair{"expert_cache_cpu_share=0", 0}, std::pair{"expert_cache_cpu_share=1000", 1000},
                                   std::pair{"expert_cache_cpu_share=1001", -1},
                                   std::pair{"expert_cache_cpu_share=-1", -1}}) {
    BackendOptions o;
    std::string err;
    require(parse_options(text, &o, &err) == (want >= 0) && (want < 0 || o.expert_cache_cpu_share == want), text);
  }
  // A value an option does not take is refused with those it does; a name of the same value reads back as the first
  // one, and an option a load may set is described wherever it was given.
  for (const auto& [text, why] :
       {std::pair{"embed=disk", "embed takes auto, host or gpu, not \"disk\""},
        std::pair{"graphs=2", "graphs takes 0 or 1, not \"2\""},
        std::pair{"stage_blocks=0", "stage_blocks takes 1 or more"}, std::pair{"guess=16", "guess takes 0 to 15"}}) {
    BackendOptions o;
    std::string err;
    require(!parse_options(text, &o, &err) && err == why, err.c_str());
  }
  require(describe(resolved("vision=cpu,qsa_host_store=0,pdl=0,moe_pairs_f16=0", {})) ==
              "pdl=0,vision=host,moe_pairs_f16=0,qsa_host_store=exact",
          "options are described by one name a value, and those given at their default too");
  // ple_unpinned names what a PLE table placed in host memory becomes where it finds no page-locked room; unset, the
  // open's placement decides (bind.cpp: read from its file under FLYX_PLE_AUTO, a copy under FLYX_PLE_HOST).
  require(BackendOptions{}.ple_unpinned == -1, "ple_unpinned left to the open's placement by default");
  for (const auto& [text, want] : {std::pair{"ple_unpinned=copy", 0}, std::pair{"ple_unpinned=file", 1}}) {
    const BackendOptions o = resolved(text, {});
    require(o.ple_unpinned == want && describe(o) == text, text);
  }

  // moe_nvfp4_rounds names the NVFP4 rounds' kernels; auto, the default, leaves them to the load
  // (resolve_nvfp4_decode), the tensor cores until then.  A name given pins it, and the description says so; auto again
  // unpins it.
  require(KernelOptions{}.moe_nvfp4_rounds == kNvfp4RoundsMma && !BackendOptions{}.nvfp4_rounds_given &&
              !BackendOptions{}.moe_situ_given,
          "NVFP4 decode options left to the load by default");
  for (const auto& [text, want, says] :
       {std::tuple{"moe_nvfp4_rounds=q8", kNvfp4RoundsQ8, "moe_nvfp4_rounds=q8"},
        std::tuple{"moe_nvfp4_rounds=mma", kNvfp4RoundsMma, "moe_nvfp4_rounds=mma"},
        std::tuple{"moe_nvfp4_rounds=q8,moe_nvfp4_rounds=mma", kNvfp4RoundsMma, "moe_nvfp4_rounds=mma"},
        std::tuple{"moe_nvfp4_rounds=q8,moe_nvfp4_rounds=auto", kNvfp4RoundsMma, "defaults"},
        std::tuple{"moe_nvfp4_rounds=auto", kNvfp4RoundsMma, "defaults"}}) {
    const BackendOptions o = resolved(text, {});
    require(o.kernels.moe_nvfp4_rounds == want && o.nvfp4_rounds_given == (std::strcmp(says, "defaults") != 0) &&
                describe(o) == says,
            text);
  }
  for (const auto& [text, exact, says] : {std::tuple{"moe_situ=exact", true, "moe_situ=exact"},
                                          std::tuple{"moe_situ=fast", false, "moe_situ=fast"},
                                          std::tuple{"moe_situ=exact,moe_situ=auto", false, "defaults"}}) {
    const BackendOptions o = resolved(text, {});
    require((o.kernels.moe_situ == kSituExact) == exact && describe(o) == says, text);
  }
  // expert_path=exact (the engine's pick beside a named drafter): the hybrid under the rounds the options name, under
  // the q8 rounds where they name none, and the mapped path under the tensor cores'; wherever the text names them.  The
  // rest of the backend sees mapped or hybrid, and its description reads back to the same options.
  for (const auto& [text, path, rounds] :
       {std::tuple{"expert_path=exact", 2, kNvfp4RoundsQ8},
        std::tuple{"expert_path=exact,moe_nvfp4_rounds=mma", 1, kNvfp4RoundsMma},
        std::tuple{"moe_nvfp4_rounds=mma,expert_path=exact", 1, kNvfp4RoundsMma},
        std::tuple{"expert_path=exact,moe_nvfp4_rounds=q8", 2, kNvfp4RoundsQ8}}) {
    const BackendOptions o = resolved(text, {});
    const BackendOptions again = resolved(describe(o).c_str(), {});
    require(o.expert_path == path && o.kernels.moe_nvfp4_rounds == rounds && o.nvfp4_rounds_given &&
                describe(o).find(path == 1 ? "expert_path=mapped" : "expert_path=hybrid") != std::string::npos &&
                again.expert_path == path && again.kernels.moe_nvfp4_rounds == rounds,
            text);
  }

  // The load's NVFP4 decode (resolve_nvfp4_decode): the q8exact bundle (q8 rounds, exact SiTU) on an NVFP4 expert file
  // (GGUF NVFP4 experts, Q8_0 beside them), the defaults before it on a file of other GGML experts (UD-Q2_K_XL's Q2_K
  // gate|up beside NVFP4 down); a given option keeps its value and the rest follow the bundle only where it holds.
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
      return std::tuple{o.kernels.moe_nvfp4_rounds, o.kernels.moe_situ == kSituExact, o.kernels.moe_pairs_f16, why};
    };
    using Want = std::tuple<int, bool, bool>;
    auto is = [](const auto& got, Want want) {
      return std::get<0>(got) == std::get<0>(want) && std::get<1>(got) == std::get<1>(want) &&
             std::get<2>(got) == std::get<2>(want);
    };
    const Want q8exact{kNvfp4RoundsQ8, true, true}, before{kNvfp4RoundsMma, false, false};
    layers(FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q8_0);
    require(is(load(""), q8exact) && std::get<3>(load("")).rfind("q8exact", 0) == 0,
            "NVFP4 decode: an NVFP4 expert file (NVFP4 and Q8_0 experts) takes q8exact and moe_pairs_f16 by default");
    weights[2].activations = FLYX_ACT_FORMAT;
    require(is(load(""), q8exact) && std::get<3>(load("")).rfind("not q8exact", 0) == 0,
            "NVFP4 decode: exact Q8_0 inputs keep the GPU defaults without the q8exact bundle");
    weights[2].activations = FLYX_ACT_Q8;
    require(is(load("blocks=bf16"), q8exact) && std::get<3>(load("blocks=bf16")).rfind("not q8exact", 0) == 0,
            "NVFP4 decode: a Q8_0 projection expanded to BF16 leaves the q8exact bundle");
    require(is(load("moe_nvfp4_rounds=mma"), {kNvfp4RoundsMma, false, true}) &&
                is(load("moe_situ=fast"), {kNvfp4RoundsQ8, false, true}) &&
                is(load("expert_path=mapped"), q8exact) &&
                is(load("expert_path=mapped,moe_situ=fast"), {kNvfp4RoundsQ8, false, true}) &&
                is(load("moe_nvfp4_rounds=q8"), q8exact) &&
                is(load("moe_pairs_f16=0"), {kNvfp4RoundsQ8, true, false}) && is(load("moe_pairs_f16=auto"), q8exact),
            "NVFP4 decode: a given option keeps its value; the rest follow the bundle only where it holds");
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
      require(is(load(""), before) && std::get<3>(load("")).empty() &&
                  is(load("moe_nvfp4_rounds=q8"), {kNvfp4RoundsQ8, false, false}) &&
                  is(load("moe_pairs_f16=1"), {kNvfp4RoundsMma, false, true}) &&
                  is(load("moe_pairs_f16=auto"), before),
              (std::string("NVFP4 decode: the defaults before the q8exact bundle, and no exact SiTU or auto f16 pairs: ") + what)
                  .c_str());
    }
    // Experts held as bf16 rows (the file's, or its blocks unpacked) take the exact SiTU, which the CPU's rounds of
    // them compute too, and nothing else of the bundle; a given moe_situ stays.
    for (auto& v : views) v.ndim = 3, v.shape[0] = 2, v.shape[1] = v.shape[2] = 256;
    const Want exact_rows{kNvfp4RoundsMma, true, false};
    layers(FLYX_DT_BF16, FLYX_DT_BF16, FLYX_DT_F32, FLYX_DT_BF16);
    require(is(load(""), exact_rows) && std::get<3>(load("")).rfind("experts held as bf16 rows", 0) == 0 &&
                is(load("moe_situ=fast"), before),
            "NVFP4 decode: experts held as bf16 rows take the exact SiTU unless moe_situ is given");
    layers(FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q8_0, FLYX_DT_BF16, FLYX_DT_BF16);
    require(is(load(""), before) && is(load("blocks=bf16"), exact_rows),
            "NVFP4 decode: Q8_0 experts beside bf16 ones only where blocks=bf16 unpacks them");
    layers(FLYX_DT_BF16, FLYX_DT_BF16, FLYX_DT_BF16, FLYX_DT_GGML_Q4_K);
    const bool q4k_blocks = !std::get<1>(load(""));
    views[3].shape[2] = 64;  // no whole block of Q4_K's 256 values: held as bf16 rows
    require(q4k_blocks && is(load(""), exact_rows), "NVFP4 decode: blocks wider than their rows are bf16 rows");
    layers(FLYX_DT_BF16, FLYX_DT_BF16, FLYX_DT_BF16, FLYX_DT_BF16);
    const auto one = [&](auto change) {  // whether the exact SiTU is the default with one block's experts changed
      const flyx_moe_block kept = blocks[1].moe;
      change(blocks[1].moe);
      const bool exact = is(load(""), exact_rows);
      blocks[1].moe = kept;
      return exact;
    };
    require(one([](auto& f) { f.act = FLYX_MOE_SITU; }) && one([](auto& f) { f.act = FLYX_MOE_GELU_TANH; }) &&
                one([](auto& f) { f.gate = f.up = f.gate_up, f.gate_up = -1; }),
            "NVFP4 decode: bf16 rows of SiTU or GELU, and a gate and an up stored apart, take the exact activation");
    require(!one([](auto& f) { f.act = FLYX_MOE_SWIGLU_OAI; }) && !one([](auto& f) { f.down_b = 0; }) &&
                !one([](auto& f) { f.latent = 32; }),
            "NVFP4 decode: bf16 rows the CPU does not compute (the clamped SwiGLU, biases, latent experts) keep the "
            "fast one");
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
                  o.kernels.moe_pairs_f16 && why.rfind("q8exact", 0) == 0,
              "NVFP4 decode: separate_gate_up NVFP4 blocks resolve to q8exact and moe_pairs_f16");
    }
  }

  // moe_down_half: default (-1), off (0), and 1|2|4 (when compiled across all half-capable types and row bands).
  {
    require(KernelOptions{}.moe_down_half == -1, "moe_down_half defaults to -1");
    const BackendOptions def = resolved("moe_down_half=default", {});
    require(def.kernels.moe_down_half == -1 && describe(def) == "defaults", "moe_down_half=default");
    const BackendOptions off = resolved("moe_down_half=off", {});
    require(off.kernels.moe_down_half == 0 && describe(off) == "moe_down_half=off", "moe_down_half=off");
    const BackendOptions reset = resolved("moe_down_half=off,moe_down_half=default", {});
    require(reset.kernels.moe_down_half == -1 && describe(reset) == "defaults", "moe_down_half reset to default");
    for (const auto& [text, want] : {std::pair{"moe_down_half=1", 1}, std::pair{"moe_down_half=2", 2},
                                     std::pair{"moe_down_half=4", 4}}) {
      BackendOptions o;
      std::string err;
      const bool ok = parse_options(text, &o, &err);
      bool all_compiled = true;
      for (int dtype : kMoeDp4aHalfTypes)
        for (int r : {1, 2}) all_compiled = all_compiled && moe_down_half_compiled(dtype, want, r);
#if FLYX_TUNE_CANDIDATES
      require(all_compiled && ok && o.kernels.moe_down_half == want && describe(o) == text,
              (std::string(text) + ": " + err).c_str());
#else
      if (all_compiled)
        require(ok && o.kernels.moe_down_half == want && describe(o) == text, (std::string(text) + ": " + err).c_str());
      else
        require(!ok && err.find("FLYX_TUNE_CANDIDATES=ON") != std::string::npos, (std::string(text) + ": " + err).c_str());
#endif
    }

    // Synthetic MoeDownRule table lookup: K <= 512 half-warp selection, K > 512 fallback, moe_down_half=off skipping
    // half-warp rules, default C = 2 preservation on 32-value tables-free types, and option override precedence.
    constexpr int kInf = std::numeric_limits<int>::max();
    constexpr int kOrig = tables::kMoeDp4aOriginal;
    constexpr int kCfg2x2 = 4, kCfg4x1 = 5;
    static_assert(FLYX_MOE_DP4A_COUNT > kCfg4x1, "synthetic configs assume standard moe_dp4a indices");
    constexpr tables::MoeDownRule kSyn[] = {
        {0, FLYX_DT_GGML_IQ3_XXS, 1, 1, 512, -1, 2},
        {0, FLYX_DT_GGML_IQ3_XXS, 1, kInf, 512, -1, 4},
        {0, FLYX_DT_GGML_IQ3_XXS, 1, 1, kInf, kCfg2x2, 0},
        {0, FLYX_DT_GGML_IQ3_XXS, 1, kInf, kInf, kCfg4x1, 0},
        {0, FLYX_DT_GGML_Q4_K, 1, kInf, 256, -1, 1},
        {0, FLYX_DT_GGML_Q4_K, 1, kInf, 512, -1, 4},
        {0, FLYX_DT_GGML_Q4_K, 1, kInf, kInf, kCfg4x1, 0},
        {0, FLYX_DT_GGML_Q4_0, 1, kInf, 512, -1, 4},
        {0, FLYX_DT_GGML_Q4_0, 1, kInf, kInf, kOrig, 0},
        {0, FLYX_DT_GGML_Q8_0, 1, 1, kInf, kCfg2x2, 0},
        {0, FLYX_DT_GGML_Q8_0, 1, kInf, kInf, kOrig, 0},
        {0, -1, 1, kInf, kInf, kOrig, 0},
    };
    constexpr size_t kSynN = sizeof(kSyn) / sizeof(kSyn[0]);
    // IQ3_XXS: r=1 -> half2, r>=2 -> half4 at K<=512; K>512 falls back to 2x2 / 4x1; off skips half rules.
    require(moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 1, 512) == 2 &&
                moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 8, 512) == 4 &&
                moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 1, 513) == 0 &&
                moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 8, 1152) == 0 &&
                moe_down_match_rules(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 1, 1152, true).cfg == kCfg2x2 &&
                moe_down_match_rules(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 8, 1152, true).cfg == kCfg4x1 &&
                moe_down_match_rules(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 1, 512, false).cfg == kCfg2x2 &&
                moe_down_match_rules(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 8, 512, false).cfg == kCfg4x1,
            "moe_down synthetic IQ3_XXS half-warp + K>512 + off fallback");
    // Q4_K: k_max=256 -> half1, k_max=512 -> half4, K>512 -> full-warp 4x1.
    require(moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q4_K, 4, 256) == 1 &&
                moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q4_K, 4, 512) == 4 &&
                moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q4_K, 4, 513) == 0 &&
                moe_down_match_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q4_K, 4, 512, false).cfg == kCfg4x1,
            "moe_down synthetic Q4_K tiered k_max=256/512");
    // Q4_0 (32-value tables-free): table half4 overrides default C=2 at K<=512, K>512 falls back to original.
    require(moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q4_0, 4, 512) == 4 &&
                moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q4_0, 4, 513) == 0 &&
                moe_down_match_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q4_0, 4, 512, false).cfg == kOrig,
            "moe_down synthetic Q4_0 half4 + original fallback");
    // Q8_0: explicit r=1 full-warp 2x2 disables default half2; r>=2 original keeps default half2 at K<=512.
    require(moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q8_0, 1, 512) == 0 &&
                moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q8_0, 8, 512) == 2 &&
                moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q8_0, 8, 513) == 0 &&
                moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_NVFP4, 1, 512) == 2 &&
                moe_down_half_from_rules(kSyn, kSynN, 0, FLYX_DT_GGML_Q2_K, 1, 512) == 0,
            "moe_down synthetic Q8_0 explicit full-warp vs default half2 preservation");
    // Override precedence: default (-1), off (0), forced 1|2|4, forced moe_dp4a.
    require(moe_down_resolve_half(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 8, 512, -1, false, kCfg4x1) == 4 &&
                moe_down_resolve_half(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 8, 512, 0, false, kCfg4x1) == 0 &&
                moe_down_resolve_half(kSyn, kSynN, 0, FLYX_DT_GGML_Q8_0, 8, 512, 0, false, kOrig) == 0 &&
                moe_down_resolve_half(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 8, 512, 1, false, kCfg4x1) == 1 &&
                moe_down_resolve_half(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 8, 513, 4, false, kCfg4x1) == 0 &&
                moe_down_resolve_half(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 8, 512, -1, true, kOrig) == 0 &&
                moe_down_resolve_half(kSyn, kSynN, 0, FLYX_DT_GGML_IQ3_XXS, 8, 512, -1, true, kCfg4x1) == 0 &&
                moe_down_resolve_half(kSyn, kSynN, 0, FLYX_DT_GGML_Q8_0, 8, 512, -1, true, kOrig) == 2 &&
                moe_down_resolve_half(kSyn, kSynN, 0, FLYX_DT_GGML_Q8_0, 8, 512, -1, true, kCfg4x1) == 0 &&
                moe_down_resolve_half(kSyn, kSynN, 0, FLYX_DT_GGML_Q8_0, 8, 512, 4, true, kCfg4x1) == 4,
            "moe_down_resolve_half override precedence (default, off, 1|2|4, forced moe_dp4a, K>512)");

    // Live generated tables: reachability and compile queries across all SKUs, buckets, types, rows, and K.
    for (int c : {-1, 0, 3, 8})
      for (int r : {1, 2}) require(!moe_down_half_compiled(FLYX_DT_GGML_Q8_0, c, r), "invalid half C not compiled");
    for (int dtype : {FLYX_DT_GGML_Q2_K, FLYX_DT_GGML_Q3_K, FLYX_DT_GGML_Q5_K, FLYX_DT_GGML_Q6_K, FLYX_DT_GGML_Q4_1,
                      FLYX_DT_GGML_Q5_1}) {
      for (int c : {1, 2, 4})
        for (int r : {1, 2}) require(!moe_down_half_compiled(dtype, c, r), "unsupported dtype never half-compiled");
      require(moe_down_half(-1, dtype, 1, 512) == 0 && moe_down_half(-1, dtype, 8, 512) == 0,
              "unsupported dtype resolves half=0");
    }
    for (int dtype : {FLYX_DT_GGML_Q4_0, FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_IQ4_NL, FLYX_DT_GGML_NVFP4})
      for (int r : {1, 2})
        require(moe_down_half_compiled(dtype, 2, r) && moe_down_half(-1, dtype, r, 512) == 2 &&
                    moe_down_half(-1, dtype, r, 513) == 0,
                "default-half types keep C=2 compiled and selected at K<=512, 0 at K>512");
    for (int tuning = -1; tuning < tables::kSkuCount; ++tuning) {
      const int tbl_arch = tuning < 0 ? 0 : tables::kSkuArch[tuning];
      for (int dtype : kMoeDp4aHalfTypes) {
        const int di = tables::ggml_type_index(dtype);
        for (int r : {1, 2, 8, 16}) {
          const int band = r == 1 ? 0 : 1;
          for (int k : {128, 256, 512, 513, 1152}) {
            const int cfg_dn = moe_down_dp4a(tuning, dtype, r, k);
            const int half_c = moe_down_half(tuning, dtype, r, k);
            require(cfg_dn >= 0 && cfg_dn < kMoeDp4aConfigCount, "moe_down_dp4a valid config index");
            require(k <= tables::kMoeDownHalfMaxK || half_c == 0, "moe_down_half returns 0 for K > 512");
            require(half_c == 0 || half_c == 1 || half_c == 2 || half_c == 4, "moe_down_half returns 0/1/2/4");
            for (int b = 0; b < tables::kArchBucketCount; ++b) {
              if (!tables::bucket_runs(b, tbl_arch)) continue;
              require(di >= 0 && (tables::kReachMoeDownDp4a[b][band][di] & (1u << cfg_dn)) != 0,
                      "kReachMoeDownDp4a covers every table moe_down full-warp rule");
              if (half_c > 0)
                require((tables::kReachMoeDownHalf[b][band][di] & (1u << half_c)) != 0,
                        "kReachMoeDownHalf covers every table moe_down half-warp rule");
            }
          }
        }
      }
    }
  }

  // The options' own values: strict.
  for (const char* bad : {"sc_cluster=2", "warm=8", "warm=-1", "expert_prefetch=3", "guess=16",
                          "guess_k=-1", "side_kv=yes", "warm=", "moe_nvfp4_rounds=1",
                          "moe_nvfp4_rounds=", "moe_pairs_f16=2", "moe_pairs_f16=", "moe_down_half=0",
                          "moe_down_half=3", "moe_down_half=8", "moe_down_half=",
                          "ahead_blocks=65", "ahead_blocks=-1", "ahead_blocks=", "gdn_ahead_blocks=65",
                          "gdn_ahead_blocks=-1", "gdn_ahead_blocks=", "mixer_ahead_blocks=65", "mixer_ahead_blocks=-1",
                          "mixer_ahead_blocks=", "round_wide=24", "round_wide=0", "round_wide=64", "round_wide=",
                          "ple_unpinned=1", "ple_unpinned="}) {
    BackendOptions o;
    std::string err;
    require(!parse_options(bad, &o, &err) && !err.empty(), bad);
  }
  {
    BackendOptions o;
    std::string err;
    require(!parse_options("no_such_option=1", &o, &err) && err == "unknown option \"no_such_option\"", err.c_str());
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
    std::vector<uint16_t> emb_w(size_t(64) * MH, 0x3C00u);
    std::vector<uint16_t> norm_w(MH, 0x3F80u), fc_w(size_t(2) * MH * MH, 0x3C00u);
    std::vector<flyx_tensor_view> mtp_views(8);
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
    mtp_views[5].name = "embed", mtp_views[5].dtype = FLYX_DT_BF16, mtp_views[5].ndim = 2;
    mtp_views[5].shape[0] = 64, mtp_views[5].shape[1] = MH;
    mtp_views[5].data = emb_w.data(), mtp_views[5].nbytes = emb_w.size() * 2;
    mtp_views[6].name = "norm", mtp_views[6].dtype = FLYX_DT_BF16, mtp_views[6].ndim = 1;
    mtp_views[6].shape[0] = MH;
    mtp_views[6].data = norm_w.data(), mtp_views[6].nbytes = norm_w.size() * 2;
    mtp_views[7].name = "fc", mtp_views[7].dtype = FLYX_DT_BF16, mtp_views[7].ndim = 2;
    mtp_views[7].shape[0] = MH, mtp_views[7].shape[1] = 2 * MH;
    mtp_views[7].data = fc_w.data(), mtp_views[7].nbytes = fc_w.size() * 2;
    flyx_weight mtp_weights[8];
    for (int w = 0; w < 8; ++w) mtp_weights[w] = flyx_weight{&mtp_views[size_t(w)]};
    flyx_state mtp_states[2]{};
    mtp_states[0].kind = FLYX_STATE_KV;
    mtp_states[0].layers = 1, mtp_states[0].n_kv = 1, mtp_states[0].head_dim = MH;
    mtp_states[1].kind = FLYX_STATE_RING;
    mtp_states[1].layers = 1, mtp_states[1].width = MH;
    flyx_block mtp_blocks[5]{};
    mtp_blocks[0].kind = FLYX_BLOCK_EMBED;
    mtp_blocks[0].embed = {MH, 64, 5, 0, {-1, 0, 0.0, 1e-6}};
    mtp_blocks[1].kind = FLYX_BLOCK_ATTN;
    mtp_blocks[1].attn.q = mtp_blocks[1].attn.k = mtp_blocks[1].attn.v = mtp_blocks[1].attn.o = 0;
    mtp_blocks[1].attn.hidden = MH;
    mtp_blocks[1].attn.n_heads = mtp_blocks[1].attn.n_kv = 1;
    mtp_blocks[1].attn.head_dim = MH;
    mtp_blocks[1].attn.theta = 10000.0;
    mtp_blocks[1].attn.body_only = 1;  // no input norm, so nothing to name
    mtp_blocks[1].attn.q_norm.w = mtp_blocks[1].attn.k_norm.w = -1;
    mtp_blocks[1].attn.q_b = mtp_blocks[1].attn.k_b = mtp_blocks[1].attn.v_b = mtp_blocks[1].attn.o_b = -1;
    mtp_blocks[1].attn.sinks = -1;
    mtp_blocks[1].attn.kv = 0;
    mtp_blocks[2].kind = FLYX_BLOCK_MOE;
    mtp_blocks[2].moe.hidden = MH;
    mtp_blocks[2].moe.inter = MI;
    mtp_blocks[2].moe.n_experts = E;
    mtp_blocks[2].moe.top_k = 2;
    mtp_blocks[2].moe.separate_gate_up = 1;
    mtp_blocks[2].moe.gate = 1, mtp_blocks[2].moe.up = 2, mtp_blocks[2].moe.down = 3, mtp_blocks[2].moe.gate_up = -1;
    mtp_blocks[2].moe.router = 4, mtp_blocks[2].moe.router_bias = -1;
    mtp_blocks[2].moe.norm = {6, 0, 0.0, 1e-6};
    mtp_blocks[2].moe.post_conv = mtp_blocks[2].moe.res_query = mtp_blocks[2].moe.sconv = -1;
    mtp_blocks[2].moe.shared_router = -1;
    mtp_blocks[2].moe.gate_b = mtp_blocks[2].moe.up_b = mtp_blocks[2].moe.down_b = mtp_blocks[2].moe.router_logit_b = -1;
    mtp_blocks[3].kind = FLYX_BLOCK_HEAD;
    mtp_blocks[3].head = {MH, 64, {6, 0, 0.0, 1e-6}, 5, 64, 0.f, 0};
    mtp_blocks[4].kind = FLYX_BLOCK_MTP;
    mtp_blocks[4].mtp.embed = 0, mtp_blocks[4].mtp.head = 3, mtp_blocks[4].mtp.attn = 1;
    mtp_blocks[4].mtp.mlp = 2;
    mtp_blocks[4].mtp.ring = 1;
    mtp_blocks[4].mtp.norm_emb = mtp_blocks[4].mtp.norm_hidden = mtp_blocks[4].mtp.norm = {6, 0, 0.0, 1e-6};
    mtp_blocks[4].mtp.fc = 7;
    flyx_model_desc mtp_desc{};
    mtp_desc.hidden = MH;
    mtp_desc.vocab = 64;
    mtp_desc.weights = mtp_weights;
    mtp_desc.n_weights = 8;
    mtp_desc.blocks = mtp_blocks;
    mtp_desc.n_blocks = 5;
    mtp_desc.states = mtp_states;
    mtp_desc.n_states = 2;
    flyx_open_options mtp_opts{};
    mtp_opts.options = "draft_experts=q4_k";  // the MTP layer's experts held in 4 bits, whatever the free memory
#if defined(_DEBUG)
    const int crt_flags = _CrtSetDbgFlag(_CRTDBG_REPORT_FLAG);
    _CrtSetDbgFlag(crt_flags | _CRTDBG_DELAY_FREE_MEM_DF);
#endif
    reset_resource_faults();
    event_fail_at = 1;
    event_error = cudaErrorMemoryAllocation;  // fail open_model inside try { ... } after draft_experts() replaced desc
    flyx_bmodel* bad = reinterpret_cast<flyx_bmodel*>(uintptr_t(0x1));
    const int rc = api->open(&mtp_desc, &mtp_opts, &bad);
    reset_resource_faults();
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
      // CK's text of a pinned allocation (cuda_alloc.h's cuda_alloc_pinned, the backend's only door to cudaHostAlloc).
      ck(cudaErrorMemoryAllocation, "cuda_alloc_pinned(&p, bytes, cudaHostAllocMapped)");
    } catch (const OutOfDeviceMemory&) {
      require(false, "cuda_alloc_pinned OOM must not be classified as OutOfDeviceMemory");
    } catch (const OutOfHostMemory& e) {
      host_oom = fail_exception(e, "test: ") == -1;
    }
    require(host_oom, "cuda_alloc_pinned OOM throws OutOfHostMemory and returns -1");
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
  opts.options = "blocks=bf16";
  const flyx_backend_api* api = flyx_backend_get_api();

  // Baseline open_model: count how many stream and event creations occur during a clean open.
  reset_resource_faults();
  flyx_bmodel* m = nullptr;
  require(api->open(&desc, &opts, &m) == 0 && m != nullptr, "baseline open for resource_oom_and_retry");
  const int open_streams = stream_calls;
  const int open_events = event_calls;
  require(open_streams >= 2 && open_events >= 4, "open_model creates batch and prefill streams/events");
  api->close(m);
  m = nullptr;

  // Inject OOM at every stream creation point inside open_model; each must return FLYX_ERR_OOM and leave *out null.
  for (int fail_at = 1; fail_at <= open_streams; ++fail_at) {
    reset_resource_faults();
    stream_fail_at = fail_at;
    stream_error = cudaErrorMemoryAllocation;
    flyx_bmodel* bad = reinterpret_cast<flyx_bmodel*>(uintptr_t(0x1));
    const int rc = api->open(&desc, &opts, &bad);
    require(rc == FLYX_ERR_OOM && bad == nullptr, "open_model stream OOM returns FLYX_ERR_OOM and null model");
  }

  // Inject OOM at every event creation point inside open_model.
  for (int fail_at = 1; fail_at <= open_events; ++fail_at) {
    reset_resource_faults();
    event_fail_at = fail_at;
    event_error = cudaErrorMemoryAllocation;
    flyx_bmodel* bad = reinterpret_cast<flyx_bmodel*>(uintptr_t(0x1));
    const int rc = api->open(&desc, &opts, &bad);
    require(rc == FLYX_ERR_OOM && bad == nullptr, "open_model event OOM returns FLYX_ERR_OOM and null model");
  }

  drafter_oom_names_drafter();

  // Retry open_model cleanly after faults clear.
  reset_resource_faults();
  require(api->open(&desc, &opts, &m) == 0 && m != nullptr, "open_model succeeds on retry after OOM");
  {
    using namespace flyx::interfaces;
    const uint64_t emb_b = std::max<uint64_t>(256ull << 10, embed_w.size() * sizeof(uint16_t));
    const uint64_t head_b = std::max<uint64_t>(256ull << 10, norm_w.size() * sizeof(uint16_t) + head_w.size() * sizeof(uint16_t));
    ResourceManifest man;
    ResourceObject o0, o1;
    o0.name = "embed", o0.kind = ObjectKind::embed_weights, o0.owner = {OwnerKind::model, 0}, o0.bytes = emb_b;
    o1.name = "head", o1.kind = ObjectKind::head_weights, o1.owner = {OwnerKind::model, 1}, o1.bytes = head_b;
    const int e_oid = man.add_object(o0), h_oid = man.add_object(o1);
    ResourceStep s0, s1;
    s0.kind = StepKind::embed, s0.name = "embed", s0.uses.push_back({e_oid, 0, emb_b, Access::read, 0, 0, 0, 0});
    s1.kind = StepKind::head, s1.name = "head", s1.uses.push_back({h_oid, 0, head_b, Access::read, 0, 0, 0, 0});
    man.steps = {s0, s1};
    auto wp = flyx::plan::floor_plan(man);
    wp.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
    const auto wr = flyx::plan::walk(man, wp);
    ManifestRequest req{};
    req.phase = ManifestPhase::decode, req.rows = 1, req.pass_rows = 1, req.round_rows = 1;
    auto flat3 = flyx::plan::flatten_resource_plan(man, wr, req, 0, nullptr, &wp, nullptr);
    std::vector<uint64_t> probed(man.objects.size(), 0);
    flyx_res_layout res_lay = flat3.make_layout();
    res_lay.out_object_bytes = probed.data();
    require(api->reserve_resources(m, &res_lay) == 0, "reserve tiny model for resource_oom_and_retry");
    for (size_t i = 0; i < man.objects.size(); ++i)
      if (probed[i] > 0) man.objects[i].bytes = probed[i];
    for (auto& st : man.steps)
      for (auto& u : st.uses)
        if (u.object >= 0 && size_t(u.object) < probed.size() && probed[size_t(u.object)] > 0)
          u.bytes = probed[size_t(u.object)];
    const auto wr2 = flyx::plan::walk(man, wp);
    auto flat = flyx::plan::flatten_resource_plan(man, wr2, req, 0, nullptr, &wp, nullptr);
    const flyx_res_layout lay = flat.make_layout();
    require(api->place_weights(m, &lay) == 0 && api->enter_decode(m, flat.c_pass()) == 0,
            "materialize tiny model for resource_oom_and_retry");
  }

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
  interfaces::ModelOptions mopt;
  mopt.drafter = "none";
  const auto model = models::open(file, mopt, &err);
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
  for (const char* options : {"stage_dma=1", "stage_dma=0"}) {
    const std::string label = std::string("hosted copies, ") + options;
    flyx_open_options opts{};
    opts.options = options;
    flyx_bmodel* m = nullptr;
    require(api->open(&d, &opts, &m) == 0 && m != nullptr, (label + ": open: " + api->last_error()).c_str());
    flyx::plan::FlatResourcePlan prefill_plan, decode_plan;
    {
      using namespace flyx::interfaces;
      ManifestRequest mreq{};
      mreq.phase = ManifestPhase::prefill;
      mreq.rows = kRows;
      mreq.pass_rows = kRows;
      mreq.round_rows = 1;
      mreq.context = kCtx;
      mreq.expert_group = 1;
      mreq.speculation = false;
      const auto gm = model->generate_tree_manifest(mreq);
      auto man = gm.manifest;
      require(!man.objects.empty(), (label + ": non-empty manifest").c_str());
      auto wp = flyx::plan::floor_plan(man);
      wp.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
      const auto wr = flyx::plan::walk(man, wp);
      const auto arena = flyx::plan::plan_stream_arena(man, wp, wr);
      std::vector<uint64_t> probed(man.objects.size(), 0);
      {
        auto flat3 = flyx::plan::flatten_resource_plan(man, wr, mreq, 0, nullptr, &wp, &arena);
        flyx_res_layout res_layout = flat3.make_layout();
        res_layout.out_object_bytes = probed.data();
        require(api->reserve_resources(m, &res_layout) == 0,
                (label + ": reserve_resources: " + api->last_error()).c_str());
      }
      auto is_weight_kind = [](ObjectKind k) {
        return k == ObjectKind::embed_weights || k == ObjectKind::dense_weights || k == ObjectKind::head_weights ||
               k == ObjectKind::expert_group || k == ObjectKind::drafter_weights;
      };
      std::map<uint64_t, uint64_t> probed_by_key;
      for (size_t i = 0; i < man.objects.size(); ++i) {
        if (!is_weight_kind(man.objects[i].kind) || probed[i] == 0) continue;
        const uint64_t k = man.objects[i].key
                               ? man.objects[i].key
                               : default_object_key(man.objects[i].kind, man.objects[i].owner, man.objects[i].part);
        probed_by_key[k] = probed[i];
      }
      auto apply_probed = [&](ResourceManifest& rm) {
        for (auto& o : rm.objects) {
          if (!is_weight_kind(o.kind)) continue;
          const uint64_t k = o.key ? o.key : default_object_key(o.kind, o.owner, o.part);
          if (auto it = probed_by_key.find(k); it != probed_by_key.end()) o.bytes = it->second;
        }
        for (auto& st : rm.steps) {
          for (auto& u : st.uses) {
            if (u.object >= 0 && size_t(u.object) < rm.objects.size() && u.offset == 0 &&
                is_weight_kind(rm.objects[size_t(u.object)].kind)) {
              const auto& o = rm.objects[size_t(u.object)];
              const uint64_t k = o.key ? o.key : default_object_key(o.kind, o.owner, o.part);
              if (auto it = probed_by_key.find(k); it != probed_by_key.end()) u.bytes = it->second;
            }
          }
        }
      };
      apply_probed(man);
      const auto wr2 = flyx::plan::walk(man, wp);
      const auto arena2 = flyx::plan::plan_stream_arena(man, wp, wr2);
      prefill_plan = flyx::plan::flatten_resource_plan(man, wr2, mreq, 0, nullptr, &wp, &arena2);
      const flyx_res_layout pf_layout = prefill_plan.make_layout();
      require(api->place_weights(m, &pf_layout) == 0,
              (label + ": place_weights: " + api->last_error()).c_str());
      require(api->enter_prefill(m, prefill_plan.c_pass()) == 0,
              (label + ": enter_prefill: " + api->last_error()).c_str());
      ManifestRequest dreq = mreq;
      dreq.phase = ManifestPhase::decode;
      dreq.rows = dreq.pass_rows = dreq.round_rows = 1;
      auto dgm = model->generate_tree_manifest(dreq);
      apply_probed(dgm.manifest);
      auto dwp = flyx::plan::floor_plan(dgm.manifest);
      dwp.keep.assign(dgm.manifest.objects.size(), flyx::plan::Keep::resident);
      const auto dwr = flyx::plan::walk(dgm.manifest, dwp);
      decode_plan = flyx::plan::flatten_resource_plan(dgm.manifest, dwr, dreq, 0, nullptr, &dwp, nullptr);
    }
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
      bool ok = api->enter_prefill(m, prefill_plan.c_pass()) == 0;
      for (int at = 0; ok && at < kPrompt; at += kRows) {
        const int len = std::min(kRows, kPrompt - at);
        ok = api->prefill(pf, seq, prompt.data() + at, len, at + len == kPrompt ? &gen : nullptr) == 0;
      }
      ok = ok && api->read(seq, &r) == 0 && r.n_tokens == 1;
      if (ok) out.push_back(r.tokens[0]);
      ok = ok && api->enter_decode(m, decode_plan.c_pass()) == 0;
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
  const auto k_before = expert_path_machine(o);
  live_cap = 1;  // simulate live CoreLedger leases reducing *cpu_cap
  const auto k_after = expert_path_machine(o);
  require(k_before == k_after && !k_before.empty(),
          "expert_path_machine must stay invariant when live *cpu_cap changes");
  o.cpu_quota_milli = 1000;
  const auto k_quota = expert_path_machine(o);
  require(cpu_static_threads(8000) == 1 || k_quota != k_before,
          "expert_path_machine tracks static cpu_quota_milli");
}

// An NVFP4 expert file's decode resolution (resolve_nvfp4_decode) beside a draft-only MTP MoE block of other blocks,
// the NVFP4 expert repack (pack_expert_nvfp4), and the expert-path rates' machine keys under explicit thread counts.
void nvfp4_experts_and_rates_keys() {
  constexpr int hidden = 256, inter = 256, e = 32;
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
  // A draft-only MTP MoE block in Q4_K must not poison the target's NVFP4 q8exact resolution (Gate 4).
  {
    std::vector<uint8_t> q4_buf(144, 0);
    flyx_tensor_view tv_q4{};
    tv_q4.name = "mtp_q4";
    tv_q4.dtype = FLYX_DT_GGML_Q4_K;
    tv_q4.ndim = 3;
    tv_q4.shape[0] = e;
    tv_q4.shape[1] = 2 * inter;
    tv_q4.shape[2] = hidden;
    tv_q4.data = q4_buf.data();
    tv_q4.nbytes = q4_buf.size();
    flyx_weight mweights[4] = {weights[0], weights[1], weights[2], {&tv_q4, nullptr, nullptr, FLYX_ACT_Q8, 0}};
    flyx_block mblocks[3] = {desc.blocks[0], desc.blocks[0], {}};
    mblocks[1].moe.gate_up = 3;
    mblocks[1].moe.down = 3;
    mblocks[2].kind = FLYX_BLOCK_MTP;
    mblocks[2].mtp.mlp = 1;
    flyx_model_desc mtp_desc = desc;
    mtp_desc.n_weights = 4;
    mtp_desc.weights = mweights;
    mtp_desc.n_blocks = 3;
    mtp_desc.blocks = mblocks;
    require(nvfp4_expert_file(mtp_desc), "draft-only Q4_K MTP MoE block does not poison target nvfp4_expert_file");
    BackendOptions mtp_bo = resolved("", {});
    resolve_nvfp4_decode(mtp_desc, &mtp_bo);
    require(mtp_bo.kernels.moe_nvfp4_rounds == kNvfp4RoundsQ8 && mtp_bo.kernels.moe_situ == kSituExact,
            "NVFP4 target + Q4_K MTP resolves target q8exact bundle identically to plain");
    flyx_block gateless = desc.blocks[0];
    gateless.moe.act = FLYX_MOE_RELU2;
    flyx_model_desc gateless_desc = desc;
    gateless_desc.blocks = &gateless;
    BackendOptions gateless_bo = resolved("", {});
    resolve_nvfp4_decode(gateless_desc, &gateless_bo);
    require(nvfp4_expert_file(gateless_desc) && gateless_bo.kernels.moe_nvfp4_rounds == kNvfp4RoundsQ8,
            "NVFP4 experts with no gate (relu^2) take the 8-bit rounds");
    require(gateless_bo.kernels.moe_a4_half && !mtp_bo.kernels.moe_a4_half,
            "FP4 inputs of half a stage: gateless experts' alone");
    flyx_block gmblocks[3] = {gateless, mblocks[1], mblocks[2]};
    flyx_model_desc gateless_mtp_desc = mtp_desc;
    gateless_mtp_desc.blocks = gmblocks;
    BackendOptions gateless_mtp_bo = resolved("", {});
    resolve_nvfp4_decode(gateless_mtp_desc, &gateless_mtp_bo);
    require(gateless_mtp_bo.kernels.moe_a4_half,
            "gateless NVFP4 target + gated MTP MoE drafter keeps moe_a4_half (Gate 4)");
    gateless.moe.act = FLYX_MOE_GELU_TANH;
    require(nvfp4_expert_file(gateless_desc), "NVFP4 experts of GELU take the 8-bit rounds");
    gateless.moe.down_b = 0;
    require(!nvfp4_expert_file(gateless_desc), "NVFP4 experts with biases keep the tensor-core rounds");
  }
  // pack_expert_nvfp4's AVX2/SWAR path matches the scalar definition bit for bit, 0x7F -> 0 and 0xFF throwing.
  {
    constexpr size_t kBlocks = 17;
    std::vector<uint8_t> in(kBlocks * 36);
    for (size_t i = 0; i < in.size(); ++i) in[i] = uint8_t((i * 73 + 19) & 0xFF);
    for (size_t k = 0; k < kBlocks; ++k) {
      for (int g = 0; g < 4; ++g) {
        if (in[k * 36 + size_t(g)] == 0xFF) in[k * 36 + size_t(g)] = 0xFE;
      }
    }
    in[0] = 0x7F;
    in[36 * 3 + 2] = 0x7F;
    in[36 * 5 + 1] = 0x80;  // sign bit stripped -> 0
    std::vector<uint8_t> qo(kBlocks * 32, 0), so(kBlocks * 4, 0);
    pack_expert_nvfp4(in.data(), kBlocks, qo.data(), so.data());
    for (size_t k = 0; k < kBlocks; ++k) {
      const uint8_t* d = in.data() + k * 36;
      const uint8_t* qs = d + 4;
      for (int g = 0; g < 4; ++g) {
        const uint8_t want_s = d[g] == 0x7F ? 0 : uint8_t(d[g] & 0x7F);
        require(so[4 * k + size_t(g)] == want_s, "pack_expert_nvfp4 scale bit-exact");
        auto code = [&](int l) { return l < 8 ? qs[8 * g + l] & 15 : qs[8 * g + l - 8] >> 4; };
        for (int i = 0; i < 8; ++i) {
          const uint8_t want_q = uint8_t(code(2 * i) | (code(2 * i + 1) << 4));
          require(qo[32 * k + 8 * size_t(g) + size_t(i)] == want_q, "pack_expert_nvfp4 nibble bit-exact");
        }
      }
    }
    in[36 * 2 + 3] = 0xFF;
    bool threw = false;
    try {
      pack_expert_nvfp4(in.data(), kBlocks, qo.data(), so.data());
    } catch (const std::runtime_error&) {
      threw = true;
    }
    require(threw, "pack_expert_nvfp4 throws on 0xFF scale");
  }
  // B3 / R2-L1: v4 rate probes and cache keys bound expert_threads to ColdPool's 64-thread cap, while the legacy v3
  // machine identity preserves unclamped explicit counts so existing v3 plan calibrations remain matched.
  {
    const BackendOptions pool64 = resolved("expert_threads=64", {});
    const BackendOptions pool128 = resolved("expert_threads=128", {});
    const BackendOptions pool_huge = resolved("expert_threads=1000000", {});
    require(expert_path_rates_key_for_test(pool64) == expert_path_rates_key_for_test(pool_huge),
            "expert_threads is capped to ColdPool's 64-thread limit in rate probes");
    require(expert_path_machine(pool64) == expert_path_machine(pool128),
            "rate measurements share one identity at the worker limit");
    const auto mx = expert_path_rates_key_for_test(pool64, 256, 512);
    require(mx && mx != expert_path_rates_key_for_test(pool64, 256) &&
                mx != expert_path_rates_key_for_test(pool64, 256, 768) &&
                mx != expert_path_rates_key_for_test(pool64, 512, 256),
            "MXFP4 cache worker rates are separate from NVFP4 and keyed on both projections");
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

// The options with a GPU table's counts (take_table_counts) after the options `text`: of `table` (null: none), as the
// table of the GPU it names (arch_cc 0) or as the table a GPU of compute capability arch_cc runs as its
// architecture's.
BackendOptions taken(const char* table, const char* text, int arch_cc) {
  BackendOptions o = resolved(text, {});
  o.kernels.tuning = table ? gemm_tuning_named(table) : -1;
  o.kernels.tuning_arch = arch_cc;
  take_table_counts(&o);
  return o;
}

// What a GPU table sets in the options (take_table_counts), each count where no option gives it: its guessed experts
// (guess_experts, prefetch_experts), its blocks that ask L2 ahead (ahead_blocks, gdn_ahead_blocks, mixer_ahead_blocks)
// and a wide round's launches (blocks_round_wide, rel_round_wide_least); on the GPUs the table names, not on a GPU that
// runs it as its architecture's; as the open settles them with a table named (resolve_tuning); and what the options'
// line says.
void tuning_table_counts() {
  // A GPU table's counts of guessed experts (guess_experts, prefetch_experts) apply unless the options name theirs.
  require(!resolved(nullptr, {}).guess_k_given && !resolved(nullptr, {}).prefetch_k_given &&
              resolved("guess_k=4", {}).guess_k_given && resolved("prefetch_k=0", {}).prefetch_k_given &&
              !resolved("prefetch_k=0", {}).guess_k_given,
          "guess_k and prefetch_k given by option");
  // The table's counts go to the GPUs it names (the RTX PRO 6000 Blackwell's: five guessed experts in a one-row
  // round; the RTX 5090's: six in a round of more rows), not to a GPU that runs the table as its architecture's (as
  // every sm_120 GPU without a table runs the RTX 5090's: tuning_unlisted_device), nor past an option; a table that
  // inherits another's rules has no count of its own.
  const KernelOptions own;  // the options' defaults
  const KernelOptions workstation = taken("rtxpro6000ws", nullptr, 0).kernels;
  require(taken("rtxpro6000", nullptr, 0).kernels.guess_k == 5 &&
              taken("rtxpro6000", nullptr, 120).kernels.guess_k == own.guess_k &&
              taken("rtxpro6000", "guess_k=3", 0).kernels.guess_k == 3 && workstation.guess_k == own.guess_k &&
              workstation.prefetch_k == own.prefetch_k &&
              taken("rtx5090", "prefetch_k=8", 0).kernels.prefetch_k == 8,
          "a table's counts of guessed experts: the GPUs it names, no option given");
  // So does its count of blocks that ask L2 ahead (ahead_blocks), 0 to 64: a given 0 stands against the table's count,
  // and the options' line says it.
  require(!resolved(nullptr, {}).ahead_blocks_given && resolved(nullptr, {}).kernels.ahead_blocks == 0 &&
              resolved("ahead_blocks=0", {}).ahead_blocks_given && resolved("ahead_blocks=64", {}).ahead_blocks_given &&
              resolved("ahead_blocks=64", {}).kernels.ahead_blocks == 64 &&
              describe(resolved("ahead_blocks=0", {})) == "ahead_blocks=0" &&
              describe(resolved("ahead_blocks=8", {})) == "ahead_blocks=8",
          "ahead_blocks given by option, and said where given");
  // And its count for a gated delta net's output projection (gdn_ahead_blocks), apart from ahead_blocks: the RTX PRO
  // 6000 Blackwell Server Edition's table names ahead_blocks alone, so it asks none ahead of that projection; the RTX
  // 5090's asks from 8, a GPU that runs its table as its architecture's from none; an option given stands against
  // either, and the options' line says it.
  require(taken("rtxpro6000", nullptr, 0).kernels.ahead_blocks == 8 &&
              taken("rtxpro6000", nullptr, 0).kernels.gdn_ahead_blocks == 0 &&
              taken("rtx5090", nullptr, 0).kernels.gdn_ahead_blocks == 8 &&
              taken("rtx5090", nullptr, 120).kernels.gdn_ahead_blocks == 0 &&
              taken("rtxpro6000", "gdn_ahead_blocks=8", 0).kernels.gdn_ahead_blocks == 8 &&
              taken("rtx5090", "gdn_ahead_blocks=0", 0).kernels.gdn_ahead_blocks == 0 &&
              taken("rtx5090", "ahead_blocks=0", 0).kernels.gdn_ahead_blocks == 8,
          "a table's count for a gated delta net's output projection: its own, apart from ahead_blocks");
  require(!resolved(nullptr, {}).gdn_ahead_blocks_given && resolved(nullptr, {}).kernels.gdn_ahead_blocks == 0 &&
              resolved("gdn_ahead_blocks=0", {}).gdn_ahead_blocks_given &&
              resolved("gdn_ahead_blocks=64", {}).kernels.gdn_ahead_blocks == 64 &&
              !resolved("gdn_ahead_blocks=8", {}).ahead_blocks_given &&
              describe(resolved("gdn_ahead_blocks=0", {})) == "gdn_ahead_blocks=0",
          "gdn_ahead_blocks given by option, and said where given");
  // And its count for a gated delta net or attention block's input projection after a MoE block (mixer_ahead_blocks),
  // apart from the other two: the RTX 5090's asks from 8, the Server Edition's (ahead_blocks alone) and a GPU that runs
  // the RTX 5090's table as its architecture's from none; an option given stands against either, and the options'
  // line says it.
  require(taken("rtxpro6000", nullptr, 0).kernels.mixer_ahead_blocks == 0 &&
              taken("rtx5090", nullptr, 0).kernels.mixer_ahead_blocks == 8 &&
              taken("rtx5090", nullptr, 120).kernels.mixer_ahead_blocks == 0 &&
              taken("rtxpro6000", "mixer_ahead_blocks=8", 0).kernels.mixer_ahead_blocks == 8 &&
              taken("rtx5090", "mixer_ahead_blocks=0", 0).kernels.mixer_ahead_blocks == 0 &&
              taken("rtx5090", "gdn_ahead_blocks=0", 0).kernels.mixer_ahead_blocks == 8,
          "a table's count for a mixer's input projection: its own, apart from gdn_ahead_blocks");
  require(!resolved(nullptr, {}).mixer_ahead_blocks_given && resolved(nullptr, {}).kernels.mixer_ahead_blocks == 0 &&
              resolved("mixer_ahead_blocks=0", {}).mixer_ahead_blocks_given &&
              resolved("mixer_ahead_blocks=64", {}).kernels.mixer_ahead_blocks == 64 &&
              !resolved("mixer_ahead_blocks=8", {}).gdn_ahead_blocks_given &&
              describe(resolved("mixer_ahead_blocks=0", {})) == "mixer_ahead_blocks=0",
          "mixer_ahead_blocks given by option, and said where given");
  // The rows a launch of a wide round's packed GEMMs takes (round_wide): 16 or the split kernel's; a GPU table's
  // blocks_round_wide applies unless the option is given.  A build whose loaded code has no kernel of a launch of
  // the split kernel's rows (a release build, for code that runs no GPU table that names blocks_round_wide:
  // tables::bucket_runs) refuses those rows, naming the option, its value and what the build lacks.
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
  using Wide = std::array<int, 2>;
  // The options' launches of a wide round: the rows a launch of its packed GEMMs takes, the least blocks its relative
  // attention gives a row and KV head.
  const auto wide = [](const BackendOptions& o) {
    return Wide{round_wide_rows(Launch{nullptr, nullptr, &o.kernels}), o.kernels.rel_wide_least};
  };
  // take_table_counts: a wide round's table values go to the GPUs the table names, not to one that runs the table
  // as its architecture's (every sm_120 GPU without a table runs the RTX 5090's: 16 rows a launch and the rule of a
  // round of 16 rows there, tuning_unlisted_device), nor past option round_wide; a table without the entries (the
  // Workstation Edition's, which inherits the Server Edition's rules) and no table: 16 rows a launch, no least blocks.
  require(wide(taken("rtxpro6000", nullptr, 0)) == Wide{kRoundWideRows, 5} &&
              wide(taken("rtxpro6000ws", nullptr, 0)) == Wide{16, 0} &&
              wide(taken("rtx5070", nullptr, 0)) == Wide{16, 0} && wide(taken("h100sxm", nullptr, 0)) == Wide{16, 0} &&
              wide(taken(nullptr, nullptr, 0)) == Wide{16, 0} &&
              wide(taken("rtx5090", "round_wide=16", 0)) == Wide{16, 5} &&
              (!wide_launch || wide(taken("rtx5090", "round_wide=32", 120)) == Wide{kRoundWideRows, 0}),
          "a wide round's table values: the GPUs the table names, no option given");
  // As open_model settles the options (resolve_tuning, then take_table_counts) with a table named:
  // the named table's counts, whichever GPU runs the test (and the blocks that ask a gated delta net's output
  // projection, and a mixer's input projection, of L2 ahead: the RTX 5090's 8 / 8 and RTX 5070 Ti's 8 / 4, none under
  // the Server Edition's table, which names ahead_blocks alone).
  // A release build without a table's kernels for the loaded code refuses its name: that table's cell is left out.
  {
    struct Settled {
      const char* text;
      Wide wide;
      int gdn_ahead, mixer_ahead;
    };
    int checked = 0, held = 0;
    for (const Settled& c : {Settled{"tuning=rtxpro6000", {kRoundWideRows, 5}, 0, 0},
                             Settled{"tuning=rtxpro6000,round_wide=16", {16, 5}, 0, 0},
                             Settled{"tuning=rtxpro6000,gdn_ahead_blocks=8", {kRoundWideRows, 5}, 8, 0},
                             Settled{"tuning=rtxpro6000,mixer_ahead_blocks=8", {kRoundWideRows, 5}, 0, 8},
                             Settled{"tuning=rtxpro6000ws", {16, 0}, 0, 0},
                             Settled{"tuning=rtx5090", {kRoundWideRows, 5}, 8, 8},
                             Settled{"tuning=rtx5070ti", {kRoundWideRows, 0}, 8, 4},
                             Settled{"tuning=defaults", {16, 0}, 0, 0}}) {
      BackendOptions o = resolved(c.text, {});
      std::string why;
      if (!resolve_tuning(&o, &why)) {
        require(why.find("is not compiled for") != std::string::npos, c.text);
        continue;
      }
      take_table_counts(&o);
      ++checked;
      held += o.kernels.tuning_arch == 0 && wide(o) == c.wide && o.kernels.gdn_ahead_blocks == c.gdn_ahead &&
              o.kernels.mixer_ahead_blocks == c.mixer_ahead;
    }
    require(checked > 0 && held == checked, "a named table's counts as the open settles them");
  }
  // The options' line (describe, -v) says an option a GPU's table sets where it was given, at its default too, and
  // where its value is not the default: a table's (the RTX 5090's 32 rows a launch of a wide round), not the ones the
  // table leaves at their defaults (its guessed experts).
  require(describe(resolved("guess_k=4,prefetch_k=0,round_wide=16", {})) == "guess_k=4,prefetch_k=0,round_wide=16",
          "the options a table sets: said where given, at their defaults too");
  const std::string said = describe(taken("rtx5090", nullptr, 0));
  require(said.find("round_wide=" + std::to_string(kRoundWideRows)) != std::string::npos &&
              said.find("guess_k=") == std::string::npos,
          ("the options a table sets: said where the table's value is not the default (" + said + ")").c_str());
}

// A round's side stream goes ahead of the stream it forks from (BackendOptions::side_ahead: at the device's greatest
// priority, its graphs with their kernels' priorities, a MoE round's shared expert on it from the layer's input read)
// on the GPUs whose own tables name it, the ones those rounds were timed on (the RTX 5090 and RTX 5070 Ti): no other
// table names it, the tables that inherit the RTX 5090's take none, and neither does a GPU that runs a table as its
// architecture's nor a GPU without a table, which keep the side stream at the default priority and the shared expert
// after the routing.  An option given stands on any GPU, and the options' line says it.  create_side makes its stream
// at the priority asked.
void tuning_side_ahead() {
  const std::string names = gemm_tuning_names();
  for (size_t at = 0; at < names.size();) {
    const size_t end = std::min(names.find(", ", at), names.size());
    const std::string name = names.substr(at, end - at);
    at = end + 2;
    const int tuning = gemm_tuning_named(name.c_str());
    require(gemm_tuning_side_ahead(tuning) == (name == "rtx5090" || name == "rtx5070ti"),
            ("table " + name + ": the side stream ahead on the GPUs it was timed on alone").c_str());
    require(!gemm_tuning_side_ahead(own_table_of(tuning, 120)),
            ("table " + name + " as an architecture's: the side stream not ahead").c_str());
  }
  require(!gemm_tuning_side_ahead(-1), "no table: the side stream not ahead");
  struct Device {
    const char* name;
    int cc;
    bool ahead;  // the GPU's own table names side_ahead
  };
  for (const Device& d : {Device{"NVIDIA GeForce RTX 5090", 120, true}, Device{"NVIDIA GeForce RTX 5070 Ti", 120, true},
                          Device{"NVIDIA GeForce RTX 5080", 120, false}, Device{"NVIDIA GeForce RTX 5070", 120, false},
                          Device{"NVIDIA RTX PRO 6000 Blackwell Server Edition", 120, false},
                          Device{"NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 120, false},
                          Device{"An sm_120 GPU no table names", 120, false}, Device{"NVIDIA B200", 100, false},
                          Device{"NVIDIA H100 80GB HBM3", 90, false}, Device{"NVIDIA GeForce RTX 4090", 89, false},
                          Device{"NVIDIA GeForce RTX 3090", 86, false}}) {
    const BackendOptions o = settled_on(d.name, d.cc);
    require(o.side_ahead == d.ahead && !o.side_ahead_given &&
                (describe(o).find("side_ahead=1") != std::string::npos) == d.ahead,
            (std::string(d.name) + (d.ahead ? ": the side stream ahead, said" : ": the side stream not ahead")).c_str());
    const BackendOptions off = settled_on(d.name, d.cc, "side_ahead=0"), on = settled_on(d.name, d.cc, "side_ahead=1");
    require(off.side_ahead_given && !off.side_ahead && describe(off).find("side_ahead=0") != std::string::npos &&
                on.side_ahead_given && on.side_ahead && describe(on).find("side_ahead=1") != std::string::npos,
            (std::string(d.name) + ": option side_ahead stands, and is said").c_str());
  }
  int least = 0, greatest = 0;
  CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
  for (const bool ahead : {false, true}) {
    SideStream side;
    create_side(&side, ahead);
    int priority = 1;
    const cudaError_t got = cudaStreamGetPriority(side.st, &priority);
    destroy_side(side);
    require(got == cudaSuccess && priority == (ahead ? greatest : 0),
            ahead ? "create_side ahead: the device's greatest stream priority"
                  : "create_side: the default stream priority (0)");
  }
}

// Whether a MoE round's Hyper-Connection scatter reads its inputs but the routed experts' rows, and computes the shared
// expert's gate, before it waits for their down projection (BackendOptions::scatter_ahead, hc_moe_scatter_rmsnorm's
// inputs_ahead) is a schedule of the GPUs whose own tables name it, the ones their rounds were timed on (the RTX 5090
// and RTX 5070 Ti): no other table names it, and the tables that inherit the RTX 5090's (the RTX PRO 6000 Blackwell's,
// the RTX 5070's), a GPU that runs a table as its architecture's and a GPU without a table, with programmatic dependent
// launches or without, read every input after the wait.  An option given stands on any GPU, a 0 against the table's
// too, and the options' line says what a load runs.
void tuning_scatter_ahead() {
  require(!BackendOptions{}.scatter_ahead && !resolved(nullptr, {}).scatter_ahead_given,
          "the options' own: the scatter's reads after its wait");
  const std::string names = gemm_tuning_names();
  for (size_t at = 0; at < names.size();) {
    const size_t end = std::min(names.find(", ", at), names.size());
    const std::string name = names.substr(at, end - at);
    at = end + 2;
    const int tuning = gemm_tuning_named(name.c_str());
    require(gemm_tuning_scatter_ahead(tuning) == (name == "rtx5090" || name == "rtx5070ti"),
            ("table " + name + ": the scatter's reads ahead of its wait on the GPUs it was timed on alone").c_str());
    require(!gemm_tuning_scatter_ahead(own_table_of(tuning, 120)),
            ("table " + name + " as an architecture's: the scatter's reads after its wait").c_str());
  }
  require(!gemm_tuning_scatter_ahead(-1), "no table: the scatter's reads after its wait");
  struct Device {
    const char* name;
    int cc;
    bool ahead;  // the GPU's own table names scatter_ahead
  };
  for (const Device& d : {Device{"NVIDIA GeForce RTX 5090", 120, true}, Device{"NVIDIA GeForce RTX 5070 Ti", 120, true},
                          Device{"NVIDIA GeForce RTX 5070", 120, false},
                          Device{"NVIDIA RTX PRO 6000 Blackwell Server Edition", 120, false},
                          Device{"NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 120, false},
                          Device{"An sm_120 GPU no table names", 120, false},
                          Device{"NVIDIA GeForce RTX 5080", 120, false},
                          Device{"NVIDIA GeForce RTX 5060 Ti", 120, false}, Device{"NVIDIA B200", 100, false},
                          Device{"NVIDIA H100 80GB HBM3", 90, false}, Device{"NVIDIA GeForce RTX 4090", 89, false},
                          Device{"NVIDIA GeForce RTX 3090", 86, false}}) {
    const BackendOptions o = settled_on(d.name, d.cc);
    require(o.scatter_ahead == d.ahead && !o.scatter_ahead_given &&
                (describe(o).find("scatter_ahead=1") != std::string::npos) == d.ahead,
            (std::string(d.name) + (d.ahead ? ": the scatter's reads ahead of its wait, said"
                                            : ": the scatter's reads after its wait"))
                .c_str());
    const BackendOptions off = settled_on(d.name, d.cc, "scatter_ahead=0");
    const BackendOptions on = settled_on(d.name, d.cc, "scatter_ahead=1");
    require(off.scatter_ahead_given && !off.scatter_ahead &&
                describe(off).find("scatter_ahead=0") != std::string::npos && on.scatter_ahead_given &&
                on.scatter_ahead && describe(on).find("scatter_ahead=1") != std::string::npos,
            (std::string(d.name) + ": option scatter_ahead stands, and is said").c_str());
  }
  // The launch flags an inheriting table takes are no reason to take the schedule: pdl is the RTX 5090's on the RTX PRO
  // 6000 Blackwell's table too, and its rounds still read after the wait.
  const BackendOptions pro = taken("rtxpro6000", nullptr, 0);
  require(gemm_tuning_pdl(pro.kernels.tuning) && !pro.scatter_ahead && taken("rtx5090", nullptr, 0).scatter_ahead &&
              !taken("rtx5090", nullptr, 120).scatter_ahead && !taken(nullptr, nullptr, 0).scatter_ahead &&
              taken(nullptr, "scatter_ahead=1", 0).scatter_ahead,
          "scatter_ahead: the RTX 5090's table's own, not with pdl inherited, nor as an architecture's table");
}

// Whether a target's Q8_0 head is held as planes (option head_screen, head_planes.cuh) is a GPU's own table's
// (gemm_tuning_head_screen, take_table_counts): the RTX 5090's and RTX 5070 Ti's, where their rounds were timed.  No
// other table names it, so a GPU that runs the RTX 5090's table as its architecture's, the RTX PRO 6000 Blackwell and
// a GPU without a table keep the head as the file lays it out; the option given stands on any GPU, a 0 against the
// table's too; and the options' line says what a load runs.
void tuning_head_screen() {
  require(!BackendOptions{}.head_screen && !resolved(nullptr, {}).head_screen_given,
          "the options' own: the head as the file lays it out");
  require(gemm_tuning_head_screen(gemm_tuning_named("rtx5090")) &&
              gemm_tuning_head_screen(gemm_tuning_named("rtx5070ti")) &&
              !gemm_tuning_head_screen(gemm_tuning_named("rtx5080")) &&
              !gemm_tuning_head_screen(gemm_tuning_named("rtxpro6000")) &&
              !gemm_tuning_head_screen(gemm_tuning_named("rtxpro6000ws")) &&
              !gemm_tuning_head_screen(gemm_tuning_named("rtx5070")) &&
              !gemm_tuning_head_screen(gemm_tuning_named("h100sxm")) && !gemm_tuning_head_screen(-1),
          "the tables' head_screen: the RTX 5090's and RTX 5070 Ti's alone");
  const BackendOptions rtx5090 = settled_on("NVIDIA GeForce RTX 5090", 120);
  const BackendOptions rtx5070ti = settled_on("NVIDIA GeForce RTX 5070 Ti", 120);
  const BackendOptions unnamed = settled_on("An sm_120 GPU no table names", 120);
  const BackendOptions pro = settled_on("NVIDIA RTX PRO 6000 Blackwell Server Edition", 120);
  require(rtx5090.kernels.tuning_arch == 0 && rtx5090.head_screen && rtx5070ti.kernels.tuning_arch == 0 &&
              rtx5070ti.head_screen && unnamed.kernels.tuning == gemm_tuning_named("rtx5090") &&
              unnamed.kernels.tuning_arch == 120 && !unnamed.head_screen && !pro.head_screen &&
              !taken(nullptr, nullptr, 0).head_screen,
          "a Q8_0 head held as planes on the RTX 5090 and RTX 5070 Ti, not on a GPU that runs a table as its "
          "architecture's, the RTX PRO 6000 Blackwell or a GPU without a table");
  const BackendOptions off = settled_on("NVIDIA GeForce RTX 5090", 120, "head_screen=0");
  const BackendOptions on = settled_on("An sm_120 GPU no table names", 120, "head_screen=1");
  require(off.head_screen_given && !off.head_screen && on.head_screen_given && on.head_screen &&
              taken(nullptr, "head_screen=1", 0).head_screen,
          "head_screen given: it stands against any table's");
  const std::string said = describe(rtx5090);
  require(said.find("head_screen=1") != std::string::npos &&
              describe(rtx5070ti).find("head_screen=1") != std::string::npos &&
              describe(off).find("head_screen=0") != std::string::npos &&
              describe(on).find("head_screen=1") != std::string::npos &&
              describe(unnamed).find("head_screen") == std::string::npos,
          ("head_screen in the options' line: where a table or the option sets it (" + said + ")").c_str());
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
    bool defaults_line; // true where the table names no other describe()-visible counts/switches
  };
  for (const Device& d : {Device{"NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 120, "rtxpro6000ws", 0, true},
                          Device{"An sm_120 GPU no table names", 120, "rtx5090", 120, true},
                          Device{"NVIDIA GeForce RTX 5060 Ti", 120, "rtx5060ti", 0, true},
                          Device{"NVIDIA GeForce RTX 5070 Ti", 120, "rtx5070ti", 0, false},
                          Device{"NVIDIA B200", 100, nullptr, 0, true},
                          Device{"NVIDIA H100 80GB HBM3", 90, "h100sxm", 0, true},
                          Device{"NVIDIA L4", 89, "l4", 0, true},
                          Device{"An sm_89 GPU no table names", 89, "rtx4080super", 89, true},
                          Device{"NVIDIA GeForce RTX 3090", 86, "rtx3090", 0, true},
                          Device{"NVIDIA A100-PCIE-40GB", 80, "a100pcie40gb", 0, true},
                          Device{"NVIDIA A100-SXM4-80GB", 80, "a100pcie40gb", 80, true}}) {
    const BackendOptions o = settled_on(d.name, d.cc);
    require(o.kernels.tuning == (d.table ? gemm_tuning_named(d.table) : -1) && o.kernels.tuning_arch == d.arch,
            (std::string(d.name) + ": the table it runs").c_str());
    // a prompt pass's far kernel: by the count of the GPU's own table, where the table names the GPU
    int own_round = -1, own_pairs = -1;
    gemm_tuning_attn_far(o.kernels.tuning, &own_round, &own_pairs);
    const int pairs = d.arch ? 0 : own_pairs;
    const std::string said = describe(o);
    require(o.kernels.attn_round_far == 0 && o.kernels.attn_far_pairs == pairs &&
                (d.defaults_line ? (pairs || said == "defaults")
                                 : (said.find("attn_round_far") == std::string::npos &&
                                    (pairs || said.find("attn_far_pairs") == std::string::npos))),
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
  require(!rel_far_pass(L, 1 << 20, 4096, 1024, 0, false), "no count: no pass takes the far kernel");
  k.attn_far_pairs = 1 << 20;
  require(rel_far_pass(L, 1024, 1024, 1024, 0, false) && !rel_far_pass(L, 1023, 1024, 1024, 0, false) &&
              rel_far_pass(L, 0, 4096, 1024, 0, false) && !rel_far_pass(L, 2048, 64, 1024, 0, false) &&
              !rel_far_pass(L, 1 << 20, 4096, 1024, 1024, false) && !rel_far_pass(L, 0, 1024, 1024, 0, false),
          "a pass takes the far kernel from the count's rows times far keys on, on a layer without a sliding window");
  k.attn_far_pairs = 1;
  require(rel_far_pass(L, 1024, 17, 1024, 0, false) && !rel_far_pass(L, 1000, 24, 1024, 0, false),
          "a count of 1: every pass whose last row has a key beyond the bias extent");
  // The far tiles in e4m3 (RelWindow::far_e4m3): every pass whose last row has a far key, whatever the table's
  // count; none on a sliding-window layer, before the extent, or without attn_far_tiles.
  k.attn_far_pairs = 0;
  require(rel_far_pass(L, 1023, 2, 1024, 0, true) && rel_far_pass(L, 1 << 20, 4096, 1024, 0, true) &&
              !rel_far_pass(L, 1022, 2, 1024, 0, true) && !rel_far_pass(L, 1 << 20, 4096, 1024, 1024, true) &&
              !rel_far_pass(L, 1 << 20, 4096, 1024, 0, false),
          "the far tiles in e4m3: every pass with a far key, the table's count aside");
  k.attn_far_tiles = false;
  require(!rel_far_pass(L, 1 << 20, 4096, 1024, 0, true), "the far tiles in e4m3 without attn_far_tiles: no pass");
}

// Whether draft_select_cands' partitioned selector reads a scanner's row over 4 threads, each with up to 16 loads in
// flight (KernelOptions::select_loads16), is a GPU's own table's switch (gemm_tuning_select_loads16,
// take_table_counts): the RTX 5090's, the GPU it was timed on.  No other table names it, the tables that inherit the
// RTX 5090's take none, and neither does a GPU that runs the RTX 5090's table as its architecture's nor one without a
// table: there a scanner's row is read on one thread of 2.  The option given stands on any GPU, a 0 against the
// table's too, and the options' line says what a load runs.
void tuning_select_loads16() {
  require(!KernelOptions{}.select_loads16 && !resolved(nullptr, {}).select_loads16_given,
          "the options' own: a scanner of the partitioned selector keeps 2 loads in flight");
  const std::string names = gemm_tuning_names();
  for (size_t at = 0; at < names.size();) {
    const size_t end = std::min(names.find(", ", at), names.size());
    const std::string name = names.substr(at, end - at);
    at = end + 2;
    const int tuning = gemm_tuning_named(name.c_str());
    require(gemm_tuning_select_loads16(tuning) == (name == "rtx5090"),
            ("table " + name + ": select_loads16 on the GPU it was timed on alone").c_str());
    require(!gemm_tuning_select_loads16(own_table_of(tuning, 120)),
            ("table " + name + " as an architecture's: no select_loads16").c_str());
  }
  require(!gemm_tuning_select_loads16(-1), "no table: no select_loads16");
  const BackendOptions rtx5090 = settled_on("NVIDIA GeForce RTX 5090", 120);
  const BackendOptions unnamed = settled_on("An sm_120 GPU no table names", 120);
  require(rtx5090.kernels.select_loads16 && taken("rtx5090", nullptr, 0).kernels.select_loads16 &&
              !taken("rtx5090", nullptr, 120).kernels.select_loads16 && !unnamed.kernels.select_loads16 &&
              !taken(nullptr, nullptr, 0).kernels.select_loads16,
          "the RTX 5090: its table's select_loads16, as its own table alone");
  for (const auto& [device, cc] :
       {std::pair{"NVIDIA GeForce RTX 5070", 120}, std::pair{"NVIDIA GeForce RTX 5070 Ti", 120},
        std::pair{"NVIDIA GeForce RTX 5080", 120},
        std::pair{"NVIDIA RTX PRO 6000 Blackwell Server Edition", 120}, std::pair{"NVIDIA B200", 100},
        std::pair{"NVIDIA H100 80GB HBM3", 90}, std::pair{"NVIDIA L4", 89}, std::pair{"NVIDIA GeForce RTX 3090", 86},
        std::pair{"NVIDIA A100-PCIE-40GB", 80}})
    require(!settled_on(device, cc).kernels.select_loads16,
            (std::string(device) + ": a scanner of the partitioned selector keeps 2 loads in flight").c_str());
  const BackendOptions off = settled_on("NVIDIA GeForce RTX 5090", 120, "select_loads16=0");
  const BackendOptions on = settled_on("An sm_120 GPU no table names", 120, "select_loads16=1");
  require(off.select_loads16_given && !off.kernels.select_loads16 && on.select_loads16_given &&
              on.kernels.select_loads16 && taken(nullptr, "select_loads16=1", 0).kernels.select_loads16,
          "select_loads16 given: it stands against any table's");
  const std::string said = describe(rtx5090);
  require(said.find("select_loads16=1") != std::string::npos &&
              describe(off).find("select_loads16=0") != std::string::npos &&
              describe(on).find("select_loads16=1") != std::string::npos &&
              describe(unnamed).find("select_loads16") == std::string::npos,
          ("select_loads16 in the options' line: where a table or the option sets it (" + said + ")").c_str());
}

// Whether a DFlash2 session holds its selector walk's table of scores (KernelOptions::selector_pairs, the table
// flyx_seq::walk_pairs) is a GPU's own table's switch (gemm_tuning_selector_pairs, take_table_counts): the RTX
// 5090's, the GPU it was timed on.  No other table names it, the tables that inherit the RTX 5090's (the RTX 5070's)
// take none, and neither does a GPU that runs the RTX 5090's table as its architecture's nor one without a table:
// there the walk goes a step at a time.
void tuning_selector_pairs() {
  require(!KernelOptions{}.selector_pairs, "the options' own: the selector walk a step at a time");
  const std::string names = gemm_tuning_names();
  for (size_t at = 0; at < names.size();) {
    const size_t end = std::min(names.find(", ", at), names.size());
    const std::string name = names.substr(at, end - at);
    at = end + 2;
    const int tuning = gemm_tuning_named(name.c_str());
    require(gemm_tuning_selector_pairs(tuning) == (name == "rtx5090"),
            ("table " + name + ": selector_pairs on the GPU it was timed on alone").c_str());
    require(!gemm_tuning_selector_pairs(own_table_of(tuning, 120)),
            ("table " + name + " as an architecture's: no selector_pairs").c_str());
  }
  require(!gemm_tuning_selector_pairs(-1), "no table: no selector_pairs");
  require(settled_on("NVIDIA GeForce RTX 5090", 120).kernels.selector_pairs &&
              taken("rtx5090", nullptr, 0).kernels.selector_pairs &&
              !taken("rtx5090", nullptr, 120).kernels.selector_pairs &&
              !taken(nullptr, nullptr, 0).kernels.selector_pairs,
          "the RTX 5090: its table's selector_pairs, as its own table alone");
  for (const auto& [device, cc] :
       {std::pair{"An sm_120 GPU no table names", 120}, std::pair{"NVIDIA GeForce RTX 5070", 120},
        std::pair{"NVIDIA GeForce RTX 5080", 120}, std::pair{"NVIDIA RTX PRO 6000 Blackwell Server Edition", 120},
        std::pair{"NVIDIA B200", 100}, std::pair{"NVIDIA H100 80GB HBM3", 90}, std::pair{"NVIDIA L4", 89},
        std::pair{"NVIDIA GeForce RTX 3090", 86}, std::pair{"NVIDIA A100-PCIE-40GB", 80}})
    require(!settled_on(device, cc).kernels.selector_pairs,
            (std::string(device) + ": the selector walk a step at a time").c_str());
}

// Whether a drafted round's context step on the rows kept runs beside its drafting (KernelOptions::context_beside,
// kept_context) is a GPU's own table's switch (gemm_tuning_context_beside, take_table_counts): the RTX 5090's and
// RTX 5070 Ti's, the GPUs it was timed on.  No other table names it, the tables that inherit the RTX 5090's take none,
// and neither does a GPU that runs the RTX 5090's table as its architecture's nor one without a table: there the step
// runs ahead of the drafting.  The option given stands on any GPU, a 0 against the table's too, and the options' line
// says what a load runs.
void tuning_context_beside() {
  require(!KernelOptions{}.context_beside && !resolved(nullptr, {}).context_beside_given,
          "the options' own: the context step ahead of the drafting");
  const std::string names = gemm_tuning_names();
  for (size_t at = 0; at < names.size();) {
    const size_t end = std::min(names.find(", ", at), names.size());
    const std::string name = names.substr(at, end - at);
    at = end + 2;
    const int tuning = gemm_tuning_named(name.c_str());
    require(gemm_tuning_context_beside(tuning) == (name == "rtx5090" || name == "rtx5070ti"),
            ("table " + name + ": context_beside on the GPUs it was timed on alone").c_str());
    require(!gemm_tuning_context_beside(own_table_of(tuning, 120)),
            ("table " + name + " as an architecture's: no context_beside").c_str());
  }
  require(!gemm_tuning_context_beside(-1), "no table: no context_beside");
  const BackendOptions rtx5090 = settled_on("NVIDIA GeForce RTX 5090", 120);
  const BackendOptions rtx5070ti = settled_on("NVIDIA GeForce RTX 5070 Ti", 120);
  const BackendOptions unnamed = settled_on("An sm_120 GPU no table names", 120);
  require(rtx5090.kernels.context_beside && taken("rtx5090", nullptr, 0).kernels.context_beside &&
              !taken("rtx5090", nullptr, 120).kernels.context_beside && rtx5070ti.kernels.context_beside &&
              taken("rtx5070ti", nullptr, 0).kernels.context_beside &&
              !taken("rtx5070ti", nullptr, 120).kernels.context_beside && !unnamed.kernels.context_beside &&
              !taken(nullptr, nullptr, 0).kernels.context_beside,
          "the RTX 5090 and RTX 5070 Ti: their tables' context_beside, as their own tables alone");
  for (const auto& [device, cc] :
       {std::pair{"NVIDIA GeForce RTX 5070", 120}, std::pair{"NVIDIA GeForce RTX 5080", 120},
        std::pair{"NVIDIA RTX PRO 6000 Blackwell Server Edition", 120}, std::pair{"NVIDIA B200", 100},
        std::pair{"NVIDIA H100 80GB HBM3", 90}, std::pair{"NVIDIA L4", 89}, std::pair{"NVIDIA GeForce RTX 3090", 86},
        std::pair{"NVIDIA A100-PCIE-40GB", 80}})
    require(!settled_on(device, cc).kernels.context_beside,
            (std::string(device) + ": the context step ahead of the drafting").c_str());
  const BackendOptions off = settled_on("NVIDIA GeForce RTX 5090", 120, "context_beside=0");
  const BackendOptions off_5070ti = settled_on("NVIDIA GeForce RTX 5070 Ti", 120, "context_beside=0");
  const BackendOptions on = settled_on("An sm_120 GPU no table names", 120, "context_beside=1");
  require(off.context_beside_given && !off.kernels.context_beside && off_5070ti.context_beside_given &&
              !off_5070ti.kernels.context_beside && on.context_beside_given && on.kernels.context_beside &&
              taken(nullptr, "context_beside=1", 0).kernels.context_beside,
          "context_beside given: it stands against any table's");
  const std::string said = describe(rtx5090);
  require(said.find("context_beside=1") != std::string::npos &&
              describe(rtx5070ti).find("context_beside=1") != std::string::npos &&
              describe(off).find("context_beside=0") != std::string::npos &&
              describe(off_5070ti).find("context_beside=0") != std::string::npos &&
              describe(on).find("context_beside=1") != std::string::npos &&
              describe(unnamed).find("context_beside") == std::string::npos,
          ("context_beside in the options' line: where a table or the option sets it (" + said + ")").c_str());
}

// A GPU no table names runs the table that serves its architecture (an sm_120 one the RTX 5090's) for its GEMM
// rules, and takes none of the rules that are the measurements of the GPUs a table names: no far tile on tensor
// cores and no far kernel in a prompt pass (attn_round_far, attn_far_pairs), the options' own counts of guessed
// experts (guess_experts, prefetch_experts), no block that asks L2 ahead (ahead_blocks, gdn_ahead_blocks,
// mixer_ahead_blocks), the kernel's rule for the loop gate's outputs (loop_gate_two, loop_gate_four), no
// [[rel_flash_block]] entry (the prompt-pass kernel's block is a KV head's group with 64 rows of each head, as on a
// GPU without a table), the options' own launches of a wide round (blocks_round_wide, rel_round_wide_least), a draft
// selector's scanner on one thread of 2 (select_loads16), the DFlash2 selector walk a step at a time (selector_pairs),
// the context step ahead of the drafting (context_beside).  The RTX 5090 itself, by its name, takes each of them from
// the same table.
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
  require(named.kernels.ahead_blocks == 8 && unlisted.kernels.ahead_blocks == own.ahead_blocks &&
              named.kernels.gdn_ahead_blocks == 8 && unlisted.kernels.gdn_ahead_blocks == own.gdn_ahead_blocks &&
              named.kernels.mixer_ahead_blocks == 8 && unlisted.kernels.mixer_ahead_blocks == own.mixer_ahead_blocks,
          "an unlisted GPU: no block asks L2 ahead");
  // the loop gate's outputs
  require(unlisted.kernels.loop_gate_two == 0 && unlisted.kernels.loop_gate_four == 0,
          "an unlisted GPU: no count for the loop gate's outputs");
  require(named.kernels.loop_gate_two == 6 && named.kernels.loop_gate_four == 16,
          "the RTX 5090: its table's counts for the loop gate's outputs");
  // the partitioned draft selector's threads a scanner and their loads in flight
  require(named.kernels.select_loads16 && !unlisted.kernels.select_loads16,
          "an unlisted GPU: a draft selector's scanner on one thread of 2; the RTX 5090: its table's 4 threads of 16");
  // the selector walk's table of scores
  require(named.kernels.selector_pairs && !unlisted.kernels.selector_pairs,
          "an unlisted GPU: the selector walk a step at a time; the RTX 5090: its table's selector_pairs");
  // the context step beside the drafting
  require(named.kernels.context_beside && !unlisted.kernels.context_beside,
          "an unlisted GPU: the context step ahead of the drafting; the RTX 5090: its table's context_beside");
  // the prompt-pass kernel's block at Inkling-2-Mini's head shape (24 query heads over 8 KV heads of 128), asked as
  // launch_rel_flash asks it, of the table the GPU runs and of the launch's own: the table has the entry (0: a head
  // a block), an unlisted GPU does not take it (1: a pass of 4,096 rows on a sliding-window layer and on a
  // full-context one)
  auto block = [](const KernelOptions& k, bool fp8, int window) {
    return rel_flash_block(k.tuning, own_table(k), 24, 8, 128, fp8, 16, 1024, window, 4096);
  };
  for (bool fp8 : {false, true})
    for (int window : {1024, 0}) {
      require(block(named.kernels, fp8, window) == 0,
              "the RTX 5090: its table's [[rel_flash_block]] entry, a head a block");
      require(rel_flash_block(table, table, 24, 8, 128, fp8, 16, 1024, window, 4096) == 0 &&
                  block(unlisted.kernels, fp8, window) == 1,
              "an unlisted GPU: no [[rel_flash_block]] entry of the table it runs (the group's block of 64 rows)");
    }
  const BackendOptions rtx5080 = settled_on("NVIDIA GeForce RTX 5080", 120);
  for (bool fp8 : {false, true})
    require(block(rtx5080.kernels, fp8, 0) == 0 && rtx5080.kernels.attn_far_pairs == 0,
            "the RTX 5080: its table's [[rel_flash_block]] entries, a head a block, and no far kernel");
  // (Every own-table key and rule list of the tables is held here, `named` against `unlisted`.)
  // a wide round's launches: the rows a launch of its packed GEMMs takes, the blocks its relative attention gives a
  // row and KV head
  require(named.kernels.round_wide == 32 && named.kernels.rel_wide_least == 5 &&
              round_wide_rows(Launch{nullptr, nullptr, &unlisted.kernels}) ==
                  round_wide_rows(Launch{nullptr, nullptr, &own}) &&
              unlisted.kernels.rel_wide_least == own.rel_wide_least,
          "an unlisted GPU: the options' own launches of a wide round");
  // the same on the other architectures' tables that serve unlisted GPUs: none names an entry, and none is taken
  for (const auto& [device, cc] : {std::pair{"An sm_89 GPU no table names", 89}, std::pair{"An sm_86 GPU", 86},
                                   std::pair{"An sm_80 GPU", 80}}) {
    const BackendOptions o = settled_on(device, cc);
    require(o.kernels.tuning >= 0 && o.kernels.tuning_arch == cc && own_table(o.kernels) == -1 &&
                o.kernels.attn_round_far == 0 && o.kernels.attn_far_pairs == 0 &&
                o.kernels.guess_k == own.guess_k && o.kernels.prefetch_k == own.prefetch_k &&
                o.kernels.ahead_blocks == own.ahead_blocks && o.kernels.gdn_ahead_blocks == own.gdn_ahead_blocks &&
                o.kernels.mixer_ahead_blocks == own.mixer_ahead_blocks,
            (std::string(device) + ": its architecture's table, none of that table's own counts").c_str());
  }
}
}  // namespace

cudaError_t ddr_mapped_read(const void* mapped, size_t bytes, unsigned* check, int sms, cudaStream_t st);

namespace {
void ddr_mapped_read_smoke() {
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess ||
      !prop.canMapHostMemory || prop.multiProcessorCount <= 0) {
    cudaGetLastError();
    return;
  }
  cudaStream_t st = nullptr;
  require(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess, "create stream for mapped scan");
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
}

// Worker-thread exceptions in expert_path_rates (best_pass) must be caught without calling std::terminate, leave the
// failed rate zero, refrain from caching the incomplete probe, and allow a subsequent retry on the same machine key to
// succeed.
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

  // Fail on the first timed pass only if it runs on a worker that did the warmup. A fresh
  // thread per pass would start with an empty packing buffer and never reach this fault.
  std::atomic<bool> thrown{false};
  auto hook_fn = [](int stage, int worker, void* ctx) {
    if (stage != 0 || worker != 1) return;
    thread_local int passes = 0;
    if (++passes != 2) return;
    static_cast<std::atomic<bool>*>(ctx)->store(true);
    throw std::bad_alloc();
  };
  auto dir_empty = [&]() {
    std::error_code e;
    return std::filesystem::directory_iterator(tmp_dir, e) == std::filesystem::directory_iterator();
  };

  // Stage 0: best_pass worker 1 throws std::bad_alloc.
  {
    expert_path_probe_worker_hook_for_test(hook_fn, &thrown);
    const char* src = nullptr;
    const PathRates r = expert_path_rates(o, &src);
    require(thrown.load(), "the timed pass reuses the warmup worker and propagates its failure");
    require(src && std::string(src) == "measured", "stage 0 failure reports measured (not kept/cached)");
    require(r.cpu_ggml == 0.0, "stage 0 worker exception zeros cpu_ggml");
    require(dir_empty(), "stage 0 incomplete probe is not persisted to disk");
  }

  // Retry after clearing hook must re-probe cleanly and populate cache + kept map.
  expert_path_probe_worker_hook_for_test(nullptr, nullptr);
  {
    const char* src = nullptr;
    const PathRates r = expert_path_rates(o, &src);
    require(src && std::string(src) == "measured", "retry after failed worker probes re-measures");
    require(r.cpu_ggml > 0.0 && r.exact_q8 > 0.0 && r.exact_q8_gflops > 0.0,
            "retry produces positive CPU, exact, and GFLOP/s rates");
    if (prop.canMapHostMemory) {
      require(r.link_mapped > 0.0, "retry produces positive mapped link rate");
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

// A publish that left a weight with no copy to read (DeviceStateLost) latches FLYX_ERR_DEVICE as a failed context
// does, on a device that answers every wait: the GPU holds no plan's contents, so a later call is refused with the
// first error's message, not tried on them.
void probe_device_state_lost() {
  struct Guard {
    ~Guard() { device_lost_for_test(-1); }
  } guard;
  device_lost_for_test(0);
  const int rc = fail_exception(DeviceStateLost("paged publish: a mapping refused, after the switch"), "test: ");
  require(rc == FLYX_ERR_DEVICE && device_lost() && g_error.find("restart flyx") != std::string::npos &&
              g_error.find("a mapping refused") != std::string::npos,
          "a lost device state: FLYX_ERR_DEVICE, latched, the message naming the first error and the restart");
  const std::string first = g_error;
  require(fail_exception(OutOfDeviceMemory("a later refusal"), "test: ") == FLYX_ERR_DEVICE && g_error == first,
          "a later failure: the first error's message");
}

// Context-fatal CUDA error codes (including cudaErrorInvalidAddressSpace=717 and cudaErrorInvalidPc=718) must not be
// swallowed by probes or collapsed to generic -1 in plan_facts: they must throw CudaContextFatal and route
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
  opts.options = "expert_path_cache=none,expert_threads=7";
  flyx_bmodel* m = nullptr;
  require(api->open(&d, &opts, &m) == 0 && m != nullptr, "open tiny skeleton model for plan_facts fatal test");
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

  // Once device_lost is latched, subsequent plan_facts calls also return FLYX_ERR_DEVICE.
  require(api->plan_facts(m, &facts) == FLYX_ERR_DEVICE, "latched device_lost makes later plan_facts return FLYX_ERR_DEVICE");
  g_error.clear();
}

// R2-M4: transient capability-query failures must not be persisted or cached in-memory.
void probe_capability_failure_is_not_kept() {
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

  // A capability-query failure returns usable rates for the current decision, persists nothing, and retries cleanly.
  BackendOptions o_cap{};
  o_cap.expert_path_cache = dir.string();
  o_cap.cpu_brand = "r2_m4_cap_fail_unique";
  const auto kept_files = [&] {
    return std::distance(std::filesystem::directory_iterator(dir), std::filesystem::directory_iterator());
  };

  expert_path_probe_cap_error_for_test(int(cudaErrorMemoryAllocation));
  const char* src1 = "";
  const PathRates r1 = expert_path_rates(o_cap, &src1);
  expert_path_probe_cap_error_for_test(0);
  require(std::string(src1) == "measured" && r1.link > 0 && r1.cpu_ggml > 0,
          "R2-M4: transient capability error still returns measured partial rates for the current decision");
  require(kept_files() == 0,
          "R2-M4: transient capability error must not persist rates to disk");

  const char* src2 = "";
  const PathRates r2 = expert_path_rates(o_cap, &src2);
  require(std::string(src2) == "measured" && r2.link > 0 && r2.exact_q8 > 0 && r2.exact_q8_gflops > 0 &&
              kept_files() == 1,
          "R2-M4: retry after capability error remeasures (not kept) and persists the complete rates");
  const char* src3 = "";
  (void)expert_path_rates(o_cap, &src3);
  require(std::string(src3) == "kept", "R2-M4: complete measurement is kept in process cache");

  {
    // The rates measured and the ones kept are identical.
    BackendOptions o_rates{};
    o_rates.expert_path_cache = dir.string();
    o_rates.cpu_brand = "pr3_rates_consistency_unique";
    const char* s_cold = "";
    const PathRates cold = expert_path_rates(o_rates, &s_cold);
    const char* s_warm = "";
    const PathRates warm = expert_path_rates(o_rates, &s_warm);
    require(std::string(s_cold) == "measured" && std::string(s_warm) == "kept" && cold.exact_q8 > 0 &&
                warm.exact_q8 == cold.exact_q8 && warm.link_mapped == cold.link_mapped &&
                warm.exact_q8_gflops == cold.exact_q8_gflops,
            "the process's kept rates are the ones it measured");
  }
}

void per_cache_nonuniform_kv() {
  CK(cudaSetDevice(0));
  BackendOptions options;
  options.pinned_host_mb = 0;  // keep dry/live fast without large WDDM scans
  flyx_bmodel m(options);
  m.hidden = 256;
  m.vocab = 64;
  m.states.kv = {KvSpec{1, 2, 128, kv_storage::KvFormat::binary16, false, 0},
                 KvSpec{1, 2, 128, kv_storage::KvFormat::binary16, false, 0}};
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
  // An explicit FLYX_PROGRAM_ORDER_PASS_BY_PASS keeps the shared prefill buffers pass by pass.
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
  require(!m->prefill_lm_active, "Blocking3: explicit PASS_BY_PASS keeps the shared buffers pass by pass");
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

cudaError_t test_cuda_device_synchronize() {
  const cudaError_t e = cudaDeviceSynchronize();
  ++sync_calls;
  return sync_fail_at > 0 && sync_calls == sync_fail_at ? sync_error : e;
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

// ---- expert_into: packed experts laid straight into expert_group objects ----------------------------------------
// WeightLoader::expert_into against expert_mat's whole-layer planes, byte for byte: for each layer every group object
// (host memory and device memory in turn) holds what copy_group_to_host would copy out of expert_mat's planes in
// logical order at paged_group_offsets' offsets of its own count (a short last group's too), and nothing else (the
// bytes around the planes stay the fill).  Layers: Q4_K with a scale an expert, IQ4_XS without, GGML NVFP4 (a scale
// an expert, 1 where the file has none), Q4_K gate and up stacked expert by expert (gpt-oss's gate|up) beside a down,
// NVFP4 gate, up and down stored apart, and a Q4_K layer of more rows than two staging slots (chunks crossing groups)
// from the core's reads of the file: every range expert_ahead(ws, E, false) queues taken, every byte read once.  Then
// experts held as bf16 rows: a BF16 file's as they are, an F32 or F16 one's rounded, with a scale an expert and
// without, stacked expert by expert and apart, beside an NVFP4 down, over two staging slots (an F32 file's reads the
// longer ones).
// expert_into allocates no plane (the model's device and host bytes stay 0); it refuses MXFP4 with MXFP8 inputs, a
// destination of other strides, and weights expert_mat uploaded already.
void expert_group_delivery() {
  using test::expert_destinations;
  using test::ExpertDestinations;
  using test::ExpertGroupBase;
  struct WeightSpec {
    const char* name;
    int dtype;
    size_t N, K;
    bool gains;  // a per-expert scale tensor (NAME.scale) of E values
  };
  struct ProjSpec {
    std::vector<int> ws;
    ExpertDestination ExpertDestinations::*role;
  };
  uint32_t h = 2166136261u;
  auto next = [&] { return h = h * 1664525u + 1013904223u; };
  auto run = [&](const char* what, size_t E, size_t G, const std::vector<WeightSpec>& specs,
                 const std::vector<ProjSpec>& projs, bool core_reads) {
    const size_t W = specs.size();
    std::vector<std::vector<uint8_t>> bytes(W);
    std::vector<std::vector<float>> gains(W);
    std::vector<flyx_tensor_view> views(W), gain_views(W);
    std::vector<flyx_weight> weights(W);
    for (size_t i = 0; i < W; ++i) {
      const WeightSpec& s = specs[i];
      const size_t plain = s.dtype == FLYX_DT_F32 ? 4 : s.dtype == FLYX_DT_BF16 || s.dtype == FLYX_DT_F16 ? 2 : 0;
      const size_t file_row =
          plain ? s.K * plain : s.K / size_t(flyx_block_values(s.dtype)) * size_t(flyx_block_bytes(s.dtype));
      bytes[i].resize(E * s.N * file_row);
      for (uint8_t& b : bytes[i]) b = uint8_t(next() >> 24);
      // Numbers of an exponent past a float's least and short of its infinities.
      for (size_t at = plain ? plain - 1 : bytes[i].size(); at < bytes[i].size(); at += plain)
        bytes[i][at] = uint8_t((bytes[i][at] & 0x80) | 0x3c);
      // GGML stores four scales before each block's 32 payload bytes. 0xff is not a valid scale.
      if (s.dtype == FLYX_DT_GGML_NVFP4)
        for (size_t block = 0; block < bytes[i].size(); block += size_t(flyx_block_bytes(s.dtype)))
          for (size_t g = 0; g < 4; ++g) bytes[i][block + g] &= 0x7f;
      views[i] = {s.name, s.dtype, 3, {int64_t(E), int64_t(s.N), int64_t(s.K)}, bytes[i].data(), bytes[i].size()};
      weights[i] = {&views[i], nullptr, nullptr, FLYX_ACT_FORMAT};
      if (s.gains) {
        for (size_t e = 0; e < E; ++e) gains[i].push_back(0.25f + float(next() % 4096) / 1024.f);
        gain_views[i] = {"scale", FLYX_DT_F32, 1, {int64_t(E)}, gains[i].data(), E * sizeof(float)};
        weights[i].scale2 = &gain_views[i];
      }
    }
    flyx_model_desc d{};
    d.weights = weights.data();
    d.n_weights = int(W);
    // expert_mat's whole-layer planes, read back: payload, block scales, a float32 scale an expert.
    struct Planes {
      std::vector<uint8_t> data, scales;
      std::vector<float> rs;
      PagedProjectionBytes bytes;
    };
    std::vector<Planes> ref(projs.size());
    {
      flyx_bmodel m;
      WeightLoader loader(&m, d);
      std::vector<ExpertMat> ems;
      for (const ProjSpec& p : projs) ems.push_back(loader.expert_mat(p.ws));
      loader.finish();
      require(m.bytes > 0, (std::string(what) + ": expert_mat allocates its planes").c_str());
      for (size_t j = 0; j < projs.size(); ++j) {
        const ExpertMat& em = ems[j];
        ExpertLayout lo = expert_layout(weights[size_t(projs[j].ws[0])], true);
        size_t N = 0;
        for (const int w : projs[j].ws) N += specs[size_t(w)].N;
        const size_t data_bytes = E * N * lo.payload_row, scale_bytes = E * N * lo.scales_row;
        auto back = [](const void* dev, size_t n) {
          std::vector<uint8_t> v(n);
          if (n) CK(cudaMemcpy(v.data(), dev, n, cudaMemcpyDeviceToHost));
          return v;
        };
        ref[j].data = back(em.q   ? static_cast<const void*>(em.q)
                           : em.w ? static_cast<const void*>(em.w)
                                  : em.blk.data,
                           data_bytes);
        ref[j].scales = back(em.s ? static_cast<const void*>(em.s) : em.blk.scales, scale_bytes);
        if (em.rs) {
          ref[j].rs.resize(E);
          CK(cudaMemcpy(ref[j].rs.data(), em.rs, E * sizeof(float), cudaMemcpyDeviceToHost));
        }
        ref[j].bytes = {N * lo.payload_row, N * lo.scales_row, em.rs != nullptr};
      }
    }
    const Planes* gu = nullptr;
    const Planes* up = nullptr;
    const Planes* dn = nullptr;
    for (size_t j = 0; j < projs.size(); ++j)
      (projs[j].role == &ExpertDestinations::gate_up ? gu
       : projs[j].role == &ExpertDestinations::up    ? up
                                                     : dn) = &ref[j];
    require(gu && dn, "a layer of gate|up (or gate) and down");
    const PagedProjectionBytes* up_bytes = up ? &up->bytes : nullptr;
    // The group objects: expected bytes as copy_group_to_host lays them, and the objects expert_into fills (odd groups
    // in device memory), every byte first the fill.
    const size_t n_groups = (E + G - 1) / G;
    std::vector<std::vector<uint8_t>> expected(n_groups), host(n_groups);
    std::vector<void*> device(n_groups, nullptr);
    std::vector<ExpertGroupBase> bases;
    for (size_t g = 0; g < n_groups; ++g) {
      const int first = int(g * G), count = int(std::min(G, E - g * G));
      const PagedGroupOffsets o = paged_group_offsets(count, gu->bytes, up_bytes, dn->bytes);
      expected[g].assign(o.bytes, 0xA5);
      auto lay = [&](const Planes& p, const PagedPlaneOffsets& at) {
        std::memcpy(expected[g].data() + at.data, p.data.data() + size_t(first) * p.bytes.data,
                    size_t(count) * p.bytes.data);
        if (p.bytes.scales)
          std::memcpy(expected[g].data() + at.scales, p.scales.data() + size_t(first) * p.bytes.scales,
                      size_t(count) * p.bytes.scales);
        if (o.has_rs && p.bytes.rs)
          std::memcpy(expected[g].data() + at.rs, p.rs.data() + first, size_t(count) * sizeof(float));
      };
      lay(*gu, o.gu);
      if (up) lay(*up, o.up);
      lay(*dn, o.dn);
      if (g % 2) {
        CK(cudaMalloc(&device[g], o.bytes));
        CK(cudaMemset(device[g], 0xA5, o.bytes));
        bases.push_back({static_cast<uint8_t*>(device[g]), true});
      } else {
        host[g].assign(o.bytes, 0xA5);
        bases.push_back({host[g].data(), false});
      }
    }
    FakeFileReads fake;
    flyx_bmodel m;
    if (core_reads) m.file_reads = &fake.abi;
    WeightLoader loader(&m, d);
    std::vector<std::pair<const uint8_t*, uint64_t>> ahead;
    if (core_reads) {
      for (const ProjSpec& p : projs) loader.expert_ahead(p.ws, int(E), false);
      ahead = fake.begun;
    }
    const ExpertDestinations dest = expert_destinations(int(E), int(G), bases, gu->bytes, up_bytes, dn->bytes);
    for (const ProjSpec& p : projs) loader.expert_into(p.ws, dest.*p.role);
    require(m.bytes == 0 && m.host_bytes == 0, (std::string(what) + ": expert_into allocates no plane").c_str());
    loader.finish();
    bool same = true;
    for (size_t g = 0; g < n_groups; ++g) {
      std::vector<uint8_t> got = host[g];
      if (device[g]) {
        got.resize(expected[g].size());
        CK(cudaMemcpy(got.data(), device[g], got.size(), cudaMemcpyDeviceToHost));
        CK(cudaFree(device[g]));
      }
      same = same && got == expected[g];
    }
    require(same, (std::string(what) + ": every group object byte for byte as copy_group_to_host lays it").c_str());
    if (!core_reads) return;
    // Every tensor's bytes read once, end to end, each range queued ahead and taken.
    bool once = true;
    for (size_t i = 0; i < W; ++i) {
      size_t at = 0;
      for (const auto& [p, n] : fake.begun) {
        if (p < bytes[i].data() || p >= bytes[i].data() + bytes[i].size()) continue;
        once = once && p == bytes[i].data() + at;
        at += size_t(n);
      }
      once = once && at == bytes[i].size();
    }
    require(once && ahead == fake.begun && fake.waits == int(fake.begun.size()) &&
                fake.ended == int(fake.begun.size()) && !fake.bad_ends && fake.live.empty(),
            (std::string(what) + ": every byte read once from the core's reads queued ahead").c_str());
  };

  run("Q4_K experts with a scale an expert, 6 in groups of 4", 6, 4,
      {{"gate_up", FLYX_DT_GGML_Q4_K, 40, 512, true}, {"down", FLYX_DT_GGML_Q4_K, 24, 256, true}},
      {{{0}, &ExpertDestinations::gate_up}, {{1}, &ExpertDestinations::down}}, false);
  run("IQ4_XS experts, 5 in groups of 2", 5, 2,
      {{"gate_up", FLYX_DT_GGML_IQ4_XS, 24, 256, false}, {"down", FLYX_DT_GGML_IQ4_XS, 16, 512, false}},
      {{{0}, &ExpertDestinations::gate_up}, {{1}, &ExpertDestinations::down}}, true);
  run("GGML NVFP4 experts, 7 in groups of 3 (down without a scale tensor)", 7, 3,
      {{"gate_up", FLYX_DT_GGML_NVFP4, 32, 128, true}, {"down", FLYX_DT_GGML_NVFP4, 16, 192, false}},
      {{{0}, &ExpertDestinations::gate_up}, {{1}, &ExpertDestinations::down}}, true);
  run("Q4_K gate and up stacked expert by expert, 5 in groups of 2", 5, 2,
      {{"gate", FLYX_DT_GGML_Q4_K, 16, 256, false},
       {"up", FLYX_DT_GGML_Q4_K, 16, 256, false},
       {"down", FLYX_DT_GGML_Q4_K, 24, 256, false}},
      {{{0, 1}, &ExpertDestinations::gate_up}, {{2}, &ExpertDestinations::down}}, true);
  run("NVFP4 gate, up and down stored apart, 9 in groups of 4", 9, 4,
      {{"gate", FLYX_DT_GGML_NVFP4, 24, 128, true},
       {"up", FLYX_DT_GGML_NVFP4, 24, 128, true},
       {"down", FLYX_DT_GGML_NVFP4, 16, 256, true}},
      {{{0}, &ExpertDestinations::gate_up}, {{1}, &ExpertDestinations::up}, {{2}, &ExpertDestinations::down}}, true);
  // 16 x 2048 rows of 2304 payload and 192 scale bytes: about 2.3 staging slots, chunks ending inside groups.
  run("Q4_K experts over two staging slots, 16 in groups of 6", 16, 6,
      {{"gate_up", FLYX_DT_GGML_Q4_K, 2048, 4096, true}, {"down", FLYX_DT_GGML_Q4_K, 64, 256, false}},
      {{{0}, &ExpertDestinations::gate_up}, {{1}, &ExpertDestinations::down}}, true);
  run("BF16 experts with a scale an expert, 6 in groups of 4", 6, 4,
      {{"gate_up", FLYX_DT_BF16, 40, 136, true}, {"down", FLYX_DT_BF16, 24, 72, false}},
      {{{0}, &ExpertDestinations::gate_up}, {{1}, &ExpertDestinations::down}}, true);
  run("F32 gate|up beside an F16 down, one a group", 5, 1,
      {{"gate_up", FLYX_DT_F32, 24, 128, false}, {"down", FLYX_DT_F16, 16, 96, true}},
      {{{0}, &ExpertDestinations::gate_up}, {{1}, &ExpertDestinations::down}}, true);
  run("BF16 gate and up stacked expert by expert beside an NVFP4 down, 7 in groups of 3", 7, 3,
      {{"gate", FLYX_DT_BF16, 16, 128, false},
       {"up", FLYX_DT_BF16, 16, 128, false},
       {"down", FLYX_DT_GGML_NVFP4, 24, 128, false}},
      {{{0, 1}, &ExpertDestinations::gate_up}, {{2}, &ExpertDestinations::down}}, true);
  run("F32 gate, up and down stored apart, 9 in groups of 4", 9, 4,
      {{"gate", FLYX_DT_F32, 24, 64, true}, {"up", FLYX_DT_F32, 24, 64, true}, {"down", FLYX_DT_F32, 16, 96, true}},
      {{{0}, &ExpertDestinations::gate_up}, {{1}, &ExpertDestinations::up}, {{2}, &ExpertDestinations::down}}, false);
  // 16 x 512 rows of 8,192 payload bytes, of 16,384 in the file: a chunk is as many rows as one read holds.
  run("F32 experts over staging slots, 16 in groups of 6", 16, 6,
      {{"gate_up", FLYX_DT_F32, 512, 4096, true}, {"down", FLYX_DT_BF16, 64, 256, false}},
      {{{0}, &ExpertDestinations::gate_up}, {{1}, &ExpertDestinations::down}}, true);

  // Refusals: MXFP4 with MXFP8 inputs, other strides (of blocks and of bf16 rows), weights expert_mat uploaded.
  {
    std::vector<uint8_t> bf(4 * 8 * 64 * 2), mx(4 * 8 * 64 / 32 * 17), q4(4 * 8 * 256 / 256 * 144);
    flyx_tensor_view vb{"bf16", FLYX_DT_BF16, 3, {4, 8, 64}, bf.data(), bf.size()};
    flyx_tensor_view vm{"mxfp4", FLYX_DT_GGML_MXFP4, 3, {4, 8, 64}, mx.data(), mx.size()};
    flyx_tensor_view vq{"q4k", FLYX_DT_GGML_Q4_K, 3, {4, 8, 256}, q4.data(), q4.size()};
    flyx_weight ws[3] = {{&vb, nullptr, nullptr, FLYX_ACT_FORMAT},
                         {&vm, nullptr, nullptr, FLYX_ACT_MXFP8},
                         {&vq, nullptr, nullptr, FLYX_ACT_FORMAT}};
    flyx_model_desc d{};
    d.weights = ws;
    d.n_weights = 3;
    flyx_bmodel m;
    WeightLoader loader(&m, d);
    std::vector<uint8_t> obj(1 << 20);
    auto refused = [&](int w, size_t data_stride, size_t scales_stride) {
      ExpertDestination dest;
      dest.data_stride = data_stride;
      dest.scales_stride = scales_stride;
      dest.groups = {{obj.data(), false, 0, 4, 0, 0, 0}};
      try {
        loader.expert_into({w}, dest);
      } catch (const std::exception&) {
        return true;
      }
      return false;
    };
    const ExpertLayout q = expert_layout(ws[2], true);
    require(refused(0, 8 * 128 + 16, 0), "expert_into refuses other strides of bf16 rows");
    require(!refused(0, 8 * 128, 0), "expert_into takes bf16 rows");
    require(refused(1, 8 * 2 * 16, 0), "expert_into refuses MXFP4 with MXFP8 inputs (E8M0 planes)");
    require(refused(2, 8 * q.payload_row + 16, 8 * q.scales_row), "expert_into refuses other strides");
    require(!refused(2, 8 * q.payload_row, 8 * q.scales_row), "expert_into takes the layout's strides");
    loader.expert_mat(2);
    require(refused(2, 8 * q.payload_row, 8 * q.scales_row), "expert_into refuses weights expert_mat uploaded");
    loader.finish();
  }
  std::printf("cuda_loader_test expert-into: ok\n");
}

}  // namespace flyx::cuda

int main(int argc, char** argv) {
  using namespace flyx::cuda;
  try {
    if (argc > 2 && std::string(argv[1]) == "module-loading" && std::string(argv[2]) == "late")
      return module_loading_late_main();
    if (argc > 1 && std::string(argv[1]) == "module-loading") return module_loading_main(argc > 2);
    if (argc > 1 && std::string(argv[1]) == "decode-once") {
      decode_once_workspace_conditional();
      std::printf("cuda_loader_test decode-once: ok\n");
      return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "sticky") return sticky_main();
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
      pass_gather_layer_rule();
      pass_count_wait_rule();
      prefill_floor_staging();
      bound_pass_workspace();
      prefill_floor_nvfp4_pass_stage();
      stack_runs();
      generic_prefill_moe_overlay();
      generic_prefill_hc_ple_slots();
      layer_major_carried_enclosing_rows();
      std::printf("cuda_loader_test prefill-quote: ok\n");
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
    if (argc == 3 && std::string_view(argv[1]) == "qsa-free") {
      qsa_free_refused(argv[2]);
      return 0;
    }
    backend_abilities_report();
    pinned_budget_left();
    copy_layout();
    experts_without_cpu_path();
    new_kinds_in_descriptor_checks();
    mlp_body_stages();
    pool_vmm_buf_lifecycle();
    expert_staging();
    expert_group_delivery();
    mxfp4_pass_limits();
    bf16_pass_rules();
    q8_0_pass_rules();
    round_rules_own();
    mxfp4_pass_needs();
    expert_format_without_address();
    moe_stage_views();
    latent_mxfp4_stage_bounded();
    generic_prefill_moe_overlay();
    generic_prefill_hc_ple_slots();
    layer_major_carried_enclosing_rows();
    residual_query_extent();
    scratch_planes();
    scratch_group_room();
    scratch_round_columns();
    tuning_ahead_blocks();
    tuning_resolved();
    tuning_attn_far();
    tuning_head_screen();
    tuning_unlisted_device();
    tuning_select_loads16();
    tuning_selector_pairs();
    tuning_context_beside();
    tuning_table_counts();
    tuning_side_ahead();
    tuning_scatter_ahead();
    drafter_dimensions();
    clustered_assistant_head();
    sign_head_widths();
    fp8_cache_shapes();
    nvfp4_cache_shapes_and_refusals();
    target_kv_fp8_unsupported_shape();
    draft_kv_fp8_unsupported_falls_back_to_kv16();
    mode_rules_refused();
    wide_residual_rules();
    owned_weights_of_side_reads();
    gated_delta_product_open();
    dsa_rules();
    sparse_attention_head_dim();
    post_norm_adapters();
    variable_rank_adapters_sizing();
    mtp_layer_stages();
    drafters_beside_scaled_embedding();
    mtp_moe_beside_mlp_is_drafter();
    batched_attention();
    staging_width();
    staging_file_ranges();
    decode_once_workspace_conditional();
    decode_once_quote_dry_sizing();
    pass_gather_layer_rule();
    pass_count_wait_rule();
    prefill_floor_staging();
    bound_pass_workspace();
    prefill_floor_nvfp4_pass_stage();
    stack_runs();
    memory_granularity();
    strata_scratch_rows();
    copy_chunk_plans();
    copy_ring_shapes();
    copy_ring_auto();
    graph_room_hosted();
    replay_rows_right_sizing();
    graph_host_copies();
    single_row_bank_and_gather();
    oom_paths();
    prefill_rows_after_failed_resize();
    resource_oom_and_retry();
    memory_figures();
    pieces_and_alias();
    arena_packing();
    round_planes_placement();
    nvfp4_drafter_fp4_parts();
    explicit_pinned_cap_sessions();
    pinned_commit_bound();
    quantized_bytes(DraftQuant::kQ8);
    quantized_bytes(DraftQuant::kNvfp4);
    packed_drafter(false);
    packed_drafter(true);
    native_nvfp4_head();
    separate_gate_qkv_packing();
    tuning_loop_gate();
    held_labels();
    candidate_values();
    env_aliases();
    plan_facts_static_key_and_cache();
    nvfp4_experts_and_rates_keys();
    ddr_mapped_read_smoke();
    probe_worker_exception_handling();
    probe_fatal_cuda_error_routing();
    probe_out_of_memory();
    probe_device_state_lost();
    probe_capability_failure_is_not_kept();
    per_cache_nonuniform_kv();
    explicit_program_order_overrides_option();
    capture_only_seq_not_in_active_seqs();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
