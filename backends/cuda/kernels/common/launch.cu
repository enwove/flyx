// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Options and scratch of a launch (common/launch.h).
#include "backends/cuda/kernels/common/launch.h"

#include <cuda_occupancy.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/scratch.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// ---- scratch and options ----------------------------------------------------------------
const KernelOptions& opts(const Launch& L) {
  static const KernelOptions defaults;
  return L.opt ? *L.opt : defaults;
}

bool pdl_on(const Launch& L) { return opts(L).pdl; }

const Scratch& scratch(const Launch& L) {
  if (!L.scratch) {
    std::fprintf(stderr, "flyx-cuda: a GEMM input was to be staged without scratch\n");
    std::abort();
  }
  return *L.scratch;
}

namespace {
// The 1..16 rows of a GEMM on block weights, in pairs of rows (gemm_blocks.cu): up to 8 rows take twice their
// values (the absent partner of each is zeros); more take 16 rows' worth.
size_t pairs_values(int rows, int k_max) { return size_t(rows < 8 ? 2 * rows : 16) * k_max; }
// A prefill GEMM's runs of K side by side: 24 MB of their sums (the 4B's 2560-column layers at 512 rows in four runs
// take 21 MB; a pass that needs more folds its runs onto y in order, fold_runs), and the tiles' counters.
constexpr size_t kQ8PartsFloats = size_t(6) << 20;
// A round's GEMM whose streams are split among blocks: the most columns a launch takes (a wider layer, an output head,
// takes slices of them in turn): the 27B's MLP gate and up in one run, 34816.
constexpr int kRoundPartsColumns = 36864;
static_assert(kRoundCounts == kRoundPartsColumns / 8, "a counter for each tile of 8 of a split launch's columns");
constexpr uintptr_t kScratchAlign = 256;

}  // namespace

// The 1..16-row GEMMs' three planes in a session's round set (lay_out: first in its scratch, which starts its
// arena): from one plane's start to the next's, for rows of K values, 16 rows of K values rounded up to 256 KiB and
// at least 512 KiB (512 up to K = 16384, 768 up to 24576, 1024 up to 32768).  Every block of the skinny GEMMs
// (k_gemm_skinny and its kin) reads all three planes, so where in a 2 MiB page they lie changes the GEMM's speed.
// `cuda_bench planes N K ROWS K_MAX 8 KIB,...` times the GEMM with its planes from the start of each of 8 pages,
// plane_gap and each spacing listed apart, against random offsets of those pages with the planes one after the other
// (where a scratch carved anywhere in a page has them).  On the bf16 shapes of Qwen3-8B, Qwen3.8-27B (with EAGLE-4's
// and a 5-tap DFlash2's GEMMs), gpt-oss-20b, Gemma-4-E2B, 32B and 70B dense models at 8 and 16 rows, 37 in all, with
// each GPU's table's configurations, plane_gap's spacing (the mean of the 8 pages) against the random offsets' mean:
// RTX PRO 6000 Server -6.9% to +1.1% (the random offsets' slowest up to +22.5%; with the Workstation table's
// configurations -7.0% to +0.4%), A100 -8.0% to +0.5%, L40S -11.9% to 0.0%, H100 -3.5% to +3.0% (+0.8% at most up
// to K = 16384; there one placement's time also varies from page to page, by 6.8% or more for a tenth of them, 1.6%
// on the RTX PRO 6000).  At K = 17408 (the 27B's MLP down projection) 768 KiB beats 640 at 16 rows by 0.3% (H100)
// to 1.1% (L40S), at 8 rows by 1.2% (RTX PRO 6000) and 4.0% (A100), and is within 0.2% of it at 8 rows on the
// others, though 16 rows of its third plane then run 32 KiB into the next page.
size_t plane_gap(int K) {
  constexpr size_t kLeast = size_t(512) << 10, kStep = size_t(256) << 10;
  const size_t rows16 = size_t(16) * size_t(K) * sizeof(bf16);
  return std::max(kLeast, (rows16 + kStep - 1) / kStep * kStep) / sizeof(bf16);
}

bf16* Scratch::plane(int i, int rows, int K, const char* what) const {
  if (i < 0 || i >= 3 || rows < 0 || K < 0 || rows > planes_rows || K > planes_k) {  // a sizing bug in the backend
    std::fprintf(stderr, "flyx-cuda: %s needs plane %d of 3, of %d rows of %d values, the scratch holds %d of %d\n",
                 what, i, rows, K, planes_rows, planes_k);
    std::abort();
  }
  return planes + size_t(i) * (planes_gap ? planes_gap : plane_gap(K));
}

namespace {
// Buffers one after another from an address, each at its alignment.
struct Carve {
  uintptr_t at;
  template <class T>
  T* take(size_t n, uintptr_t align = alignof(T)) {
    at = (at + align - 1) / align * align;
    T* p = reinterpret_cast<T*>(at);
    at += n * sizeof(T);
    return p;
  }
};

// The scratch's layout from `base` (a multiple of kScratchAlign): the one description that both sizes the scratch
// (from 0) and carves it.  Returns where it ends.
// A round set's 1..16-row GEMMs' planes come first, plane_gap(K) apart, planes_at into it (a session's round set
// starts its arena: build_seq): 0, or for an NVFP4 stack (RowNeeds::fp4, whose GEMMs read the high plane alone) its
// GPU's table's nvfp4_planes_kib (the measurements: there).  Counters stay dedicated (kernels expect them zeroed
// between launches); the other GEMM staging areas are mutually exclusive per launch (the round kernels' 8-bit
// staging, of 1..16 rows or a wide round's, vs >16-row 8-bit block GEMMs of a prompt pass vs >16-row bf16/NVFP4/non-Q8
// GEMMs) and share one union base, where another scratch's planes lie one after the other.
uintptr_t lay_out(uintptr_t base, int rows, int k_max, bool q8_parts, bool f32_rows, bool need_glu, bool need_q4,
                  size_t planes_at, const ScratchRoom& room, Scratch* s) {
  Carve c{base};
  const bool first = planes_at != kPlanesStaged;
  s->planes_rows = std::min(rows, 16);
  s->planes_k = k_max;
  // From the first plane's start to the last's end: plane_gap grows with K, so k_max's rows take the most.
  s->planes_gap = first ? 0 : size_t(s->planes_rows) * k_max;
  const size_t planes = 2 * (first ? plane_gap(k_max) : s->planes_gap) + size_t(s->planes_rows) * k_max;
  if (first) {
    c.at += planes_at;
    s->planes = c.take<bf16>(planes, 256);
  }
  // Dedicated zeroed tile counters and per-row scales (tiny, shared across paths).
  s->row_scale = c.take<float>(size_t(std::max(rows, 16) + 3) / 4 * 4, 16);
  // Shared by split Q8 round GEMMs (k_round_blocks_split) and fused relative-attention round combine (k_rel_round_gqa).
  s->round_count_cap = kRoundCounts;
  s->round_count = c.take<int>(s->round_count_cap, 16);
  // The NVFP4 TMA GEMM's split partial sums (ScratchRoom::fp4_parts): dedicated as the counters are, so no staging
  // area a launch's inputs may lie in (a wide round's rows, a GLU's) is ever written under them.
  if (room.fp4_parts) {
    s->fp4_parts_cap = room.fp4_parts;
    s->fp4_parts = c.take<float>(room.fp4_parts, 256);
  }
  if (rows > 16 && q8_parts) s->q8_count = c.take<int>(kQ8Tiles, 16);
  if (q8_parts) {
    s->side_count_cap = kSideColumns / 8;
    s->side_count = c.take<int>(s->side_count_cap, 16);
  }
  const uintptr_t work = (c.at + kScratchAlign - 1) / kScratchAlign * kScratchAlign;

  // Branch 1: 8-bit block-weight staging (q8, q8_scale) followed by either a prompt pass's q8_parts (more than 16
  // rows) OR the round kernels' staging (the planes where not first, pairs, q8_sums, q8_glu, round_parts,
  // side_parts).  A pass takes one of them: its 8-bit GEMMs are the round kernels at 1..16 rows and in a round of any
  // rows (a wide round's: Launch::round_rows; gemm_blocks.cu), else the prompt pass's, which alone read q8_parts.
  Carve cq{work};
  // A round's rows: 16 of k_max, or more where a group launch's inputs or a wide round's rows take them
  // (ScratchRoom::round_q8).
  s->q8_round_cap = std::max(size_t(16) * k_max, (room.round_q8 + 31) / 32 * 32);
  const size_t q8 = std::max(size_t(std::max(rows, 16)) * k_max, s->q8_round_cap);
  s->q8 = cq.take<int8_t>(q8, 256);
  s->q8_scale = cq.take<float>(q8 / 32, 16);  // 16-byte aligned: k_round_blocks_warps reads 4 groups' at once
  const uintptr_t q_tail = (cq.at + kScratchAlign - 1) / kScratchAlign * kScratchAlign;

  Carve cb{q_tail};
  if (rows > 16 && q8_parts) {
    s->q8_parts_cap = kQ8PartsFloats;
    s->q8_parts = cb.take<float>(kQ8PartsFloats, 256);
  }

  Carve ca{q_tail};
  if (!first) s->planes = ca.take<bf16>(planes, 256);
  s->pairs_cap = pairs_values(rows, k_max);
  s->pairs = ca.take<uint16_t>(s->pairs_cap, 256);
  s->q8_sums = ca.take<float>(s->q8_round_cap / 16, 16);  // a round's: a sum each 16 values
  // a round's GLU in 8 bits, beside the gate|up GEMM's input (Launch::glu)
  s->q8_glu_cap = size_t(16) * k_max;
  s->q8_glu_scale = ca.take<float>(s->q8_glu_cap / 32, 256);
  s->q8_glu_sums = ca.take<float>(s->q8_glu_cap / 16, 256);
  s->q8_glu = ca.take<int8_t>(s->q8_glu_cap, 256);
  if (q8_parts) {  // a round's split streams (k_round_blocks_split): 4 sets of 16 rows, kRoundPartsColumns a launch
    // (a wide round's launch: of its rows, ScratchRoom::wide_rows)
    s->round_parts_cap = size_t(4) * std::clamp(room.wide_rows, 16, kRoundWideRows) * kRoundPartsColumns;
    s->round_parts = ca.take<float>(s->round_parts_cap, 256);
    s->side_parts_cap = size_t(4) * 16 * kSideColumns;  // a launch on the side stream (side_scratch)
    s->side_parts = ca.take<float>(s->side_parts_cap, 256);
  }
  uintptr_t end = std::max(cb.at, ca.at);

  // Branch 2: >16-row bf16 / NVFP4 / non-Q8 block staging (mutually exclusive with Branch 1).
  s->abuf_cap = rows > 16 ? size_t(rows) * k_max : 0;
  s->pass_rows = rows > 16 ? rows : 0;
  if (s->abuf_cap) {
    Carve cc{work};
    s->abuf = cc.take<bf16>(s->abuf_cap, 256);
    const uintptr_t c_tail = (cc.at + kScratchAlign - 1) / kScratchAlign * kScratchAlign;
    // Non-Q8 GGML block weights use run_sums; bf16/NVFP4 use glu/q4/af32/glu_amax (never together).
    Carve cblk{c_tail};
    s->run_sums = cblk.take<float>(s->abuf_cap / 16, 16);
    Carve cfp{c_tail};
    if (need_q4 || f32_rows) {
      // prefill rows in NVFP4 (gemm_w4a4): K / 2 code bytes, K / 16 scale bytes and a float per row
      s->q4 = cfp.take<uint8_t>(s->abuf_cap / 2, 256);
      s->q4_scale = cfp.take<uint8_t>(s->abuf_cap / 16, 256);
      s->q4_inv = cfp.take<float>(size_t(rows), 256);
    }
    if (need_glu || f32_rows) {
      // the activated rows (gemm_glu_staged), I <= k_max
      s->glu_cap = s->abuf_cap;
      s->glu = cfp.take<bf16>(s->glu_cap, 256);
    }
    if (f32_rows) {  // NVFP4 inputs rounded once from float32
      s->af32 = cfp.take<float>(s->abuf_cap, 256);
      s->glu_amax = cfp.take<float>(size_t(rows), 256);
    }
    end = std::max(end, std::max(cblk.at, cfp.at));
  }
  return end;
}
}  // namespace

size_t scratch_bytes(int rows, int k_max, bool q8_parts, bool f32_rows, bool need_glu, bool need_q4, size_t planes_at,
                     const ScratchRoom& room) {
  Scratch s;
  return lay_out(0, rows, k_max, q8_parts, f32_rows, need_glu, need_q4, planes_at, room, &s);
}

Scratch scratch_carve(void* mem, size_t bytes, int rows, int k_max, bool q8_parts, bool f32_rows, bool need_glu,
                      bool need_q4, size_t planes_at, const ScratchRoom& room) {
  Scratch s;
  const uintptr_t base = reinterpret_cast<uintptr_t>(mem);
  const uintptr_t end = lay_out(base, rows, k_max, q8_parts, f32_rows, need_glu, need_q4, planes_at, room, &s);
  if (base % kScratchAlign || end - base > bytes) {  // a sizing bug in the caller, not a condition to recover from
    std::fprintf(stderr, "flyx-cuda: scratch for %d rows of %d needs %zu bytes from a %zu-byte boundary, has %zu\n",
                 rows, k_max, size_t(end - base), size_t(kScratchAlign), bytes);
    std::abort();
  }
  return s;
}

Scratch scratch_in(void* mem, size_t bytes, int rows, int k_max, bool q8_parts, bool f32_rows, size_t planes_at,
                   const ScratchRoom& room) {
  Scratch s = scratch_carve(mem, bytes, rows, k_max, q8_parts, f32_rows, true, true, planes_at, room);
  // The tiles' counters start at zero; every GEMM leaves them so.  Waited for: callers launch on streams that do
  // not wait for the default one.
  if ((s.q8_count && cudaMemset(s.q8_count, 0, kQ8Tiles * sizeof(int)) != cudaSuccess) ||
      (s.round_count && cudaMemset(s.round_count, 0, s.round_count_cap * sizeof(int)) != cudaSuccess) ||
      (s.side_count && cudaMemset(s.side_count, 0, s.side_count_cap * sizeof(int)) != cudaSuccess) ||
      ((s.q8_count || s.round_count) && cudaDeviceSynchronize() != cudaSuccess)) {
    std::fprintf(stderr, "flyx-cuda: scratch_in: %s\n", cudaGetErrorString(cudaGetLastError()));
    std::abort();
  }
  return s;
}

Scratch glu_inputs(const Scratch& s) {
  Scratch g = s;
  g.q8 = s.q8_glu;
  g.q8_scale = s.q8_glu_scale;
  g.q8_sums = s.q8_glu_sums;
  g.q8_round_cap = s.q8_glu_cap;
  return g;
}

Scratch pass_rows_at(const Scratch& s, void* mem, int rows, int K) {
  Scratch g = s;
  g.q8 = static_cast<int8_t*>(mem);
  g.q8_scale = reinterpret_cast<float*>(g.q8 + pass_rows_bytes(rows, K) - size_t(rows) * (K / 32) * sizeof(float));
  return g;
}

Scratch side_scratch(const Scratch& s) {
  Scratch g = s;
  g.round_parts = s.side_parts;
  g.round_parts_cap = s.side_parts_cap;
  g.round_count = s.side_count;
  g.round_count_cap = s.side_count_cap;
  g.fp4_parts = nullptr;  // one set of NVFP4 split sums a round set: a launch beside the main stream takes whole tiles
  g.fp4_parts_cap = 0;
  return g;
}

Scratch planes_scratch(const Scratch& s, bf16* planes, int rows, int K) {
  Scratch g = s;
  g.planes = planes;
  g.planes_rows = rows;
  g.planes_k = K;
  g.planes_gap = size_t(rows) * size_t(K);
  return g;
}

Scratch group_input(const Scratch& s, int input, int rows, int K) {
  const size_t at = size_t(input) * size_t(rows) * size_t(K);
  check_fits(at + size_t(rows) * size_t(K), s.q8_round_cap, "a group's input in 8 bits");
  return round_rows_from(s, size_t(input) * size_t(rows), K);  // (an input's rows after those of the inputs before)
}

Scratch round_rows_from(const Scratch& s, size_t row0, int K) {
  const size_t at = row0 * size_t(K);
  check_fits(at, s.q8_round_cap, "a wide round's rows in 8 bits");
  Scratch g = s;
  g.q8 = s.q8 + at;
  g.q8_scale = s.q8_scale + at / 32;
  g.q8_sums = s.q8_sums + at / 16;
  g.q8_round_cap = s.q8_round_cap - at;
  return g;
}

// A staging request larger than the scratch is a sizing bug in the backend, not a condition to recover from.
void check_fits(size_t n, size_t cap, const char* what) {
  if (n <= cap) return;
  std::fprintf(stderr, "flyx-cuda: %s needs %zu elements of scratch, has %zu\n", what, n, cap);
  std::abort();
}

// Where a fused producer leaves `rows` rows of K values for gemm_presplit /
// gemm_fp4_presplit: split for the skinny GEMMs (up to 16 rows), else rounded
// to bf16 in the prefill GEMM's input buffer, or in float32 where the scratch
// has room for them (NVFP4 inputs: the W4A4 kernels round once);
// q8 (GGML block weights with 8-bit inputs): in 8 bits where the block
// kernels read them, a round's layout with its sums up to 16 rows and for a
// wide round's rows (Launch::round_rows), a prefill pass's beyond.
Out split_out(const Launch& L, int rows, int K, bool q8) {
  const Scratch& sc = scratch(L);
  if (q8) {
    const bool round = rows <= 16 || L.round_rows;
    check_fits(size_t(rows) * K, round ? sc.q8_round_cap : sc.abuf_cap, "a fused producer in 8 bits");
    Out o{nullptr, nullptr, nullptr, nullptr};
    o.q8 = sc.q8;
    o.q8_d = sc.q8_scale;
    o.q8_sums = round ? sc.q8_sums : nullptr;
    o.q8_k = K;
    return o;
  }
  if (rows <= 16) {
    constexpr const char* what = "a fused producer";
    return Out{nullptr, sc.plane(0, rows, K, what), sc.plane(1, rows, K, what), sc.plane(2, rows, K, what)};
  }
  check_fits(size_t(rows) * K, sc.abuf_cap, "a fused producer");
  if (sc.af32) {
    Out o{nullptr, nullptr, nullptr, nullptr};
    o.f32 = sc.af32;
    return o;
  }
  return Out{nullptr, sc.abuf, nullptr, nullptr};
}

Out split_out_slice(const Launch& L, int total_rows, int row_offset, int K, bool q8) {
  Out o = split_out(L, total_rows, K, q8);
  if (row_offset > 0) {
    const size_t off = size_t(row_offset) * size_t(K);
    if (o.q8) {
      o.q8 += off;
      o.q8_d += off / 32;
      if (o.q8_sums) o.q8_sums += off / 16;
    } else if (o.f32) {
      o.f32 += off;
    } else if (o.hi) {
      o.hi += off;
      if (o.mid) {
        o.mid += off;
        o.lo += off;
      }
    }
  }
  return o;
}

namespace {
__global__ void k_compiled_for() {}
}  // namespace

// Thread block clusters and programmatic dependent launch: the device has them and the code that runs on it was
// compiled for them.  A build without sm_90 code runs on an H100 or a B200 from an older architecture's PTX,
// compiled when it loads (__CUDA_ARCH__ 890 for a build of 80;86;89;120): there the GDN round is a stub that traps
// (gdn.cu) and pdl_wait() waits for nothing (device.cuh), so neither may be launched.  Every kernel of the library
// is compiled for the same architectures, so one kernel's PTX version is theirs (llama.cpp checks its highest
// compiled architecture the same way, ggml_cuda_highest_compiled_arch).
int compiled_arch() {
  static const int arch = [] {
    cudaFuncAttributes a{};
    const bool ok = cudaFuncGetAttributes(&a, k_compiled_for) == cudaSuccess;
    cudaGetLastError();  // clear the error a missing kernel image leaves behind
    return ok ? a.ptxVersion : 0;
  }();
  return arch;
}

bool sm90_or_newer() {
  static const bool yes = [&] {
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    return major >= 9 && compiled_arch() >= 90;
  }();
  return yes;
}

int device_sm_count() {
  static const int sms = [] {
    int dev = 0, n = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return n > 0 ? n : 1;
  }();
  return sms;
}

bool tensor_cores_halve_f32() {
  static const bool halve = [] {
    int dev = 0;
    cudaDeviceProp props;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&props, dev) == cudaSuccess)
      return std::strstr(props.name, "GeForce") != nullptr;
    cudaGetLastError();
    return false;
  }();
  return halve;
}

size_t device_l2_cache_bytes() {
  static const size_t bytes = [] {
    int dev = 0, capacity = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&capacity, cudaDevAttrL2CacheSize, dev) == cudaSuccess && capacity > 0)
      return size_t(capacity);
    cudaGetLastError();
    return size_t(0);
  }();
  return bytes;
}

size_t device_max_smem_optin() {
  static const size_t limit = [] {
    int dev = 0, bytes = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    return bytes > 0 ? size_t(bytes) : size_t(48 * 1024);
  }();
  return limit;
}

int one_block_carveout(size_t smem) {
  static const size_t sm = [] {
    int dev = 0, bytes = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess && bytes > 0)
      return size_t(bytes);
    cudaGetLastError();
    return size_t(0);
  }();
  return smem == 0 || smem > sm ? -1 : int((smem * 100 + sm - 1) / sm);
}

int least_carveout(const cudaFuncAttributes& kernel, int threads) {
  static const cudaOccDeviceProp device = [] {
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
      cudaGetLastError();
      return cudaOccDeviceProp();  // compute capability 0: a device the calculator does not know
    }
    return cudaOccDeviceProp(p);
  }();
  const cudaOccFuncAttributes attributes(kernel);
  cudaOccResult r{};
  auto blocks_at = [&](int percent) {
    cudaOccDeviceState state;
    state.carveoutConfig = percent;
    r = cudaOccResult{};
    return cudaOccMaxActiveBlocksPerMultiprocessor(&r, &device, &attributes, &state, threads, 0) == CUDA_OCC_SUCCESS
               ? r.activeBlocksPerMultiprocessor
               : 0;
  };
  const int most = blocks_at(SHAREDMEM_CARVEOUT_MAX_SHARED);
  if (most < 1 || device.sharedMemPerMultiprocessor == 0) return -1;
  // A preference too small for one block's shared memory is not kept (the driver fits a block whatever it says), so
  // the search starts where it holds a block; from there blocks an SM only grow with the carveout.
  const size_t block = r.allocatedSharedMemPerBlock, sm = device.sharedMemPerMultiprocessor;
  int lo = int(std::min<size_t>((block * 100 + sm - 1) / sm, SHAREDMEM_CARVEOUT_MAX_SHARED));
  int hi = SHAREDMEM_CARVEOUT_MAX_SHARED;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (blocks_at(mid) >= most) hi = mid;
    else lo = mid + 1;
  }
  return lo;
}

namespace {

template <bool Aligned>
__global__ void k_rows_to_bf16(const float* __restrict__ x, int ldx, int K, int total, __nv_bfloat162* __restrict__ out) {
  pdl_trigger();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;  // one pair
  if (i >= total) return;
  const int r = i / (K / 2), c = 2 * (i - r * (K / 2));
  if constexpr (Aligned) {
    const float2 v = *reinterpret_cast<const float2*>(x + size_t(r) * ldx + c);
    out[i] = __floats2bfloat162_rn(v.x, v.y);
  } else {
    out[i] = __floats2bfloat162_rn(x[size_t(r) * ldx + c], x[size_t(r) * ldx + c + 1]);
  }
}

}  // namespace

void rows_to_bf16(const float* x, int ldx, int rows, int K, bf16* out, cudaStream_t st) {
  const int total = int(size_t(rows) * K / 2);
  auto* dst = reinterpret_cast<__nv_bfloat162*>(out);
  const bool aligned = (ldx % 2 == 0) && (reinterpret_cast<uintptr_t>(x) % 8 == 0);
  if (aligned) k_rows_to_bf16<true><<<ceil_div(total, 256), 256, 0, st>>>(x, ldx, K, total, dst);
  else k_rows_to_bf16<false><<<ceil_div(total, 256), 256, 0, st>>>(x, ldx, K, total, dst);
}

}  // namespace flyx::cuda
