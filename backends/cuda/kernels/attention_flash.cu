// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Prefill attention on tensor cores (FlashAttention-2 style).
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/common/table_reach.cuh"
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/gemm_tables.inc"

namespace flyx::cuda {
namespace {

// ---- prefill attention on tensor cores (FlashAttention-2 style) --------------------------
// One block: 64 query rows (4 warps x 16) of one query head, or of kFlashPack query heads of one KV head (GQA
// packing, 4 warps a head: each key and value tile read, and on FP8 caches converted, once for all of them).  Keys and
// values stream through shared memory KT at a time, the value tile loading behind Q K^T and the next key tile behind
// P V (cp.async); S = Q K^T and O += P V on mma.m16n8k16 (binary16 in, as the caches: q and P rounded to it; fp32
// accumulate); the softmax is online in registers; P goes from the S accumulators straight into the A fragments of
// the P V product.  Causal: row r (position base + r) sees keys up to it; key tiles past a warp's last row are
// skipped.  The output gate (sigmoid(gate)) is applied on the way out.
// A packed block's warp runs a block a head's code (one instance: the same machine code) for its head's rows, on the
// same tiles in the same order (they depend on the rows alone, which a block's heads share), so a row's bits do not
// depend on the packing; in a KV head's last block of an odd group the second head's warps have no head and only load.
__device__ __forceinline__ void ldmatrix_x4_s(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}
__device__ __forceinline__ void ldmatrix_x4_t_s(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

// 2^x on the SFU alone (results below 2^-126 flushed to zero: a probability that small adds nothing to a sum of at
// least one, and binary16 P holds none below 2^-24).  exp2f gives the same bits for every result of 2^-126 or more
// (its other instructions only make the smaller results subnormal).
__device__ __forceinline__ float ex2_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

template <int HD>
__host__ __device__ constexpr int flash_kt() { return HD >= 256 ? 32 : 64; }
// Where k_flash_prefill keeps a warp's q rows: in registers (Q K^T's A fragments, read from global memory once) at head
// dim 128, where a packed block's q in shared memory (34 KB) is what limits the blocks an SM holds and the registers
// are spent anyway (one block of 256 threads an SM: 238..242 registers on sm_120); in shared memory, read again each
// tile, at head dims 32 and 64, which hold two such blocks an SM on 128 registers (101..128 on sm_120) that q's
// fragments (8, 16 registers) would pass, and at 256, whose 64 would not fit beside o's 128.
template <int HD>
__host__ __device__ constexpr bool flash_q_regs() { return HD == 128; }
// Whether an FP8 or NVFP4 cache's tile stages its bytes and scales in shared memory (cp.async, issued a phase ahead
// of their conversion): every head dim but 256, whose packed block has no room beside its q and tiles (99 KB); there a
// tile is read and converted where it lands.
template <int HD>
__host__ __device__ constexpr bool flash_scaled_staged() { return HD <= 128; }
// The query heads of one KV head a packed k_flash_prefill block takes (128 threads a head).  Two keep the kernel's
// register limit (255 at 256 threads, as at 128) and fit every head dim's shared memory on 99 KB (head dim 256: 99 KB).
constexpr int kFlashPack = 2;
// k_flash_prefill's shared memory: the q rows of `heads` heads (where not in registers), a key tile and a value tile,
// and on FP8 / NVFP4 caches a tile's staged bytes and scales (where staged).
template <int HD, kv_storage::KvFormat F>
constexpr size_t flash_smem(int heads = 1) {
  constexpr size_t kt = flash_kt<HD>();
  constexpr size_t stage =
      F == kv_storage::KvFormat::fp8 && flash_scaled_staged<HD>()
          ? kt * HD + kt * HD / 16 * sizeof(float)
          : F == kv_storage::KvFormat::nvfp4 && flash_scaled_staged<HD>()
                ? kt * (HD / 32) * (16 + 4 + sizeof(float))
                : 0;
  return ((flash_q_regs<HD>() ? 0 : size_t(64) * heads) + 2 * kt) * (HD + 8) * sizeof(kv16) + stage;
}

// A window's softmax state (FlashWindow) of a warp's rows wrow0 + g and + 8 of head h, as the warp
// holds it: the maximum (the same in the four lanes of a row), each lane's sum, the FP8 value-scale exponent (p[5]),
// and the lane's output columns 8 n + 2 t (+1).  Exact both ways, so the windows give one pass's bits.  A warp with
// some of a head's `full` columns (k_flash_prefill512's halves): its own from 8 n0 on, the header only if `header`.
template <int NT, bool StoreVe = false>
__device__ __forceinline__ void flash_state(bool store, float* state, int nh, int h, int wrow0, int rows, int g, int t,
                                            float (&o)[NT][4], float (&m)[2], float (&l)[2], int (*ve)[2] = nullptr,
                                            int n0 = 0, int full = NT * 8, bool header = true) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    float* p = state + (size_t(row) * nh + h) * kFlashStateFloats(full);
    if (store) {
      if (header && t == 0) {
        p[0] = m[half];
        if constexpr (StoreVe) p[5] = __int_as_float((*ve)[half]);
      }
      if (header) p[1 + t] = l[half];
    } else {
      m[half] = p[0];
      l[half] = p[1 + t];
      if constexpr (StoreVe) (*ve)[half] = __float_as_int(p[5]);
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float& x = p[8 + (n0 + n) * 8 + 2 * t + e];
        if (store) x = o[n][2 * half + e];
        else o[n][2 * half + e] = x;
      }
  }
}

// The window of the kernels' instances without FlashWindow's sinks, sliding window and ring: its other fields in their
// layout (those instances' parameters), the three none (constants).
struct FlashKeys {
  int k_lo = 0, k_hi = INT_MAX;
  float* state = nullptr;
  bool first = true, last = true;
  bool history = false;
  static constexpr const float* sinks = nullptr;
  static constexpr int sliding = 0, ring = 0;
};
FlashKeys flash_keys(const FlashWindow& w) { return FlashKeys{w.k_lo, w.k_hi, w.state, w.first, w.last, w.history}; }

// EXT: FlashWindow's sinks, sliding window and ring (gpt-oss's attention: launch_flash_general's instance of their
// own); the other instance takes FlashKeys.
// A block of 128 heads threads takes `heads` query heads (1, or kFlashPack: launch_flash_prefill): blockIdx.x is a KV
// head's ceil(G / heads) blocks in turn (heads 1: the query head), warp w the head slot w / 4 and rows 16 (w % 4); the
// row blocks with the most keys run first (blockIdx.y counted from the last).
// A tile in two phases, one barrier each (FlashAttention-2's order, a key tile and a value tile in shared memory):
// past the first barrier the key tile is in and every warp is done with the value tile, whose loads go out behind
// Q K^T and the softmax; past the second the value tile is in and every warp is done with the key tile, whose next
// tile's loads go out behind P V.  binary16 tiles load by cp.async; an FP8 tile's e4m3 bytes and scales stage the
// same way (flash_fp8_staged), each thread converting the pieces it loaded where the tile lands (e4m3 times its
// scale, rounded to binary16), or at head dim 256 are read and converted there.
// Per warp and tile: Q K^T (a key tile's two B fragments in one ldmatrix, and a value tile's), the softmax of a lane's
// two rows as one stretch (their maxima as trees: exact in any order; alpha 1 exactly where a row's maximum does not
// grow, o rescaled on one vote of the warp, as times 1 gives the same bits; exponents on the SFU alone, ex2_ftz),
// every product and sum rounded on its own (__fmul_rn, __fsub_rn, __fadd_rn: numerics.md rule 2), a row's sum taking
// its keys in their order.  A tile none of whose keys the warp's rows mask takes the same operations without the
// mask's tests (full), so a row's bits do not depend on which of the two its warp runs.
// Two packed blocks an SM at head dims 32 and 64 (128 registers a thread, their shared memory under half an SM's); one
// at 128 and 256, whose o alone takes 64 and 128 registers.
template <int HD, kv_storage::KvFormat F, bool EXT = false>
__global__ void __launch_bounds__(128 * kFlashPack, HD <= 64 ? 2 : 1)
    k_flash_prefill(const float* __restrict__ q, KvRef kv, int nh, int nkv, int rows, float scale, const DevParams* P,
                    int pos_add, const float* __restrict__ gate, int ld_gate, Out out, int ld_out,
                    std::conditional_t<EXT, FlashWindow, FlashKeys> win) {
  pdl_trigger();
  constexpr bool FP8 = F == kv_storage::KvFormat::fp8;
  constexpr bool NV = F == kv_storage::KvFormat::nvfp4;
  constexpr bool SCALED = FP8 || NV;
  constexpr int KT = flash_kt<HD>(), LD = HD + 8, NT = HD / 8, ST = KT / 8, KQ = HD / 16, PK = KT / 16;
  constexpr bool kQRegs = flash_q_regs<HD>(), kStaged = SCALED && flash_scaled_staged<HD>();
  // a tile's 16-byte pieces (8 binary16 values, 16 e4m3 bytes, or 32 NVFP4 nibbles) and max per thread (128 threads)
  constexpr int kPerPiece = NV ? 32 : FP8 ? 16 : 8, kPieces = KT * HD / kPerPiece, kMine = (kPieces + 127) / 128;
  constexpr size_t kTile = size_t(KT) * LD * sizeof(kv16);
  const int threads = int(blockDim.x), heads = threads / 128;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  const size_t q_bytes = kQRegs ? 0 : size_t(64 * heads) * LD * sizeof(kv16);
  // [64 heads][LD] (q in shared memory): head slot s's rows from 64 s
  [[maybe_unused]] kv16(*Qs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);
  kv16(*Ks)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw + q_bytes);
  kv16(*Vs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw + q_bytes + kTile);
  // FP8 staged: 16 code bytes + 1 row scale float per piece;
  // NVFP4 staged: 16 code bytes (32 dims) + 1 aligned u32 holding its 2 block-scale bytes + 1 row factor float.
  [[maybe_unused]] uint8_t* Rb = sm_raw + q_bytes + 2 * kTile;
  [[maybe_unused]] uint32_t* Rbs = reinterpret_cast<uint32_t*>(Rb + size_t(kPieces) * 16);
  [[maybe_unused]] float* Rs = reinterpret_cast<float*>(Rb + size_t(kPieces) * (NV ? 20 : 16));
  const int group = nh / nkv, per_kv = (group + heads - 1) / heads;  // a KV head's query heads, and its blocks
  const int kvh = int(blockIdx.x) / per_kv, slot0 = int(blockIdx.x) % per_kv * heads;  // its first head's slot
  const int r0 = (int(gridDim.y) - 1 - int(blockIdx.y)) * 64;  // the blocks with the most keys first
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int hslot = slot0 + (warp >> 2);  // the warp's head among its KV head's
  const bool live = hslot < group;        // (none: an odd group's last block's second head)
  const int h = kvh * group + hslot;      // the warp's query head (heads 1: blockIdx.x)
  const int base = P->position + pos_add;
  const int wrow0 = r0 + (warp & 3) * 16;  // this warp's first query row
  const int last_row = min(rows, r0 + 64) - 1;
  const int kend = base + last_row + 1;  // keys this block needs: [0, kend)
  const int kwin = min(kend, win.k_hi);  // of them, the window's: [win.k_lo, kwin)
  // a sliding window: from the tile of KT keys (counted from position 0) that holds the block's first row's first key,
  // so a row's tiles are the same whichever pass holds it (numerics.md K): its keys past the window masked, a tile of
  // them leaving the softmax's state as it is (the keys before the window, in the ring or not, are written: finite)
  const int kfirst = EXT && win.sliding ? max(win.k_lo, max(0, base + r0 + 1 - win.sliding) / KT * KT) : win.k_lo;
  const float sl2 = scale * 1.4426950408889634f;
  // The loads of the tile at k0 of the keys or (values) the values: binary16 into dst (a ring's slots in turn; a
  // position past the window zero-filled, from the tile's first slot, which is in it), FP8 e4m3 bytes and scales into
  // the stage (zeros past the window), or none (FP8 at head dim 256: read where the tile lands).  A thread's pieces are
  // the same in every tile and phase (p = tid + 128 heads i), so it alone reads the stage's pieces it loaded.
  auto issue = [&](kv16(*dst)[LD], bool values, int k0) {
    (void)dst, (void)values, (void)k0;
    if constexpr (!SCALED) {
      const kv16* src = static_cast<const kv16*>(values ? kv.v : kv.k);
      const int ring = EXT ? win.ring : 0, rk0 = ring ? k0 % ring : k0;
#pragma unroll
      for (int i = 0; i < kMine; ++i) {
        const int p = tid + i * threads;
        if (p >= kPieces) break;
        const int r = p / (HD / 8), c = 8 * (p % (HD / 8));
        int slot = rk0 + r;
        if (ring && slot >= ring) slot %= ring;
        const bool ok = k0 + r < kwin;
        // the destinations' rows through opaque(): CUDA 13.4's staging rule (common/device.cuh)
        cp_async16(&dst[opaque(r)][c], src + (size_t(ok ? slot : rk0) * nkv + kvh) * HD + c, ok);
      }
      cp_async_commit();
    } else if constexpr (kStaged && FP8) {
      const uint8_t* src = static_cast<const uint8_t*>(values ? kv.v : kv.k);
#pragma unroll
      for (int i = 0; i < kMine; ++i) {
        const int p = tid + i * threads;
        if (p >= kPieces) break;
        const int r = p / (HD / 16), c = 16 * (p % (HD / 16)), pos = k0 + r;
        const bool ok = pos < kwin;
        const int at = ok ? pos : k0;  // (k0 is in the window)
        const float* sc = values ? kv.vscales(at) : kv.kscales(at);
        cp_async16(Rb + 16 * opaque(p), src + (size_t(at) * nkv + kvh) * HD + c, ok);
        cp_async4(Rs + opaque(p), sc + size_t(at) * nkv + kvh, ok);
      }
      cp_async_commit();
    } else if constexpr (kStaged && NV) {
      const uint8_t* src = static_cast<const uint8_t*>(values ? kv.v : kv.k);
      const size_t pr = size_t(KvRef::nvfp4_row(nkv, HD));
      const size_t code_bytes = size_t(nkv) * size_t(HD / 2);
#pragma unroll
      for (int i = 0; i < kMine; ++i) {
        const int p = tid + i * threads;
        if (p >= kPieces) break;
        const int r = p / (HD / 32), c32 = p % (HD / 32), pos = k0 + r;
        const bool ok = pos < kwin;
        const int at = ok ? pos : k0;
        const uint8_t* rowp = src + size_t(at) * pr;
        const size_t off = size_t(kvh) * size_t(HD / 16) + size_t(2 * c32);
        const float* sc = values ? kv.vscales(at) : kv.kscales(at);
        cp_async16(Rb + 16 * opaque(p), rowp + size_t(kvh) * size_t(HD / 2) + size_t(16 * c32), ok);
        cp_async4(Rbs + opaque(p), rowp + code_bytes + (off & ~size_t(3)), ok);
        cp_async4(Rs + opaque(p), sc + size_t(at) * nkv + kvh, ok);
      }
      cp_async_commit();
    }
  };
  // ... and the tile landing in dst: this thread's loads in (binary16), or its pieces converted into dst (FP8 / NVFP4:
  // decoded value times its key's row factor, rounded to binary16; zeros past the window)
  auto land = [&](kv16(*dst)[LD], bool values, int k0) {
    (void)dst, (void)values, (void)k0;
    if constexpr (!SCALED) {
      cp_async_wait<0>();
    } else if constexpr (FP8) {
      if constexpr (kStaged) cp_async_wait<0>();  // the stage's pieces this thread loaded
#pragma unroll
      for (int i = 0; i < kMine; ++i) {
        const int p = tid + i * threads;
        if (p >= kPieces) break;
        const int r = p / (HD / 16), c = 16 * (p % (HD / 16));
        uint4 w = make_uint4(0, 0, 0, 0);
        float sc = 0.f;
        if constexpr (kStaged) {
          w = *reinterpret_cast<const uint4*>(Rb + 16 * p);
          sc = Rs[opaque(p)];
        } else {
          const int pos = k0 + r;
          if (pos < kwin) {
            const size_t at = (size_t(pos) * nkv + kvh) * HD + c;
            w = *reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(values ? kv.v : kv.k) + at);
            sc = (values ? kv.vscales(pos) : kv.kscales(pos))[size_t(pos) * nkv + kvh];
          }
        }
        const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
        uint32_t hw[8];
#pragma unroll
        for (int x = 0; x < 4; ++x) {  // four e4m3 values a word
          float f[4];
          e4m3x4_to_float(wv[x], f);
          hw[2 * x] = pack_f16(f[0] * sc, f[1] * sc);
          hw[2 * x + 1] = pack_f16(f[2] * sc, f[3] * sc);
        }
        *reinterpret_cast<uint4*>(&dst[opaque(r)][c]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        *reinterpret_cast<uint4*>(&dst[opaque(r)][c + 8]) = make_uint4(hw[4], hw[5], hw[6], hw[7]);
      }
    } else {  // NV
      if constexpr (kStaged) cp_async_wait<0>();
      const size_t pr = size_t(KvRef::nvfp4_row(nkv, HD));
      const size_t code_bytes = size_t(nkv) * size_t(HD / 2);
#pragma unroll
      for (int i = 0; i < kMine; ++i) {
        const int p = tid + i * threads;
        if (p >= kPieces) break;
        const int r = p / (HD / 32), c32 = p % (HD / 32), c = 32 * c32;
        const size_t off = size_t(kvh) * size_t(HD / 16) + size_t(2 * c32);
        uint4 w = make_uint4(0, 0, 0, 0);
        uint32_t bsword = 0;
        float inv = 0.f;
        if constexpr (kStaged) {
          w = *reinterpret_cast<const uint4*>(Rb + 16 * p);
          bsword = Rbs[opaque(p)];
          inv = Rs[opaque(p)];
        } else {
          const int pos = k0 + r;
          if (pos < kwin) {
            const uint8_t* rowp = static_cast<const uint8_t*>(values ? kv.v : kv.k) + size_t(pos) * pr;
            w = *reinterpret_cast<const uint4*>(rowp + size_t(kvh) * size_t(HD / 2) + size_t(16 * c32));
            bsword = *reinterpret_cast<const uint32_t*>(rowp + code_bytes + (off & ~size_t(3)));
            inv = (values ? kv.vscales(pos) : kv.kscales(pos))[size_t(pos) * nkv + kvh];
          }
        }
        const int shift = int((off & size_t(3)) * 8);
        const float sv0 = e4m3_to_float(uint8_t((bsword >> shift) & 0xFFu));
        const float sv1 = e4m3_to_float(uint8_t((bsword >> (shift + 8)) & 0xFFu));
        const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float sv = q < 2 ? sv0 : sv1;
          float f[8];
          e2m1x8_to_float(wv[q], f);
          uint32_t hw[4];
#pragma unroll
          for (int pair = 0; pair < 4; ++pair)
            hw[pair] = pack_f16(__fmul_rn(__fmul_rn(f[2 * pair], sv), inv),
                                __fmul_rn(__fmul_rn(f[2 * pair + 1], sv), inv));
          *reinterpret_cast<uint4*>(&dst[opaque(r)][c + 8 * q]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
        }
      }
    }
  };
  if (kfirst < kwin) issue(Ks, false, kfirst);
  // q in binary16 (rounded to nearest): in registers as the warp's A fragments (rows g and g + 8, columns 2 t (+1) and
  // 2 t + 8 (+1) of each 16), or in shared memory for every head slot of the block (read past the first barrier)
  [[maybe_unused]] uint32_t qa[kQRegs ? KQ : 1][4];
  if constexpr (kQRegs) {
#pragma unroll
    for (int kq = 0; kq < KQ; ++kq)
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        const int row = wrow0 + g + 8 * (x & 1), col = 16 * kq + 2 * t + 8 * (x >> 1);
        float2 v = make_float2(0.f, 0.f);
        if (live && row < rows) v = *reinterpret_cast<const float2*>(q + (size_t(row) * nh + h) * HD + col);
        qa[kq][x] = pack_f16(v.x, v.y);
      }
  } else {
    for (int i = tid; i < heads * 64 * HD / 2; i += threads) {
      const int sr = i / (HD / 2), c = 2 * (i % (HD / 2)), r = sr & 63, hq = slot0 + (sr >> 6);
      float2 v = make_float2(0.f, 0.f);
      if (r0 + r < rows && hq < group)
        v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + kvh * group + hq) * HD + c);
      *reinterpret_cast<__half2*>(&Qs[sr][c]) = __floats2half2_rn(v.x, v.y);
    }
  }
  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  if (!win.first && live) flash_state<NT>(false, win.state, nh, h, wrow0, rows, g, t, o, m, l);
  for (int k0 = kfirst; k0 < kwin; k0 += KT) {
    land(Ks, false, k0);
    __syncthreads();  // the key tile in for every warp (and q, the first time); every warp done with the value tile
    issue(Vs, true, k0);
    // this warp's rows all precede the tile, or are all past it: nothing to compute (its loads and barriers alone)
    const bool skip = !live || wrow0 >= rows || base + wrow0 + 15 < k0 ||
                      (EXT && win.sliding && k0 + KT <= base + wrow0 + 1 - win.sliding);
    // no key of the tile masked for the warp's rows
    const bool full = wrow0 + 15 < rows && k0 + KT - 1 <= base + wrow0 &&
                      (!EXT || !win.sliding || k0 > base + wrow0 + 15 - win.sliding);
    uint32_t pa[PK][4];  // P in binary16: P V's A fragments, 16 keys each
    if (!skip) {
      float s[ST][4];
#pragma unroll
      for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
      for (int kq = 0; kq < KQ; ++kq) {
        uint32_t a[4];
        if constexpr (kQRegs) {
#pragma unroll
          for (int x = 0; x < 4; ++x) a[x] = qa[kq][x];
        } else {
          ldmatrix_x4(a, &Qs[warp * 16 + (lane & 15)][16 * kq + (lane >> 4) * 8]);
        }
#pragma unroll
        for (int j = 0; j < ST; j += 2) {  // keys j * 8 .. + 15: two B fragments
          uint32_t b[4];
          ldmatrix_x4(b, &Ks[j * 8 + (lane & 7) + ((lane >> 4) & 1) * 8][16 * kq + ((lane >> 3) & 1) * 8]);
          mma_f16(s[j], a, b);
          mma_f16(s[j + 1], a, b + 2);
        }
      }
      if (full) {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 4; ++e) s[j][e] = __fmul_rn(s[j][e], sl2);
      } else {  // rows g and g + 8 of the warp's 16
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int row = wrow0 + g + 8 * half, qpos = base + row;
#pragma unroll
          for (int j = 0; j < ST; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int key = k0 + j * 8 + 2 * t + e;
              float& v = s[j][2 * half + e];
              v = (row < rows && key <= qpos && (!EXT || !win.sliding || key > qpos - win.sliding)) ? __fmul_rn(v, sl2)
                                                                                                     : -INFINITY;
            }
        }
      }
      float mx[2];  // each half's largest score: a tree of its lane's, then over its quad
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        float a[ST];
#pragma unroll
        for (int j = 0; j < ST; ++j) a[j] = fmaxf(s[j][2 * half], s[j][2 * half + 1]);
#pragma unroll
        for (int w = ST / 2; w >= 1; w /= 2)
#pragma unroll
          for (int j = 0; j < w; ++j) a[j] = fmaxf(a[j], a[j + w]);
        mx[half] = a[0];
      }
#pragma unroll
      for (int x = 1; x <= 2; x *= 2)
#pragma unroll
        for (int half = 0; half < 2; ++half) mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], x));
      float mnew[2], alpha[2];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        mnew[half] = fmaxf(m[half], mx[half]);
        alpha[half] = m[half] == mnew[half] ? 1.f : ex2_ftz(__fsub_rn(m[half], mnew[half]));  // (no -inf - -inf)
        m[half] = mnew[half];
        l[half] = __fmul_rn(l[half], alpha[half]);
      }
      if (!__all_sync(0xffffffffu, alpha[0] == 1.f && alpha[1] == 1.f)) {  // times 1: the same bits
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          o[n][0] = __fmul_rn(o[n][0], alpha[0]);
          o[n][1] = __fmul_rn(o[n][1], alpha[0]);
          o[n][2] = __fmul_rn(o[n][2], alpha[1]);
          o[n][3] = __fmul_rn(o[n][3], alpha[1]);
        }
      }
      // the probabilities, each half's sum over its keys in their order
      if (full) {  // mnew finite
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              float& v = s[j][2 * half + e];
              v = ex2_ftz(__fsub_rn(v, mnew[half]));
              l[half] = __fadd_rn(l[half], v);
            }
      } else {
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int half = 0; half < 2; ++half) {
              float& v = s[j][2 * half + e];
              v = mnew[half] == -INFINITY ? 0.f : ex2_ftz(__fsub_rn(v, mnew[half]));
              l[half] = __fadd_rn(l[half], v);
            }
      }
#pragma unroll
      for (int kk = 0; kk < PK; ++kk) {
        const int j = 2 * kk;
        pa[kk][0] = pack_f16(s[j][0], s[j][1]);
        pa[kk][1] = pack_f16(s[j][2], s[j][3]);
        pa[kk][2] = pack_f16(s[j + 1][0], s[j + 1][1]);
        pa[kk][3] = pack_f16(s[j + 1][2], s[j + 1][3]);
      }
    }
    land(Vs, true, k0);
    __syncthreads();  // the value tile in for every warp; every warp done with the key tile
    if (k0 + KT < kwin) issue(Ks, false, k0 + KT);
    if (!skip) {
#pragma unroll
      for (int kk = 0; kk < PK; ++kk)
#pragma unroll
        for (int n = 0; n < NT; n += 2) {  // value dims n * 8 .. + 15: two B fragments
          uint32_t b[4];
          ldmatrix_x4_t(b, &Vs[16 * kk + (lane & 15)][(n + (lane >> 4)) * 8]);
          mma_f16(o[n], pa[kk], b);
          mma_f16(o[n + 1], pa[kk], b + 2);
        }
    }
  }
  if (!live) return;  // (the warp's whole: no barrier follows)
  if (!win.last) {  // the next window goes on from here
    flash_state<NT>(true, win.state, nh, h, wrow0, rows, g, t, o, m, l);
    return;
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    // a sink joins the denominator, in the scores' log2 units (exp2 of its excess over the row's maximum, one rounding)
    if (EXT && win.sinks) sum += exp2f(fminf(__fmaf_rn(win.sinks[h], 1.4426950408889634f, -m[half]), 126.f));
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int d = n * 8 + 2 * t + e;
        float v = o[n][2 * half + e] * inv;
        if (gate) v *= 1.f / (1.f + __expf(-gate[size_t(row) * ld_gate + h * HD + d]));
        put(out, size_t(row) * ld_out + h * HD + d, size_t(row) * nh * HD + h * HD + d, v);
      }
  }
}

// Prefill attention for head dim 64 on binary16 caches (gpt-oss's 64 heads of 64 over 8 KV heads), k_flash_prefill's
// tiles of 64 keys on absolute positions, scheduled for long passes: a block 128 query rows of one head (8 warps of 16,
// each key and value tile read from L2 once for all of them), the blocks with the most keys first, unscaled q rounded
// to binary16 in registers as k_flash_prefill rounds it (with scores scaled by scale * log2(e) in float32 via
// __fmul_rn after Q K^T, avoiding FP16 subnormal/precision loss on small q * sl2), a key tile's two B fragments in one
// ldmatrix (and a value tile's).  The tiles are double-buffered with one barrier a tile: past it every thread's loads
// of the tile are in and every warp is done with the other buffer, which the next tile's loads take behind this tile's
// Q K^T (FlashAttention-2's order).  The tiles every row of the block sees whole (a block of rows all in the pass,
// at or below its first row's position, inside the window's keys; no sliding window, no ring) run a loop of their
// own: no mask, no tests, the loads at the keys' own positions (no ring's slots, no zero fill).  In the other loop a
// warp passes over a tile its rows all precede or have all left behind, and takes one none of whose keys its rows mask
// without the mask's tests.
// The softmax of a lane's two rows is one stretch: their maxima as trees (exact: any order, the same value), o rescaled
// on one vote of the warp (not where no row of it gets a larger maximum: alpha 1 exactly), exponents on the SFU alone
// (ex2.approx.ftz), and every product and sum rounded on its own (__fmul_rn, __fadd_rn, __fsub_rn: ptxas contracts none
// of them in either loop), a row's sum taking its keys in their order: both loops give a row the same bits.  A row's
// tiles and their order depend only on its position, so its bits do not depend on its pass (numerics.md K); it takes
// every pass of these heads.  bf16 output (the next GEMM's rows): a lane's two adjacent columns in one store.
constexpr int kFlashPipeRows = 128;  // a block's query rows: 8 warps of 16, all reading every tile
constexpr size_t flash_pipe_smem() { return size_t(4) * 64 * (64 + 8) * sizeof(kv16); }  // K, V x 2 buffers

__global__ void __launch_bounds__(2 * kFlashPipeRows, 2)
    k_flash_prefill_pipe(const float* __restrict__ q, KvRef kv, int nh, int nkv, int rows, float scale,
                         const DevParams* P, int pos_add, const float* __restrict__ gate, int ld_gate, Out out,
                         int ld_out, FlashWindow win, const float* __restrict__ cs, const float* __restrict__ q_bias,
                         int ld_q) {
  pdl_trigger();
  constexpr int HD = 64, KT = 64, LD = HD + 8, NT = HD / 8, ST = KT / 8, KQ = HD / 16;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Kb)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);  // [2][KT][LD]: tiles double-buffered
  kv16(*Vb)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + size_t(2) * KT * LD * sizeof(kv16));
  const int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = (int(gridDim.y) - 1 - int(blockIdx.y)) * kFlashPipeRows;  // the most keys first
  const int g = lane >> 2, t = lane & 3;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;
  const float sl2 = scale * 1.4426950408889634f;  // applied in float32 after Q K^T: scores in log2 units
  kv16(*Qs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);  // q's rows, in binary16, before the tiles
  if (cs) {  // q from the projection's rows as attn_prep makes it (FlashForms::cs), then as below: a thread pairs
             // 4 g .. 4 g + 3 (and their partners + 32) of 4 rows 32 apart, 16 bytes a load, every load issued first
    constexpr int kGroups = HD / 8, kIters = kFlashPipeRows * kGroups / (2 * kFlashPipeRows);
    const int g = tid % kGroups;
    const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 blo = q_bias ? *reinterpret_cast<const float4*>(q_bias + h * HD + 4 * g) : zero;
    const float4 bhi = q_bias ? *reinterpret_cast<const float4*>(q_bias + h * HD + HD / 2 + 4 * g) : zero;
    float4 qlo[kIters], qhi[kIters], c4[kIters], s4[kIters];
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int r = tid / kGroups + it * (2 * kFlashPipeRows / kGroups);
      qlo[it] = qhi[it] = c4[it] = s4[it] = zero;
      if (r0 + r < rows) {
        const float* qr = q + size_t(r0 + r) * ld_q + h * HD + 4 * g;
        const float* cr = cs + size_t(r0 + r) * HD + 4 * g;
        qlo[it] = *reinterpret_cast<const float4*>(qr), qhi[it] = *reinterpret_cast<const float4*>(qr + HD / 2);
        c4[it] = *reinterpret_cast<const float4*>(cr), s4[it] = *reinterpret_cast<const float4*>(cr + HD / 2);
      }
    }
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      const int r = tid / kGroups + it * (2 * kFlashPipeRows / kGroups);
      const bool live = r0 + r < rows;
      const float xa[4] = {qlo[it].x, qlo[it].y, qlo[it].z, qlo[it].w};
      const float xb[4] = {qhi[it].x, qhi[it].y, qhi[it].z, qhi[it].w};
      const float ba[4] = {blo.x, blo.y, blo.z, blo.w}, bb[4] = {bhi.x, bhi.y, bhi.z, bhi.w};
      const float c[4] = {c4[it].x, c4[it].y, c4[it].z, c4[it].w}, sn[4] = {s4[it].x, s4[it].y, s4[it].z, s4[it].w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float lo = 0.f, hi = 0.f;
        if (live) {  // the bias added as attn_prep adds it (0 without one)
          const float a = xa[e] + ba[e], b = xb[e] + bb[e];
          lo = __fmaf_rn(a, c[e], -__fmul_rn(b, sn[e]));
          hi = __fmaf_rn(b, c[e], __fmul_rn(a, sn[e]));
        }
        Qs[r][4 * g + e] = __float2half_rn(lo);
        Qs[r][HD / 2 + 4 * g + e] = __float2half_rn(hi);
      }
    }
  } else {
    for (int i = tid; i < kFlashPipeRows * HD / 2; i += 2 * kFlashPipeRows) {
      const int r = i / (HD / 2), c = 2 * (i % (HD / 2));
      float2 v = make_float2(0.f, 0.f);
      if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + h) * HD + c);
      *reinterpret_cast<__half2*>(&Qs[r][c]) = __floats2half2_rn(v.x, v.y);
    }
  }
  __syncthreads();
  uint32_t qa[KQ][4];
#pragma unroll
  for (int kq = 0; kq < KQ; ++kq) ldmatrix_x4(qa[kq], &Qs[warp * 16 + (lane & 15)][16 * kq + (lane >> 4) * 8]);
  const int wrow0 = r0 + warp * 16;  // this warp's first query row
  const int last_row = min(rows, r0 + kFlashPipeRows) - 1;
  const int kend = base + last_row + 1;
  const int kwin = min(kend, win.k_hi);
  const int kfirst = win.sliding ? max(win.k_lo, max(0, base + r0 + 1 - win.sliding) / KT * KT) : win.k_lo;
  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  if (!win.first) flash_state<NT>(false, win.state, nh, h, wrow0, rows, g, t, o, m, l);
  const kv16* Kc = static_cast<const kv16*>(kv.k);
  const kv16* Vc = static_cast<const kv16*>(kv.v);
  // A thread's share of a tile's loads: rows lr and lr + 32, dims lc .. lc + 7 of its keys and of its values.
  static_assert(KT * HD / 8 == 2 * (2 * kFlashPipeRows), "a tile's 16-byte pieces: two a thread");
  const int lr = tid / (HD / 8), lc = 8 * (tid % (HD / 8));
  // The tile at k0 into buffer buf: a ring's slots in turn (win.ring >= KT: the tile wraps once at most), positions
  // past the window zero-filled (from the tile's first slot, which is in it).
  auto load = [&](int buf, int k0) {
    const int ring = win.ring, rk0 = ring ? k0 % ring : k0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = lr + 32 * i;
      int slot = rk0 + r;
      if (ring && slot >= ring) slot -= ring;
      const bool ok = k0 + r < kwin;
      const size_t at = (size_t(ok ? slot : rk0) * nkv + kvh) * HD + lc;
      // the destinations' rows through opaque(): CUDA 13.4's staging rule (common/device.cuh)
      cp_async16(&Kb[buf][opaque(r)][lc], Kc + at, ok);
      cp_async16(&Vb[buf][opaque(r)][lc], Vc + at, ok);
    }
    cp_async_commit();
  };
  // ... every position of which is in the window and the cache's (no ring): no slot, no zero fill
  auto load_whole = [&](int buf, int k0) {
    const size_t at = (size_t(k0 + lr) * nkv + kvh) * HD + lc, at32 = at + size_t(32) * nkv * HD;
    cp_async16(&Kb[buf][opaque(lr)][lc], Kc + at);
    cp_async16(&Vb[buf][opaque(lr)][lc], Vc + at);
    cp_async16(&Kb[buf][opaque(lr) + 32][lc], Kc + at32);
    cp_async16(&Vb[buf][opaque(lr) + 32][lc], Vc + at32);
    cp_async_commit();
  };
  // A tile: Q K^T, the next tile's loads, the softmax, P V.  WHOLE: every row of the block sees each of its keys.
  auto tile = [&](int k0, int buf, auto whole) {
    constexpr bool kWhole = decltype(whole)::value;
    kv16(*Ks)[LD] = Kb[buf];
    kv16(*Vs)[LD] = Vb[buf];
    const bool more = k0 + KT < kwin;
    // this warp's rows all precede the tile, or are all past it: its share of the next tile's loads alone
    if (!kWhole && ((wrow0 >= rows || base + wrow0 + 15 < k0) ||
                    (win.sliding && k0 + KT <= base + wrow0 + 1 - win.sliding))) {
      if (more) load(buf ^ 1, k0 + KT);
      return;
    }
    // no key of the tile masked for the warp's rows
    const bool full = kWhole || (wrow0 + 15 < rows && k0 + KT - 1 <= base + wrow0 &&
                                 (!win.sliding || k0 > base + wrow0 + 15 - win.sliding));
    float s[ST][4];
#pragma unroll
    for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
    for (int kq = 0; kq < KQ; ++kq)
#pragma unroll
      for (int j = 0; j < ST; j += 2) {  // keys j * 8 .. + 15: two B fragments
        uint32_t b[4];
        ldmatrix_x4(b, &Ks[j * 8 + (lane & 7) + ((lane >> 4) & 1) * 8][16 * kq + ((lane >> 3) & 1) * 8]);
        mma_f16(s[j], qa[kq], b);
        mma_f16(s[j + 1], qa[kq], b + 2);
      }
    if (more) {  // the next tile's loads, behind this one's Q K^T (a whole tile's next lies in the keys too: windows
                 // bounded on tiles)
      if (kWhole && k0 + 2 * KT <= kwin) load_whole(buf ^ 1, k0 + KT);
      else load(buf ^ 1, k0 + KT);
    }
    if (full) {
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) s[j][e] = __fmul_rn(s[j][e], sl2);
    } else {  // rows g and g + 8 of the warp's 16
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = wrow0 + g + 8 * half, qpos = base + row;
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = k0 + j * 8 + 2 * t + e;
            float& v = s[j][2 * half + e];
            v = (row < rows && key <= qpos && (!win.sliding || key > qpos - win.sliding)) ? __fmul_rn(v, sl2)
                                                                                           : -INFINITY;
          }
      }
    }
    float mx[2];  // each half's largest score: a tree of its lane's 16, then over its quad
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float a[ST];
#pragma unroll
      for (int j = 0; j < ST; ++j) a[j] = fmaxf(s[j][2 * half], s[j][2 * half + 1]);
#pragma unroll
      for (int w = ST / 2; w >= 1; w /= 2)
#pragma unroll
        for (int j = 0; j < w; ++j) a[j] = fmaxf(a[j], a[j + w]);
      mx[half] = a[0];
    }
#pragma unroll
    for (int x = 1; x <= 2; x *= 2)
#pragma unroll
      for (int half = 0; half < 2; ++half) mx[half] = fmaxf(mx[half], __shfl_xor_sync(0xffffffffu, mx[half], x));
    float mnew[2], alpha[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      mnew[half] = fmaxf(m[half], mx[half]);
      alpha[half] = mnew[half] == -INFINITY ? 1.f : ex2_ftz(m[half] - mnew[half]);
      m[half] = mnew[half];
      l[half] = __fmul_rn(l[half], alpha[half]);
    }
    if (!__all_sync(0xffffffffu, alpha[0] == 1.f && alpha[1] == 1.f)) {  // times 1: the same bits
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        o[n][0] = __fmul_rn(o[n][0], alpha[0]);
        o[n][1] = __fmul_rn(o[n][1], alpha[0]);
        o[n][2] = __fmul_rn(o[n][2], alpha[1]);
        o[n][3] = __fmul_rn(o[n][3], alpha[1]);
      }
    }
    // the probabilities, the halves in turn, each half's sum over its keys in their order
    if (full) {  // mnew finite
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            float& v = s[j][2 * half + e];
            v = ex2_ftz(__fsub_rn(v, mnew[half]));
            l[half] = __fadd_rn(l[half], v);
          }
    } else {
#pragma unroll
      for (int j = 0; j < ST; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e)
#pragma unroll
          for (int half = 0; half < 2; ++half) {
            float& v = s[j][2 * half + e];
            v = mnew[half] == -INFINITY ? 0.f : ex2_ftz(__fsub_rn(v, mnew[half]));
            l[half] = __fadd_rn(l[half], v);
          }
    }
#pragma unroll
    for (int kk = 0; kk < KT; kk += 16) {
      const int j = kk / 8;
      const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                             pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
#pragma unroll
      for (int n = 0; n < NT; n += 2) {  // dims n * 8 .. + 15: two B fragments
        uint32_t b[4];
        ldmatrix_x4_t(b, &Vs[kk + (lane & 15)][(n + (lane >> 4)) * 8]);
        mma_f16(o[n], a, b);
        mma_f16(o[n + 1], a, b + 2);
      }
    }
  };
  __syncthreads();  // q read: the buffers are the tiles' from here
  if (kfirst < kwin) load(0, kfirst);
  // The tiles every row of the block sees whole: the block's rows all in the pass, no sliding window (nor ring), and
  // the tile before the block's first row's position and inside the window's keys.
  const int k_whole =
      !win.sliding && !win.ring && r0 + kFlashPipeRows <= rows ? min(base + r0 + 1, kwin) - KT : INT_MIN;
  int k0 = kfirst, buf = 0;
  for (; k0 <= k_whole; k0 += KT, buf ^= 1) {
    cp_async_wait<0>();
    __syncthreads();  // the tile in for every thread, and every warp done with the other buffer
    tile(k0, buf, std::true_type{});
  }
  for (; k0 < kwin; k0 += KT, buf ^= 1) {
    cp_async_wait<0>();
    __syncthreads();
    tile(k0, buf, std::false_type{});
  }
  if (!win.last) {  // the next window goes on from here
    flash_state<NT>(true, win.state, nh, h, wrow0, rows, g, t, o, m, l);
    return;
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = wrow0 + g + 8 * half;
    const bool live = row < rows;
    if (!out.q8 && !live) continue;
    if (live && win.sinks) sum += exp2f(fminf(__fmaf_rn(win.sinks[h], 1.4426950408889634f, -m[half]), 126.f));
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
    float v[NT][2];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        v[n][e] = o[n][2 * half + e] * inv;
        if (gate && live) v[n][e] *= 1.f / (1.f + __expf(-gate[size_t(row) * ld_gate + h * HD + n * 8 + 2 * t + e]));
      }
    if (!out.q8) {  // the lane's columns n * 8 + 2 t and the next
      const size_t at_y = size_t(row) * ld_out + h * HD + 2 * t, at = size_t(row) * nh * HD + h * HD + 2 * t;
      if (out.hi && !out.mid && !out.f32) {  // bf16 rows (split_out's): the two columns in one store
#pragma unroll
        for (int n = 0; n < NT; ++n)
          *reinterpret_cast<__nv_bfloat162*>(out.hi + at + n * 8) = __floats2bfloat162_rn(v[n][0], v[n][1]);
      } else {
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
          for (int e = 0; e < 2; ++e) put(out, at_y + n * 8 + e, at + n * 8 + e, v[n][e]);
      }
      continue;
    }
    // The out projection's 8-bit rows, as k_stage_q8 rounds these values: a group of 32 dims is the row's quad's
    // 8 values a lane, its largest magnitude theirs over the quad (every lane of the warp here).
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      float mx = fabsf(v[4 * grp][0]);
#pragma unroll
      for (int n = 4 * grp; n < 4 * grp + 4; ++n) mx = fmaxf(mx, fmaxf(fabsf(v[n][0]), fabsf(v[n][1])));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float dg = mx / 127.f;
      if (!live) continue;
      int8_t* qr = out.q8 + size_t(row) * out.q8_k + h * HD;
#pragma unroll
      for (int n = 4 * grp; n < 4 * grp + 4; ++n) {
        const uint32_t lo = uint8_t(int8_t(q8_of(v[n][0], dg))), hi = uint8_t(int8_t(q8_of(v[n][1], dg)));
        *reinterpret_cast<uint16_t*>(qr + n * 8 + 2 * t) = uint16_t(lo | hi << 8);
      }
      if (t == 0) out.q8_d[size_t(row) * (out.q8_k / 32) + 2 * h + grp] = dg;
    }
  }
}


// Head dim 512 (Gemma 4's global layers), binary16 caches.  A row's 512 output floats do not fit
// one warp's registers beside its queries, so each 16 rows take two warps, one half of the head's dims each: a warp
// holds its rows' q over its half (A fragments) and its half of the output, scores a tile of 16 keys over its half,
// adds its partner's partial scores (shared memory; a + b = b + a, so both warps hold the same scores and run the same
// softmax), and multiplies the probabilities by its half of V.  A block: one query head, 64 rows, 8 warps (warp w: rows
// 16 (w / 2), half w % 2); key/value tiles double-buffered (cp.async), one barrier a tile for the block and one for
// each pair.  When no row of a warp gets a larger maximum, o is not rescaled (alpha = 1 exactly: the same bits).
// Tiles sit on absolute key positions as in k_flash_prefill: a row's result whatever row its pass starts at, and a
// tile with none of a row's keys leaves its state as it was.  A sliding window (FlashWindow::sliding, its ring's slots
// a position each in turn: no first positions kept for good, attention_flash_takes) as k_flash_prefill's: the tiles
// from the one that holds the block's first row's first key, the keys before a row's window masked, and a pair's
// tiles that all of its rows have left behind passed over, so a row sees the same tiles whichever pass holds it.
constexpr int kF512Keys = 16, kF512LD = 512 + 8, kF512XLD = kF512Keys + 8;  // (the scores' rows: no bank conflicts)
constexpr size_t kF512Tile = size_t(kF512Keys) * kF512LD * sizeof(kv16);
constexpr size_t kF512Smem = 4 * kF512Tile + size_t(8) * 16 * kF512XLD * sizeof(float);  // K, V twice; the scores
static_assert(4 * kF512Tile >= size_t(64) * kF512LD * sizeof(kv16), "the queries pass through the tiles' bytes");

__global__ void __launch_bounds__(256, 1) k_flash_prefill512(const float* __restrict__ q, KvRef kv, int nh, int nkv,
                                                             int rows, float scale, const DevParams* P, int pos_add,
                                                             const float* __restrict__ gate, int ld_gate, Out out,
                                                             int ld_out, FlashWindow win) {
  pdl_trigger();
  constexpr int HD = 512, HALF = 256, KT = kF512Keys, LD = kF512LD, XLD = kF512XLD, NT = HALF / 8, QS = HALF / 16;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Qs)[LD] = reinterpret_cast<kv16(*)[LD]>(sm_raw);  // the queries, then (the same bytes) the tiles
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);
  kv16(*Vs)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + 2 * kF512Tile);
  float(*xs)[16][XLD] = reinterpret_cast<float(*)[16][XLD]>(sm_raw + 4 * kF512Tile);  // [warp]: its partial scores
  const int h = blockIdx.x, r0 = blockIdx.y * 64, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int hf = warp & 1, g = lane >> 2, t = lane & 3;
  const int kvh = h / (nh / nkv);
  const int base = P->position + pos_add;
  for (int i = tid; i < 64 * HD / 2; i += 256) {
    const int r = i / (HD / 2), c = 2 * (i % (HD / 2));
    float2 v = make_float2(0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float2*>(q + (size_t(r0 + r) * nh + h) * HD + c);
    *reinterpret_cast<__half2*>(&Qs[r][c]) = __floats2half2_rn(v.x, v.y);
  }
  __syncthreads();
  const int wrow0 = r0 + (warp >> 1) * 16;  // this warp's first query row
  uint32_t qa[QS][4];
#pragma unroll
  for (int ks = 0; ks < QS; ++ks) ldmatrix_x4(qa[ks], &Qs[wrow0 - r0 + (lane & 15)][hf * HALF + ks * 16 + (lane >> 4) * 8]);
  __syncthreads();  // the queries' bytes become the tiles'
  const int last_row = min(rows, r0 + 64) - 1;
  const int kwin = min(base + last_row + 1, win.k_hi);  // the window's keys the block needs: [kfirst, kwin)
  // a sliding window: from the tile of KT keys (counted from position 0) that holds the block's first row's first key,
  // as k_flash_prefill (the keys before a row's window, in the ring or not, are written: finite, and masked)
  const int kfirst = win.sliding ? max(win.k_lo, max(0, base + r0 + 1 - win.sliding) / KT * KT) : win.k_lo;
  const float sl2 = scale * 1.4426950408889634f;
  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  if (!win.first) flash_state<NT>(false, win.state, nh, h, wrow0, rows, g, t, o, m, l, nullptr, hf * NT, HD);
  const kv16* Kc = static_cast<const kv16*>(kv.k);
  const kv16* Vc = static_cast<const kv16*>(kv.v);
  auto load = [&](int k0, int buf) {
    for (int i = tid; i < KT * HD / 8; i += 256) {
      const int r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = k0 + r;
      const bool ok = pos < kwin;
      const int key = ok ? pos : kfirst;  // a key the cache holds (none read past kwin: zeros)
      const size_t at = (size_t(win.ring ? key % win.ring : key) * nkv + kvh) * HD + c;
      cp_async16(&Ks[buf][r][c], Kc + at, ok);
      cp_async16(&Vs[buf][r][c], Vc + at, ok);
    }
    cp_async_commit();
  };
  if (kfirst < kwin) load(kfirst, 0);
  for (int k0 = kfirst, buf = 0; k0 < kwin; k0 += KT, buf ^= 1) {
    cp_async_wait<0>();
    __syncthreads();  // tile k0 is in buf; every warp is done with the other buffer and with its partner's scores
    if (k0 + KT < kwin) load(k0 + KT, buf ^ 1);
    if (wrow0 >= rows || base + wrow0 + 15 < k0) continue;  // all of the pair's rows precede the tile
    if (win.sliding && k0 + KT <= base + wrow0 + 1 - win.sliding) continue;  // or have all left it behind
    float s[2][4], s2[2][4];  // even and odd k-steps: two chains of MMAs a key column
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) s[j][e] = s2[j][e] = 0.f;
#pragma unroll
    for (int ks = 0; ks < QS; ks += 2)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t b[4];
        ldmatrix_x4(b, &Ks[buf][j * 8 + (lane & 7)][hf * HALF + ks * 16 + (lane >> 3) * 8]);
        mma_f16(s[j], qa[ks], b);
        mma_f16(s2[j], qa[ks + 1], b + 2);
      }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) s[j][e] += s2[j][e];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int half = 0; half < 2; ++half)
        *reinterpret_cast<float2*>(&xs[warp][g + 8 * half][j * 8 + 2 * t]) = make_float2(s[j][2 * half], s[j][2 * half + 1]);
    asm volatile("bar.sync %0, 64;" ::"r"(1 + (warp >> 1)) : "memory");  // the pair's partial scores
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float2 x = *reinterpret_cast<const float2*>(&xs[warp ^ 1][g + 8 * half][j * 8 + 2 * t]);
        s[j][2 * half] += x.x;
        s[j][2 * half + 1] += x.y;
      }
    float alpha[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = wrow0 + g + 8 * half, qpos = base + row;
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = k0 + j * 8 + 2 * t + e;
          float& v = s[j][2 * half + e];
          v = (row < rows && key <= qpos && (!win.sliding || key > qpos - win.sliding)) ? v * sl2 : -INFINITY;
          mx = fmaxf(mx, v);
        }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      const float mnew = fmaxf(m[half], mx);
      alpha[half] = mnew == -INFINITY ? 1.f : exp2f(m[half] - mnew);
      m[half] = mnew;
      l[half] *= alpha[half];
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float& v = s[j][2 * half + e];
          v = mnew == -INFINITY ? 0.f : exp2f(v - mnew);
          l[half] += v;
        }
    }
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f))
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        o[n][0] *= alpha[0];
        o[n][1] *= alpha[0];
        o[n][2] *= alpha[1];
        o[n][3] *= alpha[1];
      }
    const uint32_t a[4] = {pack_f16(s[0][0], s[0][1]), pack_f16(s[0][2], s[0][3]), pack_f16(s[1][0], s[1][1]),
                           pack_f16(s[1][2], s[1][3])};
    const uint32_t vrow = static_cast<uint32_t>(__cvta_generic_to_shared(&Vs[buf][lane & 15][hf * HALF + (lane >> 4) * 8]));
#pragma unroll
    for (int n = 0; n < NT; n += 2) {
      uint32_t b[4];
      ldmatrix_x4_t_s(b, vrow + n * 8 * sizeof(kv16));  // the column tiles n and n + 1
      mma_f16(o[n], a, b);
      mma_f16(o[n + 1], a, b + 2);
    }
  }
  if (!win.last) {  // the next window goes on from here (the pair's maximum and sums: half 0's warp writes them)
    __syncthreads();  // every warp has read them (a window with no tile for the block)
    flash_state<NT>(true, win.state, nh, h, wrow0, rows, g, t, o, m, l, nullptr, hf * NT, HD, hf == 0);
    return;
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    if (win.sinks)  // as k_flash_prefill
      sum += exp2f(fminf(__fmaf_rn(win.sinks[h], 1.4426950408889634f, -m[half]), 126.f));
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int d = hf * HALF + n * 8 + 2 * t + e;
        float v = o[n][2 * half + e] * inv;
        if (gate) v *= 1.f / (1.f + __expf(-gate[size_t(row) * ld_gate + h * HD + d]));
        put(out, size_t(row) * ld_out + h * HD + d, size_t(row) * nh * HD + h * HD + d, v);
      }
  }
}

// The same attention with the query heads of a KV head together (GQA): one
// block takes 16 query rows of HB of the G = nh / nkv heads that share a KV
// head (HB warps, warp w the head HB z + w of grid row z), so each K/V tile is
// read once for all of them (G / HB times for the KV head);
// the queries stay in registers (A fragments); K/V tiles of 16 keys are
// double-buffered (the next one loads while this one is used).  Two blocks
// per SM (255 registers x 128 threads, 34 KB of shared memory at head dim
// 256): one block's softmax overlaps the other's MMAs, which the 8 warps of
// one block, held together by a barrier per tile, could not do (llama.cpp's
// tensor-core kernel has the same shape: 16 rows x 4 heads, 4 warps, two
// blocks per SM).  When no row of a warp gets a larger maximum, o is not
// rescaled (alpha = 1 exactly: the same bits).  Exponents on the SFU alone
// (ex2_ftz: exp2f's bits for every result of 2^-126 or more).  Key tiles sit on absolute key
// positions as in k_flash_prefill: a row's result does not depend on where
// its pass starts, nor on HB (a warp's head is computed alone).  Head dims 128
// and 256; G = 4 (HB 4), 6 and 8. FP8 K/V: a tile's e4m3 bytes are
// double-buffered (XOR-swizzled across 16-byte chunks so Vs + Rb fits in 24 KiB
// at HD=256: 4 blocks/SM for HB=2 on 99 KiB GPUs), while K/V row scales stay
// in warp registers.  Each warp unpacks K's e4m3 bytes directly into binary16 B
// fragments (exact) and multiplies each score by its key's scale.  The block
// unpacks V's e4m3 bytes directly into one binary16 tile (exact), and each warp
// folds the key's value scale times 2^(kGqaPTop - ve) into P (as attention_rows
// does), tracking the running maximum value-scale exponent ve in FlashWindow.
// Tiles of 16 keys at head dim 128 too: tiles of 32 (head dim 256's MMAs a tile) would double s and the FP8 scales'
// registers, past the 168 (sm_120) that keep three blocks of 128 threads an SM, to share a barrier, maxima and a
// rescale among twice the keys: a small part of a tile beside its 32 MMAs a warp.
constexpr int kGqaRows = 16, kGqaKeys = 16;
constexpr int kGqaPTop = 14;  // FP8: P * vsc scaled by 2^(14 - ve) so every P stays inside normal binary16
constexpr int kGqaVeUnset = -32768;
// Pack both rows' FP8 value-scale exponents into one uint32_t (int16_t each) to keep register pressure minimal.
__device__ __forceinline__ int ve_get(uint32_t pack, int half) {
  return int(int16_t((pack >> (16 * half)) & 0xFFFFu));
}
__device__ __forceinline__ uint32_t ve_set(uint32_t pack, int half, int v) {
  const uint32_t mask = half ? 0x0000FFFFu : 0xFFFF0000u;
  return (pack & mask) | (uint32_t(uint16_t(int16_t(v))) << (16 * half));
}
__device__ __forceinline__ float pow2_f32(int e) { return __int_as_float((e + 127) << 23); }
// Exact equivalent of: int eb; frexpf(x, &eb); return min(max(eb, -110), 127); for positive finite x.
__device__ __forceinline__ int fp8_vexp(float x) {
  const int eb = int((__float_as_uint(x) >> 23) & 0xFFu) - 126;
  return min(max(eb, -110), 127);
}
// Exact equivalent of ldexpf(1.f, d) for d <= 0 (normal, subnormal, and underflow to 0).
__device__ __forceinline__ float pow2_neg_f32(int d) {
  return d >= -126 ? pow2_f32(d) : (d >= -149 ? __int_as_float(1 << (d + 149)) : 0.f);
}
// 16-byte chunk index swizzled by row & 7: bijection on 8 chunks (128 B = 32 banks), eliminating bank conflicts
// without row padding. At HD=256 FP8: Vs (8 KiB) + Rb (16 KiB) = 24,576 B (24 KiB exactly; 4 blocks/SM on 99 KiB).
// At HD=256 NVFP4: Vs (8 KiB) + Rb (64 * 144 = 9 KiB) = 17,408 B (17 KiB; 9 KiB at HD=128).
__device__ __forceinline__ int gqa_swiz16(int row, int chunk16) { return chunk16 ^ (row & 7); }
template <int HD, kv_storage::KvFormat F>
constexpr size_t gqa_smem() {
  constexpr bool FP8 = F == kv_storage::KvFormat::fp8;
  constexpr bool NV = F == kv_storage::KvFormat::nvfp4;
  constexpr bool SC = FP8 || NV;
  constexpr size_t tile = size_t(kGqaKeys) * (SC ? HD : HD + 8) * sizeof(kv16);
  constexpr size_t rs = NV ? (size_t(HD) / 2 + 16) : size_t(HD);
  return SC ? tile + size_t(2) * 2 * kGqaKeys * rs : 4 * tile;
}
struct FlashSplit {
  float* partial;
  int count, chunk;
};

// Whether the code for compute capability cc holds k_flash_gqa of these heads a block (table_reach.cuh): the instances
// launch_flash_general takes for every shape (4 heads a block, 3, and the 27B's 24 over 4 on FP8/NVFP4 caches: 2 or 3,
// a window of history too), and those only a GPU table names (kFlashGqa: its heads a block, kFlashGqaSplit: the split
// prefill's, FP8-only) where a GPU of that table runs the code.
template <int HD, int HB, kv_storage::KvFormat F, bool History, bool Split>
constexpr bool flash_gqa_compiled(int cc) {
  constexpr bool FP8 = F == kv_storage::KvFormat::fp8;
  constexpr bool NV = F == kv_storage::KvFormat::nvfp4;
  constexpr bool SC = FP8 || NV;
  if (!Split && !History && (HB == 4 || HB == 3)) return true;
  if (!Split && HD == 256 && SC && (HB == 2 || HB == 3)) return true;
#if FLYX_TUNE_CANDIDATES
  (void)cc;
  return !NV;
#else
  if (!Split) {
    for (const auto& r : tables::kFlashGqa)
      if (r.hd == HD && r.hb == HB && FP8 && table_runs_on(r.sku, cc)) return true;
  } else if (!History) {
    for (const auto& r : tables::kFlashGqaSplit)
      if (r.hd == HD && r.hb == HB && FP8 && table_runs_on(r.sku, cc)) return true;
  }
  return false;
#endif
}
template <int HD, int HB, kv_storage::KvFormat F, bool History, bool Split, int CC>
inline constexpr bool kFlashGqaCompiled = flash_gqa_compiled<HD, HB, F, History, Split>(CC);

template <int HD, int HB, kv_storage::KvFormat F, bool History = false, bool Split = false, bool EXT = false>
__global__ void __launch_bounds__(32 * HB) k_flash_gqa(const float* __restrict__ q, KvRef kv, int nh, int nkv,
                                                       int rows, float scale, const DevParams* P, int pos_add,
                                                       const float* __restrict__ gate, int ld_gate, Out out,
                                                       int ld_out, std::conditional_t<EXT, FlashWindow, FlashKeys> win,
                                                       FlashSplit split_k = {}) {
#ifdef __CUDA_ARCH__
  if constexpr (!kFlashGqaCompiled<HD, HB, F, History, Split, __CUDA_ARCH__ / 10>) {
    __trap();
  } else {
#endif
  constexpr bool FP8 = F == kv_storage::KvFormat::fp8;
  constexpr bool NV = F == kv_storage::KvFormat::nvfp4;
  constexpr bool SC = FP8 || NV;
  static_assert(HD % 128 == 0, "gqa_swiz16 spans 8 16-byte chunks");
  static_assert(!Split || !NV, "k_flash_gqa Split is FP8-only");
  static_assert(!EXT || (!SC && !History && !Split),
                "k_flash_gqa EXT supports binary16 non-history non-split sliding/ring prefill");
  pdl_trigger();
  constexpr int KT = kGqaKeys, LD = SC ? HD : HD + 8, NT = HD / 8, ST = KT / 8, KQ = HD / 16, QR = kGqaRows;
  constexpr int NBK = SC ? 0 : 2, NBV = SC ? 1 : 2;  // binary16 key and value tile buffers
  constexpr int RS = NV ? (HD / 2 + 16) : HD;        // NVFP4: HD/2 code bytes + 16-B aligned block-scale chunk (0 bank conflicts)
  constexpr bool release_after_qk = SC;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);                                  // [NBK][KT][LD]
  kv16(*Vs)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw + size_t(NBK) * KT * LD * sizeof(kv16));
  // FP8/NVFP4: [buffer][K, V][key][RS] bytes; K/V row scales stay in warp registers (no shared memory).
  unsigned char* staged = sm_raw + size_t(NBK + NBV) * KT * LD * sizeof(kv16);
  auto Rb = reinterpret_cast<uint8_t (*)[2][KT][RS]>(staged);
  const kv16* Kc = static_cast<const kv16*>(kv.k);
  const kv16* Vc = static_cast<const kv16*>(kv.v);
  // The last rows see the most keys: they start first, the short blocks fill the tail.
  const int kvh = blockIdx.x, tile = gridDim.y - 1 - blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int group = nh / nkv;
  const int head_base = kvh * group;
  // All heads of a KV group read the same cache. Pack consecutive (row, head) pairs into the MMA rows
  // for split-KV, so a ragged query tail doesn't launch a full tile of separate head blocks.
  const int query0 = (tile * HB + warp) * QR;
  const int wrow0 = Split ? query0 / group : tile * QR;
  const int tile_first = Split ? tile * HB * QR / group : wrow0;
  const int tile_last = Split ? ((tile + 1) * HB * QR - 1) / group : wrow0 + QR - 1;
  const int h = head_base + int(blockIdx.z) * HB + warp;  // unsplit: this warp's query head
  const int split = blockIdx.z;
  if constexpr (Split) {
    const int tail = split_k.count - 2;
    const int half = (split_k.chunk / (2 * KT)) * KT;
    win.k_lo = split <= tail ? split * split_k.chunk : tail * split_k.chunk + half;
    if (split + 1 < split_k.count)
      win.k_hi = win.k_lo + (split == tail ? half : split_k.chunk);
  }
  const int q0 = query0 + g, q1 = q0 + 8;
  const int row_at[2] = {Split ? q0 / group : wrow0 + g, Split ? q1 / group : wrow0 + g + 8};
  const int head_at[2] = {Split ? head_base + q0 % group : h, Split ? head_base + q1 % group : h};
  const int base = P->position + pos_add;
  const int last_row = min(rows - 1, tile_last);
  // Whether every row of this block's tile exists. The plain grouped kernel keeps its whole-row-block guard (it
  // decides what a partial tail tile may treat as a history tile); split-KV's packed tiles and the history kernel
  // never rely on it, so only they run without (both are reached through a GPU's table rule alone).
  const bool full_rows = History || Split || (wrow0 + QR <= rows);
  const int kend = base + last_row + 1;          // keys the block needs: [0, kend)
  const int kwin = History ? win.k_hi : min(kend, win.k_hi);  // this window's keys: [win.k_lo, kwin)
  // EXT sliding window: start at the tile of KT keys (counted from position 0) holding the block's first row's
  // first key, so a row's tiles do not depend on where its pass starts (numerics.md K); keys before kmin or at/past
  // kwin are zero-filled and masked.
  const int kmin = EXT && win.sliding ? max(win.k_lo, base + tile_first + 1 - win.sliding) : win.k_lo;
  const int kfirst =
      EXT && win.sliding ? max(win.k_lo, max(0, base + tile_first + 1 - win.sliding) / KT * KT) : win.k_lo;
  const int it0 = kfirst / KT, ntiles = kwin > 0 ? (kwin + KT - 1) / KT : 0;  // its tiles: [it0, ntiles)
  // NVFP4 block-scale offset inside the 16-byte chunk staged at Rb[buf][v][r][HD/2..HD/2+15]:
  // 0 at HD=256 (16 scale bytes/head), (kvh & 1) * 8 at HD=128 (8 scale bytes/head).
  const int nv_scale_in_chunk = ((HD / 16) & 15) ? ((kvh * (HD / 16)) & 15) : 0;
  auto load = [&](int buf, int k0) {  // outside [kmin, kwin): zeros
    if constexpr (FP8) {
      for (int i = tid; i < 2 * KT * (HD / 16); i += 32 * HB) {
        const int v = i / (KT * (HD / 16)), r = (i / (HD / 16)) % KT, ch = i % (HD / 16), pos = k0 + r;
        const bool ok = History || pos < kwin;
        const uint8_t* src =
            static_cast<const uint8_t*>(v ? kv.v : kv.k) + (size_t(ok ? pos : win.k_lo) * nkv + kvh) * HD;
        const int dst_c = 16 * (v ? ch : gqa_swiz16(r, ch));
        if constexpr (History) cp_async16(&Rb[buf][v][r][dst_c], src + 16 * ch);
        else cp_async16(&Rb[buf][v][r][dst_c], src + 16 * ch, ok);
      }
    } else if constexpr (NV) {
      constexpr int CH = HD / 32 + 1;  // HD/32 code chunks (16 B each) + 1 aligned 16-B block-scale chunk
      const int pr = KvRef::nvfp4_row(nkv, HD);
      const int code_off = kvh * (HD / 2);
      const int scale_chunk_off = (nkv * (HD / 2) + kvh * (HD / 16)) & ~15;
#pragma unroll 1
      for (int i = tid; i < 2 * KT * CH; i += 32 * HB) {
        const int v = i / (KT * CH), r = (i / CH) % KT, ch = i % CH, pos = k0 + r;
        const bool ok = History || pos < kwin;
        const uint8_t* row_base = static_cast<const uint8_t*>(v ? kv.v : kv.k) + size_t(ok ? pos : win.k_lo) * size_t(pr);
        const uint8_t* src = row_base + size_t(ch < HD / 32 ? code_off + 16 * ch : scale_chunk_off);
        uint8_t* dst = &Rb[buf][v][r][16 * ch];
        if constexpr (History) cp_async16(dst, src);
        else cp_async16(dst, src, ok);
      }
    } else {
      for (int i = tid; i < KT * HD / 8; i += 32 * HB) {
        const int r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = k0 + r;
        const bool ok = (!EXT || pos >= kmin) && pos < kwin;
        const int slot = ok ? (EXT && win.ring ? pos % win.ring : pos) : (EXT && win.ring ? 0 : win.k_lo);
        const size_t at = (size_t(slot) * nkv + kvh) * HD + c;
        cp_async16(&Ks[buf][r][c], Kc + at, ok);
        cp_async16(&Vs[buf][r][c], Vc + at, ok);
      }
    }
    cp_async_commit();
  };
  // FP8/NVFP4: unpack raw e4m3 or e2m1 * e4m3 values directly into the binary16 value tile (exact; row scales fold into P).
  auto convert = [&](int buf) {
    if constexpr (FP8) {
      for (int i = tid; i < KT * (HD / 8); i += 32 * HB) {
        const int r = i / (HD / 8), ch = i % (HD / 8), c = 8 * ch;
        const uint2 w = *reinterpret_cast<const uint2*>(&Rb[buf][1][r][c]);
        uint32_t hw[4];
        e4m3x4_to_f16bits(w.x, hw);
        e4m3x4_to_f16bits(w.y, hw + 2);
        *reinterpret_cast<uint4*>(&Vs[0][r][8 * gqa_swiz16(r, ch)]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
      }
    } else if constexpr (NV) {
      for (int i = tid; i < KT * (HD / 8); i += 32 * HB) {
        const int r = i / (HD / 8), ch = i % (HD / 8);
        const uint32_t w = *reinterpret_cast<const uint32_t*>(&Rb[buf][1][r][4 * ch]);
        const uint8_t sb = Rb[buf][1][r][HD / 2 + nv_scale_in_chunk + (ch >> 1)];
        uint32_t hw[4];
        e2m1x8_to_f16x8(w, hw);
        const __half2 sv2 = e4m3_to_f16x2(sb);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&hw[u]), sv2);
          hw[u] = *reinterpret_cast<const uint32_t*>(&prod);
        }
        *reinterpret_cast<uint4*>(&Vs[0][r][8 * gqa_swiz16(r, ch)]) = make_uint4(hw[0], hw[1], hw[2], hw[3]);
      }
    }
  };
  if (it0 < ntiles) load(0, it0 * KT);
  // the warp's queries as A fragments: rows g, g + 8; values kk + 2t (+1), kk + 2t + 8 (+1);
  // FP8: kk + 4t (+1) and kk + 4t + 2 (+3); NVFP4: 32*(kq/2) + 8t + 4*(kq&1) (+1, +2, +3), matching the 8 nibbles a lane decodes
  uint32_t qa[KQ][4];
  {
    const int ra = row_at[0], rb = row_at[1];
    const float* qa_row = q + (size_t(ra) * nh + head_at[0]) * HD;
    const float* qb_row = q + (size_t(rb) * nh + head_at[1]) * HD;
#pragma unroll
    for (int kq = 0; kq < KQ; ++kq) {
      const int c = NV ? 16 * (kq & ~1) + 8 * t + 4 * (kq & 1) : 16 * kq + (FP8 ? 4 : 2) * t;
      const int c2 = SC ? c + 2 : c + 8;
      const float2 z = make_float2(0.f, 0.f);
      const float2 a0 = ra < rows ? *reinterpret_cast<const float2*>(qa_row + c) : z;
      const float2 a1 = rb < rows ? *reinterpret_cast<const float2*>(qb_row + c) : z;
      const float2 a2 = ra < rows ? *reinterpret_cast<const float2*>(qa_row + c2) : z;
      const float2 a3 = rb < rows ? *reinterpret_cast<const float2*>(qb_row + c2) : z;
      qa[kq][0] = pack_f16(a0.x, a0.y);
      qa[kq][1] = pack_f16(a1.x, a1.y);
      qa[kq][2] = pack_f16(a2.x, a2.y);
      qa[kq][3] = pack_f16(a3.x, a3.y);
    }
  }
  const float sl2 = scale * 1.4426950408889634f;
  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  uint32_t ve_pack = 0x80008000u;  // both halves kGqaVeUnset
  if (!Split && !win.first) {
    int ve_tmp[2] = {kGqaVeUnset, kGqaVeUnset};
    flash_state<NT, SC>(false, win.state, nh, h, wrow0, rows, g, t, o, m, l, &ve_tmp);
    if constexpr (SC) {
      ve_pack = ve_set(ve_set(0u, 0, ve_tmp[0]), 1, ve_tmp[1]);
    }
  }
  for (int it = it0; it < ntiles; ++it) {
    const int buf = (it - it0) & 1, k0 = it * KT;
    if (it + 1 < ntiles) {
      load(buf ^ 1, k0 + KT);  // the previous iteration released this buffer after its last shared read
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    const int tb = SC ? 0 : buf;  // the binary16 tiles in use
    if constexpr (SC) {
      convert(buf);
      if constexpr (!release_after_qk) __syncthreads();
    }
    // In a packed tile some head warps may have no live query. They must still participate in
    // the shared V load barrier, including when other head warps get to the causal edge first.
    if (History || (tile_first < rows && base + tile_last >= k0)) {
      // Load K scales (lanes 0..15) and V scales (lanes 16..31) ahead of the QK MMAs so latency overlaps.
      float sc_lane = 0.f;
      if constexpr (SC) {
        const int is_v = lane >> 4, r = lane & 15, pos = k0 + r;
        if (History || pos < kwin) {
          const float* sp = is_v ? (History || Split ? kv.vs : kv.vscales(pos))
                                 : (History || Split ? kv.ks : kv.kscales(pos));
          sc_lane = sp[size_t(pos) * nkv + kvh];
        }
      }
      float s[ST][4];
#pragma unroll
      for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
      if constexpr (FP8) {
        static_assert(ST == 2, "two key groups a tile");
        const uint32_t rb_row = static_cast<uint32_t>(__cvta_generic_to_shared(&Rb[buf][0][lane & 15][0]));
        const uint32_t sw = 16u * ((lane >> 4) ^ (lane & 7));
#pragma unroll
        for (int kq = 0; kq < KQ; kq += 2) {  // the bytes of 16 keys x 32 dims in one load: key groups 0 and 1 of
          uint32_t w[4];                       // dims 16 kq.., then of 16 (kq + 1)..
          const uint32_t off = 16u * kq;
          ldmatrix_x4_s(w, (rb_row + ((off & 127u) ^ sw)) + (off & ~127u));
#pragma unroll
          for (int x = 0; x < 4; ++x) {
            uint32_t b[2];
            e4m3x4_to_f16bits(w[x], b);
            mma_f16(s[x & 1], qa[kq + (x >> 1)], b);
          }
        }
#pragma unroll
        for (int j = 0; j < ST; ++j) {  // each key's scale
          const float k0s = __shfl_sync(0xffffffffu, sc_lane, j * 8 + 2 * t);
          const float k1s = __shfl_sync(0xffffffffu, sc_lane, j * 8 + 2 * t + 1);
          s[j][0] *= k0s;
          s[j][1] *= k1s;
          s[j][2] *= k0s;
          s[j][3] *= k1s;
        }
      } else if constexpr (NV) {
        static_assert(ST == 2, "two key groups a tile");
        const uint8_t* rb0 = &Rb[buf][0][g][0];
        const int s_base = HD / 2 + nv_scale_in_chunk + (t >> 1);
#pragma unroll
        for (int c = 0; c < HD / 32; ++c) {
#pragma unroll
          for (int j = 0; j < ST; ++j) {
            const uint8_t* rj = rb0 + j * 8 * RS;
            const uint32_t w = *reinterpret_cast<const uint32_t*>(rj + 16 * c + 4 * t);
            const __half2 sv2 = e4m3_to_f16x2(rj[s_base + 2 * c]);
            uint32_t kh[4];
            e2m1x8_to_f16x8(w, kh);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
              const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&kh[u]), sv2);
              kh[u] = *reinterpret_cast<const uint32_t*>(&prod);
            }
            mma_f16(s[j], qa[2 * c], kh);
            mma_f16(s[j], qa[2 * c + 1], kh + 2);
          }
        }
#pragma unroll
        for (int j = 0; j < ST; ++j) {  // each key's row scale
          const float k0s = __shfl_sync(0xffffffffu, sc_lane, j * 8 + 2 * t);
          const float k1s = __shfl_sync(0xffffffffu, sc_lane, j * 8 + 2 * t + 1);
          s[j][0] *= k0s;
          s[j][1] *= k1s;
          s[j][2] *= k0s;
          s[j][3] *= k1s;
        }
      } else {
#pragma unroll
        for (int kq = 0; kq < KQ; ++kq)
#pragma unroll
          for (int j = 0; j < ST; j += 2) {  // key groups j and j + 1 in one load
            uint32_t b[4];
            ldmatrix_x4(b, &Ks[tb][(j + (lane >> 4)) * 8 + (lane & 7)][16 * kq + ((lane >> 3) & 1) * 8]);
            mma_f16(s[j], qa[kq], b);
            mma_f16(s[j + 1], qa[kq], b + 2);
          }
      }
      const bool hist_tile =
          History || (full_rows && k0 + KT <= min(base + tile_first, kwin) &&
                      (!EXT || !win.sliding || k0 > base + tile_last - win.sliding));
      float tile_vbig = 0.f;
      if constexpr (SC) {
        if (hist_tile) {
          // On a full history tile every row sees all 16 keys, so one warp reduction over lanes 16..31 gives |vsc|_max.
          float vb = (lane >= 16) ? fabsf(sc_lane) : 0.f;
          vb = fmaxf(vb, __shfl_xor_sync(0xffffffffu, vb, 1));
          vb = fmaxf(vb, __shfl_xor_sync(0xffffffffu, vb, 2));
          vb = fmaxf(vb, __shfl_xor_sync(0xffffffffu, vb, 4));
          vb = fmaxf(vb, __shfl_xor_sync(0xffffffffu, vb, 8));
          tile_vbig = __shfl_sync(0xffffffffu, vb, 16);
        }
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = row_at[half], qpos = base + row;
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int key = k0 + j * 8 + 2 * t + e;
            float& v = s[j][2 * half + e];
            const bool keep =
                hist_tile || (row < rows && key <= qpos && (!EXT || !win.sliding || key > qpos - win.sliding));
            v = keep ? (EXT ? __fmul_rn(v, sl2) : v * sl2) : -INFINITY;
            mx = fmaxf(mx, v);
          }
        // On long contexts the running maximum usually exceeds this tile in every lane.
        // The strict comparison keeps signed-zero ties, and non-finite maxima take the full update.
        const bool update_max = !__all_sync(0xffffffffu, mx < m[half] && isfinite(m[half]));
        float mnew = m[half], alpha = 1.f;
        if (update_max) {
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          mnew = fmaxf(m[half], mx);
          alpha = mnew == -INFINITY ? 1.f : ex2_ftz(m[half] - mnew);
        }
        m[half] = mnew;
        if constexpr (EXT) l[half] = __fmul_rn(l[half], alpha);
        else l[half] *= alpha;  // Keep the multiplication beside the following sum to preserve its rounding.
        float ocorr = 1.f;
        if constexpr (SC) {
          int ve = ve_get(ve_pack, half);
          const float vlim = ve != kGqaVeUnset ? pow2_f32(ve) : 0.f;
          float vbig = tile_vbig;
          if (!hist_tile) {
#pragma unroll
            for (int j = 0; j < ST; ++j)
#pragma unroll
              for (int e = 0; e < 2; ++e) {
                const int key = k0 + j * 8 + 2 * t + e;
                const float vs = __shfl_sync(0xffffffffu, sc_lane, 16 + j * 8 + 2 * t + e);
                if (row < rows && key <= qpos) vbig = fmaxf(vbig, fabsf(vs));
              }
          }
          if (__any_sync(0xffffffffu, vbig > 0.f && vbig >= vlim)) {
            if (!hist_tile) {
              vbig = fmaxf(vbig, __shfl_xor_sync(0xffffffffu, vbig, 1));
              vbig = fmaxf(vbig, __shfl_xor_sync(0xffffffffu, vbig, 2));
            }
            const int eb = vbig > 0.f ? fp8_vexp(vbig) : kGqaVeUnset;
            if (eb > ve) {
              if (ve != kGqaVeUnset) ocorr = pow2_neg_f32(ve - eb);
              ve = eb;
              ve_pack = ve_set(ve_pack, half, ve);
            }
          }
        }
        const float oscale = SC ? alpha * ocorr : alpha;
        if (__any_sync(0xffffffffu, oscale != 1.f)) {
#pragma unroll
          for (int n = 0; n < NT; ++n) {
            if constexpr (EXT) {
              o[n][2 * half] = __fmul_rn(o[n][2 * half], oscale);
              o[n][2 * half + 1] = __fmul_rn(o[n][2 * half + 1], oscale);
            } else {
              o[n][2 * half] *= oscale;
              o[n][2 * half + 1] *= oscale;
            }
          }
        }
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            float& v = s[j][2 * half + e];
            v = mnew == -INFINITY ? 0.f : ex2_ftz(EXT ? __fsub_rn(v, mnew) : v - mnew);
            if constexpr (EXT) l[half] = __fadd_rn(l[half], v);
            else l[half] += v;
          }
      }
      if constexpr (SC) {
        const int ve0 = ve_get(ve_pack, 0), ve1 = ve_get(ve_pack, 1);
        const float ps0 = ve0 != kGqaVeUnset ? pow2_f32(kGqaPTop - ve0) : 1.f;
        const float ps1 = ve1 != kGqaVeUnset ? pow2_f32(kGqaPTop - ve1) : 1.f;
#pragma unroll
        for (int j = 0; j < ST; ++j)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float vs = __shfl_sync(0xffffffffu, sc_lane, 16 + j * 8 + 2 * t + e);
            // Skip zero probabilities so a masked future key with a large vs (excluded from ve) never yields 0 * +INF = NaN.
            s[j][e] = s[j][e] == 0.f ? 0.f : s[j][e] * (vs * ps0);
            s[j][2 + e] = s[j][2 + e] == 0.f ? 0.f : s[j][2 + e] * (vs * ps1);
          }
      }
      // All head warps share the same query rows. This barrier publishes converted V and releases
      // the raw K tile once every warp has finished QK. The next wait's barrier protects V reuse.
      if constexpr (release_after_qk) __syncthreads();
#pragma unroll
      for (int kk = 0; kk < KT; kk += 16) {
        const int j = kk / 8;
        const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                               pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
        if constexpr (SC) {
          const uint32_t vs_row = static_cast<uint32_t>(__cvta_generic_to_shared(&Vs[tb][kk + (lane & 15)][0]));
          const uint32_t sw = 16u * ((lane >> 4) ^ (lane & 7));
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const uint32_t vp = vs_row + ((32u * p) ^ sw);
#pragma unroll
            for (int b8 = 0; b8 < NT; b8 += 8) {  // value columns n and n + 1 in one load (independent columns)
              const int n = b8 + 2 * p;
              uint32_t b[4];
              ldmatrix_x4_t_s(b, vp + 16u * b8);
              mma_f16(o[n], a, b);
              mma_f16(o[n + 1], a, b + 2);
            }
          }
        } else {
#pragma unroll
          for (int n = 0; n < NT; n += 2) {  // value columns n and n + 1 in one load
            uint32_t b[4];
            ldmatrix_x4_t(b, &Vs[tb][kk + (lane & 15)][(n + (lane >> 4)) * 8]);
            mma_f16(o[n], a, b);
            mma_f16(o[n + 1], a, b + 2);
          }
        }
      }
    } else if constexpr (release_after_qk) {
      __syncthreads();
    }
    if constexpr (!release_after_qk) __syncthreads();  // buf is reloaded two iterations on
  }
  if (!Split && !win.last) {  // the next window goes on from here
    int ve_tmp[2] = {ve_get(ve_pack, 0), ve_get(ve_pack, 1)};
    flash_state<NT, SC>(true, win.state, nh, h, wrow0, rows, g, t, o, m, l, &ve_tmp);
    return;
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float sum = l[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    const int row = row_at[half], head = head_at[half];
    if (row >= rows) continue;
    const int ve = ve_get(ve_pack, half);
    const float vback = SC && ve != kGqaVeUnset ? pow2_f32(ve - kGqaPTop) : 1.f;
    float* partial = nullptr;
    if constexpr (Split) {
      partial = split_k.partial + ((size_t(row) * nh + head) * split_k.count + split) * (HD + 2);
      if (t == 0) {
        partial[0] = m[half];
        partial[1] = sum;
      }
    }
    const float inv = (sum > 0.f ? 1.f / sum : 0.f) * vback;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int d = n * 8 + 2 * t + e;
        if constexpr (Split) {
          partial[2 + d] = o[n][2 * half + e] * inv;
        } else {
          float v = o[n][2 * half + e] * inv;
          if (gate) v *= 1.f / (1.f + __expf(-gate[size_t(row) * ld_gate + head * HD + d]));
          put(out, size_t(row) * ld_out + head * HD + d, size_t(row) * nh * HD + head * HD + d, v);
        }
      }
  }
#ifdef __CUDA_ARCH__
  }
#endif
}

// Each thread sums one output column in ascending key-partition order. The maxima and denominators
// are shared across columns of the same head, with the same FP32 ordering for every query tile shape.
template <int HD>
__global__ void k_flash_gqa_combine(const float* __restrict__ partial, int nh, int splits,
                                    const float* __restrict__ gate, int ld_gate, Out out, int ld_out) {
  pdl_trigger();
  const int h = blockIdx.x, row = blockIdx.y, d = threadIdx.x;
  const float* p = partial + (size_t(row) * nh + h) * splits * (HD + 2);
  __shared__ float factors[kFlashGqaMaxSplits];
  if (d < 32) {
    const float score = d < splits ? p[d * (HD + 2)] : -INFINITY;
    float max_score = score;
#pragma unroll
    for (int stride = kFlashGqaMaxSplits / 2; stride > 0; stride >>= 1)
      max_score = fmaxf(max_score, __shfl_xor_sync(0xffffffffu, max_score, stride));
    const float mass = score == -INFINITY ? 0.f : p[d * (HD + 2) + 1] * exp2f(score - max_score);
    float sum = 0.f;
    for (int s = 0; s < splits; ++s) sum += __shfl_sync(0xffffffffu, mass, s);
    if (d < splits) factors[d] = mass * (sum > 0.f ? 1.f / sum : 0.f);
  }
  __syncthreads();
  float value = 0.f;
  for (int s = 0; s < splits; ++s)
    value += p[s * (HD + 2) + 2 + d] * factors[s];
  if (gate) value *= 1.f / (1.f + __expf(-gate[size_t(row) * ld_gate + h * HD + d]));
  put(out, size_t(row) * ld_out + h * HD + d, size_t(row) * nh * HD + h * HD + d, value);
}

}  // namespace

// The grouped kernel with HB heads a block, G / HB blocks a KV head and row tile.
template <int HD, int HB, kv_storage::KvFormat F, bool History = false, bool EXT = false>
void launch_flash_gqa(const float* q, KvRef kv, int nh, int nkv, int rows, float scale, const DevParams* P,
                      int pos_add, const float* gate, int ld_gate, Out out, int ld_out, cudaStream_t st,
                      const FlashWindow& win) {
  constexpr size_t smem = gqa_smem<HD, F>();
  static const bool attr = set_dynamic_smem(k_flash_gqa<HD, HB, F, History, false, EXT>, smem);
  (void)attr;
  if constexpr (EXT) {
    k_flash_gqa<HD, HB, F, History, false, true>
        <<<dim3(nkv, ceil_div(rows, kGqaRows), nh / nkv / HB), 32 * HB, smem, st>>>(
            q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, win, FlashSplit{});
  } else {
    k_flash_gqa<HD, HB, F, History, false, false>
        <<<dim3(nkv, ceil_div(rows, kGqaRows), nh / nkv / HB), 32 * HB, smem, st>>>(
            q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, flash_keys(win), FlashSplit{});
  }
}

bool attention_flash_gqa_split(int hb, const float* q, KvRef kv, int nh, int nkv, int hd, int rows,
                               int prefix, int splits, float scale, const DevParams* P, const float* gate,
                               int ld_gate, float* out_f, int ld_out, float* partial, const Launch& L, int pos_add) {
  if (L.round_rows || !kv.fp8() || kv.ring || kv.scale_split != INT_MAX || hd != 256 ||
      nkv <= 0 || nh < nkv || nh % nkv || !partial ||
      (hb != 2 && hb != 3 && hb != 6) ||
      splits < 2 || splits > kFlashGqaMaxSplits || prefix < splits * kAttnMinSplitKeys)
    return false;
  constexpr auto kFp8 = kv_storage::KvFormat::fp8;
  const int cc = compiled_arch();  // a table's heads a block the loaded code holds (every one a picked table names)
  if (!(hb == 2   ? flash_gqa_compiled<256, 2, kFp8, false, true>(cc)
        : hb == 3 ? flash_gqa_compiled<256, 3, kFp8, false, true>(cc)
                  : flash_gqa_compiled<256, 6, kFp8, false, true>(cc)))
    return false;
  const Out out = out_f ? Out{out_f, nullptr, nullptr} : split_out(L, rows, nh * hd);
  // Subdivide the last chunk so short CTAs can fill the slots left at the end of a wave.
  // Both cuts come from the existing prefix alone. The final partition includes the append.
  const int chunk = ceil_div(prefix, (splits - 1) * kGqaKeys) * kGqaKeys;
  auto launch = [&](auto heads) {
    constexpr int HB = decltype(heads)::value;
    constexpr size_t smem = gqa_smem<256, kFp8>();
    auto kernel = k_flash_gqa<256, HB, kFp8, false, true>;
    static const bool attr = set_dynamic_smem(kernel, smem);
    (void)attr;
    kernel<<<dim3(nkv, ceil_div(rows * (nh / nkv), kGqaRows * HB), splits), 32 * HB, smem, L.st>>>(
        q, kv, nh, nkv, rows, scale, P, pos_add, nullptr, 0, Out{}, 0, FlashKeys{}, FlashSplit{partial, splits, chunk});
  };
  if (hb == 2) launch(std::integral_constant<int, 2>{});
  else if (hb == 3) launch(std::integral_constant<int, 3>{});
  else launch(std::integral_constant<int, 6>{});
  k_flash_gqa_combine<256><<<dim3(nh, rows), hd, 0, L.st>>>(partial, nh, splits, gate, ld_gate, out, ld_out);
  return true;
}

namespace {
// What the device makes of k_flash_prefill's packed block: whether the kernel may have its shared memory (the kernel
// opts in to it, else to a block a head's), and whether packing keeps an SM's resident warps (the occupancy
// calculator, the kernel's registers and shared memory each way: a packed block's warps an SM at least a block a
// head's, whose smaller blocks may fit more of them).
struct FlashPack {
  bool fits = false, keeps_warps = false;
};
template <int HD, kv_storage::KvFormat F, bool EXT>
const FlashPack& flash_prefill_pack() {
  static_assert(flash_smem<HD, F>(kFlashPack) <= 99 * 1024,
                "a packed block fits the shared memory a block may opt in to on sm_86, sm_89 and sm_120");
  static const FlashPack pack = [] {
    auto kernel = k_flash_prefill<HD, F, EXT>;
    FlashPack p;
    p.fits = set_dynamic_smem(kernel, flash_smem<HD, F>(kFlashPack));
    if (!p.fits) {
      set_dynamic_smem(kernel, flash_smem<HD, F>());
      return p;
    }
    int one = 0, packed = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&one, kernel, 128, flash_smem<HD, F>()) != cudaSuccess ||
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&packed, kernel, 128 * kFlashPack,
                                                      flash_smem<HD, F>(kFlashPack)) != cudaSuccess) {
      cudaGetLastError();
      return p;
    }
    p.keeps_warps = packed > 0 && packed * kFlashPack >= one;
    return p;
  }();
  return pack;
}

template <bool EXT>
std::conditional_t<EXT, FlashWindow, FlashKeys> flash_prefill_window(const FlashWindow& w) {
  if constexpr (EXT) return w;
  else return flash_keys(w);
}
}  // namespace

// k_flash_prefill's instance for the window (EXT: sinks, a sliding window or a ring) with `heads` query heads of a KV
// head a block: 1, kFlashPack, or 0 for the choice below; false (nothing launched): a packing the shape or the device
// does not take (kFlashPack: G of 2 or more, the packed block's shared memory).  The choice (GQA packing): kFlashPack
// heads where the device takes them, packing keeps an SM's resident warps (FlashPack), and the packed grid still has a
// block for every SM (with fewer blocks than SMs a block a head keeps the same warps on more SMs); else one.  A row's
// bits are the same either way (k_flash_prefill).
template <int HD, kv_storage::KvFormat F, bool EXT>
bool launch_flash_prefill(int heads, const float* q, KvRef kv, int nh, int nkv, int rows, float scale,
                          const DevParams* P, int pos_add, const float* gate, int ld_gate, Out out, int ld_out,
                          cudaStream_t st, const FlashWindow& win) {
  const FlashPack& pack = flash_prefill_pack<HD, F, EXT>();  // first: it sets the kernel's shared memory
  const int group = nkv > 0 && nh % nkv == 0 ? nh / nkv : 1; // (no packing for any other shape)
  const bool can_pack = pack.fits && group >= 2;
  if (heads == 0)
    heads = can_pack && pack.keeps_warps &&
                    nkv * ceil_div(group, kFlashPack) * ceil_div(rows, 64) >= device_sm_count()
                ? kFlashPack
                : 1;
  else if (heads != 1 && !(heads == kFlashPack && can_pack))
    return false;
  const int blocks = heads == 1 ? nh : nkv * ceil_div(group, heads);
  k_flash_prefill<HD, F, EXT><<<dim3(blocks, ceil_div(rows, 64)), 128 * heads, flash_smem<HD, F>(heads), st>>>(
      q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, flash_prefill_window<EXT>(win));
  return true;
}

// The heads other than gpt-oss's (heads of 64 on binary16 caches): the grouped kernels where they take the shape, else
// k_flash_prefill; sinks or a sliding window (FlashWindow's) k_flash_prefill's instance of their own.
template <int HD, kv_storage::KvFormat F>
void launch_flash_general(const float* q, KvRef kv, int nh, int nkv, int rows, float scale, const DevParams* P,
                          int pos_add, const float* gate, int ld_gate, Out out, int ld_out, cudaStream_t st,
                          const FlashWindow& win) {
  constexpr bool FP8 = F == kv_storage::KvFormat::fp8;
  constexpr bool NV = F == kv_storage::KvFormat::nvfp4;
  constexpr bool SC = FP8 || NV;
  if (win.sinks || win.sliding || win.ring) {
    if constexpr (!SC && (HD == 256 || HD == 128)) {
      if (!win.sinks && nkv > 0 && nh >= 4 * nkv && nh % (4 * nkv) == 0) {
        launch_flash_gqa<HD, 4, kv_storage::KvFormat::binary16, false, true>(
            q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
        return;
      }
    }
    launch_flash_prefill<HD, F, true>(0, q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
    return;
  }
  if constexpr (HD == 256 || HD == 128) {
    // The query heads of a KV head together: Qwen3.5's 16 over 4 and Qwen3's 32 over 8 (G 4), Qwen3's 64 over 8
    // (G 8: two blocks of 4), Muse Glimmer 1.5 30B's 32 over 2 (G 16: four blocks of 4), the 27B's 24 over 4 (G 6:
    // two blocks of 3, two blocks an SM; 21K tokens of its shape took 49.3 ms a layer against 51.9 with one block of
    // 6 and 54.8 with a block a head: cuda_bench flash 24 4).
    // FP8 and NVFP4 caches too (k_flash_prefill read and converted a tile once for every query head).
    if (nkv > 0 && nh >= 4 * nkv && nh % (4 * nkv) == 0) {
      launch_flash_gqa<HD, 4, F>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
      return;
    }
    if (nh == 6 * nkv) {
      if constexpr (HD == 256 && SC) {
        // 24 KiB SMEM (FP8) / 17 KiB SMEM (NVFP4) lets HB=2 run >= 4 blocks/SM (8 warps/SM vs HB=3's 6 warps/SM)
        // once the grid fills the GPU; smaller chunks (<512 rows) keep HB=3 for fewer redundant K/V tile reads per KV head.
        const int hb = rows >= 512 ? 2 : 3;
        if (win.history && rows % kGqaRows == 0 && win.k_lo % kGqaKeys == 0 && win.k_hi % kGqaKeys == 0 &&
            (win.k_lo >= kv.scale_split || win.k_hi <= kv.scale_split)) {
          kv.ks = kv.kscales(win.k_lo);
          kv.vs = kv.vscales(win.k_lo);
          if (hb == 2)
            launch_flash_gqa<256, 2, F, true>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out,
                                              st, win);
          else
            launch_flash_gqa<256, 3, F, true>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out,
                                              st, win);
          return;
        }
        if (hb == 2)
          launch_flash_gqa<256, 2, F>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
        else
          launch_flash_gqa<256, 3, F>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
        return;
      }
      launch_flash_gqa<HD, 3, F>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
      return;
    }
  }
  // the other groups (G 2, 3, 5, 7, ...; heads of 32, and of 64 on FP8/NVFP4 caches, at every G): k_flash_prefill
  launch_flash_prefill<HD, F, false>(0, q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
}

template <int HD, kv_storage::KvFormat F>
void launch_flash(const float* q, KvRef kv, int nh, int nkv, int rows, float scale, const DevParams* P, int pos_add,
                  const float* gate, int ld_gate, Out out, int ld_out, cudaStream_t st, const FlashWindow& win,
                  const FlashForms& forms) {
  if constexpr (HD == 64 && F == kv_storage::KvFormat::binary16) {  // gpt-oss's heads: k_flash_prefill's tiles, scheduled for long passes
    if (win.ring && win.ring < 64)
      throw std::logic_error("attention_flash: a ring of fewer slots than a tile's 64 keys");
    static const bool pipe_attr = set_dynamic_smem(k_flash_prefill_pipe, flash_pipe_smem());
    (void)pipe_attr;
    k_flash_prefill_pipe<<<dim3(nh, ceil_div(rows, kFlashPipeRows)), 2 * kFlashPipeRows, flash_pipe_smem(), st>>>(
        q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, win, forms.cs, forms.q_bias, forms.ld_q);
  } else {
    launch_flash_general<HD, F>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
  }
}

namespace {
// Whether the loaded code holds both instances of a table's heads a block (every one a picked table names).
bool flash_gqa_hb_compiled(int hb) {
  constexpr auto kFp8 = kv_storage::KvFormat::fp8;
  const int cc = compiled_arch();
  switch (hb) {
    case 2:
      return flash_gqa_compiled<256, 2, kFp8, false, false>(cc) && flash_gqa_compiled<256, 2, kFp8, true, false>(cc);
    case 3:
      return flash_gqa_compiled<256, 3, kFp8, false, false>(cc) && flash_gqa_compiled<256, 3, kFp8, true, false>(cc);
    case 6:
      return flash_gqa_compiled<256, 6, kFp8, false, false>(cc) && flash_gqa_compiled<256, 6, kFp8, true, false>(cc);
    default: return false;
  }
}
}  // namespace

bool attention_flash_gqa_cfg(int hb, const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale,
                             const DevParams* P, const float* gate, int ld_gate, float* out_f, int ld_out,
                             const Launch& L, int pos_add, const FlashWindow& win, bool partial_history) {
  if (!kv.fp8() || nh != 24 || nkv != 4 || hd != 256 || win.sinks) return false;  // the grouped kernels take no sinks
  if (!flash_gqa_hb_compiled(hb)) return false;
  constexpr auto kFp8 = kv_storage::KvFormat::fp8;
  const Out out = out_f ? Out{out_f, nullptr, nullptr} : split_out(L, rows, nh * hd);
  // A complete historical window uses one set of scales and has no partial or causal tile.
  // Non-target GPUs keep the whole-row-block guard (rows % kGqaRows == 0) unless enabled by their table rule.
  if ((hb == 2 || hb == 3 || hb == 6) && win.history && (partial_history || rows % kGqaRows == 0) &&
      win.k_lo % kGqaKeys == 0 && win.k_hi % kGqaKeys == 0 &&
      (win.k_lo >= kv.scale_split || win.k_hi <= kv.scale_split)) {
    kv.ks = kv.kscales(win.k_lo);
    kv.vs = kv.vscales(win.k_lo);
    if (hb == 2)
      launch_flash_gqa<256, 2, kFp8, true>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st,
                                           win);
    else if (hb == 3)
      launch_flash_gqa<256, 3, kFp8, true>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st,
                                           win);
    else
      launch_flash_gqa<256, 6, kFp8, true>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st,
                                           win);
    return true;
  }
  switch (hb) {
    case 2:
      launch_flash_gqa<256, 2, kFp8>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st, win);
      break;
    case 3:
      launch_flash_gqa<256, 3, kFp8>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st, win);
      break;
    case 6:
      launch_flash_gqa<256, 6, kFp8>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st, win);
      break;
    default: return false;
  }
  return true;
}

namespace {
template <int HD, kv_storage::KvFormat F>
bool flash_prefill_cfg(int heads, const float* q, KvRef kv, int nh, int nkv, int rows, float scale,
                       const DevParams* P, int pos_add, const float* gate, int ld_gate, Out out, int ld_out,
                       cudaStream_t st, const FlashWindow& win) {
  if constexpr (HD == 64 && F == kv_storage::KvFormat::binary16) {
    return false;  // k_flash_prefill_pipe's heads: k_flash_prefill has no instance of them
  } else {
    if (win.sinks || win.sliding || win.ring)
      return launch_flash_prefill<HD, F, true>(heads, q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out,
                                               ld_out, st, win);
    return launch_flash_prefill<HD, F, false>(heads, q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out,
                                              ld_out, st, win);
  }
}
}  // namespace

bool attention_flash_prefill_cfg(int heads, const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale,
                                 const DevParams* P, const float* gate, int ld_gate, float* out_f, int ld_out,
                                 const Launch& L, int pos_add, const FlashWindow& win) {
  if (heads != 1 && heads != kFlashPack) return false;
  if (kv.scaled() && (win.sliding || win.ring)) return false;  // a sliding window's caches are binary16
  const Out out = out_f ? Out{out_f, nullptr, nullptr} : split_out(L, rows, nh * hd);
#define FLYX_FLASH_CFG(HD_)                                                                                         \
  case HD_:                                                                                                         \
    return kv.nvfp4()                                                                                               \
               ? flash_prefill_cfg<HD_, kv_storage::KvFormat::nvfp4>(heads, q, kv, nh, nkv, rows, scale, P,         \
                                                                     pos_add, gate, ld_gate, out, ld_out, L.st,     \
                                                                     win)                                           \
           : kv.fp8()                                                                                               \
               ? flash_prefill_cfg<HD_, kv_storage::KvFormat::fp8>(heads, q, kv, nh, nkv, rows, scale, P, pos_add,  \
                                                                   gate, ld_gate, out, ld_out, L.st, win)           \
               : flash_prefill_cfg<HD_, kv_storage::KvFormat::binary16>(heads, q, kv, nh, nkv, rows, scale, P,      \
                                                                        pos_add, gate, ld_gate, out, ld_out, L.st,  \
                                                                        win);
  switch (hd) {
    FLYX_FLASH_CFG(32)
    FLYX_FLASH_CFG(64)
    FLYX_FLASH_CFG(128)
    FLYX_FLASH_CFG(256)
    default: return false;
  }
#undef FLYX_FLASH_CFG
}

bool attention_flash(const float* q, KvRef kv, int nh, int nkv, int hd, int rows, float scale, const DevParams* P,
                     const float* gate, int ld_gate, float* out_f, int ld_out, const Launch& L, int pos_add,
                     const FlashWindow& win, FlashForms forms) {
  if ((forms.cs || forms.q8) && (kv.scaled() || hd != 64 || (forms.q8 && out_f)))
    throw std::logic_error("attention_flash: FlashForms on the binary16 kernel of heads of 64 alone");
  if (forms.cs && (forms.ld_q % 4 || reinterpret_cast<uintptr_t>(q) % 16 ||
                   reinterpret_cast<uintptr_t>(forms.cs) % 16 || reinterpret_cast<uintptr_t>(forms.q_bias) % 16))
    throw std::logic_error("attention_flash: the projection's rows, their bias and factors on 16 bytes");
  if (kv.scaled() && (win.sliding || win.ring)) return false;  // a sliding window's caches are binary16
  if (kv.fp8() && !win.sinks) {  // the grouped kernels' table (they take no sinks; FP8-measured rows only)
    const int sku = opts(L).tuning, keys = win.k_hi - win.k_lo;
    if (win.state) {
      for (const auto& r : tables::kFlashGqa)
        if (r.sku == sku && r.nh == nh && r.nkv == nkv && r.hd == hd && r.rows == rows && r.keys == keys &&
            flash_gqa_hb_compiled(r.hb))
          return attention_flash_gqa_cfg(r.hb, q, kv, nh, nkv, hd, rows, scale, P, gate, ld_gate, out_f, ld_out, L,
                                         pos_add, win, r.partial_history != 0);
    }
    for (const auto& r : tables::kFlashGqa)
      if (r.sku == sku && r.nh == nh && r.nkv == nkv && r.hd == hd && rows >= r.row_min && rows <= r.row_max &&
          flash_gqa_hb_compiled(r.hb))
        return attention_flash_gqa_cfg(r.hb, q, kv, nh, nkv, hd, rows, scale, P, gate, ld_gate, out_f, ld_out, L,
                                       pos_add, win, r.partial_history != 0);
  }
  const cudaStream_t st = L.st;
  // null out_f: the next GEMM's input
  const Out out = out_f ? Out{out_f, nullptr, nullptr} : split_out(L, rows, nh * hd, forms.q8);
#define FLYX_FLASH(HD_)                                                                                        \
  case HD_:                                                                                                    \
    if (kv.nvfp4())                                                                                            \
      launch_flash<HD_, kv_storage::KvFormat::nvfp4>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate,   \
                                                     out, ld_out, st, win, forms);                             \
    else if (kv.fp8())                                                                                         \
      launch_flash<HD_, kv_storage::KvFormat::fp8>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate,     \
                                                   out, ld_out, st, win, forms);                               \
    else                                                                                                       \
      launch_flash<HD_, kv_storage::KvFormat::binary16>(q, kv, nh, nkv, rows, scale, P, pos_add, gate,         \
                                                        ld_gate, out, ld_out, st, win, forms);                 \
    return true;
  switch (hd) {
    FLYX_FLASH(32)
    FLYX_FLASH(64)
    FLYX_FLASH(128)
    FLYX_FLASH(256)
    case 512: {  // Gemma 4's global layers (binary16 caches), and a sliding window of that head dim
      if (kv.scaled()) return false;
      static const bool attr = set_dynamic_smem(k_flash_prefill512, kF512Smem);
      (void)attr;
      k_flash_prefill512<<<dim3(nh, ceil_div(rows, 64)), 256, kF512Smem, st>>>(q, kv, nh, nkv, rows, scale, P,
                                                                                 pos_add, gate, ld_gate, out, ld_out,
                                                                                 win);
      return true;
    }
    default: return false;
  }
#undef FLYX_FLASH
}

bool attention_flash(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int rows, float scale,
                     const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, const Launch& L,
                     int pos_add) {
  return attention_flash(q, KvRef{const_cast<kv16*>(Kc), const_cast<kv16*>(Vc), nullptr, nullptr}, nh, nkv, hd, rows,
                         scale, P, gate, ld_gate, out, ld_out, L, pos_add);
}

}  // namespace flyx::cuda
