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
#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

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
template <int HD>
__host__ __device__ constexpr int flash_kt() { return HD >= 256 ? 32 : 64; }
// Where k_flash_prefill keeps a warp's q rows: in registers (Q K^T's A fragments, read from global memory once) at head
// dim 128, where a packed block's q in shared memory (34 KB) is what limits the blocks an SM holds and the registers
// are spent anyway (one block of 256 threads an SM: 238..242 registers on sm_120); in shared memory, read again each
// tile, at head dims 32 and 64, which hold two such blocks an SM on 128 registers (101..128 on sm_120) that q's
// fragments (8, 16 registers) would pass, and at 256, whose 64 would not fit beside o's 128.
template <int HD>
__host__ __device__ constexpr bool flash_q_regs() { return HD == 128; }
// The head dims whose FP8 and NVFP4 caches k_flash_prefill takes; at 128 and 256 they are k_flash_gqa_scaled's
// (attention_flash_scaled.cu).
constexpr int kFlashScaledMaxHd = 64;
// The query heads of one KV head a packed k_flash_prefill block takes (128 threads a head).  Two keep the kernel's
// register limit (255 at 256 threads, as at 128) and fit every head dim's shared memory on 99 KB (head dim 256: 99 KB).
constexpr int kFlashPack = 2;
// k_flash_prefill's shared memory: the q rows of `heads` heads (where not in registers), a key tile and a value tile,
// and on FP8 / NVFP4 caches a tile's staged bytes and scales.
template <int HD, kv_storage::KvFormat F>
constexpr size_t flash_smem(int heads = 1) {
  constexpr size_t kt = flash_kt<HD>();
  constexpr size_t stage =
      F == kv_storage::KvFormat::fp8     ? kt * HD + kt * HD / 16 * sizeof(float)
      : F == kv_storage::KvFormat::nvfp4 ? kt * (HD / 32) * (16 + 4 + sizeof(float))
                                         : 0;
  return ((flash_q_regs<HD>() ? 0 : size_t(64) * heads) + 2 * kt) * (HD + 8) * sizeof(kv16) + stage;
}

// A window's softmax state (FlashWindow) of a warp's rows wrow0 + g and + 8 of head h, as the warp
// holds it: the maximum (the same in the four lanes of a row), each lane's sum,
// and the lane's output columns 8 n + 2 t (+1).  Exact both ways, so the windows give one pass's bits.  A warp with
// some of a head's `full` columns (k_flash_prefill512's halves): its own from 8 n0 on, the header only if `header`.
template <int NT>
__device__ __forceinline__ void flash_state(bool store, float* state, int nh, int h, int wrow0, int rows, int g, int t,
                                            float (&o)[NT][4], float (&m)[2], float (&l)[2], int n0 = 0,
                                            int full = NT * 8, bool header = true) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = wrow0 + g + 8 * half;
    if (row >= rows) continue;
    float* p = state + (size_t(row) * nh + h) * kFlashStateFloats(full);
    if (store) {
      if (header && t == 0) p[0] = m[half];
      if (header) p[1 + t] = l[half];
    } else {
      m[half] = p[0];
      l[half] = p[1 + t];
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
  static constexpr const float* sinks = nullptr;
  static constexpr int sliding = 0, ring = 0;
};
FlashKeys flash_keys(const FlashWindow& w) { return FlashKeys{w.k_lo, w.k_hi, w.state, w.first, w.last}; }
template <bool EXT>
std::conditional_t<EXT, FlashWindow, FlashKeys> flash_prefill_window(const FlashWindow& w) {
  if constexpr (EXT) return w;
  else return flash_keys(w);
}

// EXT: FlashWindow's sinks, sliding window and ring (gpt-oss's attention: launch_flash_general's instance of their
// own); the other instance takes FlashKeys.
// A block of 128 heads threads takes `heads` query heads (1, or kFlashPack: launch_flash_prefill): blockIdx.x is a KV
// head's ceil(G / heads) blocks in turn (heads 1: the query head), warp w the head slot w / 4 and rows 16 (w % 4); the
// row blocks with the most keys run first (blockIdx.y counted from the last).
// A tile in two phases, one barrier each (FlashAttention-2's order, a key tile and a value tile in shared memory):
// past the first barrier the key tile is in and every warp is done with the value tile, whose loads go out behind
// Q K^T and the softmax; past the second the value tile is in and every warp is done with the key tile, whose next
// tile's loads go out behind P V.  binary16 tiles load by cp.async; an FP8 or NVFP4 tile's codes and scales stage
// the same way, each thread converting the pieces it loaded where the tile lands (the code times its scales, rounded to
// binary16).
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
  static_assert(!SCALED || HD <= kFlashScaledMaxHd);
  constexpr bool kQRegs = flash_q_regs<HD>();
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
    } else if constexpr (FP8) {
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
    } else {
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
      cp_async_wait<0>();  // the stage's pieces this thread loaded
#pragma unroll
      for (int i = 0; i < kMine; ++i) {
        const int p = tid + i * threads;
        if (p >= kPieces) break;
        const int r = p / (HD / 16), c = 16 * (p % (HD / 16));
        const uint4 w = *reinterpret_cast<const uint4*>(Rb + 16 * p);
        const float sc = Rs[opaque(p)];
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
      cp_async_wait<0>();
#pragma unroll
      for (int i = 0; i < kMine; ++i) {
        const int p = tid + i * threads;
        if (p >= kPieces) break;
        const int r = p / (HD / 32), c32 = p % (HD / 32), c = 32 * c32;
        const size_t off = size_t(kvh) * size_t(HD / 16) + size_t(2 * c32);
        const uint4 w = *reinterpret_cast<const uint4*>(Rb + 16 * p);
        const uint32_t bsword = Rbs[opaque(p)];
        const float inv = Rs[opaque(p)];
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
// 16 (w / 2), half w % 2); key tiles in two buffers and value tiles in three (cp.async), one barrier a tile for the
// block and one for each pair.  Warps 4 to 7 finish a tile (its softmax and p V) at the start of the next tile's turn:
// an SM sub-partition holds warps w and w + 4 (w % 4), so one's softmax runs beside the other's MMAs, and a turn ends
// on MMAs and the pairs' exchanges; a row's operations keep their order (tile t's softmax, o rescaled, p(t) V(t)
// added, then tile t + 1's): the same bits.  When no row of a warp gets a larger maximum, o is not rescaled
// (alpha = 1 exactly: the same bits).
// Tiles sit on absolute key positions as in k_flash_prefill: a row's result whatever row its pass starts at, and a
// tile with none of a row's keys leaves its state as it was.  A sliding window (FlashWindow::sliding, its ring's slots
// a position each in turn: no first positions kept for good, attention_flash_takes) as k_flash_prefill's: the tiles
// from the one that holds the block's first row's first key, the keys before a row's window masked, and a pair's
// tiles that all of its rows have left behind passed over, so a row sees the same tiles whichever pass holds it.
constexpr int kF512Keys = 16, kF512LD = 512 + 8, kF512XLD = kF512Keys + 8;  // (the scores' rows: no bank conflicts)
constexpr size_t kF512Tile = size_t(kF512Keys) * kF512LD * sizeof(kv16);
constexpr size_t kF512Smem = 5 * kF512Tile + size_t(8) * 16 * kF512XLD * sizeof(float);  // K twice, V thrice; scores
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
  float(*xs)[16][XLD] = reinterpret_cast<float(*)[16][XLD]>(sm_raw + 5 * kF512Tile);  // [warp]: its partial scores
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
  if (!win.first) flash_state<NT>(false, win.state, nh, h, wrow0, rows, g, t, o, m, l, hf * NT, HD);
  const kv16* Kc = static_cast<const kv16*>(kv.k);
  const kv16* Vc = static_cast<const kv16*>(kv.v);
  auto load = [&](int k0, int kb, int vb) {
    for (int i = tid; i < KT * HD / 8; i += 256) {
      const int r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = k0 + r;
      const bool ok = pos < kwin;
      const int key = ok ? pos : kfirst;  // a key the cache holds (none read past kwin: zeros)
      const size_t at = (size_t(win.ring ? key % win.ring : key) * nkv + kvh) * HD + c;
      cp_async16(&Ks[kb][r][c], Kc + at, ok);
      cp_async16(&Vs[vb][r][c], Vc + at, ok);
    }
    cp_async_commit();
  };
  float s[2][4];  // a tile's scores over the whole head (both halves), masked and scaled
  // The softmax of the scores s (o rescaled by the rows' new maxima) and the probabilities times V's tile in vb, onto o
  auto finish = [&](int vb) {
    float alpha[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float mx = -INFINITY;
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) mx = fmaxf(mx, s[j][2 * half + e]);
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
    const uint32_t vrow =
        static_cast<uint32_t>(__cvta_generic_to_shared(&Vs[vb][lane & 15][hf * HALF + (lane >> 4) * 8]));
#pragma unroll
    for (int n = 0; n < NT; n += 2) {
      uint32_t b[4];
      ldmatrix_x4_t_s(b, vrow + n * 8 * sizeof(kv16));  // the column tiles n and n + 1
      mma_f16(o[n], a, b);
      mma_f16(o[n + 1], a, b + 2);
    }
  };
  const bool late = warp >= 4;  // finishes a tile at the next tile's turn
  bool owed = false;            // (late) the scores s of the tile in V's buffer vlast, not yet finished
  int vlast = 0;
  if (kfirst < kwin) load(kfirst, 0, 0);
  for (int k0 = kfirst, kb = 0, vb = 0; k0 < kwin; k0 += KT, kb ^= 1, vb = vb == 2 ? 0 : vb + 1) {
    cp_async_wait<0>();
    // tile k0 is in kb and vb; every warp is done with the other K buffer, with the V buffer the next tile takes (two
    // tiles back: the late warps finished it at the last turn) and with its partner's scores
    __syncthreads();
    if (k0 + KT < kwin) load(k0 + KT, kb ^ 1, vb == 2 ? 0 : vb + 1);
    if (owed) {
      finish(vlast);
      owed = false;
    }
    if (wrow0 >= rows || base + wrow0 + 15 < k0) continue;  // all of the pair's rows precede the tile
    if (win.sliding && k0 + KT <= base + wrow0 + 1 - win.sliding) continue;  // or have all left it behind
    float s2[2][4];  // even and odd k-steps: two chains of MMAs a key column
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) s[j][e] = s2[j][e] = 0.f;
#pragma unroll
    for (int ks = 0; ks < QS; ks += 2)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t b[4];
        ldmatrix_x4(b, &Ks[kb][j * 8 + (lane & 7)][hf * HALF + ks * 16 + (lane >> 3) * 8]);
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
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = wrow0 + g + 8 * half, qpos = base + row;
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = k0 + j * 8 + 2 * t + e;
          float& v = s[j][2 * half + e];
          v = (row < rows && key <= qpos && (!win.sliding || key > qpos - win.sliding)) ? v * sl2 : -INFINITY;
        }
    }
    if (late) {
      owed = true;
      vlast = vb;
    } else {
      finish(vb);
    }
  }
  if (owed) finish(vlast);  // the last tile: no turn after it
  if (!win.last) {  // the next window goes on from here (the pair's maximum and sums: half 0's warp writes them)
    __syncthreads();  // every warp has read them (a window with no tile for the block)
    flash_state<NT>(true, win.state, nh, h, wrow0, rows, g, t, o, m, l, hf * NT, HD, hf == 0);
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

// The same attention with the query heads of a KV head together (GQA), on
// binary16 caches (attention_flash_scaled.cu: FP8 and NVFP4 ones): one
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
// and 256; G = 4 (HB 4), 6 (HB 3) and 8.
// Tiles of 16 keys at head dim 128 too: tiles of 32 (head dim 256's MMAs a tile) would double s's
// registers, past the 168 (sm_120) that keep three blocks of 128 threads an SM, to share a barrier, maxima and a
// rescale among twice the keys: a small part of a tile beside its 32 MMAs a warp.
constexpr int kGqaRows = 16, kGqaKeys = 16;
template <int HD>
constexpr size_t gqa_smem() {  // two key tiles and two value tiles
  return size_t(4) * kGqaKeys * (HD + 8) * sizeof(kv16);
}

// EXT: a sliding window or a ring (FlashWindow's), without sinks.
template <int HD, int HB, bool EXT>
__global__ void __launch_bounds__(32 * HB) k_flash_gqa(const float* __restrict__ q, KvRef kv, int nh, int nkv,
                                                       int rows, float scale, const DevParams* P, int pos_add,
                                                       const float* __restrict__ gate, int ld_gate, Out out,
                                                       int ld_out, std::conditional_t<EXT, FlashWindow, FlashKeys> win) {
  pdl_trigger();
  constexpr int KT = kGqaKeys, LD = HD + 8, NT = HD / 8, ST = KT / 8, KQ = HD / 16, QR = kGqaRows;
  extern __shared__ __align__(16) unsigned char sm_raw[];
  kv16(*Ks)[KT][LD] = reinterpret_cast<kv16(*)[KT][LD]>(sm_raw);  // [2][KT][LD]
  kv16(*Vs)[KT][LD] = Ks + 2;
  const kv16* Kc = static_cast<const kv16*>(kv.k);
  const kv16* Vc = static_cast<const kv16*>(kv.v);
  // The last rows see the most keys: they start first, the short blocks fill the tail.
  const int kvh = blockIdx.x, wrow0 = (gridDim.y - 1 - blockIdx.y) * QR;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int h = kvh * (nh / nkv) + int(blockIdx.z) * HB + warp;  // this warp's query head
  const int base = P->position + pos_add;
  const int kend = base + min(rows, wrow0 + QR);  // keys the block needs: [0, kend)
  const int kwin = min(kend, win.k_hi);           // this window's keys: [win.k_lo, kwin)
  // EXT sliding window: start at the tile of KT keys (counted from position 0) holding the block's first row's
  // first key, so a row's tiles do not depend on where its pass starts (numerics.md K); keys before kmin or at/past
  // kwin are zero-filled and masked.
  const int kmin = EXT && win.sliding ? max(win.k_lo, base + wrow0 + 1 - win.sliding) : win.k_lo;
  const int kfirst = EXT && win.sliding ? max(win.k_lo, max(0, base + wrow0 + 1 - win.sliding) / KT * KT) : win.k_lo;
  const int it0 = kfirst / KT, ntiles = kwin > 0 ? (kwin + KT - 1) / KT : 0;  // its tiles: [it0, ntiles)
  auto load = [&](int buf, int k0) {  // outside [kmin, kwin): zeros
    for (int i = tid; i < KT * HD / 8; i += 32 * HB) {
      const int r = i / (HD / 8), c = 8 * (i % (HD / 8)), pos = k0 + r;
      const bool ok = (!EXT || pos >= kmin) && pos < kwin;
      const int slot = ok ? (EXT && win.ring ? pos % win.ring : pos) : (EXT && win.ring ? 0 : win.k_lo);
      const size_t at = (size_t(slot) * nkv + kvh) * HD + c;
      cp_async16(&Ks[buf][r][c], Kc + at, ok);
      cp_async16(&Vs[buf][r][c], Vc + at, ok);
    }
    cp_async_commit();
  };
  if (it0 < ntiles) load(0, it0 * KT);
  uint32_t qa[KQ][4];  // the warp's queries as A fragments: rows g, g + 8; values 16 kq + 2t (+1), 16 kq + 2t + 8 (+1)
#pragma unroll
  for (int kq = 0; kq < KQ; ++kq)
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      const int row = wrow0 + g + 8 * (x & 1);
      const float2 a = row < rows ? *reinterpret_cast<const float2*>(q + (size_t(row) * nh + h) * HD + 16 * kq + 2 * t +
                                                                     8 * (x >> 1))
                                  : make_float2(0.f, 0.f);
      qa[kq][x] = pack_f16(a.x, a.y);
    }
  const float sl2 = scale * 1.4426950408889634f;
  float o[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
  if (!win.first) flash_state<NT>(false, win.state, nh, h, wrow0, rows, g, t, o, m, l);
  for (int it = it0; it < ntiles; ++it) {
    const int buf = (it - it0) & 1, k0 = it * KT;
    if (it + 1 < ntiles) {
      load(buf ^ 1, k0 + KT);  // the previous iteration released this buffer after its last shared read
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    if (wrow0 < rows && base + wrow0 + QR - 1 >= k0) {
      float s[ST][4];
#pragma unroll
      for (int j = 0; j < ST; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
      for (int kq = 0; kq < KQ; ++kq)
#pragma unroll
        for (int j = 0; j < ST; j += 2) {  // key groups j and j + 1 in one load
          uint32_t b[4];
          ldmatrix_x4(b, &Ks[buf][(j + (lane >> 4)) * 8 + (lane & 7)][16 * kq + ((lane >> 3) & 1) * 8]);
          mma_f16(s[j], qa[kq], b);
          mma_f16(s[j + 1], qa[kq], b + 2);
        }
      const bool hist_tile = wrow0 + QR <= rows && k0 + KT <= min(base + wrow0, kwin) &&
                             (!EXT || !win.sliding || k0 > base + wrow0 + QR - 1 - win.sliding);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int row = wrow0 + g + 8 * half, qpos = base + row;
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
        if (__any_sync(0xffffffffu, alpha != 1.f)) {
#pragma unroll
          for (int n = 0; n < NT; ++n) {
            if constexpr (EXT) {
              o[n][2 * half] = __fmul_rn(o[n][2 * half], alpha);
              o[n][2 * half + 1] = __fmul_rn(o[n][2 * half + 1], alpha);
            } else {
              o[n][2 * half] *= alpha;
              o[n][2 * half + 1] *= alpha;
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
#pragma unroll
      for (int kk = 0; kk < KT; kk += 16) {
        const int j = kk / 8;
        const uint32_t a[4] = {pack_f16(s[j][0], s[j][1]), pack_f16(s[j][2], s[j][3]),
                               pack_f16(s[j + 1][0], s[j + 1][1]), pack_f16(s[j + 1][2], s[j + 1][3])};
#pragma unroll
        for (int n = 0; n < NT; n += 2) {  // value columns n and n + 1 in one load
          uint32_t b[4];
          ldmatrix_x4_t(b, &Vs[buf][kk + (lane & 15)][(n + (lane >> 4)) * 8]);
          mma_f16(o[n], a, b);
          mma_f16(o[n + 1], a, b + 2);
        }
      }
    }
    __syncthreads();  // buf is reloaded two iterations on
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
    if (row >= rows) continue;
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
}  // namespace

// The grouped kernel with HB heads a block, G / HB blocks a KV head and row tile.
template <int HD, int HB, bool EXT = false>
void launch_flash_gqa(const float* q, KvRef kv, int nh, int nkv, int rows, float scale, const DevParams* P,
                      int pos_add, const float* gate, int ld_gate, Out out, int ld_out, cudaStream_t st,
                      const FlashWindow& win) {
  constexpr size_t smem = gqa_smem<HD>();
  static const bool attr = set_dynamic_smem(k_flash_gqa<HD, HB, EXT>, smem);
  (void)attr;
  k_flash_gqa<HD, HB, EXT><<<dim3(nkv, ceil_div(rows, kGqaRows), nh / nkv / HB), 32 * HB, smem, st>>>(
      q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, flash_prefill_window<EXT>(win));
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
  constexpr bool grouped = F == kv_storage::KvFormat::binary16 && (HD == 256 || HD == 128);
  const bool ext = win.sinks || win.sliding || win.ring;
  if constexpr (grouped) {
    // The query heads of a KV head together: Qwen3.5's 16 over 4 and Qwen3's 32 over 8 (G 4), Qwen3's 64 over 8
    // (G 8: two blocks of 4), Muse Glimmer 1.5 30B's 32 over 2 (G 16: four blocks of 4), Qwen3.8 27B's 24 over 4 (G 6:
    // two blocks of 3).
    if (!win.sinks && nkv > 0 && nh >= 4 * nkv && nh % (4 * nkv) == 0) {
      if (ext)
        launch_flash_gqa<HD, 4, true>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
      else
        launch_flash_gqa<HD, 4>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
      return;
    }
    if (!ext && nh == 6 * nkv) {
      launch_flash_gqa<HD, 3>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
      return;
    }
  }
  // the other groups (G 2, 3, 5, 7, ...; heads of 32, and of 64 on FP8/NVFP4 caches, at every G)
  if (ext)
    launch_flash_prefill<HD, F, true>(0, q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st, win);
  else
    launch_flash_prefill<HD, F, false>(0, q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, st,
                                       win);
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
// go(head dim, cache format), both constants, for the heads of 32 to 256; false: a shape without a kernel here.
template <typename Go>
bool by_flash_shape(int hd, const KvRef& kv, Go go) {
  using kv_storage::KvFormat;
  auto by_format = [&](auto dim) {
    if (!kv.scaled()) return go(dim, std::integral_constant<KvFormat, KvFormat::binary16>{});
    if constexpr (decltype(dim)::value <= kFlashScaledMaxHd)
      return kv.nvfp4() ? go(dim, std::integral_constant<KvFormat, KvFormat::nvfp4>{})
                        : go(dim, std::integral_constant<KvFormat, KvFormat::fp8>{});
    else return false;
  };
  switch (hd) {
    case 32: return by_format(std::integral_constant<int, 32>{});
    case 64: return by_format(std::integral_constant<int, 64>{});
    case 128: return by_format(std::integral_constant<int, 128>{});
    case 256: return by_format(std::integral_constant<int, 256>{});
    default: return false;
  }
}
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
  return by_flash_shape(hd, kv, [&](auto dim, auto format) {
    return flash_prefill_cfg<decltype(dim)::value, decltype(format)::value>(
        heads, q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, L.st, win);
  });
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
  const cudaStream_t st = L.st;
  // null out_f: the next GEMM's input
  const Out out = out_f ? Out{out_f, nullptr, nullptr} : split_out(L, rows, nh * hd, forms.q8);
  if (attention_flash_scaled(q, kv, nh, nkv, hd, rows, scale, P, gate, ld_gate, out, ld_out, L, pos_add, win))
    return true;
  if (hd == 512) {  // Gemma 4's global layers (binary16 caches), and a sliding window of that head dim
    if (kv.scaled()) return false;
    static const bool attr = set_dynamic_smem(k_flash_prefill512, kF512Smem);
    (void)attr;
    k_flash_prefill512<<<dim3(nh, ceil_div(rows, 64)), 256, kF512Smem, st>>>(
        q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate, out, ld_out, win);
    return true;
  }
  return by_flash_shape(hd, kv, [&](auto dim, auto format) {
    launch_flash<decltype(dim)::value, decltype(format)::value>(q, kv, nh, nkv, rows, scale, P, pos_add, gate, ld_gate,
                                                                out, ld_out, st, win, forms);
    return true;
  });
}

bool attention_flash(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int rows, float scale,
                     const DevParams* P, const float* gate, int ld_gate, float* out, int ld_out, const Launch& L,
                     int pos_add) {
  return attention_flash(q, KvRef{const_cast<kv16*>(Kc), const_cast<kv16*>(Vc), nullptr, nullptr}, nh, nkv, hd, rows,
                         scale, P, gate, ld_gate, out, ld_out, L, pos_add);
}

}  // namespace flyx::cuda
