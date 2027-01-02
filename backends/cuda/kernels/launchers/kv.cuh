// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// K/V caches as the kernels address them: a layer's keys and values (KvRef), pages gathered from the host, and the
// layout of the 2-bit and 4-bit copies (StrataLayout).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/kv_storage.h"

namespace flyx::cuda {

using kv_storage::PageGatherReq;
using kv_storage::tiered_device_bytes;
using kv_storage::tiered_device_positions;

struct PageGatherCtx {
  // Cold host K/V in ordinary pageable memory (VirtualAlloc / mmap; not page-locked).
  const uint8_t* k_page = nullptr;
  const uint8_t* v_page = nullptr;
  const float* ks_page = nullptr;
  const float* vs_page = nullptr;
  // Requests and bounce buffers have host and device views of the same mapped pinned allocation.
  PageGatherReq* req_host = nullptr;
  PageGatherReq* req_dev = nullptr;
  int32_t* miss_count_host = nullptr;
  int32_t* miss_count_dev = nullptr; // device counter copied to miss_count_host before the gather callback
  int32_t* miss_map = nullptr;       // device buffer [FLYX_MAX_ROWS][nkv][sel_stride]: bounce index or -1
  uint8_t* bounce_kv_host = nullptr;
  uint8_t* bounce_kv_dev = nullptr;
  float* bounce_scale_host = nullptr;
  float* bounce_scale_dev = nullptr;
  int nkv = 0, hd = 0;
  kv_storage::KvFormat fmt = kv_storage::KvFormat::binary16;
  int max_misses = 0;
  int cap = 0;
  int device_positions = 0;          // k_page/v_page/ks_page/vs_page start at position device_positions
#ifdef __cpp_impl_three_way_comparison  // the host's sources; the kernels' are C++17
  bool operator==(const PageGatherCtx&) const = default;
#endif
};

// Descriptor for draining a pageable layer's newly committed rows from its GPU tail ring into a per-round-slot mapped
// pinned drain buffer at the end of a round (read_result copies them into pageable RAM on the host).
struct PageDrainLayer {
  const uint8_t *k = nullptr, *v = nullptr;
  const float *ks = nullptr, *vs = nullptr;
  uint8_t *drain_k = nullptr, *drain_v = nullptr;  // device pointer to [kRing][max_rows][row_bytes]
  float *drain_ks = nullptr, *drain_vs = nullptr;  // device pointer to [kRing][max_rows][nkv] (FP8/NVFP4 scaled caches)
  uint8_t *drain_k_host = nullptr, *drain_v_host = nullptr;
  float *drain_ks_host = nullptr, *drain_vs_host = nullptr;
  size_t row_bytes = 0;
  int nkv = 0, device_positions = 0, ring_base = 0, ring = 0;
  __host__ __device__ int slot_of(int pos) const {
    return ring <= 0 || pos < device_positions ? pos
                                               : ring_base + (pos - device_positions) % (ring - ring_base);
  }
};

struct KvRef {
  void* k = nullptr;
  void* v = nullptr;
  float* ks = nullptr;
  float* vs = nullptr;
  // The low-bit copy strata attention reads (null: none): every position's K and V rotated by the
  // normalized Walsh-Hadamard transform and quantized uniformly to `bits` bits per position and head, `words` 32-bit
  // words of codes each, laid out as StrataLayout says, and its (lo, step) in binary16
  // ([cap][nkv]; the codes chosen on that grid, from the head's smallest to its largest value): a code c stands for
  // lo + (c + 1/2) step.
  uint32_t* kq = nullptr;
  uint32_t* vq = nullptr;
  __half2* kqs = nullptr;
  __half2* vqs = nullptr;
  int bits = 0, words = 0;
  // Pairs of positions in host memory strata attention re-read lately, kept on the device (null:
  // none): per KV head 2^hot_bits slots, a pair q in slot hot_slot(q); a slot's tag the pair it holds (-1: none), its
  // bytes [K, V][2 positions][row_bytes(1, hd, fmt)] (FP8/NVFP4 scaled caches and pageable layers), hot_claim the
  // winning pair * rows + row (kHotFree: none).
  // host_from: the first position in host memory.
  int32_t* hot_tag = nullptr;
  int32_t* hot_claim = nullptr;
  uint8_t* hot = nullptr;
  int hot_bits = 0;
  int host_from = INT32_MAX;
  // A cache of `ring` slots (the MTP layer's), its first `sink` positions in the first slots for good,
  // the others in turn in the rest; 0: a slot a position.
  int ring = 0, sink = 0;
  // FP8 scales where the positions are: ks and vs hold those of positions [0, scale_split), ks_far
  // and vs_far the others' (in host memory, or staged with the K/V); both indexed by position.  hot_scale: the scales
  // of the pairs kept on the device, [KV head][slot][K 2q, K 2q + 1, V 2q, V 2q + 1].
  float* ks_far = nullptr;
  float* vs_far = nullptr;
  int scale_split = INT32_MAX;
  float* hot_scale = nullptr;
  // Pageable host K/V layer (null for GPU / pinned host layers): cold positions [host_from, ring_lo) live in pageable
  // RAM and are gathered via a CUDA graph host node; positions >= ring_lo = max(host_from, (P_hot->pos - ring_safe) & ~1)
  // are live in the GPU tail ring (slot_of).
  PageGatherCtx* page_ctx = nullptr;
  int ring_safe = 0;
  // Optional gap slots skipped between `sink` and the tail ring start (1 when VMM `dev` is not a multiple of row
  // bytes so the first tail-ring slot never aliases the device VMM handle shared with the staged view).
  int ring_pad = 0;
  // A block drafter's binary16 cache: values past it saturate at +-65504 (kv16_of); the target's keep the rounding.
  bool saturate = false;
  // A pass's writes go to host memory too (K/V past the device part, a copy in host memory): the writer fences them
  // (host_writes_done) before it ends.
  bool host_writes = false;
  // Data-plane format when ks != nullptr: fp8 (default for legacy {k, v, ks, vs} initializers) or nvfp4.
  kv_storage::KvFormat fmt = kv_storage::KvFormat::binary16;
#ifdef __cpp_impl_three_way_comparison
  bool operator==(const KvRef&) const = default;
#endif
  __host__ __device__ bool scaled() const { return ks != nullptr; }
  __host__ __device__ bool nvfp4() const { return fmt == kv_storage::KvFormat::nvfp4; }
  __host__ __device__ bool fp8() const { return ks != nullptr && fmt != kv_storage::KvFormat::nvfp4; }
  __host__ __device__ kv_storage::KvFormat format() const {
    return nvfp4() ? kv_storage::KvFormat::nvfp4
                   : (ks != nullptr ? kv_storage::KvFormat::fp8 : kv_storage::KvFormat::binary16);
  }
  __host__ __device__ static int nvfp4_row(int nkv, int hd) {
    return int(kv_storage::row_bytes(nkv, hd, kv_storage::KvFormat::nvfp4));
  }
  // Whether the low-bit copy has the compact layout (the strata kernels' Compact): head dim 256 at three bits in 24
  // words a position, the codes of dimensions 240 to 255 in the words' spare bits 15 and 31 (pack_strata_words).
  __host__ __device__ bool compact(int hd) const { return hd == 256 && bits == 3 && words == 24; }
  __host__ __device__ float* kscales(int pos) const { return pos < scale_split ? ks : ks_far; }
  __host__ __device__ float* vscales(int pos) const { return pos < scale_split ? vs : vs_far; }
  __host__ __device__ int slot_of(int pos) const {
    if (ring <= 0 || pos < sink) return pos;
    const int base = sink + ring_pad;
    return base + (pos - sink) % (ring - base);
  }
  // Fibonacci hashing: pairs near one another spread over the slots.
  __host__ __device__ int hot_slot(int q) const { return int((uint32_t(q) * 2654435761u) >> (32 - hot_bits)); }
};

// The strata copy's layout, made for the tensor-core scan, whose warps decode their own fragments: a
// word holds pairs of codes as two 16-bit lanes (slot s of a word: the pair's first code at bit s bits, its second 16
// bits above), cph pairs a word, and 16 positions of a KV head keep their words together ([cap / 16][nkv][16 words])
// so that every word slot of a warp's 32 lanes is one 128-byte line.  K: the dims (2P, 2P + 1) are pair j = P / 4 of
// lane group t = P % 4 (lanes 4 g + t of an MMA's A fragment hold them, for keys g and g + 8 of 16); V: the dims
// (16 m + g, 16 m + g + 8) pair m of lane group g (the A fragment of V^T, keys 2 t, 2 t + 1, 2 t + 8, 2 t + 9).  A
// group's pairs fill words of its own; those left over share words, kgpw (vgpw) groups a word.
struct StrataLayout {
  int bits = 0, cph = 0, kown = 0, kleft = 0, kgpw = 1, ksh = 0, vown = 0, vleft = 0, vgpw = 1, vsh = 0;
  __host__ __device__ constexpr StrataLayout(int hd, int b) {
    bits = b;
    cph = 16 / b;
    kown = hd / 8 / cph;
    kleft = hd / 8 - kown * cph;
    kgpw = kleft ? cph / kleft : 1;
    ksh = kleft ? (4 + kgpw - 1) / kgpw : 0;
    vown = hd / 16 / cph;
    vleft = hd / 16 - vown * cph;
    vgpw = vleft ? cph / vleft : 1;
    vsh = vleft ? (8 + vgpw - 1) / vgpw : 0;
  }
  __host__ __device__ constexpr int kwords() const { return 4 * kown + ksh; }
  __host__ __device__ constexpr int vwords() const { return 8 * vown + vsh; }
  __host__ __device__ constexpr int words() const { return kwords() > vwords() ? kwords() : vwords(); }
  // K pair j of lane group t (V pair j of lane group g): the position's word w holding it, and its slot.
  __host__ __device__ constexpr void k_at(int t, int j, int* w, int* s) const {
    if (j < kown * cph) *w = t * kown + j / cph, *s = j % cph;
    else *w = 4 * kown + t / kgpw, *s = (t % kgpw) * kleft + (j - kown * cph);
  }
  __host__ __device__ constexpr void v_at(int g, int j, int* w, int* s) const {
    if (j < vown * cph) *w = g * vown + j / cph, *s = j % cph;
    else *w = 8 * vown + g / vgpw, *s = (g % vgpw) * vleft + (j - vown * cph);
  }
  // Word w of the position at p16 (0-15) of its 16, within their 16 words: K's own words in lane order, slot i of
  // keys g and g + 8 for lanes 4 g + t; V's for keys 2 t + e + 8 h.
  __host__ __device__ constexpr int k_index(int p16, int w) const {
    const int g = p16 & 7, h = p16 >> 3;
    if (w < 4 * kown) return ((w % kown) * 2 + h) * 32 + g * 4 + w / kown;
    return kown * 64 + (h * 8 + g) * ksh + (w - 4 * kown);
  }
  __host__ __device__ constexpr int v_index(int p16, int w) const {
    const int h = p16 >> 3, t = (p16 & 7) >> 1, e = p16 & 1;
    if (w < 8 * vown) return (((w % vown) * 2 + h) * 2 + e) * 32 + (w / vown) * 4 + t;
    return vown * 128 + ((h * 2 + e) * 4 + t) * vsh + (w - 8 * vown);
  }
  // Where dim d of the position at p16 is: its word's index among the 16 positions' words, and the code's shift.
  __host__ __device__ constexpr void k_code(int p16, int d, int* index, int* shift) const {
    int w = 0, s = 0;
    k_at((d >> 1) & 3, d >> 3, &w, &s);
    *index = k_index(p16, w);
    *shift = (d & 1) * 16 + s * bits;
  }
  __host__ __device__ constexpr void v_code(int p16, int d, int* index, int* shift) const {
    int w = 0, s = 0;
    v_at(d & 7, d >> 4, &w, &s);
    *index = v_index(p16, w);
    *shift = ((d >> 3) & 1) * 16 + s * bits;
  }
};
// The first word of position pos's 16 for KV head h; the positions a copy of cap positions takes (whole tiles of the
// scan's 32); and the positions whose words hold the first pos positions' (whole 16s).
__host__ __device__ inline size_t strata_words_at(int pos, int h, int nkv, int words) {
  return (size_t(pos >> 4) * nkv + h) * 16 * size_t(words);
}
__host__ __device__ inline int strata_positions(int cap) { return (cap + 31) / 32 * 32; }
__host__ __device__ inline int strata_span(int pos) { return (pos + 15) / 16 * 16; }

}  // namespace flyx::cuda
