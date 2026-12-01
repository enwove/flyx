// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0

#include <algorithm>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/kernels.cuh"

namespace flyx::cuda {
namespace {

__device__ int axis(int pair, MRoPE rope) {
  if (rope.interleaved) {
    if (pair % 3 == 1 && pair < 3 * rope.sec[1]) return 1;
    if (pair % 3 == 2 && pair < 3 * rope.sec[2]) return 2;
    return 0;
  }
  return pair < rope.sec[0] ? 0 : pair < rope.sec[0] + rope.sec[1] ? 1 : 2;
}

__device__ float prepare(float raw, float* sh, SparseIndex ix, const float* weights, const int* coords) {
  const int d = threadIdx.x;
  const float scale = rsqrtf(block_sum(raw * raw) / ix.dim + ix.eps);
  const float v = d < ix.dim ? raw * scale * (ix.offset + weights[d]) : 0.f;
  sh[d] = v;
  __syncthreads();
  if (d >= ix.rot) return v;
  const int half = ix.rot / 2, i = d % half;
  float c, s;
  rope_cs(coords[axis(i, ix.rope)], i, ix.rot, ix.theta, &c, &s);
  return d < half ? v * c - sh[i + half] * s : v * c + sh[i] * s;
}

__global__ void write_index(SparseIndex ix, float* proj, float* keys, const DevParams* p, const TreeRows* tree) {
  extern __shared__ float sh[];
  const int r = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
  float* src = proj + (size_t(r) * (ix.heads + 1) + h) * ix.dim;
  const int pos = p->position + tree_depth(tree, r) + p->rope_delta;
  int coords[3];
  for (int a = 0; a < 3; ++a) coords[a] = ix.rope.pos_3d ? ix.rope.pos_3d[3 * r + a] : pos;
  if (h == ix.heads) {
    float* dst = keys + size_t(p->position + r) * (ix.dim + 3);
    if (d < ix.dim) dst[d] = src[d];
    if (d < 3) dst[ix.dim + d] = __int_as_float(coords[d]);
  } else {
    const float v = prepare(d < ix.dim ? src[d] : 0.f, sh, ix, ix.qn, coords);
    if (d < ix.dim) src[d] = v;
  }
}

// The pooled, normalized and rotated key of group g as row r reads it (its slots: tree_slot), held E values a lane
// (value d = lane + 32 e) in a warp; `wb` this warp's dim floats of shared memory.  The operations of prepare() in
// its order, in a warp: what a group's key is does not depend on which rows a pass scores with it.
template <int E>
__device__ void group_key(const SparseIndex& ix, const float* keys, const TreeRows* tree, int r, int base, int g,
                          float* wb, float (&k)[E]) {
  const int lane = threadIdx.x & 31;
  float sum[E] = {};
  int coords[3] = {0, 0, 0};
  for (int j = 0; j < ix.group; ++j) {
    const float* key = keys + size_t(tree_slot(tree, r, base, g * ix.group + j)) * (ix.dim + 3);
#pragma unroll
    for (int e = 0; e < E; ++e)
      if (lane + 32 * e < ix.dim) sum[e] += key[lane + 32 * e];
    if (j == 0)
      for (int a = 0; a < 3; ++a) coords[a] = __float_as_int(key[ix.dim + a]);
  }
  float squares = 0;
#pragma unroll
  for (int e = 0; e < E; ++e) {
    sum[e] /= ix.group;
    squares += sum[e] * sum[e];
  }
  const float scale = rsqrtf(warp_sum(squares) / ix.dim + ix.eps);
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int d = lane + 32 * e;
    k[e] = d < ix.dim ? sum[e] * scale * (ix.offset + ix.kn[d]) : 0.f;
    if (d < ix.dim) wb[d] = k[e];
  }
  __syncwarp();
  const int half = ix.rot / 2;
#pragma unroll
  for (int e = 0; e < E; ++e) {
    const int d = lane + 32 * e;
    if (d >= ix.rot) continue;
    const int i = d % half;
    float c, s;
    rope_cs(coords[axis(i, ix.rope)], i, ix.rot, ix.theta, &c, &s);
    k[e] = d < half ? k[e] * c - wb[i + half] * s : k[e] * c + wb[i] * s;
  }
  __syncwarp();  // wb is the next group's
}

// Row r's score of a group: its heads' ReLU'd dot products with the key, summed, over sqrt(dim).
template <int E>
__device__ float group_score(const SparseIndex& ix, const float* q, const float (&k)[E]) {
  const int lane = threadIdx.x & 31;
  float score = 0;
  for (int h = 0; h < ix.heads; ++h) {
    float dot = 0;
#pragma unroll
    for (int e = 0; e < E; ++e)
      if (lane + 32 * e < ix.dim) dot += k[e] * q[h * ix.dim + lane + 32 * e];
    score += fmaxf(0.f, warp_sum(dot));
  }
  return score * rsqrtf(float(ix.dim));
}

constexpr int kScoreWarps = 8;
constexpr size_t kScoreShared = 48 << 10;  // without opting in to more

// A warp a group: the scores of rows [first, first + rows) of every group they see, the rows' rotated queries in
// shared memory.  A group none of a round's rows wrote (every group outside a tree) has one key for all rows: it is
// made once and scored with each of them.
template <int E>
__global__ void __launch_bounds__(kScoreWarps * 32)
    score_groups(SparseIndex ix, const float* proj, const float* keys, int first, int rows, float* scores, int stride,
                 const DevParams* p, const TreeRows* tree) {
  extern __shared__ float sh[];
  const int width = ix.heads * ix.dim, base = p->position;
  int seen = 0;  // the most groups a row of these scores (none where it sees no more than it keeps)
  for (int rr = 0; rr < rows; ++rr) {
    const int n = (base + tree_depth(tree, first + rr) + 1) / ix.group;
    if (n > ix.keep) seen = max(seen, n);
  }
  if (!seen) return;  // the same for every thread
  float* qs = sh;                                                       // rows x heads x dim
  float* wb = sh + size_t(rows) * width + size_t(threadIdx.x >> 5) * ix.dim;  // this warp's exchange
  for (int i = threadIdx.x; i < rows * width; i += blockDim.x)
    qs[i] = proj[size_t(first + i / width) * (ix.heads + 1) * ix.dim + i % width];
  __syncthreads();
  const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
  for (int g = blockIdx.x * warps + (threadIdx.x >> 5); g < seen; g += gridDim.x * warps) {
    const bool one_key = !tree_on(tree) || (g + 1) * ix.group <= base;
    float k[E];
    if (one_key) group_key<E>(ix, keys, tree, first, base, g, wb, k);
    for (int rr = 0; rr < rows; ++rr) {
      const int r = first + rr, n = (base + tree_depth(tree, r) + 1) / ix.group;
      if (n <= ix.keep || g >= n) continue;
      if (!one_key) group_key<E>(ix, keys, tree, r, base, g, wb, k);
      const float score = group_score<E>(ix, qs + size_t(rr) * width, k);
      if (!lane) scores[size_t(rr) * stride + g] = score;
    }
  }
}

constexpr int kSelectThreads = 1024;

// Find the kth nonnegative score with four radix passes. Ties go to the earliest group.  The groups kept are written
// in order: each thread takes a contiguous run of groups, and where its kept ones go is what the runs before it keep
// (an exclusive scan over the block).
__global__ void select_groups(SparseIndex ix, const float* scores, int stride, int* selected, int first,
                              const DevParams* p, const TreeRows* tree) {
  const int t = threadIdx.x, r = first + blockIdx.x, n = (p->position + tree_depth(tree, r) + 1) / ix.group;
  if (n <= ix.keep) return;
  scores += size_t(blockIdx.x) * stride;
  selected += size_t(blockIdx.x) * ix.keep;
  __shared__ unsigned hist[256], prefix, mask, rank;
  __shared__ int above_warps[kSelectThreads / 32], ties_warps[kSelectThreads / 32];
  if (!t) {
    prefix = 0;
    mask = 0;
    rank = ix.keep;
  }
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (t < 256) hist[t] = 0;
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x) {
      const unsigned key = __float_as_uint(scores[i]);
      if ((key & mask) == prefix) atomicAdd(hist + ((key >> shift) & 255), 1u);
    }
    __syncthreads();
    if (!t) {
      for (int b = 255; b >= 0; --b) {
        if (rank > hist[b])
          rank -= hist[b];
        else {
          prefix |= unsigned(b) << shift;
          break;
        }
      }
      mask |= 255u << shift;
    }
    __syncthreads();
  }
  // Group i is kept when its score is above the kth (every such one) or equals it (the first `rank` of those).
  const int run = (n + int(blockDim.x) - 1) / int(blockDim.x), lo = min(n, t * run), hi = min(n, lo + run);
  int above = 0, ties = 0;
  for (int i = lo; i < hi; ++i) {
    const unsigned key = __float_as_uint(scores[i]);
    above += key > prefix;
    ties += key == prefix;
  }
  const int lane = t & 31, warp = t >> 5;
  int above_in = above, ties_in = ties;  // inclusive scans within the warp
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, above_in, o), b = __shfl_up_sync(0xffffffffu, ties_in, o);
    if (lane >= o) above_in += a, ties_in += b;
  }
  if (lane == 31) above_warps[warp] = above_in, ties_warps[warp] = ties_in;
  __syncthreads();
  if (warp == 0) {
    const int nw = int(blockDim.x >> 5);
    int a = lane < nw ? above_warps[lane] : 0, b = lane < nw ? ties_warps[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int x = __shfl_up_sync(0xffffffffu, a, o), y = __shfl_up_sync(0xffffffffu, b, o);
      if (lane >= o) a += x, b += y;
    }
    if (lane < nw) above_warps[lane] = a, ties_warps[lane] = b;
  }
  __syncthreads();
  int above_before = above_in - above + (warp ? above_warps[warp - 1] : 0);
  int ties_before = ties_in - ties + (warp ? ties_warps[warp - 1] : 0);
  const int ties_kept = int(rank);
  for (int i = lo; i < hi; ++i) {
    const unsigned key = __float_as_uint(scores[i]);
    if (key > prefix) {
      selected[above_before + min(ties_before, ties_kept)] = i;
      ++above_before;
    } else if (key == prefix) {
      if (ties_before < ties_kept) selected[above_before + ties_before] = i;
      ++ties_before;
    }
  }
}

constexpr int kAttendWarps = 16, kAttendBatch = 4;

// Row r's attention over its positions for head h, in the order qsa_positions gives them.  The warps take the
// positions in turn, four at a time (warp w positions 4w.., 4w + 64.., ...), each its own running softmax, which the
// block then adds up in warp order: a row's output depends on its own positions alone.  A lane holds HD / 32
// adjacent values of the head.  Where a position is (map: group_to_slot, null for none): a selected group's position
// before P->position at map[g] + pos % group where map[g] >= 0, in host memory (`far`: K/V and FP8 scales as kv's,
// position by position) at -2 - map[g] + pos % group where map[g] <= -2; every other at kv.slot_of(tree_slot(pos)).
template <int HD>
__global__ void __launch_bounds__(kAttendWarps * 32)
    selected_attention(SparseIndex ix, const int* selected, const float* q, KvRef kv, int nh, int nkv,
                       const float* gate, int ld, float* out, int first, const DevParams* p, const TreeRows* tree,
                       const int* map, KvRef far) {
  constexpr int E = HD / 32;
  __shared__ float partial[kAttendWarps][HD];
  __shared__ float maxima[kAttendWarps], denoms[kAttendWarps];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, h = blockIdx.x, r = first + blockIdx.y;
  const int base = p->position, visible = base + tree_depth(tree, r) + 1, groups = visible / ix.group;
  const int complete = min(groups, ix.keep) * ix.group, count = complete + visible % ix.group;
  const int kv_head = h / (nh / nkv);
  float query[E], acc[E] = {};
#pragma unroll
  for (int e = 0; e < E; ++e) query[e] = q[(size_t(r) * nh + h) * HD + lane * E + e];
  const float scale = rsqrtf(float(HD));
  float maximum = -INFINITY, denom = 0.f;
  for (int i0 = warp * kAttendBatch; i0 < count; i0 += kAttendWarps * kAttendBatch) {
    size_t cells[kAttendBatch];
    bool host[kAttendBatch];
    float z[kAttendBatch];
#pragma unroll
    for (int b = 0; b < kAttendBatch; ++b) {
      int j = min(i0 + b, count - 1), cell = -1;
      host[b] = false;
      if (groups > ix.keep) {
        if (j < complete) {
          const int g = selected[size_t(blockIdx.y) * ix.keep + j / ix.group], pos = g * ix.group + j % ix.group;
          const int at = map && pos < base ? map[g] : -1;
          if (at >= 0) cell = at + j % ix.group;
          else if (at <= -2) cell = -2 - at + j % ix.group, host[b] = true;
          j = pos;
        } else {
          j = groups * ix.group + j - complete;
        }
      }
      if (cell < 0) cell = kv.slot_of(tree_slot(tree, r, base, j));
      cells[b] = size_t(cell) * nkv + kv_head;
      const KvRef& at = host[b] ? far : kv;
      float dot = 0;
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const size_t k = cells[b] * HD + lane * E + e;
        dot += query[e] * (kv.fp8() ? e4m3_to_float(static_cast<uint8_t*>(at.k)[k]) * at.ks[cells[b]]
                                    : __half2float(static_cast<kv16*>(at.k)[k]));
      }
      z[b] = warp_sum(dot) * scale;
    }
#pragma unroll
    for (int b = 0; b < kAttendBatch; ++b) {
      if (i0 + b >= count) break;
      const float next = fmaxf(maximum, z[b]), a = expf(maximum - next), w = expf(z[b] - next);
      const KvRef& at = host[b] ? far : kv;
#pragma unroll
      for (int e = 0; e < E; ++e) {
        const size_t k = cells[b] * HD + lane * E + e;
        const float vval = kv.fp8() ? e4m3_to_float(static_cast<uint8_t*>(at.v)[k]) * at.vs[cells[b]]
                                    : __half2float(static_cast<kv16*>(at.v)[k]);
        acc[e] = acc[e] * a + w * vval;
      }
      denom = denom * a + w;
      maximum = next;
    }
  }
#pragma unroll
  for (int e = 0; e < E; ++e) partial[warp][lane * E + e] = acc[e];
  if (!lane) maxima[warp] = maximum, denoms[warp] = denom;
  __syncthreads();
  for (int d = threadIdx.x; d < HD; d += blockDim.x) {
    float top = -INFINITY;
    for (int w = 0; w < kAttendWarps; ++w) top = fmaxf(top, maxima[w]);
    float total = 0.f, output = 0.f;
    for (int w = 0; w < kAttendWarps; ++w) {
      if (maxima[w] == -INFINITY) continue;  // a warp no position reached
      const float f = expf(maxima[w] - top);
      total += denoms[w] * f;
      output += partial[w][d] * f;
    }
    const size_t at = (size_t(r) * nh + h) * HD + d;
    out[at] = (output / total) * (gate ? 1.f / (1.f + expf(-gate[size_t(r) * ld + h * HD + d])) : 1.f);
  }
}

__global__ void move_index(float* keys, int width, const DevParams* p, const TreeRows* tree) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  if (!tree_on(tree) || p->noop || d >= width) return;
  keys += size_t(p->start) * width + d;
  for (int i = 0; i <= tree->n_taken; ++i) keys[size_t(i) * width] = keys[size_t(tree->taken[i]) * width];
}
}  // namespace

bool index_fits(int heads, int dim) {
  return heads > 0 && dim > 0 && dim <= 256 &&
         (size_t(kIndexTile) * heads + kScoreWarps) * size_t(dim) * sizeof(float) <= kScoreShared;
}

void indexed_attention(SparseIndex ix, float* proj, float* keys, float* scores, int stride, int* selected,
                       const float* q, KvRef kv, int nh, int nkv, int hd, const float* gate, int ld, float* out,
                       int rows, const DevParams* p, const TreeRows* tree, cudaStream_t st, const QsaCache* cache) {
  const int threads = (ix.dim + 31) / 32 * 32;
  write_index<<<dim3(ix.heads + 1, rows), threads, threads * sizeof(float), st>>>(ix, proj, keys, p, tree);
  // Warps enough to fill the device at the longest context; more groups take a warp in turn.
  const int score_blocks = std::min((stride + kScoreWarps - 1) / kScoreWarps, 1024);
  for (int first = 0; first < rows; first += kIndexTile) {
    const int n = std::min(kIndexTile, rows - first);
    const size_t shared = (size_t(n) * ix.heads + kScoreWarps) * ix.dim * sizeof(float);
    auto score = [&](auto kernel) {
      kernel<<<score_blocks, kScoreWarps * 32, shared, st>>>(ix, proj, keys, first, n, scores, stride, p, tree);
    };
    if (ix.dim <= 32) score(score_groups<1>);
    else if (ix.dim <= 64) score(score_groups<2>);
    else if (ix.dim <= 128) score(score_groups<4>);
    else score(score_groups<8>);
    select_groups<<<n, kSelectThreads, 0, st>>>(ix, scores, stride, selected, first, p, tree);
    if (cache) qsa_prepare(*cache, selected, first, n, rows, kv, p, tree, st);
    auto attend = [&](auto kernel) {
      KvRef far{};
      if (cache) far.k = cache->host_k, far.v = cache->host_v, far.ks = cache->host_ks, far.vs = cache->host_vs;
      kernel<<<dim3(nh, n), kAttendWarps * 32, 0, st>>>(ix, selected, q, kv, nh, nkv, gate, ld, out, first, p, tree,
                                                         cache ? cache->map : nullptr, far);
    };
    if (hd == 32) attend(selected_attention<32>);
    else if (hd == 64) attend(selected_attention<64>);
    else if (hd == 128) attend(selected_attention<128>);
    else attend(selected_attention<256>);
  }
}

void index_keys(SparseIndex ix, float* proj, float* keys, int rows, const DevParams* p, cudaStream_t st) {
  const int threads = (ix.dim + 31) / 32 * 32;
  write_index<<<dim3(ix.heads + 1, rows), threads, threads * sizeof(float), st>>>(ix, proj, keys, p, nullptr);
}

void compact_index(float* keys, int width, const DevParams* p, const TreeRows* tree, cudaStream_t st) {
  move_index<<<(width + 255) / 256, 256, 0, st>>>(keys, width, p, tree);
}
}  // namespace flyx::cuda
