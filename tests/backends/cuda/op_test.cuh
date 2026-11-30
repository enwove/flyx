// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the kernel tests share (op_test*.cu): inputs, transfers, the check against a reference, the scratch
// main() sets up; and the tests, one file per family of kernels.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_fp8.h>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "ops/ops.h"

namespace flyx::optest {

using namespace flyx;
using namespace flyx::cuda;
using Vec = std::vector<double>;

inline int g_fail = 0;

// Every test draws its inputs from a sequence of its own, seeded by its name and parameters (FNV-1a of them), so a
// test added, changed or reordered leaves the other tests' inputs as they were.  FLYX_OPS_SEED=S gives every
// test other inputs (a tolerance is for any inputs, not for one set).
inline std::mt19937 rng;
template <class... A>
inline void seed(const char* test, A... params) {
  std::string key = test;
  ((key += " " + std::to_string(params)), ...);
  if (const char* s = std::getenv("FLYX_OPS_SEED")) key += std::string(" seed ") + s;
  uint32_t h = 2166136261u;
  for (const unsigned char c : key) h = (h ^ c) * 16777619u;
  rng.seed(h);
}

#define CK(x)                                                                          \
  do {                                                                                 \
    cudaError_t e_ = (x);                                                              \
    if (e_ != cudaSuccess) {                                                           \
      std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

inline Vec randv(size_t n, double scale = 1.0) {
  std::normal_distribution<double> d(0.0, scale);
  Vec v(n);
  for (auto& x : v) x = d(rng);
  return v;
}

inline uint16_t to_bf16(double x) {
  float f = float(x);
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}
inline double from_bf16(uint16_t h) { return ops::bf16_to_double(h); }
inline void round_bf16(Vec& v) {
  for (auto& x : v) x = from_bf16(to_bf16(x));
}
// binary16 (the K/V caches), nearest even.
inline uint16_t to_f16(double x) {
  const __half h = __float2half_rn(float(x));
  uint16_t u;
  std::memcpy(&u, &h, 2);
  return u;
}
inline double from_f16(uint16_t u) {
  __half h;
  std::memcpy(&h, &u, 2);
  return double(__half2float(h));
}
inline void round_f16(Vec& v) {
  for (auto& x : v) x = from_f16(to_f16(x));
}

template <class T>
T* dev(size_t n) {
  T* p;
  CK(cudaMalloc(&p, n * sizeof(T) + 16));
  CK(cudaMemset(p, 0, n * sizeof(T) + 16));
  return p;
}
inline std::vector<float> as_f32(const Vec& v) {
  std::vector<float> f(v.size());
  std::transform(v.begin(), v.end(), f.begin(), [](double x) { return float(x); });
  return f;
}
inline float* up(const Vec& v) {
  const auto f = as_f32(v);
  float* p = dev<float>(f.size());
  CK(cudaMemcpy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
  return p;
}
inline bf16* up_bf16(const Vec& v) {
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = to_bf16(v[i]);
  bf16* p = dev<bf16>(h.size());
  CK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  return p;
}
inline kv16* up_f16(const Vec& v) {
  std::vector<uint16_t> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = to_f16(v[i]);
  kv16* p = dev<kv16>(h.size());
  CK(cudaMemcpy(p, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  return p;
}
inline Vec down(const float* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<float> f(n);
  CK(cudaMemcpy(f.data(), p, n * 4, cudaMemcpyDeviceToHost));
  return Vec(f.begin(), f.end());
}
inline Vec down_f16(const kv16* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<uint16_t> h(n);
  CK(cudaMemcpy(h.data(), p, n * 2, cudaMemcpyDeviceToHost));
  Vec v(n);
  for (size_t i = 0; i < n; ++i) v[i] = from_f16(h[i]);
  return v;
}
inline Vec down_bf16(const bf16* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<uint16_t> h(n);
  CK(cudaMemcpy(h.data(), p, n * 2, cudaMemcpyDeviceToHost));
  Vec v(n);
  for (size_t i = 0; i < n; ++i) v[i] = from_bf16(h[i]);
  return v;
}
inline std::vector<int> down_i(const int* p, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<int> v(n);
  CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost));
  return v;
}

// max |a-b| / max(|b|) for a pair of finite outputs.
inline double relative_error(const Vec& got, const Vec& want) {
  if (got.size() != want.size()) return std::numeric_limits<double>::infinity();
  double err = 0, scale = 1e-30;
  for (size_t i = 0; i < want.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(want[i])) return std::numeric_limits<double>::infinity();
    err = std::max(err, std::fabs(got[i] - want[i]));
    scale = std::max(scale, std::fabs(want[i]));
  }
  return err / scale;
}
inline void expect(const std::string& what, const Vec& got, const Vec& want, double tol) {
  const double err = relative_error(got, want);
  const bool ok = err <= tol;
  std::printf("  %-4s %-48s rel err %.2e (tol %.0e)\n", ok ? "ok" : "FAIL", what.c_str(), err, tol);
  if (!ok) ++g_fail;
}

// Two device buffers byte for byte (memcmp): what a launch for several sequences and their launches of their own leave.
inline bool same_bytes(const void* a, const void* b, size_t bytes) {
  CK(cudaDeviceSynchronize());
  std::vector<unsigned char> x(bytes), y(bytes);
  CK(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
  return std::memcmp(x.data(), y.data(), bytes) == 0;
}
inline void expect_same(const std::string& what, bool same) {
  std::printf("  %-4s %-48s\n", same ? "ok" : "FAIL", what.c_str());
  if (!same) ++g_fail;
}
// Whether the bf16 rows `got` [rows][K] on the device are rows_to_bf16's of the float32 rows x [rows][ldx] byte for
// byte: the rows a generic GEMM stages for itself, which a fused producer writes for the GEMM after it.
inline bool bf16_rows_of(const bf16* got, const float* x, int ldx, int rows, int K) {
  bf16* want = dev<bf16>(size_t(rows) * K);
  rows_to_bf16(x, ldx, rows, K, want, 0);
  const bool same = same_bytes(got, want, size_t(rows) * K * sizeof(bf16));
  CK(cudaFree(want));
  return same;
}

// Launches of the tests: the default stream, the scratch set up in main(), the default options.
inline Launch TL;

// GGML block weights (op_test_blocks.cu): a type and where a file block of it keeps its binary16 scales; n random
// blocks of it as a file stores them; the file's blocks on the device as the kernels read them.
struct BlockType {
  int dtype;
  const char* name;
  std::vector<int> scales_at;
};
extern const BlockType kBlockTypes[21];
const BlockType& block_type(int dtype);
std::vector<uint8_t> random_blocks(const BlockType& bt, size_t n);
BlockMat up_blocks(int dtype, const std::vector<uint8_t>& file, int rows, bool host = false);

// The test scratch's rows x K in 8 bits as a fused producer or blocks_stage left them: the integers, the scales
// and (up to 16 rows) a round's sums.
struct Q8Rows {
  std::vector<int8_t> q;
  std::vector<float> d, sums;
  bool operator==(const Q8Rows& o) const {
    auto same_bits = [](const std::vector<float>& a, const std::vector<float>& b) {
      return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
    };
    return q == o.q && same_bits(d, o.d) && same_bits(sums, o.sums);
  }
};
inline Q8Rows q8_rows(int rows, int K) {
  CK(cudaDeviceSynchronize());
  const Scratch& sc = *TL.scratch;
  Q8Rows r;
  r.q.resize(size_t(rows) * K);
  r.d.resize(size_t(rows) * K / 32);
  CK(cudaMemcpy(r.q.data(), sc.q8, r.q.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(r.d.data(), sc.q8_scale, r.d.size() * 4, cudaMemcpyDeviceToHost));
  if (rows <= 16) {
    r.sums.resize(size_t(rows) * K / 16);
    CK(cudaMemcpy(r.sums.data(), sc.q8_sums, r.sums.size() * 4, cudaMemcpyDeviceToHost));
  }
  return r;
}

// What a round's 8-bit producer writes of rows of K values by the float64 reference (ops::round_q8 a row): the
// integers where round_q8_at puts them and each group's scale times the sum of each 16.  Non-finite groups (where
// ops::round_q8 zeros the scale while kernels keep m / 127) and subnormal edge groups are held to blocks_stage's bytes
// (test_rmsnorm_q8_split).
inline Q8Rows reference_round_q8(const Vec& values, int K) {
  Q8Rows out;
  out.q.resize(values.size());
  out.d.resize(values.size() / 32);
  out.sums.resize(values.size() / 16);
  std::vector<int8_t> row(static_cast<size_t>(K));
  for (size_t base = 0; base < values.size(); base += K) {
    ops::round_q8(values.data() + base, K, row.data(), out.d.data() + base / 32);
    // Within each span of up to 32 groups, all first halves precede all second halves.
    for (int first = 0; first < K / 32; first += 32) {
      const int groups = std::min(32, K / 32 - first);
      for (int half = 0; half < 2; ++half) {
        for (int g = 0; g < groups; ++g) {
          const int group = first + g;
          const int8_t* src = row.data() + 32 * group + 16 * half;
          std::copy_n(src, 16, out.q.data() + base + first * 32 + (half * groups + g) * 16);
          int sum = 0;
          for (int i = 0; i < 16; ++i) sum += src[i];
          out.sums[base / 16 + group * 2 + half] = out.d[base / 32 + group] * float(sum);
        }
      }
    }
  }
  return out;
}

// A request's sampling as the device holds it (DevGen; op_test_sampling.cu).
DevGen* gen_params(float T, float top_p, int top_k, uint64_t seed, bool mask = false);

inline DevParams* params(int position, int round = 0) {
  DevParams p{};
  p.position = position;
  p.round = round;
  DevParams* d = dev<DevParams>(1);
  CK(cudaMemcpy(d, &p, sizeof(p), cudaMemcpyHostToDevice));
  return d;
}

// `bytes` of device memory copied to page-locked host memory the device reads in place (a copy in host memory's home).
template <class T>
T* host_mapped(const T* src, size_t n) {
  void* h = nullptr;
  CK(cudaHostAlloc(&h, n * sizeof(T), cudaHostAllocMapped));
  CK(cudaMemcpy(h, src, n * sizeof(T), cudaMemcpyDeviceToHost));
  return static_cast<T*>(h);
}

// A copy read in `n` chunks of the scan's `splits` (StrataChunks), as the runtime's copy ring reads a copy in host
// memory: chunk c holds the keys its splits read for rows at positions [position, position + rows) (whole 32-key
// tiles), a buffer of its own addressed by position, copied there from the whole copy `src` (on the device) on `st`
// before its scan.  `cap`: the copy's positions; `words`: its 32-bit words a position and KV head.
inline StrataChunks chunked_copy(const KvRef& src, int nkv, int cap, int words, int position, int rows, int splits,
                                 int n, cudaStream_t st) {
  StrataChunks ch;
  ch.n = n;
  const size_t group = size_t(nkv) * 16 * size_t(words) * sizeof(uint32_t), grid = size_t(nkv) * sizeof(__half2);
  struct Chunk {
    int lo = 0, hi = 0;
    StrataChunks::View v;
  };
  auto chunks = std::make_shared<std::vector<Chunk>>(size_t(n));
  for (int c = 0; c < n; ++c) {
    const int s0 = c * splits / n, s1 = (c + 1) * splits / n;
    int lo = INT_MAX, hi = 0;
    for (int r = 0; r < rows; ++r) {
      int a = 0, b = 0, x = 0, y = 0;
      attn_split_range(position + r + 1, s0, splits, &a, &b);
      attn_split_range(position + r + 1, s1 - 1, splits, &x, &y);
      lo = std::min(lo, a);
      hi = std::max(hi, y);
    }
    lo = lo / 32 * 32;
    hi = std::max(hi, lo);
    const int top = std::min((hi + 31) / 32 * 32, strata_positions(cap));
    const size_t codes = size_t(std::max(32, top - lo) / 16) * group, grids = size_t(std::max(32, hi - lo)) * grid;
    uint8_t* at = dev<uint8_t>(2 * codes + 2 * grids);
    auto back = [](uint8_t* p, size_t off) { return reinterpret_cast<uintptr_t>(p) - off; };
    const size_t code_off = size_t(lo / 16) * group, grid_off = size_t(lo) * grid;
    Chunk& k = (*chunks)[size_t(c)];
    k.lo = lo;
    k.hi = hi;
    k.v.kq = reinterpret_cast<uint32_t*>(back(at, code_off));
    k.v.vq = reinterpret_cast<uint32_t*>(back(at + codes, code_off));
    k.v.kqs = reinterpret_cast<__half2*>(back(at + 2 * codes, grid_off));
    k.v.vqs = reinterpret_cast<__half2*>(back(at + 2 * codes + grids, grid_off));
    ch.split[c] = s0;
    ch.view[c] = k.v;
    ch.lo[c] = hi > lo ? lo : INT_MAX;
  }
  ch.split[n] = splits;
  ch.before = [=](int c) {
    const Chunk& k = (*chunks)[size_t(c)];
    if (k.hi <= k.lo) return;
    const int top = std::min((k.hi + 31) / 32 * 32, strata_positions(cap));
    const size_t code_off = size_t(k.lo / 16) * group, codes = size_t((top - k.lo) / 16) * group;
    const size_t grid_off = size_t(k.lo) * grid, grids = size_t(k.hi - k.lo) * grid;
    auto copy = [&](const void* from, void* to, size_t off, size_t bytes) {
      CK(cudaMemcpyAsync(static_cast<uint8_t*>(to) + off, static_cast<const uint8_t*>(from) + off, bytes,
                         cudaMemcpyDeviceToDevice, st));
    };
    copy(src.kq, k.v.kq, code_off, codes);
    copy(src.vq, k.v.vq, code_off, codes);
    copy(src.kqs, k.v.kqs, grid_off, grids);
    copy(src.vqs, k.v.vqs, grid_off, grids);
  };
  ch.after = [](int) {};
  return ch;
}

inline flyx_tensor_view view_of(const Vec& w, std::vector<uint16_t>* store, int N, int K) {
  store->resize(w.size());
  for (size_t i = 0; i < w.size(); ++i) (*store)[i] = to_bf16(w[i]);
  flyx_tensor_view t{};
  t.dtype = FLYX_DT_BF16;
  t.ndim = 2;
  t.shape[0] = N;
  t.shape[1] = K;
  t.data = store->data();
  return t;
}

void test_gemm();
void test_gemm_round();
void test_gemm_fold();
void test_gemm_draft_tables();
void test_gemm_tables_compiled();
void test_gemm_tuning_auto();
void test_scratch_counters();
void test_rmsnorm();
void test_round_rows_bf16();
void test_blocks();
void test_blocks_round_stacks();
void test_blocks_round_glu();
void test_blocks_round_side();
void test_attention(int hd, int rot, int nh, int nkv, int rows, int ctx, bool causal, double theta, int window = 0,
                    bool qk_norm = true);
void test_attention_fp8(int hd, int rot, int nh, int nkv, int rows, int ctx, double theta, bool qk_norm = true);
void test_attention_tree(int hd, int nh, int nkv, int ctx);
void test_attention_seqs(int hd, int rot, int nh, int nkv, bool fp8);
void test_attention_seqs_window(int hd, int nh, int nkv);
void test_attention_gqa32();
void test_kv16_saturation();
void test_strata(int hd, int nh, int nkv, int rows, int ctx, int bits, bool fp8);
void test_strata_cta2_rows(int hd, int nh, int nkv, int ctx);
void test_pageable_kv_ops();
void test_ring_publish();
void test_quantize_nvfp4();
void test_hc();
void test_sparse_index();
void test_sparse_index_wide(bool fp8, bool rotary, bool yarn = false);
void test_sparse_index_indirection();
void test_sparse_index_prefill_tc();
void test_sparse_index_rollback_and_prec();
void test_qsa_cache(bool fp8, bool overflow);
void test_qsa_store_bits();
void test_qsa_fetch_probe();
void test_ple();
void test_gdn(const GdnDims d, const int rows, const double tol);
void test_gdn_seqs(const GdnDims d);
void test_gdn_fold_first(const GdnDims d);
void test_gdn_chunk(const GdnDims d, const int rows, const int pos0, const double tol);
void test_gemm_glu(int M, int I, int K);
void test_gemm_tc_units();
void test_gemm_w4a4(int M, int N, int K);
void test_head_cert(int V, int K);
void test_head_cert_input_rounding();
void test_head_cert_sampled(int V, int K);
void test_head_cert_ties();
void test_gemm_fp8(int N, int K);
void test_gemm_w12(int N, int K);
void test_draft_pick(int V, int K, bool plant, bool pick = true);
void test_draft_pick_rough(int V, int K);
void test_draft_pick_blocks();
void test_quantize_q8_0();
void test_fused_producers();
void test_lora();
void test_lora_kernels();
void test_grouped_conv();
void test_fp4();
void test_hybrid_gate_up();  // op_test_hybrid.cu
void test_penalize();
void test_wide_rows_choice();
void test_sample();
void test_sample_topk();
void test_sample_seqs();
void test_select();
void test_draft_seqs();
void test_stop_decide();
void test_dv();
void test_dspine();
void test_dv_selector_tables(int vocab, int hidden, int rank);
void test_canvas_input(int slots, int hidden);
void test_canvas_stats(int slots, int vocab, int hidden, int rank);
void test_dv_slide(int slots, int hidden, int rank);
void test_dv_selector_table(int depths, int rank, int vocab);
void test_dv_trees();
void test_canvas_attention(int hd, int nh, int nkv, int start, int N, bool causal, bool fp8, double theta);
void test_layernorm();
void test_add_bias();
void test_vact();
void test_gemm_f32();
void test_vision_pos_embed();
void test_vision_rope_2d();
void test_vision_attention();
void test_vision_avg_pool();
void test_embed_scatter();
void test_mrope();
void test_inkling2_softcap();
void test_inkling2_attn_res();
void test_inkling2_loop_ctrl();
void test_inkling2_loop_control();
void test_inkling2_linear_f32();
void test_inkling2_shortconv();
void test_inkling2_sublayer_fusion();
void test_inkling2_rel_prep_kv_sc();
void test_inkling2_rel_attn();
void test_inkling2_rel_strata();
void test_inkling2_moe();
void test_moe_prompt_fast();
void test_moe_separate_gate_up();  // op_test_separate.cu
void test_dspark();

}  // namespace flyx::optest
