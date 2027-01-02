// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// gpt-oss's pieces against the float64 reference: its experts (gate | up apart in the file, MXFP4, each expert's
// biases, the clamped activation: fused in the gate | up GEMM, or moe_act_rows after it; the down biases in moe_down)
// at its shapes and the tiny model's,
// and its attention (a learned sink a head; a sliding window over a ring of slots; 8 query heads of 64 dims a KV head;
// YaRN rotary factors in attn_prep).
#include <stdexcept>

#include "tests/backends/cuda/op_test.cuh"
#include "tests/backends/cuda/moe_calls.h"

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <thread>

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"
#include "ops/activation/ref.h"
#include "ops/attention/ref.h"
#include "ops/dtype/ggml.h"
#include "ops/moe/ref.h"
#include "ops/rope/ref.h"

namespace flyx::optest {
namespace {

constexpr int kRounds = 64, kPrefills = 8;  // attention()'s splits in a round and a prefill (backend.h)

// The experts' scratch (op_test.cuh's moe_scratch) as a gpt-oss session's is.
MoeScratch gpt_oss_scratch(int R, int top_k, int E, int H, int I) {
  MoeScratch msc = moe_scratch(R, top_k, E, H, I);
  msc.mxfp4_passes = true;  // every MoE layer gpt-oss's (RowNeeds::moe_mxfp4): its passes' pass kernels (state.cpp)
  return msc;
}

// How the experts take their inputs: binary16 pairs (the format's own), 8 bits (FLYX_ACT_Q8), bf16 (FLYX_ACT_BF16),
// MXFP8 (FLYX_ACT_MXFP8), or MXFP8 in passes of more than FLYX_MAX_ROWS rows and 8 bits in the others
// (FLYX_ACT_MXFP8_Q8).
enum class In { a16h, q8, bf16, mxfp8, mxfp8_q8 };
const char* in_name(In in) {
  return in == In::q8 ? " q8" : in == In::bf16 ? " bf16" : in == In::mxfp8 ? " mxfp8"
         : in == In::mxfp8_q8 ? " mxfp8/q8" : " a16h";
}
void round_in(In in, double* row, int K) {
  if (in == In::q8) round_q8_row(row, K);
  else if (in == In::bf16) for (int i = 0; i < K; ++i) row[i] = ops::round_bf16(row[i]);
  else if (in == In::mxfp8) ops::round_mxfp8(row, K);
  else ops::round_a16h(row, K);
}

// E MXFP4 experts [N][K] from the file's blocks raw, taking inputs as `in` says, in the planes the loader makes
// (WeightLoader::expert_mat, ExpertLayout): the codes, tightly packed E8M0 for Q8 or bf16 inputs
// and padded E8M0 for MXFP8 inputs.  So a kernel that read a plane the loader leaves out
// would read address 0.
ExpertMat expert_mat(int E, int N, int K, const std::vector<uint8_t>& raw, In in) {
  const bool e8 = in == In::mxfp8 || in == In::mxfp8_q8, scales = in != In::mxfp8;
  const size_t rows = size_t(E) * N, units = size_t(K / 32), pitch = size_t(mxfp4_e8_pitch(K));
  const size_t file_row = units * size_t(flyx_block_bytes(FLYX_DT_GGML_MXFP4));
  std::vector<uint8_t> payload(rows * units * 16), ex(e8 ? rows * pitch : 0, 0);
  std::vector<uint8_t> sc(scales ? rows * units : 0);
  expert_blocks_pack(FLYX_DT_GGML_MXFP4, raw.data(), rows * units, payload.data(), scales ? sc.data() : nullptr);
  for (size_t r = 0; e8 && r < rows; ++r) blocks_e8m0(raw.data() + r * file_row, units, ex.data() + r * pitch);
  ExpertMat W{};
  W.n_experts = E;
  W.N = N;
  W.blk = BlockMat{up_plane(payload), reinterpret_cast<const uint16_t*>(up_plane(sc)), FLYX_DT_GGML_MXFP4, int(rows)};
  W.blk.e8 = up_plane(ex);
  W.blk.q8 = in == In::q8 || in == In::mxfp8_q8;
  W.blk.bf16 = in == In::bf16;
  W.blk.mxfp8 = in == In::mxfp8;
  W.blk.mxfp8_q8 = in == In::mxfp8_q8;
  return W;
}
void free_experts(const ExpertMat& W) {
  for (const void* p : {static_cast<const void*>(W.blk.data), static_cast<const void*>(W.blk.scales),
                        static_cast<const void*>(W.blk.e8)})
    CK(cudaFree(const_cast<void*>(p)));
}

// Rows an expert for moe_case's counted routings and q8_pass_case: experts 0..3 take 5, 45, 87 and 127 (and, with four
// experts, 128 more each in turn for the pairs left), the others share the rest; R or fewer each (a row picks an expert
// once).  So at each task size the last tasks of experts 0..3 reach a quarter, a half, three quarters and all of their
// n8 tiles (32 rows a task: 5, 13, 23 and 31 rows; 64: 5, 23, 45 and 63; 128: 5, 45, 87 and 127), rows past them in
// their last n8 tile.
std::vector<int> q8_pass_counts(int E, int top_k, int R) {
  std::vector<int> n(static_cast<size_t>(E), 0);
  const int lead[4] = {5, 45, 87, 127};
  int left = R * top_k;
  for (int e = 0; e < 4; ++e) left -= (n[size_t(e)] = lead[e]);
  if (E == 4) {
    for (int e = 0; left >= 128; e = (e + 1) % 4) n[size_t(e)] += 128, left -= 128;
  } else {
    for (int e = 4; e < E; ++e) n[size_t(e)] = left / (E - 4) + (e - 4 < left % (E - 4));
    left = 0;
  }
  if (left || *std::max_element(n.begin(), n.end()) > R) {
    std::printf("  FAIL q8_pass_counts: no such routing for E %d k %d R %d\n", E, top_k, R);
    std::exit(1);
  }
  return n;
}

// Whether the test scratch holds a pass's n values in 8 bits (abuf_cap: its rows times its widest K); else a skip line
// for the check `what`.
bool scratch_holds(size_t n, const std::string& what) {
  if (TL.scratch->abuf_cap >= n) return true;
  std::printf("  skip %s: the test scratch holds %zu values, not %zu\n", what.c_str(), TL.scratch->abuf_cap, n);
  return false;
}

// The experts at (E, top_k, H, I), R rows, MXFP4 with inputs as `in` says; counted: q8_pass_counts' rows an expert, so
// that each task size's last tasks hold every count of their n8 tiles (the pass kernels' instances by the tiles a task
// fills), else the router's choices of random logits.
void moe_case(int E, int top_k, int H, int I, int R, In in, bool counted = false) {
  const float alpha = 1.702f, limit = 7.f;
  // the rounding this pass's rows take
  const In pass_in = in != In::mxfp8_q8 ? in : R > FLYX_MAX_ROWS ? In::mxfp8 : In::q8;
  if (counted) seed("gpt_oss_moe_counted", E, top_k, H, I, R, int(in));
  else seed("gpt_oss_moe", E, top_k, H, I, R, int(in));
  const BlockType& bt = block_type(FLYX_DT_GGML_MXFP4);
  const size_t blk_bytes = size_t(flyx_block_bytes(FLYX_DT_GGML_MXFP4));
  const std::vector<uint8_t> raw_gu = random_blocks(bt, size_t(E) * 2 * I * (H / 32));
  ExpertMat w_gu = expert_mat(E, 2 * I, H, raw_gu, in);  // an expert's gate rows, then its up rows
  const std::vector<uint8_t> raw_dn = random_blocks(bt, size_t(E) * H * (I / 32));
  ExpertMat w_dn = expert_mat(E, H, I, raw_dn, in);
  // MXFP4's random blocks hold values of up to 6 times a scale of up to 2^something: inputs small enough that the
  // activation's clamp both bites and does not.
  const Vec x = randv(size_t(R) * H, 0.02);
  const Vec gu_b = randv(size_t(E) * 2 * I, 1.0), dn_b = randv(size_t(E) * H, 1.0);
  const Vec logits = randv(size_t(R) * E, 1.0);
  std::vector<int> eidx(size_t(R) * top_k);
  Vec ew(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, false, true, 0.0, 1.0, &eidx[size_t(r) * top_k],
                   &ew[size_t(r) * top_k]);
  if (counted) {  // expert 0's rows the first slot of rows 0.., then expert 1's, and so on (the weights the router's)
    const std::vector<int> counts = q8_pass_counts(E, top_k, R);
    std::vector<int> seq;
    for (int e = 0; e < E; ++e) seq.insert(seq.end(), size_t(counts[size_t(e)]), e);
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < top_k; ++k) eidx[size_t(r) * top_k + k] = seq[size_t(k) * R + r];
  }

  // Group routed (r, k) pairs by expert e so the float64 reference decodes only active experts on demand (avoiding
  // multi-GiB full-bank double allocations for E=32, H=I=2880) and executes independent experts in parallel.
  std::vector<std::vector<std::pair<int, int>>> by_e(static_cast<size_t>(E));
  for (int r = 0; r < R; ++r)
    for (int k = 0; k < top_k; ++k) by_e[size_t(eidx[size_t(r) * top_k + k])].push_back({r, k});
  std::vector<int> active_experts;
  active_experts.reserve(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e)
    if (!by_e[size_t(e)].empty()) active_experts.push_back(e);

  auto run_experts = [&](auto&& fn) {
    const size_t work = size_t(R) * size_t(top_k) * size_t(H) * size_t(I);
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned n_threads =
        (work >= 4000000ull && active_experts.size() > 1) ? std::min<unsigned>(hw, unsigned(active_experts.size())) : 1u;
    if (n_threads <= 1u) {
      fn(0u, 1u);
      return;
    }
    std::atomic<size_t> next_idx{0};
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) {
      pool.emplace_back([&] {
        for (;;) {
          const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
          if (idx >= active_experts.size()) break;
          fn(idx, 0u);
        }
      });
    }
    for (auto& th : pool) th.join();
  };

  // The reference takes what the kernels take (the float32 rows and biases) and rounds it as they round it: the
  // activations from the rows; the output from the activations the gate|up GEMM gave (checked against these), so that
  // its tolerance covers the order of its sums alone, not a value at a rounding step's tie in float32 and off it in
  // float64.
  auto f32 = [](double v) { return double(float(v)); };
  Vec xr_all(size_t(R) * H);
  for (int r = 0; r < R; ++r) {
    double* xr = xr_all.data() + size_t(r) * H;
    for (int c = 0; c < H; ++c) xr[c] = f32(x[size_t(r) * H + c]);
    round_in(pass_in, xr, H);
  }
  Vec want_act(size_t(R) * top_k * I);
  {
    const size_t gu_elems = size_t(2) * I * H;
    const size_t gu_raw_stride = size_t(2) * I * (H / 32) * blk_bytes;
    auto do_gu = [&](size_t idx, unsigned single_mode) {
      Vec w_e(gu_elems), g(size_t(2) * I);
      const size_t begin = single_mode ? 0u : idx;
      const size_t end = single_mode ? active_experts.size() : idx + 1u;
      for (size_t ai = begin; ai < end; ++ai) {
        const int e = active_experts[ai];
        const uint8_t* raw_e = raw_gu.data() + size_t(e) * gu_raw_stride;
        for (size_t i = 0; i < gu_elems; ++i) w_e[i] = ops::ggml::value(FLYX_DT_GGML_MXFP4, raw_e, i);
        for (const auto& [r, k] : by_e[size_t(e)]) {
          ops::linear_expert_f64(xr_all.data() + size_t(r) * H, H, w_e.data(), 0, 2 * I, g.data());
          for (int i = 0; i < I; ++i)
            want_act[size_t(r * top_k + k) * I + i] =
                ops::swiglu_oai(g[size_t(i)] + f32(gu_b[size_t(e) * 2 * I + i]),
                                g[size_t(I + i)] + f32(gu_b[size_t(e) * 2 * I + I + i]), alpha, limit);
        }
      }
    };
    run_experts(do_gu);
  }

  float* d_x = up(x);
  float* d_gub = up(gu_b);
  float* d_dnb = up(dn_b);
  float* d_ew = up(ew);
  int* d_eidx = dev<int>(eidx.size());
  CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* d_gu = dev<float>(size_t(R) * top_k * 2 * I);
  float* d_act = dev<float>(size_t(R) * top_k * I);
  float* d_fused = dev<float>(size_t(R) * top_k * I);
  float* d_y = dev<float>(size_t(R) * H);
  MoeScratch msc = gpt_oss_scratch(R, top_k, E, H, I);
  const MoeAct act{FLYX_MOE_SWIGLU_OAI, alpha, limit, d_gub};
  moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, false, d_gu, 2 * I, &msc, TL);
  moe_act_rows(d_gu, 2 * I, I, act, d_eidx, d_act, I, R * top_k, 0);
  const int grouped = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_fused, I, &msc, TL);
  moe_down(d_fused, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y, H, false, &msc, TL,
           [&](MoeDown& p) { p.grouped = grouped; p.bias = d_dnb; });
  const std::string tag = "E " + std::to_string(E) + " k " + std::to_string(top_k) + " H " + std::to_string(H) +
                          " I " + std::to_string(I) + " R " + std::to_string(R) + in_name(in) +
                          (counted ? " counted" : "");
  const Vec unfused = down(d_act, want_act.size()), fused = down(d_fused, want_act.size());
  expect("gpt-oss experts' activation " + tag, unfused, want_act, 5e-5);
  expect("gpt-oss experts' activation fused in the GEMM, as moe_act_rows' " + tag, fused, unfused, 0.0);
  Vec want_y(size_t(R) * H, 0.0);
  {
    const size_t dn_elems = size_t(H) * I;
    const size_t dn_raw_stride = size_t(H) * (I / 32) * blk_bytes;
    Vec pair_y(size_t(R) * top_k * H);
    auto do_dn = [&](size_t idx, unsigned single_mode) {
      Vec w_e(dn_elems), a(static_cast<size_t>(I)), y(static_cast<size_t>(H));
      const size_t begin = single_mode ? 0u : idx;
      const size_t end = single_mode ? active_experts.size() : idx + 1u;
      for (size_t ai = begin; ai < end; ++ai) {
        const int e = active_experts[ai];
        const uint8_t* raw_e = raw_dn.data() + size_t(e) * dn_raw_stride;
        for (size_t i = 0; i < dn_elems; ++i) w_e[i] = ops::ggml::value(FLYX_DT_GGML_MXFP4, raw_e, i);
        for (const auto& [r, k] : by_e[size_t(e)]) {
          const size_t pk = size_t(r * top_k + k);
          std::copy(fused.begin() + ptrdiff_t(pk * I), fused.begin() + ptrdiff_t((pk + 1) * I), a.begin());
          round_in(pass_in, a.data(), I);
          ops::linear_expert_f64(a.data(), I, w_e.data(), 0, H, y.data());
          const double wgt = f32(ew[pk]);
          double* dst = pair_y.data() + pk * H;
          for (int c = 0; c < H; ++c) dst[c] = wgt * (y[size_t(c)] + f32(dn_b[size_t(e) * H + c]));
        }
      }
    };
    run_experts(do_dn);
    // Accumulate across k in exact 0..top_k-1 order for bit-identical float64 sums.
    for (int r = 0; r < R; ++r)
      for (int k = 0; k < top_k; ++k) {
        const double* src = pair_y.data() + size_t(r * top_k + k) * H;
        for (int c = 0; c < H; ++c) want_y[size_t(r) * H + c] += src[c];
      }
  }
  expect("gpt-oss experts' output " + tag, down(d_y, want_y.size()), want_y, 5e-5);
  // The next block's norm in moe_down (a pass's in the weighted sum's launch: moe_weighted_sum_norm): the rows, and
  // the norm's 8-bit rows, of moe_down and rmsnorm_split after it.  The pass kernels' down rows that moe_down leaves
  // in its scratch (msc.down_buf, all R rows a chunk) through moe_weighted_sum_norm itself, all at once and as two
  // chunks (the second from r0 > 0, its 8-bit rows where the pass's go): the same bits.
  if (R > FLYX_MAX_ROWS && scratch_holds(size_t(R) * H, "the next norm's 8-bit rows " + tag)) {
    Vec nw = randv(size_t(H), 0.2);
    for (double& v : nw) v += 1.0;
    float* d_nw = up(nw);
    const Vec x0 = randv(size_t(R) * H, 1.0);
    float *d_x1 = up(x0), *d_x2 = up(x0);
    const NextNorm then{d_nw, 0.f, 1e-5f};
    moe_down(d_fused, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_x1, H, true, &msc, TL,
             [&](MoeDown& p) { p.bias = d_dnb; p.then = then; });
    const Q8Rows one = q8_rows(R, H);
    moe_down(d_fused, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_x2, H, true, &msc, TL,
             [&](MoeDown& p) { p.bias = d_dnb; });
    rmsnorm_split(d_x2, H, d_nw, 0.f, 1e-5f, R, H, TL, true);
    const Vec x2 = down(d_x2, x0.size());
    expect("gpt-oss experts' output with the next norm, as without it " + tag, down(d_x1, x0.size()), x2, 0.0);
    const Q8Rows split8 = q8_rows(R, H);
    const bool same8 = split8 == one;
    std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", ("the next norm in 8 bits: rmsnorm_split's " + tag).c_str());
    g_fail += !same8;
    if (in != In::a16h) {
      const int c = R / 3 + 1;  // the second chunk's first row
      float *d_x3 = up(x0), *d_x4 = up(x0);
      moe_weighted_sum_norm(msc.down_buf, d_ew, top_k, H, d_x3, H, true, d_eidx, d_dnb, then, R, 0, R, TL);
      const bool all8 = down(d_x3, x0.size()) == x2 && q8_rows(R, H) == split8;
      moe_weighted_sum_norm(msc.down_buf, d_ew, top_k, H, d_x4, H, true, d_eidx, d_dnb, then, c, 0, R, TL);
      moe_weighted_sum_norm(msc.down_buf + size_t(c) * top_k * H, d_ew + size_t(c) * top_k, top_k, H,
                            d_x4 + size_t(c) * H, H, true, d_eidx + size_t(c) * top_k, d_dnb, then, R - c, c, R, TL);
      const bool two8 = down(d_x4, x0.size()) == x2 && q8_rows(R, H) == split8;
      std::printf("  %-4s %-48s\n", all8 && two8 ? "ok" : "FAIL",
                  ("moe_weighted_sum_norm itself, at once" + std::string(all8 ? "" : " (differs)") + " and from row " +
                   std::to_string(c) + (two8 ? "" : " (differs)") + ": the rows and 8-bit rows above " + tag)
                      .c_str());
      g_fail += !(all8 && two8);
      for (float* q : {d_x3, d_x4}) CK(cudaFree(q));
    }
    for (float* q : {d_nw, d_x1, d_x2}) CK(cudaFree(q));
  }
  // The activations staged for the down GEMM by the gate|up GEMM (a pass's: bf16, or MXFP8 and 8 bits with their
  // scales) give the bits staging them gives; the float32 activations they stand in for NaN, never read.
  const bool staged16 = moe_mxfp4_bf16_act_staged(w_gu, R, TL), staged8 = moe_mxfp4_act8_staged(w_gu, R, TL, &msc);
  if (staged16 || staged8) {
    // values and scales (at most 1 1/8 bytes a value), and past them the bytes the MXFP8 down pass's scale words reach
    const size_t as_bytes = size_t(R) * top_k * I * 2 + 64;
    uint8_t* d_as = dev<uint8_t>(as_bytes);
    float* d_nan = dev<float>(size_t(R) * top_k * I);
    float* d_ys = dev<float>(size_t(R) * H);
    CK(cudaMemset(d_nan, 0xFF, size_t(R) * top_k * I * sizeof(float)));
    bf16* a16 = staged16 ? reinterpret_cast<bf16*>(d_as) : nullptr;
    const MoeQ8Out a8 = moe_act8_in(staged8 ? d_as : nullptr, R * top_k, I);
    const int gs = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_nan, I, &msc, TL,
                               [&](MoeGateUp& p) { p.out16 = a16; p.out_q8 = a8; });
    moe_down(d_nan, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_ys, H, false, &msc, TL,
             [&](MoeDown& p) { p.act16 = a16; p.act_q8 = a8; p.grouped = gs; p.bias = d_dnb; });
    expect("gpt-oss experts' output, activations staged by the gate|up GEMM, " + tag, down(d_ys, want_y.size()),
           down(d_y, want_y.size()), 0.0);
    // ... a pass in chunks of the scratch's rows (128 of 300 and more), the staging over bytes 0xAA: each chunk's
    // values and scales where moe_down reads them, the same bits
    if (R >= 300) {
      const int whole = msc.chunk_rows;
      msc.chunk_rows = 128;
      CK(cudaMemset(d_as, 0xAA, as_bytes));
      moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_nan, I, &msc, TL,
                  [&](MoeGateUp& p) { p.out16 = a16; p.out_q8 = a8; });
      moe_down(d_nan, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_ys, H, false, &msc, TL,
               [&](MoeDown& p) { p.act16 = a16; p.act_q8 = a8; p.bias = d_dnb; });
      expect("gpt-oss experts' output, activations staged in chunks of 128 rows, " + tag, down(d_ys, want_y.size()),
             down(d_y, want_y.size()), 0.0);
      // MXFP8 scales (a byte each) of chunks of 127 rows start off 4-byte words where top_k I / 32 is not a multiple
      // of 4: refused by both GEMMs before they launch anything
      const bool mxfp8 = in == In::mxfp8 || in == In::mxfp8_q8;
      if (staged8 && mxfp8 && size_t(127) * top_k * (I / 32) % 4) {
        msc.chunk_rows = 127;
        auto refused = [](auto&& call) {
          try {
            call();
          } catch (const std::logic_error& e) {
            return std::strstr(e.what(), "4-byte words") != nullptr;
          }
          return false;
        };
        const bool gu = refused([&] {
          moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_nan, I, &msc, TL,
                      [&](MoeGateUp& p) { p.out_q8 = a8; });
        });
        const bool dn = refused([&] {
          moe_down(d_nan, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_ys, H, false, &msc, TL,
                   [&](MoeDown& p) { p.act_q8 = a8; p.bias = d_dnb; });
        });
        const std::string what = "staged MXFP8 activations in chunks of 127 rows refused (scales off 4-byte words) ";
        std::printf("  %-4s %-48s\n", gu && dn ? "ok" : "FAIL", (what + tag).c_str());
        g_fail += !(gu && dn);
      }
      msc.chunk_rows = whole;
    }
    for (void* p : {static_cast<void*>(d_as), static_cast<void*>(d_nan), static_cast<void*>(d_ys)}) CK(cudaFree(p));
  }
  // The rows' bits: a round's (16 rows or fewer) each row's alone, in every mode.  A pass's (more rows): 8-bit, bf16 and
  // MXFP8 inputs take the pass kernels (one sum an output in K's order, every tile shape), so a pass's rows are those of
  // a pass of its first 17 rows (tiles of another shape where the rows an expert has differ); binary16 pairs (exact
  // inputs) each row's alone.
  const bool pass_kernels = R > FLYX_MAX_ROWS && in != In::a16h;
  const int R2 = pass_kernels ? FLYX_MAX_ROWS + 1 : 1;  // rows a call of the comparison
  if (R > 1) {
    float* d_act1 = dev<float>(size_t(R2) * top_k * I);
    float* d_y1 = dev<float>(size_t(R2) * H);
    const int n = pass_kernels ? R2 : R;
    Vec act1(size_t(n) * top_k * I), y1(size_t(n) * H);
    for (int r = 0; r < n; r += R2) {
      const int g1 = moe_gate_up(d_x + size_t(r) * H, H, w_gu, d_eidx + size_t(r) * top_k, R2, top_k, I, H, act, true,
                                 d_act1, I, &msc, TL);
      moe_down(d_act1, I, w_dn, d_eidx + size_t(r) * top_k, d_ew + size_t(r) * top_k, R2, top_k, H, I, d_y1, H, false,
               &msc, TL, [&](MoeDown& p) { p.grouped = g1; p.bias = d_dnb; });
      const Vec a1 = down(d_act1, size_t(R2) * top_k * I), o1 = down(d_y1, size_t(R2) * H);
      std::copy(a1.begin(), a1.end(), act1.begin() + ptrdiff_t(r) * top_k * I);
      std::copy(o1.begin(), o1.end(), y1.begin() + ptrdiff_t(r) * H);
    }
    const Vec y = down(d_y, want_y.size());
    const Vec fused_n(fused.begin(), fused.begin() + ptrdiff_t(act1.size()));
    const Vec y_n(y.begin(), y.begin() + ptrdiff_t(y1.size()));
    const std::string what = pass_kernels             ? "as a pass of its first 17 rows "
                             : R > FLYX_MAX_ROWS      ? "in one pass, as each row alone "
                                                      : "in a round, as each row alone ";
    expect("gpt-oss experts' activation " + what + tag, fused_n, act1, 0.0);
    expect("gpt-oss experts' output " + what + tag, y_n, y1, 0.0);
    CK(cudaFree(d_act1));
    CK(cudaFree(d_y1));
  }
  // A wide round (Launch::round_rows, 17..64 rows: lookup's `wide` rounds) takes a round's kernels and inputs: its
  // rows are each row's alone (R = 1), MXFP8 inputs or not.
  if (R > FLYX_MAX_ROWS && R <= FLYX_MAX_WIDE_ROWS) {
    Launch wide = TL;
    wide.round_rows = true;
    float* d_wa = dev<float>(size_t(R) * top_k * I);
    float* d_wy = dev<float>(size_t(R) * H);
    float* d_a1 = dev<float>(size_t(top_k) * I);
    float* d_y1 = dev<float>(size_t(H));
    const int gw = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_wa, I, &msc, wide);
    moe_down(d_wa, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_wy, H, false, &msc, wide,
             [&](MoeDown& p) { p.grouped = gw; p.bias = d_dnb; });
    Vec act1(size_t(R) * top_k * I), y1(size_t(R) * H);
    for (int r = 0; r < R; ++r) {
      const int g1 = moe_gate_up(d_x + size_t(r) * H, H, w_gu, d_eidx + size_t(r) * top_k, 1, top_k, I, H, act, true,
                                 d_a1, I, &msc, wide);
      moe_down(d_a1, I, w_dn, d_eidx + size_t(r) * top_k, d_ew + size_t(r) * top_k, 1, top_k, H, I, d_y1, H, false,
               &msc, wide, [&](MoeDown& p) { p.grouped = g1; p.bias = d_dnb; });
      const Vec a1 = down(d_a1, size_t(top_k) * I), o1 = down(d_y1, size_t(H));
      std::copy(a1.begin(), a1.end(), act1.begin() + ptrdiff_t(r) * top_k * I);
      std::copy(o1.begin(), o1.end(), y1.begin() + ptrdiff_t(r) * H);
    }
    expect("gpt-oss experts' activation in a wide round, as each row alone " + tag, down(d_wa, act1.size()), act1, 0.0);
    expect("gpt-oss experts' output in a wide round, as each row alone " + tag, down(d_wy, y1.size()), y1, 0.0);
    for (float* q : {d_wa, d_wy, d_a1, d_y1}) CK(cudaFree(q));
  }
  for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_gub), static_cast<void*>(d_dnb),
                  static_cast<void*>(d_ew), static_cast<void*>(d_eidx), static_cast<void*>(d_gu),
                  static_cast<void*>(d_act), static_cast<void*>(d_fused), static_cast<void*>(d_y)})
    CK(cudaFree(p));
  free_scratch(msc);
  free_experts(w_gu);
  free_experts(w_dn);
}

}  // namespace

ExpertMat nvfp4_experts(int E, int N, int K, Vec* f64) {
  std::vector<uint8_t> q(size_t(E) * N * (K / 2)), s(size_t(E) * N * (K / 16));
  std::vector<float> rs(static_cast<size_t>(E));
  f64->resize(size_t(E) * N * K);
  for (int e = 0; e < E; ++e) {
    bf16* d_w = up_bf16(randv(size_t(N) * K, 0.2));
    uint8_t* dq = dev<uint8_t>(size_t(N) * (K / 2));
    uint8_t* ds = dev<uint8_t>(size_t(N) * (K / 16));
    float* drs = dev<float>(size_t(N));
    quantize_nvfp4(d_w, N, K, dq, ds, drs, 0);
    CK(cudaDeviceSynchronize());
    uint8_t* hq = q.data() + size_t(e) * N * (K / 2);
    uint8_t* hs = s.data() + size_t(e) * N * (K / 16);
    CK(cuda_copy(hq, dq, size_t(N) * (K / 2), cudaMemcpyDeviceToHost));
    CK(cuda_copy(hs, ds, size_t(N) * (K / 16), cudaMemcpyDeviceToHost));
    CK(cuda_copy(&rs[size_t(e)], drs, sizeof(float), cudaMemcpyDeviceToHost));  // the matrix's scale, every row's
    rs[size_t(e)] *= 0.5f + 0.25f * float(e);
    flyx_tensor_view qv{}, sv{}, s2v{};
    qv.dtype = FLYX_DT_U8;
    qv.ndim = 2;
    qv.shape[0] = N;
    qv.shape[1] = K;
    qv.data = hq;
    sv.dtype = FLYX_DT_U8;
    sv.ndim = 2;
    sv.shape[0] = N;
    sv.shape[1] = K / 16;
    sv.data = hs;
    s2v.dtype = FLYX_DT_F32;
    s2v.ndim = 1;
    s2v.shape[0] = 1;
    s2v.data = &rs[size_t(e)];
    const Vec w = ops::dequant_nvfp4(&qv, &sv, &s2v);
    std::copy(w.begin(), w.end(), f64->begin() + ptrdiff_t(e) * N * K);
    for (void* p : {static_cast<void*>(d_w), static_cast<void*>(dq), static_cast<void*>(ds), static_cast<void*>(drs)})
      CK(cudaFree(p));
  }
  ExpertMat W{};
  W.n_experts = E;
  W.N = N;
  W.q = up_plane(q);
  W.s = up_plane(s);
  W.rs = up_plane(rs);
  return W;
}

namespace {

// gpt-oss's experts on NVFP4 planes (a GGML NVFP4 file's) at (E, top_k, H, I): each expert's gate|up and down biases
// and the clamped activation, in the NVFP4 kernels' instances of their own.  On the tensor cores (bf16 inputs, option
// moe_nvfp4=1) and, where sm_120a's FP4 tensor cores run, with NVFP4 inputs in a pass (option moe_nvfp4=2; down of
// K % 64 == 0, and a fused gate|up of K % 128 == 0, another taking bf16 inputs): a round's row, a round of 5 rows and a
// pass of 37, each against float64 with its inputs' rounding, and the activation fused in the gate|up GEMM
// moe_act_rows' bits after it.  The tensor cores' rows also each row's alone.  Without a scratch: the
// gate|up GEMM as with one, the down GEMM refused.
void nvfp4_case(int E, int top_k, int H, int I) {
  const float alpha = 1.702f, limit = 7.f;
  constexpr int kR = 37;  // the most rows a call below takes
  seed("gpt_oss_nvfp4", E, top_k, H, I);
  Vec gu, dn;
  const ExpertMat w_gu = nvfp4_experts(E, 2 * I, H, &gu), w_dn = nvfp4_experts(E, H, I, &dn);
  // gate values of a few times the clamp's limit (7): the clamp both bites and does not
  const Vec x = randv(size_t(kR) * H, 2.0);
  const Vec gu_b = randv(size_t(E) * 2 * I, 1.0), dn_b = randv(size_t(E) * H, 1.0);
  const Vec logits = randv(size_t(kR) * E, 1.0);
  std::vector<int> eidx(size_t(kR) * top_k);
  Vec ew(size_t(kR) * top_k);
  for (int r = 0; r < kR; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, false, true, 0.0, 1.0, &eidx[size_t(r) * top_k],
                   &ew[size_t(r) * top_k]);
  float* d_x = up(x);
  float* d_gub = up(gu_b);
  float* d_dnb = up(dn_b);
  float* d_ew = up(ew);
  int* d_eidx = dev<int>(eidx.size());
  CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* d_raw = dev<float>(size_t(kR) * top_k * 2 * I);
  float* d_act = dev<float>(size_t(kR) * top_k * I);
  float* d_fused = dev<float>(size_t(kR) * top_k * I);
  float* d_again = dev<float>(size_t(kR) * top_k * I);
  float* d_y = dev<float>(size_t(kR) * H);
  float* d_y2 = dev<float>(size_t(kR) * H);
  MoeScratch msc = gpt_oss_scratch(kR, top_k, E, H, I);
  msc.mxfp4_passes = false;
  const bool fp4_inputs = moe_w4a4_supported() && (H % 128 == 0 || I % 64 == 0);
  if (fp4_inputs) {
    msc.a4_bytes = std::max(moe_a4_fast_bytes(kR, H, kMoeA4Terms), moe_a4_fast_bytes(kR * top_k, I, kMoeA4Terms));
    msc.a4 = dev<uint8_t>(msc.a4_bytes);
  }
  const MoeAct act{FLYX_MOE_SWIGLU_OAI, alpha, limit, d_gub};
  KernelOptions mma_opts = opts(TL), a4_opts = opts(TL);
  mma_opts.moe_nvfp4 = 1;
  a4_opts.moe_nvfp4 = 2;
  auto f32 = [](double v) { return double(float(v)); };
  enum class Mode { tensor_cores, fp4_inputs };
  for (Mode mode : {Mode::tensor_cores, Mode::fp4_inputs}) {
    if (mode == Mode::fp4_inputs && !fp4_inputs) continue;
    Launch L = TL;
    L.opt = mode == Mode::fp4_inputs ? &a4_opts : &mma_opts;
    // a GEMM's inputs of K as the kernels take them: bf16 on the tensor cores, NVFP4's two terms in a pass of FP4
    // inputs (K % span == 0)
    auto rounded = [&](double* row, int K, int span) {
      if (mode == Mode::fp4_inputs && K % span == 0) {
        ops::round_nvfp4_terms(row, K, kMoeA4Terms);
        return;
      }
      for (int k = 0; k < K; ++k) row[k] = ops::round_bf16(row[k]);
    };
    const char* name = mode == Mode::tensor_cores ? "tensor cores" : "moe_nvfp4=2";
    for (int R : mode == Mode::fp4_inputs ? std::vector<int>{kR} : std::vector<int>{1, 5, kR}) {
      const std::string tag = std::string(name) + " E " + std::to_string(E) + " k " + std::to_string(top_k) + " H " +
                              std::to_string(H) + " I " + std::to_string(I) + " R " + std::to_string(R);
      const size_t pairs = size_t(R) * top_k;
      Vec want_act(pairs * I);
      for (int r = 0; r < R; ++r) {
        Vec xr(static_cast<size_t>(H));
        for (int c = 0; c < H; ++c) xr[size_t(c)] = f32(x[size_t(r) * H + c]);
        rounded(xr.data(), H, 128);
        for (int k = 0; k < top_k; ++k) {
          const int e = eidx[size_t(r) * top_k + k];
          Vec g(size_t(2) * I);
          ops::linear_expert_f64(xr.data(), H, gu.data(), e, 2 * I, g.data());
          for (int i = 0; i < I; ++i)
            want_act[size_t(r * top_k + k) * I + i] =
                ops::swiglu_oai(g[size_t(i)] + f32(gu_b[size_t(e) * 2 * I + i]),
                                g[size_t(I + i)] + f32(gu_b[size_t(e) * 2 * I + I + i]), alpha, limit);
        }
      }
      moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, false, d_raw, 2 * I, &msc, L);
      moe_act_rows(d_raw, 2 * I, I, act, d_eidx, d_act, I, int(pairs), 0);
      const int grouped = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_fused, I, &msc, L);
      moe_down(d_fused, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y, H, false, &msc, L,
               [&](MoeDown& p) { p.grouped = grouped; p.bias = d_dnb; });
      const Vec unfused = down(d_act, pairs * I), fused = down(d_fused, pairs * I);
      expect("gpt-oss NVFP4 experts' activation " + tag, unfused, want_act, 1e-4);
      expect("gpt-oss NVFP4 experts' activation fused in the GEMM, as moe_act_rows' " + tag, fused, unfused, 0.0);
      Vec want_y(size_t(R) * H, 0.0);
      for (int r = 0; r < R; ++r)
        for (int k = 0; k < top_k; ++k) {
          const int e = eidx[size_t(r) * top_k + k];
          Vec a(fused.begin() + ptrdiff_t(r * top_k + k) * I, fused.begin() + ptrdiff_t(r * top_k + k + 1) * I);
          rounded(a.data(), I, 64);
          Vec y(static_cast<size_t>(H));
          ops::linear_expert_f64(a.data(), I, dn.data(), e, H, y.data());
          for (int c = 0; c < H; ++c)
            want_y[size_t(r) * H + c] += f32(ew[size_t(r) * top_k + k]) * (y[size_t(c)] + f32(dn_b[size_t(e) * H + c]));
        }
      const Vec y = down(d_y, want_y.size());
      expect("gpt-oss NVFP4 experts' output " + tag, y, want_y, 5e-5);
      if (mode == Mode::fp4_inputs) continue;
      // without a scratch: the gate|up GEMM a row at a time
      moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_again, I, nullptr, L);
      expect("gpt-oss NVFP4 experts' activation without a scratch " + tag, down(d_again, pairs * I), fused, 0.0);
      bool refused = false;
      try {
        moe_down(d_fused, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y2, H, false, nullptr, L,
                 [&](MoeDown& p) { p.bias = d_dnb; });
      } catch (const std::logic_error&) {
        refused = true;
      }
      std::printf("  %-4s gpt-oss NVFP4 experts' down GEMM refuses to run without a scratch %s\n",
                  refused ? "ok" : "FAIL", tag.c_str());
      g_fail += !refused;
      if (R == 1) continue;
      Vec act1(pairs * I), y1(size_t(R) * H);
      for (int r = 0; r < R; ++r) {
        const int g1 = moe_gate_up(d_x + size_t(r) * H, H, w_gu, d_eidx + size_t(r) * top_k, 1, top_k, I, H, act, true,
                                   d_again, I, &msc, L);
        moe_down(d_again, I, w_dn, d_eidx + size_t(r) * top_k, d_ew + size_t(r) * top_k, 1, top_k, H, I, d_y2, H, false,
                 &msc, L, [&](MoeDown& p) { p.grouped = g1; p.bias = d_dnb; });
        const Vec a1 = down(d_again, size_t(top_k) * I), o1 = down(d_y2, size_t(H));
        std::copy(a1.begin(), a1.end(), act1.begin() + ptrdiff_t(r) * top_k * I);
        std::copy(o1.begin(), o1.end(), y1.begin() + ptrdiff_t(r) * H);
      }
      expect("gpt-oss NVFP4 experts' activation, each row alone " + tag, act1, fused, 0.0);
      expect("gpt-oss NVFP4 experts' output, each row alone " + tag, y1, y, 0.0);
    }
  }
  for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_gub), static_cast<void*>(d_dnb),
                  static_cast<void*>(d_ew), static_cast<void*>(d_eidx), static_cast<void*>(d_raw),
                  static_cast<void*>(d_act), static_cast<void*>(d_fused), static_cast<void*>(d_again),
                  static_cast<void*>(d_y), static_cast<void*>(d_y2), static_cast<void*>(msc.a4)})
    CK(cudaFree(p));
  free_scratch(msc);
  for (const ExpertMat* W : {&w_gu, &w_dn})
    for (const void* p : {static_cast<const void*>(W->q), static_cast<const void*>(W->s),
                          static_cast<const void*>(W->rs)})
      CK(cudaFree(const_cast<void*>(p)));
}

// Whether two device arrays of n floats hold the same bits.
void expect_bits(const std::string& what, const float* a, const float* b, size_t n) {
  CK(cudaDeviceSynchronize());
  std::vector<float> x(n), y(n);
  CK(cuda_copy(x.data(), a, n * 4, cudaMemcpyDeviceToHost));
  CK(cuda_copy(y.data(), b, n * 4, cudaMemcpyDeviceToHost));
  size_t diff = 0;
  for (size_t i = 0; i < n; ++i) diff += std::memcmp(&x[i], &y[i], 4) != 0;
  std::printf("  %-4s %-48s %zu of %zu differ\n", diff ? "FAIL" : "ok", what.c_str(), diff, n);
  g_fail += diff != 0;
}

// A pass of R rows on the experts at (E, top_k, H, I) with MXFP8 inputs, on the tiles of `tile` rows its rows an expert
// take (moe_mxfp4_mxfp8_pass_rows): every output the bits of passes of 17 rows (the last of up to 33: the smallest
// tiles) over the same rows, the fused activation that of moe_act_rows on gate|up apart (its tiles of its own), and the
// down GEMM's output with its inputs staged by the gate|up GEMM that of staging them.  No float64 here:
// test_gpt_oss's smaller cases check the 17-row passes against it, and its cases at H = I = 576 the 64- and 128-row
// tiles over several spans.
void moe_tiles_case(int E, int top_k, int H, int I, int R, In in, int tile) {
  seed("gpt_oss_moe_tiles", E, top_k, H, I, R, int(in));
  const int picked = moe_mxfp4_mxfp8_pass_rows(R * top_k, E);
  std::printf("  %-4s %d rows of %d experts, %d an expert: tiles of %d rows (%d)\n", picked == tile ? "ok" : "FAIL", R,
              E, R * top_k / E, tile, picked);
  g_fail += picked != tile;
  const BlockType& bt = block_type(FLYX_DT_GGML_MXFP4);
  const ExpertMat w_gu = expert_mat(E, 2 * I, H, random_blocks(bt, size_t(E) * 2 * I * (H / 32)), in);
  const ExpertMat w_dn = expert_mat(E, H, I, random_blocks(bt, size_t(E) * H * (I / 32)), in);
  const Vec x = randv(size_t(R) * H, 0.02);
  const Vec gu_b = randv(size_t(E) * 2 * I, 1.0), dn_b = randv(size_t(E) * H, 1.0);
  const Vec logits = randv(size_t(R) * E, 1.0);
  std::vector<int> eidx(size_t(R) * top_k);
  Vec ew(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, false, true, 0.0, 1.0, &eidx[size_t(r) * top_k],
                   &ew[size_t(r) * top_k]);
  float *d_x = up(x), *d_gub = up(gu_b), *d_dnb = up(dn_b), *d_ew = up(ew);
  int* d_eidx = dev<int>(eidx.size());
  CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  const size_t n_act = size_t(R) * top_k * I, n_y = size_t(R) * H;
  float *d_act = dev<float>(n_act), *d_y = dev<float>(n_y), *d_act1 = dev<float>(n_act), *d_y1 = dev<float>(n_y);
  float *d_gu = dev<float>(size_t(R) * top_k * 2 * I), *d_act2 = dev<float>(n_act), *d_y2 = dev<float>(n_y);
  MoeScratch msc = gpt_oss_scratch(R, top_k, E, H, I);
  const MoeAct act{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.f, d_gub};
  const int grouped = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_act, I, &msc, TL);
  moe_down(d_act, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y, H, false, &msc, TL,
           [&](MoeDown& p) { p.grouped = grouped; p.bias = d_dnb; });
  const int R2 = FLYX_MAX_ROWS + 1;
  for (int r = 0; r < R;) {  // passes of 17 rows, the last of 17 to 33 (no round's rows)
    const int rc = R - r < 2 * R2 ? R - r : R2;
    float* a1 = d_act1 + size_t(r) * top_k * I;
    const int g1 = moe_gate_up(d_x + size_t(r) * H, H, w_gu, d_eidx + size_t(r) * top_k, rc, top_k, I, H, act, true,
                               a1, I, &msc, TL);
    moe_down(a1, I, w_dn, d_eidx + size_t(r) * top_k, d_ew + size_t(r) * top_k, rc, top_k, H, I, d_y1 + size_t(r) * H,
             H, false, &msc, TL, [&](MoeDown& p) { p.grouped = g1; p.bias = d_dnb; });
    r += rc;
  }
  moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, false, d_gu, 2 * I, &msc, TL);
  moe_act_rows(d_gu, 2 * I, I, act, d_eidx, d_act2, I, R * top_k, 0);
  const std::string tag = "E " + std::to_string(E) + " k " + std::to_string(top_k) + " H " + std::to_string(H) +
                          " I " + std::to_string(I) + " R " + std::to_string(R) + in_name(in) + ", tiles of " +
                          std::to_string(picked) + " rows";
  expect_bits("gpt-oss experts' activation as passes of 17 rows " + tag, d_act, d_act1, n_act);
  expect_bits("gpt-oss experts' output as passes of 17 rows " + tag, d_y, d_y1, n_y);
  expect_bits("gpt-oss experts' activation as moe_act_rows' " + tag, d_act, d_act2, n_act);
  if (moe_mxfp4_act8_staged(w_gu, R, TL, &msc)) {
    uint8_t* d_as = dev<uint8_t>(n_act * 2 + 64);  // values, scales, and the words the down pass reads past them
    CK(cudaMemset(d_act2, 0xFF, n_act * sizeof(float)));  // NaN: never read
    const MoeQ8Out a8 = moe_act8_in(d_as, R * top_k, I);
    const int gs = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_act2, I, &msc, TL,
                               [&](MoeGateUp& p) { p.out_q8 = a8; });
    moe_down(d_act2, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y2, H, false, &msc, TL,
             [&](MoeDown& p) { p.act_q8 = a8; p.grouped = gs; p.bias = d_dnb; });
    expect_bits("gpt-oss experts' output, activations staged by the gate|up GEMM, " + tag, d_y, d_y2, n_y);
    CK(cudaFree(d_as));
  }
  for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_gub), static_cast<void*>(d_dnb),
                  static_cast<void*>(d_ew), static_cast<void*>(d_eidx), static_cast<void*>(d_act),
                  static_cast<void*>(d_y), static_cast<void*>(d_act1), static_cast<void*>(d_y1),
                  static_cast<void*>(d_gu), static_cast<void*>(d_act2), static_cast<void*>(d_y2)})
    CK(cudaFree(p));
  free_scratch(msc);
  free_experts(w_gu);
  free_experts(w_dn);
}

// A paged layer's experts as its rounds read them (moe.cpp moe_layer's paged groups): groups of G experts, the
// first dev_groups in device memory and the others read in place from mapped host memory, through an
// ExpertGroupTable.  The grouped dp4a GEMMs read the experts' biases by the layer's expert ids (the gate|up ones in
// the activation, fused in the GEMM or by moe_act_rows after it; the down ones in the weighted sum), and give the
// bits of the unified GEMMs over the same experts in one matrix (numerics.md R), at 1, 4 and 16 rows.
void grouped_case(int E, int top_k, int H, int I, int G, int dev_groups) {
  seed("gpt_oss_grouped", E, top_k, H, I, G, dev_groups);
  const BlockType& bt = block_type(FLYX_DT_GGML_MXFP4);
  const ExpertMat w_gu = expert_mat(E, 2 * I, H, random_blocks(bt, size_t(E) * 2 * I * (H / 32)), In::q8);
  const ExpertMat w_dn = expert_mat(E, H, I, random_blocks(bt, size_t(E) * H * (I / 32)), In::q8);
  const int R = FLYX_MAX_ROWS;
  const Vec x = randv(size_t(R) * H, 0.02);
  const Vec gu_b = randv(size_t(E) * 2 * I, 1.0), dn_b = randv(size_t(E) * H, 1.0);
  const Vec logits = randv(size_t(R) * E, 1.0);
  std::vector<int> eidx(size_t(R) * top_k);
  Vec ew(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, false, true, 0.0, 1.0, &eidx[size_t(r) * top_k],
                   &ew[size_t(r) * top_k]);
  float *d_x = up(x), *d_gub = up(gu_b), *d_dnb = up(dn_b), *d_ew = up(ew);
  int* d_eidx = dev<int>(eidx.size());
  CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  // A group: each projection's codes, then its scales, G experts each (an expert's planes as the matrix holds them)
  const BlockLayout l = blocks_layout(FLYX_DT_GGML_MXFP4);
  const size_t gu_d = size_t(2 * I) * H / l.values * l.stride, gu_s = size_t(2 * I) * H / l.values;
  const size_t dn_d = size_t(H) * I / l.values * l.stride, dn_s = size_t(H) * I / l.values;
  auto align256 = [](size_t v) { return (v + 255) / 256 * 256; };
  const size_t gu_data = 0, gu_scales = align256(G * gu_d), dn_data = align256(gu_scales + G * gu_s);
  const size_t dn_scales = align256(dn_data + G * dn_d), group_bytes = align256(dn_scales + G * dn_s);
  const int n_groups = E / G;
  std::vector<uint8_t*> groups(size_t(n_groups), nullptr);
  std::vector<const uint8_t*> bases(size_t(n_groups), nullptr);
  for (int g = 0; g < n_groups; ++g) {
    const bool host = g >= dev_groups;
    uint8_t*& p = groups[size_t(g)];
    if (host) {
      CK(cudaHostAlloc(reinterpret_cast<void**>(&p), group_bytes, cudaHostAllocMapped));
      void* mapped = nullptr;
      CK(cudaHostGetDevicePointer(&mapped, p, 0));
      bases[size_t(g)] = static_cast<const uint8_t*>(mapped);
    } else {
      p = dev<uint8_t>(group_bytes);
      bases[size_t(g)] = p;
    }
    const cudaMemcpyKind kind = host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
    const size_t e0 = size_t(g) * G;
    auto put = [&](size_t at, const void* plane, size_t stride) {
      CK(cuda_copy(p + at, static_cast<const uint8_t*>(plane) + e0 * stride, G * stride, kind));
    };
    put(gu_data, w_gu.blk.data, gu_d);
    put(gu_scales, w_gu.blk.scales, gu_s);
    put(dn_data, w_dn.blk.data, dn_d);
    put(dn_scales, w_dn.blk.scales, dn_s);
  }
  const uint8_t** d_bases = dev<const uint8_t*>(size_t(n_groups));
  CK(cuda_copy(d_bases, bases.data(), size_t(n_groups) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
  const ExpertGroupTable gu_gt{d_bases, gu_data, gu_scales, 0, G, 0}, dn_gt{d_bases, dn_data, dn_scales, 0, G, 0};
  MoeScratch msc = gpt_oss_scratch(R, top_k, E, H, I);
  const MoeAct act{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.f, d_gub};
  for (int rows : {1, 4, 16}) {
    const size_t M = size_t(rows) * top_k;
    float *raw_ref = dev<float>(M * 2 * I), *raw_grp = dev<float>(M * 2 * I);
    float *act_ref = dev<float>(M * I), *act_grp = dev<float>(M * I), *act_ref2 = dev<float>(M * I),
          *act_grp2 = dev<float>(M * I);
    float *y_ref = dev<float>(size_t(rows) * H), *y_grp = dev<float>(size_t(rows) * H);
    moe_gate_up(d_x, H, w_gu, d_eidx, rows, top_k, I, H, act, false, raw_ref, 2 * I, &msc, TL);
    moe_gate_up(d_x, H, with_table(w_gu, gu_gt), d_eidx, rows, top_k, I, H, act, false, raw_grp, 2 * I, &msc, TL);
    moe_act_rows(raw_ref, 2 * I, I, act, d_eidx, act_ref2, I, int(M), 0);
    moe_act_rows(raw_grp, 2 * I, I, act, d_eidx, act_grp2, I, int(M), 0);
    const int g_ref = moe_gate_up(d_x, H, w_gu, d_eidx, rows, top_k, I, H, act, true, act_ref, I, &msc, TL);
    const int g_grp =
        moe_gate_up(d_x, H, with_table(w_gu, gu_gt), d_eidx, rows, top_k, I, H, act, true, act_grp, I, &msc, TL);
    moe_down(act_ref, I, w_dn, d_eidx, d_ew, rows, top_k, H, I, y_ref, H, false, &msc, TL,
             [&](MoeDown& p) { p.grouped = g_ref; p.bias = d_dnb; });
    moe_down(act_grp, I, with_table(w_dn, dn_gt), d_eidx, d_ew, rows, top_k, H, I, y_grp, H, false, &msc, TL,
             [&](MoeDown& p) { p.grouped = g_grp; p.bias = d_dnb; });
    const std::string tag = "E " + std::to_string(E) + " k " + std::to_string(top_k) + " H " + std::to_string(H) +
                            " I " + std::to_string(I) + " G " + std::to_string(G) + " R " + std::to_string(rows);
    expect_bits("grouped gate|up sums == unified " + tag, raw_grp, raw_ref, M * 2 * I);
    expect_bits("grouped activation after them == unified " + tag, act_grp2, act_ref2, M * I);
    expect_bits("grouped fused activation == unified " + tag, act_grp, act_ref, M * I);
    expect_bits("grouped output (down biases) == unified " + tag, y_grp, y_ref, size_t(rows) * H);
    for (void* q : {static_cast<void*>(raw_ref), static_cast<void*>(raw_grp), static_cast<void*>(act_ref),
                    static_cast<void*>(act_grp), static_cast<void*>(act_ref2), static_cast<void*>(act_grp2),
                    static_cast<void*>(y_ref), static_cast<void*>(y_grp)})
      CK(cudaFree(q));
  }
  for (int g = 0; g < n_groups; ++g) {
    if (g >= dev_groups) CK(cudaFreeHost(groups[size_t(g)]));
    else CK(cudaFree(groups[size_t(g)]));
  }
  for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_gub), static_cast<void*>(d_dnb),
                  static_cast<void*>(d_ew), static_cast<void*>(d_eidx), static_cast<void*>(d_bases)})
    CK(cudaFree(p));
  free_scratch(msc);
  free_experts(w_gu);
  free_experts(w_dn);
}

// One head's attention as the engine runs a round's rows: the rows at positions base .. base + R - 1 over a cache
// of keys [0, base + R) (window 0) or a ring of `ring` slots holding the last positions (window > 0), with sinks.
// split > 0: the same rows as two passes, rows [0, split) then the rest, give the same bits (numerics.md K).
void attention_case(int nh, int nkv, int hd, int base, int R, int window, int ring, bool sinks, int splits,
                    int split = 0) {
  seed("gpt_oss_attention", nh, nkv, hd, base, R, window, ring, int(sinks), splits, split);
  const int T = base + R;
  const Vec q = randv(size_t(R) * nh * hd, 1.0);
  Vec K = randv(size_t(T) * nkv * hd, 1.0), V = randv(size_t(T) * nkv * hd, 1.0);
  for (double& v : K) v = double(__half2float(__float2half_rn(float(v))));  // a binary16 cache
  for (double& v : V) v = double(__half2float(__float2half_rn(float(v))));
  const Vec sink = randv(size_t(nh), 2.0);
  const double scale = 1.0 / std::sqrt(double(hd));
  Vec want(size_t(R) * nh * hd);
  for (int r = 0; r < R; ++r)
    for (int h = 0; h < nh; ++h) {
      const int pos = base + r, from = window > 0 ? std::max(0, pos + 1 - window) : 0;
      double* o = &want[(size_t(r) * nh + h) * hd];
      ops::attend_range(&q[(size_t(r) * nh + h) * hd], K.data(), V.data(), from, pos + 1, nkv, hd, h / (nh / nkv),
                        scale, o, sinks ? sink[size_t(h)] : -INFINITY);
    }
  const int slots = ring > 0 ? ring : T;
  std::vector<kv16> k16(size_t(slots) * nkv * hd), v16(size_t(slots) * nkv * hd);
  for (int p = ring > 0 ? std::max(0, T - ring) : 0; p < T; ++p)
    for (int i = 0; i < nkv * hd; ++i) {
      const size_t s = size_t(ring > 0 ? p % ring : p) * nkv * hd + i;
      k16[s] = __float2half_rn(float(K[size_t(p) * nkv * hd + i]));
      v16[s] = __float2half_rn(float(V[size_t(p) * nkv * hd + i]));
    }
  kv16* dk = dev<kv16>(k16.size());
  kv16* dv = dev<kv16>(v16.size());
  CK(cuda_copy(dk, k16.data(), k16.size() * sizeof(kv16), cudaMemcpyHostToDevice));
  CK(cuda_copy(dv, v16.data(), v16.size() * sizeof(kv16), cudaMemcpyHostToDevice));
  KvRef kv{dk, dv, nullptr, nullptr};
  kv.ring = ring;
  float* dq = up(q);
  float* ds = sinks ? up(sink) : nullptr;
  float* d_out = dev<float>(want.size());
  float* d_part = dev<float>(attention_partial_floats(R, nh, hd, splits));
  DevParams P{};
  P.position = base;
  DevParams* dP = dev<DevParams>(1);
  CK(cuda_copy(dP, &P, sizeof(P), cudaMemcpyHostToDevice));
  attention(dq, kv, nh, nkv, hd, R, true, 0, float(scale), dP, nullptr, 0, d_out, nh * hd, d_part, splits, TL, 0,
            window, nullptr, ds);
  const std::string tag = std::to_string(nh) + "/" + std::to_string(nkv) + "x" + std::to_string(hd) + " pos " +
                          std::to_string(base) + " rows " + std::to_string(R) +
                          (window ? " window " + std::to_string(window) + " ring " + std::to_string(ring) : "") +
                          (sinks ? " sinks" : "");
  // The kernels round q and the probabilities through binary16 on the tensor-core paths: their tolerance.
  const Vec whole = down(d_out, want.size());
  expect("attention " + tag, whole, want, R > FLYX_MAX_ROWS ? 3e-3 : 2e-4);
  // A pass's rows in 8 bits for the out projection's 8-bit weights (FlashForms::q8): blocks_stage's of the float32 ones
  if (attention_takes_forms(kv, hd, R, window, TL) &&
      scratch_holds(size_t(R) * nh * hd, "attention " + tag + " in 8 bits")) {
    blocks_stage(d_out, nh * hd, nh * hd, R, TL, true);
    const Q8Rows staged = q8_rows(R, nh * hd);
    FlashForms forms;
    forms.q8 = true;
    attention(dq, kv, nh, nkv, hd, R, true, 0, float(scale), dP, nullptr, 0, nullptr, nh * hd, d_part, splits, TL, 0,
              window, nullptr, ds, forms);
    const bool same8 = q8_rows(R, nh * hd) == staged;
    const std::string what = "attention " + tag + " in 8 bits: blocks_stage's rows";
    std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", what.c_str());
    g_fail += !same8;
  }
  if (split > 0) {
    float* d_two = dev<float>(want.size());
    DevParams P2{};
    P2.position = base + split;
    DevParams* dP2 = dev<DevParams>(1);
    CK(cuda_copy(dP2, &P2, sizeof(P2), cudaMemcpyHostToDevice));
    attention(dq, kv, nh, nkv, hd, split, true, 0, float(scale), dP, nullptr, 0, d_two, nh * hd, d_part, splits, TL, 0,
              window, nullptr, ds);
    attention(dq + size_t(split) * nh * hd, kv, nh, nkv, hd, R - split, true, 0, float(scale), dP2, nullptr, 0,
              d_two + size_t(split) * nh * hd, nh * hd, d_part, splits, TL, 0, window, nullptr, ds);
    expect("attention " + tag + " as passes of " + std::to_string(split) + " and " + std::to_string(R - split) +
               " rows: the same bits",
           down(d_two, want.size()), whole, 0.0);
    CK(cudaFree(d_two));
    CK(cudaFree(dP2));
  }
  for (void* p : {static_cast<void*>(dk), static_cast<void*>(dv), static_cast<void*>(dq), static_cast<void*>(d_out),
                  static_cast<void*>(d_part), static_cast<void*>(dP)})
    CK(cudaFree(p));
  if (ds) CK(cudaFree(ds));
}

// The prefill kernel of heads of 64 on binary16 caches (k_flash_prefill_pipe) at gpt-oss's 64 heads over 8: R rows at
// positions base .. base + R - 1 against the float64 reference (sampled rows), and each row's bits whatever its pass
// (numerics.md K): the rows as passes from other starts (off the tiles of 64 keys and the blocks of 128 rows, so a
// row's tiles go through the loop of the tiles its block sees whole in one pass and through the other loop in
// another), full layers and sliding windows over a ring of slots (a ring not a multiple of 64: tiles wrap inside it);
// a full layer's keys a window at a time too (FlashWindow: the first window where the cache is, the others from a
// staging, the last cut inside a tile).  The rows the next GEMM reads (split_out's): bf16, the float32 output's
// rounded (two columns a store); float32 rows, its bits; 8 bits, blocks_stage's of it.
void flash_pipe_case(int base, int R, int window, int ring, bool sinks, bool gated) {
  const int nh = 64, nkv = 8, hd = 64, T = base + R, qw = nh * hd;
  seed("gpt_oss_flash_pipe", base, R, window, ring, int(sinks), int(gated));
  const Vec q = randv(size_t(R) * qw, 1.0), gate = randv(size_t(R) * qw, 1.0), sink = randv(size_t(nh), 2.0);
  Vec K = randv(size_t(T) * nkv * hd, 1.0), V = randv(size_t(T) * nkv * hd, 1.0);
  round_f16(K);  // a binary16 cache
  round_f16(V);
  const int slots = ring > 0 ? ring : T;
  Vec Kslots(size_t(slots) * nkv * hd, 0.0), Vslots(Kslots.size(), 0.0);
  for (int p = ring > 0 ? std::max(0, T - ring) : 0; p < T; ++p)
    for (int i = 0; i < nkv * hd; ++i) {
      const size_t s = size_t(ring > 0 ? p % ring : p) * nkv * hd + i;
      Kslots[s] = K[size_t(p) * nkv * hd + i];
      Vslots[s] = V[size_t(p) * nkv * hd + i];
    }
  kv16 *dk = up_f16(Kslots), *dv = up_f16(Vslots);
  KvRef kv{dk, dv, nullptr, nullptr};
  kv.ring = ring;
  float *dq = up(q), *dg = gated ? up(gate) : nullptr, *ds = sinks ? up(sink) : nullptr;
  const float scale = 0.125f;
  FlashWindow win;
  win.sinks = ds;
  win.sliding = window;
  win.ring = ring;
  DevParams* dP = params(base);
  const size_t n = size_t(R) * qw;
  float* d_one = dev<float>(n);
  attention_flash(dq, kv, nh, nkv, hd, R, scale, dP, dg, qw, d_one, qw, TL, 0, win);
  const Vec one = down(d_one, n);
  const std::string tag = "rows " + std::to_string(R) + " pos " + std::to_string(base) +
                          (window ? " window " + std::to_string(window) + " ring " + std::to_string(ring) : " full") +
                          (sinks ? " sinks" : "") + (gated ? " gate" : "");
  {  // the kernels round q and the probabilities through binary16: attention_case's tolerance
    std::vector<int> rows;
    for (int r = 0; r < R; r += std::max(23, R / 16)) rows.push_back(r);
    rows.push_back(R - 1);
    Vec want(rows.size() * qw), got(rows.size() * qw);
    for (size_t i = 0; i < rows.size(); ++i) {
      const int r = rows[i], pos = base + r, from = window > 0 ? std::max(0, pos + 1 - window) : 0;
      for (int h = 0; h < nh; ++h) {
        const double* qr = &q[(size_t(r) * nh + h) * hd];
        double* o = &want[(i * nh + h) * hd];
        ops::attend_range(qr, K.data(), V.data(), from, pos + 1, nkv, hd, h / (nh / nkv), scale, o,
                          sinks ? sink[size_t(h)] : -INFINITY);
        if (gated)
          for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(gate[(size_t(r) * nh + h) * hd + d]);
      }
      std::copy_n(one.begin() + ptrdiff_t(r) * qw, qw, got.begin() + ptrdiff_t(i) * qw);
    }
    expect("flash pipe " + tag + " (sampled rows)", got, want, 3e-3);
  }
  // passes from other starts: one pass's bits
  for (const std::vector<int>& cut : {std::vector<int>{37}, {R / 2 + 29}, {R - 157}, {128, 256}, {129, R / 2 + 3}}) {
    std::vector<int> starts{0};
    for (int c : cut)
      if (c > starts.back() && c < R) starts.push_back(c);
    starts.push_back(R);
    float* d_parts = dev<float>(n);
    std::vector<DevParams*> ps;
    std::string what = "flash pipe " + tag + " as passes of";
    for (size_t i = 0; i + 1 < starts.size(); ++i) {
      const int s = starts[i], rows = starts[i + 1] - s;
      ps.push_back(params(base + s));
      attention_flash(dq + size_t(s) * qw, kv, nh, nkv, hd, rows, scale, ps.back(), dg ? dg + size_t(s) * qw : nullptr,
                      qw, d_parts + size_t(s) * qw, qw, TL, 0, win);
      what += " " + std::to_string(rows);
    }
    expect(what + " rows: the same bits", down(d_parts, n), one, 0.0);
    CK(cudaFree(d_parts));
    for (DevParams* p : ps) CK(cudaFree(p));
  }
  if (window == 0) {  // a window of keys at a time, the softmax state carried between them
    const size_t row = size_t(nkv) * hd;
    const int first = 192, len = 448;
    float *state = dev<float>(size_t(R) * nh * kFlashStateFloats(hd)), *d_win = dev<float>(n);
    kv16 *sk = dev<kv16>(size_t(len) * row), *sv = dev<kv16>(size_t(len) * row);
    FlashWindow fw = win;
    fw.state = state;
    int windows = 0;
    for (int w0 = 0; w0 < T; w0 = w0 == 0 ? first : w0 + len, ++windows) {
      const int w1 = std::min(T, w0 == 0 ? first : w0 + len);
      KvRef kw = kv;
      if (w0 > 0) {  // staged: the window's keys alone, read at their own positions
        CK(cuda_copy(sk, dk + w0 * row, (w1 - w0) * row * sizeof(kv16), cudaMemcpyDeviceToDevice));
        CK(cuda_copy(sv, dv + w0 * row, (w1 - w0) * row * sizeof(kv16), cudaMemcpyDeviceToDevice));
        kw.k = sk - w0 * row;
        kw.v = sv - w0 * row;
      }
      fw.k_lo = w0;
      fw.k_hi = w1;
      fw.first = w0 == 0;
      fw.last = w1 == T;
      attention_flash(dq, kw, nh, nkv, hd, R, scale, dP, dg, qw, d_win, qw, TL, 0, fw);
    }
    expect("flash pipe " + tag + " in " + std::to_string(windows) + " windows of keys: the same bits", down(d_win, n),
           one, 0.0);
    for (void* p : {static_cast<void*>(state), static_cast<void*>(d_win), static_cast<void*>(sk),
                    static_cast<void*>(sv)})
      CK(cudaFree(p));
  }
  // the next GEMM's rows where split_out puts them
  for (bool f32_rows : {false, true}) {
    const size_t bytes = scratch_bytes(R, qw, false, f32_rows);
    unsigned char* mem = dev<unsigned char>(bytes);
    Scratch sc = scratch_in(mem, bytes, R, qw, false, f32_rows);
    Launch L = TL;
    L.scratch = &sc;
    attention_flash(dq, kv, nh, nkv, hd, R, scale, dP, dg, qw, nullptr, qw, L, 0, win);
    CK(cudaDeviceSynchronize());
    if (f32_rows) {
      expect("flash pipe " + tag + ": float32 rows, the output's bits", down(sc.af32, n), one, 0.0);
    } else {
      std::vector<uint16_t> rows16(n);
      CK(cuda_copy(rows16.data(), sc.abuf, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      size_t bad = 0;
      for (size_t i = 0; i < n; ++i) bad += rows16[i] != to_bf16(one[i]);
      const std::string what = "flash pipe " + tag + ": bf16 rows, the output's rounded";
      std::printf("  %-4s %-48s\n", bad ? "FAIL" : "ok", what.c_str());
      g_fail += bad != 0;
      // 8 bits: blocks_stage's rows of the float32 output (the same scratch: read before the next writes it)
      auto rows8 = [&] {
        CK(cudaDeviceSynchronize());
        std::vector<int8_t> v(n);
        std::vector<float> d(n / 32);
        CK(cuda_copy(v.data(), sc.q8, n, cudaMemcpyDeviceToHost));
        CK(cuda_copy(d.data(), sc.q8_scale, d.size() * sizeof(float), cudaMemcpyDeviceToHost));
        return std::pair{v, d};
      };
      FlashForms forms;
      forms.q8 = true;
      attention_flash(dq, kv, nh, nkv, hd, R, scale, dP, dg, qw, nullptr, qw, L, 0, win, forms);
      const auto got8 = rows8();
      blocks_stage(d_one, qw, qw, R, L, true);
      const auto want8 = rows8();
      const bool same8 = got8.first == want8.first &&
                         std::memcmp(got8.second.data(), want8.second.data(), got8.second.size() * sizeof(float)) == 0;
      std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL",
                  ("flash pipe " + tag + ": 8-bit rows, blocks_stage's of the output").c_str());
      g_fail += !same8;
    }
    CK(cudaFree(mem));
  }
  for (void* p : {static_cast<void*>(dk), static_cast<void*>(dv), static_cast<void*>(dq), static_cast<void*>(dP),
                  static_cast<void*>(d_one)})
    CK(cudaFree(p));
  for (float* p : {dg, ds})
    if (p) CK(cudaFree(p));
}

// moe_route with a bias on the router's logits (gpt-oss's): the softmax over the k best of logits + bias.
void route_case() {
  const int R = 9, E = 32, top_k = 4;
  seed("gpt_oss_route", R, E, top_k);
  const Vec logits = randv(size_t(R) * E, 2.0), lb = randv(size_t(E), 1.0);
  std::vector<int> want_i(size_t(R) * top_k);
  Vec want_w(size_t(R) * top_k);
  for (int r = 0; r < R; ++r) {
    Vec l(logits.begin() + ptrdiff_t(r) * E, logits.begin() + ptrdiff_t(r + 1) * E);
    for (int e = 0; e < E; ++e) l[size_t(e)] += lb[size_t(e)];
    ops::moe_route(l.data(), nullptr, E, top_k, false, true, 0.0, 1.0, &want_i[size_t(r) * top_k],
                   &want_w[size_t(r) * top_k]);
  }
  float* dl = up(logits);
  float* db = up(lb);
  int* di = dev<int>(want_i.size());
  float* dw = dev<float>(want_w.size());
  moe_route(dl, nullptr, R, E, top_k, false, true, 0.f, 1.f, di, dw, TL, db);
  std::vector<int> got_i(want_i.size());
  CK(cuda_copy(got_i.data(), di, got_i.size() * sizeof(int), cudaMemcpyDeviceToHost));
  const bool same = got_i == want_i;
  std::printf("  %-4s %-48s\n", same ? "ok" : "FAIL", "moe_route with the router's logit bias: the experts");
  g_fail += !same;
  expect("moe_route with the router's logit bias: the weights", down(dw, want_w.size()), want_w, 1e-5);
  for (void* p : {static_cast<void*>(dl), static_cast<void*>(db), static_cast<void*>(di), static_cast<void*>(dw)})
    CK(cudaFree(p));
}

// moe_route_pass: a pass's router (linear_f32_pass) and moe_route in one launch, the same experts and weights.
// gpt-oss-20b's (32 experts over 2880, the router's logit bias, the 4 best of a softmax) and gpt-oss-120b's (128
// experts) with float32 and bf16 weights; Inkling-2's (128 experts over 2304, the 8 best by sigmoid gating with a
// selection bias); other counts of experts and choices; a round's rows refused.
// nan 1: rows 3 and R - 2 all NaN (each logit of theirs NaN); 2: one value of expert E / 2's weights NaN too (its logit
// NaN in every row).  Their experts and weights are moe_route's as well: a NaN score ranks last, ties to the lower
// expert (a NaN row's experts 0 .. top_k - 1), the weights the same bits.
void route_pass_case(int E, int K, int R, int top_k, bool sigmoid, bool b16, int nan = 0) {
  seed("gpt_oss_route_pass", E, K, R, top_k, int(sigmoid), int(b16));
  Vec x = randv(size_t(R) * K, 1.0), w = randv(size_t(E) * K, 0.05);
  const Vec lb = randv(size_t(E), 0.5), sb = randv(size_t(E), 0.1);
  const int nan_rows[] = {3, R - 2};
  if (nan)
    for (int r : nan_rows) std::fill_n(x.begin() + ptrdiff_t(r) * K, K, std::nan(""));
  if (nan == 2) w[size_t(E / 2) * K + 5] = std::nan("");
  float* dx = up(x);
  float* dlb = up(lb);
  float* dsb = sigmoid ? up(sb) : nullptr;
  RoundWeight rw{};
  void* dw = nullptr;
  if (b16) dw = const_cast<bf16*>(rw.b16 = up_bf16(w));
  else dw = const_cast<float*>(rw.f32 = up(w));
  float* logits = dev<float>(size_t(R) * E);
  int *i1 = dev<int>(size_t(R) * top_k), *i2 = dev<int>(size_t(R) * top_k);
  float *w1 = dev<float>(size_t(R) * top_k), *w2 = dev<float>(size_t(R) * top_k);
  linear_f32_pass(dx, K, rw, E, K, logits, E, R, false, 0);
  moe_route(logits, dsb, R, E, top_k, sigmoid, true, 1e-20f, 2.5f, i1, w1, TL, dlb);
  float* scratch = dev<float>(size_t(R) * E);
  CK(cudaMemset(scratch, 0xFF, size_t(R) * E * sizeof(float)));
  const bool ran =
      moe_route_pass(dx, K, rw, R, E, K, top_k, dsb, sigmoid, true, 1e-20f, 2.5f, i2, w2, scratch, TL, dlb);
  const std::string tag = std::to_string(E) + "x" + std::to_string(K) + " rows " + std::to_string(R) + " top " +
                          std::to_string(top_k) + (sigmoid ? " sigmoid" : " softmax") + (b16 ? " bf16" : " f32") +
                          (nan == 1 ? ", NaN rows" : nan == 2 ? ", NaN rows and an expert's NaN logits" : "");
  if (R <= FLYX_MAX_ROWS) {
    std::printf("  %-4s %-48s\n", ran ? "FAIL" : "ok", ("moe_route_pass refuses a round's rows " + tag).c_str());
    g_fail += ran;
  } else {
    const std::vector<int> ids = down_i(i2, size_t(R) * top_k);
    bool same = ran && ids == down_i(i1, size_t(R) * top_k);
    if (nan)
      for (int r : nan_rows)
        for (int k = 0; k < top_k; ++k) same = same && ids[size_t(r) * top_k + size_t(k)] == k;
    std::printf("  %-4s %-48s\n", same ? "ok" : "FAIL", ("moe_route_pass: linear_f32_pass's experts " + tag).c_str());
    g_fail += !same;
    const Vec got_w = down(w2, size_t(R) * top_k), want_w = down(w1, size_t(R) * top_k);
    if (nan) {  // NaN weights: expect's error measure takes finite values alone
      bool bits = true;
      for (size_t i = 0; i < got_w.size(); ++i)
        bits = bits && (got_w[i] == want_w[i] || (std::isnan(got_w[i]) && std::isnan(want_w[i])));
      std::printf("  %-4s %-48s\n", bits ? "ok" : "FAIL", ("moe_route_pass: the weights " + tag).c_str());
      g_fail += !bits;
    } else {
      expect("moe_route_pass: the weights " + tag, got_w, want_w, 0.0);
    }
  }
  for (void* p : {static_cast<void*>(dx), static_cast<void*>(dlb), dw, static_cast<void*>(logits),
                  static_cast<void*>(scratch), static_cast<void*>(i1), static_cast<void*>(i2), static_cast<void*>(w1),
                  static_cast<void*>(w2)})
    CK(cudaFree(p));
  if (dsb) CK(cudaFree(dsb));
}

// attn_prep of a pass (k_attn_prep_pass: a warp a head) against the round kernel 16 rows at a time (each row's bits
// alone): the same q, K and V, deep in the context and around a ring of slots (a sliding window's cache).  With
// rope_cs, the same K and V and the rows' rotary factors, by which the attention makes q from the projection's rows
// itself (FlashForms::cs): q rotated by them is attn_prep's, and the attention's rows (in float32 and in 8 bits) are
// those of attn_prep's q.
void prep_pass_case(int R, int base, int ring) {
  const int nh = 64, nkv = 8, hd = 64, ld = (nh + 2 * nkv) * hd;
  seed("gpt_oss_prep_pass", R, base, ring);
  MRoPE mrope{};  // gpt-oss's YaRN, the rotary from rope_register's table
  mrope.yarn = RopeYaRN::from(ops::rope_yarn_params(32.0, 4096, 32.0, 1.0, 0.0, 1.0, 0));
  rope_register(150000.0, hd, mrope.yarn);
  const std::vector<float> qkv = as_f32(randv(size_t(R) * ld, 1.0)), bias = as_f32(randv(size_t(ld), 0.5));
  float* d_qkv = up(Vec(qkv.begin(), qkv.end()));
  float* d_bias = up(Vec(bias.begin(), bias.end()));
  const int slots = ring > 0 ? ring : base + R;
  float *q1 = dev<float>(size_t(R) * nh * hd), *q2 = dev<float>(size_t(R) * nh * hd);
  float* d_cs = dev<float>(size_t(R) * hd);
  kv16 *k1 = dev<kv16>(size_t(slots) * nkv * hd), *v1 = dev<kv16>(size_t(slots) * nkv * hd);
  kv16 *k2 = dev<kv16>(size_t(slots) * nkv * hd), *v2 = dev<kv16>(size_t(slots) * nkv * hd);
  kv16 *k3 = dev<kv16>(size_t(slots) * nkv * hd), *v3 = dev<kv16>(size_t(slots) * nkv * hd);
  DevParams* dP = params(base);
  KvRef pass{k1, v1, nullptr, nullptr}, rows16{k2, v2, nullptr, nullptr}, kv_cs{k3, v3, nullptr, nullptr};
  pass.ring = rows16.ring = kv_cs.ring = ring;
  attn_prep(d_qkv, ld, 0, nh * hd, (nh + nkv) * hd, nullptr, nullptr, 0.f, 0.f, 150000.0, hd, nh, nkv, hd, R, dP,
            kPosPosition, false, q1, pass, 0, 0, nullptr, 0, mrope, d_bias);
  for (int r0 = 0; r0 < R; r0 += FLYX_MAX_ROWS)
    attn_prep(d_qkv + size_t(r0) * ld, ld, 0, nh * hd, (nh + nkv) * hd, nullptr, nullptr, 0.f, 0.f, 150000.0, hd, nh,
              nkv, hd, std::min(FLYX_MAX_ROWS, R - r0), dP, kPosPosition, false, q2 + size_t(r0) * nh * hd, rows16,
              0, r0, nullptr, 0, mrope, d_bias);
  const std::string tag = "rows " + std::to_string(R) + " pos " + std::to_string(base) +
                          (ring ? " ring " + std::to_string(ring) : "");
  const Vec q32 = down(q1, size_t(R) * nh * hd);
  expect("attn_prep of a pass: q as 16 rows at a time " + tag, q32, down(q2, size_t(R) * nh * hd), 0.0);
  const Vec K = down_f16(k1, size_t(slots) * nkv * hd), V = down_f16(v1, size_t(slots) * nkv * hd);
  expect("attn_prep of a pass: K as 16 rows at a time " + tag, K, down_f16(k2, size_t(slots) * nkv * hd), 0.0);
  expect("attn_prep of a pass: V as 16 rows at a time " + tag, V, down_f16(v2, size_t(slots) * nkv * hd), 0.0);
  const bool wrote_cs = attn_prep(d_qkv, ld, 0, nh * hd, (nh + nkv) * hd, nullptr, nullptr, 0.f, 0.f, 150000.0, hd,
                                  nh, nkv, hd, R, dP, kPosPosition, false, q2, kv_cs, 0, 0, nullptr, 0,
                                  mrope, d_bias, d_cs);
  std::printf("  %-4s %-48s\n", wrote_cs ? "ok" : "FAIL", ("attn_prep of a pass writes rope_cs " + tag).c_str());
  g_fail += !wrote_cs;
  expect("attn_prep of a pass, rope_cs: K " + tag, down_f16(k3, size_t(slots) * nkv * hd), K, 0.0);
  expect("attn_prep of a pass, rope_cs: V " + tag, down_f16(v3, size_t(slots) * nkv * hd), V, 0.0);
  const Vec cs = down(d_cs, size_t(R) * hd);
  Vec q_cs(q32.size());
  for (int r = 0; r < R; ++r)
    for (int h = 0; h < nh; ++h)
      for (int i = 0; i < hd / 2; ++i) {  // attn_prep's sums and products from the factors
        const float a = qkv[size_t(r) * ld + h * hd + i] + bias[size_t(h) * hd + i];
        const float b = qkv[size_t(r) * ld + h * hd + i + hd / 2] + bias[size_t(h) * hd + i + hd / 2];
        const float c = float(cs[size_t(r) * hd + i]), s = float(cs[size_t(r) * hd + hd / 2 + i]);
        q_cs[(size_t(r) * nh + h) * hd + i] = std::fmaf(a, c, -(b * s));
        q_cs[(size_t(r) * nh + h) * hd + i + hd / 2] = std::fmaf(b, c, a * s);
      }
  expect("attn_prep of a pass, rope_cs: q rotated by them " + tag, q_cs, q32, 0.0);
  const int window = ring ? 128 : 0;
  if (attention_takes_forms(pass, hd, R, window, TL)) {
    float* ds = up(randv(size_t(nh), 2.0));
    float *d_part = dev<float>(attention_partial_floats(R, nh, hd, kPrefills)), *o1 = dev<float>(q32.size()),
          *o2 = dev<float>(q32.size());
    const float scale = 0.125f * 1.35f;
    attention(q1, pass, nh, nkv, hd, R, true, 0, scale, dP, nullptr, 0, o1, nh * hd, d_part, kPrefills, TL, 0, window,
              nullptr, ds);
    FlashForms forms;
    forms.cs = d_cs;
    forms.q_bias = d_bias;
    forms.ld_q = ld;
    attention(d_qkv, pass, nh, nkv, hd, R, true, 0, scale, dP, nullptr, 0, o2, nh * hd, d_part, kPrefills, TL, 0,
              window, nullptr, ds, forms);
    expect("attention on the projection's rows (rope_cs): attn_prep's q's rows " + tag, down(o2, q32.size()),
           down(o1, q32.size()), 0.0);
    if (scratch_holds(size_t(R) * nh * hd, "attention on the projection's rows in 8 bits " + tag)) {
      blocks_stage(o1, nh * hd, nh * hd, R, TL, true);
      const Q8Rows staged = q8_rows(R, nh * hd);
      forms.q8 = true;
      attention(d_qkv, pass, nh, nkv, hd, R, true, 0, scale, dP, nullptr, 0, nullptr, nh * hd, d_part, kPrefills, TL,
                0, window, nullptr, ds, forms);
      const bool same8 = q8_rows(R, nh * hd) == staged;
      const std::string what = "attention on the projection's rows in 8 bits: blocks_stage's " + tag;
      std::printf("  %-4s %-48s\n", same8 ? "ok" : "FAIL", what.c_str());
      g_fail += !same8;
    }
    for (float* p : {ds, d_part, o1, o2}) CK(cudaFree(p));
  }
  for (void* p : {static_cast<void*>(d_qkv), static_cast<void*>(d_bias), static_cast<void*>(q1),
                  static_cast<void*>(q2), static_cast<void*>(d_cs), static_cast<void*>(k1), static_cast<void*>(v1),
                  static_cast<void*>(k2), static_cast<void*>(v2), static_cast<void*>(k3), static_cast<void*>(v3),
                  static_cast<void*>(dP)})
    CK(cudaFree(p));
}

// Regression: k_flash_prefill_pipe rounds unscaled q to binary16 and scales scores by scale * log2(e) in float32
// (__fmul_rn) after Q K^T (matching k_flash_prefill / k_flash_gqa / k_flash_prefill512).  Pre-multiplying q * sl2
// before binary16 rounding pushed small-magnitude queries into binary16 subnormals and added rounding drift across
// full (kWhole) and masked loops.
void flash_pipe_small_q_case() {
  // 1) Small-magnitude normal binary16 queries (|q| ~ 1.5e-4, above 6.1e-5 min normal; q * sl2 ~ 2.7e-5 would fall
  //    into binary16 subnormals) across both kWhole (full) and masked tiles, with split-pass 0-ULP invariance.
  {
    const int nh = 16, nkv = 2, hd = 64, base = 128, R = 160, T = base + R, qw = nh * hd;
    seed("flash_pipe_small_q", nh, nkv, hd, base, R);
    const Vec q = randv(size_t(R) * qw, 1.5e-4);
    Vec K = randv(size_t(T) * nkv * hd, 4000.0), V = randv(size_t(T) * nkv * hd, 1.0);
    round_f16(K);
    round_f16(V);
    kv16 *dk = up_f16(K), *dv = up_f16(V);
    KvRef kv{dk, dv, nullptr, nullptr};
    float *dq = up(q), *d_one = dev<float>(size_t(R) * qw), *d_split = dev<float>(size_t(R) * qw);
    const float scale = 0.125f;
    DevParams* dP = params(base);
    attention_flash(dq, kv, nh, nkv, hd, R, scale, dP, nullptr, 0, d_one, qw, TL, 0);
    const Vec one = down(d_one, size_t(R) * qw);
    Vec want(size_t(R) * qw);
    for (int r = 0; r < R; ++r)
      for (int h = 0; h < nh; ++h)
        ops::attend_range(&q[(size_t(r) * nh + h) * hd], K.data(), V.data(), 0, base + r + 1, nkv, hd, h / (nh / nkv),
                          scale, &want[(size_t(r) * nh + h) * hd]);
    expect("flash pipe small-Q (unscaled f16 Q, fp32 * sl2) vs float64", one, want, 2e-3);
    // Split across kWhole and masked boundaries: 0-ULP bit-identical.
    const int cuts[] = {0, 37, 129, R};
    for (int i = 0; i < 3; ++i) {
      const int s = cuts[i], rows = cuts[i + 1] - s;
      DevParams* ps = params(base + s);
      attention_flash(dq + size_t(s) * qw, kv, nh, nkv, hd, rows, scale, ps, nullptr, 0, d_split + size_t(s) * qw, qw,
                      TL, 0);
      CK(cudaFree(ps));
    }
    expect("flash pipe small-Q split passes (kWhole vs masked): same bits", down(d_split, size_t(R) * qw), one, 0.0);
    for (void* p : {static_cast<void*>(dk), static_cast<void*>(dv), static_cast<void*>(dq), static_cast<void*>(d_one),
                    static_cast<void*>(d_split), static_cast<void*>(dP)})
      CK(cudaFree(p));
  }
  // 2) Qwen4 plain MoE shape (nh=16, nkv=2, hd=64, base=0, R=24, gated): float64 accuracy and split-pass 0-ULP parity.
  {
    const int nh = 16, nkv = 2, hd = 64, R = 24, qw = nh * hd;
    seed("flash_pipe_qwen4_plain_moe", nh, nkv, hd, R);
    const Vec q = randv(size_t(R) * qw, 1.0), gate = randv(size_t(R) * qw, 1.0);
    Vec K = randv(size_t(R) * nkv * hd, 1.0), V = randv(size_t(R) * nkv * hd, 1.0);
    round_f16(K);
    round_f16(V);
    kv16 *dk = up_f16(K), *dv = up_f16(V);
    KvRef kv{dk, dv, nullptr, nullptr};
    float *dq = up(q), *dg = up(gate), *d_one = dev<float>(size_t(R) * qw), *d_split = dev<float>(size_t(R) * qw);
    const float scale = 0.125f;
    DevParams* dP = params(0);
    attention_flash(dq, kv, nh, nkv, hd, R, scale, dP, dg, qw, d_one, qw, TL, 0);
    const Vec one = down(d_one, size_t(R) * qw);
    Vec want(size_t(R) * qw);
    for (int r = 0; r < R; ++r)
      for (int h = 0; h < nh; ++h) {
        double* o = &want[(size_t(r) * nh + h) * hd];
        ops::attend_range(&q[(size_t(r) * nh + h) * hd], K.data(), V.data(), 0, r + 1, nkv, hd, h / (nh / nkv), scale,
                          o);
        for (int d = 0; d < hd; ++d) o[d] *= ops::sigmoid(gate[(size_t(r) * nh + h) * hd + d]);
      }
    expect("flash pipe 16/2x64 R=24 gated vs float64", one, want, 3e-3);
    const int cuts[] = {0, 7, 17, R};
    for (int i = 0; i < 3; ++i) {
      const int s = cuts[i], rows = cuts[i + 1] - s;
      DevParams* ps = params(s);
      attention_flash(dq + size_t(s) * qw, kv, nh, nkv, hd, rows, scale, ps, dg + size_t(s) * qw, qw,
                      d_split + size_t(s) * qw, qw, TL, 0);
      CK(cudaFree(ps));
    }
    expect("flash pipe 16/2x64 R=24 gated split passes: same bits", down(d_split, size_t(R) * qw), one, 0.0);
    for (void* p : {static_cast<void*>(dk), static_cast<void*>(dv), static_cast<void*>(dq), static_cast<void*>(dg),
                    static_cast<void*>(d_one), static_cast<void*>(d_split), static_cast<void*>(dP)})
      CK(cudaFree(p));
  }
}

// A ring of fewer slots than a tile's 64 keys at gpt-oss's heads: refused (window_ring_slots gives whole tiles).
void flash_pipe_short_ring_case() {
  const int nh = 64, nkv = 8, hd = 64, R = 32, ring = 48, qw = nh * hd;
  kv16 *dk = dev<kv16>(size_t(ring) * nkv * hd), *dv = dev<kv16>(size_t(ring) * nkv * hd);
  KvRef kv{dk, dv, nullptr, nullptr};
  kv.ring = ring;
  FlashWindow win;
  win.sliding = 32;
  win.ring = ring;
  float *dq = dev<float>(size_t(R) * qw), *d_out = dev<float>(size_t(R) * qw);
  bool refused = false;
  try {
    attention_flash(dq, kv, nh, nkv, hd, R, 0.125f, params(100), nullptr, qw, d_out, qw, TL, 0, win);
  } catch (const std::logic_error&) {
    refused = true;
  }
  std::printf("  %-4s %-48s\n", refused ? "ok" : "FAIL", "flash pipe refuses a ring of 48 slots");
  g_fail += !refused;
  CK(cudaFree(dk));
  CK(cudaFree(dv));
  CK(cudaFree(dq));
  CK(cudaFree(d_out));
}

// attn_prep's rotary with gpt-oss's YaRN (flyx_rope_yarn: theta 150000, factor 32 over 4096, betas 32 and 1, the ramp
// not rounded, q and k each scaled by 0.1 ln(32) + 1) for q and k heads at far positions, against ops::rope on the
// float64 factors: with no table registered (the kernel's own factors), then with rope_register's.
void yarn_case() {
  const int nh = 4, nkv = 2, hd = 64, R = 3;
  const double theta = 150000.0;
  seed("gpt_oss_yarn", nh, nkv, hd, R);
  const flyx_rope_yarn yarn = ops::rope_yarn_params(32.0, 4096, 32.0, 1.0, 0.0, 1.0, 0);
  const Vec qkv = randv(size_t(R) * (nh + 2 * nkv) * hd, 1.0);
  const Vec bias = randv(size_t(nh + 2 * nkv) * hd, 0.5);  // q|k|v's biases, added as attn_prep reads the rows
  const int base = 100000;
  Vec want_q(size_t(R) * nh * hd), want_k(size_t(R) * nkv * hd);
  for (int r = 0; r < R; ++r) {
    for (int h = 0; h < nh + nkv; ++h) {
      Vec y(qkv.begin() + ptrdiff_t(r * (nh + 2 * nkv) + h) * hd,
            qkv.begin() + ptrdiff_t(r * (nh + 2 * nkv) + h + 1) * hd);
      for (int d = 0; d < hd; ++d) y[size_t(d)] += bias[size_t(h) * hd + d];
      ops::rope(y.data(), base + r, theta, hd, yarn);
      std::copy(y.begin(), y.end(), h < nh ? want_q.begin() + ptrdiff_t(r * nh + h) * hd
                                           : want_k.begin() + ptrdiff_t(r * nkv + h - nh) * hd);
    }
  }
  float* d_qkv = up(qkv);
  float* d_bias = up(bias);
  float* d_q = dev<float>(want_q.size());
  std::vector<kv16> zeros(size_t(base + R) * nkv * hd);
  kv16* k16 = dev<kv16>(zeros.size());
  kv16* v16 = dev<kv16>(zeros.size());
  DevParams P{};
  P.position = base;
  DevParams* dP = dev<DevParams>(1);
  CK(cuda_copy(dP, &P, sizeof(P), cudaMemcpyHostToDevice));
  KvRef kv{k16, v16, nullptr, nullptr};
  const int ld = (nh + 2 * nkv) * hd;
  MRoPE mrope{};
  mrope.yarn = RopeYaRN::from(yarn);
  std::vector<kv16> got16(size_t(R) * nkv * hd);
  for (bool table : {false, true}) {
    if (table) rope_register(theta, hd, mrope.yarn);
    attn_prep(d_qkv, ld, 0, nh * hd, (nh + nkv) * hd, nullptr, nullptr, 0.f, 0.f, theta, hd, nh, nkv, hd, R, dP,
              kPosPosition, false, d_q, kv, 0, 0, nullptr, 0, mrope, d_bias);
    const std::string how = table ? "rope_register's table" : "no table";
    expect("YaRN rotary of q (" + how + ")", down(d_q, want_q.size()), want_q, 2e-6);
    CK(cuda_copy(got16.data(), k16 + size_t(base) * nkv * hd, got16.size() * sizeof(kv16), cudaMemcpyDeviceToHost));
    Vec got_k(got16.size());
    for (size_t i = 0; i < got16.size(); ++i) got_k[i] = __half2float(got16[i]);
    expect("YaRN rotary of k (binary16 cache, " + how + ")", got_k, want_k, 1e-3);
  }
  Vec want_v(size_t(R) * nkv * hd), got_v(size_t(R) * nkv * hd);
  for (int r = 0; r < R; ++r)
    for (int i = 0; i < nkv * hd; ++i)
      want_v[size_t(r) * nkv * hd + i] = qkv[size_t(r) * ld + (nh + nkv) * hd + i] + bias[size_t(nh + nkv) * hd + i];
  CK(cuda_copy(got16.data(), v16 + size_t(base) * nkv * hd, got16.size() * sizeof(kv16), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < got16.size(); ++i) got_v[i] = __half2float(got16[i]);
  expect("q, k and v biases as attn_prep reads the rows (v in the cache)", got_v, want_v, 1e-3);
  CK(cudaFree(d_bias));
  for (void* p : {static_cast<void*>(d_qkv), static_cast<void*>(d_q), static_cast<void*>(k16),
       static_cast<void*>(v16), static_cast<void*>(dP)})
    CK(cudaFree(p));
}

// The MXFP8 kernels refuse experts without their blocks' E8M0 exponents (BlockMat::e8, as a load that kept them
// apart would leave them) before they launch anything: none of the pointers here is read.
void mxfp8_without_e8_case() {
  const auto* fake = reinterpret_cast<const uint8_t*>(uintptr_t(256));
  ExpertMat W{};
  W.n_experts = 4;
  W.N = 64;
  W.blk = BlockMat{fake, nullptr, FLYX_DT_GGML_MXFP4, 4 * 64};
  W.blk.mxfp8 = true;
  const MoeScratch sc{};
  auto refused = [](const char* what, auto&& call) {
    bool ok = false;
    try {
      call();
    } catch (const std::runtime_error& e) {
      ok = std::strstr(e.what(), "BlockMat::e8") != nullptr;
    }
    std::printf("  %-4s %s refuses experts without their E8M0 exponents\n", ok ? "ok" : "FAIL", what);
    g_fail += !ok;
  };
  refused("moe_mxfp4_mxfp8_mma", [&] {
    moe_mxfp4_mxfp8_mma(false, true, 16, fake, fake, W, 64, 64, 64, sc, 1, 2, MoeAct{}, nullptr, 64, TL);
  });
  refused("moe_mxfp4_mxfp8_pass", [&] {
    moe_mxfp4_mxfp8_pass(false, true, 16, fake, fake, W, 64, 64, 64, sc, 1, 2, MoeAct{}, nullptr, 64, TL);
  });
}

// More (row, expert) pairs than gridDim.y's 65,535 (8200 rows of 8 experts): moe_act_rows after the unfused gate | up
// GEMM gives the activations the fused GEMM does, bit for bit.
void act_rows_pairs_case() {
  const int E = 16, top_k = 8, H = 64, I = 96, R = 8200;
  seed("gpt_oss_act_rows_pairs", E, top_k, H, I, R);
  const BlockType& bt = block_type(FLYX_DT_GGML_MXFP4);
  ExpertMat w_gu{};
  w_gu.n_experts = E;
  w_gu.N = 2 * I;
  w_gu.blk = up_expert_blocks(FLYX_DT_GGML_MXFP4, random_blocks(bt, size_t(E) * 2 * I * (H / 32)), E * 2 * I);
  w_gu.blk.q8 = true;
  const Vec x = randv(size_t(R) * H, 0.02), gu_b = randv(size_t(E) * 2 * I, 1.0), logits = randv(size_t(R) * E, 1.0);
  std::vector<int> eidx(size_t(R) * top_k);
  Vec ew(size_t(R) * top_k);
  for (int r = 0; r < R; ++r)
    ops::moe_route(&logits[size_t(r) * E], nullptr, E, top_k, false, true, 0.0, 1.0, &eidx[size_t(r) * top_k],
                   &ew[size_t(r) * top_k]);
  float* d_x = up(x);
  float* d_gub = up(gu_b);
  int* d_eidx = dev<int>(eidx.size());
  CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  const size_t pairs = size_t(R) * top_k;
  float* d_gu = dev<float>(pairs * 2 * I);
  float* d_act = dev<float>(pairs * I);
  float* d_fused = dev<float>(pairs * I);
  MoeScratch msc = gpt_oss_scratch(R, top_k, E, H, I);
  const MoeAct act{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.f, d_gub};
  moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, false, d_gu, 2 * I, &msc, TL);
  moe_act_rows(d_gu, 2 * I, I, act, d_eidx, d_act, I, int(pairs), 0);
  moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, d_fused, I, &msc, TL);
  CK(cudaDeviceSynchronize());
  expect("gpt-oss experts' activation, 65,600 (row, expert) pairs: moe_act_rows as fused in the GEMM",
         down(d_act, pairs * I), down(d_fused, pairs * I), 0.0);
  for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_gub), static_cast<void*>(d_eidx),
                  static_cast<void*>(d_gu), static_cast<void*>(d_act), static_cast<void*>(d_fused)})
    CK(cudaFree(p));
  free_scratch(msc);
  free_experts(w_gu);
}

// A bf16 pass's tasks as the tuning table `table` plans them (moe_mxfp4_bf16_pass_plan; null: the defaults),
// moe_gate_up and moe_down grouping and running them under its options: the classes by the rows each expert has (the
// defaults' in a pass of 896 rows or more: tasks of 32 rows for experts of up to 112, of 128 for the others, a launch a
// class) or one class (the RTX 5090's: 32 or 64 rows a task by the rows an expert averages; want_tok its rows a task)
// against one class of tasks of 64 rows (32 where the plan's are 64) on the same pass kernels: the gate|up GEMM's
// activations (bf16, staged for the down GEMM) and the down GEMM's outputs, every one the same bits.  The routing
// counted so each class holds experts and each task size part-full tasks: 10 of 230 rows (128-row tasks: one full, one
// of 102), 24 of 100 and 8 of 64 (32-row tasks, the last of 4 and full), the others the rest.
void bf16_plan_case(const char* table, int R, int want_classes, int want_tok) {
  const int E = 128, top_k = 4, H = 128, I = 96, M = R * top_k;
  seed("gpt_oss_bf16_plan", E, top_k, H, I, R);
  const int tuning = table ? gemm_tuning_named(table) : -1;
  KernelOptions ko = TL.opt ? *TL.opt : KernelOptions{};
  ko.tuning = tuning;
  Launch Lt = TL;
  Lt.opt = &ko;
  const BlockType& bt = block_type(FLYX_DT_GGML_MXFP4);
  const ExpertMat w_gu = expert_mat(E, 2 * I, H, random_blocks(bt, size_t(E) * 2 * I * (H / 32)), In::bf16);
  const ExpertMat w_dn = expert_mat(E, H, I, random_blocks(bt, size_t(E) * H * (I / 32)), In::bf16);
  std::vector<int> counts(static_cast<size_t>(E), 0);
  int left = M;
  for (int e = 0; e < 42; ++e) left -= (counts[size_t(e)] = e < 10 ? 230 : e < 34 ? 100 : 64);
  for (int e = 42; e < E; ++e) counts[size_t(e)] = left / (E - 42) + (e - 42 < left % (E - 42));
  std::vector<int> seq, eidx(static_cast<size_t>(M));
  for (int e = 0; e < E; ++e) seq.insert(seq.end(), size_t(counts[size_t(e)]), e);
  for (int r = 0; r < R; ++r)
    for (int k = 0; k < top_k; ++k) eidx[size_t(r) * top_k + k] = seq[size_t(k) * R + r];
  int* d_eidx = dev<int>(eidx.size());
  CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* d_x = up(randv(size_t(R) * H, 0.02));
  float* d_gub = up(randv(size_t(E) * 2 * I, 1.0));
  float* d_ew = up(randv(size_t(M), 0.3));
  float* d_y = dev<float>(size_t(R) * H);
  const MoeAct act{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.f, d_gub};
  MoeScratch msc = gpt_oss_scratch(R, top_k, E, H, I), sref = gpt_oss_scratch(R, top_k, E, H, I);
  bf16* a16 = dev<bf16>(size_t(M) * I);
  bf16* a16_ref = dev<bf16>(size_t(M) * I);
  // the engine's: the table's plan
  const MoeTaskPlan plan = moe_mxfp4_bf16_pass_plan(tuning, M, E, R);
  const int grouped = moe_gate_up(d_x, H, w_gu, d_eidx, R, top_k, I, H, act, true, nullptr, I, &msc, Lt,
                                  [&](MoeGateUp& p) { p.out16 = a16; });
  std::vector<int> per(static_cast<size_t>(kMoeTaskClasses), 0);
  CK(cuda_copy(per.data(), msc.n_tasks, per.size() * sizeof(int), cudaMemcpyDeviceToHost));
  moe_down(nullptr, I, w_dn, d_eidx, d_ew, R, top_k, H, I, d_y, H, false, &msc, Lt,
           [&](MoeDown& p) { p.act16 = a16; p.grouped = grouped; });
  // one class of ref-row tasks, ascending experts, an expert's pairs in order
  const int ref = plan.n == 1 && plan.tok[0] == 64 ? 32 : 64;
  std::vector<int> pairs;
  std::vector<MoeTask> tasks;
  for (int e = 0; e < E; ++e) {
    std::vector<int> ps;
    for (int q = 0; q < M; ++q)
      if (eidx[size_t(q)] == e) ps.push_back(q);
    for (size_t a = 0; a < ps.size(); a += size_t(ref)) {
      tasks.push_back(MoeTask{e, int(pairs.size()), int(std::min(ps.size() - a, size_t(ref)))});
      pairs.insert(pairs.end(), ps.begin() + ptrdiff_t(a), ps.begin() + ptrdiff_t(std::min(ps.size(), a + ref)));
    }
  }
  const int n_tasks = int(tasks.size());
  CK(cuda_copy(sref.pairs, pairs.data(), pairs.size() * sizeof(int), cudaMemcpyHostToDevice));
  CK(cuda_copy(sref.tasks, tasks.data(), tasks.size() * sizeof(MoeTask), cudaMemcpyHostToDevice));
  CK(cuda_copy(sref.n_tasks, &n_tasks, sizeof(int), cudaMemcpyHostToDevice));
  moe_mxfp4_bf16_stage(d_x, H, H, R, sref.bf16_a, TL);
  moe_mxfp4_bf16_pass(true, false, ref, sref.bf16_a, w_gu, I, I, H, sref, n_tasks, top_k, act, nullptr, I, TL, a16_ref);
  moe_mxfp4_bf16_pass(false, true, ref, a16_ref, w_dn, H, H, I, sref, n_tasks, top_k, MoeAct{}, sref.down_buf, H, TL);
  CK(cudaGetLastError());
  const bool classes = plan.n == want_classes && (plan.n == 2 ? per[0] > 0 && per[1] > 0
                                                              : plan.tok[0] == want_tok && per[0] > 0);
  const Vec acts = down_bf16(a16, size_t(M) * I), acts_ref = down_bf16(a16_ref, size_t(M) * I);
  const bool same_act = acts == acts_ref;
  const bool same_dn = down(msc.down_buf, size_t(M) * H) == down(sref.down_buf, size_t(M) * H);
  const std::string who = table ? std::string(table) + "'s" : std::string("the defaults'");
  const std::string what = "bf16 pass, " + who + " plan at " + std::to_string(R) + " rows (" +
                           (plan.n == 2 ? std::string("classes of 32 and 128") : std::to_string(plan.tok[0])) +
                           " rows a task): " + std::to_string(ref) + "-row tasks' bits";
  std::printf("  %-4s %-48s (tasks %d / %d)%s%s\n", classes && same_act && same_dn ? "ok" : "FAIL", what.c_str(),
              per[0], per[1], same_act ? "" : " activations differ", same_dn ? "" : " down differs");
  g_fail += !(classes && same_act && same_dn);
  for (void* q : {static_cast<void*>(d_eidx), static_cast<void*>(d_x), static_cast<void*>(d_gub),
                  static_cast<void*>(d_ew), static_cast<void*>(d_y), static_cast<void*>(a16),
                  static_cast<void*>(a16_ref)})
    CK(cudaFree(q));
  free_scratch(msc);
  free_scratch(sref);
  free_experts(w_gu);
  free_experts(w_dn);
}

// The 8-bit pass kernels' arithmetic a thread an output, with no MMA, tile or staging of its own: out[p][n], expert
// eidx[p]'s weight row n against row p (down) or p / top_k (gate|up) of the staged rows, the units' exact integer sums
// (GGML's values twice the codes) each times weight scale * row scale added in K's order from 0 (fmaf).
__global__ void k_q8_pass_ref(const int8_t* xa, const float* xs, const uint8_t* W, const uint8_t* D, const int* eidx,
                              int pairs, int top_k, bool is_down, int N, int K, float* out) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(pairs) * N) return;
  const int p = int(i / N), n = int(i % N), r = is_down ? p : p / top_k, units = K / 32;
  auto value = [](int c) {
    const int m = int((0x0C08060403020100ull >> (8 * (c & 7))) & 0xFFu);
    return c & 8 ? -m : m;
  };
  const size_t w0 = (size_t(eidx[p]) * N + n) * units;
  float acc = 0.f;
  for (int u = 0; u < units; ++u) {  // a unit's 16 bytes of codes and 32 values (16-byte aligned: K % 16 == 0)
    alignas(16) uint8_t q[16];
    alignas(16) int8_t x[32];
    *reinterpret_cast<uint4*>(q) = *reinterpret_cast<const uint4*>(W + (w0 + u) * 16);
    *reinterpret_cast<uint4*>(x) = *reinterpret_cast<const uint4*>(xa + size_t(r) * K + 32 * u);
    *reinterpret_cast<uint4*>(x + 16) = *reinterpret_cast<const uint4*>(xa + size_t(r) * K + 32 * u + 16);
    int sum = 0;
    for (int b = 0; b < 16; ++b) sum += value(q[b] & 15) * x[b] + value(q[b] >> 4) * x[16 + b];
    const float ws = ldexpf(1.f, int(D[w0 + u]) - 128);
    acc = __fmaf_rn(float(sum), __fmul_rn(ws, xs[size_t(r) * units + u]), acc);
  }
  out[i] = acc;
}

// The 8-bit pass kernels (moe_mxfp4_q8_pass) at each task size against k_q8_pass_ref, bit for bit (numerics.md K and
// C): the gate|up GEMM's sums (the kernels writing float32: at 32 and 64 rows a task, their sizes) and
// the down GEMM's (H_dn outputs); the activation fused in the gate|up GEMM, moe_act_rows' bits of those sums, and
// staged for the down GEMM by it (oq, os), moe_stage_q8's bits of the activations; the same matrix as gateless
// experts' up of 2 I rows (FLYX_MOE_RELU2, plain and with a limit), its relu2 staged for the down GEMM.  The staging
// and the down GEMM where I % 32 == 0 (the down GEMM's rows, in blocks of 32).  The routing: q8_pass_counts', expert
// 0's rows the first slot of rows 0.., then expert 1's, and so on (every slot of a row another expert).
void q8_pass_case(int E, int top_k, int H, int I, int H_dn, int R) {
  seed("gpt_oss_q8_pass", E, top_k, H, I, H_dn, R);
  const BlockType& bt = block_type(FLYX_DT_GGML_MXFP4);
  auto experts = [&](int N, int K) {
    ExpertMat w{};
    w.n_experts = E;
    w.N = N;
    w.blk = up_expert_blocks(FLYX_DT_GGML_MXFP4, random_blocks(bt, size_t(E) * N * (K / 32)), E * N);
    w.blk.q8 = true;
    return w;
  };
  const bool dn = I % 32 == 0;
  const ExpertMat w_gu = experts(2 * I, H), w_dn = dn ? experts(H_dn, I) : ExpertMat{};
  const int M = R * top_k;
  const std::vector<int> counts = q8_pass_counts(E, top_k, R);
  std::vector<int> seq, eidx(static_cast<size_t>(M));
  for (int e = 0; e < E; ++e) seq.insert(seq.end(), size_t(counts[size_t(e)]), e);
  for (int r = 0; r < R; ++r)
    for (int k = 0; k < top_k; ++k) eidx[size_t(r) * top_k + k] = seq[size_t(k) * R + r];
  int* d_eidx = dev<int>(eidx.size());
  CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  float* d_x = up(randv(size_t(R) * H, 0.02));
  float* d_gub = up(randv(size_t(E) * 2 * I, 1.0));
  const MoeAct act{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.f, d_gub};
  MoeScratch msc = gpt_oss_scratch(R, top_k, E, H, I), sref = gpt_oss_scratch(R, top_k, E, H, I);
  moe_stage_q8(d_x, H, H, R, msc, false, 0);  // the gate|up GEMM's rows as moe_gate_up stages them
  // the reference: the gate|up sums, their activations staged for the down GEMM (sref), the down sums
  const size_t n_out = size_t(M) * std::max(2 * I, H_dn);
  float* d_raw = dev<float>(size_t(M) * 2 * I);
  float* d_act = dev<float>(size_t(M) * I);
  float* d_dn = dev<float>(size_t(M) * H_dn);
  float* d_out = dev<float>(n_out);
  int8_t* d_oq = dev<int8_t>(size_t(M) * I);
  float* d_os = dev<float>(size_t(M) * (I / 32));
  auto ref = [&](const int8_t* xa, const float* xs, const ExpertMat& W, bool is_down, int K, float* out) {
    const size_t n = size_t(M) * W.N;
    const auto* exponents = reinterpret_cast<const uint8_t*>(W.blk.scales);
    k_q8_pass_ref<<<unsigned((n + 255) / 256), 256>>>(xa, xs, W.blk.data, exponents, d_eidx, M, top_k, is_down,
                                                     W.N, K, out);
  };
  ref(msc.q8_a, msc.q8_d, w_gu, false, H, d_raw);
  moe_act_rows(d_raw, 2 * I, I, act, d_eidx, d_act, I, M, 0);
  if (dn) {
    moe_stage_q8(d_act, I, I, M, sref, false, 0);
    ref(sref.q8_a, sref.q8_d, w_dn, true, I, d_dn);
  }
  CK(cudaGetLastError());
  const Vec raw = down(d_raw, size_t(M) * 2 * I), acts = down(d_act, size_t(M) * I);
  const Vec dns = dn ? down(d_dn, size_t(M) * H_dn) : Vec{};
  std::vector<int8_t> q_ref(size_t(M) * I), q_got(q_ref.size());
  std::vector<float> s_ref(size_t(M) * (I / 32)), s_got(s_ref.size());
  if (dn) {
    CK(cuda_copy(q_ref.data(), sref.q8_a, q_ref.size(), cudaMemcpyDeviceToHost));
    CK(cuda_copy(s_ref.data(), sref.q8_d, s_ref.size() * 4, cudaMemcpyDeviceToHost));
  }
  // gateless experts': relu2 of every sum, of both limits, staged [M][2 I]
  constexpr int kLimits = 2;
  double rms = 0;
  for (double v : raw) rms += v * v;
  rms = std::sqrt(rms / double(raw.size()));
  const MoeAct relu[kLimits] = {{FLYX_MOE_RELU2, 0.f, 0.f, nullptr}, {FLYX_MOE_RELU2, 0.f, float(rms), nullptr}};
  std::vector<int8_t> rq_ref[kLimits], rq_got(size_t(M) * 2 * I);
  std::vector<float> rs_ref[kLimits], rs_got(size_t(M) * (2 * I / 32));
  int8_t* d_rq = dev<int8_t>(rq_got.size());
  float* d_rs = dev<float>(std::max<size_t>(rs_got.size(), 1));
  if (dn) {
    MoeScratch wide = gpt_oss_scratch(R, top_k, E, H, 2 * I);
    for (int l = 0; l < kLimits; ++l) {
      moe_act_rows(d_raw, 2 * I, 2 * I, relu[l], d_eidx, d_out, 2 * I, M, 0);
      moe_stage_q8(d_out, 2 * I, 2 * I, M, wide, false, 0);
      rq_ref[l].resize(rq_got.size()), rs_ref[l].resize(rs_got.size());
      CK(cuda_copy(rq_ref[l].data(), wide.q8_a, rq_got.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(rs_ref[l].data(), wide.q8_d, rs_got.size() * 4, cudaMemcpyDeviceToHost));
    }
    free_scratch(wide);
  }
  auto same = [](const Vec& a, const Vec& b) {  // the float32 values' bits (down() widens them exactly)
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
      const float x = float(a[i]), y = float(b[i]);
      if (std::memcmp(&x, &y, 4) != 0) return false;
    }
    return true;
  };
  const std::string tag = "E " + std::to_string(E) + " k " + std::to_string(top_k) + " H " + std::to_string(H) +
                          " I " + std::to_string(I) + " Hdn " + std::to_string(H_dn) + " R " + std::to_string(R);
  for (int tok : {32, 64, 128}) {
    const bool f32 = tok != 128;
    if (!f32 && !dn) continue;
    std::vector<int> pairs;
    std::vector<MoeTask> tasks;
    for (int e = 0; e < E; ++e) {
      std::vector<int> ps;
      for (int p = 0; p < M; ++p)
        if (eidx[size_t(p)] == e) ps.push_back(p);
      for (size_t a = 0; a < ps.size(); a += size_t(tok)) {
        tasks.push_back(MoeTask{e, int(pairs.size()), int(std::min(ps.size() - a, size_t(tok)))});
        pairs.insert(pairs.end(), ps.begin() + ptrdiff_t(a), ps.begin() + ptrdiff_t(std::min(ps.size(), a + tok)));
      }
    }
    const int n_tasks = int(tasks.size());
    CK(cuda_copy(msc.pairs, pairs.data(), pairs.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cuda_copy(msc.tasks, tasks.data(), tasks.size() * sizeof(MoeTask), cudaMemcpyHostToDevice));
    CK(cuda_copy(msc.n_tasks, &n_tasks, sizeof(int), cudaMemcpyHostToDevice));
    bool s_gu = true, s_act = true, s_q8 = true, s_relu = true, s_dn = true;
    if (f32) {
      CK(cudaMemset(d_out, 0xFF, n_out * sizeof(float)));
      moe_mxfp4_q8_pass(false, false, tok, msc.q8_a, msc.q8_d, w_gu, 2 * I, I, H, msc, n_tasks, top_k, MoeAct{},
                        d_out, 2 * I, TL);
      s_gu = same(down(d_out, raw.size()), raw);
      moe_mxfp4_q8_pass(true, false, tok, msc.q8_a, msc.q8_d, w_gu, I, I, H, msc, n_tasks, top_k, act, d_out, I, TL);
      s_act = same(down(d_out, acts.size()), acts);
    }
    if (dn) {
      CK(cudaMemset(d_oq, 0x55, q_got.size()));
      CK(cudaMemset(d_os, 0x55, s_got.size() * 4));
      moe_mxfp4_q8_pass(true, false, tok, msc.q8_a, msc.q8_d, w_gu, I, I, H, msc, n_tasks, top_k, act, nullptr, I,
                        TL, d_oq, d_os);
      CK(cuda_copy(q_got.data(), d_oq, q_got.size(), cudaMemcpyDeviceToHost));
      CK(cuda_copy(s_got.data(), d_os, s_got.size() * 4, cudaMemcpyDeviceToHost));
      s_q8 = q_got == q_ref && std::memcmp(s_got.data(), s_ref.data(), s_got.size() * 4) == 0;
      for (int l = 0; l < kLimits; ++l) {
        CK(cudaMemset(d_rq, 0x55, rq_got.size()));
        CK(cudaMemset(d_rs, 0x55, rs_got.size() * 4));
        moe_mxfp4_q8_pass(true, false, tok, msc.q8_a, msc.q8_d, w_gu, 2 * I, 2 * I, H, msc, n_tasks, top_k, relu[l],
                          nullptr, 2 * I, TL, d_rq, d_rs);
        CK(cuda_copy(rq_got.data(), d_rq, rq_got.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(rs_got.data(), d_rs, rs_got.size() * 4, cudaMemcpyDeviceToHost));
        s_relu = s_relu && rq_got == rq_ref[l] &&
                 std::memcmp(rs_got.data(), rs_ref[l].data(), rs_got.size() * 4) == 0;
      }
      CK(cudaMemset(d_out, 0xFF, n_out * sizeof(float)));
      moe_mxfp4_q8_pass(false, true, tok, sref.q8_a, sref.q8_d, w_dn, H_dn, H_dn, I, msc, n_tasks, top_k, MoeAct{},
                        d_out, H_dn, TL);
      s_dn = same(down(d_out, dns.size()), dns);
    }
    CK(cudaGetLastError());
    const bool ok = s_gu && s_act && s_q8 && s_relu && s_dn;
    const std::string what = std::string(f32 ? "gate|up, activation" : "") + (f32 && dn ? ", " : "") +
                             (dn ? "staged, gateless staged, down" : "");
    std::printf("  %-4s %-48s%s%s%s%s%s\n", ok ? "ok" : "FAIL",
                ("the 8-bit pass kernels' bits (" + what + "), tasks of " + std::to_string(tok) + " rows, " + tag)
                    .c_str(),
                s_gu ? "" : " gate|up", s_act ? "" : " activation", s_q8 ? "" : " staged",
                s_relu ? "" : " gateless", s_dn ? "" : " down");
    g_fail += !ok;
  }
  for (void* p : {static_cast<void*>(d_eidx), static_cast<void*>(d_x), static_cast<void*>(d_gub),
                  static_cast<void*>(d_raw), static_cast<void*>(d_act), static_cast<void*>(d_dn),
                  static_cast<void*>(d_out), static_cast<void*>(d_oq), static_cast<void*>(d_os),
                  static_cast<void*>(d_rq), static_cast<void*>(d_rs)})
    CK(cudaFree(p));
  for (const ExpertMat* w : {&w_gu, &w_dn}) {
    if (!w->packed()) continue;
    CK(cudaFree(const_cast<uint8_t*>(w->blk.data)));
    CK(cudaFree(const_cast<uint16_t*>(w->blk.scales)));
  }
  for (const MoeScratch* m : {&msc, &sref})
    for (void* p : {static_cast<void*>(m->pairs), static_cast<void*>(m->tasks), static_cast<void*>(m->n_tasks),
                    static_cast<void*>(m->down_buf), static_cast<void*>(m->q8_a)})
      CK(cudaFree(p));
}

// What the 8-bit pass kernels refuse before they launch: a gate|up pass writing float32 at a task size it has no kernel
// for, a gateless expert's activation in float32; and what the bf16 and 8-bit ones assert, a load having refused it
// (kernel_limits): a shape whose copies' offsets would not fit 32 bits.  The pointers point at no memory: never read.
void q8_pass_refusals_case() {
  const auto fake = uintptr_t(1) << 20;
  ExpertMat w{};
  w.blk.data = reinterpret_cast<const uint8_t*>(fake);
  w.blk.scales = reinterpret_cast<const uint16_t*>(fake);
  w.blk.dtype = FLYX_DT_GGML_MXFP4;
  w.blk.q8 = true;
  MoeScratch sc{};
  sc.pairs = reinterpret_cast<int*>(fake);
  sc.tasks = reinterpret_cast<MoeTask*>(fake);
  sc.n_tasks = reinterpret_cast<int*>(fake);
  sc.max_top_k = 4;
  // in_bf16: the bf16 pass kernels' (moe_mxfp4_bf16_pass) assertion of the same shapes
  auto refused = [&](bool is_down, int tok, int n_experts, int N, int K, int chunk_rows, const char* why,
                     bool in_bf16 = false) {
    w.n_experts = n_experts, w.N = N, w.blk.rows = n_experts * N;
    sc.chunk_rows = chunk_rows, sc.max_experts = n_experts;
    const auto* xa = reinterpret_cast<const int8_t*>(fake);
    const auto* xs = reinterpret_cast<const float*>(fake);
    auto* out = reinterpret_cast<float*>(fake);
    try {
      if (in_bf16)
        moe_mxfp4_bf16_pass(false, is_down, tok, reinterpret_cast<const bf16*>(fake), w, N, N, K, sc, 1, 4, MoeAct{},
                            out, N, TL);
      else moe_mxfp4_q8_pass(false, is_down, tok, xa, xs, w, N, N, K, sc, 1, 4, MoeAct{}, out, N, TL);
    } catch (const std::exception& e) {
      return std::string(e.what()).find(why) != std::string::npos;
    }
    return false;
  };
  const char* past = "offsets past 32 bits";
  bool units = true, values = true;
  for (bool in_bf16 : {false, true}) {  // 2^32 units: one past the largest offset; 2^32 values of 4 pairs a row
    units = units && refused(true, 128, 64, 8192, 32 * 8192, 1, past, in_bf16);
    values = values && refused(true, 128, 1, 32, 1 << 18, 4096, past, in_bf16);
  }
  const bool f32 = refused(false, 128, 4, 64, 64, 64, "tasks of 32 or 64 rows");
  bool relu = false;
  try {
    moe_mxfp4_q8_pass(true, false, 64, reinterpret_cast<const int8_t*>(fake), reinterpret_cast<const float*>(fake), w,
                      64, 64, 64, sc, 1, 4, MoeAct{FLYX_MOE_RELU2, 0.f, 0.f, nullptr}, reinterpret_cast<float*>(fake),
                      64, TL);
  } catch (const std::exception& e) {
    relu = std::string(e.what()).find("a gateless expert's activation") != std::string::npos;
  }
  CK(cudaGetLastError());
  const bool ok = units && values && f32 && relu;
  std::printf("  %-4s %-48s%s%s%s%s\n", ok ? "ok" : "FAIL",
              "the pass kernels' refusals before a launch: offsets past 32 bits (bf16, 8-bit), float32 gate|up tasks",
              units ? "" : " units", values ? "" : " values", f32 ? "" : " task size", relu ? "" : " gateless float32");
  g_fail += !ok;
}

// q8_scale_of(m) against the quotient m / 127 for every non-negative float32 pattern m (the infinity and NaNs too):
// bad[0] the patterns whose bits differ.
__global__ void k_q8_scale_check(unsigned* bad) {
  for (uint32_t b = blockIdx.x * blockDim.x + threadIdx.x; b < 0x80000000u; b += gridDim.x * blockDim.x) {
    const float m = __uint_as_float(b);
    if (__float_as_uint(q8_scale_of(m)) != __float_as_uint(__fdiv_rn(m, 127.f))) atomicAdd(bad, 1u);
  }
}

// A value of a group whose largest magnitude is m, staged as moe_act8_store stages it (q8_of_rcp on the scale's
// reciprocal, q8_of where it clears ok) against q8_of: bad[0] the integers that differ, bad[1] the values that took
// q8_of.
__device__ void q8_rcp_one(float v, float m, unsigned* bad) {
  const float dg = q8_scale_of(m), r = __frcp_rn(dg);
  bool ok = true;
  int n = q8_of_rcp(v, r, ok);
  if (!ok) n = q8_of(v, dg), atomicAdd(bad + 1, 1u);
  if (n != q8_of(v, dg)) atomicAdd(bad, 1u);
}
__global__ void k_q8_rcp_check(const float* v, const float* m, int n, unsigned* bad) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) q8_rcp_one(v[i], m[i], bad);
}
// ... on n random groups (a hash of i): m of a random exponent and mantissa, v either m times a fraction in [-1, 1] or
// within 2^-14 of a half-integer of v / d (|v| <= m)
__global__ void k_q8_rcp_random(uint32_t n, uint32_t seed, unsigned* bad) {
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    uint32_t h = (i + seed) * 2654435761u;
    auto next = [&h] { return h ^= h << 13, h ^= h >> 17, h ^= h << 5, h; };
    const float m = __uint_as_float(((next() % 254u + 1u) << 23) | (next() & 0x7FFFFFu));
    const float u = __fdiv_rn(float(int(next() % 2000001u) - 1000000), 1e6f);
    float v;
    if (i & 1) {
      v = __fmul_rn(m, u);
    } else {
      const float dg = q8_scale_of(m), k = float(int(next() % 254u) - 127) + 0.5f;
      v = __fmul_rn(__fadd_rn(k, __fmul_rn(u, 6.103515625e-05f)), dg);  // u 2^-14 off the half-integer
      v = fminf(fmaxf(v, -m), m);
    }
    q8_rcp_one(v, m, bad);
  }
}

// mxfp8_of(v, s) against e4m3's conversion (__NV_SATFINITE) of ldexpf's |v| 2^(127 - s), with v's sign, for every
// float32 v at s = 1 + blockIdx.y (1 .. 254): bad[0] the values whose codes differ.
__global__ void k_mxfp8_check(unsigned* bad) {
  const int s = 1 + int(blockIdx.y);
  for (uint32_t b = blockIdx.x * blockDim.x + threadIdx.x; b < 0x80000000u; b += gridDim.x * blockDim.x) {
    const float x = __uint_as_float(b);  // |v|; -x the negative one (a NaN's code takes no sign: v < 0 is false)
    const uint32_t c = uint8_t(__nv_cvt_float_to_fp8(ldexpf(x, 127 - s), __NV_SATFINITE, __NV_E4M3));
    if (mxfp8_of(x, s) != c || mxfp8_of(-x, s) != (c | (x > 0.f ? 0x80u : 0u))) atomicAdd(bad, 1u);
  }
}
// mxfp8_exp_of of m's 256 exponent fields (a mantissa of 0x400000 each), for ops::mxfp8_exponent's
__global__ void k_mxfp8_exps(int* exps) {
  exps[threadIdx.x] = mxfp8_exp_of(__uint_as_float(threadIdx.x << 23 | 0x400000u));
}

// The staging's device helpers (common/device.cuh) against what they stand in for: q8_scale_of against m / 127 on
// every non-negative float32; q8_of_rcp, with q8_of where it clears ok, against q8_of next to every half-integer of
// v / d (a few steps of v either side) at the scales' extremes (subnormal scales, whose reciprocal is infinite, the
// largest finite group, zero, infinity, NaN) and on 2^24 random groups; mxfp8_of against ldexpf's codes for every
// float32 at every exponent s, and mxfp8_exp_of against ops::mxfp8_exponent at every exponent field.
void staging_helpers_case() {
  seed("gpt_oss_staging_helpers");
  unsigned* bad = dev<unsigned>(2);
  auto counts = [&] {
    unsigned h[2];
    CK(cuda_copy(h, bad, sizeof h, cudaMemcpyDeviceToHost));
    CK(cudaMemset(bad, 0, 2 * sizeof(unsigned)));
    return std::pair{h[0], h[1]};
  };
  auto bits_of = [](float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
  };
  auto of_bits = [](uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  {
    k_q8_scale_check<<<4096, 256>>>(bad);
    CK(cudaGetLastError());
    const unsigned differ = counts().first;
    std::printf("  %-4s q8_scale_of: the bits of m / 127 for every non-negative float32 m (%u differ)\n",
                differ ? "FAIL" : "ok", differ);
    g_fail += differ != 0;
  }
  {
    std::vector<float> ms = {of_bits(0x00000001u), 1e-40f, of_bits(0x00800000u), of_bits(0x01000000u),
                             of_bits(0x02FFFFFFu), 127.f * of_bits(0x00800000u), 1.f, 127.f, 3.f, 1e30f,
                             of_bits(0x7F7FFFFFu), 0.f, INFINITY, NAN};
    for (int i = 0; i < 16; ++i) {
      const uint32_t e = uint32_t(rng() % 254 + 1), m = uint32_t(rng() & 0x7FFFFF);
      ms.push_back(of_bits(e << 23 | m));
    }
    std::vector<float> vs, mv;
    for (const float m : ms) {
      // d as the kernels make it (q8_scale_of: m / 127's bits, checked above)
      const float dg = std::isfinite(m) ? m / 127.f : m;
      for (int k = -128; k <= 127; ++k) {
        const float h = (float(k) + 0.5f) * dg;
        for (int step = -3; step <= 3; ++step) {
          uint32_t b = bits_of(h);
          if (std::isfinite(h) && h != 0.f) b = uint32_t(int64_t(b) + step);
          const float v = of_bits(b);
          if (!(std::fabs(v) <= m) && std::isfinite(m)) continue;  // a value of the group: |v| <= m
          vs.push_back(v), mv.push_back(m);
        }
      }
      vs.push_back(m), mv.push_back(m);
      vs.push_back(-m), mv.push_back(m);
    }
    float *d_v = up_plane(vs), *d_m = up_plane(mv);
    k_q8_rcp_check<<<256, 256>>>(d_v, d_m, int(vs.size()), bad);
    CK(cudaGetLastError());
    const auto [edge_bad, edge_fallback] = counts();
    k_q8_rcp_random<<<4096, 256>>>(1u << 24, uint32_t(rng()), bad);
    CK(cudaGetLastError());
    const auto [rand_bad, rand_fallback] = counts();
    const bool ok = edge_bad == 0 && rand_bad == 0 && edge_fallback > 0;
    std::printf("  %-4s q8_of_rcp, q8_of where it clears ok: q8_of's integers at %zu values next to half-integers and "
                "the scales' extremes (%u differ, %u by q8_of) and 2^24 random groups (%u differ, %u by q8_of)\n",
                ok ? "ok" : "FAIL", vs.size(), edge_bad, edge_fallback, rand_bad, rand_fallback);
    g_fail += !ok;
    CK(cudaFree(d_v));
    CK(cudaFree(d_m));
  }
  {
    k_mxfp8_check<<<dim3(64, 254), 256>>>(bad);
    CK(cudaGetLastError());
    const unsigned differ = counts().first;
    int* d_e = dev<int>(256);
    k_mxfp8_exps<<<1, 256>>>(d_e);
    std::vector<int> exps(256);
    CK(cuda_copy(exps.data(), d_e, exps.size() * sizeof(int), cudaMemcpyDeviceToHost));
    int exp_bad = 0;
    for (uint32_t e = 0; e < 256; ++e) exp_bad += exps[e] != int(ops::mxfp8_exponent(of_bits(e << 23 | 0x400000u)));
    const bool ok = differ == 0 && exp_bad == 0;
    std::printf("  %-4s mxfp8_of: ldexpf's e4m3 codes for every float32 at every exponent 1 .. 254 (%u differ); "
                "mxfp8_exp_of: ops::mxfp8_exponent's (%d differ)\n",
                ok ? "ok" : "FAIL", differ, exp_bad);
    g_fail += !ok;
    CK(cudaFree(d_e));
  }
  CK(cudaFree(bad));
}

// attn_prep of a tree round of R > 16 rows (lookup's wide rounds: 47 and 63 drafts) at gpt-oss's heads, the shape a
// pass's kernel (k_attn_prep_pass) takes without a tree: each row rotated to its depth's position and written to its
// own row's slot (its q, K and V a row alone at that position's), the bits of the round 16 rows at a time.
void tree_prep_case(int R, int base) {
  const int nh = 64, nkv = 8, hd = 64, ld = (nh + 2 * nkv) * hd, slots = base + R;
  seed("gpt_oss_tree_prep", R, base);
  MRoPE mrope{};  // gpt-oss's YaRN, the rotary from rope_register's table
  mrope.yarn = RopeYaRN::from(ops::rope_yarn_params(32.0, 4096, 32.0, 1.0, 0.0, 1.0, 0));
  rope_register(150000.0, hd, mrope.yarn);
  float *d_qkv = up(randv(size_t(R) * ld, 1.0)), *d_bias = up(randv(size_t(ld), 0.5));
  TreeRows t{};  // row 0 the round's anchor at depth 0, every other row a child of a random row before it
  t.n = R;
  for (int r = 1; r < R; ++r) t.depth[r] = t.depth[int(rng() % uint32_t(r))] + 1;
  auto up_tree = [](const TreeRows& h) {
    TreeRows* d = dev<TreeRows>(1);
    CK(cuda_copy(d, &h, sizeof h, cudaMemcpyHostToDevice));
    return d;
  };
  TreeRows* d_tree = up_tree(t);
  const size_t qn = size_t(R) * nh * hd, kvn = size_t(slots) * nkv * hd, row = size_t(nkv) * hd;
  float *q1 = dev<float>(qn), *q2 = dev<float>(qn), *q3 = dev<float>(qn);
  kv16 *k1 = dev<kv16>(kvn), *v1 = dev<kv16>(kvn), *k2 = dev<kv16>(kvn), *v2 = dev<kv16>(kvn);
  kv16 *k3 = dev<kv16>(kvn), *v3 = dev<kv16>(kvn), *ka = dev<kv16>(kvn), *va = dev<kv16>(kvn);
  DevParams* dP = params(base);
  auto prep = [&](int r0, int rows, float* q, kv16* k, kv16* v, int pos_add, const TreeRows* tree) {
    attn_prep(d_qkv + size_t(r0) * ld, ld, 0, nh * hd, (nh + nkv) * hd, nullptr, nullptr, 0.f, 0.f, 150000.0, hd, nh,
              nkv, hd, rows, dP, kPosPosition, false, q + size_t(r0) * nh * hd, KvRef{k, v, nullptr, nullptr}, 0,
              pos_add, tree, 0, mrope, d_bias);
  };
  prep(0, R, q1, k1, v1, 0, d_tree);
  std::vector<TreeRows*> parts;
  for (int a0 = 0; a0 < R; a0 += FLYX_MAX_ROWS) {  // its rows at their slots base + a0 + i, positions base + depth
    TreeRows c{};
    c.n = std::min(FLYX_MAX_ROWS, R - a0);
    for (int i = 0; i < c.n; ++i) c.depth[i] = t.depth[a0 + i] - a0;
    parts.push_back(up_tree(c));
    prep(a0, c.n, q2, k2, v2, a0, parts.back());
  }
  for (int r = 0; r < R; ++r) {  // a row alone at its depth's position, its K and V moved to the row's slot
    prep(r, 1, q3, ka, va, t.depth[r], nullptr);
    const size_t from = size_t(base + t.depth[r]) * row, to = size_t(base + r) * row;
    CK(cuda_copy(k3 + to, ka + from, row * sizeof(kv16), cudaMemcpyDeviceToDevice));
    CK(cuda_copy(v3 + to, va + from, row * sizeof(kv16), cudaMemcpyDeviceToDevice));
  }
  const std::string tag = std::to_string(R) + " rows (" + std::to_string(R - 1) + " drafts) at " + std::to_string(base);
  const Vec q = down(q1, qn), K = down_f16(k1, kvn), V = down_f16(v1, kvn);
  expect("attn_prep of a tree round: q as rows alone at their depths " + tag, q, down(q3, qn), 0.0);
  expect("attn_prep of a tree round: K as rows alone at their depths " + tag, K, down_f16(k3, kvn), 0.0);
  expect("attn_prep of a tree round: V as rows alone " + tag, V, down_f16(v3, kvn), 0.0);
  expect("attn_prep of a tree round: q as 16 rows at a time " + tag, q, down(q2, qn), 0.0);
  const bool same_kv = K == down_f16(k2, kvn) && V == down_f16(v2, kvn);
  std::printf("  %-4s %-48s\n", same_kv ? "ok" : "FAIL",
              ("attn_prep of a tree round: K and V as 16 rows at a time " + tag).c_str());
  g_fail += !same_kv;
  for (void* p : {static_cast<void*>(d_qkv), static_cast<void*>(d_bias), static_cast<void*>(d_tree),
                  static_cast<void*>(q1), static_cast<void*>(q2), static_cast<void*>(q3), static_cast<void*>(k1),
                  static_cast<void*>(v1), static_cast<void*>(k2), static_cast<void*>(v2), static_cast<void*>(k3),
                  static_cast<void*>(v3), static_cast<void*>(ka), static_cast<void*>(va), static_cast<void*>(dP)})
    CK(cudaFree(p));
  for (TreeRows* p : parts) CK(cudaFree(p));
}

// moe_weighted_sum_norm on its own past gpt-oss's shapes: rows of 6,144, 7,168 and 8,192 values (k_rmsnorm's widest)
// and 2,880, with 8 experts a row (their weights held in registers) and 16 (read as the sum reaches them), with and
// without the experts' down biases.  The rows against the float64 weighted sum; the rows and their 8-bit rows against
// moe_sum_slots' weighted sum (k_moe_weighted_sum, the unfused pass's) then rmsnorm_split, bit for bit, all at once and
// as two chunks (the second from r0 > 0).
void test_moe_weighted_sum_norm() {
  constexpr int R = 40, E = 32;
  struct Case {
    int H, top_k;
    bool bias;
  };
  for (const Case& cs : {Case{2880, 16, true}, Case{6144, 8, false}, Case{6144, 16, true}, Case{7168, 8, true},
                         Case{7168, 16, false}, Case{8192, 16, true}}) {
    const int H = cs.H, top_k = cs.top_k;
    const std::string tag =
        "H " + std::to_string(H) + ", " + std::to_string(top_k) + " experts" + (cs.bias ? ", biases" : "");
    if (!scratch_holds(size_t(R) * H, "moe_weighted_sum_norm's 8-bit rows, " + tag)) continue;
    seed("moe_weighted_sum_norm", H, top_k, int(cs.bias));
    const Vec slots = randv(size_t(R) * top_k * H, 1.0), ew = randv(size_t(R) * top_k, 0.5);
    const Vec bias = cs.bias ? randv(size_t(E) * H, 0.5) : Vec{}, x0 = randv(size_t(R) * H, 1.0);
    Vec nw = randv(size_t(H), 0.2);
    for (double& v : nw) v += 1.0;
    std::vector<int> eidx(size_t(R) * top_k);
    for (int& e : eidx) e = int(rng() % E);
    float *d_slots = up(slots), *d_ew = up(ew), *d_nw = up(nw), *d_bias = cs.bias ? up(bias) : nullptr;
    int* d_eidx = dev<int>(eidx.size());
    CK(cuda_copy(d_eidx, eidx.data(), eidx.size() * sizeof(int), cudaMemcpyHostToDevice));
    const NextNorm then{d_nw, 0.f, 1e-5f};
    // the unfused pass: the weighted sum, then the next block's norm in 8 bits
    float* d_want = up(x0);
    moe_sum_slots(d_slots, d_ew, R, top_k, H, d_want, true, TL.st, false, nullptr, cs.bias ? d_eidx : nullptr, d_bias);
    rmsnorm_split(d_want, H, d_nw, 0.f, 1e-5f, R, H, TL, true);
    const Vec want = down(d_want, x0.size());
    const Q8Rows want8 = q8_rows(R, H);
    // float64 of the same float32 inputs: each row's x plus its experts' weighted (down + bias) terms
    auto f32 = [](double v) { return double(float(v)); };
    Vec exact(x0.size());
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < H; ++c) {
        double s = f32(x0[size_t(r) * H + c]);
        for (int k = 0; k < top_k; ++k) {
          const size_t at = size_t(r) * top_k + k;
          const double b = cs.bias ? f32(bias[size_t(eidx[at]) * H + c]) : 0.0;
          s += f32(ew[at]) * (f32(slots[at * H + c]) + b);
        }
        exact[size_t(r) * H + c] = s;
      }
    float *d_x1 = up(x0), *d_x2 = up(x0);
    moe_weighted_sum_norm(d_slots, d_ew, top_k, H, d_x1, H, true, d_eidx, d_bias, then, R, 0, R, TL);
    const Vec x1 = down(d_x1, x0.size());
    const bool all8 = q8_rows(R, H) == want8;
    expect("moe_weighted_sum_norm against float64, " + tag, x1, exact, 1e-5);
    const int c = R / 3 + 1;  // the second chunk's first row
    moe_weighted_sum_norm(d_slots, d_ew, top_k, H, d_x2, H, true, d_eidx, d_bias, then, c, 0, R, TL);
    moe_weighted_sum_norm(d_slots + size_t(c) * top_k * H, d_ew + size_t(c) * top_k, top_k, H, d_x2 + size_t(c) * H,
                          H, true, d_eidx + size_t(c) * top_k, d_bias, then, R - c, c, R, TL);
    const bool all = x1 == want, two = down(d_x2, x0.size()) == want && q8_rows(R, H) == want8;
    std::printf("  %-4s %-48s\n", all && all8 && two ? "ok" : "FAIL",
                ("moe_weighted_sum_norm == the weighted sum then rmsnorm_split, at once" +
                 std::string(all && all8 ? "" : " (differs)") + " and from row " + std::to_string(c) +
                 (two ? "" : " (differs)") + ": the rows and 8-bit rows, " + tag)
                    .c_str());
    g_fail += !(all && all8 && two);
    for (float* q : {d_slots, d_ew, d_nw, d_bias, d_want, d_x1, d_x2})
      if (q) CK(cudaFree(q));
    CK(cudaFree(d_eidx));
  }
}

}  // namespace

void test_gpt_oss() {
  std::printf("gpt-oss (experts with biases and the clamped activation, attention with sinks and windows, YaRN)\n");
  for (In in : {In::q8, In::a16h, In::bf16, In::mxfp8, In::mxfp8_q8}) {
    if ((in == In::mxfp8 || in == In::mxfp8_q8) && !moe_mxfp4_mxfp8_supported()) {
      std::printf("  skip MXFP8 inputs: no block-scaled tensor cores here (sm_120)\n");
      continue;
    }
    for (auto [H, I] : {std::pair{64, 96}, {64, 160}, {256, 192}}) {
      for (int R : {1, 5, 37}) moe_case(4, 2, H, I, R, in);
    }
    moe_case(4, 2, 64, 96, 100, in);  // 50 rows an expert: the 8-bit and MXFP8 passes' middle tiles
    moe_case(4, 2, 64, 96, 300, in);  // 150 rows an expert: MXFP8 passes' widest tiles, the 8-bit and bf16 ones' of 64
    // a last span of one unit: down's K of 160 (5 units) on the MXFP8 passes' widest tiles (spans of 4), K of 288 (9)
    // on their middle ones (spans of 8)
    moe_case(4, 2, 64, 160, 300, in);
    moe_case(4, 2, 288, 288, 100, in);
    // K of 576 (18 units) over several spans of each tile: 20, 50 and 150 rows an expert
    for (int R : {40, 100, 300}) moe_case(4, 2, 576, 576, R, in);
    // 170 rows an expert: the bf16 and MXFP8 passes' widest tiles (bf16's K over two stages), the 8-bit ones' of 64
    moe_case(4, 2, 128, 96, 340, in);
    // 256 rows an expert: the 8-bit passes' 64-row tasks (the most that take them); 257: their widest
    if (in == In::q8)
      for (int R : {512, 514}) moe_case(4, 2, 64, 96, R, in);
    // tasks ending at every count of their n8 tiles, at each task size of the bf16 passes (32, 64 and 128 rows) and
    // the MXFP8 passes' of 64 and 128; an odd count of units in the down GEMM (scales one by one)
    if (in != In::a16h)
      for (int R : {132, 260, 388}) moe_case(4, 2, 128, 160, R, in, true);
    for (int R : {1, 3, 40}) moe_case(32, 4, 2880, 2880, R, in);  // gpt-oss-20b's experts
    // gpt-oss-120b's 128 experts: a round; passes of 9 rows an expert and (the pass kernels') 75 (MXFP8: tiles of 16
    // and of 128 rows)
    for (int R : {3, 300}) moe_case(128, 4, 64, 96, R, in);
    if (in != In::a16h) moe_case(128, 4, 64, 96, 2400, in);
    // ... in passes on each tile shape: 16 rows an expert (tiles of 16 rows, the most that take them), 17 and 20
    // (64), 34 (64) and 102 (128)
    if (in == In::mxfp8 || in == In::mxfp8_q8)
      for (auto [R, tile] : {std::pair{128, 16}, {136, 64}, {160, 64}, {272, 64}, {816, 128}})
        moe_tiles_case(32, 4, 2880, 2880, R, in, tile);
    if (in == In::mxfp8) mxfp8_without_e8_case();
    // Odd expert counts: the grouping into tasks and the work tiles (max_work_tiles) off powers of two, in rounds and
    // in passes on each task size of each pass kernel.  5 experts, 2 pairs a row: 2 to 280 rows an expert (bf16's tasks
    // of 32, 64 and 128 rows; MXFP8's of 16, 64 and 128; 8 bits' of 32, 64 and 128); 33 experts, 4 pairs a row: up to
    // 291 rows an expert (bf16's two classes at 1,100 rows); and each with a routing counted to end tasks at every
    // count of their n8 tiles.
    for (int R : {5, 37, 160, 300}) moe_case(5, 2, 64, 96, R, in);
    for (int R : {3, 16, 40, 300}) moe_case(33, 4, 64, 96, R, in);
    if (in != In::a16h) {
      moe_case(5, 2, 64, 96, 700, in);
      for (int R : {1100, 2400}) moe_case(33, 4, 64, 96, R, in);
      moe_case(5, 2, 128, 160, 260, in, true);
      moe_case(33, 4, 128, 160, 388, in, true);
    }
  }
  // A paged layer's experts in groups (one an expert, as the paged runtime packs them, and four), half of them read
  // in place from host memory: gpt-oss-20b's shapes and small ones
  for (int G : {1, 4}) {
    grouped_case(8, 2, 64, 96, G, 8 / G / 2);
    grouped_case(32, 4, 2880, 2880, G, 32 / G / 2);
  }
  // NVFP4 experts (a GGML NVFP4 file's): spans of 128 in the gate|up GEMM and of 64 in the down GEMM, then the other
  // way (FP4 inputs in the one GEMM of K % 128 == 0)
  nvfp4_case(8, 2, 256, 192);
  nvfp4_case(8, 2, 192, 256);
  // units odd in both GEMMs (scales one by one), part-full column blocks, the down GEMM's 136 outputs
  q8_pass_case(4, 2, 160, 96, 136, 324);
  q8_pass_case(4, 2, 192, 192, 136, 132);  // six bytes a row, alternating halves of a word and a short final stage
  q8_pass_case(4, 2, 256, 160, 256, 132);  // units even (scale pairs), I a part-full fused column block
  q8_pass_case(4, 2, 256, 100, 256, 132);  // the float32 gate|up kernels' 200 and 100 columns (no staging, no down)
  q8_pass_case(4, 2, 2304, 1152, 2304, 196);   // Inkling-2's experts: the down GEMM's last stage 4 units of 8
  q8_pass_case(32, 4, 2880, 2880, 2880, 800);  // gpt-oss-20b's experts
  q8_pass_refusals_case();
  staging_helpers_case();
  act_rows_pairs_case();
  {  // the MXFP8 pass kernels' rows a task at the rule's cuts: 16 up to 16 rows an expert on average, 64 up to 72
    bool cuts = true;
    for (int E : {5, 32, 128})
      cuts = cuts && moe_mxfp4_mxfp8_pass_rows(16 * E, E) == 16 && moe_mxfp4_mxfp8_pass_rows(16 * E + 1, E) == 64 &&
             moe_mxfp4_mxfp8_pass_rows(72 * E, E) == 64 && moe_mxfp4_mxfp8_pass_rows(72 * E + 1, E) == 128;
    std::printf("  %-4s %-48s\n", cuts ? "ok" : "FAIL", "MXFP8 passes: 16-row tasks to 16 rows an expert, 64 to 72");
    g_fail += !cuts;
  }
  {  // the 8-bit pass kernels' rows a task at the rule's cuts: 32 up to 44 rows an expert, 64 up to 256; a gate|up pass
     // writing float32 32 up to 52
    bool cuts = true;
    for (int E : {5, 32, 128}) {
      auto rows = [&](int per_expert, bool f32) { return moe_mxfp4_q8_pass_rows(per_expert * E, E, f32); };
      auto past = [&](int per_expert, bool f32) { return moe_mxfp4_q8_pass_rows(per_expert * E + 1, E, f32); };
      cuts = cuts && rows(44, false) == 32 && past(44, false) == 64 && rows(256, false) == 64 &&
             past(256, false) == 128 && rows(52, true) == 32 && past(52, true) == 64 && rows(1000, true) == 64;
    }
    std::printf("  %-4s %-48s\n", cuts ? "ok" : "FAIL", "8-bit passes: 32-row tasks to 44 rows an expert, 64 to 256");
    g_fail += !cuts;
  }
  // the defaults' two classes; the RTX 5090's one size, 32 rows a task up to 80 rows an expert, 64 past (its rule run
  // on this GPU)
  bf16_plan_case(nullptr, 1700, 2, 0);
  bf16_plan_case("rtx5090", 1700, 1, 32);
  bf16_plan_case("rtx5090", 2800, 1, 64);
  {  // MoeScratch::tasks' room under every table: every bf16 plan of a pass of up to its rows fits (more than the
     // pairs: many experts, where the table gives such passes the two classes)
    std::vector<int> tunings = {-1};
    const std::string names = gemm_tuning_names();
    for (size_t i = 0; i < names.size();) {
      const size_t e = std::min(names.find(", ", i), names.size());
      if (const int t = gemm_tuning_named(names.substr(i, e - i).c_str()); t >= 0) tunings.push_back(t);
      i = e + 2;
    }
    bool fits = true;
    for (int t : tunings)
      for (int E : {32, 128, 1024})
        for (int top_k : {1, 4, 8})
          for (int R : {17, 895, 896, 1000, 1024, 1500, 4096, 16384}) {
            const int room = moe_task_room(t, R * top_k, E, R);
            for (int r : {R / 2, R - 1, R}) {
              if (r <= FLYX_MAX_ROWS) continue;
              const MoeTaskPlan p = moe_mxfp4_bf16_pass_plan(t, r * top_k, E, r);
              fits = fits && p.off[p.n - 1] + p.cap[p.n - 1] <= room;
            }
          }
    const int t5090 = gemm_tuning_named("rtx5090");
    fits = fits && moe_task_room(-1, 1024, 1024, 1024) > 1024 && moe_task_room(-1, 4096 * 4, 128, 4096) == 4096 * 4 &&
           t5090 >= 0 && moe_task_room(t5090, 1024, 1024, 1024) == 1024;
    std::printf("  %-4s moe_task_room: every bf16 pass plan's tasks fit, %zu tables\n", fits ? "ok" : "FAIL",
                tunings.size());
    g_fail += !fits;
  }
  // Rounds and prefills, with and without sinks, the grouped kernel's 8 heads of 64 a KV head, and a sliding window of
  // 128 over a ring of 128 + a round's slots.
  for (bool sinks : {false, true}) {
    for (int R : {1, 4, 16}) attention_case(64, 8, 64, 300, R, 0, 0, sinks, kRounds);
    attention_case(64, 8, 64, 0, 77, 0, 0, sinks, kPrefills);
    attention_case(64, 8, 64, 200, 96, 0, 0, sinks, kPrefills);
    for (int R : {1, 4}) attention_case(64, 8, 64, 500, R, 128, 128 + FLYX_MAX_ROWS, sinks, kRounds);
    attention_case(64, 8, 64, 0, 40, 128, 128 + 64, sinks, kPrefills);
    // prefill passes the window bites in (the pass kernel's sliding window), and whose keys wrap the ring
    attention_case(64, 8, 64, 100, 96, 32, 160, sinks, kPrefills);
    attention_case(64, 8, 64, 300, 40, 128, 128 + 64, sinks, kPrefills);
    // split at positions off the key tiles: a row's tiles don't depend on where its pass starts
    attention_case(64, 8, 64, 100, 96, 32, 160, sinks, kPrefills, 37);
    attention_case(64, 8, 64, 300, 96, 128, 128 + 96, sinks, kPrefills, 41);
    attention_case(64, 8, 64, 200, 96, 0, 0, sinks, kPrefills, 29);
    // the tiny model's heads (4 of 32 over 2: the per-head kernel), its window of 8 over a ring and the full layers'
    // keys: passes split 8 rows off a warp's 16 (every row in the other half of its fragments) and off the key tiles
    for (int split : {40, 37}) {
      attention_case(4, 2, 32, 300, 96, 0, 0, sinks, kPrefills, split);
      attention_case(4, 2, 32, 300, 96, 8, 8 + 96, sinks, kPrefills, split);
    }
  }
  // The prefill kernel at gpt-oss's heads in passes of whole blocks of 128 rows past many keys: the loop of the tiles
  // its blocks see whole and the other loop give a row the same bits.
  flash_pipe_case(1000, 600, 0, 0, true, false);                 // a full layer deep in the context
  flash_pipe_case(0, 333, 0, 0, false, true);                    // from position 0, a partial block; a gate
  flash_pipe_case(3001, 1000, 0, 0, true, false);                // more blocks, the window cut inside a tile
  flash_pipe_case(2000, 500, 128, 128 + 500 + 37, true, false);  // a sliding window over a ring tiles wrap inside
  flash_pipe_case(300, 256, 128, 448, true, true);               // a ring of whole tiles (window_ring_slots')
  flash_pipe_case(700, 300, 128, 0, true, false);                // a sliding window on a slot a position (no ring)
  flash_pipe_small_q_case();
  flash_pipe_short_ring_case();
  yarn_case();
  route_case();
  for (bool b16 : {false, true}) {
    route_pass_case(32, 2880, 300, 4, false, b16);
    route_pass_case(32, 2880, 5000, 4, false, b16);
  }
  // either side of the cut between the 32-expert pass's shapes (4 rows a block below 2,048 rows, 16 from it)
  for (bool b16 : {false, true})
    for (int R : {2047, 2048}) route_pass_case(32, 2880, R, 4, false, b16);
  route_pass_case(8, 64, 40, 2, true, false);
  route_pass_case(32, 2880, 17, 1, false, false);
  route_pass_case(32, 2880, 16, 4, false, false);
  // 33 to 128 experts: gpt-oss-120b's router on each of the pass's shapes (up to 256 rows linear_f32_pass then
  // moe_route; k_moe_route_pass128 of 8, 16 and 24 rows a block from 257, 1,536 and 3,072 rows), float32 weights (two
  // stages) and bf16; Inkling-2's; in k_moe_route_pass128 33, 64 and 100 experts and last steps of K of 8 and 40
  // values (K 200, 520, 1000) in float32 and bf16; 33 experts in a short pass; 32 choices; a round's rows refused
  for (bool b16 : {false, true})
    for (int R : {200, 300, 2000, 5000}) route_pass_case(128, 2880, R, 4, false, b16);
  route_pass_case(128, 2304, 1100, 8, true, true);
  route_pass_case(33, 200, 40, 3, false, false);
  for (bool b16 : {false, true}) {
    route_pass_case(33, 200, 300, 3, false, b16);
    route_pass_case(64, 1000, 1600, 6, true, b16);
    route_pass_case(33, 1000, 3100, 2, false, b16);
  }
  route_pass_case(100, 520, 1023, 6, true, false);
  route_pass_case(128, 64, 1024, 32, false, false);
  route_pass_case(128, 2880, 16, 4, false, true);
  // NaN scores (k_moe_route's choice): a warp's experts (gpt-oss-20b's router; 9 experts, 8 choices) and four a lane
  // (gpt-oss-120b's and Inkling-2's; 64 experts, more choices than a lane's two)
  route_pass_case(32, 2880, 300, 4, false, false, 1);
  route_pass_case(9, 64, 40, 8, true, false, 2);
  route_pass_case(9, 64, 40, 8, false, false, 1);
  route_pass_case(128, 2880, 300, 4, false, false, 2);
  route_pass_case(128, 2304, 1100, 8, true, true, 2);
  route_pass_case(64, 200, 300, 3, false, false, 1);
  {  // more experts or more choices than it takes: the router's GEMM and moe_route instead
    float* dx = dev<float>(size_t(64) * 64);
    float* dw = dev<float>(size_t(129) * 64);
    const RoundWeight rw{dw, nullptr};
    const bool refused = !moe_route_pass_takes(dx, 64, rw, 64, 129, 64, 4, TL) &&
                         !moe_route_pass_takes(dx, 64, rw, 64, 128, 64, 33, TL) &&
                         moe_route_pass_takes(dx, 64, rw, 64, 128, 64, 32, TL);
    std::printf("  %-4s %-48s\n", refused ? "ok" : "FAIL", "moe_route_pass: 128 experts and 32 choices at most");
    g_fail += !refused;
    CK(cudaFree(dx));
    CK(cudaFree(dw));
  }
  // Grouped paged MXFP4 prefill (gpt-oss-20b layout: biased FLYX_MOE_SWIGLU_OAI + down biases, mixed VRAM and pinned
  // host groups with partial tail group): single-launch grouped Q8 pass (with act8) and BF16 pass (with act_bf16) ==
  // unified moe_gate_up + moe_down, bit for bit.
  {
    auto grouped_mxfp4_case = [](int R, bool bf16_mode) {
      constexpr int E = 10, G = 3, top_k = 2, H = 256, I = 128;
      const int M = R * top_k, groups = (E + G - 1) / G;
      const BlockType& bt = block_type(FLYX_DT_GGML_MXFP4);
      const BlockLayout l = blocks_layout(FLYX_DT_GGML_MXFP4);
      seed("gpt_oss_grouped_mxfp4", R, int(bf16_mode));
      std::vector<int> ids(size_t(M), 0);
      std::vector<float> weights(size_t(M), 0.f);
      for (int r = 0; r < R; ++r) {
        const int a = int(rng() % E), b = (a + 1 + int(rng() % (E - 1))) % E;
        ids[size_t(r) * top_k] = a, ids[size_t(r) * top_k + 1] = b;
        weights[size_t(r) * top_k] = 0.6f, weights[size_t(r) * top_k + 1] = 0.4f;
      }
      int* eidx = dev<int>(ids.size());
      float* ew = dev<float>(weights.size());
      CK(cuda_copy(eidx, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
      CK(cuda_copy(ew, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice));
      float* x = up(randv(size_t(R) * H, 0.25));
      float* gu_b = up(randv(size_t(E) * 2 * I, 0.2));
      float* dn_b = up(randv(size_t(E) * H, 0.2));
      const auto gu_file = random_blocks(bt, size_t(E) * (2 * I) * (H / l.values));
      const auto dn_file = random_blocks(bt, size_t(E) * H * (I / l.values));
      auto make_mat = [&](const std::vector<uint8_t>& file, int n) {
        ExpertMat w{};
        w.n_experts = E;
        w.N = n;
        w.blk = up_expert_blocks(FLYX_DT_GGML_MXFP4, file, E * n);
        w.blk.q8 = !bf16_mode;
        w.blk.bf16 = bf16_mode;
        return w;
      };
      const ExpertMat w_gu = make_mat(gu_file, 2 * I), w_dn = make_mat(dn_file, H);
      auto pack_groups = [&](const ExpertMat& m, int K, size_t* d_off, size_t* s_off, size_t* grp_bytes,
                             std::vector<uint8_t*>* hosts, uint8_t** vram0, const uint8_t*** bases_d) {
        const size_t rb = size_t(K / l.values);
        const size_t de = size_t(m.N) * rb * l.stride;
        const size_t se = size_t(m.N) * rb;
        std::vector<uint8_t> hd(size_t(E) * de), hs(size_t(E) * se);
        CK(cuda_copy(hd.data(), m.blk.data, hd.size(), cudaMemcpyDeviceToHost));
        CK(cuda_copy(hs.data(), m.blk.scales, hs.size(), cudaMemcpyDeviceToHost));
        auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };
        *d_off = 0;
        *s_off = align256(size_t(G) * de);
        *grp_bytes = *s_off + align256(size_t(G) * se);
        *vram0 = dev<uint8_t>(*grp_bytes);
        std::vector<const uint8_t*> bh(groups, nullptr);
        for (int g = 0; g < groups; ++g) {
          uint8_t* h = nullptr;
          CK(cudaHostAlloc(&h, *grp_bytes, cudaHostAllocMapped));
          std::memset(h, 0, *grp_bytes);
          hosts->push_back(h);
          const int e0 = g * G, cnt = std::min(G, E - e0);
          std::memcpy(h + *d_off, hd.data() + size_t(e0) * de, size_t(cnt) * de);
          std::memcpy(h + *s_off, hs.data() + size_t(e0) * se, size_t(cnt) * se);
          if (g == 0) {
            CK(cuda_copy(*vram0, h, *grp_bytes, cudaMemcpyHostToDevice));
            bh[g] = *vram0;
          } else {
            void* dp = nullptr;
            CK(cudaHostGetDevicePointer(&dp, h, 0));
            bh[g] = static_cast<const uint8_t*>(dp);
          }
        }
        *bases_d = dev<const uint8_t*>(groups);
        CK(cuda_copy(*bases_d, bh.data(), size_t(groups) * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
      };
      size_t gu_do = 0, gu_so = 0, gu_gb = 0, dn_do = 0, dn_so = 0, dn_gb = 0;
      std::vector<uint8_t*> gu_hosts, dn_hosts;
      uint8_t *gu_v0 = nullptr, *dn_v0 = nullptr;
      const uint8_t **gu_bd = nullptr, **dn_bd = nullptr;
      pack_groups(w_gu, H, &gu_do, &gu_so, &gu_gb, &gu_hosts, &gu_v0, &gu_bd);
      pack_groups(w_dn, I, &dn_do, &dn_so, &dn_gb, &dn_hosts, &dn_v0, &dn_bd);
      const ExpertGroupTable gt_gu{gu_bd, gu_do, gu_so, 0, G, 0};
      const ExpertGroupTable gt_dn{dn_bd, dn_do, dn_so, 0, G, 0};

      MoeScratch sc{};
      sc.chunk_rows = R;
      sc.group_rows = R;
      sc.max_experts = E;
      sc.max_top_k = top_k;
      sc.mxfp4_passes = true;
      sc.pairs = dev<int>(size_t(M) * 2);
      sc.tasks = dev<MoeTask>(size_t(M) * 2);
      sc.n_tasks = dev<int>(4);
      sc.stage_elems = size_t(M) * std::max(H, I);
      sc.q8_a = dev<int8_t>(sc.stage_elems);
      sc.q8_d = dev<float>(sc.stage_elems / 32);
      sc.bf16_a = dev<bf16>(sc.stage_elems);
      sc.down_buf = dev<float>(size_t(M) * H);

      const MoeAct act{FLYX_MOE_SWIGLU_OAI, 1.702f, 7.0f, gu_b};
      float* act_buf = dev<float>(size_t(M) * std::max(I, H));
      float* out_ref = dev<float>(size_t(R) * H);
      float* out_got = dev<float>(size_t(R) * H);
      bf16* act_bf16 = bf16_mode ? reinterpret_cast<bf16*>(act_buf) : nullptr;
      const MoeQ8Out act8 = bf16_mode ? MoeQ8Out{} : moe_q8_out_in(act_buf, M, I, /*mins=*/false);

      const bool takes = moe_grouped_mxfp4_takes(w_gu, R, top_k, H, &sc, TL) &&
                         moe_grouped_mxfp4_takes(w_dn, R, top_k, I, &sc, TL);
      const auto run = [&](const ExpertMat& gate_up, const ExpertMat& dn, float* out) {
        const int grouped = moe_gate_up(x, H, gate_up, eidx, R, top_k, I, H, act, true, act_buf, I, &sc, TL,
                                        [&](MoeGateUp& p) { p.out16 = act_bf16; p.out_q8 = act8; });
        moe_down(act_buf, I, dn, eidx, ew, R, top_k, H, I, out, H, false, &sc, TL,
                 [&](MoeDown& p) { p.act16 = act_bf16; p.act_q8 = act8; p.grouped = grouped; p.bias = dn_b; });
      };
      run(w_gu, w_dn, out_ref);
      run(with_table(w_gu, gt_gu), with_table(w_dn, gt_dn), out_got);
      CK(cudaDeviceSynchronize());
      std::vector<float> wr(size_t(R) * H), gr(size_t(R) * H);
      CK(cuda_copy(wr.data(), out_ref, wr.size() * sizeof(float), cudaMemcpyDeviceToHost));
      CK(cuda_copy(gr.data(), out_got, gr.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const bool same = takes && std::memcmp(wr.data(), gr.data(), wr.size() * sizeof(float)) == 0;
      const std::string what = std::string("grouped paged MXFP4 biased pass ") + (bf16_mode ? "bf16" : "q8+act8") +
                               " R=" + std::to_string(R) + " == unified, bit for bit";
      std::printf("  %-4s %s\n", same ? "ok" : "FAIL", what.c_str());
      if (!same) ++g_fail;

      for (uint8_t* h : gu_hosts) CK(cudaFreeHost(h));
      for (uint8_t* h : dn_hosts) CK(cudaFreeHost(h));
      for (void* p : std::initializer_list<void*>{gu_v0, dn_v0, gu_bd, dn_bd, eidx, ew, x, gu_b, dn_b, sc.pairs,
                                                  sc.tasks, sc.n_tasks, sc.q8_a, sc.q8_d, sc.bf16_a, sc.down_buf,
                                                  act_buf, out_ref, out_got})
        CK(cudaFree(p));
      for (const ExpertMat* m : {&w_gu, &w_dn}) {
        CK(cudaFree(const_cast<uint8_t*>(m->blk.data)));
        CK(cudaFree(const_cast<uint16_t*>(m->blk.scales)));
      }
    };
    for (int R : {37, 140}) {
      grouped_mxfp4_case(R, false);
      grouped_mxfp4_case(R, true);
    }
  }
  for (int base : {0, 70000}) prep_pass_case(300, base, 0);
  prep_pass_case(77, 1000, 77 + 200);
  for (int R : {2 * FLYX_MAX_ROWS + 16, FLYX_MAX_WIDE_ROWS}) tree_prep_case(R, 1000);
  test_moe_weighted_sum_norm();
}

}  // namespace flyx::optest
